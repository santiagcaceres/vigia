"""Agente local: corre en una PC dentro de la red del cliente, junto al NVR Hikvision.

    python -m agent --server https://vigia.tuempresa.com --token <TOKEN_DEL_AGENTE>

Descarga del servidor la lista de cámaras de su cliente, las analiza en tiempo real y sube
los eventos con foto y clip. Si se corta internet sigue analizando y guarda todo en disco.

Las cámaras en modo "alarmas" (Hik-Partner Pro) o "alarmas_equipo" (el grabador avisa solo)
no se miran en vivo: solo se analiza el tramo de video de cada alarma (ver agent/alarms.py y
agent/device_alarms.py).
"""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import queue
from collections.abc import Callable
import os
import signal
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from core.detectors import Detector, build_detector
from core.pose import build_pose
from core.rules import parse_zones
from core.schedule import is_open, next_open
from core.scorer import Scorer

from . import actualizar, arranque, cierres, forma, hikconnect, liviano
from .alarms import AlarmRunner
from .device_alarms import DeviceAlarmListener
from .imports import ImportJobRunner
from .live import LiveWorker
from .marca import NOMBRE
from .outbox import Outbox, ServerClient, login_pc
from .ventana import ESTADOS, Ventana, default_pc_name
from .vista import HIDE_STOP_S, AIViewWorker, PrivateViewWorker, RemoteView, ViewWorker, conn_key
from .worker import METRICS_EVERY_SECONDS, CameraWorker, MetricsQueue

log = logging.getLogger("vigia.agent")
VERSION = "2.0.0"
CONFIG_EVERY_SECONDS = 60  # cada cuánto se piden cámaras, zonas y reglas (además se pide al guardar en la app)
SCHEDULE_EVERY_SECONDS = 30  # cada cuánto se revisa (sin internet) si algún local abrió o cerró
CATALOG_EVERY_SECONDS = 30  # app de escritorio: cada cuánto se actualiza la lista de cámaras para abrir
IP_BRANDS = ("hikvision", "dahua", "ip")  # las que pueden escuchar las alarmas del grabador


def effective_mode(cam: dict, now: datetime | None = None) -> str | None:
    """Qué hace la cámara AHORA según el horario del local: su modo de siempre si el local está abierto
    (o no tiene horario); si está cerrado, lo que diga `off_hours`. None = no se mira (no se abre el video)."""
    mode = cam.get("mode") or "vivo"
    sch = cam.get("schedule") or {}
    hours = sch.get("hours")
    if not hours:
        return mode
    tz = ZoneInfo((cam.get("connection") or {}).get("timezone") or "America/Montevideo")
    now = (now or datetime.now(tz)).astimezone(tz)
    if is_open(hours, now, float(sch.get("margin_min") or 0)):
        return mode
    off = sch.get("off_hours") or "apagada"
    if off == "vivo":
        return mode  # sigue igual las 24 h
    if off == "alarmas":
        if mode == "alarmas":
            return mode  # Hik-Partner Pro: las alarmas llegan solas al servidor
        if (cam.get("connection") or {}).get("brand") in IP_BRANDS:
            return "alarmas_equipo"
    return None


def reopens_at(cam: dict) -> datetime | None:
    sch = cam.get("schedule") or {}
    if not sch.get("hours"):
        return None
    tz = ZoneInfo((cam.get("connection") or {}).get("timezone") or "America/Montevideo")
    return next_open(sch["hours"], datetime.now(tz), float(sch.get("margin_min") or 0))
STATUS_EVERY_SECONDS = 10  # la respuesta trae qué cámaras se están mirando en vivo
LIVE_EXTEND_SECONDS = 45.0  # cuánto sigue el vivo después del último aviso del servidor


class Agent:
    def __init__(self, server: str, token: str, data_dir: Path, model_path: str | None, verify: bool | str = True,
                 process_imports: bool = True, alarm_workers: int = 2, window: "bool | Ventana" = False,
                 relogin: "Callable[[str | None], str | None] | None" = None, pc_name: str = "",
                 machine: dict | None = None, on_demand: bool = False,
                 beat: "Callable[[int], dict] | None" = None, only_alerts: bool = False):
        self.client = ServerClient(server, token, verify=verify)
        self.only_alerts = only_alerts  # la app de un revisor: sin «En vivo» (no se pide la lista de cámaras)
        self.server = server
        # máquina de análisis (servidor): {"capacity": .., "instance_id": ..}; se informa con cada estado
        self.machine = machine
        # cámaras por Hik-Connect: el link de video lo da el servidor (siempre con el cliente vigente)
        hikconnect.set_url_provider(lambda cid, kind, quality, start, end, protocol="hls":
                                    self.client.stream_url(cid, kind, quality, start, end, protocol))
        self.relogin = relogin  # pide usuario y clave de nuevo (ventana) y devuelve el token nuevo
        self.pc_name = pc_name
        self._logout_requested = False
        self._force_config = False
        self._rev: str | None = None  # versión de la configuración (el servidor la sube cuando algo cambia)
        # app de escritorio: lo último que dijo el servidor de clientes y cámaras («rev») y de alertas («alerts_rev»);
        # si otro usuario cambia algo, cambia y se avisa a las pestañas (`on_remote_change`, en el hilo de la ventana)
        self._seen: dict[str, str] = {}
        self.on_remote_change: "Callable[[set[str]], None] | None" = None
        self._cfg_ids: set[int] = set()
        self.analysis_mode = "pcs"
        self._stats_at = time.monotonic()
        self.process_imports = process_imports
        self.imports: ImportJobRunner | None = None
        self.objects = None  # «Entrenar objetos»: fotos de videos, pre-marcar y entrenar (solo máquinas de análisis)
        self._object_caps: dict | None = None
        self.alarms: AlarmRunner | None = None
        self.alarm_workers = alarm_workers
        self.data_dir = Path(data_dir)
        forma.use(self.data_dir)  # (la forma de la imagen de cada cámara, ya aprendida)
        self.outbox = Outbox(self.data_dir / "outbox", self.client)
        self.model_path = model_path
        self.clip_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="clips")
        self.metrics_queue = MetricsQueue(self.client)  # un solo envío de métricas para todas las cámaras
        self._last_cfg: dict | None = None
        self._closed: set[int] = set()  # cámaras que no se miran ahora porque el local está cerrado
        self._alarms_until = 0.0
        self.workers: dict[int, CameraWorker] = {}
        # cámaras que no se pudieron armar (configuración inválida): id → (configuración que falló, motivo). No se
        # reintenta ni se repite el error en el registro hasta que su configuración cambie
        self._broken: dict[int, tuple[str, str]] = {}
        self._stopping: list[CameraWorker] = []  # cámaras cerradas que todavía están terminando (app de escritorio)
        self.listeners: dict[int, DeviceAlarmListener] = {}
        self.live_workers: dict[int, LiveWorker] = {}  # vivo de cámaras en modo alarmas
        self._cams_cfg: dict[int, dict] = {}
        if isinstance(window, Ventana):
            self.window: Ventana | None = window
        else:
            self.window = Ventana(self.data_dir / "ventana.json") if window else None
        if self.window is not None and self.window.failed:
            self.window = None
        if self.window is not None and self.window.on_logout is None:
            self.window.on_logout = self._request_logout
        self.scorer: Scorer | None = None
        self._scorer_id = None
        self._stop = threading.Event()
        self.left: str | None = None  # máquina de análisis que la nube va a sacar (Spot): el motivo
        self._drain_until = 0.0
        self._fresh = True  # el primer estado avisa que el proceso arrancó (el servidor olvida un «me voy» viejo)
        # app de escritorio: la lista de «En vivo» son todas las cámaras y las que se eligen se miran en esta PC,
        # sin analizarlas (lo que se analiza se elige en «Clientes» y lo hacen las máquinas de análisis)
        self.on_demand = on_demand and self.window is not None
        self.beat = beat  # latido «alguien mira» con la sesión del usuario (imagen de la máquina)
        self.viewers: dict[int, ViewWorker | RemoteView] = {}
        self._ai_view: bool | None = None  # «Ver con la IA de esta PC» (casilla de «En vivo») con la que se abrieron
        # desde cuándo no se está viendo «En vivo» (None = se está viendo). La app abre en «Inicio»: hasta que se entra a
        # «En vivo» no se abre ninguna cámara, aunque hayan quedado elegidas de la vez anterior
        self._hidden_since: float | None = -1e9
        self._asleep = False
        self._view_ready: queue.Queue = queue.Queue()
        self._view_pending: set[int] = set()
        self._view_gone: set[int] = set()  # elegidas que el servidor no devolvió (borradas o deshabilitadas)
        self._view_retry_at = 0.0
        # se guardaron zonas o reglas en la app: las cámaras que se miran con la IA las toman sin volver a abrirse
        self._views_stale = False
        self._view_updates: queue.Queue = queue.Queue()
        self._viewing_shown = -1
        self._catalog: list[dict] = []
        self._catalog_at = -1e9
        self._watch_sent: set[int] | None = None  # lo último que se le avisó al servidor
        self._watch_busy = False
        self._watch_retry_at = 0.0
        # con ventana, los pedidos al servidor van en otros hilos: mientras esperaba la respuesta (0,3 a 3 s) la ventana
        # no atendía, y un clic que llegaba en ese rato se procesaba tarde, con el mouse ya en otro lado (no andaba)
        self._net = ThreadPoolExecutor(max_workers=3, thread_name_prefix="red") if self.window is not None else None
        self._jobs: dict[str, Future] = {}

    def _detector(self, name: str, cam_cfg: dict | None = None) -> Detector:
        vehicles = bool(((cam_cfg or {}).get("analysis") or {}).get("vehicles"))
        # la app (a demanda): el mismo modelo para todas las cámaras, ya cargado al abrir (`preload_ai`)
        return build_detector(name, self.model_path, vehicles=vehicles, shared=self.on_demand)

    def apply_config(self, cfg: dict) -> None:
        if self.on_demand:
            cfg = {**cfg, "cameras": []}  # la app no analiza: solo mira (las máquinas analizan)
        if "rev" in cfg:
            self._rev = str(cfg["rev"])
        self._cfg_ids = {c["id"] for c in cfg.get("cameras", [])}
        self.analysis_mode = cfg.get("analysis_mode", self.analysis_mode)
        if self.process_imports and cfg.get("process_imports", True) and self.imports is None:
            self.imports = ImportJobRunner(self.client, self.model_path, self.data_dir / "imports")
            self.imports.start()
            log.info("Procesamiento de videos importados: activado")
        # (en una máquina con varios procesos, solo el primero: si no, dos entrenamientos a la vez en la misma placa)
        if self.machine and self.objects is None and os.getenv("VIGIA_PROCESO", "1") == "1":
            from .objetos_maquina import ObjectJobRunner

            self.objects = ObjectJobRunner(self.client, self.data_dir / "objetos", self.object_caps())
            self.objects.start()
            caps = self.objects.caps
            log.info("Entrenar objetos: saca fotos de videos%s", (
                f", pre-marca y entrena en {caps.get('device')}" if caps.get("ultra") else
                " (sin Ultralytics: no entrena; instalar con ENTRENAR=si)"))
        model = cfg.get("filter_model")
        if (model or {}).get("id") != self._scorer_id:
            self.scorer = Scorer.maybe(model)
            self._scorer_id = (model or {}).get("id")
            for w in self.workers.values():  # nuevo modelo: reiniciar workers para usarlo
                w.fingerprint = ""
            log.info("Modelo de filtro: %s", self._scorer_id or "ninguno (se alertan todos los eventos)")

        self._last_cfg = cfg
        cams = [c for c in cfg.get("cameras", []) if c.get("enabled", True)]
        self._cams_cfg = {c["id"]: c for c in cams}
        # horario del local: con el local cerrado la cámara hace lo que diga «fuera de horario»
        modes = {c["id"]: effective_mode(c) for c in cams}
        closed = {cid for cid, m in modes.items() if m is None or m != (self._cams_cfg[cid].get("mode") or "vivo")}
        for cid in closed - self._closed:
            log.info("%s: local cerrado, %s", self._cams_cfg[cid]["name"],
                     "escuchando solo las alarmas del grabador" if modes[cid] else "no se mira hasta que abra")
        for cid in self._closed - closed:
            if cid in self._cams_cfg:
                log.info("%s: abrió el local, vuelve a analizarse", self._cams_cfg[cid]["name"])
        self._closed = closed
        alarm_cams = any(m in ("alarmas", "alarmas_equipo") for m in modes.values())
        if alarm_cams:
            self._alarms_until = time.monotonic() + 600  # al abrir el local, 10 min más para las que quedaron
        if self.alarms is not None:
            self.alarms.active = alarm_cams or time.monotonic() < self._alarms_until
        if self.alarms is None and alarm_cams:
            self.alarms = AlarmRunner(self.client, self.model_path, self.data_dir / "alarmas", self.alarm_workers)
            self.alarms.start()
            log.info("Análisis de alarmas: activado (%d en paralelo)", self.alarm_workers)
        # cámaras cuyo grabador avisa las alarmas: un hilo escuchando por cámara
        listen = {c["id"]: c for c in cams if modes[c["id"]] == "alarmas_equipo"}
        for cid in list(self.listeners):
            lst = self.listeners[cid]
            if cid not in listen or lst.fingerprint != DeviceAlarmListener.fingerprint_of(listen[cid]):
                log.info("Dejando de escuchar alarmas de %s", lst.name)
                lst.stop()
                del self.listeners[cid]
        for cid, c in listen.items():
            if cid not in self.listeners:
                lst = DeviceAlarmListener(c, self.client)
                self.listeners[cid] = lst
                lst.start()
            else:
                self.listeners[cid].rename(c)  # (renombrar no corta la escucha)
        wanted = {c["id"]: c for c in cams if modes[c["id"]] == "vivo"}
        for cid in list(self.workers):
            w = self.workers[cid]
            if cid not in wanted or w.fingerprint != CameraWorker.fingerprint_of(wanted[cid]):
                log.info("Deteniendo cámara %s", w.name)
                w.stop()
                if self.window is None:
                    w.thread.join(15)
                else:  # con ventana no se espera: si el video estaba abriendo, la ventana quedaba sin responder
                    self._stopping.append(w)
                del self.workers[cid]
            else:
                if w.name != CameraWorker.display_name(wanted[cid]):  # la renombraron: sin cortar el video
                    log.info("Cámara %s ahora se llama %s", w.name, CameraWorker.display_name(wanted[cid]))
                    w.rename(wanted[cid])
                if w.analysis_fp != CameraWorker.analysis_of(wanted[cid]):  # solo cambiaron zonas o reglas
                    w.analysis_fp = CameraWorker.analysis_of(wanted[cid])
                    w.update_analysis(wanted[cid].get("analysis") or {})
        for cid, lw in self.live_workers.items():  # vivo de cámaras en modo alarmas: zonas nuevas en el dibujo
            if cid in self._cams_cfg:
                analysis = self._cams_cfg[cid].get("analysis") or {}
                try:
                    lw.streamer.zones = parse_zones(analysis.get("zones"))
                except ValueError:
                    pass
                lw.set_detection(analysis)  # y otra sensibilidad o «Personas lejos», sin volver a abrir el video
        self._broken = {cid: v for cid, v in self._broken.items() if cid in wanted}
        for cid, c in wanted.items():
            if cid in self.workers:
                continue
            key = CameraWorker.fingerprint_of(c) + CameraWorker.analysis_of(c)
            if self._broken.get(cid, ("",))[0] == key:
                continue  # ya falló con esta misma configuración: se reintenta cuando la cambien
            try:
                det = self._detector(c.get("detector", "yolo"), c)
            except Exception as exc:
                log.error("Cámara %s: no se pudo crear el detector: %s", c["name"], exc)
                continue
            # modo central: cada cámara trae el modelo de su cliente; si no, se usa el del agente
            try:
                scorer = Scorer.maybe(c["filter_model"]) if c.get("filter_model") is not None else self.scorer
                w = CameraWorker(c, det, scorer, self.outbox, self.client, self.clip_pool, cfg.get("settings", {}),
                                 metrics_queue=self.metrics_queue)
            except Exception as exc:  # noqa: BLE001 - una cámara mal configurada no frena a las demás
                # (zonas, reglas o gestos que esta versión no entiende, conexión incompleta...)
                log.error("Cámara %s: configuración inválida, no se analiza hasta que la corrijan: %s",
                          c.get("name", cid), exc)
                self._broken[cid] = (key, f"Configuración inválida: {exc}")
                continue
            self._broken.pop(cid, None)
            self.workers[cid] = w
            w.start()
            log.info("Iniciada cámara %s", c["name"])

    def _call(self, key: str, fn: Callable[[], object] | None) -> tuple[bool, object] | None:
        """Un pedido al servidor. Con ventana corre en otro hilo: devuelve None mientras sigue en curso (`fn` se usa
        solo para empezarlo) y (True, resultado) o (False, excepción) cuando terminó. Sin ventana, en el momento."""
        if self._net is None:
            try:
                return True, fn()
            except Exception as exc:  # noqa: BLE001 - lo decide quien llama
                return False, exc
        fut = self._jobs.get(key)
        if fut is None:
            if fn is None:
                return None
            self._jobs[key] = self._net.submit(fn)
            return None
        if not fut.done():
            return None
        del self._jobs[key]
        exc = fut.exception()
        return (False, exc) if exc is not None else (True, fut.result())

    def run(self) -> None:
        self.outbox.start()
        last_cfg = last_status = -1e9
        last_schedule = last_metrics = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now - last_schedule >= SCHEDULE_EVERY_SECONDS and self._last_cfg is not None:
                last_schedule = now
                self.apply_config(self._last_cfg)  # abre o cierra cámaras según el horario, sin pedir nada
            if now - last_metrics >= METRICS_EVERY_SECONDS:
                last_metrics = now
                self.clip_pool.submit(self.metrics_queue.flush)
            if self._force_config:
                self._force_config = False
                last_cfg = -1e9
            res = (self._call("config", self.client.config)
                   if now - last_cfg >= CONFIG_EVERY_SECONDS or "config" in self._jobs else None)
            if res is not None:
                ok, val = res
                if ok:
                    self.apply_config(val)
                    last_cfg = now
                    if self.window is not None and self.on_demand:
                        self._viewing_shown = -1  # vuelve a escribir «mirando N» (borra «sin conexión»)
                    elif self.window is not None:
                        n = len(self._cams_cfg)
                        if not n and self.analysis_mode == "servidores":
                            self.window.set_status(f"{self.pc_name} · solo revisa: las cámaras las analizan "
                                                   "las máquinas de análisis")
                        else:
                            self.window.set_status(f"{self.pc_name} · analizando {n} cámara{'s' if n != 1 else ''}")
                elif isinstance(val, httpx.HTTPStatusError):
                    if val.response.status_code == 401:
                        log.error("Esta PC ya no está vinculada (la borraron del panel o cambió la clave).")
                        if self._ask_login("Esta PC ya no está vinculada. Entrá de nuevo con tu usuario."):
                            last_cfg = -1e9
                            continue
                    else:
                        log.warning("No se pudo obtener la configuración: %s", val)
                    last_cfg = now - CONFIG_EVERY_SECONDS + 15
                elif isinstance(val, httpx.HTTPError):
                    log.warning("Servidor no disponible (%s); las cámaras siguen funcionando", val)
                    if self.window is not None:
                        self.window.set_status(("" if self.on_demand else f"{self.pc_name} · ")
                                               + "sin conexión con el servidor (reintentando)", ok=False)
                    last_cfg = now - CONFIG_EVERY_SECONDS + 15
                else:
                    raise val
            if self._logout_requested:
                self._logout_requested = False
                self.apply_config({"cameras": []})  # deja de mirar las cámaras hasta volver a entrar
                if self._ask_login(None):
                    last_cfg = -1e9
                    continue
            res = None
            if "status" in self._jobs:
                res = self._call("status", None)
            elif now - last_status >= STATUS_EVERY_SECONDS:
                last_status = now
                payload = {"cameras": [w.status() for w in self.workers.values()]
                           + [l.status() for l in self.listeners.values()]
                           + [{"camera_id": cid, "state": "error", "error": why}
                              for cid, (_, why) in self._broken.items()]
                           + [{"camera_id": cid, "state": "fuera_de_horario"}
                              for cid in self._closed if cid not in self.listeners],
                           "live": self.live_ids(),
                           # (la app dice la suya: así se sabe quién falta actualizar)
                           "outbox_pending": self.outbox.pending(),
                           "version": f"app {actualizar.VERSION}" if self.on_demand else VERSION,
                           **(self.alarms.status() if self.alarms else {}),
                           **self.machine_status()}
                res = self._call("status", lambda p=payload: self.client.status(p))
            if res is not None:
                ok, resp = res
                if ok:
                    self.apply_live(resp.get("live") or [])
                    # cambió algo (cámaras, zonas, horario) o el reparto le dio o le sacó cámaras: pedir ya
                    rev, ids = resp.get("rev"), resp.get("cameras")
                    if (rev is not None and self._rev is not None and str(rev) != self._rev) or \
                            (isinstance(ids, list) and set(ids) != self._cfg_ids):
                        self._force_config = True
                    self._note_changes(resp)
                elif not isinstance(resp, httpx.HTTPError):
                    raise resp
            if self.on_demand and self.window is not None:
                self._demand_tick(now)
            if self.window is not None:
                self.window.set_cameras(self.window_cameras())
                if self.on_demand:
                    note = "" if self.window.selected_ids() else "Hacé clic en una cámara para verla."
                elif self._cams_cfg:
                    note = ""
                elif self.analysis_mode == "servidores":
                    note = ("Las cámaras se analizan en las máquinas de análisis (en la nube): esta PC solo revisa "
                            "las alertas (pestaña Alertas).")
                else:
                    note = "Esta PC no tiene cámaras para analizar."
                self.window.refresh(self.window_tiles(self.window.selected_ids()), note or " ")
                if not self.window.pump(40):
                    log.info("Ventana cerrada: %s se detiene", NOMBRE)
                    self.window = None
                    self.stop()
            else:
                self._stop.wait(1.0)
        self.shutdown()

    def _note_changes(self, resp: dict) -> None:
        """Otro usuario (o la web) cambió clientes, cámaras o zonas, o llegó o se revisó una alerta: la lista de «En
        vivo», las zonas de lo que se está mirando y las pestañas se ponen al día solas (como mucho a los
        STATUS_EVERY_SECONDS, sin pedidos de más: viene en la respuesta del estado)."""
        changed: set[str] = set()
        # («clips»: a alguna alerta le llegó su clip, o el del grabador reemplazó al de la máquina)
        for key, kind in (("rev", "config"), ("alerts_rev", "alerts"), ("clips_rev", "clips")):
            val = resp.get(key)
            if val is None:
                continue
            old, self._seen[key] = self._seen.get(key), str(val)
            if old is not None and old != str(val):
                changed.add(kind)
        if "config" in changed:
            self._catalog_at = -1e9
            self._views_stale = True
        if changed and self.on_remote_change is not None:
            try:
                self.on_remote_change(changed)
            except Exception:  # noqa: BLE001 - una pestaña que falla no frena el análisis ni la ventana
                log.exception("No se pudo poner al día la app con los cambios del servidor")

    def refresh_config(self) -> None:
        """Pedir ya la configuración (se guardaron cámaras, zonas o reglas en la app). Las cámaras que se están mirando
        con la IA de esta PC («En vivo») toman las zonas nuevas enseguida y empiezan a contar con ellas."""
        self._force_config = True
        self._catalog_at = -1e9
        self._views_stale = True

    # ---- «En vivo» de la app: mirar sin analizar ----
    def _demand_tick(self, now: float) -> None:
        """La lista de «En vivo» son todas las cámaras; las elegidas se abren solo para mirar. Al entrar se le
        avisa al servidor que esta PC no analiza nada (por si le quedó algo asignado de antes)."""
        res = None
        if "catalog" in self._jobs:
            res = self._call("catalog", None)
        elif now - self._catalog_at >= CATALOG_EVERY_SECONDS and not self.only_alerts:
            self._catalog_at = now
            res = self._call("catalog", self.client.catalog)
        if res is not None:
            ok, val = res
            if ok:
                self._catalog = val
            else:
                log.debug("No se pudo traer la lista de cámaras: %s", val)
        if self._watch_sent is None and not self._watch_busy and now >= self._watch_retry_at:
            self._watch_busy = True
            self.clip_pool.submit(self._send_watch, set())
        chosen = self.window.selected_ids() & {c["id"] for c in self._catalog} if self._catalog else set()
        ai = bool(getattr(self.window, "ai_view", lambda: False)())
        if ai != self._ai_view:  # se tocó la casilla: se vuelven a abrir las que se están mirando, con o sin IA
            self._ai_view = ai
            for v in self.viewers.values():
                v.stop()
            self.viewers.clear()
        while True:  # llegó cómo conectarse a cámaras elegidas
            try:
                cfgs, asked = self._view_ready.get_nowait()
            except queue.Empty:
                break
            self._view_gone |= asked - {c["id"] for c in cfgs}
            for cfg in cfgs:
                if cfg["id"] in chosen and cfg["id"] not in self.viewers and not self._asleep:
                    v = self._viewer(cfg, ai)
                    v.start()
                    self.viewers[cfg["id"]] = v
        # con otra pestaña a la vista (o la app minimizada) las cámaras abiertas no se analizan ni se dibujan, y al rato
        # se les cierra el video; al volver se abren solas (30 dic: seguían usando la placa de video detrás de
        # «Alertas», donde la IA también analiza los clips)
        shown = bool(getattr(self.window, "live_visible", lambda: True)())
        if shown:
            self._hidden_since = None
        elif self._hidden_since is None:
            self._hidden_since = now
        self._asleep = not shown and now - self._hidden_since >= HIDE_STOP_S
        for v in self.viewers.values():
            v.active = shown
        for cid in list(self.viewers):
            if self._asleep or cid not in chosen:
                self.viewers.pop(cid).stop()  # no se espera: la ventana sigue respondiendo
        self._refresh_views()
        self._view_gone &= chosen
        missing = chosen - set(self.viewers) - self._view_pending - self._view_gone if shown else set()
        if missing and now >= self._view_retry_at and now - self.window.selected_at >= 0.5:
            self._view_pending |= missing
            self.clip_pool.submit(self._fetch_view, missing)
        if len(self.viewers) != self._viewing_shown:
            self._viewing_shown = len(self.viewers)
            n = self._viewing_shown
            self.window.set_status("Conectado" + (f" · viendo {n} cámara{'s' if n != 1 else ''}" if n else ""))
            cierres.note(en_vivo=f"{n} cámara{'s' if n != 1 else ''}{' con la IA' if ai else ''}" if n else None)

    def _refresh_views(self) -> None:
        """Zonas y reglas nuevas para las cámaras que se miran con la IA (se guardaron en la app): se piden de nuevo y
        se aplican sin cortar el video."""
        while True:
            try:
                cfgs = self._view_updates.get_nowait()
            except queue.Empty:
                break
            for cfg in cfgs:
                v = self.viewers.get(cfg.get("id"))
                if v is not None and cfg.get("private") and not isinstance(v, (PrivateViewWorker, RemoteView)):
                    # la cámara pasó a identidad reservada mientras se la miraba: se vuelve a abrir con las caras
                    # tapadas (lo que se veía se corta ya)
                    v.stop()
                    nv = self._viewer(cfg, self._ai_view)
                    nv.start()
                    self.viewers[cfg["id"]] = nv
                    continue
                if (isinstance(v, ViewWorker) and "connection" in cfg
                        and getattr(v, "conn_key", None) not in (None, conn_key(cfg))):
                    # cambió cómo se conecta (otra clave, puerto o canal): se vuelve a abrir ya. Sobre todo tras una
                    # clave rechazada, que no se reintenta sola por 30 minutos (`cameras.AUTH_HOLD_S`)
                    v.stop()
                    nv = self._viewer(cfg, self._ai_view)
                    nv.start()
                    self.viewers[cfg["id"]] = nv
                elif isinstance(v, AIViewWorker):
                    v.set_analysis(cfg.get("analysis") or {}, cfg.get("process_fps"))
        if not self._views_stale:
            return
        self._views_stale = False
        ids = sorted(cid for cid, v in self.viewers.items() if isinstance(v, ViewWorker))
        if ids:
            self.clip_pool.submit(self._fetch_view_update, ids)

    def _fetch_view_update(self, ids: list[int]) -> None:
        try:
            self._view_updates.put(self.client.view(ids))
        except httpx.HTTPError as exc:
            log.warning("No se pudieron traer las zonas nuevas de las cámaras que se miran (%s)", exc)

    def _viewer(self, cfg: dict, ai: bool):
        """Cómo se mira una cámara: con la IA de esta PC (abre el video del grabador y le aplica YOLO, postura,
        zonas y gestos sin guardar nada), con la imagen que sube la máquina que la analiza, o tal cual."""
        if cfg.get("private"):
            # identidad reservada (plan «Prevenir acoso»): siempre con las caras tapadas. Sin «Ver con la IA», la
            # imagen que sube la máquina (ya tapada); si no, el video del grabador con el filtro de caras de esta PC
            # (sin los recuadros de la IA: lo que se muestra pasó entero por el filtro)
            if not ai and cfg.get("analyzed") and self.beat:
                return RemoteView(cfg, self.beat, self.server)
            return PrivateViewWorker(cfg, lambda: self._detector("yolo", {}), build_pose)
        if ai:
            return AIViewWorker(cfg, lambda: self._detector("yolo", cfg), build_pose)
        if cfg.get("analyzed") and self.beat:
            return RemoteView(cfg, self.beat, self.server)
        return ViewWorker(cfg)

    def _fetch_view(self, ids: set[int]) -> None:
        try:
            self._view_ready.put((self.client.view(sorted(ids)), ids))
        except httpx.HTTPError as exc:
            log.warning("No se pudieron abrir las cámaras para mirar (%s); se reintenta", exc)
            self._view_retry_at = time.monotonic() + 5
        finally:
            self._view_pending -= ids

    def _send_watch(self, ids: set[int]) -> None:
        try:
            self.client.watch(sorted(ids))
            self._watch_sent = ids
            self._force_config = True
            self._catalog_at = -1e9
        except httpx.HTTPError as exc:
            log.warning("No se pudo avisar al servidor qué cámaras tiene esta PC (%s); se reintenta", exc)
            self._watch_retry_at = time.monotonic() + 10
        finally:
            self._watch_busy = False

    def _demand_state(self, c: dict) -> str:
        v = self.viewers.get(c["id"])
        if v is not None:
            return v.text()
        if c["id"] in self._view_gone:
            return "No disponible"
        if self.window is not None and c["id"] in self.window.selected_ids():
            return "En pausa" if self._asleep else "Abriendo..."
        if c.get("on_servers"):
            return "Se analiza"  # (en qué máquina está en «Clientes»: acá la columna es angosta)
        return ""

    def live_frame(self, cam_id: int):
        """El último cuadro, sin dibujos, de la cámara si se está mirando ahora en «En vivo» (para marcar zonas sin
        pedirle otra transmisión al grabador). None si no se está mirando o todavía no llegó imagen."""
        if self.is_private(cam_id):
            return None  # identidad reservada: no hay cuadro sin tapar para dar (`snap` lo saca y lo tapa)
        v = self.viewers.get(cam_id)
        raw = getattr(v, "raw", None) if v is not None and v.state == "en_linea" else None
        return None if raw is None else raw.copy()

    def is_private(self, cam_id: int) -> bool:
        """La cámara es de identidad reservada (plan «Prevenir acoso»), según la lista de «En vivo»."""
        return any(c.get("id") == cam_id and c.get("private") for c in getattr(self, "_catalog", None) or ())

    def hide_faces(self, frame):
        """Una copia de la foto con las caras tapadas (con el detector y la postura de la app); si no se puede,
        toda la imagen irreconocible. Nunca devuelve la foto tal cual."""
        from core import caras

        try:
            return caras.censor_photo(frame, self._detector("yolo", {}), build_pose())
        except Exception:  # noqa: BLE001 - (sin el modelo de personas no hay cómo tapar)
            log.exception("No se pudieron tapar las caras de la foto: va toda la imagen tapada")
            return caras.hide_all(frame)

    def snap(self, cam_id: int):
        """Una foto de ahora de la cámara, lista para mostrar o guardar (`nombres.snap`): (imagen, si es de identidad
        reservada, y entonces viene con las caras tapadas). Corre en otro hilo."""
        from .nombres import snap

        return snap(self, cam_id)

    def tune_setup(self, cam_id: int) -> tuple[dict, Detector]:
        """«Ajustar» en la app: lo que hace falta para analizar una cámara en esta PC (configuración y detector).
        Corre en otro hilo: armar el detector la primera vez tarda unos segundos."""
        info = self.client.tune(cam_id)
        cam = info["camera"]
        return info, self._detector(cam.get("detector") or "yolo", cam)

    def local_probe(self, cam_id: int) -> dict | None:
        """Prueba la cámara DESDE ESTA PC (página del grabador + video). Las que no analiza esta PC (en la app, todas)
        piden la conexión como para mirarlas. None = no se puede desde acá (Hik-Connect: la prueba el servidor)."""
        c = self._cams_cfg.get(cam_id)
        if c is None and self.client is not None and hasattr(self.client, "view"):
            try:
                c = next((x for x in self.client.view([cam_id]) if x.get("id") == cam_id), None)
            except Exception as exc:  # noqa: BLE001 - sin conexión: que la pruebe el servidor
                log.debug("No se pudo pedir la conexión de la cámara %s: %s", cam_id, exc)
                return None
        if c is None or (c.get("connection") or {}).get("brand") == "hikconnect":
            return None
        from .cameras import build_camera, probe, test_stream
        cam = build_camera(c["connection"])
        info = probe(cam)
        try:
            video = test_stream(cam, getattr(cam, "detect_stream", None) or "sub", explain=True)
        except Exception as exc:  # noqa: BLE001
            video = {"ok": False, "error": str(exc)}
        return {"http": info, "video": video, "rtsp_url": cam.redacted(cam.live_url())}

    def machine_status(self) -> dict:
        """Lo que informa una máquina de análisis: capacidad, instancia y cuánto está usando la placa."""
        if not self.machine:
            return {}
        from core.detectors import session_stats

        frames, batch = session_stats()
        now = time.monotonic()
        secs, self._stats_at = max(now - self._stats_at, 1e-3), now
        fresh, self._fresh = self._fresh, False
        if getattr(self, "_cpu_meter", None) is None:
            from .consumo import CpuMeter

            self._cpu_meter = CpuMeter()
        cpu = self._cpu_meter.sample(sum(w.cpu_read_s for w in getattr(self, "workers", {}).values()))
        return {"capacity": self.machine.get("capacity"), "instance_id": self.machine.get("instance_id"),
                "frames_per_s": round(frames / secs, 1), "batch_avg": round(batch, 2),
                # en qué se va el procesador de este proceso, por grupo de hilos (procesadores enteros)
                **({"cpu": cpu} if cpu else {}),
                # qué trabajos de «Entrenar objetos» puede hacer (solo el proceso que los toma)
                **({"objects": self.objects.caps} if getattr(self, "objects", None) else {}),
                **({"fixed": True} if self.machine.get("fixed") else {}),  # siempre prendida: no se vacía ni se apaga
                **({"fresh": True} if fresh else {})}

    def object_caps(self) -> dict:
        if self._object_caps is None:
            from .objetos_maquina import capabilities

            self._object_caps = capabilities()
        return self._object_caps

    def leave(self, reason: str, drain_s: float = 60.0) -> None:
        """La nube va a sacar esta máquina: el servidor pasa sus cámaras a las otras ya (sin esperar los 90 s que
        tarda en darla por caída), se sueltan las transmisiones y se manda lo que quede en la cola mientras dé el
        tiempo (`drain_s`; AWS avisa 2 minutos antes)."""
        self.left = reason
        try:
            self.client.leaving(reason)
            log.warning("%s: el servidor ya pasó sus cámaras a otras máquinas", reason)
        except httpx.HTTPError as exc:
            log.warning("%s; no se pudo avisar al servidor (%s): sus cámaras pasan a otras en 90 s", reason, exc)
        self._drain_until = time.monotonic() + drain_s
        self.stop()

    def _request_logout(self) -> None:
        self._logout_requested = True

    def _ask_login(self, error: str | None) -> bool:
        """Vuelve a pedir usuario y clave (ventana) o, en una máquina de análisis, se vuelve a dar de alta con
        la clave de máquinas. True si quedó vinculada con un token nuevo."""
        if self.relogin is None:
            return False
        token = self.relogin(error)
        if not token:
            self.stop()
            return False
        self.client.http.headers["X-Agent-Token"] = token
        log.info("PC vinculada de nuevo")
        return True

    # ---- ventana de la PC central ----
    def _cam_state(self, cid: int) -> str:
        w = self.workers.get(cid)
        lw = self.live_workers.get(cid)
        if w is not None:
            txt = ESTADOS.get(w.state, w.state)
            if w.state == "en_linea" and w.fps:
                txt += f" · {w.fps:.0f} fps"
                if w.idle_pct:
                    txt += f" · {w.idle_pct:.0%} quieta"
            return (txt + (" · solo métricas" if w.metrics_only else "")
                    + (" · con gestos" if w.analyzer.gestures else ""))
        if cid in self._broken:
            return "Error: " + self._broken[cid][1]
        if lw is not None and lw.thread.is_alive():
            return "En vivo (panel)"
        if cid in self.listeners:
            lst = self.listeners[cid]
            return ESTADOS.get(lst.state, lst.state) + (" (local cerrado)" if cid in self._closed else "")
        if cid in self._closed:
            return self._closed_text(cid)
        return "Escuchando alarmas"

    def _closed_text(self, cid: int) -> str:
        at = reopens_at(self._cams_cfg.get(cid) or {})
        if at is None:
            return "Local cerrado"
        days = (at.date() - datetime.now(at.tzinfo).date()).days
        when = f"{at:%H:%M}" if days == 0 else ("mañana " if days == 1 else f"{at:%d/%m} ") + f"{at:%H:%M}"
        return f"Local cerrado · vuelve {when}"

    def window_cameras(self) -> list[tuple[int, str, str, str]]:
        """Para la lista de la izquierda: (id, cliente, nombre, estado). En la app de escritorio, todas las cámaras;
        si no, las asignadas a esta PC."""
        if self.on_demand:
            return [(c["id"], c.get("client_name") or "", c["name"], self._demand_state(c)) for c in self._catalog]
        return [(cid, c.get("client_name") or "", c["name"], self._cam_state(cid))
                for cid, c in sorted(self._cams_cfg.items(), key=lambda kv: (kv[1].get("client_name") or "", kv[1]["name"]))]

    def window_tiles(self, ids: set[int]) -> list:
        """Celdas del mosaico: solo las cámaras elegidas; las demás no gastan en dibujar recuadros."""
        if self.on_demand:  # «En vivo» de la app: las que se están mirando
            out = []
            for c in self._catalog:
                if c["id"] in ids:
                    v = self.viewers.get(c["id"])
                    out.append((f"{c.get('client_name') or ''} · {c['name']}", v.display if v else None,
                                v.text() if v else "Abriendo..."))
            return out
        tiles = []
        for cid, c in sorted(self._cams_cfg.items()):
            w = self.workers.get(cid)
            lw = self.live_workers.get(cid)
            target = w if w is not None else (lw if lw is not None and lw.thread.is_alive() else None)
            if target is not None:
                target.show_window = cid in ids
            if cid not in ids:
                continue
            name = f"{c.get('client_name', '')} · {c['name']}" if c.get("client_name") else c["name"]
            if w is not None:
                tiles.append((name, w.display, {"en_linea": "Conectando...", "sin_conexion": "Sin conexion con el grabador",
                                                 "reconectando": "Reconectando...", "error": "Error: " + str(w.error or "")}
                              .get(w.state, w.state)))
            elif lw is not None and lw.thread.is_alive():
                tiles.append((name, lw.display, "Abriendo el stream..."))
            elif cid in self._broken:
                tiles.append((name, None, "Error: " + self._broken[cid][1]))
            elif cid in self._closed and cid not in self.listeners:
                tiles.append((name, None, self._closed_text(cid) + " (no se gasta video ni análisis)"))
            else:
                tiles.append((name, None, "Escuchando alarmas del grabador (video solo cuando alguien mira desde el panel)"))
        return tiles

    # ---- vista en vivo ----
    def live_ids(self) -> list[int]:
        ids = [w.id for w in self.workers.values() if w.live.active]
        ids += [lw.id for lw in self.live_workers.values() if lw.active]
        return ids

    def apply_live(self, ids: list[int]) -> None:
        """El servidor dice qué cámaras tienen a alguien mirando: se extiende el vivo de cada una."""
        for cid in ids:
            if cid in self.workers:  # modo vivo: el worker ya tiene el cuadro analizado
                self.workers[cid].live.extend(LIVE_EXTEND_SECONDS)
                continue
            lw = self.live_workers.get(cid)
            if lw is not None and lw.thread.is_alive():
                lw.extend(LIVE_EXTEND_SECONDS)
                continue
            c = self._cams_cfg.get(cid)
            if c is None:
                continue
            if c.get("private"):
                continue  # identidad reservada: sin analizarla en vivo no hay imagen con las caras tapadas que mandar
            try:
                lw = LiveWorker(c, self._detector(c.get("detector", "yolo"), c), self.client)
            except Exception as exc:
                log.error("Vivo de %s: no se pudo crear el detector: %s", c["name"], exc)
                continue
            lw.extend(LIVE_EXTEND_SECONDS)
            self.live_workers[cid] = lw
            lw.start()
            log.info("Vivo de %s: alguien lo está mirando, abriendo el stream", lw.name)
        for cid in list(self.live_workers):
            if not self.live_workers[cid].thread.is_alive():
                del self.live_workers[cid]
        self._stopping = [w for w in self._stopping if w.thread.is_alive()]

    def stop(self) -> None:
        self._stop.set()

    def shutdown(self) -> None:
        if self._net is not None:
            self._net.shutdown(wait=False, cancel_futures=True)
        for v in self.viewers.values():
            v.stop()
        end = time.monotonic() + 2.0  # que la IA termine el cuadro que está mirando (ver `AlertPlayer.shutdown`)
        for v in self.viewers.values():
            t = getattr(v, "ai_thread", None)
            if t is not None and t.is_alive():
                t.join(max(0.0, end - time.monotonic()))
        if self.on_demand and self._watch_sent:
            try:
                self.client.watch([])
            except httpx.HTTPError:
                pass
        if self.imports:
            self.imports.stop()
        if self.objects:
            self.objects.stop()
        if self.alarms:
            self.alarms.stop()
        for lst in self.listeners.values():
            lst.stop()
        for lw in self.live_workers.values():
            lw.stop()
        for w in self.workers.values():
            w.stop()
        for w in list(self.workers.values()) + self._stopping:
            w.thread.join(15)
        self.metrics_queue.flush()  # lo último medido
        self.clip_pool.shutdown(wait=True)
        while time.monotonic() < self._drain_until and self.outbox.pending():  # Spot: mandar lo que se pueda
            self.outbox._wake.set()
            time.sleep(1.0)
        self.outbox.stop()


SERVIDOR_POR_DEFECTO = "https://analitica-critica.vercel.app"
# direcciones viejas del servidor: el 29 oct se borró «vigia-three-ashy» (decía vigia) y quedó la de arriba. Una PC o
# máquina que tenga guardada una vieja pasa sola a la nueva (y agente.env se corrige).
SERVIDORES_VIEJOS = ("https://vigia-three-ashy.vercel.app",)
ARCHIVO_CONFIG = "agente.env"


def base_dir() -> Path:
    """Carpeta donde vive el programa: la del .exe si está empaquetado, si no la del repo."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def home_dir() -> Path:
    """Dónde guarda la app su configuración (agente.env) y sus datos (agent_data). En Windows y con Python, junto al
    programa, como siempre. En Mac (2 dic) la app es una carpeta «Analítica Crítica.app» que no se puede escribir (si se
    abre desde Descargas, macOS la corre desde un lugar de solo lectura) y al actualizarse se reemplaza entera: lo
    suyo va en ~/Library/Application Support/Analítica Crítica, que queda entre versiones."""
    if getattr(sys, "frozen", False) and sys.platform == "darwin":
        path = Path.home() / "Library" / "Application Support" / NOMBRE
        path.mkdir(parents=True, exist_ok=True)
        return path
    return base_dir()


def bundled_model() -> Path | None:
    """Modelo ONNX que viene dentro del .exe (PyInstaller lo descomprime en sys._MEIPASS)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "models" / "personas.onnx"
        if cand.exists():
            return cand
    return None


def read_env_file(path: Path) -> dict[str, str]:
    """Lee `CLAVE=valor` por línea (sin comillas ni comentarios complicados)."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def servidor_actual(url: str | None) -> str | None:
    """La dirección del servidor de ahora si `url` es una vieja (ver SERVIDORES_VIEJOS); si no, la misma."""
    if url and url.strip().rstrip("/").lower() in SERVIDORES_VIEJOS:
        return SERVIDOR_POR_DEFECTO
    return url


def corregir_servidor(cfg_path: Path) -> None:
    """Si agente.env tiene guardada una dirección vieja del servidor, la cambia por la de ahora (lo demás queda)."""
    values = read_env_file(cfg_path)
    old = values.get("VIGIA_SERVER")
    if not old or servidor_actual(old) == old:
        return
    values["VIGIA_SERVER"] = servidor_actual(old)
    try:
        write_env_file(cfg_path, values)
        log.info("Servidor cambiado en %s: %s → %s", cfg_path.name, old, values["VIGIA_SERVER"])
    except OSError as exc:
        log.warning("No se pudo corregir el servidor en %s: %s", cfg_path, exc)


def write_env_file(path: Path, values: dict[str, str]) -> None:
    lines = [f"# Configuración de {NOMBRE}. Borrá este archivo para volver a pedir los datos."]
    lines += [f"{k}={v}" for k, v in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pedir_datos_interactivo(cfg_path: Path, server: str | None, token: str | None,
                            verify: bool | str = True) -> tuple[str, str]:
    """Sin ventana: si falta el token y hay una consola, pide usuario y clave de administrador (o un
    token pegado a mano) y guarda lo obtenido en agente.env."""
    if not sys.stdin or not sys.stdin.isatty():
        return server or "", token or ""
    import getpass

    print(f"{NOMBRE} · PC central: configuración inicial (se guarda en {cfg_path})")
    if not server:
        server = input(f"Servidor [{SERVIDOR_POR_DEFECTO}]: ").strip() or SERVIDOR_POR_DEFECTO
    pc_name = default_pc_name()
    while not token:
        user = input("Usuario administrador (o pegá un token de agente): ").strip()
        if not user:
            continue
        if len(user) > 30 and " " not in user:  # pegaron un token
            token = user
            break
        pwd = getpass.getpass("Clave: ")
        try:
            token = login_pc(server, user, pwd, pc_name, verify=verify)["token"]
        except ValueError as exc:
            print(f"No se pudo: {exc}")
    write_env_file(cfg_path, {"VIGIA_SERVER": server, "VIGIA_AGENT_TOKEN": token, "VIGIA_PC_NAME": pc_name})
    print("Guardado. La próxima vez arranca solo.\n")
    return server, token


def setup_logging(data_dir: Path, verbose: bool) -> None:
    """Registro a archivo (agent_data/vigia.log, rota en 3 x 1 MB) y a la consola si la hay."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(data_dir / "vigia.log", maxBytes=1_000_000, backupCount=3,
                                                  encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        pass
    if sys.stderr is not None:  # el .exe sin consola no tiene stderr
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)


CRASH_FILE = cierres.CRASH_FILE  # lo que escribe faulthandler si el programa se cae sin aviso
_crash_upto: int | None = None  # cuánto medía ese archivo antes de este arranque (lo de antes: de otras veces)
AI_MARK = "cargando-ia.txt"  # existe mientras se carga la IA al abrir: si quedó, la vez anterior se cerró ahí
AI_CPU_FLAG = "ia-en-procesador.txt"  # la IA de esta PC va en el procesador (la placa de video la cerraba)


def watch_crashes(data_dir: Path) -> None:
    """Que un cierre «de la nada» deje rastro (pedido del dueño, 17 nov: «cuando hago doble clic se cierra de la
    nada»): un error de Python queda en vigia.log y en un mensaje; una caída de una librería (la placa de video,
    OpenCV) no pasa por Python, así que faulthandler escribe dónde fue en `cierres-inesperados.txt`."""
    import faulthandler

    global _crash_upto
    try:
        _crash_upto = (data_dir / CRASH_FILE).stat().st_size
    except OSError:
        _crash_upto = 0
    try:
        f = open(data_dir / CRASH_FILE, "a", encoding="utf-8")  # noqa: SIM115 - queda abierto mientras corre
        f.write(f"--- arranque {datetime.now():%Y-%m-%d %H:%M:%S} (versión {actualizar.VERSION})\n")
        f.flush()
        faulthandler.enable(file=f, all_threads=True)
    except (OSError, RuntimeError, ValueError):
        pass

    def on_thread_error(args) -> None:
        log.error("Error en el hilo %s", getattr(args.thread, "name", "?"),
                  exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
    threading.excepthook = on_thread_error


def crashed_in_ai(data_dir: Path) -> bool:
    """¿La vez anterior, con esta misma versión, el programa se cerró de golpe adentro del modelo (la placa de video)?
    Hacen falta las dos cosas: que no haya cerrado bien (quedó la marca `en-marcha.json`) y que el hilo que falló, según
    lo que escribió faulthandler, estuviera adentro del modelo. Lo que pasó con versiones anteriores no cuenta: la 1.66 arregló su causa."""
    try:
        if not (data_dir / cierres.RUN_FILE).exists():
            return False
        with open(data_dir / CRASH_FILE, "rb") as f:
            end = _crash_upto if _crash_upto is not None else os.fstat(f.fileno()).st_size
            f.seek(max(0, end - 60_000))
            text = f.read(max(0, end - f.tell())).decode("utf-8", "replace")
    except OSError:
        return False
    last = text.rfind(cierres.START_MARK)  # (lo que escribió el arranque anterior, y solo ese)
    if last < 0:
        return False
    head, _, body = text[last:].partition("\n")
    if f"(versión {actualizar.VERSION})" not in head:
        return False
    # el hilo que falló es «Current thread» (los demás también salen, y la IA casi siempre está andando en alguno)
    _, found, failed = body.partition("Current thread")
    return "onnxruntime" in (failed.split("\n\n")[0] if found else body)


def ai_on_cpu_if_it_crashed(data_dir: Path) -> None:
    """Si la vez anterior el programa se cerró mientras cargaba la IA (en Windows, DirectML con algunos drivers de
    placa de video tira abajo el proceso sin ningún mensaje) o usándola (`crashed_in_ai`), desde ahora la IA de esta PC
    va en el procesador: anda más lento pero no se cierra. Para volver a probar la placa de video, borrar
    `ia-en-procesador.txt`."""
    mark, flag = data_dir / AI_MARK, data_dir / AI_CPU_FLAG
    try:
        if crashed_in_ai(data_dir):
            flag.write_text("La IA va en el procesador: la placa de video cerró el programa.\n"
                            "Para volver a probar con la placa de video, borrar este archivo.\n", encoding="utf-8")
            log.warning("La vez anterior la placa de video cerró el programa: desde ahora la IA usa el procesador")
        if mark.exists():
            flag.write_text("La IA se carga en el procesador: la placa de video cerraba el programa al abrir.\n"
                            "Para volver a probar con la placa de video, borrar este archivo.\n", encoding="utf-8")
            mark.unlink()
            log.warning("La vez anterior el programa se cerró cargando la IA: desde ahora usa el procesador")
        if flag.exists():
            os.environ["VIGIA_DISPOSITIVO"] = "procesador"
    except OSError:
        pass


def show_fatal(exc: BaseException, data_dir: Path | None) -> None:
    """Un error que cierra el programa al abrir: se dice en pantalla (sin consola no se ve nada) y dónde está el
    detalle."""
    where = f"\n\nEl detalle quedó en {data_dir / 'vigia.log'}" if data_dir else ""
    text = f"{NOMBRE} no pudo abrir:\n\n{type(exc).__name__}: {exc}{where}"
    try:
        arranque.cerrar()
    except Exception:  # noqa: BLE001
        pass
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, text, NOMBRE, 0x10)
            return
        except Exception:  # noqa: BLE001
            pass
    print(text, file=sys.stderr or sys.stdout)


def main() -> None:
    data_dir: Path | None = None
    try:
        data_dir = Path(os.getenv("VIGIA_AGENT_DATA") or read_env_file(Path(os.getenv(
            "VIGIA_AGENT_CONFIG", home_dir() / ARCHIVO_CONFIG))).get("VIGIA_AGENT_DATA") or home_dir() / "agent_data")
        _main()
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        log.exception("El programa se cerró por un error")
        # (no cerró bien: la marca queda, y la próxima vez que abra lo informa con este error)
        cierres.note(error=f"{type(exc).__name__}: {exc}")
        import atexit
        atexit.unregister(cierres.clean_exit)
        show_fatal(exc, data_dir)
        raise SystemExit(1) from exc


def _main() -> None:
    base, home = base_dir(), home_dir()
    cfg_path = Path(os.getenv("VIGIA_AGENT_CONFIG", home / ARCHIVO_CONFIG))
    env = {**read_env_file(cfg_path), **{k: v for k, v in os.environ.items() if k.startswith("VIGIA_")}}
    modelo_defecto = env.get("VIGIA_PERSON_MODEL") or str(bundled_model() or base / "models" / "personas.onnx")
    p = argparse.ArgumentParser(description=f"{NOMBRE}: análisis de cámaras Hikvision y Dahua")
    p.add_argument("--server", default=env.get("VIGIA_SERVER"), help="URL del servidor central")
    p.add_argument("--token", default=env.get("VIGIA_AGENT_TOKEN"), help="Token del agente (del panel)")
    p.add_argument("--data", default=env.get("VIGIA_AGENT_DATA", str(home / "agent_data")))
    p.add_argument("--model", default=modelo_defecto, help="Modelo ONNX de detección de personas")
    p.add_argument("--insecure", action="store_true", help="No verificar HTTPS (solo pruebas)")
    p.add_argument("--no-imports", action="store_true", help="No analizar videos importados en esta PC")
    p.add_argument("--alarm-workers", type=int, default=int(env.get("VIGIA_ALARM_WORKERS", "2")),
                   help="Alarmas que se bajan y analizan en paralelo")
    p.add_argument("--ventana", dest="ventana", action="store_true", default=None,
                   help="Mostrar la ventana con las cámaras y los recuadros (en el .exe viene activada)")
    p.add_argument("--sin-ventana", dest="ventana", action="store_false", help="Sin ventana (servidor sin pantalla)")
    p.add_argument("--clave-maquinas", default=env.get("VIGIA_POOL_KEY"),
                   help="Máquina de análisis: se da de alta sola con esta clave (app: Máquinas → «Más» → «Clave para máquinas nuevas»)")
    p.add_argument("--capacidad", type=float, default=float(env.get("VIGIA_CAPACIDAD") or 0) or None,
                   help="Máquina de análisis: cuántas cámaras de hurto a 5 fps aguanta")
    p.add_argument("--proceso", default=env.get("VIGIA_PROCESO"),
                   help="Máquina de análisis: número de proceso si corren varios en la misma máquina")
    p.add_argument("--fija", action="store_true",
                   default=(env.get("VIGIA_FIJA") or "").strip().lower() in ("1", "si", "sí", "true", "yes"),
                   help="Máquina de análisis siempre prendida (la de la reserva): el servidor no la vacía y el "
                        "encendedor no la apaga")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()
    if a.ventana is None:
        a.ventana = env.get("VIGIA_VENTANA", "1" if getattr(sys, "frozen", False) else "0") not in ("0", "no", "false")
    data_dir = Path(a.data)
    setup_logging(data_dir, a.verbose)
    watch_crashes(data_dir)
    renamed = actualizar.adopt_name()  # VigiaAgente.exe → «Analítica Crítica.exe» (una sola vez)
    if renamed is not None:
        arranque.cerrar()  # la copia nueva muestra la suya
        restart_app(renamed)  # se abre la copia con el nombre nuevo (que borra este archivo) y este proceso termina
        return
    threading.Thread(target=actualizar.cleanup_old, daemon=True).start()
    corregir_servidor(cfg_path)
    a.server = servidor_actual(a.server) or SERVIDOR_POR_DEFECTO
    verify = not a.insecure
    if a.ventana:
        liviano.gentle_process()
        arranque.aviso("Cargando la inteligencia artificial…", 77)
        ai_on_cpu_if_it_crashed(data_dir)
        mark = data_dir / AI_MARK
        try:
            mark.write_text("cargando la IA\n", encoding="utf-8")
        except OSError:
            pass
        preload_ai(a.model)
        mark.unlink(missing_ok=True)
        arranque.aviso("Abriendo la ventana…", 80)
        ventana = Ventana(data_dir / "ventana.json")
        if not ventana.failed:
            try:
                return run_app(a, env, cfg_path, data_dir, ventana, verify)
            finally:
                arranque.cerrar()
        log.warning("Sin ventana: sigue como servicio (solo análisis)")
    arranque.cerrar()
    if a.clave_maquinas:
        return run_machine(a, data_dir, verify)
    # sin ventana (servidor): solo analiza, con el token del agente
    pc_name = env.get("VIGIA_PC_NAME") or default_pc_name()
    if not a.token:
        a.server, a.token = pedir_datos_interactivo(cfg_path, a.server, a.token, verify=verify)
    if not a.token:
        p.error(f"Falta el token (entrá con --ventana, o VIGIA_AGENT_TOKEN, o el archivo {cfg_path})")
    agent = Agent(a.server, a.token, data_dir, a.model, verify=verify, process_imports=not a.no_imports,
                  alarm_workers=max(1, a.alarm_workers), window=False, pc_name=pc_name)
    signal.signal(signal.SIGTERM, lambda *_: agent.stop())
    signal.signal(signal.SIGINT, lambda *_: agent.stop())
    agent.run()


def run_machine(a, data_dir: Path, verify: bool | str) -> None:
    """Máquina de análisis en la nube: se da de alta sola, recibe del servidor las cámaras que le tocan y las
    analiza. Sin ventana ni usuario. Si el servidor la rechaza (la borraron), se vuelve a dar de alta."""
    from . import maquina
    from .worker import lean_opencv

    lean_opencv()
    # si este proceso se cierra justo al preparar la postura por lotes, la vez siguiente arranca sin ellos (core/pose)
    os.environ.setdefault("VIGIA_MARCA_POSTURA", str(data_dir / f"postura-lotes-{a.proceso or 0}.intento"))
    instance = maquina.instance_id()
    name = maquina.machine_name(instance, a.proceso)

    def enroll(_error: str | None = None) -> str | None:
        while True:
            try:
                token = maquina.enroll(a.server, a.clave_maquinas, name, instance, a.capacidad, verify=verify)
                maquina.save_token(data_dir, token, instance)
                log.info("Máquina %s dada de alta en %s", name, a.server)
                return token
            except ValueError as exc:
                log.error("No se pudo dar de alta la máquina: %s (reintento en 30 s)", exc)
                time.sleep(30)

    token = a.token or maquina.saved_token(data_dir, instance) or enroll()
    agent = Agent(a.server, token, data_dir, a.model, verify=verify, process_imports=not a.no_imports,
                  alarm_workers=max(1, a.alarm_workers), window=False, relogin=enroll, pc_name=name,
                  machine={"capacity": a.capacidad, "instance_id": instance, "fixed": a.fija})
    bye = threading.Event()

    def on_signal(*_) -> None:
        bye.set()
        agent.stop()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    log.info("Máquina de análisis %s (instancia %s, capacidad %s%s)", name, instance or "—",
             a.capacidad or "por defecto", ", fija: siempre prendida" if a.fija else "")
    threading.Thread(target=watch_interruptions, args=(agent, maquina.Interruptions()), daemon=True,
                     name="aviso-nube").start()
    agent.run()
    if agent.left and not bye.is_set():
        # no salir: systemd la volvería a abrir y el servidor le daría cámaras a una máquina que se va
        log.info("Máquina vaciada; queda esperando que la nube la apague")
        bye.wait()


def watch_interruptions(agent: Agent, clouds, every: float = 5.0) -> None:
    """Mira cada `every` segundos si la nube avisó que se lleva la máquina (Spot) y, si avisó, la vacía."""
    if clouds.cloud is None:
        return
    log.info("Atento a los avisos de %s (máquinas Spot)", {"aws": "AWS", "gcp": "Google Cloud"}[clouds.cloud])
    while not agent._stop.wait(every):
        reason = clouds.check()
        if reason:
            agent.leave(reason, drain_s=60.0 if clouds.cloud == "aws" else 20.0)
            return


_instance_lock = None  # archivo abierto y trabado mientras corre la app (una sola por PC)


def single_instance(data_dir: Path, wait_s: float = 8.0):
    """Traba `vigia.lock` para que no haya dos Vigía abiertos en la misma PC: cada copia pide el token de la PC
    de su usuario y le quita la sesión a la otra (401). Espera un poco por si la anterior se está cerrando
    (al actualizar o cerrar sesión). Devuelve el archivo trabado, o None si ya hay otra abierta."""
    data_dir.mkdir(parents=True, exist_ok=True)
    f = open(data_dir / "vigia.lock", "a+")
    end = time.monotonic() + wait_s
    while True:
        try:
            f.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except OSError:
            if time.monotonic() >= end:
                f.close()
                return None
            time.sleep(0.5)


def release_instance() -> None:
    global _instance_lock
    if _instance_lock is not None:
        try:
            _instance_lock.close()  # cerrar el archivo suelta la traba
        except OSError:
            pass
        _instance_lock = None


def restart_app(exe: Path | None = None) -> None:
    """Vuelve a abrir el programa (para cerrar sesión y entrar con otro usuario), o abre `exe`."""
    import subprocess

    release_instance()  # la copia nueva tiene que poder trabar el archivo

    bundle = actualizar.app_bundle() if exe is None else None
    if bundle is not None:  # Mac: la app se abre como app (open), así macOS la muestra con su ícono y su menú
        subprocess.Popen(["open", "-n", str(bundle), "--args", *sys.argv[1:]], close_fds=True)
        return
    if getattr(sys, "frozen", False):
        cmd = [str(exe or actualizar.current_exe())] + sys.argv[1:]
    else:
        cmd = [sys.executable, "-m", "agent"] + sys.argv[1:]
    # el .exe (PyInstaller de un solo archivo) nuevo tiene que desempaquetarse de cero y no usar la
    # carpeta temporal de este proceso, que se borra al cerrarlo
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("_MEI", "_PYI")) and k not in ("TCL_LIBRARY", "TK_LIBRARY")
           # (los certificados que trae el programa están en esa misma carpeta: el nuevo usa los suyos)
           and not (k == "SSL_CERT_FILE" and "_MEI" in v)}
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    subprocess.Popen(cmd, close_fds=True, env=env, cwd=str((exe or actualizar.current_exe()).parent)
                     if getattr(sys, "frozen", False) else None)


def preload_ai(model_path) -> None:
    """La app: carga el YOLO y la postura al abrir, mientras se ve la pantalla de carga (que no se traba). Cargar un
    modelo frena todo el programa unos segundos; si se cargaba al abrir la primera cámara con «Ver con la IA», la
    ventana quedaba «No responde» (más en PCs sin placa de video). Si falla, se carga como antes, al abrir la cámara."""
    t = time.monotonic()
    try:
        for vehicles in (False, True):  # (comparten la sesión: la segunda no carga nada)
            build_detector("yolo", model_path, vehicles=vehicles, shared=True)
        build_pose()
        log.info("IA cargada al abrir la app en %.1f s", time.monotonic() - t)
    except Exception as exc:  # noqa: BLE001 - sin el modelo la app igual abre (y lo dice al abrir una cámara)
        log.warning("No se pudo cargar la IA al abrir (%s): se carga al abrir la primera cámara", exc)


def run_app(a, env: dict, cfg_path: Path, data_dir: Path, ventana: Ventana, verify: bool | str) -> None:
    """La app de escritorio: inicio de sesión de usuario (administrador o empleado), pestañas de gestión y
    el análisis de las cámaras que el admin le asignó a ese usuario (pestaña «En vivo»). No hay que elegir
    ni vincular PCs: la PC de cada usuario se crea sola en el servidor."""
    from .oficina import ROLE_NAMES, Api, ApiError, Oficina

    global _instance_lock
    _instance_lock = single_instance(data_dir)
    if _instance_lock is None:
        arranque.cerrar()  # (queda siempre encima: taparía el mensaje)
        ventana.messagebox.showinfo(NOMBRE, f"{NOMBRE} ya está abierto en esta PC. Usá esa ventana (fijate en la barra "
                                            "de tareas): con dos abiertos, uno le cierra la sesión al otro.")
        ventana.close()
        return
    # ¿la vez anterior no cerró bien? Se recuerda (con lo último que hacía) y se informa al entrar; desde acá queda
    # la marca de que la app está corriendo
    cierres.begin(data_dir, actualizar.VERSION, _crash_upto)
    saved = dict(read_env_file(cfg_path))
    api = Api(a.server, verify=verify)

    def save_env() -> None:
        write_env_file(cfg_path, {"VIGIA_SERVER": a.server, "VIGIA_SESSION": api.token or ""})

    def do_login(user: str, pwd: str, *_ignored) -> bool:
        try:
            res = api.login(user, pwd)
        except ApiError as exc:
            raise ValueError(str(exc)) from exc
        if res["user"]["role"] == "cliente":
            api.set_token(None)
            raise ValueError("Este usuario es de un cliente: los clientes entran por la web.")
        save_env()
        log.info("Sesión iniciada como %s", user)
        return True

    # sesión guardada
    logged = False
    if saved.get("VIGIA_SESSION"):
        arranque.aviso("Conectando con el servidor…", 86)
        api.set_token(saved["VIGIA_SESSION"])
        try:
            logged = api.me().get("role") in ("admin", "entrenador", "revisor", "vendedor")
        except ApiError:
            logged = False
    if not logged:
        api.set_token(None)
        if not ventana.login(do_login, None, None, True):
            return  # cerraron la ventana sin entrar

    def logout() -> None:
        try:
            api.post("/api/logout")
        except ApiError:
            pass
        write_env_file(cfg_path, {"VIGIA_SERVER": a.server})
        restart_app()
        ventana.close()

    # la PC de este usuario: analiza y muestra las cámaras que el admin le asignó
    try:
        # (`known_roles`: el servidor no le da sesión a un rol que esta app no conoce: le mostraría todas las pestañas)
        session = api.post("/api/agent/session", {"known_roles": list(ROLE_NAMES)})
    except ApiError as exc:
        arranque.cerrar()
        ventana.messagebox.showerror(NOMBRE, f"No se pudo preparar el análisis de cámaras: {exc}")
        return
    user = api.user or {}
    # si la vez anterior la app se cerró sola, el servidor se entera ahora (en otro hilo: no demora la apertura)
    threading.Thread(target=lambda: cierres.send(api.post), name="cierres-envio", daemon=True).start()
    # vendedor (2 dic): en la app solo «En vivo» (mirar, también con la IA de esta PC) y «Reportes» (métricas y PDF)
    seller = user.get("role") == "vendedor"
    # revisor (22 dic): solo la pestaña «Alertas» (sin «En vivo»)
    reviewer = user.get("role") == "revisor"
    rol = {"admin": "administrador", "vendedor": "vendedor", "revisor": "revisor de alertas"}.get(user.get("role"),
                                                                                                 "operador")
    title = f"{user.get('username')} ({rol})"
    ventana.on_logout = logout
    arranque.aviso("Preparando las pestañas…", 93)
    ventana.build_main(title, analyze=not reviewer, on_demand=True, seller=seller)
    holder: dict = {}

    def reopen() -> None:
        """Después de instalar una versión nueva: abrir el .exe nuevo (con la misma sesión) y cerrar este."""
        restart_app()
        ventana.close()

    oficina = Oficina(ventana, api, on_logout=logout, on_restart=reopen,
                      local_probe=lambda cid: holder["agent"].local_probe(cid) if "agent" in holder else None,
                      on_config_saved=lambda: holder["agent"].refresh_config() if "agent" in holder else None,
                      agent=lambda: holder.get("agent"))
    oficina.build(ventana.notebook)
    ventana.hooks.append(oficina.bg.drain)

    def relogin(_error: str | None) -> str | None:
        """El servidor rechazó el token de esta PC (el mismo usuario entró en otra PC): volver a entrar."""
        ventana.messagebox.showwarning(NOMBRE, "Tu usuario entró en otra PC. Entrá de nuevo para seguir en esta."
                                       if reviewer else
                                       "Tu usuario entró en otra PC, así que esta dejó de analizar "
                                       "las cámaras. Entrá de nuevo para retomarlas acá.")
        logout()
        return None

    agent = Agent(a.server, session["token"], data_dir, a.model, verify=verify,
                  process_imports=not a.no_imports and not seller and not reviewer,
                  alarm_workers=max(1, a.alarm_workers), window=ventana, relogin=relogin,
                  pc_name=f"PC de {user.get('username')}", on_demand=True,
                  beat=lambda cid: api.post(f"/api/cameras/{cid}/live"), only_alerts=reviewer)
    holder["agent"] = agent
    agent.on_remote_change = oficina.remote_changed  # lo que cambian los demás usuarios aparece solo
    signal.signal(signal.SIGTERM, lambda *_: agent.stop())
    signal.signal(signal.SIGINT, lambda *_: agent.stop())
    try:
        agent.run()
        if getattr(oficina, "player", None) is not None:
            oficina.player.shutdown()
        from core.detectors import gpu_turn

        gpu_turn.close()  # (que el programa no salga con un cuadro adentro de la placa de video)
    except Exception as exc:
        log.exception("El agente se detuvo por un error")
        if ventana.open:
            try:
                ventana.messagebox.showerror(NOMBRE, f"{NOMBRE} se detuvo por un error:\n{exc}\n\n"
                                                     f"Detalle en {data_dir / 'vigia.log'}")
            except Exception:
                pass
        raise


if __name__ == "__main__":
    main()
