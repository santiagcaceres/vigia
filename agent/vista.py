"""«En vivo» de la app de escritorio: mirar cámaras sin analizarlas.

- `ViewWorker`: la cámara no se analiza. Abre el video (igual que el análisis: RTSP o Hik-Connect) y deja el
  último cuadro para la ventana. No usa el detector, no guarda nada ni sube nada.
- `AIViewWorker` («Ver con la IA de esta PC», pedido del dueño 30 oct: «que se le aplique el YOLO y la postura y
  todo lo que tengamos, pero que no mida»): abre el video del grabador (aunque la analice una máquina: es otra
  transmisión) y le aplica EN ESTA PC lo mismo que el análisis (YOLO con objetos y bolsos, seguimiento, postura,
  zonas, segundos en cada zona, la marcha de los gestos y, si el personal activó un modelo, la IA de movimientos de
  hurto con el puntaje de cada persona), solo para mostrar cómo la capta. No guarda ni manda nada: ni alertas, ni
  métricas, ni imágenes. Si una regla, un gesto o la IA de hurtos salta, se ve un cartel de prueba en la imagen.
- `PrivateViewWorker` (pestaña «Identidad reservada», 12 dic): abre el video del grabador y tapa las caras en esta PC
  (core/caras.py) antes de mostrar cada cuadro. Nunca pone en pantalla un cuadro sin tapar: mientras carga la IA, o si
  falla, no se ve la imagen. No guarda ni manda nada.
- `RemoteView`: la cámara la analiza una máquina de análisis. No se le pide otra transmisión al grabador (por
  Hik-Connect da pocas a la vez): se muestra la imagen que sube la máquina, 1 por segundo y con los recuadros de
  la IA, con el mismo latido que usa el panel web (`POST /api/cameras/{id}/live`).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable

from dataclasses import replace
from datetime import datetime

import cv2
import httpx
import numpy as np

from core.deteccion import DEFAULT_SENSITIVITY, FAR_PASSES, DetectionConfig
from core.imagen import square_pixels

from . import forma
from .cameras import build_camera, retry_wait
from .worker import MediaClock, bursty, open_video, theft_spec, without_detection, without_keys

log = logging.getLogger("vigia.vista")
SHOW_INTERVAL = 0.1  # la ventana no necesita más de 10 cuadros por segundo
VIEW_THREADS = 2  # hilos para decodificar cada cámara que se mira (FFmpeg usaría uno por núcleo de la PC en cada una)
HIDE_STOP_S = 20.0  # con la pestaña oculta más que esto se cierra el video (se abre solo al volver)
BEAT_SECONDS = 10.0  # latido «alguien mira»: la máquina sube cuadros mientras lleguen
PLAY_DELAY = 0.6  # Hik-Connect manda el video en ráfagas de 1-4 s: un colchón para mostrarlo a su ritmo
LATE = 1.0  # la IA saltea un cuadro que se termina de analizar más tarde que esto (si ya hay otros esperando)
WARM = 1.5  # al conectar, Hik-Connect manda varios segundos viejos de golpe: en este rato se salta a lo más nuevo
AHEAD = 12.0  # un cuadro con más adelanto que esto: algo raro (el reloj del video saltó): se vuelve a anclar


class Pacer:
    """Muestra los cuadros al ritmo del video aunque lleguen en ráfagas.

    Por Hik-Connect el video llega de a 1-4 s de golpe. Cada cuadro trae su marca de tiempo del video (`MediaClock`);
    acá se le pone una hora para mostrarse (marca + ancla) y la ventana ve el último cuyo momento ya llegó. Es un
    colchón que se agranda solo: si un cuadro llega tarde (la red se atrasó), se vuelve a anclar más tarde y desde ahí
    sigue parejo. Al conectar, la ráfaga inicial (segundos viejos) se saltea para quedar cerca del vivo."""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self._anchor: float | None = None
        self._warm_until = 0.0
        self._q: deque = deque(maxlen=200)
        self._lock = threading.Lock()
        self._current: np.ndarray | None = None

    def restart(self, delay: float) -> None:
        """Al (re)conectar: las marcas de tiempo del video nuevo empiezan de otro lado."""
        with self._lock:
            self.delay, self._anchor = delay, None

    def due(self, ts: float, now: float) -> float:
        """Cuándo mostrar el cuadro con marca `ts` que llegó (o se leyó) en `now`."""
        with self._lock:
            if self._anchor is None:
                self._warm_until = now + WARM
            due = None if self._anchor is None else ts + self._anchor
            if (due is None or due < now or due > now + AHEAD
                    or (now < self._warm_until and due > now + self.delay)):
                self._anchor = now - ts + self.delay
                due = ts + self._anchor
            return due

    def put(self, frame: np.ndarray, due: float) -> None:
        with self._lock:
            self._q.append((due, frame))

    def get(self, now: float) -> np.ndarray | None:
        """El último cuadro cuyo momento ya llegó (los de antes se descartan: al volver a anclar quedan atrás)."""
        with self._lock:
            last = max((i for i, (due, _f) in enumerate(self._q) if due <= now), default=-1)
            for _ in range(last + 1):
                self._current = self._q.popleft()[1]
            return self._current


def _name(cfg: dict) -> str:
    return f"{cfg['client_name']} · {cfg['name']}" if cfg.get("client_name") else cfg["name"]


def conn_key(cfg: dict) -> str:
    """Cómo se conecta la cámara (dirección, puertos, usuario, clave, canal, link): si cambia, se vuelve a abrir."""
    return json.dumps(cfg.get("connection") or {}, sort_keys=True, default=str)


class ViewWorker:
    """Mirar una cámara que no se analiza."""

    remote = False
    keep_raw = True  # dejar el último cuadro sin dibujos en `raw` (la foto para marcar zonas)
    active = True  # la pestaña está a la vista: si no, no se toma ni se analiza ningún cuadro (lo pone la app)

    def __init__(self, cfg: dict):
        self.id: int = cfg["id"]
        self.name = _name(cfg)
        self.conn_key = conn_key(cfg)
        self.hik = build_camera(cfg["connection"])
        self._shape = None  # la forma de los píxeles de la conexión de ahora (`forma.Shape`)
        self.state = "conectando"
        self.error: str | None = None
        self.fps = 0.0
        self.pacer = Pacer()
        self._t0 = time.monotonic()
        self._last_ts = -1.0  # el reloj de la vista no vuelve atrás al reconectar (el seguimiento lo necesita)
        self._shown: list[float] = []
        self.raw: np.ndarray | None = None  # el último cuadro tal cual, sin dibujos (foto para marcar zonas)
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name=f"ver-{self.id}", daemon=True)

    @property
    def display(self) -> np.ndarray | None:
        """El cuadro que toca mostrar ahora (lo pide la ventana)."""
        return self.pacer.get(time.monotonic())

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()

    def text(self) -> str:
        if self.state == "en_linea":
            return f"Viendo · {self.fps:.0f} fps"
        if self.state == "sin_conexion":
            return "Sin conexión" + (f": {self.error}" if self.error else "")
        return "Conectando..."

    def run(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            try:
                url = self.hik.live_url()  # los links de Hik-Connect vencen: uno nuevo en cada conexión
            except Exception as exc:  # noqa: BLE001 - sin link no hay video; se reintenta
                self.state, self.error = "sin_conexion", str(exc)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 60.0)
                continue
            cap = open_video(url, VIEW_THREADS)
            if not cap.isOpened():
                why = self.hik.open_failure(url)
                self.state, self.error = "sin_conexion", why or "no se pudo abrir el video"
                log.warning("[%s] Para mirar: %s", self.name, self.error)
                cap.release()
                self._stop.wait(retry_wait(why, backoff))  # (clave rechazada: no insistir, el grabador bloquea)
                backoff = min(backoff * 2, 60.0)
                continue
            self.state, self.error, backoff = "en_linea", None, 2.0
            getattr(self.hik, "opened", lambda: None)()  # (Hik-Connect: este formato anda)
            # con píxeles cuadrados, como en las máquinas: «1080p lite» y segunda calidad aplastada (agent/forma.py)
            self._shape = forma.Shape(self.hik, url, cap)
            self._bursty = bursty(getattr(self.hik, "brand", ""), url)
            try:
                self._read(cap)
            finally:
                cap.release()
            if not self._stop.is_set():
                self.state = "conectando"
                self._stop.wait(2.0)
        self.state = "detenida"

    def _read(self, cap: cv2.VideoCapture) -> None:
        # Hik-Connect manda el video en ráfagas: los cuadros se eligen con el reloj del video (como en las máquinas y
        # en «Configurar…»), no con el de la PC; si no, de cada ráfaga quedaba uno solo (0,5 cuadros por segundo)
        clock = MediaClock(cap) if getattr(self, "_bursty", getattr(self.hik, "brand", "") == "hikconnect") else None
        self.pacer.restart(PLAY_DELAY if clock else 0.0)
        offset = max(self._last_ts + 0.2, time.monotonic() - self._t0)
        fails = 0
        while not self._stop.is_set():
            if not cap.grab():  # tomar todos los cuadros (no acumular retraso); convertir solo los que se usan
                fails += 1
                if fails >= 3:
                    return
                continue
            fails = 0
            ts = offset + clock.tick() if clock else time.monotonic() - self._t0
            if not self._wants(ts):
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            self._last_ts = ts
            sar = self._shape.sar if self._shape else None
            if sar:
                frame = square_pixels(frame, sar, shrink=True)
            if self.keep_raw:  # («Identidad reservada» no guarda el cuadro sin tapar: nadie lo puede pedir)
                self.raw = frame
            now = time.monotonic()
            self._frame(frame, ts, self.pacer.due(ts, now))
            self._shown = [t for t in self._shown if now - t < 5] + [now]
            self.fps = len(self._shown) / 5.0

    _picked = -1e9

    def _every(self) -> float:
        """Cada cuántos segundos de video se usa un cuadro: para mirar alcanzan 10 por segundo."""
        return SHOW_INTERVAL

    def _wants(self, ts: float) -> bool:
        if not self.active or ts - self._picked < self._every() - 1e-3:
            return False
        self._picked = ts
        return True

    def _frame(self, frame: np.ndarray, ts: float, due: float) -> None:
        self.pacer.put(frame, due)


class AIViewWorker(ViewWorker):
    """Mirar una cámara con la IA aplicada en esta PC, solo para ver cómo la capta (ver el docstring del módulo).

    El video se lee en un hilo (sin retrasarse) y elige los cuadros por el reloj del video, a los cuadros por segundo
    de la cámara (como la máquina); la IA corre en otro hilo, en orden, y cada cuadro analizado se muestra a su ritmo
    (`Pacer`). Si la PC no da abasto, saltea los cuadros que ya quedaron viejos sin trabar el video.
    `detector_factory` y `pose_factory` arman (y comparten) el YOLO y la postura de la app."""

    def __init__(self, cfg: dict, detector_factory: Callable[[], object], pose_factory: Callable[[], object] | None):
        super().__init__(cfg)
        from core.tracker import CentroidTracker

        self._cfg_lock = threading.Lock()  # zonas y reglas nuevas llegan desde otro hilo (`set_analysis`)
        self.engine = None
        self.metrics = None
        self.theft = None  # la IA de movimientos de hurto (`analysis["ia_hurto"]`), si la cámara tiene un modelo activo
        self.detection = DetectionConfig()  # sensibilidad y «Personas lejos» de la cámara (`analysis["detection"]`)
        self._tuned_key: tuple | None = None
        self._tuned = None  # el detector compartido de la app con la detección de esta cámara (`_detector_for`)
        self._set(cfg.get("analysis") or {})
        self.target_fps = max(1.0, float(cfg.get("process_fps") or 5.0))
        self._detector_factory, self._pose_factory = detector_factory, pose_factory
        self.detector = self.pose = None
        self.tracker = CentroidTracker()
        self.ai_fps = 0.0
        self.ai_ms = 0.0  # lo que tarda la IA por cuadro (promedio de los últimos)
        self.people = 0
        self._q: deque = deque(maxlen=max(4, int(self.target_fps * 4)))  # cuadros esperando a la IA (≤ 4 s)
        self._qlock = threading.Lock()
        self._new = threading.Event()
        self._hot: list = []  # carteles de prueba (reglas o gestos que saltaron), solo en pantalla
        self.ai_error: str | None = None
        self._summary_at: float | None = None
        self._done: list[float] = []
        self._took: deque = deque(maxlen=20)
        self.ai_thread = threading.Thread(target=self._ai_loop, name=f"ver-ia-{self.id}", daemon=True)

    def _set(self, analysis: dict) -> None:
        """Zonas y reglas con que se mira; el conteo por zona y las reglas empiezan de cero (ValueError si están mal)."""
        from core.metrics import MetricsCollector
        from core.rules import RuleEngine, parse_config

        analysis = dict(analysis or {})
        zones, rule_cfg = parse_config(analysis)
        if analysis.get("metrics_only"):  # como en la máquina: solo métricas no mira gestos, agresiones ni reglas
            from core.agresion import AggressionConfig
            from core.gestos import GestureConfig
            rule_cfg.gestures = GestureConfig()
            rule_cfg.aggression = AggressionConfig()
        theft = self._theft_for(analysis, zones)
        with self._cfg_lock:
            self.analysis, self.zones, self.rule_cfg = analysis, zones, rule_cfg
            self.detection = DetectionConfig.from_dict(analysis.get("detection"))  # (lo raro: lo de siempre)
            # quién cuenta las personas que entran a cada zona (las mismas reglas que las métricas de las máquinas)
            self.metrics = MetricsCollector(zones, rule_cfg.schedule)
            self.theft = theft  # (mira «frente a la góndola», «en la caja»: con las zonas nuevas, de cero)
            if self.engine is not None:  # (si la IA todavía no arrancó, el motor lo arma ella)
                self.engine = RuleEngine(zones, rule_cfg)

    @staticmethod
    def _theft_for(analysis: dict, zones: list):
        """La IA de movimientos de hurto de la cámara, como en la máquina (nunca en solo métricas), o None."""
        from .ajuste import new_theft_watch

        return new_theft_watch(theft_spec(analysis), zones)

    def set_analysis(self, analysis: dict, process_fps: float | None = None) -> None:
        """Se guardaron zonas o reglas (en la app): se aplican enseguida, sin volver a abrir el video. El conteo por
        zona empieza de cero con las zonas nuevas. Si no cambió nada (se guardó otra cámara u otra cosa), sigue igual:
        no se pierde lo contado."""
        if process_fps:
            self.target_fps = max(1.0, float(process_fps))
        analysis = dict(analysis or {})
        with self._cfg_lock:
            same = analysis == self.analysis
            if not same and without_detection(analysis) == without_detection(self.analysis):
                # solo cambió la sensibilidad o «Personas lejos»: rige desde el próximo cuadro, sin perder lo contado
                self.analysis = analysis
                self.detection = DetectionConfig.from_dict(analysis.get("detection"))
                same = True
            ia_only = (not same and without_keys(analysis, "detection", "ia_hurto")
                       == without_keys(self.analysis, "detection", "ia_hurto"))
            zones = self.zones
        if ia_only:
            # se activó otro modelo de la IA de hurtos (o se apagó): solo cambia ella, sin perder lo contado
            theft = self._theft_for(analysis, zones)
            with self._cfg_lock:
                self.analysis, self.theft = analysis, theft
                self.detection = DetectionConfig.from_dict(analysis.get("detection"))
            return
        if same:
            return
        try:
            self._set(analysis)
        except ValueError as exc:
            log.warning("[%s] Ver con la IA: las zonas nuevas tienen un error (%s); siguen las de antes", self.name, exc)

    def start(self) -> None:
        super().start()
        self.ai_thread.start()

    def stop(self) -> None:
        super().stop()
        self._new.set()

    def text(self) -> str:
        if self.state != "en_linea":
            return super().text()
        if self.ai_error:
            return f"Viendo sin IA: {self.ai_error}"
        if self.detector is None:
            return "Viendo · cargando la IA..."
        who = f"{self.people} persona{'s' if self.people != 1 else ''}"
        if self.theft is not None:
            who += " · IA de hurtos"
        det = self.detection
        if not det.is_default:  # «sensibilidad 8», «lejos»: para saber con qué se está mirando
            who += "".join((f" · sensibilidad {det.sensitivity}" if det.sensitivity != DEFAULT_SENSITIVITY else "",
                            " · lejos" if det.far else ""))
        if self.ai_fps and self.ai_fps < 0.7 * self.target_fps and self.ai_ms > 1000.0 / self.target_fps:
            return (f"IA · {who} · la PC no da abasto ({self.ai_ms:.0f} ms por cuadro"
                    + (f", con «Personas lejos» hace {FAR_PASSES} veces el trabajo)" if det.far else ")"))
        return f"IA · {who} · {min(self.ai_fps, self.target_fps):.1f} de {self.target_fps:.0f} cuadros/s"

    def _ready(self) -> bool:
        return self.detector is not None and not self.ai_error

    def _every(self) -> float:
        # con la IA lista, los cuadros que analiza la máquina; mientras carga (o si falló), el video para mirar
        return 1.0 / self.target_fps if self._ready() else SHOW_INTERVAL

    def _frame(self, frame: np.ndarray, ts: float, due: float) -> None:
        if not self._ready():
            self.pacer.put(frame, due)
            return
        with self._qlock:
            self._q.append((frame, ts, due))
        self._new.set()

    def _ai_loop(self) -> None:
        from core.rules import RuleEngine
        try:
            self.detector = self._detector_factory()
            self.pose = self._pose_factory() if self._pose_factory else None
        except Exception as exc:  # noqa: BLE001 - sin modelo se sigue viendo el video, sin IA
            log.warning("[%s] Ver con la IA: no se pudo cargar el detector (%s)", self.name, exc)
            self.ai_error = str(exc)
            return
        with self._cfg_lock:
            self.engine = RuleEngine(self.zones, self.rule_cfg)
        while not self._stop.is_set():
            self._new.wait(1.0)
            self._new.clear()
            self._drain()

    def _drain(self) -> None:
        """Analizar, en orden, los cuadros que esperan; cada uno se muestra en su momento (`Pacer`)."""
        while not self._stop.is_set():
            with self._qlock:
                if not self.active:  # se pasó a otra pestaña: lo que esperaba ya no se va a ver
                    self._q.clear()
                if not self._q:
                    return
                frame, ts, due = self._q.popleft()
                newer = len(self._q)
            if newer and due < time.monotonic() - LATE:  # quedó viejo (la PC no da abasto): al siguiente
                continue
            t0 = time.monotonic()
            try:
                out = self.process(frame, ts, datetime.now().astimezone())
            except Exception as exc:  # noqa: BLE001 - un cuadro raro no corta la vista
                log.debug("[%s] Ver con la IA: %s", self.name, exc)
                continue
            now = time.monotonic()
            self.pacer.put(out, due)
            self._took.append(now - t0)
            self.ai_ms = 1000.0 * sum(self._took) / len(self._took)
            self._done = [t for t in self._done if now - t < 5] + [now]
            self.ai_fps = len(self._done) / 5.0
            self._summary(now)

    def _summary(self, now: float) -> None:
        """Una línea en el registro a los 30 s: para saber si la PC da abasto y con qué corre."""
        if self._summary_at is None:
            self._summary_at = now + 30.0
        elif now >= self._summary_at > 0:
            self._summary_at = -1.0
            log.info("[%s] Ver con la IA: %.1f de %.0f cuadros/s analizados, %.0f ms por cuadro (detector en %s), "
                     "le llegan %.1f cuadros/s del video", self.name, self.ai_fps, self.target_fps, self.ai_ms,
                     getattr(self.detector, "device", "?"), self.fps)

    def _detector_for(self, detection: DetectionConfig):
        """El detector compartido de la app con la sensibilidad y «Personas lejos» de esta cámara (sin cambiar el
        compartido: otras cámaras lo usan con lo suyo). Se arma de nuevo solo si cambió algo."""
        from core.detectors import tuned

        key = (id(self.detector), detection)
        if key != self._tuned_key:
            self._tuned_key, self._tuned = key, tuned(self.detector, detection)
        return self._tuned

    def process(self, frame: np.ndarray, ts: float, wall: datetime) -> np.ndarray:
        """Un cuadro: detectar, seguir, mirar la postura, pasar las reglas (sin guardar nada) y dibujar."""
        from core.detectors import Detection
        from core.pose import look

        from .ajuste import WIDTH, Sample, TestAlert, draw, view_detect

        h, w = frame.shape[:2]
        with self._cfg_lock:  # las zonas pueden cambiar mientras tanto (`set_analysis`): se usan las de este cuadro
            zones, rule_cfg, engine, metrics = self.zones, self.rule_cfg, self.engine, self.metrics
            detection, theft = self.detection, self.theft
        gest = bool(rule_cfg.gestures.enabled)
        # (con la IA de hurtos también hacen falta los bolsos, como en la máquina)
        dets, objs = view_detect(self._detector_for(detection), frame, gest or theft is not None)
        tracks = self.tracker.update(dets, ts, frame)
        posed = self.pose is not None
        if posed:  # la postura de cada persona, aunque la cámara no tenga gestos: para ver cómo la capta
            look(self.pose, frame, tracks, rule_cfg.pose_min_height(h))
        else:
            for t in tracks:
                t.kpts = None
        bags = [Detection(o.bbox, o.label) for o in objs if o.label in ("mochila", "cartera", "valija")]
        events = engine.update(tracks, ts, (w, h), wall, bags)
        metrics.update(tracks, ts, (w, h), wall)  # cuántas personas entran a cada zona (solo se muestra)
        progress = engine.progress(ts)
        if theft is not None and posed:  # la IA de movimientos de hurto, sobre las personas con su postura
            events = list(events) + theft.step(ts, tracks, bags, (w, h),
                                               engine.current_features(tracks, ts, (w, h), wall))
            for tid, shown in theft.shown().items():  # el puntaje de cada persona, sobre su recuadro
                progress.setdefault(tid, {"zones": [], "took": False, "gesture": None})["ia"] = shown
        for e in events:  # no se guardan ni se mandan: solo el cartel en la imagen
            self._hot.append(TestAlert(0, 0, ts, wall, e.type, e.description, e.track_id))
        self._hot = [a for a in self._hot if ts - a.ts <= 3.0]
        people = [t for t in tracks if t.visible and t.label != "vehiculo"]
        self.people = len(people)
        sample = Sample(0, ts, wall, b"", (w, h), [replace(t, hist=None) for t in tracks],
                        [(o.label, o.conf, o.bbox) for o in objs], posed)
        small = frame if w <= WIDTH else cv2.resize(frame, (WIDTH, int(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
        # («entraron 0» es desde que se abrió la cámara acá, no lo del día: 31 dic, «no estamos contando entradas»)
        since = f"cuenta desde {metrics.since:%H:%M}" if metrics.since else "no guarda nada"
        return draw(small, sample, progress, zones, rule_cfg, self._hot,
                    f"{wall:%H:%M:%S}  IA en esta PC ({since})", counts=metrics.live_counts())


PRIVATE_FPS = 8.0  # «Identidad reservada»: hasta tantos cuadros por segundo tapados (cada uno pasa por la IA)
# confianza más baja que la de siempre (0,23 contra 0,35): mejor tapar algo que no era una cara que dejar una a la vista
PRIVATE_SENSITIVITY = 8


class PrivateViewWorker(ViewWorker):
    """Mirar una cámara con las caras tapadas (pestaña «Identidad reservada»; ver core/caras.py).

    El video se lee como en «En vivo» (RTSP o Hik-Connect, con el reloj del video si llega en ráfagas); cada cuadro que
    se va a mostrar pasa por el detector de personas y la postura de la app (los mismos, compartidos) y se tapan las
    cabezas. **Nunca se muestra un cuadro sin tapar:** el cuadro crudo no va a la pantalla ni queda en `raw`; mientras
    la IA carga, o si falla, la celda muestra solo el motivo; si un cuadro da error, se saltea. `active` = la pestaña
    está a la vista: si no, no se analiza nada (el video sigue abierto para volver enseguida)."""

    keep_raw = False

    def __init__(self, cfg: dict, detector_factory: Callable[[], object],
                 pose_factory: Callable[[], object] | None, far: bool = False):
        super().__init__(cfg)
        from core.caras import FaceFilter

        self.far = far  # «Buscar también caras lejanas»: el detector mira además 4 partes agrandadas (más lento)
        self.filter = FaceFilter()
        self._detector_factory, self._pose_factory = detector_factory, pose_factory
        self.detector = self.pose = None
        self._tuned_key: tuple | None = None
        self._tuned = None
        self.ai_error: str | None = None
        self.ai_fps = 0.0
        self.ai_ms = 0.0
        self.people = 0
        self._q: deque = deque(maxlen=4)
        self._qlock = threading.Lock()
        self._new = threading.Event()
        self._done: list[float] = []
        self._took: deque = deque(maxlen=20)
        self._summary_at: float | None = None
        self.ai_thread = threading.Thread(target=self._ai_loop, name=f"ver-privado-{self.id}", daemon=True)

    def start(self) -> None:
        super().start()
        self.ai_thread.start()

    def stop(self) -> None:
        super().stop()
        self._new.set()

    def text(self) -> str:
        if self.ai_error:
            return f"No se puede tapar las caras ({self.ai_error}): la imagen no se muestra"
        if self.state != "en_linea":
            return super().text()
        if self.detector is None:
            return "Preparando el filtro de caras (la imagen se ve recién con las caras tapadas)..."
        if not self.active:
            return "En pausa"
        who = f"{self.people} persona{'s' if self.people != 1 else ''}" + (" · lejos" if self.far else "")
        if self.ai_fps and self.ai_fps < 0.6 * PRIVATE_FPS and self.ai_ms > 1000.0 / PRIVATE_FPS:
            # (la PC no llega a 8 por segundo: la imagen se ve más a los saltos, pero siempre tapada)
            return f"Caras tapadas · {who} · {self.ai_fps:.1f}/s (lenta: {self.ai_ms:.0f} ms)"
        return f"Caras tapadas · {who} · {self.ai_fps:.1f}/s"

    def _ready(self) -> bool:
        return self.detector is not None and not self.ai_error

    def _every(self) -> float:
        return 1.0 / PRIVATE_FPS

    def _wants(self, ts: float) -> bool:
        # sin la IA lista o con la pestaña oculta no se toma el cuadro (ni se decodifica en colores: sale barato)
        return self._ready() and super()._wants(ts)

    def _frame(self, frame: np.ndarray, ts: float, due: float) -> None:
        with self._qlock:  # nunca derecho a la pantalla: primero se tapan las caras (`_drain`)
            self._q.append((frame, ts, due))
        self._new.set()

    def _ai_loop(self) -> None:
        try:
            self.detector = self._detector_factory()
            self.pose = self._pose_factory() if self._pose_factory else None
        except Exception as exc:  # noqa: BLE001 - sin modelo no se puede tapar nada: no se muestra la imagen
            log.warning("[%s] Identidad reservada: no se pudo cargar el detector (%s)", self.name, exc)
            self.ai_error = str(exc) or "sin el modelo de personas"
            return
        while not self._stop.is_set():
            self._new.wait(1.0)
            self._new.clear()
            self._drain()

    def _drain(self) -> None:
        while not self._stop.is_set():
            with self._qlock:
                if not self._q:
                    return
                frame, ts, due = self._q.popleft()
                newer = len(self._q)
            if newer and due < time.monotonic() - LATE:  # quedó viejo (la PC no da abasto): al siguiente
                continue
            t0 = time.monotonic()
            try:
                out = self.process(frame, ts)
            except Exception as exc:  # noqa: BLE001 - un cuadro que no se pudo tapar no se muestra
                log.debug("[%s] Identidad reservada: %s", self.name, exc)
                continue
            now = time.monotonic()
            self.pacer.put(out, due)
            self._took.append(now - t0)
            self.ai_ms = 1000.0 * sum(self._took) / len(self._took)
            self._done = [t for t in self._done if now - t < 5] + [now]
            self.ai_fps = len(self._done) / 5.0
            if self._summary_at is None:
                self._summary_at = now + 30.0
            elif now >= self._summary_at > 0:
                self._summary_at = -1.0
                log.info("[%s] Identidad reservada: %.1f cuadros/s con las caras tapadas, %.0f ms por cuadro "
                         "(detector en %s)", self.name, self.ai_fps, self.ai_ms, getattr(self.detector, "device", "?"))

    def _detector_for(self):
        from core.detectors import tuned

        cfg = DetectionConfig(sensitivity=PRIVATE_SENSITIVITY, far=bool(self.far))
        key = (id(self.detector), cfg)
        if key != self._tuned_key:
            self._tuned_key, self._tuned = key, tuned(self.detector, cfg)
        return self._tuned

    def process(self, frame: np.ndarray, ts: float) -> np.ndarray:
        """Un cuadro con las caras tapadas: personas (YOLO), su postura y el filtro (que recuerda las de recién)."""
        dets = [d for d in self._detector_for().detect(frame) if getattr(d, "label", "persona") == "persona"]
        boxes = [d.bbox for d in dets]
        kps: list = [None] * len(boxes)
        if self.pose is not None and boxes:
            try:
                kps = self.pose.estimate_many(frame, boxes)
            except Exception as exc:  # noqa: BLE001 - sin postura igual se tapa (la parte de arriba del recuadro)
                log.debug("[%s] Identidad reservada: postura (%s)", self.name, exc)
        out, _n = self.filter.apply(frame, list(zip(boxes, kps)), ts)
        self.people = len(boxes)
        return out


class RemoteView:
    """Mirar una cámara que analiza una máquina: la imagen que sube la máquina (1 por segundo, con recuadros)."""

    remote = True
    active = True  # con la pestaña oculta no late ni baja la imagen (la máquina deja de subirla sola)

    def __init__(self, cfg: dict, beat: Callable[[int], dict], server: str):
        self.id: int = cfg["id"]
        self.name = _name(cfg)
        self.analyzer = cfg.get("analyzer")
        self.beat = beat
        self.server = server.rstrip("/")
        self.state = "esperando"
        self.error: str | None = None
        self.display: np.ndarray | None = None
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name=f"ver-maquina-{self.id}", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()

    def text(self) -> str:
        if self.state == "en_linea":
            return "Imagen de la máquina (1 por segundo, con recuadros)"
        if self.state == "maquina_apagada":
            return "La máquina que la analiza no está en línea"
        if self.state == "sin_conexion":
            return "Sin conexión con el servidor" + (f": {self.error}" if self.error else "")
        return "Esperando la imagen de la máquina..."

    def run(self) -> None:
        url, last_beat = None, -1e9
        with httpx.Client(timeout=10.0, follow_redirects=True) as http:
            while not self._stop.is_set():
                if not self.active:
                    self._stop.wait(0.3)
                    continue
                now = time.monotonic()
                if now - last_beat >= BEAT_SECONDS:
                    last_beat = now
                    try:
                        info = self.beat(self.id)
                        url = info.get("frame_url")
                        if not info.get("agent_online"):
                            self.state = "maquina_apagada"
                    except Exception as exc:  # noqa: BLE001 - se reintenta en el próximo latido
                        self.state, self.error = "sin_conexion", str(exc)
                if url and self.state != "maquina_apagada":
                    full = url if url.startswith("http") else self.server + url
                    try:
                        r = http.get(full + ("&" if "?" in full else "?") + f"t={int(time.time() * 1000)}")
                        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR) \
                            if r.status_code == 200 else None
                        if img is not None:
                            self.display, self.state = img, "en_linea"
                    except httpx.HTTPError as exc:
                        self.error = str(exc)
                self._stop.wait(1.0)
        self.state = "detenida"
