"""Cola en disco: los eventos se guardan primero localmente y se suben cuando hay conexión.

Cada evento es una carpeta:  outbox/<uuid>/meta.json, snapshot.jpg, clip.mp4, state.json
Si internet se corta, los eventos se acumulan y se envían al volver.

El clip del grabador llega minutos después que el de la máquina (15 dic: se le pide más tarde, hasta que lo entregue)
y lo reemplaza: va en otra carpeta, outbox/<uuid>-g/ (clip.mp4, clip.json y, cuando está listo, meta.json), que se
sube recién cuando la alerta ya terminó de subirse.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx

log = logging.getLogger("vigia.outbox")

CLIP_GIVE_UP_SECONDS = 15 * 60
REPLACEMENT = "-g"  # (la carpeta del clip del grabador que reemplaza al de la máquina: un uuid no lleva guiones)


class Outbox:
    def __init__(self, root: Path, client: "ServerClient"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.client = client
        # reemplazos a medio bajar que dejó un proceso que se cerró: ya nadie los va a terminar
        for d in self.root.glob(f"*{REPLACEMENT}"):
            if d.is_dir() and not (d / "meta.json").exists():
                shutil.rmtree(d, ignore_errors=True)
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- escritura (desde los workers de cámara) ----
    def add_event(self, camera_id: int, meta: dict, snapshot: bytes) -> Path:
        d = self.root / meta["uuid"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "snapshot.jpg").write_bytes(snapshot)
        _write_json(d / "meta.json", {**meta, "camera_id": camera_id, "queued_at": time.time()})
        self._wake.set()
        return d

    def clip_path(self, uuid: str) -> Path:
        return self.root / uuid / "clip.mp4"

    def clip_done(self, uuid: str, source: str | None, offset: float | None = None) -> None:
        """source: 'nvr', 'buffer' o None si no hubo clip. `offset`: en qué segundo del clip está la alerta."""
        d = self.root / uuid
        if d.exists():
            _write_json(d / "clip.json", {"source": source, **({"offset_s": offset} if offset is not None else {})})
            self._wake.set()

    # ---- el clip del grabador, que llega después y reemplaza al de la máquina ----
    def replacement_path(self, uuid: str) -> Path:
        """Dónde bajar el clip del grabador de la alerta `uuid` (la carpeta no se sube hasta `replacement_done`)."""
        d = self.root / f"{uuid}{REPLACEMENT}"
        d.mkdir(parents=True, exist_ok=True)
        return d / "clip.mp4"

    def replacement_done(self, uuid: str, source: str, offset: float | None = None) -> None:
        """El clip de `replacement_path(uuid)` está listo: se sube y reemplaza al que tenía la alerta."""
        d = self.root / f"{uuid}{REPLACEMENT}"
        if not (d / "clip.mp4").exists():
            return
        _write_json(d / "clip.json", {"source": source, **({"offset_s": offset} if offset is not None else {})})
        _write_json(d / "meta.json", {"uuid": uuid, "replace": True, "queued_at": time.time()})
        self._wake.set()

    def replacement_cancel(self, uuid: str) -> None:
        """No hubo clip del grabador (o todavía no): la carpeta a medio bajar se borra."""
        d = self.root / f"{uuid}{REPLACEMENT}"
        if not (d / "meta.json").exists():  # (uno ya listo para subir no se toca)
            shutil.rmtree(d, ignore_errors=True)

    # ---- envío ----
    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="outbox", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(10)

    def pending(self) -> int:
        """Lo que falta subir (un clip del grabador a medio bajar todavía no es algo para subir)."""
        return sum(1 for d in self.root.iterdir() if d.is_dir() and (d / "meta.json").exists())

    def _loop(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            try:
                self.flush_once()
                backoff = 2.0
                self._wake.wait(5.0)
            except httpx.HTTPError as exc:
                log.warning("Servidor no disponible (%s); reintento en %.0fs", exc, backoff)
                self._wake.wait(backoff)
                backoff = min(backoff * 2, 120.0)
            except Exception:
                log.exception("Error en la cola de envío")
                self._wake.wait(10.0)
            self._wake.clear()

    def flush_once(self) -> int:
        """Procesa toda la cola una vez. Devuelve cuántos eventos quedaron completos."""
        done = 0
        dirs = sorted((d for d in self.root.iterdir() if d.is_dir() and (d / "meta.json").exists()),
                      key=lambda d: d.stat().st_mtime)
        for d in dirs:
            state = _read_json(d / "state.json") or {}
            meta = _read_json(d / "meta.json")
            if meta is None:
                continue
            if meta.get("replace"):  # el clip del grabador de una alerta que ya se subió con el de la máquina
                if (self.root / str(meta["uuid"])).exists():
                    continue  # (la alerta todavía no terminó de subirse: después)
                clip_info = _read_json(d / "clip.json") or {}
                clip = d / "clip.mp4"
                if clip_info.get("source") and clip.exists():
                    offset = clip_info.get("offset_s")
                    self.client.put_clip(meta["uuid"], clip, clip_info["source"], replace=True,
                                         **({"offset": offset} if isinstance(offset, (int, float)) else {}))
                shutil.rmtree(d, ignore_errors=True)
                done += 1
                continue
            if not state.get("posted"):
                self.client.post_event(meta, (d / "snapshot.jpg").read_bytes())
                state["posted"] = True
                _write_json(d / "state.json", state)
            clip_info = _read_json(d / "clip.json")
            if clip_info is None:
                if time.time() - meta.get("queued_at", time.time()) < CLIP_GIVE_UP_SECONDS:
                    continue
                clip_info = {"source": None}
            clip = d / "clip.mp4"
            if clip_info.get("source") and clip.exists() and not state.get("clip_uploaded"):
                offset = clip_info.get("offset_s")
                self.client.put_clip(meta["uuid"], clip, clip_info["source"],
                                     **({"offset": offset} if isinstance(offset, (int, float)) else {}))
                state["clip_uploaded"] = True
                _write_json(d / "state.json", state)
            shutil.rmtree(d, ignore_errors=True)
            done += 1
        return done


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(path)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def login_pc(server: str, username: str, password: str, pc_name: str, verify: bool | str = True) -> dict:
    """Vincula esta PC con usuario y clave de administrador. Devuelve {token, name, id}.
    Lanza ValueError con un mensaje para mostrar si el servidor rechaza los datos."""
    try:
        r = httpx.post(server.rstrip("/") + "/api/agent/login", timeout=30.0, verify=verify,
                       json={"username": username, "password": password, "pc_name": pc_name})
    except httpx.HTTPError as exc:
        raise ValueError(f"No se pudo conectar con el servidor ({type(exc).__name__}). Revisá internet.") from exc
    if r.status_code != 200:
        try:
            msg = r.json().get("detail") or r.text
        except ValueError:
            msg = r.text
        raise ValueError(str(msg)[:200])
    return r.json()


# «caras»: tapa las caras de las cámaras de identidad reservada (plan «Prevenir acoso», core/caras.py) antes de
# guardar, mandar o mostrar nada de ellas
CAPS = ("caras",)


class ServerClient:
    """Cliente HTTP del agente contra la API de Vigía."""

    def __init__(self, base_url: str, token: str, timeout: float = 30.0, verify: bool | str = True,
                 http: httpx.Client | None = None):
        self.http = http or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, verify=verify)
        self.http.headers["X-Agent-Token"] = token
        # lo que este programa sabe hacer (`CAPS`): el servidor no le da una cámara de identidad reservada a una
        # máquina o una app que no avisa que tapa las caras (una versión anterior la subiría sin tapar)
        self.http.headers["X-Vigia-Caps"] = ",".join(CAPS)
        # Para subir y bajar archivos de Supabase: sin el token del agente.
        self.files = httpx.Client(timeout=httpx.Timeout(60.0, read=600.0, write=600.0), verify=verify,
                                  follow_redirects=True)

    def config(self) -> dict:
        r = self.http.get("/api/agent/config")
        r.raise_for_status()
        return r.json()

    def status(self, payload: dict) -> dict:
        r = self.http.post("/api/agent/status", json=payload)
        r.raise_for_status()
        try:
            return r.json()
        except ValueError:
            return {}

    def leaving(self, reason: str) -> dict:
        """Máquina de análisis: la nube la va a sacar (Spot). El servidor pasa sus cámaras a otras ya."""
        r = self.http.post("/api/agent/leaving", json={"reason": reason}, timeout=10.0)
        r.raise_for_status()
        return r.json()

    # ---- cámaras a demanda (app de escritorio) ----
    def catalog(self) -> list[dict]:
        """Todas las cámaras, para elegir cuáles abrir en «En vivo»."""
        r = self.http.get("/api/agent/catalog")
        r.raise_for_status()
        return r.json()["cameras"]

    def view(self, camera_ids: list[int]) -> list[dict]:
        """Cómo conectarse a las cámaras que se abren en «En vivo» para mirarlas (sin analizar)."""
        r = self.http.post("/api/agent/view", json={"camera_ids": camera_ids})
        r.raise_for_status()
        return r.json()["cameras"]

    def tune(self, camera_id: int) -> dict:
        """Todo lo de una cámara para ajustarla en esta PC: {camera: config como la de /config, raw: zonas y reglas
        tal como se guardan, tuning, tuning_notes, analyzed}."""
        r = self.http.post("/api/agent/tune", json={"camera_id": camera_id})
        r.raise_for_status()
        return r.json()

    def watch(self, camera_ids: list[int]) -> dict:
        """Las cámaras abiertas en esta PC (las analiza mientras estén abiertas)."""
        r = self.http.put("/api/agent/watch", json={"camera_ids": camera_ids})
        r.raise_for_status()
        return r.json()

    # ---- métricas ----
    def post_metrics(self, buckets: list[dict]) -> dict:
        r = self.http.post("/api/agent/metrics", json={"buckets": buckets})
        r.raise_for_status()
        return r.json()

    # ---- vista en vivo ----
    def stream_url(self, camera_id: int, kind: str = "live", quality: str = "sub",
                   start: datetime | None = None, end: datetime | None = None, protocol: str = "hls") -> str:
        """Link de video de una cámara por Hik-Connect (lo pide el servidor a la API de Hikvision)."""
        body = {"kind": kind, "quality": quality, "start": start.isoformat() if start else None,
                "end": end.isoformat() if end else None}
        if protocol != "hls":
            body["protocol"] = protocol
        r = self.http.post(f"/api/agent/cameras/{camera_id}/stream-url", json=body, timeout=40.0)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text[:200]
            raise RuntimeError(f"Hik-Connect: {detail or r.status_code}")
        data = r.json()
        url, got = data["url"], data.get("protocol")
        # Un servidor de antes del plan B ignora el formato y manda HLS; el de e5fdc0e manda el formato pedido sin
        # decirlo; los nuevos lo confirman. Solo se rechaza si confirma otro o si, sin confirmar, mandó un HLS.
        if protocol != "hls" and (got not in (None, protocol) or (got is None and ".m3u8" in url.split("?")[0])):
            from .hikconnect import FormatNotGiven
            raise FormatNotGiven(f"el servidor todavía no sabe pedir el video en {protocol.upper()} (falta publicarlo)")
        return url

    def live_upload_url(self, camera_id: int, faces: bool = False) -> str:
        """`faces`: los cuadros van con las caras tapadas (cámara de identidad reservada: el servidor solo acepta
        esos, y los guarda aparte)."""
        r = self.http.post(f"/api/agent/cameras/{camera_id}/live-url", **({"params": {"faces": 1}} if faces else {}))
        r.raise_for_status()
        return r.json()["upload_url"]

    def upload_bytes(self, url: str, data: bytes, content_type: str) -> None:
        headers = {"Content-Type": content_type, "x-upsert": "true", "cache-control": "no-cache, max-age=0"}
        if url.startswith("/"):  # almacenamiento local del servidor (desarrollo)
            r = self.http.put(url, content=data, headers=headers)
        else:
            r = self.files.put(url, content=data, headers=headers, timeout=15.0)
        r.raise_for_status()

    def _rejected(self, r: httpx.Response, what: str) -> bool:
        """True si el servidor rechazó el dato (no reintentar); lanza si es un error temporal."""
        if r.status_code >= 500 or r.status_code in (401, 429):
            r.raise_for_status()
        if r.status_code >= 400:
            log.error("El servidor rechazó %s: %s", what, r.text[:300])
            return True
        return False

    def post_event(self, meta: dict, snapshot: bytes) -> dict:
        r = self.http.post("/api/agent/events", data={"meta": json.dumps(meta, ensure_ascii=False)},
                           files={"snapshot": ("snapshot.jpg", snapshot, "image/jpeg")})
        if self._rejected(r, f"el evento {meta.get('uuid')}"):
            return {}
        return r.json()

    def put_clip(self, uuid: str, path: Path, source: str, offset: float | None = None,
                 replace: bool = False) -> None:
        """Sube el clip. `offset`: en qué segundo del clip está la alerta (un servidor viejo lo ignora). `replace`: es
        el clip del grabador, que reemplaza al que la alerta ya tenía (va a otro archivo; el servidor borra el
        anterior. Un servidor viejo lo ignora y lo pisa en el mismo archivo)."""
        extra = {"replace": True} if replace else {}
        r = self.http.post(f"/api/agent/events/{uuid}/clip-upload", **({"json": extra} if extra else {}))
        if self._rejected(r, f"el clip {uuid}"):
            return
        info = r.json()
        self.upload(info["upload_url"], path, info.get("content_type", "video/mp4"))
        body = {"source": source, **({"offset_s": offset} if offset is not None else {}), **extra}
        r = self.http.post(f"/api/agent/events/{uuid}/clip-done", json=body)
        self._rejected(r, f"el clip {uuid}")

    def upload(self, url: str, path: Path, content_type: str) -> None:
        with open(path, "rb") as fh:
            if url.startswith("/"):  # almacenamiento local del servidor (desarrollo)
                r = self.http.put(url, content=fh.read(), headers={"Content-Type": content_type})
            else:
                r = self.files.put(url, content=fh, headers={"Content-Type": content_type, "x-upsert": "true"})
        r.raise_for_status()

    def download(self, url: str, dest: Path) -> None:
        client = self.http if url.startswith("/") else self.files
        with client.stream("GET", url) as r:
            r.raise_for_status()
            with open(dest, "wb") as out:
                for chunk in r.iter_bytes(1024 * 1024):
                    out.write(chunk)

    def preview(self, camera_id: int, jpg: bytes, faces: bool = False) -> None:
        """Deja `jpg` como la imagen de la cámara. `faces`: va con las caras tapadas (en una cámara de identidad
        reservada el servidor solo acepta esas)."""
        self.http.post(f"/api/agent/cameras/{camera_id}/preview", **({"params": {"faces": 1}} if faces else {}),
                       files={"image": ("preview.jpg", jpg, "image/jpeg")}).raise_for_status()

    # ---- videos importados ----
    def next_job(self) -> dict | None:
        r = self.http.get("/api/agent/jobs")
        r.raise_for_status()
        return None if r.status_code == 204 else r.json()

    def import_progress(self, iid: int, progress: float) -> bool:
        r = self.http.post(f"/api/agent/imports/{iid}/progress", json={"progress": progress})
        return r.status_code < 400

    def import_done(self, iid: int, duration_s: float | None) -> None:
        self.http.post(f"/api/agent/imports/{iid}/done", json={"duration_s": duration_s}).raise_for_status()

    def import_fail(self, iid: int, error: str) -> None:
        self.http.post(f"/api/agent/imports/{iid}/fail", json={"error": error[:500]})

    # ---- alarmas de Hik-Partner Pro ----
    def next_alarm(self) -> dict | None:
        r = self.http.get("/api/agent/alarms/next")
        r.raise_for_status()
        return None if r.status_code == 204 else r.json()

    def alarm_done(self, aid: int, result: str, stats: dict, event_uuid: str | None = None) -> None:
        r = self.http.post(f"/api/agent/alarms/{aid}/done",
                           json={"result": result, "stats": stats, "event_uuid": event_uuid})
        self._rejected(r, f"el resultado de la alarma {aid}")

    def alarm_fail(self, aid: int, error: str, retry: bool = True) -> None:
        self.http.post(f"/api/agent/alarms/{aid}/fail", json={"error": error[:500], "retry": retry})

    # ---- alarmas que avisa el propio grabador ----
    def post_device_alarm(self, camera_id: int, event_type: str, occurred_at: str, target: str | None = None,
                          raw: dict | None = None) -> dict:
        r = self.http.post("/api/agent/alarms", json={"camera_id": camera_id, "event_type": event_type,
                                                      "occurred_at": occurred_at, "target": target, "raw": raw or {}})
        if self._rejected(r, f"la alarma de la cámara {camera_id}"):
            return {}
        return r.json()
