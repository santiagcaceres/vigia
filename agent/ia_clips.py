"""«Entrenar IA hurtos» (pestaña de la app, agent/entrenar_ia.py): analizar un clip EN ESTA PC y guardar lo que salió.

Pedido del dueño (9 nov): «subiremos clips y pondremos si hubo hurto y dónde; aplicarle la IA de YOLO y la postura a
estos videos y ahí entrenaremos a la IA». A la nube va el análisis (recuadros, esqueletos, bolsos y los rasgos por
ventana que arma core/hurto_ia.py) y, desde el 7 dic (el dueño: «que quede el video también, para que sea más fácil
para los operarios entrenar»), una copia liviana del video (`light_copy`): así cualquier PC lo ve al marcar.

- `analyze`: lee el video a 5 cuadros por segundo (por el reloj del video, como «🎞 Clips»), con píxeles cuadrados
  («1080p lite»), y en cada cuadro: personas con el YOLO de la app y la sensibilidad de la cámara
  (core/detectors.tuned), bolsos en la misma pasada (core/pose.detect_with_bags), seguimiento (core/tracker) y la
  postura de TODAS las personas del alto mínimo de los gestos (core/pose.look; aunque la cámara no tenga gestos).
  Devuelve los registros de cuadro de core/hurto_ia.frame_record (los mismos que arman las máquinas en vivo):
  `{"t", "w", "h", "people": [{"id", "box", "kp"}], "bags"}`, en píxeles del cuadro analizado.
- `clip_uuid`: el mismo video da el mismo identificador en cualquier PC (sha1 del tamaño, el primer y el último MB):
  subirlo dos veces actualiza el mismo clip.
- `light_copy`: la copia para la nube: píxeles cuadrados, a lo sumo 960 de ancho y 12 cuadros/s, con el MISMO reloj que
  `analyze` (cada cuadro en su segundo: los recuadros caen donde van).
- `LocalClips`: en `<datos>/entrenamiento/` quedan la ruta del video de cada clip (`videos.json`) y sus cuadros
  (`<uuid>.json.gz`, lo mismo que se sube a la nube): así se dibuja el esqueleto sin volver a analizar. Los videos
  bajados de la nube van a `nube/` (como mucho `CLOUD_KEEP_BYTES`: se borran los más viejos).

Nada de esto importa el servidor (usa OpenCV).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2

from core.deteccion import DetectionConfig
from core.detectors import tuned
from core.gestos import GestureConfig
from core.imagen import pixel_aspect, square_pixels
from core.pose import detect_with_bags, look
from core.tracker import CentroidTracker

log = logging.getLogger("vigia.ia_clips")

FPS = 5.0  # cuadros por segundo que se analizan (como las máquinas con hurto)
MAX_CLIP_S = 1800.0  # tope por clip (30 min; core.hurto_ia.MAX_CLIP_S)
HASH_CHUNK = 1024 * 1024
DATA_VERSION = 1  # formato del .json.gz (los cuadros)
LIGHT_MAX_W = 960  # la copia del video para la nube: ancho máximo…
LIGHT_MAX_FPS = 12.0  # …y cuadros por segundo (para mirar y marcar alcanza; un clip de 5 min pesa unos MB)
CLOUD_KEEP_BYTES = 3 * 1024**3  # videos bajados de la nube que se guardan en esta PC (los más viejos se borran)


class ClipError(Exception):
    """El clip no se pudo analizar (no abre, no tiene cuadros…): el mensaje es para el usuario."""


def max_clip_seconds() -> float:
    try:
        from core.hurto_ia import MAX_CLIP_S as m
        return float(m)
    except Exception:  # noqa: BLE001 - (core/hurto_ia.py todavía no está o es de otra versión)
        return MAX_CLIP_S


def clip_uuid(path: str | Path) -> str:
    """Identificador del video: sha1 del tamaño + el primer y el último MB (40 letras). Leer el archivo entero de un
    clip de 30 min tardaría; así es instantáneo y dos copias del mismo video dan lo mismo."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with open(p, "rb") as fh:
        h.update(fh.read(HASH_CHUNK))
        if size > HASH_CHUNK:
            fh.seek(max(HASH_CHUNK, size - HASH_CHUNK))
            h.update(fh.read(HASH_CHUNK))
    return h.hexdigest()


def analyze(path: str | Path, detector, pose, fps: float = FPS, detection: DetectionConfig | dict | None = None,
            stop: threading.Event | None = None, progress: Callable[[float, float], None] | None = None,
            max_seconds: float | None = None, on_frame: Callable[[dict], None] | None = None) -> dict:
    """Analiza el video `path` en esta PC. `detector`: el YOLO compartido de la app (con `detection`, la sensibilidad
    y «Personas lejos» de la cámara, sin tocar el compartido); `pose`: el estimador de postura (None = sin
    esqueletos). `stop`: frena (ClipError «se frenó»). `progress(parte_hecha, segundos)`. `on_frame(registro)`: cada
    cuadro apenas se analiza (el reproductor de «Alertas» dibuja lo que ya está, sin esperar al final).

    Devuelve `{"frames": [registros], "duration_s", "fps", "width", "height", "people", "video_fps", "truncated",
    "posed"}`: `people` = cuántas personas distintas se siguieron; `posed` = en cuántos registros de persona se vio la
    postura. ClipError si no se puede abrir o no tiene cuadros."""
    stop = stop or threading.Event()
    limit = max_seconds if max_seconds is not None else max_clip_seconds()
    det = tuned(detector, detection if isinstance(detection, DetectionConfig) else DetectionConfig.from_dict(detection))
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ClipError("no se pudo abrir (si es .dav o .264, exportalo del grabador como MP4 o AVI)")
    from core.hurto_ia import frame_record  # (el registro de cuadro es el mismo que usan las máquinas en vivo)

    from .worker import MediaClock
    gest = GestureConfig()
    frames: list[dict] = []
    ids: set[int] = set()
    posed = 0
    truncated = False
    size = (0, 0)
    try:
        n, vfps = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0, cap.get(cv2.CAP_PROP_FPS) or 0
        dur = n / vfps if n > 0 and 1 <= vfps <= 120 else None
        sar = pixel_aspect(cap)
        clock, last, ts = MediaClock(cap), -1e9, 0.0
        tracker = CentroidTracker()
        step = 1.0 / max(1.0, float(fps))
        while True:
            if stop.is_set():
                raise ClipError("se frenó")
            if not cap.grab():
                break
            ts = clock.tick()
            if ts - last < step - 1e-3:
                continue
            if ts > limit:
                truncated = True
                break
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            if sar:
                frame = square_pixels(frame, sar)
            last = ts
            h, w = frame.shape[:2]
            size = (w, h)
            dets, bags = detect_with_bags(det, frame, True)
            tracks = tracker.update(dets, ts, frame)
            if pose is not None:  # todas las personas del alto mínimo de los gestos (el mismo que en las máquinas)
                look(pose, frame, tracks, gest.min_height(h))
            else:
                for t in tracks:
                    t.kpts = None
            rec = frame_record(ts, (w, h), tracks, bags)
            frames.append(rec)
            if on_frame is not None:
                on_frame(rec)
            ids.update(p["id"] for p in rec["people"])
            posed += sum(1 for p in rec["people"] if p["kp"] is not None)
            if progress is not None:
                progress(min(ts / dur, 1.0) if dur else 0.0, ts)
    finally:
        cap.release()
    if not frames:
        raise ClipError("no tiene cuadros que se puedan leer")
    duration = max(ts, frames[-1]["t"]) if not truncated else frames[-1]["t"]
    if dur and not truncated:
        duration = max(duration, min(dur, limit))
    return {"frames": frames, "duration_s": round(duration, 2), "fps": float(fps), "width": size[0],
            "height": size[1], "people": len(ids), "video_fps": round(float(vfps), 2) if vfps else None,
            "truncated": truncated, "posed": posed}


def light_copy(src: str | Path, dst: str | Path, max_w: int = LIGHT_MAX_W, max_fps: float = LIGHT_MAX_FPS,
               stop: threading.Event | None = None, progress: Callable[[float], None] | None = None,
               max_seconds: float | None = None) -> dict:
    """La copia liviana de `src` para la nube, en `dst` (MP4): píxeles cuadrados, a lo sumo `max_w` de ancho y
    `max_fps` cuadros por segundo, con el mismo reloj que `analyze` (MediaClock): el cuadro k de la copia es el primero
    del original en el segundo k/fps o después, así el registro del segundo t cae sobre el cuadro de la copia del
    segundo t. Devuelve `{"size", "width", "height", "fps", "codec", "frames"}`. ClipError si no se puede."""
    from .grabacion import open_writer
    from .worker import MediaClock
    stop = stop or threading.Event()
    limit = max_seconds if max_seconds is not None else max_clip_seconds()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise ClipError("no se pudo abrir el video para hacer la copia")
    writer, codec, size, k = None, "", None, 0
    try:
        vfps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        dur = n / vfps if n > 0 and 1 <= vfps <= 120 else None
        out_fps = float(min(max_fps, vfps)) if 1 <= vfps <= 120 else float(max_fps)
        sar = pixel_aspect(cap)
        clock = MediaClock(cap)
        while True:
            if stop.is_set():
                raise ClipError("se frenó")
            if not cap.grab():
                break
            ts = clock.tick()
            if ts > limit:
                break
            if ts + 1e-6 < k / out_fps:
                continue  # (todavía no llegó el segundo del próximo cuadro de la copia: no hace falta decodificarlo)
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            if sar:
                frame = square_pixels(frame, sar, shrink=True)
            if writer is None:
                h, w = frame.shape[:2]
                f = min(1.0, max_w / max(w, 1))
                size = (max(2, int(round(w * f / 2)) * 2), max(2, int(round(h * f / 2)) * 2))
                writer, codec = open_writer(Path(dst), out_fps, size)
                if writer is None:
                    raise ClipError("esta PC no puede escribir videos MP4")
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            while k / out_fps <= ts + 1e-6:  # (si en el original faltan cuadros, se repite el último)
                writer.write(frame)
                k += 1
            if progress is not None and dur:
                progress(min(ts / dur, 1.0))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if k == 0 or size is None:
        raise ClipError("no tiene cuadros que se puedan leer")
    return {"size": Path(dst).stat().st_size, "width": size[0], "height": size[1], "fps": out_fps, "codec": codec,
            "frames": k}


def pack(meta: dict, frames: list[dict]) -> bytes:
    """El .json.gz de un clip: los cuadros y unos datos (lo que se sube a la nube y queda en esta PC)."""
    body = {"version": DATA_VERSION, **meta, "frames": frames}
    return gzip.compress(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8"), 6)


def unpack(data: bytes) -> dict:
    """Lee un .json.gz de cuadros (también una lista sola de cuadros, o ya descomprimido: un almacenamiento que lo
    sirve con «Content-Encoding: gzip» llega descomprimido). ValueError si no se entiende."""
    try:
        raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
        body = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError(f"los datos del clip no se pueden leer ({exc})") from exc
    if isinstance(body, list):
        body = {"frames": body}
    if not isinstance(body, dict) or not isinstance(body.get("frames"), list):
        raise ValueError("los datos del clip no tienen cuadros")
    return body


class LocalClips:
    """Lo que queda en esta PC de cada clip de entrenamiento (`<datos>/entrenamiento/`): la ruta del video
    (`videos.json`, por uuid) y sus cuadros (`<uuid>.json.gz`)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.file = self.folder / "videos.json"
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        try:
            if self.file.exists():
                self._data = json.loads(self.file.read_text(encoding="utf-8")).get("videos", {})
        except (OSError, ValueError) as exc:
            log.warning("No se pudo leer la lista de videos de entrenamiento (%s): empieza vacía", exc)

    def path_of(self, uuid: str | None) -> str | None:
        """La ruta del video si está en esta PC (y el archivo sigue ahí): el original o la copia bajada de la nube."""
        with self._lock:
            d = self._data.get(uuid or "")
        p = (d or {}).get("path")
        return p if p and Path(p).is_file() else None

    def is_cloud(self, uuid: str | None) -> bool:
        """El video de esta PC es la copia bajada de la nube (no el original que se analizó)."""
        with self._lock:
            return bool((self._data.get(uuid or "") or {}).get("nube"))

    def original_of(self, uuid: str | None) -> str | None:
        """El video original (el que se analizó acá), si está en esta PC: el que se sube a la nube."""
        return None if self.is_cloud(uuid) else self.path_of(uuid)

    @property
    def cloud_dir(self) -> Path:
        return self.folder / "nube"

    def cloud_file(self, uuid: str) -> Path:
        return self.cloud_dir / f"{uuid}.mp4"

    def keep_cloud(self, keep: str | None = None, limit: int = CLOUD_KEEP_BYTES) -> None:
        """Los videos bajados de la nube no pasan de `limit`: se borran los más viejos (menos el `keep`)."""
        try:
            files = sorted((f for f in self.cloud_dir.glob("*.mp4") if f.stem != keep),
                           key=lambda f: f.stat().st_mtime, reverse=True)
        except OSError:
            return
        total = sum(f.stat().st_size for f in files) + (self.cloud_file(keep).stat().st_size
                                                        if keep and self.cloud_file(keep).is_file() else 0)
        for f in reversed(files):
            if total <= limit:
                break
            try:
                total -= f.stat().st_size
                f.unlink()
            except OSError:
                pass

    def known(self, uuid: str | None) -> bool:
        with self._lock:
            return (uuid or "") in self._data

    def link(self, uuid: str, path: str | Path, cloud: bool = False) -> None:
        with self._lock:
            self._data[uuid] = {"path": os.path.abspath(str(path)), "added": datetime.now().isoformat(timespec="seconds"),
                                **({"nube": True} if cloud else {})}
        self._save()

    def forget(self, uuid: str) -> None:
        cloud = self.is_cloud(uuid)
        with self._lock:
            self._data.pop(uuid, None)
        self._save()
        try:
            self.data_file(uuid).unlink(missing_ok=True)
            if cloud:  # (la copia bajada de la nube es nuestra; el original de quien lo subió no se toca)
                self.cloud_file(uuid).unlink(missing_ok=True)
        except OSError:
            pass

    def data_file(self, uuid: str) -> Path:
        return self.folder / f"{uuid}.json.gz"

    def save_data(self, uuid: str, data: bytes) -> None:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp = self.data_file(uuid).with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, self.data_file(uuid))
        except OSError as exc:
            log.warning("No se pudieron guardar los cuadros del clip en esta PC: %s", exc)

    def load_data(self, uuid: str) -> dict | None:
        f = self.data_file(uuid)
        if not f.is_file():
            return None
        try:
            return unpack(f.read_bytes())
        except (OSError, ValueError) as exc:
            log.warning("Los cuadros guardados del clip %s no se pueden leer (%s)", uuid[:8], exc)
            return None

    def _save(self) -> None:
        with self._lock:
            text = json.dumps({"videos": self._data}, ensure_ascii=False, indent=1)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, self.file)
        except OSError as exc:
            log.warning("No se pudo guardar la lista de videos de entrenamiento: %s", exc)
