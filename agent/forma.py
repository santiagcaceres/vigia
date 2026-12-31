"""La forma real de la imagen de cada cámara (31 dic, el dueño con un video de super aron: «no estamos contando entradas
a zonas»).

Qué pasaba: la persona estaba parada en la zona y la IA no la veía. Muchos grabadores mandan la segunda calidad en un
tamaño de televisión (352x288, 640x480, 704x480) aunque la cámara sea 16:9: la imagen llega aplastada, la gente sale
flaca y el detector la pierde. El video no lo dice. Con los cuadros de ese video, el mismo detector veía a la persona en
10 de 25 tal cual y en 18 a 21 de 25 con la forma real.

Cómo se sabe: la calidad principal del mismo canal tiene la proporción buena. Se abre una vez, un momento, solo para
leer su tamaño, y queda anotado en `<datos>/formas.json` (se vuelve a mirar cada tanto por si cambian la cámara). Se
pregunta de a una cámara y en otro hilo: mientras tanto se analiza como llega. Solo por RTSP y solo si lo que llega no es
ya 16:9 (Hik-Connect da pocas transmisiones a la vez: no se le pide otra)."""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import re
import threading
import time
from pathlib import Path
from typing import Callable

import cv2

from core.imagen import aspect_for, is_lite, is_wide, pixel_aspect, true_ratio

log = logging.getLogger("vigia.forma")

RECHECK_S = 14 * 86400  # cada cuánto se vuelve a mirar (cambiaron la cámara o su calidad principal)
RETRY_S = 6 * 3600  # si la principal no abrió o no sirvió

_lock = threading.Lock()
_path: Path | None = None
_known: dict[str, dict] = {}  # clave → {"ratio", "main", "at"}
_failed: dict[str, float] = {}  # clave → cuándo se puede volver a preguntar (time.monotonic)
_waiting: dict[str, list[Callable[[], None]]] = {}
_asks: "queue.Queue[tuple[str, str]]" = queue.Queue()
_thread: threading.Thread | None = None


def use(data_dir: Path) -> None:
    """Dónde se guarda lo aprendido (lo llama el agente al arrancar)."""
    global _path
    with _lock:
        _path = Path(data_dir) / "formas.json"
        _known.clear()
        _failed.clear()
        try:
            data = json.loads(_path.read_text(encoding="utf-8"))
            _known.update({k: v for k, v in data.items() if isinstance(v, dict)
                           and isinstance(v.get("ratio"), (int, float)) and 0.4 <= v["ratio"] <= 4.0})
        except (OSError, ValueError, AttributeError):
            pass


def _save() -> None:
    if _path is None:
        return
    try:
        _path.parent.mkdir(parents=True, exist_ok=True)
        tmp = _path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_known), encoding="utf-8")
        tmp.replace(_path)
    except OSError as exc:  # (se vuelve a preguntar la próxima vez)
        log.warning("No se pudo guardar la forma de las cámaras: %s", exc)


def main_url(cam, url: str) -> str | None:
    """El link de la calidad principal de la cámara que se está viendo por `url`, o None (ya es la principal, no es RTSP
    o es un link que no se sabe cambiar)."""
    if not url.lower().startswith("rtsp://"):
        return None
    if getattr(cam, "source_url", None):  # un link pegado tal cual: se le cambia la calidad si tiene forma conocida
        other = re.sub(r"(?i)(/Streaming/Channels/\d+)02(?=$|[/?])", r"\g<1>01", url)
        other = re.sub(r"(?i)([?&]subtype=)[1-9]\d*", r"\g<1>0", other)
    else:
        try:
            other = cam.live_url("main")
        except Exception:  # noqa: BLE001 - sin la principal se analiza como llega
            return None
    return other if other and other != url else None


def _key(url: str) -> str:
    """La cámara sin usuario ni clave (y sin dejar la dirección escrita en el archivo)."""
    return hashlib.sha1(re.sub(r"//[^/]*@", "//", url).encode()).hexdigest()[:20]


def _measure(url: str) -> tuple[float | None, str]:
    """Abre la calidad principal, lee su tamaño y la cierra."""
    from .worker import open_video

    cap = open_video(url, 1)
    try:
        if not cap.isOpened():
            return None, "no abrió"
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return true_ratio(w, h, None if is_lite(w, h) else pixel_aspect(cap)), f"{w}x{h}"
    finally:
        cap.release()


def _loop() -> None:
    while True:
        key, url = _asks.get()
        try:
            ratio, what = _measure(url)
        except Exception as exc:  # noqa: BLE001 - es una mejora: nunca corta el análisis
            ratio, what = None, type(exc).__name__
        with _lock:
            done = _waiting.pop(key, [])
            if ratio:
                _known[key] = {"ratio": round(ratio, 4), "main": what, "at": time.time()}
                _failed.pop(key, None)
                _save()
            else:
                _failed[key] = time.monotonic() + RETRY_S
        if not ratio:
            log.info("La calidad principal de una cámara no sirvió para saber la forma de su imagen (%s)", what)
        for fn in done:
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("forma de la imagen")


def _ask(key: str, url: str, done: Callable[[], None] | None) -> None:
    global _thread
    with _lock:
        if time.monotonic() < _failed.get(key, 0.0):
            return
        first = key not in _waiting
        _waiting.setdefault(key, []).extend([done] if done else [])
        if first:
            _asks.put((key, url))
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_loop, name="forma", daemon=True)
            _thread.start()


class Shape:
    """La forma de los píxeles de un video recién abierto: `sar` (None = cuadrados). Si todavía no se sabe la proporción
    de la cámara, la pregunta en otro hilo y `sar` se corrige sola cuando llega: hay que leerla en cada cuadro.
    `ask=False`: solo con lo ya aprendido (una foto suelta)."""

    def __init__(self, cam, url: str, cap, ask: bool = True):
        self.sar = pixel_aspect(cap)
        self.fixed = False  # la corrigió la calidad principal
        try:
            self.w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        except Exception:  # noqa: BLE001 - backends sin ese dato
            self.w = self.h = 0
        if not self.w or not self.h or is_lite(self.w, self.h) or is_wide(self.w, self.h):
            return
        main = main_url(cam, url)
        if main is None:
            return
        self._k = _key(main)
        self._apply()
        with _lock:
            old = _known.get(self._k)
        if ask and (old is None or time.time() - float(old.get("at") or 0) > RECHECK_S):
            _ask(self._k, main, self._apply)

    def _apply(self) -> None:
        with _lock:
            k = _known.get(self._k)
        if k:
            self.sar = aspect_for(self.w, self.h, k["ratio"])
            self.fixed = self.sar is not None
