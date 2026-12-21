"""El clip de la alerta con todos los cuadros que mandó la cámara: «fluido» (21 dic, el dueño: «si tenés que hacer
esperar 10 segundos, 15, 20 o algo así para que funcionen mejor los videos, más fluidos, y en caso de acoso que se vean
pixeladas las caras, hacelo»).

**Por qué.** El clip que arma la máquina salía de los cuadros que ANALIZÓ (unos 5 por segundo con gente, 1 en los ratos
quietos): se ve «a saltos». La cámara manda 8, 12, 15 o 25 por segundo; los demás se leían y se tiraban.

**Cómo.** La máquina guarda en memoria los últimos segundos del video tal como llegan, comprimidos
(`video_av.AvCapture`, `ring_s`): eso no gasta procesador. Recién cuando hay una alerta (y pasaron sus segundos de
después) se cortan los paquetes de ese tramo (`AvCapture.cut`) y acá, en el hilo de los clips, se decodifican, se
quedan hasta `MAX_FPS` cuadros por segundo, se achican al ancho del clip y pasan a JPEG: la misma lista
`(segundo, JPEG)` que usa `core.clips.write_mp4`, pero con todos los cuadros. La alerta sale igual de rápido (su foto no
espera al clip); el clip tarda 1 a 3 segundos más en armarse.

**Identidad reservada (plan «Prevenir acoso»).** Ningún cuadro del clip fluido se guarda sin pasar por el detector, la
postura y el filtro de caras (`core/caras.py`), como en vivo, y acá además se conoce lo que viene después: una cara se
tapa también en los cuadros ANTERIORES al primero en que el detector vio a esa persona (`caras.two_sided`). Todo en
memoria: no se escribe ningún archivo sin tapar. Si algo falla, queda el clip de siempre (el de los cuadros
analizados, que ya salieron tapados).

**Cuándo no hay clip fluido** (queda el de siempre, sin error): la cámara no se lee con PyAV (Hik-Connect, HLS, una
máquina sin `VIGIA_VIDEO_PLACA=proceso`), lo guardado no cubre el tramo (recién conectada, un corte en el medio, un
cuadro clave cada más de 20 s), el video no se pudo decodificar, ya se están armando `SLOTS` clips fluidos en este
proceso, o `VIGIA_CLIP_FLUIDO=no`.
"""

from __future__ import annotations

import logging
import os
import statistics
import threading
from collections.abc import Callable, Iterator

import cv2
import numpy as np

from core import caras
from core.clips import MAX_CLIP_FPS
from core.imagen import square_pixels

log = logging.getLogger("vigia.clip_fluido")

MAX_FPS = MAX_CLIP_FPS  # como mucho tantos cuadros por segundo en el clip (una cámara de 25 queda en 12,5)
JPEG_QUALITY = 80
SLOTS = 2  # clips fluidos armándose a la vez por proceso (los demás salen como siempre: no se hace cola)
RING_EXTRA_S = 4.0  # el anillo guarda el largo del clip más esto (lo que tarda el análisis en cerrarlo)
RING_MAX_S = 60.0  # …y nunca más que esto (clips de más de un minuto: como siempre)
EDGE_S = 0.25  # el clip fluido arranca y termina a lo sumo esto corrido del de siempre
JITTER_MAX_S = 2.0  # si la hora del video y la de llegada se separan más que esto, la hora del video no sirve
MIN_GAIN = 1.3  # se usa si tiene al menos esto de veces los cuadros del clip de siempre (si no, no cambia nada)

_slots = threading.BoundedSemaphore(SLOTS)


class NotFluid(Exception):
    """No se pudo armar el clip fluido (el motivo, en pocas palabras): queda el de siempre."""


def enabled() -> bool:
    return (os.getenv("VIGIA_CLIP_FLUIDO") or "si").strip().lower() not in ("no", "0", "false", "off")


def ring_seconds(clip_max: float) -> float:
    """Cuántos segundos de video guardar para poder armar el clip fluido (0 = apagado)."""
    return min(float(clip_max) + RING_EXTRA_S, RING_MAX_S) if enabled() else 0.0


def timeline(packets: list) -> Callable[[object, float], float]:
    """Cuándo se vio cada cuadro, en el reloj en que llegaron los paquetes: por la hora que trae el video (pareja,
    sin los tirones de la red ni los cuadros que llegaron de golpe), puesta en hora con la mediana de la diferencia
    con la llegada. Si la hora del video no sirve (falta, salta o se separa de la llegada), la de llegada."""
    arrived = {p.pts: t for t, p in packets if p.pts is not None}
    media = [(t, float(p.pts * p.time_base)) for t, p in packets if p.pts is not None and p.time_base]
    off = None
    if len(media) >= 2 and len(media) == len(packets):
        off = statistics.median(t - m for t, m in media)
        if max(abs(t - m - off) for t, m in media) > JITTER_MAX_S:
            off = None

    def when(frame, fallback: float) -> float:
        pts = frame.pts
        if off is not None and pts is not None and frame.time_base:
            return float(pts * frame.time_base) + off
        return arrived.get(pts, fallback)

    return when


def decode(cut, max_fps: float = MAX_FPS) -> Iterator[tuple[float, object]]:
    """Los cuadros del tramo (cuándo [reloj de llegada], cuadro de PyAV), de `cut.start` a `cut.end` y a lo sumo
    `max_fps` por segundo. Decodifica desde el cuadro clave (lo anterior al tramo se decodifica y se tira)."""
    import av

    try:
        ctx = av.CodecContext.create(cut.codec, "r")
    except Exception as exc:
        raise NotFluid(f"sin decodificador para {cut.codec or '?'}") from exc
    if cut.extradata:
        ctx.extradata = cut.extradata
    ctx.thread_count = 1
    when = timeline(cut.packets)
    gap = 1.0 / max_fps - 0.004
    last = -1e18
    errors = 0
    t_last = cut.packets[-1][0] if cut.packets else cut.end
    for t_arr, packet in [*cut.packets, (t_last, None)]:  # (None al final: lo que el decodificador tenía guardado)
        try:
            frames = ctx.decode(packet)
        except Exception:  # noqa: BLE001 - un paquete roto: como ffmpeg, se sigue con el próximo
            errors += 1
            if errors > 5:
                raise NotFluid("el video no se pudo decodificar") from None
            continue
        for f in frames:
            t = when(f, t_arr)
            if t > cut.end + EDGE_S:
                return
            if t < cut.start - EDGE_S or t - last < gap:
                continue
            last = t
            yield t, f


def _bgr(frame, sar: float | None) -> np.ndarray:
    from .video_av import to_bgr

    img = to_bgr(frame)
    return square_pixels(img, sar, shrink=True) if sar else img


def _jpeg(img: np.ndarray) -> bytes:
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise NotFluid("no se pudo comprimir un cuadro")
    return jpg.tobytes()


def build(cut, offset: float, shrink: Callable[[np.ndarray], np.ndarray], sar: float | None = None,
          people: Callable[[np.ndarray], list] | None = None, max_fps: float = MAX_FPS) -> list[tuple[float, bytes]]:
    """Los cuadros del clip fluido: (segundo en el reloj del análisis = llegada + `offset`, JPEG al ancho del clip).

    `people` (identidad reservada): la función que dice a quién taparle la cara en un cuadro (`caras.find_people` con
    el detector y la postura de la cámara). Con ella, cada cuadro pasa por ahí antes de guardarse: primero se mira
    todo el tramo (quién está en cada cuadro) y después se tapa, también lo que el detector vio recién un momento
    después. Si algo falla en el camino sale `NotFluid` o el error tal cual: quien llama usa el clip de siempre.
    """
    out: list[tuple[float, bytes]] = []
    if people is None:
        for t, f in decode(cut, max_fps):
            out.append((t + offset, _jpeg(shrink(_bgr(f, sar)))))
        return out
    seen = [(t, people(_bgr(f, sar))) for t, f in decode(cut, max_fps)]  # 1.ª pasada: quién está en cada cuadro
    heads = caras.two_sided(seen)
    k = 0
    for t, f in decode(cut, max_fps):  # 2.ª pasada: los mismos cuadros, ahora tapados
        if k >= len(seen) or abs(seen[k][0] - t) > 1e-6:
            raise NotFluid("las dos pasadas del filtro de caras no dieron los mismos cuadros")
        img = _bgr(f, sar)
        caras.blur_boxes(img, heads[k])
        out.append((t + offset, _jpeg(shrink(img))))
        k += 1
    if k != len(seen):
        raise NotFluid("las dos pasadas del filtro de caras no dieron los mismos cuadros")
    return out


def frames_for(cut, offset: float, usual: list, shrink, sar: float | None = None, people=None,
               max_fps: float = MAX_FPS) -> tuple[list | None, str]:
    """El clip fluido para reemplazar a `usual` (los cuadros del clip de siempre), o (None, por qué no). Nunca tira un
    error: cualquier falla es «queda el de siempre»."""
    if cut is None:
        return None, "sin tramo"
    if len(usual) < 2:
        return None, "clip vacío"
    if not _slots.acquire(blocking=False):
        return None, "ocupado"
    try:
        frames = build(cut, offset, shrink, sar, people, max_fps)
    except NotFluid as exc:
        return None, str(exc)
    except Exception as exc:
        log.exception("No se pudo armar el clip fluido: queda el de siempre")
        return None, f"error ({type(exc).__name__})"
    finally:
        _slots.release()
    if len(frames) < 2:
        return None, "sin cuadros"
    if frames[0][0] > usual[0][0] + 1.0 or frames[-1][0] < usual[-1][0] - 1.0:
        return None, "tramo incompleto"
    if len(frames) < MIN_GAIN * len(usual):
        return None, "sin más cuadros"
    return frames, ""
