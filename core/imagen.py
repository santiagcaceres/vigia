"""Píxeles no cuadrados: los grabadores graban «1080p lite» (Hikvision; «1080N» en Dahua) como 960x1080 con píxeles
el doble de anchos. OpenCV no lo corrige: las personas quedan flacas, el detector falla más y los gestos (que comparan
distancias horizontales con verticales) no andan. Lo usan las máquinas (video en vivo y tramos de alarmas) y
«Configurar…», para que lo que se prueba sea lo mismo que se analiza.
"""

from __future__ import annotations

import cv2
import numpy as np

# Muchos videos exportados y transmisiones no lo declaran (el de Góndolas ventana de Minas, 27 oct): se reconocen por la
# proporción. Un 16:9 con la mitad de las columnas queda en 0,89 de ancho/alto (960x1080, 640x720, 1280x1440), y
# algunos grabadores mandan además las 8 filas de relleno del códec: 960x1088, 0,88. Hasta el 22 dic se miraba una lista
# de tamaños sin ese: las 12 cámaras de adentro de Cristino se analizaron aplastadas desde el 5 de noviembre, y los
# clips del grabador de Mayorista (1280x1446) se veían así en la app. Ninguna cámara común da esa proporción: 4:3 es
# 1,33; las puestas de costado, 0,56 o 0,75.
LITE_RATIO = (0.87, 0.90)


def is_lite(w: float, h: float) -> bool:
    """¿Es un «1080p lite» (16:9 con píxeles el doble de anchos), por la proporción del cuadro?"""
    return w >= 320 and h > 0 and LITE_RATIO[0] <= w / h <= LITE_RATIO[1]


def pixel_aspect(cap: cv2.VideoCapture) -> float | None:
    """Forma de los píxeles del video (ancho/alto) si no son cuadrados: lo que declara el archivo o, si no lo declara,
    2,0 si tiene la proporción de los «lite»."""
    try:
        num, den = cap.get(cv2.CAP_PROP_SAR_NUM), cap.get(cv2.CAP_PROP_SAR_DEN)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    except Exception:  # noqa: BLE001 - backends sin ese dato
        return None
    if num > 0 and den > 0 and abs(num / den - 1) > 0.05:
        return num / den
    return 2.0 if is_lite(*size) else None


def frame_aspect(frame: np.ndarray) -> float | None:
    """Lo mismo mirando solo el tamaño del cuadro (cuando no se tiene el archivo o la transmisión abiertos)."""
    h, w = frame.shape[:2]
    return 2.0 if is_lite(w, h) else None


WIDE = 16 / 9
SHAPE_SLACK = 0.08  # menos deformada que esto no se toca (960x576 contra 16:9: 6 %)


def is_wide(w: float, h: float) -> bool:
    """¿El cuadro ya tiene la proporción de casi todas las cámaras (16:9)?"""
    return h > 0 and abs(w / h / WIDE - 1) <= SHAPE_SLACK


def true_ratio(w: float, h: float, declared: float | None = None) -> float | None:
    """Ancho/alto de lo que ve la cámara de verdad, según el tamaño de su calidad principal (`declared`: la forma de los
    píxeles que dice ese video). None = no se sabe: una principal que ya viene en un tamaño de televisión (704x576,
    704x480, 352x288) puede estar aplastada igual que la segunda."""
    if w <= 0 or h <= 0:
        return None
    if is_lite(w, h):
        return WIDE
    ratio = w / h * (declared or 1.0)
    if is_wide(ratio, 1):
        return WIDE
    if not declared and max(w, h) <= 720:
        return None
    return ratio if 0.4 <= ratio <= 2.4 else None


def aspect_for(w: float, h: float, ratio: float | None) -> float | None:
    """Forma de los píxeles de un cuadro de `w`x`h` que en realidad muestra una escena de proporción `ratio` (31 dic:
    muchos grabadores mandan la segunda calidad de una cámara 16:9 en 352x288, 640x480 o 704x480, aplastada y sin
    decirlo). None = así está bien, o la diferencia es tanta que no puede ser eso."""
    if not ratio or w <= 0 or h <= 0:
        return None
    sar = ratio / (w / h)
    return sar if abs(sar - 1) > SHAPE_SLACK and 0.5 <= sar <= 2.1 else None


KEEP_WIDTH = 960  # al cuadrar un video chico se lo estira hasta acá en vez de achicarle el alto


def squared_size(w: int, h: int, sar: float) -> tuple[int, int]:
    """Tamaño del cuadro con píxeles cuadrados para analizar. Los grandes se achican del lado que sobra (960x1088 →
    960x544); uno chico se estira (352x288 → 512x288): achicarle el alto le sacaría detalle a gente que ya se ve
    chica. Números pares (los pide el video de los clips)."""
    if sar > 1:
        nw = min(w * sar, max(w, KEEP_WIDTH))
        nh = nw * h / (w * sar)
    else:
        nw, nh = w * sar, h
    return max(2, 2 * round(nw / 2)), max(2, 2 * round(nh / 2)) if sar > 1 else max(1, int(nh))


def halving(size: int, new: int) -> int:
    """Cómo achicar un lado de `size` a `new`. A la mitad justa, «lineal» toma el promedio de cada par de filas: da lo
    mismo que «por área» (a lo sumo 1 de 255) y cuesta la cuarta parte (30 nov: en una máquina de AWS, cuadrar los
    «1080p lite» de 960x1088 a 960x544 llevaba 5 ms por cuadro; así, 1,5). Con otra proporción, por área (lineal
    perdería detalle o haría dientes)."""
    return cv2.INTER_LINEAR if size == 2 * new else cv2.INTER_AREA


def square_pixels(frame: np.ndarray, sar: float, shrink: bool = False) -> np.ndarray:
    """El cuadro con píxeles cuadrados. Por defecto se estira (960x1080 con píxeles 2:1 → 1920x1080, como se ve en el
    grabador); con `shrink` queda del tamaño que conviene para analizar (`squared_size`: → 960x540, igual de bien y
    cuesta menos)."""
    h, w = frame.shape[:2]
    if shrink:
        nw, nh = squared_size(w, h, sar)
        if nw > w:
            how = cv2.INTER_LINEAR
        else:
            how = halving(h, nh) if sar > 1 else halving(w, nw)
        return cv2.resize(frame, (nw, nh), interpolation=how)
    if sar > 1:
        return cv2.resize(frame, (int(round(w * sar)), h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(frame, (w, int(round(h / sar))), interpolation=cv2.INTER_LINEAR)
