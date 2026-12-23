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


def halving(size: int, new: int) -> int:
    """Cómo achicar un lado de `size` a `new`. A la mitad justa, «lineal» toma el promedio de cada par de filas: da lo
    mismo que «por área» (a lo sumo 1 de 255) y cuesta la cuarta parte (30 nov: en una máquina de AWS, cuadrar los
    «1080p lite» de 960x1088 a 960x544 llevaba 5 ms por cuadro; así, 1,5). Con otra proporción, por área (lineal
    perdería detalle o haría dientes)."""
    return cv2.INTER_LINEAR if size == 2 * new else cv2.INTER_AREA


def square_pixels(frame: np.ndarray, sar: float, shrink: bool = False) -> np.ndarray:
    """El cuadro con píxeles cuadrados. Por defecto se estira (960x1080 con píxeles 2:1 → 1920x1080, como se ve en el
    grabador); con `shrink` se achica el otro lado (→ 960x540: igual de bien para analizar y cuesta menos)."""
    h, w = frame.shape[:2]
    if shrink:
        if sar > 1:
            nh = max(1, int(round(h / sar)))
            return cv2.resize(frame, (w, nh), interpolation=halving(h, nh))
        nw = max(1, int(round(w * sar)))
        return cv2.resize(frame, (nw, h), interpolation=halving(w, nw))
    if sar > 1:
        return cv2.resize(frame, (int(round(w * sar)), h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(frame, (w, int(round(h / sar))), interpolation=cv2.INTER_LINEAR)
