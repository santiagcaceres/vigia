"""«Nombres e imágenes» de la app: una imagen de cada cámara para reconocerla y ponerle nombre.

`grab_frame` abre el video de una cámara unos segundos (igual que «En vivo»: RTSP o Hik-Connect), se queda con un
cuadro y lo cierra. Se usa de a una cámara por vez: Hik-Connect da pocas transmisiones a la vez por grabador.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from core.imagen import square_pixels

from . import forma
from .cameras import build_camera

GRAB_FRAMES = 12  # los primeros cuadros de un video a veces vienen grises (falta el cuadro completo)


def _open(cam) -> cv2.VideoCapture:
    """El video abierto. Con Hik-Connect prueba los otros formatos si el primero no abre (5 nov: el HLS de Hikvision
    estaba caído y el FLV andaba); con las demás, un intento."""
    from .hikconnect import PROTOCOLS

    tries = len(PROTOCOLS) + 1 if cam.brand == "hikconnect" else 1  # (el formato que anduvo se reintenta una vez)
    why = "no se pudo abrir el video"
    for _ in range(tries):
        url = cam.live_url()
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            cam.opened()
            return cap
        cap.release()
        why = cam.open_failure(url) or why
    raise RuntimeError(why)


def grab_frame(conn: dict, timeout: float = 25.0) -> np.ndarray:
    """Un cuadro del video en vivo de la cámara. RuntimeError con el motivo si no se pudo."""
    cam = build_camera(conn)
    cap = _open(cam)
    try:
        frame, n, t0 = None, 0, time.monotonic()
        while n < GRAB_FRAMES and time.monotonic() - t0 < timeout:
            ok, f = cap.read()
            if ok and f is not None:
                frame, n = f, n + 1
            elif frame is not None:
                break  # el video se cortó: sirve el último cuadro bueno
        if frame is None:
            raise RuntimeError("el video abrió pero no llegó ninguna imagen")
        # la foto con la forma de verdad, si ya se conoce (agent/forma.py); a Hik-Connect no se le pide otro link
        sar = forma.Shape(cam, "" if cam.brand == "hikconnect" else cam.live_url(), cap, ask=False).sar
        return square_pixels(frame, sar, shrink=True) if sar else frame
    finally:
        cap.release()


def snap(agent, cam_id: int):
    """Una foto de ahora de la cámara, lista para mostrar o guardar: (imagen, si es de identidad reservada). El cuadro
    de «En vivo» si se la está mirando (sin pedirle otra transmisión al grabador); si no, se abre su video unos
    segundos. En una cámara de identidad reservada (plan «Prevenir acoso») vuelve con las caras ya tapadas
    (`agent.hide_faces`) y hay que guardarla con `faces=True`: la foto sin tapar no sale de esta función."""
    frame = agent.live_frame(cam_id)
    private = bool(getattr(agent, "is_private", lambda _cid: False)(cam_id))
    if frame is None:
        views = agent.client.view([cam_id])
        if not views:
            raise RuntimeError("la cámara no está disponible (¿está deshabilitada?)")
        private = private or bool(views[0].get("private"))
        frame = grab_frame(views[0]["connection"])
    return (agent.hide_faces(frame) if private else frame), private
