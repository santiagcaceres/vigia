"""Que la app de escritorio no le saque la PC a los demás programas (30 dic, el dueño: «la app crashea las pc… hacer
algo para que sea más liviana mientras se ejecuta»).

- El programa corre con prioridad baja y la ventana con la de siempre: con la IA a pleno en el procesador, Windows atiende
  primero a los demás programas, al mouse y a la ventana de la app.
- OpenCV con pocos hilos: achicar una imagen no necesita todos los núcleos de la PC (y los deja dando vueltas un rato).

Lo demás está donde se usa: la placa de video, de a un modelo por vez y con un respiro (`core.detectors.GpuTurn`); la mitad
de los núcleos como mucho para la IA en el procesador (`core.detectors.cpu_threads`); y lo que no se ve no se analiza ni se
dibuja (`Agent._demand_tick`, `AlertPlayer.set_hidden`)."""

from __future__ import annotations

import logging
import os

log = logging.getLogger("vigia.liviano")

CV_THREADS = 2
BELOW_NORMAL_PRIORITY_CLASS = 0x4000
THREAD_PRIORITY_HIGHEST = 2  # (dentro de la prioridad baja del programa, equivale a la normal de cualquier otro)


def gentle_process() -> bool:
    """Se llama una vez al abrir la app, desde el hilo de la ventana. True si se pudo bajar la prioridad (solo Windows:
    en Mac el sistema ya la reparte solo). Nunca falla: si no se puede, la app sigue como siempre."""
    try:
        import cv2

        cv2.setNumThreads(CV_THREADS)
    except Exception as exc:  # noqa: BLE001
        log.debug("OpenCV sigue con todos los hilos: %s", exc)
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = k32.GetCurrentThread.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
        k32.SetPriorityClass.restype = k32.SetThreadPriority.restype = wintypes.BOOL
        ok = bool(k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS))
        ok = bool(k32.SetThreadPriority(k32.GetCurrentThread(), THREAD_PRIORITY_HIGHEST)) and ok
        return ok
    except Exception as exc:  # noqa: BLE001
        log.debug("No se pudo bajar la prioridad del programa: %s", exc)
        return False
