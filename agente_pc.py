"""Punto de entrada del agente para empaquetarlo como .exe (PyInstaller).

    pyinstaller agente_pc.spec

Equivale a `python -m agent`. El .exe lee `agente.env` (servidor y token) de su misma carpeta
y, si no existe, los pide por consola la primera vez.
"""

import sys

from agent import arranque

arranque.aviso("Cargando la inteligencia artificial…", 74)  # (cargar OpenCV y el detector tarda unos segundos)

from agent.__main__ import main  # noqa: E402


def autoprueba() -> int:
    """`--autoprueba` (la usa el workflow después de armar la app): que el armado traiga todo lo que hace falta para
    abrir (la IA, la postura, OpenCV y la ventana). Imprime qué encontró y sale con 0 si anda."""
    import numpy as np

    from agent.__main__ import base_dir, bundled_model, home_dir
    from core.detectors import build_detector
    from core.pose import build_pose

    frozen = getattr(sys, "frozen", False)  # (con Python, el del repo; armado, tiene que venir adentro)
    model = bundled_model() if frozen else base_dir() / "models" / "personas.onnx"
    if model is None:
        print("autoprueba: el armado no trae el modelo de personas")
        return 1
    det = build_detector("yolo", model, shared=True)
    det.detect(np.zeros((360, 640, 3), np.uint8))
    pose = build_pose()
    window = "sí"
    try:
        import tkinter as tk

        root = tk.Tk()
        root.update()
        root.destroy()
    except Exception as exc:  # noqa: BLE001 - (un equipo sin pantalla: se informa, no falla)
        window = f"no se pudo abrir ({exc})"
    print(f"autoprueba ok: detector en {det.device}, postura {'sí' if pose else 'NO'}, ventana {window}, "
          f"datos en {home_dir()}")
    return 0 if pose else 1


if __name__ == "__main__":
    if "--autoprueba" in sys.argv:
        sys.exit(autoprueba())
    main()
