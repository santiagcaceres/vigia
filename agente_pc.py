"""Punto de entrada del agente para empaquetarlo como .exe (PyInstaller).

    pyinstaller agente_pc.spec

Equivale a `python -m agent`. El .exe lee `agente.env` (servidor y token) de su misma carpeta
y, si no existe, los pide por consola la primera vez.
"""

import os
import sys
import threading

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
    from agent.liviano import gentle_process

    gentle = gentle_process()
    det = build_detector("yolo", model, shared=True)
    det.detect(np.zeros((360, 640, 3), np.uint8))
    pose = build_pose()
    # el detector y la postura desde dos hilos a la vez (una cámara en «En vivo» y un clip de «Alertas»): con DirectML,
    # hasta la 1.65 eso cerraba el programa (ver core.detectors.GpuTurn)
    frame, errors = np.random.default_rng(1).integers(0, 255, (360, 640, 3), np.uint8), []

    def work(fn) -> None:
        try:
            for _ in range(25):
                fn()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=work, args=(fn,)) for fn in (
        lambda: det.detect(frame), lambda: pose.estimate(frame, (100, 40, 260, 340)))] if pose else []
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    window = "sí"
    try:
        import tkinter as tk

        root = tk.Tk()
        root.update()
        root.destroy()
    except Exception as exc:  # noqa: BLE001 - (un equipo sin pantalla: se informa, no falla)
        window = f"no se pudo abrir ({exc})"
    text = (f"autoprueba {'ok' if pose and not errors else 'MAL'}: detector en {det.device}, postura "
            f"{pose.device if pose else 'NO'}, los dos a la vez {errors[0] if errors else 'bien'}, prioridad baja "
            f"{'sí' if gentle else 'no'}, ventana {window}, datos en {home_dir()}")
    print(text)
    out = os.getenv("VIGIA_AUTOPRUEBA_SALIDA")  # (el .exe de Windows no tiene consola: el resultado, a un archivo)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if pose and not errors else 1


if __name__ == "__main__":
    if "--autoprueba" in sys.argv:
        sys.exit(autoprueba())
    main()
