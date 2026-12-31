"""31 dic, el dueño con un video de super aron: «no estamos contando entradas a zonas». La segunda calidad de muchos
grabadores llega aplastada (una cámara 16:9 en 352x288) y sin decirlo: el detector pierde a la gente. La forma de verdad
se aprende de la calidad principal (agent/forma.py)."""

import json
import os
import shutil
import socket
import subprocess
import time

import cv2
import numpy as np
import pytest

from agent import forma
from agent.cameras import build_camera
from core.imagen import aspect_for, square_pixels, squared_size, true_ratio

MEDIAMTX = os.getenv("MEDIAMTX")


class Cap:
    """Un video abierto: solo su tamaño."""

    def __init__(self, w, h, sar=(0, 0), ok=True):
        self.v = {cv2.CAP_PROP_FRAME_WIDTH: w, cv2.CAP_PROP_FRAME_HEIGHT: h, cv2.CAP_PROP_SAR_NUM: sar[0],
                  cv2.CAP_PROP_SAR_DEN: sar[1]}
        self.ok, self.released = ok, False

    def get(self, p):
        return self.v.get(p, 0)

    def isOpened(self):
        return self.ok

    def release(self):
        self.released = True


def dahua(**k):
    return build_camera({"brand": "dahua", "host": "10.0.0.9", "username": "u", "password": "cl@ve", "channel": 1, **k})


@pytest.fixture()
def shapes(tmp_path, monkeypatch):
    """`forma` limpio, con una calidad principal de mentira; `asked` = qué links se abrieron."""
    forma.use(tmp_path)
    asked, main = [], {"cap": Cap(1920, 1080)}

    def fake(url, threads=None):
        asked.append(url)
        return main["cap"]

    monkeypatch.setattr("agent.worker.open_video", fake)
    yield asked, main, tmp_path
    forma.use(tmp_path / "otra")


def wait(cond, s=5.0):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < s:
        time.sleep(0.01)
    assert cond()


def test_tamanos():
    assert aspect_for(352, 288, 16 / 9) == pytest.approx(1.4545, abs=1e-3)
    assert aspect_for(640, 360, 16 / 9) is None and aspect_for(960, 576, 16 / 9) is None
    assert aspect_for(640, 480, 4 / 3) is None  # (una cámara 4:3 de verdad no se toca)
    assert squared_size(352, 288, 16 / 9 / (352 / 288)) == (512, 288)  # chico: se estira, no pierde renglones
    assert squared_size(960, 1088, 2.0) == (960, 544)  # «1080p lite»: igual que siempre
    assert square_pixels(np.zeros((288, 352, 3), np.uint8), 16 / 9 / (352 / 288), shrink=True).shape == (288, 512, 3)
    assert true_ratio(960, 1080) == true_ratio(1920, 1088) == pytest.approx(16 / 9)
    assert true_ratio(704, 576) is None  # una principal en tamaño de televisión no dice nada
    assert true_ratio(2560, 1920) == pytest.approx(4 / 3)


def test_la_segunda_calidad_aplastada_se_corrige_sola_y_queda_guardada(shapes):
    asked, _main, tmp = shapes
    cam = dahua()
    s = forma.Shape(cam, cam.live_url(), Cap(352, 288))
    wait(lambda: s.sar is not None)
    assert s.sar == pytest.approx(1.4545, abs=1e-3) and s.fixed
    assert asked == [cam.live_url("main")]
    text = (tmp / "formas.json").read_text()
    assert "cl" not in text and "10.0.0.9" not in text and json.loads(text)
    # al reiniciar ya se sabe: corregida desde el primer cuadro y sin volver a preguntar
    forma.use(tmp)
    s = forma.Shape(cam, cam.live_url(), Cap(352, 288))
    assert s.sar == pytest.approx(1.4545, abs=1e-3)
    # si pasan la segunda calidad a 640x360, no hay nada que corregir
    assert forma.Shape(cam, cam.live_url(), Cap(640, 360)).sar is None
    time.sleep(0.05)
    assert len(asked) == 1


def test_lo_que_no_hay_que_preguntar(shapes):
    asked, _main, _tmp = shapes
    cam = dahua()
    assert forma.Shape(cam, cam.live_url(), Cap(640, 360)).sar is None  # ya es 16:9
    assert forma.Shape(cam, cam.live_url(), Cap(960, 1088)).sar == 2.0  # «1080p lite»
    assert forma.Shape(cam, cam.live_url("main"), Cap(704, 576)).sar is None  # ya es la principal
    assert forma.Shape(cam, "https://x/v.m3u8", Cap(352, 288)).sar is None  # no es RTSP (Hik-Connect)
    assert forma.Shape(cam, cam.live_url(), Cap(352, 288), ask=False).sar is None  # una foto suelta
    time.sleep(0.05)
    assert asked == []


def test_si_la_principal_no_abre_sigue_como_llega_y_no_insiste(shapes):
    asked, main, _tmp = shapes
    main["cap"] = Cap(0, 0, ok=False)
    cam = dahua()
    s = forma.Shape(cam, cam.live_url(), Cap(352, 288, sar=(12, 11)))
    wait(lambda: main["cap"].released)
    time.sleep(0.05)
    assert s.sar == pytest.approx(12 / 11)  # lo que declara el video, como siempre
    forma.Shape(cam, cam.live_url(), Cap(352, 288))
    time.sleep(0.05)
    assert len(asked) == 1  # (se vuelve a probar en 6 horas: cada intento es otra conexión al grabador)


def test_la_app_lo_dice():
    from agent.oficina import squashed_text
    assert "aplastada" in squashed_text({"video_w": 352, "video_h": 288, "video_sar": 1.45})
    assert squashed_text({"video_w": 960, "video_h": 1088, "video_sar": 2.0}) == ""  # «1080p lite»: es así
    assert squashed_text({"video_w": 640, "video_h": 360}) == squashed_text(None) == ""


def test_link_pegado(shapes):
    hik = build_camera({"brand": "hikvision", "host": "h", "source_url": "rtsp://u:p@h:1554/Streaming/Channels/402"})
    assert forma.main_url(hik, hik.live_url()) == "rtsp://u:p@h:1554/Streaming/Channels/401"
    dah = dahua(source_url="rtsp://u:p@h:1554/cam/realmonitor?channel=3&subtype=1")
    assert forma.main_url(dah, dah.live_url()) == "rtsp://u:p@h:1554/cam/realmonitor?channel=3&subtype=0"
    otro = dahua(source_url="rtsp://u:p@h:1554/live/ch1")
    assert forma.main_url(otro, otro.live_url()) is None


@pytest.mark.skipif(not MEDIAMTX or not shutil.which("ffmpeg"), reason="MEDIAMTX=<mediamtx> para probar por RTSP")
def test_de_punta_a_punta_por_rtsp(tmp_path):
    """Un «grabador» con la principal en 1280x720 y la segunda aplastada en 352x288: la máquina y la app terminan
    analizando 512x288, sin volver a conectarse; en la segunda conexión, desde el primer cuadro."""
    from agent.vista import ViewWorker
    from agent.outbox import Outbox
    from agent.worker import CameraWorker

    with socket.socket() as k:
        k.bind(("127.0.0.1", 0))
        port = k.getsockname()[1]
    (tmp_path / "m.yml").write_text(f"logLevel: warn\nrtspAddress: :{port}\nprotocols: [tcp]\nrtmp: no\nhls: no\n"
                                    "webrtc: no\nsrt: no\napi: no\nmetrics: no\nplayback: no\npaths:\n  all_others:\n")
    procs = [subprocess.Popen([MEDIAMTX, str(tmp_path / "m.yml")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
    base = f"rtsp://127.0.0.1:{port}/Streaming/Channels"
    try:
        time.sleep(1.0)
        for name, size in (("101", "1280x720"), ("102", "352x288")):
            procs.append(subprocess.Popen(
                ["ffmpeg", "-v", "error", "-re", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=10,format=yuv420p",
                 "-c:v", "libx264", "-preset", "ultrafast", "-g", "10", "-rtsp_transport", "tcp", "-f", "rtsp",
                 f"{base}/{name}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        time.sleep(2.5)
        conn = {"brand": "hikvision", "host": "127.0.0.1", "rtsp_port": port, "username": "", "channel": 1,
                "detect_stream": "sub"}
        forma.use(tmp_path / "app")
        v = ViewWorker({"id": 1, "name": "c", "connection": conn})
        v.start()
        try:
            wait(lambda: v.raw is not None and v.raw.shape == (288, 512, 3), 20)
        finally:
            v.stop()

        class Det:
            sizes: list = []

            def detect(self, frame, **_k):
                self.sizes.append(frame.shape[:2])
                return []

        det = Det()
        forma.use(tmp_path / "maquina")
        cfg = {"id": 1, "name": "c", "connection": conn, "process_fps": 5, "metrics_only": True,
               "analysis": {"zones": [], "rules": {"enabled_rules": []}}}
        w = CameraWorker(cfg, det, None, Outbox(tmp_path / "cola", None), None, None, {})
        w.start()
        try:
            wait(lambda: (288, 512) in det.sizes, 25)
            assert w.status()["video_sar"] == 1.45 and w.status()["video_w"] == 352
        finally:
            w.stop()
        assert (tmp_path / "maquina" / "formas.json").exists()
    finally:
        for p in procs:
            p.kill()
