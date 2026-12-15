"""El clip que se baja del grabador tiene que mostrar lo que analizó la máquina (14 dic, el dueño: «seguimos teniendo
muchas falsas alertas, marcando personas donde no hay nadie»). En Farmacia Pitagoras las 7 cámaras de un grabador
llevaban todas el clip bajado del grabador, que entregaba otro momento (su reloj corrido): con clips de 16 s la persona
ya no salía y en la app se veía el recuadro de la alerta sobre un lugar vacío. 55 % de esos clips terminaron marcados
«falsa alarma», contra 17 % de los que arma la máquina con lo que analizó."""

from __future__ import annotations

import itertools
import json
import socket
import threading
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

import agent.cameras as cameras_mod
import agent.worker as worker_mod
from agent import grabador
from agent.worker import CameraWorker
from core import cotejo
from core.detectors import Detection
from tests.test_clips_juntos import Rules

UY = ZoneInfo("America/Montevideo")
W, H = 320, 180
_RNG = np.random.default_rng(4)
BG = _RNG.integers(60, 200, (H // 6, W // 6, 3), dtype=np.uint8)
BG = cv2.resize(BG, (W, H), interpolation=cv2.INTER_CUBIC)


def _figure(h: int, w: int) -> np.ndarray:
    """Una «persona»: tres bandas de color (cabeza, torso, piernas)."""
    img = np.zeros((h, w, 3), np.uint8)
    cuts = [0, h // 5, h * 3 // 5, h]
    for a, b in itertools.pairwise(cuts):
        img[a:b] = _RNG.integers(0, 255, 3)
    return img


def _walk(lo: float, hi: float, speed: float, n: int = 40000) -> np.ndarray:
    """Un ir y venir que no se repite (la velocidad cambia de a poco), cada 0,1 s."""
    v = np.zeros(n)
    for k in range(1, n):
        v[k] = 0.96 * v[k - 1] + _RNG.normal(0, speed)
    x = np.cumsum(v) + _RNG.uniform(0, hi - lo)
    return lo + np.abs((x % (2 * (hi - lo))) - (hi - lo))


FIG_A, FIG_B, ARM = _figure(70, 28), _figure(50, 20), _figure(8, 22)
XA, XB = _walk(20, W - 20, 1.1), _walk(20, W - 20, 0.9)


def _at(path: np.ndarray, t: float) -> float:
    k = int(t * 10)
    a = t * 10 - k
    return float(path[k] * (1 - a) + path[k + 1] * a)


def box_a(t: float) -> tuple[int, int, int, int]:
    """Dónde está la persona de la alerta (la figura A) en el segundo `t`."""
    fh, fw = FIG_A.shape[:2]
    x1 = max(0, min(W - fw, int(_at(XA, t)) - fw // 2))
    return x1, 170 - fh, x1 + fw, 170


def scene(t: float, people: bool = True, a: bool = True, cashier: bool = False) -> np.ndarray:
    """Un «local» con dos «personas» que caminan sin repetirse nunca igual (o vacío). `a=False`: sin la persona de la
    alerta. `cashier`: además, alguien que mueve el brazo siempre igual en el mismo lugar (arriba a la derecha)."""
    img = BG.copy()
    if cashier:
        img[20:60, 262:280] = FIG_B[:40, :18]
        ax = 236 + int(22 * abs(((t * 0.9) % 2.0) - 1.0))
        img[34:42, ax:ax + 22] = ARM
    if not people:
        return img
    fh, fw = FIG_B.shape[:2]
    xb = max(0, min(W - fw, int(_at(XB, t)) - fw // 2))
    img[120 - fh:120, xb:xb + fw] = FIG_B
    if a:
        x1, y1, x2, y2 = box_a(t)
        img[y1:y2, x1:x2] = FIG_A
    return img


def buffer_frames(t0: float, seconds: float = 16.0, fps: float = 5.0, start_ts: float = 100.0, **kw):
    """Lo que guarda la máquina de lo que analizó: `(ts, JPEG)`."""
    out = []
    for i in range(int(seconds * fps) + 1):
        ok, jpg = cv2.imencode(".jpg", scene(t0 + i / fps, **kw), [cv2.IMWRITE_JPEG_QUALITY, 70])
        assert ok
        out.append((start_ts + i / fps, jpg.tobytes()))
    return out


def recorder_clip(path, t0: float, seconds: float = 16.0, fps: int = 12, **kw):
    """Lo que entrega el grabador: otra transmisión (más grande, más clara) de la misma cámara, desde `t0`."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * 2, H * 2))
    assert vw.isOpened()
    for i in range(int(seconds * fps)):
        img = cv2.resize(scene(t0 + i / fps, **kw), (W * 2, H * 2), interpolation=cv2.INTER_LINEAR)
        vw.write(np.clip(img.astype(np.float32) * 1.06 - 5, 0, 255).astype(np.uint8))
    vw.release()
    return path


def spot(t0: float, at: float = 10.0):
    """El momento y el recuadro (de 0 a 1) de una alerta de la figura A a los `at` segundos del clip."""
    x1, y1, x2, y2 = box_a(t0 + at)
    return at, (x1 / W, y1 / H, x2 / W, y2 / H)


@pytest.fixture(autouse=True)
def _limpio(monkeypatch):
    monkeypatch.delenv("VIGIA_COTEJO", raising=False)
    grabador.reset()
    yield
    grabador.reset()


# ---- la comparación (core/cotejo.py) ----

def test_el_clip_del_mismo_momento_coincide_y_dice_cuanto_esta_corrido(tmp_path):
    frames = buffer_frames(40.0)
    for d in (0.0, 2.4, -3.0, 6.0):  # el reloj del grabador adelantado `d`: entrega lo de `d` segundos antes
        r = cotejo.compare(frames, 100.0, recorder_clip(tmp_path / "c.mp4", 40.0 - d), spots=[spot(40.0)])
        assert r.ok is True, (d, r)
        assert abs(r.lag - d) <= 0.3, (d, r)  # lo que vio la máquina aparece `d` segundos más tarde en el clip
        assert r.score > 0.6 and r.other < 0.4, (d, r)


def test_un_clip_de_otro_momento_no_coincide(tmp_path):
    for t0 in (40.0, 500.0, 2000.0):
        frames = buffer_frames(t0)
        for d in (25.0, 300.0, -900.0, 1800.0):
            otro = t0 - d if t0 - d >= 0 else t0 - d + 3000.0
            r = cotejo.compare(frames, 100.0, recorder_clip(tmp_path / "c.mp4", otro), spots=[spot(t0)])
            assert r.ok is False, (t0, d, r)
            assert r.score < 0.35, (t0, d, r)  # (lejos del 0,45 que se pide)


def test_la_maquina_vio_gente_y_el_grabador_entrega_el_lugar_vacio(tmp_path):
    r = cotejo.compare(buffer_frames(40.0), 100.0, recorder_clip(tmp_path / "c.mp4", 40.0, people=False))
    assert r.ok is False and r.why


def test_en_el_lugar_de_la_alerta_tambien_tiene_que_coincidir(tmp_path):
    # alguien que mueve el brazo siempre igual en su lugar (la cajera) hace que el clip se parezca en general, pero la
    # persona de la alerta no está en el clip del grabador: donde mira el operador no hay nadie
    frames = buffer_frames(40.0, cashier=True)
    con = recorder_clip(tmp_path / "con.mp4", 40.0 - 1.0, cashier=True)
    sin = recorder_clip(tmp_path / "sin.mp4", 40.0 - 1.0, cashier=True, a=False)
    assert cotejo.compare(frames, 100.0, con, spots=[spot(40.0)]).ok is True
    r = cotejo.compare(frames, 100.0, sin, spots=[spot(40.0)])
    assert r.ok is False and "lugar de la alerta" in r.why, r
    # un recuadro que no sirve (o ninguno) no frena nada
    for raro in ([], [(10.0, (0.5, 0.5, 0.5, 0.5))], [(10.0, None)], [(10.0, (0.2, 0.2, 0.21, 0.21))]):
        assert cotejo.compare(frames, 100.0, con, spots=raro).ok is True


def test_algo_que_se_repite_no_alcanza_para_decir_ni_que_si_ni_que_no():
    # lo único que se mueve es algo periódico (una pantalla que cambia cada medio segundo): el clip se parece igual
    # con cualquier corrimiento. No se da por bueno, y tampoco cuenta en contra del grabador
    rng = np.random.default_rng(3)
    tv = [rng.integers(0, 255, (60, 90, 3), dtype=np.uint8) for _ in range(4)]

    def pantalla(t):
        img = BG.copy()
        img[20:80, 200:290] = tv[int(t * 2) % 4]
        return img
    times = np.arange(0, 16.01, 0.2)
    ref = np.stack([cotejo.thumb(pantalla(40.0 + t)) for t in times])
    clip = np.stack([cotejo.thumb(pantalla(40.0 + k * cotejo.CLIP_DT)) for k in range(160)])
    r = cotejo.compare_series(times, ref, clip)
    assert r.ok is None and r.score > 0.9 and "otros momentos" in r.why, r
    otro = np.stack([cotejo.thumb(pantalla(700.3 + k * cotejo.CLIP_DT)) for k in range(160)])
    assert cotejo.compare_series(times, ref, otro).ok is None


def test_si_nada_se_movio_o_no_se_puede_leer_no_se_sabe(tmp_path):
    quieto = buffer_frames(40.0, people=False)
    assert cotejo.compare(quieto, 100.0, recorder_clip(tmp_path / "c.mp4", 40.0, people=False)).ok is None
    (tmp_path / "roto.mp4").write_bytes(b"esto no es un video")
    assert cotejo.compare(buffer_frames(40.0), 100.0, tmp_path / "roto.mp4").ok is None  # (y no tira una excepción)
    assert cotejo.compare([], 100.0, tmp_path / "no-esta.mp4").ok is None
    assert cotejo.compare(buffer_frames(40.0, seconds=2.0), 100.0, recorder_clip(tmp_path / "d.mp4", 40.0)).ok is None
    assert cotejo.compare([(100.0, b"no es una imagen")] * 40, 100.0, tmp_path / "d.mp4").ok is None


def test_un_cambio_de_luz_parejo_no_cuenta_como_movimiento(tmp_path):
    frames = []
    for i, (ts, _jpg) in enumerate(buffer_frames(40.0, people=False)):
        img = np.clip(scene(0.0, people=False).astype(np.float32) + 25 * np.sin(i / 4), 0, 255).astype(np.uint8)
        frames.append((ts, cv2.imencode(".jpg", img)[1].tobytes()))
    assert cotejo.compare(frames, 100.0, recorder_clip(tmp_path / "c.mp4", 40.0, people=False)).ok is None


def test_los_ratos_quietos_del_buffer_a_un_cuadro_por_segundo_no_molestan(tmp_path):
    # 6 s con un cuadro por segundo (así guarda el buffer los ratos quietos) y después a 5 por segundo
    frames = [f for f in buffer_frames(40.0) if f[0] >= 106.0 or abs(f[0] - round(f[0])) < 0.05]
    r = cotejo.compare(frames, 100.0, recorder_clip(tmp_path / "c.mp4", 40.0 - 1.4))
    assert r.ok is True and abs(r.lag - 1.4) <= 0.3, r


def test_con_cuadros_perdidos_y_tiempos_corridos_tambien(tmp_path):
    # como llega de verdad: se pierden cuadros y lo que muestra cada uno no es justo lo de su marca de tiempo
    rng = np.random.default_rng(8)
    frames = []
    for i in range(81):
        if rng.random() < 0.25:
            continue
        seen = 40.0 + i / 5 + rng.normal(0, 0.12)
        frames.append((100.0 + i / 5, cv2.imencode(".jpg", scene(seen), [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes()))
    r = cotejo.compare(frames, 100.0, recorder_clip(tmp_path / "c.mp4", 40.0 - 2.0), spots=[spot(40.0)])
    assert r.ok is True and abs(r.lag - 2.0) <= 0.4, r
    assert cotejo.compare(frames, 100.0, recorder_clip(tmp_path / "o.mp4", 700.0)).ok is False


# ---- lo que se aprende de cada grabador (agent/grabador.py) ----

class _Res:
    def __init__(self, ok, lag=0.0):
        self.ok, self.lag, self.score, self.why = ok, lag, 0.9 if ok else 0.0, ""


def test_tres_clips_seguidos_que_no_coinciden_y_se_deja_de_bajarle_un_rato():
    rec = grabador.Recorder(name="dvr")
    assert rec.allowed(now=0.0)
    assert rec.judge(0.0, _Res(False), now=0.0) is False and rec.note == "no_coincide"
    assert rec.judge(0.0, _Res(False), now=1.0) is False and rec.allowed(now=1.0)
    assert rec.judge(0.0, _Res(False), now=2.0) is False
    assert rec.note == "pausa" and not rec.allowed(now=3.0)
    assert not rec.allowed(now=2.0 + grabador.PAUSE_S - 1)
    assert rec.allowed(now=2.0 + grabador.PAUSE_S + 1)  # se vuelve a probar
    for i in range(3):  # sigue mal: la pausa siguiente es el doble
        rec.judge(0.0, _Res(False), now=5000.0 + i)
    assert not rec.allowed(now=5002.0 + grabador.PAUSE_S * 2 - 5)
    assert rec.allowed(now=5002.0 + grabador.PAUSE_S * 2 + 5)
    # un solo clip que coincide no borra la historia: recién con dos seguidos se vuelve a empezar de cero
    assert rec.judge(0.0, _Res(True), now=99999.0) is True and rec.note == "ok" and rec.pauses == 2
    assert rec.judge(0.0, _Res(True), now=99999.5) is True and rec.pauses == 0
    assert (rec.n_ok, rec.n_bad, rec.n_unknown, rec.last_score) == (2, 6, 0, 0.9)


def test_lo_que_sobra_en_cada_clip_se_va_aprendiendo():
    rec = grabador.Recorder(name="dvr")
    assert rec.judge(0.0, _Res(True, 4.0)) is True
    assert rec.shift == pytest.approx(2.0)  # la mitad: suaviza
    assert rec.judge(rec.shift, _Res(True, 2.0)) is True
    assert rec.shift == pytest.approx(3.0)
    assert rec.judge(rec.shift, _Res(True, 0.2)) is True and rec.shift == pytest.approx(3.0)  # (lo chico no cuenta)
    assert rec.note == "ok"


def test_un_clip_que_no_se_puede_comparar_se_usa_solo_si_el_grabador_viene_coincidiendo():
    rec = grabador.Recorder(name="dvr")
    assert rec.judge(0.0, _Res(None)) is False  # todavía no se sabe nada de este grabador: el clip de la máquina
    rec.judge(0.0, _Res(True))
    assert rec.judge(0.0, _Res(None)) is False
    rec.judge(0.0, _Res(True))
    assert rec.judge(0.0, _Res(None)) is True  # dos seguidos coincidieron: se le cree
    rec.judge(0.0, _Res(False))
    assert rec.judge(0.0, _Res(None)) is False


def test_las_pistas_del_reloj_se_prueban_una_vez_por_consulta():
    rec = grabador.Recorder(name="dvr")
    asked = []

    def ask():
        asked.append(1)
        return [3600.0, -7200.0]
    assert rec.next_shift([0.0], ask, now=100.0) == 3600.0
    assert rec.next_shift([0.0, 3600.0], ask, now=101.0) == -7200.0
    assert rec.next_shift([0.0, 3600.0, -7200.0], ask, now=102.0) is None
    assert rec.next_shift([0.0], ask, now=200.0) is None  # otro clip, enseguida: no se repiten
    assert len(asked) == 1
    assert rec.next_shift([0.0], ask, now=100.0 + grabador.HINT_EVERY_S + 1) == 3600.0  # más tarde se vuelve a preguntar
    assert len(asked) == 2
    # lo aprendido quedó viejo (el grabador no entregó nada con ese corrimiento): primero, sin corrimiento
    assert rec.next_shift([3600.0], ask, now=300.0, asked=False) == 0.0
    assert rec.next_shift([3600.0, 0.0], ask, now=300.0, asked=False) is None


def test_si_no_entrega_nada_solo_se_prueba_que_este_atrasado():
    rec = grabador.Recorder(name="g")
    asks = []

    def ask():
        asks.append(1)
        return [-2320.0, -13120.0]
    # no entregó nada con el pedido sin correr: la pista más probable, si dice que está atrasado, y una sola vez
    assert rec.next_shift([0.0], ask, now=1000.0, asked=False, behind=True) == -2320.0
    assert rec.next_shift([0.0], ask, now=1010.0, asked=False, behind=True) is None and len(asks) == 1
    # ...pero si después un clip sí llega y no coincide, las pistas se prueban como siempre
    assert rec.next_shift([0.0], ask, now=1020.0) == -2320.0
    assert rec.next_shift([0.0, -2320.0], ask, now=1020.0) == -13120.0
    # un reloj en hora o adelantado no explica que no entregue
    for hints in ([0.0, -10800.0], [312.0], [3.0], []):
        rec = grabador.Recorder(name="g")
        assert rec.next_shift([0.0], lambda h=hints: h, now=1000.0, asked=False, behind=True) is None
    # sin `behind`, que no entregue no dispara la consulta (como antes)
    rec = grabador.Recorder(name="g")
    assert rec.next_shift([0.0], ask, now=1000.0, asked=False) is None and len(asks) == 1


def test_una_pista_que_resulta_queda_aprendida():
    rec = grabador.Recorder(name="dvr")
    assert rec.judge(0.0, _Res(False)) is False
    assert rec.judge(3600.0, _Res(True, -1.2)) is True
    assert rec.shift == pytest.approx(3598.8) and rec.note == "corregido" and rec.bad == 0
    # una pista que no resultó no cuenta en contra del grabador
    rec2 = grabador.Recorder(name="otro")
    rec2.judge(0.0, _Res(False))
    assert rec2.judge(3600.0, _Res(False)) is False and rec2.bad == 1


def sin_zona(*a) -> datetime:
    """Una fecha como la dice el grabador: sin zona."""
    return datetime(*a)  # noqa: DTZ001


def test_la_fecha_de_la_respuesta_del_grabador():
    assert grabador.parse_rtsp_date("Mon, Dec 14 2026 13:27:28 GMT") == sin_zona(2026, 12, 14, 13, 27, 28)  # Hikvision
    assert grabador.parse_rtsp_date("Mon, 14 Dec 2026 13:27:28 GMT") == sin_zona(2026, 12, 14, 13, 27, 28)
    assert grabador.parse_rtsp_date("2026 Dec 4 03:07:08") == sin_zona(2026, 12, 4, 3, 7, 8)
    for raro in ("", "ayer", "Mon, 14 Dec 13:27:28", "Mon, 34 Dec 2026 13:27:28 GMT", "14/12/2026 13:27:28"):
        assert grabador.parse_rtsp_date(raro) is None


def test_cuanto_esta_corrido_segun_la_hora_que_dice():
    now = datetime(2026, 12, 14, 16, 0, 0, tzinfo=timezone.utc)  # las 13:00 de Uruguay
    uy = -3 * 3600.0
    # el grabador dice 14:00:10 (su hora local): una hora y 10 s adelantado (un horario de verano mal puesto)
    assert grabador.clock_hints(sin_zona(2026, 12, 14, 14, 0, 10), now, uy)[0] == pytest.approx(3610)
    # dice la hora justa, en hora local o en hora universal: la primera pista es «está bien»
    assert grabador.clock_hints(sin_zona(2026, 12, 14, 13, 0, 0), now, uy)[0] == 0
    assert grabador.clock_hints(sin_zona(2026, 12, 14, 16, 0, 0), now, uy)[0] == 0
    assert grabador.clock_hints(None, now, uy) == []
    assert grabador.clock_hints(sin_zona(2015, 1, 1), now, uy) == []  # (un reloj en cero: no se prueba)


def _rtsp_server(reply: bytes):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    got = []

    def serve():
        conn, _ = srv.accept()
        with conn:
            got.append(conn.recv(2048))
            conn.sendall(reply)
        srv.close()
    threading.Thread(target=serve, daemon=True).start()
    return srv.getsockname()[1], got


def test_se_le_pregunta_la_hora_al_grabador_sin_usuario_ni_clave():
    port, got = _rtsp_server(b"RTSP/1.0 200 OK\r\nCSeq: 1\r\nPublic: OPTIONS, DESCRIBE, PLAY\r\n"
                             b"Date:  Mon, Dec 14 2026 14:00:10 GMT\r\n\r\n")
    assert grabador.recorder_clock("127.0.0.1", port) == sin_zona(2026, 12, 14, 14, 0, 10)
    assert got[0].startswith(b"OPTIONS rtsp://127.0.0.1")
    assert b"Authorization" not in got[0]  # (no es un intento de entrar: no puede bloquear a la máquina)
    port, _ = _rtsp_server(b"RTSP/1.0 200 OK\r\nCSeq: 1\r\n\r\n")  # sin la fecha
    assert grabador.recorder_clock("127.0.0.1", port) is None
    port, _ = _rtsp_server(b"HTTP/1.1 400 Bad Request\r\nDate: Mon, 14 Dec 2026 14:00:10 GMT\r\n\r\n")  # no es RTSP
    assert grabador.recorder_clock("127.0.0.1", port) is None
    assert grabador.recorder_clock("127.0.0.1", 1, timeout=0.5) is None  # nadie contesta


def _web_server(replies: dict):
    """Una «página del grabador»: responde lo que diga `replies[path]` (texto o un código de error)."""
    import http.server

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = replies.get(self.path.split("?")[0])
            if isinstance(body, int) or body is None:
                self.send_response(body or 404)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _cam(port: int, brand: str = "hikvision", rtsp: int = 1):
    from agent.cameras import BaseCamera
    return BaseCamera(host="127.0.0.1", username="vigia", password="x", http_port=port, rtsp_port=rtsp, brand=brand,
                      timezone="America/Montevideo")


def test_la_hora_del_grabador_por_su_pagina():
    hik = ("<Time><timeMode>manual</timeMode><localTime>2026-12-14T14:20:35-03:00</localTime>"
           "<timeZone>CST+3:00:00</timeZone></Time>")
    assert grabador.parse_page_time(hik) == (sin_zona(2026, 12, 14, 14, 20, 35), -10800.0)
    assert grabador.parse_page_time("<localTime>2026-12-14T14:20:35Z</localTime>")[1] == 0.0
    assert grabador.parse_page_time("<localTime>2026-12-14T14:20:35+0800</localTime>")[1] == 28800.0
    assert grabador.parse_page_time("result=2026-12-14 14:20:35\r\n") == (sin_zona(2026, 12, 14, 14, 20, 35), None)
    for raro in ("", "<localTime>ayer</localTime>", "result=2026-13-40 99:99:99", "Error"):
        assert grabador.parse_page_time(raro) is None
    srv = _web_server({"/ISAPI/System/time": hik, "/cgi-bin/global.cgi": "result=2026-12-14 14:20:40"})
    try:
        port = srv.server_address[1]
        assert grabador.device_clock(_cam(port))[0] == sin_zona(2026, 12, 14, 14, 20, 35)
        assert grabador.device_clock(_cam(port, "dahua"))[0] == sin_zona(2026, 12, 14, 14, 20, 40)
        assert grabador.device_clock(_cam(port, "ip"))[0] == sin_zona(2026, 12, 14, 14, 20, 35)  # (prueba las dos)
    finally:
        srv.shutdown()
    srv = _web_server({"/ISAPI/System/time": 403})  # el usuario no tiene permiso para verla
    try:
        assert grabador.device_clock(_cam(srv.server_address[1])) is None
    finally:
        srv.shutdown()
    assert grabador.device_clock(_cam(1), timeout=0.5) is None  # el puerto web no está abierto
    sin_usuario = _cam(80)
    sin_usuario.username = ""
    assert grabador.device_clock(sin_usuario) is None


def test_las_pistas_de_la_pagina_van_primero(monkeypatch):
    now = datetime(2026, 12, 14, 16, 0, 0, tzinfo=timezone.utc)  # las 13:00 de Uruguay
    uy = -3 * 3600.0
    # el grabador marca 14:02:10 con su zona bien puesta: 1 h 2 min 10 s adelantado
    assert grabador.page_hints(sin_zona(2026, 12, 14, 14, 2, 10), uy, now, uy) == [3730.0]
    # marca la hora justa, pero con otra zona puesta (-8 h en vez de -3): por si pide en hora universal, las dos
    assert grabador.page_hints(sin_zona(2026, 12, 14, 13, 0, 0), -8 * 3600.0, now, uy) == [0.0, 18000.0]
    assert grabador.page_hints(sin_zona(2020, 1, 1), None, now, uy) == []  # (años corrido: no se prueba)
    cam = _cam(80)
    monkeypatch.setattr(grabador, "device_clock", lambda c: (sin_zona(2026, 12, 14, 14, 2, 10), uy))
    monkeypatch.setattr(grabador, "recorder_clock", lambda h, p: sin_zona(2026, 12, 14, 14, 2, 12))
    # si la página contesta, alcanza con lo que dice (el RTSP no aclara si es hora local o universal: sumaría una
    # pista de 3 horas de diferencia que es otra bajada para nada)
    assert grabador.hints_of(cam, now) == [3730.0]
    monkeypatch.setattr(grabador, "device_clock", lambda c: None)
    assert grabador.hints_of(cam, now) == [3732.0, -7068.0]
    monkeypatch.setattr(grabador, "recorder_clock", lambda h, p: None)
    assert grabador.hints_of(cam, now) == []


# ---- la máquina, de punta a punta (agent/worker.py) ----

WALL0 = datetime(2026, 12, 14, 10, 0, 0, tzinfo=UY)


class Sigue:
    """El detector: ve a la persona de la alerta (la figura A) donde está en el segundo `t`."""
    t = 0.0

    def detect(self, frame):
        return [Detection(tuple(float(v) for v in box_a(self.t)), 0.9)]


class Maquina:
    """Una cámara analizando `scene` y un grabador que graba lo mismo con su reloj corrido `clock` segundos."""

    def __init__(self, tmp_path, monkeypatch, clock: float = 0.0, hints=None, empty: bool = False,
                 mudo: bool = False, motivo: str = "nada"):
        self.clock, self.hints, self.empty, self.mudo = clock, hints, empty, mudo  # `mudo`: no entrega nada, nunca
        self.motivo = motivo  # (lo que diría `download_nvr_clip` cuando no entrega)
        self.bajadas: list[float] = []  # con cuánto corrimiento se pidió cada vez
        self.preguntas = 0
        self.tmp = tmp_path
        cfg = {"id": 3, "name": "Salón", "connection": {"host": "dvr.ejemplo", "rtsp_port": 10554,
                                                        "brand": "hikvision"}, "analysis": {}}
        self.out = worker_mod.Outbox(tmp_path, None)
        self.det = Sigue()
        self.w = CameraWorker(cfg, self.det, None, self.out, None, None,
                              {"clip_pre_seconds": 10, "clip_post_seconds": 6, "clip_max_seconds": 16})
        monkeypatch.setattr(worker_mod, "download_nvr_clip", self._download)
        monkeypatch.setattr(worker_mod, "NVR_WRITE_DELAY_SECONDS", -1e9)  # (sin esperar al grabador)
        monkeypatch.setattr(worker_mod, "write_mp4", self._write)
        monkeypatch.setattr(grabador, "hints_of", self._ask)
        self.ts = 0.0
        self._pedido = None

    def _download(self, cam, start, end, path):
        # el grabador entrega lo que grabó cuando SU reloj marcaba [start, end]: lo de `clock` segundos antes
        asked = (start - WALL0).total_seconds()
        self.bajadas.append(round(asked - self._pedido, 1))
        t0, seconds = asked - self.clock, (end - start).total_seconds()
        cameras_mod._download.why = ""
        if self.mudo or t0 < 0 or t0 + seconds > self.ts + 0.5:  # (no lo tiene: de antes de prender, o el futuro)
            cameras_mod._download.why = self.motivo
            return False
        recorder_clip(path, t0, seconds, people=not self.empty)
        return True

    def _write(self, frames, path):
        path.write_bytes(b"clip de la maquina")
        return True

    def _ask(self, cam):
        self.preguntas += 1
        return list(self.hints or [])

    def alerta(self, at: float) -> dict:
        """Analiza hasta pasada una alerta en el segundo `at` y arma su clip: lo que queda para subir."""
        a = self.w.analyzer
        a.engine = Rules({at: -1})
        findings, clips = [], []
        while self.ts < at + 8:
            self.det.t = self.ts
            findings += a.process(scene(self.ts), self.ts, WALL0 + timedelta(seconds=self.ts))
            clips += a.take_ready_clips()
            self.ts += 0.2
        (f,), (c,) = findings, clips
        self.out.add_event(self.w.id, f.meta(), b"jpg")
        self._pedido = c.start_ts  # (el tramo que se pide sin corrimiento arranca acá)
        self.w._make_clip(c, f)
        return json.loads((self.tmp / f.uuid / "clip.json").read_text())


def test_con_el_reloj_del_grabador_bien_se_usa_su_clip(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, clock=1.2)  # (1,2 s: lo que tarda el video en llegar a la máquina)
    info = m.alerta(30.0)
    assert info["source"] == "nvr" and m.bajadas == [0.0]
    assert abs(info["offset_s"] - 11.2) <= 0.5  # la alerta, donde de verdad está en ese clip
    assert m.w.status()["nvr"] == "ok" and m.preguntas == 0


def test_con_el_reloj_corrido_una_hora_se_corrige_solo(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, clock=3600.0, hints=[3600.0, -7200.0])
    m.ts = 3700.0  # (el grabador ya tiene una hora grabada)
    info = m.alerta(3730.0)
    # la primera bajada era de otro momento; con lo que dice el reloj del grabador, coincide
    assert m.bajadas == [0.0, 3600.0] and m.preguntas == 1
    assert info["source"] == "nvr" and abs(info["offset_s"] - 10.0) <= 0.5
    st = m.w.status()
    assert st["nvr"] == "corregido" and abs(st["nvr_shift_s"] - 3600) <= 1
    # la alerta siguiente ya se pide corrida: una sola bajada
    info = m.alerta(3760.0)
    assert len(m.bajadas) == 3 and abs(m.bajadas[2] - 3600) <= 0.5
    assert info["source"] == "nvr" and m.preguntas == 1


def test_si_el_grabador_entrega_otro_momento_la_alerta_lleva_el_clip_de_la_maquina(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, clock=95.0)  # corrido un minuto y medio, y no dice la hora
    m.ts = 200.0
    infos = [m.alerta(t) for t in (230.0, 260.0, 290.0)]
    assert [i["source"] for i in infos] == ["buffer"] * 3
    assert all(abs(i["offset_s"] - 10.0) <= 0.5 for i in infos)
    assert m.preguntas == 1  # (se le preguntó la hora una vez; no dijo nada útil)
    assert m.w.status()["nvr"] == "pausa"
    antes = len(m.bajadas)
    assert m.alerta(320.0)["source"] == "buffer"
    assert len(m.bajadas) == antes  # ya no se le baja nada (no gasta máquina) hasta que pase la pausa


def test_si_el_grabador_entrega_el_lugar_vacio_tambien(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, empty=True)
    info = m.alerta(30.0)
    assert info["source"] == "buffer" and m.w.status()["nvr"] == "no_coincide"


def test_lo_aprendido_que_quedo_viejo_se_olvida(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, clock=1.0)
    rec = grabador.recorder_of(m.w.hik)
    rec.shift, rec.good, rec.note = 3600.0, 5, "corregido"  # venía corrido una hora... y le arreglaron el reloj
    info = m.alerta(30.0)  # (con ese corrimiento el grabador no tiene nada: es el futuro)
    assert m.bajadas == [3600.0, 0.0] and info["source"] == "nvr"
    assert abs(rec.shift) < 2 and m.w.status()["nvr"] == "ok"


def test_un_grabador_con_el_reloj_atrasado_no_entrega_nada_y_se_corrige_solo(tmp_path, monkeypatch):
    """15 dic, el otro grabador de la farmacia: 38 min 40 s atrasado. Lo que se le pide, para él todavía no pasó: no
    entregaba nada (ni un clip en semanas). Se le pregunta la hora y se le pide con esa diferencia."""
    m = Maquina(tmp_path, monkeypatch, clock=-2320.0, hints=[-2320.0, -13120.0])
    info = m.alerta(30.0)
    assert m.bajadas == [0.0, -2320.0] and m.preguntas == 1
    assert info["source"] == "nvr" and abs(info["offset_s"] - 10.0) <= 0.5
    st = m.w.status()
    assert st["nvr"] == "corregido" and abs(st["nvr_shift_s"] + 2320) <= 1 and st["nvr_n"] == "1/0/0/1"
    from agent.oficina import nvr_text
    assert "39 min atrasado" in nvr_text(st)  # (38 min 40 s)
    info = m.alerta(60.0)  # la siguiente ya se pide con la diferencia: una sola bajada
    assert len(m.bajadas) == 3 and abs(m.bajadas[2] + 2320) <= 0.5 and info["source"] == "nvr" and m.preguntas == 1


def test_un_grabador_que_no_entrega_con_el_reloj_bien_no_gasta_bajadas_de_mas(tmp_path, monkeypatch):
    # la hora la dice bien (por RTSP, que no aclara la zona: la otra cuenta da 3 horas menos y no se prueba)
    m = Maquina(tmp_path, monkeypatch, mudo=True, hints=[0.0, -10800.0])
    assert [m.alerta(t)["source"] for t in (30.0, 60.0, 90.0)] == ["buffer"] * 3
    assert m.bajadas == [0.0, 0.0, 0.0] and m.preguntas == 1  # (la hora se pregunta cada media hora, no por clip)
    st = m.w.status()
    assert "nvr" not in st and st["nvr_n"] == "0/0/0/3"  # no es que entregue otra cosa: no entrega


def test_que_no_entregue_no_lo_explica_un_reloj_adelantado(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, mudo=True, hints=[312.0])
    assert m.alerta(30.0)["source"] == "buffer" and m.bajadas == [0.0]


def test_la_prueba_del_reloj_atrasado_es_una_vez_por_consulta(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, mudo=True, hints=[-500.0, -11300.0])  # dice que está atrasado, y tampoco entrega
    assert m.alerta(30.0)["source"] == "buffer" and m.bajadas == [0.0, -500.0]
    assert m.alerta(60.0)["source"] == "buffer" and m.bajadas == [0.0, -500.0, 0.0]  # no se repite con cada clip
    assert m.preguntas == 1 and m.w.status()["nvr_n"] == "0/0/0/3"
    rec = grabador.recorder_of(m.w.hik)
    rec.hint_at -= grabador.HINT_EVERY_S + 1  # pasó la media hora: se le vuelve a preguntar y a probar
    m.alerta(90.0)
    assert m.bajadas[3:] == [0.0, -500.0] and m.preguntas == 2


def test_con_el_reloj_atrasado_si_entrega_otro_momento_no_se_insiste(tmp_path, monkeypatch):
    # está 400 s atrasado, pero la pista más probable dice 2320: con esa diferencia entrega otro momento. La alerta
    # lleva el clip de la máquina, sin probar las otras pistas y sin contarlo como «entrega otro momento» (eso es para
    # lo que entrega sin correr el pedido: no se pausa al grabador por una pista que no era)
    m = Maquina(tmp_path, monkeypatch, clock=-400.0, hints=[-2320.0, -400.0])
    m.ts = 3000.0
    info = m.alerta(3030.0)
    assert info["source"] == "buffer" and m.bajadas == [0.0, -2320.0]
    st = m.w.status()
    assert "nvr" not in st and st["nvr_n"] == "0/1/0/1"
    assert grabador.recorder_of(m.w.hik).allowed() and grabador.recorder_of(m.w.hik).bad == 0


def test_las_camaras_del_mismo_grabador_comparten_lo_aprendido(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch)
    otra = CameraWorker({"id": 4, "name": "Caja", "connection": {"host": "DVR.ejemplo", "rtsp_port": 10554,
                                                                 "brand": "hikvision"}, "analysis": {}},
                        Sigue(), None, m.out, None, None, {})
    lejos = CameraWorker({"id": 5, "name": "Depo", "connection": {"host": "dvr.ejemplo", "rtsp_port": 10555,
                                                                  "brand": "hikvision"}, "analysis": {}},
                         Sigue(), None, m.out, None, None, {})
    assert grabador.recorder_of(m.w.hik) is grabador.recorder_of(otra.hik)
    assert grabador.recorder_of(m.w.hik) is not grabador.recorder_of(lejos.hik)  # (otro puerto: otro grabador)
    assert "nvr" not in lejos.status()  # todavía no se sabe nada de ese


def test_si_bajar_o_comprobar_falla_la_alerta_igual_lleva_su_clip(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch)

    def roto(*a, **k):
        raise RuntimeError("se cortó")
    monkeypatch.setattr(worker_mod, "download_nvr_clip", roto)
    assert m.alerta(30.0)["source"] == "buffer"
    monkeypatch.setattr(worker_mod, "download_nvr_clip", m._download)
    monkeypatch.setattr(worker_mod.cotejo, "compare", roto)
    assert m.alerta(60.0)["source"] == "buffer"


def test_el_estado_lleva_la_cuenta_para_afinar(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, clock=0.8)
    m.alerta(30.0)
    m.alerta(60.0)
    st = m.w.status()
    assert st["nvr"] == "ok" and st["nvr_n"] == "2/0/0/0" and st["nvr_score"] > 0.6
    assert "nvr_shift_s" not in st  # (menos de un segundo: no se informa)
    assert len(st) <= 30  # (el servidor guarda hasta 30 datos por cámara)


def test_el_estado_dice_por_que_el_grabador_no_entrega(tmp_path, monkeypatch):
    # (15 dic: Ancap entregó 9 de 99 y Mayorista 7 de 50, y sin entrar a la máquina no se sabía por qué)
    m = Maquina(tmp_path, monkeypatch, mudo=True, hints=[], motivo="453 Not Enough Bandwidth")
    m.alerta(30.0)
    m.alerta(60.0)
    m.motivo = "nada"
    m.alerta(90.0)
    st = m.w.status()
    assert st["nvr_n"] == "0/0/0/3" and st["nvr_fail"] == "453 Not Enough Bandwidth ×2 · nada ×1"
    assert "nvr" not in st  # (nada que decir del reloj: no entregó ningún clip para comparar)
    assert len(st) <= 30  # (el servidor guarda hasta 30 datos por cámara)
    from agent.oficina import nvr_text
    assert nvr_text(st) == ""  # (la app no dice nada del reloj por esto)


def test_los_motivos_se_cuentan_hasta_un_tope():
    rec = grabador.Recorder("dvr")
    for i in range(grabador.MAX_REASONS + 5):
        rec.missed(f"motivo {i}")
    rec.missed("motivo 0")
    rec.missed("")  # (sin motivo: cuenta igual como no entregado)
    assert rec.n_missing == grabador.MAX_REASONS + 7
    assert len(rec.misses) == grabador.MAX_REASONS + 1 and rec.misses["otros"] == 5 and rec.misses["motivo 0"] == 2
    assert rec.fail_text().split(" · ")[0] == "otros ×5" and rec.fail_text().count("×") == grabador.TOP_REASONS
    largo = grabador.Recorder("dvr")
    largo.missed("x" * 300)
    assert len(largo.fail_text()) <= grabador.REASON_CHARS + 4
    assert grabador.Recorder("dvr").fail_text() == ""


def test_el_motivo_de_ffmpeg_va_en_pocas_palabras_y_sin_direcciones():
    from core.clips import failure_reason
    url = "rtsp://vigia:Clave.12@camaras.ejemplo.test:10554/Streaming/tracks/401?starttime=20261215T100000Z"
    casos = {
        f"[rtsp @ 0x55d0] method DESCRIBE failed: 404 Not Found\n{url}: Server returned 404 Not Found": "404 Not Found",
        f"[rtsp @ 0x1] method SETUP failed: 453 Not Enough Bandwidth\n{url}: Server returned 4XX Client Error, "
        "but not one of 40{0,1,3,4}": "453 Not Enough Bandwidth",
        f"[rtsp @ 0x1] method DESCRIBE failed: 401 Unauthorized\n{url}: Server returned 401 Unauthorized "
        "(authorization failed)": "401 Unauthorized",
        f"[tcp @ 0x1] Connection to tcp://camaras.ejemplo.test:10554?timeout=10000000 failed: Connection refused\n"
        f"{url}: Connection refused": "conexión rechazada",
        f"{url}: Connection timed out": "sin respuesta",
        f"{url}: Operation timed out": "sin respuesta",
        f"{url}: Invalid data found when processing input": "datos inválidos",
        f"[tcp @ 0x1] Failed to resolve hostname camaras.ejemplo.test: Name or service not known":
            "no se encontró el nombre",
        f"{url}: Server returned 5XX Server Error reply": "ffmpeg: Server returned Server Error reply",
        f"[out#0/mp4 @ 0x1] Nothing was written into output file camaras.ejemplo.test 10554":
            "ffmpeg: Nothing was written into output file",
        "": "ffmpeg falló", "   \n": "ffmpeg falló",
    }
    for texto, esperado in casos.items():
        dicho = failure_reason(texto)
        assert dicho == esperado, (texto, dicho)
        assert "ejemplo" not in dicho and "Clave" not in dicho and "10554" not in dicho and len(dicho) <= 48


def test_por_que_no_quedo_el_tramo_del_grabador(tmp_path, monkeypatch):
    from core import clips
    cam = cameras_mod.build_camera({"host": "dvr.ejemplo", "rtsp_port": 10554, "brand": "hikvision",
                                    "username": "vigia", "password": "x"})
    t0 = WALL0
    t1 = WALL0 + timedelta(seconds=16)
    out = tmp_path / "c.mp4"
    resp = {"ok": True, "dur": 16.0, "why": ""}

    def transcode(url, dst, **kw):
        clips._failure.why = resp["why"]
        if resp["ok"]:
            out.write_bytes(b"x")
        return resp["ok"]

    monkeypatch.setattr(cameras_mod, "transcode_h264", transcode)
    monkeypatch.setattr(cameras_mod, "video_duration", lambda p: resp["dur"])
    assert cameras_mod.download_nvr_clip(cam, t0, t1, out) and cameras_mod.download_failure() == ""
    resp.update(dur=0.0)  # (abrió y no mandó video de ese rato)
    assert not cameras_mod.download_nvr_clip(cam, t0, t1, out) and cameras_mod.download_failure() == "nada"
    assert not out.exists()
    resp.update(dur=5.0)  # (menos de la mitad)
    assert not cameras_mod.download_nvr_clip(cam, t0, t1, out) and cameras_mod.download_failure() == "corto"
    resp.update(dur=9.0)  # (más de la mitad: sirve)
    assert cameras_mod.download_nvr_clip(cam, t0, t1, out) and cameras_mod.download_failure() == ""
    resp.update(ok=False, why="453 Not Enough Bandwidth")
    assert not cameras_mod.download_nvr_clip(cam, t0, t1, out)
    assert cameras_mod.download_failure() == "453 Not Enough Bandwidth"
    resp.update(why="")  # (falló sin decir por qué)
    assert not cameras_mod.download_nvr_clip(cam, t0, t1, out) and cameras_mod.download_failure() == "no bajó"
    # el motivo es de cada hilo: lo que le pasó a otra cámara no se mezcla
    visto = []
    hilo = threading.Thread(target=lambda: visto.append(cameras_mod.download_failure()))
    hilo.start()
    hilo.join()
    assert visto == [""]


def test_ffmpeg_deja_dicho_por_que_fallo(tmp_path, monkeypatch):
    from core import clips
    monkeypatch.setattr(clips, "use_gpu", lambda *a: False)
    monkeypatch.setattr(clips.shutil, "which", lambda name: f"/usr/bin/{name}")
    out = tmp_path / "out.mp4"
    plan = []

    def run(cmd, **kw):
        paso = plan.pop(0)
        if paso == "tiempo":
            raise clips.subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        if paso == "bien":
            out.write_bytes(b"x")
        if paso in ("bien", "vacio"):
            return type("R", (), {"returncode": 0, "stderr": b""})()
        return type("R", (), {"returncode": 1, "stderr": paso.encode()})()

    monkeypatch.setattr(clips.subprocess, "run", run)
    plan.append("[rtsp @ 0x1] method PLAY failed: 503 Service Unavailable\nrtsp://u:clave@dvr.ejemplo:10554/x: "
                "Server returned 5XX Server Error reply")
    assert not clips.transcode_h264("rtsp://u:clave@dvr.ejemplo:10554/x", out, timeout=120)
    assert clips.last_failure() == "503 Service Unavailable"
    plan.append("tiempo")
    assert not clips.transcode_h264("rtsp://u:clave@dvr.ejemplo:10554/x", out, timeout=120)
    assert clips.last_failure() == "tardó más de 120 s"
    plan.append("vacio")
    assert not clips.transcode_h264("rtsp://u:clave@dvr.ejemplo:10554/x", out, timeout=120)
    assert clips.last_failure() == "sin video"
    plan.append("bien")
    assert clips.transcode_h264("rtsp://u:clave@dvr.ejemplo:10554/x", out, timeout=120)
    assert clips.last_failure() == ""  # (anduvo: no queda el motivo de la vez anterior)


def test_se_puede_volver_a_lo_de_antes(tmp_path, monkeypatch):
    monkeypatch.setenv("VIGIA_COTEJO", "no")
    m = Maquina(tmp_path, monkeypatch, clock=95.0)
    m.ts = 200.0
    info = m.alerta(230.0)
    assert info["source"] == "nvr" and m.bajadas == [0.0] and "nvr" not in m.w.status()


def test_la_app_dice_si_el_grabador_tiene_mal_la_hora():
    from agent.oficina import nvr_text
    assert nvr_text(None) == "" and nvr_text({}) == "" and nvr_text({"nvr": "ok", "nvr_n": "12/0/1"}) == ""
    for mal in ("no_coincide", "pausa"):
        txt = nvr_text({"nvr": mal})
        assert "poner en hora" in txt and "el clip que arma la máquina" in txt
    assert "1 h 0 min adelantado" in nvr_text({"nvr": "corregido", "nvr_shift_s": 3600})
    assert "40 s atrasado" in nvr_text({"nvr": "corregido", "nvr_shift_s": -40})
    assert "12 min adelantado" in nvr_text({"nvr": "corregido", "nvr_shift_s": 700})
    assert nvr_text({"nvr": "corregido"}) == "" and nvr_text({"nvr": "corregido", "nvr_shift_s": "x"}) == ""
    assert nvr_text({"nvr": "corregido", "nvr_shift_s": 9}) == ""  # (unos segundos: no se le echa la culpa al reloj)
