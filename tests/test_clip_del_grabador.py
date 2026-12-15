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
    # el pedido de siempre (sin correr) mostró otro momento: se prueba lo que dice su reloj, la más probable primero
    rec.judge(0.0, _Res(False), now=100.0)
    assert rec.next_shift([(0.0, True)], ask, now=100.0) == 3600.0
    rec.judge(3600.0, _Res(False), now=101.0)  # (con esa también entregó otro momento)
    assert rec.next_shift([(0.0, True), (3600.0, True)], ask, now=101.0) == -7200.0
    rec.judge(-7200.0, _Res(False), now=102.0)
    assert rec.next_shift([(0.0, True), (3600.0, True), (-7200.0, True)], ask, now=102.0) is None
    rec.judge(0.0, _Res(False), now=200.0)
    assert rec.next_shift([(0.0, True)], ask, now=200.0) is None  # otro clip, enseguida: no se repiten
    assert len(asked) == 1 and rec.shift == 0.0
    later = 102.0 + grabador.HINT_EVERY_S + 1  # más tarde se le vuelve a preguntar la hora...
    assert rec.next_shift([(0.0, True)], ask, now=later) is None and len(asked) == 2
    # ...pero lo que ya mostró otro momento no se baja de nuevo por horas (cada prueba es otra bajada para nada)
    much_later = 102.0 + grabador.REFUTE_LONG_S + 1
    assert rec.next_shift([(0.0, True)], ask, now=much_later) == 3600.0
    # salvo que su reloj diga otra cosa que antes (le cambiaron la hora): lo descartado era con el reloj de antes
    rec = grabador.Recorder(name="otro")
    reloj = [3600.0]
    rec.judge(0.0, _Res(False), now=0.0)
    assert rec.next_shift([(0.0, True)], lambda: list(reloj), now=0.0) == 3600.0
    rec.judge(3600.0, _Res(False), now=1.0)
    reloj[:] = [1800.0]
    t = grabador.HINT_EVERY_S + 5
    rec.judge(0.0, _Res(False), now=t)
    assert rec.next_shift([(0.0, True)], lambda: list(reloj), now=t) == 1800.0


def test_si_con_la_hora_de_su_reloj_no_entrega_queda_pidiendo_asi_a_prueba():
    """15 dic, el grabador adelantado de la farmacia: sin correr el pedido entrega (lo de hace 5 min, que ya tiene
    grabado) y muestra otro momento; con la hora de su reloj es un rato recién grabado, y de esos entrega 1 de cada 4
    o 5. Antes, hasta que justo llegaba uno, cada alerta bajaba de nuevo el tramo equivocado (y a los 3 se pausaba)."""
    rec = grabador.Recorder(name="dvr")
    asked = []

    def ask():
        asked.append(1)
        return [312.0]
    assert rec.judge(0.0, _Res(False), now=10.0) is False
    assert rec.next_shift([(0.0, True)], ask, now=10.0) == 312.0
    assert rec.next_shift([(0.0, True), (312.0, False)], ask, now=20.0) is None  # no llegó: a prueba
    assert (rec.shift, rec.sure, rec.note, rec.bad, rec.base) == (312.0, False, "a_prueba", 0, 0.0)
    # la alerta siguiente se pide con 312 y tampoco llega: no se baja de nuevo el tramo sin correr (ya mostró otro
    # momento hace un rato), ni nada más
    assert rec.next_shift([(312.0, False)], ask, now=60.0) is None
    assert rec.next_shift([(312.0, False)], ask, now=300.0) is None
    # ...hasta pasada media hora: una vez, por si lo que dice su reloj no era
    later = 10.0 + grabador.HINT_EVERY_S + 5
    assert rec.next_shift([(312.0, False)], ask, now=later) == 0.0
    rec.judge(0.0, _Res(False), now=later)  # sigue mostrando otro momento: no cuenta en contra de lo que está a prueba
    assert rec.next_shift([(312.0, False), (0.0, True)], ask, now=later) is None
    assert rec.next_shift([(312.0, False)], ask, now=later + 60) is None and rec.bad == 0 and rec.allowed(later + 60)
    # llega uno con 312 y coincide: queda aprendido
    assert rec.judge(312.0, _Res(True, -2.0), now=later + 90) is True
    assert rec.sure and rec.note == "corregido" and rec.shift == pytest.approx(311.0) and rec.base == rec.shift
    # desde ahí, si no entrega y su reloj dice lo mismo, no se prueba nada más (ni sin correr, nunca)
    for dt in (100, 4000, 9000):
        assert rec.next_shift([(rec.shift, False)], ask, now=later + dt) is None
    assert len(asked) >= 2


def test_lo_que_estaba_a_prueba_y_no_era_se_deja():
    # el pedido sin correr mostró otro momento (o la comparación se equivocó) y su reloj dice 600 s: queda a prueba
    rec = grabador.Recorder(name="dvr")
    ask = lambda: [600.0]  # noqa: E731
    rec.judge(0.0, _Res(False), now=0.0)
    assert rec.next_shift([(0.0, True)], ask, now=0.0) == 600.0
    assert rec.next_shift([(0.0, True), (600.0, False)], ask, now=1.0) is None and rec.shift == 600.0
    # a) con esa hora entrega otro momento, tres veces: se vuelve a lo anterior y esa hora no se prueba por horas
    for i in range(3):
        assert rec.judge(600.0, _Res(False), now=10.0 + i) is False
    assert rec.shift == 0.0 and rec.note == "pausa" and not rec.allowed(now=20.0)
    after = 12.0 + grabador.PAUSE_S + 1
    rec.judge(0.0, _Res(False), now=after)
    assert rec.next_shift([(0.0, True)], ask, now=after + grabador.HINT_EVERY_S) is None  # (600 ya se sabe que no es)
    assert rec.shift == 0.0
    # b) o lo anterior vuelve a coincidir cuando se lo prueba de nuevo: queda eso, y lo del reloj no se vuelve a usar
    rec = grabador.Recorder(name="otro")
    rec.judge(0.0, _Res(False), now=0.0)
    assert rec.next_shift([(0.0, True)], ask, now=0.0) == 600.0
    rec.next_shift([(0.0, True), (600.0, False)], ask, now=1.0)
    t = grabador.HINT_EVERY_S + 10
    assert rec.next_shift([(600.0, False)], ask, now=t) == 0.0
    assert rec.judge(0.0, _Res(True, 0.5), now=t) is True
    assert rec.sure and rec.note == "ok" and abs(rec.shift) < 1
    rec.judge(rec.shift, _Res(False), now=t + 5)
    rec.judge(rec.shift, _Res(False), now=t + 6)
    assert rec.next_shift([(rec.shift, True)], ask, now=t + 6) is None  # 600 quedó descartado por horas


def test_un_grabador_que_venia_coincidiendo_no_se_pone_en_duda_por_un_clip():
    rec = grabador.Recorder(name="dvr")
    ask = lambda: [0.0, -10800.0]  # noqa: E731 - (su reloj está en hora; la otra cuenta es la de la zona)
    rec.judge(0.0, _Res(True), now=0.0)
    rec.judge(0.0, _Res(False), now=10.0)  # uno que no coincide (la comparación falla con 1 de cada 10 o 20 buenos)
    assert rec.next_shift([(0.0, True)], ask, now=10.0) is None
    rec.judge(0.0, _Res(False), now=20.0)  # el segundo seguido: ahí sí se prueba lo demás que dice su reloj
    assert rec.next_shift([(0.0, True)], ask, now=20.0) == -10800.0
    # y si con eso no entrega, no queda a prueba: no es lo que su reloj dice como más probable
    assert rec.next_shift([(0.0, True), (-10800.0, False)], ask, now=21.0) is None
    assert rec.shift == 0.0 and rec.note == "no_coincide"


def test_si_no_entrega_se_prueba_con_la_hora_que_dice_su_reloj():
    rec = grabador.Recorder(name="g")
    asks = []

    def ask():
        asks.append(1)
        return [-2320.0, -13120.0]
    # no entregó nada con el pedido de siempre y su reloj dice otra hora (atrasado: para él ese rato todavía no pasó):
    # se prueba con la más probable, pocas veces por consulta (también de esos pedidos llega 1 de cada 4 o 5)
    for i in range(grabador.PROBES):
        assert rec.next_shift([(0.0, False)], ask, now=1000.0 + i) == -2320.0
        assert rec.next_shift([(0.0, False), (-2320.0, False)], ask, now=1000.5 + i) is None  # una prueba por clip
    assert rec.next_shift([(0.0, False)], ask, now=1100.0) is None and len(asks) == 1
    assert rec.shift == 0.0 and rec.note == ""  # (no queda a prueba: nada mostró que el pedido de siempre esté mal)
    assert rec.next_shift([(0.0, False)], ask, now=1000.0 + grabador.HINT_EVERY_S + 1) == -2320.0 and len(asks) == 2
    # si con esa hora entrega otro momento, se prueba la otra cuenta
    rec = grabador.Recorder(name="g")
    assert rec.next_shift([(0.0, False)], ask, now=0.0) == -2320.0
    rec.judge(-2320.0, _Res(False), now=1.0)
    assert rec.next_shift([(0.0, False), (-2320.0, True)], ask, now=1.0) is None  # (con este clip no se insiste)
    assert rec.next_shift([(0.0, False)], ask, now=30.0) == -13120.0 and rec.bad == 0
    # un reloj que dice la hora de siempre no explica que no entregue: nada más que probar
    for hints in ([0.0, -10800.0], [3.0], [-9.0], []):
        rec = grabador.Recorder(name="g")
        assert rec.next_shift([(0.0, False)], lambda h=hints: h, now=1000.0) is None
    # adelantado también se prueba (de sus pedidos sin correr, alguno no llega)
    rec = grabador.Recorder(name="g")
    assert rec.next_shift([(0.0, False)], lambda: [312.0], now=1000.0) == 312.0


def test_lo_aprendido_que_quedo_viejo_se_vuelve_a_probar_sin_correr():
    rec = grabador.Recorder(name="dvr")
    rec.judge(0.0, _Res(False), now=0.0)
    rec.judge(3600.0, _Res(True), now=1.0)  # corregido: una hora adelantado
    assert rec.sure and rec.shift == 3600.0
    reloj = [3600.0]
    ask = lambda: list(reloj)  # noqa: E731
    assert rec.next_shift([(3600.0, False)], ask, now=10.0) is None  # no entrega y su reloj dice lo mismo
    reloj[:] = [1.0]  # le arreglaron el reloj: con lo aprendido pide el futuro y no llega nada
    assert rec.next_shift([(3600.0, False)], ask, now=20.0) is None  # (todavía vale lo que dijo hace un rato)
    t = 10.0 + grabador.HINT_EVERY_S + 1
    assert rec.next_shift([(3600.0, False)], ask, now=t) == 1.0
    assert rec.judge(1.0, _Res(True), now=t) is True and rec.note == "ok" and abs(rec.shift) < 2
    # sin poder leerle la hora: sin correr, cada media hora
    rec = grabador.Recorder(name="mudo")
    rec.judge(0.0, _Res(False), now=0.0)
    rec.judge(3600.0, _Res(True), now=1.0)
    t = grabador.HINT_EVERY_S + 5  # (lo de sin correr mostró otro momento hace un rato: recién pasado ese rato)
    assert rec.next_shift([(3600.0, False)], lambda: [], now=10.0) is None
    assert rec.next_shift([(3600.0, False)], lambda: [], now=t) == 0.0
    assert rec.next_shift([(3600.0, False)], lambda: [], now=t + 60) is None
    assert rec.next_shift([(3600.0, False)], lambda: [], now=t + grabador.HINT_EVERY_S + 1) == 0.0


def test_un_grabador_que_rechaza_la_bajada_se_deja_tranquilo():
    rec = grabador.Recorder(name="dvr")
    rec.deny(now=100.0)
    assert rec.note == "sin_permiso" and not rec.allowed(now=100.0 + grabador.DENIED_S - 1)
    assert rec.allowed(now=100.0 + grabador.DENIED_S + 1)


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


def _web_server(replies: dict, seen: list | None = None):
    """Una «página del grabador»: responde lo que diga `replies[path]` (texto o un código de error). `seen`: ahí
    quedan las direcciones que le pidieron."""
    import http.server

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if seen is not None:
                seen.append(self.path.split("?")[0])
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
    for code in (401, 403):  # rechaza el usuario, o no lo deja verla: se avisa para no insistir
        pedidos = []
        srv = _web_server({"/ISAPI/System/time": code, "/cgi-bin/global.cgi": "result=2026-12-14 14:20:40"}, pedidos)
        try:
            with pytest.raises(grabador.PageDenied):
                grabador.device_clock(_cam(srv.server_address[1], "ip"))
            assert pedidos == ["/ISAPI/System/time"]  # (no se prueba la otra dirección: sería otro rechazo)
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


def test_si_la_pagina_rechaza_el_usuario_no_se_le_vuelve_a_preguntar(monkeypatch):
    """27 nov: un grabador bloquea por media hora a quien le manda claves mal, y con la máquina bloqueada se caen
    todas sus cámaras. La hora se le pregunta cada media hora, desde cada parte de la máquina: si la página rechaza
    el usuario (otro puerto web, otra clave), una vez y no más; queda la hora de su respuesta de video (sin clave)."""
    pedidos = []
    srv = _web_server({"/ISAPI/System/time": 401}, pedidos)
    monkeypatch.setattr(grabador, "recorder_clock", lambda h, p: sin_zona(2026, 12, 14, 13, 5, 12))
    now = datetime(2026, 12, 14, 16, 0, 0, tzinfo=timezone.utc)  # las 13:00 de Uruguay
    try:
        cam, rec = _cam(srv.server_address[1]), grabador.Recorder(name="dvr")
        assert grabador.hints_of(cam, now, rec=rec) == [312.0, -10488.0] and len(pedidos) == 1
        assert not rec.page_allowed()
        for _ in range(3):
            assert grabador.hints_of(cam, now, rec=rec)[0] == 312.0
        assert len(pedidos) == 1  # ni un pedido más a la página
        rec.page_off_until = 0.0  # al otro día se prueba de nuevo (capaz que arreglaron el usuario)
        grabador.hints_of(cam, now, rec=rec)
        assert len(pedidos) == 2 and not rec.page_allowed()
    finally:
        srv.shutdown()


# ---- la máquina, de punta a punta (agent/worker.py) ----

WALL0 = datetime(2026, 12, 14, 10, 0, 0, tzinfo=UY)


class Sigue:
    """El detector: ve a la persona de la alerta (la figura A) donde está en el segundo `t`."""
    t = 0.0

    def detect(self, frame):
        return [Detection(tuple(float(v) for v in box_a(self.t)), 0.9)]


class Ya:
    """La cola de pedidos al grabador (`grabador.later`), sin esperar: corre cada pedido enseguida, en orden (un
    pedido puede dejar otro para más tarde: va después), y anota cuánto se iba a esperar cada uno."""

    def __init__(self):
        self.esperas: list[float] = []
        self.llena = False  # (demasiados pedidos esperando: los clips nuevos no se piden)
        self._cola, self._corriendo = [], False

    def full(self) -> bool:
        return self.llena

    def submit(self, delay, fn):
        self.esperas.append(delay)
        self._cola.append(fn)
        if self._corriendo:
            return
        self._corriendo = True
        try:
            while self._cola:
                self._cola.pop(0)()
        finally:
            self._corriendo = False


class Maquina:
    """Una cámara analizando `scene` y un grabador que graba lo mismo con su reloj corrido `clock` segundos. El clip
    del grabador se pide una sola vez, enseguida (`esperas`: otra escalera; cada pedido «pasa» ese rato de golpe)."""

    def __init__(self, tmp_path, monkeypatch, clock: float = 0.0, hints=None, empty: bool = False,
                 mudo: bool = False, motivo: str = "nada", frescos: list | None = None, esperas: str = "0",
                 listo: float = 0.0):
        self.clock, self.hints, self.empty, self.mudo = clock, hints, empty, mudo  # `mudo`: no entrega nada, nunca
        self.motivo = motivo  # (lo que diría `download_nvr_clip` cuando no entrega)
        # `frescos`: como los grabadores de verdad, lo grabado hace menos de un minuto solo lo entrega cuando lo dice
        # esta lista (un sí o un no por pedido, en orden; después, no). None: entrega todo lo que tiene.
        self.frescos = frescos
        # `listo`: cuántos segundos tarda el grabador en tener disponible lo que grabó (15 dic: lo de hace segundos no
        # lo entrega casi nunca; lo de hace minutos, sí). `espera`: lo que se esperó para el pedido que corre
        self.listo, self.espera = listo, 0.0
        self.tarde = 0.0  # cuánto más tarde de lo pedido sale cada pedido (la cola de pedidos viene atrasada)
        self.rondas: list[float] = []  # a qué espera fue cada pedido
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
        monkeypatch.setenv("VIGIA_NVR_ESPERAS", esperas)
        self.cola = Ya()  # (sin esperar al grabador)
        monkeypatch.setattr(grabador, "later", lambda: self.cola)
        monkeypatch.setattr(worker_mod, "write_mp4", self._write)
        monkeypatch.setattr(grabador, "hints_of", self._ask)
        self.ts = 0.0
        self._pedido = None
        ronda = self.w._recorder_round

        def pedido(job, k):  # (cada pedido «pasa» de golpe lo que había que esperar)
            self.espera = job.waits[k] + self.tarde
            self.rondas.append(job.waits[k])
            return ronda(job, k)
        self.w._recorder_round = pedido
        # la hora de la máquina: lo analizado, más lo que «pasó» esperando al grabador
        self.w._now = lambda: WALL0 + timedelta(seconds=self.ts + self.espera)

    def _download(self, cam, start, end, path):
        # el grabador entrega lo que grabó cuando SU reloj marcaba [start, end]: lo de `clock` segundos antes
        asked = (start - WALL0).total_seconds()
        self.bajadas.append(round(asked - self._pedido, 1))
        t0, seconds = asked - self.clock, (end - start).total_seconds()
        ahora = self.ts + self.espera
        cameras_mod._download.why = ""
        if self.mudo or t0 < 0 or t0 + seconds > ahora + 0.5:  # (no lo tiene: de antes de prender, o el futuro)
            cameras_mod._download.why = self.motivo
            return False
        if t0 + seconds + self.listo > ahora + 0.5:  # (lo grabó hace muy poco: todavía no lo tiene disponible)
            cameras_mod._download.why = self.motivo
            return False
        if self.frescos is not None and t0 + seconds > ahora - 60 and not (self.frescos and self.frescos.pop(0)):
            cameras_mod._download.why = self.motivo  # (recién grabado: esta vez no lo entrega)
            return False
        recorder_clip(path, t0, seconds, people=not self.empty)
        return True

    def _write(self, frames, path):
        path.write_bytes(b"clip de la maquina")
        return True

    def _ask(self, cam, **kw):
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
        self.uuid = f.uuid
        primero = json.loads((self.tmp / f.uuid / "clip.json").read_text())
        assert primero["source"] == "buffer"  # la alerta sale siempre con el clip de la máquina...
        nuevo = self.tmp / f"{f.uuid}-g"  # ...y si el grabador entregó el suyo, lo reemplaza
        if (nuevo / "meta.json").exists():
            assert json.loads((nuevo / "meta.json").read_text())["replace"] is True
            return json.loads((nuevo / "clip.json").read_text())
        assert not nuevo.exists()  # (nada a medio bajar)
        return primero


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
    rec.sure, rec.base = True, 3600.0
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
    assert st["nvr_clock_s"] == -2320  # (lo que dice su propio reloj: para compararlo desde afuera)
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
    assert st["nvr_clock_s"] == 0


def test_si_no_entrega_y_su_reloj_dice_otra_hora_se_prueba_pocas_veces(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, mudo=True, hints=[-500.0, -11300.0])  # dice que está atrasado, y tampoco entrega
    monkeypatch.setattr(grabador, "REST_AFTER", 99)  # (que el canal descanse por no entregar nada es otra prueba)
    n = grabador.PROBES
    for i in range(n + 2):
        assert m.alerta(30.0 * (i + 1))["source"] == "buffer"
    # con cada clip, una prueba con la hora de su reloj... hasta `PROBES` por consulta: después, solo el pedido de siempre
    assert m.bajadas == [0.0, -500.0] * n + [0.0, 0.0] and m.preguntas == 1
    st = m.w.status()
    assert st["nvr_n"] == f"0/0/0/{2 * n + 2}" and "nvr" not in st and st["nvr_clock_s"] == -500
    rec = grabador.recorder_of(m.w.hik)
    assert rec.shift == 0.0 and rec.allowed()  # (nada quedó a prueba ni en pausa)
    rec.hint_at -= grabador.HINT_EVERY_S + 1  # pasó la media hora: se le vuelve a preguntar y a probar
    m.alerta(30.0 * (n + 3))
    assert m.bajadas[-2:] == [0.0, -500.0] and m.preguntas == 2


def test_el_grabador_adelantado_que_casi_nunca_entrega_lo_recien_grabado(tmp_path, monkeypatch):
    """15 dic, la prueba con Gondolas 1 y Salón de la farmacia: el grabador, 5 min 12 s adelantado, entrega siempre lo
    de hace 5 minutos (otro momento) y de lo recién grabado, 1 pedido de cada 3. Se corrigió solo al segundo clip, pero
    después, cada vez que no entregaba el tramo bueno, volvía a bajar el equivocado."""
    m = Maquina(tmp_path, monkeypatch, clock=312.0, hints=[312.0], frescos=[False, False, True, False, True])
    m.ts = 400.0
    from agent.oficina import nvr_text
    assert m.alerta(430.0)["source"] == "buffer"  # sin correr: otro momento; con su hora: no llegó
    assert m.bajadas == [0.0, 312.0]
    st = m.w.status()
    assert st["nvr"] == "a_prueba" and st["nvr_shift_s"] == 312 and st["nvr_clock_s"] == 312 and st["nvr_n"] == "0/1/0/1"
    assert "5 min adelantado" in nvr_text(st) and "según su propio reloj" in nvr_text(st)
    assert m.alerta(460.0)["source"] == "buffer" and m.bajadas[2:] == [312.0]  # ya no baja el tramo equivocado
    info = m.alerta(490.0)  # este llegó, y coincide
    assert info["source"] == "nvr" and abs(info["offset_s"] - 10.0) <= 0.5 and m.bajadas[3:] == [312.0]
    st = m.w.status()
    assert st["nvr"] == "corregido" and abs(st["nvr_shift_s"] - 312) <= 1 and st["nvr_n"] == "1/1/0/2"
    assert "5 min adelantado" in nvr_text(st) and "según su propio reloj" not in nvr_text(st)
    assert m.alerta(520.0)["source"] == "buffer"  # no llegó: va el de la máquina, sin bajar nada más
    assert m.alerta(550.0)["source"] == "nvr"
    assert [round(b) for b in m.bajadas] == [0, 312, 312, 312, 312, 312] and m.preguntas == 1
    assert m.w.status()["nvr_n"] == "2/1/0/3" and len(m.w.status()) <= 30


def test_si_el_grabador_rechaza_la_bajada_no_se_insiste(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, mudo=True, hints=[312.0], motivo="401 Unauthorized")
    assert m.alerta(30.0)["source"] == "buffer" and m.bajadas == [0.0]  # (ni la prueba con la hora de su reloj)
    st = m.w.status()
    assert st["nvr"] == "sin_permiso" and st["nvr_fail"] == "401 Unauthorized ×1" and m.preguntas == 0
    assert m.alerta(60.0)["source"] == "buffer" and m.alerta(90.0)["source"] == "buffer"
    assert m.bajadas == [0.0]  # por unas horas no se le pide nada: no puede bloquear a la máquina por insistir
    from agent.oficina import nvr_text
    assert "rechazó la bajada" in nvr_text(st)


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
    # con el clip siguiente se prueba la otra cuenta de su reloj (la primera ya mostró otro momento), y es esa
    info = m.alerta(3060.0)
    assert info["source"] == "nvr" and m.bajadas[2:] == [0.0, -400.0]
    st = m.w.status()
    assert st["nvr"] == "corregido" and abs(st["nvr_shift_s"] + 400) <= 1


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
    txt = nvr_text({"nvr": "a_prueba", "nvr_shift_s": -2320})
    assert "según su propio reloj" in txt and "39 min atrasado" in txt and "ponerlo en hora" in txt
    assert nvr_text({"nvr": "a_prueba", "nvr_shift_s": 4}) == "" and nvr_text({"nvr": "a_prueba"}) == ""
    assert "permiso de reproducción" in nvr_text({"nvr": "sin_permiso"})


# ---- el clip del grabador se pide más tarde, hasta que lo entrega (15 dic) ----
# El dueño: «probá esperar, 2 minutos, luego 3 y así hasta que llegue fluido». Los grabadores no entregan lo que
# grabaron hace segundos (pedido a los 15 s: 10 a 23 %; lo de hace 5 minutos: 82 a 98 %). La alerta sale enseguida con
# el clip que arma la máquina y el del grabador, cuando llega, lo reemplaza.

def test_el_clip_del_grabador_se_pide_mas_tarde_hasta_que_lo_entrega(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, clock=1.0, listo=150.0, esperas="60,120,180,240")  # lo tiene a los 2,5 min
    info = m.alerta(30.0)
    assert m.rondas == [60.0, 120.0, 180.0]  # al minuto y a los 2 no lo tenía; a los 3, sí (y no se pide más)
    assert info["source"] == "nvr" and abs(info["offset_s"] - 11.0) <= 0.5 and m.bajadas == [0.0, 0.0, 0.0]
    # la alerta salió con el clip de la máquina (está en su carpeta) y el del grabador va aparte, para reemplazarlo
    assert (tmp_path / m.uuid / "clip.mp4").read_bytes() == b"clip de la maquina"
    assert (tmp_path / f"{m.uuid}-g" / "clip.mp4").stat().st_size > 1000
    st = m.w.status()
    assert st["nvr"] == "ok" and st["nvr_wait"] == "fluidos 1/1 · 1m 0/1 · 2m 0/1 · 3m 1/1"
    assert st["nvr_n"] == "1/0/0/2" and st["nvr_fail"] == "nada ×2" and len(st) <= 30
    # cada pedido sale cuando el tramo lleva terminado ese rato: el primero, al minuto (el clip se armó 2 s después
    # de terminado); los otros, un minuto después del anterior
    d = m.cola.esperas
    assert len(d) == 3 and all(abs(x - 58) < 3 for x in d), d


def test_de_fabrica_se_pide_al_minuto_y_despues_cada_vez_mas_tarde(monkeypatch):
    monkeypatch.delenv("VIGIA_NVR_ESPERAS", raising=False)
    assert grabador.waits() == (60.0, 120.0, 180.0, 240.0, 300.0, 420.0, 600.0)
    monkeypatch.setenv("VIGIA_NVR_ESPERAS", "15")  # (lo de antes del 15 dic: un solo pedido a los 15 s)
    assert grabador.waits() == (15.0,)
    monkeypatch.setenv("VIGIA_NVR_ESPERAS", "180; 60,60, 99999")
    assert grabador.waits() == (60.0, 180.0, 3600.0)
    for raro in ("un rato", ",", "-5,x"):
        monkeypatch.setenv("VIGIA_NVR_ESPERAS", raro)
        assert grabador.waits() in (grabador.WAITS, (0.0,)) and len(grabador.waits()) >= 1
    assert [grabador.wait_name(w) for w in (15, 60, 90, 420, 600)] == ["15s", "1m", "90s", "7m", "10m"]


def test_si_el_grabador_no_lo_entrega_nunca_queda_el_de_la_maquina_y_el_canal_descansa(tmp_path, monkeypatch):
    """Ancap «caja»: 0 de 1343. Ese canal no entrega grabación nunca: no se le abren transmisiones al grabador del
    cliente con cada alerta para nada."""
    m = Maquina(tmp_path, monkeypatch, mudo=True, hints=[0.0], esperas="60,120")
    for i in range(grabador.REST_AFTER):
        assert m.alerta(30.0 * (i + 1))["source"] == "buffer"
    assert m.rondas == [60.0, 120.0] * grabador.REST_AFTER  # cada alerta, toda la escalera
    st = m.w.status()
    assert st["nvr"] == "no_entrega" and st["nvr_wait"] == "fluidos 0/5 · 1m 0/5 · 2m 0/5" and len(st) <= 30
    from agent.oficina import nvr_text
    assert "no entrega la grabación de esta cámara" in nvr_text(st)
    antes = len(m.bajadas)
    assert m.alerta(200.0)["source"] == "buffer" and len(m.bajadas) == antes  # descansa: ni un pedido
    assert m.w._nvr_rest_until - worker_mod.time.monotonic() > grabador.REST_S - 5
    m.w._nvr_rest_until = 0.0  # pasó la media hora: se prueba con una alerta...
    assert m.alerta(230.0)["source"] == "buffer" and len(m.bajadas) == antes + 2
    # ...y como tampoco entregó, descansa de nuevo, el doble
    assert m.w._nvr_rest_until - worker_mod.time.monotonic() > 2 * grabador.REST_S - 5
    m.w._nvr_rest_until = 0.0
    m.mudo = False  # un día el canal empieza a grabar: vuelve solo, y se olvida de los descansos
    assert m.alerta(260.0)["source"] == "nvr" and m.w._nvr_rests == 0 and m.w.status()["nvr"] == "ok"


def test_una_camara_que_descansa_no_frena_a_las_demas_del_grabador(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, esperas="60")
    m.w._nvr_rest_until = worker_mod.time.monotonic() + 600  # (este canal no entrega)
    assert m.alerta(30.0)["source"] == "buffer" and m.bajadas == []
    assert grabador.recorder_of(m.w.hik).allowed()  # el grabador no está en pausa: es solo esta cámara
    assert m.w.status()["nvr"] == "no_entrega"


def test_el_grabador_adelantado_se_corrige_en_la_primera_alerta(tmp_path, monkeypatch):
    """El grabador del salón de la farmacia (5 min 12 s adelantado): sin correr entrega otro momento; con la hora de
    su reloj, lo recién grabado no lo tiene. Antes hacían falta varias alertas hasta que justo entregara una; ahora
    queda pedido así y a la espera siguiente llega."""
    m = Maquina(tmp_path, monkeypatch, clock=312.0, hints=[312.0], listo=100.0, esperas="60,120,180")
    m.ts = 400.0
    info = m.alerta(430.0)
    assert [round(b) for b in m.bajadas] == [0, 312, 312] and m.rondas == [60.0, 120.0] and m.preguntas == 1
    assert info["source"] == "nvr" and abs(info["offset_s"] - 10.0) <= 0.5
    st = m.w.status()
    assert st["nvr"] == "corregido" and abs(st["nvr_shift_s"] - 312) <= 1 and st["nvr_n"] == "1/1/0/1"
    info = m.alerta(460.0)  # la siguiente: al minuto todavía no lo tiene, a los 2 sí; ya sin bajar el equivocado
    assert info["source"] == "nvr" and [round(b) for b in m.bajadas[3:]] == [312, 312] and m.preguntas == 1


def test_un_grabador_atrasado_un_minuto_y_medio_entrega_otro_momento_al_esperar(tmp_path, monkeypatch):
    """Pidiéndolo a los 15 s, un grabador atrasado no entregaba nada (para él todavía no había pasado). Esperando
    minutos sí entrega: lo que ÉL fechó así, que es de un minuto y medio después. No se usa (la comparación lo ve) y se
    le pide con la hora de su reloj."""
    m = Maquina(tmp_path, monkeypatch, clock=-95.0, hints=[-95.0], listo=20.0, esperas="60,120,180")
    info = m.alerta(30.0)
    # al minuto, sin correr no lo tiene (para él es el futuro) y con su hora todavía no se prueba (lo recién grabado
    # casi nunca está: las pruebas de la consulta se guardan); a los 2 minutos entrega lo que ÉL fechó así (otro
    # momento) y con su hora coincide
    assert [round(b) for b in m.bajadas] == [0, 0, -95] and m.rondas == [60.0, 120.0]
    assert info["source"] == "nvr" and abs(info["offset_s"] - 10.0) <= 0.5
    assert m.w.status()["nvr"] == "corregido" and abs(m.w.status()["nvr_shift_s"] + 95) <= 1
    # sin poder leerle la hora: al minuto nada, a los 2 minutos entrega OTRO momento → queda el de la máquina
    grabador.reset()
    otra = Maquina(tmp_path / "b", monkeypatch, clock=-95.0, hints=[], listo=20.0, esperas="60,120,180")
    info = otra.alerta(30.0)
    assert info["source"] == "buffer" and otra.rondas == [60.0, 120.0] and otra.w.status()["nvr"] == "no_coincide"
    assert not (tmp_path / "b" / f"{otra.uuid}-g").exists()


def test_si_la_camara_se_cierra_o_el_grabador_queda_en_pausa_lo_pedido_se_deja(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, clock=1.0, listo=100.0, esperas="60,120")
    pendientes = []
    m.cola.submit = lambda delay, fn: pendientes.append(fn)  # (los pedidos quedan esperando su hora)
    m.alerta(30.0)
    assert len(pendientes) == 1 and m.bajadas == []
    m.w.stop()  # sacaron la cámara (o le cambiaron la conexión: es otra cámara nueva)
    pendientes.pop()()
    assert m.bajadas == [] and not pendientes and not (tmp_path / f"{m.uuid}-g").exists()
    # el grabador quedó en pausa (venía entregando otro momento) entre que se pidió y que tocaba bajarlo
    grabador.reset()
    otra = Maquina(tmp_path / "b", monkeypatch, clock=1.0, esperas="60")
    otra.cola.submit = lambda delay, fn: pendientes.append(fn)
    otra.alerta(30.0)
    rec = grabador.recorder_of(otra.w.hik)
    rec.off_until = worker_mod.time.monotonic() + 600
    pendientes.pop()()
    assert otra.bajadas == [] and rec.n_clips == 0 and "nvr_wait" not in otra.w.status()


def test_lo_pedido_para_despues_no_guarda_los_cuadros_del_buffer(tmp_path, monkeypatch):
    """Minutos esperando al grabador con los JPEG de cada clip en la memoria serían megas por alerta: se guarda solo
    la referencia para comparar (un byte por punto de la imagen chica)."""
    m = Maquina(tmp_path, monkeypatch, clock=1.0, esperas="60")
    trabajos = []
    ronda = m.w._recorder_round
    m.w._recorder_round = lambda job, k: (trabajos.append(job), ronda(job, k))[1]
    assert m.alerta(30.0)["source"] == "nvr"
    (job,) = trabajos
    assert isinstance(job.ref, cotejo.Reference) and job.ref.thumbs.dtype == np.uint8
    assert job.ref.thumbs.nbytes < 600_000 and not hasattr(job, "frames")
    assert job.alerts == [(m.uuid, job.alerts[0][1])] and job.waits == (60.0,)
    # y compara igual que con los cuadros
    frames = buffer_frames(40.0)
    clip = recorder_clip(tmp_path / "g.mp4", 40.0 - 1.5)
    a = cotejo.compare(frames, 100.0, clip, spots=[spot(40.0)])
    b = cotejo.compare(cotejo.reference(frames, 100.0), 0.0, clip, spots=[spot(40.0)])
    assert a == b and a.ok is True and abs(a.lag - 1.5) <= 0.3


def test_la_cola_de_pedidos_corre_cada_uno_a_su_hora_y_uno_que_falla_no_frena():
    cola = grabador.Later(workers=2, name="prueba")
    hechos, t0 = [], worker_mod.time.monotonic()
    listo = threading.Event()
    cola.submit(0.25, lambda: (hechos.append(("c", worker_mod.time.monotonic() - t0)), listo.set()))
    cola.submit(0.05, lambda: hechos.append(("a", worker_mod.time.monotonic() - t0)))
    cola.submit(0.10, lambda: 1 / 0)  # (un pedido que revienta)
    cola.submit(0.15, lambda: hechos.append(("b", worker_mod.time.monotonic() - t0)))
    assert cola.size() == 4
    assert listo.wait(5)
    assert [h[0] for h in hechos] == ["a", "b", "c"] and cola.size() == 0
    assert all(abs(t - w) < 0.2 for (_n, t), w in zip(hechos, (0.05, 0.15, 0.25)))
    assert all(t.daemon for t in threading.enumerate() if t.name.startswith("prueba"))  # no frenan el cierre


class Servidor:
    """El servidor, para la cola de envío: anota lo que le llega."""

    def __init__(self):
        self.llego = []
        self.caido = False

    def post_event(self, meta, snapshot):
        if self.caido:
            import httpx
            raise httpx.ConnectError("sin red")
        self.llego.append(("alerta", meta["uuid"]))

    def put_clip(self, uuid, path, source, offset=None, replace=False):
        self.llego.append(("clip", uuid, source, offset, replace, path.read_bytes()[:20]))


def test_el_clip_del_grabador_se_sube_despues_y_reemplaza_al_de_la_maquina(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, clock=1.0, listo=100.0, esperas="60,120")
    srv = Servidor()
    m.out.client = srv
    pendientes = []
    m.cola.submit = lambda delay, fn: pendientes.append(fn)
    m.alerta(30.0)
    u = m.uuid
    assert m.out.pending() == 1 and m.out.flush_once() == 1  # la alerta sale ya, con el clip de la máquina
    assert srv.llego == [("alerta", u), ("clip", u, "buffer", srv.llego[1][3], False, b"clip de la maquina")]
    assert abs(srv.llego[1][3] - 10.0) <= 0.5 and m.out.pending() == 0
    pendientes.pop(0)()  # al minuto: el grabador todavía no lo tiene
    assert len(pendientes) == 1 and m.out.pending() == 0 and m.out.flush_once() == 0
    pendientes.pop(0)()  # a los 2 minutos: llegó
    assert m.out.pending() == 1 and m.out.flush_once() == 1
    assert len(srv.llego) == 3 and srv.llego[2][:3] == ("clip", u, "nvr") and srv.llego[2][4] is True
    assert abs(srv.llego[2][3] - 11.0) <= 0.5 and srv.llego[2][5] != b"clip de la maquina"
    assert list(tmp_path.iterdir()) == []  # no queda nada en la cola


def test_el_reemplazo_espera_a_que_la_alerta_termine_de_subirse(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, clock=1.0, esperas="60")
    srv = Servidor()
    srv.caido = True  # sin internet: la alerta queda en la cola... y mientras tanto llega el clip del grabador
    m.out.client = srv
    assert m.alerta(30.0)["source"] == "nvr"
    import httpx
    with pytest.raises(httpx.ConnectError):
        m.out.flush_once()
    assert srv.llego == [] and m.out.pending() == 2
    srv.caido = False
    # (la carpeta del reemplazo es más vieja o más nueva que la de la alerta según cómo cayeron los archivos: igual
    # va primero la alerta con su clip, y recién después el del grabador)
    for _ in range(3):
        m.out.flush_once()
    assert [x[:3] for x in srv.llego] == [("alerta", m.uuid), ("clip", m.uuid, "buffer"), ("clip", m.uuid, "nvr")]
    assert [x[4] for x in srv.llego[1:]] == [False, True] and m.out.pending() == 0


def test_lo_que_quedo_a_medio_bajar_se_limpia_al_arrancar(tmp_path):
    a_medias = tmp_path / "abc123-g"
    a_medias.mkdir()
    (a_medias / "clip.mp4").write_bytes(b"medio clip")
    listo = tmp_path / "def456-g"
    listo.mkdir()
    (listo / "clip.mp4").write_bytes(b"clip entero")
    (listo / "clip.json").write_text('{"source": "nvr", "offset_s": 10.0}')
    (listo / "meta.json").write_text('{"uuid": "def456", "replace": true, "queued_at": 1}')
    out = worker_mod.Outbox(tmp_path, None)
    assert not a_medias.exists() and listo.exists() and out.pending() == 1  # el que estaba listo se sube igual
    srv = Servidor()
    out.client = srv
    assert out.flush_once() == 1 and srv.llego == [("clip", "def456", "nvr", 10.0, True, b"clip entero")]
    # cancelar uno que ya estaba listo para subir no lo borra; uno a medias, sí
    out.replacement_path("ghi789").write_bytes(b"x")
    out.replacement_cancel("ghi789")
    assert not (tmp_path / "ghi789-g").exists()
    out.replacement_path("jkl012").write_bytes(b"x")
    out.replacement_done("jkl012", "nvr", 3.0)
    out.replacement_cancel("jkl012")
    assert (tmp_path / "jkl012-g" / "meta.json").exists()


def test_sin_comparar_tambien_se_espera_al_grabador(tmp_path, monkeypatch):
    monkeypatch.setenv("VIGIA_COTEJO", "no")
    m = Maquina(tmp_path, monkeypatch, clock=1.0, listo=100.0, esperas="60,120")
    info = m.alerta(30.0)
    assert info["source"] == "nvr" and m.rondas == [60.0, 120.0] and m.bajadas == [0.0, 0.0]
    assert "nvr" not in m.w.status()  # (sin comparar no se informa nada del grabador)
    otra = Maquina(tmp_path / "b", monkeypatch, mudo=True, motivo="401 Unauthorized", esperas="60,120")
    assert otra.alerta(30.0)["source"] == "buffer" and otra.rondas == [60.0]  # rechazó la bajada: no se insiste


def test_si_el_pedido_sale_tarde_se_saltean_las_esperas_que_ya_pasaron(tmp_path, monkeypatch):
    """Con la cola de pedidos atrasada (los grabadores tardan en contestar), un pedido que sale tarde y no llega no se
    repite enseguida: sigue en la primera espera que todavía no pasó."""
    m = Maquina(tmp_path, monkeypatch, clock=1.0, mudo=True, esperas="60,120,180,240,300,420,600")
    m.tarde = 150.0  # cada pedido sale 2,5 minutos tarde
    assert m.alerta(30.0)["source"] == "buffer"
    # el del minuto salió a los 3,5 min: los de 2 y 3 min ya pasaron, sigue el de 4 (que sale a los 6,5: el de 7…)
    assert m.rondas == [60.0, 240.0, 420.0, 600.0]
    # (`nvr_wait` anota a qué espera salió de verdad cada pedido: 3,5 min, 6,5, 9,5 y 12,5)
    assert m.w.status()["nvr_wait"] == "fluidos 0/1 · 3m 0/1 · 5m 0/1 · 7m 0/1 · 10m 0/1"


def test_con_demasiados_pedidos_esperando_los_clips_nuevos_no_se_piden(tmp_path, monkeypatch):
    m = Maquina(tmp_path, monkeypatch, clock=1.0, esperas="60")
    m.cola.llena = True
    assert m.alerta(30.0)["source"] == "buffer" and m.rondas == [] and m.bajadas == []
    assert m.w.status()["nvr_wait"] == "fluidos 0/0 · sin pedir 1"
    m.cola.llena = False  # bajó la cola: se vuelve a pedir
    assert m.alerta(60.0)["source"] == "nvr" and m.rondas == [60.0]
    assert m.w.status()["nvr_wait"] == "fluidos 1/1 · 1m 1/1 · sin pedir 1"
    # la cola de verdad: llena con `MAX_PENDING` pedidos esperando
    cola = grabador.Later(workers=1, name="prueba-llena")
    monkeypatch.setattr(grabador, "MAX_PENDING", 3)
    for _ in range(2):
        cola.submit(3600, lambda: None)
    assert not cola.full() and cola.size() == 2
    cola.submit(3600, lambda: None)
    assert cola.full()


def test_un_tramo_cortado_es_todavia_no_y_se_vuelve_a_pedir(tmp_path, monkeypatch):
    """El grabador todavía no tiene todo el tramo y entrega el comienzo: no reemplaza a un clip entero (ni con la
    alerta afuera del video) ni cuenta como «otro momento»; se vuelve a pedir más tarde."""
    m = Maquina(tmp_path, monkeypatch, clock=1.0, esperas="60,120")
    full = m._download
    cortes = [8.0]  # segundos que entrega la primera vez (el tramo es de 16)

    def download(cam, start, end, path):
        if cortes:
            got = cortes.pop(0)
            return full(cam, start, start + timedelta(seconds=got), path)
        return full(cam, start, end, path)
    monkeypatch.setattr(worker_mod, "download_nvr_clip", download)
    info = m.alerta(30.0)
    assert info["source"] == "nvr" and m.rondas == [60.0, 120.0]
    st = m.w.status()
    assert st["nvr_n"] == "1/0/0/1" and "corto" in st["nvr_fail"] and st["nvr_wait"] == "fluidos 1/1 · 1m 0/1 · 2m 1/1"
    # en el último pedido alcanza con que se vea la alerta (en el segundo 10 del tramo)
    grabador.reset()
    m2 = Maquina(tmp_path / "b", monkeypatch, clock=1.0, esperas="60")
    full2, cortes2 = m2._download, [12.0]

    def download2(cam, start, end, path):
        if cortes2:
            return full2(cam, start, start + timedelta(seconds=cortes2.pop(0)), path)
        return full2(cam, start, end, path)
    monkeypatch.setattr(worker_mod, "download_nvr_clip", download2)
    assert m2.alerta(30.0)["source"] == "nvr" and not cortes2 and "nvr_fail" not in m2.w.status()


def test_lo_que_llego_y_no_coincide_se_juzga_una_sola_vez(tmp_path, monkeypatch):
    """Un clip entregado que no coincide y la prueba con su reloj que no llega: no se vuelve a pedir en la espera
    siguiente (sería juzgar el mismo clip otra vez, y un grabador quedaría en pausa por un solo clip)."""
    m = Maquina(tmp_path, monkeypatch, clock=40.0, hints=[0.0, 10800.0], esperas="60,120,180")
    assert m.alerta(80.0)["source"] == "buffer"  # (su reloj «dice» que está en hora, y con la otra cuenta no llega)
    assert [round(b) for b in m.bajadas] == [0, 10800] and m.rondas == [60.0] and m.w.status()["nvr_n"] == "0/1/0/1" and m.w.status()["nvr"] == "no_coincide"


def test_con_un_solo_pedido_a_los_15_s_no_descansa(tmp_path, monkeypatch):
    """`VIGIA_NVR_ESPERAS=15` (como antes del 15 dic): lo recién grabado casi nunca está, y que no lo entregue no
    hace descansar a la cámara."""
    m = Maquina(tmp_path, monkeypatch, clock=1.0, mudo=True, esperas="15")
    for i in range(8):
        assert m.alerta(30.0 + 40 * i)["source"] == "buffer"
    assert len(m.bajadas) == 8 and m.w.status().get("nvr") != "no_entrega"
