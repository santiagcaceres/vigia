"""El clip de la alerta con todos los cuadros que mandó la cámara («fluido», agent/clip_fluido.py; 21 dic, el dueño: «si
tenés que hacer esperar 10 segundos, 15, 20… para que funcionen mejor los videos, más fluidos, y en caso de acoso que
se vean pixeladas las caras, hacelo»).

- La máquina guarda los últimos segundos del video tal como llegan (comprimidos: `video_av.AvCapture`, `ring_s`) y,
  cuando hay una alerta, arma el clip con todos esos cuadros en vez de los ~5 por segundo que analizó.
- En una cámara de identidad reservada (plan «Prevenir acoso») cada cuadro del clip fluido pasa por el detector y el
  filtro de caras antes de guardarse; si algo falla, queda el clip de siempre (ya tapado).
- Si no se puede (sin el tramo, ocupado, no decodifica), sale el clip de siempre, sin error.

Acá no hay placa: PyAV decodifica con el procesador. Las horas de llegada salen de un reloj de mentira (los archivos de
prueba se leen de golpe)."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("av")

import agent.worker as worker_mod
from agent import clip_fluido, video_av
from agent.worker import CameraWorker
from core import caras
from core.clips import clip_fps
from tests.test_gestos_agente import BBOX, FakePool, FakeTime, pose, provider
from tests.test_prevenir_acoso import FEET, INNER, PRIVATE, Tunable, decode, detail, make_worker, scaled
from tests.test_video_placa import rtsp_camera  # noqa: F401

W, H = 640, 240


def bar_video(tmp_path: Path, fps: int = 25, seconds: int = 8, gop: int | None = None, codec: str = "libx264") -> Path:
    """Un video en el que cada cuadro lleva una barra blanca en x = 2·i: mirando la imagen se sabe qué cuadro es."""
    out = tmp_path / f"barra_{codec}_{fps}_{gop}.mp4"
    extra = (["-x265-params", f"keyint={gop or fps}:min-keyint={gop or fps}:bframes=0:log-level=error"]
             if codec == "libx265" else ["-g", str(gop or fps), "-bf", "0", "-sc_threshold", "0"])
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-video_size", f"{W}x{H}", "-framerate", str(fps), "-i", "pipe:0", "-c:v", codec, *extra,
                          "-crf", "18", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for i in range(fps * seconds):
        img = np.full((H, W, 3), 40, np.uint8)
        img[:, 2 * i:2 * i + 6] = 255
        p.stdin.write(img.tobytes())
    p.stdin.close()
    assert p.wait(60) == 0
    return out


def noise_video(tmp_path: Path, fps: int = 25, seconds: int = 6, size=(200, 420)) -> Path:
    """Puro ruido (lo tapado se nota porque ahí el ruido desaparece), del tamaño de las pruebas del filtro de caras."""
    out = tmp_path / f"ruido_{fps}.mp4"
    w, h = size
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-video_size", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0", "-c:v", "libx264", "-g",
                          str(fps), "-bf", "0", "-qp", "8", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    rng = np.random.default_rng(5)
    for _ in range(fps * seconds):
        p.stdin.write(rng.integers(0, 255, (h, w, 3), dtype=np.uint8).tobytes())
    p.stdin.close()
    assert p.wait(60) == 0
    return out


def which(img) -> int:
    """Qué cuadro del video de la barra es esta imagen."""
    cols = img.astype(np.float32).mean(axis=(0, 2))
    xs = np.flatnonzero(cols > 150)
    return round(float(xs.mean() - 2.5) / 2) if len(xs) else -1


@pytest.fixture
def clock(monkeypatch):
    c = FakeTime()
    monkeypatch.setattr(video_av, "time", c)
    return c


def read(cap, clock, fps: float, n: int = 10 ** 6) -> int:
    """Lee el video «en vivo»: el reloj avanza un cuadro por cada uno que llega."""
    got = 0
    while got < n:
        clock.t += 1.0 / fps
        if not cap.grab():
            break
        got += 1
    return got


def open_cap(src, ring_s=20.0):
    cap = video_av.AvCapture(str(src), [], use_gpu=False, ring_s=ring_s)
    assert cap.isOpened()
    return cap


# ----------------------------------------------------------------------------------- lo que guarda de cada cámara
def test_guarda_los_ultimos_segundos_tal_como_llegan(tmp_path, clock, monkeypatch):
    src = bar_video(tmp_path, fps=25, seconds=8, gop=25)
    cap = open_cap(src, ring_s=3.0)
    assert read(cap, clock, 25) == 200
    gops = cap._gops
    assert all(g.packets[0][1].is_keyframe for g in gops)
    # cubre los últimos 3 s (arrancando en un cuadro clave: hasta un grupo de más) y no todo el video
    assert 3.0 <= clock.t - gops[0].t <= 4.1
    assert cap.ring_bytes == sum(p.size for g in gops for _t, p in g.packets) > 0
    # sin pedirlo no guarda nada (los demás usos de AvCapture quedan como estaban)
    plain = video_av.AvCapture(str(src), [], use_gpu=False)
    assert read(plain, clock, 25) == 200 and not plain._gops and plain.cut(clock.t - 2, clock.t - 1) is None
    # y nunca pasa del tope de memoria: se queda con menos segundos
    monkeypatch.setattr(video_av, "RING_MAX_BYTES", cap.ring_bytes // 3)
    small = open_cap(src, ring_s=3.0)
    read(small, clock, 25)
    assert 0 < small.ring_bytes <= cap.ring_bytes // 3 and small._gops[0].packets[0][1].is_keyframe


def test_un_video_sin_cuadros_clave_no_llena_la_memoria(tmp_path, clock, monkeypatch):
    src = bar_video(tmp_path, fps=25, seconds=8, gop=400)  # (un solo cuadro clave: «códec inteligente»)
    monkeypatch.setattr(video_av, "RING_MAX_BYTES", 6000)
    cap = open_cap(src, ring_s=3.0)
    read(cap, clock, 25)
    assert cap.ring_bytes <= 6000 and cap.cut(clock.t - 2, clock.t - 1) is None  # (no hay de dónde arrancar)


def test_el_tramo_sale_desde_el_cuadro_clave_anterior_o_no_sale(tmp_path, clock, monkeypatch):
    cap = open_cap(bar_video(tmp_path, fps=25, seconds=8, gop=25), ring_s=5.0)
    read(cap, clock, 25)
    now = clock.t
    cut = cap.cut(now - 2.5, now - 0.5)
    assert cut is not None and cut.codec == "h264" and cut.size > 0
    assert cut.packets[0][1].is_keyframe and now - 3.5 < cut.packets[0][0] <= now - 2.5
    assert now - 0.6 <= cut.packets[-1][0] <= now  # (hasta el final del tramo, con un margen)
    assert cap.cut(now - 9, now - 7) is None  # eso ya no está guardado
    assert cap.cut(now - 1, now + 3) is None  # y esto todavía no llegó
    # con la conexión ya cerrada (la cámara se detuvo con un clip abierto) lo guardado sigue sirviendo
    cap.release()
    again = cap.cut(now - 2.5, now - 0.5)
    assert again is not None and len(clip_fluido.build(again, 0.0, lambda img: img)) >= 20
    monkeypatch.setattr(video_av, "CUT_LEAD_MAX_S", 0.2)
    assert cap.cut(now - 2.5, now - 0.5) is None  # el cuadro clave queda muy atrás: no vale la pena


# ----------------------------------------------------------------------------------------------- el clip fluido
@pytest.mark.parametrize(("codec", "fps", "step"), [("libx264", 25, 2), ("libx265", 12, 1), ("libx264", 15, 1),
                                                    ("libx264", 30, 2)])
def test_el_clip_fluido_lleva_todos_los_cuadros_de_la_camara(tmp_path, clock, codec, fps, step):
    """De una cámara de 12 o 15 cuadros por segundo, todos; de una de 25 o 30, uno de cada dos (tope 15). Cada cuadro
    con su hora, en el reloj del análisis."""
    cap = open_cap(bar_video(tmp_path, fps=fps, seconds=8, gop=fps, codec=codec))
    read(cap, clock, fps)
    now = clock.t
    cut = cap.cut(now - 4.3, now - 1.3)  # (arranca en el medio de un grupo: lo anterior se decodifica y se tira)
    frames = clip_fluido.build(cut, 500.0, lambda img: img)
    ids = [which(decode(jpg)) for _t, jpg in frames]
    ts = [t for t, _jpg in frames]
    assert all(b - a == step for a, b in zip(ids, ids[1:])), ids  # ninguno salteado ni repetido
    assert abs(len(frames) - (3.0 + 2 * clip_fluido.EDGE_S) * fps / step) <= 2  # (el tramo y un margen)
    gaps = np.diff(ts)
    assert np.allclose(gaps, step / fps, atol=2e-3)  # parejos, al ritmo de la cámara
    assert now + 500 - 4.3 - 0.3 <= ts[0] <= now + 500 - 4.3 + 0.1 and abs(ts[-1] - (now + 500 - 1.3)) <= 0.3
    # cada cuadro es el que llegó a esa hora (el cuadro i del video llegó en i/fps desde que se abrió)
    t_open = now - (8 * fps) / fps
    assert all(abs((t - 500 - t_open) * fps - i) <= 1.01 for t, i in zip(ts, ids))
    assert clip_fps(frames) == min(15, -(-fps // step))  # y el MP4 queda a esos cuadros por segundo


def test_los_cuadros_que_llegaron_de_golpe_quedan_parejos(tmp_path, clock):
    """La red entrega el video a los tirones (4 cuadros juntos cada 0,32 s): el clip igual sale parejo, con la hora del
    video puesta en hora con la llegada."""
    cap = open_cap(bar_video(tmp_path, fps=12, seconds=8, gop=12))
    n = 0
    while True:
        if n % 4 == 0:
            clock.t += 4 / 12
        if not cap.grab():
            break
        n += 1
    now = clock.t
    frames = clip_fluido.build(cap.cut(now - 4, now - 1), 0.0, lambda img: img)
    ids = [which(decode(jpg)) for _t, jpg in frames]
    assert all(b - a == 1 for a, b in zip(ids, ids[1:]))
    assert np.allclose(np.diff([t for t, _j in frames]), 1 / 12, atol=2e-3)


def test_sin_hora_del_video_usa_la_de_llegada(tmp_path, clock):
    cap = open_cap(bar_video(tmp_path, fps=12, seconds=6, gop=12))
    read(cap, clock, 12)
    now = clock.t
    cut = cap.cut(now - 3, now - 1)
    # (un video cuya hora salta: se separa de la de llegada más de lo tolerable)
    cut.packets = [(t + (5.0 if k > len(cut.packets) // 2 else 0.0), p) for k, (t, p) in enumerate(cut.packets)]
    cut.end += 5.0
    frames = clip_fluido.build(cut, 0.0, lambda img: img)
    ts = [t for t, _j in frames]
    assert len(frames) >= 20 and max(np.diff(ts)) > 4.9  # (queda el salto: son las horas de llegada)


def test_cuando_no_se_puede_queda_el_clip_de_siempre(tmp_path, clock, monkeypatch):
    cap = open_cap(bar_video(tmp_path, fps=25, seconds=6, gop=25))
    read(cap, clock, 25)
    now = clock.t
    cut = cap.cut(now - 3, now - 1)
    usual = [(now - 3 + 0.2 * k, b"x") for k in range(11)]  # lo que analizó la máquina: 5 por segundo
    frames, why = clip_fluido.frames_for(cut, 0.0, usual, lambda img: img)
    assert why == "" and len(frames) == pytest.approx(31, abs=2)  # (2 s y el margen, a 12,5)
    assert clip_fluido.frames_for(None, 0.0, usual, lambda img: img) == (None, "sin tramo")
    assert clip_fluido.frames_for(cut, 0.0, usual[:1], lambda img: img) == (None, "clip vacío")
    # no cubre el clip de siempre (le falta el final): no se usa
    late = [(t + 2.0, j) for t, j in usual]
    assert clip_fluido.frames_for(cut, 0.0, late, lambda img: img) == (None, "tramo incompleto")
    # una cámara que manda lo mismo que se analiza: no cambia nada
    dense = [(now - 3 + 0.08 * k, b"x") for k in range(26)]
    assert clip_fluido.frames_for(cut, 0.0, dense, lambda img: img) == (None, "sin más cuadros")
    # el video no se puede decodificar
    broken = video_av.Cut("no-existe", None, cut.packets, cut.start, cut.end)
    assert clip_fluido.frames_for(broken, 0.0, usual, lambda img: img) == (None, "sin decodificador para no-existe")
    # cualquier otro error: tampoco sale, y no se propaga
    def boom(img):
        raise RuntimeError("x")
    assert clip_fluido.frames_for(cut, 0.0, usual, boom) == (None, "error (RuntimeError)")
    # ya se están armando otros: no se hace cola
    for _ in range(clip_fluido.SLOTS):
        assert clip_fluido._slots.acquire(blocking=False)
    try:
        assert clip_fluido.frames_for(cut, 0.0, usual, lambda img: img) == (None, "ocupado")
    finally:
        for _ in range(clip_fluido.SLOTS):
            clip_fluido._slots.release()
    assert clip_fluido.frames_for(cut, 0.0, usual, lambda img: img)[1] == ""  # (y después sí)
    # apagado: no se guarda nada del video
    monkeypatch.setenv("VIGIA_CLIP_FLUIDO", "no")
    assert clip_fluido.ring_seconds(16) == 0.0
    monkeypatch.delenv("VIGIA_CLIP_FLUIDO")
    assert clip_fluido.ring_seconds(16) == 20.0 and clip_fluido.ring_seconds(180) == 60.0


# ------------------------------------------------------------------------------------------ identidad reservada
def test_tapa_tambien_los_cuadros_anteriores_a_que_el_detector_vea_a_la_persona():
    """En un video ya grabado se conoce lo que sigue: la cara se tapa también en los cuadros de antes del primero en
    que el detector vio a esa persona (hasta 2 s) y, como en vivo, en los de después de que la dejó de ver."""
    box = ((40.0, 50.0, 160.0, 400.0), None)
    seen = [(0.1 * k, [box] if 30 <= k < 40 else []) for k in range(70)]
    heads = caras.two_sided(seen)
    n = [len(h) for h in heads]
    assert n[:10] == [0] * 10 and all(n[10:60]) and n[61:] == [0] * 9  # de 2 s antes a 2 s después
    assert all(len(h) == 1 for h in heads[30:40])  # (con la persona a la vista, una sola vez)
    # lejos del momento en que se la ve, el recuadro va más grande (se pudo mover)
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    assert area(heads[12][0]) > area(heads[28][0]) > area(heads[35][0]) < area(heads[45][0]) < area(heads[58][0])


class Seen:
    """El detector de la cámara en el clip: anota con qué confianza se le pidió y ve a la persona desde el cuadro `k`."""

    tunable, conf = True, 0.35

    def __init__(self, since: int = 0):
        self.asked, self.since = [], since

    def detect(self, frame, conf=None, far=False):
        self.asked.append(conf)
        return Tunable.detect(Tunable(), frame, conf) if len(self.asked) > self.since else []


class ManyPose:
    def estimate(self, frame, bbox):
        return pose() if bbox[0] < 100 else None

    def estimate_many(self, frame, boxes):
        return [self.estimate(frame, b) for b in boxes]


def test_en_identidad_reservada_cada_cuadro_del_clip_pasa_por_el_filtro(tmp_path, clock):
    cap = open_cap(noise_video(tmp_path, fps=25, seconds=6))
    read(cap, clock, 25)
    now = clock.t
    cut = cap.cut(now - 4, now - 1)
    det = Seen(since=6)  # (el detector tarda 6 cuadros en ver a la persona: igual sale tapada desde el primero)
    frames = clip_fluido.build(cut, 0.0, lambda img: img, people=lambda img: caras.find_people(img, det, ManyPose()))
    assert len(frames) == pytest.approx(44, abs=2)
    assert len(det.asked) == len(frames) and set(det.asked) == {caras.BLUR_CONF}  # todos, y con menos confianza
    for _t, jpg in frames:
        img = decode(jpg)
        assert detail(img, INNER) < 25 < 45 < detail(img, FEET)  # la cara tapada, el resto como llegó
    # sin el filtro (una cámara común) la cara está: la prueba mira donde corresponde
    plain = clip_fluido.build(cut, 0.0, lambda img: img)
    assert detail(decode(plain[5][1]), INNER) > 45
    # si el detector falla en un cuadro, no hay clip fluido (queda el de siempre, que ya salió tapado)
    def broken(img):
        raise RuntimeError("placa")
    usual = [(now - 4 + 0.2 * k, b"x") for k in range(16)]
    assert clip_fluido.frames_for(cut, 0.0, usual, lambda img: img, people=broken) == (None, "error (RuntimeError)")


# ------------------------------------------------------------------------------------------------- en la máquina
class Paced(video_av.AvCapture):
    """Un archivo leído «en vivo»: cada cuadro llega 1/25 s después del anterior en el reloj de mentira."""

    def __init__(self, src, clock, ring_s):
        self.clock = clock
        super().__init__(str(src), [], use_gpu=False, ring_s=ring_s)

    def grab(self):
        self.clock.t += 0.04
        return super().grab()


def run_camera(tmp_path, monkeypatch, analysis, seconds=6, ring=True, **extra):
    clock = FakeTime()
    monkeypatch.setattr(worker_mod, "time", clock)
    monkeypatch.setattr(video_av, "time", clock)
    provider(monkeypatch, ManyPose())
    w = make_worker(tmp_path / "cola", analysis, None, **extra)
    cap = Paced(noise_video(tmp_path, fps=25, seconds=seconds), clock,
                clip_fluido.ring_seconds(w.clip_max) if ring else 0.0)
    w._read_loop(cap)
    jobs = [(fn, args) for fn, args in w.clip_pool.jobs if fn == w._make_clip]
    assert len(jobs) == 1
    written = []
    real = worker_mod.write_mp4
    monkeypatch.setattr(worker_mod, "write_mp4", lambda frames, out: written.append(frames) or real(frames, out))
    jobs[0][0](*jobs[0][1])
    clip = jobs[0][1][0]
    meta = [json.loads(p.read_text()) for p in sorted((tmp_path / "cola").glob("*/meta.json"))]
    return w, clip, written[-1], meta


COMMON = {k: v for k, v in PRIVATE.items() if k != "privacy"}


def test_la_alerta_de_una_camara_comun_sale_con_el_clip_fluido(tmp_path, monkeypatch, caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="vigia"):
        w, clip, frames, meta = run_camera(tmp_path, monkeypatch, COMMON)
    assert not w.analyzer.private
    # 12,5 cuadros por segundo en vez de los 5 que se analizaron, del mismo tramo
    assert len(frames) >= 2.2 * len(clip.frames) and clip_fps(frames) == 13 and clip_fps(clip.frames) == 5
    assert abs(frames[0][0] - clip.frames[0][0]) <= 0.3 and abs(frames[-1][0] - clip.frames[-1][0]) <= 0.3
    assert w.status()["clip_fluid"] == "fluidos 1/1" and "clip fluido:" in caplog.text
    # sin tapar nada (el filtro es solo de las cámaras de identidad reservada) y al ancho de siempre
    img = decode(frames[3][1])
    assert img.shape[:2] == decode(clip.frames[0][1]).shape[:2] and detail(img, scaled(INNER, img)) > 45
    # el MP4 quedó en la cola, con el segundo de la alerta, y dura lo mismo que el tramo
    out = w.outbox.clip_path(clip.uuid)
    v = cv2.VideoCapture(str(out))
    assert v.get(cv2.CAP_PROP_FPS) == pytest.approx(13, abs=0.1)
    assert v.get(cv2.CAP_PROP_FRAME_COUNT) / 13 == pytest.approx(frames[-1][0] - frames[0][0], abs=0.25)
    done = json.loads((out.parent / "clip.json").read_text()) if (out.parent / "clip.json").exists() else None
    assert done is None or done.get("source") == "buffer"


def test_la_alerta_de_identidad_reservada_sale_fluida_y_con_las_caras_tapadas(tmp_path, monkeypatch):
    w, clip, frames, meta = run_camera(tmp_path, monkeypatch, PRIVATE, private=True)
    assert w.analyzer.private and meta and all(m.get("faces") is True for m in meta)
    assert len(frames) >= 2.2 * len(clip.frames) and w.status()["clip_fluid"] == "fluidos 1/1"
    for _t, jpg in frames:  # todos los cuadros, no solo los que se analizaron en vivo
        img = decode(jpg)
        assert detail(img, scaled(INNER, img)) < 25 < 40 < detail(img, scaled(FEET, img))
    # el detector miró cada cuadro del clip con la confianza del filtro
    det = getattr(w.analyzer.detector, "base", w.analyzer.detector)
    assert det.asked.count(caras.BLUR_CONF) >= len(frames) + len(clip.frames)  # (en vivo y en el clip)


def test_si_el_filtro_falla_al_armar_el_fluido_queda_el_clip_ya_tapado(tmp_path, monkeypatch):
    real = caras.find_people
    calls = []

    def flaky(img, det, pose=None, group=8):
        calls.append(1)
        if len(calls) == 20:
            raise RuntimeError("la placa no contestó")
        return real(img, det, pose, group)

    monkeypatch.setattr(worker_mod.caras, "find_people", flaky)
    w, clip, frames, _meta = run_camera(tmp_path, monkeypatch, PRIVATE, private=True)
    assert frames is clip.frames and w.status()["clip_fluid"] == "fluidos 0/1 · error (RuntimeError) ×1"
    for _t, jpg in frames:
        img = decode(jpg)
        assert detail(img, scaled(INNER, img)) < 25


def test_el_clip_de_una_alerta_tapada_sigue_tapado_aunque_le_saquen_el_plan(tmp_path, monkeypatch):
    """La alerta salió de una cámara de identidad reservada y, antes de cerrarse su clip, a la cámara le sacan el plan:
    el clip fluido igual pasa por el filtro (de ese rato no puede salir nada sin tapar)."""
    clock = FakeTime()
    monkeypatch.setattr(worker_mod, "time", clock)
    monkeypatch.setattr(video_av, "time", clock)
    provider(monkeypatch, ManyPose())
    w = make_worker(tmp_path / "cola", PRIVATE, None, private=True)
    w._private_clips.add("a1")
    w.analyzer.set_privacy(False)
    w._finish_clips([worker_mod.ClipReady("a1", [(1.0, b"x"), (2.0, b"x")], 1.0, 2.0)])
    (_fn, args), = w.clip_pool.jobs
    assert args[4] is True and not w._private_clips  # (private)


def test_sin_el_tramo_guardado_sale_el_clip_de_siempre(tmp_path, monkeypatch):
    # una cámara de la que no se guarda el video (no se lee con PyAV, o está apagado): como siempre, y ni se cuenta
    w, clip, frames, _meta = run_camera(tmp_path / "a", monkeypatch, COMMON, ring=False)
    assert frames is clip.frames and "clip_fluid" not in w.status()
    assert w.outbox.clip_path(clip.uuid).stat().st_size > 0
    # lo guardado no cubre el clip (acá: el cuadro clave anterior queda demasiado atrás): como siempre, y se anota
    monkeypatch.setattr(video_av, "CUT_LEAD_MAX_S", -1.0)
    w, clip, frames, _meta = run_camera(tmp_path / "b", monkeypatch, COMMON)
    assert frames is clip.frames and w.status()["clip_fluid"] == "fluidos 0/1 · sin tramo ×1"


def test_el_clip_usa_el_reloj_de_la_conexion_en_que_se_corto(tmp_path, monkeypatch):
    """La cámara se reconecta entre que se cierra el clip y que se arma: las horas del fluido salen del reloj de la
    conexión en que se cortó el tramo, no del de la nueva."""
    clock = FakeTime()
    monkeypatch.setattr(worker_mod, "time", clock)
    monkeypatch.setattr(video_av, "time", clock)
    provider(monkeypatch, ManyPose())
    w = make_worker(tmp_path / "cola", COMMON, None)
    w._read_loop(Paced(noise_video(tmp_path, fps=25, seconds=6), clock, 7.0))
    (fn, args), = [(fn, a) for fn, a in w.clip_pool.jobs if fn == w._make_clip]
    clip, cut = args[0], args[3]
    assert cut.offset == w._ring_off
    w._ring_off += 500.0  # (otra conexión)
    frames = w._fluid_frames(clip, cut, False)
    assert frames is not clip.frames and abs(frames[0][0] - clip.frames[0][0]) <= 0.3


def test_solo_metricas_no_guarda_el_video(tmp_path, monkeypatch):
    monkeypatch.setenv("VIGIA_VIDEO_PLACA", "proceso")
    monkeypatch.setattr(video_av, "available", lambda: (True, ""))
    asked = []

    class Fake:
        gpu, why = False, ""

        def __init__(self, url, args, threads=1, ring_s=0.0):
            asked.append(ring_s)

        def isOpened(self):
            return True

    monkeypatch.setattr(video_av, "AvCapture", Fake)
    for metrics_only, want in ((False, 7.0), (True, 0.0)):
        w = make_worker(tmp_path / str(metrics_only), COMMON, None, metrics_only=metrics_only)
        assert w._open_av("rtsp://x/1") is not None and asked[-1] == want


# ----------------------------------------------------------------------- de punta a punta, con una cámara por RTSP
class Standing:
    """Siempre la misma persona, parada en la zona restringida."""

    def detect(self, frame, *a, **k):
        h, w = frame.shape[:2]
        return [caras_detection((0.3 * w, 0.2 * h, 0.5 * w, 0.95 * h))]


def caras_detection(box):
    from core.detectors import Detection
    return Detection(box, "persona", 0.9)


def test_de_punta_a_punta_con_una_camara_rtsp(tmp_path, rtsp_camera, monkeypatch):  # noqa: F811
    """La cámara simulada manda 12 cuadros por segundo; la máquina analiza 5. El clip de la alerta sale a 12."""
    monkeypatch.setenv("VIGIA_VIDEO_PLACA", "proceso")
    monkeypatch.setattr(video_av, "available", lambda: (True, ""))
    monkeypatch.setattr(video_av, "USE_GPU", False)
    from concurrent.futures import ThreadPoolExecutor
    cfg = {"id": 7, "name": "Puerta", "process_fps": 5, "analysis": COMMON,
           "connection": {"brand": "hikvision", "host": "127.0.0.1", "rtsp_port": rtsp_camera, "username": "vigia",
                          "password": "x", "channel": 3}}
    pool = ThreadPoolExecutor(2)
    w = CameraWorker(cfg, Standing(), None, worker_mod.Outbox(tmp_path / "cola", None), None, pool,
                     {"clip_pre_seconds": 2, "clip_post_seconds": 2, "clip_max_seconds": 4})
    written = []
    real = worker_mod.write_mp4
    monkeypatch.setattr(worker_mod, "write_mp4", lambda frames, out: written.append(frames) or real(frames, out))
    t = threading.Thread(target=w.run, daemon=True)
    t.start()
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline and not written:
        time.sleep(0.2)
    st = w.status()
    w._stop.set()
    t.join(20)
    pool.shutdown(wait=True)
    assert written, st
    frames = written[0]
    assert st.get("clip_fluid", "").startswith("fluidos 1/1"), st
    assert 11 <= clip_fps(frames) <= 13 and len(frames) >= 30
    gaps = np.diff([ts for ts, _j in frames])
    assert np.median(gaps) == pytest.approx(1 / 12, abs=0.01) and gaps.max() < 0.3  # sin huecos
    clips = list((tmp_path / "cola").glob("*/clip.mp4"))
    assert clips and cv2.VideoCapture(str(clips[0])).get(cv2.CAP_PROP_FPS) == pytest.approx(clip_fps(frames), abs=0.1)
