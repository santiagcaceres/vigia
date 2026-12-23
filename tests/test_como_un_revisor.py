"""Usar la app como un revisor (22 dic, el dueño: «quiero que uses la app y mires las alertas y cómo llega el video, como
si fueras una persona normal»). Lo que se encontró mirando alertas de verdad: los «1080p lite» de 960x1088 (Cristino) y
los clips del grabador de Mayorista se veían aplastados, los recuadros parpadeaban y, con la persona lejos, el esqueleto
le tapaba las manos."""

import shutil
import subprocess

import cv2
import numpy as np
import pytest

import agent.alerta_video as av
from core.imagen import frame_aspect, is_lite
from core.pose import draw as draw_pose


# ---------------------------------------------------------------- la forma de la imagen
def test_los_1080p_lite_se_reconocen_por_la_proporcion():
    for w, h in ((960, 1080), (960, 1088), (640, 720), (640, 724), (1280, 1440), (1280, 1446), (1920, 2160)):
        assert is_lite(w, h) and frame_aspect(np.zeros((h, w, 3), np.uint8)) == 2.0, (w, h)
    # las cámaras comunes, las de los clientes y las puestas de costado quedan como están
    for w, h in ((1280, 720), (640, 360), (640, 480), (704, 576), (704, 480), (352, 288), (960, 576), (960, 480),
                 (960, 544), (1080, 1920), (720, 1280), (480, 640), (576, 704), (1080, 1080), (0, 0)):
        assert not is_lite(w, h), (w, h)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="hace falta ffmpeg")
def test_el_clip_del_grabador_sale_con_su_forma(tmp_path, monkeypatch):
    """El video principal de un «lite» se guarda ya en 16:9 (el navegador y la app lo mostraban aplastado); los demás,
    igual que siempre."""
    monkeypatch.setenv("VIGIA_CLIPS_PLACA", "no")
    from core.clips import transcode_h264

    def size(path):
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                              "stream=width,height,sample_aspect_ratio", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, check=True).stdout.strip()
        return tuple(out.split(","))

    for name, wh, sar, want in (("lite", "960x1088", None, ("1280", "724", "1:1")),
                                ("declarado", "960x1080", "2", ("1280", "720", "1:1")),
                                ("comun", "1920x1080", None, ("1280", "720", "1:1")),
                                ("chico", "640x480", None, ("640", "480", "1:1")),
                                ("otra_forma", "704x576", "16/11", ("704", "576", "16:11"))):
        src, dst = tmp_path / f"{name}.mp4", tmp_path / f"{name}-h264.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=s={wh}:r=5:d=1",
                        *(["-vf", f"setsar={sar}"] if sar else []), "-pix_fmt", "yuv420p", str(src)], check=True)
        assert transcode_h264(src, dst), name
        assert size(dst) == want, name


# ---------------------------------------------------------------- los recuadros
def _rec(t, *people):
    return {"t": t, "w": 640, "h": 360, "bags": [], "people": [
        {"id": pid, "box": [x, 100, x + 40, 220], "kp": [[x + 20.0, 150.0, 0.9]] * 17} for pid, x in people]}


def _at(records, t):
    rec = av.rec_at(records, [r["t"] for r in records], t)
    return {p["id"]: p for p in (rec or {}).get("people") or []}


def test_los_recuadros_no_parpadean_y_siguen_a_la_persona():
    # la IA pierde a la persona 1 en el cuadro de 0,4 s y la vuelve a ver
    records = [_rec(0.0, (1, 100)), _rec(0.2, (1, 110)), _rec(0.4), _rec(0.6, (1, 130)), _rec(0.8, (1, 140))]
    assert not av.rec_near(records, [r["t"] for r in records], 0.4)["people"]  # (antes: se apagaba)
    assert _at(records, 0.4)[1]["box"][0] == pytest.approx(120)
    # entre dos cuadros analizados, el recuadro (y el esqueleto) va a donde estaría la persona
    p = _at(records, 0.1)[1]
    assert p["box"][0] == pytest.approx(105) and p["kp"][0][0] == pytest.approx(125)
    # todas las veces entre que apareció y se fue
    assert all(1 in _at(records, t) for t in np.arange(0.0, 0.8, 1 / 15))


def test_quien_se_fue_no_queda_dibujado_y_un_salto_no_se_une():
    records = [_rec(0.0, (1, 100)), _rec(0.2, (1, 100)), _rec(0.4), _rec(0.6), _rec(0.8)]
    assert 1 in _at(records, 0.5) and 1 not in _at(records, 0.6)  # hasta 0,35 s, como antes
    # el mismo número en la otra punta de la imagen: es otra persona, el recuadro no cruza el local
    far = [_rec(0.0, (1, 20)), _rec(0.2, (1, 560))]
    assert _at(far, 0.05)[1]["box"][0] == 20 and _at(far, 0.15)[1]["box"][0] == 560
    # más de 1,2 s sin verla: no se inventa dónde estuvo
    gap = [_rec(0.0, (1, 100))] + [_rec(i * 0.2) for i in range(1, 10)] + [_rec(2.0, (1, 120))]
    assert 1 not in _at(gap, 1.0)
    assert av.rec_at([], [], 1.0) is None


def test_a_una_persona_chica_el_esqueleto_no_le_tapa_las_manos():
    kp = np.array([[x, y, 0.9] for x, y in [(50, 20)] * 5 + [(40, 40), (60, 40), (36, 60), (64, 60), (38, 80), (62, 80),
                                                            (44, 80), (56, 80), (44, 110), (56, 110), (44, 140),
                                                            (56, 140)]], np.float32)
    full, fine = np.zeros((160, 1280, 3), np.uint8), np.zeros((160, 1280, 3), np.uint8)
    draw_pose(full, kp)
    draw_pose(fine, kp, fine=True)
    assert 0 < (fine.sum(axis=2) > 0).sum() < 0.45 * (full.sum(axis=2) > 0).sum()


# ---------------------------------------------------------------- «Acercar»
def _scene(x):
    raw = np.full((720, 1280, 3), 60, np.uint8)
    cv2.rectangle(raw, (x, 300), (x + 60, 500), (0, 180, 255), -1)  # la persona: 200 de 720 de alto
    return raw


def test_acercar_muestra_a_la_persona_ampliada_del_otro_lado():
    for x, side in ((200, "derecha"), (1000, "izquierda")):
        raw = _scene(x)
        view = cv2.resize(raw, (746, 420))
        assert av.Zoom().paste(view, raw, (x, 300, x + 60, 500), 5.0)
        half = view[34:240, 373:] if side == "derecha" else view[34:240, :373]
        body = (half[:, :, 2] > 200) & (half[:, :, 0] < 60)
        cols = np.flatnonzero(body.any(axis=0))
        # en la ventana la persona mide 35 de ancho: ampliada, más de una vez y media
        assert cols[-1] - cols[0] > 55, side
    # a quien ya se ve grande no se lo amplía (el recuadro taparía el local)
    view = np.zeros((420, 746, 3), np.uint8)
    assert not av.Zoom().paste(view, _scene(500), (400, 100, 700, 700), 5.0) and not view.any()


def test_acercar_sigue_a_la_persona_sin_temblar():
    z = av.Zoom()
    a = z.follow((100, 100, 140, 220), (640, 360), 1.0)
    b = z.follow((110, 100, 150, 220), (640, 360), 1.07)
    assert a[0] < b[0] < 130 / 640  # va de a poco
    assert z.follow((500, 100, 540, 220), (640, 360), 9.0)[0] == pytest.approx(520 / 640)  # (otro momento: directo)


def test_en_la_lista_el_tipo_entra_entero():
    from agent.oficina import TYPE_NAMES, TYPE_SHORT
    assert set(TYPE_SHORT) == set(TYPE_NAMES) and TYPE_SHORT["mano_ropa"] == "Mano en la ropa"
    assert all(len(v) <= 19 for v in TYPE_SHORT.values())
