"""«Identidad reservada» (12 dic, el dueño: «un apartado "filtro de cara"… en vivo, en otra sección, en tiempo real al
video que nos llega por RTSP»): las cámaras se ven con las caras tapadas por la IA de la app, y la imagen sin tapar
nunca llega a la pantalla."""

import os
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core import caras
from core.detectors import Detection

ROOT = Path(__file__).resolve().parents[1]
PHOTO = os.getenv("VIGIA_TEST_FOTO")  # bus.jpg de Ultralytics (personas de verdad)


def _kp(points: dict[int, tuple[float, float]], conf: float = 0.9) -> np.ndarray:
    kp = np.zeros((17, 3), np.float32)
    for i, (x, y) in points.items():
        kp[i] = (x, y, conf)
    return kp


# una persona parada de 300 px de alto, mirando a la cámara: cabeza arriba, hombros a 60 px
BBOX = (200.0, 100.0, 300.0, 400.0)
FACE = {0: (250, 135), 1: (244, 130), 2: (256, 130), 3: (236, 133), 4: (264, 133), 5: (225, 165), 6: (275, 165)}


def _detail(h: int = 480, w: int = 640, seed: int = 3) -> np.ndarray:
    """Una imagen con mucho detalle (ruido): un borroso se nota en la varianza del laplaciano."""
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _sharp(img: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


# ---------------------------------------------------------------- dónde está la cabeza
def test_cabeza_con_la_cara_a_la_vista():
    box, how = caras.head_box(_kp(FACE), BBOX)
    assert how == "cara"
    x1, y1, x2, y2 = box
    for x, y in FACE.values():  # la nariz, los ojos y las orejas quedan adentro (y los hombros, abajo)
        if y < 160:
            assert x1 < x < x2 and y1 < y < y2
    assert y2 < 175 and y1 < 110  # no baja al pecho y llega arriba de la frente
    assert 40 <= x2 - x1 <= 80  # del tamaño de una cabeza (los hombros miden 50)


def test_cabeza_de_espaldas_va_arriba_de_los_hombros():
    box, how = caras.head_box(_kp({5: (225, 165), 6: (275, 165)}), BBOX)
    assert how == "espalda"
    x1, y1, x2, y2 = box
    assert x1 < 250 < x2 and y2 <= 175 and y1 < 130


def test_sin_postura_tapa_la_parte_de_arriba_del_recuadro():
    box, how = caras.head_box(None, BBOX)
    assert how == "recuadro"
    x1, y1, x2, y2 = box
    assert y1 <= 100 and 150 < y2 < 180 and x1 >= 200 and x2 <= 300  # parada: el séptimo de arriba
    sentada = (200.0, 100.0, 360.0, 300.0)  # (medio cuerpo, como en un auto: la cabeza ocupa más)
    _b, how = caras.head_box(None, sentada)
    assert how == "recuadro" and _b[3] - 100 > 0.3 * 200
    # puntos de la cara poco seguros (confianza baja): se usa el recuadro
    assert caras.head_box(_kp(FACE, conf=0.1), BBOX)[1] == "recuadro"


# ---------------------------------------------------------------- el borroso
def test_tapa_la_cabeza_y_nada_mas():
    img = _detail()
    out, n = caras.FaceFilter().apply(img, [(BBOX, _kp(FACE))], 0.0)
    assert n == 1 and out is not img
    box, _ = caras.head_box(_kp(FACE), BBOX)
    x1, y1, x2, y2 = (round(v) for v in box)
    head = (slice(y1 + 2, y2 - 2), slice(x1 + 2, x2 - 2))
    assert _sharp(out[head]) < 0.02 * _sharp(img[head])  # sin detalle: no queda nada de la cara
    mask = np.ones(img.shape[:2], bool)
    mask[max(0, y1 - 1):y2 + 1, max(0, x1 - 1):x2 + 1] = False
    assert np.array_equal(out[mask], img[mask])  # el resto de la imagen, intacto
    assert np.array_equal(img, _detail())  # (y el cuadro de entrada no se toca)


def test_el_borroso_no_se_puede_revertir():
    """Dos caras distintas quedan casi iguales: no queda información de cuál era."""
    a, b = _detail(seed=1), _detail(seed=2)
    fa, _ = caras.FaceFilter().apply(a, [(BBOX, _kp(FACE))], 0.0)
    fb, _ = caras.FaceFilter().apply(b, [(BBOX, _kp(FACE))], 0.0)
    box, _ = caras.head_box(_kp(FACE), BBOX)
    x1, y1, x2, y2 = (round(v) for v in box)
    raw = np.abs(a[y1:y2, x1:x2].astype(int) - b[y1:y2, x1:x2]).mean()
    blurred = np.abs(fa[y1 + 3:y2 - 3, x1 + 3:x2 - 3].astype(int) - fb[y1 + 3:y2 - 3, x1 + 3:x2 - 3]).mean()
    assert raw > 70 and blurred < 0.15 * raw


def test_una_cara_que_se_deja_de_ver_se_sigue_tapando_un_rato():
    f = caras.FaceFilter(keep_s=1.0)
    img = _detail()
    f.apply(img, [(BBOX, _kp(FACE))], 10.0)
    box, _ = caras.head_box(_kp(FACE), BBOX)
    x1, y1, x2, y2 = (round(v) for v in box)
    head = (slice(y1 + 2, y2 - 2), slice(x1 + 2, x2 - 2))
    out, n = f.apply(img, [], 10.4)  # el detector no la vio en este cuadro: igual se tapa (un poco más grande)
    assert n == 1 and _sharp(out[head]) < 0.05 * _sharp(img[head])
    grown = f.heads([], 10.8)[0]
    assert grown[2] - grown[0] > x2 - x1  # crece: la persona se pudo mover
    out, n = f.apply(img, [], 11.5)  # pasado el rato, ya no (no quedan manchas fijas en la imagen)
    assert n == 0 and np.array_equal(out, img)
    # si la persona sigue a la vista, no se tapa dos veces (la cabeza de ahora alcanza)
    f.apply(img, [(BBOX, _kp(FACE))], 20.0)
    assert len(f.heads([(BBOX, _kp(FACE))], 20.2)) == 1


def test_recuadros_raros_no_rompen_el_filtro():
    img = _detail(40, 40)
    out, n = caras.FaceFilter().apply(img, [((-50, -50, -10, -10), None), ((10, 10, 10.5, 10.5), None),
                                            ((0, 0, 40, 40), _kp({0: (float("nan"), 3)}))], 0.0)
    assert out.shape == img.shape and n >= 1


# ---------------------------------------------------------------- el visor: nunca un cuadro sin tapar
CFG = {"id": 7, "name": "Entrada", "client_name": "Minas",
       "connection": {"brand": "hikvision", "host": "dvr", "channel": 1}}


class _Det:
    def __init__(self, boxes=(BBOX,)):
        self.boxes = list(boxes)
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [Detection(b, "persona", 0.9) for b in self.boxes]


class _Pose:
    def estimate_many(self, frame, boxes):
        return [_kp(FACE) for _ in boxes]


def test_el_visor_solo_muestra_cuadros_con_las_caras_tapadas():
    from agent.vista import PrivateViewWorker

    w = PrivateViewWorker(CFG, _Det, _Pose)
    img = _detail()
    # la IA todavía no cargó: no se toma ningún cuadro y la pantalla queda vacía (no el video sin tapar)
    assert not w._wants(1.0) and w.display is None
    assert "filtro de caras" in w.text() or w.text().startswith("Conectando")
    w.detector, w.pose = w._detector_factory(), w._pose_factory()  # (en la app lo hace su hilo)
    assert w._wants(1.0)
    w._frame(img, 1.0, time.monotonic())
    assert w.display is None  # encolado, todavía sin tapar: no se muestra
    w._drain()
    shown = w.display
    assert shown is not None and shown is not img
    box, _ = caras.head_box(_kp(FACE), BBOX)
    x1, y1, x2, y2 = (round(v) for v in box)
    assert _sharp(shown[y1 + 2:y2 - 2, x1 + 2:x2 - 2]) < 0.02 * _sharp(img[y1 + 2:y2 - 2, x1 + 2:x2 - 2])
    assert w.raw is None and w.keep_raw is False  # el cuadro crudo no queda guardado (nadie lo puede pedir)
    assert w.people == 1
    # con la pestaña oculta no se analiza (ni se decodifica el cuadro)
    w.active = False
    assert not w._wants(5.0)


def test_si_la_ia_falla_no_se_muestra_la_imagen():
    from agent.vista import PrivateViewWorker

    def broken():
        raise RuntimeError("sin el modelo de personas")

    w = PrivateViewWorker(CFG, broken, None)
    w._ai_loop()
    assert w.ai_error and not w._wants(1.0)
    assert "no se muestra" in w.text() and w.display is None
    # un cuadro que da error al tapar tampoco se muestra (se saltea)
    w2 = PrivateViewWorker(CFG, _Det, None)
    w2.detector = SimpleNamespace(detect=lambda f: (_ for _ in ()).throw(ValueError("raro")))
    w2._frame(_detail(), 1.0, time.monotonic())
    w2._drain()
    assert w2.display is None


def test_sin_postura_igual_tapa_la_cabeza():
    from agent.vista import PrivateViewWorker

    w = PrivateViewWorker(CFG, _Det, None)
    w.detector = _Det()
    img = _detail()
    out = w.process(img, 1.0)
    box, how = caras.head_box(None, BBOX)
    assert how == "recuadro"
    x1, y1, x2, y2 = (round(v) for v in box)
    y1 = max(0, y1)
    assert _sharp(out[y1 + 2:y2 - 2, x1 + 2:x2 - 2]) < 0.05 * _sharp(img[y1 + 2:y2 - 2, x1 + 2:x2 - 2])


# ---------------------------------------------------------------- de punta a punta: RTSP + la IA de verdad
MEDIAMTX = os.getenv("MEDIAMTX") or str(ROOT.parent / "tools" / "mediamtx")


@pytest.mark.skipif(not (PHOTO and Path(PHOTO).exists() and Path(MEDIAMTX).exists() and shutil.which("ffmpeg")
                         and (ROOT / "models" / "personas.onnx").exists()
                         and (ROOT / "models" / "postura.onnx").exists()),
                    reason="hace falta VIGIA_TEST_FOTO (bus.jpg), mediamtx (MEDIAMTX), ffmpeg y los modelos")
def test_de_punta_a_punta_por_rtsp_con_la_ia_de_verdad(tmp_path):
    """Una «cámara» RTSP (mediamtx) que muestra la foto de prueba con 4 personas: el visor la abre como cualquier
    cámara Hikvision, y lo que se ve tiene las cabezas tapadas y el resto igual."""
    from agent.vista import PrivateViewWorker
    from core.detectors import build_detector
    from core.pose import build_pose
    from tests.test_video_placa import free_port, wait_port

    port = free_port()
    (tmp_path / "mtx.yml").write_text(f"logLevel: warn\nrtspAddress: :{port}\nprotocols: [tcp]\nrtmp: no\nhls: no\n"
                                      "webrtc: no\nsrt: no\napi: no\nmetrics: no\nplayback: no\npaths:\n  all_others:\n")
    src = tmp_path / "camara.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-loop", "1", "-i", PHOTO, "-t", "6", "-r", "10",
                    "-vf", "scale=640:-2", "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p", str(src)], check=True)
    procs = [subprocess.Popen([MEDIAMTX, str(tmp_path / "mtx.yml")], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)]
    w = None
    try:
        wait_port(port)
        procs.append(subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-re", "-stream_loop", "-1", "-i",
                                       str(src), "-c", "copy", "-f", "rtsp", "-rtsp_transport", "tcp",
                                       f"rtsp://127.0.0.1:{port}/Streaming/Channels/302"],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        time.sleep(1.5)
        model = ROOT / "models" / "personas.onnx"
        cfg = {"id": 9, "name": "Parada", "connection": {"brand": "hikvision", "host": "127.0.0.1", "rtsp_port": port,
                                                          "username": "vigia", "password": "x", "channel": 3}}
        w = PrivateViewWorker(cfg, lambda: build_detector("yolo", model, shared=True), build_pose)
        w.start()
        shown = None
        end = time.monotonic() + 60
        while time.monotonic() < end:
            shown = w.display
            if shown is not None and w.ai_fps > 0:
                break
            time.sleep(0.2)
        assert shown is not None, w.text()
        assert w.raw is None and w.text().startswith("Caras tapadas")
        cap = cv2.VideoCapture(str(src))
        ok, orig = cap.read()
        cap.release()
        assert ok and shown.shape == orig.shape
        # las cabezas que ve la IA en la foto original: tapadas en lo que se muestra
        det = build_detector("yolo", model, shared=True)
        from core.deteccion import DetectionConfig
        from core.detectors import tuned
        people = tuned(det, DetectionConfig(sensitivity=8)).detect(orig)
        kps = build_pose().estimate_many(orig, [d.bbox for d in people])
        heads = caras.FaceFilter().heads([(d.bbox, k) for d, k in zip(people, kps)], 0.0)
        assert len(heads) >= 3
        covered = 0
        for box in heads:
            x1, y1, x2, y2 = (round(v) for v in box)
            x1, y1 = max(0, x1), max(0, y1)
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            region = (slice(y1 + 3, y2 - 3), slice(x1 + 3, x2 - 3))
            assert _sharp(shown[region]) < 0.25 * _sharp(orig[region]), box
            covered += 1
        assert covered >= 3
        # lejos de las cabezas, la imagen es la misma (solo diferencias del video)
        mask = np.ones(orig.shape[:2], bool)
        for box in heads:
            x1, y1, x2, y2 = (round(v) for v in box)
            mask[max(0, y1 - 30):y2 + 30, max(0, x1 - 30):x2 + 30] = False
        assert np.abs(shown[mask].astype(int) - orig[mask]).mean() < 4
    finally:
        if w is not None:
            w.stop()
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


# ---------------------------------------------------------------- la pestaña
def _tk():
    try:
        import tkinter as tk
        from tkinter import ttk
        root = tk.Tk()
    except Exception as exc:  # noqa: BLE001 - sin Tk o sin pantalla
        pytest.skip(f"sin Tk ({exc})")
    return tk, ttk, root


def test_la_pestana_abre_las_elegidas_con_las_caras_tapadas(tmp_path, monkeypatch):
    import agent.identidad as idn
    from agent import estilo
    from agent.oficina import Bg

    video = tmp_path / "camara.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    for i in range(40):
        vw.write(_detail(seed=i % 3))
    vw.release()
    tk, ttk, root = _tk()
    try:
        estilo.aplicar(root)
        root.geometry("1366x768")
        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True)
        live, other = ttk.Frame(nb), ttk.Frame(nb)
        nb.add(live, text="  En vivo  ")
        nb.add(other, text="  Clientes  ")
        asked = []

        def view(ids):
            asked.append(list(ids))
            return [{"id": i, "name": f"Cámara {i}", "client_name": "Minas",
                     "connection": {"brand": "hikvision", "host": "dvr", "channel": 1, "source_url": str(video)}}
                    for i in ids if i != 3]  # (la 3 el servidor no la da: «No disponible»)

        det = _Det()
        agent = SimpleNamespace(_catalog=[{"id": 1, "name": "Entrada", "client_name": "Minas"},
                                          {"id": 2, "name": "Caja", "client_name": "Minas"},
                                          {"id": 3, "name": "Depósito", "client_name": "Kiosco"}],
                                client=SimpleNamespace(view=view), _detector=lambda name, cfg=None: det)
        app = SimpleNamespace(tk=tk, ttk=ttk, v=SimpleNamespace(root=root, live_tab=live), notebook=nb, bg=Bg(),
                              agent_of=lambda: agent)
        monkeypatch.setattr("core.pose.build_pose", lambda *a, **k: _Pose())
        tab = idn.install(app, nb)
        assert [nb.tab(t, "text").strip() for t in nb.tabs()] == ["En vivo", "Identidad reservada", "Clientes"]
        nb.select(tab.tab)

        def run(seconds, until=None):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                root.update()
                app.bg.drain()
                if until is not None and until():
                    return True
                time.sleep(0.02)
            return False

        assert run(3, lambda: len(tab._cam_rows) == 3)
        assert tab.canvas.cget("text").startswith("Elegí")  # nada elegido: qué hacer, en palabras
        tab.tree.selection_set([tab._cam_rows[1], tab._cam_rows[3]])
        assert run(20, lambda: 1 in tab.workers and tab.workers[1].display is not None and 3 in tab._gone)
        assert asked and 2 not in {i for ids in asked for i in ids}  # solo se pidió la conexión de las elegidas
        w = tab.workers[1]
        shown = w.display
        box, _ = caras.head_box(_kp(FACE), BBOX)
        x1, y1, x2, y2 = (round(v) for v in box)
        raws = [_detail(seed=s)[y1 + 2:y2 - 2, x1 + 2:x2 - 2] for s in range(3)]
        assert _sharp(shown[y1 + 2:y2 - 2, x1 + 2:x2 - 2]) < 0.05 * min(_sharp(r) for r in raws)
        assert run(2) is False and tab.canvas.cget("image")  # el mosaico se dibuja
        assert tab._state(3) == "No disponible" and tab.tree.set(tab._cam_rows[3], "estado") == "No disponible"
        # otra pestaña: se deja de analizar (el video sigue abierto)…
        nb.select(other)
        calls = det.calls
        run(1.0)
        assert w.active is False and det.calls <= calls + 2
        # …y si pasa un rato, se cierra; al volver se abre sola
        monkeypatch.setattr(idn, "HIDE_STOP_S", 0.5)
        run(1.0)
        assert not tab.workers and w._stop.is_set()
        nb.select(tab.tab)
        assert run(20, lambda: 1 in tab.workers and tab.workers[1].display is not None)
        assert tab.workers[1].active
        # «Buscar también caras lejanas» llega a la cámara abierta sin cerrarla
        tab.far_var.set(True)
        run(0.3)
        assert tab.workers[1].far is True
        # «Cerrar todas»
        tab.close_all()
        run(0.5)
        assert not tab.workers and tab.canvas.cget("text").startswith("Elegí")
    finally:
        root.destroy()


def test_esta_para_todos_los_que_tienen_en_vivo_y_entra_en_1366x768(tmp_path):
    """Admin, operador y vendedor: justo después de «En vivo». En una pantalla de 1366x768 se ve entera (la lista, la
    casilla de caras lejanas y el aviso de qué no garantiza)."""
    _tk()[2].destroy()  # (sin Tk se saltea)
    import queue
    import types

    from agent.oficina import Oficina
    from tests.test_entrenar_ia_app import FakeServer, Msgs, _sync_run, _ventana

    def app(path, role):  # (la ventana de verdad con la Oficina y un servidor doble, como en las otras pestañas)
        v = _ventana(path)
        v.root.attributes("-zoomed", False)
        v.root.geometry("1366x698+0+0")
        v.build_main(f"lucia ({role})", analyze=True, on_demand=True, seller=role == "vendedor")
        off = Oficina(v, FakeServer("lucia", role), agent=lambda: types.SimpleNamespace(data_dir=path / "datos"))
        off.bg = types.SimpleNamespace(run=_sync_run, q=queue.Queue(), drain=lambda: None)
        off.mb = Msgs()
        off.build(v.notebook)
        return v, off

    for role, tabs in (("admin", ["Inicio", "En vivo", "Identidad reservada", "Clientes"]),
                       ("entrenador", ["Inicio", "En vivo", "Identidad reservada", "Clientes"]),
                       ("vendedor", ["En vivo", "Identidad reservada", "Reportes"])):
        v, off = app(tmp_path / role, role)
        try:
            names = [v.notebook.tab(t, "text").strip() for t in v.notebook.tabs()]
            assert names[:len(tabs)] == tabs, (role, names)
            idt = off.identity
            v.notebook.select(idt.tab)
            for _ in range(20):
                v.root.update()
                time.sleep(0.02)
            win_h = v.root.winfo_height()
            tree_bottom = idt.tree.winfo_rooty() + idt.tree.winfo_height() - v.root.winfo_rooty()
            assert idt.tree.winfo_height() > 150 and tree_bottom < win_h  # la lista con lugar, adentro de la ventana
            assert idt.canvas.cget("text").startswith("Elegí")
        finally:
            v.root.destroy()
