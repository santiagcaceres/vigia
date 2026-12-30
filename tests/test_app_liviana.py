"""La app de escritorio no tira abajo la PC (30 dic, el dueño: «la app crashea las pc. ¿hay alguna forma de cargar por
pestaña, o hacer algo para que sea más liviana mientras se ejecuta?»).

Los informes de la PC de Mateo (3 cierres en 3 minutos) decían siempre lo mismo: «access violation» con un hilo adentro
del detector (una cámara abierta en «En vivo») y otro adentro de la postura (un clip de «Alertas»), a la vez en la placa
de video. Desde ahora: de a un modelo por vez en la placa, y lo que no se está mirando no se analiza."""

import os
import sys
import threading
import time
import types

import numpy as np
import pytest

from core import detectors
from tests.test_cierres import _alertas, _pump


# ------------------------------------------------------------------ la placa de video, de a un modelo por vez
class _Gpu:
    """La placa de mentira: si dos modelos entran a la vez, se cae (como DirectML)."""

    def __init__(self):
        self.inside = self.worst = self.runs = 0
        self.fail = False
        self._lock = threading.Lock()

    def enter(self):
        with self._lock:
            self.inside += 1
            self.runs += 1
            self.worst = max(self.worst, self.inside)
        time.sleep(0.004)
        with self._lock:
            self.inside -= 1
        if self.fail:
            raise RuntimeError("887A0005 The GPU device instance has been suspended (device removed)")


def _fake_ort(monkeypatch, gpu, providers=("DmlExecutionProvider", "CPUExecutionProvider")):
    class Session:
        def __init__(self, model, opts, providers):
            self.prov = [p if isinstance(p, str) else p[0] for p in providers]
            self.threads = opts.intra_op_num_threads

        def get_providers(self):
            return self.prov

        def get_inputs(self):
            return [types.SimpleNamespace(name="images", shape=[1, 3, 640, 640])]

        def run(self, _out, feeds):
            if self.prov[0] == "DmlExecutionProvider":
                gpu.enter()
            return [np.zeros((1, 84, 10), np.float32)]

    ort = types.SimpleNamespace(
        InferenceSession=Session, SessionOptions=lambda: types.SimpleNamespace(),
        ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL=0), get_available_providers=lambda: list(providers))
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(detectors, "gpu_turn", detectors.GpuTurn())
    return ort


def test_el_detector_y_la_postura_no_entran_juntos_a_la_placa(monkeypatch):
    gpu = _Gpu()
    _fake_ort(monkeypatch, gpu)
    detector, pose = detectors.OnnxSession("a.onnx", max_batch=1), detectors.OnnxSession("b.onnx", max_batch=1)
    assert detector.directml and pose.directml and detector.device == "GPU (Dml)"
    canvas = np.zeros((640, 640, 3), np.uint8)
    threads = [threading.Thread(target=lambda s=s: [s.run(canvas) for _ in range(15)])
               for s in (detector, pose, detector, pose)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert gpu.runs == 60 and gpu.worst == 1  # cuatro hilos y dos modelos: nunca dos a la vez


def test_en_el_procesador_y_en_nvidia_siguen_a_la_vez(monkeypatch):
    """Las máquinas de análisis (CUDA) y las PCs sin placa no cambian: ahí no hay que esperar turno."""
    for prov in ("CUDAExecutionProvider", "CPUExecutionProvider"):
        _fake_ort(monkeypatch, _Gpu(), (prov, "CPUExecutionProvider"))
        monkeypatch.setattr(detectors, "gpu_wait_mode", lambda: "")
        s = detectors.OnnxSession("a.onnx", max_batch=1)
        assert not s.directml
        with detectors.gpu_turn:  # con el turno tomado por otro, igual corre
            assert s.run(np.zeros((640, 640, 3), np.uint8)).shape == (84, 10)


def test_si_la_placa_deja_de_responder_sigue_en_el_procesador(monkeypatch):
    gpu = _Gpu()
    _fake_ort(monkeypatch, gpu)
    det = detectors.OnnxYoloDetector(session=detectors.OnnxSession("a.onnx", max_batch=1))
    frame = np.zeros((360, 640, 3), np.uint8)
    det.detect(frame)
    assert det.device == "GPU (Dml)" and det.on_gpu
    gpu.fail = True
    assert det.detect(frame) == []  # (sin error: ese mismo cuadro ya sale por el procesador)
    assert det.device == "procesador" and not det.on_gpu
    runs = gpu.runs
    det.detect(frame)
    assert gpu.runs == runs  # no se vuelve a tocar la placa


def test_al_cerrar_no_queda_nadie_adentro_de_la_placa(monkeypatch):
    gpu = _Gpu()
    _fake_ort(monkeypatch, gpu)
    s = detectors.OnnxSession("a.onnx", max_batch=1)

    def loop():
        try:
            while True:
                s.run(np.zeros((640, 640, 3), np.uint8))
        except detectors.GpuClosed:
            pass
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    time.sleep(0.05)
    assert detectors.gpu_turn.close(2.0)
    runs = gpu.runs
    time.sleep(0.05)
    assert gpu.inside == 0 and gpu.runs == runs
    t.join(5)
    assert not t.is_alive()  # el que quería entrar no queda trabado (el programa no podría salir)
    with pytest.raises(detectors.GpuClosed):
        s.run(np.zeros((640, 640, 3), np.uint8))
    assert s.device == "GPU (Dml)"  # (cerrar no es una falla de la placa: no pasa al procesador)


def test_la_ia_en_el_procesador_deja_lugar_para_la_pc(monkeypatch):
    for cores, threads in ((1, 1), (2, 1), (4, 2), (8, 4), (12, 4), (None, 1)):
        monkeypatch.setattr(detectors.os, "cpu_count", lambda c=cores: c)
        assert detectors.cpu_threads() == threads


# ------------------------------------------------------------------ si igual se cierra por la placa: al procesador
def test_si_la_placa_cerro_el_programa_la_proxima_va_en_el_procesador(tmp_path, monkeypatch):
    from agent import __main__ as m
    from agent import cierres
    monkeypatch.delenv("VIGIA_DISPOSITIVO", raising=False)
    monkeypatch.setattr(m.actualizar, "VERSION", "1.66.0")
    crash, run = tmp_path / m.CRASH_FILE, tmp_path / cierres.RUN_FILE
    model = '  File "onnxruntime\\capi\\onnxruntime_inference_collection.py", line 296 in run\n'
    other = '  File "agent\\vista.py", line 186 in _read\n'
    head = "Windows fatal exception: access violation\n\n"
    in_model = f"{head}Current thread 0x000030d8 (most recent call first):\n{model}\nThread 0x00001b80:\n{other}"
    in_video = f"{head}Current thread 0x000030d8 (most recent call first):\n{other}\nThread 0x00001b80:\n{model}"

    def start(version, body, closed_well=False):
        crash.write_text(f"--- arranque 2026-12-30 15:00:00 (versión {version})\n{body}", encoding="utf-8")
        run.unlink(missing_ok=True) if closed_well else run.write_text("{}")
        monkeypatch.setattr(m, "_crash_upto", crash.stat().st_size)
        monkeypatch.delenv("VIGIA_DISPOSITIVO", raising=False)
        (tmp_path / m.AI_CPU_FLAG).unlink(missing_ok=True)
        with open(crash, "a", encoding="utf-8") as f:  # (el renglón de este arranque, que ya se escribió)
            f.write("--- arranque 2026-12-30 15:05:00 (versión 1.66.0)\n")
        m.ai_on_cpu_if_it_crashed(tmp_path)
        return os.environ.get("VIGIA_DISPOSITIVO") == "procesador"

    assert not start("1.65.1", in_model)  # los de antes de este arreglo no cuentan
    assert not start("1.66.0", "")  # se apagó la PC con la app abierta: no fue la placa
    assert not start("1.66.0", in_model, closed_well=True)  # al salir, ya cerrada
    assert not start("1.66.0", in_video)  # falló otra cosa mientras la IA andaba
    assert start("1.66.0", in_model)
    assert start("1.66.0", head + "Thread 0x00001b80:\n" + model)  # (falló un hilo propio de la librería)
    assert "placa de video" in (tmp_path / m.AI_CPU_FLAG).read_text(encoding="utf-8")
    monkeypatch.delenv("VIGIA_DISPOSITIVO")


# ------------------------------------------------------------------ actualizar no hereda la carpeta de la versión vieja
def test_la_version_nueva_no_usa_los_certificados_de_la_vieja(tmp_path, monkeypatch):
    """30 dic, 10:44, la PC de Mateo: al actualizar, la app nueva se cerró con «FileNotFoundError» (los certificados
    apuntaban a la carpeta temporal de la vieja, que se borró cuando terminó de cerrarse)."""
    import agent
    old, own = tmp_path / "_MEI111" / "certifi" / "cacert.pem", tmp_path / "_MEI222" / "certifi" / "cacert.pem"
    for f in (old, own):
        f.parent.mkdir(parents=True)
        f.write_text("cert")
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "_MEI222"), raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(old))
    got = agent.tls_certs()
    assert got and got != str(old) and os.path.isfile(got) and os.environ["SSL_CERT_FILE"] == got
    monkeypatch.setenv("SSL_CERT_FILE", str(own))  # los propios sí
    assert agent.tls_certs() == str(own)
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "no-esta.pem"))  # uno que no existe tampoco sirve
    assert os.path.isfile(agent.tls_certs())


def test_al_reabrirse_no_le_pasa_esa_carpeta_a_la_nueva(tmp_path, monkeypatch):
    import subprocess

    from agent import __main__ as m
    seen = {}
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **k: seen.update(k["env"]))
    monkeypatch.setattr(m.actualizar, "app_bundle", lambda: None)
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "_MEI111" / "certifi" / "cacert.pem"))
    m.restart_app()
    assert "SSL_CERT_FILE" not in seen
    monkeypatch.setenv("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
    m.restart_app()
    assert seen["SSL_CERT_FILE"] == "/etc/ssl/certs/ca-certificates.crt"


def test_bajar_la_prioridad_nunca_falla():
    import cv2

    from agent.liviano import gentle_process
    n = cv2.getNumThreads()
    try:
        assert gentle_process() is (os.name == "nt")
        assert cv2.getNumThreads() <= 2
    finally:
        cv2.setNumThreads(n)


# ------------------------------------------------------------------ «En vivo» solo trabaja cuando se lo mira
def test_en_vivo_se_abre_al_entrar_y_se_duerme_al_salir(tmp_path, monkeypatch):
    from agent import __main__ as m
    from tests.test_a_demanda import FakeClient, FakeWindow

    ag = m.Agent("http://127.0.0.1:9", "token", tmp_path, None)
    ag.window, ag.on_demand, ag.client = FakeWindow(), True, FakeClient()
    ag.window.set_status = lambda *a, **k: None
    ag.beat = lambda cid: {"frame_url": None, "agent_online": True}
    shown = {"v": False}
    ag.window.live_visible = lambda: shown["v"]

    def tick(at=None):
        ag._demand_tick(time.monotonic() if at is None else at)
        for _ in range(200):
            if not ag._watch_busy and not ag._view_pending:
                break
            time.sleep(0.01)

    try:
        ag.window.sel, ag.window.selected_at = {1, 2}, time.monotonic() - 5  # quedaron elegidas de la vez anterior
        tick()
        tick()
        assert ag.client.asked == [] and ag.viewers == {}  # la app abre en «Inicio»: no se conecta a ninguna cámara
        assert ag._demand_state({"id": 1}) == "En pausa"
        shown["v"] = True  # se entra a «En vivo»
        tick()
        tick()
        assert ag.client.asked == [[1, 2]] and set(ag.viewers) == {1, 2} and all(v.active for v in ag.viewers.values())
        old = dict(ag.viewers)
        shown["v"] = False  # a «Alertas»
        tick()
        assert set(ag.viewers) == {1, 2} and not any(v.active for v in ag.viewers.values())  # en pausa, sin cortar
        shown["v"] = True  # vuelve enseguida: sigue la misma conexión
        tick()
        assert ag.viewers == old and all(v.active for v in ag.viewers.values())
        shown["v"] = False
        tick()
        tick(time.monotonic() + m.HIDE_STOP_S + 1)  # un rato en otra pestaña: se cierra el video
        assert ag.viewers == {} and all(v._stop.is_set() for v in old.values())
        shown["v"] = True  # al volver se abren solas
        tick()
        tick()
        assert ag.client.asked == [[1, 2], [1, 2]] and set(ag.viewers) == {1, 2}
    finally:
        ag.shutdown()


def test_en_pausa_no_se_toma_ni_se_analiza_ningun_cuadro():
    from tests.test_ver_con_ia import _BurstCap, _Det, _ready_worker
    det = _Det()
    w = _ready_worker(det)
    w.active = False
    w._read(_BurstCap(seconds=2.0))
    w._drain()
    assert det.calls == 0 and not w._q
    w.active = True
    w._read(_BurstCap(seconds=2.0))
    w.active = False  # se cambió de pestaña con cuadros esperando: no se analizan
    w._drain()
    assert det.calls == 0 and not w._q


def test_el_mosaico_se_redibuja_solo_si_hay_algo_nuevo(monkeypatch):
    from agent import ventana
    v = ventana.Ventana.__new__(ventana.Ventana)
    v._drawn, v._drawn_at = None, 0.0
    now = {"t": 100.0}
    monkeypatch.setattr(ventana.time, "monotonic", lambda: now["t"])
    a, b = np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.uint8)
    draws = lambda tiles, size=(800, 600): v._new_drawing(tiles, size)  # noqa: E731
    assert draws([("Caja", a, "Viendo")])
    now["t"] += 1
    assert not draws([("Caja", a, "Viendo · 9 fps")])  # el mismo cuadro (el estado no se ve sobre la imagen)
    assert draws([("Caja", b, "Viendo")])  # llegó otro
    now["t"] += 0.02
    assert not draws([("Caja", a, "Viendo")])  # muy seguido: en la próxima vuelta
    now["t"] += 1
    assert draws([("Caja", a, "Viendo")]) and not draws([("Caja", a, "Viendo")])
    now["t"] += 1
    assert draws([("Caja", a, "Viendo")], (900, 600))  # cambió el tamaño del lugar
    now["t"] += 1
    assert draws([("Caja", None, "Conectando…")], (900, 600))
    now["t"] += 1
    assert draws([("Caja", None, "Sin conexión")], (900, 600))  # sin imagen, el estado es lo que se ve


# ------------------------------------------------------------------ «Alertas» también
def test_alertas_no_analiza_ni_corre_el_video_si_no_se_la_mira(tmp_path):
    root, o, _events, _calls, started, _base = _alertas(tmp_path)
    try:
        from tkinter import ttk
        other = ttk.Frame(o.v.notebook)
        o.v.notebook.add(other, text="Clientes")
        o.notebook, o.trainer = o.v.notebook, None
        frames = []

        def analyze(path, detector, pose, fps=5.0, detection=None, stop=None, on_frame=None, **kw):
            started.append(path)
            for i in range(30):
                if stop is not None and stop.is_set():
                    raise RuntimeError("se frenó")
                time.sleep(0.01)
                frames.append(i)
                on_frame({"t": i / 5, "w": 640, "h": 360, "people": []})
            return {"frames": [], "duration_s": 6.0}
        o.player.analyze_fn = analyze
        o.v.root.update()
        assert _pump(root, o, lambda: o.player.path is not None and len(frames) > 3, 10)
        o.player.play()
        o.v.notebook.select(other)  # a otra pestaña
        root.update()
        o._visibility_changed()
        assert o.player.hidden and not o.player.playing
        time.sleep(0.1)
        n = len(frames)
        _pump(root, o, lambda: False, 0.6)
        assert len(frames) <= n + 1 < 30  # la IA espera
        o.v.notebook.select(o.tab_alerts)  # y sigue al volver
        root.update()
        o._visibility_changed()
        assert _pump(root, o, lambda: o.player.ai_done, 10) and len(frames) == 30 and len(started) == 1
    finally:
        root.destroy()


def test_el_clip_se_baja_recien_cuando_se_mira_la_pestana(tmp_path):
    root, o, _events, _calls, started, _base = _alertas(tmp_path)
    try:
        from tkinter import ttk
        other = ttk.Frame(o.v.notebook)
        o.v.notebook.add(other, text="Inicio")
        o.notebook, o.trainer = o.v.notebook, None
        o.v.notebook.select(other)
        root.update()
        downloads = []
        clip = o.api.download
        o.api.download = lambda url: downloads.append(url) or clip(url)
        second = o.al_tree.get_children()[1]
        o.al_tree.selection_set(second)  # (como al abrir la app: la lista se carga y queda una elegida)
        _pump(root, o, lambda: False, 1.0)
        assert downloads == [] and o.player.path is None
        o.v.notebook.select(o.tab_alerts)
        root.update()
        o._visibility_changed()
        assert _pump(root, o, lambda: o.player.path is not None, 8)
        assert [d for d in downloads if d.endswith("/clip")] == [f"/api/events/{second}/clip"]
    finally:
        root.destroy()
