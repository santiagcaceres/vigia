"""La app que «saca del programa» (24 dic, Nico revisando cientos de alertas: «me saca del programa… cae alertas como
agua»). No se pudo reproducir fuera de esa PC, así que la app ahora informa sola cada cierre inesperado (dónde estaba,
qué hacía, cuánta memoria usaba) y se le sacó carga: una tecla apretada no marca una alerta tras otra, la IA no
arranca con cada alerta que se pasa de largo y los clips ya vistos no se juntan en el disco."""

import os
import tempfile
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from agent import cierres
from server.main import MAX_CRASH_REPORTS, Settings, create_app

ADMIN = ("admin", "clave-admin-123")


@pytest.fixture(autouse=True)
def _sin_marca():
    yield
    cierres.clean_exit()  # (que una prueba no le deje la carpeta a la siguiente)


# ------------------------------------------------------------------ la marca y los informes
def test_si_cierra_bien_no_hay_nada_que_informar(tmp_path):
    assert cierres.begin(tmp_path, "1.65.1", beat=False) is None
    cierres.note(pestaña="Alertas", alerta="20706 mano_bolsillo cámara 191")
    assert (tmp_path / cierres.RUN_FILE).exists()
    cierres.clean_exit()
    assert not (tmp_path / cierres.RUN_FILE).exists()
    # la vez siguiente: nada pendiente
    assert cierres.begin(tmp_path, "1.65.1", beat=False) is None
    assert cierres.reports() == []


def test_si_no_cerro_bien_informa_lo_ultimo_que_hacia(tmp_path):
    rutina = '2026-12-24 11:39:20 INFO httpx: HTTP Request: POST https://servidor/api/agent/status "HTTP/1.1 200 OK"'
    (tmp_path / "vigia.log").write_text(
        "\n".join(f"renglón {i}" for i in range(300)) + "\nDetector de personas en GPU (Dml)\n"
        + 'INFO httpx: HTTP Request: GET https://almacen.example/clip.mp4?token=SECRETO123 "HTTP/1.1 404 Not Found"\n'
        + "\n".join([rutina] * 200) + "\n", encoding="utf-8")
    cierres.begin(tmp_path, "1.65.0", beat=False)
    cierres.note(pestaña="Alertas", alerta="20706 mano_bolsillo cámara 191", clip="todavía sin clip")
    cierres.note(ia="analizando", video="corriendo", vistas=312)
    cierres.note(clip=None)  # (un dato que se borra)
    # ...y el programa se cae: nadie borra la marca. Se vuelve a abrir:
    cierres._state["dir"] = None
    prev = cierres.begin(tmp_path, "1.65.1", beat=False)
    assert prev is not None and prev["version"] == "1.65.0" and prev["vistas"] == 312
    assert isinstance(prev.get("mem_mb"), (int, float)) and prev["threads"] >= 1
    [rep] = cierres.reports()
    assert rep["kind"] == "cierre" and rep["version"] == "1.65.0"
    assert "alerta: 20706 mano_bolsillo cámara 191" in rep["doing"] and "ia: analizando" in rep["doing"]
    assert "clip:" not in rep["doing"]
    assert "Detector de personas en GPU (Dml)" in rep["text"] and "renglón 299" in rep["text"]
    assert "renglón 100" not in rep["text"]  # (solo el final del registro)
    # sin los pedidos de rutina que anduvieron (taparían lo demás) ni lo que sigue al «?» de un link
    assert "/api/agent/status" not in rep["text"] and "SECRETO123" not in rep["text"]
    assert "https://almacen.example/clip.mp4?…" in rep["text"] and "404 Not Found" in rep["text"]
    assert len(rep["text"]) <= cierres.MAX_TEXT and len(rep["doing"]) <= 400
    # se manda una vez
    sent = []
    assert cierres.send(lambda path, body: sent.append((path, body))) == 1
    assert sent[0][0] == "/api/app/crash" and sent[0][1]["kind"] == "cierre"
    assert cierres.send(lambda path, body: sent.append((path, body))) == 0 and len(sent) == 1


DUMP = """Windows fatal exception: access violation

Thread 0x00001a2c (most recent call first):
  File "core\\detectors.py", line 184 in detect
  File "agent\\ia_clips.py", line 136 in analyze

Current thread 0x00000f10 (most recent call first):
  File "agent\\alerta_video.py", line 990 in _show
"""


def test_lo_que_dejo_faulthandler_se_manda_una_sola_vez(tmp_path):
    crash = tmp_path / cierres.CRASH_FILE
    crash.write_text("--- arranque 2026-12-23 09:00:00 (versión 1.64.0)\n"  # cerró bien: nada escrito
                     "--- arranque 2026-12-24 11:10:00 (versión 1.65.0)\n" + DUMP +
                     "--- arranque 2026-12-24 11:42:00 (versión 1.65.0)\n" + DUMP.replace("184", "185"),
                     encoding="utf-8")
    upto = crash.stat().st_size
    with open(crash, "a", encoding="utf-8") as f:  # este arranque (lo escribe `watch_crashes`)
        f.write("--- arranque 2026-12-26 12:00:00 (versión 1.65.1)\n")
    cierres.begin(tmp_path, "1.65.1", crash_upto=upto, beat=False)
    reps = cierres.reports()
    assert [r["kind"] for r in reps] == ["caida", "caida"]
    assert reps[0]["version"] == "1.65.0" and reps[0]["happened"] == "2026-12-24 11:10:00"
    assert "line 184 in detect" in reps[0]["text"] and "line 185 in detect" in reps[1]["text"]
    assert "núcleos" in reps[0]["platform"]
    # el servidor no contesta: queda para la próxima
    def caido(path, body):
        raise OSError("sin conexión")
    assert cierres.send(caido) == 0 and not (tmp_path / cierres.SENT_FILE).exists()
    got = []
    assert cierres.send(lambda p, b: got.append(b)) == 2
    assert cierres.reports() == []
    # otra vez que abre: lo ya mandado no vuelve; una caída nueva, sí
    cierres.clean_exit()
    with open(crash, "a", encoding="utf-8") as f:
        f.write(DUMP.replace("184", "999"))
    upto = crash.stat().st_size
    cierres.begin(tmp_path, "1.65.1", crash_upto=upto, beat=False)
    [rep] = cierres.reports()
    assert "line 999 in detect" in rep["text"] and rep["version"] == "1.65.1"


def test_un_informe_que_el_servidor_rechaza_no_traba_a_los_demas(tmp_path):
    crash = tmp_path / cierres.CRASH_FILE
    crash.write_text("--- arranque 2026-12-24 11:10:00 (versión 1.65.0)\n" + DUMP +
                     "--- arranque 2026-12-24 11:42:00 (versión 1.65.0)\n" + DUMP, encoding="utf-8")
    cierres.begin(tmp_path, "1.65.1", crash_upto=crash.stat().st_size, beat=False)
    calls = []

    class Rechazo(Exception):
        status = 429

    def post(path, body):
        calls.append(body)
        if len(calls) == 1:
            raise Rechazo("muchos")
    assert cierres.send(post) == 1 and len(calls) == 2
    assert cierres.reports() == []


def test_sin_begin_no_hace_nada(tmp_path):
    cierres.note(pestaña="Alertas")  # (las máquinas y las pruebas: sin carpeta, no escribe)
    assert cierres.reports() == [] and cierres.send(lambda p, b: None) == 0
    assert cierres.process_mb() and cierres.total_ram_gb() and "núcleos" in cierres.machine()


# ------------------------------------------------------------------ el servidor
@pytest.fixture
def app(tmp_path, db_url):
    return create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1],
                               serve_public=False))


def test_el_servidor_guarda_el_informe(app):
    from server.db import AppCrash
    a = TestClient(app)
    a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
    for name, role in (("Operador 7", "revisor"), ("Dueño local", "cliente")):
        body = {"username": name, "password": "rambla-Prueba-48", "role": role}
        if role == "cliente":
            body["client_id"] = a.post("/api/clients", json={"name": "Almacén"}).json()["id"]
        assert a.post("/api/users", json=body).status_code == 201
    rep = {"kind": "cierre", "version": "1.65.1", "platform": "Windows-10 · 4 núcleos · 8 GB",
           "happened": "2026-12-24 11:39:27", "doing": "pestaña: Alertas · alerta: 20706", "text": "final\x00 del registro"}
    r = TestClient(app)  # el revisor también informa (es el que más usa «Alertas»)
    r.post("/api/login", json={"username": "Operador 7", "password": "rambla-Prueba-48"})
    assert r.post("/api/app/crash", json=rep).json() == {"ok": True}
    assert a.post("/api/app/crash", json={**rep, "kind": "caida", "text": DUMP}).status_code == 200
    # ni un cliente ni alguien sin sesión
    c = TestClient(app)
    c.post("/api/login", json={"username": "Dueño local", "password": "rambla-Prueba-48"})
    assert c.post("/api/app/crash", json=rep).status_code == 403
    assert TestClient(app).post("/api/app/crash", json=rep).status_code == 401
    # demasiado largo, o de otro tipo: no entra
    assert a.post("/api/app/crash", json={**rep, "text": "x" * 20_001}).status_code == 422
    assert a.post("/api/app/crash", json={**rep, "kind": "otro"}).status_code == 422
    with app.state.Session() as s:
        rows = s.query(AppCrash).order_by(AppCrash.id).all()
        assert [(x.kind, x.version) for x in rows] == [("cierre", "1.65.1"), ("caida", "1.65.1")]
        assert rows[0].text == "final del registro" and rows[0].doing.startswith("pestaña: Alertas")
        assert rows[0].user_id != rows[1].user_id and "line 184 in detect" in rows[1].text
    # un tope por día y por usuario (una app que se cae en cadena no llena la base)
    for _ in range(MAX_CRASH_REPORTS - 1):
        assert r.post("/api/app/crash", json=rep).status_code == 200
    assert r.post("/api/app/crash", json=rep).status_code == 429
    assert a.post("/api/app/crash", json=rep).status_code == 200  # (otro usuario, su propia cuenta)


# ------------------------------------------------------------------ la pestaña «Alertas» con menos carga
def _tk():
    tk = pytest.importorskip("tkinter")
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        pytest.skip("sin pantalla (correr con xvfb-run)")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"sin Tk: {exc}")
    return tk, root


def _video(path: Path, seconds: float = 6.0, fps: int = 10) -> bytes:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    for i in range(int(seconds * fps)):
        img = np.full((360, 640, 3), 60, np.uint8)
        cv2.rectangle(img, (20 + i * 4, 100), (80 + i * 4, 300), (255, 255, 255), -1)
        vw.write(img)
    vw.release()
    return path.read_bytes()


def _pump(root, o, cond, secs=6.0):
    end = time.time() + secs
    while time.time() < end and not cond():
        o.bg.drain()
        root.update()
        time.sleep(0.01)
    o.bg.drain()
    root.update()
    return cond()


def _alertas(tmp_path, n=6):
    tk, root = _tk()
    from tkinter import ttk

    import agent.oficina as of
    from agent import estilo
    root.geometry("1366x698+0+0")
    estilo.aplicar(root)
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True)
    clip = _video(tmp_path / "c.mp4")
    base = 930000 + os.getpid() % 60000
    events = {base + i: {"id": base + i, "type": "mano_bolsillo", "client_name": "Almacén", "camera_name": "Caja",
                         "camera_id": 3, "occurred_at": "2026-12-24T14:00:00", "description": "mano al bolsillo",
                         "source": "vivo", "features": {}, "bbox": [300, 100, 380, 300], "frame_size": [640, 360],
                         "clip_offset_s": 3.0, "clip_source": "buffer", "clip_rev": 1,
                         "clip_url": f"/api/events/{base + i}/clip", "snapshot_url": None, "label": None}
              for i in range(n)}
    calls = {"patch": [], "fail": False, "errors": [], "toasts": []}

    def patch(path, body):
        time.sleep(0.05)
        calls["patch"].append(int(path.rsplit("/", 1)[1]))
        if calls["fail"]:
            raise of.ApiError("Sin conexión con el servidor (ReadTimeout)")
        events[calls["patch"][-1]]["label"] = body["label"]
        return {"label": body["label"]}

    def get(path, **kw):
        left = sorted((dict(e) for e in events.values() if e["label"] is None), key=lambda e: e["id"])
        return {"items": left, "total": len(left)}
    o = of.Oficina.__new__(of.Oficina)
    o.tk, o.ttk = tk, ttk
    o.mb = types.SimpleNamespace(showerror=lambda *a, **k: calls["errors"].append(a))
    o.v = types.SimpleNamespace(root=root, notebook=nb, open=True)
    o.clients, o.cameras = [], [{"id": 3, "nvr_clips": False, "zones": []}]
    o.api = types.SimpleNamespace(download=lambda url: clip, get=get, patch=patch)
    o.bg = of.Bg()
    o.err = lambda exc: calls["errors"].append(exc)
    o._net_fail = lambda exc: calls["errors"].append(exc)
    o.toasts = types.SimpleNamespace(show=lambda text, **k: calls["toasts"].append((text, k)))
    o.agent_of = None
    o.tab_alerts = ttk.Frame(nb, padding=8)
    nb.add(o.tab_alerts, text="Alertas")
    o._build_alerts()
    nb.select(o.tab_alerts)
    started = []

    def analyze(path, detector, pose, fps=5.0, detection=None, stop=None, on_frame=None, **kw):
        started.append(path)
        for _ in range(40):
            if stop is not None and stop.is_set():
                raise RuntimeError("se frenó")
            time.sleep(0.01)
        return {"frames": [], "duration_s": 6.0}
    o.player.analyze_fn, o.player.ai_setup = analyze, lambda: (None, None)
    o.load_alerts()
    assert _pump(root, o, lambda: o._sel_alert() is not None)
    return root, o, events, calls, started, base


def _key(root, o, char, release=True):
    ev = types.SimpleNamespace(char=char, keysym=char, widget=root)
    o._on_key(ev)
    if release:
        o._on_key_up(ev)


def test_una_tecla_apretada_no_marca_una_alerta_tras_otra(tmp_path):
    import agent.oficina as of
    root, o, events, calls, _started, base = _alertas(tmp_path)
    try:
        _pump(root, o, lambda: False, of.LABEL_MIN_SHOWN_S + 0.1)
        # la tecla «3» queda apretada: Windows la repite 30 veces por segundo, sin soltarla
        t0 = time.time()
        while time.time() - t0 < 1.0:
            _key(root, o, "3", release=False)
            _pump(root, o, lambda: False, 0.03)
        assert calls["patch"] == [base]  # una sola alerta marcada, una sola vez
        assert o._sel_alert()["id"] == base + 1
        # se suelta y se aprieta de nuevo: la siguiente
        o._on_key_up(types.SimpleNamespace(char="3", keysym="3", widget=root))
        _key(root, o, "3")
        assert _pump(root, o, lambda: len(calls["patch"]) == 2) and calls["patch"][1] == base + 1
        # dos apretones seguidos (doble toque): el segundo caería en la alerta que recién aparece, sin verla
        assert _pump(root, o, lambda: o._sel_alert()["id"] == base + 2)
        _pump(root, o, lambda: False, of.LABEL_MIN_SHOWN_S + 0.1)
        _key(root, o, "1")
        _key(root, o, "2")  # (el pedido de la anterior todavía viaja: no se manda otro)
        assert _pump(root, o, lambda: o._sel_alert()["id"] == base + 3)
        _key(root, o, "4")  # (recién apareció)
        _pump(root, o, lambda: False, 0.2)
        assert calls["patch"] == [base, base + 1, base + 2] and events[base + 2]["label"] == "hurto"
        assert events[base + 3]["label"] is None
    finally:
        o.player.clear()
        root.destroy()
        for eid in events:
            (Path(tempfile.gettempdir()) / f"vigia_clip_{eid}.mp4").unlink(missing_ok=True)


def test_si_no_se_pudo_marcar_avisa_sin_frenar_todo(tmp_path):
    import agent.oficina as of
    root, o, events, calls, _started, base = _alertas(tmp_path)
    try:
        _pump(root, o, lambda: False, of.LABEL_MIN_SHOWN_S + 0.1)
        calls["fail"] = True
        _key(root, o, "3")
        assert _pump(root, o, lambda: bool(calls["toasts"]))
        text, kw = calls["toasts"][0]
        assert "No se pudo marcar la alerta" in text and kw.get("kind") == "error"
        assert calls["errors"] == []  # (sin el cartel que hay que cerrar con un clic)
        assert o._sel_alert()["id"] == base and events[base]["label"] is None  # sigue ahí, para probar de nuevo
        calls["fail"] = False
        _key(root, o, "3")
        assert _pump(root, o, lambda: events[base]["label"] == "normal")
    finally:
        o.player.clear()
        root.destroy()
        for eid in events:
            (Path(tempfile.gettempdir()) / f"vigia_clip_{eid}.mp4").unlink(missing_ok=True)


def test_la_ia_no_arranca_con_cada_alerta_que_se_pasa_de_largo(tmp_path):
    from agent import alerta_video as av
    root, o, events, calls, started, base = _alertas(tmp_path)
    try:
        # se pasa por cuatro alertas, medio segundo cada una: el clip se abre, la IA no llega a arrancar
        for i in range(4):
            o.al_tree.selection_set(str(base + i))
            root.update()
            assert _pump(root, o, lambda: o._al_shown == base + i and o.player.reader is not None, 3.0)
            _pump(root, o, lambda: False, 0.15)
        assert started == []
        # en la que se queda mirando, arranca sola
        assert _pump(root, o, lambda: len(started) == 1, av.AI_DELAY_MS / 1000 + 2.0)
        assert _pump(root, o, lambda: o.player.ai_done, 3.0)
    finally:
        o.player.clear()
        root.destroy()
        for eid in events:
            (Path(tempfile.gettempdir()) / f"vigia_clip_{eid}.mp4").unlink(missing_ok=True)


def test_los_clips_ya_vistos_no_se_juntan_en_el_disco(tmp_path):
    import agent.oficina as of
    now = time.time()
    for i in range(12):
        p = tmp_path / f"vigia_clip_{1000 + i}.mp4"
        p.write_bytes(b"x")
        os.utime(p, (now - i * 60, now - i * 60))  # (el 1000 es el más nuevo)
    old_part = tmp_path / "vigia_clip_77.123.456.part"
    old_part.write_bytes(b"x")
    os.utime(old_part, (now - 3600, now - 3600))
    (tmp_path / "vigia_clip_78.1.2.part").write_bytes(b"x")  # (una bajada en curso)
    (tmp_path / "otra_cosa.mp4").write_bytes(b"x")
    assert of.trim_clip_files(keep=5, folder=tmp_path) == 8
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == ["otra_cosa.mp4", "vigia_clip_1000.mp4", "vigia_clip_1001.mp4", "vigia_clip_1002.mp4",
                    "vigia_clip_1003.mp4", "vigia_clip_1004.mp4", "vigia_clip_78.1.2.part"]
