"""Plan «Prevenir acoso» (21 dic, el dueño: «el plan de acoso de género, en las cámaras donde vamos a aplicar los filtros
faciales. Hay que identificar si una persona agarra a alguien o si la está intimidando. Irá siempre con filtro»).

- Las cámaras del plan miran agarres (golpes, empujón) e intimidación (core/agresion.py; tests/test_intimidacion.py) y son
  «de identidad reservada»: la máquina tapa las caras de cada cuadro apenas lo analizó y la foto y el clip de la alerta,
  la imagen de la cámara y el vivo salen de esa copia. Un cuadro que no pasó por el filtro no se guarda.
- El servidor no le da esas cámaras a una máquina o una app que no avisa que tapa las caras, guarda sus imágenes aparte
  de las de antes (sin tapar) y no acepta de ellas alertas, imágenes ni clips del grabador sin tapar.
- La app las muestra siempre con las caras tapadas y no les baja la grabación."""

import json
import types

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import agent.worker as worker_mod
from agent import nombres
from agent.live import LiveStreamer
from core import caras
from core.agresion import AggressionConfig
from core.analyzer import Analyzer
from core.detectors import Detection
from server.main import Settings, camera_private, create_app, private_path
from server.reporte import metrics_pdf
from server.services import notice_tag
from tests.test_gestos_agente import BBOX, CONN, FakeCap, FakePool, FakeTime, pose, provider

ADMIN = ("admin", "clave-admin-123")
HEAD = (76, 36, 124, 94)  # dónde queda la cabeza de la persona de `pose()` (x1, y1, x2, y2)
FEET = (60, 300, 140, 390)  # un pedazo de su cuerpo que no se tapa
INNER = (76, 56, 88, 90)  # un pedazo de la cara donde no se dibuja ni el recuadro ni el esqueleto
FAR_BOX = (150.0, 200.0, 196.0, 330.0)  # otra «persona» que el detector ve con poca confianza
ZONE = [{"name": "todo", "type": "restricted", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}]
PRIVATE = {"zones": ZONE, "rules": {"enabled_rules": ["zona_restringida"], "restricted_min_seconds": 0.4},
           "privacy": True}


def noise(seed=0, size=(420, 200)):
    """Un cuadro de puro ruido: lo tapado se nota porque ahí el ruido desaparece."""
    return np.random.default_rng(seed).integers(0, 255, (*size, 3), dtype=np.uint8)


def detail(img, box) -> float:
    """Cuánto detalle hay en un pedazo de la imagen (desvío de los píxeles): el ruido da ~70, lo tapado menos de 20."""
    x1, y1, x2, y2 = box
    return float(np.std(img[y1:y2, x1:x2].astype(np.float32)))


def scaled(box, img, base=(200, 420)):
    """El mismo pedazo en una imagen de otro tamaño (el cuadro del clip va achicado)."""
    fx, fy = img.shape[1] / base[0], img.shape[0] / base[1]
    return (int(box[0] * fx), int(box[1] * fy), int(box[2] * fx), int(box[3] * fy))


def decode(jpg):
    return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)


class Tunable:
    """Detector de prueba que acepta la confianza por llamada (como el de verdad): una persona segura y otra que solo
    aparece si se pide con poca confianza."""

    tunable, conf = True, 0.35

    def __init__(self):
        self.asked = []

    def detect(self, frame, conf=None, far=False):
        self.asked.append(conf)
        people = [Detection(BBOX, "persona", 0.9), Detection(FAR_BOX, "persona", 0.28)]
        return [d for d in people if d.conf >= (self.conf if conf is None else conf)]


class OnePose:
    """La postura de la persona segura (la de la izquierda); la otra no tiene."""

    def estimate(self, frame, bbox):
        return pose() if bbox[0] < 100 else None


def analyzer(config=PRIVATE):
    return Analyzer(config, Tunable(), pose=OnePose(), clip_pre=1, clip_post=1, clip_max=4)


# ---------------------------------------------------------------- en la máquina
def test_la_maquina_tapa_las_caras_antes_de_guardar_nada():
    an = analyzer()
    assert an.private
    findings = []
    for i in range(8):
        frame = noise(i)
        findings += an.process(frame, i * 0.2)
        assert an.public(frame) is an.shown and an.shown is not frame  # lo que sale: la copia tapada
    # la cara de la persona segura (por su postura) y la de la dudosa (la parte de arriba de su recuadro), tapadas
    assert detail(an.shown, HEAD) < 20 < 60 < detail(an.shown, FEET)
    far_head = (155, 200, 190, 225)
    assert detail(an.shown, far_head) < 25
    # para tapar se le pidió al detector con menos confianza; al seguimiento va solo la persona segura
    assert set(an.detector.asked) == {caras.BLUR_CONF}
    assert [t.bbox for t in an.last_tracks if t.visible] == [BBOX]
    # el cuadro guardado para el clip y la foto de la alerta salen de la copia tapada
    small = decode(an._buffer[-1][1])
    assert detail(small, scaled(HEAD, small)) < 25 < 50 < detail(small, scaled(FEET, small))
    assert findings and findings[0].type == "zona_restringida"
    photo = decode(findings[0].snapshot_jpg)
    # (la foto lleva el recuadro y el esqueleto dibujados encima; al costado de eso, la cara sigue tapada)
    assert detail(photo, INNER) < 25 < 45 < detail(photo, (20, 300, 38, 390))
    # un cuadro de un rato quieto no pasó por el detector: no se guarda; va de nuevo el último ya tapado
    before = an._buffer[-1][1]
    an.idle(noise(99), 3.0)
    assert an._buffer[-1] == (3.0, before)


def test_sin_el_plan_todo_sigue_como_siempre():
    an = analyzer({**PRIVATE, "privacy": False})
    frame = noise(1)
    for i in range(4):
        an.process(frame, i * 0.2)
    assert not an.private and an.shown is None and an.public(frame) is frame
    assert set(an.detector.asked) == {None}  # la confianza de la cámara, sin tocar
    small = decode(an._buffer[-1][1])
    assert detail(small, scaled(HEAD, small)) > 40
    an.idle(noise(5), 2.0)
    assert len(an._buffer) == 5


def test_si_el_filtro_falla_sale_toda_la_imagen_tapada():
    an = analyzer()

    def boom(*a, **k):
        raise RuntimeError("no anda")
    an.faces.apply = boom
    an.process(noise(2), 0.0)
    assert detail(an.shown, FEET) < 25 and detail(an.shown, HEAD) < 25  # nada reconocible, tampoco el cuerpo
    assert detail(caras.hide_all(noise(3)), (0, 0, 200, 420)) < 25


def test_prender_el_filtro_en_caliente_tira_lo_guardado_sin_tapar():
    an = analyzer({**PRIVATE, "privacy": False})
    for i in range(5):
        an.process(noise(i), i * 0.2)
    assert len(an._buffer) == 5 and not an.private
    assert an.set_privacy(True) is True and len(an._buffer) == 0 and an._pending == [] and an.public(noise()) is None
    an.process(noise(7), 1.2)
    assert detail(an.shown, HEAD) < 20
    assert an.set_privacy(False) is False and an.shown is None


class FakeClient:
    def __init__(self):
        self.previews, self.live_urls, self.uploads = [], [], []

    def preview(self, cam_id, jpg, faces=False):
        self.previews.append((cam_id, jpg, faces))

    def live_upload_url(self, cam_id, faces=False):
        self.live_urls.append(faces)
        return f"/sube/{cam_id}{'-r' if faces else ''}"

    def upload_bytes(self, url, data, content_type):
        self.uploads.append((url, data))


def make_worker(tmp_path, analysis, client, **extra):
    cfg = {"id": 1, "name": "Andén", "client_name": "Terminal", "connection": {**CONN, "nvr_clips": True},
           "analysis": analysis, **extra}
    return worker_mod.CameraWorker(cfg, Tunable(), None, worker_mod.Outbox(tmp_path, None), client, FakePool(),
                                   {"clip_pre_seconds": 1, "clip_post_seconds": 1, "clip_max_seconds": 3})


def test_de_la_camara_solo_salen_imagenes_tapadas(tmp_path, monkeypatch):
    clock = FakeTime()
    monkeypatch.setattr(worker_mod, "time", clock)
    provider(monkeypatch, OnePose())
    monkeypatch.setattr(worker_mod, "PREVIEW_EVERY_SECONDS", 0.5)
    client = FakeClient()
    w = make_worker(tmp_path, {**PRIVATE, "agresion": AggressionConfig.for_plans(harassment=True).to_dict(True)},
                    client, private=True)
    assert w.analyzer.private and w.status()["faces"] is True
    w.live.extend(60)
    sent = []
    monkeypatch.setattr(LiveStreamer, "_send", lambda self, img, faces=False: sent.append((img, faces)) or
                        self._busy.release())
    w._read_loop(FakeCap(clock, 75))  # 3 s
    # la imagen de la cámara: la tapada, y marcada así para el servidor
    jobs = [(fn, args) for fn, args in w.clip_pool.jobs if fn == w._send_preview]
    assert jobs and all(args[1] is True for _fn, args in jobs)
    img = decode(jobs[-1][1][0])
    assert detail(img, HEAD) < 25 < 50 < detail(img, FEET)
    # el vivo: lo mismo
    assert sent and all(faces for _img, faces in sent) and w.live.faces is True
    assert detail(sent[-1][0], INNER) < 25
    # las alertas van marcadas (el servidor no acepta de esta cámara una sin la marca) y con la foto tapada
    metas = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("*/meta.json"))]
    assert metas and all(m.get("faces") is True for m in metas)
    # el clip del grabador (con las caras a la vista) no se pide
    asked = []
    monkeypatch.setattr(worker_mod.grabador, "recorder_of", lambda cam: asked.append(cam))
    f = types.SimpleNamespace(wall_time=object(), ts=1.0, bbox=BBOX, frame_size=(200, 420))
    w._ask_recorder(types.SimpleNamespace(uuid="x", frames=[], start_ts=0.0, end_ts=2.0), [("x", f)])
    assert asked == []


def test_poner_y_sacar_el_plan_rige_sin_cortar_el_video(tmp_path, monkeypatch):
    clock = FakeTime()
    monkeypatch.setattr(worker_mod, "time", clock)
    provider(monkeypatch, OnePose())
    client = FakeClient()
    plain = {**PRIVATE, "privacy": False}
    w = make_worker(tmp_path, plain, client)
    w._read_loop(FakeCap(clock, 25))
    assert not w.analyzer.private and "faces" not in w.status()
    w.update_analysis(PRIVATE)  # (se le puso «Prevenir acoso»)
    w._read_loop(FakeCap(clock, 25))
    assert w.analyzer.private and w.live.faces is True
    small = decode(w.analyzer._buffer[0][1])
    assert detail(small, scaled(HEAD, small)) < 25  # de lo de antes no quedó nada guardado
    w.update_analysis(plain)
    w._read_loop(FakeCap(clock, 25))
    assert not w.analyzer.private and w.live.faces is False


def test_el_vivo_tapado_va_a_otro_archivo():
    client = FakeClient()
    ls = LiveStreamer(7, "Andén", client)
    ls._busy.acquire()
    ls._send(noise(1), False)
    ls.set_faces(True)
    assert ls._url is None  # (hay que pedir el link de nuevo: el de identidad reservada es otro)
    ls._busy.acquire()
    ls._send(noise(2), True)
    assert client.live_urls == [False, True] and [u for u, _d in client.uploads] == ["/sube/7", "/sube/7-r"]


# ---------------------------------------------------------------- la app
def test_una_foto_suelta_vuelve_con_las_caras_tapadas(monkeypatch):
    shot = noise(4)
    monkeypatch.setattr(nombres, "grab_frame", lambda conn: shot)
    hidden = []

    def agent(private_view, private_list=False, live=None):
        return types.SimpleNamespace(
            live_frame=lambda cid: live, is_private=lambda cid: private_list,
            client=types.SimpleNamespace(view=lambda ids: [{"id": ids[0], "connection": {}, "private": private_view}]),
            hide_faces=lambda f: hidden.append(f) or caras.hide_all(f))

    frame, private = nombres.snap(agent(False), 3)
    assert frame is shot and private is False and hidden == []
    frame, private = nombres.snap(agent(True), 3)
    assert private is True and frame is not shot and hidden == [shot]
    # el cuadro de «En vivo» de una cámara que la lista ya da por reservada también se tapa
    frame, private = nombres.snap(agent(False, private_list=True, live=shot), 3)
    assert private is True and frame is not shot
    # con el detector y la postura de verdad de por medio: la cabeza queda tapada
    out = caras.censor_photo(shot, Tunable(), types.SimpleNamespace(
        estimate_many=lambda f, boxes: [pose() if b[0] < 100 else None for b in boxes]))
    assert detail(out, HEAD) < 20 < 60 < detail(out, FEET)
    # si no se puede tapar, la foto no sale tal cual
    broken = types.SimpleNamespace(tunable=True, conf=0.35, detect=lambda *a, **k: 1 / 0)
    assert detail(caras.censor_photo(shot, broken), FEET) < 25


def test_en_vivo_se_ve_siempre_con_las_caras_tapadas():
    from agent.__main__ import Agent
    from agent.vista import AIViewWorker, PrivateViewWorker, RemoteView, ViewWorker
    from tests.test_ver_con_ia import CFG

    ag = Agent.__new__(Agent)
    ag.beat, ag.server = (lambda cid: {}), "http://x"
    ag._detector = lambda kind, cfg: None
    private = {**CFG, "private": True}
    assert isinstance(ag._viewer(private, True), PrivateViewWorker)  # «Ver con la IA»: el video, con el filtro
    assert isinstance(ag._viewer({**private, "analyzed": True}, False), RemoteView)  # la imagen de la máquina (tapada)
    assert isinstance(ag._viewer(private, False), PrivateViewWorker)  # nunca el video tal cual
    assert type(ag._viewer(CFG, True)) is AIViewWorker and type(ag._viewer(CFG, False)) is ViewWorker
    # una cámara de identidad reservada no da su cuadro sin tapar para marcar zonas
    ag._catalog = [{"id": 7, "private": True}, {"id": 8}]
    ag.viewers = {7: types.SimpleNamespace(state="en_linea", raw=noise(1)),
                  8: types.SimpleNamespace(state="en_linea", raw=noise(2))}
    assert ag.live_frame(7) is None and ag.live_frame(8) is not None and ag.is_private(7) and not ag.is_private(8)


def test_en_la_app_no_pide_zonas_ni_abre_lo_que_muestra_sin_tapar():
    """Una cámara que mide solo «Prevenir acoso» mira toda la imagen: no le faltan zonas. Y lo que mostraría su video
    sin tapar (la ventana de prueba, bajar la grabación) no se abre."""
    import agent.oficina as of
    from test_app_facil import EN_LINEA, _cam, _oficina

    client = {"id": 3, "name": "Terminal", "plans": ["acoso"]}
    cam = _cam(measures=["acoso"], private=True)
    o = _oficina([cam], client=client)
    step, ready = o._next_step(cam, client)
    assert step.startswith("No le hacen falta zonas") and not ready and not of.needs_zones(["acoso", "violencia"])
    assert of.needs_zones(["acoso", "comercio"]) and of.needs_zones(["hurto"])
    o.set_analyze(None)  # sin la pregunta de «no tiene zonas marcadas»
    assert o.posts[0] == ("/api/cameras/analyze", {"camera_ids": [1], "analyze": True})
    assert not [m for m in o.said if m[0] == "pregunta"]
    # analizándose: «Lista» recién cuando la máquina avisa que tapa las caras
    on = _cam(measures=["acoso"], private=True, analyzed=True, agent_id=7, status=EN_LINEA)
    assert "todavía no avisó que tapa las caras" in o._next_step(on, client)[0]
    assert o._next_step({**on, "faces_ok": True}, client) == ("Lista: se analiza en una máquina y da alertas y "
                                                              "métricas.", True)
    # «Alertas que da…»: sus alertas van con el plan (antes decía «no da alertas, solo cuenta»)
    o.tk = o.ttk = None
    o._target_cameras = lambda: ([cam], False)
    o.said.clear()
    o.alerts_dialog()
    assert "van con el plan" in o.said[-1][1] and "solo cuenta" not in o.said[-1][1]
    # la ventana de prueba y la grabación del grabador muestran el video sin tapar: no se abren
    o.said.clear()
    o.tune_dialog(cam, pick=False)
    assert o.said[-1][0] == "info" and "identidad reservada" in o.said[-1][1]
    o.said.clear()
    o.cam_tree = types.SimpleNamespace(selection=lambda: ("1",))
    o.agent_of = lambda: object()
    o.recording_dialog()
    assert "No se baja la grabación de «Cámara 1»" in o.said[-1][1]


def test_la_app_nombra_el_plan_y_avisa_de_que_avisa():
    import agent.oficina as of

    assert of.PLAN_NAMES["acoso"] == "Prevenir acoso" and of.TYPE_NAMES["intimidacion"] == "Posible intimidación"
    assert of.label_name("hurto", "intimidacion") == "Confirmada"
    client = {"id": 1, "plans": ["acoso"]}
    cam = {"id": 9, "client_id": 1, "plans": None, "measures": ["acoso"], "zones": [], "private": True}
    assert of.camera_warns(cam, client)[0] == ["Agarres e intimidación"]
    assert "✔" in of.private_text({**cam, "faces_ok": True}) and "Identidad reservada" in of.private_text(cam)
    assert "todavía no" in of.private_text({**cam, "analyzed": True})
    # el clip de sus alertas es siempre el de la máquina: la app no espera uno del grabador
    assert not of.asks_recorder({**cam, "nvr_clips": True}) and of.asks_recorder({"id": 1, "nvr_clips": True})


# ---------------------------------------------------------------- el servidor
@pytest.fixture
def app(tmp_path, db_url):
    return create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1],
                               serve_public=False))


def cam_body(cid, name, **kw):
    return {"client_id": cid, "name": name, "brand": "ip", "host": "dvr", "password": "x", **kw}


JPG = cv2.imencode(".jpg", np.zeros((40, 60, 3), np.uint8))[1].tobytes()


def event(cam_id, uuid, kind="intimidacion", **extra):
    return {"meta": json.dumps({"uuid": uuid, "camera_id": cam_id, "type": kind, "description": "x",
                                "track_id": 1, "video_ts": 1.0, "bbox": [1, 2, 3, 4], "frame_size": [60, 40],
                                "features": {}, **extra})}


def test_el_plan_en_el_servidor(app):
    with TestClient(app) as a:
        a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        term = a.post("/api/clients", json={"name": "Terminal", "plans": ["acoso", "comercio"]}).json()
        assert sorted(term["plans"]) == ["acoso", "comercio"]
        kiosco = a.post("/api/clients", json={"name": "Kiosco", "plans": ["hurto"]}).json()["id"]
        ag = a.post("/api/agents", json={"name": "central", "client_id": None}).json()
        old = {"X-Agent-Token": ag["token"]}  # una máquina sin actualizar: no avisa que tapa las caras
        new = {**old, "X-Vigia-Caps": "caras"}
        mk = lambda cid, n, **kw: a.post("/api/cameras", json=cam_body(cid, n, agent_id=ag["id"], **kw)).json()  # noqa: E731
        anden = mk(term["id"], "Andén", nvr_clips=True)
        conteo = mk(term["id"], "Conteo", plans=["comercio"])
        otra = mk(kiosco, "Kiosco")
        assert anden["private"] is True and anden["has_preview"] is False and "private" not in conteo

        # la máquina actualizada recibe la cámara: agarres e intimidación, caras tapadas, sin el clip del grabador
        cfg = {x["id"]: x for x in a.get("/api/agent/config", headers=new).json()["cameras"]}
        x = cfg[anden["id"]]
        assert x["private"] is True and x["analysis"]["privacy"] is True and x["metrics_only"] is False
        assert x["connection"]["nvr_clips"] is False
        kinds = AggressionConfig.from_dict(x["analysis"]["agresion"]).enabled
        assert kinds == ("agarre", "golpe", "empujon", "intimidacion")
        assert "privacy" not in cfg[conteo["id"]]["analysis"] and "private" not in cfg[otra["id"]]
        # la que no avisa que las tapa no la recibe (ni en la lista de sus cámaras: no pide la configuración de más)
        cfg = {x["id"] for x in a.get("/api/agent/config", headers=old).json()["cameras"]}
        assert cfg == {conteo["id"], otra["id"]}
        st = a.post("/api/agent/status", headers=old, json={"cameras": []}).json()
        assert st["cameras"] == sorted(cfg)
        assert anden["id"] in a.post("/api/agent/status", headers=new, json={"cameras": []}).json()["cameras"]

        # la imagen de la cámara: solo tapada, y aparte de la de antes
        up = lambda h, **p: a.post(f"/api/agent/cameras/{anden['id']}/preview", headers=h, params=p,  # noqa: E731
                                   files={"image": ("p.jpg", JPG, "image/jpeg")})
        assert up(old).status_code == 409 and up(new).status_code == 409  # (sin la marca de «tapada»)
        assert a.get(f"/api/cameras/{anden['id']}/preview", follow_redirects=False).status_code == 404
        assert up(new, faces=1).status_code == 200
        assert a.get(f"/api/cameras/{anden['id']}/preview", follow_redirects=False).status_code in (302, 307)
        cams = {c["id"]: c for c in a.get("/api/cameras").json()}
        assert cams[anden["id"]]["has_preview"] is True and cams[anden["id"]]["private"] is True
        # el vivo: igual
        live = lambda h, **p: a.post(f"/api/agent/cameras/{anden['id']}/live-url", headers=h, params=p)  # noqa: E731
        assert live(old).status_code == 409 and live(new).status_code == 409
        assert "-r.jpg" in live(new, faces=1).json()["upload_url"]
        assert "-r" not in a.post(f"/api/agent/cameras/{otra['id']}/live-url", headers=old).json()["upload_url"]

        # las alertas: solo las que la máquina armó con las caras tapadas
        post = lambda h, m: a.post("/api/agent/events", headers=h, data=m,  # noqa: E731
                                   files={"snapshot": ("s.jpg", JPG, "image/jpeg")})
        assert post(new, event(anden["id"], "a1")).status_code == 409
        assert post(old, event(anden["id"], "a2", faces=True)).status_code == 409
        assert post(new, event(anden["id"], "a3", faces=True)).status_code == 201
        assert post(new, event(anden["id"], "a4", kind="agresion", faces=True)).status_code == 201
        assert post(old, event(otra["id"], "b1", kind="mano_bolsillo")).status_code == 201  # las demás, como siempre
        # el clip del grabador no reemplaza al de la máquina
        r = a.post("/api/agent/events/a3/clip-upload", headers=new, json={"replace": True})
        assert r.status_code == 409
        assert a.post("/api/agent/events/a3/clip-upload", headers=new).status_code == 200
        ev = {e["type"]: e for e in a.get("/api/events", params={"client_id": term["id"]}).json()["items"]}
        assert set(ev) == {"intimidacion", "agresion"} and ev["intimidacion"]["severity"] == "media"

        # quien mira: la app de antes no recibe la cámara; la ventana de prueba no la abre nunca
        user = a.post("/api/agent/session", json={}).json()
        pc_old = {"X-Agent-Token": user["token"]}
        pc_new = {**pc_old, "X-Vigia-Caps": "caras"}
        ids = [anden["id"], otra["id"]]
        seen = a.post("/api/agent/view", headers=pc_old, json={"camera_ids": ids}).json()["cameras"]
        assert [c["id"] for c in seen] == [otra["id"]]
        seen = {c["id"]: c for c in a.post("/api/agent/view", headers=pc_new, json={"camera_ids": ids}).json()["cameras"]}
        assert seen[anden["id"]]["private"] is True and "private" not in seen[otra["id"]]
        cat = {c["id"]: c for c in a.get("/api/agent/catalog", headers=pc_new).json()["cameras"]}
        assert cat[anden["id"]]["private"] is True and "private" not in cat[otra["id"]]
        assert a.post("/api/agent/tune", headers=pc_new, json={"camera_id": anden["id"]}).status_code == 409
        assert a.post("/api/agent/tune", headers=pc_new, json={"camera_id": otra["id"]}).status_code == 200

        # los números y el PDF nombran el plan y la intimidación, sin «hurto»
        stats = a.get("/api/stats", params={"client_id": term["id"], "days": 7}).json()
        assert stats["security"]["by_type"] == {"intimidacion": 1, "agresion": 1} and stats["theft"]["total"] == 0
        r = a.get("/api/metrics/report.pdf", params={"client_id": term["id"], "days": 7, "borrador": 1})
        assert r.status_code == 200 and r.content[:4] == b"%PDF"

        # sacarle el plan a la cámara: vuelve a ser una cámara común (y la máquina vieja la recibe)
        # (una app que no conoce el plan no se lo saca sin querer: el servidor lo conserva)
        a.post("/api/cameras/plans", json={"camera_ids": [anden["id"]], "plans": ["comercio"]})
        assert anden["id"] not in {x["id"] for x in a.get("/api/agent/config", headers=old).json()["cameras"]}
        a.post("/api/cameras/plans", json={"camera_ids": [anden["id"]], "plans": ["comercio"],
                                           "known_plans": ["hurto", "comercio", "acoso"]})
        assert anden["id"] in {x["id"] for x in a.get("/api/agent/config", headers=old).json()["cameras"]}
        assert up(old).status_code == 200


def test_las_alarmas_del_grabador_no_sirven_en_una_camara_reservada(app):
    with TestClient(app) as a:
        a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid = a.post("/api/clients", json={"name": "Plaza", "plans": ["hurto", "acoso"]}).json()["id"]
        ag = a.post("/api/agents", json={"name": "central", "client_id": None}).json()
        h = {"X-Agent-Token": ag["token"], "X-Vigia-Caps": "caras"}
        cam = a.post("/api/cameras", json=cam_body(cid, "Plaza", agent_id=ag["id"], mode="alarmas_equipo")).json()
        r = a.post("/api/agent/alarms", headers=h, json={"camera_id": cam["id"], "event_type": "VMD",
                                                         "occurred_at": "2026-12-21T10:00:00-03:00"})
        # (el clip de una alarma se baja del grabador, con las caras a la vista: se descarta sin bajarlo)
        assert r.status_code == 201 and r.json() == {"result": "identidad_reservada"}
        assert a.get("/api/agent/alarms/next", headers=h).status_code == 204
        # ni una alerta a mano ni un ejemplo de la ventana de prueba, que traerían la foto sin tapar
        files = {"snapshot": ("f.jpg", JPG, "image/jpeg")}
        meta = {"camera_id": cam["id"], "type": "agresion"}
        assert a.post("/api/events/manual", data={"meta": json.dumps(meta)}, files=files).status_code == 409
        meta = {"camera_id": cam["id"], "uuid": "a" * 20, "type": "agresion", "label": "normal", "features": {}}
        assert a.post("/api/training/samples", data={"meta": json.dumps(meta)}, files=files).status_code == 409


def test_nombres_del_plan():
    assert notice_tag("intimidacion") == "Posible intimidación"
    plaza = types.SimpleNamespace(plans=["acoso", "hurto"])
    assert camera_private(types.SimpleNamespace(plans=None), plaza)
    assert not camera_private(types.SimpleNamespace(plans=["hurto"]), plaza)
    assert not camera_private(types.SimpleNamespace(plans=None), None)
    assert private_path("c3/previews/7.jpg") == "c3/previews/7-r.jpg"
    pdf = metrics_pdf("Terminal", ["acoso"], __import__("datetime").date(2026, 12, 14),
                      __import__("datetime").date(2026, 12, 20),
                      {"total": {}, "by_day": [], "by_hour": [], "by_camera": [], "check": {}, "station": {}},
                      None, {"intimidacion": {"hurto": 1, "normal": 2}, "agresion": {"sin_etiqueta": 1}})
    assert pdf[:4] == b"%PDF"
