"""Cosas que el detector confunde con personas (8 dic, Farmacia Pitagoras: alertas de «mano al bolsillo» y «mano en la
ropa» sobre una silla vacía y un exhibidor de cartón). Un gesto mueve la mano: si dentro del recuadro no cambió nada de
la imagen, o el modelo de postura no ve ahí a una persona, no hay alerta. Lo mismo para las reglas de zona."""

import json
import uuid as uuidlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core import synthetic
from core.analyzer import Analyzer
from core.detectors import Detection
from core.gestos import MANO_BOLSILLO, GestureConfig, GestureEngine
from core.rules import ZONA_RESTRINGIDA, RuleConfig, RuleEngine, parse_zones
from core.tracker import MOTION_WIDTH, CentroidTracker, Track
from tests.test_gestos import ALL, BBOX, POCKET_R, REACH_R, pose

H, W = 420, 200
SCRIPT = [pose()] * 10 + [pose(**REACH_R)] * 3 + [pose(rw=(95, 150), re=(70, 140))] + [pose(**POCKET_R)] * 8


class _Det:
    def detect(self, frame):
        return [Detection(BBOX, "persona", 0.6)]


class _Pose:
    def __init__(self, frames):
        self.frames = list(frames)

    def estimate(self, frame, bbox):
        return self.frames.pop(0) if self.frames else pose()


def run_analyzer(frames) -> list:
    an = Analyzer({"zones": [PISO], "gestures": {"enabled": list(ALL)}}, _Det(), pose=_Pose(SCRIPT))
    found = []
    for i in range(len(SCRIPT) + 2):
        found += an.process(frames(i), i * 0.2)
    return found, an


# una góndola que tapa toda la imagen: los gestos avisan solo con la persona dentro de una góndola marcada
PISO = {"name": "Góndola", "type": "shelf", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}


def test_el_seguimiento_mide_cuanto_cambia_la_imagen_dentro_de_cada_persona():
    tr = CentroidTracker()
    still = np.full((H, W, 3), 90, np.uint8)
    for i in range(12):
        tracks = tr.update([Detection(BBOX, "persona", 0.5)], i * 0.2, still)
    t = tracks[0]
    assert t.conf == 0.5
    assert t.motion is not None and t.motion < 0.005  # quieta: nada cambió
    tr2 = CentroidTracker()
    for i in range(12):
        tracks = tr2.update([Detection(BBOX, "persona", 0.9)], i * 0.2, synthetic.alive_frame(H, W, i))
    assert tracks[0].motion > 0.2  # algo se mueve
    # el primer segundo no hay contra qué comparar: no se decide nada
    tr3 = CentroidTracker()
    tracks = []
    for i in range(4):
        tracks = tr3.update([Detection(BBOX, "persona", 0.9)], i * 0.2, still)
    assert all(t.motion is None for t in tracks)
    # sin imagen (las pruebas de siempre, «Probar estos tiempos» sobre lo guardado) no se mide
    tr4 = CentroidTracker()
    for i in range(8):
        tracks = tr4.update([Detection(BBOX, "persona", 0.9)], i * 0.2)
    assert tracks[0].motion is None
    assert MOTION_WIDTH <= 256  # (barato: una imagen chica en gris)


def test_una_cosa_quieta_no_da_alerta_de_gesto_aunque_la_postura_lo_parezca():
    found, an = run_analyzer(lambda i: np.full((H, W, 3), 90, np.uint8))
    assert found == []  # la silla: la «postura» hace el gesto, pero en la imagen no se movió nada
    why = an.engine.gestures.summary(next(iter(an.engine.gestures.people)))["suppressed"]
    assert any("no se movió nada" in k for k in why)
    # la misma postura con una imagen que cambia (una persona de verdad): da la alerta
    found, _an = run_analyzer(lambda i: synthetic.alive_frame(H, W, i))
    assert [f.type for f in found] == [MANO_BOLSILLO]
    feats = found[0].features
    assert feats["img_motion"] > 0.02 and feats["det_conf"] == pytest.approx(0.6)


def feed(eng, frames, person=None, motion=0.3, fps=5.0):
    hits, ts = [], 0.0
    for kp in frames:
        hits += eng.step(1, kp, BBOX, ts, near_shelf=True, at_checkout=False, staff=False, motion=motion,
                         person=person)
        ts += 1.0 / fps
    return hits


def test_la_postura_tiene_que_ver_una_persona():
    cfg = GestureConfig(enabled=list(ALL))
    assert feed(GestureEngine(cfg), SCRIPT, person=0.3) == []  # el modelo de postura casi no ve a nadie ahí
    eng = GestureEngine(cfg)
    feed(eng, SCRIPT, person=0.3)
    assert any("postura no ve una persona" in k for k in eng.summary(1)["suppressed"])
    hits = feed(GestureEngine(cfg), SCRIPT, person=0.85)
    assert [h.type for h in hits] == [MANO_BOLSILLO] and hits[0].features["pose_person"] == pytest.approx(0.85)
    # sin las medidas (un agente viejo, las pruebas de siempre) no se descarta nada
    assert [h.type for h in feed(GestureEngine(cfg), SCRIPT, person=None, motion=None)] == [MANO_BOLSILLO]


def test_una_cosa_quieta_no_da_alerta_de_zona_hasta_que_se_mueve():
    zones = parse_zones([{"name": "Depósito", "type": "restricted", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}])
    cfg = RuleConfig(enabled_rules=[ZONA_RESTRINGIDA])

    def run(motions):
        eng = RuleEngine(zones, cfg)
        t = Track(id=1, bbox=(50.0, 50.0, 150.0, 350.0), label="persona", first_ts=0.0, last_ts=0.0, hits=5)
        out = []
        for i, m in enumerate(motions):
            t.last_ts, t.motion = i * 0.2, m
            out += [e for e in eng.update([t], i * 0.2, (W, H)) if e.type == ZONA_RESTRINGIDA]
        return out

    assert run([0.0] * 60) == []  # 12 s quieta: una cosa
    assert len(run([0.0] * 30 + [0.2] + [0.0] * 29)) == 1  # quieta y después se mueve: una persona, avisa ahí
    assert len(run([None] * 60)) == 1  # sin medida (como antes): avisa


def test_el_modelo_de_postura_da_poco_puntaje_donde_no_hay_nadie():
    model = Path(__file__).resolve().parent.parent / "models" / "postura.onnx"
    if not model.exists():
        pytest.skip("sin el modelo de postura")
    from core.pose import PoseEstimator, look

    est = PoseEstimator(model)
    frame = np.full((360, 640, 3), 120, np.uint8)
    frame[150:330, 260:330] = (40, 40, 40)  # una caja oscura del tamaño de una persona
    _kp, score = est.estimate(frame, (250.0, 140.0, 340.0, 340.0), with_score=True)
    assert score is not None and score < GestureEngine.PERSON_MIN
    t = Track(id=1, bbox=(250.0, 140.0, 340.0, 340.0), label="persona", first_ts=0.0, last_ts=0.0, hits=3)
    look(est, frame, [t])
    assert t.kpts_score is not None and t.kpts_score < GestureEngine.PERSON_MIN


@pytest.fixture
def admin_app(tmp_path, db_url):
    from server.main import Settings, create_app

    app = create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password="clave-admin-123",
                              serve_public=False))
    with TestClient(app) as c:
        assert c.post("/api/login", json={"username": "admin", "password": "clave-admin-123"}).status_code == 200
        yield app, c


def test_el_servidor_guarda_las_medidas_nuevas_para_estudiarlas(admin_app):
    app, admin = admin_app
    cid = admin.post("/api/clients", json={"name": "Farmacia"}).json()["id"]
    ag = admin.post("/api/agents", json={"client_id": cid, "name": "PC"}).json()
    cam = admin.post("/api/cameras", json={"client_id": cid, "name": "Salón", "brand": "ip", "host": "dvr",
                                           "password": "x"}).json()
    meta = {"uuid": uuidlib.uuid4().hex, "camera_id": cam["id"], "type": "mano_bolsillo", "track_id": 3,
            "description": "Persona #3: posible ocultamiento", "occurred_at": "2026-12-08T08:44:05-03:00",
            "features": {"gesture_dwell_s": 0.6, "det_conf": 0.41, "img_motion": 0.07, "pose_person": 0.88,
                         "otra_cosa": 5},
            "alert": True}
    r = TestClient(app).post("/api/agent/events", headers={"X-Agent-Token": ag["token"]},
                             data={"meta": json.dumps(meta)},
                             files={"snapshot": ("s.jpg", b"\xff\xd8fakejpg", "image/jpeg")})
    assert r.status_code == 201, r.text
    f = admin.get(f"/api/events/{r.json()['id']}").json()["features"]
    assert f["det_conf"] == 0.41 and f["img_motion"] == 0.07 and f["pose_person"] == 0.88
    assert "otra_cosa" not in f
