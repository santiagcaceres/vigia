"""Alertas que llevan el mismo video (7 dic, el dueño: «hay alertas que me las pone doble: le di normal a esta y abajo me
salió el mismo clip repetido»). Las máquinas juntan en un clip las alertas que caen mientras se graba (30 nov,
`Analyzer.merge_clips`): la persona #925 de «Gondolas 3» dio bolsillo, ropa y bolsillo en 2 minutos y las tres llegaron
con el mismo video. Ahora van como una sola fila, con todos sus momentos, y se etiquetan juntas."""

import json
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
from fastapi.testclient import TestClient

from server.db import Event
from server.main import Settings, create_app

# (horas cerca de ahora: los números de «hoy» y «7 días» cuentan desde ahora)
BASE = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0) - timedelta(hours=2)


def at(hms: str) -> str:
    """«13:52:48» (o con milésimas) → esa hora de hace una hora más o menos, en ISO."""
    h, m, s = hms.split(":")
    return (BASE.replace(minute=0, second=0) + timedelta(minutes=(int(h) - 13) * 60 + int(m), seconds=float(s))
            ).isoformat()


JPG = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()


def _app(tmp_path, db_url, **kw):
    return create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password="clave-admin-123",
                               serve_public=False, **kw))


def _setup(c):
    c.post("/api/login", json={"username": "admin", "password": "clave-admin-123"})
    cl = c.post("/api/clients", json={"name": "Farmacia"}).json()
    ag = c.post("/api/agents", json={"name": "central", "client_id": None}).json()
    cams = [c.post("/api/cameras", json={"client_id": cl["id"], "agent_id": ag["id"], "name": n, "host": "h",
                                         "password": "x", "mode": "vivo"}).json() for n in ("Gondolas 3", "Caja")]
    return ag, cams


def _event(c, ag, cam, uid, at, kind="mano_bolsillo", track=925, clip_of=None):
    meta = {"uuid": uid, "camera_id": cam["id"], "type": kind, "severity": "alta", "description": f"{kind} #{track}",
            "track_id": track, "video_ts": 0.0, "occurred_at": at, "bbox": [1, 2, 3, 4], "frame_size": [640, 360],
            "features": {}, "alert": True, **({"clip_of": clip_of} if clip_of else {})}
    r = c.post("/api/agent/events", headers={"X-Agent-Token": ag["token"]}, data={"meta": json.dumps(meta)},
               files={"snapshot": ("s.jpg", JPG, "image/jpeg")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _clip(c, ag, uid, offset):
    h = {"X-Agent-Token": ag["token"]}
    up = c.post(f"/api/agent/events/{uid}/clip-upload", headers=h).json()
    c.put(up["upload_url"], content=b"mp4", headers={"Content-Type": "video/mp4"})
    assert c.post(f"/api/agent/events/{uid}/clip-done", headers=h,
                  json={"source": "buffer", "offset_s": offset}).status_code == 200


def test_la_maquina_dice_en_que_clip_cae_y_va_como_una_sola_alerta(tmp_path, db_url):
    """Como «Gondolas 3» el 7 dic: tres alertas de la misma persona en el mismo clip, y otra de otra cámara."""
    with TestClient(_app(tmp_path, db_url)) as c:
        ag, (g3, caja) = _setup(c)
        a = _event(c, ag, g3, "a" * 32, at("13:52:48"))
        b = _event(c, ag, g3, "b" * 32, at("13:53:41"), "mano_ropa", clip_of="a" * 32)
        d = _event(c, ag, g3, "d" * 32, at("13:54:13"), clip_of="a" * 32)
        other = _event(c, ag, caja, "e" * 32, at("13:55:00"), "mano_ropa", track=12)
        # ya desde que llegan (antes del clip): una fila por video
        res = c.get("/api/events", params={"label": "sin_etiqueta"}).json()
        assert res["total"] == 2 and [e["id"] for e in res["items"]] == [other, a]
        group = res["items"][1]["group"]
        assert [m["id"] for m in group] == [a, b, d] and [m["type"] for m in group] == ["mano_bolsillo", "mano_ropa",
                                                                                         "mano_bolsillo"]
        assert res["items"][0]["group"] is None
        assert c.get("/api/events", params={"agrupar": "false"}).json()["total"] == 4
        # el clip llega (el mismo video, cada una con su segundo)
        for uid, off in (("a" * 32, 65.8), ("b" * 32, 119.4), ("d" * 32, 151.4)):
            _clip(c, ag, uid, off)
        item = next(e for e in c.get("/api/events").json()["items"] if e["id"] == a)
        assert [m["clip_offset_s"] for m in item["group"]] == [65.8, 119.4, 151.4]
        # el clip que se ve: el de la última (en las de antes del 30 nov, el que llega hasta la última alerta)
        assert item["clip_url"] == f"/api/events/{d}/clip" and c.get(item["clip_url"]).status_code in (200, 307)
        # los números cuentan videos
        counts = c.get("/api/stats/alerts").json()["cameras"]
        assert counts[str(g3["id"])]["unreviewed"] == 1 and counts[str(g3["id"])]["week"] == 1
        assert c.get("/api/stats", params={"days": 30}).json()["total"] == 2
        # «Normal» en la fila: quedan las tres
        r = c.patch(f"/api/events/{a}", json={"label": "normal"}).json()
        assert r["label"] == "normal" and {m["label"] for m in r["group"]} == {"normal"}
        for eid in (a, b, d):
            assert c.get(f"/api/events/{eid}").json()["label"] == "normal"
        assert [e["id"] for e in c.get("/api/events", params={"label": "sin_etiqueta"}).json()["items"]] == [other]
        assert c.get("/api/stats/alerts").json()["cameras"][str(g3["id"])]["unreviewed"] == 0
        # etiquetar otra del grupo (una app vieja que la tenía en la lista) también las cambia a todas
        c.patch(f"/api/events/{d}", json={"label": "sospechoso"})
        assert {c.get(f"/api/events/{eid}").json()["label"] for eid in (a, b, d)} == {"sospechoso"}


def test_con_una_maquina_sin_actualizar_se_juntan_cuando_llega_el_clip(tmp_path, db_url):
    """Una máquina que no manda `clip_of`: el clip de las dos arranca en el mismo momento (la hora de la alerta menos
    su segundo en el clip). Otro clip de la misma cámara, más tarde, va aparte."""
    with TestClient(_app(tmp_path, db_url)) as c:
        ag, (g3, _caja) = _setup(c)
        a = _event(c, ag, g3, "a" * 32, at("13:52:48.158"))
        b = _event(c, ag, g3, "b" * 32, at("13:53:41.727"), "mano_ropa")
        later = _event(c, ag, g3, "c" * 32, at("14:10:00"), track=1000)
        assert c.get("/api/events").json()["total"] == 3  # (sin el clip todavía no se sabe)
        # alguien etiquetó una mirando la foto, antes de que llegara el clip
        c.patch(f"/api/events/{b}", json={"label": "normal"})
        _clip(c, ag, "a" * 32, 65.8)
        _clip(c, ag, "b" * 32, 119.4)  # 13:51:42,33 contra 13:51:42,36: el mismo video
        _clip(c, ag, "c" * 32, 20.0)
        res = c.get("/api/events").json()
        assert res["total"] == 2 and [e["id"] for e in res["items"]] == [later, a]
        assert [m["id"] for m in res["items"][1]["group"]] == [a, b]
        # sin revisar: el video, porque una de sus alertas no se revisó
        todo = c.get("/api/events", params={"label": "sin_etiqueta"}).json()["items"]
        assert [e["id"] for e in todo] == [later, a]


def test_las_alertas_de_antes_se_juntan_una_vez(tmp_path, db_url):
    """Las alertas que llegaron antes de esto: el cron de cada 5 minutos las junta una vez."""
    app = _app(tmp_path, db_url, cron_secret="cron")
    with TestClient(app) as c:
        ag, (g3, caja) = _setup(c)
        ids = [_event(c, ag, g3, u * 32, at) for u, at in (("a", at("13:52:48")), ("b", at("13:53:41")),
                                                            ("c", at("14:20:00")))]
        solo = _event(c, ag, caja, "d" * 32, at("13:52:48"))
        for u, off in (("a", 65.8), ("b", 119.4), ("c", 10.0), ("d", 65.8)):
            _clip(c, ag, u * 32, off)
        with app.state.Session() as s:  # (como estaban antes: sin grupo)
            for e in s.query(Event):
                e.clip_group = None
            s.commit()
        assert c.get("/api/events").json()["total"] == 4
        assert c.get("/api/cron/vigilante", headers={"Authorization": "Bearer cron"}).status_code == 200
        res = c.get("/api/events").json()
        assert res["total"] == 3
        with app.state.Session() as s:
            got = {e.id: e.clip_group for e in s.query(Event)}
        assert got == {ids[0]: ids[0], ids[1]: ids[0], ids[2]: None, solo: None}  # (otra cámara: aparte)
        # la segunda vez no hace nada
        with app.state.Session() as s:
            s.get(Event, ids[1]).clip_group = None
            s.commit()
        c.get("/api/cron/vigilante", headers={"Authorization": "Bearer cron"})
        with app.state.Session() as s:
            assert s.get(Event, ids[1]).clip_group is None


def test_el_cliente_ve_un_aviso_por_video(tmp_path, db_url):
    with TestClient(_app(tmp_path, db_url)) as c:
        ag, (g3, _caja) = _setup(c)
        a = _event(c, ag, g3, "a" * 32, at("13:52:48"))
        _event(c, ag, g3, "b" * 32, at("13:53:41"), "mano_ropa", clip_of="a" * 32)
        cl_id = g3["client_id"]
        c.post("/api/users", json={"username": "farmacia", "password": "Clave-larga-2026", "role": "cliente",
                                   "client_id": cl_id})
        u = TestClient(c.app)
        u.post("/api/login", json={"username": "farmacia", "password": "Clave-larga-2026"})
        res = u.get("/api/events").json()
        assert res["total"] == 1 and res["items"][0]["id"] == a and len(res["items"][0]["group"]) == 2
        assert u.get("/api/stats").json()["total"] == 1



def test_el_reproductor_marca_cada_alerta_del_video():
    """La app: la barra marca los tres momentos y el cartel sale en cada uno, con su nombre y su persona."""
    import agent.alerta_video as av
    from agent.oficina import group_text

    group = [{"id": 1, "type": "mano_bolsillo", "track_id": 925, "occurred_at": "2026-12-07T13:52:48Z",
              "clip_offset_s": 65.8, "bbox": [100, 50, 200, 300], "frame_size": [640, 360]},
             {"id": 2, "type": "mano_ropa", "track_id": 925, "occurred_at": "2026-12-07T13:53:41Z",
              "clip_offset_s": 119.4, "bbox": [300, 50, 400, 300], "frame_size": [640, 360]},
             {"id": 3, "type": "mano_bolsillo", "track_id": 925, "occurred_at": "2026-12-07T13:54:13Z",
              "clip_offset_s": None, "bbox": [1, 2, 3, 4], "frame_size": [640, 360]}]  # (sin su segundo todavía)
    e = {**group[0], "group": group}
    others = av.other_moments(e, 180.0)
    assert [(o[0], o[1]["id"], o[2]) for o in others] == [(119.4, 2, "Mano dentro de la ropa")]
    assert av.other_moments({"id": 1}, 180.0) == []
    img = np.zeros((360, 640, 3), np.uint8)
    # lejos de todas: sin cartel
    out = av.annotate(img.copy(), 90.0, [], [], [], "Mano al bolsillo", 65.8, True, e, others)
    assert out[:26].max() == 0
    # en la segunda: el cartel rojo arriba y el recuadro de esa persona (no el de la primera)
    out = av.annotate(img.copy(), 119.0, [], [], [], "Mano al bolsillo", 65.8, True, e, others)
    assert out[5, 5].tolist() == [0, 0, 170]
    assert out[150, 300].any() and not out[150, 100].any()
    text = group_text(e)
    assert "3 alertas de la persona #925" in text and "todas" in text and "en el" not in text  # (falta un segundo)
    group[2]["clip_offset_s"] = 151.4
    assert "3 alertas de la persona #925 en el 1:05, 1:59 y 2:31 (en rojo en la barra)" in group_text(e)
    assert group_text({"id": 1}) == ""
