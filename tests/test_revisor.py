"""Rol «Revisor de alertas» (22 dic, el dueño: «dos operadores… solamente para evaluar alertas»): en la app, la pestaña
«Alertas» y nada más. Mira la foto y el clip de las alertas de todos los clientes y dice qué fue cada una. El servidor le
niega todo lo demás, también lo que se agregue después (`REVIEWER_PATHS` es la lista de lo que puede)."""

import json
import os
import queue
import re
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.main import Settings, create_app

ADMIN = ("admin", "clave-admin-123")
REVI = ("Operador 9", "rambla-Prueba-48")
ROLES_APP = ["admin", "entrenador", "revisor", "vendedor", "cliente"]
JPG = cv2.imencode(".jpg", np.full((90, 160, 3), 90, np.uint8))[1].tobytes()


@pytest.fixture
def app(tmp_path, db_url):
    return create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1],
                               serve_public=False))


def _setup(app):
    """Admin, revisor, dos clientes con una cámara cada uno y una alerta (con su clip) en cada cámara."""
    a = TestClient(app)
    a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
    ag = a.post("/api/agents", json={"name": "central", "client_id": None}).json()
    cams, events = [], []
    for i, name in enumerate(("Almacén", "Farmacia")):
        cl = a.post("/api/clients", json={"name": name, "contact_email": "dueno@local.uy"}).json()
        cam = a.post("/api/cameras", json={"client_id": cl["id"], "agent_id": ag["id"], "name": f"Góndola {i + 1}",
                                           "brand": "hikvision", "host": "local.ddns.net", "rtsp_port": 5543,
                                           "username": "vigia", "password": "ClaveGrabador1", "mode": "vivo"})
        assert cam.status_code == 201, cam.text
        cams.append(cam.json())
        when = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=30 - i)
        meta = {"uuid": str(i) * 32, "camera_id": cams[-1]["id"], "type": "mano_bolsillo", "severity": "alta",
                "description": f"mano al bolsillo #{i}", "track_id": i, "video_ts": 0.0, "occurred_at": when.isoformat(),
                "bbox": [1, 2, 30, 40], "frame_size": [160, 90], "features": {}, "alert": True}
        h = {"X-Agent-Token": ag["token"]}
        r = a.post("/api/agent/events", headers=h, data={"meta": json.dumps(meta)},
                   files={"snapshot": ("s.jpg", JPG, "image/jpeg")})
        assert r.status_code == 201, r.text
        events.append(r.json()["id"])
        up = a.post(f"/api/agent/events/{meta['uuid']}/clip-upload", headers=h).json()
        a.put(up["upload_url"], content=b"mp4", headers={"Content-Type": "video/mp4"})
        assert a.post(f"/api/agent/events/{meta['uuid']}/clip-done", headers=h,
                      json={"source": "buffer", "offset_s": 10.0}).status_code == 200
    u = a.post("/api/users", json={"username": REVI[0], "password": REVI[1], "role": "revisor"})
    assert u.status_code == 201, u.text
    r = TestClient(app)
    assert r.post("/api/login", json={"username": REVI[0], "password": REVI[1]}).status_code == 200
    return a, r, cams, events, u.json()


def test_revisa_las_alertas_de_todos_los_clientes(app):
    a, r, cams, events, u = _setup(app)
    assert r.get("/api/me").json()["role"] == "revisor"
    res = r.get("/api/events", params={"label": "sin_etiqueta"}).json()
    assert res["total"] == 2 and {e["client_name"] for e in res["items"]} == {"Almacén", "Farmacia"}
    # la foto y el clip
    for what in ("snapshot", "clip"):
        assert r.get(f"/api/events/{events[0]}/{what}", follow_redirects=False).status_code in (200, 302, 307)
    # dice qué fue, y queda a su nombre
    done = r.patch(f"/api/events/{events[0]}", json={"label": "normal"})
    assert done.status_code == 200 and done.json()["label"] == "normal"
    from server.db import Event
    with app.state.Session() as s:
        assert s.get(Event, events[0]).labeled_by == u["id"]
    assert a.get("/api/events", params={"label": "sin_etiqueta"}).json()["total"] == 1
    # los clientes (para el filtro), sin contactos ni conexión
    clients = r.get("/api/clients").json()
    assert [c["name"] for c in clients] == ["Almacén", "Farmacia"]
    assert "dueno@local.uy" not in str(clients) and "web_username" not in clients[0]
    # las cámaras: las zonas y la sensibilidad (las usa el reproductor), sin nada de la conexión
    cam = r.get("/api/cameras").json()[0]
    assert {"zones", "detection", "nvr_clips", "has_source_url"} <= set(cam)
    assert "local.ddns.net" not in str(cam) and not {"host", "username", "has_password", "rtsp_port", "channel"} & set(cam)


def _needs_user(dep) -> bool:
    return any(d.call.__name__ == "current_user" or _needs_user(d) for d in dep.dependencies)


def test_todo_lo_demas_se_lo_niega_el_servidor(app):
    """Cada pedido del servidor que usa la sesión de una persona, uno por uno: 403 salvo lo de `REVIEWER_PATHS`."""
    from server.main import REVIEWER_PATHS

    a, r, cams, events, _ = _setup(app)
    tried, allowed = 0, set()
    for route in app.routes:
        dep = getattr(route, "dependant", None)
        if dep is None or not _needs_user(dep):
            continue
        path = re.sub(r"\{[^}]+\}", "1", route.path)
        for method in route.methods - {"HEAD", "OPTIONS"}:
            if REVIEWER_PATHS.match(path):
                allowed.add((method, route.path))
                continue
            res = r.request(method, path, **({} if method in ("GET", "DELETE") else {"json": {}}))
            assert res.status_code == 403, (method, path, res.status_code, res.text[:200])
            tried += 1
    assert tried > 90
    # de lo que está en la lista, lo que cambia algo de los clientes también se le niega
    writes = {(m, p) for m, p in allowed if m != "GET"}
    for method, path in writes - {("POST", "/api/me/password"), ("PATCH", "/api/events/{eid}"),
                                  ("POST", "/api/agent/session"), ("POST", "/api/app/crash")}:
        res = r.request(method, re.sub(r"\{[^}]+\}", "1", path), **({} if method == "DELETE" else {"json": {}}))
        assert res.status_code == 403, (method, path, res.status_code)
    assert len(a.get("/api/clients").json()) == 2 and len(a.get("/api/cameras").json()) == 2  # (todo sigue ahí)


def test_su_pc_solo_late_y_una_app_vieja_no_entra(app):
    _a, r, cams, _events, _u = _setup(app)
    old = r.post("/api/agent/session", json={})  # la app 1.63: no conoce el rol y mostraría todas las pestañas
    assert old.status_code == 409 and "1.64.0" in old.json()["detail"]
    ses = r.post("/api/agent/session", json={"known_roles": ROLES_APP})
    assert ses.status_code == 200, ses.text
    pc = TestClient(app, headers={"X-Agent-Token": ses.json()["token"]})
    st = pc.post("/api/agent/status", json={"cameras": []})
    assert st.status_code == 200 and "alerts_rev" in st.json() and st.json()["cameras"] == []
    assert pc.get("/api/agent/config").status_code == 200
    assert pc.put("/api/agent/watch", json={"camera_ids": [cams[0]["id"]]}).json()["camera_ids"] == []
    # ni la lista de cámaras, ni su conexión (trae la clave del grabador), ni subir nada
    for method, path, body in [("get", "/api/agent/catalog", None), ("post", "/api/agent/view", {"camera_ids": [1]}),
                               ("post", "/api/agent/tune", {"camera_id": cams[0]["id"]}),
                               ("post", f"/api/agent/cameras/{cams[0]['id']}/stream-url", {}),
                               ("post", "/api/agent/metrics", {"buckets": []}), ("post", "/api/agent/events", None),
                               ("get", "/api/agent/alarms/next", None), ("get", "/api/agent/jobs", None)]:
        res = getattr(pc, method)(path, **({"json": body} if body is not None else {}))
        assert res.status_code == 403, (path, res.status_code, res.text)


def test_cambiar_el_rol(app):
    a, r, cams, _events, u = _setup(app)
    # una app que no conoce «revisor» lo guardaría como «Operador»: el servidor lo conserva
    old = a.put(f"/api/users/{u['id']}", json={"username": REVI[0], "role": "entrenador", "active": True,
                                               "known_roles": ["admin", "entrenador", "vendedor", "cliente"]})
    assert old.status_code == 200 and old.json()["role"] == "revisor"
    assert r.get("/api/me").status_code == 200
    # la nueva sí lo cambia; y un operador que pasa a revisor pierde la sesión de operador y suelta sus cámaras
    body = {"username": REVI[0], "active": True, "known_roles": ROLES_APP}
    assert a.put(f"/api/users/{u['id']}", json={**body, "role": "entrenador"}).json()["role"] == "entrenador"
    op = TestClient(app)
    op.post("/api/login", json={"username": REVI[0], "password": REVI[1]})
    pc = TestClient(app, headers={"X-Agent-Token": op.post("/api/agent/session").json()["token"]})
    assert pc.put("/api/agent/watch", json={"camera_ids": [cams[0]["id"]]}).json()["camera_ids"] == [cams[0]["id"]]
    assert a.put(f"/api/users/{u['id']}", json={**body, "role": "revisor"}).json()["role"] == "revisor"
    assert op.get("/api/me").status_code == 401
    assert a.get(f"/api/cameras/{cams[0]['id']}").json()["agent_id"] is None


def test_la_app_del_revisor_solo_tiene_alertas(tmp_path, app, monkeypatch):
    """La ventana de verdad contra el servidor de verdad: una sola pestaña, sin «Avisar al cliente» ni «Guardar video»;
    con las teclas 1 a 4 etiqueta y pasa a la siguiente; una alerta nueva aparece sola."""
    pytest.importorskip("tkinter")
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        pytest.skip("sin pantalla (correr con xvfb-run)")
    from agent.oficina import Api, Oficina
    from agent.ventana import Ventana

    a, r, _cams, events, _u = _setup(app)
    asked = []
    request = r.request

    def spy(method, url, **kw):
        res = request(method, url, **kw)
        asked.append((method, str(url), res.status_code))
        return res
    monkeypatch.setattr(r, "request", spy)
    api = Api("http://testserver")
    api.http = r
    api.user = r.get("/api/me").json()
    v = Ventana(tmp_path / "ventana.json")
    if v.failed or not v.open:
        pytest.skip("sin Tk")
    try:
        v.root.attributes("-zoomed", False)
        v.root.geometry("1366x698+0+0")
        v.build_main("Operador 9 (revisor de alertas)", analyze=False, on_demand=True)

        def sync(fn, done=None, fail=None):
            try:
                res = fn()
            except Exception as exc:  # noqa: BLE001
                return fail(exc) if fail else None
            return done(res) if done else None
        off = Oficina(v, api, agent=lambda: types.SimpleNamespace(data_dir=tmp_path / "datos"))
        off.bg = types.SimpleNamespace(run=sync, q=queue.Queue(), drain=lambda: None)
        off.build(v.notebook)
        v.root.update()
        assert [v.notebook.tab(t, "text").strip() for t in v.notebook.tabs()] == ["Alertas"]

        def texts(w):
            out = [str(w.cget("text"))] if "text" in w.keys() else []
            return out + [t for c in w.winfo_children() for t in texts(c)]
        shown = texts(v.root)
        assert not any("Avisar" in t or "Guardar video" in t or "Actualizar clientes" in t for t in shown)
        assert any(t.startswith("1 · Hurto") for t in shown) and any(t.startswith("4 · Falsa") for t in shown)
        assert list(off.al_client_cb["values"]) == ["Todos", "Almacén", "Farmacia"]
        assert set(off.al_tree.get_children()) == {str(e) for e in events}
        assert off.cameras and off._sel_alert() is not None  # (la primera queda elegida sola)
        if os.environ.get("VIGIA_CAPTURAS"):
            out = Path(os.environ["VIGIA_CAPTURAS"])
            out.mkdir(parents=True, exist_ok=True)
            v.root.update()
            os.system(f"import -window root {out / 'revisor.png'}")
        first = off._sel_alert()["id"]
        off._al_shown_at = 0.0  # (ya la miró: una alerta recién aparecida no se marca, por si la tecla quedó apretada)
        off.set_label("normal")
        v.root.update()
        assert off.al_tree.get_children() == (str(next(e for e in events if e != first)),)
        assert a.get(f"/api/events/{first}").json()["label"] == "normal"
        # el admin le saca la etiqueta (o llega una nueva): aparece sola, sin tocar nada
        a.patch(f"/api/events/{first}", json={"label": None})
        off.remote_changed({"alerts", "config", "clips"})
        v.root.update()
        assert set(off.al_tree.get_children()) == {str(e) for e in events}
        assert not [x for x in asked if x[2] == 403], asked  # la app nunca pide algo que no puede
        v.set_cameras([(1, "Almacén", "Góndola 1", "")])  # (el bucle de la app los llama igual: sin «En vivo», nada)
        v.refresh([], "")
    finally:
        v.root.destroy()
