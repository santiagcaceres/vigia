"""Rol «Vendedor» (2 dic, pedido del dueño para un vendedor: «solamente ver en vivo y sacar reportes de clientes»; «el
usuario es para la app de escritorio»). En la app: «En vivo» (su PC abre las cámaras para mirarlas, también con la IA de
esa PC) y «Reportes» (métricas y PDF); en la web, lo mismo. No cambia nada, no ve alertas, ni los datos de conexión de
las cámaras en las listas, ni los de contacto de los clientes, y su PC no analiza ni sube nada."""

import pytest
from fastapi.testclient import TestClient

from server.main import Settings, create_app

ADMIN = ("admin", "clave-admin-123")
VENDE = ("jorgea", "Vende-Prueba-4827")


@pytest.fixture
def app(tmp_path, db_url):
    return create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1],
                               serve_public=False))


def _setup(app):
    a = TestClient(app)
    a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
    cl = a.post("/api/clients", json={"name": "Almacén", "contact_email": "dueno@almacen.uy",
                                      "contact_whatsapp": "+59899000000"}).json()
    cam = a.post("/api/cameras", json={"client_id": cl["id"], "name": "Caja", "brand": "hikvision",
                                       "host": "almacen.ddns.net", "rtsp_port": 5543, "channel": 1,
                                       "username": "vigia", "password": "ClaveGrabador1"})
    assert cam.status_code == 201, cam.text
    r = a.post("/api/users", json={"username": VENDE[0], "password": VENDE[1], "role": "vendedor"})
    assert r.status_code == 201, r.text
    v = TestClient(app)
    assert v.post("/api/login", json={"username": VENDE[0], "password": VENDE[1]}).status_code == 200
    return a, v, cl, cam.json(), r.json()


def test_el_vendedor_ve_metricas_pdf_y_en_vivo_de_todos(app):
    a, v, cl, cam, _ = _setup(app)
    otro = a.post("/api/clients", json={"name": "Farmacia"}).json()
    assert v.get("/api/me").json()["role"] == "vendedor"
    clients = v.get("/api/clients").json()
    assert {c["name"] for c in clients} == {"Almacén", "Farmacia"}
    # sin contactos ni conexión del cliente
    assert "dueno@almacen.uy" not in str(clients) and "+59899000000" not in str(clients)
    assert not {"contact_email", "contact_whatsapp", "webhook_url", "telegram_chat_id", "hc_app_key", "ip_host",
                "web_username"} & set(clients[0])
    # las cámaras: nombre, zonas e imagen; sin la dirección, el usuario ni nada de la conexión
    cams = v.get("/api/cameras").json()
    assert [c["name"] for c in cams] == ["Caja"]
    assert "almacen.ddns.net" not in str(cams) and not {"host", "username", "has_password", "rtsp_port"} & set(cams[0])
    assert v.get(f"/api/cameras/{cam['id']}").status_code == 200
    # en vivo (el latido que pide los cuadros a la máquina) y la última imagen
    r = v.post(f"/api/cameras/{cam['id']}/live")
    assert r.status_code == 200, r.text
    assert v.get(f"/api/cameras/{cam['id']}/preview", follow_redirects=False).status_code in (302, 307, 404)
    # métricas y reportes de cualquier cliente
    assert v.get(f"/api/metrics?client_id={otro['id']}&days=7").status_code == 200
    pdf = v.get(f"/api/metrics/report.pdf?client_id={cl['id']}&borrador=1&days=7")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    assert v.get("/api/metrics/report.pdf?days=7").status_code == 422  # tiene que elegir el cliente
    assert v.get(f"/api/metrics/export?client_id={cl['id']}").status_code == 200
    assert v.get(f"/api/stats?client_id={cl['id']}&days=7").status_code == 200  # cuántas alertas (solo números)


def test_el_vendedor_no_toca_nada_ni_ve_alertas_ni_claves(app):
    a, v, cl, cam, _ = _setup(app)
    no = [("get", "/api/events"), ("get", "/api/events/1"), ("get", "/api/events/1/snapshot"),
          ("get", "/api/events/1/clip"), ("get", "/api/reports"),
          ("get", f"/api/cameras/{cam['id']}/secret"), ("get", "/api/users"), ("get", "/api/agents"),
          ("put", f"/api/clients/{cl['id']}"), ("delete", f"/api/clients/{cl['id']}"),
          ("post", "/api/cameras"), ("put", f"/api/cameras/{cam['id']}"), ("delete", f"/api/cameras/{cam['id']}"),
          ("post", "/api/cameras/analyze"), ("put", f"/api/clients/{cl['id']}/zone-limits"),
          ("post", "/api/users")]
    for method, path in no:
        r = getattr(v, method)(path, **({} if method in ("get", "delete") else {"json": {}}))
        assert r.status_code in (401, 403), (method, path, r.status_code)
    # sigue todo como estaba
    assert a.get(f"/api/cameras/{cam['id']}").json()["host"] == "almacen.ddns.net"


def test_una_app_vieja_no_le_cambia_el_rol_al_vendedor(app):
    a, v, _, _, u = _setup(app)
    # la app 1.55.0 no conoce «vendedor»: al editarlo mandaría «entrenador» (operador: permiso para todo)
    r = a.put(f"/api/users/{u['id']}", json={"username": VENDE[0], "role": "entrenador", "active": True})
    assert r.status_code == 200 and r.json()["role"] == "vendedor"
    assert v.get("/api/me").status_code == 200  # (no se le cerró la sesión)
    # la app nueva sí puede cambiarlo
    r = a.put(f"/api/users/{u['id']}", json={"username": VENDE[0], "role": "entrenador", "active": True,
                                             "known_roles": ["admin", "entrenador", "vendedor", "cliente"]})
    assert r.json()["role"] == "entrenador"
    assert v.get("/api/me").status_code == 401  # cambio de rol: se cierra su sesión


def test_la_app_del_vendedor_solo_mira(app):
    from server.db import Camera, CredentialAccess

    a, v, cl, cam, u = _setup(app)
    r = v.post("/api/agent/session")
    assert r.status_code == 200, r.text
    pc = TestClient(app, headers={"X-Agent-Token": r.json()["token"]})
    # la lista de «En vivo» y abrir una cámara para verla (con su conexión, queda registrado)
    assert [c["name"] for c in pc.get("/api/agent/catalog").json()["cameras"]] == ["Caja"]
    seen = pc.post("/api/agent/view", json={"camera_ids": [cam["id"]]})
    assert seen.status_code == 200, seen.text
    assert seen.json()["cameras"][0]["connection"]["host"] == "almacen.ddns.net"
    with app.state.Session() as s:
        assert [(x.camera_id, x.what, x.user_id) for x in s.query(CredentialAccess)] == [(cam["id"], "view", u["id"])]
    assert pc.get("/api/agent/config").status_code == 200
    assert pc.post("/api/agent/status", json={"cameras": []}).status_code == 200
    # su PC no se queda con ninguna cámara para analizar (aunque la pida)
    a.post("/api/cameras/analyze", json={"camera_ids": [cam["id"]], "analyze": False})
    assert pc.put("/api/agent/watch", json={"camera_ids": [cam["id"]]}).json()["camera_ids"] == []
    with app.state.Session() as s:
        assert s.get(Camera, cam["id"]).agent_id is None
    # y no ajusta, ni sube alertas, imágenes, métricas o cuadros en vivo
    for method, path, body in [("post", "/api/agent/tune", {"camera_id": cam["id"]}),
                               ("post", "/api/agent/metrics", {"buckets": []}),
                               ("post", f"/api/agent/cameras/{cam['id']}/preview", None),
                               ("post", f"/api/agent/cameras/{cam['id']}/live-url", None),
                               ("post", "/api/agent/events", None), ("get", "/api/agent/jobs", None),
                               ("get", "/api/agent/alarms/next", None)]:
        r = getattr(pc, method)(path, **({"json": body} if body is not None else {}))
        assert r.status_code == 403, (path, r.status_code, r.text)
    # la app se baja y se actualiza con su usuario
    assert v.get("/api/app/update").status_code in (200, 502)
