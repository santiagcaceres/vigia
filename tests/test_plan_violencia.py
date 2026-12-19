"""Plan «Violencia y acoso» (5 dic, el dueño: «detectar situaciones de acoso en lugares públicos… un hombre agarrando una mujer o
una discusión fuerte»): las cámaras que lo miden mandan a las máquinas la configuración de agresiones y caídas
(core/agresion.py), dan alertas con clip aunque no midan hurtos, el filtro de hurtos no las toca ni aprende con ellas,
y el aviso al cliente, la web y el PDF no dicen «hurto»."""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from core.agresion import AggressionConfig
from server import training
from server.db import Event, utcnow
from server.main import MIN_FPS, RULE_TYPES, Settings, create_app
from server.pool import uses_pose
from server.reporte import metrics_pdf
from server.services import notice_tag

ADMIN = ("admin", "clave-admin-123")


@pytest.fixture
def app(tmp_path, db_url):
    return create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1],
                               serve_public=False))


def cam_body(cid, name, **kw):
    return {"client_id": cid, "name": name, "brand": "ip", "host": "dvr", "password": "x", **kw}


def test_las_camaras_de_violencia_mandan_las_agresiones_a_las_maquinas(app):
    with TestClient(app) as a:
        a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        plaza = a.post("/api/clients", json={"name": "Plaza", "plans": ["violencia", "comercio"]}).json()["id"]
        super_ = a.post("/api/clients", json={"name": "Súper", "plans": ["hurto", "violencia"]}).json()["id"]
        kiosco = a.post("/api/clients", json={"name": "Kiosco", "plans": ["hurto"]}).json()["id"]
        ag = a.post("/api/agents", json={"name": "central", "client_id": None}).json()
        h = {"X-Agent-Token": ag["token"]}
        mk = lambda cid, n, **kw: a.post("/api/cameras", json=cam_body(cid, n, agent_id=ag["id"], **kw)).json()  # noqa: E731
        calle, conteo = mk(plaza, "Calle"), mk(plaza, "Conteo", plans=["comercio"])
        caja, gondola, sola = mk(super_, "Caja"), mk(super_, "Góndola", plans=["hurto"]), mk(kiosco, "Kiosco")
        assert calle["measures"] == ["comercio", "violencia"]
        cfg = {x["id"]: x for x in a.get("/api/agent/config", headers=h).json()["cameras"]}

        # solo violencia (y conteo): da alertas con clip, sin las reglas ni los gestos de hurto, a 5 cuadros/s o más
        x = cfg[calle["id"]]
        assert x["metrics_only"] is False and x["analysis"]["metrics_only"] is False
        assert x["analysis"]["rules"]["enabled_rules"] == [] and "gestures" not in x["analysis"]
        assert x["process_fps"] >= MIN_FPS
        aggr = AggressionConfig.from_dict(x["analysis"]["agresion"])
        assert set(aggr.enabled) == {"agarre", "golpe", "empujon", "caida"}
        assert uses_pose(x["analysis"])  # mira la postura: pesa como con gestos en el reparto
        # la que no mide violencia, como siempre: solo métricas
        x = cfg[conteo["id"]]
        assert x["metrics_only"] is True and "agresion" not in x["analysis"]
        # hurto y violencia: las dos cosas
        x = cfg[caja["id"]]
        assert x["analysis"]["rules"]["enabled_rules"] == list(RULE_TYPES) and "agresion" in x["analysis"]
        assert x["analysis"]["gestures"]["enabled"]
        x = cfg[gondola["id"]]
        assert "agresion" not in x["analysis"] and x["analysis"]["rules"]["enabled_rules"] == list(RULE_TYPES)
        # un cliente sin el plan: nada cambia
        assert "agresion" not in cfg[sola["id"]]["analysis"]

        # «Configurar…» de la app recibe lo mismo
        a.post("/api/users", json={"username": "ana", "password": "clave-ana-123", "role": "entrenador"})
        e = TestClient(app)
        e.post("/api/login", json={"username": "ana", "password": "clave-ana-123"})
        tok = {"X-Agent-Token": e.post("/api/agent/session").json()["token"]}
        tune = TestClient(app).post("/api/agent/tune", json={"camera_id": calle["id"]}, headers=tok).json()
        assert "agresion" in tune["camera"]["analysis"]

        # una app vieja (no conoce «violencia») que edita la cámara o el cliente no se la saca
        r = a.put(f"/api/clients/{plaza}", json={"name": "Plaza", "plans": ["comercio"]})
        assert r.status_code == 200 and "violencia" in r.json()["plans"]
        r = a.put(f"/api/clients/{plaza}", json={"name": "Plaza", "plans": ["comercio"],
                                                 "known_plans": ["hurto", "comercio", "estacion", "empleados",
                                                                 "gastronomia", "objetos", "violencia"]})
        assert r.json()["plans"] == ["comercio"]  # la app nueva sí la puede sacar


def test_las_alarmas_del_grabador_sirven_para_violencia(app):
    """Una cámara que mide «Violencia y acoso» (sin hurto) también analiza las alarmas del grabador."""
    with TestClient(app) as a:
        a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        plaza = a.post("/api/clients", json={"name": "Plaza", "plans": ["violencia"]}).json()["id"]
        conteo = a.post("/api/clients", json={"name": "Conteo", "plans": ["comercio"]}).json()["id"]
        ag = a.post("/api/agents", json={"name": "central", "client_id": None}).json()
        h = {"X-Agent-Token": ag["token"]}
        cam = a.post("/api/cameras", json=cam_body(plaza, "Plaza", agent_id=ag["id"], mode="alarmas_equipo",
                                                   hpp_serial="SER1", channel=1)).json()
        otra = a.post("/api/cameras", json=cam_body(conteo, "Conteo", agent_id=ag["id"], mode="alarmas_equipo",
                                                    hpp_serial="SER2", channel=1)).json()
        now = utcnow().isoformat()
        r = a.post("/api/agent/alarms", headers=h, json={"camera_id": cam["id"], "event_type": "VMD",
                                                         "occurred_at": now})
        assert r.status_code in (200, 201) and r.json().get("result") != "no_mide_hurto"
        r = a.post("/api/agent/alarms", headers=h, json={"camera_id": otra["id"], "event_type": "VMD",
                                                         "occurred_at": now})
        assert r.json().get("result") == "no_mide_hurto"


def test_el_filtro_de_hurtos_no_aprende_con_agresiones():
    ev = lambda t, label, cam=1: {"type": t, "features": {}, "label": label, "camera_id": cam}  # noqa: E731
    X, y, _ = training.build_dataset([ev("agresion", "hurto"), ev("caida", "normal"), ev("salida_sin_pago", "hurto"),
                                      ev("zona_restringida", "falso_positivo")])
    assert len(y) == 2 and list(y) == [1, 0]


def test_el_aviso_y_el_pdf_no_dicen_hurto():
    assert notice_tag("agresion") == "Posible violencia o acoso" and notice_tag("caida") == "Persona en el piso"
    assert notice_tag("salida_sin_pago") == notice_tag(None) == "Posible hurto"
    m = {"total": {"frames": 0}, "by_day": [], "by_hour": [], "by_camera": []}
    pdf = metrics_pdf("Plaza", ["violencia"], utcnow().date() - timedelta(days=6), utcnow().date(), m, None,
                      {"agresion": {"hurto": 1, "sin_etiqueta": 2}, "caida": {"normal": 1}})
    assert pdf.startswith(b"%PDF")


def test_el_pdf_y_las_estadisticas_separan_hurtos_de_agresiones(app):
    with TestClient(app) as a:
        a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid = a.post("/api/clients", json={"name": "Súper", "plans": ["hurto", "violencia"]}).json()["id"]
        cam = a.post("/api/cameras", json=cam_body(cid, "Caja")).json()
        with app.state.Session() as s:
            for i, (kind, label) in enumerate((("agresion", "hurto"), ("caida", None), ("salida_sin_pago", "hurto"),
                                               ("salida_sin_pago", None))):
                s.add(Event(uuid=f"e{i}", client_id=cid, camera_id=cam["id"], source="vivo", type=kind,
                            severity="alta", description="", track_id=1, video_ts=0.0, alert=True, label=label,
                            occurred_at=utcnow() - timedelta(minutes=5)))
            s.commit()
        st = a.get(f"/api/stats?client_id={cid}&days=1").json()
        assert st["theft"] == {"total": 2, "by_label": {"hurto": 1, "sin_etiqueta": 1}}
        assert st["security"]["by_type"] == {"agresion": 1, "caida": 1}
        assert st["security"]["by_label"] == {"hurto": 1, "sin_etiqueta": 1}
        r = a.get(f"/api/metrics/report.pdf?client_id={cid}&borrador=1&days=1")
        assert r.status_code == 200 and r.content.startswith(b"%PDF")


def test_la_planilla_de_las_pruebas_actuadas(tmp_path):
    from tools.probar_violencia import clock, kind_of, read_sheet
    assert clock("1:05") == 65 and clock("65,5") == 65.5 and clock("0:01:05") == 65 and clock("") is None
    p = tmp_path / "marcas.csv"
    p.write_text("archivo;inicio;fin;que\ntoma1.mp4;0:04;0:09;agarre\ntoma1.mp4;0:20;;Caída\ntoma2.mp4;;;normal\n",
                 encoding="utf-8")
    sheet = read_sheet(p)
    assert [(s.start, s.end, s.what) for s in sheet["toma1.mp4"]] == [(4, 9, "agarre"), (20, 20, "caida")]
    assert sheet["toma2.mp4"] == []
    p.write_text("archivo,inicio,fin,que\ntoma3.mp4,1,2,baile\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        read_sheet(p)
    assert kind_of({"type": "caida", "description": ""}) == "caida"
    assert kind_of({"type": "agresion", "description": "Persona #1: posibles golpes a #2"}) == "golpe"
    assert kind_of({"type": "agresion", "description": "Persona #1 empujó a #2"}) == "empujon"
    assert kind_of({"type": "agresion", "description": "Persona #1 agarró a #2 del cuerpo"}) == "agarre"


def test_la_app_muestra_el_plan_y_las_alertas():
    import agent.oficina as of
    assert of.PLAN_NAMES["violencia"] == "Violencia y acoso" and of.TYPE_NAMES["agresion"] == "Posible violencia o acoso"
    assert of.label_name("hurto", "agresion") == "Confirmada" and of.label_name("hurto", "salida_sin_pago") == "Hurto"
    assert of.label_name("sospechoso", "caida") == "Dudosa" and of.label_name(None, "caida") == "Sin revisar"
    client = {"id": 1, "plans": ["violencia", "comercio"]}
    cam = {"plans": None, "measures": ["comercio", "violencia"], "zones": []}
    assert of.warns_text(cam, client) == "Violencia/acoso y caídas"
    assert of.warns_text({**cam, "measures": ["comercio"]}, client) == "Nada (solo cuenta)"
    both = {"plans": None, "measures": ["hurto", "violencia"], "zones": [], "rules": {"enabled_rules": []},
            "gestures": {"enabled": []}}
    assert of.warns_text(both, {"id": 1, "plans": ["hurto", "violencia"]}) == "Violencia/acoso y caídas"
