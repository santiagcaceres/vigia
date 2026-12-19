"""El reporte de métricas, antes de mandarlo (19 dic: Jorge revisó los PDF de dos clientes y encontró «276.410 autos en
una semana», alertas sin decir cuántas se descartaron, cosas sin configurar, nombres como «Canal 1» o «góndola_1» e
instrucciones de configuración en el reporte del cliente).

- Lo que falta se le dice al equipo (`core/calidad.py`); con algo pendiente, el PDF sale solo como borrador interno.
- El cliente recibe siempre su reporte, solo con lo que se mide bien y sin instrucciones.
- Los vehículos contados con el método anterior no se muestran.
"""

import io
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from core.calidad import SKIPPABLE, camera_name_problem, check_text, report_check, zone_name_problem
from core.metrics import VEHICLE_COUNT_VERSION, empty_bucket, merge_bucket
from core.paradas import new_pump
from server.main import Settings, create_app

ADMIN = ("admin", "clave-admin-123")
TZ = "America/Montevideo"
BOX = [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]]
LINE = {"name": "Puerta", "type": "entrance", "line": True, "polygon": [[0.2, 0.5], [0.8, 0.5]]}


def zone(name, ztype, polygon=None, **kw):
    return {"name": name, "type": ztype, "polygon": polygon or BOX, **kw}


def cam(name, zones=(), measures=None, analyzed=True, has_data=True, cid=1):
    return {"id": cid, "name": name, "zones": list(zones), "measures": measures, "analyzed": analyzed,
            "has_data": has_data}


def codes(items):
    return [x["code"] for x in items]


# ------------------------------------------------------------------ nombres
def test_nombres_de_camara_que_no_dicen_que_mira():
    for bad in ("Canal 1", "canal 16", "Camera 01", "camara 15", "camera 3@E02380030", "2002", "D5", "ch 4", "", "ab"):
        assert camera_name_problem(bad), bad
    for good in ("Caja", "Frente Caja", "Playa norte", "Góndolas ventana", "caja F", "Surtidor 1 y 2", "depo"):
        assert camera_name_problem(good) is None, good


def test_nombres_de_zona_que_no_sirven_para_el_reporte():
    assert "automático" in zone_name_problem("góndola_1", "shelf")
    assert "automático" in zone_name_problem("caja_2", "checkout")
    assert "automático" in zone_name_problem("6", "pump")
    assert zone_name_problem("", "shelf") == "sin nombre"
    # el nombre dice una cosa y el tipo otra (en producción: «gondola» marcada como Caja)
    assert "«Góndola»" in zone_name_problem("gondola fondo", "checkout")
    assert "«Caja»" in zone_name_problem("Caja rápida", "shelf")
    for name, ztype in (("Góndola 1", "shelf"), ("Caja 2", "checkout"), ("Surtidor 3", "pump"), ("Lácteos", "shelf"),
                        ("Mostrador", "staff"), ("Puerta", "entrance"), ("Góndola de la caja", "shelf")):
        assert zone_name_problem(name, ztype) is None, name


# ------------------------------------------------------------------ la revisión
def test_un_comercio_sin_entrada_ni_personal_y_con_nombres_de_fabrica():
    """Como estaba Mayorista Alberto: sin línea de entrada, casi sin zonas de personal, dos cámaras «Caja», «Canal 16»
    y zonas «góndola_1»."""
    cams = [cam("Caja", [zone("caja_1", "checkout")], cid=1), cam("Caja", [zone("góndola_1", "shelf")], cid=2),
            cam("Canal 16", [zone("gonzalo", "shelf")], cid=3), cam("Depósito", [], has_data=False, cid=4)]
    check = report_check(["hurto", "comercio", "empleados"], cams)
    assert not check["ok"]
    assert set(codes(check["blockers"])) == {"sin_entrada", "sin_personal", "nombre_camara", "camaras_repetidas",
                                              "nombre_zona"}
    assert "sin_datos" in codes(check["warnings"])
    assert check["has"]["entrance"] is False and check["has"]["staff"] is False
    # los nombres, tal como los va a leer el cliente (para que alguien los mire: «gonzalo» no se detecta solo)
    assert "Canal 16" in check["names"]["cameras"] and any("gonzalo" in z for z in check["names"]["zones"])
    assert all(b["text"] and b["fix"] for b in check["blockers"])
    text = check_text("Mayorista", check)
    assert "Falta marcar la entrada" in text and "borrador interno" in text


def test_una_estacion_sin_tienda_con_la_playa_marcada_como_surtidor():
    """Como estaba Ancap: sin zona de la tienda, «Canal 1» con una zona «6» de surtidor que tapa media imagen."""
    big = [[0.0, 0.2], [1.0, 0.2], [1.0, 1.0], [0.0, 1.0]]
    cams = [cam("Canal 1", [zone("6", "pump", big)], measures=["estacion"], cid=1),
            cam("Canal 5", [], measures=["estacion"], cid=2), cam("caja", [zone("Caja 1", "checkout")], cid=3)]
    check = report_check(["hurto", "estacion"], cams)
    assert {"sin_tienda", "nombre_camara", "nombre_zona"} <= set(codes(check["blockers"]))
    assert "surtidor_grande" in codes(check["warnings"])
    assert check["has"]["pump"] is True and check["has"]["shop"] is False
    # «este local no tiene tienda»: un administrador lo marca y deja de frenar
    skipped = report_check(["hurto", "estacion"], cams, skip=["sin_tienda"])
    assert "sin_tienda" not in codes(skipped["blockers"])
    assert [w for w in skipped["warnings"] if w["code"] == "sin_tienda"][0]["skipped"] is True
    # sin ningún surtidor marcado no hay con qué contar vehículos
    none = report_check(["estacion"], [cam("Playa norte", [], cid=1)])
    assert "sin_surtidor" in codes(none["blockers"]) and none["has"]["pump"] is False
    assert "sin_surtidor" not in SKIPPABLE and "nombre_camara" not in SKIPPABLE  # eso no se saltea


def test_un_cliente_bien_configurado_pasa():
    cams = [cam("Entrada", [LINE, zone("Góndola lácteos", "shelf")], cid=1),
            cam("Caja", [zone("Caja 1", "checkout"), zone("Mostrador", "staff")], cid=2)]
    check = report_check(["hurto", "comercio", "empleados"], cams)
    assert check["ok"] and check["blockers"] == [] and check["has"]["entrance"] and check["has"]["staff"]
    # un cliente de solo hurto no tiene nada que configurar para el reporte; y en uno con métricas, la cámara que
    # solo mide hurtos no sale en el reporte (su nombre no frena)
    assert report_check(["hurto"], [cam("Canal 1", cid=1)])["ok"]
    assert report_check(["hurto", "comercio"], cams + [cam("Canal 9", measures=["hurto"], cid=3)])["ok"]
    # una entrada marcada como zona sin sentido cuenta a los que entran y a los que salen: frena
    flat = report_check(["comercio"], [cam("Entrada", [zone("Puerta", "entrance"), zone("Mostrador", "staff")])])
    assert codes(flat["blockers"]) == ["entrada_sin_sentido"]
    # la misma puerta en dos cámaras: se avisa (no frena)
    two = report_check(["comercio"], [cam("Entrada", [LINE, zone("Mostrador", "staff")], cid=1),
                                      cam("Vereda", [LINE], cid=2)])
    assert two["ok"] and "varias_entradas" in codes(two["warnings"])


# ------------------------------------------------------------------ el servidor
@pytest.fixture
def app(tmp_path, db_url):
    return create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1],
                               serve_public=False))


def cam_body(cid, name, **kw):
    return {"client_id": cid, "name": name, "brand": "ip", "host": "dvr", "password": "x", **kw}


def text_of(pdf: bytes) -> str:
    pypdf = pytest.importorskip("pypdf")
    return " ".join(" ".join((p.extract_text() or "").split()) for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)


def setup_client(a, name, plans, cameras, web=None):
    """Un cliente con sus cámaras [(nombre, zonas, planes de la cámara o None)], todas analizándose en una máquina."""
    body = {"name": name, "plans": plans, "timezone": TZ}
    if web:
        body.update(web_username=web[0], web_password=web[1])
    cid = a.post("/api/clients", json=body).json()["id"]
    ag = a.post("/api/agents", json={"name": "central " + name, "client_id": None}).json()
    out = {}
    for cname, zones, cplans in cameras:
        extra = {"plans": cplans} if cplans else {}
        c = a.post("/api/cameras", json=cam_body(cid, cname, agent_id=ag["id"], **extra))
        assert c.status_code == 201, c.text
        r = a.put(f"/api/cameras/{c.json()['id']}/analysis", json={"zones": zones, "rules": {}})
        assert r.status_code == 200, r.text
        out[cname] = c.json()["id"]
    assert a.post("/api/cameras/analyze", json={"camera_ids": list(out.values()), "analyze": True}).status_code == 200
    return cid, ag, out


def today_at(hour):
    day = datetime.now(ZoneInfo(TZ)).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    return (day + timedelta(hours=hour)).isoformat()


def post(a, ag, rows):
    r = a.post("/api/agent/metrics", headers={"X-Agent-Token": ag["token"]},
               json={"buckets": [{"camera_id": c, "bucket_start": at, "data": data} for c, at, data in rows]})
    assert r.status_code == 200 and r.json()["saved"] == len(rows), r.text


def test_el_equipo_no_saca_el_reporte_si_falta_configurar_y_el_cliente_no_ve_instrucciones(app):
    pytest.importorskip("fpdf")
    with TestClient(app) as a:
        a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid, ag, cams = setup_client(a, "Mayorista Demo", ["hurto", "comercio", "empleados"], [
            ("Canal 16", [zone("góndola_1", "shelf")], None), ("Caja", [zone("caja_1", "checkout")], None)],
            web=("mayorista", "Clave-larga-91"))
        post(a, ag, [(cams["Canal 16"], today_at(10), {"frames": 900, "people": 40, "people_dwell_s": 4000.0,
                                                        "people_max": 6, "zones": {"góndola_1": {
                                                            "type": "shelf", "visits": 179, "dwell_s": 3000.0}}}),
                     (cams["Caja"], today_at(10), {"frames": 900, "people": 20, "people_dwell_s": 800.0,
                                                   "people_max": 3, "zones": {"caja_1": {
                                                       "type": "checkout", "visits": 55, "dwell_s": 1000.0}}})])
        # el equipo ve la lista en las métricas y en la revisión del cliente
        m = a.get("/api/metrics", params={"client_id": cid, "days": 1}).json()
        assert {"sin_entrada", "sin_personal", "nombre_camara", "nombre_zona"} <= set(codes(m["check"]["blockers"]))
        chk = a.get(f"/api/clients/{cid}/report-check").json()
        assert chk["ok"] is False and chk["client_name"] == "Mayorista Demo"
        # el PDF no sale: 409 con lo que falta
        r = a.get("/api/metrics/report.pdf", params={"client_id": cid, "days": 1})
        assert r.status_code == 409 and "Falta marcar la entrada" in r.json()["detail"]
        # como borrador interno sí: marcado, con la lista adelante, y con otro nombre de archivo
        r = a.get("/api/metrics/report.pdf", params={"client_id": cid, "days": 1, "borrador": 1})
        assert r.status_code == 200 and "BORRADOR_" in r.headers["content-disposition"]
        draft = text_of(r.content)
        assert "BORRADOR INTERNO" in draft and "NO ENVIAR AL CLIENTE" in draft
        assert "Falta marcar la entrada" in draft and "Canal 16" in draft and "góndola_1" in draft

        # el cliente: su reporte sale siempre, sin la lista ni instrucciones, y solo con lo que se mide bien
        cl = TestClient(app)
        assert cl.post("/api/login", json={"username": "mayorista", "password": "Clave-larga-91"}).status_code == 200
        r = cl.get("/api/metrics/report.pdf", params={"days": 1})
        assert r.status_code == 200 and "BORRADOR" not in r.headers["content-disposition"]
        text = text_of(r.content)
        for word in ("BORRADOR", "Falta marcar", "falta marcar", "marcá", "Marcar zonas", "En la app", "Entraron",
                     "179", "visitas"):
            assert word not in text, word
        assert "Dónde está la gente" in text and "75 %" in text and "25 %" in text  # la parte del tiempo por sector
        assert "Máximo a la vez" in text
        # aunque pida el borrador, al cliente no se le da
        r = cl.get("/api/metrics/report.pdf", params={"days": 1, "borrador": 1})
        assert "BORRADOR" not in text_of(r.content)
        # en sus métricas no viaja la lista (solo qué hay configurado, para saber qué mostrar)
        mine = cl.get("/api/metrics", params={"days": 1}).json()
        assert set(mine["check"]) == {"has"} and mine["check"]["has"]["entrance"] is False
        assert cl.get(f"/api/clients/{cid}/report-check").status_code == 403
        assert cl.put(f"/api/clients/{cid}/report-skip", json={"codes": []}).status_code == 403

        # se arregla: nombres, la línea de entrada y la zona de personal → el reporte sale
        a.post("/api/cameras/names", json={"cameras": [{"id": cams["Canal 16"], "name": "Salón"}]})
        a.put(f"/api/cameras/{cams['Canal 16']}/analysis", json={"zones": [zone("Góndola lácteos", "shelf"), LINE],
                                                               "rules": {}})
        a.put(f"/api/cameras/{cams['Caja']}/analysis", json={"zones": [zone("Caja 1", "checkout"),
                                                                      zone("Mostrador", "staff")], "rules": {}})
        chk = a.get(f"/api/clients/{cid}/report-check").json()
        assert chk["ok"] is True, chk["blockers"]
        r = a.get("/api/metrics/report.pdf", params={"client_id": cid, "days": 1})
        assert r.status_code == 200 and "BORRADOR" not in text_of(r.content)


def test_lo_que_no_aplica_lo_marca_un_administrador(app):
    with TestClient(app) as a:
        a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid, _ag, _cams = setup_client(a, "Estación Demo", ["hurto", "estacion"], [
            ("Playa norte", [zone("Surtidor 1", "pump")], ["estacion"])])
        assert codes(a.get(f"/api/clients/{cid}/report-check").json()["blockers"]) == ["sin_tienda"]
        # lo que no es de «no aplica» no se puede saltear
        r = a.put(f"/api/clients/{cid}/report-skip", json={"codes": ["nombre_camara"]})
        assert r.status_code == 422
        r = a.put(f"/api/clients/{cid}/report-skip", json={"codes": ["sin_tienda"]})
        assert r.status_code == 200 and r.json()["report_skip"] == ["sin_tienda"]
        chk = a.get(f"/api/clients/{cid}/report-check").json()
        assert chk["ok"] is True and [w["code"] for w in chk["warnings"] if w.get("skipped")] == ["sin_tienda"]
        assert [c for c in a.get("/api/clients").json() if c["id"] == cid][0]["report_skip"] == ["sin_tienda"]
        # un operador no lo cambia
        a.post("/api/users", json={"username": "operadora", "password": "Clave-larga-92", "role": "entrenador"})
        op = TestClient(app)
        assert op.post("/api/login", json={"username": "operadora", "password": "Clave-larga-92"}).status_code == 200
        assert op.put(f"/api/clients/{cid}/report-skip", json={"codes": []}).status_code == 403
        assert op.get(f"/api/clients/{cid}/report-check").status_code == 200  # pero sí ve qué falta
        # se desmarca: vuelve a frenar
        a.put(f"/api/clients/{cid}/report-skip", json={"codes": []})
        assert a.get(f"/api/clients/{cid}/report-check").json()["ok"] is False


def test_los_vehiculos_contados_con_el_metodo_anterior_no_se_muestran(app):
    """Hasta el 19 dic cada número nuevo del seguimiento sumaba un vehículo y se sumaban todas las cámaras: una
    estación daba 276.410 «vehículos» en una semana. Esos cubos (sin `veh_v`) quedan en la base y no se muestran."""
    pytest.importorskip("fpdf")
    with TestClient(app) as a:
        a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid, ag, cams = setup_client(a, "Estación Sur", ["hurto", "estacion"], [
            ("Playa norte", [zone("Surtidor 1", "pump")], ["estacion"]),
            ("Playa sur", [zone("Surtidor 2", "pump"), zone("Tienda", "shop")], ["estacion"])])
        old = {"frames": 900, "vehicles": 4310, "vehicles_dwell_s": 90000.0, "vehicles_max": 13, "pump_vehicles": 4800,
               "pump_wait_s": 4700.0, "pump_wait_n": 4700, "pump_unattended": 99, "shop_visits": 12}
        post(a, ag, [(cams["Playa norte"], today_at(8), old), (cams["Playa sur"], today_at(8), old)])
        m = a.get("/api/metrics", params={"client_id": cid, "days": 1}).json()
        t = m["total"]
        assert (t["vehicles"], t["pump_vehicles"], t["pump_wait_n"], t["pump_unattended"]) == (0, 0, 0, 0)
        assert m["station"] == {"from": None, "old": True}
        assert t["shop_visits"] == 24 and t["frames"] == 1800  # lo demás queda
        text = text_of(a.get("/api/metrics/report.pdf", params={"client_id": cid, "days": 1}).content)
        for bad in ("4310", "4.310", "8620", "8.620", "9600", "9.600", "Vehículos que llegaron", "pistero",
                    "Vehículos en los surtidores", "Tiempo en el surtidor"):  # ni un «0» que no es cierto
            assert bad not in text, bad
        assert "Pasaron a la tienda" in text and "24" in text  # la tienda sí (la zona está marcada)
        # el Excel tampoco
        csv = a.get("/api/metrics/export", params={"client_id": cid}).content.decode("utf-8-sig")
        assert "4310" not in csv and "4800" not in csv

        # con el conteo nuevo (cada vehículo que llega y para en un surtidor), sí
        def new(n, secs, wait_n, wait_s):
            p = new_pump()
            p.update(n=n, sum_s=n * secs, max_s=secs * 2, wait_n=wait_n, wait_s=wait_s, unattended=1, parked=2,
                     obs_s=3600.0, occ_s=1800.0)
            return p
        v2 = lambda name, n: {"frames": 900, "veh_v": VEHICLE_COUNT_VERSION, "vehicles": n, "pump_vehicles": n,  # noqa: E731
                              "vehicles_dwell_s": n * 180.0, "vehicles_max": 2, "pumps": {name: new(n, 180.0, n, n * 30.0)}}
        post(a, ag, [(cams["Playa norte"], today_at(9), v2("Surtidor 1", 14)),
                     (cams["Playa sur"], today_at(9), {**v2("Surtidor 2", 9), "shop_visits": 5})])
        m = a.get("/api/metrics", params={"client_id": cid, "days": 1}).json()
        t = m["total"]
        assert (t["vehicles"], t["pump_vehicles"]) == (23, 23) and m["station"]["old"] is True
        assert m["station"]["from"] and set(t["pumps"]) == {"Surtidor 1", "Surtidor 2"}
        assert t["pumps"]["Surtidor 1"]["n"] == 14 and t["pumps"]["Surtidor 1"]["parked"] == 2
        assert [h["pump_vehicles"] for h in m["by_hour"] if h["hour"] in (8, 9)] == [0, 23]
        text = text_of(a.get("/api/metrics/report.pdf", params={"client_id": cid, "days": 1}).content)
        assert "Vehículos en los surtidores" in text and "23" in text and "3:00" in text
        assert "Surtidor 1" in text and "Surtidor 2" in text and "Pasaron a la tienda" in text
        assert "4310" not in text and "estacionados" in text  # (la nota de cómo se mide)


def test_el_mismo_nombre_de_zona_en_dos_camaras_no_se_mezcla(app):
    with TestClient(app) as a:
        a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid, ag, cams = setup_client(a, "Estación Norte", ["hurto", "estacion"], [
            ("Playa uno", [zone("Surtidor", "pump")], ["estacion"]),
            ("Playa dos", [zone("Surtidor", "pump"), zone("Tienda", "shop")], ["estacion"])])
        p = new_pump()
        p.update(n=3, sum_s=300.0, obs_s=3600.0)
        data = {"frames": 9, "veh_v": VEHICLE_COUNT_VERSION, "vehicles": 3, "pump_vehicles": 3, "pumps": {"Surtidor": p}}
        post(a, ag, [(cams["Playa uno"], today_at(9), data), (cams["Playa dos"], today_at(9), data)])
        t = a.get("/api/metrics", params={"client_id": cid, "days": 1}).json()["total"]
        assert set(t["pumps"]) == {"Playa uno · Surtidor", "Playa dos · Surtidor"}
        # (dos zonas con el mismo nombre en la MISMA cámara sí frenan el reporte)
        a.put(f"/api/cameras/{cams['Playa uno']}/analysis", json={
            "zones": [zone("Surtidor", "pump"), zone("surtidor", "pump", [[0.5, 0.5], [0.7, 0.5], [0.7, 0.7]])],
            "rules": {}})
        chk = a.get(f"/api/clients/{cid}/report-check").json()
        assert "zonas_repetidas" in codes(chk["blockers"])


def test_las_alertas_dicen_cuantas_se_revisaron_y_cuantas_se_descartaron():
    """«3.097 alertas en Ancap y ninguna confirmada»: el reporte dice cuántas revisó una persona y cuántas descartó."""
    pytest.importorskip("fpdf")
    from datetime import date

    from server.reporte import metrics_pdf
    total = merge_bucket(empty_bucket(), {"frames": 10})
    m = {"total": total, "by_day": [], "by_hour": [], "by_camera": []}
    alerts = {"hurto": 0, "sospechoso": 34, "normal": 2915, "falso_positivo": 98, "sin_etiqueta": 50}
    text = text_of(metrics_pdf("Estación", ["hurto"], date(2026, 12, 12), date(2026, 12, 18), m, alerts))
    assert "3097 Avisos del sistema" in text and "3047 Revisados" in text and "3013 Descartados" in text
    assert "34 Dudosos" in text and "0 Confirmados" in text and "Quedan 50 avisos sin revisar" in text
    assert "ninguno se le informa sin esa revisión" in text


# ------------------------------------------------------------------ la app (sin ventana)
def test_la_app_avisa_mientras_se_configura():
    of = pytest.importorskip("agent.oficina")
    # el nombre que propone al marcar una zona ya no es «góndola_1»
    assert of.default_zone_name("shelf", []) == "Góndola 1"
    assert of.default_zone_name("shelf", [{"name": "Góndola 1"}, {"name": "góndola 2"}]) == "Góndola 3"
    assert of.default_zone_name("entrance", []) == "Entrada 1" and of.default_zone_name("staff", []) == "Personal 1"
    assert zone_name_problem(of.default_zone_name("checkout", []), "checkout") is None
    # al guardar zonas dice cuáles no sirven para el reporte
    notes = of.zone_name_notes([zone("góndola_1", "checkout"), zone("Caja 1", "checkout"), zone("6", "pump")])
    assert len(notes) == 2 and notes[0].startswith("«góndola_1»") and notes[1].startswith("«6»")
    # la cabecera del cliente: si el reporte ya se le puede mandar
    client = {"id": 1, "name": "Mayorista", "plans": ["hurto", "comercio"]}
    cams = [{"id": 1, "client_id": 1, "name": "Canal 16", "zones": [], "measures": ["hurto", "comercio"],
             "analyzed": True}]
    text, ready = of.check_summary(of.local_report_check(client, cams))
    assert not ready and "todavía no se le puede mandar" in text and "Métricas" in text
    msg = of.check_message("Mayorista", of.local_report_check(client, cams))
    assert "BORRADOR INTERNO" in msg and "Falta marcar la entrada" in msg and "Canal 16" in msg
    cams = [{"id": 1, "client_id": 1, "name": "Entrada", "zones": [LINE, zone("Mostrador", "staff")],
             "measures": ["hurto", "comercio"], "analyzed": True}]
    assert of.check_summary(of.local_report_check(client, cams)) == ("Reporte: ✔ listo para mandarle al cliente", True)


def test_las_metricas_de_la_app_muestran_los_vehiculos_de_los_surtidores():
    of = pytest.importorskip("agent.oficina")
    p = new_pump()
    p.update(n=42, sum_s=42 * 185.0, wait_n=30, wait_s=1200.0, unattended=3, parked=2, obs_s=36000.0, occ_s=9000.0)
    t = merge_bucket(empty_bucket(), {"frames": 100, "veh_v": 2, "vehicles": 42, "pump_vehicles": 42,
                                      "vehicles_dwell_s": 42 * 185.0, "pumps": {"Surtidor 1": p},
                                      "zones": {"Tienda": {"type": "shop", "visits": 50, "dwell_s": 3000.0},
                                                "Caja 1": {"type": "checkout", "visits": 20, "dwell_s": 1000.0}}})
    check = {"ok": False, "blockers": [{"code": "sin_tienda", "text": "Falta marcar la zona de la tienda.",
                                        "fix": "Marcarla."}], "warnings": [], "has": {"shop": False}}
    client = {"id": 1, "name": "Estación", "plans": ["hurto", "estacion"]}
    text = of.metrics_text(client, {"total": t, "by_camera": []},
                           {"total": t, "by_camera": [], "by_day": [{"date": "2026-12-19", **t}], "check": check})
    assert text.startswith("ANTES DE MANDARLE EL REPORTE AL CLIENTE: falta arreglar 1 cosa")
    assert "✘ Falta marcar la zona de la tienda." in text
    assert "Vehículos en los surtidores: 42 · tiempo en el surtidor 3:05 · hasta la atención (estimado) 0:40" in text
    assert "Surtidor 1: 42 vehículos" in text and "estacionados o quietos (no cuentan): 2" in text
    assert "Tienda: 75 %" in text and "Caja 1: 25 %" in text and "visitas" not in text
    assert "línea de entrada" not in text  # una estación sola no mide la puerta
    # cubos de antes (sin el conteo nuevo): lo dice, sin números
    old = merge_bucket(empty_bucket(), {"frames": 5})
    text = of.metrics_text(client, {"total": old, "by_camera": []}, {"total": old, "by_camera": [], "by_day": []})
    assert "Vehículos: todavía sin conteo" in text


def test_el_pdf_de_la_app_ofrece_el_borrador_si_falta_configurar(tmp_path, monkeypatch):
    """«⬇ PDF de métricas» de un cliente sin terminar de configurar: el servidor responde 409; la app muestra qué falta
    y, si se acepta, baja el borrador interno con otro nombre de archivo."""
    import types

    of = pytest.importorskip("agent.oficina")
    asked, calls, opened = [], [], []
    check = {"ok": False, "blockers": [{"code": "sin_entrada", "text": "Falta marcar la entrada: sin eso no se sabe "
                                                                       "cuánta gente entró al local.", "fix": "…"}]}

    def get(path, **params):
        calls.append((path, {k: v for k, v in params.items() if v is not None}))
        if path.endswith("/report-check"):
            return check
        if not params.get("borrador"):
            raise of.ApiError("No se puede sacar el reporte de Mayorista todavía. Falta: …", 409)
        return b"%PDF-1.4 borrador"

    def run(fn, done=None, fail=None):  # (como `Bg`, pero en el momento)
        try:
            res = fn()
        except Exception as exc:  # noqa: BLE001
            return fail(exc) if fail else None
        if done:
            done(res)

    def askyesno(_title, text, **_k):
        asked.append(text)
        return "BORRADOR INTERNO" in text  # sí al borrador, no a «¿abrirlo ahora?»

    o = of.Oficina.__new__(of.Oficina)
    o.v = types.SimpleNamespace(root=None)
    o.mb = types.SimpleNamespace(askyesno=askyesno, showerror=lambda *a, **k: asked.append("ERROR " + str(a[1])))
    o.bg = types.SimpleNamespace(run=run)
    o.api = types.SimpleNamespace(get=get)
    monkeypatch.setattr(of, "open_file", opened.append)
    from datetime import date
    path = tmp_path / "metricas_Mayorista_2026-12-13_a_2026-12-19.pdf"
    o.fetch_report({"id": 14, "name": "Mayorista"}, date(2026, 12, 13), date(2026, 12, 19), str(path))
    assert not path.exists()  # el reporte «bueno» no se guardó
    draft = tmp_path / ("BORRADOR_" + path.name)
    assert draft.read_bytes().startswith(b"%PDF")
    assert "todavía no se le puede mandar al cliente" in asked[0] and "Falta marcar la entrada" in asked[0]
    assert "BORRADOR INTERNO" in asked[0] and not any(a.startswith("ERROR") for a in asked)
    assert [c[1].get("borrador") for c in calls if c[0].endswith("report.pdf")] == [None, 1]
    assert opened == []
    # si se dice que no, no baja nada
    asked.clear(), calls.clear()
    o.mb.askyesno = lambda *a, **k: False
    other = tmp_path / "otro.pdf"
    o.fetch_report({"id": 14, "name": "Mayorista"}, date(2026, 12, 13), date(2026, 12, 19), str(other))
    assert not other.exists() and not (tmp_path / "BORRADOR_otro.pdf").exists()
    assert len([c for c in calls if c[0].endswith("report.pdf")]) == 1
    # un cliente listo: baja el PDF de una, sin preguntas de borrador
    o.api.get = lambda path, **params: b"%PDF-1.4 listo"
    o.fetch_report({"id": 2, "name": "Estación"}, date(2026, 12, 13), date(2026, 12, 19), str(other))
    assert other.read_bytes() == b"%PDF-1.4 listo"
    # otro error (no 409) se muestra tal cual
    said = []

    def boom(path, **params):
        raise of.ApiError("Sin conexión con el servidor", 0)
    o.api.get, o.mb.showerror = boom, lambda *a, **k: said.append(a[1])
    o.fetch_report({"id": 2, "name": "Estación"}, date(2026, 12, 13), date(2026, 12, 19), str(tmp_path / "x.pdf"))
    assert said and "No se pudo bajar el PDF" in said[0]
