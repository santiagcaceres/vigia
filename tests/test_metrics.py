"""Métricas por cliente: colector en la PC central, carga y consulta en el servidor, planes."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from core.metrics import MetricsCollector, empty_bucket, merge_bucket
from core.rules import parse_zones
from core.tracker import Track
from server.main import Settings, create_app

ADMIN = ("admin", "clave-admin-123")
ZONES = parse_zones([
    {"name": "entrada", "type": "entrance", "polygon": [[0, 0], [1, 0], [1, 0.2], [0, 0.2]]},
    {"name": "gondola", "type": "shelf", "polygon": [[0, 0.4], [0.5, 0.4], [0.5, 0.8], [0, 0.8]]},
    {"name": "surtidor 1", "type": "pump", "polygon": [[0.5, 0.4], [1, 0.4], [1, 0.8], [0.5, 0.8]]},
    {"name": "tienda", "type": "shop", "polygon": [[0, 0.85], [1, 0.85], [1, 1], [0, 1]]},
])
W, H = 1000, 1000


def person(tid, x, y, first, ts, label="persona", missed=0):
    return Track(tid, (x - 20, y - 80, x + 20, y), label, first, ts, hits=10, missed=missed)


def test_colector_cuenta_personas_destinos_y_espera_del_pistero():
    m = MetricsCollector(ZONES)
    wall0 = datetime(2026, 10, 22, 10, 0, 0)
    ts = 0.0
    # persona 1: entra por la entrada (0-3 s), va a la góndola (3-13 s) y se va. 2 cuadros por segundo.
    # vehículo 7: llega andando al surtidor (segundos 5 a 8), carga hasta el 40 y se va; la persona 2 (el pistero) se
    # le acerca en el segundo 11.
    for i in range(100):
        ts = i / 2
        tracks = []
        if ts < 13:
            y = 100 if ts < 3 else 600
            tracks.append(person(1, 200, y, 0.0, ts))
        if 5 <= ts < 44:
            x = 750 if 8 <= ts < 40 else (550 + (ts - 5) * 66 if ts < 8 else 750 + (ts - 40) * 60)
            y = 600 if ts < 40 else 600 + (ts - 40) * 90
            tracks.append(Track(7, (x - 100, y - 120, x + 100, y), "vehiculo", 5.0, ts, hits=10,
                                first_bbox=(450, 480, 650, 600)))
        if 11 <= ts < 30:
            tracks.append(person(2, 700, 620, 11.0, ts))
        m.update(tracks, ts, (W, H), wall0 + timedelta(seconds=ts))
    out = m.close()
    assert len(out) == 1 and out[0]["bucket_start"] == "2026-10-22T10:00:00"
    d = out[0]["data"]
    assert d["people"] == 2 and d["entries"] == 1
    assert d["people_max"] == 2
    assert 29 <= d["people_dwell_s"] <= 34  # 13 s de la persona 1 + 19 s del pistero
    assert d["zones"]["gondola"]["visits"] == 1 and 9 <= d["zones"]["gondola"]["dwell_s"] <= 11
    assert d["zones"]["entrada"]["visits"] == 1
    # el vehículo: una parada en el surtidor (llegó, estuvo quieto ~32 s y alguien se le acercó a los ~6 s de llegar)
    assert d["veh_v"] == 2 and d["vehicles"] == 1 and d["pump_vehicles"] == 1 and d["vehicles_max"] == 1
    assert 28 <= d["vehicles_dwell_s"] <= 36
    assert d["pump_wait_n"] == 1 and 4 <= d["pump_wait_s"] <= 8
    assert d["pump_unattended"] == 0 and d["shop_visits"] == 0
    pump = d["pumps"]["surtidor 1"]
    assert pump["n"] == 1 and pump["wait_n"] == 1 and pump["parked"] == 0 and pump["occ_s"] > 20
    # visitas cortas (ruido) no cuentan
    m2 = MetricsCollector(ZONES)
    m2.update([person(1, 200, 600, 0.0, 0.0)], 0.0, (W, H), wall0)
    m2.update([person(1, 200, 600, 0.0, 0.5)], 0.5, (W, H), wall0)
    m2.update([], 1.0, (W, H), wall0)
    assert m2.close()[0]["data"]["people"] == 0


def test_merge_de_cubos():
    a = merge_bucket(empty_bucket(), {"people": 2, "people_max": 3, "zones": {"g": {"type": "shelf", "visits": 1, "dwell_s": 4}}})
    b = {"people": 1, "people_max": 1, "zones": {"g": {"type": "shelf", "visits": 2, "dwell_s": 6}, "c": {"type": "checkout", "visits": 1, "dwell_s": 1}}}
    m = merge_bucket(a, b)
    assert m["people"] == 3 and m["people_max"] == 3
    assert m["zones"]["g"] == {"type": "shelf", "visits": 3, "dwell_s": 10} and m["zones"]["c"]["visits"] == 1


@pytest.fixture
def app(tmp_path, db_url):
    return create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1],
                               serve_public=False))


def test_planes_carga_y_consulta_de_metricas(app):
    with TestClient(app) as c:
        c.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid = c.post("/api/clients", json={"name": "Estación Norte", "plans": ["comercio", "estacion"],
                                            "timezone": "America/Montevideo"}).json()["id"]
        assert c.get("/api/clients").json()[0]["plans"] == ["comercio", "estacion"]
        ag = c.post("/api/agents", json={"name": "central", "client_id": None}).json()
        h = {"X-Agent-Token": ag["token"]}
        cam = c.post("/api/cameras", json={"client_id": cid, "agent_id": ag["id"], "name": "Playa", "host": "h",
                                           "password": "x", "mode": "vivo"}).json()
        # el agente recibe que debe detectar vehículos (plan estación)
        cfg = c.get("/api/agent/config", headers=h).json()
        assert cfg["cameras"][0]["analysis"]["vehicles"] is True and "estacion" in cfg["cameras"][0]["analysis"]["plans"]
        # los cubos van en hora del local (Montevideo), no en la de la máquina que corre las pruebas
        today = datetime.now(ZoneInfo("America/Montevideo")).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        b1 = {"camera_id": cam["id"], "bucket_start": today.isoformat(),
              "data": {"veh_v": 2, "people": 5, "people_dwell_s": 100, "people_max": 2, "vehicles": 3, "pump_vehicles": 2,
                       "pump_wait_s": 30, "pump_wait_n": 2, "shop_visits": 1,
                       "zones": {"tienda": {"type": "shop", "visits": 1, "dwell_s": 40}}}}
        r = c.post("/api/agent/metrics", json={"buckets": [b1]}, headers=h).json()
        assert r["saved"] == 1
        # reenvío del mismo cubo: reemplaza, no duplica
        b1["data"]["people"] = 6
        c.post("/api/agent/metrics", json={"buckets": [b1]}, headers=h)
        # otra hora del mismo día (en la primera hora del día, la que sigue: «days=1» es solo hoy)
        other = today - timedelta(hours=1) if today.hour else today + timedelta(hours=1)
        b2 = {**b1, "bucket_start": other.isoformat(), "data": {"veh_v": 2, "people": 4, "vehicles": 1}}
        c.post("/api/agent/metrics", json={"buckets": [b2]}, headers=h)
        m = c.get("/api/metrics", params={"client_id": cid, "days": 1}).json()
        assert m["plans"] == ["comercio", "estacion"] and m["total"]["people"] == 10 and m["total"]["vehicles"] == 4
        assert m["total"]["pump_wait_n"] == 2 and m["total"]["zones"]["tienda"]["visits"] == 1
        assert len(m["by_hour"]) == 2 and m["by_camera"][0]["name"] == "Playa"
        # una cámara de otro agente no se acepta
        ag2 = c.post("/api/agents", json={"name": "otra", "client_id": None}).json()
        assert c.post("/api/agent/metrics", json={"buckets": [b1]}, headers={"X-Agent-Token": ag2["token"]}).json()["saved"] == 0
        # el rol cliente ve solo lo suyo
        c.post("/api/users", json={"username": "dueno", "password": "clave-dueno-1", "role": "cliente", "client_id": cid})
        u = TestClient(app)
        u.post("/api/login", json={"username": "dueno", "password": "clave-dueno-1"})
        assert u.get("/api/metrics", params={"days": 7}).json()["total"]["people"] == 10
        otro = c.post("/api/clients", json={"name": "Otro"}).json()["id"]
        assert u.get("/api/metrics", params={"client_id": otro}).status_code == 403


def test_borrar_cliente_con_todo(app):
    with TestClient(app) as c:
        c.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid = c.post("/api/clients", json={"name": "Viejo"}).json()["id"]
        keep = c.post("/api/clients", json={"name": "Queda"}).json()["id"]
        ag = c.post("/api/agents", json={"name": "central", "client_id": None}).json()
        h = {"X-Agent-Token": ag["token"]}
        cam = c.post("/api/cameras", json={"client_id": cid, "agent_id": ag["id"], "name": "A", "host": "h", "password": "x"}).json()
        cam2 = c.post("/api/cameras", json={"client_id": keep, "agent_id": ag["id"], "name": "B", "host": "h", "password": "x"}).json()
        now = datetime.now(ZoneInfo("America/Montevideo")).replace(minute=0, second=0, microsecond=0,
                                                                   tzinfo=None).isoformat()
        c.post("/api/agent/metrics", json={"buckets": [{"camera_id": cam["id"], "bucket_start": now, "data": {"people": 3}},
                                                       {"camera_id": cam2["id"], "bucket_start": now, "data": {"people": 1}}]}, headers=h)
        c.post("/api/users", json={"username": "dueno", "password": "clave-dueno-1", "role": "cliente", "client_id": cid})
        # un empleado no puede borrar clientes
        c.post("/api/users", json={"username": "empleado", "password": "clave-empl-1", "role": "entrenador"})
        e = TestClient(app)
        e.post("/api/login", json={"username": "empleado", "password": "clave-empl-1"})
        assert e.delete(f"/api/clients/{cid}").status_code == 403
        assert c.delete(f"/api/clients/{cid}").status_code == 204
        assert [x["name"] for x in c.get("/api/clients").json()] == ["Queda"]
        assert [x["name"] for x in c.get("/api/cameras").json()] == ["B"]
        assert "dueno" not in [u["username"] for u in c.get("/api/users").json()]
        assert c.get("/api/metrics", params={"client_id": keep}).json()["total"]["people"] == 1
        # borrar cámara sin alertas (con métricas) y agente
        assert c.delete(f"/api/cameras/{cam2['id']}").status_code == 204
        assert c.delete(f"/api/agents/{ag['id']}").status_code == 204


def test_zonas_nuevas_se_pueden_guardar(app):
    with TestClient(app) as c:
        c.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid = c.post("/api/clients", json={"name": "Estación"}).json()["id"]
        cam = c.post("/api/cameras", json={"client_id": cid, "name": "Playa", "host": "h", "password": "x"}).json()
        sq = [[0, 0], [0.5, 0], [0.5, 0.5]]
        r = c.put(f"/api/cameras/{cam['id']}/analysis", json={"zones": [
            {"name": "entrada", "type": "entrance", "polygon": sq}, {"name": "surtidor", "type": "pump", "polygon": sq},
            {"name": "tienda", "type": "shop", "polygon": sq}], "rules": {"loiter_seconds": 15}})
        assert r.status_code == 200, r.text
        assert [z["type"] for z in r.json()["zones"]] == ["entrance", "pump", "shop"]


def test_cliente_con_usuario_y_clave_para_la_web(app):
    with TestClient(app) as c:
        c.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        # falta la clave: no se crea ni el cliente ni el usuario
        r = c.post("/api/clients", json={"name": "Súper Minas", "web_username": "superminas"})
        assert r.status_code == 422 and c.get("/api/clients").json() == []
        r = c.post("/api/clients", json={"name": "Súper Minas", "web_username": "superminas", "web_password": "corta"})
        assert r.status_code == 422
        r = c.post("/api/clients", json={"name": "Súper Minas", "web_username": "superminas",
                                          "web_password": "clave-minas-1", "plans": ["hurto", "comercio"]})
        assert r.status_code == 201 and r.json()["web_username"] == "superminas"
        cid = r.json()["id"]
        assert c.get("/api/clients").json()[0]["web_username"] == "superminas"
        u = TestClient(app)
        me = u.post("/api/login", json={"username": "superminas", "password": "clave-minas-1"}).json()["user"]
        assert me["role"] == "cliente" and me["client_id"] == cid
        assert [x["name"] for x in u.get("/api/clients").json()] == ["Súper Minas"]
        # un empleado también puede crear clientes con acceso
        c.post("/api/users", json={"username": "empleado", "password": "clave-empl-1", "role": "entrenador"})
        e = TestClient(app)
        e.post("/api/login", json={"username": "empleado", "password": "clave-empl-1"})
        assert e.post("/api/clients", json={"name": "Otro", "web_username": "superminas",
                                            "web_password": "clave-otro-1"}).status_code == 409  # usuario repetido
        assert e.post("/api/clients", json={"name": "Otro", "web_username": "otro",
                                            "web_password": "clave-otro-1"}).status_code == 201
        # editar sin clave: cambia solo los datos; con clave: la cambia y cierra la sesión vieja
        base = {"name": "Súper Minas", "plans": ["hurto"]}
        r = c.put(f"/api/clients/{cid}", json={**base, "web_username": "superminas"})
        assert r.status_code == 200 and r.json()["plans"] == ["hurto"]
        assert u.get("/api/clients").status_code == 200
        c.put(f"/api/clients/{cid}", json={**base, "web_username": "minas", "web_password": "clave-nueva-2"})
        assert u.get("/api/clients").status_code == 401
        assert TestClient(app).post("/api/login", json={"username": "minas", "password": "clave-nueva-2"}).status_code == 200
        # un cliente sin acceso puede recibirlo después al editarlo
        sin = c.post("/api/clients", json={"name": "Sin acceso"}).json()
        assert sin["web_username"] is None
        assert c.put(f"/api/clients/{sin['id']}", json={"name": "Sin acceso", "web_username": "sinacceso"}).status_code == 422
        assert c.put(f"/api/clients/{sin['id']}", json={"name": "Sin acceso", "web_username": "sinacceso",
                                                        "web_password": "clave-sin-1"}).json()["web_username"] == "sinacceso"
        # nombre de cliente repetido al editar
        assert c.put(f"/api/clients/{sin['id']}", json={"name": "Otro"}).status_code == 409


# ---------------------------------------------------------------- puerta con sentido y empleados
DOOR = parse_zones([
    {"name": "puerta", "type": "entrance", "direction": "abajo", "polygon": [[0, 0.3], [1, 0.3], [1, 0.5], [0, 0.5]]},
    {"name": "mostrador", "type": "staff", "polygon": [[0, 0.8], [0.3, 0.8], [0.3, 1], [0, 1]]},
    {"name": "gondola", "type": "shelf", "polygon": [[0.5, 0.6], [1, 0.6], [1, 0.9], [0.5, 0.9]]},
])


def walk(m, tid, points, t0, wall0, fps=5):
    """Una persona que va por `points` (pies, en píxeles) a `fps` cuadros por segundo; después desaparece."""
    ts = t0
    for x, y in points:
        m.update([person(tid, x, y, t0, ts)], ts, (W, H), wall0 + timedelta(seconds=ts))
        ts += 1 / fps
    m.update([], ts, (W, H), wall0 + timedelta(seconds=ts))
    return ts


def test_puerta_con_sentido_cuenta_entradas_y_salidas_aparte_y_no_a_los_empleados():
    wall0 = datetime(2026, 10, 28, 10, 0, 0)
    m = MetricsCollector(DOOR)
    down = [(500, y) for y in range(150, 701, 50)]  # de afuera (arriba) hacia adentro (abajo): entra
    t = walk(m, 1, down, 0.0, wall0)
    t = walk(m, 2, list(reversed(down)), t + 1, wall0)  # sale
    t = walk(m, 3, [(500, 200), (500, 350), (500, 420), (500, 300), (500, 200)], t + 1, wall0)  # se asoma y vuelve
    # cruza rápido (1 s, en 4 cuadros): igual cuenta aunque la visita sea corta
    t = walk(m, 4, [(500, 200), (500, 350), (500, 450), (500, 650)], t + 1, wall0)
    # empleado: entra y se queda detrás del mostrador 4 s
    t = walk(m, 5, down + [(100, 900)] * 20, t + 1, wall0)
    # cliente que pasa por el mostrador un instante (1 s): sigue siendo cliente
    t = walk(m, 6, down + [(100, 900)] * 5 + [(700, 700)] * 5, t + 1, wall0)
    d = m.close()[0]["data"]
    assert d["door"] == 1
    assert d["entries"] == 3 and d["exits"] == 1  # 1, 4 y 6 entraron; 2 salió; 3 no cruzó
    assert d["staff"] == 1 and d["staff_entries"] == 1
    assert d["people"] == 4  # el empleado no cuenta como cliente (y el que se asomó 1 s sin cruzar es ruido)
    assert "mostrador" in d["zones"] and d["zones"]["mostrador"]["visits"] == 1  # (solo el cliente)


def test_con_el_local_cerrado_quien_aparece_es_personal():
    from core.schedule import parse_hours
    m = MetricsCollector(DOOR, parse_hours({"mie": "09:00-18:00"}))
    down = [(500, y) for y in range(150, 701, 50)]
    walk(m, 1, down, 0.0, datetime(2026, 10, 28, 8, 40))  # miércoles 8:40: llega antes de abrir
    walk(m, 2, down, 0.0, datetime(2026, 10, 28, 9, 30))
    out = {b["bucket_start"]: b["data"] for b in m.close()}
    assert out["2026-10-28T08:00:00"]["staff"] == 1 and out["2026-10-28T08:00:00"]["entries"] == 0
    assert out["2026-10-28T09:00:00"]["entries"] == 1


def test_puerta_sin_sentido_sigue_como_antes_y_las_zonas_de_personal_van_aparte(app):
    from core.metrics import door_counts
    from core.rules import parse_config
    m = MetricsCollector(ZONES)  # zona entrada sin sentido: cuenta a todos los que la pisan
    down = [(500, y) for y in range(50, 300, 50)] + [(500, 300)] * 10  # (más de 2 s: si no, es ruido)
    walk(m, 1, down, 0.0, datetime(2026, 10, 28, 10))
    d = m.close()[0]["data"]
    assert d["entries"] == 1 and d["door"] == 0
    with pytest.raises(ValueError):
        parse_zones([{"name": "x", "type": "shelf", "direction": "abajo", "polygon": [[0, 0], [1, 0], [1, 1]]}])
    # recalcular la puerta sobre cuadros ya analizados («Ajustar…»)
    frames = []
    for i, y in enumerate(range(150, 701, 50)):
        frames.append(([person(1, 500, y, 0.0, i / 5)], i / 5, (W, H), datetime(2026, 10, 28, 10)))
    assert door_counts(frames, DOOR)["entries"] == 1
    with TestClient(app) as c:
        c.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid = c.post("/api/clients", json={"name": "Kiosco", "plans": ["comercio"]}).json()["id"]
        cam = c.post("/api/cameras", json={"client_id": cid, "name": "Puerta", "brand": "ip", "host": "dvr",
                                           "password": "x"}).json()["id"]
        zones = [{"name": "puerta", "type": "entrance", "direction": "abajo",
                  "polygon": [[0, 0.3], [1, 0.3], [1, 0.5], [0, 0.5]]},
                 {"name": "mostrador", "type": "staff", "polygon": [[0, 0.8], [0.3, 0.8], [0.3, 1], [0, 1]]}]
        r = c.put(f"/api/cameras/{cam}/analysis", json={"zones": zones, "rules": {}})
        assert r.status_code == 200, r.text
        saved = r.json()["zones"]
        assert saved[0]["direction"] == "abajo" and "direction" not in saved[1]
        bad = c.put(f"/api/cameras/{cam}/analysis", json={"zones": [{**zones[0], "direction": "adentro"}], "rules": {}})
        assert bad.status_code == 422
        # a las máquinas: la de personal va aparte (un agente viejo no la conoce) y la puerta pide 5 cuadros/s
        tok = c.post("/api/agent/session").json()["token"]
        c.put("/api/agent/watch", json={"camera_ids": [cam]}, headers={"X-Agent-Token": tok})  # (la PC la mide)
        cfg = c.post("/api/agent/tune", json={"camera_id": cam},
                     headers={"X-Agent-Token": tok}).json()["camera"]
        an = cfg["analysis"]
        assert [z["type"] for z in an["zones"]] == ["entrance"] and an["extra_zones"][0]["name"] == "mostrador"
        assert cfg["process_fps"] == 5
        zones_ok, _ = parse_config(an)
        assert {z.type for z in zones_ok} == {"entrance", "staff"}
        # las métricas nuevas llegan, se suman y salen en el CSV (ayer a las 10, hora del local: el servidor acepta
        # cubos de hasta 40 días y la consulta mira los últimos 30; con una fecha fija la prueba se vencía sola)
        day = (datetime.now(ZoneInfo("America/Montevideo")) - timedelta(days=1)).strftime("%Y-%m-%d")
        r = c.post("/api/agent/metrics", headers={"X-Agent-Token": tok},
                   json={"buckets": [{"camera_id": cam, "bucket_start": f"{day}T10:00:00",
                                      "data": {**empty_bucket(), "people": 9, "entries": 7, "exits": 5, "door": 1,
                                               "staff": 2, "staff_entries": 2, "frames": 10}}]})
        assert r.status_code == 200, r.text
        m = c.get(f"/api/metrics?client_id={cid}&days=30").json()
        assert (m["total"]["entries"], m["total"]["exits"], m["total"]["door"], m["total"]["staff"]) == (7, 5, 1, 2)
        csv = c.get(f"/api/metrics/export?client_id={cid}&desde={day}&hasta={day}").text
        assert "Egresos;Empleados" in csv and ";7;5;2;" in csv


def test_ajustar_cuenta_la_puerta_del_video_para_compararla_con_un_conteo_a_mano(tmp_path):
    """En «Ajustar…», con videos: cuántos entraron y salieron (para comparar con lo que contó una persona)."""
    from agent.ajuste import Tuner
    from core import synthetic
    from core.detectors import MotionDetector

    video = synthetic.write_video(synthetic.render("hurto"), tmp_path / "h.mp4")  # al final camina hacia la derecha
    door = {"name": "puerta", "type": "entrance", "polygon": [[0.62, 0.3], [0.8, 0.3], [0.8, 0.8], [0.62, 0.8]]}
    for direction, want in (("derecha", (1, 0)), ("izquierda", (0, 1))):
        cfg = {"id": 1, "name": "Puerta", "process_fps": synthetic.FPS, "connection": {},
               "analysis": {"zones": synthetic.STORE_ZONES + [{**door, "direction": direction}], "rules": {}}}
        t = Tuner(cfg, MotionDetector(), [str(video)])
        t.run()
        d = t.stats()["door"]
        assert (d["entries"], d["exits"], d["door"]) == (*want, 1)
    t.set_analysis({"zones": synthetic.STORE_ZONES, "rules": {}})  # sin zona Entrada: no hay conteo de puerta
    assert t.stats()["door"] is None


def test_reporte_de_metricas_en_pdf_para_todos_los_usuarios(app):
    """El mismo PDF desde la web y la app: el personal elige el cliente; un cliente solo baja el de su local."""
    with TestClient(app) as c:
        c.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid = c.post("/api/clients", json={"name": "Kiosco Centro", "plans": ["comercio", "hurto"]}).json()["id"]
        ag = c.post("/api/agents", json={"name": "central", "client_id": None}).json()
        h = {"X-Agent-Token": ag["token"]}
        cam = c.post("/api/cameras", json={"client_id": cid, "agent_id": ag["id"], "name": "Puerta", "host": "h",
                                           "password": "x"}).json()
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        c.post("/api/agent/metrics", headers=h, json={"buckets": [
            {"camera_id": cam["id"], "bucket_start": (now - timedelta(days=d)).isoformat(),
             "data": {**empty_bucket(), "people": 10 + d, "people_dwell_s": 600, "people_max": 3, "entries": 7 + d,
                      "exits": 6, "door": 1, "frames": 100,
                      "zones": {"Góndola": {"type": "shelf", "visits": 4, "dwell_s": 120}}}} for d in range(3)]})
        r = c.get("/api/metrics/report.pdf", params={"borrador": 1, "client_id": cid, "days": 7})
        assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
        assert r.content.startswith(b"%PDF") and len(r.content) > 2000
        assert "metricas_Kiosco_Centro_" in r.headers["content-disposition"]
        one = c.get("/api/metrics/report.pdf", params={"borrador": 1, "client_id": cid, "desde": now.strftime("%Y-%m-%d"),
                                                       "hasta": now.strftime("%Y-%m-%d")})
        assert one.status_code == 200 and one.content.startswith(b"%PDF")
        assert c.get("/api/metrics/report.pdf", params={"borrador": 1, "client_id": cid, "desde": "28-10-2026"}).status_code == 422
        assert c.get("/api/metrics/report.pdf").status_code == 422  # el personal tiene que elegir el cliente
        # un cliente: el de su local sí, otro no
        c.post("/api/users", json={"username": "kiosco", "password": "clave-kiosco-1", "role": "cliente", "client_id": cid})
        u = TestClient(app)
        u.post("/api/login", json={"username": "kiosco", "password": "clave-kiosco-1"})
        assert u.get("/api/metrics/report.pdf", params={"days": 30}).content.startswith(b"%PDF")
        otro = c.post("/api/clients", json={"name": "Otro"}).json()["id"]
        assert u.get("/api/metrics/report.pdf", params={"borrador": 1, "client_id": otro}).status_code == 403


def test_demora_estandar_por_sector(app):
    """«Demora estándar» por sector: el admin fija el umbral (clients.zone_limits) y la web/PDF marcan «demora» donde el
    tiempo promedio en la zona lo supera. Es solo para mostrar: no cambia el análisis."""
    with TestClient(app) as c:
        c.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cid = c.post("/api/clients", json={"name": "Minas Centro", "plans": ["comercio"],
                                           "timezone": "America/Montevideo"}).json()["id"]
        ag = c.post("/api/agents", json={"name": "central", "client_id": None}).json()
        h = {"X-Agent-Token": ag["token"]}
        cam = c.post("/api/cameras", json={"client_id": cid, "agent_id": ag["id"], "name": "Pasillo", "host": "h",
                                           "password": "x", "mode": "vivo"}).json()
        today = datetime.now(ZoneInfo("America/Montevideo")).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        # Pasillo: 5 visitas, 600 s → 120 s de promedio; Caja: 10 visitas, 300 s → 30 s de promedio
        c.post("/api/agent/metrics", headers=h, json={"buckets": [{"camera_id": cam["id"],
               "bucket_start": today.isoformat(), "data": {**empty_bucket(), "people": 15, "frames": 100,
               "zones": {"Pasillo": {"type": "aisle", "visits": 5, "dwell_s": 600},
                         "Caja": {"type": "checkout", "visits": 10, "dwell_s": 300}}}}]})
        # al principio no hay umbrales
        m = c.get("/api/metrics", params={"client_id": cid, "days": 1}).json()
        assert m["zone_limits"] == {}
        assert m["total"]["zones"]["Pasillo"]["dwell_s"] == 600 and m["total"]["zones"]["Pasillo"]["visits"] == 5
        assert c.get("/api/clients").json()[0]["zone_limits"] == {}
        # el admin fija la demora estándar por sector
        r = c.put(f"/api/clients/{cid}/zone-limits", json={"limits": {"Pasillo": 90, "Caja": 60}})
        assert r.status_code == 200 and r.json()["zone_limits"] == {"Pasillo": 90.0, "Caja": 60.0}
        m = c.get("/api/metrics", params={"client_id": cid, "days": 1}).json()
        assert m["zone_limits"] == {"Pasillo": 90.0, "Caja": 60.0}
        # queda guardado en el cliente (lo lee la web para prellenar)
        assert c.get("/api/clients").json()[0]["zone_limits"] == {"Pasillo": 90.0, "Caja": 60.0}
        # la lógica del flag (promedio >= umbral): Pasillo 120 s >= 90 → demora; Caja 30 s < 60 → no
        z = m["total"]["zones"]
        assert z["Pasillo"]["dwell_s"] / z["Pasillo"]["visits"] >= m["zone_limits"]["Pasillo"]
        assert z["Caja"]["dwell_s"] / z["Caja"]["visits"] < m["zone_limits"]["Caja"]
        # un 0 saca el umbral de esa zona; los nombres vacíos se ignoran
        c.put(f"/api/clients/{cid}/zone-limits", json={"limits": {"Pasillo": 120, "Caja": 0, "  ": 50}})
        assert c.get("/api/metrics", params={"client_id": cid}).json()["zone_limits"] == {"Pasillo": 120.0}
        # validación
        assert c.put(f"/api/clients/{cid}/zone-limits", json={"limits": {"X": 90000}}).status_code == 422
        assert c.put(f"/api/clients/{cid}/zone-limits", json={"limits": {"X": "tarde"}}).status_code == 422
        assert c.put(f"/api/clients/{cid}/zone-limits", json={"limits": {"X": "nan"}}).status_code == 422
        assert c.put(f"/api/clients/{cid}/zone-limits", json={"limits": {"X": "inf"}}).status_code == 422
        assert c.get("/api/metrics", params={"client_id": cid}).json()["zone_limits"] == {"Pasillo": 120.0}  # sigue igual
        # el reporte en PDF sigue saliendo (con la marca «(demora)» en «A dónde van»)
        assert c.get("/api/metrics/report.pdf", params={"borrador": 1, "client_id": cid, "days": 1}).content.startswith(b"%PDF")
        # un operador también puede fijarlos; un cliente no
        c.post("/api/users", json={"username": "lucia", "password": "clave-lucia-123", "role": "entrenador"})
        op = TestClient(app)
        op.post("/api/login", json={"username": "lucia", "password": "clave-lucia-123"})
        assert op.put(f"/api/clients/{cid}/zone-limits", json={"limits": {"Pasillo": 100}}).status_code == 200
        c.post("/api/users", json={"username": "dueno", "password": "clave-dueno-1", "role": "cliente", "client_id": cid})
        cl = TestClient(app)
        cl.post("/api/login", json={"username": "dueno", "password": "clave-dueno-1"})
        assert cl.put(f"/api/clients/{cid}/zone-limits", json={"limits": {"Pasillo": 100}}).status_code == 403
        # pero el cliente sí ve el umbral en sus métricas
        assert cl.get("/api/metrics").json()["zone_limits"] == {"Pasillo": 100.0}
