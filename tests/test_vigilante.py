"""Avisos del sistema por Telegram o mail (server/vigilante.py y /api/cron/vigilante): una máquina de análisis que deja
de andar, cámaras que se quedan sin analizar, muchas cámaras caídas o todas las de un cliente (5 dic 2026: 40 horas sin
analizar y nadie se enteró)."""

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from server import vigilante as v
from server.main import Settings, create_app

ADMIN = ("admin", "clave-admin-123")
T0 = datetime(2026, 12, 5, 6, 46)  # (UTC sin zona, como la base)


def cam(i, client=1, *, run=True, agent=1, online=True, state="en_linea", age=None, frame=None, name="Bazar"):
    return v.Cam(i, f"C{i}", client, name, run, agent, online, state, age, frame)


def proc(i, machine="i-1", *, online=True, seen=T0, draining=False):
    return v.Proc(i, f"maquina-{machine}-{i}", machine, online, seen, draining=draining)


def test_maquina_caida_avisa_recuerda_y_dice_cuando_vuelve():
    procs = [proc(1, online=False), proc(2, online=False)]
    cams = [cam(1, online=False), cam(2, online=False, client=2, name="Minas")]
    now = T0 + timedelta(minutes=2)
    found = v.problems(cams, procs, now)
    assert set(found) == {"maquina:i-1", "sin_analizar"}
    state, notice = v.step({}, found, now)
    assert not notice  # (todavía en el tiempo de gracia: una reconexión no avisa)
    now += timedelta(minutes=5)
    state, notice = v.step(state, v.problems(cams, procs, now), now)
    text = notice.text()
    assert "«i-1» no se comunica con el servidor desde" in text and "03:46" in text
    assert "2 cámaras con el local abierto no se están analizando" in text and "Bazar (1), Minas (1)" in text
    # 5 minutos después no repite; a las 4 horas recuerda
    now += timedelta(minutes=5)
    state, notice = v.step(state, v.problems(cams, procs, now), now)
    assert not notice
    now += timedelta(hours=4)
    state, notice = v.step(state, v.problems(cams, procs, now), now)
    assert notice.text().count("Sigue pasando") == 2
    # vuelve
    procs = [proc(1, seen=now), proc(2, seen=now)]
    cams = [cam(1), cam(2, client=2, name="Minas")]
    state, notice = v.step(state, v.problems(cams, procs, now), now)
    assert "✔ Volvió a andar la máquina «i-1»" in notice.text() and "✔ Volvió a andar el análisis" in notice.text()
    assert {k for k in state if not k.startswith("_")} == set()


def test_lo_que_no_es_una_falla_no_avisa():
    now = T0 + timedelta(hours=1)
    # la apagó el encendedor (se vació antes), o hace días que no existe
    assert v.problems([], [proc(1, online=False, draining=True)], now) == {}
    assert v.problems([], [proc(1, online=False, seen=T0 - timedelta(days=4))], now) == {}
    # local cerrado: su cámara no se mira (no cuenta como «sin analizar» ni «caída»)
    assert v.problems([cam(1, run=False, online=False)], [proc(1)], now) == {}
    assert v.problems([cam(1, run=False, state="sin_conexion")], [proc(1)], now) == {}
    # una cámara caída de un cliente que tiene otras andando: se ve en la app, no manda mensajes
    assert v.problems([cam(1, state="sin_conexion"), cam(2)], [proc(1)], now) == {}


def test_una_parte_de_la_maquina_que_no_responde():
    now = T0 + timedelta(minutes=20)
    found = v.problems([cam(1, agent=2)], [proc(1, seen=now), proc(2, online=False)], now)
    assert set(found) == {"proceso:2"} and "las otras partes de la máquina andan" in found["proceso:2"].text
    _, notice = v.step({}, found, now)
    assert notice  # (15 minutos de gracia: hace 20)


def test_todas_las_camaras_de_un_cliente_y_muchas_a_la_vez():
    now = T0 + timedelta(hours=2)
    caido = [cam(i, client=7, name="Tacuarembó", state="sin_conexion", age=3 * 3600) for i in (1, 2, 3, 4)]
    found = v.problems(caido + [cam(i, client=8, name="Minas") for i in range(5, 20)], [proc(1)], now)
    assert set(found) == {"cliente:7"}
    assert "«Tacuarembó»: ninguna de sus 4 cámaras se ve" in found["cliente:7"].text
    _, notice = v.step({}, found, now)  # (hace 3 horas que están caídas: avisa en la primera vuelta)
    assert "Tacuarembó" in notice.text()
    # «en línea» pero sin cuadros nuevos hace minutos también es caída
    found = v.problems([cam(1, frame=600)], [proc(1)], now)
    assert "cliente:1" in found and "su cámara no se ve" in found["cliente:1"].text
    # muchas a la vez (la red de la máquina): un solo aviso, no uno por cliente
    muchas = [cam(i, client=i, name=f"Local {i}", state="reconectando") for i in range(1, 7)] + \
        [cam(i, client=99, name="Otro") for i in range(10, 15)]
    found = v.problems(muchas, [proc(1)], now)
    assert set(found) == {"camaras_caidas"} and "6 de 11 cámaras" in found["camaras_caidas"].text


def test_cron_avisa_por_telegram_y_reintenta_si_no_salio(tmp_path, db_url, monkeypatch):
    import server.main as sm

    sent, fail = [], {"on": False}

    def fake_telegram(token, chat, text, snapshot, timeout):
        if fail["on"]:
            raise RuntimeError("sin red")
        sent.append((token, chat, text))

    monkeypatch.setattr(sm, "_telegram", fake_telegram)
    st = Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1], serve_public=False,
                  cron_secret="cron", telegram_token="tok", system_telegram_chats=["111", "222"])
    app = create_app(st)
    cron = lambda: TestClient(app).get("/api/cron/vigilante", headers={"Authorization": "Bearer cron"}).json()  # noqa: E731
    with TestClient(app) as a:
        assert TestClient(app).get("/api/cron/vigilante").status_code == 401
        a.post("/api/login", json={"username": ADMIN[0], "password": ADMIN[1]})
        cl = a.post("/api/clients", json={"name": "Minas"}).json()
        cams = [a.post("/api/cameras", json={"client_id": cl["id"], "name": f"C{i}", "brand": "ip", "host": "dvr",
                                             "password": "x"}).json()["id"] for i in range(2)]
        key = a.post("/api/analysis/pool-key").json()["key"]
        tok = TestClient(app).post("/api/agent/enroll", json={"key": key, "name": "m1", "instance_id": "i-1",
                                                              "capacity": 10}).json()["token"]
        m1 = TestClient(app, headers={"X-Agent-Token": tok})
        m1.post("/api/agent/status", json={"cameras": [], "capacity": 10, "instance_id": "i-1", "fresh": True})
        a.post("/api/cameras/analyze", json={"camera_ids": cams, "analyze": True})
        assert len(m1.get("/api/agent/config").json()["cameras"]) == 2
        m1.post("/api/agent/status", json={"cameras": [{"camera_id": c, "state": "en_linea"} for c in cams],
                                           "instance_id": "i-1"})
        # primera vuelta con los canales cargados: saluda (así se sabe que llega) y no hay problemas
        r = cron()
        assert r["sent"] and r["problems"] == {} and r["channels"] == ["telegram"]
        assert [c for _, c, _ in sent] == ["111", "222"] and "Avisos del sistema conectados" in sent[0][2]
        sent.clear()
        assert cron()["messages"] == 0 and sent == []

        # la máquina deja de comunicarse hace 10 minutos
        from server.db import Agent
        with app.state.Session() as s:
            s.query(Agent).filter_by(name="m1").one().last_seen = \
                datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=10)
            s.commit()
        assert set(a.get("/api/system/watch").json()["problems"]) == {"maquina:i-1", "sin_analizar"}
        fail["on"] = True  # Telegram no contesta: no queda como avisado
        assert cron()["sent"] is False and sent == []
        fail["on"] = False
        r = cron()
        assert r["sent"] and len(sent) == 2 and "«i-1» no se comunica" in sent[0][2]
        sent.clear()
        assert cron()["messages"] == 0  # (no repite)
        # vuelve
        m1.post("/api/agent/status", json={"cameras": [{"camera_id": c, "state": "en_linea"} for c in cams],
                                           "instance_id": "i-1"})
        r = cron()
        assert r["problems"] == {} and "✔ Volvió a andar la máquina «i-1»" in sent[0][2]
        # un operador no ve esto
        a.post("/api/logout")


def test_sin_canales_no_manda_nada_pero_igual_mira(tmp_path, db_url):
    app = create_app(Settings(data_dir=tmp_path / "data", database_url=db_url, admin_password=ADMIN[1],
                              serve_public=False, cron_secret="cron"))
    with TestClient(app):
        r = TestClient(app).get("/api/cron/vigilante", headers={"Authorization": "Bearer cron"}).json()
        assert r == {"problems": {}, "sent": False, "messages": 0, "channels": []}
