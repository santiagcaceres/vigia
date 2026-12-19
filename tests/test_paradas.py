"""Vehículos en los surtidores (core/paradas.py): se cuenta el lugar donde para el vehículo, no el número de
seguimiento. Antes un auto estacionado contaba de nuevo cada vez que el detector lo perdía (Ancap: «276.410 vehículos»
en una semana)."""

import random
from datetime import datetime, timedelta

import numpy as np

from core.detectors import Detection
from core.metrics import MetricsCollector, empty_bucket, merge_bucket, station_ok, without_old_vehicles
from core.paradas import STOP_MIN_SECONDS, came_from, pump_stats, same_place
from core.rules import Zone
from core.tracker import CentroidTracker, Track

W, H = 960, 540
PUMP = Zone(name="Surtidor 1", type="pump", polygon=[(0.2, 0.3), (0.8, 0.3), (0.8, 0.95), (0.2, 0.95)])
T0 = datetime(2026, 12, 20, 10, 0, 0)
FAR = (-200, 260, 20, 380)  # por donde entran los vehículos a la imagen


def total(mc: MetricsCollector) -> dict:
    t = empty_bucket()
    for b in mc.close():
        t = merge_bucket(t, b["data"])
    return t


def run(scene, secs, fps=4, zones=(PUMP,)):
    mc = MetricsCollector(list(zones))
    for i in range(int(secs * fps)):
        ts = i / fps
        mc.update(scene(ts), ts, (W, H), T0 + timedelta(seconds=ts))
    return total(mc)


def car(tid, x, y, first_ts, ts, first=None, w=220, h=120):
    return Track(id=tid, bbox=(x, y, x + w, y + h), label="vehiculo", first_ts=first_ts, last_ts=ts, hits=5,
                 first_bbox=first)


def person(tid, x, y, first_ts, ts):
    return Track(id=tid, bbox=(x, y - 150, x + 50, y), label="persona", first_ts=first_ts, last_ts=ts, hits=5)


def test_un_estacionado_al_que_le_cambian_el_numero_no_cuenta():
    """10 minutos quieto, con 15 números de seguimiento distintos y 6 s sin verlo en cada cambio: con el método viejo
    eran 15 vehículos."""
    rnd = random.Random(1)

    def scene(ts):
        k = int(ts // 40)
        if ts - k * 40 < 6:
            return []
        j = rnd.uniform(-6, 6)
        return [car(100 + k, 300 + j, 250 + j, k * 40 + 6, ts, first=(300, 250, 520, 370))]
    t = run(scene, 600)
    assert t["vehicles"] == 0 and t["pump_vehicles"] == 0
    assert t["pumps"]["Surtidor 1"]["n"] == 0  # no se lo vio llegar: no es un cliente nuevo


def test_los_que_pasan_sin_parar_no_cuentan():
    def scene(ts):  # 30 autos que cruzan la zona en 8 s cada uno
        k, u = int(ts // 20), ts % 20
        return [car(200 + k, -200 + u * 150, 260, k * 20.0, ts, first=FAR)] if u <= 8 else []
    assert run(scene, 600)["vehicles"] == 0


def test_el_transito_que_cruza_la_zona_no_la_ocupa():
    """Una ruta dentro de la zona del surtidor: un vehículo atrás de otro, sin parar, con el seguimiento de verdad (que
    a veces le pasa el número de uno al siguiente). Ninguno cuenta y el surtidor no figura «ocupado» ni con vehículos
    «ahora». Salió al pasar video real de una ruta: daba 17 «parados ahora» y 98 % «ocupado» sin ningún vehículo
    parado."""
    road = Zone(name="Surtidor 1", type="pump", polygon=[(0.0, 0.44), (1.0, 0.44), (1.0, 0.78), (0.0, 0.78)])
    rnd = random.Random(2)
    starts, t = [], 0.0
    while t < 300:
        starts.append((t, rnd.choice((300, 330))))
        t += rnd.uniform(0.6, 1.8)
    tracker, mc, frame, now = CentroidTracker(), MetricsCollector([road]), np.zeros((H, W, 3), np.uint8), 0
    for i in range(300 * 5):
        ts = i / 5
        dets = []
        for t0, y in starts:
            u = ts - t0
            if 0 <= u <= 1.6 and rnd.random() > 0.25:  # cruza la imagen en 1,6 s; el detector falla 1 de cada 4
                x = 960 - u / 1.6 * 1200
                dets.append(Detection((x, y - 110, x + 240, y), "vehiculo", 0.8))
        mc.update(tracker.update(dets, ts, frame), ts, (W, H), T0 + timedelta(seconds=ts))
        now = max(now, mc.live_counts()["zones"]["Surtidor 1"]["pump"]["now"])
    t = total(mc)
    stats = pump_stats(t["pumps"]["Surtidor 1"])
    assert now == 0 and t["vehicles"] == 0 and t["vehicles_max"] == 0
    assert stats["n"] == 0 and stats["obs_s"] > 250 and stats["occupied_pct"] < 2


def serving(stay=90.0, every=120.0, near_after=12.0):
    def scene(ts):
        k, u = int(ts // every), ts % every
        out = []
        if u < 4:  # llega
            out.append(car(300 + k, -200 + u * 125, 260, k * every, ts, first=FAR))
        elif u < 4 + stay:  # carga
            out.append(car(300 + k, 300, 260, k * every, ts, first=FAR))
            if u >= 4 + near_after:
                out.append(person(900, 280, 400, 0, ts))
        elif u < 10 + stay:  # se va
            out.append(car(300 + k, 300 + (u - 4 - stay) * 125, 260, k * every, ts, first=FAR))
        return out
    return scene


def test_cada_vehiculo_que_llega_y_carga_cuenta_una_vez():
    t = run(serving(), 600)
    assert t["veh_v"] == 2 and station_ok(t)
    assert t["vehicles"] == 5 and t["pump_vehicles"] == 5 and t["vehicles_max"] == 1
    assert 85 <= t["vehicles_dwell_s"] / 5 <= 95  # cargan 90 s
    # «hasta la atención»: desde que llega hasta que una persona se queda al lado (a los ~12 s de parar)
    assert t["pump_wait_n"] == 5 and t["pump_unattended"] == 0 and 11 <= t["pump_wait_s"] / 5 <= 16
    p = pump_stats(t["pumps"]["Surtidor 1"])
    assert p["n"] == 5 and 85 <= p["avg_s"] <= 95 and 60 <= p["occupied_pct"] <= 100


def test_nadie_se_acerca_cuenta_sin_atencion():
    t = run(serving(near_after=1e9), 240)
    assert t["vehicles"] == 2 and t["pump_wait_n"] == 0 and t["pump_unattended"] == 2


def test_parar_menos_de_veinte_segundos_no_es_cargar():
    assert STOP_MIN_SECONDS == 20
    assert run(serving(stay=12.0, every=60.0), 300)["vehicles"] == 0


def test_uno_detras_del_otro_en_el_mismo_surtidor():
    def scene(seen_leaving):
        def f(ts):
            k, u = int(ts // 80), ts % 80
            if u < 4:
                return [car(400 + k, -200 + u * 125, 260, k * 80.0, ts, first=FAR)]
            if u < 64:
                return [car(400 + k, 300, 260, k * 80.0, ts, first=FAR)]
            if u < 70 and seen_leaving:
                return [car(400 + k, 300 + (u - 64) * 125, 260, k * 80.0, ts, first=FAR)]
            return []  # se fue (o desapareció) y a los 10-16 s llega el siguiente al mismo lugar
        return f
    assert run(scene(True), 480)["vehicles"] == 6
    assert run(scene(False), 480)["vehicles"] == 6  # aunque no se vea irse a ninguno


def test_dos_a_la_vez_lado_a_lado():
    def scene(ts):
        k, u = int(ts // 140), ts % 140
        out = []
        for j, y in enumerate((180, 330)):
            first, tid = (-200, y, 20, y + 120), 700 + k * 2 + j
            if u < 4:
                out.append(car(tid, -200 + u * 125, y, k * 140.0, ts, first=first))
            elif u < 104:
                out.append(car(tid, 300, y, k * 140.0, ts, first=first))
            elif u < 110:
                out.append(car(tid, 300 + (u - 104) * 125, y, k * 140.0, ts, first=first))
        return out
    t = run(scene, 420)
    assert t["vehicles"] == 6 and t["vehicles_max"] == 2


def test_estacionado_todo_el_dia_va_aparte():
    def scene(ts):  # llega, se queda 2 horas (con cambios de número) : no es un cliente cargando
        if ts < 4:
            return [car(600, -200 + ts * 125, 250, 0.0, ts, first=FAR)]
        k = int(ts // 300)
        if ts - k * 300 < 20 and k:
            return []
        return [car(600 + k, 300, 250, k * 300.0 + 20, ts, first=FAR if k == 0 else (300, 250, 520, 370))]
    t = run(scene, 7200, fps=2)
    assert t["vehicles"] == 0 and t["pumps"]["Surtidor 1"]["parked"] == 1


def test_tapado_por_otro_vehiculo_sigue_siendo_el_mismo():
    def scene(ts):  # carga 3 minutos; un camión (fuera de la zona) lo tapa del segundo 58 al 122
        out = []
        if ts < 4:
            out.append(car(800, -200 + ts * 125, 260, 0, ts, first=FAR))
        elif ts < 60:
            out.append(car(800, 300, 260, 0, ts, first=FAR))
        elif 120 <= ts < 180:
            out.append(car(801, 300, 260, 120, ts, first=(300, 260, 520, 380)))
        if 58 <= ts < 122:
            out.append(car(850, 250, 300, 58, ts, first=(250, 300, 650, 520), w=400, h=220))
        return out
    t = run(scene, 260)
    assert t["vehicles"] == 1 and 170 <= t["vehicles_dwell_s"] <= 185


def test_mismo_lugar_y_llegar():
    a = (300, 260, 520, 380)
    assert same_place(a, (305, 258, 522, 384))  # el recuadro tiembla
    assert same_place(a, (300, 260, 420, 380))  # alguien pasa por delante: se ve la mitad
    assert not same_place(a, (560, 260, 780, 380))  # el surtidor de al lado
    assert came_from(FAR, a)  # vino desde el borde
    assert not came_from((300, 260, 420, 380), a)  # medio tapado y después entero: no llegó
    assert came_from((380, 150, 440, 185), (300, 260, 520, 380))  # venía de frente a la cámara: el recuadro creció


def playa(seed, secs=1800, parked=8, per_hour=30, flicker=70.0):
    """Una playa con el seguimiento de verdad: 8 estacionados dentro de una zona grande, clientes que llegan a 3
    lugares, tránsito por la calle y un detector que pierde a cada vehículo unos segundos cada ~70 s."""
    rnd = random.Random(seed)
    zone = Zone(name="Surtidores", type="pump", polygon=[(0.0, 0.25), (1.0, 0.25), (1.0, 1.0), (0.0, 1.0)])
    lots = [(40 + 115 * i, 150 + (i % 2) * 20, 105, 70) for i in range(parked)]
    spots = [(120, 300, 230, 130), (400, 300, 230, 130), (680, 300, 230, 130)]
    free_at, customers, t = [0.0, 0.0, 0.0], [], 0.0
    while True:
        t += rnd.expovariate(per_hour / 3600.0)
        if t > secs - 400:
            break
        j = min(range(3), key=lambda k: free_at[k])
        start, stay = max(t, free_at[j] + rnd.uniform(4, 15)), rnd.uniform(60, 300)
        customers.append((j, start, start + 5, start + 5 + stay, start + 10 + stay))
        free_at[j] = start + 10 + stay

    def outages():
        out, t = [], rnd.uniform(0, flicker)
        while t < secs:
            d = rnd.uniform(3, 25)
            out.append((t, t + d))
            t += d + rnd.expovariate(1.0 / flicker)
        return out
    lot_out, cust_out = [outages() for _ in lots], [outages() for _ in customers]
    street, t = [], 0.0
    while t < secs:
        t += rnd.expovariate(1 / 20.0)
        street.append(t)
    tracker, mc, frame = CentroidTracker(), MetricsCollector([zone]), np.zeros((H, W, 3), np.uint8)
    for i in range(int(secs * 3.76)):
        ts = i / 3.76
        dets = []

        def add(x, y, w, h, outs):
            if any(a <= ts < b for a, b in outs) or rnd.random() > 0.9:
                return
            jx, jy = rnd.uniform(-4, 4), rnd.uniform(-4, 4)
            w = w * 0.55 if rnd.random() < 0.05 else w  # alguien pasa por delante: se ve la mitad
            dets.append(Detection((x + jx, y + jy, x + w + jx, y + h + jy), "vehiculo", 0.8))
        for k, (x, y, w, h) in enumerate(lots):
            add(x, y, w, h, lot_out[k])
        for k, (j, t_in, t_stop, t_go, t_out) in enumerate(customers):
            x, y, w, h = spots[j]
            if t_in <= ts < t_stop:
                add(x, y + 230 * (1 - (ts - t_in) / 5), w, h, [])
            elif t_stop <= ts < t_go:
                add(x, y, w, h, cust_out[k])
            elif t_go <= ts < t_out:
                add(x, y + 240 * (ts - t_go) / 5, w, h, [])
        for t0 in street:
            if t0 <= ts < t0 + 6:
                add(-200 + (ts - t0) * 200, 60, 200, 110, [])
        tracks = tracker.update(dets, ts, frame)
        mc.update(tracks, ts, (W, H), T0 + timedelta(seconds=ts))
    return len(customers), total(mc), tracker._next_id - 1


def test_playa_con_el_seguimiento_de_verdad():
    """Cientos de números de seguimiento para una docena de clientes: la cuenta queda en los clientes de verdad (con el
    método viejo, un «vehículo» por cada número)."""
    for seed in (0, 2):
        truth, t, ids = playa(seed)
        assert ids > 8 * truth  # el seguimiento usó muchísimos más números que vehículos hubo
        assert abs(t["vehicles"] - truth) <= max(2, 0.2 * truth), (seed, truth, t["vehicles"])
        assert t["pumps"]["Surtidores"]["parked"] <= 8


def test_un_error_en_las_paradas_no_frena_la_camara(monkeypatch):
    mc = MetricsCollector([PUMP])
    monkeypatch.setattr(mc._stops, "update", lambda *a, **k: 1 / 0)
    mc.update([car(1, 300, 260, 0, 0.0)], 0.0, (W, H), T0)  # no levanta
    mc.update([car(1, 300, 260, 0, 0.5), person(2, 280, 400, 0, 0.5)], 0.5, (W, H), T0)
    assert mc._stops_failed and total(mc)["frames"] == 2


def test_los_cubos_del_metodo_viejo_no_suman_vehiculos():
    old = {**empty_bucket(), "vehicles": 4310, "pump_vehicles": 4800, "pump_wait_n": 4790, "pump_wait_s": 5000.0,
           "pump_unattended": 12, "vehicles_dwell_s": 300000.0, "vehicles_max": 14, "shop_visits": 3, "people": 7}
    old.pop("veh_v")  # (un cubo de antes del 19 dic no lo trae)
    clean = without_old_vehicles(old)
    assert not station_ok(old) and clean["vehicles"] == 0 and clean["pump_vehicles"] == 0 and clean["vehicles_max"] == 0
    assert clean["shop_visits"] == 3 and clean["people"] == 7  # lo de las personas no cambió
    new = {**empty_bucket(), "veh_v": 2, "vehicles": 9, "pump_vehicles": 9}
    assert without_old_vehicles(new) is new
    both = merge_bucket(clean, new)
    assert both["vehicles"] == 9 and both["veh_v"] == 2


def test_guardar_zonas_no_cuenta_dos_veces_al_que_esta_cargando():
    mc = MetricsCollector([PUMP])
    scene = serving(stay=200.0, every=400.0)
    for i in range(240):  # 60 s: llegó y está cargando
        mc.update(scene(i / 4), i / 4, (W, H), T0 + timedelta(seconds=i / 4))
    mc2 = mc.with_zones([PUMP, Zone(name="Tienda", type="shop", polygon=[(0.8, 0.0), (1, 0.0), (1, 0.2), (0.8, 0.2)])])
    for i in range(240, 1000):
        mc2.update(scene(i / 4), i / 4, (W, H), T0 + timedelta(seconds=i / 4))
    last = {b["bucket_start"]: b["data"] for b in list(mc.pending) + mc2.close()}  # (el servidor reemplaza la hora)
    t = empty_bucket()
    for data in last.values():
        t = merge_bucket(t, data)
    assert t["vehicles"] == 1
