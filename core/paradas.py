"""Vehículos que paran en los surtidores (plan «estación»): cuántos, cuánto se quedan y cuánto tardan en atenderlos.

Hasta el 19 dic se contaba un vehículo cada vez que el seguimiento le daba un número nuevo: un auto estacionado que
el detector pierde un momento y vuelve a encontrar contaba de nuevo (en producción, uno cada ~80 segundos por cada
vehículo a la vista), y el total del cliente sumaba todas las cámaras de la playa. Ancap San Luis dio «276.410
vehículos» en una semana.

Ahora se cuenta **el lugar**, no el número de seguimiento. Una **parada** es un vehículo quieto en una zona
«Surtidor»:

- Empieza cuando un vehículo aparece con su punto de apoyo en la zona y queda anclada a ese recuadro. El ancla no
  sigue al vehículo quieto; al que viene andando sí (ancla nueva cada vez que se corre), pero un ancla que dura menos
  de `STILL_SECONDS` no junta tiempo parado: el que cruza la zona no cuenta.
- Mientras haya un vehículo en ese mismo lugar (`same_place`) es la misma parada **aunque el seguimiento le cambie el
  número**, si el número nuevo apareció ahí (su primera detección fue en ese lugar). Si deja de verse se la espera
  `STOP_GRACE_SECONDS` (más si otro vehículo se le puso delante) y después queda como «fantasma»
  `STOP_GHOST_SECONDS`, por si el detector lo vuelve a encontrar en el mismo lugar.
- **Cuenta como vehículo solo si se lo vio llegar** (`_Stop.arrived`): vino andando desde otro lugar de la imagen (o
  acercándose a la cámara) hasta donde paró. El que «aparece» ya parado es uno que estaba (el detector lo había
  perdido, la cámara se reconectó, estaba estacionado desde antes): no cuenta de nuevo. Así, por más que el
  seguimiento cambie números, no se puede contar más vehículos que llegadas se vieron.
- Y si estuvo quieto entre `STOP_MIN_SECONDS` y `STOP_MAX_SECONDS`: menos es pasar o maniobrar; más es un vehículo
  estacionado o el camión cisterna (va aparte, en `parked`).
- Termina cuando pasa el rato sin verlo, o en el momento en que otro vehículo que llegó ocupa su lugar.

Atención: el tiempo desde que el vehículo llegó hasta que una persona se queda `NEAR_SECONDS` al lado (puede ser el
pistero o quien baja del auto: no se distinguen).

Lo que hay que saber: cada surtidor se marca en **una sola cámara** (si dos cámaras ven el mismo surtidor y las dos lo
tienen marcado, ese vehículo cuenta dos veces); la zona va sobre el lugar donde paran a cargar, no sobre toda la playa
(un auto que carga y después estaciona dentro de la misma zona cuenta dos veces); un vehículo que llega sin que se lo
vea venir (tapado por otro) no cuenta; y uno medio tapado mucho rato puede contar de más. Probado con recuadros
simulados y con el seguimiento de verdad sobre una playa simulada, **nunca contra un conteo a mano en una estación**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from .geometry import BBox, bbox_center, iou

STOP_MIN_SECONDS = 20.0  # quieto menos que esto en el surtidor: pasó, maniobró o esperó un momento; no cargó
STOP_MAX_SECONDS = 30 * 60.0  # quieto más que esto no es un cliente cargando
STOP_GRACE_SECONDS = 30.0  # sin verlo este rato = se fue (o el detector lo perdió: ver el fantasma)
STOP_GHOST_SECONDS = 180.0  # el lugar se recuerda este rato por si el detector lo vuelve a encontrar ahí
STOP_HIDDEN_MAX_SECONDS = 900.0  # tapado por otro vehículo: se lo espera como mucho esto
STOP_IOU = 0.4  # cuánto se tienen que pisar dos recuadros para ser «el mismo lugar»…
PLACE_SHIFT = 0.5  # …o tener los centros a menos de esta parte del lado más corto, con un tamaño parecido:
PLACE_AREA = 2.5  # (uno no más de estas veces el otro)
ARRIVE_SHIFT = 1.0  # «llegó»: vino desde más lejos que esto (en lados cortos del vehículo)…
ARRIVE_GROW = 2.5  # …o el recuadro creció estas veces (se acercó a la cámara)
ANCHOR_BLEND, ANCHOR_IOU = 0.1, 0.4  # el ancla se va acomodando al recuadro del vehículo quieto (si se parecen)
CONTAINED = 0.7  # el mismo número de seguimiento, con el recuadro dentro del ancla: sigue ahí, medio tapado
STILL_SECONDS = 3.0  # un ancla que dura menos que esto es un vehículo andando
OWNER_GAP_SECONDS = 3.0  # para decir «se movió» hay que haberlo visto en su lugar hace menos que esto
# de un cuadro al siguiente un vehículo no se corre más que esto (en lados cortos suyos, más lo que anda por segundo).
# Si un número de seguimiento da un salto así, el seguimiento se lo pasó a otro vehículo (el que pasa por delante de
# uno quieto que el detector perdió): desde ahí es un vehículo que «aparece» en ese lugar, no uno que llegó
JUMP_STEP, JUMP_SPEED, JUMP_GAP_SECONDS = 0.8, 1.2, 1.5
SEEN_KEEP_SECONDS = 60.0
LONG_STAY_SECONDS = 600.0  # quieto hace más que esto: es un vehículo estacionado (ver el paso 4 de `update`)
SEEN_PART = 0.4  # del rato que cuenta como parado, el vehículo se tiene que haber visto al menos esta parte
OCCUPIED_AFTER = 5.0  # el surtidor está ocupado cuando un vehículo lleva esto quieto
NEAR_SECONDS = 1.5  # una persona este rato al lado del vehículo = lo atendieron
NEAR_GAP_SECONDS = 1.0  # el detector puede perder a la persona un momento sin que se corte ese rato
NEAR_SIDE, NEAR_ABOVE, NEAR_BELOW = 0.35, 0.10, 0.35  # «al lado»: el recuadro del vehículo agrandado (partes de su tamaño)


def new_pump() -> dict:
    """Lo que se guarda por surtidor en el cubo de la hora (se suma entre horas y cámaras; `max_s` el mayor). `n`:
    vehículos que llegaron y pararon; `parked`: quietos más de `STOP_MAX_SECONDS`; `static`: parados que no se vio
    llegar (no cuentan); `obs_s` / `occ_s`: segundos mirados y con un vehículo parado."""
    return {"n": 0, "sum_s": 0.0, "max_s": 0.0, "wait_n": 0, "wait_s": 0.0, "unattended": 0, "parked": 0,
            "static": 0, "obs_s": 0.0, "occ_s": 0.0}


def pump_stats(p: dict | None) -> dict:
    """Resumen de un surtidor (o de varios sumados): vehículos, tiempo promedio y máximo parado, cuánto tardó en
    acercarse alguien, cuántos se fueron sin que se acercara nadie y qué parte del tiempo mirado estuvo ocupado."""
    p = {**new_pump(), **{k: v for k, v in (p or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}}
    n, obs = p["n"], p["obs_s"]
    return {"n": n, "avg_s": (p["sum_s"] / n) if n else None, "max_s": p["max_s"] if n else None,
            "wait_n": p["wait_n"], "wait_avg_s": (p["wait_s"] / p["wait_n"]) if p["wait_n"] else None,
            "unattended": p["unattended"], "parked": p["parked"], "static": p["static"], "obs_s": obs,
            "occupied_pct": (100.0 * min(p["occ_s"], obs) / obs) if obs else None}


def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _shift(a: BBox, b: BBox) -> float:
    """Cuánto se corrió el centro de `a` a `b`, en lados cortos del recuadro más grande (0,5 = medio vehículo)."""
    (ax, ay), (bx, by) = bbox_center(a), bbox_center(b)
    side = max(min(a[2] - a[0], a[3] - a[1]), min(b[2] - b[0], b[3] - b[1]), 1.0)
    return math.hypot(ax - bx, ay - by) / side


def same_place(a: BBox, b: BBox) -> bool:
    """Dos recuadros de vehículo son el mismo lugar: se pisan bastante, o tienen el centro casi en el mismo punto y un
    tamaño parecido (el recuadro de un auto quieto cambia cuando alguien le pasa por delante)."""
    if iou(a, b) >= STOP_IOU:
        return True
    big, small = max(_area(a), _area(b)), min(_area(a), _area(b))
    return _shift(a, b) <= PLACE_SHIFT and small > 0 and big / small <= PLACE_AREA


def came_from(origin: BBox, place: BBox) -> bool:
    """El vehículo llegó a `place` desde `origin`: vino desde más lejos que `ARRIVE_SHIFT`, o se acercó a la cámara
    (el recuadro creció). Correrse un poco o achicarse en el lugar no es llegar: es acomodarse o quedar medio tapado."""
    return _shift(origin, place) > ARRIVE_SHIFT or _area(place) >= ARRIVE_GROW * max(_area(origin), 1.0)


def here_from_start(first: BBox, place: BBox) -> bool:
    """Un número de seguimiento nuevo es el vehículo que ya estaba en `place`: su primera detección fue ahí."""
    return same_place(first, place) or _inside(first, place)


def _inside(b: BBox, of: BBox) -> bool:
    ix = max(0.0, min(b[2], of[2]) - max(b[0], of[0]))
    iy = max(0.0, min(b[3], of[3]) - max(b[1], of[1]))
    return _area(b) > 0 and ix * iy / _area(b) >= CONTAINED


@dataclass
class _Stop:
    zone: str
    bbox: BBox  # el ancla: dónde está parado (píxeles)
    origin: BBox  # de dónde venía el vehículo (dónde se lo detectó por primera vez, o el lugar que dejó)
    since_ts: float  # desde cuándo está en la zona (reloj del video)
    wall: datetime  # la hora de pared de `since_ts` (en qué cubo va)
    last_ts: float  # la última vez que se vio un vehículo ahí
    anchor_ts: float  # desde cuándo vale el ancla
    track_id: int  # el número de seguimiento que la sostiene
    still_s: float = 0.0  # segundos quieto en anclas anteriores (las que duraron STILL_SECONDS o más)
    hidden_since: float | None = None  # tapado por otro vehículo desde…
    hidden_ts: float = -1e9  # …y hasta (la última vez que se lo vio tapado)
    near_since: float | None = None  # una persona al lado desde…
    near_last: float = -1e9
    attended_at: float | None = None  # cuándo se acercó alguien (el comienzo de ese rato)
    lost_ts: float | None = None  # pasó la gracia sin verlo: «fantasma» desde…
    seen_s: float = 0.0  # segundos en que de verdad se vio un vehículo ahí

    def stopped_s(self) -> float:
        cur = self.last_ts - self.anchor_ts
        return self.still_s + (cur if cur >= STILL_SECONDS else 0.0)

    def parked_now(self) -> bool:
        """Hay un vehículo parado acá ahora (para «ocupado» y «ahora»): lleva `OCCUPIED_AFTER` quieto y se lo vio la
        mayor parte de ese rato. Un lugar por donde pasan vehículos uno atrás de otro (la calle dentro de la zona) no
        está ocupado: cada uno está ahí un cuadro."""
        secs = self.stopped_s()
        return self.lost_ts is None and secs >= OCCUPIED_AFTER and self.seen_s >= SEEN_PART * secs

    @property
    def arrived(self) -> bool:
        return came_from(self.origin, self.bbox)


class PumpStops:
    """Las paradas de una cámara. `book(wall)` devuelve el cubo de esa hora (lo da el `MetricsCollector`)."""

    def __init__(self, zones: list[str], book: Callable[[datetime], dict]):
        self.zones = list(zones)
        self._book = book
        self._stops: list[_Stop] = []
        self.done: dict[str, int] = {z: 0 for z in self.zones}  # vehículos ya contados por surtidor (para el vivo)
        self._seen: dict[int, tuple[BBox, float]] = {}  # número de seguimiento -> dónde y cuándo se lo vio por última vez
        self._born: dict[int, BBox] = {}  # número que dio un salto -> dónde «apareció» (en vez de su primera detección)

    def _first(self, track) -> BBox:
        """De dónde viene el vehículo de este número de seguimiento."""
        return self._born.get(track.id) or getattr(track, "first_bbox", None) or track.bbox

    # ---------------- por cuadro ----------------
    def update(self, vehicles: list, zone_of: Callable[[object], str | None], people_feet: list[tuple[float, float]],
               ts: float, wall: datetime, frame_dt: float, bucket: dict, open_now: bool = True) -> None:
        """`vehicles`: los vehículos que se ven en este cuadro (tracks); `zone_of(track)`: en qué zona «Surtidor» está
        (o None); `people_feet`: dónde pisa cada persona a la vista (píxeles); `bucket`: el cubo de esta hora."""
        by_id = {t.id: t for t in vehicles}
        where = {t.id: zone_of(t) for t in vehicles}
        free = set(by_id)
        jumped: set[int] = set()
        for t in vehicles:  # ¿el seguimiento le pasó este número a otro vehículo?
            prev = self._seen.get(t.id)
            if prev is not None:
                gap, moved = max(ts - prev[1], 0.0), _shift(prev[0], t.bbox)
                # visto recién: un salto que nadie da. Tras un rato sin verlo (el seguimiento «recuerda» y le da el
                # número a lo que aparezca cerca): si no reaparece en el mismo lugar, no se sabe que sea el mismo
                if moved > (JUMP_STEP + JUMP_SPEED * gap if gap <= JUMP_GAP_SECONDS else PLACE_SHIFT):
                    jumped.add(t.id)
                    self._born[t.id] = t.bbox
            self._seen[t.id] = (t.bbox, ts)
        if len(self._seen) > 200:
            for tid in [k for k, (_b, seen) in self._seen.items() if ts - seen > SEEN_KEEP_SECONDS]:
                self._seen.pop(tid, None)
                self._born.pop(tid, None)
        held: set[int] = set()  # paradas que en este cuadro tienen su vehículo (por `id()`)
        open_ = [s for s in self._stops if s.lost_ts is None]

        def hold(s: _Stop, t) -> None:
            if iou(s.bbox, t.bbox) >= ANCHOR_IOU:  # el ancla quedó de cuando venía frenando: se acomoda de a poco
                s.bbox = tuple((1 - ANCHOR_BLEND) * a + ANCHOR_BLEND * b for a, b in zip(s.bbox, t.bbox))
            s.last_ts, s.track_id, s.hidden_since = ts, t.id, None
            s.seen_s += frame_dt
            free.discard(t.id)
            held.add(id(s))

        # 1) el mismo número de seguimiento sigue en su lugar (o medio tapado, dentro de su lugar)
        for s in open_:
            t = by_id.get(s.track_id)
            if t is not None and t.id in free and t.id not in jumped and where[t.id] == s.zone and (
                    same_place(s.bbox, t.bbox) or (s.stopped_s() and _inside(t.bbox, s.bbox))):
                hold(s, t)
        # 2) otro número en el mismo lugar, que **apareció** ahí: el detector lo perdió y lo volvió a encontrar. El que
        #    llegó andando desde otro lado es otro vehículo (tiene su propia parada). Primero la parada vista más recién
        for s in sorted((s for s in open_ if id(s) not in held), key=lambda s: -s.last_ts):
            fits = [tid for tid in free if where[tid] == s.zone and same_place(s.bbox, by_id[tid].bbox)
                    and here_from_start(self._first(by_id[tid]), s.bbox)]
            if fits:
                hold(s, by_id[max(fits, key=lambda tid: iou(s.bbox, by_id[tid].bbox))])
        # 3) vehículos sin parada en una zona surtidor
        for tid in sorted(free):
            t, zone = by_id[tid], where[tid]
            if zone is None:
                continue
            # la parada que sostenía recién este mismo número (no otro vehículo al que el seguimiento le dio ese
            # número después)
            own = None if tid in jumped else next(
                (s for s in open_ if s.track_id == tid and id(s) not in held
                 and ts - s.last_ts <= OWNER_GAP_SECONDS and t.first_ts <= s.last_ts), None)
            if own is not None and own.zone == zone and not own.stopped_s():
                own.bbox, own.anchor_ts = t.bbox, ts  # viene andando: el ancla lo sigue
                hold(own, t)
                continue
            ghost = next((g for g in self._stops if g.lost_ts is not None and g.zone == zone
                          and same_place(g.bbox, t.bbox)
                          and (g.track_id == tid or here_from_start(self._first(t), g.bbox))), None)
            if ghost is not None:  # el detector lo había perdido un rato largo: es el mismo, sigue ahí
                ghost.lost_ts = None
                hold(ghost, t)
                continue
            # parada nueva. Si este número dejó recién un lugar donde estuvo quieto, viene de ahí (y esa parada queda
            # en su lugar, sin vehículo: si era que el seguimiento le pasó el número a otro que pasaba, el que estaba
            # quieto vuelve a aparecer ahí); si no, de donde se lo detectó por primera vez
            s = _Stop(zone, t.bbox, own.bbox if own is not None else self._first(t), ts, wall, ts, ts, tid)
            self._stops.append(s)
            free.discard(tid)
            held.add(id(s))
        # 4) las que quedaron sin vehículo
        settled = [h for h in self._stops if id(h) in held and h.arrived and h.stopped_s() >= STILL_SECONDS]
        for s in [s for s in self._stops if id(s) not in held]:
            new = next((h for h in settled if h in self._stops and same_place(h.bbox, s.bbox)), None)
            if new is not None and s.stopped_s() >= LONG_STAY_SECONDS:
                # «llegó» uno al lugar de un vehículo estacionado hace rato al que no se vio irse: lo más probable es
                # que el seguimiento le haya pasado el número de uno que pasaba. Sigue siendo el estacionado
                self._stops.remove(new)
                settled.remove(new)
                s.last_ts, s.track_id, s.lost_ts, s.hidden_since = ts, new.track_id, None, None
                s.seen_s += frame_dt
                held.add(id(s))
                continue
            if new is not None:
                self._end(s)  # otro vehículo, que llegó, ya está parado en su lugar: este se fue
                continue
            if s.lost_ts is not None:
                if ts - s.lost_ts > STOP_GHOST_SECONDS:
                    self._end(s)  # nadie volvió a aparecer ahí: terminó cuando se lo dejó de ver
                continue
            cx, cy = bbox_center(s.bbox)
            if any(t.bbox[0] <= cx <= t.bbox[2] and t.bbox[1] <= cy <= t.bbox[3] for t in vehicles):
                if s.hidden_since is None:  # otro vehículo delante: no corre la gracia
                    s.hidden_since = ts
                if ts - s.hidden_since <= STOP_HIDDEN_MAX_SECONDS:
                    s.hidden_ts = ts
            if ts - max(s.last_ts, s.hidden_ts) > STOP_GRACE_SECONDS:
                if s.stopped_s() < STILL_SECONDS:
                    self._stops.remove(s)  # nunca llegó a estar quieto
                else:
                    s.lost_ts = ts
        # 5) atención: una persona un rato al lado del vehículo
        for s in self._stops:
            if s.lost_ts is not None or s.attended_at is not None or not s.stopped_s():
                continue
            x1, y1, x2, y2 = s.bbox
            w, h = x2 - x1, y2 - y1
            near = any(x1 - NEAR_SIDE * w <= fx <= x2 + NEAR_SIDE * w and y1 - NEAR_ABOVE * h <= fy <= y2 + NEAR_BELOW * h
                       for fx, fy in people_feet)
            if near:
                if s.near_since is None or ts - s.near_last > NEAR_GAP_SECONDS:
                    s.near_since = ts
                s.near_last = ts
                if ts - s.near_since >= NEAR_SECONDS:
                    s.attended_at = s.near_since
        # 6) cuánto estuvo ocupado cada surtidor y cuántos vehículos parados a la vez
        busy = [s for s in self._stops if s.parked_now()]
        bucket["vehicles_max"] = max(bucket.get("vehicles_max", 0), len(busy))
        if open_now:
            for zone in self.zones:
                p = bucket["pumps"].setdefault(zone, new_pump())
                p["obs_s"] += frame_dt
                if any(s.zone == zone for s in busy):
                    p["occ_s"] += frame_dt

    def _end(self, s: _Stop) -> None:
        """La parada terminó: si se lo vio llegar y estuvo quieto lo que hay que estar, cuenta (en el cubo de la hora
        en que llegó)."""
        if s in self._stops:
            self._stops.remove(s)
        secs = s.stopped_s()
        if secs < STOP_MIN_SECONDS or s.seen_s < SEEN_PART * secs:
            return  # (un lugar por donde pasaron varios vehículos seguidos no es un vehículo parado)
        b = self._book(s.wall)
        p = b["pumps"].setdefault(s.zone, new_pump())
        if secs > STOP_MAX_SECONDS:
            p["parked"] += 1
            return
        if not s.arrived:
            p["static"] += 1
            return
        p["n"] += 1
        p["sum_s"] += secs
        p["max_s"] = max(p["max_s"], secs)
        b["vehicles"] += 1
        b["pump_vehicles"] += 1
        b["vehicles_dwell_s"] += secs
        self.done[s.zone] = self.done.get(s.zone, 0) + 1
        if s.attended_at is not None:
            wait = max(0.0, s.attended_at - s.since_ts)
            p["wait_n"] += 1
            p["wait_s"] += wait
            b["pump_wait_n"] += 1
            b["pump_wait_s"] += wait
        else:
            p["unattended"] += 1
            b["pump_unattended"] += 1

    def close(self) -> None:
        """Se detiene la cámara (o se cambian las zonas): las paradas abiertas valen hasta donde se las vio."""
        for s in list(self._stops):
            self._end(s)

    def live(self) -> dict[str, dict]:
        """Para mostrar en vivo, por surtidor: vehículos contados (los que ya se fueron más los que llegaron y están
        parados hace `STOP_MIN_SECONDS` o más) y cuántos hay parados ahora."""
        out = {z: {"n": self.done.get(z, 0), "now": 0} for z in self.zones}
        for s in self._stops:
            if s.zone not in out:
                continue
            secs = s.stopped_s()
            if s.parked_now():
                out[s.zone]["now"] += 1
            # (el que ya se fue sigue un rato en la lista, por si el detector lo vuelve a encontrar: ya cuenta)
            if STOP_MIN_SECONDS <= secs <= STOP_MAX_SECONDS and s.arrived and s.seen_s >= SEEN_PART * secs:
                out[s.zone]["n"] += 1
        return out
