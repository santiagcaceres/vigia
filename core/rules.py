"""Motor de reglas: convierte trayectorias de personas en eventos sospechosos.

El sistema no "sabe" que alguien robó: marca comportamientos que suelen acompañar un hurto
y cada evento lleva un conjunto de medidas (features) que después usa el modelo entrenado
con las etiquetas de la persona de entrenamiento para separar alertas reales de falsas.

Zonas (polígonos en coordenadas normalizadas 0..1):
  shelf       góndola / exhibidor con mercadería
  checkout    caja
  exit        salida del local
  restricted  zona prohibida (depósito, trastienda, detrás del mostrador)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, time

from .agresion import AGRESION, CAIDA, INTIMIDACION, AggressionConfig, AggressionEngine
from .geometry import BBox, Point, bbox_foot, point_in_polygon, segment_distance
from .gestos import (
    GESTURE_TYPES,
    MANO_BOLSA,
    MANO_BOLSILLO,
    MANO_ROPA,
    RETIRED_GESTURES,
    GestureConfig,
    GestureEngine,
)
from .schedule import DEFAULT_MARGIN_MIN, is_open, parse_hours
from .tracker import Track

# shelf/checkout/exit/restricted: reglas de hurto. entrance: conteo de ingresos (comercios); con `direction`,
# cuenta por separado los que entran y los que salen. pump/shop: estaciones de servicio (surtidor y tienda).
# staff: lugar de empleados (detrás del mostrador, depósito): quien lo pisa no cuenta como cliente en las métricas.
# aisle: pasillo (por donde se camina): solo métricas («a dónde van»); las reglas de hurto no lo miran.
# table: una mesa con sus sillas (plan «gastronomía»): ocupación, tiempo en la mesa y visitas del mozo (core/metrics.py).
ZONE_TYPES = ("shelf", "checkout", "exit", "restricted", "entrance", "pump", "shop", "staff", "aisle", "table")
# tipos que un agente viejo no conoce: viajan aparte (`extra_zones`) para que no deje de usar las demás zonas
NEW_ZONE_TYPES = ("staff", "aisle")
# las mesas viajan en otra lista más (`table_zones`): un agente que ya lee `extra_zones` pero no conoce «mesa»
# (una máquina sin reiniciar) rechazaría todas las zonas de la cámara
TABLE_ZONE_TYPES = ("table",)
# hacia dónde se mueve en la imagen una persona que ENTRA al local (zona entrance)
DIRECTIONS = {"abajo": (0.0, 1.0), "arriba": (0.0, -1.0), "derecha": (1.0, 0.0), "izquierda": (-1.0, 0.0)}
VEHICLE_LABEL = "vehiculo"
# una zona dibujada casi hasta el borde de la imagen va hasta el borde: a quien le quedan los pies cortados por el
# borde, el punto de los pies cae pegado al borde (Pasillo bebidas de Minas, 28 oct: la zona llegaba al 98 % del alto,
# la señora pisaba en el 99 % y nunca «estuvo» en la zona)
EDGE_SNAP = 0.03
# una línea de entrada más corta que esto (suma de lo que mide a lo ancho y a lo alto, de 0 a 1) es un clic doble
LINE_MIN_LENGTH = 0.03
# tipos de zona donde no se mide espera: el personal no espera y en el surtidor esperan vehículos (ya se mide aparte)
NO_WAIT_TYPES = ("staff", "pump", "table")  # (la mesa mide lo suyo: ocupación y visitas del mozo)

SALIDA_SIN_PAGO = "salida_sin_pago"
ZONA_RESTRINGIDA = "zona_restringida"
FUERA_DE_HORARIO = "fuera_de_horario"
RULE_TYPES = (SALIDA_SIN_PAGO, ZONA_RESTRINGIDA, FUERA_DE_HORARIO)
# «Merodeo» (tantos segundos frente a una góndola) ya no existe (29 oct, decisión del dueño): ni alerta, ni parámetro,
# ni métrica. El nombre queda para leer alertas viejas y lo que todavía mandan agentes y apps sin actualizar: en
# `rules` se ignora (`clean_rules`, `RuleConfig.from_dict`).
MERODEO = "merodeo"
RETIRED_RULES = (MERODEO,)
# alertas de lo que ya no se mira (el merodeo, «mano en la bolsa»): quedan en la base pero no se listan ni cuentan
RETIRED_TYPES = RETIRED_RULES + RETIRED_GESTURES
RETIRED_KEYS = ("loiter_seconds",)
# Alarma del DVR (llegada por Hik-Partner Pro) con persona, sin ninguna regla disparada en el clip.
ALARMA_DVR = "alarma_dvr"
# Los gestos (core/gestos.py) son tipos de evento pero NO reglas de `rules`: un agente viejo rechaza nombres que no
# conoce en enabled_rules o cooldown_seconds. Se configuran aparte, en analysis["gestures"]. El orden es el de
# siempre (con «merodeo» en su lugar): de él salen las variables de los modelos entrenados (core/scorer.py).
# La IA de movimientos de hurto (core/hurto_ia.py): aprende con los esqueletos de los clips marcados en la app y da
# alertas propias aunque no salte ninguna regla. Tampoco es una regla de `rules` (se configura en analysis["ia_hurto"]).
HURTO_IA = "hurto_ia"
HURTO_IA_NAME = "Posible hurto (IA de movimientos)"
# Plan «Violencia y acoso» (5 dic, core/agresion.py): agresiones entre personas (agarre o forcejeo, golpes, empujón) y caídas.
# Tampoco son reglas de `rules`: se configuran en analysis["agresion"] (una máquina sin actualizar ignora la clave).
# El orden importa: de él salen las variables de los modelos de filtro entrenados (core/scorer.py). Lo nuevo va siempre
# AL FINAL (y core/scorer.LEGACY_NAMES no cambia: un agente sin actualizar exige esa lista exacta).
# «Posible intimidación» (21 dic, plan «Prevenir acoso»): la da el mismo motor de las agresiones.
EVENT_TYPES = (SALIDA_SIN_PAGO, MERODEO, ZONA_RESTRINGIDA, FUERA_DE_HORARIO, ALARMA_DVR) + GESTURE_TYPES + (
    HURTO_IA, AGRESION, CAIDA, INTIMIDACION)
# El filtro de alertas (entrenado con lo que se marcó como hurto o falsa alarma) no toca estos: una agresión o una
# caída siempre llega a una persona (core/scorer.Scorer las deja pasar y server/training.py no las usa para entrenar)
UNFILTERED_TYPES = (AGRESION, CAIDA, INTIMIDACION)
# De más a menos grave: para elegir el tipo de un clip de alarma donde se disparan varias reglas.
RULE_PRIORITY = (AGRESION, SALIDA_SIN_PAGO, MANO_ROPA, MANO_BOLSILLO, MANO_BOLSA, HURTO_IA, CAIDA, INTIMIDACION,
                 ZONA_RESTRINGIDA, FUERA_DE_HORARIO)

SEVERITY = {SALIDA_SIN_PAGO: "alta", ZONA_RESTRINGIDA: "alta", MERODEO: "media", FUERA_DE_HORARIO: "media",
            ALARMA_DVR: "baja", MANO_BOLSILLO: "alta", MANO_ROPA: "alta", MANO_BOLSA: "media", HURTO_IA: "alta",
            AGRESION: "alta", CAIDA: "alta", INTIMIDACION: "media"}
BAG_LABELS = ("mochila", "cartera", "valija")  # objetos del detector (core/escena.py) que cuentan como bolsa
DEFAULT_COOLDOWNS = {SALIDA_SIN_PAGO: 8.0, ZONA_RESTRINGIDA: 15.0, FUERA_DE_HORARIO: 300.0}
_NUMERIC_KEYS = ("shelf_dwell_seconds", "checkout_min_seconds", "restricted_min_seconds")


def clean_rules(rules: dict | None) -> dict:
    """Las reglas sin lo que ya no existe (el merodeo y su tiempo): lo que se guarda y lo que viaja a los agentes."""
    out = {k: v for k, v in dict(rules or {}).items() if k not in RETIRED_KEYS}
    if out.get("enabled_rules") is not None:
        out["enabled_rules"] = [r for r in out["enabled_rules"] if r not in RETIRED_RULES]
    if isinstance(out.get("cooldown_seconds"), dict):
        out["cooldown_seconds"] = {k: v for k, v in out["cooldown_seconds"].items() if k not in RETIRED_RULES}
    return out


@dataclass(frozen=True)
class Zone:
    name: str
    type: str
    polygon: tuple[Point, ...]
    direction: str | None = None  # solo entrance: hacia dónde se entra (DIRECTIONS)
    # medir el tiempo de espera de los clientes en esta zona (caja, mostrador, fila): métricas, no reglas
    wait: bool = False
    # solo entrance: la entrada marcada como una LÍNEA (los dos puntos de `polygon`) con una flecha hacia adentro, en
    # vez de una zona. Se cuenta a quien la cruza: hacia la flecha entra, al revés sale (core/metrics.py). La flecha
    # sale perpendicular hacia el lado donde `core.geometry.line_side` da positivo: para darla vuelta se invierten los
    # dos puntos. No es un lugar: nadie «está» en ella
    line: bool = False

    def contains(self, nx: float, ny: float) -> bool:
        return not self.line and point_in_polygon(nx, ny, self.polygon)

    def near(self, nx: float, ny: float, margin: float) -> bool:
        """Adentro o a `margin` (fracción de la imagen) del borde."""
        if self.contains(nx, ny):
            return True
        if self.line or len(self.polygon) < 3:
            return False
        pts = self.polygon
        return any(segment_distance((nx, ny), pts[i], pts[(i + 1) % len(pts)]) <= margin for i in range(len(pts)))


@dataclass
class RuleConfig:
    shelf_dwell_seconds: float = 3.0
    checkout_min_seconds: float = 1.0
    restricted_min_seconds: float = 1.0
    cooldown_seconds: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_COOLDOWNS))
    opening_hours: tuple[time, time] | None = None
    # horario del local por día (core/schedule.py); si está, manda sobre opening_hours
    schedule: dict | None = None
    enabled_rules: tuple[str, ...] = RULE_TYPES
    # gestos de ocultamiento (viajan aparte de `rules`, en analysis["gestures"]); vacío = apagados
    gestures: GestureConfig = field(default_factory=GestureConfig)
    # agresiones y caídas (plan «Violencia y acoso», analysis["agresion"], core/agresion.py); vacío = apagadas
    aggression: AggressionConfig = field(default_factory=AggressionConfig)

    @property
    def pose_needed(self) -> bool:
        """Hay que mirar la postura de las personas: por los gestos o por las agresiones y caídas."""
        return bool(self.gestures.enabled or self.aggression.enabled)

    def pose_min_height(self, frame_h: float | None) -> float:
        """El alto mínimo de una persona para mirarle la postura (lo menos que pida lo que está prendido)."""
        mins = [c.min_height(frame_h) for c in (self.gestures, self.aggression) if c.enabled]
        return min(mins) if mins else self.gestures.min_height(frame_h)

    @classmethod
    def from_dict(cls, d: dict | None) -> "RuleConfig":
        d = clean_rules(d)  # lo que mandan servidores, apps y configuraciones de antes (merodeo) se ignora
        cfg = cls()
        for k in _NUMERIC_KEYS:
            if k in d:
                v = float(d.pop(k))
                if v < 0:
                    raise ValueError(f"{k} no puede ser negativo")
                setattr(cfg, k, v)
        cd = d.pop("cooldown_seconds", None)
        if cd:
            for k, v in cd.items():
                if k not in DEFAULT_COOLDOWNS:
                    raise ValueError(f"cooldown_seconds: regla desconocida {k!r}")
                cfg.cooldown_seconds[k] = float(v)
        oh = d.pop("opening_hours", None)
        if oh:
            cfg.opening_hours = (_hhmm(oh["start"]), _hhmm(oh["end"]))
        er = d.pop("enabled_rules", None)
        if er is not None:
            bad = [r for r in er if r not in RULE_TYPES]
            if bad:
                raise ValueError(f"enabled_rules: reglas desconocidas {bad}")
            cfg.enabled_rules = tuple(er)
        if d:
            raise ValueError(f"Reglas desconocidas: {sorted(d)}")
        return cfg


def _hhmm(s: str) -> time:
    try:
        hh, mm = s.split(":")
        return time(int(hh), int(mm))
    except Exception as exc:
        raise ValueError(f"Hora inválida {s!r}, usar 'HH:MM'") from exc


def snap_edge(v: float) -> float:
    """Una coordenada (0-1) a menos de `EDGE_SNAP` de un borde de la imagen, pegada al borde."""
    return 0.0 if v < EDGE_SNAP else 1.0 if v > 1.0 - EDGE_SNAP else v


def parse_zones(items: list[dict] | None) -> list[Zone]:
    zones: list[Zone] = []
    names: set[str] = set()
    for z in items or []:
        name, ztype = z.get("name"), z.get("type")
        if not name:
            raise ValueError("Cada zona necesita 'name'")
        if name in names:
            raise ValueError(f"Zona repetida: {name!r}")
        if ztype not in ZONE_TYPES:
            raise ValueError(f"Tipo de zona inválido {ztype!r}; usar uno de {ZONE_TYPES}")
        poly = tuple((float(x), float(y)) for x, y in z.get("polygon", []))
        line = bool(z.get("line"))
        if line and ztype != "entrance":
            raise ValueError(f"La zona {name!r}: solo la entrada se marca como una línea")
        if line and len(poly) != 2:
            raise ValueError(f"La línea de entrada {name!r} va con 2 puntos (sus dos puntas)")
        if not line and len(poly) < 3:
            raise ValueError(f"La zona {name!r} necesita al menos 3 puntos")
        if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in poly):
            raise ValueError(f"La zona {name!r} debe usar coordenadas normalizadas entre 0 y 1")
        poly = tuple((snap_edge(x), snap_edge(y)) for x, y in poly)
        if line and abs(poly[0][0] - poly[1][0]) + abs(poly[0][1] - poly[1][1]) < LINE_MIN_LENGTH:
            raise ValueError(f"La línea de entrada {name!r} es muy corta: marcala de un lado al otro de la puerta")
        # (en una línea el sentido lo da el orden de sus dos puntos: el `direction` de las zonas de antes no cuenta,
        # por si una app vieja se lo puso con «Aplicar a la elegida»)
        direction = None if line else (z.get("direction") or None)
        if direction is not None and (ztype != "entrance" or direction not in DIRECTIONS):
            raise ValueError(f"La zona {name!r}: el sentido de entrada va solo en zonas de entrada "
                             f"({', '.join(DIRECTIONS)})")
        wait = bool(z.get("wait")) and not line
        if wait and ztype in NO_WAIT_TYPES:
            raise ValueError(f"La zona {name!r}: el tiempo de espera se mide en zonas de clientes (no en "
                             "«Personal» ni en «Surtidor»)")
        names.add(name)
        zones.append(Zone(name, ztype, poly, direction, wait, line))
    return zones


def parse_config(config: dict | None) -> tuple[list[Zone], RuleConfig]:
    config = config or {}
    cfg = RuleConfig.from_dict(config.get("rules"))
    # el horario del local viaja aparte de las reglas (un agente viejo lo ignora en vez de fallar)
    cfg.schedule = parse_hours(config.get("schedule")) or None
    # los gestos también (un agente viejo ignora la clave)
    cfg.gestures = GestureConfig.from_dict(config.get("gestures"), strict=False)
    # y las agresiones y caídas (plan «Violencia y acoso»)
    a = config.get("agresion")
    cfg.aggression = AggressionConfig.from_dict(a if isinstance(a, dict) else None, strict=False)
    # las zonas de tipos nuevos viajan aparte (un agente viejo no conoce el tipo y rechazaría todas las zonas)
    extra = list(config.get("extra_zones") or config.get("staff_zones") or []) + list(config.get("table_zones") or [])
    # y las líneas de entrada, en otra lista (`line_zones`): una máquina sin actualizar pide 3 puntos por zona
    extra += list(config.get("line_zones") or [])
    return parse_zones(list(config.get("zones") or []) + extra), cfg


@dataclass
class RuleEvent:
    type: str
    severity: str
    track_id: int
    zone: str | None
    description: str
    ts: float
    bbox: BBox
    features: dict[str, float] = field(default_factory=dict)
    track_start_ts: float = 0.0  # desde cuándo está la persona en escena (para que el clip arranque ahí)
    others: tuple[int, ...] = ()  # las demás personas del hecho (una agresión: a quién): el clip sigue mientras se vean


@dataclass
class _TrackState:
    first_ts: float
    last_ts: float
    last_foot: Point | None = None
    last_shelf: tuple[str, float] | None = None  # última góndola pisada y cuándo (para los gestos)
    last_checkout: float | None = None  # cuándo estuvo en la caja (o junto a ella) por última vez (para los gestos)
    zone_since: dict[str, float] = field(default_factory=dict)
    totals: dict[str, float] = field(default_factory=lambda: {t: 0.0 for t in ZONE_TYPES})
    visits: dict[str, int] = field(default_factory=lambda: {t: 0 for t in ZONE_TYPES})
    max_shelf_dwell: float = 0.0
    path_len: float = 0.0
    pending_items: bool = False
    pending_zone: str | None = None
    pending_dwell: float = 0.0
    fired: set[tuple[str, str | None]] = field(default_factory=set)
    # cuánto cambió la imagen dentro de la persona (core/tracker: `motion`): lo más y cuántas veces se midió
    moved_max: float = 0.0
    moved_n: int = 0

    def still_thing(self) -> bool:
        """Lo que se sigue no se movió nada en todo el rato (con medidas suficientes): una cosa que el detector
        confundió con una persona (una silla, un exhibidor), no alguien que entró caminando."""
        return self.moved_n >= STILL_THING_SAMPLES and self.moved_max < STILL_THING_MOTION


# (8 dic) algo que desde que se lo sigue nunca cambió más que esto de su recuadro (con al menos STILL_THING_SAMPLES
# medidas) no da alertas de zona, de violencia ni de caídas: es lo mismo que pide un gesto
# (core/gestos.GestureEngine.MOTION_MIN). Una persona de verdad que está quieta da la alerta apenas se mueve: la regla
# no se gasta mientras tanto
STILL_THING_MOTION = 0.006
STILL_THING_SAMPLES = 3


class RuleEngine:
    NEAR_SHELF_SECONDS = 5.0  # la toma cuenta si la persona pisó una góndola hasta tanto antes
    # (19 dic) «pisó una góndola» pide haber estado en zonas de góndola este rato en total. Auto servis el paso ·
    # Puerta 01: un hombre que entraba con un carrito rozó la zona un solo cuadro (0,2 s: el recuadro saltó cuando
    # el detector lo juntó con el carrito), en los 5 s siguientes estiró el brazo y lo volvió («toma») y 7 s después
    # metió la mano en el bolsillo: alerta en la puerta, de alguien que nunca estuvo en la góndola. En 7 días, 80 de
    # 3386 alertas de gestos de cámaras con góndolas eran de gente con menos de 1 s en ellas (ningún hurto, 1 dudosa)
    SHELF_MIN_SECONDS = 1.0
    # (17 dic) los gestos no avisan en la caja, ni junto a ella (los pies a menos de CHECKOUT_MARGIN del borde de la
    # zona: el cliente que paga se para delante del mostrador y la zona suele quedar dibujada un poco más allá), ni hasta
    # CHECKOUT_GRACE_SECONDS después de salir (guarda la billetera o el vuelto mientras se va). En Ancap San Luis, de
    # 3140 alertas de gestos en 7 días de las dos cajas, 2661 eran de gente que estuvo en la zona «Caja»; ninguna hurto
    CHECKOUT_MARGIN = 0.04
    CHECKOUT_GRACE_SECONDS = 10.0

    def __init__(self, zones: list[Zone], config: RuleConfig | None = None):
        self.zones = zones
        self.cfg = config or RuleConfig()
        self._states: dict[int, _TrackState] = {}
        self._last_fired: dict[tuple[str, str | None], float] = {}
        self.gestures = GestureEngine(self.cfg.gestures) if self.cfg.gestures.enabled else None
        self.aggression = AggressionEngine(self.cfg.aggression) if self.cfg.aggression.enabled else None
        self._people: list[Track] = []

    def update(self, tracks: list[Track], ts: float, frame_size: tuple[int, int],
               wall_time: datetime | None = None, objects: list | None = None) -> list[RuleEvent]:
        """`objects`: lo demás que ve el detector en el cuadro (Detection con label y bbox); de ahí salen los bolsos,
        carteras y mochilas para el gesto «mano en la bolsa»."""
        w, h = frame_size
        events: list[RuleEvent] = []
        live = {t.id for t in tracks}
        for tid in [k for k in self._states if k not in live]:
            del self._states[tid]
        if self.gestures is not None:
            self.gestures.forget(live)
        bags = [o.bbox for o in objects or () if getattr(o, "label", "") in BAG_LABELS]
        # las demás personas (para los gestos): las que se ven, o se vieron hace un segundo o menos (las que el
        # seguimiento recuerda por más tiempo pueden ser recuadros viejos que ya no están ahí)
        self._people = [t for t in tracks if t.label != VEHICLE_LABEL and (t.visible or ts - t.last_ts <= 1.0)]
        has_shelves = any(z.type == "shelf" for z in self.zones)
        visible = sum(1 for t in tracks if t.visible and t.label != VEHICLE_LABEL)

        for t in tracks:
            if t.label == VEHICLE_LABEL:
                continue  # las reglas de hurto son solo para personas
            st = self._states.setdefault(t.id, _TrackState(first_ts=t.first_ts, last_ts=ts))
            if not t.visible:
                if self.gestures is not None:  # que el motor de gestos sepa que no se la ve (corta las permanencias)
                    self.gestures.step(t.id, None, t.bbox, ts, near_shelf=False, at_checkout=False, staff=False,
                                       frame_h=h)
                continue
            dt = min(max(ts - st.last_ts, 0.0), 1.0)
            st.last_ts = ts
            motion = getattr(t, "motion", None)
            if motion is not None:
                st.moved_max, st.moved_n = max(st.moved_max, motion), st.moved_n + 1

            fx, fy = bbox_foot(t.bbox)
            nx, ny = fx / w, fy / h
            if st.last_foot is not None:
                st.path_len += math.hypot(nx - st.last_foot[0], ny - st.last_foot[1])
            st.last_foot = (nx, ny)

            now = {z.name: z for z in self.zones if z.contains(nx, ny)}
            if any(z.type == "checkout" and z.near(nx, ny, self.CHECKOUT_MARGIN) for z in self.zones):
                st.last_checkout = ts
            entered = [n for n in now if n not in st.zone_since]
            for n in entered:
                st.zone_since[n] = ts
                st.visits[now[n].type] += 1
            for n in [n for n in st.zone_since if n not in now]:
                del st.zone_since[n]
            for ztype in {z.type for z in now.values()}:
                st.totals[ztype] += dt

            def emit(rule: str, zone: str | None, desc: str) -> None:
                self._emit(events, rule, t, st, zone, ts, desc, visible, (w, h), wall_time)

            for name, zone in now.items():
                dwell = ts - st.zone_since[name]
                if zone.type == "shelf":
                    if st.totals["shelf"] >= self.SHELF_MIN_SECONDS:
                        st.last_shelf = (name, ts)
                    st.max_shelf_dwell = max(st.max_shelf_dwell, dwell)
                    if dwell >= self.cfg.shelf_dwell_seconds and not st.pending_items:
                        st.pending_items, st.pending_zone, st.pending_dwell = True, name, dwell
                    elif st.pending_items and st.pending_zone == name:
                        st.pending_dwell = max(st.pending_dwell, dwell)
                elif zone.type == "checkout":
                    if dwell >= self.cfg.checkout_min_seconds:
                        st.pending_items, st.pending_zone = False, None
                elif zone.type == "restricted":
                    if dwell >= self.cfg.restricted_min_seconds:
                        emit(ZONA_RESTRINGIDA, name, f"Persona #{t.id} en zona restringida «{name}»")
                elif zone.type == "exit":
                    if name in entered and st.pending_items:
                        emit(SALIDA_SIN_PAGO, name,
                             f"Persona #{t.id} salió por «{name}» tras {st.pending_dwell:.0f}s en "
                             f"«{st.pending_zone}» sin pasar por caja")

            if self.gestures is not None:
                self._gestures(t, st, now, ts, has_shelves, bags, events, visible, (w, h), wall_time)

            if self.cfg.schedule and wall_time is not None:
                # no en los 15 min antes de abrir y después de cerrar: ahí están los empleados abriendo o cerrando
                # (Minas, 9 nov: todas las alertas «fuera de horario» de las cámaras de adentro eran de ese rato)
                if not is_open(self.cfg.schedule, wall_time, DEFAULT_MARGIN_MIN):
                    emit(FUERA_DE_HORARIO, None, f"Persona #{t.id} detectada con el local cerrado")
            elif self.cfg.opening_hours and wall_time is not None:
                start, end = self.cfg.opening_hours
                if not _within(wall_time.time(), start, end):
                    emit(FUERA_DE_HORARIO, None,
                         f"Persona #{t.id} detectada fuera de horario ({start:%H:%M}-{end:%H:%M})")
        if self.aggression is not None:
            self._aggression(tracks, ts, events, visible, (w, h), wall_time)
        return events

    def _aggression(self, tracks: list[Track], ts: float, events: list, visible: int, size: tuple[int, int],
                    wall) -> None:
        """Agresiones entre personas y caídas (core/agresion.py), con la postura de este cuadro."""
        people = [t for t in tracks if t.visible and t.label != VEHICLE_LABEL]
        by_id = {t.id: t for t in people}
        w, h = size
        for hit in self.aggression.update(ts, people, size):
            t = by_id.get(hit.actor)
            st = self._states.get(hit.actor)
            if t is None or st is None or st.still_thing():  # (una cosa que no se mueve no se cae ni pelea)
                continue
            fx, fy = bbox_foot(t.bbox)
            zone = next((z.name for z in self.zones if w and h and z.contains(fx / w, fy / h)), None)
            feats = {**track_features(t, st, ts, visible, size, wall), **hit.features}
            others = (hit.other,) if hit.other is not None else ()
            start = min([st.first_ts] + [self._states[o].first_ts for o in others if o in self._states])
            events.append(RuleEvent(hit.type, SEVERITY[hit.type], t.id, zone, hit.description, ts, t.bbox, feats,
                                    start, others))

    def _gestures(self, t: Track, st: _TrackState, now: dict, ts: float, has_shelves: bool, bags: list,
                  events: list, visible: int, size: tuple[int, int], wall) -> None:
        """Gestos de ocultamiento de una persona (si se le miró la postura en este cuadro)."""
        # (rozar la zona un instante no cuenta: last_shelf se anota recién con SHELF_MIN_SECONDS en góndolas)
        near = has_shelves and st.last_shelf is not None and ts - st.last_shelf[1] <= self.NEAR_SHELF_SECONDS
        # (21 dic, pedido del dueño con una alerta de alguien parado en la puerta: «que solo avisen si está dentro de
        # la zona») el gesto avisa solo con los pies dentro de una góndola marcada en ese momento. Una cámara sin
        # ninguna góndola marcada no da alertas de gestos (antes avisaba en toda la imagen). En los 3 días anteriores,
        # de 1747 alertas de gestos, 231 fueron con la persona fuera de las góndolas y 258 en cámaras sin góndolas
        # (ninguna marcada hurto ni dudosa); dentro, 1258 (1 dudosa)
        inside = any(z.type == "shelf" for z in now.values())
        mine = [b for b in bags if _belongs(b, t.bbox)]
        # otras personas: no los recuadros que caen casi enteros dentro del de esta (el detector a veces da otro
        # recuadro con el torso y el brazo estirado de la misma persona)
        others = [o.bbox for o in self._people if o.id != t.id and _inside_ratio(o.bbox, t.bbox) < 0.8]
        # en la caja, junto a ella o recién salido de ella (pagar: CHECKOUT_MARGIN, CHECKOUT_GRACE_SECONDS)
        at_checkout = st.last_checkout is not None and ts - st.last_checkout <= self.CHECKOUT_GRACE_SECONDS
        hits = self.gestures.step(t.id, t.kpts, t.bbox, ts, near_shelf=near, at_checkout=at_checkout,
                                  staff=any(z.type == "staff" for z in now.values()), bags=mine,
                                  others=others, frame_h=size[1], motion=getattr(t, "motion", None),
                                  person=getattr(t, "kpts_score", None), outside=not inside)
        person = self.gestures.people.get(t.id)
        if person is not None and person.take_ts == ts and st.last_shelf is not None and not st.pending_items:
            # una toma de verdad (brazo al estante y vuelta) frente a una góndola: «tomó algo»
            st.pending_items, st.pending_zone, st.pending_dwell = True, st.last_shelf[0], 0.0
        for hit in hits:
            zone = st.last_shelf[0] if st.last_shelf is not None else None
            feats = {**track_features(t, st, ts, visible, size, wall), **hit.features}
            events.append(RuleEvent(hit.type, SEVERITY[hit.type], t.id, zone, hit.description, ts, t.bbox, feats,
                                    st.first_ts))

    def _emit(self, events, rule, t, st, zone, ts, description, visible, size, wall) -> None:
        if rule not in self.cfg.enabled_rules:
            return
        if st.still_thing():  # una cosa que el detector confunde con una persona (de noche, en un depósito…)
            return
        key = (rule, zone)
        if key in st.fired:
            return
        last = self._last_fired.get(key)
        if last is not None and ts - last < self.cfg.cooldown_seconds.get(rule, 10.0):
            return
        st.fired.add(key)
        self._last_fired[key] = ts
        feats = track_features(t, st, ts, visible, size, wall)
        events.append(RuleEvent(rule, SEVERITY[rule], t.id, zone, description, ts, t.bbox, feats, st.first_ts))

    def progress(self, ts: float) -> dict[int, dict]:
        """Por persona (llamar después de `update`): en qué zonas está parada y hace cuántos segundos, y si ya
        «tomó algo» (estuvo en una góndola y todavía no pasó por caja). Lo muestra el ajuste de cámaras."""
        types = {z.name: z.type for z in self.zones}
        return {tid: {"zones": [(n, types.get(n, ""), ts - since) for n, since in st.zone_since.items()],
                      "took": st.pending_items,
                      "gesture": self.gestures.progress(tid, ts) if self.gestures is not None else None,
                      # agresiones y caídas: lo que va midiendo de esta persona, (texto, ya alcanza) por renglón
                      "aggr": self.aggression.progress(tid, ts) if self.aggression is not None else []}
                for tid, st in self._states.items()}

    def current_features(self, tracks: list[Track], ts: float, frame_size: tuple[int, int],
                         wall_time: datetime | None = None) -> dict[int, dict[str, float]]:
        """Medidas actuales de cada persona visible (llamar después de update con el mismo cuadro)."""
        visible = sum(1 for t in tracks if t.visible and t.label != VEHICLE_LABEL)
        return {t.id: track_features(t, self._states[t.id], ts, visible, frame_size, wall_time)
                for t in tracks if t.visible and t.id in self._states}


# medidas que se guardan con la alerta para estudiar después si separan lo que no es una persona (8 dic); el filtro de
# alertas no las usa (no están en core/scorer.FEATURE_NAMES)
EXTRA_FEATURES = ("det_conf", "img_motion", "pose_person")


def track_features(t: Track, st: _TrackState, ts: float, visible: int,
                   size: tuple[int, int], wall: datetime | None) -> dict[str, float]:
    age = max(ts - st.first_ts, 0.0)
    _, h = size
    feats = {
        "track_age_s": age,
        "shelf_total_s": st.totals["shelf"],
        "checkout_total_s": st.totals["checkout"],
        "restricted_total_s": st.totals["restricted"],
        "max_shelf_dwell_s": st.max_shelf_dwell,
        "shelf_visits": float(st.visits["shelf"]),
        "path_len": st.path_len,
        "mean_speed": st.path_len / max(age, 0.5),
        "people_in_scene": float(visible),
        "bbox_h": (t.bbox[3] - t.bbox[1]) / h if h else 0.0,
        "has_time": 0.0,
        "hour_sin": 0.0,
        "hour_cos": 0.0,
        # las medidas de los gestos (core/gestos.py) las completa la alerta de gesto
        "gesture_dwell_s": 0.0, "since_take_s": 0.0, "takes": 0.0, "reaches": 0.0, "wrist_conf_drop": 0.0,
        "bag_seen": 0.0, "pose_ok_ratio": 0.0,
    }
    if wall is not None:
        hour = wall.hour + wall.minute / 60.0
        feats.update(has_time=1.0, hour_sin=math.sin(2 * math.pi * hour / 24),
                     hour_cos=math.cos(2 * math.pi * hour / 24))
    if getattr(t, "conf", None) is not None:  # (para medir si separa lo que no es una persona: el filtro no la usa)
        feats["det_conf"] = t.conf
    return {k: round(float(v), 4) for k, v in feats.items()}


def _inside_ratio(a: BBox, b: BBox) -> float:
    """Qué parte del recuadro `a` cae dentro de `b` (0 a 1)."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return iw * ih / area


def _belongs(bag: BBox, person: BBox) -> bool:
    """El bolso es de esta persona: su centro cae dentro del recuadro de la persona agrandado 20 %."""
    cx, cy = (bag[0] + bag[2]) / 2, (bag[1] + bag[3]) / 2
    mx, my = 0.2 * (person[2] - person[0]), 0.2 * (person[3] - person[1])
    return person[0] - mx <= cx <= person[2] + mx and person[1] - my <= cy <= person[3] + my


def _within(now: time, start: time, end: time) -> bool:
    if start <= end:
        return start <= now <= end
    return now >= start or now <= end
