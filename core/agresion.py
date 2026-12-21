"""Agresiones entre personas y caídas, a partir de la postura de cada persona (core/pose.py): plan «Violencia y acoso» (5 dic,
el dueño: «detectar situaciones de acoso en lugares públicos… un hombre agarrando una mujer o una discusión fuerte»).

Mira el comportamiento, no quién es quién: no adivina si es hombre o mujer (falla seguido desde una cámara, tiene
sesgos y el acoso no es en un solo sentido). Con imagen sola no hay «discusión fuerte» (eso pide audio); lo que se ve
es el contacto físico. Cuatro cosas, todas medidas en «largos de torso» T (de la mitad de los hombros a la mitad de
las caderas: no importa lo lejos que esté la persona):

1. **Agarre o forcejeo.** La mano de una persona sobre el cuerpo, el cuello o la cabeza, o el brazo (del hombro al
   codo) de otra, más cerca del cuerpo de la otra que del propio, durante `grab_seconds`, **con movimientos bruscos**
   (`agitation`: cuánto se mueven una respecto de la otra y las manos respecto del propio cuerpo). Sin movimientos
   bruscos no se avisa: una mano en el hombro, un abrazo o caminar de la mano son normales. De la mano a la mano no
   cuenta (caminar de la mano).
2. **Golpes.** La muñeca (o el tobillo: patadas) va rápido (`strike_speed`, respecto del propio cuerpo) derecho hacia
   la cabeza o el cuerpo de otra persona y termina sobre ella. Se avisa con `strikes` golpes en 4 s, o con uno solo
   si la otra persona se sacude enseguida (la cabeza o los hombros se mueven de golpe).
3. **Empujón.** Las manos de una persona sobre el cuerpo de otra y enseguida (1 s) la otra se aleja de golpe
   (`push_speed`) y al menos medio torso.
4. **Caída.** Una persona que estaba parada queda en el piso en menos de 2 s (el recuadro baja a menos del 60 % de su
   alto de parada, el torso queda acostado o el recuadro más ancho que alto, y las caderas cerca del piso) y sigue así
   `fall_seconds`. Quien se sienta (el torso sigue derecho), se agacha a levantar algo (las caderas quedan altas) o se
   acuesta despacio no cuenta. Quien sale por el borde de la imagen tampoco (el recuadro queda cortado).

5. **Intimidación** (21 dic, plan «Prevenir acoso»: «identificar si una persona agarra a alguien o si la está
   intimidando»). Sin sonido no se sabe qué se dicen: lo que se ve es que una persona **se aparta y la otra se le
   vuelve a poner encima**. Dos personas quedan cerca (el pecho de una a menos de `INTIM_NEAR` torsos del de la
   otra), B se aparta (la distancia se abre `INTIM_STEP` o más, y la que se movió fue B) y A se le vuelve a acercar
   (la que se movió fue A). Eso es un «ciclo». Avisa con `intim_cycles` ciclos en `intim_window` segundos; con uno
   solo si además A la tocó (la mano sobre ella) en ese rato; o con un **amago**: la mano de A va rápido hacia B, frena
   antes de tocarla y B se echa atrás de golpe. Quien camina detrás de otra persona, dos que conversan sin moverse,
   quien se acerca y se va, no dan ciclos. Lo que no se ve: lo que se dice, una mirada, cortarle el paso sin
   acercarse, seguir a alguien de lejos.

Es un indicio para que lo mire una persona enseguida, nunca una prueba. Los umbrales son un punto de partida: se ajustan
con escenas actuadas grabadas en el lugar (docs/guia-grabacion-agresiones) y después con lo que marquen los operadores.
Falla con gente chica en la imagen (lejos), de espaldas o tapada, en multitudes y de noche. Python puro: lo importa
también el servidor (para validar la configuración).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

AGRESION = "agresion"
CAIDA = "caida"
INTIMIDACION = "intimidacion"
AGGRESSION_TYPES = (AGRESION, CAIDA, INTIMIDACION)
TYPE_NAMES = {AGRESION: "Posible violencia o acoso", CAIDA: "Persona en el piso (posible agresión o caída)",
              INTIMIDACION: "Posible intimidación"}
KINDS = ("agarre", "golpe", "empujon", "caida", "intimidacion")
KIND_NAMES = {"agarre": "Agarre o forcejeo", "golpe": "Golpes", "empujon": "Empujón", "caida": "Caída al piso",
              "intimidacion": "Intimidación"}
KIND_TYPE = {"agarre": AGRESION, "golpe": AGRESION, "empujon": AGRESION, "caida": CAIDA,
             "intimidacion": INTIMIDACION}
# lo que mira cada plan: «Violencia y acoso» (5 dic) y «Prevenir acoso» (21 dic: agarre e intimidación; los golpes y
# el empujón van también, son el mismo aviso que el agarre; las caídas no: no son acoso)
VIOLENCE_KINDS = ("agarre", "golpe", "empujon", "caida")
HARASSMENT_KINDS = ("agarre", "golpe", "empujon", "intimidacion")

GOOD = 0.4  # confianza para usar un punto de la postura
REF_HEIGHT = 360.0  # `min_person_px` está pensado para un cuadro de este alto (como los gestos)
HIST_S = 3.0  # cuánto se recuerda de cada persona
FORGET_S = 5.0  # una persona que no se ve hace tanto se olvida
MAX_DT = 0.7  # dos cuadros más separados que esto no sirven para medir velocidades
GAP_S = 0.6  # un contacto que se corta menos que esto sigue siendo el mismo (la postura pierde una muñeca un cuadro)
STRIKE_WINDOW_S = 4.0  # golpes contados en esta ventana
STRIKE_DEBOUNCE_S = 0.3  # dos golpes a la misma persona, al menos esto separados (las dos manos juntas: uno)
REACTION_S = 0.6  # la sacudida de quien recibe un golpe, hasta tanto después
REACTION_SPEED = 2.5  # cabeza u hombros de quien lo recibe, en T por segundo
HANDS_FREE = 1.0  # T por segundo que las manos se mueven sin que sea brusco (el balanceo al caminar, el ruido)
PUSH_CALM = 1.0  # empujón: cuando la tocó, la otra persona no se estaba yendo (se aleja más lento que esto)
PUSH_WINDOW_S = 1.0  # el empujón: se aleja de golpe hasta tanto después del contacto
PUSH_MIN_MOVE = 0.4  # y al menos tanto (T) desde el contacto
FALL_TRANSITION_S = 2.0  # de parada a en el piso en menos de esto (si no, se acostó)
FALL_HEIGHT = 0.6  # en el piso: el recuadro queda más bajo que esto de su alto de parada
FALL_ANGLE = 55.0  # y el torso más inclinado que esto (grados desde la vertical)…
FALL_ASPECT = 1.0  # …o el recuadro más ancho que alto
HIPS_LOW = 0.3  # y las caderas a menos de tanto (de su alto de parada) del piso: agachada a levantar algo, no
UPRIGHT_ANGLE = 30.0  # parada: el torso a menos de esto de la vertical
UPRIGHT_ASPECT = 0.8  # y el recuadro bastante más alto que ancho
EDGE = 0.02  # un recuadro a menos de esto (parte de la imagen) del borde está cortado: no se mira si cayó
LOST_S = 1.5  # quien cae a veces pierde el número del seguimiento: lo nuevo que aparece ahí hereda su «estaba parado»
DUPLICATE = 0.8  # un recuadro casi entero dentro de otro es la misma persona (el detector da dos a veces)
# intimidación (distancias entre los pechos de las dos personas, en largos de torso; un torso ≈ medio metro)
INTIM_NEAR = 1.4  # «encima»: a menos de esto (unos 70 cm)
INTIM_STEP = 0.6  # apartarse: la distancia se abre al menos esto (un paso corto) desde lo más cerca que estuvieron
INTIM_BACK = 0.42  # volver a acercarse: se cierra al menos esto desde lo más lejos, y quedan otra vez «encima»
INTIM_MOVE = 0.35  # quien se aparta (o quien se vuelve a acercar) se movió al menos esto…
INTIM_SHARE = 2.0  # …y al menos tantas veces lo que se movió la otra persona en ese sentido
INTIM_FAR = 4.0  # más lejos que esto se separaron: lo que venía se olvida
INTIM_OPEN_S = 3.0  # el apartarse se mide desde lo más cerca de los últimos segundos
INTIM_CLOSE_S = 4.0  # si no se le volvió a acercar en este rato, no la siguió
INTIM_TOUCH_S = 0.4  # «la tocó»: la mano sobre la otra persona al menos esto
FEINT_NEAR = 1.2  # amago: la mano frena a menos de esto del cuerpo de la otra persona (sin tocarla)

_NUM_KEYS = ("grab_seconds", "agitation", "strike_speed", "strikes", "push_speed", "fall_seconds",
             "cooldown_seconds", "min_person_px", "intim_cycles", "intim_window")
_RANGES = {"grab_seconds": (0.2, 30.0), "agitation": (0.1, 20.0), "strike_speed": (0.5, 30.0), "strikes": (1, 10),
           "push_speed": (0.3, 20.0), "fall_seconds": (0.2, 60.0), "cooldown_seconds": (0.0, 3600.0),
           "min_person_px": (10.0, 720.0), "intim_cycles": (1, 10), "intim_window": (3.0, 120.0)}

Point = tuple[float, float]


@dataclass
class AggressionConfig:
    enabled: tuple[str, ...] = ()  # vacío = apagado
    grab_seconds: float = 1.5  # agarre: la mano sobre la otra persona al menos esto
    agitation: float = 1.2  # con movimientos bruscos (promedio, en T por segundo): sin esto no se avisa
    strike_speed: float = 4.0  # golpe: la mano o el pie a esta velocidad (T por segundo) hacia la otra persona
    strikes: float = 2  # golpes en 4 s para avisar (uno solo basta si la otra persona se sacude)
    push_speed: float = 2.0  # empujón: la otra persona se aleja a esta velocidad (T por segundo)
    fall_seconds: float = 2.0  # caída: sigue en el piso al menos esto
    # entre las mismas dos personas, un aviso cada tanto (agarre, golpes y empujón son el mismo incidente: un solo
    # aviso, con el clip de todo); una caída, por persona
    cooldown_seconds: float = 20.0
    # personas más chicas no se miran: alto en píxeles **en un cuadro de 360 de alto** (como los gestos)
    min_person_px: float = 90.0
    # intimidación: veces que una persona se aparta y la otra se le vuelve a acercar, en `intim_window` segundos
    # (una sola alcanza si además la tocó)
    intim_cycles: float = 2
    intim_window: float = 12.0

    @classmethod
    def all_on(cls) -> "AggressionConfig":
        """Lo del plan «Violencia y acoso»: agarre, golpes, empujón y caídas (como siempre)."""
        return cls(enabled=VIOLENCE_KINDS)

    @classmethod
    def for_plans(cls, violence: bool = False, harassment: bool = False) -> "AggressionConfig":
        """Lo que mira una cámara según sus planes: «Violencia y acoso» y/o «Prevenir acoso»."""
        want = set(VIOLENCE_KINDS if violence else ()) | set(HARASSMENT_KINDS if harassment else ())
        return cls(enabled=tuple(k for k in KINDS if k in want))

    @classmethod
    def from_dict(cls, d: dict | None, strict: bool = True) -> "AggressionConfig":
        """`strict` (el servidor, al guardar): una clave o un tipo desconocidos son error. Las máquinas y la app leen
        con `strict=False`: lo de una versión más nueva se ignora, así no dejan de analizar la cámara."""
        d = dict(d or {})
        cfg = cls()
        en = d.pop("enabled", None)
        if en is not None:
            if not isinstance(en, (list, tuple)):
                raise ValueError("agresion.enabled: va una lista")
            bad = [k for k in en if k not in KINDS]
            if bad and strict:
                raise ValueError(f"agresion.enabled: desconocidos {bad}")
            cfg.enabled = tuple(k for k in KINDS if k in en)
        for k in _NUM_KEYS:
            if k in d:
                try:
                    v = float(d.pop(k))
                except (TypeError, ValueError):
                    if strict:
                        raise ValueError(f"agresion.{k}: va un número") from None
                    continue
                lo, hi = _RANGES[k]
                if not (lo <= v <= hi) or not math.isfinite(v):
                    if strict:
                        raise ValueError(f"agresion.{k} fuera de rango ({lo:g} a {hi:g})")
                    continue
                setattr(cfg, k, v)
        if d and strict:
            raise ValueError(f"agresion: claves desconocidas {sorted(d)}")
        return cfg

    def to_dict(self, compact: bool = False) -> dict:
        """`compact` (lo que va a las máquinas): la lista y solo lo que difiere de los valores de siempre."""
        full = {"enabled": list(self.enabled), **{k: getattr(self, k) for k in _NUM_KEYS}}
        if not compact:
            return full
        base = AggressionConfig().to_dict()
        return {k: v for k, v in full.items() if k == "enabled" or v != base[k]}

    def min_height(self, frame_h: float | None) -> float:
        """Alto mínimo de una persona, en píxeles de un cuadro de `frame_h` de alto."""
        return self.min_person_px * (frame_h / REF_HEIGHT if frame_h else 1.0)


@dataclass
class AggressionHit:
    type: str  # AGRESION | CAIDA
    kind: str  # agarre | golpe | empujon | caida
    actor: int  # quien agarra, golpea o empuja (o quien cayó)
    other: int | None  # a quién (None en una caída)
    description: str
    features: dict[str, float]


# ---------- geometría ----------

def _d(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _mid(a: Point | None, b: Point | None) -> Point | None:
    if a is not None and b is not None:
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    return a if a is not None else b


def _seg(p: Point, a: Point, b: Point) -> float:
    """Distancia del punto `p` al segmento `a`-`b`."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    n = vx * vx + vy * vy
    t = 0.0 if n <= 1e-9 else max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / n))
    return math.hypot(p[0] - a[0] - t * vx, p[1] - a[1] - t * vy)


def _closest(p: Point, a: Point, b: Point) -> Point:
    vx, vy = b[0] - a[0], b[1] - a[1]
    n = vx * vx + vy * vy
    t = 0.0 if n <= 1e-9 else max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / n))
    return (a[0] + t * vx, a[1] + t * vy)


def _inside_ratio(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


@dataclass
class _Body:
    """Lo que hace falta de una persona en un cuadro (en píxeles del cuadro)."""
    ts: float
    box: tuple[float, float, float, float]
    T: float  # largo de torso
    sh: Point  # mitad de los hombros (estimada del recuadro si no se ve)
    hip: Point  # mitad de las caderas (ídem)
    head: Point
    torso_r: float  # «grosor» del cuerpo alrededor del segmento hombros-caderas
    angle: float | None  # inclinación del torso desde la vertical (grados; None sin postura)
    posed: bool  # hombros y caderas a la vista
    wrists: dict[str, Point | None] = field(default_factory=dict)
    elbows: dict[str, Point | None] = field(default_factory=dict)
    shoulders: dict[str, Point | None] = field(default_factory=dict)
    ankles: dict[str, Point | None] = field(default_factory=dict)
    low: Point | None = None  # mitad de las rodillas (o estimada): hasta dónde llega el cuerpo para las patadas
    # el pecho: la mitad de los hombros, solo si la postura ve los dos (aunque no se vean las caderas: alguien sentado
    # o de medio cuerpo). Para la intimidación: quién se aparta y quién se acerca
    chest: Point | None = None

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def aspect(self) -> float:
        return (self.box[2] - self.box[0]) / max(1e-6, self.height)

    @property
    def center(self) -> Point:
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)

    def touch(self, p: Point, margin: float = 0.0) -> str | None:
        """Qué parte de esta persona toca el punto `p` (cabeza, cuerpo, brazo) o None. `margin` en largos de torso."""
        T = self.T
        if _d(p, self.head) <= 0.45 * T + margin * T:
            return "cabeza"
        if _seg(p, self.sh, self.hip) <= self.torso_r + margin * T:
            return "cuerpo"
        for side in ("izq", "der"):
            s, e = self.shoulders.get(side), self.elbows.get(side)
            if s is not None and e is not None and _seg(p, s, e) <= (0.22 + margin) * T:
                return "brazo"
        return None

    def body_dist(self, p: Point, legs: bool = False) -> float:
        """Distancia de `p` a la cabeza o el cuerpo (con `legs`, también hasta las rodillas), en píxeles."""
        d = min(_d(p, self.head) - 0.45 * self.T, _seg(p, self.sh, self.hip) - self.torso_r)
        if legs and self.low is not None:
            d = min(d, _seg(p, self.hip, self.low) - 0.3 * self.T)
        return d

    def target(self, p: Point, legs: bool = False) -> Point:
        """El punto de la cabeza o el cuerpo más cercano a `p`."""
        best = min((_d(p, self.head), self.head),
                   (_d(p, c := _closest(p, self.sh, self.hip)), c), key=lambda x: x[0])
        if legs and self.low is not None:
            c = _closest(p, self.hip, self.low)
            if _d(p, c) < best[0]:
                best = (_d(p, c), c)
        return best[1]


def body_of(kp, box, ts: float = 0.0) -> _Body | None:
    """Una persona de un cuadro: con la postura (17 puntos de COCO: x, y, confianza) si se ve, y si no lo que se
    puede estimar del recuadro (sirve para recibir un contacto o para ver si cayó, no para agarrar ni golpear)."""
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    bh = y2 - y1
    cx = (x1 + x2) / 2
    pts: list | None = None
    if kp is not None:
        try:
            pts = [(float(p[0]), float(p[1]), float(p[2])) for p in kp]
        except (TypeError, ValueError, IndexError):
            pts = None
        if pts is not None and (len(pts) < 17 or not all(math.isfinite(v) for q in pts for v in q)):
            pts = None

    def P(i: int) -> Point | None:
        if pts is None or pts[i][2] < GOOD:
            return None
        return (pts[i][0], pts[i][1])

    ls, rs, lh, rh = P(5), P(6), P(11), P(12)
    sh, hip = _mid(ls, rs), _mid(lh, rh)
    posed = sh is not None and hip is not None and _d(sh, hip) >= 0.12 * bh
    if posed:
        T = _d(sh, hip)
        vx, vy = sh[0] - hip[0], sh[1] - hip[1]  # (de las caderas a los hombros: «para arriba» es y negativo)
        angle = math.degrees(math.acos(max(-1.0, min(1.0, -vy / max(1e-6, math.hypot(vx, vy))))))
    else:
        T = 0.3 * bh
        sh, hip = (cx, y1 + 0.18 * bh), (cx, y1 + 0.5 * bh)
        angle = None
    sw = _d(ls, rs) if ls is not None and rs is not None else 0.6 * T
    head = None
    if pts is not None:
        head = P(0) or _mid(P(3), P(4)) or _mid(P(1), P(2))
    if head is None:
        head = ((sh[0] + (sh[0] - hip[0]) * 0.45, sh[1] + (sh[1] - hip[1]) * 0.45) if posed else (cx, y1 + 0.08 * bh))
    low = _mid(P(13), P(14)) if pts is not None else None
    if low is None:
        low = (hip[0] + (hip[0] - sh[0]) * 0.8, hip[1] + (hip[1] - sh[1]) * 0.8)
    return _Body(ts, (x1, y1, x2, y2), max(T, 1.0), sh, hip, head, max(0.5 * sw, 0.35 * T) + 0.05 * T, angle, posed,
                 wrists={"izq": P(9), "der": P(10)}, elbows={"izq": P(7), "der": P(8)},
                 shoulders={"izq": ls, "der": rs}, ankles={"izq": P(15), "der": P(16)}, low=low,
                 chest=_mid(ls, rs) if ls is not None and rs is not None else None)


def _people(people) -> list[tuple[int, tuple, object]]:
    """(id, recuadro, postura) de las personas que se ven: Track (core/tracker.py, con `kpts`) o el registro de un
    cuadro (core/hurto_ia.frame_record: dicts con id, box, kp)."""
    out = []
    for p in people or ():
        if isinstance(p, dict):
            pid, box, kp = p.get("id"), p.get("box"), p.get("kp")
        else:
            if not getattr(p, "visible", True) or getattr(p, "label", "persona") != "persona":
                continue
            pid, box, kp = getattr(p, "id", None), getattr(p, "bbox", None), getattr(p, "kpts", None)
        if isinstance(pid, bool) or not isinstance(pid, int) or box is None:
            continue
        out.append((pid, box, kp))
    return out


# ---------- estado ----------

@dataclass
class _Contact:
    since: float | None = None  # desde cuándo A toca a B (con cortes de menos de GAP_S)
    last: float = -1e9  # último cuadro con contacto
    part: str = ""  # la última parte tocada
    ag: list[float] = field(default_factory=list)  # agitación de cada cuadro del contacto
    torso_at: float = -1e9  # último contacto en el cuerpo (para el empujón)
    torso_pos: Point | None = None  # dónde estaba B entonces (sus caderas)
    torso_away: float | None = None  # qué tan rápido se alejaba B en ese momento (T por segundo; None: no se sabe)
    # cuándo A le pegó a B: [segundo, la mano se quedó apoyada en el cuadro siguiente] (si se queda, era un empujón o
    # un agarre que llegó rápido, no un golpe)
    strikes: deque = field(default_factory=deque)


@dataclass
class _Stalk:
    """Intimidación de A a B: B se aparta y A se le vuelve a poner encima."""
    # (segundo, distancia entre los pechos en T, cuánto se apartó B de A en este cuadro, cuánto se acercó A a B)
    log: deque = field(default_factory=deque)
    phase: str = ""  # "" (no están cerca) · "cerca" · "aparte" (B se apartó: ¿A la sigue?)
    apart_at: float = 0.0  # cuándo se apartó B
    apart_i: float = 0.0  # desde qué segundo se mira si A se le vuelve a acercar (lo más lejos que estuvieron)
    cycles: deque = field(default_factory=deque)  # cuándo se completó cada «se apartó y se le volvió a acercar»
    touch_since: float | None = None  # desde cuándo la mano de A está sobre B
    touched: float = -1e9  # la última vez que A la tocó (la mano sobre ella INTIM_TOUCH_S o más)
    feint: float = -1e9  # el último amago de A (la mano rápido hacia B, sin llegar a tocarla)


@dataclass
class _Fall:
    stand_ts: float | None = None  # último cuadro parada
    stand_h: float | None = None  # alto del recuadro parada (promedio)
    down_since: float | None = None  # desde cuándo está en el piso (después de una caída rápida)
    down_last: float = -1e9


class AggressionEngine:
    """Se le pasa cada cuadro analizado (`update`) y avisa de agarres, golpes, empujones y caídas. Memoria acotada."""

    def __init__(self, cfg: AggressionConfig | None = None):
        self.cfg = cfg or AggressionConfig.all_on()
        self.hist: dict[int, deque[_Body]] = {}
        self.contacts: dict[tuple[int, int], _Contact] = {}
        self.falls: dict[int, _Fall] = {}
        self.stalks: dict[tuple[int, int], _Stalk] = {}  # (quien se acerca, quien se aparta)
        self._lost: list[tuple[float, Point, _Fall]] = []  # personas paradas que se dejaron de ver (por si cayeron)
        self._fired: dict[tuple, float] = {}
        self._last_ts: float | None = None

    def reset(self) -> None:
        self.hist.clear()
        self.contacts.clear()
        self.stalks.clear()
        self.falls.clear()
        self._lost.clear()
        self._fired.clear()
        self._last_ts = None

    def min_height(self, frame_h: float | None) -> float:
        return self.cfg.min_height(frame_h)

    # ----- un cuadro -----
    def update(self, ts: float, people, frame_size: tuple[int, int] = (0, 0)) -> list[AggressionHit]:
        if not isinstance(ts, (int, float)) or not math.isfinite(ts):
            return []
        if self._last_ts is not None and ts < self._last_ts - 1e-9:  # el reloj volvió atrás: de cero
            self.reset()
        self._last_ts = ts
        on = set(self.cfg.enabled)
        if not on:
            return []
        w, h = frame_size
        min_h = self.cfg.min_height(h or None)
        bodies: dict[int, _Body] = {}
        for pid, box, kp in _people(people):
            b = body_of(kp, box, ts)
            if b is not None:
                bodies[pid] = b
        # duplicados: un recuadro casi entero dentro de otro (el detector da dos para la misma persona a veces)
        ids = sorted(bodies, key=lambda i: -bodies[i].height)
        for i in list(ids):
            if i in bodies and any(j != i and j in bodies and bodies[j].height > bodies[i].height
                                   and _inside_ratio(bodies[i].box, bodies[j].box) >= DUPLICATE for j in ids):
                bodies.pop(i)
        self._remember(ts, bodies)
        hits: list[AggressionHit] = []
        n_people = float(len(bodies))
        if "caida" in on:
            for pid, b in bodies.items():
                hit = self._fall(pid, b, ts, (w, h), min_h)
                if hit is not None:
                    hits.append(hit)
        pair_kinds = on & {"agarre", "golpe", "empujon"}
        intim = "intimidacion" in on
        if (pair_kinds or intim) and len(bodies) >= 2:
            for a, ba in bodies.items():
                if ba.height < min_h:
                    continue
                for b, bb in bodies.items():
                    if b == a or _d(ba.hip, bb.hip) > 4.0 * max(ba.T, bb.T):
                        continue
                    if pair_kinds and ba.posed:  # para agarrar o golpear hay que ver sus manos
                        hits += self._pair(a, ba, b, bb, ts, pair_kinds, n_people)
                    if intim and bb.height >= min_h:
                        hit = self._intimidation(a, ba, b, bb, ts, n_people)
                        if hit is not None:
                            hits.append(hit)
        return hits

    def _remember(self, ts: float, bodies: dict[int, _Body]) -> None:
        for pid, b in bodies.items():
            q = self.hist.setdefault(pid, deque())
            q.append(b)
            while q and ts - q[0].ts > HIST_S:
                q.popleft()
        for pid in [p for p, q in self.hist.items() if not q or ts - q[-1].ts > FORGET_S]:
            del self.hist[pid]
        for pid in [p for p in self.falls if p not in bodies]:
            f = self.falls[pid]
            q = self.hist.get(pid)
            if (q and f.stand_ts is not None and ts - q[-1].ts <= 0.5  # se acaba de dejar de ver: por si cayó
                    and not any(x[2] is f for x in self._lost)):
                self._lost.append((q[-1].ts, q[-1].center, f))
            if not q or ts - q[-1].ts > FORGET_S:
                del self.falls[pid]
        self._lost = [x for x in self._lost if ts - x[0] <= LOST_S]
        for key in [k for k in self.contacts if k[0] not in self.hist or k[1] not in self.hist]:
            del self.contacts[key]
        for key in [k for k in self.stalks if k[0] not in self.hist or k[1] not in self.hist]:
            del self.stalks[key]
        for key in [k for k, t in self._fired.items() if ts - t > max(self.cfg.cooldown_seconds, 60.0)]:
            del self._fired[key]

    def _prev(self, pid: int, ts: float) -> _Body | None:
        """El cuadro anterior de una persona (si no pasó mucho)."""
        q = self.hist.get(pid)
        if not q or len(q) < 2:
            return None
        p = q[-2]
        return p if 0.02 < ts - p.ts <= MAX_DT else None

    def _cool(self, key: tuple, ts: float) -> bool:
        """Se puede avisar (no se avisó lo mismo entre las mismas personas hace poco); si se puede, queda anotado."""
        last = self._fired.get(key)
        if last is not None and ts - last < self.cfg.cooldown_seconds:
            return False
        self._fired[key] = ts
        return True

    # ----- caída -----
    def _fall(self, pid: int, b: _Body, ts: float, size: tuple[int, int], min_h: float) -> AggressionHit | None:
        f = self.falls.get(pid)
        if f is None:
            f = self.falls[pid] = _Fall()
            # ¿es alguien que estaba parado ahí y el seguimiento le cambió el número al caer?
            for x in self._lost:
                lost_ts, center, old = x
                if old.stand_h and _d(center, b.center) <= old.stand_h and ts - lost_ts <= LOST_S:
                    f.stand_ts, f.stand_h = old.stand_ts, old.stand_h
                    self._lost.remove(x)
                    break
        w, h = size
        cut = bool(w and h) and (b.box[0] <= EDGE * w or b.box[1] <= EDGE * h or b.box[2] >= (1 - EDGE) * w
                                 or b.box[3] >= (1 - EDGE) * h)
        upright = ((b.angle is not None and b.angle <= UPRIGHT_ANGLE and b.aspect <= UPRIGHT_ASPECT)
                   or (b.angle is None and b.aspect <= 0.6))
        if upright and not cut:
            if b.height >= 0.8 * min_h:
                f.stand_h = b.height if f.stand_h is None else 0.7 * f.stand_h + 0.3 * b.height
                f.stand_ts = ts
            f.down_since = None
            return None
        down = False
        if not cut and f.stand_h is not None and b.height <= FALL_HEIGHT * f.stand_h:
            if b.posed:  # el torso acostado (o un recuadro ancho) y las caderas cerca del piso: agachada no cuenta
                down = ((b.angle is not None and b.angle >= FALL_ANGLE) or b.aspect >= FALL_ASPECT) \
                    and b.box[3] - b.hip[1] <= HIPS_LOW * f.stand_h
            else:
                down = b.aspect >= 1.1
        if not down:
            if f.down_since is not None and ts - f.down_last > GAP_S:
                f.down_since = None
            return None
        f.down_last = ts
        if f.down_since is None:
            if f.stand_ts is not None and ts - f.stand_ts <= FALL_TRANSITION_S:
                f.down_since = ts  # cayó rápido (no se acostó despacio)
            return None
        dur = ts - f.down_since
        if dur < self.cfg.fall_seconds or not self._cool(("caida", pid), ts):
            return None
        f.stand_ts = None  # (hasta que se levante y vuelva a caer)
        desc = f"Persona #{pid}: cayó al piso y sigue ahí ({dur:.1f} s)".replace(".", ",")
        return AggressionHit(CAIDA, "caida", pid, None, desc,
                             {"ag_down_s": round(dur, 2), "ag_people": float(len(self.hist))})

    # ----- dos personas -----
    def _pair(self, a: int, ba: _Body, b: int, bb: _Body, ts: float, kinds: set[str],
              n_people: float) -> list[AggressionHit]:
        out: list[AggressionHit] = []
        key = (a, b)
        c = self.contacts.get(key)
        # ¿A toca a B? (la mano más cerca del cuerpo de B que del propio)
        part = None
        for w in ba.wrists.values():
            if w is None:
                continue
            p = bb.touch(w)
            own = _seg(w, ba.sh, ba.hip)  # (la mano colgando al costado, pegada a alguien que pasa, no es un contacto)
            if p is not None and _seg(w, bb.sh, bb.hip) < own and own > ba.torso_r + 0.1 * ba.T:
                if part is None or p == "cuerpo":
                    part = p
        pa, pb = self._prev(a, ts), self._prev(b, ts)
        T = (ba.T + bb.T) / 2
        if part is not None:
            if c is None:
                c = self.contacts[key] = _Contact()
            if c.strikes and pa is not None and abs(c.strikes[-1][0] - pa.ts) < 1e-6:
                c.strikes[-1][1] = True  # la mano que llegó rápido se quedó apoyada: no fue un golpe
            if c.since is None or ts - c.last > GAP_S:
                c.since, c.ag = ts, []
            c.last, c.part = ts, part
            if pa is not None and pb is not None and abs(pa.ts - pb.ts) < 1e-6:
                c.ag.append(self._agitation(pa, ba, pb, bb, T))
            if part == "cuerpo":
                c.torso_at, c.torso_pos = ts, bb.hip
                c.torso_away = (self._away(pa, ba, pb, bb) if pa is not None and pb is not None
                                and abs(pa.ts - pb.ts) < 1e-6 else None)
            if "agarre" in kinds:
                hit = self._grab(a, b, c, ts, n_people)
                if hit is not None:
                    out.append(hit)
        elif c is not None and c.since is not None and ts - c.last > GAP_S:
            c.since, c.ag = None, []
        if "golpe" in kinds and pa is not None:
            hit = self._strikes(a, ba, pa, b, bb, ts, n_people)
            if hit is not None:
                out.append(hit)
        if "empujon" in kinds and c is not None and pa is not None and pb is not None:
            hit = self._push(a, ba, pa, b, bb, pb, c, ts, n_people)
            if hit is not None:
                out.append(hit)
        return out

    @staticmethod
    def _agitation(pa: _Body, ca: _Body, pb: _Body, cb: _Body, T: float) -> float:
        """Qué tan brusco es el momento (T por segundo): cuánto se mueven una respecto de la otra (las caderas) más la
        mitad de lo que se mueve la mano más rápida respecto del propio cuerpo, por encima de lo que se balancea al
        caminar. Quietos, abrazados o caminando juntos da poco; un forcejeo, mucho."""
        dt = max(1e-3, ca.ts - pa.ts)
        rel = _d((cb.hip[0] - ca.hip[0], cb.hip[1] - ca.hip[1]), (pb.hip[0] - pa.hip[0], pb.hip[1] - pa.hip[1]))
        hands = 0.0
        for prev, cur in ((pa, ca), (pb, cb)):
            for side in ("izq", "der"):
                w0, w1 = prev.wrists.get(side), cur.wrists.get(side)
                if w0 is None or w1 is None:
                    continue
                hands = max(hands, _d((w1[0] - cur.hip[0], w1[1] - cur.hip[1]),
                                      (w0[0] - prev.hip[0], w0[1] - prev.hip[1])))
        T = max(T, 1.0)
        # (las manos se balancean al caminar: cuenta lo que pasa de HANDS_FREE)
        return rel / dt / T + 0.5 * max(0.0, hands / dt / T - HANDS_FREE)

    def _grab(self, a: int, b: int, c: _Contact, ts: float, n_people: float) -> AggressionHit | None:
        dur = ts - (c.since if c.since is not None else ts)
        if dur < self.cfg.grab_seconds or len(c.ag) < 2:
            return None
        ag = sum(c.ag) / len(c.ag)
        if ag < self.cfg.agitation:
            return None
        if not self._cool(("agresion", min(a, b), max(a, b)), ts):
            return None
        mutual = self.contacts.get((b, a))
        both = mutual is not None and mutual.since is not None and ts - mutual.last <= GAP_S
        where = {"cabeza": "de la cabeza o el cuello", "cuerpo": "del cuerpo", "brazo": "del brazo"}.get(c.part, "")
        desc = (f"Personas #{a} y #{b}: posible forcejeo ({dur:.1f} s agarradas, con movimientos bruscos)" if both else
                f"Persona #{a} agarró a #{b} {where} ({dur:.1f} s, con movimientos bruscos)").replace(".", ",")
        return AggressionHit(AGRESION, "agarre", a, b, desc,
                             {"ag_contact_s": round(dur, 2), "ag_agitation": round(ag, 3), "ag_mutual": float(both),
                              "ag_people": n_people, "ag_head": float(c.part == "cabeza")})

    def _strikes(self, a: int, ba: _Body, pa: _Body, b: int, bb: _Body, ts: float,
                 n_people: float) -> AggressionHit | None:
        dt = ba.ts - pa.ts
        hip_v = ((ba.hip[0] - pa.hip[0]) / dt, (ba.hip[1] - pa.hip[1]) / dt)
        c = self.contacts.get((a, b))
        limbs = [("mano " + s, pa.wrists.get(s), ba.wrists.get(s), False) for s in ("izq", "der")]
        limbs += [("pie " + s, pa.ankles.get(s), ba.ankles.get(s), True) for s in ("izq", "der")]
        for name, p0, p1, legs in limbs:
            if p0 is None or p1 is None:
                continue
            v = ((p1[0] - p0[0]) / dt - hip_v[0], (p1[1] - p0[1]) / dt - hip_v[1])
            speed = math.hypot(*v) / ba.T
            if speed < self.cfg.strike_speed:
                continue
            tgt = bb.target(p0, legs)
            to = (tgt[0] - p0[0], tgt[1] - p0[1])
            n = math.hypot(*to) * math.hypot(*v)
            if n <= 1e-9 or (to[0] * v[0] + to[1] * v[1]) / n < 0.5:
                continue  # no va hacia la otra persona
            end, start = bb.body_dist(p1, legs), bb.body_dist(p0, legs)
            if end > 0.35 * bb.T or start - end < 0.3 * bb.T:
                continue  # no termina sobre ella, o no se acercó
            if c is None:
                c = self.contacts[(a, b)] = _Contact()
            if c.strikes and ts - c.strikes[-1][0] < STRIKE_DEBOUNCE_S:
                continue
            c.strikes.append([ts, False])
        if c is None:
            return None
        while c.strikes and ts - c.strikes[0][0] > STRIKE_WINDOW_S:
            c.strikes.popleft()
        hits_at = [t for t, held in c.strikes if not held]
        n = len(hits_at)
        if not n:
            return None
        reacted = False
        held_now = c.since is not None and c.last == ts  # (la mano sigue sobre la otra persona: lo ve el agarre)
        if n < self.cfg.strikes and ts - hits_at[-1] <= REACTION_S and hits_at[-1] < ts and not held_now:
            # un solo golpe: avisa si quien lo recibe se sacude enseguida (cabeza u hombros de golpe)
            pb = self._prev(b, ts)
            if pb is not None:
                dtb = bb.ts - pb.ts
                jolt = max(_d(bb.head, pb.head), _d(bb.sh, pb.sh)) / dtb / bb.T
                reacted = jolt >= REACTION_SPEED
        if n < self.cfg.strikes and not reacted:
            return None
        if not self._cool(("agresion", min(a, b), max(a, b)), ts):
            return None
        c.strikes.clear()
        desc = (f"Persona #{a}: posibles golpes a #{b} ({n} en {STRIKE_WINDOW_S:.0f} s)" if n >= 2 else
                f"Persona #{a}: posible golpe a #{b} (la otra persona se sacudió)")
        return AggressionHit(AGRESION, "golpe", a, b, desc,
                             {"ag_strikes": float(n), "ag_reacted": float(reacted), "ag_people": n_people})

    def _push(self, a: int, ba: _Body, pa: _Body, b: int, bb: _Body, pb: _Body, c: _Contact, ts: float,
              n_people: float) -> AggressionHit | None:
        if (c.torso_pos is None or ts - c.torso_at > PUSH_WINDOW_S or abs(pa.ts - pb.ts) > 1e-6
                or c.torso_away is None or c.torso_away > PUSH_CALM):  # (ya se estaba yendo: pasó rozando)
            return None
        away = self._away(pa, ba, pb, bb)
        moved = _d(bb.hip, c.torso_pos) / bb.T
        if away < self.cfg.push_speed or moved < PUSH_MIN_MOVE:
            return None
        if not self._cool(("agresion", min(a, b), max(a, b)), ts):
            return None
        c.torso_pos = None
        desc = f"Persona #{a} empujó a #{b} (se alejó de golpe)"
        return AggressionHit(AGRESION, "empujon", a, b, desc,
                             {"ag_push": round(away, 3), "ag_people": n_people})

    @staticmethod
    def _away(pa: _Body, ba: _Body, pb: _Body, bb: _Body) -> float:
        """Qué tan rápido se aleja B de A (sus caderas, T de B por segundo; negativo si se acerca)."""
        dt = max(1e-3, ba.ts - pa.ts)
        ux, uy = pb.hip[0] - pa.hip[0], pb.hip[1] - pa.hip[1]
        n = math.hypot(ux, uy)
        if n <= 1e-6:
            return 0.0
        rel = ((bb.hip[0] - pb.hip[0]) - (ba.hip[0] - pa.hip[0]), (bb.hip[1] - pb.hip[1]) - (ba.hip[1] - pa.hip[1]))
        return (rel[0] * ux + rel[1] * uy) / n / dt / max(bb.T, 1.0)

    # ----- intimidación -----
    def _intimidation(self, a: int, ba: _Body, b: int, bb: _Body, ts: float, n_people: float) -> AggressionHit | None:
        """¿A intimida a B? B se aparta y A se le vuelve a poner encima (`intim_cycles` veces, o una si además la
        tocó), o A amaga un golpe y B se echa atrás. Se mide con el pecho de cada una (la mitad de los hombros)."""
        st = self.stalks.get((a, b))
        if ba.chest is None or bb.chest is None:
            if st is not None and st.log and ts - st.log[-1][0] > MAX_DT:
                st.phase = ""  # se dejó de ver a una de las dos: el ciclo a medias no vale
            return None
        T = max((ba.T + bb.T) / 2, 1.0)
        d = _d(ba.chest, bb.chest) / T
        if st is None:
            if d > INTIM_FAR:
                return None
            st = self.stalks[(a, b)] = _Stalk()
        pa, pb = self._prev(a, ts), self._prev(b, ts)
        synced = (pa is not None and pb is not None and abs(pa.ts - pb.ts) < 1e-6
                  and pa.chest is not None and pb.chest is not None)
        mb = ma = 0.0
        if synced:
            ux, uy = pb.chest[0] - pa.chest[0], pb.chest[1] - pa.chest[1]  # de A hacia B
            n = math.hypot(ux, uy)
            if n > 1e-6:
                mb = ((bb.chest[0] - pb.chest[0]) * ux + (bb.chest[1] - pb.chest[1]) * uy) / n / T  # B se aparta (+)
                ma = ((ba.chest[0] - pa.chest[0]) * ux + (ba.chest[1] - pa.chest[1]) * uy) / n / T  # A se acerca (+)
        elif st.log and ts - st.log[-1][0] > MAX_DT:
            st.phase = ""  # un hueco en el video: no se sabe quién se movió
        st.log.append((ts, d, mb, ma))
        while st.log and ts - st.log[0][0] > max(INTIM_OPEN_S, INTIM_CLOSE_S) + 1.0:
            st.log.popleft()
        win = self.cfg.intim_window
        while st.cycles and ts - st.cycles[0] > win:
            st.cycles.popleft()
        # ¿la mano de A está sobre B? (lo anota el agarre, que corre antes; sin agarre prendido no se sabe)
        c = self.contacts.get((a, b))
        if c is not None and c.since is not None and c.last == ts:
            if ts - c.since >= INTIM_TOUCH_S:
                st.touched = ts
        # (con una mano encima de la otra persona no es un amago: eso lo miran el agarre, los golpes y el empujón)
        holding = any(k is not None and k.since is not None and ts - k.last <= GAP_S
                      for k in (c, self.contacts.get((b, a))))
        if holding:
            st.feint = -1e9
        feint = self._feint(a, ba, pa, b, bb, pb, st, ts) if synced and not holding else False

        if d > INTIM_FAR:
            st.phase = ""
        elif st.phase == "":
            if d <= INTIM_NEAR:
                st.phase = "cerca"
        elif st.phase == "cerca":
            # lo más cerca que estuvieron en los últimos segundos y, desde ahí, quién se movió
            recent = [x for x in st.log if ts - x[0] <= INTIM_OPEN_S]
            i = min(range(len(recent)), key=lambda k: recent[k][1])
            if recent[i][1] > INTIM_NEAR:
                st.phase = ""  # se fueron separando de a poco: ya no están encima
            elif d - recent[i][1] >= INTIM_STEP:
                b_away = sum(x[2] for x in recent[i + 1:])
                a_away = -sum(x[3] for x in recent[i + 1:])
                if b_away >= INTIM_MOVE and b_away >= INTIM_SHARE * max(a_away, 0.0):
                    st.phase, st.apart_at, st.apart_i = "aparte", ts, ts
                else:  # el que se fue es A (o los dos): no es «se apartó»
                    st.phase = "" if d > INTIM_NEAR else "cerca"
                    st.log.clear()
                    st.log.append((ts, d, 0.0, 0.0))
        elif st.phase == "aparte":
            since = [x for x in st.log if x[0] >= st.apart_at]
            j = max(range(len(since)), key=lambda k: since[k][1])  # lo más lejos que estuvieron
            if ts - st.apart_at > INTIM_CLOSE_S:
                st.phase = "cerca" if d <= INTIM_NEAR else ""  # no la siguió
            elif since[j][1] - d >= INTIM_BACK and d <= INTIM_NEAR:
                a_in = sum(x[3] for x in since[j + 1:])
                b_in = -sum(x[2] for x in since[j + 1:])
                if a_in >= INTIM_MOVE and a_in >= INTIM_SHARE * max(b_in, 0.0):
                    st.cycles.append(ts)  # B se apartó y A se le volvió a poner encima
                st.phase = "cerca"
                st.log.clear()
                st.log.append((ts, d, 0.0, 0.0))

        n = len(st.cycles)
        touched = ts - st.touched <= win
        if not feint and not (n >= self.cfg.intim_cycles or (n >= 1 and touched)):
            return None
        # un solo aviso por pareja cada tanto, sea agarre, golpes o intimidación (es el mismo hecho)
        if not self._cool(("agresion", min(a, b), max(a, b)), ts):
            return None
        st.cycles.clear()
        st.feint = -1e9
        if feint:
            desc = f"Persona #{a}: posible intimidación a #{b} (amagó un golpe y la otra persona se echó atrás)"
        elif n >= self.cfg.intim_cycles:
            desc = (f"Persona #{a}: posible intimidación a #{b} (se apartó {n} veces y se le volvió a poner encima)")
        else:
            desc = f"Persona #{a}: posible intimidación a #{b} (la tocó, se apartó y se le volvió a poner encima)"
        return AggressionHit(INTIMIDACION, "intimidacion", a, b, desc,
                             {"ag_cycles": float(n), "ag_touch": float(touched), "ag_feint": float(feint),
                              "ag_people": n_people})

    def _feint(self, a: int, ba: _Body, pa: _Body, b: int, bb: _Body, pb: _Body, st: _Stalk, ts: float) -> bool:
        """Un amago: la mano de A va rápido derecho hacia la cabeza o el cuerpo de B y frena cerca sin tocarla (si la
        toca es un golpe: lo ve `_strikes`), y B se echa atrás de golpe en ese cuadro o el siguiente."""
        dt = ba.ts - pa.ts
        if ba.posed and dt > 1e-3:
            hip_v = ((ba.hip[0] - pa.hip[0]) / dt, (ba.hip[1] - pa.hip[1]) / dt)
            for side in ("izq", "der"):
                p0, p1 = pa.wrists.get(side), ba.wrists.get(side)
                if p0 is None or p1 is None:
                    continue
                v = ((p1[0] - p0[0]) / dt - hip_v[0], (p1[1] - p0[1]) / dt - hip_v[1])
                if math.hypot(*v) / ba.T < self.cfg.strike_speed:
                    continue
                tgt = bb.target(p1)  # (hacia donde quedó apuntando: la mano que sube a la cara sale de abajo)
                to = (tgt[0] - p0[0], tgt[1] - p0[1])
                n = math.hypot(*to) * math.hypot(*v)
                if n <= 1e-9 or (to[0] * v[0] + to[1] * v[1]) / n < 0.5:
                    continue  # no va hacia la otra persona
                end, start = bb.body_dist(p1), bb.body_dist(p0)
                if 0.35 * bb.T < end <= FEINT_NEAR * bb.T and start - end >= 0.3 * bb.T:
                    st.feint = ts  # frenó cerca, sin tocarla
        if ts - st.feint > REACTION_S:
            return False
        # ¿B se echa atrás? La cabeza o los hombros se alejan de A de golpe
        dtb = bb.ts - pb.ts
        if dtb <= 1e-3:
            return False
        ux, uy = pb.head[0] - pa.head[0], pb.head[1] - pa.head[1]
        n = math.hypot(ux, uy)
        if n <= 1e-6:
            return False
        back = max(((bb.head[0] - pb.head[0]) * ux + (bb.head[1] - pb.head[1]) * uy) / n,
                   ((bb.sh[0] - pb.sh[0]) * ux + (bb.sh[1] - pb.sh[1]) * uy) / n) / dtb / bb.T
        return back >= REACTION_SPEED

    # ----- para mostrar -----
    def progress(self, pid: int, ts: float) -> list[tuple[str, bool]]:
        """Lo que va midiendo de una persona, para escribirlo sobre ella (ASCII: lo dibuja OpenCV). (texto, en rojo)."""
        out: list[tuple[str, bool]] = []
        on = set(self.cfg.enabled)
        for (a, b), c in self.contacts.items():
            if a != pid:
                continue
            if "agarre" in on and c.since is not None and ts - c.last <= GAP_S:
                dur = ts - c.since
                ag = sum(c.ag) / len(c.ag) if c.ag else 0.0
                over = dur >= self.cfg.grab_seconds and ag >= self.cfg.agitation
                out.append((f"AGARRA A #{b} {dur:.1f}/{self.cfg.grab_seconds:.1f}s brusco {ag:.1f}/"
                            f"{self.cfg.agitation:.1f}", over))
            if "golpe" in on:
                recent = [t for t, held in c.strikes if ts - t <= STRIKE_WINDOW_S and not held]
                if recent:
                    out.append((f"GOLPES A #{b} {len(recent)}/{self.cfg.strikes:.0f}",
                                len(recent) >= self.cfg.strikes))
        if "intimidacion" in on:
            for (a, b), st in self.stalks.items():
                if a != pid or not st.log or ts - st.log[-1][0] > GAP_S:
                    continue
                n = sum(1 for t in st.cycles if ts - t <= self.cfg.intim_window)
                if st.phase == "aparte":
                    out.append((f"#{b} SE APARTA", False))
                if n:
                    out.append((f"ENCIMA DE #{b} {n}/{self.cfg.intim_cycles:.0f}", n >= self.cfg.intim_cycles))
        f = self.falls.get(pid)
        if "caida" in on and f is not None and f.down_since is not None and ts - f.down_last <= GAP_S:
            dur = ts - f.down_since
            out.append((f"EN EL PISO {dur:.1f}/{self.cfg.fall_seconds:.1f}s", dur >= self.cfg.fall_seconds))
        return out
