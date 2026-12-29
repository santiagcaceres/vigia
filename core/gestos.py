"""Gestos de ocultamiento a partir de la postura de cada persona (core/pose.py): mano al bolsillo, mano dentro de la
ropa y mano en la bolsa (o cartera, mochila).

Cómo decide (por persona y por brazo, todo medido en «largos de torso» T = de la mitad de los hombros a la mitad de
las caderas, así no importa el tamaño de la persona en la imagen):

1. **Toma.** El brazo se estira lejos del cuerpo (codo casi recto, la muñeca a más de 0,8·T del hombro y fuera del
   torso) y después la mano vuelve al cuerpo. Es lo que más falsas alarmas saca: sin una toma en los 10 s anteriores,
   meter la mano en el bolsillo es normal (el celular, la billetera, el frío) y no se avisa.
2. **Ocultamiento.** Después de la toma, la muñeca entra a una región y se queda ahí un rato:
   - bolsillo: junto a la cadera del mismo lado (a menos de 0,35·T; sale a más de 0,5·T), con el codo doblado;
   - ropa: dentro del torso (de los hombros a las caderas) y además cruza el cuerpo, baja a la cintura en el centro o
     deja de verse con el codo a la vista;
   - bolsa: dentro de un bolso, cartera o mochila que el detector ve junto a la persona; o, sin bolso detectado, las
     manos bajas delante del cuerpo (de la cintura a la cadera) con el codo doblado, un rato más largo.
3. **Descartes.** Las dos manos a la vez al bolsillo o la ropa (acomodarse, manos en los bolsillos), la mano que ya
   estaba en el bolsillo antes de la toma o que se queda más de 15 s (postura), la caja (pagar), la zona de personal
   (empleados), personas chicas o sin hombros y caderas a la vista.

Es un indicio para que lo revise una persona, nunca una prueba. Los tiempos y distancias salen de la investigación
del 29 oct (Intel behavioral-analysis, Paza, PoseLift, sigmas de COCO) y se ajustan por cámara en «Configurar…»
con videos de esa cámara. Python puro: lo importa también el servidor (para validar la configuración).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

MANO_BOLSILLO = "mano_bolsillo"
MANO_ROPA = "mano_ropa"
MANO_BOLSA = "mano_bolsa"
GESTURE_TYPES = (MANO_BOLSILLO, MANO_ROPA, MANO_BOLSA)  # (todos los que hubo: así se leen las alertas viejas)
GESTURE_NAMES = {MANO_BOLSILLO: "Mano al bolsillo", MANO_ROPA: "Mano dentro de la ropa",
                 MANO_BOLSA: "Mano en la bolsa"}
# Gestos que ya no se miran (30 nov, el dueño: «sacá "mano en la bolsa", eliminalo de todo»: en las cajas de Mayorista
# daba decenas de falsas alarmas por hora, con un clip bajado del grabador cada una). Como el merodeo: no se mira en
# ninguna cámara ni se puede prender (`GestureConfig` lo saca de `enabled` venga de donde venga: lo guardado, una app
# vieja, el servidor); las alertas viejas quedan en la base pero no se listan ni cuentan (`core.rules.RETIRED_TYPES`).
RETIRED_GESTURES = (MANO_BOLSA,)
ACTIVE_GESTURES = tuple(g for g in GESTURE_TYPES if g not in RETIRED_GESTURES)
ACTIVE_GESTURE_NAMES = {g: GESTURE_NAMES[g] for g in ACTIVE_GESTURES}
REGION_OF = {MANO_BOLSILLO: "bolsillo", MANO_ROPA: "ropa", MANO_BOLSA: "bolsa"}
GESTURE_OF = {v: k for k, v in REGION_OF.items()}

GOOD = 0.5  # confianza para usar un punto en la geometría
SEEN = 0.3  # confianza para contarlo como «visto»
HIDDEN = 0.35  # por debajo, la muñeca «dejó de verse» (pista de oclusión, secundaria)
SIDES = {"izq": (5, 7, 9, 11), "der": (6, 8, 10, 12)}  # hombro, codo, muñeca, cadera de cada lado
SIDE_NAMES = {"izq": "izquierda", "der": "derecha"}
REF_HEIGHT = 360.0  # `min_person_px` está pensado para un cuadro de este alto
_NUM_KEYS = ("pocket_seconds", "clothes_seconds", "bag_seconds", "take_window", "cooldown_seconds",
             "min_person_px")


@dataclass
class GestureConfig:
    enabled: tuple[str, ...] = ()  # vacío = gestos apagados
    pocket_seconds: float = 0.6  # mano en el bolsillo al menos esto
    clothes_seconds: float = 0.8  # mano dentro de la ropa
    bag_seconds: float = 1.0  # mano en la bolsa (sin bolso detectado se pide el doble)
    take_window: float = 10.0  # el ocultamiento cuenta si hubo una toma hasta tantos segundos antes
    require_take: bool = True  # sin toma vista antes no se avisa
    cooldown_seconds: float = 30.0  # el mismo gesto de la misma persona, una vez cada tanto
    # personas más chicas no se miran: alto en píxeles **en un cuadro de 360 de alto** (el substream recomendado,
    # 640x360); en otro tamaño se escala (`min_height`), así lo probado con un video de 1080p rige igual en la máquina
    min_person_px: float = 90.0

    def __post_init__(self) -> None:
        # (los retirados no se miran nunca, aunque estén en lo guardado o los pida una app vieja)
        self.enabled = tuple(g for g in self.enabled if g not in RETIRED_GESTURES)

    @classmethod
    def from_dict(cls, d: dict | None, strict: bool = True) -> "GestureConfig":
        """`strict` (el servidor, al guardar): una clave o un gesto desconocidos son error. Los agentes leen con
        `strict=False`: lo que no conocen (de una versión más nueva del servidor) se ignora, así no dejan de
        analizar la cámara."""
        d = dict(d or {})
        cfg = cls()
        en = d.pop("enabled", None)
        if en is not None:
            bad = [g for g in en if g not in GESTURE_TYPES]
            if bad and strict:
                raise ValueError(f"gestures.enabled: gestos desconocidos {bad}")
            cfg.enabled = tuple(g for g in ACTIVE_GESTURES if g in en)  # (un retirado no es error: se saca)
        for k in _NUM_KEYS:
            if k in d:
                v = float(d.pop(k))
                if v < 0 or v > 600:
                    raise ValueError(f"gestures.{k} fuera de rango")
                setattr(cfg, k, v)
        if "require_take" in d:
            cfg.require_take = bool(d.pop("require_take"))
        if d and strict:
            raise ValueError(f"gestures: claves desconocidas {sorted(d)}")
        return cfg

    def to_dict(self, compact: bool = False) -> dict:
        """`compact` (lo que va a los agentes): solo los gestos y lo que difiere de los valores por defecto, así una
        clave nueva viaja solo a las cámaras que la cambiaron."""
        full = {"enabled": list(self.enabled), **{k: getattr(self, k) for k in _NUM_KEYS},
                "require_take": self.require_take}
        if not compact:
            return full
        base = GestureConfig().to_dict()
        return {k: v for k, v in full.items() if k == "enabled" or v != base[k]}

    def min_height(self, frame_h: float | None) -> float:
        """Alto mínimo de una persona, en píxeles de un cuadro de `frame_h` de alto."""
        return self.min_person_px * (frame_h / REF_HEIGHT if frame_h else 1.0)




@dataclass
class GestureHit:
    type: str
    side: str
    dwell: float
    since_take: float | None
    description: str
    features: dict[str, float]


@dataclass
class _Hand:
    region: str | None = None  # bolsillo | ropa | bolsa | None
    since: float = 0.0
    last_in: float = -1e9  # última vez que se la vio en la región
    frames: int = 0
    reach_since: float | None = None
    reach_frames: int = 0
    reached_ts: float | None = None  # último alcance confirmado (brazo estirado 2 cuadros o más)
    free_ts: float = -1e9  # última vez que se la vio fuera de toda región (libre)
    need: float = 0.0  # lo que pide la región en la que está (la bolsa sin bolso a la vista, el doble)
    why: str | None = None  # por qué se descarta ahora (o None): para mostrarlo, no se avisa en rojo lo descartado
    stays: deque = field(default_factory=lambda: deque(maxlen=24))  # (región, desde, hasta) de los ratos anteriores
    back: float = 0.0  # al entrar: segundos que ya había estado en esa misma región en los últimos BACK_WINDOW

    def leave(self) -> None:
        """La mano salió de la región (o se dejó de ver): se anota el rato que estuvo y queda libre."""
        if self.region is not None:
            self.stays.append((self.region, self.since, self.last_in))
        self.region, self.frames = None, 0


@dataclass
class _Person:
    torso: deque = field(default_factory=lambda: deque(maxlen=12))  # largos de torso de los últimos cuadros
    hands: dict = field(default_factory=lambda: {"izq": _Hand(), "der": _Hand()})
    take_ts: float | None = None
    take_side: str | None = None
    take_hist: deque = field(default_factory=lambda: deque(maxlen=8))  # cuándo fueron las últimas tomas
    takes: int = 0
    reaches: int = 0
    fired: dict = field(default_factory=dict)  # gesto → ts del último aviso
    last_fire: float = -1e9
    bad_frames: int = 0
    # lo que se mide para explicar por qué dio o no («Configurar…») y para el modelo
    max_dwell: dict = field(default_factory=lambda: {"bolsillo": 0.0, "ropa": 0.0, "bolsa": 0.0})
    suppressed: dict = field(default_factory=dict)
    conf_drop: float = 0.0
    frames_ok: int = 0
    frames_seen: int = 0
    first_ts: float = 0.0
    last_ok: float = -1e9  # último cuadro en que se le vio bien la postura
    feet: deque = field(default_factory=lambda: deque(maxlen=40))  # (ts, x, y, alto) de las caderas, en píxeles
    # (ts, movimiento en la imagen, puntaje de persona de la postura) de los últimos cuadros: ¿es una persona de verdad?
    looks: deque = field(default_factory=lambda: deque(maxlen=90))

    def speed(self, ts: float, window: float = 1.0) -> float:
        """Cuánto se movió en el último segundo, en altos de su cuerpo por segundo (0,2 = casi quieta). Se divide
        la distancia en píxeles por el alto de la persona (no las coordenadas: si no, dependería de dónde está en
        la imagen)."""
        pts = [f for f in self.feet if ts - f[0] <= window]
        if len(pts) < 2 or pts[-1][0] - pts[0][0] < 0.3:
            return 0.0
        heights = sorted(f[3] for f in pts)
        bh = max(1.0, heights[len(heights) // 2])
        return math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2]) / bh / (pts[-1][0] - pts[0][0])


def _inside_any(p, boxes, grow: float = 0.1) -> bool:
    """El punto cae dentro de alguno de los recuadros (agrandados un poco: la mano que se le acerca a otra persona
    queda en el borde de su recuadro)."""
    for b in boxes or ():
        mx, my = grow * (b[2] - b[0]), grow * (b[3] - b[1])
        if b[0] - mx <= p[0] <= b[2] + mx and b[1] - my <= p[1] <= b[3] + my:
            return True
    return False


def _pt(kp, i) -> tuple[float, float, float]:
    x, y, c = kp[i][0], kp[i][1], kp[i][2]
    return float(x), float(y), float(c)


def _mid(kp, a: int, b: int) -> tuple[float, float] | None:
    """Punto medio de dos puntos (o el que se vea bien, si el otro no)."""
    pa, pb = _pt(kp, a), _pt(kp, b)
    if pa[2] >= GOOD and pb[2] >= GOOD:
        return (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
    if max(pa[2], pb[2]) >= GOOD:
        p = pa if pa[2] >= pb[2] else pb
        return p[0], p[1]
    return None


def _angle(a, b, c) -> float:
    """Ángulo en b (grados) entre a-b-c."""
    v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos))


@dataclass
class Body:
    """El cuerpo de una persona en un cuadro, en coordenadas del torso: `along` 0 en los hombros y 1 en las
    caderas; `across` la distancia al eje del cuerpo; las dos en largos de torso."""
    S: tuple[float, float]
    H: tuple[float, float]
    T: float
    u: tuple[float, float]
    v: tuple[float, float]
    half_width: float  # medio ancho del torso (en T)
    profile: bool  # de perfil (hombros casi superpuestos)
    facing_away: bool  # de espaldas (no se ve la cara)

    def local(self, p) -> tuple[float, float]:
        dx, dy = p[0] - self.S[0], p[1] - self.S[1]
        return (dx * self.u[0] + dy * self.u[1]) / self.T, (dx * self.v[0] + dy * self.v[1]) / self.T

    def dist(self, p, q) -> float:
        return math.hypot(p[0] - q[0], p[1] - q[1]) / self.T


def body_of(kp, bbox, torso_hint: float | None = None) -> Body | None:
    """Ejes del cuerpo, o None si no se ven bien los hombros y las caderas."""
    S, H = _mid(kp, 5, 6), _mid(kp, 11, 12)
    if S is None or H is None:
        return None
    T = math.hypot(H[0] - S[0], H[1] - S[1])
    bh = bbox[3] - bbox[1]
    if T < 0.12 * bh or T > 0.6 * bh:  # torso imposible (puntos mal puestos o persona agachada del todo)
        return None
    if torso_hint:
        T = torso_hint
    u = ((H[0] - S[0]) / max(1e-6, math.hypot(H[0] - S[0], H[1] - S[1])),
         (H[1] - S[1]) / max(1e-6, math.hypot(H[0] - S[0], H[1] - S[1])))
    v = (-u[1], u[0])
    b = Body(S, H, T, u, v, 0.0, False, False)
    acr = [abs(b.local(_pt(kp, i))[1]) for i in (5, 6, 11, 12) if _pt(kp, i)[2] >= GOOD]
    b.half_width = max(acr) if acr else 0.2
    ls, rs = _pt(kp, 5), _pt(kp, 6)
    b.profile = (ls[2] < GOOD or rs[2] < GOOD) or math.hypot(ls[0] - rs[0], ls[1] - rs[1]) < 0.4 * T
    b.facing_away = max(_pt(kp, i)[2] for i in (0, 1, 2)) < SEEN
    return b


OUTSIDE_WHY = "fuera de las góndolas marcadas"  # (lo usa la app para explicar por qué no avisó)
BACK_WHY = "la mano volvió a donde ya la tenía"  # (el celular en la mano, la mano apoyada)


class GestureEngine:
    """Lleva el estado de los gestos de cada persona. Lo llama el RuleEngine en cada cuadro (core/rules.py)."""

    POSTURE_SECONDS = 15.0  # una mano que se queda tanto en la región es postura (manos en los bolsillos)
    BILATERAL_SECONDS = 0.5  # las dos manos entran a la vez: acomodarse la ropa
    RETRACT_SECONDS = 3.0  # la mano vuelve al cuerpo hasta tanto después del alcance
    GRACE_SECONDS = 0.35  # un cuadro perdido no corta la permanencia
    OCCLUSION_SECONDS = 1.5  # muñeca tapada que sigue contando como «adentro»
    GAP_SECONDS = 1.0  # sin verla (tapada, fuera de cuadro) más que esto, las permanencias arrancan de nuevo
    # (29 dic, Cristino: el cajero con el celular en la mano daba una alerta cada 30 s) si la mano ya había estado en esa
    # misma región BACK_SECONDS o más en los BACK_WINDOW segundos antes de entrar, no guardó nada: volvió a donde la
    # tenía (el celular a la cintura, la mano apoyada) después de cobrar o de estirarla
    BACK_WINDOW = 10.0
    BACK_SECONDS = 2.0
    STILL_SPEED = 0.35  # «parada»: las caderas se mueven menos de tanto (altos de su cuerpo por segundo)
    SETTLE_SECONDS = 1.5  # recién aparecida, una persona no «toma» nada todavía
    # ¿es una persona? (8 dic, Farmacia Pitagoras: alertas sobre una silla vacía y un exhibidor de cartón que el
    # detector confundió con personas). Un gesto mueve la mano: si en los últimos MOTION_WINDOW segundos no cambió casi
    # nada de la imagen dentro del recuadro, no hubo gesto. Y el modelo de postura, que mira el recorte de cerca, tiene
    # que ver ahí a una persona (una clara da 0,8-0,95)
    MOTION_WINDOW = 4.0
    # parte del recuadro que cambió: medido con las fotos de la farmacia, una cosa quieta da 0 aun con ruido fuerte de
    # cámara y compresión; un antebrazo que baja al bolsillo, entre 1 y 3 % de una persona grande
    MOTION_MIN = 0.006
    MOTION_SAMPLES = 3  # con menos medidas no se decide nada (no se descarta)
    PERSON_WINDOW = 2.0
    PERSON_MIN = 0.45

    def __init__(self, cfg: GestureConfig):
        self.cfg = cfg
        self.people: dict[int, _Person] = {}

    def forget(self, live: set[int]) -> None:
        for tid in [k for k in self.people if k not in live]:
            del self.people[tid]

    def step(self, tid: int, kp, bbox, ts: float, *, near_shelf: bool, at_checkout: bool, staff: bool,
             bags: list | None = None, others: list | None = None, frame_h: float | None = None,
             motion: float | None = None, person: float | None = None, outside: bool = False) -> list[GestureHit]:
        """Un cuadro de la persona `tid` (con `kp=None` si no se la vio o no se le miró la postura). `near_shelf`:
        está (o estuvo hace poco) en una góndola: ahí una toma cuenta. `outside`: en este cuadro no pisa ninguna
        góndola marcada (o la cámara no tiene): el gesto no avisa. `at_checkout`: está en la
        caja (o junto a ella, o salió hace un momento: core/rules.RuleEngine): ahí no avisa. `bags`: recuadros de bolsos,
        carteras o mochilas que ve el detector. `others`: recuadros de las otras personas (estirar el brazo hacia
        otra persona, pasarle algo, no es tomar). `frame_h`: alto del cuadro (el tamaño mínimo es relativo).
        `motion`: qué parte del recuadro cambió en la imagen contra ~1 s antes (core/tracker); `person`: el puntaje con
        que el modelo de postura ve ahí a una persona (core/pose). Sin ellos no se descarta nada por eso."""
        cfg = self.cfg
        if tid not in self.people:
            self.people[tid] = _Person(first_ts=ts)
        p = self.people[tid]
        if motion is not None or person is not None:
            p.looks.append((ts, motion, person))
        if kp is None or not cfg.enabled or bbox[3] - bbox[1] < cfg.min_height(frame_h):
            self._lost(p, ts)
            return []
        p.frames_seen += 1
        hint = sorted(p.torso)[len(p.torso) // 2] if len(p.torso) >= 3 else None
        body = body_of(kp, bbox, hint)
        if body is None:
            self._lost(p, ts)
            return []
        raw = math.hypot(body.H[0] - body.S[0], body.H[1] - body.S[1])
        p.torso.append(raw)
        # ¿parada? por la mitad de las caderas (el recuadro se agranda al estirar un brazo; las caderas no)
        p.feet.append((ts, body.H[0], body.H[1], max(1.0, bbox[3] - bbox[1])))
        still = p.speed(ts) <= self.STILL_SPEED
        if ts - p.last_ok > self.GAP_SECONDS:  # se la dejó de ver un rato: las permanencias arrancan de nuevo
            for hh in p.hands.values():
                hh.leave()
        p.frames_ok += 1
        p.bad_frames = 0
        p.last_ok = ts
        center = ((body.S[0] + body.H[0]) / 2, (body.S[1] + body.H[1]) / 2)
        hits: list[GestureHit] = []
        entered: dict[str, float] = {}
        for side, (si, ei, wi, hi) in SIDES.items():
            h = p.hands[side]
            sh, el, wr, hip = _pt(kp, si), _pt(kp, ei), _pt(kp, wi), _pt(kp, hi)
            # la mano junto a otra persona (le pasa algo, la toma de la mano, un chico): no es bolsillo ni bolsa
            with_other = wr[2] >= SEEN and _inside_any(wr, others)
            region = None if with_other else self._region(body, sh, el, wr, hip, h, ts, bbox, bags)
            # alcance → toma
            # tomar del estante se hace parado, y no apenas aparece (entrando por el borde el cuerpo se ve cortado)
            settled = ts - p.first_ts >= self.SETTLE_SECONDS
            if still and settled and self._reaching(body, sh, el, wr) and not with_other:
                if h.reach_since is None:
                    h.reach_since, h.reach_frames = ts, 0
                h.reach_frames += 1
                if h.reach_frames >= 2 and (h.reached_ts is None or ts - h.reached_ts > 0.5):
                    if h.reached_ts is None or ts - h.reached_ts > self.RETRACT_SECONDS:
                        p.reaches += 1
                    h.reached_ts = ts
            else:
                h.reach_since, h.reach_frames = None, 0
                if (h.reached_ts is not None and ts - h.reached_ts <= self.RETRACT_SECONDS and wr[2] >= SEEN
                        and body.dist(wr, center) <= 0.8 and near_shelf):
                    p.take_ts, p.take_side = ts, side
                    p.take_hist.append(ts)
                    p.takes += 1
                    h.reached_ts = None
            # permanencia en la región (con un respiro de un cuadro)
            if region is not None and region == h.region:
                h.last_in = ts
                h.frames += 1
            elif region is not None:
                h.leave()
                h.region, h.since, h.last_in, h.frames = region, ts, ts, 1
                h.need, h.why = 0.0, None
                since = ts - self.BACK_WINDOW
                h.back = sum(max(0.0, end - max(start, since)) for r, start, end in h.stays if r == region)
                entered[side] = ts
            elif h.region is not None and ts - h.last_in > self.GRACE_SECONDS:
                h.leave()
                h.need, h.why = 0.0, None
            if region is None and wr[2] >= SEEN:
                h.free_ts = ts
            if h.region is not None:
                dwell = h.last_in - h.since
                p.max_dwell[h.region] = max(p.max_dwell[h.region], dwell)
                if wr[2] < HIDDEN and el[2] >= GOOD:
                    p.conf_drop = max(p.conf_drop, 1.0 - wr[2])
        # ¿alguno ya cumple?
        for side, h in p.hands.items():
            if h.region is None:
                continue
            gesture = GESTURE_OF[h.region]
            if gesture not in cfg.enabled:
                continue
            dwell = h.last_in - h.since
            need = {"bolsillo": cfg.pocket_seconds, "ropa": cfg.clothes_seconds, "bolsa": cfg.bag_seconds}[h.region]
            weak_bag = h.region == "bolsa" and not self._near_bag(kp, side, body, bags)
            if weak_bag:
                need *= 2
            h.need, h.why = need, None
            if weak_bag and not still:  # sin bolso a la vista, «guardar» es parada: caminando con algo en brazos es normal
                h.since, h.frames = ts, 1
                continue
            if dwell + 1e-6 < need or h.frames < 3:
                continue
            since_take = self._since_take(p, h.since)
            why = self._suppress(p, h, side, gesture, dwell, since_take, at_checkout, staff, near_shelf, ts,
                                 outside=outside)
            h.why = why
            if why:
                p.suppressed[why] = p.suppressed.get(why, 0) + 1
                continue
            last = p.fired.get(gesture)
            # (17 dic) una alerta de gesto por persona cada `cooldown_seconds` (30 s), sea el mismo gesto u otro: antes
            # entre gestos distintos eran 10 s y la misma persona daba «ropa» y enseguida «bolsillo» (Ancap, caja 2:
            # 273 alertas en 7 días a menos de 30 s de otra de la misma persona; una sola marcada «dudosa»)
            if (last is not None and ts - last < cfg.cooldown_seconds) or ts - p.last_fire < cfg.cooldown_seconds:
                continue
            p.fired[gesture], p.last_fire = ts, ts
            hits.append(self._hit(tid, p, h, side, gesture, dwell, since_take, weak_bag, body, kp, ts))
        return hits

    # ------------------------------------------------------------------ geometría
    def _reaching(self, body: Body, sh, el, wr) -> bool:
        """La mano lejos del cuerpo, a la altura del pecho para arriba (hacia el estante): no colgando ni sosteniendo
        algo delante. Pegado a la góndola el brazo no se estira del todo (Minas, Pasillo bebidas: codo a 85-115°), así
        que se mira dónde está la muñeca y no solo el codo."""
        if wr[2] < GOOD or sh[2] < GOOD:
            return False
        if el[2] >= SEEN:
            arm = math.hypot(sh[0] - el[0], sh[1] - el[1]) + math.hypot(el[0] - wr[0], el[1] - wr[1])
            if arm <= 1e-6 or math.hypot(wr[0] - sh[0], wr[1] - sh[1]) / arm < 0.6:  # brazo plegado: no
                return False
        if body.dist(wr, sh) < 0.75:
            return False
        along, across = body.local(wr)
        out_front = abs(across) >= body.half_width + 0.6 and along <= 0.65
        up = along < -0.15  # por encima de los hombros (estante alto)
        low_far = along > 0.65 and abs(across) >= body.half_width + 1.0  # estante bajo, agachado hacia el costado
        return out_front or up or low_far

    def _region(self, body: Body, sh, el, wr, hip, h: _Hand, ts: float, bbox, bags) -> str | None:
        """En qué región está la muñeca de este lado (o None)."""
        elbow = _angle(sh, el, wr) if (el[2] >= SEEN and wr[2] >= SEEN and sh[2] >= SEEN) else None
        if wr[2] < HIDDEN:
            # pista de oclusión: la muñeca dejó de verse con el codo a la vista, justo después de estar en la región
            if (h.region in ("bolsillo", "ropa") and el[2] >= GOOD and not body.facing_away
                    and ts - h.last_in <= self.OCCLUSION_SECONDS):
                return h.region
            return None
        along, across = body.local(wr)
        # bolsillo: junto a la cadera del mismo lado, con histéresis
        if hip[2] >= GOOD:
            d_hip = body.dist(wr, hip)
            limit = 0.5 if h.region == "bolsillo" else 0.35
            _, hip_across = body.local(hip)
            outside = abs(across) - abs(hip_across)
            if (d_hip <= limit and 0.9 <= along <= 1.5 and outside <= 0.15
                    and (elbow is None or elbow <= 160)):
                return "bolsillo"
        # bolsa: un bolso detectado y la mano metida en él (codo doblado, en su parte de arriba): la mano que cuelga
        # junto a la cartera, con el brazo estirado, está apoyada y no guardando
        if bags and (elbow is None or elbow <= 150) and self._in_bag(wr, body, bags):
            return "bolsa"
        # ropa: dentro del torso, más una señal de que no es «sostener el producto delante»
        band = 0.35 if body.profile else 0.9 * body.half_width
        if 0.05 <= along <= 0.95 and abs(across) <= band and (elbow is None or elbow <= 120):
            _, sh_across = body.local(sh)
            crosses = sh_across * across < 0 and abs(across) > 0.1  # pasó al otro lado del cuerpo
            waist = along >= 0.75 and abs(across) <= max(0.12, 0.35 * body.half_width)
            if crosses or waist:
                return "ropa"
        # bolsa sin bolso detectado: manos bajas delante del cuerpo, codo doblado
        if 0.55 <= along <= 1.35 and 0.3 <= abs(across) <= 1.0 and elbow is not None and elbow <= 150:
            return "bolsa"
        return None

    @staticmethod
    def _since_take(p: _Person, entered: float) -> float | None:
        """Segundos entre la última toma antes de que la mano entrara a la región y la entrada (una toma justo
        después de entrar también vale: 0)."""
        before = [x for x in p.take_hist if x <= entered + 0.5]
        if before:
            return max(0.0, entered - max(before))
        return 0.0 if p.take_hist else None

    @staticmethod
    def _in_bag(wr, body: Body, bags) -> bool:
        """La muñeca dentro de un bolso (con un margen chico), en sus dos tercios de arriba (la boca del bolso)."""
        m = 0.05 * body.T
        for b in bags or ():
            top = b[1] - m
            bottom = b[1] + (b[3] - b[1]) * 0.67
            if b[0] - m <= wr[0] <= b[2] + m and top <= wr[1] <= bottom:
                return True
        return False

    def _near_bag(self, kp, side: str, body: Body, bags) -> bool:
        return bool(bags) and self._in_bag(_pt(kp, SIDES[side][2]), body, bags)

    # ------------------------------------------------------------------ descartes y aviso
    def looks(self, p: _Person, ts: float) -> tuple[float | None, float | None]:
        """Lo más que cambió la imagen dentro de la persona en los últimos MOTION_WINDOW segundos (None con menos de
        MOTION_SAMPLES medidas) y la mediana del puntaje de persona de la postura en los últimos PERSON_WINDOW (None con
        menos de 3)."""
        mot = [m for t0, m, _s in p.looks if m is not None and ts - t0 <= self.MOTION_WINDOW]
        sco = sorted(s for t0, _m, s in p.looks if s is not None and ts - t0 <= self.PERSON_WINDOW)
        return (max(mot) if len(mot) >= self.MOTION_SAMPLES else None,
                sco[len(sco) // 2] if len(sco) >= 3 else None)

    def not_a_person(self, p: _Person, ts: float) -> str | None:
        """Por qué lo que se sigue no parece una persona (o None)."""
        moved, person = self.looks(p, ts)
        if moved is not None and moved < self.MOTION_MIN:
            return "no se movió nada en la imagen (¿una cosa y no una persona?)"
        if person is not None and person < self.PERSON_MIN:
            return "la postura no ve una persona ahí (¿una cosa?)"
        return None

    def _suppress(self, p: _Person, h: _Hand, side: str, gesture: str, dwell: float, since_take: float | None,
                  at_checkout: bool, staff: bool, near_shelf: bool, ts: float | None = None,
                  outside: bool = False) -> str | None:
        cfg = self.cfg
        if staff:
            return "zona de personal"
        if outside:
            # (21 dic, el dueño: «que solo avisen si está dentro de la zona») el gesto avisa con la persona parada
            # dentro de una góndola marcada; antes, hasta 10 s después de la toma, estuviera donde estuviera
            return OUTSIDE_WHY
        thing = self.not_a_person(p, ts) if ts is not None else None
        if thing:
            return thing
        if at_checkout:
            # en la caja se saca y se guarda la billetera, la tarjeta, el celular y el vuelto: en el bolsillo y también
            # dentro de la campera o la camisa (17 dic, Ancap San Luis: 3140 alertas en 7 días de las dos cajas,
            # ninguna hurto; antes solo se descartaba el bolsillo)
            return "en la caja (pagar)"
        if dwell >= self.POSTURE_SECONDS:
            return "postura (mano quieta mucho rato)"
        if p.take_hist:
            took = [x for x in p.take_hist if x <= h.since + 0.5]
            if not took or h.free_ts < max(took) - 0.5:
                # la mano ya estaba en el bolsillo o la cintura (apoyada) cuando tomó, o no estuvo libre desde la toma:
                # no la llevó ahí después de tomar
                return "la mano ya estaba ahí antes de tomar"
        if h.back >= self.BACK_SECONDS and (gesture == MANO_ROPA or (gesture == MANO_BOLSILLO and p.takes >= 2)):
            # (en el bolsillo, recién desde la segunda toma: quien entra con la mano en el bolsillo, la saca, agarra algo
            # y la vuelve a meter puede estar guardándolo)
            return BACK_WHY
        other = p.hands["der" if side == "izq" else "izq"]
        if (gesture != MANO_BOLSA and other.region == h.region
                and abs(other.since - h.since) <= self.BILATERAL_SECONDS):
            return "las dos manos a la vez (acomodarse)"
        if cfg.require_take:
            if since_take is None:
                return "sin toma vista antes"
            if since_take < -0.5 or since_take > cfg.take_window:
                return "la toma fue hace mucho"
        return None

    def _hit(self, tid, p: _Person, h: _Hand, side, gesture, dwell, since_take, weak_bag, body, kp,
             ts: float | None = None) -> GestureHit:
        mano = "mano " + SIDE_NAMES[side]
        what = {MANO_BOLSILLO: f"{mano} al bolsillo", MANO_ROPA: f"{mano} dentro de la ropa",
                MANO_BOLSA: f"{mano} en la bolsa" + ("" if not weak_bag else " o a la cintura")}[gesture]
        after = (" (no se vio que tomara algo)" if since_take is None else
                 ", enseguida después de tomar algo" if since_take < 1.5 else
                 f", {since_take:.0f} s después de tomar algo")
        desc = f"Persona #{tid}: posible ocultamiento, {what} {dwell:.1f} s{after}"
        feats = {"gesture_dwell_s": dwell, "since_take_s": -1.0 if since_take is None else max(0.0, since_take),
                 "takes": float(p.takes), "reaches": float(p.reaches), "wrist_conf_drop": p.conf_drop,
                 "torso_px": body.T, "bag_seen": 0.0 if weak_bag or gesture != MANO_BOLSA else 1.0,
                 "pose_ok_ratio": p.frames_ok / max(1, p.frames_seen)}
        moved, person = self.looks(p, ts) if ts is not None else (None, None)
        if moved is not None:  # (para medir después si separa: no las usa el filtro todavía)
            feats["img_motion"] = moved
        if person is not None:
            feats["pose_person"] = person
        return GestureHit(gesture, side, dwell, since_take, desc, {k: round(float(v), 4) for k, v in feats.items()})

    def _lost(self, p: _Person, ts: float) -> None:
        p.bad_frames += 1
        if ts - p.last_ok > self.GAP_SECONDS:  # un rato sin ver bien a la persona: las permanencias se cortan
            for h in p.hands.values():
                h.leave()
                h.reach_since, h.reach_frames = None, 0

    # ------------------------------------------------------------------ para mostrar
    def progress(self, tid: int, ts: float) -> dict | None:
        """Estado del gesto de una persona: qué mano está en qué región y hace cuánto (y lo que pide), y si tomó algo
        hace poco. Lo dibuja «Configurar…»."""
        p = self.people.get(tid)
        if p is None:
            return None
        cfg = self.cfg
        base = {"bolsillo": cfg.pocket_seconds, "ropa": cfg.clothes_seconds, "bolsa": cfg.bag_seconds}
        # lo que pide de verdad (la bolsa sin bolso a la vista, el doble), como lo decidió el motor en este cuadro
        hands = {s: (h.region, h.last_in - h.since, h.need or base[h.region]) for s, h in p.hands.items() if h.region}
        blocked = {s: h.why for s, h in p.hands.items() if h.region and h.why}
        reaching = [s for s, h in p.hands.items() if h.reach_frames >= 2]
        took = None if p.take_ts is None or ts - p.take_ts > cfg.take_window else ts - p.take_ts
        return {"hands": hands, "reaching": reaching, "took_ago": took, "blocked": blocked,
                "fired": [g for g, when in p.fired.items() if ts - when <= 5.0]}

    def summary(self, tid: int) -> dict | None:
        """Lo medido de una persona (para explicar por qué dio o no alerta)."""
        p = self.people.get(tid)
        if p is None:
            return None
        return {"takes": p.takes, "reaches": p.reaches, "max_dwell": dict(p.max_dwell),
                "suppressed": dict(p.suppressed), "pose_ok_ratio": p.frames_ok / max(1, p.frames_seen),
                "frames": p.frames_seen}
