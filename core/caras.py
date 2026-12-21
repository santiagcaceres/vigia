"""Identidad reservada: tapar las caras de las personas en el video (12 dic, pedido del dueño: «un apartado "filtro de
cara": que nos llegue el video y censurar las caras de las personas, como borroso… en vivo, en otra sección, que se
llamará Identidad reservada, en tiempo real al video que nos llega por RTSP»).

No hay un detector de caras aparte: se usan los dos modelos que ya tiene el sistema. El de personas (YOLO) dice dónde
hay alguien y el de postura (YOLO-pose, sobre el recorte de cada persona) dónde tiene la nariz, los ojos, las orejas y
los hombros. Con eso se arma el recuadro de la cabeza:

- con la cara a la vista (dos puntos o más de nariz, ojos y orejas, o uno con los hombros): centrado en ellos y del
  tamaño que dan los hombros, las orejas o los ojos;
- de espaldas (sin puntos de la cara pero con los hombros): arriba de los hombros;
- sin postura (persona chica, tapada, o la postura no la ve): la parte de arriba de su recuadro.

Se tapa siempre de más antes que de menos: el borroso es irreversible (se achica la cara a unos pocos píxeles y se
desenfoca: no queda información para «desenborronar») y una cara que el detector deja de ver un momento (un cuadro en
que no la vio) se sigue tapando `KEEP_S`, en el último lugar donde estaba y un poco más grande.

Límite honesto: una persona que el detector de personas no ve (muy chica, casi toda tapada, a contraluz) queda con la
cara a la vista. Es un filtro para mostrar video sin exponer a la gente, no una garantía.

**En las máquinas (21 dic, plan «Prevenir acoso»: «irá siempre con filtro»).** Las cámaras de ese plan llevan
`analysis["privacy"]`: el análisis (core/analyzer.Analyzer) tapa las caras de cada cuadro apenas lo analizó y de ahí
en más usa solo la copia tapada: la foto y el clip de la alerta, la imagen de la cámara y el vivo. El cuadro sin tapar
no se guarda ni sale de la máquina. `people_of` junta a quién tapar (todo lo que dio el detector, también lo que el
seguimiento todavía no confirmó, con la postura de quien la tenga) y `hide_all` deja toda la imagen irreconocible si
el filtro fallara (nunca sale un cuadro sin pasar por acá).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

FACE_CONF = 0.3  # confianza mínima de un punto de la postura para usarlo
KEEP_S = 1.0  # una cara que se dejó de ver se sigue tapando este rato
GROW = 0.6  # …y su recuadro crece hasta un 60 % en ese rato (la persona se pudo mover)
MATCH_IOU = 0.3  # una persona de ahora es la misma de antes si sus recuadros se pisan así
MIN_SIDE = 10  # ningún recuadro de cabeza más chico que esto (píxeles)
PIXELS = 6  # la cara se achica a unos 6 píxeles de lado antes de desenfocarla

# para tapar se acepta a una «persona» con menos confianza que para analizarla (sensibilidad 8 = 0,23, como la
# pestaña «Identidad reservada»): mejor tapar de más
BLUR_CONF = 0.23
MACHINE_KEEP_S = 2.0  # en las máquinas (5 cuadros por segundo): una cara que se dejó de ver se sigue tapando 2 s
SAME_BOX = 0.9  # un recuadro del detector es el de una persona seguida si se pisan así

NOSE, EYES, EARS, SHOULDERS = 0, (1, 2), (3, 4), (5, 6)

Box = tuple[float, float, float, float]


def _pt(kp, i: int) -> tuple[float, float] | None:
    if kp is None or len(kp) <= i or not (kp[i][2] >= FACE_CONF):
        return None
    x, y = float(kp[i][0]), float(kp[i][1])
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def head_box(kp, bbox: Box) -> tuple[Box, str]:
    """El recuadro de la cabeza (x1, y1, x2, y2, sin recortar a la imagen) y de dónde salió: «cara», «espalda» o
    «recuadro». `kp`: los 17 puntos de la postura (x, y, confianza) o None."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    face = [p for p in (_pt(kp, i) for i in (NOSE, *EYES, *EARS)) if p is not None]
    sh = [p for p in (_pt(kp, i) for i in SHOULDERS) if p is not None]
    ears = [p for p in (_pt(kp, i) for i in EARS) if p is not None]
    eyes = [p for p in (_pt(kp, i) for i in EYES) if p is not None]
    sizes = []
    if len(sh) == 2:
        sizes.append(0.8 * _dist(*sh))  # la cabeza mide algo más de la mitad del ancho de hombros: se tapa de más
    if len(ears) == 2:
        sizes.append(1.6 * _dist(*ears))
    if len(eyes) == 2:
        sizes.append(3.2 * _dist(*eyes))
    if face and (len(face) >= 2 or sh):
        cx = sum(p[0] for p in face) / len(face)
        cy = sum(p[1] for p in face) / len(face)
        size = max(sizes) if sizes else 0.3 * min(bw, bh * 0.6)
        size = max(size, 0.12 * bh if bh > 1.6 * bw else 0.18 * bh, MIN_SIDE)
        return (cx - 0.65 * size, cy - 0.8 * size, cx + 0.65 * size, cy + 0.7 * size), "cara"
    if len(sh) == 2:  # de espaldas (o la cara no se ve): la cabeza va arriba de los hombros
        sw = _dist(*sh)
        mx, my = (sh[0][0] + sh[1][0]) / 2, (sh[0][1] + sh[1][1]) / 2
        size = max(0.9 * sw, MIN_SIDE)
        return (mx - 0.65 * size, my - 1.25 * size, mx + 0.65 * size, my + 0.15 * size), "espalda"
    # sin postura: la parte de arriba del recuadro (parada, la cabeza es ~1/7 del alto; sentada o de medio cuerpo, más)
    hh = 0.22 * bh if bh > 1.6 * bw else 0.38 * bh
    w = min(bw, max(0.6 * bw, 1.4 * hh))
    cx = (x1 + x2) / 2
    return (cx - w / 2, y1 - 0.04 * bh, cx + w / 2, y1 + hh), "recuadro"


def _clip(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    w, h = size
    x1, y1 = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
    x2, y2 = min(w, math.ceil(box[2])), min(h, math.ceil(box[3]))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def _grow(box: Box, k: float) -> Box:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) * k / 2, (box[3] - box[1]) * k / 2
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def _iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def blur(frame: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Tapa ese recuadro de `frame` (en el lugar): lo achica a unos pocos píxeles, lo agranda de nuevo y lo desenfoca.
    No queda información de la cara para recuperarla."""
    x1, y1, x2, y2 = box
    roi = frame[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    k = max(w, h) / PIXELS
    small = cv2.resize(roi, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    ks = max(3, (max(w, h) // 4) | 1)
    roi[:] = cv2.GaussianBlur(big, (ks, ks), 0)


class FaceFilter:
    """Tapa las caras de un video cuadro a cuadro. `apply` recibe las personas de ESTE cuadro (recuadro y postura) y
    devuelve una copia con las caras tapadas; recuerda las de los cuadros anteriores `keep_s` segundos para que una
    cara no aparezca en el cuadro en que el detector no vio a esa persona."""

    def __init__(self, keep_s: float = KEEP_S):
        self.keep_s = keep_s
        self._mem: list[tuple[Box, Box, float]] = []  # (recuadro de la persona, cabeza, cuándo se la vio)
        self.last_how: list[str] = []  # de dónde salió cada cabeza del último cuadro (para las pruebas y el registro)

    def reset(self) -> None:
        self._mem = []

    def heads(self, people: list[tuple[Box, object]], ts: float) -> list[Box]:
        """Los recuadros de cabeza a tapar en este cuadro: las personas de ahora y las que se dejaron de ver hace poco."""
        now: list[tuple[Box, Box, float]] = []
        self.last_how = []
        for bbox, kp in people:
            box, how = head_box(kp, bbox)
            now.append((tuple(float(v) for v in bbox), box, ts))
            self.last_how.append(how)
        out = [b for _p, b, _t in now]
        kept = []
        for pb, hb, seen in self._mem:
            age = ts - seen
            if age < 0 or age > self.keep_s:  # (un reloj que vuelve atrás: video nuevo)
                continue
            if any(_iou(pb, p) >= MATCH_IOU for p, _b, _t in now):
                continue  # la persona sigue a la vista: su cabeza de ahora ya está
            out.append(_grow(hb, 1.0 + GROW * age / max(self.keep_s, 1e-6)))
            kept.append((pb, hb, seen))
        self._mem = now + kept
        return out

    def apply(self, frame: np.ndarray, people: list[tuple[Box, object]], ts: float) -> tuple[np.ndarray, int]:
        """Una copia de `frame` con las caras tapadas y cuántas se taparon."""
        out = frame.copy()
        return out, blur_boxes(out, self.heads(people, ts))


def blur_boxes(frame: np.ndarray, boxes: list[Box]) -> int:
    """Tapa esos recuadros de `frame` (en el lugar). Devuelve cuántos tapó (los que caen dentro de la imagen)."""
    size = (frame.shape[1], frame.shape[0])
    n = 0
    for box in boxes:
        c = _clip(box, size)
        if c is not None:
            blur(frame, c)
            n += 1
    return n


def find_people(frame: np.ndarray, detector, pose=None, group: int = 8) -> list[tuple[Box, object]]:
    """A quién taparle la cara en un cuadro suelto de un video ya grabado (el clip fluido de una cámara de identidad
    reservada): todas las personas que da el detector de la cámara con `BLUR_CONF` (o su confianza, si es menor) y la
    postura de cada una (de a `group`, las tandas que la placa tiene comprobadas). Sin postura (no hay, falló, o no
    la ve) queda None: se tapa la parte de arriba del recuadro. Si el detector falla, sale el error: ese cuadro no
    se puede dar por tapado."""
    conf = min(float(getattr(detector, "conf", 0.35)), BLUR_CONF)
    dets = detector.detect(frame, conf=conf) if getattr(detector, "tunable", False) else detector.detect(frame)
    boxes = [tuple(float(v) for v in d.bbox) for d in dets if getattr(d, "label", "persona") == "persona"]
    kps: list = [None] * len(boxes)
    if pose is not None:
        many = getattr(pose, "estimate_many", None)  # (un estimador de prueba puede tener solo `estimate`)
        for i in range(0, len(boxes), max(1, group)):
            part = boxes[i:i + group]
            try:
                kps[i:i + group] = list(many(frame, part)) if many is not None else [pose.estimate(frame, b)
                                                                                     for b in part]
            except Exception:  # noqa: BLE001, S110 - sin postura igual se tapa (la parte de arriba del recuadro)
                pass
    return list(zip(boxes, kps))


def two_sided(seen: list[tuple[float, list[tuple[Box, object]]]], keep_s: float = MACHINE_KEEP_S) -> list[list[Box]]:
    """Las cabezas a tapar en cada cuadro de un video ya grabado. `seen`: por cuadro, en orden, (cuándo, personas).
    Como en vivo: las de ese cuadro y las de quien se dejó de ver hace menos de `keep_s`. Y, como acá se conoce lo que
    sigue, también las de quien el detector va a ver recién dentro de `keep_s` (alguien que entra a la imagen y el
    detector tarda unos cuadros en verlo: en vivo esos cuadros quedaban con la cara a la vista)."""
    fwd = FaceFilter(keep_s)
    out = [fwd.heads(people, t) for t, people in seen]
    bwd = FaceFilter(keep_s)
    for k in range(len(seen) - 1, -1, -1):
        t, people = seen[k]
        out[k] = out[k] + bwd.heads(people, -t)[len(people):]  # (lo de este cuadro ya está: solo lo que viene)
    return out


def people_of(dets, tracks) -> list[tuple[Box, object]]:
    """A quién taparle la cara en un cuadro de una máquina: (recuadro, postura o None). Todas las personas que dio el
    detector en este cuadro (`dets`: también las que el seguimiento todavía no confirmó, y con menos confianza que
    para analizar) y las personas seguidas que se ven; la postura es la de la persona seguida, si se la miró."""
    out: list[tuple[Box, object]] = []
    for t in tracks or ():
        if getattr(t, "visible", True) and getattr(t, "label", "persona") == "persona" and t.bbox is not None:
            out.append((tuple(float(v) for v in t.bbox), getattr(t, "kpts", None)))
    known = [b for b, _kp in out]
    for d in dets or ():
        if getattr(d, "label", "persona") != "persona":
            continue
        box = tuple(float(v) for v in d.bbox)
        if not any(_iou(box, k) >= SAME_BOX for k in known):
            out.append((box, None))
    return out


def hide_all(frame: np.ndarray) -> np.ndarray:
    """Una copia de `frame` con TODA la imagen irreconocible (pixelada y desenfocada): lo que se usa si el filtro
    de caras falla en un cuadro, para que nunca salga una imagen sin tapar."""
    h, w = frame.shape[:2]
    k = max(w, h) / 24.0
    small = cv2.resize(frame, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), (31, 31), 0)


def censor_photo(frame: np.ndarray, detector, pose=None, far: bool = True) -> np.ndarray:
    """Una foto suelta (no un video) con las caras tapadas: la que saca la app de una cámara de identidad reservada
    para marcar zonas o dejarla como imagen de la cámara. Busca personas con `BLUR_CONF` (y, si el detector puede,
    también de lejos: es una sola foto, no importa que tarde), les mira la postura y tapa las cabezas. Si algo falla,
    devuelve toda la imagen irreconocible: nunca la foto sin tapar."""
    try:
        from .deteccion import DetectionConfig
        from .detectors import tuned

        det = tuned(detector, DetectionConfig(sensitivity=8, far=bool(far)))  # sensibilidad 8 = BLUR_CONF
        boxes = [d.bbox for d in det.detect(frame) if getattr(d, "label", "persona") == "persona"]
        kps: list = [None] * len(boxes)
        if pose is not None and boxes:
            try:
                kps = list(pose.estimate_many(frame, boxes))
            except Exception:  # noqa: BLE001 - sin postura igual se tapa (la parte de arriba del recuadro)
                kps = [None] * len(boxes)
        out, _n = FaceFilter().apply(frame, list(zip(boxes, kps)), 0.0)
        return out
    except Exception:  # noqa: BLE001
        return hide_all(frame)
