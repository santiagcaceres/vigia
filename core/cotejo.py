"""¿El clip que entregó el grabador muestra lo mismo que analizó la máquina?

14 dic (Farmacia Pitagoras, 7 cámaras del mismo grabador): el clip de la alerta bajado del grabador mostraba otro
momento (el grabador graba con SU reloj y lo tenía corrido) y, con clips de 16 s, la persona ya no salía: en la app
se veía el recuadro de la alerta sobre un lugar vacío («marca personas donde no hay nadie»). 55 % de esos clips
terminaron marcados «falsa alarma», contra 17 % de los que arma la máquina con lo que analizó.

Acá se comparan los cuadros que analizó la máquina (los del buffer: la verdad) con el clip del grabador, por lo que
SE MUEVE en la imagen: cada cuadro del buffer contra el de ~0,6 s antes, en chico y en gris, y lo mismo en el clip
del grabador entre esos dos mismos momentos. Así no importa que sean dos transmisiones distintas (la secundaria
contra la principal: otro tamaño, otra nitidez, otra compresión) ni lo que está quieto (el fondo es el mismo a
cualquier hora). Si lo que se mueve coincide, también dice cuánto más tarde (o más temprano) aparece en el clip del
grabador: con eso se corrige el segundo de la alerta y el próximo pedido.

Es exigente a propósito: darlo por bueno cuando no lo es vuelve a mostrar el lugar vacío; rechazarlo de más solo
hace que la alerta lleve el clip de la máquina (que siempre muestra lo que se analizó).

Python y OpenCV, sin la IA: unas décimas de segundo por clip.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SIZE = (80, 45)  # ancho y alto de las imágenes chicas (lo mismo para las dos transmisiones: el mismo encuadre)
CLIP_DT = 0.1  # el clip del grabador se mira cada tanto (segundos)
PAIR_MIN_S, PAIR_MAX_S = 0.45, 1.3  # cada cuadro del buffer contra el último de al menos 0,45 s antes
LAG_STEP_S = 0.1  # de a cuánto se prueba el corrimiento
NOISE = 5.0  # cambios más chicos que esto (de 255) son ruido de la compresión
ACTIVE = 12.0  # un punto «se movió» si cambió más que esto
MIN_ACTIVITY = 0.004  # parte de los puntos que tiene que moverse (en promedio) para poder comparar
MAX_LAG_S = 8.0  # hasta cuánto corrido se busca adentro del clip
MIN_SHARED_S = 5.0  # rato mínimo en común para comparar con un corrimiento
MIN_PAIRS = 15  # ...y con al menos tantas medidas de movimiento
MAX_PAIRS = 240  # (un clip largo: se toman medidas salteadas, parejas)
MATCH = 0.45  # parecido mínimo de lo que se mueve (correlación, de -1 a 1)
MARGIN = 0.12  # ...que le gane por esto a cualquier otro momento del clip (a 1,5 s o más)
RATIO = 1.6  # ...y que sea tantas veces el de ese otro momento
FAR_S = 1.5
# Además, en el lugar de cada alerta (su recuadro, agrandado) y en los segundos de alrededor, lo que se mueve tiene que
# coincidir también: es lo que mira el operador. Sin esto, alguien que se mueve siempre en el mismo sitio (la cajera)
# puede hacer pasar por bueno un clip de otro momento en el que la persona de la alerta no está.
SPOT_BEFORE_S, SPOT_AFTER_S = 4.0, 2.5  # el rato alrededor de la alerta (si ahí casi nada se movió, todo el clip)
SPOT_GROW_X, SPOT_GROW_Y = 0.35, 0.15  # cuánto se agranda el recuadro (de su ancho y de su alto, para cada lado)
SPOT_MIN_PAIRS = 6
SPOT_MIN_ACTIVITY = 0.004  # parte de ese lugar que tiene que moverse para poder mirarlo
SPOT_MATCH = 0.25  # parecido mínimo en ese lugar (medido: de otro momento da 0,00 casi siempre; del mismo, 0,5 a 0,9)
SPOT_SLACK = 2  # (se prueba también a ±0,2 s del corrimiento encontrado)


@dataclass(frozen=True)
class Cotejo:
    """`ok`: True = el clip muestra lo que vio la máquina; False = muestra otra cosa; None = no se pudo saber (casi
    nada se movió, muy pocos cuadros, o algo que se repite). `lag`: segundos que hay que sumarle a un momento del
    buffer para encontrarlo en el clip del grabador (positivo: en el clip aparece más tarde). `score`: el parecido;
    `other`: el mejor parecido de otro momento del mismo clip."""
    ok: bool | None
    lag: float = 0.0
    score: float = 0.0
    other: float = 0.0
    why: str = ""


def thumb(img: np.ndarray) -> np.ndarray:
    """La imagen en chico y en gris, apenas desenfocada (el ruido de la compresión no cuenta), aplanada."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, SIZE, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32).ravel()


def _decode(f) -> np.ndarray | None:
    if isinstance(f, (bytes, bytearray, memoryview)):
        return cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_GRAYSCALE)
    return f


def series_from_frames(frames: list, start_ts: float) -> tuple[np.ndarray, np.ndarray]:
    """Los cuadros que analizó la máquina, `(ts, JPEG o imagen)`: (segundos desde `start_ts`, imágenes chicas), en
    orden. Los que no se pueden leer se saltean."""
    times, imgs = [], []
    for ts, f in sorted(((float(ts), f) for ts, f in frames), key=lambda x: x[0]):
        img = _decode(f)
        if img is None or img.size == 0:
            continue
        times.append(ts - start_ts)
        imgs.append(thumb(img))
    if not imgs:
        return np.zeros(0, np.float64), np.zeros((0, SIZE[0] * SIZE[1]), np.float32)
    return np.asarray(times, np.float64), np.stack(imgs)


@dataclass(frozen=True)
class Reference:
    """Lo que analizó la máquina, listo para comparar más tarde con el clip del grabador sin guardar los cuadros (15
    dic: el clip del grabador se pide minutos después de la alerta, cuando ya lo tiene, y los JPEG del buffer no se
    quedan esperando en la memoria): los momentos (segundos desde el comienzo del clip) y las imágenes chicas, a un
    byte por punto (~3,6 KB por cuadro)."""
    times: np.ndarray
    thumbs: np.ndarray

    def series(self) -> tuple[np.ndarray, np.ndarray]:
        return self.times, self.thumbs.astype(np.float32)


def reference(frames: list, start_ts: float) -> Reference:
    """La referencia de los cuadros que analizó la máquina (`(ts, JPEG o imagen)`), para `compare`."""
    times, ref = series_from_frames(frames, start_ts)
    return Reference(times, np.clip(np.rint(ref), 0, 255).astype(np.uint8))


def series_from_video(path: str | Path, max_seconds: float = 240.0) -> np.ndarray:
    """El clip del grabador cada `CLIP_DT`: en cada paso, el primer cuadro de ese momento o posterior."""
    cap = cv2.VideoCapture(str(path))
    out: list[np.ndarray] = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not cap.isOpened() or not 1.0 <= fps <= 120.0:
            return np.zeros((0, SIZE[0] * SIZE[1]), np.float32)
        i = 0
        while len(out) * CLIP_DT <= max_seconds:
            if not cap.grab():
                break
            if i / fps + 1e-6 >= len(out) * CLIP_DT:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                img = thumb(frame)
                while i / fps + 1e-6 >= len(out) * CLIP_DT:  # (un video de pocos cuadros por segundo: se repite)
                    out.append(img)
            i += 1
    finally:
        cap.release()
    return np.stack(out) if out else np.zeros((0, SIZE[0] * SIZE[1]), np.float32)


def _moves(d: np.ndarray) -> np.ndarray:
    """De las diferencias entre dos imágenes (una por fila), lo que se movió: sin los cambios parejos de luz (la
    cámara que se aclara u oscurece entera) ni el ruido."""
    d = d - d.mean(axis=1, keepdims=True)
    return np.sign(d) * np.maximum(np.abs(d) - NOISE, 0.0)


def pairs(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Para cada cuadro del buffer, con cuál de antes se lo compara: el último de al menos `PAIR_MIN_S` antes (y no
    más de `PAIR_MAX_S`: en los ratos quietos el buffer guarda 1 cuadro por segundo). Índices (después, antes)."""
    after, before = [], []
    j = 0
    for i in range(len(times)):
        while j + 1 < i and times[i] - times[j + 1] >= PAIR_MIN_S:
            j += 1
        if j < i and PAIR_MIN_S <= times[i] - times[j] <= PAIR_MAX_S:
            after.append(i)
            before.append(j)
    if len(after) > MAX_PAIRS:
        keep = np.linspace(0, len(after) - 1, MAX_PAIRS).round().astype(int)
        return np.asarray(after)[keep], np.asarray(before)[keep]
    return np.asarray(after, int), np.asarray(before, int)


def region(box) -> np.ndarray | None:
    """Los puntos de la imagen chica que caen en un recuadro `(x1, y1, x2, y2)` de 0 a 1, agrandado; None si es muy
    chico o no es un recuadro."""
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    w, h = x2 - x1, y2 - y1
    if not (w > 0 and h > 0):
        return None
    c1 = int(np.floor(max(0.0, x1 - SPOT_GROW_X * w) * SIZE[0]))
    c2 = int(np.ceil(min(1.0, x2 + SPOT_GROW_X * w) * SIZE[0]))
    r1 = int(np.floor(max(0.0, y1 - SPOT_GROW_Y * h) * SIZE[1]))
    r2 = int(np.ceil(min(1.0, y2 + SPOT_GROW_Y * h) * SIZE[1]))
    if c2 - c1 < 3 or r2 - r1 < 3:
        return None
    mask = np.zeros((SIZE[1], SIZE[0]), bool)
    mask[r1:r2, c1:c2] = True
    return mask.ravel()


def spot_score(a: np.ndarray, ta: np.ndarray, tb: np.ndarray, clip: np.ndarray, best: int, t: float,
               mask: np.ndarray) -> float | None:
    """El parecido de lo que se mueve en el lugar de una alerta (`mask`) alrededor de su momento `t`, con el
    corrimiento encontrado (`best`, en pasos; se prueba también un poco antes y después). None si ahí casi nada se
    movió en lo que analizó la máquina (no hay con qué comparar). Un clip en el que ese lugar está quieto da 0."""
    near = (ta >= t - SPOT_BEFORE_S) & (ta <= t + SPOT_AFTER_S)
    for sel in (near, np.ones(len(ta), bool)):  # alrededor de la alerta; si ahí casi nada se movió, en todo el clip
        if int(sel.sum()) >= SPOT_MIN_PAIRS and \
                float((np.abs(a[sel][:, mask]) > ACTIVE - NOISE).mean()) >= SPOT_MIN_ACTIVITY:
            break
    else:
        return None
    x = a[sel][:, mask]
    n, out = len(clip), None
    for s in range(best - SPOT_SLACK, best + SPOT_SLACK + 1):
        ca = np.rint((ta[sel] + s * LAG_STEP_S) / CLIP_DT).astype(int)
        cb = np.rint((tb[sel] + s * LAG_STEP_S) / CLIP_DT).astype(int)
        ok = (cb >= 0) & (ca < n) & (ca > cb)
        if int(ok.sum()) < SPOT_MIN_PAIRS:
            continue
        xs = x[ok]
        y = _moves(clip[ca[ok]] - clip[cb[ok]])[:, mask]
        den = float(np.sqrt(float((xs * xs).sum()) * float((y * y).sum())))
        v = float((xs * y).sum()) / den if den > 1e-6 else 0.0
        out = v if out is None else max(out, v)
    return 0.0 if out is None else out  # (el clip no llega a ese momento: no lo muestra)


def compare_series(times: np.ndarray, ref: np.ndarray, clip: np.ndarray, max_lag: float = MAX_LAG_S,
                   spots=()) -> Cotejo:
    """Compara lo que analizó la máquina (`times`, `ref`) con el clip del grabador (`clip`, cada `CLIP_DT`).
    `spots`: el momento (segundos desde el comienzo) y el recuadro (de 0 a 1) de cada alerta del clip."""
    ia, ib = pairs(times)
    if len(ia) < MIN_PAIRS or len(clip) * CLIP_DT < MIN_SHARED_S:
        return Cotejo(None, why="muy pocos cuadros para comparar")
    ta, tb = times[ia], times[ib]
    a = _moves(ref[ia] - ref[ib])
    if float((np.abs(a) > ACTIVE - NOISE).mean()) < MIN_ACTIVITY:
        return Cotejo(None, why="casi nada se movió en lo que analizó la máquina")
    n = len(clip)

    def at(s: int) -> float | None:
        """El parecido con el clip corrido `s` pasos, o None si queda muy poco rato en común."""
        lag = s * LAG_STEP_S
        ca = np.rint((ta + lag) / CLIP_DT).astype(int)
        cb = np.rint((tb + lag) / CLIP_DT).astype(int)
        ok = (cb >= 0) & (ca < n) & (ca > cb)
        if int(ok.sum()) < MIN_PAIRS or float(ta[ok].max() - tb[ok].min()) < MIN_SHARED_S:
            return None
        x = a[ok]
        y = _moves(clip[ca[ok]] - clip[cb[ok]])
        den = float(np.sqrt(float((x * x).sum()) * float((y * y).sum())))
        return float((x * y).sum()) / den if den > 1e-6 else 0.0

    top = round(max_lag / LAG_STEP_S)
    scores: dict[int, float] = {}
    for s in range(-top, top + 1, 2):  # primero de a dos pasos...
        v = at(s)
        if v is not None:
            scores[s] = v
    if not scores:
        return Cotejo(None, why="muy poco rato en común para comparar")
    best = max(scores, key=lambda s: (scores[s], -abs(s)))
    for s in (best - 1, best + 1):  # ...y al lado del mejor, de a uno
        v = at(s) if abs(s) <= top else None
        if v is not None:
            scores[s] = v
    best = max(scores, key=lambda s: (scores[s], -abs(s)))
    far = [v for s, v in scores.items() if abs(s - best) * LAG_STEP_S >= FAR_S]
    other = max(0.0, max(far)) if far else 0.0
    score, lag = scores[best], round(best * LAG_STEP_S, 2)
    if score >= MATCH and score - other >= MARGIN and score >= RATIO * other:
        for t, box in spots:
            mask = region(box)
            v = None if mask is None else spot_score(a, ta, tb, clip, best, float(t), mask)
            if v is not None and v < SPOT_MATCH:
                return Cotejo(False, lag, round(score, 3), round(other, 3),
                              "en el lugar de la alerta no se ve lo que analizó la máquina")
        return Cotejo(True, lag, round(score, 3), round(other, 3))
    if score < MATCH:
        return Cotejo(False, lag, round(score, 3), round(other, 3),
                      "lo que se mueve no coincide con lo que analizó la máquina")
    # se parece, pero casi igual a otros momentos del clip: algo que se repite (una pantalla, un ventilador, el reloj
    # sobre la imagen con poco más moviéndose). No alcanza para darlo por bueno ni para decir que es otro momento
    return Cotejo(None, lag, round(score, 3), round(other, 3), "no se distingue de otros momentos")


def compare(frames, start_ts: float, clip_path: str | Path, max_lag: float = MAX_LAG_S, spots=()) -> Cotejo:
    """¿El clip del grabador `clip_path` (que debería arrancar en `start_ts` del stream) muestra lo que analizó la
    máquina (`frames`: `(ts, JPEG o imagen)`, o la `Reference` armada antes con ellos)? `spots`: de cada alerta del
    clip, `(segundos desde start_ts, recuadro de la persona de 0 a 1)`: ahí también tiene que coincidir. Nunca tira
    una excepción: lo que no se pudo leer es «no se sabe»."""
    try:
        times, ref = frames.series() if isinstance(frames, Reference) else series_from_frames(frames, start_ts)
        clip = series_from_video(clip_path)
        if not len(ref) or not len(clip):
            return Cotejo(None, why="no se pudo leer el clip")
        return compare_series(times, ref, clip, max_lag, spots)
    except Exception as exc:  # noqa: BLE001 - comparar no puede tirar abajo el clip de una alerta
        return Cotejo(None, why=f"no se pudo comparar ({type(exc).__name__})")
