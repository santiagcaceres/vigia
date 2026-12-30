"""El reproductor de la pestaña «Alertas» (pedido del dueño, 11 nov: «cuando miro las alertas, que se muestre con la IA, y
en el reproductor una barra para ver por dónde va y dónde sería el hurto, y opciones de iniciar y pausar el video; sacá
la opción de ver en el reproductor»).

- Al elegir una alerta se ve su foto; el clip se baja solo y se analiza **en esta PC** con la misma IA que «Entrenar IA
  hurtos» (agent/ia_clips.py: YOLO con la sensibilidad de la cámara, seguimiento, postura y bolsos), de a poco y en
  otro hilo: los recuadros, los esqueletos y las zonas de la cámara aparecen apenas esa parte está analizada. No guarda
  ni manda nada (como «Ver con la IA de esta PC»).
- La barra (`Timeline`): por dónde va (el círculo), hasta dónde llegó la IA (la parte más oscura) y el momento de la
  alerta (en rojo). Clic o arrastrar = ir ahí. «▶ Reproducir» / «❚❚ Pausa», «−5 s» / «+5 s»; con el teclado, espacio y
  las flechas izquierda y derecha. Al abrir el clip queda unos segundos antes de la alerta: con ▶ se ve el momento.
- Dónde está la alerta en el clip (`alert_offset`): el segundo que manda la máquina (`clip_offset_s`, desde que las
  máquinas se actualizan); en las alarmas e importados, `video_ts` (ya es el segundo del clip); si no, se estima con
  cuánto llevaba la persona a la vista (`track_age_s`: el clip arranca cuando apareció, con 3 s de margen) y, cuando la
  IA analizó ese rato, se ajusta buscando el recuadro de la persona de la alerta (`refine_offset`).
- «⬇ Guardar video» (1 dic, el dueño: «quiero poder descargar los clips de alertas como video, en mi PC, con los
  recuadros y seguimiento de IA»): `export_video` escribe un MP4 con todo el clip y lo mismo que se ve en el reproductor
  (zonas, personas con número y esqueleto, bolsos, la persona de la alerta en rojo con el cartel) más, abajo, el cliente,
  la cámara y la fecha y hora de cada momento. Usa lo que ya analizó la IA de esta PC: si todavía está analizando, se
  guarda solo cuando termina. También el clip original, tal cual lo mandó la máquina.
- Varias alertas en el mismo video (7 dic, el dueño: «le di normal a esta y abajo me salió el mismo clip repetido»): la
  máquina junta en un clip las alertas que caen mientras se graba y el servidor las manda como una sola, con `group`.
  La barra marca cada momento (`other_moments`) y el cartel y la persona en rojo salen en cada uno.
- Usándola como un revisor (22 dic): los recuadros parpadeaban (la IA mira 5 cuadros por segundo y a veces pierde a
  alguien en uno) y con la persona lejos el esqueleto le tapaba las manos. `rec_at` completa y mueve los recuadros entre
  un cuadro analizado y el siguiente, las personas chicas van con líneas finas, y «Acercar» muestra en un costado a la
  persona de la alerta ampliada y sin nada dibujado encima (`Zoom`).
"""

from __future__ import annotations

import bisect
import logging
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

import cv2
import numpy as np

from core.imagen import frame_aspect, square_pixels
from core.pose import draw as draw_pose

from . import cierres
from .entrenar_ia import FrameReader, ascii_text, fit, fmt_t

log = logging.getLogger("vigia.alerta_video")

# cómo arma el clip la máquina (core/analyzer.py y los valores del servidor): desde que apareció la persona, con 3 s de
# margen, nunca menos de 6 s antes de la alerta ni más de 3 minutos en total
CLIP_PRE, CLIP_LEAD, CLIP_MAX, CLIP_POST = 6.0, 3.0, 180.0, 6.0
LEAD_IN = 4.0  # al abrir el clip, cuántos segundos antes de la alerta queda
ALERT_SHOW = 2.0  # el cartel «ALERTA» se ve hasta 2 s antes y después del momento
STEP_S = 5.0  # «−5 s» / «+5 s» y las flechas
AI_DELAY_MS = 600  # la IA arranca recién si la alerta sigue a la vista este rato (quien pasa rápido no la paga)
MAX_DECODE = (1280, 720)  # el cuadro se decodifica a lo sumo a este tamaño (después se ajusta al lugar)
NEAR_S = 0.35  # lo que vio la IA en un cuadro vale hasta 0,35 s antes y después
BRIDGE_S = 1.2  # a quien la IA perdió de vista menos que esto entre dos cuadros se le completa el recuadro
REC_REACH_S = 2.5  # hasta a esta distancia, lo que ve la IA puede cambiar el cuadro que se está mirando
SMALL_PERSON = 0.45  # quien ocupa menos que esta parte del alto va con líneas finas (el esqueleto le taparía las manos)
ZOOM_BEFORE, ZOOM_AFTER = 5.0, 4.0  # «Acercar»: desde 5 s antes de la alerta hasta 4 s después
ZOOM_SIZE = 0.50  # qué parte del alto ocupa el recuadro ampliado
ZOOM_BODY = 0.85  # de la persona, de la cabeza a las rodillas: las manos quedan en el medio
ZOOM_SKIP = 0.60  # quien ya ocupa más que esto se ve bien: no se amplía
REFINE_WINDOW = 8.0  # se busca a la persona de la alerta hasta 8 s antes y después de lo estimado
REFINE_IOU = 0.35
POLL_MS = 40
CACHE = 6  # lo que vio la IA en las últimas alertas (volver a una no la vuelve a analizar)
GREEN, RED, VIOLET, WHITE = (0, 200, 0), (40, 40, 230), (230, 80, 230), (255, 255, 255)
ORANGE = (0, 150, 255)
PERSON_WINDOW = 0.6  # a la persona de la alerta se la busca en lo que vio la IA hasta 0,6 s antes y después
MISSING_TEXT = "la IA de esta PC no ve a nadie aca"
MISSING_NOTE = ("⚠ La IA de esta PC no ve a nadie donde la máquina marcó la alerta: si el lugar se ve vacío, el clip "
                "puede no mostrar ese momento.")
ZONE_BGR = {"shelf": (0, 200, 255), "aisle": (255, 255, 120), "table": (40, 110, 200), "checkout": (0, 200, 0), "exit": (255, 150, 0),
            "restricted": (48, 48, 255), "entrance": (255, 0, 200), "pump": (0, 120, 255), "shop": (200, 200, 0),
            "staff": (138, 138, 138)}
SOURCES_IN_CLIP = ("alarma", "importado", "ajuste", "prueba")  # su `video_ts` ya es el segundo del clip


def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def clip_key(e: dict | None) -> tuple:
    """El clip de una alerta: la alerta y la versión de su clip (`clip_rev`: 1 con el de la máquina, 2 cuando el del
    grabador, más nítido, lo reemplaza). Lo bajado y lo que analizó la IA valen para esa versión y no para otra."""
    e = e or {}
    rev = e.get("clip_rev")
    return e.get("id"), int(rev) if isinstance(rev, (int, float)) and not isinstance(rev, bool) else 0


def alert_offset(e: dict, duration: float | None) -> tuple[float, bool]:
    """(segundo del clip donde está la alerta, ¿es exacto?). Exacto: lo mandó la máquina, o es una alarma o un video
    importado. Si no, una estimación que `refine_offset` corrige cuando la IA de esta PC analizó ese rato."""
    top = max(0.0, (duration or 0.0) - 0.1) if duration else None

    def clamp(v: float) -> float:
        v = max(0.0, v)
        return min(v, top) if top is not None else v
    off = _num(e.get("clip_offset_s"))
    if off is not None:
        return clamp(off), True
    vts = _num(e.get("video_ts"))
    if e.get("source") in SOURCES_IN_CLIP and vts is not None:
        return clamp(vts), True
    age = _num((e.get("features") or {}).get("track_age_s"))
    back = max(CLIP_PRE, (age or 0.0) + CLIP_LEAD)
    return clamp(min(back, CLIP_MAX - CLIP_POST)), False


def other_moments(e: dict | None, duration: float | None) -> list[tuple[float, dict, str]]:
    """Las otras alertas del mismo video (`group` del servidor): (segundo del clip, alerta, nombre), en orden. Solo
    las que tienen su segundo (llega con el clip)."""
    from .oficina import TYPE_NAMES
    out = []
    for m in (e or {}).get("group") or []:
        if not isinstance(m, dict) or m.get("id") == (e or {}).get("id"):
            continue
        off, exact = alert_offset(m, duration)
        if exact:
            out.append((off, m, TYPE_NAMES.get(m.get("type"), str(m.get("type") or "alerta"))))
    return sorted(out, key=lambda x: x[0])


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _scaled_bbox(bbox, frame_size, rec: dict):
    """El recuadro de la alerta (en el cuadro que analizó la máquina) en las medidas del cuadro de este registro."""
    if not bbox or len(bbox) != 4 or not frame_size or len(frame_size) != 2:
        return None
    fw, fh = (_num(v) or 0.0 for v in frame_size)
    rw, rh = float(rec.get("w") or 0), float(rec.get("h") or 0)
    if fw <= 0 or fh <= 0 or rw <= 0 or rh <= 0:
        return None
    kx, ky = rw / fw, rh / fh
    return [bbox[0] * kx, bbox[1] * ky, bbox[2] * kx, bbox[3] * ky]


def match_person(rec: dict | None, bbox, frame_size) -> tuple[int | None, float]:
    """La persona del registro que más se parece al recuadro de la alerta: (número, cuánto se pisan)."""
    box = _scaled_bbox(bbox, frame_size, rec or {})
    best, best_iou = None, 0.0
    if box is None:
        return None, 0.0
    for p in (rec or {}).get("people") or []:
        v = iou(box, p["box"])
        if v > best_iou:
            best, best_iou = p.get("id"), v
    return best, best_iou


def alert_person(records: list[dict], times: list[float], offset: float | None,
                 event: dict | None) -> tuple[int | None, bool]:
    """Quién es, para la IA de esta PC, la persona de la alerta: la que más pisa el recuadro que marcó la máquina, en
    los cuadros analizados a menos de `PERSON_WINDOW` del momento de la alerta. Devuelve (su número o None, si la IA
    ya miró ese momento). (None, True) = la IA miró y ahí no ve a nadie: el clip puede no mostrar ese momento (14 dic:
    un grabador con el reloj corrido entregaba otro rato y el recuadro quedaba sobre un lugar vacío)."""
    if offset is None or event is None or not times:
        return None, False
    lo = bisect.bisect_left(times, offset - PERSON_WINDOW)
    hi = bisect.bisect_right(times, offset + PERSON_WINDOW)
    best, best_v = None, 0.0
    for rec in records[lo:hi]:
        pid, v = match_person(rec, event.get("bbox"), event.get("frame_size"))
        if pid is not None and v > best_v:
            best, best_v = pid, v
    return (best if best_v >= 0.2 else None), hi > lo


def _dashed_box(img: np.ndarray, box, color, dash: int = 9, gap: int = 6) -> None:
    """Un recuadro punteado (OpenCV no trae)."""
    x1, y1, x2, y2 = (int(v) for v in box)
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for d in range(0, max(length, 1), dash + gap):
            k1, k2 = d / max(length, 1), min(1.0, (d + dash) / max(length, 1))
            cv2.line(img, (int(a[0] + (b[0] - a[0]) * k1), int(a[1] + (b[1] - a[1]) * k1)),
                     (int(a[0] + (b[0] - a[0]) * k2), int(a[1] + (b[1] - a[1]) * k2)), color, 2, cv2.LINE_AA)


def refine_offset(frames: list[dict], guess: float, bbox, frame_size, window: float = REFINE_WINDOW) -> float | None:
    """Corrige la estimación con lo que vio la IA: el momento, cerca de lo estimado, en que alguien está donde estaba la
    persona de la alerta. Con empate (la persona quieta), el más cercano a lo estimado. None si no aparece."""
    best_t, best_key = None, None
    for rec in frames:
        t = float(rec.get("t", 0.0))
        if abs(t - guess) > window:
            continue
        _pid, v = match_person(rec, bbox, frame_size)
        if v < REFINE_IOU:
            continue
        key = (round(v, 1), -abs(t - guess))
        if best_key is None or key > best_key:
            best_t, best_key = t, key
    return best_t


def clip_duration(path: str) -> float | None:
    cap = cv2.VideoCapture(path)
    try:
        n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0, cap.get(cv2.CAP_PROP_FPS) or 0
        return n / fps if n > 0 and 1 <= fps <= 120 else None
    finally:
        cap.release()


def draw_overlay(img: np.ndarray, rec: dict | None, zones: list[dict], alert: str | None, alert_pid: int | None,
                 alert_box=None, missing: bool = False) -> np.ndarray:
    """Las zonas de la cámara, y lo que vio la IA en ese cuadro: personas (número y esqueleto), bolsos y, cerca del
    momento de la alerta, la persona de la alerta en rojo con el cartel arriba. `missing`: la IA de esta PC ya miró el
    momento de la alerta y no ve a nadie donde la marcó la máquina: el recuadro va punteado y lo dice (no se dibuja
    como si ahí hubiera una persona)."""
    h, w = img.shape[:2]
    for z in zones or []:
        pts = np.array([[int(x * w), int(y * h)] for x, y in z.get("polygon") or []], np.int32)
        color = ZONE_BGR.get(z.get("type"), (200, 200, 200))
        if z.get("line") and len(pts) == 2:  # la entrada marcada como una línea, con su flecha
            from core.analyzer import draw_entry_line
            draw_entry_line(img, z["polygon"][0], z["polygon"][1], color)
        elif len(pts) < 3:
            continue
        else:
            cv2.polylines(img, [pts], True, color, 1, cv2.LINE_AA)
        x, y = pts[:, 0].min(), pts[:, 1].min()
        cv2.putText(img, ascii_text(str(z.get("name") or "")), (int(x) + 3, int(y) + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, color, 1, cv2.LINE_AA)
    if rec:
        k = w / float(rec.get("w") or w)
        for b in rec.get("bags") or []:
            x1, y1, x2, y2 = (int(v * k) for v in b[:4])
            cv2.rectangle(img, (x1, y1), (x2, y2), VIOLET, 1)
        for p in rec.get("people") or []:
            pid = p.get("id")
            hot = alert is not None and pid is not None and pid == alert_pid
            color = RED if hot else GREEN
            x1, y1, x2, y2 = (int(v * k) for v in p["box"][:4])
            small = y2 - y1 < SMALL_PERSON * h
            cv2.rectangle(img, (x1, y1), (x2, y2), color, (2 if hot else 1) if small else (3 if hot else 2))
            if p.get("kp"):
                try:
                    draw_pose(img, np.asarray(p["kp"], dtype=np.float32), color if hot else (0, 220, 255), scale=k,
                              fine=small)
                except (ValueError, IndexError):
                    pass
            cv2.putText(img, f"#{pid}", (x1 + 2, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(img, f"#{pid}", (x1 + 2, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1,
                        cv2.LINE_AA)
    if alert is not None:
        if alert_pid is None and alert_box is not None and missing:
            _dashed_box(img, alert_box, ORANGE)
            x1, y1, x2, y2 = (int(v) for v in alert_box)
            (tw, th), _b = cv2.getTextSize(MISSING_TEXT, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            tx, ty = max(2, min(w - tw - 4, x1)), (y2 + th + 8 if y2 + th + 12 < h else max(40, y1 - 8))
            cv2.rectangle(img, (tx - 2, ty - th - 4), (tx + tw + 2, ty + 4), (0, 0, 0), -1)
            cv2.putText(img, MISSING_TEXT, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ORANGE, 1, cv2.LINE_AA)
        elif alert_pid is None and alert_box is not None:  # (la IA todavía no llegó a ese momento: el recuadro de
            x1, y1, x2, y2 = (int(v) for v in alert_box)  # la máquina)
            cv2.rectangle(img, (x1, y1), (x2, y2), RED, 2)
        cv2.rectangle(img, (0, 0), (w, 26), (0, 0, 170), -1)
        cv2.putText(img, ascii_text(f"ALERTA: {alert}"), (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1,
                    cv2.LINE_AA)
    return img


def rec_near(records: list[dict], times: list[float], t: float | None, tol: float = NEAR_S) -> dict | None:
    """Lo que vio la IA en el cuadro analizado más cercano a `t` (la IA mira 5 por segundo: a lo sumo a 0,35 s)."""
    if t is None or not times:
        return None
    i = bisect.bisect_left(times, t)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(times) and (best is None or abs(times[j] - t) < abs(times[best] - t)):
            best = j
    return records[best] if best is not None and abs(times[best] - t) <= tol else None


def _between(a: dict, b: dict, f: float) -> dict | None:
    """La persona entre dos cuadros analizados (`f` de 0 a 1). None si en el medio saltó más de lo que se camina (el
    seguimiento le dio ese número a otra persona)."""
    pa, pb = a["box"][:4], b["box"][:4]
    height = max(pa[3] - pa[1], pb[3] - pb[1], 1.0)
    if abs((pa[0] + pa[2]) - (pb[0] + pb[2])) / 2 > height or abs((pa[1] + pa[3]) - (pb[1] + pb[3])) / 2 > height:
        return None
    ka, kb = a.get("kp"), b.get("kp")
    kp = (ka if f < 0.5 else kb) or None
    if ka and kb and len(ka) == len(kb):
        kp = [[x + (u - x) * f, y + (v - y) * f, min(c, d)] for (x, y, c), (u, v, d) in zip(ka, kb, strict=True)]
    return {"id": a.get("id"), "box": [x + (y - x) * f for x, y in zip(pa, pb, strict=True)], "kp": kp}


def rec_at(records: list[dict], times: list[float], t: float | None) -> dict | None:
    """Lo que vio la IA en el segundo `t`, sin parpadeos: cada persona, entre el último cuadro en que la vio y el
    siguiente (hasta `BRIDGE_S` de diferencia), movida a donde estaría en ese momento. Quien aparece o se va se ve como
    en `rec_near`: hasta 0,35 s antes o después."""
    near = rec_near(records, times, t)
    if t is None or not times:
        return near
    i = bisect.bisect_right(times, t)
    before: dict = {}
    after: dict = {}
    for j in range(i - 1, -1, -1):
        if t - times[j] > BRIDGE_S:
            break
        for p in records[j].get("people") or []:
            before.setdefault(p.get("id"), (times[j], p))
    for j in range(i, len(times)):
        if times[j] - t > BRIDGE_S:
            break
        for p in records[j].get("people") or []:
            after.setdefault(p.get("id"), (times[j], p))
    people = []
    for pid in list(before) + [k for k in after if k not in before]:
        a, b = before.get(pid), after.get(pid)
        if a and b and b[0] - a[0] <= BRIDGE_S:
            mid = _between(a[1], b[1], (t - a[0]) / max(b[0] - a[0], 1e-6))
            if mid is not None:
                people.append(mid)
                continue
        one = min((x for x in (a, b) if x), key=lambda x: abs(x[0] - t))
        if abs(one[0] - t) <= NEAR_S:
            people.append(one[1])
    if near is None and not people:
        return None
    ref = near or records[max(0, min(i - 1, len(records) - 1))]
    return {**ref, "people": people, "bags": (near or {}).get("bags") or []}


class Zoom:
    """«Acercar»: la persona de la alerta ampliada en un costado, tal cual la mandó la cámara (sin recuadro ni
    esqueleto), para verle las manos. El encuadre la sigue de a poco: si copiara cada recuadro, temblaría."""

    def __init__(self) -> None:
        # centro x, centro y (de la cabeza a las rodillas) y alto de la persona, en partes de la imagen
        self.box: tuple[float, float, float] | None = None
        self.t: float | None = None

    def follow(self, box, size: tuple[int, int], t: float) -> tuple[float, float, float]:
        w, h = size
        new = ((box[0] + box[2]) / 2 / w, (box[1] + (box[3] - box[1]) * ZOOM_BODY / 2) / h, (box[3] - box[1]) / h)
        jump = self.t is None or self.box is None or not 0 < t - self.t <= 0.5
        k = 1.0 if jump else min(1.0, (t - self.t) / 0.35)
        self.box = new if jump else tuple(o + (n - o) * k for o, n in zip(self.box, new, strict=True))
        self.t = t
        return self.box

    def paste(self, view: np.ndarray, raw: np.ndarray, box, t: float) -> bool:
        """Pega en `view` (la imagen ya al tamaño de la ventana) la parte de `raw` (el cuadro limpio) donde está la
        persona (`box`, en píxeles de `raw`). False si ya se la ve grande o no hay lugar."""
        h, w = raw.shape[:2]
        cx, cy, ph = self.follow(box, (w, h), t)
        vh, vw = view.shape[:2]
        side = int(vh * ZOOM_SIZE)
        if ph > ZOOM_SKIP or side < 80 or side > vw * 0.45:
            return False
        crop = int(max(ph * h * ZOOM_BODY, h * 0.12))
        crop = min(crop, w, h)
        x = int(min(max(cx * w - crop / 2, 0), w - crop))
        y = int(min(max(cy * h - crop / 2, 0), h - crop))
        img = cv2.resize(raw[y:y + crop, x:x + crop], (side, side),
                         interpolation=cv2.INTER_CUBIC if crop < side else cv2.INTER_AREA)
        # en el costado donde no está la persona, abajo del cartel de la alerta
        x0, y0 = (vw - side - 8 if cx < 0.5 else 8), 34
        cv2.rectangle(view, (x0 - 2, y0 - 2), (x0 + side + 1, y0 + side + 1), WHITE, 2)
        view[y0:y0 + side, x0:x0 + side] = img
        return True


def annotate(img: np.ndarray, t: float, records: list[dict], times: list[float], zones: list[dict],
             alert_text: str | None, offset: float | None, exact: bool, event: dict | None,
             others: list[tuple[float, dict, str]] | None = None) -> np.ndarray:
    """El cuadro del segundo `t` del clip con lo que vio la IA (lo mismo en el reproductor y en el video guardado).
    `others`: las otras alertas del mismo video (`other_moments`): cerca de cada una, su cartel y su persona."""
    rec = rec_at(records, times, t)
    near = offset is not None and abs(t - offset) <= ALERT_SHOW
    at = offset
    if not near and others:
        off, m, text = min(others, key=lambda o: abs(t - o[0]))
        if abs(t - off) <= ALERT_SHOW:
            near, event, exact, alert_text, at = True, m, True, text, off
    pid, box, missing = None, None, False
    if near and event is not None:
        # la persona de la alerta, por su número (así el rojo la sigue aunque se corra del recuadro de la máquina)
        pid, looked = alert_person(records, times, at, event) if exact else (None, False)
        if pid is None and not looked and rec is not None:
            # (la IA todavía no pasó por el momento de la alerta, o ese momento es estimado: quien esté en el
            # recuadro en este cuadro)
            pid, v = match_person(rec, event.get("bbox"), event.get("frame_size"))
            pid = pid if v >= 0.2 else None
        fake = {"w": img.shape[1], "h": img.shape[0]}
        box = _scaled_bbox(event.get("bbox"), event.get("frame_size"), fake) if exact else None
        missing = looked and pid is None
    return draw_overlay(img, rec, zones, alert_text if near else None, pid, box, missing)


def when_text(event: dict | None, t: float, offset: float | None, exact: bool) -> str:
    """La fecha y hora (de esta PC) del segundo `t` del clip: la de la alerta, corrida lo que falte o sobre. «~» si
    el momento de la alerta en el clip es una estimación."""
    from datetime import datetime, timedelta
    try:
        at = datetime.fromisoformat(str((event or {}).get("occurred_at") or "").replace("Z", "+00:00"))
    except ValueError:
        return ""
    if at.tzinfo is None:
        from datetime import timezone
        at = at.replace(tzinfo=timezone.utc)
    at = at + timedelta(seconds=t - (offset or 0.0))
    return ("" if exact else "~") + at.astimezone().strftime("%d/%m/%Y %H:%M:%S")


def stamp(img: np.ndarray, text: str) -> np.ndarray:
    """Un renglón abajo a la izquierda (cliente, cámara, fecha y hora), legible sobre cualquier imagen."""
    if not text:
        return img
    h = img.shape[0]
    text = ascii_text(text)
    (tw, th), _b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (0, h - th - 12), (tw + 12, h), (0, 0, 0), -1)
    cv2.putText(img, text, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return img


EXPORT_MAX_W = 1280  # el video guardado: a lo sumo este ancho (un clip bajado del grabador en 1080p pesaría mucho)


class ExportError(Exception):
    pass


def export_video(src: str, out: str, records: list[dict], zones: list[dict], alert_text: str | None,
                 offset: float | None, exact: bool, event: dict | None, stop: threading.Event | None = None,
                 on_progress: Callable[[float], None] | None = None,
                 others: list[tuple[float, dict, str]] | None = None) -> dict:
    """Escribe en `out` (MP4) el clip `src` entero con lo que vio la IA en cada momento (`records`, de
    ia_clips.analyze) y abajo cliente, cámara, fecha y hora. Mismo reloj y mismos píxeles cuadrados que la IA, así cada
    recuadro cae sobre su cuadro. Se escribe aparte y se renombra al final: si falla o se frena no queda un video a
    medias. Devuelve {"frames", "seconds", "codec", "size"}."""
    from pathlib import Path

    from core.imagen import pixel_aspect

    from .grabacion import open_writer
    from .worker import MediaClock
    stop = stop or threading.Event()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise ExportError("no se pudo abrir el clip")
    dest = Path(out)
    tmp = dest.with_name(dest.stem + ".guardando" + dest.suffix)
    writer, codec, written, ts, size = None, "", 0, 0.0, (0, 0)
    times = [float(r.get("t", 0.0)) for r in records]
    head = " - ".join(x for x in ((event or {}).get("client_name"), (event or {}).get("camera_name")) if x)
    try:
        n, vfps = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0, cap.get(cv2.CAP_PROP_FPS) or 0
        fps = vfps if 1 <= vfps <= 60 else 10.0
        dur = n / vfps if n > 0 and 1 <= vfps <= 120 else None
        sar = pixel_aspect(cap)
        clock = MediaClock(cap)
        while True:
            if stop.is_set():
                raise ExportError("se frenó")
            if not cap.grab():
                break
            ts = clock.tick()
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            if sar:
                frame = square_pixels(frame, sar)
            h, w = frame.shape[:2]
            if w > EXPORT_MAX_W:
                frame = cv2.resize(frame, (EXPORT_MAX_W, int(round(h * EXPORT_MAX_W / w)) // 2 * 2),
                                   interpolation=cv2.INTER_AREA)
            annotate(frame, ts, records, times, zones, alert_text, offset, exact, event, others)
            stamp(frame, " - ".join(x for x in (head, when_text(event, ts, offset, exact)) if x))
            if writer is None:
                size = (frame.shape[1], frame.shape[0])
                writer, codec = open_writer(tmp, fps, size)
                if writer is None:
                    raise ExportError("esta PC no puede escribir videos MP4")
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size)
            writer.write(frame)
            written += 1
            if on_progress is not None and written % 15 == 0 and dur:
                on_progress(min(ts / dur, 1.0))
    except Exception:
        if writer is not None:
            writer.release()
            writer = None
        tmp.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if written == 0:
        tmp.unlink(missing_ok=True)
        raise ExportError("el clip no tiene cuadros que se puedan leer")
    tmp.replace(dest)
    return {"frames": written, "seconds": round(ts, 1), "codec": codec, "size": size}


class Timeline:
    """La barra del reproductor, dibujada en un Canvas: el largo del clip, hasta dónde llegó la IA, el momento de la
    alerta en rojo y por dónde va. Clic o arrastrar llama a `on_seek(segundo)`."""

    PAD, H = 10, 30

    def __init__(self, tk, parent, on_seek: Callable[[float], None], bg: str):
        # (ancho pedido chico: toma lo que sobre; con el de fábrica, unos 380 px, empujaba el tiempo afuera)
        self.c = tk.Canvas(parent, width=120, height=self.H, bg=bg, highlightthickness=0, cursor="hand2")
        self.on_seek = on_seek
        self.duration = 0.0
        self.pos = 0.0
        self.alert: float | None = None
        self.others: list[float] = []  # las otras alertas del mismo video
        self.exact = True
        self.ai_upto = 0.0
        self.c.bind("<Configure>", lambda _e: self.draw())
        self.c.bind("<Button-1>", self._click)
        self.c.bind("<B1-Motion>", self._click)

    def x_of(self, t: float) -> float:
        w = max(self.c.winfo_width(), 2 * self.PAD + 1)
        span = w - 2 * self.PAD
        return self.PAD + (span * t / self.duration if self.duration > 0 else 0.0)

    def t_of(self, x: float) -> float:
        w = max(self.c.winfo_width(), 2 * self.PAD + 1)
        span = w - 2 * self.PAD
        return max(0.0, min(self.duration, (x - self.PAD) / span * self.duration)) if self.duration > 0 else 0.0

    def _click(self, ev) -> None:
        if self.duration > 0:
            self.on_seek(self.t_of(ev.x))

    def draw(self) -> None:
        c = self.c
        c.delete("all")
        w = max(c.winfo_width(), 2 * self.PAD + 1)
        mid = self.H // 2 + 3
        c.create_rectangle(self.PAD, mid - 3, w - self.PAD, mid + 3, fill="#d8dee9", outline="")
        if self.duration <= 0:
            return
        if self.ai_upto > 0:
            c.create_rectangle(self.PAD, mid - 3, self.x_of(min(self.ai_upto, self.duration)), mid + 3,
                               fill="#a9b8d6", outline="")
        for o in self.others:  # (las otras alertas del mismo video: la marca, sin el texto)
            x = self.x_of(o)
            band = max(3.0, self.x_of(min(self.duration, o + 1.5)) - x)
            c.create_rectangle(x - band, mid - 5, x + band, mid + 5, fill="#e5484d", outline="")
            c.create_polygon(x - 5, 2, x + 5, 2, x, 9, fill="#c0392b", outline="")
        if self.alert is not None:
            x = self.x_of(self.alert)
            band = max(3.0, self.x_of(min(self.duration, self.alert + 1.5)) - x)
            c.create_rectangle(x - band, mid - 5, x + band, mid + 5, fill="#e5484d", outline="")
            c.create_polygon(x - 6, 1, x + 6, 1, x, 9, fill="#c0392b", outline="")
            word = f"{1 + len(self.others)} alertas" if self.others else "alerta"
            c.create_text(x + 9, 5, text=word if self.exact else f"{word} (aprox.)", anchor="w",
                          fill="#c0392b", font=("Segoe UI", 8))
        x = self.x_of(self.pos)
        c.create_oval(x - 7, mid - 7, x + 7, mid + 7, fill="#011b5d", outline="white", width=2)


class AlertPlayer:
    """El reproductor: imagen (con lo que vio la IA), controles y la barra. `show_photo` mientras baja el clip;
    `open(path)` cuando está; `toggle`, `seek`, `step`; `clear` al cambiar de alerta. `app`: la Oficina."""

    def __init__(self, app, parent):
        self.app = app
        self.tk, self.ttk = app.tk, app.ttk
        tk, ttk = self.tk, self.ttk
        self.root = app.v.root
        # se pueden cambiar en las pruebas (una IA doble)
        from .ia_clips import analyze
        self.analyze_fn: Callable = analyze
        self.ai_setup: Callable | None = None
        self.frame = ttk.Frame(parent)
        self.view = tk.Label(self.frame, bg="#111", fg="#c8ced8", height=20)
        self.view.pack(fill="both", expand=True, pady=(6, 4))
        self.view.bind("<Configure>", lambda _e: self._show())
        ctl = ttk.Frame(self.frame)
        ctl.pack(fill="x")
        self.play_btn = ttk.Button(ctl, text="▶ Reproducir", width=13, takefocus=False, command=self.toggle)
        self.play_btn.pack(side="left")
        ttk.Button(ctl, text="−5 s", style="Chico.TButton", width=5, takefocus=False,
                   command=lambda: self.step(-STEP_S)).pack(side="left", padx=(6, 0))
        ttk.Button(ctl, text="+5 s", style="Chico.TButton", width=5, takefocus=False,
                   command=lambda: self.step(STEP_S)).pack(side="left", padx=(2, 6))
        from .estilo import FONDO
        self.bar = Timeline(tk, ctl, self.seek, FONDO)
        self.bar.c.pack(side="left", fill="x", expand=True)
        self.time_lbl = ttk.Label(ctl, text="", width=13, anchor="e")
        self.time_lbl.pack(side="left", padx=(6, 0))
        foot = ttk.Frame(self.frame)
        foot.pack(fill="x", pady=(2, 0))
        self.zoom_on = tk.BooleanVar(master=self.root, value=True)
        self.zoom = Zoom()
        ttk.Checkbutton(foot, text="Acercar a la persona", variable=self.zoom_on, takefocus=False,
                        command=self._show).pack(side="right", padx=(8, 0))
        self.status = ttk.Label(foot, text="", style="Suave.TLabel")
        self.status.pack(side="left", anchor="w")
        self._cache: OrderedDict = OrderedDict()
        self._q: queue.Queue = queue.Queue()
        self._job = None
        self._ai_job = None
        self._gen = 0
        self.hidden = False  # «Alertas» no está a la vista: la IA espera y el video queda en pausa (`set_hidden`)
        # (la Oficina: cuando el video deja de correr puede cambiarlo por el del grabador, que llegó mientras tanto)
        self.on_stop: Callable[[], None] | None = None
        self._reset()

    # ---------- estado ----------
    def _reset(self) -> None:
        self.event: dict | None = None
        # la versión del clip de esa alerta que se ve (o se está bajando): lo analizado por la IA vale para ella
        self.key: tuple = (None, 0)
        # al abrir el clip: quedar a esta distancia (en segundos) del momento de la alerta, y no 4 s antes (cuando el
        # clip del grabador reemplaza al que se estaba viendo: mismo momento, otro video)
        self.resume: float | None = None
        self.path: str | None = None
        self.reader: FrameReader | None = None
        self.duration = 0.0
        self.pos = 0.0
        self.playing = False
        self.autoplay = False
        self.offset: float | None = None
        self.exact = True
        self.others: list[tuple[float, dict, str]] = []  # las otras alertas del mismo video
        self.refined = False
        # la IA de esta PC ya miró el momento de la alerta y no ve a nadie donde la marcó la máquina
        self.missing = False
        self.records: list[dict] = []
        self.times: list[float] = []
        self.ai_done = False
        self.ai_error: str | None = None
        self.base: np.ndarray | None = None  # el cuadro del video que se ve (o la foto de la alerta)
        self.base_t: float | None = None  # de qué momento es (None = la foto)
        self.zones: list[dict] = []
        self.alert_text: str | None = None
        self.detection = None
        self._stop = threading.Event()
        self._last = time.monotonic()
        self._photo = None
        self.shown: np.ndarray | None = None
        self.zoomed = False  # se ve el recuadro de «Acercar»
        self.saving = False
        # «⬇ Guardar video» con la IA pedido mientras la IA todavía analiza: (destino, al terminar, si falla)
        self.pending_save: tuple[str, Callable, Callable] | None = None

    def clear(self, text: str = "") -> None:
        """Otra alerta (o ninguna): suelta el video y frena la IA."""
        self._gen += 1
        self._stop.set()
        if self._ai_job is not None:  # (la IA de la alerta anterior todavía no había arrancado: no arranca)
            try:
                self.root.after_cancel(self._ai_job)
            except Exception:  # noqa: BLE001
                pass
            self._ai_job = None
        if self.reader is not None:
            self.reader.close()
        self._reset()
        self.view.configure(image="", text=text)
        self.play_btn.configure(text="▶ Reproducir")
        self.bar.duration, self.bar.alert, self.bar.ai_upto, self.bar.pos = 0.0, None, 0.0, 0.0
        self.bar.others = []
        self.bar.draw()
        self.time_lbl.configure(text="")
        self.status.configure(text="")

    def select(self, event: dict, cam: dict | None, alert_text: str, resume: float | None = None) -> None:
        """Se eligió una alerta: todavía sin clip (lo baja la Oficina y llama a `open`). `resume`: en vez de quedar
        4 s antes de la alerta, a esa distancia de ella (otra versión del clip que se estaba viendo)."""
        self.clear()
        self.event = event
        self.key = clip_key(event)
        self.resume = resume
        self.zones = list((cam or {}).get("zones") or [])
        self.alert_text = alert_text
        if cam is not None:
            from .oficina import camera_detection
            self.detection = camera_detection(cam)
        self.status.configure(text="Bajando el clip…" if event.get("clip_url") else "El clip todavía no llegó.")

    def set_event(self, event: dict) -> None:
        """La misma alerta, con datos nuevos del servidor (le llegó su clip): sin soltar la foto que se está viendo.
        Solo mientras no haya un clip abierto (para cambiar de clip: `select` y `open`)."""
        if self.path is None and self.event is not None and self.event.get("id") == event.get("id"):
            self.event = event
            self.key = clip_key(event)
            self.status.configure(text="Bajando el clip…" if event.get("clip_url") else "El clip todavía no llegó.")

    def show_photo(self, img: np.ndarray) -> None:
        """La foto de la alerta (hasta que se ve el clip)."""
        if self.base_t is None:
            sar = frame_aspect(img)  # (las fotos de antes del 22 dic de cámaras «1080p lite»: aplastadas)
            self.base = square_pixels(img, sar) if sar else img
            self._show()

    def failed(self, why: str) -> None:
        self.autoplay = False
        self.status.configure(text=why)

    # ---------- el clip ----------
    def open(self, path: str) -> None:
        """El clip ya está en esta PC: la barra, el momento de la alerta, el video y la IA."""
        if self.event is None:
            return
        self.path = path
        self.duration = clip_duration(path) or 0.0
        cached = self._cache.get(self.key)
        if cached and not self.duration:
            self.duration = cached["duration"]
        self.offset, self.exact = alert_offset(self.event, self.duration or None)
        self.others = other_moments(self.event, self.duration or None)
        self.bar.others = [o[0] for o in self.others]
        self.pos = max(0.0, self.offset - LEAD_IN)
        if self.resume is not None:  # (el mismo momento que se estaba viendo en la versión anterior del clip)
            self.pos = max(0.0, self.offset + self.resume)
            if self.duration > 0:
                self.pos = min(self.pos, self.duration)
            self.resume = None
        self.reader = FrameReader(path, MAX_DECODE)
        self.reader.want(self.pos)
        self.bar.duration, self.bar.alert, self.bar.exact = self.duration, self.offset, self.exact
        if cached:
            self.records, self.times = cached["records"], [r["t"] for r in cached["records"]]
            self.ai_done = True
            self._refine()
            self._check_person()
        else:
            # en un momento: quien pasa rápido por las alertas no arranca (y frena) la IA con cada una, que en una PC
            # sin placa de video deja todo lento
            self._ai_job = self.root.after(AI_DELAY_MS, self._start_ai)
        cierres.note(clip=f"{path.rsplit('/', 1)[-1].rsplit(chr(92), 1)[-1]} {self.duration:.0f} s",
                     ia="lista (ya analizado)" if cached else "por arrancar", video="quieto")
        self._update_status()
        if self.autoplay:
            self.autoplay = False
            self.play()
        self._ensure_poll()

    def _start_ai(self) -> None:
        self._ai_job = None
        if self.path is None:
            return
        gen, stop, path, det = self._gen, self._stop, self.path, self.detection

        def hold() -> None:
            """Con otra pestaña a la vista (o la app minimizada) la IA espera: no gasta PC en lo que nadie mira. Si se
            pidió «⬇ Guardar video» con la IA, sigue igual hasta terminar."""
            if self.hidden and self.pending_save is None and not stop.is_set():
                cierres.note(ia="en espera (otra pestaña)")
                while self.hidden and self.pending_save is None and not stop.is_set():
                    stop.wait(0.2)
                if not stop.is_set():
                    cierres.note(ia="analizando")

        def seen(rec: dict) -> None:
            self._q.put(("rec", gen, rec))
            hold()

        def work() -> None:
            hold()
            if stop.is_set():
                return
            cierres.note(ia="analizando")
            try:
                if self.ai_setup is not None:
                    detector, pose = self.ai_setup()
                else:
                    agent = self.app.agent_of() if getattr(self.app, "agent_of", None) else None
                    if agent is None:
                        raise RuntimeError("la app todavía está arrancando la IA")
                    from .worker import shared_pose
                    detector, pose = agent._detector("yolo"), shared_pose()
                res = self.analyze_fn(path, detector, pose, fps=5.0, detection=det, stop=stop,
                                      on_frame=seen)
                self._q.put(("done", gen, res))
                if not stop.is_set():
                    cierres.note(ia="lista")
            except Exception as exc:  # noqa: BLE001 - sin la IA se ve el video igual
                if not stop.is_set():
                    cierres.note(ia=f"error: {exc}")
                    log.warning("Alertas: no se pudo analizar el clip con la IA: %s", exc)
                    self._q.put(("error", gen, str(exc)))
        self._ai_thread = threading.Thread(target=work, name="alerta-ia", daemon=True)
        self._ai_thread.start()

    def shutdown(self, wait: float = 2.0) -> None:
        """Se cierra la app: la IA termina el cuadro que tiene entre manos (si el programa sale con un hilo adentro del
        modelo, la librería lo corta de golpe). No toca la ventana, que ya puede estar cerrada."""
        self._stop.set()
        t = getattr(self, "_ai_thread", None)
        if t is not None and t.is_alive():
            t.join(wait)

    # ---------- controles ----------
    def set_hidden(self, hidden: bool) -> None:
        """Se pasó a otra pestaña o se minimizó la app (True), o se volvió (False)."""
        if hidden == self.hidden:
            return
        self.hidden = hidden
        if hidden:
            if self.playing:
                self.pause()
        else:
            self._ensure_poll()

    def toggle(self) -> None:
        if self.playing:
            return self.pause()
        if self.reader is None:  # todavía bajando: arranca solo cuando llegue
            self.autoplay = self.event is not None and bool(self.event.get("clip_url"))
            return
        self.play()

    def play(self) -> None:
        if self.reader is None or self.duration <= 0:
            return
        if self.pos >= self.duration - 0.05:
            self.pos = 0.0
        self.playing = True
        self._last = time.monotonic()
        self.play_btn.configure(text="❚❚ Pausa")
        cierres.note(video="corriendo")
        self._ensure_poll()

    def pause(self) -> None:
        was = self.playing
        self.playing = False
        self.play_btn.configure(text="▶ Reproducir")
        if was:
            cierres.note(video="en pausa")
        if was and self.on_stop is not None:
            try:  # (después de este paso del reproductor: puede soltar el video y abrir otro)
                self.root.after(0, self.on_stop)
            except Exception:  # noqa: BLE001 - la ventana se cerró
                pass

    def seek(self, t: float) -> None:
        if self.reader is None or self.duration <= 0:
            return
        self.pos = max(0.0, min(float(t), self.duration))
        self._last = time.monotonic()
        self.reader.want(self.pos)
        self._update_bar()
        self._ensure_poll()

    def step(self, delta: float) -> None:
        self.seek(self.pos + delta)

    # ---------- guardar ----------
    def save_video(self, dest: str, ok: Callable[[dict], None], fail: Callable[[str], None]) -> str:
        """Guarda el clip con lo que vio la IA en `dest`. Devuelve qué pasó: «guardando», «esperando» (la IA todavía
        analiza: se guarda solo cuando termina) o «sin_clip». `ok(info)` / `fail(motivo)` vuelven en el hilo de la
        ventana."""
        if self.path is None:
            return "sin_clip"
        if not self.ai_done:
            if self.ai_error:
                fail(f"la IA no pudo analizar el clip ({self.ai_error})")
                return "fallo"
            self.pending_save = (dest, ok, fail)
            self._update_status()
            return "esperando"
        args = (self.path, dest, list(self.records), list(self.zones), self.alert_text, self.offset, self.exact,
                dict(self.event or {}))
        others = list(self.others)
        self.saving = True
        self._update_status()

        def done(info: dict) -> None:
            self.saving = False
            self._update_status()
            ok(info)

        def failed(exc: Exception) -> None:
            self.saving = False
            self._update_status()
            fail(str(exc))
        self.app.bg.run(lambda: export_video(*args, others=others), done, failed)
        return "guardando"

    # ---------- el ciclo ----------
    def _ensure_poll(self) -> None:
        if self._job is None:
            try:
                self._job = self.root.after(POLL_MS, self._poll)
            except Exception:  # noqa: BLE001 - la ventana se cerró
                self._job = None

    def _poll(self) -> None:
        self._job = None
        changed = self._drain()
        if self.playing and self.reader is not None:
            now = time.monotonic()
            self.pos = min(self.duration, self.pos + (now - self._last))
            self._last = now
            self.reader.want(self.pos)
            if self.pos >= self.duration - 1e-3:
                self.pause()
        got = self.reader.take() if self.reader is not None else None
        if got is not None:
            self.base_t, self.base = got
            changed = True
        if changed:
            self._show()
        self._update_bar()
        busy = self.playing or (self.reader is not None and self.reader.waiting) or (
            self.reader is not None and not self.ai_done and self.ai_error is None)
        if busy and (not self.hidden or self.pending_save is not None):  # (oculta: sigue al volver)
            self._ensure_poll()

    def _drain(self) -> bool:
        changed = fresh = False
        while True:
            try:
                kind, gen, data = self._q.get_nowait()
            except queue.Empty:
                break
            if gen != self._gen:
                continue  # (de una alerta anterior)
            if kind == "rec":
                self.records.append(data)
                self.times.append(float(data.get("t", 0.0)))
                fresh = True
                # (se redibuja solo si cambia lo que se ve: la IA avanza por todo el clip, el cuadro es uno)
                if self.base_t is None or abs(self.times[-1] - self.base_t) <= REC_REACH_S:
                    changed = True
            elif kind == "done":
                self.ai_done = True
                if isinstance(data, dict) and data.get("frames"):
                    self.records = list(data["frames"])
                    self.times = [float(r.get("t", 0.0)) for r in self.records]
                if self.duration <= 0 and isinstance(data, dict) and _num(data.get("duration_s")):
                    # (el archivo no decía cuánto dura: lo que midió la IA)
                    self.duration = float(data["duration_s"])
                    self.offset, self.exact = alert_offset(self.event or {}, self.duration)
                    self.bar.duration, self.bar.alert, self.bar.exact = self.duration, self.offset, self.exact
                if self.event is not None:
                    self._cache[self.key] = {"records": self.records, "duration": self.duration}
                    while len(self._cache) > CACHE:
                        self._cache.popitem(last=False)
                self._update_status()
                changed = True
                if self.pending_save is not None:
                    dest, ok, fail = self.pending_save
                    self.pending_save = None
                    self.save_video(dest, ok, fail)
            elif kind == "error":
                self.ai_error = data
                self._update_status()
                if self.pending_save is not None:
                    _dest, _ok, fail = self.pending_save
                    self.pending_save = None
                    fail(f"la IA no pudo analizar el clip ({data})")
        if changed or fresh:
            self._refine()
            self._check_person()
        return changed

    def _refine(self) -> None:
        """Una alerta sin el segundo exacto: cuando la IA ya analizó ese rato, se corrige con el recuadro."""
        if self.exact or self.refined or self.event is None or self.offset is None:
            return
        upto = self.times[-1] if self.times else 0.0
        if not self.ai_done and upto < self.offset + REFINE_WINDOW:
            return
        self.refined = True
        t = refine_offset(self.records, self.offset, self.event.get("bbox"), self.event.get("frame_size"))
        if t is not None:
            self.offset, self.exact = t, True
            self.bar.alert, self.bar.exact = t, True
            self._update_bar()
            self._update_status()

    def _check_person(self) -> None:
        """¿La IA de esta PC ve a alguien donde la máquina marcó la alerta? Cuando ya pasó por ese momento y no ve a
        nadie, lo dice: el clip puede no mostrar el momento de la alerta (14 dic: un grabador con el reloj corrido)."""
        missing = False
        if self.exact and self.event is not None and self.offset is not None and not self.ai_error:
            pid, looked = alert_person(self.records, self.times, self.offset, self.event)
            upto = self.times[-1] if self.times else 0.0
            missing = looked and pid is None and (self.ai_done or upto >= self.offset + PERSON_WINDOW)
        if missing != self.missing:
            self.missing = missing
            self._update_status()

    def _zoom_box(self) -> tuple | None:
        """Dónde está la persona de la alerta en el cuadro que se ve (en píxeles de ese cuadro), para «Acercar»: la que
        reconoció la IA de esta PC o, cerca del momento, donde la marcó la máquina. None = no hay a quién acercar."""
        if not self.zoom_on.get() or self.base is None or self.base_t is None or self.event is None:
            return None
        moments = [(self.offset, self.event)] if self.offset is not None and self.exact else []
        moments += [(off, m) for off, m, _text in self.others]
        moments = [m for m in moments if -ZOOM_BEFORE <= self.base_t - m[0] <= ZOOM_AFTER]
        if not moments:
            return None
        at, event = min(moments, key=lambda m: abs(self.base_t - m[0]))
        h, w = self.base.shape[:2]
        pid, looked = alert_person(self.records, self.times, at, event)
        if pid is not None:
            rec = rec_at(self.records, self.times, self.base_t) or {}
            k = w / float(rec.get("w") or w)
            return next((tuple(v * k for v in p["box"][:4]) for p in rec.get("people") or [] if p.get("id") == pid),
                        None)
        if looked or abs(self.base_t - at) > 1.0:
            return None
        return _scaled_bbox(event.get("bbox"), event.get("frame_size"), {"w": w, "h": h})

    def _show(self) -> None:
        """Dibuja el cuadro (o la foto) con lo que vio la IA, al tamaño del lugar."""
        if self.base is None:
            return
        img = self.base.copy()
        if self.base_t is not None:  # (la foto ya viene dibujada por la máquina)
            annotate(img, self.base_t, self.records, self.times, self.zones, self.alert_text, self.offset, self.exact,
                     self.event, self.others)
        self.shown = img  # (lo que se ve, antes de ajustarlo al lugar: lo miran las pruebas)
        w, h = max(self.view.winfo_width(), 320), max(self.view.winfo_height(), 180)
        ih, iw = img.shape[:2]
        _k, dw, dh = fit(iw, ih, w - 4, h - 4)
        img = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA if dw < iw else cv2.INTER_LINEAR)
        box = self._zoom_box()
        self.zoomed = box is not None and self.zoom.paste(img, self.base, box, self.base_t)
        ok, ppm = cv2.imencode(".ppm", img)
        if ok:
            self._photo = self.tk.PhotoImage(data=ppm.tobytes())
            self.view.configure(image=self._photo, text="")

    def _update_bar(self) -> None:
        self.bar.pos = self.pos
        self.bar.ai_upto = self.duration if self.ai_done else (self.times[-1] if self.times else 0.0)
        self.bar.draw()
        if self.duration > 0:
            self.time_lbl.configure(text=f"{fmt_t(self.pos)} / {fmt_t(self.duration)}")

    def _update_status(self) -> None:
        if self.ai_error:
            text = f"Sin la IA: {self.ai_error}. Se ve el video solo."
        elif self.ai_done:
            text = "Con la IA de esta PC."
        else:
            text = "Analizando con la IA de esta PC…"
        if self.offset is not None and self.others:
            text += f"  ·  {1 + len(self.others)} alertas en este video."
        elif self.offset is not None:
            text += f"  ·  La alerta, en el {fmt_t(self.offset)}" + ("" if self.exact else " (aproximado)") + "."
        if self.pending_save is not None:
            text += "  ·  El video con la IA se guarda cuando termine de analizar."
        elif self.saving:
            text += "  ·  Guardando el video con la IA…"
        if self.missing:  # (primero: el renglón puede cortarse)
            text = MISSING_NOTE + "  ·  " + text
        self.status.configure(text=text, style="Aviso.TLabel" if self.missing else "Suave.TLabel")
