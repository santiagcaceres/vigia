"""Análisis de una cámara: detección -> seguimiento -> reglas -> hallazgos con foto y clip.

Lo usan el agente (video en vivo) y el servidor (videos importados para entrenar).
"""

from __future__ import annotations

import logging
import os
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from . import caras
from .detectors import Detector
from .geometry import line_arrow
from .gestos import MANO_BOLSA, MANO_BOLSILLO, MANO_ROPA
from .hurto_ia import OnlineTheftDetector, frame_record
from .pose import BAG_CLASSES, detect_with_bags, look
from .pose import draw as draw_pose
from .rules import AGRESION, CAIDA, HURTO_IA, INTIMIDACION, SEVERITY, RuleEngine, RuleEvent, Zone, parse_config
from .scorer import Scorer
from .tracker import CentroidTracker, Track

log = logging.getLogger("vigia.analyzer")

ZONE_COLORS = {"shelf": (0, 200, 255), "checkout": (0, 200, 0), "exit": (255, 150, 0), "restricted": (0, 0, 255),
               "entrance": (255, 0, 200), "pump": (0, 120, 255), "shop": (200, 200, 0), "staff": (140, 140, 140),
               "aisle": (255, 255, 120), "table": (40, 110, 200)}
ASCII_LABELS = {"salida_sin_pago": "SALIDA SIN PAGO", "merodeo": "MERODEO",
                "zona_restringida": "ZONA RESTRINGIDA", "fuera_de_horario": "FUERA DE HORARIO",
                MANO_BOLSILLO: "POSIBLE OCULTAMIENTO: MANO AL BOLSILLO", MANO_ROPA: "POSIBLE OCULTAMIENTO: MANO EN LA ROPA",
                MANO_BOLSA: "POSIBLE OCULTAMIENTO: MANO EN LA BOLSA",
                HURTO_IA: "POSIBLE HURTO (IA DE MOVIMIENTOS)",
                AGRESION: "POSIBLE VIOLENCIA O ACOSO", CAIDA: "PERSONA EN EL PISO",
                INTIMIDACION: "POSIBLE INTIMIDACION"}


@dataclass
class Finding:
    uuid: str
    type: str
    severity: str
    zone: str | None
    description: str
    track_id: int
    ts: float  # segundos desde el inicio del stream o del video
    wall_time: datetime | None
    bbox: tuple[float, float, float, float]
    frame_size: tuple[int, int]
    features: dict[str, float]
    score: float | None
    alert: bool
    snapshot_jpg: bytes
    # la alerta dueña del clip en el que cae esta (`merge_clips`: el mismo video): el servidor las muestra como una
    clip_of: str | None = None

    def meta(self) -> dict:
        return {
            "uuid": self.uuid, "type": self.type, "severity": self.severity, "zone": self.zone,
            "description": self.description, "track_id": self.track_id, "video_ts": round(self.ts, 3),
            "occurred_at": self.wall_time.isoformat() if self.wall_time else None,
            "bbox": [round(v, 1) for v in self.bbox], "frame_size": list(self.frame_size),
            "features": self.features, "score": self.score, "alert": self.alert,
            **({"clip_of": self.clip_of} if self.clip_of else {}),
        }


@dataclass
class _PendingClip:
    uuid: str
    frames: list[tuple[float, bytes]]  # (ts, JPEG)
    start_ts: float
    end_ts: float
    track_ids: set[int]  # el clip sigue mientras se vea a alguna de estas personas
    max_end_ts: float
    also: list[str] = field(default_factory=list)  # otras alertas que caen en este mismo clip (`merge_clips`)


@dataclass
class ClipReady:
    """Clip listo: cuadros JPEG (ts, bytes) y el tramo que cubre, en segundos del stream. `also`: las otras alertas de
    la misma cámara que caen adentro de este clip (`Analyzer(merge_clips=True)`): llevan el mismo video, cada una con
    su segundo."""
    uuid: str
    frames: list[tuple[float, bytes]] = field(repr=False)
    start_ts: float = 0.0
    end_ts: float = 0.0
    also: list[str] = field(default_factory=list)

    def decoded(self):
        """Cuadros decodificados de a uno (para no tener 3 minutos de video en memoria)."""
        for ts, jpg in self.frames:
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                yield ts, img


def draw_entry_line(img: np.ndarray, a, b, color, thick: int = 1) -> None:
    """La entrada marcada como una línea (`a` y `b` de 0 a 1), con su flecha hacia adentro, sobre `img`."""
    h, w = img.shape[:2]
    pa, pb = (int(a[0] * w), int(a[1] * h)), (int(b[0] * w), int(b[1] * h))
    length = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
    start, tip = line_arrow(a, b, w, h, min(max(0.3 * length, 18 * thick), 40 * thick))
    start, tip = (int(start[0]), int(start[1])), (int(tip[0]), int(tip[1]))
    for col, extra in (((0, 0, 0), 2), (color, 0)):  # (con borde negro: se ve sobre un piso claro)
        cv2.line(img, pa, pb, col, 3 * thick + extra, cv2.LINE_AA)
        cv2.arrowedLine(img, start, tip, col, 2 * thick + extra, cv2.LINE_AA, tipLength=0.45)


def line_label_at(z: Zone, w: int, h: int, thick: int = 1) -> tuple[int, int]:
    """Dónde va el nombre de una línea de entrada: arriba de su punta izquierda (o abajo, si está pegada al borde de
    arriba), para no tapar la flecha."""
    x = int(min(p[0] for p in z.polygon) * w) + 4
    y = int(min(p[1] for p in z.polygon) * h) - 8 * thick
    if y < 14 * thick:
        y = int(max(p[1] for p in z.polygon) * h) + 20 * thick
    return x, y


def annotate(frame: np.ndarray, zones: list[Zone], tracks: list[Track], event: RuleEvent | None = None) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    overlay = img.copy()
    polys = []
    for z in zones:
        pts = np.array([[int(x * w), int(y * h)] for x, y in z.polygon], np.int32)
        polys.append((z, pts))
        if not z.line:
            cv2.fillPoly(overlay, [pts], ZONE_COLORS.get(z.type, (200, 200, 200)))
    img = cv2.addWeighted(overlay, 0.18, img, 0.82, 0)
    thick = max(1, w // 640)
    for z, pts in polys:
        color = ZONE_COLORS.get(z.type, (200, 200, 200))
        if z.line:  # la entrada: una línea con la flecha hacia adentro
            draw_entry_line(img, z.polygon[0], z.polygon[1], color, thick)
            at = line_label_at(z, w, h, thick)
            cv2.putText(img, z.name, at, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * thick, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(img, z.name, at, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * thick, color, thick, cv2.LINE_AA)
            continue
        cv2.polylines(img, [pts], True, color, 2 * thick)
        cv2.putText(img, z.name, (int(pts[:, 0].min()) + 4, int(pts[:, 1].min()) + 16 * thick),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * thick, color, thick, cv2.LINE_AA)
    for t in tracks:
        if not t.visible:
            continue
        # (en una agresión, también la otra persona)
        hot = event is not None and (t.id == event.track_id or t.id in getattr(event, "others", ()))
        color = (0, 0, 255) if hot else ((255, 200, 0) if t.label == "vehiculo" else (0, 255, 0))
        x1, y1, x2, y2 = (int(v) for v in t.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, (3 if hot else 2) * thick)
        if getattr(t, "kpts", None) is not None:
            draw_pose(img, t.kpts, (0, 220, 255) if not hot else (0, 140, 255))
        cv2.putText(img, f"#{t.id}", (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * thick, color,
                    thick, cv2.LINE_AA)
    if event is not None:
        bar = 26 * thick
        cv2.rectangle(img, (0, 0), (w, bar), (0, 0, 160), -1)
        cv2.putText(img, ASCII_LABELS.get(event.type, event.type), (8, int(bar * 0.7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * thick, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def theft_detector(spec, zones) -> OnlineTheftDetector | None:
    """La IA de movimientos de hurto de una cámara (`analysis["ia_hurto"]`, core/hurto_ia.py), o None si no hay modelo
    o no sirve para esta versión (otra versión de los rasgos, algo roto): sin ella todo sigue como siempre."""
    if not isinstance(spec, dict):
        return None
    try:
        det = OnlineTheftDetector(spec, zones)
    except Exception:  # noqa: BLE001 - un modelo raro no puede frenar el análisis de la cámara
        return None
    return det if det.ok else None


def theft_events(detector: OnlineTheftDetector, ts: float, frame_size: tuple[int, int], tracks: list[Track],
                 objects: list, zones: list[Zone], base: dict[int, dict]) -> list[RuleEvent]:
    """Un cuadro ya analizado (seguimiento con la postura en `kpts` y los bolsos en `objects`) por la IA de movimientos
    de hurto: cada aviso, un evento `hurto_ia` como los de las reglas (mismo camino de filtro, foto y clip). `base`: las
    medidas de cada persona (RuleEngine.current_features), para el filtro de alertas; se suman los rasgos de la ventana
    y `ia_score`."""
    rec = frame_record(ts, frame_size, tracks, objects)
    hits = detector.update(ts, rec["people"], rec["bags"], frame_size)
    if not hits:
        return []
    w, h = frame_size
    by_id = {t.id: t for t in tracks}
    out = []
    for hit in hits:
        t = by_id.get(hit["track_id"])
        if t is None:
            continue
        fx, fy = (t.bbox[0] + t.bbox[2]) / 2, t.bbox[3]
        here = [z for z in zones if z.contains(fx / w, fy / h)] if w and h else []
        here.sort(key=lambda z: z.type != "shelf")  # frente a una góndola, primero
        score = float(hit["score"])
        feats = {**base.get(t.id, {}), **{k: round(float(v), 4) for k, v in (hit.get("features") or {}).items()},
                 "ia_score": round(score, 4)}
        desc = (f"Persona #{t.id}: posible hurto según la IA de movimientos (se movió como en los hurtos marcados; "
                f"puntaje {score:.2f})".replace(".", ","))
        out.append(RuleEvent(HURTO_IA, SEVERITY[HURTO_IA], t.id, here[0].name if here else None, desc, ts, t.bbox,
                             feats, t.first_ts))
    return out


def clip_interpolation(width: int, target: int) -> int:
    """Cómo se achica cada cuadro que se guarda para el clip. De fábrica (desde el 1 dic, probado en producción el 30
    nov: ~25-30 % menos procesador al analizar una cámara con gente y los clips se ven bien), «lineal» si se achica a
    lo sumo a la mitad (de 960 a 640: 0,7 ms en vez de 2,8 por cuadro; la imagen difiere menos de lo que ya cambia al
    pasarla a JPEG); achicando más, por área (lineal haría dientes). `VIGIA_CLIP_ACHIQUE=area` vuelve a «por área»
    siempre (lo más fiel)."""
    if os.environ.get("VIGIA_CLIP_ACHIQUE", "").strip().lower() in ("area", "área", "calidad"):
        return cv2.INTER_AREA
    return cv2.INTER_LINEAR if width <= 2 * target else cv2.INTER_AREA


class Analyzer:
    """Detecta, sigue, aplica reglas y arma los clips.

    El clip de una alerta arranca unos segundos antes de que apareciera la persona (`clip_pre` como mínimo) y sigue
    mientras se la vea, hasta `clip_post` después de que se fue, con tope `clip_max`. Las máquinas reciben del
    servidor `clip_max` = `clip_pre` + `clip_post` (10 + 6 s desde el 8 dic): el clip queda fijo, de `clip_pre` antes
    a `clip_post` después de la alerta. El buffer guarda los cuadros ya comprimidos en JPEG (640 px, ~40 KB) hasta
    `clip_max` atrás (con 3 minutos, ≈ 36 MB a 5 fps).

    Con la IA de movimientos de hurto (`config["ia_hurto"]`, core/hurto_ia.py) y la postura cargada, mira la postura de
    todas las personas (aunque la cámara no tenga gestos) y cada aviso de la IA es un hallazgo `hurto_ia`. Sin modelo,
    con uno roto o de otra versión, o en «solo métricas», todo queda como siempre.

    **Identidad reservada** (`config["privacy"]`, plan «Prevenir acoso», core/caras.py): cada cuadro analizado se copia
    con las caras tapadas y de ahí en más se usa solo esa copia (`shown`): el buffer del clip, la foto de la alerta y
    lo que pide `public()` (la imagen de la cámara, el vivo). Un cuadro que no pasó por el detector no se guarda nunca:
    en los ratos quietos (`idle`) se repite el último ya tapado. Para tapar, el detector se pide con menos confianza
    que para analizar (`caras.BLUR_CONF`); el seguimiento y las reglas siguen con la de la cámara.
    """

    def __init__(self, config: dict, detector: Detector, scorer: Scorer | None = None,
                 clip_pre: float = 6.0, clip_post: float = 6.0, clip_width: int = 640, clip_max: float = 180.0,
                 lead_seconds: float = 3.0, clips: bool = True, pose=None, merge_clips: bool = False):
        self.zones, rule_cfg = parse_config(config)
        self.clips = clips  # False = solo métricas: sin buffer de cuadros (no comprime JPEG ni gasta memoria)
        # una alerta que cae adentro de un clip que ya está abierto en esta cámara usa ese mismo clip (30 nov: en una
        # caja de Mayorista, ~50 alertas por hora, casi todas de las mismas personas; cada una bajaba del grabador el
        # mismo tramo y lo volvía a comprimir: era lo que más procesador gastaba la máquina)
        self.merge_clips = merge_clips
        self.detector = detector
        self.pose = pose  # core/pose.PoseEstimator: postura para los gestos (None = sin gestos)
        self.tracker = CentroidTracker()
        self.engine = RuleEngine(self.zones, rule_cfg)
        self.scorer = scorer
        self.clip_pre = clip_pre
        self.clip_post = clip_post
        self.clip_width = clip_width
        self.clip_max = max(clip_max, clip_pre + clip_post)
        self.lead_seconds = lead_seconds
        self.frames = 0
        self._buffer: deque[tuple[float, bytes]] = deque()
        self._pending: list[_PendingClip] = []
        self._ready: list[ClipReady] = []
        self.last_tracks: list[Track] = []
        # identidad reservada: el filtro de caras (None = la cámara no lo lleva), la última imagen ya tapada (entera)
        # y su versión chica en JPEG (la que se repite en los ratos quietos)
        self.faces: caras.FaceFilter | None = None
        self.shown: np.ndarray | None = None
        self._shown_small: bytes | None = None
        self.set_privacy(bool(config.get("privacy")) if isinstance(config, dict) else False)
        self.theft: OnlineTheftDetector | None = None  # la IA de movimientos de hurto (None = apagada)
        self._theft_spec = None
        self._zones_seen = None
        self.set_theft((config or {}).get("ia_hurto") if isinstance(config, dict) else None)

    @property
    def gestures(self) -> bool:
        """Se buscan gestos: hay modelo de postura y la cámara los tiene activados."""
        return self.pose is not None and self.engine.gestures is not None and self.clips

    @property
    def aggression(self) -> bool:
        """Se buscan agresiones y caídas (plan «Violencia y acoso»): hay postura y la cámara las tiene prendidas."""
        return self.pose is not None and self.engine.aggression is not None and self.clips

    @property
    def theft_ai(self) -> bool:
        """La IA de movimientos de hurto está mirando: hay modelo que sirve, postura y no es «solo métricas»."""
        return self.pose is not None and self.theft is not None and self.clips

    @property
    def wants_pose(self) -> bool:
        """Hace falta la postura (gestos, agresiones o IA de hurtos con modelo), esté cargada o no."""
        return self.clips and (self.engine.gestures is not None or self.engine.aggression is not None
                               or self.theft is not None)

    def set_theft(self, spec) -> bool:
        """Prende, cambia o apaga la IA de movimientos de hurto en caliente (sin reconectar). El mismo modelo de antes
        sigue con lo que venía midiendo de cada persona (solo toma las zonas de ahora). Devuelve si quedó prendida
        (con un modelo que sirve; mirar también necesita la postura)."""
        if not isinstance(spec, dict):
            spec = None
        if spec is not None and self.theft is not None and spec == self._theft_spec:
            self._theft_zones()
            return True
        self._theft_spec = spec
        self.theft = theft_detector(spec, self.zones) if spec is not None else None
        self._zones_seen = self.zones
        return self.theft is not None

    def _theft_zones(self) -> None:
        """Las zonas de la IA de hurtos, si cambiaron (se cambian en caliente: `zones` se reemplaza entero)."""
        if self.theft is not None and self._zones_seen is not self.zones:
            self.theft.zones = self.zones
            self._zones_seen = self.zones

    # ----- identidad reservada -----
    @property
    def private(self) -> bool:
        """La cámara lleva el filtro de caras: nada de ella se guarda ni sale sin tapar."""
        return self.faces is not None

    def set_privacy(self, on: bool) -> bool:
        """Prende o apaga el filtro de caras (en caliente). Al prenderlo se tira lo guardado hasta ahí (el buffer y
        los clips abiertos tienen cuadros sin tapar). Devuelve si quedó prendido."""
        if on and self.faces is None:
            self.faces = caras.FaceFilter(keep_s=caras.MACHINE_KEEP_S)
            self.shown = self._shown_small = None
            if getattr(self, "_buffer", None) is not None:
                self._buffer.clear()
                self._pending = []
        elif not on:
            self.faces = None
            self.shown = self._shown_small = None
        return self.faces is not None

    def public(self, frame: np.ndarray | None = None) -> np.ndarray | None:
        """La imagen que puede salir de la máquina (la de la cámara, el vivo, la ventana): `frame` tal cual, salvo en
        una cámara de identidad reservada, donde es siempre la última ya tapada (None si todavía no hay ninguna)."""
        return self.shown if self.faces is not None else frame

    def _detect(self, frame: np.ndarray, posture: bool) -> tuple[list, list, list]:
        """Lo del detector: (lo que va al seguimiento, bolsos, todas las personas a tapar). Con identidad reservada
        las personas se piden con menos confianza y al seguimiento van solo las de la confianza de la cámara (es lo
        mismo que habría dado el detector con esa confianza: las de más puntaje no dependen de las demás)."""
        det = self.detector
        if self.faces is None or not getattr(det, "tunable", False):
            dets, objects = detect_with_bags(det, frame, posture)
            return dets, objects, dets
        own = float(getattr(det, "conf", 0.35))
        low = min(own, caras.BLUR_CONF)
        if posture and hasattr(det, "detect_also"):
            found, objects = det.detect_also(frame, BAG_CLASSES, 0.3, person_conf=low)
        else:
            found, objects = det.detect(frame, conf=low), []
        return [d for d in found if d.label != "persona" or d.conf >= own], objects, found

    def _censor(self, frame: np.ndarray, everyone: list, tracks: list[Track], ts: float) -> np.ndarray:
        """La copia de `frame` con las caras tapadas (queda en `shown`). Si el filtro falla, toda la imagen
        irreconocible: nunca sigue un cuadro sin tapar."""
        try:
            out, _n = self.faces.apply(frame, caras.people_of(everyone, tracks), ts)
        except Exception:  # noqa: BLE001
            log.exception("El filtro de caras falló en este cuadro: sale toda la imagen tapada")
            out = caras.hide_all(frame)
        self.shown = out
        return out

    def process(self, frame: np.ndarray, ts: float, wall: datetime | None = None) -> list[Finding]:
        h, w = frame.shape[:2]
        theft = self.theft_ai
        posture = self.gestures or theft or self.aggression
        dets, objects, everyone = self._detect(frame, posture)
        tracks = self.tracker.update(dets, ts, frame)
        self.last_tracks = tracks
        if not self.clips:  # solo métricas: no hay alertas ni clips
            if self.faces is not None:
                self._censor(frame, everyone, tracks, ts)
            self.frames += 1
            return []
        if posture:  # (la IA de hurtos mira a las personas del alto mínimo de los gestos, aunque no haya gestos)
            look(self.pose, frame, tracks, self.engine.cfg.pose_min_height(h))
        else:  # sin gestos (o recién apagados) no queda un esqueleto viejo dibujado
            for t in tracks:
                t.kpts = None
        if self.faces is not None:  # identidad reservada: desde acá, solo la copia con las caras tapadas
            frame = self._censor(frame, everyone, tracks, ts)
        jpg_small = self._small_jpg(frame)
        if self.faces is not None:
            self._shown_small = jpg_small
        self._remember(ts, jpg_small)
        visible_ids = {t.id for t in tracks if t.visible}
        still = []
        for p in self._pending:
            back = bool(p.frames) and ts < p.frames[-1][0]  # el reloj volvió atrás: el clip se cierra como está
            if not back and p.track_ids & visible_ids and ts + self.clip_post <= p.max_end_ts:
                p.end_ts = ts + self.clip_post  # la persona sigue ahí: el clip sigue
            if not back and ts <= p.end_ts:
                p.frames.append((ts, jpg_small))
                still.append(p)
            else:
                self._ready.append(self._ready_of(p, p.frames[-1][0] if p.frames else ts))
        self._pending = still

        events = self.engine.update(tracks, ts, (w, h), wall, objects)
        if theft:
            self._theft_zones()
            try:
                events += theft_events(self.theft, ts, (w, h), tracks, objects, self.zones,
                                       self.engine.current_features(tracks, ts, (w, h), wall))
            except Exception:  # noqa: BLE001 - la IA de hurtos no puede frenar las reglas, los gestos ni los clips
                log.exception("La IA de movimientos de hurto falló en este cuadro; sigue lo demás")
        findings = []
        for ev in events:
            score = self.scorer.score(ev.type, ev.features) if self.scorer else None
            alert = self.scorer.is_alert(score) if self.scorer and score is not None else True
            ok, jpg = cv2.imencode(".jpg", annotate(frame, self.zones, tracks, ev), [cv2.IMWRITE_JPEG_QUALITY, 85])
            f = Finding(uuid.uuid4().hex, ev.type, ev.severity, ev.zone, ev.description, ev.track_id, ts, wall,
                        ev.bbox, (w, h), ev.features, None if score is None else round(score, 4), alert,
                        jpg.tobytes() if ok else b"")
            # desde que la persona apareció (con un margen), nunca menos que clip_pre ni más que el tope
            back = max(self.clip_pre, ts - ev.track_start_ts + self.lead_seconds)
            start = ts - min(back, self.clip_max - self.clip_post)
            host = self._host_clip(start, ts) if self.merge_clips else None
            if host is not None:  # cae adentro de un clip abierto: el mismo video, y sigue mientras se la vea
                host.also.append(f.uuid)
                f.clip_of = host.uuid
                host.track_ids.update((ev.track_id, *ev.others))
                host.end_ts = max(host.end_ts, ts + self.clip_post)
            else:  # (en una agresión, el clip sigue mientras se vea a cualquiera de las dos personas)
                self._pending.append(_PendingClip(f.uuid, [fr for fr in self._buffer if fr[0] >= start], start,
                                                  ts + self.clip_post, {ev.track_id, *ev.others},
                                                  start + self.clip_max))
            findings.append(f)
        self.frames += 1
        return findings

    @property
    def busy(self) -> bool:
        """Se ve a alguien (aunque esté quieto) o hay un clip abierto: no saltear cuadros."""
        return bool(self.tracker.seeing or self._pending)

    def idle(self, frame: np.ndarray, ts: float) -> None:
        """Cuadro sin movimiento y sin nadie: no se detecta. Solo se guarda 1 por segundo en el buffer
        para que el clip tenga los segundos de antes de que apareciera la persona."""
        if not self.clips or (self._buffer and ts - self._buffer[-1][0] < 1.0):
            return
        if self.faces is not None:
            # identidad reservada: este cuadro no pasó por el detector, así que no se guarda; va de nuevo el último
            # ya tapado (la escena está quieta y vacía: es la misma imagen)
            if self._shown_small is not None:
                self._remember(ts, self._shown_small)
            return
        self._remember(ts, self._small_jpg(frame))

    def _remember(self, ts: float, jpg: bytes) -> None:
        if self._buffer and ts < self._buffer[-1][0]:  # el reloj volvió atrás: lo guardado ya no se puede recortar
            self._buffer.clear()
        self._buffer.append((ts, jpg))
        while self._buffer and ts - self._buffer[0][0] > self.clip_max:
            self._buffer.popleft()

    # una alerta usa un clip abierto si ese clip ya arranca a lo sumo esto después de lo que ella pide (así tiene sus
    # segundos de antes) y le alcanza el tope para sus segundos de después
    MERGE_SLACK_S = 2.0

    def _host_clip(self, start: float, ts: float) -> _PendingClip | None:
        """El clip abierto que cubre lo que pide una alerta nueva (desde `start`, hasta `clip_post` después de `ts`)."""
        for p in self._pending:
            if p.start_ts <= start + self.MERGE_SLACK_S and ts + self.clip_post <= p.max_end_ts:
                return p
        return None

    @staticmethod
    def _ready_of(p: _PendingClip, end_ts: float) -> ClipReady:
        return ClipReady(p.uuid, p.frames, p.start_ts, end_ts, list(p.also))

    def take_ready_clips(self) -> list[ClipReady]:
        ready, self._ready = self._ready, []
        return ready

    def flush(self) -> list[ClipReady]:
        """Al terminar el video: entrega también los clips que no llegaron a completarse."""
        self._ready += [self._ready_of(p, p.frames[-1][0] if p.frames else p.start_ts) for p in self._pending]
        self._pending = []
        return self.take_ready_clips()

    def _small_jpg(self, frame: np.ndarray) -> bytes:
        ok, jpg = cv2.imencode(".jpg", self._small(frame), [cv2.IMWRITE_JPEG_QUALITY, 70])
        return jpg.tobytes() if ok else b""

    def _small(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w <= self.clip_width:
            return frame.copy()
        return cv2.resize(frame, (self.clip_width, int(h * self.clip_width / w)),
                          interpolation=clip_interpolation(w, self.clip_width))
