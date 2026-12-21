"""Mide el detector de violencia y acoso (core/agresion.py) con videos grabados: cuántas escenas avisa, cuántas se pierde
y cuántas falsas alarmas da. Corre lo mismo que una máquina de análisis (detector de personas, seguimiento, postura y
las reglas de agresiones y caídas), a los cuadros por segundo que se le pidan, sin mandar nada a ningún lado.

    python -m tools.probar_violencia CARPETA_O_VIDEOS… [--planilla marcas.csv] [--fps 5] [--videos SALIDA]
                                                        [--ajuste clave=valor …] [--caras]

La planilla (CSV con «;» o «,», con encabezado) dice qué pasa en cada video:

    archivo;inicio;fin;que
    toma01.mp4;0:04;0:09;agarre
    toma02.mp4;0:02;0:03;golpe
    toma03.mp4;;;normal

`que` = agarre, golpe, empujon, caida, intimidacion (tiene que avisar) o normal (no tiene que avisar nada). Un video que no está en la
planilla cuenta como normal. Una alerta acierta si cae entre 2 s antes del inicio y 6 s después del fin de una escena
de su video; si no, es una falsa alarma. `--ajuste` prueba otros umbrales (los de `AggressionConfig`, por ejemplo
`--ajuste grab_seconds=1.0 strike_speed=3.5`). `--videos` guarda cada video con lo que vio la IA dibujado; con
`--caras`, con las caras tapadas como en las cámaras del plan «Prevenir acoso» (identidad reservada): sirve para ver
qué caras se le escapan al filtro.

Los videos de las pruebas actuadas no van al repositorio (es público): quedan en la PC de quien los grabó.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".asf", ".ts"}
BEFORE_S, AFTER_S = 2.0, 6.0  # una alerta «ve» la escena si cae en [inicio − 2 s, fin + 6 s]
KINDS_OK = ("agarre", "golpe", "empujon", "caida", "intimidacion")


@dataclass
class Scene:
    start: float
    end: float
    what: str
    seen_by: list = field(default_factory=list)


def clock(text: str) -> float | None:
    """«1:05», «65», «65,5» o «0:01:05» → segundos (None si está vacío)."""
    text = (text or "").strip().replace(",", ".")
    if not text:
        return None
    parts = [float(p) for p in text.split(":")]
    out = 0.0
    for p in parts:
        out = out * 60 + p
    return out


def read_sheet(path: Path) -> dict[str, list[Scene]]:
    raw = path.read_text(encoding="utf-8-sig")
    dialect = ";" if raw.count(";") >= raw.count(",") else ","
    out: dict[str, list[Scene]] = {}
    for row in csv.DictReader(raw.splitlines(), delimiter=dialect):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        name, what = Path(row.get("archivo", "")).name, row.get("que", "").lower() or "normal"
        if not name:
            continue
        what = {"empujón": "empujon", "caída": "caida", "golpes": "golpe", "intimidación": "intimidacion"}.get(what, what)
        if what not in KINDS_OK + ("normal",):
            raise SystemExit(f"{path.name}: «{what}» no es agarre, golpe, empujon, caida, intimidacion ni normal "
                             f"({name})")
        scenes = out.setdefault(name, [])
        if what != "normal":
            start, end = clock(row.get("inicio", "")), clock(row.get("fin", ""))
            if start is None:
                raise SystemExit(f"{path.name}: falta el inicio de «{what}» en {name}")
            scenes.append(Scene(start, end if end is not None else start, what))
    return out


def videos_of(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(x for x in p.rglob("*") if x.suffix.lower() in VIDEO_EXT)
        elif p.suffix.lower() in VIDEO_EXT:
            out.append(p)
    return out


def analyze(path: Path, cfg, fps: float, det, pose, save: Path | None, faces: bool = False) -> tuple[list[dict], float]:
    """Las alertas del video: [{t, type, kind, description}] y su duración. `faces`: el video guardado va con las
    caras tapadas, como lo guarda la máquina de una cámara de identidad reservada."""
    import cv2

    from core.analyzer import Analyzer, annotate
    from core.imagen import pixel_aspect, square_pixels

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("no se pudo abrir (exportalo a MP4)")
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not 1 <= native <= 120:
        native = 25.0
    sar = pixel_aspect(cap)
    an = Analyzer({"zones": [], "rules": {"enabled_rules": []}, "agresion": cfg.to_dict(), "privacy": bool(faces)},
                  det, pose=pose)
    out, writer, n, next_t, t = [], None, 0, 0.0, 0.0
    hit_until, last_hit = -1.0, None
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = n / native
        n += 1
        if t + 1e-6 < next_t:
            continue
        next_t += 1.0 / fps
        ok, frame = cap.retrieve()
        if not ok:
            break
        if sar:
            frame = square_pixels(frame, sar, shrink=True)
        found = an.process(frame, t)
        for f in found:
            out.append({"t": round(t, 2), "type": f.type, "description": f.description})
            hit_until, last_hit = t + 3.0, f
        if save is not None:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            img = annotate(an.public(frame), an.zones, an.last_tracks)  # (con --caras, la copia ya tapada)
            for pid, info in an.engine.progress(t).items():
                tr = next((x for x in an.last_tracks if x.id == pid), None)
                if tr is None:
                    continue
                y = int(tr.bbox[1]) + 18
                for text, over in info.get("aggr") or ():
                    cv2.putText(img, text, (int(tr.bbox[0]), y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 0, 255) if over else (0, 165, 255), 2)
                    y += 18
            if t <= hit_until and last_hit is not None:
                plain = unicodedata.normalize("NFKD", last_hit.description).encode("ascii", "ignore").decode()
                cv2.putText(img, "ALERTA: " + plain[:80],
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            writer.write(img)
    cap.release()
    if writer is not None:
        writer.release()
    return out, t


def kind_of(alert: dict) -> str:
    """De qué clase es la alerta (agarre, golpe, empujon, caida, intimidacion), por su descripción."""
    if alert["type"] in ("caida", "intimidacion"):
        return alert["type"]
    d = alert["description"].lower()
    return "golpe" if "golpe" in d else "empujon" if "empuj" in d else "agarre"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("videos", nargs="+", help="videos o carpetas con videos")
    ap.add_argument("--planilla", type=Path, help="CSV con archivo;inicio;fin;que")
    ap.add_argument("--fps", type=float, default=5.0, help="cuadros por segundo que se analizan (como la máquina: 5)")
    ap.add_argument("--videos", dest="save", type=Path, help="carpeta donde guardar los videos con lo que vio la IA")
    ap.add_argument("--ajuste", nargs="*", default=[], help="umbrales distintos: clave=valor (AggressionConfig)")
    ap.add_argument("--json", type=Path, help="guardar el resultado detallado en un .json")
    ap.add_argument("--caras", action="store_true",
                    help="los videos guardados van con las caras tapadas (como en «Prevenir acoso»)")
    a = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.agresion import KINDS, AggressionConfig
    from core.detectors import build_detector
    from core.pose import build_pose

    base = AggressionConfig(enabled=KINDS).to_dict()  # todo: lo de «Violencia y acoso» y la intimidación
    for kv in a.ajuste:
        k, _, v = kv.partition("=")
        base[k.strip()] = float(v)
    cfg = AggressionConfig.from_dict(base, strict=True)
    root = Path(__file__).resolve().parent.parent / "models"
    det = build_detector("yolo", root / "personas.onnx")
    pose = build_pose(root / "postura.onnx")
    if pose is None:
        raise SystemExit("No se pudo cargar el modelo de postura (models/postura.onnx)")
    sheet = read_sheet(a.planilla) if a.planilla else {}
    files = videos_of(a.videos)
    if not files:
        raise SystemExit("No encontré videos")
    if a.save:
        a.save.mkdir(parents=True, exist_ok=True)

    results, total_s = [], 0.0
    scenes_all, false_alarms = [], []
    for path in files:
        try:
            alerts, dur = analyze(path, cfg, a.fps, det, pose, a.save / f"{path.stem}_IA.mp4" if a.save else None,
                                  faces=a.caras)
        except RuntimeError as exc:
            print(f"✘ {path.name}: {exc}")
            continue
        total_s += dur
        scenes = sheet.get(path.name, [])
        for al in alerts:
            match = [s for s in scenes if s.start - BEFORE_S <= al["t"] <= s.end + AFTER_S]
            for s in match:
                s.seen_by.append(al)
            if not match:
                false_alarms.append((path.name, al))
        scenes_all += [(path.name, s) for s in scenes]
        results.append({"video": path.name, "duration_s": round(dur, 1), "alerts": alerts,
                        "scenes": [{"start": s.start, "end": s.end, "what": s.what, "seen": bool(s.seen_by)}
                                   for s in scenes]})
        marks = ", ".join(f"{s.what} {s.start:g}s {'✔' if s.seen_by else '✘'}" for s in scenes) or "normal"
        said = ", ".join(f"{kind_of(x)} {x['t']:g}s" for x in alerts) or "nada"
        print(f"{path.name}  ({dur:.0f} s)  pasa: {marks}  · avisó: {said}")

    print()
    if scenes_all:
        for what in KINDS_OK:
            sc = [s for _, s in scenes_all if s.what == what]
            if sc:
                seen = sum(1 for s in sc if s.seen_by)
                print(f"{what:12s}: avisó {seen} de {len(sc)} ({100 * seen / len(sc):.0f} %)")
        seen = sum(1 for _, s in scenes_all if s.seen_by)
        print(f"en total: avisó {seen} de {len(scenes_all)} escenas ({100 * seen / len(scenes_all):.0f} %)")
    hours = total_s / 3600
    rate = f" ({len(false_alarms) / hours:.1f} por hora de video)" if hours > 0 else ""
    print(f"falsas alarmas: {len(false_alarms)} en {total_s / 60:.1f} min de video{rate}")
    for name, al in false_alarms[:30]:
        print(f"   {name} {al['t']:g}s: {al['description']}")
    if a.json:
        a.json.write_text(json.dumps({"config": cfg.to_dict(), "fps": a.fps, "videos": results}, ensure_ascii=False,
                                     indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
