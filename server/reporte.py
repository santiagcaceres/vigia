"""Reporte de métricas de un cliente en PDF (web y app de escritorio: el mismo archivo para los dos).

Lo arma `metrics_pdf` con lo que ya calcula el servidor (cubos horarios de `camera_metrics` sumados por día, hora,
cámara y zona) y las alertas del período. Con fpdf2 (puro Python, sin navegador): letras base de PDF, así que los
textos se pasan a latin-1 (`latin`). Colores de la marca, como la app.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from fpdf import FPDF

from core.metrics import WAIT_MIN_SECONDS, new_table, post_stats, table_stats, wait_stats, _merge_stats
from core.paradas import STOP_MIN_SECONDS, pump_stats

MARCA = (1, 27, 93)  # azul del logo (#011b5d)
SUAVE = (102, 112, 133)
TEXTO = (29, 36, 51)
BORDE = (216, 222, 233)
FONDO = (243, 245, 249)
CELESTE = (61, 107, 214)
LOGO = Path(__file__).with_name("logo.png")  # el ojo en blanco (sobre la franja azul)
PLAN_NAMES = {"hurto": "Detección de hurtos", "comercio": "Métricas de comercio", "estacion": "Estación de servicio",
              "empleados": "Seguimiento de empleados", "gastronomia": "Gastronomía", "objetos": "Conteo de objetos",
              "violencia": "Violencia y acoso", "acoso": "Prevenir acoso"}
ZONE_NAMES = {"shelf": "Góndola", "aisle": "Pasillo", "checkout": "Caja", "exit": "Salida", "restricted": "Restringida",
              "entrance": "Entrada", "pump": "Surtidor", "shop": "Tienda", "staff": "Personal", "table": "Mesa"}
LABELS = {"hurto": "Confirmadas como hurto", "sospechoso": "Sospechosas", "normal": "Normales",
          "falso_positivo": "Falsas alarmas", "sin_etiqueta": "Sin revisar"}
ROJO = (176, 42, 42)
DAYS_ES = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")


def latin(text) -> str:
    """Las letras base del PDF son latin-1: lo que no entra se cambia por algo parecido."""
    t = str(text)
    for a, b in (("—", "-"), ("–", "-"), ("…", "..."), ("→", "->"), ("≈", "~"), ("“", '"'), ("”", '"'), ("’", "'"),
                 ("✔", "v"), ("✘", "x"), ("★", "*"), ("✎ ", ""), ("▶ ", ""), ("⬇ ", ""), ("•", "-")):
        t = t.replace(a, b)
    return t.encode("latin-1", "replace").decode("latin-1")


def dur(seconds: float | None) -> str:
    if not seconds:
        return "-"
    s = int(round(seconds))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s" if m else f"{s} s"


def clock(seconds: float | None) -> str:
    """Tiempos de espera y de los puestos: «1:20» (minutos:segundos) o, de una hora para arriba, «1 h 12 min»."""
    if seconds is None:
        return "-"
    s = round(seconds)
    if s >= 3600:
        h, m = divmod(round(s / 60), 60)
        return f"{h} h {m} min"
    m, s = divmod(s, 60)
    return f"{m}:{s:02d}"


def minutes(seconds: float | None) -> str:
    """«12 min» (o «1 h 12 min»): para los ratos largos que se dicen en una frase."""
    if not seconds:
        return "0 min"
    if seconds < 30:
        return "menos de 1 min"
    m = int(seconds / 60 + 0.5)  # (round() redondea 30 s a «0 min»)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h} h {m} min"
    return f"{m} min"


def dec(v: float | None, digits: int = 1) -> str:
    """Número con coma decimal («1,3»)."""
    return "-" if v is None else f"{v:.{digits}f}".replace(".", ",")


def wait_zones(bucket: dict) -> list[tuple[str, dict]]:
    """Las zonas de espera con algo medido (`core.metrics.wait_stats` de cada una), la de más esperas primero."""
    out = [(name, wait_stats(w)) for name, w in (bucket.get("waits") or {}).items()]
    return sorted([(n, w) for n, w in out if w["n"] or w["obs_s"]], key=lambda kv: (-kv[1]["n"], kv[0]))


def wait_total(zones: list[tuple[str, dict]]) -> dict:
    """Todas las zonas de espera juntas: esperas y segundos sumados (→ promedio), el máximo el mayor."""
    n = sum(w["n"] for _, w in zones)
    total = sum(w["avg_s"] * w["n"] for _, w in zones if w["n"])
    return {"n": n, "avg_s": total / n if n else None,
            "max_s": max((w["max_s"] for _, w in zones if w["n"]), default=None),
            "over5": sum(w["over"][300] for _, w in zones), "queue_max": max((w["queue_max"] for _, w in zones), default=0)}


def avg(total: float, n: int) -> float | None:
    return total / n if n else None


def table_zones(b: dict) -> list[tuple[str, dict]]:
    """Las mesas de un cubo con algún dato, por nombre."""
    out = [(name, table_stats(x)) for name, x in (b.get("tables") or {}).items()]
    return sorted([(n, x) for n, x in out if x["n"] or x["obs_s"]], key=lambda kv: kv[0])


def table_total(tables: list[tuple[str, dict]] | dict) -> dict:
    """Todas las mesas juntas (de `table_zones` o el `tables` de un cubo)."""
    raw = tables if isinstance(tables, dict) else None
    agg = new_table()
    if raw is not None:
        for x in raw.values():
            agg = _merge_stats(agg, x or {}, new_table())
        return table_stats(agg)
    n = sum(x["n"] for _, x in tables)
    an, sn = sum(x["attend_n"] for _, x in tables), sum(x["serve_n"] for _, x in tables)
    obs, occ = sum(x["obs_s"] for _, x in tables), sum(x["occ_s"] for _, x in tables)
    return {"n": n, "avg_s": sum(x["avg_s"] * x["n"] for _, x in tables if x["n"]) / n if n else None,
            "occupied_pct": 100.0 * min(occ, obs) / obs if obs else None,
            "attend_avg_s": sum(x["attend_avg_s"] * x["attend_n"] for _, x in tables if x["attend_n"]) / an if an else None,
            "serve_avg_s": sum(x["serve_avg_s"] * x["serve_n"] for _, x in tables if x["serve_n"]) / sn if sn else None,
            "no_visit": sum(x["no_visit"] for _, x in tables)}


def fmt_day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{DAYS_ES[d.weekday()]} {d:%d/%m}"


class Reporte(FPDF):
    def __init__(self, title: str, draft: bool = False):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.title_text = title
        self.draft = draft  # borrador interno: lleva la marca en todas las páginas (no es para mandar al cliente)
        self.set_auto_page_break(auto=True, margin=16)
        self.set_margins(14, 14, 14)
        self.set_title(latin(title))
        self.set_author("Analitica Critica")

    def header(self) -> None:
        self.set_fill_color(*MARCA)
        self.rect(0, 0, 210, 18, style="F")
        x = 14
        if LOGO.exists():
            try:
                self.image(str(LOGO), x=x, y=3.5, h=11)
                x += 14
            except Exception:  # noqa: BLE001 - sin logo sigue igual
                pass
        self.set_xy(x, 5)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 14)
        self.cell(80, 8, latin("Analítica Crítica"))
        self.set_font("Helvetica", "", 10)
        self.set_xy(110, 5)
        self.cell(86, 8, latin(self.title_text), align="R")
        self.set_text_color(*TEXTO)
        self.set_y(24)
        if self.draft:
            self.set_fill_color(*ROJO)
            self.rect(0, 18, 210, 6.5, style="F")
            self.set_xy(14, 18.6)
            self.set_font("Helvetica", "B", 9)
            self.set_text_color(255, 255, 255)
            self.cell(182, 5.5, latin("BORRADOR INTERNO · NO ENVIAR AL CLIENTE · falta configurar (ver la primera página)"),
                      align="C")
            self.set_text_color(*TEXTO)
            self.set_y(29)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*SUAVE)
        self.cell(0, 6, latin(f"Generado el {datetime.now():%d/%m/%Y %H:%M} · página {self.page_no()} de {{nb}}"),
                  align="R")

    # ---------- piezas ----------
    def h2(self, text: str) -> None:
        if self.get_y() > 228:  # que el título no quede solo al pie: va con lo que sigue
            self.add_page()
        self.ln(4)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(*MARCA)
        self.cell(0, 8, latin(text), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(*TEXTO)

    def bullets(self, items: list[tuple[str, str]], size: float = 9) -> None:
        """Lista de pendientes: lo que pasa en negrita y, debajo, cómo se arregla."""
        for text, fix in items:
            self.set_font("Helvetica", "B", size)
            self.set_text_color(*TEXTO)
            self.multi_cell(0, 4.6, latin("- " + text), new_x="LMARGIN", new_y="NEXT", align="L")
            if fix:
                self.set_font("Helvetica", "", size - 0.5)
                self.set_text_color(*SUAVE)
                self.set_x(18)
                self.multi_cell(0, 4.2, latin(fix), new_x="LMARGIN", new_y="NEXT", align="L")
            self.ln(1)
        self.set_text_color(*TEXTO)

    def note(self, text: str, size: float = 8.5) -> None:
        self.set_font("Helvetica", "", size)
        self.set_text_color(*SUAVE)
        self.multi_cell(0, 4.3, latin(text), new_x="LMARGIN", new_y="NEXT", align="L")
        self.set_text_color(*TEXTO)

    def tiles(self, items: list[tuple[str, str, str]]) -> None:
        """Números grandes en recuadros: (valor, qué es, aclaración)."""
        if not items:
            return
        gap, w = 4, (182 - 4 * (len(items) - 1)) / len(items)
        y = self.get_y() + 1
        for i, (value, label, hint) in enumerate(items):
            x = 14 + i * (w + gap)
            self.set_fill_color(*FONDO)
            self.set_draw_color(*BORDE)
            self.rect(x, y, w, 25, style="DF")
            self.set_xy(x + 3, y + 2.5)
            self.set_font("Helvetica", "B", 17)
            self.set_text_color(*MARCA)
            self.cell(w - 6, 8, latin(value))
            self.set_xy(x + 3, y + 11.5)
            self.set_font("Helvetica", "B", 8.5)
            self.set_text_color(*TEXTO)
            self.cell(w - 6, 4.5, latin(label))
            self.set_xy(x + 3, y + 16.5)
            self.set_font("Helvetica", "", 7.5)
            self.set_text_color(*SUAVE)
            self.multi_cell(w - 6, 3.5, latin(hint), align="L")
        self.set_text_color(*TEXTO)
        self.set_y(y + 29)

    def bars(self, title: str, rows: list[tuple[str, float]], unit: str) -> None:
        """Barras verticales con el valor arriba de cada una."""
        if self.get_y() > 220:
            self.add_page()
        self.set_font("Helvetica", "B", 10)
        self.cell(0, 6, latin(title), new_x="LMARGIN", new_y="NEXT")
        if not rows or not any(v for _, v in rows):
            self.note(f"Sin {unit} en el período.")
            return
        top = max(v for _, v in rows) or 1
        x0, y0, w, h = 16, self.get_y() + 4, 178, 40
        step = w / len(rows)
        bw = max(1.5, min(14, step * 0.7))
        self.set_draw_color(*BORDE)
        self.line(x0, y0 + h, x0 + w, y0 + h)
        for i, (label, v) in enumerate(rows):
            bh = h * v / top
            x = x0 + i * step + (step - bw) / 2
            self.set_fill_color(*MARCA if v == top else CELESTE)
            if bh > 0:
                self.rect(x, y0 + h - bh, bw, bh, style="F")
            self.set_font("Helvetica", "", 6.5 if len(rows) > 16 else 7.5)
            self.set_text_color(*TEXTO)
            if v:
                self.set_xy(x - 3, y0 + h - bh - 4)
                self.cell(bw + 6, 3.5, f"{v:g}", align="C")
            self.set_text_color(*SUAVE)
            if len(rows) <= 16 or i % 2 == 0:
                self.set_xy(x - 4, y0 + h + 1)
                self.cell(bw + 8, 3.5, latin(label), align="C")
        self.set_text_color(*TEXTO)
        self.set_y(y0 + h + 8)

    def fit(self, text: str, width: float) -> str:
        """El texto recortado con «...» para que no pise la columna de al lado (nombres largos de zona o cámara)."""
        if self.get_string_width(text) <= width:
            return text
        while text and self.get_string_width(text + "...") > width:
            text = text[:-1]
        return text.rstrip() + "..."

    def table(self, head: list[str], rows: list[list[str]], widths: list[float]) -> None:
        if not rows:
            return
        if self.get_y() > 258:
            self.add_page()
        self.set_font("Helvetica", "B", 8.5)
        self.set_fill_color(*FONDO)
        self.set_text_color(*SUAVE)
        self.set_draw_color(*BORDE)
        for h, w in zip(head, widths):
            self.cell(w, 7, latin(h), border="B", fill=True)
        self.ln()
        self.set_font("Helvetica", "", 9)
        self.set_text_color(*TEXTO)
        for r in rows:
            if self.get_y() > 272:
                self.add_page()
            for c, w in zip(r, widths):
                self.cell(w, 6.5, self.fit(latin(c), w - 1.5), border="B")
            self.ln()
        self.ln(2)


def pct(part: float, whole: float) -> str:
    return "-" if not whole else f"{round(100.0 * part / whole)} %"


def zone_rows(zones: dict) -> list[tuple[str, dict, float]]:
    """Las zonas con gente, la de más tiempo primero: (nombre, zona, parte del tiempo de todas las zonas). El tiempo
    de gente en cada zona no depende de cuántas veces el seguimiento le cambie el número a la misma persona; la
    cantidad de «visitas» sí (por eso el reporte no la muestra)."""
    rows = [(name, z) for name, z in (zones or {}).items() if (z.get("dwell_s") or 0) > 0]
    total = sum(z.get("dwell_s", 0) for _, z in rows)
    return sorted(((name, z, z.get("dwell_s", 0) / total) for name, z in rows), key=lambda r: -r[2])


def pump_rows(bucket: dict) -> list[tuple[str, dict]]:
    """Los surtidores con algo medido (`core.paradas.pump_stats` de cada uno), por nombre."""
    out = [(name, pump_stats(p)) for name, p in (bucket.get("pumps") or {}).items()]
    return sorted([(n, p) for n, p in out if p["n"] or p["obs_s"]], key=lambda kv: kv[0])


def metrics_pdf(client: str, plans: list[str], since: date, until: date, m: dict, alerts: dict | None,
                security: dict | None = None, draft: bool = False) -> bytes:
    """`m`: lo de `/api/metrics` (total, by_day, by_hour, by_camera, check, station); `alerts`: conteo por etiqueta de
    las alertas de hurto (o None); `security`: planes «Violencia y acoso» y «Prevenir acoso», {tipo («agresion»,
    «caida», «intimidacion»): {etiqueta: cantidad}} (o None). `draft`: borrador interno (con la lista de lo que falta configurar; no es para el cliente).

    Regla del reporte (19 dic): **solo números que no cuentan dos veces y solo de lo que está configurado**. Lo que
    falta marcar (la entrada, la tienda, el personal) no sale con un «-» ni con instrucciones: esa parte no va, y lo
    que falta se le dice al equipo (`check`, primera página del borrador). Las instrucciones nunca van al cliente."""
    t = m["total"]
    check = m.get("check") or {}
    has = check.get("has") or {}
    one_day = since == until
    pdf = Reporte("Reporte de métricas", draft=draft)
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*MARCA)
    pdf.cell(0, 10, latin(client), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(*TEXTO)
    period = f"Día {since:%d/%m/%Y}" if one_day else f"Del {since:%d/%m/%Y} al {until:%d/%m/%Y}"
    pdf.note(f"{period} · hora del local · "
             + (", ".join(PLAN_NAMES.get(p, p) for p in plans) or "sin planes"), size=9.5)
    if draft:
        pdf.h2("Revisión interna: lo que falta antes de mandar este reporte")
        pdf.note("Esta página es para el equipo. El reporte del cliente sale sin esta página y sin las partes que "
                 "todavía no se pueden medir bien.", size=9)
        pdf.ln(1)
        pdf.bullets([(b["text"], b.get("fix") or "") for b in check.get("blockers") or []])
        pending = [w for w in check.get("warnings") or [] if not w.get("skipped")]
        if pending:
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 7, latin("Para mirar (no frena el reporte)"), new_x="LMARGIN", new_y="NEXT")
            pdf.bullets([(w["text"] + (" " + ", ".join(w["cameras"][:8]) if w.get("cameras") else ""),
                          w.get("fix") or "") for w in pending], size=8.5)
        names = check.get("names") or {}
        if names.get("cameras") or names.get("zones"):
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 7, latin("Los nombres que va a leer el cliente"), new_x="LMARGIN", new_y="NEXT")
            pdf.note("Cámaras: " + " · ".join(names.get("cameras") or []) + ".", size=8.5)
            pdf.note("Zonas: " + " · ".join(names.get("zones") or []) + ".", size=8.5)
        pdf.add_page()
    if not t.get("frames"):
        pdf.ln(4)
        pdf.note("Todavía no hay mediciones en este período.", size=10)

    notes: list[str] = []  # «Cómo se mide»: solo de lo que este reporte muestra
    zones = zone_rows(t.get("zones")) if "comercio" in plans else []
    limits = m.get("zone_limits") or {}  # «demora estándar» por sector: se marca «(demora)» donde el promedio la supera
    door = bool(t.get("door")) and has.get("entrance", True)
    if "comercio" in plans and t.get("frames") and (door or zones or t.get("people_max")):
        pdf.h2("Gente")
        tiles = []
        if door:
            tiles.append((str(t["entries"]), "Entraron",
                          f"{t['exits']} salieron" + (f" · {t['staff']} de personal aparte" if t.get("staff") else "")))
            notes.append("«Entraron» cuenta a quien cruza la línea de la puerta hacia adentro, en la cámara de la "
                         "entrada: cada persona una vez, sin sumar las demás cámaras.")
        tiles.append((str(t["people_max"]), "Máximo a la vez", "personas juntas en una misma cámara"))
        if zones:
            tiles.append((pct(zones[0][2], 1), "Sector con más gente", zones[0][0]))
        delayed = [name for name, z, _ in zones
                   if limits.get(name) and z.get("visits") and avg(z.get("dwell_s", 0), z["visits"]) >= limits[name]]
        if delayed:
            tiles.append((str(len(delayed)), "Sectores con demora" if len(delayed) != 1 else "Sector con demora",
                          ", ".join(delayed)))
        pdf.tiles(tiles[:4])
        if door:
            if one_day:
                hours = {h["hour"]: h for h in m.get("by_hour") or []}
                lo = min(hours, default=8)
                hi = max(hours, default=20)
                pdf.bars("Entraron por hora",
                         [(f"{h:02d}", float(hours.get(h, {}).get("entries", 0))) for h in range(lo, hi + 1)], "ingresos")
            else:
                pdf.bars("Entraron por día",
                         [(fmt_day(d["date"]), float(d.get("entries", 0))) for d in m.get("by_day") or []], "ingresos")
                pdf.table(["Día", "Entraron", "Salieron", "Máximo a la vez"],
                          [[fmt_day(d["date"]), str(d.get("entries", 0)) if d.get("door") else "-",
                            str(d.get("exits", 0)) if d.get("door") else "-", str(d.get("people_max", 0))]
                           for d in m["by_day"]], [46, 44, 44, 48])
        if zones:
            pdf.h2("Dónde está la gente")
            show_avg = bool(limits)  # el tiempo por visita solo donde se cargó una «demora estándar» para comparar

            def _zrow(name, z, part):
                row = [name, ZONE_NAMES.get(z.get("type"), z.get("type") or ""), pct(part, 1)]
                if show_avg:
                    prom = avg(z.get("dwell_s", 0), z.get("visits", 0))
                    lim = limits.get(name)
                    row.append(dur(prom) + (" (demora)" if lim and z.get("visits") and prom >= lim else ""))
                return row
            pdf.table(["Sector", "Tipo", "Parte del tiempo"] + (["Tiempo por visita"] if show_avg else []),
                      [_zrow(*r) for r in zones], [84, 36, 32] + ([30] if show_avg else []))
            notes.append("«Dónde está la gente» reparte el tiempo que las personas pasaron en los sectores marcados: "
                         "100 % es todo ese tiempo. No es una cantidad de personas."
                         + ("" if has.get("staff", True) else " Incluye al personal del local."))
    pumps = pump_rows(t) if "estacion" in plans else []
    station = m.get("station") or {}
    # los vehículos, solo si hay conteo (el de los surtidores: los cubos de antes del 19 dic no lo traen y no se muestra
    # un «0» que no es cierto); la tienda, si está marcada
    counted = bool(t.get("pump_vehicles") or pumps)
    if "estacion" in plans and (counted or (has.get("shop") and t.get("shop_visits"))):
        pdf.h2("Estación de servicio")
        tot = pump_stats({k: sum(p_raw.get(k, 0) for p_raw in (t.get("pumps") or {}).values())
                          for k in ("n", "sum_s", "wait_n", "wait_s", "obs_s", "occ_s")})
        tiles = []
        if counted:
            tiles += [(str(t["pump_vehicles"]), "Vehículos en los surtidores", "llegaron y pararon a cargar"),
                      (clock(avg(t["vehicles_dwell_s"], t["pump_vehicles"])), "Tiempo en el surtidor",
                       "promedio por vehículo")]
        if counted and tot["wait_n"]:
            tiles.append((clock(tot["wait_avg_s"]), "Hasta la atención (estimado)",
                          "desde que para hasta que alguien se acerca"))
        if has.get("shop"):
            tiles.append((str(t["shop_visits"]), "Pasaron a la tienda", "personas por la zona de la tienda"))
        pdf.tiles(tiles)
        if counted and station.get("from") and date.fromisoformat(station["from"]) > since:
            pdf.note(f"Los vehículos se cuentan desde el {date.fromisoformat(station['from']):%d/%m/%Y}.", size=9)
        if not counted:
            pass
        elif one_day:
            hours = {h["hour"]: h for h in m.get("by_hour") or []}
            if hours:
                pdf.bars("Vehículos por hora", [(f"{h:02d}", float(hours.get(h, {}).get("pump_vehicles", 0)))
                                                for h in range(min(hours), max(hours) + 1)], "vehículos")
        else:
            pdf.bars("Vehículos por día", [(fmt_day(d["date"]), float(d.get("pump_vehicles", 0)))
                                           for d in m.get("by_day") or []], "vehículos")
        if len(pumps) > 1 or (pumps and pumps[0][1]["occupied_pct"] is not None):
            pdf.table(["Surtidor", "Vehículos", "Tiempo promedio", "Ocupado"],
                      [[name, str(p["n"]), clock(p["avg_s"]),
                        f"{dec(p['occupied_pct'], 0)} %" if p["occupied_pct"] is not None else "-"] for name, p in pumps],
                      [80, 30, 40, 32])
        if counted:
            notes.append(f"Vehículos: cuenta cada vehículo que llega y se queda parado {STOP_MIN_SECONDS:g} segundos o "
                         "más en un surtidor. No cuenta los que pasan, los estacionados ni el mismo vehículo dos veces, "
                         "y no suma las cámaras entre sí. «Hasta la atención» es el tiempo hasta que una persona se "
                         "acerca al vehículo: puede ser quien atiende o quien baja del auto, por eso es un estimado.")
    waits = wait_zones(t) if "comercio" in plans else []
    if waits:
        pdf.h2("Tiempo de espera")
        tot = wait_total(waits)
        pdf.tiles([(clock(tot["avg_s"]), "Espera promedio",
                    f"{tot['n']} espera{'s' if tot['n'] != 1 else ''} en {len(waits)} zona{'s' if len(waits) != 1 else ''}"),
                   (clock(tot["max_s"]), "Espera más larga", "el cliente que más esperó"),
                   (str(tot["over5"]), "Más de 5 min", "clientes que esperaron 5 minutos o más"),
                   (str(tot["queue_max"]), "Fila máxima", "personas esperando a la vez")])
        pdf.table(["Zona", "Esperas", "Promedio", "Máximo", "Más de 5 min", "Más de 10 min", "Fila prom.", "Fila máx."],
                  [[name, str(w["n"]), clock(w["avg_s"]), clock(w["max_s"]), str(w["over"][300]), str(w["over"][600]),
                    dec(w["queue_avg"]), str(w["queue_max"])] for name, w in waits],
                  [40, 17, 20, 20, 22, 24, 19, 20])
        for name, w in waits:
            if w["staffed"]:
                pdf.note(f"{name}: con clientes esperando y nadie en su puesto: "
                         f"{minutes(w['unattended_s'])} · se fueron sin que hubiera nadie: {w['left_alone']}", size=9)
        if not one_day:
            days = [(d["date"], wait_total(wait_zones(d))) for d in m.get("by_day") or []]
            days = [(d, w) for d, w in days if w["n"]]
            if len(days) > 1:
                pdf.set_font("Helvetica", "B", 10)
                pdf.cell(0, 7, latin("Por día"), new_x="LMARGIN", new_y="NEXT")
                pdf.table(["Día", "Esperas", "Promedio", "Máximo", "Más de 5 min", "Fila máx."],
                          [[fmt_day(d), str(w["n"]), clock(w["avg_s"]), clock(w["max_s"]), str(w["over5"]),
                            str(w["queue_max"])] for d, w in days],
                          [36, 24, 28, 28, 32, 34])
        notes.append(f"Tiempo de espera: cuánto estuvo cada cliente ({WAIT_MIN_SECONDS:g} segundos o más) en la zona de "
                     "espera; si la zona incluye el lugar donde se atiende, incluye la atención. En una fila apretada, "
                     "quien queda tapado por otro no se ve.")
    posts = [(name, post_stats(p)) for name, p in (t.get("posts") or {}).items()] if "empleados" in plans else []
    posts = sorted([(n, p) for n, p in posts if p["obs_s"]], key=lambda kv: kv[0])
    if posts:
        pdf.h2("Empleados")
        pdf.table(["Puesto", "Cubierto", "Sin nadie", "Gente en el puesto (promedio)", "Máximo"],
                  [[name, f"{dec(p['covered_pct'], 0)} %", clock(p["uncovered_s"]), dec(p["avg_people"]),
                    str(p["max"])] for name, p in posts],
                  [56, 24, 30, 52, 20])
        pdf.set_font("Helvetica", "", 9.5)
        watched = t.get("staff_obs_s") or 0.0  # segundos mirados, sumando cámaras
        if watched:
            pdf.multi_cell(0, 5, latin(f"Empleados a la vista (por cámara): promedio {dec(t.get('staff_s', 0.0) / watched)}, "
                                       f"máximo {t.get('staff_max', 0)} a la vez"), new_x="LMARGIN", new_y="NEXT")
        dwell = sorted(((n, v) for n, v in (t.get("staff_dwell") or {}).items() if v), key=lambda kv: -kv[1])[:6]
        if dwell:
            pdf.multi_cell(0, 5, latin("Dónde pasan el tiempo: " + " · ".join(f"{n} {clock(v)}" for n, v in dwell)),
                           new_x="LMARGIN", new_y="NEXT")
        notes.append("Empleados: «Cubierto» es la parte del tiempo, con el local abierto, en que hubo alguien en el "
                     "puesto. Cuenta a quien está en el puesto: no se sabe quién es quién ni se sigue a nadie de una "
                     "cámara a otra.")
    tables = table_zones(t) if "gastronomia" in plans else []
    if tables:
        pdf.h2("Gastronomía: mesas")
        tot = table_total(tables)
        pdf.tiles([(clock(tot["avg_s"]), "Tiempo en la mesa", f"promedio de {tot['n']} ocupaciones"),
                   (f"{dec(tot['occupied_pct'], 0)} %" if tot["occupied_pct"] is not None else "-", "Ocupación",
                    f"del tiempo mirado, {len(tables)} mesa{'s' if len(tables) != 1 else ''}"),
                   (clock(tot["attend_avg_s"]), "Hasta la atención", "desde que se sientan hasta la primera visita"),
                   (clock(tot["serve_avg_s"]), "Hasta la entrega (estimada)", "hasta la segunda visita a la mesa")])
        pdf.table(["Mesa", "Veces", "En la mesa", "Ocupada", "Comensales", "Atención", "Entrega (est.)", "Sin atención"],
                  [[name, str(x["n"]), clock(x["avg_s"]),
                    f"{dec(x['occupied_pct'], 0)} %" if x["occupied_pct"] is not None else "-", dec(x["party_avg"]),
                    clock(x["attend_avg_s"]), clock(x["serve_avg_s"]), str(x["no_visit"])] for name, x in tables],
                  [40, 16, 22, 20, 23, 21, 25, 22])
        notes.append("Mesas: una ocupación cuenta desde que un cliente lleva 10 segundos en la mesa hasta que queda "
                     "vacía un minuto, si duró un minuto o más. «Atención» es la primera vez que alguien se acerca a "
                     "la mesa ya ocupada y se va; «entrega» es la segunda: es una estimación.")
    if "hurto" in plans and alerts is not None:
        pdf.h2("Alertas de posible hurto")
        total = sum(alerts.values())
        pending = alerts.get("sin_etiqueta", 0)
        discarded = alerts.get("normal", 0) + alerts.get("falso_positivo", 0)
        pdf.tiles([(str(total), "Avisos del sistema", "situaciones para revisar"),
                   (str(total - pending), "Revisados", "por una persona de nuestro equipo"),
                   (str(discarded), "Descartados", "al revisarlos no eran hurtos"),
                   (str(alerts.get("sospechoso", 0)), "Dudosos", "no se pudo confirmar ni descartar"),
                   (str(alerts.get("hurto", 0)), "Confirmados", "posibles hurtos confirmados")])
        if pending:
            pdf.note(f"Quedan {pending} avisos sin revisar.", size=9)
        notes.append("Alertas: el sistema avisa de movimientos que pueden ser un hurto y una persona de nuestro equipo "
                     "revisa cada aviso. «Descartados» son los que al revisarlos resultaron actividad normal: la "
                     "mayoría de los avisos lo son, por eso ninguno se le informa sin esa revisión.")
    sec_plans = [p for p in ("violencia", "acoso") if p in plans]
    if sec_plans and security is not None:
        title = " · ".join(PLAN_NAMES[p] for p in sec_plans)
        pdf.h2(title)
        aggr, fall, intim = (security.get(k) or {} for k in ("agresion", "caida", "intimidacion"))
        groups = (aggr, fall, intim)
        confirmed = sum(d.get("hurto", 0) for d in groups)  # «1» al revisarla = el hecho pasó
        discarded = sum(d.get("normal", 0) + d.get("falso_positivo", 0) for d in groups)
        tiles = [(str(sum(aggr.values())), "Posible violencia o acoso", "agarre, golpes o empujón")]
        if "acoso" in plans or intim:
            tiles.append((str(sum(intim.values())), "Posible intimidación", "se aparta y la siguen, o un amago"))
        if "violencia" in plans or fall:
            tiles.append((str(sum(fall.values())), "Personas en el piso", "posible caída"))
        pdf.tiles(tiles + [(str(discarded), "Descartados", "al revisarlos no eran"),
                           (str(confirmed), "Confirmados", "revisados por una persona")])
        what = "cuando una agarra a otra y forcejean, le da golpes o la empuja"
        if "acoso" in plans:
            what += (", o cuando una se aparta y la otra se le vuelve a poner encima (posible intimidación: es una "
                     "estimación, el sistema no escucha lo que se dicen)")
        if "violencia" in plans:
            what += ", o cuando alguien queda en el piso"
        notes.append(f"{title}: el sistema mira la postura de las personas (sin reconocer caras ni escuchar) y avisa "
                     f"{what}. Cada aviso es un indicio que revisa una persona, no una prueba.")
        if "acoso" in plans:
            notes.append("Identidad reservada: en las cámaras del plan «Prevenir acoso» las caras se tapan en el momento "
                         "del análisis. Las fotos y los videos de sus avisos, y las imágenes de esas cámaras, se guardan "
                         "y se muestran siempre con las caras tapadas.")
    cams = [c for c in m.get("by_camera") or [] if c.get("frames")]
    if len(cams) > 1:
        est, com = "estacion" in plans and bool(t.get("pump_vehicles")), "comercio" in plans

        def meas(c: dict, plan: str) -> bool:
            got = c.get("measures")
            return got is None or plan in got
        cols = ["Cámara"] + (["Entraron"] if com and door else []) + (["Máximo de personas a la vez"] if com else []) \
            + (["Vehículos en surtidores"] if est else [])
        if len(cols) > 1:
            pdf.h2("Por cámara")
            rows = []
            for c in cams:
                if not ((com and meas(c, "comercio")) or (est and meas(c, "estacion"))):
                    continue  # una cámara que solo mide hurtos no tiene nada en esta tabla
                row = [c["name"]]
                if com and door:
                    row.append(str(c.get("entries", 0)) if c.get("door") and meas(c, "comercio") else "-")
                if com:
                    row.append(str(c.get("people_max", 0)) if meas(c, "comercio") else "-")
                if est:
                    row.append(str(c.get("pump_vehicles", 0)) if meas(c, "estacion") and c.get("pumps") else "-")
                rows.append(row)
            pdf.table(cols, rows, [86] + [96 / (len(cols) - 1)] * (len(cols) - 1))
            notes.append("En «Por cámara», «-» es lo que esa cámara no mide.")
    if notes:
        pdf.ln(3)
        if pdf.get_y() > 250:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*SUAVE)
        pdf.cell(0, 6, latin("Cómo se mide"), new_x="LMARGIN", new_y="NEXT")
        for n in notes + ["No se reconocen caras ni se identifica a las personas."]:
            pdf.note(n)
    return bytes(pdf.output())
