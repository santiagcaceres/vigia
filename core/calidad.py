"""Revisión de un cliente antes de sacarle un reporte: lo que falta configurar y los nombres que va a leer el cliente.

El reporte de métricas sale para el dueño del local. Si falta marcar la entrada, no hay zonas de personal o las
cámaras se llaman «Canal 1», el reporte queda con huecos, con números que no dicen lo que parecen o con nombres que
el cliente no entiende. `report_check` arma la lista de lo que hay que arreglar **para el equipo** (nunca va en el PDF
del cliente):

- `blockers`: con esto pendiente el reporte no se saca (solo como borrador interno, marcado).
- `warnings`: no frenan, pero conviene mirarlos.
- `names`: todos los nombres de cámaras y de zonas tal como salen en el reporte, para que alguien los lea.
- `has`: qué hay configurado (la entrada, zonas de personal, surtidores, la tienda…): el PDF y la web muestran solo
  las partes que tienen con qué medirse, sin instrucciones.

Python puro: lo importan el servidor (la revisión completa, con qué cámaras mandaron datos) y la app de escritorio
(avisa mientras se configura, con lo que ya sabe de las cámaras del cliente).
"""

from __future__ import annotations

import re
import unicodedata

# nombres que pone el grabador o la app cuando nadie eligió uno: «Canal 4», «Camera 01», «camera 3@E0238…», «D5»
DEFAULT_CAMERA = re.compile(r"^(canal|camera|camara|cam|channel|ch|d|ipc|ip camera|video)[\s_\-]*\d+(@\w+)?$")
# «góndola_1», «caja_2», «entrada_3»: el nombre que propone la app al marcar una zona (tipo + número)
DEFAULT_ZONE = re.compile(r"^[a-z]+_\d+$")
ZONE_NAMES = {"shelf": "Góndola", "aisle": "Pasillo", "checkout": "Caja", "exit": "Salida", "restricted": "Restringida",
              "entrance": "Entrada", "pump": "Surtidor", "shop": "Tienda", "staff": "Personal", "table": "Mesa"}
# palabras que dicen de qué tipo es una zona (para avisar de «góndola_1» marcada como Caja)
TYPE_WORDS = {"shelf": ("gondola", "estante", "heladera"), "checkout": ("caja",), "exit": ("salida",),
              "entrance": ("entrada", "puerta"), "pump": ("surtidor",), "shop": ("tienda",), "aisle": ("pasillo",),
              "staff": ("personal", "empleado"), "table": ("mesa",), "restricted": ("restringid",)}
REPORT_PLANS = {"comercio", "estacion", "empleados", "gastronomia"}  # los planes que salen en el reporte de métricas
PUMP_MAX_AREA = 0.35  # una zona «Surtidor» más grande que esta parte de la imagen no es el lugar de carga: es la playa
SKIPPABLE = {"sin_tienda": "Este local no tiene tienda", "sin_personal": "En estas cámaras no trabaja personal",
             "varias_entradas": "Son puertas distintas", "surtidor_grande": "La zona está bien así",
             "sin_datos": "Esas cámaras no tienen que medir"}


def plain(text: str) -> str:
    """Para comparar nombres: sin mayúsculas, sin tildes, sin espacios de más."""
    t = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[\s_\-]+", " ", t).strip()


def camera_name_problem(name: str) -> str | None:
    p = plain(name)
    if not p:
        return "sin nombre"
    if DEFAULT_CAMERA.match(p) or p.isdigit():
        return "es el nombre del canal del grabador, no dice qué mira"
    if len(re.sub(r"[^a-z]", "", p)) < 3:
        return "es muy corto, no dice qué mira"
    return None


def zone_name_problem(name: str, ztype: str | None) -> str | None:
    raw = str(name or "").strip().lower()
    p = plain(name)
    if not p:
        return "sin nombre"
    ascii_raw = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    if DEFAULT_ZONE.match(ascii_raw) or p.isdigit():
        return "es el nombre automático, no dice qué lugar es"
    if len(re.sub(r"[^a-z]", "", p)) < 3:
        return "es muy corto, no dice qué lugar es"
    own = TYPE_WORDS.get(ztype or "", ())
    if not any(w in p for w in own):
        for other, words in TYPE_WORDS.items():
            if other != ztype and any(w in p for w in words):
                return f"el nombre dice «{ZONE_NAMES[other]}» y está marcada como «{ZONE_NAMES.get(ztype, ztype)}»"
    return None


def polygon_area(points) -> float:
    """Área de una zona (en partes de la imagen: 1 = toda)."""
    try:
        pts = [(float(x), float(y)) for x, y in points]
    except (TypeError, ValueError):
        return 0.0
    if len(pts) < 3:
        return 0.0
    return abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                   for i in range(len(pts)))) / 2.0


def _join(names: list[str], limit: int = 6) -> str:
    names = [f"«{n}»" for n in names]
    if len(names) > limit:
        names = names[:limit] + [f"y {len(names) - limit} más"]
    return ", ".join(names)


def report_check(plans, cameras: list[dict], skip=()) -> dict:
    """`plans`: los del cliente. `cameras`: [{id, name, zones: [{name, type, line?, direction?, polygon}], measures:
    [planes que mide], analyzed: bool, has_data: bool | None}]. `skip`: los avisos que un administrador marcó «no
    aplica» en este cliente (solo los de `SKIPPABLE`)."""
    plans, skip = list(plans or ["hurto"]), set(skip or ())
    live = [c for c in cameras if c.get("analyzed")]
    blockers: list[dict] = []
    warnings: list[dict] = []

    def add(level: str, code: str, text: str, fix: str = "", cams: list[str] | None = None) -> None:
        item = {"code": code, "text": text, "fix": fix, "cameras": cams or [], "skippable": code in SKIPPABLE,
                "skip_label": SKIPPABLE.get(code, "")}
        if code in skip and code in SKIPPABLE:
            item["skipped"] = True
            warnings.append(item)
        else:
            (blockers if level == "bloquea" else warnings).append(item)

    def zones_of(c: dict, ztype: str) -> list[dict]:
        return [z for z in (c.get("zones") or []) if isinstance(z, dict) and z.get("type") == ztype]

    def measuring(plan: str) -> list[dict]:
        return [c for c in live if plan in (c.get("measures") or plans)]

    if not live:
        add("aviso", "sin_camaras", "Ninguna cámara de este cliente se está analizando: no hay nada nuevo para medir.",
            "En la app, «Clientes» → la cámara → «▶ Empezar a analizar».")
    has = {"entrance": False, "staff": False, "pump": False, "shop": False, "table": False, "wait": False}
    # ---------------- métricas de comercio: la puerta y el personal
    if "comercio" in plans:
        cams = measuring("comercio")
        doors = [c for c in cams if any(z.get("line") or z.get("direction") for z in zones_of(c, "entrance"))]
        plain_doors = [c for c in cams if zones_of(c, "entrance") and c not in doors]
        has["entrance"] = bool(doors)
        has["wait"] = any(z.get("wait") for c in cams for z in (c.get("zones") or []) if isinstance(z, dict))
        if not doors and plain_doors:
            add("bloquea", "entrada_sin_sentido",
                "La entrada está marcada como una zona sin sentido: cuenta a los que entran y a los que salen.",
                "En la app, «✎ Marcar zonas» de esa cámara → «Pasar a línea» y revisar hacia dónde apunta la flecha.",
                [c["name"] for c in plain_doors])
        elif not doors:
            add("bloquea", "sin_entrada",
                "Falta marcar la entrada: sin eso no se sabe cuánta gente entró al local.",
                "En la app, «✎ Marcar zonas» de la cámara que mira la puerta → tipo «Entrada (conteo)»: una línea "
                "sobre el piso, un paso adentro de la puerta, con la flecha hacia adentro.")
        elif len(doors) > 1:
            add("aviso", "varias_entradas",
                f"Hay entrada marcada en {len(doors)} cámaras. Si es la misma puerta vista desde dos cámaras, la "
                "gente se cuenta dos veces.", "Dejar la línea de entrada en una sola cámara por puerta.",
                [c["name"] for c in doors])
    # ---------------- personal (los empleados no son clientes)
    staff_cams = [c for c in live if zones_of(c, "staff")]
    has["staff"] = bool(staff_cams)
    if "empleados" in plans and not any(zones_of(c, "staff") for c in measuring("empleados")):
        add("bloquea", "sin_personal",
            "No hay ninguna zona «Personal (empleados)» marcada: no se puede medir a los empleados y además cuentan "
            "como clientes.",
            "En la app, «✎ Marcar zonas» → tipo «Personal (empleados)» detrás de cada mostrador y caja, y en el depósito.")
    elif "comercio" in plans and not any(zones_of(c, "staff") for c in measuring("comercio")):
        add("aviso", "sin_personal",
            "No hay zonas «Personal (empleados)» marcadas: los empleados cuentan como clientes en los tiempos y en "
            "las zonas.",
            "En la app, «✎ Marcar zonas» → tipo «Personal (empleados)» detrás de cada mostrador y caja.")
    # ---------------- estación de servicio: surtidores y tienda
    if "estacion" in plans:
        cams = measuring("estacion")
        pumps = [(c, z) for c in cams for z in zones_of(c, "pump")]
        has["pump"] = bool(pumps)
        has["shop"] = any(zones_of(c, "shop") for c in cams)
        if not pumps:
            add("bloquea", "sin_surtidor",
                "Falta marcar los surtidores: sin eso no se cuentan los vehículos que cargan.",
                "En la app, «✎ Marcar zonas» de la cámara de la playa → tipo «Surtidor»: una zona por surtidor, sobre "
                "el lugar donde para el vehículo a cargar. Cada surtidor en una sola cámara.")
        big = [(c, z) for c, z in pumps if polygon_area(z.get("polygon")) > PUMP_MAX_AREA]
        if big:
            add("aviso", "surtidor_grande",
                "Hay zonas «Surtidor» que ocupan gran parte de la imagen: cuentan vehículos estacionados y los que "
                "pasan, no solo los que cargan.",
                "Achicar la zona al lugar donde para el vehículo a cargar (una por surtidor).",
                sorted({f"{c['name']} · {z.get('name')}" for c, z in big}))
        if not has["shop"]:
            add("bloquea", "sin_tienda",
                "Falta marcar la zona «Tienda»: sin eso no se sabe cuánta gente baja a la tienda.",
                "En la app, «✎ Marcar zonas» → tipo «Tienda» sobre el piso delante de la puerta de la tienda.")
    # ---------------- gastronomía
    if "gastronomia" in plans:
        has["table"] = any(zones_of(c, "table") for c in measuring("gastronomia"))
        if not has["table"]:
            add("bloquea", "sin_mesas", "Falta marcar las mesas: sin eso no hay nada que medir de gastronomía.",
                "En la app, «✎ Marcar zonas» → tipo «Mesa»: una zona por mesa, con sus sillas.")
    # ---------------- cámaras que se analizan y no mandaron datos en el período
    silent = [c["name"] for c in live if c.get("has_data") is False]
    if silent:
        add("aviso", "sin_datos", f"{len(silent)} cámara{'s' if len(silent) != 1 else ''} que se analiza"
            f"{'n' if len(silent) != 1 else ''} no mand{'aron' if len(silent) != 1 else 'ó'} datos en este período.",
            "Mirar en la app si están en línea («Inicio» → cámaras con problemas).", silent)
    # ---------------- nombres: lo que va a leer el cliente (solo las cámaras que salen en el reporte de métricas:
    # las que miden algo de comercio, estación, empleados o mesas; una cámara de solo hurto no figura)
    in_report = REPORT_PLANS & set(plans)
    visible = [c for c in live if in_report & set(c.get("measures") or plans)]
    bad_cams = [(c["name"], why) for c in visible if (why := camera_name_problem(c.get("name")))]
    seen: dict[str, list[str]] = {}
    for c in visible:
        seen.setdefault(plain(c.get("name")), []).append(c.get("name") or "")
    twins = [names for names in seen.values() if len(names) > 1]
    if bad_cams:
        add("bloquea", "nombre_camara",
            f"{len(bad_cams)} cámara{'s' if len(bad_cams) != 1 else ''} sin un nombre que diga qué mira{'n' if len(bad_cams) != 1 else ''}: "
            + _join([n for n, _ in bad_cams]) + ".",
            "En la app, «Clientes» → «Más» → «Nombres e imágenes»: ponerle a cada una el lugar que mira "
            "(«Caja 1», «Góndola de bebidas», «Playa surtidores»).", [n for n, _ in bad_cams])
    if twins:
        add("bloquea", "camaras_repetidas",
            "Hay cámaras con el mismo nombre: " + "; ".join(_join(sorted(set(n)) if len(set(n)) > 1 else n[:1])
                                                          + f" ({len(n)} cámaras)" for n in twins) + ".",
            "Cambiarles el nombre para distinguirlas («Caja 1», «Caja 2»).", [n for names in twins for n in names])
    bad_zones: list[tuple[str, str, str]] = []
    dup_zones: list[str] = []
    for c in visible:
        names_here: dict[str, int] = {}
        for z in c.get("zones") or []:
            if not isinstance(z, dict):
                continue
            names_here[plain(z.get("name"))] = names_here.get(plain(z.get("name")), 0) + 1
            if why := zone_name_problem(z.get("name"), z.get("type")):
                bad_zones.append((c.get("name") or "", str(z.get("name") or ""), why))
        dup_zones += [f"{c.get('name')} · {n}" for n, k in names_here.items() if k > 1 and n]
    if bad_zones:
        shown = "; ".join(f"«{cam} · {zone}» ({why})" for cam, zone, why in bad_zones[:8])
        more = f"; y {len(bad_zones) - 8} más" if len(bad_zones) > 8 else ""
        add("bloquea", "nombre_zona",
            f"{len(bad_zones)} zona{'s' if len(bad_zones) != 1 else ''} con un nombre que el cliente no va a entender: "
            + shown + more + ".",
            "En la app, «✎ Marcar zonas» → elegir la zona → escribir el nombre del lugar («Góndola de lácteos», "
            "«Caja 2», «Surtidor 1») → «Aplicar a la elegida» → «Guardar zonas».",
            sorted({cam for cam, _z, _w in bad_zones}))
    if dup_zones:
        add("bloquea", "zonas_repetidas", "Hay zonas con el mismo nombre en la misma cámara: " + _join(dup_zones) + ".",
            "Cada zona de una cámara con su nombre.")
    names = {"cameras": sorted({c.get("name") or "" for c in visible}, key=plain),
             "zones": sorted({f"{c.get('name')} · {z.get('name')} ({ZONE_NAMES.get(z.get('type'), z.get('type'))})"
                              for c in visible for z in (c.get("zones") or []) if isinstance(z, dict)}, key=plain)}
    return {"ok": not blockers, "blockers": blockers, "warnings": warnings, "names": names, "has": has}


def check_text(client: str, check: dict) -> str:
    """Lo que falta, en un texto corto (para el mensaje de error de quien pide el reporte)."""
    lines = [f"No se puede sacar el reporte de {client} todavía. Falta:"]
    lines += [f"• {b['text']}" for b in check.get("blockers") or []]
    lines.append("Cuando esté arreglado, el reporte sale solo. Mientras tanto se puede bajar como «borrador interno» "
                 "(sale marcado: no es para mandarle al cliente) desde «Métricas» de la web o con la app actualizada.")
    return "\n".join(lines)
