"""Gestión de la empresa desde la app de escritorio: clientes, cámaras, zonas, alertas, usuarios y PCs.

La web queda para los clientes (su resumen y sus alertas). Todo lo de la empresa se hace acá, contra
la misma API del servidor, con la sesión de un usuario (admin o empleado). Las llamadas a la red
corren en hilos aparte (`Bg`) y el resultado se aplica en el hilo de la ventana, así nada se congela.

Pestañas (las arma `Oficina.build` dentro del `ttk.Notebook` de la ventana; «En vivo», para mirar cualquier cámara
sin analizarla, la arma `Ventana`). Cada cosa se hace en UN solo lugar (pedido del dueño, 29 oct: «sin cosas que se
repitan»); el aspecto (colores de la marca, botones) está en agent/estilo.py.
- Clientes: a la izquierda los clientes; a la derecha el cliente elegido (Editar cliente, PDF de métricas, Métricas →
  Exportar a Excel, Más: entrenar su IA, en la pestaña «Entrenar IA hurtos», y eliminar) y sus cámaras, con una sola
  barra de tres pasos (10 nov, el dueño: «poco intuitiva… cómo poner a analizar; sacar el en vivo y clips de cada
  cámara»): «✎ Marcar zonas» (`ZonesEditor`), «▶ Empezar a analizar» / «■ Dejar de analizar» (cambia según lo
  elegido), «Editar» (conexión, nombre, tipo, qué mide) y «Más» (verla en «En vivo», las alertas que da, qué mide,
  probar conexión, bajar grabación, nombres e imágenes, eliminar), también con clic derecho. Abajo, la imagen de la
  cámara elegida, qué le falta (`_next_step`) y sus datos. Mirar una cámara es la pestaña «En vivo»; probarla con
  clips, «Entrenar IA hurtos» (ahí queda, en «Más», la ventana de prueba `TuneWindow`; motor en agent/ajuste.py).
  Qué mide cada cámara: de los planes que contrató el cliente, los que se le elijan (`plans`; None = todo lo del
  cliente); los números se suman por cliente.
- Alertas: lista con filtros, foto, reproducción del clip dentro de la app, etiquetas (teclas 1-4) y
  "Avisar al cliente".
- Entrenar IA hurtos (admin y operador; agent/entrenar_ia.py): clips analizados en esta PC con YOLO y la postura (a la
  nube va el análisis y una copia liviana del video, para marcar desde cualquier PC), marcar quién roba y cuándo, y
  entrenar las dos IA: la de movimientos de hurto
  (core/hurto_ia.py) y el filtro de alertas (server/training.py). Todo lo de entrenar está ahí.
- Entrenar objetos (admin y operador; agent/entrenar_objetos.py): objetos propios (pallets, cajas…) en 5 pasos con su
  guía: el objeto, sus clases y su plan; juntar fotos (subidas, de un video en esta PC o en una máquina virtual, de una
  cámara); marcar recuadros; entrenar en una máquina con Ultralytics (agent/objetos_maquina.py); probar y activar.
- Máquinas (solo admin): cada máquina de análisis, si está prendida en Google Cloud (`/api/cloud`, server/nube.py) y si
  el sistema la ve en línea, con qué analiza (máquina → cliente → cámara); «Prender», «Apagar» y «Reiniciar»; el
  reparto (qué se analiza y cuántas cámaras por máquina). Google Cloud se conecta con la clave de una cuenta de servicio.
- Administración (solo admin): usuarios.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from core.deteccion import (DEFAULT_SENSITIVITY, FAR_PASSES, FAR_WEIGHT, MAX_SENSITIVITY, MIN_SENSITIVITY,
                            DetectionConfig)
from core.gestos import ACTIVE_GESTURE_NAMES, GESTURE_NAMES, RETIRED_GESTURES, GestureConfig
from core.calidad import report_check, zone_name_problem
from core.metrics import WAIT_MIN_SECONDS, post_stats, table_stats, wait_stats
from core.paradas import STOP_MIN_SECONDS, pump_stats
from core.rules import NO_WAIT_TYPES, snap_edge
from core.schedule import DAY_NAMES, DAYS, open_hours_per_week

from . import actualizar, cierres, estilo
from .cameras import fix_rtsp_link, parse_rtsp
from .marca import NOMBRE
from .ventana import tab_visible
from .version import VERSION

log = logging.getLogger("vigia.oficina")

PLAN_NAMES = {"hurto": "Detección de hurtos", "comercio": "Métricas de comercio", "estacion": "Estación de servicio",
              "empleados": "Seguimiento de empleados", "gastronomia": "Gastronomía",
              "objetos": "Conteo de objetos",  # (objetos propios: pestaña «Entrenar objetos»)
              "violencia": "Violencia y acoso",  # (lugares públicos: core/agresion.py, 5 dic)
              # 21 dic: agarres e intimidación, siempre con las caras tapadas (identidad reservada, core/caras.py)
              "acoso": "Prevenir acoso"}
PLAN_SHORT = {"hurto": "Hurto", "comercio": "Comercio", "estacion": "Estación",
              "empleados": "Empleados", "gastronomia": "Gastronomía", "objetos": "Objetos",
              "violencia": "Violencia/acoso", "acoso": "Prevenir acoso"}  # (columna «Mide» de las cámaras)
# los planes que dan alertas además del de hurto (agresiones: miran toda la imagen, sin zonas)
SECURITY_PLANS = ("violencia", "acoso")
# el plan que lleva las caras tapadas siempre: sus cámaras son «de identidad reservada»
PRIVATE_PLAN = "acoso"
PRIVATE_NOTE = ("Identidad reservada: las caras se tapan antes de guardar o mostrar nada de esta cámara (fotos, clips, "
                "la imagen y el vivo). No se baja su grabación y el clip es siempre el que arma la máquina.")
# (operador = «entrenador» por dentro). Vendedor (2 dic): en la app solo «En vivo» y «Reportes» (métricas y PDF) de
# todos los clientes, sin tocar nada. Revisor (22 dic): en la app solo «Alertas» (mira el clip y dice qué fue)
ROLE_NAMES = {"admin": "Administrador", "entrenador": "Operador", "revisor": "Revisor de alertas",
              "vendedor": "Vendedor", "cliente": "Cliente"}
ROLE_ORDER = {"admin": 0, "entrenador": 1, "revisor": 2, "vendedor": 3, "cliente": 4}
# filtro de «Administración» → Usuarios
USER_FILTERS = (("", "Todos"), ("admin", "Administradores"), ("entrenador", "Operadores"), ("revisor", "Revisores"),
                ("vendedor", "Vendedores"), ("cliente", "Clientes"))
PASSWORD_NOTE = ("La clave de nadie se puede ver: el sistema no la guarda, solo una huella para comprobarla. Si se la "
                 "olvidó, tocá «Generar», guardá y pasale la nueva. Vacío = sigue con la que tiene.")
# qué cámaras analizan las máquinas (server/pool.py): las elegidas en «Clientes» o todas
ANALYSIS_MODES = {"pcs": "Solo las elegidas en «Clientes»",
                  "servidores": "Todas las cámaras"}
# por cliente: qué cámaras se analizan («general» sigue el ajuste de Administración). Lo que se marque en cada
# cámara («▶ Empezar a analizar» / «■ Dejar de analizar») manda sobre esto.
LOCATION_NAMES = {"general": "Como el ajuste general", "pcs": "Solo las cámaras que se pusieron a analizar",
                  "servidores": "Todas sus cámaras"}
SYNC_TEXT = "⟳ Actualizar clientes y cámaras"
AUTO_REFRESH_MS = 30000  # estado de las cámaras en «Clientes» (solo con la pestaña a la vista)
MODE_NAMES = {"vivo": "En vivo", "alarmas_equipo": "Alarmas del propio grabador", "alarmas": "Alarmas por Hik-Partner Pro"}
BRAND_NAMES = {"hikconnect": "Hik-Connect", "ip": "IP", "hikvision": "Hikvision", "dahua": "Dahua"}
# tipo de cámara: decide qué reglas se aplican (el servidor tiene la lista, CAMERA_PROFILES)
PROFILE_NAMES = {"general": "General (todas las reglas)", "gondola": "Góndola / pasillo", "caja": "Caja",
                 "entrada": "Entrada / puerta", "deposito": "Depósito / trastienda", "exterior": "Calle / exterior",
                 "surtidor": "Surtidor (estación)", "metricas": "Solo métricas (conteo y tiempos, sin hurto)"}
# qué hace la cámara con el local cerrado (según el horario del cliente)
OFF_HOURS_NAMES = {"apagada": "No mirar (ahorra todo: video, internet y análisis)",
                   "alarmas": "Escuchar solo las alarmas del grabador (por IP y puertos)",
                   "vivo": "Seguir analizando igual (24 h, gasta todo)"}
# formulario de cámara: Hikvision por la nube, o cualquier marca por IP y puertos (la marca se detecta sola)
# marca de la cámara (la elige el usuario: ya no se adivina). Hikvision y Dahua se cargan con el link RTSP
BRAND_SEL = {"hikvision": "Hikvision", "dahua": "Dahua", "hikconnect": "Hikvision por Hik-Connect (sin abrir puertos)"}
STREAM_NAMES = {"sub": "Secundaria (recomendada: menos internet)", "main": "Principal (más resolución y más internet)"}
# «⬇ PDF de métricas» del cliente: qué período (días hasta hoy, incluido)
PDF_PERIODS = (("Hoy", 1), ("Últimos 7 días", 7), ("Últimos 30 días", 30))
GESTURE_SHORT = {"mano_bolsillo": "bolsillo", "mano_ropa": "ropa", "mano_bolsa": "bolsa"}
# el botón de la cámara que la manda (o la saca) de las máquinas de análisis: uno solo, que cambia según lo elegido
ANALYZE_ON, ANALYZE_OFF = "▶ Empezar a analizar", "■ Dejar de analizar"
# los tres pasos de una cámara, a la vista en «Clientes» (pedido del dueño, 10 nov: «poco intuitiva… cómo poner a
# analizar»): nada más que esto hace falta para que una cámara dé alertas y métricas
CAMERA_STEPS = ("Pasos:  1) ＋ Agregar cámaras   2) ✎ Marcar zonas   3) ▶ Empezar a analizar.      Para verla: "
                "«En vivo».   Para enseñarle hurtos: «Entrenar IA hurtos».")
# «Alertas que da…»: las reglas, con lo que hacen (los gestos van con GESTURE_NAMES)
ALERT_RULES = (("salida_sin_pago", "Salida sin pagar", "tomó algo frente a una góndola y salió sin pasar por la caja"),
               ("zona_restringida", "Zona restringida", "alguien entra a una zona marcada «Restringida»"),
               ("fuera_de_horario", "Fuera de horario (alguien con el local cerrado)",
                "alguien a la vista con el local cerrado, según el horario del cliente (la cámara tiene que seguir "
                "mirando con el local cerrado); no avisa en los 15 min de abrir y de cerrar"))
# columna «Avisa de» y el detalle de la cámara (pedido del dueño, 11 nov: «en cliente no tengo la opción para saber qué
# se mide, qué alertas salen… tiene que quedar más a la vista»)
ALERT_SHORT = {"salida_sin_pago": "Salida sin pagar", "zona_restringida": "Zona restringida",
               "fuera_de_horario": "Fuera de horario"}


def alert_video_name(e: dict, with_ai: bool) -> str:
    """«alerta_Mayorista_Alberto_Caja_2026-12-01_09.34_Mano_en_la_ropa_con_IA.mp4» (la hora de esta PC)."""
    try:
        at = datetime.fromisoformat(str(e.get("occurred_at") or "").replace("Z", "+00:00")).astimezone()
        when = at.strftime("%Y-%m-%d_%H.%M")
    except ValueError:
        when = ""
    parts = ["alerta", e.get("client_name") or "", e.get("camera_name") or "", when,
             TYPE_NAMES.get(e.get("type"), e.get("type") or ""), "con IA" if with_ai else ""]
    return safe_name(" ".join(p for p in parts if p)) + ".mp4"


def safe_name(name: str) -> str:
    """Para un nombre de archivo: sin barras ni caracteres que Windows no acepta."""
    import re
    return re.sub(r'[\\/:*?"<>|\s]+', "_", name).strip("_") or "cliente"


def camera_alerts(cam: dict) -> tuple[list[str], list[str]]:
    """Las reglas y los gestos que usa hoy la cámara: lo elegido a mano o lo de su tipo."""
    rules = (cam.get("rules") or {}).get("enabled_rules")
    if rules is None:
        rules = cam.get("rules_default") or [r for r, _, _ in ALERT_RULES]
    gestures = (cam.get("gestures") or {}).get("enabled") if cam.get("gestures") else None
    if gestures is None:
        gestures = cam.get("gestures_default") or []
    return [r for r in rules if r != "merodeo"], [g for g in gestures if g not in RETIRED_GESTURES]


GESTURES_RULE = "gestos"  # (para `rule_blocked` y `blocked_note`: los gestos, como si fueran una regla más)
GESTURES_WHERE = ("Los gestos avisan solo con la persona parada dentro de una zona «Góndola» (el piso frente al "
                  "estante). Fuera de las góndolas marcadas, o en una cámara sin ninguna, no avisan.")


def rule_blocked(rule: str, cam: dict, client: dict | None) -> str:
    """Por qué una regla prendida no puede saltar hoy en la cámara ("" = puede). Lo mismo que hace el servidor
    (`camera_analysis`) y las reglas (core/rules.py): sin estas zonas, o sin horario, no hay cómo."""
    types = {(z or {}).get("type") for z in cam.get("zones") or []}
    if rule == "salida_sin_pago":
        miss = [n for t, n in (("shelf", "Góndola"), ("exit", "Salida")) if t not in types]
        return ("falta marcar " + " y ".join(f"«{n}»" for n in miss)) if miss else ""
    if rule == "zona_restringida":
        if "restricted" in types or (cam.get("profile") or "general") == "deposito":  # depósito: toda la imagen
            return ""
        return "falta marcar una zona «Restringida»"
    if rule == "fuera_de_horario":
        hours = (client or {}).get("hours")
        if not hours:
            return ("" if (cam.get("rules") or {}).get("opening_hours") else
                    "el cliente no tiene horario cargado (para el sistema nunca está cerrado)")
        off = cam.get("off_hours") or "apagada"
        if off == "apagada":
            return "con el local cerrado la cámara no mira; se cambia en «Editar» → «Con el local cerrado»"
        if off == "alarmas" and cam.get("brand") == "hikconnect":
            return "con el local cerrado solo escucha alarmas del grabador, y por Hik-Connect no llegan"
    if rule == GESTURES_RULE and "shelf" not in types:
        # (21 dic) los gestos avisan solo con la persona parada dentro de una góndola marcada (core/rules.py)
        return "falta marcar una zona «Góndola»: solo avisan con la persona parada dentro de una góndola"
    return ""


def camera_warns(cam: dict, client: dict | None, short: bool = False) -> tuple[list[str], list[tuple[str, str]]]:
    """De qué avisa la cámara de verdad y lo que tiene prendido pero hoy no puede saltar ((nombre, por qué)). Una
    cámara que no mide hurtos, «Violencia y acoso» ni «Prevenir acoso» no avisa de nada."""
    measures = camera_measures(cam, client)
    on, off = [], []
    if "violencia" in measures:  # agresiones y caídas: miran sin zonas, en toda la imagen
        on.append("Violencia/acoso y caídas")
    if PRIVATE_PLAN in measures:  # «Prevenir acoso»: agarres (golpes, empujón) e intimidación, también sin zonas
        on.append("Agarres e intimidación" if "violencia" not in measures else "Intimidación")
    if "hurto" not in measures:
        return on, off
    rules, gestures = camera_alerts(cam)
    for r, _, _ in ALERT_RULES:
        if r in rules:
            why = rule_blocked(r, cam, client)
            if why:
                off.append((ALERT_SHORT[r], why))
            else:
                on.append(ALERT_SHORT[r])
    if gestures:
        names = ", ".join(GESTURE_SHORT.get(g, g) for g in gestures)
        name = "Gestos" if short and len(gestures) == len(ACTIVE_GESTURE_NAMES) else f"Gestos ({names})"
        why = rule_blocked(GESTURES_RULE, cam, client)
        if why:
            off.append((name, why))
        else:
            on.append(name)
    return on, off


def warns_text(cam: dict, client: dict | None) -> str:
    """La columna «Avisa de»: lo que de verdad puede saltar en la cámara."""
    measures = camera_measures(cam, client)
    if not measures:
        return "—"
    on, off = camera_warns(cam, client, short=True)
    if on:
        return ", ".join(on)
    return "Nada por ahora (ver abajo)" if off else "Nada (solo cuenta)"


def blocked_note(rule: str, cams: list[dict], client: dict | None) -> str:
    """Para «Alertas que da…»: si la regla, en estas cámaras, hoy no puede saltar y por qué ("" = sí puede)."""
    bad = [(c, w) for c in cams for w in [rule_blocked(rule, c, client)] if w]
    if not bad:
        return ""
    why = bad[0][1] + (" (y otros motivos)" if len({w for _, w in bad}) > 1 else "")
    if len(bad) == len(cams):
        return f"Hoy no puede saltar{' en ninguna' if len(cams) > 1 else ''}: {why}."
    names = ", ".join(c["name"] for c, _ in bad[:3]) + ("…" if len(bad) > 3 else "")
    return f"Hoy no puede saltar en {len(bad)} de las {len(cams)} ({names}): {why}."


TYPE_NAMES = {"salida_sin_pago": "Salida sin pago", "merodeo": "Merodeo", "zona_restringida": "Zona restringida",
              "fuera_de_horario": "Fuera de horario", "alarma_dvr": "Alarma del grabador",
              "hurto_ia": "Posible hurto (IA de movimientos)",  # core.rules.HURTO_IA (la IA de «Entrenar IA hurtos»)
              # plan «Violencia y acoso» (core/agresion.py)
              "agresion": "Posible violencia o acoso", "caida": "Persona en el piso",
              "intimidacion": "Posible intimidación",  # plan «Prevenir acoso» (21 dic)
              **GESTURE_NAMES}  # gestos de ocultamiento (postura): «Mano al bolsillo», «Mano dentro de la ropa»…
# en la lista de «Alertas» (22 dic: «Mano dentro de la ropa» quedaba cortado en «Mano dentro de»)
TYPE_SHORT = {**TYPE_NAMES, "mano_ropa": "Mano en la ropa", "hurto_ia": "Hurto (IA)", "agresion": "Violencia/acoso",
              "intimidacion": "Intimidación", "alarma_dvr": "Alarma grabador"}
LABEL_NAMES = {"hurto": "Hurto", "sospechoso": "Sospechoso", "normal": "Normal", "falso_positivo": "Falsa alarma"}
LABEL_KEYS = {"1": "hurto", "2": "sospechoso", "3": "normal", "4": "falso_positivo"}
# en una agresión o una caída (plan «Violencia y acoso») la etiqueta «hurto» quiere decir «pasó de verdad»
SECURITY_TYPES = ("agresion", "caida", "intimidacion")
SECURITY_LABELS = {"hurto": "Confirmada", "sospechoso": "Dudosa"}


def needs_zones(measures) -> bool:
    """¿A una cámara que mide esto le hacen falta zonas? Los planes de agresiones («Violencia y acoso», «Prevenir
    acoso») miran toda la imagen: una cámara que mide solo eso anda sin marcarle nada."""
    return bool(set(measures or ()) - set(SECURITY_PLANS))


def private_text(cam: dict) -> str:
    """El renglón del detalle de una cámara de identidad reservada: qué quiere decir y si quien la analiza ya tapa
    las caras (lo dice la máquina en su estado; `faces_ok`)."""
    if cam.get("faces_ok"):
        how = "✔ La máquina ya las tapa."
    elif cam.get("analyzed"):
        how = ("⚠ La máquina todavía no avisó que las tapa: hasta que se actualice (cada noche) esta cámara no se "
               "analiza ni se le guarda nada.")
    else:
        how = ""
    return f"{PRIVATE_NOTE} {how}".strip()


def label_name(label: str | None, event_type: str | None = None, default: str = "Sin revisar") -> str:
    """Cómo se muestra la revisión de una alerta («Hurto»; en una agresión, «Confirmada»)."""
    if not label:
        return default
    if event_type in SECURITY_TYPES and label in SECURITY_LABELS:
        return SECURITY_LABELS[label]
    return LABEL_NAMES.get(label, label)
ZONE_NAMES = {"shelf": "Góndola", "aisle": "Pasillo", "checkout": "Caja", "exit": "Salida", "restricted": "Restringida",
              "entrance": "Entrada (conteo)", "pump": "Surtidor", "shop": "Tienda", "staff": "Personal (empleados)",
              "table": "Mesa (gastronomía)"}
ZONE_COLORS = {"shelf": "#ffc800", "aisle": "#78ffff", "checkout": "#00c800", "exit": "#0096ff", "restricted": "#ff3030",
               "entrance": "#c800ff", "pump": "#ff7800", "shop": "#00c8c8", "staff": "#8a8a8a", "table": "#c86e28"}
# zona Entrada: hacia dónde se mueve en la imagen quien ENTRA al local (así se cuentan aparte los que salen)
DOOR_NAMES = {"abajo": "Entran hacia abajo ↓", "arriba": "Entran hacia arriba ↑", "derecha": "Entran hacia la derecha →",
              "izquierda": "Entran hacia la izquierda ←", "": "Sin sentido (cuenta a todos)"}
DOOR_ARROWS = {"abajo": (0, 1), "arriba": (0, -1), "derecha": (1, 0), "izquierda": (-1, 0)}
ALARM_TYPES = {"VMD": "Movimiento", "fielddetection": "Intrusión", "linedetection": "Cruce de línea",
               "regionEntrance": "Entrada a zona", "regionExiting": "Salida de zona"}
TUNING_NAMES = {"sin_ajustar": "—", "en_ajuste": "En ajuste", "aprobada": "✔ Aprobada"}
STATE_NAMES = {"escuchando": "Escuchando alarmas", "en_linea": "En línea", "sin_conexion": "Sin conexión",
               "reconectando": "Reconectando", "error": "Error", "iniciando": "Iniciando", "detenida": "Detenida",
               "fuera_de_horario": "Local cerrado (no se mira)"}


def fmt_counts(d: dict | None) -> str:
    """«hoy · 7 días · sin revisar» de alertas."""
    if not d:
        return "0 · 0 · 0"
    return f"{d.get('today', 0)} · {d.get('week', 0)} · {d.get('unreviewed', 0)}"


def group_text(e: dict) -> str:
    """Una alerta que lleva el mismo video que otras (el servidor las manda como una, con `group`): cuántas, en qué
    segundo del clip y que se etiquetan juntas (7 dic: los técnicos veían «el mismo clip repetido» abajo de la que
    acababan de etiquetar)."""
    group = [m for m in e.get("group") or [] if isinstance(m, dict)]
    if len(group) < 2:
        return ""
    people = {m.get("track_id") for m in group}
    who = f" de la persona #{group[0].get('track_id')}" if len(people) == 1 and group[0].get("track_id") else ""
    secs = sorted(float(m["clip_offset_s"]) for m in group if isinstance(m.get("clip_offset_s"), (int, float)))
    at = ""
    if len(secs) == len(group):
        marks = [f"{int(s) // 60}:{int(s) % 60:02d}" for s in secs]
        at = " en el " + ", ".join(marks[:-1]) + " y " + marks[-1]
    return f"\nEn este video hay {len(group)} alertas{who}{at} (en rojo en la barra): la etiqueta queda en todas."


KEY_REPEAT_S = 1.2  # la misma tecla otra vez en menos que esto, sin haberla soltado: es la repetición sola
LABEL_MIN_SHOWN_S = 0.3  # una alerta que apareció hace menos que esto no se marca (la tecla quedó apretada)
CLIPS_KEPT = 40  # clips de alertas ya vistas que quedan en la carpeta temporal de esta PC (los demás se borran)
CLIP_MAY_CHANGE_S = 20 * 60.0  # hasta cuándo puede llegar el clip del grabador de una alerta (se le pide por 10 min)
# lo que cambia en una alerta cuando le llega un clip (el suyo, o el del grabador en lugar del de la máquina)
CLIP_KEYS = ("clip_url", "clip_source", "clip_rev", "clip_offset_s", "group")


def alert_age_s(e: dict, now: datetime | None = None) -> float | None:
    """Hace cuántos segundos fue la alerta (None si no se sabe)."""
    try:
        at = datetime.fromisoformat(str(e.get("occurred_at") or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    return ((now or datetime.now(timezone.utc)) - at).total_seconds()


def asks_recorder(cam: dict | None) -> bool:
    """¿La máquina le pide el clip al grabador de esta cámara? (Sin saber la cámara, se supone que sí.) Con un link
    pegado tal cual, nunca: el clip sale del video que llega. En una cámara de identidad reservada, tampoco: el clip
    es siempre el que arma la máquina, con las caras tapadas."""
    return cam is None or (bool(cam.get("nvr_clips", True)) and not cam.get("has_source_url")
                           and not cam.get("private"))


def clip_may_change(e: dict | None, cam: dict | None = None, now: datetime | None = None) -> bool:
    """¿A esta alerta le puede llegar todavía un clip (el suyo, o el del grabador en lugar del de la máquina)? Las
    máquinas mandan primero el que arman con lo que analizaron y, cuando el grabador entrega la grabación de ese rato
    (se le pide al minuto, a los 2, a los 3…), la reemplazan. `cam`: su cámara, si se sabe (si no le pide el clip al
    grabador, el de la máquina es el definitivo)."""
    if not e:
        return False
    age = alert_age_s(e, now)
    if age is None or age > CLIP_MAY_CHANGE_S:
        return False
    if not e.get("clip_url"):
        return True
    return e.get("clip_source") == "buffer" and asks_recorder(cam)


def clip_note(e: dict, cam: dict | None = None, now: datetime | None = None) -> str:
    """De dónde viene el video de la alerta, para el renglón de la descripción: el del grabador (la grabación de
    verdad: más nítida) o el que armó la máquina (desde el 21 dic con todos los cuadros que mandó la cámara, al ancho
    de siempre; antes, unas 5 imágenes por segundo), y si todavía puede llegar el del grabador."""
    src = e.get("clip_source")
    if not e.get("clip_url") or src not in ("nvr", "buffer"):
        return ""
    if src == "nvr":
        return "  ·  Video del grabador."
    waits = cam is not None and asks_recorder(cam) and clip_may_change(e, cam, now)
    return "  ·  Video armado por la máquina" + (
        ": si el grabador entrega el suyo (más nítido), se cambia solo en unos minutos." if waits else ".")


def clip_file(e: dict) -> Path:
    """Dónde queda en esta PC el clip bajado de una alerta: uno por versión del clip (el del grabador, que reemplaza
    al de la máquina, es otro archivo; con el nombre de siempre para la primera, así vale lo ya bajado)."""
    from .alerta_video import clip_key
    eid, rev = clip_key(e)
    return Path(tempfile.gettempdir()) / (f"vigia_clip_{eid}.mp4" if rev <= 1 else f"vigia_clip_{eid}_{rev}.mp4")


def trim_clip_files(keep: int = CLIPS_KEPT, folder: Path | None = None) -> int:
    """Borra de la carpeta temporal los clips de alertas bajados hace más tiempo (quedan los `keep` más nuevos) y las
    bajadas que quedaron a medias hace más de 10 minutos. Devuelve cuántos borró. Uno que está abierto (Windows no
    deja borrarlo) queda para la próxima."""
    folder = folder or Path(tempfile.gettempdir())
    gone = 0
    try:
        clips = sorted(folder.glob("vigia_clip_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        parts = [p for p in folder.glob("vigia_clip_*.part") if time.time() - p.stat().st_mtime > 600]
    except OSError:
        return 0
    for p in clips[max(0, keep):] + parts:
        try:
            p.unlink()
            gone += 1
        except OSError:
            pass
    return gone


def fmt_date(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return dt.astimezone().strftime("%d/%m %H:%M")
    except ValueError:
        return iso


def _hours_min(s: int) -> str:
    """«1 h 12 min» (de 1 h 59 min 40 s no sale «1 h 60 min»: redondea a «2 h 0 min»)."""
    h, m = s // 3600, round((s % 3600) / 60)
    if m == 60:
        h, m = h + 1, 0
    return f"{h} h {m} min"


def fmt_dur(s: float) -> str:
    s = round(s or 0)
    if s >= 3600:
        return _hours_min(s)
    return f"{round(s / 60)} min" if s >= 90 else f"{s} s"


def fmt_clock(s: float | None) -> str:
    """Un tiempo de espera o de un puesto como reloj: «0:45», «1:20», «12:05»; de una hora o más, «1 h 12 min» (lo
    mismo que la web y el reporte en PDF). Sin dato, «—»."""
    if s is None:
        return "—"
    s = max(0, round(s))
    return _hours_min(s) if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def fmt_minutes(s: float | None) -> str:
    """Un rato largo dicho en una frase: «12 min», «menos de 1 min» o «1 h 12 min» (como el PDF)."""
    if not s:
        return "0 min"
    if s < 30:
        return "menos de 1 min"
    m = int(s / 60 + 0.5)  # (round() redondea 30 s a «0 min»)
    return _hours_min(m * 60) if m >= 60 else f"{m} min"


def fmt_dec(x: float | None, nd: int = 1) -> str:
    """Un número con decimales con coma, como se escribe acá: 1,4."""
    return "—" if x is None else f"{x:.{nd}f}".replace(".", ",")


def parse_moment(text: str) -> float:
    """«0:16», «1:05», «16» o «1:05.5» → segundos del clip. ValueError (en castellano) si no se entiende."""
    t = (text or "").strip().replace(",", ".")
    try:
        parts = [float(x) for x in t.split(":")]
    except ValueError as exc:
        raise ValueError(f"«{text}» no es un momento: escribilo como minutos:segundos (ej. 0:16)") from exc
    if not parts or len(parts) > 3 or any(p < 0 for p in parts):
        raise ValueError(f"«{text}» no es un momento: escribilo como minutos:segundos (ej. 0:16)")
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def vlc_link(brand: str, host: str, port: str | int, user: str, password: str, channel: str | int,
             stream: str = "sub") -> str:
    """El link RTSP (el que se pega en VLC) armado con los datos del formulario de la cámara, como lo arma la máquina
    (agent/hikvision.py y agent/dahua.py). Usuario y clave van codificados: una «@» o «:» en la clave no rompe el link."""
    from urllib.parse import quote
    host, user = (host or "").strip(), (user or "").strip()
    if not host:
        return ""
    auth = f"{quote(user, safe='')}:{quote(password or '', safe='')}@" if user else ""
    ch = str(channel or "1").strip() or "1"
    base = f"rtsp://{auth}{host}:{str(port or 554).strip() or 554}"
    if brand == "dahua":
        return f"{base}/cam/realmonitor?channel={ch}&subtype={0 if stream == 'main' else 1}"
    return f"{base}/Streaming/Channels/{ch}{'01' if stream == 'main' else '02'}"


def parse_channels(text: str) -> list[int]:
    """«4», «1-8» o «1, 2, 5» → [canales]. ValueError (en castellano) si no se entiende."""
    out: list[int] = []
    for part in (text or "").replace(";", ",").split(","):
        part = part.strip().replace(" a ", "-")
        if not part:
            continue
        lo, _, hi = part.partition("-")
        try:
            a, b = int(lo), int(hi or lo)
        except ValueError as exc:
            raise ValueError(f"«{part}» no es un canal (ej. 4 · 1-8 · 1, 2, 5)") from exc
        if not 1 <= a <= b <= 256:
            raise ValueError(f"«{part}»: los canales van de 1 a 256")
        out += [c for c in range(a, b + 1) if c not in out]
    if not out:
        raise ValueError("Falta el canal (ej. 4 · 1-8 · 1, 2, 5)")
    if len(out) > 64:
        raise ValueError("Como mucho 64 canales por vez")
    return out


def door_text(b: dict, staff: bool = False) -> str:
    """Cuánta gente entró, de un cubo de métricas (total, día u hora): lo cuenta la línea de entrada (o una zona
    Entrada con sentido, de las de antes)."""
    if b.get("door"):
        return (f"Entraron {b.get('entries', 0)} · salieron {b.get('exits', 0)}"
                + (f" · {b['staff_entries']} de personal descontados" if staff and b.get("staff_entries") else ""))
    if b.get("entries"):
        return (f"Pasaron por la entrada {b['entries']} (entrando o saliendo: falta marcarla como una línea con su "
                "flecha)")
    return ("Todavía no se cuenta la gente que entra: marcá la línea de entrada, con su flecha, en la cámara de la "
            "puerta.")


# ------------------------------------------------------------------ tiempo de espera y empleados
# (pedido del dueño, 3 nov: «medir el tiempo de espera promedio de las personas en una cierta zona, por ejemplo
# mostradores… y además seguir empleados como otra función de métricas»). Lo mide core/metrics.py; acá, los textos
# (los mismos que la web y el PDF), a partir de sus resúmenes `wait_stats` y `post_stats`.
LIMITS_TEXT = ("Límites: reconoce a los empleados solo por su zona «Personal» o por el horario; no sabe quién es quién ni "
               "los sigue de una cámara a otra; quien pisa el puesto cuenta como «alguien en el puesto»; la espera es el "
               "tiempo en la zona marcada (si incluye donde se atiende, incluye la atención).")
NO_POSTS_TEXT = ("Sin datos de los puestos: hace falta la zona «Personal (empleados)» en las cámaras (detrás del "
                 "mostrador, la caja por dentro) y que la máquina que las analiza esté actualizada (se actualiza al "
                 "reiniciarla). A los empleados se los reconoce por esa zona o porque llegan con el local cerrado.")


NO_STAFF_CAMERA_TEXT = ("Ninguna cámara mide «Seguimiento de empleados»: elegilo con el botón «Qué mide…» de las cámaras "
                        "(en «Clientes»; sin ninguna elegida, cambia todas las del cliente).")


def default_zone_name(ztype: str, zones: list[dict]) -> str:
    """El nombre que se le pone a una zona si no se escribió uno: «Góndola 2», «Caja 1» (antes «góndola_2»: salía así en
    el reporte del cliente). El primer número libre."""
    base = ZONE_NAMES[ztype].split()[0]
    used = {str(z.get("name") or "").strip().lower() for z in zones}
    n = 1
    while f"{base} {n}".lower() in used:
        n += 1
    return f"{base} {n}"


def zone_name_notes(zones: list[dict]) -> list[str]:
    """Los nombres de zona que no sirven para el reporte del cliente: «nombre»: por qué."""
    out = []
    for z in zones:
        why = zone_name_problem(z.get("name") or "", z.get("type"))
        if why:
            out.append(f"«{z.get('name') or ''}»: {why}")
    return out


def overlapping_waits(zones: list[dict]) -> tuple[str, str] | None:
    """Dos zonas que miden la espera y se pisan (un vértice de una adentro de la otra, o se cruzan sus bordes): el mismo
    cliente contaría en las dos. Devuelve sus nombres o None."""
    from core.geometry import point_in_polygon

    def cross(a, b, c, d) -> bool:
        def side(p, q, r):
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0

    waits = [z for z in zones if z.get("wait") and len(z.get("polygon") or []) >= 3]
    for i, a in enumerate(waits):
        for b in waits[i + 1:]:
            pa, pb = [tuple(p) for p in a["polygon"]], [tuple(p) for p in b["polygon"]]
            if any(point_in_polygon(*p, pb) for p in pa) or any(point_in_polygon(*p, pa) for p in pb) or any(
                    cross(pa[k], pa[(k + 1) % len(pa)], pb[m], pb[(m + 1) % len(pb)])
                    for k in range(len(pa)) for m in range(len(pb))):
                return a["name"], b["name"]
    return None


def has_waits(b: dict | None) -> bool:
    """El cubo tiene algo de tiempo de espera (alguna zona de espera mirada o con esperas)."""
    return any((w or {}).get("n") or (w or {}).get("obs_s") for w in ((b or {}).get("waits") or {}).values())


def wait_lines(name: str, st: dict) -> list[str]:
    """La espera en una zona (`core.metrics.wait_stats`): esperas, promedio, máximo, cuántos esperaron más de 5 y de
    10 minutos y la fila; si la cámara tiene zona de personal, otro renglón con el rato con clientes esperando y nadie
    en el puesto y cuántos se fueron sin que hubiera nadie."""
    n = st.get("n") or 0
    if not n:
        head = f"{name}: nadie esperó todavía ({WAIT_MIN_SECONDS:g} s o más en la zona)"
    else:
        over = st.get("over") or {}
        head = (f"{name}: {n} espera{'s' if n != 1 else ''} · promedio {fmt_clock(st.get('avg_s'))} · máximo "
                f"{fmt_clock(st.get('max_s'))} · más de 5 min: {over.get(300, 0)} · más de 10 min: {over.get(600, 0)}")
    if st.get("queue_avg") is not None:
        head += f" · fila promedio {fmt_dec(st['queue_avg'])}, máxima {st.get('queue_max', 0)}"
    lines = [head]
    if st.get("staffed"):
        lines.append(f"con clientes esperando y nadie en su puesto (la zona de personal más cercana): "
                     f"{fmt_minutes(st.get('unattended_s'))} · se fueron sin que hubiera nadie: "
                     f"{st.get('left_alone') or 0}")
    return lines


def wait_section(b: dict | None) -> list[str]:
    """Todas las zonas de espera de un cubo (total, día u hora), por nombre; el segundo renglón de cada una, sangrado."""
    out: list[str] = []
    for name, w in sorted(((b or {}).get("waits") or {}).items()):
        first, *rest = wait_lines(name, wait_stats(w))
        out += [first] + ["  " + line for line in rest]
    return out


def post_text(name: str, st: dict) -> str:
    """Un puesto (zona de personal, `core.metrics.post_stats`): qué parte del tiempo hubo alguien, cuánto estuvo sin
    nadie y cuánta gente hubo (promedio y máximo)."""
    if st.get("covered_pct") is None:
        return f"{name}: sin datos todavía"
    return (f"{name}: cubierto {st['covered_pct']:.0f} % · sin nadie {fmt_clock(st.get('uncovered_s') or 0)} · "
            f"en el puesto: promedio {fmt_dec(st.get('avg_people') or 0)}, máximo {st.get('max', 0)}")


def staff_lines(b: dict | None, hint: bool = True) -> list[str]:
    """Lo de los empleados de un cubo (plan «Seguimiento de empleados»): cada puesto, cuántos se vieron a la vez (por
    cámara: el promedio sobre lo que miró cada cámara, `staff_obs_s`) y dónde pasan el tiempo (las 6 zonas con más). Sin
    puestos y con `hint`, cómo marcarlos (o que la máquina todavía no lo mide)."""
    b = b or {}
    posts = [(name, post_stats(p)) for name, p in sorted((b.get("posts") or {}).items())]
    posts = [(name, st) for name, st in posts if st["obs_s"]]
    lines = [post_text(name, st) for name, st in posts]
    watched = b.get("staff_obs_s") or 0.0  # segundos mirados, sumando cámaras (0: la máquina no lo mide todavía)
    if watched:
        lines.append(f"Empleados a la vista (por cámara): promedio {fmt_dec((b.get('staff_s') or 0.0) / watched)}, "
                     f"máximo {b.get('staff_max', 0)} a la vez")
    dwell = sorted(((n, s) for n, s in (b.get("staff_dwell") or {}).items() if (s or 0) > 0), key=lambda kv: -kv[1])
    if dwell:
        lines.append("Dónde pasan el tiempo: " + " · ".join(f"{n} {fmt_clock(s)}" for n, s in dwell[:6]))
    if not posts and hint:
        lines.append(NO_POSTS_TEXT)
    return lines


def zone_extra_text(z, zc: dict | None) -> str:
    """La columna «Espera / puesto» de «Personas por zona» (`MetricsCollector.live_counts` de una zona): la que mide la
    espera, «esperando 2 · prom. 1:20» (el máximo se ve en la imagen); la de personal, «cubierto 90 %». `z`: la zona
    (core.rules.Zone)."""
    zc = zc or {}
    if z.type == "staff":
        pct = zc.get("covered_pct")
        return f"cubierto {pct:.0f} %" if pct is not None else ""
    if z.type == "table":
        tb = zc.get("table") or {}
        text = f"ocupada hace {fmt_clock(tb['for_s'])}" if tb.get("busy") else "libre"
        if tb.get("avg_s") is not None:
            text += f" · prom. {fmt_clock(tb['avg_s'])}"
        if tb.get("attend_avg_s") is not None:
            text += f" · atención {fmt_clock(tb['attend_avg_s'])}"
        return text
    w = zc.get("wait") if getattr(z, "wait", False) else None
    if w is None:
        return ""
    text = f"esperando {w.get('now', 0)}"
    if w.get("avg_s") is not None:
        text += f" · prom. {fmt_clock(w['avg_s'])}"
    return text


NO_TABLES_TEXT = ("Sin datos de las mesas: hace falta marcar cada mesa con la zona «Mesa» (✎ Marcar zonas: la mesa con sus "
                  "sillas) en una cámara que mida «Gastronomía», y que la máquina que la analiza esté actualizada (se "
                  "actualiza al reiniciarla).")
TABLES_LIMITS_TEXT = ("Mesas: una ocupación va desde que un cliente lleva 10 s en la mesa hasta que queda vacía un minuto "
                      "(si duró un minuto o más). «Atención» es la primera vez que alguien se acerca a la mesa ya ocupada "
                      "y se va; «entrega» es la segunda: no se ve qué lleva el mozo en la mano, es una estimación. Donde "
                      "se pide en el mostrador no hay visitas.")


def table_text(name: str, st: dict) -> str:
    """Una mesa (`core.metrics.table_stats`): veces que se ocupó, promedio en la mesa, % ocupada, comensales, y cuánto
    tardaron la atención y la entrega estimada."""
    if not st["n"]:
        pct = f" · ocupada {st['occupied_pct']:.0f} %" if st.get("occupied_pct") else ""
        return f"{name}: sin ocupaciones{pct}"
    text = (f"{name}: {st['n']} {'vez' if st['n'] == 1 else 'veces'} · en la mesa {fmt_clock(st['avg_s'])} en promedio "
            f"(máx. {fmt_clock(st['max_s'])})")
    if st.get("occupied_pct") is not None:
        text += f" · ocupada {st['occupied_pct']:.0f} %"
    if st.get("party_avg"):
        text += f" · {fmt_dec(st['party_avg'])} comensales"
    text += ("\n  atención " + (f"{fmt_clock(st['attend_avg_s'])} (máx. {fmt_clock(st['attend_max_s'])})"
                                if st["attend_n"] else "—")
             + " · entrega estimada " + (fmt_clock(st["serve_avg_s"]) if st["serve_n"] else "—")
             + (f" · sin atención: {st['no_visit']}" if st["no_visit"] else ""))
    return text


def table_lines(b: dict | None) -> list[str]:
    """Las mesas de un cubo (plan «Gastronomía»): primero todas juntas, después cada una."""
    tables = sorted(((b or {}).get("tables") or {}).items())
    tables = [(n, table_stats(x)) for n, x in tables]
    tables = [(n, st) for n, st in tables if st["n"] or st["obs_s"]]
    if not tables:
        return []
    out: list[str] = []
    if len(tables) > 1:
        from core.metrics import _merge_stats, new_table
        agg = new_table()
        for n, _ in tables:
            agg = _merge_stats(agg, b["tables"][n] or {}, new_table())
        first, *rest = table_text(f"Todas las mesas ({len(tables)})", table_stats(agg)).split("\n")
        out += [first] + rest
    for n, st in tables:
        out += table_text(n, st).split("\n")
    return out


def table_zone_missing(cam: dict, client: dict | None) -> bool:
    """La cámara mide gastronomía pero no tiene ninguna zona «Mesa»."""
    return "gastronomia" in camera_measures(cam, client) and not any(
        (z or {}).get("type") == "table" for z in cam.get("zones") or [])


def staff_zone_missing(cam: dict, client: dict | None) -> bool:
    """La cámara mide empleados pero no tiene zona «Personal»: así no mide puestos (a los empleados se los reconoce por
    esa zona o por el horario)."""
    return "empleados" in camera_measures(cam, client) and not any(
        (z or {}).get("type") == "staff" for z in cam.get("zones") or [])


# ------------------------------------------------------------------ el reporte, antes de mandarlo (19 dic)
# Jorge revisó los PDF de dos clientes y encontró números imposibles («276.410 autos en una semana»), instrucciones de
# configuración en el reporte del cliente y nombres desprolijos. Desde ahí: el reporte muestra solo lo que no se cuenta
# dos veces y solo de lo que está configurado; lo que falta se le dice al equipo, acá y en la web (`core/calidad.py`),
# y con algo de eso pendiente el PDF sale solo como borrador interno.
REPORT_PLANS = {"comercio", "estacion", "empleados", "gastronomia"}  # los que salen en el reporte de métricas


def camera_check_rows(cams: list[dict], client: dict | None) -> list[dict]:
    """Las cámaras de un cliente, como las pide `core.calidad.report_check`."""
    return [{"id": x.get("id"), "name": x.get("name") or "", "zones": x.get("zones") or [],
             "measures": camera_measures(x, client), "analyzed": bool(x.get("analyzed")), "has_data": None}
            for x in cams]


def local_report_check(client: dict | None, cams: list[dict]) -> dict:
    """La revisión del reporte con lo que la app ya tiene (sin pedirle nada al servidor): sirve para avisar mientras se
    configura. La del servidor (`/api/metrics` → `check`) además sabe qué cámaras no mandaron datos."""
    return report_check(client_plans(client), camera_check_rows(cams, client), (client or {}).get("report_skip") or [])


def check_summary(check: dict | None) -> tuple[str, bool]:
    """Un renglón para la cabecera del cliente: (texto, está listo)."""
    blockers = (check or {}).get("blockers") or []
    if not blockers:
        return "Reporte: ✔ listo para mandarle al cliente", True
    first = blockers[0]["text"].split(":")[0].rstrip(".")
    more = f" y {len(blockers) - 1} más" if len(blockers) > 1 else ""
    return f"Reporte: ⚠ todavía no se le puede mandar al cliente · {first}{more} (ver «Métricas»)", False


def check_lines(check: dict | None) -> list[str]:
    """Lo que falta antes de mandarle el reporte al cliente, para la ventana «Métricas» (solo lo ve el equipo)."""
    check = check or {}
    blockers = check.get("blockers") or []
    warnings = [x for x in check.get("warnings") or [] if not x.get("skipped")]
    if not blockers and not warnings:
        return ["REPORTE: ✔ listo para mandarle al cliente.", ""]
    lines = [f"ANTES DE MANDARLE EL REPORTE AL CLIENTE: falta arreglar {len(blockers)} cosa"
             f"{'' if len(blockers) == 1 else 's'} (mientras tanto el PDF sale solo como borrador interno)"
             if blockers else "REPORTE: se puede mandar. Para mirar antes:"]
    for mark, items in (("✘", blockers), ("•", warnings)):
        for x in items:
            lines.append(f"  {mark} {x['text']}")
            if x.get("fix"):
                lines.append(f"      {x['fix']}")
    return lines + [""]


def check_message(name: str, check: dict | None) -> str:
    """El mensaje cuando se pide el PDF de un cliente al que le falta configurar."""
    blockers = (check or {}).get("blockers") or []
    body = "\n".join(f"• {x['text']}" for x in blockers[:8]) + (f"\n• y {len(blockers) - 8} más" if len(blockers) > 8 else "")
    return (f"El reporte de «{name}» todavía no se le puede mandar al cliente:\n\n{body}\n\n"
            "Cómo se arregla cada cosa está en «Métricas» de ese cliente.\n\n"
            "¿Bajarlo igual como BORRADOR INTERNO? Sale marcado en cada página y con esta lista adelante: "
            "no es para el cliente.")


def vehicles_text(b: dict, shop: bool = True) -> str | None:
    """Los vehículos de un cubo (total, día o cámara): los que llegaron y pararon en un surtidor (`core/paradas.py`).
    None si no hay conteo (cubos de antes del 19 dic, o sin surtidores marcados)."""
    stats = pump_stats(_sum_pumps(b))
    n = int(b.get("pump_vehicles") or 0)
    if not n and not stats["obs_s"]:
        return None
    text = f"Vehículos en los surtidores: {n}"
    if n:
        text += f" · tiempo en el surtidor {fmt_clock((b.get('vehicles_dwell_s') or 0.0) / n)}"
    if stats["wait_n"]:
        text += f" · hasta la atención (estimado) {fmt_clock(stats['wait_avg_s'])}"
    if stats["unattended"]:
        text += f" · sin que se acercara nadie {stats['unattended']}"
    if shop and b.get("shop_visits"):
        text += f" · pasaron a la tienda {b['shop_visits']}"
    return text


def _sum_pumps(b: dict) -> dict:
    out: dict = {}
    for x in (b.get("pumps") or {}).values():
        for k, v in (x or {}).items():
            if isinstance(v, (int, float)) and k != "max_s":
                out[k] = out.get(k, 0) + v
    return out


NO_VEHICLES_TEXT = ("Vehículos: todavía sin conteo. Se cuentan los que llegan y paran en una zona «Surtidor» (desde el "
                    "19 dic; lo de antes sumaba el mismo vehículo muchas veces y ya no se muestra).")


def zone_share_lines(b: dict) -> list[str]:
    """Dónde está la gente: qué parte del tiempo de gente se llevó cada zona (no «visitas»: la misma persona contaba
    de nuevo cada vez que el seguimiento la perdía)."""
    zones = [(n, z) for n, z in (b.get("zones") or {}).items() if z.get("dwell_s")]
    total = sum(z["dwell_s"] for _n, z in zones)
    if not total:
        return []
    zones.sort(key=lambda kv: -kv[1]["dwell_s"])
    return [f"    {n}: {100 * z['dwell_s'] / total:.0f} %" for n, z in zones]


def metrics_text(c: dict, today: dict, week: dict) -> str:
    """El texto de «Métricas» de un cliente con lo de hoy y lo de los últimos 7 días (`/api/metrics` con days=1 y 7):
    primero lo que falta para poder mandarle el reporte (solo lo ve el equipo); después la gente que entró, los
    vehículos en los surtidores, dónde está la gente y qué suma cada cámara; y, según sus planes, el tiempo de espera
    («Métricas de comercio», si alguna zona lo mide) y los empleados («Seguimiento de empleados»)."""
    t, w = today["total"], week["total"]
    plans = client_plans(c)
    est = "estacion" in (c.get("plans") or [])
    shop = ((week.get("check") or {}).get("has") or {}).get("shop", True)
    # Sin «personas vistas» ni sumas de vehículos de todas las cámaras: lo mismo se ve desde varias (y de nuevo si se
    # pierde y vuelve). La gente sale de la puerta (entraron / salieron) y los vehículos, de los surtidores.
    lines = check_lines(week.get("check")) if "check" in week else []
    doors = "comercio" in plans or any(b.get("door") or b.get("entries") for b in (t, w))  # (una estación sola no la mide)
    lines += ["HOY"] + (["  " + door_text(t, staff=True)] if doors else [])
    if t.get("people"):
        lines += [f"  Máximo de personas al mismo tiempo (en una cámara): {t['people_max']}"]
    if est:
        lines += ["  " + (vehicles_text(t, shop) or NO_VEHICLES_TEXT)]
        for name, x in sorted((t.get("pumps") or {}).items()):
            st = pump_stats(x)
            if st["n"] or st["parked"] or st["static"]:
                lines.append(f"    {name}: {st['n']} vehículos, {fmt_clock(st['avg_s'])} en promedio"
                             + (f" · ocupado {st['occupied_pct']:.0f} %" if st["occupied_pct"] is not None else "")
                             + (f" · estacionados o quietos (no cuentan): {st['parked'] + st['static']}"
                                if st["parked"] + st["static"] else ""))
    share = zone_share_lines(t)
    if share:
        lines += ["", "  Dónde está la gente (parte del tiempo en cada zona):"] + share
    cams = today.get("by_camera") or []
    if len(cams) > 1 or any(cam.get("measures") for cam in cams):
        # cada cámara suma solo lo que mide (pedido del dueño, 2 nov): se ve qué aporta cada una
        own = c.get("plans") or []
        lines += ["", "  Por cámara (cada una suma lo que mide):"]
        for cam in cams:
            meas = cam.get("measures") or own
            parts = []
            if "comercio" in meas or "comercio" not in own:
                if cam.get("door") or cam.get("entries"):
                    parts.append(door_text(cam).lower())
                elif cam.get("people"):
                    parts.append(f"hasta {cam.get('people_max', 0)} personas a la vez")
                for zn, wz in sorted((cam.get("waits") or {}).items()):
                    st = wait_stats(wz)
                    if st["n"]:
                        parts.append(f"espera en {zn} {fmt_clock(st['avg_s'])} en promedio")
            if "estacion" in meas and est and cam.get("pumps"):
                parts.append(f"{cam.get('pump_vehicles', 0)} vehículos en sus surtidores")
            if "empleados" in meas and "empleados" in own:
                for pn, p in sorted((cam.get("posts") or {}).items()):
                    st = post_stats(p)
                    if st["covered_pct"] is not None:
                        parts.append(f"{pn} cubierto {st['covered_pct']:.0f} %")
            if "gastronomia" in meas and "gastronomia" in own:
                for tn, x in sorted((cam.get("tables") or {}).items()):
                    st = table_stats(x)
                    if st["n"]:
                        parts.append(f"{tn} {st['n']} {'vez' if st['n'] == 1 else 'veces'}, {fmt_clock(st['avg_s'])}")
            mide = " · ".join(PLAN_SHORT.get(p, p) for p in meas) or "nada"
            lines.append(f"    {cam['name']} (mide {mide}): {', '.join(parts) or 'sin datos que sumar'}")
    lines += ["", "ÚLTIMOS 7 DÍAS"]
    if w.get("door") or w.get("entries"):
        lines.append("  " + door_text(w))
    if est:
        lines.append("  " + (vehicles_text(w, shop) or NO_VEHICLES_TEXT))
    for d in week.get("by_day") or []:
        day = door_text(d) if d.get("door") or d.get("entries") else "sin conteo de la puerta" if doors else ""
        cars = f"{d['pump_vehicles']} vehículos en los surtidores" if est and d.get("pump_vehicles") else ""
        if day or cars:
            lines.append(f"    {d['date']}: " + ", ".join(x for x in (day[:1].lower() + day[1:], cars) if x))
    extra = False
    if "comercio" in plans and (has_waits(t) or has_waits(w)):
        extra = True
        lines += ["", f"TIEMPO DE ESPERA (cada cliente que estuvo {WAIT_MIN_SECONDS:g} s o más en la zona marcada)"]
        for title, b in (("Hoy", t), ("Últimos 7 días", w)):
            lines.append(f"  {title}:")
            lines += ["    " + line for line in (wait_section(b) if has_waits(b) else [])] or ["    sin esperas medidas"]
    if "empleados" in plans:
        extra = True
        lines += ["", "EMPLEADOS"]
        for title, b in (("Hoy", t), ("Últimos 7 días", w)):
            lines.append(f"  {title}:")
            lines += ["    " + line for line in staff_lines(b, hint=False)]
        cams_all = (today.get("by_camera") or []) + (week.get("by_camera") or [])
        if cams_all and all(isinstance(cam.get("measures"), list) for cam in cams_all) and not any(
                "empleados" in cam["measures"] for cam in cams_all):
            lines.append("  " + NO_STAFF_CAMERA_TEXT)  # el plan está, pero ninguna cámara lo mide
        elif not any(post_stats(p)["obs_s"] for p in (w.get("posts") or {}).values()):
            lines.append("  " + NO_POSTS_TEXT)  # (una sola vez, no en hoy y en la semana)
    if "gastronomia" in plans:
        lines += ["", "GASTRONOMÍA (MESAS)"]
        for title, b in (("Hoy", t), ("Últimos 7 días", w)):
            lines.append(f"  {title}:")
            lines += ["    " + line for line in table_lines(b)] or ["    sin datos de las mesas"]
        lines += ["", TABLES_LIMITS_TEXT if table_lines(w) else NO_TABLES_TEXT]
    if extra:
        lines += ["", LIMITS_TEXT]
    if est and (t.get("pump_vehicles") or w.get("pump_vehicles")):
        lines += ["", f"Vehículos: cuenta cada vehículo que llega y se queda parado {STOP_MIN_SECONDS:g} s o más en una "
                      "zona «Surtidor». No cuenta los que pasan, los estacionados ni el mismo dos veces. Cada surtidor "
                      "se marca en una sola cámara, sobre el lugar donde para el vehículo. Todavía sin comparar con un "
                      "conteo a mano: conviene contar 30 minutos en la playa y compararlo."]
    if not t.get("frames") and not w.get("frames"):
        lines += ["", "Todavía no hay datos: las métricas salen de las cámaras que se analizan (llegan cada 5 "
                      "minutos)."]
    return "\n".join(lines)


# ------------------------------------------------------------------ qué mide cada cámara
# Los planes los contrata el cliente (hurto, comercio, estación); cada cámara mide los que se le elijan (pedido del
# dueño, 2 nov: «una cámara de dentro del local puede medir métricas y una de afuera otra cosa»). En la cámara se guarda
# `plans` (None = como el cliente: todo lo contratado) y el servidor devuelve `measures` (lo que mide en efecto). Los
# números se suman por cliente.
def client_plans(client: dict | None) -> list[str]:
    """Los planes que contrató el cliente, en el orden de siempre (sin cliente, ninguno)."""
    if not client:
        return []
    have = client.get("plans") or ["hurto"]  # (como el servidor: sin planes guardados es de hurto)
    return [p for p in PLAN_NAMES if p in have]


def camera_measures(cam: dict, client: dict | None) -> list[str]:
    """Lo que mide la cámara en efecto: lo que dice el servidor (`measures`) o, si no lo manda, lo del cliente
    recortado por lo guardado en la cámara (como el servidor: si el cliente ya no tiene nada de lo elegido, nada)."""
    m = cam.get("measures")
    if isinstance(m, list):
        return [p for p in PLAN_NAMES if p in m]
    have = client_plans(client)
    saved = cam.get("plans")
    if saved is None:
        return have
    return [p for p in have if p in saved]


def plans_to_save(checked, cplans: list[str]) -> list[str] | None:
    """Lo que se manda como `plans` de la cámara a partir de las casillas: None si están todas (como el cliente),
    si no la lista. ValueError si no se marcó ninguna."""
    chosen = [p for p in cplans if p in checked]
    if cplans and not chosen:
        raise ValueError("Elegí al menos una cosa para medir.")
    return None if chosen == cplans else chosen


def measures_text(cam: dict, client: dict | None, short: bool = True) -> str:
    """Lo que mide la cámara, con nombres: «Hurto · Comercio» (o los nombres largos)."""
    m = camera_measures(cam, client)
    names = PLAN_SHORT if short else PLAN_NAMES
    txt = (" · " if short else ", ").join(names[p] for p in m)
    if not txt:  # el cliente ya no tiene nada de lo que se le eligió: hay que elegirle de nuevo
        return "nada" if short else "nada: el cliente ya no tiene lo que se le eligió (elegilo en «Editar»)"
    return txt if short else txt + (" (como el cliente)" if cam.get("plans") is None else "")


def plans_names(plans: list[str]) -> str:
    """«Detección de hurtos y Métricas de comercio»"""
    names = [PLAN_NAMES.get(p, p) for p in plans]
    return " y ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else (names[0] if names else "nada")


# ------------------------------------------------------------------ detección de personas de cada cámara
# Pedido del dueño (6 nov): «¿cómo puedo aumentar la facilidad o tolerancia para detectar personas? si están lejos no
# las cuenta». Cada cámara tiene una «Sensibilidad» (1 a 10; 5 = como siempre) y «Personas lejos» (la imagen se mira
# también en 4 partes agrandadas). Lo aplica el detector de cada PC o máquina (core/deteccion.py, core/detectors.tuned).
DETECTION_HELP = (f"{DEFAULT_SENSITIVITY} = normal. Más alta ve gente más chica o lejana, pero confunde más cosas con "
                  "personas. «Personas lejos» mira la imagen por partes: el detector trabaja unas "
                  f"{FAR_PASSES} veces más (en las máquinas cuenta como {FAR_WEIGHT} cámaras); rinde más con la "
                  "principal o la secundaria en 1280x720.")
FAR_LOAD_WARN = (f"Con «Personas lejos» esta cámara ocupa en la máquina de análisis lo de {FAR_WEIGHT} cámaras: fijate "
                 "en «Máquinas» que no quede apretada (o avisale a un administrador).")


def detection_from_form(sens_text, far) -> DetectionConfig:
    """La detección escrita en un formulario (la sensibilidad como texto, «Personas lejos» como casilla). ValueError en
    castellano si la sensibilidad no es un entero de 1 a 10."""
    try:
        s = int(str(sens_text).strip())
    except (TypeError, ValueError):
        raise ValueError(f"La sensibilidad va de {MIN_SENSITIVITY} a {MAX_SENSITIVITY}.") from None
    if not MIN_SENSITIVITY <= s <= MAX_SENSITIVITY:
        raise ValueError(f"La sensibilidad va de {MIN_SENSITIVITY} a {MAX_SENSITIVITY}.")
    return DetectionConfig(s, bool(far))


def camera_detection(cam: dict | None) -> DetectionConfig:
    """La detección guardada de la cámara (lo que manda el servidor en `detection`; un servidor viejo no lo manda: la
    de siempre)."""
    return DetectionConfig.from_dict((cam or {}).get("detection"))


def detection_text(cam: dict | None) -> str:
    """«» si la cámara detecta como siempre; si no, «sensibilidad 8 de 10 · personas lejos» (para el detalle)."""
    det = camera_detection(cam)
    return "" if det.is_default else det.describe()


def detection_pending(cam: dict | None) -> str:
    """Si la máquina que analiza la cámara todavía no usa la detección guardada (las máquinas toman el código nuevo
    recién al reiniciarse): el aviso para el detalle, o «». Lo dice el estado que manda la máquina (`detection`, lo que
    está aplicando): si no viene, es una máquina vieja; si difiere, todavía no pidió la configuración (≤ 60 s)."""
    cam = cam or {}
    st = cam.get("status") or {}
    if (not detection_text(cam) or not cam.get("analyzed") or (cam.get("mode") or "vivo") != "vivo"
            or st.get("state") != "en_linea"):
        return ""
    if "detection" not in st:
        return " (la máquina todavía no la aplica: la toma al reiniciarse)"
    if st.get("detection") != camera_detection(cam).describe():
        return " (la máquina la toma en menos de un minuto)"
    return ""


def detection_change(old: DetectionConfig, new: DetectionConfig) -> str:
    """Qué cambió de la detección de personas, en palabras (para la nota de la ventana de la cámara)."""
    both = new.far != old.far and new.sensitivity != old.sensitivity  # (las dos, más corto: entra en 2 renglones)
    parts = []
    if new.far != old.far:
        if not new.far:
            parts.append("sin «Personas lejos» (solo la imagen entera)")
        elif both:
            parts.append(f"«Personas lejos» (imagen entera y 4 partes: {FAR_PASSES} veces el trabajo)")
        else:
            parts.append(f"«Personas lejos» (la IA mira la imagen entera y en 4 partes: unas {FAR_PASSES} veces el "
                         "trabajo)")
    if new.sensitivity != old.sensitivity or not parts:
        conf = fmt_dec(new.conf, 2)
        parts.append(f"sensibilidad {new.sensitivity} de {MAX_SENSITIVITY} " + (
            f"(personas desde {conf} de confianza)" if both else
            f"(acepta personas con confianza desde {conf} de 1"
            f"{', como siempre' if new.sensitivity == DEFAULT_SENSITIVITY else ''})"))
    return " · ".join(parts)


# ------------------------------------------------------------------ API
def make_password(n: int = 10) -> str:
    """Clave fácil de dictar: sin letras que se confunden (l/1, O/0)."""
    import secrets
    abc = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "".join(secrets.choice(abc) for _ in range(n))


def slug_user(name: str) -> str:
    """Usuario sugerido a partir del nombre del cliente: «Súper Minas» → «superminas»"""
    import unicodedata
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())[:20]


def gzip_json(body: Any) -> bytes:
    """El cuerpo de un pedido como JSON comprimido con gzip (para `Api.post_gzip`): un clip de entrenamiento largo
    pasa en JSON los 4,5 MB que acepta Vercel y comprimido pesa la cuarta parte."""
    return gzip.compress(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8"), 6)


LABEL_DONE = {"hurto": "Hurto", "sospechoso": "Sospechoso", "normal": "Normal", "falso_positivo": "Falsa alarma"}
CLOUD_DONE = {"start": "Prendiendo la máquina…", "stop": "Apagando la máquina…", "reset": "Reiniciando la máquina…",
              "resume": "Prendiendo la máquina…"}


def action_message(method: str, path: str, body: Any = None) -> str | None:
    """El aviso «✔ …» de lo que el servidor acaba de confirmar (pedido del dueño, 17 nov: «avisos cuando guardo o
    edito: creado con éxito, editado, eliminado, y así para cada cosa»). None = no se avisa (lo que la app pide sola:
    latidos del vivo, pruebas de conexión, sesión)."""
    import re

    m, b = method.upper(), body if isinstance(body, dict) else {}
    p = path.split("?")[0].rstrip("/")

    def n_cams(word: str) -> str:
        k = len(b.get("camera_ids") or [])
        return f"{k} cámaras {word}s" if k > 1 else f"Cámara {word}"

    rules: list[tuple[str, str, Any]] = [
        ("POST", r"/api/clients", "Cliente creado"),
        ("PUT", r"/api/clients/\d+", "Cliente guardado"),
        ("DELETE", r"/api/clients/\d+", "Cliente eliminado"),
        ("PUT", r"/api/clients/\d+/hikconnect", "Clave de Hik-Connect guardada"),
        ("POST", r"/api/cameras", "Cámara creada"),
        ("PUT", r"/api/cameras/\d+", "Cámara guardada"),
        ("DELETE", r"/api/cameras/\d+", "Cámara eliminada"),
        ("PUT", r"/api/cameras/\d+/analysis", "Zonas y reglas guardadas"),
        ("POST", r"/api/cameras/delete", lambda: n_cams("eliminada")),
        ("POST", r"/api/cameras/analyze",
         lambda: (n_cams("puesta") + " a analizar") if b.get("analyze") else "Se dejó de analizar"),
        ("POST", r"/api/cameras/plans", "Qué mide: guardado"),
        ("POST", r"/api/cameras/alerts", "Alertas de la cámara guardadas"),
        ("POST", r"/api/cameras/names", "Nombres guardados"),
        ("POST", r"/api/cameras/\d+/tuning",
         lambda: "Cámara aprobada" if b.get("status") == "aprobada" else "Ajustes de la cámara guardados"),
        ("POST", r"/api/users", "Usuario creado"),
        ("PUT", r"/api/users/\d+", "Usuario guardado"),
        ("DELETE", r"/api/users/\d+", "Usuario eliminado"),
        ("PUT", r"/api/users/\d+/cameras", "Cámaras del usuario guardadas"),
        ("DELETE", r"/api/agents/\d+", "Máquina o PC quitada"),
        ("PATCH", r"/api/events/\d+",
         lambda: (f"Alerta marcada: {LABEL_DONE.get(b['label'], b['label'])}" if b.get("label")
                  else "Etiqueta de la alerta quitada") if "label" in b else "Alerta guardada"),
        ("POST", r"/api/events/\d+/report", "Aviso al cliente creado"),
        ("POST", r"/api/training/run", "Filtro de alertas entrenado"),
        ("POST", r"/api/training/ia/run", "IA de movimientos entrenada"),
        ("POST", r"/api/(training/ia/)?models/\d+/activate", "Modelo activado"),
        ("POST", r"/api/(training/ia/)?models/\d+/deactivate", "Modelo apagado"),
        ("POST", r"/api/training/clips", "Clip subido"),
        ("PUT", r"/api/training/clips/\d+", "Marcas del clip guardadas"),
        ("DELETE", r"/api/training/clips/\d+", "Clip eliminado"),
        ("POST", r"/api/training/samples", "Mandado al entrenamiento"),
        # «Entrenar objetos» (marcar cada foto no avisa: se marcan decenas seguidas y el renglón de abajo lo dice)
        ("POST", r"/api/objects", "Objeto creado"),
        ("PUT", r"/api/objects/\d+", "Objeto guardado"),
        ("DELETE", r"/api/objects/\d+", "Objeto eliminado"),
        ("DELETE", r"/api/objects/images/\d+", "Foto eliminada"),
        ("POST", r"/api/objects/\d+/train", "Entrenamiento pedido"),
        ("POST", r"/api/objects/\d+/prelabel", "Pre-marcado pedido"),
        ("POST", r"/api/objects/jobs/\d+/uploaded", "Video subido: lo toma una máquina"),
        ("POST", r"/api/objects/jobs/\d+/cancel", "Trabajo cancelado"),
        ("POST", r"/api/objects/versions/\d+/activate", "Versión activada"),
        ("POST", r"/api/objects/versions/\d+/deactivate", "Versión apagada"),
        ("PUT", r"/api/analysis", "Ajuste guardado"),
        ("POST", r"/api/analysis/pool-key", "Clave para máquinas nuevas creada"),
        ("PUT", r"/api/cloud/credentials", "Google Cloud conectado"),
        ("DELETE", r"/api/cloud/credentials", "Google Cloud desconectado"),
        ("POST", r"/api/cloud/action", lambda: CLOUD_DONE.get(str(b.get("action")), "Pedido a la nube hecho")),
        ("PUT", r"/api/me/password", "Clave cambiada"),
        ("POST", r"/api/me/password", "Clave cambiada"),
    ]
    for meth, pattern, text in rules:
        if meth == m and re.fullmatch(pattern, p):
            return text() if callable(text) else text
    return None


class ApiError(Exception):
    def __init__(self, msg: str, status: int = 0):
        super().__init__(msg)
        self.status = status


class Api:
    """Cliente de la API con la sesión de un usuario (cabecera Authorization: Bearer)."""

    def __init__(self, server: str, token: str | None = None, verify: bool | str = True):
        self.server = server.rstrip("/")
        self.http = httpx.Client(base_url=self.server, timeout=40.0, verify=verify, follow_redirects=True)
        self.verify = verify
        self.token = token
        self.user: dict | None = None
        # avisos de lo que se guardó (`action_message`): los pone el hilo que hizo el pedido y la ventana los muestra
        self.done: queue.Queue = queue.Queue()

    def set_token(self, token: str | None) -> None:
        self.token = token
        if token:
            self.http.headers["Authorization"] = f"Bearer {token}"
        else:
            self.http.headers.pop("Authorization", None)

    def _check(self, r: httpx.Response) -> Any:
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
                if isinstance(detail, list):  # error de validación de FastAPI
                    detail = "; ".join(f"{'.'.join(str(x) for x in d.get('loc', [])[1:])}: {d.get('msg')}" for d in detail)
            except ValueError:
                detail = r.text[:200]
            raise ApiError(str(detail or f"Error {r.status_code}"), r.status_code)
        if r.status_code == 204 or not r.content:
            return None
        ctype = r.headers.get("content-type", "")
        return r.json() if "json" in ctype else r.content

    def call(self, method: str, path: str, **kw) -> Any:
        try:
            res = self._check(self.http.request(method, path, **kw))
        except httpx.HTTPError as exc:
            raise ApiError(f"Sin conexión con el servidor ({type(exc).__name__})") from exc
        if method.upper() != "GET":
            try:
                msg = action_message(method, path, kw.get("json"))
            except Exception:  # noqa: BLE001 - un aviso nunca rompe lo que se guardó
                msg = None
            if msg:
                self.done.put(msg)
        return res

    def get(self, path: str, **params) -> Any:
        return self.call("GET", path, params={k: v for k, v in params.items() if v is not None})

    def post(self, path: str, body: Any = None) -> Any:
        return self.call("POST", path, json=body if body is not None else {})

    def post_gzip(self, path: str, data: bytes) -> Any:
        """POST de un JSON ya comprimido con gzip (`gzip_json`), con «Content-Encoding: gzip»: el servidor lo
        descomprime (POST /api/training/clips acepta hasta 40 MB descomprimido)."""
        return self.call("POST", path, content=data,
                         headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})

    def put(self, path: str, body: Any) -> Any:
        return self.call("PUT", path, json=body)

    def patch(self, path: str, body: Any) -> Any:
        return self.call("PATCH", path, json=body)

    def delete(self, path: str) -> Any:
        return self.call("DELETE", path)

    def download(self, path: str) -> bytes:
        """Baja un archivo de la API (sigue la redirección a la URL firmada del almacenamiento)."""
        r = self.http.get(path)
        if r.status_code >= 400:
            raise ApiError(f"No se pudo bajar el archivo ({r.status_code})", r.status_code)
        return r.content

    def upload(self, url: str, data: bytes, content_type: str) -> None:
        """Sube un archivo a una URL firmada del almacenamiento (directo, sin pasar por Vercel: no acepta más de 4,5
        MB). Una dirección «/…» es el almacenamiento local del servidor (desarrollo)."""
        headers = {"Content-Type": content_type, "x-upsert": "true"}
        try:
            if url.startswith("/"):
                r = self.http.put(url, content=data, headers=headers)
            else:  # (sin la sesión: la URL firmada ya trae el permiso)
                r = httpx.put(url, content=data, headers=headers, timeout=120.0, verify=self.verify)
        except httpx.HTTPError as exc:
            raise ApiError(f"No se pudo subir el archivo ({type(exc).__name__})") from exc
        if r.status_code >= 400:
            raise ApiError(f"No se pudo subir el archivo ({r.status_code})", r.status_code)

    def upload_file(self, url: str, path: str | Path, content_type: str) -> None:
        """Como `upload`, pero lee el archivo de a pedazos (un video de cientos de MB no se carga entero en memoria)."""
        headers = {"Content-Type": content_type, "x-upsert": "true",
                   "Content-Length": str(Path(path).stat().st_size)}
        try:
            with open(path, "rb") as fh:
                if url.startswith("/"):
                    r = self.http.put(url, content=fh.read(), headers=headers)
                else:
                    r = httpx.put(url, content=iter(lambda: fh.read(1024 * 1024), b""), headers=headers,
                                  timeout=httpx.Timeout(120.0, connect=30.0), verify=self.verify)
        except (httpx.HTTPError, OSError) as exc:
            raise ApiError(f"No se pudo subir el archivo ({type(exc).__name__})") from exc
        if r.status_code >= 400:
            raise ApiError(f"No se pudo subir el archivo ({r.status_code})", r.status_code)

    def fetch_to(self, url: str, path: str | Path, progress: Callable[[int, int | None], None] | None = None) -> int:
        """Baja un archivo de una URL firmada (o «/…» del servidor) directo a `path` (primero a un «.parte»: un corte
        no deja un video a medias). Devuelve los bytes. `progress(bajados, total)`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".parte")
        got = 0
        try:
            if url.startswith("/"):
                r = self.http.get(url)
                if r.status_code >= 400:
                    raise ApiError(f"No se pudo bajar el archivo ({r.status_code})", r.status_code)
                tmp.write_bytes(r.content)
                got = len(r.content)
            else:
                with httpx.stream("GET", url, timeout=httpx.Timeout(120.0, connect=30.0), verify=self.verify,
                                  follow_redirects=True) as r:
                    if r.status_code >= 400:
                        raise ApiError(f"No se pudo bajar el archivo ({r.status_code})", r.status_code)
                    total = int(r.headers.get("content-length") or 0) or None
                    with open(tmp, "wb") as fh:
                        for chunk in r.iter_bytes(1024 * 1024):
                            fh.write(chunk)
                            got += len(chunk)
                            if progress is not None:
                                progress(got, total)
            os.replace(tmp, path)
        except httpx.HTTPError as exc:
            raise ApiError(f"No se pudo bajar el archivo ({type(exc).__name__})") from exc
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return got

    def fetch(self, url: str) -> bytes:
        """Baja un archivo de una URL firmada del almacenamiento (o «/…» del servidor)."""
        try:
            r = (self.http.get(url) if url.startswith("/") else
                 httpx.get(url, timeout=120.0, verify=self.verify, follow_redirects=True))
        except httpx.HTTPError as exc:
            raise ApiError(f"No se pudo bajar el archivo ({type(exc).__name__})") from exc
        if r.status_code >= 400:
            raise ApiError(f"No se pudo bajar el archivo ({r.status_code})", r.status_code)
        return r.content

    def login(self, username: str, password: str) -> dict:
        """POST /api/login → guarda el token de sesión. Devuelve el usuario."""
        res = self.call("POST", "/api/login", json={"username": username, "password": password})
        self.set_token(res["token"])
        self.user = res["user"]
        return res

    def me(self) -> dict:
        self.user = self.get("/api/me")
        return self.user


class Bg:
    """Corre funciones en hilos y entrega el resultado en el hilo de la ventana (`drain`)."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()

    def run(self, fn: Callable[[], Any], done: Callable[[Any], None] | None = None,
            fail: Callable[[Exception], None] | None = None) -> None:
        def work() -> None:
            try:
                res = fn()
            except Exception as exc:  # noqa: BLE001 - se informa en la ventana
                self.q.put((fail, exc))
            else:
                self.q.put((done, res))
        threading.Thread(target=work, daemon=True).start()

    def drain(self) -> None:
        while True:
            try:
                cb, arg = self.q.get_nowait()
            except queue.Empty:
                return
            if cb is not None:
                try:
                    cb(arg)
                except Exception:
                    log.exception("Error en la ventana")


class Toasts:
    """Carteles verdes abajo a la derecha («✔ Cliente guardado») que se van solos: no piden clic ni toman el foco.
    Si llega el mismo aviso mientras se ve (agregar varias cámaras), suma «(×3)» en vez de apilar. Los rojos
    (`kind="error"`: «⚠ Minas · Entrada: sin conexión», de la pestaña «Inicio») duran más y un clic lleva a ver qué
    pasa (`on_click`)."""

    LIFE_MS = 3200
    ERROR_LIFE_MS = 20000
    MAX = 4
    KINDS = {"ok": ("✔", "#1a7f43"), "warn": ("⚠", "#a35c00"), "error": ("⚠", "#b42318")}

    def __init__(self, tk, root):
        self.tk, self.root = tk, root
        self.items: list[dict] = []  # {win, text, count, job}

    def show(self, text: str, kind: str = "ok", on_click: Callable[[], None] | None = None) -> None:
        icon, color = self.KINDS.get(kind, self.KINDS["ok"])
        life = self.ERROR_LIFE_MS if kind in ("error", "warn") else self.LIFE_MS
        for it in self.items:
            if it["text"] == text:
                it["count"] += 1
                it["label"].configure(text=f"{icon}  {text}  (×{it['count']})")
                self.root.after_cancel(it["job"])
                it["job"] = self.root.after(life, lambda i=it: self._close(i))
                return
        while len(self.items) >= self.MAX:
            self._close(self.items[0])
        tk = self.tk
        try:
            win = tk.Toplevel(self.root)
            win.withdraw()
            win.overrideredirect(True)
            try:
                win.attributes("-topmost", True)
            except tk.TclError:
                pass
            lab = tk.Label(win, text=f"{icon}  {text}", bg=color, fg="white", padx=16, pady=10,
                           font=("Segoe UI", 10, "bold"), wraplength=520, justify="left",
                           cursor="hand2" if on_click else "")
            lab.pack()
            it = {"win": win, "label": lab, "text": text, "count": 1, "kind": kind}

            def clicked(_e, i=it):  # clic = se va antes (y, si es un problema, lleva a verlo)
                self._close(i)
                if on_click is not None:
                    on_click()
            lab.bind("<Button-1>", clicked)
            it["job"] = self.root.after(life, lambda i=it: self._close(i))
            self.items.append(it)
            self._place()
            win.deiconify()
        except tk.TclError:
            log.info("Aviso: %s", text)

    def _place(self) -> None:
        """Apilados de abajo hacia arriba en la esquina de abajo a la derecha de la ventana principal."""
        try:
            self.root.update_idletasks()
            rx, ry = self.root.winfo_rootx(), self.root.winfo_rooty()
            rw, rh = self.root.winfo_width(), self.root.winfo_height()
            if rw < 200 or rh < 200:  # (ventana minimizada o sin dibujar: la pantalla)
                rx, ry, rw, rh = 0, 0, self.root.winfo_screenwidth(), self.root.winfo_screenheight() - 40
            y = ry + rh - 24
            for it in reversed(self.items):
                w = it["win"]
                w.update_idletasks()
                y -= w.winfo_reqheight()
                w.geometry(f"+{rx + rw - w.winfo_reqwidth() - 24}+{y}")
                y -= 8
        except self.tk.TclError:
            pass

    def _close(self, it: dict) -> None:
        if it in self.items:
            self.items.remove(it)
            try:
                self.root.after_cancel(it["job"])
            except (self.tk.TclError, ValueError):
                pass
            try:
                it["win"].destroy()
            except self.tk.TclError:
                pass
            self._place()


def ppm_photo(tk, img: np.ndarray, max_w: int, max_h: int):
    """ndarray BGR → PhotoImage (vía PPM, sin Pillow), achicado para entrar en max_w x max_h."""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, ppm = cv2.imencode(".ppm", img)
    return tk.PhotoImage(data=ppm.tobytes()) if ok else None


def _when(stamp: str | None) -> datetime | None:
    """Una fecha ISO del servidor («…Z») o de Google («…-07:00»), en hora local."""
    if not stamp:
        return None
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).astimezone()
    except ValueError:
        return None


def hace(stamp: str | None, now: datetime) -> str:
    """«hace 5 min», «hace 3 h», «hace 2 días»."""
    t = _when(stamp)
    if t is None:
        return ""
    sec = max(0.0, (now - t).total_seconds())
    if sec < 90:
        return "hace un momento"
    if sec < 3600:
        return f"hace {sec / 60:.0f} min"
    if sec < 48 * 3600:
        return f"hace {sec / 3600:.0f} h"
    return f"hace {sec / 86400:.0f} días"


def desde(stamp: str | None, now: datetime) -> str:
    """«desde las 13:17» (hoy) o «desde el 28/10 13:17»."""
    t = _when(stamp)
    if t is None:
        return "(nunca se conectó)"
    return f"desde las {t:%H:%M}" if t.date() == now.date() else f"desde el {t:%d/%m %H:%M}"


VM_STATUS = {"PROVISIONING": "Arrancando…", "STAGING": "Arrancando…", "STOPPING": "Apagándose…",
             "SUSPENDING": "Suspendiéndose…", "SUSPENDED": "Suspendida", "REPAIRING": "En reparación (Google)",
             "TERMINATED": "Apagada", "STOPPED": "Apagada"}
BOOT_MINUTES = 6  # lo que tarda en arrancar, actualizarse (git pull) y conectarse


LIGHT_VIDEO = 640 * 360 * 8  # la segunda calidad que se pide en los grabadores (puntos de imagen por segundo)
HEAVY_VIDEO = 4  # veces eso: desde ahí decodificarlo ya pesa en la máquina


def video_text(st: dict | None) -> tuple[str, int]:
    """El video que le llega a la máquina («H.265 1920×1080 · 25 cuadros/s») y cuántas veces más cuesta decodificarlo
    que la calidad recomendada (0 = bien, o no se sabe). Lo informa la máquina en el estado de la cámara."""
    st = st or {}
    w, h, fps = st.get("video_w"), st.get("video_h"), st.get("video_fps")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 for x in (w, h)):
        return "", 0
    txt = f"{st['video_codec']} " if isinstance(st.get("video_codec"), str) else ""
    txt += f"{int(w)}×{int(h)}"
    times = 0
    if isinstance(fps, (int, float)) and not isinstance(fps, bool) and fps > 0:
        txt += f" · {fps:.0f} cuadros/s"
        ratio = w * h * fps / LIGHT_VIDEO
        times = round(ratio) if ratio >= HEAVY_VIDEO else 0
    return txt, times


def squashed_text(st: dict | None) -> str:
    """La segunda calidad de una cámara 16:9 que llega aplastada (352×288, 640×480…): la máquina la endereza sola
    (`video_sar`, agent/forma.py), pero tiene menos detalle que en 640×360. Vacío si llega bien o es «1080p lite»."""
    st = st or {}
    sar, h = st.get("video_sar"), st.get("video_h")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (sar, h)):
        return ""
    if not 1.08 < sar < 1.9 or h > 576:
        return ""
    return " — llega aplastada: la máquina la endereza sola, pero se ve mejor a la gente con la segunda calidad en 640×360"


def nvr_text(st: dict | None) -> str:
    """Cómo vienen los clips que la máquina le baja al grabador de esta cámara (`nvr` y `nvr_shift_s` del estado: la
    máquina compara cada clip con lo que analizó, `agent/grabador.py`). Vacío si andan bien o todavía no se sabe."""
    st = st or {}
    note, shift = st.get("nvr"), st.get("nvr_shift_s")
    if note in ("no_coincide", "pausa"):
        return ("Clips del grabador: ⚠ lo que entrega el grabador no coincide con lo que analizó la máquina (puede ser "
                "que el grabador tenga mal la hora: conviene revisarla y poner en hora el grabador). Mientras tanto "
                "las alertas llevan el clip que arma la máquina.")
    if note == "sin_permiso":
        return ("Clips del grabador: ⚠ el grabador rechazó la bajada de la grabación (¿el usuario de la cámara no "
                "tiene permiso de reproducción?). Las alertas llevan el clip que arma la máquina.")
    if note == "no_entrega":  # (15 dic: se le pide al minuto, a los 2, a los 3… y no entregó nada en varias alertas)
        return ("Clips del grabador: ⚠ el grabador no entrega la grabación de esta cámara, ni esperando unos minutos "
                "(¿ese canal no se está grabando?). Las alertas llevan el clip que arma la máquina.")
    # (menos de medio minuto puede no ser el reloj: el grabador arranca el tramo un poco antes; se corrige y listo)
    if (note in ("corregido", "a_prueba") and isinstance(shift, (int, float)) and not isinstance(shift, bool)
            and abs(shift) >= 30):
        secs = abs(int(shift))
        span = (f"{secs} s" if secs < 90 else f"{round(secs / 60)} min" if secs < 3600
                else f"{secs // 3600} h {round(secs % 3600 / 60)} min")
        side = "adelantado" if shift > 0 else "atrasado"
        if note == "a_prueba":  # (lo dice su propio reloj; todavía no coincidió un clip pedido así)
            return (f"Clips del grabador: según su propio reloj, el grabador está {span} {side}; la máquina le está "
                    "pidiendo los clips con esa diferencia. Conviene ponerlo en hora.")
        return (f"Clips del grabador: el reloj del grabador está {span} {side}; "
                "la máquina se los pide con esa diferencia. Conviene ponerlo en hora.")
    return ""


def _wait_words(name: str) -> str:
    """«1m» → «al minuto», «3m» → «a los 3 min», «15s» → «a los 15 s» (las esperas de `nvr_wait`)."""
    if name == "1m":
        return "al minuto"
    if name[-1:] in ("m", "s") and name[:-1].isdigit():
        return f"a los {name[:-1]} {'min' if name.endswith('m') else 's'}"
    return name


def nvr_fluid_text(st: dict | None) -> str:
    """Cuántas alertas de esta cámara terminaron con el video del grabador (más nítido) desde que arrancó la máquina, y
    a qué espera lo entrega (`nvr_wait` del estado: «fluidos 34/40 · 1m 30/40 · 2m 3/9»). «» sin datos."""
    parts = [x.strip() for x in str((st or {}).get("nvr_wait") or "").split("·")]
    if not parts[0].startswith("fluidos "):
        return ""
    try:
        got, n = (int(x) for x in parts[0][len("fluidos "):].split("/"))
    except ValueError:
        return ""
    if n <= 0:
        return ""
    steps = []
    for part in parts[1:]:
        name, _, frac = part.partition(" ")
        a, _, b = frac.partition("/")
        if a.isdigit() and b.isdigit() and int(b) > 0:
            steps.append(f"{_wait_words(name)}, {a} de {b}")
    return (f"Video del grabador (más nítido): {got} de {n} alertas desde que arrancó la máquina"
            + (f" (el grabador lo entregó al pedírselo {'; '.join(steps[:4])})" if steps else "") + ".")


FLUID_WHY = {"sin tramo": "la máquina no tenía guardado ese rato del video",
             "ocupado": "la máquina estaba armando otros clips",
             "sin más cuadros": "la cámara manda los mismos cuadros que se analizan",
             "tramo incompleto": "al video guardado le faltaba una parte"}


def clip_fluid_text(st: dict | None) -> str:
    """Cuántos clips de las alertas de esta cámara armó la máquina con todos los cuadros que mandó la cámara
    («fluidos») desde que arrancó (`clip_fluid` del estado: «fluidos 12/14 · sin tramo ×2»). «» sin datos."""
    parts = [x.strip() for x in str((st or {}).get("clip_fluid") or "").split("·")]
    if not parts[0].startswith("fluidos "):
        return ""
    try:
        got, n = (int(x) for x in parts[0][len("fluidos "):].split("/"))
    except ValueError:
        return ""
    if n <= 0:
        return ""
    why = []
    for part in parts[1:]:
        name, _, times = part.rpartition(" ×")
        if name and times.isdigit():
            why.append(f"{FLUID_WHY.get(name, name)}, {times}")
    return (f"Clips fluidos (con todos los cuadros de la cámara): {got} de {n} alertas desde que arrancó la máquina"
            + (f" (los demás salieron como antes: {'; '.join(why[:3])})" if why and got < n else "") + ".")


def num_es(x: float) -> str:
    """«31,2», «30» (con coma y sin decimales de más)."""
    return f"{float(x):.1f}".replace(".", ",").removesuffix(",0")


LEVEL_HIGH = 0.85  # desde el 85 % de lo recomendado, naranja (como server/pool.py)


def load_level(used: float, cap: float) -> str:
    """«ok» (verde), «alto» (desde el 85 % de lo recomendado, naranja) o «pasada» (rojo); vacío sin recomendación.
    Lo mismo que calcula el servidor (`pool.level`), para un servidor que todavía no lo manda."""
    if cap <= 0:
        return ""
    if used > cap + 0.05:
        return "pasada"
    return "alto" if used >= cap * LEVEL_HIGH - 1e-9 else "ok"


LEVEL_COLORS = {"ok": "#1b7d3a", "alto": "#a35c00", "pasada": "#b3261e"}  # verde, naranja, rojo
_TAG_RANK = {"ok": 0, "busy": 1, "off": 1, "warn": 2, "bad": 3}


def worse_tag(tag: str, level: str) -> str:
    """El color de la fila de una máquina: el peor entre su estado y lo cargada que está («alto» → naranja,
    «pasada» → rojo)."""
    by_level = {"alto": "warn", "pasada": "bad"}.get(level)
    if by_level and _TAG_RANK.get(by_level, 0) > _TAG_RANK.get(tag, 0):
        return by_level
    return tag


def machine_level(m: dict | None) -> str:
    if not m or "reserved" not in m or not m.get("online", True):
        return ""
    return m.get("level") or load_level(float(m.get("reserved") or 0), float(m.get("capacity") or 0))


def machine_load(m: dict) -> str:
    """«Ocupado / recomendado» de una máquina: lo que ocupan sus cámaras (con el local abierto; las que no dan imagen
    hace días no cuentan) contra las que se recomiendan para esa máquina. No es un tope: se pueden poner más, y la app
    lo marca en naranja (desde el 85 %) o en rojo (pasada). Un servidor sin actualizar manda solo lo que pesan ahora."""
    used = float(m.get("reserved", m.get("load", 0)) or 0)
    cap = float(m.get("capacity") or 0)
    mark = {"pasada": " · ⚠ pasada", "alto": " · queda poco"}.get(machine_level(m), "")
    return f"{num_es(used)} / {num_es(cap)}{mark}"


CPU_GROUPS = (("video", "decodificar el video"), ("camaras", "trabajo de cada cámara"),
              ("modelo", "darle el trabajo a la placa"), ("clips", "armar clips"), ("nativos", "librerías"),
              ("externos", "ffmpeg (clips)"), ("otros", "otros"))


def cpu_text(m: dict | None, short: bool = False) -> str:
    """El procesador que gasta el análisis en una máquina (lo informa ella: la suma de sus procesos). Corto: «proc.
    62 %»; largo, con en qué se va. Vacío si la máquina todavía no lo manda (se actualiza a la noche)."""
    cpu = (m or {}).get("cpu") or {}
    try:
        total, cores = float(cpu.get("total") or 0), float(cpu.get("cores") or 0)
    except (TypeError, ValueError):
        return ""
    if total <= 0 or cores <= 0:
        return ""
    pct = round(100 * total / cores)
    wait = cpu.get("wait_pct")
    starved = type(wait) in (int, float) and wait >= 50  # la máquina no da abasto (aunque el análisis use poco)
    if short:
        return f"proc. {pct} %" + (" ⚠" if starved else "")
    parts = [f"{label} {num_es(round(float(cpu[k]), 1))}" for k, label in CPU_GROUPS
             if type(cpu.get(k)) in (int, float) and cpu[k] >= 0.05]
    text = (f"El análisis usa el {pct} % del procesador ({num_es(round(total, 1))} de {num_es(cores)})"
            + (": " + " · ".join(parts) if parts else "") + ".")
    if type(cpu.get("load")) in (int, float):
        text += f" Carga de la máquina {num_es(cpu['load'])}"
        text += (f" (⚠ el {num_es(round(wait))} % del tiempo hay procesos esperando procesador: no da abasto)."
                 if starved else ".")
    if type(cpu.get("gpu")) in (int, float):
        text += f" Placa de video: {num_es(cpu['gpu'])} %" + (
            f", {num_es(round(cpu['gpu_gb'], 1))} GB de memoria." if type(cpu.get("gpu_gb")) in (int, float) else ".")
    return text


def room_level(a: dict) -> str:
    r = a.get("room") or {}
    if not r.get("capacity"):
        return ""
    return r.get("level") or load_level(float(r.get("reserved") or 0), float(r["capacity"]))


def room_text(a: dict) -> str:
    """Cuántas cámaras se recomiendan para las máquinas en línea y cuánto hay ocupado, en una línea (en verde, naranja
    o rojo: `room_level`). No es un tope: se pueden marcar más, y si quedan pasadas se avisa. Vacío si el servidor
    todavía no lo manda."""
    r = a.get("room")
    if not r:
        return ""
    if not r.get("capacity"):
        return "No hay ninguna máquina de análisis en línea: las cámaras marcadas para analizar esperan."
    cap, used = float(r["capacity"]), float(r.get("reserved") or 0)
    how = ("puesto a mano" if a.get("recommended") else
           "automático: con placa de video, 12 por procesador")
    txt = (f"Recomendado: las máquinas en línea aguantan bien {num_es(cap)} ({how}) · ocupado {num_es(used)} "
           f"({round(100 * used / cap)} %) · ")
    lvl = room_level(a)
    if lvl == "pasada":
        txt = ("⚠ " + txt + f"pasadas por {num_es(used - cap)}: todas las cámaras analizan menos cuadros por segundo y "
               "se pueden perder alertas. Dejá de analizar alguna, sacales los gestos a las que no los necesitan, o "
               "sumá o agrandá una máquina.")
    elif lvl == "alto":
        txt += f"queda poco lugar (libre {num_es(cap - used)})."
    else:
        txt += f"libre {num_es(cap - used)}."
    txt += "  Cuenta 1 una cámara de hurto; con gestos 1,3; solo métricas 0,5."
    n = r.get("idle") or 0
    if n:
        txt += (f"  {n} cámara{'s' if n != 1 else ''} marcada{'s' if n != 1 else ''} para analizar no "
                f"{'dan' if n != 1 else 'da'} imagen hace más de 3 días: no {'ocupan' if n != 1 else 'ocupa'} lugar.")
    return txt


def vm_estado(vm: dict | None, m: dict | None, now: datetime, listed: bool = False) -> tuple[str, str, str]:
    """Estado de una máquina para la pestaña «Máquinas»: lo que dice Google Cloud (`vm`, None si no está ahí o
    Google no está conectado) y lo que dice el sistema (`m`, None si nunca se dio de alta). `listed`: Google está
    conectado y la lista anduvo (si no está en ella, no es de Google o la borraron). Devuelve (texto, color, consejo).
    Color: ok, warn, bad, busy, off."""
    online = bool(m and m.get("online"))
    if vm is None:
        if m is None:
            return "—", "", ""
        if m.get("leaving"):
            return "Se va (la nube la reclamó)", "warn", "La nube se la lleva (Spot): sus cámaras pasan a otra máquina."
        if online:
            return ("● En línea · " + ("vaciándose para apagar" if m.get("draining") else "analizando")), "ok", ""
        when = desde(m["last_seen"], now) if "last_seen" in m else ""
        hint = ("No está en el proyecto de Google Cloud conectado: es de otra nube o la borraron. Si ya no existe, "
                "sacala con «Más» → «Quitar del sistema»." if listed else
                "El sistema no tiene noticias de esta máquina: puede estar apagada o sin internet. Conectá Google Cloud "
                "(«Google Cloud ▾») para ver si está prendida y prenderla o reiniciarla desde acá.")
        return f"Sin conexión {when}".strip(), "bad", hint
    status = vm.get("status")
    started = _when(vm.get("last_start"))
    booting = started is not None and now - started < timedelta(minutes=BOOT_MINUTES)
    if status == "RUNNING":
        if m is None:
            if booting:
                return ("● Prendida · instalándose", "busy",
                        "Recién prendida: una máquina nueva tarda unos minutos en instalarse y darse de alta.")
            return ("● Prendida · no analiza", "warn",
                    "Está prendida (gasta créditos) pero no se dio de alta en el sistema: si es una máquina de análisis, "
                    "revisá su instalación; si es de una prueba, apagala.")
        if m.get("leaving"):
            return "● Prendida · Google la está reclamando (Spot)", "warn", "Sus cámaras pasan a otra máquina."
        if online:
            return ("● Prendida · " + ("vaciándose para apagar" if m.get("draining") else "analizando")), "ok", ""
        if booting:
            return ("● Prendida · arrancando el sistema", "busy",
                    "Al arrancar se actualiza sola: en unos minutos aparece en línea.")
        when = desde(m["last_seen"], now) if "last_seen" in m else ""
        return (f"● Prendida pero sin conexión {when}".rstrip(), "bad",
                "Está prendida (gasta créditos) pero no analiza: tocá «Reiniciar». Al arrancar se actualiza y se vuelve "
                "a conectar.")
    text = VM_STATUS.get(status or "", status or "?")
    if status in ("TERMINATED", "STOPPED", "SUSPENDED"):
        hint = ("Apagada: no analiza ni gasta procesador (el disco cuesta unos centavos por día). «Prender» la arranca "
                "y en unos minutos empieza a analizar sus cámaras.")
        if vm.get("spot"):
            hint += " Es Spot: Google la puede apagar sola cuando necesita la capacidad."
        return f"○ {text}", "off", hint
    return text, "busy", ""


def open_file(path: str) -> None:
    if sys.platform.startswith("win"):
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])


# ------------------------------------------------------------------ app
class Oficina:
    def __init__(self, ventana, api: Api, on_logout: Callable[[], None] | None = None,
                 local_probe: Callable[[int], dict | None] | None = None,
                 on_config_saved: Callable[[], None] | None = None,
                 on_restart: Callable[[], None] | None = None,
                 agent: Callable[[], Any] | None = None):
        self.local_probe = local_probe
        self.agent_of = agent  # el analizador de esta PC (para «● En vivo» y «🎞 Clips»: analizar una cámara acá)
        self._tune_windows: list = []  # ventanas de cámara abiertas («● En vivo» / «🎞 Clips»)
        self.on_restart = on_restart
        self.latest: dict | None = None  # última versión publicada (para el botón de actualizar)
        self.on_config_saved = on_config_saved
        self.v = ventana
        self.tk, self.ttk, self.mb = ventana.tk, ventana.ttk, ventana.messagebox
        self.api = api
        self.bg = Bg()
        self.on_logout = on_logout
        self.clients: list[dict] = []
        self.cameras: list[dict] = []
        self.agents: list[dict] = []
        self.is_admin = (api.user or {}).get("role") == "admin"
        # vendedor (2 dic): en la app solo «En vivo» y «Reportes» (métricas y PDF de cada cliente), sin tocar nada
        self.is_seller = (api.user or {}).get("role") == "vendedor"
        # revisor (22 dic): en la app solo «Alertas», para decir qué fue cada una
        self.is_reviewer = (api.user or {}).get("role") == "revisor"
        # «✔ Cliente guardado», «✔ Cámara eliminada»…: lo que el servidor confirmó (`action_message`)
        self.toasts = Toasts(self.tk, ventana.root) if getattr(ventana, "root", None) is not None else None
        hooks = getattr(ventana, "hooks", None)
        if hooks is not None:
            hooks.append(self.show_done)

    def show_done(self) -> None:
        """En el hilo de la ventana: muestra los avisos que dejó la API (`Api.done`)."""
        q = getattr(self.api, "done", None)
        while q is not None:
            try:
                text = q.get_nowait()
            except queue.Empty:
                return
            if self.toasts is not None:
                self.toasts.show(text)

    # ---------- utilidades ----------
    def err(self, exc: Exception) -> None:
        self.mb.showerror(NOMBRE, str(exc))

    def client_name(self, cid: int | None) -> str:
        return next((c["name"] for c in self.clients if c["id"] == cid), "—")

    def build(self, notebook) -> None:
        ttk = self.ttk
        self.notebook = notebook
        if self.is_seller:
            return self._build_seller(notebook)
        if self.is_reviewer:
            return self._build_reviewer(notebook)
        self.tab_clients = ttk.Frame(notebook, padding=8)
        self.tab_alerts = ttk.Frame(notebook, padding=8)
        notebook.add(self.tab_clients, text="  Clientes  ")
        notebook.add(self.tab_alerts, text="  Alertas  ")
        # todo lo de entrenar (pedido del dueño, 9 nov: «en la app todo lo de entrenamiento»), admin y operador
        self.tab_train = ttk.Frame(notebook, padding=8)
        notebook.add(self.tab_train, text="  Entrenar IA hurtos  ")
        # objetos propios (pallets, cajas…): pedido del dueño, 18 nov
        self.tab_objects = ttk.Frame(notebook, padding=8)
        notebook.add(self.tab_objects, text="  Entrenar objetos  ")
        self._build_clients()
        self._build_alerts()
        from .entrenar_ia import EntrenarIA
        self.trainer = EntrenarIA(self, self.tab_train)
        from .entrenar_objetos import EntrenarObjetos
        self.objects_tab = EntrenarObjetos(self, self.tab_objects)
        if self.is_admin:
            self.tab_mq = ttk.Frame(notebook, padding=8)
            notebook.add(self.tab_mq, text="  Máquinas  ")
            self.tab_admin = ttk.Frame(notebook, padding=8)
            notebook.add(self.tab_admin, text="  Administración  ")
            self._build_machines(self.tab_mq)
            self._build_admin()
        self._install_identity(notebook)
        # «Inicio» (20 nov, pedido del dueño): el resumen de alertas, clientes y cámaras con problemas, primera y elegida
        # al abrir; avisa con un cartel rojo cuando una cámara que se analiza deja de andar (agent/inicio.py)
        from .inicio import install as install_home
        self.home = install_home(self, notebook)
        notebook.select(self.tab_home)
        self.refresh_all()
        self.v.root.after(AUTO_REFRESH_MS, self._auto_refresh)
        self.v.on_zones = self.zones_from_live  # «✎ Marcar zonas» de la pestaña «En vivo»
        self._build_header(sync=True)

    def _build_header(self, sync: bool) -> None:
        ttk = self.ttk
        header = getattr(self.v, "header", None)
        if header is not None:
            # el botón de actualizar aparece solo si hay versión nueva (o mientras se busca); buscar a mano y la
            # versión instalada están en el menú del usuario
            self.upd_btn = ttk.Button(header, text="", command=self.update_dialog, style="Primario.TButton")
            if sync:  # lo que cambian los demás usuarios llega solo (ver `remote_changed`); el botón es para no esperar
                self.sync_btn = ttk.Button(header, text=SYNC_TEXT, command=self.sync_now)
                self.sync_btn.pack(side="right", padx=8)
            menu = getattr(self.v, "user_menu", None)
            if menu is not None:
                menu.insert_command(0, label="Buscar actualización", command=self.update_dialog)
                menu.insert_command(1, label=f"Versión {VERSION}", state="disabled")
                menu.insert_separator(2)
            self.v.root.after(4000, self._check_update)

    def _install_identity(self, notebook) -> None:
        """«Identidad reservada» (12 dic, pedido del dueño): las cámaras en vivo con las caras tapadas en esta PC, justo
        después de «En vivo» (agent/identidad.py). Para todos los que tienen «En vivo» (también el vendedor)."""
        if getattr(self.v, "live_tab", None) is None:
            return
        from .identidad import install as install_identity
        self.identity = install_identity(self, notebook)

    # ---------- revisor: solo «Alertas» ----------
    def _build_reviewer(self, notebook) -> None:
        """El revisor (22 dic, pedido del dueño: «dos operadores… solamente para evaluar alertas»): la pestaña «Alertas»
        y nada más. Mira la foto y el clip (con la IA de esta PC) y dice qué fue; no avisa al cliente, no guarda videos y
        no ve clientes, cámaras ni métricas (el servidor tampoco se lo deja: `REVIEWER_PATHS`)."""
        self.tab_alerts = self.ttk.Frame(notebook, padding=8)
        notebook.add(self.tab_alerts, text="  Alertas  ")
        self._build_alerts()
        self._build_header(sync=False)
        self._watch_minimized()
        self._reviewer_refresh()
        self.load_alerts()

    def _reviewer_refresh(self) -> None:
        """Los clientes (el filtro) y las cámaras (las zonas que dibuja el reproductor)."""
        def done(res):
            self.clients, self.cameras = res
            self._fill_alert_filters()
        self.bg.run(lambda: (self.api.get("/api/clients"), self.api.get("/api/cameras")), done, self._net_fail)

    # ---------- vendedor: «Reportes» ----------
    def _build_seller(self, notebook) -> None:
        """El vendedor (2 dic, pedido del dueño: «solamente ver en vivo y sacar reportes de clientes»): «En vivo» (la arma
        la ventana, sin «✎ Marcar zonas») y «Reportes»: los clientes, sus métricas de hoy y de los últimos 7 días y el
        PDF. No edita nada ni ve alertas (el servidor tampoco se lo deja)."""
        tk, ttk = self.tk, self.ttk
        tab = ttk.Frame(notebook, padding=8)
        notebook.add(tab, text="  Reportes  ")
        self._install_identity(notebook)
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Clientes", style="Subtitulo.TLabel").pack(anchor="w")
        ttk.Label(left, text="Elegí uno para ver sus métricas\ny bajar el reporte en PDF.", style="Suave.TLabel").pack(
            anchor="w", pady=(0, 6))
        box = ttk.Frame(left)
        box.pack(fill="both", expand=True)
        self.rp_tree = ttk.Treeview(box, columns=("mide",), show="tree headings", selectmode="browse")
        self.rp_tree.heading("#0", text="Cliente", anchor="w")
        self.rp_tree.heading("mide", text="Contrató", anchor="w")
        self.rp_tree.column("#0", width=220)
        self.rp_tree.column("mide", width=200)
        sb = ttk.Scrollbar(box, orient="vertical", command=self.rp_tree.yview)
        self.rp_tree.configure(yscrollcommand=sb.set)
        self.rp_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.rp_tree.bind("<<TreeviewSelect>>", lambda _e: self._rp_show())
        right = ttk.Frame(tab, padding=(14, 0, 0, 0))
        right.pack(side="left", fill="both", expand=True)
        head = ttk.Frame(right)
        head.pack(fill="x")
        self.rp_title = ttk.Label(head, text="Elegí un cliente", style="Titulo.TLabel")
        self.rp_title.pack(side="left")
        pdf = ttk.Menubutton(head, text="⬇ PDF de métricas")
        pdf_menu = tk.Menu(pdf, tearoff=False)
        for label, days in PDF_PERIODS:
            pdf_menu.add_command(label=label, command=lambda d=days: self.client_pdf(d, self._rp_client()))
        pdf["menu"] = pdf_menu
        pdf.pack(side="right")
        ttk.Label(right, text="Para ver sus cámaras en vivo: pestaña «En vivo».", style="Suave.TLabel").pack(
            anchor="w", pady=(2, 8))
        txt = tk.Text(right, wrap="word", relief="flat", bg="#ffffff", padx=12, pady=8, highlightthickness=1,
                      highlightbackground="#d8dee9", font=(estilo.familia(self.v.root), 10))
        tsb = ttk.Scrollbar(right, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=tsb.set, state="disabled")
        txt.pack(side="left", fill="both", expand=True)
        tsb.pack(side="left", fill="y")
        self.rp_text = txt
        self._build_header(sync=False)

        def fill(clients):
            self.clients = clients or []
            for c in self.clients:
                self.rp_tree.insert("", "end", iid=str(c["id"]), text=c["name"],
                                    values=(", ".join(PLAN_NAMES.get(p, p) for p in client_plans(c)),))
            if self.clients:
                self.rp_tree.selection_set(str(self.clients[0]["id"]))
        self.bg.run(lambda: self.api.get("/api/clients"), fill, lambda e: self._rp_set(f"No se pudo cargar: {e}"))

    def _rp_client(self) -> dict | None:
        sel = self.rp_tree.selection()
        return next((c for c in self.clients if str(c["id"]) == (sel[0] if sel else "")), None)

    def _rp_set(self, text: str) -> None:
        self.rp_text.configure(state="normal")
        self.rp_text.delete("1.0", "end")
        self.rp_text.insert("1.0", text)
        self.rp_text.configure(state="disabled")

    def _rp_show(self) -> None:
        c = self._rp_client()
        if not c:
            return
        self.rp_title.configure(text=c["name"])
        self._rp_set("Cargando…")

        def done(res):
            if self._rp_client() is c:  # (si no, ya eligió otro)
                self._rp_set(metrics_text(c, *res))
        self.bg.run(lambda: (self.api.get("/api/metrics", client_id=c["id"], days=1),
                             self.api.get("/api/metrics", client_id=c["id"], days=7)), done,
                    lambda e: self._rp_set(f"No se pudieron cargar las métricas: {e}"))

    def _upd_show(self, text: str | None, enabled: bool = True) -> None:
        """Botón de actualizar de la cabecera: visible solo con `text`."""
        if not text:
            self.upd_btn.pack_forget()
            return
        self.upd_btn.configure(text=text, state="normal" if enabled else "disabled")
        if not self.upd_btn.winfo_ismapped():
            self.upd_btn.pack(side="right", padx=8)

    # ---------- actualización de la app ----------
    def _check_update(self) -> None:
        """Al abrir: si hay versión nueva, el botón lo dice (no interrumpe nada)."""
        def done(info):
            self.latest = info
            if actualizar.is_newer(info.get("version")):
                self._upd_show(f"★ Actualizar a {info['version']}")
                log.info("Hay una versión nueva de la app: %s (esta es %s). Botón «Actualizar» arriba a la derecha.",
                         info["version"], VERSION)
        self.bg.run(lambda: self.api.get("/api/app/update", **actualizar.update_query()), done, lambda e: log.debug("Sin datos de versión: %s", e))

    def update_dialog(self) -> None:
        """«Buscar actualización»: el botón dice «Buscando…» y siempre termina en un mensaje (también si el servidor
        no contesta en 30 s), y la respuesta queda en el registro."""
        if getattr(self, "_checking_update", False):
            return
        self._checking_update = True
        self._upd_show("Buscando actualización…", enabled=False)
        log.info("Buscando actualización…")

        def finish(newer: str | None = None) -> None:
            self._checking_update = False
            self._upd_show(f"★ Actualizar a {newer}" if newer else None)

        def fail(exc: Exception) -> None:
            finish()
            log.warning("No se pudo buscar la actualización: %s", exc)
            self.mb.showerror(NOMBRE, f"No se pudo buscar la actualización: {exc}")

        def timeout() -> None:
            if self._checking_update:
                finish()
                log.warning("Buscar actualización: el servidor no contestó en 30 s")
                self.mb.showwarning(NOMBRE, "El servidor no contestó en 30 segundos. Probá de nuevo en un rato, o "
                                             + actualizar.manual_hint())
        self.v.root.after(30000, timeout)

        def done(info):
            self.latest = info
            new = info.get("version")
            newer = actualizar.is_newer(new)
            finish(new if newer else None)
            log.info("Última versión publicada: %s (esta es %s)", new or "?", VERSION)
            if not newer:
                return self.mb.showinfo(NOMBRE, f"Ya tenés la última versión ({VERSION}).")
            if not actualizar.can_self_update():
                return self.mb.showinfo(NOMBRE, f"Hay una versión nueva ({new}). Esta copia corre con Python: "
                                                 "actualizá con «git pull» y volvé a abrir.")
            size = f" ({info['size'] / 1e6:.0f} MB)" if info.get("size") else ""
            extra = ("\n\nLas cámaras dejan de analizarse unos segundos mientras se reabre."
                     if getattr(self.v, "analyze", False) else "")
            if self.mb.askyesno(f"Actualizar {NOMBRE}", f"Versión instalada: {VERSION}\nVersión nueva: {new}{size}\n\n"
                                "Se descarga, se reemplaza el programa y se vuelve a abrir solo, con la misma sesión."
                                + extra + "\n\n¿Actualizar ahora?"):
                self._install_update(new)
        self.bg.run(lambda: self.api.get("/api/app/update", **actualizar.update_query()), done, fail)

    def _install_update(self, new: str) -> None:
        ttk = self.ttk
        top, frm = self._dialog(f"Actualizando {NOMBRE}", width=420)
        top.protocol("WM_DELETE_WINDOW", lambda: None)  # no se cierra a mitad de camino
        msg = ttk.Label(frm, text=f"Descargando la versión {new}…")
        msg.grid(row=0, column=0, columnspan=2, sticky="w")
        bar = ttk.Progressbar(frm, length=380, mode="determinate", maximum=100)
        bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=10)

        def progress(arg):
            got, total = arg
            if total:
                bar["value"] = 100 * got / total
                msg.configure(text=f"Descargando la versión {new}… {got / 1e6:.0f} de {total / 1e6:.0f} MB")

        def work():
            url = self.api.get("/api/app/update", download=1, **actualizar.update_query())["url"]
            return actualizar.install(url, progress=lambda g, tot: self.bg.q.put((progress, (g, tot))))

        def done(_):
            msg.configure(text="Listo. Abriendo la versión nueva…")
            bar["value"] = 100
            self.v.root.after(1200, self.on_restart or top.destroy)

        def fail(exc):
            top.destroy()
            self.mb.showerror(NOMBRE, f"No se pudo actualizar: {exc}\n\nEl programa sigue igual. También podés: "
                                       + actualizar.manual_hint())
        self.bg.run(work, done, fail)

    def _auto_refresh(self) -> None:
        """Estado de las cámaras cada 30 s (sin tocar lo que se está editando). Se pide siempre, también minimizada o en
        otra pestaña: «Inicio» avisa cuando una cámara deja de andar (antes solo con «Clientes» a la vista). Las alertas
        por cliente, solo si se muestran («Inicio» o «Clientes»)."""
        if not self.v.open:
            return
        try:
            iconic = self.v.root.state() == "iconic"
            tab = self.notebook.select()
        except Exception:  # noqa: BLE001
            iconic, tab = False, str(self.tab_clients)
        if not iconic and self.is_admin and tab == str(getattr(self, "tab_mq", "")):
            if time.monotonic() > self._mq_fast_until:  # (después de prender o apagar ya se mira cada 5 s)
                self.load_machines(settings=False)
        clients_visible = not iconic and tab == str(self.tab_clients)
        home = getattr(self, "home", None)
        home_visible = home is not None and not iconic and tab == str(getattr(self, "tab_home", ""))
        counts = clients_visible or home_visible

        def done(res):
            self.cameras, self.agents = res[0], res[1]
            if res[2] is not None:
                self.alert_counts = res[2]
            if home is not None:
                home.health_tick()
            if clients_visible:
                self._fill_clients(keep_info=True)
            if home_visible:
                home.refresh()

        def fail(exc):
            if home is not None:
                home.net_failed(exc)
        self.bg.run(lambda: (self.api.get("/api/cameras"), self.api.get("/api/agents"),
                             self.api.get("/api/stats/alerts") if counts else None), done, fail)
        self.v.root.after(AUTO_REFRESH_MS, self._auto_refresh)

    # ---------- ir a cada cosa (desde «Inicio» y sus carteles) ----------
    def goto_home(self, cam_id: int | None = None) -> None:
        """El cartel rojo de una cámara: «Inicio», con esa cámara elegida en «Cámaras con problemas»."""
        home = getattr(self, "home", None)
        if home is None:
            return
        try:
            self.v.root.deiconify()
            self.v.root.lift()
        except Exception:  # noqa: BLE001
            pass
        self.notebook.select(self.tab_home)
        home.select_problem(cam_id)

    def goto_alert(self, event_id: int | None) -> None:
        """«Alertas» con las sin revisar de todos los clientes y esa alerta elegida (si sigue sin revisar)."""
        self._al_goto = str(event_id) if event_id is not None else None
        for var, value in ((self.al_state, "Sin revisar"), (self.al_client, "Todos")):
            if var.get() != value:  # (cambiarlo ya recarga la lista)
                var.set(value)
        if self.notebook.select() == str(self.tab_alerts):
            self.load_alerts()
        else:
            self.notebook.select(self.tab_alerts)  # (al cambiar de pestaña se cargan)

    def goto_client(self, client_id: int) -> bool:
        if not self.cl_tree.exists(str(client_id)):
            return False
        self.notebook.select(self.tab_clients)
        self.cl_tree.selection_set(str(client_id))
        self.cl_tree.see(str(client_id))
        self._fill_cameras()
        return True

    def goto_camera(self, cam_id: int) -> bool:
        """«Clientes» con el cliente y la cámara elegidos (su imagen, el estado y qué le falta, a la vista)."""
        cam = next((c for c in self.cameras if c.get("id") == cam_id), None)
        if cam is None or not self.goto_client(cam["client_id"]):
            return False
        if self.cam_tree.exists(str(cam_id)):
            self.cam_tree.selection_set(str(cam_id))
            self.cam_tree.see(str(cam_id))
            self.cam_tree.focus(str(cam_id))
            self._show_camera()
        return True

    def library(self):
        """Videos de prueba guardados de cada cámara (un solo archivo para toda la app: varias ventanas de cámara
        lo comparten)."""
        if getattr(self, "_library", None) is None:
            from .biblioteca import Library
            agent = self.agent_of() if self.agent_of else None
            base = Path(agent.data_dir) if agent is not None else Path.home() / "AnaliticaCritica"
            self._library = Library(base / "videos_prueba.json")
        return self._library

    def config_saved(self) -> None:
        """Se guardó una cámara, zonas o reglas: refrescar la lista y avisarle a la PC central."""
        self.refresh_all()
        if self.on_config_saved:
            self.on_config_saved()

    def sync_now(self) -> None:
        """«⟳ Actualizar clientes y cámaras»: trae ya lo último de todo (clientes, cámaras, alertas, la lista de «En
        vivo» y las zonas de lo que se está mirando), sin esperar a que llegue solo."""
        if str(self.sync_btn["state"]) == "disabled":
            return
        self.sync_btn.configure(text="⟳ Actualizando…", state="disabled")

        def finish(ok: bool = True) -> None:
            self.sync_btn.configure(text=SYNC_TEXT, state="normal")
            if ok:
                log.info("Clientes, cámaras y alertas al día")
        self.refresh_all(on_done=finish, on_fail=lambda exc: (finish(False), self._net_fail(exc)))
        self.v.root.after(20000, lambda: str(self.sync_btn["state"]) == "disabled" and finish(False))
        if self.on_config_saved:
            self.on_config_saved()  # la lista de «En vivo» y las zonas de las cámaras que se están mirando

    def remote_changed(self, kinds: set[str]) -> None:
        """Otro usuario (o la web) cambió algo: «config» = clientes, cámaras o zonas; «alerts» = llegó una alerta o
        alguien revisó una. Se pone al día lo que corresponde sin tocar lo que se está haciendo: sigue elegido el mismo
        cliente, cámara y alerta, y el clip que se está viendo no se corta."""
        if not self.v.open or getattr(self, "is_seller", False):  # (el vendedor no tiene esas pestañas)
            return
        if getattr(self, "is_reviewer", False):  # solo tiene «Alertas»
            if "config" in kinds:
                self._reviewer_refresh()
            if "alerts" in kinds:
                self.load_alerts(remote=True)
            if "clips" in kinds:
                self._clips_changed()
            return
        try:
            tab = self.notebook.select()
        except Exception:  # noqa: BLE001
            tab = ""
        if "config" in kinds or ("alerts" in kinds and tab == str(self.tab_clients)):
            # (las alertas cambian los «Por revisar» de la lista de clientes)
            def done(res):
                self.clients, self.cameras, self.agents, self.alert_counts = res
                self._fill_clients(keep_info=True)
                self._fill_alert_filters()
                if getattr(self, "trainer", None) is not None:
                    self.trainer.clients_changed()
                self._home_changed()
            self.bg.run(lambda: (self.api.get("/api/clients"), self.api.get("/api/cameras"),
                                 self.api.get("/api/agents"), self.api.get("/api/stats/alerts")),
                        done, lambda e: log.debug("No se pudo poner al día la lista de clientes: %s", e))
            if "config" in kinds:
                log.info("Hubo cambios en clientes o cámaras (de otro usuario o de la web): lista al día")
        if "alerts" in kinds and tab == str(self.tab_alerts):
            self.load_alerts(remote=True)
        if "clips" in kinds and tab == str(self.tab_alerts):
            self._clips_changed()  # (a alguna alerta le llegó un clip: ¿a la que se está mirando?)
        if "alerts" in kinds and getattr(self, "home", None) is not None and tab == str(self.tab_home):
            self.home.load_alerts()

    def _home_changed(self) -> None:
        """Llegaron clientes y cámaras nuevos: «Inicio» anota (y avisa) y, si se la está mirando, se redibuja."""
        home = getattr(self, "home", None)
        if home is None:
            return
        home.health_tick()
        try:
            if self.notebook.select() == str(self.tab_home):
                home.refresh()
        except Exception:  # noqa: BLE001
            pass

    def refresh_all(self, on_done: Callable[[], None] | None = None,
                    on_fail: Callable[[Exception], None] | None = None) -> None:
        def load():
            return (self.api.get("/api/clients"), self.api.get("/api/cameras"),
                    self.api.get("/api/agents"), self.api.get("/api/stats/alerts"))

        def done(res):
            self.clients, self.cameras, self.agents, self.alert_counts = res
            if on_done:
                on_done()
            self._fill_clients()
            self._fill_alert_filters()
            if getattr(self, "trainer", None) is not None:
                self.trainer.clients_changed()
            self._home_changed()
            if self.is_admin:  # después de los clientes: muestran sus nombres (antes salía «—» si llegaban primero)
                self.load_users()
                try:
                    mq_visible = self.notebook.select() == str(self.tab_mq)
                except Exception:  # noqa: BLE001
                    mq_visible = False
                if mq_visible:  # (le pregunta a Google: solo si se está mirando)
                    self.load_machines()
        self.bg.run(load, done, on_fail or self._net_fail)
        self.load_alerts()

    def _net_fail(self, exc: Exception) -> None:
        if isinstance(exc, ApiError) and exc.status == 401:
            self.mb.showwarning(NOMBRE, "La sesión venció. Entrá de nuevo.")
            if self.on_logout:
                self.on_logout()
            return
        log.warning("%s", exc)

    # ================================================================ clientes y cámaras
    def _build_clients(self) -> None:
        """Izquierda, los clientes; a la derecha, el cliente elegido (sus datos y acciones) y sus cámaras, con UNA barra
        de acciones para la cámara elegida (lo demás en «Más ▾» y con clic derecho) y el detalle con su imagen."""
        tk, ttk, f = self.tk, self.ttk, self.tab_clients
        left = ttk.Frame(f, padding=(4, 4, 12, 4))
        left.pack(side="left", fill="y")
        lh = ttk.Frame(left)
        lh.pack(fill="x", pady=(0, 6))
        ttk.Label(lh, text="Clientes", style="Subtitulo.TLabel").pack(side="left")
        ttk.Button(lh, text="＋ Nuevo", style="Chico.TButton", command=lambda: self.client_dialog()).pack(side="right")
        self.cl_tree = ttk.Treeview(left, columns=("pend",), show="tree headings", height=20, selectmode="browse")
        self.cl_tree.heading("#0", text="Cliente", anchor="w")
        self.cl_tree.heading("pend", text="Por revisar")
        self.cl_tree.column("#0", width=200)
        self.cl_tree.column("pend", width=90, anchor="center")
        self.cl_tree.pack(fill="y", expand=True)
        self.cl_tree.bind("<<TreeviewSelect>>", lambda e: self._fill_cameras())
        self.cl_tree.bind("<Double-1>", lambda e: self.client_dialog(self._sel_client()))

        right = ttk.Frame(f, padding=(4, 4, 4, 4))
        right.pack(side="left", fill="both", expand=True)
        # el cliente elegido: nombre, datos y sus acciones
        ch = ttk.Frame(right)
        ch.pack(fill="x")
        self.cl_title = ttk.Label(ch, text="Elegí un cliente", style="Titulo.TLabel")
        self.cl_title.pack(side="left")
        more = ttk.Menubutton(ch, text="Más", width=6)
        self.cl_menu = tk.Menu(more, tearoff=False)
        # (entrenar está todo en su pestaña: esto la abre con el cliente elegido)
        self.cl_menu.add_command(label="Entrenar su IA de hurtos…", command=self.training_dialog)
        if self.is_admin:
            self.cl_menu.add_separator()
            self.cl_menu.add_command(label="Eliminar cliente…", command=self.delete_client)
        more["menu"] = self.cl_menu
        more.pack(side="right", padx=(6, 0))
        ttk.Button(ch, text="Métricas", command=self.metrics_dialog).pack(side="right")
        # el reporte del cliente en PDF, sin pasar por «Métricas» (pedido del dueño, 9 nov: «dentro de un cliente,
        # descargar su PDF con las métricas y listo»)
        pdf = ttk.Menubutton(ch, text="⬇ PDF de métricas")
        pdf_menu = tk.Menu(pdf, tearoff=False)
        for label, days in PDF_PERIODS:
            pdf_menu.add_command(label=label, command=lambda d=days: self.client_pdf(d))
        pdf["menu"] = pdf_menu
        pdf.pack(side="right", padx=(0, 6))
        ttk.Button(ch, text="Editar cliente", command=lambda: self.client_dialog(self._sel_client())).pack(side="right",
                                                                                                         padx=6)
        self.cl_sub = ttk.Label(right, text="", style="Suave.TLabel")
        self.cl_sub.pack(anchor="w")
        self.cl_report = ttk.Label(right, text="", style="Suave.TLabel")  # si el reporte ya se puede mandar
        self.cl_report.pack(anchor="w", pady=(0, 10))

        # sus cámaras
        kh = ttk.Frame(right)
        kh.pack(fill="x", pady=(0, 4))
        self.cam_title = ttk.Label(kh, text="Cámaras", style="Subtitulo.TLabel")
        self.cam_title.pack(side="left")
        ttk.Button(kh, text="＋ Agregar cámaras", command=lambda: self.camera_dialog()).pack(side="right")
        # (10 nov, el dueño: «poco intuitiva… cómo poner a analizar; sacar el en vivo y clips de cada cámara»): una sola
        # columna dice cómo está la cámara («No se analiza», «Analizando · 5 cuadros/s»…), otra si tiene zonas. (11 nov:
        # «no tengo la opción para saber qué se mide, qué alertas salen»): «Mide» y «Avisa de» siempre a la vista
        self.cam_tree = ttk.Treeview(right, columns=("nombre", "estado", "zonas", "mide", "avisa", "alertas"),
                                     show="headings", height=6, selectmode="extended")
        # (los anchos suman lo de antes: con más, la pestaña pedía más ancho que una pantalla de 1366; lo que sobre en
        # la pantalla se reparte entre las que estiran)
        for col, txt, w, stretch in (("nombre", "Cámara", 130, True), ("estado", "Estado", 200, True),
                                     ("zonas", "Zonas", 90, False), ("mide", "Mide", 95, True),
                                     ("avisa", "Avisa de", 160, True), ("alertas", "Alertas hoy", 95, False)):
            self.cam_tree.heading(col, text=txt, anchor="w")
            self.cam_tree.column(col, width=w, stretch=stretch, anchor="center" if col == "alertas" else "w")
        self.cam_tree.pack(fill="x")
        self.cam_tree.bind("<<TreeviewSelect>>", lambda e: self._show_camera())
        self.cam_tree.bind("<Double-1>", lambda e: self.camera_dialog(self._sel_camera()))
        self.cam_tree.bind(estilo.RIGHT_CLICK, self._camera_menu)
        self.cam_tree.bind("<Control-a>", lambda e: self.cam_tree.selection_set(self.cam_tree.get_children()))
        # UNA barra para la cámara elegida, con los dos pasos que importan a la vista: marcar las zonas y empezar a
        # analizar (el botón cambia a «■ Dejar de analizar» si ya se analiza), y qué avisa y qué mide (sin ninguna
        # elegida, de todas las del cliente). Lo demás, en «Más» y con clic derecho.
        # Mirar la cámara es la pestaña «En vivo»; enseñarle hurtos con clips, la pestaña «Entrenar IA hurtos».
        bar = ttk.Frame(right)
        bar.pack(fill="x", pady=(8, 0))
        ttk.Button(bar, text="✎ Marcar zonas", style="Primario.TButton",
                   command=lambda: self.zones_dialog(self._sel_camera())).pack(side="left")
        self.an_btn = ttk.Button(bar, text=ANALYZE_ON, style="Primario.TButton", width=20,
                                 command=lambda: self.set_analyze(None))
        self.an_btn.pack(side="left", padx=6)
        ttk.Button(bar, text="Editar", command=lambda: self.camera_dialog(self._sel_camera())).pack(side="left")
        ttk.Button(bar, text="Alertas que da…", command=self.alerts_dialog).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Qué mide…", command=self.plans_dialog).pack(side="left", padx=(6, 0))
        cmore = ttk.Menubutton(bar, text="Más", width=6)
        self.cam_menu = tk.Menu(cmore, tearoff=False)
        self._fill_camera_menu(self.cam_menu, full=False)
        cmore["menu"] = self.cam_menu
        cmore.pack(side="left", padx=6)
        ttk.Label(right, style="Suave.TLabel", wraplength=960, justify="left", text=CAMERA_STEPS).pack(
            anchor="w", pady=(6, 0))
        # detalle de la cámara elegida: su imagen y sus datos
        det = ttk.Frame(right)
        det.pack(fill="both", expand=True, pady=(10, 0))
        imgf = tk.Frame(det, width=324, height=184, bg="#e4e9f2")
        imgf.pack(side="left", anchor="n")
        imgf.pack_propagate(False)
        self.cam_img = tk.Label(imgf, bg="#e4e9f2", text="Sin imagen", fg="#8a93a6")
        self.cam_img.pack(fill="both", expand=True)
        self._cam_photo = None
        self._previews: dict[tuple, bytes] = {}
        # (ancho pedido chico: toma lo que sobre; con el de fábrica, 80 letras, la pestaña pedía más que 1366)
        self.cam_info = tk.Text(det, height=9, width=40, wrap="word", relief="flat", bg="#ffffff", font=("Segoe UI", 10),
                                padx=12, pady=8, highlightthickness=1, highlightbackground="#d8dee9", spacing1=2)
        self.cam_info.tag_configure("titulo", font=("Segoe UI", 12, "bold"), foreground="#011b5d")
        self.cam_info.tag_configure("falta", foreground="#b45309")
        self.cam_info.tag_configure("bien", foreground="#15803d")
        self.cam_info.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self._set_info("Elegí una cámara para ver el detalle.")
        self.notebook.bind("<<NotebookTabChanged>>", self._tab_changed, add="+")
        self._watch_minimized()

    def _watch_minimized(self) -> None:
        """Minimizar la app frena lo que se está mirando, igual que pasar a otra pestaña."""
        def changed(ev) -> None:
            if ev.widget is self.v.root:
                self._visibility_changed()
        self.v.root.bind("<Map>", changed, add="+")
        self.v.root.bind("<Unmap>", changed, add="+")

    def alerts_visible(self) -> bool:
        """¿Se está viendo la pestaña «Alertas»?"""
        try:
            nb, tab = self.notebook, self.tab_alerts
        except AttributeError:  # (sin pestañas: en las pruebas)
            return True
        return tab_visible(self.v.root, nb, tab)

    def _visibility_changed(self) -> None:
        """Cambió la pestaña que se ve o se minimizó la app: lo que no se mira no gasta (30 dic, el dueño: «¿hay alguna
        forma de cargar por pestaña… que sea más liviana?»). «En vivo» lo hace el Agente (`Agent._demand_tick`)."""
        shown = self.alerts_visible()
        player = getattr(self, "player", None)
        if player is not None:
            player.set_hidden(not shown)
        waiting = getattr(self, "_clip_waiting", None)
        if shown and waiting is not None:
            self._clip_waiting = None
            self._clip_first(*waiting)
        trainer = getattr(self, "trainer", None)
        if trainer is not None and not tab_visible(self.v.root, self.notebook, self.tab_train):
            trainer.on_hide()

    def _fill_camera_menu(self, menu, full: bool) -> None:
        """Opciones de la cámara: en «Más» van las de menos uso; con clic derecho, todas."""
        sel = self._sel_camera
        if full:
            menu.add_command(label="✎ Marcar zonas…", command=lambda: self.zones_dialog(sel()))
            menu.add_command(label=self._analyze_label(), command=lambda: self.set_analyze(None))
            menu.add_command(label="Editar…", command=lambda: self.camera_dialog(sel()))
            menu.add_command(label="Alertas que da…", command=self.alerts_dialog)
            menu.add_command(label="Qué mide…", command=self.plans_dialog)
            menu.add_separator()
        menu.add_command(label="Ver en la pestaña «En vivo»", command=lambda: self.watch_live(sel()))
        menu.add_command(label="Probar conexión", command=lambda: self.probe(sel()))
        menu.add_command(label="Bajar grabación…", command=self.recording_dialog)
        menu.add_command(label="Nombres e imágenes de todas…", command=self.names_dialog)
        menu.add_command(label="Elegir todas", command=lambda: self.cam_tree.selection_set(self.cam_tree.get_children()))
        if self.is_admin:
            menu.add_separator()
            menu.add_command(label="Eliminar…", command=self.delete_camera)

    def _camera_menu(self, ev) -> None:
        row = self.cam_tree.identify_row(ev.y)
        if not row:
            return
        if row not in self.cam_tree.selection():
            self.cam_tree.selection_set(row)
        menu = self.tk.Menu(self.cam_tree, tearoff=False)
        self._fill_camera_menu(menu, full=True)
        try:
            menu.tk_popup(ev.x_root, ev.y_root)
        finally:
            menu.grab_release()

    def _sel_cameras(self) -> list[dict]:
        sel = set(self.cam_tree.selection())
        return [c for c in self.cameras if str(c["id"]) in sel]

    def _target_cameras(self) -> tuple[list[dict], bool]:
        """Para «Alertas que da…» y «Qué mide…»: las cámaras elegidas o, sin ninguna elegida, todas las del cliente
        (y si fueron todas)."""
        cams = self._sel_cameras()
        if cams:
            return cams, False
        client = self._sel_client()
        return ([c for c in self.cameras if client and c["client_id"] == client["id"]], True)

    def _analyze_label(self) -> str:
        cams = self._sel_cameras()
        return ANALYZE_OFF if cams and all(c.get("analyzed") for c in cams) else ANALYZE_ON

    def _tab_changed(self, _e=None) -> None:
        """Al volver a una pestaña se pide lo último (no hay botones «Actualizar»)."""
        try:
            tab = self.notebook.select()
        except Exception:  # noqa: BLE001
            return
        try:
            cierres.note(pestaña=str(self.notebook.tab(tab, "text")).strip())
        except Exception:  # noqa: BLE001
            pass
        self._visibility_changed()
        if tab == str(getattr(self, "tab_home", "")):
            self.home.on_show()
        elif tab == str(self.tab_clients) and self.clients:
            self.refresh_all()
        elif tab == str(self.tab_alerts):
            self.load_alerts()
        elif tab == str(getattr(self, "tab_train", "")):
            self.trainer.on_show()
        elif tab == str(getattr(self, "tab_objects", "")):
            self.objects_tab.on_show()
        elif self.is_admin and tab == str(getattr(self, "tab_admin", "")):
            self.load_users()
        elif self.is_admin and tab == str(getattr(self, "tab_mq", "")):
            self.load_machines()

    def _set_info(self, text: str, title: str | None = None, step: tuple[str, bool] | None = None) -> None:
        """El recuadro de detalle. `title`: un renglón en grande arriba (el nombre de la cámara). `step`: (texto, ¿está
        lista?) con lo que le falta a la cámara, en naranja (o en verde si no le falta nada)."""
        self.cam_info.configure(state="normal")
        self.cam_info.delete("1.0", "end")
        if title:
            self.cam_info.insert("end", title + "\n", "titulo")
        if step:
            self.cam_info.insert("end", step[0] + "\n", "bien" if step[1] else "falta")
        self.cam_info.insert("end", text)
        self.cam_info.configure(state="disabled")

    def _sel_client(self) -> dict | None:
        sel = self.cl_tree.selection()
        return next((c for c in self.clients if str(c["id"]) == (sel[0] if sel else "")), None)

    def _sel_camera(self) -> dict | None:
        sel = self.cam_tree.selection()
        return next((c for c in self.cameras if str(c["id"]) == (sel[0] if sel else "")), None)

    def _client_of(self, cam: dict | None) -> dict | None:
        return next((c for c in self.clients if c["id"] == (cam or {}).get("client_id")), None)

    def _fill_clients(self, keep_info: bool = False) -> None:
        prev = self.cl_tree.selection()
        self.cl_tree.delete(*self.cl_tree.get_children())
        counts = (getattr(self, "alert_counts", None) or {}).get("clients") or {}
        for c in self.clients:
            pend = (counts.get(str(c["id"])) or {}).get("unreviewed", 0)
            self.cl_tree.insert("", "end", iid=str(c["id"]), text=c["name"], values=(pend or "",))
        if prev and self.cl_tree.exists(prev[0]):
            self.cl_tree.selection_set(prev)
        elif self.clients:
            self.cl_tree.selection_set(str(self.clients[0]["id"]))
        self._fill_cameras(keep_info)

    def _cam_state(self, c: dict) -> str:
        """Cómo está la cámara, en una sola frase: si se analiza y, si se analiza, cómo le va en la máquina."""
        st = c.get("status")
        if not c.get("enabled", True):
            return "Deshabilitada"
        if not c.get("analyzed") and not (st and c.get("agent_id")):
            # nadie la analiza (en «En vivo» se puede mirar igual); un estado sin máquina es de antes de dejarla
            return "No se analiza"
        if not st:
            return "Esperando una máquina de análisis" if not c.get("agent_id") else "Empezando a analizar…"
        if not st.get("agent_online"):
            return "La máquina está desconectada"
        state = st.get("state")
        if state == "en_linea":
            txt = "Analizando" + (f" · {st['fps']:.0f} cuadros/s" if st.get("fps") else "")
            if st.get("idle_pct"):
                txt += f" · {st['idle_pct']}% quieta"
        else:
            txt = STATE_NAMES.get(state, state or "—")
        return txt + (" · solo métricas" if st.get("metrics_only") else "")

    @staticmethod
    def _zones_text(cam: dict) -> str:
        n = len(cam.get("zones") or [])
        return f"✔ {n}" if n else "Sin marcar"

    def _next_step(self, cam: dict, client: dict | None) -> tuple[str, bool]:
        """Qué le falta a la cámara para estar andando, en una frase (y si ya no le falta nada)."""
        if not cam.get("enabled", True):
            return "Está deshabilitada: «Editar» → tildar «Habilitada».", False
        measures = camera_measures(cam, client)
        if not measures:
            return "No mide nada de lo que contrató el cliente: elegilo en «Editar» → «Qué mide esta cámara».", False
        zones = cam.get("zones") or []
        st = cam.get("status") or {}
        if not zones and (cam.get("profile") or "general") != "deposito" and needs_zones(measures):
            lost = ("no avisa «Salida sin pagar» ni «Zona restringida» y no cuenta por sector" if "hurto" in measures
                    else "no cuenta quién entra ni por sector")
            if cam.get("analyzed"):
                return f"Se analiza, pero le faltan las zonas («✎ Marcar zonas»): sin zonas {lost}.", False
            return "Paso 2: «✎ Marcar zonas» (góndolas, caja, salida, entrada). Después, «▶ Empezar a analizar».", False
        if not cam.get("analyzed"):
            if not needs_zones(measures):  # (solo agresiones: mira toda la imagen)
                return ("No le hacen falta zonas (mira toda la imagen): «▶ Empezar a analizar». Hasta entonces no da "
                        "alertas."), False
            return "Paso 3: «▶ Empezar a analizar». Hasta entonces no da alertas ni métricas.", False
        if not cam.get("agent_id") or (st and not st.get("agent_online")):
            return ("Se analiza, pero no hay ninguna máquina de análisis en línea: "
                    + ("prendé una en la pestaña «Máquinas»." if self.is_admin else "avisale a un administrador.")), False
        if st.get("state") in ("sin_conexion", "error", "reconectando"):
            return "La máquina no puede abrir el video de esta cámara: «Más» → «Probar conexión».", False
        if cam.get("private") and not cam.get("faces_ok"):
            # identidad reservada: el servidor no le da la cámara a una máquina que no tapa las caras
            return ("Se analiza, pero la máquina todavía no avisó que tapa las caras: recién marcada tarda un minuto; "
                    "si sigue así, la máquina es de una versión anterior y la toma al actualizarse (cada noche)."), False
        return "Lista: se analiza en una máquina y da alertas y métricas.", True

    def _fill_cameras(self, keep_info: bool = False) -> None:
        c = self._sel_client()
        prev_cam = self.cam_tree.selection()
        self.cam_tree.delete(*self.cam_tree.get_children())
        if not c:
            self.cl_title.configure(text="Elegí un cliente")
            self.cl_sub.configure(text="")
            self.cl_report.configure(text="")
            return
        cams = [x for x in self.cameras if x["client_id"] == c["id"]]
        cnt = ((getattr(self, "alert_counts", None) or {}).get("clients") or {}).get(str(c["id"])) or {}
        plans = ", ".join(PLAN_NAMES.get(p, p) for p in c.get("plans") or []) or "sin planes"
        web = f"acceso web: {c['web_username']}" if c.get("web_username") else "sin acceso web"
        hours = "con horario" if c.get("hours") else "sin horario (24 h)"
        self.cl_title.configure(text=c["name"])
        self.cl_sub.configure(text=f"{plans}  ·  {hours}  ·  {web}  ·  alertas: {cnt.get('today', 0)} hoy, "
                                   f"{cnt.get('week', 0)} en 7 días, {cnt.get('unreviewed', 0)} por revisar")
        # si el reporte de métricas ya se le puede mandar al cliente (19 dic): con lo que la app ya sabe de sus cámaras
        try:
            ready_text, ready = check_summary(local_report_check(c, cams)) if REPORT_PLANS & set(client_plans(c)) else ("", True)
        except Exception:  # noqa: BLE001 - un aviso nunca rompe la lista de cámaras
            ready_text, ready = "", True
        self.cl_report.configure(text=ready_text, style="Suave.TLabel" if ready else "Aviso.TLabel")
        analyzed = sum(1 for x in cams if x.get("analyzed"))
        self.cam_title.configure(text=f"Cámaras ({len(cams)})" + (
            f" · {analyzed} se {'analiza' if analyzed == 1 else 'analizan'}" if analyzed else
            " · ninguna se analiza todavía" if cams else ""))
        counts = (getattr(self, "alert_counts", None) or {}).get("cameras") or {}
        for cam in cams:
            self.cam_tree.insert("", "end", iid=str(cam["id"]), values=(
                cam["name"], self._cam_state(cam),
                # (una cámara que mide solo agresiones mira toda la imagen: no le faltan zonas)
                self._zones_text(cam) if cam.get("zones") or needs_zones(camera_measures(cam, c)) else "No lleva",
                measures_text(cam, c), warns_text(cam, c),
                (counts.get(str(cam["id"])) or {}).get("today", 0) or ""))
        if prev_cam and all(self.cam_tree.exists(i) for i in prev_cam):
            self.cam_tree.selection_set(prev_cam)  # sigue elegida (el detalle se actualiza solo si no hay otra cosa)
        elif not keep_info:
            self._show_preview(None)
            if not cams:
                self._set_info("Con «＋ Agregar cámaras» (arriba a la derecha) se cargan las cámaras de este cliente: "
                               "por Hik-Connect o con el link RTSP del grabador.", title="Este cliente no tiene cámaras")
            else:
                self._set_info("Elegí una cámara de la lista para ver su imagen, qué mide, de qué avisa y qué le "
                               "falta. Sin ninguna elegida, «Alertas que da…» y «Qué mide…» cambian todas las cámaras "
                               "del cliente.")
        self._show_analyze_button()

    def _show_analyze_button(self) -> None:
        """El botón de analizar dice lo que va a hacer con lo elegido: empezar (en azul) o dejar de analizar."""
        label = self._analyze_label()
        self.an_btn.configure(text=label, style="Primario.TButton" if label == ANALYZE_ON else "TButton")

    def _show_camera(self) -> None:
        cams = self._sel_cameras()
        self._show_analyze_button()
        cam = cams[0] if len(cams) == 1 else None
        if len(cams) > 1:
            self._show_preview(None)
            on = sum(1 for c in cams if c.get("analyzed"))
            return self._set_info(", ".join(c["name"] for c in cams[:8]) + ("…" if len(cams) > 8 else "")
                                  + f"\n{on} se {'analiza' if on == 1 else 'analizan'} y {len(cams) - on} no. Con varias "
                                  "elegidas se puede empezar o dejar de analizar, elegir las alertas que dan y qué "
                                  "miden (los botones de arriba), y en «Más»: bajar grabación y eliminar.",
                                  title=f"{len(cams)} cámaras elegidas")
        if not cam:
            return
        self._show_preview(cam)
        if getattr(self, "_info_locked", None) == cam["id"]:
            return  # se está mostrando el resultado de una prueba: no pisarlo
        self._info_locked = None
        st = cam.get("status") or {}
        owner = self._client_of(cam)
        zones = ", ".join(f"{z['name']} ({ZONE_NAMES.get(z['type'], z['type'])}{' · espera' if z.get('wait') else ''})"
                          for z in cam.get("zones") or []) or "ninguna todavía"
        table_warn = ("\n⚠ Para medir las mesas, marcá cada una con la zona «Mesa» (✎ Marcar zonas: la mesa con sus "
                      "sillas)." if table_zone_missing(cam, owner) else "")
        staff_warn = table_warn + ("\n⚠ Para medir empleados, marcá la zona «Personal (empleados)» con «✎ Marcar zonas» (detrás del "
                      "mostrador, la caja por dentro)." if staff_zone_missing(cam, owner) else "")
        conn = (f"Hik-Connect · grabador {cam.get('hpp_serial') or '—'} · canal {cam.get('channel')}"
                if cam.get("brand") == "hikconnect" else
                f"{BRAND_NAMES.get(cam.get('brand'), '')} {cam.get('host')} · canal {cam.get('channel')} · RTSP "
                f"{cam.get('rtsp_port')} · HTTP {cam.get('http_port')}")
        state = self._cam_state(cam) + ((" · " + st["error"]) if st.get("error") else "")
        if cam.get("analyzed") and cam.get("analyzer_name"):
            state += f" · en {cam['analyzer_name']}"
        # primero qué mide y de qué avisa (11 nov: «tiene que quedar más a la vista»); se cambian con los botones
        # «Qué mide…» y «Alertas que da…», justo arriba
        measures = camera_measures(cam, owner)
        lines = [f"Mide: {measures_text(cam, owner, short=False)}"]
        if "hurto" in measures or set(SECURITY_PLANS) & set(measures):
            on, off = camera_warns(cam, owner)
            lines.append("Avisa de: " + (", ".join(on) if on else "nada"))
            if off:
                lines.append("No avisa: " + "; ".join(f"{name.lower()} ({why})" for name, why in off))
        elif measures:
            lines.append("Avisa de: nada (no mide hurtos ni «Violencia y acoso»: solo cuenta)")
        if PRIVATE_PLAN in measures:
            lines.append(private_text(cam))
        lines += [f"Estado: {state}", f"Zonas: {zones}{staff_warn}"]
        lines.append(f"Tipo: {PROFILE_NAMES.get(cam.get('profile') or 'general', '').split(' (')[0]} · "
                     f"{int(cam.get('process_fps') or 5)} cuadros por segundo · "
                     f"{MODE_NAMES.get(cam.get('mode'), cam.get('mode'))}"
                     + ((" · detección: " + detection_text(cam) + detection_pending(cam)) if detection_text(cam) else ""))
        lines.append(f"Conexión: {conn}")
        video, times = video_text(st)
        if video:
            lines.append(f"Video que llega: {video}" + (
                f" — pesado: decodificarlo le cuesta a la máquina unas {times} veces más que la calidad recomendada "
                "(640×360 a 8 cuadros por segundo). "
                + ("Está en calidad principal: probá la secundaria en «Editar»." if cam.get("detect_stream") == "main"
                   else "Pedí que bajen la segunda calidad en el grabador.") if times else "")
                + squashed_text(st))
        if nvr_text(st):  # el grabador entrega otro momento (su reloj): se ve acá, para el técnico
            lines.append(nvr_text(st))
        if clip_fluid_text(st):  # cuántos clips armó la máquina con todos los cuadros de la cámara
            lines.append(clip_fluid_text(st))
        if nvr_fluid_text(st):  # cuántas alertas llegaron con el video del grabador y a qué espera lo entrega
            lines.append(nvr_fluid_text(st))
        self._set_info("\n".join(lines), title=cam["name"], step=self._next_step(cam, owner))

    def _show_preview(self, cam: dict | None) -> None:
        """La última imagen de la cámara al lado del detalle (se baja una vez por imagen nueva)."""
        self._preview_for = cam["id"] if cam else None
        if not cam or not cam.get("has_preview"):
            self._cam_photo = None
            self.cam_img.configure(image="", text="Sin imagen todavía" if cam else "")
            if cam:  # todavía sin imagen propia: la de un clip suyo subido en esta PC, si hay
                frame = self._clip_frame(cam)
                if frame is not None:
                    self._cam_photo = ppm_photo(self.tk, frame, 320, 180)
                    self.cam_img.configure(image=self._cam_photo, text="")
            return
        key = (cam["id"], cam.get("preview_at"))
        if key in self._previews:
            return self._put_preview(cam["id"], self._previews[key])

        def done(data):
            self._previews[key] = data
            self._put_preview(cam["id"], data)
        self.bg.run(lambda: self.api.download(f"/api/cameras/{cam['id']}/preview"), done, lambda e: None)

    def _put_preview(self, cam_id: int, data: bytes) -> None:
        if self._preview_for != cam_id:
            return  # ya eligieron otra
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        self._cam_photo = ppm_photo(self.tk, img, 320, 180)
        self.cam_img.configure(image=self._cam_photo, text="")

    # ---------- diálogos de cliente ----------
    def _dialog(self, title: str, width: int = 520):
        top = self.tk.Toplevel(self.v.root)
        top.title(title)
        top.transient(self.v.root)
        top.resizable(False, False)
        frm = self.ttk.Frame(top, padding=14)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1, minsize=max(120, width - 200))

        def center() -> None:  # centrado sobre la ventana principal
            try:
                top.update_idletasks()
                r = self.v.root
                x = r.winfo_rootx() + max(0, (r.winfo_width() - top.winfo_width()) // 2)
                y = r.winfo_rooty() + max(0, (r.winfo_height() - top.winfo_height()) // 3)
                top.geometry(f"+{x}+{y}")
            except Exception:
                pass
        top.after(20, center)
        return top, frm

    def _row(self, frm, r: int, label: str, widget) -> None:
        self.ttk.Label(frm, text=label).grid(row=r, column=0, sticky="w", pady=3, padx=(0, 10))
        widget.grid(row=r, column=1, sticky="ew", pady=3)

    def client_dialog(self, c: dict | None = None) -> None:
        tk, ttk = self.tk, self.ttk
        c = c or {}
        top, frm = self._dialog("Editar cliente" if c.get("id") else "Nuevo cliente")
        v = {k: tk.StringVar(value=c.get(k) or d) for k, d in (("name", ""), ("timezone", "America/Montevideo"),
             ("contact_whatsapp", ""), ("contact_email", ""), ("telegram_chat_id", ""))}
        labels = {"name": "Nombre", "timezone": "Zona horaria", "contact_whatsapp": "WhatsApp (opcional)",
                  "contact_email": "Email (opcional)", "telegram_chat_id": "Chat de Telegram (opcional)"}
        for i, (k, lab) in enumerate(labels.items()):
            self._row(frm, i, lab, ttk.Entry(frm, textvariable=v[k]))
        plans = {p: tk.BooleanVar(value=p in (c.get("plans") or ["hurto"])) for p in PLAN_NAMES}
        pf = ttk.LabelFrame(frm, text="Planes contratados", padding=6)
        pf.grid(row=10, column=0, columnspan=2, sticky="ew", pady=8)
        for i, (p, t) in enumerate(PLAN_NAMES.items()):  # (de a dos por renglón: la ventana entra en 768 de alto)
            ttk.Checkbutton(pf, text=t, variable=plans[p]).grid(row=i // 2, column=i % 2, sticky="w", padx=(0, 24))
        ttk.Label(pf, text="Sin «Detección de hurtos», «Violencia y acoso» ni «Prevenir acoso» las cámaras quedan en "
                           "«solo métricas»: 2-3 cuadros por segundo y sin clips (mucho más barato). «Prevenir acoso» "
                           "va siempre con las caras tapadas (identidad reservada).", foreground="#666",
                  wraplength=560, justify="left").grid(row=9, column=0, columnspan=2, sticky="w", pady=(2, 0))

        # horario del local: con el local cerrado la PC central no abre el video (ahorra internet y análisis)
        of = ttk.LabelFrame(frm, text="Horario del local (fuera de horario no se gasta video ni análisis)", padding=6)
        of.grid(row=11, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        cur_hours = c.get("hours") or {}
        hours = {d: tk.StringVar(value=cur_hours.get(d) or "") for d in DAYS}
        for i, d in enumerate(DAYS):
            r, col = i % 4, (i // 4) * 2
            ttk.Label(of, text=DAY_NAMES[d]).grid(row=r, column=col, sticky="w", padx=(0 if col == 0 else 14, 6), pady=1)
            ttk.Entry(of, textvariable=hours[d], width=22).grid(row=r, column=col + 1, sticky="w", pady=1)

        def copy_monday() -> None:
            for d in DAYS[1:5]:
                hours[d].set(hours["lun"].get())
        ttk.Button(of, text="Martes a viernes = lunes", command=copy_monday).grid(row=3, column=2, columnspan=2,
                                                                                   sticky="w", padx=(14, 0))
        hours_note = tk.StringVar()
        ttk.Label(of, textvariable=hours_note, foreground="#666", justify="left", wraplength=460).grid(
            row=4, column=0, columnspan=4, sticky="w", pady=(4, 0))

        def hours_changed(*_):
            try:
                week = open_hours_per_week({d: var.get() for d, var in hours.items()})
            except ValueError as exc:
                return hours_note.set(f"⚠ {exc}")
            base = ("Ej. 09:00-17:00 · cortado: 09:00-13:00, 16:00-20:00 · vacío = cerrado. Se empieza "
                    "15 min antes de abrir y se sigue 15 min después de cerrar.")
            if week >= 24 * 7:
                hours_note.set(base + "\nSin horario: las cámaras se miran las 24 h.")
            else:
                hours_note.set(base + f"\nAbierto {week:.0f} h por semana: se mira el {week / (24 * 7):.0%} "
                                      "del tiempo (ahorro de internet y análisis en el resto).")
        for var in hours.values():
            var.trace_add("write", hours_changed)
        hours_changed()

        # acceso a la web: con esto el dueño del comercio entra y ve sus hurtos, alertas y métricas
        had_user = bool(c.get("web_username"))
        # segunda columna (acceso web y dónde se analiza): así la ventana entra en la pantalla de una notebook.
        # Nada de cámaras acá (pedido del dueño, 30 oct): la conexión se carga en cada cámara
        right = ttk.Frame(frm)
        right.grid(row=0, column=2, rowspan=15, sticky="n", padx=(16, 0))
        right.columnconfigure(0, weight=1, minsize=420)
        wf = ttk.LabelFrame(right, text="Acceso a la web del cliente", padding=6)
        wf.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        wf.columnconfigure(1, weight=1)
        web_user = tk.StringVar(value=c.get("web_username") or "")
        web_pass = tk.StringVar()
        ttk.Label(wf, text="Usuario").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=2)
        ttk.Entry(wf, textvariable=web_user).grid(row=0, column=1, columnspan=2, sticky="ew", pady=2)
        ttk.Label(wf, text="Clave").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=2)
        ttk.Entry(wf, textvariable=web_pass).grid(row=1, column=1, sticky="ew", pady=2)
        ttk.Button(wf, text="Generar", command=lambda: web_pass.set(make_password())).grid(row=1, column=2, padx=(6, 0))
        ttk.Label(wf, text=("Dejá la clave vacía para no cambiarla." if had_user else
                            "Mínimo 8 caracteres. Se la pasás al cliente por privado."),
                  foreground="#666").grid(row=2, column=0, columnspan=3, sticky="w")
        loc = tk.StringVar(value=LOCATION_NAMES.get(c.get("analysis_location") or "general"))
        if self.is_admin:
            lf = ttk.LabelFrame(right, text="Qué cámaras se analizan (en las máquinas)", padding=6)
            lf.grid(row=1, column=0, sticky="ew", pady=(0, 8))
            ttk.Combobox(lf, textvariable=loc, values=list(LOCATION_NAMES.values()), state="readonly",
                         width=40).pack(anchor="w")
            ttk.Label(lf, text="Lo normal es ir cámara por cámara con «▶ Empezar a analizar». «Todas sus cámaras» "
                               "pasa el cliente entero (salvo las que se dejaron de analizar).", foreground="#666",
                      wraplength=400,
                      justify="left").pack(anchor="w", pady=(2, 0))
        # (a la derecha, donde sobra lugar: a la izquierda ya no entraba en 768 de alto)
        nf = ttk.LabelFrame(right, text="Qué mide cada cámara", padding=6)
        nf.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(nf, text="Cada cámara mide los planes que le elijas (en la cámara, «Qué mide»); los números se suman "
                           "por cliente. El tiempo de espera (caja, mostrador, fila) va con «Métricas de comercio» y se "
                           "marca en la zona («Medir el tiempo de espera acá»). «Seguimiento de empleados» reconoce a los "
                           "empleados por la zona «Personal (empleados)» de cada cámara (o porque llegan con el local "
                           "cerrado).", foreground="#666", wraplength=400, justify="left").pack(anchor="w")

        if not c.get("id") and not web_user.get():
            # sugerir el usuario a partir del nombre (se puede cambiar)
            def suggest(*_):
                if not getattr(suggest, "touched", False):
                    web_user.set(slug_user(v["name"].get()))
            v["name"].trace_add("write", suggest)
            web_user.trace_add("write", lambda *_: setattr(suggest, "touched", web_user.get() != slug_user(v["name"].get())))

        def save() -> None:
            body = {k: (var.get().strip() or None) for k, var in v.items()}
            body["timezone"] = body["timezone"] or "America/Montevideo"
            body["webhook_url"] = c.get("webhook_url")
            body["plans"] = [p for p, var in plans.items() if var.get()]
            body["known_plans"] = list(PLAN_NAMES)  # así el servidor no conserva lo que se destildó acá
            if not body["plans"]:  # (el servidor tampoco lo acepta: sin planes las cámaras no sabrían qué medir)
                return self.mb.showwarning(NOMBRE, "Elegí al menos un plan para el cliente.", parent=top)
            body["hours"] = {d: var.get().strip() for d, var in hours.items()}
            if self.is_admin:
                body["analysis_location"] = next((k for k, t in LOCATION_NAMES.items() if t == loc.get()), "general")
            try:
                open_hours_per_week(body["hours"])
            except ValueError as exc:
                return self.mb.showwarning(NOMBRE, f"Horario: {exc}", parent=top)
            if not body["name"]:
                return self.mb.showwarning(NOMBRE, "Falta el nombre", parent=top)
            user, pwd = web_user.get().strip(), web_pass.get().strip()
            if user and not had_user and not pwd:
                return self.mb.showwarning(NOMBRE, "Falta la clave para la web (o tocá «Generar»).", parent=top)
            if pwd and len(pwd) < 8:
                return self.mb.showwarning(NOMBRE, "La clave necesita al menos 8 caracteres.", parent=top)
            if had_user and not user:
                return self.mb.showwarning(NOMBRE, "El usuario para la web no puede quedar vacío.", parent=top)
            body["web_username"], body["web_password"] = user or None, pwd or None

            def done(res):
                top.destroy()
                self.refresh_all()
                if pwd:  # se creó el acceso o se cambió la clave: mostrar los datos para pasárselos
                    self.web_access_dialog(res.get("name") or body["name"], user, pwd)
            self.bg.run(lambda: (self.api.put(f"/api/clients/{c['id']}", body) if c.get("id")
                                 else self.api.post("/api/clients", body)), done, lambda e: self.mb.showerror(NOMBRE, str(e), parent=top))
        bb = ttk.Frame(frm)
        bb.grid(row=15, column=0, columnspan=3, sticky="e")
        ttk.Button(bb, text="Cancelar", command=top.destroy).pack(side="right")
        ttk.Button(bb, text="Guardar", style="Primario.TButton", command=save).pack(side="right", padx=6)

    def export_dialog(self) -> None:
        """Exportar métricas: en PDF (el reporte para leer o mandar, el mismo que baja la web) o para Excel (CSV, una
        fila por cámara y día u hora). Entre dos fechas; el PDF es de un cliente, el Excel puede ser de todos."""
        tk, ttk = self.tk, self.ttk
        c = self._sel_client()
        top, frm = self._dialog("Exportar métricas", width=480)
        todos = "Todos los clientes (solo Excel)"
        formats = ("PDF: el reporte para leer o mandar", "Excel: una fila por cámara y día u hora")
        fmt = tk.StringVar(value=formats[0])
        who = tk.StringVar(value=c["name"] if c else todos)
        today = datetime.now().date()
        d1 = tk.StringVar(value=(today - timedelta(days=6)).strftime("%d/%m/%Y"))
        d2 = tk.StringVar(value=today.strftime("%d/%m/%Y"))
        grp = tk.StringVar(value="Por día")
        self._row(frm, 0, "Formato", ttk.Combobox(frm, textvariable=fmt, state="readonly", values=formats, width=40))
        self._row(frm, 1, "Cliente", ttk.Combobox(frm, textvariable=who, state="readonly",
                                                 values=[x["name"] for x in self.clients] + [todos]))
        self._row(frm, 2, "Desde (dd/mm/aaaa)", ttk.Entry(frm, textvariable=d1))
        self._row(frm, 3, "Hasta (dd/mm/aaaa)", ttk.Entry(frm, textvariable=d2))
        grp_box = ttk.Combobox(frm, textvariable=grp, state="readonly", values=["Por día", "Por hora"])
        self._row(frm, 4, "Agrupar (Excel)", grp_box)
        ttk.Label(frm, text="En la hora del local: entradas y salidas, tiempos (también el de espera), zonas, empleados, vehículos y alertas, según los planes.", style="Suave.TLabel", wraplength=440, justify="left").grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))

        def fmt_changed(*_):
            grp_box.configure(state="disabled" if fmt.get() == formats[0] else "readonly")
        fmt.trace_add("write", fmt_changed)
        fmt_changed()

        def go() -> None:
            try:
                a = datetime.strptime(d1.get().strip(), "%d/%m/%Y").date()
                b = datetime.strptime(d2.get().strip(), "%d/%m/%Y").date()
            except ValueError:
                return self.mb.showwarning(NOMBRE, "Fechas con formato dd/mm/aaaa (por ejemplo 01/11/2026).", parent=top)
            pdf = fmt.get() == formats[0]
            cl = next((x for x in self.clients if x["name"] == who.get()), None)
            if pdf and cl is None:
                return self.mb.showwarning(NOMBRE, "El PDF es de un cliente: elegilo en «Cliente».", parent=top)
            from tkinter import filedialog

            name = (cl["name"] if cl else "todos").replace(" ", "_")
            ext = ".pdf" if pdf else ".csv"
            path = filedialog.asksaveasfilename(
                parent=top, defaultextension=ext,
                filetypes=[("PDF", "*.pdf")] if pdf else [("CSV para Excel", "*.csv")],
                initialfile=f"metricas_{name}_{a:%Y-%m-%d}_a_{b:%Y-%m-%d}{ext}")
            if not path:
                return

            if pdf:  # (si falta configurar, avisa y ofrece el borrador interno)
                return self.fetch_report(cl, a, b, path, parent=top, after=top.destroy)

            def work():
                return self.api.get("/api/metrics/export", client_id=cl["id"] if cl else None, desde=a.isoformat(),
                                    hasta=b.isoformat(), agrupar="hora" if grp.get() == "Por hora" else "dia")

            def done(data):
                Path(path).write_bytes(data if isinstance(data, bytes) else str(data).encode("utf-8"))
                top.destroy()
                if self.mb.askyesno(NOMBRE, f"Listo: {path}\n\n¿Abrirlo ahora?"):
                    open_file(path)
            self.bg.run(work, done, lambda e: self.mb.showerror(NOMBRE, str(e), parent=top))
        bb = ttk.Frame(frm)
        bb.grid(row=6, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(bb, text="Cancelar", command=top.destroy).pack(side="right")
        ttk.Button(bb, text="Exportar", style="Primario.TButton", command=go).pack(side="right", padx=6)

    def hikconnect_cameras(self, client: dict, pick: Callable[[list[dict]], None] | None, parent=None,
                           multi: bool = False, listed: Callable[[list[dict]], None] | None = None) -> None:
        """Lista las cámaras que ve la API de Hik-Connect del cliente. Con `pick`, se eligen (una o varias);
        `listed` recibe la lista apenas llega (aunque no se elija nada)."""
        tk, ttk = self.tk, self.ttk
        if not client or not client.get("hc_app_key"):
            return self.mb.showwarning(NOMBRE, "Primero cargá la clave de Hik-Connect en el cliente "
                                                "(Editar cliente → recuadro Hik-Connect).", parent=parent)

        def done(res):
            cams = sorted(res.get("cameras") or [], key=lambda x: (x["serial"], x["channel"] or 0, x["name"]))
            if listed is not None:
                listed(cams)
            top, frm = self._dialog(f"Hik-Connect · {client['name']}", width=620)
            ttk.Label(frm, text=f"{len(cams)} cámaras · servidor {res.get('server') or '—'}"
                               + ("\nElegí una o varias (Ctrl o Shift) y tocá «Usar»." if pick and multi else
                                  "\nElegí una y tocá «Usar»." if pick else "")).grid(row=0, column=0, sticky="w")
            lb = tk.Listbox(frm, height=min(18, max(4, len(cams))), width=80,
                            selectmode="extended" if multi else "browse")
            for x in cams:  # (`loaded`: ya está cargada en este cliente, con ese nombre; un servidor viejo no lo manda.
                # Va al principio: al final del renglón se cortaba con nombres largos)
                lb.insert("end", f"{'✔ ya cargada («' + x['loaded'] + '»)  ·  ' if x.get('loaded') else ''}"
                                 f"{x['name']}  ·  serie {x['serial'] or '—'}  ·  canal {x['channel'] or '?'}"
                                 f"{'  ·  ' + x['device_name'] if x.get('device_name') else ''}")
                if x.get("loaded"):
                    lb.itemconfigure("end", foreground="#888")
            lb.grid(row=1, column=0, sticky="ew", pady=6)
            bb = ttk.Frame(frm)
            bb.grid(row=2, column=0, sticky="e")
            ttk.Button(bb, text="Cerrar", command=top.destroy).pack(side="right")
            if pick:
                def use():
                    sel = [cams[i] for i in lb.curselection()]
                    if sel:
                        pick(sel)
                        top.destroy()
                ttk.Button(bb, text="Usar", command=use).pack(side="right", padx=6)
                if multi:
                    ttk.Button(bb, text="Todas", command=lambda: lb.select_set(0, "end")).pack(side="right")
        self.bg.run(lambda: self.api.get(f"/api/clients/{client['id']}/hikconnect/cameras"), done,
                    lambda e: self.mb.showerror(NOMBRE, f"Hik-Connect: {e}", parent=parent))

    def web_access_dialog(self, name: str, user: str, pwd: str) -> None:
        """Datos de acceso a la web para pasarle al cliente, con botón para copiarlos."""
        ttk = self.ttk
        url = self.api.server
        text = (f"Hola, estos son tus datos para ver tu comercio en {NOMBRE}:\n\nPágina: {url}\n"
                f"Usuario: {user}\nClave: {pwd}\n\nAhí vas a ver tus alertas, los hurtos revisados y el resumen del día.")
        top, frm = self._dialog(f"Acceso web de {name}", width=480)
        ttk.Label(frm, text="Pasale estos datos al cliente por privado (WhatsApp o en persona):").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        box = self.tk.Text(frm, height=8, width=58, wrap="word", font=("Segoe UI", 10))
        box.insert("1.0", text)
        box.grid(row=1, column=0, columnspan=2, sticky="ew")

        def copy():
            self.v.root.clipboard_clear()
            self.v.root.clipboard_append(text)
            btn.configure(text="Copiado ✓")
        bb = ttk.Frame(frm)
        bb.grid(row=2, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(bb, text="Cerrar", command=top.destroy).pack(side="right")
        btn = ttk.Button(bb, text="Copiar", command=copy)
        btn.pack(side="right", padx=6)

    def user_access_dialog(self, user: str, pwd: str, role: str, client: str = "") -> None:
        """Los datos de un usuario con su clave nueva, para pasárselos (es la única vez que se ve la clave). Un usuario
        de cliente entra a la web; uno del equipo, a la app."""
        if role == "cliente":
            return self.web_access_dialog(client or user, user, pwd)
        ttk = self.ttk
        url = self.api.server
        text = (f"Hola, estos son tus datos para entrar a la app de {NOMBRE}:\n\nUsuario: {user}\nClave: {pwd}\n\n"
                f"La app se baja entrando a {url} con estos datos.")
        top, frm = self._dialog(f"Datos de {user}", width=480)
        ttk.Label(frm, text="Pasáselos por privado (WhatsApp o en persona). Después de cerrar esta ventana la clave ya "
                            "no se puede volver a ver.", wraplength=450, justify="left").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        box = self.tk.Text(frm, height=7, width=58, wrap="word", font=("Segoe UI", 10))
        box.insert("1.0", text)
        box.grid(row=1, column=0, columnspan=2, sticky="ew")

        def copy():
            self.v.root.clipboard_clear()
            self.v.root.clipboard_append(text)
            btn.configure(text="Copiado ✓")
        bb = ttk.Frame(frm)
        bb.grid(row=2, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(bb, text="Cerrar", command=top.destroy).pack(side="right")
        btn = ttk.Button(bb, text="Copiar", command=copy)
        btn.pack(side="right", padx=6)

    def delete_client(self) -> None:
        c = self._sel_client()
        if not c:
            return
        # un sí o no (pedido del dueño, 30 oct: escribir el nombre era engorroso); «No» viene elegido
        if not self.mb.askyesno(NOMBRE, f"¿Eliminar el cliente «{c['name']}»?\n\nSe borran también TODAS sus cámaras, "
                                         "alertas y clips, métricas y usuarios. No se puede deshacer.",
                                icon="warning", default="no"):
            return
        self.bg.run(lambda: self.api.delete(f"/api/clients/{c['id']}"), lambda _: self.refresh_all(), self.err)

    # ---------- diálogos de cámara ----------
    def camera_dialog(self, cam: dict | None = None) -> None:
        """Alta o edición de cámaras (pedido del dueño, 30 oct: en el cliente no va nada de cámaras). Se elige la marca:
        Hikvision o Dahua → se pega el link RTSP que pasa el técnico (el mismo que abre en VLC) y se completan solos
        dirección, puerto, usuario, clave, canal y calidad; varios links (uno por línea) = una cámara por link. O
        Hikvision por Hik-Connect (sin abrir puertos): se eligen de la lista de la API y la clave de Hik-Connect del
        cliente se carga acá. La marca la dice el selector: no se adivina."""
        tk, ttk = self.tk, self.ttk
        client = self._sel_client()
        if cam is None and client is None:
            return self.mb.showinfo(NOMBRE, "Elegí primero un cliente a la izquierda.")
        cam = cam or {}
        top, frm = self._dialog("Editar cámara" if cam.get("id") else f"Nueva cámara · {client['name']}", 600)
        owner = next((x for x in self.clients if x["id"] == (cam.get("client_id") or (client or {}).get("id"))), client)
        own = owner or {}
        brand0 = cam.get("brand") or ("hikconnect" if own.get("hc_app_key") and own.get("cam_access") != "ip"
                                      else "hikvision")
        brand0 = brand0 if brand0 in BRAND_SEL else "hikvision"  # las viejas «ip» (marca adivinada): se elige acá
        # cámara nueva de un cliente que tenía cargado su grabador (app 1.33): esos datos de arranque
        from_client = not cam.get("id") and bool(own.get("ip_host"))
        pre = (lambda key, d: own.get(key) or d) if from_client else (lambda key, d: d)  # noqa: E731
        v = {
            "name": tk.StringVar(value=cam.get("name", "")),
            "brand": tk.StringVar(value=BRAND_SEL[brand0]),
            "stream": tk.StringVar(value=STREAM_NAMES.get(cam.get("detect_stream") or "sub", STREAM_NAMES["sub"])),
            "mode": tk.StringVar(value=MODE_NAMES.get(cam.get("mode", "vivo"))),
            "host": tk.StringVar(value=cam.get("host") or pre("ip_host", "")),
            "rtsp_port": tk.StringVar(value=str(cam.get("rtsp_port") or pre("ip_rtsp_port", 554))),
            "http_port": tk.StringVar(value=str(cam.get("http_port") or pre("ip_http_port", 80))),
            "channel": tk.StringVar(value=str(cam.get("channel", 1))),
            "username": tk.StringVar(value=cam.get("username") or pre("ip_username", "admin")),
            "password": tk.StringVar(value=""),
            "profile": tk.StringVar(value=PROFILE_NAMES.get(cam.get("profile") or "general")),
            "fps": tk.StringVar(value=str(int(max(5, cam.get("process_fps") or 5)))),
            "off_hours": tk.StringVar(value=OFF_HOURS_NAMES.get(cam.get("off_hours") or "apagada")),
        }
        det0 = camera_detection(cam)  # la detección de personas guardada (5 y sin «lejos» si es nueva)
        v["sens"] = tk.StringVar(value=str(det0.sensitivity))
        far = tk.BooleanVar(value=det0.far)
        enabled = tk.BooleanVar(value=cam.get("enabled", True))
        nvr = tk.BooleanVar(value=cam.get("nvr_clips", True))
        inv = lambda d, val: next((k for k, t in d.items() if t == val), None)  # noqa: E731
        # cámaras elegidas de Hik-Connect: [{id, name, serial, channel}]
        hc_sel: list[dict] = ([{"id": cam.get("hc_resource_id"), "name": cam.get("name"), "serial": cam.get("hpp_serial"),
                                "channel": cam.get("channel")}] if cam.get("brand") == "hikconnect" else [])
        hc_text, hc_key_text = tk.StringVar(), tk.StringVar()

        def show_sel() -> None:
            if not hc_sel:
                hc_text.set("Ninguna elegida")
            elif len(hc_sel) == 1:
                x = hc_sel[0]
                hc_text.set(f"{x.get('name') or '—'} · serie {x.get('serial') or '—'} · canal {x.get('channel') or '?'}")
            else:
                hc_text.set(f"{len(hc_sel)} cámaras (se crea una por cada una)")
            hc_key_text.set("Clave de Hik-Connect del cliente: cargada ✔" if own.get("hc_app_key") else
                            "Falta la clave de Hik-Connect del cliente (AppKey y SecretKey)")
        show_sel()

        def picked(items: list[dict]) -> None:
            hc_sel[:] = items[:1] if cam.get("id") else items
            if len(hc_sel) == 1 and (not v["name"].get().strip() or v["name"].get() == cam.get("name")):
                v["name"].set(hc_sel[0]["name"])
            show_sel()

        def listed(cams: list[dict]) -> None:
            """La lista llegó: la cámara que se está editando toma el canal que dice Hik-Connect aunque no se toque
            «Usar» (si no, guardar mandaba el canal viejo, mal guardado hasta el 6 nov, y deshacía la corrección)."""
            for x in hc_sel:
                same = next((y for y in cams if x.get("id") and y.get("id") == x.get("id")), None)
                if same is not None and same.get("channel"):
                    x["channel"] = same["channel"]
            show_sel()

        def choose_hc() -> None:
            if not own.get("hc_app_key"):  # sin clave no se puede listar: primero la clave, después la lista
                return self.hc_key_dialog(own, top, lambda: (show_sel(), choose_hc()))
            self.hikconnect_cameras(owner, picked, parent=top, multi=not cam.get("id"), listed=listed)

        rows: dict[str, list] = {"hc": [], "ip": [], "adv": []}

        def row(kind: str | None, r: int, label: str, widget) -> None:
            lab = ttk.Label(frm, text=label)
            lab.grid(row=r, column=0, sticky="w", pady=3, padx=(0, 10))
            widget.grid(row=r, column=1, sticky="ew", pady=3)
            if kind:
                rows[kind] += [lab, widget]

        row(None, 0, "Marca", ttk.Combobox(frm, textvariable=v["brand"], values=list(BRAND_SEL.values()), state="readonly"))
        row(None, 1, "Nombre", ttk.Entry(frm, textvariable=v["name"]))
        # --- Hikvision por Hik-Connect
        hc_box = ttk.Frame(frm)
        ttk.Label(hc_box, textvariable=hc_text).pack(side="left", fill="x", expand=True)
        ttk.Button(hc_box, text="Elegir de Hik-Connect…", command=choose_hc).pack(side="left", padx=(6, 0))
        row("hc", 2, "Cámara(s)", hc_box)
        key_box = ttk.Frame(frm)
        ttk.Label(key_box, textvariable=hc_key_text, style="Suave.TLabel").pack(side="left", fill="x", expand=True)
        ttk.Button(key_box, text="Clave de Hik-Connect…",
                   command=lambda: self.hc_key_dialog(own, top, show_sel)).pack(side="left", padx=(6, 0))
        key_box.grid(row=3, column=0, columnspan=2, sticky="ew", pady=3)
        hc_hint = ttk.Label(frm, foreground="#666", justify="left",
                            text="Sin IP ni puertos: el video llega por la nube de Hik-Connect (en el horario del local).\n"
                                 "El grabador tiene que tener APAGADO el cifrado de video. Se pueden elegir varias a la vez.")
        hc_hint.grid(row=4, column=0, columnspan=2, sticky="w", pady=(2, 6))
        rows["hc"] += [key_box, hc_hint]
        # --- Hikvision o Dahua: el link (el de VLC) completa todo lo de abajo
        link_txt = tk.Text(frm, height=1 if cam.get("id") else 2, width=60, wrap="none", relief="solid", borderwidth=1,
                           font=("Segoe UI", 9))
        row("ip", 5, "Link RTSP (el de VLC)" if cam.get("id") else "Link RTSP (el de VLC;\nvarios = uno por línea)",
            link_txt)
        link_note = tk.StringVar(value="Pegá el link y se completa todo lo de abajo." if not cam.get("id") else
                                 "Pegá un link nuevo solo si cambió." + (" Ahora usa un link tal cual."
                                                                        if cam.get("has_source_url") else ""))
        note_box = ttk.Frame(frm)
        note_box.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        note_box.columnconfigure(1, weight=1)
        ttk.Label(note_box, textvariable=link_note, foreground="#666", justify="left", wraplength=560).grid(
            row=0, column=0, columnspan=3, sticky="w")
        # el link armado con los datos de abajo (clave incluida), para pegarlo en VLC y probar (pedido del dueño, 16 nov:
        # «dejá todo visible, contraseña, links»)
        vlc = tk.StringVar()
        ttk.Label(note_box, text="Para VLC:").grid(row=1, column=0, sticky="w", pady=(2, 0))
        ttk.Entry(note_box, textvariable=vlc, state="readonly").grid(row=1, column=1, sticky="ew", padx=(6, 6),
                                                                     pady=(2, 0))

        def copy_vlc() -> None:
            self.v.root.clipboard_clear()
            self.v.root.clipboard_append(vlc.get())
        ttk.Button(note_box, text="Copiar", command=copy_vlc).grid(row=1, column=2, pady=(2, 0))
        rows["ip"].append(note_box)
        # la clave y el link guardados (los trae el servidor al abrir; queda registrado quién los vio)
        stored: dict = {"password": None, "source_url": None}
        row("ip", 7, "IP o DDNS del grabador", ttk.Entry(frm, textvariable=v["host"]))
        row("ip", 8, "Puerto RTSP", ttk.Entry(frm, textvariable=v["rtsp_port"]))
        row("ip", 9, "Canal" if cam.get("id") else "Canal(es): 4 · 1-8 · 1, 2, 5", ttk.Entry(frm, textvariable=v["channel"]))
        row("ip", 10, "Usuario del grabador", ttk.Entry(frm, textvariable=v["username"]))
        row("ip", 11, "Clave del grabador" + (" (vacía = sin cambios)" if cam.get("has_password") else
                                              " (vacía = la del cliente)" if from_client and own.get("ip_has_password")
                                              else ""),
            ttk.Entry(frm, textvariable=v["password"]))
        row("ip", 12, "Calidad del video", ttk.Combobox(frm, textvariable=v["stream"], values=list(STREAM_NAMES.values()),
                                                        state="readonly"))
        adv_open = tk.BooleanVar(value=(cam.get("mode") or "vivo") != "vivo")
        adv_btn = ttk.Checkbutton(frm, text="Más opciones (puerto HTTP, alarmas del grabador)", variable=adv_open,
                                  command=lambda: layout())
        adv_btn.grid(row=13, column=0, columnspan=2, sticky="w", pady=(4, 0))
        rows["ip"].append(adv_btn)
        row("adv", 14, "Puerto HTTP (la página)", ttk.Entry(frm, textvariable=v["http_port"]))
        row("adv", 15, "Modo", ttk.Combobox(frm, textvariable=v["mode"], values=list(MODE_NAMES.values()), state="readonly"))
        cfg = cam.get("alarm_cfg") or {}
        al = {k: tk.BooleanVar(value=k in (cfg.get("event_types") or ["VMD", "fielddetection", "linedetection"])) for k in ALARM_TYPES}
        af = ttk.LabelFrame(frm, text="Alarmas del grabador que se analizan (modos de alarma)", padding=6)
        af.grid(row=16, column=0, columnspan=2, sticky="ew", pady=4)
        for i, (k, t) in enumerate(ALARM_TYPES.items()):
            ttk.Checkbutton(af, text=t, variable=al[k]).grid(row=i // 3, column=i % 3, sticky="w", padx=4)
        nvr_cb = ttk.Checkbutton(frm, text="Bajar el clip de la grabación del grabador (si tiene disco)", variable=nvr)
        nvr_cb.grid(row=17, column=0, columnspan=2, sticky="w")
        rows["adv"] += [af, nvr_cb]
        ttk.Checkbutton(frm, text="Habilitada", variable=enabled).grid(row=18, column=0, columnspan=2, sticky="w",
                                                                      pady=(6, 0))
        frm.rowconfigure(23, weight=1)  # (si la columna de la derecha es más alta, el espacio queda arriba de Guardar)

        # a la derecha, qué mide y cómo se analiza (a la izquierda queda la conexión): así entra en 1366x768 aun con
        # «Más opciones» abierto
        side = ttk.Frame(frm)
        side.grid(row=0, column=2, rowspan=24, sticky="n", padx=(18, 0))
        side.columnconfigure(0, weight=1, minsize=380)
        # qué mide (pedido del dueño, 2 nov): de los planes que contrató el cliente, los que mide esta cámara
        cplans = client_plans(own)
        now = camera_measures(cam, own) if cam.get("id") else cplans
        pv = {p: tk.BooleanVar(value=p in now or len(cplans) == 1) for p in cplans}
        mf = ttk.LabelFrame(side, text="Qué mide esta cámara", padding=6)
        mf.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        theft_lbl = ttk.Label(mf, foreground="#666", wraplength=370, justify="left")

        def plans_changed() -> None:
            if PRIVATE_PLAN in pv and pv[PRIVATE_PLAN].get():
                txt = ("«Prevenir acoso» avisa si alguien agarra a otra persona (o le pega, o la empuja) o si la "
                       "intimida: se aparta y se le vuelve a poner encima, o le amaga un golpe. Mira toda la imagen (sin "
                       "zonas). " + PRIVATE_NOTE)
            elif "violencia" in pv and pv["violencia"].get():
                txt = ("«Violencia y acoso» avisa si alguien agarra, golpea o empuja a otra persona, o si alguien queda en el "
                       "piso; mira en toda la imagen (no hacen falta zonas) a 5 cuadros por segundo o más.")
            elif "hurto" not in cplans:
                txt = ("Este cliente no tiene «Detección de hurtos»: la cámara queda en «solo métricas» (2-3 cuadros "
                       "por segundo, sin alertas ni clips).")
            elif not pv["hurto"].get():
                txt = ("Sin «Detección de hurtos» esta cámara queda en «solo métricas»: 2-3 cuadros por segundo, sin "
                       "alertas ni clips.")
            else:
                txt = ""
            if txt and inv(MODE_NAMES, v["mode"].get()) in ("alarmas", "alarmas_equipo"):
                txt += (" Ojo: en modo alarmas solo se buscan hurtos y no se mide nada: para medir, poné el modo «En vivo» "
                        "(en «Más opciones»).")
            if "empleados" in pv and pv["empleados"].get() and not any(
                    (z or {}).get("type") == "staff" for z in cam.get("zones") or []):
                # (a los empleados se los reconoce por esa zona o porque llegan con el local cerrado)
                txt += ("\n" if txt else "") + ("Para medir empleados, marcá la zona «Personal (empleados)» con «✎ Marcar "
                                                "zonas» (detrás del mostrador, la caja por dentro).")
            theft_lbl.configure(text=txt)
            theft_lbl.pack(anchor="w", pady=(4, 0)) if txt else theft_lbl.pack_forget()
        for p in cplans:
            ttk.Checkbutton(mf, text=PLAN_NAMES[p], variable=pv[p], command=plans_changed,
                            state="disabled" if len(cplans) == 1 else "normal").pack(anchor="w")
        if len(cplans) == 1:  # (no hay qué elegir)
            ttk.Label(mf, text="Es lo único que tiene contratado el cliente.", foreground="#666").pack(anchor="w")
        ttk.Label(mf, text="Los planes los contrata el cliente (Editar cliente); acá se elige cuáles mide esta cámara. "
                           "Los números se suman por cliente.", foreground="#666", wraplength=370,
                  justify="left").pack(anchor="w", pady=(4, 0))
        plans_changed()
        v["mode"].trace_add("write", lambda *_: plans_changed())  # (el aviso del modo alarmas)

        def srow(r: int, label: str, widget, sticky: str = "ew") -> None:
            ttk.Label(side, text=label).grid(row=r, column=0, sticky="w")
            widget.grid(row=r + 1, column=0, sticky=sticky, pady=(1, 8))
        srow(1, "Tipo de cámara (qué mira)", ttk.Combobox(side, textvariable=v["profile"],
                                                          values=list(PROFILE_NAMES.values()), state="readonly"))
        off_cb = ttk.Combobox(side, textvariable=v["off_hours"], values=list(OFF_HOURS_NAMES.values()),
                              state="readonly")
        srow(3, "Con el local cerrado", off_cb)
        hours_txt = ("Horario del local: se carga en el cliente (Editar cliente)." if not own.get("hours") else
                     "Horario del local: " + " · ".join(f"{d[:2].capitalize()} {(own['hours'].get(d) or 'cerrado')}"
                                                       for d in DAYS))
        ttk.Label(side, text=hours_txt, foreground="#666", wraplength=370, justify="left").grid(
            row=5, column=0, sticky="w", pady=(0, 8))
        # lo fino va plegado (10 nov: menos cosas a la vista al cargar una cámara): se abre solo si la cámara ya tiene
        # algo distinto de lo de siempre
        fine_open = tk.BooleanVar(value=bool(cam.get("id")) and (int(cam.get("process_fps") or 5) != 5
                                                                 or bool(detection_text(cam))))
        fine: list = []
        ttk.Checkbutton(side, text="Ajustes finos (cuadros por segundo, sensibilidad para ver personas)",
                        variable=fine_open, command=lambda: fine_layout()).grid(row=6, column=0, sticky="w", pady=(0, 6))
        fps_lbl = ttk.Label(side, text="Cuadros por segundo (5 a 15)")
        fps_lbl.grid(row=7, column=0, sticky="w")
        fps_sb = ttk.Spinbox(side, from_=5, to=15, textvariable=v["fps"], width=6)
        fps_sb.grid(row=8, column=0, sticky="w", pady=(1, 8))
        # detección de personas (pedido del dueño, 6 nov: «si están lejos no las cuenta»)
        df = ttk.LabelFrame(side, text="Detección de personas", padding=6)
        df.grid(row=9, column=0, sticky="ew")
        fine += [fps_lbl, fps_sb, df]

        def fine_layout() -> None:
            for w in fine:
                w.grid() if fine_open.get() else w.grid_remove()
        fine_layout()
        motion = (cam.get("detector") or "yolo") == "motion"  # (el de movimiento no tiene sensibilidad)
        sens_row = ttk.Frame(df)  # (todo en un renglón y la ayuda corta: con «Más opciones» entra en 768 de alto)
        sens_row.pack(anchor="w")
        ttk.Label(sens_row, text=f"Sensibilidad ({MIN_SENSITIVITY} a {MAX_SENSITIVITY})").pack(side="left")
        sens_sb = ttk.Spinbox(sens_row, from_=MIN_SENSITIVITY, to=MAX_SENSITIVITY, textvariable=v["sens"], width=4,
                              state="disabled" if motion else "normal")
        sens_sb.pack(side="left", padx=(6, 12))
        ttk.Checkbutton(sens_row, text="Personas lejos", variable=far,
                        state="disabled" if motion else "normal").pack(side="left")
        ttk.Label(df, text=DETECTION_HELP if not motion else
                  "Esta cámara usa el detector de movimiento (solo para pruebas): no tiene sensibilidad.",
                  foreground="#666", wraplength=500, justify="left").pack(anchor="w", pady=(2, 0))  # (4 renglones)

        filled: dict = {"line": None}

        def links() -> list[str]:
            # una clave con «#» u otros caracteres que cortan el link se codifica acá (si no, VLC y la app no lo abren)
            return [fix_rtsp_link(line) for line in link_txt.get("1.0", "end").splitlines() if line.strip()]

        def fill_from_link(*_) -> None:
            """El primer link completa los campos (una sola vez por link: después se pueden corregir a mano)."""
            lines = links()
            if not lines:
                return
            try:
                d = parse_rtsp(lines[0])
            except ValueError as exc:
                return link_note.set(f"⚠ {exc}")
            if filled["line"] != lines[0]:
                filled["line"] = lines[0]
                v["host"].set(d["host"])
                v["rtsp_port"].set(str(d["rtsp_port"]))
                v["username"].set(d["username"])
                v["password"].set(d["password"])
                if d.get("channel"):
                    v["channel"].set(str(d["channel"]))
                if d.get("stream"):
                    v["stream"].set(STREAM_NAMES[d["stream"]])
            sel = inv(BRAND_SEL, v["brand"].get())
            if len(lines) > 1:
                msg = f"✔ {len(lines)} links: se crea una cámara por link (abajo, los datos del primero)."
            elif not d.get("brand") or not d.get("channel"):
                msg = "✔ Link de otra forma: se va a usar tal cual, como en VLC."
            else:
                msg = (f"✔ Datos tomados del link: canal {d['channel']}, calidad "
                       f"{'principal' if d.get('stream') == 'main' else 'secundaria'}.")
                if sel in ("hikvision", "dahua") and d["brand"] != sel:
                    msg += f" ⚠ El link tiene la forma de {d['brand'].capitalize()}: se va a usar tal cual."
            link_note.set(msg)
        link_txt.bind("<<Paste>>", lambda e: top.after(50, fill_from_link), add="+")
        link_txt.bind("<FocusOut>", fill_from_link, add="+")
        link_txt.bind("<KeyRelease>", lambda e: top.after(400, fill_from_link) if e.keysym in ("Return", "v", "V") else None,
                      add="+")

        def layout(*_) -> None:
            kind = "hc" if inv(BRAND_SEL, v["brand"].get()) == "hikconnect" else "ip"
            for k, ws in rows.items():
                show = k == kind or (k == "adv" and kind == "ip" and adv_open.get())
                for w in ws:
                    w.grid() if show else w.grid_remove()
            # por Hik-Connect todavía no llegan las alarmas del grabador: con el local cerrado, mirar o no mirar
            opts = [t for k, t in OFF_HOURS_NAMES.items() if not (kind == "hc" and k == "alarmas")]
            off_cb.configure(values=opts)
            if v["off_hours"].get() not in opts:
                v["off_hours"].set(OFF_HOURS_NAMES["apagada"])
            if links():
                fill_from_link()  # (para el aviso de marca distinta)
        v["brand"].trace_add("write", layout)
        layout()

        def show_vlc(*_) -> None:
            lines = links()
            if lines:  # un link pegado (o el guardado, que se usa tal cual): ese es el de VLC
                return vlc.set(lines[0])
            vlc.set(vlc_link(inv(BRAND_SEL, v["brand"].get()) or "hikvision", v["host"].get(), v["rtsp_port"].get(),
                             v["username"].get(), v["password"].get(), v["channel"].get(),
                             inv(STREAM_NAMES, v["stream"].get()) or "sub"))
        for key in ("host", "rtsp_port", "username", "password", "channel", "stream", "brand"):
            v[key].trace_add("write", show_vlc)
        link_txt.bind("<KeyRelease>", lambda e: show_vlc(), add="+")
        link_txt.bind("<FocusOut>", lambda e: show_vlc(), add="+")
        show_vlc()

        def got_secret(res: dict) -> None:
            if not top.winfo_exists():
                return
            stored.update(password=res.get("password"), source_url=res.get("source_url"))
            if stored["password"] and not v["password"].get():
                v["password"].set(stored["password"])
            if stored["source_url"] and not links():
                filled["line"] = stored["source_url"]  # que no pise lo que se corrija a mano abajo
                link_txt.insert("1.0", stored["source_url"])
                link_note.set("Este es el link guardado: la cámara lo usa tal cual. Cambialo solo si cambió.")
            show_vlc()
        if cam.get("id") and cam.get("brand") != "hikconnect" and (cam.get("has_password") or cam.get("has_source_url")):
            self.bg.run(lambda: self.api.get(f"/api/cameras/{cam['id']}/secret"), got_secret,
                        lambda e: log.warning("No se pudo traer la clave de la cámara: %s", e))

        def save() -> None:
            brand = inv(BRAND_SEL, v["brand"].get()) or "hikvision"
            try:
                common = {
                    "client_id": cam.get("client_id") or client["id"], "brand": brand,
                    "profile": inv(PROFILE_NAMES, v["profile"].get()) or "general",
                    "process_fps": min(15.0, max(5.0, float(v["fps"].get()))), "enabled": enabled.get(),
                    "off_hours": inv(OFF_HOURS_NAMES, v["off_hours"].get()) or "apagada",
                    "detect_stream": inv(STREAM_NAMES, v["stream"].get()) or cam.get("detect_stream", "sub"),
                    "detector": cam.get("detector", "yolo"),
                    "playback_time": cam.get("playback_time", "local"),
                    "alarm_cfg": {**cfg, "event_types": [k for k, var in al.items() if var.get()]},
                }
            except ValueError:
                return self.mb.showwarning(NOMBRE, "Los cuadros por segundo tienen que ser un número.", parent=top)
            try:  # todas marcadas = como el cliente (None); va en todos los pedidos (una cámara, links, canales…)
                common["plans"] = plans_to_save([p for p, var in pv.items() if var.get()], cplans)
                common["known_plans"] = list(PLAN_NAMES)
            except ValueError as exc:
                return self.mb.showwarning(NOMBRE, str(exc), parent=top)
            if not motion:  # la detección de personas: en todos los pedidos de una cámara nueva; al editar, si cambió
                try:  # (así editar otra cosa no pisa la que guardó otro usuario en la ventana de la cámara)
                    det = detection_from_form(v["sens"].get(), far.get())
                except ValueError as exc:
                    return self.mb.showwarning(NOMBRE, str(exc), parent=top)
                if not cam.get("id") or det != det0:
                    common["detection"] = det.to_dict(compact=False)
            skip: list[str] = []  # canales que ya estaban cargados: no se repiten
            if brand == "hikconnect":
                if not hc_sel or not hc_sel[0].get("serial"):
                    return self.mb.showwarning(NOMBRE, "Elegí la cámara con «Elegir de Hik-Connect…».", parent=top)
                bodies = [{**common, "mode": "vivo", "host": "", "username": "", "password": None, "nvr_clips": False,
                           "name": (v["name"].get().strip() if len(hc_sel) == 1 else "") or x.get("name") or "Cámara",
                           "hpp_serial": x["serial"], "channel": int(x.get("channel") or 1),
                           "hc_resource_id": x.get("id")} for x in hc_sel]
            else:
                # el link guardado que se mostró al abrir no es un link «nuevo»: si no se tocó, la cámara lo sigue usando
                lines = [line for line in links() if not (cam.get("id") and line == stored["source_url"])]
                parsed: list[tuple[str, dict]] = []
                for line in lines:
                    try:
                        parsed.append((line, parse_rtsp(line)))
                    except ValueError as exc:
                        return self.mb.showwarning(NOMBRE, f"Link {len(parsed) + 1}: {exc}", parent=top)
                if cam.get("id") and len(parsed) > 1:
                    return self.mb.showwarning(NOMBRE, "Al editar, un solo link.", parent=top)
                if parsed:
                    fill_from_link()
                # un link con la forma de la marca elegida se arma igual que el original (y se puede cambiar el canal o
                # la calidad); uno de otra forma (u otra marca) se guarda y se usa tal cual, como VLC
                std = lambda d: d.get("brand") == brand and bool(d.get("channel"))  # noqa: E731
                name = v["name"].get().strip()
                try:
                    common.update(mode=inv(MODE_NAMES, v["mode"].get()) or "vivo", host=v["host"].get().strip(),
                                  rtsp_port=int(v["rtsp_port"].get()), http_port=int(v["http_port"].get() or 80),
                                  username=v["username"].get().strip(),
                                  # la clave guardada que se mostró al abrir, sin tocar = sin cambios
                                  password=(None if cam.get("id") and v["password"].get() == stored["password"]
                                            else v["password"].get() or None),
                                  nvr_clips=nvr.get(), hpp_serial=cam.get("hpp_serial"))
                except ValueError:
                    return self.mb.showwarning(NOMBRE, "Los puertos tienen que ser números.", parent=top)
                if not common["host"]:
                    return self.mb.showwarning(NOMBRE, "Pegá el link RTSP (o escribí la IP o el DDNS del grabador).",
                                               parent=top)
                if cam.get("id") and not name:
                    return self.mb.showwarning(NOMBRE, "Falta el nombre.", parent=top)
                have = {(str(x.get("host") or "").lower(), x.get("rtsp_port"), x.get("channel")): x["name"]
                        for x in self.cameras if x.get("client_id") == own.get("id") and not cam.get("id")
                        and x.get("brand") in ("ip", "hikvision", "dahua")}
                if len(parsed) > 1:  # varios links: una cámara por link, cada una con sus datos
                    key = lambda d: (d["host"].lower(), d["rtsp_port"], d["channel"] or 1)  # noqa: E731
                    skip = [f"canal {d['channel'] or 1} («{have[key(d)]}»)" for _l, d in parsed if key(d) in have]
                    parsed = [(line, d) for line, d in parsed if key(d) not in have]
                    if not parsed:
                        return self.mb.showinfo(NOMBRE, "Ya están cargados: " + ", ".join(skip) + ".", parent=top)
                    bodies = [{**common, "host": d["host"], "rtsp_port": d["rtsp_port"], "username": d["username"],
                               "password": d["password"] or None, "channel": d["channel"] or 1,
                               "detect_stream": d.get("stream") or common["detect_stream"],
                               "source_url": None if std(d) else line,
                               "name": f"{name} {i + 1}" if name else f"Canal {d['channel'] or i + 1}"}
                              for i, (line, d) in enumerate(parsed)]
                else:
                    try:
                        chans = parse_channels(v["channel"].get())
                    except ValueError as exc:
                        return self.mb.showwarning(NOMBRE, str(exc), parent=top)
                    if cam.get("id") and len(chans) > 1:
                        return self.mb.showwarning(NOMBRE, "Al editar, un solo canal.", parent=top)
                    source = parsed[0][0] if parsed and not std(parsed[0][1]) else None
                    if source and len(chans) > 1:
                        return self.mb.showwarning(NOMBRE, "Ese link se usa tal cual: una cámara por link.", parent=top)
                    # editar sin pegar un link nuevo ni tocar la conexión: si usaba un link tal cual, lo sigue usando
                    same = (common["host"] == (cam.get("host") or "") and common["rtsp_port"] == cam.get("rtsp_port")
                            and chans == [cam.get("channel")] and not common["password"])
                    keep = bool(cam.get("has_source_url")) and not parsed and same
                    use_client = (not common["password"] and own.get("ip_has_password")
                                  and common["host"] == own.get("ip_host"))
                    skip = [f"canal {ch} («{have[k]}»)" for ch in chans
                            if (k := (common["host"].lower(), common["rtsp_port"], ch)) in have]
                    chans = [ch for ch in chans if (common["host"].lower(), common["rtsp_port"], ch) not in have]
                    if not chans:
                        return self.mb.showinfo(NOMBRE, "Ya están cargados: " + ", ".join(skip) + ".", parent=top)
                    bodies = [{**common, "channel": ch, "client_password": bool(use_client), "source_url": source,
                               "keep_source_url": keep,
                               "name": (name if len(chans) == 1 and name else f"{name} {ch}" if name else f"Canal {ch}")}
                              for ch in chans]

            def send():
                if cam.get("id"):
                    added, repeated = [self.api.put(f"/api/cameras/{cam['id']}", bodies[0])], []
                else:
                    added, repeated = [], []
                    for b in bodies:
                        try:
                            added.append(self.api.post("/api/cameras", b))
                        except ApiError as exc:
                            if exc.status != 409 or len(bodies) == 1:
                                raise
                            repeated.append(b["name"])  # ya estaba cargada: no se repite
                return added, repeated

            def done(res):
                added, repeated = res
                repeated = repeated + skip
                top.destroy()
                self.config_saved()
                if repeated:
                    self.mb.showinfo(NOMBRE, f"Se agregaron {len(added)} cámara(s). {len(repeated)} ya estaban cargadas "
                                              f"y no se repitieron: {', '.join(repeated[:6])}{'…' if len(repeated) > 6 else ''}.")
                elif len(added) > 1:
                    self.mb.showinfo(NOMBRE, f"Se agregaron {len(added)} cámaras.")
            self.bg.run(send, done, lambda e: self.mb.showerror(NOMBRE, str(e), parent=top))
        bb = ttk.Frame(frm)
        bb.grid(row=24, column=0, columnspan=3, sticky="e", pady=(8, 0))
        ttk.Button(bb, text="Cancelar", command=top.destroy).pack(side="right")
        ttk.Button(bb, text="Guardar", style="Primario.TButton", command=save).pack(side="right", padx=6)
        ttk.Label(bb, text="Después de guardar: «✎ Marcar zonas» y «▶ Empezar a analizar», en la lista.",
                  style="Suave.TLabel").pack(side="left")

    def hc_key_dialog(self, c: dict, parent, done: Callable[[], None] | None = None) -> None:
        """La clave de Hik-Connect del cliente (AppKey y SecretKey de su equipo en Hik-Connect for Teams). Se carga
        desde la cámara: en el cliente no va nada de cámaras. El SecretKey no vuelve a salir del servidor."""
        tk, ttk = self.tk, self.ttk
        top, frm = self._dialog(f"Clave de Hik-Connect · {c.get('name', '')}", 520)
        top.transient(parent)
        key, secret, url = (tk.StringVar(value=c.get("hc_app_key") or ""), tk.StringVar(),
                            tk.StringVar(value=c.get("hc_api_url") or ""))
        self._row(frm, 0, "AppKey", ttk.Entry(frm, textvariable=key))
        self._row(frm, 1, "SecretKey" + (" (vacío = no cambia)" if c.get("hc_has_secret") else ""),
                  ttk.Entry(frm, textvariable=secret, show="•"))
        self._row(frm, 2, "Servidor (opcional)", ttk.Entry(frm, textvariable=url))
        ttk.Label(frm, text="Portal de Hik-Connect → Team Management → API Integration. Servidor vacío = se busca solo.\n"
                            "Importante: el cifrado de video de los grabadores tiene que estar apagado.",
                  style="Suave.TLabel", wraplength=480, justify="left").grid(row=3, column=0, columnspan=2, sticky="w",
                                                                              pady=(4, 0))

        def save() -> None:
            body = {"hc_app_key": key.get().strip(), "hc_secret": secret.get().strip() or None,
                    "hc_api_url": url.get().strip() or None}
            if not body["hc_app_key"]:
                return self.mb.showwarning(NOMBRE, "Falta el AppKey.", parent=top)
            if not body["hc_secret"] and not c.get("hc_has_secret"):
                return self.mb.showwarning(NOMBRE, "Falta el SecretKey.", parent=top)

            def ok(res: dict) -> None:
                c.update({k: res.get(k) for k in ("hc_app_key", "hc_api_url", "hc_has_secret")})
                top.destroy()
                if done:
                    done()
            self.bg.run(lambda: self.api.put(f"/api/clients/{c['id']}/hikconnect", body), ok,
                        lambda e: self.mb.showerror(NOMBRE, str(e), parent=top))
        bb = ttk.Frame(frm)
        bb.grid(row=4, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(bb, text="Cancelar", command=top.destroy).pack(side="right")
        ttk.Button(bb, text="Guardar", style="Primario.TButton", command=save).pack(side="right", padx=6)

    def set_analyze(self, analyze: bool | None) -> None:
        """«▶ Empezar a analizar» / «■ Dejar de analizar»: las cámaras elegidas van a las máquinas de análisis (dan
        alertas y métricas) o salen de ellas (solo se pueden mirar en «En vivo»). `analyze` None = lo que dice el
        botón (si todas las elegidas se analizan, dejar de analizar). Al terminar dice en el detalle cómo quedó."""
        cams = self._sel_cameras()
        if not cams:
            return self.mb.showinfo(NOMBRE, "Elegí una cámara de la lista (o varias, con Ctrl o Mayús).")
        ids = [c["id"] for c in cams]
        if analyze is None:
            analyze = self._analyze_label() == ANALYZE_ON
        who = f"«{cams[0]['name']}»" if len(cams) == 1 else f"{len(cams)} cámaras"
        if not analyze:
            if not self.mb.askyesno(NOMBRE, f"¿Dejar de analizar {who}?\n\nDeja de dar alertas y de medir. Se puede "
                                            "seguir mirando en la pestaña «En vivo»."):
                return
        else:
            owner = self._sel_client()
            raw = [c["name"] for c in cams if not c.get("zones") and (c.get("profile") or "general") != "deposito"
                   and not c.get("analyzed") and needs_zones(camera_measures(c, owner))]
            if raw and not self.mb.askyesno(
                    NOMBRE, ("«" + "», «".join(raw[:4]) + "»" + ("…" if len(raw) > 4 else "")
                             + (" no tiene zonas marcadas" if len(raw) == 1 else " no tienen zonas marcadas")
                             + ".\n\nSin zonas no avisa «Salida sin pagar» ni «Zona restringida» y no cuenta por "
                               "sector (los gestos de ocultamiento y el conteo general sí andan). Conviene marcarlas "
                               "primero con «✎ Marcar zonas».\n\n¿Empezar a analizar igual?")):
                return

        def told() -> None:
            """Con la lista ya al día: cómo quedó, en el detalle (sin otra ventana que cerrar)."""
            now = [c for c in self.cameras if c["id"] in ids]
            if not analyze:
                return log.info("%s: ya no se analiza", who)
            waiting = [c["name"] for c in now if not c.get("agent_id")]
            if waiting:
                self.mb.showwarning(NOMBRE, f"{who} {'quedó marcada' if len(ids) == 1 else 'quedaron marcadas'} para "
                                            "analizar, pero no hay ninguna máquina de análisis en línea: va a empezar "
                                            "sola cuando se prenda una"
                                    + (" (pestaña «Máquinas»)." if self.is_admin else " (avisale a un administrador)."))
            else:
                names = sorted({c.get("analyzer_name") or "una máquina" for c in now})
                log.info("%s: se empieza a analizar en %s (en menos de un minuto)", who, ", ".join(names))

        def done(res) -> None:
            self.refresh_all(on_done=lambda: self.v.root.after(0, told))
            if self.on_config_saved:
                self.on_config_saved()
            self.room_warning(res)
        self.bg.run(lambda: self.api.post("/api/cameras/analyze", {"camera_ids": ids, "analyze": analyze}), done,
                    self.err)

    def room_warning(self, res, parent=None) -> None:
        """Lo que avisó el servidor al marcar cámaras para analizar (no es un tope: quedan marcadas igual): con las
        máquinas pasadas (rojo), un cartel con qué hacer; con poco lugar (naranja), un aviso abajo a la derecha."""
        w = (res or {}).get("warning") if isinstance(res, dict) else None
        if not isinstance(w, dict) or not w.get("message"):
            return
        log.warning("Máquinas de análisis: %s", w["message"].split("\n")[0])
        if w.get("level") == "pasada":
            self.mb.showwarning(NOMBRE, "⚠ " + w["message"], **({"parent": parent} if parent else {}))
        elif self.toasts is not None:
            self.toasts.show(w["message"], kind="warn")

    def watch_live(self, cam: dict | None) -> None:
        """«Ver en la pestaña «En vivo»»: pasa a esa pestaña con la cámara elegida (se mira; no cambia si se analiza)."""
        if not cam:
            return self.mb.showinfo(NOMBRE, "Elegí una cámara de la lista.")
        show = getattr(self.v, "show_camera", None)
        if show is None or not show(cam["id"]):
            self.mb.showinfo(NOMBRE, "Abrí la pestaña «En vivo» y elegí la cámara en la lista de la izquierda.")

    def client_pdf(self, days: int, cl: dict | None = None) -> None:
        """«⬇ PDF de métricas»: el reporte del cliente elegido (el mismo que baja la web) de los últimos `days` días."""
        cl = cl or self._sel_client()
        if not cl:
            return self.mb.showinfo(NOMBRE, "Elegí un cliente.")
        from tkinter import filedialog
        b = datetime.now().date()
        a = b - timedelta(days=days - 1)
        period = f"{a:%Y-%m-%d}" if days == 1 else f"{a:%Y-%m-%d}_a_{b:%Y-%m-%d}"
        downloads = Path.home() / "Downloads"
        path = filedialog.asksaveasfilename(
            parent=self.v.root, defaultextension=".pdf", filetypes=[("PDF", "*.pdf")],
            initialdir=str(downloads) if downloads.is_dir() else None,
            initialfile=f"metricas_{safe_name(cl['name'])}_{period}.pdf")
        if not path:
            return

        self.fetch_report(cl, a, b, path)

    def fetch_report(self, cl: dict, a, b, path: str, parent=None, after: Callable[[], None] | None = None) -> None:
        """Baja el PDF de métricas de un cliente a `path`. Si al cliente le falta configurar algo (el servidor responde
        409 con la lista), lo dice y ofrece bajarlo como borrador interno (marcado, con la lista en la primera página;
        el archivo queda como «BORRADOR_…»): así no sale por descuido un reporte con huecos para el cliente."""
        parent = parent or self.v.root

        def save(data, target: str) -> None:
            Path(target).write_bytes(data if isinstance(data, bytes) else str(data).encode("utf-8"))
            if after:
                after()
            if self.mb.askyesno(NOMBRE, f"Listo: {target}\n\n¿Abrirlo ahora?"):
                open_file(target)

        def get(draft: bool):
            return self.api.get("/api/metrics/report.pdf", client_id=cl["id"], desde=a.isoformat(), hasta=b.isoformat(),
                                borrador=1 if draft else None)

        def failed(e) -> None:
            if getattr(e, "status", 0) != 409:
                return self.mb.showerror(NOMBRE, f"No se pudo bajar el PDF: {e}", parent=parent)

            def ask(check) -> None:
                if not self.mb.askyesno(NOMBRE, check_message(cl["name"], check) if check else
                                        f"{e}\n\n¿Bajarlo igual como BORRADOR INTERNO (marcado, no es para el cliente)?",
                                        parent=parent):
                    return
                target = str(Path(path).with_name("BORRADOR_" + Path(path).name))
                self.bg.run(lambda: get(True), lambda data: save(data, target),
                            lambda e2: self.mb.showerror(NOMBRE, f"No se pudo bajar el PDF: {e2}", parent=parent))
            self.bg.run(lambda: self.api.get(f"/api/clients/{cl['id']}/report-check"), ask, lambda _e: ask(None))
        self.bg.run(lambda: get(False), lambda data: save(data, path), failed)

    def alerts_dialog(self) -> None:
        """«Qué alertas da…» de las cámaras elegidas (pedido del dueño, 9 nov: «hay muchas alertas de gente fuera de
        horario en Minas, ¿cómo las desactivo?»): las reglas y los gestos, prendidos o apagados. Solo se cambia lo que
        se toca: si las cámaras dan distinto y no se toca una casilla, cada una sigue como estaba."""
        tk, ttk = self.tk, self.ttk
        cams, every = self._target_cameras()
        if not cams:
            return self.mb.showinfo(NOMBRE, "Elegí una o varias cámaras (Ctrl o Mayús para varias).")
        if len({c["client_id"] for c in cams}) > 1:
            return self.mb.showinfo(NOMBRE, "Elegí cámaras de un solo cliente.")
        owner = self._client_of(cams[0])
        no_theft = [c["name"] for c in cams if "hurto" not in camera_measures(c, owner)]
        guarded = any(set(SECURITY_PLANS) & set(camera_measures(c, owner)) for c in cams)
        cams = [c for c in cams if "hurto" in camera_measures(c, owner)]  # las que no miden hurtos no avisan nada
        if not cams:
            names = ", ".join(no_theft[:6]) + ("…" if len(no_theft) > 6 else "")
            verb = " no mide" if len(no_theft) == 1 else " no miden"
            if guarded:
                # (violencia / prevenir acoso: sus alertas van con el plan, no se eligen de a una)
                return self.mb.showinfo(NOMBRE, names + verb + " hurtos. Las alertas de «Violencia y acoso» y de "
                                        "«Prevenir acoso» (agarres, intimidación) van con el plan: se prenden o se "
                                        "apagan en esa cámara con «Qué mide…».")
            return self.mb.showinfo(NOMBRE, names + verb
                                    + " hurtos: no da alertas, solo cuenta. Se cambia con «Qué mide…».")
        now = [camera_alerts(c) for c in cams]
        cname = (owner or {}).get("name", "")
        what = (f"«{cams[0]['name']}»" if len(cams) == 1 else
                f"las {len(cams)} cámaras de {cname}" if every else f"{len(cams)} cámaras")
        top, frm = self._dialog(f"Alertas que da · {cams[0]['name'] if len(cams) == 1 else cname}", width=520)
        head = f"Qué {'avisa' if len(cams) == 1 else 'avisan'} {what}:"
        if every and len(cams) > 1:
            head += "  (sin ninguna elegida, se cambian todas)"
        if no_theft:
            head += ("\nNo se tocan, porque no miden hurtos: " + ", ".join(no_theft[:6])
                     + ("…" if len(no_theft) > 6 else "") + ".")
        ttk.Label(frm, text=head, wraplength=490, justify="left").grid(row=0, column=0, columnspan=2, sticky="w")
        rv = {r: tk.BooleanVar(value=all(r in n[0] for n in now)) for r, _, _ in ALERT_RULES}
        gv = {g: tk.BooleanVar(value=all(g in n[1] for n in now)) for g in ACTIVE_GESTURE_NAMES}
        start_r = {k: v.get() for k, v in rv.items()}
        start_g = {k: v.get() for k, v in gv.items()}
        row = 1
        ttk.Label(frm, text="Reglas", style="Subtitulo.TLabel").grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))
        for r, name, help_ in ALERT_RULES:
            row += 1
            ttk.Checkbutton(frm, text=name, variable=rv[r]).grid(row=row, column=0, columnspan=2, sticky="w", padx=(8, 0))
            row += 1
            ttk.Label(frm, text=help_, style="Suave.TLabel", wraplength=470, justify="left").grid(
                row=row, column=0, columnspan=2, sticky="w", padx=(30, 0))
            note = blocked_note(r, cams, owner)
            if note:  # prendida o no, decir si en estas cámaras hoy no puede saltar (y por qué)
                row += 1
                ttk.Label(frm, text=note, style="Aviso.TLabel", wraplength=470, justify="left").grid(
                    row=row, column=0, columnspan=2, sticky="w", padx=(30, 0))
        row += 1
        ttk.Label(frm, text="Gestos de ocultamiento (postura)", style="Subtitulo.TLabel").grid(row=row, column=0,
                                                                                              sticky="w", pady=(8, 0))
        for g, name in ACTIVE_GESTURE_NAMES.items():  # («mano en la bolsa» ya no existe: 30 nov)
            row += 1
            ttk.Checkbutton(frm, text=name, variable=gv[g]).grid(row=row, column=0, columnspan=2, sticky="w", padx=(8, 0))
        row += 1
        ttk.Label(frm, text=GESTURES_WHERE, style="Suave.TLabel", wraplength=470, justify="left").grid(
            row=row, column=0, columnspan=2, sticky="w", padx=(30, 0))
        note = blocked_note(GESTURES_RULE, cams, owner)
        if note:
            row += 1
            ttk.Label(frm, text=note, style="Aviso.TLabel", wraplength=470, justify="left").grid(
                row=row, column=0, columnspan=2, sticky="w", padx=(30, 0))
        if len({(tuple(r), tuple(g)) for r, g in now}) > 1:  # hoy avisan distinto
            row += 1
            ttk.Label(frm, text="Hoy avisan distinto: quedó marcado lo que dan todas. Lo que no toques sigue como está "
                                "en cada una.", style="Suave.TLabel", wraplength=490, justify="left").grid(
                row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))
        row += 1
        ttk.Label(frm, text="Sin ninguna, la cámara queda en «solo métricas»: cuenta, pero no da alertas ni guarda "
                            "clips. La IA de movimientos (si hay una activa) sigue mirando las cámaras que miden hurtos.",
                  style="Suave.TLabel", wraplength=490, justify="left").grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))

        def save() -> None:
            rules = gestures = None
            if any(rv[k].get() != start_r[k] for k in rv):
                rules = [k for k, v in rv.items() if v.get()]
            if any(gv[k].get() != start_g[k] for k in gv):
                gestures = [k for k, v in gv.items() if v.get()]
            if rules is None and gestures is None:
                return top.destroy()
            ids = [c["id"] for c in cams]

            def done(res) -> None:
                top.destroy()
                self.config_saved()
                n = res.get("updated", len(ids)) if isinstance(res, dict) else len(ids)
                self.mb.showinfo(NOMBRE, f"Listo: {n} cámara{'s' if n != 1 else ''}. Las máquinas lo toman en menos "
                                         "de un minuto.")
            self.bg.run(lambda: self.api.post("/api/cameras/alerts", {"camera_ids": ids, "rules": rules,
                                                                     "gestures": gestures}), done,
                        lambda e: self.mb.showerror(NOMBRE, str(e), parent=top))
        bb = ttk.Frame(frm)
        bb.grid(row=row + 1, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(bb, text="Cancelar", command=top.destroy).pack(side="right")
        ttk.Button(bb, text="Guardar", style="Primario.TButton", command=save).pack(side="right", padx=6)

    def plans_dialog(self) -> None:
        """«Qué mide…» de las cámaras elegidas (pedido del dueño, 2 nov): de los planes que contrató el cliente, cuáles
        mide cada cámara (una de adentro, las métricas de comercio; una de afuera, la estación). Los números se siguen
        sumando por cliente. Todas marcadas = como el cliente."""
        tk, ttk = self.tk, self.ttk
        cams, every = self._target_cameras()
        if not cams:
            return self.mb.showinfo(NOMBRE, "Elegí una o varias cámaras (Ctrl o Mayús para varias).")
        if len({c["client_id"] for c in cams}) > 1:
            return self.mb.showinfo(NOMBRE, "Elegí cámaras de un solo cliente.")
        owner = self._client_of(cams[0])
        cplans = client_plans(owner)
        name = (owner or {}).get("name", "")
        if len(cplans) < 2:
            return self.mb.showinfo(NOMBRE, f"«{name}» tiene contratado solo {plans_names(cplans)}: sus cámaras miden "
                                             "eso. Para que una cámara mida otra cosa, sumale el plan al cliente en "
                                             "«Editar cliente».")
        now = [camera_measures(c, owner) for c in cams]
        common = [p for p in cplans if all(p in m for m in now)]  # (si miden distinto, lo de todas; puede ser nada)
        what = (f"«{cams[0]['name']}»" if len(cams) == 1 else
                f"las {len(cams)} cámaras" if every else f"{len(cams)} cámaras")
        top, frm = self._dialog(f"Qué mide · {cams[0]['name'] if len(cams) == 1 else name}", width=460)
        ttk.Label(frm, text=f"Qué mide {what}, de lo que contrató {name}:", wraplength=430,
                  justify="left").grid(row=0, column=0, columnspan=2, sticky="w")
        pv = {p: tk.BooleanVar(value=p in common) for p in cplans}
        for i, p in enumerate(cplans):
            ttk.Checkbutton(frm, text=PLAN_NAMES[p], variable=pv[p]).grid(row=1 + i, column=0, columnspan=2,
                                                                        sticky="w", padx=(8, 0))
        r = 1 + len(cplans)
        if len({tuple(m) for m in now}) > 1:  # hoy miden distinto: se dice qué mide cada una
            lines = [f"{c['name']}: {measures_text(c, owner)}" for c in cams[:6]] + (["…"] if len(cams) > 6 else [])
            ttk.Label(frm, text="Hoy miden distinto (se marcó lo que miden todas):\n" + "\n".join(lines),
                      foreground="#666", wraplength=430, justify="left").grid(row=r, column=0, columnspan=2,
                                                                              sticky="w", pady=(6, 0))
            r += 1
        ttk.Label(frm, text="Todas marcadas = como el cliente (si se le suma un plan, también lo miden). Sin "
                            "«Detección de hurtos» la cámara queda en «solo métricas»: sin alertas ni clips. Los números se suman "
                            "por cliente.", foreground="#666", wraplength=430, justify="left").grid(
            row=r, column=0, columnspan=2, sticky="w", pady=(6, 0))
        if "empleados" in cplans:  # a los empleados se los reconoce por la zona «Personal»: decir qué cámaras no la tienen
            r += 1
            staff_lbl = ttk.Label(frm, text="", style="Aviso.TLabel", wraplength=430, justify="left")
            staff_lbl.grid(row=r, column=0, columnspan=2, sticky="w", pady=(6, 0))
            bare = [c["name"] for c in cams if not any((z or {}).get("type") == "staff" for z in c.get("zones") or [])]

            def staff_changed(*_) -> None:
                txt = ""
                if pv["empleados"].get() and bare:
                    txt = ("Para medir empleados falta marcar la zona «Personal (empleados)» (✎ Marcar zonas) en: "
                           + ", ".join(bare[:6]) + ("…" if len(bare) > 6 else "") + ".")
                staff_lbl.configure(text=txt)
            pv["empleados"].trace_add("write", staff_changed)
            staff_changed()

        def save() -> None:
            try:
                plans = plans_to_save([p for p, var in pv.items() if var.get()], cplans)
            except ValueError as exc:
                return self.mb.showwarning(NOMBRE, str(exc), parent=top)
            ids = [c["id"] for c in cams]

            def done(res) -> None:
                top.destroy()
                self.config_saved()
                n = res.get("updated", len(ids)) if isinstance(res, dict) else len(ids)
                self.mb.showinfo(NOMBRE, f"{n} cámara{'s' if n != 1 else ''}: ahora mide{'n' if n != 1 else ''} "
                                         f"{plans_names(plans or cplans)}"
                                         + (" (todo lo del cliente)." if plans is None else "."))
            self.bg.run(lambda: self.api.post("/api/cameras/plans", {"camera_ids": ids, "plans": plans,
                                                                    "known_plans": list(PLAN_NAMES)}), done,
                        lambda e: self.mb.showerror(NOMBRE, str(e), parent=top))
        bb = ttk.Frame(frm)
        bb.grid(row=r + 1, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(bb, text="Cancelar", command=top.destroy).pack(side="right")
        ttk.Button(bb, text="Guardar", style="Primario.TButton", command=save).pack(side="right", padx=6)

    def delete_camera(self) -> None:
        """Borra las cámaras elegidas (con Ctrl o Shift se eligen varias; «Elegir todas» toma las del cliente)."""
        ids = [int(i) for i in self.cam_tree.selection()]
        cams = [c for c in self.cameras if c["id"] in ids]
        if not cams:
            return self.mb.showinfo(NOMBRE, "Elegí una o varias cámaras (Ctrl o Shift para varias).")
        names = ", ".join(c["name"] for c in cams[:5]) + (f" y {len(cams) - 5} más" if len(cams) > 5 else "")
        what = f"la cámara «{cams[0]['name']}»" if len(cams) == 1 else f"{len(cams)} cámaras ({names})"
        # una sola pregunta (antes, si tenía alertas, preguntaba dos veces)
        if not self.mb.askyesno(NOMBRE, f"¿Eliminar {what}?\n\nSe borran también sus alertas, clips y métricas. "
                                         "No se puede deshacer.", icon="warning", default="no"):
            return
        self.bg.run(lambda: self.api.post("/api/cameras/delete", {"camera_ids": [c["id"] for c in cams],
                                                                  "con_alertas": True}),
                    lambda _: self.config_saved(), self.err)

    def probe(self, cam: dict | None) -> None:
        if not cam:
            return self.mb.showinfo(NOMBRE, "Elegí una cámara.")
        self._info_locked = cam["id"]
        local = self.local_probe is not None and cam.get("brand") != "hikconnect"
        self._set_info(f"Probando {cam['name']}" + (" desde esta PC (página del grabador y video, hasta 30 s)…"
                                                    if local else " desde el servidor (hasta 10 s)…"))

        def run():
            if self.local_probe is not None:
                res = self.local_probe(cam["id"])
                if res is not None:
                    return ("local", res)
            return ("server", self.api.post(f"/api/cameras/{cam['id']}/probe"))

        def done(out):
            where, r = out
            if where == "local":
                http, video = r["http"], r["video"]
                chans = ", ".join(f"{c['channel']}: {c.get('name') or ''}" for c in http.get("channels") or [])
                lines = [f"{cam['name']} · prueba desde esta PC", ""]
                if http.get("error"):
                    lines.append(f"Página del grabador (HTTP): NO responde · {http['error']}")
                else:
                    lines.append(f"Página del grabador (HTTP): OK · {http.get('model') or ''} · serie {http.get('serialNumber') or '—'}")
                    if chans:
                        lines.append(f"Canales: {chans}")
                if video.get("ok"):
                    lines.append(f"Video (RTSP): OK · {video.get('width')}x{video.get('height')}")
                else:
                    lines.append(f"Video (RTSP): NO anda · {video.get('error')}")
                lines += ["", f"Enlace: {r.get('rtsp_url')}"]
                if not video.get("ok") or http.get("error"):
                    lines += ["", "Revisá: misma red → IP de adentro y puertos 554/80; otra red → DDNS/IP pública y "
                                  "puertos externos (38554/38080); usuario y clave del GRABADOR."]
                self._set_info("\n".join(lines))
                return
            if r.get("hikconnect"):
                self._set_info(f"{cam['name']} · Hik-Connect (prueba desde el servidor)\n\n"
                               + (f"OK: {r.get('detail')}" if r.get("ok") else f"NO anda: {r.get('error')}")
                               + "\n\nSi falla: revisá AppKey/SecretKey en el cliente, que el grabador esté en el equipo "
                                 "de Hik-Connect y en línea, la serie y el canal.")
                return
            if r.get("ok"):
                chans = ", ".join(f"{c['channel']}: {c.get('name') or ''}" for c in r.get("channels") or [])
                self._set_info(f"{cam['name']}: el grabador responde (prueba desde el servidor).\nModelo: {r.get('model') or '—'} · "
                               f"Serie: {r.get('serialNumber') or '—'}\nCanales: {chans or '—'}")
            else:
                msg = f"{cam['name']}: el servidor no llega al grabador.\n{r.get('error')}"
                if not r.get("public"):
                    msg += ("\n\nEs normal: la IP es de una red interna (192.168…) y el servidor está en internet. "
                            "Lo que importa es que la PC central llegue: mirá el estado en la lista o probá desde la PC central.")
                self._set_info(msg + f"\n\nEnlace para VLC: {r.get('rtsp_url')}")
        self.bg.run(run, done, self.err)

    # ---------- configurar (zonas, tiempos, pruebas) ----------
    def _open_window(self, cam_id: int):
        """La ventana de esa cámara si ya está abierta (no se abren dos: cada una pide su propia transmisión)."""
        self._tune_windows = [w for w in self._tune_windows if not w.closed]
        return next((w for w in self._tune_windows if w.cam["id"] == cam_id), None)

    def tune_dialog(self, cam: dict | None, clips: list | None = None, mode: str = "vivo", pick: bool = True) -> None:
        """La ventana de prueba de una cámara con la IA de esta PC (`TuneWindow`), en vivo o con clips
        (`mode="clips"`). Ya no está en «Clientes» (pedido del dueño, 10 nov: «sacar el en vivo y clips de cada
        cámara»): la abre «Entrenar IA hurtos» → «Más» → «Probar el clip con las reglas de su cámara…» (`pick=False`:
        la cámara no sale de la lista de «Clientes»)."""
        if pick and not self._one_camera(cam, "En vivo" if mode == "vivo" else "Clips"):
            return
        if cam is None:
            return
        if cam.get("private"):  # (la ventana de prueba muestra el video tal cual)
            return self.mb.showinfo(NOMBRE, f"«{cam['name']}» es de identidad reservada (plan «Prevenir acoso»): no se "
                                            "abre en la ventana de prueba, que muestra el video sin tapar las caras. "
                                            "Se mira en «En vivo» o en «Identidad reservada», con las caras tapadas.")
        if self.agent_of is None or self.agent_of() is None:
            return self.mb.showinfo(NOMBRE, "La app todavía está arrancando el analizador. Probá en unos segundos.")
        w = self._open_window(cam["id"])
        if w is not None:  # ya abierta: al frente, en el modo pedido
            w.top.deiconify()
            w.top.lift()
            if clips:
                w.clips, w._verdict_for = clips, None
                w._fill_library()
                w.set_mode("clips", start=False)
                return w._start(library=clips) if w.info is not None else None
            if w.mode != mode:
                w.set_mode(mode)
            return
        TuneWindow(self, cam, clips=clips, mode=mode)

    def zones_changed(self, cam_id: int, body: dict, source=None) -> None:
        """Se guardaron zonas de una cámara: las ventanas abiertas de esa cámara las toman enseguida (se recuenta lo
        analizado y empieza a contar con las zonas nuevas). `source`: la que ya se entera por su cuenta."""
        for w in list(self._tune_windows):
            if not w.closed and w.cam["id"] == cam_id and w.zones_saved != source:
                w.zones_saved(body, external=True)

    def _one_camera(self, cam: dict | None, what: str) -> bool:
        if not cam:
            self.mb.showinfo(NOMBRE, "Elegí una cámara en la lista.")
            return False
        if len(self.cam_tree.selection()) > 1:
            self.mb.showinfo(NOMBRE, f"«{what}» es de a una cámara: elegí solo una.")
            return False
        return True

    def zones_dialog(self, cam: dict | None, pick: bool = True, image=None, note: str | None = None) -> None:
        """«✎ Marcar zonas»: el editor sobre la última imagen de la cámara o, si todavía no tiene (nadie la abrió), sobre
        una foto del vivo que saca solo (`ZonesEditor.snapshot`; si el vivo no abre, un cuadro de un clip suyo subido en
        esta PC). «Tomar foto del vivo» la cambia por una de ahora. `pick=False`: la cámara no sale de la lista de
        «Clientes» (la pide «En vivo», que pasa en `image` lo que se está viendo)."""
        if pick and not self._one_camera(cam, "Marcar zonas"):
            return
        if cam is None:
            return
        w = self._open_window(cam["id"])
        if w is not None and w.info is not None:  # la cámara está abierta: sobre lo que se está viendo (y sus pisadas)
            w.top.lift()
            return w.edit_zones()
        confirm = ("Esta cámara ya se analiza en las máquinas: las zonas nuevas rigen enseguida (alertas reales). "
                   "¿Guardar?") if cam.get("analyzed") else None
        # sin imagen guardada, el editor saca una foto del vivo (o, si no abre, usa un cuadro de un clip suyo)
        ZonesEditor(self, cam, image=image, confirm=confirm, note=note)

    def zones_from_live(self, cam_id: int) -> None:
        """«✎ Marcar zonas» de la pestaña «En vivo»: el editor de la cámara que se está mirando."""
        cam = next((c for c in self.cameras if c["id"] == cam_id), None)
        if cam is None:
            return self.mb.showinfo(NOMBRE, "Todavía no llegó la lista de cámaras. Probá en unos segundos.")
        # sobre lo que se está viendo ahora (si el video ya abrió): las zonas quedan donde uno las ve
        agent = self.agent_of() if self.agent_of else None
        frame = agent.live_frame(cam_id) if agent is not None else None
        self.zones_dialog(cam, pick=False, image=frame,
                          note="Imagen de ahora (lo que se ve en «En vivo»)" if frame is not None else None)

    def zones_done(self, cam: dict, zones: list) -> None:
        """Se guardaron las zonas desde «✎ Marcar zonas»: qué sigue. Si la cámara todavía no se analiza, ofrece
        empezar ahí mismo (es el paso que sigue); si ya se analiza, no hay nada más que hacer."""
        if cam.get("analyzed") or not zones:
            return
        if not self.mb.askyesno(NOMBRE, f"Zonas de «{cam['name']}» guardadas.\n\n¿Empezar a analizarla ahora? Desde ese "
                                        "momento da alertas y métricas (se ve en la pestaña «En vivo» y las alertas "
                                        "llegan a «Alertas»).\n\nCon «No» queda sin analizar: se puede empezar después "
                                        "con «▶ Empezar a analizar»."):
            return

        def done(res) -> None:
            self.config_saved()
            log.info("«%s»: se empieza a analizar (en menos de un minuto)", cam["name"])
            self.room_warning(res)
        self.bg.run(lambda: self.api.post("/api/cameras/analyze", {"camera_ids": [cam["id"]], "analyze": True}), done,
                    self.err)

    def _clip_frame(self, cam: dict):
        """Un cuadro (del medio) del clip más nuevo de la cámara subido en esta PC, con píxeles cuadrados. None si no
        hay o no se puede leer."""
        from core.imagen import pixel_aspect, square_pixels
        for v in reversed(self.library().videos(cam["id"])):
            if not v.exists():
                continue
            cap = cv2.VideoCapture(v.path)
            try:
                n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                if n > 2:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n // 2))
                ok, frame = cap.read()
                if ok and frame is not None:
                    sar = pixel_aspect(cap)
                    return square_pixels(frame, sar) if sar else frame
            finally:
                cap.release()
        return None

    def pick_clips(self, cam: dict, parent) -> list | None:
        """«⬆ Subir clips» (en «🎞 Clips» de la ventana de prueba de la cámara): se eligen videos de esa cámara (por ejemplo, un
        hurto que pasó) y qué se ve en ellos; quedan en los videos de prueba de la cámara. Devuelve esos videos (None si
        se canceló)."""
        from tkinter import filedialog

        from .biblioteca import VIDEO_TYPES, default_folder
        paths = filedialog.askopenfilenames(parent=parent, title=f"Clip de «{cam['name']}» (se analiza con la "
                                            "configuración de esta cámara)", initialdir=str(default_folder()),
                                            filetypes=[VIDEO_TYPES, ("Todos los archivos", "*.*")])
        if not paths:
            return None
        answer = self._ask_clip_kind(cam, len(paths))
        if answer is None:
            return None
        kind, marks = answer
        lib = self.library()
        lib.add(cam["id"], list(paths))
        wanted = {os.path.normcase(os.path.abspath(p)) for p in paths}
        clips = [v for v in lib.videos(cam["id"]) if os.path.normcase(os.path.abspath(v.path)) in wanted]
        for v in clips:
            new_marks = marks if kind == "hurto" and marks else (v.marks if kind == "hurto" else [])
            if v.kind != kind or v.marks != new_marks:
                v.kind, v.marks = kind, new_marks
                lib.update(cam["id"], v)
        return clips

    def _ask_clip_kind(self, cam: dict, n: int) -> tuple[str, list[float]] | None:
        """Qué pasó en el clip: «hurto» (y, con un solo clip, en qué momento), «normal» o «» (no se sabe). None =
        cancelar. El momento sirve para saber si la alerta vio ESE hurto y para etiquetarla sola al entrenar."""
        tk, ttk = self.tk, self.ttk
        top, frm = self._dialog(f"Subir clip · {cam['name']}", 460)
        top.grab_set()
        out: list = [None]
        kind = tk.StringVar(value="hurto")
        moment = tk.StringVar()
        ttk.Label(frm, text=f"¿Qué pasó en {'el clip' if n == 1 else f'los {n} clips'}?",
                  font=("Segoe UI", 10, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(frm, foreground="#666", wraplength=430, justify="left", text=(
            "Así se sabe si la cámara acertó: un hurto tiene que dar alerta y un rato normal no. Con eso también se "
            "entrena el modelo.")).grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 8))
        ttk.Radiobutton(frm, text="Un hurto", variable=kind, value="hurto").grid(row=2, column=0, sticky="w")
        if n == 1:
            ttk.Label(frm, text="en el momento").grid(row=2, column=1, sticky="e", padx=(12, 4))
            ttk.Entry(frm, textvariable=moment, width=8).grid(row=2, column=2, sticky="w")
            ttk.Label(frm, text="minutos:segundos del clip (ej. 0:16). Si no lo sabés, dejalo vacío.",
                      style="Suave.TLabel").grid(row=3, column=0, columnspan=3, sticky="w", padx=(22, 0))
        ttk.Radiobutton(frm, text="Nada raro (no tendría que dar alerta)", variable=kind, value="normal").grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Radiobutton(frm, text="No sé", variable=kind, value="").grid(row=5, column=0, columnspan=3, sticky="w")

        def ok() -> None:
            marks: list[float] = []
            if kind.get() == "hurto" and moment.get().strip():
                try:
                    marks = [parse_moment(moment.get())]
                except ValueError as exc:
                    return self.mb.showwarning(NOMBRE, str(exc), parent=top)
            out[0] = (kind.get(), marks)
            top.destroy()
        bb = ttk.Frame(frm)
        bb.grid(row=6, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(bb, text="Cancelar", command=top.destroy).pack(side="right")
        ttk.Button(bb, text="Analizar", style="Primario.TButton", command=ok).pack(side="right", padx=6)
        top.wait_window()
        return out[0]

    def training_dialog(self) -> None:
        """«Más» → «Entrenar su IA de hurtos…» del cliente: la pestaña «Entrenar IA hurtos» con ese cliente elegido
        (todo lo de entrenar, la IA de movimientos y el filtro de alertas, está ahí)."""
        c = self._sel_client()
        if not c:
            return self.mb.showinfo(NOMBRE, "Elegí un cliente.")
        self.trainer.focus_client(c["id"])

    def names_dialog(self) -> None:
        c = self._sel_client()
        if not c:
            return self.mb.showinfo(NOMBRE, "Elegí un cliente.")
        if not any(x["client_id"] == c["id"] for x in self.cameras):
            return self.mb.showinfo(NOMBRE, f"{c['name']} no tiene cámaras.")
        if self.agent_of is None or self.agent_of() is None:
            return self.mb.showinfo(NOMBRE, "La app todavía está arrancando. Probá en unos segundos.")
        NamesWindow(self, c)

    def recording_dialog(self) -> None:
        sel = set(self.cam_tree.selection())
        names = {c["id"]: c["name"] for c in self.clients}
        cams = [{**c, "client_name": names.get(c["client_id"], "")} for c in self.cameras if str(c["id"]) in sel]
        if not cams:
            return self.mb.showinfo(NOMBRE, "Elegí una o varias cámaras (Ctrl o Mayús para varias).")
        if self.agent_of is None or self.agent_of() is None:
            return self.mb.showinfo(NOMBRE, "La app todavía está arrancando. Probá en unos segundos.")
        private = [c["name"] for c in cams if c.get("private")]
        if private:  # identidad reservada: la grabación del grabador tiene las caras a la vista
            cams = [c for c in cams if not c.get("private")]
            self.mb.showinfo(NOMBRE, "No se baja la grabación de " + ", ".join(f"«{n}»" for n in private) + ": "
                             + ("es" if len(private) == 1 else "son") + " de identidad reservada (plan «Prevenir "
                             "acoso») y la grabación del grabador tiene las caras a la vista."
                             + (" Sigue con las demás." if cams else ""))
            if not cams:
                return
        RecordingWindow(self, cams)

    # ---------- métricas ----------
    def metrics_dialog(self) -> None:
        """Métricas del cliente (hoy y últimos 7 días) y, desde ahí, exportarlas a Excel."""
        c = self._sel_client()
        if not c:
            return self.mb.showinfo(NOMBRE, "Elegí un cliente.")
        tk, ttk = self.tk, self.ttk
        top, frm = self._dialog(f"Métricas · {c['name']}", width=620)
        txt = tk.Text(frm, width=78, height=24, wrap="word", relief="flat", bg="#ffffff", padx=12, pady=8,
                      highlightthickness=1, highlightbackground="#d8dee9", font=("Segoe UI", 10))
        txt.grid(row=0, column=0, columnspan=2, sticky="nsew")
        sb = ttk.Scrollbar(frm, orient="vertical", command=txt.yview)  # (con espera y empleados el texto es largo)
        sb.grid(row=0, column=2, sticky="ns")
        txt.configure(yscrollcommand=sb.set)
        txt.insert("1.0", "Cargando…")
        txt.configure(state="disabled")
        bb = ttk.Frame(frm)
        bb.grid(row=1, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(bb, text="Exportar (PDF o Excel)…", style="Primario.TButton", command=self.export_dialog).pack(
            side="left")
        ttk.Button(bb, text="Cerrar", command=top.destroy).pack(side="left", padx=(6, 0))

        def show(text: str) -> None:
            txt.configure(state="normal")
            txt.delete("1.0", "end")
            txt.insert("1.0", text)
            txt.configure(state="disabled")

        def done(res):
            show(metrics_text(c, *res))
        self.bg.run(lambda: (self.api.get("/api/metrics", client_id=c["id"], days=1),
                             self.api.get("/api/metrics", client_id=c["id"], days=7)), done,
                    lambda e: show(f"No se pudieron traer las métricas: {e}"))

    # ================================================================ alertas
    def _build_alerts(self) -> None:
        tk, ttk, f = self.tk, self.ttk, self.tab_alerts
        top = ttk.Frame(f)
        top.pack(fill="x")
        self.al_state = tk.StringVar(value="Sin revisar")
        self.al_client = tk.StringVar(value="Todos")
        ttk.Label(top, text="Mostrar", style="Subtitulo.TLabel").pack(side="left")
        ttk.Combobox(top, textvariable=self.al_state, values=["Sin revisar", "Todas", "Hurto", "Sospechoso", "Normal",
                                                               "Falsa alarma"], state="readonly", width=14).pack(side="left", padx=6)
        ttk.Label(top, text="Cliente").pack(side="left")
        self.al_client_cb = ttk.Combobox(top, textvariable=self.al_client, values=["Todos"], state="readonly", width=24)
        self.al_client_cb.pack(side="left", padx=6)
        self.al_count = ttk.Label(top, text="", style="Suave.TLabel")
        self.al_count.pack(side="left", padx=10)
        for var in (self.al_state, self.al_client):
            var.trace_add("write", lambda *_: self.load_alerts())

        body = ttk.Frame(f)
        body.pack(fill="both", expand=True, pady=(8, 0))
        self.al_tree = ttk.Treeview(body, columns=("fecha", "cliente", "camara", "tipo", "etiqueta"), show="headings",
                                    selectmode="browse")
        # (en una pantalla más ancha que la de una notebook, más lugar para los nombres)
        more = min(60, max(0, f.winfo_screenwidth() - 1366) // 8)
        for col, txt, w in (("fecha", "Fecha", 92), ("cliente", "Cliente", 142 + more), ("camara", "Cámara", 118 + more),
                            ("tipo", "Tipo", 122), ("etiqueta", "Etiqueta", 92)):
            self.al_tree.heading(col, text=txt, anchor="w")
            self.al_tree.column(col, width=w)
        self.al_tree.pack(side="left", fill="y")
        self.al_tree.bind("<<TreeviewSelect>>", lambda e: self.show_alert())
        right = ttk.Frame(body, padding=(14, 0, 0, 0))
        right.pack(side="left", fill="both", expand=True)
        head = ttk.Frame(right)
        head.pack(fill="x")
        if not getattr(self, "is_reviewer", False):  # (el revisor solo dice qué fue)
            # (arriba a la derecha: abajo, con los botones de «¿Qué fue?», no entraba en 1366 de ancho)
            ttk.Button(head, text="Avisar al cliente…", style="Primario.TButton", takefocus=False,
                       command=self.report_dialog).pack(side="right")
            # el clip a un archivo de esta PC, con lo que vio la IA o tal cual (1 dic, el dueño: «quiero poder descargar
            # los clips de alertas como video, en mi PC, con los recuadros y seguimiento de IA»)
            save = ttk.Menubutton(head, text="⬇ Guardar video", takefocus=False)
            save_menu = tk.Menu(save, tearoff=False)
            save_menu.add_command(label="Con la IA (recuadros, números, esqueletos y zonas)",
                                  command=lambda: self.save_alert_video(True))
            save_menu.add_command(label="Original (como lo mandó la máquina)",
                                  command=lambda: self.save_alert_video(False))
            save["menu"] = save_menu
            save.pack(side="right", padx=(0, 6))
        self.al_title = ttk.Label(head, text="Elegí una alerta", style="Subtitulo.TLabel")
        self.al_title.pack(side="left", anchor="w")
        self.al_desc = ttk.Label(right, text="", style="Suave.TLabel", wraplength=640, justify="left")
        self.al_desc.pack(anchor="w")
        # (todo el ancho que haya: con 640 fijos el texto iba en 3 o 4 renglones y achicaba el video)
        right.bind("<Configure>", lambda ev: self.al_desc.configure(wraplength=max(420, ev.width - 20)), add="+")
        # el reproductor, con lo que ve la IA de esta PC y una barra con el momento de la alerta (11 nov, el dueño:
        # «que se muestre con la IA… una barra para ver por dónde va y dónde sería el hurto… iniciar y pausar…
        # sacá la opción de ver en el reproductor»): agent/alerta_video.py
        from .alerta_video import AlertPlayer
        self.player = AlertPlayer(self, right)
        self.player.frame.pack(fill="both", expand=True)
        # (10 nov: revisar de corrido con el teclado: la primera alerta queda elegida sola, espacio = ver el clip,
        # 1 a 4 = qué fue, y pasa a la siguiente. Los botones no se quedan con el foco: si no, la barra espaciadora
        # volvería a apretar el último botón tocado)
        lb = ttk.Frame(right)
        lb.pack(fill="x", pady=(6, 0))
        ttk.Label(lb, text="¿Qué fue? (1 a 4)", style="Subtitulo.TLabel").pack(side="left", padx=(0, 4))
        self.al_label_buttons = {}
        for key, lab in LABEL_KEYS.items():
            self.al_label_buttons[lab] = b = ttk.Button(lb, text=f"{key} · {LABEL_NAMES[lab]}", takefocus=False,
                                                        command=lambda l=lab: self.set_label(l))
            b.pack(side="left", padx=3)
        self.v.root.bind("<Key>", self._on_key, add="+")
        self.v.root.bind("<KeyRelease>", self._on_key_up, add="+")
        self.alerts: list[dict] = []
        self._clip_job = None

    def _fill_alert_filters(self) -> None:
        self.al_client_cb.configure(values=["Todos"] + [c["name"] for c in self.clients])

    def load_alerts(self, remote: bool = False) -> None:
        """La lista de alertas. Con `remote` la recarga es porque otro usuario revisó una o llegó una nueva."""
        label = {"Sin revisar": "sin_etiqueta", "Todas": None}.get(self.al_state.get())
        if label is None and self.al_state.get() != "Todas":
            label = next((k for k, t in LABEL_NAMES.items() if t == self.al_state.get()), None)
        cid = next((c["id"] for c in self.clients if c["name"] == self.al_client.get()), None)
        asked = time.time()

        def done(res):
            prev = self.al_tree.selection()
            self._al_refill_until = time.monotonic() + 1.0  # (vaciar la lista no es «dejar de mirar la alerta»)
            self.alerts = res["items"]
            self._al_at, self._al_item_at = asked, {}  # (de cuándo es lo que se sabe de cada alerta)
            self.al_tree.delete(*self.al_tree.get_children())
            for e in self.alerts:
                self.al_tree.insert("", "end", iid=str(e["id"]), values=(
                    fmt_date(e["occurred_at"]), e.get("client_name") or "", e.get("camera_name") or "",
                    TYPE_SHORT.get(e["type"], e["type"]), label_name(e.get("label"), e["type"])))
            self.al_count.configure(text=f"{res['total']} en total")
            goto, self._al_goto = getattr(self, "_al_goto", None), None
            if goto and self.al_tree.exists(goto):  # la que se abrió desde «Inicio»
                prev = (goto,)
                self.al_tree.focus(goto)
            keep = [i for i in prev if self.al_tree.exists(i)]
            if keep:  # sigue elegida la misma (si otro usuario la revisó y ya no entra en el filtro, queda a la vista)
                self.al_tree.selection_set(keep)
                self.al_tree.see(keep[0])
                fresh = next((e for e in self.alerts if str(e["id"]) == keep[0]), None)
                if fresh is not None:  # (¿le llegó su clip, o el del grabador, mientras se la miraba?)
                    self._clip_update(fresh)
            elif remote and prev and str(getattr(self, "_al_shown", "")) == prev[0]:
                self.al_desc.configure(text=f"{self.al_desc.cget('text')}  · ya no está en la lista: ¿la revisó otro "
                                            "usuario?")
            elif self.alerts and not prev:  # nada elegido: la primera, así ya se ve la foto (y andan las teclas)
                first = str(self.alerts[0]["id"])
                self.al_tree.selection_set(first)
                self.al_tree.focus(first)
            elif not self.alerts and not prev:
                self._alerts_empty()
        self.bg.run(lambda: self.api.get("/api/events", label=label, client_id=cid, limit=200), done, self._net_fail)

    def _alerts_empty(self) -> None:
        """No hay alertas con ese filtro: lo dice (antes quedaba «Elegí una alerta» sobre un recuadro negro)."""
        self._al_shown = None
        todo = self.al_state.get() == "Sin revisar"
        self.al_title.configure(text="No hay alertas sin revisar" if todo else "No hay alertas con ese filtro")
        self.al_desc.configure(text=("Cuando una cámara que se analiza dé una alerta, aparece acá sola."
                                     if getattr(self, "is_reviewer", False) else
                                     "Cuando una cámara que se analiza dé una alerta, aparece acá (y cuenta en «Por "
                                     "revisar» de la lista de clientes).") if todo else
                                    "Probá con otro cliente o con «Todas» en «Mostrar».")
        player = getattr(self, "player", None)
        if player is not None:
            player.clear()

    def _sel_alert(self) -> dict | None:
        sel = self.al_tree.selection()
        return next((e for e in self.alerts if str(e["id"]) == (sel[0] if sel else "")), None)

    def show_alert(self) -> None:
        """La alerta elegida: su foto ya, y el clip (con la IA de esta PC y la barra con el momento de la alerta) en
        cuanto se baja. Si se pasa rápido por la lista, no se baja el clip de cada una (espera un momento)."""
        e = self._sel_alert()
        if e is None and time.monotonic() < getattr(self, "_al_refill_until", 0.0):
            return  # se está recargando la lista (llegó una alerta o otro usuario revisó una): no cortar el clip
        if e is not None and e["id"] == getattr(self, "_al_shown", None):
            return  # la misma alerta, otra vez elegida al recargar la lista
        self._al_shown = e["id"] if e else None
        self._al_shown_at = time.monotonic()
        self._al_newer = None
        if e:
            self._al_seen_n = getattr(self, "_al_seen_n", 0) + 1
            cierres.note(alerta=f"{e['id']} {e.get('type')} cámara {e.get('camera_id')}", vistas=self._al_seen_n,
                         clip=f"v{e.get('clip_rev') or 0} {e.get('clip_source') or ''}" if e.get("clip_url")
                         else "todavía sin clip", ia=None, video=None)
        if getattr(self, "_clip_job", None) is not None:
            try:
                self.v.root.after_cancel(self._clip_job)
            except Exception:  # noqa: BLE001
                pass
        self._clip_job = None
        if not e:
            return self.player.clear()
        title = TYPE_NAMES.get(e["type"], e["type"])
        self.al_title.configure(text=f"{title} · {e.get('client_name')} · {e.get('camera_name')}")
        buttons = getattr(self, "al_label_buttons", {})
        for key, lab in LABEL_KEYS.items():  # «1 · Hurto», o «1 · Confirmada» en una agresión
            if lab in buttons:
                buttons[lab].configure(text=f"{key} · {label_name(lab, e['type'])}")
        cam = next((c for c in self.cameras if c["id"] == e.get("camera_id")), None)
        self._alert_desc(e, cam)
        self.player.on_stop = self._clip_stopped
        self.player.select(e, cam, title)
        if e.get("snapshot_url"):
            def done(data):
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None and self._al_shown == e["id"]:
                    self.player.show_photo(img)
            self.bg.run(lambda: self.api.download(e["snapshot_url"]), done, lambda exc: None)
        check = self._clip_recheck(e, cam)
        if e.get("clip_url") or check:
            # (en un momento: si se pasa rápido por la lista, no se pide ni se baja nada de cada una)
            self._clip_job = self.v.root.after(350, lambda: self._clip_first(e, check))

    def _clip_recheck(self, e: dict, cam: dict | None) -> bool:
        """¿Hay que volver a pedir la alerta antes de bajar su clip? Lo de la lista puede ser de hace un rato: capaz que
        ya le llegó su clip o que el del grabador (más nítido) reemplazó al de la máquina, aunque haya sido hace horas
        (una máquina que se quedó sin conexión sube lo que tenía al volver). El link de la lista lleva igual al clip
        nuevo, pero con el segundo de la alerta del anterior: se pide antes, así se baja una sola vez el que va."""
        if e.get("clip_url"):
            return e.get("clip_source") == "buffer" and asks_recorder(cam)
        # (sin clip: se mira con la hora en que se trajo la lista; una alerta vieja sin clip ya no lo va a tener)
        return clip_may_change(e, cam, self._alert_seen(e["id"]))

    def _clip_first(self, e: dict, check: bool) -> None:
        """Lo primero con la alerta elegida: si hace falta, pedirla de nuevo; después, bajar el clip que tenga."""
        self._clip_job = None
        if self._al_shown != e["id"]:
            return
        if not self.alerts_visible():
            # (la app recién abierta elige la primera alerta aunque se esté en «Inicio»: el clip se baja y se analiza
            # recién cuando se la mira)
            self._clip_waiting = (e, check)
            return
        if check:
            self._refresh_alert(e["id"], first=e)
        else:
            self._fetch_clip(e)

    def _clip_open_first(self, e: dict) -> None:
        """La alerta elegida, ya con lo último del servidor: se baja el clip que tenga ahora."""
        from .alerta_video import clip_key
        player = self.player
        if (e.get("id") != getattr(self, "_al_shown", None) or player.event is None
                or player.event.get("id") != e["id"]):
            return
        if player.path is not None:  # (ya se abrió uno mientras tanto: si este es más nuevo, se cambia)
            return self._clip_update(e)
        if clip_key(e)[1] > player.key[1]:
            player.set_event(e)
            cam = next((c for c in self.cameras if c["id"] == e.get("camera_id")), None)
            self._alert_desc(e, cam)
        if player.event.get("clip_url"):
            self._fetch_clip(player.event)

    def _alert_seen(self, eid: int) -> datetime | None:
        """De cuándo es lo que se sabe de una alerta de la lista (cuando se trajo la lista, o la alerta sola)."""
        at = getattr(self, "_al_item_at", {}).get(eid) or getattr(self, "_al_at", None)
        return datetime.fromtimestamp(at, timezone.utc) if at else None

    def _alert_desc(self, e: dict, cam: dict | None = None, extra: str = "") -> None:
        """El renglón de arriba del video: cuándo, qué, de dónde viene el video y las otras alertas del mismo."""
        self.al_desc.configure(text=f"{fmt_date(e['occurred_at'])} · {e.get('description') or ''}"
                                    + clip_note(e, cam) + extra + group_text(e))

    def _fetch_clip(self, e: dict) -> None:
        """Baja el clip de la alerta (queda en la carpeta temporal: volver a ella no lo baja de nuevo) y lo abre. El
        clip del grabador que reemplazó al de la máquina es otra versión (`clip_rev`): otro archivo."""
        from .alerta_video import clip_key
        self._clip_job = None
        if self._al_shown != e["id"]:
            return
        key = clip_key(e)
        self._clip_want = key  # (si mientras baja llega una versión nueva, la vieja no se abre)

        def ready(p: str) -> None:
            if self._al_shown == e["id"] and getattr(self, "_clip_want", key) == key:
                if self.player.path is not None and self.player.key == key:
                    return  # (ya está abierto: lo pidieron dos caminos a la vez)
                self.player.open(p)
                self._drop_old_clips(key)
                self._trim_clips()

        def fail(exc: Exception) -> None:
            if self._al_shown == e["id"] and getattr(self, "_clip_want", key) == key:
                self.player.failed(f"No se pudo bajar el clip: {exc}")
        self._download_clip(e, ready, fail)

    def _trim_clips(self) -> None:
        """Los clips de las alertas ya vistas no se juntan para siempre en la carpeta temporal (uno por alerta: con
        cientos por día llenaban el disco): quedan los CLIPS_KEPT más nuevos. En otro hilo, a lo sumo una vez por
        minuto."""
        now = time.monotonic()
        if now - getattr(self, "_clips_trimmed", -1e9) < 60.0:
            return
        self._clips_trimmed = now
        threading.Thread(target=trim_clip_files, name="clips-viejos", daemon=True).start()

    @staticmethod
    def _drop_old_clips(key: tuple) -> None:
        """Las versiones anteriores del clip de esa alerta (la que armó la máquina) ya no hacen falta en esta PC."""
        for rev in range(1, key[1]):
            try:
                clip_file({"id": key[0], "clip_rev": rev}).unlink(missing_ok=True)
            except OSError:  # (en Windows, si todavía está abierto: queda en la carpeta temporal)
                pass

    def _download_clip(self, e: dict, ready: Callable[[str], None], fail: Callable[[Exception], None]) -> None:
        """El clip de la alerta en un archivo de esta PC: `ready(camino)` enseguida si ya estaba bajado."""
        path = clip_file(e)
        if path.exists() and path.stat().st_size > 0:
            return ready(str(path))

        def fetch() -> str:
            # (un nombre por bajada: dos a la vez del mismo clip no se pisan)
            tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.part")
            try:
                tmp.write_bytes(self.api.download(e["clip_url"]))
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
            return str(path)
        self.bg.run(fetch, ready, fail)

    # ---- el clip del grabador llega después y reemplaza al de la máquina (15 dic) ----
    def _clips_changed(self) -> None:
        """El servidor avisó que a alguna alerta le llegó un clip: si a la que se está mirando todavía le puede
        llegar el suyo (o el del grabador), se la vuelve a pedir."""
        e, shown = self._sel_alert(), getattr(self, "_al_shown", None)
        if e is None or e["id"] != shown:  # (¿ya no está en la lista? la revisó otro usuario: se sigue mirando)
            ev = getattr(getattr(self, "player", None), "event", None)
            e = ev if ev is not None and ev.get("id") == shown else None
        if e is None:
            return
        if getattr(self, "_al_newer", None) is not None:
            return self._clip_stopped()  # (el del grabador ya llegó y esperaba su momento: ¿ya se puede cambiar?)
        cam = next((c for c in self.cameras if c["id"] == e.get("camera_id")), None)
        if clip_may_change(e, cam):
            self._refresh_alert(e["id"])

    def _refresh_alert(self, eid: int, first: dict | None = None) -> None:
        """Pide de nuevo una alerta (sola: no toda la lista) y, si es la que se mira, le pone el clip que tenga.
        `first`: la alerta recién elegida, todavía sin bajar su clip (si el pedido falla, se baja el de la lista)."""
        asked = time.time()

        def done(fresh) -> None:
            if not isinstance(fresh, dict) or fresh.get("id") != eid:
                return fail(None)
            from .alerta_video import clip_key
            if not hasattr(self, "_al_item_at"):
                self._al_item_at = {}
            self._al_item_at[eid] = asked
            for i, old in enumerate(self.alerts):
                if old["id"] == eid:
                    if clip_key(fresh)[1] < clip_key(old)[1]:
                        fresh = old  # (una respuesta que se atrasó: la lista ya tiene un clip más nuevo)
                    else:
                        # la de la lista queda al día (volver a elegirla ya trae el clip nuevo). En otro diccionario:
                        # el de antes lo tiene el reproductor, con el clip que está mostrando
                        fresh = {**old, **{k: fresh[k] for k in CLIP_KEYS if k in fresh}}
                        self.alerts[i] = fresh
                    break
            if first is not None:
                return self._clip_open_first(fresh)
            self._clip_update(fresh)

        def fail(exc) -> None:
            if exc is not None:
                log.debug("No se pudo volver a pedir la alerta %s: %s", eid, exc)
            if first is not None:
                self._clip_open_first(first)
        self.bg.run(lambda: self.api.get(f"/api/events/{eid}"), done, fail)

    def _clip_update(self, e: dict) -> None:
        """La alerta que se está mirando, con lo último del servidor: si le llegó su clip, se baja; si el del
        grabador (más nítido) reemplazó al de la máquina, se cambia (y la IA de esta PC lo analiza de nuevo). Con el
        video corriendo no se corta: se cambia cuando se pausa o termina."""
        from .alerta_video import clip_key
        if e.get("id") != getattr(self, "_al_shown", None) or not e.get("clip_url"):
            return
        player = self.player
        shown, cur = getattr(player, "event", None), getattr(player, "key", None)
        if shown is None or shown.get("id") != e["id"] or cur is None or clip_key(e)[1] <= cur[1]:
            return  # (otra alerta, o el mismo clip que ya se ve; nunca se vuelve a uno anterior)
        cam = next((c for c in self.cameras if c["id"] == e.get("camera_id")), None)
        if player.path is None:  # todavía sin clip a la vista (no había llegado, o se estaba bajando el anterior)
            player.set_event(e)
            self._alert_desc(e, cam)
            if getattr(self, "_clip_job", None) is not None:  # (recién elegida: el pedido que estaba por salir)
                try:
                    self.v.root.after_cancel(self._clip_job)
                except Exception:  # noqa: BLE001
                    pass
            self._fetch_clip(e)
            return
        if self._al_busy():
            # no se corta lo que se está viendo (ni el video que se está guardando): se cambia al pausar o terminar
            self._al_newer = e
            if player.playing:
                self._alert_desc(player.event, cam, "  ·  Llegó el video del grabador (más nítido): se cambia al "
                                                    "pausar o al terminar.")
            self._download_clip(e, lambda _p: None, lambda _exc: None)  # (así el cambio es al instante)
            return
        self._clip_swap(e)

    def _clip_stopped(self) -> None:
        """El video dejó de correr (pausa o final): si mientras tanto llegó el del grabador, ahora se cambia."""
        e = getattr(self, "_al_newer", None)
        if e is None or e.get("id") != getattr(self, "_al_shown", None):
            return
        if self._al_busy():
            return  # (volvió a correr, o se está guardando el video: la próxima)
        self._clip_swap(e)

    def _al_busy(self) -> bool:
        """¿Ahora no se puede cambiar el clip que se ve? (Corriendo, guardándose, o con «Guardar video» abierto.)"""
        p = self.player
        return bool(p.playing or p.saving or p.pending_save is not None or getattr(self, "_al_hold", False))

    def _clip_swap(self, e: dict) -> None:
        """Cambia el clip que se ve por la versión nueva de la misma alerta (el del grabador). Primero lo baja: el que
        se ve no se suelta hasta tener el nuevo en esta PC (si la bajada falla, queda el que estaba y se vuelve a
        probar con el próximo aviso del servidor o al pausar)."""
        self._al_newer = None

        def fail(exc: Exception) -> None:
            log.info("No se pudo bajar el video del grabador de la alerta %s (se reintenta): %s", e.get("id"), exc)
            if e.get("id") == getattr(self, "_al_shown", None):
                self._al_newer = e
        self._download_clip(e, lambda p: self._clip_swap_now(e, p), fail)

    def _clip_swap_now(self, e: dict, path: str) -> None:
        """El clip nuevo ya está en esta PC: se cambia. Queda en el mismo momento que se estaba mirando (medido desde
        la alerta) y la IA de esta PC lo analiza de cero: siempre con la IA. Si el video había llegado al final, queda
        como al abrir: 4 s antes de la alerta."""
        from .alerta_video import clip_key
        player = self.player
        if (e.get("id") != getattr(self, "_al_shown", None) or player.event is None
                or player.event.get("id") != e["id"] or clip_key(e)[1] <= player.key[1]):
            return  # (otra alerta, o ya se está viendo este clip o uno más nuevo)
        if self._al_busy():  # (mientras bajaba, empezó a correr o a guardarse: al pausar o terminar, ya bajado)
            self._al_newer = e
            return
        last, resume = player.shown, None
        if player.reader is not None and player.offset is not None and not (
                player.duration > 0 and player.pos >= player.duration - 0.1):
            resume = player.pos - player.offset
        cam = next((c for c in self.cameras if c["id"] == e.get("camera_id")), None)
        self._alert_desc(e, cam)
        player.select(e, cam, TYPE_NAMES.get(e["type"], e["type"]), resume=resume)
        if last is not None:  # (lo último que se veía, hasta que se abra el nuevo: sin pantalla negra)
            player.show_photo(last)
        self._clip_want = clip_key(e)
        player.open(path)
        self._drop_old_clips(clip_key(e))
        toasts = getattr(self, "toasts", None)
        if toasts is not None:
            toasts.show("Llegó el video del grabador (más nítido)")

    def save_alert_video(self, with_ai: bool) -> None:
        """«⬇ Guardar video»: el clip de la alerta elegida en un MP4 de esta PC, con lo que vio la IA (lo mismo que el
        reproductor, más cliente, cámara, fecha y hora abajo) o tal cual lo mandó la máquina."""
        e = self._sel_alert()
        if e is None:
            return self.mb.showinfo(NOMBRE, "Elegí una alerta.")
        if not e.get("clip_url"):
            return self.mb.showinfo(NOMBRE, "Esta alerta todavía no tiene clip.")
        if self.player.path is None or self.player.event is None or self.player.event.get("id") != e["id"]:
            return self.mb.showinfo(NOMBRE, "El clip se está bajando: probá de nuevo en unos segundos.")
        from tkinter import filedialog
        downloads = Path.home() / "Downloads"
        self._al_hold = True  # (si llega el video del grabador con el diálogo abierto, se cambia después)
        try:
            path = filedialog.asksaveasfilename(
                parent=self.v.root, defaultextension=".mp4", filetypes=[("Video MP4", "*.mp4")],
                initialdir=str(downloads) if downloads.is_dir() else None, initialfile=alert_video_name(e, with_ai))
        except Exception:
            self._al_hold = False
            raise
        if not path or self.player.path is None or self.player.event is None or self.player.event.get("id") != e["id"]:
            self._al_hold = False
            if path:  # (mientras tanto se eligió otra alerta)
                self.mb.showinfo(NOMBRE, "Se cambió de alerta: elegila de nuevo para guardar su video.")
            return self._clip_stopped()

        def ok(_info=None) -> None:
            self._al_hold = False
            if self.toasts is not None:
                self.toasts.show("Video guardado")
            if self.mb.askyesno(NOMBRE, f"Listo: {path}\n\n¿Abrirlo ahora?"):
                open_file(path)
            self._clip_stopped()  # (si mientras se guardaba llegó el video del grabador, ahora se cambia)

        def fail(why: str) -> None:
            self._al_hold = False
            self.mb.showerror(NOMBRE, f"No se pudo guardar el video: {why}")
            self._clip_stopped()
        if not with_ai:
            import shutil
            src = self.player.path  # (el que se está viendo: hasta que termine la copia no se cambia)

            def copy() -> None:
                shutil.copyfile(src, path)
            return self.bg.run(copy, lambda _r: ok(), lambda exc: fail(str(exc)))
        self._al_hold = False  # (desde acá lo cuida el reproductor: `saving` o `pending_save`)
        state = self.player.save_video(path, ok, fail)
        if state == "esperando":
            self.mb.showinfo(NOMBRE, "La IA todavía está analizando el clip. El video se guarda solo cuando termine "
                                     "(no cambies de alerta mientras tanto).")
        elif state == "sin_clip":
            self.mb.showinfo(NOMBRE, "El clip se está bajando: probá de nuevo en unos segundos.")

    def play_clip(self) -> None:
        """«▶ Reproducir» / «❚❚ Pausa» (y la barra espaciadora)."""
        if self._sel_alert() is not None:
            self.player.toggle()

    def stop_clip(self) -> None:
        player = getattr(self, "player", None)
        if player is not None:
            player.pause()

    def _on_key(self, ev) -> None:
        """En «Alertas»: 1 a 4 etiquetan la alerta elegida, la barra espaciadora reproduce o pausa su clip y las flechas
        izquierda y derecha lo mueven 5 s."""
        keys = ("space", "Left", "Right")
        if (ev.char in LABEL_KEYS or ev.keysym in keys) and self.v.notebook.select() == str(self.tab_alerts):
            if isinstance(ev.widget, (self.tk.Entry, self.ttk.Entry, self.tk.Text, self.ttk.Combobox)):
                return
            if isinstance(ev.widget, str) or ev.widget.winfo_toplevel() is not self.v.root:
                return  # (la lista desplegada de un selector, o se está escribiendo en otra ventana)
            if ev.keysym == "space":
                return self.play_clip()
            if ev.keysym in ("Left", "Right"):
                return self.player.step(-5.0 if ev.keysym == "Left" else 5.0)
            # la tecla que quedó apretada se repite sola (30 veces por segundo): marcaría una alerta tras otra sin
            # verlas. Vale una vez por apretón (si no llegó el aviso de que se soltó, a los KEY_REPEAT_S vale de nuevo)
            down = self.__dict__.setdefault("_label_keys_down", {})
            key = getattr(ev, "keycode", None) or ev.keysym  # (la misma tecla al apretar y al soltar)
            now, last = time.monotonic(), down.get(key)
            down[key] = now
            if last is not None and now - last < KEY_REPEAT_S:
                return
            self.set_label(LABEL_KEYS[ev.char])

    def _on_key_up(self, ev) -> None:
        self.__dict__.setdefault("_label_keys_down", {}).pop(getattr(ev, "keycode", None) or ev.keysym, None)

    def set_label(self, label: str) -> None:
        e = self._sel_alert()
        if not e:
            return
        # una vez por alerta (el pedido anterior todavía viaja) y solo si ya se la pudo ver: con la tecla apretada o
        # dos apretones seguidos se marcaba la siguiente sin haberla mirado
        busy = self.__dict__.setdefault("_labeling", set())
        if e["id"] in busy or time.monotonic() - getattr(self, "_al_shown_at", 0.0) < LABEL_MIN_SHOWN_S:
            return
        busy.add(e["id"])
        idx = self.al_tree.index(str(e["id"]))

        def fail(exc: Exception) -> None:
            # (sin un cartel que frene todo: si el servidor tarda, varios seguidos tapaban la pantalla)
            busy.discard(e["id"])
            log.warning("No se pudo marcar la alerta %s: %s", e["id"], exc)
            if isinstance(exc, ApiError) and exc.status == 401:
                return self._net_fail(exc)
            toasts = getattr(self, "toasts", None)
            if toasts is not None:
                toasts.show(f"No se pudo marcar la alerta: {exc}. Probá de nuevo.", kind="error")
            else:
                self.err(exc)

        def done(res):
            busy.discard(e["id"])
            self._al_labeled_n = getattr(self, "_al_labeled_n", 0) + 1
            cierres.note(marcadas=self._al_labeled_n)
            for x in [e] + [x for x in self.alerts if x["id"] == e["id"] and x is not e]:
                x["label"] = res.get("label")  # (la de la lista puede ser otra copia: le llegó su clip mientras tanto)
            iid = str(e["id"])  # (la lista se pudo recargar mientras tanto: llegó otra alerta o la revisó otro)
            if self.al_state.get() == "Sin revisar":
                if self.al_tree.exists(iid):
                    self.al_tree.delete(iid)
                self.alerts = [x for x in self.alerts if x["id"] != e["id"]]
            elif self.al_tree.exists(iid):
                self.al_tree.set(iid, "etiqueta", label_name(label, e.get("type")))
            kids = self.al_tree.get_children()
            if kids:  # pasa a la siguiente
                nxt = kids[min(idx if self.al_state.get() == "Sin revisar" else idx + 1, len(kids) - 1)]
                self.al_tree.selection_set(nxt)
                self.al_tree.see(nxt)
        self.bg.run(lambda: self.api.patch(f"/api/events/{e['id']}", {"label": label}), done, fail)

    def report_dialog(self) -> None:
        e = self._sel_alert()
        if not e:
            return
        if not e.get("clip_url"):
            return self.mb.showinfo(NOMBRE, "Esta alerta todavía no tiene clip para mandar.")
        tk, ttk = self.tk, self.ttk
        top, frm = self._dialog(f"Avisar a {e.get('client_name')}", 560)
        ttk.Label(frm, text="Revisá el clip antes de avisar. El mensaje habla de «posible hurto», nunca acusa.",
                  foreground="#666", wraplength=520).grid(row=0, column=0, columnspan=2, sticky="w")
        txt = tk.Text(frm, height=6, width=60, wrap="word")
        txt.insert("1.0", f"Detectamos una situación sospechosa (posible hurto) en la cámara «{e.get('camera_name')}» "
                          f"el {fmt_date(e['occurred_at'])}. Te compartimos el clip para que lo revises.")
        txt.grid(row=1, column=0, columnspan=2, pady=8)
        out = ttk.Label(frm, text="", wraplength=520, justify="left")
        out.grid(row=2, column=0, columnspan=2, sticky="w")

        def send():
            msg = txt.get("1.0", "end").strip()

            def done(rep):
                link = rep.get("link") or ""
                self.v.root.clipboard_clear()
                self.v.root.clipboard_append(link)
                chans = ", ".join(rep.get("channels") or []) or "portal"
                out.configure(text=f"Enviado por: {chans}.\nLink privado (copiado al portapapeles, vence en 14 días):\n{link}")
            self.bg.run(lambda: self.api.post(f"/api/events/{e['id']}/report", {"message": msg}), done,
                        lambda exc: self.mb.showerror(NOMBRE, str(exc), parent=top))
        bb = ttk.Frame(frm)
        bb.grid(row=3, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(bb, text="Cerrar", command=top.destroy).pack(side="right")
        ttk.Button(bb, text="Enviar aviso", command=send).pack(side="right", padx=6)

    # ================================================================ administración
    def _build_admin(self) -> None:
        """Usuarios (11 nov, el dueño: «que ocupe todo el largo de la pantalla y filtrá por clientes, operadores»): los
        botones y el filtro arriba (con muchos usuarios la lista crece hacia abajo y no los tapa) y la lista con todo el
        alto que sobre."""
        tk, ttk, f = self.tk, self.ttk, self.tab_admin
        ttk.Label(f, text="Usuarios", style="Subtitulo.TLabel").pack(anchor="w")
        ttk.Label(f, text="Administradores y operadores entran a esta app con su usuario y clave. Los clientes entran a "
                          "la web y ven solo su local.", style="Suave.TLabel", wraplength=900, justify="left").pack(
            anchor="w", pady=(0, 4))
        b = ttk.Frame(f)
        b.pack(fill="x", pady=(0, 6))
        ttk.Button(b, text="＋ Nuevo usuario", command=lambda: self.user_dialog()).pack(side="left")
        ttk.Button(b, text="Editar", command=lambda: self.user_dialog(self._sel_user())).pack(side="left", padx=6)
        ttk.Button(b, text="Eliminar", command=self.delete_user).pack(side="left")
        self.us_filter = tk.StringVar(value="")
        self.us_filter_btns: dict[str, object] = {}
        for key, txt in reversed(USER_FILTERS):  # (a la derecha, en el orden de USER_FILTERS)
            rb = ttk.Radiobutton(b, text=txt, variable=self.us_filter, value=key, command=self._fill_users)
            rb.pack(side="right", padx=(10, 0))
            self.us_filter_btns[key] = rb
        ttk.Label(b, text="Mostrar:").pack(side="right")
        lst = ttk.Frame(f)
        lst.pack(fill="both", expand=True)
        self.us_tree = ttk.Treeview(lst, columns=("rol", "cliente", "activo"), show="tree headings", height=5,
                                    selectmode="browse")
        self.us_tree.heading("#0", text="Usuario", anchor="w")
        for col, txt, w in (("rol", "Rol", 120), ("cliente", "Cliente", 160),
                            ("activo", "Activo", 60)):
            self.us_tree.heading(col, text=txt, anchor="w")
            self.us_tree.column(col, width=w)
        sb = ttk.Scrollbar(lst, orient="vertical", command=self.us_tree.yview)
        self.us_tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.us_tree.pack(side="left", fill="both", expand=True)
        self.us_tree.bind("<Double-1>", lambda e: self.user_dialog(self._sel_user()))
        self.users: list[dict] = []

    # ================================================================ máquinas
    def _build_machines(self, f) -> None:
        """Pestaña «Máquinas»: una sola lista con cada máquina de análisis, si está prendida en Google Cloud y si el
        sistema la ve en línea, y qué analiza (máquina → cliente → cámara); botones para prenderla, apagarla o
        reiniciarla; abajo, el reparto (qué se analiza y cuántas cámaras por máquina)."""
        tk, ttk = self.tk, self.ttk
        head = ttk.Frame(f)
        head.pack(fill="x")
        ttk.Label(head, text="Máquinas virtuales", style="Subtitulo.TLabel").pack(side="left")
        gmenu_btn = ttk.Menubutton(head, text="Google Cloud ▾")
        self.gc_menu = tk.Menu(gmenu_btn, tearoff=False)
        gmenu_btn["menu"] = self.gc_menu
        gmenu_btn.pack(side="right")
        self.cloud: dict = {}
        self._fill_cloud_menu()
        self.gc_info = tk.StringVar(value="Cargando…")
        ttk.Label(f, textvariable=self.gc_info, style="Suave.TLabel", wraplength=1100, justify="left").pack(
            anchor="w", pady=(2, 4))
        self.mq_tree = ttk.Treeview(f, columns=("estado", "camaras", "carga", "tipo", "desde"),
                                    show="tree headings", height=8, selectmode="browse")
        # títulos a la izquierda, como los datos (centrados quedaban corridos de lo suyo con la lista a todo el ancho);
        # lo que sobra de ancho va a «Máquina» y «Estado», así los números quedan cerca de su título
        self.mq_tree.heading("#0", text="Máquina", anchor="w")
        self.mq_tree.column("#0", width=250)
        for col, txt, w in (("estado", "Estado", 300), ("camaras", "Cámaras", 80), ("carga", "Ocupado / recomendado", 220),
                            ("tipo", "Tipo", 110), ("desde", "Desde · video que llega", 340)):
            self.mq_tree.heading(col, text=txt, anchor="w")
            self.mq_tree.column(col, width=w, anchor="w", stretch=col == "estado")
        for tag, color in (("ok", "#1b7d3a"), ("warn", "#a35c00"), ("bad", "#b3261e"), ("busy", "#0b5cad"),
                           ("off", "#6b6b6b")):
            self.mq_tree.tag_configure(tag, foreground=color)
        self.mq_tree.bind("<<TreeviewSelect>>", lambda _e: self._mq_buttons())
        # abajo: botones y el reparto (van antes que la lista: en pantallas bajas no quedan tapados)
        an = ttk.Frame(f)
        an.pack(side="bottom", fill="x", pady=(6, 0))
        ttk.Separator(an).pack(fill="x", pady=(0, 6))
        top = ttk.Frame(an)
        top.pack(fill="x")
        self.an_mode = tk.StringVar()
        self.an_cap = tk.StringVar(value="0")  # cámaras recomendadas por máquina (0 = automático)
        self.an_spare = tk.StringVar(value="0")
        ttk.Label(top, text="Se analizan").pack(side="left", padx=(0, 6))
        ttk.Combobox(top, textvariable=self.an_mode, values=list(ANALYSIS_MODES.values()), state="readonly",
                     width=34).pack(side="left")
        ttk.Label(top, text="  Cámaras recomendadas por máquina").pack(side="left")
        ttk.Spinbox(top, from_=0, to=500, textvariable=self.an_cap, width=5).pack(side="left", padx=4)
        ttk.Label(top, text="(0 = automático)", style="Suave.TLabel").pack(side="left", padx=(0, 8))
        ttk.Label(top, text="Máquinas de reserva").pack(side="left")
        ttk.Spinbox(top, from_=0, to=5, textvariable=self.an_spare, width=3).pack(side="left", padx=4)
        ttk.Button(top, text="Guardar", command=self.save_analysis).pack(side="left", padx=6)
        self.an_room = tk.StringVar(value="")  # lo recomendado, cuánto hay ocupado (en verde, naranja o rojo)
        self.an_room_lbl = ttk.Label(an, textvariable=self.an_room, wraplength=1100, justify="left")
        self.an_room_lbl.pack(anchor="w", pady=(4, 0))
        self.an_info = tk.StringVar(value="")
        ttk.Label(an, textvariable=self.an_info, style="Suave.TLabel", wraplength=1100, justify="left").pack(
            anchor="w", pady=(2, 0))
        b = ttk.Frame(f)
        b.pack(side="bottom", fill="x", pady=(6, 0))
        self.mq_start = ttk.Button(b, text="▶ Prender", command=lambda: self.cloud_action("start"))
        self.mq_stop = ttk.Button(b, text="■ Apagar", command=lambda: self.cloud_action("stop"))
        self.mq_reset = ttk.Button(b, text="⟳ Reiniciar", command=lambda: self.cloud_action("reset"))
        for w in (self.mq_start, self.mq_stop, self.mq_reset):
            w.pack(side="left", padx=(0, 6))
            w.configure(state="disabled")
        more = ttk.Menubutton(b, text="Más")
        mmenu = tk.Menu(more, tearoff=False)
        mmenu.add_command(label="Clave para máquinas nuevas…", command=self.pool_key_dialog)
        mmenu.add_command(label="Quitar del sistema…", command=self.remove_machine)
        more["menu"] = mmenu
        more.pack(side="right")
        self.mq_hint = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.mq_hint, style="Aviso.TLabel", wraplength=1100, justify="left").pack(
            side="bottom", anchor="w", pady=(4, 0))
        self.mq_cpu = tk.StringVar(value="")  # en qué se va el procesador de la máquina elegida (lo informa ella)
        ttk.Label(f, textvariable=self.mq_cpu, style="Suave.TLabel", wraplength=1100, justify="left").pack(
            side="bottom", anchor="w", pady=(2, 0))
        self.mq_tree.pack(fill="both", expand=True)
        self.analysis: dict = {}
        self._mq_rows: dict[str, dict] = {}  # fila de máquina → {"vm": instancia de Google, "m": máquina del sistema}
        self._mq_fast_until = 0.0  # después de prender/apagar/reiniciar se mira más seguido

    def _fill_cloud_menu(self) -> None:
        m = self.gc_menu
        m.delete(0, "end")
        connected = bool(self.cloud.get("connected"))
        m.add_command(label="Cambiar la clave…" if connected else "Conectar Google Cloud…", command=self.cloud_connect)
        m.add_command(label="Cómo crear la clave (paso a paso)…", command=self.cloud_help)
        m.add_command(label="Abrir la consola de Google Cloud", command=self.open_cloud_console)
        if connected:
            m.add_separator()
            m.add_command(label="Desconectar Google Cloud…", command=self.cloud_disconnect)

    def load_machines(self, settings: bool = True) -> None:
        """La pestaña «Máquinas». `settings`: también los campos del reparto (al entrar o después de guardar; los
        refrescos automáticos no los tocan si el usuario los está cambiando)."""
        self._mq_gen = getattr(self, "_mq_gen", 0) + 1
        gen = self._mq_gen

        def load():
            cameras, agents = self.api.get("/api/cameras"), self.api.get("/api/agents")
            try:
                cloud = self.api.get("/api/cloud")  # trae también el reparto («analysis»)
            except ApiError as exc:
                if exc.status != 404:
                    raise
                cloud = {"connected": False, "instances": [], "unsupported": True}  # servidor sin actualizar
            a = cloud.get("analysis") or self.api.get("/api/analysis")
            return a, cameras, agents, cloud

        def done(res):
            if gen != self._mq_gen:  # llegó tarde: ya hay un pedido más nuevo
                return
            a, cameras, agents, cloud = res
            self.analysis, self.cloud = a, cloud
            server = (ANALYSIS_MODES.get(a.get("mode"), ANALYSIS_MODES["pcs"]), str(int(a.get("recommended") or 0)),
                      str(a.get("spare") or 0))
            shown = (self.an_mode.get(), self.an_cap.get(), self.an_spare.get())
            if settings or shown == getattr(self, "_an_server", shown) or not any(shown):
                self.an_mode.set(server[0])
                self.an_cap.set(server[1])
                self.an_spare.set(server[2])
            self._an_server = server
            p = a.get("plan") or {}
            self.an_room.set(room_text(a))
            self.an_room_lbl.configure(foreground=LEVEL_COLORS.get(room_level(a), ""))
            # (con lo recomendado a la vista —renglón de arriba— no se repite la cuenta del encendedor, que deja un 15 % libre
            # y diría «hacen falta 2 máquinas» con lugar todavía)
            need = ("" if a.get("room") else f" · carga {p.get('units', 0)} · hacen falta {p.get('desired', 0)} "
                                             "máquina(s)") + f" · {p.get('online', 0)} en línea."
            if a.get("mode") == "servidores":
                info = (f"Ahora: {a.get('cameras_active', 0)} de {a.get('cameras', 0)} cámaras para analizar "
                        f"(las demás con el local cerrado)" + need)
                if not a.get("has_pool_key"):
                    info += "  Falta crear la clave para máquinas («Más»)."
            else:
                info = ("Las máquinas analizan las cámaras a las que se les dio «▶ Empezar a analizar» en Clientes; las "
                        "demás solo se miran en «En vivo». Cómo instalar una máquina: deploy/maquina-analisis/README.md.")
                if a.get("cameras"):
                    info += f"  Ahora {a['cameras']} cámara(s) van a máquinas" + need
            self.an_info.set(info)
            if cloud.get("unsupported"):
                gi = ("El servidor todavía no tiene esta función (falta actualizarlo): se ve solo si el sistema tiene "
                      "noticias de cada máquina.")
            elif cloud.get("connected"):
                gi = f"Google Cloud · proyecto {cloud.get('project')} · se ve con la cuenta {cloud.get('account')}."
            else:
                gi = ("Google Cloud sin conectar: se ve solo si el sistema tiene noticias de cada máquina. Para ver si "
                      "están prendidas y prenderlas o apagarlas desde acá: «Google Cloud ▾» → «Conectar…».")
            if cloud.get("error"):
                gi += f"  ⚠ {cloud['error']}"
            self.gc_info.set(gi)
            self._fill_cloud_menu()
            self._fill_machine_tree(a, cameras, agents, cloud)
        self.bg.run(load, done, self._net_fail)

    def _fill_machine_tree(self, a: dict, cameras: list[dict], agents: list[dict], cloud: dict | None = None) -> None:
        """Cada máquina virtual (de Google Cloud y/o del sistema) con su estado, y lo que analiza: cliente → cámara.
        Solo máquinas: las PCs de los usuarios y las cámaras que no se analizan no van (no interesan acá; lo que no se
        analiza se ve en «Clientes»)."""
        tree = self.mq_tree
        prev = tree.selection()
        opened = set()  # lo desplegado (máquinas y clientes) sigue desplegado después de refrescar
        stack = list(tree.get_children())
        while stack:
            iid = stack.pop()
            if tree.item(iid, "open"):
                opened.add(iid)
            stack.extend(tree.get_children(iid))
        tree.delete(*tree.get_children())
        self._mq_rows = {}
        now = datetime.now().astimezone()
        cloud = cloud or {}
        listed = bool(cloud.get("connected")) and not cloud.get("error")
        machines = list(a.get("machines") or [])
        by_instance = {m["instance_id"]: m for m in machines if m.get("instance_id")}
        groups: list[tuple[str, str, tuple, str, set]] = []  # (fila, nombre, columnas, color, agentes)
        matched: set[str] = set()
        # las prendidas primero: si hubiera dos con el mismo nombre en zonas distintas, la del sistema es la prendida
        vms = sorted(cloud.get("instances") or [], key=lambda v: (v.get("status") != "RUNNING", v.get("name") or ""))
        for vm in vms:
            m = by_instance.pop(vm["name"], None)
            key = m["key"] if m else f"vm:{vm['zone']}/{vm['name']}"
            if key in self._mq_rows:  # (nombre repetido en otra zona)
                key = f"vm:{vm['zone']}/{vm['name']}"
            if m:
                matched.add(m["key"])
            text, tag, _hint = self._mq_state(key, vm, m, now, listed)
            status = vm.get("status")
            tipo = vm.get("machine_type", "") + (" · Spot" if vm.get("spot") else "")
            when = {"RUNNING": ("prendida ", vm.get("last_start")), "TERMINATED": ("apagada ", vm.get("last_stop")),
                    "STOPPED": ("apagada ", vm.get("last_stop")),
                    "SUSPENDED": ("suspendida ", vm.get("last_suspend"))}.get(status)
            since = (when[0] + hace(when[1], now)) if when and when[1] else ""
            carga = " · ".join(x for x in (machine_load(m), cpu_text(m, short=True)) if x) if m else "—"
            tag = worse_tag(tag, machine_level(m))
            groups.append((key, vm["name"], (text, "", carga, tipo, since), tag, set(m["agent_ids"]) if m else set()))
            self._mq_rows[key] = {"vm": vm, "m": m}
        for m in machines:  # las del sistema que no están en Google Cloud (otra nube, o Google sin conectar)
            if m["key"] in matched:
                continue
            name = m["names"][0] if len(m["names"]) == 1 else (
                m["names"][0].rsplit("-", 1)[0] + f" ({len(m['names'])} procesos)")
            text, tag, _hint = self._mq_state(m["key"], None, m, now, listed)
            tag = worse_tag(tag, machine_level(m))
            tipo = "otra nube" if (m.get("instance_id") or "").startswith("i-") else "—"
            groups.append((m["key"], name, (text, "", " · ".join(x for x in (machine_load(m), cpu_text(m, short=True))
                                                                  if x), tipo,
                                            ("visto " + hace(m.get("last_seen"), now)) if m.get("last_seen") else ""),
                           tag, set(m["agent_ids"])))
            self._mq_rows[m["key"]] = {"vm": None, "m": m}
        for key, name, values, tag, ids in groups:
            cams = [c for c in cameras if c.get("agent_id") in ids]
            values = (values[0], len(cams), *values[2:])
            node = tree.insert("", "end", iid=key, text=name, values=values, open=key in opened, tags=(tag,))
            by_client: dict[int, list[dict]] = {}
            for c in cams:
                by_client.setdefault(c["client_id"], []).append(c)
            for cl_id, lst in sorted(by_client.items(), key=lambda kv: self.client_name(kv[0])):
                cid = f"{key}/c{cl_id}"
                cnode = tree.insert(node, "end", iid=cid, text=self.client_name(cl_id),
                                    values=("", len(lst), "", "", ""), open=cid in opened)
                for c in sorted(lst, key=lambda x: x["name"]):
                    video, times = video_text(c.get("status"))  # el video que llega: los pesados, a la vista
                    tree.insert(cnode, "end", iid=f"{key}/k{c['id']}", text=c["name"],
                                values=(self._cam_state(c), "", "", "", (f"⚠ pesado ×{times} · " if times else "")
                                        + video.replace(" cuadros/s", "/s")))
        if prev and tree.exists(prev[0]):
            tree.selection_set(prev[0])
        elif not prev and self._mq_rows:  # la primera máquina elegida: así se ve su consejo y sus botones
            tree.selection_set(next(iter(self._mq_rows)))
        self._mq_buttons()

    def _mq_state(self, key: str, vm: dict | None, m: dict | None, now: datetime, listed: bool) -> tuple[str, str, str]:
        """`vm_estado`, más lo que se pidió desde acá hace poco (Google tarda: «Reiniciando…» hasta que se vea)."""
        pend = getattr(self, "_mq_pending", {}).get(key)
        if pend and time.monotonic() < pend["until"] and (vm or {}).get("status") == pend["status"]:
            return pend["text"], "busy", pend["hint"]
        if pend:
            self._mq_pending.pop(key, None)
        return vm_estado(vm, m, now, listed)

    def _mq_selected(self) -> tuple[str, dict | None]:
        sel = self.mq_tree.selection()
        key = sel[0] if sel else ""
        while key and self.mq_tree.parent(key):
            key = self.mq_tree.parent(key)
        return key, self._mq_rows.get(key)

    def _mq_buttons(self) -> None:
        """Botones según la máquina elegida y su estado en Google Cloud, y el consejo de qué hacer."""
        key, row = self._mq_selected()
        vm = (row or {}).get("vm")
        status = (vm or {}).get("status")
        pending = key in getattr(self, "_mq_pending", {})
        can = bool(self.cloud.get("connected")) and vm is not None and not pending
        self.mq_start.configure(state="normal" if can and status in ("TERMINATED", "STOPPED", "SUSPENDED") else
                                "disabled")
        self.mq_stop.configure(state="normal" if can and status == "RUNNING" else "disabled")
        self.mq_reset.configure(state="normal" if can and status == "RUNNING" else "disabled")
        hint = ""
        if row:
            listed = bool(self.cloud.get("connected")) and not self.cloud.get("error")
            hint = self._mq_state(key, vm, row.get("m"), datetime.now().astimezone(), listed)[2]
        self.mq_hint.set(hint)
        self.mq_cpu.set(cpu_text((row or {}).get("m")))

    def cloud_action(self, action: str) -> None:
        key, row = self._mq_selected()
        vm, m = (row or {}).get("vm"), (row or {}).get("m")
        if not vm:
            return
        name = vm["name"]
        cams = m.get("cameras", 0) if m else 0
        if action == "start" and vm.get("status") == "SUSPENDED":
            action = "resume"
        others = [x for x in (self.analysis.get("machines") or []) if x.get("online") and x is not m]
        if action in ("start", "resume"):
            msg = (f"¿Prender «{name}»?\n\nDesde que arranca gasta créditos de Google Cloud. En unos minutos se "
                   "actualiza sola y empieza a analizar sus cámaras.")
        elif action == "stop":
            msg = f"¿Apagar «{name}»?\n\nDeja de gastar procesador (el disco sigue costando unos centavos por día)."
            if cams:
                msg += (f" Sus {cams} cámara(s) pasan a otra máquina en línea en menos de 2 minutos." if others else
                        f"\n\n⚠ Sus {cams} cámara(s) dejan de analizarse: no hay otra máquina en línea. Hasta que "
                        "la prendas, no habrá alertas ni métricas de esas cámaras.")
        else:
            msg = (f"¿Reiniciar «{name}»?\n\nSe corta unos minutos: al arrancar baja la última versión del sistema "
                   "y vuelve a analizar sus cámaras. Sirve cuando está prendida pero sin conexión.")
        if not self.mb.askyesno(NOMBRE, msg):
            return
        verb = {"start": "Prendiendo", "resume": "Prendiendo", "stop": "Apagando", "reset": "Reiniciando"}[action]

        def done(_res):
            # Google tarda en mostrar el cambio (y al reiniciar ni cambia de estado): se dice hasta que se vea
            self._mq_pending = getattr(self, "_mq_pending", {})
            self._mq_pending[key] = {"status": vm.get("status"), "until": time.monotonic() + 180,
                                     "text": f"{verb}… (pedido a las {datetime.now():%H:%M})",
                                     "hint": f"Le pedimos a Google: {verb.lower()} «{name}». La lista se actualiza "
                                             "sola cada 5 segundos."}
            self._mq_fast_until = time.monotonic() + 180
            self.load_machines(settings=False)
            if not getattr(self, "_mq_fast_on", False):
                self._mq_fast_on = True
                self.v.root.after(5000, self._mq_fast)
        self.bg.run(lambda: self.api.post("/api/cloud/action", {"zone": vm["zone"], "name": name, "action": action}),
                    done, self.err)

    def _mq_fast(self) -> None:
        """Después de prender, apagar o reiniciar: la lista se refresca cada 5 s durante 3 minutos (con la pestaña a la
        vista). Una sola cadena aunque se pidan varias cosas seguidas."""
        if time.monotonic() > self._mq_fast_until or not self.v.open:
            self._mq_fast_on = False
            return
        try:
            visible = self.notebook.select() == str(self.tab_mq)
        except Exception:  # noqa: BLE001
            visible = False
        if visible:
            self.load_machines(settings=False)
        self.v.root.after(5000, self._mq_fast)

    def cloud_connect(self) -> None:
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Clave de la cuenta de servicio de Google Cloud (.json)",
            filetypes=[("Clave de Google Cloud", "*.json"), ("Todos los archivos", "*.*")],
            initialdir=str(Path.home() / "Downloads"))
        if not path:
            return
        try:
            if Path(path).stat().st_size > 20000:
                return self.mb.showerror(NOMBRE, "Ese archivo es muy grande para ser una clave de Google Cloud.")
            text = Path(path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return self.mb.showerror(NOMBRE, f"No se pudo leer el archivo: {exc}")

        def done(cloud):
            self.mb.showinfo(NOMBRE, f"Google Cloud conectado (proyecto {cloud.get('project')}): ya se ve qué máquinas "
                                     "están prendidas.\n\nLa clave quedó guardada cifrada en el servidor: borrá el "
                                     f"archivo de tu PC ({Path(path).name}) y no se lo mandes a nadie.")
            self.load_machines()
        self.gc_info.set("Probando la clave con Google…")
        self.bg.run(lambda: self.api.put("/api/cloud/credentials", {"key": text}), done,
                    lambda e: (self.mb.showerror(NOMBRE, f"No se pudo conectar Google Cloud:\n\n{e}"),
                               self.load_machines()))

    def cloud_disconnect(self) -> None:
        if not self.mb.askyesno(NOMBRE, "¿Desconectar Google Cloud? Se borra la clave del servidor y desde acá ya no "
                                        "se ve ni se prende ninguna máquina (las máquinas siguen como están)."):
            return
        self.bg.run(lambda: self.api.delete("/api/cloud/credentials"), lambda _: self.load_machines(), self.err)

    def open_cloud_console(self) -> None:
        import webbrowser
        project = self.cloud.get("project") or "vigia-512822"
        webbrowser.open(f"https://console.cloud.google.com/compute/instances?project={project}")

    def cloud_help(self) -> None:
        ttk = self.ttk
        top, frm = self._dialog("Conectar Google Cloud: cómo crear la clave", width=640)
        steps = (
            "Se hace una sola vez (unos 5 minutos). La clave le permite a la app ver las máquinas y prenderlas, "
            "apagarlas o reiniciarlas; con el rol de abajo no puede borrarlas, crearlas ni tocar sus discos.\n\n"
            "1. Entrá a la consola de Google Cloud (botones de abajo) y elegí el proyecto «vigia».\n"
            "2. El rol: menú ☰ → «IAM y administración» → «Roles» → «+ Crear rol». Título: «Analítica: prender y apagar "
            "máquinas». «+ Agregar permisos», buscá y marcá estos 6: compute.instances.list, compute.instances.get, "
            "compute.instances.start, compute.instances.stop, compute.instances.reset y compute.instances.resume → "
            "«Agregar» → «Crear».\n"
            "3. La cuenta: «IAM y administración» → «Cuentas de servicio» → «+ Crear cuenta de servicio». Nombre: "
            "analitica-app → «Crear y continuar» → Rol: el que creaste («Analítica: prender y apagar máquinas») → "
            "«Continuar» → «Listo».\n"
            "4. La clave: tocá la cuenta analitica-app → pestaña «Claves» → «Agregar clave» → «Crear clave nueva» → JSON "
            "→ «Crear». Se baja un archivo .json.\n"
            "5. Acá: «Google Cloud ▾» → «Conectar Google Cloud…» y elegí ese archivo.\n\n"
            "Solo para ver (sin prender ni apagar) alcanza el rol «Visualizador de Compute». No uses «Administrador de "
            "instancias de Compute»: con ese rol, si la clave se filtrara, podrían borrar máquinas y discos.\n"
            "La clave se guarda cifrada en el servidor y no vuelve a salir. Después borrá el archivo de Descargas y no se "
            "lo mandes a nadie.")
        ttk.Label(frm, text=steps, wraplength=600, justify="left").grid(row=0, column=0, columnspan=3, sticky="w")
        b = ttk.Frame(frm)
        b.grid(row=1, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(b, text="Cerrar", command=top.destroy).pack(side="right")
        ttk.Button(b, text="Conectar…", command=lambda: (top.destroy(), self.cloud_connect())).pack(side="right",
                                                                                                    padx=6)
        import webbrowser
        project = self.cloud.get("project") or "vigia-512822"
        ttk.Button(b, text="Abrir cuentas de servicio",
                   command=lambda: webbrowser.open("https://console.cloud.google.com/iam-admin/serviceaccounts"
                                                   f"?project={project}")).pack(side="right")
        ttk.Button(b, text="Abrir roles",
                   command=lambda: webbrowser.open(f"https://console.cloud.google.com/iam-admin/roles?project={project}")
                   ).pack(side="right", padx=6)

    def save_analysis(self) -> None:
        mode = next((k for k, t in ANALYSIS_MODES.items() if t == self.an_mode.get()), "pcs")
        try:
            body = {"mode": mode, "recommended": max(0.0, float(self.an_cap.get() or 0)),
                    "spare": int(self.an_spare.get())}
        except ValueError:
            return self.mb.showwarning(NOMBRE, "Las cámaras recomendadas por máquina y la reserva tienen que ser "
                                                "números (0 = automático).")
        if mode != (self.analysis.get("mode") or "pcs"):
            msg = ("Las cámaras pasan a analizarse en las máquinas de análisis. Mientras no haya ninguna en línea, "
                   "siguen en la PC de cada usuario.") if mode == "servidores" else (
                   "Las cámaras vuelven a analizarse en la PC de quien las revisa.")
            if not self.mb.askyesno(NOMBRE, msg + "\n\n¿Seguir?"):
                return
        self.bg.run(lambda: self.api.put("/api/analysis", body), lambda _: (self.load_machines(), self.config_saved()),
                    self.err)

    def pool_key_dialog(self) -> None:
        if self.analysis.get("has_pool_key") and not self.mb.askyesno(
                NOMBRE, "Ya hay una clave. Si creás otra, las máquinas nuevas tienen que usar la nueva "
                         "(las que ya están dadas de alta siguen andando).\n\n¿Crear otra?"):
            return

        def done(res):
            ttk = self.ttk
            key = res["key"]
            top, frm = self._dialog("Clave para máquinas de análisis", width=560)
            ttk.Label(frm, text="Copiala ahora: no se vuelve a mostrar. Va en la instalación de cada máquina "
                                "(VIGIA_POOL_KEY) y en el encendedor.", wraplength=520, justify="left").grid(
                row=0, column=0, columnspan=2, sticky="w")
            box = self.tk.Text(frm, height=3, width=64, wrap="char")
            box.insert("1.0", key)
            box.grid(row=1, column=0, columnspan=2, sticky="ew", pady=6)

            def copy():
                self.v.root.clipboard_clear()
                self.v.root.clipboard_append(key)
                btn.configure(text="Copiada ✓")
            btn = ttk.Button(frm, text="Copiar", command=copy)
            btn.grid(row=2, column=1, sticky="e")
            self.load_machines()
        self.bg.run(lambda: self.api.post("/api/analysis/pool-key"), done, self.err)

    def remove_machine(self) -> None:
        sel = self.mq_tree.selection()
        key = sel[0] if sel else ""
        while key and self.mq_tree.parent(key):
            key = self.mq_tree.parent(key)
        m = next((x for x in (self.analysis.get("machines") or []) if x["key"] == key), None)
        if not m and key.startswith("vm:"):
            return self.mb.showinfo(NOMBRE, "Esa máquina no está dada de alta en el sistema: solo existe en Google "
                                             "Cloud. Si no la usás, apagala o borrala desde la consola de Google Cloud.")
        if not m:
            return self.mb.showinfo(NOMBRE, "Elegí una máquina de la lista.")
        if not self.mb.askyesno(NOMBRE, f"¿Quitar «{', '.join(m['names'])}»? Sus cámaras pasan a las otras máquinas. "
                                         "Si la máquina sigue prendida, se vuelve a dar de alta sola."):
            return
        self.bg.run(lambda: [self.api.delete(f"/api/agents/{aid}") for aid in m["agent_ids"]],
                    lambda _: self.load_machines(), self.err)

    def load_users(self) -> None:
        def done(users):
            self.users = users
            self._fill_users()
        self.bg.run(lambda: self.api.get("/api/users"), done, self._net_fail)

    def _fill_users(self) -> None:
        """La lista con el filtro elegido (Todos, Administradores, Operadores, Clientes), cada uno con cuántos hay."""
        role = self.us_filter.get()
        for key, txt in USER_FILTERS:
            n = sum(1 for u in self.users if not key or u.get("role") == key)
            self.us_filter_btns[key].configure(text=f"{txt} ({n})")
        prev = self.us_tree.selection()
        self.us_tree.delete(*self.us_tree.get_children())
        shown = sorted((u for u in self.users if not role or u.get("role") == role),
                       key=lambda u: (ROLE_ORDER.get(u.get("role"), 9), u["username"].lower()))
        for u in shown:
            self.us_tree.insert("", "end", iid=str(u["id"]), text=u["username"], values=(
                ROLE_NAMES.get(u["role"], u["role"]), self.client_name(u.get("client_id")) if u.get("client_id") else "—",
                "Sí" if u.get("active") else "No"))
        if prev and all(self.us_tree.exists(i) for i in prev):
            self.us_tree.selection_set(prev)

    def _sel_user(self) -> dict | None:
        sel = self.us_tree.selection()
        return next((u for u in self.users if str(u["id"]) == (sel[0] if sel else "")), None)

    def delete_user(self) -> None:
        u = self._sel_user()
        if not u:
            return self.mb.showinfo(NOMBRE, "Elegí un usuario de la lista.")
        if not self.mb.askyesno(NOMBRE, f"¿Eliminar el usuario «{u['username']}»?\n\nYa no va a poder entrar. Lo que hizo "
                                         "(etiquetas, avisos) queda guardado. No se puede deshacer."):
            return
        self.bg.run(lambda: self.api.delete(f"/api/users/{u['id']}"), lambda _: self.load_users(), self.err)

    def user_dialog(self, u: dict | None = None) -> None:
        tk, ttk = self.tk, self.ttk
        u = u or {}
        top, frm = self._dialog("Editar usuario" if u.get("id") else "Nuevo usuario")
        name = tk.StringVar(value=u.get("username", ""))
        pwd = tk.StringVar()
        role = tk.StringVar(value=ROLE_NAMES.get(u.get("role", "entrenador")))
        client = tk.StringVar(value=self.client_name(u.get("client_id")) if u.get("client_id") else "")
        active = tk.BooleanVar(value=u.get("active", True))
        self._row(frm, 0, "Usuario", ttk.Entry(frm, textvariable=name))
        # la clave no se puede mostrar: el servidor guarda solo su huella (scrypt), nunca la clave. Para pasársela a
        # alguien que se la olvidó: «Generar» una nueva, que se ve en claro y, al guardar, sale con «Copiar»
        pf = ttk.Frame(frm)
        pwd_entry = ttk.Entry(pf, textvariable=pwd, show="•")
        pwd_entry.pack(side="left", fill="x", expand=True)

        def generate() -> None:
            pwd.set(make_password())
            pwd_entry.configure(show="")
        ttk.Button(pf, text="Generar", command=generate).pack(side="left", padx=(6, 0))
        self._row(frm, 1, "Clave nueva (mín. 8)" if u.get("id") else "Clave (mín. 8)", pf)
        ttk.Label(frm, text=PASSWORD_NOTE if u.get("id") else "«Generar» da una clave segura, fácil de dictar.",
                  style="Suave.TLabel", wraplength=330, justify="left").grid(row=2, column=1, sticky="w", pady=(0, 6))
        self._row(frm, 3, "Rol", ttk.Combobox(frm, textvariable=role, values=list(ROLE_NAMES.values()), state="readonly"))
        self._row(frm, 4, "Cliente (solo rol Cliente)", ttk.Combobox(frm, textvariable=client, values=[c["name"] for c in self.clients], state="readonly"))
        ttk.Checkbutton(frm, text="Activo", variable=active).grid(row=5, column=1, sticky="w")
        def save():
            body = {"username": name.get().strip(), "password": pwd.get() or None,
                    "role": next((k for k, t in ROLE_NAMES.items() if t == role.get()), "entrenador"),
                    "client_id": next((c["id"] for c in self.clients if c["name"] == client.get()), None),
                    "active": active.get(), "known_roles": list(ROLE_NAMES)}
            if body["role"] != "cliente":
                body["client_id"] = None

            def send():
                return self.api.put(f"/api/users/{u['id']}", body) if u.get("id") else self.api.post("/api/users", body)

            def done(_):
                top.destroy()
                self.config_saved()
                if body["password"]:  # la clave nueva: la única vez que se puede ver, con «Copiar» para pasarla
                    self.user_access_dialog(body["username"], body["password"], body["role"],
                                            self.client_name(body["client_id"]) if body["client_id"] else "")
            self.bg.run(send, done, lambda e: self.mb.showerror(NOMBRE, str(e), parent=top))
        bb = ttk.Frame(frm)
        bb.grid(row=6, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(bb, text="Cancelar", command=top.destroy).pack(side="right")
        ttk.Button(bb, text="Guardar", style="Primario.TButton", command=save).pack(side="right", padx=6)


# dónde va cada tipo de zona (las zonas van sobre el PISO: se mira dónde pisa cada persona)
ZONE_HELP = {"shelf": "Góndola: el piso frente al estante, donde la gente se para a elegir (no el estante). Los gestos "
                      "(mano al bolsillo o en la ropa) avisan solo con la persona parada acá adentro: marcá el piso de "
                      "adelante de los estantes, no toda la imagen ni el lugar de los empleados.",
             "aisle": "Pasillo: por donde camina la gente (solo para saber a dónde va; no da alertas).",
             "checkout": "Caja: el piso donde el cliente paga, de su lado del mostrador.",
             "exit": "Salida: el piso junto a la puerta, del lado de adentro.",
             "restricted": "Restringida: donde un cliente no debería entrar (da alerta).",
             "entrance": "Entrada: una LÍNEA sobre el piso, de lado a lado de la puerta (dos clics, uno en cada punta). "
                         "Marcala un paso adentro: tiene que verse a la gente de los dos lados de la línea. La flecha "
                         "apunta hacia donde camina quien ENTRA.",
             "pump": "Surtidor: el lugar donde para el vehículo a cargar.",
             "shop": "Tienda: el piso de la tienda de la estación.",
             "staff": "Personal: detrás del mostrador o depósito: quien lo pisa se toma como empleado.",
             "table": "Mesa: una zona por mesa, con sus sillas y el lugar donde se para el mozo. Mide cuándo está "
                      "ocupada, cuánto se quedan y cuánto tarda en acercarse alguien a atender."}
# la casilla «Medir el tiempo de espera acá» (cualquier zona de clientes: caja, mostrador, fila; no Personal ni Surtidor)
WAIT_HELP = ("Espera: marcá el piso donde la gente hace la fila o espera. Si la zona incluye donde se atiende, el tiempo "
             "incluye la atención.")


def nearest_vertex(zones: list[dict], nx: float, ny: float, w: int, h: int, radius: float) -> tuple[int, int] | None:
    """(zona, punto) más cercano a (nx, ny) (coordenadas 0-1) si está a menos de `radius` píxeles en un lienzo de
    `w` x `h`. Si hay varios, el de la zona dibujada más arriba (la última)."""
    best, dist = None, radius
    for zi in range(len(zones) - 1, -1, -1):
        for vi, (x, y) in enumerate(zones[zi].get("polygon") or []):
            d = ((x - nx) * w) ** 2 + ((y - ny) * h) ** 2
            if d ** 0.5 <= dist:
                best, dist = (zi, vi), d ** 0.5
    return best


# ---- la entrada como una línea con flecha (26 nov, pedido del dueño: «que sea una línea, con una flecha que apunte a
# donde es la entrada, no como ahora que es una zona»). Se guarda como una zona `entrance` con "line": True y los dos
# puntos de la línea en "polygon"; la flecha sale perpendicular, hacia el lado que da el orden de los puntos
# (core.geometry.line_side): para darla vuelta se invierten
LINE_ARROW = 46  # largo de la flecha en el editor, en píxeles


def is_line(z: dict) -> bool:
    return bool(z.get("line")) and len(z.get("polygon") or []) == 2


def line_at(zones: list[dict], nx: float, ny: float, w: int, h: int, radius: float) -> int | None:
    """La línea de entrada (la de más arriba) que pasa a menos de `radius` píxeles de (nx, ny), o None."""
    from core.geometry import segment_distance
    for zi in range(len(zones) - 1, -1, -1):
        if is_line(zones[zi]):
            (ax, ay), (bx, by) = zones[zi]["polygon"]
            if segment_distance((nx * w, ny * h), (ax * w, ay * h), (bx * w, by * h)) <= radius:
                return zi
    return None


def arrow_at(zones: list[dict], nx: float, ny: float, w: int, h: int, radius: float) -> int | None:
    """La línea de entrada cuya flecha está bajo (nx, ny) (clic en la flecha = darla vuelta), o None. La parte de la
    flecha pegada a la línea no cuenta: ahí se agarra la línea para moverla."""
    from core.geometry import line_arrow, segment_distance
    for zi in range(len(zones) - 1, -1, -1):
        if is_line(zones[zi]):
            a, b = zones[zi]["polygon"]
            start, tip = line_arrow(a, b, w, h, LINE_ARROW)
            k = 14.0 / LINE_ARROW
            near = (start[0] + (tip[0] - start[0]) * k, start[1] + (tip[1] - start[1]) * k)
            if segment_distance((nx * w, ny * h), near, tip) <= radius:
                return zi
    return None


def polygon_to_line(z: dict, w: int, h: int) -> list[list[float]]:
    """Una entrada marcada como zona (las de antes), pasada a línea: cruza la zona por el medio, a lo ancho de su
    sentido, con la flecha hacia donde entraban (sin sentido, hacia abajo)."""
    from core.geometry import oriented_line
    pts = z.get("polygon") or []
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    d = z.get("direction")
    a, b = ((cx, min(ys)), (cx, max(ys))) if d in ("derecha", "izquierda") else ((min(xs), cy), (max(xs), cy))
    a, b = oriented_line(a, b, DOOR_ARROWS.get(d, (0, 1)), w, h)
    return [[round(a[0], 4), round(a[1], 4)], [round(b[0], 4), round(b[1], 4)]]


def zone_at(zones: list[dict], nx: float, ny: float) -> int | None:
    """La zona (la de más arriba) que contiene el punto, o None."""
    from core.geometry import point_in_polygon
    for zi in range(len(zones) - 1, -1, -1):
        if point_in_polygon(nx, ny, [tuple(p) for p in zones[zi].get("polygon") or []]):
            return zi
    return None


def moved_polygon(poly: list[list[float]], dx: float, dy: float) -> list[list[float]]:
    """La zona movida entera, sin salirse de la imagen."""
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    dx = min(max(dx, -min(xs)), 1.0 - max(xs))
    dy = min(max(dy, -min(ys)), 1.0 - max(ys))
    return [[round(x + dx, 4), round(y + dy, 4)] for x, y in poly]


class ZonesEditor:
    """Editor de zonas sobre la imagen de la cámara.
    - Zona nueva: «＋ Zona nueva» (o clic afuera de las zonas) y clics en el piso; doble clic para cerrarla.
    - La entrada (tipo «Entrada (conteo)») no es una zona: es una LÍNEA de lado a lado de la puerta (dos clics, o
      arrastrar de una punta a la otra) con una flecha hacia donde se entra. «↔ Dar vuelta la flecha» o un clic en la
      flecha la invierten. Las entradas marcadas como zona (las de antes) se siguen viendo y contando igual; «Pasar a
      línea» las convierte.
    - Corregir: clic en una zona para elegirla; arrastrar sus puntos o la zona entera; clic derecho en un punto lo
      borra. Nombre, tipo y «Medir el tiempo de espera acá» se cambian con «Aplicar a la elegida».
    - Desde «● En vivo» / «🎞 Clips» llega el mapa de pisadas (`footmap`, core/pisadas.py): se ve encima de la imagen (celeste =
      caminan, rojo = se paran) y «Sugerir zonas» propone zonas a partir de él (punteadas hasta guardar)."""

    W, H = 880, 495
    HANDLE = 9  # radio en píxeles para agarrar un punto

    def __init__(self, app: Oficina, cam: dict, image: np.ndarray | None = None,
                 on_saved: Callable[[dict], None] | None = None, confirm: str | None = None, footmap=None,
                 note: str | None = None):
        """`image`: dibujar sobre esa imagen (la del ajuste) en vez de bajar la última de la cámara. `on_saved`
        recibe lo guardado (zonas y reglas). `confirm`: pregunta antes de guardar (cámara que ya se analiza).
        `footmap`: el mapa de pisadas de lo analizado en la ventana de la cámara. Si `cam` trae "save_gestures" (los
        gestos que se están probando ahí) o "save_detection" (la sensibilidad y «Personas lejos»), se guardan junto con
        las zonas, como los tiempos."""
        self.app, self.cam = app, cam
        self.on_saved = on_saved
        self.confirm = confirm
        self.footmap = footmap
        tk, ttk = app.tk, app.ttk
        # (con los puntos copiados: arrastrar un punto y «Cancelar» no tiene que cambiar las zonas de la cámara)
        self.zones = [{**z, "polygon": [list(p) for p in z.get("polygon") or []]} for z in cam.get("zones") or []]
        self.rules = dict(cam.get("rules") or {})
        self.draft: list[tuple[float, float]] = []
        self.drawing = False
        self.sel: int | None = None
        self.drag: tuple | None = None
        self.base: np.ndarray | None = None  # la imagen sin el mapa
        self.top, frm = app._dialog(f"Zonas · {cam['name']}", 300)
        self.top.resizable(True, True)
        left = ttk.Frame(frm)
        left.grid(row=0, column=0, sticky="n")
        self.canvas = tk.Canvas(left, width=self.W, height=self.H, bg="#111", highlightthickness=0, cursor="crosshair")
        self.canvas.pack()
        # (con el ancho de la imagen: un aviso largo, como «Todavía no hay imagen…», ensanchaba la ventana más que una
        # pantalla de 1366 y los botones de la derecha quedaban afuera)
        shot = ttk.Frame(left)
        shot.pack(anchor="w", fill="x", pady=(4, 0))
        # (sin emoji: en Windows, Tk muestra un cuadradito en vez de los que no son del plano básico, como 🎞)
        self.snap_btn = ttk.Button(shot, text="Tomar foto del vivo", command=self.snapshot)
        self.snap_btn.pack(side="left", anchor="n")
        self.info = ttk.Label(shot, text="Cargando la imagen de la cámara…", foreground="#666",
                              wraplength=self.W - 170, justify="left")
        self.info.pack(side="left", anchor="w", padx=(8, 0))
        self._snapping = False
        ttk.Label(left, text="Cómo se marca:  1) elegí el tipo y un nombre   2) «＋ Zona nueva» y clics sobre el piso, "
                             "punto por punto   3) doble clic para cerrarla   4) «Guardar zonas».   La entrada es una "
                             "línea: dos clics, uno en cada punta de la puerta; la flecha apunta hacia donde se entra.   "
                             "Corregir: clic en la zona y arrastrá sus puntos o la zona entera; clic derecho en un punto "
                             "lo borra.",
                  foreground="#666", wraplength=self.W, justify="left").pack(anchor="w")
        # (debajo de la imagen, donde sobra lugar: en la columna de la derecha, con una zona de espera elegida, la
        # ventana pasaba los 768 de alto y «Guardar zonas» quedaba debajo de la barra de tareas)
        ttk.Label(left, text="Al guardar, la cámara cuenta cuántas personas entran a cada zona y, en las de espera, "
                             "cuánto esperan: se ve en la pestaña «En vivo» (con «Ver con la IA de esta PC») y, si se "
                             "analiza, en las métricas.", style="Suave.TLabel",
                  wraplength=self.W, justify="left").pack(anchor="w", pady=(6, 0))
        right = ttk.Frame(frm, padding=(12, 0, 0, 0))
        right.grid(row=0, column=1, sticky="n")
        self.zname = tk.StringVar()
        self.ztype = tk.StringVar(value=ZONE_NAMES["shelf"])
        ttk.Label(right, text="Zona", style="Subtitulo.TLabel").pack(anchor="w")
        row = ttk.Frame(right)
        row.pack(anchor="w", fill="x")
        ttk.Label(row, text="Nombre", width=8).pack(side="left")
        ttk.Entry(row, textvariable=self.zname, width=24).pack(side="left")
        row = ttk.Frame(right)
        row.pack(anchor="w", fill="x", pady=(2, 0))
        ttk.Label(row, text="Tipo", width=8).pack(side="left")
        tbox = ttk.Combobox(row, textvariable=self.ztype, values=list(ZONE_NAMES.values()), state="readonly", width=22)
        tbox.pack(side="left")
        tbox.bind("<<ComboboxSelected>>", lambda _e: self._show_help())
        row = ttk.Frame(right)
        row.pack(anchor="w", fill="x", pady=(2, 0))
        # la entrada (una línea con flecha): dar vuelta la flecha de la elegida y, para las entradas de antes
        # (marcadas como zona), pasarlas a línea
        self.flipbtn = ttk.Button(row, text="↔ Dar vuelta la flecha", command=self.flip_line, state="disabled")
        self.flipbtn.pack(side="left")
        self.tolinebtn = ttk.Button(row, text="Pasar a línea", command=self.to_line, state="disabled")
        self.tolinebtn.pack(side="left", padx=4)
        # tiempo de espera de los clientes en esta zona (métricas, no da alertas): un renglón aparte, así el editor sigue
        # entrando en 1366 de ancho
        self.zwait = tk.BooleanVar(value=False)
        row = ttk.Frame(right)
        row.pack(anchor="w", fill="x", pady=(2, 0))
        self.waitcb = ttk.Checkbutton(row, text="Medir el tiempo de espera acá", variable=self.zwait,
                                      command=self._show_help)
        self.waitcb.pack(side="left")
        self.help = ttk.Label(right, text="", foreground="#666", wraplength=300, justify="left")
        self.help.pack(anchor="w", pady=(2, 0))
        bz = ttk.Frame(right)
        bz.pack(anchor="w", pady=(4, 0))
        ttk.Button(bz, text="＋ Zona nueva", command=self.new_zone).pack(side="left")
        ttk.Button(bz, text="Cerrar zona", command=self.close_zone).pack(side="left", padx=4)
        ttk.Button(bz, text="Deshacer punto", command=self.undo).pack(side="left")
        ttk.Button(right, text="Aplicar a la elegida (nombre, tipo y espera)",
                   command=self.apply_selected).pack(anchor="w", pady=(4, 0))
        ttk.Label(right, text="Zonas", style="Subtitulo.TLabel").pack(anchor="w", pady=(8, 0))
        self.zlist = tk.Listbox(right, height=6, width=42, exportselection=False)
        self.zlist.pack(anchor="w")
        self.zlist.bind("<<ListboxSelect>>", lambda _e: self.select(self.zlist.curselection()[0]
                                                                     if self.zlist.curselection() else None))
        ttk.Button(right, text="Borrar zona elegida", command=self.delete_zone).pack(anchor="w", pady=(4, 0))
        self.show_feet = tk.BooleanVar(value=footmap is not None and footmap.persons > 0)
        if footmap is not None:
            fr = ttk.Frame(right)
            fr.pack(anchor="w", pady=(6, 0), fill="x")
            ttk.Checkbutton(fr, text="Mapa de pisadas", variable=self.show_feet, command=self.draw).pack(side="left")
            ttk.Button(fr, text="Sugerir zonas", command=self.suggest_zones).pack(side="left", padx=6)
            # (con corte de renglón: sin él, este texto hacía la ventana más ancha que una pantalla de 1366)
            ttk.Label(right, text=f"{footmap.persons} personas en {fmt_dur(footmap.seconds)} de video · celeste: "
                                  "caminan · rojo: se paran", foreground="#666", wraplength=320,
                      justify="left").pack(anchor="w")
        bb = ttk.Frame(right)
        bb.pack(anchor="e", pady=(10, 0), fill="x")
        ttk.Button(bb, text="Cancelar", command=self.top.destroy).pack(side="right")
        ttk.Button(bb, text="Guardar zonas", style="Primario.TButton", command=self.save).pack(side="right", padx=6)
        self.photo = None
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<Motion>", self.hover)
        self._press_at: tuple[int, int] | None = None  # dónde se apretó el primer punto de una línea (para arrastrarla)
        self.canvas.bind("<Double-Button-1>", lambda e: self.close_zone())
        self.canvas.bind(estilo.RIGHT_CLICK, self.right_click)
        self._show_help()
        self.refresh_list()
        if image is not None:
            self.base = cv2.resize(image, (self.W, self.H), interpolation=cv2.INTER_AREA)
            self.info.configure(text=note or "Imagen del ajuste (lo que se está analizando)")
            self.draw()
        else:
            self.draw()
            self.load_image()

    # ---------- imagen ----------
    def load_image(self) -> None:
        if not self.cam.get("has_preview"):  # nadie la abrió todavía: una foto del vivo, sola
            return self.snapshot(auto=True)

        def done(data):
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None or not self._alive():  # (o cerraron el editor antes de que llegara la imagen)
                return
            self.base = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)
            self.info.configure(text=f"Imagen de {fmt_date(self.cam.get('preview_at'))}")
            self.draw()
        self.app.bg.run(lambda: self.app.api.download(f"/api/cameras/{self.cam['id']}/preview"), done,
                        lambda e: self.info.configure(text=f"No se pudo bajar la imagen: {e}"))

    def _alive(self) -> bool:
        try:
            return bool(self.top.winfo_exists())
        except self.app.tk.TclError:
            return False

    def snapshot(self, auto: bool = False) -> None:
        """«Tomar foto del vivo»: una imagen de ahora para dibujar encima (la guardada puede ser vieja, de noche, o no
        haber ninguna). Si la cámara se está mirando en «En vivo», el cuadro de ahí (sin pedirle otra transmisión al
        grabador); si no, se abre su video unos segundos desde esta PC, como «Nombres e imágenes». Queda como la imagen
        de la cámara: la próxima vez ya está, y se ve en la lista y en la web. `auto`: al abrir, sin imagen guardada (si
        no se puede, sirve un cuadro de un clip suyo subido en esta PC)."""
        if self._snapping:
            return
        agent = self.app.agent_of() if self.app.agent_of else None
        if agent is None:
            self.info.configure(text="La app todavía está arrancando: probá «Tomar foto del vivo» en unos segundos. "
                                     "Podés dibujar igual sobre el negro.")
            return
        self._snapping = True
        self.snap_btn.configure(state="disabled")
        self.info.configure(text="Tomando una foto del vivo de la cámara (puede tardar unos segundos)…")
        cid = self.cam["id"]

        def take():
            from .nombres import snap
            # (identidad reservada: la foto vuelve con las caras ya tapadas y se guarda marcada así)
            frame, private = snap(agent, cid)
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            saved = False
            if ok:
                try:
                    agent.client.preview(cid, jpg.tobytes(), **({"faces": True} if private else {}))
                    saved = True
                except Exception as exc:  # noqa: BLE001 - la foto sirve igual para dibujar
                    log.warning("Zonas: no se pudo guardar la foto como imagen de la cámara %s (%s)", cid, exc)
            return frame, saved

        def done(res):
            self._snapping = False
            if not self._alive():
                return
            frame, saved = res
            self.snap_btn.configure(state="normal")
            if saved:  # (la lista de cámaras y la próxima vez que se abra el editor)
                self.cam["has_preview"] = True
            self.base = cv2.resize(frame, (self.W, self.H), interpolation=cv2.INTER_AREA)
            self.info.configure(text=f"Foto del vivo de las {datetime.now():%H:%M}"
                                     + ("" if saved else " (no se pudo guardar como imagen de la cámara)"))
            self.draw()

        def fail(exc):
            self._snapping = False
            if not self._alive():
                return
            self.snap_btn.configure(state="normal")
            why = str(exc)[:220]
            frame = self.app._clip_frame(self.cam) if auto and self.base is None else None
            if frame is not None:
                self.base = cv2.resize(frame, (self.W, self.H), interpolation=cv2.INTER_AREA)
                self.info.configure(text=f"Imagen de un clip de esta cámara (el vivo no abrió: {why})")
                return self.draw()
            self.info.configure(text=f"No se pudo tomar la foto: {why}. Probá de nuevo o abrila en la pestaña «En "
                                     "vivo»; podés dibujar igual sobre el negro.")
        self.app.bg.run(take, done, fail)

    # ---------- mouse ----------
    def _pos(self, ev) -> tuple[float, float]:
        return min(max(ev.x / self.W, 0.0), 1.0), min(max(ev.y / self.H, 0.0), 1.0)

    def _line_mode(self) -> bool:
        """Lo que se está por marcar es la entrada: una línea de dos puntos (no una zona)."""
        return self._type() == "entrance"

    def press(self, ev) -> None:
        nx, ny = self._pos(ev)
        if self.drawing:
            self.draft.append((nx, ny))
            if self._line_mode():
                if len(self.draft) >= 2:
                    return self.close_line()
                self._press_at = (ev.x, ev.y)
            return self.draw()
        hit = nearest_vertex(self.zones, nx, ny, self.W, self.H, self.HANDLE)
        if hit is not None:
            self.select(hit[0])
            self.drag = ("punto", hit[0], hit[1])
            return
        ai = arrow_at(self.zones, nx, ny, self.W, self.H, self.HANDLE)
        if ai is not None:  # clic en la flecha de una entrada: darla vuelta
            self.select(ai)
            return self.flip_line()
        zi = line_at(self.zones, nx, ny, self.W, self.H, self.HANDLE)  # (antes que las zonas: va dibujada encima)
        if zi is None:
            zi = zone_at(self.zones, nx, ny)
        if zi is not None:
            self.select(zi)
            self.drag = ("zona", zi, nx, ny, [list(p) for p in self.zones[zi]["polygon"]])
            return
        self.select(None)  # afuera de las zonas: empieza una zona nueva
        self.drawing, self.draft = True, [(nx, ny)]
        self._press_at = (ev.x, ev.y) if self._line_mode() else None
        if self._line_mode():
            self.info.configure(text="Entrada: ahora hacé clic en la otra punta de la puerta (o arrastrá hasta ahí).")
        self.draw()

    def hover(self, ev) -> None:
        """Marcando la entrada, con una punta ya puesta: la línea y su flecha siguen al mouse."""
        if self.drawing and self._line_mode() and len(self.draft) == 1:
            self._band(self._pos(ev))

    def release(self, ev) -> None:
        self.drag = None
        at, self._press_at = self._press_at, None
        if (at is not None and self.drawing and self._line_mode() and len(self.draft) == 1
                and abs(ev.x - at[0]) + abs(ev.y - at[1]) > 16):  # se arrastró de una punta a la otra
            self.draft.append(self._pos(ev))
            self.close_line()

    def _band(self, to: tuple[float, float]) -> None:
        """La línea que se está marcando, de la primera punta a `to`, con la flecha como quedaría."""
        from core.geometry import line_arrow, oriented_line
        c = self.canvas
        c.delete("band")
        a, b = oriented_line(self.draft[0], to, w=self.W, h=self.H)
        if abs(a[0] - b[0]) * self.W + abs(a[1] - b[1]) * self.H < 6:
            return
        col = ZONE_COLORS["entrance"]
        c.create_line(a[0] * self.W, a[1] * self.H, b[0] * self.W, b[1] * self.H, fill=col, width=3, dash=(6, 4),
                      tags="band")
        start, tip = line_arrow(a, b, self.W, self.H, LINE_ARROW)
        c.create_line(*start, *tip, fill="#fff", width=3, arrow="last", arrowshape=(14, 16, 6), tags="band")

    def motion(self, ev) -> None:
        if self.drag is None:
            return self.hover(ev)
        nx, ny = self._pos(ev)
        if self.drag[0] == "punto":
            _, zi, vi = self.drag
            self.zones[zi]["polygon"][vi] = [round(snap_edge(nx), 4), round(snap_edge(ny), 4)]
        else:
            _, zi, x0, y0, poly = self.drag
            self.zones[zi]["polygon"] = moved_polygon(poly, nx - x0, ny - y0)
        self.draw()

    def right_click(self, ev) -> None:
        nx, ny = self._pos(ev)
        hit = nearest_vertex(self.zones, nx, ny, self.W, self.H, self.HANDLE)
        if hit is None:
            return
        zi, vi = hit
        if is_line(self.zones[zi]):
            return self.app.mb.showinfo(NOMBRE, "La línea de entrada tiene dos puntas: se arrastran (para sacarla: "
                                                "«Borrar zona elegida»).", parent=self.top)
        if len(self.zones[zi]["polygon"]) <= 3:
            return self.app.mb.showinfo(NOMBRE, "Una zona necesita al menos 3 puntos (para sacarla: «Borrar zona "
                                                "elegida»).", parent=self.top)
        del self.zones[zi]["polygon"][vi]
        self.select(zi)

    # ---------- zonas ----------
    def _type(self) -> str:
        return next((k for k, t in ZONE_NAMES.items() if t == self.ztype.get()), "shelf")

    def _sel_zone(self) -> dict | None:
        return self.zones[self.sel] if self.sel is not None and self.sel < len(self.zones) else None

    def _old_door(self) -> bool:
        """La elegida es una entrada marcada como zona (las de antes de la línea)."""
        z = self._sel_zone()
        return z is not None and z.get("type") == "entrance" and not is_line(z)

    def _no_wait(self) -> bool:
        """En lo que se está marcando o editando no se mide espera: Personal, Surtidor, Mesa y la línea de entrada
        (no es un lugar donde alguien esté)."""
        return self._type() in NO_WAIT_TYPES or (self._line_mode() and not self._old_door())

    def _wait(self) -> bool:
        """«Medir el tiempo de espera acá» tildada y el tipo lo permite (no en Personal, Surtidor ni la entrada)."""
        return bool(self.zwait.get()) and not self._no_wait()

    def _show_help(self) -> None:
        """Ayuda del tipo elegido (y de la espera, si está tildada). La entrada se marca como una línea: los botones de
        la flecha son para la línea elegida, y «Pasar a línea» para una entrada de las de antes (una zona)."""
        no_wait = self._no_wait()
        if no_wait:
            self.zwait.set(False)
        z = self._sel_zone()
        old = ("\nEsta entrada está marcada como una zona (como se hacía antes): sigue contando igual. «Pasar a línea» "
               "la deja como las nuevas.") if self._old_door() and self._type() == "entrance" else ""
        self.help.configure(text=ZONE_HELP.get(self._type(), "") + old + (f"\n{WAIT_HELP}" if self._wait() else ""))
        self.flipbtn.configure(state="normal" if z is not None and is_line(z) else "disabled")
        self.tolinebtn.configure(state="normal" if self._old_door() else "disabled")
        self.waitcb.configure(state="disabled" if no_wait else "normal")
        if self.drawing and self._line_mode() and len(self.draft) > 1:
            # se cambió el tipo a «Entrada» con varios puntos de una zona ya puestos: la línea se empieza de nuevo
            self.draft = []
            self.info.configure(text="Entrada: clic en una punta de la puerta y clic en la otra.")
            self.draw()

    def new_zone(self) -> None:
        self.select(None)
        self.drawing, self.draft = True, []
        self.info.configure(text="Entrada: clic en una punta de la puerta y clic en la otra (un paso adentro, sobre el "
                                 "piso)." if self._line_mode() else
                                 "Zona nueva: clics en el piso para marcar los puntos; doble clic para cerrarla.")

    def undo(self) -> None:
        if self.draft:
            self.draft.pop()
            self.draw()

    def close_line(self) -> None:
        """Las dos puntas de la entrada ya están: queda la línea, con la flecha hacia abajo de la imagen (hacia la
        cámara, lo más común); si se entra para el otro lado, se da vuelta."""
        from core.geometry import oriented_line
        a, b = self.draft[0], self.draft[-1]
        if abs(a[0] - b[0]) * self.W + abs(a[1] - b[1]) * self.H < 24:  # un clic doble, no una línea
            self.draft = [a]
            self.info.configure(text="La línea quedó muy corta: hacé clic en la otra punta de la puerta.")
            return self.draw()
        name = self.zname.get().strip() or default_zone_name("entrance", self.zones)
        if any(z["name"] == name for z in self.zones):
            self.draft = [a]
            self.draw()
            return self.app.mb.showinfo(NOMBRE, "Ya hay una zona con ese nombre.", parent=self.top)
        a, b = oriented_line(a, b, w=self.W, h=self.H)
        self.zones.append({"name": name, "type": "entrance", "line": True,
                           "polygon": [[round(snap_edge(x), 4), round(snap_edge(y), 4)] for x, y in (a, b)]})
        self.drawing, self.draft = False, []
        self.zname.set("")
        self.select(len(self.zones) - 1)
        self.info.configure(text="Entrada marcada. La flecha tiene que apuntar hacia ADENTRO (hacia donde camina quien "
                                 "entra): si quedó al revés, «↔ Dar vuelta la flecha» o un clic en la flecha.")

    def flip_line(self) -> None:
        """«↔ Dar vuelta la flecha» (o un clic en la flecha): los que cruzan para el otro lado pasan a ser los que
        entran."""
        z = self._sel_zone()
        if z is None or not is_line(z):
            return self.app.mb.showinfo(NOMBRE, "Elegí la línea de entrada (un clic sobre ella o en la lista).",
                                        parent=self.top)
        z["polygon"] = [list(z["polygon"][1]), list(z["polygon"][0])]
        self.select(self.sel)
        self.info.configure(text="Flecha dada vuelta: entra quien cruza la línea hacia donde apunta la flecha; el que "
                                 "la cruza al revés, sale.")

    def to_line(self) -> None:
        """«Pasar a línea»: una entrada marcada como zona (las de antes) queda como una línea que la cruza por el
        medio, con la flecha hacia donde entraban."""
        z = self._sel_zone()
        if not self._old_door():
            return self.app.mb.showinfo(NOMBRE, "Elegí una entrada marcada como zona (las de antes).", parent=self.top)
        z["polygon"] = polygon_to_line(z, self.W, self.H)
        z["line"] = True
        z.pop("direction", None)
        z.pop("wait", None)
        self.select(self.sel)
        self.info.configure(text="Quedó como una línea. Llevá las puntas a los dos lados de la puerta (un paso "
                                 "adentro, sobre el piso) y revisá que la flecha apunte hacia donde se entra.")

    def close_zone(self) -> None:
        if self.drawing and self._line_mode():  # la entrada se cierra sola con el segundo clic
            if len(self.draft) >= 2:
                return self.close_line()
            return self.info.configure(text="Entrada: falta el clic en la otra punta de la puerta.")
        pts = list(dict.fromkeys(self.draft))
        if len(pts) < 3:
            if self.drawing:
                self.app.mb.showinfo(NOMBRE, "Una zona necesita al menos 3 puntos.", parent=self.top)
            return
        ztype = self._type()
        name = self.zname.get().strip() or default_zone_name(ztype, self.zones)
        if any(z["name"] == name for z in self.zones):
            return self.app.mb.showinfo(NOMBRE, "Ya hay una zona con ese nombre.", parent=self.top)
        zone = {"name": name, "type": ztype, "polygon": [[snap_edge(x), snap_edge(y)] for x, y in pts]}
        if self._wait():
            zone["wait"] = True
        self.zones.append(zone)
        self.drawing, self.draft = False, []
        self.zname.set("")
        self.select(len(self.zones) - 1)

    def select(self, zi: int | None) -> None:
        self.sel = zi
        self.refresh_list()
        if zi is not None:
            z = self.zones[zi]
            self.zname.set(z["name"])
            self.ztype.set(ZONE_NAMES.get(z["type"], z["type"]))
            self.zwait.set(bool(z.get("wait")))
        self._show_help()  # (también sin ninguna elegida: los botones de la flecha se apagan)
        self.draw()

    def apply_selected(self) -> None:
        """Nombre, tipo y espera de los campos de arriba a la zona elegida (por ejemplo, a una sugerida)."""
        if self.sel is None:
            return self.app.mb.showinfo(NOMBRE, "Elegí una zona: clic sobre ella o en la lista.", parent=self.top)
        z = self.zones[self.sel]
        name = self.zname.get().strip() or z["name"]
        if any(o["name"] == name for i, o in enumerate(self.zones) if i != self.sel):
            return self.app.mb.showinfo(NOMBRE, "Ya hay otra zona con ese nombre.", parent=self.top)
        if is_line(z) and self._type() != "entrance":
            return self.app.mb.showinfo(NOMBRE, "Una línea solo puede ser la entrada. Para marcar otra cosa ahí, "
                                                "borrala y dibujá la zona con «＋ Zona nueva».", parent=self.top)
        if not is_line(z) and self._type() == "entrance" and z["type"] != "entrance":
            return self.app.mb.showinfo(NOMBRE, "La entrada se marca como una línea, no como una zona: borrá esta zona, "
                                                "elegí el tipo «Entrada (conteo)» y hacé dos clics, uno en cada punta "
                                                "de la puerta.", parent=self.top)
        z["name"], z["type"] = name, self._type()
        if z["type"] != "entrance":
            z.pop("direction", None)  # (una entrada de las de antes conserva su sentido)
        if self._wait():
            z["wait"] = True
        else:
            z.pop("wait", None)  # (sin la clave: una zona sin espera queda como siempre)
        z.pop("sugerida", None)
        self.select(self.sel)

    def set_direction(self) -> None:  # (lo usa el código viejo: ahora va con «Aplicar a la elegida»)
        self.apply_selected()

    def delete_zone(self) -> None:
        sel = self.zlist.curselection()
        zi = sel[0] if sel else self.sel
        if zi is not None:
            del self.zones[zi]
            self.select(None)

    def suggest_zones(self) -> None:
        from core.pisadas import suggest
        if self.footmap is None or self.footmap.persons == 0:
            return self.app.mb.showinfo(NOMBRE, "No hay pisadas: analizá primero un rato de video con "
                                                "gente (mejor 15 a 30 minutos).", parent=self.top)
        new = suggest(self.footmap, existing=self.zones)
        if not new:
            return self.app.mb.showinfo(NOMBRE, "No encontré zonas nuevas para sugerir con lo analizado (o ya están "
                                                "marcadas). Con más video hay más datos.", parent=self.top)
        names = {z["name"] for z in self.zones}
        for z in new:
            base, k = z["name"], 2
            while z["name"] in names:
                z["name"], k = f"{base} ({k})", k + 1
            names.add(z["name"])
            self.zones.append({**{k2: v for k2, v in z.items() if k2 != "why"}, "sugerida": True})
        self.show_feet.set(True)
        self.select(None)
        self.app.mb.showinfo(NOMBRE, "Agregué estas zonas (punteadas):\n\n" + "\n".join(
            f"• {z['name']}: {z['why']}" for z in new) + "\n\nElegí cada una para ponerle nombre y tipo (por ejemplo "
            "«Parada» → Góndola o Caja) con «Aplicar…», corregí los puntos y borrá las que no sirvan. Nada se guarda "
            "hasta «Guardar».", parent=self.top)

    def refresh_list(self) -> None:
        self.zlist.delete(0, "end")
        for z in self.zones:
            door = f"  {DOOR_NAMES[z['direction']][-1]}" if z.get("direction") in DOOR_ARROWS else ""
            sug = "  (sugerida)" if z.get("sugerida") else ""
            wait = " · espera" if z.get("wait") else ""
            kind = "Entrada (línea con flecha)" if is_line(z) else ZONE_NAMES.get(z["type"], z["type"])
            self.zlist.insert("end", f"{z['name']}  ·  {kind}{door}{wait}{sug}")
        if self.sel is not None and self.sel < len(self.zones):
            self.zlist.selection_set(self.sel)

    # ---------- dibujo ----------
    def draw(self) -> None:
        c = self.canvas
        c.delete("all")
        if self.base is not None:
            img = self.base
            if self.footmap is not None and self.show_feet.get() and self.footmap.persons:
                from core.pisadas import overlay
                img = overlay(img, self.footmap)
            self.photo = ppm_photo(self.app.tk, img, self.W, self.H)
            c.create_image(0, 0, image=self.photo, anchor="nw")
        for zi, z in enumerate(self.zones):
            col = ZONE_COLORS.get(z["type"], "#fff")
            pts = [v for x, y in z["polygon"] for v in (x * self.W, y * self.H)]
            chosen = zi == self.sel
            if is_line(z):  # la entrada: una línea con la flecha hacia donde se entra
                self._draw_line(z, col, chosen)
                continue
            if len(pts) < 6:
                continue  # (algo que no es una zona ni una línea: no se dibuja)
            c.create_polygon(*pts, outline=col, fill=col, stipple="gray12" if z.get("sugerida") else "gray25",
                             width=3 if chosen else 2, dash=(6, 4) if z.get("sugerida") else None)
            c.create_text(pts[0] + 4, pts[1] + 4, text=z["name"] + (" · espera" if z.get("wait") else ""), fill=col,
                          anchor="nw", font=("Segoe UI", 10, "bold"))
            if z.get("direction") in DOOR_ARROWS:  # flecha: hacia dónde entran
                cx = sum(x for x, _ in z["polygon"]) / len(z["polygon"]) * self.W
                cy = sum(y for _, y in z["polygon"]) / len(z["polygon"]) * self.H
                dx, dy = DOOR_ARROWS[z["direction"]]
                c.create_line(cx - dx * 30, cy - dy * 30, cx + dx * 30, cy + dy * 30, fill="#fff", width=4, arrow="last",
                              arrowshape=(14, 16, 6))
            if chosen:  # puntos para arrastrar
                for x, y in z["polygon"]:
                    c.create_rectangle(x * self.W - 5, y * self.H - 5, x * self.W + 5, y * self.H + 5, fill="#fff",
                                       outline=col, width=2)
        if self.draft:
            col = ZONE_COLORS.get(self._type(), "#fff")
            pts = [v for x, y in self.draft for v in (x * self.W, y * self.H)]
            if len(self.draft) > 1:
                c.create_line(*pts, fill=col, width=2)
            for x, y in self.draft:
                c.create_oval(x * self.W - 4, y * self.H - 4, x * self.W + 4, y * self.H + 4, fill=col, outline="")

    def _draw_line(self, z: dict, col: str, chosen: bool) -> None:
        """Una entrada: la línea (con borde negro, para que se vea sobre un piso claro), la flecha blanca hacia donde
        se entra con la palabra «entran» en la punta, el nombre y, si está elegida, sus dos puntas para arrastrar."""
        from core.geometry import line_arrow
        c = self.canvas
        (ax, ay), (bx, by) = z["polygon"]
        pa, pb = (ax * self.W, ay * self.H), (bx * self.W, by * self.H)
        dash = (6, 4) if z.get("sugerida") else None
        c.create_line(*pa, *pb, fill="#000", width=8 if chosen else 6)
        c.create_line(*pa, *pb, fill=col, width=5 if chosen else 3, dash=dash)
        start, tip = line_arrow((ax, ay), (bx, by), self.W, self.H, LINE_ARROW)
        c.create_line(*start, *tip, fill="#000", width=7, arrow="last", arrowshape=(16, 18, 7))
        c.create_line(*start, *tip, fill="#fff", width=4, arrow="last", arrowshape=(14, 16, 6))
        ux, uy = (tip[0] - start[0]) / LINE_ARROW, (tip[1] - start[1]) / LINE_ARROW
        tx = min(max(tip[0] + ux * 26, 30), self.W - 30)
        ty = min(max(tip[1] + uy * 14, 10), self.H - 10)
        for dx, dy, fill in ((1, 1, "#000"), (0, 0, "#fff")):
            c.create_text(tx + dx, ty + dy, text="entran", fill=fill, font=("Segoe UI", 10, "bold"))
        nx, ny = min(pa[0], pb[0]) + 8, min(pa[1], pb[1]) - 24  # el nombre, arriba de la línea
        if ny < 2:
            ny = max(pa[1], pb[1]) + 8
        for dx, dy, fill in ((1, 1, "#000"), (0, 0, col)):
            c.create_text(nx + dx, ny + dy, text=z["name"], fill=fill, anchor="nw", font=("Segoe UI", 10, "bold"))
        if chosen:  # las dos puntas, para arrastrar
            for x, y in (pa, pb):
                c.create_rectangle(x - 5, y - 5, x + 5, y + 5, fill="#fff", outline=col, width=2)

    def save(self) -> None:
        rules = dict(self.rules)  # los tiempos los manda la ventana de la cámara (los que se están probando ahí)
        if self.drawing and len(self.draft) >= 3 and not self.app.mb.askyesno(
                NOMBRE, "Hay una zona sin cerrar: se descarta. ¿Guardar igual?", parent=self.top):
            return
        if self.confirm and not self.app.mb.askyesno(NOMBRE, self.confirm, parent=self.top):
            return
        zones = [{k: v for k, v in z.items() if k != "sugerida"} for z in self.zones]
        overlap = overlapping_waits(zones)
        if overlap and not self.app.mb.askyesno(
                NOMBRE, f"Las zonas «{overlap[0]}» y «{overlap[1]}» miden la espera y se pisan: un cliente que espera "
                        "en la parte común cuenta en las dos (y el total de esperas sale de más). Conviene que una sola "
                        "mida la espera. ¿Guardar igual?", parent=self.top):
            return
        # los nombres salen en el reporte del cliente (19 dic: «una góndola que se llama «gonzalo»», «góndola_1»
        # marcada como caja): se avisa al guardar; con esos nombres el reporte no se puede mandar
        odd = zone_name_notes(zones)
        if odd and not self.app.mb.askyesno(
                NOMBRE, "Estos nombres de zona salen en el reporte del cliente y así no se le puede mandar:\n\n"
                        + "\n".join(f"• {line}" for line in odd[:8]) + ("\n• …" if len(odd) > 8 else "")
                        + "\n\nPara cambiarlos: elegí la zona, escribí el nombre (por ejemplo «Góndola lácteos», "
                          "«Caja 1», «Surtidor 2») y tocá «Aplicar…».\n\n¿Guardar igual, así?", default="no",
                parent=self.top):
            return
        body = {"zones": zones, "rules": rules}
        if self.cam.get("save_gestures") is not None:  # aparte de las reglas (nunca dentro de `rules`)
            body["gestures"] = self.cam["save_gestures"]
        if self.cam.get("save_detection") is not None:  # la detección que se probaba en la ventana de la cámara
            body["detection"] = self.cam["save_detection"]

        def done(_):
            self.top.destroy()
            self.app.config_saved()
            self.app.zones_changed(self.cam["id"], body, source=self.on_saved)
            self.app.v.log_handler.q.put_nowait(f"{datetime.now():%H:%M:%S}  Zonas de «{self.cam['name']}» guardadas: "
                                                 "rigen en segundos (también en «En vivo», sin reabrir la cámara)")
            if self.on_saved:
                self.on_saved(body)
            else:
                # las zonas quedan contando en «En vivo» (con «Ver con la IA») y en las máquinas; lo que sigue, si la
                # cámara todavía no se analiza, es empezar a analizarla: se ofrece acá mismo
                self.app.zones_done(self.cam, zones)
        self.app.bg.run(lambda: self.app.api.put(f"/api/cameras/{self.cam['id']}/analysis", body), done,
                        lambda e: self.app.mb.showerror(NOMBRE, str(e), parent=self.top))


class TuneWindow:
    """La cámara probada con la IA de esta PC, en dos modos (pedido del dueño, 2 nov: «dividilo en dos, uno es ver en
    vivo y otro con clips… que quede claro cómo funciona»; antes «Configurar…» / «Ajustar»):
    - «● En vivo»: lo que pasa ahora en la cámara, analizado igual que en las máquinas (personas, zonas, cuántas entran a
      cada una, las alertas que daría). «⚑ Marcar hurto» guarda el pedazo que se está viendo como clip de la cámara.
    - «🎞 Clips»: videos de la cámara (un hurto o un rato normal, diciendo qué pasó) que se analizan igual; al terminar
      dice si dio alerta y por qué, y ofrece mandarlo al entrenamiento.
    En los dos: «✎ Marcar zonas» arriba (al guardar, se recuenta todo y la tabla «Personas por zona» y la imagen muestran
    cuántas personas entraron a cada zona, con las mismas reglas que las métricas de las máquinas), alertas de prueba que
    no salen de la app (se etiquetan con 1-4 y se mandan al entrenamiento), tiempos y gestos que se prueban al instante y
    «✔ Aprobar y analizar», que la pasa a una máquina de análisis. Los gestos de ocultamiento se guardan aparte de las
    reglas (`gestures`, nunca dentro de `rules`). El motor está en agent/ajuste.py (`Tuner`)."""

    W, H = 640, 360  # el tamaño en que se guardan los cuadros: entra en una pantalla de 1366x768
    TIMES = (("shelf_dwell_seconds", "Góndola «tomó algo»", 3),
             ("checkout_min_seconds", "Caja «pagó»", 1),
             ("restricted_min_seconds", "Restringida", 1))
    SHORT_GESTURES = {"mano_bolsillo": "Mano al bolsillo", "mano_ropa": "Mano en la ropa"}
    # gestos (core/gestos.py) y la clave de sus segundos en GestureConfig
    GESTURES = (("mano_bolsillo", "pocket_seconds"), ("mano_ropa", "clothes_seconds"))  # (sin «mano en la bolsa»)

    def __init__(self, app: Oficina, cam: dict, clips: list | None = None, mode: str = "vivo"):
        """`mode`: «vivo» o «clips». `clips`: videos de la biblioteca a analizar al abrir (recién subidos), en modo
        clips; al terminar se dice si dieron alerta y por qué."""
        self.app, self.cam = app, cam
        self.mode = "clips" if clips else (mode if mode in ("vivo", "clips") else "vivo")
        self.live_marks: list[tuple[int, float]] = []  # hurtos marcados en vivo (video, segundo): etiquetan alertas
        self._reload = False  # se guardaron zonas antes de terminar de preparar la ventana
        tk, ttk = app.tk, app.ttk
        self.agent = app.agent_of() if app.agent_of else None
        self.clips = clips
        self._verdict_for = None  # el análisis del que ya se mostró el resultado
        self.tuner = None
        self.info: dict | None = None  # lo que da /api/agent/tune
        self.detector = None
        self.analysis: dict = {}  # zonas y reglas con las que se analiza (con los tiempos que se están probando)
        self.index: int | None = None  # cuadro que se muestra (None = el último)
        self.playing = False
        self._play_f = 0.0
        self._last_tick = time.monotonic()
        self._shown: tuple | None = None
        self._alerts_key: tuple | None = None
        self._alert_rows: list = []
        self._stats_at = 0.0
        self._setting_scale = False
        self._tested = False  # tiempos o gestos probados («Probar estos tiempos») sin guardar
        self._saved_view: tuple | None = None  # cómo quedaron las casillas al cargar o guardar (para `dirty`)
        self._filling = False  # se están llenando las casillas desde lo guardado (no es un cambio del usuario)
        self._gestures_unreadable = False  # los gestos guardados no se entendieron: no se tocan al guardar
        self._eff_gestures: dict | None = None  # los gestos que rigen (guardados), no los que se están probando
        self._note = ""  # lo que se acaba de cambiar (p. ej. «se vuelve a analizar mirando la postura»): `_show_warn`
        self._note_until = 0.0  # en vivo, hasta cuándo se muestra la nota
        self._warn_text = ""  # el aviso fijo («⚠ ya se analiza en las máquinas…»)
        self._warn_shown: str | None = None
        self._type_gestures: list | None = None  # los gestos del tipo de cámara (si no se eligieron a mano)
        # detección de personas (sensibilidad y «Personas lejos»): la guardada, la que se está analizando acá y el
        # aviso pendiente para aplicarla cuando se termine de tocar
        self._saved_det = DetectionConfig()
        self._det_applied = DetectionConfig()
        self._det_after = None
        self._det_run = DetectionConfig()  # con la que se analizó lo que se está mirando
        self._goto: tuple[int, float] | None = None  # volver a (video, segundo) cuando se vuelva a analizar
        self._goto_from = 0
        self._training_asked = None  # los clips por los que ya se preguntó si mandarlos al entrenamiento
        self.closed = False
        self.preview_sent = False
        self.lib = app.library()  # videos de prueba guardados de cada cámara (en esta PC)
        self.run_videos: list | None = None  # videos de la biblioteca que se están analizando (uno por segmento)
        self.labels: dict[tuple, str | None] = {}  # etiquetas puestas a mano a las alertas de prueba (para entrenar)
        self._results: dict[int, dict] = {}  # resultado por video (segmento) de la última prueba
        self._results_key: tuple | None = None
        title = f"{cam['name']} · probar con la IA"
        self.top, frm = app._dialog(title)
        self.top.resizable(True, True)
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        # en Windows hubo clics que no hacían nada en esta ventana: queda en el registro qué clic llega y a dónde
        self.top.bind("<ButtonRelease-1>", self._log_click, add="+")
        self._scale_state: tuple | None = None
        self._state_text = ""
        self._live_stats: dict | None = None
        self._counts_key: tuple | None = None
        self._placeholder: str | None = None
        st = ttk.Style(self.top)
        st.configure("Conteo.Treeview", rowheight=22)

        # arriba: la cámara, los dos modos (pedido del dueño, 2 nov: «dividilo en dos, uno es ver en vivo y otro con
        # clips») y «✎ Marcar zonas» siempre a la vista
        head = ttk.Frame(frm)
        head.grid(row=0, column=0, columnspan=2, sticky="ew")
        # (un nombre muy largo se corta: el renglón también lleva la detección; entero está en el título de la ventana)
        name = cam["name"] if len(cam["name"]) <= 30 else cam["name"][:29].rstrip() + "…"
        ttk.Label(head, text=name, style="Titulo.TLabel").pack(side="left", padx=(0, 16))
        self.mode_btns = {}
        for key, text in (("vivo", "● En vivo"), ("clips", "🎞 Clips")):
            b = ttk.Button(head, text=text, width=12, command=lambda k=key: self.set_mode(k))
            b.pack(side="left", padx=(0, 4))
            self.mode_btns[key] = b
        ttk.Button(head, text="✎ Marcar zonas", style="Primario.TButton", command=self.edit_zones).pack(side="right")
        # la detección de personas, para probarla en el acto (pedido del dueño, 6 nov: «si están lejos no las cuenta»):
        # en vivo rige para los cuadros nuevos y los clips se vuelven a analizar; se guarda con «Guardar» o «Aprobar».
        # Arriba, junto a «✎ Marcar zonas» (lo que decide qué ve la IA): al lado de la barra la dejaba en menos de la
        # mitad (con ella se vuelve al momento de un hurto) y en un renglón propio la ventana ya no entraba en 768 de
        # alto. Apagada hasta que se sepa qué tiene guardado la cámara (`load`): lo tocado antes lo pisaría lo guardado.
        dr = ttk.Frame(head)
        dr.pack(side="right", padx=(0, 16))
        self.det_sens = tk.StringVar(value=str(DEFAULT_SENSITIVITY))
        self.det_far = tk.BooleanVar(value=False)
        ttk.Label(dr, text="Detectar personas: sensibilidad").pack(side="left", padx=(0, 4))
        sens_sb = ttk.Spinbox(dr, from_=MIN_SENSITIVITY, to=MAX_SENSITIVITY, width=3, textvariable=self.det_sens,
                              state="disabled")
        sens_sb.pack(side="left")
        far_cb = ttk.Checkbutton(dr, text="Personas lejos", variable=self.det_far, state="disabled")
        far_cb.pack(side="left", padx=(10, 0))
        self.det_widgets = [sens_sb, far_cb]
        for var in (self.det_sens, self.det_far):
            var.trace_add("write", lambda *_a: (self._show_dirty(), self._detection_changed()))
        self.mode_help = ttk.Label(frm, text="", style="Suave.TLabel", wraplength=1240, justify="left")
        self.mode_help.grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 6))

        left = ttk.Frame(frm)
        left.grid(row=2, column=0, sticky="nw")
        self.canvas = tk.Canvas(left, width=self.W, height=self.H, bg="#111", highlightthickness=0)
        self.canvas.pack()
        self.photo = None
        nav = ttk.Frame(left)
        nav.pack(fill="x", pady=(4, 0))
        self.play_btn = ttk.Button(nav, text="▶", width=3, command=self.toggle_play)
        self.play_btn.pack(side="left")
        self.scale = ttk.Scale(nav, from_=0, to=1, orient="horizontal", command=self.on_scale)
        self.scale.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(nav, text="Último ▸▸", command=self.follow).pack(side="left")
        self.show_objects = tk.BooleanVar(value=True)
        ttk.Checkbutton(nav, text="Objetos", variable=self.show_objects, command=self._redraw).pack(side="left", padx=(6, 0))
        # mapa de pisadas encima (celeste: caminan, rojo: se paran): para ver dónde van de verdad las zonas
        self.show_feet = tk.BooleanVar(value=False)
        ttk.Checkbutton(nav, text="Pisadas", variable=self.show_feet, command=self._redraw).pack(side="left", padx=(4, 0))
        self.pos = ttk.Label(left, text="", style="Suave.TLabel", wraplength=self.W, justify="left")
        self.pos.pack(anchor="w")
        # (con corte de renglón: un estado largo ensanchaba la ventana más allá de 1366)
        self.state_lbl = ttk.Label(left, text="Preparando el detector…", style="Subtitulo.TLabel", wraplength=self.W,
                                   justify="left")
        self.state_lbl.pack(anchor="w", pady=(2, 0))
        self.live_warn = ttk.Label(left, text="", style="Aviso.TLabel", wraplength=self.W, justify="left")
        self.live_warn.pack(anchor="w")
        self.rules_lbl = ttk.Label(left, text="", style="Suave.TLabel", wraplength=self.W, justify="left")
        self.rules_lbl.pack(anchor="w", pady=(4, 0))
        bb = ttk.Frame(left)  # notas y botones en un mismo renglón: la ventana tiene que entrar en 768 de alto
        bb.pack(fill="x", pady=(10, 0))
        ttk.Button(bb, text="Cerrar", command=self.close).pack(side="right")
        ttk.Button(bb, text="✔ Aprobar y analizar", style="Primario.TButton", command=self.approve).pack(
            side="right", padx=6)
        self.save_btn = ttk.Button(bb, text="Guardar", command=self.save_times)
        self.save_btn.pack(side="right", padx=(6, 0))
        ttk.Label(bb, text="Notas").pack(side="left")
        self.notes = tk.StringVar(value=cam.get("tuning_notes") or "")
        ttk.Entry(bb, textvariable=self.notes, width=8).pack(side="left", fill="x", expand=True, padx=(6, 0))

        right = ttk.Frame(frm, padding=(14, 0, 0, 0))
        right.grid(row=2, column=1, sticky="nsew")
        # lo propio de cada modo (se muestra uno u otro)
        self.mode_box = ttk.Frame(right)
        self.mode_box.pack(fill="x")
        lv = self.live_frame = ttk.Frame(self.mode_box)
        lb = ttk.Frame(lv)
        lb.pack(fill="x")
        ttk.Button(lb, text="⚑ Marcar hurto en este momento", style="Primario.TButton",
                   command=self.mark_live_theft).pack(side="left")
        ttk.Button(lb, text="● Volver al vivo", command=self.back_to_live).pack(side="left", padx=6)
        ttk.Label(lv, style="Suave.TLabel", wraplength=600, justify="left", text=(
            "¿Viste un hurto? Volvé con la barra al momento y tocá ⚑: ese pedazo (1 minuto antes y 30 s después) queda "
            "como clip de esta cámara, marcado como hurto, para probarlo en «🎞 Clips» y para entrenar.")).pack(
            anchor="w", pady=(4, 0))
        cf = self.clips_frame = ttk.Frame(self.mode_box)
        src = ttk.Frame(cf)
        src.pack(fill="x")
        ttk.Button(src, text="⬆ Subir clips…", style="Primario.TButton", command=self.probar_clip).pack(side="left")
        ttk.Button(src, text="▶ Analizar todos de nuevo", command=self.run_library).pack(side="left", padx=6)
        mark = ttk.Menubutton(src, text="Clip elegido")
        self.bar = ttk.Progressbar(src, length=90, mode="determinate", maximum=100)
        self.vtree = ttk.Treeview(cf, columns=("kind", "res"), show="tree headings", height=2, selectmode="browse",
                                  style="Conteo.Treeview")
        for col, text, width in (("#0", "Clip", 170), ("kind", "Qué pasó", 100), ("res", "Resultado de la IA", 230)):
            self.vtree.heading(col, text=text, anchor="w")
            self.vtree.column(col, width=width, stretch=col == "res")
        vsb = ttk.Scrollbar(cf, orient="vertical", command=self.vtree.yview)
        self.vtree.configure(yscrollcommand=vsb.set)
        self.vtree.pack(fill="x", pady=(4, 0))
        self.vtree.bind("<<TreeviewSelect>>", self.goto_video)
        menu = tk.Menu(mark, tearoff=False)
        menu.add_command(label="Hurto en el momento que se ve", command=self.mark_theft)
        menu.add_command(label="Es un clip de hurto (sin marcar el momento)", command=lambda: self.set_kind("hurto"))
        menu.add_command(label="Es un clip normal (no tendría que dar alertas)", command=lambda: self.set_kind("normal"))
        menu.add_command(label="Sin clasificar", command=lambda: self.set_kind(""))
        menu.add_command(label="Borrar los momentos marcados", command=self.clear_marks)
        menu.add_separator()
        menu.add_command(label="Quitar de la lista", command=self.remove_video)
        menu.add_command(label="Abrir la carpeta de clips", command=self.open_folder)
        mark["menu"] = menu
        mark.pack(side="left")
        self.bar.pack(side="left", padx=6)
        self.vsum = ttk.Label(cf, text="", style="Suave.TLabel", wraplength=600, justify="left")
        self.vsum.pack(anchor="w", pady=(2, 0))
        vsb.place(in_=self.vtree, relx=1.0, rely=0, relheight=1.0, anchor="ne")

        # personas por zona: lo que se cuenta apenas se guardan las zonas (las mismas reglas que las métricas)
        zf = ttk.LabelFrame(right, text="Personas por zona", padding=(6, 2, 6, 4))
        zf.pack(fill="x", pady=(6, 0))
        # (la espera y el puesto en una columna más, con las otras más angostas: la ventana no se ensancha)
        self.ztree = ttk.Treeview(zf, columns=("tipo", "entraron", "ahora", "espera"), show="tree headings", height=3,
                                  selectmode="none", style="Conteo.Treeview")
        for col, text, width, anchor in (("#0", "Zona", 115, "w"), ("tipo", "Tipo", 90, "w"),
                                         ("entraron", "Entraron", 120, "center"), ("ahora", "Ahora", 55, "center"),
                                         ("espera", "Espera / puesto", 205, "w")):
            self.ztree.heading(col, text=text, anchor=anchor)
            self.ztree.column(col, width=width, anchor=anchor, stretch=col == "#0")
        zsb = ttk.Scrollbar(zf, orient="vertical", command=self.ztree.yview)
        self.ztree.configure(yscrollcommand=zsb.set)
        self.zcap = ttk.Label(zf, text="", style="Suave.TLabel", wraplength=600, justify="left")
        self.zcap.pack(side="bottom", anchor="w", pady=(2, 0))
        zsb.pack(side="right", fill="y")
        self.ztree.pack(fill="x")

        af = ttk.LabelFrame(right, text="Alertas de prueba (no le llegan a nadie) · clic = ir al momento",
                            padding=(6, 2, 6, 4))
        af.pack(fill="both", expand=True, pady=(4, 0))
        self.alist = tk.Listbox(af, height=3, width=40)
        self.alist.pack(fill="both", expand=True)
        self.alist.bind("<<ListboxSelect>>", self.goto_alert)
        for key, label in (("1", "hurto"), ("2", "sospechoso"), ("3", "normal"), ("4", "falso_positivo"), ("0", None)):
            self.alist.bind(key, lambda _e, lab=label: self.set_label(lab))
        tb = ttk.Frame(af)
        tb.pack(fill="x", pady=(4, 0))
        for key, label, text in (("1", "hurto", "1 Hurto"), ("2", "sospechoso", "2 Sospechoso"),
                                 ("3", "normal", "3 Normal"), ("4", "falso_positivo", "4 Falsa alarma")):
            ttk.Button(tb, text=text, style="Chico.TButton", width=len(text),
                       command=lambda lab=label: self.set_label(lab, ask=True)).pack(side="left", padx=(0, 4))
        self.train_btn = ttk.Button(tb, text="Mandar a entrenar", style="Chico.TButton", command=self.send_training)
        self.train_btn.pack(side="right")

        # lo de menos uso, en dos pestañas chicas
        nb = ttk.Notebook(right)
        nb.pack(fill="x", pady=(4, 0))
        tf = ttk.Frame(nb, padding=(6, 4))
        nb.add(tf, text="Tiempos y gestos (segundos)")
        sf = ttk.Frame(nb, padding=(6, 4))
        nb.add(sf, text="Cómo anda la cámara")
        self.tv: dict[str, Any] = {}
        for i, (key, lab, default) in enumerate(self.TIMES):  # tres por renglón: entra en pantallas de 768 de alto
            ttk.Label(tf, text=lab).grid(row=0, column=i * 2, sticky="w", padx=(0 if i == 0 else 12, 4))
            var = tk.StringVar(value=str(default))
            ttk.Entry(tf, textvariable=var, width=4).grid(row=0, column=i * 2 + 1, sticky="w", pady=1)
            self.tv[key] = var
        # gestos de ocultamiento (postura), en la misma grilla de dos columnas: casilla y segundos que pide cada uno
        self.gv: dict[str, Any] = {}
        self.gs: dict[str, Any] = {}
        self.g_widgets: list = []
        defaults = GestureConfig()
        for i, (gesture, key) in enumerate(self.GESTURES):
            var = tk.BooleanVar(value=False)
            cb = ttk.Checkbutton(tf, text=self.SHORT_GESTURES.get(gesture, GESTURE_NAMES[gesture]), variable=var)
            cb.grid(row=1, column=i * 2, sticky="w", padx=(0 if i == 0 else 12, 4))
            secs = tk.StringVar(value=f"{getattr(defaults, key):g}")
            en = ttk.Entry(tf, textvariable=secs, width=4)
            en.grid(row=1, column=i * 2 + 1, sticky="w", pady=1)
            self.gv[gesture], self.gs[key] = var, secs
            self.g_widgets += [cb, en]
        self.g_take = tk.BooleanVar(value=True)
        self.g_widgets.append(None)  # (la casilla «Pedir que tome algo antes» va en el renglón de abajo)
        for var in (*self.tv.values(), *self.gv.values(), *self.gs.values(), self.g_take):
            var.trace_add("write", lambda *_a: self._show_dirty())
        pb = ttk.Frame(tf)
        pb.grid(row=2, column=0, columnspan=6, sticky="w", pady=(4, 0))
        cb = ttk.Checkbutton(pb, text="Gestos: pedir que tome algo antes", variable=self.g_take)
        cb.pack(side="left")
        self.g_widgets[-1] = cb
        ttk.Button(pb, text="Probar estos tiempos", style="Chico.TButton", command=self.apply_times).pack(
            side="left", padx=(16, 0))

        self.stats_txt = tk.Text(sf, height=4, width=50, wrap="word", relief="flat", bg="#ffffff", font=("Segoe UI", 9),
                                 padx=6, pady=4)
        ssb = ttk.Scrollbar(sf, orient="vertical", command=self.stats_txt.yview)
        self.stats_txt.configure(yscrollcommand=ssb.set)
        ssb.pack(side="right", fill="y")
        self.stats_txt.pack(fill="x")
        self._fill_library()
        app._tune_windows.append(self)
        self.set_mode(mode, start=False)
        self.load()
        self.top.after(150, self.tick)

    # ---------- preparar ----------
    def load(self) -> None:
        """Configuración de la cámara y detector (en otro hilo: armar el detector tarda la primera vez); después
        arranca en vivo."""
        def done(res):
            if self.closed:
                return
            self.info, self.detector = res
            self.analysis = self.info["camera"].get("analysis") or {}
            # los gestos del tipo de cámara: los dice el servidor; si no (servidor viejo) y la cámara no los eligió a
            # mano, son los que rigen ahora
            self._type_gestures = self.cam.get("gestures_default")
            if self._type_gestures is None and "enabled" not in (self.info["raw"].get("gestures") or {}):
                self._type_gestures = list((self.analysis.get("gestures") or {}).get("enabled") or [])
            self._set_detector_text()
            motion = (self.info["camera"].get("detector") or self.cam.get("detector") or "yolo") == "motion"
            for w in self.det_widgets:  # (el detector de movimiento no tiene sensibilidad)
                w.configure(state="disabled" if motion else "normal")
            self._warn_text = self.WARN_ANALYZED if self.info.get("analyzed") else ""
            self._show_warn()
            self._fill_times()
            if self.tuner is None:
                self.set_mode(self.mode)  # arranca lo del modo elegido (en vivo, o los clips)
            if self._reload:  # se guardaron zonas mientras se preparaba: lo bajado ya es viejo, se pide de nuevo
                self._reload = False
                self.zones_saved({})

        def fail(exc):
            self.state_lbl.configure(text=f"No se pudo preparar la cámara: {exc}")
        self.app.bg.run(lambda: self.agent.tune_setup(self.cam["id"]), done, fail)

    def _set_detector_text(self) -> None:
        dev = getattr(self.detector, "device", None)
        name = getattr(self.detector, "name", "YOLO11n")
        self.detector_text = (f"Detector de personas: {name} en {dev}." if dev else
                              "Detector: movimiento (solo para pruebas; cambialo a YOLO en «Editar»).")
        if self.info and self.info["camera"].get("filter_model"):
            self.detector_text += " Con el modelo entrenado del cliente: cada alerta muestra su puntaje."

    def _fill_times(self) -> None:
        rules = self.analysis.get("rules") or {}
        self._eff_gestures = self.analysis.get("gestures")  # se llama con lo que mandó el servidor
        self._filling = True
        try:
            for key, _lab, default in self.TIMES:
                v = float(rules.get(key, default))
                self.tv[key].set(f"{v:g}")
            self._fill_gestures()
            self._fill_detection()
        finally:
            self._filling = False
        self._tested = False
        self._saved_view = self._view()
        self._show_dirty()
        self._rules_text()

    def _view(self) -> tuple:
        """Lo que se ve en las casillas de tiempos, gestos y detección de personas (para saber si se tocó algo)."""
        det = (self.det_sens.get(), self.det_far.get()) if hasattr(self, "det_sens") else ()
        return (tuple(v.get() for v in self.tv.values()), tuple(v.get() for v in self.gv.values()),
                tuple(v.get() for v in self.gs.values()), self.g_take.get(), det)

    @property
    def dirty(self) -> bool:
        """Hay tiempos, gestos o detección probados o cambiados sin guardar («Aprobar» los guarda y «Cerrar»
        pregunta)."""
        return self._tested or (self._saved_view is not None and self._view() != self._saved_view)

    def _show_dirty(self) -> None:
        if self._filling or not hasattr(self, "save_btn"):
            return
        text = "Guardar *" if self.dirty else "Guardar"
        if str(self.save_btn.cget("text")) != text:
            self.save_btn.configure(text=text)

    def _fill_gestures(self) -> None:
        """Los gestos que rigen (los manda el servidor en `analysis`) y sus segundos; sin gestos, los segundos
        guardados o los de siempre. Si la cámara no puede tener gestos (solo métricas, no mide hurtos),
        las casillas quedan apagadas y se dice por qué."""
        from .ajuste import gestures_blocked
        eff = self.analysis.get("gestures")
        raw = dict((self.info or {}).get("raw", {}).get("gestures") or {})
        self._gestures_unreadable = False
        try:  # lo que esta versión no conoce (de un servidor más nuevo) se deja como está
            cfg = GestureConfig.from_dict(eff if eff else {k: v for k, v in raw.items() if k != "enabled"},
                                          strict=False)
        except (ValueError, TypeError, AttributeError):
            cfg, self._gestures_unreadable = GestureConfig(), True  # al guardar no se tocan
        for gesture, key in self.GESTURES:
            self.gv[gesture].set(gesture in cfg.enabled)
            self.gs[key].set(f"{getattr(cfg, key):g}")
        self.g_take.set(cfg.require_take)
        blocked = gestures_blocked(self.analysis)
        for w in self.g_widgets:  # el porqué lo dice `_rules_text`
            w.configure(state="disabled" if blocked else "normal")

    # ---------- detección de personas (sensibilidad y «Personas lejos») ----------
    DET_WAIT_MS = 600  # se aplica cuando se deja de tocar (cada flechita del número no vuelve a analizar los clips)

    def _fill_detection(self) -> None:
        """La sensibilidad y «Personas lejos» que rigen (las manda el servidor en `analysis["detection"]`; sin la clave,
        las de siempre). Se llama con `_filling` (no es un cambio del usuario)."""
        det = DetectionConfig.from_dict(self.analysis.get("detection"))
        self.det_sens.set(str(det.sensitivity))
        self.det_far.set(det.far)
        self._saved_det = self._det_applied = det

    def _detection_form(self, warn: bool = False) -> DetectionConfig | None:
        """La detección de las casillas; None si la sensibilidad no es un número de 1 a 10 (con `warn`, lo dice)."""
        try:
            return detection_from_form(self.det_sens.get(), self.det_far.get())
        except ValueError as exc:
            if warn:
                self.app.mb.showwarning(NOMBRE, str(exc), parent=self.top)
            return None

    def _detection_changed(self) -> None:
        """Se tocó «Sensibilidad» o «Personas lejos»: se aplica cuando se termine de tocar (`_apply_detection`)."""
        if self._filling or self.closed:
            return
        if self._det_after is not None:
            try:
                self.top.after_cancel(self._det_after)
            except Exception:  # noqa: BLE001 - ya se había disparado
                pass
        self._det_after = self.top.after(self.DET_WAIT_MS, self._apply_detection)

    def _flush_detection(self) -> None:
        """Lo que quedó esperando a que se termine de tocar, ya (antes de guardar o de abrir el editor de zonas)."""
        if self._det_after is not None:
            try:
                self.top.after_cancel(self._det_after)
            except Exception:  # noqa: BLE001
                pass
            self._apply_detection()

    def _apply_detection(self) -> None:
        """La sensibilidad y «Personas lejos» de las casillas, al análisis de esta ventana (sin guardarlas), para ver en
        el acto si aparecen las personas del fondo: en vivo rigen para los cuadros nuevos (`Tuner.set_detection`); los
        clips se vuelven a analizar, porque lo que cambia es justamente qué se detecta."""
        from .ajuste import with_detection
        self._det_after = None
        if self.closed:
            return
        det = self._detection_form()
        if det is None or det == self._det_applied:
            return  # (un número a medio escribir no hace nada)
        old, self._det_applied = self._det_applied, det
        self.analysis = with_detection(self.analysis, det)
        t = self.tuner
        if t is None:
            return  # todavía se prepara o no hay clips: lo próximo que se analice ya la usa (`_start` lee `analysis`)
        # (la nota va en el renglón de avisos, `_show_warn`; el porqué lo dice «Cómo anda la cámara»: personas chicas,
        # confianza, falsas)
        if t.live:
            self.app.bg.run(lambda: t.set_detection(det), None,
                            lambda e: self.app.mb.showerror(NOMBRE, str(e), parent=self.top))
            self._note = f"desde ahora, sin guardar: {detection_change(old, det)}"
            self._note_until = time.monotonic() + 15.0
        else:
            self._reanalyze_clips(old, det)

    def _reanalyze_clips(self, old: DetectionConfig, new: DetectionConfig, external: bool = False) -> None:
        """Cambió qué se detecta con los clips ya analizados (la sensibilidad, «Personas lejos»): hay que volver a
        detectar. Primero el clip que se está mirando (los demás después, en el mismo análisis) y al terminarlo se
        vuelve al mismo momento (`_goto`), para ver enseguida si ahora aparecen las personas del fondo. Las etiquetas
        puestas a mano no sobreviven (las personas pueden cambiar de número): la nota lo dice."""
        t = self.tuner
        lost = sum(1 for v in self.labels.values() if v)
        first, end = t.bounds()
        smp = None
        if end > first:
            smp = t.sample_at(end - 1 if self.index is None else min(max(self.index, first), end - 1))
        videos = list(self.run_videos) if self.run_videos else None
        loose = list(t.videos)
        here = smp.seg if smp is not None and smp.seg < len(videos or loose) else None
        if here is not None:  # el que se mira, primero
            if videos:
                videos = [videos[here]] + videos[:here] + videos[here + 1:]
            else:
                loose = [loose[here]] + loose[:here] + loose[here + 1:]
        many = len(videos or loose) > 1
        if videos:
            self._start(library=videos)
        else:
            self._start(videos=loose)
        if here is not None and smp is not None:
            self._goto, self._goto_from = (0, smp.ts), 0
        # (corta: entra en los 2 renglones del aviso; el detalle de la confianza lo da la nota del vivo)
        what = "la detección de siempre" if new.is_default else new.describe()
        if new.far and not old.far:
            what += f" ({FAR_PASSES} veces el trabajo)"
        note = f"se vuelve a analizar con {what}"
        if external:
            note += " (cambió la guardada)"
        elif many and here is not None:
            note += ", primero el clip que mirabas"
        if lost:
            note += (f" · se pierde{'n' if lost > 1 else ''} {lost} etiqueta{'s' if lost > 1 else ''} puesta"
                     f"{'s' if lost > 1 else ''} a mano")
        self._note = note

    def _rules_text(self) -> None:
        """Qué reglas y gestos usa la cámara y con qué detector corre (sin tocar los tiempos que se están probando)."""
        from .ajuste import gestures_blocked
        rules = self.analysis.get("rules") or {}
        enabled = rules.get("enabled_rules")
        if self.analysis.get("metrics_only"):
            blocked = gestures_blocked(self.analysis)
            txt = (f"Esta cámara es «solo métricas» ({blocked}): no da alertas ni mira gestos." if blocked else
                   "Esta cámara es «solo métricas» (sus reglas de zona están apagadas): no da alertas. Si marcás "
                   "gestos de ocultamiento, los mira.")
        else:
            names = [TYPE_NAMES.get(r, r) for r in (enabled if enabled is not None else
                                                     ("salida_sin_pago", "zona_restringida", "fuera_de_horario"))
                     if r != "merodeo"]  # (el merodeo ya no existe: lo que mande un servidor viejo no se muestra)
            prof = PROFILE_NAMES.get(self.analysis.get("profile") or "general", "").split(" (")[0]
            txt = f"Reglas de esta cámara (tipo {prof}): {', '.join(names).lower() or 'ninguna'}."
            gestures = (self.analysis.get("gestures") or {}).get("enabled") or []
            blocked = gestures_blocked(self.analysis)
            txt += (f" Gestos: no ({blocked})." if blocked else
                    f" Gestos: {', '.join(GESTURE_NAMES.get(g, g) for g in gestures).lower()}." if gestures else
                    " Gestos: ninguno.")
        self.rules_lbl.configure(text=txt + " El tipo de cámara se cambia en «Editar» o en «Nombres e imágenes». "
                                 + getattr(self, "detector_text", ""))  # (la detección se ve en la barra de la imagen)

    def _times(self) -> dict[str, float] | None:
        try:
            times = {k: float(v.get().replace(",", ".")) for k, v in self.tv.items()}
        except ValueError:
            self.app.mb.showwarning(NOMBRE, "Los tiempos tienen que ser números.", parent=self.top)
            return None
        if any(v < 0 for v in times.values()):
            self.app.mb.showwarning(NOMBRE, "Los tiempos no pueden ser negativos.", parent=self.top)
            return None
        return times

    def _gestures_body(self, warn: bool = True) -> dict | None:
        """Los gestos de las casillas, como `GestureConfig.to_dict` (sin las claves que no se tocan acá). None si los
        segundos están mal."""
        try:
            secs = {key: float(self.gs[key].get().replace(",", ".")) for _g, key in self.GESTURES}
        except ValueError:
            if warn:
                self.app.mb.showwarning(NOMBRE, "Los segundos de los gestos tienen que ser números.", parent=self.top)
            return None
        if any(not 0.1 <= v <= 60 for v in secs.values()):
            if warn:
                self.app.mb.showwarning(NOMBRE, "Los segundos de los gestos van de 0.1 a 60.", parent=self.top)
            return None
        return {"enabled": [g for g, _key in self.GESTURES if self.gv[g].get()], **secs,
                "require_take": bool(self.g_take.get())}

    def _gestures_save(self, body: dict) -> dict | None:
        """Lo que se guarda de los gestos (PUT …/analysis, aparte de `rules`); None = no cambia. Solo lo que se cambió
        acá (`gestures_to_save`): ni los valores de siempre ni la lista del tipo de cámara quedan fijados."""
        from .ajuste import gestures_blocked, gestures_to_save
        if gestures_blocked(self.analysis) or self._gestures_unreadable:
            return None
        raw = (self.info or {}).get("raw", {}).get("gestures") or {}
        return gestures_to_save(raw, body, self._eff_gestures, self._type_gestures)

    # ---------- qué se analiza ----------
    def _start(self, videos: list[str] | None = None, library: list | None = None) -> None:
        """Arranca el análisis: en vivo (sin `videos`), con videos sueltos o con los de la biblioteca (`library`)."""
        if self.info is None or self.detector is None:
            return  # todavía se está preparando: arranca solo al terminar (`load`)
        from .ajuste import Tuner
        self._note, self._goto = "", None
        if self.tuner is not None:
            self.tuner.stop()
        self.run_videos = library
        self._det_run = DetectionConfig.from_dict(self.analysis.get("detection"))  # con la que se detecta lo que sigue
        # las marcas «⚑» son del vivo en que se hicieron (cada vivo cuenta los segundos de cero)
        self.labels, self._results, self._results_key, self.live_marks = {}, {}, None, []
        if library is not None:
            videos = [v.path for v in library]
        cfg = {**self.info["camera"], "analysis": self.analysis}
        try:
            self.tuner = Tuner(cfg, self.detector, videos)
        except ValueError as exc:
            self.tuner = None
            return self.app.mb.showerror(NOMBRE, f"Las zonas o reglas de la cámara tienen un error: {exc}", parent=self.top)
        self.index, self.playing, self._shown, self._alerts_key = None, False, None, None
        self._counts_key, self._placeholder = None, None
        self.play_btn.configure(text="▶")
        self.bar["value"] = 0
        self.canvas.delete("all")
        self.tuner.start()

    def start_live(self) -> None:
        self._start()

    MODE_HELP = {
        "vivo": ("● En vivo: la cámara ahora, analizada en esta PC igual que en las máquinas: personas, zonas, cuántas "
                 "entran a cada una y las alertas que daría (de prueba: no le llegan a nadie). La barra vuelve hasta 10 "
                 "min atrás."),
        "clips": ("🎞 Clips: subí videos de esta cámara (un hurto o un rato normal) y decí qué pasó. La IA los analiza "
                  "igual que las máquinas y te dice si dio alerta y por qué. Sirven para probar y para entrenar."),
    }

    def set_mode(self, mode: str, start: bool = True) -> None:
        """Cambia entre «● En vivo» y «🎞 Clips»: el botón del modo queda marcado, se ve lo propio de cada uno y (con
        `start`) arranca: el vivo se conecta; en clips se analizan los clips guardados de la cámara (o los recién
        subidos), y si no hay, se pide subir uno."""
        self.mode = mode
        for key, b in self.mode_btns.items():
            b.configure(style="Primario.TButton" if key == mode else "TButton")
        self.mode_help.configure(text=self.MODE_HELP[mode])
        for fr in (self.live_frame, self.clips_frame):
            fr.pack_forget()
        (self.live_frame if mode == "vivo" else self.clips_frame).pack(fill="x")
        if not start or self.info is None:
            return
        if mode == "vivo":
            if self.tuner is None or not self.tuner.live or self.tuner.state in ("error", "detenido"):
                self.start_live()
            return
        if self.tuner is not None and not self.tuner.live:
            return  # ya se están mirando clips
        if self.clips and self._verdict_for is None:  # recién subidos: esos (y al terminar, el resultado)
            return self._start(library=self.clips)
        saved = [v for v in self.lib.videos(self.cam["id"]) if v.exists()]
        if saved:
            return self._start(library=saved)
        self._stop_tuner("Todavía no hay clips de esta cámara.\n\nTocá «⬆ Subir clips…» (arriba a la derecha).")

    def back_to_live(self) -> None:
        """«● Volver al vivo»: deja de mirar para atrás y sigue el último cuadro (si no estaba en vivo, se conecta)."""
        if self.tuner is None or not self.tuner.live or self.tuner.state in ("error", "detenido"):
            return self.set_mode("vivo")
        self.follow()

    def _stop_tuner(self, message: str) -> None:
        """Sin nada que analizar (clips sin clips): se corta lo que había y se muestra el mensaje en la imagen."""
        if self.tuner is not None:
            self.tuner.stop()
        self.tuner = None
        self.run_videos = None
        self._placeholder = message
        self._shown = None
        self.canvas.delete("all")
        self.canvas.create_text(self.W // 2, self.H // 2, text=message, fill="#d8dee9", font=("Segoe UI", 12),
                                justify="center", width=self.W - 80)
        self.state_lbl.configure(text="")
        self._state_text = ""
        self._note, self._goto = "", None  # (sin motor no se vuelve a dibujar el estado: que no quede una nota vieja)
        self._show_warn()
        self.pos.configure(text="")
        self.alist.delete(0, "end")
        self._alert_rows = []
        self._show_counts(None, None)

    # ---------- videos de prueba (biblioteca) ----------
    def _fill_library(self) -> None:
        from .biblioteca import KINDS, fmt_ts
        sel = self.vtree.selection()
        self.vtree.delete(*self.vtree.get_children())
        videos = self.lib.videos(self.cam["id"])
        client = (self.info or {}).get("camera", {}).get("client_name") or self.cam.get("client_name") or ""
        prefixes = [f"{client} - {self.cam['name']} - ", f"{self.cam['name']} - "]
        for v in videos:
            kind = KINDS.get(v.kind, v.kind) + (f" {', '.join(fmt_ts(m) for m in v.marks)}" if v.marks else "")
            res = v.last if v.exists() else "no está el archivo (¿lo moviste?)"
            shown = next((v.name[len(p):] for p in prefixes if v.name.startswith(p) and len(v.name) > len(p)), v.name)
            self.vtree.insert("", "end", iid=v.path, text=shown, values=(kind, res))
        if sel and self.vtree.exists(sel[0]):
            self.vtree.selection_set(sel[0])
        hurtos = [v for v in videos if v.kind == "hurto"]
        normales = [v for v in videos if v.kind == "normal"]
        seen = sum(1 for v in hurtos if v.last.startswith("✔"))
        false = sum(1 for v in normales if v.last.startswith("✘"))
        if not videos:
            text = "Todavía sin clips: «⬆ Subir clips…» (hurtos y ratos normales de esta cámara)."
        else:
            text = f"{len(videos)} video(s)"
            if hurtos:
                text += f" · hurtos vistos: {seen} de {len(hurtos)}"
            if normales:
                text += f" · normales con falsas alarmas: {false} de {len(normales)}"
            if not hurtos and not normales:
                text += " · decí si cada uno es hurto o normal («Clip elegido»)"
        self.vsum.configure(text=text)

    def _selected_video(self):
        sel = self.vtree.selection()
        if not sel:
            self.app.mb.showinfo(NOMBRE, "Elegí un video de la lista.", parent=self.top)
            return None
        return next((v for v in self.lib.videos(self.cam["id"]) if v.path == sel[0]), None)

    def probar_clip(self) -> None:
        """Uno o varios clips de esta cámara: se dice qué se ve, quedan en los videos de prueba, se analizan con la
        configuración de la cámara y al terminar se dice si dieron alerta y por qué (`_clip_verdict`)."""
        clips = self.app.pick_clips(self.cam, self.top)
        if not clips:
            return
        self.clips, self._verdict_for = clips, None
        if self.mode != "clips":
            self.set_mode("clips", start=False)
        self._fill_library()
        if self.vtree.exists(clips[0].path):
            self.vtree.selection_set(clips[0].path)
        if self.info is not None:  # si todavía se está preparando, arranca solo al terminar (`load`)
            self._start(library=clips)

    def run_library(self) -> None:
        videos = [v for v in self.lib.videos(self.cam["id"]) if v.exists()]
        if not videos:
            return self.app.mb.showinfo(NOMBRE, "Todavía no hay clips de esta cámara: «⬆ Subir clips…».",
                                        parent=self.top)
        self._start(library=videos)

    def goto_video(self, _ev=None) -> None:
        """Clic en un video de la lista: ir a su primer cuadro (si es parte de lo que se está analizando)."""
        sel = self.vtree.selection()
        t = self.tuner
        if not sel or t is None or not self.run_videos:
            return
        seg = next((i for i, v in enumerate(self.run_videos) if v.path == sel[0]), None)
        if seg is None:
            return
        first, end = t.bounds()
        idx = next((i for i in range(first, end) if (smp := t.sample_at(i)) is not None and smp.seg == seg), None)
        if idx is not None:
            self.index, self.playing = idx, False
            self.play_btn.configure(text="▶")

    def mark_theft(self) -> None:
        """El cuadro que se está viendo es el momento del hurto: se anota en ese video."""
        from .biblioteca import fmt_ts
        t = self.tuner
        first, end = t.bounds() if t is not None else (0, 0)
        idx = (end - 1 if self.index is None else self.index) if end > first else None
        smp = t.sample_at(idx) if idx is not None else None
        if smp is None or not self.run_videos or smp.seg >= len(self.run_videos):
            return self.app.mb.showinfo(NOMBRE, "Primero analizá los clips («▶ Analizar todos de nuevo»), buscá con la "
                                                "barra el momento del hurto y volvé a «Clip elegido».", parent=self.top)
        video = next((v for v in self.lib.videos(self.cam["id"]) if v.path == self.run_videos[smp.seg].path), None)
        if video is None:
            return
        if any(abs(m - smp.ts) < 2 for m in video.marks):
            return
        video.kind = "hurto"
        video.marks = sorted(video.marks + [round(smp.ts, 1)])
        self.lib.update(self.cam["id"], video)
        self.run_videos[smp.seg] = video
        self._results_key = None
        self._fill_library()
        self.state_lbl.configure(text=f"Anotado: hurto en {video.name} a los {fmt_ts(smp.ts)}.")

    def set_kind(self, kind: str) -> None:
        video = self._selected_video()
        if video is None:
            return
        video.kind = kind
        if kind != "hurto":
            video.marks = []
        self._save_video(video)

    def clear_marks(self) -> None:
        video = self._selected_video()
        if video is not None:
            video.marks = []
            self._save_video(video)

    def _save_video(self, video) -> None:
        self.lib.update(self.cam["id"], video)
        if self.run_videos:
            self.run_videos = [video if v.path == video.path else v for v in self.run_videos]
        self._results_key = None
        self._fill_library()

    def remove_video(self) -> None:
        video = self._selected_video()
        if video is None:
            return
        if self.app.mb.askyesno(NOMBRE, f"¿Sacar «{video.name}» de los videos de prueba de esta cámara?\n\nEl archivo no "
                                        "se borra de la PC.", parent=self.top):
            self.lib.remove(self.cam["id"], video.path)
            self._fill_library()

    def open_folder(self) -> None:
        from .biblioteca import default_folder
        open_file(str(default_folder()))

    def mark_live_theft(self) -> None:
        """«⚑ Marcar hurto en este momento» (en vivo): el cuadro que se está viendo es el momento de un hurto. Ese
        pedazo (1 minuto antes, 30 s después, lo que haya) se guarda como clip de la cámara, marcado como hurto: queda
        en «🎞 Clips» para probar otras zonas, tiempos o gestos, y las alertas de prueba de ese momento se etiquetan
        solas como hurto para mandarlas al entrenamiento."""
        from .ajuste import CLIP_AFTER, CLIP_BEFORE, clip_name
        from .biblioteca import default_folder, fmt_ts, matches
        t = self.tuner
        if t is None or not t.live:
            return self.app.mb.showinfo(NOMBRE, "Esto es para el vivo: pasá a «● En vivo». En un clip, el momento del "
                                                "hurto se marca con «Clip elegido» → «Hurto en el momento que se ve».",
                                        parent=self.top)
        first, end = t.bounds()
        if end <= first:
            return self.app.mb.showinfo(NOMBRE, "Todavía no llegó video de la cámara.", parent=self.top)
        idx = end - 1 if self.index is None else min(max(self.index, first), end - 1)
        smp = t.sample_at(idx)
        if smp is None:
            return
        when = t.clock_text(smp)
        if not self.app.mb.askyesno(NOMBRE, (
                f"¿Hubo un hurto a las {when}?\n\nSe guarda ese pedazo del video (de {CLIP_BEFORE / 60:g} minuto antes "
                f"a {CLIP_AFTER:g} s después, lo que haya) como clip de «{self.cam['name']}», marcado como hurto en ese "
                "momento. Si querés otro momento, cancelá y movete con la barra."), parent=self.top):
            return
        client = (self.info or {}).get("camera", {}).get("client_name") or ""
        path = default_folder() / clip_name(client, self.cam["name"], smp.wall)
        self.live_marks.append((smp.seg, smp.ts))
        self._alerts_key = None  # las alertas de ese momento pasan a «hurto?»

        def done(res):
            out, mark, dur = res
            lib = self.lib
            lib.add(self.cam["id"], [str(out)])
            video = next((v for v in lib.videos(self.cam["id"]) if os.path.normcase(v.path) ==
                          os.path.normcase(os.path.abspath(str(out)))), None)
            if video is not None:
                video.kind, video.marks = "hurto", [round(mark, 1)]
                video.note = f"marcado en vivo a las {when}"
                lib.update(self.cam["id"], video)
            self._fill_library()
            hits = [a for a in list(t.alerts) if a.seg == smp.seg and matches(smp.ts, a.ts, a.type)]
            msg = (f"Guardado «{out.name}» ({fmt_dur(dur)}) en los clips de esta cámara, con el hurto a los "
                   f"{fmt_ts(mark)}.\n\n")
            if hits:
                a = hits[0]
                msg += (f"La IA dio alerta ({TYPE_NAMES.get(a.type, a.type).lower()}, {t.clock_text(a)}): quedó marcada "
                        "como hurto en «Alertas de prueba». Tocá «Mandar a entrenar» para que el modelo del "
                        "cliente aprenda de este caso.")
            else:
                msg += ("Por ahora la IA no dio alerta en ese momento (una alerta de «salida sin pago» puede llegar "
                        "después, cuando la persona se va: si llega, se marca sola como hurto). En «🎞 Clips» podés "
                        "probar este video con otras zonas, tiempos o gestos hasta que la dé.")
            fps = (t.stats() or {}).get("fps") or 0.0
            if fps and fps < 0.6 * t.process_fps:  # la PC no da abasto: el clip tiene los cuadros que llegó a analizar
                msg += (f"\n\nOjo: esta PC analizó {fps:.1f} cuadros por segundo (la cámara pide {t.process_fps:g}): el "
                        "clip quedó con menos cuadros que el video real y los gestos pueden no verse. Para probarlos, "
                        "mejor bajar ese momento del grabador («Más» → «Bajar grabación…»).")
            self.app.mb.showinfo(NOMBRE, msg, parent=self.top)
        self.app.bg.run(lambda: t.export_clip(path, at=(smp.seg, smp.ts)), done,
                        lambda e: self.app.mb.showerror(NOMBRE, f"No se pudo guardar el clip: {e}", parent=self.top))

    def _clip_verdict(self, t) -> None:
        """«🎞 Clips»: al terminar de analizar los clips recién subidos, si dieron alerta y por qué (una vez)."""
        if not self.clips or t is None or t.live or t.state != "listo" or self._verdict_for is t:
            return
        if not self.run_videos or {v.path for v in self.run_videos} != {v.path for v in self.clips}:
            return
        self._verdict_for = t
        from .biblioteca import KINDS, evaluate
        parts, missed_theft, all_ok = [], False, True
        for i, v in enumerate(self.run_videos):
            if i in t.seg_errors:
                parts.append(f"{v.name}: {t.seg_errors[i]}")
                all_ok = False
                continue
            res = evaluate(v, [a for a in t.alerts if a.seg == i], TYPE_NAMES)
            missed_theft |= v.kind == "hurto" and res["ok"] is False
            all_ok &= res["ok"] is not False
            lines = [f"{v.name} ({KINDS.get(v.kind, v.kind).lower()}): {res['text']}"]
            lines += [f"  · {x}" for x in t.explain(i)]
            parts.append("\n".join(lines))
        msg = f"Resultado con {self._verdict_config()} de «{self.cam['name']}»:\n\n" + "\n\n".join(parts)
        if missed_theft:
            from .ajuste import gestures_blocked
            if (self.analysis.get("gestures") or {}).get("enabled"):
                msg += ("\n\nLas reglas miden zonas y tiempos; los gestos miran la postura (la mano al bolsillo, a la ropa "
                        "o a la bolsa después de tomar algo). Arriba dice qué se midió de cada persona: si la postura se "
                        "vio mal o no se vio la toma, puede que esta cámara no sirva para gestos.")
            elif not gestures_blocked(self.analysis):
                msg += ("\n\nLas reglas miden zonas y tiempos: un hurto rápido (tomar y guardar en segundos, sin ir a la "
                        "salida) no lo ven. Para eso están los gestos (postura), que esta cámara tiene apagados: marcalos "
                        "en «Tiempos y gestos» (abajo a la derecha) y tocá «Probar estos tiempos».")
            else:
                msg += ("\n\nLas reglas miden zonas y tiempos: un hurto rápido (tomar y guardar en segundos, sin ir a la "
                        "salida) no lo ven.")
            msg += (" Podés probar otras zonas, tiempos o gestos acá («✎ Marcar zonas», «Probar estos tiempos»): todo lo "
                    "analizado se recalcula enseguida. Ojo: tiempos cortos dan muchas falsas alarmas con gente que solo "
                    "elige. Una alerta es un indicio para revisar, nunca una prueba.")
        if all_ok:
            msg += "\n\nSi está bien: «✔ Aprobar y analizar» la pasa a una máquina de análisis."
        # entrenar en un clic: las alertas que se etiquetan solas por lo que se dijo del clip (hurto en su momento →
        # hurto; clip normal → falsa alarma)
        # (se pregunta una vez por clips subidos: si se vuelven a analizar, por ejemplo con otra sensibilidad, el
        # resultado se muestra de nuevo pero no se vuelve a preguntar)
        labeled = [a for a in list(t.alerts) if self.label_of(a)[0]]
        if labeled and self._training_asked is not self.clips:
            self._training_asked = self.clips
            which = "esta alerta" if len(labeled) == 1 else f"estas {len(labeled)} alertas"
            if self.app.mb.askyesno(
                    NOMBRE, msg + f"\n\n¿Mandar {which} al entrenamiento del modelo del cliente, con lo que dijiste "
                                  "del clip? No le llega a nadie.", parent=self.top):
                self.send_training(ask=False)
            return
        if labeled:
            msg += "\n\nPara mandar las alertas al entrenamiento: «Mandar a entrenar», en «Alertas de prueba»."
        elif any(v.kind == "hurto" and not v.marks for v in self.run_videos) and t.alerts:
            msg += ("\n\nPara mandarlo al entrenamiento falta decir en qué momento del clip pasa el hurto: «Clip "
                    "elegido» → «Hurto en el momento que se ve» (con la imagen parada en ese momento).")
        self.app.mb.showinfo(NOMBRE, msg, parent=self.top)

    def _verdict_config(self) -> str:
        """Con qué se analizaron los clips, para el resultado: lo guardado o lo que se está probando sin guardar."""
        det, saved = self._det_applied, self._saved_det
        testing = []
        if det != saved:
            testing.append(f"la sensibilidad {det.sensitivity}" + (" y «Personas lejos»" if det.far else
                                                                   " sin «Personas lejos»" if saved.far else ""))
        view = self._view()
        if self._tested or (self._saved_view is not None and view[:-1] != self._saved_view[:-1]):
            testing.append("los tiempos y gestos")
        if not testing:
            return "la configuración guardada"
        return " y ".join(testing) + " que estás probando (sin guardar)"

    def _library_results(self, t) -> None:
        """Cruza las alertas de prueba de cada video con lo marcado (hurto/normal) y lo guarda como «última prueba»."""
        if not self.run_videos or t is None:
            return
        from .biblioteca import evaluate
        key = (id(t), id(t.alerts), len(t.alerts), t.state, tuple((v.kind, tuple(v.marks)) for v in self.run_videos))
        if key == self._results_key:
            return
        self._results_key = key
        done = {i for i, seg in enumerate(t.segments()) if seg["done"] and not seg["error"]}
        stamp = datetime.now().strftime("%d/%m %H:%M")
        changed = False
        for i, v in enumerate(self.run_videos):
            if i not in done:
                continue
            res = evaluate(v, [a for a in t.alerts if a.seg == i], TYPE_NAMES)
            self._results[i] = res
            name = getattr(self.detector, "name", "YOLO11n")
            text = f"{res['text']}{'' if name == 'YOLO11n' else ' · ' + name} ({stamp})"
            if v.last.rsplit(" (", 1)[0] != text.rsplit(" (", 1)[0]:  # (la fecha va al final, entre paréntesis)
                v.last, v.last_at = text, datetime.now().isoformat(timespec="seconds")
                self.lib.update(self.cam["id"], v)
                changed = True
        if changed:
            self._fill_library()

    # ---------- etiquetas para entrenar ----------
    @staticmethod
    def _alert_key(a) -> tuple:
        return (a.seg, a.type, a.track_id, round(a.ts, 1))

    def label_of(self, a) -> tuple[str | None, bool]:
        """(etiqueta, puesta a mano). Sin etiqueta a mano, la que surge de lo marcado en el video (hurto/normal)."""
        key = self._alert_key(a)
        if key in self.labels:
            return self.labels[key], True
        if self.run_videos and a.seg < len(self.run_videos):
            from .biblioteca import suggested_label
            return suggested_label(self.run_videos[a.seg], a), False
        if self.live_marks and self.tuner is not None and self.tuner.live:  # en vivo: cerca de un «⚑ Marcar hurto»
            from .biblioteca import matches
            if any(seg == a.seg and matches(ts, a.ts, a.type) for seg, ts in self.live_marks):
                return "hurto", False
        return None, False

    def set_label(self, label: str | None, ask: bool = False) -> None:
        """Etiqueta de la alerta elegida (teclas 1-4 o los botones «Fue:»; 0 la borra)."""
        sel = self.alist.curselection()
        if not sel or sel[0] >= len(self._alert_rows):
            if ask:
                self.app.mb.showinfo(NOMBRE, "Elegí primero una alerta de la lista (clic sobre ella) y después qué "
                                             "fue.", parent=self.top)
            return
        self.labels[self._alert_key(self._alert_rows[sel[0]])] = label
        self._alerts_key = None
        self._show_alerts(self.tuner)
        self.alist.selection_set(sel[0])

    def send_training(self, ask: bool = True) -> None:
        """Manda las alertas de prueba etiquetadas como ejemplos para entrenar el modelo del cliente (no le llegan a
        nadie). Si una ya se había mandado, se actualiza su etiqueta. `ask=False`: ya se preguntó (al terminar un clip)."""
        t = self.tuner
        if t is None:
            return
        rows = [(a, self.label_of(a)[0]) for a in list(t.alerts)]
        rows = [(a, lab) for a, lab in rows if lab]
        if not rows:
            return self.app.mb.showinfo(NOMBRE, "No hay alertas etiquetadas. Elegí una alerta de la lista y apretá 1 "
                                                "(hurto), 2 (sospechoso), 3 (normal) o 4 (falsa alarma). En los videos "
                                                "marcados como hurto o normal se etiquetan solas.", parent=self.top)
        counts = ", ".join(f"{n} {LABEL_NAMES.get(k, k).lower()}" for k, n in
                           sorted(Counter(lab for _a, lab in rows).items()))
        client = self.info["camera"].get("client_name") if self.info else ""
        if ask and not self.app.mb.askyesno(NOMBRE, f"¿Mandar {len(rows)} alerta(s) etiquetada(s) al entrenamiento del modelo "
                                            f"de {client or 'este cliente'}? ({counts})\n\nNo le llegan a nadie y no se "
                                            "ven en la web del cliente: solo sirven para que el modelo aprenda qué es "
                                            "hurto y qué no en sus cámaras.", parent=self.top):
            return
        cid = self.cam["id"]
        jobs = []
        for a, lab in rows:
            smp = t.sample_at(a.index)
            img = t.render(a.index, objects=False)
            if smp is None or img is None:
                continue  # en vivo, el momento ya se descartó (se recuerdan 10 min)
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            video = self.run_videos[a.seg] if self.run_videos and a.seg < len(self.run_videos) else None
            jobs.append((a, lab, smp, jpg.tobytes() if ok else b"", video))
        names = list(t.seg_names)

        def work():
            import json as _json

            from .biblioteca import live_uuid, sample_uuid
            sent = 0
            for a, lab, smp, jpg, video in jobs:
                uuid = sample_uuid(cid, video, a) if video else live_uuid(cid, a)
                meta = {"camera_id": cid, "uuid": uuid, "type": a.type, "label": lab, "features": a.features,
                        "description": a.description, "track_id": a.track_id, "video_ts": a.ts,
                        "occurred_at": a.wall.isoformat() if a.wall else None,
                        "bbox": list(a.bbox) if a.bbox else None, "frame_size": list(smp.size), "score": a.score,
                        "video": video.name if video else (names[a.seg] if a.seg < len(names) else "en vivo")}
                self.app.api.call("POST", "/api/training/samples", data={"meta": _json.dumps(meta)},
                                  files={"snapshot": ("alerta.jpg", jpg, "image/jpeg")})
                sent += 1
            return sent

        def done(sent):
            self.app.mb.showinfo(NOMBRE, f"Listo: {sent} ejemplo(s) para entrenar. Cuando haya suficientes (al menos 30, "
                                         "con 8 hurtos o sospechosos y 8 normales o falsas alarmas), entrená el filtro "
                                         "de alertas en la pestaña «Entrenar IA hurtos».", parent=self.top)
        self.train_btn.configure(text="Mandando…")
        self.app.bg.run(work, lambda n: (self.train_btn.configure(text="Mandar a entrenar"), done(n)),
                        lambda e: (self.train_btn.configure(text="Mandar a entrenar"),
                                   self.app.mb.showerror(NOMBRE, str(e), parent=self.top)))

    # ---------- tiempos y zonas ----------
    def apply_times(self) -> None:
        """«Probar estos tiempos»: los tiempos de las reglas y los gestos elegidos se aplican a lo analizado (sin
        guardarlos)."""
        times, gestures = self._times(), self._gestures_body()
        if times is None or gestures is None:
            return
        self._tested = True
        self._show_dirty()
        self._apply(times, gestures)

    def _apply(self, times: dict[str, float], gestures: dict) -> None:
        """Tiempos y gestos al análisis de esta ventana y al motor: se recalcula todo sin volver a detectar ni a mirar
        la postura. Si lo analizado no tenía la postura (los gestos estaban apagados), se vuelve a analizar."""
        try:
            analysis = self._merged(times, gestures)
        except ValueError as exc:
            return self.app.mb.showerror(NOMBRE, f"Los gestos tienen un error: {exc}", parent=self.top)
        if analysis == self.analysis:
            return
        self.analysis = analysis
        self._rules_text()
        if self.tuner is not None:
            t = self.tuner
            self.app.bg.run(lambda: t.set_times(times, gestures=gestures), lambda need: self._after_apply(t, need),
                            lambda e: self.app.mb.showerror(NOMBRE, str(e), parent=self.top))

    def _merged(self, times: dict[str, float], gestures: dict) -> dict:
        """El análisis de esta ventana con estos tiempos y gestos (ValueError si los gestos están mal)."""
        from .ajuste import with_gestures
        # lo que no se toca acá (take_window, min_person_px…) sigue como rige en la cámara (o como está guardado)
        raw = {k: v for k, v in ((self.info or {}).get("raw", {}).get("gestures") or {}).items() if k != "enabled"}
        gestures = {**(self.analysis.get("gestures") or raw), **gestures}
        return with_gestures({**self.analysis, "rules": {**(self.analysis.get("rules") or {}), **times}}, gestures)

    def _after_apply(self, t, needs_pose: bool) -> None:
        """Ya se recalculó. Con gestos nuevos (o la IA de movimientos de hurto, que también mira la postura) sobre algo
        analizado sin mirar la postura: los videos se vuelven a analizar (en vivo, la postura se mira desde ahora)."""
        self._redraw()
        if t is not self.tuner or self.closed:
            return
        if not needs_pose:
            if t.live:
                self._note = ""  # p. ej. se volvieron a apagar los gestos
            return
        ia = bool(getattr(t, "ia_on", False))
        what = ("los gestos y la IA de hurtos" if ia and t.gestures_on else "la IA de hurtos" if ia else "los gestos")
        if t.live:
            self._note = f"desde ahora se mira la postura, para {what} (lo de antes se analizó sin mirarla)"
            self._note_until = time.monotonic() + 20.0
        else:
            if self.run_videos:
                self._start(library=self.run_videos)
            else:
                self._start(videos=list(t.videos))
            self._note = f"se vuelve a analizar mirando la postura, para {what}"

    def _confirm_live(self) -> str | None:
        if not (self.info or {}).get("analyzed"):
            return None
        return (f"«{self.cam['name']}» ya se analiza en las máquinas de análisis: lo que guardes empieza a regir ahí "
                "enseguida y puede dar alertas reales a los empleados."
                + (f"\n\n{FAR_LOAD_WARN}" if self._far_new() else "") + "\n\n¿Guardar igual?")

    def _far_new(self, analyzed: bool = True) -> bool:
        """«Personas lejos» está tildada y las máquinas todavía no la tienen (no estaba guardada o, con
        `analyzed=False`, la cámara todavía no se analiza): pesa por 4 cámaras en el reparto."""
        det = self._detection_form()
        return bool(det and det.far and (not self._saved_det.far or not analyzed))

    def save_times(self, then: Callable[[], None] | None = None) -> None:
        """«Guardar»: los tiempos van a `rules`, los gestos aparte, a `gestures` (nunca mezclados: un agente viejo
        rechaza en `rules` nombres que no conoce y deja de analizar la cámara), y la detección de personas a
        `detection` (solo si cambió)."""
        times, gestures = self._times(), self._gestures_body()
        if times is None or gestures is None or self.info is None:
            return
        self._flush_detection()  # (lo que se analiza acá es lo que se guarda)
        det = self._detection_form(warn=True)
        if det is None:
            return
        warn = self._confirm_live()
        if then is None and warn and not self.app.mb.askyesno(NOMBRE, warn, parent=self.top):
            return
        raw = self.info["raw"]
        rules = {**(raw.get("rules") or {}), **times}
        body = {"zones": raw.get("zones") or [], "rules": rules}
        saved_gestures = self._gestures_save(gestures)
        if saved_gestures is not None:
            body["gestures"] = saved_gestures
        if det != self._saved_det:  # (None en el servidor = no cambia: si no se tocó, no se manda)
            body["detection"] = det.to_dict(compact=False)
        cid, view = self.cam["id"], self._view()

        def work():
            saved = self.app.api.put(f"/api/cameras/{cid}/analysis", body)
            if (self.info or {}).get("tuning", "sin_ajustar") == "sin_ajustar":
                self.app.api.post(f"/api/cameras/{cid}/tuning", {"status": "en_ajuste"})
                self.info["tuning"] = "en_ajuste"
            return saved

        def done(saved):
            raw["rules"] = rules
            unknown = []  # un servidor sin actualizar responde bien pero descarta lo que no conoce: decirlo
            if saved_gestures is not None:
                raw["gestures"] = saved_gestures
                if isinstance(saved, dict) and "gestures" not in saved:
                    unknown.append("los gestos")
            if "detection" in body:
                if isinstance(saved, dict) and "detection" not in saved:
                    unknown.append("la sensibilidad de detección")
                else:
                    self._saved_det = det
            if unknown:
                self.app.mb.showwarning(
                    NOMBRE, "Se guardaron las zonas y los tiempos, pero el servidor todavía no conoce "
                            f"{' ni '.join(unknown)}: eso no quedó guardado. Avisá para que lo actualicen.",
                    parent=self.top)
            self._tested, self._saved_view = False, view
            self._show_dirty()
            self.app.config_saved()
            self._apply(times, gestures)  # lo que se analiza acá es lo guardado (aunque no se haya «probado»)
            self._eff_gestures = self.analysis.get("gestures")  # y es lo que rige ahora
            if then:
                then()
        self.app.bg.run(work, done, lambda e: self.app.mb.showerror(NOMBRE, str(e), parent=self.top))

    def edit_zones(self) -> None:
        if self.info is None:
            return
        times = self._times() or {}
        img = self.tuner.image(self.index) if self.tuner is not None else None
        feet = self.tuner.footmap() if self.tuner is not None else None
        note = None
        if img is None and not self.cam.get("has_preview"):  # sin video todavía: un cuadro de un clip suyo, si hay
            img = self.app._clip_frame(self.cam)
            note = "Imagen de un clip de esta cámara" if img is not None else None
        cam = {**self.cam, "zones": self.info["raw"].get("zones") or [],
               "rules": {**(self.info["raw"].get("rules") or {}), **times}}
        gestures = self._gestures_body(warn=False)  # los gestos que se están probando se guardan con las zonas
        cam["save_gestures"] = self._gestures_save(gestures) if gestures is not None else None
        self._flush_detection()  # y la detección (si cambió)
        det = self._detection_form()
        cam["save_detection"] = det.to_dict(compact=False) if det is not None and det != self._saved_det else None
        ZonesEditor(self.app, cam, image=img, on_saved=self.zones_saved, confirm=self._confirm_live(), footmap=feet,
                    note=note)

    def zones_saved(self, _body: dict, external: bool = False) -> None:
        """Se guardaron zonas (y tiempos) en el editor: traer la configuración nueva y recalcular. `external`: las
        guardó otro editor (el de la barra), que no trae los tiempos, gestos y detección que se están probando acá:
        esos se conservan."""
        if self.info is None or self.detector is None:
            self._reload = True  # todavía se está preparando: al terminar se vuelve a pedir
            return
        self._flush_detection()  # (una sensibilidad recién tocada: que el motor ya la tenga)
        tested = None
        if external and self.dirty:  # lo que se estaba probando acá (tiempos, gestos, detección), para no perderlo
            tested = (self._times_raw(), self._tested)

        def done(info):
            if self.closed:
                return
            self.info = {**info}
            self.analysis = info["camera"].get("analysis") or {}
            self._fill_times()  # lo guardado (con los tiempos y gestos que se estaban probando)
            self._counts_key = None
            if tested is not None:
                self._restore_times(*tested)  # (cambia `self.analysis`: abajo se aplica junto con las zonas)
            if self.tuner is not None:
                det = DetectionConfig.from_dict(self.analysis.get("detection"))
                if not self.tuner.live and det != self._det_run:
                    # la detección guardada cambió por fuera (en «Editar» u otro usuario): lo analizado se detectó con
                    # la anterior y el motor no vuelve a detectar solo (`Tuner.set_analysis`)
                    return self._reanalyze_clips(self._det_run, det, external=True)
                if self.tuner.live:
                    self._note = "zonas guardadas: ya cuenta con ellas"
                    self._note_until = time.monotonic() + 15.0
                t, analysis = self.tuner, self.analysis

                def work():
                    t.set_analysis(analysis)
                    return t.needs_pose()
                self.app.bg.run(work, lambda need: self._after_apply(t, need),
                                lambda e: self.app.mb.showerror(NOMBRE, str(e), parent=self.top))
        self.app.bg.run(lambda: self.agent.client.tune(self.cam["id"]), done,
                        lambda e: self.app.mb.showerror(NOMBRE, str(e), parent=self.top))

    def _times_raw(self) -> tuple:
        """Lo escrito en las casillas de tiempos, gestos y detección (tal cual, para volver a ponerlo)."""
        return ({k: v.get() for k, v in self.tv.items()}, {k: v.get() for k, v in self.gv.items()},
                {k: v.get() for k, v in self.gs.items()}, self.g_take.get(), (self.det_sens.get(), self.det_far.get()))

    def _restore_times(self, raw: tuple, tested: bool) -> None:
        """Vuelve a poner en las casillas lo que se estaba probando y lo aplica al análisis (sin guardarlo)."""
        tv, gv, gs, take, (sens, far) = raw
        self._filling = True  # la detección se aplica abajo, con lo demás (sin la espera de `_detection_changed`)
        try:
            self.det_sens.set(sens)
            self.det_far.set(far)
        finally:
            self._filling = False
        for k, val in tv.items():
            self.tv[k].set(val)
        for k, val in gv.items():
            self.gv[k].set(val)
        for k, val in gs.items():
            self.gs[k].set(val)
        self.g_take.set(take)
        self._tested = tested
        self._show_dirty()
        times, gestures = self._times(), self._gestures_body(warn=False)
        merged = self._merged(times, gestures) if times is not None and gestures is not None else None
        if merged is not None:
            self.analysis = merged
        det = self._detection_form()
        if det is not None:  # (el motor ya la estaba usando: `zones_saved` le pasa este análisis)
            from .ajuste import with_detection
            self._det_applied = det
            self.analysis = with_detection(self.analysis, det)
        self._rules_text()

    # ---------- aprobar y cerrar ----------
    def approve(self) -> None:
        if self.info is None:
            return
        msg = (f"¿Aprobar «{self.cam['name']}» y mandarla a analizar en las máquinas de análisis?\n\nDesde ahí da alertas "
               "de verdad (les llegan a los empleados) y métricas.")
        if self.dirty:
            msg += "\n\nLos tiempos, gestos y la detección que estás probando se guardan."
        if self._far_new(analyzed=bool(self.info.get("analyzed"))):
            msg += f"\n\n{FAR_LOAD_WARN}"
        if not self.app.mb.askyesno(NOMBRE, msg, parent=self.top):
            return
        cid, notes = self.cam["id"], self.notes.get().strip()

        def send():
            def work():
                return self.app.api.post(f"/api/cameras/{cid}/tuning",
                                         {"status": "aprobada", "notes": notes, "analyze": True})

            def done(res):
                self.app.config_saved()
                self.app.room_warning(res, parent=self.top)
                where = (res or {}).get("analyzer_name")
                self.app.mb.showinfo(NOMBRE, f"«{self.cam['name']}» quedó aprobada " + (
                    f"y la tiene la máquina «{where}»: empieza a analizarla en menos de un minuto." if where else
                    "pero ahora no hay ninguna máquina de análisis en línea: la toma la primera que se prenda (mirá "
                    "el «Estado» en Clientes)."), parent=self.top)
                self.close(force=True)
            self.app.bg.run(work, done, lambda e: self.app.mb.showerror(NOMBRE, str(e), parent=self.top))
        if self.dirty:
            self.save_times(then=send)
        else:
            send()

    def close(self, force: bool = False) -> None:
        if not force and self.dirty and not self.app.mb.askyesno(
                NOMBRE, "Hay tiempos, gestos o la detección de personas cambiados sin guardar. ¿Cerrar igual?",
                parent=self.top):
            return
        self.closed = True
        if self._det_after is not None:
            try:
                self.top.after_cancel(self._det_after)
            except Exception:  # noqa: BLE001
                pass
            self._det_after = None
        if self.tuner is not None:
            self.tuner.stop()
        if self in self.app._tune_windows:
            self.app._tune_windows.remove(self)
        try:
            self.top.destroy()
        except Exception:  # noqa: BLE001
            pass

    # ---------- recorrer lo analizado ----------
    def toggle_play(self) -> None:
        t = self.tuner
        if t is None:
            return
        if self.playing:
            self.playing = False
            self.play_btn.configure(text="▶")
            return
        first, end = t.bounds()
        if end <= first:
            return
        if self.index is None or self.index >= end - 1:
            self.index = first
        self._play_f = float(self.index)
        self.playing = True
        self.play_btn.configure(text="⏸")

    def on_scale(self, value) -> None:
        if self._setting_scale:
            return
        self.index = int(float(value))
        self.playing = False
        self.play_btn.configure(text="▶")

    def follow(self) -> None:
        self.index, self.playing = None, False
        self.play_btn.configure(text="▶")

    def goto_alert(self, _ev=None) -> None:
        sel = self.alist.curselection()
        if sel and sel[0] < len(self._alert_rows):
            self.index, self.playing = self._alert_rows[sel[0]].index, False
            self.play_btn.configure(text="▶")

    def _redraw(self) -> None:
        self._shown, self._alerts_key = None, None

    def _log_click(self, ev) -> None:
        try:
            if ev.widget.winfo_class() not in ("TButton", "TMenubutton", "TCheckbutton"):
                return
            log.info("Ventana de la cámara: clic en «%s» (%d, %d)", ev.widget.cget("text"), ev.x_root, ev.y_root)
        except Exception:  # noqa: BLE001 - es solo diagnóstico
            pass

    def tick(self) -> None:
        if self.closed:
            return
        try:
            self._tick()
        except Exception:  # noqa: BLE001 - la ventana sigue aunque falle un dibujo
            log.exception("Ajuste: error en la ventana")
        self.top.after(100, self.tick)

    def _tick(self) -> None:
        t = self.tuner
        now = time.monotonic()
        dt, self._last_tick = now - self._last_tick, now
        if t is None:
            return
        first, end = t.bounds()
        if self._goto is not None and not t.live:
            self._goto_moment(t, first, end)
        if end > first:
            if self.playing:
                self._play_f = min(max(self._play_f, first) + dt * t.process_fps, end - 1)
                self.index = int(self._play_f)
                if self.index >= end - 1:
                    self.playing = False
                    self.play_btn.configure(text="▶")
            idx = end - 1 if self.index is None else min(max(self.index, first), end - 1)
            feet = t.footmap() if self.show_feet.get() else None
            key = (id(t), idx, id(t.alerts), id(t.marks), self.show_objects.get(), id(feet))
            if key != self._shown:
                img = t.render(idx, objects=self.show_objects.get())
                if img is not None and feet is not None:
                    from core.pisadas import overlay
                    img = overlay(img, feet, alpha=0.45)
                if img is not None:
                    self.photo = ppm_photo(self.app.tk, img, self.W, self.H)
                    self.canvas.delete("all")
                    self.canvas.create_image(self.W // 2, self.H // 2, image=self.photo, anchor="center")
                self._shown = key
                s = t.sample_at(idx)
                if s is not None:
                    self.pos.configure(text=f"{t.clock_text(s)} · cuadro {idx - first + 1} de {end - first}"
                                            + ("" if self.index is not None else " · mostrando el último"))
            self._show_counts(t, idx)
            if (first, end, idx) != self._scale_state:  # sin tocar la barra si no cambió (cada 100 ms)
                self._scale_state = (first, end, idx)
                self._setting_scale = True
                self.scale.configure(from_=first, to=max(first, end - 1))
                self.scale.set(idx)
                self._setting_scale = False
            if t.live and not self.preview_sent:  # la cámara queda con imagen (para dibujar zonas y en la lista)
                self.preview_sent = True
                jpg = t.sample_at(end - 1).jpg
                self.app.bg.run(lambda: self.agent.client.preview(self.cam["id"], jpg), None, lambda e: None)
        else:
            self._show_counts(t, None)
        if now - self._stats_at > 1.0:  # los números se calculan una vez por segundo, no en cada vuelta
            self._stats_at = now
            self._live_stats = t.stats() if t.live else None
            self._show_stats(t)
        self._show_state(t)
        self._library_results(t)
        self._show_alerts(t)
        self._clip_verdict(t)
        if getattr(self.detector, "device", None) != getattr(self, "_det_device", None):  # p. ej. pasó al procesador
            self._det_device = getattr(self.detector, "device", None)
            self._set_detector_text()
            self._rules_text()

    def _goto_moment(self, t, first: int, end: int) -> None:
        """Se volvió a analizar el clip que se estaba mirando (`_reanalyze_clips`): apenas el análisis llega a ese
        momento, la imagen vuelve ahí (mientras tanto muestra lo que se va analizando)."""
        seg, ts = self._goto
        for i in range(max(first, self._goto_from), end):
            smp = t.sample_at(i)
            if smp is None:
                continue
            if smp.seg == seg and smp.ts >= ts - 1e-3:
                self.index, self._goto = i, None
                return
            if smp.seg > seg:  # (el momento quedó después del final del clip: su último cuadro)
                self.index, self._goto = max(first, i - 1), None
                return
        self._goto_from = end
        if t.state in ("listo", "detenido", "error"):
            self._goto = None

    def _show_counts(self, t, idx: int | None) -> None:
        """La tabla «Personas por zona»: cuántas entraron a cada zona hasta el cuadro que se ve y cuántas hay en ese
        momento (`Tuner.counts_at`: las mismas reglas que las métricas de las máquinas)."""
        c = t.counts_at(idx) if t is not None and idx is not None else None
        zones = list(t.zones) if t is not None else []
        key = (id(t), id(c), tuple((z.name, z.wait) for z in zones))
        if key == self._counts_key:
            return
        self._counts_key = key
        self.ztree.delete(*self.ztree.get_children())
        if t is None:
            self.zcap.configure(text="")
            return
        if not zones:
            self.ztree.insert("", "end", text="Sin zonas todavía", values=("", "", "", "tocá «✎ Marcar zonas»"))
            self.zcap.configure(text="Apenas guardes las zonas, se cuenta cuántas personas entran a cada una.")
            return
        c = c or {}
        for z in zones:
            zc = (c.get("zones") or {}).get(z.name) or {"visits": 0, "now": 0}
            if z.type == "entrance" and (z.direction or z.line):
                entered = f"{zc.get('entries', 0)} · salieron {zc.get('exits', 0)}"
            elif z.type == "staff":
                entered = f"personal: {zc.get('staff', 0)}"
            else:
                entered = str(zc.get("visits", 0))
            self.ztree.insert("", "end", text=z.name, values=(ZONE_NAMES.get(z.type, z.type).split(" (")[0], entered,
                                                               zc.get("now") or "", zone_extra_text(z, zc)))
        rule = "personas vistas 2 s o más que pisaron la zona, sin el personal: como las métricas"
        if any(z.wait for z in zones):
            rule += f"; espera: clientes {WAIT_MIN_SECONDS:g} s o más en la zona"
        if not c:
            cap = "Esperando video…"
        elif t.live:
            since = c.get("since")
            cap = f"Desde las {since:%H:%M:%S} ({rule})." if since else f"Contado {rule}."
        else:
            smp = t.sample_at(idx) if idx is not None else None
            name = t.seg_names[smp.seg] if smp is not None and smp.seg < len(t.seg_names) else "el clip"
            cap = f"En «{name}», hasta lo que se ve ({rule})."
        if "empleados" in ((self.analysis or {}).get("plans") or ()) and not any(z.type == "staff" for z in zones):
            cap += " Para medir empleados, marcá la zona «Personal (empleados)»."  # (se los reconoce por esa zona)
        self.zcap.configure(text=cap)

    def _show_state(self, t) -> None:
        if t.live:
            st = self._live_stats or {"fps": 0}
            txt = {"iniciando": "Conectando…", "conectando": "Conectando con la cámara…",
                   "en_linea": f"En vivo · se analizan {st['fps'] or 0:.1f} cuadros por segundo en esta PC",
                   "sin_conexion": f"Sin conexión: {t.error}", "error": f"Error: {t.error}",
                   "detenido": "Detenido"}.get(t.state, t.state)
        else:
            n = len(t.videos)
            if t.state == "analizando":
                txt = f"Analizando video {t.seg_now + 1} de {n}: {t.seg_names[t.seg_now]} · {t.progress * 100:.0f} %"
            elif t.state == "listo":
                txt = (f"Listo: {n} video(s) analizados ({t.speed or 0:.1f} veces más rápido que el video). Recorrelos con "
                       "la barra o ▶.") + (" Se cortó a los 30 minutos de video." if t.truncated else "")
            elif t.state == "error":
                txt = f"Error: {t.error}"
            else:
                txt = "Preparando…"
            self.bar["value"] = t.progress * 100
        if self._note and not t.live and t.state in ("listo", "detenido", "error"):
            self._note = ""  # ya se volvió a analizar
        elif self._note and t.live and time.monotonic() > self._note_until:
            self._note = ""
        if txt != self._state_text:
            self._state_text = txt
            self.state_lbl.configure(text=txt)
        self._show_warn()

    WARN_ANALYZED = ("⚠ Esta cámara ya se analiza en las máquinas: las zonas y tiempos que guardes empiezan a regir "
                     "ahí enseguida (alertas reales). Probar tiempos sin guardar no cambia nada.")
    WARN_SHORT = "⚠ Ya se analiza en las máquinas"

    NOTE_MAX = 150  # letras que entran en los 2 renglones del aviso (medido en Linux, con la letra más ancha)

    def _show_warn(self) -> None:
        """El renglón de avisos, debajo del estado: «⚠ ya se analiza en las máquinas…» y la nota de lo que se acaba de
        cambiar (la detección, las zonas, los gestos). No va pegada al estado en negrita: ahí lo pasaba a 2 renglones y
        la ventana dejaba de entrar en 768 de alto. Mientras hay nota, ocupa el lugar del aviso fijo (los 2 renglones
        del aviso largo; con el aviso corto adelante si entra). Al guardar se vuelve a preguntar igual
        (`_confirm_live`)."""
        note = self._note
        if note:
            note = note[0].upper() + note[1:]
            text = note
            if self._warn_text and len(self.WARN_SHORT) + 3 + len(note) <= self.NOTE_MAX:
                text = f"{self.WARN_SHORT} · {note}"
        else:
            text = self._warn_text
        if text != self._warn_shown:
            self._warn_shown = text
            self.live_warn.configure(text=text, style="Aviso.TLabel" if self._warn_text or not note else "TLabel")

    def _show_alerts(self, t) -> None:
        alerts = t.alerts
        key = (id(t), id(alerts), len(alerts), self._results_key)
        if key == self._alerts_key:
            return
        self._alerts_key = key
        self._alert_rows = list(alerts)
        self.alist.delete(0, "end")
        for a in self._alert_rows:
            model = "" if a.score is None else f" · modelo {a.score:.2f}" + ("" if a.kept else " (la descartaría)")
            label, manual = self.label_of(a)
            tag = f"[{LABEL_NAMES.get(label, label).lower()}{'' if manual else '?'}] " if label else ""
            self.alist.insert("end", f"{tag}{t.clock_text(a)}   {TYPE_NAMES.get(a.type, a.type)}{model} · "
                                     f"{a.description}")
        if not self._alert_rows:
            self.alist.insert("end", "Todavía ninguna." if t.state not in ("listo",) else "Ninguna con estas zonas y tiempos.")
            self._alert_rows = []

    def _show_stats(self, t) -> None:
        st = t.stats()
        lines = []
        if st["frames"]:  # corto: el recuadro tiene 4 renglones (con barra para ver el resto)
            size = st.get("frame_size")  # (el tamaño importa para la detección: la máquina mira el del grabador)
            lines.append(f"Analizado: {fmt_dur(st['seconds'])}{f' en {size[0]}x{size[1]}' if size else ''} · personas "
                         f"distintas: {st['persons']} · con gente en el {st['people_pct']:.0f} % de los cuadros")
            per_hour = f" (≈ {st['per_hour']:.1f} por hora)" if st.get("per_hour") is not None else ""
            dropped = f" · el modelo entrenado descartaría {st['dropped']}" if st.get("dropped") else ""
            sens = (f" · sensibilidad {st['sensitivity']}" + (" · lejos" if st.get("far") else "")
                    if st.get("sensitivity") is not None else "")  # (con qué se detectó: se prueba en la barra)
            people = (f"Personas: {st['height_pct']:.0f} % del alto · confianza {st['conf']:.2f}{sens} · "
                      if st["detections"] else "")
            lines.append(f"{people}Alertas de prueba: {st['alerts']}{per_hour}{dropped}")
            if st.get("objects"):
                lines.append("YOLO también ve (% de los cuadros): " + ", ".join(f"{k} {v:.0f} %"
                                                                                  for k, v in st["objects"][:6]))
            door = st.get("door")
            if door:
                lines.append((f"Puerta: entraron {door['entries']} · salieron {door['exits']}" if door["door"] else
                              f"Puerta: pasaron {door['entries']} (sin sentido: marcala como línea en «✎ Marcar "
                              "zonas»)")
                             + (f" · personal {door['staff']}" if door["staff"] else "") + " → comparalo con tu conteo")
            pose = st.get("pose") or {}
            if st.get("gestures") and pose.get("people"):
                parts = []
                if pose.get("ok_pct") is not None:
                    parts.append(f"bien vista (hombros y caderas) en el {pose['ok_pct']:.0f} %")
                if pose.get("small_pct"):
                    parts.append(f"personas chicas para mirarla (menos del {pose['min_pct']:.0f} % del alto) "
                                 f"{pose['small_pct']:.0f} %")
                if parts:
                    lines.append("Postura: " + " · ".join(parts))
            if st.get("night_pct", 0) > 50:
                lines.append(f"Imagen de noche (infrarrojo) en el {st['night_pct']:.0f} % de los cuadros")
        if not t.live and not self.run_videos:
            for seg in t.segments():
                if seg["error"]:
                    res = seg["error"]
                elif not seg["alerts"]:
                    res = "sin alertas" if seg["done"] else "analizando…"
                else:
                    res = ", ".join(f"{TYPE_NAMES.get(a.type, a.type).lower()} {t.clock_text(a).split()[-1]}"
                                    for a in seg["alerts"][:4]) + ("…" if len(seg["alerts"]) > 4 else "")
                lines.append(f"• {seg['name']}: {res}")
        hints = t.hints()
        if hints:
            lines += [""] + [f"→ {h}" for h in hints]
        top = self.stats_txt.yview()[0]  # si bajó con la barra, que no vuelva arriba en cada actualización
        self.stats_txt.configure(state="normal")
        self.stats_txt.delete("1.0", "end")
        self.stats_txt.insert("1.0", "\n".join(lines) or "Esperando los primeros cuadros…")
        self.stats_txt.configure(state="disabled")
        self.stats_txt.yview_moveto(top)


class NamesWindow:
    """«Nombres e imágenes»: todas las cámaras de un cliente con su imagen, para reconocerlas y ponerles un nombre que
    diga qué muestran (las de Hik-Connect vienen como «camera 3@E02380030»). YOLO dice qué se ve en cada una y sugiere
    tipo y nombre (core/escena.py): es una pista, no una clasificación. «Traer imágenes nuevas» abre de a una las
    cámaras que no analiza una máquina, toma un cuadro y lo deja como imagen de la cámara; las que analiza una máquina
    usan la imagen que ella sube (no se le pide otra transmisión al grabador)."""

    TW, TH = 288, 162
    COLS = 4

    def __init__(self, app: Oficina, client: dict):
        self.app, self.client = app, client
        tk, ttk = app.tk, app.ttk
        self.agent = app.agent_of() if app.agent_of else None
        self.cams = sorted((c for c in app.cameras if c["client_id"] == client["id"]),
                           key=lambda c: (c.get("hpp_serial") or c.get("host") or "", c.get("channel") or 0, c["name"]))
        self.closed = False
        self.busy = False
        self.cards: dict[int, dict] = {}
        self.top, frm = app._dialog(f"Nombres e imágenes · {client['name']}")
        self.top.resizable(True, True)
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(2, weight=1)
        ttk.Label(frm, wraplength=self.COLS * (self.TW + 24), justify="left", text=(
            "Mirá la imagen y ponele a cada cámara un nombre que diga qué muestra (por ejemplo «Caja 1», «Heladeras», "
            "«Puerta»). Debajo, lo que ve la IA y un tipo sugerido: es una pista, puede equivocarse. El nombre se cambia "
            f"en {NOMBRE} (no en el grabador) y las alertas viejas pasan a mostrar el nombre nuevo.")).grid(
            row=0, column=0, columnspan=2, sticky="w")
        bar = ttk.Frame(frm)
        bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 4))
        self.fetch_btn = ttk.Button(bar, text="Traer imágenes nuevas", command=self.fetch_all)
        self.fetch_btn.pack(side="left")
        self.status = ttk.Label(bar, text="", foreground="#666")
        self.status.pack(side="left", padx=8)
        ttk.Button(bar, text="Cerrar", command=self.close).pack(side="right")
        ttk.Button(bar, text="Guardar nombres", command=self.save).pack(side="right", padx=4)
        outer = ttk.Frame(frm)
        outer.grid(row=2, column=0, columnspan=2, sticky="nsew")
        self.canvas = tk.Canvas(outer, width=self.COLS * (self.TW + 24), height=540, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas)
        self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.top.bind_all(seq, self._wheel, add="+")
        for i, cam in enumerate(self.cams):
            self._card(i, cam)
        self.status.configure(text="Buscando las imágenes…")
        # la lista de cámaras de la app puede estar vieja (por ejemplo, imágenes traídas recién): se pide de nuevo
        self.app.bg.run(lambda: self.app.api.get("/api/cameras"), self._start_previews,
                        lambda _e: self._start_previews(None))

    def _start_previews(self, fresh: list | None) -> None:
        if self.closed:
            return
        if fresh:
            by_id = {c["id"]: c for c in fresh}
            for cam in self.cams:
                cam["has_preview"] = bool(by_id.get(cam["id"], cam).get("has_preview"))
        self._run([(c, "preview") for c in self.cams if c.get("has_preview")])
        missing = sum(1 for c in self.cams if not c.get("has_preview"))
        self.status.configure(text=f"{missing} cámara(s) sin imagen: «Traer imágenes nuevas» las abre de a una."
                              if missing else "")

    def _wheel(self, ev) -> None:
        if self.closed or not str(ev.widget).startswith(str(self.top)):
            return
        step = -1 if getattr(ev, "num", 0) == 4 or getattr(ev, "delta", 0) > 0 else 1
        self.canvas.yview_scroll(step * 2, "units")

    def _card(self, i: int, cam: dict) -> None:
        tk, ttk = self.app.tk, self.app.ttk
        f = ttk.Frame(self.inner, padding=6, relief="groove")
        f.grid(row=i // self.COLS, column=i % self.COLS, padx=4, pady=4, sticky="n")
        cv = tk.Canvas(f, width=self.TW, height=self.TH, bg="#111", highlightthickness=0)
        cv.pack()
        cv.create_text(self.TW // 2, self.TH // 2, text="Sin imagen", fill="#888")
        where = (f"Grabador {cam.get('hpp_serial') or '—'} · canal {cam.get('channel')}" if cam.get("brand") == "hikconnect"
                 else f"{cam.get('host') or '—'} · canal {cam.get('channel')}")
        ttk.Label(f, text=where, foreground="#666").pack(anchor="w", pady=(4, 0))
        name = tk.StringVar(value=cam["name"])
        ttk.Entry(f, textvariable=name, width=38).pack(fill="x")
        prof = tk.StringVar(value=PROFILE_NAMES.get(cam.get("profile") or "general", PROFILE_NAMES["general"]))
        ttk.Combobox(f, textvariable=prof, values=list(PROFILE_NAMES.values()), state="readonly",
                     width=36).pack(fill="x", pady=(2, 0))
        ia = ttk.Label(f, text="", foreground="#666", wraplength=self.TW, justify="left")
        ia.pack(anchor="w", pady=(2, 0))
        sug_row = ttk.Frame(f)
        sug_row.pack(fill="x")
        sug = ttk.Label(sug_row, text="", foreground="#0a7d3a", wraplength=self.TW - 60, justify="left")
        sug.pack(side="left")
        btn = ttk.Button(sug_row, text="Usar", width=6, command=lambda cid=cam["id"]: self.use(cid))
        self.cards[cam["id"]] = {"canvas": cv, "name": name, "prof": prof, "ia": ia, "sug": sug, "btn": btn,
                                 "photo": None, "suggestion": None, "orig": (cam["name"], prof.get())}

    # ---------- imágenes e IA (en otro hilo, de a una cámara) ----------
    def _post(self, fn, arg=None) -> None:
        self.app.bg.q.put((fn, arg))

    def _run(self, items: list) -> None:
        if not items or self.agent is None:
            self.busy = False
            self.fetch_btn.configure(state="normal")
            return
        self.busy = True
        self.fetch_btn.configure(state="disabled")
        threading.Thread(target=self._work, args=(items,), daemon=True).start()

    def _work(self, items: list) -> None:
        from core.escena import describe, scene_detector

        from .nombres import grab_frame
        try:
            det = scene_detector(self.agent.model_path)
        except Exception as exc:  # noqa: BLE001 - sin modelo: se muestran las imágenes sin lo que ve la IA
            log.warning("Nombres e imágenes: sin detector (%s)", exc)
            det = None
        plans = tuple(self.client.get("plans") or ())
        ok = 0
        for n, (cam, how) in enumerate(items, 1):
            if self.closed:
                return
            try:
                if how == "preview":
                    data = self.app.api.download(f"/api/cameras/{cam['id']}/preview")
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        raise RuntimeError("la imagen guardada no se pudo leer")
                else:
                    self._post(lambda t: self.status.configure(text=t),
                               f"Imagen {n} de {len(items)}: abriendo «{cam['name']}»…")
                    img = grab_frame(how)
                    private = bool(cam.get("private"))
                    if private:  # identidad reservada: la foto se tapa antes de mostrarla o guardarla
                        img = self.agent.hide_faces(img)
                    okj, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if okj:
                        self.agent.client.preview(cam["id"], jpg.tobytes(), **({"faces": True} if private else {}))
                        cam["has_preview"] = True  # al volver a abrir la ventana, se baja esta imagen
                # (la sugerencia de tipo mira lo que mide esta cámara: vehículos en una que mide la estación =
                # surtidores; en una que no, la calle)
                mine = tuple(camera_measures(cam, self.client)) or plans
                info = describe(img, det, mine) if det is not None else None
                self._post(self._show, (cam["id"], img, info))
                ok += 1
            except Exception as exc:  # noqa: BLE001 - se muestra en la tarjeta de esa cámara
                self._post(self._fail, (cam["id"], str(exc)))
        self._post(self._finished, (ok, len(items)))

    def _show(self, arg) -> None:
        cid, img, info = arg
        card = self.cards.get(cid)
        if self.closed or card is None:
            return
        from core.escena import summary
        card["photo"] = ppm_photo(self.app.tk, img, self.TW, self.TH)
        cv = card["canvas"]
        cv.delete("all")
        cv.create_image(self.TW // 2, self.TH // 2, image=card["photo"])
        if info is None:
            return
        card["ia"].configure(text="La IA ve: " + summary(info))
        sg = info.get("suggestion")
        card["suggestion"] = sg
        if sg:
            card["sug"].configure(text=f"Sugerencia: «{sg['name']}», tipo {PROFILE_NAMES[sg['profile']].split(' (')[0]} "
                                       f"({sg['why']})")
            card["btn"].pack(side="right")

    def _fail(self, arg) -> None:
        cid, msg = arg
        card = self.cards.get(cid)
        if self.closed or card is None:
            return
        card["ia"].configure(text=f"Sin imagen: {msg[:160]}")

    def _finished(self, arg) -> None:
        ok, total = arg
        self.busy = False
        if self.closed:
            return
        self.fetch_btn.configure(state="normal")
        self.status.configure(text=f"Listo: {ok} de {total} imágenes." + ("" if ok == total else
                                                                           " Las que faltan dicen por qué."))

    def fetch_all(self) -> None:
        """Imagen nueva de cada cámara: las que analiza una máquina, la última que subió; las demás, se abren de a una."""
        if self.busy or self.agent is None:
            return
        self.busy = True
        self.fetch_btn.configure(state="disabled")
        self.status.configure(text="Preparando…")
        cams = list(self.cams)

        def plan():
            views = {v["id"]: v for v in self.agent.client.view([c["id"] for c in cams])}
            items = []
            for c in cams:
                v = views.get(c["id"])
                if v is None:  # deshabilitada: la imagen que tenga
                    if c.get("has_preview"):
                        items.append((c, "preview"))
                elif v.get("analyzed") and c.get("has_preview"):
                    items.append((c, "preview"))  # la sube la máquina cada 5 minutos
                else:
                    items.append((c, v["connection"]))
            return items

        def fail(exc):
            self.busy = False
            self.fetch_btn.configure(state="normal")
            self.status.configure(text=f"No se pudo: {exc}")
        self.app.bg.run(plan, lambda items: (setattr(self, "busy", False), self._run(items)), fail)

    def use(self, cid: int) -> None:
        card = self.cards[cid]
        sg = card.get("suggestion")
        if sg:
            card["name"].set(sg["name"])
            card["prof"].set(PROFILE_NAMES[sg["profile"]])

    # ---------- guardar y cerrar ----------
    def _changes(self) -> list[dict] | None:
        rows = []
        for cid, card in self.cards.items():
            name, prof = card["name"].get().strip(), card["prof"].get()
            if not name:
                self.app.mb.showwarning(NOMBRE, "Hay una cámara sin nombre.", parent=self.top)
                return None
            if (name, prof) != card["orig"]:
                key = next((k for k, t in PROFILE_NAMES.items() if t == prof), None)
                rows.append({"id": cid, "name": name, "profile": key if prof != card["orig"][1] else None})
        return rows

    def save(self) -> None:
        rows = self._changes()
        if rows is None:
            return
        if not rows:
            return self.app.mb.showinfo(NOMBRE, "No cambiaste ningún nombre ni tipo.", parent=self.top)

        def done(res):
            for r in rows:
                card = self.cards[r["id"]]
                card["orig"] = (card["name"].get().strip(), card["prof"].get())
            self.app.config_saved()
            self.app.mb.showinfo(NOMBRE, f"Guardado: {res['renamed']} nombre(s) y {res['retyped']} tipo(s).",
                                 parent=self.top)
        self.app.bg.run(lambda: self.app.api.post("/api/cameras/names", {"cameras": rows}), done,
                        lambda e: self.app.mb.showerror(NOMBRE, str(e), parent=self.top))

    def close(self) -> None:
        rows = self._changes()
        if rows and not self.app.mb.askyesno(NOMBRE, f"Hay {len(rows)} cambio(s) sin guardar. ¿Cerrar igual?",
                                             parent=self.top):
            return
        self.closed = True
        try:
            self.top.destroy()
        except Exception:  # noqa: BLE001
            pass


class RecordingWindow:
    """«Bajar grabación…»: tramos de la grabación de las cámaras elegidas (del disco del grabador, por Hik-Connect o por
    IP y puertos) a archivos MP4 en esta PC, de a uno, sin ffmpeg (agent/grabacion.py). Quedan en Descargas\\VIGIA y,
    para enseñarle a la IA con ellos se suben en «Entrenar IA hurtos» → «⬆ Subir clips…»."""

    def __init__(self, app: Oficina, cams: list[dict]):
        from .biblioteca import default_folder
        from .grabacion import CHUNK_MINUTES
        self.app, self.cams = app, cams
        tk, ttk = app.tk, app.ttk
        self.agent = app.agent_of() if app.agent_of else None
        self.pieces: list = []
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.closed = False
        self._add_lib = False  # (ya no se suman a los videos de prueba de la cámara: se suben en «Entrenar IA hurtos»)
        self._shown: list[tuple] = []
        names = ", ".join(c["name"] for c in cams[:4]) + (f" y {len(cams) - 4} más" if len(cams) > 4 else "")
        self.top, frm = app._dialog("Bajar grabación", width=640)
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        ttk.Label(frm, text=f"Cámaras: {names}", font=("Segoe UI", 10, "bold"), wraplength=600, justify="left").grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(frm, foreground="#666", wraplength=600, justify="left", text=(
            "Baja la grabación del grabador (no cambia nada en el grabador ni en Hik-Connect). Va de a un tramo: por "
            "Hik-Connect puede tardar lo mismo que dura el video.")).grid(row=1, column=0, columnspan=2, sticky="w",
                                                                         pady=(2, 8))
        today = datetime.now()
        self.day = tk.StringVar(value=today.strftime("%d/%m/%Y"))
        self.t1 = tk.StringVar(value="08:00")
        self.t2 = tk.StringVar(value="09:30")
        self.chunk = tk.StringVar(value=str(CHUNK_MINUTES))
        self.folder = tk.StringVar(value=str(default_folder()))
        self.add_lib = tk.BooleanVar(value=False)
        app._row(frm, 2, "Día (dd/mm/aaaa)", ttk.Entry(frm, textvariable=self.day, width=12))
        app._row(frm, 3, "Desde (hh:mm)", ttk.Entry(frm, textvariable=self.t1, width=8))
        app._row(frm, 4, "Hasta (hh:mm)", ttk.Entry(frm, textvariable=self.t2, width=8))
        app._row(frm, 5, "Tramos de (minutos)", ttk.Entry(frm, textvariable=self.chunk, width=8))
        ff = ttk.Frame(frm)
        ttk.Entry(ff, textvariable=self.folder, width=46).pack(side="left", fill="x", expand=True)
        ttk.Button(ff, text="Cambiar…", command=self.pick_folder).pack(side="left", padx=(4, 0))
        app._row(frm, 6, "Carpeta", ff)
        ttk.Label(frm, style="Suave.TLabel", wraplength=600, justify="left", text=(
            "Para enseñarle a la IA con lo que bajes: pestaña «Entrenar IA hurtos» → «⬆ Subir clips…» (abre esta "
            "misma carpeta).")).grid(row=7, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.tree = ttk.Treeview(frm, columns=("estado",), show="tree headings", height=8)
        self.tree.heading("#0", text="Tramo", anchor="w")
        self.tree.heading("estado", text="Estado", anchor="w")
        self.tree.column("#0", width=230)
        self.tree.column("estado", width=360)
        self.tree.grid(row=8, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
        self.status = ttk.Label(frm, text="", foreground="#666", wraplength=600, justify="left")
        self.status.grid(row=9, column=0, columnspan=2, sticky="w", pady=(4, 0))
        bb = ttk.Frame(frm)
        bb.grid(row=10, column=0, columnspan=2, sticky="e", pady=(8, 0))
        self.go_btn = ttk.Button(bb, text="Bajar", command=self.start)
        self.go_btn.pack(side="left")
        self.stop_btn = ttk.Button(bb, text="Detener", command=self.stop.set, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        ttk.Button(bb, text="Abrir carpeta", command=lambda: open_file(self.folder.get())).pack(side="left")
        ttk.Button(bb, text="Cerrar", command=self.close).pack(side="left", padx=(4, 0))
        self.top.after(300, self.tick)

    def pick_folder(self) -> None:
        from tkinter import filedialog
        d = filedialog.askdirectory(parent=self.top, initialdir=self.folder.get(), title="Dónde guardar la grabación")
        if d:
            self.folder.set(d)

    def _range(self) -> tuple[datetime, datetime, int] | None:
        try:
            day = datetime.strptime(self.day.get().strip(), "%d/%m/%Y")
            h1 = datetime.strptime(self.t1.get().strip(), "%H:%M")
            h2 = datetime.strptime(self.t2.get().strip(), "%H:%M")
            minutes = int(self.chunk.get().strip())
        except ValueError:
            self.app.mb.showwarning(NOMBRE, "Revisá el día (dd/mm/aaaa), las horas (hh:mm) y los minutos.",
                                    parent=self.top)
            return None
        start = day.replace(hour=h1.hour, minute=h1.minute)
        end = day.replace(hour=h2.hour, minute=h2.minute)
        if end <= start:
            end += timedelta(days=1)  # p. ej. de 22:00 a 02:00
        if start > datetime.now():
            self.app.mb.showwarning(NOMBRE, "Ese horario todavía no pasó.", parent=self.top)
            return None
        return start, min(end, datetime.now()), minutes

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        rng = self._range()
        if rng is None:
            return
        from .grabacion import plan
        try:
            self.pieces = plan(self.cams, rng[0], rng[1], Path(self.folder.get()), rng[2])
        except ValueError as exc:
            return self.app.mb.showwarning(NOMBRE, str(exc), parent=self.top)
        self.stop.clear()
        self._add_lib = self.add_lib.get()  # (el hilo de la descarga no toca variables de Tk)
        self.go_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status.configure(text="Pidiendo la conexión de las cámaras…")
        self.thread = threading.Thread(target=self._work, name="bajar-grabacion", daemon=True)
        self.thread.start()

    def _work(self) -> None:
        """En otro hilo: de a un tramo. La ventana se entera mirando `self.pieces` (tick)."""
        from .cameras import build_camera
        from .grabacion import download
        try:
            views = {v["id"]: v for v in self.agent.client.view([c["id"] for c in self.cams])}
        except Exception as exc:  # noqa: BLE001
            for p in self.pieces:
                p.state, p.detail = "error", f"No se pudo pedir la conexión: {exc}"
            return
        cams = {}
        for p in self.pieces:
            if self.stop.is_set():
                if p.state == "pendiente":
                    p.state = "detenido"
                continue
            v = views.get(p.camera_id)
            if v is None:
                p.state, p.detail = "error", "La cámara está deshabilitada"
                continue
            try:
                cam = cams.get(p.camera_id) or build_camera(v["connection"])
                cams[p.camera_id] = cam
            except Exception as exc:  # noqa: BLE001
                p.state, p.detail = "error", str(exc)
                continue
            download(cam, p, self.stop)
            if p.state in ("listo", "incompleto") and self._add_lib:
                self.app.library().add(p.camera_id, [str(p.path)])

    def tick(self) -> None:
        if self.closed:
            return
        from .grabacion import fmt_minutes
        rows = [(str(i), p.label, p.state, round(p.progress, 2), p.detail) for i, p in enumerate(self.pieces)]
        if rows != self._shown:
            self._shown = rows
            self.tree.delete(*self.tree.get_children())
            for i, p in enumerate(self.pieces):
                text = {"pendiente": "en espera", "bajando": f"bajando… {p.progress * 100:.0f} % "
                                                             f"({fmt_minutes(p.seconds)})",
                        "listo": f"✔ {p.path.name}", "incompleto": f"⚠ {p.detail}",
                        "error": f"✘ {p.detail}", "detenido": "detenido"}.get(p.state, p.state)
                self.tree.insert("", "end", iid=str(i), text=p.label, values=(text,))
        running = self.thread is not None and self.thread.is_alive()
        if self.pieces:
            done = sum(1 for p in self.pieces if p.state in ("listo", "incompleto"))
            bad = sum(1 for p in self.pieces if p.state == "error")
            txt = f"{done} de {len(self.pieces)} tramos bajados" + (f" · {bad} con error" if bad else "")
            if not running and done:
                txt += f". Están en {self.folder.get()}"
                txt += " y en los videos de prueba de cada cámara." if self._add_lib else "."
            self.status.configure(text=txt)
        if not running:
            self.go_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
        self.top.after(500, self.tick)

    def close(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            if not self.app.mb.askyesno(NOMBRE, "Se está bajando la grabación. ¿Detener y cerrar? (el tramo a medio "
                                                "bajar se descarta)", parent=self.top):
                return
            self.stop.set()
        self.closed = True
        try:
            self.top.destroy()
        except Exception:  # noqa: BLE001
            pass
