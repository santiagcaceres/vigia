from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import time
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

import httpx

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import AfterValidator, BaseModel, Field
from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import defer

# core.deteccion es Python puro: el servidor no puede importar core.detectors (trae OpenCV, que Vercel no tiene)
from core.agresion import AGGRESSION_TYPES, AggressionConfig
from core.deteccion import DetectionConfig
from core.gestos import ACTIVE_GESTURES, GESTURE_TYPES, RETIRED_GESTURES, GestureConfig
from core.metrics import (VEHICLE_KEYS, empty_bucket, merge_bucket, post_stats, restrict_bucket, station_ok,
                          table_stats, wait_stats, without_old_vehicles)
from core.rules import (EVENT_TYPES, EXTRA_FEATURES, FUERA_DE_HORARIO, NEW_ZONE_TYPES, NO_WAIT_TYPES, RETIRED_TYPES,
                        RULE_TYPES, TABLE_ZONE_TYPES, UNFILTERED_TYPES,
                        SEVERITY, clean_rules, parse_config)
from core.schedule import DEFAULT_MARGIN_MIN, normalize_hours
from core.scorer import FEATURE_NAMES, LABELS

from . import hikconnect, hpp, nube, objetos, pool, probe, training, vigilante
from .db import (ROLES, Agent, Alarm, AppCrash, AppSetting, Camera, CameraMetric, Client, ClientReport, CredentialAccess, Event,
                 FilterModel, Incident, LoginFailure, ObjectImage, ObjectJob, ObjectModel, ObjectVersion, SessionToken,
                 StaleFile, TheftModel, TrainingClip, User, VideoImport, iso, make_session_factory, utcnow)
from .security import SecretBox, hash_password, needs_rehash, new_token, password_problem, token_hash, verify_password
from .services import ClientNotifier, OperatorAlerts, _telegram, active_model, notice_tag, parse_occurred_at
from .storage import LocalStorage, Storage, StorageError, SupabaseStorage

log = logging.getLogger("vigia.server")

# la política de contenido de la web (la misma que vercel.json; una prueba las compara): scripts, estilos y fuentes
# solo propios, imágenes y videos propios o de los archivos firmados de Supabase, y nadie puede meter la web en un
# marco. Desde el 9 nov la web es solo para los clientes: sin la pestaña «Prueba» ya no hacen falta onnxruntime-web de
# jsdelivr, el WebAssembly ni los workers, ni «blob:» (lo usaba el editor de zonas del personal, ahora en la app)
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: https://*.supabase.co; media-src 'self' https://*.supabase.co; "
       "connect-src 'self' https://*.supabase.co; font-src 'self' data:; object-src 'none'; base-uri 'self'; "
       "form-action 'self'; frame-ancestors 'none'")
MAX_CREDENTIAL_CAMERAS = 300  # cámaras distintas por hora que una PC puede abrir (con la clave del grabador)
MAX_IMAGE = 2 * 1024 * 1024  # foto de una alerta o imagen de una cámara (una de 640 px pesa ~50 KB)
MAX_LIVE_FRAME = 512 * 1024  # cuadro en vivo (~30 KB)
# lo único que puede pedir la PC de un vendedor (en la app solo mira): la lista y el video de «En vivo», su latido y
# configuración (vacía: no analiza nada) y el link de Hik-Connect para verla
SELLER_PC_PATHS = re.compile(r"^/api/agent/(catalog|view|watch|status|config|cameras/\d+/stream-url)$")
# revisor (22 dic): solo evalúa alertas. Lo único que puede pedir su usuario (lo demás, y lo que se agregue después,
# 403): sus datos, las alertas con su foto y su clip, los nombres de los clientes, las zonas de las cámaras (el
# reproductor las dibuja) y la app. Y su PC: su latido (por él se entera de que llegó una alerta) y nada de cámaras
REVIEWER_PATHS = re.compile(r"^/api/(me(/password)?|meta|clients|cameras(/\d+)?|events(/\d+(/(snapshot|clip))?)?"
                            r"|app/(download|update|crash)|agent/session)$")
REVIEWER_PC_PATHS = re.compile(r"^/api/agent/(watch|status|config)$")
REVIEWER_APP = "1.64.0"  # la primera versión de la app que lo conoce (una anterior le mostraría todas las pestañas)
MAX_EVENTS_PER_HOUR = 120  # alertas de una cámara por hora
MAX_CRASH_REPORTS = 40  # cierres inesperados de la app que un usuario puede informar por día
MAX_CRASH_TEXT = 20_000
MAX_SUMMARY_ROWS = 60_000  # horas-cámara en /api/metrics y el PDF (≈ 7 cámaras todo un año)
MAX_EXPORT_ROWS = 20_000  # filas del Excel (≈ 4 MB: el tope de una respuesta de Vercel es 4,5)
MAX_MACHINES = int(os.getenv("VIGIA_MAX_MAQUINAS_SERVIDOR", "40"))  # máquinas de análisis dadas de alta a la vez
SECURITY_HEADERS = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
                    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
                    "Cross-Origin-Opener-Policy": "same-origin"}
COOKIE = "vigia_session"
PUBLIC_DIR = Path(__file__).resolve().parents[1] / "public"
VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".ts", ".m4v"}
STALE_CLAIM = timedelta(minutes=20)
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class Settings:
    data_dir: Path = Path("data")
    database_url: str | None = None
    secret_key: str | None = None
    supabase_url: str | None = None
    supabase_key: str | None = None
    bucket: str = "vigia"
    telegram_token: str | None = None
    public_url: str | None = None
    admin_user: str = "admin"
    admin_password: str | None = None
    cron_secret: str | None = None
    retention_days: int = 60
    max_import_bytes: int = 5 * 1024**3
    session_days: int = 14
    # el clip de una alerta: 10 s antes (se ve cuando agarró la cosa: un gesto mira hasta 10 s atrás) y 6 s después,
    # fijo. Con el tope = antes + después, la máquina no lo estira mientras se vea a la persona (8 dic, el dueño: «clips
    # más cortos y de a un tipo de alerta por clip»; del 22 oct al 8 dic el clip iba desde que apareció la persona
    # hasta que se fue, hasta 3 minutos, y la alerta quedaba en la mitad del video)
    clip_pre_seconds: float = 10.0
    clip_post_seconds: float = 6.0
    clip_max_seconds: float = 16.0
    serve_public: bool = True
    on_vercel: bool = False
    # Aviso interno al operador (equipo propio) de que hay clips para revisar
    operator_chat_id: str | None = None
    operator_webhook: str | None = None
    # Avisos del sistema (máquina de análisis caída, cámaras que no se analizan: server/vigilante.py), al equipo
    system_telegram_chats: list[str] = field(default_factory=list)
    system_emails: list[str] = field(default_factory=list)
    # Canales para avisar al cliente (opcionales, se activan si están configurados)
    twilio_sid: str | None = None
    twilio_token: str | None = None
    twilio_whatsapp_from: str | None = None
    resend_api_key: str | None = None
    email_from: str | None = None
    report_link_days: int = 14
    # Hik-Partner Pro OpenAPI (alarmas de los DVR por webhook)
    hpp_app_key: str | None = None
    hpp_secret_key: str | None = None
    hpp_sign_secret: str | None = None
    alarm_timezone: str = "America/Montevideo"  # hora de los DVR que todavía no tienen cámara asignada
    alarm_merge_seconds: float = 20.0  # disparos seguidos de la misma cámara se juntan en una alarma
    alarm_max_window_seconds: float = 120.0
    alarm_ready_delay_seconds: float = 20.0  # el DVR tarda en tener disponible lo recién grabado
    live_seconds: float = 45.0  # cuánto sigue "en vivo" una cámara después del último latido del panel
    # Actualización de la app de escritorio: última versión publicada en GitHub Releases
    github_repo: str = "santiagcaceres/vigia"
    github_token: str | None = None  # solo si el repositorio pasa a privado: token de solo lectura (Contents: read)
    missing: list[str] = field(default_factory=list)

    @classmethod
    def from_env(cls) -> "Settings":
        st = cls(
            data_dir=Path(os.getenv("DATA_DIR", "data")),
            database_url=os.getenv("DATABASE_URL") or None,
            secret_key=os.getenv("SECRET_KEY") or None,
            supabase_url=os.getenv("SUPABASE_URL") or None,
            supabase_key=os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or None,
            bucket=os.getenv("SUPABASE_BUCKET", "vigia"),
            telegram_token=os.getenv("TELEGRAM_BOT_TOKEN") or None,
            public_url=os.getenv("PUBLIC_URL") or None,
            admin_user=os.getenv("ADMIN_USER", "admin"),
            admin_password=os.getenv("ADMIN_PASSWORD") or None,
            cron_secret=os.getenv("CRON_SECRET") or None,
            retention_days=int(os.getenv("RETENTION_DAYS", "60")),
            clip_pre_seconds=float(os.getenv("CLIP_PRE_SECONDS", "10")),
            clip_post_seconds=float(os.getenv("CLIP_POST_SECONDS", "6")),
            clip_max_seconds=float(os.getenv("CLIP_MAX_SECONDS", "16")),
            alarm_merge_seconds=float(os.getenv("ALARM_MERGE_SECONDS", "20")),
            alarm_max_window_seconds=float(os.getenv("ALARM_MAX_WINDOW_SECONDS", "120")),
            on_vercel=bool(os.getenv("VERCEL")),
            operator_chat_id=os.getenv("OPERATOR_TELEGRAM_CHAT_ID") or None,
            operator_webhook=os.getenv("OPERATOR_WEBHOOK_URL") or None,
            system_telegram_chats=[x.strip() for x in os.getenv("SYSTEM_TELEGRAM_CHAT_ID", "").split(",") if x.strip()],
            system_emails=[x.strip() for x in os.getenv("SYSTEM_EMAIL_TO", "").split(",") if x.strip()],
            twilio_sid=os.getenv("TWILIO_ACCOUNT_SID") or None,
            twilio_token=os.getenv("TWILIO_AUTH_TOKEN") or None,
            twilio_whatsapp_from=os.getenv("TWILIO_WHATSAPP_FROM") or None,
            resend_api_key=os.getenv("RESEND_API_KEY") or None,
            email_from=os.getenv("EMAIL_FROM") or None,
            report_link_days=int(os.getenv("REPORT_LINK_DAYS", "14")),
            hpp_app_key=os.getenv("HPP_APP_KEY") or None,
            hpp_secret_key=os.getenv("HPP_SECRET_KEY") or None,
            hpp_sign_secret=os.getenv("HPP_WEBHOOK_SECRET") or None,
            alarm_timezone=os.getenv("ALARM_TIMEZONE", "America/Montevideo"),
            github_repo=os.getenv("GITHUB_REPO", "santiagcaceres/vigia"),
            github_token=os.getenv("GITHUB_TOKEN") or None,
        )
        if st.on_vercel:
            st.serve_public = False  # Vercel sirve public/ desde su CDN
            if not st.public_url and os.getenv("VERCEL_PROJECT_PRODUCTION_URL"):
                st.public_url = "https://" + os.environ["VERCEL_PROJECT_PRODUCTION_URL"]
            for name, val in (("DATABASE_URL", st.database_url), ("SECRET_KEY", st.secret_key),
                              ("SUPABASE_URL", st.supabase_url), ("SUPABASE_SECRET_KEY", st.supabase_key),
                              ("ADMIN_PASSWORD", st.admin_password)):
                if not val:
                    st.missing.append(name)
        return st


# ---------------------------------------------------------------- esquemas
# planes que contrata un cliente (y que cada cámara elige medir): los mismos que PLAN_NAMES, en ese orden
PlanName = Literal["hurto", "comercio", "estacion", "empleados", "gastronomia", "objetos", "violencia", "acoso"]


def _host(v: str | None) -> str | None:
    """IP o nombre (DDNS) de un grabador, sin http://, puerto, ruta ni usuario: el servidor y las máquinas arman con eso
    las direcciones, así que algo como «otro-host/ruta?x#» las desviaría a otro lado."""
    v = v.strip() if isinstance(v, str) else v
    if v and not probe.valid_host(v):
        raise ValueError("Poné solo la IP o el DDNS del grabador (sin http://, puerto, ruta ni usuario): el puerto y el "
                         "canal van en sus campos y un link RTSP completo, en «Link RTSP»")
    return v


HostStr = Annotated[str, AfterValidator(_host)]


class TrainingVideoIn(BaseModel):
    size: int | None = Field(None, ge=0)  # bytes de la copia (para avisar antes de subir algo que no entra)


class LoginIn(BaseModel):
    username: str = Field(max_length=80)
    password: str = Field(max_length=200)


class ClientIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    timezone: str = "America/Argentina/Buenos_Aires"
    telegram_chat_id: str | None = None
    contact_whatsapp: str | None = Field(None, max_length=32)
    contact_email: str | None = Field(None, max_length=200)
    webhook_url: str | None = Field(None, max_length=500)
    plans: list[PlanName] = ["hurto"]
    # los planes que conoce quien manda el pedido (la app desde la 1.40 y la web). Sin esto (app 1.39 o anterior, que
    # solo conoce hurto, comercio y estación) se conservan los planes que esa app no muestra (`keep_unknown_plans`)
    known_plans: list[str] | None = Field(None, max_length=20)
    # Acceso a la web del cliente (opcional). Al crear: usuario y clave. Al editar: cambia el usuario
    # existente (la clave solo si viene) o lo crea si el cliente no tenía.
    web_username: str | None = Field(None, max_length=80)
    web_password: str | None = Field(None, max_length=200)
    # Hik-Connect for Teams (video de Hikvision sin abrir puertos). Solo se tocan si vienen en el pedido;
    # el SecretKey vacío deja el que estaba.
    hc_app_key: str | None = Field(None, max_length=128)
    hc_secret: str | None = Field(None, max_length=256)
    hc_api_url: str | None = Field(None, max_length=255)
    hc_code: str | None = Field(None, max_length=64)  # código de cifrado de video; vacío = no cambia, "-" = borrar
    # horario del local: {"lun": "09:00-17:00", ..., "dom": ""} (core/schedule.py). Solo se toca si viene;
    # {} o todo vacío = sin horario (se mira las 24 h)
    hours: dict[str, str] | None = None
    # dónde se analizan sus cámaras: general (ajuste de Administración) | pcs | servidores. None = no cambia
    analysis_location: Literal["general", "pcs", "servidores"] | None = None
    # cómo se conectan sus cámaras: hikconnect (AppKey) | ip (IP o DDNS y puertos). Con «ip», los datos del grabador:
    # sus cámaras se cargan eligiendo los canales. Solo se tocan si vienen; la clave vacía deja la que estaba.
    cam_access: Literal["hikconnect", "ip"] | None = None
    ip_host: HostStr | None = Field(None, max_length=255)
    ip_rtsp_port: int | None = Field(None, ge=1, le=65535)
    ip_http_port: int | None = Field(None, ge=1, le=65535)
    ip_username: str | None = Field(None, max_length=80)
    ip_password: str | None = Field(None, max_length=200)

    def client_fields(self) -> dict:
        return self.model_dump(exclude={"known_plans", "web_username", "web_password", "hc_app_key", "hc_secret",
                                        "hc_api_url",
                                        "hc_code", "hours", "analysis_location", "cam_access", "ip_host",
                                        "ip_rtsp_port", "ip_http_port", "ip_username", "ip_password"})


class HikConnectKeyIn(BaseModel):
    """La clave de Hik-Connect for Teams de un cliente (se carga desde la cámara; el SecretKey vacío deja el que estaba)."""
    hc_app_key: str = Field(min_length=1, max_length=128)
    hc_secret: str | None = Field(None, max_length=256)
    hc_api_url: str | None = Field(None, max_length=255)


PLAN_NAMES = {"hurto": "Detección de hurtos", "comercio": "Métricas de comercio", "estacion": "Estación de servicio",
              "empleados": "Seguimiento de empleados", "gastronomia": "Gastronomía",
              # objetos propios que se le enseñan a la IA (pallets…: «Entrenar objetos» de la app, 18 nov)
              "objetos": "Conteo de objetos",
              # agresiones (agarre, golpes, empujón) y personas en el piso en lugares públicos (core/agresion.py, 5 dic)
              "violencia": "Violencia y acoso",
              # «Prevenir acoso» (21 dic): agarres e intimidación, SIEMPRE con las caras tapadas (identidad reservada:
              # la máquina las tapa antes de guardar o mandar nada, core/caras.py)
              "acoso": "Prevenir acoso"}
# los planes que dan alertas de agresiones (core/agresion.py), además del de hurto
SECURITY_PLANS = ("violencia", "acoso")
# el plan que lleva las caras tapadas siempre: una cámara que lo mide es «de identidad reservada»
PRIVATE_PLAN = "acoso"
PLAN_ORDER = tuple(PLAN_NAMES)  # hurto, comercio, estacion, empleados: así se devuelven siempre
OLD_APP_PLANS = ("hurto", "comercio", "estacion")  # los que conocen las apps 1.38 y 1.39


def keep_unknown_plans(sent: list[str] | None, before: list[str], known: list[str] | None,
                       client_plans: list[str] | None = None) -> list[str] | None:
    """Lo que se guarda cuando alguien manda planes: si quien manda no dice qué planes conoce (app 1.39 o anterior), los
    que no conoce y estaban se conservan; si no, una app vieja que solo cambió el horario le borraría «Seguimiento de
    empleados» al cliente (o a la cámara) sin que nadie se entere.
    En una cámara (`client_plans` = lo del cliente), la app vieja manda None para «todo lo que yo conozco», no «todo lo
    del cliente»; y si la cámara no medía nada que esa app conozca (solo «empleados»), la app le mostró una casilla
    forzada y no eligió nada: queda como estaba (si no, le prendía «hurto» a una cámara de solo empleados)."""
    known_set = set(known) if known is not None else set(OLD_APP_PLANS)
    if sent is None:
        if known is not None or client_plans is None:
            return None  # la app nueva o la web: None = como el cliente
        shown = [p for p in client_plans if p in known_set]
        if not any(p in known_set for p in before):
            return list(before)
        sent = shown
    return list(sent) + [p for p in before if p not in known_set and p not in sent]


def file_safe(name: str, default: str) -> str:
    """Nombre para un archivo que se baja, sin tildes ni signos: va en la cabecera Content-Disposition, que solo admite
    latin-1 (con un «’» o un «–» en el nombre del cliente, el pedido daba error)."""
    plain = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode()
    return "".join(ch if ch.isalnum() else "_" for ch in plain).strip("_") or default


def ordered_plans(plans) -> list[str]:
    """Planes en el orden de siempre, sin repetidos ni nombres que no existen."""
    have = set(plans or ())
    return [p for p in PLAN_ORDER if p in have]


def plans_of(client) -> list[str]:
    """Lo que contrató el cliente (sin cliente: nada; un video subido para entrenar no es de ningún plan). Un cliente
    guardado sin planes es de hurto, como lo muestran `client_dict`, las métricas y la app (desde el 2 nov no se puede
    guardar sin ninguno)."""
    if client is None:
        return []
    return ordered_plans(client.plans or ["hurto"])


def pick_plans(saved, own: list[str]) -> list[str]:
    """Lo que mide en efecto una cámara: lo elegido para ella (`saved`) dentro de lo del cliente (`own`); sin elegir,
    todo lo del cliente. Lo elegido no se toca cuando el cliente cambia sus planes: si deja uno, la cámara deja de medirlo;
    si lo vuelve a contratar, lo vuelve a medir solo si se le había elegido. Si el cliente ya no tiene nada de lo elegido,
    la cámara no mide nada (la app lo muestra) en vez de pasar a medir lo que no se le pidió (p. ej. hurto afuera)."""
    if saved is None:
        return list(own)
    keep = set(saved)
    return [p for p in own if p in keep]


def camera_plans(c, client) -> list[str]:
    """Los planes que mide la cámara `c` (Camera.plans dentro de Client.plans)."""
    return pick_plans(c.plans, plans_of(client))


def camera_private(c, client) -> bool:
    """La cámara es de identidad reservada (mide «Prevenir acoso»): todo lo suyo va con las caras tapadas. Las tapa
    quien la analiza o la mira (la máquina, la app), antes de guardar, mandar o mostrar nada; el servidor no le da la
    cámara a un programa que no avisa que sabe taparlas (`X-Vigia-Caps: caras`) y no muestra imágenes suyas que no
    llegaron marcadas como tapadas."""
    return client is not None and PRIVATE_PLAN in camera_plans(c, client)


FACES_CAP = "caras"  # lo que avisa (cabecera X-Vigia-Caps) un programa que tapa las caras


def private_path(path: str) -> str:
    """El archivo de una imagen de identidad reservada: aparte del de siempre («…/7.jpg» → «…/7-r.jpg»), así una
    imagen de antes de ponerle el plan a la cámara (sin tapar) no se muestra nunca como si estuviera tapada."""
    stem, dot, ext = path.rpartition(".")
    return f"{stem}-r.{ext}" if dot else f"{path}-r"


def clean_camera_plans(plans: list[str] | None, client, camera: str | None = None) -> list[str] | None:
    """Valida lo que se eligió que mida una cámara (HTTPException 422 con el motivo) y devuelve lo que se guarda: None
    (= como el cliente) o la lista en el orden de siempre. Lo mismo que todo lo del cliente se guarda como None, así
    un plan que el cliente contrate después también lo mide."""
    if plans is None:
        return None
    where = f" en «{camera}»" if camera else ""
    if not plans:
        raise HTTPException(422, f"Elegí al menos una cosa para medir{where}")
    if len(set(plans)) != len(plans):
        raise HTTPException(422, f"Hay cosas repetidas en lo que se eligió medir{where}")
    who = f"La cámara «{camera}»" if camera else "La cámara"
    own = plans_of(client)
    for p in plans:
        if p not in own:
            raise HTTPException(422, f"{who} no puede medir «{PLAN_NAMES.get(p, p)}»: el cliente no lo tiene "
                                     "contratado")
    pick = ordered_plans(plans)
    return None if pick == own else pick


# Excel de métricas: tiempo de espera (plan «comercio») y puestos del personal (plan «empleados»), al final de cada fila
WAIT_CSV_HEAD = ("Esperas", "Espera promedio (min)", "Espera máxima (min)", "Esperaron más de 5 min", "Fila promedio",
                 "Esperando sin nadie en el puesto (min)")
STAFF_CSV_HEAD = ("Puesto cubierto (%)", "Puesto sin nadie, el que más (min)", "Empleados a la vez (máx.)")
# plan «gastronomia»: las mesas de la cámara juntas
TABLE_CSV_HEAD = ("Mesas ocupadas (veces)", "Tiempo en la mesa promedio (min)", "Mesas ocupadas (% del tiempo)",
                  "Comensales por mesa", "Atención promedio (min)", "Entrega estimada promedio (min)",
                  "Mesas sin atención")


NUMBER_CELL = re.compile(r"-?\d+(,\d+)?")


def csv_cell(text: str) -> str:
    """Una celda del Excel de métricas: sin «;» (separa columnas) y, si es texto que empieza con = + - @ (un nombre de
    cliente, cámara o zona), con un apóstrofo adelante para que Excel no lo tome como fórmula (OWASP, CSV injection)."""
    text = str(text).replace(";", ",")
    if text[:1] in ("=", "+", "-", "@", "\t", "\r") and not NUMBER_CELL.fullmatch(text):
        return "'" + text
    return text


def wait_csv_cells(b: dict, num) -> list[str]:
    """Las columnas de espera de una fila del Excel (una cámara en un día u hora), juntando todas sus zonas de espera:
    esperas y segundos sumados (→ promedio), el máximo el mayor, la fila promedio por zona (personas-segundo sobre
    segundos mirados) y, si la cámara tiene zona de personal, el mayor rato con clientes esperando y nadie en el puesto
    (el puesto es el mismo para todas las zonas de la cámara: sumarlas contaría dos veces el mismo minuto). Vacío si
    la cámara no tiene zonas de espera."""
    zones = [wait_stats(w) for w in (b.get("waits") or {}).values()]
    zones = [z for z in zones if z["n"] or z["obs_s"]]
    if not zones:
        return [""] * len(WAIT_CSV_HEAD)
    n = sum(z["n"] for z in zones)
    total = sum(z["avg_s"] * z["n"] for z in zones if z["n"])
    longest = max((z["max_s"] for z in zones if z["n"]), default=None)
    obs = sum(z["obs_s"] for z in zones)
    queue = sum((z["queue_avg"] or 0.0) * z["obs_s"] for z in zones)
    alone = [z["unattended_s"] for z in zones if z["staffed"]]
    return [str(n), num(total / n / 60) if n else "", num(longest / 60) if longest is not None else "",
            str(sum(z["over"][300] for z in zones)), num(queue / obs) if obs else "",
            num(max(alone) / 60) if alone else ""]


def table_csv_cells(b: dict, num) -> list[str]:
    """Las columnas de gastronomía de una fila del Excel, con todas las mesas de la cámara sumadas. Vacío si la cámara
    no tiene zonas «Mesa»."""
    tables = list((b.get("tables") or {}).values())
    if not tables:
        return [""] * len(TABLE_CSV_HEAD)
    total: dict = {}
    for t in tables:
        total = merge_bucket({"tables": {"t": total}}, {"tables": {"t": t}})["tables"]["t"]
    st = table_stats(total)
    mins = lambda v: num(v / 60) if v is not None else ""  # noqa: E731
    return [str(st["n"]), mins(st["avg_s"]), num(st["occupied_pct"], 0) if st["occupied_pct"] is not None else "",
            num(st["party_avg"]) if st["party_avg"] is not None else "", mins(st["attend_avg_s"]),
            mins(st["serve_avg_s"]), str(st["no_visit"]) if st["n"] else ""]


def staff_csv_cells(b: dict, num) -> list[str]:
    """Las columnas del personal de una fila del Excel: qué parte del tiempo hubo alguien en los puestos (zonas de
    personal; con varias, segundos cubiertos sobre segundos mirados de todas), el tiempo sin nadie y el máximo de
    empleados a la vez. Con varios puestos, el tiempo sin nadie es el del puesto que más estuvo vacío (sumarlos daría
    más de 60 minutos en una hora). Vacío si la cámara no tiene zona de personal ni vio empleados."""
    posts = [post_stats(p) for p in (b.get("posts") or {}).values()]
    obs = sum(p["obs_s"] for p in posts)
    if not obs and not b.get("staff_max"):
        return [""] * len(STAFF_CSV_HEAD)
    covered = sum(p["covered_s"] for p in posts)
    worst = max((p["uncovered_s"] for p in posts), default=0.0)
    return [num(100 * covered / obs, 0) if obs else "", num(worst / 60) if obs else "", str(b.get("staff_max", 0))]


class MetricBucketIn(BaseModel):
    camera_id: int
    bucket_start: str
    data: dict


class MetricsIn(BaseModel):
    buckets: list[MetricBucketIn] = Field(default_factory=list, max_length=500)


class UserIn(BaseModel):
    username: str = Field(min_length=3, max_length=80)
    password: str | None = Field(None, min_length=8, max_length=200)
    role: Literal["admin", "entrenador", "revisor", "vendedor", "cliente"]
    client_id: int | None = None
    active: bool = True
    # los roles que conoce la app que edita (desde la 1.55.1). Una app más vieja no conoce «vendedor» ni «revisor»: al
    # editar a uno le pondría «Operador» (su lista no lo tiene) y le daría permiso para todo; sin esto, se conserva
    known_roles: list[str] | None = Field(None, max_length=10)


class AgentSessionIn(BaseModel):
    known_roles: list[str] | None = Field(None, max_length=10)  # los roles que conoce esa app (desde la 1.64.0)


class PasswordIn(BaseModel):
    current: str = Field(max_length=200)
    new: str = Field(min_length=8, max_length=200)


class UserCamerasIn(BaseModel):
    camera_ids: list[int] = Field(default_factory=list, max_length=2000)


class CamerasAnalyzeIn(BaseModel):
    camera_ids: list[int] = Field(min_length=1, max_length=2000)
    analyze: bool


class TuningIn(BaseModel):
    """Puesta a punto de una cámara («Ajustar» en la app). `analyze` (si viene) la manda o la saca de las máquinas."""
    status: Literal["sin_ajustar", "en_ajuste", "aprobada"]
    notes: str | None = Field(None, max_length=1000)
    analyze: bool | None = None


class TuneIn(BaseModel):
    camera_id: int


CameraProfile = Literal["general", "gondola", "caja", "entrada", "deposito", "exterior", "surtidor", "metricas"]


class CameraNameIn(BaseModel):
    id: int
    name: str = Field(min_length=1, max_length=120)
    profile: CameraProfile | None = None  # None = no cambia


class CameraNamesIn(BaseModel):
    cameras: list[CameraNameIn] = Field(min_length=1, max_length=500)


class CamerasDeleteIn(BaseModel):
    camera_ids: list[int] = Field(min_length=1, max_length=2000)
    con_alertas: bool = False  # borrar también sus alertas, clips y videos subidos


class CamerasAlertsIn(BaseModel):
    """«Qué alertas da…» de la app: las reglas y los gestos de varias cámaras a la vez. None = no cambia."""
    camera_ids: list[int] = Field(min_length=1, max_length=500)
    rules: list[str] | None = Field(None, max_length=10)
    gestures: list[str] | None = Field(None, max_length=10)


class CamerasPlansIn(BaseModel):
    """Qué mide cada cámara de lo que contrató su cliente. None = todo lo del cliente."""
    camera_ids: list[int] = Field(min_length=1, max_length=500)
    plans: list[PlanName] | None
    known_plans: list[str] | None = Field(None, max_length=20)  # como en ClientIn


class EnrollIn(BaseModel):
    """Alta de una máquina de análisis (servidor) con la clave de máquinas, sin usuario ni clave de nadie."""
    key: str = Field(min_length=10, max_length=200)
    name: str = Field(min_length=1, max_length=120)
    instance_id: str | None = Field(None, max_length=80)
    capacity: float | None = Field(None, gt=0, le=1000)
    process_imports: bool = False


class CloudKeyIn(BaseModel):
    key: str = Field(min_length=10, max_length=20000)  # el .json de la clave de la cuenta de servicio de Google


class CloudActionIn(BaseModel):
    zone: str = Field(min_length=1, max_length=63)
    name: str = Field(min_length=1, max_length=63)
    action: Literal["start", "stop", "reset", "resume"]


class AnalysisSettingsIn(BaseModel):
    # pcs: cada usuario analiza en su PC las cámaras que revisa. servidores: las analizan las máquinas de
    # análisis (en la nube) y los usuarios solo revisan
    mode: Literal["pcs", "servidores"] | None = None
    capacity: float | None = Field(None, gt=0, le=1000)  # cámaras de hurto a 5 fps por máquina (antes, el tope)
    # cámaras recomendadas por máquina puestas a mano; 0 = automático (según la máquina: server/pool.py `recommended`)
    recommended: float | None = Field(None, ge=0, le=1000)
    spare: int | None = Field(None, ge=0, le=20)  # máquinas de reserva prendidas de más


class AgentLoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=200)
    pc_name: str = Field(min_length=1, max_length=120)


class AgentIn(BaseModel):
    client_id: int | None = None  # None = agente central (atiende cámaras asignadas de cualquier cliente)
    name: str = Field(min_length=1, max_length=120)
    process_imports: bool = True


class AlarmCfgIn(BaseModel):
    event_types: list[Literal[hpp.VIDEO_EVENT_TYPES]] = list(hpp.DEFAULT_EVENT_TYPES)  # type: ignore[valid-type]
    pre_seconds: float = Field(10.0, ge=0, le=60)
    post_seconds: float = Field(20.0, ge=3, le=90)


MIN_FPS = 5.0  # cuadros por segundo analizados, como mínimo, en las cámaras que buscan hurtos
MACHINE_FORGET = timedelta(days=3)  # máquina de análisis sin noticias en este tiempo: se borra (cron diario)
# Cámaras solo de métricas (cliente sin plan «hurto» o tipo «Solo métricas»): contar gente y medir tiempos
# no necesita 5 fps ni guardar clips. Con zona de entrada o surtidor un poco más, para no perder a quien cruza.
METRICS_FPS = 2.0
METRICS_COUNT_FPS = 3.0

# Tipo de cámara (qué mira): qué reglas de hurto se aplican si no se eligieron a mano en «Zonas y reglas».
# `gestures`: gestos de ocultamiento (core/gestos.py) que mira si no se eligieron a mano (`cameras.gestures`). Solo
# donde la gente toma mercadería y se la ve de cuerpo entero: en la caja se paga (meter la mano en el bolsillo es
# normal), en la puerta se pasa de largo y afuera no hay góndolas. `only_metrics`: nunca gestos, ni elegidos a mano.
CAMERA_PROFILES = {
    "general": {"name": "General (todas las reglas)", "rules": None, "gestures": list(ACTIVE_GESTURES)},
    "gondola": {"name": "Góndola / pasillo", "rules": ["salida_sin_pago", "zona_restringida", "fuera_de_horario"],
                "gestures": list(ACTIVE_GESTURES)},
    "caja": {"name": "Caja", "rules": ["zona_restringida", "fuera_de_horario"], "gestures": []},
    "entrada": {"name": "Entrada / puerta", "rules": ["salida_sin_pago", "fuera_de_horario"], "gestures": []},
    "deposito": {"name": "Depósito / trastienda", "rules": ["zona_restringida", "fuera_de_horario"],
                 "whole_zone": "restricted", "gestures": []},
    "exterior": {"name": "Calle / exterior", "rules": ["fuera_de_horario"], "vehicles": True, "gestures": []},
    "surtidor": {"name": "Surtidor (estación)", "rules": [], "vehicles": True, "gestures": []},
    "metricas": {"name": "Solo métricas (conteo y tiempos, sin hurto)", "rules": [], "gestures": [],
                 "only_metrics": True},
}
OFF_HOURS = ("apagada", "alarmas", "vivo")


def camera_profile(c: Camera) -> dict:
    return CAMERA_PROFILES.get(c.profile or "general", CAMERA_PROFILES["general"])


def type_gestures(c: Camera) -> list[str]:
    """Gestos que mira la cámara por su tipo, si no se eligieron a mano. Si a mano se apagaron todas las reglas de
    zona (la cámara quedó solo para métricas antes de que hubiera gestos), ninguno: mirar posturas cuesta más
    (server/pool.py) y nadie lo pidió."""
    prof = camera_profile(c)
    if prof.get("only_metrics") or clean_rules(c.rules).get("enabled_rules") == []:
        return []
    return list(prof.get("gestures") or [])


def saved_gestures(g: dict | None) -> dict | None:
    """Los gestos guardados de una cámara sin los retirados («mano en la bolsa», 30 nov): lo que ve la app."""
    if isinstance(g, dict) and isinstance(g.get("enabled"), list):
        return {**g, "enabled": [x for x in g["enabled"] if x not in RETIRED_GESTURES]}
    return g


def camera_gestures(c: Camera) -> GestureConfig:
    """Los gestos de la cámara: lo elegido a mano (`cameras.gestures`, sin "enabled" = los del tipo con esos tiempos)
    o lo de su tipo, con los tiempos por defecto. No mira el plan del cliente (eso lo hace camera_analysis)."""
    if camera_profile(c).get("only_metrics"):
        return GestureConfig()
    saved = c.gestures
    if saved is None:
        return GestureConfig(enabled=tuple(type_gestures(c)))
    try:
        cfg = GestureConfig.from_dict(saved)
    except (ValueError, TypeError, AttributeError):
        # se valida al guardar; si igual no se entiende (editado a mano en la base), apagados y que se vea en el log
        log.warning("Cámara %s: gestos guardados inválidos %r; quedan apagados", c.id, saved)
        return GestureConfig()
    if "enabled" not in saved:
        cfg.enabled = tuple(type_gestures(c))
    return cfg


def camera_detection(c: Camera) -> DetectionConfig:
    """Sensibilidad y «Personas lejos» de la cámara (`cameras.detection`; NULL = 5 y no). Se valida al guardar; si
    igual hay algo raro (editado a mano en la base), lo que no se entienda queda como siempre (modo tolerante)."""
    try:
        return DetectionConfig.from_dict(c.detection, strict=False)
    except (ValueError, TypeError, AttributeError):  # el modo tolerante no debería fallar nunca: por las dudas
        log.warning("Cámara %s: detección guardada inválida %r; queda la de siempre", c.id, c.detection)
        return DetectionConfig()


def clean_detection(d: Any) -> dict | None:
    """Valida la detección que llega (ValueError en castellano). Devuelve lo que se guarda: None si es la de siempre
    (sensibilidad 5, sin «Personas lejos»), si no solo lo que difiere."""
    if not isinstance(d, dict):
        raise ValueError("detection: va un objeto con «sensitivity» (1 a 10) y «far» (true o false)")
    try:
        cfg = DetectionConfig.from_dict(d, strict=True)
    except ValueError as exc:
        msg = str(exc)
        raise ValueError(msg if msg.startswith("detection") else f"detection: {msg}") from exc
    except (TypeError, AttributeError) as exc:
        raise ValueError("detection: va un objeto con «sensitivity» (1 a 10) y «far» (true o false)") from exc
    return None if cfg.is_default else cfg.to_dict(compact=True)


class CameraIn(BaseModel):
    client_id: int
    agent_id: int | None = None
    name: str = Field(min_length=1, max_length=120)
    # hikconnect = Hikvision por la nube; ip = por IP y puertos, la PC central detecta si es Hikvision o Dahua
    brand: Literal["hikvision", "dahua", "hikconnect", "ip"] = "hikvision"
    host: HostStr = Field("", max_length=255)
    username: str = "admin"
    password: str | None = None
    channel: int = Field(1, ge=1, le=256)
    rtsp_port: int = Field(554, ge=1, le=65535)
    http_port: int = Field(80, ge=1, le=65535)
    detect_stream: Literal["sub", "main"] = "sub"
    nvr_clips: bool = True
    playback_time: Literal["local", "utc"] = "local"
    source_url: str | None = None
    detector: Literal["yolo", "motion"] = "yolo"
    process_fps: float = Field(5.0, ge=MIN_FPS, le=15)  # mínimo 5 para todas (decisión del 24 oct)
    enabled: bool = True
    # vivo: el agente mira el stream 24 h. alarmas: Hik-Partner Pro avisa (webhook). alarmas_equipo:
    # el propio grabador avisa (conexión larga desde el agente); vale para cualquier marca.
    mode: Literal["vivo", "alarmas", "alarmas_equipo"] = "vivo"
    hpp_serial: str | None = Field(None, max_length=64)  # la larga de Hik-Connect se acorta al validar
    hc_resource_id: str | None = Field(None, max_length=64)
    profile: CameraProfile = "general"
    # con el local cerrado (según el horario del cliente). None = no cambia (al crear: apagada)
    off_hours: Literal["apagada", "alarmas", "vivo"] | None = None
    # dónde se analiza: general (lo que diga su cliente) | pcs | servidores. None = no cambia
    analysis_location: Literal["general", "pcs", "servidores"] | None = None
    # usuario que la ve y la analiza en su PC (lo elige el admin). None = no cambia; 0 = sin asignar
    operator_id: int | None = None
    alarm_cfg: AlarmCfgIn = Field(default_factory=AlarmCfgIn)
    # sin clave: usar la del grabador guardada en el cliente (Editar cliente → «Por IP y puertos»)
    client_password: bool = False
    # al editar sin mandar `source_url` (el link no vuelve a la app: lleva la clave): dejar el que estaba
    keep_source_url: bool = False
    # qué mide de lo que contrató el cliente. None = todo lo del cliente. Al editar solo se toca si viene en el pedido
    # (`null` = volver a «como el cliente»)
    plans: list[PlanName] | None = None
    known_plans: list[str] | None = Field(None, max_length=20)  # como en ClientIn
    # detección de personas: {"sensitivity": 1..10, "far": bool} (core/deteccion.py). None = no cambia (la web y las
    # apps viejas no la mandan: editar desde ahí no la borra). Se valida en clean_detection (mensajes en castellano)
    detection: Any = None


class AppCrashIn(BaseModel):
    """Un cierre inesperado de la app (lo manda sola al volver a abrir): `kind` "caida" = lo que dejó escrito
    faulthandler; "cierre" = no cerró bien, con lo último que hacía (`doing`) y el final de su registro."""
    kind: Literal["caida", "cierre"] = "caida"
    version: str = Field("", max_length=20)
    platform: str = Field("", max_length=80)
    happened: str = Field("", max_length=40)
    doing: str = Field("", max_length=400)
    text: str = Field("", max_length=MAX_CRASH_TEXT)


class StreamUrlIn(BaseModel):
    kind: Literal["live", "playback", "cloud"] = "live"
    quality: Literal["sub", "main"] = "sub"
    protocol: Literal["hls", "flv", "rtmp"] = "hls"  # (las apps viejas no lo mandan: HLS, como siempre)
    # PRUEBA (2 dic, tools/ezopen_prueba.py --comparar): una máquina de análisis pide el link de una cámara que no
    # analiza, para comparar nuestro camino con el reproductor EZOPEN en la misma cámara. Queda registrado
    prueba: bool = False
    start: str | None = None  # hora local del grabador, ISO
    end: str | None = None


class EzopenIn(BaseModel):
    quality: Literal["sub", "main"] = "sub"
    # código de verificación del grabador (etiqueta; solo si tiene el cifrado de video prendido). No se guarda
    code: str | None = Field(None, max_length=32, pattern=r"^[A-Za-z0-9]*$")


class ZoneIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    type: Literal["shelf", "checkout", "exit", "restricted", "entrance", "pump", "shop", "staff", "aisle", "table"]
    polygon: list[tuple[float, float]] = Field(min_length=2)  # (2 solo en una línea de entrada: parse_zones)
    # solo entrance: hacia dónde se mueve en la imagen quien ENTRA (cuenta ingresos y egresos por separado). Es de
    # las entradas marcadas como zona (las de antes del 26 nov); en una línea el sentido lo da el orden de sus puntos
    direction: Literal["abajo", "arriba", "derecha", "izquierda"] | None = None
    # solo entrance: la entrada es una LÍNEA (los 2 puntos de `polygon`) con una flecha hacia adentro
    # (core.rules.Zone.line): entra quien la cruza hacia la flecha, sale quien la cruza al revés
    line: bool | None = None
    # medir el tiempo de espera de los clientes acá (caja, mostrador, fila): métricas, no da alertas. No va en zonas
    # de personal ni de surtidor (core.rules.parse_zones lo rechaza). None/False = no se mide
    wait: bool | None = None


class ReportSkipIn(BaseModel):
    # avisos de la revisión del reporte que un administrador marcó «no aplica» en este cliente (core/calidad.py)
    codes: list[str] = []


class ZoneLimitsIn(BaseModel):
    # «demora estándar» por sector: nombre de zona -> segundos. Un valor <= 0 o ausente = sin umbral.
    limits: dict[str, float] = {}


class AnalysisIn(BaseModel):
    zones: list[ZoneIn] = []
    rules: dict = {}
    # gestos de ocultamiento (GestureConfig de core/gestos.py), aparte de `rules`. None = no cambia (app vieja);
    # {"enabled": []} = apagados a propósito; sin "enabled" = los del tipo de cámara con esos tiempos
    gestures: dict | None = None
    # sensibilidad y «Personas lejos» (como CameraIn.detection). None = no cambia
    detection: Any = None


class LabelIn(BaseModel):
    label: Literal["hurto", "sospechoso", "normal", "falso_positivo"] | None
    note: str | None = Field(None, max_length=500)


class ReportIn(BaseModel):
    message: str | None = Field(None, max_length=1000)
    channels: list[str] | None = None
    expires_days: int | None = Field(None, ge=1, le=90)


class ImportIn(BaseModel):
    camera_id: int
    filename: str = Field(min_length=1, max_length=255)
    size: int | None = Field(None, ge=0)
    recorded_at: str | None = None


class IncidentIn(BaseModel):
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    note: str | None = Field(None, max_length=300)


class TrainIn(BaseModel):
    client_id: int | None = None
    target_recall: float = Field(0.9, ge=0.5, le=1.0)


class TheftTrainIn(BaseModel):
    client_id: int | None = None  # None = con los clips de todos los clientes (el modelo queda para todos)
    target_recall: float = Field(0.8, ge=0.5, le=1.0)


# «Entrenar IA hurtos» (app, 9 nov): clips analizados en la PC (el video no sale de ahí) con sus rasgos por ventana.
# Veredictos y tipos de marca: core/hurto_ia.py (VERDICTS, MARK_KINDS); lo mínimo para entrenar, también (MIN_MARKS…)
MAX_IA_WINDOWS = 20_000  # ventanas por clip: ≈ 30 min con 11 personas a la vez (con gzip, ~1,5 MB por pedido)
MAX_IA_MARKS = 50
IA_SLACK_S = 1.0  # tolerancia al final del clip (la duración que da el video y la del último cuadro no coinciden)
IA_UUID = re.compile(r"^[A-Za-z0-9]{1,40}$")
IA_RECOMMENDED_MARKS = 30  # con cuántos hurtos marcados empieza a servir de verdad (con 5 ya entrena, pero adivina)
# 20.000 ventanas en JSON son unos 5 MB: más que los 4,5 MB que acepta Vercel. Por eso el clip se puede mandar comprimido
# (`Content-Encoding: gzip`, ~1,5 MB); descomprimido, como mucho esto (un pedido no puede inflarse sin fin)
MAX_IA_BODY = 40 * 1024 * 1024
MAX_TRAINING_VIDEO = 1000 * 1000 * 1000  # la copia liviana del video de un clip de entrenamiento (hasta 30 min)
# entrenar lee todas las ventanas de la base: con 380.000 tarda ~20 s y usa ~1 GB (Vercel corta a los 60 s)
MAX_IA_TRAIN_WINDOWS = 300_000


def ia_mod():
    """core.hurto_ia, la IA de movimientos de hurto (Python puro con numpy, sin OpenCV: entra en Vercel). Se carga al
    usarla: si no se pudiera cargar, se cae solo lo de esa IA y no el servidor entero."""
    from core import hurto_ia
    return hurto_ia


class DeviceAlarmIn(BaseModel):
    camera_id: int
    event_type: Literal[hpp.VIDEO_EVENT_TYPES]  # type: ignore[valid-type]
    occurred_at: str  # ISO con zona (hora de la PC central en la zona del cliente)
    target: str | None = Field(None, max_length=20)
    raw: dict = {}


class AlarmDoneIn(BaseModel):
    result: Literal["con_persona", "sin_persona"]
    event_uuid: str | None = Field(None, max_length=40)
    stats: dict = {}


class AlarmFailIn(BaseModel):
    error: str = Field(max_length=500)
    retry: bool = True


class HppSetupIn(BaseModel):
    all_devices: bool = False  # True: suscribir todos los equipos de la cuenta HPP


class ManualClipIn(BaseModel):
    ext: Literal["webm", "mp4"] = "webm"


class ClipDoneIn(BaseModel):
    source: Literal["nvr", "buffer", "video"] = "buffer"
    # en qué segundo del clip está la alerta (la app lo marca en la barra del reproductor); las máquinas viejas no
    # lo mandan
    offset_s: float | None = Field(None, ge=0, le=3600)
    # el clip del grabador, que llega minutos después y reemplaza al que armó la máquina (15 dic): va a otro archivo
    replace: bool = False


class ClipUploadIn(BaseModel):
    replace: bool = False


# las alertas de antes del 8 dic cuyo clip arranca a menos de esto llevan el mismo video (del 30 nov al 8 dic las
# máquinas juntaban en un clip las alertas que caían mientras se grababa, `core.analyzer.Analyzer.merge_clips`: el
# 7 dic los técnicos veían «el mismo clip repetido» una fila abajo de la que acababan de etiquetar). Lo usa solo
# `regroup_clips`, una vez
CLIP_GROUP_SLACK_S = 3.0


class ProgressIn(BaseModel):
    progress: float = Field(ge=0, le=1)


class DoneIn(BaseModel):
    duration_s: float | None = None


class FailIn(BaseModel):
    error: str = Field(max_length=500)


# ---------------------------------------------------------------- app
def create_app(settings: Settings | None = None) -> FastAPI:
    st = settings or Settings.from_env()
    if st.missing:
        return _misconfigured_app(st.missing)

    if not st.on_vercel:
        st.data_dir.mkdir(parents=True, exist_ok=True)
    db_url = st.database_url or f"sqlite:///{(st.data_dir / 'vigia.db').as_posix()}"
    _, Session = make_session_factory(db_url)
    box = SecretBox(st.secret_key) if st.secret_key else SecretBox.from_env_or_file(st.data_dir)
    if st.supabase_url and st.supabase_key:
        storage: Storage = SupabaseStorage(st.supabase_url, st.supabase_key, st.bucket)
        try:
            storage.ensure_bucket()
        except Exception as exc:
            log.warning("No se pudo verificar el bucket de Supabase: %s", exc)
    else:
        storage = LocalStorage(st.data_dir / "files", box.secret + ":files")
    operator_alerts = OperatorAlerts(st.telegram_token, st.operator_chat_id, st.operator_webhook)
    notifier = ClientNotifier(st.telegram_token, st.twilio_sid, st.twilio_token, st.twilio_whatsapp_from,
                              st.resend_api_key, st.email_from)
    secure_cookie = bool(st.public_url and st.public_url.startswith("https")) or st.on_vercel

    with Session() as s:  # usuario administrador inicial
        if not s.scalar(select(func.count()).select_from(User)):
            pw = st.admin_password or secrets.token_urlsafe(12)
            s.add(User(username=st.admin_user, password_hash=hash_password(pw), role="admin"))
            try:
                s.commit()
                if not st.admin_password:
                    (st.data_dir / "admin_password.txt").write_text(f"{st.admin_user}\n{pw}\n")
                    log.warning("Usuario inicial: %s / %s (también en %s)", st.admin_user, pw,
                                st.data_dir / "admin_password.txt")
            except Exception:
                s.rollback()  # otra instancia lo creó al mismo tiempo

    # sin /docs, /redoc ni /openapi.json públicos (el mapa de la API y una consola para mandar pedidos); en desarrollo sí
    docs = {} if not st.on_vercel else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="Analítica Crítica API", version="2.0.0", **docs)
    app.state.Session = Session
    app.state.storage = storage
    app.state.settings = st

    # ------------------------------------------------------------ helpers
    def db():
        with Session() as s:
            yield s

    # ------------------------------------------------------------ freno a quien prueba claves
    # Por IP y usuario: 5 fallos seguidos → 1 min sin poder probar, y cada fallo más el doble (hasta 1 h). Por IP: 30 en
    # 15 min → 15 min (quien prueba muchos usuarios). Por usuario, desde cualquier lado: 100 en 1 h → 15 min (muchas IPs
    # contra una cuenta; alto para que nadie pueda dejar afuera al dueño de la cuenta con poco). Se mira antes de
    # calcular la clave (el bloqueado no gasta procesador) y un acierto borra lo de esa IP y usuario.
    THROTTLE = (("iu", 5, timedelta(hours=1), None), ("ip", 30, timedelta(minutes=15), timedelta(minutes=15)),
                ("u", 100, timedelta(hours=1), timedelta(minutes=15)))
    dummy: list[str] = []  # una clave cualquiera, para tardar lo mismo con un usuario que no existe (se arma al usarla)

    def client_ip(request: Request) -> str:
        """La IP de quien pide (para el freno). Las IPv6 van por su red /64: una sola conexión tiene millones."""
        ip = ""
        if st.on_vercel:  # Vercel pone la IP real (y pisa la que mande el cliente)
            ip = (request.headers.get("x-real-ip") or request.headers.get("x-forwarded-for", "").split(",")[0]).strip()
        ip = ip or (request.client.host if request.client else "") or "?"
        try:
            addr = ipaddress.ip_address(ip)
            if addr.version == 6:
                return str(ipaddress.ip_network(f"{addr}/64", strict=False))
        except ValueError:
            pass
        return ip[:64]

    def trusted_key(ip: str, who: str) -> str:
        return token_hash(f"ok:{ip}|{(who or '').strip().lower()[:80]}")

    def trusted(s, ip: str, who: str) -> bool:
        """Desde esta IP ya se entró bien con este usuario hace poco: el freno por usuario (el que frena a muchas IPs
        contra una cuenta) no la deja afuera, así el dueño sigue entrando aunque estén atacando su usuario."""
        row = s.get(LoginFailure, trusted_key(ip, who))
        return bool(row and row.locked_until and row.locked_until > utcnow())

    def throttle_keys(kind: str, ip: str, who: str) -> list[tuple[str, int, timedelta, timedelta | None]]:
        who = (who or "").strip().lower()[:80]
        parts = {"iu": f"{ip}|{who}", "ip": ip, "u": who}
        return [(token_hash(f"{kind}:{k}:{parts[k]}"), limit, window, lock) for k, limit, window, lock in THROTTLE]

    def check_throttle(s, kind: str, ip: str, who: str) -> None:
        now = utcnow()
        keys = [k for k, *_ in throttle_keys(kind, ip, who)]
        if who and trusted(s, ip, who):
            keys = keys[:2]  # sin el freno por usuario
        for row in s.query(LoginFailure).filter(LoginFailure.key.in_(keys)):
            if row.locked_until and row.locked_until > now:
                wait = max(1, int((row.locked_until - now).total_seconds() // 60) + 1)
                raise HTTPException(429, f"Demasiados intentos fallidos. Probá de nuevo en {wait} minuto"
                                         f"{'s' if wait != 1 else ''}.", headers={"Retry-After": str(wait * 60)})

    def record_failure(s, kind: str, ip: str, who: str) -> None:
        now = utcnow()
        for key, limit, window, lock in throttle_keys(kind, ip, who):
            row = s.get(LoginFailure, key)
            if row is None or now - row.first_at > window and not (row.locked_until and row.locked_until > now):
                if row is None:
                    row = LoginFailure(key=key, count=0, first_at=now)
                    s.add(row)
                row.count, row.first_at, row.locked_until = 0, now, None
            row.count += 1
            if row.count >= limit:
                # por IP y usuario, cada fallo más duplica la espera: 1, 2, 4… hasta 60 min
                row.locked_until = now + (lock or timedelta(minutes=min(60, 2 ** min(row.count - limit, 6))))
        try:
            s.commit()
        except Exception:  # noqa: BLE001 (dos fallos al mismo tiempo crearon la misma fila: con uno alcanza)
            s.rollback()
        log.warning("Intento fallido (%s) desde %s para %r", kind, ip, (who or "")[:40])

    def clear_failures(s, kind: str, ip: str, who: str) -> None:
        key = throttle_keys(kind, ip, who)[0][0]  # solo lo de esa IP y usuario (lo demás vence solo)
        s.query(LoginFailure).filter(LoginFailure.key == key).delete()
        if who:  # esta IP queda como conocida para este usuario 30 días
            row = s.get(LoginFailure, trusted_key(ip, who))
            if row is None:
                row = LoginFailure(key=trusted_key(ip, who), count=0, first_at=utcnow())
                s.add(row)
            row.locked_until = utcnow() + timedelta(days=30)

    def check_password(user: User | None, password: str) -> bool:
        """La clave es la del usuario (activo). Con un usuario que no existe se calcula igual (misma demora: no se
        puede saber qué usuarios existen por cuánto tarda)."""
        if user is None and not dummy:
            dummy.append(hash_password(new_token()))
        ok = verify_password(password, user.password_hash if user else dummy[0])
        return bool(user and user.active and ok)

    def strong_password(password: str | None, username: str | None) -> None:
        problem = password_problem(password or "", username) if password else None
        if problem:
            raise HTTPException(422, problem)

    def request_token(request: Request) -> str | None:
        """El token de sesión del pedido: la cabecera Bearer (la app) o la cookie (la web)."""
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip() or None
        return request.cookies.get(COOKIE) or None

    def current_user(request: Request, s=Depends(db)) -> User:
        token = request_token(request)
        if not token:
            raise HTTPException(401, "Iniciá sesión")
        sess = s.query(SessionToken).filter_by(token_hash=token_hash(token)).first()
        if not sess or sess.expires_at < utcnow():
            raise HTTPException(401, "Sesión vencida")
        user = s.get(User, sess.user_id)
        if not user or not user.active:
            raise HTTPException(401, "Usuario inactivo")
        if user.role == "revisor" and not REVIEWER_PATHS.match(request.url.path):
            raise HTTPException(403, "Tu usuario es solo para revisar alertas")
        return user

    def require(*roles: str):
        def dep(user: User = Depends(current_user)) -> User:
            if user.role not in roles:
                raise HTTPException(403, "No tenés permiso para esta acción")
            return user
        return dep

    # admin: usuarios, agentes y conexión con HPP. entrenador (= "empleado" en el panel): revisa y etiqueta,
    # crea clientes y configura cámaras. cliente: solo ve lo suyo.
    admin_only = require("admin")
    staff = require("admin", "entrenador")
    # alertas, sus fotos y clips, y los avisos: el equipo y el cliente (lo suyo); el vendedor no. (El revisor, las
    # alertas; los avisos no: `REVIEWER_PATHS`)
    sees_alerts = require("admin", "entrenador", "revisor", "cliente")
    labels_alerts = require("admin", "entrenador", "revisor")  # dice qué fue cada alerta
    # la app de escritorio: el equipo, el vendedor (solo «En vivo» y «Reportes») y el revisor (solo «Alertas»)
    app_users = require("admin", "entrenador", "revisor", "vendedor")

    def current_agent(request: Request, x_agent_token: str = Header(...), s=Depends(db)) -> Agent:
        ag = s.query(Agent).filter_by(token_hash=token_hash(x_agent_token)).first()
        if not ag:
            raise HTTPException(401, "Token de agente inválido")
        if ag.user_id is not None:  # la PC de un usuario: deja de servir si al usuario lo dieron de baja
            owner = s.get(User, ag.user_id)
            if owner is None or not owner.active or owner.role not in ("admin", "entrenador", "revisor", "vendedor"):
                raise HTTPException(401, "Token de agente inválido")
            if owner.role == "revisor" and not REVIEWER_PC_PATHS.match(request.url.path):
                raise HTTPException(403, "Tu usuario es solo para revisar alertas")
            # la PC de un vendedor solo mira: la lista de «En vivo», abrir cámaras para verlas y su latido (nada de
            # analizar, subir alertas, imágenes ni métricas, ni ajustar)
            if owner.role == "vendedor" and not SELLER_PC_PATHS.match(request.url.path):
                raise HTTPException(403, "Tu usuario solo puede mirar las cámaras")
        if not ag.last_seen or utcnow() - ag.last_seen > timedelta(seconds=20):
            ag.last_seen = utcnow()
            s.commit()
        # lo que ese programa avisa que sabe hacer («caras»: tapa las caras de las cámaras de identidad reservada)
        ag.caps = frozenset(x.strip().lower() for x in (request.headers.get("x-vigia-caps") or "")[:200].split(",")
                            if x.strip())
        return ag

    def blurs_faces(ag: Agent) -> bool:
        return FACES_CAP in (getattr(ag, "caps", None) or ())

    def hidden_cameras(s, ag: Agent, cams: list[Camera]) -> set[int]:
        """De `cams`, las de identidad reservada que este programa no puede recibir porque no tapa las caras (una
        máquina o una app de una versión anterior): para él es como si no existieran."""
        if blurs_faces(ag) or not cams:
            return set()
        clients = {c.id: c for c in s.query(Client).filter(Client.id.in_({c.client_id for c in cams}))}
        return {c.id for c in cams if camera_private(c, clients.get(c.client_id))}

    def needs_faces(s, ag: Agent, c: Camera, what: str = "abrir") -> bool:
        """Si la cámara es de identidad reservada. Y si este programa no tapa las caras, no sigue (409)."""
        if not camera_private(c, s.get(Client, c.client_id)):
            return False
        if not blurs_faces(ag):
            raise HTTPException(409, f"«{c.name}» es de identidad reservada (plan «Prevenir acoso»): para {what} hace "
                                     "falta la última versión del programa, que tapa las caras")
        return True

    def scope_client(user: User, client_id: int | None) -> int | None:
        if user.role == "cliente":
            if client_id is not None and client_id != user.client_id:
                raise HTTPException(403, "No tenés acceso a ese cliente")
            return user.client_id
        return client_id

    def get_or_404(s, model, id_: int, what: str):
        obj = s.get(model, id_)
        if not obj:
            raise HTTPException(404, f"{what} no encontrado")
        return obj

    def event_visible(user: User, ev: Event) -> None:
        # los ejemplos de entrenamiento de «Ajustar…» (source «ajuste») no son alertas: el cliente no los ve
        if user.role == "cliente" and (ev.client_id != user.client_id or ev.source == "ajuste"):
            raise HTTPException(404, "Evento no encontrado")

    def redirect_to(path: str | None, public: bool = False) -> RedirectResponse:
        """Redirección al archivo firmado. `public` (el link del aviso, sin sesión): firma por 5 minutos y sin caché,
        así un aviso revocado deja de abrir enseguida y la dirección firmada copiada vence pronto."""
        if not path:
            raise HTTPException(404, "Archivo todavía no disponible")
        try:
            url = storage.signed_download_url(path, 300 if public else 3600)
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc
        return RedirectResponse(url, status_code=307,
                                headers={"Cache-Control": "no-store" if public else "private, max-age=600"})

    def client_dict(c: Client) -> dict:
        return {"id": c.id, "name": c.name, "timezone": c.timezone, "telegram_chat_id": c.telegram_chat_id,
                "contact_whatsapp": c.contact_whatsapp, "contact_email": c.contact_email,
                "webhook_url": c.webhook_url, "notify_channels": notifier.available(c),
                "plans": list(c.plans or ["hurto"]), "hours": c.hours,
                "analysis_location": c.analysis_location or "general", "zone_limits": c.zone_limits or {},
                "report_skip": list(c.report_skip or []), "created_at": iso(c.created_at)}

    def user_dict(u: User) -> dict:
        return {"id": u.id, "username": u.username, "role": u.role, "client_id": u.client_id, "active": u.active}

    def agent_dict(a: Agent) -> dict:
        online = bool(a.last_seen and utcnow() - a.last_seen < timedelta(minutes=3))
        return {"id": a.id, "client_id": a.client_id, "central": a.client_id is None, "name": a.name,
                "last_seen": iso(a.last_seen), "online": online, "status": a.last_status or {},
                "process_imports": a.process_imports, "kind": a.kind or "pc", "capacity": a.capacity,
                "instance_id": a.instance_id, "draining": bool(a.draining),
                "version": (a.last_status or {}).get("version")}

    def operator_map(s) -> dict:
        """Nombres para mostrar en cada cámara: quién la revisa (usuario) y qué la analiza (PC o máquina), y dónde
        se analiza cada una."""
        return {"users": dict(s.query(User.id, User.username).all()),
                "agents": dict(s.query(Agent.id, Agent.name).all()), "locs": locations(s),
                "client_plans": {cid: ordered_plans(p) for cid, p in s.query(Client.id, Client.plans)}}

    def user_agent(s, u: User) -> Agent:
        """La PC de un usuario: se crea sola la primera vez (no hay que vincular ni nombrar PCs)."""
        a = s.query(Agent).filter_by(user_id=u.id).order_by(Agent.id).first()
        if a is None:
            a = Agent(client_id=None, name=f"PC de {u.username}", user_id=u.id, token_hash=token_hash(new_token()),
                      process_imports=True)
            s.add(a)
            s.flush()
        return a

    def assigned_camera_ids(s, u: User) -> list[int]:
        """Las cámaras que revisa el usuario (en modo «pcs», además, las analiza su PC)."""
        return [cid for (cid,) in s.query(Camera.id).filter(Camera.operator_id == u.id).order_by(Camera.id)]

    # ------------------------------------------------------------ máquinas de análisis (server/pool.py)
    def setting(s, key: str, default: str = "") -> str:
        row = s.get(AppSetting, key)
        return row.value if row is not None and row.value is not None else default

    def set_setting(s, key: str, value) -> None:
        row = s.get(AppSetting, key)
        if row is None:
            s.add(AppSetting(key=key, value=str(value)))
        else:
            row.value = str(value)

    def analysis_mode(s) -> str:
        return setting(s, "analysis_mode", "pcs")

    def locations(s) -> dict[int, str]:
        """Dónde se analiza cada cámara: lo que diga la cámara; si no, su cliente; si no, el ajuste general."""
        mode = analysis_mode(s)
        clients = dict(s.query(Client.id, Client.analysis_location).all())
        out = {}
        for cid, client_id, loc in s.query(Camera.id, Camera.client_id, Camera.analysis_location):
            cl = clients.get(client_id) or "general"
            out[cid] = loc if loc in ("pcs", "servidores") else (cl if cl in ("pcs", "servidores") else mode)
        return out

    def camera_on_pcs(s, c: Camera) -> bool:
        if c.analysis_location in ("pcs", "servidores"):
            return c.analysis_location == "pcs"
        cl = s.get(Client, c.client_id)
        loc = cl.analysis_location if cl is not None else "general"
        return (loc if loc in ("pcs", "servidores") else analysis_mode(s)) == "pcs"

    def sync_locations(s, before: dict[int, str]) -> int:
        """Después de cambiar dónde se analiza (en general, un cliente o una cámara): las cámaras que pasan a
        las máquinas guardan qué PC tenían; las que vuelven a «pcs» van a la PC de quien las revisa o a la
        que tenían antes. Las que van a máquinas las reparte `rebalance`."""
        after = locations(s)
        changed = [cid for cid, loc in after.items() if before.get(cid) != loc]
        if not changed:
            return 0
        try:
            backup = {int(k): v for k, v in json.loads(setting(s, "pcs_backup", "{}") or "{}").items()}
        except ValueError:
            backup = {}
        servers = {a.id for a in server_agents(s)}
        alive = {a for (a,) in s.query(Agent.id)}
        for c in s.query(Camera).filter(Camera.id.in_(changed)):
            if after[c.id] == "servidores":
                if c.agent_id not in servers:
                    backup[c.id] = c.agent_id
            elif c.operator_id:
                op = s.get(User, c.operator_id)
                c.agent_id = user_agent(s, op).id if op else None
            elif c.agent_id in servers or c.agent_id is None:
                prev = backup.get(c.id)
                c.agent_id = prev if prev in alive and prev not in servers else None
        set_setting(s, "pcs_backup", json.dumps({str(k): v for k, v in backup.items()}))
        bump_rev(s)
        return len(changed)

    def pool_capacity(s) -> float:
        try:
            return float(setting(s, "pool_capacity") or pool.DEFAULT_CAPACITY)
        except ValueError:
            return pool.DEFAULT_CAPACITY

    def pool_override(s) -> float | None:
        """«Cámaras recomendadas por máquina» puesto a mano por un administrador (None = automático, según la máquina:
        `pool.recommended`)."""
        try:
            v = float(setting(s, "machine_recommended") or 0)
        except ValueError:
            return None
        return v if v > 0 else None

    def machine_recs(s, agents: list[Agent]) -> dict[str, float]:
        """Cuántas cámaras se recomiendan para cada máquina (todos sus procesos juntos): lo que midieron sus procesos,
        cuántos procesadores tiene y si tiene placa de video (lo informa ella en cada estado), o el número a mano."""
        cap, override = pool_capacity(s), pool_override(s)
        measured: dict[str, float] = {}
        cores: dict[str, float] = {}
        gpu: set[str] = set()
        for a in agents:
            key = a.instance_id or f"agente-{a.id}"
            measured[key] = measured.get(key, 0.0) + capacity_of(a, cap)
            st = a.last_status if isinstance(a.last_status, dict) else {}
            cpu = st.get("cpu") if isinstance(st.get("cpu"), dict) else {}
            if type(cpu.get("cores")) in (int, float) and 0 < cpu["cores"] <= 512:
                cores[key] = max(cores.get(key, 0.0), float(cpu["cores"]))
            objs = st.get("objects") if isinstance(st.get("objects"), dict) else {}
            if type(cpu.get("gpu")) in (int, float) or objs.get("gpu") is True:
                gpu.add(key)
        return {k: round(pool.recommended(v, cores.get(k), k in gpu, override), 2) for k, v in measured.items()}

    def capacity_of(a: Agent, cap: float) -> float:
        """Lo que aguanta una máquina: lo que midió ella, pero no más del doble de «Cámaras por máquina» (una máquina
        falsa que dice 1000 se quedaba con todas las cámaras, y sus claves, sin analizar nada)."""
        return min(a.capacity or cap, 2 * cap)

    def one_per_clip(rows: list) -> list:
        """De las filas (con `clip_group` e `id`), una por video: las alertas que llevan el mismo clip cuentan una vez
        (la primera, si vienen en orden)."""
        seen, out = set(), []
        for r in rows:
            key = r.clip_group or -r.id
            if key not in seen:
                seen.add(key)
                out.append(r)
        return out

    def alerts_rev(s) -> str:
        """Cambia cuando llega una alerta o alguien etiqueta una: las apps de los demás usuarios recargan su lista
        (sin escribir nada en la base: es la última alerta y la última etiqueta)."""
        last_id, last_label = s.query(func.max(Event.id), func.max(Event.labeled_at)).filter(
            Event.alert.is_(True)).one()
        return f"{last_id or 0}.{last_label.isoformat() if last_label else ''}"

    def bump_rev(s) -> None:
        """Algo cambió en cámaras, zonas o clientes: las PCs y máquinas piden la configuración ya."""
        try:
            set_setting(s, "config_rev", int(setting(s, "config_rev", "0") or 0) + 1)
        except ValueError:
            set_setting(s, "config_rev", 1)

    def server_agents(s) -> list[Agent]:
        return s.query(Agent).filter(Agent.kind == "servidor").order_by(Agent.id).all()

    def is_online(a: Agent, now: datetime) -> bool:
        return bool(a.last_seen and now - a.last_seen < pool.ONLINE)

    def camera_weights(s, times: list[datetime | None]) -> tuple[list[Camera], list[dict[int, float]]]:
        """Peso de cada cámara habilitada que se analiza en las máquinas, en cada momento pedido (server/pool.py). Un
        momento None = con el local abierto: es el lugar que **reserva** en su máquina (el tope se cuenta con eso: una
        cámara con el local cerrado no le deja su lugar a otra, porque mañana lo vuelve a necesitar)."""
        locs = locations(s)
        cams = [c for c in s.query(Camera).filter(Camera.enabled.is_(True)).order_by(Camera.id)
                if locs.get(c.id) == "servidores"]
        clients = ({c.id: c for c in s.query(Client).filter(Client.id.in_({c.client_id for c in cams}))}
                   if cams else {})
        out: list[dict[int, float]] = [{} for _ in times]
        theft = theft_specs(s) if cams else {}
        for c in cams:
            cl = clients.get(c.client_id)
            if cl is None:
                continue
            analysis = camera_analysis(c, cl, theft)
            fps, pose = camera_fps(c, analysis), pool.uses_pose(analysis)  # mira posturas (gestos o IA): pesa más
            # «Personas lejos»: el detector pasa 5 veces por cuadro (el de movimiento no tiene partes: no cambia)
            far = c.detector != "motion" and bool((analysis.get("detection") or {}).get("far"))
            for i, t in enumerate(times):
                out[i][c.id] = pool.camera_weight(fps=fps, mode=c.mode or "vivo", brand=c.brand,
                                                  hours=cl.hours if t is not None else None,
                                                  tz=cl.timezone, off_hours=c.off_hours or "apagada",
                                                  now=t or utcnow(), pose=pose, far=far)
        return cams, out

    def pool_servers(s, now: datetime) -> tuple[dict[int, float], dict[int, str]]:
        """Los procesos de las máquinas de análisis que pueden recibir cámaras (en línea y sin vaciar) con lo que
        aguanta cada uno, y a qué máquina pertenece cada proceso."""
        cap = pool_capacity(s)
        agents = server_agents(s)
        groups = {a.id: a.instance_id or f"agente-{a.id}" for a in agents}
        recs = machine_recs(s, agents)
        total: dict[str, float] = {}
        for a in agents:
            total[groups[a.id]] = total.get(groups[a.id], 0.0) + capacity_of(a, cap)
        # cada proceso, su parte de lo recomendado para su máquina (según lo que midió cada uno)
        return ({a.id: recs[groups[a.id]] * capacity_of(a, cap) / max(total[groups[a.id]], 1e-9)
                 for a in agents if is_online(a, now) and not a.draining}, groups)

    def image_age(c: Camera, now: datetime) -> float | None:
        return (now - c.preview_at).total_seconds() if c.preview_at else None

    def holds_place(c: Camera, now: datetime) -> bool:
        """La cámara ocupa lugar en las máquinas: dio imagen en los últimos 3 días, o se la marcó para analizar hace
        menos de eso (todavía puede no haber conectado). Una que no da imagen hace días sigue asignada (si el
        grabador vuelve, arranca sola) pero no le saca el lugar a otra."""
        age = image_age(c, now)
        if age is not None and age < pool.ALIVE_S:
            return True
        return bool(c.analyze_since and (now - c.analyze_since).total_seconds() < pool.ALIVE_S)

    def pool_room(s) -> dict:
        """Cuánto lugar hay en las máquinas en línea: el tope de todas y lo que ocupan las cámaras marcadas para
        analizar (con el local abierto: una cámara con el local cerrado no le deja su lugar a otra)."""
        now = utcnow()
        servers, groups = pool_servers(s, now)
        cams, (w_open,) = camera_weights(s, [None])
        held = {c.id: w_open.get(c.id, 0.0) for c in cams if holds_place(c, now)}
        return {"capacity": sum(pool.machine_caps(servers, groups).values()),
                "reserved": sum(held.values()), "held": held, "weights": w_open, "cameras": cams,
                "idle": [c for c in cams if c.id not in held]}  # marcadas que no dan imagen hace días

    def machines_of(s, now: datetime, weights: dict[int, float]) -> list[pool.Machine]:
        agents = server_agents(s)
        cap = pool_capacity(s)
        load: dict[int, float] = {}
        if agents:
            for cid, aid in s.query(Camera.id, Camera.agent_id).filter(Camera.agent_id.in_([a.id for a in agents])):
                load[aid] = load.get(aid, 0.0) + weights.get(cid, 0.0)
        groups: dict[str, pool.Machine] = {}
        for a in agents:  # varios procesos en la misma máquina = una sola máquina
            key = a.instance_id or f"agente-{a.id}"
            m = groups.setdefault(key, pool.Machine(key, a.instance_id, [], False, True, 0.0, 0.0))
            m.agent_ids.append(a.id)
            m.names.append(a.name)
            m.online = m.online or is_online(a, now)
            m.draining = m.draining and bool(a.draining)
            m.leaving = m.leaving or is_leaving(a)
            m.fixed = m.fixed or is_fixed(a)
            m.capacity += capacity_of(a, cap)
            m.load += load.get(a.id, 0.0)
        recs = machine_recs(s, agents)
        for m in groups.values():
            m.online = m.online and not m.leaving  # se va: el plan pide otra si hace falta
            m.capacity = recs.get(m.key, m.capacity)  # lo recomendado para la máquina (todos sus procesos juntos)
        return list(groups.values())

    def is_leaving(a: Agent) -> bool:
        return bool((a.last_status or {}).get("leaving"))

    def is_fixed(a: Agent) -> bool:
        """Máquina fija (siempre prendida, no la maneja el encendedor): lo dice ella en cada estado (`VIGIA_FIJA`)."""
        return bool((a.last_status or {}).get("fixed"))

    def try_lock(s) -> bool:
        """Un solo reparto a la vez (Vercel puede atender dos pedidos juntos)."""
        if s.get_bind().dialect.name != "postgresql":
            return True
        return bool(s.execute(select(func.pg_try_advisory_xact_lock(727001))).scalar())

    def rebalance(s, force: bool = False) -> bool:
        """Reparte las cámaras entre las máquinas de análisis en línea. Como mucho cada 20 s (salvo `force`)."""
        if "servidores" not in set(locations(s).values()):
            return False
        now = utcnow()
        last = setting(s, "balance_at")
        if not force and last:
            try:
                if now - datetime.fromisoformat(last) < timedelta(seconds=20):
                    return False
            except ValueError:
                pass
        if not try_lock(s):
            return False
        set_setting(s, "balance_at", now.isoformat())
        cap = pool_capacity(s)
        agents = server_agents(s)
        cams, (w_now, w_soon, w_open) = camera_weights(s, [now, pool.soon(now), None])
        if any(a.draining for a in agents):
            # Una máquina marcada para vaciar que vuelve a hacer falta (la otra se cayó o la apagaron) recibe cámaras
            # de nuevo acá, sin esperar al encendedor. Marcar para vaciar lo hace solo el encendedor
            # (/api/agent/scale); pero si el encendedor vive en la máquina que se cayó, nadie la desmarcaba y las
            # cámaras quedaban sin analizar
            spare = int(setting(s, "pool_spare", "0") or 0)
            ms = machines_of(s, now, w_now)
            p = pool.plan(sum(w_now.values()), sum(w_soon.values()), ms, cap, spare if cams else 0)
            needed = {aid for m in ms if m.online and p.draining.get(m.key) is False for aid in m.agent_ids}
            for a in agents:
                if a.draining and a.id in needed:
                    a.draining = False
                    log.info("Máquina %r vuelve a recibir cámaras (hace falta de nuevo)", a.name)
        servers, groups = pool_servers(s, now)
        if not servers:
            s.commit()
            return False
        # Se reparte por lo que cada cámara ocupa con el local abierto (no cambia con la hora: no se mueven cámaras
        # cada vez que un local abre o cierra) y contando la máquina entera (sus procesos comparten el lugar). Las que
        # dieron imagen hace poco se acomodan primero (`pool.life_rank`: dato guardado, no depende de reinicios)
        ranks = {c.id: pool.life_rank(image_age(c, now)) for c in cams}
        result = pool.assign([(c.id, w_open.get(c.id, 0.0), c.agent_id) for c in cams], servers, groups, ranks)
        moved = 0
        for c in cams:
            new = result.get(c.id)
            if new is not None and c.agent_id != new:
                c.agent_id = new
                moved += 1
        if moved:
            bump_rev(s)
            log.info("Reparto de cámaras: %d movidas entre %d procesos", moved, len(servers))
        s.commit()
        return moved > 0

    def pc_mode(s, ag: Agent) -> str:
        """Para la nota de la app: «servidores» si las cámaras que revisa este usuario las analizan las máquinas."""
        if ag.user_id is None:
            return analysis_mode(s)
        locs = locations(s)
        mine = [cid for (cid,) in s.query(Camera.id).filter(Camera.operator_id == ag.user_id)]
        if mine and all(locs.get(c) == "servidores" for c in mine):
            return "servidores"
        return analysis_mode(s)

    def check_pool_key(s, key: str) -> None:
        stored = setting(s, "pool_key_hash")
        if not stored or not secrets.compare_digest(token_hash(key.strip()), stored):
            raise HTTPException(401, "Clave de máquinas inválida (se crea en la app: Máquinas → «Más» → «Clave para máquinas nuevas»)")

    def analysis_overview(s, apply_draining: bool = False) -> dict:
        now = utcnow()
        cams, (w_now, w_soon, w_open) = camera_weights(s, [now, pool.soon(now), None])
        ms = machines_of(s, now, w_now)
        # lo que ocupan sus cámaras para el tope: con el local abierto, y solo las que dan imagen o son nuevas
        w_held = {c.id: w_open.get(c.id, 0.0) for c in cams if holds_place(c, now)}
        held = {m.key: m.load for m in machines_of(s, now, w_held)}
        spare = int(setting(s, "pool_spare", "0") or 0)
        mode = analysis_mode(s)
        # solo cuentan las cámaras que se analizan en máquinas (en general, por cliente o por cámara)
        p = pool.plan(sum(w_now.values()), sum(w_soon.values()), ms, pool_capacity(s), spare if cams else 0)
        if apply_draining:
            by_id = {a.id: a for a in server_agents(s)}
            for m in ms:
                if m.key in p.draining:
                    for aid in m.agent_ids:
                        by_id[aid].draining = p.draining[m.key]
                    m.draining = p.draining[m.key]
            s.commit()
        cam_count: dict[int, int] = {}
        for c in cams:
            if c.agent_id is not None:
                cam_count[c.agent_id] = cam_count.get(c.agent_id, 0) + 1
        open_now = sum(1 for w in w_now.values() if w > 0)
        clients_on = sorted({c.client_id for c in cams})
        seen: dict[str, str] = {}  # máquina → último contacto (el más nuevo de sus procesos)
        for a in server_agents(s):
            key = a.instance_id or f"agente-{a.id}"
            if a.last_seen and iso(a.last_seen) > (seen.get(key) or ""):
                seen[key] = iso(a.last_seen)
        up = [m for m in ms if m.online and not m.draining]
        # procesador que gasta cada máquina (lo informa cada proceso, agent/consumo.py): la suma de sus procesos en
        # línea, por grupo, y cuántos procesadores tiene
        used: dict[str, dict[str, float]] = {}
        for a in server_agents(s):
            cpu = (a.last_status or {}).get("cpu")
            if isinstance(cpu, dict) and is_online(a, now):
                tot = used.setdefault(a.instance_id or f"agente-{a.id}", {})
                for k, v in cpu.items():
                    if type(v) in (int, float):
                        # (los de la máquina entera, iguales en todos sus procesos, no se suman)
                        tot[k] = max(tot.get(k, 0.0), v) if k in MACHINE_WIDE else round(tot.get(k, 0.0) + v, 2)
        rec_total, held_total = round(sum(m.capacity for m in up), 2), round(sum(w_held.values()), 2)
        return {"mode": mode, "capacity": pool_capacity(s), "spare": spare, "clients_on_servers": clients_on,
                # cámaras recomendadas por máquina puestas a mano (None = automático, según cada máquina)
                "recommended": pool_override(s),
                "has_pool_key": bool(setting(s, "pool_key_hash")), "plan": p.as_dict(),
                "cameras": len(cams), "cameras_active": open_now,
                # lo recomendado para las máquinas en línea, lo que ocupan las cámaras marcadas para analizar, cómo
                # quedan (ok / alto / pasada) y cuántas de las marcadas no dan imagen hace días (esas no ocupan lugar)
                "room": {"capacity": rec_total, "reserved": held_total, "idle": len(cams) - len(w_held),
                         "level": pool.level(held_total, rec_total)},
                "online_instances": [m.instance_id for m in ms if m.online and m.instance_id],
                "leaving_instances": [m.instance_id for m in ms if m.leaving and m.instance_id],
                # las fijas en línea: el encendedor las descuenta de las que tiene que prender y nunca las toca
                "fixed_instances": [m.instance_id for m in ms if m.fixed and m.online and m.instance_id],
                "machines": [{"key": m.key, "instance_id": m.instance_id, "names": m.names, "agent_ids": m.agent_ids,
                              "online": m.online, "draining": m.draining, "leaving": m.leaving, "fixed": m.fixed,
                              "capacity": m.capacity, "last_seen": seen.get(m.key),
                              "load": round(m.load, 2), "reserved": round(held.get(m.key, 0.0), 2),
                              "level": pool.level(held.get(m.key, 0.0), m.capacity) if m.online else "",
                              "cpu": used.get(m.key),
                              "cameras": sum(cam_count.get(a, 0) for a in m.agent_ids)}
                             for m in ms]}

    def camera_dict(c: Camera, user: User, status: dict | None = None, ops: dict | None = None) -> dict:
        own = ((ops or {}).get("client_plans") or {}).get(c.client_id, [])  # lo que contrató su cliente
        d = {"id": c.id, "client_id": c.client_id, "agent_id": c.agent_id, "name": c.name, "enabled": c.enabled,
             "detector": c.detector, "process_fps": c.process_fps, "zones": c.zones or [], "rules": clean_rules(c.rules),
             "gestures": saved_gestures(c.gestures),  # lo elegido a mano, o None = los de su tipo (gestures_default)
             "has_preview": bool(c.preview_path), "preview_at": iso(c.preview_at), "status": status,
             "live": bool(status and status.get("live")), "mode": c.mode or "vivo",
             # qué mide de lo que contrató el cliente: lo elegido (None = todo lo del cliente) y lo que rige
             "plans": c.plans, "measures": pick_plans(c.plans, own)}
        if PRIVATE_PLAN in d["measures"]:
            # identidad reservada: sus imágenes van siempre con las caras tapadas. `has_preview` solo si la imagen
            # guardada llegó tapada; `faces_ok`: quien la analiza ya las está tapando (lo dice en su estado)
            d.update(private=True, has_preview=bool(c.preview_path and c.preview_path == private_path(preview_file(c))),
                     faces_ok=bool(status and status.get("faces")))
        if user.role in ("vendedor", "revisor") and status:  # (el motivo de un error puede nombrar la dirección del grabador)
            d["status"] = {k: v for k, v in status.items() if k not in ("error", "reason")}
        if user.role == "revisor":  # lo que usa el reproductor de «Alertas»: con qué sensibilidad mira la IA de su
            # PC y si al clip de la máquina lo puede reemplazar el del grabador
            d.update(detection=camera_detection(c).to_dict(compact=False), nvr_clips=c.nvr_clips,
                     has_source_url=bool(c.source_url_enc))
        if user.role in ("admin", "entrenador"):  # el equipo: conexión, ajustes y quién la analiza
            prof_rules = camera_profile(c)["rules"]
            d.update(brand=c.brand, host=c.host, username=c.username, has_password=bool(c.password_enc),
                     channel=c.channel,
                     rtsp_port=c.rtsp_port, http_port=c.http_port, detect_stream=c.detect_stream,
                     nvr_clips=c.nvr_clips, playback_time=c.playback_time, has_source_url=bool(c.source_url_enc),
                     hpp_serial=c.hpp_serial, hc_resource_id=c.hc_resource_id, alarm_cfg=alarm_cfg_of(c),
                     profile=c.profile or "general", off_hours=c.off_hours or "apagada",
                     analysis_location=c.analysis_location or "general", tuning=c.tuning or "sin_ajustar",
                     tuned_by=c.tuned_by, tuned_at=iso(c.tuned_at), tuning_notes=c.tuning_notes,
                     # lo que rige por el tipo de cámara si no se eligió a mano (para mostrarlo en los editores)
                     rules_default=list(RULE_TYPES if prof_rules is None else prof_rules),
                     gestures_default=type_gestures(c),
                     # los del tipo sin mirar las reglas (con las reglas apagadas a mano, el tipo no prende gestos)
                     profile_gestures=[] if camera_profile(c).get("only_metrics")
                     else list(camera_profile(c).get("gestures") or []))
            det = camera_detection(c)  # completa (con los valores de siempre) para llenar los formularios
            d.update(detection=det.to_dict(compact=False), detection_default=det.is_default)
            ops = ops or {}
            op_name = (ops.get("users") or {}).get(c.operator_id) if c.operator_id else None
            d.update(operator_id=c.operator_id if op_name else None, operator_name=op_name,
                     analyzer_name=(ops.get("agents") or {}).get(c.agent_id) if c.agent_id else None,
                     analyzed=(ops.get("locs") or {}).get(c.id) == "servidores")
        return d

    def alarm_cfg_of(c: Camera) -> dict:
        return {**AlarmCfgIn().model_dump(), **(c.alarm_cfg or {})}

    def clip_rev(e: Event) -> int:
        """Cuántas veces recibió su clip la alerta: 1 con el que arma la máquina, 2 cuando el del grabador (más
        fluido, llega minutos después) lo reemplaza. 0: todavía sin clip, o de antes del 15 dic."""
        return int(finite((e.meta or {}).get("clip_rev")) or 0)

    def clip_link(e: Event) -> str:
        """El link del clip de una alerta. Con el clip reemplazado lleva la versión: el navegador guarda por 10
        minutos a dónde llevaba el link (`redirect_to`), y el de antes llevaba al archivo anterior."""
        rev = clip_rev(e)
        return f"/api/events/{e.id}/clip" + (f"?v={rev}" if rev > 1 else "")

    def event_dict(e: Event, cam_name: str | None = None, client_name: str | None = None, user: User | None = None) -> dict:
        if user is not None and user.role == "cliente":  # la nota es del equipo («es la encargada, no avisar»)
            return {**event_dict(e, cam_name, client_name), "note": None}
        return {
            "id": e.id, "uuid": e.uuid, "client_id": e.client_id, "client_name": client_name,
            "camera_id": e.camera_id, "camera_name": cam_name, "source": e.source, "import_id": e.import_id,
            "type": e.type, "severity": e.severity, "zone": e.zone, "description": e.description,
            "video_ts": e.video_ts, "occurred_at": iso(e.occurred_at), "score": e.score, "alert": e.alert,
            "features": e.features or {}, "label": e.label, "note": e.note, "labeled_at": iso(e.labeled_at),
            "snapshot_url": f"/api/events/{e.id}/snapshot" if e.snapshot_path else None,
            "clip_url": clip_link(e) if e.clip_path else None, "clip_source": e.clip_source,
            # cuántas veces recibió su clip: 1 con el de la máquina, 2 cuando el del grabador lo reemplaza (la app
            # vuelve a bajarlo y a analizarlo: lo bajado y lo que vio la IA se guardan por esta versión)
            "clip_rev": clip_rev(e),
            "alarm": (e.meta or {}).get("alarm"),
            # para ubicar la alerta en el clip (la barra del reproductor de la app): el segundo, si la máquina lo
            # mandó, y si no, el recuadro de la persona en ese momento
            "clip_offset_s": (e.meta or {}).get("clip_offset_s"),
            "bbox": (e.meta or {}).get("bbox"), "frame_size": (e.meta or {}).get("frame_size"),
            "group": None,  # (las otras alertas del mismo video: `with_groups`)
        }

    def moment_dict(m: Event) -> dict:
        """Una alerta dentro de un video con varias: lo que hace falta para marcarla en la barra del reproductor."""
        meta = m.meta or {}
        return {"id": m.id, "type": m.type, "track_id": m.track_id, "occurred_at": iso(m.occurred_at),
                "description": m.description, "label": m.label, "clip_offset_s": meta.get("clip_offset_s"),
                "bbox": meta.get("bbox"), "frame_size": meta.get("frame_size")}

    def with_groups(s, pairs: list[tuple[Event, dict]]) -> list[dict]:
        """A cada alerta que comparte el video con otras le suma `group`: todas las de ese video (ella también), en
        orden. Una sola fila por video en la lista; la app marca cada momento en la barra. El clip que se ve es el de
        la última que lo tiene: desde el 30 nov es el mismo archivo para todas, y en las de antes (cada una con su clip,
        que arrancaba en el mismo momento y terminaba en ella) es el que llega hasta la última alerta."""
        gids = {e.clip_group for e, _d in pairs if e.clip_group}
        groups: dict[int, list[Event]] = {}
        if gids:
            for m in (s.query(Event).filter(Event.clip_group.in_(gids), Event.type.notin_(RETIRED_TYPES))
                      .order_by(Event.occurred_at, Event.id)):
                groups.setdefault(m.clip_group, []).append(m)
        out = []
        for e, d in pairs:
            g = groups.get(e.clip_group) if e.clip_group else None
            if not g or len(g) < 2:
                out.append(d)
                continue
            last = next((m for m in reversed(g) if m.clip_path), None)
            out.append({**d, "group": [moment_dict(m) for m in g],
                        **({"clip_url": clip_link(last), "clip_source": last.clip_source, "clip_rev": clip_rev(last)}
                           if last is not None else {})})
        return out

    def join_clip_group(s, ev: Event) -> None:
        """Si `ev` lleva el mismo video que otra alerta de su cámara, quedan en un grupo (`Event.clip_group` = el id
        de la primera). Lo dice la máquina (`clip_of`: la alerta dueña del clip), solo cuando junta alertas en un clip
        (`VIGIA_CLIPS_JUNTOS=si`; de fábrica, desde el 8 dic, cada alerta tiene su clip corto y va sola). Ya no se
        adivina por el momento en que arranca el clip: con clips de 16 s, dos alertas de la misma cámara a menos de
        3 s una de otra son dos clips (y dos tipos de alerta) distintos."""
        if ev.source != "vivo" or ev.id is None:
            return
        members = {ev.id: ev}
        host_uuid = (ev.meta or {}).get("clip_of")
        if host_uuid:
            host = s.query(Event).filter(Event.uuid == host_uuid, Event.camera_id == ev.camera_id).first()
            if host is not None:
                members[host.id] = host
        # (las que ya tenían grupo traen a las demás de su grupo)
        gids = {m.clip_group for m in members.values() if m.clip_group}
        if gids:
            for m in s.query(Event).filter(Event.clip_group.in_(gids)):
                members[m.id] = m
        if len(members) < 2:
            return
        leader = min(members)
        for m in members.values():
            m.clip_group = leader

    def regroup_clips(s, since: datetime) -> int:
        """Junta las alertas de antes que llevan el mismo video (una vez, al publicar esto): de cada cámara, las que
        tienen clip y arrancan a menos de `CLIP_GROUP_SLACK_S` una de otra. Devuelve cuántas quedaron en un grupo."""
        rows = s.query(Event.id, Event.camera_id, Event.occurred_at, Event.meta, Event.clip_path).filter(
            Event.source == "vivo", Event.clip_path.isnot(None), Event.occurred_at >= since).all()
        starts = []
        for eid, cam, at, meta, path in rows:
            off = finite((meta or {}).get("clip_offset_s")) if isinstance(meta, dict) else None
            if off is not None and at is not None:
                starts.append((cam, at - timedelta(seconds=off), eid))
        starts.sort()
        groups: list[list[int]] = []
        prev = None
        for cam, at, eid in starts:
            if prev is not None and prev[0] == cam and (at - prev[1]).total_seconds() <= CLIP_GROUP_SLACK_S:
                groups[-1].append(eid)
            else:
                groups.append([eid])
            prev = (cam, at)
        n = 0
        for g in groups:
            if len(g) > 1:
                s.execute(update(Event).where(Event.id.in_(g)).values(clip_group=min(g)))
                n += len(g)
        return n

    def import_dict(i: VideoImport, cam_name=None) -> dict:
        return {"id": i.id, "client_id": i.client_id, "camera_id": i.camera_id, "camera_name": cam_name,
                "filename": i.filename, "size_bytes": i.size_bytes,
                "recorded_at": i.recorded_at.isoformat() if i.recorded_at else None,
                "duration_s": i.duration_s, "status": i.status, "progress": i.progress, "error": i.error,
                "created_at": iso(i.created_at), "video_url": f"/api/imports/{i.id}/video"}

    def event_files(e: Event) -> list[str]:
        """Los archivos de una alerta en el almacenamiento: la foto, el clip y, de las que mandan las máquinas, los
        dos clips posibles (el de la máquina y el del grabador que lo reemplaza: uno pudo haber llegado sin que se
        registrara, por un corte o porque la cámara pasó a otra máquina)."""
        out = [p for p in (e.snapshot_path, e.clip_path) if p]
        if e.uuid and e.source == "vivo" and e.client_id and e.camera_id:
            out += [p for p in (clip_file(e), clip_file(e, True)) if p not in out]
        return out

    def delete_event_media(events: list[Event]) -> None:
        storage.remove([p for e in events for p in event_files(e)])

    def report_link(token: str) -> str:
        base = (st.public_url or "").rstrip("/")
        return f"{base}/aviso.html#t={token}"  # (en el fragmento: no viaja en los pedidos ni queda en registros)

    def report_dict(r: ClientReport, for_client: bool, ev: Event | None = None,
                    cam_name: str | None = None, client_name: str | None = None) -> dict:
        d = {"id": r.id, "event_id": r.event_id, "client_id": r.client_id, "client_name": client_name,
             "camera_name": cam_name, "message": r.message, "status": r.status,
             "sent_at": iso(r.sent_at), "viewed_at": iso(r.viewed_at), "expires_at": iso(r.expires_at),
             "occurred_at": iso(ev.occurred_at) if ev else None,
             "has_clip": bool(ev and ev.clip_path), "link": report_link(r.public_token),
             "tag": notice_tag(ev.type if ev else None)}  # «Posible hurto», «Posible violencia o acoso»…
        if not for_client:  # el cliente no ve a qué canales ni con qué resultado se envió
            d.update(channels=r.channels or [], delivery=r.delivery or {})
        return d

    # ------------------------------------------------------------ archivos locales (solo sin Supabase)
    if isinstance(storage, LocalStorage):
        @app.get("/api/_files/{path:path}", include_in_schema=False)
        def local_get(path: str, exp: int, sig: str):
            if not storage.verify("get", path, exp, sig) or not storage.exists(path):
                raise HTTPException(404, "No disponible")
            return FileResponse(storage.file(path))

        @app.put("/api/_files/upload/{path:path}", include_in_schema=False)
        async def local_put(path: str, exp: int, sig: str, request: Request):
            if not storage.verify("put", path, exp, sig):
                raise HTTPException(403, "Firma inválida")
            f = storage.file(path)
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "wb") as out:
                async for chunk in request.stream():
                    out.write(chunk)
            return {"ok": True}

    # ------------------------------------------------------------ sesión
    @app.post("/api/login")
    def login(body: LoginIn, request: Request, response: Response, s=Depends(db)) -> dict:
        ip = client_ip(request)
        check_throttle(s, "login", ip, body.username)
        u = s.query(User).filter_by(username=body.username).first()
        if not check_password(u, body.password):
            record_failure(s, "login", ip, body.username)
            raise HTTPException(401, "Usuario o clave incorrectos")
        clear_failures(s, "login", ip, body.username)
        if needs_rehash(u.password_hash):  # guardada con lo de antes: se rehace con lo de ahora
            u.password_hash = hash_password(body.password)
        token = new_token()
        s.add(SessionToken(token_hash=token_hash(token), user_id=u.id,
                           expires_at=utcnow() + timedelta(days=st.session_days)))
        s.commit()
        response.set_cookie(COOKIE, token, httponly=True, samesite="lax", secure=secure_cookie,
                            max_age=st.session_days * 86400)
        return {"user": user_dict(u), "token": token}

    @app.post("/api/logout")
    def logout(request: Request, response: Response, s=Depends(db)) -> dict:
        token = request_token(request)  # (la app cierra sesión con su Bearer: antes quedaba viva)
        if token:
            s.query(SessionToken).filter_by(token_hash=token_hash(token)).delete()
            s.commit()
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/me")
    def me(user: User = Depends(current_user)) -> dict:
        return user_dict(user)

    @app.post("/api/me/password")
    def change_password(body: PasswordIn, request: Request, user: User = Depends(current_user), s=Depends(db)) -> dict:
        u = s.get(User, user.id)
        ip = client_ip(request)
        check_throttle(s, "password", ip, u.username)
        if not verify_password(body.current, u.password_hash):
            record_failure(s, "password", ip, u.username)
            raise HTTPException(422, "La clave actual no es correcta")
        strong_password(body.new, u.username)
        u.password_hash = hash_password(body.new)
        # las demás sesiones abiertas con la clave vieja se cierran (esta sigue)
        mine = token_hash(request_token(request) or "")
        s.query(SessionToken).filter(SessionToken.user_id == u.id, SessionToken.token_hash != mine).delete()
        # y la PC: quien se llevó la cuenta con la clave vieja no sigue bajando claves de grabadores con ese token (la
        # app de este usuario vuelve a pedir el suyo con «Entrá de nuevo»)
        s.query(Agent).filter(Agent.user_id == u.id).update({"token_hash": token_hash(new_token())},
                                                            synchronize_session=False)
        s.commit()
        return {"ok": True}

    @app.get("/api/health")
    def health(s=Depends(db)) -> dict:
        s.execute(select(1))
        return {"status": "ok", "storage": "supabase" if isinstance(storage, SupabaseStorage) else "local",
                "database": s.get_bind().dialect.name}

    @app.get("/api/app/download")
    def app_download(plataforma: Literal["windows", "mac"] = "windows", user: User = Depends(app_users)) -> RedirectResponse:
        """Descarga del .zip de la app (Windows, o Mac con `plataforma=mac`) para el personal logueado en la web (sirve
        aunque el repositorio sea privado: no hace falta cuenta de GitHub)."""
        return RedirectResponse(app_update(download=True, plataforma=plataforma, _=user)["url"], status_code=302,
                                headers={"Cache-Control": "no-store"})

    @app.post("/api/app/crash")
    def app_crash(body: AppCrashIn, user: User = Depends(app_users), s=Depends(db)) -> dict:
        """La app avisa que la vez anterior se cerró sola (lo manda al volver a abrir, sin que nadie haga nada): queda
        guardado para ver dónde se cae en esa PC. Solo texto: de dónde venía el programa y el final de su registro."""
        since = utcnow() - timedelta(days=1)
        if s.query(AppCrash).filter(AppCrash.user_id == user.id, AppCrash.at >= since).count() >= MAX_CRASH_REPORTS:
            raise HTTPException(429, "Ya se informaron muchos cierres hoy")

        def clean(text: str) -> str:  # (Postgres no guarda el carácter nulo)
            return text.replace("\x00", "")
        s.add(AppCrash(user_id=user.id, kind=body.kind, version=clean(body.version) or None,
                       platform=clean(body.platform) or None, happened=clean(body.happened) or None,
                       doing=clean(body.doing) or None, text=clean(body.text)))
        s.commit()
        return {"ok": True}

    release_cache: dict[str, tuple[float, dict]] = {}
    signed_cache: dict[int, tuple[float, str]] = {}
    SIGNED_FOR_S = 120  # (el link firmado de GitHub dura más; se reusa este rato para no gastar consultas)

    def github() -> httpx.Client:
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if st.github_token:
            headers["Authorization"] = "Bearer " + st.github_token
        return httpx.Client(timeout=15, headers=headers)

    def latest_release(h: httpx.Client) -> dict:
        """La última versión publicada, guardada 5 minutos: GitHub sin token deja 60 consultas por hora por IP y Vercel
        sale por IPs compartidas (cada app que abre pregunta)."""
        cached = release_cache.get("rel")
        if cached and time.time() - cached[0] < 300:
            return cached[1]
        r = h.get(f"https://api.github.com/repos/{st.github_repo}/releases/latest")
        if r.status_code == 403 and r.headers.get("x-ratelimit-remaining") == "0":
            raise HTTPException(503, "GitHub está limitando las consultas: probá de nuevo en unos minutos")
        if r.status_code in (401, 403, 404):
            raise HTTPException(503, "El servidor no puede leer las versiones publicadas en GitHub (si el "
                                     "repositorio es privado, falta GITHUB_TOKEN en Vercel o venció).")
        r.raise_for_status()
        rel = r.json()
        release_cache["rel"] = (time.time(), rel)
        return rel

    def release_asset(rel: dict, plataforma: str) -> dict | None:
        suffix = "mac.zip" if plataforma == "mac" else "windows.zip"
        return next((x for x in rel.get("assets") or [] if x.get("name", "").endswith(suffix)), None)

    def release_version(rel: dict) -> str:
        return (rel.get("tag_name") or "").removeprefix("agente-v").removeprefix("v")

    def signed_asset(h: httpx.Client, asset: dict | None, plataforma: str) -> str:
        """El link directo al .zip (de GitHub, vence solo)."""
        if not asset:
            raise HTTPException(404, "La última versión no tiene el .zip para "
                                     + ("Mac" if plataforma == "mac" else "Windows"))
        kept = signed_cache.get(asset["id"])
        if kept and time.time() - kept[0] < SIGNED_FOR_S:
            return kept[1]
        d = h.get(f"https://api.github.com/repos/{st.github_repo}/releases/assets/{asset['id']}",
                  headers={"Accept": "application/octet-stream"}, follow_redirects=False)
        if d.status_code not in (301, 302, 303, 307, 308):
            raise HTTPException(502, f"GitHub no dio el link de descarga ({d.status_code})")
        signed_cache[asset["id"]] = (time.time(), d.headers["location"])
        return d.headers["location"]

    @app.get("/api/app/update")
    def app_update(download: bool = False, plataforma: Literal["windows", "mac"] = "windows",
                   _: User = Depends(app_users)) -> dict:
        """Última versión de la app de escritorio publicada en GitHub Releases. Con `download=1`
        devuelve además un link de descarga directo que vence en unos minutos. Si el repositorio
        es privado hace falta GITHUB_TOKEN en el servidor (el programa nunca ve ese token).
        `plataforma=mac` (la app de Mac, desde el 2 dic): el .zip de Mac; si esa versión no lo trae (salió solo la de
        Windows), `version` va vacía (para la Mac no hay nada nuevo). Sin `plataforma`, Windows, como siempre."""
        try:
            with github() as h:
                rel = latest_release(h)
                asset = release_asset(rel, plataforma)
                return {"version": release_version(rel) if asset or plataforma != "mac" else None,
                        "tag": rel.get("tag_name") or "", "published_at": rel.get("published_at"),
                        "notes": rel.get("body") or "", "size": (asset or {}).get("size"),
                        "url": signed_asset(h, asset, plataforma) if download else None, "plataforma": plataforma}
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"No se pudo consultar GitHub: {exc}") from exc

    # la página de descarga (public/descargar, 30 dic): sin usuario, solo la última versión. La red de Vercel guarda las
    # respuestas un rato: muchas visitas juntas no llegan ni al servidor ni a GitHub
    @app.get("/api/app/latest")
    def app_latest() -> JSONResponse:
        """Qué versión se baja y cuánto pesa cada una (None: esa versión no la trae). Si GitHub no contesta, todo vacío:
        la página muestra los botones igual."""
        try:
            with github() as h:
                rel = latest_release(h)
        except (HTTPException, httpx.HTTPError) as exc:
            log.warning("Página de descarga: no se pudo leer la última versión (%s)", exc)
            return JSONResponse({"version": None}, headers={"Cache-Control": "public, max-age=0, s-maxage=30"})
        sizes = {k: (release_asset(rel, k) or {}).get("size") for k in ("windows", "mac")}
        return JSONResponse({"version": release_version(rel), "published_at": rel.get("published_at"), **sizes},
                            headers={"Cache-Control": "public, max-age=0, s-maxage=300"})

    @app.get("/api/app/latest/{plataforma}")
    def app_latest_download(plataforma: Literal["windows", "mac"]) -> RedirectResponse:
        """Baja el .zip de la última versión. La app sola no da acceso a nada: para entrar hace falta un usuario."""
        try:
            with github() as h:
                url = signed_asset(h, release_asset(latest_release(h), plataforma), plataforma)
        except httpx.HTTPError as exc:
            raise HTTPException(502, "No se pudo preparar la descarga: probá de nuevo en unos minutos") from exc
        return RedirectResponse(url, status_code=302, headers={"Cache-Control": f"public, max-age=0, s-maxage={SIGNED_FOR_S}"})

    @app.get("/api/meta")
    def meta(_: User = Depends(current_user)) -> dict:
        return {"rule_types": list(EVENT_TYPES), "alarm_types": list(hpp.VIDEO_EVENT_TYPES), "severity": SEVERITY,
                "labels": list(LABELS), "gesture_types": list(ACTIVE_GESTURES),
                "zone_types": ["shelf", "checkout", "exit", "restricted"], "roles": list(ROLES)}

    # ------------------------------------------------------------ clientes y usuarios
    @app.get("/api/clients")
    def list_clients(user: User = Depends(current_user), s=Depends(db)) -> list[dict]:
        q = s.query(Client).order_by(Client.name)
        if user.role == "cliente":
            q = q.filter(Client.id == user.client_id)
            return [client_dict(c) for c in q.all()]
        if user.role in ("vendedor", "revisor"):  # nombre, planes y horario; sin contactos, avisos ni conexión
            keep = ("id", "name", "timezone", "plans", "hours", "zone_limits", "created_at")
            return [{k: v for k, v in client_dict(c).items() if k in keep} for c in q.all()]
        web = {}
        for u in s.query(User).filter_by(role="cliente").order_by(User.id.desc()):
            web[u.client_id] = u.username  # el primero creado queda último y gana
        return [{**client_dict(c), "web_username": web.get(c.id), **client_hc(c)} for c in q.all()]

    def client_web_user(s, cid: int) -> User | None:
        return s.query(User).filter_by(client_id=cid, role="cliente").order_by(User.id).first()

    def client_out(s, c: Client) -> dict:
        u = client_web_user(s, c.id)
        return {**client_dict(c), "web_username": u.username if u else None, **client_hc(c)}

    def client_hc(c: Client) -> dict:
        """Cómo se conectan sus cámaras, para el personal: Hik-Connect o IP y puertos (el SecretKey y la clave del
        grabador nunca salen del servidor)."""
        return {"hc_app_key": c.hc_app_key, "hc_api_url": c.hc_api_url, "hc_has_secret": bool(c.hc_secret_enc),
                "hc_has_code": bool(c.hc_code_enc),
                "cam_access": c.cam_access or ("hikconnect" if c.hc_app_key else "ip" if c.ip_host else None),
                "ip_host": c.ip_host, "ip_rtsp_port": c.ip_rtsp_port, "ip_http_port": c.ip_http_port,
                "ip_username": c.ip_username, "ip_has_password": bool(c.ip_password_enc)}

    IP_BRANDS = ("ip", "hikvision", "dahua")

    def set_client_ip(s, c: Client, body: ClientIn) -> int:
        """Cómo se conectan sus cámaras y, con «ip», los datos del grabador. Si cambian (otro puerto, otra clave…),
        las cámaras que estaban cargadas con los de antes (mismo grabador) pasan a los nuevos. Devuelve cuántas."""
        sent = body.model_fields_set
        if "cam_access" in sent and body.cam_access:
            c.cam_access = body.cam_access
        old = {"host": c.ip_host, "rtsp": c.ip_rtsp_port, "http": c.ip_http_port, "user": c.ip_username,
               "pwd": c.ip_password_enc}
        if "ip_host" in sent:
            c.ip_host = (body.ip_host or "").strip() or None
        if "ip_rtsp_port" in sent:
            c.ip_rtsp_port = body.ip_rtsp_port
        if "ip_http_port" in sent:
            c.ip_http_port = body.ip_http_port
        if "ip_username" in sent:
            c.ip_username = (body.ip_username or "").strip() or None
        if "ip_password" in sent and body.ip_password:
            c.ip_password_enc = box.encrypt(body.ip_password)
        new = {"host": c.ip_host, "rtsp": c.ip_rtsp_port, "http": c.ip_http_port, "user": c.ip_username,
               "pwd": c.ip_password_enc}
        if not c.id or not old["host"] or new == old:
            return 0
        cams = s.query(Camera).filter(Camera.client_id == c.id, Camera.brand.in_(IP_BRANDS),
                                      Camera.host == old["host"]).all()
        for cam in cams:  # solo lo que cambió: lo que se tocó a mano en una cámara (otro canal, etc.) queda
            if new["host"] and new["host"] != old["host"]:
                cam.host = new["host"]
            if new["rtsp"] != old["rtsp"]:
                cam.rtsp_port = new["rtsp"] or 554
            if new["http"] != old["http"]:
                cam.http_port = new["http"] or 80
            if new["user"] and new["user"] != old["user"]:
                cam.username = new["user"]
            if new["pwd"] and new["pwd"] != old["pwd"]:
                cam.password_enc = new["pwd"]
        return len(cams)

    def set_client_hours(c: Client, body: ClientIn) -> None:
        if "hours" not in body.model_fields_set:
            return
        try:
            c.hours = normalize_hours(body.hours)
        except ValueError as exc:
            raise HTTPException(422, f"Horario: {exc}") from exc

    def set_client_hc(c: Client, body: ClientIn) -> None:
        sent = body.model_fields_set
        if "hc_app_key" in sent:
            c.hc_app_key = (body.hc_app_key or "").strip() or None
            if not c.hc_app_key:
                c.hc_secret_enc = None
        if "hc_secret" in sent and (body.hc_secret or "").strip():
            c.hc_secret_enc = box.encrypt(body.hc_secret.strip())
        if "hc_api_url" in sent:
            try:
                c.hc_api_url = hikconnect.normalize_url(body.hc_api_url)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        code = (body.hc_code or "").strip() if "hc_code" in sent else ""
        if code == "-":
            c.hc_code_enc = None
        elif code:
            c.hc_code_enc = box.encrypt(code)

    def hc_client(c: Client) -> hikconnect.HikConnect:
        if not c.hc_app_key or not c.hc_secret_enc:
            raise HTTPException(422, f"El cliente «{c.name}» no tiene cargada la clave de la API de Hik-Connect")
        return hikconnect.HikConnect(c.hc_app_key, box.decrypt(c.hc_secret_enc), c.hc_api_url)

    def set_client_web_user(s, c: Client, body: ClientIn) -> None:
        """Crea o actualiza el usuario con el que el cliente entra a la web (rol cliente)."""
        username = (body.web_username or "").strip()
        password = body.web_password or ""
        if not username:
            if password:
                raise HTTPException(422, "Falta el usuario para la web")
            return
        if len(username) < 3:
            raise HTTPException(422, "El usuario para la web necesita al menos 3 letras")
        if password and len(password) < 8:
            raise HTTPException(422, "La clave para la web necesita al menos 8 caracteres")
        strong_password(password, username)
        u = client_web_user(s, c.id) if c.id else None
        other = s.query(User).filter(User.username == username)
        if u:
            other = other.filter(User.id != u.id)
        if other.first():
            raise HTTPException(409, f"El usuario «{username}» ya existe: elegí otro")
        if u is None:
            if not password:
                raise HTTPException(422, "Falta la clave para la web (mínimo 8 caracteres)")
            s.add(User(username=username, password_hash=hash_password(password), role="cliente", client_id=c.id,
                       active=True))
            return
        u.username = username
        if password:
            u.password_hash = hash_password(password)
            s.query(SessionToken).filter_by(user_id=u.id).delete()

    def check_client_plans(body: ClientIn, before: Client | None = None) -> None:
        if not body.plans:  # sin planes la cámara no sabría qué medir (y cada lado lo leía distinto)
            raise HTTPException(422, "Elegí al menos un plan para el cliente")
        body.webhook_url = (body.webhook_url or "").strip() or None
        if body.webhook_url and (before is None or body.webhook_url != before.webhook_url):
            # el servidor le manda ahí el link del clip: solo https y a internet (no a una red interna de la nube)
            if why := probe.public_https_url(body.webhook_url):
                raise HTTPException(422, f"Webhook: {why}")

    @app.post("/api/clients", status_code=201)
    def create_client(body: ClientIn, _: User = Depends(staff), s=Depends(db)) -> dict:
        check_client_plans(body)
        if s.query(Client).filter_by(name=body.name).first():
            raise HTTPException(409, "Ya existe un cliente con ese nombre")
        c = Client(**body.client_fields())
        c.analysis_location = body.analysis_location or "general"
        set_client_hours(c, body)
        set_client_hc(c, body)
        set_client_ip(s, c, body)
        s.add(c)
        s.flush()
        set_client_web_user(s, c, body)  # si falla, no queda el cliente a medias
        bump_rev(s)  # las apps de los demás usuarios lo ven enseguida
        s.commit()
        return client_out(s, c)

    @app.put("/api/clients/{cid}")
    def update_client(cid: int, body: ClientIn, _: User = Depends(staff), s=Depends(db)) -> dict:
        c = get_or_404(s, Client, cid, "Cliente")
        check_client_plans(body, c)
        other = s.query(Client).filter(Client.name == body.name, Client.id != cid).first()
        if other:
            raise HTTPException(409, "Ya existe un cliente con ese nombre")
        before = locations(s)
        plans_before = plans_of(c)
        for k, v in body.client_fields().items():
            setattr(c, k, v)
        if body.known_plans is None and not set(plans_before) & set(OLD_APP_PLANS):
            # una app 1.39 no muestra ninguno de los planes de este cliente (solo «empleados») y obliga a tildar uno
            # para guardar: lo tildado no vale (le prendería hurto o comercio a un cliente que no los compró)
            c.plans = plans_before
        else:
            c.plans = ordered_plans(keep_unknown_plans(body.plans, plans_before, body.known_plans))
        if body.analysis_location is not None:
            c.analysis_location = body.analysis_location
        set_client_hours(c, body)
        set_client_hc(c, body)
        moved = set_client_ip(s, c, body)
        set_client_web_user(s, c, body)
        s.flush()
        sync_locations(s, before)
        bump_rev(s)  # horario y planes cambian qué hacen sus cámaras
        s.commit()
        rebalance(s, force=True)
        return {**client_out(s, c), "cameras_updated": moved}

    @app.put("/api/clients/{cid}/hikconnect")
    def set_client_hikconnect(cid: int, body: HikConnectKeyIn, _: User = Depends(staff), s=Depends(db)) -> dict:
        """Solo la clave de Hik-Connect del cliente (la app la carga desde el formulario de la cámara: en el del cliente
        no va nada de cámaras). No toca el resto del cliente."""
        c = get_or_404(s, Client, cid, "Cliente")
        c.hc_app_key = body.hc_app_key.strip()
        if (body.hc_secret or "").strip():
            c.hc_secret_enc = box.encrypt(body.hc_secret.strip())
        elif not c.hc_secret_enc:
            raise HTTPException(422, "Falta el SecretKey de Hik-Connect")
        try:
            c.hc_api_url = hikconnect.normalize_url(body.hc_api_url)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        bump_rev(s)
        s.commit()
        return client_out(s, c)

    @app.put("/api/clients/{cid}/report-skip")
    def set_report_skip(cid: int, body: ReportSkipIn, _: User = Depends(admin_only), s=Depends(db)) -> dict:
        """Avisos de la revisión del reporte que en este cliente no aplican («este local no tiene tienda»): dejan de
        frenar el reporte. Solo los que se pueden saltear (`calidad.SKIPPABLE`); la lista entera cada vez."""
        from core.calidad import SKIPPABLE
        c = get_or_404(s, Client, cid, "Cliente")
        bad = [code for code in body.codes if code not in SKIPPABLE]
        if bad:
            raise HTTPException(422, "Eso no se puede saltear: " + ", ".join(bad[:5]))
        c.report_skip = sorted(set(body.codes)) or None
        s.commit()
        return {"ok": True, "report_skip": list(c.report_skip or [])}

    @app.get("/api/clients/{cid}/report-check")
    def client_report_check(cid: int, days: int = Query(7, ge=1, le=90), user: User = Depends(current_user),
                            s=Depends(db)) -> dict:
        """Lo que falta configurar o arreglar antes de mandarle un reporte a este cliente (para el equipo: el cliente
        no lo ve). `days`: el período en que se mira qué cámaras mandaron datos."""
        if user.role == "cliente":
            raise HTTPException(403, "Solo para el equipo")
        client = get_or_404(s, Client, cid, "Cliente")
        today = datetime.now(ZoneInfo(client.timezone)).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
        m = metrics_summary(s, client, today - timedelta(days=days - 1), today)
        return {"client_id": client.id, "client_name": client.name, **m["check"], "station": m["station"]}

    @app.put("/api/clients/{cid}/zone-limits")
    def set_zone_limits(cid: int, body: ZoneLimitsIn, _: User = Depends(staff), s=Depends(db)) -> dict:
        """«Demora estándar» por sector (segundos): si el tiempo promedio en una zona la supera, el Resumen del cliente
        y el PDF marcan «demora en <zona>». Es solo para mostrar (no lo usa el agente ni cambia el análisis).
        {nombre: segundos}; un valor 0 o ausente saca el umbral de esa zona."""
        clean: dict[str, float] = {}
        for name, secs in (body.limits or {}).items():
            name = str(name).strip()[:120]
            try:
                secs = float(secs)
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, f"«{name}»: la demora va en segundos (un número)") from exc
            if not math.isfinite(secs):  # (NaN o infinito: no se pueden guardar ni comparar)
                raise HTTPException(422, f"«{name}»: la demora va en segundos (un número)")
            if not name or secs <= 0:
                continue
            if secs > 86400:
                raise HTTPException(422, f"«{name}»: la demora no puede pasar de 24 horas")
            clean[name] = round(secs, 1)
        if len(clean) > 200:
            raise HTTPException(422, "Demasiados sectores con demora (máximo 200)")
        c = get_or_404(s, Client, cid, "Cliente")
        c.zone_limits = clean or None
        s.commit()
        return client_out(s, c)

    @app.delete("/api/clients/{cid}", status_code=204)
    def delete_client(cid: int, _: User = Depends(admin_only), s=Depends(db)) -> None:
        """Borra el cliente con todo lo suyo: cámaras, alertas y clips, alarmas, métricas, videos, avisos,
        modelos, clips de «Entrenar IA hurtos» y los usuarios de rol cliente. No se puede deshacer."""
        c = get_or_404(s, Client, cid, "Cliente")
        files: list[str] = []
        cam_ids = [x.id for x in s.query(Camera).filter_by(client_id=cid)]
        s.query(ClientReport).filter_by(client_id=cid).delete(synchronize_session=False)
        for e in s.query(Event).filter_by(client_id=cid):
            files += event_files(e)
        s.query(Event).filter_by(client_id=cid).delete(synchronize_session=False)
        s.query(Alarm).filter_by(client_id=cid).delete(synchronize_session=False)
        s.query(CameraMetric).filter_by(client_id=cid).delete(synchronize_session=False)
        imps = s.query(VideoImport).filter_by(client_id=cid).all()
        if imps:
            s.query(Incident).filter(Incident.import_id.in_([i.id for i in imps])).delete(synchronize_session=False)
            files += [i.storage_path for i in imps if i.storage_path]
            s.query(VideoImport).filter_by(client_id=cid).delete(synchronize_session=False)
        s.query(FilterModel).filter_by(client_id=cid).delete(synchronize_session=False)
        s.query(TheftModel).filter_by(client_id=cid).delete(synchronize_session=False)
        for dp, vp in s.query(TrainingClip.data_path, TrainingClip.video_path).filter(TrainingClip.client_id == cid):
            files += [p for p in (dp, vp) if p]
        s.query(TrainingClip).filter_by(client_id=cid).delete(synchronize_session=False)
        # los objetos de «Entrenar objetos» de este cliente (sus fotos son de sus cámaras); los de todos quedan, sin las
        # fotos de sus cámaras
        obj_ids = [m for (m,) in s.query(ObjectModel.id).filter(ObjectModel.client_id == cid)]
        cam_q = s.query(ObjectImage).filter(or_(ObjectImage.model_id.in_(obj_ids),
                                                ObjectImage.camera_id.in_(cam_ids)))
        files += [i.path for i in cam_q]
        cam_q.delete(synchronize_session=False)
        if obj_ids:
            for v in s.query(ObjectVersion).filter(ObjectVersion.model_id.in_(obj_ids)):
                files += [p for p in (v.onnx_path, v.pt_path) if p]
            files += [j.storage_path for j in s.query(ObjectJob).filter(ObjectJob.model_id.in_(obj_ids))
                      if j.storage_path]
            for tbl in (ObjectJob, ObjectVersion):
                s.query(tbl).filter(tbl.model_id.in_(obj_ids)).delete(synchronize_session=False)
            s.query(ObjectModel).filter(ObjectModel.id.in_(obj_ids)).delete(synchronize_session=False)
        for j in s.query(ObjectJob).filter(ObjectJob.camera_id.in_(cam_ids)):
            if j.status in ("subiendo", "en_cola", "procesando"):  # (un video suyo para un objeto de todos: no)
                j.status, j.message, j.finished_at = "cancelado", "Se borró el cliente", utcnow()
            if j.storage_path and j.status != "listo":
                files.append(j.storage_path)
                j.storage_path = None
            j.camera_id = None
        for cam in s.query(Camera).filter_by(client_id=cid):
            files += camera_files(cam)
        s.query(Camera).filter_by(client_id=cid).delete(synchronize_session=False)
        users = [u.id for u in s.query(User).filter_by(client_id=cid)]
        if users:
            s.query(SessionToken).filter(SessionToken.user_id.in_(users)).delete(synchronize_session=False)
            s.query(User).filter(User.id.in_(users)).delete(synchronize_session=False)
        for a in s.query(Agent).filter_by(client_id=cid):  # agentes "de local" de ese cliente
            s.delete(a)
        s.delete(c)
        bump_rev(s)
        s.commit()
        try:
            storage.remove(files)
        except StorageError:
            log.warning("No se pudieron borrar %d archivos del cliente %s", len(files), cid)
        log.info("Cliente %s borrado (%d cámaras)", cid, len(cam_ids))

    @app.get("/api/users")
    def list_users(_: User = Depends(admin_only), s=Depends(db)) -> list[dict]:
        cams: dict[int, list[int]] = {}
        for cid, uid in s.query(Camera.id, Camera.operator_id).filter(Camera.operator_id.is_not(None)):
            cams.setdefault(uid, []).append(cid)
        return [{**user_dict(u), "camera_ids": cams.get(u.id, [])} for u in s.query(User).order_by(User.username).all()]

    @app.put("/api/users/{uid}/cameras")
    def set_user_cameras(uid: int, body: UserCamerasIn, _: User = Depends(admin_only), s=Depends(db)) -> dict:
        """Las cámaras que revisa un administrador o empleado (en modo «pcs», además, las analiza su PC).
        Una cámara la revisa un solo usuario."""
        u = get_or_404(s, User, uid, "Usuario")
        if u.role not in ("admin", "entrenador"):
            raise HTTPException(422, "Las cámaras se asignan a administradores o empleados")
        a = user_agent(s, u)
        want = set(body.camera_ids)
        locs = locations(s)
        for c in s.query(Camera).filter(or_(Camera.id.in_(want), Camera.operator_id == u.id)):
            mine = c.id in want
            c.operator_id = u.id if mine else None
            if locs.get(c.id) == "pcs":
                c.agent_id = a.id if mine else (None if c.agent_id == a.id else c.agent_id)
        bump_rev(s)
        s.commit()
        return {"user_id": u.id, "camera_ids": assigned_camera_ids(s, u)}

    @app.post("/api/users", status_code=201)
    def create_user(body: UserIn, _: User = Depends(admin_only), s=Depends(db)) -> dict:
        if not body.password:
            raise HTTPException(422, "La clave es obligatoria (mínimo 8 caracteres)")
        if body.role == "cliente" and not body.client_id:
            raise HTTPException(422, "Un usuario de cliente necesita client_id")
        if s.query(User).filter_by(username=body.username).first():
            raise HTTPException(409, "Ese usuario ya existe")
        strong_password(body.password, body.username)
        u = User(username=body.username, password_hash=hash_password(body.password), role=body.role,
                 client_id=body.client_id if body.role == "cliente" else None, active=body.active)
        s.add(u)
        s.commit()
        return user_dict(u)

    @app.delete("/api/users/{uid}", status_code=204)
    def delete_user(uid: int, me_: User = Depends(admin_only), s=Depends(db)) -> None:
        """Borra un usuario. Lo que hizo (etiquetas, avisos, videos subidos) queda, sin su nombre; su PC se borra
        y las cámaras que tenía abiertas quedan cerradas. No se puede borrar el propio usuario ni el último admin."""
        u = get_or_404(s, User, uid, "Usuario")
        if u.id == me_.id:
            raise HTTPException(409, "No podés borrar tu propio usuario")
        if u.role == "admin" and not s.query(User).filter(User.role == "admin", User.active.is_(True),
                                                          User.id != u.id).first():
            raise HTTPException(409, "Es el único administrador activo: creá otro antes de borrarlo")
        pcs = [a for (a,) in s.query(Agent.id).filter(Agent.user_id == uid)]
        if pcs:
            s.query(Camera).filter(Camera.agent_id.in_(pcs)).update({"agent_id": None}, synchronize_session=False)
            s.query(VideoImport).filter(VideoImport.claimed_by.in_(pcs)).update({"claimed_by": None},
                                                                              synchronize_session=False)
            s.query(Alarm).filter(Alarm.claimed_by.in_(pcs)).update({"claimed_by": None}, synchronize_session=False)
            s.query(ObjectJob).filter(ObjectJob.claimed_by.in_(pcs)).update({"claimed_by": None},
                                                                           synchronize_session=False)
            s.query(Agent).filter(Agent.id.in_(pcs)).delete(synchronize_session=False)
        s.query(Camera).filter(Camera.operator_id == uid).update({"operator_id": None}, synchronize_session=False)
        s.query(VideoImport).filter(VideoImport.created_by == uid).update({"created_by": None}, synchronize_session=False)
        s.query(Event).filter(Event.labeled_by == uid).update({"labeled_by": None}, synchronize_session=False)
        s.query(ClientReport).filter(ClientReport.sent_by == uid).update({"sent_by": None}, synchronize_session=False)
        s.query(FilterModel).filter(FilterModel.created_by == uid).update({"created_by": None},
                                                                          synchronize_session=False)
        s.query(TrainingClip).filter(TrainingClip.created_by == uid).update({"created_by": None},
                                                                            synchronize_session=False)
        for tbl in (ObjectModel, ObjectImage, ObjectJob, ObjectVersion):
            s.query(tbl).filter(tbl.created_by == uid).update({"created_by": None}, synchronize_session=False)
        s.query(ObjectImage).filter(ObjectImage.labeled_by == uid).update({"labeled_by": None},
                                                                          synchronize_session=False)
        s.query(TheftModel).filter(TheftModel.created_by == uid).update({"created_by": None},
                                                                        synchronize_session=False)
        s.query(SessionToken).filter(SessionToken.user_id == uid).delete(synchronize_session=False)
        name = u.username
        s.delete(u)
        bump_rev(s)
        s.commit()
        log.info("Usuario %s borrado por %s", name, me_.username)

    @app.put("/api/users/{uid}")
    def update_user(uid: int, body: UserIn, me_: User = Depends(admin_only), s=Depends(db)) -> dict:
        u = get_or_404(s, User, uid, "Usuario")
        if u.role in ("vendedor", "revisor") and body.role != u.role and u.role not in (body.known_roles or []):
            body.role, body.client_id = u.role, None  # una app vieja (no conoce el rol): no se lo cambia
        if u.id == me_.id and (body.role != "admin" or not body.active):
            raise HTTPException(422, "No podés quitarte el rol de administrador ni desactivarte")
        if body.role == "cliente" and not body.client_id:
            raise HTTPException(422, "Un usuario de cliente necesita client_id")
        other = s.query(User).filter(User.username == body.username, User.id != uid).first()
        if other:
            raise HTTPException(409, "Ese usuario ya existe")
        demoted = u.role != body.role or u.client_id != (body.client_id if body.role == "cliente" else None)
        u.username, u.role, u.active = body.username, body.role, body.active
        u.client_id = body.client_id if body.role == "cliente" else None
        if body.password:
            strong_password(body.password, body.username)
            u.password_hash = hash_password(body.password)
        if body.password or not body.active or demoted:
            # clave nueva, baja o cambio de rol: se cierran sus sesiones y su PC deja de servir (tiene que volver a
            # entrar; antes el token de la PC seguía bajando las claves de las cámaras)
            s.query(SessionToken).filter_by(user_id=u.id).delete()
            s.query(Agent).filter(Agent.user_id == u.id).update({"token_hash": token_hash(new_token())},
                                                                synchronize_session=False)
        if demoted and u.role in ("revisor", "vendedor"):  # su PC ya no analiza: suelta las cámaras que tuviera
            pcs = [a for (a,) in s.query(Agent.id).filter(Agent.user_id == u.id)]
            if pcs and s.query(Camera).filter(Camera.agent_id.in_(pcs)).update({"agent_id": None},
                                                                              synchronize_session=False):
                bump_rev(s)
        s.commit()
        return user_dict(u)

    # ------------------------------------------------------------ agentes
    @app.get("/api/agents")
    def list_agents(_: User = Depends(staff), s=Depends(db)) -> list[dict]:
        return [agent_dict(a) for a in s.query(Agent).order_by(Agent.id).all()]

    @app.post("/api/agents", status_code=201)
    def create_agent(body: AgentIn, _: User = Depends(admin_only), s=Depends(db)) -> dict:
        if body.client_id is not None:
            get_or_404(s, Client, body.client_id, "Cliente")
        token = new_token()
        a = Agent(client_id=body.client_id, name=body.name, token_hash=token_hash(token),
                  process_imports=body.process_imports)
        s.add(a)
        s.commit()
        return {**agent_dict(a), "token": token}

    @app.post("/api/agent/session")
    def agent_session(body: AgentSessionIn | None = None, user: User = Depends(app_users), s=Depends(db)) -> dict:
        """La app de escritorio, al entrar un administrador o empleado, pide el token de la PC de ese usuario:
        con él analiza y muestra las cámaras que el admin le asignó. Se genera uno nuevo cada vez (si el
        mismo usuario entra en otra PC, la anterior deja de analizar)."""
        if user.role == "revisor" and "revisor" not in ((body.known_roles if body else None) or []):
            # una app anterior no conoce el rol: le mostraría todas las pestañas, y todas darían error
            raise HTTPException(409, f"tu usuario (revisor de alertas) necesita la versión {REVIEWER_APP} de la app o "
                                     "una más nueva. Entrá a la web con este mismo usuario y descargala de ahí")
        u = s.get(User, user.id)
        a = user_agent(s, u)
        token = new_token()
        a.token_hash = token_hash(token)
        s.commit()
        return {**agent_dict(a), "token": token, "camera_ids": assigned_camera_ids(s, u),
                "analysis_mode": analysis_mode(s)}

    @app.post("/api/agent/login")
    def agent_login(body: AgentLoginIn, request: Request, s=Depends(db)) -> dict:
        """Vincula una PC central con usuario y clave de administrador (sin copiar tokens a mano).
        Si ya existe una PC central con ese nombre, se le genera un token nuevo (el anterior deja de
        servir); si no, se crea. Devuelve el token, que el programa guarda en agente.env."""
        ip = client_ip(request)
        check_throttle(s, "login", ip, body.username.strip())  # (el mismo freno que la entrada de la web y la app)
        u = s.query(User).filter_by(username=body.username.strip()).first()
        if not check_password(u, body.password):
            record_failure(s, "login", ip, body.username.strip())
            raise HTTPException(401, "Usuario o clave incorrectos")
        clear_failures(s, "login", ip, body.username.strip())
        if u.role != "admin":
            raise HTTPException(403, "Solo un administrador puede vincular una PC central")
        name = body.pc_name.strip()
        a = s.query(Agent).filter(Agent.client_id.is_(None), Agent.name == name).order_by(Agent.id).first()
        token = new_token()
        if a is None:
            a = Agent(client_id=None, name=name, token_hash=token_hash(token), process_imports=True)
            s.add(a)
        else:
            a.token_hash = token_hash(token)
        s.commit()
        log.info("PC central %r vinculada por %s", name, u.username)
        return {**agent_dict(a), "token": token}

    @app.post("/api/agent/enroll")
    def agent_enroll(body: EnrollIn, request: Request, s=Depends(db)) -> dict:
        """Una máquina de análisis se da de alta sola al arrancar, con la clave de máquinas. Si ya existía
        (mismo nombre), se le genera un token nuevo."""
        ip = client_ip(request)
        check_throttle(s, "enroll", ip, "")
        try:
            check_pool_key(s, body.key)
        except HTTPException:
            record_failure(s, "enroll", ip, "")
            raise
        name = body.name.strip()
        a = s.query(Agent).filter(Agent.kind == "servidor", Agent.name == name).order_by(Agent.id).first()
        token = new_token()
        if a is None:
            # tope de máquinas (las vistas en los últimos 3 días): con la clave de máquinas no se puede dar de alta un
            # sinfín de máquinas falsas
            seen = s.query(Agent).filter(Agent.kind == "servidor",
                                         Agent.last_seen >= utcnow() - timedelta(days=3)).count()
            if seen >= MAX_MACHINES:
                raise HTTPException(409, f"Ya hay {seen} máquinas de análisis (el tope es {MAX_MACHINES}, "
                                         "VIGIA_MAX_MAQUINAS en el servidor): borrá las que no se usan")
            a = Agent(client_id=None, name=name, kind="servidor", token_hash=token_hash(token),
                      process_imports=body.process_imports)
            s.add(a)
        else:
            a.token_hash = token_hash(token)
        a.instance_id = body.instance_id or a.instance_id
        a.capacity = body.capacity or a.capacity
        a.draining = False
        a.last_seen = utcnow()
        s.commit()
        log.info("Máquina de análisis %r dada de alta (instancia %s)", name, a.instance_id)
        rebalance(s, force=True)  # que reciba cámaras ya, en su primer pedido de configuración
        return {**agent_dict(a), "token": token}

    @app.post("/api/agent/leaving")
    def agent_leaving(body: dict, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        """Una máquina de análisis avisa que la nube se la lleva (Spot reclamada, o el grupo de Auto Scaling la
        termina): sus cámaras pasan ya a las otras máquinas y el plan deja de contarla, así el encendedor pide otra."""
        a = s.get(Agent, ag.id)
        if (a.kind or "pc") != "servidor":
            raise HTTPException(422, "Solo las máquinas de análisis avisan que se van")
        a.draining = True
        a.last_status = {**(a.last_status or {}), "leaving": iso(utcnow()),
                         "leaving_reason": str(body.get("reason") or "")[:200]}
        s.commit()
        log.warning("Máquina %r se va: %s", a.name, a.last_status["leaving_reason"] or "sin motivo")
        rebalance(s, force=True)
        left = s.query(Camera).filter(Camera.agent_id == a.id).count()
        return {"ok": True, "cameras_left": left}

    @app.get("/api/agent/scale")
    def agent_scale(request: Request, x_pool_key: str = Header(..., max_length=200), s=Depends(db)) -> dict:
        """El encendedor (agent/escalador.py) pregunta cuántas máquinas tienen que estar prendidas y cuáles se
        pueden apagar. Marca para vaciar las que sobran; se apagan cuando ya no tienen cámaras."""
        ip = client_ip(request)
        check_throttle(s, "enroll", ip, "")
        try:
            check_pool_key(s, x_pool_key)
        except HTTPException:
            record_failure(s, "enroll", ip, "")
            raise
        rebalance(s)
        out = analysis_overview(s, apply_draining=True)
        rebalance(s, force=True)  # sacarle ya las cámaras a las que se están vaciando
        return out

    @app.get("/api/analysis")
    def get_analysis(_: User = Depends(admin_only), s=Depends(db)) -> dict:
        return analysis_overview(s)

    @app.put("/api/analysis")
    def put_analysis(body: AnalysisSettingsIn, _: User = Depends(admin_only), s=Depends(db)) -> dict:
        if body.capacity is not None:
            set_setting(s, "pool_capacity", body.capacity)
        if body.recommended is not None:
            set_setting(s, "machine_recommended", body.recommended if body.recommended > 0 else "")
        if body.spare is not None:
            set_setting(s, "pool_spare", body.spare)
        if body.mode is not None and body.mode != analysis_mode(s):
            before = locations(s)
            set_setting(s, "analysis_mode", body.mode)
            s.flush()
            n = sync_locations(s, before)
            log.info("Ajuste general: las cámaras se analizan en %s (%d cambian)", body.mode, n)
        s.commit()
        rebalance(s, force=True)
        return analysis_overview(s)

    @app.post("/api/analysis/pool-key")
    def new_pool_key(_: User = Depends(admin_only), s=Depends(db)) -> dict:
        """Clave para dar de alta máquinas de análisis (va en el archivo de configuración de cada máquina).
        Se muestra una sola vez; crear otra invalida la anterior para máquinas nuevas (las ya dadas de alta
        siguen con su token)."""
        key = "vgm_" + new_token()
        set_setting(s, "pool_key_hash", token_hash(key))
        s.commit()
        return {"key": key}

    # ------------------------------------------------------------ máquinas virtuales (server/nube.py)
    def cloud_client(s) -> nube.GoogleCloud | None:
        enc = setting(s, "gcp_key_enc")
        if not enc:
            return None
        return nube.GoogleCloud(json.loads(box.decrypt(enc)))

    def cloud_view(s) -> dict:
        """Las máquinas virtuales de Google Cloud con su estado, y lo que dice el sistema de cada una (si está en
        línea y qué analiza). Sin clave: solo lo del sistema."""
        overview = analysis_overview(s)
        out = {"provider": "google", "connected": False, "account": None, "project": None, "error": None,
               "instances": [], "machines": overview["machines"], "analysis": overview}
        try:
            gc = cloud_client(s)
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            out["error"] = f"La clave guardada no se puede leer ({exc}): conectá Google Cloud de nuevo."
            return out
        s.commit()  # no dejar la lectura abierta mientras se espera a Google
        if gc is None:
            return out
        out.update(connected=True, account=gc.account, project=gc.project)
        try:
            out["instances"] = gc.instances()
        except nube.CloudError as exc:
            out["error"] = str(exc)
        return out

    @app.get("/api/cloud")
    def get_cloud(_: User = Depends(admin_only), s=Depends(db)) -> dict:
        return cloud_view(s)

    @app.put("/api/cloud/credentials")
    def put_cloud_credentials(body: CloudKeyIn, me_: User = Depends(admin_only), s=Depends(db)) -> dict:
        """Conectar Google Cloud con la clave (.json) de una cuenta de servicio. Se prueba antes de guardarla y se
        guarda cifrada; nunca se devuelve."""
        try:
            key = nube.parse_key(body.key)
            nube.GoogleCloud(key, fresh=True).instances()  # con un token nuevo: se prueba ESTA clave
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except nube.CloudError as exc:
            raise HTTPException(422, str(exc)) from exc
        set_setting(s, "gcp_key_enc", box.encrypt(json.dumps(key)))
        s.commit()
        log.info("%s conectó Google Cloud (proyecto %s, cuenta %s)", me_.username, key["project_id"],
                 key["client_email"])
        return cloud_view(s)

    @app.delete("/api/cloud/credentials")
    def delete_cloud_credentials(me_: User = Depends(admin_only), s=Depends(db)) -> dict:
        try:
            gc = cloud_client(s)
            if gc is not None:
                nube.forget(gc.key)  # el token de esta instancia del servidor, también
        except (ValueError, RuntimeError, KeyError, TypeError):
            pass
        set_setting(s, "gcp_key_enc", "")
        s.commit()
        log.info("%s desconectó Google Cloud", me_.username)
        return cloud_view(s)

    @app.post("/api/cloud/action")
    def cloud_action(body: CloudActionIn, me_: User = Depends(admin_only), s=Depends(db)) -> dict:
        """Prender, apagar o reiniciar una máquina virtual. Google lo hace en segundo plano (tarda de segundos a un
        par de minutos)."""
        try:
            gc = cloud_client(s)
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            raise HTTPException(409, "La clave guardada de Google Cloud no se puede leer: conectala de nuevo.") from exc
        if gc is None:
            raise HTTPException(409, "Primero conectá Google Cloud (Máquinas → «Conectar Google Cloud…»).")
        try:
            res = gc.action(body.zone, body.name, body.action)
        except nube.CloudError as exc:
            raise HTTPException(exc.status if 400 <= exc.status < 600 else 502, str(exc)) from exc
        log.info("%s pidió %s de la máquina %s (%s)", me_.username, body.action, body.name, body.zone)
        return {"ok": True, **res}

    @app.post("/api/agents/{aid}/token")
    def rotate_agent_token(aid: int, _: User = Depends(admin_only), s=Depends(db)) -> dict:
        a = get_or_404(s, Agent, aid, "Agente")
        token = new_token()
        a.token_hash = token_hash(token)
        s.commit()
        return {**agent_dict(a), "token": token}

    @app.delete("/api/agents/{aid}", status_code=204)
    def delete_agent(aid: int, _: User = Depends(admin_only), s=Depends(db)) -> None:
        a = get_or_404(s, Agent, aid, "Agente")
        s.query(Camera).filter_by(agent_id=aid).update({"agent_id": None})
        s.query(VideoImport).filter_by(claimed_by=aid).update({"claimed_by": None})
        s.query(ObjectJob).filter_by(claimed_by=aid).update({"claimed_by": None})
        s.delete(a)
        bump_rev(s)
        s.commit()
        rebalance(s, force=True)

    # ------------------------------------------------------------ cámaras
    STATUS_KEY = re.compile(r"^[a-z_]{1,40}$")
    # en el `cpu` de cada proceso, lo que es de la máquina entera (agent/consumo.py): al juntar sus procesos no se suma
    MACHINE_WIDE = ("cores", "load", "wait_pct", "gpu", "gpu_gb")

    def finite(v) -> float | None:
        """Un número de verdad (no texto, no infinito ni NaN), o None."""
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        return float(v) if math.isfinite(v) else None

    def short_text(v, n: int) -> str | None:
        return str(v)[:n] if isinstance(v, (str, int, float)) and not isinstance(v, bool) and str(v) else None

    def num_list(v, n: int) -> list[float] | None:
        """Una lista de `n` números (un recuadro, un tamaño de imagen), o None."""
        if not isinstance(v, (list, tuple)) or len(v) != n:
            return None
        out = [finite(x) for x in v]
        return None if any(x is None for x in out) else out

    feature_names: list[frozenset] = []  # las medidas que se guardan de cada alerta (se arma al usarla)

    def event_features() -> frozenset:
        """Las del filtro (core/scorer.py) y, en las alertas de la IA de movimientos, sus rasgos y su puntaje."""
        if not feature_names:
            names = set(FEATURE_NAMES) | {"ia_score"} | set(EXTRA_FEATURES)
            try:
                names |= set(ia_mod().FEATURE_NAMES)
            except ImportError:  # (sin la IA de hurtos se guardan las de siempre)
                log.exception("No se pudo cargar core.hurto_ia")
            feature_names.append(frozenset(names))
        return feature_names[0]

    def clean_features(v) -> dict[str, float]:
        if not isinstance(v, dict):
            return {}
        allowed = event_features()
        return {k: f for k, x in list(v.items())[:200] if k in allowed and (f := finite(x)) is not None}

    # cuántos datos por cámara se guardan del estado (15 dic: ya eran 29 con los del clip del grabador; el que sigue
    # habría dejado afuera a `last_frame_age_s`, que es lo último que manda la máquina)
    STATUS_KEYS_MAX = 48

    def clean_status(cs: dict) -> dict:
        """El estado de una cámara que manda una PC, con solo datos simples: números, sí/no, textos cortos y listas
        cortas de eso (claves en minúscula). Lo raro se descarta (no se guarda ni se muestra)."""
        def ok(v):
            return v is None or isinstance(v, (bool, int, float)) or (isinstance(v, str) and len(v) <= 300)
        out = {}
        for k, v in list(cs.items())[:STATUS_KEYS_MAX]:
            if not isinstance(k, str) or not STATUS_KEY.match(k):
                continue
            if ok(v):
                out[k] = v
            elif isinstance(v, list) and len(v) <= 20 and all(ok(x) for x in v):
                out[k] = v
            elif isinstance(v, str):
                out[k] = v[:300]
        if type(out.get("camera_id")) is not int:
            out.pop("camera_id", None)
        return out

    def agent_status_map(s) -> dict[int, dict]:
        out = {}
        for a in s.query(Agent).all():
            online = bool(a.last_seen and utcnow() - a.last_seen < timedelta(minutes=3))
            live = {x for x in ((a.last_status or {}).get("live") or []) if type(x) is int}
            for cs in (a.last_status or {}).get("cameras", []):
                cid = cs.get("camera_id") if isinstance(cs, dict) else None
                if type(cid) is not int:  # (un estado roto de una PC no puede tirar abajo la lista de cámaras)
                    continue
                out[cid] = {**cs, "agent_online": online, "live": cid in live}
            for cid in live:  # cámaras en modo alarmas no figuran en cameras[] pero sí pueden estar en vivo
                out.setdefault(cid, {"camera_id": cid, "state": "escuchando", "agent_online": online, "live": True})
        return out

    @app.get("/api/cameras")
    def list_cameras(client_id: int | None = None, user: User = Depends(current_user), s=Depends(db)) -> list[dict]:
        client_id = scope_client(user, client_id)
        q = s.query(Camera).order_by(Camera.client_id, Camera.name)
        if client_id is not None:
            q = q.filter(Camera.client_id == client_id)
        statuses, ops = agent_status_map(s), operator_map(s)
        return [camera_dict(c, user, statuses.get(c.id), ops) for c in q.all()]

    @app.get("/api/cameras/{cam_id}")
    def get_camera(cam_id: int, user: User = Depends(current_user), s=Depends(db)) -> dict:
        c = get_or_404(s, Camera, cam_id, "Cámara")
        scope_client(user, c.client_id)
        return camera_dict(c, user, agent_status_map(s).get(c.id), operator_map(s))

    @app.get("/api/cameras/{cam_id}/secret")
    def camera_secret(cam_id: int, request: Request, user: User = Depends(staff), s=Depends(db)) -> dict:
        """La clave del grabador y el link RTSP guardados de una cámara, para verlos en «Editar cámara» de la app
        (pedido del dueño, 16 nov: «dejá todo visible»). Solo el equipo; queda registrado quién los vio, desde qué IP y
        cuándo (como cuando su PC abre la cámara) y rige el mismo freno a quien pide las de muchas cámaras."""
        c = get_or_404(s, Camera, cam_id, "Cámara")
        log_credentials(s, user_agent(s, user), user, [c.id], "edit", request)
        return {"password": box.decrypt(c.password_enc) if c.password_enc else None,
                "source_url": box.decrypt(c.source_url_enc) if c.source_url_enc else None}

    def camera_fields(body: CameraIn) -> dict:
        # `detection` aparte: se valida y solo se toca si vino (la web no la manda; un setattr con None la borraría)
        f = body.model_dump(exclude={"password", "source_url", "operator_id", "client_password", "keep_source_url",
                                     "plans", "known_plans", "detection"})
        if "agent_id" not in body.model_fields_set:
            f.pop("agent_id")  # la asignación se hace por usuario (operator_id) y solo la toca el admin
        if f.get("off_hours") is None:
            f.pop("off_hours")  # una app vieja no lo manda: queda como estaba
        if f.get("analysis_location") is None:
            f.pop("analysis_location")
        return f

    def apply_operator(s, c: Camera, body: CameraIn, user: User) -> None:
        """Quién revisa la cámara. En modo «pcs» también la analiza su PC; en modo «servidores» la máquina
        que la analiza la elige el reparto (server/pool.py)."""
        if body.operator_id is None or user.role != "admin":
            return  # sin dato (o un empleado): la asignación queda como estaba
        pcs = camera_on_pcs(s, c)
        if body.operator_id == 0:
            c.operator_id = None
            if pcs:
                c.agent_id = None
            return
        op = get_or_404(s, User, body.operator_id, "Usuario")
        if op.role not in ("admin", "entrenador"):
            raise HTTPException(422, "Las cámaras se asignan a administradores o empleados")
        c.operator_id = op.id
        if pcs:
            c.agent_id = user_agent(s, op).id

    def client_password(s, body: CameraIn) -> str | None:
        """La clave del grabador guardada en el cliente (cifrada igual que la de las cámaras), si se pidió usarla."""
        if not body.client_password or body.brand == "hikconnect":
            return None
        cl = s.get(Client, body.client_id)
        return cl.ip_password_enc if cl else None

    def check_camera_body(s, body: CameraIn, existing: Camera | None = None) -> None:
        get_or_404(s, Client, body.client_id, "Cliente")
        if body.agent_id is not None:
            ag = get_or_404(s, Agent, body.agent_id, "Agente")
            if ag.client_id is not None and ag.client_id != body.client_id:
                raise HTTPException(422, "El agente pertenece a otro cliente")
        body.hpp_serial = (body.hpp_serial or "").strip().upper() or None
        if body.brand == "hikconnect" and body.hpp_serial:
            body.hpp_serial = hikconnect.short_serial(body.hpp_serial) or None
        body.hc_resource_id = (body.hc_resource_id or "").strip() or None
        if body.brand == "hikconnect":
            if not body.hpp_serial:
                raise HTTPException(422, "Por Hik-Connect hace falta el número de serie del grabador")
            if body.mode != "vivo":
                raise HTTPException(422, "Por Hik-Connect, por ahora, solo el modo En vivo 24 h")
            return
        kept = existing is not None and body.keep_source_url and bool(existing.source_url_enc)  # el link guardado
        if not body.host and not body.source_url and not kept:
            raise HTTPException(422, "Indicá la IP del NVR/cámara o una URL RTSP")
        if body.mode == "alarmas" and not body.hpp_serial:
            raise HTTPException(422, "En modo alarmas indicá el número de serie del DVR en Hik-Partner Pro")
        if body.mode in ("alarmas", "alarmas_equipo") and not body.alarm_cfg.event_types:
            raise HTTPException(422, "Elegí al menos un tipo de alarma")
        if body.mode == "alarmas" and body.brand not in ("hikvision", "ip"):
            raise HTTPException(422, "Las alarmas por Hik-Partner Pro son solo para Hikvision; "
                                     "usá «alarmas del propio grabador»")

    def check_not_repeated(s, body: CameraIn, exclude: int | None = None) -> None:
        """Por Hik-Connect, la misma cámara no se carga dos veces en un cliente (se repetía al elegir varias veces las
        mismas de la lista, y cada copia pedía su propia transmisión al grabador). La cámara elegida de la lista se
        reconoce por su id de Hik-Connect: el canal no alcanza, porque hasta el 6 nov la lista no leía el canal de las
        cámaras con nombre propio y la app las guardaba a todas como canal 1 (en Sanfer, «Camera 01» chocaba con la
        «Camera 03» ya cargada). Grabador y canal se comparan solo con las que no tienen id (cargadas a mano)."""
        if body.brand != "hikconnect":
            return
        q = s.query(Camera).filter(Camera.client_id == body.client_id, Camera.brand == "hikconnect")
        if exclude:
            q = q.filter(Camera.id != exclude)
        same_channel = (Camera.hpp_serial == body.hpp_serial) & (Camera.channel == body.channel)
        if body.hc_resource_id:
            dup = q.filter(or_(Camera.hc_resource_id == body.hc_resource_id,
                               Camera.hc_resource_id.is_(None) & same_channel)).first()
        else:
            dup = q.filter(same_channel).first()
        if dup:
            raise HTTPException(409, f"Esa cámara ya está cargada en este cliente: «{dup.name}»")

    @app.post("/api/cameras", status_code=201)
    def create_camera(body: CameraIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        check_camera_body(s, body)
        check_not_repeated(s, body)
        plans = clean_camera_plans(body.plans, s.get(Client, body.client_id))
        detection = detection_of(body.detection) if body.detection is not None else None  # sin dato: la de siempre
        c = Camera(**camera_fields(body), password_enc=box.encrypt(body.password) or client_password(s, body),
                   source_url_enc=box.encrypt(body.source_url), plans=plans, detection=detection)
        apply_operator(s, c, body, user)
        s.add(c)
        bump_rev(s)
        s.commit()
        rebalance(s, force=True)
        return camera_dict(c, user, ops=operator_map(s))

    @app.put("/api/cameras/{cam_id}")
    def update_camera(cam_id: int, body: CameraIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        c = get_or_404(s, Camera, cam_id, "Cámara")
        check_camera_body(s, body, existing=c)
        check_not_repeated(s, body, exclude=cam_id)
        detection = detection_of(body.detection) if body.detection is not None else None  # (422 antes de tocar nada)
        client = s.get(Client, body.client_id)
        if "plans" in body.model_fields_set:  # solo si vino: null = como el cliente (lo elegido no se recorta solo)
            sent = body.plans
            if client is not None and body.client_id == c.client_id:
                sent = keep_unknown_plans(sent, camera_plans(c, client), body.known_plans, plans_of(client))
            c.plans = clean_camera_plans(sent, client)
        elif body.client_id != c.client_id:  # pasó a otro cliente: lo elegido era para el otro, sigue al nuevo
            c.plans = None
        if body.client_id != c.client_id:  # sus clips de «Entrenar IA hurtos» pasan con ella
            s.query(TrainingClip).filter(TrainingClip.camera_id == c.id).update({"client_id": body.client_id},
                                                                                synchronize_session=False)
        if body.detection is not None:  # None = no cambia (la web y las apps viejas no la mandan)
            c.detection = detection
        before = locations(s)
        for k, v in camera_fields(body).items():
            setattr(c, k, v)
        s.flush()
        sync_locations(s, before)
        apply_operator(s, c, body, user)
        if body.password:
            c.password_enc = box.encrypt(body.password)
        elif body.client_password:
            c.password_enc = client_password(s, body) or c.password_enc
        if body.source_url:
            c.source_url_enc = box.encrypt(body.source_url)
        elif not body.keep_source_url:
            c.source_url_enc = None
        bump_rev(s)
        s.commit()
        rebalance(s, force=True)
        return camera_dict(c, user, ops=operator_map(s))

    @app.put("/api/cameras/{cam_id}/analysis")
    def update_analysis(cam_id: int, body: AnalysisIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        c = get_or_404(s, Camera, cam_id, "Cámara")
        # una app vieja todavía manda el tiempo de merodeo: se descarta
        # «wait» (medir la espera) se guarda solo si está prendido: una zona sin espera queda como siempre. En una zona de
        # personal o de surtidor no va: se saca sin dar error (una app 1.39 que le cambia el tipo a una zona que medía
        # espera no tiene esa casilla para destildarla)
        # «line» (la entrada marcada como línea), igual: solo si está prendido; y una línea no lleva el sentido de las
        # zonas de antes ni espera (una app vieja se los puede poner con «Aplicar a la elegida»)
        cfg = {"zones": [{k: v for k, v in z.model_dump(exclude_none=True).items()
                          if (k != "wait" or (v and z.type not in NO_WAIT_TYPES and not z.line))
                          and (k != "line" or v) and (k != "direction" or not z.line)}
                         for z in body.zones], "rules": clean_rules(body.rules)}
        try:
            parse_config(cfg)
            gestures = clean_gestures(body.gestures)
            detection = clean_detection(body.detection) if body.detection is not None else None
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        c.zones, c.rules = cfg["zones"], cfg["rules"]
        if gestures is not None:  # None = no cambia (la app vieja no los manda)
            c.gestures = gestures
        far_before = camera_detection(c).far
        if body.detection is not None:  # None = no cambia; la de siempre se guarda como NULL
            c.detection = detection
        bump_rev(s)
        s.commit()
        if camera_detection(c).far != far_before:
            rebalance(s, force=True)  # «Personas lejos» pesa 4 veces en las máquinas: repartir ya
        return camera_dict(c, user, ops=operator_map(s))

    def detection_of(d: Any) -> dict | None:
        """Lo que se guarda en `cameras.detection` (None = la de siempre), o 422 con el motivo en castellano."""
        try:
            return clean_detection(d)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    def clean_gestures(g: dict | None) -> dict | None:
        """Valida los gestos que llegan (ValueError con el motivo) y guarda solo las claves que vinieron, con los
        valores ya normalizados: lo que no se mandó sigue los valores por defecto de core/gestos.py."""
        if g is None:
            return None
        if not isinstance(g.get("enabled", []), (list, type(None))):
            raise ValueError("gestures.enabled: va una lista de gestos (" + ", ".join(ACTIVE_GESTURES) + ")")
        try:
            norm = GestureConfig.from_dict(g).to_dict()
        except (ValueError, TypeError) as exc:
            if str(exc).startswith("gestures"):
                raise
            raise ValueError("gestures: los tiempos van en segundos (números)") from exc
        return {k: norm[k] for k in norm if g.get(k) is not None}  # "enabled": null = los del tipo

    def remove_cameras(s, cams: list[Camera], with_alerts: bool) -> None:
        """Borra cámaras con sus métricas y alarmas. Si tienen alertas o videos subidos, solo con `with_alerts`
        (se borran también, con sus fotos, clips y avisos). No se puede deshacer."""
        ids = [c.id for c in cams]
        n_events = s.query(func.count(Event.id)).filter(Event.camera_id.in_(ids)).scalar() or 0
        imps = s.query(VideoImport).filter(VideoImport.camera_id.in_(ids)).all()
        if (n_events or imps) and not with_alerts:
            raise HTTPException(409, f"{'La cámara tiene' if len(ids) == 1 else 'Estas cámaras tienen'} {n_events} "
                                     f"alerta(s){f' y {len(imps)} video(s) subidos' if imps else ''}. Para borrar"
                                     f"{'la' if len(ids) == 1 else 'las'} hay que borrar eso también.")
        files: list[str] = []
        imp_ids = [i.id for i in imps]
        ev_ids = [eid for (eid,) in s.query(Event.id).filter(or_(Event.camera_id.in_(ids), Event.import_id.in_(imp_ids)))]
        if ev_ids:
            for e in s.query(Event).filter(Event.id.in_(ev_ids)):
                files += event_files(e)
            s.query(ClientReport).filter(ClientReport.event_id.in_(ev_ids)).delete(synchronize_session=False)
            s.query(Alarm).filter(Alarm.event_id.in_(ev_ids)).update({"event_id": None}, synchronize_session=False)
            s.query(Event).filter(Event.id.in_(ev_ids)).delete(synchronize_session=False)
        if imps:
            s.query(Incident).filter(Incident.import_id.in_(imp_ids)).delete(synchronize_session=False)
            files += [i.storage_path for i in imps if i.storage_path]
            s.query(VideoImport).filter(VideoImport.id.in_(imp_ids)).delete(synchronize_session=False)
        s.query(CameraMetric).filter(CameraMetric.camera_id.in_(ids)).delete(synchronize_session=False)
        s.query(Alarm).filter(Alarm.camera_id.in_(ids)).delete(synchronize_session=False)
        # los clips de «Entrenar IA hurtos» quedan, sin cámara (son datos para entrenar: el video está en la PC)
        s.query(TrainingClip).filter(TrainingClip.camera_id.in_(ids)).update({"camera_id": None},
                                                                             synchronize_session=False)
        for c in cams:
            files += camera_files(c)
            s.delete(c)
        bump_rev(s)
        s.commit()
        try:
            storage.remove(files)
        except StorageError:
            log.warning("No se pudieron borrar %d archivos de cámaras borradas", len(files))
        log.info("Cámaras borradas: %s (%d alertas)", ids, n_events)

    def fmt_load(x: float) -> str:
        return f"{x:.1f}".replace(".", ",").removesuffix(",0")

    def room_warning(s, new: list[Camera]) -> dict | None:
        """Cuánto quedan cargadas las máquinas al marcar cámaras para analizar (27 nov, el dueño: «no pongas límite;
        avisá con colores… si está en rojo mostrá un cartel»). Se marcan igual; si quedan al 85 % de lo recomendado o
        más, devuelve el aviso para la app: «alto» (naranja) o «pasada» (rojo), con qué hacer y las que ocupan lugar sin
        andar. None = no hace falta avisar (o no hay ninguna máquina en línea: empieza sola cuando se prenda una)."""
        room = pool_room(s)
        if not new or room["capacity"] <= 0:
            return None
        need = sum(room["weights"].get(c.id, 0.0) for c in new)
        used, rec = room["reserved"], room["capacity"]
        lvl = pool.level(used, rec)
        if need <= 1e-9 or lvl in ("", "ok"):  # (deshabilitada: no ocupa nada)
            return None
        which = "esta cámara" if len(new) == 1 else f"estas {len(new)} cámaras"
        pct = round(100 * used / rec)
        if lvl == "alto":
            msg = (f"Las máquinas de análisis quedan al {pct} % de lo recomendado ({fmt_load(used)} de "
                   f"{fmt_load(rec)}): andan bien, pero queda poco lugar.")
        else:
            msg = (f"Las máquinas de análisis quedan pasadas: se recomiendan hasta {fmt_load(rec)} y con {which} hay "
                   f"{fmt_load(used)} ocupado ({pct} %). "
                   + ("Quedó marcada" if len(new) == 1 else "Quedaron marcadas")
                   + " para analizar igual, pero con la máquina pasada todas las cámaras analizan menos cuadros por "
                     "segundo y se pueden perder alertas.\n\nPara que anden bien: dejá de analizar alguna cámara que no "
                     "haga falta, sacale los gestos a las que no los necesitan, o sumá o agrandá una máquina (pestaña "
                     "«Máquinas»).")
            statuses = agent_status_map(s)
            names = dict(s.query(Client.id, Client.name).all())
            now = utcnow()
            down = [c for c in room["cameras"] if c.id in room["held"] and c not in new
                    and (statuses.get(c.id) or {}).get("state") in ("sin_conexion", "reconectando", "error", "detenida")
                    and (image_age(c, now) or pool.ALIVE_S) > 3600]
            if down:
                down.sort(key=lambda c: -(image_age(c, now) or 0.0))
                msg += ("\n\nEstas ocupan lugar y ahora no andan: "
                        + "; ".join(f"«{names.get(c.client_id, '—')} · {c.name}» (sin imagen hace "
                                    + human_age(image_age(c, now) or 0.0) + f", ocupa {fmt_load(room['held'][c.id])})"
                                    for c in down[:8]) + ("…" if len(down) > 8 else "") + ".")
        return {"level": lvl, "used": round(used, 2), "recommended": round(rec, 2), "message": msg}

    def human_age(sec: float) -> str:
        sec = int(sec)
        if sec < 3600:
            return f"{max(1, sec // 60)} min"
        if sec < 86400:
            return f"{sec // 3600} h"
        return f"{sec // 86400} día" + ("s" if sec >= 2 * 86400 else "")

    def set_analyzed(s, cams: list[Camera], analyze: bool) -> dict | None:
        """Las marcadas van a las máquinas de análisis; las demás solo se miran en «En vivo» de la app. Devuelve el
        aviso si las máquinas quedan cargadas de más (`room_warning`): se marcan igual."""
        before = locations(s)
        for c in cams:
            c.analysis_location = "servidores" if analyze else "pcs"
        now = utcnow()
        new = [c for c in cams if analyze and before.get(c.id) != "servidores"]
        for c in cams:  # desde cuándo ocupa lugar (las que ya se analizaban siguen con su fecha)
            c.analyze_since = None if not analyze else now if c in new else c.analyze_since
        s.flush()
        warning = room_warning(s, new)  # (volver a marcar las que ya se analizaban no avisa)
        sync_locations(s, before)
        if not analyze:
            for c in cams:  # sin analizar: no la tiene ninguna PC ni máquina
                c.agent_id = None
                c.operator_id = None
        bump_rev(s)
        s.commit()
        rebalance(s, force=True)
        return warning

    @app.post("/api/cameras/analyze")
    def cameras_analyze(body: CamerasAnalyzeIn, _: User = Depends(staff), s=Depends(db)) -> dict:
        """Elegir qué cámaras se analizan (en las máquinas de análisis). Las demás solo se miran en «En vivo» de
        la app, sin analizar."""
        cams = s.query(Camera).filter(Camera.id.in_(set(body.camera_ids))).all()
        if not cams:
            raise HTTPException(404, "No se encontraron esas cámaras")
        warning = set_analyzed(s, cams, body.analyze)
        return {"changed": len(cams), "analyze": body.analyze, "warning": warning}

    @app.post("/api/cameras/alerts")
    def cameras_alerts(body: CamerasAlertsIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        """«Qué alertas da…» (pedido del dueño, 9 nov: «hay muchas alertas de gente fuera de horario en Minas, ¿cómo
        las desactivo?»): qué reglas y qué gestos usan las cámaras elegidas. Igual a lo de su tipo = vuelve a seguir el
        tipo (si después se le cambia el tipo, toma lo del tipo nuevo). Sin reglas ni gestos la cámara queda en «solo
        métricas» (cuenta, no da alertas)."""
        for what, got, valid in (("rules", body.rules, RULE_TYPES), ("gestures", body.gestures, GESTURE_TYPES)):
            if got is not None:
                bad_ones = [x for x in got if x not in valid]
                if bad_ones or len(set(got)) != len(got):
                    raise HTTPException(422, f"{what}: van nombres de {', '.join(valid)}, sin repetir"
                                             + (f" (no se entiende: {', '.join(map(str, bad_ones))})" if bad_ones else ""))
        cams = s.query(Camera).filter(Camera.id.in_(set(body.camera_ids))).order_by(Camera.id).all()
        if not cams:
            raise HTTPException(404, "No se encontraron esas cámaras")
        for c in cams:
            before = list(camera_gestures(c).enabled)  # los que mira hoy
            if body.rules is not None:
                prof_rules = camera_profile(c)["rules"]
                default = list(RULE_TYPES if prof_rules is None else prof_rules)
                r = clean_rules(c.rules)
                if set(body.rules) == set(default):
                    r.pop("enabled_rules", None)
                else:
                    r["enabled_rules"] = [x for x in RULE_TYPES if x in body.rules]
                c.rules = r
            if body.gestures is not None:
                g = {**(c.gestures or {}), "enabled": [x for x in ACTIVE_GESTURES if x in body.gestures]}
                c.gestures = None if g == {"enabled": type_gestures(c)} else g
            elif c.gestures is None and type_gestures(c) != before:
                # con las reglas apagadas a mano el tipo ya no prende gestos: los que miraba se quedan
                c.gestures = {"enabled": before}
        bump_rev(s)
        s.commit()
        rebalance(s, force=True)  # sin alertas pesa menos (solo métricas), con gestos más
        log.info("Qué alertas dan %d cámaras (%s): reglas %s, gestos %s", len(cams), user.username,
                 body.rules, body.gestures)
        ops = operator_map(s)
        return {"updated": len(cams), "cameras": [camera_dict(c, user, ops=ops) for c in cams]}

    @app.post("/api/cameras/plans")
    def cameras_plans(body: CamerasPlansIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        """Qué mide cada cámara de lo que contrató su cliente (varias a la vez; `plans` None = todo lo del cliente).
        Si alguna no puede medir lo pedido (su cliente no lo tiene), no se guarda ninguna."""
        cams = s.query(Camera).filter(Camera.id.in_(set(body.camera_ids))).order_by(Camera.id).all()
        if not cams:
            raise HTTPException(404, "No se encontraron esas cámaras")
        clients = {cl.id: cl for cl in s.query(Client).filter(Client.id.in_({c.client_id for c in cams}))}
        new = {}
        for c in cams:
            client = clients.get(c.client_id)
            sent = body.plans
            if client is not None:
                sent = keep_unknown_plans(sent, camera_plans(c, client), body.known_plans, plans_of(client))
            new[c.id] = clean_camera_plans(sent, client, c.name)
        for c in cams:
            c.plans = new[c.id]
        bump_rev(s)  # cambia qué hace cada cámara (reglas, vehículos, cuadros por segundo)
        s.commit()
        rebalance(s, force=True)  # y cuánto pesa en las máquinas
        log.info("Qué miden %d cámaras (%s): %s", len(cams), user.username,
                 ", ".join(body.plans) if body.plans is not None else "como el cliente")
        ops = operator_map(s)
        return {"updated": len(cams), "cameras": [camera_dict(c, user, ops=ops) for c in cams]}

    @app.post("/api/cameras/names")
    def cameras_names(body: CameraNamesIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        """«Nombres e imágenes» de la app: renombrar varias cámaras a la vez (las de Hik-Connect vienen como «camera 3@
        E02380030») y, si se eligió, cambiarles el tipo. Las alertas y métricas ya guardadas muestran el nombre nuevo."""
        cams = {c.id: c for c in s.query(Camera).filter(Camera.id.in_({x.id for x in body.cameras}))}
        renamed = retyped = 0
        for x in body.cameras:
            c = cams.get(x.id)
            if c is None:
                continue
            name = x.name.strip()
            if name and name != c.name:
                c.name = name
                renamed += 1
            if x.profile and x.profile != (c.profile or "general"):
                c.profile = x.profile
                retyped += 1
        if renamed or retyped:
            bump_rev(s)
        s.commit()
        if retyped:  # el tipo cambia qué reglas se usan y cuánto pesa la cámara en las máquinas
            rebalance(s, force=True)
        log.info("Cámaras renombradas por %s: %d nombres, %d tipos", user.username, renamed, retyped)
        return {"renamed": renamed, "retyped": retyped}

    @app.post("/api/cameras/{cam_id}/tuning")
    def camera_tuning(cam_id: int, body: TuningIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        """Estado de la puesta a punto («Ajustar» en la app): quién la aprobó, cuándo y con qué notas. Aprobar con
        `analyze` la manda a las máquinas de análisis."""
        c = get_or_404(s, Camera, cam_id, "Cámara")
        c.tuning = None if body.status == "sin_ajustar" else body.status
        c.tuned_by, c.tuned_at = user.username, utcnow()
        if body.notes is not None:
            c.tuning_notes = body.notes.strip() or None
        s.commit()
        warning = set_analyzed(s, [c], body.analyze) if body.analyze is not None else None
        log.info("Cámara %s (%s): ajuste «%s» por %s", c.id, c.name, body.status, user.username)
        return {**camera_dict(c, user, ops=operator_map(s)), "warning": warning}

    @app.delete("/api/cameras/{cam_id}", status_code=204)
    def delete_camera(cam_id: int, con_alertas: bool = False, _: User = Depends(admin_only), s=Depends(db)) -> None:
        remove_cameras(s, [get_or_404(s, Camera, cam_id, "Cámara")], con_alertas)

    @app.post("/api/cameras/delete")
    def delete_cameras(body: CamerasDeleteIn, _: User = Depends(admin_only), s=Depends(db)) -> dict:
        """Borrar varias cámaras de una vez (por ejemplo, las de un grabador que se cargaron de más)."""
        cams = s.query(Camera).filter(Camera.id.in_(set(body.camera_ids))).all()
        if not cams:
            raise HTTPException(404, "No se encontraron esas cámaras")
        remove_cameras(s, cams, body.con_alertas)
        return {"deleted": len(cams)}

    @app.post("/api/cameras/{cam_id}/probe")
    def camera_probe(cam_id: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        """Prueba desde el servidor que el grabador responda por HTTP con el usuario y la clave cargados.
        Sirve para los grabadores expuestos por el router del cliente (IP pública o DDNS)."""
        c = get_or_404(s, Camera, cam_id, "Cámara")
        if c.brand == "hikconnect":
            try:
                url = hc_stream_url(s, c, "live")
            except hikconnect.HikConnectError as exc:
                return {"ok": False, "hikconnect": True, "public": True, "error": str(exc)}
            return {"ok": True, "hikconnect": True, "public": True, "resource_id": c.hc_resource_id,
                    "detail": "Hik-Connect entregó el link de video (" + url.split("?")[0][:80] + "…)"}
        if not c.host:
            raise HTTPException(422, "La cámara no tiene IP o DDNS cargado")
        brand = c.brand
        if brand == "ip":  # marca a detectar: primero como Hikvision, si no responde, como Dahua
            res = probe.probe("hikvision", c.host, c.http_port, c.username, box.decrypt(c.password_enc))
            brand = "hikvision"
            if not res.get("ok"):
                alt = probe.probe("dahua", c.host, c.http_port, c.username, box.decrypt(c.password_enc))
                if alt.get("ok"):
                    res, brand = alt, "dahua"
            res["brand_detected"] = brand if res.get("ok") else None
        else:
            res = probe.probe(c.brand, c.host, c.http_port, c.username, box.decrypt(c.password_enc))
        res["public"] = probe.is_public_host(c.host)
        res["rtsp_url"] = probe.rtsp_url(brand, c.host, c.rtsp_port, c.channel, c.username, "CLAVE")
        res["standard_ports"] = res["public"] and (c.rtsp_port == 554 or c.http_port == 80)
        return res

    def preview_file(c: Camera) -> str:
        return f"c{c.client_id}/previews/{c.id}.jpg"

    @app.get("/api/cameras/{cam_id}/preview")
    def camera_preview(cam_id: int, user: User = Depends(current_user), s=Depends(db)):
        c = get_or_404(s, Camera, cam_id, "Cámara")
        scope_client(user, c.client_id)
        if camera_private(c, s.get(Client, c.client_id)) and c.preview_path != private_path(preview_file(c)):
            # identidad reservada: la imagen guardada es de antes (sin tapar); no se muestra
            raise HTTPException(404, "Todavía no hay una imagen de esta cámara con las caras tapadas")
        resp = redirect_to(c.preview_path)
        resp.headers["Cache-Control"] = "no-store"
        return resp

    def live_path(c: Camera, private: bool = False) -> str:
        """El cuadro en vivo de la cámara; el de identidad reservada (con las caras tapadas), en otro archivo."""
        path = f"c{c.client_id}/live/{c.id}.jpg"
        return private_path(path) if private else path

    def camera_files(c: Camera) -> list[str]:
        """Las imágenes sueltas de una cámara (la última y la del vivo, las de siempre y las tapadas), para borrarlas."""
        return list({*([c.preview_path] if c.preview_path else []), preview_file(c), private_path(preview_file(c)),
                     live_path(c), live_path(c, True)})

    @app.post("/api/cameras/{cam_id}/live")
    def camera_live(cam_id: int, user: User = Depends(current_user), s=Depends(db)) -> dict:
        """Latido del panel: "alguien está mirando esta cámara". La PC central lo ve en la respuesta
        de /api/agent/status y sube cuadros con los recuadros mientras los latidos sigan llegando.
        Devuelve la URL firmada del cuadro (el navegador la pide 1 vez por segundo con ?t=)."""
        c = get_or_404(s, Camera, cam_id, "Cámara")
        scope_client(user, c.client_id)
        c.live_requested_at = utcnow()
        s.commit()
        st_cam = agent_status_map(s).get(c.id) or {}
        ag = s.get(Agent, c.agent_id) if c.agent_id else None
        agent_online = bool(ag and ag.last_seen and utcnow() - ag.last_seen < timedelta(minutes=3))
        frame_url, frame_age = None, None
        # (identidad reservada: solo el cuadro que la máquina subió con las caras tapadas, que va en otro archivo)
        frame_path = live_path(c, camera_private(c, s.get(Client, c.client_id)))
        try:
            info = storage.stat(frame_path)
            # un cuadro de verdad pesa unos 30 KB: uno enorme no se le da al navegador (lo bajaría cada segundo y se
            # iría el tráfico de Supabase)
            if info is not None and (info[1] is None or info[1] <= MAX_LIVE_FRAME):
                frame_url = storage.signed_download_url(frame_path, 600)
                frame_age = max(0.0, round(datetime.now(timezone.utc).timestamp() - info[0], 1))
        except StorageError:
            frame_url = None
        # "activo" si la PC central dice que transmite o si el último cuadro es de hace pocos segundos
        fresh = frame_age is not None and frame_age < 8
        return {"active": agent_online and (bool(st_cam.get("live")) or fresh), "agent_online": agent_online,
                "frame_url": frame_url, "frame_age_s": frame_age,
                "heartbeat_seconds": 10, "live_seconds": st.live_seconds}

    # ------------------------------------------------------------ API del agente
    def agent_owns(ag: Agent, c: Camera) -> bool:
        """Un agente de local atiende las cámaras de su cliente (no asignadas a otro agente);
        un agente central solo las que se le asignaron explícitamente."""
        if ag.client_id is None:
            return c.agent_id == ag.id
        return c.client_id == ag.client_id and c.agent_id in (None, ag.id)

    def agent_cameras_q(s, ag: Agent):
        if ag.client_id is None:
            return s.query(Camera).filter(Camera.agent_id == ag.id)
        return s.query(Camera).filter(Camera.client_id == ag.client_id,
                                      or_(Camera.agent_id == ag.id, Camera.agent_id.is_(None)))

    def agent_camera(s, ag: Agent, cam_id: int) -> Camera:
        c = s.get(Camera, cam_id)
        if not c or not agent_owns(ag, c):
            raise HTTPException(404, "Cámara no encontrada para este agente")
        return c

    def agent_event_or_404(s, ag: Agent, uuid: str) -> Event:
        ev = s.query(Event).filter_by(uuid=uuid).first()
        cam = s.get(Camera, ev.camera_id) if ev else None
        if not ev or not cam or not agent_owns(ag, cam):
            raise HTTPException(404, "Evento no encontrado")
        return ev

    def theft_specs(s) -> dict[int | None, dict]:
        """Las IA de movimientos de hurto activas (una por alcance): cliente → spec; None = la de todos."""
        return {m.client_id: dict(m.spec, id=m.id)
                for m in s.query(TheftModel).filter(TheftModel.active.is_(True)).order_by(TheftModel.id)}

    def camera_analysis(c: Camera, client: Client | None = None, theft: dict | None = None) -> dict:
        """Lo que analiza la cámara. `theft` = `theft_specs(s)`: la IA de movimientos de hurto que le toca (la de su
        cliente o, si no tiene, la de todos), solo si la cámara mide hurtos y no es de solo métricas."""
        plans = camera_plans(c, client)  # lo que mide esta cámara de lo que contrató el cliente
        prof = camera_profile(c)
        zones, rules = list(c.zones or []), clean_rules(c.rules)  # sin el merodeo (ya no existe)
        if prof["rules"] is not None and "enabled_rules" not in rules:  # lo elegido a mano manda
            rules["enabled_rules"] = list(prof["rules"])
        elif "enabled_rules" not in rules:  # siempre explícitas: un agente viejo, sin la lista, también miraría merodeo
            rules["enabled_rules"] = list(RULE_TYPES)
        # «persona con el local cerrado» en una cámara que no mira con el local cerrado (lo de siempre): solo podría
        # saltar en los 15 min antes de abrir y después de cerrar, cuando están los empleados (Minas, 9 nov: todas
        # falsas). Las máquinas nuevas ya no avisan en ese rato; esto también frena a las que no se reiniciaron.
        if client is not None and client.hours and (c.off_hours or "apagada") == "apagada":
            rules["enabled_rules"] = [r for r in rules["enabled_rules"] if r != FUERA_DE_HORARIO]
        whole = prof.get("whole_zone")
        if whole and not any((z or {}).get("type") == whole for z in zones):  # ej. depósito: toda la imagen
            zones.append({"name": prof["name"], "type": whole, "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]})
        vehicles = ("estacion" in plans or bool(prof.get("vehicles"))
                    or any((z or {}).get("type") == "pump" for z in zones))
        # sin plan de hurto (o sin ninguna regla ni gesto): la cámara solo mide; no hay alertas ni clips
        # (sin cliente = video subido para entrenar: siempre con las reglas de hurto)
        no_theft = client is not None and "hurto" not in plans
        # plan «Violencia y acoso» (core/agresion.py): agresiones y personas en el piso. Da alertas con clip como el de
        # hurto, aunque la cámara no mida hurtos (entonces sin las reglas ni los gestos de hurto)
        # «Prevenir acoso»: agarres e intimidación, y la cámara pasa a ser de identidad reservada (caras tapadas)
        violence = client is not None and "violencia" in plans
        harassment = client is not None and PRIVATE_PLAN in plans
        security = violence or harassment
        # gestos de ocultamiento: nunca dentro de `rules` (un agente viejo rechaza nombres que no conoce en
        # enabled_rules o cooldown_seconds y deja de analizar la cámara); viajan aparte y solo si hay alguno
        gestures = GestureConfig() if no_theft else camera_gestures(c)
        if no_theft:
            rules["enabled_rules"] = []
        metrics_only = not security and (no_theft or (rules.get("enabled_rules") == [] and not gestures.enabled))
        if metrics_only:
            rules["enabled_rules"] = []
        # zonas de tipos nuevos (personal, pasillo) aparte: un agente viejo no conoce el tipo y dejaría de usar todas
        # las zonas de la cámara
        extra = [z for z in zones if (z or {}).get("type") in NEW_ZONE_TYPES]
        # las mesas (plan «gastronomía»), en otra lista más: una máquina sin reiniciar lee `extra_zones` y no conoce «mesa»
        tables = [z for z in zones if (z or {}).get("type") in TABLE_ZONE_TYPES]
        # la entrada marcada como una línea (2 puntos), en otra lista más: una máquina sin actualizar pide 3 puntos por
        # zona y dejaría de usar todas las de la cámara. Hasta que se actualice, esa cámara no cuenta la puerta
        lines = [z for z in zones if (z or {}).get("line")]
        zones = [z for z in zones if not (z or {}).get("line")]
        out = {"zones": [z for z in zones if (z or {}).get("type") not in NEW_ZONE_TYPES + TABLE_ZONE_TYPES],
               "rules": rules,
               "vehicles": vehicles, "plans": plans, "client_plans": plans_of(client), "profile": c.profile or "general",
               "metrics_only": metrics_only}
        if gestures.enabled:  # compacto: solo los gestos y lo que difiere de lo de siempre (una clave nueva viaja
            out["gestures"] = gestures.to_dict(compact=True)  # solo a las cámaras que la cambiaron)
        if security:  # aparte, como los gestos: una máquina sin actualizar no la conoce y la ignora
            out["agresion"] = AggressionConfig.for_plans(violence, harassment).to_dict(compact=True)
        if harassment:
            # identidad reservada: quien analiza o muestra esta cámara tapa las caras antes de guardar, mandar o
            # mostrar nada (core/caras.py). Solo llega a programas que avisan que lo hacen (`hidden_cameras`)
            out["privacy"] = True
        # sensibilidad y «Personas lejos»: aparte (un agente viejo la ignora) y compacta, solo si difiere de la de
        # siempre. También en las cámaras de solo métricas y en las alarmas: contar a la gente del fondo es lo que se
        # busca en un depósito grande
        det = camera_detection(c)
        if not det.is_default:
            out["detection"] = det.to_dict(compact=True)
        if tables:
            out["table_zones"] = tables
        if lines:
            out["line_zones"] = lines
        if extra:
            out["extra_zones"] = extra
            staff = [z for z in extra if z.get("type") == "staff"]
            if staff:
                out["staff_zones"] = staff  # la 1.24 solo lee esta lista (y no conoce «pasillo»)
        if client is not None and client.hours:
            out["schedule"] = client.hours  # para la regla «fuera de horario»
        # IA de movimientos de hurto (core/hurto_ia.py): aparte, como los gestos (un agente viejo no la conoce y la
        # ignora); mira la postura de todos aunque la cámara no tenga gestos (pesa como con gestos, server/pool.py)
        spec = (theft.get(c.client_id) or theft.get(None)) if theft and not metrics_only else None
        if spec:
            out["ia_hurto"] = spec
        return out

    def camera_fps(c: Camera, analysis: dict) -> float:
        if analysis.get("metrics_only"):
            zones = analysis.get("zones") or []
            if analysis.get("line_zones") or any((z or {}).get("type") == "entrance" and (z or {}).get("direction")
                                                 for z in zones):
                return MIN_FPS  # puerta con sentido: a menos cuadros, quien cruza rápido pasa entre dos y no se cuenta
            counting = any((z or {}).get("type") in ("entrance", "pump") for z in zones)
            # con mesas también: la visita del mozo dura segundos
            return METRICS_COUNT_FPS if counting or analysis.get("table_zones") else METRICS_FPS
        return max(MIN_FPS, c.process_fps or MIN_FPS)

    def model_spec(s, client_id: int) -> dict | None:
        m = active_model(s, client_id)
        return dict(m.spec, id=m.id) if m else None

    def log_credentials(s, ag: Agent, user: User | None, cam_ids: list[int], what: str, request: Request) -> None:
        """Deja registro de que esta PC recibió los datos (con clave) de estas cámaras y frena a quien pide las de
        muchísimas cámaras en poco tiempo (un operador malintencionado o una sesión robada que se lleva las claves de
        todos los grabadores): más de MAX_CREDENTIAL_CAMERAS cámaras distintas en una hora → 429."""
        if not cam_ids:
            return
        since = utcnow() - timedelta(hours=1)
        seen = {cid for (cid,) in s.query(CredentialAccess.camera_id).filter(
            CredentialAccess.agent_id == ag.id, CredentialAccess.at >= since).distinct()}
        if len(seen | set(cam_ids)) > MAX_CREDENTIAL_CAMERAS:
            log.error("FRENO: la PC %s (%s) pidió los datos de %d cámaras en una hora", ag.id,
                      user.username if user else "-", len(seen | set(cam_ids)))
            raise HTTPException(429, "Se pidieron demasiadas cámaras en poco tiempo: esperá una hora o pedí menos")
        ip = client_ip(request)
        for cid in cam_ids:
            s.add(CredentialAccess(agent_id=ag.id, user_id=user.id if user else None, camera_id=cid, ip=ip, what=what))
        s.commit()
        log.info("Datos de %d cámara(s) a la PC %s de %s (%s, %s): %s", len(cam_ids), ag.id,
                 user.username if user else "-", what, ip, ",".join(map(str, cam_ids[:50])))

    def watcher(s, ag: Agent, seller: bool = False, reviewer: bool = False) -> User:
        """La PC de un usuario activo del equipo (admin o empleado): la que abre cámaras a demanda. Con `seller`,
        también la de un vendedor (solo para mirar); con `reviewer`, la de un revisor (no abre ninguna)."""
        u = s.get(User, ag.user_id) if ag.user_id else None
        roles = ("admin", "entrenador", *(("vendedor",) if seller else ()), *(("revisor",) if reviewer else ()))
        if u is None or not u.active or u.role not in roles:
            raise HTTPException(403, "Solo la app de un usuario del equipo abre cámaras a demanda")
        return u

    @app.get("/api/agent/catalog")
    def agent_catalog(ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        """Todas las cámaras, para la lista de «En vivo»: el usuario elige cuáles abrir (sin asignar nada)."""
        watcher(s, ag, seller=True)
        locs = locations(s)
        owners = {c.id: c for c in s.query(Client)}
        clients = {cid: c.name for cid, c in owners.items()}
        names = dict(s.query(Agent.id, Agent.name).all())
        cams = s.query(Camera).filter(Camera.enabled.is_(True)).order_by(Camera.client_id, Camera.name, Camera.id)
        return {"cameras": [{
            "id": c.id, "client_id": c.client_id, "client_name": clients.get(c.client_id, ""), "name": c.name,
            "here": c.agent_id == ag.id, "on_servers": locs.get(c.id) == "servidores",
            "elsewhere": names.get(c.agent_id) if c.agent_id not in (None, ag.id) else None,
            # identidad reservada (plan «Prevenir acoso»): se mira siempre con las caras tapadas
            **({"private": True} if camera_private(c, owners.get(c.client_id)) else {}),
        } for c in cams]}

    @app.post("/api/agent/view")
    def agent_view(body: UserCamerasIn, request: Request, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        """«En vivo» de la app: las cámaras que el usuario quiere mirar, sin analizarlas. Las que analiza una
        máquina se pueden mostrar con la imagen que sube la máquina (no se le pide otra transmisión al grabador).
        `analysis` y `process_fps` (como en /config): para «Ver con la IA de esta PC», que dibuja lo que vería el
        análisis (zonas, personas, postura, gestos) sin guardar ni mandar nada. También la PC de un vendedor (recibe la
        conexión para abrir el video, como la de un operador; queda registrado en credential_access)."""
        u = watcher(s, ag, seller=True)
        locs = locations(s)
        names = dict(s.query(Agent.id, Agent.name).all())
        cams = s.query(Camera).filter(Camera.id.in_(set(body.camera_ids)), Camera.enabled.is_(True)).all()
        # (una app de antes del filtro de caras no recibe las cámaras de identidad reservada: las mostraría sin tapar)
        hidden = hidden_cameras(s, ag, cams)
        cams = [c for c in cams if c.id not in hidden]
        log_credentials(s, ag, u, [c.id for c in cams], "view", request)
        clients = {c.id: c for c in s.query(Client).filter(Client.id.in_({c.client_id for c in cams}))} if cams else {}
        theft = theft_specs(s) if cams else {}
        out = []
        for c in cams:
            cfg = agent_camera_cfg(c, clients[c.client_id], theft)
            out.append({"id": c.id, "name": c.name, "client_id": c.client_id,
                        "client_name": clients[c.client_id].name,
                        "analyzed": locs.get(c.id) == "servidores",
                        "analyzer": names.get(c.agent_id) if c.agent_id else None,
                        "connection": cfg["connection"], "analysis": cfg["analysis"],
                        "process_fps": cfg["process_fps"],
                        **({"private": True} if cfg.get("private") else {})})
        return {"cameras": out}

    @app.post("/api/agent/tune")
    def agent_tune(body: TuneIn, request: Request, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        """«Ajustar» en la app: la configuración completa de UNA cámara para analizarla en la PC del usuario (en vivo
        o con un video), con alertas de prueba que no salen de la app. `raw` son las zonas y reglas tal como se
        guardan (sin lo que agrega el tipo de cámara), para volver a guardarlas."""
        u = watcher(s, ag)
        c = get_or_404(s, Camera, body.camera_id, "Cámara")
        client = s.get(Client, c.client_id)
        if camera_private(c, client):  # (la ventana de prueba muestra el video tal cual, con las caras a la vista)
            raise HTTPException(409, f"«{c.name}» es de identidad reservada (plan «Prevenir acoso»): no se abre en la "
                                     "ventana de prueba, que muestra el video sin tapar las caras")
        cfg = agent_camera_cfg(c, client, theft_specs(s))
        if c.enabled:
            log_credentials(s, ag, u, [c.id], "tune", request)
        else:  # deshabilitada: se puede ajustar con clips, sin la clave del grabador
            cfg = {**cfg, "connection": {k: v for k, v in (cfg.get("connection") or {}).items()
                                         if k not in ("password", "source_url")}}
        return {"camera": {**cfg, "filter_model": model_spec(s, c.client_id)},
                "raw": {"zones": c.zones or [], "rules": clean_rules(c.rules), "gestures": saved_gestures(c.gestures)},
                "tuning": c.tuning or "sin_ajustar", "tuning_notes": c.tuning_notes,
                "analyzed": locations(s).get(c.id) == "servidores"}

    @app.put("/api/agent/watch")
    def agent_watch(body: UserCamerasIn, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        """Las cámaras que el usuario tiene abiertas en «En vivo»: las analiza su PC mientras estén abiertas.
        Las que dejó de mirar quedan libres. Las que van a las máquinas de análisis no se tocan. La PC de un vendedor
        no analiza nada (solo suelta lo que tuviera)."""
        u = watcher(s, ag, seller=True, reviewer=True)
        locs = locations(s)
        want = {cid for cid in body.camera_ids if locs.get(cid) == "pcs" and u.role not in ("vendedor", "revisor")}
        changed = 0
        for c in s.query(Camera).filter(or_(Camera.agent_id == ag.id, Camera.id.in_(want))):
            new = ag.id if c.id in want else None
            if c.agent_id != new:
                c.agent_id = new
                changed += 1
        if changed:
            bump_rev(s)
        s.commit()
        return {"camera_ids": sorted(want), "on_servers": sorted(set(body.camera_ids) - want)}

    @app.get("/api/agent/config")
    def agent_config(ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        cams = agent_cameras_q(s, ag).order_by(Camera.id).all()
        # una máquina de antes del filtro de caras no recibe las cámaras de identidad reservada (las subiría sin tapar):
        # las toma al actualizarse (cada noche); hasta entonces esas cámaras no se analizan
        hidden = hidden_cameras(s, ag, cams)
        cams = [c for c in cams if c.id not in hidden]
        clients = {c.id: c for c in s.query(Client).filter(Client.id.in_({c.client_id for c in cams}))} if cams else {}
        models = {cid: model_spec(s, cid) for cid in clients}  # cada cliente puede tener su propio modelo
        theft = theft_specs(s) if cams else {}
        return {
            "agent_id": ag.id, "client_id": ag.client_id, "central": ag.client_id is None,
            "process_imports": ag.process_imports, "kind": ag.kind or "pc", "analysis_mode": pc_mode(s, ag),
            "rev": setting(s, "config_rev", "0"),
            "settings": {"clip_pre_seconds": st.clip_pre_seconds, "clip_post_seconds": st.clip_post_seconds,
                         "clip_max_seconds": st.clip_max_seconds},
            "filter_model": model_spec(s, ag.client_id) if ag.client_id is not None else None,
            "cameras": [{
                **agent_camera_cfg(c, clients[c.client_id], theft), "filter_model": models[c.client_id],
            } for c in cams],
        }

    def camera_connection(c: Camera, client: Client) -> dict:
        return {"brand": c.brand, "host": c.host, "username": c.username, "password": box.decrypt(c.password_enc),
                "channel": c.channel, "rtsp_port": c.rtsp_port, "http_port": c.http_port,
                "detect_stream": c.detect_stream, "nvr_clips": c.nvr_clips, "playback_time": c.playback_time,
                "timezone": client.timezone, "source_url": box.decrypt(c.source_url_enc) or None,
                "camera_id": c.id, "serial": c.hpp_serial}

    def agent_camera_cfg(c: Camera, client: Client, theft: dict | None = None) -> dict:
        analysis = camera_analysis(c, client, theft)
        private = bool(analysis.get("privacy"))
        connection = camera_connection(c, client)
        if private:  # identidad reservada: el clip del grabador tiene las caras a la vista; va siempre el de la máquina
            connection["nvr_clips"] = False
        return {
            **({"private": True} if private else {}),
            "id": c.id, "name": c.name, "client_id": c.client_id, "client_name": client.name,
            "enabled": c.enabled, "detector": c.detector, "process_fps": camera_fps(c, analysis),
            "metrics_only": analysis["metrics_only"],
            # con el local cerrado la PC central no abre el video (salvo que la cámara diga otra cosa)
            "schedule": {"hours": client.hours, "margin_min": DEFAULT_MARGIN_MIN, "off_hours": c.off_hours or "apagada"},
            "mode": c.mode or "vivo", "alarm_cfg": alarm_cfg_of(c),
            "connection": connection,
            "analysis": analysis,
        }

    # cámara -> (id que no existe, cuándo se buscó, por qué): para no pedir la lista con cada reintento
    hc_missing: dict[int, tuple[str | None, float, str]] = {}

    def hc_find(c: Camera, api: hikconnect.HikConnect) -> tuple[dict | None, int]:
        """La cámara en la lista de Hik-Connect, por serie del grabador y canal, y cuántas hay de esa serie."""
        cams = [x for x in api.cameras() if x["serial"].upper() == (c.hpp_serial or "").upper()]
        pick = next((x for x in cams if x["channel"] == c.channel), None)
        if pick is None and len(cams) >= c.channel and all(x["channel"] is None for x in cams):
            pick = cams[c.channel - 1]  # sin número de canal en la respuesta: por orden
        return pick, len(cams)

    def hc_resource(s, c: Camera, api: hikconnect.HikConnect) -> str:
        """El id de la cámara en Hik-Connect. Si no se eligió al cargarla, se busca por serie del grabador y canal (y
        se guarda)."""
        if not c.hc_resource_id:
            pick, n = hc_find(c, api)
            if pick is None:
                raise hikconnect.HikConnectError(
                    f"No encontré el canal {c.channel} del grabador {c.hpp_serial} en Hik-Connect "
                    f"({n} cámaras de esa serie). ¿Está agregado al equipo?")
            c.hc_resource_id = pick["id"]
            s.commit()
        return c.hc_resource_id

    def hc_moved(s, c: Camera, api: hikconnect.HikConnect, exc: hikconnect.HikConnectError) -> None:
        """Hik-Connect dice que la cámara «no existe» (OPEN000503: Minas, desde el 3 dic). Si el grabador se sacó y se
        volvió a agregar, la misma cámara tiene otro id: se busca por serie y canal y se guarda el nuevo (el que llama
        vuelve a pedir el link). Si no está, el error dice eso. La lista se pide a lo sumo cada 10 minutos por cámara:
        la máquina reintenta cada minuto."""
        if not hikconnect.gone(exc) or not c.hpp_serial:
            raise exc
        said = hc_missing.get(c.id)
        if said and said[0] == c.hc_resource_id and time.monotonic() - said[1] < 600:
            raise hikconnect.HikConnectError(said[2]) from exc
        pick, n = hc_find(c, api)
        if pick is None:
            why = (f"el grabador {c.hpp_serial} ya no está en la cuenta de Hik-Connect de este cliente (lo sacaron o lo "
                   "pasaron a otra cuenta): hay que volver a agregarlo en Hik-Connect for Teams" if not n else
                   f"el canal {c.channel} del grabador {c.hpp_serial} ya no está en la cuenta de Hik-Connect de este "
                   f"cliente (de ese grabador se ven {n} cámaras)")
        elif pick["id"] == c.hc_resource_id:
            why = ("la cámara figura en la cuenta de Hik-Connect pero no entrega su video: revisá en Hik-Connect for "
                   "Teams si se ve y si la clave de la API tiene permiso sobre ese grabador")
        else:
            log.info("Hik-Connect: la cámara %s cambió de id (%s → %s): el grabador se volvió a agregar", c.id,
                     c.hc_resource_id, pick["id"])
            c.hc_resource_id = pick["id"]
            s.commit()
            return
        why = f"{why} ({exc})"
        log.warning("Hik-Connect: cámara %s: %s", c.id, why)
        hc_missing[c.id] = (c.hc_resource_id, time.monotonic(), why)
        raise hikconnect.HikConnectError(why) from exc

    def hc_stream_url(s, c: Camera, kind: str, quality: str = "sub", start: datetime | None = None,
                      end: datetime | None = None, protocol: str = "hls") -> str:
        """Link de video de una cámara por Hik-Connect. Si no se eligió la cámara de Hik-Connect, la busca
        por serie del grabador y canal (y la guarda)."""
        client = s.get(Client, c.client_id)
        api = hc_client(client)
        try:
            hc_resource(s, c, api)
            # sin `code`: con el cifrado de video prendido Hikvision no entrega HLS aunque se mande el código
            # (EVZ60019; solo sirve para su reproductor EZOPEN). Hay que apagar el cifrado en el grabador.
            def link() -> str:
                return api.stream_url(c.hc_resource_id, c.hpp_serial or "", kind, quality, start, end,
                                      protocol=protocol if kind == "live" else "hls")

            try:
                url = link()
            except hikconnect.HikConnectError as exc:
                hc_moved(s, c, api, exc)  # si no tiene arreglo, sale con el motivo
                url = link()
            if client.hc_api_url is None and api.server:
                client.hc_api_url = api.server  # recordar la región que anduvo
                s.commit()
            return url
        finally:
            api.close()

    @app.get("/api/clients/{cid}/hikconnect/cameras")
    def hikconnect_cameras(cid: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        """Cámaras que ve la API de Hik-Connect del cliente (para elegir al cargar una cámara)."""
        client = get_or_404(s, Client, cid, "Cliente")
        api = hc_client(client)
        try:
            cams = api.cameras()
        except hikconnect.HikConnectError as exc:
            raise HTTPException(502, str(exc)) from exc
        finally:
            api.close()
        # cada cámara de la lista dice si ya está cargada (y como cuál), y las cargadas con el canal mal (hasta el 6 nov
        # la lista no leía el canal de las cámaras con nombre propio y quedaban todas en el 1) se corrigen solas: el
        # canal sirve para las alarmas del grabador y para reconocerlas. No las que se están analizando: una máquina sin
        # actualizar reiniciaría la cámara por el cambio y perdería lo medido en esa hora (se corrigen al editarlas)
        mine = {c.hc_resource_id: c for c in s.query(Camera).filter(Camera.client_id == cid, Camera.brand == "hikconnect",
                                                                   Camera.hc_resource_id.isnot(None))}
        fixed = False
        for x in cams:
            c = mine.get(x["id"])
            x["loaded"] = c.name if c is not None else None
            if c is not None and x.get("channel") and c.channel != x["channel"] and c.agent_id is None:
                log.info("Hik-Connect: cámara %s («%s») del canal %s al %s (lo dice la lista)", c.id, c.name, c.channel,
                         x["channel"])
                c.channel, fixed = x["channel"], True
        if fixed:
            bump_rev(s)
        if client.hc_api_url is None and api.server:
            client.hc_api_url = api.server
        if fixed or s.dirty:
            s.commit()
        return {"server": api.server, "cameras": cams}

    @app.post("/api/agent/cameras/{cam_id}/stream-url")
    def agent_stream_url(cam_id: int, body: StreamUrlIn, request: Request, ag: Agent = Depends(current_agent),
                         s=Depends(db)) -> dict:
        """La PC central pide un link de video nuevo (las cámaras por Hik-Connect no tienen IP ni puertos)."""
        c = get_or_404(s, Camera, cam_id, "Cámara")
        if not agent_owns(ag, c):
            if body.prueba and ag.kind == "servidor" and body.kind == "live":
                log_credentials(s, ag, None, [c.id], "prueba", request)
            else:
                try:
                    u = watcher(s, ag, seller=True)  # la app de un usuario del equipo puede mirar cualquier cámara
                except HTTPException:
                    raise HTTPException(403, "La cámara no es de esta PC") from None
                log_credentials(s, ag, u, [c.id], "stream", request)
        if c.brand != "hikconnect":
            raise HTTPException(422, "La cámara no está configurada por Hik-Connect")
        if needs_faces(s, ag, c, "abrir su video") and (body.kind != "live" or body.prueba):
            # identidad reservada: el vivo lo abre un programa que tapa las caras; la grabación del grabador (y la
            # prueba del reproductor) saldría sin tapar
            raise HTTPException(409, f"«{c.name}» es de identidad reservada: su grabación no se baja")
        try:
            start = datetime.fromisoformat(body.start).replace(tzinfo=None) if body.start else None
            end = datetime.fromisoformat(body.end).replace(tzinfo=None) if body.end else None
            url = hc_stream_url(s, c, body.kind, body.quality, start, end, body.protocol)
        except ValueError as exc:
            raise HTTPException(422, f"Hora mal formada: {exc}") from exc
        except hikconnect.HikConnectError as exc:
            raise HTTPException(502, str(exc)) from exc
        # el formato que se pidió (así la máquina sabe si el servidor ya entiende FLV y RTMP)
        return {"url": url, "protocol": body.protocol if body.kind == "live" else "hls"}

    @app.post("/api/agent/cameras/{cam_id}/ezopen")
    def agent_ezopen(cam_id: int, body: EzopenIn, request: Request, ag: Agent = Depends(current_agent),
                     s=Depends(db)) -> dict:
        """PRUEBA (2 dic, tools/ezopen_prueba.py): lo que necesita el reproductor de Hikvision para navegador (EZUIKit)
        para ver el vivo de una cámara por Hik-Connect en formato EZOPEN, con el que se ve aunque mande H.265 o tenga
        el cifrado prendido. Lo puede pedir una máquina de análisis (de cualquier cámara por Hik-Connect: es para
        probar cámaras que todavía no se analizan), la PC o máquina que la analiza y la app de un usuario del equipo.
        Queda registrado como un pedido de datos de la cámara."""
        c = get_or_404(s, Camera, cam_id, "Cámara")
        user = None
        if not agent_owns(ag, c) and ag.kind != "servidor":
            try:
                user = watcher(s, ag)
            except HTTPException:
                raise HTTPException(403, "La cámara no es de esta PC") from None
        if c.brand != "hikconnect":
            raise HTTPException(422, "La cámara no está configurada por Hik-Connect")
        client = s.get(Client, c.client_id)
        if camera_private(c, client):  # (el reproductor de la prueba la mostraría con las caras a la vista)
            raise HTTPException(409, f"«{c.name}» es de identidad reservada: no se abre con el reproductor de prueba")
        log_credentials(s, ag, user, [c.id], "ezopen", request)
        try:
            api = hc_client(client)
        except hikconnect.HikConnectError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            out = api.ezopen_session(hc_resource(s, c, api), c.hpp_serial or "", body.quality, body.code or None)
        except hikconnect.HikConnectError as exc:
            code = 409 if "código de verificación" in str(exc) else 502
            raise HTTPException(code, str(exc)) from exc
        finally:
            api.close()
        return {**out, "template": "pcLive", "camera": c.name, "client": client.name if client else ""}

    @app.post("/api/agent/status")
    def agent_status(payload: dict, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        a = s.get(Agent, ag.id)
        prev = a.last_status
        # solo el estado de las cámaras que analiza esta PC o máquina, con datos simples y cortos: lo muestran la web
        # y la app de todos los clientes (antes cualquier token podía escribir el estado de cualquier cámara)
        own = {cid for (cid,) in agent_cameras_q(s, ag).with_entities(Camera.id)}
        raw_cams = payload.get("cameras") if isinstance(payload.get("cameras"), list) else []
        cams = [clean_status(cs) for cs in raw_cams[:200] if isinstance(cs, dict)]
        live = payload.get("live") if isinstance(payload.get("live"), list) else []
        pending = payload.get("outbox_pending")
        a.last_status = {"cameras": [cs for cs in cams if cs.get("camera_id") in own],
                         "live": [x for x in live[:200] if type(x) is int and x in own],
                         "outbox_pending": pending if type(pending) is int else None,
                         "version": str(payload["version"])[:40] if isinstance(payload.get("version"), str) else None,
                         "at": iso(utcnow()),
                         **{k: payload[k] for k in ("alarms_with_person", "alarms_discarded", "alarms_failed")
                            if isinstance(payload.get(k), int)}}
        a.last_seen = utcnow()
        if (a.kind or "pc") == "servidor":  # máquina de análisis: capacidad e instancia, y repartir si hace falta
            gone = (prev or {}).get("leaving")
            if gone and payload.get("fresh") is not True:  # se sigue yendo hasta que el proceso arranque de nuevo
                a.last_status = {**a.last_status, "leaving": gone, "leaving_reason": prev.get("leaving_reason")}
            elif gone:
                a.draining = False  # volvió (una Spot detenida que se prendió de nuevo): vuelve a recibir cámaras
            if isinstance(payload.get("capacity"), (int, float)) and 0 < payload["capacity"] <= 1000:
                a.capacity = float(payload["capacity"])
            if isinstance(payload.get("instance_id"), str) and payload["instance_id"]:
                a.instance_id = payload["instance_id"][:80]
            for k in ("batch_avg", "frames_per_s"):
                if isinstance(payload.get(k), (int, float)):
                    a.last_status = {**a.last_status, k: payload[k]}
            cpu = payload.get("cpu")
            if isinstance(cpu, dict):  # en qué se va el procesador del proceso (agent/consumo.py): solo números
                a.last_status = {**a.last_status, "cpu": {
                    k: round(float(v), 2) for k, v in list(cpu.items())[:12]
                    if isinstance(k, str) and STATUS_KEY.match(k) and type(v) in (int, float) and 0 <= v <= 1000}}
            caps = payload.get("objects")
            if isinstance(caps, dict):  # «Entrenar objetos»: si saca fotos de videos y si tiene Ultralytics (y placa)
                a.last_status = {**a.last_status, "objects": {
                    "video": caps.get("video") is True, "ultra": caps.get("ultra") is True,
                    "gpu": caps.get("gpu") is True,
                    "device": str(caps.get("device"))[:60] if isinstance(caps.get("device"), str) else None}}
            if payload.get("fixed") is True:  # máquina fija: siempre prendida, no se vacía ni se apaga (pool.py)
                a.last_status = {**a.last_status, "fixed": True}
                a.draining = False
        s.commit()
        if (a.kind or "pc") == "servidor":
            rebalance(s)
        since = utcnow() - timedelta(seconds=st.live_seconds)
        live = [c.id for c in agent_cameras_q(s, ag).filter(Camera.live_requested_at >= since, Camera.enabled.is_(True))]
        # para que la PC pida la configuración apenas cambie algo (sin esperar al minuto)
        # (las mismas que le da /config: sin las de identidad reservada si no tapa las caras; si no, pediría la
        # configuración en cada latido porque «le faltan» cámaras)
        mine_cams = agent_cameras_q(s, ag).all()
        hidden = hidden_cameras(s, ag, mine_cams)
        mine = sorted(c.id for c in mine_cams if c.id not in hidden)
        live = [cid for cid in live if cid not in hidden]
        out = {"ok": True, "live": live, "rev": setting(s, "config_rev", "0"), "cameras": mine,
               "draining": bool(a.draining)}
        if a.user_id is not None:  # la app de un usuario: si llegó una alerta o alguien revisó una, se lo dice
            out["alerts_rev"] = alerts_rev(s)
            # ...y si a alguna alerta le llegó su clip (el de la máquina, a los segundos; el del grabador, que lo
            # reemplaza, a los minutos): la app vuelve a pedir la alerta que se está mirando. Va aparte de
            # `alerts_rev`: no cambia la lista ni los «Por revisar», y una app vieja lo ignora
            out["clips_rev"] = setting(s, "clips_rev", "0")
        return out

    @app.post("/api/agent/metrics")
    def agent_metrics(body: MetricsIn, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        """La PC central manda los cubos horarios de métricas (core/metrics.py); se reemplazan enteros."""
        saved = 0
        for b in body.buckets:
            c = s.get(Camera, b.camera_id)
            if not c or not agent_owns(ag, c):
                continue
            try:
                start = datetime.fromisoformat(b.bucket_start).replace(tzinfo=None, minute=0, second=0, microsecond=0)
            except ValueError:
                continue
            # una hora de verdad (hora del local: hasta 1 día de diferencia con la del servidor), no del año 9999 ni de
            # hace años; y un cubo de tamaño normal. Lo raro se saltea (sin dar error: no se traba la cola de la PC)
            if not utcnow() - timedelta(days=40) <= start <= utcnow() + timedelta(days=1):
                continue
            data = merge_bucket(empty_bucket(), b.data)  # normaliza claves y tipos (números, zonas, tamaños)
            if len(json.dumps(data)) > 64 * 1024:
                continue
            row = s.query(CameraMetric).filter_by(camera_id=c.id, bucket_start=start).first()
            if row is None:
                row = CameraMetric(client_id=c.client_id, camera_id=c.id, bucket_start=start)
                s.add(row)
            row.data, row.updated_at = data, utcnow()
            saved += 1
        s.commit()
        return {"ok": True, "saved": saved}

    @app.post("/api/agent/cameras/{cam_id}/live-url")
    def agent_live_url(cam_id: int, faces: bool = False, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        """URL firmada para que la PC central suba el cuadro en vivo directo al almacenamiento
        (sin pasar por el servidor: 1 cuadro por segundo mientras alguien mira)."""
        c = agent_camera(s, ag, cam_id)
        # identidad reservada: solo cuadros con las caras tapadas (`faces=1`), que van a otro archivo
        private = needs_faces(s, ag, c, "mandar el vivo")
        if private and not faces:
            raise HTTPException(409, "Esta cámara es de identidad reservada: el vivo va con las caras tapadas")
        try:
            return {"upload_url": storage.signed_upload_url(live_path(c, private)), "content_type": "image/jpeg"}
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/agent/events", status_code=201)
    def agent_event(meta: str = Form(...), snapshot: UploadFile = File(...),
                          ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        try:
            m = json.loads(meta)
            uuid = str(m["uuid"])
            cam = agent_camera(s, ag, int(m["camera_id"]))
            if m["type"] not in EVENT_TYPES:
                raise ValueError(f"tipo desconocido {m['type']}")
            if not uuid.isalnum() or len(uuid) > 40:
                raise ValueError("uuid inválido")
            source = m.get("source", "vivo")
            if source not in ("vivo", "importado", "alarma"):
                raise ValueError("source inválido")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422, f"Metadatos inválidos: {exc}") from exc
        if source != "importado" and needs_faces(s, ag, cam, "mandar alertas") and m.get("faces") is not True:
            # identidad reservada: una alerta que la máquina armó antes de enterarse (o del grabador, por una alarma)
            # tiene la foto y el clip sin tapar: no se guarda (la máquina no la reintenta)
            raise HTTPException(409, "Esta cámara es de identidad reservada: la alerta llegó sin las caras tapadas")
        import_id = None
        if source == "importado":
            imp = s.get(VideoImport, int(m.get("import_id") or 0))
            if not imp or imp.claimed_by != ag.id or imp.camera_id != cam.id:
                raise HTTPException(404, "Importación no encontrada para este agente")
            import_id = imp.id
        alarm = None
        if source == "alarma":
            alarm = s.get(Alarm, int(m.get("alarm_id") or 0))
            if not alarm or alarm.claimed_by != ag.id or alarm.camera_id != cam.id:
                raise HTTPException(404, "Alarma no encontrada para este agente")
        existing = s.query(Event).filter_by(uuid=uuid).first()
        if existing:
            return {"id": existing.id, "duplicate": True}
        # una cámara de verdad no da cientos de alertas por hora: un token robado no puede llenar la base y el
        # almacenamiento (la PC lo reintenta más tarde)
        recent = s.query(Event).filter(Event.camera_id == cam.id,
                                       Event.received_at >= utcnow() - timedelta(hours=1)).count()
        if recent >= MAX_EVENTS_PER_HOUR:
            raise HTTPException(429, "Demasiadas alertas de esta cámara en la última hora")
        data = snapshot.file.read(MAX_IMAGE + 1)
        if len(data) > MAX_IMAGE:
            raise HTTPException(413, "Imagen demasiado grande")
        snap_path = f"c{cam.client_id}/cam{cam.id}/{uuid}.jpg"
        try:
            storage.put(snap_path, data, "image/jpeg")
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc
        # lo que manda la PC, con tipos y largos de verdad (algo raro se descarta en vez de dar error o llenar la base)
        ev = Event(uuid=uuid, client_id=cam.client_id, camera_id=cam.id, source=source, import_id=import_id,
                   type=m["type"], severity=SEVERITY[m["type"]], zone=short_text(m.get("zone"), 120),
                   description=str(m.get("description", ""))[:500], track_id=int(finite(m.get("track_id")) or 0),
                   video_ts=finite(m.get("video_ts")) or 0.0, occurred_at=parse_occurred_at(m.get("occurred_at")),
                   features=clean_features(m.get("features")),
                   meta={"bbox": num_list(m.get("bbox"), 4), "frame_size": num_list(m.get("frame_size"), 2),
                         # la alerta dueña del clip en el que cae esta (la máquina las junta: el mismo video)
                         **({"clip_of": str(m["clip_of"])} if isinstance(m.get("clip_of"), str)
                            and m["clip_of"].isalnum() and len(m["clip_of"]) <= 40 else {}),
                         **({"alarm": {"id": alarm.id, "dvr_event": alarm.event_type, "triggers": alarm.triggers,
                                       "stats": clean_status(m.get("clip_stats") or {})
                                       if isinstance(m.get("clip_stats"), dict) else {}}} if alarm else {})},
                   score=finite(m.get("score")), alert=bool(m.get("alert", True)), snapshot_path=snap_path)
        s.add(ev)
        s.commit()
        if (ev.meta or {}).get("clip_of"):
            join_clip_group(s, ev)
            s.commit()
        # (una alerta que cae en el video de otra no avisa de nuevo: es el mismo clip para revisar)
        if ev.alert and source in ("vivo", "alarma") and ev.clip_group in (None, ev.id):
            operator_alerts.new_clip(s.get(Client, cam.client_id).name, cam.name, ev, data)
        return {"id": ev.id}

    def clip_file(ev: Event, replace: bool = False) -> str:
        """Dónde va el clip de una alerta. El del grabador, que llega después y reemplaza al de la máquina, va a otro
        archivo («-g»): así el anterior sigue entero hasta que el nuevo llegó, y nadie recibe el viejo de una copia
        guardada por el camino."""
        return f"c{ev.client_id}/cam{ev.camera_id}/{ev.uuid}{'-g' if replace else ''}.mp4"

    @app.post("/api/agent/events/{uuid}/clip-upload")
    def agent_clip_upload(uuid: str, body: ClipUploadIn | None = None, ag: Agent = Depends(current_agent),
                          s=Depends(db)) -> dict:
        ev = agent_event_or_404(s, ag, uuid)
        if body and body.replace and camera_private(s.get(Camera, ev.camera_id), s.get(Client, ev.client_id)):
            # identidad reservada: el clip del grabador tiene las caras a la vista; queda el de la máquina
            raise HTTPException(409, "Esta cámara es de identidad reservada: el clip del grabador no se usa")
        path = clip_file(ev, bool(body and body.replace))
        try:
            return {"upload_url": storage.signed_upload_url(path), "content_type": "video/mp4"}
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/agent/events/{uuid}/clip-done")
    def agent_clip_done(uuid: str, body: ClipDoneIn, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        """El clip de la alerta ya está en el almacenamiento. Con `replace` es el del grabador (15 dic: se le pide
        minutos después, cuando ya lo tiene), que reemplaza al que armó la máquina: el anterior se borra un rato
        después (`StaleFile`)."""
        ev = agent_event_or_404(s, ag, uuid)
        path = clip_file(ev, body.replace)
        if not storage.exists(path):
            raise HTTPException(409, "El clip no llegó al almacenamiento")
        old = ev.clip_path
        replaced = bool(old) and old != path
        ev.clip_path, ev.clip_source = path, body.source
        # (la versión cambia con el archivo: el mismo clip registrado dos veces, por un reintento, es el mismo; un
        # reemplazo de un clip registrado sin versión, de antes del 15 dic, pasa a 2: si no, la app usaría lo bajado)
        meta = {**(ev.meta or {}), "clip_rev": max(clip_rev(ev), 1) + 1 if replaced else max(1, clip_rev(ev))}
        if body.offset_s is not None:
            meta["clip_offset_s"] = round(body.offset_s, 2)
        elif replaced:
            meta.pop("clip_offset_s", None)  # (el segundo era del clip anterior: la app lo estima)
        ev.meta = meta
        s.flush()
        join_clip_group(s, ev)
        drop_now = False
        if replaced:  # el anterior se borra en 15 minutos (en la misma transacción: si no, quedaría para siempre)
            try:
                with s.begin_nested():
                    s.add(StaleFile(path=old))
            except Exception:  # noqa: BLE001 - (sin la tabla todavía: se borra ya, como antes)
                log.warning("No se pudo anotar el clip anterior de la alerta %s para borrarlo después", ev.id)
                drop_now = True
        s.commit()
        if drop_now:
            try:
                storage.remove([old])
            except Exception:  # noqa: BLE001
                log.warning("No se pudo borrar el clip anterior de la alerta %s", ev.id)
        # Lo que sigue no puede hacer fallar el pedido: el clip ya quedó, y la máquina lo reintentaría entero.
        try:  # (`clips_rev` del estado: la app de quien está mirando esta alerta la vuelve a pedir y ve el clip)
            set_setting(s, "clips_rev", secrets.token_hex(6))  # (un valor nuevo cada vez: dos a la vez no se pisan)
            s.commit()
        except Exception:  # noqa: BLE001
            s.rollback()
        return {"ok": True}

    # el navegador guarda 10 minutos a dónde llevaba el link de un clip (`redirect_to`): recién después se borra
    STALE_KEEP_S = 15 * 60

    def purge_stale_files(s, limit: int = 500) -> int:
        """Borra del almacenamiento los archivos que ya no usa nadie (el clip que armó la máquina, reemplazado por el
        del grabador hace más de 15 minutos). Lo llaman la revisión de cada 5 minutos y la limpieza diaria."""
        rows = (s.query(StaleFile).filter(StaleFile.at < utcnow() - timedelta(seconds=STALE_KEEP_S))
                .order_by(StaleFile.id).limit(limit).all())
        if not rows:
            return 0
        paths = {r.path for r in rows}
        # (por las dudas: un archivo que vuelve a ser el clip de una alerta no se borra, solo se olvida)
        in_use = {p for (p,) in s.query(Event.clip_path).filter(Event.clip_path.in_(sorted(paths)))}
        try:
            storage.remove(sorted(paths - in_use), strict=True)
        except StorageError as exc:  # quedan anotados: se prueba la vuelta siguiente
            s.rollback()
            log.warning("No se pudieron borrar los clips reemplazados (se reintenta): %s", exc)
            return 0
        s.query(StaleFile).filter(StaleFile.id.in_([r.id for r in rows])).delete(synchronize_session=False)
        s.commit()
        return len(paths - in_use)

    @app.post("/api/agent/cameras/{cam_id}/preview")
    def agent_preview(cam_id: int, image: UploadFile = File(...), faces: bool = False,
                      ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        c = s.get(Camera, cam_id)
        if c is None or not agent_owns(ag, c):
            watcher(s, ag)  # la app de un usuario del equipo, al ajustar una cámara, deja su imagen
            c = get_or_404(s, Camera, cam_id, "Cámara")
        # identidad reservada: solo una imagen con las caras tapadas (`faces=1`), y va a otro archivo (la de antes,
        # sin tapar, deja de mostrarse)
        private = needs_faces(s, ag, c, "guardar su imagen")
        if private and not faces:
            raise HTTPException(409, "Esta cámara es de identidad reservada: la imagen va con las caras tapadas")
        data = image.file.read(MAX_IMAGE + 1)
        if len(data) > MAX_IMAGE:
            raise HTTPException(413, "Imagen demasiado grande")
        path = private_path(preview_file(c)) if private else preview_file(c)
        storage.put(path, data, "image/jpeg")
        if private and c.preview_path != path:
            # la primera imagen tapada de una cámara que pasó a identidad reservada: las de antes (sin tapar: la
            # imagen y el cuadro del vivo) ya no se muestran y se borran del almacenamiento
            try:
                storage.remove([preview_file(c), live_path(c)])
            except StorageError as exc:
                log.warning("No se pudieron borrar las imágenes sin tapar de la cámara %s: %s", c.id, exc)
        c.preview_path, c.preview_at = path, utcnow()
        s.commit()
        return {"ok": True}

    @app.get("/api/agent/jobs")
    def agent_next_job(ag: Agent = Depends(current_agent), s=Depends(db)):
        """Entrega al agente el próximo video importado de su cliente para analizar."""
        if not ag.process_imports:
            return Response(status_code=204)
        stale = utcnow() - STALE_CLAIM
        mine = agent_cameras_q(s, ag).with_entities(Camera.id)
        candidates = (s.query(VideoImport)
                      .filter(VideoImport.camera_id.in_(mine),
                              or_(VideoImport.status == "en_cola",
                                  (VideoImport.status == "procesando") & (VideoImport.claimed_at < stale)))
                      .order_by(VideoImport.id).limit(5).all())
        for imp in candidates:
            prev_status, prev_claim = imp.status, imp.claimed_at
            res = s.execute(update(VideoImport)
                            .where(VideoImport.id == imp.id, VideoImport.status == prev_status,
                                   (VideoImport.claimed_at == prev_claim) if prev_claim else VideoImport.claimed_at.is_(None))
                            .values(status="procesando", claimed_by=ag.id, claimed_at=utcnow(), progress=0.0, error=None))
            s.commit()
            if res.rowcount != 1:
                continue  # otro agente lo tomó primero
            old = s.query(Event).filter_by(import_id=imp.id).all()  # restos de un intento anterior
            delete_event_media(old)
            for e in old:
                s.delete(e)
            s.commit()
            cam = s.get(Camera, imp.camera_id)
            client = s.get(Client, imp.client_id)
            return {"import_id": imp.id, "filename": imp.filename,
                    "download_url": storage.signed_download_url(imp.storage_path, 6 * 3600),
                    "recorded_at": imp.recorded_at.isoformat() if imp.recorded_at else None,
                    "timezone": client.timezone,
                    "camera": {"id": cam.id, "name": cam.name, "detector": cam.detector,
                               "process_fps": cam.process_fps, "analysis": camera_analysis(cam, theft=theft_specs(s))},
                    "filter_model": model_spec(s, imp.client_id)}
        return Response(status_code=204)

    def claimed_import(s, ag: Agent, iid: int) -> VideoImport:
        imp = s.get(VideoImport, iid)
        if not imp or imp.claimed_by != ag.id or imp.status != "procesando":
            raise HTTPException(409, "Esta importación ya no está asignada a este agente")
        return imp

    @app.post("/api/agent/imports/{iid}/progress")
    def agent_import_progress(iid: int, body: ProgressIn, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        imp = claimed_import(s, ag, iid)
        imp.progress, imp.claimed_at = round(body.progress, 3), utcnow()
        s.commit()
        return {"ok": True}

    @app.post("/api/agent/imports/{iid}/done")
    def agent_import_done(iid: int, body: DoneIn, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        imp = claimed_import(s, ag, iid)
        imp.status, imp.progress, imp.duration_s = "listo", 1.0, body.duration_s
        s.commit()
        return {"ok": True}

    @app.post("/api/agent/imports/{iid}/fail")
    def agent_import_fail(iid: int, body: FailIn, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        imp = claimed_import(s, ag, iid)
        imp.status, imp.error = "error", body.error
        s.commit()
        return {"ok": True}

    # ------------------------------------------------------------ alarmas de Hik-Partner Pro
    hpp_sign_secret = st.hpp_sign_secret or st.hpp_secret_key

    def hpp_client() -> hpp.HppClient:
        if not (st.hpp_app_key and st.hpp_secret_key):
            raise HTTPException(503, "Falta configurar HPP_APP_KEY y HPP_SECRET_KEY en Vercel")
        return hpp.HppClient(st.hpp_app_key, st.hpp_secret_key)

    # clave propia en la dirección que se registra en HPP: la firma de HPP solo cubre la hora y el lote (no el cuerpo) y
    # el GET de validación firma lo que le pidan, así que sin esta clave cualquiera podía inventar alarmas
    hook_key = hmac.new(box.secret.encode(), b"hpp-webhook", "sha256").hexdigest()[:32]
    app.state.hook_key = hook_key

    def webhook_url() -> str:
        if not st.public_url:
            raise HTTPException(503, "Falta PUBLIC_URL (la dirección pública del panel)")
        return st.public_url.rstrip("/") + "/api/hpp/webhook?k=" + hook_key

    def check_hook_key(k: str) -> None:
        if not secrets.compare_digest((k or "").encode(), hook_key.encode()):
            raise HTTPException(404, "Not Found")

    def alarm_dict(a: Alarm, cam_name: str | None = None, client_name: str | None = None) -> dict:
        return {"id": a.id, "client_id": a.client_id, "client_name": client_name, "camera_id": a.camera_id,
                "camera_name": cam_name, "device_serial": a.device_serial, "channel": a.channel, "source": a.source,
                "event_type": a.event_type, "target": a.target, "first_at": iso(a.first_at),
                "last_at": iso(a.last_at), "triggers": a.triggers, "status": a.status, "attempts": a.attempts,
                "error": a.error, "stats": a.stats or {}, "event_id": a.event_id, "received_at": iso(a.received_at)}

    def ingest_alarm(s, al: hpp.HppAlarm) -> str:
        """Guarda una alarma recibida. Devuelve qué se hizo con ella."""
        serial = al.device_serial.strip().upper()
        cam = (s.query(Camera).filter(Camera.hpp_serial == serial, Camera.channel == al.channel)
               .order_by(Camera.id).first())
        client = s.get(Client, cam.client_id) if cam else None
        occurred = al.occurred_utc(client.timezone if client else st.alarm_timezone)
        if cam is not None:
            if not cam.enabled or (cam.mode or "vivo") != "alarmas":
                return "ignorada"
            if al.event_type not in alarm_cfg_of(cam)["event_types"]:
                return "ignorada"
        elif al.event_type not in hpp.VIDEO_EVENT_TYPES:
            return "ignorada"
        return store_alarm(s, cam, serial, al.channel, al.event_type, occurred, al.target, al.raw,
                           dedup_key=f"{serial}:{al.channel}:{al.event_type}:{al.trigger_time}", source="hpp")

    def store_alarm(s, cam: Camera | None, serial: str, channel: int, event_type: str, occurred: datetime,
                    target: str | None, raw: dict, dedup_key: str, source: str) -> str:
        """Guarda una alarma (de HPP o del propio grabador) agrupando los disparos seguidos."""
        if target and target.lower() not in ("human", "person", "persona"):
            return "no_persona_dvr"  # el propio equipo (AcuSense / SMD) dice que fue un vehículo u otra cosa
        if cam is not None and not {"hurto", "violencia"} & set(camera_plans(cam, s.get(Client, cam.client_id))):
            # las alarmas solo sirven para buscar hurtos (o agresiones): esta cámara no los mide («Qué mide»)
            return "no_mide_hurto"
        if cam is not None and camera_private(cam, s.get(Client, cam.client_id)):
            # identidad reservada: el clip de una alarma se baja del grabador, con las caras a la vista. Esa cámara
            # solo da alertas analizada en vivo (la máquina tapa las caras)
            return "identidad_reservada"
        status = "pendiente" if cam else "sin_camara"
        merge = timedelta(seconds=st.alarm_merge_seconds)
        q = s.query(Alarm).filter(Alarm.device_serial == serial, Alarm.channel == channel,
                                  Alarm.status == status, Alarm.last_at >= occurred - merge,
                                  Alarm.first_at <= occurred + merge,
                                  Alarm.first_at >= occurred - timedelta(seconds=st.alarm_max_window_seconds))
        prev = q.order_by(Alarm.id.desc()).first()
        if prev is not None:  # disparos seguidos: una sola alarma con una ventana más larga
            prev.first_at, prev.last_at = min(prev.first_at, occurred), max(prev.last_at, occurred)
            prev.triggers += 1
            if event_type != prev.event_type and event_type not in prev.event_type:
                prev.event_type = (prev.event_type + "+" + event_type)[:40]
            s.commit()
            return "agrupada"
        a = Alarm(dedup_key=dedup_key[:160], client_id=cam.client_id if cam else None,
                  camera_id=cam.id if cam else None, device_serial=serial, channel=channel,
                  event_type=event_type, target=target, first_at=occurred, last_at=occurred, status=status,
                  raw=raw, source=source)
        s.add(a)
        try:
            s.commit()
        except IntegrityError:  # reenvío de la misma alarma
            s.rollback()
            return "duplicada"
        return "nueva" if cam else "sin_camara"

    @app.post("/api/agent/alarms", status_code=201)
    def agent_device_alarm(body: DeviceAlarmIn, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        """El agente avisa una alarma que le mandó el propio grabador (modo alarmas_equipo)."""
        cam = agent_camera(s, ag, body.camera_id)
        listens = (cam.mode or "vivo") == "alarmas_equipo" or (cam.off_hours == "alarmas" and cam.brand != "hikconnect")
        if not listens or not cam.enabled:
            raise HTTPException(409, "La cámara no está en modo «alarmas del propio grabador»")
        if body.event_type not in alarm_cfg_of(cam)["event_types"]:
            return {"result": "ignorada"}
        client = s.get(Client, cam.client_id)
        occurred = hpp.parse_device_time(body.occurred_at, client.timezone)
        serial = cam.hpp_serial or f"CAM{cam.id}"
        result = store_alarm(s, cam, serial, cam.channel, body.event_type, occurred, body.target,
                             {"brand": cam.brand, **clean_status(body.raw or {})}, dedup_key=f"equipo:{cam.id}:{body.event_type}:{body.occurred_at}",
                             source="equipo")
        return {"result": result}

    @app.get("/api/hpp/webhook")
    def hpp_webhook_check(k: str = "", x_hook_batch_id: str = Header(""), x_hook_timestamp: str = Header("")):
        """HPP valida la URL al registrarla: espera la firma en el encabezado X-Hook-Signature."""
        check_hook_key(k)
        if not hpp_sign_secret:
            raise HTTPException(503, "Hik-Partner Pro no configurado")
        return Response(status_code=200, headers={
            "X-Hook-Signature": hpp.sign(hpp_sign_secret, x_hook_timestamp, x_hook_batch_id)})

    @app.post("/api/hpp/webhook")
    async def hpp_webhook(request: Request, k: str = "", x_hook_batch_id: str = Header(""),
                          x_hook_timestamp: str = Header(""), x_hook_signature: str = Header("")):
        check_hook_key(k)
        if not hpp_sign_secret:
            raise HTTPException(503, "Hik-Partner Pro no configurado")
        if not hpp.verify(hpp_sign_secret, x_hook_timestamp, x_hook_batch_id, x_hook_signature):
            raise HTTPException(401, "Firma inválida")
        try:
            body = json.loads(await request.body())
        except ValueError as exc:
            raise HTTPException(400, "JSON inválido") from exc
        _, messages = hpp.extract_messages(body)
        result: Counter = Counter()
        with Session() as s:
            for msg in messages[:500]:
                al = hpp.parse_message(msg)
                if al is None:
                    result["sin_datos"] += 1
                    continue
                try:
                    result[ingest_alarm(s, al)] += 1
                except Exception:
                    log.exception("No se pudo guardar una alarma de HPP")
                    s.rollback()
                    result["error"] += 1
        if result.get("sin_datos"):
            log.info("Webhook HPP con mensajes no reconocidos: %s", json.dumps(body)[:1000])
        return {"ok": True, **result}

    @app.get("/api/hpp/status")
    def hpp_status(check: bool = False, _: User = Depends(staff), s=Depends(db)) -> dict:
        last = s.query(Alarm).order_by(Alarm.id.desc()).first()
        d = {"configured": bool(st.hpp_app_key and st.hpp_secret_key), "webhook_url":
             (st.public_url.rstrip("/") + "/api/hpp/webhook?k=…") if st.public_url else None,
             "last_alarm_at": iso(last.received_at) if last else None,
             "cameras": s.query(Camera).filter(Camera.mode == "alarmas").count()}
        if check and d["configured"]:
            try:
                d["remote"] = hpp_client().webhook_config()
            except (hpp.HppError, httpx.HTTPError) as exc:
                d["error"] = str(exc)
        return d

    @app.post("/api/hpp/setup")
    def hpp_setup(body: HppSetupIn, _: User = Depends(admin_only), s=Depends(db)) -> dict:
        """Registra el webhook en HPP y suscribe los DVR de las cámaras en modo alarmas."""
        serials = sorted({c.hpp_serial for c in s.query(Camera).filter(Camera.hpp_serial.isnot(None))})
        if not serials and not body.all_devices:
            raise HTTPException(422, "No hay cámaras con número de serie de HPP; cargalas o suscribí todos los equipos")
        try:
            hpp_client().setup_webhook(webhook_url(), st.hpp_sign_secret, None if body.all_devices else serials)
        except (hpp.HppError, httpx.HTTPError) as exc:
            raise HTTPException(502, f"Hik-Partner Pro: {exc}") from exc
        return {"ok": True, "webhook_url": webhook_url(), "serials": None if body.all_devices else serials}

    @app.get("/api/hpp/devices")
    def hpp_devices(_: User = Depends(staff), s=Depends(db)) -> list[dict]:
        """Equipos y canales de la cuenta HPP, para dar de alta las cámaras sin tipear series."""
        hc = hpp_client()
        known = {(c.hpp_serial, c.channel): c.id for c in s.query(Camera).filter(Camera.hpp_serial.isnot(None))}
        out = []
        try:
            for d in hc.devices()[:60]:
                serial = str(d.get("deviceSerial") or "").upper()
                chans = []
                if d.get("deviceCategory") in (None, 1, 2, 7):  # cámaras, NVR/DVR y domos
                    try:
                        chans = [{"channel": int(c.get("channelNo") or 1), "name": c.get("channelName"),
                                  "online": c.get("status") == 1,
                                  "camera_id": known.get((serial, int(c.get("channelNo") or 1)))}
                                 for c in hc.channels(serial)]
                    except hpp.HppError as exc:
                        chans = [{"error": str(exc)}]
                out.append({"serial": serial, "name": d.get("deviceName"), "model": d.get("deviceType"),
                            "online": d.get("deviceOnlineStatus") == 1, "channels": chans})
        except (hpp.HppError, httpx.HTTPError) as exc:
            raise HTTPException(502, f"Hik-Partner Pro: {exc}") from exc
        return out

    @app.get("/api/alarms")
    def list_alarms(status: str | None = None, client_id: int | None = None, camera_id: int | None = None,
                    limit: int = Query(100, ge=1, le=500), _: User = Depends(staff), s=Depends(db)) -> dict:
        conds = []
        if status:
            conds.append(Alarm.status == status)
        if client_id is not None:
            conds.append(Alarm.client_id == client_id)
        if camera_id is not None:
            conds.append(Alarm.camera_id == camera_id)
        rows = s.execute(select(Alarm, Camera.name, Client.name).outerjoin(Camera, Camera.id == Alarm.camera_id)
                         .outerjoin(Client, Client.id == Alarm.client_id).where(*conds)
                         .order_by(Alarm.id.desc()).limit(limit)).all()
        since = utcnow() - timedelta(days=7)
        cq = select(Alarm.status, func.count()).where(Alarm.received_at >= since)
        if client_id is not None:
            cq = cq.where(Alarm.client_id == client_id)
        counts = dict(s.execute(cq.group_by(Alarm.status)).all())
        return {"items": [alarm_dict(a, cn, kn) for a, cn, kn in rows], "counts_7d": counts}

    @app.post("/api/alarms/{aid}/retry")
    def retry_alarm(aid: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        a = get_or_404(s, Alarm, aid, "Alarma")
        if a.camera_id is None:
            cam = (s.query(Camera).filter(Camera.hpp_serial == a.device_serial, Camera.channel == a.channel)
                   .order_by(Camera.id).first())
            if not cam:
                raise HTTPException(409, "Todavía no hay una cámara con esa serie y canal")
            a.camera_id, a.client_id = cam.id, cam.client_id
        if a.status in ("procesando", "con_persona"):
            raise HTTPException(409, "Esa alarma ya fue analizada o se está analizando")
        a.status, a.attempts, a.error, a.claimed_by, a.claimed_at = "pendiente", 0, None, None, None
        s.commit()
        return alarm_dict(a)

    @app.get("/api/agent/alarms/next")
    def agent_next_alarm(ag: Agent = Depends(current_agent), s=Depends(db)):
        """Entrega a la PC central la próxima alarma lista para bajar su tramo de video."""
        now = utcnow()
        mine = agent_cameras_q(s, ag).filter(or_(Camera.mode.in_(("alarmas", "alarmas_equipo")), Camera.off_hours == "alarmas"),
                                             Camera.enabled.is_(True))
        cams = {c.id: c for c in mine}
        if not cams:
            return Response(status_code=204)
        stale = now - STALE_CLAIM
        candidates = (s.query(Alarm)
                      .filter(Alarm.camera_id.in_(list(cams)),
                              or_(Alarm.status == "pendiente",
                                  (Alarm.status == "procesando") & (Alarm.claimed_at < stale)))
                      .order_by(Alarm.first_at).limit(20).all())
        for a in candidates:
            cam = cams[a.camera_id]
            cfg = alarm_cfg_of(cam)
            if a.last_at + timedelta(seconds=cfg["post_seconds"] + st.alarm_ready_delay_seconds) > now:
                continue  # todavía se está grabando el "después"
            if a.attempts >= 3:
                a.status, a.error = "error", a.error or "Se agotaron los intentos"
                s.commit()
                continue
            prev_status, prev_claim = a.status, a.claimed_at
            res = s.execute(update(Alarm)
                            .where(Alarm.id == a.id, Alarm.status == prev_status,
                                   (Alarm.claimed_at == prev_claim) if prev_claim else Alarm.claimed_at.is_(None))
                            .values(status="procesando", claimed_by=ag.id, claimed_at=now, attempts=a.attempts + 1))
            s.commit()
            if res.rowcount != 1:
                continue
            client = s.get(Client, cam.client_id)
            tz = ZoneInfo(client.timezone)
            start = (a.first_at - timedelta(seconds=cfg["pre_seconds"])).replace(tzinfo=timezone.utc).astimezone(tz)
            end = (a.last_at + timedelta(seconds=cfg["post_seconds"])).replace(tzinfo=timezone.utc).astimezone(tz)
            return {"alarm_id": a.id, "event_type": a.event_type, "triggers": a.triggers,
                    "start": start.isoformat(), "end": end.isoformat(),
                    "camera": agent_camera_cfg(cam, client, theft_specs(s)),
                    "filter_model": model_spec(s, cam.client_id)}
        return Response(status_code=204)

    def claimed_alarm(s, ag: Agent, aid: int) -> Alarm:
        a = s.get(Alarm, aid)
        if not a or a.claimed_by != ag.id or a.status != "procesando":
            raise HTTPException(409, "Esta alarma ya no está asignada a este agente")
        return a

    @app.post("/api/agent/alarms/{aid}/done")
    def agent_alarm_done(aid: int, body: AlarmDoneIn, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        a = claimed_alarm(s, ag, aid)
        if body.result == "con_persona":
            ev = s.query(Event).filter_by(uuid=body.event_uuid or "").first()
            if not ev or ev.camera_id != a.camera_id:
                raise HTTPException(422, "Falta el evento de la alarma")
            a.event_id = ev.id
        # solo números (cuadros, cuadros con persona…): lo muestran la web y la app (antes un texto entraba como HTML)
        stats = {k: v for k, v in list((body.stats or {}).items())[:20]
                 if isinstance(k, str) and STATUS_KEY.match(k) and finite(v) is not None}
        a.status, a.stats, a.error = body.result, stats, None
        s.commit()
        return {"ok": True}

    @app.post("/api/agent/alarms/{aid}/fail")
    def agent_alarm_fail(aid: int, body: AlarmFailIn, ag: Agent = Depends(current_agent), s=Depends(db)) -> dict:
        a = claimed_alarm(s, ag, aid)
        a.error = body.error
        a.status = "pendiente" if body.retry and a.attempts < 3 else "error"
        a.claimed_by = a.claimed_at = None
        s.commit()
        return {"ok": True, "status": a.status}

    # ------------------------------------------------------------ eventos
    @app.get("/api/events")
    def list_events(client_id: int | None = None, camera_id: int | None = None, type: str | None = None,
                    label: str | None = None,
                    source: Literal["vivo", "importado", "alarma", "prueba", "ajuste"] | None = None,
                    alert: bool | None = None, since: datetime | None = None, until: datetime | None = None,
                    import_id: int | None = None, order: Literal["reciente", "antiguo"] = "reciente",
                    limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), agrupar: bool = True,
                    user: User = Depends(sees_alerts), s=Depends(db)) -> dict:
        """Las alertas, de a una por video (`agrupar`): las que llevan el mismo clip van como la primera de ellas que
        entra en el filtro, con `group` (todas las de ese video). `total` cuenta videos."""
        client_id = scope_client(user, client_id)
        conds = []
        if client_id is not None:
            conds.append(Event.client_id == client_id)
        # (el operador ve las alertas de todos los clientes, como el admin: desde la app 1.18 ya no se le asignan
        # cámaras, y con el filtro de «sus cámaras» la pestaña Alertas le quedaba vacía)
        if camera_id is not None:
            conds.append(Event.camera_id == camera_id)
        if type:
            conds.append(Event.type == type)
        else:
            conds.append(Event.type.notin_(RETIRED_TYPES))
        if label == "sin_etiqueta":
            conds.append(Event.label.is_(None))
        elif label:
            conds.append(Event.label == label)
        if source and not (source == "ajuste" and user.role == "cliente"):
            conds.append(Event.source == source)
        else:  # los ejemplos de entrenamiento de «Ajustar…» no son alertas: solo se listan si se piden
            conds.append(Event.source != "ajuste")
        if alert is not None:
            conds.append(Event.alert == alert)
        if since:
            conds.append(Event.occurred_at >= _naive_utc(since))
        if until:
            conds.append(Event.occurred_at <= _naive_utc(until))
        if import_id is not None:
            conds.append(Event.import_id == import_id)
        if agrupar:  # una fila por video: la primera alerta de cada grupo que entra en el filtro
            first = func.row_number().over(partition_by=func.coalesce(Event.clip_group, -Event.id),
                                           order_by=(Event.occurred_at, Event.id)).label("n")
            picked = select(Event.id.label("eid"), first).where(*conds).subquery()
            total = s.scalar(select(func.count()).select_from(picked).where(picked.c.n == 1)) or 0
            conds = [Event.id.in_(select(picked.c.eid).where(picked.c.n == 1))]
        else:
            total = s.scalar(select(func.count()).select_from(Event).where(*conds)) or 0
        ordering = (Event.occurred_at.desc(), Event.id.desc()) if order == "reciente" else (Event.occurred_at, Event.id)
        rows = s.execute(select(Event, Camera.name, Client.name).join(Camera, Camera.id == Event.camera_id)
                         .join(Client, Client.id == Event.client_id).where(*conds)
                         .order_by(*ordering).limit(limit).offset(offset)).all()
        items = with_groups(s, [(e, event_dict(e, cn, kn, user)) for e, cn, kn in rows])
        return {"items": items, "total": total, "limit": limit, "offset": offset}

    @app.post("/api/events/manual", status_code=201)
    def manual_event(meta: str = Form(...), snapshot: UploadFile = File(...), user: User = Depends(staff),
                     s=Depends(db)) -> dict:
        """Evento creado desde la pestaña Prueba (análisis en el navegador de la pantalla de HPP).
        Devuelve una URL firmada para subir el clip grabado; después se llama a clip-done."""
        try:
            m = json.loads(meta)
            cam = get_or_404(s, Camera, int(m["camera_id"]), "Cámara")
            etype = m.get("type") if m.get("type") in EVENT_TYPES else "alarma_dvr"
            ext = m.get("ext") if m.get("ext") in ("webm", "mp4") else "webm"
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422, f"Metadatos inválidos: {exc}") from exc
        if camera_private(cam, s.get(Client, cam.client_id)):  # (la foto y el clip vendrían con las caras a la vista)
            raise HTTPException(409, f"«{cam.name}» es de identidad reservada: sus alertas las arma solo la máquina, "
                                     "con las caras tapadas")
        data = snapshot.file.read(5 * 1024 * 1024 + 1)
        if len(data) > 5 * 1024 * 1024:
            raise HTTPException(413, "Imagen demasiado grande")
        uid = secrets.token_hex(16)
        snap_path = f"c{cam.client_id}/cam{cam.id}/{uid}.jpg"
        clip_path = f"c{cam.client_id}/cam{cam.id}/{uid}.{ext}"
        try:
            storage.put(snap_path, data, "image/jpeg")
            upload_url = storage.signed_upload_url(clip_path)
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc
        ev = Event(uuid=uid, client_id=cam.client_id, camera_id=cam.id, source="prueba", type=etype,
                   severity=SEVERITY[etype], zone=short_text(m.get("zone"), 120),
                   description=str(m.get("description", "Prueba desde la pantalla"))[:500],
                   occurred_at=parse_occurred_at(m.get("occurred_at")),
                   features=clean_features(m.get("features")),
                   meta={"bbox": num_list(m.get("bbox"), 4), "frame_size": num_list(m.get("frame_size"), 2), "prueba": True,
                         "clip_path": clip_path}, score=None, alert=True, snapshot_path=snap_path)
        s.add(ev)
        s.commit()
        return {**event_dict(ev, cam.name, s.get(Client, cam.client_id).name), "upload_url": upload_url,
                "content_type": "video/webm" if ext == "webm" else "video/mp4"}

    @app.post("/api/events/{eid}/clip-done")
    def manual_clip_done(eid: int, body: ManualClipIn, _: User = Depends(staff), s=Depends(db)) -> dict:
        e = get_or_404(s, Event, eid, "Evento")
        path = (e.meta or {}).get("clip_path") if e.source == "prueba" else None
        if not path:
            raise HTTPException(409, "Este evento no espera un clip")
        if not storage.exists(path):
            raise HTTPException(409, "El clip no llegó al almacenamiento")
        e.clip_path, e.clip_source = path, "prueba"
        s.commit()
        return event_dict(e, s.get(Camera, e.camera_id).name, s.get(Client, e.client_id).name)

    @app.get("/api/events/{eid}")
    def get_event(eid: int, user: User = Depends(sees_alerts), s=Depends(db)) -> dict:
        e = get_or_404(s, Event, eid, "Evento")
        event_visible(user, e)
        return with_groups(s, [(e, event_dict(e, s.get(Camera, e.camera_id).name, s.get(Client, e.client_id).name,
                                              user))])[0]

    @app.patch("/api/events/{eid}")
    def label_event(eid: int, body: LabelIn, user: User = Depends(labels_alerts), s=Depends(db)) -> dict:
        """Etiqueta la alerta y, si lleva el mismo video que otras, a todas (se revisa el video una vez)."""
        e = get_or_404(s, Event, eid, "Evento")
        targets = s.query(Event).filter(Event.clip_group == e.clip_group).all() if e.clip_group else [e]
        when = utcnow()
        for t in targets:
            t.label, t.note = body.label, body.note
            t.labeled_by, t.labeled_at = (user.id, when) if body.label else (None, None)
        s.commit()
        return with_groups(s, [(e, event_dict(e, s.get(Camera, e.camera_id).name, s.get(Client, e.client_id).name))])[0]

    @app.get("/api/events/{eid}/snapshot")
    def event_snapshot(eid: int, user: User = Depends(sees_alerts), s=Depends(db)):
        e = get_or_404(s, Event, eid, "Evento")
        event_visible(user, e)
        return redirect_to(e.snapshot_path)

    @app.get("/api/events/{eid}/clip")
    def event_clip(eid: int, user: User = Depends(sees_alerts), s=Depends(db)):
        e = get_or_404(s, Event, eid, "Evento")
        event_visible(user, e)
        return redirect_to(e.clip_path)

    # ------------------------------------------------------------ avisos al cliente
    def local_dt(dt: datetime, tz: str) -> datetime:
        try:
            from zoneinfo import ZoneInfo
            return dt.replace(tzinfo=timezone.utc).astimezone(ZoneInfo(tz))
        except Exception:
            return dt

    def default_message(ev: Event, cam_name: str, client: Client) -> str:
        when = local_dt(ev.occurred_at, client.timezone).strftime("%d/%m/%Y %H:%M")
        what = {"agresion": "una posible situación de violencia o acoso",
                "caida": "una persona en el piso (posible agresión o caída)",
                "intimidacion": "una posible situación de intimidación"}.get(
            ev.type, "una situación sospechosa (posible hurto)")
        return (f"Detectamos {what} en la cámara «{cam_name}» "
                f"el {when}. Te compartimos el clip para que lo revises.")

    @app.post("/api/events/{eid}/report", status_code=201)
    def send_report(eid: int, body: ReportIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        ev = get_or_404(s, Event, eid, "Evento")
        if not ev.clip_path:
            raise HTTPException(409, "El evento todavía no tiene clip para enviar")
        client = s.get(Client, ev.client_id)
        cam = s.get(Camera, ev.camera_id)
        message = (body.message or "").strip() or default_message(ev, cam.name, client)
        token = secrets.token_urlsafe(24)
        days = body.expires_days or st.report_link_days
        rep = ClientReport(event_id=ev.id, client_id=ev.client_id, public_token=token, message=message,
                           sent_by=user.id, sent_at=utcnow(), expires_at=utcnow() + timedelta(days=days))
        s.add(rep)
        s.commit()
        # la miniatura solo se usa si se va a enviar por Telegram
        wants = set(body.channels) if body.channels is not None else set(notifier.available(client))
        snapshot = None
        if ev.snapshot_path and "telegram" in wants and "telegram" in notifier.available(client):
            try:
                snapshot = storage.get(ev.snapshot_path)
            except Exception:
                snapshot = None
        channels, delivery, status = notifier.send(client, cam.name, ev, message, report_link(token),
                                                    snapshot, body.channels)
        rep.channels, rep.delivery, rep.status = channels, delivery, status
        s.commit()
        return report_dict(rep, for_client=False, ev=ev, cam_name=cam.name, client_name=client.name)

    @app.get("/api/reports")
    def list_reports(client_id: int | None = None, limit: int = Query(50, ge=1, le=200),
                     offset: int = Query(0, ge=0), user: User = Depends(sees_alerts), s=Depends(db)) -> dict:
        client_id = scope_client(user, client_id)
        conds = []
        if client_id is not None:
            conds.append(ClientReport.client_id == client_id)
        total = s.scalar(select(func.count()).select_from(ClientReport).where(*conds)) or 0
        rows = s.execute(select(ClientReport, Event, Camera.name, Client.name)
                         .join(Event, Event.id == ClientReport.event_id)
                         .join(Camera, Camera.id == Event.camera_id)
                         .join(Client, Client.id == ClientReport.client_id).where(*conds)
                         .order_by(ClientReport.sent_at.desc(), ClientReport.id.desc())
                         .limit(limit).offset(offset)).all()
        for_client = user.role == "cliente"
        return {"items": [report_dict(r, for_client, ev, cn, kn) for r, ev, cn, kn in rows],
                "total": total, "limit": limit, "offset": offset}

    @app.delete("/api/reports/{rid}", status_code=204)
    def revoke_report(rid: int, _: User = Depends(staff), s=Depends(db)) -> None:
        r = get_or_404(s, ClientReport, rid, "Aviso")
        s.delete(r)
        s.commit()

    # --- vista pública del clip (sin login, por link con token; solo lectura) ---
    def _report_by_token(s, token: str) -> ClientReport:
        r = s.query(ClientReport).filter_by(public_token=token).first()
        if not r:
            raise HTTPException(404, "El enlace no existe")
        if r.expires_at < utcnow():
            raise HTTPException(410, "El enlace venció")
        return r

    @app.get("/api/r/{token}")
    def public_report(token: str, s=Depends(db)) -> dict:
        r = _report_by_token(s, token)
        if not r.viewed_at:
            r.viewed_at = utcnow()
            s.commit()
        ev = s.get(Event, r.event_id)
        cam = s.get(Camera, ev.camera_id) if ev else None
        client = s.get(Client, r.client_id)
        return {"client_name": client.name if client else "", "camera_name": cam.name if cam else "",
                "message": r.message, "occurred_at": iso(ev.occurred_at) if ev else None,
                "has_clip": bool(ev and ev.clip_path), "has_snapshot": bool(ev and ev.snapshot_path),
                "tag": notice_tag(ev.type if ev else None)}

    @app.get("/api/r/{token}/clip")
    def public_report_clip(token: str, s=Depends(db)):
        r = _report_by_token(s, token)
        ev = s.get(Event, r.event_id)
        return redirect_to(ev.clip_path if ev else None, public=True)

    @app.get("/api/r/{token}/snapshot")
    def public_report_snapshot(token: str, s=Depends(db)):
        r = _report_by_token(s, token)
        ev = s.get(Event, r.event_id)
        return redirect_to(ev.snapshot_path if ev else None, public=True)

    @app.get("/api/metrics")
    def metrics(client_id: int | None = None, days: int = Query(1, ge=1, le=90), camera_id: int | None = None,
                user: User = Depends(current_user), s=Depends(db)) -> dict:
        """Resumen de métricas de un cliente: totales del período, por día, por hora y por cámara.
        Las horas son las del local (los cubos ya vienen en hora local)."""
        client_id = scope_client(user, client_id)
        if client_id is None:
            raise HTTPException(422, "Falta client_id")
        client = get_or_404(s, Client, client_id, "Cliente")
        today = datetime.now(ZoneInfo(client.timezone)).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
        m = metrics_summary(s, client, today - timedelta(days=days - 1), today, camera_id)
        if user.role == "cliente":  # lo que falta configurar es para el equipo: el cliente ve solo lo que ya se mide
            m["check"] = {"has": m["check"]["has"]}
        return {**m, "days": days}

    def metrics_summary(s, client: Client, since: datetime, until: datetime, camera_id: int | None = None) -> dict:
        """Métricas de un cliente entre dos días (inclusive, hora del local): totales, por día, por hora y por
        cámara. La usan /api/metrics y el reporte en PDF."""
        q = s.query(CameraMetric).filter(CameraMetric.client_id == client.id, CameraMetric.bucket_start >= since,
                                         CameraMetric.bucket_start < until + timedelta(days=1))
        if camera_id is not None:
            q = q.filter(CameraMetric.camera_id == camera_id)
        if q.count() > MAX_SUMMARY_ROWS:  # un año de muchas cámaras: pasa los 60 s de Vercel y carga la base
            raise HTTPException(422, "Es un período muy largo para tantas cámaras: pedí menos días")
        rows = q.all()
        own = plans_of(client)
        cams, measures, cam_zones, cam_on = {}, {}, {}, {}
        for cid, name, saved, zones, enabled in s.query(Camera.id, Camera.name, Camera.plans, Camera.zones,
                                                        Camera.enabled).filter(Camera.client_id == client.id):
            cams[cid], measures[cid], cam_zones[cid], cam_on[cid] = name, pick_plans(saved, own), zones or [], enabled
        total = empty_bucket()
        by_day: dict[str, dict] = {}
        by_hour: dict[int, dict] = {}
        by_cam: dict[int, dict] = {}
        # los vehículos de antes del 19 dic se contaban uno por cada número de seguimiento y en todas las cámaras
        # (cientos de veces de más): esos cubos no suman vehículos. `station`: desde cuándo hay conteo que vale
        # (paradas en los surtidores) y si en el período quedó afuera algo del método viejo
        station_from, old_vehicles = None, False
        for r in rows:
            if "estacion" not in measures.get(r.camera_id, own):
                continue
            if station_ok(r.data):
                station_from = r.bucket_start if station_from is None else min(station_from, r.bucket_start)
            elif any((r.data or {}).get(k) for k in VEHICLE_KEYS):
                old_vehicles = True
        # cada cámara suma solo lo que mide: la de afuera no cuenta gente si el cliente mide eso con otra
        restricted = [(r, restrict_bucket(without_old_vehicles(r.data), own, measures.get(r.camera_id, own)))
                      for r in rows]
        # zonas, esperas, puestos y surtidores son de un lugar: dos cámaras con «Caja» o «góndola_1» no son el mismo
        # lugar. En los totales (no en «Por cámara»), un nombre que está en más de una cámara va con el nombre de la
        # cámara adelante
        SHARED_KEYS = ("zones", "waits", "posts", "staff_dwell", "tables", "pumps")
        seen: dict[str, set[int]] = {}
        for r, data in restricted:
            for key in SHARED_KEYS:
                for name in (data.get(key) or {}):
                    seen.setdefault(name, set()).add(r.camera_id)
        shared = {name for name, ids in seen.items() if len(ids) > 1}
        names = list(cams.values())
        twin = {n for n in names if names.count(n) > 1}  # dos «Camera 01» (un grabador por Hik-Connect cada una)
        for r, data in restricted:
            whole = data
            if shared:
                whole = dict(data)
                cam = cams.get(r.camera_id, f"Cámara {r.camera_id}")
                cam = f"{cam} (#{r.camera_id})" if cam in twin else cam
                for key in SHARED_KEYS:
                    whole[key] = {(f"{cam} · {name}" if name in shared else name): v
                                  for name, v in (data.get(key) or {}).items()}
            total = merge_bucket(total, whole)
            d = r.bucket_start.date().isoformat()
            by_day[d] = merge_bucket(by_day.get(d, empty_bucket()), whole)
            by_hour[r.bucket_start.hour] = merge_bucket(by_hour.get(r.bucket_start.hour, empty_bucket()), whole)
            by_cam[r.camera_id] = merge_bucket(by_cam.get(r.camera_id, empty_bucket()), data)
        # la revisión para el equipo: qué falta configurar y los nombres que va a leer el cliente (core/calidad.py)
        from core.calidad import report_check
        locs = locations(s)
        with_data = {cid for cid, b in by_cam.items() if b.get("frames")}
        check = report_check(own, [
            {"id": cid, "name": cams[cid], "zones": cam_zones[cid], "measures": measures[cid],
             "analyzed": bool(cam_on[cid]) and locs.get(cid) == "servidores",
             "has_data": (cid in with_data) if camera_id is None else None} for cid in sorted(cams)],
            client.report_skip or [])
        return {"client_id": client.id, "client_name": client.name, "plans": list(client.plans or ["hurto"]),
                "since": since.date().isoformat(), "until": until.date().isoformat(),
                "check": check,
                "station": {"from": station_from.date().isoformat() if station_from else None, "old": old_vehicles},
                # «demora estándar» por sector (segundos): la web y el PDF marcan «demora» donde el promedio la supera
                "zone_limits": client.zone_limits or {},
                "total": total,
                "by_day": [{"date": d, **by_day[d]} for d in sorted(by_day)],
                "by_hour": [{"hour": h, **by_hour[h]} for h in sorted(by_hour)],
                "by_camera": [{"camera_id": cid, "name": cams.get(cid, f"Cámara {cid}"),
                               "measures": measures.get(cid, own), **by_cam[cid]} for cid in sorted(by_cam)]}

    @app.get("/api/metrics/report.pdf")
    def metrics_report(client_id: int | None = None, desde: str | None = None, hasta: str | None = None,
                       days: int | None = Query(None, ge=1, le=366), borrador: bool = False,
                       user: User = Depends(current_user), s=Depends(db)) -> Response:
        """Reporte de métricas en PDF de un cliente (cualquier usuario: un cliente, solo el suyo). Período: `desde` y
        `hasta` (AAAA-MM-DD) o los últimos `days` días; por defecto, los últimos 7.

        Para el equipo: si al cliente le falta algo por configurar o tiene nombres sin definir (`calidad.report_check`),
        no sale (409 con la lista) salvo con `borrador=1`, que lo da marcado «BORRADOR INTERNO» y con la lista de
        pendientes en la primera página. El cliente siempre recibe su reporte, solo con las partes que ya se miden
        bien y sin instrucciones."""
        client_id = scope_client(user, client_id)
        if client_id is None:
            raise HTTPException(422, "Elegí un cliente")
        client = get_or_404(s, Client, client_id, "Cliente")
        today = datetime.now(ZoneInfo(client.timezone)).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
        try:
            d2 = datetime.strptime(hasta, "%Y-%m-%d") if hasta else today
            d1 = (datetime.strptime(desde, "%Y-%m-%d") if desde else
                  d2 - timedelta(days=(days or 7) - 1))
        except ValueError as exc:
            raise HTTPException(422, "Fechas con formato AAAA-MM-DD") from exc
        if d1 > d2:
            d1, d2 = d2, d1
        if (d2 - d1).days > 366:
            raise HTTPException(422, "Como mucho un año por vez")
        m = metrics_summary(s, client, d1, d2)
        internal = user.role != "cliente"
        draft = internal and not m["check"]["ok"]
        if draft and not borrador:
            from core.calidad import check_text
            raise HTTPException(409, check_text(client.name, m["check"]))
        plans = list(client.plans or ["hurto"])
        alerts = security = None
        if "hurto" in plans or set(SECURITY_PLANS) & set(plans):
            tz = ZoneInfo(client.timezone)
            start = d1.replace(tzinfo=tz).astimezone(timezone.utc).replace(tzinfo=None)
            end = (d2 + timedelta(days=1)).replace(tzinfo=tz).astimezone(timezone.utc).replace(tzinfo=None)
            rows = Counter((r.type, r.label) for r in one_per_clip(
                s.query(Event.type, Event.label, Event.clip_group, Event.id)
                .filter(Event.client_id == client.id, Event.alert.is_(True),
                        Event.source.in_(("vivo", "alarma", "prueba")), Event.type.notin_(RETIRED_TYPES),
                        Event.occurred_at >= start, Event.occurred_at < end)
                .order_by(Event.occurred_at, Event.id).all()))
            rows = [(kind, label, n) for (kind, label), n in rows.items()]
            if "hurto" in plans:  # las de hurto, sin las agresiones ni las caídas (van aparte)
                alerts = {}
                for kind, label, n in rows:
                    if kind not in AGGRESSION_TYPES:
                        alerts[label or "sin_etiqueta"] = alerts.get(label or "sin_etiqueta", 0) + n
            if set(SECURITY_PLANS) & set(plans):  # por tipo (agresión, caída, intimidación) y por lo que dijo
                security = {}  # quien la revisó
                for kind, label, n in rows:
                    if kind in AGGRESSION_TYPES:
                        d = security.setdefault(kind, {})
                        d[label or "sin_etiqueta"] = d.get(label or "sin_etiqueta", 0) + n
        from .reporte import metrics_pdf  # fpdf2 se carga solo cuando se pide un reporte
        pdf = metrics_pdf(client.name, plans, d1.date(), d2.date(), m, alerts, security, draft=draft)
        fname = (f"{'BORRADOR_' if draft else ''}metricas_{file_safe(client.name, 'cliente')}"
                 f"_{d1:%Y-%m-%d}_a_{d2:%Y-%m-%d}.pdf")
        return Response(content=pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{fname}"'})

    @app.get("/api/stats/alerts")
    def alert_counts(_: User = Depends(staff), s=Depends(db)) -> dict:
        """Alertas por cámara y por cliente: hoy (desde la medianoche del local), últimos 7 días y sin revisar
        (sin etiqueta, últimos 60 días). Solo números: no baja fotos ni clips."""
        now = utcnow()
        base = (Event.source.in_(("vivo", "alarma", "prueba")), Event.alert.is_(True),
                Event.type.notin_(RETIRED_TYPES))
        cams: dict[int, dict] = {}

        def add(q, key: str) -> None:
            for cam_id, client_id, n in q.group_by(Event.camera_id, Event.client_id):
                d = cams.setdefault(cam_id, {"client_id": client_id, "today": 0, "week": 0, "unreviewed": 0})
                d[key] += n

        def q():  # (cuenta videos: las alertas que llevan el mismo clip son una para revisar)
            return s.query(Event.camera_id, Event.client_id,
                           func.count(func.distinct(func.coalesce(Event.clip_group, -Event.id)))).filter(*base)

        add(q().filter(Event.occurred_at >= now - timedelta(days=7)), "week")
        add(q().filter(Event.label.is_(None), Event.occurred_at >= now - timedelta(days=60)), "unreviewed")
        by_tz: dict[str, list[int]] = {}
        for cid, tz in s.query(Client.id, Client.timezone):
            by_tz.setdefault(tz or "America/Montevideo", []).append(cid)
        for tz, ids in by_tz.items():  # «hoy» empieza a distinta hora según el país del local
            try:
                local = datetime.now(ZoneInfo(tz))
            except Exception:  # noqa: BLE001 - zona mal cargada
                local = datetime.now(ZoneInfo("America/Montevideo"))
            start = local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).replace(tzinfo=None)
            add(q().filter(Event.client_id.in_(ids), Event.occurred_at >= start), "today")
        clients: dict[int, dict] = {}
        for d in cams.values():
            t = clients.setdefault(d["client_id"], {"today": 0, "week": 0, "unreviewed": 0})
            for k in ("today", "week", "unreviewed"):
                t[k] += d[k]
        return {"cameras": {str(k): v for k, v in cams.items()}, "clients": {str(k): v for k, v in clients.items()}}

    @app.get("/api/metrics/export")
    def metrics_export(client_id: int | None = None, desde: str | None = None, hasta: str | None = None,
                       agrupar: Literal["hora", "dia"] = "dia", user: User = Depends(current_user),
                       s=Depends(db)) -> Response:
        """Métricas en CSV para Excel (separado por «;», decimales con coma, con BOM): por cámara, por día u
        hora, en hora del local. Sin cliente = todos (solo el personal). Fechas AAAA-MM-DD; por defecto la
        última semana."""
        client_id = scope_client(user, client_id)
        try:
            d2 = datetime.strptime(hasta, "%Y-%m-%d") if hasta else datetime.now().replace(
                hour=0, minute=0, second=0, microsecond=0)
            d1 = datetime.strptime(desde, "%Y-%m-%d") if desde else d2 - timedelta(days=6)
        except ValueError as exc:
            raise HTTPException(422, "Fechas con formato AAAA-MM-DD") from exc
        if d1 > d2:
            d1, d2 = d2, d1
        if (d2 - d1).days > 366:
            raise HTTPException(422, "Como mucho un año por vez")
        q = s.query(CameraMetric).filter(CameraMetric.bucket_start >= d1, CameraMetric.bucket_start < d2 + timedelta(days=1))
        if client_id is not None:
            q = q.filter(CameraMetric.client_id == client_id)
        if q.count() > (MAX_EXPORT_ROWS if agrupar == "hora" else MAX_SUMMARY_ROWS):  # (no entra en una respuesta)
            raise HTTPException(422, "Son demasiados datos para un solo archivo: pedí menos días, un solo cliente o "
                                     "agrupado por día")
        rows = q.order_by(CameraMetric.bucket_start, CameraMetric.camera_id).all()
        cls, own = {}, {}
        for cl_id, cl_name, cl_plans in s.query(Client.id, Client.name, Client.plans):
            cls[cl_id], own[cl_id] = cl_name, ordered_plans(cl_plans)
        cams, cam_plans = {}, {}
        for cid, cl_id, name, saved in s.query(Camera.id, Camera.client_id, Camera.name, Camera.plans):
            cams[cid], cam_plans[cid] = name, (cl_id, saved)

        def measures(cam_id: int, cl_id: int) -> list[str]:
            cl_plans = own.get(cl_id, [])
            cam_cl, saved = cam_plans.get(cam_id, (None, None))
            return pick_plans(saved, cl_plans) if cam_cl == cl_id else cl_plans

        groups: dict[tuple, dict] = {}
        for r in rows:
            key = (r.bucket_start if agrupar == "hora" else r.bucket_start.replace(hour=0), r.client_id, r.camera_id)
            data = restrict_bucket(without_old_vehicles(r.data), own.get(r.client_id, []),
                                   measures(r.camera_id, r.client_id))
            groups[key] = merge_bucket(groups.get(key, empty_bucket()), data)

        def num(v: float, dec: int = 1) -> str:
            return f"{v:.{dec}f}".replace(".", ",")

        head = ["Fecha"] + (["Hora"] if agrupar == "hora" else []) + [
            "Cliente", "Cámara", "Tiempo promedio en escena (min)", "Máximo a la vez", "Ingresos",
            "Egresos", "Empleados", "Vehículos", "Vehículos en surtidor", "Espera promedio en surtidor (min)", "Surtidor sin atender",
            "Visitas a la tienda", "Zonas (minutos de gente)", *WAIT_CSV_HEAD, *STAFF_CSV_HEAD, *TABLE_CSV_HEAD]
        lines = [";".join(head)]
        for (when, cl_id, cam_id), b in sorted(groups.items(), key=lambda kv: (kv[0][0], cls.get(kv[0][1], ""),
                                                                                  cams.get(kv[0][2], ""))):
            # (sin la cantidad de «visitas»: la misma persona cuenta de nuevo cada vez que el seguimiento la pierde)
            zones = " | ".join(f"{name}: {num(z.get('dwell_s', 0) / 60)}"
                               for name, z in sorted((b.get("zones") or {}).items()))
            cl_plans = own.get(cl_id, [])
            cells = [when.strftime("%d/%m/%Y")] + ([when.strftime("%H:00")] if agrupar == "hora" else []) + [
                cls.get(cl_id, str(cl_id)), cams.get(cam_id, f"Cámara {cam_id}"),
                num(b["people_dwell_s"] / b["people"] / 60) if b["people"] else "", str(b["people_max"]),
                str(b["entries"]), str(b["exits"]) if b.get("door") else "", str(b["staff"]), str(b["vehicles"]),
                str(b["pump_vehicles"]),
                num(b["pump_wait_s"] / b["pump_wait_n"] / 60) if b["pump_wait_n"] else "", str(b["pump_unattended"]),
                str(b["shop_visits"]), zones,
                # la espera es de «comercio» y los puestos de «empleados»: vacío si el cliente no lo tiene (como en la
                # app, la web y el PDF) o si la cámara no tiene zonas para eso
                *(wait_csv_cells(b, num) if "comercio" in cl_plans else [""] * len(WAIT_CSV_HEAD)),
                *(staff_csv_cells(b, num) if "empleados" in cl_plans else [""] * len(STAFF_CSV_HEAD)),
                *(table_csv_cells(b, num) if "gastronomia" in cl_plans else [""] * len(TABLE_CSV_HEAD))]
            lines.append(";".join(csv_cell(c) for c in cells))
        name = file_safe(cls.get(client_id, "cliente"), "cliente") if client_id else "todos"
        fname = f"metricas_{name}_{d1:%Y-%m-%d}_a_{d2:%Y-%m-%d}.csv"
        return Response(content="\ufeff" + "\r\n".join(lines) + "\r\n", media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{fname}"'})

    @app.get("/api/stats")
    def stats(client_id: int | None = None, days: int = Query(30, ge=1, le=365),
              user: User = Depends(current_user), s=Depends(db)) -> dict:
        client_id = scope_client(user, client_id)
        q = (select(Event.type, Event.label, Event.alert, Event.occurred_at, Camera.name, Event.clip_group, Event.id)
             .join(Camera, Camera.id == Event.camera_id)
             .where(Event.occurred_at >= utcnow() - timedelta(days=days), Event.source.in_(("vivo", "alarma", "prueba")),
                    Event.type.notin_(RETIRED_TYPES)))
        if client_id is not None:
            q = q.where(Event.client_id == client_id)
        rows = one_per_clip(s.execute(q.order_by(Event.occurred_at, Event.id)).all())  # (cada video, una vez)
        by_day = Counter(r.occurred_at.date().isoformat() for r in rows)
        theft = [r for r in rows if r.type not in AGGRESSION_TYPES]
        security = [r for r in rows if r.type in AGGRESSION_TYPES]  # plan «Violencia y acoso»: agresiones y caídas
        return {"days": days, "total": len(rows), "alerts": sum(1 for r in rows if r.alert),
                "by_type": dict(Counter(r.type for r in rows)),
                "by_label": dict(Counter(r.label or "sin_etiqueta" for r in rows)),
                "theft": {"total": len(theft), "by_label": dict(Counter(r.label or "sin_etiqueta" for r in theft))},
                "security": {"total": len(security), "by_type": dict(Counter(r.type for r in security)),
                             "by_label": dict(Counter(r.label or "sin_etiqueta" for r in security))},
                "by_camera": dict(Counter(r.name for r in rows)),
                "by_day": [{"date": d, "count": n} for d, n in sorted(by_day.items())]}

    # ------------------------------------------------------------ videos importados
    @app.post("/api/imports", status_code=201)
    def create_import(body: ImportIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        cam = get_or_404(s, Camera, body.camera_id, "Cámara")
        name = Path(body.filename).name
        if Path(name).suffix.lower() not in VIDEO_EXT:
            raise HTTPException(422, f"Formato no soportado. Usar: {', '.join(sorted(VIDEO_EXT))}")
        if body.size and body.size > st.max_import_bytes:
            raise HTTPException(413, "El video es demasiado grande")
        rec = None
        if body.recorded_at:
            try:
                rec = datetime.fromisoformat(body.recorded_at).replace(tzinfo=None)
            except ValueError as exc:
                raise HTTPException(422, "recorded_at inválido (usar AAAA-MM-DDTHH:MM)") from exc
        imp = VideoImport(client_id=cam.client_id, camera_id=cam.id, filename=name, storage_path="",
                          size_bytes=body.size, recorded_at=rec, created_by=user.id)
        s.add(imp)
        s.flush()
        safe = _SAFE_NAME.sub("_", name)[-120:]
        imp.storage_path = f"imports/{imp.id}/{safe}"
        try:
            upload_url = storage.signed_upload_url(imp.storage_path)
        except StorageError as exc:
            s.rollback()
            raise HTTPException(502, str(exc)) from exc
        s.commit()
        return {**import_dict(imp, cam.name), "upload_url": upload_url}

    @app.post("/api/imports/{iid}/uploaded")
    def import_uploaded(iid: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        i = get_or_404(s, VideoImport, iid, "Video")
        if i.status != "subiendo":
            raise HTTPException(409, "El video ya fue registrado")
        if not storage.exists(i.storage_path):
            raise HTTPException(409, "El archivo no llegó al almacenamiento; volvé a subirlo")
        i.status = "en_cola"
        s.commit()
        return import_dict(i)

    @app.get("/api/imports")
    def list_imports(client_id: int | None = None, _: User = Depends(staff), s=Depends(db)) -> list[dict]:
        q = s.query(VideoImport, Camera.name).join(Camera, Camera.id == VideoImport.camera_id)
        if client_id is not None:
            q = q.filter(VideoImport.client_id == client_id)
        out = []
        online = [a for a in s.query(Agent).all()
                  if a.process_imports and a.last_seen and utcnow() - a.last_seen < timedelta(minutes=3)]
        for i, n in q.order_by(VideoImport.id.desc()).all():
            d = import_dict(i, n)
            cam = s.get(Camera, i.camera_id)
            d["agent_available"] = any(agent_owns(a, cam) for a in online)
            out.append(d)
        return out

    @app.get("/api/imports/{iid}")
    def get_import(iid: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        i = get_or_404(s, VideoImport, iid, "Video")
        d = import_dict(i, s.get(Camera, i.camera_id).name)
        d["incidents"] = [{"id": x.id, "start_s": x.start_s, "end_s": x.end_s, "note": x.note}
                          for x in s.query(Incident).filter_by(import_id=iid).order_by(Incident.start_s)]
        return d

    @app.get("/api/imports/{iid}/video")
    def import_video(iid: int, _: User = Depends(staff), s=Depends(db)):
        i = get_or_404(s, VideoImport, iid, "Video")
        return redirect_to(i.storage_path if i.status != "subiendo" else None)

    @app.post("/api/imports/{iid}/reprocess")
    def reprocess_import(iid: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        i = get_or_404(s, VideoImport, iid, "Video")
        if i.status in ("subiendo", "en_cola", "procesando"):
            raise HTTPException(409, "Ya está en proceso")
        old = s.query(Event).filter_by(import_id=iid).all()
        delete_event_media(old)
        for e in old:
            s.delete(e)
        i.status, i.progress, i.error, i.claimed_by, i.claimed_at = "en_cola", 0.0, None, None, None
        s.commit()
        return import_dict(i)

    @app.delete("/api/imports/{iid}", status_code=204)
    def delete_import(iid: int, _: User = Depends(staff), s=Depends(db)) -> None:
        i = get_or_404(s, VideoImport, iid, "Video")
        if i.status == "procesando":
            raise HTTPException(409, "Esperá a que termine de procesarse")
        old = s.query(Event).filter_by(import_id=iid).all()
        delete_event_media(old)
        for e in old:
            s.delete(e)
        s.query(Incident).filter_by(import_id=iid).delete()
        storage.remove([i.storage_path])
        s.delete(i)
        s.commit()

    @app.post("/api/imports/{iid}/incidents", status_code=201)
    def add_incident(iid: int, body: IncidentIn, _: User = Depends(staff), s=Depends(db)) -> dict:
        get_or_404(s, VideoImport, iid, "Video")
        if body.end_s < body.start_s:
            raise HTTPException(422, "El fin no puede ser anterior al inicio")
        x = Incident(import_id=iid, **body.model_dump())
        s.add(x)
        s.commit()
        return {"id": x.id, "start_s": x.start_s, "end_s": x.end_s, "note": x.note}

    @app.delete("/api/imports/{iid}/incidents/{xid}", status_code=204)
    def delete_incident(iid: int, xid: int, _: User = Depends(staff), s=Depends(db)) -> None:
        x = s.get(Incident, xid)
        if not x or x.import_id != iid:
            raise HTTPException(404, "Incidente no encontrado")
        s.delete(x)
        s.commit()

    @app.get("/api/imports/{iid}/evaluation")
    def evaluate_import(iid: int, tolerance_s: float = Query(10.0, ge=0, le=120), _: User = Depends(staff),
                        s=Depends(db)) -> dict:
        i = get_or_404(s, VideoImport, iid, "Video")
        incidents = s.query(Incident).filter_by(import_id=iid).order_by(Incident.start_s).all()
        events = s.query(Event).filter_by(import_id=iid).order_by(Event.video_ts).all()
        rows, matched = [], set()
        for x in incidents:
            hits = [e for e in events if x.start_s - tolerance_s <= e.video_ts <= x.end_s + tolerance_s]
            matched.update(e.id for e in hits)
            rows.append({"id": x.id, "start_s": x.start_s, "end_s": x.end_s, "note": x.note,
                         "detected": bool(hits), "alerted": any(e.alert for e in hits),
                         "event_ids": [e.id for e in hits]})
        outside = [e for e in events if e.id not in matched]
        hours = (i.duration_s or 0) / 3600
        return {"import_id": iid, "tolerance_s": tolerance_s, "duration_s": i.duration_s,
                "incidents": len(incidents), "detected": sum(r["detected"] for r in rows),
                "alerted": sum(r["alerted"] for r in rows), "events": len(events),
                "false_alarms": len(outside), "false_alerts": sum(1 for e in outside if e.alert),
                "false_alarms_per_hour": round(len(outside) / hours, 2) if hours else None,
                "detail": rows, "false_alarm_event_ids": [e.id for e in outside]}

    # ------------------------------------------------------------ entrenamiento
    @app.get("/api/training/summary")
    def training_summary(_: User = Depends(staff), s=Depends(db)) -> dict:
        rows = s.execute(select(Event.client_id, Event.label, Event.source, func.count())
                         .where(Event.type.notin_(UNFILTERED_TYPES))  # agresiones y caídas no entrenan el filtro
                         .group_by(Event.client_id, Event.label, Event.source)).all()
        names = {c.id: c.name for c in s.query(Client).all()}
        per: dict[int, dict] = {}
        for cid, label, source, n in rows:
            d = per.setdefault(cid, {"client_id": cid, "client_name": names.get(cid), "labels": {}, "total": 0,
                                     "from_tuning": 0})
            d["labels"][label or "sin_etiqueta"] = d["labels"].get(label or "sin_etiqueta", 0) + n
            d["total"] += n
            if source == "ajuste":
                d["from_tuning"] += n
        return {"clients": list(per.values()), "min_total": training.MIN_TOTAL,
                "min_per_class": training.MIN_PER_CLASS}

    @app.post("/api/training/samples", status_code=201)
    def training_sample(meta: str = Form(...), snapshot: UploadFile = File(...), user: User = Depends(staff),
                        s=Depends(db)) -> dict:
        """Ejemplo para entrenar sacado de «Ajustar…» en la app: una alerta de prueba (de un video guardado o del vivo)
        que una persona etiquetó. Queda como evento `source="ajuste"` con `alert=False`: no es una alerta, no le llega
        a nadie ni se ve en la web del cliente; solo cuenta para entrenar el modelo del cliente. El mismo `uuid` otra
        vez actualiza la etiqueta (no se repite)."""
        try:
            m = json.loads(meta)
            cam = get_or_404(s, Camera, int(m["camera_id"]), "Cámara")
            uid = str(m["uuid"])
            if m["type"] not in EVENT_TYPES:
                raise ValueError(f"tipo desconocido {m['type']}")
            if m["label"] not in LABELS:
                raise ValueError(f"etiqueta desconocida {m['label']}")
            if not uid.isalnum() or len(uid) > 40:
                raise ValueError("uuid inválido")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422, f"Datos inválidos: {exc}") from exc
        if camera_private(cam, s.get(Client, cam.client_id)):  # (la foto de la ventana de prueba va sin tapar)
            raise HTTPException(409, f"«{cam.name}» es de identidad reservada: no se mandan ejemplos con su imagen")
        features = clean_features(m.get("features"))
        existing = s.query(Event).filter_by(uuid=uid).first()
        if existing:
            if existing.source != "ajuste" or existing.camera_id != cam.id:
                raise HTTPException(409, "Ese identificador ya es de otro evento")
            existing.label, existing.labeled_by, existing.labeled_at = m["label"], user.id, utcnow()
            existing.features = features or existing.features
            s.commit()
            return {"id": existing.id, "updated": True}
        data = snapshot.file.read(5 * 1024 * 1024 + 1)
        if len(data) > 5 * 1024 * 1024:
            raise HTTPException(413, "Imagen demasiado grande")
        snap_path = f"c{cam.client_id}/cam{cam.id}/ajuste/{uid}.jpg"
        try:
            storage.put(snap_path, data, "image/jpeg")
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc
        ev = Event(uuid=uid, client_id=cam.client_id, camera_id=cam.id, source="ajuste", type=m["type"],
                   severity=SEVERITY[m["type"]], zone=short_text(m.get("zone"), 120),
                   description=str(m.get("description") or "")[:500], track_id=int(m.get("track_id") or 0),
                   video_ts=float(m.get("video_ts") or 0), occurred_at=parse_occurred_at(m.get("occurred_at")),
                   features=features,
                   meta={"bbox": num_list(m.get("bbox"), 4), "frame_size": num_list(m.get("frame_size"), 2),
                         "video": str(m.get("video") or "")[:200] or None, "ajuste": True},
                   score=finite(m.get("score")), alert=False, snapshot_path=snap_path, label=m["label"],
                   labeled_by=user.id, labeled_at=utcnow())
        s.add(ev)
        s.commit()
        return {"id": ev.id}

    def model_dict(m: FilterModel, names: dict) -> dict:
        return {"id": m.id, "client_id": m.client_id, "client_name": names.get(m.client_id) if m.client_id else None,
                "scope": "cliente" if m.client_id else "global", "metrics": m.metrics, "n_samples": m.n_samples,
                "active": m.active, "created_at": iso(m.created_at), "threshold": m.spec.get("threshold")}

    @app.post("/api/training/run", status_code=201)
    def run_training(body: TrainIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        # el filtro aprende a descartar falsas alarmas de hurto: las agresiones y caídas nunca las filtra
        q = s.query(Event).filter(Event.label.isnot(None), Event.type.notin_(UNFILTERED_TYPES))
        if body.client_id is not None:
            get_or_404(s, Client, body.client_id, "Cliente")
            q = q.filter(Event.client_id == body.client_id)
        events = [{"type": e.type, "features": e.features, "label": e.label, "camera_id": e.camera_id} for e in q]
        try:
            spec, metrics = training.train(events, body.target_recall)
        except training.NotEnoughData as exc:
            raise HTTPException(422, str(exc)) from exc
        m = FilterModel(client_id=body.client_id, spec=spec, metrics=metrics, n_samples=metrics["n"],
                        created_by=user.id)
        s.add(m)
        s.commit()
        return model_dict(m, {c.id: c.name for c in s.query(Client).all()})

    @app.get("/api/models")
    def list_models(_: User = Depends(staff), s=Depends(db)) -> list[dict]:
        names = {c.id: c.name for c in s.query(Client).all()}
        return [model_dict(m, names) for m in s.query(FilterModel).order_by(FilterModel.id.desc()).all()]

    @app.post("/api/models/{mid}/activate")
    def activate_model(mid: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        m = get_or_404(s, FilterModel, mid, "Modelo")
        s.query(FilterModel).filter(FilterModel.client_id.is_(None) if m.client_id is None
                                    else FilterModel.client_id == m.client_id).update({"active": False})
        m.active = True
        s.commit()
        return model_dict(m, {c.id: c.name for c in s.query(Client).all()})

    @app.post("/api/models/{mid}/deactivate")
    def deactivate_model(mid: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        m = get_or_404(s, FilterModel, mid, "Modelo")
        m.active = False
        s.commit()
        return model_dict(m, {c.id: c.name for c in s.query(Client).all()})

    # ------------------------------------------------------------ IA de movimientos de hurto («Entrenar IA hurtos»)
    # La app analiza cada clip en la PC (YOLO, seguimiento y postura) y manda solo los rasgos por persona y ventana de
    # 3 s (core/hurto_ia.py); el video no sale de la PC. Con los clips marcados (hurto: cuándo y quién; o normal) se
    # entrena la IA, que viaja a las cámaras que miden hurtos en `analysis["ia_hurto"]` (camera_analysis).
    def mmss(x: float) -> str:
        x = max(0, round(x))
        return f"{x // 60}:{x % 60:02d}"

    def bad(msg: str):
        raise HTTPException(422, msg)

    def clean_marks(v, duration: float) -> list[dict]:
        """Las marcas de hurto: inicio y fin (segundos del clip), la persona (su número de seguimiento, o null si no se
        eligió) y «Cómo» (bolsillo, ropa, bolsa, otro o null). Lo que no sea eso, 422 en castellano."""
        if v is None:
            return []
        if not isinstance(v, list):
            bad("marks: va una lista de marcas, cada una con start, end, track_id y kind")
        if len(v) > MAX_IA_MARKS:
            bad(f"Demasiadas marcas ({len(v)}): el máximo es {MAX_IA_MARKS} por clip")
        out = []
        for i, m in enumerate(v, 1):
            if not isinstance(m, dict):
                bad(f"Marca {i}: va un objeto con start, end, track_id y kind")
            start, end = finite(m.get("start")), finite(m.get("end"))
            if start is None or end is None:
                bad(f"Marca {i}: faltan el inicio y el fin del hurto (en segundos)")
            if not start < end:
                bad(f"Marca {i}: el inicio ({mmss(start)}) tiene que ser antes del fin ({mmss(end)})")
            if start < 0 or start >= duration or end > duration + IA_SLACK_S:
                bad(f"Marca {i}: queda fuera del clip (el clip dura {mmss(duration)})")
            tid = m.get("track_id")
            if tid is not None and (type(tid) is not int or tid < 0):
                bad(f"Marca {i}: la persona (track_id) va como un número entero, o null si no se eligió")
            kind = m.get("kind")
            if kind is not None and kind not in ia_mod().MARK_KINDS:
                bad(f"Marca {i}: «Cómo» va bolsillo, ropa, bolsa u otro (o null)")
            out.append({"start": round(start, 2), "end": round(min(end, duration), 2), "track_id": tid, "kind": kind})
        return out  # en el orden en que vinieron (`marks_without_windows` da posiciones de esta lista)

    def clean_windows(v, duration: float, n_feats: int) -> list[dict]:
        """Los rasgos por persona y ventana que armó la PC (core/hurto_ia.py `person_windows`). Se guardan con 5
        cifras: alcanza para entrenar y la base pesa la mitad."""
        if not isinstance(v, list):
            bad("windows: va una lista de ventanas, cada una con track_id, t0, t1 y f")
        if len(v) > MAX_IA_WINDOWS:
            bad(f"El clip tiene demasiadas ventanas ({len(v)}; el máximo es {MAX_IA_WINDOWS}): cortalo en partes más "
                f"cortas")
        out = []
        for i, w in enumerate(v, 1):
            if not isinstance(w, dict):
                bad(f"Ventana {i}: va un objeto con track_id, t0, t1 y f")
            tid = w.get("track_id")
            if type(tid) is not int or tid < 0:
                bad(f"Ventana {i}: la persona (track_id) va como un número entero")
            t0, t1 = finite(w.get("t0")), finite(w.get("t1"))
            if t0 is None or t1 is None or not 0 <= t0 <= t1 <= duration + IA_SLACK_S:
                bad(f"Ventana {i}: t0 y t1 van en segundos, dentro del clip (dura {mmss(duration)})")
            f = w.get("f")
            if not isinstance(f, list) or len(f) != n_feats:
                bad(f"Ventana {i}: «f» va con {n_feats} rasgos (llegaron "
                    f"{len(f) if isinstance(f, list) else 'otra cosa'}): ¿la app es de otra versión?")
            vals = []
            for x in f:
                y = finite(x)
                if y is None:
                    bad(f"Ventana {i}: los rasgos van como números (sin NaN ni infinito)")
                vals.append(float(f"{y:.5g}"))
            out.append({"track_id": tid, "t0": round(t0, 2), "t1": round(t1, 2), "f": vals})
        return out

    def check_verdict(verdict, marks: list[dict]) -> None:
        if verdict not in ia_mod().VERDICTS:
            bad("verdict: va «hurto», «normal» o «sin_marcar»")
        if verdict == "hurto" and not marks:
            bad("Un clip con hurto necesita al menos una marca: el inicio, el fin y la persona que roba")
        if verdict == "normal" and marks:
            bad("Un clip normal no lleva marcas de hurto: quitalas o marcalo como hurto")

    def clip_names(s) -> dict:
        return {"clients": dict(s.query(Client.id, Client.name).all()),
                "cameras": dict(s.query(Camera.id, Camera.name).all()),
                "users": dict(s.query(User.id, User.username).all())}

    def clip_dict(c: TrainingClip, names: dict) -> dict:
        """Un clip para la lista (sin `windows`, que puede pesar megas: solo cuántas hay)."""
        marks = list(c.marks or [])
        return {"id": c.id, "uuid": c.uuid, "name": c.name,
                "client_id": c.client_id, "client_name": names["clients"].get(c.client_id),
                "camera_id": c.camera_id, "camera_name": names["cameras"].get(c.camera_id),
                "duration_s": c.duration_s, "fps": c.fps, "width": c.width, "height": c.height,
                "verdict": c.verdict, "marks": marks, "n_marks": len(marks), "n_windows": c.n_windows or 0,
                "feature_version": c.feature_version,
                # con los rasgos de otra versión no se entrena (hay que volver a analizar el clip)
                "feature_ok": c.feature_version == ia_mod().FEATURE_VERSION,
                "people": c.people, "has_data": bool(c.data_path),
                # la copia liviana del video en la nube (para verlo desde cualquier PC al marcar)
                "has_video": bool(c.video_path), "video_size": c.video_size,
                # se borró por la retención (Ley 18.331): la PC que lo tiene no lo vuelve a subir sola
                "video_removed": bool(c.video_at and not c.video_path),
                "created_by": c.created_by, "created_by_name": names["users"].get(c.created_by),
                "created_at": iso(c.created_at), "updated_at": iso(c.updated_at)}

    def clip_detail(c: TrainingClip, names: dict) -> dict:
        """El clip con lo que van a aprender sus ventanas: cuántas quedan como hurto y como normales, y qué marcas no
        tienen ninguna ventana de esa persona (no se la vio con postura en ese rato: esa marca no enseña nada)."""
        ia = ia_mod()
        d = clip_dict(c, names)
        windows, marks = c.windows or [], list(c.marks or [])
        labels = ia.window_labels(c.verdict, marks, windows) if windows else []
        empty = [i for i, m in enumerate(marks)
                 if not any(x == 1 for x in ia.window_labels("hurto", [m], windows))] if windows else \
            list(range(len(marks)))
        d.update(positive_windows=sum(1 for x in labels if x == 1),
                 negative_windows=sum(1 for x in labels if x == 0), marks_without_windows=empty)
        return d

    def clip_path(uid: str) -> str:
        return f"training/clips/{uid}.json.gz"

    def clip_video_path(uid: str) -> str:
        return f"training/clips/{uid}.mp4"

    async def json_or_gzip(request: Request) -> dict:
        """El cuerpo del pedido: JSON, o JSON comprimido con gzip (`Content-Encoding: gzip`): un clip largo pasa los
        4,5 MB de Vercel en JSON y comprimido pesa la cuarta parte."""
        raw = await request.body()
        # (si algo en el medio ya lo descomprimió y dejó el encabezado, llega el JSON tal cual: se usa así)
        if request.headers.get("content-encoding", "").strip().lower() == "gzip" and raw[:64].lstrip()[:1] != b"{":
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            try:
                raw = d.decompress(raw, MAX_IA_BODY)
            except zlib.error as exc:
                raise HTTPException(422, "El cuerpo dice venir comprimido (gzip) pero no se puede descomprimir") from exc
            if d.unconsumed_tail:
                raise HTTPException(413, "El clip es demasiado grande: cortalo en partes más cortas")
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(422, "El cuerpo no es un JSON válido") from exc
        if not isinstance(data, dict):
            raise HTTPException(422, "El cuerpo va como un objeto JSON con los datos del clip")
        return data

    @app.get("/api/training/clips")
    def list_training_clips(client_id: int | None = None, _: User = Depends(staff), s=Depends(db)) -> list[dict]:
        q = s.query(TrainingClip).options(defer(TrainingClip.windows))
        if client_id is not None:
            q = q.filter(TrainingClip.client_id == client_id)
        names = clip_names(s)
        return [clip_dict(c, names) for c in q.order_by(TrainingClip.id.desc())]

    @app.post("/api/training/clips")
    def save_training_clip(response: Response, user: User = Depends(staff), body: dict = Depends(json_or_gzip),
                           s=Depends(db)) -> dict:
        """Crea el clip o, si ya existe ese `uuid` (el mismo archivo analizado de nuevo), le actualiza el análisis.
        `verdict` y `marks` (optativos; si no, «sin_marcar») son para el clip nuevo: lo que ya marcó una persona no se
        pisa al volver a subirlo (se cambia con PUT); solo si estaba sin marcar y sin marcas toma lo que venga.
        El cuerpo puede venir comprimido (`Content-Encoding: gzip`). Responde el clip y `data_upload`: la URL firmada
        para subir el .json.gz con los cuadros directo al Storage (PUT, `data_content_type`)."""
        ia = ia_mod()
        uid = body.get("uuid")
        if not isinstance(uid, str) or not IA_UUID.match(uid):
            bad("uuid: van de 1 a 40 letras o números (la app lo saca del archivo)")
        name = body.get("name")
        if not isinstance(name, str) or not name.strip():
            bad("name: va el nombre del clip")
        cam_id, cl_id = body.get("camera_id"), body.get("client_id")
        for what, v in (("camera_id", cam_id), ("client_id", cl_id)):
            if v is not None and type(v) is not int:
                bad(f"{what}: va un número (o null)")
        if cam_id is not None:
            cam = get_or_404(s, Camera, cam_id, "Cámara")
            if cl_id is not None and cl_id != cam.client_id:
                bad("La cámara elegida no es de ese cliente")
            cl_id = cam.client_id
        elif cl_id is not None:
            get_or_404(s, Client, cl_id, "Cliente")
        duration = finite(body.get("duration_s"))
        if duration is None or duration <= 0:
            bad("duration_s: va la duración del clip en segundos")
        if duration > ia.MAX_CLIP_S + IA_SLACK_S:
            bad(f"El clip dura {mmss(duration)}: el máximo es {int(ia.MAX_CLIP_S // 60)} minutos. Cortalo en partes "
                f"más cortas")
        fps = finite(body.get("fps"))
        if fps is None or not 0 < fps <= 120:
            bad("fps: van los cuadros por segundo analizados (más de 0 y hasta 120)")
        size = []
        for what in ("width", "height"):
            v = body.get(what)
            if type(v) is not int or not 1 <= v <= 20000:
                bad(f"{what}: va el tamaño del cuadro analizado en píxeles (un número entero)")
            size.append(v)
        fv = body.get("feature_version")
        if type(fv) is not int:
            bad("feature_version: va la versión de los rasgos (un número entero)")
        if fv != ia.FEATURE_VERSION:
            bad(f"Los rasgos del clip son de la versión {fv} y el servidor usa la {ia.FEATURE_VERSION}: actualizá la app "
                f"(o esperá a que se actualice el servidor) y volvé a subirlo")
        windows = clean_windows(body.get("windows"), duration, len(ia.FEATURE_NAMES))
        people = body.get("people")
        if people is None:
            people = len({w["track_id"] for w in windows})
        elif type(people) is not int or not 0 <= people <= 1_000_000:
            bad("people: va la cantidad de personas que se siguieron (un número entero)")
        clip = s.query(TrainingClip).filter_by(uuid=uid).first()
        kept = bool(clip and (clip.verdict != "sin_marcar" or clip.marks))
        if kept:  # lo que marcó una persona no se pisa con lo que trae una subida
            verdict, marks = clip.verdict, list(clip.marks or [])
        else:
            verdict = body.get("verdict") if body.get("verdict") is not None else "sin_marcar"
            marks = clean_marks(body.get("marks"), duration)
        check_verdict(verdict, marks)
        created = clip is None
        if created:
            clip = TrainingClip(uuid=uid, created_by=user.id)
            s.add(clip)
        clip.name, clip.client_id, clip.camera_id = name.strip()[:200], cl_id, cam_id
        clip.duration_s, clip.fps, (clip.width, clip.height) = round(duration, 2), round(fps, 2), size
        clip.verdict, clip.marks, clip.windows, clip.n_windows = verdict, marks, windows, len(windows)
        clip.feature_version, clip.people, clip.updated_at = fv, people, utcnow()
        clip.data_path = clip_path(uid)  # (si todavía no llegó, «/data» lo dice)
        try:
            upload = storage.signed_upload_url(clip.data_path)
        except StorageError as exc:
            s.rollback()
            raise HTTPException(502, str(exc)) from exc
        s.commit()
        response.status_code = 201 if created else 200
        log.info("Clip de entrenamiento %s (%s) %s por %s: %d ventanas, %s", clip.id, uid,
                 "subido" if created else "actualizado", user.username, len(windows), verdict)
        return {**clip_detail(clip, clip_names(s)), "created": created, "labels_kept": kept, "data_upload": upload,
                "data_content_type": "application/gzip"}

    @app.put("/api/training/clips/{clip_id}")
    def update_training_clip(clip_id: int, body: dict, user: User = Depends(staff), s=Depends(db)) -> dict:
        """Marcas, veredicto o nombre de un clip (`{verdict?, marks?, name?}`). Pasarlo a «normal» sin mandar marcas
        borra las que tuviera; «hurto» exige al menos una marca."""
        clip = get_or_404(s, TrainingClip, clip_id, "Clip")
        if "name" in body:
            name = body["name"]
            if not isinstance(name, str) or not name.strip():
                bad("name: va el nombre del clip")
            clip.name = name.strip()[:200]
        verdict = body.get("verdict") if body.get("verdict") is not None else clip.verdict
        if body.get("marks") is not None:
            marks = clean_marks(body["marks"], clip.duration_s)
        elif body.get("verdict") == "normal":
            marks = []
        else:
            marks = list(clip.marks or [])
        check_verdict(verdict, marks)
        clip.verdict, clip.marks, clip.updated_at = verdict, marks, utcnow()
        s.commit()
        log.info("Clip de entrenamiento %s: %s con %d marca(s), por %s", clip.id, verdict, len(marks), user.username)
        return clip_detail(clip, clip_names(s))

    @app.delete("/api/training/clips/{clip_id}", status_code=204)
    def delete_training_clip(clip_id: int, user: User = Depends(staff), s=Depends(db)) -> None:
        clip = get_or_404(s, TrainingClip, clip_id, "Clip")
        paths = [p for p in (clip.data_path, clip.video_path or (clip_video_path(clip.uuid) if clip.uuid else None)) if p]
        s.delete(clip)
        s.commit()
        if paths:
            try:
                storage.remove(paths)
            except StorageError:
                log.warning("No se pudo borrar %s", ", ".join(paths))
        log.info("Clip de entrenamiento %s borrado por %s", clip_id, user.username)

    @app.get("/api/training/clips/{clip_id}/data")
    def training_clip_data(clip_id: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        """La URL firmada (1 hora) para bajar el .json.gz con los cuadros del clip: recuadros, esqueletos y bolsos."""
        clip = s.query(TrainingClip).options(defer(TrainingClip.windows)).filter_by(id=clip_id).first()
        if clip is None:
            raise HTTPException(404, "Clip no encontrado")
        try:
            if not clip.data_path or not storage.exists(clip.data_path):
                raise HTTPException(404, "Los cuadros de este clip todavía no llegaron a la nube: se suben desde la "
                                         "PC que lo analizó")
            return {"url": storage.signed_download_url(clip.data_path, 3600), "expires_in": 3600}
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/training/clips/{clip_id}/video")
    def training_clip_video_upload(clip_id: int, body: TrainingVideoIn, user: User = Depends(staff),
                                   s=Depends(db)) -> dict:
        """La URL firmada para subir la copia liviana del video del clip (PUT directo al Storage, `video/mp4`). Después,
        `/video/done`. La sube la PC que tiene el video (al subir el clip, o sola después, para los clips de antes)."""
        clip = s.query(TrainingClip).options(defer(TrainingClip.windows)).filter_by(id=clip_id).first()
        if clip is None:
            raise HTTPException(404, "Clip no encontrado")
        if body.size is not None and body.size > MAX_TRAINING_VIDEO:
            raise HTTPException(413, f"La copia del video pesa {body.size / 1e6:.0f} MB y a la nube se suben hasta "
                                     f"{MAX_TRAINING_VIDEO / 1e6:.0f} MB: cortá el clip en partes más cortas")
        try:
            url = storage.signed_upload_url(clip_video_path(clip.uuid))
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc
        log.info("Clip de entrenamiento %s: %s sube el video (%s)", clip.id, user.username,
                 f"{body.size / 1e6:.1f} MB" if body.size else "sin tamaño")
        return {"upload_url": url, "content_type": "video/mp4"}

    @app.post("/api/training/clips/{clip_id}/video/done")
    def training_clip_video_done(clip_id: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        """El video del clip ya está en el Storage: queda registrado (desde ahí lo ve cualquier PC)."""
        clip = get_or_404(s, TrainingClip, clip_id, "Clip")
        path = clip_video_path(clip.uuid)
        try:
            info = storage.stat(path)
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc
        if info is None:
            raise HTTPException(409, "El video no llegó a la nube: volvé a subirlo")
        clip.video_path, clip.video_size, clip.video_at = path, info[1], utcnow()
        s.commit()
        return clip_dict(clip, clip_names(s))

    @app.get("/api/training/clips/{clip_id}/video")
    def training_clip_video(clip_id: int, _: User = Depends(staff), s=Depends(db)) -> dict:
        """La URL firmada (1 hora) para bajar la copia liviana del video del clip."""
        clip = s.query(TrainingClip).options(defer(TrainingClip.windows)).filter_by(id=clip_id).first()
        if clip is None:
            raise HTTPException(404, "Clip no encontrado")
        if not clip.video_path:
            raise HTTPException(404, "El video de este clip no está en la nube: se sube desde la PC que lo tiene")
        try:
            return {"url": storage.signed_download_url(clip.video_path, 3600), "expires_in": 3600,
                    "size": clip.video_size}
        except StorageError as exc:
            raise HTTPException(502, str(exc)) from exc

    def theft_model_dict(m: TheftModel, names: dict) -> dict:
        spec = m.spec or {}
        usable = ia_mod().spec_ok(spec)
        return {"id": m.id, "client_id": m.client_id,
                "client_name": names["clients"].get(m.client_id) if m.client_id else None,
                "scope": "cliente" if m.client_id else "global", "metrics": m.metrics or {}, "n_clips": m.n_clips,
                "active": m.active, "threshold": spec.get("threshold"), "version": spec.get("version"),
                # entrenado con los rasgos de otra versión: las PCs y máquinas lo ignoran (hay que entrenar otro)
                "usable": usable, "created_by": m.created_by, "created_by_name": names["users"].get(m.created_by),
                "created_at": iso(m.created_at)}

    def theft_models_of(s, client_id: int | None) -> list[TheftModel]:
        """Los modelos que le tocan a un cliente (los suyos y los de todos), o todos si no se dice el cliente."""
        q = s.query(TheftModel)
        if client_id is not None:
            q = q.filter(or_(TheftModel.client_id == client_id, TheftModel.client_id.is_(None)))
        return q.order_by(TheftModel.id.desc()).all()

    @app.get("/api/training/ia/summary")
    def theft_summary(client_id: int | None = None, _: User = Depends(staff), s=Depends(db)) -> dict:
        """Con qué se entrenaría: clips con hurto y sus marcas, clips normales y sus minutos, y los modelos. Los clips
        con rasgos de otra versión no cuentan (`old_version`)."""
        ia = ia_mod()
        q = s.query(TrainingClip.verdict, TrainingClip.marks, TrainingClip.duration_s, TrainingClip.feature_version,
                    TrainingClip.n_windows)
        if client_id is not None:
            get_or_404(s, Client, client_id, "Cliente")
            q = q.filter(TrainingClip.client_id == client_id)
        out = {"client_id": client_id, "clips": 0, "theft_clips": 0, "marks": 0, "normal_clips": 0,
               "normal_minutes": 0.0, "unmarked": 0, "old_version": 0, "windows": 0}
        for verdict, marks, duration, fv, n_windows in q:
            out["clips"] += 1
            if fv != ia.FEATURE_VERSION:
                out["old_version"] += 1
                continue
            out["windows"] += n_windows or 0
            if verdict == "hurto":
                out["theft_clips"] += 1
                out["marks"] += len(marks or [])
            elif verdict == "normal":
                out["normal_clips"] += 1
                out["normal_minutes"] += (duration or 0) / 60
            else:
                out["unmarked"] += 1
        out["normal_minutes"] = round(out["normal_minutes"], 1)
        names = clip_names(s)
        out.update(feature_version=ia.FEATURE_VERSION, min_marks=ia.MIN_MARKS, min_normal_clips=ia.MIN_NORMAL_CLIPS,
                   min_normal_minutes=ia.MIN_NEGATIVE_MINUTES, recommended_marks=IA_RECOMMENDED_MARKS,
                   models=[theft_model_dict(m, names) for m in theft_models_of(s, client_id)])
        return out

    @app.post("/api/training/ia/run", status_code=201)
    def run_theft_training(body: TheftTrainIn, user: User = Depends(staff), s=Depends(db)) -> dict:
        """Entrena la IA de movimientos de hurto con los clips marcados (de un cliente, o de todos con `client_id`
        null). El modelo queda apagado: se prende con «Activar». Con pocos datos, 422 con lo que falta."""
        ia = ia_mod()
        q = s.query(TrainingClip).filter(TrainingClip.verdict.in_(("hurto", "normal")),
                                         TrainingClip.feature_version == ia.FEATURE_VERSION)
        if body.client_id is not None:
            get_or_404(s, Client, body.client_id, "Cliente")
            q = q.filter(TrainingClip.client_id == body.client_id)
        total = q.with_entities(func.sum(TrainingClip.n_windows)).scalar() or 0
        if total > MAX_IA_TRAIN_WINDOWS:
            def n(x: int) -> str:
                return f"{x:,}".replace(",", ".")
            bad(f"Hay {n(total)} ventanas para entrenar y el servidor entrena hasta {n(MAX_IA_TRAIN_WINDOWS)} de una "
                f"vez: entrená por cliente o borrá clips normales que sobren (los más largos)")
        # (con la persona, el momento y la marca de cada ventana: los hurtos vistos y las falsas alarmas se cuentan
        # por marca y por persona, como avisaría en vivo)
        samples, groups, durations = ia.build_samples(q.order_by(TrainingClip.id).all())
        started = time.monotonic()
        try:
            spec, metrics = ia.train(samples, groups, body.target_recall, durations)
        except ia.NotEnoughData as exc:
            raise HTTPException(422, str(exc)) from exc
        used = len(set(groups))
        log.info("IA de hurtos entrenada por %s en %.1f s: %d ventanas de %d clips", user.username,
                 time.monotonic() - started, len(samples), used)
        m = TheftModel(client_id=body.client_id, spec=spec, metrics=metrics, n_clips=used, active=False,
                       created_by=user.id)
        s.add(m)
        s.commit()
        return theft_model_dict(m, clip_names(s))

    @app.get("/api/training/ia/models")
    def list_theft_models(client_id: int | None = None, _: User = Depends(staff), s=Depends(db)) -> list[dict]:
        names = clip_names(s)
        return [theft_model_dict(m, names) for m in theft_models_of(s, client_id)]

    @app.post("/api/training/ia/models/{mid}/activate")
    def activate_theft_model(mid: int, user: User = Depends(staff), s=Depends(db)) -> dict:
        """Lo prende para su alcance (un cliente, o todos) y apaga el que estaba. Las PCs y máquinas lo toman en la
        próxima configuración (se piden ya: sube `config_rev`)."""
        m = get_or_404(s, TheftModel, mid, "Modelo")
        names = clip_names(s)
        if not theft_model_dict(m, names)["usable"]:
            raise HTTPException(409, "Ese modelo se entrenó con otra versión de los rasgos: entrená uno nuevo")
        s.query(TheftModel).filter(TheftModel.client_id.is_(None) if m.client_id is None
                                   else TheftModel.client_id == m.client_id).update({"active": False})
        m.active = True
        bump_rev(s)
        s.commit()
        log.info("IA de hurtos %s activada por %s (%s)", m.id, user.username, m.client_id or "todos los clientes")
        rebalance(s, force=True)  # con la IA, las cámaras miran posturas: pesan más
        return theft_model_dict(m, names)

    @app.post("/api/training/ia/models/{mid}/deactivate")
    def deactivate_theft_model(mid: int, user: User = Depends(staff), s=Depends(db)) -> dict:
        m = get_or_404(s, TheftModel, mid, "Modelo")
        m.active = False
        bump_rev(s)
        s.commit()
        log.info("IA de hurtos %s apagada por %s", m.id, user.username)
        rebalance(s, force=True)
        return theft_model_dict(m, clip_names(s))

    @app.get("/api/training/export.csv")
    def export_labels(_: User = Depends(staff), s=Depends(db)) -> Response:
        import csv
        import io

        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["event_id", "client_id", "camera_id", "source", "type", "label", "score", *FEATURE_NAMES])
        for e in s.query(Event).filter(Event.label.isnot(None)).order_by(Event.id):
            w.writerow([e.id, e.client_id, e.camera_id, e.source, e.type, e.label, e.score,
                        *[(e.features or {}).get(k, "") for k in FEATURE_NAMES]])
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=etiquetas.csv"})

    # ------------------------------------------------------------ «Entrenar objetos» (server/objetos.py)
    objetos.install(app, db=db, staff=staff, admin_only=admin_only, current_agent=current_agent, storage=storage,
                    get_or_404=get_or_404, plan_names=PLAN_NAMES, max_video_bytes=st.max_import_bytes)

    # ------------------------------------------------------------ limpieza diaria (Vercel Cron)
    # ------------------------------------------------------------ avisos del sistema (server/vigilante.py)
    def watch_snapshot(s, now: datetime) -> tuple[list[vigilante.Cam], list[vigilante.Proc]]:
        """Las cámaras que se analizan en las máquinas (y si ahora toca mirarlas) y los procesos de las máquinas."""
        cams, (w_now,) = camera_weights(s, [now])
        agents = server_agents(s)
        by_id = {a.id: a for a in agents}
        status: dict[int, dict] = {}  # cámara → lo que informó la máquina que la tiene
        for a in agents:
            for cs in (a.last_status or {}).get("cameras") or []:
                if isinstance(cs, dict) and isinstance(cs.get("camera_id"), int):
                    status.setdefault(a.id, {})[cs["camera_id"]] = cs
        names = dict(s.query(Client.id, Client.name).filter(Client.id.in_({c.client_id for c in cams}))) if cams else {}

        def num(v) -> float | None:
            return float(v) if type(v) in (int, float) else None

        out = []
        for c in cams:
            a = by_id.get(c.agent_id) if c.agent_id else None
            cs = (status.get(c.agent_id) or {}).get(c.id) or {}
            out.append(vigilante.Cam(
                c.id, c.name, c.client_id, names.get(c.client_id) or f"cliente {c.client_id}",
                should_run=w_now.get(c.id, 0.0) > 0, agent_id=a.id if a else None,
                agent_online=bool(a and is_online(a, now) and not is_leaving(a)),
                state=cs.get("state") if isinstance(cs.get("state"), str) else None,
                state_age_s=num(cs.get("state_age_s")), frame_age_s=num(cs.get("last_frame_age_s"))))
        procs = [vigilante.Proc(a.id, a.name, a.instance_id or f"agente-{a.id}", is_online(a, now), a.last_seen,
                                draining=bool(a.draining), leaving=is_leaving(a)) for a in agents]
        return out, procs

    def system_send(text: str) -> bool:
        """Manda un aviso del sistema por Telegram y mail. True si llegó por algún lado."""
        ok = False
        if st.telegram_token:
            for chat in st.system_telegram_chats:
                try:
                    _telegram(st.telegram_token, chat, text[:4000], None, 8.0)
                    ok = True
                except Exception as exc:  # noqa: BLE001 — un canal caído no frena los otros
                    log.warning("aviso del sistema por Telegram no salió: %s", type(exc).__name__)
        if st.resend_api_key and st.email_from and st.system_emails:
            try:
                first = text.split("\n\n", 2)[1] if "\n\n" in text else text
                r = httpx.post("https://api.resend.com/emails", headers={"Authorization": f"Bearer {st.resend_api_key}"},
                               json={"from": st.email_from, "to": st.system_emails, "text": text,
                                     "subject": "Analítica Crítica: " + first.split("\n")[0][:120]}, timeout=8.0)
                r.raise_for_status()
                ok = True
            except Exception as exc:  # noqa: BLE001
                log.warning("aviso del sistema por mail no salió: %s", type(exc).__name__)
        return ok

    def system_channels() -> list[str]:
        out = []
        if st.telegram_token and st.system_telegram_chats:
            out.append("telegram")
        if st.resend_api_key and st.email_from and st.system_emails:
            out.append("mail")
        return out

    def watch_once(s, now: datetime | None = None) -> dict:
        now = now or utcnow()
        cams, procs = watch_snapshot(s, now)
        found = vigilante.problems(cams, procs, now)
        try:
            state = json.loads(setting(s, "vigilante", "{}") or "{}")
        except ValueError:
            state = {}
        new_state, notice = vigilante.step(state if isinstance(state, dict) else {}, found, now)
        channels = system_channels()
        lines = list(notice.lines)
        key = vigilante.channels_key(st.system_telegram_chats, st.system_emails) if channels else ""
        hello = bool(channels) and new_state.get("_canales") != key
        if hello:
            lines.insert(0, vigilante.HELLO + ("" if found else " Ahora está todo andando."))
        delivered = bool(lines) and bool(channels) and system_send(vigilante.Notice(lines).text())
        if delivered:
            new_state["_canales"] = key
        elif notice:  # no salió: se vuelve a intentar en la próxima vuelta (no queda como avisado)
            for k, rec in new_state.items():
                if not k.startswith("_"):
                    rec["sent"] = (state.get(k) or {}).get("sent")
            for k, prev in state.items():  # lo que volvió y no se pudo avisar: se avisa la próxima vez
                if not k.startswith("_") and k not in new_state and isinstance(prev, dict) and prev.get("sent"):
                    new_state[k] = {**prev, "gone": True}
        set_setting(s, "vigilante", json.dumps(new_state, ensure_ascii=False))
        s.commit()
        return {"problems": {k: p.text for k, p in found.items()}, "sent": delivered, "messages": len(lines),
                "channels": channels}

    @app.get("/api/cron/vigilante")
    def cron_watch(authorization: str = Header(""), s=Depends(db)) -> dict:
        if not st.cron_secret or not secrets.compare_digest(authorization, f"Bearer {st.cron_secret}"):
            raise HTTPException(401, "No autorizado")
        if s.get_bind().dialect.name == "postgresql" and \
                not s.execute(select(func.pg_try_advisory_xact_lock(727002))).scalar():
            return {"skipped": True}  # (otra vuelta corriendo)
        if setting(s, "clip_groups", "") != "1":  # una vez: juntar las alertas de antes que llevan el mismo video
            try:
                n = regroup_clips(s, utcnow() - timedelta(days=st.retention_days))
                set_setting(s, "clip_groups", "1")
                s.commit()
                log.info("Alertas del mismo video juntadas: %d", n)
            except Exception:  # noqa: BLE001 - no puede frenar los avisos del sistema
                s.rollback()
                log.exception("No se pudieron juntar las alertas del mismo video")
        out = watch_once(s)  # (primero: su commit suelta el candado; la limpieza, que también hace commit, después)
        try:  # los clips que armó la máquina y que el del grabador ya reemplazó (dos vueltas a la vez no se pisan)
            purge_stale_files(s)
        except Exception:  # noqa: BLE001 - no puede frenar los avisos del sistema
            s.rollback()
            log.exception("No se pudieron borrar los clips reemplazados")
        return out

    @app.get("/api/system/watch")
    def system_watch(_: User = Depends(admin_only), s=Depends(db)) -> dict:
        """Qué ve el vigilante ahora (sin avisar ni cambiar nada) y por dónde avisaría."""
        now = utcnow()
        cams, procs = watch_snapshot(s, now)
        return {"problems": {k: p.text for k, p in vigilante.problems(cams, procs, now).items()},
                "channels": system_channels()}

    @app.get("/api/cron/cleanup")
    def cron_cleanup(authorization: str = Header(""), s=Depends(db)) -> dict:
        if not st.cron_secret or not secrets.compare_digest(authorization, f"Bearer {st.cron_secret}"):
            raise HTTPException(401, "No autorizado")
        cutoff = utcnow() - timedelta(days=st.retention_days)
        # también los videos subidos para entrenar («importado») y los ejemplos de «Configurar…» («ajuste»): son fotos
        # de personas y la Ley 18.331 pide no guardarlas más de lo necesario (los etiquetados conservan sus datos)
        old = (s.query(Event).filter(Event.source.in_(("vivo", "alarma", "prueba", "importado", "ajuste")),
                                     Event.received_at < cutoff)
               .order_by(Event.id).limit(2000).all())
        unlabeled = [e for e in old if not e.label]
        labeled = [e for e in old if e.label and (e.snapshot_path or e.clip_path)]
        # sin etiqueta: se borran; etiquetados: se borra el video pero se conservan los datos para entrenar
        delete_event_media(unlabeled + labeled)
        for e in unlabeled:
            s.delete(e)
        for e in labeled:
            e.snapshot_path = e.clip_path = None
        # alarmas sin evento (sin persona, sin cámara, error): solo sirven de estadística, se guardan 14 días
        s.query(Alarm).filter(Alarm.event_id.is_(None), Alarm.status != "procesando",
                              Alarm.received_at < utcnow() - timedelta(days=14)).delete(synchronize_session=False)
        # los videos subidos para entrenar, ya analizados: el archivo se borra (quedan la fila, sus incidentes y eventos)
        done = (s.query(VideoImport).filter(VideoImport.status.notin_(("subiendo", "procesando")),
                                            VideoImport.created_at < cutoff, VideoImport.storage_path != "")
                .limit(200).all())
        storage.remove([i.storage_path for i in done if i.storage_path])
        for i in done:
            i.storage_path = ""
        # «Entrenar IA hurtos»: la copia del video (son personas: Ley 18.331); quedan los datos de la IA y las marcas
        tv = (s.query(TrainingClip).options(defer(TrainingClip.windows))
              .filter(TrainingClip.video_path.is_not(None), TrainingClip.video_at < cutoff).limit(200).all())
        if tv:
            storage.remove([c.video_path for c in tv])
            for c in tv:
                c.video_path, c.video_size = None, None
        s.query(CredentialAccess).filter(CredentialAccess.at < utcnow() - timedelta(days=90)).delete(
            synchronize_session=False)
        s.query(AppCrash).filter(AppCrash.at < utcnow() - timedelta(days=60)).delete(synchronize_session=False)
        # «Entrenar objetos»: fotos y videos que empezaron a subir y no terminaron (la app se cerró a mitad)
        day = utcnow() - timedelta(days=1)
        half = s.query(ObjectImage).filter(ObjectImage.status == "subiendo", ObjectImage.created_at < day).limit(2000).all()
        half_paths = [i.path for i in half]
        if half:
            s.query(ObjectImage).filter(ObjectImage.id.in_([i.id for i in half])).delete(synchronize_session=False)
        for j in s.query(ObjectJob).filter(ObjectJob.status == "subiendo", ObjectJob.created_at < day):
            half_paths.append(j.storage_path)
            j.status, j.error, j.storage_path = "error", "El video no terminó de subir", None
        if half_paths:
            storage.remove([p for p in half_paths if p])
        s.query(SessionToken).filter(SessionToken.expires_at < utcnow()).delete()
        # intentos fallidos viejos (y las IPs conocidas vencidas): la tabla no crece sin fin
        s.query(LoginFailure).filter(LoginFailure.first_at < utcnow() - timedelta(days=1),
                                     (LoginFailure.locked_until.is_(None)) | (LoginFailure.locked_until < utcnow())
                                     ).delete(synchronize_session=False)
        # máquinas de análisis que no se ven hace días: en la nube se terminan (Spot) y cada máquina nueva se da
        # de alta con otro nombre. Si alguna vuelve, se da de alta sola de nuevo.
        gone = [a for a in server_agents(s) if not a.last_seen or utcnow() - a.last_seen > MACHINE_FORGET]
        for a in gone:
            s.query(Camera).filter_by(agent_id=a.id).update({"agent_id": None})
            s.query(VideoImport).filter_by(claimed_by=a.id).update({"claimed_by": None})
            s.query(ObjectJob).filter_by(claimed_by=a.id).update({"claimed_by": None})
            s.delete(a)
        if gone:
            bump_rev(s)
        s.commit()
        try:  # (por si la revisión de cada 5 minutos dejó clips reemplazados sin borrar)
            purge_stale_files(s, 5000)
        except Exception:  # noqa: BLE001
            s.rollback()
        if gone:
            rebalance(s, force=True)
        return {"deleted": len(unlabeled), "media_removed": len(labeled), "retention_days": st.retention_days,
                "machines_removed": len(gone), "videos_removed": len(done), "training_videos_removed": len(tv)}

    # cabeceras de seguridad: en Vercel las pone vercel.json (también a public/, que sirve su CDN); acá, cuando el servidor
    # sirve la web (local o Docker). Las respuestas de la API no se guardan en ningún caché (traen datos de clientes),
    # salvo las que dicen otra cosa (las redirecciones a los archivos firmados)
    secure_headers = {} if st.on_vercel else {"Content-Security-Policy": CSP, **SECURITY_HEADERS}

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        for k, v in secure_headers.items():
            response.headers.setdefault(k, v)
        if request.url.path.startswith("/api/") and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        return response

    if not st.serve_public:
        @app.get("/", include_in_schema=False)
        def root():
            return RedirectResponse("/index.html", status_code=307)

    if st.serve_public and PUBLIC_DIR.exists():
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="public")
    return app


def _misconfigured_app(missing: list[str]) -> FastAPI:
    app = FastAPI(title="Analítica Crítica (falta configuración)", docs_url=None, redoc_url=None, openapi_url=None)
    msg = ("Falta configurar en Vercel (Settings > Environment Variables) y volver a desplegar: "
           + ", ".join(missing))
    log.error(msg)

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    def not_configured(rest: str):
        raise HTTPException(503, msg)

    return app


def _naive_utc(dt: datetime | None) -> datetime | None:
    if dt is None or dt.tzinfo is None:
        return dt
    return dt.astimezone(timezone.utc).replace(tzinfo=None)
