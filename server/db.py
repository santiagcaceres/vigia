from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, create_engine,
                        event, inspect, text)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import NullPool

log = logging.getLogger("vigia.db")
# vendedor (2 dic): solo mira, en la web, las métricas (con el PDF) y la imagen en vivo con la IA de todos los clientes;
# no toca nada, no ve alertas ni datos de conexión de las cámaras ni de contacto de los clientes, y no entra a la app
# revisor (22 dic, el dueño: «dos operadores solamente para evaluar alertas»): en la app, solo la pestaña «Alertas»
ROLES = ("admin", "entrenador", "revisor", "vendedor", "cliente")


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def iso(dt: datetime | None) -> str | None:
    return dt.isoformat(timespec="seconds") + "Z" if dt else None


class Base(DeclarativeBase):
    pass


class Client(Base):
    __tablename__ = "clients"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    timezone: Mapped[str] = mapped_column(String(64), default="America/Argentina/Buenos_Aires")
    # Contacto del cliente: se usa SOLO cuando un empleado decide avisarle de un hurto.
    telegram_chat_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    contact_whatsapp: Mapped[str | None] = mapped_column(String(32), nullable=True)  # formato +5989...
    contact_email: Mapped[str | None] = mapped_column(String(200), nullable=True)
    webhook_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # planes contratados: "hurto" (alertas), "comercio" (gente, tiempos, destinos), "estacion" (vehículos, pistero, tienda)
    plans: Mapped[list] = mapped_column(JSON, default=lambda: ["hurto"])
    # horario del local por día (core/schedule.py): fuera de horario la PC central no abre el video
    hours: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # dónde se analizan sus cámaras: general (el ajuste de Administración) | pcs | servidores
    analysis_location: Mapped[str] = mapped_column(String(20), default="general")
    # Hik-Connect for Teams (video de Hikvision sin abrir puertos): clave de la API del equipo del cliente
    hc_app_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    hc_secret_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    hc_api_url: Mapped[str | None] = mapped_column(String(255), nullable=True)  # vacío = se busca la región
    hc_code_enc: Mapped[str | None] = mapped_column(Text, nullable=True)  # código de cifrado de video de sus grabadores
    # cómo se llega a sus grabadores: hikconnect (AppKey, sin abrir puertos) | ip (IP o DDNS y los puertos del router).
    # Con «ip», los datos del grabador quedan acá: sus cámaras se cargan eligiendo solo los canales (30 oct)
    cam_access: Mapped[str | None] = mapped_column(String(12), nullable=True)
    ip_host: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ip_rtsp_port: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ip_http_port: Mapped[int | None] = mapped_column(Integer, nullable=True)  # vacío = la página no está abierta
    ip_username: Mapped[str | None] = mapped_column(String(80), nullable=True)
    ip_password_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    # «demora estándar» por sector: {nombre_de_zona: segundos}. Si el tiempo promedio en esa zona supera el umbral,
    # el Resumen del cliente y el PDF marcan «demora en <zona>». Es solo para mostrar: no lo usa el agente. (10 nov)
    zone_limits: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # avisos de la revisión del reporte (core/calidad.py) que en este cliente no aplican («no tiene tienda»)
    report_skip: Mapped[list | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(80), unique=True)
    password_hash: Mapped[str] = mapped_column(String(300))
    role: Mapped[str] = mapped_column(String(20))
    client_id: Mapped[int | None] = mapped_column(ForeignKey("clients.id"), nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class SessionToken(Base):
    __tablename__ = "sessions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    expires_at: Mapped[datetime] = mapped_column(DateTime)


class LoginFailure(Base):
    """Intentos fallidos de entrar (usuario o clave mal, clave de máquinas, clave actual al cambiarla), para frenar a
    quien prueba claves: `key` es la huella de «ip|usuario», «ip» o «usuario» (server/main.py `Throttle`). Vercel no
    guarda nada entre pedidos: por eso va en la base."""
    __tablename__ = "login_failures"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    count: Mapped[int] = mapped_column(Integer, default=0)
    first_at: Mapped[datetime] = mapped_column(DateTime)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class CredentialAccess(Base):
    """Registro de cada vez que la PC de un usuario recibió los datos para abrir una cámara (con la clave del grabador):
    para saber quién bajó qué y frenar a quien pide las de todos los clientes de golpe (server/main.py
    `log_credentials`). Se borra a los 90 días."""
    __tablename__ = "credential_access"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    agent_id: Mapped[int] = mapped_column(Integer, index=True)
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    camera_id: Mapped[int] = mapped_column(Integer)
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    what: Mapped[str] = mapped_column(String(12))  # view | tune | stream
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class AppCrash(Base):
    """Un cierre inesperado de la app de escritorio, informado por la propia app al volver a abrir (24 dic: a un
    revisor la app «lo sacaba del programa» y no había forma de saber dónde se caía sin ir a su PC). `kind`: "caida"
    (una librería tiró abajo el programa: lo que dejó faulthandler) o "cierre" (no cerró bien: se cayó, la cerró
    Windows por no responder o se apagó la PC; con lo último que estaba haciendo). Se borra a los 60 días."""
    __tablename__ = "app_crashes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    kind: Mapped[str] = mapped_column(String(12), default="caida")
    version: Mapped[str | None] = mapped_column(String(20), nullable=True)
    platform: Mapped[str | None] = mapped_column(String(80), nullable=True)
    happened: Mapped[str | None] = mapped_column(String(40), nullable=True)  # cuándo, según la PC
    doing: Mapped[str | None] = mapped_column(String(400), nullable=True)  # lo último que hacía la app
    text: Mapped[str] = mapped_column(Text, default="")


class StaleFile(Base):
    """Un archivo del almacenamiento que ya no usa nadie y se borra un rato después: el clip que armó la máquina,
    cuando el del grabador (más fluido) lo reemplaza. No se borra en el acto porque el navegador guarda por 10 minutos
    a dónde llevaba el link del clip: una página abierta se quedaría con el video roto. Lo borra la revisión de cada
    5 minutos (server/main.py `purge_stale_files`)."""
    __tablename__ = "stale_files"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    path: Mapped[str] = mapped_column(String(300))
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class Agent(Base):
    """PC que corre el análisis. Con client_id es el agente de un local; con client_id NULL es
    un agente *central* (la PC de la empresa) que atiende las cámaras que se le asignen, de
    cualquier cliente, llegando a cada DVR por VPN. Con kind="servidor" es una **máquina de análisis**
    (servidor en la nube, sin pantalla): el servidor le reparte las cámaras solo (server/pool.py)."""
    __tablename__ = "agents"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int | None] = mapped_column(ForeignKey("clients.id"), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(120))
    # la PC de un usuario (admin o empleado): analiza y muestra las cámaras que el admin le asigna
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    process_imports: Mapped[bool] = mapped_column(Boolean, default=True)
    kind: Mapped[str] = mapped_column(String(20), default="pc")  # pc | servidor
    capacity: Mapped[float | None] = mapped_column(Float, nullable=True)  # máquinas: cámaras de hurto a 5 fps
    instance_id: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)  # en la nube
    draining: Mapped[bool] = mapped_column(Boolean, default=False)  # se la vacía para apagarla
    last_seen: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_status: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Camera(Base):
    __tablename__ = "cameras"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    agent_id: Mapped[int | None] = mapped_column(ForeignKey("agents.id", ondelete="SET NULL"), nullable=True)
    name: Mapped[str] = mapped_column(String(120))
    brand: Mapped[str] = mapped_column(String(20), default="hikvision")  # hikvision | dahua
    host: Mapped[str] = mapped_column(String(255), default="")
    username: Mapped[str] = mapped_column(String(120), default="admin")
    password_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    channel: Mapped[int] = mapped_column(Integer, default=1)
    rtsp_port: Mapped[int] = mapped_column(Integer, default=554)
    http_port: Mapped[int] = mapped_column(Integer, default=80)
    detect_stream: Mapped[str] = mapped_column(String(10), default="sub")
    nvr_clips: Mapped[bool] = mapped_column(Boolean, default=True)
    playback_time: Mapped[str] = mapped_column(String(10), default="local")
    source_url_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    detector: Mapped[str] = mapped_column(String(20), default="yolo")
    process_fps: Mapped[float] = mapped_column(Float, default=5.0)
    zones: Mapped[list] = mapped_column(JSON, default=list)
    rules: Mapped[dict] = mapped_column(JSON, default=dict)
    # gestos de ocultamiento (core/gestos.py: mano al bolsillo, en la ropa, en la bolsa), aparte de `rules` porque un
    # agente viejo rechaza nombres que no conoce. NULL = los del tipo de cámara; {"enabled": []} = apagados a propósito
    gestures: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # detección de personas (core/deteccion.py): {"sensitivity": 1..10, "far": bool}. Más sensibilidad = ve personas
    # más chicas o borrosas (y confunde más cosas); «far» = además analiza la imagen en 4 partes (personas lejos, unas
    # 5 veces el detector). NULL = sensibilidad 5 (como siempre) y sin «personas lejos»
    detection: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # qué mide de lo que contrató su cliente (Client.plans: hurto, comercio, estacion). NULL = todo lo del cliente;
    # lista = solo eso (siempre parte de lo del cliente: una cámara de adentro mide gente y una de afuera, vehículos)
    plans: Mapped[list | None] = mapped_column(JSON, nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    # "vivo": el agente mira el stream las 24 h. "alarmas": solo analiza el tramo de video de cada
    # alarma que el DVR manda a Hik-Partner Pro (mucho más barato: una PC atiende muchos locales).
    mode: Mapped[str] = mapped_column(String(20), default="vivo")  # vivo | alarmas | alarmas_equipo
    hpp_serial: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)  # serie del DVR en HPP
    hc_resource_id: Mapped[str | None] = mapped_column(String(64), nullable=True)  # cámara en Hik-Connect
    # qué mira la cámara: decide qué reglas se aplican (góndola, caja, entrada, depósito, calle, surtidor)
    profile: Mapped[str] = mapped_column(String(20), default="general")
    # con el local cerrado: apagada (no se abre el video) | alarmas (escucha al grabador) | vivo (sigue 24 h)
    off_hours: Mapped[str] = mapped_column(String(20), default="apagada")
    # dónde se analiza: general (lo que diga su cliente) | pcs | servidores
    analysis_location: Mapped[str] = mapped_column(String(20), default="general")
    # quién la revisa (admin o empleado). Quién la analiza es `agent_id`: la PC de ese usuario (modo «pcs») o
    # la máquina de análisis que le toque (modo «servidores», lo reparte server/pool.py)
    operator_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True,
                                                    index=True)
    alarm_cfg: Mapped[dict] = mapped_column(JSON, default=dict)  # tipos de alarma, segundos antes/después
    # puesta a punto («Ajustar» en la app): None = sin ajustar | en_ajuste | aprobada (quién, cuándo y notas)
    tuning: Mapped[str | None] = mapped_column(String(20), nullable=True)
    tuned_by: Mapped[str | None] = mapped_column(String(60), nullable=True)
    tuned_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    tuning_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    preview_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # vista en vivo: el panel marca que alguien la está mirando; la PC central sube cuadros mientras dure
    live_requested_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    preview_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # desde cuándo está marcada para analizar (tope de las máquinas, 24 nov): una recién marcada ocupa su lugar aunque
    # todavía no haya dado imagen; una que no da imagen hace días deja de ocuparlo. None = de antes, o no se analiza
    analyze_since: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class VideoImport(Base):
    __tablename__ = "imports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id"), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    storage_path: Mapped[str] = mapped_column(String(500))
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    recorded_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)  # hora local de inicio
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    # subiendo | en_cola | procesando | listo | error
    status: Mapped[str] = mapped_column(String(20), default="subiendo", index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    claimed_by: Mapped[int | None] = mapped_column(ForeignKey("agents.id", ondelete="SET NULL"), nullable=True)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Event(Base):
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    uuid: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id"), index=True)
    source: Mapped[str] = mapped_column(String(12), default="vivo")  # vivo | importado
    import_id: Mapped[int | None] = mapped_column(ForeignKey("imports.id"), nullable=True, index=True)
    type: Mapped[str] = mapped_column(String(40), index=True)
    severity: Mapped[str] = mapped_column(String(10))
    zone: Mapped[str | None] = mapped_column(String(120), nullable=True)
    description: Mapped[str] = mapped_column(String(500))
    track_id: Mapped[int] = mapped_column(Integer, default=0)
    video_ts: Mapped[float] = mapped_column(Float, default=0.0)
    occurred_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    received_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    features: Mapped[dict] = mapped_column(JSON, default=dict)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    alert: Mapped[bool] = mapped_column(Boolean, default=True)
    snapshot_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    clip_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    clip_source: Mapped[str | None] = mapped_column(String(10), nullable=True)
    label: Mapped[str | None] = mapped_column(String(20), nullable=True, index=True)
    note: Mapped[str | None] = mapped_column(String(500), nullable=True)
    labeled_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    labeled_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # alertas que llevan el mismo video (la máquina junta en un clip las que caen mientras se graba): el id de la
    # primera, en todas las del grupo (también en ella). En la lista van como una sola y se etiquetan juntas.
    clip_group: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)


class Alarm(Base):
    """Alarma de un DVR recibida desde Hik-Partner Pro (webhook). La PC central baja el tramo
    de video, lo analiza y, si hay una persona, lo convierte en un evento para revisar.

    Estados: pendiente -> procesando -> con_persona | sin_persona | error.
    Sin cámara configurada para esa serie/canal: sin_camara. Tipo no vigilado: ignorada.
    Origen (`source`): "hpp" (webhook de Hik-Partner Pro) o "equipo" (el grabador le avisó al agente).
    """
    __tablename__ = "alarms"
    __table_args__ = (UniqueConstraint("dedup_key", name="uq_alarms_dedup"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dedup_key: Mapped[str] = mapped_column(String(160))
    client_id: Mapped[int | None] = mapped_column(ForeignKey("clients.id"), nullable=True, index=True)
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True,
                                                  index=True)
    device_serial: Mapped[str] = mapped_column(String(32), index=True)
    channel: Mapped[int] = mapped_column(Integer, default=1)
    event_type: Mapped[str] = mapped_column(String(40))
    source: Mapped[str] = mapped_column(String(10), default="hpp")  # hpp | equipo
    target: Mapped[str | None] = mapped_column(String(20), nullable=True)  # human / vehicle / others (si el DVR lo dice)
    first_at: Mapped[datetime] = mapped_column(DateTime, index=True)  # UTC, primer disparo
    last_at: Mapped[datetime] = mapped_column(DateTime)  # UTC, último disparo agrupado en esta alarma
    triggers: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(20), default="pendiente", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    stats: Mapped[dict] = mapped_column(JSON, default=dict)
    raw: Mapped[dict] = mapped_column(JSON, default=dict)
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id", ondelete="SET NULL"), nullable=True)
    claimed_by: Mapped[int | None] = mapped_column(ForeignKey("agents.id", ondelete="SET NULL"), nullable=True)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    received_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class Incident(Base):
    """Hurto real marcado a mano en un video importado (para medir qué detecta el sistema)."""
    __tablename__ = "incidents"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    import_id: Mapped[int] = mapped_column(ForeignKey("imports.id", ondelete="CASCADE"), index=True)
    start_s: Mapped[float] = mapped_column(Float)
    end_s: Mapped[float] = mapped_column(Float)
    note: Mapped[str | None] = mapped_column(String(300), nullable=True)


class ClientReport(Base):
    """Aviso que un empleado le manda al cliente con el clip de un posible hurto.

    Genera un link público, temporal y sin login, para que el dueño vea el clip desde
    el celular. Se envía por los canales que tenga configurados el cliente (portal siempre,
    + Telegram / WhatsApp / email / webhook si están disponibles).
    """
    __tablename__ = "client_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    public_token: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    message: Mapped[str] = mapped_column(String(1000), default="")
    channels: Mapped[list] = mapped_column(JSON, default=list)   # canales intentados
    delivery: Mapped[dict] = mapped_column(JSON, default=dict)   # resultado por canal
    status: Mapped[str] = mapped_column(String(12), default="enviado")  # enviado | parcial | error
    sent_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    sent_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    viewed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime)


class FilterModel(Base):
    __tablename__ = "filter_models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int | None] = mapped_column(ForeignKey("clients.id"), nullable=True)  # None = global
    spec: Mapped[dict] = mapped_column(JSON)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    n_samples: Mapped[int] = mapped_column(Integer, default=0)
    active: Mapped[bool] = mapped_column(Boolean, default=False)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class TrainingClip(Base):
    """Un clip subido desde la pestaña «Entrenar IA hurtos» de la app (9 nov). El análisis va acá; desde el 7 dic
    también una copia liviana del video (`video_path`, en el Storage: así cualquier operador lo ve desde su PC al
    marcar; se borra a los `RETENTION_DAYS` desde `video_at`, quedan los datos y las marcas). `windows` son los rasgos por persona y ventana de 3 s (core/hurto_ia.py,
    `person_windows`: `[{"track_id", "t0", "t1", "f": [...]}]`) con los que se entrena la IA de movimientos de hurto;
    `marks` = dónde hubo hurto (`[{"start", "end", "track_id", "kind"}]`); `data_path` = el .json.gz con los cuadros
    (recuadros, esqueletos y bolsos) en el Storage, para dibujar el esqueleto en otra PC o recalcular los rasgos si
    cambia su versión. `n_windows` se guarda aparte para listar sin leer `windows` (puede pesar megas)."""
    __tablename__ = "training_clips"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    uuid: Mapped[str] = mapped_column(String(40), unique=True, index=True)  # sale del archivo (la app)
    name: Mapped[str] = mapped_column(String(200))
    client_id: Mapped[int | None] = mapped_column(ForeignKey("clients.id", ondelete="SET NULL"), nullable=True,
                                                  index=True)
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True,
                                                  index=True)
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    fps: Mapped[float] = mapped_column(Float, default=0.0)  # cuadros por segundo analizados
    width: Mapped[int] = mapped_column(Integer, default=0)  # del cuadro analizado (píxeles cuadrados)
    height: Mapped[int] = mapped_column(Integer, default=0)
    verdict: Mapped[str] = mapped_column(String(12), default="sin_marcar")  # hurto | normal | sin_marcar
    marks: Mapped[list] = mapped_column(JSON, default=list)
    windows: Mapped[list] = mapped_column(JSON, default=list)
    n_windows: Mapped[int] = mapped_column(Integer, default=0)
    feature_version: Mapped[int] = mapped_column(Integer, default=1)
    people: Mapped[int] = mapped_column(Integer, default=0)  # personas distintas que siguió el análisis
    data_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # la copia liviana del video (`training/clips/<uuid>.mp4`): None hasta que llega entera
    video_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    video_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    video_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class TheftModel(Base):
    """IA de movimientos de hurto entrenada con los clips marcados (core/hurto_ia.py `train`). `client_id` NULL = para
    todos los clientes; uno activo por alcance. Viaja a las cámaras que miden hurtos en `analysis["ia_hurto"]`: el
    del cliente si tiene uno activo, si no el de todos."""
    __tablename__ = "theft_models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int | None] = mapped_column(ForeignKey("clients.id"), nullable=True, index=True)
    spec: Mapped[dict] = mapped_column(JSON)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    n_clips: Mapped[int] = mapped_column(Integer, default=0)
    active: Mapped[bool] = mapped_column(Boolean, default=False)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ObjectModel(Base):
    """Un objeto que se le enseña a la IA (pestaña «Entrenar objetos», 18 nov): «Pallets» con sus clases (core/objetos.py,
    `clean_classes`), el plan de métricas donde se va a medir y, si es de un cliente, cuál (NULL = para todos).
    `active_version_id`: la versión entrenada que se usa (pre-marca las fotos nuevas y, más adelante, mide en las
    cámaras)."""
    __tablename__ = "object_models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(80))
    classes: Mapped[list] = mapped_column(JSON, default=list)
    plan: Mapped[str] = mapped_column(String(20), default="objetos")
    key_max: Mapped[int] = mapped_column(Integer, default=0)  # la clave de clase más alta que se usó (no se reusa)
    client_id: Mapped[int | None] = mapped_column(ForeignKey("clients.id", ondelete="SET NULL"), nullable=True,
                                                  index=True)
    notes: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    active_version_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ObjectImage(Base):
    """Una foto para entrenar un objeto. Está en el Storage (`path`, JPEG de hasta 1280 px); `boxes` = lo que marcó una
    persona, `proposed` = lo que propone la IA (con `p`), `status` subiendo | sin_marcar | marcada | descartada (una
    marcada sin recuadros = «no hay ninguno»: también enseña). `split`: prueba | entrenar (fijo por foto)."""
    __tablename__ = "object_images"
    __table_args__ = (UniqueConstraint("model_id", "uuid", name="uq_object_image"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("object_models.id", ondelete="CASCADE"), index=True)
    uuid: Mapped[str] = mapped_column(String(40))
    path: Mapped[str] = mapped_column(String(500))
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    source: Mapped[str] = mapped_column(String(12), default="foto")  # foto | video | camara
    source_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True)
    job_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)  # el video del que salió
    video_ts: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(12), default="subiendo", index=True)
    split: Mapped[str] = mapped_column(String(10), default="entrenar")
    boxes: Mapped[list] = mapped_column(JSON, default=list)
    proposed: Mapped[list] = mapped_column(JSON, default=list)
    proposed_by: Mapped[str | None] = mapped_column(String(80), nullable=True)
    doubt: Mapped[float] = mapped_column(Float, default=0.0)
    labeled_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    labeled_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ObjectJob(Base):
    """Un trabajo para las máquinas de análisis: `kind` video (sacar fotos de un video subido) | premarcar (que la IA
    proponga recuadros en las fotos sin marcar) | entrenar. `status` subiendo | en_cola | procesando | listo | error |
    cancelado. Los toma una máquina que pueda hacerlo (`/api/agent/objects/next`)."""
    __tablename__ = "object_jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("object_models.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(12))
    status: Mapped[str] = mapped_column(String(12), default="en_cola", index=True)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str | None] = mapped_column(String(300), nullable=True)
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    storage_path: Mapped[str | None] = mapped_column(String(500), nullable=True)  # el video subido
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True)
    claimed_by: Mapped[int | None] = mapped_column(ForeignKey("agents.id", ondelete="SET NULL"), nullable=True)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ObjectVersion(Base):
    """Un modelo entrenado de un objeto (versión 1, 2…): el .onnx (lo que usan las PCs y máquinas) y el .pt (para seguir
    entrenando desde ahí), las clases en el orden en que se entrenó y qué tan bien anduvo con las fotos de prueba."""
    __tablename__ = "object_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("object_models.id", ondelete="CASCADE"), index=True)
    number: Mapped[int] = mapped_column(Integer, default=1)
    job_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    classes: Mapped[list] = mapped_column(JSON, default=list)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    n_images: Mapped[int] = mapped_column(Integer, default=0)
    n_boxes: Mapped[int] = mapped_column(Integer, default=0)
    onnx_path: Mapped[str] = mapped_column(String(500))
    pt_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    trained_on: Mapped[str | None] = mapped_column(String(120), nullable=True)  # máquina y placa
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


def add_missing_columns(engine) -> list[str]:
    """create_all no agrega columnas nuevas a tablas que ya existen: las agrega acá (solo columnas
    que admiten NULL o tienen valor por defecto simple). Así no hace falta migrar a mano."""
    added = []
    insp = inspect(engine)
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not insp.has_table(table.name):
                continue
            have = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name in have:
                    continue
                ddl = col.type.compile(engine.dialect)
                default = col.default.arg if col.default is not None and col.default.is_scalar else None
                if isinstance(default, bool):
                    ddl += " DEFAULT " + ("TRUE" if default else "FALSE")
                elif isinstance(default, (int, float)):
                    ddl += f" DEFAULT {default}"
                elif isinstance(default, str):
                    ddl += " DEFAULT '" + default.replace("'", "''") + "'"
                conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {ddl}'))
                added.append(f"{table.name}.{col.name}")
    if added:
        log.warning("Columnas agregadas a la base: %s", ", ".join(added))
    return added


def normalize_url(url: str) -> str:
    """Acepta la cadena de conexión tal como la copia Supabase (postgresql://…)."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def make_session_factory(url: str, create_schema: bool = True):
    url = normalize_url(url)
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(engine, "connect")
        def _pragma(dbapi_conn, _):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()
    else:
        # Funciones serverless: sin pool propio (lo hace el pooler de Supabase, puerto 6543)
        # y sin sentencias preparadas, que el pooler en modo transacción no admite.
        engine = create_engine(url, poolclass=NullPool, connect_args={"prepare_threshold": None})
    if create_schema:
        ensure_schema(engine)
    return engine, sessionmaker(engine, expire_on_commit=False)


# Subir este número cada vez que cambie el esquema (tabla o columna nueva): el servidor solo
# vuelve a correr create_all / ALTER cuando la versión guardada en la base no coincide. Así un
# arranque en frío en Vercel hace una sola consulta en vez de inspeccionar todas las tablas.
SCHEMA_VERSION = "2026-12-26.1"


class CameraMetric(Base):
    """Métricas de una cámara por hora (hora local del cliente). `data` es el cubo de core/metrics.py.
    La PC central lo manda cada 5 minutos y se reemplaza entero (upsert por cámara y hora)."""
    __tablename__ = "camera_metrics"
    __table_args__ = (UniqueConstraint("camera_id", "bucket_start", name="uq_metric_camera_bucket"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"), index=True)
    bucket_start: Mapped[datetime] = mapped_column(DateTime, index=True)  # hora local del cliente, sin tz
    data: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class AppSetting(Base):
    """Ajustes generales: dónde se analizan las cámaras, clave para dar de alta máquinas, etc."""
    __tablename__ = "app_settings"
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="")


class SchemaMeta(Base):
    __tablename__ = "schema_meta"
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[str] = mapped_column(String(80))


def ensure_schema(engine) -> bool:
    """Crea o actualiza el esquema si hace falta. Devuelve True si tuvo que tocar algo."""
    try:
        with engine.connect() as conn:
            row = conn.execute(text("SELECT value FROM schema_meta WHERE key = 'version'")).first()
        if row and row[0] == SCHEMA_VERSION:
            return False
    except Exception:
        pass  # la tabla todavía no existe: hay que crear todo
    try:
        Base.metadata.create_all(engine)
        added = add_missing_columns(engine)
        with engine.begin() as conn:
            if "cameras.operator_id" in added:
                # quién revisa cada cámara salía de la PC que la analizaba (la PC de un usuario)
                conn.execute(text("UPDATE cameras SET operator_id = (SELECT user_id FROM agents WHERE agents.id = "
                                  "cameras.agent_id) WHERE operator_id IS NULL AND agent_id IN "
                                  "(SELECT id FROM agents WHERE user_id IS NOT NULL)"))
            if engine.dialect.name == "postgresql":
                # Las tablas quedan cerradas para la API pública de Supabase (anon/authenticated):
                # solo este servidor, conectado como dueño de la base, puede leerlas.
                for table in Base.metadata.sorted_tables:
                    conn.execute(text(f'ALTER TABLE "{table.name}" ENABLE ROW LEVEL SECURITY'))
            conn.execute(text("DELETE FROM schema_meta WHERE key = 'version'"))
            conn.execute(text("INSERT INTO schema_meta (key, value) VALUES ('version', :v)"), {"v": SCHEMA_VERSION})
        return True
    except Exception:
        log.exception("No se pudo crear o verificar el esquema (¿otra instancia lo está creando?)")
        return False
