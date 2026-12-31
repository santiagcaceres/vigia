from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from time import thread_time  # (aparte de `time`: las pruebas cambian ese reloj por uno de mentira)

import cv2

from core.agresion import KIND_NAMES, AggressionConfig
from core.analyzer import Analyzer, ClipReady, Finding
from core import caras, cotejo
from core.clips import clip_fps, video_duration, video_offset, write_mp4
from core.detectors import DetectionConfig, Detector, tuned
from core.gestos import GESTURE_NAMES, RETIRED_GESTURES
from core.imagen import square_pixels
from core.metrics import MetricsCollector
from core.motion import MotionGate
from core.pose import build_pose
from core.rules import RuleEngine, parse_config
from core.scorer import Scorer

from . import clip_fluido, forma, grabador
from .cameras import (AUTH_HOLD_S, build_camera, download_failure, download_nvr_clip, known_key_note,
                      retry_wait)
from .live import LiveStreamer, hud
from .outbox import Outbox, ServerClient

log = logging.getLogger("vigia.worker")
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;10000000|timeout;10000000")

PREVIEW_EVERY_SECONDS = 300
METRICS_EVERY_SECONDS = 300  # cada cuánto se mandan las métricas (gente, tiempos, vehículos) al servidor
# (el grabador tarda en tener disponible lo recién grabado: el clip se le pide más tarde, `grabador.waits`)


DISPLAY_INTERVAL = 0.1  # la ventana de la PC central no necesita más de 10 cuadros por segundo
# Ponerse al día (18 nov, la farmacia: los clips de la máquina salían en cámara lenta, «como fotos»): si analizar un
# cuadro tarda más que lo que tarda la cámara en mandar el siguiente, los cuadros se apilan; antes se analizaban todos
# en orden, cada vez más atrasados y con la hora de la PC (un clip de 3 s quedaba de 17 s y los gestos se medían
# lentos). Ahora, después de un cuadro lento, se saltean sin analizar los que ya estaban esperando (salen al instante:
# solo se decodifican) hasta llegar al vivo. Solo con RTSP: Hik-Connect y los HLS llegan en ráfagas y van con el reloj
# del video (`MediaClock`).
# «No da abasto» (24 nov): se medía por los cuadros salteados al ponerse al día, pero eso pasa cada vez que un análisis
# tarda más que UN cuadro del video (40 ms a 25 cuadros/s: normal con gente a la vista) y esos cuadros igual no se iban a
# analizar: la máquina de AWS avisaba 200 veces en 15 min con un tercio del procesador libre. Ahora es la parte de los
# cuadros que tocaba analizar y no se analizó porque los análisis tardaron más que el tiempo entre uno y otro.
SLOW_LOG_FRACTION = 0.10  # el registro lo avisa si en el minuto se analizó un 10 % menos de lo que tocaba
WAITING_GRAB_MAX_S = 0.02  # un cuadro que tardó menos que esto en salir ya estaba esperando (es viejo)
# con la placa pedida, la primera conexión (con OpenCV) cuenta los cuadros que manda la cámara este rato antes de pasar a
# la placa: lo que dice el video al abrir a veces es el doble de lo que manda (30 con 15), y con eso la placa no sabría
# cuántos baja ni cuántos informar
GPU_LEARN_S = 6.0
GPU_LEARN_SKIP_S = 1.5  # (lo primero no se cuenta: al conectar, algunos grabadores mandan de golpe lo que tenían)
# Video con la placa dentro del proceso (agent/video_av.py): si una cámara no abrió así por algo que no es la placa (el
# grabador no contestó, mandó algo raro al conectar), esa vez abre con OpenCV y a los 2 minutos se vuelve a probar con
# la placa (y si vuelve a fallar, el doble, hasta una hora). 27 nov, en la máquina de AWS: un corte del grabador de
# Cristino dejaba sus cámaras con el procesador hasta el próximo corte. Si el problema es de la placa, una hora.
AV_BACK_S = 120.0
AV_BACK_MAX_S = 3600.0
_AV_HW_ERROR = re.compile(r"cuda|hwaccel|hw_device|nvdec|cuvid|not supported|no capable|libnvcuvid", re.IGNORECASE)
CATCHUP_MAX_S = 5.0  # (por las dudas, como mucho 5 s seguidos salteando: después se analiza igual)
# filtro de movimiento (core/motion.py): qué parte de la imagen chica (96x54) tiene que cambiar para mirar el cuadro.
# Con «Personas lejos» se baja: alguien al fondo de un depósito (menos del ~8 % del alto) mueve menos puntos que eso y,
# con la escena quieta, se analizaría un cuadro cada 2 s hasta que el detector lo viera
MOTION_FRACTION = 0.0015
FAR_MOTION_FRACTION = 0.0005

_pose_lock = threading.Lock()
_pose_state: dict = {}  # "est": el estimador de postura del proceso (o None), una vez que se intentó armarlo


def shared_pose():
    """La postura de las personas (core/pose.py) para los gestos de ocultamiento y la IA de movimientos de hurto: un
    solo estimador para todas las cámaras del proceso (y las alarmas), armado la primera vez que una cámara lo pide.
    Sin el modelo (models/postura.onnx) o si no arranca, None: esas cámaras siguen sin gestos ni IA de hurtos, con
    todo lo demás igual, y queda una sola línea en el registro (no una por cámara ni por cada vez que se pide)."""
    with _pose_lock:
        if "est" not in _pose_state:
            try:
                _pose_state["est"] = build_pose()
            except Exception as exc:  # noqa: BLE001 - un modelo roto no puede dejar las cámaras sin analizar
                log.warning("No se pudo cargar la postura de las personas (%s): los gestos quedan apagados", exc)
                _pose_state["est"] = None
        return _pose_state["est"]


def without_detection(analysis: dict | None) -> dict:
    """El análisis sin la detección de personas (`analysis["detection"]`): para saber si lo único que cambió es la
    sensibilidad o «Personas lejos», que se aplican sin rehacer las reglas ni el conteo."""
    return without_keys(analysis, "detection")


def wants_gestures(analysis: dict | None, metrics_only: bool = False) -> bool:
    """La cámara tiene algún gesto de ocultamiento activado (`analysis["gestures"]`, aparte de `rules`). Nunca en
    una cámara de solo métricas: ahí no hay alertas ni clips."""
    g = (analysis or {}).get("gestures")
    # (un servidor viejo puede mandar solo «mano en la bolsa», que ya no se mira: eso es no tener gestos)
    return (not metrics_only and isinstance(g, dict) and isinstance(g.get("enabled"), (list, tuple))
            and any(x not in RETIRED_GESTURES for x in g["enabled"]))


_bad_specs: set[str] = set()  # modelos de la IA de hurtos que esta versión no puede usar (ya dichos en el registro)


def wants_aggression(analysis: dict | None, metrics_only: bool = False) -> bool:
    """La cámara mira agresiones y caídas (plan «Violencia y acoso», `analysis["agresion"]`, core/agresion.py). Nunca en una
    cámara de solo métricas."""
    a = (analysis or {}).get("agresion")
    return (not metrics_only and not (analysis or {}).get("metrics_only") and isinstance(a, dict)
            and bool(AggressionConfig.from_dict(a, strict=False).enabled))


def theft_spec(analysis: dict | None, metrics_only: bool = False) -> dict | None:
    """El detector de movimientos de hurto entrenado en la app (`analysis["ia_hurto"]`, core/hurto_ia.py), si esta
    versión lo puede usar; si no, None y la cámara sigue con todo lo demás igual: sin modelo, en una cámara de solo
    métricas (ahí no hay alertas ni clips), o con un modelo de otra versión de los rasgos o roto (de un servidor más
    nuevo: queda una línea en el registro, una sola vez por modelo)."""
    a = analysis or {}
    spec = a.get("ia_hurto")
    if metrics_only or a.get("metrics_only") or not isinstance(spec, dict):
        return None
    try:
        from core.hurto_ia import TheftModel

        if TheftModel(spec).ok:
            return spec
        why = "es de otra versión de los rasgos o está mal armado"
    except Exception as exc:  # noqa: BLE001 - un modelo raro no puede dejar la cámara sin analizar
        why = f"no se pudo leer ({type(exc).__name__}: {exc})"
    key = json.dumps(spec, sort_keys=True, default=str)[:4000]
    if key not in _bad_specs:
        _bad_specs.add(key)
        log.warning("El modelo de la IA de hurtos %s: esta versión no lo usa (actualizá la app o la máquina); el "
                    "resto del análisis sigue igual", why)
    return None


def wants_pose(analysis: dict | None, metrics_only: bool = False) -> bool:
    """Hay que mirar la postura de las personas: por los gestos de ocultamiento, las agresiones y caídas (plan
    «Violencia y acoso») o la IA de movimientos de hurto (que aprende con los esqueletos)."""
    return (wants_gestures(analysis, metrics_only) or wants_aggression(analysis, metrics_only)
            or theft_spec(analysis, metrics_only) is not None)


def without_keys(analysis: dict | None, *keys: str) -> dict:
    """El análisis sin esas claves: para saber si lo único que cambió es algo que se aplica sin rehacer las reglas ni
    el conteo (la detección de personas, el modelo de la IA de hurtos)."""
    return {k: v for k, v in (analysis or {}).items() if k not in keys}


class MetricsQueue:
    """Junta las métricas de todas las cámaras de la PC y las manda en un solo pedido (lo llama el agente
    cada 5 min). Antes cada cámara hacía su pedido: con 600 cámaras eran 5 millones de llamadas por mes."""

    MAX_PER_REQUEST = 500  # lo que acepta el servidor por pedido

    def __init__(self, client: ServerClient | None):
        self.client = client
        self._lock = threading.Lock()
        self._items: dict[tuple[int, str], dict] = {}

    def add(self, buckets: list[dict], older: bool = False) -> None:
        with self._lock:
            for b in buckets:
                key = (b["camera_id"], b["bucket_start"])
                if older and key in self._items:
                    continue  # un reintento no pisa un cubo más nuevo de la misma hora
                self._items[key] = b

    def pending(self) -> int:
        return len(self._items)

    def flush(self) -> None:
        with self._lock:
            items, self._items = list(self._items.values()), {}
        if not items or self.client is None:
            return
        for i in range(0, len(items), self.MAX_PER_REQUEST):
            batch = items[i:i + self.MAX_PER_REQUEST]
            try:
                self.client.post_metrics(batch)
            except Exception as exc:  # noqa: BLE001 - se reintenta en el próximo envío
                log.warning("No se pudieron enviar las métricas (%s); se reintenta", exc)
                self.add(batch, older=True)


def bursty(brand: str | None, url: str | None) -> bool:
    """El video llega en ráfagas: Hik-Connect, o un link HLS (…m3u8, pegado en una cámara Hikvision o Dahua). Ahí los
    cuadros se eligen con el reloj del video: con el de la PC quedaría uno por ráfaga (0,6 cuadros por segundo). Con
    RTSP (o un MJPEG por http) el video llega parejo y se sigue usando el reloj de la PC: un MJPEG no trae marcas de
    tiempo y, si declara mal sus cuadros por segundo, el reloj del video correría a otra velocidad."""
    u = str(url or "").strip().lower()
    return brand == "hikconnect" or (u.startswith(("http://", "https://")) and ".m3u8" in u)


CODEC_NAMES = {"h264": "H.264", "avc1": "H.264", "x264": "H.264", "hevc": "H.265", "hev1": "H.265", "hvc1": "H.265",
               "h265": "H.265", "mjpg": "MJPEG", "jpeg": "MJPEG"}


def video_info(cap) -> dict:
    """Qué video manda la cámara: códec, tamaño y cuadros por segundo (24 nov: decodificar se lleva un tercio del
    procesador de la máquina y lo que pesa es el tamaño por los cuadros por segundo; con esto la app marca cuáles
    conviene pasar a la segunda calidad chica). Solo datos simples, para el estado."""
    out: dict = {}
    try:
        four = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    except Exception:  # noqa: BLE001 - es solo para informar
        return out
    code = "".join(chr((four >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ").lower()
    name = CODEC_NAMES.get(code) or (code.upper() if code.isalnum() else "")
    if name:
        out["video_codec"] = name
    if 0 < w <= 20000 and 0 < h <= 20000:
        out["video_w"], out["video_h"] = w, h
    if 1.0 <= fps <= 120.0:
        out["video_fps"] = round(fps, 1)
    return out


# Decodificar con un solo hilo por cámara (25 nov). FFmpeg usa por defecto un hilo por procesador para cada video; con
# 20 cámaras son 80 hilos peleando por 4 procesadores, y repartir un video chico entre varios hilos cuesta más que
# hacerlo en uno. Medido: leyendo a toda velocidad un hilo gasta entre 15 y 35 % menos procesador (segunda calidad
# H.265 a 8 cuadros/s: 8,6 ms por segundo de video contra 13,2); en vivo, con 10 cámaras, bastante menos (de 0,70 a
# 0,66 procesadores), y no demora los cuadros (con varios hilos cada cuadro sale un par de cuadros más tarde). El video
# sale idéntico. Con un hilo se decodifica en el hilo de la cámara. `VIGIA_HILOS_VIDEO`: otro número, o «auto» para
# dejarlo como antes.
ONE_THREAD_MAX_PX_S = 1920 * 1080 * 30  # hasta acá un hilo sobra (1080p H.265 a 25: 18 % de un procesador)
DECODE_BUSY = 0.6  # si leer el video se lleva más de esto de un procesador durante un minuto, un hilo no alcanza


def merge_clips() -> bool:
    """¿Las alertas que caen adentro de un clip abierto de la misma cámara comparten ese clip? (`Analyzer.merge_clips`).
    De fábrica no: cada alerta con su clip corto (8 dic, el dueño: «quiero que las alertas salgan como antes, con
    clips más cortos y de a un tipo de alerta por clip»). `VIGIA_CLIPS_JUNTOS=si` las vuelve a juntar (del 30 nov al
    8 dic fue así)."""
    return (os.getenv("VIGIA_CLIPS_JUNTOS") or "no").strip().lower() in ("si", "sí", "1", "true", "on", "yes")


def lean_opencv() -> None:
    """Máquina de análisis: OpenCV sin su grupo de hilos propio (25 nov). Achicar una imagen o pasarla a gris la
    reparte entre todos los procesadores y deja esos hilos dando vueltas un rato por si llega más trabajo; con muchas
    cámaras, cada una en su hilo, eso no gana tiempo y gasta (medido con 10 cámaras: 0,11 procesadores en esos hilos;
    haciéndolo cada cámara en el suyo, 0,04). El resultado es el mismo. `VIGIA_HILOS_OPENCV`: otro número (0 = los
    que elija OpenCV, como antes). La app de escritorio no lo usa: ahí hay pocas cámaras y procesador de sobra."""
    v = (os.getenv("VIGIA_HILOS_OPENCV") or "1").strip()
    try:
        n = int(v)
    except ValueError:
        n = 1
    if n > 0:
        cv2.setNumThreads(n)


def video_threads() -> int | None:
    """Hilos para decodificar cada cámara según `VIGIA_HILOS_VIDEO` (None = los que elija FFmpeg)."""
    v = (os.getenv("VIGIA_HILOS_VIDEO") or "1").strip().lower()
    if v in ("auto", "0"):
        return None
    try:
        return max(1, int(v))
    except ValueError:
        return 1


_threads_ok: bool | None = None  # ¿abrir con la opción de hilos anda en este proceso? (None = todavía no se sabe)
_plain_tries = 0
PLAIN_TRIES_MAX = 3


def open_video(url: str, threads: int | None = None):
    """Abre el video con FFmpeg. Con `threads`, decodificando con esa cantidad de hilos. Por si un OpenCV no abriera
    con esa opción: mientras ninguna cámara del proceso haya abierto así, una que no abre se prueba también sin la
    opción (hasta 3 veces en total: no es cuestión de golpear dos veces a un grabador que no contesta); si sin la
    opción abre, el problema es la opción y el proceso no la usa más."""
    global _threads_ok, _plain_tries
    prop = getattr(cv2, "CAP_PROP_N_THREADS", None)
    if not threads or prop is None or _threads_ok is False:
        return cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    try:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [prop, int(threads)])
    except (TypeError, cv2.error):  # un OpenCV viejo que no recibe opciones al abrir: como antes
        _threads_ok = False
        return cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if cap.isOpened():
        _threads_ok = True
    elif _threads_ok is None and _plain_tries < PLAIN_TRIES_MAX:
        _plain_tries += 1
        plain = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if plain.isOpened():
            _threads_ok = False
            log.warning("Este OpenCV no abre el video eligiendo los hilos: se decodifica como antes")
            cap.release()
            return plain
        plain.release()
    return cap


def heavy_video(info: dict) -> bool:
    """Un video tan grande que un solo hilo podría no alcanzar para decodificarlo (más que 1080p a 30 cuadros/s)."""
    w, h = info.get("video_w") or 0, info.get("video_h") or 0
    return w * h * (info.get("video_fps") or 25.0) > ONE_THREAD_MAX_PX_S


class MediaClock:
    """Segundos de video transcurridos según las marcas de tiempo del stream. Si el stream no las trae
    (o vuelven atrás), cuenta cuadros a los fps que declara. Nunca retrocede."""

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.step = 1.0 / fps if 1.0 <= fps <= 60.0 else 1.0 / 12
        self.first: float | None = None
        self.t = 0.0

    def tick(self) -> float:
        pos = (self.cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
        if pos > 0:
            if self.first is None:
                self.first = pos - self.t
            cand = pos - self.first
            if self.t <= cand < self.t + 10:  # avanza de forma razonable: usar la marca del video
                self.t = cand
                return self.t
            self.first = pos - self.t - self.step  # salto o vuelta atrás (otro segmento): reanclar
        self.t += self.step
        return self.t


@dataclass
class RecorderJob:
    """Un clip que se le pide al grabador más tarde: la alerta ya salió con el que arma la máquina, y si el grabador
    entrega el suyo (y muestra lo mismo), lo reemplaza. No guarda los cuadros del buffer: solo lo que hace falta para
    pedir el tramo, compararlo (`ref`) y ubicar cada alerta adentro."""
    uuid: str  # la alerta dueña del clip
    alerts: list  # de cada alerta del clip: (uuid, su segundo en el reloj del análisis o None)
    start: datetime  # el tramo, con la hora de la máquina
    end: datetime
    start_ts: float  # el comienzo del tramo en el reloj del análisis
    top: float  # cuánto dura
    spots: list  # el momento y el recuadro de cada alerta: ahí también tiene que coincidir
    ref: object  # lo que analizó la máquina (`cotejo.Reference`), o None si no se compara
    check: bool
    waits: tuple  # cuándo se le pide, en segundos desde que terminó el tramo
    delivered: bool = False  # el grabador entregó algo (lo que sea) en algún pedido
    asked: int = 0  # cuántas veces se le pidió


class CameraWorker:
    """Un hilo por cámara: lee el stream, analiza, guarda eventos y clips en la cola."""

    def __init__(self, cam_cfg: dict, detector: Detector, scorer: Scorer | None, outbox: Outbox,
                 client: ServerClient | None, clip_pool: ThreadPoolExecutor, settings: dict,
                 metrics_queue: MetricsQueue | None = None):
        self.id: int = cam_cfg["id"]
        # en modo central conviven cámaras de varios clientes: el log las distingue por cliente
        self.name: str = self.display_name(cam_cfg)
        self.fingerprint = self.fingerprint_of(cam_cfg)
        self.hik = build_camera(cam_cfg["connection"])
        # solo métricas (contar gente, tiempos): menos cuadros y sin clips; para hurto, mínimo 5 fps
        self.metrics_only = bool(cam_cfg.get("metrics_only"))
        self.process_fps = max(1.0 if self.metrics_only else 5.0, float(cam_cfg.get("process_fps") or 5))
        # (el servidor manda tope = antes + después: un clip fijo alrededor de la alerta, como `server.main.Settings`)
        self.clip_pre = float(settings.get("clip_pre_seconds", 10))
        self.clip_post = float(settings.get("clip_post_seconds", 6))
        self.clip_max = float(settings.get("clip_max_seconds", 16))
        # la postura (gestos, IA de hurtos) se engancha en el hilo de la cámara (`_sync_pose`): cargar el modelo la
        # primera vez tarda un momento y no tiene que trabar a quien arma la cámara (la ventana)
        self._analysis: dict = cam_cfg.get("analysis") or {}
        # (gestos, IA de hurtos, agresiones) que miran la postura ahora (para el registro)
        self._pose_uses = (False, False, False)
        self._sar_logged: float | None = None
        # sensibilidad y «Personas lejos» de esta cámara (`analysis["detection"]`, core/deteccion.py): el detector es
        # el compartido de la PC; el envoltorio le pasa el umbral y el mosaico en cada llamada, sin cambiarlo para las
        # demás cámaras. Con lo de siempre (o un agente que no lo conoce) es el detector tal cual
        self.detection = DetectionConfig.from_dict(self._analysis.get("detection"))
        self.analyzer = Analyzer(self._analysis, tuned(detector, self.detection), scorer, self.clip_pre, self.clip_post,
                                 clip_max=self.clip_max, clips=not self.metrics_only, merge_clips=merge_clips())
        # la IA de movimientos de hurto (`analysis["ia_hurto"]`): la arma el analizador con el análisis; acá solo se
        # avisa en el registro si el modelo no sirve para esta versión (`theft_spec`)
        self.analyzer.set_theft(theft_spec(self._analysis, self.metrics_only))
        # sin movimiento y sin nadie en escena no se usa el detector (ahorra placa de video)
        self.gate = MotionGate(min_fraction=self._motion_fraction())
        if not self.detection.is_default:
            log.info("[%s] detección de personas: %s", self.name, self.detection.describe())
        self.idle_pct: float | None = None  # parte de los cuadros salteados por quietud (último minuto)
        self.skipped_pct: float | None = None  # parte de lo que tocaba analizar y no se llegó (último minuto)
        self.video: dict = {}  # qué video manda la cámara (`video_info`): códec, tamaño y cuadros por segundo
        self._video_threads = video_threads()  # hilos para decodificar (None = los que elija FFmpeg)
        # decodificar en la placa (agent/video_placa.py, `VIGIA_VIDEO_PLACA=si`): lo que se sabe del video de la última
        # conexión con OpenCV (códec, tamaño, píxeles) y una imagen suya; tras la primera conexión se pasa a la placa
        self._gpu_hint: dict | None = None
        self._gpu_ref = None
        self._gpu_switch = False  # se cortó a propósito la conexión de OpenCV para volver a abrir por la placa
        self._av_back_at: float | None = None  # cuándo volver a probar la placa dentro del proceso (abrió con OpenCV)
        self._av_fails = 0
        self._gpu_fails = 0
        self._gpu_off_until = 0.0
        self._gpu_relearn: tuple | None = None  # el tamaño que la placa dijo que no era (ya se volvió a mirar)
        self._url = ""
        # procesador que gasta el hilo de esta cámara (último minuto, en % de un procesador): todo, leer el video
        # (con un hilo, ahí se decodifica) y analizar. `cpu_read_s`: lo gastado leyendo, acumulado (agent/consumo.py)
        self.cpu: dict = {}
        self.cpu_read_s = 0.0
        self.metrics_queue = metrics_queue
        self.outbox = outbox
        self.client = client
        self.clip_pool = clip_pool
        self._findings: dict[str, Finding] = {}
        # el clip fluido (agent/clip_fluido.py): de qué conexión se pueden cortar los paquetes del tramo de una alerta
        # y cómo pasar de su reloj al del análisis; las alertas que salieron con las caras tapadas (su clip también);
        # y cuántos clips salieron fluidos, de cuántos, y por qué no los demás
        self._ring_cap = None
        self._ring_off = 0.0
        self._sar: float | None = None
        self._private_clips: set[str] = set()
        self._fluid_n = [0, 0]
        self._fluid_why: dict[str, int] = {}
        self._fluid_logged = False
        # el clip del grabador de esta cámara: alertas seguidas en las que no entregó nada en ningún pedido, cuántas
        # veces ya descansó por eso y hasta cuándo no se le pide (¿ese canal no se graba?)
        self._nvr_empty = 0
        self._nvr_rests = 0
        self._nvr_rest_until = 0.0
        self._nvr_lock = threading.Lock()  # (los pedidos al grabador corren en 2 hilos)
        # reloj del análisis: sigue corriendo entre reconexiones. Si volviera a cero, el buffer de clips, los clips
        # abiertos y el seguimiento esperarían a que alcanzara al viejo, guardando cuadros mientras tanto (27 oct:
        # la máquina de Google llegó a 13,7 GB con 5 cámaras de Hik-Connect, que se reconectan seguido)
        self._last_ts: float | None = None
        self._last_ts_at = 0.0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name=f"cam-{self.id}", daemon=True)
        self.state = "iniciando"
        self.error: str | None = None
        self.fps = 0.0
        self.events = 0
        self.last_frame_at: float | None = None
        # vista en vivo: sube cuadros con recuadros mientras alguien mira la cámara en el panel
        self.live = LiveStreamer(self.id, self.name, client, self.analyzer.zones)
        # métricas del local (personas, tiempos, destinos, vehículos): mismos tracks, sin costo extra
        self.metrics = MetricsCollector(self.analyzer.zones, self.analyzer.engine.cfg.schedule)
        self._metrics_pending: list[dict] = []
        self.analysis_fp = self.analysis_of(cam_cfg)
        self._pending_analysis: dict | None = None
        # ventana de la PC central: último cuadro con recuadros (se arma solo si la ventana está abierta)
        self.show_window = False
        self.display = None  # np.ndarray | None

    @staticmethod
    def display_name(cam_cfg: dict) -> str:
        return f"{cam_cfg['client_name']} · {cam_cfg['name']}" if cam_cfg.get("client_name") else cam_cfg["name"]

    def rename(self, cam_cfg: dict) -> None:
        """Le cambiaron el nombre a la cámara (o al cliente): sin cortar el video."""
        self.name = self.live.name = self.display_name(cam_cfg)

    @staticmethod
    def fingerprint_of(cam_cfg: dict) -> str:
        """Lo que obliga a reconectar: conexión, modo, detector… Las zonas y reglas NO (se aplican en
        caliente con `update_analysis`); solo cuenta si hay que detectar vehículos (cambia el detector).
        El nombre tampoco (`rename`)."""
        base = {k: v for k, v in cam_cfg.items() if k not in ("analysis", "name", "client_name")}
        base["vehicles"] = bool((cam_cfg.get("analysis") or {}).get("vehicles"))
        conn = base.get("connection")
        if isinstance(conn, dict) and conn.get("brand") == "hikconnect":
            # por Hik-Connect el video sale del link que da el servidor (por el id de la cámara): el canal no lo cambia.
            # Si no, corregir un canal mal guardado (6 nov) reiniciaba la cámara y se perdía lo medido en esa hora
            base["connection"] = {k: v for k, v in conn.items() if k != "channel"}
        return json.dumps(base, sort_keys=True, default=str)

    @staticmethod
    def analysis_of(cam_cfg: dict) -> str:
        return json.dumps(cam_cfg.get("analysis") or {}, sort_keys=True, default=str)

    def update_analysis(self, analysis: dict) -> None:
        """Zonas, reglas, gestos o la detección de personas nuevos: se aplican en el próximo cuadro, sin cortar el
        video."""
        self._pending_analysis = analysis

    def _motion_fraction(self) -> float:
        return FAR_MOTION_FRACTION if self.detection.far else MOTION_FRACTION

    def _apply_detection(self, analysis: dict) -> bool:
        """Otra sensibilidad o «Personas lejos» (corre en el hilo de la cámara: sin carreras con el análisis, y sin
        reconectar). Lo raro (de un servidor más nuevo) queda en lo de siempre. Devuelve si cambió."""
        det = DetectionConfig.from_dict(analysis.get("detection"))
        if det == self.detection:
            return False
        self.detection = det
        self.analyzer.detector = tuned(self.analyzer.detector, det)  # (sobre el compartido: no se envuelve dos veces)
        self.gate.min_fraction = self._motion_fraction()
        log.info("[%s] detección de personas: %s", self.name, det.describe())
        return True

    def _sync_pose(self) -> None:
        """Con algún gesto activado o con la IA de movimientos de hurto el analizador mira la postura (el estimador
        compartido del proceso); sin ninguno de los dos, no la mira (no gasta). Corre en el hilo de la cámara, al
        conectar y al cambiar el análisis."""
        gestures = wants_gestures(self._analysis, self.metrics_only)
        ia = theft_spec(self._analysis, self.metrics_only) is not None
        aggr = wants_aggression(self._analysis, self.metrics_only)
        want = gestures or ia or aggr
        pose = self.analyzer.pose if want and self.analyzer.pose is not None else (
            shared_pose() if want else None)  # (al reconectar no hace falta pedirla de nuevo)
        self.analyzer.pose = pose
        now = (gestures and pose is not None, ia and pose is not None, aggr and pose is not None)
        before, self._pose_uses = self._pose_uses, now
        if now == before:
            return
        if now[0] != before[0]:
            if now[0]:
                log.info("[%s] gestos de ocultamiento activados: %s", self.name,
                         ", ".join(GESTURE_NAMES[g].lower() for g in self.analyzer.engine.cfg.gestures.enabled))
            elif before[0]:  # (sin el modelo de postura no se llega acá: `shared_pose` ya lo dijo, una vez)
                log.info("[%s] gestos de ocultamiento apagados", self.name)
        if now[1] != before[1]:
            log.info("[%s] IA de movimientos de hurto %s", self.name, "activada" if now[1] else "apagada")
        if now[2] != before[2]:
            log.info("[%s] agresiones y caídas (plan «Violencia y acoso») %s", self.name,
                     ("activadas: " + ", ".join(KIND_NAMES[k].lower() for k in
                                                self.analyzer.engine.cfg.aggression.enabled)) if now[2] else
                     "apagadas")

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()

    @property
    def state(self) -> str:
        return self._state

    @state.setter
    def state(self, value: str) -> None:
        # desde cuándo está así: la pestaña «Inicio» de la app dice «sin conexión hace 40 min» aunque se haya abierto
        # después (y avisa recién cuando una caída dura; las reconexiones de un momento no cuentan)
        if value != getattr(self, "_state", None):
            self._state, self._state_at = value, time.time()

    def status(self) -> dict:
        return {"camera_id": self.id, "state": self.state, "error": self.error, "fps": round(self.fps, 2),
                "state_age_s": round(max(0.0, time.time() - self._state_at)),
                "events": self.events, "live": self.live.active,
                "idle_pct": None if self.idle_pct is None else round(self.idle_pct * 100),
                **({"protocol": self.hik.protocol} if self.hik.brand == "hikconnect" else {}),
                "metrics_only": self.metrics_only, "gestures": self.analyzer.gestures,
                # qué parte de los cuadros que tocaba analizar no se analizó en el último minuto porque los análisis
                # tardaron de más (la máquina no da abasto)
                **({"skipped_pct": round(self.skipped_pct * 100)} if self.skipped_pct else {}),
                # la IA de movimientos de hurto está mirando (hay modelo activo, la postura cargada y mide hurtos)
                "ia_hurto": self.analyzer.theft_ai,
                # mira agresiones y caídas (plan «Violencia y acoso»): la app sabe si la máquina ya lo aplica
                **({"agresion": True} if self.analyzer.aggression else {}),
                # identidad reservada (plan «Prevenir acoso»): la máquina tapa las caras antes de guardar o mandar nada
                **({"faces": True} if self.analyzer.private else {}),
                # el video que llega (códec, tamaño, cuadros por segundo): la app marca los que pesan de más
                **self.video,
                # los clips del grabador: si muestran lo que analizó la máquina o si su reloj está corrido
                **self._nvr_status(),
                # los clips de la máquina: cuántos salieron con todos los cuadros de la cámara («fluidos 12/14»)
                **self._fluid_status(),
                # procesador del hilo de la cámara en el último minuto (% de uno): todo, leer el video y analizar
                **self.cpu,
                # («normal», «sensibilidad 8 de 10 · personas lejos»): para saber si la máquina ya la aplica
                "detection": self.detection.describe(), "last_frame_age_s":
                    None if self.last_frame_at is None else round(time.time() - self.last_frame_at, 1)}

    def run(self) -> None:
        backoff = 2.0
        refused = None  # rechazos seguidos de una clave que ya anduvo en esta cámara (None: todavía no anduvo)
        while not self._stop.is_set():
            try:
                url = self.hik.live_url()  # en cada conexión: los links de Hik-Connect vencen
            except Exception as exc:  # noqa: BLE001 - sin link no hay video; se reintenta
                self.state, self.error = "sin_conexion", str(exc)
                log.warning("[%s] %s; reintento en %.0fs", self.name, self.error, backoff)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 60.0)
                continue
            self._url = url
            cap = self._open_gpu(url) or self._open_av(url) or open_video(url, self._video_threads)
            if not cap.isOpened():
                why = self.hik.open_failure(url)
                # (clave rechazada: no insistir, el grabador bloquearía a la máquina; salvo que ya haya andado)
                wait, held = retry_wait(why, backoff, refused), getattr(why, "hold", False)
                if refused is not None and held:
                    refused += 1
                    if wait < AUTH_HOLD_S:
                        why = known_key_note(wait)
                if self.hik.brand == "hikconnect":  # (el estado se corta a 300 letras: el motivo primero)
                    self.state, self.error = "sin_conexion", f"No abrió el video de Hik-Connect — {why}"
                    log.warning("[%s] %s (%s); reintento en %.0fs", self.name, self.error, self.hik.redacted(url),
                                wait)
                elif held:  # (clave: el motivo entero, el estado se corta a 300 letras)
                    self.state, self.error = "sin_conexion", str(why)
                    log.warning("[%s] %s (%s); reintento en %.0fs", self.name, self.error, self.hik.redacted(url),
                                wait)
                else:
                    self.state, self.error = "sin_conexion", f"No se pudo abrir {self.hik.redacted(url)}"
                    if why:
                        self.error += f" — {why}"
                    log.warning("[%s] %s; reintento en %.0fs", self.name, self.error, wait)
                cap.release()
                self._stop.wait(wait)
                backoff = min(backoff * 2, 60.0)
                continue
            self.state, self.error = "en_linea", None
            self.hik.opened()  # (Hik-Connect: este formato anda)
            refused = 0  # (la clave sirve)
            log.info("[%s] conectada", self.name)
            connected_at = time.monotonic()
            self._bursty = bursty(self.hik.brand, url)
            try:
                self._read_loop(cap)
            except Exception as exc:
                log.exception("[%s] error procesando", self.name)
                self.state, self.error = "error", str(exc)
                self._stop.wait(5.0)
            finally:
                cap.release()
            if getattr(cap, "gpu", False) and time.monotonic() - connected_at < 30 and not self._stop.is_set():
                self._gpu_failed("el video por la placa se cortó enseguida")
            if self._gpu_switch and not self._stop.is_set():
                self._gpu_switch = False  # (ya se sabe qué video manda: se vuelve a abrir enseguida, por la placa)
                continue
            if not self._stop.is_set():
                self.state = "reconectando"
                # si el video se corta enseguida una y otra vez, esperar cada vez más (no martillar al equipo
                # ni a Hik-Connect pidiendo links); si anduvo un rato, reconectar rápido
                backoff = 2.0 if time.monotonic() - connected_at > 30 else min(backoff * 2, 60.0)
                self._stop.wait(backoff)
        self._finish_clips(self.analyzer.flush())
        self._send_metrics(self.metrics.close())
        self.state = "detenida"

    def _gpu_wanted(self, url: str) -> bool:
        """¿Esta cámara se puede leer por la placa? (pedido, la máquina puede, RTSP y no apagado por fallas)."""
        from . import video_placa
        return (video_placa.wanted() and url.lower().startswith("rtsp://")
                and not bursty(self.hik.brand, url) and time.monotonic() >= self._gpu_off_until
                and video_placa.available()[0])

    def _open_av(self, url: str):
        """El video con la placa dentro del proceso (agent/video_av.py, `VIGIA_VIDEO_PLACA=proceso`). None = con
        OpenCV: no se pidió, no es RTSP, llega en ráfagas, la máquina no puede o falló hace poco. Si no abre por algo
        que no es la placa, esta vez abre con OpenCV y se vuelve a probar la placa en 2 minutos (`AV_BACK_S`, el doble
        cada vez que vuelve a fallar); si es la placa, una hora con OpenCV."""
        from . import video_av
        if (not video_av.wanted() or not url.lower().startswith("rtsp://") or bursty(self.hik.brand, url)
                or time.monotonic() < self._gpu_off_until or not video_av.available()[0]):
            return None
        # (con clips: guarda los últimos segundos del video tal como llega, para el clip fluido de las alertas)
        ring = 0.0 if self.metrics_only else clip_fluido.ring_seconds(self.clip_max)
        cap = video_av.AvCapture(url, self.hik.ffmpeg_input_args(), threads=self._video_threads, ring_s=ring)
        if cap.isOpened():
            if not cap.gpu:
                log.info("[%s] la placa no puede con este video: lo decodifica el procesador", self.name)
            self._av_fails, self._av_back_at = 0, None
            return cap
        why = cap.why or "?"
        if _AV_HW_ERROR.search(why):
            self._gpu_off_until = time.monotonic() + 3600
            log.warning("[%s] la placa no pudo abrir este video (%s): con OpenCV por una hora", self.name, why)
            return None
        self._av_fails += 1
        wait = min(AV_BACK_S * 2 ** (self._av_fails - 1), AV_BACK_MAX_S)
        self._av_back_at = time.monotonic() + wait
        log.warning("[%s] no abrió con la placa (%s): se prueba con OpenCV y se vuelve a la placa en %d min", self.name,
                    why, round(wait / 60))
        return None

    def _open_gpu(self, url: str):
        """El video por la placa, si se pidió y ya se sabe qué video manda la cámara. None = con OpenCV."""
        from . import video_placa
        if not self._gpu_hint or not self._gpu_wanted(url):
            return None
        h = self._gpu_hint
        if not video_placa.worth_it(h.get("video_w"), h.get("video_h"), h.get("video_fps")):
            return None  # (video liviano: con el procesador cuesta lo mismo; ver video_placa.MIN_PIXEL_RATE)
        # (analizando a 5 cuadros/s o menos se baja de la placa como mucho un cuadro cada 45 ms: ver video_placa)
        gap = video_placa.MIN_GAP_S if self.process_fps <= video_placa.THIN_MAX_PROCESS_FPS else 0.0
        size = (self._gpu_hint.get("video_w"), self._gpu_hint.get("video_h"))
        # si ya se volvió a mirar con OpenCV y dijo lo mismo, el tamaño que dice ffmpeg no se compara (no cambió la
        # cámara: los dos lo cuentan distinto; los cuadros salen igual al tamaño pedido)
        cap = video_placa.PlacaCapture(url, self.hik.ffmpeg_input_args(), self._gpu_hint, self._gpu_ref, min_gap=gap,
                                       check_size=size != self._gpu_relearn)
        if cap.isOpened():
            log.info("[%s] video por la placa (%s %sx%s%s%s)", self.name, cap.decoder, cap.w, cap.h,
                     ", rango completo" if cap.full_range else "",
                     f", llega 1 de cada {cap.thin} cuadros" if cap.thin > 1 else "")
            return cap
        cap.release()
        if cap.stale:  # la cámara cambió de tamaño: se vuelve a mirar con OpenCV (enseguida pasa otra vez a la placa)
            log.info("[%s] %s: se vuelve a mirar el video con OpenCV", self.name, cap.why)
            self._gpu_relearn = size
            self._gpu_hint = None
            return None
        self._gpu_failed(cap.why)
        return None

    def _gpu_failed(self, why: str) -> None:
        """La placa no anduvo: 10 minutos con el procesador (si no, cada conexión de OpenCV volvería a pasarse a la
        placa enseguida y no se analizaría nunca); a la tercera vez seguida, una hora."""
        self._gpu_fails += 1
        if self._gpu_fails >= 3:
            self._gpu_fails = 0
            self._gpu_off_until = time.monotonic() + 3600
            log.warning("[%s] el video por la placa falló 3 veces (%s): una hora con el procesador", self.name, why)
        else:
            self._gpu_off_until = time.monotonic() + 600
            log.warning("[%s] el video por la placa no anduvo (%s): 10 minutos con el procesador", self.name, why)

    def _note_shape(self, shape: "forma.Shape") -> None:
        """La forma de los píxeles, en el registro y en el estado (`video_sar`: la app dice que llega aplastada)."""
        sar = shape.sar
        self.video = {k: v for k, v in self.video.items() if k != "video_sar"}
        if sar:
            self.video["video_sar"] = round(sar, 2)
        if sar and sar != self._sar_logged:
            log.info("[%s] %s: se analiza con píxeles cuadrados", self.name,
                     f"el video llega aplastado ({shape.w}x{shape.h}, la cámara es más ancha: ×{sar:.2f})"
                     if shape.fixed and sar > 1 else f"el video tiene píxeles de {sar:.2f}:1")
        self._sar_logged = sar

    def _read_loop(self, cap: cv2.VideoCapture) -> None:
        self._sync_pose()
        t0 = time.monotonic()
        # sigue desde donde quedó la conexión anterior, más lo que duró el corte
        base = 0.0 if self._last_ts is None else self._last_ts + max(t0 - self._last_ts_at, 0.1)
        # Hik-Connect (HLS) manda el video en ráfagas de 1-4 s: con el reloj de la PC se analizaría un solo
        # cuadro por ráfaga. Ahí se usa el reloj del video (marca de tiempo de cada cuadro). Igual con un link HLS.
        clock = MediaClock(cap) if getattr(self, "_bursty", self.hik.brand == "hikconnect") else None
        # «1080p lite» (960x1080 con píxeles 2:1): se analiza con píxeles cuadrados (960x540), igual que en
        # «Configurar…» y en las alarmas; si no, las personas quedan flacas y los gestos no andan
        self.video = video_info(cap)
        gpu = getattr(cap, "gpu", False)
        thin = int(getattr(cap, "thin", 1) or 1)  # (por la placa puede llegar 1 de cada 2: se informa lo que manda)
        if gpu:
            self._gpu_fails = 0
            self.video["video_codec"] = f"{self.video.get('video_codec') or 'video'} · placa"  # (la app lo muestra)
            if getattr(cap, "source_fps", 0):
                self.video["video_fps"] = round(cap.source_fps, 1)
        if not gpu and self._video_threads == 1 and heavy_video(self.video):
            self._video_threads = None  # (se reconecta una vez: `run` vuelve a abrir enseguida)
            log.info("[%s] video grande (%sx%s): se decodifica con varios hilos", self.name,
                     self.video.get("video_w"), self.video.get("video_h"))
            return
        # y si la segunda calidad de una cámara 16:9 llega aplastada en 352x288, 640x480… (agent/forma.py): `shape.sar`
        # se corrige sola cuando se conoce la calidad principal
        shape = forma.Shape(self.hik, getattr(self, "_url", "") or "", cap)
        sar = self._sar = shape.sar
        self._note_shape(shape)
        # el clip fluido: los paquetes de esta conexión llevan la hora en que llegaron (`time.monotonic`); el análisis
        # cuenta `base + (ahora − t0)`. Con el reloj del video (ráfagas) no hay anillo
        ring = clock is None and getattr(cap, "ring_s", 0) > 0
        self._ring_cap, self._ring_off = (cap, base - t0) if ring else (None, 0.0)
        # con OpenCV y la placa pedida: se anota qué video manda (para pedir el mismo por la placa) y, con la primera
        # imagen, se vuelve a abrir por la placa
        learn_gpu = not gpu and self.video.get("video_codec") in ("H.264", "H.265") and self._gpu_wanted(
            getattr(self, "_url", "") or "")
        if learn_gpu:
            self._gpu_hint = {**self.video, "sar": sar}
        last_proc = -1e9
        last_show = -1e9
        last_preview = -1e9
        last_metrics = last_idle = time.monotonic()
        window: list[float] = []
        fails = 0
        # un cuadro que «sale al instante» ya estaba esperando: el vivo tarda lo que tarda la cámara en mandarlo
        vfps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_s = 1.0 / vfps if 1.0 <= vfps <= 60.0 else 1.0 / 25
        # (con tope: a 8 cuadros/s medio cuadro son 62 ms, y un cuadro que llegó en vivo 30 ms después de terminar el
        # análisis se tiraba por «viejo»: si era el que tocaba, se analizaba un tercio menos. 20 ms es lo que siempre
        # tuvo un video de 25 cuadros/s; decodificar uno que ya estaba esperando lleva menos)
        waiting_grab = min(0.5 * frame_s, WAITING_GRAB_MAX_S)
        behind_since: float | None = None  # desde cuándo se está poniendo al día (None = al día)
        # cada cuánto toca analizar de verdad: el primer cuadro del video que cae a 1/process_fps o más del anterior
        # (con la segunda calidad a 8 cuadros/s y 5 pedidos, uno de cada dos: 250 ms)
        step_s = 1.0 / self.process_fps
        if clock is None:
            step_s = max(step_s, math.ceil((step_s - 1e-3) / frame_s - 1e-6) * frame_s)
        analyzed = slow = grabbed = 0
        learn_since: float | None = None  # (pasar a la placa: desde cuándo se cuentan los cuadros de la cámara)
        # abrió con OpenCV porque la placa dentro del proceso no pudo esa vez: cuándo volver a probarla
        av_back = None if gpu or getattr(cap, "av", False) else self._av_back_at
        learn_times: list[float] = []  # cuándo llegó cada cuadro mientras tanto
        late_s = span_s = 0.0  # lo que los análisis se pasaron de step_s / lo que ocupó cada uno (o step_s si fue menos)
        last_skip_log = time.monotonic()
        # procesador de este hilo por etapa (segundos en el minuto): leer el video y analizar
        cpu0 = thread_time()
        cpu_read = cpu_ai = 0.0
        while not self._stop.is_set():
            if av_back is not None and time.monotonic() >= av_back:
                self._av_back_at = None
                self._gpu_switch = True  # (se vuelve a abrir enseguida: con la placa dentro del proceso)
                log.info("[%s] se vuelve a probar el video con la placa", self.name)
                return
            if self._pending_analysis is not None:
                # se saca antes de aplicarlo: si falla, no se reintenta en cada cuadro
                pending, self._pending_analysis = self._pending_analysis, None
                self._apply_analysis(pending)
            # tomar todos los cuadros evita acumular retraso; solo se convierten a imagen los que se usan
            # (analizar o mostrar en la ventana), que es lo que más procesador gasta
            g0 = time.monotonic()
            c0 = thread_time()
            ok = cap.grab()
            c1 = thread_time()
            cpu_read += c1 - c0
            self.cpu_read_s += c1 - c0
            if not ok:
                fails += 1
                if fails >= 3:
                    self.error = "Se perdió la señal"
                    return
                continue
            fails = 0
            now = time.monotonic()
            grabbed += 1
            if learn_since is not None and len(learn_times) < 2000:
                learn_times.append(now)
            ts = base + (clock.tick() if clock else now - t0)  # segundos del video (o de la PC)
            self._last_ts, self._last_ts_at = ts, now
            self.last_frame_at = time.time()
            if behind_since is not None:
                if now - g0 < waiting_grab and now - behind_since < CATCHUP_MAX_S:
                    continue  # todavía es de los que se apilaron mientras se analizaba: no sirve (es viejo)
                behind_since = None
            if now - last_skip_log > 60:
                # los cuadros por segundo de verdad (lo que dice el video al abrir a veces no es cierto)
                self.video = {**self.video, "video_fps": round(thin * grabbed / (now - last_skip_log), 1)}
                grabbed = 0
                self.skipped_pct = late_s / span_s if span_s else 0.0
                if self.skipped_pct >= SLOW_LOG_FRACTION:
                    log.info("[%s] la máquina no da abasto: analizó %d cuadros en el último minuto, un %.0f %% menos de "
                             "los que tocaba (%d análisis tardaron más de %.0f ms)", self.name, analyzed,
                             100 * self.skipped_pct, slow, 1000 * step_s)
                span = now - last_skip_log
                self.cpu = {"cpu": round(100 * (c1 - cpu0) / span), "cpu_video": round(100 * cpu_read / span),
                            "cpu_ia": round(100 * cpu_ai / span)}
                if not gpu and self._video_threads == 1 and cpu_read / span > DECODE_BUSY:
                    self._video_threads = None
                    log.info("[%s] decodificar el video se lleva el %.0f %% de un procesador: se reconecta para "
                             "repartirlo entre varios hilos", self.name, 100 * cpu_read / span)
                    return
                cpu0, cpu_read, cpu_ai = c1, 0.0, 0.0
                analyzed = slow = 0
                late_s = span_s = 0.0
                last_skip_log = now
            analyze = ts - last_proc >= 1.0 / self.process_fps - 1e-3
            show = self.show_window and now - last_show >= DISPLAY_INTERVAL
            if not (analyze or show):
                continue
            c0 = thread_time()
            ok, frame = cap.retrieve()
            if learn_gpu and ok and frame is not None:
                if learn_since is None:
                    learn_since = now
                elif now - learn_since >= GPU_LEARN_S:
                    start = learn_since + GPU_LEARN_SKIP_S
                    rate = sum(1 for t in learn_times if t >= start) / max(now - start, 1e-3)
                    if 1.0 <= rate <= 120.0:  # los cuadros por segundo que manda de verdad
                        self._gpu_hint["video_fps"] = round(rate, 1)
                    from . import video_placa
                    hint = self._gpu_hint
                    if video_placa.worth_it(hint.get("video_w"), hint.get("video_h"), hint.get("video_fps")):
                        self._gpu_ref = frame.copy()  # (sin achicar: la de la placa se compara contra esta)
                        self._gpu_switch = True
                        return
                    learn_gpu = False  # video liviano: sigue con OpenCV (por la placa costaría lo mismo)
                    log.info("[%s] video liviano (%sx%s a %s cuadros/s): se sigue leyendo con el procesador",
                             self.name, hint.get("video_w"), hint.get("video_h"), hint.get("video_fps"))
            if shape.sar != sar:  # recién se supo la forma de verdad (una sola vez por cámara: queda guardada)
                sar = self._sar = shape.sar
                if self._gpu_hint:
                    self._gpu_hint["sar"] = sar
                self._note_shape(shape)
            if ok and frame is not None and sar:
                frame = square_pixels(frame, sar, shrink=True)
            c1 = thread_time()
            cpu_read += c1 - c0
            self.cpu_read_s += c1 - c0
            if not ok or frame is None:
                continue
            if show:  # la ventana se dibuja a 10 cuadros por segundo como máximo
                last_show = now
                # (identidad reservada: nunca el cuadro recién llegado, solo el último con las caras tapadas)
                seen = self.analyzer.public(frame)
                if seen is not None:
                    self.display = hud(seen, self.analyzer.zones, self.analyzer.last_tracks, ts, self.name,
                                       datetime.now(self.hik.tz), self._gesture_engine())
            if not analyze:
                continue
            last_proc = ts
            wall = datetime.now(self.hik.tz)
            c0 = thread_time()
            if self.gate.should_analyze(frame, ts, self.analyzer.busy):
                findings = self.analyzer.process(frame, ts, wall)
                self.metrics.update(self.analyzer.last_tracks, ts, frame.shape[1::-1], wall)
            else:  # escena quieta y vacía: no hace falta buscar personas
                self.analyzer.idle(frame, ts)
                findings = []
            cpu_ai += thread_time() - c0
            if now - last_idle > 60:
                last_idle = now
                self.idle_pct = self.gate.take_saved_fraction()
            # lo que sale de la máquina (el vivo, la imagen de la cámara): en una cámara de identidad reservada,
            # la última imagen con las caras tapadas (None si todavía no se analizó ninguna: no sale nada)
            out_frame = self.analyzer.public(frame)
            self.live.set_faces(self.analyzer.private)
            if self.live.active and out_frame is not None:
                # (la imagen en vivo la puede ver el cliente: sin la marcha de los gestos)
                self.live.push(out_frame, self.analyzer.last_tracks, ts, wall)
            for f in findings:
                self._on_finding(f)
            if now - last_metrics > METRICS_EVERY_SECONDS:
                last_metrics = now
                self._send_metrics(self.metrics.flush())
            self._finish_clips(self.analyzer.take_ready_clips())
            window = [t for t in window if now - t < 10] + [now]
            self.fps = len(window) / 10.0
            if self.client and now - last_preview > PREVIEW_EVERY_SECONDS and out_frame is not None:
                last_preview = now
                ok, jpg = cv2.imencode(".jpg", out_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    self.clip_pool.submit(self._send_preview, jpg.tobytes(), self.analyzer.private)
            took = time.monotonic() - now
            analyzed += 1
            span_s += max(took, step_s)
            if took > step_s:  # tardó más que lo que hay hasta el próximo que tocaba: ese ya no se analiza a tiempo
                slow += 1
                late_s += took - step_s
            if clock is None and took > frame_s:
                behind_since = time.monotonic()  # este cuadro tardó más que uno de la cámara: se apilaron cuadros

    def _on_finding(self, f: Finding) -> None:
        self.events += 1
        log.info("[%s] %s (puntaje=%s, alerta=%s)", self.name, f.description, f.score, f.alert)
        # (identidad reservada: la foto y el clip de esta alerta salieron con las caras tapadas; el servidor no acepta
        # de esa cámara una alerta sin esta marca)
        meta = {**f.meta(), "faces": True} if self.analyzer.private else f.meta()
        if self.analyzer.private:
            self._private_clips.add(f.uuid)  # (su clip va tapado aunque después le saquen el plan a la cámara)
        self.outbox.add_event(self.id, meta, f.snapshot_jpg)
        self._findings[f.uuid] = f

    def _finish_clips(self, ready: list[ClipReady]) -> None:
        for c in ready:
            f = self._findings.pop(c.uuid, None)
            others = [(u, self._findings.pop(u, None)) for u in c.also]
            uuids = {c.uuid, *c.also}
            private = self.analyzer.private or bool(uuids & self._private_clips)
            self._private_clips -= uuids
            self.clip_pool.submit(self._make_clip, c, f, others, self._cut_for(c), private)

    def _cut_for(self, c: ClipReady):
        """El tramo del clip `c` tal como lo mandó la cámara (los paquetes comprimidos), para armarlo fluido (ver
        agent/clip_fluido.py). None si de esta cámara no se guarda el video (no se lee con PyAV, o está apagado);
        False si lo guardado no cubre el clip. Se corta acá, en el hilo de la cámara: es barato (no decodifica)."""
        cap = self._ring_cap
        if cap is None or not c.frames:
            return None
        off = self._ring_off  # (el de ESTA conexión: si la cámara se reconecta antes de armar el clip, cambia)
        try:
            cut = cap.cut(c.frames[0][0] - off, c.frames[-1][0] - off)
        except Exception:
            log.exception("[%s] no se pudo cortar el tramo del clip: sale el de siempre", self.name)
            return None
        if cut is None:
            return False  # (hay video guardado pero no cubre este clip: se anota «sin tramo»)
        cut.offset = off
        return cut

    def _fluid_frames(self, c: ClipReady, cut, private: bool) -> list:
        """Los cuadros con los que se arma el clip: todos los que mandó la cámara en ese tramo (fluido) o, si no se
        puede, los que analizó la máquina (`c.frames`, como siempre). En una cámara de identidad reservada cada
        cuadro del fluido pasa por el filtro de caras antes de guardarse."""
        if cut is None:
            return c.frames  # (de esta cámara no se guarda el video: ni se cuenta)
        people = None
        if private:
            det, pose = self.analyzer.detector, self.analyzer.pose
            people = lambda img: caras.find_people(img, det, pose)
        frames, why = clip_fluido.frames_for(cut or None, cut.offset if cut else 0.0, c.frames,
                                             self.analyzer._small, self._sar, people)
        with self._nvr_lock:  # (los clips se arman en varios hilos)
            self._fluid_n[1] += 1
            if frames is None:
                self._fluid_why[why] = self._fluid_why.get(why, 0) + 1
            else:
                self._fluid_n[0] += 1
            first, self._fluid_logged = frames is not None and not self._fluid_logged, \
                self._fluid_logged or frames is not None
        if frames is None:
            return c.frames
        if first:
            log.info("[%s] clip fluido: %d cuadros (%.0f por segundo) en vez de %d%s", self.name, len(frames),
                     clip_fps(frames), len(c.frames), ", con las caras tapadas en todos" if private else "")
        return frames

    def _fluid_status(self) -> dict:
        """Cuántos clips salieron fluidos desde que arrancó el proceso y por qué no los demás (los 3 motivos que más
        se repiten): «fluidos 12/14 · sin tramo ×2»."""
        got, n = self._fluid_n
        if not n:
            return {}
        why = sorted(self._fluid_why.items(), key=lambda kv: -kv[1])[:3]
        return {"clip_fluid": " · ".join([f"fluidos {got}/{n}"] + [f"{k} ×{v}" for k, v in why])[:120]}

    def _make_clip(self, c: ClipReady, f: Finding | None, others: list | None = None, cut=None,
                   private: bool | None = None) -> None:
        """Arma el clip de la alerta `c.uuid` y lo comparte con las otras alertas que cayeron adentro (`c.also`): sale
        enseguida. Con el tramo tal como lo mandó la cámara (`cut`), fluido: todos sus cuadros; si no, con los que
        analizó la máquina. Si la cámara baja el clip del grabador, se le pide más tarde (`_ask_recorder`: recién
        grabado casi nunca lo entrega) y, cuando llega, reemplaza a este."""
        out = self.outbox.clip_path(c.uuid)
        alerts = [(c.uuid, f)] + list(others or [])
        try:
            frames = self._fluid_frames(c, cut, self.analyzer.private if private is None else private)
            ok = write_mp4(frames, out)
            if not ok and frames is not c.frames:  # (el fluido no se pudo escribir: el de siempre)
                frames = c.frames
                ok = write_mp4(frames, out)
            if ok:
                # en qué segundo del clip está cada alerta: la app lo marca en la barra del reproductor
                self._clips_done(alerts, out, "buffer", lambda x: video_offset(frames, x.ts))
            else:
                for u, _x in alerts:
                    self.outbox.clip_done(u, None)
        except Exception:
            log.exception("[%s] no se pudo generar el clip %s", self.name, c.uuid)
            for u, _x in alerts:
                self.outbox.clip_done(u, None)
        try:
            self._ask_recorder(c, alerts)
        except Exception:  # (lo del grabador no puede dejar a la alerta sin clip: ya tiene el de la máquina)
            log.exception("[%s] no se pudo dejar pedido el clip del grabador: queda el de la máquina", self.name)

    def _ask_recorder(self, c: ClipReady, alerts: list) -> None:
        """Deja pedido el clip del grabador (el mismo tramo que cubre el de la máquina) para más tarde: al minuto de
        terminado y, si no lo entrega, a los 2, a los 3… (`grabador.waits`). De los cuadros que analizó la máquina se
        guarda solo la referencia para compararlo (`cotejo.reference`)."""
        ref = next((x for _u, x in alerts if x is not None and x.wall_time is not None), None)
        if not self.hik.nvr_clips or ref is None or self.hik.source_url:
            return
        if self.analyzer.private:
            return  # identidad reservada: el clip del grabador tiene las caras a la vista; queda el de la máquina
        if time.monotonic() < self._nvr_rest_until:
            return  # (este canal viene sin entregar nada: por un rato no se le pide)
        check = grabador.enabled()
        rec = grabador.recorder_of(self.hik)
        if not rec.allowed():
            return  # (venía entregando otro momento, o rechazó la bajada: por un rato no se le baja nada)
        if grabador.later().full():
            rec.skipped()  # (demasiados pedidos esperando: los grabadores tardan en contestar)
            return
        start = ref.wall_time - timedelta(seconds=ref.ts - c.start_ts)
        last = max(x.ts for _u, x in alerts if x is not None)
        end = ref.wall_time + timedelta(seconds=max(last + self.clip_post, c.end_ts) - ref.ts)
        # de cada alerta, su momento y el recuadro de la persona: ahí también tiene que coincidir lo que se mueve
        spots = [(x.ts - c.start_ts, (x.bbox[0] / x.frame_size[0], x.bbox[1] / x.frame_size[1],
                                      x.bbox[2] / x.frame_size[0], x.bbox[3] / x.frame_size[1]))
                 for _u, x in alerts if x is not None and len(x.bbox) == 4 and min(x.frame_size) > 0]
        job = RecorderJob(uuid=c.uuid, alerts=[(u, x.ts if x is not None else None) for u, x in alerts],
                          start=start, end=end, start_ts=c.start_ts, top=max(0.0, c.end_ts - c.start_ts), spots=spots,
                          ref=cotejo.reference(c.frames, c.start_ts) if check else None, check=check,
                          waits=grabador.waits())
        self._later(job, 0)

    def _now(self) -> datetime:
        """La hora de la máquina, en la zona del local (aparte: las pruebas la cambian por una de mentira)."""
        return datetime.now(self.hik.tz)

    def _later(self, job: RecorderJob, k: int) -> None:
        """El pedido número `k` del clip `job`: cuando el tramo lleve terminado `job.waits[k]` segundos."""
        delay = (job.end - self._now()).total_seconds() + job.waits[k]
        grabador.later().submit(delay, lambda: self._recorder_round(job, k))

    def _recorder_round(self, job: RecorderJob, k: int) -> None:
        """Le pide al grabador el clip `job` (corre en la cola `grabador.later`, no en los hilos de los clips). Si lo
        entrega y muestra lo que analizó la máquina, reemplaza al de la máquina; si no lo entregó, se vuelve a pedir
        en la espera siguiente; si entregó otra cosa o se acabaron las esperas, queda el de la máquina."""
        rec = grabador.recorder_of(self.hik)
        lag, again, asked = None, False, False
        try:
            if not (self._stop.is_set() or not self.hik.nvr_clips or self.hik.source_url or self.analyzer.private
                    or time.monotonic() < self._nvr_rest_until or not rec.allowed()):
                out = self.outbox.replacement_path(job.uuid)
                job.asked += 1
                # (para `nvr_wait`, la espera de verdad: si la cola viene atrasada, el pedido «al minuto» sale más tarde)
                age = (self._now() - job.end).total_seconds()
                step = max((w for w in job.waits if w <= age + 1.0), default=job.waits[k])
                lag, again, got = self._recorder_clip(job, out, rec, k)
                asked = True
                job.delivered = job.delivered or got
                rec.waited(step, got)
                if lag is not None:
                    self._clips_replaced(job, out, lag)
                    log.info("[%s] llegó el clip del grabador (pedido a los %s de terminado): reemplaza al de la "
                             "máquina", self.name, grabador.wait_name(job.waits[k]))
        except Exception:  # (bajar o comparar falló por lo que sea: la alerta ya tiene el clip de la máquina)
            log.exception("[%s] no se pudo bajar o comprobar el clip del grabador: queda el de la máquina", self.name)
            lag, again = None, False
        if lag is not None:
            rec.clip_result(True)
            with self._nvr_lock:
                self._nvr_empty = self._nvr_rests = 0
            return
        for u, _ts in job.alerts:  # (lo que haya quedado a medio bajar)
            self.outbox.replacement_cancel(u)
        if again and not self._stop.is_set():
            # no lo entregó: capaz que más tarde sí. La espera que sigue (las que ya pasaron, porque este pedido
            # salió tarde o tardó, se saltean: pedirlo de nuevo enseguida no cambia nada)
            age = (self._now() - job.end).total_seconds()
            nxt = next((i for i in range(k + 1, len(job.waits)) if job.waits[i] > age + 1.0), None)
            if nxt is not None:
                return self._later(job, nxt)
        if job.asked:  # (el clip quedó con el video de la máquina)
            rec.clip_result(False)
        if job.delivered:
            with self._nvr_lock:
                self._nvr_empty = 0
        elif asked and again and job.waits[k] >= 60.0:  # se acabaron las esperas y no entregó nada, nunca
            # (solo si se lo esperó un rato: lo recién grabado casi nunca lo entrega, y con `VIGIA_NVR_ESPERAS=15` un
            # grabador sano descansaría cada poco)
            log.info("[%s] el grabador no entregó el clip (se le pidió %d veces, la última a los %s de terminado): "
                     "queda el de la máquina", self.name, job.asked, grabador.wait_name(job.waits[k]))
            self._nvr_nothing()

    def _nvr_nothing(self) -> None:
        """El grabador no entregó nada del clip de una alerta de esta cámara, en ningún pedido. Con `REST_AFTER`
        seguidas así (15 dic: Ancap «caja», 0 de 1343: ¿ese canal no se graba?) no se le pide más por un rato, cada
        vez más largo: no se le abren transmisiones al grabador del cliente para nada."""
        now = time.monotonic()
        with self._nvr_lock:
            if now < self._nvr_rest_until:
                return  # (ya está descansando: son los clips que quedaban pedidos)
            self._nvr_empty += 1
            if self._nvr_empty < grabador.REST_AFTER:
                return
            rest = min(grabador.REST_S * (2 ** self._nvr_rests), grabador.REST_MAX_S)
            self._nvr_rest_until, self._nvr_rests = now + rest, self._nvr_rests + 1
            self._nvr_empty = grabador.REST_AFTER - 1  # (al volver, con una sola que no llegue descansa de nuevo)
        log.warning("[%s] el grabador no entregó la grabación de las últimas alertas de esta cámara, ni esperando "
                    "(¿ese canal no se graba?); por %.0f min no se le pide: las alertas llevan el clip de la máquina",
                    self.name, rest / 60)

    def _cut_short(self, job: RecorderJob, out: Path, final: bool) -> bool:
        """¿El grabador entregó el tramo cortado? Pasa cuando todavía no tiene todo lo grabado: es «todavía no», y
        se vuelve a pedir más tarde (si no, reemplazaría a un clip entero con uno sin el «después», o con la alerta
        afuera del video). En el último pedido alcanza con que se vea la alerta."""
        want = (job.end - job.start).total_seconds()
        got = video_duration(out) or 0.0
        if got >= want * 0.9:
            return False
        last = max((ts - job.start_ts for _u, ts in job.alerts if ts is not None), default=want)
        return not (final and got >= last + 1.0)

    def _recorder_clip(self, job: RecorderJob, out: Path, rec, k: int = 0) -> tuple[float | None, bool, bool]:
        """El pedido `k` al grabador del tramo de `job`, a `out`, comprobando que muestre lo que analizó la máquina
        (`agent/grabador.py`: 14 dic, un grabador con el reloj corrido entregaba otro momento y en la app se veía el
        recuadro de la alerta sobre un lugar vacío). Devuelve (cuántos segundos más tarde aparece ahí cada momento, o
        None si no sirve; si conviene volver a pedirlo más tarde, porque el pedido de siempre no llegó o desde ahora
        se pide distinto; si el grabador entregó algo)."""
        final = k >= len(job.waits) - 1
        # las pruebas con la hora de su reloj se guardan para cuando ya lo tendría (lo recién grabado casi nunca está)
        early = job.waits[k] < grabador.PROBE_FROM_S and not final
        if not job.check:
            got = download_nvr_clip(self.hik, job.start, job.end, out)
            why = "" if got else download_failure()
            if got and self._cut_short(job, out, final):
                Path(out).unlink(missing_ok=True)
                got, why = False, "corto"
            if not got:
                rec.missed(why)
                if why.startswith(("401", "403")):
                    rec.deny()
                    return None, False, False
            return (0.0 if got else None), not got, got
        shift, tried, delivered = rec.shift, [], False  # (lo probado en este pedido: corrimiento y si entregó algo)
        while shift is not None and not self._stop.is_set():
            move = timedelta(seconds=shift)
            got = download_nvr_clip(self.hik, job.start + move, job.end + move, out)
            why = "" if got else download_failure()
            if got and self._cut_short(job, out, final):
                got, why = False, "corto"
            res = cotejo.compare(job.ref, job.start_ts, out, spots=job.spots) if got else None
            # (uno que no se pudo comparar no reemplaza al de la máquina, que es seguro el momento correcto: antes del
            # 15 dic se usaba si el grabador venía coincidiendo, porque si no la alerta no tenía clip)
            if res is not None and rec.judge(shift, res) and res.ok:
                return res.lag, False, True
            Path(out).unlink(missing_ok=True)
            tried.append((shift, res is not None))
            if res is not None:
                delivered = True
                log.info("[%s] el clip del grabador no se usa (%s; parecido %.2f): queda el de la máquina",
                         self.name, res.why or "no coincide", res.score)
                if res.ok is None:
                    return None, False, True  # (no se pudo comparar: pedirlo de nuevo no lo arregla)
            else:
                rec.missed(why)
                if why.startswith(("401", "403")):
                    rec.deny()  # (rechazó la bajada: insistir puede hacer que bloquee a la máquina)
                    return None, False, delivered
            # ¿algo más para probar ahora? (lo que dice el reloj del grabador, lo que había coincidido antes)
            shift = rec.next_shift(tried, lambda: grabador.hints_of(self.hik, rec=rec), early=early)
        # Más tarde, solo si el pedido de siempre no llegó (lo que llegó ya se juzgó: pedirlo de nuevo es juzgarlo dos
        # veces, y un grabador quedaría en pausa por un solo clip), o si desde ahora se le pide distinto y eso no llegó.
        missing = bool(tried) and not tried[0][1]
        switched = bool(tried) and abs(rec.shift - tried[0][0]) > grabador.NEAR_S and not tried[-1][1]
        return None, missing or switched, delivered

    def _clips_replaced(self, job: RecorderJob, out: Path, lag: float) -> None:
        """El clip del grabador `out` reemplaza al de la máquina en cada alerta del clip: la primera lo tiene en su
        lugar, las demás un enlace al mismo archivo, y cada una su segundo (el tramo del grabador arranca donde el
        del buffer: tantos segundos después, más lo que el grabador lo muestra corrido)."""
        for u, _ts in job.alerts[1:]:  # (antes de avisar que está listo: la cola lo sube y borra la carpeta)
            dst = self.outbox.replacement_path(u)
            try:
                dst.unlink(missing_ok=True)
                os.link(out, dst)
            except OSError:
                shutil.copyfile(out, dst)
        for u, ts in job.alerts:
            offset = None if ts is None else round(min(job.top, max(0.0, ts - job.start_ts + lag)), 2)
            self.outbox.replacement_done(u, "nvr", offset)

    def _nvr_status(self) -> dict:
        """Cómo vienen los clips del grabador de esta cámara, para el estado: «ok», «corregido» (su reloj está corrido
        y se le pide con la diferencia), «a_prueba» (se le pide con la hora que dice su reloj y todavía no coincidió
        ninguno), «no_coincide» o «pausa» (entrega otro momento: va el clip de la máquina), «sin_permiso» (rechazó
        la bajada); cuánto dice su propio reloj que está corrido (`nvr_clock_s`); y, para afinar la comparación con
        datos de verdad, el parecido del último clip y la cuenta de los que coincidieron, no coincidieron, no se
        pudieron comparar y los pedidos que el grabador no entregó («12/1/3/40») desde que arrancó el proceso, con los
        motivos que más se repiten de los que no entregó (`nvr_fail`: «nada ×31 · corto ×9») y a qué espera entrega
        (`nvr_wait`: «fluidos 34/40 · 1m 30/40 · 2m 3/9»: clips que terminaron con el video del grabador de los que
        se le pidieron, y por cada espera, entregados de pedidos). «no_entrega»: el canal de esta cámara no entregó
        nada en las últimas alertas, ni esperando, y descansa un rato."""
        if not self.hik.nvr_clips or self.hik.source_url or not grabador.enabled():
            return {}
        rec = grabador.recorder_of(self.hik)
        resting = time.monotonic() < self._nvr_rest_until
        if not (rec.note or rec.n_unknown or rec.n_missing or rec.n_clips or rec.n_skipped or resting):
            return {}
        clock = rec.clock_s()
        # (un canal que no entrega nada, nunca, es de esta cámara: va primero que lo que se sabe del grabador, salvo
        # que el grabador entero esté entregando otro momento o haya rechazado la bajada)
        note = "no_entrega" if resting and rec.note not in ("no_coincide", "pausa", "sin_permiso") else rec.note
        return {**({"nvr": note} if note else {}),
                **({"nvr_shift_s": round(rec.shift)} if abs(rec.shift) >= 1 else {}),
                **({"nvr_clock_s": round(clock)} if clock is not None else {}),
                **({"nvr_score": rec.last_score} if rec.last_score is not None else {}),
                "nvr_n": f"{rec.n_ok}/{rec.n_bad}/{rec.n_unknown}/{rec.n_missing}",
                **({"nvr_fail": why} if (why := rec.fail_text()) else {}),
                **({"nvr_wait": text} if (text := rec.wait_text()) else {})}

    def _clips_done(self, alerts: list, out: Path, source: str, offset_of) -> None:
        """El clip `out` (de la primera alerta) también para las demás: cada una con una copia en su lugar de la cola
        (un enlace al mismo archivo: no ocupa más disco) y su segundo."""
        for i, (u, x) in enumerate(alerts):
            if i:
                dst = self.outbox.clip_path(u)
                if not dst.parent.exists():  # (esa alerta ya no está en la cola)
                    continue
                try:
                    dst.unlink(missing_ok=True)
                    os.link(out, dst)
                except OSError:
                    shutil.copyfile(out, dst)
            self.outbox.clip_done(u, source, offset_of(x) if x is not None else None)

    def _gesture_engine(self):
        """El motor de gestos, si la cámara los está mirando (para escribir el gesto en curso sobre la imagen)."""
        return self.analyzer.engine.gestures if self.analyzer.gestures else None

    def _apply_theft(self) -> None:
        """La IA de movimientos de hurto (`analysis["ia_hurto"]`): prenderla, cambiarle el modelo (se activó otro en la
        app) o apagarla, en el hilo de la cámara y sin reconectar. Con el mismo modelo, el analizador sigue con lo que
        venía midiendo de cada persona (y toma las zonas nuevas). Un modelo que esta versión no puede usar queda
        apagado (y una línea en el registro, una vez)."""
        self.analyzer.set_theft(theft_spec(self._analysis, self.metrics_only))

    def _apply_analysis(self, analysis: dict) -> None:
        if without_keys(analysis, "detection", "ia_hurto") == without_keys(self._analysis, "detection", "ia_hurto"):
            # solo cambió la detección de personas (se probó otra sensibilidad) o el modelo de la IA de hurtos (se
            # activó otro): las reglas, el seguimiento y lo medido siguen como venían (no se empieza de cero a contar
            # los segundos de cada persona en su zona)
            self._analysis = analysis
            self._apply_detection(analysis)
            self._apply_theft()
            self._sync_pose()  # (la IA de hurtos mira la postura: engancharla o soltarla)
            return
        # identidad reservada (se le puso o se le sacó el plan «Prevenir acoso»): antes que nada, y aunque lo demás
        # venga mal. Al prenderla se tira lo guardado sin tapar
        was = self.analyzer.private
        if self.analyzer.set_privacy(bool(analysis.get("privacy"))) != was:
            log.info("[%s] identidad reservada %s", self.name,
                     "prendida: las caras se tapan antes de guardar o mandar nada" if not was else "apagada")
        try:
            zones, rule_cfg = parse_config(analysis)
        except Exception as exc:  # noqa: BLE001 - (un número en null, una clave rara): seguir con lo anterior
            log.warning("[%s] zonas, reglas o gestos inválidos, sigo con los anteriores: %s", self.name, exc)
            return
        self.analyzer.zones = zones
        # motor nuevo: los tiempos de las reglas y de los gestos rigen desde este cuadro
        self.analyzer.engine = RuleEngine(zones, rule_cfg)
        self._analysis = analysis
        self._apply_detection(analysis)  # otra sensibilidad o «Personas lejos»: desde este cuadro
        self._apply_theft()  # la IA de hurtos, con las zonas nuevas (o con otro modelo, o apagada)
        self._sync_pose()  # se prendieron o apagaron los gestos o la IA de hurtos: enganchar o soltar la postura
        # lo medido hasta ahora queda con las zonas viejas y la hora en curso sigue sumando (sin pisarla en el servidor)
        old = self.metrics
        self.metrics = old.with_zones(zones, rule_cfg.schedule)
        self._send_metrics(old.pending)
        self.live.zones = zones
        log.info("[%s] zonas, reglas y gestos actualizados (%d zonas)", self.name, len(zones))

    def _send_metrics(self, buckets: list[dict]) -> None:
        """Deja los cubos en la cola de la PC (un solo envío para todas las cámaras). Sin cola (pruebas,
        uso suelto) los manda directo en otro hilo; si falla, se reintentan con el próximo envío."""
        if self.metrics_queue is not None:
            self.metrics_queue.add([{"camera_id": self.id, **b} for b in buckets])
            return
        pending = self._metrics_pending + [{"camera_id": self.id, **b} for b in buckets]
        self._metrics_pending = []
        if not pending or self.client is None:
            return
        latest: dict[str, dict] = {}
        for b in pending:  # si un cubo quedó repetido por reintentos, vale el último
            latest[b["bucket_start"]] = b
        batch = list(latest.values())[-200:]

        def send() -> None:
            try:
                self.client.post_metrics(batch)  # type: ignore[union-attr]
            except Exception as exc:
                log.warning("[%s] no se pudieron enviar las métricas (%s); se reintenta", self.name, exc)
                self._metrics_pending = batch + self._metrics_pending
        self.clip_pool.submit(send)

    def _send_preview(self, jpg: bytes, faces: bool = False) -> None:
        try:
            self.client.preview(self.id, jpg, **({"faces": True} if faces else {}))  # type: ignore[union-attr]
        except Exception as exc:
            log.debug("No se pudo enviar la vista previa: %s", exc)
