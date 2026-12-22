"""Capa común a todas las marcas de cámaras y grabadores (NVR/DVR).

El agente siempre hace lo mismo: abre un RTSP en vivo para analizar y, cuando hay un
evento, baja el tramo grabado del equipo. Lo único que cambia entre marcas son las
direcciones RTSP y la API HTTP de consulta. Marcas soportadas:

- Hikvision (`agent/hikvision.py`)  — iVMS-4200 / Hik-Connect son solo visores.
- Dahua     (`agent/dahua.py`)      — SmartPSS Lite / DMSS son solo visores.
- Hikvision por la nube (`agent/hikconnect.py`): sin IP ni puertos; el link de video lo da la API de
  Hik-Connect for Teams a través del servidor de Vigía.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

from core.clips import last_failure, redact, transcode_h264, video_duration

log = logging.getLogger("vigia.camaras")

BRANDS = ("hikvision", "dahua", "hikconnect", "ip")  # "ip" = por IP y puertos, la marca se detecta sola


@dataclass
class BaseCamera:
    """Datos de conexión comunes. Cada marca define cómo se arman sus URLs."""
    host: str
    username: str = "admin"
    password: str = ""
    channel: int = 1
    rtsp_port: int = 554
    http_port: int = 80
    detect_stream: str = "sub"  # "sub" (recomendado) o "main"
    nvr_clips: bool = True
    playback_time: str = "local"  # cómo interpreta el equipo starttime/endtime: "local" o "utc"
    timezone: str = "America/Argentina/Buenos_Aires"
    source_url: str | None = None  # URL RTSP manual (otra marca o caso especial)
    brand: str = "hikvision"

    @classmethod
    def from_config(cls, d: dict) -> "BaseCamera":
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields and v is not None})

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def _auth(self) -> str:
        if not self.username:
            return ""
        return f"{quote(self.username, safe='')}:{quote(self.password, safe='')}@"

    def _base(self) -> str:
        return f"rtsp://{self._auth()}{self.host}:{self.rtsp_port}"

    def _utc_or_local(self, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=self.tz)
        return dt.astimezone(timezone.utc if self.playback_time == "utc" else self.tz)

    def live_url(self, stream: str | None = None) -> str:
        raise NotImplementedError

    def playback_url(self, start: datetime, end: datetime) -> str:
        raise NotImplementedError

    def redacted(self, url: str) -> str:
        return redact(url)

    def ffmpeg_input_args(self) -> list[str]:
        return ["-rtsp_transport", "tcp", "-timeout", "10000000"]

    def open_failure(self, url: str) -> str | None:
        """Por qué no abrió el video, si se puede averiguar (OpenCV no lo dice). None = no se sabe."""
        return rtsp_diagnose(url) if url.lower().startswith("rtsp://") else None

    def opened(self) -> None:
        """El video de `live_url` abrió (Hik-Connect recuerda en qué formato; las demás marcas no hacen nada)."""


@dataclass
class AutoCamera(BaseCamera):
    """Grabador por IP y puertos de marca desconocida: la primera vez que se usa, prueba si responde como
    Hikvision (ISAPI) o como Dahua (CGI) y desde ahí se comporta como esa marca."""
    brand: str = "ip"
    cfg: dict = field(default_factory=dict, repr=False)
    _impl: BaseCamera | None = field(default=None, repr=False)

    def resolve(self) -> BaseCamera:
        if self._impl is None:
            brand = None
            if self.cfg.get("source_url"):  # con el link pegado la marca se lee del link: no hace falta probar
                try:
                    brand = parse_rtsp(self.cfg["source_url"]).get("brand")
                except ValueError:
                    brand = None
                brand = brand or "hikvision"
            self._impl = build_camera({**self.cfg, "brand": brand or detect_brand(self.cfg)})
        return self._impl

    def live_url(self, stream: str | None = None) -> str:
        return self.resolve().live_url(stream)

    def playback_url(self, start: datetime, end: datetime) -> str:
        return self.resolve().playback_url(start, end)

    def ffmpeg_input_args(self) -> list[str]:
        return self.resolve().ffmpeg_input_args()


_detected: dict[tuple, str] = {}
_detect_lock = threading.Lock()


def detect_brand(cfg: dict) -> str:
    """Hikvision o Dahua, según cómo responde el equipo (primero su página/API, después el video)."""
    key = (cfg.get("host"), cfg.get("http_port"), cfg.get("rtsp_port"), cfg.get("username"))
    with _detect_lock:
        if key in _detected:
            return _detected[key]
    brand = None
    for b in ("hikvision", "dahua"):
        if not build_and_probe({**cfg, "brand": b}).get("error"):
            brand = b
            break
    if brand is None:  # la página del equipo no contesta: probar el video de cada marca, en las dos calidades (si el
        # grabador no tiene activada la secundaria, con la principal igual se sabe la marca)
        first = cfg.get("detect_stream") or "sub"
        for stream in (first, "main" if first == "sub" else "sub"):
            for b in ("hikvision", "dahua"):
                try:
                    if test_stream(build_camera({**cfg, "brand": b}), stream).get("ok"):
                        brand = b
                        break
                except Exception:  # noqa: BLE001
                    pass
            if brand:
                break
    if brand is None:
        log.info("%s: desde esta PC no contestan ni la página del grabador ni el video, así que no se sabe si es "
                 "Hikvision o Dahua: se prueba como Hikvision (el motivo, en el aviso que sigue)", cfg.get("host"))
        return "hikvision"  # no se guarda: se vuelve a intentar en la próxima conexión
    log.info("Marca detectada para %s: %s", cfg.get("host"), brand.capitalize())
    with _detect_lock:
        _detected[key] = brand
    return brand


def build_and_probe(cfg: dict) -> dict:
    try:
        return probe(build_camera(cfg))
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def build_camera(cfg: dict) -> BaseCamera:
    """Crea la cámara que corresponda según `brand` (por defecto, Hikvision)."""
    brand = (cfg.get("brand") or "hikvision").lower()
    if brand == "ip":
        cam = AutoCamera.from_config({k: v for k, v in cfg.items() if k not in ("brand", "cfg", "_impl")})
        cam.cfg = dict(cfg)
        return cam
    if brand == "dahua":
        from .dahua import DahuaCamera
        return DahuaCamera.from_config(cfg)
    if brand == "hikconnect":
        from .hikconnect import HikConnectCamera
        return HikConnectCamera.from_config(cfg)
    from .hikvision import HikCamera
    return HikCamera.from_config(cfg)


_download = threading.local()


def download_failure() -> str:
    """Por qué el último `download_nvr_clip` de este hilo no dejó el tramo, en pocas palabras y sin direcciones: lo que
    contestó el equipo («404 Not Found», «453 Not Enough Bandwidth»), «sin respuesta», «nada» (abrió y no mandó
    video de ese rato), «corto» (mandó menos de la mitad)… «» si lo dejó."""
    return getattr(_download, "why", "")


def download_nvr_clip(cam: BaseCamera, start: datetime, end: datetime, out: str | Path,
                      timeout: int = 120) -> bool:
    """Descarga del grabador el tramo [start, end] y lo deja en H.264. False si no sirve (por qué: `download_failure`).

    Sirve para cualquier marca: solo usa `playback_url` de la cámara.
    """
    _download.why = ""
    duration = (end - start).total_seconds()
    url = cam.playback_url(start, end)
    ok = transcode_h264(url, out, timeout=timeout, duration=duration, extra_input=cam.ffmpeg_input_args())
    if not ok:
        _download.why = last_failure() or "no bajó"
        log.info("No se pudo bajar la grabación del equipo (%s): %s", cam.redacted(url), _download.why)
        return False
    got = video_duration(out) or 0.0
    if got < duration * 0.5:
        _download.why = "nada" if got < 1.0 else "corto"
        log.info("Grabación incompleta (%.1fs de %.1fs); se usa el buffer local", got, duration)
        Path(out).unlink(missing_ok=True)
        return False
    return True


def test_stream(cam: BaseCamera, stream: str = "sub", explain: bool = False) -> dict:
    """Abre el RTSP y lee un cuadro. Sirve para verificar usuario, clave, puerto y canal. `explain`: si no anda,
    averiguar por qué (`rtsp_diagnose`: tarda unos segundos más)."""
    import os

    import cv2

    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    url = cam.live_url(stream)
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    try:
        ok, frame = cap.read()
        if not ok:
            why = cam.open_failure(url) if explain else None
            return {"ok": False, "error": why or "No se pudo leer video (revisar usuario, clave, puerto RTSP y canal)"}
        cam.opened()
        return {"ok": True, "width": frame.shape[1], "height": frame.shape[0],
                "fps": cap.get(cv2.CAP_PROP_FPS)}
    finally:
        cap.release()


def probe(cam: BaseCamera) -> dict:
    """Consulta datos del equipo y sus canales, según la marca."""
    if isinstance(cam, AutoCamera):
        impl = cam.resolve()
        return {**probe(impl), "brand_detected": impl.brand}
    if cam.brand == "dahua":
        from .dahua import probe as _probe
    elif cam.brand == "hikconnect":
        from .hikconnect import probe as _probe
    else:
        from .hikvision import probe as _probe
    return _probe(cam)


_HOST_RE = None


def fix_rtsp_link(url: str) -> str:
    """Un link RTSP con la clave escrita tal cual se arma bien. Si la clave (o el usuario) tiene «#», «?», «/», «@» o
    espacios, el link se corta ahí: todo lo que sigue a un «#» se pierde, VLC no lo abre y la app decía «el puerto no
    es un número». Esos caracteres se codifican (#→%23…) solo en el usuario y la clave; lo demás queda igual, y un
    link ya codificado no cambia. El grabador recibe la clave de siempre (VLC y FFmpeg la decodifican)."""
    import re
    from urllib.parse import quote, unquote

    global _HOST_RE
    if _HOST_RE is None:
        _HOST_RE = re.compile(r"^(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.\-]+)(:\d+)?$")
    s = (url or "").strip()
    head, sep, rest = s.partition("://")
    if not sep or head.lower() != "rtsp" or "@" not in rest:
        return s
    userinfo, _, tail = rest.rpartition("@")  # el último «@» es el que separa la clave del grabador
    host = re.split(r"[/?#]", tail, maxsplit=1)[0]
    if not _HOST_RE.match(host):
        return s
    user, colon, password = userinfo.partition(":")
    safe = "!$&'()*+,;="
    fixed = quote(unquote(user), safe=safe) + (colon + quote(unquote(password), safe=safe) if colon else "")
    return f"{head}://{fixed}@{tail}"


def parse_rtsp(url: str) -> dict:
    """Los datos de un link RTSP como los que pasan los técnicos, para no copiarlos a mano:
    rtsp://usuario:clave@host:puerto/Streaming/Channels/401 (Hikvision: canal 4, calidad principal; 402 secundaria) o
    rtsp://usuario:clave@host:puerto/cam/realmonitor?channel=4&subtype=0 (Dahua). ValueError si no se entiende."""
    import re
    from urllib.parse import parse_qs, unquote, urlsplit

    u = urlsplit(fix_rtsp_link(url))
    if u.scheme.lower() != "rtsp" or not u.hostname:
        raise ValueError("No parece un link RTSP (tiene que empezar con rtsp://)")
    try:
        port = u.port or 554
    except ValueError as exc:
        raise ValueError("El puerto del link no es un número") from exc
    out = {"host": u.hostname, "rtsp_port": port, "username": unquote(u.username or ""),
           "password": unquote(u.password or ""), "channel": None, "brand": None, "stream": None}
    path = u.path.rstrip("/")
    m = re.search(r"/Streaming/(?:Channels|tracks)/(\d+)$", path, re.I)
    if m and len(m.group(1)) >= 3:  # 401 = canal 4 · 01 principal / 02 secundaria
        out.update(channel=int(m.group(1)[:-2]), brand="hikvision",
                   stream="main" if m.group(1).endswith("01") else "sub")
    elif m:
        out.update(channel=int(m.group(1)), brand="hikvision")
    elif re.search(r"/h26[45]/ch(\d+)/", path, re.I):  # Hikvision viejo: /h264/ch1/main/av_stream
        mm = re.search(r"/h26[45]/ch(\d+)/(main|sub)", path, re.I)
        out.update(channel=int(mm.group(1)) if mm else None, brand="hikvision",
                   stream=(mm.group(2).lower() if mm else None))
    elif "realmonitor" in path.lower():
        q = parse_qs(u.query)
        ch = (q.get("channel") or [None])[0]
        sub = (q.get("subtype") or [None])[0]
        out.update(channel=int(ch) if ch and ch.isdigit() else None, brand="dahua",
                   stream=None if sub is None else ("main" if sub == "0" else "sub"))
    return out


def probe_connection(cfg: dict) -> dict:
    """Probar un grabador por IP y puertos DESDE ESTA PC, antes de cargar sus cámaras: la página (modelo, canales; si
    el puerto HTTP está abierto) y el video del canal (la calidad secundaria y, si no anda, la principal). `cfg`: host,
    rtsp_port, http_port (None = no está abierto), username, password, channel y, si se pegó, `source_url` (el link:
    se prueba tal cual, como VLC)."""
    base = {"host": cfg["host"], "rtsp_port": int(cfg.get("rtsp_port") or 554),
            "http_port": int(cfg.get("http_port") or 80), "username": cfg.get("username") or "",
            "password": cfg.get("password") or "", "channel": int(cfg.get("channel") or 1)}
    http: dict = {"error": "puerto HTTP no indicado"}
    brand = None
    if cfg.get("http_port"):
        for b in ("hikvision", "dahua"):
            res = build_and_probe({**base, "brand": b})
            if not res.get("error"):
                http, brand = res, b
                break
            http = res
    video: dict = {"ok": False, "error": "no se probó"}
    if cfg.get("source_url"):  # el link que pasaron, tal cual
        link = parse_rtsp(cfg["source_url"])
        try:
            video = test_stream(build_camera({**base, "brand": link.get("brand") or "hikvision",
                                              "source_url": cfg["source_url"]}), explain=True)
        except Exception as exc:  # noqa: BLE001
            video = {"ok": False, "error": str(exc)}
        if video.get("ok"):
            video["quality"] = link.get("stream")
            return {"http": http, "video": video, "brand": brand or link.get("brand")}
    brands = [brand] if brand else ["hikvision", "dahua"]
    for i, b in enumerate(brands):
        cam = build_camera({**base, "brand": b})
        for stream in ("sub", "main"):  # la secundaria (menos internet) y, si no anda, la principal
            try:  # el porqué se averigua una vez (con la última marca): tarda unos segundos
                video = test_stream(cam, stream, explain=i == len(brands) - 1 and stream == "main")
            except Exception as exc:  # noqa: BLE001
                video = {"ok": False, "error": str(exc)}
            if video.get("ok"):
                video["quality"] = stream
                return {"http": http, "video": video, "brand": brand or b}
    return {"http": http, "video": video, "brand": brand}


OTHER_PORT = ("Pedí que redirijan un puerto al RTSP del grabador (el 554 de adentro) y usá ese; los del programa de la "
              "marca (8000 en Hikvision, 37777 en Dahua) no sirven para tomar el video")
# Puertos que los técnicos pasan a menudo porque son los que usan los programas de la marca (iVMS-4200, SmartPSS, la app):
# por ahí no sale el video RTSP.
SDK_PORTS = {
    8000: "el 8000 es el puerto del programa de Hikvision (iVMS-4200 y la app), no el de video. " + OTHER_PORT,
    37777: "el 37777 es el puerto del programa de Dahua (SmartPSS y la app), no el de video. " + OTHER_PORT,
}


class _NoReply(Exception):
    """El grabador aceptó la conexión pero no contestó el pedido (no es lo mismo que un puerto que no contesta)."""


class _Closed(ConnectionResetError):
    """La otra punta aceptó la conexión y la cerró sin mandar nada (para el diagnóstico es como cortarla)."""


# Tras una clave rechazada (o un grabador que corta al recibirla) no se vuelve a probar sola enseguida: cada intento
# con la clave mal cuenta como uno fallido y el grabador termina bloqueando a esa IP (Hikvision, unos 30 minutos), y
# ahí no abre ninguna cámara de ese grabador desde esa PC o máquina, ni con la clave buena (27 nov, Mayorista Alberto).
AUTH_HOLD_S = 30 * 60
HOLD_NOTE = ("No se reintenta sola por 30 minutos (cada intento con la clave mal alarga el bloqueo); al corregir "
             "la clave, sí")


class Diagnosis(str):
    """El motivo en castellano. `hold` = no reintentar enseguida (ver `AUTH_HOLD_S`)."""

    hold = False


def _held(text: str) -> Diagnosis:
    d = Diagnosis(f"{text}. {HOLD_NOTE}")
    d.hold = True
    return d


# Una clave con la que esa cámara ya anduvo y que ahora el grabador rechaza casi nunca está mal: 22 dic, un grabador que
# se cortaba cada pocos minutos rechazaba 2 o 3 de sus 14 cámaras cada vez que volvían todas juntas, y a la media hora
# las aceptaba con la misma clave. Se prueba antes unas pocas veces y recién después se espera lo de siempre (si se la
# cambiaron de verdad, son 3 intentos más por cámara).
KNOWN_KEY_RETRY_S = (60.0, 180.0, 600.0)


def retry_wait(why: object, backoff: float, refused: int | None = None) -> float:
    """Cuánto esperar antes de volver a abrir el video: lo de siempre, o `AUTH_HOLD_S` si la clave fue rechazada.
    `refused`: con esta misma clave la cámara ya anduvo, y cuántas veces seguidas la rechazó desde entonces."""
    if not getattr(why, "hold", False):
        return backoff
    if refused is not None and refused < len(KNOWN_KEY_RETRY_S):
        return KNOWN_KEY_RETRY_S[refused]
    return float(AUTH_HOLD_S)


def known_key_note(wait: float) -> str:
    """El motivo que se muestra mientras se reintenta con una clave que ya anduvo."""
    return ("el grabador rechazó la clave, pero con esta misma clave la cámara venía andando: seguramente es algo del "
            "grabador o del internet del local (pasa cuando se corta y vuelven todas las cámaras juntas). Se prueba de "
            f"nuevo en {wait / 60:.0f} min")


def _rtsp_request(host: str, port: int, method: str, url: str, headers: dict, timeout: float) -> tuple[int, dict] | None:
    """Un pedido RTSP en una conexión propia: (código, cabeceras en minúscula; las repetidas, juntas). None = la otra
    punta no contestó como RTSP. Si conecta pero no contesta a tiempo: `_NoReply`."""
    import socket

    lines = [f"{method} {url} RTSP/1.0", "CSeq: 1", "Accept: application/sdp", "User-Agent: Vigia"]
    lines += [f"{k}: {v}" for k, v in headers.items()]
    with socket.create_connection((host, port), timeout) as sock:
        sock.settimeout(timeout)
        data = b""
        try:
            sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
            while b"\r\n\r\n" not in data and len(data) < 16384:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        except (TimeoutError, socket.timeout) as exc:
            raise _NoReply from exc
    if not data:
        raise _Closed("cerró sin contestar")
    head = data.split(b"\r\n\r\n", 1)[0].decode("latin-1", "replace").split("\r\n")
    parts = head[0].split(" ", 2) if head else []
    if len(parts) < 2 or not parts[0].upper().startswith("RTSP/") or not parts[1].isdigit():
        return None
    out: dict[str, str] = {}
    for line in head[1:]:
        k, _, v = line.partition(":")
        key = k.strip().lower()
        out[key] = (out[key] + "\n" if key in out else "") + v.strip()
    return int(parts[1]), out


def _authorization(challenges: str, user: str, password: str, method: str, uri: str) -> str | None:
    """La cabecera Authorization para el desafío del grabador (Digest, si lo ofrece; si no, Basic)."""
    import base64
    import hashlib
    import re
    import secrets

    digest = next((c for c in challenges.split("\n") if c.lower().startswith("digest")), None)
    if digest:
        p = dict(re.findall(r'(\w+)="?([^",]*)"?', digest[6:]))
        md5 = lambda t: hashlib.md5(t.encode()).hexdigest()  # noqa: E731,S324 - lo pide el protocolo
        ha1, ha2 = md5(f"{user}:{p.get('realm', '')}:{password}"), md5(f"{method}:{uri}")
        nonce = p.get("nonce", "")
        if "auth" in (p.get("qop") or "").split(","):
            cnonce, nc = secrets.token_hex(8), "00000001"
            resp = md5(f"{ha1}:{nonce}:{nc}:{cnonce}:auth:{ha2}")
            extra = f', qop=auth, nc={nc}, cnonce="{cnonce}"'
        else:
            resp, extra = md5(f"{ha1}:{nonce}:{ha2}"), ""
        return (f'Digest username="{user}", realm="{p.get("realm", "")}", nonce="{nonce}", uri="{uri}", '
                f'response="{resp}"' + (f', opaque="{p["opaque"]}"' if p.get("opaque") else "") + extra)
    if challenges.lower().startswith("basic") or "\nbasic" in challenges.lower():
        return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()
    return None


def _other_quality(url: str) -> str | None:
    """El mismo canal en la otra calidad: Hikvision …/Channels/402 ↔ 401; Dahua subtype=1 ↔ 0."""
    import re

    m = re.search(r"(/Streaming/Channels/\d+)(0[12])(\b|$)", url, re.I)
    if m:
        return url[:m.start(2)] + ("01" if m.group(2) == "02" else "02") + url[m.end(2):]
    if "subtype=1" in url:
        return url.replace("subtype=1", "subtype=0")
    if "subtype=0" in url:
        return url.replace("subtype=0", "subtype=1")
    return None


def rtsp_diagnose(url: str, timeout: float = 6.0) -> str:
    """Por qué no abre un video RTSP, en castellano (OpenCV solo dice que no pudo): el nombre no existe, el puerto no
    contesta, no es un servidor de video, usuario o clave mal (o el grabador bloqueó a esta PC por eso), ese canal o
    calidad no existe, sin permiso, sin transmisiones libres, o el grabador entrega el video y lo que falla es leerlo en
    esta PC. Devuelve un `Diagnosis`: con `hold` cuando no conviene reintentar enseguida (`retry_wait`)."""
    import socket
    from urllib.parse import unquote, urlsplit, urlunsplit

    u = urlsplit(url)
    host, port = u.hostname or "", u.port or 554
    user, password = unquote(u.username or ""), unquote(u.password or "")
    try:
        socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError):
        return Diagnosis(f"no se encuentra «{host}»: el DDNS no existe, venció o está mal escrito (o esta PC no tiene "
                         "internet)")
    asked_key = [False]  # ¿el grabador contestó como video y pidió la clave? (el corte vino después, al mandársela)

    def ask(target: str) -> tuple[int, dict] | None:
        clean = urlunsplit((u.scheme, f"{host}:{port}", urlsplit(target).path, urlsplit(target).query, ""))
        res = _rtsp_request(host, port, "DESCRIBE", clean, {}, timeout)
        if res and res[0] == 401 and user:
            auth = _authorization(res[1].get("www-authenticate", ""), user, password, "DESCRIBE", clean)
            if auth:
                asked_key[0] = True
                res = _rtsp_request(host, port, "DESCRIBE", clean, {"Authorization": auth}, timeout)
        return res

    locked = ("el grabador contesta como video pero corta al recibir la clave: bloqueó a esta PC por claves mal "
              "puestas. Esperá 30 minutos o reiniciá el grabador y revisá la clave guardada")
    not_video = SDK_PORTS.get(port, "")
    # Un corte antes de pedir la clave: o el puerto no es el de video, o el corte es solo para esta PC (el grabador la
    # bloqueó, o la PC está en la red del local y el router no deja entrar por la dirección de afuera desde adentro)
    only_here = ("" if not_video else
                 ". La otra: que el corte sea solo para esta PC. Si el mismo link anda desde el celular con datos o "
                 "desde otra PC, el grabador bloqueó a esta por claves mal puestas (esperá unos 30 minutos o reiniciá el "
                 "grabador) o esta PC está dentro de la red del local (probá desde otra red)")
    try:
        res = ask(url)
    except _NoReply:
        if asked_key[0]:
            return _held(locked)
        if not_video:
            return Diagnosis(f"{host}:{port} acepta la conexión pero no contesta el pedido de video: {not_video}")
        return Diagnosis(f"{host}:{port} acepta la conexión pero no contesta el pedido de video: el grabador puede "
                         "haber bloqueado a esta PC por intentos fallidos (esperá unos 30 minutos) o la conexión es "
                         "muy lenta")
    except (ConnectionResetError, ConnectionAbortedError):
        if asked_key[0]:
            return _held(locked)
        # Conectó (el nombre, el router y el reenvío andan) y la otra punta cortó al recibir el pedido de video: lo
        # típico de un puerto que no es RTSP, como el 8000 de Hikvision.
        head = f"se llega a {host}:{port} (el DDNS y el router andan) pero corta la conexión al pedir el video"
        if not_video:
            return Diagnosis(f"{head}: ese puerto no es el de video (RTSP). {not_video}")
        return Diagnosis(f"{head}. Una posibilidad: ese puerto no es el de video (RTSP). {OTHER_PORT}{only_here}")
    except (TimeoutError, socket.timeout):
        return Diagnosis(f"{host} no contesta en el puerto {port} desde esta PC: no está abierto (o no está "
                         "redirigido al grabador) en el router del local, el DDNS apunta a otra IP, o el proveedor de "
                         "internet del local no deja entrar. Si VLC sí lo abre desde esta misma PC, es el firewall o el "
                         "antivirus de Windows: permitile a «Analítica Crítica» conectarse")
    except ConnectionRefusedError:
        return Diagnosis(f"{host} rechaza la conexión en el puerto {port}: ese puerto no está redirigido al grabador "
                         "en el router del local")
    except OSError as exc:
        return Diagnosis(f"no se puede llegar a {host}:{port} ({exc.strerror or exc}): revisá el DDNS, el router del "
                         "local y el internet de esta PC")
    if res is None:
        if asked_key[0]:
            return _held(locked)
        return Diagnosis(f"{host}:{port} contesta pero no como video (RTSP): "
                         f"{not_video or '¿ese es el puerto de video? (el 554 de adentro; quizá se redirigió el de la página)'}")
    code = res[0]
    if code == 200:
        return Diagnosis("el grabador entrega el video (usuario, clave y canal están bien) pero esta PC no lo pudo "
                         "leer: ¿video en H.265 o un códec raro? Probá poner el subflujo del grabador en H.264")
    if code == 401:
        return _held("el grabador rechazó el usuario o la clave (o quedó bloqueado por intentos fallidos): revisala "
                     "letra por letra, con mayúsculas y minúsculas")
    if code == 403:
        return Diagnosis("el usuario no tiene permiso para ver ese canal: dale «vista en vivo» en el grabador")
    if code in (404, 400, 454, 457):
        other = _other_quality(url)
        try:
            alt = ask(other) if other else None
        except (OSError, _NoReply):
            alt = None
        if alt and alt[0] == 200:
            return Diagnosis("ese canal existe pero la calidad que se pide no está activada en el grabador (el "
                             "subflujo): activalo, o elegí la calidad principal")
        return Diagnosis("el grabador contesta pero no tiene ese canal: revisá el número de canal")
    if code in (453, 503):
        return Diagnosis("el grabador no da más transmisiones a la vez: cerrá otras (otra PC, el celular, la máquina "
                         "de análisis)")
    return Diagnosis(f"el grabador respondió {code} al pedir el video")
