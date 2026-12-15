"""El clip que se baja del grabador tiene que mostrar lo que analizó la máquina (14 dic).

Un grabador graba con SU reloj. Si lo tiene corrido (segundos, minutos, una hora por un horario de verano mal puesto,
o la zona horaria), el tramo que se le pide es de otro momento: con clips de 16 s la persona de la alerta ya no sale
y en la app se ve el recuadro sobre un lugar vacío (Farmacia Pitagoras: 55 % de esos clips marcados «falsa alarma»).

Por cada grabador (dirección + puerto del video), en este proceso:

1. Cada clip que se baja se compara con los cuadros que analizó la máquina (`core/cotejo.py`). Si coincide, se usa,
   con el segundo de la alerta corregido; lo que estaba corrido se aprende (`shift`) y el pedido siguiente ya sale
   corrido.
2. Si no coincide, se le pregunta la hora al grabador: por su página si el puerto web está abierto (Hikvision
   `/ISAPI/System/time`, Dahua `getCurrentTime`, con el usuario de la cámara) y por la cabecera «Date» de su
   respuesta RTSP (sin clave). Se prueba con esa diferencia; si coincide, queda aprendida.
3. Si el grabador no entrega nada, puede ser que tenga el reloj ATRASADO: para él, el rato que se le pide todavía
   no pasó (15 dic, el otro grabador de la farmacia: 38 min 40 s atrasado, y en semanas no entregó un solo clip). Se le
   pregunta la hora igual y, si dice que está atrasado, se prueba una vez con esa diferencia.
4. Si nada coincide, la alerta lleva el clip que arma la máquina con lo que analizó (siempre es el momento correcto).
   Con `PAUSE_AFTER` clips seguidos sin coincidir se deja de bajarle a ese grabador por un rato (no gasta máquina) y
   después se vuelve a probar.

`VIGIA_COTEJO=no` vuelve a lo de antes (usar el clip del grabador sin comparar).
"""
from __future__ import annotations

import logging
import os
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

log = logging.getLogger("vigia.grabador")

TRUST_AFTER = 2  # clips seguidos que coincidieron: desde ahí, si un clip no se puede comparar, se le cree
PAUSE_AFTER = 3  # clips seguidos que no coincidieron: se deja de bajarle a ese grabador...
PAUSE_S = 30 * 60.0  # ...por este rato (se duplica cada vez que vuelve a fallar, hasta PAUSE_MAX_S)
PAUSE_MAX_S = 6 * 3600.0
HINT_EVERY_S = 30 * 60.0  # cada cuánto se le vuelve a preguntar la hora al grabador
NEAR_S = 6.0  # dos corrimientos a menos de esto son el mismo (la comparación busca ±8 s adentro del clip)
MAX_SHIFT_S = 14 * 3600.0  # más corrido que esto no se prueba
LEARN = 0.5  # cuánto de lo que sobró en cada clip se suma a lo aprendido (suaviza)


def enabled() -> bool:
    return (os.getenv("VIGIA_COTEJO") or "").strip().lower() not in ("no", "0", "off", "false")


_MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                      "dec"), 1)}
_DATE_LINE = re.compile(r"^date:[ \t]*(.+?)[ \t]*$", re.IGNORECASE | re.MULTILINE)


def parse_rtsp_date(value: str) -> datetime | None:
    """La fecha de una cabecera «Date» como la mandan los grabadores, sin zona. Hikvision: «Mon, Dec 14 2026 13:27:28
    GMT»; lo normal: «Mon, 14 Dec 2026 13:27:28 GMT». None si no se entiende."""
    clock = re.search(r"\b(\d{1,2}):(\d{2}):(\d{2})\b", value)
    year = re.search(r"\b(20\d{2})\b", value)
    month = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", value, re.IGNORECASE)
    if not clock or not year or not month:
        return None
    rest = value.replace(clock.group(0), " ").replace(year.group(0), " ")
    day = re.search(r"(?<!\d)(\d{1,2})(?!\d)", rest)
    if not day:
        return None
    try:
        return datetime(int(year.group(1)), _MONTHS[month.group(1).lower()], int(day.group(1)),  # noqa: DTZ001
                        int(clock.group(1)), int(clock.group(2)), int(clock.group(3)))  # (sin zona: no se sabe)
    except ValueError:
        return None


def recorder_clock(host: str, port: int, timeout: float = 4.0) -> datetime | None:
    """La hora que dice el grabador en su respuesta RTSP (sin zona, como la manda). Un pedido OPTIONS, sin usuario ni
    clave: no cuenta como intento de entrar. None si no contesta o no manda la fecha."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall((f"OPTIONS rtsp://{host}:{int(port)}/ RTSP/1.0\r\nCSeq: 1\r\n"
                          "User-Agent: AnaliticaCritica\r\n\r\n").encode())
            data = b""
            while b"\r\n\r\n" not in data and len(data) < 8192:
                chunk = sock.recv(2048)
                if not chunk:
                    break
                data += chunk
    except OSError:
        return None
    text = data.decode("latin-1", "replace")
    if not text.startswith("RTSP/"):
        return None
    m = _DATE_LINE.search(text)
    return parse_rtsp_date(m.group(1)) if m else None


_HIK_TIME = re.compile(r"<localTime>\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\s*(Z|[+-]\d{2}:?\d{2})?", re.IGNORECASE)
_DAHUA_TIME = re.compile(r"result\s*=\s*(\d{4})-(\d{1,2})-(\d{1,2})[ T](\d{1,2}):(\d{2}):(\d{2})")


def parse_page_time(text: str) -> tuple[datetime, float | None] | None:
    """La hora de la respuesta de la página del grabador: (lo que marca su reloj, sin zona; su diferencia con la hora
    universal en segundos, si la dice). Hikvision: `<localTime>2026-12-14T14:20:35-03:00</localTime>`; Dahua:
    `result=2026-12-14 14:20:35`."""
    m = _HIK_TIME.search(text)
    try:
        if m:
            seen = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")  # noqa: DTZ007 - (sin zona: lo que marca)
            off = m.group(2)
            if not off:
                return seen, None
            if off.upper() == "Z":
                return seen, 0.0
            sign = -1.0 if off[0] == "-" else 1.0
            digits = off[1:].replace(":", "")
            return seen, sign * (int(digits[:2]) * 3600 + int(digits[2:]) * 60)
        m = _DAHUA_TIME.search(text)
        if m:
            return datetime(*(int(v) for v in m.groups())), None  # noqa: DTZ001
    except ValueError:
        pass
    return None


def device_clock(cam, timeout: float = 4.0) -> tuple[datetime, float | None] | None:
    """La hora que marca el grabador según su página (`parse_page_time`), con el usuario y la clave de la cámara (los
    mismos con los que la máquina ya lee su video). None si no hay puerto web, no contesta, no deja o no se entiende."""
    host, port = str(getattr(cam, "host", "") or ""), int(getattr(cam, "http_port", 0) or 0)
    user = str(getattr(cam, "username", "") or "")
    if not host or not port or not user:
        return None
    import httpx
    brand = str(getattr(cam, "brand", "") or "")
    paths = ([] if brand == "dahua" else ["/ISAPI/System/time"]) + \
            ([] if brand == "hikvision" else ["/cgi-bin/global.cgi?action=getCurrentTime"])
    for path in paths:
        try:
            r = httpx.get(f"http://{host}:{port}{path}", auth=httpx.DigestAuth(user, str(getattr(cam, "password", ""))),
                          timeout=timeout)
        except (httpx.HTTPError, ValueError, OSError):
            continue
        if r.status_code != 200:
            continue
        seen = parse_page_time(r.text[:4000])
        if seen is not None:
            return seen
    return None


def page_hints(seen: datetime, offset_s: float | None, now_utc: datetime, tz_offset_s: float) -> list[float]:
    """Cuánto está corrido el reloj del grabador según su página (segundos; positivo = adelantado): lo que marca
    contra nuestra hora local (los clips se le piden con la hora local) y, si dice su zona y no es la nuestra,
    también en hora universal."""
    now = now_utc.replace(tzinfo=None)
    out = [float(round((seen - now).total_seconds() - tz_offset_s))]
    if offset_s is not None and abs(offset_s - tz_offset_s) > 1:
        out.append(float(round((seen - now).total_seconds() - offset_s)))
    return [h for h in out if abs(h) <= MAX_SHIFT_S]


def clock_hints(seen: datetime | None, now_utc: datetime, tz_offset_s: float) -> list[float]:
    """Cuánto puede estar corrido el reloj del grabador contra el de la máquina (segundos; positivo = adelantado),
    según la hora que dijo (`seen`, sin zona). No se sabe si la dice en su hora local o en hora universal: las dos
    cuentas, la más chica primero."""
    if seen is None:
        return []
    d = (seen - now_utc.replace(tzinfo=None)).total_seconds()
    out = []
    for cand in sorted({round(d - tz_offset_s), round(d)}, key=abs):
        if abs(cand) <= MAX_SHIFT_S:
            out.append(float(cand))
    return out


MAX_REASONS = 8  # motivos distintos de «no entregó» que se cuentan por grabador (los demás, juntos en «otros»)
TOP_REASONS = 3  # los que van al estado de la cámara
REASON_CHARS = 48


@dataclass
class Recorder:
    """Lo que se sabe de los clips de un grabador (en este proceso)."""
    name: str = ""
    shift: float = 0.0  # segundos que se le suman al pedido: su reloj contra el de la máquina
    good: int = 0  # clips seguidos que coincidieron
    bad: int = 0  # clips seguidos que no coincidieron
    pauses: int = 0
    off_until: float = 0.0
    hints: list[float] = field(default_factory=list)
    hint_at: float = -1e12
    hints_done: bool = False  # ya se probaron las pistas de esta consulta (no se repiten con cada clip)
    behind_done: bool = False  # ya se probó «tiene el reloj atrasado» con esta consulta (cuando no entrega nada)
    note: str = ""  # para el estado de la cámara: «ok», «corregido», «no_coincide», «pausa»
    # para afinar los umbrales con datos de verdad (van en el estado de la cámara): el parecido del último clip
    # comparado y cuántos coincidieron, no coincidieron y no se pudieron comparar desde que arrancó el proceso
    last_score: float | None = None
    n_ok: int = 0
    n_bad: int = 0
    n_unknown: int = 0
    n_missing: int = 0  # pedidos que el grabador no entregó (no hubo qué comparar)
    misses: dict = field(default_factory=dict)  # por qué no los entregó: motivo → cuántas veces
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def allowed(self, now: float | None = None) -> bool:
        """¿Se le baja el clip a este grabador ahora? (No, mientras dura la pausa por clips que no coincidían.)"""
        return (time.monotonic() if now is None else now) >= self.off_until

    def missed(self, why: str = "") -> None:
        """El grabador no entregó el tramo pedido (para la cuenta del estado). `why`: el motivo, en pocas palabras
        (`cameras.download_failure`): se cuentan hasta `MAX_REASONS` motivos distintos, el resto va en «otros»."""
        with self.lock:
            self.n_missing += 1
            if why:
                key = why[:REASON_CHARS]
                if key not in self.misses and len(self.misses) >= MAX_REASONS:
                    key = "otros"
                self.misses[key] = self.misses.get(key, 0) + 1

    def fail_text(self) -> str:
        """Por qué no entrega, para el estado de la cámara: los motivos que más se repiten («nada ×61 · corto ×20 ·
        453 Not Enough Bandwidth ×9»). «» si no faltó ninguno o no se sabe el motivo."""
        with self.lock:
            top = sorted(self.misses.items(), key=lambda kv: -kv[1])[:TOP_REASONS]
        return " · ".join(f"{k} ×{n}" for k, n in top)

    def judge(self, shift: float, res, now: float | None = None) -> bool:
        """Lo que dio comparar un clip bajado con el corrimiento `shift`: ¿se usa? Aprende de paso."""
        now = time.monotonic() if now is None else now
        mine = abs(shift - self.shift) <= NEAR_S
        with self.lock:
            if res.ok is None:  # no se pudo comparar: se le cree solo si viene coincidiendo
                self.n_unknown += 1
                return mine and self.good >= TRUST_AFTER
            self.last_score = round(float(getattr(res, "score", 0.0) or 0.0), 2)
            if res.ok:
                if mine:  # lo que sobró se va sumando de a poco
                    self.shift = round(self.shift + LEARN * res.lag, 2) if abs(res.lag) >= 0.4 else self.shift
                else:  # otro corrimiento que resultó: desde ahora se pide así
                    self.shift = round(shift + res.lag, 2)
                    if abs(self.shift) > NEAR_S:
                        log.warning("Grabador %s: su reloj está corrido %+.0f s contra el de la máquina; los clips "
                                    "se piden con esa diferencia", self.name, self.shift)
                    else:
                        log.info("Grabador %s: sus clips vuelven a coincidir sin correr el pedido", self.name)
                self.good, self.bad, self.n_ok = self.good + 1, 0, self.n_ok + 1
                if self.good >= TRUST_AFTER:  # (un solo clip que coincide no borra la historia de un grabador que falla)
                    self.pauses = 0
                self.note = "corregido" if abs(self.shift) > NEAR_S else "ok"
                return True
            self.n_bad += 1
            if mine:
                self.good, self.bad = 0, self.bad + 1
                self.note = "no_coincide"
                if self.bad >= PAUSE_AFTER:
                    pause = min(PAUSE_S * (2 ** self.pauses), PAUSE_MAX_S)
                    self.off_until, self.pauses, self.bad, self.note = now + pause, self.pauses + 1, 0, "pausa"
                    log.warning("Grabador %s: sus clips no muestran lo que analizó la máquina (¿el reloj del "
                                "grabador mal puesto?); por %.0f min las alertas llevan el clip de la máquina",
                                self.name, pause / 60)
            return False

    def next_shift(self, tried: list[float], ask, now: float | None = None, asked: bool = True,
                   behind: bool = False) -> float | None:
        """Otro corrimiento para probar con este mismo clip, o None. Primero sin corrimiento (lo aprendido puede haber
        quedado viejo: le arreglaron el reloj). Después, si `asked`, lo que diga el reloj del grabador: `ask()` le
        pregunta la hora y devuelve las pistas (`clock_hints`); se le pregunta como mucho cada `HINT_EVERY_S`, y las
        pistas que no sirvieron no se vuelven a probar hasta la consulta siguiente.

        `behind`: el grabador no entregó NADA con el pedido sin correr. Eso lo explica un reloj atrasado (para él, ese
        rato todavía no pasó; uno adelantado entrega otro momento, no nada): se prueba solo la pista más probable, solo
        si dice que está atrasado, y una vez por consulta (un grabador que no entrega por otro motivo no gasta más que
        la pregunta de la hora cada `HINT_EVERY_S`)."""
        now = time.monotonic() if now is None else now
        if all(abs(t) > NEAR_S for t in tried):
            return 0.0
        if not asked and not behind:
            return None
        with self.lock:  # (otra cámara del mismo grabador espera acá a que termine la consulta: unos segundos)
            if now - self.hint_at >= HINT_EVERY_S:
                self.hint_at, self.hints_done, self.behind_done = now, False, False
                try:
                    self.hints = list(ask() or [])
                except Exception:  # noqa: BLE001 - preguntar la hora no puede frenar el clip
                    self.hints = []
                if self.hints:
                    log.info("Grabador %s: según su reloj puede estar corrido %s s contra la máquina", self.name,
                             " o ".join(f"{h:+.0f}" for h in self.hints))
            if behind:
                h = self.hints[0] if self.hints else None
                if self.behind_done or h is None or h > -NEAR_S or any(abs(h - t) <= NEAR_S for t in tried):
                    return None
                self.behind_done = True
                log.info("Grabador %s: no entregó el tramo y su reloj marca %.0f s menos que el de la máquina; se "
                         "prueba pidiéndolo con esa diferencia", self.name, -h)
                return h
            if self.hints_done:
                return None
            for h in self.hints:
                if all(abs(h - t) > NEAR_S for t in tried):
                    return h
            self.hints_done = True
        return None


_RECORDERS: dict[tuple[str, int], Recorder] = {}
_LOCK = threading.Lock()


def recorder_of(cam) -> Recorder:
    """El grabador de una cámara (dirección y puerto del video): las cámaras del mismo grabador comparten lo aprendido."""
    key = (str(getattr(cam, "host", "") or "").lower(), int(getattr(cam, "rtsp_port", 0) or 0))
    with _LOCK:
        rec = _RECORDERS.get(key)
        if rec is None:
            rec = _RECORDERS[key] = Recorder(name=f"{key[0]}:{key[1]}")
        return rec


MAX_HINTS = 3  # como mucho tantos corrimientos para probar por consulta (cada uno es otra bajada)


def hints_of(cam, now_utc: datetime | None = None) -> list[float]:
    """Le pregunta la hora al grabador de `cam` y la pasa a pistas de cuánto está corrido, la más probable primero. Si
    su página contesta, alcanza (es lo que marca su reloj, dicho por él, con su zona); si no (sin puerto web, o el
    usuario no puede leerla), la cabecera de su respuesta RTSP, que no dice si es hora local o universal: las dos
    cuentas, la más chica primero. Sin repetir (dos a menos de `NEAR_S` son la misma)."""
    fixed = now_utc is not None
    now_utc = now_utc or datetime.now(timezone.utc)
    off = now_utc.astimezone(cam.tz).utcoffset()
    tz = off.total_seconds() if off is not None else 0.0
    page = device_clock(cam)
    if page is not None:
        hints = page_hints(page[0], page[1], now_utc if fixed else datetime.now(timezone.utc), tz)
    else:
        seen = recorder_clock(cam.host, cam.rtsp_port)
        hints = clock_hints(seen, now_utc if fixed else datetime.now(timezone.utc), tz)
    out: list[float] = []
    for h in hints:
        if all(abs(h - o) > NEAR_S for o in out):
            out.append(h)
    return out[:MAX_HINTS]


def reset() -> None:
    """Olvida lo aprendido (para las pruebas)."""
    with _LOCK:
        _RECORDERS.clear()
