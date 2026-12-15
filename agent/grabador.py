"""El clip que se baja del grabador tiene que mostrar lo que analizó la máquina (14 dic).

Un grabador graba con SU reloj. Si lo tiene corrido (segundos, minutos, una hora por un horario de verano mal puesto,
o la zona horaria), el tramo que se le pide es de otro momento: con clips de 16 s la persona de la alerta ya no sale
y en la app se ve el recuadro sobre un lugar vacío (Farmacia Pitagoras: 55 % de esos clips marcados «falsa alarma»).

Por cada grabador (dirección + puerto del video), en este proceso:

1. Cada clip que se baja se compara con los cuadros que analizó la máquina (`core/cotejo.py`). Si coincide, se usa,
   con el segundo de la alerta corregido; lo que estaba corrido se aprende (`shift`) y el pedido siguiente ya sale
   corrido.
2. Si no coincide, se le pregunta la hora al grabador: por su página si el puerto web está abierto (Hikvision
   `/ISAPI/System/time`, Dahua `getCurrentTime`, con el usuario de la cámara) y, si no, por la cabecera «Date» de su
   respuesta RTSP (sin clave). Se prueba con esa diferencia; si coincide, queda aprendida. Si con esa diferencia el
   grabador no entrega (4 de cada 5 pedidos de un rato recién grabado no llegan), igual se le sigue pidiendo así, «a
   prueba», hasta que un clip coincida: el tramo sin correr ya mostró otro momento y no se vuelve a bajar con cada
   alerta (15 dic: el grabador adelantado de la farmacia se corrigió así, con +312 s).
3. Si el grabador no entrega nada y su reloj dice otra hora que la que se venía usando (está ATRASADO: para él, el
   rato que se le pide todavía no pasó; o le arreglaron el reloj), se prueba con lo que dice su reloj, pocas veces
   por consulta. Con su reloj diciendo lo mismo que lo aprendido, que no entregue es lo de siempre: no se prueba
   nada más.
4. Si nada coincide, la alerta lleva el clip que arma la máquina con lo que analizó (siempre es el momento correcto).
   Con `PAUSE_AFTER` clips seguidos sin coincidir se deja de bajarle a ese grabador por un rato (no gasta máquina) y
   después se vuelve a probar.

Cuidado con las claves (27 nov: un grabador bloquea por media hora a quien le manda claves mal, y bloqueada la máquina
se caen todas sus cámaras): la hora se pregunta como mucho cada `HINT_EVERY_S`; si la página rechaza el usuario no se
le vuelve a preguntar por la página en un día (`PAGE_DENIED_S`; queda la cabecera RTSP, que no lleva clave), y si el
grabador rechaza la bajada con 401 o 403 no se le baja nada por `DENIED_S`.

`VIGIA_COTEJO=no` vuelve a lo de antes (usar el clip del grabador sin comparar).

**Se le pide más tarde, hasta que lo entregue (15 dic, el dueño: «probá esperar, 2 minutos, luego 3 y así hasta que
llegue fluido»).** Los grabadores casi nunca entregan lo que grabaron hace segundos (pedido a los 15 s: 10 a 23 %; el
mismo grabador, lo de hace 5 minutos: 82 a 98 %). Ahora la alerta sale enseguida con el clip que arma la máquina y el
del grabador se pide después, en una cola aparte (`Later`: no ocupa los hilos de los clips): al minuto de terminado el
tramo, a los 2, a los 3… (`waits`, `VIGIA_NVR_ESPERAS`), hasta que lo entregue; cuando llega y coincide, reemplaza al
de la máquina. Se vuelve a pedir solo si el pedido de siempre no entregó nada (un tramo cortado, que todavía no tiene
entero, cuenta como «todavía no»); lo que entregó y no coincide se juzga una sola vez. Un clip que no se pudo comparar
no reemplaza al de la máquina. Las pruebas con la hora de su reloj se hacen desde `PROBE_FROM_S`. Una cámara cuyo
canal no entrega nunca (`REST_AFTER` alertas seguidas sin nada) descansa un rato.
"""
from __future__ import annotations

import heapq
import logging
import os
import queue
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

log = logging.getLogger("vigia.grabador")
_LOCK = threading.Lock()

TRUST_AFTER = 2  # clips seguidos que coincidieron: desde ahí, si un clip no se puede comparar, se le cree
PAUSE_AFTER = 3  # clips seguidos que no coincidieron: se deja de bajarle a ese grabador...
PAUSE_S = 30 * 60.0  # ...por este rato (se duplica cada vez que vuelve a fallar, hasta PAUSE_MAX_S)
PAUSE_MAX_S = 6 * 3600.0
HINT_EVERY_S = 30 * 60.0  # cada cuánto se le vuelve a preguntar la hora al grabador
NEAR_S = 6.0  # dos corrimientos a menos de esto son el mismo (la comparación busca ±8 s adentro del clip)
AGREE_S = 12.0  # el reloj del grabador «dice lo mismo» que lo aprendido si difieren menos que esto (lo aprendido
#                 lleva además lo que tarda el video en llegar a la máquina, y la consulta tiene su segundo de error)
MAX_SHIFT_S = 14 * 3600.0  # más corrido que esto no se prueba
LEARN = 0.5  # cuánto de lo que sobró en cada clip se suma a lo aprendido (suaviza)
PROBES = 4  # pedidos con la hora que dice su reloj, por consulta, cuando el pedido de siempre no llegó
REFUTE_S = HINT_EVERY_S  # el pedido de siempre mostró otro momento: como prueba no se repite por este rato...
REFUTE_LONG_S = 6 * 3600.0  # ...y una prueba (lo que dice su reloj, lo de antes) que mostró otro momento, por este
PAGE_DENIED_S = 24 * 3600.0  # la página rechazó el usuario: no se le vuelve a preguntar por ahí en un día
DENIED_S = 6 * 3600.0  # el grabador rechazó la bajada (401 o 403): no se le baja nada por este rato
# Cuándo se le pide el tramo al grabador, en segundos desde que terminó: al minuto y, si no lo entregó, a los 2, 3, 4,
# 5, 7 y 10 minutos. `VIGIA_NVR_ESPERAS="15"` = un solo pedido a los 15 s (lo de antes del 15 dic).
WAITS = (60.0, 120.0, 180.0, 240.0, 300.0, 420.0, 600.0)
MAX_WAITS = 12
MAX_WAIT_S = 3600.0
REST_AFTER = 5  # alertas seguidas de una cámara sin que el grabador entregue nada en ningún pedido: descansa...
REST_S = 30 * 60.0  # ...este rato (se duplica cada vez que vuelve a pasar, hasta REST_MAX_S)
REST_MAX_S = 6 * 3600.0
WORKERS = 2  # bajadas del grabador a la vez, por proceso (`VIGIA_NVR_HILOS`)
# Las pruebas con lo que dice el reloj del grabador (`PROBES` por consulta) se hacen recién desde esta espera: antes,
# lo recién grabado casi nunca está, y se gastarían sin saber nada (un grabador atrasado no aprendería nunca)
PROBE_FROM_S = 180.0
# Clips esperando su pedido al grabador, por proceso: con más que esto (los grabadores tardan en contestar y los
# pedidos se amontonan) los clips nuevos no se piden: la alerta queda con el de la máquina. Cada uno guarda la
# referencia para comparar (~0,3 MB).
MAX_PENDING = 150


def enabled() -> bool:
    return (os.getenv("VIGIA_COTEJO") or "").strip().lower() not in ("no", "0", "off", "false")


def waits() -> tuple[float, ...]:
    """La escalera de esperas (`VIGIA_NVR_ESPERAS`: segundos separados por coma, en orden; lo que no se entiende, la
    de fábrica)."""
    raw = (os.getenv("VIGIA_NVR_ESPERAS") or "").strip()
    if not raw:
        return WAITS
    try:
        out = sorted({min(MAX_WAIT_S, max(0.0, float(x))) for x in raw.replace(";", ",").split(",") if x.strip()})
    except ValueError:
        return WAITS
    return tuple(out[:MAX_WAITS]) or WAITS


def wait_name(seconds: float) -> str:
    """«15s», «1m», «90s», «10m»: una espera, en corto (para el estado)."""
    s = round(seconds)
    return f"{s // 60}m" if s >= 60 and s % 60 == 0 else f"{s}s"


class Later:
    """Lo que se hace más tarde, en pocos hilos propios: los pedidos al grabador esperan acá (minutos) sin ocupar los
    hilos que arman y suben los clips, y se bajan de a `workers` a la vez (menos transmisiones abiertas en el
    grabador del cliente que antes, cuando cada alerta bajaba la suya enseguida). Los hilos son «daemon»: al cerrar el
    programa no se espera a nadie (la alerta ya tiene el clip de la máquina)."""

    def __init__(self, workers: int = WORKERS, name: str = "grabador"):
        self.workers, self.name = max(1, int(workers)), name
        self._heap: list[tuple[float, int, object]] = []
        self._seq = 0
        self._cond = threading.Condition()
        self._ready: queue.Queue = queue.Queue()
        self._started = False

    def submit(self, delay_s: float, fn) -> None:
        """Corre `fn()` dentro de `delay_s` segundos (o cuando haya un hilo libre)."""
        with self._cond:
            self._seq += 1
            heapq.heappush(self._heap, (time.monotonic() + max(0.0, float(delay_s)), self._seq, fn))
            if not self._started:
                threading.Thread(target=self._clock, name=f"{self.name}-espera", daemon=True).start()
                for i in range(self.workers):
                    threading.Thread(target=self._work, name=f"{self.name}-{i + 1}", daemon=True).start()
                self._started = True  # (si no se pudieron arrancar, el próximo pedido lo vuelve a intentar)
            self._cond.notify()

    def size(self) -> int:
        """Cuántos esperan su hora o un hilo libre."""
        with self._cond:
            return len(self._heap) + self._ready.qsize()

    def full(self) -> bool:
        """¿Hay demasiados esperando? (Los clips nuevos no se le piden al grabador.)"""
        return self.size() >= MAX_PENDING

    def _clock(self) -> None:
        while True:
            with self._cond:
                while not self._heap or self._heap[0][0] > time.monotonic():
                    self._cond.wait(None if not self._heap else max(0.01, self._heap[0][0] - time.monotonic()))
                fn = heapq.heappop(self._heap)[2]
            self._ready.put(fn)

    def _work(self) -> None:
        while True:
            fn = self._ready.get()
            try:
                fn()
            except Exception:  # noqa: BLE001 - un pedido que falla no puede frenar a los demás
                log.exception("Falló un pedido al grabador")


_LATER: Later | None = None


def later() -> Later:
    """La cola de pedidos al grabador de este proceso."""
    global _LATER
    with _LOCK:
        if _LATER is None:
            try:
                n = int(os.getenv("VIGIA_NVR_HILOS") or WORKERS)
            except ValueError:
                n = WORKERS
            _LATER = Later(min(8, max(1, n)))
        return _LATER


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


class PageDenied(Exception):
    """La página del grabador rechazó el usuario o la clave (401) o no lo deja leer la hora (403). No se insiste:
    cada pedido rechazado puede contar como un intento de entrar con la clave mal."""


def device_clock(cam, timeout: float = 4.0) -> tuple[datetime, float | None] | None:
    """La hora que marca el grabador según su página (`parse_page_time`), con el usuario y la clave de la cámara (los
    mismos con los que la máquina ya lee su video). None si no hay puerto web, no contesta o no se entiende. Si la
    página rechaza el usuario, `PageDenied` (y no se prueba la otra dirección: sería otro intento rechazado)."""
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
        if r.status_code in (401, 403):
            raise PageDenied(str(r.status_code))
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
    sure: bool = False  # con ese corrimiento ya coincidió algún clip (si no, está «a prueba» o es el de fábrica)
    base: float = 0.0  # el último corrimiento con el que coincidió un clip: a lo que se vuelve si lo «a prueba» falla
    good: int = 0  # clips seguidos que coincidieron
    bad: int = 0  # clips seguidos que no coincidieron
    pauses: int = 0
    off_until: float = 0.0
    hints: list[float] = field(default_factory=list)  # lo que dijo su reloj la última vez (la más probable primero)
    hint_at: float = -1e12
    probes: int = 0  # pedidos con la hora de su reloj que quedan para esta consulta (cuando el de siempre no llega)
    back_at: float = -1e12  # cuándo se volvió a probar lo anterior (o sin correr) por última vez
    refuted: dict = field(default_factory=dict)  # corrimiento que entregó otro momento → hasta cuándo no se prueba
    page_off_until: float = 0.0  # la página rechazó el usuario: hasta cuándo no se le pregunta por ahí
    note: str = ""  # para el estado de la cámara: «ok», «corregido», «a_prueba», «no_coincide», «pausa», «sin_permiso»
    # para afinar los umbrales con datos de verdad (van en el estado de la cámara): el parecido del último clip
    # comparado y cuántos coincidieron, no coincidieron y no se pudieron comparar desde que arrancó el proceso
    last_score: float | None = None
    n_ok: int = 0
    n_bad: int = 0
    n_unknown: int = 0
    n_missing: int = 0  # pedidos que el grabador no entregó (no hubo qué comparar)
    misses: dict = field(default_factory=dict)  # por qué no los entregó: motivo → cuántas veces
    # a qué espera entrega (para elegir la escalera con datos de verdad): espera en segundos → [pedidos, entregados];
    # y de los clips que se le pidieron, cuántos terminaron con su video
    steps: dict = field(default_factory=dict)
    n_clips: int = 0
    n_fluid: int = 0
    n_skipped: int = 0  # clips que no se le pidieron porque había demasiados pedidos esperando
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def allowed(self, now: float | None = None) -> bool:
        """¿Se le baja el clip a este grabador ahora? (No, mientras dura la pausa por clips que no coincidían o porque
        rechazó la bajada.)"""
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

    def deny(self, now: float | None = None) -> None:
        """El grabador rechazó la bajada (401: no acepta el usuario o la clave para la grabación; 403: no tiene
        permiso). Cada pedido así puede contarle como un intento de entrar con la clave mal, y a los pocos bloquea a
        la máquina (27 nov): no se le baja nada por `DENIED_S`."""
        now = time.monotonic() if now is None else now
        with self.lock:
            self.off_until, self.note = max(self.off_until, now + DENIED_S), "sin_permiso"
        log.warning("Grabador %s: rechazó la bajada de la grabación (¿el usuario no tiene permiso de reproducción?); "
                    "por %.0f h no se le baja nada: las alertas llevan el clip de la máquina", self.name,
                    DENIED_S / 3600)

    def page_allowed(self, now: float | None = None) -> bool:
        """¿Se le puede preguntar la hora por la página? (No, por un día, si rechazó el usuario.)"""
        return (time.monotonic() if now is None else now) >= self.page_off_until

    def page_denied(self, now: float | None = None) -> None:
        self.page_off_until = (time.monotonic() if now is None else now) + PAGE_DENIED_S
        log.warning("Grabador %s: su página rechazó el usuario al preguntarle la hora; no se le vuelve a preguntar "
                    "por ahí en %.0f h (queda la hora de su respuesta de video, que no lleva clave)", self.name,
                    PAGE_DENIED_S / 3600)

    def waited(self, wait_s: float, delivered: bool) -> None:
        """Un pedido hecho a `wait_s` segundos de terminado el tramo: ¿el grabador entregó algo?"""
        with self.lock:
            row = self.steps.setdefault(round(wait_s), [0, 0])
            row[0] += 1
            row[1] += 1 if delivered else 0

    def skipped(self) -> None:
        """Un clip que no se le pidió: había demasiados pedidos esperando en este proceso (`MAX_PENDING`)."""
        with self.lock:
            self.n_skipped += 1
            first = self.n_skipped == 1
        if first:
            log.warning("Grabador %s: hay demasiados pedidos de clips esperando (los grabadores tardan en "
                        "contestar); los clips nuevos quedan con el video de la máquina hasta que baje la cola",
                        self.name)

    def clip_result(self, fluid: bool) -> None:
        """Un clip que se le pidió al grabador terminó: con su video (reemplazó al de la máquina) o sin él."""
        with self.lock:
            self.n_clips += 1
            self.n_fluid += 1 if fluid else 0

    def wait_text(self) -> str:
        """Para el estado de la cámara: «fluidos 34/40 · 1m 30/40 · 2m 3/9 · 3m 1/6» (clips que terminaron con el
        video del grabador de los que se le pidieron; y a cada espera, entregados de pedidos; «sin pedir N»: los que
        no se pidieron por tener demasiados pedidos esperando). «» sin pedidos."""
        with self.lock:
            if not self.steps and not self.n_clips and not self.n_skipped:
                return ""
            parts = [f"fluidos {self.n_fluid}/{self.n_clips}"]
            parts += [f"{wait_name(w)} {got}/{n}" for w, (n, got) in sorted(self.steps.items())]
            if self.n_skipped:
                parts.append(f"sin pedir {self.n_skipped}")
        return " · ".join(parts)

    def fail_text(self) -> str:
        """Por qué no entrega, para el estado de la cámara: los motivos que más se repiten («nada ×61 · corto ×20 ·
        453 Not Enough Bandwidth ×9»). «» si no faltó ninguno o no se sabe el motivo."""
        with self.lock:
            top = sorted(self.misses.items(), key=lambda kv: -kv[1])[:TOP_REASONS]
        return " · ".join(f"{k} ×{n}" for k, n in top)

    def clock_s(self) -> float | None:
        """Cuánto dice su reloj que está corrido (la pista más probable de la última consulta), para el estado."""
        hints = self.hints
        return hints[0] if hints else None

    def _refute(self, shift: float, until: float) -> None:
        for k in [k for k, t in self.refuted.items() if abs(k - shift) <= NEAR_S and t < until]:
            del self.refuted[k]
        if not any(abs(k - shift) <= NEAR_S for k in self.refuted):
            self.refuted[shift] = until

    def _refuted(self, shift: float, now: float) -> bool:
        for k in [k for k, t in self.refuted.items() if t <= now]:
            del self.refuted[k]
        return any(abs(k - shift) <= NEAR_S for k in self.refuted)

    def judge(self, shift: float, res, now: float | None = None) -> bool:
        """Lo que dio comparar un clip bajado con el corrimiento `shift`: ¿se usa? Aprende de paso."""
        now = time.monotonic() if now is None else now
        mine = abs(shift - self.shift) <= NEAR_S
        with self.lock:
            if res.ok is None:  # no se pudo comparar: se le cree solo si viene coincidiendo
                self.n_unknown += 1
                return mine and self.good >= TRUST_AFTER
            score = round(float(getattr(res, "score", 0.0) or 0.0), 2)
            if res.ok:
                self.last_score = score
                if mine:  # lo que sobró se va sumando de a poco
                    self.shift = round(self.shift + LEARN * res.lag, 2) if abs(res.lag) >= 0.4 else self.shift
                else:  # otro corrimiento que resultó: desde ahora se pide así
                    was = self.shift
                    self.shift = round(shift + res.lag, 2)
                    if not self.sure and abs(was - self.base) > NEAR_S:
                        self._refute(was, now + REFUTE_LONG_S)  # (lo que estaba a prueba no era)
                    if abs(self.shift) > NEAR_S:
                        log.warning("Grabador %s: su reloj está corrido %+.0f s contra el de la máquina; los clips "
                                    "se piden con esa diferencia", self.name, self.shift)
                    else:
                        log.info("Grabador %s: sus clips vuelven a coincidir sin correr el pedido", self.name)
                self.good, self.bad, self.n_ok = self.good + 1, 0, self.n_ok + 1
                self.sure, self.base = True, self.shift
                if self.good >= TRUST_AFTER:  # (un solo clip que coincide no borra la historia de un grabador que falla)
                    self.pauses = 0
                self.note = "corregido" if abs(self.shift) > NEAR_S else "ok"
                return True
            self.n_bad += 1
            # con ese corrimiento entrega otro momento: no se vuelve a probar por un rato. Si era una prueba (lo que
            # dice su reloj, o lo de antes), por horas: bajarlo de nuevo cada media hora es otra bajada para nada. Si
            # era el pedido de siempre, por poco: pudo ser la comparación, y es a lo que hay que poder volver
            self._refute(shift, now + (REFUTE_S if mine else REFUTE_LONG_S))
            if mine:
                self.last_score = score
                self.good, self.bad = 0, self.bad + 1
                self.note = "no_coincide"
                if self.bad >= PAUSE_AFTER:
                    pause = min(PAUSE_S * (2 ** self.pauses), PAUSE_MAX_S)
                    self.off_until, self.pauses, self.bad, self.note = now + pause, self.pauses + 1, 0, "pausa"
                    log.warning("Grabador %s: sus clips no muestran lo que analizó la máquina (¿el reloj del "
                                "grabador mal puesto?); por %.0f min las alertas llevan el clip de la máquina",
                                self.name, pause / 60)
                    if not self.sure and abs(self.shift - self.base) > NEAR_S:
                        # estaba a prueba con la hora que dijo su reloj y entrega otro momento: se vuelve a lo anterior
                        self._refute(self.shift, now + REFUTE_LONG_S)
                        self.shift = self.base
            return False

    def _clock(self, ask, now: float) -> list[float]:
        """Lo que dice el reloj del grabador (`ask()` le pregunta la hora y devuelve las pistas, `hints_of`): se le
        pregunta como mucho cada `HINT_EVERY_S`; entre consultas vale lo que dijo."""
        if now - self.hint_at >= HINT_EVERY_S:
            self.hint_at, self.probes, before = now, PROBES, self.hints
            try:
                self.hints = list(ask() or [])
            except Exception:  # noqa: BLE001 - preguntar la hora no puede frenar el clip
                self.hints = []
            if self.hints and before and abs(self.hints[0] - before[0]) > NEAR_S:
                self.refuted.clear()  # (le cambiaron la hora: lo que se había descartado era con el reloj de antes)
            if self.hints:
                log.info("Grabador %s: según su reloj puede estar corrido %s s contra la máquina", self.name,
                         " o ".join(f"{h:+.0f}" for h in self.hints))
        return self.hints

    def next_shift(self, tried: list[tuple[float, bool]], ask, now: float | None = None,
                   early: bool = False) -> float | None:
        """Otro corrimiento para probar con este mismo clip, o None (la alerta lleva el clip de la máquina).

        `tried`: lo ya probado con este clip, en orden: (corrimiento, ¿el grabador entregó algo?). El primero es con
        el que se venía pidiendo; lo que entregó y está acá es porque mostró otro momento (`judge` dijo que no).

        - El pedido de siempre **mostró otro momento**: se prueba lo que dice su reloj (cada pista, la más probable
          primero), sin correr si no dice la hora, y lo último que había coincidido. Un grabador que venía
          coincidiendo recién se pone en duda al segundo clip seguido que no coincide (uno solo puede ser la
          comparación). Si con la hora de su reloj **no entrega**, desde ahora se le pide así, a prueba.
        - El pedido de siempre **no llegó** (lo normal: la mayoría de los pedidos de un rato recién grabado no llegan):
          si su reloj dice otra hora, se prueba con esa (`PROBES` veces por consulta); si dice la misma, nada más,
          salvo que lo que se usa esté a prueba (o no se pueda leer el reloj): ahí, cada `HINT_EVERY_S`, se vuelve a
          probar lo anterior (sin correr, si lo de ahora ya había coincidido: capaz que le arreglaron el reloj).
          Con `early` (el pedido salió a poco de terminado el tramo: todavía casi nunca lo tiene) no se prueba nada:
          se guarda para los pedidos de más tarde."""
        now = time.monotonic() if now is None else now
        first, wrong = tried[0]
        last, delivered = tried[-1]
        with self.lock:
            hints = self._clock(ask, now)

            def free(x: float) -> bool:
                return all(abs(x - t) > NEAR_S for t, _d in tried) and not self._refuted(x, now)

            if wrong:
                if len(tried) > 1 and not delivered:
                    # lo otro que se probó no llegó. Si era lo que dice su reloj (la cuenta más probable, no la otra:
                    # esa es una adivinanza de la zona horaria): desde ahora se le pide así, a prueba
                    if hints and abs(last - hints[0]) <= NEAR_S and abs(last - self.shift) > NEAR_S:
                        self.shift, self.sure, self.good, self.bad = last, False, 0, 0
                        if not (self.note == "sin_permiso" and self.off_until > now):  # (no borra un rechazo
                            self.off_until, self.note = 0.0, "a_prueba"            # de la bajada de otro hilo)
                        log.warning("Grabador %s: con el pedido de siempre mostró otro momento y su reloj dice que "
                                    "está corrido %+.0f s: los clips se le piden con esa diferencia, a prueba hasta "
                                    "que uno coincida", self.name, last)
                    return None
                if self.sure and self.bad < 2 and self.note != "pausa":
                    return None  # (venía coincidiendo: un solo clip que no coincide puede ser la comparación)
                for cand in [*hints, *([] if hints else [0.0]), self.base]:
                    if free(cand):
                        return cand
                return None
            if len(tried) > 1 or early:
                return None  # (una sola prueba de más por clip cuando el grabador no entrega, y no tan temprano)
            other, agrees = None, False  # ¿qué dice su reloj? (una cuenta que ya mostró otro momento no vale)
            for h in hints:
                if abs(h - first) <= AGREE_S:
                    agrees = True
                    break
                if not self._refuted(h, now):
                    other = h
                    break
            if other is not None:  # dice otra hora que la del pedido: ¿atrasado? ¿le arreglaron el reloj?
                if free(other) and self.probes > 0:
                    self.probes -= 1
                    log.info("Grabador %s: no entregó el tramo y su reloj dice %+.0f s contra la máquina; se prueba "
                             "pidiéndolo con esa diferencia", self.name, other)
                    return other
                return None
            if agrees and self.sure:
                return None  # (su reloj dice lo mismo que lo aprendido: que no entregue es lo de siempre)
            back = 0.0 if self.sure else self.base
            if free(back) and now - self.back_at >= HINT_EVERY_S:
                self.back_at = now
                return back
        return None


_RECORDERS: dict[tuple[str, int], Recorder] = {}


def recorder_of(cam) -> Recorder:
    """El grabador de una cámara (dirección y puerto del video): las cámaras del mismo grabador comparten lo aprendido."""
    key = (str(getattr(cam, "host", "") or "").lower(), int(getattr(cam, "rtsp_port", 0) or 0))
    with _LOCK:
        rec = _RECORDERS.get(key)
        if rec is None:
            rec = _RECORDERS[key] = Recorder(name=f"{key[0]}:{key[1]}")
        return rec


MAX_HINTS = 3  # como mucho tantos corrimientos para probar por consulta (cada uno es otra bajada)


def hints_of(cam, now_utc: datetime | None = None, rec: Recorder | None = None) -> list[float]:
    """Le pregunta la hora al grabador de `cam` y la pasa a pistas de cuánto está corrido, la más probable primero. Si
    su página contesta, alcanza (es lo que marca su reloj, dicho por él, con su zona); si no (sin puerto web, o el
    usuario no puede leerla), la cabecera de su respuesta RTSP, que no dice si es hora local o universal: las dos
    cuentas, la más chica primero. Sin repetir (dos a menos de `NEAR_S` son la misma). `rec`: el grabador, para no
    volver a preguntarle por la página si rechazó el usuario (`PageDenied`)."""
    fixed = now_utc is not None
    now_utc = now_utc or datetime.now(timezone.utc)
    off = now_utc.astimezone(cam.tz).utcoffset()
    tz = off.total_seconds() if off is not None else 0.0
    page = None
    if rec is None or rec.page_allowed():
        try:
            page = device_clock(cam)
        except PageDenied:
            if rec is not None:
                rec.page_denied()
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
