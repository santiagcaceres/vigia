"""Avisos del sistema: si una máquina de análisis deja de andar o se caen cámaras, avisar por Telegram o mail sin que
nadie tenga la app abierta (5 dic 2026: la máquina de AWS quedó 40 horas sin analizar y nadie se enteró).

Lo corre el servidor cada 5 minutos (`/api/cron/vigilante`, Vercel Cron). Este archivo es Python puro (lo prueban
tests/test_vigilante.py sin base ni red): `problems` dice qué está mal ahora y `step` decide qué mensajes mandar,
recordando en `app_settings` desde cuándo pasa cada cosa y cuándo se avisó:

- se avisa cuando un problema dura su tiempo de gracia (una reconexión o la actualización de la noche no avisan);
- mientras siga, se recuerda cada tanto (4 horas; un cliente caído, una vez por día);
- cuando se arregla, «✔ volvió» (solo si se había avisado).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

TZ = ZoneInfo("America/Montevideo")
FAILING = {"sin_conexion", "reconectando", "error", "detenida", "conectando"}
STALE_FRAME_S = 120  # «en línea» sin cuadros nuevos hace 2 minutos (como la app, agent/inicio.py)
MACHINE_FORGET = timedelta(days=3)  # una máquina sin noticias hace más que esto ya no se reclama (la borra el cron)
WIDE_MIN, WIDE_SHARE = 5, 0.3  # «se cayeron muchas cámaras»: 5 o más y el 30 % de las que se analizan

# (gracia, cada cuánto se recuerda)
MACHINE = (timedelta(minutes=5), timedelta(hours=4))
PROCESS = (timedelta(minutes=15), timedelta(hours=4))
UNANALYZED = (timedelta(minutes=5), timedelta(hours=4))
WIDE = (timedelta(minutes=15), timedelta(hours=4))
CLIENT = (timedelta(minutes=30), timedelta(hours=24))


@dataclass
class Cam:
    id: int
    name: str
    client_id: int
    client_name: str
    should_run: bool  # se analiza en las máquinas y ahora toca mirarla (local abierto, o 24 h)
    agent_id: int | None
    agent_online: bool
    state: str | None = None  # lo que informó su máquina
    state_age_s: float | None = None
    frame_age_s: float | None = None


@dataclass
class Proc:
    id: int
    name: str
    machine: str  # instancia (varios procesos = una máquina)
    online: bool
    last_seen: datetime | None
    draining: bool = False
    leaving: bool = False


@dataclass
class Problem:
    text: str
    since: datetime
    grace: timedelta
    remind: timedelta
    short: str = ""  # para «volvió»


@dataclass
class Notice:
    lines: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.lines)

    def text(self) -> str:
        return "Analítica Crítica · aviso del sistema\n\n" + "\n\n".join(self.lines)


def when(t: datetime) -> str:
    """«hoy 03:46», «ayer 03:46» o «5/12 03:46», hora de Uruguay (t en UTC sin zona)."""
    local = t.replace(tzinfo=ZoneInfo("UTC")).astimezone(TZ)
    today = datetime.now(TZ).date()
    day = ("hoy" if local.date() == today else "ayer" if local.date() == today - timedelta(days=1)
           else f"{local.day}/{local.month}")
    return f"{day} {local:%H:%M}"


def ago(d: timedelta) -> str:
    m = int(d.total_seconds() // 60)
    if m < 60:
        return f"{max(m, 1)} min"
    h, m = divmod(m, 60)
    if h < 48:
        return f"{h} h" + (f" {m} min" if m and h < 6 else "")
    return f"{h // 24} días"


def _by_client(cams: list[Cam]) -> str:
    count: dict[str, int] = {}
    for c in cams:
        count[c.client_name] = count.get(c.client_name, 0) + 1
    parts = [f"{name} ({n})" for name, n in sorted(count.items(), key=lambda x: (-x[1], x[0]))]
    return ", ".join(parts[:8]) + (f" y {len(parts) - 8} clientes más" if len(parts) > 8 else "")


def failing(c: Cam) -> bool:
    if c.state in FAILING:
        return True
    return c.state == "en_linea" and c.frame_age_s is not None and c.frame_age_s >= STALE_FRAME_S


def problems(cams: list[Cam], procs: list[Proc], now: datetime) -> dict[str, Problem]:
    out: dict[str, Problem] = {}
    # máquinas (sus procesos juntos): ninguna parte responde
    machines: dict[str, list[Proc]] = {}
    for p in procs:
        machines.setdefault(p.machine, []).append(p)
    up_machines = set()
    for key, ps in machines.items():
        if any(p.online for p in ps):
            up_machines.add(key)
            # una parte que no responde con las otras andando (sus cámaras pasan a las otras partes)
            for p in ps:
                if not p.online and not p.draining and p.last_seen and now - p.last_seen < MACHINE_FORGET:
                    out[f"proceso:{p.id}"] = Problem(
                        f"⚠ La parte «{p.name}» no responde desde {when(p.last_seen)} (las otras partes de la máquina "
                        "andan y se reparten sus cámaras).", p.last_seen, *PROCESS, short=f"la parte «{p.name}»")
            continue
        seen = [p.last_seen for p in ps if p.last_seen]
        last = max(seen) if seen else None
        if last is None or now - last >= MACHINE_FORGET:
            continue
        if all(p.draining or p.leaving for p in ps):
            continue  # la apagó el encendedor (o la nube avisó que la reclama): no es una falla
        out[f"maquina:{key}"] = Problem(
            f"🔴 La máquina de análisis «{key}» no se comunica con el servidor desde {when(last)}. Sus cámaras no se "
            "analizan si no hay otra máquina.", last, *MACHINE, short=f"la máquina «{key}»")
    run = [c for c in cams if c.should_run]
    lost = [c for c in run if c.agent_id is None or not c.agent_online]
    if lost:
        out["sin_analizar"] = Problem(
            f"🔴 {len(lost)} cámara{'s' if len(lost) != 1 else ''} con el local abierto no se "
            f"{'están' if len(lost) != 1 else 'está'} analizando (ninguna máquina de análisis las tiene o su máquina "
            f"no responde): {_by_client(lost)}. No salen alertas ni métricas.", now, *UNANALYZED,
            short="el análisis de las cámaras")
    live = [c for c in run if c.agent_id is not None and c.agent_online]
    down = [c for c in live if failing(c)]

    def since_of(group: list[Cam]) -> datetime:
        ages = [c.state_age_s for c in group if c.state_age_s is not None]
        return now - timedelta(seconds=min(ages)) if ages else now

    if live and len(down) >= WIDE_MIN and len(down) >= WIDE_SHARE * len(live):
        out["camaras_caidas"] = Problem(
            f"🟠 {len(down)} de {len(live)} cámaras que se analizan no se ven (sin conexión): {_by_client(down)}. "
            "Si son de muchos clientes a la vez, suele ser la red de la máquina de análisis.", since_of(down), *WIDE,
            short="las cámaras caídas")
    elif not lost:  # (con todo caído no se avisa cliente por cliente)
        clients: dict[int, list[Cam]] = {}
        for c in live:
            clients.setdefault(c.client_id, []).append(c)
        for cid, group in clients.items():
            bad = [c for c in group if failing(c)]
            if bad and len(bad) == len(group):
                n, name = len(group), group[0].client_name
                what = "su cámara no se ve" if n == 1 else f"ninguna de sus {n} cámaras se ve"
                out[f"cliente:{cid}"] = Problem(
                    f"🟠 «{name}»: {what} (sin conexión con el grabador). Puede ser internet del local, el grabador "
                    "apagado o un cambio en el router.", since_of(bad), *CLIENT, short=f"las cámaras de «{name}»")
    return out


def step(state: dict, found: dict[str, Problem], now: datetime) -> tuple[dict, Notice]:
    """Lo que hay que avisar ahora y el estado nuevo. `state` = {clave: {since, sent, short}} (ISO, UTC sin zona)."""
    out: dict = {}
    notice = Notice()
    for key, p in found.items():
        prev = state.get(key) or {}
        before = _dt(prev.get("since"))
        since = before if before is not None and before < p.since else p.since  # desde cuándo pasa (lo más viejo)
        sent = _dt(prev.get("sent"))
        rec = {"since": since.isoformat(), "sent": prev.get("sent"), "short": p.short or key}
        if sent is None and now - since >= p.grace:
            notice.lines.append(p.text)
            rec["sent"] = now.isoformat()
        elif sent is not None and now - sent >= p.remind:
            notice.lines.append(f"Sigue pasando (hace {ago(now - since)}): " + p.text)
            rec["sent"] = now.isoformat()
        out[key] = rec
    for key, prev in state.items():
        if key in found or key.startswith("_"):
            continue
        if prev.get("sent"):
            since = _dt(prev.get("since"))
            took = f" (estuvo mal {ago(now - since)})" if since else ""
            notice.lines.append(f"✔ Volvió a andar {prev.get('short') or key}{took}.")
    for key in state:
        if key.startswith("_"):
            out[key] = state[key]
    return out, notice


def channels_key(telegram: list[str], emails: list[str]) -> str:
    return hashlib.sha256(("|".join(sorted(telegram)) + "#" + "|".join(sorted(emails))).encode()).hexdigest()[:16]


HELLO = ("✔ Avisos del sistema conectados. Te escribo por acá si una máquina de análisis deja de andar, si cámaras con "
         "el local abierto se quedan sin analizar, si se caen muchas cámaras a la vez o todas las de un cliente, y "
         "cuando vuelven.")


def _dt(v) -> datetime | None:
    if not v:
        return None
    try:
        return datetime.fromisoformat(v)
    except (TypeError, ValueError):
        return None
