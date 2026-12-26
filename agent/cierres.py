"""Cierres inesperados de la app de escritorio: que se sepa dónde se cae sin ir a la PC (24 dic: a un revisor la app
«lo sacaba del programa» y acá no se pudo reproducir).

- Mientras la app corre deja una marca (`en-marcha.json`) con lo último que hacía (`note`: pestaña, alerta, clip, IA,
  memoria). Si cierra bien, la borra. Si al abrir la marca sigue ahí, la vez anterior no cerró bien: se cayó, la cerró
  Windows por no responder o se apagó la PC.
- Lo que escribe faulthandler cuando una librería tira abajo el programa queda en `cierres-inesperados.txt`.

Al volver a abrir (con la sesión del usuario), `send` manda al servidor lo que no se mandó todavía: solo texto (de dónde
venía el programa, lo último que hacía y el final de su registro). Nunca molesta al usuario: si algo falla, se calla."""
from __future__ import annotations

import atexit
import json
import logging
import os
import platform
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("vigia.cierres")

CRASH_FILE = "cierres-inesperados.txt"  # lo que escribe faulthandler si el programa se cae sin aviso
RUN_FILE = "en-marcha.json"  # existe mientras la app corre; si quedó, la vez anterior no cerró bien
SENT_FILE = "cierres-enviados.txt"  # hasta dónde de CRASH_FILE ya se mandó
START_MARK = "--- arranque"  # el renglón que deja cada arranque en CRASH_FILE
MAX_REPORTS = 5  # como mucho, por cada vez que se abre
MAX_TEXT = 14_000  # letras de cada informe (el servidor acepta 20.000)
LOG_TAIL_LINES = 90
BEAT_S = 20.0  # cada cuánto se pone al día la marca aunque no pase nada (la memoria que usa)

_lock = threading.Lock()
_state: dict[str, Any] = {"dir": None, "fields": {}, "previous": None, "log_tail": "", "crash_upto": 0,
                          "version": "", "started": ""}


# ------------------------------------------------------------------ la PC y la memoria
def process_mb() -> float | None:
    """Memoria que usa este programa, en MB (None si no se pudo saber)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = Counters()
            c.cb = ctypes.sizeof(Counters)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.GetCurrentProcess.argtypes = []
            fn = k32.K32GetProcessMemoryInfo
            fn.restype = wintypes.BOOL
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            if fn(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return round(c.PagefileUsage / 1e6, 1)
            return None
        if sys.platform == "darwin":
            import resource
            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return round(int(line.split()[1]) / 1024, 1)
    except Exception:  # noqa: BLE001 - es solo un dato para el informe
        pass
    return None


def total_ram_gb() -> float | None:
    """Memoria de la PC, en GB (None si no se pudo saber)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Status(ctypes.Structure):
                _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = Status()
            st.dwLength = ctypes.sizeof(Status)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            fn = k32.GlobalMemoryStatusEx
            fn.restype = wintypes.BOOL
            fn.argtypes = [ctypes.POINTER(Status)]
            return round(st.ullTotalPhys / 1e9, 1) if fn(ctypes.byref(st)) else None
        pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        return round(pages * size / 1e9, 1)
    except Exception:  # noqa: BLE001
        return None


def machine() -> str:
    """La PC en pocas palabras (para saber en cuáles se cae)."""
    try:
        plat = platform.platform()
    except Exception:  # noqa: BLE001
        plat = sys.platform
    ram = total_ram_gb()
    return f"{plat} · {os.cpu_count() or '?'} núcleos" + (f" · {ram:g} GB" if ram else "")


# ------------------------------------------------------------------ la marca de «está corriendo»
def _write() -> None:
    folder: Path | None = _state["dir"]
    if folder is None:
        return
    data = {"pid": os.getpid(), "version": _state["version"], "started": _state["started"],
            "at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "mem_mb": process_mb(),
            "threads": threading.active_count(), **_state["fields"]}
    try:
        (folder / RUN_FILE).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def note(**fields: Any) -> None:
    """Lo último que hace la app (queda en la marca enseguida: si se cae en el paso siguiente, ya está escrito).
    Un valor None borra ese dato. Sin `begin` (las máquinas, las pruebas) no hace nada."""
    if _state["dir"] is None:
        return
    with _lock:
        for k, v in fields.items():
            if v is None:
                _state["fields"].pop(k, None)
            else:
                _state["fields"][k] = v if isinstance(v, (int, float, bool)) else str(v)[:160]
        _write()


ROUTINE = re.compile(r' httpx: HTTP Request: \S+ \S+ "HTTP/[\d.]+ 2\d\d')  # pedidos que anduvieron: no dicen nada
LINK_QUERY = re.compile(r"""(https?://[^\s"'?]+)\?[^\s"']+""")  # lo que sigue al «?» de un link (firmas que vencen)


def _tail(path: Path, lines: int) -> str:
    """El final del registro: sin los pedidos de rutina que anduvieron (taparían lo que importa) y sin lo que sigue
    al «?» de los links."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 150_000))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    kept = [LINK_QUERY.sub(r"\1?…", ln) for ln in text.splitlines() if not ROUTINE.search(ln)]
    return "\n".join(kept[-lines:])


def begin(data_dir: Path, version: str, crash_upto: int | None = None, beat: bool = True) -> dict | None:
    """Al abrir la app (ya con el candado de «una sola por PC»): recuerda lo que dejó la vez anterior si no cerró
    bien (lo devuelve; None si cerró bien), deja la marca de esta vez y la borra al cerrar bien. `crash_upto`: cuánto
    medía `cierres-inesperados.txt` antes del renglón de este arranque (lo de antes es de las veces anteriores)."""
    data_dir = Path(data_dir)
    previous = None
    run = data_dir / RUN_FILE
    try:
        if run.exists():
            raw = run.read_text(encoding="utf-8", errors="replace")
            try:
                previous = json.loads(raw)
                if not isinstance(previous, dict):
                    previous = {"raw": str(previous)[:300]}
            except ValueError:
                previous = {"raw": raw[:300]}
    except OSError:
        previous = None
    crash = data_dir / CRASH_FILE
    if crash_upto is None:
        try:
            crash_upto = crash.stat().st_size
        except OSError:
            crash_upto = 0
    with _lock:
        _state.update(dir=data_dir, fields={}, previous=previous, version=version, crash_upto=int(crash_upto),
                      started=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                      log_tail=_tail(data_dir / "vigia.log", LOG_TAIL_LINES) if previous is not None else "")
        _write()
    atexit.register(clean_exit)
    if beat:
        threading.Thread(target=_beat, name="cierres", daemon=True).start()
    if previous is not None:
        log.warning("La vez anterior el programa no cerró bien (lo último: %s)", doing_text(previous))
    return previous


def _beat() -> None:
    while _state["dir"] is not None:
        time.sleep(BEAT_S)
        with _lock:
            if _state["dir"] is not None:
                _write()


def clean_exit() -> None:
    """El programa cierra bien: sin marca (la próxima vez no hay nada que informar)."""
    with _lock:
        folder: Path | None = _state["dir"]
        _state["dir"] = None
    if folder is not None:
        try:
            (folder / RUN_FILE).unlink(missing_ok=True)
        except OSError:
            pass


# ------------------------------------------------------------------ los informes
def doing_text(mark: dict | None) -> str:
    """Lo último que hacía, en un renglón."""
    if not mark:
        return ""
    skip = ("pid", "version", "started")
    return " · ".join(f"{k}: {v}" for k, v in mark.items() if k not in skip and v not in (None, ""))[:380]


def crash_blocks(text: str) -> list[tuple[str, str]]:
    """Los arranques de `cierres-inesperados.txt` que dejaron algo escrito: (renglón del arranque, lo escrito)."""
    out: list[tuple[str, str]] = []
    head, body = "", []
    for line in text.splitlines():
        if line.startswith(START_MARK):
            if "".join(body).strip():
                out.append((head, "\n".join(body).strip()))
            head, body = line.strip(), []
        else:
            body.append(line)
    if "".join(body).strip():
        out.append((head, "\n".join(body).strip()))
    return out


def _sent_upto(data_dir: Path, size: int) -> int:
    try:
        n = int((data_dir / SENT_FILE).read_text(encoding="ascii").strip() or 0)
    except (OSError, ValueError):
        return 0
    return n if 0 <= n <= size else 0  # (si el archivo se borró o se achicó: de nuevo desde el principio)


def reports() -> list[dict]:
    """Lo que hay para informar de las veces anteriores (lo más nuevo al final; a lo sumo MAX_REPORTS)."""
    data_dir: Path | None = _state["dir"]
    if data_dir is None:
        return []
    out: list[dict] = []
    upto = int(_state["crash_upto"])
    try:
        with open(data_dir / CRASH_FILE, "rb") as f:
            f.seek(_sent_upto(data_dir, upto))
            text = f.read(max(0, upto - f.tell())).decode("utf-8", "replace")
    except OSError:
        text = ""
    where = machine()
    for head, body in crash_blocks(text)[-MAX_REPORTS:]:
        version = head.split("versión", 1)[1].strip(" )") if "versión" in head else ""
        when = head[len(START_MARK):].split("(")[0].strip() if head else ""
        out.append({"kind": "caida", "version": version[:20], "platform": where[:80], "happened": when[:40],
                    "doing": "", "text": body[:MAX_TEXT]})
    prev = _state["previous"]
    if prev is not None:
        text = "\n".join([f"No cerró bien. Arrancó: {prev.get('started', '?')} · lo último que se sabe: "
                          f"{prev.get('at', '?')}", doing_text(prev), "", "Final del registro:", _state["log_tail"]])
        out.append({"kind": "cierre", "version": str(prev.get("version") or "")[:20], "platform": where[:80],
                    "happened": str(prev.get("at") or "")[:40], "doing": doing_text(prev), "text": text[-MAX_TEXT:]})
    return out[-MAX_REPORTS:]


def send(post: Callable[[str, dict], Any]) -> int:
    """Manda lo pendiente (`post(camino, cuerpo)`: la API con la sesión del usuario). Devuelve cuántos mandó. Si el
    servidor no contesta, queda para la próxima vez que se abra; lo que el servidor rechaza no se reintenta."""
    data_dir: Path | None = _state["dir"]
    if data_dir is None:
        return 0
    sent = 0
    try:
        for rep in reports():
            try:
                post("/api/app/crash", rep)
                sent += 1
            except Exception as exc:  # noqa: BLE001
                if getattr(exc, "status", 0) in (400, 413, 422, 429):
                    continue  # (ese informe no va a entrar nunca: no trabar los demás)
                log.debug("No se pudo informar el cierre anterior (queda para la próxima): %s", exc)
                return sent
        (data_dir / SENT_FILE).write_text(str(int(_state["crash_upto"])), encoding="ascii")
        with _lock:
            _state["previous"] = None
    except Exception as exc:  # noqa: BLE001 - informar nunca rompe la app
        log.debug("No se pudo informar el cierre anterior: %s", exc)
    return sent
