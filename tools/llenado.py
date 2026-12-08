"""Prueba de llenado: cuántas cámaras entran DE VERDAD en esta máquina y qué se llena primero, el procesador o la placa
(30 nov: el dueño, con la g4dn.2xlarge aprobada: «quiero que pruebes realmente cuántas cámaras nos entran, cuánto
consume de placa y de procesador, cuando uno llegue a su máximo cuánto le falta al otro»).

Corre EN LA MÁQUINA, con el mismo programa que analiza las cámaras de los clientes (el `CameraWorker` de siempre: el
video por la placa, el detector y la postura con TensorRT, los gestos, las reglas, los clips con NVENC), pero contra
cámaras **simuladas** en la misma máquina, y las va sumando de a tandas hasta que el análisis deja de dar abasto:

- **Las cámaras:** un servidor RTSP local (mediamtx, se baja una vez de GitHub y se comprueba su huella) con un ffmpeg
  por cámara que manda en bucle, a la velocidad real (`-re`, sin recomprimir), un video armado acá con personas que
  caminan (recortes de las fotos de prueba de Ultralytics). La mezcla de videos es la de producción el 30 nov: H.265
  960x576 a 12 cuadros/s, H.265 960x1088 a 15 («1080p lite») y H.264 640x480 a 25. Cada una arranca en otro segundo
  del video (así no llegan todas al mismo tiempo: los lotes de la placa serían más grandes que en la realidad).
- **La escena:** «tipica» (gente el 60 % del tiempo y la imagen quieta el resto, como las cámaras de producción a media
  mañana) o «peor» (2-3 personas grandes a la vista todo el tiempo, en todas las cámaras).
- **Alertas y clips:** un 3 % de las cámaras tiene una zona restringida por donde pasa una persona (2-4 alertas
  por minuto cada una; en producción el 30 nov eran ~6 por hora por cámara) y bajan el clip «del grabador» (un video 1080p a 25 cuadros/s servido por el mismo mediamtx, como la
  grabación de un grabador): el trabajo de los clips que hoy más procesador gasta.
- **El análisis:** `--procesos` procesos (como las partes `vigia-maquina@N`), cada uno con su parte de las cámaras, el
  mismo detector y postura compartidos que en producción. No hablan con el servidor: las alertas y los clips quedan en
  una carpeta temporal y se borran solos. No toca las cámaras de los clientes ni la base.

En cada tanda espera `--calentar` segundos y mide `--medir`: cuadros por segundo analizados de cada cámara simulada,
lo que se saltea por no dar abasto, el procesador de toda la máquina (y cuánto es de producción, de la prueba y de las
cámaras simuladas), la espera por procesador (`/proc/pressure/cpu`), la placa (uso, decodificador, compresor y
memoria), la memoria y la red. Cuando las cámaras simuladas dejan de dar abasto dice cuántas entraron, qué se llenó y
cuánto le faltaba al otro. Antes, una prueba corta de los clips del grabador: cuánto procesador gasta cada forma de
pasarlos a H.264 (`VIGIA_CLIPS_ESCALA`).

Si hay cámaras de producción andando en la misma máquina, la prueba corre con prioridad baja (`nice`): las de los
clientes van primero y las que se quedan sin procesador son las simuladas (así la prueba no las perjudica y mide lo
que sobra). La placa de video no tiene prioridades: por eso, si alguna cámara de los clientes escribe en su registro
que saltea cuadros («la máquina no da abasto»), la rampa se corta en esa misma tanda (`ProdWatch`). Para medir la máquina entera, parar antes el análisis (`sudo systemctl stop 'vigia-maquina@*'`) y volver a
prenderlo al terminar (`sudo systemctl start 'vigia-maquina@*'`): mientras tanto esas cámaras no se analizan.

    curl -fsSL https://raw.githubusercontent.com/santiagcaceres/vigia/main/tools/llenado.py -o /tmp/llenado.py
    sudo -u vigia -H bash -c 'cd /opt/vigia && nohup .venv/bin/python /tmp/llenado.py > /var/tmp/llenado.log 2>&1 &'
    tail -f /var/tmp/llenado.log      # (Ctrl+C deja de mirar; la prueba sigue sola y al final escribe el resultado)

El resultado queda en /var/tmp/vigia-llenado/resultado.txt (y .json). No imprime claves ni datos de clientes.
`--escena peor`, `--procesos 8`, `--paso 10`, `--max 200`, `--lote-ms 20`, `--clips-escala placa`, `--sin-clips` (sin
la prueba corta de clips), `--video si|proceso|no`. Para cortarla antes: `pkill -f llenado.py` (limpia sola)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import resource
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

WORK = Path(os.getenv("VIGIA_LLENADO_DIR") or "/var/tmp/vigia-llenado")
MTX_VERSION = "v1.9.3"
MTX_SHA256 = {"amd64": "0b885dbfa4ef9c14cd00191c57d90d804255ff50403a28b85ceee7988c535b60"}
PHOTOS = ("https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg",
          "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/zidane.jpg")
LOOP_S = 60  # largo del video de cada cámara (se manda en bucle)
# los videos de las cámaras (como los de producción el 30 nov) y el «del grabador» para los clips
PROFILES = {
    "576": {"w": 960, "h": 576, "fps": 12, "codec": "hevc", "kbps": 600, "sar": 1},
    "1088": {"w": 960, "h": 1088, "fps": 15, "codec": "hevc", "kbps": 1400, "sar": 2},
    "480": {"w": 640, "h": 480, "fps": 25, "codec": "h264", "kbps": 900, "sar": 1},
    "grabador": {"w": 1920, "h": 1080, "fps": 25, "codec": "hevc", "kbps": 3000, "sar": 1},
}
DEFAULT_MIX = "576:60,1088:25,480:15"
CAM_ID0 = 900000  # (ids que no existen en producción)
SETTINGS = {"clip_pre_seconds": 10, "clip_post_seconds": 6, "clip_max_seconds": 16}  # (como manda el servidor)
# lo que se saca del entorno de producción para la prueba (propio de cada parte, o del servidor)
ENV_SKIP = {"VIGIA_PROCESO", "VIGIA_AGENT_DATA", "VIGIA_SERVER", "VIGIA_POOL_KEY", "VIGIA_CAPACIDAD", "VIGIA_FIJA",
            "VIGIA_PY_ENTRENAR", "VIGIA_AGENT_TOKEN", "VIGIA_SESSION"}


def say(*a) -> None:
    print(*a, flush=True)
    try:
        with open(WORK / "resultado.txt", "a", encoding="utf-8") as f:
            print(*a, file=f)
    except OSError:
        pass


def repo_dir() -> Path:
    """Dónde está el programa (para importar agent y core): la carpeta actual si lo tiene, si no /opt/vigia."""
    for d in (Path.cwd(), Path(os.getenv("VIGIA_DIR") or "/opt/vigia"), Path(__file__).resolve().parent.parent):
        if (d / "agent" / "worker.py").exists():
            return d
    raise SystemExit("No encuentro el programa (agent/worker.py): correr desde /opt/vigia")


# ------------------------------------------------------------------------------------------- lo que se prepara una vez

def fetch(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:  # (URLs fijas de GitHub)
        shutil.copyfileobj(r, f)
    tmp.replace(dst)
    return dst


def mediamtx() -> Path:
    """El servidor RTSP de las cámaras simuladas (se baja una vez y se comprueba la huella)."""
    exe = WORK / "mediamtx"
    if exe.exists():
        return exe
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(platform.machine(), platform.machine())
    if arch not in MTX_SHA256:
        raise SystemExit(f"No tengo la huella de mediamtx para {arch}: dejar el programa en {exe} a mano")
    say(f"Bajando mediamtx {MTX_VERSION} (una sola vez, ~15 MB)…")
    tgz = fetch(f"https://github.com/bluenviron/mediamtx/releases/download/{MTX_VERSION}/"
                f"mediamtx_{MTX_VERSION}_linux_{arch}.tar.gz", WORK / "mediamtx.tar.gz")
    digest = hashlib.sha256(tgz.read_bytes()).hexdigest()
    if digest != MTX_SHA256[arch]:
        tgz.unlink(missing_ok=True)
        raise SystemExit(f"mediamtx bajado con otra huella ({digest}): no lo uso")
    with tarfile.open(tgz) as t:
        member = t.getmember("mediamtx")
        member.name = "mediamtx"
        t.extract(member, WORK, filter="data")
    exe.chmod(0o755)
    return exe


def person_cutouts(root: Path) -> list:
    """Recortes de personas de las fotos de prueba de Ultralytics (bus.jpg y zidane.jpg), con el detector de verdad (en
    el procesador): así son personas que el detector reconoce."""
    import cv2

    sys.path.insert(0, str(root))
    from core.detectors import OnnxSession, OnnxYoloDetector

    sess = OnnxSession(root / "models" / "personas.onnx", threads=2, max_batch=1)
    det = OnnxYoloDetector(session=sess)
    out = []
    for url in PHOTOS:
        img = cv2.imread(str(fetch(url, WORK / Path(url).name)))
        if img is None:
            continue
        H, W = img.shape[:2]
        for d in det.detect(img):
            x1, y1, x2, y2 = (int(v) for v in d.bbox)
            if (y2 - y1) < 0.35 * H or (x2 - x1) < 20:
                continue
            m = int(0.04 * (y2 - y1))
            crop = img[max(0, y1 - m):min(H, y2 + m), max(0, x1 - m):min(W, x2 + m)].copy()
            out.append(crop)
    if not out:
        raise SystemExit("El detector no encontró personas en las fotos de prueba (¿se bajaron bien?)")
    return out


def compose(people: list, w: int, h: int, scene: str, t: float, bg):
    """Un cuadro de la escena a los `t` segundos: el fondo quieto y 3 personas que caminan de lado a lado (la primera
    llega hasta la derecha, donde está la zona restringida de las cámaras con alertas)."""
    import cv2
    import numpy as np

    img = bg.copy()
    phase = t % LOOP_S
    if scene == "tipica" and phase >= 0.6 * LOOP_S:
        return img  # (sin nadie: la imagen quieta)
    for k in range(3):
        p = people[k % len(people)]
        ph = int(h * (0.62, 0.48, 0.30)[k])  # dos grandes (con postura) y una más chica
        pw = max(8, int(p.shape[1] * ph / p.shape[0]))
        reach = (0.97, 0.75, 0.70)[k]  # hasta dónde llega (fracción del ancho)
        period = (22.0, 30.0, 18.0)[k]
        u = (t / period + k * 0.31) % 1.0
        u = 2 * u if u < 0.5 else 2 - 2 * u  # va y vuelve
        cx = int(0.08 * w + u * (reach - 0.08) * w)
        y2 = int(h * (0.96, 0.88, 0.70)[k] + 3 * np.sin(t * 6 + k))
        x1, y1 = cx - pw // 2, y2 - ph
        piece = cv2.resize(p, (pw, ph), interpolation=cv2.INTER_AREA)
        xa, ya, xb, yb = max(0, x1), max(0, y1), min(w, x1 + pw), min(h, y2)
        if xb > xa and yb > ya:
            img[ya:yb, xa:xb] = piece[ya - y1:yb - y1, xa - x1:xb - x1]
    return img


def store_background(w: int, h: int):
    """Un fondo de local inventado, sin personas (paredes, estantes con mercadería, piso): si el fondo tuviera gente,
    aunque sea borrosa, el detector la vería siempre y la imagen nunca quedaría «vacía»."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(w * 7 + h)
    img = np.zeros((h, w, 3), np.uint8)
    img[: int(0.55 * h)] = (176, 186, 190)  # pared
    for y in range(int(0.55 * h), h):  # piso, más oscuro hacia adelante
        img[y] = np.array((120, 128, 136)) * (1.0 - 0.35 * (y - 0.55 * h) / (0.45 * h))
    for s in range(5):  # estantes con «productos» de colores
        x0 = int((0.02 + 0.2 * s) * w)
        x1 = x0 + int(0.16 * w)
        cv2.rectangle(img, (x0, int(0.12 * h)), (x1, int(0.58 * h)), (70, 80, 92), -1)
        for row in range(4):
            y0 = int((0.15 + 0.105 * row) * h)
            for _ in range(10):
                bx = int(rng.integers(x0 + 2, max(x0 + 3, x1 - 12)))
                color = tuple(int(c) for c in rng.integers(40, 230, 3))
                cv2.rectangle(img, (bx, y0), (bx + int(rng.integers(6, 14)), y0 + int(0.07 * h)), color, -1)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def check_scene(root: Path, people: list, scene: str) -> str:
    """Cuántas personas ve el detector en la escena armada (con gente y, en la «tipica», vacía)."""
    sys.path.insert(0, str(root))
    from core.detectors import OnnxSession, OnnxYoloDetector

    det = OnnxYoloDetector(session=OnnxSession(root / "models" / "personas.onnx", threads=2, max_batch=1))
    bg = store_background(960, 576)
    seen = [len(det.detect(compose(people, 960, 576, scene, t, bg))) for t in (3.0, 11.0, 19.0, 27.0)]
    out = f"el detector ve {min(seen)}-{max(seen)} personas con gente"
    if scene == "tipica":
        out += f" y {len(det.detect(compose(people, 960, 576, scene, 0.8 * LOOP_S, bg)))} con la imagen vacía"
    return out


def make_video(name: str, prof: dict, scene: str, people: list, gpu: bool) -> Path:
    """El video de una cámara simulada (`LOOP_S` segundos, sin cuadros B, un cuadro completo cada 2 s, como los
    grabadores). Los «1080p lite» se arman cuadrados y se estiran a lo alto, como los graba el grabador."""
    import cv2

    out = WORK / f"{name}-{scene}.mp4"
    if out.exists() and out.stat().st_size > 0:
        return out
    w, h, fps, sar = prof["w"], prof["h"], prof["fps"], prof["sar"]
    sw, sh = w, h // sar  # tamaño «de verdad» (píxeles cuadrados)
    bg = store_background(sw, sh)
    enc = {"hevc": ("hevc_nvenc", "libx265"), "h264": ("h264_nvenc", "libx264")}[prof["codec"]]
    for codec in ([enc[0]] if gpu else []) + [enc[1]]:
        say(f"   armando el video {name} ({w}x{h} a {fps} cuadros/s, escena {scene}) con {codec}…")
        speed = ["-preset", "p4"] if codec.endswith("nvenc") else ["-preset", "veryfast"]
        # (GOP cerrado, como las cámaras: el video vuelve a empezar en bucle y el que se conecta a mitad arranca bien)
        x265 = ["-x265-params", "log-level=error:open-gop=0"] if codec == "libx265" else []
        cmd = ["nice", "-n", "15", "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
               "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-an", "-vf", f"setsar={sar}",
               "-c:v", codec, *speed, *x265, "-b:v", f"{prof['kbps']}k", "-maxrate", f"{prof['kbps'] * 2}k",
               "-bufsize", f"{prof['kbps'] * 2}k", "-g", str(2 * fps), "-bf", "0", "-pix_fmt", "yuv420p",
               str(out.with_suffix(".tmp.mp4"))]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for i in range(LOOP_S * fps):
                frame = compose(people, sw, sh, scene, i / fps, bg)
                if sar != 1:
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        err = proc.stderr.read().decode(errors="replace")
        if proc.wait() == 0:
            out.with_suffix(".tmp.mp4").replace(out)
            return out
        say(f"      no anduvo con {codec}: {err.strip().splitlines()[-1:] or '?'}")
    raise SystemExit(f"No se pudo armar el video {name}")


# ----------------------------------------------------------------------------------------- medir la máquina entera

def read_stat() -> tuple[float, float, float]:
    """(ocupado, total, robado) en segundos de todos los procesadores, desde que prendió."""
    hz = os.sysconf("SC_CLK_TCK")
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + (v[4] if len(v) > 4 else 0)
    steal = v[7] if len(v) > 7 else 0
    total = sum(v[:8])
    return (total - idle - steal) / hz, total / hz, steal / hz


def procs() -> dict[int, tuple[int, float, str, str]]:
    """pid → (padre, segundos de procesador con los hijos ya terminados, cmdline, cgroup)."""
    hz = os.sysconf("SC_CLK_TCK")
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            data = Path(f"/proc/{d}/stat").read_bytes()
            rest = data[data.rindex(b")") + 2:].split()
            ppid = int(rest[1])
            secs = sum(int(x) for x in rest[11:15]) / hz
            cmd = Path(f"/proc/{d}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:300]
            cg = Path(f"/proc/{d}/cgroup").read_text()
        except (OSError, ValueError, IndexError):
            continue
        out[int(d)] = (ppid, secs, cmd, cg)
    return out


def groups(table: dict, analysis: set[int], cameras: set[int]) -> dict[str, float]:
    """Segundos de procesador por grupo: producción (las partes `vigia-maquina@N` y sus ffmpeg), el análisis de la
    prueba, las cámaras simuladas (mediamtx y sus ffmpeg) y esta herramienta."""
    def descends(pid: int, roots: set[int]) -> bool:
        seen = 0
        while pid > 1 and seen < 50:
            if pid in roots:
                return True
            pid = table.get(pid, (0,))[0]
            seen += 1
        return False
    out = {"produccion": 0.0, "prueba": 0.0, "simuladas": 0.0, "herramienta": 0.0}
    me = os.getpid()
    for pid, (_pp, secs, _cmd, cg) in table.items():
        if "vigia-maquina@" in cg:
            out["produccion"] += secs
        elif descends(pid, analysis):
            out["prueba"] += secs
        elif descends(pid, cameras):
            out["simuladas"] += secs
        elif pid == me:
            out["herramienta"] += secs
    return out


GPU_FIELDS = ("utilization.gpu", "utilization.memory", "utilization.encoder", "utilization.decoder", "memory.used",
              "memory.total", "power.draw", "temperature.gpu")


_gpu_fields: list[str] | None = None


def gpu_sample() -> dict[str, float]:
    """Uso de la placa ahora. Si este nvidia-smi no conoce algún dato (el del decodificador, en drivers viejos), se
    pregunta sin ese: nvidia-smi rechaza la consulta entera si hay uno que no conoce."""
    global _gpu_fields
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {}
    fields = _gpu_fields or list(GPU_FIELDS)
    try:
        r = subprocess.run([smi, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10, check=False)
        if r.returncode != 0 and _gpu_fields is None:
            _gpu_fields = ["utilization.gpu", "memory.used", "memory.total"]
            return gpu_sample()
        _gpu_fields = fields
        vals = [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]
    except (OSError, IndexError, subprocess.SubprocessError):
        return {}
    out = {}
    for k, v in zip(fields, vals):
        try:
            out[k] = float(v)
        except ValueError:  # («[N/A]»)
            pass
    return out


def gpu_name() -> str:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "sin placa"
    r = subprocess.run([smi, "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True,
                       text=True, timeout=10, check=False)
    return r.stdout.strip().splitlines()[0] if r.stdout.strip() else "?"


def psi() -> float | None:
    try:
        m = re.search(r"some avg10=([\d.]+)", Path("/proc/pressure/cpu").read_text())
        return float(m.group(1)) if m else None
    except OSError:
        return None


def mem_total_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / 1024 / 1024
    return 0.0


# memoria libre que pide la prueba: con producción andando, la prueba suma SUS propios procesos (cada uno con su
# modelo, su placa y sus librerías, ~2 GB) además de las partes de producción, cosa que con las cámaras de verdad no
# pasaría (irían a las partes que ya están): ahí solo se corta si de verdad se está por acabar
MEM_MIN_PCT = 12.0
MEM_MIN_COEXIST_PCT = 5.0


def mem_free_pct() -> float:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        info[k] = int(v.split()[0])
    return 100.0 * info.get("MemAvailable", 0) / max(1, info.get("MemTotal", 1))


def net_rx() -> int:
    total = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, data = line.split(":", 1)
        if name.strip() != "lo":
            total += int(data.split()[0])
    return total


class Sampler:
    """Cada 2 s: la espera por procesador, la placa, la memoria (se promedian en cada ventana de medición)."""

    def __init__(self):
        self.rows: list[dict] = []
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True, name="muestras").start()

    def _loop(self) -> None:
        while not self._stop.wait(2.0):
            row = {"t": time.monotonic(), "psi": psi(), "mem_free": mem_free_pct(), **gpu_sample()}
            self.rows.append(row)
            self.rows = self.rows[-2000:]

    def window(self, t0: float, t1: float) -> dict[str, float]:
        rows = [r for r in self.rows if t0 <= r["t"] <= t1]
        out = {}
        for k in ("psi", "mem_free", *GPU_FIELDS):
            vals = [r[k] for r in rows if r.get(k) is not None]
            if vals:
                out[k] = statistics.fmean(vals)
                out[k + ".max"] = max(vals)
        return out

    def stop(self) -> None:
        self._stop.set()


# ------------------------------------------------------------------------------------------- un proceso del análisis

def child(k: int, root: Path) -> None:
    """Un proceso del análisis de la prueba (como una parte `vigia-maquina@N`): arma las cámaras que le pasan por la
    entrada y cada 10 s escribe en la salida cómo anda cada una y su procesador."""
    import logging

    sys.path.insert(0, str(root))
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(name)s %(message)s")
    from concurrent.futures import ThreadPoolExecutor

    from agent.consumo import CpuMeter
    from agent.outbox import Outbox
    from agent.worker import CameraWorker, lean_opencv
    from core.detectors import build_detector, session_stats

    lean_opencv()
    os.environ.setdefault("VIGIA_MARCA_POSTURA", str(WORK / f"postura-lotes-{k}.intento"))
    queue_dir = WORK / f"cola-{k}"
    shutil.rmtree(queue_dir, ignore_errors=True)
    outbox = Outbox(queue_dir, None)  # (sin cliente: nada sale de la máquina)
    pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="clips")
    det = build_detector("yolo", root / "models" / "personas.onnx")
    workers: dict[int, CameraWorker] = {}
    stop = threading.Event()

    def reader() -> None:
        for line in sys.stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("op") == "add":
                cfg = msg["cfg"]
                w = CameraWorker(cfg, det, None, outbox, None, pool, SETTINGS)
                workers[cfg["id"]] = w
                w.start()
            elif msg.get("op") == "stop":
                break
        stop.set()

    def cleaner() -> None:  # las alertas y los clips de la prueba no se guardan: se borran cuando están listos
        while not stop.wait(20):
            for d in list(queue_dir.iterdir()) if queue_dir.exists() else []:
                try:
                    old = time.time() - d.stat().st_mtime
                    if (d / "clip.json").exists() and old > 5 or old > 900:
                        shutil.rmtree(d, ignore_errors=True)
                except OSError:
                    pass

    threading.Thread(target=reader, daemon=True, name="entrada").start()
    threading.Thread(target=cleaner, daemon=True, name="limpieza").start()
    print(json.dumps({"k": k, "ready": True, "device": getattr(det, "device", "?")}), flush=True)
    meter = CpuMeter(min_span=8.0)
    clips_before = 0
    while not stop.wait(10.0):
        cams = [w.status() for w in list(workers.values())]
        frames, batch = session_stats()
        cpu = meter.sample(sum(w.cpu_read_s for w in list(workers.values())))
        done = sum(1 for d in queue_dir.iterdir() if (d / "clip.json").exists()) if queue_dir.exists() else 0
        print(json.dumps({"k": k, "t": time.time(), "cams": [{x: c.get(x) for x in (
            "camera_id", "state", "fps", "skipped_pct", "idle_pct", "video_codec", "video_fps", "events", "cpu",
            "error")} for c in cams], "cpu": cpu, "det_frames": frames, "batch": round(batch, 2),
            "queue": done, "pending": pool._work_queue.qsize()}), flush=True)
        clips_before = done
    for w in workers.values():
        w.stop()
    _ = clips_before
    time.sleep(1.0)
    os._exit(0)


# ------------------------------------------------------------------------------------------------- la prueba entera

PROD_LOGS = "/var/lib/vigia/proceso-*/vigia.log"  # el registro de cada parte de producción (VIGIA_AGENT_DATA)
PROD_SLOW = "la máquina no da abasto"  # lo que escribe una cámara de producción que saltea cuadros (agent/worker.py)


class ProdWatch:
    """Si hay cámaras de clientes andando, mira su registro: una que empieza a saltear cuadros («la máquina no da
    abasto») corta la rampa ahí mismo. La prueba va con prioridad baja en el procesador, pero la placa de video no
    tiene prioridades: si se llena, las de los clientes también lo sienten. No guarda ni muestra nombres."""

    def __init__(self, pattern: str = PROD_LOGS):
        self.pattern = pattern
        self.pos: dict[str, int] = {}

    def _files(self) -> list[Path]:
        root = Path(self.pattern.split("*")[0]).parent
        tail = self.pattern[len(str(root)) + 1:]
        return sorted(root.glob(tail)) if root.is_dir() else []

    def mark(self) -> None:
        """Desde ahora (lo de antes no cuenta)."""
        for f in self._files():
            try:
                self.pos[str(f)] = f.stat().st_size
            except OSError:
                pass

    def slow(self) -> int:
        """Cuántas cámaras de los clientes dijeron que saltean desde la última marca."""
        names = set()
        for f in self._files():
            key = str(f)
            try:
                size = f.stat().st_size
                start = self.pos.get(key, size)
                if size < start:  # (el registro rotó)
                    start = 0
                with open(f, "rb") as fh:
                    fh.seek(start)
                    data = fh.read(size - start)
                self.pos[key] = size
            except OSError:
                continue
            for line in data.decode("utf-8", "replace").splitlines():
                if PROD_SLOW in line:
                    m = re.search(r"\[([^\]]+)\] " + PROD_SLOW, line)
                    names.add((key, m.group(1) if m else line))
        return len(names)


class Test:
    def __init__(self, a, root: Path):
        self.a, self.root = a, root
        self.port = a.puerto
        self.mtx: subprocess.Popen | None = None
        self.pubs: dict[int, list[subprocess.Popen]] = {}
        self.kids: list[subprocess.Popen] = []
        self.last: dict[int, dict] = {}
        self.samples: list[dict] = []
        self.cams: list[dict] = []
        self.videos: dict[str, Path] = {}
        self.rng = random.Random(7)
        self.sampler = Sampler()
        self.nice = 0
        self.prod = ProdWatch()

    # -- las cámaras simuladas
    def start_mtx(self) -> None:
        cfg = WORK / "mediamtx.yml"
        cfg.write_text(f"logLevel: warn\nrtspAddress: 127.0.0.1:{self.port}\nprotocols: [tcp]\nrtmp: no\nhls: no\n"
                       "webrtc: no\nsrt: no\napi: no\nmetrics: no\nplayback: no\nreadTimeout: 30s\nwriteTimeout: 30s\n"
                       "writeQueueSize: 1024\npaths:\n  all_others:\n")
        self.mtx = subprocess.Popen(["nice", "-n", str(self.nice), str(mediamtx()), str(cfg)],
                                    stdout=subprocess.DEVNULL, stderr=open(WORK / "mediamtx.log", "w"))  # noqa: SIM115
        time.sleep(1.5)
        if self.mtx.poll() is not None:
            raise SystemExit(f"mediamtx no arrancó (ver {WORK / 'mediamtx.log'})")

    def publish(self, video: Path, path: str) -> subprocess.Popen:
        off = self.rng.uniform(0, LOOP_S - 2)
        return subprocess.Popen(["nice", "-n", str(self.nice), "ffmpeg", "-nostdin", "-loglevel", "error", "-re",
                                 "-stream_loop", "-1", "-ss", f"{off:.2f}", "-i", str(video), "-c", "copy", "-f",
                                 "rtsp", "-rtsp_transport", "tcp", f"rtsp://127.0.0.1:{self.port}/{path}"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def camera_cfg(self, n: int, profile: str, alerts: bool) -> dict:
        ch = n + 1
        zones = [{"name": "Góndola", "type": "shelf", "polygon": [[0.05, 0.55], [0.8, 0.55], [0.8, 1.0], [0.05, 1.0]]},
                 {"name": "Salida", "type": "exit", "polygon": [[0.0, 0.0], [0.12, 0.0], [0.12, 0.5], [0.0, 0.5]]}]
        if alerts:
            zones.append({"name": "Depósito", "type": "restricted",
                          "polygon": [[0.86, 0.3], [1.0, 0.3], [1.0, 1.0], [0.86, 1.0]]})
        analysis = {"zones": zones, "rules": {"enabled_rules": ["salida_sin_pago", "zona_restringida"]},
                    "vehicles": False, "plans": ["hurto"], "client_plans": ["hurto"], "profile": "general",
                    "metrics_only": False,
                    "gestures": {"enabled": ["mano_bolsillo", "mano_ropa"]}}
        return {"id": CAM_ID0 + n, "name": f"simulada {n + 1:03d} ({profile})", "client_name": "Prueba de llenado",
                "process_fps": 5, "metrics_only": False, "analysis": analysis, "detector": "yolo",
                "connection": {"brand": "hikvision", "host": "127.0.0.1", "rtsp_port": self.port, "username": "prueba",
                               "password": "prueba", "channel": ch, "detect_stream": "sub", "nvr_clips": alerts,
                               "timezone": "America/Montevideo"}}

    def add_cameras(self, upto: int) -> None:
        mix = [(p, float(w)) for p, w in (x.split(":") for x in self.a.mezcla.split(","))]
        total = sum(w for _p, w in mix)
        fresh: list[dict] = []
        while len(self.cams) < upto:
            n = len(self.cams)
            # la mezcla de videos en proporción (repartida, no al azar: con pocas cámaras también se respeta)
            counts = {p: sum(1 for c in self.cams if c["profile"] == p) for p, _w in mix}
            profile = max(mix, key=lambda pw: pw[1] / total * (n + 1) - counts[pw[0]])[0]
            alerts = self.a.alertas > 0 and (n * self.a.alertas) // 100 != ((n + 1) * self.a.alertas) // 100
            cfg = self.camera_cfg(n, profile, alerts)
            ch = cfg["connection"]["channel"]
            procs_ = [self.publish(self.videos[profile], f"Streaming/Channels/{ch}02")]
            if alerts:
                procs_.append(self.publish(self.videos["grabador"], f"Streaming/tracks/{ch}01"))
            self.pubs[cfg["id"]] = procs_
            fresh.append(cfg)
            self.cams.append({"id": cfg["id"], "profile": profile, "alerts": alerts, "k": n % len(self.kids)})
        time.sleep(2.0 if fresh else 0.0)  # (que los emisores ya estén mandando cuando las cámaras se conecten)
        for i, cfg in enumerate(fresh):
            kid = self.kids[(len(self.cams) - len(fresh) + i) % len(self.kids)]
            kid.stdin.write(json.dumps({"op": "add", "cfg": cfg}) + "\n")
            kid.stdin.flush()

    # -- los procesos del análisis
    def start_kids(self, env: dict) -> None:
        for k in range(self.a.procesos):
            p = subprocess.Popen(["nice", "-n", str(self.nice), sys.executable, str(Path(__file__).resolve()),
                                  "--hijo", str(k)], cwd=str(self.root), env=env, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=open(WORK / f"proceso-{k}.log", "w"),  # noqa: SIM115
                                 text=True)
            self.kids.append(p)
            threading.Thread(target=self._read_kid, args=(p,), daemon=True).start()
        t0 = time.monotonic()
        while sum(1 for v in self.last.values() if v.get("ready")) < len(self.kids):
            if time.monotonic() - t0 > 900:
                raise SystemExit("Los procesos de la prueba no arrancaron en 15 min (ver proceso-N.log)")
            if any(p.poll() is not None for p in self.kids):
                raise SystemExit(f"Un proceso de la prueba se cerró al arrancar (ver {WORK}/proceso-N.log)")
            time.sleep(1.0)
        say(f"   {len(self.kids)} procesos listos en {time.monotonic() - t0:.0f} s · detector en "
            f"{self.last[0].get('device', '?')}")

    def _read_kid(self, p: subprocess.Popen) -> None:
        for line in p.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            k = msg.get("k")
            if msg.get("ready"):
                self.last[k] = msg
            else:
                msg["at"] = time.monotonic()
                self.samples.append(msg)
                self.samples = self.samples[-5000:]

    def close(self) -> None:
        for k in self.kids:
            try:
                k.stdin.write(json.dumps({"op": "stop"}) + "\n")
                k.stdin.flush()
            except (OSError, ValueError):
                pass
        time.sleep(3)
        everything = [y for ps in self.pubs.values() for y in ps] + self.kids + ([self.mtx] if self.mtx else [])
        for x in everything:
            if x.poll() is None:
                x.terminate()
        for x in everything:
            try:
                x.wait(10)
            except subprocess.TimeoutExpired:
                x.kill()
        self.sampler.stop()
        for d in WORK.glob("cola-*"):
            shutil.rmtree(d, ignore_errors=True)

    # -- medir una tanda
    def measure(self, seconds: float) -> dict:
        analysis = {p.pid for p in self.kids}
        cameras = {p.pid for ps in self.pubs.values() for p in ps} | ({self.mtx.pid} if self.mtx else set())
        b0, _tot0, st0 = read_stat()
        g0 = groups(procs(), analysis, cameras)
        rx0, t0 = net_rx(), time.monotonic()
        time.sleep(seconds)
        b1, _tot1, st1 = read_stat()
        g1 = groups(procs(), analysis, cameras)
        rx1, t1 = net_rx(), time.monotonic()
        span = t1 - t0
        cores = os.cpu_count() or 1
        busy = (b1 - b0) / span
        res = {"busy": busy, "cores": cores, "steal": (st1 - st0) / span,
               "groups": {k: max(0.0, (g1[k] - g0[k]) / span) for k in g0}, "net_mbps": (rx1 - rx0) * 8 / span / 1e6,
               **self.sampler.window(t0, t1)}
        # las cámaras simuladas: lo que dijeron los procesos en la ventana
        rows = [m for m in self.samples if t0 <= m["at"] <= t1 + 1]
        fps, skipped, online, cams_cpu = [], [], set(), []
        kid_cpu: dict[int, list[dict]] = {}
        batches, det_frames = [], 0
        for m in rows:
            kid_cpu.setdefault(m["k"], []).append(m.get("cpu") or {})
            if m.get("batch"):
                batches.append(m["batch"])
            det_frames += m.get("det_frames") or 0
            for c in m["cams"]:
                if c.get("state") == "en_linea":
                    online.add(c["camera_id"])
                    fps.append(c.get("fps") or 0.0)
                    skipped.append(c.get("skipped_pct") or 0)
        first_ev, last_ev = {}, {}
        for m in rows:
            for c in m["cams"]:
                first_ev.setdefault(c["camera_id"], c.get("events") or 0)
                last_ev[c["camera_id"]] = c.get("events") or 0
        alerts_h = sum(last_ev[c] - first_ev[c] for c in last_ev) * 3600 / span
        res["alerts_h"] = alerts_h
        res.update({"cams": len(self.cams), "online": len(online), "fps": fps, "skipped": skipped,
                    "batch": statistics.fmean(batches) if batches else 0.0,
                    "det_fps": det_frames / span if span else 0.0,
                    "kid_cpu": {k: v[-1] for k, v in kid_cpu.items() if v}})
        errs = {}
        for m in rows[-len(self.kids) * 2:]:
            for c in m["cams"]:
                if c.get("state") != "en_linea" and c.get("error"):
                    errs[c["camera_id"]] = str(c["error"])[:160]
        res["errors"] = errs
        res["prod_slow"] = self.prod.slow() if self.nice else 0
        res["coexist"] = bool(self.nice)
        _ = cams_cpu
        return res


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    return vals[min(len(vals) - 1, max(0, int(q * (len(vals) - 1) + 0.5)))]


def python_load(cpu: dict) -> float:
    """Lo que un proceso gasta en Python (lo que no se reparte entre procesadores: un proceso no pasa de ~1)."""
    return sum(cpu.get(g, 0.0) for g in ("camaras", "modelo", "clips", "otros"))


def line_of(step: int, r: dict, ref: float | None) -> str:
    g = r["groups"]
    med, p10 = statistics.median(r["fps"]) if r["fps"] else 0.0, pct(r["fps"], 0.10)
    skip = statistics.fmean(r["skipped"]) if r["skipped"] else 0.0
    gpu = r.get("utilization.gpu")
    mem_gpu = r.get("memory.used")
    txt = (f"Tanda {step:>2} · {r['cams']:>3} simuladas ({r['online']} andando) · análisis {med:.1f} cuadros/s "
           f"(el 10 % peor {p10:.1f}{'' if ref is None else f'; al empezar {ref:.1f}'}) · saltea {skip:.0f} %\n"
           f"          procesador {r['busy']:.2f} de {r['cores']} ({100 * r['busy'] / r['cores']:.0f} %; producción "
           f"{g['produccion']:.2f}, prueba {g['prueba']:.2f}, cámaras simuladas {g['simuladas']:.2f}, resto "
           f"{max(0.0, r['busy'] - sum(g.values())):.2f}) · espera {r.get('psi', 0):.0f} %")
    if gpu is not None:
        txt += (f"\n          placa {gpu:.0f} % (máx {r.get('utilization.gpu.max', gpu):.0f}) · decodificador "
                f"{r.get('utilization.decoder', 0):.0f} % · compresor {r.get('utilization.encoder', 0):.0f} % · "
                f"memoria {mem_gpu / 1024:.1f} de {r.get('memory.total', 0) / 1024:.1f} GB")
    txt += (f"\n          lotes de {r['batch']:.1f} cuadros · {r['det_fps']:.0f} cuadros/s al detector · "
            f"{r.get('alerts_h', 0):.0f} alertas por hora · memoria libre {r.get('mem_free', 0):.0f} % · red "
            f"{r['net_mbps']:.0f} Mbit/s")
    heavy = [f"proceso {k}: Python {python_load(c):.2f}" for k, c in sorted(r["kid_cpu"].items())
             if python_load(c) >= 0.8]
    if heavy:
        txt += "\n          ⚠ " + "; ".join(heavy) + " (cerca de 1: ese proceso no da más aunque sobre procesador)"
    return txt


def verdict(r: dict, ref: float) -> list[str]:
    """Por qué esta tanda ya no da abasto (vacío = anda bien)."""
    why = []
    med = statistics.median(r["fps"]) if r["fps"] else 0.0
    if r["online"] < 0.9 * r["cams"]:
        why.append(f"solo {r['online']} de {r['cams']} cámaras andando")
    if med < 0.88 * ref:
        why.append(f"el análisis bajó a {med:.1f} cuadros/s (al empezar {ref:.1f})")
    if pct(r["fps"], 0.10) < 0.7 * ref:
        why.append(f"el 10 % peor bajó a {pct(r['fps'], 0.10):.1f} cuadros/s")
    if r["skipped"] and statistics.fmean(r["skipped"]) >= 8:
        why.append(f"saltea el {statistics.fmean(r['skipped']):.0f} %")
    if r.get("mem_free", 100) < mem_limit(r):
        why.append(f"queda {r['mem_free']:.0f} % de memoria")
    if r.get("memory.total") and r.get("memory.used", 0) > 0.92 * r["memory.total"]:
        why.append("la memoria de la placa está llena")
    if r.get("prod_slow"):
        why.append(f"{r['prod_slow']} cámaras de los clientes empezaron a saltear cuadros (se corta ya, por ellas)")
    return why


def mem_limit(r: dict) -> float:
    return MEM_MIN_COEXIST_PCT if r.get("coexist") else MEM_MIN_PCT


def bottleneck(r: dict) -> str:
    cpu_pct = 100 * r["busy"] / r["cores"]
    gpu = r.get("utilization.gpu")
    gpu_free = "" if gpu is None else f"; a la placa le sobraba un {100 - gpu:.0f} % (estaba al {gpu:.0f} %)"
    cpu_free = f"; al procesador le sobraba un {100 - cpu_pct:.0f} % (estaba al {cpu_pct:.0f} %)"
    heavy = [k for k, c in r["kid_cpu"].items() if python_load(c) >= 0.85]
    # (primero el procesador: con producción andando, la memoria que falta es la de los procesos de la propia prueba)
    if cpu_pct >= 85 or (r.get("psi") or 0) >= 60:
        return f"EL PROCESADOR ({cpu_pct:.0f} % ocupado, {r.get('psi', 0):.0f} % del tiempo con trabajo esperando)" + \
            gpu_free
    if r.get("mem_free", 100) < mem_limit(r):
        return (f"LA MEMORIA (queda {r['mem_free']:.0f} %" + (
            "; la prueba suma sus propios procesos a los de producción: con cámaras de verdad no estarían"
            if r.get("coexist") else "") + ")" + cpu_free + gpu_free)
    if gpu is not None and gpu >= 88:
        return f"LA PLACA DE VIDEO ({gpu:.0f} % ocupada)" + cpu_free
    if gpu is not None and r.get("utilization.decoder", 0) >= 88:
        return f"EL DECODIFICADOR DE LA PLACA ({r['utilization.decoder']:.0f} %)" + cpu_free
    if heavy:
        return (f"PYTHON EN {'LOS PROCESOS' if len(heavy) > 1 else 'EL PROCESO'} {', '.join(map(str, heavy))} (cada "
                "proceso usa un solo procesador para su parte de Python: con más procesos entran más)" + cpu_free +
                gpu_free)
    return "no está claro (ni el procesador ni la placa llegaron a su máximo: puede ser la red o un candado)" + \
        cpu_free + gpu_free


def clips_bench(root: Path, gpu: bool) -> None:
    """Cuánto procesador gasta pasar a H.264 un clip «del grabador» (1080p a 25 cuadros/s, 20 s) de cada forma."""
    sys.path.insert(0, str(root))
    from core.clips import ffmpeg_command, transcode_args

    src = make_clip_src()
    say("\nClips del grabador (20 s de 1080p a 25 cuadros/s, H.265 → H.264 de 1280 de ancho):")
    for mode in (["entera", "placa"] if gpu else []) + ["procesador"]:
        dst = WORK / f"clip-{mode}.mp4"
        cmd = ffmpeg_command("ffmpeg", transcode_args(str(src), str(dst), mode))
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.monotonic()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        wall = time.monotonic() - t0
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
        if r.returncode != 0 or not dst.exists():
            say(f"   {mode:<10} no anduvo: {(r.stderr.strip().splitlines() or ['?'])[-1][:160]}")
            continue
        say(f"   {mode:<10} {cpu:5.1f} s de procesador en {wall:5.1f} s · {dst.stat().st_size / 1e6:.1f} MB"
            + {"entera": " (VIGIA_CLIPS_ESCALA=placa)", "placa": " (como hoy)", "procesador": " (sin placa)"}[mode])
        dst.unlink(missing_ok=True)


def make_clip_src() -> Path:
    src = WORK / "clip-grabador-20s.mp4"
    if not src.exists():
        full = WORK / "grabador-tipica.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(full), "-t", "20", "-c", "copy",
                        str(src)], check=True)
    return src


def production_env() -> dict[str, str]:
    """Las variables de las partes de producción (VIGIA_TENSORRT, VIGIA_VIDEO_PLACA…), sin las propias de cada parte
    ni las del servidor."""
    out = {}
    try:
        r = subprocess.run(["systemctl", "show", "vigia-maquina@1", "-p", "Environment", "--value"],
                           capture_output=True, text=True, timeout=10, check=False)
        for item in shlex.split(r.stdout.strip()):
            k, _, v = item.partition("=")
            if k.startswith("VIGIA_") and k not in ENV_SKIP:
                out[k] = v
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return out


NAT_USD_PER_GB = 0.045  # (precio de lista de AWS en Virginia por GB que pasa por un NAT Gateway, nov 2026)


def network_now(seconds: float = 10.0) -> None:
    """Cuánto video entra hoy a la máquina (las cámaras de producción) y lo que eso costaría por mes si pasa por un NAT
    Gateway (la máquina de Tigo sale por uno: cobra cada GB que pasa)."""
    r0 = net_rx()
    time.sleep(seconds)
    mbps = (net_rx() - r0) * 8 / seconds / 1e6
    if mbps < 0.5:
        say("   red: casi no entra video ahora (el análisis de producción está parado o no hay cámaras)")
        return
    gb_month = mbps / 8 * 86400 * 30 / 1000
    say(f"   red: entran {mbps:.0f} Mbit/s de video de las cámaras ≈ {gb_month:,.0f} GB por mes · si pasa por un NAT "
        f"Gateway, ≈ US$ {gb_month * NAT_USD_PER_GB:,.0f} por mes solo de eso".replace(",", "."))


def run_scene(a, root: Path, scene: str, env: dict, gpu: bool, people: list, prod: set, stopping) -> dict:
    """Una rampa entera con una escena: arma sus videos, prende las cámaras simuladas y los procesos, suma tandas hasta
    que deja de dar abasto y apaga todo."""
    t = Test(a, root)
    t.nice = 10 if prod else 0
    result: dict = {"escena": scene, "steps": []}
    try:
        say(f"\n######## Escena «{scene}» ({'gente el 60 % del tiempo' if scene == 'tipica' else 'gente siempre'}) "
            "########")
        say("   " + check_scene(root, people, scene))
        needed = {n for n, _w in (x.split(":") for x in a.mezcla.split(","))}
        if a.alertas > 0:
            needed.add("grabador")
        for name in sorted(needed):
            t.videos[name] = make_video(name, PROFILES[name], scene, people, gpu)
        say("Arrancando el servidor de las cámaras simuladas y los procesos del análisis…")
        t.start_mtx()
        t.start_kids(env)
        ref = None
        step, bad = 0, 0
        target = a.desde
        while target <= a.max and not stopping.is_set():
            step += 1
            t.prod.mark()
            t.add_cameras(target)
            stopping.wait(a.calentar)
            if stopping.is_set():
                break
            r = t.measure(a.medir)
            first = ref is None
            if first and r["fps"]:
                # (la referencia: lo que analizan las primeras; si ni esas llegan a 3,5 de los 5 que se piden, la
                # máquina ya estaba llena)
                ref = max(statistics.median(r["fps"]), 3.5)
            say(line_of(step, r, None if first else ref))
            why = verdict(r, ref or 5.0)
            if r["errors"]:
                say("          sin conexión: " + "; ".join(f"{cid - CAM_ID0 + 1}: {e}" for cid, e in
                                                         list(r["errors"].items())[:3]))
            result["steps"].append({**{k: v for k, v in r.items() if k not in ("fps", "skipped")},
                                    "fps_median": statistics.median(r["fps"]) if r["fps"] else 0.0,
                                    "fps_p10": pct(r["fps"], 0.1), "why": why})
            if why:
                bad += 1
                say("          ✘ ya no da abasto: " + "; ".join(why))
                if bad >= 2 or r.get("prod_slow"):  # (las de los clientes no esperan a otra medición)
                    break
                continue  # (se mide otra vez con las mismas, por si fue un pico)
            bad = 0
            target += a.paso
        result["ref"] = ref
        summary(result, ref)
        return result
    finally:
        t.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hijo", type=int, help=argparse.SUPPRESS)
    p.add_argument("--procesos", type=int, default=0, help="procesos de análisis (de fábrica: 1 por procesador, hasta 8)")
    p.add_argument("--desde", type=int, default=8, help="cámaras simuladas en la primera tanda")
    p.add_argument("--paso", type=int, default=8, help="cámaras que se suman por tanda")
    p.add_argument("--max", type=int, default=200, help="tope de cámaras simuladas")
    p.add_argument("--calentar", type=float, default=45.0, help="segundos de espera después de sumar cámaras")
    p.add_argument("--medir", type=float, default=60.0, help="segundos de medición por tanda")
    p.add_argument("--escena", choices=("tipica", "peor", "ambas"), default="ambas")
    p.add_argument("--mezcla", default=DEFAULT_MIX, help=f"videos y proporción (de fábrica {DEFAULT_MIX})")
    p.add_argument("--alertas", type=int, default=3, help="%% de cámaras con una zona que da alertas y clips")
    p.add_argument("--video", choices=("proceso", "si", "no"), default="proceso",
                   help="cómo se lee el video (VIGIA_VIDEO_PLACA; de fábrica: con la placa dentro del proceso)")
    p.add_argument("--tensorrt", default="todo", help="VIGIA_TENSORRT (todo, 1 o 0)")
    p.add_argument("--lote-ms", type=float, default=None, help="VIGIA_LOTE_ESPERA_MS (de fábrica 8)")
    p.add_argument("--clips-escala", choices=("placa", "procesador"), default=None, help="VIGIA_CLIPS_ESCALA")
    p.add_argument("--sin-clips", action="store_true", help="sin la prueba corta de clips del grabador")
    p.add_argument("--puerto", type=int, default=18554)
    p.add_argument("--solo-red", action="store_true",
                   help="solo medir cuánto video de las cámaras entra ahora (y lo que costaría por un NAT) y salir")
    a = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if a.solo_red:
        network_now(30.0)
        return
    root = repo_dir()
    if a.hijo is not None:
        child(a.hijo, root)
        return
    (WORK / "resultado.txt").write_text("", encoding="utf-8")
    cores = os.cpu_count() or 1
    a.procesos = a.procesos or max(1, min(8, cores))
    gpu = shutil.which("nvidia-smi") is not None
    prod = {pid for pid, (_pp, _s, cmd, cg) in procs().items() if "vigia-maquina@" in cg and "-m agent" in cmd}
    env = {**os.environ, **production_env(), "VIGIA_VIDEO_PLACA": a.video, "VIGIA_TENSORRT": a.tensorrt,
           "VIGIA_VENTANA": "0", "PYTHONUNBUFFERED": "1"}
    if a.lote_ms is not None:
        env["VIGIA_LOTE_ESPERA_MS"] = str(a.lote_ms)
    if a.clips_escala:
        env["VIGIA_CLIPS_ESCALA"] = a.clips_escala
    say(f"Prueba de llenado · {time.strftime('%Y-%m-%d %H:%M')} · {cores} procesadores · {gpu_name()} · "
        f"memoria libre {mem_free_pct():.0f} %")
    say(f"   escena «{a.escena}» · mezcla {a.mezcla} · {a.alertas} % con alertas · {a.procesos} procesos · video "
        f"«{a.video}» · TensorRT «{a.tensorrt}»" + (f" · lotes {a.lote_ms} ms" if a.lote_ms is not None else "") +
        (f" · clips {a.clips_escala}" if a.clips_escala else ""))
    if prod:
        say(f"   hay {len(prod)} partes de producción andando: la prueba va con prioridad baja (las de los clientes "
            "primero); mide lo que sobra")
    network_now()
    stopping = threading.Event()

    def bye(*_a) -> None:
        stopping.set()
    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # (si se corta la sesión, la prueba sigue)
    out: dict = {"args": vars(a), "scenes": []}
    try:
        say("Preparando las personas de las cámaras simuladas…")
        people = person_cutouts(root)
        if not a.sin_clips:
            make_video("grabador", PROFILES["grabador"], "tipica", people, gpu)
            clips_bench(root, gpu)
        for scene in (("tipica", "peor") if a.escena == "ambas" else (a.escena,)):
            if stopping.is_set():
                break
            out["scenes"].append(run_scene(a, root, scene, env, gpu, people, prod, stopping))
    finally:
        (WORK / "resultado.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        say(f"\n(Resultado completo en {WORK}/resultado.txt y resultado.json)")


def summary(result: dict, ref: float | None) -> None:
    steps = result["steps"]
    if not steps:
        say("\nNo llegó a medir ninguna tanda.")
        return
    good = [s for s in steps if not s["why"]]
    say("\n================================ RESULTADO ================================")
    if not good:
        say("Ni la primera tanda dio abasto: la máquina ya estaba llena (o la prueba no anduvo: ver proceso-N.log).")
        return
    last = good[-1]
    # (una tanda que no dio abasto y se volvió a medir bien con las mismas cámaras fue un pico: no cuenta)
    first_bad = next((s for s in steps if s["why"] and s["cams"] > last["cams"]), None)
    say(f"Entraron {last['cams']} cámaras simuladas a {last['fps_median']:.1f} cuadros/s analizados (al empezar "
        f"{ref:.1f}), además de lo que ya analizaba la máquina.")
    if first_bad is not None:
        say(f"Con {first_bad['cams']} ya no dio abasto: {'; '.join(first_bad['why'])}.")
        say(f"Lo que se llenó primero: {bottleneck(first_bad)}.")
    else:
        say("Llegó al tope de la prueba (--max) dando abasto: entran más.")
    if len(good) >= 2:  # cuánto suma cada cámara (la pendiente entre la primera y la última tanda buena)
        a, b = good[0], good[-1]
        dn = b["cams"] - a["cams"]
        if dn > 0:
            cpu_cam = (b["busy"] - a["busy"]) / dn
            say(f"Cada cámara simulada suma {cpu_cam:.3f} procesadores" + (
                f" y {(b.get('utilization.gpu', 0) - a.get('utilization.gpu', 0)) / dn:.2f} % de placa"
                if "utilization.gpu" in b else "") + (
                f" ({(b.get('memory.used', 0) - a.get('memory.used', 0)) / dn:.0f} MB de memoria de la placa)"
                if "memory.used" in b else "") + (
                f" y {ram_mb:.0f} MB de memoria" if (ram_mb := (a.get("mem_free", 0) - b.get("mem_free", 0)) / 100
                                                      * mem_total_gb() * 1024 / dn) > 0 else "") + ".")
            free_cpu = b["cores"] * 0.85 - b["busy"]
            msgs = []
            if cpu_cam > 0:
                msgs.append(f"con el procesador al 85 % entrarían ~{max(0, free_cpu / cpu_cam):.0f} más")
            gpu_cam = (b.get("utilization.gpu", 0) - a.get("utilization.gpu", 0)) / dn
            if gpu_cam > 0:
                msgs.append(f"con la placa al 85 %, ~{max(0.0, (85 - b['utilization.gpu']) / gpu_cam):.0f} más")
            if msgs:
                say("Estimado desde la última tanda buena: " + "; ".join(msgs) + ".")


if __name__ == "__main__":
    main()
