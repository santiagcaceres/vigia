"""Prueba (2 dic, el dueño: «la competencia entra por Hik-Connect y tiene costos parecidos a los nuestros; probá cuánto
consume y si mide igual»): analizar cámaras de Hik-Connect con el **reproductor de Hikvision para navegador** (EZUIKit,
formato EZOPEN) en vez del link HLS o FLV de siempre.

Por qué: por HLS/FLV la nube de Hik-Connect solo entrega H.264 sin el cifrado de video; las 4 cámaras de Hik-Connect
que teníamos estaban caídas el 2 dic (3 mandan H.265, 1 da EVZ49999). El portal de Hik-Connect for Teams las muestra
bien porque su reproductor decodifica el video dentro del navegador (H.265 y cifrado incluidos, este último con el
código de verificación del grabador). Acá ese mismo reproductor corre en un navegador sin pantalla en la máquina, se le
saca una foto al video 5 veces por segundo y se la pasa a la IA de siempre (personas, seguimiento, postura).

Cómo pide el video: el servidor (con la AppKey del cliente, que nunca sale de ahí) da el token del reproductor, su
dominio y el link `ezopen://` (`POST /api/agent/cameras/{id}/ezopen`, igual que el proyecto abierto
«hikconnect-ppr-demo», que lo usa en vivo contra Hik-Connect for Teams). Se identifica con el token de una de las
partes de la máquina (`/var/lib/vigia/proceso-*/token-maquina-*`). No guarda ni manda alertas, métricas ni imágenes.

Qué mide, por cámara: qué video llega (códec, tamaño, cuadros por segundo, según el reproductor), cuántas fotos se
toman y cuántas son distintas (si el video se congela), cortes, personas por cuadro, su tamaño y confianza, postura, y
cuánto tarda la IA por cuadro. Del procesador: lo que gasta el navegador (decodificar con su WASM, dibujar y las fotos)
y lo que gasta tomar las fotos, contra lo que cuesta nuestro camino. Con `--comparar` abre además la misma cámara por
nuestro camino (FLV y si no HLS, con OpenCV) y le pasa la misma IA: misma cámara, mismo momento, los dos caminos.

En la máquina (Session Manager), una vez (como root; instala el navegador y sus librerías en /var/lib/vigia/ezopen, ~400
MB, no toca el análisis):

    curl -fsSL https://raw.githubusercontent.com/santiagcaceres/vigia/main/tools/ezopen_prueba.py -o /tmp/ezopen_prueba.py
    sudo /opt/vigia/.venv/bin/python /tmp/ezopen_prueba.py --preparar

La prueba (como vigia, con prioridad baja: las cámaras de los clientes van primero):

    sudo -u vigia -H bash -c 'cd /opt/vigia && .venv/bin/python /tmp/ezopen_prueba.py --camaras 7,29 --minutos 5 --comparar'

`--codigo` pide por teclado el código de verificación del grabador (si tiene el cifrado prendido; no queda guardado),
`--calidad main`, `--fps 5`, `--ezuikit 8.2.7` (solo esa versión del reproductor; si no se dice, prueba la 9.0.26 y,
si el video no arranca, la 8.2.7), `--plantilla pcLive`, `--captura sdk`
(la foto la saca el reproductor, al tamaño original del video). El resultado queda en pantalla y en
/var/lib/vigia/ezopen/resultado.txt (y .json), sin claves ni links. Para borrar todo: `sudo rm -rf /var/lib/vigia/ezopen`.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import getpass
import glob
import hashlib
import http.server
import io
import json
import os
import queue
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path


def _repo() -> Path:
    here = Path(__file__).resolve().parents[1]
    for cand in (here, Path("/opt/vigia")):
        if (cand / "core" / "detectors.py").exists():
            return cand
    return here


ROOT = _repo()
sys.path.insert(0, str(ROOT))
BASE = Path(os.getenv("VIGIA_EZOPEN_DIR") or "/var/lib/vigia/ezopen")
PY_DIR, BROWSERS = BASE / "py", BASE / "navegador"
sys.path.append(str(PY_DIR))  # Playwright va aparte del programa del análisis (al final: no tapa nada del análisis)

PLAYWRIGHT = "1.63.0"
# el reproductor (ezuikit-js de npm, licencia ISC), con la huella que publica npm
EZUIKIT = {
    "8.2.7": "sha512-ftVynIS62/y3KjSL5NPIC2kNjxj8maWRGIV/BiQlvRxO41FcHyDgABU3HzGCgVvzyXkqV18GJRyZojTpKXGs5Q==",
    "9.0.26": "sha512-Q2gRq5LKu+bXX/lw/pbMeiqO04iltvPklgaJbaQSGWSjpO6VtBXB0o4xbegr7WcuhydhqcSTEXxU33OioP2Z+g==",
}
EZUIKIT_ORDER = ("9.0.26", "8.2.7")  # la 9 cargó su decodificador en la prueba local; la 8 es la del proyecto abierto
# los tiempos: el reproductor arranca (5 s), el navegador reproduce SIN fotos (15 s: lo que cuesta solo decodificar y
# dibujar), empiezan las fotos y la IA (10 s que no se cuentan) y recién ahí se mide
SETTLE_S, VIEW_S, CAPTURE_WARM_S = 5, 15, 10
STALL_S = 3.0  # sin una foto distinta en este rato = el video se cortó
MAX_W = 1280

PLAYER_HTML = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Prueba EZOPEN</title>
<script>
window.__logs = [];
["log", "info", "warn", "error"].forEach(function (lv) {
  var o = console[lv].bind(console);
  console[lv] = function () {
    try { window.__logs.push(lv + ": " + Array.prototype.map.call(arguments, String).join(" ").slice(0, 200)); } catch (e) {}
    if (window.__logs.length > 200) window.__logs.shift();
    o.apply(null, arguments);
  };
});
window.addEventListener("error", function (e) { window.__logs.push("error: " + e.message); });
window.__state = {playing: false, error: null, info: null, started: Date.now()};
</script>
<style>html, body {margin: 0; padding: 0; background: #000; overflow: hidden} #v {width: 100vw; height: 100vh}</style>
</head><body><div id="v"></div>
<script>
(async function () {
  var n = new URLSearchParams(location.search).get("n");
  var s = await (await fetch("/sesion/" + n)).json();
  var base = "/ez/" + s.ez;  // la versión del reproductor que toca
  await new Promise(function (ok) { var sc = document.createElement("script"); sc.src = base + "/ezuikit.js";
    sc.onload = ok; sc.onerror = ok; document.head.appendChild(sc); });
  if (!window.EZUIKit) { window.__state.error = "no cargó el reproductor (ezuikit.js)"; return; }
  if (!window.crossOriginIsolated) console.warn("sin crossOriginIsolated: el decodificador no tiene SharedArrayBuffer");
  try {
    var p = new EZUIKit.EZUIKitPlayer({
      id: "v", accessToken: s.token, url: s.url, template: s.template || "simple",
      width: s.width || window.innerWidth, height: s.height || window.innerHeight,
      staticPath: base + "/ezuikit_static", env: {domain: s.domain},
      handleSuccess: function () { window.__state.playing = true; },
      handleError: function (e) { try { window.__state.error = JSON.stringify(e).slice(0, 300); }
                                  catch (x) { window.__state.error = String(e); } }
    });
    window.__player = p;
    try {
      var EV = (EZUIKit.EZUIKitPlayer.EVENTS || {});
      if (EV.videoInfo && p.eventEmitter) p.eventEmitter.on(EV.videoInfo, function (i) { window.__state.info = i; });
    } catch (e) { console.warn("sin el evento videoInfo: " + e); }
  } catch (e) { window.__state.error = String((e && e.message) || e); }
})();
</script></body></html>
"""

# un reproductor de mentira para probar la herramienta sin Hik-Connect (--simulado): dibuja un video local en un canvas
FAKE_EZUIKIT = """
window.EZUIKit = {EZUIKitPlayer: function (o) {
  var box = document.getElementById(o.id), c = document.createElement("canvas"), v = document.createElement("video");
  c.width = o.width; c.height = o.height; box.appendChild(c);
  v.src = "/falso/video.webm"; v.muted = true; v.loop = true; v.playsInline = true;
  var g = c.getContext("2d"), self = this, sent = false;
  this.eventEmitter = {h: {}, on: function (k, f) { this.h[k] = f; }};
  this.resize = function (w, h) { c.width = w; c.height = h; };
  this.capturePicture = function (name, cb) { cb(c.toDataURL("image/jpeg", 0.92)); };
  function draw() {
    if (v.readyState >= 2) {
      g.drawImage(v, 0, 0, c.width, c.height);
      if (!sent) { sent = true; o.handleSuccess && o.handleSuccess();
        var f = self.eventEmitter.h.videoInfo; f && f({videoFormatName: "VP8", width: v.videoWidth, height: v.videoHeight, frameRate: 10}); }
    }
    requestAnimationFrame(draw);
  }
  v.play().then(draw, function (e) { o.handleError && o.handleError({msg: String(e)}); });
}};
window.EZUIKit.EZUIKitPlayer.EVENTS = {videoInfo: "videoInfo"};
"""

SECRET_RE = re.compile(r"ezopen://\S+|\bat\.[A-Za-z0-9.\-]{8,}|\bra\.[A-Za-z0-9.\-]{8,}|https?://\S+\?\S+")


def tapar(text: str, secrets: list[str]) -> str:
    """Saca tokens, links y códigos de un texto (los registros del reproductor pueden traerlos)."""
    text = str(text)
    for s in secrets:
        if s and len(s) >= 4:
            text = text.replace(s, "«…»")
    return SECRET_RE.sub("«…»", text)


def num(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


# ---------------------------------------------------------------- preparar (una vez, como root)
def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("·", " ".join(cmd[:6]) + (" …" if len(cmd) > 6 else ""), flush=True)
    return subprocess.run(cmd, check=kw.pop("check", True), **kw)


def bajar_ezuikit(version: str) -> Path:
    """El reproductor de npm (ezuikit-js), comprobando la huella que publica npm."""
    import httpx

    dest = BASE / f"ezuikit-{version}"
    if (dest / "ezuikit.js").exists():
        return dest
    if version not in EZUIKIT:
        raise SystemExit(f"Versión del reproductor sin huella conocida: {version} (usar {', '.join(EZUIKIT)})")
    print(f"· bajando el reproductor ezuikit-js {version} de npm…", flush=True)
    r = httpx.get(f"https://registry.npmjs.org/ezuikit-js/-/ezuikit-js-{version}.tgz", timeout=180,
                  follow_redirects=True)
    r.raise_for_status()
    algo, want = EZUIKIT[version].split("-", 1)
    got = base64.b64encode(hashlib.new(algo, r.content).digest()).decode()
    if got != want:
        raise SystemExit("La huella del reproductor bajado no coincide con la de npm: no se usa")
    tmp = dest.with_name(dest.name + ".bajando")
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tar:
        for m in tar.getmembers():
            name = Path(m.name)
            if not (m.isfile() or m.isdir()) or name.is_absolute() or ".." in name.parts or name.parts[:1] != ("package",):
                continue
            target = tmp.joinpath(*name.parts[1:])
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return dest


def preparar() -> None:
    if os.geteuid() != 0:
        raise SystemExit("--preparar va con sudo: instala las librerías del sistema que usa el navegador")
    BASE.mkdir(parents=True, exist_ok=True)
    run([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "--target", str(PY_DIR),
         f"playwright=={PLAYWRIGHT}"])
    env = {**os.environ, "PYTHONPATH": str(PY_DIR), "PLAYWRIGHT_BROWSERS_PATH": str(BROWSERS)}
    r = run([sys.executable, "-m", "playwright", "install", "--with-deps", "--only-shell", "chromium"], env=env,
            check=False)
    if r.returncode:
        run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], env=env)
    for v in EZUIKIT_ORDER:
        bajar_ezuikit(v)
    if shutil.which("id") and subprocess.run(["id", "vigia"], capture_output=True, check=False).returncode == 0:
        run(["chown", "-R", "vigia:vigia", str(BASE)])
    size = subprocess.run(["du", "-sh", str(BASE)], capture_output=True, text=True, check=False).stdout.split()[0]
    print(f"\nListo: {BASE} ({size}). Ahora la prueba, como vigia (ver la ayuda: --help).")


# ---------------------------------------------------------------- el servidor y la máquina
def env_file(path: str) -> dict:
    out = {}
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"')
    except OSError:
        pass
    return out


def servidor_y_token(a) -> tuple[str, str]:
    server = a.servidor or os.getenv("VIGIA_SERVER") or env_file("/etc/vigia/maquina.env").get("VIGIA_SERVER")
    token = os.getenv("VIGIA_AGENT_TOKEN")
    if not token:
        files = sorted(glob.glob("/var/lib/vigia/proceso-*/token-maquina*"),
                       key=lambda p: int(re.sub(r"\D", "", p.split("proceso-")[1].split("/")[0]) or 0))
        for f in reversed(files):  # la última parte (suele ser la que tiene menos cámaras)
            try:
                token = Path(f).read_text(encoding="utf-8").strip()
                break
            except OSError:
                continue
    if not server or not token:
        raise SystemExit("No encontré el servidor o el token de la máquina (¿se corre como vigia en la máquina?)")
    return server.rstrip("/"), token


class Servidor:
    def __init__(self, url: str, token: str):
        import httpx

        self.http = httpx.Client(base_url=url, headers={"X-Agent-Token": token}, timeout=40)

    def _post(self, path: str, body: dict) -> dict:
        r = self.http.post(path, json=body)
        if r.status_code >= 400:
            try:
                why = r.json().get("detail")
            except ValueError:
                why = r.text[:200]
            raise RuntimeError(f"HTTP {r.status_code}: {why}")
        return r.json()

    def ezopen(self, cam_id: int, quality: str, code: str | None) -> dict:
        return self._post(f"/api/agent/cameras/{cam_id}/ezopen", {"quality": quality, **({"code": code} if code else {})})

    def stream_url(self, cam_id: int, protocol: str, quality: str) -> str:
        return self._post(f"/api/agent/cameras/{cam_id}/stream-url",
                          {"kind": "live", "protocol": protocol, "quality": quality, "prueba": True})["url"]


# ---------------------------------------------------------------- la página local (el reproductor)
class Sitio:
    """Sirve en 127.0.0.1 la página del reproductor, sus archivos y la sesión de cada cámara, con las cabeceras que
    necesita su decodificador (SharedArrayBuffer: la página tiene que estar «aislada»)."""

    def __init__(self, fake_video: Path | None, coep: str):
        self.sessions: dict[int, dict] = {}
        self.versions: dict[str, Path] = {}  # versión del reproductor → su carpeta
        site = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", coep)
                self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/player.html"):
                    return self._send(200, PLAYER_HTML.encode(), "text/html; charset=utf-8")
                if path.startswith("/sesion/"):
                    s = site.sessions.get(int(path.rsplit("/", 1)[1] or -1))
                    return self._send(200 if s else 404, json.dumps(s or {}).encode(), "application/json")
                if path.startswith("/ez/"):
                    version, _, rel = path[len("/ez/"):].partition("/")
                    if version == "falso" and rel == "ezuikit.js" and fake_video is not None:
                        return self._send(200, FAKE_EZUIKIT.encode(), "text/javascript")
                    return self._file(site.versions.get(version), rel)
                if path == "/falso/video.webm" and fake_video is not None:
                    return self._send(200, fake_video.read_bytes(), "video/webm")
                return self._send(404, b"", "text/plain")

            def _file(self, root: Path | None, rel: str):
                if root is None:
                    return self._send(404, b"", "text/plain")
                p = (root / rel).resolve()
                if not str(p).startswith(str(root.resolve())) or not p.is_file():
                    return self._send(404, b"", "text/plain")
                ext = p.suffix.lower()
                ctype = {".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json",
                         ".css": "text/css", ".html": "text/html", ".png": "image/png", ".svg": "image/svg+xml",
                         ".gif": "image/gif", ".jpg": "image/jpeg"}.get(ext, "application/octet-stream")
                return self._send(200, p.read_bytes(), ctype)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, name="sitio", daemon=True).start()

    def close(self):
        self.httpd.shutdown()


# ---------------------------------------------------------------- la IA (la misma de las máquinas)
class IA:
    """Detector de personas y postura compartidos (como en las máquinas) y un seguimiento por camino de cada cámara."""

    def __init__(self):
        from core.detectors import build_detector
        from core.pose import build_pose

        model = os.getenv("VIGIA_PERSON_MODEL") or str(ROOT / "models" / "personas.onnx")
        self.detector = build_detector("yolo", model, shared=True)
        self.pose = build_pose()
        self.device = getattr(self.detector, "device", "?")
        import numpy as np

        self.detector.detect(np.zeros((360, 640, 3), np.uint8))  # (la primera pasada por la placa tarda: antes de medir)


class Medida:
    """Lo que vio la IA en un camino de una cámara (a partir del fin del calentamiento)."""

    def __init__(self, ia: IA, label: str):
        from core.tracker import CentroidTracker

        self.ia, self.label = ia, label
        self.tracker = CentroidTracker()
        self.lock = threading.Lock()
        self.reset()
        self.size: tuple[int, int] | None = None
        self.error: str | None = None

    def reset(self):
        self.frames = self.distinct = self.stalls = 0
        self.people: list[int] = []
        self.heights: list[float] = []
        self.confs: list[float] = []
        self.ids: set[int] = set()
        self.pose_looked = self.pose_ok = 0
        self.ms: list[float] = []
        self.get_cpu = 0.0  # segundos de procesador para traer y preparar la imagen (en este proceso)
        self.t0 = time.monotonic()
        self._last_sig = None
        self._last_change = time.monotonic()
        self._stalled = False

    def add(self, frame, ts: float, get_cpu: float = 0.0):
        import cv2

        from core.pose import MIN_PERSON_PX, look, pick

        h, w = frame.shape[:2]
        self.size = (w, h)
        sig = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA)
        now = time.monotonic()
        changed = self._last_sig is None or float(abs(sig.astype("int16") - self._last_sig).mean()) > 0.5
        t = time.perf_counter()
        dets = [d for d in self.ia.detector.detect(frame) if d.label == "persona"]
        tracks = self.tracker.update(dets, ts, frame)
        min_px = MIN_PERSON_PX * h / 360
        looked = len(pick(tracks, min_px=min_px)) if self.ia.pose is not None else 0
        ok = look(self.ia.pose, frame, tracks, min_px=min_px) if looked else 0
        ms = (time.perf_counter() - t) * 1000
        with self.lock:
            self.frames += 1
            self.get_cpu += get_cpu
            if changed:
                self.distinct += 1
                self._last_change, self._stalled = now, False
            elif not self._stalled and now - self._last_change > STALL_S:
                self.stalls, self._stalled = self.stalls + 1, True
            self._last_sig = sig.astype("int16")
            self.people.append(len(dets))
            self.heights += [(d.bbox[3] - d.bbox[1]) / h * 100 for d in dets]
            self.confs += [d.conf for d in dets]
            self.ids |= {tr.id for tr in tracks}
            self.pose_looked += looked
            self.pose_ok += ok
            self.ms.append(ms)

    def summary(self) -> dict:
        with self.lock:
            dur = max(1e-6, time.monotonic() - self.t0)
            return {
                "camino": self.label, "error": self.error, "tamano": list(self.size) if self.size else None,
                "fotos_por_s": self.frames / dur, "distintas_por_s": self.distinct / dur, "cortes": self.stalls,
                "personas_por_cuadro": statistics.fmean(self.people) if self.people else 0.0,
                "personas_max": max(self.people) if self.people else 0,
                "cuadros_con_gente_pct": 100 * sum(p > 0 for p in self.people) / max(1, len(self.people)),
                "alto_medio_pct": statistics.fmean(self.heights) if self.heights else 0.0,
                "confianza_media": statistics.fmean(self.confs) if self.confs else 0.0,
                "personas_seguidas": len(self.ids),
                "postura_pct": 100 * self.pose_ok / self.pose_looked if self.pose_looked else None,
                "ia_ms_por_cuadro": statistics.median(self.ms) if self.ms else 0.0,
                "traer_procesadores": self.get_cpu / dur,
                "segundos": dur,
            }


# ---------------------------------------------------------------- nuestro camino (para comparar)
class Nuestro(threading.Thread):
    """La misma cámara por el link de siempre (FLV y si no HLS), con OpenCV y un hilo de decodificación (como las
    máquinas cuando no usan la placa), eligiendo los cuadros por el reloj del video."""

    def __init__(self, med: Medida, open_url, fps: float, stop: threading.Event):
        super().__init__(name=f"nuestro-{med.label}", daemon=True)
        self.med, self.open_url, self.fps, self.stop_ev = med, open_url, fps, stop

    def run(self):
        import cv2

        from agent.worker import open_video
        from core.imagen import pixel_aspect, square_pixels

        cap, why = None, []
        for proto in ("flv", "hls"):
            try:
                url = self.open_url(proto)
            except Exception as exc:  # noqa: BLE001
                why.append(f"{proto}: {exc}")
                continue
            c = open_video(url, threads=1)
            ok, frame = (c.read() if c.isOpened() else (False, None))
            if ok and frame is not None:
                cap = c
                self.med.label = f"nuestro ({proto.upper()})"
                break
            c.release()
            why.append(f"{proto}: abre el link pero no se pudo leer el video" if c.isOpened() else f"{proto}: no abrió")
        if cap is None:
            self.med.error = "; ".join(why)[:300]
            return
        sar = pixel_aspect(cap)
        is_file = os.path.exists(str(url))  # (--simulado: un archivo, que se lee a la velocidad del video y en bucle)
        step, last, t_ref = 1.0 / self.fps, -1e9, time.monotonic()
        pts0 = wall0 = None
        # el reloj del video; si no avanza (algunos vivos no lo informan), la cuenta de cuadros (como MediaClock)
        vfps = cap.get(cv2.CAP_PROP_FPS) or 0
        vfps = vfps if 1 <= vfps <= 60 else 15.0
        grabs, raw_prev, stuck, by_count = 0, -1.0, 0, False
        try:
            while not self.stop_ev.is_set():
                c0 = time.thread_time()
                if not cap.grab():
                    if is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        last, pts0, grabs, raw_prev = -1e9, None, 0, -1.0
                        continue
                    time.sleep(0.05)
                    if time.monotonic() - t_ref > 20:
                        self.med.error = "el video dejó de llegar"
                        break
                    continue
                t_ref = time.monotonic()
                grabs += 1
                raw = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0) / 1000
                if not by_count:
                    stuck = 0 if raw > raw_prev else stuck + 1
                    raw_prev = max(raw_prev, raw)
                    by_count = stuck >= 30
                pts = grabs / vfps if by_count else raw
                if pts0 is None:
                    pts0, wall0 = pts, time.monotonic()
                ahead = (pts - pts0) - (time.monotonic() - wall0)
                if ahead > 0.3:  # (un archivo, o una ráfaga adelantada: al ritmo del video)
                    time.sleep(min(ahead, 0.5))
                if pts - last < step * 0.95 and pts >= last:
                    self.med.get_cpu += time.thread_time() - c0
                    continue
                last = pts
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    continue
                if sar:
                    frame = square_pixels(frame, sar, shrink=True)
                self.med.add(frame, time.monotonic(), time.thread_time() - c0)
        finally:
            cap.release()


# ---------------------------------------------------------------- el procesador
def _ticks(pid: int) -> int:
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(f[11]) + int(f[12])  # utime + stime
    except (OSError, IndexError, ValueError):
        return 0


def _descendants(root: int) -> list[tuple[int, str]]:
    kids: dict[int, list[int]] = {}
    names: dict[int, str] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            raw = (d / "stat").read_text()
            names[int(d.name)] = raw.split("(", 1)[1].rsplit(")", 1)[0]
            kids.setdefault(int(raw.rsplit(")", 1)[1].split()[1]), []).append(int(d.name))
        except (OSError, IndexError, ValueError):
            continue
    out, todo = [], list(kids.get(root, []))
    while todo:
        p = todo.pop()
        out.append((p, names.get(p, "?")))
        todo += kids.get(p, [])
    return out


class Procesador:
    """Procesador gastado: el navegador (y el programa que lo maneja), este proceso y la máquina entera."""

    HZ = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100

    def snap(self) -> dict:
        nav = drv = 0
        for pid, name in _descendants(os.getpid()):
            t = _ticks(pid)
            if name.startswith("node"):
                drv += t
            else:
                nav += t
        tm = os.times()
        try:
            cpu = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
            busy, total = sum(cpu) - cpu[3] - (cpu[4] if len(cpu) > 4 else 0), sum(cpu)
        except (OSError, ValueError):
            busy = total = 0
        return {"t": time.monotonic(), "nav": nav / self.HZ, "drv": drv / self.HZ, "yo": tm.user + tm.system,
                "busy": busy / self.HZ, "total": total / self.HZ}

    @staticmethod
    def delta(a: dict, b: dict) -> dict:
        dur = max(1e-6, b["t"] - a["t"])
        cores = os.cpu_count() or 1
        total = b["total"] - a["total"]
        return {"navegador": (b["nav"] - a["nav"]) / dur, "manejo_navegador": (b["drv"] - a["drv"]) / dur,
                "este_proceso": (b["yo"] - a["yo"]) / dur,
                "maquina": (b["busy"] - a["busy"]) / total * cores if total > 0 else None, "nucleos": cores}


def gpu() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=False).stdout.strip().splitlines()[0]
        u, m = [x.strip() for x in out.split(",")]
        return f"placa {u} %, {num(float(m) / 1024, 1)} GB"
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


# ---------------------------------------------------------------- una cámara en el navegador
class Camara:
    def __init__(self, cam_id: int, n: int, sess: dict, med: Medida):
        self.id, self.n, self.sess, self.med = cam_id, n, sess, med
        self.name = f"{sess.get('client') or ''} · {sess.get('camera') or cam_id}".strip(" ·")
        self.page = None
        self.box = None
        self.info: dict | None = None
        self.q: queue.Queue = queue.Queue(maxsize=2)
        self.dropped = 0
        self.reconnects = 0
        self.player_errors: list[str] = []
        self.next_due = 0.0
        self.capture_ms: list[float] = []
        self.nuestro: Medida | None = None  # (--comparar) la misma cámara por nuestro camino
        self.version = ""  # la del reproductor que anduvo
        self.last_reopen = 0.0


JS_BOX = """() => { const cs = [...document.querySelectorAll('#v canvas, #v video')].map(c => {
  const r = c.getBoundingClientRect(); return {x: r.x, y: r.y, width: r.width, height: r.height}; })
  .filter(r => r.width > 80 && r.height > 60); cs.sort((a, b) => b.width * b.height - a.width * a.height);
  return cs[0] || null; }"""
JS_SDK = """() => new Promise(res => { const t = setTimeout(() => res(null), 4000);
  try { window.__player.capturePicture('default', d => { clearTimeout(t);
    res(typeof d === 'string' ? d : (d && (d.base64 || (d.data && d.data.base64))) || null); }); }
  catch (e) { clearTimeout(t); res(null); } })"""


def size_for(info: dict | None, fallback: tuple[int, int]) -> tuple[int, int]:
    """El tamaño de la página: el del video (los «1080p lite» de píxeles 2:1, a 16:9), a lo sumo 1280 de ancho."""
    try:
        w, h = int(info.get("width") or 0), int(info.get("height") or 0)
    except (AttributeError, TypeError, ValueError):
        w = h = 0
    if w < 160 or h < 90:
        return fallback
    if h > w:  # (960x1088, 960x1080…: píxeles 2:1)
        h = round(w * 9 / 16)
    if w > MAX_W:
        w, h = MAX_W, round(h * MAX_W / w)
    return w - w % 2, h - h % 2


def analizar(cam: Camara, stop: threading.Event):
    import cv2
    import numpy as np

    while not stop.is_set():
        try:
            data, ts = cam.q.get(timeout=0.5)
        except queue.Empty:
            continue
        c0 = time.thread_time()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        cam.med.add(frame, ts, time.thread_time() - c0)


def main() -> None:
    p = argparse.ArgumentParser(description="Prueba: cámaras de Hik-Connect con el reproductor EZOPEN y nuestra IA")
    p.add_argument("--preparar", action="store_true", help="instala el navegador y el reproductor (una vez, con sudo)")
    p.add_argument("--camaras", default="", help="ids de nuestras cámaras por Hik-Connect, separados por coma")
    p.add_argument("--minutos", type=float, default=5.0)
    p.add_argument("--fps", type=float, default=5.0, help="fotos por segundo por cámara (las máquinas analizan 5)")
    p.add_argument("--calidad", choices=("sub", "main"), default="sub")
    p.add_argument("--codigo", action="store_true", help="pide el código de verificación del grabador (cifrado)")
    p.add_argument("--comparar", action="store_true", help="la misma cámara también por nuestro camino (FLV/HLS)")
    p.add_argument("--ezuikit", default=None, choices=tuple(EZUIKIT),
                   help="solo esta versión del reproductor (si no: la 9.0.26 y, si no arranca, la 8.2.7)")
    p.add_argument("--plantilla", default="simple", help="plantilla del reproductor (simple: solo el video)")
    p.add_argument("--captura", choices=("pantalla", "sdk"), default="pantalla")
    p.add_argument("--coep", default="credentialless", help="cabecera Cross-Origin-Embedder-Policy de la página")
    p.add_argument("--servidor", default=None)
    p.add_argument("--chromium", default=os.getenv("VIGIA_CHROMIUM"), help="(otro navegador, para probar)")
    p.add_argument("--simulado", type=Path, default=None, help="(prueba de la herramienta: un video .webm local)")
    p.add_argument("--salida", type=Path, default=BASE)
    a = p.parse_args()
    if a.preparar:
        return preparar()
    ids = [int(x) for x in re.split(r"[,\s]+", a.camaras.strip()) if x.isdigit()]
    if not ids:
        raise SystemExit("Decime qué cámaras: --camaras 7,29 (ids de nuestras cámaras por Hik-Connect)")
    try:
        os.nice(10)  # las cámaras de los clientes van primero (el navegador hereda la prioridad)
    except OSError:
        pass
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(BROWSERS))
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise SystemExit(f"Falta Playwright: correr antes `sudo {sys.executable} {__file__} --preparar`") from None

    code = getpass.getpass("Código de verificación del grabador (no se muestra ni se guarda): ").strip() if a.codigo else None
    secrets: list[str] = [code or ""]
    srv = None
    if a.simulado is None:
        url, token = servidor_y_token(a)
        srv = Servidor(url, token)
        secrets.append(token)
    versions = ["falso"] if a.simulado else [a.ezuikit] if a.ezuikit else list(EZUIKIT_ORDER)
    print(f"Prueba EZOPEN: {len(ids)} cámara(s), {num(a.minutos, 1)} min, {num(a.fps, 1)} fotos/s, reproductor "
          f"{'simulado' if a.simulado else 'ezuikit ' + ' o '.join(versions)}, captura {a.captura}", flush=True)
    print("Cargando la IA…", flush=True)
    ia = IA()
    print(f"IA en {ia.device}", flush=True)

    def session(cid: int) -> dict:
        if srv is None:
            return {"url": "falso", "token": "falso", "domain": "https://falso", "camera": f"simulada {cid}", "client": ""}
        s = srv.ezopen(cid, a.calidad, code)
        secrets.extend([s.get("token") or "", s.get("url") or ""])
        return s

    cams: list[Camara] = []
    for n, cid in enumerate(ids):
        try:
            s = session(cid)
        except Exception as exc:  # noqa: BLE001
            print(f"✘ cámara {cid}: {tapar(exc, secrets)}", flush=True)
            continue
        s["template"], s["ez"] = a.plantilla, versions[0]
        cams.append(Camara(cid, n, s, Medida(ia, "EZOPEN")))
    if not cams:
        raise SystemExit("Ninguna cámara dio sesión EZOPEN")

    site = Sitio(a.simulado, a.coep)
    if not a.simulado:
        for v in versions:
            site.versions[v] = bajar_ezuikit(v)
    stop = threading.Event()
    prev_sess = {c.n: dict(c.sess) for c in cams}
    for c in cams:
        site.sessions[c.n] = {**c.sess, "width": 960, "height": 540}
    proc = Procesador()
    nuestros: list[Nuestro] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=a.chromium or None, args=[
            "--autoplay-policy=no-user-gesture-required", "--mute-audio", "--enable-unsafe-swiftshader",
            "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows", "--no-first-run"])

        def abrir(c: Camara, w: int, h: int):
            if c.page is not None:
                with contextlib.suppress(Exception):
                    c.page.close()
            site.sessions[c.n] = {**c.sess, "width": w, "height": h}
            c.page = browser.new_page(viewport={"width": w, "height": h})
            c.page.goto(f"http://127.0.0.1:{site.port}/player.html?n={c.n}", wait_until="load", timeout=60000)
            c.box = None

        def hay_imagen(c: Camara) -> bool:
            """¿Ya se ve video en la página? (por si el reproductor no avisa que arrancó)"""
            import cv2
            import numpy as np

            try:
                box = c.page.evaluate(JS_BOX)
                if not box:
                    return False
                img = cv2.imdecode(np.frombuffer(c.page.screenshot(type="jpeg", clip=box), np.uint8), cv2.IMREAD_GRAYSCALE)
                return img is not None and float(img.std()) > 8
            except Exception:  # noqa: BLE001
                return False

        def esperar(c: Camara, limit: float) -> dict:
            """Hasta que el reproductor dice qué video llega (o da error). Si dice que anda pero no informa el video,
            se esperan 8 s más y se sigue igual; si no dice nada pero ya se ve imagen, también."""
            t0 = time.monotonic()
            end, since, st, last_look = t0 + limit, None, {}, t0
            while time.monotonic() < end:
                try:
                    st = c.page.evaluate("() => window.__state") or {}
                except Exception:  # noqa: BLE001 - la página todavía cargando
                    st = {}
                if st.get("error") or st.get("info"):
                    break
                if st.get("playing"):
                    since = since or time.monotonic()
                    if time.monotonic() - since > 8:
                        break
                elif time.monotonic() - t0 > 12 and time.monotonic() - last_look > 4:
                    last_look = time.monotonic()
                    if hay_imagen(c):
                        st = {**st, "playing": True}
                        print(f"  ({c.name}: el reproductor no avisó, pero ya se ve imagen)", flush=True)
                        break
                time.sleep(0.5)
            return st

        for c in cams:
            print(f"· {c.name}: abriendo el reproductor…", flush=True)
            abrir(c, 960, 540)
        for c in cams:
            ok = False
            for k, v in enumerate(versions):
                if k:  # la versión anterior no arrancó el video: se prueba la otra
                    print(f"· {c.name}: pruebo el reproductor {v}…", flush=True)
                    c.sess["ez"] = v
                    abrir(c, 960, 540)
                st = esperar(c, 60)
                if not st.get("error") and (st.get("playing") or st.get("info")):
                    ok, c.version = True, v
                    break
                try:
                    logs = c.page.evaluate("() => window.__logs.slice(-12)") or []
                except Exception:  # noqa: BLE001
                    logs = []
                c.med.error = tapar(st.get("error") or "el video no arrancó en 60 s", secrets)
                print(f"✘ {c.name} (reproductor {v}): {c.med.error}", flush=True)
                for line in logs:
                    print("    " + tapar(line, secrets)[:200].replace("%c", ""), flush=True)
            if not ok:
                continue
            c.med.error = None
            c.info = st.get("info")
            w, h = size_for(c.info, (960, 540))
            if (w, h) != (960, 540):
                abrir(c, w, h)  # al tamaño del video: se vuelve a abrir (más simple y seguro que achicarlo en vivo)
                st = esperar(c, 60)
                c.info = st.get("info") or c.info
            i = c.info or {}
            print(f"✔ {c.name}: anda (reproductor {c.version}) · {i.get('videoFormatName') or '?'} "
                  f"{i.get('width') or '?'}x{i.get('height') or '?'} a {i.get('frameRate') or '?'} cuadros/s · página "
                  f"{w}x{h}", flush=True)
            if a.comparar and srv is not None:
                med2 = Medida(ia, "nuestro")
                c.nuestro = med2
                t = Nuestro(med2, lambda proto, cid=c.id: srv.stream_url(cid, proto, a.calidad), a.fps, stop)
                nuestros.append(t)
                t.start()
            elif a.comparar and a.simulado is not None:
                med2 = Medida(ia, "nuestro")
                c.nuestro = med2
                t = Nuestro(med2, lambda proto: str(a.simulado), a.fps, stop)
                nuestros.append(t)
                t.start()
        live = [c for c in cams if c.med.error is None]
        if not live:
            browser.close()
            site.close()
            raise SystemExit("No arrancó ninguna cámara en el reproductor (ver los mensajes de arriba)")
        workers = [threading.Thread(target=analizar, args=(c, stop), name=f"ia-{c.id}", daemon=True) for c in live]
        for t in workers:
            t.start()

        # el navegador solo reproduciendo (sin fotos ni IA): lo que cuesta decodificar el video y dibujarlo
        print(f"· {VIEW_S} s solo reproduciendo (sin fotos), para separar lo que cuesta decodificar…", flush=True)
        time.sleep(SETTLE_S)
        v0 = proc.snap()
        time.sleep(VIEW_S)
        view_cpu = proc.delta(v0, proc.snap())
        start = time.monotonic()
        warm_end, end = start + CAPTURE_WARM_S, start + CAPTURE_WARM_S + a.minutos * 60
        base_cpu, warm_done, last_print, last_check = None, False, start, start
        step = 1.0 / a.fps
        for c in live:
            c.next_due = start + c.n * step / max(1, len(live))
        try:
            while time.monotonic() < end:
                now = time.monotonic()
                if not warm_done and now >= warm_end:
                    warm_done = True
                    for c in live:
                        c.med.reset()
                        c.dropped = 0
                        c.capture_ms.clear()
                        if c.nuestro is not None:
                            c.nuestro.reset()
                    base_cpu = proc.snap()
                    print("— empieza la medición —", flush=True)
                c = min(live, key=lambda x: x.next_due)
                if c.next_due > now:
                    time.sleep(min(0.05, c.next_due - now))
                    continue
                c.next_due = max(c.next_due + step, now)
                t0, c0 = time.perf_counter(), time.thread_time()
                data = None
                try:
                    if a.captura == "sdk":
                        d = c.page.evaluate(JS_SDK)
                        data = base64.b64decode(d.split(",", 1)[1] if d and "," in d else d) if d else None
                    else:
                        if c.box is None:
                            c.box = c.page.evaluate(JS_BOX)
                        data = c.page.screenshot(type="jpeg", quality=90, clip=c.box) if c.box else \
                            c.page.screenshot(type="jpeg", quality=90)
                except Exception as exc:  # noqa: BLE001
                    c.player_errors.append(tapar(exc, secrets)[:160])
                    c.box = None
                c.capture_ms.append((time.perf_counter() - t0) * 1000)
                if data:
                    try:
                        c.q.put_nowait((data, time.monotonic()))
                    except queue.Full:
                        c.dropped += 1
                    c.med.get_cpu += time.thread_time() - c0
                if now - last_check > 5:  # ¿se cayó el reproductor? → sesión nueva y se vuelve a abrir
                    last_check = now
                    for x in live:
                        try:
                            err = x.page.evaluate("() => window.__state.error")
                        except Exception as exc:  # noqa: BLE001
                            err = str(exc)
                        if err and now - x.last_reopen > 30:  # (a lo sumo cada 30 s)
                            x.last_reopen = now
                            x.player_errors.append(tapar(err, secrets)[:160])
                            x.reconnects += 1
                            print(f"↻ {x.name}: el reproductor dio error, vuelvo a abrir ({tapar(err, secrets)[:120]})",
                                  flush=True)
                            try:
                                x.sess = {**session(x.id), "template": a.plantilla, "ez": x.version or versions[0]}
                            except Exception as exc:  # noqa: BLE001
                                x.sess = prev_sess[x.n]
                                print(f"  sin sesión nueva: {tapar(exc, secrets)}", flush=True)
                            abrir(x, *size_for(x.info, (960, 540)))
                if now - last_print > 15:
                    last_print = now
                    parts = []
                    for x in live:
                        sm = x.med.summary()
                        parts.append(f"{x.name}: {num(sm['fotos_por_s'], 1)} fotos/s ({num(sm['distintas_por_s'], 1)} "
                                     f"distintas), {num(sm['personas_por_cuadro'], 1)} personas")
                    snap = proc.delta(base_cpu, proc.snap()) if base_cpu else None
                    extra = f" · navegador {num(snap['navegador'])} procesadores" if snap else " (calentando)"
                    print("  " + " | ".join(parts) + extra, flush=True)
        except KeyboardInterrupt:
            print("Cortado: informo lo medido hasta ahora", flush=True)
        final_cpu = proc.snap()
        stop.set()
        g = gpu()
        browser.close()
    site.close()
    for t in nuestros:
        t.join(5)

    cpu = proc.delta(base_cpu or final_cpu, final_cpu) if base_cpu else None
    out = {"camaras": [], "procesador": cpu, "procesador_solo_reproducir": view_cpu, "placa": g, "ia": ia.device,
           "fps": a.fps, "captura": a.captura,
           "reproductor": "simulado" if a.simulado else versions, "minutos": a.minutos}
    lines = ["", "=" * 78, "RESULTADO de la prueba EZOPEN (reproductor de Hikvision en un navegador sin pantalla)", ""]
    for c in cams:
        sm = c.med.summary()
        i = c.info or {}
        cam = {"id": c.id, "nombre": c.name, "video": {k: i.get(k) for k in ("videoFormatName", "width", "height",
                                                                             "frameRate")},
               "reproductor": c.version, "ezopen": sm, "salteadas": c.dropped, "reconexiones": c.reconnects,
               "foto_ms": statistics.median(c.capture_ms) if c.capture_ms else None,
               "errores_reproductor": c.player_errors[-5:]}
        lines.append(f"Cámara {c.id} · {c.name}")
        if sm["error"]:
            lines.append(f"  ✘ EZOPEN no anduvo: {sm['error']}")
        else:
            lines.append(f"  Video que llega: {i.get('videoFormatName') or '?'} {i.get('width') or '?'}x"
                         f"{i.get('height') or '?'} a {i.get('frameRate') or '?'} cuadros/s (según el reproductor "
                         f"{c.version})")
            lines += medida_lines("EZOPEN", sm)
            lines.append(f"    fotos: {num(cam['foto_ms'] or 0, 0)} ms cada una, {c.dropped} salteadas por la IA, "
                         f"{c.reconnects} reconexiones")
        n2 = c.nuestro
        if n2 is not None:
            s2 = n2.summary()
            cam["nuestro"] = s2
            if s2["error"] and not s2["fotos_por_s"]:
                lines.append(f"  ✘ Nuestro camino no anduvo: {tapar(s2['error'], secrets)}")
            else:
                lines += medida_lines(s2["camino"], s2)
        out["camaras"].append(cam)
        lines.append("")
    if cpu:
        n_ok = max(1, sum(1 for c in cams if not c.med.error))
        nav = cpu["navegador"] + cpu["manejo_navegador"]
        lines.append("Procesador (en procesadores enteros: 0,25 = un cuarto de un procesador)")
        view = view_cpu["navegador"] + view_cpu["manejo_navegador"]
        lines.append(f"  Navegador solo reproduciendo (decodificar y dibujar, sin fotos): {num(view / n_ok)} por cámara")
        lines.append(f"  Navegador reproduciendo y sacando {num(a.fps, 0)} fotos/s: {num(nav)} para {n_ok} cámara(s)"
                     f" = {num(nav / n_ok)} por cámara")
        get = sum(c.med.summary()["traer_procesadores"] for c in cams if not c.med.error)
        lines.append(f"  Tomar las fotos y pasarlas a imagen (este programa): {num(get / n_ok)} por cámara")
        lines.append(f"  → Traer el video por EZOPEN: ~{num((nav + get) / n_ok)} procesadores por cámara")
        ours = [c.nuestro.summary() for c in cams if c.nuestro is not None]
        ours = [s for s in ours if s["fotos_por_s"]]
        if ours:
            lines.append(f"  → Traer el video por nuestro camino (OpenCV, decodificando con el procesador): "
                         f"~{num(statistics.fmean(s['traer_procesadores'] for s in ours))} por cámara")
        lines.append("  Referencia de producción (por RTSP, el video en la placa): leer el video ~0,01-0,03 por "
                     "cámara; todo el análisis de una cámara ~0,05 (30 nov)")
        lines.append(f"  Este programa entero (IA incluida): {num(cpu['este_proceso'])} · máquina entera: "
                     f"{num(cpu['maquina'] or 0, 1)} de {cpu['nucleos']}" + (f" · {g}" if g else ""))
    lines.append(f"IA en {ia.device}; la IA es la misma por los dos caminos (lo que cambia es traer el video).")
    text = "\n".join(lines)
    print(text, flush=True)
    try:
        a.salida.mkdir(parents=True, exist_ok=True)
        (a.salida / "resultado.txt").write_text(text + "\n", encoding="utf-8")
        (a.salida / "resultado.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str),
                                                 encoding="utf-8")
        print(f"\n(guardado en {a.salida / 'resultado.txt'})")
    except OSError as exc:
        print(f"(no pude guardar el resultado: {exc})")


def medida_lines(label: str, sm: dict) -> list[str]:
    pose = f"{num(sm['postura_pct'], 0)} %" if sm["postura_pct"] is not None else "nadie del tamaño para mirarla"
    w, h = sm["tamano"] or ("?", "?")
    return [(f"  {label}: {num(sm['fotos_por_s'], 1)} cuadros/s analizados ({num(sm['distintas_por_s'], 1)} distintos, "
             f"{sm['cortes']} cortes) · imagen {w}x{h}"),
            (f"    personas: {num(sm['personas_por_cuadro'], 2)} por cuadro (máx {sm['personas_max']}, gente en el "
             f"{num(sm['cuadros_con_gente_pct'], 0)} % de los cuadros), alto medio {num(sm['alto_medio_pct'], 0)} % de "
             f"la imagen, confianza {num(sm['confianza_media'])}, {sm['personas_seguidas']} seguidas; postura {pose}"),
            (f"    IA: {num(sm['ia_ms_por_cuadro'], 0)} ms por cuadro · traer la imagen: "
             f"{num(sm['traer_procesadores'], 3)} procesadores (en este programa)")]


if __name__ == "__main__":
    main()
