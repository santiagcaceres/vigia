"""tools/ezopen_prueba.py (2 dic): la prueba del reproductor EZOPEN de Hik-Connect en la máquina. Lo que se puede probar
sin Hik-Connect: que no muestre claves, el tamaño de la página, la página local con sus cabeceras y, si está Playwright
con un navegador (`VIGIA_PW=<carpeta con playwright>`), la prueba entera con un reproductor de mentira."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "ezopen_prueba.py"


def _tool():
    spec = importlib.util.spec_from_file_location("ezopen_prueba", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_muestra_tokens_links_ni_codigos():
    ez = _tool()
    msg = ("falló ezopen://ABCDEF@open.ezviz.com/E1/1.live con at.0123456789abcdef-x y "
           "https://vtm.example/x.flv?token=zzz; el código ABCDEF")
    out = ez.tapar(msg, ["ABCDEF"])
    assert "ABCDEF" not in out and "at.0123" not in out and "token=zzz" not in out and "ezopen://" not in out
    assert "falló" in out


def test_tamano_de_la_pagina_segun_el_video():
    ez = _tool()
    assert ez.size_for({"width": 640, "height": 360}, (960, 540)) == (640, 360)
    assert ez.size_for({"width": 960, "height": 1088}, (960, 540)) == (960, 540)  # píxeles 2:1 → 16:9
    assert ez.size_for({"width": 2560, "height": 1440}, (960, 540)) == (1280, 720)  # a lo sumo 1280 de ancho
    assert ez.size_for(None, (960, 540)) == (960, 540)
    assert ez.size_for({"width": "x"}, (960, 540)) == (960, 540)


def test_la_pagina_local_esta_aislada_y_no_sirve_otros_archivos(tmp_path):
    ez = _tool()
    d = tmp_path / "ezuikit-9.0.26"
    (d / "ezuikit_static").mkdir(parents=True)
    (d / "ezuikit.js").write_text("window.EZUIKit = {};")
    (d / "ezuikit_static" / "a.wasm").write_bytes(b"\0asm")
    (tmp_path / "secreto.txt").write_text("no")
    site = ez.Sitio(None, "credentialless")
    site.versions["9.0.26"] = d
    site.sessions[0] = {"url": "ezopen://x", "token": "t", "domain": "https://d", "ez": "9.0.26"}
    base = f"http://127.0.0.1:{site.port}"
    try:
        r = urllib.request.urlopen(base + "/player.html?n=0")
        assert r.headers["Cross-Origin-Opener-Policy"] == "same-origin"
        assert r.headers["Cross-Origin-Embedder-Policy"] == "credentialless"
        assert b"EZUIKitPlayer" in r.read()
        assert json.loads(urllib.request.urlopen(base + "/sesion/0").read())["ez"] == "9.0.26"
        w = urllib.request.urlopen(base + "/ez/9.0.26/ezuikit_static/a.wasm")
        assert w.headers["Content-Type"] == "application/wasm" and w.read() == b"\0asm"
        for bad in ("/ez/9.0.26/../secreto.txt", "/ez/otra/ezuikit.js", "/sesion/7", "/ez/falso/ezuikit.js"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad)
    finally:
        site.close()


@pytest.mark.skipif(not os.getenv("VIGIA_PW") or not shutil.which("ffmpeg"),
                    reason="VIGIA_PW (carpeta con Playwright para Python) y ffmpeg")
def test_la_prueba_entera_con_un_reproductor_de_mentira(tmp_path):
    """Con un video local en vez de Hik-Connect: abre el reproductor (de mentira) en el navegador sin pantalla, saca
    las fotos, les pasa la IA y la compara con nuestro camino (OpenCV con el mismo video)."""
    video = tmp_path / "v.webm"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10", "-t", "8",
                    "-c:v", "libvpx", str(video)], check=True)
    env = {**os.environ, "PYTHONPATH": os.environ["VIGIA_PW"], "VIGIA_EZOPEN_DIR": str(tmp_path / "ez")}
    env.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/opt/pw-browsers")
    r = subprocess.run([sys.executable, str(TOOL), "--simulado", str(video), "--camaras", "1", "--minutos", "0.15",
                        "--fps", "3", "--comparar", "--salida", str(tmp_path / "out")], env=env, capture_output=True,
                       text=True, timeout=240, check=False)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads((tmp_path / "out" / "resultado.json").read_text())
    cam = res["camaras"][0]
    assert cam["ezopen"]["error"] is None and cam["ezopen"]["fotos_por_s"] > 1.5
    assert cam["ezopen"]["tamano"] == [640, 360] and cam["nuestro"]["fotos_por_s"] > 1
    assert res["procesador"]["navegador"] > 0 and res["procesador_solo_reproducir"]["navegador"] > 0
    assert "Traer el video por EZOPEN" in r.stdout
