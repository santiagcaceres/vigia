"""Actualización de la app de escritorio con un botón.

1. El servidor dice cuál es la última versión publicada (`GET /api/app/update`) y, cuando se pide,
   da un link de descarga que vence en minutos (si el repositorio fuera privado, el token de GitHub
   queda en el servidor).
2. Se baja el .zip, se saca el .exe como `<nombre>.nuevo.exe` y se verifica.
3. Windows no deja borrar un .exe que está corriendo pero sí renombrarlo: el actual pasa a
   `<nombre>.viejo.exe`, el nuevo toma su nombre y se abre. El viejo se borra en el próximo inicio.
`agente.env` (sesión, token de la PC) no se toca: el programa nuevo arranca ya con la sesión.

En Mac (2 dic) la app es una carpeta «Analítica Crítica.app» (en Aplicaciones): se baja el .zip de Mac
(`/api/app/update?plataforma=mac`), se saca la app con `ditto` (respeta los permisos y las firmas, que `zipfile` pierde),
la actual pasa a «Analítica Crítica.viejo.app», la nueva toma su lugar y se abre con `open`. Si macOS la está corriendo
desde un lugar de solo lectura (se abrió desde Descargas sin moverla: «App Translocation»), se avisa que la muevan a
Aplicaciones. Su configuración vive en ~/Library/Application Support (`__main__.home_dir`): no se toca.

Nombre del programa: hasta la 1.21 se llamó `VigiaAgente.exe`. Desde la 1.22 (marca Analítica Crítica) se llama
«Analítica Crítica.exe»: al arrancar, si se llama como antes, se copia con el nombre nuevo, abre la copia y se cierra
(`adopt_name`); la copia borra el viejo. No se renombra en el lugar: el .exe de PyInstaller (un solo archivo) lee sus
módulos de su propio archivo mientras corre, y renombrarlo lo hacía caer en el próximo import (pasó en la 1.22.0). El
.zip sigue trayendo `VigiaAgente.exe` porque las versiones viejas solo saben sacar ese nombre al actualizarse.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx

from .version import VERSION

log = logging.getLogger("vigia.actualizar")
EXE_NAME = "Analítica Crítica.exe"
LEGACY_EXE = "VigiaAgente.exe"  # nombre hasta la 1.21 (y el que trae el .zip, para las versiones viejas)


def parse_version(v: str | None) -> tuple[int, ...] | None:
    """«1.8.0» → (1, 8, 0). Lo que no tenga esa forma («dev», «dev-12») es una versión de desarrollo."""
    m = re.fullmatch(r"v?(\d+(?:\.\d+){0,2})", (v or "").strip())
    return tuple(int(n) for n in m.group(1).split(".")) if m else None


def is_newer(remote: str | None, local: str = VERSION) -> bool:
    """¿La versión publicada es más nueva que la que corre? Una versión de desarrollo siempre ofrece actualizar."""
    r, l_ = parse_version(remote), parse_version(local)
    if r is None:
        return False
    return l_ is None or r > l_


def can_self_update() -> bool:
    """Solo la app armada se reemplaza sola (el .exe de Windows o la .app de Mac); con Python, git pull."""
    if not getattr(sys, "frozen", False):
        return False
    return sys.platform == "win32" or app_bundle() is not None


def current_exe() -> Path:
    return Path(sys.executable).resolve()


def platform_name() -> str:
    """«mac» o «windows»: qué .zip pedirle al servidor."""
    return "mac" if sys.platform == "darwin" else "windows"


def update_query() -> dict:
    """Los parámetros para `/api/app/update`: en Mac se pide el .zip de Mac (sin nada, el servidor da el de Windows,
    como siempre: así las apps de Windows de antes siguen andando)."""
    return {"plataforma": "mac"} if sys.platform == "darwin" else {}


def manual_hint() -> str:
    """Qué hacer si la actualización con el botón no anda."""
    if sys.platform == "darwin":
        return ("bajá la app para Mac desde la web (botón «Descargar la app para Mac») y reemplazá «Analítica Crítica» en "
                "Aplicaciones.")
    return "bajá el .zip de la app desde la web (botón «Descargar la app») y reemplazá el .exe a mano."


def app_bundle() -> Path | None:
    """En Mac, la carpeta «….app» de la app que corre (Contents/MacOS/<programa>); None en Windows o con Python."""
    if not getattr(sys, "frozen", False) or sys.platform != "darwin":
        return None
    exe = current_exe()
    if exe.parent.name == "MacOS" and exe.parent.parent.name == "Contents" and exe.parents[2].suffix == ".app":
        return exe.parents[2]
    return None


def old_bundle(bundle: Path) -> Path:
    """Dónde queda la app anterior de Mac durante una actualización: «X.app» → «X.viejo.app»."""
    return bundle.with_name(bundle.stem + ".viejo.app")


def old_exe(exe: Path) -> Path:
    """Dónde queda el .exe anterior durante una actualización: «X.exe» → «X.viejo.exe»."""
    return exe.with_name(exe.stem + ".viejo.exe")


def adopt_name() -> Path | None:
    """Si el programa todavía se llama VigiaAgente.exe, deja una copia llamada «Analítica Crítica.exe» y la devuelve:
    hay que abrirla y cerrar este proceso (al arrancar, la copia borra el viejo). Así el escritorio muestra el nombre y
    el ícono nuevos. Si ya hay un archivo con el nombre nuevo en la carpeta, no se toca nada (None)."""
    if not can_self_update():
        return None
    exe = current_exe()
    if exe.name.lower() != LEGACY_EXE.lower():
        return None
    new = exe.with_name(EXE_NAME)
    if new.exists():
        return None
    tmp = new.with_name(new.stem + ".copiando.exe")
    try:
        shutil.copyfile(exe, tmp)
        os.replace(tmp, new)
    except OSError as exc:
        log.warning("No se pudo copiar %s como «%s»: %s", exe.name, EXE_NAME, exc)
        try:
            tmp.unlink()
        except OSError:
            pass
        return None
    log.info("El programa ahora se llama «%s»: se abre con ese nombre", EXE_NAME)
    return new


def cleanup_old() -> None:
    """Borra el .exe viejo que dejó una actualización anterior (si ya no está corriendo), o la .app vieja en Mac."""
    if not getattr(sys, "frozen", False):
        return
    if sys.platform == "darwin":
        bundle = app_bundle()
        old = old_bundle(bundle) if bundle is not None else None
        if old is not None and old.exists():
            time.sleep(5)  # (que termine de cerrarse la versión anterior)
            shutil.rmtree(old, ignore_errors=True)
            log.info("Actualización terminada: versión %s", VERSION)
        return
    exe = current_exe()
    olds = {old_exe(exe), exe.with_name("VigiaAgente.viejo.exe")}
    if exe.name.lower() != LEGACY_EXE.lower():  # ya se llama con el nombre nuevo: el viejo sobra
        olds.add(exe.with_name(LEGACY_EXE))
    for _ in range(30):  # el proceso anterior puede tardar unos segundos en cerrarse
        olds = {o for o in olds if o.exists()}
        if not olds:
            return
        for old in list(olds):
            try:
                old.unlink()
                log.info("Actualización terminada: versión %s", VERSION)
            except OSError:
                pass
        time.sleep(2)


def download(url: str, dest: Path, progress: Callable[[int, int], None] | None = None,
             verify: bool | str = True) -> Path:
    """Baja `url` a `dest` (un .zip) e informa (bajado, total)."""
    tmp = dest.with_suffix(".parcial")
    with httpx.stream("GET", url, timeout=httpx.Timeout(30, read=120), follow_redirects=True, verify=verify) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
    os.replace(tmp, dest)
    return dest


def extract_exe(zip_path: Path, dest: Path) -> Path:
    """Saca el programa del .zip (con el nombre nuevo o el viejo, en la raíz o en una carpeta) y lo guarda como
    `dest`."""
    wanted = {EXE_NAME.lower(), LEGACY_EXE.lower()}
    with zipfile.ZipFile(zip_path) as z:
        name = next((n for n in z.namelist() if n.replace("\\", "/").split("/")[-1].lower() in wanted), None)
        if not name:
            raise ValueError("El .zip descargado no trae el programa")
        with z.open(name) as src, open(dest, "wb") as out:
            while chunk := src.read(1 << 20):
                out.write(chunk)
    if dest.stat().st_size < 1_000_000:
        raise ValueError("El programa descargado está incompleto")
    return dest


def swap_exe(new_exe: Path, exe: Path) -> None:
    """Pone el .exe nuevo en el lugar del actual (que está corriendo: se renombra, no se borra)."""
    old = old_exe(exe)
    try:
        if old.exists():
            old.unlink()
    except OSError as exc:
        raise RuntimeError("Quedó abierta una versión anterior del programa; cerrala y probá de nuevo") from exc
    os.replace(exe, old)
    try:
        os.replace(new_exe, exe)
    except OSError:
        os.replace(old, exe)  # volver atrás: que el programa siga existiendo
        raise


def find_app(folder: Path) -> Path | None:
    """La app de Mac («….app» con Contents/MacOS) que vino en el .zip, la de menos carpetas de profundidad."""
    apps = [p for p in folder.rglob("*.app") if (p / "Contents" / "MacOS").is_dir() and "Contents" not in
            p.relative_to(folder).parts[:-1]]
    return min(apps, key=lambda p: len(p.parts)) if apps else None


def install_mac(url: str, progress: Callable[[int, int], None] | None = None, verify: bool | str = True) -> Path:
    """Mac: baja el .zip, saca la app con `ditto` y la pone en el lugar de la que corre (que pasa a «….viejo.app» y se
    borra en el próximo inicio). Todo en la misma carpeta, así el cambio es un solo paso."""
    bundle = app_bundle()
    if bundle is None:
        raise RuntimeError("No se encontró la app para reemplazarla")
    if "/AppTranslocation/" in str(bundle):
        raise RuntimeError("macOS está abriendo la app desde un lugar de solo lectura (se abrió desde Descargas). Cerrala, "
                           "arrastrá «Analítica Crítica» a la carpeta Aplicaciones, abrila desde ahí y volvé a actualizar.")
    parent = bundle.parent
    if not os.access(parent, os.W_OK):
        raise RuntimeError(f"No se puede escribir en la carpeta {parent}: mové la app a Aplicaciones o actualizala a mano")
    work = parent / ".analitica-actualizacion"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        zip_path = download(url, work / "app.zip", progress, verify)
        out = work / "nueva"
        out.mkdir()
        r = subprocess.run(["ditto", "-x", "-k", str(zip_path), str(out)], capture_output=True, text=True, timeout=900,
                           check=False)
        if r.returncode:
            raise ValueError(f"No se pudo descomprimir la versión nueva: {r.stderr.strip()[:200]}")
        new_app = find_app(out)
        if new_app is None or not any((new_app / "Contents" / "MacOS").iterdir()):
            raise ValueError("El .zip descargado no trae la app")
        # bajada con el programa (no con el navegador) no queda «en cuarentena», pero por las dudas
        subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(new_app)], capture_output=True, timeout=120, check=False)
        old = old_bundle(bundle)
        shutil.rmtree(old, ignore_errors=True)
        os.rename(bundle, old)
        try:
            os.rename(new_app, bundle)
        except OSError:
            os.rename(old, bundle)  # volver atrás: que la app siga existiendo
            raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log.info("Versión nueva instalada en %s", bundle)
    return bundle


def install(url: str, progress: Callable[[int, int], None] | None = None, verify: bool | str = True) -> Path:
    """Baja e instala la versión nueva junto al .exe actual (o la .app en Mac). Después hay que reabrir el programa."""
    if sys.platform == "darwin":
        return install_mac(url, progress, verify)
    exe = current_exe()
    folder = exe.parent
    zip_path = folder / "actualizacion.zip"
    new_exe = exe.with_name(exe.stem + ".nuevo.exe")
    try:
        download(url, zip_path, progress, verify)
        extract_exe(zip_path, new_exe)
        swap_exe(new_exe, exe)
    finally:
        for p in (zip_path, new_exe, zip_path.with_suffix(".parcial")):
            try:
                p.unlink()
            except OSError:
                pass
    log.info("Versión nueva instalada en %s", exe)
    return exe
