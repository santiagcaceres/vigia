"""La placa de video que queda sin andar después de una actualización de Ubuntu (5 dic 2026: las librerías del driver de
NVIDIA pasaron de 580.178 a 580.196 sin reiniciar, «Driver/library version mismatch», 40 horas sin analizar):
deploy/maquina-analisis/placa-ok.sh (antes de arrancar cada parte del análisis), guardia.sh (cada 5 minutos) y
proteger.sh (los instala)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

DIR = Path(__file__).resolve().parent.parent / "deploy" / "maquina-analisis"

pytestmark = pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="hace falta bash")


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/bin/bash\n" + body + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


def _placa_ok(tmp: Path, nvidia: str, *, marca_hace: float | None = None):
    """Corre placa-ok.sh con un nvidia-smi y un systemctl de mentira. Devuelve (código, salida, pedidos a systemctl)."""
    binp = tmp / "bin"
    binp.mkdir(exist_ok=True)
    log = tmp / "systemctl.log"
    _stub(binp / "nvidia-smi", nvidia)
    _stub(binp / "systemctl", f'echo "$*" >> {log}')
    marca = tmp / "marca"
    if marca_hace is not None:
        marca.touch()
        t = time.time() - marca_hace
        os.utime(marca, (t, t))
    r = subprocess.run(["sh", str(DIR / "placa-ok.sh")], capture_output=True, text=True, timeout=30,
                       env={"PATH": f"{binp}:/usr/bin:/bin", "VIGIA_MARCA_REINICIO": str(marca)})
    pedidos = log.read_text(encoding="utf-8") if log.exists() else ""
    return r.returncode, r.stdout + r.stderr, pedidos


MISMATCH = 'echo "Failed to initialize NVML: Driver/library version mismatch"; echo "NVML library version: 580.196"; exit 18'


def test_con_la_placa_andando_el_analisis_arranca(tmp_path):
    code, out, pedidos = _placa_ok(tmp_path, 'echo "GPU 0: Tesla T4 (UUID: GPU-x)"')
    assert code == 0 and pedidos == ""


def test_driver_desparejado_reinicia_la_maquina_una_vez(tmp_path):
    code, out, pedidos = _placa_ok(tmp_path, MISMATCH)
    assert code == 1 and pedidos.strip() == "--no-block reboot", (out, pedidos)
    assert "version mismatch" in out and "se reinicia la máquina" in out
    assert (tmp_path / "marca").exists()
    # si después de reiniciar sigue desparejado, no queda reiniciándose en bucle
    code, out, pedidos = _placa_ok(tmp_path, MISMATCH, marca_hace=600)
    assert code == 1 and pedidos.strip() == "--no-block reboot"  # (solo el de antes)
    assert "no se reinicia de nuevo" in out


def test_desparejado_otra_vez_al_dia_siguiente_vuelve_a_reiniciar(tmp_path):
    code, out, pedidos = _placa_ok(tmp_path, MISMATCH, marca_hace=7 * 3600)
    assert code == 1 and "reboot" in pedidos


def test_otro_error_de_la_placa_no_arranca_ni_reinicia(tmp_path):
    code, out, pedidos = _placa_ok(tmp_path, 'echo "NVIDIA-SMI has failed because it couldn\'t communicate"; exit 9')
    assert code == 1 and pedidos == "" and "communicate" in out


def test_proteger_en_una_maquina_ya_instalada(tmp_path):
    etc, sbin, systemd = tmp_path / "etc", tmp_path / "sbin", tmp_path / "systemd"
    (etc / "needrestart").mkdir(parents=True)
    binp = tmp_path / "bin"
    binp.mkdir()
    _stub(binp / "systemctl", f'echo "$*" >> {tmp_path / "systemctl.log"}')
    r = subprocess.run(["bash", str(DIR / "proteger.sh")], capture_output=True, text=True, timeout=30,
                       env={"PATH": f"{binp}:/usr/bin:/bin", "VIGIA_ETC": str(etc), "VIGIA_SBIN": str(sbin),
                            "VIGIA_SYSTEMD": str(systemd), "VIGIA_PLACA": "si"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert (systemd / "vigia-maquina@.service.d/placa.conf").read_text(encoding="utf-8") == \
        f"[Service]\nExecStartPre=+{sbin}/vigia-placa-ok\n"
    assert (sbin / "vigia-placa-ok").read_bytes() == (DIR / "placa-ok.sh").read_bytes()
    assert os.access(sbin / "vigia-placa-ok", os.X_OK)
    apt = (etc / "apt/apt.conf.d/51vigia-placa").read_text(encoding="utf-8")
    assert "Unattended-Upgrade::Package-Blacklist {" in apt and '"libnvidia-";' in apt and '"linux-";' in apt
    assert "override_rc}{qr(^vigia-)} = 0" in (etc / "needrestart/conf.d/vigia.conf").read_text(encoding="utf-8")
    pedidos = (tmp_path / "systemctl.log").read_text(encoding="utf-8")
    assert "daemon-reload" in pedidos and "enable --now vigia-guardia.timer" in pedidos
    assert (sbin / "vigia-guardia").read_bytes() == (DIR / "guardia.sh").read_bytes()
    assert f"ExecStart={sbin}/vigia-guardia" in (systemd / "vigia-guardia.service").read_text(encoding="utf-8")
    assert "OnUnitActiveSec=5min" in (systemd / "vigia-guardia.timer").read_text(encoding="utf-8")
    # se puede correr de nuevo sin problema
    r = subprocess.run(["bash", str(DIR / "proteger.sh")], capture_output=True, text=True, timeout=30,
                       env={"PATH": f"{binp}:/usr/bin:/bin", "VIGIA_ETC": str(etc), "VIGIA_SBIN": str(sbin),
                            "VIGIA_SYSTEMD": str(systemd), "VIGIA_PLACA": "si"})
    assert r.returncode == 0
    # sin placa: solo la guardia (nada del driver de NVIDIA)
    otra = tmp_path / "sin-placa"
    r = subprocess.run(["bash", str(DIR / "proteger.sh")], capture_output=True, text=True, timeout=30,
                       env={"PATH": f"{binp}:/usr/bin:/bin", "VIGIA_ETC": str(otra / "etc"),
                            "VIGIA_SBIN": str(otra / "sbin"), "VIGIA_SYSTEMD": str(otra / "systemd"),
                            "VIGIA_PLACA": "no"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert (otra / "sbin/vigia-guardia").exists() and not (otra / "sbin/vigia-placa-ok").exists()
    assert not (otra / "systemd/vigia-maquina@.service.d").exists() and not (otra / "etc/apt").exists()


def _guardia(tmp: Path, *, estados: dict[str, str], red_ok: bool = True, uptime: int = 7200,
             analisis_desde: int | None = None, red_desde: int | None = None, marca_hace: float | None = None,
             pausa: bool = False):
    """Corre guardia.sh con systemctl y curl de mentira. `estados` = {unidad: ActiveState}. Devuelve (salida, reinició)."""
    binp, d = tmp / "bin", tmp / "estado"
    binp.mkdir(exist_ok=True)
    d.mkdir(exist_ok=True)
    log = tmp / "systemctl.log"
    log.unlink(missing_ok=True)
    lista = "\\n".join(f"{u} loaded x x" for u in estados)
    casos = "\n".join(f'    {u}) echo {st} ;;' for u, st in estados.items())
    _stub(binp / "systemctl", f"""case "$1" in
  list-units) printf '{lista}\\n' ;;
  show) case "$5" in
{casos}
    esac ;;
  *) echo "$*" >> {log} ;;
esac""")
    _stub(binp / "curl", "exit 0" if red_ok else "exit 7")
    (tmp / "uptime").write_text(f"{uptime}.5 100.0\n", encoding="utf-8")
    ahora = int(time.time())
    if analisis_desde is not None:
        (d / "analisis").write_text(str(ahora - analisis_desde), encoding="utf-8")
    if red_desde is not None:
        (d / "red").write_text(str(ahora - red_desde), encoding="utf-8")
    marca = tmp / "marca"
    if marca_hace is not None:
        marca.touch()
        os.utime(marca, (time.time() - marca_hace, time.time() - marca_hace))
    elif marca.exists():
        marca.unlink()
    if pausa:
        (tmp / "pausa").touch()
    r = subprocess.run(["sh", str(DIR / "guardia.sh")], capture_output=True, text=True, timeout=30,
                       env={"PATH": f"{binp}:/usr/bin:/bin", "VIGIA_GUARDIA_DIR": str(d),
                            "VIGIA_MARCA_REINICIO": str(marca), "VIGIA_UPTIME": str(tmp / "uptime"),
                            "VIGIA_MAQUINA_ENV": str(tmp / "no-existe.env"), "VIGIA_SIN_GUARDIA": str(tmp / "pausa")})
    assert r.returncode == 0, r.stderr
    hizo = log.read_text(encoding="utf-8") if log.exists() else ""
    return r.stdout + r.stderr, "reboot" in hizo


PARTES = ["vigia-maquina@1.service", "vigia-maquina@2.service"]


def test_guardia_no_toca_una_maquina_que_anda(tmp_path):
    out, reinicio = _guardia(tmp_path, estados={u: "active" for u in PARTES})
    assert not reinicio and not (tmp_path / "estado/analisis").exists()
    # con una parte reintentando y la otra andando tampoco (eso lo avisa el servidor)
    out, reinicio = _guardia(tmp_path, estados={PARTES[0]: "active", PARTES[1]: "activating"}, analisis_desde=3600)
    assert not reinicio and not (tmp_path / "estado/analisis").exists()


def test_guardia_reinicia_si_el_analisis_no_arranca_hace_15_minutos(tmp_path):
    caidas = {u: "activating" for u in PARTES}
    out, reinicio = _guardia(tmp_path, estados=caidas)
    assert not reinicio and (tmp_path / "estado/analisis").exists()  # (lo anota y espera)
    out, reinicio = _guardia(tmp_path, estados=caidas, analisis_desde=600)
    assert not reinicio
    out, reinicio = _guardia(tmp_path, estados=caidas, analisis_desde=16 * 60)
    assert reinicio and "el análisis no arranca hace 16 min" in out and (tmp_path / "marca").exists()
    # ya reinició hace poco: no en bucle
    out, reinicio = _guardia(tmp_path, estados=caidas, analisis_desde=16 * 60, marca_hace=1800)
    assert not reinicio and "no se reinicia de nuevo" in out


def test_guardia_no_reinicia_si_las_pararon_a_mano_o_recien_prende_o_esta_en_pausa(tmp_path):
    out, reinicio = _guardia(tmp_path, estados={u: "inactive" for u in PARTES}, analisis_desde=3600)
    assert not reinicio
    caidas = {u: "failed" for u in PARTES}
    assert not _guardia(tmp_path, estados=caidas, analisis_desde=3600, uptime=300)[1]
    assert not _guardia(tmp_path, estados=caidas, analisis_desde=3600, pausa=True)[1]


def test_guardia_reinicia_si_no_llega_al_servidor_hace_media_hora(tmp_path):
    andando = {u: "active" for u in PARTES}
    assert not _guardia(tmp_path, estados=andando, red_ok=False)[1]
    assert not _guardia(tmp_path, estados=andando, red_ok=False, red_desde=20 * 60)[1]
    out, reinicio = _guardia(tmp_path, estados=andando, red_ok=False, red_desde=31 * 60)
    assert reinicio and "no llega al servidor hace 31 min" in out
    # vuelve la red: se olvida
    _guardia(tmp_path, estados=andando, red_desde=31 * 60, marca_hace=60)
    assert not (tmp_path / "estado/red").exists()
