#!/usr/bin/env bash
# Que la máquina de análisis no quede caída sin que nadie se entere: lo corre instalar.sh; en una máquina ya
# instalada, una vez (como root):
#
#   sudo -u vigia git -C /opt/vigia pull --ff-only && sudo bash /opt/vigia/deploy/maquina-analisis/proteger.sh
#
# El 5 dic 2026 Ubuntu actualizó solo las librerías del driver de NVIDIA (580.178 → 580.196) a la madrugada; la parte
# del driver que corre dentro del sistema sigue siendo la vieja hasta reiniciar, así que la placa dejó de andar
# («Driver/library version mismatch») y el análisis quedó 40 horas sin arrancar. Esto:
#  1. (con placa) saca de las actualizaciones automáticas el driver de NVIDIA y el núcleo de Linux (van juntos: un
#     núcleo nuevo trae el driver compilado para él, de la versión nueva). Las demás actualizaciones de seguridad
#     siguen solas. Para actualizarlos, a mano y con reinicio, con los locales cerrados:
#       sudo apt-get update && sudo apt-get -y upgrade && sudo reboot
#  2. no deja que needrestart reinicie el análisis después de una actualización (lo reinicia la actualización de cada
#     noche, a las 04:30 de Uruguay);
#  3. (con placa) si igual quedan desparejados, la máquina se reinicia sola cuando el análisis intenta arrancar
#     (placa-ok.sh);
#  4. la guardia (guardia.sh, cada 5 minutos): si el análisis no puede arrancar hace 15 minutos, o la máquina no llega
#     al servidor hace 30, la reinicia sola.
# 3 y 4 reinician como mucho una vez cada 6 horas. Además, el servidor avisa por Telegram o mail si una máquina deja
# de comunicarse (server/vigilante.py).
set -euo pipefail
AQUI=$(cd "$(dirname "$0")" && pwd)
SBIN=${VIGIA_SBIN:-/usr/local/sbin}
ETC=${VIGIA_ETC:-/etc}
SYSTEMD=${VIGIA_SYSTEMD:-/etc/systemd/system}
PLACA=${VIGIA_PLACA:-auto}
if [ "$PLACA" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then PLACA=si; else PLACA=no; fi
fi

if [ "$PLACA" = "si" ]; then
  install -D -m 755 "$AQUI/placa-ok.sh" "$SBIN/vigia-placa-ok"
  mkdir -p "$SYSTEMD/vigia-maquina@.service.d"
  # «+»: este paso corre como root (para poder reiniciar); el análisis sigue corriendo como vigia
  printf '[Service]\nExecStartPre=+%s/vigia-placa-ok\n' "$SBIN" > "$SYSTEMD/vigia-maquina@.service.d/placa.conf"
  mkdir -p "$ETC/apt/apt.conf.d"
  cat > "$ETC/apt/apt.conf.d/51vigia-placa" <<'APT'
// Vigía (deploy/maquina-analisis/proteger.sh): el driver de la placa de video y el núcleo no se actualizan solos; si
// cambian sin reiniciar, la placa deja de andar hasta el reinicio. Se actualizan a mano, reiniciando.
Unattended-Upgrade::Package-Blacklist {
    "nvidia-";
    "libnvidia-";
    "linux-";
};
APT
fi

if [ -d "$ETC/needrestart" ]; then
  mkdir -p "$ETC/needrestart/conf.d"
  cat > "$ETC/needrestart/conf.d/vigia.conf" <<'NR'
# Vigía: no reiniciar el análisis después de una actualización (lo reinicia la actualización de cada noche)
$nrconf{override_rc}{qr(^vigia-)} = 0;
NR
fi

install -D -m 755 "$AQUI/guardia.sh" "$SBIN/vigia-guardia"
mkdir -p "$SYSTEMD"
cat > "$SYSTEMD/vigia-guardia.service" <<UNIT
[Unit]
Description=Vigía: guardia de la máquina (la reinicia si el análisis no arranca o no llega al servidor)

[Service]
Type=oneshot
ExecStart=$SBIN/vigia-guardia
UNIT
cat > "$SYSTEMD/vigia-guardia.timer" <<'UNIT'
[Unit]
Description=Vigía: guardia de la máquina cada 5 minutos

[Timer]
OnBootSec=10min
OnUnitActiveSec=5min

[Install]
WantedBy=timers.target
UNIT

if command -v systemctl >/dev/null 2>&1; then
  systemctl daemon-reload || true
  systemctl enable --now vigia-guardia.timer || true
fi
echo "Listo: guardia cada 5 minutos" \
     "$([ "$PLACA" = "si" ] && echo "; el driver de la placa y el núcleo ya no se actualizan solos, y si la placa queda desparejada la máquina se reinicia sola")."
