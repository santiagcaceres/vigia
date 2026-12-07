#!/bin/sh
# Guardia de la máquina de análisis (vigia-guardia.timer, cada 5 minutos, como root). Lo instala proteger.sh en
# /usr/local/sbin/vigia-guardia.
#
# Reinicia la máquina sola si:
#  - el análisis no puede arrancar hace 15 minutos: ninguna parte (vigia-maquina@N) andando y alguna fallando o
#    reintentando (no si alguien las paró a mano: quedan «inactive»);
#  - no llega al servidor hace 30 minutos (la red de la máquina).
# Como mucho una vez cada 6 horas (la misma marca que placa-ok.sh): si después de reiniciar sigue mal, no queda
# reiniciándose en bucle; el servidor avisa por Telegram o mail (server/vigilante.py) y hay que mirarla a mano.
# Para trabajar en la máquina sin que la reinicie: sudo touch /etc/vigia/sin-guardia (y borrarlo al terminar).
D=${VIGIA_GUARDIA_DIR:-/var/lib/vigia-guardia}
MARCA=${VIGIA_MARCA_REINICIO:-/var/lib/vigia-placa-reinicio}
ESPERA=${VIGIA_ESPERA_REINICIO:-21600}
ENV=${VIGIA_MAQUINA_ENV:-/etc/vigia/maquina.env}
PAUSA=${VIGIA_SIN_GUARDIA:-/etc/vigia/sin-guardia}
ANALISIS_S=${VIGIA_GUARDIA_ANALISIS_S:-900}
RED_S=${VIGIA_GUARDIA_RED_S:-1800}
UPTIME=${VIGIA_UPTIME:-/proc/uptime}

[ -e "$PAUSA" ] && exit 0
up=$(cut -d. -f1 "$UPTIME" 2>/dev/null || echo 0)
[ "${up:-0}" -lt 1200 ] && exit 0  # recién prendida: que arranque tranquila
mkdir -p "$D"
ahora=$(date +%s)

edad() {  # segundos desde que se vio el problema por primera vez (y lo anota si es nuevo)
  [ -e "$D/$1" ] || echo "$ahora" > "$D/$1"
  echo $((ahora - $(cat "$D/$1" 2>/dev/null || echo "$ahora")))
}

reiniciar() {
  antes=0
  [ -e "$MARCA" ] && antes=$(stat -c %Y "$MARCA" 2>/dev/null || echo 0)
  if [ $((ahora - antes)) -lt "$ESPERA" ]; then
    echo "guardia: $1, pero ya se reinició hace menos de $((ESPERA / 3600)) h: no se reinicia de nuevo" >&2
    return
  fi
  touch "$MARCA"
  rm -f "$D/analisis" "$D/red"
  echo "guardia: $1: se reinicia la máquina" >&2
  systemctl --no-block reboot
  exit 0
}

# 1. ¿el análisis anda?
andando=0; fallando=0
for u in $(systemctl list-units --all --plain --no-legend 'vigia-maquina@*.service' 2>/dev/null | awk '{print $1}'); do
  case "$(systemctl show -p ActiveState --value "$u" 2>/dev/null)" in
    active|reloading) andando=$((andando + 1)) ;;
    activating|failed|deactivating) fallando=$((fallando + 1)) ;;
  esac
done
if [ "$andando" -eq 0 ] && [ "$fallando" -gt 0 ]; then
  e=$(edad analisis)
  [ "$e" -ge "$ANALISIS_S" ] && reiniciar "el análisis no arranca hace $((e / 60)) min"
else
  rm -f "$D/analisis"
fi

# 2. ¿llega al servidor?
SERVIDOR=$(sed -n 's/^VIGIA_SERVER=//p' "$ENV" 2>/dev/null | tail -1)
SERVIDOR=${SERVIDOR:-https://analitica-critica.vercel.app}
if curl -fsS -m 20 -o /dev/null "$SERVIDOR/api/health" 2>/dev/null; then
  rm -f "$D/red"
else
  e=$(edad red)
  [ "$e" -ge "$RED_S" ] && reiniciar "no llega al servidor hace $((e / 60)) min"
fi
exit 0
