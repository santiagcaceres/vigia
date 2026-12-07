#!/bin/sh
# Antes de arrancar cada parte del análisis (vigia-maquina@N, ExecStartPre=+ → corre como root): ¿anda la placa?
# Lo instala proteger.sh en /usr/local/sbin/vigia-placa-ok (una copia de root: el repositorio lo puede cambiar el
# usuario vigia, y esto reinicia la máquina).
#
# - La placa anda: sigue (el análisis arranca).
# - «Driver/library version mismatch»: se actualizaron las librerías del driver de NVIDIA y la parte que corre dentro del
#   sistema sigue siendo la vieja hasta reiniciar (pasó el 5 dic 2026: 40 horas sin analizar, cada parte reintentando
#   cada 10 s). Se reinicia la máquina, que carga el driver nuevo y vuelve sola. Una sola vez cada 6 horas: si después
#   de reiniciar sigue mal, no queda reiniciándose en bucle (el análisis no arranca y la app la muestra caída).
# - Cualquier otro error: no arranca (no se analiza con el procesador a la décima parte sin que nadie se entere).
MARCA=${VIGIA_MARCA_REINICIO:-/var/lib/vigia-placa-reinicio}
ESPERA=${VIGIA_ESPERA_REINICIO:-21600}
out=$(nvidia-smi -L 2>&1) && exit 0
echo "$out" >&2
case "$out" in
  *[Mm]ismatch*)
    ahora=$(date +%s)
    antes=0
    [ -e "$MARCA" ] && antes=$(stat -c %Y "$MARCA" 2>/dev/null || echo 0)
    if [ $((ahora - antes)) -ge "$ESPERA" ]; then
      touch "$MARCA"
      echo "El driver de la placa de video se actualizó y hace falta reiniciar para cargarlo: se reinicia la máquina" >&2
      systemctl --no-block reboot
    else
      echo "El driver de la placa sigue sin coincidir después de reiniciar: no se reinicia de nuevo (revisar a mano)" >&2
    fi ;;
esac
exit 1
