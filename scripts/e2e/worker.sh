#!/usr/bin/env bash
# Trabajador de la prueba de punta a punta (corre en la instancia, lanzado por aforo_r2.sh).
#
# uso: worker.sh CARPETA CONFIG
# Lee CARPETA/cola.txt, que el orquestador va llenando con "nombre|url_get|url_put" y cierra
# con "FIN". Por cada video: lo descarga (en orden, uno a la vez), lo procesa en segundo plano
# (varios a la vez), borra el video y sube el aftrk con la URL firmada de escritura.
# No procesa hasta que exista CARPETA/binario_listo (compilado y TensorRT calentado), pero
# descarga mientras tanto. Eventos en CARPETA/eventos.csv: "t_epoch,actor,video,evento".
set -uo pipefail
W="$1" CFG="$2"
cd "$(dirname "$0")/../.."
source ~/.cargo/env 2>/dev/null || true
export LD_LIBRARY_PATH=$PWD/target/release:${LD_LIBRARY_PATH:-}
SETS="--set pipeline.mode=staged --set output.video.enabled=false --set output.partial.every_video_s=60 \
--set profiling.enabled=false --set input.nvdec=false --set detection.gpu_preprocess=true"
mkdir -p "$W/videos" "$W/out" "$W/logs"
ev() { echo "$(date +%s.%N),instancia,$1,$2" >> "$W/eventos.csv"; }

procesar() {
  local name="$1" put="$2" stem="${1%.*}"
  while [[ ! -f $W/binario_listo ]]; do sleep 0.5; done
  ev "$name" proceso_inicio
  # shellcheck disable=SC2086
  if target/release/afora-cli run --config "$CFG" --input "$W/videos/$name" --output "$W/out/$stem" $SETS \
      > "$W/logs/$stem.log" 2>&1; then ev "$name" proceso_fin; else ev "$name" proceso_fallo; fi
  rm -f "$W/videos/$name"; ev "$name" video_borrado
  local aftrk; aftrk="$(ls "$W/out/$stem"/*.aftrk 2>/dev/null | head -1)"
  [[ -n $aftrk ]] || { ev "$name" aftrk_falta; return; }
  ev "$name" aftrk_subida_inicio
  curl -fsS -T "$aftrk" "$put" && ev "$name" aftrk_subida_fin || ev "$name" aftrk_subida_fallo
}

ev - trabajador_inicio
LINEA=1
while :; do
  L="$(sed -n "${LINEA}p" "$W/cola.txt" 2>/dev/null)"
  [[ -z $L ]] && { sleep 0.5; continue; }
  LINEA=$((LINEA + 1))
  [[ $L == FIN ]] && break
  IFS='|' read -r NAME GET PUT <<< "$L"
  ev "$NAME" descarga_inicio
  if curl -fsS -o "$W/videos/$NAME" "$GET"; then
    ev "$NAME" descarga_fin
    procesar "$NAME" "$PUT" &
  else
    ev "$NAME" descarga_fallo
  fi
done
wait
ev - trabajador_fin
