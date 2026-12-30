#!/usr/bin/env bash
# ENTRYPOINT de la imagen (docker/Dockerfile): todo el trabajo de la instancia, sin SSH.
#
# Recibe una sola variable, AFORA_ARRANQUE: la URL firmada (en base64) de un archivo KEY=VALOR
# en R2 con el resto de URLs firmadas. El control va por R2 en ambos sentidos:
#   MANIFIESTO_URL  (GET)  líneas "nombre|url_get|url_put" que el orquestador reescribe; "FIN" cierra
#   EVENTOS_URL     (PUT)  eventos.csv, subido cada 5 s: es también el latido de la instancia
#   MOTOR_GET/PUT          motor de TensorRT para la huella de esta GPU (tar de trt_cache/)
#   HUELLA_CC              capacidad de cómputo esperada (p. ej. 8.6): si no coincide, no se sube el motor
#   CONFIG, TRABAJOS       config del procesamiento y videos a la vez (por defecto 4)
# Los errores "imagen:" no dependen del host: el orquestador no reintenta en otro.
# Pasos: autoprueba -> motor (descarga o construcción) en paralelo con las descargas -> por cada
# video: procesar, borrar el video, subir el aftrk -> fin. Un error fatal se reporta y sale con 1.
set -uo pipefail
cd /opt/afora_vc
export LD_LIBRARY_PATH=/opt/afora_vc/target/release
W=/tmp/afora; mkdir -p "$W/videos" "$W/out" "$W/logs"
EVF="$W/eventos.csv"; echo "t_epoch,actor,video,evento" > "$EVF"
ev() { echo "$(date +%s.%N),instancia,$1,$2" >> "$EVF"; echo "[$(date +%T)] $1 $2"; }
subir_eventos() { [[ -n ${EVENTOS_URL:-} ]] && curl -fsS --retry 2 -T "$EVF" "$EVENTOS_URL" >/dev/null 2>&1; }
# Vast reinicia el contenedor si el ENTRYPOINT sale, y el reinicio sobrescribe los eventos: al
# terminar (bien o mal) se queda esperando a que el orquestador destruya la instancia.
quieto() { subir_eventos; kill "${LATIDO:-}" 2>/dev/null; exec sleep infinity; }
fallar() { ev - "error:$1"; quieto; }
ev - arranque

# --- Configuración desde R2.
[[ -n ${AFORA_ARRANQUE:-} ]] || fallar "sin AFORA_ARRANQUE"
URL="$(echo "$AFORA_ARRANQUE" | tr -- '-_' '+/' | base64 -d 2>/dev/null)" || fallar "AFORA_ARRANQUE no es base64"
curl -fsS --retry 3 -o "$W/arranque.env" "$URL" || fallar "no pude leer el arranque de R2"
while IFS='=' read -r k v; do
  case "$k" in MANIFIESTO_URL|EVENTOS_URL|MOTOR_GET|MOTOR_PUT|HUELLA_CC|CONFIG|TRABAJOS) printf -v "$k" '%s' "$v" ;; esac
done < "$W/arranque.env"
CONFIG="${CONFIG:-bench/configs/ppyoloe_s_trt_fp16_f32.yaml}" TRABAJOS="${TRABAJOS:-4}"
for k in MANIFIESTO_URL EVENTOS_URL MOTOR_GET MOTOR_PUT; do [[ -n ${!k:-} ]] || fallar "falta $k en el arranque"; done
( while :; do subir_eventos; sleep 5; done ) & LATIDO=$!

# --- Autoprueba: GPU, bibliotecas, disco.
CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)" || true
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)" || true
[[ -n $CC ]] || fallar "sin GPU visible (nvidia-smi)"
for f in target/release/lib*.so; do ldd "$f" | grep -q "not found" && fallar "imagen: faltan bibliotecas de $(basename "$f")"; done
ldconfig -p | grep -q libnvrtc.so.12 || fallar "imagen: falta libnvrtc.so.12"
LIBRE=$(df -Pm "$W" | awk 'NR==2{print $4}')
(( LIBRE > 8000 )) || fallar "poco disco: ${LIBRE} MB"
ev - "autoprueba_ok:${GPU// /_}:cc$CC:${AFORA_IMAGEN:-?}:${LIBRE}MB"

# --- Motor de TensorRT: de R2 si existe; si no, se construye con el clip sintético y se sube.
CACHE=assets/models/ppyoloe_plus_s
(
  if curl -fsS -o "$W/motor.tar" "$MOTOR_GET" 2>/dev/null && tar -xf "$W/motor.tar" -C "$CACHE"; then
    ev - motor_descargado
  else
    ev - motor_construccion_inicio
    target/release/afora-cli run --config "$CONFIG" --input assets/calentar.mp4 --output "$W/calentar" \
      --set output.video.enabled=false --set profiling.enabled=false --set input.nvdec=false \
      --set detection.gpu_preprocess=true --set pipeline.mode=staged > "$W/logs/calentar.log" 2>&1 \
      || { ev - "motor_construccion_fallo:$(grep -m1 -i error "$W/logs/calentar.log" | tr ',\n' ';  ' | cut -c1-200)"; tail -5 "$W/logs/calentar.log"; exit 1; }
    ev - motor_construido
    if [[ $CC == "${HUELLA_CC:-}" ]]; then
      tar -cf "$W/motor.tar" -C "$CACHE" trt_cache && curl -fsS -T "$W/motor.tar" "$MOTOR_PUT" && ev - motor_subido
    else
      ev - "motor_no_subido:cc$CC!=${HUELLA_CC:-?}"
    fi
  fi
  touch "$W/motor_listo"
) & MOTOR=$!

# --- Trabajo: manifiesto en R2, descargas en orden, procesamiento en paralelo.
SETS="--set pipeline.mode=staged --set output.video.enabled=false --set output.partial.every_video_s=60 \
--set profiling.enabled=false --set input.nvdec=false --set detection.gpu_preprocess=true"
procesar() {
  local name="$1" put="$2" stem="${1%.*}"
  while [[ ! -f $W/motor_listo ]]; do kill -0 $MOTOR 2>/dev/null || [[ -f $W/motor_listo ]] || return 1; sleep 0.5; done
  ev "$name" proceso_inicio
  # shellcheck disable=SC2086
  if target/release/afora-cli run --config "$CONFIG" --input "$W/videos/$name" --output "$W/out/$stem" $SETS \
      > "$W/logs/$stem.log" 2>&1; then ev "$name" proceso_fin; else ev "$name" proceso_fallo; tail -3 "$W/logs/$stem.log"; fi
  rm -f "$W/videos/$name"; ev "$name" video_borrado
  local aftrk; aftrk="$(ls "$W/out/$stem"/*.aftrk 2>/dev/null | head -1)"
  [[ -n $aftrk ]] || { ev "$name" aftrk_falta; return; }
  ev "$name" aftrk_subida_inicio
  if curl -fsS --retry 3 -T "$aftrk" "$put"; then ev "$name" aftrk_subida_fin; rm -rf "$W/out/$stem"; else ev "$name" aftrk_subida_fallo; fi
}

activos() { local n=0 p; for p in $(jobs -rp); do [[ $p == "$LATIDO" || $p == "$MOTOR" ]] || n=$((n + 1)); done; echo $n; }
ev - trabajador_inicio
HECHOS=0 ESPERA=0
while :; do
  kill -0 $MOTOR 2>/dev/null || [[ -f $W/motor_listo ]] || fallar "imagen: no se pudo construir el motor de TensorRT"
  if ! curl -fsS -o "$W/manifiesto.txt" "$MANIFIESTO_URL" 2>/dev/null; then
    sleep 2; ESPERA=$((ESPERA + 2)); (( ESPERA < 7200 )) || fallar "manifiesto inaccesible 2 h"; continue
  fi
  mapfile -t LINEAS < "$W/manifiesto.txt"
  while (( HECHOS < ${#LINEAS[@]} )); do
    L="${LINEAS[$HECHOS]}"; HECHOS=$((HECHOS + 1))
    [[ $L == FIN ]] && break 2
    [[ -z $L ]] && continue
    IFS='|' read -r NAME GET PUT <<< "$L"
    while (( $(activos) >= TRABAJOS )); do sleep 1; done
    ev "$NAME" descarga_inicio
    if curl -fsS --retry 3 -o "$W/videos/$NAME" "$GET"; then ev "$NAME" descarga_fin; procesar "$NAME" "$PUT" &
    else ev "$NAME" descarga_fallo; fi
  done
  sleep 2
done
wait $MOTOR || fallar "imagen: no se pudo construir el motor de TensorRT"
for p in $(jobs -rp); do [[ $p == "$LATIDO" ]] || wait "$p"; done
ev - trabajador_fin
quieto
