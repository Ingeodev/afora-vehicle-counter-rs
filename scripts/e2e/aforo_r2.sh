#!/usr/bin/env bash
# Prueba de punta a punta: videos locales -> R2 -> instancia de Vast -> aftrk en R2.
#
#   aforo_r2.sh VIDEO [VIDEO ...]
#
# 1. Crea en R2 una carpeta con nombre al azar, con videos/ y aftrk/.
# 2. Sube los videos uno tras otro (8 partes a la vez) y, desde el segundo 0, levanta la
#    instancia: preparación, código, compilación y motor de TensorRT con un clip sintético.
# 3. Cada video subido se encola en la instancia con una URL firmada de lectura y otra de
#    escritura para su aftrk: las claves de R2 no salen de esta máquina.
# 4. La instancia descarga, procesa (varios a la vez), borra el video y sube el aftrk.
# 5. Al terminar verifica los aftrk en R2, baja los eventos y destruye la instancia.
# Eventos y logs en bench/e2e/<carpeta>/ (t_epoch,actor,video,evento).
set -euo pipefail
export LC_ALL=C
E2E_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../vast/vast.sh
source "$E2E_DIR/../vast/vast.sh"
[[ $# -gt 0 ]] || die "uso: aforo_r2.sh VIDEO [VIDEO ...]"
CFG=bench/configs/ppyoloe_s_trt_fp16_f32.yaml
MODEL=assets/models/ppyoloe_plus_s/ppyoloe_plus_crn_s_80e_coco.onnx

set -a; source "${R2_ENV:-$HOME/.config/afora/r2.env}"; set +a
export AWS_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" AWS_DEFAULT_REGION=auto \
  AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
S3=(aws s3 --endpoint-url "https://$R2_ACCOUNT_ID.r2.cloudflarestorage.com" --only-show-errors)

RUN="$(shuf -n1 /usr/share/dict/spanish | iconv -f utf-8 -t ascii//TRANSLIT | tr -cd 'a-zA-Z' | tr 'A-Z' 'a-z')-$(date +%H%M)"
LOCAL="$ROOT/bench/e2e/$RUN"; mkdir -p "$LOCAL"
export AWS_CONFIG_FILE="$LOCAL/aws_config"
printf '[default]\ns3 =\n  max_concurrent_requests = 8\n  multipart_threshold = 16MB\n  multipart_chunksize = 16MB\n' > "$AWS_CONFIG_FILE"
EV="$LOCAL/eventos_local.csv"; echo "t_epoch,actor,video,evento" > "$EV"
ev() { echo "$(date +%s.%N),$1,$2,$3" >> "$EV"; }
RW="$VAST_REMOTE/e2e/$RUN"
echo "carpeta: $RUN (R2: $R2_BUCKET/$RUN/{videos,aftrk}/, local: $LOCAL)"
ev local - inicio

# --- Subida: un video tras otro; marca cada uno en subidos.txt al terminar.
(
  for V in "$@"; do
    N="$(basename "$V")"
    ev local "$N" subida_inicio
    "${S3[@]}" cp "$V" "s3://$R2_BUCKET/$RUN/videos/$N"
    ev local "$N" subida_fin
    echo "$N" >> "$LOCAL/subidos.txt"
  done
) > "$LOCAL/subida.log" 2>&1 &
SUBIDA=$!

# --- Instancia: crear, preparar, código, compilar, calentar TensorRT.
trap 'echo "error: destruyo la instancia"; cmd_destroy || true' ERR
ev instancia - crear_inicio
cmd_up > "$LOCAL/instancia.log" 2>&1
ev instancia - lista
read -r HOST PORT < <(ssh_target "$(instance_id)")
RSH="ssh $(ssh_opts) -p $PORT"; DEST="root@$HOST:$VAST_REMOTE"
remote 'bash -s' < "$VAST_DIR/setup.sh" >> "$LOCAL/instancia.log" 2>&1
ev instancia - preparacion_fin
rsync -az --partial -e "$RSH" --exclude /target --exclude /bench/output --exclude /bench/vast --exclude /bench/e2e \
  --exclude /bench/r2 --exclude /assets/videos --exclude /assets/models --exclude /.vast "$ROOT/" "$DEST/afora_vc/"
rsync -az --partial -e "$RSH" --exclude /target "$ROOT/../aftrk/" "$DEST/aftrk/"
(cd "$ROOT" && rsync -az --partial --relative -e "$RSH" "./$MODEL" "$DEST/afora_vc/")
remote "mkdir -p $RW && : > $RW/cola.txt && echo t_epoch,actor,video,evento > $RW/eventos.csv"
# El trabajador ya puede descargar; procesa cuando exista binario_listo.
# `cd X; nohup ... &` y no `cd X && nohup ... &`: con && va a segundo plano la lista entera y esa
# subshell retiene el canal SSH, que no se cierra hasta que termine el trabajador.
remote "cd $VAST_REMOTE/afora_vc; nohup setsid bash scripts/e2e/worker.sh $RW $CFG > $RW/worker.out 2>&1 < /dev/null &"
ev instancia - codigo_fin
remote "source ~/.cargo/env && cd $VAST_REMOTE/afora_vc && cargo build --release -p afora-cli --no-default-features \
  --features cuda,aftrk,profiling,ppyoloe 2>&1 | tail -1" >> "$LOCAL/instancia.log" 2>&1
ev instancia - compilacion_fin
# Motor de TensorRT con un clip sintético: depende solo del modelo, no del video.
remote "cd $VAST_REMOTE/afora_vc && export LD_LIBRARY_PATH=\$PWD/target/release && \
  ffmpeg -hide_banner -loglevel error -y -f lavfi -i testsrc2=size=2560x1440:rate=15 -t 2 -c:v libx265 -preset ultrafast $RW/calentar.mp4 && \
  target/release/afora-cli run --config $CFG --input $RW/calentar.mp4 --output $RW/calentar \
  --set output.video.enabled=false --set profiling.enabled=false --set input.nvdec=false --set detection.gpu_preprocess=true \
  --set pipeline.mode=staged > $RW/calentar.log 2>&1; rm -rf $RW/calentar $RW/calentar.mp4; touch $RW/binario_listo" >> "$LOCAL/instancia.log" 2>&1
ev instancia - calentamiento_fin

# --- Encolar cada video subido con sus URLs firmadas.
ENVIADOS=0
while (( ENVIADOS < $# )); do
  mapfile -t SUBIDOS < <(cat "$LOCAL/subidos.txt" 2>/dev/null)
  while (( ENVIADOS < ${#SUBIDOS[@]} )); do
    N="${SUBIDOS[$ENVIADOS]}"
    GET="$(python3 "$ROOT/scripts/r2/presign.py" GET "$RUN/videos/$N" 7200)"
    PUT="$(python3 "$ROOT/scripts/r2/presign.py" PUT "$RUN/aftrk/${N%.*}.aftrk" 7200)"
    remote "cat >> $RW/cola.txt" <<< "$N|$GET|$PUT"
    ev local "$N" encolado
    ENVIADOS=$((ENVIADOS + 1))
  done
  kill -0 $SUBIDA 2>/dev/null || [[ -f $LOCAL/subidos.txt && $(wc -l < "$LOCAL/subidos.txt") -ge $# ]] || die "la subida terminó con error (ver $LOCAL/subida.log)"
  sleep 1
done
wait $SUBIDA
remote "echo FIN >> $RW/cola.txt"

# --- Esperar al trabajador, verificar en R2 y destruir la instancia.
ESPERA=0
until remote "grep -q trabajador_fin $RW/eventos.csv" 2>/dev/null; do
  sleep 5; ESPERA=$((ESPERA + 5))
  (( ESPERA < 5400 )) || { echo "el trabajador no terminó en 90 min: destruyo la instancia"; cmd_destroy; exit 1; }
done
ev local - trabajador_terminado
# Diferencia de reloj instancia - local, para alinear los eventos de la gráfica.
T0=$(date +%s.%N); TR=$(remote "date +%s.%N" 2>/dev/null | tail -1); T1=$(date +%s.%N)
awk -v a="$T0" -v r="$TR" -v b="$T1" 'BEGIN{printf "{\"offset_instancia_s\": %.3f, \"rtt_s\": %.3f}\n", r-(a+b)/2, b-a}' > "$LOCAL/reloj.json"
mkdir -p "$LOCAL/instancia"
rsync -az -e "$RSH" --exclude videos --exclude out --exclude cola.txt "root@$HOST:$RW/" "$LOCAL/instancia/"
vastai show instance "$(instance_id)" --raw | python3 -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({k: d.get(k) for k in ['id','host_id','gpu_name','cpu_name','cpu_cores_effective','dph_total','geolocation','inet_down','inet_up']}))" > "$LOCAL/instancia.json"
aws s3 --endpoint-url "https://$R2_ACCOUNT_ID.r2.cloudflarestorage.com" ls "s3://$R2_BUCKET/$RUN/aftrk/" | tee "$LOCAL/aftrk_en_r2.txt"
ev local - verificado
trap - ERR
cmd_destroy
ev local - instancia_destruida
echo "listo: $LOCAL"
