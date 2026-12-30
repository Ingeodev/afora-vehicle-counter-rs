#!/usr/bin/env bash
# Aforo de punta a punta con la imagen Docker y sin SSH: videos locales -> R2 -> Vast -> aftrk en R2.
#
#   aforo_v2.sh VIDEO [VIDEO ...]
#   CARPETA=nombre aforo_v2.sh ...   reanuda una carpeta: no sube ni procesa lo que ya está en R2
#
# La instancia corre docker/Dockerfile (ENTRYPOINT scripts/e2e/arranque.sh) y solo habla con R2
# mediante URLs firmadas; las claves de R2 no salen de esta máquina. En R2:
#   <carpeta>/videos/, <carpeta>/aftrk/, <carpeta>/control/{arranque_N.env,manifiesto.txt,eventos_N.csv}
#   motores/<trt>/<gpu>_cc<cc>/<config>.tar   motor de TensorRT por huella, reutilizado entre aforos
# Vigilancia: si la instancia no reporta autoprueba en ARRANQUE_MAX s, reporta un error o deja de
# latir LATIDO_MAX s, se destruye, su host se descarta y se intenta otra oferta (hasta INTENTOS).
set -euo pipefail
export LC_ALL=C
E2E_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../vast/vast.sh
source "$E2E_DIR/../vast/vast.sh"
[[ $# -gt 0 ]] || die "uso: aforo_v2.sh VIDEO [VIDEO ...]"
CFG=bench/configs/ppyoloe_s_trt_fp16_f32.yaml
GPUS='["RTX 3090","RTX 4090"]'
OFERTAS="gpu_name in $GPUS num_gpus=1 cpu_cores_effective>=8 inet_down>=500 reliability>0.98 datacenter=true \
disk_space>=40 cuda_vers>=12.6 compute_cap>=860"
INTENTOS=3 ARRANQUE_MAX=900 LATIDO_MAX=120 TOTAL_MAX=5400 EXPIRA=43200

set -a; source "${R2_ENV:-$HOME/.config/afora/r2.env}"; source "$HOME/.config/afora/registro.env"; set +a
export AWS_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" AWS_DEFAULT_REGION=auto \
  AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
S3=(aws s3 --endpoint-url "https://$R2_ACCOUNT_ID.r2.cloudflarestorage.com" --only-show-errors)
firmar() { python3 "$ROOT/scripts/r2/presign.py" "$1" "$2" "$EXPIRA"; }

# Imagen: la última construida localmente con scripts/docker/build.sh (ya subida al registro).
REPO="$REGISTRO_USUARIO/afora-vc"
IMAGEN="${IMAGEN:-$(docker image ls "$REPO" --format '{{.Repository}}:{{.Tag}}' | grep -v '<none>' | head -1)}"
[[ -n $IMAGEN && $IMAGEN != *-sucio ]] || die "no hay imagen publicable de $REPO (corre scripts/docker/build.sh $REPO push)"
SHA="${IMAGEN##*-}"
TRT="$(git -C "$ROOT" show "$SHA:docker/Dockerfile" | sed -n 's/^ARG TRT_VERSION=\([0-9.]*\).*/\1/p')"
[[ -n $TRT ]] || die "no encuentro TRT_VERSION en docker/Dockerfile de $SHA"

RUN="${CARPETA:-$(shuf -n1 /usr/share/dict/spanish | iconv -f utf-8 -t ascii//TRANSLIT | tr -cd 'a-zA-Z' | tr 'A-Z' 'a-z')-$(date +%H%M)}"
LOCAL="$ROOT/bench/e2e/$RUN"; mkdir -p "$LOCAL/instancia"
export AWS_CONFIG_FILE="$LOCAL/aws_config"
printf '[default]\ns3 =\n  max_concurrent_requests = 8\n  multipart_threshold = 16MB\n  multipart_chunksize = 16MB\n' > "$AWS_CONFIG_FILE"
EV="$LOCAL/eventos_local.csv"; [[ -f $EV ]] || echo "t_epoch,actor,video,evento" > "$EV"
ev() { echo "$(date +%s.%N),$1,$2,$3" >> "$EV"; echo "[$(date +%T)] $1 $2 $3"; }
echo "carpeta: $RUN | imagen: $IMAGEN (TensorRT $TRT) | local: $LOCAL"
ev local - inicio

# --- Subida: lo que ya está en R2 no se vuelve a subir (reanudación).
existentes() { "${S3[@]}" ls "s3://$R2_BUCKET/$RUN/$1/" 2>/dev/null | awk '{print $4}' || true; }
EN_R2="$(existentes videos)"
: > "$LOCAL/subidos.txt"
(
  for V in "$@"; do
    N="$(basename "$V")"
    if ! grep -qxF "$N" <<< "$EN_R2"; then
      ev local "$N" subida_inicio; "${S3[@]}" cp "$V" "s3://$R2_BUCKET/$RUN/videos/$N"; ev local "$N" subida_fin
    fi
    echo "$N" >> "$LOCAL/subidos.txt"
  done
) > "$LOCAL/subida.log" 2>&1 &
SUBIDA=$!

# --- Manifiesto: una línea por video subido cuyo aftrk falte; FIN al final. Se reescribe entero.
manifiesto() {
  local hechos n; hechos="$(existentes aftrk)"
  : > "$LOCAL/manifiesto.txt"
  while read -r n; do
    [[ -z $n ]] || grep -qxF "${n%.*}.aftrk" <<< "$hechos" && continue
    echo "$n|$(firmar GET "$RUN/videos/$n")|$(firmar PUT "$RUN/aftrk/${n%.*}.aftrk")" >> "$LOCAL/manifiesto.txt"
  done < "$LOCAL/subidos.txt"
  kill -0 $SUBIDA 2>/dev/null || echo FIN >> "$LOCAL/manifiesto.txt"
  "${S3[@]}" cp "$LOCAL/manifiesto.txt" "s3://$R2_BUCKET/$RUN/control/manifiesto.txt"
}

INSTANCIA="" DESCARTADOS="" OFERTAS_MALAS=""
destruir() { [[ -n $INSTANCIA ]] && vastai destroy instance "$INSTANCIA" -y >/dev/null 2>&1 && ev instancia - instancia_destruida; INSTANCIA=""; }
trap 'echo "error o interrupción: destruyo la instancia"; destruir' EXIT

# Lanza una instancia en la oferta más barata no descartada. Deja INSTANCIA, HOST_ID, EVENTOS.
lanzar() {
  local intento="$1" oferta oid gpu cc dph geo motor arranque out
  oferta="$(vastai search offers "$OFERTAS" --type=on-demand -o dph --raw | python3 -c "
import json,sys
malos, ofertas_malas = set(sys.argv[1].split()), set(sys.argv[2].split())
for o in json.load(sys.stdin):
    if str(o['host_id']) not in malos and str(o['id']) not in ofertas_malas:
        print(o['id'], o['host_id'], o['gpu_name'].replace(' ','_'), o['compute_cap'], round(o['dph_total'],3), str(o.get('geolocation')).replace(' ','')); break
else: sys.exit('sin ofertas para el filtro')" "$DESCARTADOS" "$OFERTAS_MALAS")" || return 1
  read -r oid HOST_ID gpu cc dph geo <<< "$oferta"
  echo "intento $intento: oferta $oid, host $HOST_ID, $gpu (cc $cc), $geo, \$$dph/h"
  motor="motores/trt$TRT/${gpu}_cc$cc/$(basename "$CFG" .yaml).tar"
  EVENTOS="$RUN/control/eventos_$intento.csv"
  arranque="$RUN/control/arranque_$intento.env"
  printf '%s\n' "MANIFIESTO_URL=$(firmar GET "$RUN/control/manifiesto.txt")" "EVENTOS_URL=$(firmar PUT "$EVENTOS")" \
    "MOTOR_GET=$(firmar GET "$motor")" "MOTOR_PUT=$(firmar PUT "$motor")" "HUELLA_CC=${cc:0:1}.${cc:1:1}" \
    "CONFIG=$CFG" "TRABAJOS=4" | "${S3[@]}" cp - "s3://$R2_BUCKET/$arranque"
  ev instancia - crear_inicio
  out="$(vastai create instance "$oid" --image "$IMAGEN" --disk 40 --cancel-unavail --label "afora-$RUN-$intento" \
    --login "-u $REGISTRO_USUARIO -p $PULL_TOKEN docker.io" \
    --env "-e AFORA_ARRANQUE=$(firmar GET "$arranque" | base64 -w0 | tr '+/' '-_')" --raw --entrypoint bash --args /opt/afora_vc/scripts/e2e/arranque.sh 2>&1)" || true
  INSTANCIA="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['new_contract'])" "$out" 2>/dev/null)" || {
    echo "no se pudo crear: ${out//$PULL_TOKEN/***}"; OFERTAS_MALAS+=" $oid"; return 1; }
  echo "$INSTANCIA" > "$LOCAL/instancia_$intento.id"
  python3 -c "import json,sys; print(json.dumps(dict(zip(['oferta','host_id','gpu_name','compute_cap','dph_total','geolocation'], sys.argv[1].split()))))" "$oferta" > "$LOCAL/instancia.json"
}

# Vigila la instancia hasta trabajador_fin (0) o una falla (1). Mientras, mantiene el manifiesto al día.
vigilar() {
  local inicio=$SECONDS ok="" ultimo=0 lineas=-1 mod edad estado
  while :; do
    if [[ $(wc -l < "$LOCAL/subidos.txt") -ne $lineas ]] || { [[ $lineas -ge 0 ]] && ! kill -0 $SUBIDA 2>/dev/null && ! grep -qx FIN "$LOCAL/manifiesto.txt"; }; then
      lineas=$(wc -l < "$LOCAL/subidos.txt"); manifiesto
    fi
    if "${S3[@]}" cp "s3://$R2_BUCKET/$EVENTOS" "$LOCAL/instancia/eventos.csv" 2>/dev/null; then
      [[ -n $ok ]] || ! grep -q autoprueba_ok "$LOCAL/instancia/eventos.csv" || { ok=1; ev instancia - autoprueba_vista; }
      grep -q ',error:imagen:' "$LOCAL/instancia/eventos.csv" && { grep ',error:' "$LOCAL/instancia/eventos.csv"; return 2; }
      grep -q ',error:' "$LOCAL/instancia/eventos.csv" && { grep ',error:' "$LOCAL/instancia/eventos.csv"; return 1; }
      grep -q trabajador_fin "$LOCAL/instancia/eventos.csv" && return 0
      mod="$(aws s3api --endpoint-url "https://$R2_ACCOUNT_ID.r2.cloudflarestorage.com" head-object --bucket "$R2_BUCKET" \
        --key "$EVENTOS" --query LastModified --output text 2>/dev/null)" && ultimo=$(date -d "$mod" +%s)
      edad=$(( $(date +%s) - ultimo ))
      (( edad < LATIDO_MAX )) || { echo "sin latido hace ${edad} s"; return 1; }
    else
      estado="$(field "$INSTANCIA" actual_status 2>/dev/null || true)"
      [[ $estado != exited ]] || { echo "el contenedor terminó sin reportar"; return 1; }
      (( SECONDS - inicio < ARRANQUE_MAX )) || { echo "sin autoprueba en $ARRANQUE_MAX s (estado: ${estado:-?})"; return 1; }
    fi
    (( SECONDS < TOTAL_MAX )) || { echo "el aforo no terminó en $TOTAL_MAX s"; return 1; }
    sleep 5
  done
}

EXITO=""
for intento in $(seq 1 $INTENTOS); do
  lanzar "$intento" || continue
  r=0; vigilar || r=$?
  (( r == 0 )) && { EXITO=1; break; }
  vastai logs "$INSTANCIA" --tail 40 > "$LOCAL/instancia/vast_$intento.log" 2>&1 || true
  (( r == 2 )) && die "error de la imagen, no del host: no reintento (ver $LOCAL/instancia/vast_$intento.log)"
  ev instancia - "falla_intento_$intento"; destruir; DESCARTADOS+=" $HOST_ID"
done
[[ -n $EXITO ]] || die "sin éxito en $INTENTOS intentos (logs en $LOCAL/instancia/)"
ev local - trabajador_terminado
wait $SUBIDA || true

# --- Verificación y cierre. Los relojes de Vast van por NTP: sin corrección de reloj.
echo '{"offset_instancia_s": 0, "rtt_s": null}' > "$LOCAL/reloj.json"
# `s3 ls` no acepta --only-show-errors: sin "${S3[@]}".
aws s3 --endpoint-url "https://$R2_ACCOUNT_ID.r2.cloudflarestorage.com" ls "s3://$R2_BUCKET/$RUN/aftrk/" | tee "$LOCAL/aftrk_en_r2.txt"
ev local - verificado
destruir; trap - EXIT
FALTAN=0; for V in "$@"; do N="$(basename "$V")"; grep -q " ${N%.*}.aftrk$" "$LOCAL/aftrk_en_r2.txt" || { echo "falta: ${N%.*}.aftrk"; FALTAN=1; }; done
echo "listo: $LOCAL"; exit $FALTAN
