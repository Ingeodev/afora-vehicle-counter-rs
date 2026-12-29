#!/usr/bin/env bash
# Sonda de NVDEC: crea una instancia en cada oferta, decodifica un HEVC sintético con NVDEC y
# la destruye. No sube nada del repositorio ni videos reales.
#
#   probe_nvdec.sh OFERTA [OFERTA ...]    resultado en bench/vast/sondas/<oferta>.txt
set -euo pipefail
VAST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=vast.sh
source "$VAST_DIR/vast.sh"
[[ $# -gt 0 ]] || die "uso: probe_nvdec.sh OFERTA [OFERTA ...]"
OUT="$ROOT/bench/vast/sondas"; mkdir -p "$OUT" "$ROOT/.vast"

PROBE='set -u
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "caps: ${NVIDIA_DRIVER_CAPABILITIES:-?}"
ls /usr/lib/x86_64-linux-gnu/libnvcuvid.so* 2>/dev/null | head -1 || echo "sin libnvcuvid"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null && apt-get install -y -qq ffmpeg >/dev/null 2>&1
ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc2=size=1920x1080:rate=15 -t 10 -c:v libx265 -preset ultrafast /tmp/s.mp4
T0=$(date +%s.%N)
if ffmpeg -hide_banner -loglevel error -hwaccel cuda -hwaccel_output_format cuda -i /tmp/s.mp4 -f null - 2>/tmp/e.txt && [ ! -s /tmp/e.txt ]; then
  echo "NVDEC: ok ($(awk "BEGIN{print $(date +%s.%N) - $T0}") s para 150 frames 1080p)"
else echo "NVDEC: falla"; head -3 /tmp/e.txt; fi'

probe() {
  local oid="$1" STATE="$ROOT/.vast/probe_$1" log="$OUT/$1.txt" out id
  out="$(vastai create instance "$oid" --image "$VAST_IMAGE" --disk 20 --ssh --direct --env "$VAST_DOCKER_ENV" --raw)"
  id="$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['new_contract'])" "$out")" \
    || { echo "oferta $oid: no se pudo crear: $out" | tee "$log"; return; }
  echo "$id" > "$STATE"
  # Pase lo que pase, la instancia se destruye.
  trap 'vastai destroy instance '"$id"' -y >/dev/null 2>&1; rm -f '"$STATE"'' RETURN
  for _ in $(seq 1 60); do
    [[ "$(field "$id" actual_status)" == running ]] && remote true </dev/null 2>/dev/null && break
    sleep 10
  done
  { echo "oferta $oid, instancia $id, host $(field "$id" host_id)"; remote "$PROBE" 2>&1 | grep -v -e Welcome -e 'Have fun' || echo "sin acceso SSH"; } > "$log"
  cat "$log"
}

for oid in "$@"; do probe "$oid" & done
wait
vastai show instances --raw | python3 -c "import json,sys; print(len(json.load(sys.stdin)), 'instancias activas')"
