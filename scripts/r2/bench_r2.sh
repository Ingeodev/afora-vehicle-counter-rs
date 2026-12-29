#!/usr/bin/env bash
# Mide la transferencia con Cloudflare R2 usando un archivo de datos aleatorios (no videos reales).
#
#   bench_r2.sh subir [MB] [CONCURRENCIAS]   sube desde esta máquina; por defecto 420 MB y "1 4 8 16"
#   bench_r2.sh firmar OBJETO [SEGUNDOS]      URL firmada de lectura (por defecto 2 h) para la instancia
#   bench_r2.sh borrar                        borra los objetos de prueba (prefijo bench/)
#
# Credenciales en ~/.config/afora/r2.env (R2_ACCOUNT_ID, R2_BUCKET, R2_ACCESS_KEY_ID,
# R2_SECRET_ACCESS_KEY), nunca en el repositorio. La instancia solo recibe URLs firmadas.
# Resultado: una línea CSV por medición en bench/r2/subida.csv.
set -euo pipefail
export LC_ALL=C  # punto decimal en el CSV
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -a; source "${R2_ENV:-$HOME/.config/afora/r2.env}"; set +a
# CLI de AWS contra el endpoint S3 de R2. Sin checksums automáticos: R2 no los admite todos.
export AWS_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" AWS_DEFAULT_REGION=auto \
  AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
S3=(aws s3 --endpoint-url "https://$R2_ACCOUNT_ID.r2.cloudflarestorage.com" --only-show-errors)
OUT="$ROOT/bench/r2"; mkdir -p "$OUT"

case "${1:-}" in
  subir)
    MB="${2:-420}" CONC="${3:-1 4 8 16}"
    SRC="$(mktemp -d)/aleatorio_${MB}MB.bin"; trap 'rm -rf "$(dirname "$SRC")"' EXIT
    head -c "$((MB * 1024 * 1024))" /dev/urandom > "$SRC"
    [[ -f $OUT/subida.csv ]] || echo "fecha,mb,concurrencia,segundos,mb_por_s,mbps" > "$OUT/subida.csv"
    for C in $CONC; do
      T0=$(date +%s.%N)
      # Partes de 16 MB, C a la vez: la concurrencia va en un config propio de la CLI.
      export AWS_CONFIG_FILE="$(dirname "$SRC")/config"
      printf '[default]\ns3 =\n  max_concurrent_requests = %d\n  multipart_threshold = 16MB\n  multipart_chunksize = 16MB\n' "$C" > "$AWS_CONFIG_FILE"
      "${S3[@]}" cp "$SRC" "s3://$R2_BUCKET/bench/aleatorio_${MB}MB_c$C.bin"
      S=$(awk "BEGIN{print $(date +%s.%N) - $T0}")
      LINE=$(awk -v mb="$MB" -v c="$C" -v s="$S" 'BEGIN{printf "%s,%d,%d,%.1f,%.1f,%.0f", strftime("%Y-%m-%dT%H:%M:%S"), mb, c, s, mb/s, mb*8.388608/s}')
      echo "$LINE" | tee -a "$OUT/subida.csv"
    done
    ;;
  firmar)
    "${S3[@]}" presign "s3://$R2_BUCKET/${2:?objeto}" --expires-in "${3:-7200}"
    ;;
  borrar)
    "${S3[@]}" rm "s3://$R2_BUCKET/bench/" --recursive
    ;;
  *) echo "uso: bench_r2.sh subir [MB] [CONCURRENCIAS] | firmar OBJETO [SEGUNDOS] | borrar"; exit 1 ;;
esac
