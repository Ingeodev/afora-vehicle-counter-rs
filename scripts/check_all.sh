#!/usr/bin/env bash
# Matriz de compilación y pruebas del workspace (hace las veces de CI mientras no exista).
#   scripts/check_all.sh            pruebas CPU por familia, CUDA compilado, RK3588 si hay librga
#   scripts/check_all.sh --golden   además compara con las referencias doradas
set -euo pipefail
cd "$(dirname "$0")/.."
paso() { echo "== $*"; }

paso "núcleo sin dependencias ni cfg de backend"
nativos="$(cargo tree -q -p afora-core -e normal --features aftrk,profiling | grep -cE '(^|[ ─])(ort|rga|rknpu2|cudarc) v' || true)"
[[ "$nativos" == 0 ]] || { echo "afora-core depende de un backend"; exit 1; }
if grep -rnE 'cfg.*feature = "(onnx|cuda|rk3588)"' crates/afora-core; then echo "cfg de backend en afora-core"; exit 1; fi

paso "afora-core"
cargo test -q -p afora-core --features aftrk,profiling

for familia in yolo11 ppyoloe picodet; do
  paso "afora-cli CPU $familia"
  cargo test -q -p afora-cli --no-default-features --features "onnx,$familia,aftrk,profiling"
done

paso "afora-cli CUDA (solo compilación)"
cargo check -q -p afora-cli --no-default-features --features cuda,ppyoloe,aftrk,profiling

if pkg-config --exists librga 2>/dev/null; then
  paso "afora-cli RK3588"
  cargo check -q -p afora-cli --no-default-features --features rk3588,yolo11,aftrk
else
  echo "aviso: sin librga (pkg-config); RK3588 no se verificó"
fi

if [[ "${1:-}" == --golden ]]; then
  paso "referencias doradas"
  scripts/golden.sh comparar
fi
echo "todo bien"
