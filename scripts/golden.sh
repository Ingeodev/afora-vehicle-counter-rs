#!/usr/bin/env bash
# Referencias doradas en CPU: por familia, el resumen de tracks del .aftrk del clip de 6 s.
# Detecta cambios de comportamiento durante refactorizaciones.
#   scripts/golden.sh generar   # escribe tests/golden/<caso>.csv
#   scripts/golden.sh comparar  # vuelve a correr y compara con diff (sale con 1 si difiere)
set -euo pipefail
cd "$(dirname "$0")/.."

modo="${1:-comparar}"
[[ "$modo" == generar || "$modo" == comparar ]] || { echo "uso: $0 generar|comparar" >&2; exit 2; }

# Workspace (crates/afora-cli) o crate único (antes de la migración).
if [[ -d crates/afora-cli ]]; then
  cli_pkg=(-p afora-cli); ej_pkg=(-p afora-core --features aftrk)
else
  cli_pkg=(); ej_pkg=(--no-default-features --features onnx,ppyoloe,aftrk)
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p tests/golden
cargo build -q --release "${ej_pkg[@]}" --example aftrk_tracks
tracks="target/release/examples/aftrk_tracks"

# caso|familia|config|modo de pipeline
casos=(
  "yolo11_seq|yolo11|bench/configs/yolo11s_cpu.yaml|sequential"
  "ppyoloe_seq|ppyoloe|bench/configs/ppyoloe_s_cpu.yaml|sequential"
  "ppyoloe_staged|ppyoloe|bench/configs/ppyoloe_s_cpu.yaml|staged"
  "picodet_seq|picodet|bench/configs/picodet_l_cpu.yaml|sequential"
)
fallo=0
for c in "${casos[@]}"; do
  IFS='|' read -r caso familia config pipeline <<<"$c"
  cargo build -q --release "${cli_pkg[@]}" --no-default-features --features "onnx,$familia,aftrk"
  target/release/afora-cli run --config "$config" --output "$tmp/$caso" \
    --set output.video.enabled=false --set profiling.enabled=false \
    --set pipeline.mode="$pipeline" >"$tmp/$caso.log" 2>&1 \
    || { cat "$tmp/$caso.log"; exit 1; }
  "$tracks" "$tmp/$caso"/*.aftrk >"$tmp/$caso.csv"
  if [[ "$modo" == generar ]]; then
    cp "$tmp/$caso.csv" "tests/golden/$caso.csv"
    echo "$caso: $(($(wc -l <"$tmp/$caso.csv") - 1)) tracks"
  elif diff -q "tests/golden/$caso.csv" "$tmp/$caso.csv" >/dev/null; then
    echo "$caso: igual"
  else
    echo "$caso: DIFIERE"; diff "tests/golden/$caso.csv" "$tmp/$caso.csv" | head -20; fallo=1
  fi
done
exit "$fallo"
