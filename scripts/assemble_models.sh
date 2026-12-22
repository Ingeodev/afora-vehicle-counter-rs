#!/usr/bin/env bash
# Une los ONNX que llegaron partidos (*.onnx.part00, part01…), verifica su SHA-256
# y borra las partes. Uso, desde la raíz de afora_vc:  bash scripts/assemble_models.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
shopt -s nullglob
for first in "$ROOT"/assets/models/*/*.onnx.part00; do
  out="${first%.part00}"
  cat "$out".part* > "$out.tmp"
  expected="$(cat "$out.sha256")"
  actual="$(sha256sum "$out.tmp" | awk '{print $1}')"
  if [[ "$expected" != "$actual" ]]; then
    echo "ERROR: SHA-256 no coincide para $out" >&2; rm -f "$out.tmp"; exit 1
  fi
  mv "$out.tmp" "$out"
  rm -f "$out".part*
  echo "OK: $out"
done
