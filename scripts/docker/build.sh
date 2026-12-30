#!/usr/bin/env bash
# Construye la imagen de procesamiento (docker/Dockerfile) y verifica que el binario y las
# bibliotecas resuelvan sin GPU. La etiqueta es el commit (con -sucio si hay cambios sin commit).
#
#   build.sh [REPOSITORIO]     por defecto afora-vc (local); p. ej. usuario/afora-vc para publicar
#   build.sh REPOSITORIO push  además la sube al registro (docker login previo)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO="${1:-afora-vc}"
# -I: el reordenamiento de [[patch.unused]] que cargo hace en Cargo.lock con los parches locales no cuenta.
TAG="$(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet -I'^(\[\[patch\.unused\]\]|name = .*|version = .*)?$' HEAD -- crates Cargo.lock docker || echo -sucio)"
IMG="$REPO:ppyoloe-$TAG"

DOCKER_BUILDKIT=1 docker build -f "$ROOT/docker/Dockerfile" --build-context aftrk="$ROOT/../aftrk" \
  --build-arg VERSION="$TAG" -t "$IMG" "$ROOT"

# Sin GPU: el binario arranca y cada biblioteca de ONNX Runtime encuentra sus dependencias.
docker run --rm --entrypoint bash "$IMG" -c '
  target/release/afora-cli --help >/dev/null && echo "binario: ok"
  ldconfig -p | grep -q libnvrtc.so.12 && echo "libnvrtc.so.12: ok" || { echo "libnvrtc.so.12: FALTA"; exit 1; }
  for f in target/release/lib*.so; do
    faltan=$(ldd "$f" | grep "not found" | grep -v libcuda.so || true)
    [ -z "$faltan" ] && echo "$(basename $f): ok" || { echo "$(basename $f): FALTA $faltan"; exit 1; }
  done'
docker image ls "$REPO" --format '{{.Repository}}:{{.Tag}}  {{.Size}}' | head -3
[[ "${2:-}" == push ]] && docker push "$IMG"
echo "$IMG"
