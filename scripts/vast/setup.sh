#!/usr/bin/env bash
# Se ejecuta EN la instancia (vía ssh). Instala lo necesario una sola vez y muestra la GPU.
# La prueba real de NVDEC la hace run.sh con el video subido.
set -euo pipefail
mkdir -p /workspace
MARK=/workspace/.afora_setup_v2
export DEBIAN_FRONTEND=noninteractive

if [[ ! -f "$MARK" ]]; then
  apt-get update -qq
  apt-get install -y -qq build-essential pkg-config clang libclang-dev libssl-dev rsync curl git ffmpeg time \
    libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libswresample-dev \
    libavdevice-dev libavfilter-dev >/dev/null
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
  touch "$MARK"
fi

# TensorRT 10 para `detection.runtime.tensorrt`, del repositorio CUDA que trae la imagen. Se
# prefiere una compilación para CUDA <= 12.8: la imagen trae CUDA 12.6 y el driver del host
# puede no admitir la 12.9.
TRT_MARK=/workspace/.afora_tensorrt_v1
if [[ ! -f "$TRT_MARK" ]]; then
  apt-get update -qq
  TRT_VERSION="$(apt-cache madison libnvinfer10 | awk '{print $3}' | grep -E '\+cuda12\.[0-8]$' | head -1)"
  [[ -n "$TRT_VERSION" ]] || TRT_VERSION="$(apt-cache madison libnvinfer10 | awk '{print $3}' | grep -E '\+cuda12' | head -1)"
  if [[ -n "$TRT_VERSION" ]]; then
    apt-get install -y -qq "libnvinfer10=$TRT_VERSION" "libnvinfer-plugin10=$TRT_VERSION" \
      "libnvonnxparsers10=$TRT_VERSION" >/dev/null
    echo "TensorRT $TRT_VERSION instalado"
    touch "$TRT_MARK"
  else
    echo "AVISO: no encontré TensorRT 10 para CUDA 12 en apt"
  fi
fi

# Misma versión que la máquina de desarrollo: cargo 1.101 cambió el layout de target/build
# y el build.rs de ort-sys rc.10 (copy-dylibs) deja las librerías CUDA en el lugar equivocado.
RUST_VERSION=1.94.0
~/.cargo/bin/rustup toolchain install "$RUST_VERSION" --profile minimal >/dev/null 2>&1
~/.cargo/bin/rustup default "$RUST_VERSION" >/dev/null

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
if ffmpeg -hide_banner -hwaccels 2>/dev/null | grep -q cuda; then echo "ffmpeg: hwaccel cuda disponible"
else echo "AVISO: ffmpeg sin hwaccel cuda"; fi
