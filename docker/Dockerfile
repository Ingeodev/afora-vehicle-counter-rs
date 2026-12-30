# Imagen de procesamiento de afora_vc para instancias con GPU NVIDIA (Vast.ai).
# Se construye con scripts/docker/build.sh, que pasa ../aftrk como contexto extra.
#
# Etapa 1 compila sin CUDA: cudarc carga libcuda al ejecutar y ort descarga ONNX Runtime ya
# compilado. Etapa 2 parte de la base mínima oficial de CUDA (solo cudart) e instala solo lo
# que piden los proveedores de ONNX Runtime (readelf): cuBLAS, cuFFT, cuDNN 9 y TensorRT 10.
# Capas de lo que menos cambia a lo que más: una actualización de código baja solo la última.

# ---------- Etapa 1: compilación ----------
FROM ubuntu:24.04 AS compilacion
ARG RUST_VERSION=1.94.0
ARG FEATURES=cuda,aftrk,profiling,ppyoloe
ENV DEBIAN_FRONTEND=noninteractive PATH=/root/.cargo/bin:$PATH
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      build-essential pkg-config clang libclang-dev libssl-dev curl ca-certificates ffmpeg \
      libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libswresample-dev libavdevice-dev libavfilter-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$RUST_VERSION"
COPY --from=aftrk . /src/aftrk
WORKDIR /src/afora_vc
COPY Cargo.toml Cargo.lock ./
COPY crates crates
COPY assets/fonts assets/fonts
RUN --mount=type=cache,target=/root/.cargo/registry --mount=type=cache,target=/src/afora_vc/target \
    cargo build --release -p afora-cli --no-default-features --features "$FEATURES" \
    && mkdir -p /out/lib \
    && cp target/release/afora-cli /out/ \
    && cp -L target/release/libonnxruntime_providers_*.so /out/lib/
# Clip sintético para construir el motor de TensorRT sin videos reales (solo depende del modelo).
RUN ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc2=size=2560x1440:rate=15 -t 2 \
      -c:v libx265 -preset ultrafast /out/calentar.mp4

# ---------- Etapa 2: ejecución ----------
FROM nvidia/cuda:12.6.3-base-ubuntu24.04
ARG TRT_VERSION=10.9.0.34-1+cuda12.8
ENV DEBIAN_FRONTEND=noninteractive NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
# Bibliotecas de NVIDIA (la capa grande; cambia solo al actualizar CUDA, cuDNN o TensorRT).
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      libcublas-12-6 libcufft-12-6 libcudnn9-cuda-12 \
      "libnvinfer10=$TRT_VERSION" "libnvinfer-plugin10=$TRT_VERSION" "libnvonnxparsers10=$TRT_VERSION" \
    && apt-mark hold libnvinfer10 libnvinfer-plugin10 libnvonnxparsers10 \
    # El recurso del builder para Windows (1.9 GB) solo sirve para compilar motores de Windows.
    && rm -f /usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource_win.so* \
    && rm -rf /var/lib/apt/lists/*
# NVRTC: el kernel del preprocesado en GPU se compila al arrancar. Capa aparte para no rehacer la grande.
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nvrtc-12-6 \
    && rm -rf /var/lib/apt/lists/*
# FFmpeg (solo bibliotecas) y utilidades del trabajador.
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      libavcodec60 libavformat60 libavutil58 libswscale7 libswresample4 libavdevice60 libavfilter9 \
      curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/afora_vc
# Misma estructura que el repositorio: las configs usan rutas relativas (./assets/models/...).
COPY --from=compilacion /out/lib/ target/release/
COPY assets/models/ppyoloe_plus_s/ppyoloe_plus_crn_s_80e_coco.onnx assets/models/ppyoloe_plus_s/
COPY --from=compilacion /out/calentar.mp4 assets/calentar.mp4
COPY bench/configs bench/configs
COPY scripts/e2e scripts/e2e
COPY --from=compilacion /out/afora-cli target/release/
ENV LD_LIBRARY_PATH=/opt/afora_vc/target/release
ARG VERSION=dev
ENV AFORA_IMAGEN=$VERSION
LABEL org.opencontainers.image.revision=$VERSION
ENTRYPOINT ["bash", "/opt/afora_vc/scripts/e2e/arranque.sh"]
