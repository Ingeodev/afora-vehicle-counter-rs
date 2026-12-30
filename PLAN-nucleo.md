# Plan: núcleo compartido y crates adaptadores por entorno

Decisión (29-12-2026): opción 2. Un núcleo sin dependencias nativas y un crate de adaptadores
por entorno (CPU, CUDA, RK3588 y, más adelante, Mac). El núcleo cambia una vez para todos y
cada backend se adapta. Se migra **antes** del preprocesamiento en GPU, porque esa pieza es la
que más tensiona el diseño.

**Regla de oro de la migración:** no cambia el comportamiento. Al terminar cada fase, los
`.aftrk` de referencia son byte a byte iguales a los de antes, y todas las pruebas pasan.

## 0. Avance (rama `refactor_crates`)

Hecho el 29-12-2026: F0, F1 y F2, con las referencias doradas idénticas byte a byte (`scripts/golden.sh comparar`).

| Crate | Contenido real |
|---|---|
| `afora-core` | Todo lo común, incluidas las familias de modelo (Rust puro, todas compiladas), el preprocesador CPU, FFmpeg y el suscriptor aftrk (feature `aftrk`). Sin `ort`, `rga`, `rknpu2` ni `cfg` de backend. |
| `afora-onnx` | `OnnxRuntime` y `OnnxBackend`. CPU por defecto; la feature `cuda` agrega CUDA, TensorRT y NVDEC. |
| `afora-rknn` | `RknnRuntime`, `RknnPreprocessor` y `RknnBackend`. Fuera de `default-members`: necesita librga para compilar. |
| `afora-cli` | Binario y raíz de composición (`afora_cli::platform()`), `feature_validation.rs` y las pruebas de integración. |

Cambios respecto a lo previsto, por ser más simples con el mismo resultado:
- **Objetos de trait en vez de genéricos.** `Detector` guarda `Box<dyn InferenceRuntime>`, `Arc<dyn Preprocessor>`, `Arc<dyn Postprocessor>` y `Arc<dyn ModelFamily>`. El despacho dinámico se paga una vez por lote, no por píxel. `JobRunner` y los pipelines no cambiaron de forma.
- **FFmpeg queda en el núcleo.** Está en todos los entornos (CPU, CUDA, RK3588 con MPP, Mac con VideoToolbox); separarlo pedía dos puertos con una sola implementación. Se separará cuando el preprocesamiento en GPU necesite su propia ingesta (sección 6).
- **NVDEC sin `cfg`.** Solo usa la API de FFmpeg; se activa si `input.nvdec` y el backend lo declara (`BackendInfo.nvdec`).
- **Un crate ONNX para CPU y CUDA.** Comparten `OnnxRuntime`; CUDA es una feature. El código propio de CUDA (kernels, NV12 a tensor) irá en `afora-cuda`.
- **aftrk sigue como feature del núcleo.** No depende del entorno.
- **F4 parcial:** `scripts/check_all.sh` corre la matriz (núcleo limpio, pruebas CPU por familia, CUDA compilado, RK3588 si hay librga). Falta la CI.
- **F5 hecha en la 3090 (29-12-2026):** con `bench/barridos/equivalencia.txt`, los tracks de base (CUDA f32), warm_trt y trt son idénticos a los del cribado anterior a la migración. Tiempo de proceso (mediana de 3): base 20,1 s (antes 21,1 s), trt 17,4 s (antes 17,4 s).
- **`afora-cuda` (29-12-2026):** `CudaBackend` = ONNX con CUDA + preprocesado en la GPU (`detection.gpu_preprocess`). En vez del puerto `FrameIngest` de la sección 6 se usó algo más chico: `Frame.device` (`Arc<dyn DeviceImage>`), un `DeviceFrameMapper` que la fuente de video llama por frame (NV12 de NVDEC o I420 de software subido a la GPU) y `TensorData::Device`, que ONNX Runtime enlaza sin copiar. El kernel (NVRTC, `kernel.cu`) repite el escalado de `fast_image_resize`: en la 4090 difiere del `CPUPreprocessor` en a lo sumo un nivel de u8.
- **Resultados en una 4090 de Vast (24 vCPU EPYC 7K62, sin NVDEC), PP-YOLOE s, 3 min:** base CPU 480 s por hora de video (7,5x); GPU con 3 videos 101 s/h (35,5x, 72 h en ~2,0 h) con 1,29 % de degradación (313 frente a 311 vehículos); TensorRT FP16 + GPU, una corrida limpia de 93 s/h (38,8x). Las demás corridas de TensorRT salieron con la CPU del host saturada y no sirven. Datos: `bench/vast/barridos/gpu_preprocess`, `gpu_trt`, `gpu_cubico`.
- **NVDEC:** ni la 3090 (host 3497) ni la 4090 (host 501595) lo exponen (`CUDA_ERROR_NO_DEVICE` en `cuvidGetDecoderCaps`); solo la L4 lo tuvo. Con decodificación por software la CPU vuelve a ser el límite a partir de 3-4 videos.
- **Imagen Docker y aforo sin SSH (29-12-2026):** `docker/Dockerfile` (5,8 GB, privada en Docker Hub `ingeodev/afora-vc`), `scripts/e2e/arranque.sh` como ENTRYPOINT y `scripts/e2e/aforo_v2.sh` como orquestador, con control por R2 y motores de TensorRT por huella de GPU en `motores/` de R2. En la 3090, 3 videos de 30 min quedan en R2 en 4,1 min (antes 20,9); la instancia procesa a los 43 s de pedirla. Informe, sección 17.
- **Pendiente:** descargas en paralelo en `arranque.sh` (hoy baja un video a la vez, así que el segundo y el tercero esperan la descarga del anterior aunque la máquina ya esté lista; en paralelo, hasta el tope de `TRABAJOS`, los tres arrancarían juntos y la prueba de la sección 17 bajaría ~30 s); host con NVDEC para medir el camino completo en GPU; el 1,29 % restante (conversión YUV a RGB de swscale frente a la del kernel); modelos u8 NHWC en la GPU (el `_u8` de TensorRT no sirve hoy); `device_id` distinto de 0; mover `detection.runtime.tensorrt` a una sección por backend (A5); CI; verificar `afora-rknn` en la placa (no compila en x86 sin librga).

## 1. Estado actual: dónde se filtra el backend al código común

| # | Acoplamiento | Dónde | Por qué molesta |
|---|---|---|---|
| A1 | La aplicación elige adaptadores con alias de compilación (`PreprocessorImpl`, `RuntimeImpl`, `PostprocessorImpl`) | `detector/application/detector.rs:3-5` | La capa de aplicación depende de `adapters/`; el núcleo no puede compilar sin un backend |
| A2 | Un puerto usa la tabla del preprocesador de CPU | `detector/ports/tensor_input.rs:2` (`NORM_F32_LUT`) | Puerto que depende de un adaptador |
| A3 | La validación y el reporte leen el backend y la familia compilados | `job_config_validation.rs:5-6`, `job_runner.rs:280-281` | La aplicación conoce las constantes de los adaptadores |
| A4 | NVDEC con `#[cfg(feature = "cuda")]` dentro del lector genérico | `media_source/adapters/video_source.rs` | Código de un backend dentro del adaptador común |
| A5 | `RuntimeConfig.tensorrt` en la configuración pública | `job/domain/job_config.rs` | Opción de CUDA en el esquema de todos |
| A6 | `#[cfg(feature = "aftrk")]` repartido en la aplicación (7 sitios) | `job_runner.rs`, `job_config_validation.rs`, `tracking_subscriber_factory.rs` | Un suscriptor opcional condiciona el caso de uso |
| A7 | Opciones que un backend ignora en silencio | `detection.resize_filter` (solo CPU), `input.frame_step`, TensorRT | Un mismo YAML daría resultados distintos según el entorno, sin avisar |
| A8 | FFmpeg en `shared` | `shared/utilities/video_probe.rs` | El núcleo arrastra una dependencia nativa |
| A9 | Las fábricas viven junto a los adaptadores que nombran | `pipeline_factory.rs`, `tracker_factory.rs`, `media_source_factory.rs`, `tracking_subscriber_factory.rs` | Son raíz de composición, no núcleo |

La rama `rk3588` no tiene commits que no estén en `cuda`, así que no hay trabajo que rebasar.
`rga-rs` no está en la máquina x86, así que RK3588 se verifica con `cargo check`, sin enlazar
(ver la sección 5).

## 2. Estructura destino (workspace de Cargo)

```
afora-rust/afora_vc/
├── Cargo.toml                    # [workspace]
├── crates/
│   ├── afora-core/               # sin dependencias nativas
│   ├── afora-models/             # postprocesadores por familia (Rust puro)
│   ├── afora-media-ffmpeg/       # lector, prueba de video y escritor con FFmpeg (CPU, CUDA, Mac)
│   ├── afora-sinks/              # suscriptores: logger, video anotado, aftrk (feature)
│   ├── afora-backend-cpu/        # ONNX Runtime CPU
│   ├── afora-backend-cuda/       # ONNX Runtime CUDA/TensorRT, NVDEC, luego preprocesamiento CUDA
│   ├── afora-backend-rk3588/     # RKNPU2, RGA, luego MPP
│   └── afora-cli/                # raíz de composición: un binario por entorno
└── tests/ → crates/afora-cli/tests/   # integración de extremo a extremo
```

Dependencias (las flechas apuntan a lo que se usa):

```
afora-cli ──► afora-backend-{cpu|cuda|rk3588} ──► afora-core
    │                 │                               ▲
    ├──► afora-media-ffmpeg ──────────────────────────┤
    ├──► afora-models ────────────────────────────────┤
    └──► afora-sinks ─────────────────────────────────┘
```

| Crate | Contenido | Dependencias nativas | `cfg` de backend |
|---|---|---|---|
| `afora-core` | Dominio, puertos, aplicación (`Detector` y `JobRunner` genéricos), pipeline, tracker, configuración y validación, `stacktrace!`, preprocesador CPU de referencia, `AforaError` | ninguna | **prohibido** |
| `afora-models` | Postprocesadores de YOLO11, PP-YOLOE, PicoDet, RT-DETR y RF-DETR, y `preprocess_spec()` de cada familia | ninguna | ninguno (ver D1) |
| `afora-media-ffmpeg` | `VideoSource`, `BandConverter`, `probe_video`, escritor de video y un gancho de aceleración por hardware (D3) | ffmpeg | ninguno |
| `afora-sinks` | `LoggerSubscriber`, `VideoWriterSubscriber`, `AftrkWriterSubscriber` (feature `aftrk`) | ffmpeg, aftrk | solo `aftrk`, dentro del crate |
| `afora-backend-cpu` | `OnnxRuntime` con el proveedor de CPU | ort | — |
| `afora-backend-cuda` | `OnnxRuntime` con CUDA y TensorRT, NVDEC (implementa el gancho de D3) | ort/cuda, ort/tensorrt | — |
| `afora-backend-rk3588` | `RknnRuntime`, `RknnPreprocessor` | rknpu2, rga | — |
| `afora-cli` | `main`, elección del backend y la familia, fábricas | — | el **único** lugar con `cfg` de backend |

Cada backend exporta lo mismo, para que la CLI los trate igual:

```rust
pub struct Backend;                     // implementa el trait de núcleo `BackendProvider`
impl BackendProvider for Backend {
    type Preprocessor: Preprocessor;
    type Runtime: InferenceRuntime;
    fn info() -> BackendInfo;           // nombre y capacidades (reemplaza COMPILED_BACKEND, A3)
    fn video_accel() -> Option<Box<dyn VideoAccel>>;   // NVDEC, MPP... (A4)
}
```

`BackendInfo.capacidades` declara qué opciones soporta el backend: filtros, `frame_step`,
TensorRT, NVDEC, etc. La validación **rechaza** lo que el backend no soporte, en vez de
ignorarlo (A7).

## 3. Fases

Cada fase termina con pruebas verdes y la equivalencia de la sección 4, y se hace commit por fase.

### F0. Red de seguridad (0,5 días)
- `scripts/check_all.sh`: compila y prueba la matriz actual. Corre `cargo test` con CPU para cada
  familia disponible, `cargo build` con `cuda,ppyoloe` y `cargo check` con `rk3588` (si `rga-rs`
  no está, lo informa y no falla).
- Referencias doradas: con el binario actual en CPU, guardar el volcado de `aftrk_tracks` del clip
  de 6 s (`clip_5m00_6s.mp4`) por familia (yolo11, ppyoloe, picodet), y del clip de 3 min en
  ppyoloe. Van en `tests/golden/`, que es texto pequeño y se versiona.
- `scripts/golden.sh`: vuelve a generar los volcados y los compara con `diff`.

### F1. Desacoplar dentro del crate actual, sin mover archivos (1 día)
Se corrige cada acoplamiento donde está; así el diff de F2 es solo mover código.
1. **A1:** `Detector<P: Preprocessor, R: InferenceRuntime, Post: Postprocessor>` y `JobRunner<B: BackendProvider>`
   genéricos (despacho estático, sin costo en tiempo de ejecución). Los alias `*Impl` salen de
   `application/` y quedan solo en un módulo `composicion.rs`, la futura `afora-cli`.
2. **A2:** la tabla de normalización pasa al dominio del detector (`preprocess_spec`), y el puerto la importa de ahí.
3. **A3:** `BackendInfo` y `FamilyInfo` se pasan al validador y al reporte; desaparecen las constantes `COMPILED_*` fuera de la composición.
4. **A4:** trait `VideoAccel { fn attach(&self, ctx: &mut DecoderContext) }` en el lector. El código
   de NVDEC sale de `video_source.rs` y se mueve a un módulo CUDA que lo implementa. `input.nvdec` se
   convierte en `input.hw_decode` (true por defecto); se acepta `nvdec` como alias por compatibilidad.
5. **A5:** `detection.runtime.tensorrt` pasa a `detection.runtime.cuda.tensorrt`. Se acepta la ruta
   vieja con un aviso de obsoleta, y se actualizan los YAML de `bench/configs/`.
6. **A6:** el suscriptor `aftrk` lo registra la composición. `JobRunner` recibe una lista de
   suscriptores y no sabe cuáles son.
7. **A7:** `BackendInfo.capacidades` y su validación. RK3588 declara `resize_filter`: solo lo que RGA
   soporte, a verificar en la placa.
8. **A9:** las fábricas se mueven a `composicion.rs`.

### F2. Workspace y mudanza (0,5 a 1 día)
- `Cargo.toml` raíz con `[workspace]` y `[workspace.dependencies]`, para fijar `ort`, `ffmpeg-next` y `serde` en un solo lugar.
- `git mv` de módulos a sus crates según la tabla de la sección 2, para conservar el historial.
- **A8:** `probe_video` se mueve a `afora-media-ffmpeg`.
- Las pruebas unitarias viajan con su módulo; las de integración (`tests/phase*.rs`) se mueven a `afora-cli/tests/`.
- Comprobación automática en `check_all.sh`: `cargo tree -p afora-core` **no** puede listar `ort`,
  `ffmpeg`, `rga` ni `rknpu2`, y `grep 'cfg(feature = "(onnx|cuda|rk3588)")'` en `afora-core` debe dar cero.

### F3. Binarios por entorno (0,5 días)
- `afora-cli` con las features `cpu`, `cuda` y `rk3588`, que solo eligen el crate de backend, más las features de familia (D1).
- `feature_validation.rs` se mueve a `afora-cli`, la única que combina backend y familia.
- Ejemplo de compilación: `cargo build -p afora-cli --release --no-default-features --features cuda,ppyoloe,aftrk,profiling`.
- `aftrk_tracks` pasa a ser un ejemplo de `afora-sinks`.

### F4. Scripts, CI y documentación (0,5 días)
- `scripts/vast/run.sh` y `sweep.sh`: el `cargo build` con `-p afora-cli`, y la ruta del binario.
- CI (o `check_all.sh` mientras no haya CI): CPU con pruebas, CUDA solo compilación, RK3588 con
  `cargo check --target aarch64-unknown-linux-gnu` y `cargo clippy` por backend.
- Actualizar las skills `afora-vc-backends` y `afora-vc-arquitectura`, el README y PLAN-v2 (las fases 12 a 14 apuntan a los crates nuevos).

### F5. Equivalencia final (0,5 días)
- Referencias doradas en CPU: idénticas (`scripts/golden.sh`).
- CUDA en Vast (3090 bajo demanda, ~10 min): la base del clip de 3 min con `n2_s640_k1` debe dar el mismo
  volcado que `bench/vast/20261229-092016_ppyoloe_s_cuda/output/cam_10_3min.aftrk`, y el mismo tiempo dentro del 5 %.
- RK3588: solo `cargo check` hasta tener la placa o la imagen de compilación cruzada.

**Total estimado: 3 a 3,5 días.** El riesgo está en F1.1 (genéricos en `Detector`, `JobRunner` y los
pipelines) y en F1.4 (el gancho de FFmpeg con punteros crudos).

## 4. Cómo se verifica que no cambió nada

| Qué | Cómo | Cuándo |
|---|---|---|
| Resultados | `scripts/golden.sh`: `diff` de los volcados de `aftrk_tracks` | al final de cada fase |
| Pruebas | `scripts/check_all.sh` | al final de cada fase |
| Rendimiento CUDA | Fila `n2_s640_k1` con `sweep.sh` (3 repeticiones), dentro del 5 % de 196 s/h | F5 |
| Núcleo limpio | `cargo tree -p afora-core` sin nativos y cero `cfg` de backend | desde F2 |

## 5. Decisiones abiertas

- **D1. Familias de modelo:** hoy son una por binario, con 10 combinaciones bloqueadas por
  `compile_error!`. Como los postprocesadores son Rust puro, podrían compilarse todos en
  `afora-models` y elegirse en tiempo de ejecución con `detection.family`. Eso simplificaría la matriz
  de compilación y las pruebas. **Propuesta: mantener una por binario en esta migración**, para no
  cambiar el comportamiento, y decidirlo después.
- **D2. Nombres de los crates:** `afora-*` como arriba, o con el prefijo `afora_vc_*` para distinguirlos de los crates de Afora Desktop.
- **D3. Gancho de aceleración en FFmpeg:** `VideoAccel` recibe el contexto del decodificador
  (puntero crudo de FFmpeg). Vive en `afora-media-ffmpeg`, no en el núcleo, así que no viola la
  regla de "ningún tipo nativo cruza un puerto del núcleo".
- **D4. `aftrk` como dependencia de ruta** (`../aftrk`): sigue así hasta que exista su repositorio.

## 6. Después de la migración: preprocesamiento en GPU

Con la estructura nueva, el preprocesamiento en GPU entra solo en `afora-backend-cuda`:
- Un puerto nuevo en el núcleo, `FrameIngest` (lector + preprocesador), que entrega lotes de
  tensores listos. Por defecto se implementa con `afora-media-ffmpeg` y el preprocesador de CPU, que es lo de hoy.
- CUDA lo implementa con NVDEC, un kernel de NV12 a tensor (NPP o propio) y entrada por IoBinding desde memoria de la GPU.
- RK3588 lo implementará con MPP y RGA. Mac, con VideoToolbox.
- El tipo `Frame` del núcleo no lleva memoria de la GPU: la imagen para el video anotado se baja solo si se pide.
