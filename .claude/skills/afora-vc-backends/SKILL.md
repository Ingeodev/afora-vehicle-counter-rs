---
name: "afora-vc-backends"
description: "Estrategia multiplataforma de afora_vc: features por backend (CPU, CUDA, RK3588), aislamiento del código nativo y FFI, y compilación cruzada a aarch64 para la Orange Pi. Usar al tocar features de Cargo, cfg, adaptadores nativos, crates de FFI o builds para otro target."
---

# afora_vc: backends, código nativo y compilación cruzada

Lee también `afora-vc-estilo-y-requisitos` y `afora-vc-arquitectura`.

## Principio

Una sola base de código, un backend por compilación. El backend se elige con una feature de Cargo y cambia solo los adaptadores nativos. El dominio, los puertos, la aplicación, el tracker, los eventos y los suscriptores son idénticos en todos los backends.

| Backend | Feature | Target | Preprocesador | Runtime |
| --- | --- | --- | --- | --- |
| CPU | `onnx` | x86_64-unknown-linux-gnu | `CPUPreprocessor` | `OnnxRuntime` (CPU EP) |
| CUDA | `cuda` (incluye `onnx`) | x86_64-unknown-linux-gnu | CPU por ahora | `OnnxRuntime` (CUDA EP) |
| RK3588 | `rk3588` | aarch64-unknown-linux-gnu | `RknnPreprocessor` (RGA) | `RknnRuntime` (RKNPU2) |

Estado actual a corregir: `ort` solo existe con `cuda`, así que no hay backend CPU puro; el default activa `cuda`; y `rknpu2` se declara con la feature `rk3576` aunque el objetivo es RK3588: verificar cuál corresponde.

## Reglas de features

1. **Dos ejes de features: backend y familia de modelo.** Cada binario se compila con un backend (`onnx`, `cuda` o `rk3588`) y una familia de modelo (`yolo11`, `ppyoloe`, `picodet`, `rtdetr`, `rfdetr`). Cada familia tiene su propio postprocesador, sin lógica compartida por condicionales. La familia fija el código de preprocesamiento y postprocesamiento que entra al binario. Lo que sigue variando en tiempo de ejecución, desde el `JobConfig`, son los datos del modelo dentro de esa familia: ruta del archivo, tamaño (n, s, m), resolución de entrada, si trae NMS, lote fijo o dinámico, umbrales y lista de clases.
2. **Exclusiones en tiempo de compilación.** `feature_validation.rs` conserva los `compile_error!`: un solo backend, una sola familia de modelo, y las combinaciones no soportadas (RT-DETR y RF-DETR en RK3588). Si no hay backend de hardware, se compila CPU. Al arrancar, el binario verifica que el modelo configurado sea de la familia compilada (forma de salida esperada) y falla con un error claro si no.

   Licencias de modelos: preferir familias y pesos con licencia permisiva (PP-YOLOE+, RT-DETR, RF-DETR y D-FINE son Apache-2.0). Los pesos de YOLO11 de Ultralytics son AGPL-3.0: sirven para pruebas, pero para distribuir o vender el servicio requieren revisar esa licencia o una comercial.
3. **Selección por alias de tipo, en un solo lugar.** Se mantiene el patrón actual de `preprocessor_adapters/mod.rs` y `runtime_adapters/mod.rs`: cada módulo nativo detrás de su `#[cfg(feature)]` y un `pub use ... as PreprocessorImpl` / `RuntimeImpl`. Las fábricas usan el alias y nunca nombran un tipo nativo.
4. **Nada de `cfg` en puertos ni dominio.** Ningún trait, struct de dominio o configuración pública cambia de forma según la feature. Ejemplo a corregir: `InferenceRuntimeConfig.num_threads` existe solo con `cuda`. Las opciones por backend van en `RuntimeOptions { cpu: ..., cuda: ..., rknn: ... }`, siempre presentes; cada backend lee su sección e ignora las demás, y la validación avisa si se configura una sección de otro backend.
5. **El camino CPU siempre compila.** El preprocesador CPU es la referencia de pruebas para todos los backends y el respaldo cuando un preprocesador nativo no existe (como CUDA hoy). Nunca un adaptador que siempre devuelve error.
6. **Mismo resultado lógico.** Un backend nuevo debe dar las mismas detecciones que CPU sobre las imágenes de referencia, dentro de una tolerancia documentada.

## Aislamiento del código nativo

- Las bibliotecas nativas se envuelven en crates propios: `sysrga` (bindings crudos) y `rga-rs` (API segura) para RGA, `rknpu2` para la NPU, `ort` para ONNX Runtime, `ffmpeg-next` para video.
- Dentro de `afora_vc`, el código que llama a esos crates vive solo en `adapters/<etapa>/<backend>_*.rs`. Ningún tipo nativo (puntero, handle, tensor de `ort` o `rknn`) cruza un puerto.
- `unsafe` solo en los crates de FFI y en los adaptadores que los usan, con `// SAFETY:` por bloque.
- Las dependencias nativas son `optional = true` y se activan desde la feature del backend.
- Los `build.rs` de crates `sys` deben permitir `cargo check` sin las bibliotecas instaladas (por ejemplo, saltando el enlace cuando una variable de entorno lo indica), para que la CI verifique RK3588 en x86_64.

## Compilación cruzada a la Orange Pi (aarch64)

Hoy no hay configuración de compilación cruzada en el repositorio (`.cargo/config.toml` solo tiene parches de crates de Afora Desktop). Estrategia propuesta, en este orden:

1. **Verificación en CI:** `rustup target add aarch64-unknown-linux-gnu` y `cargo check --no-default-features --features rk3588 --target aarch64-unknown-linux-gnu`. No enlaza, así que no necesita las bibliotecas de la placa.
2. **Build de binarios:** imagen Docker para `cross` (o `cargo zigbuild`) con el sysroot de la Orange Pi: `librknnrt.so`, `librga`, encabezados y bibliotecas de FFmpeg arm64. Configuración en `Cross.toml` del repositorio y `[target.aarch64-unknown-linux-gnu] linker` en `.cargo/config.toml` versionado, separado del archivo local de parches.
3. **Pruebas en la placa:** copiar el binario por SSH y correr las pruebas de integración con los videos de referencia en la Orange Pi. Mientras no exista la imagen, compilar directamente en la placa por SSH es aceptable.

Las versiones de `librknnrt` y del toolkit con que se convirtió el modelo `.rknn` deben coincidir; se registran en `runs` y en el README.

## CUDA

- Feature `cuda` = `onnx` + `ort/cuda`. Fijar en el README las versiones de CUDA y cuDNN que pide `ort 2.0.0-rc.10`.
- El proveedor CUDA se registra con error si no carga (`error_on_failure`); el respaldo a CPU solo si `JobConfig` lo permite, y queda registrado.
- Las pruebas CUDA corren en una VM con GPU; la CI sin GPU compila con `cuda` pero ejecuta pruebas solo en CPU.

## Matriz mínima de CI

| Job | Comando |
| --- | --- |
| CPU | `cargo test --no-default-features --features onnx` |
| CUDA (compilación) | `cargo build --no-default-features --features cuda` |
| RK3588 (verificación) | `cargo check --no-default-features --features rk3588 --target aarch64-unknown-linux-gnu` |
| Formato y lint | `cargo fmt --check` y `cargo clippy` con cada feature |

## Agregar un backend nuevo (por ejemplo MPS o TensorRT)

1. Feature nueva y su `compile_error!` de exclusión en `feature_validation.rs`.
2. Crate de FFI si hace falta, con API segura.
3. Adaptadores `Preprocessor` (o usar el de CPU) e `InferenceRuntime` en archivos propios detrás de la feature.
4. Línea en los alias `PreprocessorImpl` y `RuntimeImpl`.
5. Sección en `RuntimeOptions` y reglas de compatibilidad de modelos en la validación.
6. Job en la CI y prueba de equivalencia contra CPU.