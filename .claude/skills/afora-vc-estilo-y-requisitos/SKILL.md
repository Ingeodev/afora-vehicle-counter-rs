---
name: "afora-vc-estilo-y-requisitos"
description: "Estilo de código Rust y requisitos no funcionales de afora_vc (aforador). Usar al escribir, revisar o refactorizar cualquier código de afora_vc, aftrk, afora_analytics o afora-cli."
---

# afora_vc: estilo de código y requisitos no funcionales

Aplica a todo el código del aforador en Rust: la librería `afora_vc`, el crate de formato `aftrk`, el crate `afora_analytics` y los binarios `afora-cli` y `afora-cam`. Antes de escribir código de un adaptador o de un backend nativo, lee también las skills `afora-vc-arquitectura` y `afora-vc-backends`.

## Requisitos no funcionales

Cada cambio debe respetarlos. Si uno no se puede cumplir, se dice en el PR y se documenta, nunca se ignora en silencio.

1. **Memoria acotada.** El núcleo no acumula nada que crezca con la duración del video o del tiempo encendido de la cámara. Todo búfer tiene un tope (canales `bounded`, bloques de 64 puntos, búfer corto por track activo). Prueba obligatoria para cambios en el pipeline o en suscriptores: video de 30 minutos con memoria estable.
2. **Sin pérdida en procesamiento de archivos.** Con videos grabados ningún frame ni evento se descarta: si un consumidor se atrasa, el productor espera (`block`). Solo el procesamiento en vivo puede descartar frames, y solo antes de detectar, registrando cuántos.
3. **Tiempo del video, nunca del reloj.** El instante de cada frame es su PTS en microsegundos (`pts_us`) y su índice (`frame_index`). Prohibido `SystemTime::now()` o `Instant::now()` para marcar frames. El reloj solo se usa para profiling y para `runs.started_at`.
4. **Coordenadas del video original.** Toda caja o punto que sale del detector está en píxeles del video original, no del tensor ni del letterbox. El punto de una trayectoria es el centro inferior de la caja.
5. **Determinismo.** El mismo video con la misma configuración y el mismo backend produce los mismos tracks. Nada de aleatoriedad sin semilla, ni iteración sobre `HashMap` donde el orden afecte la salida (usar `BTreeMap` o ordenar).
6. **Resistencia a interrupciones.** Un `.aftrk` debe quedar válido hasta el último guardado parcial aunque el proceso muera con `kill -9`.
7. **Trazabilidad.** Cada `.aftrk` guarda en `runs` la configuración combinada, la versión de la librería, el modelo con su SHA-256, el tracker y el proveedor de ejecución.
8. **Portabilidad.** El dominio, los puertos y la aplicación compilan igual para CPU, CUDA y RK3588. El código nativo vive solo en adaptadores (ver `afora-vc-backends`).
9. **Rendimiento medido.** Ninguna optimización se acepta sin una fila nueva en el histórico de profiling que muestre la mejora sobre la misma muestra (lote × 5 frames consecutivos).
10. **Licencias.** Dependencias MIT, Apache-2.0, BSD o equivalentes. Las GPL (como libx264 vía FFmpeg) solo como opción en tiempo de ejecución y documentadas.

## Estilo de código

### Organización

- Arquitectura hexagonal por feature, como ya está: `domain/`, `ports/`, `adapters/`, `application/` y `<feature>_factory.rs`. El dominio no importa adaptadores; los adaptadores dependen de puertos, nunca al revés.
- Un tipo público principal por archivo; el nombre del archivo es el del tipo en `snake_case`.
- Edición 2024. `cargo fmt` y `cargo clippy --all-targets -- -D warnings` limpios en cada feature de backend.
- Mantener el nombre existente de carpetas aunque tenga errores (`tracking_suscribers`, `writter`) hasta un cambio de nombres planeado; no mezclar ambos nombres.

### Errores

- La librería devuelve `Result<T, AforaError>`. Nada de `unwrap()`, `expect()` ni `panic!` en código de librería, salvo invariantes imposibles con un comentario que explique por qué.
- Los errores llevan contexto: qué video, qué frame, qué etapa. Un error de un video en una carpeta no detiene los demás: queda en `job_report.json`.
- Los resultados de `send` en canales no se ignoran: si el receptor cerró, la etapa termina de forma ordenada.
- Los binarios convierten `AforaError` en mensaje legible y código de salida distinto de cero.

### Concurrencia

- Canales `flume::bounded`. Un `unbounded` necesita justificación escrita en el código.
- Un hilo por etapa del pipeline y uno por suscriptor; `rayon` solo dentro de una etapa (por ejemplo, preprocesar un lote).
- Sin `Arc<Mutex<_>>` cuando el dato tiene un solo dueño: mover por canal.
- `EndOfStream` se envía una sola vez; el apagado es idempotente y no depende de `Drop` para enviar mensajes.
- Los eventos que viajan a varios suscriptores se comparten con `Arc` y no llevan la imagen salvo `FrameImage`.

### Rendimiento en caminos calientes

- Sin asignaciones por frame en preprocesamiento, inferencia y postprocesamiento: búferes de trabajo reutilizados (`scratch`), como en el preprocesador CPU actual.
- Sin `to_string()`, `format!` ni locks globales por frame. El profiling usa búferes por hilo.
- Copias de imagen solo cuando cambian de dueño entre hilos; documentar cada copia en el código.

### `unsafe` y FFI

- `unsafe` solo en crates de FFI (`sysrga`, `rga-rs`, `rknpu2`) o en el adaptador nativo que los envuelve, con un comentario `// SAFETY:` por bloque.
- Los punteros y la memoria nativa no salen del adaptador: el resto del código ve tipos seguros.

### Configuración

- Toda opción entra por `JobConfig` (YAML, JSON o CLI con `--set`), con `serde(deny_unknown_fields)` y valores por defecto documentados. Nada de rutas ni parámetros fijos en `main.rs`.
- La validación reporta todos los errores juntos antes de abrir el primer video.

### Logs y documentación

- La librería no usa `println!`; usa el sistema de logs del proyecto, con nivel `debug` para detalle por frame.
- Comentarios y documentación en español, como el código actual. Cada trait de puerto documenta su responsabilidad y lo que NO hace.

### Pruebas

- Pruebas unitarias en el mismo archivo (`#[cfg(test)]`) para lógica pura: letterbox y su inversa, postprocesamiento, codec de bloques, invariantes del `.aftrk`.
- Pruebas de integración con videos de referencia cortos en `assets/`: mismo número de tracks y mismos puntos con tolerancia definida.
- Cada fase del plan de implementación termina con la prueba que el plan indica. Sin esa prueba la fase no se cierra.

## Lista de revisión rápida

Antes de dar un cambio por terminado:

- [ ] Compila y pasa clippy con el backend CPU, con `cuda` y con `cargo check --features rk3588 --target aarch64-unknown-linux-gnu`.
- [ ] No hay `unwrap`, `SystemTime::now()` para frames, canales sin límite ni asignaciones por frame nuevas.
- [ ] Los puertos y el dominio no tienen `#[cfg(feature = ...)]`.
- [ ] Las coordenadas que salen son del video original.
- [ ] Hay prueba nueva o actualizada, y profiling si el cambio toca el camino caliente.