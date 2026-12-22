---
name: "afora-vc-arquitectura"
description: "Arquitectura de afora_vc: separación entre núcleo (fuente, preprocesamiento, detección, tracking) y suscriptores, eventos publicados y guía para implementar adaptadores de cada etapa. Usar al crear o modificar etapas, adaptadores, suscriptores o el pipeline."
---

# afora_vc: núcleo, suscriptores y adaptadores

Lee también `afora-vc-estilo-y-requisitos` (reglas generales) y `afora-vc-backends` (código nativo y features).

## La regla del límite

**El núcleo termina en el tracker.** El núcleo es común a escritorio, nube y cámara: fuente → preprocesamiento → inferencia → postprocesamiento → tracking → publicación de eventos. Todo lo que pasa después (guardar, dibujar, contar, medir, refinar) es lógica de un sistema concreto y vive en un suscriptor.

El núcleo NO:

- escribe archivos de resultados ni toca SQLite;
- cuenta, agrega por intervalos ni conoce líneas o zonas;
- refina trayectorias (voto de clase final, interpolación, unión de fragmentos);
- dibuja sobre la imagen;
- guarda historial de tracks: solo el estado que el tracker necesita.

Si un cambio necesita alguna de esas cosas dentro del núcleo, es una señal de que debe ser un suscriptor o un evento nuevo.

## Eventos que publica el núcleo

| Evento | Contenido | Notas |
| --- | --- | --- |
| `StreamStarted` | Información del video (`VideoInfo`: tamaño, fps racional, `time_base`, duración, SHA-256) o de la cámara | Una vez por video |
| `FrameTracks` | `frame_index`, `pts_us`, hora UTC de captura en vivo, y por track activo: id crudo, clase del detector en ese frame, confianza, caja, punto inferior central y flags (detectado, predicho, oculto) | Sin imagen. Se comparte con `Arc` |
| `TrackEnded` | id y último `pts_us` | Para liberar estado en suscriptores |
| `FrameImage` | Imagen del frame | Solo si algún suscriptor la declaró necesaria |
| `StreamEnded` | Motivo (fin, error, reconfiguración) | Una sola vez por video |

Agregar un evento o un campo es un cambio de contrato: se actualiza esta tabla, el documento de diseño y todos los suscriptores.

## Suscriptores

- Cada suscriptor corre en su propio hilo con un canal `bounded` y declara su política: `block` (por defecto en archivos) o `drop_oldest` (solo vistas en vivo).
- Declara qué eventos necesita; si nadie pide `FrameImage`, la imagen no se clona ni se envía.
- Ciclo de vida: `on_stream_started`, `on_frame_tracks`, `on_track_ended`, `on_frame_image` (opcional), `on_stream_ended` → `Result`.
- No modifica estado del núcleo ni de otros suscriptores; se comunica solo por sus salidas.
- Severidad de sus errores: la configura el `JobConfig`. Por defecto, si falla `AftrkWriter` el video falla; si falla el video etiquetado, queda una advertencia en el reporte.
- Memoria: estado por track activo, liberado en `TrackEnded`.

Suscriptores por sistema:

- Escritorio y nube: `AftrkWriter` (crate `aftrk`), video etiquetado opcional.
- Cámara: analizadores de `afora_analytics` (conteo, movimientos, flujo de saturación, estacionamiento, giros prohibidos). La toolbox de Afora Desktop usa los mismos analizadores sobre el `.aftrk`.

## Guía de adaptadores por etapa

Para cada adaptador nuevo: (1) implementar el puerto existente, (2) registrarlo en la fábrica de su feature, (3) exponerlo en `JobConfig` con su nombre, (4) agregar validación de compatibilidad, (5) pruebas. Si el adaptador usa código nativo, va detrás de la feature de su backend.

### Fuente (`media_source`, puerto `FrameSource`)

- Entrega `Frame` con `index`, `pts_us` calculado desde el PTS del decodificador y el `time_base` del stream, y la imagen RGB.
- Lee con `ffmpeg-next`; debe aceptar los `.dav` de DVR Dahua (demuxer `dhav`) igual que la versión Python.
- Soporta fps variable: nunca reconstruir el tiempo con `index / fps`.
- PTS faltante o repetido: estrategia explícita (derivar del anterior más la duración del frame) y advertencia en el reporte.
- Lectura por lotes del tamaño del detector; la fuente de carpeta solo enumera y ordena videos, no decodifica en paralelo.
- Prueba: PTS iguales a los de `ffprobe` en un video de fps variable.

### Preprocesador (puerto `Preprocessor`)

- Uno por backend (CPU, CUDA, RKNN), seleccionado por feature. La versión CPU siempre compila y es la referencia.
- Produce un `TensorInput` que coincide con `InferenceRuntime::input_spec()`: forma, orden NCHW/NHWC, tipo y normalización. Si no coincide, error al cargar, no en el primer frame.
- Devuelve los parámetros del letterbox (escala y relleno) por frame, necesarios para volver a coordenadas originales.
- Sin asignaciones por frame; búferes reutilizados.
- Prueba: mismo tensor (con tolerancia) que el preprocesador CPU para la misma imagen.

### Runtime de inferencia (puerto `InferenceRuntime`)

- Sabe de hardware, no de modelos: carga el modelo serializado, ejecuta tensores y expone `input_spec`, `output_spec`, `runtime_name` y `warmup`.
- Las opciones propias del backend van en `RuntimeOptions`, nunca como campos con `cfg` en el puerto.
- Si el proveedor pedido no carga (por ejemplo CUDA), falla con error claro; el respaldo a CPU solo si la configuración lo permite, y se registra en `runs.provider`.
- Prueba: `warmup` y una inferencia sobre una imagen de referencia con salida conocida.

### Modelo y postprocesador (puertos `ModelPipeline` y `Postprocessor`)

- Saben del modelo, no del hardware. La familia del modelo (YOLO11, PP-YOLOE+, RT-DETR, RF-DETR) se elige con su feature al compilar; las características del modelo concreto (ruta, tamaño, NMS incluido o no, lote fijo o dinámico, resolución, umbrales, lista de clases) vienen del `JobConfig`.
- Una familia nueva se agrega como feature con su `ModelPipeline` y `Postprocessor` detrás de ella, más sus exclusiones en `feature_validation.rs`.
- **Un postprocesador por familia, sin ramas por modelo.** Si dos familias difieren en entradas, salidas, coordenadas o normalización (por ejemplo PP-YOLOE+, que recibe `scale_factor` y entrega cajas en píxeles originales, y PicoDet, que entrega cajas en píxeles del tensor), cada una tiene su propio `ModelPipeline` y `Postprocessor`. Prohibido un `match` o `if` sobre la familia o sobre el contenido de `infer_cfg.yml` dentro de un postprocesador para cambiar su lógica.
- Lo que sí se comparte son funciones puras y genéricas en un módulo común: NMS por clase, recorte de cajas a los bordes, filtro por umbral y por lista de clases, conversión de formatos de caja. Cada postprocesador las llama en el orden que necesita.
- Convierten la salida a `Detection` en coordenadas del video original, aplicando la inversa del letterbox.
- Si el modelo no trae NMS, el postprocesador lo aplica, por clase.
- La lista de clases de la configuración es la fuente de la tabla `classes` del `.aftrk`.
- Prueba: detecciones esperadas sobre imágenes de referencia; prueba propia de la inversa del letterbox.

### Tracker (puerto `Tracker`, estrategia `TrackerStrategy`)

- Adaptadores sobre jamtrack-rs (FastTracker, OC-SORT, ByteTrack, BoostTrack), dependencia git fijada a un commit.
- Entrega ids crudos; no reasigna ni une ids.
- Marca cada caja como detectada o predicha comparándola por IoU con las detecciones del frame; la caja predicha lleva el bit 1 de `flags`.
- Conserva la clase y confianza de la detección asociada en ese frame.
- Emite `TrackEnded` cuando el tracker elimina un track.
- Prueba: clips anotados; IDF1, cambios de id y fragmentos por vehículo.

### Escritor `.aftrk` (suscriptor en el crate `aftrk`)

- Un `.aftrk` por video, con el mismo nombre.
- Bloques de hasta 64 puntos por track con arreglos alineados (`frame`, `pts_us`, `x`, `y`, `w`, `h`, `conf`, `cls`, `flags`); verifica las invariantes antes de guardar.
- Guardado parcial en una transacción según `output.partial`; al terminar, `class_id` por voto de mayoría y cierre de `runs`.
- Prueba: escritura y lectura sin pérdida; archivo válido tras `kill -9`.

### Video etiquetado (suscriptor opcional)

- Pide `FrameImage`. H.264 con libx264 vía `ffmpeg-next`, `yuv420p`, CRF 30, preset `veryfast`, dimensiones pares, vaciado del codificador al cerrar; respaldo `mpeg4`.
- Dibuja cajas, id, clase y estela corta; la estela vive en el suscriptor, no en el núcleo.
- Prueba: con la opción apagada ningún `FrameImage` circula.

## Pipeline y fábricas

- `PipelineBuilder` con semántica `take()`: cada componente se consume una vez en `build()`.
- La fábrica de pipelines elige el modo (`Sequential` primero; `Staged` con hilos lector, detector y tracking después) y las fábricas de cada feature eligen los adaptadores según el `JobConfig`.
- `JobRunner` procesa una carpeta reutilizando el detector cargado y escribe `job_report.json`.