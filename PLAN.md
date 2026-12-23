# PLAN: afora_vc en Rust

Plan de implementación de la librería del aforador (`afora_vc`), del formato `.aftrk` y de su primera versión. Fuente: el documento "afora_vc: análisis y plan" (https://claude.ai/artifact/LDfL7R2oAm9c8iLHw12gBL), actualizado al 22 de diciembre de 2026. Si este archivo y el documento difieren, manda la decisión más reciente y se actualizan ambos.

Antes de escribir código, leer las skills del proyecto:

- `afora-vc-estilo-y-requisitos`: estilo de código y requisitos no funcionales.
- `afora-vc-arquitectura`: núcleo y suscriptores, contrato de eventos, guía de adaptadores por etapa.
- `afora-vc-backends`: features por backend y por familia de modelo, código nativo y compilación cruzada.

## Resumen

- **Alcance de la primera versión:** Linux, CPU y CUDA. Dos suscriptores: video etiquetado (opcional) y `AftrkWriter`, este desde el crate `aftrk` importado por `afora_vc`. Sin refinamiento (salvo el voto de clase al cerrar cada track) y sin cámara.
- **Núcleo hasta el tracker:** fuente, preprocesamiento, inferencia, postprocesamiento y tracking. Todo lo demás es un suscriptor.
- **Un binario por combinación de backend y familia de modelo**, elegidos con features: backend `onnx`, `cuda` o `rk3588`; familia `yolo11`, `ppyoloe`, `picodet`, `rtdetr` o `rfdetr`. Los datos del modelo concreto (ruta, tamaño, resolución, NMS, lote, umbrales, clases) van en la configuración.
- **Un postprocesador por familia**, sin condicionales por modelo; solo comparten funciones puras (NMS, recorte, filtros).
- **`.aftrk` sobre SQLite**, uno por video, con puntos en bloques que guardan cada punto con su instante.
- **La nube** (worker, colas, almacenamiento) se documenta aparte en `afora-cloud.md` y queda fuera de este plan.

## Primera versión: alcance y decisiones

Alcance: Linux, CPU y CUDA, con dos suscriptores, el video etiquetado (opcional) y `AftrkWriter`, este último desde el crate `aftrk` importado por `afora_vc`. El refinamiento y la cámara quedan para después.

| Tema | Decisión |
| --- | --- |
| Archivo de salida | Un `.aftrk` por video, con el mismo nombre del video. Una carpeta genera además un `job_report.json`. |
| Clase | Cada punto guarda la clase que dio el detector en ese frame (`cls`, 1 byte). Al cerrar el track, `tracks.class_id` toma la clase más votada. Esto es solo un conteo, no el refinamiento. |
| Modelo | La familia (YOLO11, PP-YOLOE+, PicoDet, RT-DETR, RF-DETR) se elige con su feature al compilar, y cada una tiene su propio postprocesador. Para empezar: YOLO11s (solo pruebas, AGPL) y PP-YOLOE+ s. El modelo concreto se pasa por configuración junto con sus características: ruta del ONNX, resolución de entrada, si trae NMS, lote fijo o dinámico, umbrales y lista de clases. La lista de clases llena la tabla `classes` de cada `.aftrk`. |
| Detectado o predicho | El adaptador del tracker compara cada caja que devuelve jamtrack-rs con las detecciones del frame por IoU: si coincide con una detección, es detectada; si no, se marca como predicha (bit 1 de `flags`). |
| Video de salida | Igual que la versión Python: H.264 con libx264 a través de FFmpeg (`ffmpeg-next`), `yuv420p`, CRF 30, preset `veryfast`, dimensiones pares (se rellena 1 píxel si hace falta) y vaciado del codificador al cerrar. Si libx264 no está disponible, se usa `mpeg4` (equivalente a `mp4v`). Las opciones `crf`, `preset` y `codec` se configuran. |
| Sistema operativo | Solo Linux. FFmpeg y onnxruntime del sistema o descargados en la compilación; Windows y macOS se analizan después. |

**Licencia de libx264.** libx264 es código abierto con licencia GPL. Para uso interno no hay problema. Si `afora-cli` se distribuye a terceros enlazado a un FFmpeg con libx264, la GPL aplica a esa distribución. Alternativas para entonces: openh264 (BSD) o NVENC en CUDA.

**Videos `.dav` de DVR.** La versión Python lee los `.dav` de Dahua gracias al demuxer `dhav` de FFmpeg. La fuente Rust debe aceptarlos también; hay que comprobar que el FFmpeg instalado en Linux incluya ese demuxer.

## Plan de implementación de la librería

La primera versión cubre las fases 1 a 8 y la 10. La fase 9 (refinamiento) queda para después.

El orden busca tener lo antes posible un `.aftrk` correcto desde un video real y medir con el profiling antes de optimizar. Cada fase deja la librería funcionando y termina con una prueba concreta.

1. **Base que compila en CPU y CUDA.**
   - `num_threads` sin `cfg` y opciones por backend en `RuntimeOptions`.
   - El build CUDA usa el preprocesador CPU (se retira el intento CUDA que siempre falla).
   - Features `onnx`, `cuda` y `rk3588` separadas.
   - Separación en `lib.rs` y `src/bin/afora-cli.rs`.
   - *Prueba:* `cargo build` con `onnx` y con `cuda`, y `cargo check` cruzado con `rk3588`; el mismo video da las mismas detecciones en CPU y en CUDA.
2. **Configuración.**
   - `JobConfig` con serde (YAML y JSON), `deny_unknown_fields` y valores por defecto.
   - CLI con `clap`: `run`, `validate`, `--set` y los atajos más usados.
   - Validación completa con todos los errores juntos.
   - *Prueba:* pruebas unitarias con configuraciones válidas e inválidas; precedencia CLI sobre archivo.
3. **Tiempo del video y fuentes.**
   - `Frame` con `index` y `pts`; `VideoInfo` con fps racional, `time_base` y SHA-256.
   - Fuente de carpeta: lista y ordena videos según `input`.
   - `JobRunner` que reutiliza el `Detector` entre videos y escribe `job_report.json`.
   - *Prueba:* los PTS coinciden con `ffprobe` en un video de fps variable; una carpeta con un video corrupto termina con los demás procesados.
4. **Formato `.aftrk`.**
   - Crate `aftrk`: esquema, codec 1, invariantes, escritor y lector.
   - Oyente `AftrkWriter` con guardados parciales; eventos `FrameTracks` y `TrackEnded` sin imagen, y canales con límite en el publicador.
   - *Prueba:* escribir y leer sin pérdida; matar el proceso a mitad de video y abrir el archivo válido hasta el último guardado; memoria estable en un video de 30 minutos.
5. **Familias PP-YOLOE+ y PicoDet (licencia Apache-2.0).**
   - Feature `ppyoloe` con su `ModelPipeline` y `Postprocessor`; YOLO11 queda solo para pruebas iniciales.
   - Exportación desde PaddleDetection a ONNX con `exclude_nms=True`: la salida trae cajas y puntajes por clase sin filtrar, y el NMS por clase lo aplica el postprocesador en Rust.
   - El modelo exportado recibe dos entradas, `image` y `scale_factor` (en orden `[y, x]`). `InferenceRuntime` debe aceptar varias entradas con nombre; hoy asume una sola.
   - Preprocesamiento propio de la familia: redimensionado y normalización según el archivo de inferencia del modelo exportado, no los de YOLO. Las cajas salen ya en coordenadas originales gracias a `scale_factor`; se recortan a los bordes.
   - Verificado con el ONNX exportado: salidas `[N, 8400, 4]` (cajas) y `[N, 80, 8400]` (puntajes con sigmoide) y lote dinámico.
   - *Prueba:* mismas detecciones que la inferencia de PaddleDetection sobre imágenes de referencia, con tolerancia, y misma salida en CPU y CUDA.

   PicoDet va en su propia feature (`picodet`) con su propio `ModelPipeline` y `Postprocessor`: tiene una sola entrada (`image`), entrega las cajas en píxeles del tensor de 320 y usa normalización ImageNet. Los dos postprocesadores comparten solo funciones puras (NMS por clase, recorte a bordes, filtro por umbral y clases), sin condicionales por familia. Los ONNX de ambos ya están exportados en `assets/models/`, con su contrato en el README de cada carpeta.
6. **Tracking con jamtrack-rs.**
   - `TrackerStrategy` con FastTracker, OC-SORT, ByteTrack y BoostTrack; dependencia git fijada a un commit.
   - El tracker entrega id crudo y si cada caja fue detectada o predicha.
   - *Prueba:* 2 o 3 clips anotados de aforos de Cali; comparar IDF1, cambios de ID y fragmentos por vehículo contra el OC-SORT actual de trackforge.
7. **Profiling.**
   - Macro con buffers por hilo y microsegundos, feature `profiling`, muestra de lote × 5 frames.
   - Salidas `timeline.png`, `events.csv`, `trace.json` e histórico.
   - *Prueba:* primera fila del histórico con la línea base del modo secuencial.
8. **Pipeline por etapas.**
   - `StagedPipeline` con hilos lector, detector y tracking; se retira `MultithreadedPipeline` o se corrige.
   - Atacar los cuellos de botella de la tabla del profiling, uno por fila del histórico.
   - *Prueba:* velocidad mayor que la línea base con los mismos tracks.
9. **Refinamiento.**
   - Voto de clase, interpolación de huecos y suavizado opcional al cerrar el video.
   - Unión heurística de fragmentos detrás de `refinement.stitching`.
   - *Prueba:* fragmentos por vehículo antes y después, en los mismos clips anotados.
10. **Video etiquetado opcional.**
    - Suscriptor de `FrameImage` activado con `output.video.enabled`, para depuración y entregables que lo pidan.
    - *Prueba:* con la opción apagada, ningún `FrameImage` circula y la memoria no cambia.

## Configuración del procesamiento

Todo procesamiento se describe con una sola estructura `JobConfig`. YAML, JSON y la línea de comandos son tres formas de llenarla, y el builder solo ve la estructura ya validada. La precedencia es: valores por defecto, luego el archivo, luego los parámetros de la línea de comandos.

### Archivo de configuración (YAML; el JSON tiene los mismos campos)

```yaml
version: 1

input:
  path: ./aforos/KR1_CL5_F1        # un video o una carpeta
  recursive: false
  extensions: [mp4, mkv, avi, mov]
  order: name                       # name | mtime

output:
  dir: ./resultados
  overwrite: false
  video:
    enabled: false                  # true: también genera video etiquetado
  visualization:                    # qué dibuja el video etiquetado y cómo
    draw_bbox: true
    draw_center: false              # punto en el centro de la caja
    draw_trajectory: true           # estela del centro del borde inferior (el punto del .aftrk)
    draw_class_label: true
    label_template: "$id $class"    # variables: $id, $class, $conf
    label_reference: top_center     # center | top_center | bottom_center | top_left
    label_anchor: above             # above | below | center
    label_font_size: s              # xs | s | m | l | xl, relativo a la altura del video
    label_offset: 4                 # píxeles entre el punto de referencia y la etiqueta
    trajectory_class_colors: false  # true: color por clase (class_colors); false: por id
    class_colors: { car: "#4FC3F7", bus: "#FFB300", truck: "#E53935", motorcycle: "#66BB6A", bicycle: "#AB47BC", person: "#FFFFFF" }
    line_thickness: 3               # grosor de cajas y estelas, 1 a 20
  partial:
    every_video_s: 120              # guardado parcial cada 120 s de video
    max_points: 200000              # o antes, si se acumulan estos puntos

detection:
  model: ./assets/models/yolo11s.onnx
  family: yolo11
  runtime: { kind: onnx, device: cuda, device_id: 0, threads: 4 }   # onnx/cpu | onnx/cuda | rknn
  batch_size: 16
  input_size: 640
  conf_threshold: 0.25
  nms_iou: 0.45
  classes: [car, bus, truck, motorcycle, bicycle]

tracking:
  algorithm: fast_tracker           # fast_tracker | oc_sort | byte_track | boost_track | bot_sort
  params: { track_thresh: 0.6, match_thresh: 0.7, track_buffer: 30 }
  rois: null                        # regiones de vía de FastTracker, opcional

pipeline:
  mode: staged                      # sequential | staged
  channel_capacity: 32

refinement:
  class_vote: true
  interpolate_max_gap_frames: 20
  smoothing: none                   # none | savgol | rts
  stitching: off                    # off | heuristic

profiling:
  enabled: false
  description: null
  output_dir: ./bench/profiling
  start_frame: null

on_error: continue                  # continue | stop (al procesar carpetas)
```

### Línea de comandos

```bash
# Todo desde el archivo
afora-cli run --config job.yaml

# Sin archivo: los parámetros más comunes como opciones
afora-cli run --input ./videos --output ./resultados \
  --model yolo11s.onnx --tracker fast_tracker --video

# Archivo + cambios puntuales
afora-cli run --config job.yaml --set detection.batch_size=8 \
  --profile --profile-desc "aplicar preprocesado con GPU en lugar de CPU"

# Validar sin procesar
afora-cli validate --config job.yaml
```

### De la configuración a las estrategias

El builder y las fábricas actuales ya siguen este patrón: `PipelineBuilder` reúne las piezas, `PipelineFactory` elige el modo de ejecución, y `MediaSourceFactory`, `TrackerFactory` y `TrackingSubscriberFactory` crean cada parte. La configuración se traduce así:

| Campo | Estrategia | Fábrica | Puerto |
| --- | --- | --- | --- |
| `input` | `SourceStrategy`: archivo, carpeta (luego cámara o RTSP) | `MediaSourceFactory` | `FrameSource` |
| `detection.runtime` | `RuntimeOptions`: ONNX CPU, ONNX CUDA, RKNN | adaptador según feature | `InferenceRuntime` |
| `detection.family` | Familia del modelo (`yolo11`) | fábrica de postprocesadores | `Postprocessor` |
| `tracking.algorithm` | `TrackerStrategy`: FastTracker, OC-SORT, ByteTrack, BoostTrack, BoT-SORT | `TrackerFactory` | `Tracker` |
| `output.video`, `partial`, `profiling` | Lista de oyentes | `TrackingSubscriberFactory` | `TrackingSubscriber` |
| `pipeline.mode` | `ExecutionMode`: secuencial o por etapas | `PipelineFactory` | `Pipeline` |

Piezas nuevas:

- **`JobRunner`.** Va encima del builder. Recorre los videos de la carpeta y carga el modelo una sola vez: `Detector` se reutiliza entre videos, y por cada video se crean una fuente, un tracker y oyentes nuevos. Hoy el builder crea el `Detector` en cada `build()`, así que hace falta una variante que lo reciba ya construido.
- **Reporte final.** Un `job_report.json` en la carpeta de salida, con cada video, su estado, el `.aftrk` generado, la duración y los errores. Con `on_error: continue`, un video corrupto no detiene la carpeta.
- **Validación completa antes de empezar.** Se rechazan campos desconocidos (`deny_unknown_fields`) para detectar errores de escritura. También se verifica que el modelo exista, que el runtime pedido esté compilado y que el algoritmo de tracking sea válido. Todos los errores se informan juntos.
- **Reproducibilidad.** La configuración final, ya combinada, se guarda dentro de cada `.aftrk` (tabla `runs`).

## Formato .aftrk (SQLite)

El `.aftrk` es una base SQLite con una fila por trayectoria y sus puntos guardados en **bloques**. Cada bloque lleva, en el mismo orden, un arreglo de tiempos y los arreglos de posición y tamaño. Cada punto conserva su instante exacto, así que se pueden calcular velocidades, paradas y flujos de saturación, sin una fila por punto.

### Por qué bloques y no una fila por punto

Un video de 30 minutos a 30 fps con unos 20 vehículos en pantalla son del orden de un millón de puntos. En un SQLite local una fila por punto funciona, pero ocupa varias veces más (cada fila repite el id de la trayectoria y lleva su propia cabecera) y carga más lento en el reproductor. Los bloques mantienen el punto con su tiempo, ocupan menos y se leen de una vez por trayectoria. La consistencia se garantiza con las reglas de la sección “Invariantes”.

### Esquema

```sql
PRAGMA application_id = 0x41465452;   -- 'AFTR': identifica el archivo como .aftrk
PRAGMA user_version = 1;              -- versión del formato
PRAGMA journal_mode = WAL;

CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE runs (
  id INTEGER PRIMARY KEY,
  started_at TEXT, finished_at TEXT, status TEXT,   -- running | completed | failed
  config_json TEXT NOT NULL,                        -- JobConfig ya combinado
  lib_version TEXT, model_name TEXT, model_sha256 TEXT,
  tracker TEXT, provider TEXT,                      -- p. ej. CUDA
  metrics_json TEXT                                 -- tiempos por etapa, fps
);

CREATE TABLE videos (
  id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES runs(id),
  file_name TEXT NOT NULL, sha256 TEXT NOT NULL, size_bytes INTEGER,
  width INTEGER, height INTEGER,
  time_base_num INTEGER, time_base_den INTEGER,
  fps_num INTEGER, fps_den INTEGER,
  duration_us INTEGER, frames INTEGER,
  recorded_at TEXT,                 -- inicio real de la grabación, si se conoce
  offset_us INTEGER DEFAULT 0,      -- desplazamiento dentro de una carpeta de clips
  status TEXT                       -- processing | completed | failed
);

CREATE TABLE classes (id INTEGER PRIMARY KEY, name TEXT NOT NULL);

CREATE TABLE tracks (
  id INTEGER PRIMARY KEY,
  video_id INTEGER NOT NULL REFERENCES videos(id),
  raw_id INTEGER,                   -- id original del tracker
  class_id INTEGER REFERENCES classes(id), class_conf REAL,
  t_start_us INTEGER NOT NULL, t_end_us INTEGER NOT NULL,
  n_points INTEGER NOT NULL,
  x_min REAL, y_min REAL, x_max REAL, y_max REAL,   -- caja envolvente
  state TEXT,                       -- open | closed | refined
  parent_ids TEXT,                  -- trayectorias unidas en el refinamiento
  embedding BLOB                    -- apariencia, cuando exista
);

CREATE TABLE track_chunks (
  track_id INTEGER NOT NULL REFERENCES tracks(id),
  seq INTEGER NOT NULL,             -- 0, 1, 2… sin huecos
  t_first_us INTEGER NOT NULL, t_last_us INTEGER NOT NULL,
  n INTEGER NOT NULL,
  codec INTEGER NOT NULL,           -- 1 = columnar sin comprimir
  data BLOB NOT NULL,
  PRIMARY KEY (track_id, seq)
) WITHOUT ROWID;

CREATE TABLE parts (                -- registro de guardados parciales
  seq INTEGER PRIMARY KEY, video_id INTEGER, until_us INTEGER, committed_at TEXT
);

CREATE INDEX tracks_time ON tracks (video_id, t_start_us, t_end_us);
```

### Bloque de puntos (codec 1)

Cada `data` es una secuencia de arreglos del mismo largo `n`, uno tras otro, en little-endian:

| Arreglo | Tipo | Bytes por punto | Contenido |
| --- | --- | --- | --- |
| `frame` | u32 | 4 | Índice del frame en el video |
| `pts_us` | i64 | 8 | Tiempo de presentación del frame, en microsegundos desde el inicio del video |
| `x`, `y` | f32 | 8 | Centro inferior de la caja, en píxeles |
| `w`, `h` | f32 | 8 | Tamaño de la caja |
| `conf` | u8 | 1 | Confianza × 255 |
| `cls` | u8 | 1 | Clase que dio el detector en ese frame (id de la tabla classes) |
| `flags` | u8 | 1 | bit 0 interpolado, bit 1 predicho por el tracker, bit 2 oculto |

Son 31 bytes por punto: un video de 30 minutos con un millón de puntos ocupa unos 31 MB (cálculo propio, sin índices). Un `codec 2` futuro puede guardar diferencias de tiempo y posición y comprimir con zstd; el campo `codec` permite convivir con ambos.

Un bloque se cierra cuando la trayectoria llega a 64 puntos, cuando hay un guardado parcial o cuando la trayectoria termina. Así cada guardado parcial contiene todos los puntos hasta ese instante, también los de trayectorias aún abiertas.

### Invariantes

El escritor los verifica antes de guardar y el lector al abrir:

- todos los arreglos de un bloque tienen exactamente `n` elementos;
- `pts_us` es estrictamente creciente dentro del bloque y entre bloques consecutivos de la misma trayectoria;
- `t_first_us` y `t_last_us` coinciden con el primer y el último `pts_us`;
- los `seq` de una trayectoria no tienen huecos;
- `tracks.n_points`, `t_start_us` y `t_end_us` coinciden con la suma de sus bloques.

### Tiempo y velocidad

- **Tiempo dentro del video:** `pts_us`. Es el que sincroniza la capa vectorial con el reproductor.
- **Tiempo absoluto:** `videos.recorded_at` + `videos.offset_us` + `pts_us`. Sirve para unir clips consecutivos de una misma estación y para los intervalos de 15 minutos de los conteos.
- **Velocidad:** entre dos puntos consecutivos, desplazamiento dividido por la diferencia de `pts_us`. En píxeles por segundo, o en metros por segundo si `meta` guarda una homografía.

### Guardado parcial

- Modo WAL y una transacción por guardado parcial, según `output.partial` (cada 120 s de video o 200.000 puntos).
- Si el proceso se interrumpe, el archivo queda válido hasta el último guardado; `runs.status` queda en `running` y Afora lo muestra como incompleto.
- En la nube, cada parte que se sube es un SQLite pequeño con el mismo esquema y solo los bloques nuevos desde la parte anterior; el `.aftrk` final los une.

### Refinamiento al cerrar

Al llegar `EndOfTracking`, el escritor aplica los pasos de `refinement` sobre las trayectorias completas: voto de clase, interpolación de huecos y suavizado opcional. Reescribe los bloques afectados, marca `state = refined`, cierra `runs` con sus métricas y ejecuta `VACUUM` para compactar.

### Crate `aftrk`

El formato vive en un crate propio, compartido por el escritor de `afora_vc` y por Afora Desktop:

- `Aftrk::create` y `Aftrk::open`, que verifican `application_id` y `user_version`;
- `tracks_in_window(video, t0, t1)`, que usa el índice de tiempo para el reproductor;
- `points(track)`, que decodifica los bloques en arreglos tipados;
- migraciones por `user_version` cuando cambie el formato.

## Núcleo y suscriptores: escritorio y cámara

La misma librería corre en dos sistemas con objetivos distintos. En escritorio y nube procesa videos grabados y guarda el `.aftrk`. En la cámara (Orange Pi con sensor Sony IMX662) procesa en vivo, no guarda trayectorias y entrega directamente conteos, flujos de saturación u otros resultados. La configuración llega desde la app móvil a través del servidor de configuración de la cámara.

Por eso el núcleo termina en el tracker. Todo lo que hay después (guardar, contar, medir) es lógica de cada sistema y vive en suscriptores.

### Qué publica el núcleo

El núcleo es común a todos los backends: fuente, preprocesamiento, detección y tracking. No guarda nada ni cuenta nada, y su memoria no crece con la duración del video. Publica estos eventos:

| Evento | Contenido | Quién lo usa |
| --- | --- | --- |
| `FrameTracks` | `frame_index`, `pts_us`, hora UTC de captura (en vivo) y la lista de tracks activos: id crudo, clase, confianza, caja, punto inferior central y flags (detectado, predicho, oculto). Sin imagen. | Todos los suscriptores de análisis |
| `TrackEnded` | id y último instante | Para liberar el estado de ese track |
| `FrameImage` | La imagen del frame, solo si algún suscriptor la pide | Video etiquetado, evidencia fotográfica en la cámara |
| `StreamStarted` / `StreamEnded` | Información del video o de la cámara; en vivo, `StreamEnded` solo llega al apagar o reconfigurar | Apertura y cierre de recursos |

El refinamiento (voto de clase, interpolación, unión de fragmentos) sale del núcleo. En escritorio lo hace `AftrkWriter` al cerrar el video. En la cámara, cada analizador hace su versión en línea, por ejemplo decidir la clase por votación al terminar el track.

### Suscriptores por sistema

| Sistema | Suscriptores |
| --- | --- |
| Escritorio y nube | `AftrkWriter` con refinamiento; video etiquetado opcional |
| Cámara | Analizadores en línea: conteo por línea, movimientos por zona de entrada y salida, flujo de saturación, estacionamiento y giros prohibidos. Cada uno agrega por intervalo (por ejemplo, 15 minutos) y publica resultados al servidor de la cámara. Opcional: vista en vivo y fotos de evidencia. |

Un analizador solo guarda en memoria lo que necesita de cada track activo: un búfer corto de los últimos puntos para saber dirección y cruces. Lo libera con `TrackEnded`. Su memoria depende de cuántos vehículos hay en escena, no de cuánto tiempo lleva encendida la cámara.

### Los mismos analizadores en línea y sobre el `.aftrk`

Los analizadores viven en un crate propio, `afora_analytics`, con una interfaz de flujo: recibe `FrameTracks` y `TrackEnded` y entrega resultados por intervalo. La toolbox de Afora Desktop usa ese mismo crate, alimentándolo con las trayectorias leídas del `.aftrk` en orden de tiempo. Así una línea de conteo da el mismo resultado en la cámara que sobre un video grabado del mismo sitio, y los analizadores se prueban en escritorio con videos reales antes de llevarlos a la cámara.

### Diferencias del procesamiento en vivo

- **Fuente.** Una cámara MIPI (IMX662) o RTSP, que nunca termina. El tiempo de cada frame es el de captura, con la hora UTC sincronizada por NTP para alinear los intervalos de 15 minutos.
- **Contrapresión.** En un video grabado ningún frame se pierde: si un suscriptor se atrasa, el pipeline espera. En vivo, la cámara no puede esperar: si la detección se atrasa, se descartan frames antes de detectar, y se registra cuántos. Los eventos de tracks nunca se descartan hacia los analizadores. Cada suscriptor declara su política (`block` o `drop_oldest`); la vista en vivo usa `drop_oldest`.
- **Reconfiguración.** La app móvil puede cambiar líneas y zonas sin reiniciar la cámara: los analizadores reciben la nueva geometría por un canal de control y cierran el intervalo en curso. Un cambio de modelo o de tracker sí reinicia el pipeline.
- **Guardado.** La cámara no escribe `.aftrk`. Como opción de diagnóstico puede grabar unos minutos de `.aftrk` o de video para calibrar la geometría en Afora Desktop.
- **Flujo de saturación.** El inicio del verde sale de las mismas trayectorias, sin conexión con el controlador. Cada acceso tiene una línea de pare, que se dibuja en el `media_editor` de Afora Desktop o en la app móvil de la cámara; ambas guardan la geometría en el mismo formato. La línea funciona como disparador: cada vehículo que la cruza deja un evento con su instante, su clase y su velocidad. El analizador marca el arranque de una descarga cuando varios vehículos detenidos antes de la línea empiezan a moverse casi al mismo tiempo, por ejemplo al menos 3 en 2 segundos (los dos valores se pueden configurar), y toma ese instante como inicio del verde. Los cruces aislados que no pertenecen a una descarga, y los que ocurren mientras la cola sigue detenida, se descartan como pasos en rojo. Dentro de cada descarga, el flujo de saturación sale de los intervalos entre cruces consecutivos. Como es habitual, se excluyen los primeros vehículos (pérdida por arranque) y la descarga termina cuando el intervalo supera un umbral. El resultado se expresa en vehículos por hora de verde, por acceso y por clase.

### Efecto en la configuración y en los crates

- `JobConfig.source` admite `file`, `folder` y `live` (MIPI o RTSP), y aparece una lista `subscribers` con los analizadores y su geometría. En la cámara, el mismo `JobConfig` en JSON llega desde el servidor de configuración.
- Crates: `afora_vc` (núcleo y eventos), `aftrk` (formato), `afora_analytics` (analizadores), y dos binarios: `afora-cli` para escritorio y nube, y `afora-cam` para la Orange Pi con la feature `rk3588`.
- El núcleo compila sin SQLite: `AftrkWriter` va detrás de la feature `aftrk`.
- En el plan de implementación, la fase 4 publica `FrameTracks` y `TrackEnded` desde el núcleo, y se agrega después de la fase 8 una fase para `afora_analytics`, la fuente en vivo y `afora-cam`.

## Cambios de dominio y pipeline

### Tiempo del video en el dominio

```rust
pub struct Frame {
    pub index: u64,          // orden de decodificación
    pub pts: i64,            // en unidades de time_base
    pub pts_us: i64,         // pts en microsegundos desde el inicio
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

pub struct VideoInfo {        // se guarda en el manifiesto
    pub time_base: (i32, i32),
    pub fps: (i32, i32),      // racional, sin redondear
    pub duration_us: i64,
    pub width: u32,
    pub height: u32,
    pub sha256: String,
}
```

`VideoSource` toma el PTS de cada frame decodificado (con el timestamp de mejor esfuerzo de FFmpeg cuando falta) y nada usa la hora del reloj para marcar frames.

### Pipeline por etapas (fase 8)

En lugar de corregir `MultithreadedPipeline`, un `StagedPipeline` con hilos por etapa unidos por canales con límite:

1. decodificación y conversión a RGB;
2. preprocesado del lote (rayon, como hoy);
3. inferencia (un hilo dueño de la sesión ONNX);
4. postproceso, tracking y difusión a suscriptores.

Así la GPU no espera a que se decodifique el siguiente frame. Es la mejora de rendimiento con más impacto, y se mide con el profiling nuevo antes y después.

## Hallazgos en el código

Tres hallazgos impiden usar la librería en la nube tal como está: el build CUDA no funciona con la configuración actual y los frames no llevan su tiempo en el video. Los de prioridad alta no rompen la ejecución, pero pueden costar dinero o memoria en producción.

| Prioridad | Archivo | Hallazgo | Corrección |
| --- | --- | --- | --- |
| Bloquea | `main.rs`, `ports/inference_runtime.rs` | `InferenceRuntimeConfig.num_threads` solo existe con la feature `cuda`, que está activa por defecto, pero en `main.rs` el campo está comentado: con las features por defecto el proyecto no debería compilar | Un campo `num_threads: Option<usize>` sin `cfg`, o un config por backend |
| Bloquea | `preprocessor_adapters/cuda_preprocessor.rs` | `preprocess_with_cuda` siempre devuelve error; con la política `Error` que usa `main.rs`, el build CUDA falla en el primer frame | Usar el preprocesador CPU directamente en el build CUDA hasta tener uno en GPU |
| Bloquea | `sequential_pipeline.rs`, `multithreaded_pipeline.rs`, `shared/domain/frame.rs` | `frame_id` y `timestamp` salen de `SystemTime::now()` (hora del reloj, en segundos) y `Frame` no lleva índice ni PTS: con eso no se pueden construir trayectorias sincronizadas con el video | Agregar `index` y `pts` a `Frame` desde el decodificador |
| Alta | `runtime_adapters/onnx_runtime.rs` | El proveedor CUDA se registra sin `error_on_failure` (está comentado); si faltan las librerías CUDA, ONNX Runtime pasa a CPU sin error y se paga GPU procesando en CPU | Exigir CUDA y fallar si no carga (respaldo a CPU solo si la configuración lo permite); registrar el proveedor usado en el manifiesto |
| Alta | `media_source/adapters/video_source.rs`, `shared/utilities/get_video_props.rs` | No se lee el PTS de cada frame y el fps se redondea a entero (29,97 pasa a 30); en una hora eso desfasa unos 3,6 s | Guardar `time_base`, fps racional y PTS por frame |
| Alta | `pipeline/adapters/threated_subscriber_broadcaster.rs` | Canales `unbounded` que llevan `Arc<Frame>` en RGB completo (2560×1440×3 son unos 11 MB por frame); si un suscriptor se atrasa, la memoria crece sin límite | Canales con límite y eventos livianos (solo tracks) para los suscriptores que no necesitan la imagen |
| Media | `tracking_suscribers/adapters/logger_subscriber.rs` | El hilo que imprime FPS es un `loop` infinito que nunca termina | Bandera de parada o reemplazo por un suscriptor de progreso |
| Media | `pipeline/adapters/multithreaded_pipeline.rs` | Envía `EndOfTracking` dos veces (hilo principal y de tracking), llama `shutdown` dos veces, ignora el resultado de `send` y envuelve el tracker en `Mutex` sin necesidad | Reescribir como pipeline por etapas (sección de cambios) |
| Media | `detector/application/detector.rs` | Ajusta `shape[1]` y `shape[2]` al lado de entrada, correcto para NHWC; en NCHW sobrescribe los canales con 640. Hoy no falla porque el motor CPU reconstruye el spec | Ajustar por layout |
| Media | `main.rs` | Argumentos fijos en el código, `CliArgs::parse` sin usar, y el error de `--video_output_path` dice “missing --model” | `lib.rs` + configuración por archivo + `clap` |
| Media | `media_source/adapters/video_source.rs` | Decodificación en CPU y conversión a RGB a resolución completa con swscale en el hilo del pipeline | Hilo de decodificación aparte; evaluar NVDEC más adelante |
| Media | `runtime_adapters/rknn_runtime.rs` | Los atributos de salida se consultan con `query_with_input(0u32)`; conviene confirmar en `rknpu2` que devuelve la salida 0 y no la entrada, dado que `TODO.md` registra que RKNN no detectaba nada | Verificar contra la API de `rknpu2` |
| Baja | `runtime_adapters/onnx_runtime.rs` | Copia bytes a `f32` y de vuelta a bytes en cada inferencia (unos 4,9 MB por frame a 640) | Tensor tipado o vista sin copia |
| Baja | `detector/application/detector.rs` | El postproceso usa el tamaño del primer frame para todo el lote | Correcto con un solo video; documentarlo |
| Baja | `ports/model_pipeline.rs`, `model_adapters/*` | `ModelPipeline` y sus adaptadores YOLO no los usa `Detector`, que trabaja con `Preprocessor` y `Postprocessor`; el README describe el diseño anterior | Retirar o marcar como histórico |
| Baja | Backends | No hay adaptador para MPS (Apple); ONNX Runtime tiene un proveedor CoreML que podría cubrirlo | No afecta a la nube; queda para después |

### Concurrencia actual del pipeline

Hoy la lectura y la detección no se solapan en ningún modo: el lector espera a que termine la detección del lote y la detección espera a que el lector arme el siguiente. `main.rs` usa `ExecutionMode::Sequential`; `MultithreadedPipeline` existe como alternativa.

| Modo | Hilos | Qué se solapa | Qué espera |
| --- | --- | --- | --- |
| `Sequential` (el que usa `main.rs`) | Un hilo de pipeline; `rayon` en el preprocesado CPU; un hilo por oyente | Solo los oyentes con el pipeline | Lectura, detección y tracking van en serie |
| `Multithreaded` | Hilo principal (lee el lote y lo detecta completo) y hilo de tracking (tracker y publicación), unidos por un canal con límite de 32 | Tracking y oyentes con la detección del lote siguiente | La lectura espera a la detección y la detección a la lectura |

Problemas en `multithreaded_pipeline.rs`:

- `EndOfTracking` se envía dos veces: desde el hilo principal y desde el hilo de tracking.
- `shutdown` del publicador se llama dos veces, más una tercera en `Drop`.
- El resultado de `tx.send` se ignora: si el hilo de tracking falla, los frames siguientes se pierden sin error.
- El tracker y el publicador están en `Arc<Mutex<…>>` aunque los usa un solo hilo.

El objetivo es el `StagedPipeline` de la sección de cambios: tres hilos (lector, detector, tracking) unidos por canales con límite, para que la GPU no espere a la decodificación.

## Profiling y rendimiento

El `stacktrace!` actual no puede medir las etapas que importan: registra en milisegundos y las etapas duran entre 1 y 4 ms. La propuesta mantiene el macro y su uso en el código, cambia la implementación y define un procedimiento fijo para medir y atacar cuellos de botella uno por uno.

### Problemas de la implementación actual (`shared/stacktrace.rs`)

| Problema | Efecto |
| --- | --- |
| `now_ms()` usa `SystemTime` y redondea a milisegundos | Etapas de 1 a 4 ms salen como 0, 1 o 2 ms; el reloj del sistema puede saltar si se ajusta la hora |
| `should_record` bloquea `ACTIVE_TAGS` y `register` bloquea `REGISTRY` en cada llamada | Dentro del `par_iter` del preprocesado, los hilos de rayon compiten por los candados y la medición altera el tiempo medido |
| `process_name.to_string()` en cada registro | Una asignación de memoria por medición en el camino caliente |
| No guarda hilo ni frame | No se puede ver si las etapas se solapan ni seguir un frame por el pipeline |
| Siempre compilado | Aunque esté apagado, cada llamada consulta un atómico y un candado |

### Diseño propuesto

- **Misma API:** `stacktrace!("inference", "detect", bloque)` sigue igual en todo el código; se agrega una variante con número de frame.
- **Feature `profiling`:** sin ella, el macro se expande solo al bloque, sin costo. Es una feature transversal, no de backend, así que no rompe la regla de compatibilidad entre backends.
- **Tiempo monotónico:** un `Instant` de referencia fijado al iniciar (`OnceLock`) y duraciones en microsegundos.
- **Buffers por hilo:** cada hilo escribe en su propio `Vec` (`thread_local!`); los buffers se registran una vez y solo se juntan al exportar. Sin candado compartido en el camino caliente.
- **Nombres estáticos:** `&'static str` en lugar de `String`.
- **Filtro de etiquetas resuelto al iniciar:** se guarda en un `OnceLock` y se consulta sin candado.
- **Cuatro salidas por ejecución:** gráfico PNG de línea de tiempo, CSV de eventos, fila nueva en el CSV histórico y traza JSON para Perfetto (subsección siguiente).

```rust
struct Event {
    name: &'static str,
    cat: &'static str,
    tid: u32,
    frame: u64,        // 0 si no aplica
    start_us: u64,     // desde el Instant de referencia
    dur_us: u32,
}

// Exportado a JSON, un evento por línea:
// {"name":"inference","cat":"detect","ph":"X","ts":10234,"dur":7900,"pid":1,"tid":3,"args":{"frame":512}}
```

### Salidas del profiling

Cada ejecución con `--profile` escribe sus archivos en `profiling/runs/{fecha_hora}/` y agrega una fila al histórico `profiling/history.csv`. La descripción del cambio que se está midiendo se pasa por parámetro:

**Muestra de profiling.** Solo se registran `tamaño de lote × 5` frames **consecutivos**: cinco lotes completos que pasan por todas las etapas. Con lote 16 son 80 frames; con lote 1, 5 frames.

- **Inicio fijo** con `--profile-start` (por defecto, el frame siguiente a 2 lotes de calentamiento, que se procesan pero no se registran). Así todas las ejecuciones miden los mismos frames y el histórico es comparable.
- **Qué entra en la muestra:** con el pipeline por etapas, un evento se registra si su frame está dentro de la muestra; los eventos sin frame (esperas en canales, subidas) se registran si ocurren entre el primer y el último evento de la muestra.
- **La ejecución termina al cerrar la muestra:** no se procesa el resto del video, así cada iteración de profiling tarda segundos.
- **Velocidad** = segundos de video de la muestra / segundos reales que tardó la muestra.
- **Precisión:** cinco lotes dan promedios estables, pero un p95 ruidoso. El histórico guarda promedios; para cambios pequeños conviene repetir la medición dos o tres veces con la misma descripción.

```bash
cargo run --release --features cuda,yolo11,profiling -- \
  --config bench.yaml \
  --profile \
  --profile-desc "aplicar preprocesado con GPU en lugar de CPU" \
  --profile-start 320 \
  --profile-rename get_frame=decode
```

| Archivo | Contenido | Para qué |
| --- | --- | --- |
| `timeline.png` | Gráfico de cascada como el panel Performance de las herramientas de desarrollo de Chrome: una franja por hilo, una barra por evento coloreada por proceso, eje horizontal en milisegundos, leyenda de colores | Ver de un vistazo qué etapas se solapan y dónde hay huecos |
| `events.csv` | Un evento por fila | Analizar una ejecución en detalle |
| `trace.json` | Formato Chrome Trace Event | Explorar la ejecución con zoom en [Perfetto](https://ui.perfetto.dev) |
| `profiling/history.csv` | Una fila por ejecución, una columna por proceso; se acumula entre ejecuciones | Comparar el avance entre modificaciones |

**`timeline.png`.** Se dibuja en Rust con `plotters` (backend de mapa de bits), sin depender de un navegador. Muestra la muestra completa (cinco lotes), con una franja por hilo (`decode`, `preprocess-rayon-3`, `inference`, `tracking`…) y el eje en milisegundos desde el primer evento; los límites entre lotes se marcan con líneas verticales.

**`events.csv`** (una fila por evento):

```csv
proceso,categoria,hilo,frame,inicio_us,duracion_us
decode,pipeline,1,512,10234500,4120
preprocess,detect,4,512,10238700,3180
inference,detect,2,512,10241950,7900
tracking,pipeline,3,512,10249900,410
```

**`profiling/history.csv`** (una fila por ejecución, una columna por proceso):

```csv
fecha,commit,descripcion,video,lote,frame_inicio,frames,velocidad_x,gpu,decode_ms,preprocess_ms,inference_ms,postprocess_ms,tracking_ms
2026-12-22T10:40,a1b2c3d,linea base,ref_1440p_5min,16,320,80,1.42,RTX 3060,9.8,3.4,8.1,1.2,0.4
2026-12-23T09:15,d4e5f6a,conversion y redimensionado en una pasada de swscale,ref_1440p_5min,16,320,80,1.91,RTX 3060,5.1,0.9,8.0,1.2,0.4
```

(Valores ilustrativos.) Columnas fijas: fecha, commit de git, descripción, video de referencia, tamaño de lote, frame de inicio, frames de la muestra (lote × 5), velocidad en segundos de video por segundo real y GPU. Cada columna de proceso guarda el **promedio por frame en milisegundos**; el p95 y el total quedan en `events.csv` de cada ejecución.

Reglas del histórico:

- **Solo se agregan filas.** Ninguna ejecución reescribe las anteriores.
- **Proceso nuevo → columna nueva** al final. Las filas anteriores quedan vacías en esa columna.
- **Proceso que no aparece en una ejecución → celda vacía**, nunca se borra la columna.
- **Proceso renombrado → se renombra la columna**, conservando sus valores. El profiler no puede adivinar que `get_frame` y `decode` son lo mismo, así que el cambio se declara con `--profile-rename viejo=nuevo` (se puede repetir) y queda registrado en `profiling/renames.csv` con fecha y commit.
- **Nunca se eliminan columnas.** Si un proceso desaparece, su columna queda con celdas vacías desde esa ejecución.
- **Escritura segura:** se escribe a un archivo temporal y se reemplaza el original al final, para no corromper el histórico si la ejecución se interrumpe.
- **Sin descripción no se agrega fila:** si falta `--profile-desc`, la ejecución escribe sus archivos propios pero no toca el histórico, para que cada fila tenga su explicación.

### Herramientas complementarias

- **Dentro de una etapa** (qué función consume el tiempo): `cargo flamegraph` o `perf` sobre el build release con símbolos de depuración (`debug = true` en el perfil de release solo para estas pruebas).
- **GPU:** `nvidia-smi dmon` para uso de GPU por segundo; Nsight Systems (`nsys profile`) para ver cuándo la GPU está ociosa entre inferencias.

### Procedimiento de medición

1. **Video de referencia fijo:** 5 minutos a 1080p y 5 minutos a 1440p de aforos reales, con tráfico denso.
2. **Condiciones fijas:** build release, misma GPU, misma configuración; 2 lotes de calentamiento sin registrar y una muestra de lote × 5 frames consecutivos desde el mismo frame de inicio.
3. **Métricas de referencia:** velocidad (segundos de video por segundo real), p50 y p95 por etapa, uso medio de GPU y de CPU, memoria máxima.
4. **Un cambio a la vez**, medido contra la referencia y con su descripción en --profile-desc, para que quede como una fila de profiling/history.csv.
5. **Se ataca siempre la etapa con mayor tiempo total** en el camino crítico, no la que parece más fácil.

### Cuellos de botella probables según el código

Son hipótesis sacadas de leer el código; cada una se confirma o descarta con la traza antes de cambiar nada.

| Hipótesis | Cómo confirmarla | Cambio propuesto |
| --- | --- | --- |
| Las etapas corren en serie y la GPU espera mientras se decodifica y preprocesa | Huecos entre inferencias en Perfetto; uso de GPU bajo en `nvidia-smi dmon` | Pipeline por etapas con canales con límite (sección de cambios, punto 6) |
| Se convierte cada frame completo a RGB (unos 11 MB a 1440p) solo para después reducirlo a 640 | Tiempo de `get_frame` alto frente a `preprocess` | Hacer conversión y redimensionado al tamaño del modelo en una sola pasada de swscale; el frame a resolución completa solo se necesita para depurar o para recortes de apariencia |
| `ffmpeg_frame_to_frame` crea un `Vec` nuevo por frame y copia fila por fila | Asignaciones en el flamegraph | Reutilizar buffers con un pool de frames |
| ONNX copia bytes a `f32` y de vuelta en cada inferencia | Tiempo de `detection_inference` mayor que el tiempo de GPU en Nsight | Tensor tipado sin copia; evaluar IoBinding de ONNX Runtime |
| Lote de 1 frame deja la GPU subutilizada | Uso de GPU bajo aun con el pipeline por etapas | Probar lotes de 4 y 8 con `yolo11s_dyn.onnx`, que ya está en `assets/models` |
| Decodificación en CPU limita en nodos con pocos núcleos | `decode` domina después de los cambios anteriores | Decodificación por hardware (NVDEC) como adaptador de `FrameSource` con su propia feature |

El objetivo medible es la velocidad en segundos de video por segundo real con la GPU más barata elegida para la nube, porque de ella depende el costo por hora de video.

## Entorno de prueba

Detalle en `bench/README.md`.

- **Video:** `assets/videos/clip_5m00_6s.mp4`: 6 s (5:00 a 5:06) de `11_03-12-2026_10_49_58.mp4`; HEVC, 2560 × 1440, 15 fps, 90 frames.
- **Modelos** (antes de la primera corrida: `bash scripts/assemble_models.sh` une los ONNX partidos y verifica su SHA-256):

| Familia | Archivo | Licencia | Contrato |
| --- | --- | --- | --- |
| `yolo11` | `assets/models/yolo11s_dyn.onnx` | AGPL-3.0, solo pruebas | entrada `images [N,3,640,640]`, salida `output0 [N,84,8400]` |
| `ppyoloe` | `assets/models/ppyoloe_plus_s/ppyoloe_plus_crn_s_80e_coco.onnx` | Apache-2.0 | ver `assets/models/ppyoloe_plus_s/README.md` |
| `picodet` | `assets/models/picodet_l_320/picodet_l_320_coco_lcnet.onnx` | Apache-2.0 | ver `assets/models/picodet_l_320/README.md` |

- **Configuraciones:** `bench/configs/<familia>_<backend>.yaml` (CPU con lote 8, CUDA con lote 16, modo secuencial, `.aftrk` y video, guardado parcial cada 2 s).
- **Salidas:** resultados en `bench/output/<config>/`; profiling en `bench/profiling/runs/<fecha>_<config>/` (timeline.png, events.csv, trace.json, summary.json) y una fila por corrida en `bench/profiling/history.csv`.
- **Referencia en el frame 45** (umbral 0.35, solo vehículos): PP-YOLOE+ s detecta 19 carros, 7 motos y 2 camiones; PicoDet-L 320 detecta 14 carros, 2 motos y 3 camiones o buses.
