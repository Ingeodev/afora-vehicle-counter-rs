# PLAN v2: afora_vc como motor de analítica en cámara, borde, nube y escritorio

Continúa `PLAN.md` (fases 1 a 10, primera versión en CPU y CUDA). Recoge las decisiones del 28 de diciembre de 2026 sobre el objetivo final de la librería y ordena el trabajo que sigue. La numeración de fases continúa desde la 11. Si este archivo y `PLAN.md` difieren, manda este.

Antes de escribir código, leer las skills del proyecto: `afora-vc-estilo-y-requisitos`, `afora-vc-arquitectura` y `afora-vc-backends`.

## Resumen

- **Un mismo código para cuatro entornos:** cámaras propias (sensor MIPI), dispositivos conectados a cámaras (RTSP o USB), servidores efímeros con GPU en la nube (videos desde S3) y Afora Studio (videos desde su VFS).
- **Tres momentos de decisión:** compilación (lo técnico), instalación (el modelo) y operación (qué hacer con los resultados). El usuario solo participa en la operación y solo ve lógica de analítica de tráfico.
- **El núcleo termina en el tracking.** Todo lo demás, incluido el posprocesado de trayectorias, son suscriptores que se componen como piezas a partir de un plano en YAML o JSON, que puede salir de un diagrama, de la app móvil o de Afora.
- **Primero, el entorno de pruebas en Vast.ai (fase 11):** un comando sube código y video a una máquina con GPU, procesa con profiling y descarga los resultados. Sin él no se puede medir nada en GPU, porque la máquina de desarrollo no tiene.

## Decisiones

### Tres momentos de decisión

| Momento | Qué se decide | Quién | Cómo |
| --- | --- | --- | --- |
| Compilación | Backend (CPU, CUDA, RK3588), arquitectura del modelo (PP-YOLOE+, PicoDet, YOLO), tipo de fuente, tracker y sus parámetros, parámetros por defecto del posprocesado | Quien construye cada producto | Features de Cargo y un perfil de compilación incorporado al binario |
| Instalación | El paquete del modelo: archivo (`.onnx` o `.rknn`) y manifiesto | Despliegue y actualizaciones | Archivo instalado junto al binario; intercambiable sin recompilar |
| Operación | El plano: suscriptores, sus parámetros y cómo se conectan; la fuente concreta (URL, clave de S3, ruta del VFS) | El usuario, desde diagrama, app móvil o Afora | Plano YAML o JSON por tarea (nube) o por sesión (en vivo) |

### Modelo intercambiable

- La arquitectura se fija al compilar; el archivo del modelo se cambia después si cumple el mismo contrato de entrada y salida.
- Cada modelo viaja como **paquete**: el archivo más un manifiesto con familia, nombres de clase, tamaño de entrada y lote (el lote se lee del modelo si es fijo).
- Al cargarlo, el binario comprueba que la familia coincide con la compilada y que las formas de entrada y salida cumplen el contrato; si no, lo rechaza antes de procesar.
- El plano se refiere a las clases por nombre y se valida contra las clases del modelo cargado.

### Núcleo, suscriptores y plano

- El núcleo publica `core.tracks`: tracks crudos por frame y el aviso de fin de cada trayectoria, que es el contrato de eventos actual.
- Cada suscriptor declara qué tipo de dato recibe y qué tipo entrega. Tipos de puerto: `tracks`, `trajectories`, `images`, `events` y `aggregates`. Una conexión solo es válida entre puertos del mismo tipo, y el grafo no admite ciclos.
- **`refine` es un suscriptor que se inserta por defecto** entre `core.tracks` y todo lo que pide `trajectories`: une fragmentos del mismo vehículo, completa huecos y decide la clase por voto. Solo se quita si el plano dice `refinement: off`; entonces `trajectories` entrega las trayectorias del tracker sin cambios. Para unir fragmentos espera un tiempo configurable antes de dar una trayectoria por terminada, y esa espera se suma al retraso de los resultados en vivo.
- El catálogo de suscriptores es abierto: las aplicaciones anfitrionas (firmware, Afora, el worker) pueden registrar los suyos. Reemplaza al enum cerrado `TrackerSubscriberChoice`.
- Ejemplo de plano:

```yaml
source: { uri: "s3://..." }          # en vivo: la cámara configurada
refinement: on                       # por defecto
subscribers:
  - id: cruces
    type: line_crossing
    input: trajectories
    params: { line: [[120, 400], [900, 380]] }
  - id: conteo
    type: interval_count
    input: cruces.events
    params: { interval: 15m, by: [class, direction] }
  - id: guardar
    type: aftrk_writer
    input: trajectories
```

### Unidad de trabajo por entorno

| Entorno | Anfitrión | Unidad de trabajo | Fin |
| --- | --- | --- | --- |
| Nube (Vast.ai u otro) | `afora-worker` | Tarea: un video con su plano, tomada de la cola de Supabase | Al terminar el video |
| Cámara propia (MIPI) | Firmware | Sesión continua con el plano que manda la app móvil | Apagado o cambio de plano |
| Dispositivo con cámara (RTSP o USB) | Servicio local | Sesión continua | Apagado o cambio de plano |
| Afora Studio | Afora | Video del VFS con el plano del diagrama | Al terminar el video |

La librería ofrece la misma interfaz para todos: `Engine::start(fuente, plano)`, más `replace_plan` y `stop` en vivo. La cola, el almacenamiento y la app móvil viven en el anfitrión, no en la librería.

### Rendimiento en GPU

Todas las cifras son de una RTX 3090 en Vast.ai (16 vCPU EPYC 7452, 1 NVDEC), con PP-YOLOE+ s, lote 16, pipeline por etapas, sin video etiquetado y el video de cámara de 30 minutos (HEVC 2560x1440, 15 fps, 27016 frames). El `.aftrk` de cada paso es idéntico byte a byte al de referencia (381812 líneas de puntos, 3735 tracks); el clip de 1 minuto se usa solo para precisión porque decodifica más lento que el de cámara.

| Paso | Tiempo de 30 min | Velocidad | Qué limitaba después |
| --- | --- | --- | --- |
| Base: secuencial, decodificación en 1 hilo, con video etiquetado (clip de 1 min) | — | 1.5x | Decodificación |
| Decodificación con todos los hilos (`set_threading`) | 560 s | 3.2x | Detector: copias de tensores |
| Tensores f32 sin copias, posproceso en el hilo de tracking, memoria fijada e IoBinding | 193 s | 9.3x | Detector: salidas y copias de memoria |
| Salidas fijadas reutilizadas y etapa propia de preprocesado | 167 s | 10.8x | Detector (89 ms por lote) |
| Pool de búferes f32 grandes | 164 s | 11.0x | Lector (5.7 ms por frame) |
| Conversión YUV→RGB en 8 franjas paralelas, sin copia | ~115 s (estimado) | ~15.6x (muestra) | CPU |
| 2 videos en paralelo, un proceso por video | 181 s por 60 min | 19.9x conjunto | CPU (GPU al 64%) |
| 3 videos en paralelo | 281 s por 90 min | 19.2x conjunto | CPU (GPU al 63%) |

**L4 (Irlanda, 12.8 núcleos efectivos de un EPYC 7282, 4 NVDEC, $0.35/h bajo demanda)**, medido el 29 de diciembre con un clip de 3 minutos cortado sin recodificar del mismo video (`assets/videos/cam_10_3min.mp4`, 2701 frames). Dos corridas iguales difieren un 3%; la velocidad sale del tiempo de proceso de cada video, sin la carga del modelo.

| Configuración | Proceso | Velocidad | Precisión |
| --- | --- | --- | --- |
| 1 video, decodificación en CPU, f32 | 16.3 s | 11.0x | Referencia en la L4 |
| 1 video, NVDEC, f32 | 15.7 y 16.2 s | ~11.3x | Idéntica a CPU |
| 1 video, NVDEC, entrada u8 | 15.7 s | 11.5x | Idéntica a f32 |
| 2 videos en paralelo, NVDEC, f32 | 26.0 s en total | 13.8x conjunto | Idéntica |
| 4 videos en paralelo, NVDEC, f32 | 46.4 s en total | 15.5x conjunto (GPU al 93%) | Idéntica |
| 1 video, TensorRT FP16 | 12.5 s (+7 s de carga del motor) | 14.4x | 392 tracks contra 391, +1.4% de puntos |
| 4 videos en paralelo, TensorRT FP16 | ~35.5 s cada uno (45 s con la carga) | ~20.3x conjunto (GPU al 51%) | Los 4 iguales entre sí |

Lo aprendido:

- **glibc y los búferes grandes:** todo bloque de más de 32 MB se sirve con `mmap` y se devuelve al sistema al liberarlo, así que el lote de entrada (78 MB) y el de salida (43 MB) pagaban fallos de página en cada lote (~25 ms). El umbral no sube de 32 MB: hay que reutilizar los búferes (`shared::utilities::f32_pool`).
- **Copias a la GPU:** desde memoria normal, ONNX Runtime pasa por un búfer intermedio (~30 ms por lote). Con memoria fijada (`CUDA_PINNED`) e IoBinding va por DMA. Las salidas también van a búferes fijados propios, reservados una vez por tamaño de lote.
- **La inferencia no era el límite:** `ort_run` cuesta 35 ms por lote de 16 (2.2 ms por frame) y la GPU estaba al 32% con un video. Lo caro eran las copias y la memoria alrededor.
- **Con un solo video, el límite es la CPU:** decodificar HEVC 1440p cuesta ~10 ms de CPU por frame y el redimensionado bicúbico a 640, otros ~5 ms. Por eso 3 videos no rinden más que 2 en 16 vCPU.
- **NVDEC en Vast depende del host:** en la 3090 (host de varias GPU, driver 610.57.04) NVDEC responde `CUDA_ERROR_NO_DEVICE`; en la L4, con el mismo driver y el mismo `NVIDIA_DRIVER_CAPABILITIES=compute,utility`, funciona (~1050 fps con 1.3 s de CPU para 2701 frames, contra 208 fps y 58 s de CPU). FFmpeg cae a CPU sin fallar si NVDEC no inicia; `run.sh` lo reporta como `NVDEC: falla`, y `input.nvdec: false` fuerza la CPU.
- **En la L4 la inferencia en FP32 sí es el límite:** `ort_run` cuesta 58 ms por lote (35 ms en la 3090). TensorRT en FP16 lo baja a 19 ms, a cambio de ~7–9 s de carga del motor por proceso y 5.4 GB de memoria en vez de 3.1 GB. Con TensorRT y 4 videos, el límite vuelve a ser la CPU (12.8 núcleos): redimensionado (~7 ms por frame), conversión a RGB (~2 ms) y posproceso (~1 ms).

Orden de ataque que sigue:

1. Preprocesado en GPU (fase 13): con NVDEC y TensorRT, lo que queda en la CPU es el redimensionado y la conversión a RGB.
2. Validar FP16 con conteos por intersección o con la referencia de Paddle antes de usarlo en producción.
3. Varios videos por proceso, para pagar una sola vez la carga del motor de TensorRT.
4. Escalar a la resolución del modelo al decodificar: es lo más barato en CPU, pero cambia las detecciones y exige comparar con tolerancia.

## Fases

### 11. Entorno de pruebas en Vast.ai

Un comando, desde la máquina de desarrollo, que sube el código y el video a una instancia con GPU, compila, procesa con profiling y descarga el profiling y lo que generaron los suscriptores.

```bash
scripts/vast/run.sh --config bench/configs/ppyoloe_s_cuda.yaml \
  --input bench/output/dummy_analisis_1min/clip_5m00_60s.mp4 \
  --desc "ppyoloe cuda base" [--keep]
```

**Requisitos previos (a cargo del usuario):** cuenta en vast.ai con saldo, clave SSH pública cargada en la cuenta y la clave de API registrada localmente con `vastai set api-key` (la clave nunca entra al repositorio ni a los scripts).

**Archivos:**

| Archivo | Contenido |
| --- | --- |
| `scripts/vast/vast.env` | Valores por defecto versionados: filtro de ofertas, imagen, disco, carpetas remotas |
| `scripts/vast/vast.sh` | `up` (crea o enciende la instancia y espera a que esté lista), `down` (la detiene), `destroy`, `ssh`, `status` |
| `scripts/vast/setup.sh` | Se ejecuta en la instancia una sola vez (deja una marca): Rust, librerías de desarrollo de ffmpeg, verificación de GPU y de NVDEC |
| `scripts/vast/run.sh` | El ciclo completo, descrito abajo |
| `.vast/` | Estado local (id de la instancia); ignorado por git |
| `bench/vast/` | Resultados descargados; ignorado por git porque contiene videos y trayectorias reales |

**Instancia:**

- Oferta: `gpu_name=RTX_3090 num_gpus=1 cpu_cores_effective>=8 inet_down>=300 reliability>0.98 datacenter=true disk_space>=60 cuda_vers>=12.4`, la más barata. RTX 3090 o A5000; una 4090 no acelera mientras el límite sea la CPU.
- Imagen: `nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04` (CUDA, cuDNN y `nvcc` para los kernels de la fase 13), con `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` para que el contenedor vea NVDEC y NVENC.
- Solo centros de datos verificados: el clip tiene placas y rostros reales.
- Por defecto, `run.sh` detiene la instancia al terminar (solo se paga el disco) y conserva el código y la compilación; `--keep` la deja encendida.

**Lo que hace `run.sh`:**

1. **Instancia:** lee `.vast/instance`; si no existe la crea con el filtro, y si está detenida la enciende. La primera vez ejecuta `setup.sh`.
2. **Código:** rsync de `afora_vc` y de `../aftrk` (dependencia por ruta mientras no exista el repositorio), sin `target/`, `bench/output/` ni `bench/vast/`. Sube el paquete del modelo que nombra la configuración.
3. **Video:** rsync del archivo de `--input`; si ya está con el mismo tamaño y fecha, no se vuelve a subir.
4. **Compilación:** `cargo build --release -p afora-cli --no-default-features --features cuda,aftrk,profiling,<familia>`, con la familia leída de `detection.family`. La carpeta `target/` remota se conserva entre corridas.
5. **Proceso:** `afora-cli run` con la configuración, `--input` apuntando al video remoto, la salida y el profiling dentro de `/workspace/results/<fecha>_<config>/` y `--profile-desc`. Durante el proceso guarda `nvidia-smi dmon` (uso de GPU, NVDEC y memoria) y, al empezar, `env.txt` con GPU, driver, CUDA, CPU, núcleos y las aceleraciones de ffmpeg.
6. **Descarga** a `bench/vast/<fecha>_<config>/`: la carpeta de profiling (`trace.json`, `timeline.png`, `summary.json`, `events.csv`), las salidas de los suscriptores (`.aftrk`, video etiquetado si está activo, `job_report.json`), el registro de la corrida, `env.txt` y el uso de GPU.
7. **Histórico:** antes de procesar se copia el `bench/profiling/history.csv` local a la carpeta remota de profiling; al terminar, la fila nueva se trae de vuelta al histórico local. Si el histórico local cambió durante la corrida, no se sobrescribe y la fila queda en la carpeta descargada para agregarla a mano.
8. **Cierre:** detiene la instancia salvo `--keep`.

*Prueba:* con el clip de 1 minuto, un solo comando deja en `bench/vast/` el profiling, el `.aftrk` y una fila nueva en `bench/profiling/history.csv` con `gpu = cuda:0`. Una segunda corrida sin cambios de código no recompila ni vuelve a subir el video.

### 12. Línea base en CUDA y lectura del video

**Estado (29 de diciembre de 2026):** hecho, salvo NVDEC funcionando en un host y NVENC. Ver la tabla de *Rendimiento en GPU*.

- [x] Primera fila del histórico en GPU con el código anterior (1.5x con el clip de 1 minuto).
- [x] Decodificación multihilo en `VideoSource`.
- [x] Pipeline por etapas de 4 hilos: lector → preprocesado → detector (solo inferencia) → tracking (posproceso, tracking y publicación), con canales de capacidad 0.
- [x] Tensores f32 sin pasar por bytes (`TensorData`), memoria fijada e IoBinding en CUDA, salidas fijadas reutilizadas y pool de búferes grandes.
- [x] Conversión YUV→RGB por franjas paralelas escribiendo directo en el `Frame` (`media_source::adapters::yuv_to_rgb`), probada igual a la conversión entera.
- [x] NVDEC con la feature `cuda`: decodifica en la GPU y baja NV12, que se separa por franjas al mismo YUV que entrega la CPU. Si NVDEC no inicia, sigue en CPU con todos los hilos. **No probado en GPU:** el host de las pruebas no expone NVDEC al contenedor.
- [x] `run.sh` con varios `--input`: después de la muestra procesa todos a la vez en la misma GPU, un proceso por video.
- [x] NVDEC medido en la L4: mismo `.aftrk` que la CPU; `input.nvdec: false` fuerza la CPU.
- [ ] NVENC para el video etiquetado (hoy el escritor limita a ~24 ms por frame cuando está activo).
- *Prueba:* velocidad mayor que la línea base en cada paso, una fila del histórico por cambio y el `.aftrk` igual al de la línea base. Cumplida en cada paso medido.

### 13. Todo en GPU

- [x] Inferencia con IoBinding de ONNX Runtime (adelantado a la fase 12).
- [x] Entrada u8 NHWC: `scripts/models/u8_input.py` deriva un modelo que normaliza dentro del grafo con la misma tabla que `PreprocessSpec::lut`; el runtime detecta la entrada u8. Salidas y `.aftrk` idénticos al modelo f32, en CPU y en la L4; misma velocidad con un video y ~0.4 GB menos de memoria.
- `Frame` puede vivir en memoria del acelerador (diseño compartido con la RK3588 para buffers DMA de MPP a RGA).
- Preprocesado CUDA: escalado, NV12 a RGB y normalización directo al tensor del modelo (crate `cudarc`).
- Que el preprocesado escriba directo en el búfer fijado (hoy se copia: ~7 ms por lote en f32, ~2 ms en u8).
- Los suscriptores que piden imágenes las bajan de la GPU o dibujan allí y codifican con NVENC.
- *Prueba:* mismas detecciones que el camino por CPU (comparación con tolerancia) y velocidad mayor que la fase 12.

### 14. TensorRT

- [x] TensorRT como proveedor de ONNX Runtime: `detection.runtime.tensorrt: { fp16, cache_dir }` con `device: cuda`. Perfil de formas de lote 1 a `batch_size` leído del modelo y caché del motor en `trt_cache/` junto al modelo. `setup.sh` instala TensorRT 10.9 para CUDA 12.8. Configuración de prueba: `bench/configs/ppyoloe_s_trt_fp16.yaml`.
- [x] Medido en la L4: inferencia de 58 a 19 ms por lote; 14.4x con un video y ~20x con 4 en paralelo. FP16 cambia poco (392 tracks contra 391).
- [ ] Validar FP16 con conteos por intersección o la referencia de Paddle (fase 5).
- *Prueba:* la referencia de Paddle (fase 5) sigue coincidiendo dentro de la tolerancia y la inferencia es más rápida que con CUDA.

### 15. Paquete de modelo y tres momentos de decisión

- Manifiesto del modelo, validación del contrato al cargarlo y clases por nombre desde el paquete.
- `JobConfig` se divide en perfil de compilación, paquete de modelo y plano de operación.
- *Prueba:* cambiar el modelo por otro de la misma familia con otras clases no requiere recompilar; un modelo de otra familia se rechaza con un error claro.

### 16. Catálogo de suscriptores y plano

- Puertos tipados, catálogo abierto con el esquema JSON de los parámetros de cada suscriptor (el editor visual lo usa para dibujar sus formularios) y compilación del plano: validación de tipos y parámetros, sin ciclos, todos los errores juntos.
- Los suscriptores se encadenan: uno puede leer la salida de otro.
- Logger, video etiquetado y escritor de `.aftrk` pasan a ser piezas del catálogo.
- *Prueba:* el mismo plano en YAML y en JSON produce el mismo resultado; un plano con un tipo incompatible o un ciclo se rechaza antes de procesar.

### 17. `refine` como suscriptor por defecto

Reemplaza la fase 9 de `PLAN.md`.

- Voto de clase, interpolación de huecos y unión de fragmentos con espera configurable.
- Insertado por defecto; `refinement: off` lo quita.
- *Prueba:* fragmentos por vehículo antes y después en clips anotados de intersecciones (la prueba de IDF1 pendiente de la fase 6).

### 18. Interfaz de sesión

- `Engine::start(fuente, plano)`, `replace_plan` y `stop`. El modelo se carga una vez por `Engine` y se reutiliza entre tareas.
- *Prueba:* dos tareas seguidas con planos distintos sobre el mismo `Engine` no comparten estado de suscriptores.

### 19. `afora-worker` para la nube

- Binario aparte que usa afora_vc como librería.
- Cola en Supabase: un rol que solo puede llamar a tres funciones (tomar tarea con `SKIP LOCKED`, renovar el plazo, cerrar con resultado o error).
- URLs firmadas por tarea para leer el video y escribir los resultados; la instancia no tiene credenciales de S3.
- Descarga del video a disco local antes de procesar, validación del plano antes de usar la GPU, resultados subidos solo al terminar (reintentar es seguro) y apagado de la instancia cuando la cola queda vacía.
- Imagen Docker con el binario, ffmpeg, el paquete del modelo y `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`.
- *Prueba:* matar la instancia a mitad de un video hace que otra lo retome desde cero y lo termine.

### 20. Fuentes en vivo (MIPI, USB y RTSP)

- Hora UTC de captura en cada frame.
- Si la detección se atrasa, se descartan frames antes de procesarlos y se cuentan.
- Política por suscriptor cuando se atrasa: los de analítica no pierden datos; los visuales descartan imágenes viejas.
- Reconexión de la fuente con un aviso de corte: el tracker empieza de cero y los analizadores marcan el intervalo como incompleto.
- Resultados por intervalo, `.aftrk` dividido por hora, supervisión de suscriptores (se reinicia el que falla sin detener la sesión) y guardado periódico del intervalo abierto.
- *Prueba:* una sesión de 24 horas con memoria estable, con un corte de red simulado que queda marcado en los resultados.

### 21. Fuentes S3 y VFS

- S3 a través del worker (descarga a disco); VFS a través de un lector que entrega Afora Studio.
- *Prueba:* el mismo plano sobre el mismo video da el mismo `.aftrk` desde archivo local, S3 y VFS.

## Pendientes de la primera versión

- Prueba de IDF1 con 2 o 3 clips anotados de intersecciones (fase 6); pasa a la fase 17.
- Crear el repositorio `Ingeodev/aftrk` y cambiar la dependencia por ruta a git: hoy la rama no compila fuera de la máquina de desarrollo.
- Opción de NMS sin distinción de clase para reducir la ambigüedad `car`/`truck` del modelo.
- Las features `rtdetr` y `rfdetr` existen sin postprocesador: implementarlas o quitarlas.
- RKNN no acepta la segunda entrada de PP-YOLOE (`scale_factor`).
- `README.md` describe el diseño anterior.
- `PLAN.md` remite a un `afora-cloud.md` que no existe; la nube queda en las fases 19 y 21 de este plan.
