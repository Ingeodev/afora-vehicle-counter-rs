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

Medido en CPU el 28 de diciembre de 2026 con el clip de 1 minuto (HEVC 1440p, 15 fps): decodificar en un hilo, como hace hoy `VideoSource`, da 3.3x tiempo real; con 4 hilos, 10x; con todos los núcleos, 14x. En GPU, la decodificación es el primer cuello de botella. Orden de ataque:

1. Decodificación multihilo en CPU.
2. NVDEC copiando cada frame a la CPU; NVENC para el video etiquetado.
3. `Frame` en memoria del acelerador, preprocesado con un kernel CUDA e inferencia sin copias (IoBinding). El mismo cambio de `Frame` sirve para pasar buffers DMA de MPP a RGA en la RK3588.
4. TensorRT en FP16 como proveedor dentro de ONNX Runtime, con caché del motor por tipo de GPU.

Proyección (sin medir en GPU todavía): 3–4x hoy, 6–8x con el paso 1, 10–15x con el paso 2, 20x o más con el paso 3.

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
4. **Compilación:** `cargo build --release --no-default-features --features cuda,aftrk,profiling,<familia>`, con la familia leída de `detection.family`. La carpeta `target/` remota se conserva entre corridas.
5. **Proceso:** `afora-cli run` con la configuración, `--input` apuntando al video remoto, la salida y el profiling dentro de `/workspace/results/<fecha>_<config>/` y `--profile-desc`. Durante el proceso guarda `nvidia-smi dmon` (uso de GPU, NVDEC y memoria) y, al empezar, `env.txt` con GPU, driver, CUDA, CPU, núcleos y las aceleraciones de ffmpeg.
6. **Descarga** a `bench/vast/<fecha>_<config>/`: la carpeta de profiling (`trace.json`, `timeline.png`, `summary.json`, `events.csv`), las salidas de los suscriptores (`.aftrk`, video etiquetado si está activo, `job_report.json`), el registro de la corrida, `env.txt` y el uso de GPU.
7. **Histórico:** antes de procesar se copia el `bench/profiling/history.csv` local a la carpeta remota de profiling; al terminar, la fila nueva se trae de vuelta al histórico local. Si el histórico local cambió durante la corrida, no se sobrescribe y la fila queda en la carpeta descargada para agregarla a mano.
8. **Cierre:** detiene la instancia salvo `--keep`.

*Prueba:* con el clip de 1 minuto, un solo comando deja en `bench/vast/` el profiling, el `.aftrk` y una fila nueva en `bench/profiling/history.csv` con `gpu = cuda:0`. Una segunda corrida sin cambios de código no recompila ni vuelve a subir el video.

### 12. Línea base en CUDA y lectura del video

- Primera fila del histórico en GPU con el código actual (PP-YOLOE+ s, lote 8, por etapas).
- Decodificación multihilo en `VideoSource`; medir en CPU y en GPU.
- Fuente con NVDEC (feature propia) que copia cada frame a la CPU; el resto del pipeline no cambia.
- NVENC para el video etiquetado.
- *Prueba:* velocidad mayor que la línea base en cada paso, una fila del histórico por cambio y el `.aftrk` igual al de la línea base.

### 13. Todo en GPU

- `Frame` puede vivir en memoria del acelerador (diseño compartido con la RK3588 para buffers DMA de MPP a RGA).
- Preprocesado CUDA: escalado, NV12 a RGB y normalización directo al tensor del modelo (crate `cudarc`).
- Inferencia sin copias con IoBinding de ONNX Runtime.
- Los suscriptores que piden imágenes las bajan de la GPU o dibujan allí y codifican con NVENC.
- *Prueba:* mismas detecciones que el camino por CPU (comparación con tolerancia) y velocidad mayor que la fase 12.

### 14. TensorRT

- TensorRT como proveedor de ONNX Runtime, en FP16, con caché del motor por tipo de GPU.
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
