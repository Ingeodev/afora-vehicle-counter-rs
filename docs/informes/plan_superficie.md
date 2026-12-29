# Plan: superficie de rendimiento y mínimo global (RTX 3090)

Objetivo: encontrar la combinación de parámetros que minimiza el **tiempo de máquina por hora de video**,
`f(x) = 3600 / velocidad_total(x)` en segundos. A precio fijo por hora, eso también minimiza el costo.
La velocidad es la del conjunto de videos que corren a la vez, no la de cada video.

Restricciones:
- **Precisión:** los conteos no pueden alejarse de la referencia (f32, 640, bicúbico, todos los frames)
  más que la tolerancia que acordemos.
- **RAM:** cabe en la RAM de la instancia.

## Por qué no barrer todas las variables juntas

Con 8 variables de 3 a 5 niveles cada una, la cuadrícula completa pasa de 10 000 corridas. Además, el proceso
se comporta como una tubería con dos recursos, CPU y GPU, y la velocidad la fija el que se satura primero:

    velocidad(x) ≈ min( núcleos_CPU / costo_CPU_por_frame(x),  1 / costo_GPU_por_frame(x),  N × velocidad_1_video(x) )

Por eso la superficie no es suave: tiene una arista donde la CPU y la GPU se saturan a la vez, y el mínimo
global está cerca de esa arista. El plan mide cuánto cuesta cada variable en CPU y en GPU por frame. Con esas
dos funciones se arma la superficie, y solo se corren las combinaciones que hacen falta para comprobarla.

## Variables candidatas

| Variable | Configurable hoy | Qué esperamos | Afecta la precisión |
|---|---|---|---|
| N: videos en paralelo (1-4) | sí (run.sh) | fuerte: reparte la CPU ociosa | no |
| `detection.batch_size` | sí | ya medido: plano desde 4; solo interactúa con N y con la RAM | no |
| `detection.input_size` (480-768) | sí, si el ONNX acepta otros tamaños (hay que comprobarlo) | fuerte en GPU, moderado en CPU (redimensionado) | **sí** |
| Filtro de redimensionado (bicúbico/bilineal) | **no**: está fijo en el código | moderado en CPU, que es el cuello de botella | sí, leve |
| TensorRT FP16 en la 3090 | sí | baja la GPU; solo importa si la GPU llega a saturarse | sí, leve |
| `detection.runtime.threads` (ORT) | sí | débil con CUDA | no |
| `pipeline.channel_capacity` | sí | débil | no |
| Franjas de la conversión RGB | **no**: fijo en 8 | débil-moderado | no |
| Saltar frames (1 de cada k) | **no existe** | casi lineal | **sí, fuerte** (tracking) |

## Fases

### Fase 0: medición confiable (sin GPU paga)
- Convertir `sweep_remote.sh` en `scripts/vast/sweep.sh`:
  - lee una matriz de combinaciones en CSV y se puede retomar si se corta (la 3090 es interrumpible);
  - corre desacoplado del SSH;
  - guarda el **tiempo interno de proceso** (sin la carga del modelo), la CPU de usuario y de sistema (`time %U %S`),
    el uso de GPU, la RAM máxima y el `.aftrk`.
- Repetir cada punto 3 veces y usar la mediana. Ruido observado: 3-4 %.
- Exponer en la configuración el filtro de redimensionado (`preprocess.filter`). Es un cambio chico; el número
  de franjas solo se expone si el cribado lo justifica.
- Script de análisis en Python: lee los CSV, ajusta los modelos y escribe las gráficas en el informe HTML.

### Fase 1: precisión (sin GPU paga, CPU local)
- Definir la métrica de precisión: tracks de 15 puntos o más y sus clases, frente a la referencia en el clip.
  Mejor aún, conteos por intersección si `afora_analytics` ya los da.
- Medir el error de input_size, del filtro y de FP16 en el clip. Lo que pase la tolerancia queda en el dominio
  permitido; lo que no, se descarta antes de gastar GPU.

### Fase 2: cribado, una variable a la vez (~35 min de 3090, ~$0,20)
- Alrededor de la base (batch 8, 640, bicúbico, f32, N=2): 3 niveles de cada variable, 3 repeticiones.
- **Criterio para conservar una variable:** si mueve la velocidad o el costo del recurso que limita más del
  8 % (el doble del ruido), se queda. Si no, se fija en su mejor valor y sale del análisis.
- **Expectativa:** salen threads de ORT, channel_capacity y franjas, y el batch queda fijo en 8.
  Quedan N, input_size y quizá el filtro.

### Fase 3: superficie de las variables que quedan (~40 min, ~$0,25)
- Diseño factorial completo con las 2 o 3 variables que sobrevivan: N ∈ {1, 2, 3, 4} × input_size
  (3 tamaños) × filtro (2). Son 24 puntos por 3 repeticiones = 72 corridas del clip.
- **Ajustar dos modelos y elegir el de menor error de validación cruzada:**
  - (a) el de cuello de botella de arriba, con `costo_CPU(x)` y `costo_GPU(x)` medidos;
  - (b) una regresión cuadrática con interacciones.
- **Mínimo global:** las variables son discretas, así que se evalúa el modelo en **todo** el dominio
  permitido y se toma el menor. Así el mínimo es global por construcción, sin depender de un optimizador.
- **Gráficas:** un mapa de calor de f(N, input_size) para cada filtro, y la frontera entre velocidad y precisión.

### Fase 4: validación (~25 min, ~$0,15)
- Correr el óptimo predicho y los 2 siguientes con el **video de 30 minutos**, con 3 repeticiones.
- Aceptar el modelo si el error de predicción es menor al 5 %. Si no, agregar puntos cerca del mínimo y
  volver a ajustar.
- Recalcular el escenario de 72 horas y actualizar `informe_gpu.html` (sección nueva y conclusión).

Total estimado: unas 2 horas de 3090, menos de $1, más el trabajo local de las fases 0 y 1.

## Fuera de este plan, para decidir aparte
- **Saltar frames:** es una decisión de requisito (cuántos fps necesita el tracking para contar bien), no de
  rendimiento. Si se acepta, se agrega como variable en la fase 3.
- **NVDEC y preprocesamiento en GPU:** mueven el cuello de botella de la CPU a la GPU y cambian toda la
  superficie. Este plan optimiza el sistema actual; con preprocesamiento en GPU habría que repetir las fases 2 a 4.
