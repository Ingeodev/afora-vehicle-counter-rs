# Entorno de prueba de afora_vc

## Video de prueba

`assets/videos/clip_5m00_6s.mp4`: 6 s del video `11_03-12-2026_10_49_58.mp4`, del minuto 5:00 al 5:06.

| Propiedad | Valor |
| --- | --- |
| Códec | HEVC (igual que el original, para probar el mismo decodificador) |
| Resolución | 2560 × 1440 |
| fps | 15 (el original tiene fps promedio levemente distinto de 15: probar la ruta de PTS) |
| Frames | 90 |

Se cortó con re-codificación (`-ss 300 -t 6`, libx265 CRF 20) para que empiece exactamente en 5:00 y no en el keyframe anterior.

## Modelos

| Config | Modelo | Licencia | Lote |
| --- | --- | --- | --- |
| `yolo11s_*` | `assets/models/yolo11s_dyn.onnx` (ya existente; entrada `images [batch,3,h,w]`, salida `output0 [batch,84,anchors]`) | AGPL-3.0 (solo pruebas) | dinámico |
| `ppyoloe_s_*` | `assets/models/ppyoloe_plus_s/ppyoloe_plus_crn_s_80e_coco.onnx` (640) | Apache-2.0 | dinámico |
| `picodet_l_*` | `assets/models/picodet_l_320/picodet_l_320_coco_lcnet.onnx` (320) | Apache-2.0 | dinámico |

Los ONNX de Paddle llegan partidos en trozos de 20 MB: antes de la primera corrida, `bash scripts/assemble_models.sh` (verifica el SHA-256).

`yolo11s.onnx` tiene lote fijo de 1; por eso las configs usan `yolo11s_dyn.onnx`.

## Configuraciones

| Archivo | Features de compilación | Lote | Muestra de profiling (lote × 5) |
| --- | --- | --- | --- |
| `configs/yolo11s_cpu.yaml` | `onnx,yolo11` | 8 | 40 frames |
| `configs/yolo11s_cuda.yaml` | `cuda,yolo11` | 16 | 80 frames |
| `configs/ppyoloe_s_cpu.yaml` | `onnx,ppyoloe` | 8 | 40 frames |
| `configs/ppyoloe_s_cuda.yaml` | `cuda,ppyoloe` | 16 | 80 frames |
| `configs/picodet_l_cpu.yaml` | `onnx,picodet` | 8 | 40 frames |
| `configs/picodet_l_cuda.yaml` | `cuda,picodet` | 16 | 80 frames |

Todas generan `.aftrk` y video etiquetado, usan modo `sequential` y guardado parcial cada 2 s de video (para que la prueba lo ejerza). El clip tiene 90 frames, así que el lote máximo con esta regla de muestra es 18.

Ejecutar desde la raíz de `afora_vc`:

```bash
cargo run --release -p afora-cli --no-default-features --features "cuda,yolo11,aftrk,profiling" -- run --config bench/configs/yolo11s_cuda.yaml
```

## Salidas

```
bench/
├── output/<config>/                 # resultados de cada corrida (ignorado por git)
│   ├── clip_5m00_6s.aftrk
│   ├── clip_5m00_6s.mp4             # video etiquetado
│   └── job_report.json
└── profiling/
    ├── history.csv                  # una fila por corrida (versionado)
    └── runs/<AAAAMMDD-HHMMSS>_<config>/   # ignorado por git
        ├── timeline.png
        ├── events.csv               # un proceso por fila
        ├── trace.json               # para Perfetto / chrome://tracing
        └── summary.json
```

`history.csv` empieza con columnas fijas (`fecha, descripcion, git_commit, config, backend, familia, modelo, batch_size, frames_muestra, frames_totales, fps_total`). Después se agrega una columna por proceso medido (tiempo medio por frame en ms). Las columnas se agregan o renombran, nunca se borran. La descripción viene de `profiling.description` o de `--profile-desc`.
