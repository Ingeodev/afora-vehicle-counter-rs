#!/usr/bin/env bash
# Descarga PP-YOLOE+ s (COCO, licencia Apache-2.0) y lo exporta a ONNX sin NMS.
# Resultado: assets/models/ppyoloe_plus_s/ppyoloe_plus_crn_s_80e_coco.onnx + infer_cfg.yml
#
# Uso, desde la raíz de afora_vc:   bash scripts/export_ppyoloe_s.sh
# Requiere: uv (pip install uv), git y acceso a github.com y paddledet.bj.bcebos.com.
# Probado con Python 3.11, paddlepaddle 3.0.0, paddle2onnx 2.0.1 y PaddleDetection release/2.8.1.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/assets/models/ppyoloe_plus_s"
WORK="${WORK:-$(mktemp -d /tmp/ppyoloe_export.XXXX)}"
CFG=configs/ppyoloe/ppyoloe_plus_crn_s_80e_coco.yml
WEIGHTS=https://paddledet.bj.bcebos.com/models/ppyoloe_plus_crn_s_80e_coco.pdparams

echo "Trabajando en $WORK"
cd "$WORK"

# 1. Entorno Python aislado (Paddle 3.0 no publica ruedas para Python 3.13)
uv venv -q -p 3.11 venv
export VIRTUAL_ENV="$WORK/venv"
uv pip install -q "paddlepaddle==3.0.0" "paddle2onnx==2.0.1" onnx onnxruntime \
  "setuptools<70" scikit-learn

# 2. PaddleDetection (solo para exportar)
git clone -q --depth 1 -b release/2.8.1 https://github.com/PaddlePaddle/PaddleDetection.git
cd PaddleDetection
uv pip install -q -r requirements.txt

# 3. Modelo de inferencia sin NMS (el NMS lo hace el postprocesador en Rust)
"$VIRTUAL_ENV/bin/python" tools/export_model.py -c "$CFG" \
  -o weights="$WEIGHTS" exclude_nms=True use_gpu=false \
  --output_dir="$WORK/export"

# 4. ONNX
M="$WORK/export/ppyoloe_plus_crn_s_80e_coco"
"$VIRTUAL_ENV/bin/paddle2onnx" --model_dir "$M" \
  --model_filename model.pdmodel --params_filename model.pdiparams \
  --opset_version 11 --save_file "$M/ppyoloe_plus_crn_s_80e_coco.onnx"

# 5. Verificación de entradas y salidas
"$VIRTUAL_ENV/bin/python" - "$M/ppyoloe_plus_crn_s_80e_coco.onnx" <<'EOF'
import sys, numpy as np, onnxruntime as ort
s = ort.InferenceSession(sys.argv[1])
r = s.run(None, {"image": np.zeros((2, 3, 640, 640), "float32"),
                 "scale_factor": np.ones((2, 2), "float32")})
assert r[0].shape == (2, 8400, 4) and r[1].shape == (2, 80, 8400), [x.shape for x in r]
print("OK: entradas", [i.name for i in s.get_inputs()], "salidas", [x.shape for x in r])
EOF

mkdir -p "$DEST"
cp "$M/ppyoloe_plus_crn_s_80e_coco.onnx" "$M/infer_cfg.yml" "$DEST/"
echo "Listo: $DEST"
