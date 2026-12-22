"""Referencia de PP-YOLOE+ / PicoDet: preprocesamiento de PaddleDetection (cv2 INTER_CUBIC,
keep_ratio false, NormalizeImage) + onnxruntime + NMS multiclase con OpenCV.
Uso: paddle_ref.py <familia> <onnx> <png> <side> <conf> <nms> <salida.json>"""
import json, sys
import cv2, numpy as np, onnxruntime as ort

fam, model, png, side, conf, nms, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), sys.argv[7]
img = cv2.cvtColor(cv2.imread(png, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]
x = cv2.resize(img, (side, side), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
if fam == "picodet":
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
x = x.transpose(2, 0, 1)[None]
sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
feeds = {"image": x}
if fam == "ppyoloe":
    feeds["scale_factor"] = np.array([[side / h, side / w]], np.float32)
boxes, scores = sess.run(None, feeds)
boxes, scores = boxes[0], scores[0]
if fam == "picodet":
    boxes = boxes * np.array([w / side, h / side, w / side, h / side], np.float32)
boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
cls, anc = np.nonzero(scores >= conf)
cand_boxes = boxes[anc]
cand_scores = scores[cls, anc]
xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in cand_boxes]
keep = cv2.dnn.NMSBoxesBatched(xywh, cand_scores.tolist(), cls.tolist(), conf, nms) if len(xywh) else []
dets = [{"class_id": int(cls[i]), "confidence": float(cand_scores[i]), "bbox": [float(v) for v in cand_boxes[i]]} for i in np.array(keep).flatten()]
dets.sort(key=lambda d: -d["confidence"])
json.dump({"family": fam, "input_side": side, "conf_threshold": conf, "nms_iou": nms, "detections": dets}, open(out, "w"), indent=1)
from collections import Counter
print(fam, len(dets), Counter(d["class_id"] for d in dets if d["class_id"] in (1, 2, 3, 5, 7)))
