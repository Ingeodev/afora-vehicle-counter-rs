"""Compara la validación (fase 4) con lo que predicen la superficie y la función de tiempo.

uso: python3 validacion.py datos/validacion.js datos/superficie_modelo.js datos/validacion_resumen.js
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from superficie import leer, terminos  # noqa: E402

ID = re.compile(r"n(\d+)_s(\d+)_k(\d+)(_trt)?")


def predecir(modelo, n, s, k):
    lo = np.array([modelo["rango"][e][0] for e in "nsk"]); hi = np.array([modelo["rango"][e][1] for e in "nsk"])
    x = 2 * (np.array([[n, s, k]], float) - lo) / (hi - lo) - 1
    return float((terminos(x) @ np.array(modelo["coeficientes"]))[0])


def main(val_js, modelo_js, salida):
    val = leer(val_js)["filas"]
    sup = leer(modelo_js)
    medidos = {p["id"]: p for p in sup["puntos"]}
    filas = []
    for rid, f in val.items():
        m = ID.fullmatch(rid)
        if not m or f.get("fallo"):
            continue
        n, s, k = map(int, m.groups()[:3])
        base = f"n{n}_s{s}_k{k}"
        pred = None if m.group(4) else round(predecir(sup["modelo"], n, s, k), 1)
        filas.append({
            "id": rid, "n": n, "s": s, "k": k, "tensorrt": bool(m.group(4)),
            "s_por_hora": f["s_por_hora"], "velocidad": round(3600 / f["s_por_hora"], 1),
            "prediccion_s_por_hora": pred,
            "error_prediccion_pct": None if pred is None else round(100 * (f["s_por_hora"] - pred) / pred, 1),
            "s_por_hora_clip1": medidos.get(base, {}).get("s_por_hora"),
            "degradacion_pct": f.get("degradacion_pct"), "diferencia_pct": f.get("diferencia_pct"),
            "degradacion_clip1_pct": medidos.get(base, {}).get("degradacion_pct"),
            "gpu_pct": f.get("gpu_pct"), "rss_gb": f.get("rss_gb"),
        })
    filas.sort(key=lambda r: r["s_por_hora"])
    Path(salida).write_text("window.DATOS = window.DATOS || {};\nwindow.DATOS[\"validacion_resumen\"] = "
                            + json.dumps(filas, ensure_ascii=False, indent=1) + ";\n")
    for r in filas:
        print(r)


if __name__ == "__main__":
    main(*sys.argv[1:4])
