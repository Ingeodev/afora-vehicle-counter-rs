"""Función de tiempo, superficie de degradación y mínimo global de la fase 3.

uso: python3 superficie.py docs/informes/datos/superficie.js docs/informes/datos/superficie_modelo.js

Lee las filas que escribió barrido.py (ids "n{videos}_s{tamaño}_k{salto}") y:
- ajusta T(n, s, k) = polinomio de grado 2 con interacciones (mínimos cuadrados) y mide su
  error con validación cruzada dejando uno fuera;
- busca el mínimo de tiempo en TODO el dominio medido para cada tolerancia de degradación:
  el dominio es discreto y se recorre entero, así que el mínimo es global;
- marca la frontera de Pareto (ninguna otra combinación es a la vez más rápida y menos degradada).
"""
import json
import re
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

TOLERANCIAS = (1, 3, 5, 10)
ID = re.compile(r"n(\d+)_s(\d+)_k(\d+)")


def leer(js):
    text = Path(js).read_text()
    return json.loads(text[text.index("= {") + 2: text.rindex(";")])


def terminos(x):
    """1, lineales, cuadrados e interacciones de las variables normalizadas."""
    cols = [np.ones(len(x))] + [x[:, i] for i in range(x.shape[1])]
    cols += [x[:, i] * x[:, j] for i, j in combinations_with_replacement(range(x.shape[1]), 2)]
    return np.column_stack(cols)


def ajustar(x, y):
    lo, hi = x.min(0), x.max(0)
    norm = lambda v: 2 * (v - lo) / (hi - lo) - 1
    coef, *_ = np.linalg.lstsq(terminos(norm(x)), y, rcond=None)
    pred = terminos(norm(x)) @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    loo = []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        c, *_ = np.linalg.lstsq(terminos(norm(x[m])), y[m], rcond=None)
        loo.append(abs((terminos(norm(x[i:i + 1])) @ c)[0] - y[i]) / y[i])
    return coef, lo, hi, float(r2), float(np.mean(loo) * 100), float(np.max(loo) * 100)


def pareto(puntos):
    frente = []
    for p in sorted(puntos, key=lambda p: (p["s_por_hora"], p["degradacion_pct"])):
        if not frente or p["degradacion_pct"] < frente[-1]["degradacion_pct"]:
            frente.append(p)
    return [p["id"] for p in frente]


def main(entrada, salida):
    datos = leer(entrada)
    puntos = []
    for rid, f in datos["filas"].items():
        m = ID.fullmatch(rid)
        if m and not f.get("fallo") and "degradacion_pct" in f:
            n, s, k = map(int, m.groups())
            puntos.append({"id": rid, "n": n, "s": s, "k": k, "s_por_hora": f["s_por_hora"],
                           "degradacion_pct": f["degradacion_pct"], "diferencia_pct": f["diferencia_pct"]})
    x = np.array([[p["n"], p["s"], p["k"]] for p in puntos], float)
    y = np.array([p["s_por_hora"] for p in puntos])
    # Con datos parciales (barrido en curso) puede faltar algún nivel: entonces no hay ajuste.
    completo = all(len(set(x[:, i])) >= 3 for i in range(3)) and len(y) >= 2 * terminos(x).shape[1]
    modelo = None
    if completo:
        coef, lo, hi, r2, loo_medio, loo_max = ajustar(x, y)
        norm = 2 * (x - lo) / (hi - lo) - 1
        for p, v in zip(puntos, terminos(norm) @ coef):
            p["modelo"] = round(float(v), 1)
        nombres = ["1", "n", "s", "k"] + [f"{a}·{b}" for a, b in combinations_with_replacement("nsk", 2)]
        modelo = {"terminos": nombres, "coeficientes": [round(float(c), 3) for c in coef],
                  "rango": {"n": [lo[0], hi[0]], "s": [lo[1], hi[1]], "k": [lo[2], hi[2]]},
                  "r2": round(r2, 4), "error_loo_medio_pct": round(loo_medio, 2), "error_loo_max_pct": round(loo_max, 2)}
    optimos = {}
    for tol in TOLERANCIAS:
        ok = [p for p in puntos if p["degradacion_pct"] <= tol]
        if ok:
            optimos[str(tol)] = min(ok, key=lambda p: (p["s_por_hora"], p["degradacion_pct"]))["id"]
    salida_datos = {"puntos": puntos, "modelo": modelo, "optimos": optimos, "pareto": pareto(puntos),
                    "minimo_sin_restriccion": min(puntos, key=lambda p: p["s_por_hora"])["id"]}
    Path(salida).write_text("window.DATOS = window.DATOS || {};\nwindow.DATOS[\"superficie_modelo\"] = "
                            + json.dumps(salida_datos, ensure_ascii=False, indent=1) + ";\n")
    print(json.dumps({k: v for k, v in salida_datos.items() if k != "puntos"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    # Autocomprobación: el ajuste recupera exactamente un polinomio de grado 2.
    g = np.array([[n, s, k] for n in (2, 3, 4) for s in (448, 576, 704) for k in (1, 2, 3)], float)
    verdad = 100 + 5 * g[:, 0] + 0.1 * g[:, 1] - 3 * g[:, 2] + 0.01 * g[:, 0] * g[:, 1]
    assert ajustar(g, verdad)[3] > 0.9999
    assert pareto([{"id": "a", "s_por_hora": 1, "degradacion_pct": 5}, {"id": "b", "s_por_hora": 2, "degradacion_pct": 1},
                   {"id": "c", "s_por_hora": 3, "degradacion_pct": 3}]) == ["a", "b"]
    main(sys.argv[1], sys.argv[2])
