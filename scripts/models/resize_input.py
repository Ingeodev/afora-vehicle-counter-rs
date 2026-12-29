"""Deriva un PP-YOLOE+ ONNX exportado a 640 para otro tamaño de entrada cuadrado.

paddle2onnx deja como constantes todo lo que depende del tamaño: las anclas, los strides y
las formas de los Reshape de la cabeza (H*W por nivel). Este script las recalcula para el
tamaño pedido; el resto del grafo (convoluciones, Resize x2) no depende del tamaño.

uso: python resize_input.py modelo.onnx 512 [576 ...]   -> modelo_s512.onnx, ...
Requiere: onnx, numpy. Al cargarlo valida que, para 640, reproduce las constantes originales.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

STRIDES = (32, 16, 8)  # orden de los niveles en la cabeza exportada
SOURCE = 640


def anchors(size):
    """Puntos (x+0.5, y+0.5) en unidades de celda y su stride, nivel por nivel."""
    pts, strides = [], []
    for s in STRIDES:
        n = size // s
        y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        pts.append(np.stack([x.ravel(), y.ravel()], 1) + 0.5)
        strides.append(np.full((n * n, 1), s))
    return np.concatenate(pts).astype(np.float32), np.concatenate(strides).astype(np.float32)


def level_hw(size):
    return {(SOURCE // s) ** 2: (size // s) ** 2 for s in STRIDES}


def resize(model, size):
    if size % 32:
        raise SystemExit(f"{size}: debe ser múltiplo de 32")
    total_src = sum((SOURCE // s) ** 2 for s in STRIDES)
    hw = level_hw(size) | {total_src: sum(level_hw(size).values())}
    pts, strides = anchors(size)
    touched = {"anchors": 0, "strides": 0, "shapes": 0}
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        attr = node.attribute[0]
        a = numpy_helper.to_array(attr.t)
        if a.shape == (total_src, 2) and a.dtype == np.float32:
            new, key = pts, "anchors"
        elif a.shape == (total_src, 1) and a.dtype == np.float32:
            new, key = strides, "strides"
        elif a.ndim == 1 and 0 < a.size <= 4 and a[0] == -1 and any(v in hw for v in a[1:]):
            new, key = a.copy(), "shapes"
            new[1:] = [hw.get(v, v) for v in a[1:]]
        else:
            continue
        attr.t.CopyFrom(numpy_helper.from_array(new.astype(a.dtype), attr.t.name))
        touched[key] += 1
    # 2 tensores de anclas, 6 formas por nivel (3 niveles x {bbox, clase}) y la final [-1, N, 2].
    if touched != {"anchors": 1, "strides": 1, "shapes": 7}:
        raise SystemExit(f"el grafo no tiene la forma esperada: {touched}")
    for inp in model.graph.input:
        dims = inp.type.tensor_type.shape.dim
        for d in dims:
            if d.dim_value == SOURCE:
                d.dim_value = size
    for out in model.graph.output:
        for d in out.type.tensor_type.shape.dim:
            if d.dim_value == total_src:
                d.dim_value = hw[total_src]
    return model


def self_check(path):
    """Para 640 las anclas calculadas deben ser las del modelo exportado."""
    model = onnx.load(path)
    pts, strides = anchors(SOURCE)
    found = {numpy_helper.to_array(n.attribute[0].t).shape: numpy_helper.to_array(n.attribute[0].t)
             for n in model.graph.node if n.op_type == "Constant"}
    assert np.array_equal(found[pts.shape], pts), "anclas distintas a las del export"
    assert np.array_equal(found[strides.shape], strides), "strides distintos a los del export"


if __name__ == "__main__":
    src = Path(sys.argv[1])
    self_check(src)
    for size in map(int, sys.argv[2:]):
        out = src.with_name(f"{src.stem}_s{size}.onnx")
        model = resize(onnx.load(src), size)
        onnx.checker.check_model(model)
        onnx.save(model, out)
        print(out)
