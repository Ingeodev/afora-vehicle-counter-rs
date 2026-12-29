#!/usr/bin/env python3
"""Deriva un modelo ONNX que recibe la imagen en u8 NHWC y la normaliza dentro del grafo.

Con CUDA, el lote de 16x3x640x640 en f32 pesa 78 MB por lote al copiarlo a la GPU; en u8 son
20 MB. La normalización usa una tabla (Gather) calculada como `PreprocessSpec::lut` en Rust,
`(v / 255 - mean) / std` en f32, así que el tensor f32 que ve el modelo es idéntico bit a bit
al que armaba el preprocesado en CPU. afora_vc detecta la entrada u8 y empaqueta u8 NHWC.

Uso:
    scripts/models/u8_input.py ENTRADA.onnx SALIDA.onnx [--mean R G B] [--std R G B]

mean/std por defecto (0 y 1) son los de PP-YOLOE+ y YOLO; PicoDet usa
--mean 0.485 0.456 0.406 --std 0.229 0.224 0.225. Requiere `pip install onnx numpy`;
con onnxruntime instalado además comprueba que las salidas coinciden con el original.
"""
import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def lut(mean, std):
    v = np.arange(256, dtype=np.float32)
    return np.concatenate(
        [(v / np.float32(255.0) - np.float32(m)) / np.float32(s) for m, s in zip(mean, std)]
    ).astype(np.float32)


def convert(model, mean, std):
    graph = model.graph
    image = next(i for i in graph.input if len(i.type.tensor_type.shape.dim) == 4)
    n, c, h, w = image.type.tensor_type.shape.dim
    assert c.dim_value == 3, "se esperaba una entrada NCHW de 3 canales"
    name = image.name
    nchw = name + "_nchw"
    for node in graph.node:
        node.input[:] = [nchw if x == name else x for x in node.input]

    graph.initializer.extend([
        numpy_helper.from_array(lut(mean, std), name + "_lut"),
        numpy_helper.from_array(np.array([0, 256, 512], dtype=np.int32), name + "_lut_offset"),
    ])
    prelude = [
        helper.make_node("Cast", [name], [name + "_i32"], to=TensorProto.INT32),
        helper.make_node("Add", [name + "_i32", name + "_lut_offset"], [name + "_idx"]),
        helper.make_node("Gather", [name + "_lut", name + "_idx"], [name + "_nhwc"], axis=0),
        helper.make_node("Transpose", [name + "_nhwc"], [nchw], perm=[0, 3, 1, 2]),
    ]
    nodes = prelude + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)

    image.type.tensor_type.elem_type = TensorProto.UINT8
    shape = onnx.TensorShapeProto()
    for d in (n, h, w):
        shape.dim.add().CopyFrom(d)
    shape.dim.add().dim_value = 3
    image.type.tensor_type.shape.CopyFrom(shape)
    return name


def check(original, derived, name, mean, std):
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime no está instalado: no comparo salidas")
        return
    a = ort.InferenceSession(original, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(derived, providers=["CPUExecutionProvider"])
    side = next(i for i in a.get_inputs() if i.name == name).shape[2]
    rng = np.random.default_rng(0)
    u8 = rng.integers(0, 256, size=(2, side, side, 3), dtype=np.uint8)
    table = lut(mean, std).reshape(3, 256)
    f32 = np.stack([table[ch][u8[..., ch]] for ch in range(3)], axis=1)
    extra = {i.name: np.ones([2] + i.shape[1:], dtype=np.float32) for i in a.get_inputs() if i.name != name}
    for x, y in zip(a.run(None, {name: f32, **extra}), b.run(None, {name: u8, **extra})):
        assert np.array_equal(x, y), "las salidas difieren del modelo original"
    print("salidas idénticas al modelo original con entrada f32")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--mean", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    p.add_argument("--std", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    args = p.parse_args()
    model = onnx.load(args.input)
    name = convert(model, args.mean, args.std)
    onnx.checker.check_model(model)
    onnx.save(model, args.output)
    print(f"{args.output}: entrada '{name}' en u8 NHWC")
    check(args.input, args.output, name, args.mean, args.std)


if __name__ == "__main__":
    main()
