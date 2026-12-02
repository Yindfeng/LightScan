"""Prepare smaller ONNX weights without changing the float32 inference graph.

Run in a separate build environment with numpy and onnx installed. The desktop
application does not need onnx. Originals are never overwritten. Numerical
validation on representative documents is required before shipping a model.
"""
from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def compress(source: Path, destination: Path, *, half_weights: bool) -> dict:
    original = source.read_bytes()
    model = onnx.load_model_from_string(original)
    converted = 0
    if half_weights:
        # Only large learned Conv/Gemm/MatMul kernels are changed. Keep biases,
        # normalization parameters, geometry constants and every activation in
        # float32. Constant casts are folded by the CPU runtime on first load.
        weights = {node.input[1] for node in model.graph.node
                   if node.op_type in {"Conv", "Gemm", "MatMul"} and len(node.input) > 1}
        inputs = {value.name for value in model.graph.input}
        names = inputs | {value.name for value in model.graph.initializer}
        names |= {name for node in model.graph.node for name in node.output}
        initializers, casts = [], []
        for initializer in model.graph.initializer:
            if (initializer.data_type != TensorProto.FLOAT
                    or initializer.name not in weights or initializer.name in inputs):
                initializers.append(initializer)
                continue
            array = numpy_helper.to_array(initializer)
            if array.size < 1024 or not np.isfinite(array).all() or np.max(np.abs(array)) > 65504:
                initializers.append(initializer)
                continue
            stored = initializer.name + "__stored_fp16"
            if stored in names:
                raise ValueError(f"Tensor name already exists: {stored}")
            names.add(stored)
            initializers.append(numpy_helper.from_array(array.astype(np.float16), stored))
            casts.append(helper.make_node("Cast", [stored], [initializer.name], to=TensorProto.FLOAT))
            converted += array.size
        del model.graph.initializer[:]
        model.graph.initializer.extend(initializers)
        nodes = list(model.graph.node)
        del model.graph.node[:]
        model.graph.node.extend(casts + nodes)
        prop = model.metadata_props.add()
        prop.key, prop.value = "lightscan_weight_storage", "large kernels fp16; computation fp32"
        onnx.checker.check_model(model)
    payload = model.SerializeToString() if half_weights else original
    packed = gzip.compress(payload, compresslevel=9, mtime=0)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / (source.name + ".gz")
    if output.resolve() == source.resolve():
        raise ValueError("Refusing to overwrite the original model")
    output.write_bytes(packed)
    return {
        "source": source.name,
        "file": output.name,
        "storage": "fp16 kernels + float32 computation + gzip" if half_weights else "lossless gzip",
        "source_sha256": sha256(original).hexdigest(),
        "unpacked_sha256": sha256(payload).hexdigest(),
        "sha256": sha256(packed).hexdigest(),
        "source_bytes": len(original),
        "unpacked_bytes": len(payload),
        "packed_bytes": len(packed),
        "fp16_parameters": converted,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original ONNX model")
    parser.add_argument("destination", type=Path, help="Separate output directory")
    parser.add_argument("--half-weights", action="store_true", help="Lossy kernel storage; validate before using")
    args = parser.parse_args()
    result = compress(args.source, args.destination, half_weights=args.half_weights)
    (args.destination / (args.source.stem + ".compression.json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
