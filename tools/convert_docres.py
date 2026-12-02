"""Export verified DocRes weights for LightScan's existing ONNX CPU runtime.

Use prepare_docres.ps1 to create an isolated conversion environment. By default
this writes restoration.onnx.gz: FP16 convolution weight storage with FP32
arithmetic and I/O. It does not include MBD, OCR, or a PyTorch runtime package.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "validation" / "docres-sources.json"


def verify_source(path: Path, entry: dict) -> None:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != entry["sha256"].lower() or path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Source size or SHA256 mismatch: {path}")


def build_model(work_dir: Path, manifest: dict):
    import torch

    for name in ("restormer_arch.py", "docres.pkl"):
        verify_source(work_dir / name, manifest["files"][name])
    # Import only the source file whose bytes were verified above.
    spec = importlib.util.spec_from_file_location("lightscan_docres_arch", work_dir / "restormer_arch.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the verified Restormer architecture")
    architecture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(architecture)
    model = architecture.Restormer(
        inp_channels=6, out_channels=3, dim=48, num_blocks=[2, 3, 3, 4],
        num_refinement_blocks=4, heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
        bias=False, LayerNorm_type="WithBias", dual_pixel_task=True,
    )
    checkpoint = torch.load(work_dir / "docres.pkl", map_location="cpu", weights_only=True)
    state = {name.removeprefix("module."): value for name, value in checkpoint["model_state"].items()}
    model.load_state_dict(state, strict=True)
    return model.eval()


def export_fp32(work_dir: Path, manifest: dict) -> Path:
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(0)
    model = build_model(work_dir, manifest)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    output = work_dir / "docres-fp32.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model, torch.rand(1, 6, 64, 64), str(output), opset_version=17,
            input_names=["image_prompt"], output_names=["restored"],
            dynamic_axes={"image_prompt": {2: "height", 3: "width"},
                          "restored": {2: "height", 3: "width"}},
            do_constant_folding=True, dynamo=False,
        )
    exported = onnx.load(output)
    exported.doc_string = (
        "DocRes appearance/deshadowing. Input 1x6xHxW FP32 BGR image+prompt /255, "
        "H/W multiples of 8. Output 1x3xHxW BGR. No MBD."
    )
    helper.set_model_props(exported, {
        "upstream": "https://github.com/ZZZHANG-jx/DocRes",
        "source_commit": manifest["source_commit"],
        "checkpoint_sha256": manifest["files"]["docres.pkl"]["sha256"],
    })
    onnx.checker.check_model(exported)
    onnx.save(exported, output)
    return output


def compress(source: Path, work_dir: Path, mode: str) -> dict:
    model = onnx.load(source)
    initializers, conversions = [], []
    converted = 0
    for tensor in model.graph.initializer:
        array = numpy_helper.to_array(tensor)
        eligible = (tensor.data_type == TensorProto.FLOAT and array.ndim == 4
                    and array.size >= 1024)
        if mode == "int8" and tensor.name.startswith(("patch_embed.", "output.")):
            eligible = False
        if not eligible:
            initializers.append(tensor)
            continue
        if not np.isfinite(array).all() or np.max(np.abs(array)) > 65504:
            raise ValueError(f"Weight cannot be stored safely: {tensor.name}")
        name = tensor.name
        if mode == "fp16":
            initializers.append(numpy_helper.from_array(array.astype(np.float16), name + ".stored_fp16"))
            conversions.append(helper.make_node(
                "Cast", [name + ".stored_fp16"], [name], to=TensorProto.FLOAT,
                name=name + ".restore_fp32",
            ))
        else:
            scales = np.maximum(np.max(np.abs(array), axis=(1, 2, 3)) / 127,
                                np.finfo(np.float32).tiny).astype(np.float32)
            quantized = np.clip(np.rint(array / scales[:, None, None, None]), -127, 127).astype(np.int8)
            initializers.extend([
                numpy_helper.from_array(quantized, name + ".stored_int8"),
                numpy_helper.from_array(scales, name + ".scale"),
                numpy_helper.from_array(np.zeros_like(scales, dtype=np.int8), name + ".zero"),
            ])
            conversions.append(helper.make_node(
                "DequantizeLinear", [name + ".stored_int8", name + ".scale", name + ".zero"],
                [name], axis=0, name=name + ".restore_fp32",
            ))
        converted += 1
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(conversions + nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    properties = {prop.key: prop.value for prop in model.metadata_props}
    properties.update({
        "weight_storage": mode, "arithmetic": "fp32",
        "compression": "storage-only; constants dequantized at session initialization; no speedup claimed",
    })
    helper.set_model_props(model, properties)
    onnx.checker.check_model(model)
    raw = model.SerializeToString()
    unpacked_path = work_dir / f"docres-{mode}-storage.onnx"
    unpacked_path.write_bytes(raw)
    # No timestamp or filename in the gzip header; repeat builds use the same
    # pinned Python 3.12 conversion environment.
    packed = gzip.compress(raw, compresslevel=9, mtime=0)
    output = work_dir / ("restoration.onnx.gz" if mode == "fp16" else "restoration-int8.onnx.gz")
    output.write_bytes(packed)
    return {
        "file": output.name, "weight_storage": mode, "arithmetic": "fp32",
        "converted_initializers": converted,
        "unpacked_bytes": len(raw), "packed_bytes": len(packed),
        "unpacked_sha256": hashlib.sha256(raw).hexdigest(),
        "sha256": hashlib.sha256(packed).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path,
                        help="Separate directory containing verified source/checkpoint; outputs go here")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--skip-export", action="store_true",
                        help="Reuse docres-fp32.onnx in the work directory")
    parser.add_argument("--int8", action="store_true",
                        help="Also create an experimental INT8 weight version; validate quality separately")
    args = parser.parse_args()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    source = work_dir / "docres-fp32.onnx" if args.skip_export else export_fp32(work_dir, manifest)
    results = [compress(source, work_dir, "fp16")]
    if args.int8:
        results.append(compress(source, work_dir, "int8"))
    report = {"source_commit": manifest["source_commit"], "models": results}
    (work_dir / "docres-conversion.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
