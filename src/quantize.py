"""Build one ONNX variant of one model in models/MODEL-VARIANT, and record size and quantized ops.

HF_HUB_OFFLINE=1 .venv/bin/python src/quantize.py MODEL VARIANT
Does not take the model lock: run it through src/run_all.py. A finished folder is not rebuilt.
Quantized variants are made from the fp32 folder, which must exist.
"""

import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEC = ROOT.parent / "dec2026/models"
E5_BASE = "models--intfloat--multilingual-e5-base/snapshots/d128750597153bb5987e10b1c3493a34e5a4502a"
# max_tokens is each model's own max_seq_length; prefix is False where the model was not trained with one.
MODELS = {
    "e5-base": {"source": DEC / E5_BASE, "prefix": True, "max_tokens": 512},
    "e5-supportpilot": {"source": DEC / "e5-supportpilot", "prefix": True, "max_tokens": 512},
    "e5-small": {"source": ROOT / "models/multilingual-e5-small", "prefix": True, "max_tokens": 512},
    "minilm": {"source": ROOT / "models/paraphrase-multilingual-MiniLM-L12-v2",
               "prefix": False, "max_tokens": 128},
}
VARIANTS = ("fp32", "dyn8", "dyn8pc", "mm8", "tab4", "ship")
# Phase 4: at most 3 fixes for e5-base dyn8pc, described in results/phase4_plan.json (written by src/fix.py)
FIXES = {"e5-base": ("skip12", "skip24", "block32")}
# (operator, bits, block size), from dec2026/scripts/export_onnx.py
TABLE, LAYERS = ("Gather", 4, 32), ("MatMul", 8, 128)
QUANT_OPS = ("MatMulInteger", "MatMulNBits", "GatherBlockQuantized", "DynamicQuantizeLinear", "DequantizeLinear")


def folder(model, variant):
    return ROOT / f"models/{model}-{variant}"


def nbits(before, after, step):
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    op, bits, block = step
    q = MatMulNBitsQuantizer(str(before), bits=bits, block_size=block, is_symmetric=True,
                             accuracy_level=4, op_types_to_quantize=(op,))
    q.process()
    q.model.save_model_to_file(str(after))


def worst_layers(variant):
    """Layers to leave at full precision, from the error probe in src/diagnose.py (no retrieval scores)."""
    nodes = [x["node"] for x in json.loads((ROOT / "results/diagnosis.json").read_text())["layers_worst_first"]]
    if variant == "skip12":
        return nodes[:12]
    return sorted(n for n in nodes if n.endswith(("/attention/self/value/MatMul", "/output/dense/MatMul"))
                  and "/attention/output/" not in n)


def build(model, variant, out):
    """Write model.onnx and tokenizer.json into the empty folder out."""
    if variant == "fp32":
        from export import export
        return export(MODELS[model]["source"], out)
    full, target = folder(model, "fp32") / "model.onnx", out / "model.onnx"
    if variant in ("dyn8", "dyn8pc"):
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(full, target, per_channel=variant == "dyn8pc", weight_type=QuantType.QInt8)
    elif variant in ("skip12", "skip24"):  # dyn8pc without the worst layers
        from onnxruntime.quantization import QuantType, quantize_dynamic
        skip = worst_layers(variant)
        assert len(skip) == int(variant[4:])
        quantize_dynamic(full, target, per_channel=True, weight_type=QuantType.QInt8, nodes_to_exclude=skip)
    elif variant == "block32":  # dyn8pc's token table, layers as in mm8 but in blocks of 32
        from onnxruntime.quantization import QuantType, quantize_dynamic
        nbits(full, out / "partly.onnx", ("MatMul", 8, 32))
        quantize_dynamic(out / "partly.onnx", target, ["Gather"], per_channel=True, weight_type=QuantType.QInt8)
        (out / "partly.onnx").unlink()
    elif variant == "mm8":
        nbits(full, target, LAYERS)
    elif variant == "tab4":
        nbits(full, target, TABLE)
    elif variant == "ship":
        nbits(full, out / "partly.onnx", TABLE)
        nbits(out / "partly.onnx", target, LAYERS)
        (out / "partly.onnx").unlink()
    os.link(folder(model, "fp32") / "tokenizer.json", out / "tokenizer.json")


def inspect(path):
    """What the file really contains, whatever the quantizer was asked to do."""
    import onnx

    graph = onnx.load(str(path)).graph
    weights = {w.name: w for w in graph.initializer}
    float_ops, quant_ops, scales = Counter(), Counter(), Counter()
    for n in graph.node:
        if n.op_type in ("MatMul", "Gather"):
            w = weights.get(n.input[1 if n.op_type == "MatMul" else 0])
            if w is not None and w.data_type == onnx.TensorProto.FLOAT:
                float_ops[n.op_type] += 1
            elif w is not None and w.data_type == onnx.TensorProto.INT8:
                quant_ops["Gather (int8 table)"] += 1
        elif n.op_type in QUANT_OPS:
            quant_ops[n.op_type] += 1
    for name, w in weights.items():
        if name.endswith("_scale"):  # quantize_dynamic: length 1 = one scale for the whole weight
            scales["one per weight" if int(onnx.numpy_helper.to_array(w).size) == 1 else "per channel"] += 1
    return {"float_weight_ops": dict(float_ops), "quant_ops": dict(quant_ops), "dynamic_scales": dict(scales)}


def main(model, variant):
    final = folder(model, variant)
    if not (final / "model.onnx").exists():
        tmp = final.with_name(final.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        build(model, variant, tmp)
        tmp.rename(final)  # so a folder with the final name is always complete
    if not (final / "info.json").exists():
        info = {"model_mb": (final / "model.onnx").stat().st_size / 1e6, **inspect(final / "model.onnx")}
        if variant != "fp32":
            before = json.loads((folder(model, "fp32") / "info.json").read_text())["float_weight_ops"]
            info["quantized"] = {op: n - info["float_weight_ops"].get(op, 0) for op, n in before.items()}
            assert any(info["quantized"].values()), "nothing was quantized"
        (final / "info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(model, variant, (final / "info.json").read_text())


if __name__ == "__main__":
    main(*sys.argv[1:3])
