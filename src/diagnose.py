"""Where does dyn8pc lose precision on e5-base? Runs only the fp32 model; no retrieval score is computed.

HF_HUB_OFFLINE=1 .venv/bin/python src/diagnose.py      -> results/diagnosis.json
For 40 Belebele dev questions per language, takes the real input A of every MatMul and compares A x W with:
  weights: A x (dyn8pc int8 W)             activation: (A, one uint8 scale per input, as dyn8pc) x W
  activation_per_row: (A, one int8 scale per token, close to what MatMulNBits accuracy_level 4 does) x W
Error = |difference| / |A x W| (Frobenius), median over questions. Also the error of the token table rows used.
"""

import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np

from quantize import ROOT, folder
from run_all import load_inputs, model_lock

MODEL, PER_LANG, SEED = "e5-base", 40, 42


def rel(diff, ref):
    return float(np.linalg.norm(diff) / np.linalg.norm(ref))


def per_tensor(a):  # DynamicQuantizeLinear: uint8, range includes zero
    low, high = min(a.min(), 0), max(a.max(), 0)
    s = (high - low) / 255
    z = np.clip(np.rint(-low / s), 0, 255)
    return (np.clip(np.rint(a / s) + z, 0, 255) - z) * s


def per_row(a):
    s = np.abs(a).max(-1, keepdims=True) / 127
    return np.rint(a / s) * s


def table4(rows, block=32):  # symmetric 4 bits, one scale per block, as tab4
    b = rows.reshape(len(rows), -1, block)
    peak = np.take_along_axis(b, np.abs(b).argmax(-1)[..., None], -1)
    s = np.where(peak == 0, 1, peak / -8)
    return (np.clip(np.rint(b / s), -8, 7) * s).reshape(rows.shape)


def main():
    import onnx
    import onnxruntime
    from onnx.numpy_helper import to_array
    from tokenizers import Tokenizer

    texts, tasks = load_inputs(True)
    sample = {}
    for t in tasks:
        if t["dataset"] == "belebele":
            dev = [i for i, s in enumerate(t["split"]) if s == "dev"]
            sample[t["lang"]] = [texts[t["q"][i]] for i in sorted(random.Random(SEED).sample(dev, PER_LANG))]

    q = {w.name: w for w in onnx.load(str(folder(MODEL, "dyn8pc") / "model.onnx")).graph.initializer}
    model = onnx.load(str(folder(MODEL, "fp32") / "model.onnx"))
    init = {w.name: w for w in model.graph.initializer}

    def int8(name):  # the tables are uint8 with a zero point, the layers int8 without
        zero = to_array(q[name + "_zero_point"]).astype(np.float32)
        return (to_array(q[name + "_quantized"]).astype(np.float32) - zero) * to_array(q[name + "_scale"])

    nodes = [(n.name, n.input[0], n.input[1]) for n in model.graph.node
             if n.op_type == "MatMul" and n.input[1] in init]
    table = max((n.input[0] for n in model.graph.node if n.op_type == "Gather" and n.input[0] in init),
                key=lambda x: init[x].dims[0])
    w32 = {w: to_array(init[w]).copy() for _, _, w in nodes}
    w8 = {w: int8(w) for w in w32}
    t32, t8 = to_array(init[table]).copy(), int8(table)
    inputs = sorted({a for _, a, _ in nodes})
    model.graph.output.extend(onnx.helper.make_tensor_value_info(a, onnx.TensorProto.FLOAT, None) for a in inputs)
    tokenizer = Tokenizer.from_file(str(folder(MODEL, "fp32") / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    errors = {lang: {n: [] for n, _, _ in nodes} for lang in sample}
    rows = {lang: {"uint8_one_scale": [], "tab4": []} for lang in sample}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "probe.onnx"
        onnx.save(model, str(path))
        del model, init, q
        options = onnxruntime.SessionOptions()
        options.enable_cpu_mem_arena = False
        session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for lang, items in sample.items():
            for text in items:
                ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
                got = dict(zip(inputs, session.run(inputs, {"input_ids": ids, "attention_mask": np.ones_like(ids)})))
                r = t32[ids[0]]
                rows[lang]["uint8_one_scale"].append(rel(t8[ids[0]] - r, r))
                rows[lang]["tab4"].append(rel(table4(r) - r, r))
                for name, a, w in nodes:
                    x = got[a][0]
                    y = x @ w32[w]
                    errors[lang][name].append((rel(x @ w8[w] - y, y), rel(per_tensor(x) @ w32[w] - y, y),
                                               rel(per_row(x) @ w32[w] - y, y), rel(per_tensor(x) @ w8[w] - y, y)))
    keys = ("weights", "activation", "activation_per_row", "both")
    layers = [{"node": n, **{lang: dict(zip(keys, map(float, np.median(errors[lang][n], 0)))) for lang in sample}}
              for n, _, _ in nodes]
    layers.sort(key=lambda x: -x["hin_Latn"]["both"])
    out = {"model": MODEL, "questions_per_language": PER_LANG, "split": "belebele dev", "seed": SEED,
           "token_table_error": {lang: {k: float(np.median(v)) for k, v in x.items()} for lang, x in rows.items()},
           "median_over_layers": {lang: {k: float(np.median([x[lang][k] for x in layers])) for k in keys}
                                  for lang in sample},
           "layers_worst_first": layers}
    (ROOT / "results/diagnosis.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("token_table_error", "median_over_layers")}, indent=1))
    print("worst layers:", [x["node"] for x in layers[:12]])


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    with model_lock():
        main()
