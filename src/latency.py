"""Median time to embed one question. A separate step: close other apps and plug in the Mac first.

HF_HUB_OFFLINE=1 .venv/bin/python src/latency.py           (--list: only show what would be timed)
Covers every variant and the Phase 4 fixes. Needs the folders built by src/run_all.py and src/fix.py. Writes results/latency.json. Times tokenizing and the model
for 50 test support questions in each of 3 forms, 3 rounds, after a warm-up. One session at a time.
"""

import csv
import json
import os
import random
import statistics
import sys
import time

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

from quantize import FIXES, MODELS, ROOT, VARIANTS, folder
from run_all import model_lock

LANGS, ROUNDS, PER_LANG = ("english", "devanagari", "hinglish"), 3, 50


def measure(model, variant, rows):
    path = folder(model, variant)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    options = onnxruntime.SessionOptions()  # same settings as evaluate.encode_onnx
    options.intra_op_num_threads = os.cpu_count() or 1
    options.enable_cpu_mem_arena = False
    session = onnxruntime.InferenceSession(str(path / "model.onnx"), options, providers=["CPUExecutionProvider"])
    prefix = "query: " if MODELS[model]["prefix"] else ""
    items = [(lang, prefix + r[lang]) for r in rows for lang in LANGS]

    def embed(text):
        ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
        session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})

    for _, text in items[:30]:
        embed(text)
    times = {lang: [] for lang in LANGS}
    for _ in range(ROUNDS):
        for lang, text in items:
            start = time.perf_counter()
            embed(text)
            times[lang].append(1000 * (time.perf_counter() - start))
    everything = sorted(t for x in times.values() for t in x)
    return {"n": len(everything), "median_ms": statistics.median(everything),
            "p90_ms": everything[int(0.9 * len(everything))],
            **{f"median_ms_{lang}": statistics.median(x) for lang, x in times.items()}}


if __name__ == "__main__":
    plan = {m: (*VARIANTS, *FIXES.get(m, ())) for m in MODELS}
    if "--list" in sys.argv:
        for m, variants in plan.items():
            print(m, {v: "ready" if (folder(m, v) / "model.onnx").exists() else "NOT BUILT" for v in variants})
        sys.exit()
    test = set(json.loads((ROOT / "data/splits.json").read_text())["support"]["test"])
    with (ROOT / "data/support_parallel.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["passage_id"]) in test]
    rows = random.Random(42).sample(rows, PER_LANG)
    out = {}
    for m in MODELS:
        with model_lock():
            for v in plan[m]:
                if not (folder(m, v) / "model.onnx").exists():
                    print(f"{m} {v}: not built, skipped")
                    continue
                out.setdefault(m, {})[v] = measure(m, v, rows)
                print(f"{m} {v}: {out[m][v]['median_ms']:.1f} ms", flush=True)
    (ROOT / "results/latency.json").write_text(json.dumps(out, indent=1) + "\n")
