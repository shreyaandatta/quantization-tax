"""Does our `ship` build of e5-supportpilot match the folder SupportPilot shipped?

HF_HUB_OFFLINE=1 .venv/bin/python src/check_ship.py   (takes the model lock)
Same 600 eval texts as Phase 1. Writes results/ship_check.json.
"""

import hashlib
import json

import numpy as np

from evaluate import encode_onnx, load_eval, score, texts
from quantize import DEC, ROOT, folder
from run_all import model_lock

s = load_eval()
paths = {"ours": folder("e5-supportpilot", "ship"), "shipped": DEC / "e5-supportpilot-onnx"}
with model_lock():
    v = {k: encode_onnx(p, texts(s)) for k, p in paths.items()}
c = (v["ours"] * v["shipped"]).sum(1)
files = {}
for k, p in paths.items():
    with (p / "model.onnx").open("rb") as f:
        files[k] = {"bytes": (p / "model.onnx").stat().st_size, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}
out = {"n_texts": len(c), "cosine": {"mean": float(c.mean()), "min": float(c.min())},
       "largest_vector_difference": float(np.abs(v["ours"] - v["shipped"]).max()),
       "files": files, "scores": {k: score(x, s) for k, x in v.items()}}
(ROOT / "results/ship_check.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
