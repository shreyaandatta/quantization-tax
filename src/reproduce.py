"""Phase 1 gate: shipped model and fp32 export on the SupportPilot eval questions.

.venv/bin/python src/reproduce.py   (needs models/e5-supportpilot-fp32 from src/export.py)
Models load one at a time. Writes results/reproduce.json; exit code 1 if the gate fails.
"""

import gc
import json
import sys
from pathlib import Path

from evaluate import encode_onnx, encode_torch, load_eval, score, texts

ROOT = Path(__file__).resolve().parent.parent
SOURCE = Path("/Users/shreyaandatta/Claude/Projects/dec2026/models")
EXPECTED, TOLERANCE = {"hinglish": 0.907, "english": 0.935}, 0.005

s = load_eval()
inputs = texts(s)
vectors = {}
for name, encode, folder in (
    ("shipped", encode_onnx, SOURCE / "e5-supportpilot-onnx"),
    ("fp32", encode_onnx, ROOT / "models/e5-supportpilot-fp32"),
    ("pytorch", encode_torch, SOURCE / "e5-supportpilot"),
):
    vectors[name] = encode(folder, inputs)
    gc.collect()

scores = {name: score(v, s) for name, v in vectors.items()}


def cosine(a, b):
    c = (vectors[a] * vectors[b]).sum(1)
    return {"mean": float(c.mean()), "min": float(c.min()), "n_texts": len(c)}


passed = all(abs(scores["shipped"][k]["recall@6"] - v) <= TOLERANCE for k, v in EXPECTED.items())
report = {
    "n_passages": len(s["passages"]),
    "models": scores,
    "cosine_fp32_vs_pytorch": cosine("fp32", "pytorch"),
    "cosine_shipped_vs_fp32": cosine("shipped", "fp32"),
    "recall@1_loss_points_fp32_minus_shipped": {
        k: 100 * (scores["fp32"][k]["recall@1"] - scores["shipped"][k]["recall@1"]) for k in EXPECTED},
    "gate": {"expected_recall@6": EXPECTED, "tolerance": TOLERANCE, "passed": passed},
}
(ROOT / "results/reproduce.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
sys.exit(0 if passed else 1)
