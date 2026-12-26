"""Retrieval scores on the SupportPilot eval questions.

.venv/bin/python src/evaluate.py ONNX_FOLDER
flatten, passage_input and the ranking are copied from dec2026/training/colab_train.py.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "dec2026/training/data.jsonl"
MAX_TOKENS = 512


def passage_input(p):
    return "passage: " + (f"{p['heading']}\n{p['text']}" if p["heading"] else p["text"])


def flatten(records, split):
    s = {"passages": [], "queries": []}
    for r in (r for r in records if r["split"] == split):
        for p in r["passages"]:
            s["queries"] += [(q, lang, len(s["passages"])) for q, lang in p["queries"]]
            s["passages"].append(passage_input(p))
    return s


def load_eval():
    return flatten([json.loads(line) for line in DATA.open()], "eval")


def texts(s):
    """Every input, prefixed: questions first, then passages."""
    return ["query: " + q[0] for q in s["queries"]] + s["passages"]


def score(vectors, s):
    """vectors: one row per texts(s). A passage's rank is over all passages."""
    n = len(s["queries"])
    sims = vectors[:n] @ vectors[n:].T
    gold = [q[2] for q in s["queries"]]
    ranks = 1 + (sims > sims[np.arange(n), gold][:, None]).sum(1)
    out = {}
    for name, lang in (("hinglish", "hi"), ("english", "en")):
        r = ranks[[q[1] == lang for q in s["queries"]]]
        out[name] = {"n": len(r), "recall@1": float((r <= 1).mean()),
                     "recall@6": float((r <= 6).mean()), "mrr": float((1 / r).mean())}
    return out


def encode_onnx(folder, inputs, max_tokens=MAX_TOKENS):
    """One text at a time: int8 scales are per batch, so batching would change the vectors."""
    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = os.cpu_count() or 1
    options.enable_cpu_mem_arena = False
    session = onnxruntime.InferenceSession(
        str(Path(folder) / "model.onnx"), options, providers=["CPUExecutionProvider"])
    vectors = []
    for text in inputs:
        ids = tokenizer.encode(text).ids
        if len(ids) > max_tokens:
            ids = [*ids[: max_tokens - 1], ids[-1]]
        row = np.array([ids], dtype=np.int64)
        vectors.append(session.run(None, {"input_ids": row, "attention_mask": np.ones_like(row)})[0][0])
    return np.stack(vectors)


def encode_torch(folder, inputs):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(folder), device="cpu", local_files_only=True)
    return model.encode(inputs, batch_size=1, normalize_embeddings=True, show_progress_bar=False)


if __name__ == "__main__":
    s = load_eval()
    print(json.dumps(score(encode_onnx(sys.argv[1], texts(s)), s), indent=2))
