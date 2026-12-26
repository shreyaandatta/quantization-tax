"""Build and measure every model and variant, then write the statistics. Resumable.

HF_HUB_OFFLINE=1 .venv/bin/python src/run_all.py [--models e5-small ...]
Per variant: results/ranks/MODEL-VARIANT.json (rank of the right passage for every question). A variant
whose ranks exist for the same inputs is skipped. Vectors go to models/vectors (not in git).
Holds the shared model lock for one model at a time and waits while someone else holds it.
Each variant runs in its own process, so memory is returned and one failure does not stop the rest.
"""

import argparse
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["DATASETS_VERBOSITY"] = "error"

import numpy as np

from quantize import MODELS, ROOT, VARIANTS, folder

LOCK = Path.home() / "Claude/Projects/.model-lock"
RANKS = ROOT / "results/ranks"
VECTORS = ROOT / "models/vectors"
LOGS = ROOT / "logs/run_all"
TORCH_SAMPLE = 300


@contextmanager
def model_lock():
    # SIGTERM and SIGHUP must reach the finally below. SIGKILL cannot: then rmdir the lock by hand.
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda *_: sys.exit("stopped by a signal"))
    waited = False
    while True:
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            if not waited:
                print(f"waiting for {LOCK}", flush=True)
            waited = True
            time.sleep(15)
    try:
        yield
    finally:
        LOCK.rmdir()


def load_inputs(prefix):
    """All texts to embed, and the retrieval tasks as index lists into them.

    Belebele: question and candidates in the same language, all 488 passages as candidates.
    Support: all 100 SupportPilot eval passages as candidates, as in Phase 1.
    Only the questions are divided into dev and test.
    """
    import csv

    from data import load_belebele
    from evaluate import load_eval

    q_prefix, p_prefix = ("query: ", "passage: ") if prefix else ("", "")
    splits = json.loads((ROOT / "data/splits.json").read_text())
    texts, tasks = [], []

    def add(items):
        texts.extend(x.strip() for x in items)  # sentence-transformers strips too
        return list(range(len(texts) - len(items), len(texts)))

    def task(dataset, lang, questions, passages, gold, ids, groups):
        dev = set(splits[dataset]["dev"])
        assert set(groups) <= dev | set(splits[dataset]["test"])
        tasks.append({"dataset": dataset, "lang": lang, "q": questions, "p": passages, "gold": gold, "ids": ids,
                      "passage": groups, "split": ["dev" if g in dev else "test" for g in groups]})

    b = load_belebele()
    links = sorted(b["passages"])
    where = {link: i for i, link in enumerate(links)}
    for lang in ("eng_Latn", "hin_Deva", "hin_Latn"):
        p = add([p_prefix + b["passages"][x][lang] for x in links])
        q = add([q_prefix + r[lang] for r in b["questions"]])
        groups = [r["link"] for r in b["questions"]]
        task("belebele", lang, q, p, [where[g] for g in groups],
             [f"{r['link']}#{r['question_number']}" for r in b["questions"]], groups)

    with (ROOT / "data/support_parallel.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert all(r["checked"] == "yes" for r in rows), "unchecked support rows"
    p = add([p_prefix + x.removeprefix("passage: ") for x in load_eval()["passages"]])
    groups = [int(r["passage_id"]) for r in rows]
    for lang in ("english", "devanagari", "hinglish"):
        task("support", lang, add([q_prefix + r[lang] for r in rows]), p, groups, [r["id"] for r in rows], groups)
    return texts, tasks


def fingerprint(texts, tasks):
    return hashlib.sha256(json.dumps([texts, tasks]).encode()).hexdigest()


def worker(model, variant):
    from evaluate import encode_onnx, encode_torch

    spec = MODELS[model]
    texts, tasks = load_inputs(spec["prefix"])
    start = time.time()
    v = encode_onnx(folder(model, variant), texts, spec["max_tokens"])
    seconds = time.time() - start
    assert np.isfinite(v).all(), "vectors contain NaN or infinity"
    VECTORS.mkdir(parents=True, exist_ok=True)
    np.save(VECTORS / f"{model}-{variant}.npy", v)

    out = {"model": model, "variant": variant, "inputs_sha256": fingerprint(texts, tasks),
           "n_texts": len(texts), "encode_seconds": seconds, "tasks": []}
    for t in tasks:
        sims = v[t["q"]] @ v[t["p"]].T
        gold = sims[np.arange(len(sims)), t["gold"]]
        ranks = 1 + (sims > gold[:, None]).sum(1)
        out["tasks"].append({k: t[k] for k in ("dataset", "lang", "ids", "passage", "split")} | {"rank": ranks.tolist()})
    if variant == "fp32":
        pick = sorted(random.Random(42).sample(range(len(texts)), TORCH_SAMPLE))
        c = (encode_torch(spec["source"], [texts[i] for i in pick]) * v[pick]).sum(1)
        out["cosine_vs_pytorch"] = {"mean": float(c.mean()), "min": float(c.min()), "n_texts": len(c)}
    else:
        c = (np.load(VECTORS / f"{model}-fp32.npy") * v).sum(1)
        out["cosine_vs_fp32"] = {"mean": float(c.mean()), "min": float(c.min()), "n_texts": len(c)}
    path = RANKS / f"{model}-{variant}.json"
    path.with_suffix(".tmp").write_text(json.dumps(out) + "\n")
    path.with_suffix(".tmp").rename(path)
    print(f"{model} {variant}: {len(texts)} texts in {seconds:.0f} s")


def step(name, *args):
    """Run one of our scripts in a fresh process, all output to a log. Returns a failure reason or None."""
    log = LOGS / f"{name}.log"
    with log.open("a") as f:
        code = subprocess.run([sys.executable, *map(str, args)], stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        lines = log.read_text().strip().splitlines() or ["no output"]
        return f"exit code {code}: {lines[-1][:300]}"


def main(models):
    import stats

    for d in (RANKS, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    failed, sha = {}, {}
    for prefix in {MODELS[m]["prefix"] for m in models}:
        sha[prefix] = fingerprint(*load_inputs(prefix))

    def done(model, variant):
        path = RANKS / f"{model}-{variant}.json"
        return path.exists() and json.loads(path.read_text())["inputs_sha256"] == sha[MODELS[model]["prefix"]]

    here = Path(__file__).parent
    for model in models:
        todo = [v for v in VARIANTS if not done(model, v)]
        if not todo:
            print(f"{model}: all done, skipped", flush=True)
            continue
        with model_lock():
            for v in todo:
                name, start = f"{model}-{v}", time.time()
                reason = step(name, here / "quantize.py", model, v) or step(name, __file__, "--worker", model, v)
                if reason:
                    failed[name] = reason
                print(f"{name}: {'FAILED ' + reason if reason else 'ok'} ({time.time() - start:.0f} s)", flush=True)
                if reason and v == "fp32":
                    failed.update({f"{model}-{x}": "no fp32 baseline" for x in todo[1:]})
                    break
    return stats.main(failed)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    a.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    a = a.parse_args()
    if a.worker:
        worker(*a.worker)
    else:
        sys.exit(main(a.models))
