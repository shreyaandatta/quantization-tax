"""Turn results/ranks/*.json into results/metrics.json, tax.json and sizes.json. Loads no model.

.venv/bin/python src/stats.py
loss = fp32 score minus variant score; tax = loss of the Hindi form minus loss of English, on the same
questions. All in points (0 to 100). 95% percentile bootstrap over passages, 10,000 draws, seed 42.
tax.json has "dev" and "test" apart: choose on dev, report test. Its "phase4_trigger" is the rule in
BUILD.md section 4: recall@1 on Belebele dev, Bonferroni over 40 cells. The other intervals are uncorrected.
"""

import json
import sys
from functools import lru_cache

import numpy as np

from quantize import MODELS, ROOT, VARIANTS, folder

DRAWS, SEED = 10_000, 42
GATE_CELLS, GATE_DRAWS = 40, 100_000  # fixed at 40 even if a cell is missing
HINDI = {"belebele": ("eng_Latn", ("hin_Deva", "hin_Latn")), "support": ("english", ("devanagari", "hinglish"))}
METRICS = {"recall@1": lambda r: r <= 1, "recall@6": lambda r: r <= 6, "mrr": lambda r: 1 / r}


@lru_cache
def draw(n, draws):
    """How often each of n passages is drawn, in every draw. Same seed, so the same draws in every cell."""
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)


def interval(diff, passages, draws=DRAWS, alpha=0.05):
    """Mean of diff (one row per question) in points, with its interval. Passages are drawn, not questions."""
    names, group = np.unique(passages, return_inverse=True)
    sums = np.bincount(group, weights=diff)
    counts = np.bincount(group)
    times = draw(len(names), draws)
    means = 100 * (times @ sums) / (times @ counts)
    low, high = np.percentile(means, [50 * alpha, 100 - 50 * alpha])
    return {"points": float(100 * diff.mean()), "low": float(low), "high": float(high)}


def main(failed=None):
    failed = failed or {}
    runs, missing, sizes = {}, {}, {}
    for m in MODELS:
        for v in VARIANTS:
            path = ROOT / f"results/ranks/{m}-{v}.json"
            info = folder(m, v) / "info.json"
            if info.exists():
                sizes.setdefault(m, {})[v] = json.loads(info.read_text())
            if f"{m}-{v}" in failed or not path.exists():
                missing[f"{m}-{v}"] = failed.get(f"{m}-{v}", "not run yet")
            else:
                runs[m, v] = json.loads(path.read_text())
    for m in {m for m, _ in runs}:  # a variant measured on other inputs than fp32 is not comparable
        for v in VARIANTS:
            if (m, v) in runs and runs[m, v]["inputs_sha256"] != runs.get((m, "fp32"), {}).get("inputs_sha256"):
                missing[f"{m}-{v}"] = "inputs differ from fp32: rerun"
    runs = {k: r for k, r in runs.items() if "-".join(k) not in missing}

    ranks = {}  # (model, variant, dataset, split, lang) -> ranks, passages
    for (m, v), run in runs.items():
        for t in run["tasks"]:
            for split in ("dev", "test"):
                keep = np.array(t["split"]) == split
                ranks[m, v, t["dataset"], split, t["lang"]] = (
                    np.array(t["rank"])[keep], np.array(t["passage"])[keep], np.array(t["ids"])[keep])

    metrics = {"missing": missing, "fp32_vs_pytorch": {}, "cosine_vs_fp32": {}, "scores": {}}
    for (m, v), run in runs.items():
        if v == "fp32":
            c = run["cosine_vs_pytorch"]
            metrics["fp32_vs_pytorch"][m] = {**c, "passed": c["mean"] > 0.999}
        else:
            metrics["cosine_vs_fp32"].setdefault(m, {})[v] = run["cosine_vs_fp32"]
    for (m, v, d, split, lang), (r, p, _) in ranks.items():
        node = metrics["scores"].setdefault(split, {}).setdefault(d, {}).setdefault(m, {}).setdefault(v, {})
        node[lang] = {"n": len(r), "n_passages": len(set(p.tolist())),
                      **{k: float(f(r).mean()) for k, f in METRICS.items()}}

    tax = {"unit": "points", "draws": DRAWS, "seed": SEED, "dev": {}, "test": {}}
    gate = []
    count = {s: {k: [0, 0, 0] for k in METRICS} for s in ("dev", "test")}
    for (m, v, d, split, lang), (r, p, ids) in ranks.items():
        english, hindi = HINDI[d]
        if v == "fp32" or lang not in hindi:
            continue
        en, _, en_ids = ranks[m, v, d, split, english]
        en32, hi32 = ranks[m, "fp32", d, split, english][0], ranks[m, "fp32", d, split, lang][0]
        assert (ids == en_ids).all()
        cell = {"n": len(r), "n_passages": len(set(p.tolist()))}
        for k, f in METRICS.items():
            hi_loss = f(hi32).astype(float) - f(r)
            en_loss = f(en32).astype(float) - f(en)
            t = interval(hi_loss - en_loss, p)
            cell[k] = {"tax": t, "loss_hindi": interval(hi_loss, p), "loss_english": interval(en_loss, p)}
            if (d, split, k) == ("belebele", "dev", "recall@1"):
                corrected = interval(hi_loss - en_loss, p, GATE_DRAWS, 0.05 / GATE_CELLS)
                gate.append({"model": m, "variant": v, "lang": lang, **corrected, "passes": corrected["low"] > 0})
            c = count[split][k]
            c[0] += 1
            c[1] += t["low"] > 0
            c[2] += t["high"] < 0
        tax[split].setdefault(d, {}).setdefault(m, {}).setdefault(v, {})[lang] = cell
    passing = sorted((g for g in gate if g["passes"]), key=lambda g: -g["low"])
    tax["phase4_trigger"] = {
        "rule": "BUILD.md section 4: recall@1 tax above zero on Belebele dev, corrected interval",
        "confidence_percent": 100 * (1 - 0.05 / GATE_CELLS), "draws": GATE_DRAWS, "seed": SEED,
        "cells_expected": GATE_CELLS, "cells_present": len(gate), "triggered": bool(passing),
        "cell_to_fix": passing[0] if passing else None, "cells": gate}
    tax["intervals_excluding_zero_uncorrected"] = {
        s: {k: {"tested": a, "tax_above_zero": b, "tax_below_zero": c} for k, (a, b, c) in x.items()}
        for s, x in count.items()}

    for name, x in (("metrics", metrics), ("tax", tax), ("sizes", sizes)):
        (ROOT / f"results/{name}.json").write_text(json.dumps(x, indent=1) + "\n")

    print("test, tax in recall@1 points [95% interval]; * = excludes zero")
    print(f"{'model':16}{'variant':8}{'MB':>6}  " + "".join(f"{x:24}" for x in (
        "belebele Devanagari", "belebele Roman", "support Devanagari", "support Hinglish")))
    for m, v in runs:
        if v == "fp32":
            continue
        cells = []
        for d, (_, hindi) in HINDI.items():
            for lang in hindi:
                t = tax["test"][d][m][v][lang]["recall@1"]["tax"]
                star = "*" if t["low"] > 0 or t["high"] < 0 else ""
                cells.append(f"{t['points']:+.1f} [{t['low']:+.1f}, {t['high']:+.1f}]{star}")
        print(f"{m:16}{v:8}{sizes[m][v]['model_mb']:6.0f}  " + "".join(f"{c:24}" for c in cells))
    print("uncorrected intervals excluding zero:", json.dumps(tax["intervals_excluding_zero_uncorrected"]))
    print(f"phase 4 triggered: {bool(passing)}; {len(passing)} of {len(gate)} cells pass")
    for g in passing:
        print(f"  {g['model']} {g['variant']} {g['lang']}: {g['points']:+.2f} [{g['low']:+.2f}, {g['high']:+.2f}]")
    print("fp32 vs PyTorch:", {m: (round(c["mean"], 6), c["passed"]) for m, c in metrics["fp32_vs_pytorch"].items()})
    print(f"present {len(runs)}/{len(MODELS) * len(VARIANTS)}; missing: {missing or 'none'}")
    return int(bool(missing) or not all(c["passed"] for c in metrics["fp32_vs_pytorch"].values()))


if __name__ == "__main__":
    sys.exit(main())
