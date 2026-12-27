"""Phase 4: build and measure the named fixes, choose on Belebele dev, then report test once.

HF_HUB_OFFLINE=1 .venv/bin/python src/fix.py plan      -> results/phase4_plan.json (before any measurement)
HF_HUB_OFFLINE=1 .venv/bin/python src/fix.py measure   -> results/ranks/e5-base-FIX.json (prints no scores)
.venv/bin/python src/fix.py choose                     -> results/phase4_choice.json (dev only)
.venv/bin/python src/fix.py test                       -> results/phase4_test.json, results/phase4_table.csv
.venv/bin/python src/fix.py table                      -> only the table again, e.g. after src/latency.py
The rule is in BUILD.md section 4, "Phase 4 rule". The JSON results are never overwritten.
"""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from quantize import FIXES, ROOT, folder, worst_layers
from stats import HINDI, METRICS, interval

MODEL, VARIANT, LANG = "e5-base", "dyn8pc", "hin_Latn"
NAMES = FIXES[MODEL]
RESULTS = ROOT / "results"
RANKS = RESULTS / "ranks"


def save(name, data):
    path = RESULTS / f"phase4_{name}.json"
    if path.exists():
        sys.exit(f"{path} exists, not overwritten")
    path.write_text(json.dumps({"written": datetime.now().astimezone().isoformat(), **data}, indent=1) + "\n")


def load(name):
    return json.loads((RESULTS / f"phase4_{name}.json").read_text())


def plan():
    assert not any((RANKS / f"{MODEL}-{v}.json").exists() for v in NAMES), "a fix was already measured"
    cell = json.loads((RESULTS / "tax.json").read_text())["phase4_trigger"]["cell_to_fix"]
    assert (cell["model"], cell["variant"], cell["lang"]) == (MODEL, VARIANT, LANG)
    save("plan", {
        "cell_to_fix": cell,
        "reason": "mm8 and tab4 do not contain the damage. results/diagnosis.json: the uint8 token table has a smaller "
                  "error than tab4's; the largest error is the single 8-bit scale per layer input. So the fixes "
                  "change the layers and keep the table.",
        "fixes": {
            "skip12": {"what": "dyn8pc, the 12 layers with the largest error (Roman Hindi, diagnosis.json) left fp32",
                       "nodes": worst_layers("skip12")},
            "skip24": {"what": "dyn8pc, every attention value and feed-forward output layer left fp32 "
                               "(the two layer types with the largest mean error)", "nodes": worst_layers("skip24")},
            "block32": {"what": "dyn8pc's token table; layers MatMulNBits 8-bit in blocks of 32 (mm8 uses 128)"}},
        "rule": "BUILD.md section 4, Phase 4 rule"})
    print("plan written:", ", ".join(NAMES))


def measure():
    from run_all import LOGS, model_lock, step

    load("plan")
    LOGS.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent
    with model_lock():
        for v in NAMES:
            if (RANKS / f"{MODEL}-{v}.json").exists():
                print(v, "already measured")
                continue
            name = f"{MODEL}-{v}"
            reason = step(name, here / "quantize.py", MODEL, v) or step(name, here / "run_all.py", "--worker", MODEL, v)
            print(f"{name}: {'FAILED ' + reason if reason else 'ok'}", flush=True)


def runs(names, split):
    """(variant, dataset, lang) -> ranks and passages, for one split only."""
    out, sha = {}, set()
    for v in names:
        run = json.loads((RANKS / f"{MODEL}-{v}.json").read_text())
        sha.add(run["inputs_sha256"])
        for t in run["tasks"]:
            keep = np.array(t["split"]) == split
            out[v, t["dataset"], t["lang"]] = np.array(t["rank"])[keep], np.array(t["passage"])[keep]
    assert len(sha) == 1, "inputs differ"
    return out


def cells(r, v):
    """Score, loss and tax against fp32 for every dataset and language."""
    out = {}
    for d, (english, hindi) in HINDI.items():
        for lang in (english, *hindi):
            node = out.setdefault(d, {})[lang] = {}
            for k, f in METRICS.items():
                p = r[v, d, lang][1]
                loss = f(r["fp32", d, lang][0]).astype(float) - f(r[v, d, lang][0])
                node[k] = {"score": float(100 * f(r[v, d, lang][0]).mean()), "loss": interval(loss, p)}
                if lang != english:
                    en = f(r["fp32", d, english][0]).astype(float) - f(r[v, d, english][0])
                    node[k]["tax"] = interval(loss - en, p)
    return out


def size(v):
    return json.loads((folder(MODEL, v) / "info.json").read_text())["model_mb"]


def choose():
    r = runs(("fp32", VARIANT, "ship", *NAMES), "dev")
    dev = {v: {"model_mb": size(v), **cells(r, v)} for v in (VARIANT, "ship", *NAMES)}
    tax = {v: dev[v]["belebele"][LANG]["recall@1"]["tax"]["points"] for v in dev}
    english = {v: dev[v]["belebele"]["eng_Latn"]["recall@1"]["score"] for v in dev}
    kept = [v for v in NAMES if english[v] >= english[VARIANT] - 1]
    best = min(kept, key=lambda v: (round(tax[v], 9), size(v)), default=None)
    if best is not None and tax[best] >= tax[VARIANT]:
        best = None
    save("choice", {"chosen": best, "split": "belebele dev", "unit": "points", "tax_recall@1": tax,
                    "english_recall@1": english, "dropped_for_english": [v for v in NAMES if v not in kept],
                    "note": "ship is shown for comparison and was not a candidate; support is reported, not used",
                    "dev": dev})
    for v in dev:
        t = dev[v]["belebele"][LANG]["recall@1"]
        print(f"{v:8} {size(v):5.0f} MB  English {english[v]:.2f}  Roman {t['score']:.2f}  "
              f"tax {t['tax']['points']:+.2f} [{t['tax']['low']:+.2f}, {t['tax']['high']:+.2f}]")
    print("chosen:", best or "none, no fix lowered the tax")


def test():
    best = load("choice")["chosen"]
    names = [v for v in ("fp32", VARIANT, "ship", best) if v]
    r = runs(names, "test")
    out = {v: {"model_mb": size(v), **cells(r, v)} for v in names}
    drops = {}
    for d, (english, hindi) in HINDI.items():
        for lang in hindi if best else ():
            for k, f in METRICS.items():
                gain = [f(r[best, d, x][0]).astype(float) - f(r[VARIANT, d, x][0]) for x in (lang, english)]
                drops.setdefault(d, {}).setdefault(lang, {})[k] = interval(gain[0] - gain[1], r[best, d, lang][1])
    key = drops["belebele"][LANG]["recall@1"] if best else None
    save("test", {"split": "test", "unit": "points", "intervals": "95%, uncorrected", "best_fix": best,
                  "fix_works": bool(key and key["low"] > 0), "drop_in_tax_triggering_cell": key,
                  "drop_in_tax_all": drops, "variants": out})
    table()
    print("drop in tax, triggering cell:", key)


def table():
    """Loss and size from phase4_test.json, speed from latency.json. Computes no score."""
    out = load("test")["variants"]
    path = RESULTS / "latency.json"
    speed = json.loads(path.read_text())[MODEL] if path.exists() else {}
    with (RESULTS / "phase4_table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "model_mb", "dataset", "language", "recall@1", "loss", "loss_low", "loss_high",
                    "tax", "tax_low", "tax_high", "median_ms", "median_ms_language"])
        for v in out:
            for d in HINDI:
                for lang, x in out[v][d].items():
                    x = x["recall@1"]
                    tax = [round(n, 2) for n in x["tax"].values()] if "tax" in x else [""] * 3
                    # Timed on support questions only: median_ms is over all of them, so it repeats per variant.
                    ms = [speed.get(v, {}).get(k) for k in ("median_ms", f"median_ms_{lang}")]
                    w.writerow([v, round(out[v]["model_mb"], 1), d, lang, round(x["score"], 2),
                                *(round(n, 2) for n in x["loss"].values()), *tax,
                                *("" if m is None else round(m, 2) for m in ms)])
    print((RESULTS / "phase4_table.csv").read_text())


if __name__ == "__main__":
    {"plan": plan, "measure": measure, "choose": choose, "test": test, "table": table}[sys.argv[1]]()
