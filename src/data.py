"""Phase 2 data: Belebele in three languages, the picked support questions, and the dev/test split.

.venv/bin/python src/data.py   (writes data/splits.json and data/to_translate.csv; loads no model)
The first run downloads Belebele to data/raw (not in git); later runs are offline.
"""

import csv
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from evaluate import DATA

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/datasets"
REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
LANGS = ("eng_Latn", "hin_Deva", "hin_Latn")
SEED = 42


def load_belebele():
    """{"questions": [{"link", "question_number", LANG: text...}], "passages": {link: {LANG: text}}}

    hin_Deva comes in a different row order, so rows are joined on (link, question_number).
    One passage per link. hin_Latn has 13 links whose questions carry different passage texts, one
    of them another link's passage: take the first text that no other link uses, else the first.
    """
    if RAW.exists():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset

    rows = {}
    for lang in LANGS:
        d = load_dataset("facebook/belebele", lang, split="test", revision=REVISION, cache_dir=str(RAW))
        rows[lang] = {(r["link"], r["question_number"]): r for r in d}
        assert len(d) == len(rows[lang]) == 900, lang
    keys = sorted(rows["eng_Latn"])
    for lang in LANGS:
        assert sorted(rows[lang]) == keys, f"{lang}: different questions"
        for k in keys:
            assert rows[lang][k]["correct_answer_num"] == rows["eng_Latn"][k]["correct_answer_num"], (lang, k)

    passages = defaultdict(dict)
    for lang in LANGS:
        found = defaultdict(list)
        for k in keys:
            text = rows[lang][k]["flores_passage"]
            if text not in found[k[0]]:
                found[k[0]].append(text)
        used = Counter(t for texts in found.values() for t in texts)
        for link, texts in found.items():
            passages[link][lang] = next((t for t in texts if used[t] == 1), texts[0])
        assert len({p[lang] for p in passages.values()}) == len(passages), f"{lang}: repeated passage"
    questions = [{"link": k[0], "question_number": k[1], **{x: rows[x][k]["question"] for x in LANGS}}
                 for k in keys]
    return {"questions": questions, "passages": dict(passages)}


def pick_support():
    """2 Hinglish questions per eval passage. passage_id is the passage's index in evaluate.flatten."""
    records = [json.loads(line) for line in DATA.open()]
    passages = [p for r in records if r["split"] == "eval" for p in r["passages"]]
    rng = random.Random(SEED)
    picked = []
    for i, p in enumerate(passages):
        hinglish = [q for q, lang in p["queries"] if lang == "hi"]
        for j in sorted(rng.sample(range(len(hinglish)), 2)):
            picked.append({"id": f"p{i:03d}-h{j}", "passage_id": i, "hinglish": hinglish[j]})
    return len(passages), picked


def halves(ids):
    ids = sorted(ids)
    random.Random(SEED).shuffle(ids)
    return {"dev": sorted(ids[: len(ids) // 2]), "test": sorted(ids[len(ids) // 2:])}


if __name__ == "__main__":
    belebele = load_belebele()
    n_support, picked = pick_support()
    splits = {"seed": SEED, "belebele_revision": REVISION,
              "belebele": halves(belebele["passages"]), "support": halves(range(n_support))}
    path = ROOT / "data/splits.json"
    if path.exists() and json.loads(path.read_text()) != splits:
        raise SystemExit("data/splits.json exists and differs: the split is fixed, not overwriting")
    path.write_text(json.dumps(splits, indent=1) + "\n")
    with (ROOT / "data/to_translate.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "passage_id", "hinglish"])
        w.writeheader()
        w.writerows(picked)

    print(f"belebele: {len(belebele['questions'])} aligned questions, {len(belebele['passages'])} unique passages")
    for name, key, qs in (("belebele", "link", belebele["questions"]), ("support", "passage_id", picked)):
        for half in ("dev", "test"):
            ids = set(splits[name][half])
            print(f"{name} {half}: {len(ids)} passages, {sum(q[key] in ids for q in qs)} questions")
