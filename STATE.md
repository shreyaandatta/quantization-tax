# STATE

## Phase 0 (done)
- Done: folders, pinned `requirements.txt`, `.venv` installed with `uv pip install --offline` (nothing downloaded), git init.
- Key: import check passes (onnxruntime 1.32.0, sentence-transformers 6.3.0). `datasets` is not installed yet.
- Next: Phase 1.

## Phase 1 (done, gate passed)
- Done: `src/export.py`, `src/evaluate.py`, `src/reproduce.py`; numbers in `results/reproduce.json`.
- Key: shipped recall@6 90.7% Hinglish / 93.5% English (matches). Recall@1 fp32 53.3 / 64.0, shipped 51.0 / 63.0: loss 2.3 / 1.0 points (not 3).
- Next: Phase 2, after the user approves downloads (BUILD-YOU.md step 2).

## Phase 2 (done)
- Done: downloads approved and made (`datasets` 5.2.0, Belebele, e5-small and MiniLM in `models/`); `src/data.py`, `data/splits.json`, `data/to_translate.csv`, `data/support_parallel.csv` (200 drafted rows, `checked` empty).
- Key: Belebele 900 questions, 488 passages (dev 446 / test 454 questions); support dev 100 / test 100. Load Belebele only through `load_belebele()` (rows are not aligned by index).
- Result: hand check done; `data/support_parallel.csv` has 152 rows, all `checked=yes` by the user (test 97 questions on 50 passages, dev 55 on 29); unchecked dev rows removed. Next: Phase 3.

## Phase 3 (done)
- Done: `src/quantize.py`, `run_all.py`, `stats.py`, `check_ship.py`; 24/24 model-variant results, fp32 matches PyTorch for all 4; rebuilt `ship` is byte-identical to the shipped SupportPilot model.
- Key: fine-tuned `ship` shows no recall@1 tax on any set. Phase 4 trigger passed (2 of 40 cells, both e5-base plain dynamic int8 on Roman Hindi); cell to fix: e5-base `dyn8pc`, +6.7 points on dev, +4.8 on test.
- Next: Phase 4 (accuracy and size), then run `src/latency.py` once with other apps closed (needs the user).

## Phase 4 (done)
- Done: `src/diagnose.py`, `src/fix.py`; fix `block32` (e5-base: same token table, layers 8-bit in blocks of 32) chosen on dev; table in `results/phase4_table.csv`.
- Key: test Roman Hindi tax `dyn8pc` +4.85, `block32` +0.44 [-1.11, +2.06]; size 279 / 289 MB (`ship` 209). Not clean: `block32` Devanagari tax +1.54 [0.22, 3.06], `ship` on e5-base Roman +2.86 [0.88, 4.94] (uncorrected). Cause likely, not proven.
- Speed (M2, 8 GB, AC power, Low Power Mode off; `results/latency.json`): e5-base median ms per question fp32 15.6, `dyn8pc` 6.9, `ship` 7.5, `block32` 8.3. No intervals, so gaps under 1 ms are only indicative.
- Next: Phase 5 (page, README, then ask before anything goes online).

## Phase 5 (local part done, nothing online)
- Done: `site/index.html` (rebuild and number check: `.venv/bin/python src/site.py`), `README.md`; page viewed at desktop and phone width.
- Key: 164 page numbers match `results/`. Name is not on the page (not asked for). Commits already use the GitHub noreply address.
- Published 27 Dec (approved by user): https://github.com/shreyaandatta/quantization-tax and https://quantization-tax.vercel.app (CLI: `vercel deploy --cwd site --prod --yes`). Licences: MIT code, CC BY 4.0 question set.
- Question set: https://huggingface.co/datasets/ShreyaanD/quantization-tax-support-questions. LinkedIn draft added to the post queue (2027-01-25, `draft`).
- Next: nothing to build. The user's steps: BUILD-YOU.md step 6 (self-quiz) and step 7 (LinkedIn).

## Notes for later
- Devanagari drafts are word for word the Hinglish in Devanagari script, so those two differ only in script.
- Close Blender, Chrome and other heavy apps before latency tests (the Mac was swapping in Phase 1).
- Before publishing: `BUILD*.md` and `.claude/` are deliberately not committed.
