# STATE

## Phase 0 (done)
- Done: folders, pinned `requirements.txt`, `.venv` installed with `uv pip install --offline` (nothing downloaded), git init.
- Key: import check passes (onnxruntime 1.32.0, sentence-transformers 6.3.0). `datasets` is not installed yet.
- Next: Phase 1.

## Phase 1 (done, gate passed)
- Done: `src/export.py`, `src/evaluate.py`, `src/reproduce.py`; numbers in `results/reproduce.json`.
- Key: shipped recall@6 90.7% Hinglish / 93.5% English (matches). Recall@1 fp32 53.3 / 64.0, shipped 51.0 / 63.0: loss 2.3 / 1.0 points (not 3).
- Next: Phase 2, after the user approves downloads (BUILD-YOU.md step 2).

## Phase 2 (drafted, waiting for the user's check)
- Done: downloads approved and made (`datasets` 5.2.0, Belebele, e5-small and MiniLM in `models/`); `src/data.py`, `data/splits.json`, `data/to_translate.csv`, `data/support_parallel.csv` (200 drafted rows, `checked` empty).
- Key: Belebele 900 questions, 488 passages (dev 446 / test 454 questions); support dev 100 / test 100. Load Belebele only through `load_belebele()` (rows are not aligned by index).
- Next: user has checked 100 rows (6 deleted, 3 edited); asked to check 49 more test rows (positions 101-149 in `src/review.py`, launch config "review"). Then remove unchecked rows (dev), confirm the rest are `checked=yes`, start Phase 3.

## Notes for later
- Devanagari drafts are word for word the Hinglish in Devanagari script, so those two differ only in script.
- `p041-h0` and `p098-h0` are the same question for two different passages (from the SupportPilot data).
- Close Blender, Chrome and other heavy apps before latency tests (the Mac was swapping in Phase 1).
- Before publishing: `BUILD*.md` and `.claude/` are deliberately not committed.
