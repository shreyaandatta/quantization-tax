# STATE

## Phase 0 (done)
- Done: folders, pinned `requirements.txt`, `.venv` installed with `uv pip install --offline` (nothing downloaded), git init.
- Key: import check passes (onnxruntime 1.32.0, sentence-transformers 6.3.0). `datasets` is not installed yet.
- Next: Phase 1.

## Phase 1 (done, gate passed)
- Done: `src/export.py`, `src/evaluate.py`, `src/reproduce.py`; numbers in `results/reproduce.json`.
- Key: shipped recall@6 90.7% Hinglish / 93.5% English (matches). Recall@1 fp32 53.3 / 64.0, shipped 51.0 / 63.0: loss 2.3 / 1.0 points (not 3).
- Next: Phase 2, after the user approves downloads (BUILD-YOU.md step 2).

## Notes for later
- Downloads not approved. Needed: `datasets` package, Belebele, e5-small, MiniLM. e5-base is already complete in `dec2026/models/models--intfloat--multilingual-e5-base/snapshots/` (load by path, do not download).
- Close Blender, Chrome and other heavy apps before latency tests (the Mac was swapping in Phase 1).
- Before publishing: `src/evaluate.py` and `src/reproduce.py` hold absolute paths with the username; `BUILD*.md` and `.claude/` are deliberately not committed.
