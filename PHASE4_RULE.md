# Phase 4 rule

How it was decided whether to look for a fix, which result to fix, and what counted as working. Copied unchanged from the project's build notes. `src/fix.py` refers to it as "BUILD.md section 4".

**Phase 4 rule (added 26 Dec 2026, after e5-small dev and test results had been seen, before any other
model's were; replaces the trigger line in Phase 4).** Primary metric: recall@1. Trigger: Belebele `dev` only,
40 cells (4 models x 5 variants x 2 Hindi forms). Phase 4 runs if the tax is above zero in at least one cell
with a Bonferroni-corrected interval (99.875%, bootstrap by passage, 100,000 draws, seed 42). The count stays
40 if a cell is missing. Otherwise record "no tax that survives correction on dev", not "no tax". If several
cells pass, fix the one with the highest corrected lower bound. Try at most 3 fixes, named before measuring.
On Belebele `dev`, drop any fix whose English recall@1 is more than 1 point below the variant being fixed, then
take the lowest tax in the triggering cell; ties go to the smaller file. If no fix lowers that tax, report that
none worked. Support `dev` (55 questions, 29 passages) is reported but never triggers or chooses. On `test`,
a fix counts as working only if the 95% interval of the paired drop in tax (variant minus fix) is above zero.
All planned 95% intervals, for every metric and dataset, are still reported, labelled as uncorrected.
