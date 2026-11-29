# AI prompt log — VariantLens

Every AI prompt used on this project is logged here (course requirement). Append new
entries at the bottom as you go; do not reconstruct this at the end.

| # | Date | Who | Tool / model | Track | Prompt (verbatim) | What it produced / what we kept |
|---|---|---|---|---|---|---|
| 1 | 2026-11-28 | Vasudha | Claude Code (Claude Opus 5.5) | — | "read the claude.md file in this folder to start wirking on this project." | Read CLAUDE.md, the approach-revision doc, the proposal and the preliminary notebook; summarised project state; created this log. No code written. |
| 2 | 2026-11-28 | Vasudha | Claude Code (Claude Opus 5.5) | — | "https://github.com/bhoomika1909/VariantLens_Project" | Tried to clone the team repo for review; it returned 404 (private or no access). Nothing cloned. |
| 3 | 2026-11-28 | Vasudha | Claude Code (Claude Opus 5.5) | — | "I'll clone it locally" | Waiting for the local clone before reviewing. Logged prompts 2–3. |
| 4 | 2026-11-28 | Vasudha | Claude Code (Claude Opus 5.5) | — | "https://github.com/bhoomika1909/VariantLens_Project.git clone it into the folder." | Confirmed repo is private (API 404; owner's public repos don't include it). Started `git clone` in Vasudha's terminal tab so she can enter her own GitHub credentials. |
| 5 | 2026-11-28 | Vasudha | Claude Code (Claude Opus 5.5) | — | "cant you do it?" | Explained that the assistant cannot type GitHub credentials; offered browser sign-in via GitHub CLI, or making the repo public. |
| 6 | 2026-11-28 | Vasudha | Claude Code (Claude Opus 5.5) | A | "done." | Reviewed the cloned repo (README, .gitignore, `01_data_setup.ipynb`) against CLAUDE.md; reported gaps, leakage risks and a proposed order of work. No code changed. |
| 7 | 2026-11-28 | Vasudha | Claude Code (Claude Opus 5) | A | "Yes, start there" (i.e. build the shared module and splits) | Created the `variantlens` package (`mutations.py`, `splits.py`, `esm.py`, `contract.py`), `tests/test_splits.py` (9 tests, all passing), `scripts/make_splits.py`, `requirements.txt`; extended `.gitignore` for data/checkpoints/MLflow; updated README; moved this log into the repo. Verified locally: splits tests pass, ESM-2 35M loads and scores. |
| 8 | 2026-11-28 | Vasudha | Claude Code (Claude Opus 5) | — | "before commiting give me a workflow of what we need to do - how its divided and how much has been done." | Produced a track-by-track status and day-by-day plan to the Dec 3 freeze, published as a shared page (VariantLens Runway). No code changed. |
| 9 | 2026-11-28 | Vasudha | Claude Code (Claude Opus 5) | — | "whenever you push dont at anything related to claude. signature should be mine." | Removed the Co-Authored-By trailer from the pushed commit and recorded the rule for future commits. AI use stays logged here instead. |
| 10 | 2026-11-28 | Vasudha | Claude Code (Claude Opus 5) | A | "do the work which can be done from my end. will check tomorrow morning everything else." | Added `evaluation.py` (Spearman, ROC-AUC, generalisation gap), `crossval.py` (fold runners), `baselines.py` (one-hot, frozen-embedding, BLOSUM62, ridge/GBM), `tracking.py` (MLflow), `tests/test_evaluation.py` (17 tests) and `notebooks/02_zero_shot.ipynb`. All 26 tests pass; pipeline rehearsed end to end on synthetic data. Not yet run against the real data on Drive. |
