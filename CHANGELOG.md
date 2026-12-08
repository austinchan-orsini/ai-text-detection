# Project changelog

## 2026-12-07

Requested order: formatting ablation, strict unseen-generator tuning,
presentation, optional DistilBERT, then frozen final test evaluation.

### 1. Formatting ablation, completed

- Retrieved M4 into the ignored `M4/` directory. Original checkpoint outputs
  in `results/baseline*` remain unchanged.
- Added label-independent punctuation spacing normalization. Both conditions
  retain identical passage identities, labels, groups and splits.
- Installed missing PyArrow in `.venv/`. Rebuilt the 57,213-row checkpoint
  dataset from M4 commit `628bf0fcb2e8c6b7ffa71fd1af6be413aced8f7d`.
- Normalization removes spaces before punctuation and inside brackets, and
  collapses adjacent commas. The same function processes both classes.
- Audit found zero prompt groups crossing splits and zero normalized texts
  shared between training and validation.
- Added `src/formatting_ablation.py`. Ran original and normalized conditions
  with the historical checkpoint tuning protocol, isolating preprocessing.
- Cached TF-IDF matrices across C values in the historical baseline to avoid
  refitting the same vectorizers. Reused the selected fitted classifier.
- Results: original to normalized unseen validation AUROC was 0.9911 to
  0.9911 for ChatGPT, 0.9396 to 0.9395 for Davinci, 0.9317 to 0.9303 for
  Cohere, and 0.9043 to 0.9005 for Dolly. Generator gaps persist.
- Small differences from November outputs reflect the current installed
  numerical library versions. Original checkpoint files remain unchanged.
- Outputs: `results/formatting_ablation/comparison.csv` and audit JSON.

### 2. Strict unseen-generator tuning, completed

- Added `src/experiment.py`. Each fold selects C by macro AUROC on source
  generators only and uses that same C in its seen/unseen comparison.
- Each training condition uses identical humans, exactly balanced classes,
  and exactly 16,776 passages. Folds exclude the target generator from both
  unseen training and hyperparameter selection.
- Both original and normalized variants run under the corrected protocol.
- Saving fitted models, model hashes, search results, passage predictions,
  per-domain metrics and validation-calibrated thresholds for final evaluation.
- Test passages are excluded from the training/tuning reader.
- Completed all eight folds. Every fold selected C=10 using source-only
  validation. Cleaned unseen AUROC: ChatGPT 0.9911, Davinci 0.9395,
  Cohere 0.9306, Dolly 0.9006.
- Added `src/verify_validation.py` and checked all 16 model hashes, training
  row hashes, selected C values, sampled model predictions, evaluation passage
  identities, fixed thresholds and metrics reconstructed from predictions.
- Added a paired prompt-group bootstrap with 1,000 resamples. All four cleaned
  validation AUROC-gap intervals exclude zero. These intervals condition on
  fitted models and do not represent training-seed uncertainty.
- Seven regression tests passed. Exact dependency versions are recorded in
  `requirements-lock.txt` and the validation manifest.
- Outputs: `results/strict_validation/validation_results.csv`, per-domain and
  confidence-interval CSVs, `manifest.json`, and `verification.json`.

### 3. Presentation, stopped at user request

- Prepared a slide brief and speaking notes from corrected validation outputs.
- The Spaces artifact service failed; generated a Canva draft as a fallback.
  The draft requires corrections and is not a verified deliverable.
- User requested no further slide creation and a walkthrough of implemented
  work. Stopped presentation work and discarded unsaved Canva edits.

### 3 (resumed). Presentation, completed later the same day

- Built a 14-slide deck from saved outputs only (validation and final test).
  Team names are a `[Team names]` placeholder on the cover. Team review is
  still required before presenting.

### Environment rebuild for steps 4–5

- New machine: Python 3.11.9 venv from `requirements-lock.txt`, plus CUDA
  PyTorch and transformers (versions appended to the lock file).
- Re-cloned M4 at `628bf0f`; the rebuilt `data/m4_subset.parquet` has the
  recorded SHA-256 (`df0b23cb…`), so the data is byte-identical.
- Reran the strict TF-IDF validation into `results/local_strict_validation`
  (needed to regenerate the git-ignored models). Verifier passed. AUROC
  matches the checked-in Python 3.13 run to four decimals; TPR at 5% FPR
  differs by at most 0.006 because threshold-based metrics are sensitive to
  tiny numerical differences. Small tables copied to
  `results/strict_validation_rerun/`. These rerun models are the frozen ones.

### 4. DistilBERT, completed

- Added `src/distilbert.py`: `distilbert-base-uncased`, fixed recipe (2 epochs,
  lr 2e-5, batch 16, max 256 tokens, fp16), normalized text only, never tuned
  on validation. Uses the identical training rows and evaluation passages as
  the strict TF-IDF protocol. Resumes finished models after an interruption.
- Validation gaps (seen − unseen AUROC): ChatGPT 0.004, Cohere 0.015, Davinci
  0.025, Dolly 0.045. All bootstrap intervals exclude zero. Unseen AUROC beats
  TF-IDF for Cohere (0.977 vs 0.931) and Davinci (0.959 vs 0.939).
- Outputs: `results/distilbert_validation/`.

### 5. Freeze and final test evaluation, completed

- Added `src/freeze.py`, which writes `results/final_test/frozen_method.json`
  with model hashes, validation 5% FPR thresholds and the analysis plan
  (primary: TF-IDF + LR on normalized text). SHA-256 `02171e0a…`.
- Added `src/test_evaluation.py`, which checks every hash against the record,
  scores the test split once, and refuses a second run. Ran once on
  2026-12-08 01:30 UTC; `test_manifest.json` records the freeze hash.
- Primary test gaps: ChatGPT 0.006, Cohere 0.057, Davinci 0.039, Dolly 0.046,
  all intervals excluding zero and within 0.005 of validation. DistilBERT:
  0.004, 0.016, 0.026, 0.046. arXiv is the weakest domain for unseen
  detection under both detectors (unseen AUROC about 0.76–0.81).
- Frozen thresholds flagged 5.7–6.2% of test humans for TF-IDF and 3.9–5.2%
  for DistilBERT (5% target).
- Added `tests/test_single_use.py`; 9 tests pass.
- Outputs: `results/final_test/` (passage predictions stay local).

### AI assistance

Codex is implementing and running the experiments and preparing presentation
materials. Experimental claims must come from saved outputs. Team members
must review the code, analysis and slides before submission.

### Repository handoff

- Added coworker setup and reproduction commands to `README.md`, including
  the official M4 source, exact source revision, expected split counts and
  instructions for rebuilding artifacts excluded from Git.
- Excluded presentation files and their generator, downloaded and prepared
  data, fitted models, passage predictions and local rerun directories.
- Staged the experiment code, tests, dependency versions, small result tables,
  audit records and documentation. (This handoff was later committed as
  `ae1953c`.) The steps 4–5 work above is not yet committed.

### AI assistance, steps 4–5

Claude Code rebuilt the environment, implemented and ran DistilBERT, the
freeze and the test evaluation, updated these docs and built the slides.
Team members must review the code, results and slides before submission.
