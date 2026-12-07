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

### 4–5. Not started

- DistilBERT has not been implemented or trained.
- No final method freeze or test evaluation has run. Saved validation models
  and thresholds are available for that next stage. Test results remain unseen.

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
  audit records and documentation. No commit or push was requested.
