# Controlled comparison protocol (roadmap Task 4)

Implemented in `src/controlled.py`. Written December 9, 2026, before the full
controlled runs. Changes after that point must be recorded here as deviations.

## Question

How much does detection AUROC drop when the target generator is excluded from
training, and does that drop depend on word-level, character-level or combined
TF-IDF features?

## Data and cleanup (TA feedback: punctuation spacing)

- Source: `data/m4_subset.parquet` (57,213 passages), unchanged. Split and group
  assignments are kept exactly.
- Artifact: M4 human passages often contain spaces before punctuation, spaces
  inside brackets and empty comma runs such as `word , , word`. A detector can
  learn these instead of writing style.
- Rule (`src/formatting.py`, deterministic, label-independent): remove
  whitespace before `, . ; : ? % ) ] }` and `!` (except `!=`), remove
  whitespace after `( [ {`, collapse adjacent commas, collapse whitespace.
- Applied identically to human and AI passages in all splits and written to a
  separate file, `data/m4_subset_cleaned.parquet`.
- Collision policy: if cleanup makes any two passages identical (within or
  across splits), the run stops. Collisions would be resolved without looking
  at model scores. The audit is saved to `cleanup_audit.json`.

## Training sets

- Seen: training humans plus all four generators. Unseen for target *g*: the
  same humans plus the three source generators.
- Human budget: 8,388 training humans (largest multiple of 12 ≤ 8,398, so 3 and
  4 generators divide it evenly), sampled with seed 42. The **same** human rows
  appear in every training set.
- AI budget equals the human budget: 2,097 per generator (seen) or 2,796 per
  generator (unseen). Total 16,776 in every training set; exact 50:50 classes.
- Vectorizers are fit on the training texts of each model only.

## Feature configurations (ablation)

| Name | Features |
|---|---|
| word | Word 1–2-grams, min_df 2, ≤100,000 features, lowercase, sublinear TF |
| char | `char_wb` 3–5-grams, min_df 3, ≤100,000 features, sublinear TF |
| combined | Both, concatenated (the original baseline's representation) |

Classifier: logistic regression, `liblinear`, max 2,000 iterations, seed 42.

## Hyperparameter selection (TA feedback: C grid)

- Candidates: C ∈ {0.3, 1, 3, 10, 30, 100}. Extends the original grid beyond
  its old boundary of 10.
- For target *g*, the unseen model is fit on each candidate and scored on
  validation passages of the **source generators only** (validation humans
  plus the three other generators). Selection metric: mean of per-source-
  generator AUROC (each computed on all validation humans vs that generator).
- The selected C is used for **both** the seen and unseen model of that pair.
  The target generator never influences selection.
- Selection is repeated independently for each feature configuration.

## Evaluation

- Population for target *g*: all 1,800 validation humans plus all validation
  passages of *g*. Identical rows for seen and unseen models and for every
  feature configuration (checked by assertion and an evaluation-row hash).
- Primary metric: AUROC. Gap = seen AUROC − unseen AUROC.
- Fixed threshold 0.5: accuracy, F1, precision, recall and confusion matrix
  (rows actual, columns predicted, human 0, AI 1).
- Validation-calibrated threshold: the score flagging at most 5% of the
  evaluated validation humans, saved per model for the final test. It is
  distinct from the 0.5 threshold and from the ROC-based TPR at 5% FPR.
- Per-domain AUROC with human, AI and group counts.

## Uncertainty (TA feedback)

- Paired prompt-group bootstrap, 95% percentile intervals, 1,000 replicates,
  seed 42. Whole groups are resampled; seen and unseen scores share the same
  weights. Replicates lacking either class are skipped and the count of used
  replicates is reported.
- Applied to every generator-level gap and every domain-level gap.
- These intervals cover evaluation-sample variability conditional on the
  fitted models, not retraining or seed variability.

## Records

Per run: `cleanup_audit.json`, `manifest.json` (data hashes, environment,
C searches, sampled counts by generator, training and evaluation row hashes,
model hashes, thresholds, top features), `validation_predictions.parquet`,
`validation_results.csv`, `validation_per_domain.csv`. Models are saved under
`models/controlled/` (intended to be committed to Git).

## Test split

Not read for training, tuning, thresholds or error inspection. The cleanup
collision check reads test texts for the structural duplicate check only.
Note for the report: an earlier pipeline (commit `8030282` on `main`) was
evaluated on the test split on December 8, 2026. That must be disclosed when
the final test evaluation of this protocol is reported.
