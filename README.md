# ai-text-detection
Repo for CSCI3345 final project: Do AI-text detectors generalize to unseen generators?

## Setup
pip install -r requirements.txt

## Data
git clone --depth 1 https://github.com/mbzuai-nlp/M4.git

## Reproduce
python src/prepare_data.py --m4_dir M4/data --out data/m4_subset.parquet
python src/baseline.py --data data/m4_subset.parquet --out results/

The original baseline above reproduces into `results/baseline_reproduction/`
with `src/reproduce_baseline.py` (see `PROGRESS.md`).

## Controlled comparison and feature ablation (roadmap Tasks 4–7)

Rules are written down in [PROTOCOL.md](PROTOCOL.md): punctuation-spacing cleanup,
tuning without the held-out generator, C up to 100, equal training sets, and
word-only / char-only / combined TF-IDF features.

```sh
python src/controlled.py                          # Task 4–5: cleaned data, 24 seen/unseen models, validation results + CIs
python src/analyze_controlled.py                  # Task 6: figures, confusion matrices, domains, length cue, error examples
python src/final_test_controlled.py freeze        # Task 7: record model hashes, thresholds and analysis plan
python src/final_test_controlled.py evaluate      # Task 7: score the test split once
python -m unittest discover -s tests              # checks
```

Outputs: `results/controlled_validation/` (validation) and `results/controlled_test/`
(test). Cleaned data (`data/m4_subset_cleaned.parquet`) is rebuilt by the commands
and not committed. Trained models under `models/controlled/` belong in version
control.

An earlier pipeline (branch `main`, commit `8030282`) was evaluated on the test
split on December 8, 2026. Reports of the test results above must disclose this.
