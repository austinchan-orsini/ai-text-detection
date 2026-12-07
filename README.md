# ai-text-detection
CSCI3345 final project: Do AI-text detectors generalize to unseen generators?

## Set up the environment

The December experiments used Python 3.13.4. Install the recorded package versions:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

## Obtain the data

Coworkers should download the data directly from the official
[M4 repository](https://github.com/mbzuai-nlp/M4), rather than copy it from this
project's Git history. The raw dataset, prepared Parquet files, fitted models,
and passage-level predictions are excluded from Git.

From this project's root directory, download the source revision used in our
experiments and build the prepared dataset:

```sh
git clone https://github.com/mbzuai-nlp/M4.git M4
git -C M4 checkout 628bf0fcb2e8c6b7ffa71fd1af6be413aced8f7d
python src/prepare_data.py --m4_dir M4/data --out data/m4_subset.parquet --seed 42
```

The preparation script reads English JSONL files in `M4/data/` for arXiv,
Reddit, WikiHow, and Wikipedia, using ChatGPT, Davinci, Cohere, and Dolly.
The expected result is **57,213 passages**: 40,073 training, 8,583 validation,
and 8,557 test. Human passages and their generated versions share a prompt
group and stay in the same split.

If you already have M4, check its revision and use its `data/` directory with
`--m4_dir`. Read the upstream README for dataset provenance and terms, and cite
Wang et al., *M4: Multi-generator, Multi-domain, and Multi-lingual Black-Box
Machine-Generated Text Detection*, EACL 2024.

## Reproduce the current validation experiments

Use separate local output directories so the checked-in result tables remain
available for comparison. The strict runner refuses to overwrite a completed
run's manifest.

```sh
python src/formatting_ablation.py --data data/m4_subset.parquet --out results/local_formatting_ablation --seed 42
python src/experiment.py --data data/m4_subset.parquet --out results/local_strict_validation --models models/local_strict --seed 42
python src/verify_validation.py --results results/local_strict_validation
python src/uncertainty.py --predictions results/local_strict_validation/validation_predictions.parquet --out results/local_strict_validation/validation_confidence_intervals.csv --bootstrap 1000 --seed 42
python -m unittest discover -s tests -v
```

The formatting ablation isolates preprocessing under the historical checkpoint
protocol. The strict experiment excludes each target generator from unseen
training and hyperparameter selection, matches training sizes exactly, and
compares original and normalized text. Use `src/experiment.py` for the corrected
protocol. `src/baseline.py` retains the historical protocol for comparison.

Small result tables and audit records are checked in under
`results/formatting_ablation/` and `results/strict_validation/`. Model snapshots
and passage scores are generated locally when you run the experiments. The
verifier needs those local artifacts; cloning the repository alone does not
provide them. Versions are in `requirements-lock.txt`, and changes are recorded
in [CHANGELOG.md](CHANGELOG.md).

All reported experiments use validation data. DistilBERT and final test
evaluation have not run. Keep the test split unused until the method is frozen.
