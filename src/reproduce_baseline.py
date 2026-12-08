"""Run the unchanged baseline and capture its validation predictions for review."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

import baseline
from metrics import all_metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    out = Path(args.out)
    # Refuse to mix a new run with partial or completed prior outputs.
    out.mkdir(parents=True, exist_ok=False)
    reference = Path(args.reference)
    names = ["baseline_results.csv", "baseline_per_domain.csv", "baseline_extras.json"]
    original_hashes = {name: digest(reference / name) for name in names}
    df = pd.read_parquet(args.data)
    val = df[df.split == "val"]
    metadata = {
        "command": [sys.executable, *sys.argv],
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in
                     ["pandas", "numpy", "scipy", "scikit-learn", "pyarrow"]},
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], text=True),
        "source_sha256": {str(p): digest(p) for p in
                          [Path(__file__), Path(baseline.__file__), Path(__file__).with_name("metrics.py")]},
        "dataset_sha256": digest(args.data),
        "reference_sha256": original_hashes,
        "seed": args.seed,
        "split": "val",
        "threshold": 0.5,
        "limitations": ["Original all-generator validation tuning is retained.",
                        "Original training counts differ by one passage.",
                        "Punctuation-spacing artifacts are not cleaned.",
                        "No test performance evaluation."],
    }
    (out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    predictions = []
    original_class = baseline.TfidfLR

    class CapturingModel(original_class):
        fits = 0

        def fit(self, texts, y):
            type(self).fits += 1
            self.fit_number = type(self).fits
            return super().fit(texts, y)

        def score(self, texts):
            scores = super().score(texts)
            if self.fit_number >= 5:
                target = None if self.fit_number == 5 else baseline.GENS[self.fit_number - 6]
                rows = val if target is None else baseline.eval_set(val, target)
                assert rows.text.tolist() == texts, "Unexpected scoring population"
                saved = rows[["group", "domain", "generator", "label"]].copy()
                saved.insert(0, "row_id", rows.index)
                saved["target"] = "all" if target is None else target
                saved["setting"] = "seen" if target is None else "unseen"
                saved["score"] = scores
                saved["prediction"] = (scores >= 0.5).astype(int)
                predictions.append(saved)
            return scores

    baseline.TfidfLR = CapturingModel
    try:
        baseline.main(args)
    finally:
        baseline.TfidfLR = original_class
    assert CapturingModel.fits == 9 and len(predictions) == 5
    saved = pd.concat(predictions, ignore_index=True)
    saved.to_csv(out / "validation_predictions.csv", index=False)
    reproduced = pd.read_csv(out / "baseline_results.csv").set_index("generator")
    matrices = []
    for target in baseline.GENS:
        for setting in ["seen", "unseen"]:
            subset = saved[saved.setting == setting]
            if setting == "seen":
                subset = subset[(subset.label == 0) | (subset.generator == target)]
            else:
                subset = subset[subset.target == target]
            tn, fp, fn, tp = confusion_matrix(subset.label, subset.prediction, labels=[0, 1]).ravel()
            metrics = all_metrics(subset.label, subset.score)
            for metric, value in metrics.items():
                assert np.isclose(value, reproduced.loc[target, f"{setting}_{metric}"], atol=1e-12)
            matrices.append(dict(generator=target, setting=setting, threshold=0.5,
                                 n_eval=len(subset), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)))
        seen_ids = saved[(saved.setting == "seen") & ((saved.label == 0) | (saved.generator == target))].row_id
        unseen_ids = saved[(saved.setting == "unseen") & (saved.target == target)].row_id
        assert seen_ids.tolist() == unseen_ids.tolist()
    pd.DataFrame(matrices).to_csv(out / "confusion_matrices.csv", index=False)
    report = []
    for name in names[:2]:
        old, new = pd.read_csv(reference / name), pd.read_csv(out / name)
        assert old.shape == new.shape and old.columns.tolist() == new.columns.tolist()
        for col in old.columns:
            if pd.api.types.is_numeric_dtype(old[col]):
                delta = float(np.max(np.abs(old[col] - new[col])))
                report.append(dict(file=name, field=col, max_absolute_difference=delta))
            else:
                assert old[col].equals(new[col])
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    assert original_hashes == {name: digest(reference / name) for name in names}
    print("Verified prediction metrics, matched evaluation rows, and unchanged reference files.", flush=True)
    print("Maximum table difference:", max(r["max_absolute_difference"] for r in report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/m4_subset.parquet")
    parser.add_argument("--out", default="results/baseline_reproduction")
    parser.add_argument("--reference", default="results")
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
