"""Task 7: freeze the controlled method, then evaluate it once on the test split.

  python src/final_test_controlled.py freeze
  python src/final_test_controlled.py evaluate

`freeze` records every model hash, the chosen C values, the validation 5% FPR
thresholds and the analysis plan. `evaluate` checks every hash against that
record, scores the cleaned test split, and refuses to run twice into the same
directory. Thresholds are not refit on test.

Disclosure: an earlier pipeline (main, commit 8030282) was evaluated on this
test split on 2026-12-08. Report that alongside these results.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

import __main__
from controlled import FeatureLR, summarize
from experiment import sha256

# Models were pickled by `python src/controlled.py`, so they reference
# __main__.FeatureLR; make that name resolvable when loading them here.
__main__.FeatureLR = FeatureLR

ANALYSIS_PLAN = {
    "primary": "combined word + char TF-IDF + LR on cleaned text: seen − unseen test AUROC gap per generator",
    "secondary": ["word-only TF-IDF + LR", "char-only TF-IDF + LR"],
    "metrics": ["AUROC", "TPR at 5% FPR (ROC-based)", "accuracy, F1, precision, recall and confusion matrix at 0.5",
                "TPR and observed FPR at the frozen validation 5% FPR threshold"],
    "uncertainty": "paired passage-group bootstrap, 95% percentile, 1000 replicates, seed 42, conditional on fitted models",
    "evaluation_sets": "test humans plus test passages of the held-out generator, identical for seen/unseen and all feature sets",
    "single_use": "run once; no model, threshold or preprocessing changes afterwards",
    "prior_test_use": "an earlier pipeline (main, commit 8030282) was evaluated on this test split on 2026-12-08",
}


def freeze(args):
    out = Path(args.record)
    if out.exists():
        raise FileExistsError(f"{out} already exists; the method is already frozen.")
    run = Path(args.run)
    manifest = json.loads((run / "manifest.json").read_text())
    assert not manifest["test_evaluated"]
    assert sha256(manifest["cleaned"]) == manifest["cleaned_sha256"], "Cleaned data changed since validation"
    folds = []
    for fold in manifest["folds"]:
        for info in fold["models"].values():
            assert sha256(info["path"]) == info["sha256"], info["path"]
        folds.append({"features": fold["features"], "held_out": fold["held_out"], "chosen_C": fold["chosen_C"],
                      **{f"{s}_model": {k: i[k] for k in ["path", "sha256", "threshold_5fpr"]}
                         for s, i in fold["models"].items()}})
    record = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "validation_run": str(run), "validation_manifest_sha256": sha256(run / "manifest.json"),
              "cleaned": manifest["cleaned"], "cleaned_sha256": manifest["cleaned_sha256"],
              "seed": manifest["seed"], "analysis_plan": ANALYSIS_PLAN, "folds": folds}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))
    print(f"Frozen {len(folds)} folds to {out} (sha256 {sha256(out)})")


def evaluate(args):
    out = Path(args.out)
    if (out / "test_results.csv").exists():
        raise FileExistsError("Test evaluation already ran into this directory.")
    record_path = Path(args.record)
    frozen = json.loads(record_path.read_text())
    assert sha256(frozen["cleaned"]) == frozen["cleaned_sha256"], "Cleaned data changed since freezing"
    data = pd.read_parquet(frozen["cleaned"])
    test = data[data.split == "test"].copy()
    cache, predictions = {}, []
    for fold in frozen["folds"]:
        g = fold["held_out"]
        ev = test[(test.label == 0) | (test.generator == g)].copy()
        for setting in ["seen", "unseen"]:
            info = fold[f"{setting}_model"]
            if info["path"] not in cache:
                assert sha256(info["path"]) == info["sha256"], info["path"]
                print(f"scoring test with {info['path']}", flush=True)
                model = joblib.load(info["path"])
                cache[info["path"]] = pd.Series(model.score(test.text.tolist()), index=test.index)
            ev[f"score_{setting}"] = cache[info["path"]].loc[ev.index].to_numpy()
            ev[f"threshold_{setting}"] = info["threshold_5fpr"]
        ev["features"], ev["held_out"], ev["chosen_C"] = fold["features"], g, fold["chosen_C"]
        predictions.append(ev.drop(columns="text"))
    pred = pd.concat(predictions)
    out.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out / "test_predictions.parquet", index=False)
    results, domains = summarize(pred, args.bootstrap, args.seed)
    results.to_csv(out / "test_results.csv", index=False)
    domains.to_csv(out / "test_per_domain.csv", index=False)
    (out / "test_manifest.json").write_text(json.dumps({
        "freeze_record": str(record_path), "freeze_sha256": sha256(record_path),
        "cleaned_sha256": frozen["cleaned_sha256"], "test_rows": len(test), "prediction_rows": len(pred),
        "bootstrap_samples": args.bootstrap, "seed": args.seed,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prior_test_use": ANALYSIS_PLAN["prior_test_use"]}, indent=2))
    cols = ["features", "generator", "seen_auroc", "unseen_auroc", "gap_auroc", "gap_auroc_ci_low", "gap_auroc_ci_high"]
    print(results[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["freeze", "evaluate"])
    ap.add_argument("--run", default="results/controlled_validation")
    ap.add_argument("--record", default="results/controlled_test/frozen_method.json")
    ap.add_argument("--out", default="results/controlled_test")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    freeze(args) if args.command == "freeze" else evaluate(args)
