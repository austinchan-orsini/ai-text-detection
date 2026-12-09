"""Verify saved predictions, fold contracts and model artifacts directly."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from baseline import GENS
from experiment import balanced_training, sha256, summarize_predictions
from formatting import normalize_formatting


def verify(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["evaluation_split"] == "val" and not manifest["test_evaluated"]
    pred = pd.read_parquet(root / "validation_predictions.parquet")
    assert sha256(manifest["data"]) == manifest["data_sha256"]
    data = pd.read_parquet(manifest["data"], filters=[("split", "!=", "test")])
    data["row_id"] = np.flatnonzero(pd.read_parquet(manifest["data"], columns=["split"]).split != "test")
    by_id = data.set_index("row_id")
    assert set(pred.split) == {"val"}
    assert len(manifest["folds"]) == 8
    for fold in manifest["folds"]:
        g = fold["held_out"]
        assert set(fold["source_generators"]) == set(GENS) - {g}
        assert set(fold["tuning_generators"]) == (set(GENS) - {g}) | {"human"}
        assert fold["n_train_seen"] == fold["n_train_unseen"]
        assert fold["train_class_counts"]["0"] == fold["train_class_counts"]["1"]
        ev = pred[(pred.formatting == fold["formatting"]) & (pred.held_out == g)]
        assert set(ev.generator) == {"human", g}
        assert not ev.row_id.duplicated().any()
        assert ev[["score_seen", "score_unseen"]].notna().all().all()
        assert ev[["score_seen", "score_unseen"]].ge(0).all().all()
        assert ev[["score_seen", "score_unseen"]].le(1).all().all()
        for setting, info in fold["models"].items():
            assert sha256(info["path"]) == info["sha256"]
            model = joblib.load(info["path"])
            assert model.clf.C == fold["chosen_C"]
            training = balanced_training(data, GENS if setting == "seen" else fold["source_generators"], manifest["seed"])
            assert hashlib.sha256(np.sort(training.row_id.to_numpy()).tobytes()).hexdigest() == info["training_row_ids_sha256"]
            sample = ev.groupby("label", group_keys=False).head(10)
            texts = by_id.loc[sample.row_id, "text"]
            if fold["formatting"] == "normalized":
                texts = texts.map(normalize_formatting)
            np.testing.assert_allclose(model.score(texts.tolist()), sample[f"score_{setting}"], atol=1e-12)
            humans = ev[ev.label == 0]
            assert (humans[f"score_{setting}"] >= info["threshold_5fpr"]).mean() <= 0.05
        a = ev.set_index("row_id")
        b = pred[(pred.formatting != fold["formatting"]) & (pred.held_out == g)].set_index("row_id")
        pd.testing.assert_frame_equal(a[["group", "label", "domain"]].sort_index(), b[["group", "label", "domain"]].sort_index())
    results, domains = summarize_predictions(pred)
    pd.testing.assert_frame_equal(results, pd.read_csv(root / "validation_results.csv"), check_exact=False, atol=1e-12)
    pd.testing.assert_frame_equal(domains, pd.read_csv(root / "validation_per_domain.csv"), check_exact=False, atol=1e-12)
    report = {"status": "passed", "folds_checked": 8, "models_checked": 16,
        "prediction_rows_checked": len(pred), "test_evaluated": False,
        "checks": ["target exclusion", "equal budgets", "model hashes and C", "training row hashes", "saved models reproduce sampled scores", "fixed thresholds", "identical evaluation passages", "metrics recalculated from predictions"]}
    (root / "verification.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results/strict_validation")
    print(json.dumps(verify(ap.parse_args().results), indent=2))
