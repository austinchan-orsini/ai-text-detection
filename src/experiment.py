"""Strict leave-one-generator-out validation and saved, auditable models.

For each held-out generator, select C using only the other generators'
validation data, then use that C for BOTH models in the comparison.
No test predictions or test metrics are produced here.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from baseline import GENS, TfidfLR
from formatting import normalize_formatting
from metrics import all_metrics

CS = [0.3, 1.0, 3.0, 10.0]
VARIANTS = ["original", "normalized"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def environment():
    return {"python": platform.python_version(), **{
        name: importlib.metadata.version(name)
        for name in ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "joblib"]
    }}


def balanced_training(df, gens, seed, n_human=None):
    """Use the same humans and an exact 50:50 class budget in every fold."""
    humans = df[(df.split == "train") & (df.label == 0)]
    # Divisibility by 3 and 4 makes every generator's budget an integer.
    multiple = math.lcm(len(GENS), len(GENS) - 1)
    n = len(humans) // multiple * multiple if n_human is None else n_human
    if n <= 0 or n % len(gens):
        raise ValueError("Human budget must be positive and divisible by generator count")
    parts = [humans.sample(n=n, random_state=seed)]
    for g in gens:
        pool = df[(df.split == "train") & (df.generator == g)]
        parts.append(pool.sample(n=n // len(gens), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed)


def source_validation(df, held_out):
    return df[(df.split == "val") & (df.generator != held_out)]


def select_c(model, x_train, y_train, x_val, val):
    scores, best, best_clf = {}, -np.inf, None
    for c in CS:
        model.clf.set_params(C=c)
        model.clf.fit(x_train, y_train)
        pred = model.clf.predict_proba(x_val)[:, 1]
        # Each source generator receives the same weight despite class imbalance.
        per_gen = []
        for g in GENS:
            if g not in set(val.generator):
                continue
            mask = ((val.label == 0) | (val.generator == g)).to_numpy()
            per_gen.append(all_metrics(val.label.to_numpy()[mask], pred[mask])["auroc"])
        scores[str(c)] = float(np.mean(per_gen))
        if scores[str(c)] > best:
            best, best_clf, chosen = scores[str(c)], copy.deepcopy(model.clf), c
    model.clf = best_clf
    return chosen, scores


def threshold_at_5fpr(human_scores):
    """Validation-only conservative threshold, robust to tied scores."""
    scores = np.sort(np.asarray(human_scores))[::-1]
    k = int(np.floor(0.05 * len(scores)))
    return float(np.nextafter(scores[k], np.inf))


def fixed_rates(y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    pred = scores >= threshold
    return {"tpr_fixed": float(pred[y == 1].mean()), "fpr_fixed": float(pred[y == 0].mean())}


def summarize_predictions(predictions):
    rows, domains = [], []
    for (variant, g), ev in predictions.groupby(["formatting", "held_out"]):
        row = {"formatting": variant, "generator": g, "n_eval": len(ev)}
        for setting in ["seen", "unseen"]:
            scores = ev[f"score_{setting}"]
            metrics = all_metrics(ev.label, scores)
            metrics.update(fixed_rates(ev.label, scores, ev[f"threshold_{setting}"].iloc[0]))
            row.update({f"{setting}_{k}": v for k, v in metrics.items()})
        row["gap_auroc"] = row["seen_auroc"] - row["unseen_auroc"]
        rows.append(row)
        for d, sub in ev.groupby("domain"):
            if sub.label.nunique() != 2:
                continue
            domains.append({"formatting": variant, "generator": g, "domain": d,
                **{f"{s}_auroc": all_metrics(sub.label, sub[f"score_{s}"])["auroc"] for s in ["seen", "unseen"]}})
    return pd.DataFrame(rows), pd.DataFrame(domains)


def main(args):
    out, model_dir = Path(args.out), Path(args.models)
    if (out / "manifest.json").exists():
        raise FileExistsError("Validation run already complete. Use a new output directory for a new experiment.")
    out.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    # Read dev partitions only, preventing test content from entering training.
    df = pd.read_parquet(args.data, filters=[("split", "!=", "test")])
    df["row_id"] = np.flatnonzero(pd.read_parquet(args.data, columns=["split"]).split != "test")
    if df.groupby("group").split.nunique().max() != 1:
        raise ValueError("Prompt group leakage")
    manifest = {"data": str(args.data), "data_sha256": sha256(args.data), "seed": args.seed,
        "environment": environment(), "evaluation_split": "val", "test_evaluated": False,
        "selection": "source-only macro AUROC, same C within seen/unseen pair", "folds": []}
    predictions = []
    for variant in VARIANTS:
        frame = df.copy()
        if variant == "normalized":
            frame["text"] = frame.text.map(normalize_formatting)
        if (frame.groupby("text").split.nunique() > 1).any():
            raise ValueError("Text leakage across dev splits")
        seen_train = balanced_training(frame, GENS, args.seed)
        seen_base = TfidfLR(seed=args.seed)
        print(f"{variant}: vectorizing seen training", flush=True)
        seen_x = seen_base._x(seen_train.text.tolist(), fit=True)
        seen_models = {}
        for g in GENS:
            sources = [s for s in GENS if s != g]
            train = balanced_training(frame, sources, args.seed)
            val = source_validation(frame, g)
            assert g not in set(train.generator) and g not in set(val.generator)
            assert len(train) == len(seen_train)
            assert set(train.loc[train.label == 0, "row_id"]) == set(seen_train.loc[seen_train.label == 0, "row_id"])
            unseen = TfidfLR(seed=args.seed)
            print(f"{variant}/{g}: vectorizing source-only train/validation", flush=True)
            x = unseen._x(train.text.tolist(), fit=True)
            xv = unseen._x(val.text.tolist())
            chosen, search = select_c(unseen, x, train.label.to_numpy(), xv, val)
            del x, xv
            if chosen not in seen_models:
                seen_base.clf.set_params(C=chosen)
                seen_base.clf.fit(seen_x, seen_train.label.to_numpy())
                seen_models[chosen] = copy.deepcopy(seen_base.clf)
            seen_base.clf = copy.deepcopy(seen_models[chosen])
            ev = frame[(frame.split == "val") & ((frame.label == 0) | (frame.generator == g))].copy()
            ev["score_seen"] = seen_base.score(ev.text.tolist())
            ev["score_unseen"] = unseen.score(ev.text.tolist())
            fold = {"formatting": variant, "held_out": g, "source_generators": sources,
                "chosen_C": chosen, "C_search_source_macro_auroc": search,
                "n_train_seen": len(seen_train), "n_train_unseen": len(train),
                "train_class_counts": {str(k): int(v) for k, v in train.label.value_counts().items()},
                "tuning_generators": sorted(val.generator.unique().tolist()), "models": {}}
            for setting, model in [("seen", seen_base), ("unseen", unseen)]:
                threshold = threshold_at_5fpr(ev.loc[ev.label == 0, f"score_{setting}"])
                ev[f"threshold_{setting}"] = threshold
                model_path = model_dir / f"{variant}_{g}_{setting}.joblib"
                joblib.dump(model, model_path, compress=3)
                fold["models"][setting] = {"path": str(model_path), "sha256": sha256(model_path),
                    "threshold_5fpr": threshold, "top_features": model.top_features(),
                    "training_row_ids_sha256": hashlib.sha256(np.sort((seen_train if setting == "seen" else train).row_id.to_numpy()).tobytes()).hexdigest()}
            manifest["folds"].append(fold)
            ev["formatting"], ev["held_out"] = variant, g
            predictions.append(ev.drop(columns="text"))
            # Keep progress after each fold without marking an incomplete run frozen.
            (out / "progress.json").write_text(json.dumps(manifest, indent=2))
            pd.concat(predictions).to_parquet(out / "validation_predictions.parquet", index=False)
            print(f"{variant}/{g}: C={chosen}, source macro AUROC={max(search.values()):.4f}", flush=True)
        del seen_x
    pred = pd.concat(predictions)
    results, domains = summarize_predictions(pred)
    results.to_csv(out / "validation_results.csv", index=False)
    domains.to_csv(out / "validation_per_domain.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/m4_subset.parquet")
    ap.add_argument("--out", default="results/strict_validation")
    ap.add_argument("--models", default="models/strict")
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
