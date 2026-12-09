"""Controlled leave-one-generator-out comparison with a word/char feature ablation.

Protocol (see PROTOCOL.md):
  * Text: punctuation-spacing cleanup (src/formatting.py), applied to every
    passage identically, written to a separate cleaned dataset. The original
    dataset and split assignments are unchanged.
  * Features: word-only, char-only, or combined TF-IDF (same settings as the
    original baseline).
  * Training: identical human passages in every training set and exactly
    balanced classes; seen = 4 generators, unseen = the 3 source generators.
  * Tuning: for target generator g, C is chosen from CS by macro AUROC on
    validation data from the source generators only (g excluded). The same C
    is used for the seen and unseen models of that pair.
  * Evaluation: validation humans + validation passages of g, identical rows
    for seen and unseen models and for every feature configuration.
No test predictions or test metrics are produced here.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from baseline import GENS, TfidfLR
from experiment import (balanced_training, environment, fixed_rates, select_c, sha256,
                        source_validation, threshold_at_5fpr)
import experiment
from formatting import normalize_formatting
from metrics import all_metrics
from uncertainty import paired_group_bootstrap

CS = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
FEATURES = ["word", "char", "combined"]


class FeatureLR(TfidfLR):
    """TfidfLR restricted to word, char or combined TF-IDF features."""

    def __init__(self, features="combined", C=1.0, seed=42):
        super().__init__(C, seed)
        if features not in FEATURES:
            raise ValueError(f"Unknown feature configuration: {features}")
        self.features = features

    def _vectorizers(self):
        return {"word": [self.word], "char": [self.char],
                "combined": [self.word, self.char]}[self.features]

    def _x(self, texts, fit=False):
        mats = [v.fit_transform(texts) if fit else v.transform(texts) for v in self._vectorizers()]
        return hstack(mats).tocsr()

    def top_features(self, k=15):
        names = np.concatenate([[f"{'w' if v is self.word else 'c'}:" + n for n in v.get_feature_names_out()]
                                for v in self._vectorizers()])
        w = self.clf.coef_[0]
        o = np.argsort(w)
        return {"machine": [(names[i], round(float(w[i]), 2)) for i in o[::-1][:k]],
                "human": [(names[i], round(float(w[i]), 2)) for i in o[:k]]}


def clean_dataset(data_path, cleaned_path):
    """Write the cleaned dataset and check that cleanup creates no duplicates.

    Collision policy: any normalized text appearing more than once (in any
    split, including test, which is read here for this structural check only)
    aborts the run. The original audit found no duplicates, so no removals are
    needed; if this ever fails, resolve collisions without looking at scores.
    """
    df = pd.read_parquet(data_path)
    df["row_id"] = np.arange(len(df))
    df["text_original"] = df.text
    df["text"] = df.text.map(normalize_formatting)
    dup = df.text.duplicated(keep=False)
    audit = {"rows": len(df), "changed_by_cleanup": int((df.text != df.text_original).sum()),
             "changed_by_label": {str(k): float(v) for k, v in
                                  (df.text != df.text_original).groupby(df.label).mean().items()},
             "duplicate_rows_after_cleanup": int(dup.sum()),
             "cross_split_duplicate_texts": int((df[dup].groupby("text").split.nunique() > 1).sum())}
    if dup.any():
        raise ValueError(f"Cleanup created duplicate texts: {audit}")
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns="text_original").to_parquet(cleaned_path, index=False)
    return audit


def confusion(y, scores, threshold=0.5):
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0))}


def summarize(pred, n_boot, seed):
    rows, domains = [], []
    for (feat, g), ev in pred.groupby(["features", "held_out"], sort=False):
        row = {"features": feat, "generator": g, "chosen_C": ev.chosen_C.iloc[0], "n_eval": len(ev),
               "n_human": int((ev.label == 0).sum()), "n_ai": int((ev.label == 1).sum())}
        for s in ["seen", "unseen"]:
            m = all_metrics(ev.label, ev[f"score_{s}"])
            m.update(confusion(ev.label, ev[f"score_{s}"]))
            m.update(fixed_rates(ev.label, ev[f"score_{s}"], ev[f"threshold_{s}"].iloc[0]))
            row.update({f"{s}_{k}": v for k, v in m.items()})
        row["gap_auroc"] = row["seen_auroc"] - row["unseen_auroc"]
        row.update(paired_group_bootstrap(ev, n_boot, seed))
        rows.append(row)
        for d, sub in ev.groupby("domain"):
            if sub.label.nunique() != 2:
                continue
            dr = {"features": feat, "generator": g, "domain": d, "n_human": int((sub.label == 0).sum()),
                  "n_ai": int((sub.label == 1).sum()), "n_groups": int(sub.group.nunique()),
                  **{f"{s}_auroc": all_metrics(sub.label, sub[f"score_{s}"])["auroc"] for s in ["seen", "unseen"]}}
            dr["gap_auroc"] = dr["seen_auroc"] - dr["unseen_auroc"]
            dr.update(paired_group_bootstrap(sub, n_boot, seed))
            domains.append(dr)
    return pd.DataFrame(rows), pd.DataFrame(domains)


def run(args):
    out, model_dir = Path(args.out), Path(args.models)
    if (out / "manifest.json").exists():
        raise FileExistsError("Run already complete. Use a new --out directory.")
    out.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    experiment.CS = args.cs  # select_c reads the module-level grid
    cleaned = Path(args.cleaned)
    audit = clean_dataset(args.data, cleaned)
    (out / "cleanup_audit.json").write_text(json.dumps(audit, indent=2))
    print("cleanup audit:", audit, flush=True)

    # Read dev partitions only for everything that follows.
    df = pd.read_parquet(cleaned, filters=[("split", "!=", "test")])
    if df.groupby("group").split.nunique().max() != 1:
        raise ValueError("Prompt group leakage")
    n_human = args.n_human
    manifest = {"data": str(args.data), "data_sha256": sha256(args.data), "cleaned": str(cleaned),
                "cleaned_sha256": sha256(cleaned), "seed": args.seed, "C_grid": args.cs,
                "features": args.features, "environment": environment(), "evaluation_split": "val",
                "test_evaluated": False, "n_human": n_human,
                "selection": "source-only macro AUROC over source generators; same C for seen/unseen pair",
                "folds": []}
    predictions = []
    seen_train = balanced_training(df, GENS, args.seed, n_human)
    for feat in args.features:
        seen_base = FeatureLR(feat, seed=args.seed)
        print(f"{feat}: vectorizing seen training ({len(seen_train)} rows)", flush=True)
        seen_x = seen_base._x(seen_train.text.tolist(), fit=True)
        seen_models = {}
        for g in GENS:
            sources = [s for s in GENS if s != g]
            train = balanced_training(df, sources, args.seed, n_human)
            val = source_validation(df, g)
            assert g not in set(train.generator) and g not in set(val.generator)
            assert len(train) == len(seen_train)
            assert (train.label == 1).sum() == (train.label == 0).sum()
            assert set(train.loc[train.label == 0, "row_id"]) == set(seen_train.loc[seen_train.label == 0, "row_id"])
            unseen = FeatureLR(feat, seed=args.seed)
            x = unseen._x(train.text.tolist(), fit=True)
            xv = unseen._x(val.text.tolist())
            chosen, search = select_c(unseen, x, train.label.to_numpy(), xv, val)
            del x, xv
            if chosen not in seen_models:
                seen_base.clf.set_params(C=chosen)
                seen_base.clf.fit(seen_x, seen_train.label.to_numpy())
                seen_models[chosen] = copy.deepcopy(seen_base.clf)
            seen_base.clf = copy.deepcopy(seen_models[chosen])
            ev = df[(df.split == "val") & ((df.label == 0) | (df.generator == g))].copy()
            ev["score_seen"] = seen_base.score(ev.text.tolist())
            ev["score_unseen"] = unseen.score(ev.text.tolist())
            fold = {"features": feat, "held_out": g, "source_generators": sources, "chosen_C": chosen,
                    "C_search_source_macro_auroc": search, "n_train": len(train),
                    "train_counts_seen": {str(k): int(v) for k, v in seen_train.generator.value_counts().items()},
                    "train_counts_unseen": {str(k): int(v) for k, v in train.generator.value_counts().items()},
                    "tuning_generators": sorted(val.generator.unique().tolist()),
                    "eval_row_ids_sha256": hashlib.sha256(np.sort(ev.row_id.to_numpy()).tobytes()).hexdigest(),
                    "models": {}}
            for setting, model, tr in [("seen", seen_base, seen_train), ("unseen", unseen, train)]:
                threshold = threshold_at_5fpr(ev.loc[ev.label == 0, f"score_{setting}"])
                ev[f"threshold_{setting}"] = threshold
                path = model_dir / f"{feat}_{g}_{setting}.joblib"
                joblib.dump(model, path, compress=3)
                fold["models"][setting] = {"path": str(path), "sha256": sha256(path),
                    "threshold_5fpr": threshold, "top_features": model.top_features(),
                    "training_row_ids_sha256": hashlib.sha256(np.sort(tr.row_id.to_numpy()).tobytes()).hexdigest()}
            manifest["folds"].append(fold)
            ev["features"], ev["held_out"], ev["chosen_C"] = feat, g, chosen
            predictions.append(ev.drop(columns="text"))
            (out / "progress.json").write_text(json.dumps(manifest, indent=2))
            pd.concat(predictions).to_parquet(out / "validation_predictions.parquet", index=False)
            print(f"{feat}/{g}: C={chosen} search={ {k: round(v, 4) for k, v in search.items()} }", flush=True)
        del seen_x
    pred = pd.concat(predictions)
    # Every feature configuration and both settings must score identical rows.
    ids = pred.groupby(["held_out", "features"]).row_id.apply(lambda s: tuple(sorted(s)))
    assert all(ids.loc[g].nunique() == 1 for g in GENS if g in ids.index.get_level_values(0))
    results, domains = summarize(pred, args.bootstrap, args.seed)
    results.to_csv(out / "validation_results.csv", index=False)
    domains.to_csv(out / "validation_per_domain.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "progress.json").unlink(missing_ok=True)
    cols = ["features", "generator", "chosen_C", "seen_auroc", "unseen_auroc", "gap_auroc",
            "gap_auroc_ci_low", "gap_auroc_ci_high"]
    print(results[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/m4_subset.parquet")
    ap.add_argument("--cleaned", default="data/m4_subset_cleaned.parquet")
    ap.add_argument("--out", default="results/controlled_validation")
    ap.add_argument("--models", default="models/controlled")
    ap.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    ap.add_argument("--cs", nargs="+", type=float, default=CS)
    ap.add_argument("--n-human", type=int, default=None,
                    help="Human training budget (divisible by 12); default uses all available")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    run(ap.parse_args())
