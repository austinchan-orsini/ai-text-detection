"""Paired prompt-group bootstrap, conditional on the fitted models.

All passages in a sampled prompt group receive the same multiplicity, and
seen/unseen scores use identical bootstrap weights. This captures evaluation
sampling uncertainty, not retraining or seed variation.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def paired_group_bootstrap(ev, n_boot=1000, seed=42):
    _, inverse = np.unique(ev.group.to_numpy(), return_inverse=True)
    n_groups = int(inverse.max()) + 1
    y = ev.label.to_numpy()
    seen, unseen = ev.score_seen.to_numpy(), ev.score_unseen.to_numpy()
    rng = np.random.RandomState(seed)
    estimates = []
    for _ in range(n_boot):
        counts = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups))
        weights = counts[inverse]
        if weights[y == 0].sum() == 0 or weights[y == 1].sum() == 0:
            continue
        a = roc_auc_score(y, seen, sample_weight=weights)
        b = roc_auc_score(y, unseen, sample_weight=weights)
        estimates.append([a, b, a - b])
    if not estimates:
        raise ValueError("No bootstrap sample contained both labels")
    intervals = np.quantile(estimates, [0.025, 0.975], axis=0)
    return {"n_groups": n_groups, "bootstrap_samples": len(estimates), **{
        f"{name}_ci_{bound}": float(intervals[i, j])
        for j, name in enumerate(["seen_auroc", "unseen_auroc", "gap_auroc"])
        for i, bound in enumerate(["low", "high"])
    }}


def confidence_intervals(pred, n_boot=1000, seed=42):
    return pd.DataFrame([
        {"formatting": variant, "generator": g, **paired_group_bootstrap(ev, n_boot, seed)}
        for (variant, g), ev in pred.groupby(["formatting", "held_out"])
    ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    result = confidence_intervals(pd.read_parquet(args.predictions), args.bootstrap, args.seed)
    result.to_csv(args.out, index=False)
    print(result.round(4).to_string(index=False))
