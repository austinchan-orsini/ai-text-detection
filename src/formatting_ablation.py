"""Reproduce the checkpoint protocol on identical original/normalized passages.

This isolates the formatting change before correcting tuning in step 2.
All results are validation only. Historical results are never overwritten.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from baseline import main as run_baseline
from formatting import normalize_formatting


def main(args):
    data = pd.read_parquet(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clean = data.copy()
    clean["text"] = clean.text.map(normalize_formatting)
    # Audit only train/validation text. The existing split column routes test
    # records without evaluating their contents or outcomes.
    dev = data[data.split != "test"].copy()
    dev["normalized"] = dev.text.map(normalize_formatting)
    report = {
        "changed_dev_rows": int((dev.text != dev.normalized).sum()),
        "by_label": dev.assign(changed=dev.text != dev.normalized).groupby("label").changed.agg(["sum", "count"]).to_dict(),
        "normalized_dev_texts_crossing_splits": int((dev.groupby("normalized").split.nunique() > 1).sum()),
        "groups_crossing_splits": int((data.groupby("group").split.nunique() > 1).sum()),
        "test_evaluated": False,
    }
    (out / "formatting_audit.json").write_text(json.dumps(report, indent=2))
    if report["normalized_dev_texts_crossing_splits"] or report["groups_crossing_splits"]:
        raise ValueError("Split leakage found. Inspect formatting_audit.json before training.")
    for name, frame in [("original", data), ("normalized", clean)]:
        path = out / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        run_baseline(argparse.Namespace(data=path, out=out / name, seed=args.seed))
    frames = []
    for name in ["original", "normalized"]:
        frame = pd.read_csv(out / name / "baseline_results.csv")
        frame.insert(0, "formatting", name)
        frames.append(frame)
    pd.concat(frames).to_csv(out / "comparison.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/m4_subset.parquet")
    ap.add_argument("--out", default="results/formatting_ablation")
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
