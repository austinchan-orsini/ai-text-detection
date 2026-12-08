"""Compare completed reproduction outputs and write labeled confusion matrices."""
import argparse
import json
from pathlib import Path

import pandas as pd


def compare(old, new, path=""):
    if isinstance(old, dict):
        assert old.keys() == new.keys(), path
        return [r for key in old for r in compare(old[key], new[key], f"{path}/{key}")]
    if isinstance(old, list):
        assert len(old) == len(new), path
        return [r for i, (a, b) in enumerate(zip(old, new)) for r in compare(a, b, f"{path}/{i}")]
    if isinstance(old, (int, float)):
        return [{"field": path, "original": old, "reproduced": new, "absolute_difference": abs(old-new)}]
    return [] if old == new else [{"field": path, "original": old, "reproduced": new}]


def main(args):
    out = Path(args.out)
    differences = compare(json.loads((Path(args.reference) / "baseline_extras.json").read_text()),
                          json.loads((out / "baseline_extras.json").read_text()))
    (out / "extras_comparison.json").write_text(json.dumps(differences, indent=2) + "\n")
    old = pd.read_csv(Path(args.reference) / "baseline_results.csv").set_index("generator")
    new = pd.read_csv(out / "baseline_results.csv").set_index("generator")
    lines = ["# Original baseline reproduction", "",
             "Validation only. Original all-generator tuning and punctuation-spacing artifacts are retained.",
             "This is not the cleaned, controlled experiment. See environment.json for versions, hashes, and the training command.", "",
             "## AUROC comparison", "",
             "| Generator | Original seen | Reproduced seen | Original unseen | Reproduced unseen | Reproduced gap |",
             "|---|---:|---:|---:|---:|---:|"]
    for g in new.index:
        lines.append(f"| {g} | {old.loc[g, 'seen_auroc']:.6f} | {new.loc[g, 'seen_auroc']:.6f} | "
                     f"{old.loc[g, 'unseen_auroc']:.6f} | {new.loc[g, 'unseen_auroc']:.6f} | {new.loc[g, 'gap_auroc']:.6f} |")
    lines.extend(["", "## Confusion matrices", "",
                  "Threshold: score >= 0.5 predicts AI. Labels: human = 0, AI = 1.",
                  "Rows are actual labels; columns are predicted labels. Each paired setting uses identical validation rows.", ""])
    matrices = pd.read_csv(out / "confusion_matrices.csv")
    for r in matrices.itertuples():
        assert r.tn + r.fp + r.fn + r.tp == r.n_eval
        lines.extend([f"### {r.generator}: {r.setting}", "", f"Evaluation passages: {r.n_eval}.", "",
                      "| Actual / predicted | Human 0 | AI 1 |", "|---|---:|---:|",
                      f"| Human 0 | {r.tn} | {r.fp} |", f"| AI 1 | {r.fn} | {r.tp} |", ""])
    lines.extend(["## Reproduction checks", "",
                  "The runner verified that saved predictions reproduce its aggregate metrics, seen and unseen evaluation row identities match, and reference file hashes are unchanged.",
                  "Numeric table differences are in comparison.json. JSON values and any changed feature names or example text are compared in extras_comparison.json.",
                  "The original environment was not recorded, so numerical differences cannot be attributed to a specific package change from these outputs alone.", ""])
    (out / "REPORT.md").write_text("\n".join(lines))
    print(new[["seen_auroc", "unseen_auroc", "gap_auroc"]].to_string())
    print(matrices.to_string(index=False))
    print("Changed nonnumeric extras:", sum("absolute_difference" not in r for r in differences))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/baseline_reproduction")
    parser.add_argument("--reference", default="results")
    main(parser.parse_args())
