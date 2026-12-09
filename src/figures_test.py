"""Figures for the single controlled test evaluation.

Reads saved validation and test outputs only; scores nothing.

  val_vs_test.png    combined-feature gap per generator, validation vs test, 95% CIs
  test_tpr.png       AI caught on test at the frozen validation 5%-FPR thresholds
  test_domain.png    test gap on arXiv vs the other three domains (combined)
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures_controlled import BODY, INK, LIGHT, NAMES, ORDER, PAPER, PAPER2, SEEN, UNSEEN, save


def val_vs_test(val, test, path, bg):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(ORDER))
    for off, df, color, label in [(-0.17, val, SEEN, "Validation"), (0.17, test, UNSEEN, "Test (run once)")]:
        c = df[df.features == "combined"].set_index("generator").loc[ORDER]
        y = 100 * c.gap_auroc
        err = [y - 100 * c.gap_auroc_ci_low, 100 * c.gap_auroc_ci_high - y]
        ax.bar(x + off, y, width=0.32, color=color, label=label)
        ax.errorbar(x + off, y, yerr=err, fmt="none", ecolor=INK, capsize=4, lw=1.3)
        for xi, yi, hi in zip(x + off, y, 100 * c.gap_auroc_ci_high):
            ax.text(xi, hi + 0.12, f"{yi:.1f}", ha="center", va="bottom", color=INK, fontsize=11)
    ax.set_xticks(x, [NAMES[g] for g in ORDER])
    ax.set_ylabel("AUROC gap, seen − unseen (points)")
    ax.set_ylim(0, 7.5)
    ax.legend(frameon=False, loc="upper left")
    save(fig, path, bg)


def test_tpr(test, path, bg):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    c = test[test.features == "combined"].set_index("generator").loc[ORDER]
    y = np.arange(len(ORDER))[::-1]
    for yi, g in zip(y, ORDER):
        s, u = 100 * c.loc[g, "seen_tpr_fixed"], 100 * c.loc[g, "unseen_tpr_fixed"]
        ax.annotate("", xy=(u, yi), xytext=(s, yi), arrowprops=dict(arrowstyle="->", color=BODY, lw=1.5))
        ax.scatter([s], [yi], s=120, color=SEEN, zorder=3, label="Seen" if g == "chatgpt" else None)
        ax.scatter([u], [yi], s=120, color=UNSEEN, zorder=3, label="Unseen" if g == "chatgpt" else None)
        ax.text(s + 1.2, yi + 0.18, f"{s:.0f}%", color=SEEN, fontsize=12)
        ax.text(u - 1.2, yi + 0.18, f"{u:.0f}%", color=UNSEEN, fontsize=12, ha="right")
    ax.set_yticks(y, [NAMES[g] for g in ORDER])
    ax.set_xlim(55, 102)
    ax.set_xlabel("Test AI passages caught at the frozen validation threshold (%)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, path, bg)


def test_domain(dom, path, bg):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    c = dom[dom.features == "combined"]
    x = np.arange(len(ORDER))
    arxiv = c[c.domain == "arxiv"].set_index("generator").loc[ORDER]
    rest = c[c.domain != "arxiv"].groupby("generator").gap_auroc.agg(["min", "max"]).loc[ORDER]
    ax.bar(x - 0.17, 100 * arxiv.gap_auroc, width=0.32, color=UNSEEN, label="arXiv")
    ax.errorbar(x - 0.17, 100 * arxiv.gap_auroc,
                yerr=[100 * (arxiv.gap_auroc - arxiv.gap_auroc_ci_low), 100 * (arxiv.gap_auroc_ci_high - arxiv.gap_auroc)],
                fmt="none", ecolor=INK, capsize=4, lw=1.3)
    ax.bar(x + 0.17, 100 * rest["max"], width=0.32, color=LIGHT, label="Worst other domain")
    for xi, v, hi in zip(x - 0.17, 100 * arxiv.gap_auroc, 100 * arxiv.gap_auroc_ci_high):
        ax.text(xi, hi + 0.3, f"{v:.1f}", ha="center", va="bottom", color=INK, fontsize=11)
    for xi, v in zip(x + 0.17, 100 * rest["max"]):
        ax.text(xi, v + 0.5, f"{v:.1f}", ha="center", color=INK, fontsize=11)
    ax.set_xticks(x, [NAMES[g] for g in ORDER])
    ax.set_ylabel("Test AUROC gap (points)")
    ax.set_ylim(0, 24.5)
    ax.legend(frameon=False, loc="upper left")
    save(fig, path, bg)


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    val = pd.read_csv(Path(args.val) / "validation_results.csv")
    test = pd.read_csv(Path(args.test) / "test_results.csv")
    dom = pd.read_csv(Path(args.test) / "test_per_domain.csv")
    val_vs_test(val, test, out / "val_vs_test.png", PAPER)
    test_tpr(test, out / "test_tpr.png", PAPER2)
    test_domain(dom, out / "test_domain.png", PAPER)
    print(f"Wrote figures to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val", default="results/controlled_validation")
    ap.add_argument("--test", default="results/controlled_test")
    ap.add_argument("--out", default="results/controlled_test/figures")
    main(ap.parse_args())
