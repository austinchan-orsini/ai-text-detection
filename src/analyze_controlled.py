"""Task 6: failure analysis and figures from saved controlled-validation outputs.

Reads only validation predictions and the cleaned dataset's validation rows.
Produces:
  figure_auroc.png        seen vs unseen AUROC by generator, one panel per feature set
  figure_gap.png          AUROC gap by generator for word / char / combined
  confusion_matrices.md   threshold-0.5 confusion matrices, combined features
  length_cue.csv          how well passage length alone separates human from each generator
  error_examples.md       highest-confidence mistakes of the unseen combined model
  REPORT.md               tables for the report
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ORDER = ["chatgpt", "davinci", "cohere", "dolly"]
NAMES = {"chatgpt": "ChatGPT", "davinci": "Davinci", "cohere": "Cohere", "dolly": "Dolly"}
FEATS = ["word", "char", "combined"]
SEEN, UNSEEN, INK = "#2F6DB5", "#B8501F", "#14213D"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#4A5568", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold"})


def fig_auroc(res, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    x = np.arange(len(ORDER))
    for ax, feat in zip(axes, FEATS):
        r = res[res.features == feat].set_index("generator").loc[ORDER]
        ax.bar(x - 0.2, r.seen_auroc, 0.38, color=SEEN, label="Seen")
        ax.bar(x + 0.2, r.unseen_auroc, 0.38, color=UNSEEN, label="Unseen",
               yerr=[r.unseen_auroc - r.unseen_auroc_ci_low, r.unseen_auroc_ci_high - r.unseen_auroc],
               ecolor=INK, capsize=3)
        ax.set_xticks(x, [NAMES[g] for g in ORDER])
        ax.set_title(f"{feat} features")
        ax.set_ylim(0.8, 1.0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Validation AUROC (axis starts at 0.8)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


def fig_gap(res, path):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(ORDER))
    for i, (feat, color) in enumerate(zip(FEATS, [SEEN, "#E8915F", INK])):
        r = res[res.features == feat].set_index("generator").loc[ORDER]
        ax.bar(x + (i - 1) * 0.27, 100 * r.gap_auroc, 0.26, color=color, label={"word": "Word", "char": "Character", "combined": "Combined"}[feat],
               yerr=[100 * (r.gap_auroc - r.gap_auroc_ci_low), 100 * (r.gap_auroc_ci_high - r.gap_auroc)],
               ecolor="#4A5568", capsize=3)
    ax.set_xticks(x, [NAMES[g] for g in ORDER])
    ax.set_ylabel("Seen − unseen AUROC (points)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


def fig_confusion(res, path, feat="combined"):
    """Threshold-0.5 confusion matrices: rows seen/unseen, columns generators."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("ink", ["#F7F6F1", "#2F6DB5"])
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for j, g in enumerate(ORDER):
        r = res[(res.features == feat) & (res.generator == g)].iloc[0]
        for i, s in enumerate(["seen", "unseen"]):
            m = np.array([[r[f"{s}_tn"], r[f"{s}_fp"]], [r[f"{s}_fn"], r[f"{s}_tp"]]])
            share = m / m.sum(axis=1, keepdims=True)
            ax = axes[i, j]
            ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{m[a, b]:,}\n{100 * share[a, b]:.0f}%", ha="center", va="center",
                            fontsize=12, color="#F7F6F1" if share[a, b] > 0.6 else INK)
            ax.set_xticks([0, 1], ["Human", "AI"])
            ax.set_yticks([0, 1], ["Human", "AI"])
            if i == 0:
                ax.set_title(NAMES[g], fontsize=14, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{s.capitalize()} model\nactual", fontsize=12)
            if i == 1:
                ax.set_xlabel("predicted", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


def confusion_md(res):
    lines = ["# Confusion matrices (combined features, threshold 0.5)", "",
             "Rows: actual label. Columns: predicted label. Human = 0, AI = 1. Validation split.", ""]
    for g in ORDER:
        r = res[(res.features == "combined") & (res.generator == g)].iloc[0]
        for s in ["seen", "unseen"]:
            lines += [f"## {NAMES[g]}, {s} (n = {r.n_eval:,})", "",
                      "| Actual / predicted | Human 0 | AI 1 |", "|---|---:|---:|",
                      f"| Human 0 | {r[f'{s}_tn']:,} | {r[f'{s}_fp']:,} |",
                      f"| AI 1 | {r[f'{s}_fn']:,} | {r[f'{s}_tp']:,} |", "",
                      f"Precision {r[f'{s}_precision']:.3f}, recall {r[f'{s}_recall']:.3f}, F1 {r[f'{s}_f1']:.3f}.", ""]
    return "\n".join(lines)


def length_cue(val):
    rows = []
    for g in ORDER:
        ev = val[(val.label == 0) | (val.generator == g)]
        length = ev.text.str.len()
        auc = roc_auc_score(ev.label, length)
        rows.append({"generator": g, "length_only_auroc": auc, "separability": max(auc, 1 - auc),
                     "median_len_human": float(length[ev.label == 0].median()),
                     "median_len_ai": float(length[ev.label == 1].median()),
                     "share_at_2000_cap_human": float((length[ev.label == 0] >= 2000).mean()),
                     "share_at_2000_cap_ai": float((length[ev.label == 1] >= 2000).mean())})
    return pd.DataFrame(rows)


def examples_md(pred, val, k=3, chars=400):
    text = val.set_index("row_id").text
    lines = ["# Error examples (unseen model, combined features, validation)", "",
             "Highest-confidence mistakes. Observations only; these do not show the model's reasoning.", ""]
    p = pred[pred.features == "combined"]
    for g in ORDER:
        ev = p[p.held_out == g]
        fn = ev[ev.label == 1].nsmallest(k, "score_unseen")
        fp = ev[ev.label == 0].nlargest(k, "score_unseen")
        lines.append(f"## {NAMES[g]} held out")
        for title, df in [("Missed AI passages (lowest AI score)", fn), ("Humans flagged as AI (highest AI score)", fp)]:
            lines += ["", f"### {title}", ""]
            for _, r in df.iterrows():
                snippet = text.loc[r.row_id][:chars].replace("\n", " ")
                lines.append(f"- **{r.domain}**, score {r.score_unseen:.3f} (seen model {r.score_seen:.3f}): {snippet}…")
        lines.append("")
    return "\n".join(lines)


def report_md(res, dom, length):
    def pct(v):
        return f"{100 * v:.1f}"
    lines = ["# Controlled validation results", "",
             "Validation split only. Protocol in PROTOCOL.md. Gap = seen − unseen AUROC, in points (×100), "
             "with 95% paired passage-group bootstrap intervals (1,000 replicates).", "",
             "## AUROC by feature set", "",
             "| Features | Generator | C | Seen | Unseen | Gap (95% CI) | TPR@5%FPR seen | TPR@5%FPR unseen |",
             "|---|---|---:|---:|---:|---|---:|---:|"]
    for feat in FEATS:
        for g in ORDER:
            r = res[(res.features == feat) & (res.generator == g)].iloc[0]
            lines.append(f"| {feat} | {NAMES[g]} | {r.chosen_C:g} | {r.seen_auroc:.4f} | {r.unseen_auroc:.4f} | "
                         f"{pct(r.gap_auroc)} ({pct(r.gap_auroc_ci_low)}–{pct(r.gap_auroc_ci_high)}) | "
                         f"{r.seen_tpr_at_5fpr:.3f} | {r.unseen_tpr_at_5fpr:.3f} |")
    lines += ["", "## Unseen AUROC by domain (combined features)", "",
              "| Domain | " + " | ".join(NAMES[g] for g in ORDER) + " |", "|---|" + "---:|" * len(ORDER)]
    d = dom[dom.features == "combined"]
    for domain in sorted(d.domain.unique()):
        cells = []
        for g in ORDER:
            r = d[(d.domain == domain) & (d.generator == g)].iloc[0]
            cells.append(f"{r.unseen_auroc:.3f} (gap {pct(r.gap_auroc)}, n={r.n_human}+{r.n_ai})")
        lines.append(f"| {domain} | " + " | ".join(cells) + " |")
    lines += ["", "## Length as a cue", "",
              "AUROC of passage length alone (no model) for separating validation humans from each generator.", "",
              "| Generator | Length-only AUROC | Median length human / AI | Share at 2,000-char cap human / AI |",
              "|---|---:|---|---|"]
    for _, r in length.iterrows():
        lines.append(f"| {NAMES[r.generator]} | {r.length_only_auroc:.3f} | {r.median_len_human:.0f} / {r.median_len_ai:.0f} | "
                     f"{r.share_at_2000_cap_human:.2f} / {r.share_at_2000_cap_ai:.2f} |")
    return "\n".join(lines) + "\n"


def main(args):
    run = Path(args.run)
    out = Path(args.out or run)
    out.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(run / "validation_results.csv")
    dom = pd.read_csv(run / "validation_per_domain.csv")
    pred = pd.read_parquet(run / "validation_predictions.parquet")
    val = pd.read_parquet(args.cleaned, filters=[("split", "==", "val")])
    fig_auroc(res, out / "figure_auroc.png")
    fig_gap(res, out / "figure_gap.png")
    fig_confusion(res, out / "figure_confusion.png")
    (out / "confusion_matrices.md").write_text(confusion_md(res), encoding="utf-8")
    length = length_cue(val)
    length.to_csv(out / "length_cue.csv", index=False)
    (out / "error_examples.md").write_text(examples_md(pred, val), encoding="utf-8")
    (out / "REPORT.md").write_text(report_md(res, dom, length), encoding="utf-8")
    print(f"Wrote analysis outputs to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="results/controlled_validation")
    ap.add_argument("--cleaned", default="data/m4_subset_cleaned.parquet")
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
