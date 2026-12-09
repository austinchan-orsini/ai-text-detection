"""Presentation and report figures from saved controlled-validation outputs.

One figure per protocol change plus extra views of the results. Reads only
saved validation outputs, the original baseline reproduction and the
train/validation rows of the original and cleaned datasets.

  fix1_tuning.png       source-only C search per held-out generator (combined)
  fix2_cleanup.png      share of passages changed by punctuation cleanup, by source
  fix3_cgrid.png        source-only AUROC vs C by feature set; old grid edge at 10
  fix4_training.png     training-set composition, seen vs each unseen setting
  fix5_uncertainty.png  gaps with 95% CIs, generator level and arXiv vs rest
  before_after.png      original baseline gap vs controlled gap (combined)
  roc.png               ROC curves seen vs unseen, low-FPR region
  scores.png            unseen-model score distributions, humans vs held-out AI
  domain_heatmap.png    gap by domain and generator (combined)
  tpr.png               AI caught at a 5% false-alarm rate, seen vs unseen
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ORDER = ["chatgpt", "davinci", "cohere", "dolly"]
NAMES = {"chatgpt": "ChatGPT", "davinci": "Davinci", "cohere": "Cohere", "dolly": "Dolly", "human": "Human"}
FEATS = ["word", "char", "combined"]
SEEN, UNSEEN, LIGHT, INK, BODY = "#2F6DB5", "#B8501F", "#E8915F", "#14213D", "#4A5568"
FEAT_COLORS = {"word": SEEN, "char": LIGHT, "combined": INK}
PAPER, PAPER2 = "#F7F6F1", "#ECEAE3"
GEN_COLORS = {"chatgpt": SEEN, "davinci": "#5B8FCB", "cohere": LIGHT, "dolly": UNSEEN}

plt.rcParams.update({"font.size": 12, "axes.edgecolor": BODY, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold"})


def save(fig, path, bg):
    for ax in fig.axes:
        ax.set_facecolor(bg)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=bg)
    plt.close(fig)


def fix1_tuning(manifest, path, bg):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for fold in manifest["folds"]:
        if fold["features"] != "combined":
            continue
        cs = sorted(float(c) for c in fold["C_search_source_macro_auroc"])
        ys = [fold["C_search_source_macro_auroc"][str(c)] for c in cs]
        g = fold["held_out"]
        line, = ax.plot(cs, ys, marker="o", lw=2, color=GEN_COLORS[g], label=f"{NAMES[g]} held out")
        ax.scatter([fold["chosen_C"]], [max(ys)], s=160, facecolors="none", edgecolors=line.get_color(), lw=2)
    ax.set_xscale("log")
    ax.set_xticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    ax.set_xlabel("Regularization C")
    ax.set_ylabel("Source-only validation AUROC")
    ax.set_title("C is chosen without ever scoring the held-out generator (circle = chosen)", fontsize=12)
    ax.legend(frameon=False, loc="lower right")
    save(fig, path, bg)


def fix2_cleanup(original, cleaned, path, bg):
    changed = original.text.to_numpy() != cleaned.text.to_numpy()
    src = original.generator.where(original.label == 1, "human")
    share = pd.Series(changed).groupby(src.to_numpy()).mean().reindex(["human", *ORDER])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = [UNSEEN] + [SEEN] * 4
    bars = ax.barh([NAMES[s] for s in share.index][::-1], 100 * share.values[::-1], color=colors[::-1])
    for b, v in zip(bars, 100 * share.values[::-1]):
        ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", color=INK, fontsize=13)
    ax.set_xlabel("Passages changed by punctuation-spacing cleanup (train + validation)")
    ax.set_xlim(0, max(100 * share.values) * 1.2)
    save(fig, path, bg)
    return share


def fix3_cgrid(manifest, path, bg):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for feat in FEATS:
        folds = [f for f in manifest["folds"] if f["features"] == feat]
        cs = sorted(float(c) for c in folds[0]["C_search_source_macro_auroc"])
        mean = [np.mean([f["C_search_source_macro_auroc"][str(c)] for f in folds]) for c in cs]
        ax.plot(cs, mean, marker="o", lw=2.5, color=FEAT_COLORS[feat], label=feat)
    ax.axvspan(10, 110, color=LIGHT, alpha=0.15, lw=0)
    ax.axvline(10, color=BODY, ls="--", lw=1)
    ax.text(11, ax.get_ylim()[0] + 0.002, "new: 30, 100", color=UNSEEN, fontsize=12)
    ax.text(9, ax.get_ylim()[0] + 0.002, "old grid ended at 10", color=BODY, fontsize=12, ha="right")
    ax.set_xscale("log")
    ax.set_xticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    ax.set_xlabel("Regularization C")
    ax.set_ylabel("Mean source-only AUROC (4 folds)")
    ax.legend(frameon=False, loc="lower right")
    save(fig, path, bg)


def fix4_training(manifest, path, bg):
    seen = manifest["folds"][0]["train_counts_seen"]
    rows = {"Seen (all 4)": seen}
    for f in manifest["folds"]:
        if f["features"] == "combined":
            rows[f"Unseen, no {NAMES[f['held_out']]}"] = f["train_counts_unseen"]
    labels = list(rows)[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    palette = {"human": "#9AA5B8", "chatgpt": SEEN, "davinci": "#5B8FCB", "cohere": LIGHT, "dolly": UNSEEN}
    left = np.zeros(len(labels))
    for src in ["human", *ORDER]:
        vals = np.array([rows[l].get(src, 0) for l in labels])
        ax.barh(labels, vals, left=left, color=palette[src], label=NAMES[src], edgecolor=bg, lw=1)
        for i, v in enumerate(vals):
            if v:
                ax.text(left[i] + v / 2, i, f"{v:,}", ha="center", va="center", fontsize=10,
                        color="#F7F6F1" if src in ("chatgpt", "dolly") else INK)
        left += vals
    ax.set_xlabel("Training passages (every set totals 16,776; same 8,388 humans)")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, path, bg)


def fix5_uncertainty(res, dom, path, bg):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    y = 0
    ticks, labels = [], []
    for g in ORDER[::-1]:
        for feat in FEATS[::-1]:
            r = res[(res.features == feat) & (res.generator == g)].iloc[0]
            ax.errorbar(100 * r.gap_auroc, y, xerr=[[100 * (r.gap_auroc - r.gap_auroc_ci_low)],
                        [100 * (r.gap_auroc_ci_high - r.gap_auroc)]], fmt="o", color=FEAT_COLORS[feat],
                        capsize=4, ms=7, lw=2)
            ticks.append(y)
            labels.append(f"{NAMES[g]} · {feat}")
            y += 1
        y += 0.6
    ax.axvline(0, color=BODY, lw=1)
    ax.set_yticks(ticks, labels, fontsize=10)
    ax.set_xlabel("Seen − unseen AUROC (points), 95% CI")
    ax.set_title("All 12 gaps exclude zero")
    ax = axes[1]
    d = dom[dom.features == "combined"]
    for i, g in enumerate(ORDER):
        for j, (domain, color) in enumerate([("arxiv", UNSEEN), ("reddit", SEEN), ("wikihow", LIGHT), ("wikipedia", INK)]):
            r = d[(d.generator == g) & (d.domain == domain)].iloc[0]
            yy = i * 5 + j
            ax.errorbar(100 * r.gap_auroc, yy, xerr=[[100 * (r.gap_auroc - r.gap_auroc_ci_low)],
                        [100 * (r.gap_auroc_ci_high - r.gap_auroc)]], fmt="o", color=color, capsize=3, ms=6, lw=2,
                        label=domain if i == 0 else None)
    ax.axvline(0, color=BODY, lw=1)
    ax.set_yticks([i * 5 + 1.5 for i in range(4)], [NAMES[g] for g in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("Gap by domain (points), 95% CI, combined features")
    ax.set_title("Smaller subsets, wider intervals")
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    save(fig, path, bg)


def before_after(res, baseline, path, bg):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(ORDER))
    b = baseline.set_index("generator").loc[ORDER]
    c = res[res.features == "combined"].set_index("generator").loc[ORDER]
    ax.bar(x - 0.2, 100 * b.gap_auroc, 0.38, color="#9AA5B8", label="Original baseline (target influenced tuning)")
    ax.bar(x + 0.2, 100 * c.gap_auroc, 0.38, color=UNSEEN, label="Controlled protocol",
           yerr=[100 * (c.gap_auroc - c.gap_auroc_ci_low), 100 * (c.gap_auroc_ci_high - c.gap_auroc)],
           ecolor=INK, capsize=4)
    for xi, (bv, cv) in enumerate(zip(100 * b.gap_auroc, 100 * c.gap_auroc)):
        ax.text(xi - 0.2, bv + 0.15, f"{bv:.1f}", ha="center", fontsize=11, color=BODY)
        ax.text(xi + 0.2, cv + 0.75, f"{cv:.1f}", ha="center", fontsize=11, color=INK)
    ax.set_xticks(x, [NAMES[g] for g in ORDER])
    ax.set_ylabel("Seen − unseen AUROC (points)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, path, bg)


def roc(pred, path, bg):
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    p = pred[pred.features == "combined"]
    for ax, g in zip(axes, ORDER):
        ev = p[p.held_out == g]
        for s, color in [("seen", SEEN), ("unseen", UNSEEN)]:
            fpr, tpr, _ = roc_curve(ev.label, ev[f"score_{s}"])
            ax.plot(100 * fpr, 100 * tpr, color=color, lw=2.5, label=s)
        ax.axvline(5, color=BODY, ls="--", lw=1)
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 100)
        ax.set_title(NAMES[g])
        ax.set_xlabel("Humans flagged (%)")
    axes[0].set_ylabel("AI passages caught (%)")
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, path, bg)


def scores(pred, path, bg):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    p = pred[pred.features == "combined"]
    bins = np.linspace(0, 1, 26)
    for ax, g in zip(axes, ORDER):
        ev = p[p.held_out == g]
        ax.hist(ev.loc[ev.label == 0, "score_unseen"], bins=bins, color=SEEN, alpha=0.75, label="Human", density=True)
        ax.hist(ev.loc[ev.label == 1, "score_unseen"], bins=bins, color=UNSEEN, alpha=0.75, label=f"{NAMES[g]} (unseen)", density=True)
        ax.axvline(0.5, color=INK, ls="--", lw=1)
        ax.set_title(f"{NAMES[g]} held out")
        ax.set_xlabel("Unseen model's AI score")
        ax.legend(frameon=False, fontsize=9, loc="center", bbox_to_anchor=(0.5, 0.55))
    axes[0].set_ylabel("Density")
    save(fig, path, bg)


def domain_heatmap(dom, path, bg):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("gap", [PAPER, LIGHT, UNSEEN])
    d = dom[dom.features == "combined"].pivot(index="domain", columns="generator", values="gap_auroc")[ORDER]
    d = d.loc[["arxiv", "wikipedia", "wikihow", "reddit"]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.imshow(100 * d.values, cmap=cmap, vmin=0, vmax=16, aspect="auto")
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = 100 * d.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=14,
                    color="#F7F6F1" if v > 9 else INK, fontweight="bold" if v > 9 else "normal")
    ax.set_xticks(range(4), [NAMES[g] for g in ORDER])
    ax.set_yticks(range(4), ["arXiv", "Wikipedia", "WikiHow", "Reddit"])
    ax.set_title("Seen − unseen AUROC (points), combined features")
    save(fig, path, bg)
    for s in ax.spines.values():
        s.set_visible(False)


def tpr(res, path, bg):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    c = res[res.features == "combined"].set_index("generator").loc[ORDER]
    y = np.arange(len(ORDER))[::-1]
    for yi, g in zip(y, ORDER):
        s, u = 100 * c.loc[g, "seen_tpr_at_5fpr"], 100 * c.loc[g, "unseen_tpr_at_5fpr"]
        ax.annotate("", xy=(u, yi), xytext=(s, yi), arrowprops=dict(arrowstyle="->", color=BODY, lw=1.5))
        ax.scatter([s], [yi], s=120, color=SEEN, zorder=3, label="Seen" if g == "chatgpt" else None)
        ax.scatter([u], [yi], s=120, color=UNSEEN, zorder=3, label="Unseen" if g == "chatgpt" else None)
        ax.text(s + 1.2, yi + 0.18, f"{s:.0f}%", color=SEEN, fontsize=12)
        ax.text(u - 1.2, yi + 0.18, f"{u:.0f}%", color=UNSEEN, fontsize=12, ha="right")
    ax.set_yticks(y, [NAMES[g] for g in ORDER])
    ax.set_xlim(55, 102)
    ax.set_xlabel("AI passages caught while flagging 5% of humans (%)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, path, bg)


def main(args):
    run = Path(args.run)
    out = Path(args.out or run / "figures")
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "manifest.json").read_text())
    res = pd.read_csv(run / "validation_results.csv")
    dom = pd.read_csv(run / "validation_per_domain.csv")
    pred = pd.read_parquet(run / "validation_predictions.parquet")
    baseline = pd.read_csv(args.baseline)
    dev = [("split", "!=", "test")]
    original = pd.read_parquet(args.data, filters=dev)
    cleaned = pd.read_parquet(args.cleaned, filters=dev)
    assert len(original) == len(cleaned) and (original.group.to_numpy() == cleaned.group.to_numpy()).all()
    fix1_tuning(manifest, out / "fix1_tuning.png", PAPER2)
    share = fix2_cleanup(original, cleaned, out / "fix2_cleanup.png", PAPER)
    fix3_cgrid(manifest, out / "fix3_cgrid.png", PAPER2)
    fix4_training(manifest, out / "fix4_training.png", PAPER)
    fix5_uncertainty(res, dom, out / "fix5_uncertainty.png", PAPER2)
    before_after(res, baseline, out / "before_after.png", PAPER)
    roc(pred, out / "roc.png", PAPER2)
    scores(pred, out / "scores.png", PAPER)
    domain_heatmap(dom, out / "domain_heatmap.png", PAPER2)
    tpr(res, out / "tpr.png", PAPER)
    print("cleanup share changed:", (100 * share).round(1).to_dict())
    print(f"Wrote figures to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="results/controlled_validation")
    ap.add_argument("--baseline", default="results/baseline_reproduction/baseline_results.csv")
    ap.add_argument("--data", default="data/m4_subset.parquet")
    ap.add_argument("--cleaned", default="data/m4_subset_cleaned.parquet")
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
