"""Create the evaluation figures with local study outputs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

NAVY = "#173852"
TEAL = "#087F78"
RUST = "#B95128"
PALE = "#E1EBEF"


def draw(out):
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": PALE,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
        }
    )

    def save(f, name):
        f.tight_layout(pad=1.4)
        f.savefig(figdir / (name + ".png"), dpi=165, bbox_inches="tight")
        plt.close(f)

    def line(ax, d, x, title):
        for k, col, label in [
            ("train_f1", NAVY, "Training"),
            ("held_f1", TEAL, "Held fold"),
        ]:
            ax.plot(d[x], d[k], color=col, marker="o", label=label, linewidth=2.2)
        ax.set_title(title, loc="left", pad=12)
        ax.set_xticks(d[x])
        ax.legend(frameon=False, loc="lower right")
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y", color=PALE)

    cfg = json.loads((out / "selection.json").read_text())
    z = pd.read_csv(out / "fold_scores.csv")
    g = (
        z[z.family == "XGBoost"]
        .groupby("key")[["train_f1", "held_f1"]]
        .mean()
        .reset_index()
    )
    g["depth"] = g.key.str.split("-").str[-1].astype(int)
    g = g.sort_values("depth")
    g.to_csv(out / "validation_curve.csv", index=False)
    a = (
        pd.read_csv(out / "learning_curve.csv")
        .loc[lambda x: x.key == cfg["selected"]]
        .groupby("fraction")[["train_f1", "held_f1", "rows"]]
        .mean()
        .reset_index()
    )
    a["share"] = a.fraction * 100
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    line(axes[0], g, "depth", "XGBoost validation curve")
    axes[0].set(
        xlabel="Maximum tree depth", ylabel="Mean phishing F1", ylim=(0.70, 1.02)
    )
    line(axes[1], a, "share", "XGBoost learning curve")
    axes[1].set(
        xlabel="Share of fitting groups (%)",
        ylabel="Mean phishing F1",
        ylim=(0.70, 1.02),
    )
    save(fig, "fit_diagnostics")
    d = pd.read_csv(out / "validation_thresholds.csv")
    v = d[d.key == cfg["selected"]].groupby("cutoff").cost_per_row.mean()
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    limit = max(30, int(np.ceil(cfg["thresholds"]["min_cost"] * 100 + 5)))
    m = v[v.index <= limit / 100]
    ax.plot(100 * m.index, m, color=NAVY, linewidth=2)
    for key, color, label in [
        ("high_recall", TEAL, "Detection priority"),
        ("min_cost", RUST, "Minimize cost (default)"),
    ]:
        t = cfg["thresholds"][key]
        ax.axvline(t * 100, color=color, ls="--", label=f"{label} · {t * 100:.1f}")
        ax.scatter(t * 100, v.loc[t], color=color, s=50, zorder=4)
    ax.set(
        title=f"Validation cost at cutoffs from 0 to {limit}",
        xlabel="Cutoff out of 100",
        ylabel="Mean cost per URL",
    )
    ax.grid(axis="y", color=PALE)
    ax.legend(frameon=False)
    save(fig, "threshold_cost")
    labels = {
        "it": "Internal",
        "external": "Main comparison",
        "fresh": "Yadav et al.",
    }
    r = (
        pd.read_csv(out / "metrics.csv")
        .query("model=='xgb_min_cost'")
        .set_index("split")
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))
    for ax, (k, label) in zip(axes, labels.items()):
        row = r.loc[k]
        values = [[row.TN, row.FP], [row.FN, row.TP]]
        ax.set(
            xlim=(0, 2),
            ylim=(2, 0),
            xticks=[0.5, 1.5],
            yticks=[0.5, 1.5],
            xticklabels=["Legitimate", "Phishing"],
            yticklabels=["Legitimate", "Phishing"],
            xlabel="Predicted",
            title=label,
        )
        for i in range(2):
            for j in range(2):
                ax.add_patch(
                    plt.Rectangle(
                        (j, i),
                        1,
                        1,
                        facecolor=("#DBF2EC" if i == j else "#FCE6DB"),
                        edgecolor="white",
                        lw=3,
                    )
                )
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    format(int(values[i][j]), ","),
                    va="center",
                    ha="center",
                    weight="bold",
                    fontsize=14,
                    color=TEAL if i == j else RUST,
                )
        ax.tick_params(length=0)
    axes[0].set_ylabel("Actual class")
    save(fig, "confusion_matrices")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for (k, label), c in zip(labels.items(), [TEAL, NAVY, RUST]):
        ns = ["august", "confirm"] if k == "external" else [k]
        x = []
        y = []
        for n in ns:
            with np.load(out / "scores" / f"{n}.npz") as f:
                x.append(f["xgboost"])
                y.append(f["label"] == 0)
        t = np.concatenate(y)
        s = np.concatenate(x)
        fpr, tpr, _ = roc_curve(t, s)
        pr, rec, _ = precision_recall_curve(t, s, drop_intermediate=True)
        axes[0].plot(fpr, tpr, color=c, label=f"{label}  {r.loc[k, 'roc_auc']:.3f}")
        axes[1].plot(
            rec, pr, color=c, label=f"{label}  {r.loc[k, 'average_precision']:.3f}"
        )
    axes[0].plot([0, 1], [0, 1], "--", color="#9FB1B8")
    axes[0].set(title="ROC curve and AUC", xlabel="False alarm rate", ylabel="Recall")
    axes[1].set(
        title="Precision–recall and average precision",
        xlabel="Recall",
        ylabel="Precision",
    )
    for ax in axes:
        ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.03))
        ax.legend(frameon=True, loc="lower left", fontsize=9)
        ax.grid(color=PALE)
    save(fig, "ranking_curves")


if __name__ == "__main__":
    draw(Path(__file__).resolve().parents[1] / "results")
