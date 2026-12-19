"""Generate report figures from saved predictions. No model loading needed."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "figure.dpi": 150,
})
NAVY = "#1f3a5f"
ORANGE = "#e07a3f"
GREY = "#8a94a6"


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def model_comparison(metrics: dict) -> None:
    base = metrics["baseline"]["test"]
    router = metrics["router"]["test"]
    names = ["Accuracy", "Macro F1"]
    b = [base["accuracy"], base["macro_f1"]]
    r = [router["accuracy"], router["macro_f1"]]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    bars1 = ax.bar(x - 0.18, b, width=0.34, color=GREY, label="TF-IDF + LinearSVC")
    bars2 = ax.bar(x + 0.18, r, width=0.34, color=NAVY, label="Triage77 (MiniLM + logistic head)")
    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylim(0.70, 0.96)
    ax.set_ylabel("Held-out test score")
    ax.set_title("Triage77 vs. the baseline on 3,079 unseen tickets")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=8.2)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    save(fig, "model_comparison.png")


def coverage_curve(pred: pd.DataFrame, metrics: dict) -> None:
    conf = pred["router_confidence"].to_numpy()
    correct = pred["router_correct"].to_numpy()
    thresholds = np.linspace(0.25, 0.99, 60)
    xs, ys = [], []
    for t in thresholds:
        mask = conf >= t
        if mask.sum() < 20:
            continue
        xs.append(mask.mean())
        ys.append(correct[mask].mean())
    sel = metrics["router"]["selective_test"]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(xs, ys, color=NAVY, lw=2)
    ax.axhline(metrics["router"].get("selective_target", 0.975), color=GREY, ls="--", lw=1,
               label="Routed-accuracy target set on validation")
    ax.scatter([sel["coverage"]], [sel["routed_accuracy"]], color=ORANGE, zorder=5, s=55,
               label=f"Operating point: {sel['coverage']:.1%} routed at {sel['routed_accuracy']:.1%} accuracy")
    ax.set_xlabel("Share of tickets auto-routed (coverage)")
    ax.set_ylabel("Accuracy among auto-routed tickets")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Confidence threshold buys accuracy with human review")
    ax.legend(frameon=False, fontsize=8.2, loc="lower left")
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    save(fig, "coverage_accuracy.png")


def top_confusions(pred: pd.DataFrame) -> None:
    wrong = pred[~pred["router_correct"]]
    pairs = (
        wrong.groupby(["true_label", "router_label"]).size().sort_values(ascending=False).head(12).reset_index(name="n")
    )
    labels = [f"{t} -> {p}" for t, p in zip(pairs["true_label"], pairs["router_label"])][::-1]
    counts = pairs["n"].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(labels, counts, color=ORANGE)
    for i, c in enumerate(counts):
        ax.text(c + 0.08, i, str(c), va="center", fontsize=8.5)
    ax.set_xlabel("Misclassified test tickets")
    ax.set_title("Where the router still gets it wrong")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    save(fig, "top_confusions.png")


def worst_classes() -> None:
    pc = pd.read_csv(REPORTS / "per_class_metrics.csv").sort_values("f1").head(14).iloc[::-1]
    names = pc["label"].str.replace("_", " ")
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    colors = [ORANGE if s >= 50 else GREY for s in pc["support"]]
    ax.barh(names, pc["f1"], color=colors)
    for i, (f1, n) in enumerate(zip(pc["f1"], pc["support"])):
        ax.text(f1 + 0.012, i, f"{f1:.2f} (n={int(n)})", va="center", fontsize=8)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("F1 score on test")
    ax.set_title("Hardest intents by F1 (orange = 50+ test examples)")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    save(fig, "worst_classes.png")


def confusion(pred: pd.DataFrame, labels: list[str]) -> None:
    cm = confusion_matrix(pred["true_label"], pred["router_label"], labels=labels)
    row = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row != 0)
    fig, ax = plt.subplots(figsize=(12, 10.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks, labels, rotation=90, fontsize=5.2)
    ax.set_yticks(ticks, labels, fontsize=5.2)
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    ax.set_title("Row-normalised confusion matrix - Triage77 on held-out test (3,079 tickets)")
    save(fig, "confusion_matrix.png")


def main() -> None:
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(REPORTS / "test_predictions.csv")
    labels = json.loads((ROOT / "models" / "banking77-minilm-router" / "labels.json").read_text(encoding="utf-8"))
    model_comparison(metrics)
    coverage_curve(pred, metrics)
    top_confusions(pred)
    worst_classes()
    confusion(pred, labels)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
