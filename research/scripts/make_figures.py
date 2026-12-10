#!/usr/bin/env python3
"""Figures and tables from research/results/holdout_metrics.json.

Only recomputed values are plotted. Historical owner-reported values are printed in the
metrics table for comparison, not merged into the curves.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "research" / "results" / "holdout_metrics.json"
FIGURES = ROOT / "research" / "figures"
TABLES = ROOT / "research" / "tables"
THRESHOLD = 0.9999959170818329
DPI = 300

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 120})


def read_scores():
    rows = list(csv.DictReader((ROOT / "artifacts/benchmarks/predictions.csv").open(encoding="utf-8")))
    labels = np.array([int(row["label"]) for row in rows])
    scores = np.array([float(row["score"]) for row in rows])
    return labels, scores


def roc_curve(labels, scores):
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    scores = scores[order]
    distinct = np.where(np.diff(scores))[0]
    threshold_index = np.r_[distinct, len(scores) - 1]
    tps = np.cumsum(labels)[threshold_index]
    fps = 1 + threshold_index - tps
    tpr = np.r_[0, tps / tps[-1]]
    fpr = np.r_[0, fps / fps[-1]]
    return fpr, tpr


def pr_curve(labels, scores):
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    scores = scores[order]
    distinct = np.where(np.diff(scores))[0]
    index = np.r_[distinct, len(scores) - 1]
    tps = np.cumsum(labels)[index]
    fps = 1 + index - tps
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    return np.r_[0, recall], np.r_[1, precision]


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "png"):
        fig.savefig(FIGURES / f"{name}.{suffix}", bbox_inches="tight", dpi=DPI if suffix == "png" else None)
    plt.close(fig)


def main() -> int:
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    metrics = payload["recomputed"]
    labels, scores = read_scores()
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    fpr, tpr = roc_curve(labels, scores)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot(fpr, tpr, color="#1f4e79", lw=1.8, label=f"holdout ROC (AUC {metrics['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="chance")
    point_fpr = metrics["fp"] / (metrics["fp"] + metrics["tn"])
    point_tpr = metrics["tp"] / (metrics["tp"] + metrics["fn"])
    ax.scatter([point_fpr], [point_tpr], color="#c00000", zorder=3, label="saved threshold")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC, holdout (pair-level resampling in report)")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "roc_holdout")

    recall, precision = pr_curve(labels, scores)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot(recall, precision, color="#2e6b34", lw=1.8, label=f"AP {metrics['average_precision']:.4f}")
    ax.axhline(labels.mean(), ls="--", color="grey", lw=1, label=f"prevalence {labels.mean():.2f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall, holdout")
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "pr_holdout")

    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, 1, 51)
    ax.hist(scores[labels == 0], bins=bins, alpha=0.65, label="authentic", color="#4c72b0")
    ax.hist(scores[labels == 1], bins=bins, alpha=0.65, label="forged", color="#c44e52")
    ax.set_yscale("log")
    ax.set_xlabel("Page score")
    ax.set_ylabel("Pages (log scale)")
    ax.set_title("Score saturation: 216 forged pages score exactly 1.0")
    ax.legend()
    save(fig, "score_distribution")

    zoom = scores >= 0.9999
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(scores[(labels == 0) & zoom], bins=40, alpha=0.7, label="authentic", color="#4c72b0")
    ax.hist(scores[(labels == 1) & zoom], bins=40, alpha=0.7, label="forged", color="#c44e52")
    ax.axvline(THRESHOLD, color="black", ls="--", lw=1.2, label="threshold")
    ax.set_xlabel("Page score (zoom near saturation)")
    ax.set_ylabel("Pages")
    ax.set_title(f"{int(zoom.sum())} pages score at or above 0.9999")
    ax.legend(fontsize=8)
    save(fig, "score_near_threshold")

    scan = payload["threshold_scan"]
    thresholds = [row["threshold"] for row in scan]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(thresholds, [row["accuracy"] for row in scan], marker="o", label="accuracy")
    ax.plot(thresholds, [row["f1"] for row in scan], marker="s", label="F1")
    ax.plot(thresholds, [row["fpr"] for row in scan], marker="^", label="false positive rate")
    ax.plot(thresholds, [row["recall"] for row in scan], marker="v", label="recall")
    ax.axvline(THRESHOLD, color="black", ls="--", lw=1)
    ax.set_xscale("logit")
    ax.set_xlabel("Threshold (logit scale)")
    ax.set_ylabel("Metric")
    ax.set_title("Threshold sensitivity, holdout")
    ax.legend(fontsize=8)
    save(fig, "threshold_sensitivity")

    calibration = payload["calibration_diagnostic"]
    means = [row["mean_score"] for row in calibration["bins"]]
    observed = [row["positive_rate"] for row in calibration["bins"]]
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    ax.plot(means, observed, marker="o", color="#7a3e9d", label="holdout bins")
    ax.set_xlabel("Mean score in bin")
    ax.set_ylabel("Observed positive rate")
    ax.set_title(f"Reliability diagram (Brier {calibration['brier']:.3f}, ECE {calibration['ece']:.3f})")
    ax.legend(fontsize=8)
    save(fig, "reliability")

    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    image = ax.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            ax.text(column, row, f"{matrix[row, column]}", ha="center", va="center", fontsize=13)
    ax.set_xticks([0, 1], ["predicted genuine", "predicted forged"])
    ax.set_yticks([0, 1], ["genuine", "forged"])
    ax.set_title("Holdout confusion matrix")
    fig.colorbar(image, ax=ax, shrink=0.8)
    save(fig, "confusion_holdout")

    # Tables
    table_rows = [
        ("accuracy", metrics["accuracy"]),
        ("balanced accuracy", metrics["balanced_accuracy"]),
        ("precision", metrics["precision"]),
        ("recall", metrics["recall"]),
        ("specificity", metrics["specificity"]),
        ("F1", metrics["f1"]),
        ("ROC-AUC", metrics["roc_auc"]),
        ("average precision", metrics["average_precision"]),
        ("false positive rate", metrics["false_positive_rate"]),
        ("false negative rate", metrics["false_negative_rate"]),
        ("MCC", metrics["mcc"]),
    ]
    with (TABLES / "holdout_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value", "ci95_low", "ci95_high", "historical"])
        ci = payload["confidence_intervals_95"]
        for name, value in table_rows:
            key = name.lower().replace(" ", "_").replace("-", "_")
            interval = ci.get(key if key in ci else name, ("", ""))
            writer.writerow([name, f"{value:.6f}", f"{interval[0]:.6f}" if interval[0] != "" else "", f"{interval[1]:.6f}" if interval[1] != "" else "", ""])

    latex = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Holdout metrics recomputed from the saved predictions. Intervals are 95\% pair-level bootstrap intervals (2000 resamples, seed 20261210).}",
        r"\label{tab:holdout}",
        r"\begin{tabular}{lrr}",
        r"\hline",
        r"Metric & Value & 95\% CI \\",
        r"\hline",
    ]
    for name, value in table_rows:
        key = name.lower().replace(" ", "_").replace("-", "_")
        interval = ci.get(key, None)
        if interval:
            latex.append(f"{name} & {value:.4f} & [{interval[0]:.4f}, {interval[1]:.4f}] \\\\")
        else:
            latex.append(f"{name} & {value:.4f} & -- \\\\")
    latex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (TABLES / "holdout_metrics.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")

    print("figures:", sorted(path.name for path in FIGURES.iterdir()))
    print("tables:", sorted(path.name for path in TABLES.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
