#!/usr/bin/env python3
"""Recompute the holdout metrics from the historical predictions CSV.

This script reads only ``predictions.csv`` and ``metrics.json``. It does not change them.
It writes new files under ``research/results``.

    python research/scripts/analyze_holdout.py

Pairs are resampled together in the bootstrap, because the authentic and forged pages of
one pair are related. Source-group IDs are not in the CSV, so this is a pair-level
bootstrap, not a source-group bootstrap. The report says so.
"""

from __future__ import annotations

import csv
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS = ROOT / "artifacts" / "benchmarks" / "predictions.csv"
METRICS = ROOT / "artifacts" / "benchmarks" / "metrics.json"
OUT = ROOT / "research" / "results"
THRESHOLD = 0.9999959170818329
SEED = 20261210
BOOTSTRAP = 2000


def read_predictions(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "path": row["path"],
                    "pair_id": row["pair_id"].strip(),
                    "label": int(row["label"]),
                    "score": float(row["score"]),
                }
            )
    return rows


def confusion(labels: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    predicted = scores >= threshold
    actual = labels == 1
    tp = int(np.sum(predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    return tn, fp, fn, tp


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    tn, fp, fn, tp = confusion(labels, scores, threshold)
    n = tn + fp + fn + tp
    accuracy = (tp + tn) / n if n else 0.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denominator if denominator else 0.0
    return {
        "n": n,
        "accuracy": accuracy,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "precision": precision,
        "recall": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "mcc": mcc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    combined = np.concatenate([positive, negative])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty(len(combined), dtype=float)
    sorted_values = combined[order]
    index = 0
    while index < len(sorted_values):
        end = index
        while end + 1 < len(sorted_values) and sorted_values[end + 1] == sorted_values[index]:
            end += 1
        average_rank = (index + end + 2) / 2.0
        ranks[order[index : end + 1]] = average_rank
        index = end + 1
    positive_ranks = ranks[: len(positive)].sum()
    return float((positive_ranks - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    scores = scores[order]
    tp = 0
    fp = 0
    previous_recall = 0.0
    area = 0.0
    for index in range(len(scores)):
        if labels[index] == 1:
            tp += 1
        else:
            fp += 1
        if index + 1 < len(scores) and scores[index + 1] == scores[index]:
            continue
        recall = tp / max(1, int((labels == 1).sum()))
        precision = tp / max(1, tp + fp)
        area += (recall - previous_recall) * precision
        previous_recall = recall
    return float(area)


def pair_groups(rows: list[dict]) -> list[list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["pair_id"], []).append(row)
    return list(grouped.values())


def bootstrap_ci(pairs: list[list[dict]], metric, threshold: float) -> tuple[float, float]:
    rng = random.Random(SEED)
    values = []
    for _ in range(BOOTSTRAP):
        sample = [pairs[rng.randrange(len(pairs))] for _ in range(len(pairs))]
        rows = [row for pair in sample for row in pair]
        labels = np.array([row["label"] for row in rows])
        scores = np.array([row["score"] for row in rows])
        values.append(metric(labels, scores, threshold))
    values.sort()
    low = values[int(0.025 * len(values))]
    high = values[int(0.975 * len(values)) - 1]
    return float(low), float(high)


def calibration(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    rows = []
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        mask = (scores >= low) & (scores < high if index < bins - 1 else scores <= high)
        count = int(mask.sum())
        if count == 0:
            continue
        observed = float(labels[mask].mean())
        confidence = float(scores[mask].mean())
        ece += count / len(scores) * abs(observed - confidence)
        rows.append({"low": low, "high": high, "count": count, "mean_score": confidence, "positive_rate": observed})
    brier = float(np.mean((scores - labels) ** 2))
    return {"brier": brier, "ece": float(ece), "bins": rows}


def main() -> int:
    rows = read_predictions(PREDICTIONS)
    labels = np.array([row["label"] for row in rows])
    scores = np.array([row["score"] for row in rows])
    pairs = pair_groups(rows)

    metrics = binary_metrics(labels, scores, THRESHOLD)
    metrics["roc_auc"] = roc_auc(labels, scores)
    metrics["average_precision"] = average_precision(labels, scores)
    metrics["threshold"] = THRESHOLD
    metrics["pair_count"] = len(pairs)
    metrics["complete_pairs"] = sum(1 for pair in pairs if {row["label"] for row in pair} == {0, 1})
    metrics["rows_with_testingset_path"] = sum(1 for row in rows if "TestingSet" in row["path"])
    metrics["rows_with_trainingset_path"] = sum(1 for row in rows if "TrainingSet" in row["path"])

    # Pair-level decision accuracy: both pages of the pair must be right.
    pair_correct = sum(
        1
        for pair in pairs
        if all((row["score"] >= THRESHOLD) == bool(row["label"]) for row in pair)
    )
    metrics["pairs_correct_both"] = pair_correct
    metrics["pair_accuracy"] = pair_correct / len(pairs)
    ranking_correct = sum(
        1
        for pair in pairs
        if {row["label"] for row in pair} == {0, 1}
        and next(row["score"] for row in pair if row["label"] == 1)
        > next(row["score"] for row in pair if row["label"] == 0)
    )
    metrics["paired_ranking_accuracy"] = ranking_correct / len(pairs)

    ci = {
        name: bootstrap_ci(pairs, fn, THRESHOLD)
        for name, fn in {
            "accuracy": lambda y, s, t: binary_metrics(y, s, t)["accuracy"],
            "balanced_accuracy": lambda y, s, t: binary_metrics(y, s, t)["balanced_accuracy"],
            "f1": lambda y, s, t: binary_metrics(y, s, t)["f1"],
            "roc_auc": lambda y, s, t: roc_auc(y, s),
            "average_precision": lambda y, s, t: average_precision(y, s),
        }.items()
    }

    saturation = {
        "exactly_one": int(np.sum(scores == 1.0)),
        "at_least_0_9999": int(np.sum(scores >= 0.9999)),
        "at_least_threshold": int(np.sum(scores >= THRESHOLD)),
        "below_0_5": int(np.sum(scores < 0.5)),
        "authentic_median": float(np.median(scores[labels == 0])),
        "forged_median": float(np.median(scores[labels == 1])),
        "authentic_max": float(scores[labels == 0].max()),
        "forged_min": float(scores[labels == 1].min()),
    }

    history = json.loads(METRICS.read_text(encoding="utf-8"))
    historical = history.get("holdout", {})

    errors = []
    for pair in pairs:
        for row in pair:
            predicted = row["score"] >= THRESHOLD
            if predicted != bool(row["label"]):
                errors.append(
                    {
                        "pair_id": row["pair_id"],
                        "label": row["label"],
                        "score": row["score"],
                        "signed_margin": row["score"] - THRESHOLD,
                        "outcome": "false_positive" if row["label"] == 0 else "false_negative",
                    }
                )
    errors.sort(key=lambda item: item["pair_id"])

    watch = ["000000726", "000001694", "000002188", "000002304"]
    sensitive = ["000000175", "000000256", "000001088", "000001572", "000002358"]
    lookups = {
        "unusual_pairs": {key: [row for row in rows if row["pair_id"] == key] for key in watch},
        "threshold_sensitive_pairs": {key: [row for row in rows if row["pair_id"] == key] for key in sensitive},
    }

    threshold_scan = []
    for threshold in [1.0, THRESHOLD, 0.9999, 0.999, 0.99, 0.95, 0.9, 0.5, 0.1]:
        values = binary_metrics(labels, scores, threshold)
        threshold_scan.append(
            {"threshold": threshold, "accuracy": values["accuracy"], "f1": values["f1"], "fpr": values["false_positive_rate"], "recall": values["recall"]}
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {"predictions": str(PREDICTIONS.relative_to(ROOT)), "metrics": str(METRICS.relative_to(ROOT))},
        "bootstrap": {"method": "pair-level", "resamples": BOOTSTRAP, "seed": SEED, "note": "source-group IDs are not available"},
        "recomputed": metrics,
        "confidence_intervals_95": ci,
        "historical_holdout": historical,
        "difference_vs_historical": {
            key: metrics[key] - historical[key]
            for key in ("accuracy", "roc_auc", "average_precision")
            if key in historical
        },
        "saturation": saturation,
        "calibration_diagnostic": calibration(labels, scores),
        "threshold_scan": threshold_scan,
        "errors": errors,
        "lookups": lookups,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "holdout_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with (OUT / "holdout_errors.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pair_id", "label", "score", "signed_margin", "outcome"])
        writer.writeheader()
        writer.writerows(errors)

    print(json.dumps({k: metrics[k] for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "mcc")}, indent=2))
    print("errors:", len(errors))
    print("saturation:", saturation)
    print("CIs:", json.dumps(ci))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
