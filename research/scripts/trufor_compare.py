#!/usr/bin/env python3
"""Paired comparison of two prediction files on the same holdout.

Each CSV needs: pair_id,label,score

    python research/scripts/trufor_compare.py --unet unet.csv --trufor trufor.csv \
        --unet-threshold 0.9999959170818329 --trufor-threshold 0.5 \
        --out research/evaluation/trufor_compare

The two models keep their own preprocessing, score scale and threshold. Scores are never
averaged. McNemar is reported with a warning: the two pages of a pair are dependent.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np

SEED = 20261210


def read(path: Path) -> dict[tuple[str, int], dict]:
    """Key by (pair_id, label). Each pair has one authentic and one forged page."""
    rows = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["pair_id"], int(row["label"]))
            rows[key] = {"label": int(row["label"]), "score": float(row["score"])}
    return rows


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if not len(positive) or not len(negative):
        return float("nan")
    greater = (positive[:, None] > negative[None, :]).sum()
    ties = (positive[:, None] == negative[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(positive) * len(negative)))


def decisions(rows: dict[str, dict], threshold: float) -> dict[str, bool]:
    return {key: value["score"] >= threshold for key, value in rows.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unet", type=Path, required=True)
    parser.add_argument("--trufor", type=Path, required=True)
    parser.add_argument("--unet-threshold", type=float, required=True)
    parser.add_argument("--trufor-threshold", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    for path in (args.unet, args.trufor):
        if not path.is_file():
            print(f"blocked: prediction file not found: {path}")
            return 2

    unet = read(args.unet)
    trufor = read(args.trufor)
    shared = sorted(set(unet) & set(trufor))
    if not shared:
        print("blocked: no shared pair IDs")
        return 2

    labels = np.array([key[1] for key in shared])
    unet_scores = np.array([unet[key]["score"] for key in shared])
    trufor_scores = np.array([trufor[key]["score"] for key in shared])
    unet_correct = (unet_scores >= args.unet_threshold) == (labels == 1)
    trufor_correct = (trufor_scores >= args.trufor_threshold) == (labels == 1)

    b = int(np.sum(unet_correct & ~trufor_correct))
    c = int(np.sum(~unet_correct & trufor_correct))
    statistic = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    p_value = math.erfc(math.sqrt(statistic / 2)) if b + c else 1.0

    rng = random.Random(SEED)
    differences = []
    for _ in range(2000):
        sample = [shared[rng.randrange(len(shared))] for _ in range(len(shared))]
        sample_labels = np.array([key[1] for key in sample])
        sample_unet = np.array([unet[key]["score"] for key in sample])
        sample_trufor = np.array([trufor[key]["score"] for key in sample])
        differences.append(auc(sample_labels, sample_unet) - auc(sample_labels, sample_trufor))
    differences.sort()

    payload = {
        "shared_pairs": len(shared),
        "unet": {"auc": auc(labels, unet_scores), "threshold": args.unet_threshold, "accuracy": float(unet_correct.mean())},
        "trufor": {"auc": auc(labels, trufor_scores), "threshold": args.trufor_threshold, "accuracy": float(trufor_correct.mean())},
        "mcnemar": {
            "unet_only_correct": b,
            "trufor_only_correct": c,
            "statistic": statistic,
            "p_value": p_value,
            "warning": "Pages of one pair are dependent, so this p-value is anti-conservative.",
        },
        "auc_difference": {
            "value": auc(labels, unet_scores) - auc(labels, trufor_scores),
            "ci95": [differences[50], differences[1949]],
            "seed": SEED,
            "note": "Pair-level bootstrap. Rows, not source groups, because group IDs are absent.",
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
