#!/usr/bin/env python3
"""Pixel localization evaluation from full-precision probability maps.

Manifest columns: pair_id,label,prob_path,mask_path

    python research/scripts/localization_eval.py --manifest maps/manifest.csv \
        --threshold 0.5 --out research/localization/run1

``prob_path`` is a ``.npy`` float array in [0, 1]. ``mask_path`` is a binary PNG or ``.npy``.
Masks are treated as annotations. The dataset may annotate rectangles, not exact changed
pixels; the report must say which one the mask means.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load_map(path: Path) -> np.ndarray:
    array = np.load(path) if path.suffix == ".npy" else np.asarray(Image.open(path), dtype=np.float32)
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]
    return array


def load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    mask = np.load(path) if path.suffix == ".npy" else np.asarray(Image.open(path))
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = (mask > 0).astype(np.uint8)
    if mask.shape != shape:
        mask = np.asarray(Image.fromarray(mask * 255).resize(shape[::-1], Image.Resampling.NEAREST)) > 0
    return mask.astype(np.uint8)


def pixel_ap(probabilities: np.ndarray, mask: np.ndarray) -> float:
    order = np.argsort(-probabilities.ravel(), kind="mergesort")
    truth = mask.ravel()[order]
    positives = int(truth.sum())
    if positives == 0:
        return float("nan")
    tp = np.cumsum(truth)
    precision = tp / np.arange(1, len(truth) + 1)
    return float((precision * truth).sum() / positives)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not args.manifest.is_file():
        print(f"blocked: manifest not found: {args.manifest}")
        return 2

    rows = []
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)

    per_page = []
    for row in rows:
        probabilities = load_map(Path(row["prob_path"]))
        mask = load_mask(Path(row["mask_path"]), probabilities.shape)
        predicted = (probabilities >= args.threshold).astype(np.uint8)
        tp = int((predicted & mask).sum())
        fp = int((predicted & (1 - mask)).sum())
        fn = int(((1 - predicted) & mask).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        union = tp + fp + fn
        dice_denominator = 2 * tp + fp + fn
        highest = np.unravel_index(int(np.argmax(probabilities)), probabilities.shape)
        tile_y, tile_x = highest[0] // args.tile, highest[1] // args.tile
        tile_mask = mask[tile_y * args.tile : (tile_y + 1) * args.tile, tile_x * args.tile : (tile_x + 1) * args.tile]
        per_page.append(
            {
                "pair_id": row["pair_id"],
                "label": int(row["label"]),
                "pixel_precision": precision,
                "pixel_recall": recall,
                "pixel_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                "iou": tp / union if union else 0.0,
                "dice": 2 * tp / dice_denominator if dice_denominator else 0.0,
                "pixel_ap": pixel_ap(probabilities, mask),
                "edited_region_detected": bool((predicted & mask).any()),
                "highest_pixel_in_mask": bool(mask[highest]),
                "highest_tile_overlap": float(tile_mask.mean()) if mask.any() else 0.0,
                "positive_area_fraction": float(predicted.mean()),
            }
        )

    forged = [row for row in per_page if row["label"] == 1]
    authentic = [row for row in per_page if row["label"] == 0]
    summary = {
        "pages": len(per_page),
        "threshold": args.threshold,
        "tile": args.tile,
        "forged_pages": len(forged),
        "authentic_pages": len(authentic),
        "mean_pixel_precision": float(np.mean([row["pixel_precision"] for row in forged])) if forged else None,
        "mean_pixel_recall": float(np.mean([row["pixel_recall"] for row in forged])) if forged else None,
        "mean_pixel_f1": float(np.mean([row["pixel_f1"] for row in forged])) if forged else None,
        "mean_iou": float(np.mean([row["iou"] for row in forged])) if forged else None,
        "mean_dice": float(np.mean([row["dice"] for row in forged])) if forged else None,
        "mean_pixel_ap": float(np.nanmean([row["pixel_ap"] for row in forged])) if forged else None,
        "edited_region_detection_rate": float(np.mean([row["edited_region_detected"] for row in forged])) if forged else None,
        "highest_pixel_hit_rate": float(np.mean([row["highest_pixel_in_mask"] for row in forged])) if forged else None,
        "false_localization_rate": float(np.mean([row["positive_area_fraction"] > 0 for row in authentic])) if authentic else None,
        "note": "Metrics depend on mask semantics. Rectangle annotations give tighter recall than exact pixel masks.",
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "localization.json").write_text(json.dumps({"summary": summary, "pages": per_page}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
