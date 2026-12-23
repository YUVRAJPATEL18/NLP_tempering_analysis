"""Reproduce the Fast scan selector using local AIForge-Doc v2 TrainingSet files.

From the repo root, with scikit-learn 1.10.0, Pillow, numpy and PYTHONPATH=backend:
python research/scripts/train_region_selector.py /path/to/TrainingSet /private/path/region.npz
Source: Scam AI, AIForge-Doc v2 (CC BY-NC-SA 4.0). Informational nonprofit use.
"""
import argparse
import csv
from pathlib import Path
import random

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from app.region import BLOCK, features


def training_rows(root):
    with Path("artifacts/benchmarks/predictions.csv").open() as handle:
        holdout = {row["pair_id"] for row in csv.DictReader(handle)}
    pool = sorted({f"{i:09d}" for i in range(2453)} - holdout)
    rng = np.random.default_rng(154)
    for key in sorted(random.Random(451).sample(pool, 36)):
        original = Image.open(root / "authentic" / f"{key}.png").convert("RGB")
        edited = Image.open(root / "images" / f"{key}.png").convert("RGB")
        h, w = original.height // BLOCK, original.width // BLOCK
        changed = np.any(np.asarray(edited) != np.asarray(original), axis=2)
        ratio = changed[:h*BLOCK, :w*BLOCK].reshape(h, BLOCK, w, BLOCK).mean((1, 3)).ravel()
        if ratio.mean() > .3 or ratio.max() < .1:
            continue
        for label, image in enumerate((original, edited)):
            x = features(image).reshape(h*w, -1)
            keep = (ratio > .1) | (rng.random(len(ratio)) < .12)
            yield x[keep], (ratio[keep] > .1) * label


def export(model, path):
    # Store only numeric nodes. The constant intercept has no effect on block ranking.
    trees = [stage[0].nodes for stage in model._predictors]
    arrays = {}
    for name, field in (("feature", "feature_idx"), ("threshold", "num_threshold"),
                        ("left", "left"), ("right", "right"), ("value", "value")):
        dtype = np.float64 if name in ("value", "threshold") else np.int32
        values = np.zeros((len(trees), 31), dtype=dtype)
        for i, nodes in enumerate(trees):
            values[i, :len(nodes)] = nodes[field]
            if name in ("left", "right"):
                indices = np.flatnonzero(nodes["is_leaf"])
                values[i, indices] = indices
        arrays[name] = values
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    xs, ys = zip(*training_rows(args.root))
    model = HistGradientBoostingClassifier(max_depth=4, max_iter=65, learning_rate=.12,
                                            l2_regularization=1, random_state=32, early_stopping=False)
    model.fit(np.concatenate(xs), np.concatenate(ys))
    export(model, args.output)
