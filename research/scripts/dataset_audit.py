#!/usr/bin/env python3
"""Dataset integrity audit for AIForge-Doc v2.

    python research/scripts/dataset_audit.py --root /data/AIForge-Doc-v2.0 \
        --out research/dataset_audit/run1 [--split-csv manifests/historical.csv]

Checks: exact file duplicates, decoded-pixel duplicates, authentic/forged counterpart
identity, pair counts, dimensions, colour mode, grayscale shortcut and split overlap.
It writes new files only. It never edits the dataset or a historical split.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decoded_sha256(path: Path) -> tuple[str, tuple[int, int], str, bool]:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        mode = image.mode
        rgb = image.convert("RGB")
        array = np.asarray(rgb, dtype=np.uint8)
        grayscale = bool(np.array_equal(array[:, :, 0], array[:, :, 1]) and np.array_equal(array[:, :, 1], array[:, :, 2]))
        return hashlib.sha256(array.tobytes()).hexdigest(), rgb.size, mode, grayscale


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, default=None, help="pair_id,split")
    args = parser.parse_args()

    if not args.root.is_dir():
        print(f"blocked: dataset root not found: {args.root}")
        return 2

    files = [path for path in args.root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES]
    by_sha: dict[str, list[str]] = collections.defaultdict(list)
    by_decoded: dict[str, list[str]] = collections.defaultdict(list)
    dimensions: collections.Counter = collections.Counter()
    modes: collections.Counter = collections.Counter()
    grayscale_count = 0
    rows = []

    for path in files:
        digest = file_sha256(path)
        decoded, size, mode, grayscale = decoded_sha256(path)
        relative = str(path.relative_to(args.root))
        by_sha[digest].append(relative)
        by_decoded[decoded].append(relative)
        dimensions[f"{size[0]}x{size[1]}"] += 1
        modes[mode] += 1
        grayscale_count += int(grayscale)
        rows.append({"path": relative, "sha256": digest, "decoded_sha256": decoded, "width": size[0], "height": size[1], "mode": mode, "grayscale": grayscale})

    pairs: dict[str, dict[str, list[str]]] = collections.defaultdict(lambda: {"authentic": [], "forged": []})
    for row in rows:
        pair_id = Path(row["path"]).stem
        label = "authentic" if "authentic" in row["path"].split("/") else "forged"
        pairs[pair_id][label].append(row["sha256"])

    identical_pairs = sorted(
        pair_id
        for pair_id, entry in pairs.items()
        if entry["authentic"] and entry["forged"] and set(entry["authentic"]) & set(entry["forged"])
    )

    split_overlap = None
    if args.split_csv and args.split_csv.is_file():
        assignments: dict[str, str] = {}
        with args.split_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                assignments[row["pair_id"]] = row["split"]
        split_overlap = {
            "pairs": len(assignments),
            "duplicate_pairs_across_splits": sorted(
                pair_id for pair_id in identical_pairs if pair_id in assignments
            ),
        }

    exact_duplicates = {digest: paths for digest, paths in by_sha.items() if len(paths) > 1}
    decoded_duplicates = {digest: paths for digest, paths in by_decoded.items() if len(paths) > 1}

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(args.root),
        "file_count": len(files),
        "pair_count": len(pairs),
        "labels": {key: sum(1 for row in rows if (("authentic" in row["path"].split("/")) == (key == "authentic"))) for key in ("authentic", "forged")},
        "exact_duplicate_groups": len(exact_duplicates),
        "exact_duplicate_files": sum(len(paths) for paths in exact_duplicates.values()),
        "decoded_duplicate_groups": len(decoded_duplicates),
        "identical_authentic_forged_pairs": identical_pairs,
        "grayscale_files": grayscale_count,
        "grayscale_fraction": grayscale_count / max(1, len(files)),
        "modes": dict(modes),
        "top_dimensions": dimensions.most_common(20),
        "split_overlap": split_overlap,
        "duplicate_examples": list(exact_duplicates.values())[:20],
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dataset_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (args.out / "files.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["path"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: payload[key] for key in ("file_count", "pair_count", "exact_duplicate_groups", "identical_authentic_forged_pairs", "grayscale_fraction", "split_overlap")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
