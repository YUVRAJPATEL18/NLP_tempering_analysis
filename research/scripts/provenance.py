#!/usr/bin/env python3
"""Checkpoint and artifact provenance.

Reads the checkpoint with restricted loading, compares its saved metadata with the saved
metrics, and writes hashes and versions. It never edits the historical files.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import torch  # noqa: E402

from app.config import Settings  # noqa: E402

CHECKPOINT = ROOT / "artifacts" / "models" / "unet_best.pt"
METRICS = ROOT / "artifacts" / "benchmarks" / "metrics.json"
HISTORY = ROOT / "artifacts" / "benchmarks" / "history.json"
PREDICTIONS = ROOT / "artifacts" / "benchmarks" / "predictions.csv"
REFERENCE = ROOT / "aiforge_unet_inference_reference.py"
OUT = ROOT / "research" / "reproducibility"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT.is_file():
        print(f"blocked: checkpoint not found at {CHECKPOINT}")
        return 2

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    keys = sorted(payload.keys())
    saved = {
        "checkpoint_sha256": sha256(CHECKPOINT),
        "checkpoint_filename": CHECKPOINT.name,
        "checkpoint_size_bytes": CHECKPOINT.stat().st_size,
        "arch": payload.get("arch"),
        "epoch": payload.get("epoch"),
        "threshold": payload.get("threshold"),
        "crop": payload.get("crop"),
        "stride": payload.get("stride"),
        "top_pixels": payload.get("top_pixels"),
        "state_dict_entries": len(payload.get("model", {})),
        "state_dict_keys_sample": sorted(payload.get("model", {}).keys())[:8],
        "top_level_keys": keys,
        "saved_val_metrics": payload.get("val_metrics"),
    }

    metrics = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.is_file() else {}
    history = json.loads(HISTORY.read_text(encoding="utf-8")) if HISTORY.is_file() else []
    validation = metrics.get("validation", {})
    saved_metrics = payload.get("val_metrics", {})
    comparison = {
        "validation_threshold_equal": saved_metrics.get("threshold") == validation.get("threshold"),
        "validation_accuracy_equal": saved_metrics.get("accuracy") == validation.get("accuracy"),
        "validation_roc_auc_equal": saved_metrics.get("roc_auc") == validation.get("roc_auc"),
        "validation_average_precision_equal": saved_metrics.get("average_precision") == validation.get("average_precision"),
        "best_epoch_in_history": any(item.get("epoch") == metrics.get("best_epoch") for item in history),
        "history_length": len(history),
    }

    settings_payload = json.dumps(Settings().model_dump(), sort_keys=True, default=str)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_revision": git_revision(),
        "config_hash": hashlib.sha256(settings_payload.encode("utf-8")).hexdigest(),
        "checkpoint": saved,
        "artifacts": {
            "metrics.json": sha256(METRICS) if METRICS.is_file() else None,
            "history.json": sha256(HISTORY) if HISTORY.is_file() else None,
            "predictions.csv": sha256(PREDICTIONS) if PREDICTIONS.is_file() else None,
            "aiforge_unet_inference_reference.py": sha256(REFERENCE) if REFERENCE.is_file() else None,
        },
        "metrics_json": metrics,
        "comparison": comparison,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "notes": [
            "The checkpoint hash is computed from the served file. It is not inserted into historical metrics.",
            "A matching hash does not by itself prove that the historical run produced this file; it shows the artifacts agree.",
        ],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint_sha256": saved["checkpoint_sha256"], "epoch": saved["epoch"], "threshold": saved["threshold"], "comparison": comparison}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
