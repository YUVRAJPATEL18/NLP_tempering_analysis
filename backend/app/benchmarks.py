"""Benchmark provenance.

Metrics are shown only when they come from the checkpoint that is being served. A metrics
file without a `checkpoint_sha256` field is reported as unverified; a file with a different
checksum is reported as stale and its numbers are withheld.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from . import language
from .checkpoint import LoadedCheckpoint
from .config import Settings

logger = logging.getLogger(__name__)

IGNORED_LEAF_KEYS = {
    "checkpoint_sha256",
    "checkpoint_filename",
    "checkpoint_path",
    "run_id",
    "created_at",
    "generated_at",
}
SPLIT_KEYS = ("validation", "val", "val_metrics", "holdout", "test", "test_metrics", "train", "metrics")


def _format_value(value: float | int) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if abs(value) >= 1000:
        return f"{value:,.1f}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _flatten(prefix: str, payload: dict, out: list[dict]) -> None:
    for key, value in payload.items():
        if key in IGNORED_LEAF_KEYS:
            continue
        label = f"{prefix} {key}".strip() if prefix else key
        if isinstance(value, dict):
            _flatten(label, value, out)
        elif isinstance(value, bool):
            out.append({"key": label, "label": label.replace("_", " "), "value": value, "display": _format_value(value)})
        elif isinstance(value, (int, float)):
            out.append({"key": label, "label": label.replace("_", " "), "value": value, "display": _format_value(value)})


def _sections(metrics: dict) -> list[dict]:
    sources: dict[str, dict] = {}
    splits = metrics.get("splits")
    if isinstance(splits, dict):
        sources = {name: value for name, value in splits.items() if isinstance(value, dict)}
    if not sources:
        for key in SPLIT_KEYS:
            value = metrics.get(key)
            if isinstance(value, dict):
                sources[key] = value
    if not sources:
        sources = {"reported": metrics}

    sections = []
    for name, payload in sources.items():
        rows: list[dict] = []
        _flatten("", payload, rows)
        if rows:
            sections.append({"id": name, "title": name.replace("_", " ").capitalize(), "metrics": rows})
    return sections


def _dataset_attribution(metrics: dict) -> dict:
    provenance = metrics.get("provenance") if isinstance(metrics.get("provenance"), dict) else {}
    dataset = metrics.get("dataset") or provenance.get("dataset")
    if isinstance(dataset, str):
        dataset = {"name": dataset}
    if not isinstance(dataset, dict):
        dataset = {}
    license_info = metrics.get("license") or dataset.get("license")
    return {
        "name": dataset.get("name"),
        "version": dataset.get("version"),
        "license": license_info,
        "source": dataset.get("source") or dataset.get("url"),
        "notes": dataset.get("notes"),
    }


def _file_fingerprint(path: Path) -> dict:
    if not path.is_file():
        return {"available": False}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"available": True, "filename": path.name, "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def load_benchmarks(settings: Settings, checkpoint: LoadedCheckpoint | None) -> dict:
    metrics_path = Path(settings.benchmark_metrics_path)
    base = {
        "metrics_file": _file_fingerprint(metrics_path),
        "predictions_file": _file_fingerprint(Path(settings.benchmark_predictions_path)),
        "history_file": _file_fingerprint(Path(settings.benchmark_history_path)),
        "evaluation_note": language.METRICS_SCOPE_WARNING,
        "sections": [],
    }
    if checkpoint is None:
        return {**base, "status": "no_model", "message": "Start the server with a valid checkpoint to see metrics."}
    if not metrics_path.is_file():
        return {
            **base,
            "status": "missing",
            "message": "No metrics file found at BENCHMARK_METRICS_PATH. Metrics are not hard-coded.",
        }
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("benchmark metrics could not be parsed: %s", exc.__class__.__name__)
        return {**base, "status": "invalid", "message": "The metrics file is not valid JSON."}
    if not isinstance(metrics, dict):
        return {**base, "status": "invalid", "message": "The metrics file must contain a JSON object."}

    provenance = metrics.get("provenance") if isinstance(metrics.get("provenance"), dict) else {}
    claimed_sha = metrics.get("checkpoint_sha256") or provenance.get("checkpoint_sha256")
    claimed_name = metrics.get("checkpoint_filename") or provenance.get("checkpoint_filename")

    sections = _sections(metrics)
    payload = {
        **base,
        "served_checkpoint": {"filename": checkpoint.filename, "sha256": checkpoint.sha256},
        "claimed_checkpoint": {"filename": claimed_name, "sha256": claimed_sha},
        "dataset": _dataset_attribution(metrics),
        "sections": sections,
        "has_test_section": any("test" in section["id"].lower() for section in sections),
    }

    if not claimed_sha:
        return {
            **payload,
            "status": "unverified_provenance",
            "message": (
                "The metrics file does not record checkpoint_sha256, so these numbers cannot be "
                "tied to the served checkpoint by file. Treat them as unverified and check that "
                "they come from this run."
            ),
        }
    if str(claimed_sha).lower() != checkpoint.sha256.lower():
        return {
            **payload,
            "status": "stale",
            "sections": [],
            "message": (
                "The metrics file belongs to a different checkpoint. Its numbers are withheld so an "
                "older run is not presented as this model's performance."
            ),
        }
    return {**payload, "status": "verified", "message": "Metrics checksum matches the served checkpoint."}
