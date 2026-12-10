"""Benchmark provenance.

Metrics are shown only when they come from the checkpoint that is being served. A metrics
file without a `checkpoint_sha256` field is reported as unverified; a file with a different
checksum is reported as stale and its numbers are withheld.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

from . import language
from .checkpoint import LoadedCheckpoint
from .config import Settings, resolve_project_path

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


def _format_value(value: float | int | bool, *, key: str = "") -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if key == "threshold" or key.endswith("_threshold"):
        return str(value)
    if abs(value) >= 1000:
        return f"{value:,.1f}"
    if 0.9999 < abs(value) < 1.0:
        return str(value)
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _format_confusion(value: list) -> str:
    tn, fp, fn, tp = (int(item) for item in value)
    return f"TN {tn:,}, FP {fp:,}, FN {fn:,}, TP {tp:,}"


def _flatten(prefix: str, payload: dict, out: list[dict]) -> None:
    for key, value in payload.items():
        if key in IGNORED_LEAF_KEYS:
            continue
        label = f"{prefix} {key}".strip() if prefix else key
        if isinstance(value, dict):
            _flatten(label, value, out)
        elif isinstance(value, bool):
            out.append(
                {
                    "key": label,
                    "label": label.replace("_", " "),
                    "value": value,
                    "display": _format_value(value, key=key),
                }
            )
        elif isinstance(value, (int, float)):
            out.append(
                {
                    "key": label,
                    "label": label.replace("_", " "),
                    "value": value,
                    "display": _format_value(value, key=key),
                }
            )
        elif isinstance(value, list) and value:
            if key == "confusion_tn_fp_fn_tp" and len(value) == 4 and all(
                isinstance(item, int) and not isinstance(item, bool) for item in value
            ):
                out.append(
                    {
                        "key": label,
                        "label": "confusion matrix (TN / FP / FN / TP)",
                        "value": value,
                        "display": _format_confusion(value),
                    }
                )
            elif all(isinstance(item, (int, float, str, bool)) for item in value):
                out.append(
                    {
                        "key": label,
                        "label": label.replace("_", " "),
                        "value": value,
                        "display": ", ".join(str(item) for item in value),
                    }
                )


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


def _check_operating_point(sections: list[dict], checkpoint: LoadedCheckpoint) -> tuple[bool, str | None]:
    metadata = getattr(checkpoint, "metadata", None)
    if metadata is None:
        return True, None
    threshold_source = getattr(metadata, "sources", {}).get("threshold")
    served_threshold = getattr(metadata, "page_threshold", None)
    if served_threshold is None:
        return True, None

    recorded_thresholds = []
    for section in sections:
        for metric in section.get("metrics", []):
            key = metric.get("key", "")
            value = metric.get("value")
            if (key == "threshold" or key.endswith(" threshold")) and isinstance(value, (int, float)):
                recorded_thresholds.append((section["id"], float(value)))

    mismatched = [
        (section_id, val)
        for section_id, val in recorded_thresholds
        if not math.isclose(val, float(served_threshold), rel_tol=0.0, abs_tol=1e-12)
    ]
    if threshold_source == "MODEL_PAGE_THRESHOLD" or mismatched:
        detail = (
            f"Recorded metrics use threshold {mismatched[0][1]!r}, while the served threshold is {served_threshold!r}."
            if mismatched
            else f"MODEL_PAGE_THRESHOLD overrides the checkpoint threshold to {served_threshold!r}."
        )
        return False, f"Served operating point differs from recorded metrics. {detail}"
    return True, None


def load_benchmarks(settings: Settings, checkpoint: LoadedCheckpoint | None) -> dict:
    metrics_path = resolve_project_path(settings.benchmark_metrics_path)
    predictions_path = resolve_project_path(settings.benchmark_predictions_path)
    history_path = resolve_project_path(settings.benchmark_history_path)
    base = {
        "metrics_file": _file_fingerprint(metrics_path),
        "predictions_file": _file_fingerprint(predictions_path),
        "history_file": _file_fingerprint(history_path),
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
    operating_point_matches, operating_point_note = _check_operating_point(sections, checkpoint)
    payload = {
        **base,
        "served_checkpoint": {"filename": checkpoint.filename, "sha256": checkpoint.sha256},
        "claimed_checkpoint": {"filename": claimed_name, "sha256": claimed_sha},
        "dataset": _dataset_attribution(metrics),
        "sections": sections,
        "has_test_section": any("test" in section["id"].lower() for section in sections),
        "operating_point_matches": operating_point_matches,
        "operating_point_note": operating_point_note,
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
