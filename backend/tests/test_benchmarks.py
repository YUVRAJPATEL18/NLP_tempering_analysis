"""Benchmark provenance rules: only metrics from the served checkpoint are shown."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from app.benchmarks import load_benchmarks
from app.config import Settings

SHA = "b" * 64


def settings(tmp_path: Path) -> Settings:
    return Settings(
        benchmark_metrics_path=str(tmp_path / "metrics.json"),
        benchmark_predictions_path=str(tmp_path / "predictions.csv"),
    )


def checkpoint() -> SimpleNamespace:
    return SimpleNamespace(filename="best_checkpoint.pt", sha256=SHA)


def write_metrics(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_verified_metrics_are_shown(tmp_path: Path):
    write_metrics(
        tmp_path,
        {
            "checkpoint_sha256": SHA,
            "checkpoint_filename": "best_checkpoint.pt",
            "dataset": {"name": "AIForge-Doc", "license": "CC BY-NC 4.0"},
            "validation": {"accuracy": 0.94, "roc_auc": 0.9812},
            "test": {"accuracy": 0.91},
        },
    )
    result = load_benchmarks(settings(tmp_path), checkpoint())
    assert result["status"] == "verified"
    titles = [section["title"] for section in result["sections"]]
    assert titles == ["Validation", "Test"]
    assert result["dataset"]["name"] == "AIForge-Doc"
    assert result["dataset"]["license"] == "CC BY-NC 4.0"
    assert result["has_test_section"] is True


def test_stale_metrics_are_withheld(tmp_path: Path):
    write_metrics(tmp_path, {"checkpoint_sha256": "c" * 64, "validation": {"accuracy": 0.99}})
    result = load_benchmarks(settings(tmp_path), checkpoint())
    assert result["status"] == "stale"
    assert result["sections"] == []
    assert "different checkpoint" in result["message"]


def test_metrics_without_checksum_are_unverified(tmp_path: Path):
    write_metrics(tmp_path, {"validation": {"accuracy": 0.9}})
    result = load_benchmarks(settings(tmp_path), checkpoint())
    assert result["status"] == "unverified_provenance"
    assert result["sections"]


def test_invalid_json_is_reported(tmp_path: Path):
    (tmp_path / "metrics.json").write_text("{not json", encoding="utf-8")
    result = load_benchmarks(settings(tmp_path), checkpoint())
    assert result["status"] == "invalid"


def test_nested_splits_are_supported(tmp_path: Path):
    write_metrics(
        tmp_path,
        {
            "provenance": {"checkpoint_sha256": SHA},
            "splits": {"validation": {"f1": 0.88}, "test": {"f1": 0.86}},
        },
    )
    result = load_benchmarks(settings(tmp_path), checkpoint())
    assert result["status"] == "verified"
    assert [section["id"] for section in result["sections"]] == ["validation", "test"]


def test_no_model_means_no_metrics(tmp_path: Path):
    result = load_benchmarks(settings(tmp_path), None)
    assert result["status"] == "no_model"
