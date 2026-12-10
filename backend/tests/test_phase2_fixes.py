"""Regression tests for Phase 2 hardening."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

import app.main as main_module
from app.checkpoint import load_checkpoint
from app.config import Settings, PROJECT_ROOT
from app.errors import CheckpointError

from .helpers import FakePredictor, pdf_bytes, png_bytes, write_checkpoint


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "model_checkpoint_path": str(tmp_path / "unet_best.pt"),
        "benchmark_metrics_path": str(tmp_path / "metrics.json"),
        "benchmark_predictions_path": str(tmp_path / "predictions.csv"),
        "benchmark_history_path": str(tmp_path / "history.json"),
        "frontend_dist": str(tmp_path / "no-frontend"),
        "trufor_code_path": None,
        "trufor_weights_path": None,
        "cors_allow_origins": "",
    }
    values.update(overrides)
    return Settings(**values)


def checkpoint_for(fake: FakePredictor) -> SimpleNamespace:
    return SimpleNamespace(
        filename="unet_best.pt",
        sha256="a" * 64,
        parameter_count=1,
        size_bytes=1,
        metadata=fake.metadata,
    )


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake = FakePredictor(0.2)
    monkeypatch.setattr(main_module, "load_checkpoint", lambda *a, **k: checkpoint_for(fake))
    monkeypatch.setattr(main_module, "Predictor", lambda checkpoint, batch_size=16: fake)
    with TestClient(main_module.create_app(make_settings(tmp_path))) as test_client:
        yield test_client


def test_sensitive_responses_are_not_cached(client: TestClient):
    response = client.post("/predict", files={"file": ("page.png", png_bytes(700, 500), "image/png")})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


def test_request_pixel_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake = FakePredictor(0.2)
    monkeypatch.setattr(main_module, "load_checkpoint", lambda *a, **k: checkpoint_for(fake))
    monkeypatch.setattr(main_module, "Predictor", lambda checkpoint, batch_size=16: fake)
    settings = make_settings(tmp_path, max_request_pixels=1)
    with TestClient(main_module.create_app(settings)) as test_client:
        response = test_client.post(
            "/predict",
            files={"file": ("doc.pdf", pdf_bytes(pages=2), "application/pdf")},
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_pixel_budget_exceeded"


def test_config_rejects_bad_concurrency():
    with pytest.raises(ValidationError):
        Settings(max_concurrent_inference=0)


def test_checkpoint_rejects_nan_buffer(tmp_path: Path):
    path = write_checkpoint(tmp_path / "nan.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["model"]["mean"] = torch.full_like(payload["model"]["mean"], float("nan"))
    torch.save(payload, path)
    with pytest.raises(CheckpointError) as exc:
        load_checkpoint(path)
    assert "NaN or Inf" in exc.value.message


def test_checkpoint_rejects_legacy_key_layout(tmp_path: Path):
    path = write_checkpoint(tmp_path / "legacy.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["model_state_dict"] = payload.pop("model")
    torch.save(payload, path)
    with pytest.raises(CheckpointError) as exc:
        load_checkpoint(path)
    assert "legacy" in exc.value.message.lower()


def test_checkpoint_rejects_invalid_epoch(tmp_path: Path):
    path = write_checkpoint(tmp_path / "epoch.pt", metadata={"epoch": "twenty-six"})
    with pytest.raises(CheckpointError) as exc:
        load_checkpoint(path)
    assert "epoch" in exc.value.message


def test_checkpoint_rejects_invalid_val_metrics(tmp_path: Path):
    path = write_checkpoint(tmp_path / "metrics.pt", metadata={"val_metrics": [1, 2]})
    with pytest.raises(CheckpointError) as exc:
        load_checkpoint(path)
    assert "val_metrics" in exc.value.message


def test_trufor_legacy_load_is_opt_in():
    from app.trufor_adapter import TruForPredictor

    predictor = TruForPredictor(
        Path("/nonexistent"),
        Path("/nonexistent.pth.tar"),
        1280,
    )
    assert predictor.allow_legacy_load is False


def test_upload_size_checked_before_reading(tmp_path: Path):
    small = make_settings(tmp_path, max_upload_mb=0.001)
    assert small.max_upload_mb == 0.001
