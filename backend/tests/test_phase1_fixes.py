"""Regression tests for the Phase 1 audit fixes."""

from __future__ import annotations

import asyncio
import io
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main_module
from app import benchmarks, documents, language
from app.config import Settings, PROJECT_ROOT
from app.documents import _open_raster, render_pages
from app.errors import DocumentError

from .helpers import png_bytes, pdf_bytes, FakePredictor

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake = FakePredictor(0.2)
    checkpoint = _checkpoint(fake)
    monkeypatch.setattr(main_module, "load_checkpoint", lambda *a, **k: checkpoint)
    monkeypatch.setattr(main_module, "Predictor", lambda checkpoint, batch_size=16: fake)
    settings = make_settings(tmp_path)
    with TestClient(main_module.create_app(settings)) as test_client:
        yield test_client


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "model_checkpoint_path": str(tmp_path / "unet_best.pt"),
        "benchmark_metrics_path": str(tmp_path / "metrics.json"),
        "benchmark_predictions_path": str(tmp_path / "predictions.csv"),
        "benchmark_history_path": str(tmp_path / "history.json"),
        "frontend_dist": str(tmp_path / "no-frontend"),
        "max_upload_mb": 5,
        "max_pages_per_request": 3,
        "cors_allow_origins": "",
        "trufor_code_path": None,
        "trufor_weights_path": None,
        "request_timeout_seconds": 5,
    }
    values.update(overrides)
    return Settings(**values)


def test_config_resolves_relative_paths_against_project_root(tmp_path: Path):
    settings = Settings(model_checkpoint_path="artifacts/models/unet_best.pt")
    assert settings.model_checkpoint_path == str(PROJECT_ROOT / "artifacts/models/unet_best.pt")
    assert settings.checkpoint_path == (PROJECT_ROOT / "artifacts/models/unet_best.pt").resolve()


def test_privacy_wording_mentions_temporary_buffering():
    note = language.PRIVACY_NOTE
    assert "temporary" in note.lower()
    assert "not written to disk" not in note.lower()
    assert "not retained or logged" in note


def test_ready_endpoint_ok(client: TestClient):
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["ready"] is True


def test_ready_endpoint_not_ready(tmp_path: Path):
    settings = make_settings(tmp_path, model_checkpoint_path=str(tmp_path / "absent.pt"))
    with TestClient(main_module.create_app(settings)) as test_client:
        response = test_client.get("/ready")
        assert response.status_code == 503
        assert response.json()["ready"] is False


def test_predict_inspection_timeout_returns_504(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake = FakePredictor(0.2)
    monkeypatch.setattr(main_module, "load_checkpoint", lambda *a, **k: _checkpoint(fake))
    monkeypatch.setattr(main_module, "Predictor", lambda checkpoint, batch_size=16: fake)

    def slow_describe(data, settings):
        time.sleep(0.2)
        return None

    monkeypatch.setattr(main_module, "describe", slow_describe)
    settings = make_settings(tmp_path, request_timeout_seconds=0.05)
    with TestClient(main_module.create_app(settings)) as test_client:
        response = test_client.post("/predict", files={"file": ("page.png", png_bytes(700, 500), "image/png")})
        assert response.status_code == 504
        assert response.json()["error"]["code"] == "processing_timeout"


def _checkpoint(fake):
    from types import SimpleNamespace

    return SimpleNamespace(
        filename="unet_best.pt",
        sha256="a" * 64,
        parameter_count=1,
        size_bytes=1,
        metadata=fake.metadata,
    )


def test_benchmarks_threshold_full_precision():
    assert benchmarks._format_value(0.9999959170818329, key="threshold") == "0.9999959170818329"


def test_benchmarks_confusion_matrix_display():
    result = benchmarks._format_confusion([285, 12, 12, 285])
    assert "TN 285" in result and "TP 285" in result


def test_predict_payload_includes_scoring_rule_and_model_input(client: TestClient):
    body = client.post("/predict", files={"file": ("page.png", png_bytes(700, 500), "image/png")}).json()
    assert "scoring_rule" in body["model"]
    assert body["pages"][0]["model_input"] is not None
    assert body["pages"][0]["model_input"]["resized"] is False


def test_alpha_png_composited_on_white():
    image = Image.new("RGBA", (16, 16), (255, 0, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    result = _open_raster(buffer.getvalue(), make_settings(Path("/tmp")))
    assert result.getpixel((0, 0)) == (255, 255, 255)
    result.close()


def test_dpi_zero_rejected():
    with pytest.raises(DocumentError) as exc:
        render_pages(pdf_bytes(pages=1), make_settings(Path("/tmp")), [1], dpi=0)
    assert exc.value.code == "invalid_dpi"


def test_setup_banner_names():
    text = (PROJECT_ROOT / "frontend/src/components/SetupBanner.tsx").read_text()
    assert "unet_best.pt" in text
    assert "model_state_dict" not in text
    assert "page_threshold" not in text
