"""TruFor adapter tests with a stub model. No TruFor weights are needed or loaded."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.documents import PageImage
from app.trufor_adapter import TruForOutput, analyze_trufor_pages


class StubTruFor:
    epoch = 81

    def __init__(self, score: float, probability: float, input_size: tuple[int, int] | None = None) -> None:
        self.score = score
        self.probability = probability
        self.input_size = input_size

    def predict(self, image: Image.Image, max_side: int | None = None) -> TruForOutput:
        width, height = self.input_size or image.size
        probability = np.full((height // 2, width // 2), self.probability, dtype=np.float32)
        return TruForOutput(score=self.score, probability_map=probability, input_size=(width, height))


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "model_checkpoint_path": str(tmp_path / "unet_best.pt"),
        "benchmark_metrics_path": str(tmp_path / "metrics.json"),
        "benchmark_predictions_path": str(tmp_path / "predictions.csv"),
        "benchmark_history_path": str(tmp_path / "history.json"),
        "frontend_dist": str(tmp_path / "no-frontend"),
        "trufor_code_path": None,
        "trufor_weights_path": None,
        "trufor_score_threshold": 0.5,
        "cors_allow_origins": "",
    }
    values.update(overrides)
    return Settings(**values)


def page(size: tuple[int, int] = (900, 1200), number: int = 1) -> PageImage:
    return PageImage(page_number=number, image=Image.new("RGB", size, "white"), render_dpi=None)


def test_flagged_page_reports_windows_and_heatmap(tmp_path: Path):
    settings = make_settings(tmp_path)
    result = analyze_trufor_pages([page()], StubTruFor(0.82, 0.9), settings)
    data = result["pages"][0]

    assert data["above_threshold"] is True
    assert data["label"] == "review_recommended"
    assert "TruFor flagged this page" in data["headline"]
    assert data["score"] == pytest.approx(0.82)
    assert data["threshold"] == pytest.approx(0.5)
    assert data["tiles_evaluated"] > 1
    assert data["candidate_tiles"]
    assert all(tile["score"] == pytest.approx(0.9, abs=1e-6) for tile in data["candidate_tiles"])

    heatmap = data["heatmap"]
    image = Image.open(io.BytesIO(base64.b64decode(heatmap["data_base64"])))
    assert image.mode == "RGBA"
    assert heatmap["model_scale"] == pytest.approx(2.0)

    preview = Image.open(io.BytesIO(base64.b64decode(data["preview"]["data_base64"])))
    assert preview.width <= settings.preview_max_side

    joined = " ".join(result["warnings"])
    assert "not trained on AIForge-Doc v2" in joined
    assert "nonprofit" in joined


def test_low_score_page_has_no_candidates(tmp_path: Path):
    settings = make_settings(tmp_path)
    result = analyze_trufor_pages([page()], StubTruFor(0.12, 0.05), settings)
    data = result["pages"][0]

    assert data["above_threshold"] is False
    assert data["label"] == "no_strong_signal"
    assert "does not prove the page is genuine" in data["headline"]
    assert data["candidate_tiles"] == []
    assert data["ranked_tiles"]
    assert len(data["ranked_tiles"]) <= 5


def test_page_scaled_down_is_reported(tmp_path: Path):
    settings = make_settings(tmp_path)
    result = analyze_trufor_pages([page((4000, 3000))], StubTruFor(0.7, 0.2, input_size=(1280, 960)), settings)

    assert result["pages"][0]["model_input"]["resized"] is True
    assert any("scaled down" in warning for warning in result["warnings"])


def test_page_image_is_closed(tmp_path: Path):
    settings = make_settings(tmp_path)
    subject = page()
    analyze_trufor_pages([subject], StubTruFor(0.2, 0.1), settings)
    with pytest.raises(ValueError):
        subject.image.getpixel((0, 0))
