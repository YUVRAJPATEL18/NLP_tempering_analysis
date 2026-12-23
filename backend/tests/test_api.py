"""API behaviour with a mocked model. These tests do not measure model accuracy."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main_module
from app.config import Settings
from app.model import ARCH

from .helpers import FakePredictor, jpeg_bytes, pdf_bytes, png_bytes

SHA = "a" * 64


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
    }
    values.update(overrides)
    return Settings(**values)


def make_checkpoint(fake: FakePredictor) -> SimpleNamespace:
    return SimpleNamespace(
        filename="unet_best.pt",
        sha256=SHA,
        parameter_count=24_438_689,
        size_bytes=97_921_345,
        metadata=fake.metadata,
    )


def build_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, score: float, threshold: float = 0.6):
    fake = FakePredictor(score, threshold=threshold)
    checkpoint = make_checkpoint(fake)
    monkeypatch.setattr(main_module, "load_checkpoint", lambda *args, **kwargs: checkpoint)
    monkeypatch.setattr(main_module, "Predictor", lambda checkpoint, batch_size=16: fake)
    return TestClient(main_module.create_app(make_settings(tmp_path))), fake


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with build_client(tmp_path, monkeypatch, 0.2)[0] as test_client:
        yield test_client


@pytest.fixture()
def above_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with build_client(tmp_path, monkeypatch, 0.9)[0] as test_client:
        yield test_client


def test_health_reports_ready(client: TestClient):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["ready"] is True
    assert body["checkpoint_filename"] == "unet_best.pt"
    assert body["page_threshold"] == pytest.approx(0.6)
    assert body["limits"]["max_tiles_per_page"] == 400


def test_alias_routes_exist(client: TestClient):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/model-info").status_code == 200
    assert client.get("/api/models").status_code == 200


def test_models_endpoint_reports_trufor_unavailable(client: TestClient):
    body = client.get("/models").json()
    ids = {model["id"]: model for model in body["models"]}
    assert ids["unet"]["available"] is True
    assert ids["trufor"]["available"] is False
    assert "not installed" in ids["trufor"]["reason"].lower()
    assert body["fusion"]["available"] is False


def test_predict_with_trufor_unavailable_returns_501(client: TestClient):
    response = client.post(
        "/predict", files={"file": ("page.png", png_bytes(700, 500), "image/png")}, data={"model": "trufor"}
    )
    assert response.status_code == 501
    assert response.json()["error"]["code"] == "model_not_available"


def test_model_info_describes_tiling_and_scores(client: TestClient):
    body = client.get("/model-info").json()
    assert body["architecture"] == ARCH
    assert body["crop_side"] == 512
    assert body["infer_stride"] == 384
    assert body["top_pixels"] == 200
    assert body["epoch"] == 7
    assert body["score_is_calibrated_probability"] is False
    assert body["tiling"]["aggregation"] == "page score = maximum tile score"
    assert any("not a verified edit mask" in limitation or "not a mask" in limitation for limitation in body["limitations"])
    assert body["parity"]["architecture"] == ARCH


def test_inspect_image_reports_one_page(client: TestClient):
    body = client.post("/inspect", files={"file": ("page.png", png_bytes(700, 500), "image/png")}).json()
    assert body["page_count"] == 1
    assert body["pages"] == [{"page_number": 1, "width": 700, "height": 500}]
    assert body["kind"] == "image"


def test_predict_below_threshold(client: TestClient):
    body = client.post("/predict", files={"file": ("page.png", png_bytes(700, 500), "image/png")}).json()
    page = body["pages"][0]
    assert page["tiles_evaluated"] == 2
    assert page["score"] == pytest.approx(0.2)
    assert page["score_is_calibrated_probability"] is False
    assert page["above_threshold"] is False
    assert page["label"] == "no_strong_signal"
    assert page["headline"] == (
        "The model found no strong sign of an edit made with AI on this page. "
        "This does not prove the page is genuine."
    )
    assert page["candidate_tiles"] == []
    assert len(page["ranked_tiles"]) == 2
    assert body["model"]["page_threshold"] == pytest.approx(0.6)
    assert body["document"]["source_persisted"] is False
    assert body["document"]["kind"] == "image"
    assert "cannot verify the issuer" in body["disclaimer"]
    assert any("not a verified edit mask" in warning for warning in body["warnings"])


def test_predict_above_threshold_returns_candidate_tiles(above_client: TestClient):
    page = above_client.post("/predict", files={"file": ("page.jpg", jpeg_bytes(), "image/jpeg")}).json()["pages"][0]
    assert page["above_threshold"] is True
    assert page["label"] == "review_recommended"
    assert page["headline"] == (
        "The model saw a possible edit made with AI on this page. Please check it by hand."
    )
    assert page["candidate_tiles"]
    first = page["candidate_tiles"][0]
    assert set(first) == {"x", "y", "width", "height", "score", "rank"}
    assert first["rank"] == 1
    assert page["score"] == pytest.approx(0.9)


def test_predict_preview_and_heatmap_decode(client: TestClient):
    page = client.post("/predict", files={"file": ("page.png", png_bytes(2000, 3000), "image/png")}).json()["pages"][0]

    preview = page["preview"]
    preview_image = Image.open(io.BytesIO(base64.b64decode(preview["data_base64"])))
    assert preview_image.format == "JPEG"
    assert (preview_image.width, preview_image.height) == (preview["width"], preview["height"])
    assert preview["width"] <= 1400
    assert preview["scale"] == pytest.approx(preview["width"] / 2000)

    heatmap = page["heatmap"]
    heatmap_image = Image.open(io.BytesIO(base64.b64decode(heatmap["data_base64"])))
    assert heatmap_image.format == "PNG"
    assert heatmap_image.mode == "RGBA"
    assert (heatmap_image.width, heatmap_image.height) == (heatmap["width"], heatmap["height"])
    assert max(heatmap_image.size) <= 384
    assert heatmap["page_width"] == 2000
    assert heatmap["page_height"] == 3000
    assert "not a verified edit mask" in heatmap["note"]


def test_predict_pdf_page_selection(client: TestClient):
    body = client.post(
        "/predict",
        files={"file": ("doc.pdf", pdf_bytes(pages=2), "application/pdf")},
        data={"pages": "2"},
    ).json()
    assert body["document"]["kind"] == "pdf"
    assert body["document"]["page_count"] == 2
    assert body["document"]["analyzed_pages"] == [2]
    assert [page["page_number"] for page in body["pages"]] == [2]
    assert body["pages"][0]["tiles_evaluated"] == 6
    assert any("not analyzed" in warning for warning in body["warnings"])


def test_predict_rejects_more_pages_than_limit(client: TestClient):
    response = client.post(
        "/predict",
        files={"file": ("doc.pdf", pdf_bytes(pages=5), "application/pdf")},
        data={"pages": "1,2,3,4"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "too_many_selected_pages"


def test_predict_rejects_unavailable_baseline(client: TestClient):
    response = client.post(
        "/predict",
        files={"file": ("page.png", png_bytes(700, 500), "image/png")},
        data={"model": "trufor"},
    )
    assert response.status_code == 501
    body = response.json()["error"]
    assert body["code"] == "model_not_available"
    assert "not installed" in body["hint"].lower()


def test_predict_rejects_unsupported_type(client: TestClient):
    response = client.post("/predict", files={"file": ("notes.txt", b"plain text", "text/plain")})
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_type"


def test_predict_rejects_empty_file(client: TestClient):
    response = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "empty_file"


def test_predict_rejects_malformed_image(client: TestClient):
    response = client.post("/predict", files={"file": ("broken.png", b"\x89PNG\r\n\x1a\nnope", "image/png")})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "malformed_image"


def test_predict_rejects_malformed_pdf(client: TestClient):
    response = client.post("/predict", files={"file": ("broken.pdf", b"%PDF-1.4\nnot really", "application/pdf")})
    assert response.status_code == 422
    assert response.json()["error"]["code"] in {"malformed_pdf", "empty_pdf"}


def test_predict_rejects_out_of_range_page(client: TestClient):
    response = client.post(
        "/predict",
        files={"file": ("doc.pdf", pdf_bytes(pages=2), "application/pdf")},
        data={"pages": "9"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_page_selection"


def test_upload_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake = FakePredictor(0.2)
    monkeypatch.setattr(main_module, "load_checkpoint", lambda *args, **kwargs: make_checkpoint(fake))
    monkeypatch.setattr(main_module, "Predictor", lambda checkpoint, batch_size=16: fake)
    settings = make_settings(tmp_path, max_upload_mb=0.001)
    with TestClient(main_module.create_app(settings)) as client:
        response = client.post("/predict", files={"file": ("big.png", png_bytes(700, 500), "image/png")})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


def test_missing_checkpoint_disables_screening(tmp_path: Path):
    settings = make_settings(tmp_path, model_checkpoint_path=str(tmp_path / "absent.pt"))
    with TestClient(main_module.create_app(settings)) as client:
        health = client.get("/health").json()
        assert health["status"] == "model_not_configured"
        assert health["ready"] is False
        assert "No checkpoint" in health["setup_error"]["message"]

        response = client.post("/predict", files={"file": ("page.png", png_bytes(), "image/png")})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "checkpoint_incompatible"

        info = client.get("/model-info")
        assert info.status_code == 503
        assert info.json()["error"]["code"] == "checkpoint_incompatible"


def test_benchmarks_endpoint_reports_missing_file(client: TestClient):
    body = client.get("/benchmarks").json()
    assert body["status"] == "missing"
    assert body["sections"] == []
    assert "AIForge-Doc v2" in body["evaluation_note"]


def test_quick_scan_reduces_large_image_only_when_requested(client: TestClient):
    files = {"file": ("page.png", png_bytes(1024, 768), "image/png")}
    full = client.post("/api/predict", files=files).json()
    quick = client.post("/api/predict", files=files, data={"quick": "true"}).json()
    assert full["pages"][0]["width"] == 1024
    assert full["pages"][0]["tiles_evaluated"] > 1
    page = quick["pages"][0]
    assert (page["width"], page["height"], page["tiles_evaluated"]) == (512, 384, 1)
    assert "Small edits" in quick["warnings"][0]


def test_fast_native_region_is_bounded_and_partial(client: TestClient):
    files = {"file": ("page.png", png_bytes(700, 500), "image/png")}
    body = client.post("/api/predict", files=files, data={"fast": "true"}).json()
    page = body["pages"][0]
    assert (page["width"], page["height"]) == (700, 500)
    assert page["score_basis"] == "selected_region"
    assert page["crop_side"] == 256 and page["tiles_evaluated"] == 1
    assert page["ranked_tiles"][0]["width"] == 256
    assert body["warnings"][0].startswith("Fast scan")
    assert client.post("/api/predict", files=files, data={"quick": "true", "fast": "true"}).status_code == 422
