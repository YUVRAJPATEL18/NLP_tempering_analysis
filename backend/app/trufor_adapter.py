"""Inference adapter for the official TruFor model.

TruFor (Guillaro et al., CVPR 2023) is a general image-forgery detector. The code and
weights come from the authors' repository and are licensed for informational and
nonprofit use only. They are not part of this repository and are never downloaded
automatically. Set ``TRUFOR_CODE_PATH`` and ``TRUFOR_WEIGHTS_PATH`` to use them.

The adapter calls the authors' own network and config. It does not re-implement the
model. Input follows ``TruFor_train_test/test.py``: RGB float in [0, 1] divided by 256,
at the page's own size (downscaled only when the page is very large).
"""

from __future__ import annotations

import base64
import io
import logging
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import language, preprocess
from .checkpoint import sha256_file
from .config import resolve_project_path
from .documents import PageImage
from .errors import AppError
from .inference import _heatmap_rgba, encode_preview

logger = logging.getLogger(__name__)

ARCHITECTURE = "trufor_cmx_segformer_b2"
CONFIG_NAME = "trufor_ph3.yaml"
MAX_CANDIDATE_TILES = 8
MAX_RANKED_TILES = 5


@dataclass
class TruForOutput:
    score: float | None
    probability_map: np.ndarray  # float32, [0, 1], at the model input size
    input_size: tuple[int, int]  # (width, height) actually sent to the model


class TruForPredictor:
    """Lazily loads the authors' model once, then scores one image at a time."""

    def __init__(
        self,
        code_path: Path,
        weights_path: Path,
        max_side: int,
        *,
        expected_weights_sha256: str | None = None,
        allow_legacy_load: bool = False,
    ) -> None:
        self.code_path = code_path.expanduser().resolve()
        self.weights_path = weights_path.expanduser().resolve()
        self.max_side = max_side
        self.expected_weights_sha256 = expected_weights_sha256
        self.allow_legacy_load = allow_legacy_load
        self._model = None
        self._epoch: int | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def epoch(self) -> int | None:
        return self._epoch

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch  # local import keeps server start-up light

            if self.expected_weights_sha256 and self.expected_weights_sha256.strip():
                digest = sha256_file(self.weights_path)
                expected = self.expected_weights_sha256.strip().lower()
                if digest.lower() != expected:
                    raise AppError(
                        "trufor_weights_mismatch",
                        "TruFor weights SHA-256 does not match TRUFOR_WEIGHTS_SHA256. Loading was aborted.",
                        status_code=503,
                        hint=f"Expected {expected[:12]}..., got {digest[:12]}...",
                    )

            root = str(self.code_path)
            if root not in sys.path:
                sys.path.insert(0, root)

            from lib.config import config

            cfg = config.clone()
            cfg.defrost()
            cfg.merge_from_file(str(self.code_path / "lib" / "config" / CONFIG_NAME))
            cfg.merge_from_list(["TEST.MODEL_FILE", str(self.weights_path)])
            cfg.freeze()

            from lib.models.cmx.builder_np_conf import EncoderDecoder

            model = EncoderDecoder(cfg=cfg)

            try:
                checkpoint = torch.load(str(self.weights_path), map_location="cpu", weights_only=True)
            except Exception as exc:  # noqa: BLE001 - restricted load by default, no silent fallback
                pinned = bool(self.expected_weights_sha256 and self.expected_weights_sha256.strip())
                if not (self.allow_legacy_load and pinned):
                    raise AppError(
                        "trufor_checkpoint_unsafe",
                        "The TruFor weights could not be loaded with restricted deserialization.",
                        status_code=503,
                        hint=(
                            "The official .pth.tar archive is a legacy pickle. Pin TRUFOR_WEIGHTS_SHA256 "
                            "and set TRUFOR_ALLOW_LEGACY_LOAD=1 only if you trust that exact file."
                        ),
                    ) from exc
                logger.warning(
                    "TruFor weights are a legacy pickle; loading because SHA-256 is pinned and legacy load is enabled"
                )
                checkpoint = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
            if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
                raise AppError(
                    "trufor_checkpoint_layout",
                    "The TruFor archive does not contain a `state_dict` entry.",
                    status_code=503,
                )
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            self._epoch = int(checkpoint["epoch"]) if "epoch" in checkpoint else None
            self._model = model
            logger.info(
                "loaded TruFor from %s (epoch %s, %d MB)",
                self.weights_path,
                self._epoch,
                self.weights_path.stat().st_size // (1024 * 1024),
            )

    def predict(self, image: Image.Image, max_side: int | None = None) -> TruForOutput:
        if self.weights_path.suffix != ".onnx":
            self.load()
        limit = max_side or self.max_side
        working = image if image.mode == "RGB" else image.convert("RGB")
        if max(working.size) > limit:
            scale = limit / max(working.size)
            working = working.resize(
                (max(1, round(working.width * scale)), max(1, round(working.height * scale))),
                Image.Resampling.LANCZOS,
            )

        # The authors' test loop divides by 256, not 255.
        array = np.asarray(working, dtype=np.float32) / 256.0
        if self.weights_path.suffix == ".onnx":
            from .ort_cpu import run
            if min(working.size) < 32:
                raise AppError("image_too_small", "TruFor needs at least 32 pixels on each side after scaling.", status_code=400)
            heat, score = run(self.weights_path, np.ascontiguousarray(array.transpose(2, 0, 1))[None])
            self._epoch = 81
            return TruForOutput(float(score.item()), heat, working.size)
        import torch
        tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))[None]
        with self._lock, torch.inference_mode():
            out, _conf, det, _npp = self._model(tensor)
            score = float(torch.sigmoid(det).item()) if det is not None else None
            probability = torch.softmax(out.float(), dim=1)[0, 1].cpu().numpy().astype(np.float32)
        return TruForOutput(score=score, probability_map=probability, input_size=working.size)


def availability(settings) -> dict:
    """Describe whether TruFor can run, without loading it."""
    code = resolve_project_path(settings.trufor_code_path) if settings.trufor_code_path else None
    weights = resolve_project_path(settings.trufor_weights_path) if settings.trufor_weights_path else None
    code_ok = bool(code and (code / "lib" / "config" / CONFIG_NAME).is_file())
    weights_ok = bool(weights and weights.is_file())
    if weights and weights.suffix == ".onnx":
        code_ok = weights.with_suffix(".data").is_file()
    missing = []
    if not code_ok:
        missing.append("code")
    if not weights_ok:
        missing.append("weights")
    if missing:
        return {
            "available": False,
            "status": "not_installed",
            "reason": language.TRUFOR_UNAVAILABLE,
            "missing": missing,
        }
    return {
        "available": True,
        "status": "ready",
        "reason": (
            "The official TruFor code and weights are installed. Scores are produced on demand and "
            "reported separately from the U-Net."
        ),
        "missing": [],
    }


MAP_FLOOR = 0.25


def _probability_heatmap(probability: np.ndarray, page_width: int, page_height: int, max_side: int) -> dict:
    # Values below the floor are drawn as no reaction. TruFor maps often have a low, even
    # background; without the floor the whole page looks red even at a low score.
    scaled = np.clip((probability - MAP_FLOOR) / (1.0 - MAP_FLOOR), 0.0, 1.0)
    quantized = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    rgba, width, height = _heatmap_rgba(quantized, max_side)
    buffer = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG", optimize=True)
    return {
        "mime_type": "image/png",
        "width": width,
        "height": height,
        "page_width": page_width,
        "page_height": page_height,
        "model_scale": page_width / max(1, probability.shape[1]),
        "data_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "note": (
            "TruFor localization map, downsampled and drawn over the page. Values below "
            f"{MAP_FLOOR:g} are drawn as no reaction. It is approximate model output, not a verified edit mask."
        ),
    }


def analyze_trufor_page(page: PageImage, predictor: TruForPredictor, settings) -> dict:
    result = predictor.predict(page.image, max_side=settings.trufor_max_side)
    image = page.image
    probability = result.probability_map
    height, width = probability.shape

    scale_x = width / image.width
    scale_y = height / image.height
    tiles = preprocess.tile_grid(image.width, image.height, 512, 384)
    scored: list[tuple[preprocess.Tile, float]] = []
    for tile in tiles:
        x0 = max(0, min(width - 1, int(tile.x * scale_x)))
        x1 = max(x0 + 1, min(width, int(round((tile.x + tile.width) * scale_x))))
        y0 = max(0, min(height - 1, int(tile.y * scale_y)))
        y1 = max(y0 + 1, min(height, int(round((tile.y + tile.height) * scale_y))))
        scored.append((tile, float(probability[y0:y1, x0:x1].mean())))

    threshold = float(settings.trufor_score_threshold)
    if result.score is None:
        page_score = None
        score_kind = "unavailable"
        score_basis = "unavailable"
        above = False
        label = "score_unavailable"
        headline = language.TRUFOR_SCORE_UNAVAILABLE
    else:
        page_score = float(result.score)
        score_kind = "model_score"
        score_basis = "whole_image_detection_head"
        above = page_score >= threshold
        label = language.label_for(above)
        headline = language.trufor_status_for(above)

    ranked = sorted(scored, key=lambda item: item[1], reverse=True)
    candidates = [item for item in ranked if item[1] >= threshold][:MAX_CANDIDATE_TILES]

    resized = result.input_size != image.size
    from .fields import describe_fields, regions
    proposals = regions(probability >= .75, sx=1/scale_x, sy=1/scale_y) if above else []
    return {
        "review_fields": describe_fields(image, proposals),
        "model_id": "trufor",
        "page_number": page.page_number,
        "width": image.width,
        "height": image.height,
        "render_dpi": page.render_dpi,
        "tiles_evaluated": len(tiles),
        "crop_side": 512,
        "infer_stride": 384,
        "top_pixels": 0,
        "score": page_score,
        "score_kind": score_kind,
        "score_basis": score_basis,
        "window_score_basis": "localization_map_window_mean",
        "score_is_calibrated_probability": False,
        "threshold": threshold,
        "threshold_source": "visual display reference only, not a validated operating point",
        "above_threshold": above,
        "label": label,
        "headline": headline,
        "top_tile_scores": [float(score) for _, score in ranked[:MAX_RANKED_TILES]],
        "candidate_tiles": [
            {**tile.as_dict(), "score": float(score), "rank": index + 1}
            for index, (tile, score) in enumerate(candidates)
        ],
        "ranked_tiles": [
            {
                **tile.as_dict(),
                "score": float(score),
                "rank": index + 1,
                "above_threshold": score >= threshold,
            }
            for index, (tile, score) in enumerate(ranked[:MAX_RANKED_TILES])
        ],
        "heatmap": _probability_heatmap(probability, image.width, image.height, settings.heatmap_max_side),
        "preview": encode_preview(image, settings.preview_max_side),
        "model_input": {
            "width": result.input_size[0],
            "height": result.input_size[1],
            "resized": resized,
        },
    }


def analyze_trufor_pages(
    pages: list[PageImage],
    predictor: TruForPredictor,
    settings,
    *,
    omitted_pages: list[int] | None = None,
) -> dict:
    results = []
    try:
        for page in pages:
            results.append(analyze_trufor_page(page, predictor, settings))
    finally:
        for page in pages:
            page.image.close()

    warnings = [
        language.TRUFOR_SCOPE_WARNING,
        language.TRUFOR_LICENCE_WARNING,
        (
            "The page score comes from TruFor's whole-image detection head. Window scores are the mean of "
            "the TruFor localization map inside each 512 px window and are not per-window detection scores."
        ),
    ]
    if any(result["score"] is None for result in results):
        warnings.append(
            "TruFor did not return a detection-head score for at least one page, so no automated flag was raised."
        )
    if any(result["model_input"]["resized"] for result in results):
        warnings.append(
            f"At least one page was scaled down to {settings.trufor_max_side} px on its long side before "
            "TruFor ran, to keep the run time reasonable. Small edits may be harder to see after scaling."
        )
    if any(page.render_dpi for page in pages):
        warnings.append(
            "PDF pages were rasterized locally at the requested DPI. Coordinates are in the rendered pixel "
            "frame, not PDF points."
        )
    if omitted_pages:
        warnings.append(f"Pages not analyzed in this request: {', '.join(str(number) for number in omitted_pages)}.")
    if any(result["above_threshold"] for result in results):
        warnings.append(
            "TruFor's whole-image detection score exceeded the visual display reference line on at least one page. "
            "This is a general forgery signal, not a finding about who edited the page or how."
        )
    return {"pages": results, "warnings": warnings}


def require_ready(settings) -> None:
    state = availability(settings)
    if not state["available"]:
        raise AppError(
            "model_not_available",
            "TruFor is not installed on this server.",
            status_code=501,
            hint=language.TRUFOR_UNAVAILABLE,
        )
