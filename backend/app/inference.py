"""Whole-page screening: tiling, per-tile pixel scores, heatmap and candidate tiles."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from . import language, preprocess
from .checkpoint import Predictor
from .config import Settings
from .documents import PageImage
from .errors import DocumentError

MAX_CANDIDATE_TILES = 8
MAX_RANKED_TILES = 5


@dataclass
class ScoredTile:
    tile: preprocess.Tile
    score: float


def encode_preview(image: Image.Image, max_side: int) -> dict:
    """Return a JPEG preview of the page plus the scale factor to original pixels."""
    preview = image.copy()
    preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=84, optimize=True)
    return {
        "mime_type": "image/jpeg",
        "width": preview.width,
        "height": preview.height,
        "scale": preview.width / image.width,
        "data_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


def _heatmap_rgba(canvas: np.ndarray, max_side: int) -> tuple[np.ndarray, int, int]:
    """Resize the probability canvas and map it to a translucent red overlay."""
    height, width = canvas.shape
    image = Image.fromarray(canvas, mode="L")
    scale = min(1.0, max_side / max(width, height))
    if scale < 1.0:
        image = image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.BILINEAR)
    values = np.asarray(image, dtype=np.float32) / 255.0
    rgba = np.zeros((values.shape[0], values.shape[1], 4), dtype=np.uint8)
    rgba[..., 0] = 235
    rgba[..., 1] = np.clip(255 * (1.0 - values) * 0.65, 0, 255).astype(np.uint8)
    rgba[..., 2] = 40
    rgba[..., 3] = np.clip(values * 190, 0, 190).astype(np.uint8)
    return rgba, image.width, image.height


def build_heatmap(
    entries: list[tuple[preprocess.Tile, np.ndarray]],
    page_width: int,
    page_height: int,
    crop: int,
    max_side: int,
) -> dict:
    """Combine per-tile probability maps into one page overlay.

    Each tile map covers the crop at model resolution (half the crop side). Overlaps keep the
    highest probability. The result is downsampled; it is model output, not a segmentation mask.
    """
    if not entries:
        raise ValueError("no tile maps to combine")
    first = entries[0][1]
    model_scale = crop / first.shape[0]
    canvas = np.zeros((math.ceil(page_height / model_scale), math.ceil(page_width / model_scale)), dtype=np.uint8)
    for tile, prob_map in entries:
        x0 = int(round(tile.x / model_scale))
        y0 = int(round(tile.y / model_scale))
        x1 = min(canvas.shape[1], x0 + prob_map.shape[1])
        y1 = min(canvas.shape[0], y0 + prob_map.shape[0])
        if x1 <= x0 or y1 <= y0:
            continue
        region = prob_map[: y1 - y0, : x1 - x0]
        np.maximum(canvas[y0:y1, x0:x1], region, out=canvas[y0:y1, x0:x1])

    rgba, width, height = _heatmap_rgba(canvas, max_side)
    buffer = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG", optimize=True)
    return {
        "mime_type": "image/png",
        "width": width,
        "height": height,
        "page_width": page_width,
        "page_height": page_height,
        "model_scale": model_scale,
        "data_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "note": (
            "Translucent model probability overlay. It is approximate model attention, not a "
            "verified edit mask or exact forensic boundary."
        ),
    }


def analyze_page(page: PageImage, predictor: Predictor, settings: Settings, *, focused=False) -> dict:
    metadata = predictor.metadata
    image = page.image
    if focused:
        from dataclasses import replace
        from .region import center
        metadata = replace(metadata, crop_side=256, infer_stride=0)
        cx, cy = center(image) if max(image.size) > 256 else (0, 0)
        x = max(0, min(cx - 128, image.width - 256))
        y = max(0, min(cy - 128, image.height - 256))
        tiles = [preprocess.Tile(x, y, min(256, image.width), min(256, image.height))]
    else:
        tiles = preprocess.tile_grid(image.width, image.height, metadata.crop_side, metadata.infer_stride)
    if len(tiles) > settings.max_tiles_per_page:
        raise DocumentError(
            "too_many_tiles",
            f"Page {page.page_number} needs {len(tiles)} tiles; the limit is {settings.max_tiles_per_page}.",
            hint="Lower the PDF render DPI, split the page, or raise MAX_TILES_PER_PAGE.",
        )

    outputs = predictor.score_tiles(preprocess.iter_tiles(image, tiles, metadata.crop_side))
    scores = [score for score, _ in outputs]
    page_value = preprocess.page_score(scores)
    above_threshold = preprocess.model_score_to_label(page_value, metadata.page_threshold)

    scored = sorted(
        (ScoredTile(tile=tile, score=score) for tile, score in zip(tiles, scores)),
        key=lambda item: item.score,
        reverse=True,
    )
    candidates = [item for item in scored if item.score >= metadata.page_threshold][:MAX_CANDIDATE_TILES]
    ranked = scored[:MAX_RANKED_TILES]

    heatmap = build_heatmap(
        [(tile, prob_map) for tile, (_, prob_map) in zip(tiles, outputs)],
        image.width,
        image.height,
        metadata.crop_side,
        settings.heatmap_max_side,
    )

    from .fields import describe_fields, regions
    proposals = []
    for tile, (score, response) in zip(tiles, outputs):
        if score >= metadata.page_threshold:
            proposals.extend(regions(response[:tile.height, :tile.width] >= 200, tile.x, tile.y))
    return {
        "review_fields": describe_fields(image, proposals),
        "model_id": "unet",
        "page_number": page.page_number,
        "width": image.width,
        "height": image.height,
        "render_dpi": page.render_dpi,
        "tiles_evaluated": len(tiles),
        "crop_side": metadata.crop_side,
        "infer_stride": metadata.infer_stride,
        "top_pixels": metadata.top_pixels,
        "score": float(page_value),
        "score_kind": "model_score",
        "score_basis": "selected_region" if focused else "max_tile_top_k_mean",
        "window_score_basis": "top_k_pixel_mean",
        "score_is_calibrated_probability": False,
        "threshold": metadata.page_threshold,
        "threshold_source": metadata.sources.get("threshold"),
        "above_threshold": above_threshold,
        "label": language.label_for(above_threshold),
        "headline": ("Review the selected region." if above_threshold else "No strong signal in the selected region. Other areas were not checked.") if focused else language.status_for(above_threshold),
        "top_tile_scores": [float(item.score) for item in ranked],
        "candidate_tiles": [
            {**item.tile.as_dict(), "score": float(item.score), "rank": index + 1}
            for index, item in enumerate(candidates)
        ],
        "ranked_tiles": [
            {
                **item.tile.as_dict(),
                "score": float(item.score),
                "rank": index + 1,
                "above_threshold": item.score >= metadata.page_threshold,
            }
            for index, item in enumerate(ranked)
        ],
        "heatmap": heatmap,
        "preview": encode_preview(image, settings.preview_max_side),
        "model_input": {
            "width": 256 if focused else image.width,
            "height": 256 if focused else image.height,
            "resized": False,
        },
    }


def analyze_pages(
    pages: list[PageImage],
    predictor: Predictor,
    settings: Settings,
    *,
    omitted_pages: list[int] | None = None,
    focused: bool = False,
) -> dict:
    results = []
    small_pages: list[int] = []
    crop_side = 256 if focused else predictor.metadata.crop_side
    try:
        for page in pages:
            if page.image.width < crop_side or page.image.height < crop_side:
                small_pages.append(page.page_number)
            results.append(analyze_page(page, predictor, settings, focused=focused))
    finally:
        for page in pages:
            page.image.close()

    warnings = [language.SCORE_WARNING, language.TILE_WARNING]
    if small_pages:
        warnings.append(
            f"Page(s) {', '.join(str(number) for number in small_pages)} are smaller than the {crop_side} px "
            "model crop and were white-padded for scoring; scores can reflect padded border pixels outside "
            "the visible page heatmap."
        )
    if any(page.render_dpi for page in pages):
        warnings.append(
            "PDF pages were rasterized locally at the requested DPI. Coordinates are in the "
            "rendered pixel frame, not PDF points."
        )
    if omitted_pages:
        warnings.append(
            f"Pages not analyzed in this request: {', '.join(str(number) for number in omitted_pages)}."
        )
    warnings.extend(predictor.metadata.notes)
    if any(result["above_threshold"] for result in results):
        warnings.append(
            "At least one page crossed the threshold. Candidate tiles are coarse and may include "
            "unrelated page content; confirm findings with the issuer or another trusted check."
        )

    return {"pages": results, "warnings": warnings}
