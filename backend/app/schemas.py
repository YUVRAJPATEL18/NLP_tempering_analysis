"""Pydantic schemas for the API. These document the JSON the UI consumes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str
    message: str
    hint: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: Literal["ok", "model_not_configured", "model_error"]
    ready: bool
    version: str
    checkpoint_filename: str | None = None
    page_threshold: float | None = None
    setup_error: ErrorBody | None = None
    limits: dict | None = None


class ModelInfo(BaseModel):
    checkpoint_filename: str
    checkpoint_sha256: str
    architecture: str
    task: str
    crop_side: int
    infer_stride: int
    top_pixels: int
    page_threshold: float
    threshold_source: str | None = None
    epoch: int | None = None
    val_metrics: dict
    preprocessing: dict
    tiling: dict
    metadata_sources: dict
    metadata_notes: list[str]
    parameter_count: int
    checkpoint_size_bytes: int
    task_scope: str
    score_kind: str
    score_is_calibrated_probability: bool
    limitations: list[str]
    parity: dict


class PageInfo(BaseModel):
    page_number: int
    width: int
    height: int


class InspectResponse(BaseModel):
    kind: Literal["image", "pdf"]
    page_count: int
    pages: list[PageInfo]
    render_dpi: int | None
    limits: dict
    privacy: str


class PreviewImage(BaseModel):
    mime_type: str
    width: int
    height: int
    scale: float
    data_base64: str


class HeatmapImage(BaseModel):
    mime_type: str
    width: int
    height: int
    page_width: int
    page_height: int
    model_scale: float
    data_base64: str
    note: str


class TileBox(BaseModel):
    x: int
    y: int
    width: int
    height: int
    score: float
    rank: int


class RankedTile(TileBox):
    above_threshold: bool


class PageResult(BaseModel):
    page_number: int
    width: int
    height: int
    render_dpi: int | None
    tiles_evaluated: int
    crop_side: int
    infer_stride: int
    top_pixels: int
    score: float = Field(description="Highest tile score. Not a calibrated probability.")
    score_kind: Literal["model_score"] = "model_score"
    score_is_calibrated_probability: bool = False
    threshold: float
    threshold_source: str | None = None
    above_threshold: bool
    label: Literal["review_recommended", "no_strong_signal"]
    headline: str
    top_tile_scores: list[float]
    candidate_tiles: list[TileBox]
    ranked_tiles: list[RankedTile]
    heatmap: HeatmapImage
    preview: PreviewImage


class PredictResponse(BaseModel):
    request_id: str
    generated_at: str
    model: dict
    document: dict
    pages: list[PageResult]
    warnings: list[str]
    disclaimer: str
    privacy: str
