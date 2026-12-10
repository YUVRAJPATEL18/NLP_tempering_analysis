"""Synthetic artifacts for tests: checkpoints, images, PDFs and a fake predictor."""

from __future__ import annotations

import io
from pathlib import Path

import fitz
import numpy as np
import torch
from PIL import Image

from app.checkpoint import ModelMetadata
from app.model import ARCH, build_unet


def write_checkpoint(path: Path, *, metadata: dict | None = None, seed: int = 0) -> Path:
    """Write a checkpoint with random weights. NEVER a real model — wiring tests only."""
    torch.manual_seed(seed)
    model = build_unet()
    payload: dict = {
        "arch": ARCH,
        "model": model.state_dict(),
        "threshold": 0.6,
        "epoch": 7,
        "val_metrics": {"n_pages": 10, "accuracy": 0.5},
        "crop": 512,
        "stride": 384,
        "top_pixels": 200,
    }
    if metadata is not None:
        payload.update(metadata)
        payload = {key: value for key, value in payload.items() if value is not None}
    torch.save(payload, path)
    return path


def png_bytes(width: int = 700, height: int = 500) -> bytes:
    image = Image.new("RGB", (width, height), (245, 244, 240))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def jpeg_bytes(width: int = 640, height: int = 480) -> bytes:
    image = Image.new("RGB", (width, height), (30, 60, 90))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def pdf_bytes(pages: int = 2, width: float = 300, height: float = 400, rotation: int = 0) -> bytes:
    document = fitz.open()
    for index in range(pages):
        page = document.new_page(width=width, height=height)
        page.insert_text((40, 80), f"Synthetic page {index + 1}", fontsize=12)
        page.draw_rect(fitz.Rect(40, 120, width - 40, height - 40), color=(0.2, 0.2, 0.2))
        if rotation:
            page.set_rotation(rotation)
    data = document.tobytes()
    document.close()
    return data


class FakePredictor:
    """Deterministic stand-in for the real Predictor. Not a model."""

    def __init__(self, scores: list[float] | float = 0.2, threshold: float = 0.6) -> None:
        self.metadata = ModelMetadata(
            architecture=ARCH,
            crop_side=512,
            infer_stride=384,
            top_pixels=200,
            page_threshold=threshold,
            epoch=7,
            val_metrics={"n_pages": 10},
            sources={"threshold": "threshold"},
            notes=[],
        )
        self.scores = scores
        self.calls: list[int] = []

    def score_tiles(self, images):
        images = list(images)
        self.calls.append(len(images))
        scores = (
            [float(self.scores)] * len(images)
            if isinstance(self.scores, (int, float))
            else list(self.scores)
        )
        if len(scores) != len(images):
            raise AssertionError(f"fake scores {len(scores)} != tiles {len(images)}")
        outputs = []
        for index, score in enumerate(scores):
            prob_map = np.zeros((512, 512), dtype=np.uint8)
            prob_map[100:140, 120:180] = 255
            outputs.append((score, prob_map))
        return outputs
