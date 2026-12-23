"""Tiling and pixel-score aggregation, mirroring the inference reference.

This module reproduces the reference behaviour exactly:

* ``starts()``: if an axis is no longer than the crop, one tile at 0; otherwise
  ``range(0, length - crop + 1, stride)`` plus one final tile aligned to the far edge;
* each tile is pasted at the top-left of a white ``crop`` x ``crop`` canvas;
* the tensor is RGB float in ``[0, 1]`` (``to_tensor``); the model normalizes internally;
* per tile: sigmoid, mean of the top ``top_pixels`` values;
* page score: the maximum tile score.

Do not change these functions without re-running ``scripts/check_parity.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import torch
from PIL import Image

DEFAULT_CROP_SIDE = 512
DEFAULT_INFER_STRIDE = 384
DEFAULT_TOP_PIXELS = 200

#: ``crop_pad`` fill colour in the reference implementation.
TILE_FILL = (255, 255, 255)


@dataclass(frozen=True)
class Tile:
    """A crop position in analyzed page pixels (integer, top-left origin)."""

    x: int
    y: int
    width: int
    height: int

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    def as_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


def tile_starts(length: int, crop: int, stride: int) -> list[int]:
    """Start offsets for one axis, matching the reference ``starts()`` exactly."""
    if length <= 0:
        raise ValueError("length must be positive")
    if crop <= 0 or stride <= 0:
        raise ValueError("crop and stride must be positive")
    if length <= crop:
        return [0]
    offsets = list(range(0, length - crop + 1, stride))
    if offsets[-1] != length - crop:
        offsets.append(length - crop)
    return offsets


def tile_grid(
    width: int,
    height: int,
    crop: int = DEFAULT_CROP_SIDE,
    stride: int = DEFAULT_INFER_STRIDE,
) -> list[Tile]:
    """Row-major tile grid: ``for y in starts(height): for x in starts(width)``."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    tiles: list[Tile] = []
    for y in tile_starts(height, crop, stride):
        for x in tile_starts(width, crop, stride):
            tiles.append(Tile(x=x, y=y, width=min(crop, width - x), height=min(crop, height - y)))
    return tiles


def extract_tile(image: Image.Image, tile: Tile, crop: int = DEFAULT_CROP_SIDE) -> Image.Image:
    """Crop one tile and paste it on a white ``crop`` x ``crop`` canvas."""
    source = image if image.mode == "RGB" else image.convert("RGB")
    region = source.crop(tile.box)
    if region.size == (crop, crop):
        return region
    canvas = Image.new("RGB", (crop, crop), TILE_FILL)
    canvas.paste(region, (0, 0))
    return canvas


def iter_tiles(image: Image.Image, tiles, crop: int = DEFAULT_CROP_SIDE):
    """Yield one padded tile at a time so every tile is not held in memory."""
    for tile in tiles:
        yield extract_tile(image, tile, crop)


def to_model_input(tile_image: Image.Image) -> np.ndarray:
    """RGB float32 CHW in ``[0, 1]``, the same values as torchvision ``to_tensor``."""
    rgb = tile_image if tile_image.mode == "RGB" else tile_image.convert("RGB")
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.ascontiguousarray(array.transpose(2, 0, 1))


def batch_model_inputs(images: list[Image.Image]) -> np.ndarray:
    if not images:
        raise ValueError("no tiles to preprocess")
    return np.stack([to_model_input(image) for image in images]).astype(np.float32, copy=False)


def top_pixel_mean(probabilities: np.ndarray, k: int = DEFAULT_TOP_PIXELS) -> float:
    """Mean of the ``k`` highest pixel probabilities, as in the reference ``topk``."""
    flat = np.asarray(probabilities, dtype=np.float64).ravel()
    if flat.size == 0:
        raise ValueError("cannot aggregate an empty score map")
    if k <= 0:
        raise ValueError("k must be positive")
    k = min(k, flat.size)
    top = np.argpartition(flat, -k)[-k:]
    return float(flat[top].mean())


def top_pixel_mean_tensor(probabilities: torch.Tensor, k: int = DEFAULT_TOP_PIXELS) -> float:
    """Reference aggregation: float32 ``topk(...).values.mean()`` on the model output."""
    import torch
    flat = probabilities.detach().reshape(-1)
    if flat.numel() == 0:
        raise ValueError("cannot aggregate an empty score map")
    if k <= 0:
        raise ValueError("k must be positive")
    if not torch.isfinite(flat).all():
        raise ValueError("score map contains NaN or Inf")
    k = min(k, flat.numel())
    return float(torch.topk(flat, k).values.mean().item())


def page_score(tile_scores: list[float]) -> float:
    """Page score is the maximum tile score."""
    if not tile_scores:
        raise ValueError("cannot aggregate an empty score list")
    return float(max(tile_scores))


def model_score_to_label(score: float, threshold: float) -> bool:
    """True when the page score is at or above the saved threshold."""
    if not math.isfinite(score):
        raise ValueError("score must be finite")
    return score >= threshold
