"""Tiling, padding and aggregation parity with the inference reference."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from app import preprocess


def reference_starts(length: int, crop: int, stride: int) -> list[int]:
    """The reference ``starts()`` written out independently of the app."""
    if length <= crop:
        return [0]
    offsets = list(range(0, length - crop + 1, stride))
    if offsets[-1] != length - crop:
        offsets.append(length - crop)
    return offsets


@pytest.mark.parametrize("length", [1, 100, 511, 512, 513, 700, 896, 1000, 1654, 2339])
def test_tile_starts_match_reference(length: int):
    assert preprocess.tile_starts(length, 512, 384) == reference_starts(length, 512, 384)


def test_final_tile_is_aligned_to_edge():
    starts = preprocess.tile_starts(1000, 512, 384)
    assert starts == [0, 384, 488]
    assert starts[-1] + 512 == 1000


def test_page_smaller_than_crop_gets_one_start():
    assert preprocess.tile_starts(400, 512, 384) == [0]


def test_tile_grid_is_row_major_and_clamped():
    tiles = preprocess.tile_grid(1000, 900, 512, 384)
    assert tiles[0].box == (0, 0, 512, 512)
    assert tiles[1].box == (384, 0, 896, 512)
    assert tiles[2].box == (488, 0, 1000, 512)
    assert tiles[3].x == 0 and tiles[3].y == 384
    assert len(tiles) == len(preprocess.tile_starts(1000, 512, 384)) * len(preprocess.tile_starts(900, 512, 384))


def test_tile_grid_covers_every_pixel():
    width, height = 1000, 900
    covered = np.zeros((height, width), dtype=bool)
    for tile in preprocess.tile_grid(width, height, 512, 384):
        covered[tile.y : tile.y + tile.height, tile.x : tile.x + tile.width] = True
    assert covered.all()


def test_white_padding_matches_reference_fill():
    image = Image.new("RGB", (100, 80), (10, 20, 30))
    tile = preprocess.tile_grid(100, 80, 512, 384)[0]
    padded = preprocess.extract_tile(image, tile, 512)
    assert padded.size == (512, 512)
    assert padded.getpixel((0, 0)) == (10, 20, 30)
    assert padded.getpixel((511, 511)) == (255, 255, 255)
    assert padded.getpixel((99, 79)) == (10, 20, 30)
    assert padded.getpixel((100, 79)) == (255, 255, 255)


def test_model_input_is_rgb_float_without_normalization():
    image = Image.new("RGB", (4, 4), (255, 128, 0))
    tensor = preprocess.to_model_input(image)
    assert tensor.shape == (3, 4, 4)
    assert tensor.dtype == np.float32
    assert tensor[0, 0, 0] == pytest.approx(1.0)
    assert tensor[1, 0, 0] == pytest.approx(128 / 255.0, rel=1e-6)
    assert tensor[2, 0, 0] == pytest.approx(0.0)


def test_top_pixel_mean_matches_torch_topk():
    rng = np.random.default_rng(0)
    probs = rng.random((512, 512)).astype(np.float32)
    expected = float(torch.from_numpy(probs).flatten().topk(200).values.mean())
    assert preprocess.top_pixel_mean(probs, 200) == pytest.approx(expected, rel=1e-6)


def test_top_pixel_mean_uses_all_values_when_map_is_small():
    probs = np.full((2, 2), 0.5, dtype=np.float32)
    assert preprocess.top_pixel_mean(probs, 200) == pytest.approx(0.5)


def test_page_score_is_the_maximum_tile_score():
    assert preprocess.page_score([0.2, 0.95, 0.4]) == pytest.approx(0.95)


def test_page_score_rejects_empty_list():
    with pytest.raises(ValueError):
        preprocess.page_score([])


def test_threshold_comparison_is_inclusive():
    assert preprocess.model_score_to_label(0.6, 0.6) is True
    assert preprocess.model_score_to_label(0.5999, 0.6) is False
