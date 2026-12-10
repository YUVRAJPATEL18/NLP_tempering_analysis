"""Numerical parity tests for the documented float32 boundary case.

This uses a synthetic logit map only. It does not claim checkpoint parity.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from app import preprocess

THRESHOLD = 0.9999959170818329
REFERENCE_SCORE = 0.9999958276748657
OLD_FLOAT64_SCORE = 0.9999959170818329


def boundary_logits() -> torch.Tensor:
    logits = torch.full((512, 512), -10.0, dtype=torch.float32)
    logits.view(-1)[:150] = 12.42
    logits.view(-1)[150:200] = 12.4
    return logits


def reference_score(logits: torch.Tensor) -> float:
    """The reference operation: sigmoid, topk(200), float32 mean."""
    probabilities = torch.sigmoid(logits)
    return float(torch.topk(probabilities.reshape(-1), 200).values.mean().item())


def test_boundary_value_matches_the_reference_float32_score():
    score = reference_score(boundary_logits())
    assert score == pytest.approx(REFERENCE_SCORE, abs=1e-12)
    # The audit's old app path used float64 and landed on the threshold.
    assert OLD_FLOAT64_SCORE == THRESHOLD


def test_app_tensor_aggregation_matches_the_reference():
    probabilities = torch.sigmoid(boundary_logits())
    app_score = preprocess.top_pixel_mean_tensor(probabilities.reshape(-1), 200)
    assert app_score == pytest.approx(reference_score(boundary_logits()), abs=0.0)


def test_float32_and_float64_paths_differ_below_one_microunit():
    probabilities = torch.sigmoid(boundary_logits()).numpy()
    float64_score = preprocess.top_pixel_mean(probabilities, 200)
    float32_score = preprocess.top_pixel_mean_tensor(torch.from_numpy(probabilities), 200)
    assert abs(float64_score - float32_score) < 1e-6
    # The old path could cross the threshold even when the reference did not.
    assert float64_score == pytest.approx(OLD_FLOAT64_SCORE, abs=1e-12)
    assert preprocess.model_score_to_label(float64_score, THRESHOLD) is True
    assert preprocess.model_score_to_label(float32_score, THRESHOLD) is False


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (math.nextafter(THRESHOLD, 1.0), True),
        (THRESHOLD, True),
        (math.nextafter(THRESHOLD, 0.0), False),
    ],
    ids=["above", "equal", "below"],
)
def test_decision_at_the_threshold(score: float, expected: bool):
    assert preprocess.model_score_to_label(score, THRESHOLD) is expected


def test_nan_score_is_rejected():
    tensor = torch.full((16, 16), float("nan"), dtype=torch.float32)
    with pytest.raises(ValueError):
        preprocess.top_pixel_mean_tensor(tensor, 10)
