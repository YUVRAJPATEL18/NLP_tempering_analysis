"""Checkpoint loading, strictness and architecture consistency."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from app.checkpoint import load_checkpoint
from app.config import PROJECT_ROOT
from app.errors import CheckpointError
from app.model import ARCH, build_unet

from .helpers import write_checkpoint


def _mutated_state(checkpoint_state: Path, key: str, tensor: torch.Tensor) -> dict:
    payload = torch.load(checkpoint_state, map_location="cpu", weights_only=True)
    payload["model"][key] = tensor
    return payload


def test_loads_valid_checkpoint_and_reads_metadata(loaded_checkpoint):
    loaded = loaded_checkpoint
    assert loaded.filename == "unet_best.pt"
    assert len(loaded.sha256) == 64
    metadata = loaded.metadata
    assert metadata.architecture == ARCH
    assert metadata.crop_side == 512
    assert metadata.infer_stride == 384
    assert metadata.top_pixels == 200
    assert metadata.page_threshold == pytest.approx(0.6)
    assert metadata.epoch == 7
    assert metadata.val_metrics["n_pages"] == 10
    assert metadata.sources["threshold"] == "threshold"
    assert loaded.model.training is False


def test_model_returns_full_resolution_logit_map(loaded_checkpoint):
    with torch.inference_mode():
        logits = loaded_checkpoint.model(torch.zeros(1, 3, 512, 512))
    assert tuple(logits.shape) == (1, 1, 512, 512)


def test_app_model_matches_reference_state_dict():
    reference_path = PROJECT_ROOT / "aiforge_unet_inference_reference.py"
    if not reference_path.is_file():
        pytest.skip("inference reference file is not present")
    spec = importlib.util.spec_from_file_location("reference_for_test", reference_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = module.UNet(pretrained=False)
    app = build_unet()
    assert list(reference.state_dict().keys()) == list(app.state_dict().keys())
    for key, value in reference.state_dict().items():
        assert tuple(value.shape) == tuple(app.state_dict()[key].shape)


def test_missing_file_has_setup_error(tmp_path: Path):
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(tmp_path / "nope.pt")
    assert "No checkpoint found" in error.value.message
    assert error.value.status_code == 503


def test_missing_required_keys_are_rejected(checkpoint_path: Path, tmp_path: Path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    del payload["top_pixels"]
    path = tmp_path / "missing.pt"
    torch.save(payload, path)
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(path)
    assert "top_pixels" in error.value.message


def test_wrong_architecture_is_rejected(checkpoint_path: Path, tmp_path: Path):
    path = tmp_path / "arch.pt"
    path.write_bytes(checkpoint_path.read_bytes())
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["arch"] = "resnet18_patch"
    torch.save(payload, path)
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(path)
    assert "resnet18_patch" in error.value.message


def test_rgb_first_convolution_is_rejected(checkpoint_path: Path, tmp_path: Path):
    path = tmp_path / "rgb.pt"
    torch.save(_mutated_state(checkpoint_path, "stem.0.weight", torch.zeros(64, 3, 7, 7)), path)
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(path)
    assert "(64, 3, 7, 7)" in error.value.message


def test_missing_threshold_is_rejected(checkpoint_path: Path, tmp_path: Path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    del payload["threshold"]
    path = tmp_path / "no_threshold.pt"
    torch.save(payload, path)
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(path)
    assert "threshold" in error.value.message


def test_out_of_range_threshold_is_rejected(checkpoint_path: Path, tmp_path: Path):
    path = write_checkpoint(tmp_path / "bad_threshold.pt", metadata={"threshold": 1.4})
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(path)
    assert "(0, 1]" in error.value.message


def test_threshold_override_is_reported(checkpoint_path: Path):
    loaded = load_checkpoint(checkpoint_path, threshold_override=0.42)
    assert loaded.metadata.page_threshold == pytest.approx(0.42)
    assert loaded.metadata.sources["threshold"] == "MODEL_PAGE_THRESHOLD"
    assert any("overridden" in note for note in loaded.metadata.notes)


def test_incompatible_state_dict_is_not_partially_loaded(checkpoint_path: Path, tmp_path: Path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = dict(payload["model"])
    state.pop("up2.3.weight")
    payload["model"] = state
    path = tmp_path / "partial.pt"
    torch.save(payload, path)
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(path)
    assert "No partial load was attempted" in error.value.message
