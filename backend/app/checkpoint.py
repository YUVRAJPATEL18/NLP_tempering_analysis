"""Checkpoint loading and strict validation.

The checkpoint is never bundled with the repository. If it is missing, malformed, or does
not match the trained architecture, the app reports a setup error and refuses to screen.
It never falls back to random or partial weights.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import preprocess
from .errors import CheckpointError
from .model import ARCH, UNet, build_unet

logger = logging.getLogger(__name__)

STATE_KEY = "model"
#: Keys the training run wrote and the inference reference requires.
REQUIRED_KEYS = ("arch", "model", "threshold", "epoch", "val_metrics", "crop", "stride", "top_pixels")

EXPECTED_STEM_SHAPE = (64, 6, 7, 7)
EXPECTED_HEAD_SHAPE = (1, 32, 1, 1)


@dataclass
class ModelMetadata:
    architecture: str
    crop_side: int
    infer_stride: int
    top_pixels: int
    page_threshold: float
    epoch: int | None
    val_metrics: dict
    sources: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class LoadedCheckpoint:
    model: nn.Module
    metadata: ModelMetadata
    filename: str
    sha256: str
    size_bytes: int
    parameter_count: int
    state_keys: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_torch_file(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - locally produced checkpoints may hold plain objects
        logger.warning(
            "checkpoint did not load with weights_only=True; retrying with weights_only=False. "
            "Only load checkpoints you trust."
        )
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception as inner:  # noqa: BLE001
            raise CheckpointError(
                "The checkpoint file could not be read as a PyTorch archive.",
                hint="Place the file produced by the training run at MODEL_CHECKPOINT_PATH.",
            ) from inner


def _read_number(payload: dict, key: str) -> float:
    try:
        return float(payload[key])
    except (TypeError, ValueError) as exc:
        raise CheckpointError(f"Checkpoint `{key}` is not a number: {payload[key]!r}.") from exc


def _check_shapes(state: dict) -> None:
    stem = state.get("stem.0.weight")
    if stem is None:
        raise CheckpointError(
            "Checkpoint has no `stem.0.weight`; it is not the ResNet-34 U-Net this app serves.",
            hint=f"Expected architecture `{ARCH}` from the training run.",
        )
    if tuple(stem.shape) != EXPECTED_STEM_SHAPE:
        raise CheckpointError(
            f"Checkpoint first convolution has shape {tuple(stem.shape)}; expected {EXPECTED_STEM_SHAPE} "
            "(64 output channels, six input channels, 7x7 kernel).",
        )
    head = state.get("head.weight")
    if head is None:
        raise CheckpointError("Checkpoint has no `head.weight`; the pixel-score head is missing.")
    if tuple(head.shape) != EXPECTED_HEAD_SHAPE:
        raise CheckpointError(
            f"Checkpoint head has shape {tuple(head.shape)}; expected {EXPECTED_HEAD_SHAPE}."
        )


def load_checkpoint(path: Path, *, threshold_override: float | None = None) -> LoadedCheckpoint:
    if not path.exists():
        raise CheckpointError(
            "No checkpoint found at MODEL_CHECKPOINT_PATH.",
            hint=f"Place unet_best.pt at {path} or set MODEL_CHECKPOINT_PATH. "
            "See README.md, section 'Checkpoint placement'.",
        )
    if not path.is_file() or path.stat().st_size == 0:
        raise CheckpointError("MODEL_CHECKPOINT_PATH is not a non-empty file.")

    payload = _load_torch_file(path)
    if not isinstance(payload, dict):
        raise CheckpointError(
            f"Checkpoint top level is {type(payload).__name__}, expected a dict with a `{STATE_KEY}` entry."
        )

    missing = [key for key in REQUIRED_KEYS if key not in payload]
    if missing:
        available = ", ".join(sorted(str(key) for key in payload.keys())) or "(none)"
        raise CheckpointError(
            f"Checkpoint is missing required entries: {', '.join(missing)}. Top-level keys: {available}.",
            hint="Use the checkpoint written by the training run without renaming its keys.",
        )

    state = payload[STATE_KEY]
    if not isinstance(state, dict):
        raise CheckpointError(f"Checkpoint `{STATE_KEY}` is {type(state).__name__}, expected a state dict.")

    architecture = str(payload["arch"])
    if architecture != ARCH:
        raise CheckpointError(
            f"Checkpoint architecture is {architecture!r}; this app serves {ARCH!r} only.",
            hint="Do not load a different checkpoint into this pipeline.",
        )

    _check_shapes(state)

    model = build_unet()
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        message = str(exc)
        raise CheckpointError(
            "Checkpoint weights do not fit the ResNet-34 U-Net exactly. No partial load was attempted. "
            f"Loader said: {message.splitlines()[0]}",
        ) from exc
    model.eval()

    threshold = _read_number(payload, "threshold")
    if not 0.0 < threshold <= 1.0:
        raise CheckpointError(f"Checkpoint `threshold` must be inside (0, 1]; got {threshold}.")

    crop_side = int(payload["crop"])
    infer_stride = int(payload["stride"])
    top_pixels = int(payload["top_pixels"])
    if crop_side < 64 or crop_side % 32 != 0:
        raise CheckpointError(f"Checkpoint `crop` must be a multiple of 32; got {crop_side}.")
    if not 0 < infer_stride <= crop_side:
        raise CheckpointError(
            f"Checkpoint `stride` is {infer_stride}; it must be positive and no larger than the crop."
        )
    if top_pixels <= 0 or top_pixels > crop_side * crop_side:
        raise CheckpointError(
            f"Checkpoint `top_pixels` is {top_pixels}; expected 1..{crop_side * crop_side}."
        )

    notes: list[str] = []
    sources = {
        "threshold": "threshold",
        "crop": "crop",
        "stride": "stride",
        "top_pixels": "top_pixels",
    }
    if threshold_override is not None:
        override = float(threshold_override)
        if not 0.0 < override <= 1.0:
            raise CheckpointError(f"MODEL_PAGE_THRESHOLD must be inside (0, 1]; got {override}.")
        notes.append(
            f"threshold {threshold} from the checkpoint was overridden by MODEL_PAGE_THRESHOLD={override}."
        )
        threshold = override
        sources["threshold"] = "MODEL_PAGE_THRESHOLD"

    for parameter in model.parameters():
        if not torch.isfinite(parameter).all():
            raise CheckpointError("Checkpoint weights contain NaN or Inf values.")

    metadata = ModelMetadata(
        architecture=architecture,
        crop_side=crop_side,
        infer_stride=infer_stride,
        top_pixels=top_pixels,
        page_threshold=threshold,
        epoch=int(payload["epoch"]) if isinstance(payload["epoch"], (int, float)) else None,
        val_metrics=payload["val_metrics"] if isinstance(payload["val_metrics"], dict) else {},
        sources=sources,
        notes=notes,
    )

    return LoadedCheckpoint(
        model=model,
        metadata=metadata,
        filename=path.name,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        state_keys=len(state),
    )


class Predictor:
    """Scores tiles exactly as the reference ``score_page`` loop does."""

    def __init__(self, checkpoint: LoadedCheckpoint, *, batch_size: int = 16) -> None:
        self.checkpoint = checkpoint
        self.model = checkpoint.model
        self.metadata = checkpoint.metadata
        self.batch_size = max(1, batch_size)
        self.device = next(self.model.parameters()).device.type
        # The reference enables autocast only on CUDA.
        self.amp = self.device == "cuda"

    def score_tiles(self, images: list) -> list[tuple[float, np.ndarray]]:
        """Return ``(tile_score, probability_map_uint8)`` per tile, in input order."""
        outputs: list[tuple[float, np.ndarray]] = []
        if not images:
            return outputs
        with torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch = images[start : start + self.batch_size]
                tensor = torch.from_numpy(preprocess.batch_model_inputs(batch)).to(self.device)
                with torch.autocast(device_type=self.device, enabled=self.amp):
                    logits = self.model(tensor)
                probabilities = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]
                for index in range(probabilities.shape[0]):
                    prob_map = probabilities[index]
                    score = preprocess.top_pixel_mean(prob_map, self.metadata.top_pixels)
                    quantized = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
                    outputs.append((score, quantized))
        return outputs
