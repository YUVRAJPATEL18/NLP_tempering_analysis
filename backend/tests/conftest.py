"""Fixtures shared by the test modules."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.checkpoint import load_checkpoint

from .helpers import write_checkpoint


@pytest.fixture(scope="session")
def checkpoint_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_checkpoint(tmp_path_factory.mktemp("ckpt") / "unet_best.pt")


@pytest.fixture(scope="session")
def loaded_checkpoint(checkpoint_path: Path):
    return load_checkpoint(checkpoint_path)
