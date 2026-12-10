"""Inference parity status.

The model module is taken from ``aiforge_unet_inference_reference.py``, which was extracted
from the training script after training. This module only reports whether that reference
file is present and where to run the comparison.
"""

from __future__ import annotations

from pathlib import Path

from .config import PROJECT_ROOT, Settings, resolve_project_path
from .model import ARCH

REFERENCE_FILENAME = "aiforge_unet_inference_reference.py"


def parity_status(settings: Settings | None = None) -> dict:
    candidates: list[Path] = []
    if settings is not None:
        candidates.append(resolve_project_path(settings.parity_reference_path))
    candidates.append(PROJECT_ROOT / REFERENCE_FILENAME)
    found = next((path for path in candidates if path.is_file()), None)
    if found is None:
        message = (
            "The inference reference file is not in the project. The model code in app/model.py "
            f"came from it; restore `{REFERENCE_FILENAME}` and run scripts/check_parity.py."
        )
    else:
        message = (
            f"Model code is taken from {found.name}, extracted from the training script. "
            "scripts/check_parity.py compares one page score between this app and that file."
        )
    return {
        "architecture": ARCH,
        "reference_file": found.name if found else None,
        "reference_found": found is not None,
        "assumptions": [],
        "message": message,
    }
