"""Model-card entry for the optional TruFor research baseline.

The adapter lives in ``trufor_adapter.py``. The official code and weights stay outside
this repository: they are released for informational and nonprofit use only, so the
operator installs them and sets ``TRUFOR_CODE_PATH`` and ``TRUFOR_WEIGHTS_PATH``.
"""

from __future__ import annotations

from .config import Settings
from .trufor_adapter import ARCHITECTURE, availability

REPOSITORY = "https://github.com/grip-unina/TruFor"
PINNED_COMMIT = "ae54475df6f41a491d7615100feb19263dec13f7"
WEIGHTS = "https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip"
CITATION = "https://arxiv.org/abs/2304.14956"
LICENCE = "Informational and nonprofit use only (see the official repository)."


def trufor_model(settings: Settings) -> dict:
    state = availability(settings)
    return {
        "id": "trufor",
        "name": "TruFor (research baseline)",
        "available": state["available"],
        "status": state["status"],
        "reason": state["reason"],
        "missing": state["missing"],
        "architecture": ARCHITECTURE,
        "repository": REPOSITORY,
        "pinned_commit": PINNED_COMMIT,
        "weights_url": WEIGHTS,
        "licence": LICENCE,
        "citation": CITATION,
        "score_threshold": settings.trufor_score_threshold,
        "score_threshold_note": "Visual display reference only. It is not a validated operating point.",
        "max_side": settings.trufor_max_side,
        "reported_zero_shot_auc": 0.599,
        "reported_on": "AIForge-Doc v2, as reported in that paper — not a result measured here.",
        "maps": ["detection score", "localization map", "confidence map"],
        "score_roles": {
            "page": "Whole-image detection head score (or unavailable if the head is absent).",
            "windows": "Mean of the localization map inside each 512 px window (not per-window detection scores).",
        },
        "fusion": "None. TruFor and U-Net scores are reported separately and never averaged.",
    }
