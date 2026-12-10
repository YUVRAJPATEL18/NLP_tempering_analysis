"""User-facing safety language, kept in one place so the API and the UI agree."""

from __future__ import annotations

DISCLAIMER = (
    "This model only screens for patterns associated with AI-inpainted local edits. "
    "It cannot verify the issuer, prove authenticity, determine intent, or rule out other "
    "kinds of tampering. Human review and trusted issuer/signature checks are required."
)

TASK_SCOPE = (
    "Screens document pages for possible AI-inpainted local edits. This is not issuer "
    "authentication, a fraud determination, or a universal fake-document detector."
)

STATUS_ABOVE_THRESHOLD = "The model saw a possible edit made with AI on this page. Please check it by hand."
STATUS_BELOW_THRESHOLD = (
    "The model found no strong sign of an edit made with AI on this page. "
    "This does not prove the page is genuine."
)

LABEL_ABOVE_THRESHOLD = "review_recommended"
LABEL_BELOW_THRESHOLD = "no_strong_signal"

TILE_WARNING = (
    "Candidate regions are coarse screening tiles from the model's tiling grid. "
    "The heatmap is approximate model attention over pixels, not a verified edit mask, "
    "not a ground-truth annotation, and not an exact forensic boundary."
)

SCORE_WARNING = (
    "Model scores are uncalibrated outputs on a 0-1 scale. The page score is the highest "
    "tile score, and each tile score is the mean of its top pixel probabilities. Read them "
    "as screening scores, not as probabilities that a page was edited."
)

METRICS_SCOPE_WARNING = (
    "Reported metrics come from a grouped split of the AIForge-Doc v2 TrainingSet "
    "(internal validation and holdout pages). They are not an external test result, and "
    "earlier exploratory runs inspected the official test partition."
)

PARITY_WARNING = (
    "The high-pass operator, channel order and decoder activation were reconstructed from "
    "the checkpoint state dict because the inference reference file was not supplied. "
    "Run scripts/check_parity.py against that file before relying on these scores."
)

PRIVACY_NOTE = (
    "Documents are processed in memory on this server and are not written to disk or logged. "
    "Page previews and heatmaps are returned inside the response and are not stored. No "
    "document bytes leave this server; PDF pages are rasterized locally with PyMuPDF."
)

MODEL_NOT_CONFIGURED_MESSAGE = (
    "No model checkpoint is configured, so screening is disabled. This build does not show "
    "demo predictions."
)

TRUFOR_UNAVAILABLE = (
    "TruFor is not installed on this server. Its official code and weights are released for "
    "informational and nonprofit research use only, so they are not bundled or downloaded "
    "automatically. Install them from the authors' repository and set TRUFOR_CODE_PATH and "
    "TRUFOR_WEIGHTS_PATH."
)

TRUFOR_STATUS_ABOVE = (
    "TruFor flagged this page as possibly manipulated. This is a general image-forgery signal, "
    "not proof of an AI edit."
)

TRUFOR_STATUS_BELOW = (
    "TruFor found no strong sign of manipulation on this page. This does not prove the page is genuine."
)

TRUFOR_SCOPE_WARNING = (
    "TruFor is a general image-forgery model. It was not trained on AIForge-Doc v2, and its score is "
    "not comparable with a U-Net score. The two scores are never averaged."
)

TRUFOR_LICENCE_WARNING = (
    "TruFor code and weights are licensed for informational and nonprofit use only. Check the "
    "licence before any commercial use."
)




def status_for(above_threshold: bool) -> str:
    return STATUS_ABOVE_THRESHOLD if above_threshold else STATUS_BELOW_THRESHOLD


def label_for(above_threshold: bool) -> str:
    return LABEL_ABOVE_THRESHOLD if above_threshold else LABEL_BELOW_THRESHOLD


def trufor_status_for(above_threshold: bool) -> str:
    return TRUFOR_STATUS_ABOVE if above_threshold else TRUFOR_STATUS_BELOW
