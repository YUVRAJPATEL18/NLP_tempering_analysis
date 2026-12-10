"""Structured application errors.

The API returns these as `{"error": {"code": ..., "message": ..., "hint": ...}}`.
Messages must stay actionable and must not echo document content or file names.
"""

from __future__ import annotations


class AppError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.hint = hint

    def to_dict(self) -> dict:
        payload: dict = {"code": self.code, "message": self.message}
        if self.hint:
            payload["hint"] = self.hint
        return {"error": payload}


class CheckpointError(AppError):
    """The checkpoint is missing, unreadable, or inconsistent with the training script."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__("checkpoint_incompatible", message, status_code=503, hint=hint)


class ModelNotConfigured(AppError):
    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__("model_not_configured", message, status_code=503, hint=hint)


class DocumentError(AppError):
    def __init__(self, code: str, message: str, *, status_code: int = 422, hint: str | None = None) -> None:
        super().__init__(code, message, status_code=status_code, hint=hint)
