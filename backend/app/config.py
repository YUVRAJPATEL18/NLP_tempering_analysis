"""Runtime configuration from environment variables.

Every value has a safe default for local development. No secrets are read here.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Fields that name a file or folder. Relative values resolve against PROJECT_ROOT so that
#: `cd backend && uvicorn ...` behaves the same as a root-level run.
PATH_FIELDS = (
    "model_checkpoint_path",
    "trufor_code_path",
    "trufor_weights_path",
    "benchmark_metrics_path",
    "benchmark_predictions_path",
    "benchmark_history_path",
    "parity_reference_path",
    "frontend_dist",
)


def resolve_project_path(raw: str) -> Path:
    """Resolve relative paths against PROJECT_ROOT rather than the process CWD."""
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Model
    model_checkpoint_path: str = str(PROJECT_ROOT / "artifacts" / "models" / "unet_best.pt")
    # Optional expected SHA-256 digest checked before loading the checkpoint.
    model_checkpoint_sha256: str | None = None
    # Optional override. The checkpoint value wins unless this is set; overrides are reported.
    model_page_threshold: float | None = None
    inference_batch_size: int = Field(8, ge=1, le=64)
    max_concurrent_inference: int = Field(1, ge=1, le=8)

    # Optional TruFor research baseline (never downloaded automatically)
    trufor_code_path: str | None = str(PROJECT_ROOT / "artifacts" / "trufor" / "TruFor" / "TruFor_train_test")
    trufor_weights_path: str | None = str(
        PROJECT_ROOT / "artifacts" / "trufor" / "weights" / "weights" / "trufor.pth.tar"
    )
    trufor_weights_sha256: str | None = None
    #: The official TruFor archive is not a safe tensor-only file. Set this only after pinning
    #: TRUFOR_WEIGHTS_SHA256 and accepting the risk of the authors' pickle.
    trufor_allow_legacy_load: bool = False
    trufor_score_threshold: float = 0.5
    trufor_max_side: int = 1280

    # Benchmarks
    benchmark_metrics_path: str = str(PROJECT_ROOT / "artifacts" / "benchmarks" / "metrics.json")
    benchmark_predictions_path: str = str(PROJECT_ROOT / "artifacts" / "benchmarks" / "predictions.csv")
    benchmark_history_path: str = str(PROJECT_ROOT / "artifacts" / "benchmarks" / "history.json")

    # Inference parity reference (training-side definitions), optional
    parity_reference_path: str = str(PROJECT_ROOT / "aiforge_unet_inference_reference.py")

    # Limits
    max_upload_mb: float = Field(15.0, gt=0, le=1024)
    max_pdf_pages: int = Field(20, ge=1, le=2000)
    max_pages_per_request: int = Field(5, ge=1, le=100)
    max_tiles_per_page: int = Field(400, ge=1, le=10_000)
    max_page_pixels: int = Field(40_000_000, ge=1)
    max_request_pixels: int = Field(80_000_000, ge=1)
    pdf_render_dpi: int = Field(200, ge=72, le=400)
    preview_max_side: int = Field(1400, ge=64, le=8192)
    heatmap_max_side: int = Field(384, ge=32, le=4096)
    request_timeout_seconds: float = Field(300.0, gt=0)

    # HTTP
    cors_allow_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    allowed_hosts: str = "*"
    frontend_dist: str = str(PROJECT_ROOT / "frontend" / "dist")
    log_level: str = "info"

    @model_validator(mode="after")
    def _resolve_paths(self) -> "Settings":
        for name in PATH_FIELDS:
            value = getattr(self, name)
            if not value:
                continue
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            setattr(self, name, str(path))
        return self

    @property
    def checkpoint_path(self) -> Path:
        return resolve_project_path(self.model_checkpoint_path)

    @property
    def resolved_trufor_code_path(self) -> Path | None:
        return resolve_project_path(self.trufor_code_path) if self.trufor_code_path else None

    @property
    def resolved_trufor_weights_path(self) -> Path | None:
        return resolve_project_path(self.trufor_weights_path) if self.trufor_weights_path else None

    @property
    def resolved_benchmark_metrics_path(self) -> Path:
        return resolve_project_path(self.benchmark_metrics_path)

    @property
    def resolved_benchmark_predictions_path(self) -> Path:
        return resolve_project_path(self.benchmark_predictions_path)

    @property
    def resolved_benchmark_history_path(self) -> Path:
        return resolve_project_path(self.benchmark_history_path)

    @property
    def resolved_parity_reference_path(self) -> Path:
        return resolve_project_path(self.parity_reference_path)

    @property
    def resolved_frontend_dist(self) -> Path:
        return resolve_project_path(self.frontend_dist)

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allow_origins.split(",") if origin.strip()]

    @property
    def hosts(self) -> list[str]:
        return [host.strip() for host in self.allowed_hosts.split(",") if host.strip()]


def get_settings() -> Settings:
    return Settings()
