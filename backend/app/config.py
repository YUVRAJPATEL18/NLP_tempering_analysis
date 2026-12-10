"""Runtime configuration from environment variables.

Every value has a safe default for local development. No secrets are read here.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Model
    model_checkpoint_path: str = str(PROJECT_ROOT / "artifacts" / "models" / "unet_best.pt")
    # Optional override. The checkpoint value wins unless this is set; overrides are reported.
    model_page_threshold: float | None = None
    inference_batch_size: int = 8

    # Optional TruFor research baseline (never downloaded automatically)
    trufor_code_path: str | None = str(PROJECT_ROOT / "artifacts" / "trufor" / "TruFor" / "TruFor_train_test")
    trufor_weights_path: str | None = str(
        PROJECT_ROOT / "artifacts" / "trufor" / "weights" / "weights" / "trufor.pth.tar"
    )
    trufor_score_threshold: float = 0.5
    trufor_max_side: int = 1280

    # Benchmarks
    benchmark_metrics_path: str = str(PROJECT_ROOT / "artifacts" / "benchmarks" / "metrics.json")
    benchmark_predictions_path: str = str(PROJECT_ROOT / "artifacts" / "benchmarks" / "predictions.csv")
    benchmark_history_path: str = str(PROJECT_ROOT / "artifacts" / "benchmarks" / "history.json")

    # Inference parity reference (training-side definitions), optional
    parity_reference_path: str = str(PROJECT_ROOT / "aiforge_unet_inference_reference.py")

    # Limits
    max_upload_mb: float = 15.0
    max_pdf_pages: int = 20
    max_pages_per_request: int = 5
    max_tiles_per_page: int = 400
    max_page_pixels: int = 40_000_000
    pdf_render_dpi: int = 200
    preview_max_side: int = 1400
    heatmap_max_side: int = 384
    request_timeout_seconds: float = 300.0

    # HTTP
    cors_allow_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    allowed_hosts: str = "*"
    frontend_dist: str = str(PROJECT_ROOT / "frontend" / "dist")
    log_level: str = "info"

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.model_checkpoint_path).expanduser().resolve()

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allow_origins.split(",") if origin.strip()]

    @property
    def hosts(self) -> list[str]:
        return [host.strip() for host in self.allowed_hosts.split(",") if host.strip()]


def get_settings() -> Settings:
    return Settings()
