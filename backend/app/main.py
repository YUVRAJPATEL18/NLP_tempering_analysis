"""FastAPI application for AI-assisted document local-edit screening."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__, language
from .benchmarks import load_benchmarks
from .checkpoint import CheckpointError, LoadedCheckpoint, Predictor, load_checkpoint
from .config import Settings, get_settings
from .documents import describe, render_pages
from .errors import AppError, DocumentError
from .inference import analyze_pages
from .parity import parity_status
from .schemas import ErrorResponse, HealthResponse, InspectResponse, ModelInfo, PredictResponse
from .trufor import trufor_model
from .trufor_adapter import TruForPredictor, analyze_trufor_pages, availability as trufor_state

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("forensics")

SUPPORTED_MODELS = ("unet", "trufor")


def _trufor_payload(settings: Settings, predictor: TruForPredictor) -> dict:
    from .checkpoint import sha256_file

    path = Path(settings.trufor_weights_path or "")
    return {
        "checkpoint_filename": path.name,
        "checkpoint_sha256": sha256_file(path) if path.is_file() else "",
        "architecture": "trufor_cmx_segformer_b2",
        "task": "general_image_forgery_screening",
        "crop_side": 512,
        "infer_stride": 384,
        "top_pixels": 0,
        "page_threshold": settings.trufor_score_threshold,
        "threshold_source": "display line, not a validated operating point",
        "epoch": predictor.epoch,
        "val_metrics": {},
        "score_kind": "model_score",
        "score_is_calibrated_probability": False,
        "metadata_sources": {
            "threshold": "TRUFOR_SCORE_THRESHOLD (display line only)",
            "crop": "coarse 512 px windows over the TruFor map",
            "stride": "coarse 384 px window stride",
            "top_pixels": "not used by TruFor",
        },
        "metadata_notes": [language.TRUFOR_SCOPE_WARNING, language.TRUFOR_LICENCE_WARNING],
        "scoring_rule": language.TRUFOR_SCORING_RULE,
    }


def _checkpoint_payload(checkpoint: LoadedCheckpoint) -> dict:
    metadata = checkpoint.metadata
    return {
        "checkpoint_filename": checkpoint.filename,
        "checkpoint_sha256": checkpoint.sha256,
        "architecture": metadata.architecture,
        "task": "ai_inpaint_local_edit_screening",
        "crop_side": metadata.crop_side,
        "infer_stride": metadata.infer_stride,
        "top_pixels": metadata.top_pixels,
        "page_threshold": metadata.page_threshold,
        "threshold_source": metadata.sources.get("threshold"),
        "epoch": metadata.epoch,
        "val_metrics": metadata.val_metrics,
        "score_kind": "model_score",
        "score_is_calibrated_probability": False,
        "metadata_sources": metadata.sources,
        "metadata_notes": metadata.notes,
        "scoring_rule": language.UNET_SCORING_RULE.format(top_pixels=metadata.top_pixels),
    }


def _parse_pages(raw: str | None, page_count: int, settings: Settings) -> list[int]:
    if raw is None or raw.strip() == "" or raw.strip().lower() == "all":
        pages = list(range(1, page_count + 1))
    else:
        pages = []
        for piece in raw.replace(";", ",").split(","):
            piece = piece.strip()
            if not piece:
                continue
            try:
                page_number = int(piece)
            except ValueError as exc:
                raise DocumentError(
                    "invalid_page_selection",
                    "Page selection must be a comma-separated list of page numbers.",
                ) from exc
            if not 1 <= page_number <= page_count:
                raise DocumentError("invalid_page_selection", f"Page {page_number} is outside 1-{page_count}.")
            pages.append(page_number)
        if not pages:
            raise DocumentError("invalid_page_selection", "No pages selected.")
        pages = sorted(set(pages))

    if len(pages) > settings.max_pages_per_request:
        raise DocumentError(
            "too_many_selected_pages",
            f"Select at most {settings.max_pages_per_request} pages per request.",
            hint="Analyze the document in several requests, one page group at a time.",
        )
    return pages


async def _read_upload(upload: UploadFile, settings: Settings) -> bytes:
    limit = int(settings.max_upload_mb * 1024 * 1024)
    if upload.size is not None and upload.size > limit:
        raise DocumentError(
            "file_too_large",
            f"File exceeds the {settings.max_upload_mb:g} MB limit.",
            status_code=413,
        )
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise DocumentError(
                "file_too_large",
                f"File exceeds the {settings.max_upload_mb:g} MB limit.",
                status_code=413,
            )
        chunks.append(chunk)
    if total == 0:
        raise DocumentError("empty_file", "The uploaded file is empty.", status_code=400)
    return b"".join(chunks)


async def _run_blocking(function, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, function, *args)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    frontend_dist = Path(settings.frontend_dist)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.checkpoint = None
        app.state.predictor = None
        app.state.setup_error = None
        app.state.trufor = None
        app.state.trufor_payload = None
        app.state.inference_slots = asyncio.Semaphore(settings.max_concurrent_inference)
        try:
            checkpoint = await _run_blocking(
                lambda: load_checkpoint(
                    settings.checkpoint_path,
                    threshold_override=settings.model_page_threshold,
                    expected_sha256=settings.model_checkpoint_sha256,
                )
            )
        except CheckpointError as exc:
            app.state.setup_error = {"code": exc.code, "message": exc.message, "hint": exc.hint}
            logger.error("model not available: %s", exc.message)
        except Exception:  # noqa: BLE001 - report, do not crash the server silently
            logger.exception("unexpected error while loading the checkpoint")
            app.state.setup_error = {
                "code": "model_error",
                "message": "The checkpoint could not be loaded. Screening is disabled until this is fixed.",
                "hint": "Check the server log and MODEL_CHECKPOINT_PATH.",
            }
        else:
            app.state.checkpoint = checkpoint
            app.state.predictor = Predictor(checkpoint, batch_size=settings.inference_batch_size)
            logger.info(
                "loaded checkpoint %s (sha256 %s..., epoch %s, threshold %.6f, crop %d, stride %d, top %d)",
                checkpoint.filename,
                checkpoint.sha256[:12],
                checkpoint.metadata.epoch,
                checkpoint.metadata.page_threshold,
                checkpoint.metadata.crop_side,
                checkpoint.metadata.infer_stride,
                checkpoint.metadata.top_pixels,
            )

        trufor = trufor_state(settings)
        if trufor["available"]:
            app.state.trufor = TruForPredictor(
                Path(settings.trufor_code_path or ""),
                Path(settings.trufor_weights_path or ""),
                settings.trufor_max_side,
                expected_weights_sha256=settings.trufor_weights_sha256,
                allow_legacy_load=settings.trufor_allow_legacy_load,
            )
            logger.info("TruFor files found; the model loads on first use")
        else:
            logger.info("TruFor not available: %s", trufor["reason"])
        yield

    app = FastAPI(
        title="Document Local-Edit Screening API",
        description=language.TASK_SCOPE,
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings

    @app.middleware("http")
    async def sensitive_no_store(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path.startswith(("/predict", "/inspect", "/api/predict", "/api/inspect")):
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"
        return response

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
    if settings.hosts and settings.hosts != ["*"]:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.hosts)

    def require_predictor() -> tuple[LoadedCheckpoint, Predictor]:
        if app.state.setup_error:
            error = app.state.setup_error
            raise AppError(error["code"], error["message"], status_code=503, hint=error.get("hint"))
        if app.state.predictor is None or app.state.checkpoint is None:
            raise AppError(
                "model_not_configured",
                language.MODEL_NOT_CONFIGURED_MESSAGE,
                status_code=503,
            )
        return app.state.checkpoint, app.state.predictor

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(exc.to_dict(), status_code=exc.status_code)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": f"http_{exc.status_code}", "message": str(exc.detail)}},
            status_code=exc.status_code,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {
                "error": {
                    "code": "invalid_request",
                    "message": "The request fields are not valid.",
                    "hint": "Send multipart form data with a `file` field; `pages`, `dpi` and `model` are optional.",
                }
            },
            status_code=422,
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        checkpoint: LoadedCheckpoint | None = app.state.checkpoint
        limits = {
            "max_upload_mb": settings.max_upload_mb,
            "max_pdf_pages": settings.max_pdf_pages,
            "max_pages_per_request": settings.max_pages_per_request,
            "max_page_pixels": settings.max_page_pixels,
            "max_request_pixels": settings.max_request_pixels,
            "max_tiles_per_page": settings.max_tiles_per_page,
            "max_concurrent_inference": settings.max_concurrent_inference,
        }
        if app.state.setup_error:
            error = app.state.setup_error
            missing = "No checkpoint found" in error["message"]
            return HealthResponse(
                status="model_not_configured" if missing else "model_error",
                ready=False,
                version=__version__,
                setup_error={"code": error["code"], "message": error["message"], "hint": error.get("hint")},
                limits=limits,
            )
        return HealthResponse(
            status="ok" if checkpoint else "model_not_configured",
            ready=checkpoint is not None,
            version=__version__,
            checkpoint_filename=checkpoint.filename if checkpoint else None,
            page_threshold=checkpoint.metadata.page_threshold if checkpoint else None,
            limits=limits,
        )

    @app.get("/ready", tags=["system"])
    @app.get("/api/ready", tags=["system"])
    async def ready() -> JSONResponse:
        checkpoint: LoadedCheckpoint | None = app.state.checkpoint
        if app.state.setup_error or checkpoint is None:
            return JSONResponse({"ready": False, "status": "not_ready"}, status_code=503)
        return JSONResponse({"ready": True, "status": "ok"}, status_code=200)

    @app.get("/models", tags=["model"])
    @app.get("/api/models", tags=["model"])
    async def models():
        checkpoint: LoadedCheckpoint | None = app.state.checkpoint
        unet = {
            "id": "unet",
            "name": "U-Net (ResNet-34 encoder)",
            "available": checkpoint is not None,
            "status": "ready" if checkpoint is not None else "model_not_configured",
            "architecture": checkpoint.metadata.architecture if checkpoint else None,
            "default": True,
        }
        return {
            "models": [unet, trufor_model(settings)],
            "fusion": {
                "available": False,
                "message": (
                    "Scores are not averaged or ensembled. A fusion would need grouped validation "
                    "and an untouched independent evaluation before it could be reported."
                ),
            },
        }

    @app.get("/model-info", response_model=ModelInfo, tags=["model"])
    @app.get("/api/model-info", response_model=ModelInfo, tags=["model"])
    async def model_info() -> ModelInfo:
        checkpoint, _ = require_predictor()
        metadata = checkpoint.metadata
        return ModelInfo(
            **_checkpoint_payload(checkpoint),
            preprocessing={
                "input_to_model": "RGB float in [0, 1]; the model normalizes and adds the high-pass channel",
                "high_pass": "x - 3x3 mean(x), scaled by 10, concatenated after ImageNet-normalized RGB",
                "resize": None,
                "crop_padding": "white (255, 255, 255) padding to the full crop size",
            },
            tiling={
                "crop_side": metadata.crop_side,
                "stride": metadata.infer_stride,
                "top_pixels": metadata.top_pixels,
                "aggregation": "page score = maximum tile score",
                "tile_score": f"mean of the top {metadata.top_pixels} pixel probabilities",
                "edge_handling": "final row/column tile aligned to the far page edge",
                "localization": "coarse candidate tiles plus an approximate model heatmap, not a mask",
            },
            parameter_count=checkpoint.parameter_count,
            checkpoint_size_bytes=checkpoint.size_bytes,
            task_scope=language.TASK_SCOPE,
            limitations=[
                language.TILE_WARNING,
                language.SCORE_WARNING,
                language.METRICS_SCOPE_WARNING,
                "The threshold is the saved checkpoint value. It is not a calibrated decision boundary.",
                "Trained on AIForge-Doc v2 only. Behaviour on other generators, issuers, languages, scanners, printed copies or manual edits is not established.",
                "No issuer verification, no signature validation, no metadata analysis, and no verified pixel-level mask.",
            ],
            parity=parity_status(settings),
        )

    @app.get("/benchmarks", tags=["model"])
    @app.get("/api/benchmarks", tags=["model"])
    async def benchmarks():
        return load_benchmarks(settings, app.state.checkpoint)

    @app.post("/inspect", response_model=InspectResponse, tags=["analysis"], responses={415: {"model": ErrorResponse}})
    @app.post("/api/inspect", response_model=InspectResponse, tags=["analysis"], responses={415: {"model": ErrorResponse}})
    async def inspect_document(file: UploadFile = File(...)) -> InspectResponse:
        data = await _read_upload(file, settings)
        try:
            info = await asyncio.wait_for(
                _run_blocking(describe, data, settings),
                timeout=settings.request_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise DocumentError("processing_timeout", "The document took too long to inspect.", status_code=504) from exc
        return InspectResponse(
            kind=info.kind,
            page_count=info.page_count,
            pages=[
                {"page_number": index + 1, "width": width, "height": height}
                for index, (width, height) in enumerate(info.sizes)
            ],
            render_dpi=info.render_dpi,
            limits={
                "max_upload_mb": settings.max_upload_mb,
                "max_pdf_pages": settings.max_pdf_pages,
                "max_pages_per_request": settings.max_pages_per_request,
                "max_page_pixels": settings.max_page_pixels,
            },
            privacy=language.PRIVACY_NOTE,
        )

    @app.post("/predict", response_model=PredictResponse, tags=["analysis"], responses={415: {"model": ErrorResponse}})
    @app.post("/api/predict", response_model=PredictResponse, tags=["analysis"], responses={415: {"model": ErrorResponse}})
    async def predict(
        file: UploadFile = File(...),
        pages: str | None = Form(default=None),
        dpi: int | None = Form(default=None),
        model: str = Form(default="unet"),
        quick: bool = Form(default=False),
        fast: bool = Form(default=False),
        original: UploadFile | None = File(default=None),
    ) -> dict:
        if fast and model == "unet":
            from .region import WEIGHTS
            if not WEIGHTS.is_file():
                raise DocumentError("region_unavailable", "Fast scan needs the private region selector. Turn off Fast scan for full detail.", status_code=503)
        if fast and quick:
            raise DocumentError("invalid_mode", "Choose one scan mode.")
        if model not in SUPPORTED_MODELS:
            raise AppError(
                "model_not_available",
                f"Model {model!r} is not available in this build.",
                status_code=501,
                hint=language.TRUFOR_UNAVAILABLE if model in ("trufor", "side_by_side") else None,
            )
        trufor_predictor = None
        if model == "trufor":
            if not trufor_state(settings)["available"] or app.state.trufor is None:
                raise AppError(
                    "model_not_available",
                    "TruFor is not installed on this server.",
                    status_code=501,
                    hint=language.TRUFOR_UNAVAILABLE,
                )
            trufor_predictor = app.state.trufor
            if fast:
                settings_for_scan = settings.model_copy(update={"trufor_max_side": min(160, settings.trufor_max_side)})
            else:
                settings_for_scan = settings
            checkpoint, predictor = None, None
        else:
            checkpoint, predictor = require_predictor()
        data = await _read_upload(file, settings)
        try:
            info = await asyncio.wait_for(
                _run_blocking(describe, data, settings),
                timeout=settings.request_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise DocumentError("processing_timeout", "Reading the document took too long.", status_code=504) from exc
        selected = _parse_pages(pages, info.page_count, settings)
        total_pixels = sum(info.sizes[number - 1][0] * info.sizes[number - 1][1] for number in selected)
        if total_pixels > settings.max_request_pixels:
            raise DocumentError(
                "request_pixel_budget_exceeded",
                "The selected pages exceed the total pixel budget for one request.",
                status_code=413,
                hint=(
                    f"Selected {total_pixels:,} pixels; the limit is {settings.max_request_pixels:,}. "
                    "Select fewer pages, or raise MAX_REQUEST_PIXELS."
                ),
            )
        try:
            rendered = await asyncio.wait_for(
                _run_blocking(render_pages, data, settings, selected, dpi),
                timeout=settings.request_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise DocumentError("processing_timeout", "Rendering the document took too long.", status_code=504) from exc

        differences = None
        if original is not None:
            from .fields import compare_original
            if quick or len(selected) != 1 or rendered[0].image.width * rendered[0].image.height > 8_000_000:
                raise DocumentError("reference_limit", "Compare one page at a time, up to 8 megapixels, without resizing.")
            source = await _read_upload(original, settings)
            def compare():
                reference = render_pages(source, settings, selected, dpi)
                try:
                    return compare_original(rendered[0].image, reference[0].image)
                finally:
                    for item in reference:
                        item.image.close()
            differences = await _run_blocking(compare)
            del source

        reduced = []
        if quick and model == "unet":
            from PIL import Image
            for page in rendered:
                if max(page.image.size) > 512:
                    page.image.thumbnail((512, 512), Image.Resampling.LANCZOS)
                    page.render_dpi = None
                    reduced.append(str(page.page_number))

        omitted = [number for number in range(1, info.page_count + 1) if number not in selected]
        async with app.state.inference_slots:
            try:
                if trufor_predictor is not None:
                    analysis = await asyncio.wait_for(
                        _run_blocking(
                            partial(analyze_trufor_pages, omitted_pages=omitted),
                            rendered,
                            trufor_predictor,
                            settings_for_scan,
                        ),
                        timeout=settings.request_timeout_seconds,
                    )
                else:
                    analysis = await asyncio.wait_for(
                        _run_blocking(partial(analyze_pages, omitted_pages=omitted, focused=fast), rendered, predictor, settings),
                        timeout=settings.request_timeout_seconds,
                    )
            except asyncio.TimeoutError as exc:
                # Do not close the page images here. The worker thread still owns them and
                # closes them in analyze_pages/analyze_trufor_pages when it finishes.
                raise DocumentError(
                    "processing_timeout",
                    "Screening took too long and was stopped.",
                    status_code=504,
                    hint="Select fewer pages, lower the render DPI, or raise REQUEST_TIMEOUT_SECONDS and TRUFOR_MAX_SIDE.",
                ) from exc

        if differences is not None:
            analysis["pages"][0].update(review_fields=differences, reference_checked=True)
            analysis["warnings"].insert(0, "Reference boxes show up to three visual changes. Compression or misalignment can cause differences. Scores are independent.")
        if reduced:
            analysis["warnings"].insert(0, "Quick scan reduced page(s) " + ", ".join(reduced)
                + " to 512 px on the long edge. Small edits can be missed. Coordinates refer to the reduced image.")
        if trufor_predictor is not None:
            if app.state.trufor_payload is None:
                app.state.trufor_payload = _trufor_payload(settings, trufor_predictor)
            model_payload = app.state.trufor_payload
        else:
            model_payload = _checkpoint_payload(checkpoint)
            if fast:
                model_payload.update(crop_side=256, infer_stride=0,
                    scoring_rule="One selected native 256 px region, mean of its 200 highest pixel scores.")
        if fast:
            analysis["warnings"].insert(0, "Fast scan: " + (
                "TruFor used at most 160 px on the long edge." if trufor_predictor is not None
                else "U-Net checked only the outlined region at native resolution.")
                + " Edits may be missed. Use full detail for a complete review.")

        return {
            "request_id": str(uuid4()),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": model_payload,
            "document": {
                "kind": info.kind,
                "page_count": info.page_count,
                "analyzed_pages": selected,
                "render_dpi": rendered[0].render_dpi if rendered else None,
                "source_persisted": False,
            },
            "pages": analysis["pages"],
            "warnings": analysis["warnings"],
            "disclaimer": language.DISCLAIMER,
            "privacy": language.PRIVACY_NOTE,
        }

    if frontend_dist.is_dir():
        assets = frontend_dist / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")
        resolved_root = frontend_dist.resolve()

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa(full_path: str):
            candidate = (frontend_dist / full_path).resolve()
            if full_path and candidate.is_file() and resolved_root in candidate.parents:
                return FileResponse(candidate)
            index = frontend_dist / "index.html"
            if index.is_file():
                return FileResponse(index)
            raise AppError("frontend_not_built", "The frontend build was not found.", status_code=404)

    return app


app = create_app()
