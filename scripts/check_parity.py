#!/usr/bin/env python3
"""Compare this app's page score with aiforge_unet_inference_reference.py.

The script loads the reference module from disk, scores one image with its ``score_page``,
then scores the same image through the FastAPI backend's tiling and aggregation path. It
exits non-zero when the scores differ, when the checkpoint values differ, or when the
reference file cannot be imported.

    python scripts/check_parity.py \
        --checkpoint artifacts/models/unet_best.pt \
        --image page.png

Use ``--image`` for a PNG/JPG page. PDFs are not accepted here because the reference
implementation opens a raster image; render the page first.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.checkpoint import Predictor, load_checkpoint  # noqa: E402
from app.config import Settings  # noqa: E402
from app.documents import render_pages  # noqa: E402
from app.inference import analyze_page  # noqa: E402

TOLERANCE = 1e-6


def load_reference(path: Path):
    if not path.is_file():
        raise SystemExit(f"Reference file not found: {path}")
    spec = importlib.util.spec_from_file_location("aiforge_unet_inference_reference", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Reference file could not be loaded: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "artifacts/models/unet_best.pt")
    parser.add_argument("--image", type=Path, required=True, help="PNG or JPEG page image")
    parser.add_argument(
        "--reference",
        type=Path,
        default=PROJECT_ROOT / "aiforge_unet_inference_reference.py",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.image.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise SystemExit("--image must be a PNG or JPEG file. Render PDF pages before comparing.")

    reference = load_reference(args.reference)
    reference_model, checkpoint = reference.load_checkpoint(str(args.checkpoint), "cpu")
    reference_score = reference.score_page(reference_model, str(args.image), "cpu", False)

    app_checkpoint = load_checkpoint(args.checkpoint)
    predictor = Predictor(app_checkpoint, batch_size=args.batch_size)
    settings = Settings()
    page = render_pages(args.image.read_bytes(), settings, [1])[0]
    result = analyze_page(page, predictor, settings)
    app_score = float(result["score"])

    print(f"checkpoint        {args.checkpoint.name}")
    print(f"architecture      {checkpoint['arch']}")
    print(f"epoch             {checkpoint['epoch']}")
    print(f"threshold         {checkpoint['threshold']!r}")
    print(f"crop/stride/top   {checkpoint['crop']}/{checkpoint['stride']}/{checkpoint['top_pixels']}")
    print(f"reference score   {reference_score:.10f}")
    print(f"app score         {app_score:.10f}")
    print(f"absolute diff     {abs(reference_score - app_score):.3e}")
    print(f"tiles             {result['tiles_evaluated']}")
    print(f"validated metrics {checkpoint['val_metrics']}")

    problems = []
    reference_arch = checkpoint.get("arch")
    if app_checkpoint.metadata.architecture != reference_arch:
        problems.append(f"architecture differs ({app_checkpoint.metadata.architecture} != {reference_arch})")
    if app_checkpoint.metadata.crop_side != checkpoint["crop"]:
        problems.append("crop side differs")
    if app_checkpoint.metadata.infer_stride != checkpoint["stride"]:
        problems.append("stride differs")
    if app_checkpoint.metadata.top_pixels != checkpoint["top_pixels"]:
        problems.append("top_pixels differs")
    if app_checkpoint.metadata.page_threshold != float(checkpoint["threshold"]):
        problems.append("threshold differs")

    reference_decision = reference_score >= float(checkpoint["threshold"])
    app_decision = app_score >= float(app_checkpoint.metadata.page_threshold)
    print(f"reference decision {reference_decision}")
    print(f"app decision       {app_decision}")
    if reference_decision != app_decision:
        problems.append(
            f"classification decision differs (reference {reference_decision}, app {app_decision})"
        )
    elif abs(reference_score - app_score) > TOLERANCE:
        problems.append(f"page score differs by {abs(reference_score - app_score):.3e}")

    tile_problem = compare_tiles(reference, reference_model, predictor, args.image)
    if tile_problem:
        problems.append(tile_problem)

    if problems:
        print("PARITY FAIL: " + "; ".join(problems))
        return 1
    print("PARITY OK")
    return 0


def compare_tiles(reference, reference_model, predictor, image_path: Path) -> str | None:
    """Compare per-tile scores when the reference exposes them."""
    if not hasattr(reference, "score_tiles") and not hasattr(reference, "tile_scores"):
        print("per-tile scores   not exposed by the reference; skipped")
        return None
    from app.documents import render_pages
    from app.preprocess import extract_tile, tile_grid

    settings = Settings()
    page = render_pages(image_path.read_bytes(), settings, [1])[0]
    try:
        tiles = tile_grid(page.image.width, page.image.height, predictor.metadata.crop_side, predictor.metadata.infer_stride)
        images = [extract_tile(page.image, tile, predictor.metadata.crop_side) for tile in tiles]
        app_scores = [score for score, _ in predictor.score_tiles(images)]
        reference_scores = None
        if hasattr(reference, "tile_scores"):
            reference_scores = reference.tile_scores(reference_model, str(image_path), "cpu", False)
        if reference_scores is None:
            print("per-tile scores   exposed but not comparable; skipped")
            return None
        if len(reference_scores) != len(app_scores):
            return f"tile count differs ({len(app_scores)} != {len(reference_scores)})"
        worst = max(abs(a - b) for a, b in zip(app_scores, reference_scores))
        print(f"per-tile worst    {worst:.3e}")
        if worst > TOLERANCE:
            return f"per-tile score differs by {worst:.3e}"
        return None
    finally:
        page.image.close()


if __name__ == "__main__":
    raise SystemExit(main())
