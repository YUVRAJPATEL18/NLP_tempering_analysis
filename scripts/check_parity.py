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
    if app_checkpoint.metadata.crop_side != checkpoint["crop"]:
        problems.append("crop side differs")
    if app_checkpoint.metadata.infer_stride != checkpoint["stride"]:
        problems.append("stride differs")
    if app_checkpoint.metadata.top_pixels != checkpoint["top_pixels"]:
        problems.append("top_pixels differs")
    if abs(reference_score - app_score) > TOLERANCE:
        problems.append(f"page score differs by {abs(reference_score - app_score):.3e}")

    if problems:
        print("PARITY FAIL: " + "; ".join(problems))
        return 1
    print("PARITY OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
