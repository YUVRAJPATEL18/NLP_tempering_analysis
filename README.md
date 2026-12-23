# Document Local-Edit Screening

[Open the live app](https://aiforge-document-screening.onrender.com/) · [API docs](https://aiforge-document-screening.onrender.com/docs)

A web app that screens document pages for **possible AI-inpainted local edits**. It wraps
the trained AIForge U-Net in a FastAPI service and a React interface.

> This model only screens for patterns associated with AI-inpainted local edits. It cannot
> verify the issuer, prove authenticity, determine intent, or rule out other kinds of tampering.
> Human review and trusted issuer/signature checks are required.

It is not issuer authentication, not a fraud decision, and not a universal fake-document
detector. The network emits a pixel score map, but there is **no separately calibrated pixel
threshold**: the heatmap is approximate model attention, not a verified edit mask. Page scores
are uncalibrated model scores, not probabilities.

## The checkpoint this app serves

Read from `artifacts/models/unet_best.pt` at startup:

| Field | Value |
| --- | --- |
| File | `unet_best.pt` (97,921,345 bytes) |
| SHA-256 | `03bdfe0a08356f611869f22b548c1422f1fb6e00e2b1bb1f8b3e49df1ac5231b` |
| `arch` | `resnet34_unet_hp_v1` |
| `epoch` | 26 |
| `threshold` | `0.9999959170818329` |
| `crop` / `stride` / `top_pixels` | 512 / 384 / 200 |
| Parameters | 24,438,689 |
| Task | screening for AI-inpainted local edits |

Top-level checkpoint keys: `arch`, `model`, `threshold`, `epoch`, `val_metrics`, `crop`,
`stride`, `top_pixels`. The weights load **strictly** from `model`; a missing key, wrong shape
or wrong `arch` stops startup. There is no random-weight fallback and no demo mode.

The model code in `backend/app/model.py` is taken from
`aiforge_unet_inference_reference.py`, which was **derived from the training script after
training**. It contains no training loop and no augmentation code. The backend does not
normalize RGB: `UNet.forward` takes RGB in `[0, 1]` and applies ImageNet normalization plus the
high-pass residual channel itself.

## What is in the box

```text
aiforge_unet_inference_reference.py   source of truth for the architecture and score_page()
backend/
  app/
    model.py         UNet + conv_block, copied from the reference
    checkpoint.py    strict load, required-key checks, Predictor
    preprocess.py    starts(), white padding, [0,1] tensors, top-pixel mean, max pooling
    inference.py     page scoring, candidate tiles, translucent heatmap, preview
    documents.py     image + PDF decoding (PyMuPDF, local only), limits
    benchmarks.py    metrics provenance, internal-split labelling
    parity.py        reports whether the reference file is present
    trufor.py        model card for the TruFor research baseline
    trufor_adapter.py inference adapter around the authors' TruFor code
    language.py      user-facing safety wording
    main.py          FastAPI app: /health /inspect /predict /model-info /benchmarks /models
  tests/             104 tests: checkpoint, tiling/aggregation, PDF/image errors, API
frontend/            React + TypeScript + Vite UI
artifacts/models/    place unet_best.pt here (git-ignored)
artifacts/benchmarks/ metrics.json, predictions.csv, history.json (run artifacts)
scripts/check_parity.py  compares one page score with the reference implementation
```

## Quick start

Requirements: Python 3.11+ (tested on 3.13), Node 20+.

```bash
# 1. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements-dev.txt
# CPU-only PyTorch, if you do not already have a GPU build:
# pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

# 2. Checkpoint (see the next section)
mkdir -p artifacts/models
cp ~/Downloads/aiforge_unet_bundle/unet_best.pt artifacts/models/unet_best.pt

# 3. API (terminal 1)
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# 4. UI in dev mode (terminal 2)
cd frontend
npm install
npm run dev        # http://127.0.0.1:5173, proxies /api to the API
```

Single-process run (the API serves the built UI):

```bash
cd frontend && npm install && npm run build && cd ..
cd backend && uvicorn app.main:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

Without a checkpoint the UI shows **Model not configured** and `/predict` returns `503`.
There are no demo predictions.

## Checkpoint placement

The checkpoint is **not** committed: `*.pt`, `*.pth`, `*.ckpt` and `artifacts/models/*` are in
`.gitignore`.

1. Put `unet_best.pt` at `artifacts/models/unet_best.pt`, **or** set `MODEL_CHECKPOINT_PATH` to
   any server-side path (absolute paths and `~` work).
2. For external artifact storage, do not copy the file into the repo. Fetch it at deploy time
   and point the variable at the mounted path:

   ```bash
   aws s3 cp "s3://$ARTIFACT_BUCKET/forensics/unet_best.pt" /var/lib/models/unet_best.pt
   export MODEL_CHECKPOINT_PATH=/var/lib/models/unet_best.pt
   ```

3. `docker compose up --build` mounts `./artifacts/models` read-only at `/models`.

The checkpoint is hashed at startup. The SHA-256 is reported by `/model-info` and is used to
match benchmark metrics. Set `MODEL_CHECKPOINT_SHA256` to pin the digest: the file is hashed
and checked **before** deserialization, and a mismatch stops startup.

Loading uses `torch.load(..., weights_only=True)` only. There is no fallback to unrestricted
loading. A legacy archive with `model_state_dict` is rejected with a message that names the
layout. Every parameter and floating-point buffer is checked for NaN and Inf, and `epoch` and
`val_metrics` must have the documented types.

## Checkpoint contract

Required, top level:

| Key | Rule |
| --- | --- |
| `arch` | Must equal `resnet34_unet_hp_v1`. |
| `model` | State dict with `stem.0.weight` of shape `[64, 6, 7, 7]` and `head.weight` of shape `[1, 32, 1, 1]`. Loaded with `strict=True`. |
| `threshold` | Float in `(0, 1]`. The page-level decision threshold. |
| `epoch` | Reported on the model page. |
| `val_metrics` | Reported on the model page. Not used for decisions. |
| `crop`, `stride`, `top_pixels` | Used for tiling and aggregation exactly as stored. |

Any missing key, a different `arch`, an incompatible state dict, a non-finite weight, or a
crop/stride/top-pixel value outside its valid range stops startup with a specific message.
`MODEL_PAGE_THRESHOLD` is an explicit override; responses then report that source.

## How a page is scored

`backend/app/preprocess.py` and `backend/app/inference.py` mirror the reference `score_page()`:

1. Decode the page in memory. PDF pages are rasterized locally with PyMuPDF at
   `PDF_RENDER_DPI` (default 200) after `/Rotate` is applied.
2. Build the crop grid with the reference `starts()` rule: if an axis is no longer than the
   crop, one start at 0; otherwise `range(0, length - crop + 1, stride)` plus one tile aligned
   to the far edge. Row-major, `for y: for x`.
3. Paste each crop on a white 512×512 canvas. Pass RGB values in `[0, 1]`; the model
   normalizes and builds the high-pass channel.
4. Each crop returns a one-channel logit map at full crop resolution. Sigmoid gives pixel
   probabilities; the tile score is the mean of the top 200 values.
5. The page score is the **maximum** tile score. It is compared with the saved threshold using
   `score >= threshold`.

Candidate tiles are the tiles at or above the threshold (max 8). The heatmap is the
max-combined pixel map of all tiles, downsampled and drawn as a translucent red overlay.

### Parity with the reference

```bash
python scripts/check_parity.py --image page.png
```

It loads the reference module, scores the image with its `score_page()`, scores the same image
through the backend, and exits non-zero if any of these differ: architecture, crop, stride,
top_pixels, threshold, or the final classification decision. A page-score difference above
`1e-6` also fails. A decision difference fails even when the score gap is below `1e-6`.
Per-tile comparison runs when the reference exposes tile scores. The backend now uses the
reference float32 `topk().values.mean()` aggregation, not a float64 NumPy mean.

Observed on a 1240×1755 page rendered from a PDF at 150 DPI, 15 tiles:

```text
reference score   0.9999994040
app score         0.9999993200
absolute diff     8.395e-08
PARITY OK
```

The small remainder comes from float32 aggregation in the reference versus float64 averaging
in the app for the top-200 mean. It is far below any distance between page scores.

## API

Both `/health` and `/api/health` exist (the UI uses `/api` through a same-origin proxy).
Interactive docs: `http://127.0.0.1:8000/docs`.

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/models

curl -F "file=@page.png" http://127.0.0.1:8000/predict

curl -F "file=@contract.pdf" -F "pages=1,3" -F "dpi=200" \
     http://127.0.0.1:8000/predict

curl -F "file=@contract.pdf" http://127.0.0.1:8000/inspect
curl http://127.0.0.1:8000/model-info
curl http://127.0.0.1:8000/benchmarks
```

`POST /predict` response (abridged):

```json
{
  "request_id": "…",
  "generated_at": "2026-12-10T13:04:14+00:00",
  "model": {
    "checkpoint_filename": "unet_best.pt",
    "checkpoint_sha256": "03bdfe0a…",
    "architecture": "resnet34_unet_hp_v1",
    "crop_side": 512, "infer_stride": 384, "top_pixels": 200,
    "page_threshold": 0.9999959170818329,
    "threshold_source": "threshold", "epoch": 26,
    "score_kind": "model_score", "score_is_calibrated_probability": false
  },
  "document": {"kind": "image", "page_count": 1, "analyzed_pages": [1], "source_persisted": false},
  "pages": [{
    "page_number": 1, "width": 1240, "height": 1755, "render_dpi": null,
    "tiles_evaluated": 15, "crop_side": 512, "infer_stride": 384, "top_pixels": 200,
    "score": 0.99999932, "threshold": 0.9999959170818329,
    "above_threshold": true, "label": "review_recommended",
    "headline": "The model saw a possible edit made with AI on this page. Please check it by hand.",
    "top_tile_scores": [0.99999932, 0.99999917, 0.99999861],
    "candidate_tiles": [{"x": 0, "y": 1243, "width": 512, "height": 512, "score": 0.99999932, "rank": 1}],
    "ranked_tiles": [{"x": 0, "y": 1243, "width": 512, "height": 512, "score": 0.99999932, "rank": 1, "above_threshold": true}],
    "heatmap": {"mime_type": "image/png", "width": 271, "height": 384, "model_scale": 1.0, "data_base64": "…", "note": "…"},
    "preview": {"mime_type": "image/jpeg", "width": 989, "height": 1400, "scale": 0.798, "data_base64": "…"}
  }],
  "warnings": ["…"], "disclaimer": "This model only screens …", "privacy": "Documents are processed in memory …"
}
```

Coordinates are in the analyzed pixel frame: native pixels for images, rendered pixels at
`render_dpi` for PDFs. `model_scale` is crop pixels per heatmap pixel.

Errors are structured:

```json
{"error": {"code": "too_many_tiles", "message": "Page 1 needs 512 tiles; the limit is 400.", "hint": "…"}}
```

Codes: `unsupported_type` (415), `file_too_large` (413), `empty_file` (400), `malformed_image`,
`malformed_pdf`, `encrypted_pdf`, `too_many_pages`, `invalid_page_selection`, `image_too_large`,
`too_many_tiles`, `processing_timeout` (504), `model_not_available` (501),
`checkpoint_incompatible` / `model_not_configured` (503).

## Supported formats and limits

| Limit | Default | Environment variable |
| --- | --- | --- |
| Upload size | 15 MB | `MAX_UPLOAD_MB` |
| Formats | PNG, JPG, JPEG, PDF (checked by file signature) | — |
| PDF pages in a document | 20 | `MAX_PDF_PAGES` |
| Pages per request | 5 | `MAX_PAGES_PER_REQUEST` |
| Tiles per page | 400 | `MAX_TILES_PER_PAGE` |
| Page pixels | 40,000,000 | `MAX_PAGE_PIXELS` |
| PDF render DPI | 200 (72–400) | `PDF_RENDER_DPI` |
| Request timeout | 300 s | `REQUEST_TIMEOUT_SECONDS` |
| Inference batch | 8 tiles | `INFERENCE_BATCH_SIZE` |
| Preview long edge | 1400 px | `PREVIEW_MAX_SIDE` |
| Heatmap long edge | 384 px | `HEATMAP_MAX_SIDE` |

Password-protected, corrupt and rotated PDFs are handled explicitly; EXIF orientation is
applied before analysis; decompression bombs are rejected.

Running time on this machine (CPU, no GPU): a 1240×1755 image with 15 tiles took 9.2 s; a
1653×2339 PDF page at 200 DPI with 24 tiles took 12.1 s. Larger pages take longer.

## Metrics provenance

Metrics are read from `BENCHMARK_METRICS_PATH` at request time — never hard-coded. The bundle
contains `validation` (590 pages) and `holdout` (594 pages) sections from a **grouped split of
the AIForge-Doc v2 TrainingSet**. They are internal estimates, not an external test result, and
earlier exploratory runs inspected the official test partition. The UI labels them that way.

`metrics.json` has no `checkpoint_sha256`, so the page currently shows an **unverified
provenance** warning: the numbers are displayed but cannot be tied to the served file by
checksum. To change that, add the checksum to the file; see `artifacts/benchmarks/README.md`.
A file naming a different checkpoint makes the app withhold the numbers entirely.

## TruFor research baseline

TruFor is an optional second model. It runs only when you select it in the model selector. The
code and weights are **not** part of this repository and are installed manually for local PyTorch use. The nonprofit Render build fetches them automatically.
They are licensed for informational and nonprofit use only, so the operator installs them.

Paths used here (both are git-ignored):

```
artifacts/trufor/TruFor/                              # git clone of the official repository
artifacts/trufor/weights/weights/trufor.pth.tar      # author-supplied weights, MD5 7bee48f3476c75616c3c5721ab256ff8
```

Set the two paths, then restart the server:

```
TRUFOR_CODE_PATH=artifacts/trufor/TruFor/TruFor_train_test
TRUFOR_WEIGHTS_PATH=artifacts/trufor/weights/weights/trufor.pth.tar
```

The official archive is a legacy pickle, so `weights_only=True` cannot read it. Restricted
loading is the default: TruFor stays unavailable. To use the authors' file, pin its SHA-256
(`ac1d90e329a72e0d66e8665e123a19e94bfae3209c3ef8a4f9ca3b91578c7844` here) and set
`TRUFOR_ALLOW_LEGACY_LOAD=1`. The digest is checked before the legacy load. Do this only for a
file you trust. A missing detection-head output returns `score_unavailable`, never a zero score.

How a page is scored:

* the page is scored as **one image**, scaled down only when its long side exceeds
  `TRUFOR_MAX_SIDE` (default 1280 px), because CPU time rises quickly with size;
* RGB in [0, 1] divided by 256, exactly as the authors' `test.py` does;
* the authors' own config, network and weights run unchanged; nothing is re-implemented and the
  weights are never loaded into the U-Net;
* the page score is TruFor's detection score in [0, 1]. The heatmap is their localization map;
* the 512 px windows are coarse guides: each shows the mean of the map inside it. They are not
  per-window TruFor scores;
* `TRUFOR_SCORE_THRESHOLD` (default 0.5) is a **display line only**. It is not a validated
  operating point on this dataset;
* scores from the two models are never averaged or ensembled.

Licence and limits:

* informational and nonprofit use only. Not permissively open source and not cleared for
  commercial use. Get permission or choose another model for commercial use;
* TruFor is a general image-forgery model. It was not trained on AIForge-Doc v2;
* the reported zero-shot AUC 0.599 on AIForge-Doc v2 comes from the dataset paper
  (<https://arxiv.org/abs/2604.25213>), not from a measurement here;
* CPU runtime measured here: 9.6 s for a 755 x 557 crop through the API (first call, includes
  model load) and 27.7 s for a 1342 x 736 image in the inference process. Larger pages take longer.

## Privacy

- The app keeps no upload directory and deletes nothing at the end because it keeps no copy.
  The web framework can buffer a large multipart upload in a system temporary file while the
  request is parsed; that buffer is closed when the request ends.
- File names and document contents are not logged. Startup logs the checkpoint filename, its
  SHA-256 prefix, epoch, threshold and tiling.
- PDF rendering uses local PyMuPDF. No document bytes go to a third-party API.
- The preview and heatmap travel inside the response and are not stored or cached.
- The Markdown report contains scores, threshold, tile coordinates and warnings only — no page
  image, no heatmap and no file name.
- There is no retention feature. If one is added, disclose it in the UI.

## Accessibility

Semantic landmarks, a skip link, labelled controls, visible `:focus-visible` outlines, a
keyboard-operable drop zone and tabs, `aria-live` status messages, `role="alert"` errors,
`aria-pressed` zoom buttons, table captions, reduced-motion support and a responsive layout.
Colour is never the only signal: status is always written as text, and there are no "verified"
or "authentic" badges.

## Tests

```bash
cd backend
python -m pytest            # 104 tests, no checkpoint needed
```

Coverage:

- `test_checkpoint.py` — strict load, metadata, full-resolution output, reference state-dict
  equality, missing keys, wrong arch, RGB first convolution, missing/out-of-range threshold,
  override reporting, no partial load.
- `test_preprocess.py` — `starts()` parity across lengths, edge alignment, row-major grid, full
  pixel coverage, white padding, `[0, 1]` RGB input without normalization, top-pixel mean equal
  to torch `topk`, max pooling, inclusive threshold.
- `test_documents.py` — signature detection, malformed PNG/PDF, encrypted and empty PDFs, page
  limits, page selection, DPI bounds, pixel limits, rotation.
- `test_api.py` — mocked-model API: health, models, model info, inspect, below/above threshold,
  preview and heatmap decoding, PDF page selection, page limits, unavailable baseline (501),
  unsupported type, empty file, malformed uploads, oversize upload, missing checkpoint (503).
- `test_benchmarks.py` — verified/stale/unverified/invalid metrics and nested splits.

These are tests of wiring and transformations. They do **not** measure model accuracy.

## Verification status

Run in this environment:

| Check | Result |
| --- | --- |
| Checkpoint inspection | Keys, shapes, arch, epoch 26, threshold, crop/stride/top_pixels read as listed above. |
| Strict load into this app | OK; 24,438,689 parameters. |
| App model vs reference state dict | Same key order and shapes (test). |
| Page-score parity | Reference `0.9999994040` vs app `0.9999993200`, diff `8.4e-8`. |
| `python -m pytest` | **77 passed** (U-Net contract plus TruFor adapter tests with a stub model). |
| `npm run build` | TypeScript check and Vite build pass. |
| HTTP `/health`, `/models`, `/model-info`, `/benchmarks` | 200; model ready; metrics show `unverified_provenance`. |
| HTTP `/predict` on a PNG | 1240×1755, 15 tiles, score 0.999999, heatmap and preview decode, 9.2 s. |
| HTTP `/predict` on a PDF page | 1653×2339 at 200 DPI, 24 tiles, score 0.999998, 12.1 s. |
| Browser pass | Analyze, Results and Model pages rendered with this checkpoint; upload, run, heatmap element and the TruFor option checked; a horizontal-overflow bug in the results grid was found and fixed. |
| TruFor load | Official code plus `trufor.pth.tar` (epoch 81); weights archive MD5 `7bee48f3476c75616c3c5721ab256ff8` checked. |
| TruFor on a certificate crop | 755×557, score `0.261075`, below the 0.5 display line, 9.6 s including the first model load. U-Net on the same crop: `0.999998`, flagged. |
| TruFor in the UI | Selected in the model selector, ran from the browser, result and heatmap shown as a separate model. |

Not done:

- No Docker build was run.
- No TruFor accuracy, calibration or threshold was measured. The 0.5 line is a display choice.
- TruFor never runs by default, and no comparison table of the two models was produced.
- No accuracy, calibration or threshold claim is made here, and the reported metrics were not
  recomputed from `predictions.csv`.
- No human review of the interface beyond the screenshots below.
- The model's behaviour on scanned, printed, photographed or out-of-dataset documents was not
  measured. On a cleanly vector-rendered PDF page used for the parity check it scored ~1.0 and
  therefore flagged it; that is a real signal of sensitivity to out-of-distribution input, not
  evidence that the page was edited.

## Limitations

- Trained on AIForge-Doc v2 only. Behaviour on other generators, issuers, languages, scanners,
  printed copies or manual edits is not established.
- The heatmap is model output. It is not a segmentation ground truth and has no calibrated pixel
  threshold.
- Scores are uncalibrated. The threshold is the saved training value, not tuned for this app.
- The page score is the single highest tile score, so one strong tile can flag a page.
- The model cannot rule out other tampering, verify signatures or read document metadata.
- Validation and holdout numbers are an internal grouped split, not an external estimate.

## Screenshots

`docs/screenshots/analyze.png`, `results.png` and `model.png` were taken against the real
checkpoint. The Analyze and Results shots use a **synthetic test page generated in the browser**
for interface checking; its 0.174 score means nothing. The Model page shows the real checkpoint
metadata.

## Docker

```bash
docker compose up --build
# open http://127.0.0.1:8000 ; checkpoint comes from ./artifacts/models
```

The image expects `artifacts/models/unet_best.pt` on the host and mounts it read-only. This
command has not been run in this environment.

## Render deployment

Use the repository root on branch `render-deploy` as one Docker web service on the Free plan.
The Render GitHub connection needs read access to the application and the private
`private-model` submodule. Authorized local builders can run
`git submodule update --init private-model` before `docker build -t aiforge .`.
Keep the resulting image private because it contains the original checkpoint.
Docker Compose uses the separate `api` stage and the local read-only mount.

The Dockerfile builds the UI with Node 22, `npm ci` and `npm run build`, then installs CPU
PyTorch, torchvision and backend/requirements.txt on Python 3.12. FastAPI serves the
compiled React app and /api on the same origin. No database, training dataset or API key
is needed. Enable automatic deploys on commit and set the health check to `/ready`.
The image starts with `uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers`
from /app/backend. Render supplies PORT. The image sets MODEL_CHECKPOINT_PATH,
MODEL_CHECKPOINT_SHA256 and INFERENCE_BATCH_SIZE=1 for lower peak memory.

Free instances may cold start. Large scans and PDFs can exceed available memory or
request time. The Render stage downloads TruFor from the authors, checks the archive and checkpoint,
then exports both models to FP32 ONNX with external tensor files. Only one CPU session
runs at once. Local Compose uses PyTorch and manual TruFor installation as described above.
The graph output can differ numerically from PyTorch, especially near the U-Net threshold.

### Screening options

* The UI defaults to Fast scan (`fast=true` on /api/predict). A small gradient-boosted
  selector ranks native blocks using local brightness and color residuals. U-Net checks
  one outlined 256 px region at native resolution. TruFor uses a 160 px overview.
  This partial scan can miss edits. Uncheck Fast scan for full-page U-Net tiling and a
  larger TruFor input. The API defaults to full detail. The earlier U-Net resize mode
  remains available via `quick=true` alone. Local Fast scan needs private-model/region.npz.
* The selector was trained on 36 AIForge-Doc v2 pairs outside the historical holdout.
  On a separate exploratory sample of 24 holdout pairs, the new U-Net fast path classified
  23/24 authentic and 20/24 edited pages correctly. Previous 512 px resize results were
  22/24 and 10/24 respectively. Historical full-detail scores gave 22/24 and 23/24.
  These are small internal comparisons from local CPU inference, not a new benchmark,
  a TruFor evaluation or evidence that retraining improved the full model.
  Dataset credit: [Scam AI, AIForge-Doc v2](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2)
  (CC BY-NC-SA 4.0), via the Kaggle aiforge-doc dataset. No document images are included.
* TruFor uses the whole page at up to 320 px on Render to reduce memory use. This can
  lose fine detail. Its 0.5 display line has no validated accuracy for this dataset.
* Side-by-side sends the selected pages twice, once per model. Each gets a separate
  score, preview, heatmap and report. No scores are averaged.

[TruFor](https://github.com/grip-unina/TruFor) by Guillaro et al., CVPR 2023,
copyright GRIP-UNINA. Informational and nonprofit use only. The private image includes
the original license notices. Do not use the Render build for commercial deployments.
Use synthetic documents for smoke tests. Confirm readiness and POST a multipart file to
`/api/predict` before relying on a deployment.
