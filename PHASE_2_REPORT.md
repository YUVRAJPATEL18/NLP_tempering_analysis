# Phase 2 report — numerical parity, security, limits

Date: 2026-12-10
Scope: Phase 2 only. No retraining, no weight change, no threshold change, no edit to
`metrics.json`, `history.json` or `predictions.csv`.

## 1. File-by-file changes

| File | Change |
| --- | --- |
| `backend/app/preprocess.py` | Added `top_pixel_mean_tensor`: float32 `torch.topk(...).values.mean()`, the reference operation. Added `iter_tiles`, which yields one padded tile at a time. Kept the NumPy float64 helper for tests only. |
| `backend/app/checkpoint.py` | `Predictor` now scores on the model tensor in float32 and no longer converts the whole map to NumPy before aggregation. Tiles are scored batch by batch from a generator. Added NaN/Inf checks for every floating parameter and buffer. `epoch` must be a number and `val_metrics` a dict. A legacy `model_state_dict` archive is rejected with an explicit message. Loading remains `weights_only=True` with no fallback and `strict=True`. |
| `backend/app/inference.py` | Passes a lazy tile generator to `Predictor.score_tiles`, so all tile images are not held at once. Heatmap and score semantics are unchanged. |
| `backend/app/documents.py` | If PDF rendering fails partway through a page list, already-rendered page images are closed before the error is raised. |
| `backend/app/trufor_adapter.py` | `torch.load` now uses `weights_only=True` by default. The official `.pth.tar` is a legacy pickle; it loads only when `TRUFOR_ALLOW_LEGACY_LOAD=1` **and** the SHA-256 is pinned and matches. Missing `state_dict` or a missing detection score returns a structured error/`score_unavailable`, never zero. All paths are absolute; no `os.chdir`. |
| `backend/app/config.py` | Range checks on limits (`Field`). New `max_concurrent_inference`, `max_request_pixels`, `trufor_allow_legacy_load`. Relative paths still resolve against `PROJECT_ROOT`. |
| `backend/app/main.py` | Passes the pinned checkpoint digest. Bounded inference with an `asyncio.Semaphore`. Total request pixel budget (`413`). `Cache-Control: no-store` and `Pragma: no-cache` on `/inspect` and `/predict`. Upload size checked from `UploadFile.size` before reading. Timeouts on both inspection and screening. A timed-out worker keeps ownership of its page images, so it cannot use an image that the request already closed. `/health` reports the new limits. |
| `scripts/check_parity.py` | Checks architecture, crop, stride, top_pixels, threshold, absolute difference and the final classification decision. A decision mismatch fails even when the difference is below `1e-6`. Optional per-tile comparison when the reference exposes tile scores. |
| `Dockerfile` | Health check targets `/ready` (from Phase 1), so an unready model fails the check. |
| `docker-compose.yml` | Added `MAX_PAGE_PIXELS`, `MAX_REQUEST_PIXELS`, `MAX_CONCURRENT_INFERENCE`. |
| `.env.example` | Removed the invalid `[TEMPLATE]` lines. Added `MODEL_CHECKPOINT_SHA256`, `TRUFOR_WEIGHTS_SHA256`, `TRUFOR_ALLOW_LEGACY_LOAD`, `MAX_REQUEST_PIXELS`, `MAX_CONCURRENT_INFERENCE`. |
| `README.md` | Test count 104. Privacy wording matches temporary buffering. Parity section describes decision-level checks. Checkpoint security and TruFor legacy-load notes added. |
| `backend/tests/helpers.py` | `FakePredictor.score_tiles` accepts a generator. |
| `backend/tests/test_parity_boundary.py` | New: documented boundary case, above/equal/below threshold, float32 vs float64. |
| `backend/tests/test_phase2_fixes.py` | New: no-store header, pixel budget, config range, NaN buffer, legacy layout, bad `epoch`, bad `val_metrics`, TruFor opt-in default. |

## 2. Root causes and solutions

### Numerical parity
Root cause: the production path computed the top-200 mean in NumPy float64, while the
reference uses PyTorch float32 `topk().values.mean()`. On a saturated map the two means differ
by about 9e-8. That is enough to cross a threshold that sits at 0.9999959170818329.

Solution: the model output stays a float32 tensor. The score is
`torch.topk(flat, 200).values.mean()`, then one `.item()`. Only the uint8 heatmap map goes to
NumPy. Crop, stride, top_pixels, architecture, weights and threshold are unchanged.

### Security
Root cause: unrestricted `torch.load` could run arbitrary pickle code, including the TruFor
archive path.
Solution: strict `weights_only=True` for the U-Net with no fallback; digest pin before
deserialization; NaN/Inf checks; explicit legacy messages. TruFor needs an explicit opt-in with
a pinned digest because its official archive is not a safe tensor file.

### Limits and concurrency
Root cause: no total pixel budget, no bound on simultaneous inference, no no-store header, and
the size limit was applied only while reading chunks.
Solution: `MAX_REQUEST_PIXELS`, `asyncio.Semaphore(MAX_CONCURRENT_INFERENCE)`, early size check,
no-store headers.

## 3. Before and after

### Aggregation micro-benchmark (512 x 512 float32 map, k=200, 200 runs, CPU)

| Path | Time per tile |
| --- | --- |
| NumPy float64 `argpartition` mean (old) | 2.066 ms |
| PyTorch float32 `topk().values.mean()` (new) | 1.206 ms |

Difference in value on random data: below `1e-6`.

### Documented boundary case

`512x512` logit map, 150 logits at 12.42, 50 at 12.4, the rest at -10, threshold
`0.9999959170818329`.

| Value | Result |
| --- | --- |
| Reference float32 score | `0.9999958276748657` → below threshold |
| Old NumPy float64 score | `0.9999959170818329` → equal to threshold → above |
| New production score | `0.9999958276748657` → below threshold |

This is the only decision change demonstrated. It removes a false positive caused by the
precision mismatch.

### Parity script, real checkpoint, synthetic image

`scripts/check_parity.py --checkpoint artifacts/models/unet_best.pt --image /tmp/parity_synthetic.png`

```
architecture      resnet34_unet_hp_v1
threshold         0.9999959170818329
crop/stride/top   512/384/200
reference score   0.0003679775
app score         0.0003679775
absolute diff     0.000e+00
tiles             6
reference decision False
app decision       False
per-tile scores   not exposed by the reference; skipped
PARITY OK
```

This is code parity on a synthetic page. It is **not** a claim about real pages.

### End-to-end latency (new code, CPU)

`2000x3000` image, 40 tiles: 20.25 s, peak RSS about 1.77 GB (includes the PyTorch runtime).
No before measurement of the full path was taken in this phase, so no end-to-end speedup is
claimed.

## 4. Classification decision differences

- The boundary case above: old path "above", new path "below". The new path matches the
  reference.
- No other decision change was observed. Historical metrics and prediction files were not
  recomputed.

## 5. Test results

Command: `cd backend && ../.venv/bin/python -m pytest -p no:warnings`

```
104 passed in 10.87s
```

Frontend: `cd frontend && npm run build` → `tsc -b` and `vite build` passed.

Dependency versions used:

- Python 3.13 virtual environment
- `torch 2.15.0`, `torchvision 0.29.2`, `numpy 2.5.5`
- `pydantic 2.14.4`, `fastapi 0.166.0`, `pymupdf 2.2`, `pillow 13.0.0`
- Node `v26.13.1`, npm `11.20.0`

Passed: all 104 backend tests; frontend build; parity script on the synthetic page.
Blocked: Docker image build/run; real-image parity; holdout evaluation.
Failed: none.

## 6. Remaining limitations

- **Real-image parity is not measured.** The holdout pairs `000000175`, `000000256`,
  `000001088`, `000001572`, `000002358` are not in the repository. `predictions.csv` records
  Kaggle paths only.
- **Per-tile parity is skipped.** The reference module exposes only `score_page`, not tile
  scores.
- **Multipart spooling is not removed.** Starlette can still buffer a large upload in a
  temporary file during parsing. The wording now says so. Early size rejection reduces exposure
  but does not guarantee memory-only processing.
- **PDF pages are still rendered together.** Sequential render-and-analyze per page was not
  implemented; it needs a change to the warning and page-selection flow.
- **Heatmaps are still collected per page.** Tiles are now streamed, but uint8 maps are kept for
  the combined heatmap.
- **TruFor is unavailable by default.** Restricted loading rejects the official legacy archive.
  Set `TRUFOR_WEIGHTS_SHA256` and `TRUFOR_ALLOW_LEGACY_LOAD=1` to use it.
- **The genuine-certificate false positive** remains a model/calibration issue. This phase did
  not retrain or tune the threshold.
- **TruFor accuracy and its 0.5 display line** are still not evaluated.
- **Docker was not built or run** in this environment.

## 7. Missing artifacts

- Holdout page images for the five sensitive pair IDs.
- A Docker daemon for a deployment test.
- A safe (tensor-only) TruFor checkpoint. The official file is a legacy pickle.
