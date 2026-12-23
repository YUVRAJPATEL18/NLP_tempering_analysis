# Document screening handoff · December 23, 2026

## Where to resume

**Keep the working [Render service](https://aiforge-document-screening.onrender.com/) on Free.** The next goal is to locate suspected edited text fields accurately without losing the faster comparison mode. The new field work is experimental and has not been deployed.

| Location | Saved state |
|---|---|
| [Render dashboard](https://dashboard.render.com/web/srv-dclv24jl550s73c3fj4g) | aiforge-document-screening · Free · Docker |
| [Production branch](https://github.com/YUVRAJPATEL18/NLP_tempering_analysis/tree/render-deploy) | Last verified deployment `7994e5f`, followed by training script commit `ac99cba` with deploy skipped. Auto-deploy is enabled for this branch. |
| [Work in progress](https://github.com/YUVRAJPATEL18/NLP_tempering_analysis/tree/field-detection-wip) | Backend checkpoint `dc52084`. Continue here. No merge into production or main. |
| Private submodule | `private-model` at `2cc50a3`, containing the original U-Net and the trained region selector. Keep model files, images and credentials out of public Git. |

## Working production features

- FastAPI serves React and the API from one Docker service in Singapore. Health check is `/ready`. The container binds to `0.0.0.0` on Render's PORT.
- The Docker build verifies original weights and exports FP32 ONNX graphs. A single active CPU session limits memory. TruFor is for informational and nonprofit use only. Keep the authors' attribution and license notices.
- Side-by-side mode runs the two models sequentially with independent scores, heatmaps and reports. Scores are uncalibrated. TruFor's 0.5 line is only a display guide.
- Fast scan is on by default in the UI. A selector trained on 36 document pairs chooses one native 256 × 256 U-Net crop. TruFor sees a 160 px overview. **Edits elsewhere can be missed.** Full detail uses tiled 512 px U-Net crops and TruFor up to 320 px. The API defaults to full detail.
- On one synthetic invoice, three live fast comparisons took 10.0, 12.3 and 12.7 seconds. A browser run took 11.8 seconds. The full-detail control took 37.5 seconds. Cold starts, page count and image size affect these measurements.
- In the earlier 24-pair sample, fast U-Net correctly classified 43/48 pages, the previous resized scan 32/48 and saved full-detail predictions 45/48. One authentic source appeared twice. These internal results do not measure field localization or TruFor accuracy.

## Experimental backend saved in dc52084

1. `backend/app/fields.py` groups high-response pixels into up to three review boxes, generates PNG crops and attempts English OCR with PyMuPDF/Tesseract. OCR text is sensitive. Keep it out of logs and downloaded reports by default.
2. `inference.py` proposes boxes from U-Net tiles above the saved page threshold using an 8-bit map cutoff of 200. `trufor_adapter.py` projects localization values of at least 0.75 back onto the original image when the detection score crosses the guide. Both cutoffs are experimental.
3. `schemas.py` adds per-page `review_fields` and `reference_checked`. Fields contain rank, x, y, width, height, text, crop_base64 and optional original_text and original_base64.
4. `main.py` accepts an optional multipart `original` on `POST /api/predict`. It compares one matching page at a time, up to 8 MP, with matching dimensions. In this mode the visual differences replace model boxes, while the model score remains independent. Misalignment, rescanning and compression can cause false differences.
5. The Dockerfile downloads checksum-pinned English OCR data. The new Docker build has not been verified on Render. The frontend does not yet expose these fields.

## Evidence and known failure

The existing region selector was evaluated locally on a second sample of 40 authentic/edited pairs. It flagged 26/40 edited pages and 0/40 authentic pages. The selected crop covered an average 61.4% of changed pixels. Pixel precision and recall averaged 63.5% and 56.4% using a map cutoff of 200 and pixel differences as a proxy mask. These are exploratory baseline measurements before OCR and box filtering. They do not establish word-level accuracy.

**Fix this first.** On a synthetic invoice changed from 1250.00 to 9850.00, the comparator located the changed digits but OCR returned 125 and 985. The crop cut off the unchanged part of the amount. Expand proposals to complete word or field boundaries using neighboring text, then verify against both original and edited crops. Keep the precise change box separate from the larger OCR context. Never present an OCR guess as proof of editing.

## Remaining work in order

- Add tests for full amounts, dates, names, unchanged pages, several changed fields, low contrast, missing OCR data, non-English text, wrong dimensions and misaligned PDFs. Check bounded memory and cleanup for both uploads. Handle empty OCR with image-only review.
- Evaluate the proposed larger selector on development data only. Keep an untouched test set for final evaluation. Measure field overlap, text match, false-positive boxes per authentic page, missed edits and latency. The 96-pair training set was requested, but the larger model has not been trained or deployed.
- Add TypeScript field types, an optional trusted-original picker, labeled before/after crops, numbered boxes, zoom-to-field controls and separate model vs reference explanations. Update both single and comparison views. Keep private content out of Markdown reports. Revise the privacy note for OCR and reference uploads.
- Run backend tests and the frontend build. Check real inference and browser uploads with synthetic examples, then merge only verified work into `render-deploy`. Monitor the free service, test HTTPS, compare timings and confirm the original options still work. No paid upgrades.

## Reproduction notes

From the project root with the existing local virtual environment and access to the private GitHub submodule:

```sh
git switch field-detection-wip
git submodule update --init private-model
(cd backend && ../.venv/bin/python -m pytest -o addopts= -q)
(cd frontend && npm run build)
(cd backend && FIELD_TESSDATA=/tmp ../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000)
```

For OCR, FIELD_TESSDATA must point to the directory containing eng.traineddata. The temporary copy is /tmp/eng.traineddata, and Docker uses /opt/tessdata. The local default is PyTorch. To reproduce the ONNX path use the exported graphs and environment settings in Dockerfile.

Temporary local files may disappear. The local-only scripts /tmp/field-eval.py and /tmp/field-train.py fetch pairs from Kaggle chernioumaima/aiforge-doc. Evaluation uses Python Random(871) on sorted historical holdout pair IDs, sample size 40. Development uses Random(451) on sorted nine-digit IDs 0 through 2452 excluding holdout IDs, sample size 96. Verify every PNG before use. Scripts /tmp/check-fields.py and /tmp/measure-field.py used /tmp/field-graphs and /tmp/field-eval. /tmp/ocrcheck.py generates the invoice example. The production training script is research/scripts/train_region_selector.py. No temporary dataset or graph is required to run the existing live service.

Source credit goes to [Scam AI, AIForge-Doc v2](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2) and [Guillaro et al., TruFor](https://github.com/grip-unina/TruFor).

## Checkpoint test run

The existing backend suite passed with 106 tests and 6 warnings in 12.08 seconds. These tests predate the field feature. The synthetic OCR test exposed the truncation described above. No production deployment was attempted for this branch.
