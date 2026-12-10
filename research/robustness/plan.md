# Robustness and generalization plan

No robustness experiment was executed. The dataset images are absent.

## Transformations

Apply each transform to **both** pages of a pair, with the same parameters, so the pair stays
matched. Keep source groups inside one split.

1. Grayscale conversion, replicated to three channels.
2. JPEG recompression at quality 95, 85, 70, 50.
3. Gaussian blur, sigma 0.5, 1.0, 1.5.
4. Resize to 50 %, 75 %, 125 % and back to the original size.
5. PDF rasterization at 100, 150, 200, 300 DPI (render a PDF wrapper around the page).
6. Screenshot-style transform: downscale, mild sharpening, border crop.
7. Gaussian noise, sigma 1, 3, 5 (8-bit scale).
8. Simulated scan: slight rotation, contrast change, JPEG.
9. Printed-and-photographed pages, only if authorized captures exist.

## Metrics

For each condition: accuracy, ROC-AUC, average precision, FPR at the saved threshold, and
the paired ranking accuracy. Report the absolute change from the clean baseline with a
pair-level bootstrap interval.

## Cross-generator

AIForge-Doc v1 uses Gemini 2.5 Flash Image and Ideogram v2 Edit. v2 uses GPT-Image-2. The v2
card states that v2 reuses the v1 forgery specifications, so the same source page can appear
in both versions. Any v1/v2 comparison must group by source page and keep a group in one
split. Without the source-page metadata this comparison cannot be run.

## Out-of-distribution genuine pages

Genuine certificates and invoices were used in Phase 1 only as a smoke test, not as a
measured set. A claim about identity cards, passports or general forgery detection is out of
scope and must not be made.

## Execution

The transforms fit in the existing app pipeline. A runner is not included because it would
need the images and the checkpoint together; the intended output is one CSV per condition
under `research/robustness/`. Measured cost: about 20 s for a 2000x3000 page with 40 tiles on
this 8-core CPU, and about 2 s for a small 700x900 page with 6 tiles. A 297-pair, 9-condition
run is therefore on the order of several hours. No such run was started.
