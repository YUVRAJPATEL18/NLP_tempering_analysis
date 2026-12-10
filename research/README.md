# Research workspace — AIForge document tampering screening

This workspace holds Phase 3 evidence. It does not change the production app, the model,
the threshold, the historical metrics or the historical predictions.

## Status labels used everywhere

- **Verified** — computed here from a file that exists.
- **Implemented, not run** — script is ready; the input data is absent.
- **Blocked** — input artifact or hardware is missing.
- **Plan only** — experiment design, not executed.

## What is verified

| Item | Source | Result |
| --- | --- | --- |
| Checkpoint SHA-256 | `artifacts/models/unet_best.pt` | `03bdfe0a...5231b` |
| Checkpoint epoch | checkpoint payload | 26 |
| Checkpoint threshold | checkpoint payload | `0.9999959170818329` |
| Checkpoint validation metrics | checkpoint vs `metrics.json` | threshold, accuracy, AUC, AP equal |
| Holdout metrics | recomputed from `predictions.csv` | accuracy 0.9596, AUC 0.9905, AP 0.9928 |
| Error count | recomputed | 24 errors (12 FP, 12 FN) |
| Score saturation | recomputed | 216 forged pages score exactly 1.0 |

## Layout

```
research/
  scripts/            analysis, figures, audit, localization, comparison
  results/            holdout_metrics.json, holdout_errors.csv
  figures/            SVG and 300 dpi PNG
  tables/             CSV and LaTeX
  split_manifests/    pair list for the historical holdout, with SHA-256
  reproducibility/    manifest.json, requirements
  dataset_audit/      output directory (empty until data is mounted)
  localization/       output directory
  evaluation/         output directory
  ablation/           plan
  robustness/         plan
  error_analysis/     report
  literature/         verified review
  paper/              revised manuscript draft
```

## Commands

```bash
# recompute holdout metrics, CIs, errors
python research/scripts/analyze_holdout.py

# figures and tables
python research/scripts/make_figures.py

# checkpoint and artifact hashes
python research/scripts/provenance.py

# dataset audit (needs the dataset)
python research/scripts/dataset_audit.py --root /data/AIForge-Doc-v2.0 --out research/dataset_audit/run1

# localization (needs full-precision maps and masks)
python research/scripts/localization_eval.py --manifest maps/manifest.csv --threshold 0.5 --out research/localization/run1

# paired model comparison (needs two prediction files on the same pairs)
python research/scripts/trufor_compare.py --unet unet.csv --trufor trufor.csv \
  --unet-threshold 0.9999959170818329 --trufor-threshold 0.5 --out research/evaluation/compare1
```

## Evidence limits

- The 594-page holdout comes from the **TrainingSet**, not the official TestingSet. It has
  297 of the 2,453 training pairs.
- No validation prediction file exists, so calibration and threshold fitting on validation
  cannot be done.
- No images, masks, training notebook or training script are in the repository.
- All bootstrap intervals are pair-level. Source-group IDs are absent, so a source-group
  bootstrap cannot be claimed.
