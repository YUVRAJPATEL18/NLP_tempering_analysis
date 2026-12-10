# Phase 3 report — scientific validity and reproducibility

Date: 2026-12-10. Scope: research evaluation only. The production model, weights, threshold,
historical metrics and historical predictions were not modified.

## 0. Direct answer to the research question

**The evidence does not show that the model learned transferable forensic characteristics of
AI document manipulation.** The internal metrics are real and reproduce exactly, but they were
measured on 297 pairs taken from the AIForge-Doc v2 **TrainingSet**, not the official test
split. Three findings point to dataset-specific or shortcut behaviour:

1. The page score is saturated: 216 forged pages score exactly 1.0.
2. Four pairs have near-identical scores on both the authentic and forged page; three are
   byte-identical.
3. The evaluation partition is not independent of training.

A transferability claim needs the 613 official test pairs, source-group separation and
localization against the provided masks. Those are blocked by missing artifacts.

## 1. Artifact inventory

| Artifact | Present | Notes |
| --- | --- | --- |
| Kaggle training notebook | No | no `.ipynb` anywhere in the repo |
| `train_aiforge_unet.py` | No | referenced by README, not present |
| `unet_best.pt` | Yes | 97,921,345 bytes |
| Training/validation/holdout manifests | No | only the pair list rebuilt from `predictions.csv` |
| Dataset images and masks | No | only Kaggle paths in the CSV |
| Training logs | Partial | `history.json`, 30 epochs |
| Validation predictions | No | blocks calibration fitting |
| Holdout predictions | Yes | 594 rows, 297 pairs |
| `metrics.json`, `history.json`, `predictions.csv` | Yes | hashed, unchanged |
| Original manuscript | No | no `.tex` or manuscript `.md` |
| TruFor code and weights | Yes | git-ignored, not redistributed |

Missing training hyperparameters (optimizer, learning rate, scheduler, batch size, seeds,
augmentation, class balancing, hardware, selection rule, threshold algorithm) are **not
invented**. The report lists them as unknown.

## 2. Dataset integrity and leakage audit

**Verified from the official dataset card** (Hugging Face `Scam-AI/AIForge-Doc-v2`):

- 3,066 forged images: 2,453 train, 613 test.
- 3,066 authentic images, one pixel-aligned counterpart per forgery.
- Generator: OpenAI GPT-Image-2.
- Sources: CORD v2, WildReceipt, SROIE, XFUND. Receipts 86.4 %, forms 13.6 %, nine languages.
- Masks: DocTamper-compatible binary, `0` authentic, `255` tampered.

**Critical facts for this project:**

- All 594 prediction rows point at `AIForge-Doc-v2.0/TrainingSet/`, zero at `TestingSet`.
  The evaluation uses about 12 % of the training pairs.
- The v1 card states that v1.0.0 had train/test leakage through its `authentic/` folders and a
  few mislabelled entries, fixed in v1.0.1. Any split derived from v1 needs the corrected
  release.
- The v2 card says v2 reuses v1 forgery specifications, so a source page can appear in both
  versions. Cross-version work must group by source page.

**Not verified:** whether the four unusual pairs are duplicate files. Identical scores are
consistent with it, but file hashes are required. `research/scripts/dataset_audit.py` checks
file SHA-256, decoded-pixel SHA-256, counterpart identity, grayscale fraction, dimensions,
mode and split overlap. It was smoke-tested on a synthetic folder and **has not been run on
the real dataset** (data absent).

A pair list for the historical holdout was generated without touching any historical file:
`research/split_manifests/historical_holdout_pairs.csv`, SHA-256
`0ceaf30f2225d3255bcec5ff3f26c8ffe97522f1366843685324d74db1965844`.

## 3. Checkpoint and metrics provenance

| Item | Value |
| --- | --- |
| Checkpoint SHA-256 | `03bdfe0a08356f611869f22b548c1422f1fb6e00e2b1bb1f8b3e49df1ac5231b` |
| Architecture | `resnet34_unet_hp_v1` |
| Epoch | 26 |
| Threshold | `0.9999959170818329` |
| Crop / stride / top | 512 / 384 / 200 |
| `metrics.json` SHA-256 | `cc81ed0544cc0b6c0556a3be9670f438da6538a8df1b01afb9eede077de78f43` |
| `history.json` SHA-256 | `83e95fb21757d09eddfba239752e9f4168996f615309aa649eb5de968fd17ff1` |
| `predictions.csv` SHA-256 | `73d19b2a894ed864359f80d01172589e1142199230ea590cba977f77d09535d6` |
| Reference file SHA-256 | `904dedc0a9c551868e377af33bc6f62bbc6a507426ee5a41ccc303c64ae5ddb9` |
| Git revision | `35ecee6b4eb010f6075fe37314bc32b168dbd176` |
| Config hash (default Settings) | `2e04123e3e91cf5b...` (full value in the manifest) |

Checkpoint `val_metrics` equal `metrics.json` validation values for threshold, accuracy,
ROC-AUC and average precision. Epoch 26 exists in the 30-entry history. This shows the
artifacts agree; it does not prove the historical run produced the file. The hash was not
inserted into historical metrics.

## 4. Reproduced performance (holdout, 594 pages / 297 pairs)

Recomputed from `predictions.csv` at the saved threshold.

| Metric | Value | 95 % interval |
| --- | --- | --- |
| Accuracy | 0.9596 | 0.9428–0.9731 |
| Balanced accuracy | 0.9596 | 0.9428–0.9731 |
| Precision | 0.9596 | — |
| Recall | 0.9596 | — |
| Specificity | 0.9596 | — |
| F1 | 0.9596 | 0.9430–0.9734 |
| ROC-AUC | 0.9905 | 0.9824–0.9966 |
| Average precision | 0.9928 | 0.9876–0.9969 |
| False positive rate | 0.0404 (12/297) | — |
| False negative rate | 0.0404 (12/297) | — |
| MCC | 0.9192 | — |
| Confusion TN/FP/FN/TP | 285 / 12 / 12 / 285 | — |
| Paired ranking accuracy | 0.9865 | — |
| Pairs with both pages correct | 0.9192 (273/297) | — |

These values match the owner-reported holdout values exactly (differences are zero at the
reported precision). The intervals are **pair-level**, not source-group: group IDs are absent.
That makes them slightly too narrow.

Validation values are owner-reported only; no validation prediction file exists to recompute
them.

## 5. Score saturation, threshold and calibration

- 216 forged pages score exactly 1.0.
- 317 of 594 pages score at least 0.9999.
- Authentic median 0.04297; forged median 1.0.
- Authentic maximum 0.99999970; forged minimum 0.000294.
- Brier score 0.1439; 10-bin ECE 0.1619. These are diagnostics; the score is not a probability.
- Threshold scan (holdout): at 1.0, accuracy 0.8636, FPR 0, recall 0.7273; at 0.9995,
  accuracy 0.9461, FPR 0.0875, recall 0.9798; at 0.5, FPR 0.3098, recall 0.9933.
- 22 of 24 errors are within 3.8e-6 of the threshold. The decisions there are numerically
  unstable, not scientifically meaningful.

Calibration fitting (Platt, temperature, isotonic) is **blocked**: it must use validation data,
and no validation scores exist. Fitting on the holdout would violate the protocol and was not
done.

## 6. Localization

**Blocked.** No full-precision maps and no masks are in the repository. The evaluation script
implements pixel precision, recall, F1, IoU, Dice, pixel AP, edited-region detection rate,
highest-pixel hit, highest-tile overlap and false-localization rate on authentic pages. It was
smoke-tested on a synthetic 32×32 map and **has not been run on real data**.

## 7. Error analysis

Full table: `research/error_analysis/report.md` and `research/results/holdout_errors.csv`.

- 24 page errors: 12 FP, 12 FN.
- Two errors are far from the line: pair `000000726` at 0.000294 and pair `000001365` at
  0.148845. The other 22 are threshold-noise cases.
- Four unusual pairs have near-identical scores on both pages:
  `000000726` (both 0.000294), `000001694` (0.9999997 / 0.9999995), `000002188` (both
  0.984933), `000002304` (both 0.998911). Three are byte-identical score strings.
- Five threshold-sensitive pairs are reported with margins in the error report. Pairs
  `000001088` and `000001572` are false positives by 2.7e-07 and 3.3e-07.

The duplicate hypothesis is **not established**. File hashes are needed.

## 8. TruFor comparison

**Blocked.** TruFor runs on this machine, but there is no TruFor prediction file for the 297
pairs. The comparison script implements paired AUC, accuracy, McNemar (with a dependence
warning) and a paired bootstrap AUC difference. It was smoke-tested on synthetic CSVs and has
not been run on real pairs. Scores are never averaged.

The published TruFor numbers are for general image manipulation, not documents. The project
has not produced a document result for TruFor, so no comparative claim is made.

## 9. Ablations and robustness

No ablation or robustness experiment was executed. Plans with predefined rules are in
`research/ablation/plan.md` and `research/robustness/plan.md`. Inference-only experiments need
a probability-map cache or the page images; retraining experiments need a GPU and the missing
training script.

## 10. Literature review

Verified sources only, in `research/literature/review.md`: TruFor (CVPR 2023, pp. 20606–20615,
DOI 10.1109/CVPR52729.2023.01974), DocTamper (CVPR 2023, IEEE 10204113), AIForge-Doc
(arXiv:2602.20569 and the v1/v2 dataset cards), and “When the Forger Is the Judge”
(arXiv:2604.25213). No DOI or venue was invented.

The project reuses well-known ideas: high-pass residual input, U-Net segmentation and top-K
multiple-instance pooling. No new method is claimed.

## 11. Figures and tables (generated from verified results)

`research/figures/`: ROC, precision-recall, score distribution, near-threshold zoom, threshold
sensitivity, reliability diagram, confusion matrix. Each in SVG and 300 dpi PNG.
`research/tables/`: `holdout_metrics.csv` and `holdout_metrics.tex` (LaTeX).

No architecture diagram was generated; it would need drawing, not data. Training-history
curves are possible from `history.json` but were not included because the report already
covers the 30 epochs in text; this is a gap, not a blocked item.

## 12. Manuscript

`research/paper/manuscript.md`. No prior draft existed. Every claim is labelled verified,
owner-reported, not run or blocked. The abstract states the training-partition issue and the
saturation limit.

## 13. Computational resources

- 8 logical CPUs, 8.6 GB RAM, 14.9 GB free disk, no CUDA device.
- Measured inference: 20.25 s and about 1.77 GB peak RSS for a 2000×3000 page, 40 tiles.
- A full 297-pair localization or robustness run is feasible in hours, but needs the data.

## 14. Task status

### Completed and verified
- Artifact inventory; missing items listed.
- Checkpoint SHA-256, architecture, epoch, threshold, tiling.
- Checkpoint validation metadata equals `metrics.json`.
- Holdout metrics, intervals, MCC, FPR/FNR, paired ranking, pair-level accuracy.
- Confusion matrix, saturation, threshold scan, Brier and ECE.
- All 24 errors and the two named pair groups.
- Split manifest with SHA-256.
- Verified literature shortlist.
- Manuscript draft.
- Figures and tables from real values.
- Dataset, localization and comparison scripts implemented and smoke-tested.

### Implemented but awaiting execution
- `dataset_audit.py` on the real v2 data.
- `localization_eval.py` on full-precision maps and masks.
- `trufor_compare.py` with a TruFor prediction file.

### Plan only (not implemented)
- Inference-only ablations E–J: the procedure is defined, but no runner was written because
  the probability cache and images are absent.

### Blocked by missing artifacts
- Training notebook, training script, optimizer, schedule, seeds, augmentation, hardware.
- Validation predictions (calibration fitting).
- Dataset images and masks (dataset audit, localization, robustness, ablations).
- Official 613-pair test split (the independent evaluation).
- Original manuscript.
- TruFor predictions on the pairs.

### Blocked by computational resources
- Retraining ablations A, B, D (and a multi-seed study): no CUDA device.

### Recommended future research
- Evaluate on the official test split with source-group separation.
- Hash-check every pair; remove duplicates and rerun.
- Fit calibration on validation, report the calibration curve on test.
- Localization metrics against the masks, with the mask semantics stated.
- Cross-generator v1/v2 evaluation with source-page grouping.
- Robustness suite (JPEG, blur, DPI, grayscale, scan).
- TruFor paired comparison on identical pairs.
- If hyperparameters are recovered, publish them and a training notebook.

## 15. Final checks run in this phase

- `research/scripts/analyze_holdout.py`: ran, wrote results and errors.
- `research/scripts/make_figures.py`: ran, wrote 7 figures in 2 formats and 2 tables.
- `research/scripts/provenance.py`: ran, wrote the manifest.
- `dataset_audit.py`, `localization_eval.py`, `trufor_compare.py`: compiled and smoke-tested
  on synthetic inputs only.
- Application suite and frontend build: see the final message; the app was not changed in
  Phase 3.

Nothing was pushed to GitHub.
