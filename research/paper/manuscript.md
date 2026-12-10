# Screening document pages for AI-inpainted edits with a high-pass ResNet-34 U-Net

**Status:** revised draft assembled from the repository evidence. No earlier manuscript draft
was found in the repository (no `.tex` or manuscript `.md`), so this is a new draft, not an
edit of an existing text. Statements are labelled **[verified]**, **[owner-reported]**,
**[not run]** or **[blocked]**.

## Abstract

We study a ResNet-34 U-Net that scores document pages for local edits made with AI inpainting
tools. The model takes RGB plus three high-pass residual channels, scores 512 px tiles, and
uses the mean of the top 200 pixel probabilities per tile and the maximum tile score per page.
On 297 held-out pairs from the AIForge-Doc v2 training partition, the checkpoint reaches
accuracy 0.960 (95 % pair-bootstrap interval 0.943–0.973), ROC-AUC 0.991 (0.982–0.997) and
average precision 0.993 (0.988–0.997) at its saved threshold **[verified]**. These numbers
reproduce the owner-reported metrics exactly. They do **not** establish generalization: the
evaluation uses the training partition, the official 613-pair test split was not used, no
localization ground truth was evaluated, and score saturation is extreme. We report the
limitations and a predefined experiment plan rather than a generalization claim.

## 1. Introduction

AI inpainting can replace a single field on a receipt in seconds. A useful screening tool must
(a) rank pages, (b) point to a region, and (c) state its limits. This project implements such a
tool. The scientific question is whether the model learned transferable forensic traces or
dataset-specific artifacts.

## 2. Problem formulation

Given a page image \(I\), the model outputs a pixel probability map \(P\) and a page score
\(s\). A tile score is the mean of the top \(k\) values of \(P\) inside the tile. The page
score is the maximum tile score. A page is flagged when \(s \ge \tau\). \(\tau\) is the saved
checkpoint value, not a calibrated probability.

## 3. Method

- Encoder: ResNet-34, first convolution changed to six input channels (RGB + residual).
- Residual: \(x - \text{avgpool}_{3\times3}(x)\), scaled by 10.
- Decoder: four upsampling blocks with skip connections, 1x1 head, bilinear output at input
  size.
- Tiling: 512 px crop, stride 384, white padding at the page edge.
- Aggregation: float32 `topk(k).mean()` per tile, then maximum over tiles.

This is a standard U-Net with a standard high-pass input. The project does not claim either as
new.

## 4. Data

AIForge-Doc v2: 3,066 forged images (2,453 train, 613 test), one pixel-aligned authentic image
per forgery, GPT-Image-2, sources CORD v2, WildReceipt, SROIE and XFUND, nine languages,
DocTamper-compatible binary masks **[verified from the dataset card]**. Licence: non-commercial
(CC BY-NC-SA 4.0 family); confirm the current card before redistribution.

The project holdout is 297 pairs (594 pages) taken from the **TrainingSet**, not the official
TestingSet **[verified from the CSV paths]**. This is about 12 % of the training pairs. It is
not an independent test set in the sense used by the benchmark authors.

## 5. Training provenance

**[owner-reported / partially verified]** Checkpoint epoch 26, threshold
`0.9999959170818329`, crop/stride/top 512/384/200, SHA-256 `03bdfe0a...5231b`. The
checkpoint's saved validation metrics equal `metrics.json` exactly (threshold, accuracy, AUC,
AP). The best epoch appears in the 30-entry history file.

**Missing:** training notebook, training script, optimizer, learning rate, scheduler, batch
size, seeds, augmentation, class balancing, hardware, checkpoint selection rule and threshold
algorithm. These are not invented here.

## 6. Experiments and results

### 6.1 Internal evaluation **[verified recomputation]**

| Metric | Validation (owner) | Holdout (recomputed) |
| --- | --- | --- |
| Pages | 590 | 594 |
| Accuracy | 0.9627 | 0.9596 (0.9428–0.9731) |
| ROC-AUC | 0.9884 | 0.9905 (0.9824–0.9966) |
| Average precision | 0.9876 | 0.9928 (0.9876–0.9969) |
| F1 | — | 0.9596 |
| MCC | — | 0.9192 |
| Confusion (TN/FP/FN/TP) | 282/13/9/286 | 285/12/12/285 |

Paired ranking accuracy is 0.9865. Both pages are correct in 273 of 297 pairs (0.9192).
Intervals are pair-level bootstrap, 2,000 resamples, seed 20261210, because source-group IDs
are absent.

### 6.2 Saturation and calibration **[verified]**

216 forged pages score exactly 1.0; 317 of 594 pages score at least 0.9999. Authentic median
is 0.043, forged median is 1.0. Brier score is 0.144 and 10-bin ECE is 0.162. The score is
not a probability; these values are diagnostics only. Calibration fitting on validation is
**[blocked]** because no validation prediction file exists.

### 6.3 Localization **[blocked]**

No full-precision maps or masks are in the repository. `research/scripts/localization_eval.py`
implements pixel precision, recall, F1, IoU, Dice, pixel AP, region detection, top-pixel hit
and false-localization rate. It has not been run.

### 6.4 TruFor baseline **[blocked]**

TruFor is installed. It has not been run on the 297 pairs, so no comparative AUC, AP or
latency table exists. The published TruFor results are for general image manipulation, not
documents; they are not a document benchmark result.

### 6.5 Ablations and robustness **[not run]**

Plans are in `research/ablation/plan.md` and `research/robustness/plan.md`. No ablation or
robustness number is reported.

## 7. Error analysis **[verified scores, hypotheses for causes]**

24 page errors: 12 false positives and 12 false negatives. 22 are within 3.8e-6 of the
threshold. Four pairs have almost identical scores on both pages; three have byte-identical
score strings (`000000726`, `000002188`, `000002304`). This is consistent with duplicate or
near-duplicate counterparts, but file hashes are needed before calling it label noise.

## 8. Discussion

The high internal AUC is not evidence of transferable forensic learning. Three observations
weaken that interpretation:

1. The evaluation is drawn from the training partition.
2. The score is saturated: 216 forged pages sit at exactly 1.0, so ranking is driven by a
   small number of hard pages.
3. Four pairs produce near-identical scores in both classes, which suggests pair-level
   integrity problems or a shortcut that ignores the edited region.

A convincing generalization claim needs the 613 official test pairs, a source-group split,
localization against masks, and at least one cross-generator condition.

## 9. Limitations

- Not an authenticity verifier, not an issuer check, not fraud determination.
- No calibrated probability.
- No external test set, no cross-generator result, no printed or photographed pages.
- Localization unevaluated.
- Training hyperparameters undocumented.
- The genuine-certificate false positive from Phase 1 remains unexplained at the model level.

## 10. Ethical considerations

Documents can contain personal and financial data. The app processes pages locally and keeps
no copy. Research figures use scores and pair IDs only; no page image is published here. The
dataset and TruFor licences restrict use to non-commercial research.

## 11. Conclusion

The system reproduces its internal metrics and is a usable screening prototype. It has not
been shown to learn transferable document-forgery characteristics. The next valid step is an
evaluation on the official test split with source-group separation, plus localization against
the provided masks.

## References (verified)

1. F. Guillaro, D. Cozzolino, A. Sud, N. Dufour, L. Verdoliva. TruFor: Leveraging All-Round
   Clues for Trustworthy Image Forgery Detection and Localization. CVPR 2023, pp. 20606–20615.
   DOI 10.1109/CVPR52729.2023.01974. arXiv:2212.10957.
2. Qu et al. Towards Robust Tampered Text Detection in Document Image: New Dataset and New
   Method. CVPR 2023. IEEE Xplore 10204113. (DocTamper.)
3. AIForge-Doc: A Benchmark for Detecting AI-Forged Tampering in Financial and Form Documents.
   arXiv:2602.20569. Dataset cards: AIForge-Doc v1 and v2 (Scam-AI).
4. When the Forger Is the Judge: GPT-Image-2 Cannot Recognize Its Own Faked Documents.
   arXiv:2604.25213.

Only these four sources were checked against a primary page in this phase. A full systematic
review is future work.
