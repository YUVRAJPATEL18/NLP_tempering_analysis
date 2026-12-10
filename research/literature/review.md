# Literature review (verified sources only)

This review lists only sources whose metadata was checked against a primary page during this
phase. It is not a systematic review. No claim below is a state-of-the-art claim for this
project.

## Document tampering

**DocTamper.** Qu, Chen, et al., “Towards Robust Tampered Text Detection in Document Image:
New Dataset and New Method”, CVPR 2023, IEEE Xplore 10204113. The paper introduces DocTamper,
reported as 170,000 document images, and a detector trained with curriculum learning. The
mask format is binary and is the format that AIForge-Doc uses as its compatibility target.
Relevance: the closest document-specific benchmark and a fair external baseline if its
code and data can be obtained.

## General image forgery localization

**TruFor.** Guillaro, Cozzolino, Sud, Dufour, Verdoliva, “TruFor: Leveraging All-Round Clues
for Trustworthy Image Forgery Detection and Localization”, CVPR 2023, pp. 20606–20615,
DOI 10.1109/CVPR52729.2023.01974, arXiv 2212.10957. The method fuses RGB with a learned
noise-sensitive fingerprint and outputs a detection score plus a localization map and
confidence map. Relevance: it is the independent baseline used in this project. It was
trained for general manipulation, not for documents, so a lower document score is expected
and is not evidence that the U-Net is better.

## Datasets

**AIForge-Doc v1.** Dataset card: 3,970 forged images (train 3,189, test 781), one authentic
image per forgery, Gemini 2.5 Flash Image and Ideogram v2 Edit, sources WildReceipt, CORD v2,
SROIE and XFUND, masks as filled rectangles, licence CC BY-NC-SA 4.0. The card states that
v1.0.0 had train/test leakage through its `authentic/` folders and a few mislabelled entries,
fixed in v1.0.1. Relevance: the leakage warning is directly relevant to any split made from
that release.

**AIForge-Doc v2.** Dataset card: 3,066 forged images (train 2,453, test 613), one pixel-aligned
authentic image per forgery, OpenAI GPT-Image-2, same four source corpora, nine languages,
86.4 % receipts and 13.6 % forms, DocTamper-compatible binary masks (`0` authentic,
`255` tampered). Paper: arXiv 2602.20569. Relevance: the project checkpoint was trained on
this benchmark. The card identifies 613 test forgeries; the project holdout uses 297 pairs
from the TrainingSet instead.

## Methods reused by this project

- High-pass residual input: a standard forensic trick, not a new contribution here.
- U-Net segmentation with a ResNet encoder: standard.
- Top-K pooling over pixel probabilities: a multiple-instance-style aggregation that is
  well known in weakly supervised localization. This project uses it but did not invent it.
- Threshold on a page score: a design choice, not a calibrated probability.

## Gaps this project could address, if the experiments run

1. A document-specific paired benchmark with exact-source separation and no template leakage.
2. A localization evaluation against the v2 masks, which the project has not done.
3. A same-checkpoint comparison of high-pass RGB against plain RGB (ablation B/C).
4. Calibration of a saturated page score, reported with Brier and ECE.

None of these is claimed as completed.
