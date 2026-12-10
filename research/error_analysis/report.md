# Error analysis — historical holdout

Source: `artifacts/benchmarks/predictions.csv`, recomputed in
`research/results/holdout_errors.csv`. No page image or mask was available, so every
explanation below is a hypothesis, not an established cause.

## Summary

- 594 pages, 297 pairs.
- 24 page errors: 12 false positives (authentic flagged) and 12 false negatives.
- Pair-level: 273 of 297 pairs have both pages correct (0.9192). Paired ranking accuracy is
  0.9865: in 293 pairs the forged page scores higher than its authentic counterpart.
- 22 of the 24 errors are within 3.8e-6 of the threshold. The decision is effectively a
  coin toss for those pages. Only two errors are far from the line: pair `000000726`
  (both pages 0.000294) and pair `000001365` (forged 0.148845).

## Errors near the threshold

| Pair | Page | Score | Margin | Outcome |
| --- | --- | --- | --- | --- |
| 000000256 | forged | 0.99999597 | -2.98e-08 | FN |
| 000000363 | forged | 0.99999415 | -1.82e-06 | FN |
| 000001031 | authentic | 0.99999863 | +2.71e-06 | FP |
| 000001088 | authentic | 0.99999618 | +2.68e-07 | FP |
| 000001572 | authentic | 0.99999624 | +3.28e-07 | FP |
| 000001593 | authentic | 0.99999827 | +2.35e-06 | FP |
| 000001632 | authentic | 0.99999892 | +3.01e-06 | FP |
| 000001775 | authentic | 0.99999738 | +1.46e-06 | FP |
| 000001841 | authentic | 0.99999786 | +1.94e-06 | FP |
| 000002278 | authentic | 0.99999838 | +2.47e-06 | FP |
| 000002307 | authentic | 0.99999801 | +1.94e-06 | FP |
| 000002436 | authentic | 0.99999827 | +2.35e-06 | FP |

The remaining errors are listed in `research/results/holdout_errors.csv`. The full table is
not repeated here.

## The four unusual pairs

These pairs have almost the same score on both pages. Three are byte-identical in the CSV.

| Pair | Authentic | Forged | Margin from threshold | Comment |
| --- | --- | --- | --- | --- |
| 000000726 | 0.00029403346707113087 | 0.00029403346707113087 | -1.0 | identical score strings; both below |
| 000001694 | 0.9999997019767761 | 0.9999995231628418 | +3.8e-06 | both at the saturation ceiling |
| 000002188 | 0.984932541847229 | 0.984932541847229 | -0.0151 | identical score strings; both below |
| 000002304 | 0.9989113211631775 | 0.9989113211631775 | -0.0011 | identical score strings; both below |

**Hypothesis, not a finding:** identical or near-identical outputs for a paired authentic and
forged page are what you expect when the two files are the same image, or when the forged
counterpart differs only inside a region the model ignores. The dataset card for v1 warns
about leakage through `authentic/` folders, so this must be checked with file hashes on the
actual v2 images. `research/scripts/dataset_audit.py` performs that check
(`identical_authentic_forged_pairs`). It has not been run because the images are absent.

If the pairs are duplicates, they are label noise, not model errors. They must be removed
from any corrected evaluation, and the effect on the metrics must be reported separately.

## The five threshold-sensitive pairs

| Pair | Authentic | Forged | Result |
| --- | --- | --- | --- |
| 000000175 | 0.007422 | 0.999997 | correct |
| 000000256 | 0.000397 | 0.99999597 | FN by 2.98e-08 |
| 000001088 | 0.99999618 | 1.0 | FP for authentic |
| 000001572 | 0.99999624 | 1.0 | FP for authentic |
| 000002358 | 0.514054 | 0.999997 | correct |

The authentic pages in `000001088` and `000001572` sit 2.7e-07 and 3.3e-07 above the
threshold. A float32 change of one ulp can flip them. These decisions are not scientifically
stable. A calibrated operating point, or a threshold with an explicit tolerance band, is
needed before any per-page claim is made.

## What cannot be concluded

- The cause of the false positives cannot be attributed to compression, resolution or
  template without the images.
- The four unusual pairs cannot be called duplicates without file hashes.
- The 24 errors cannot be split into "model limitation" and "label error" without a manual
  review of the pages.
