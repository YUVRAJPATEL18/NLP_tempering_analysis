# Ablation plan

No ablation was executed. This file defines the experiments so they can be run without
changing the protocol after seeing results.

## Inference-only experiments (no retraining)

These need either the page images or a cached probability map for every tile.

| ID | Change | Procedure | Status |
| --- | --- | --- | --- |
| H | top-K | Reuse the same pixel maps; recompute the tile score for K = 1, 50, 100, 200, 500, 1000 and global mean. | plan_only |
| I | page aggregation | Reuse tile scores; compare max, mean of all tiles, mean of the top 3 tiles, log-sum-exp. | plan_only |
| E | overlap | Re-infer with stride 256 (overlap) and 512 (no overlap). Compare page score and localization. | plan_only |
| F | stride | Re-infer with 256, 384, 448, 512. | plan_only |
| G | crop | Re-infer at 256, 384, 512, 640. The model accepts any size divisible by 32 in this pipeline, but only 512 was trained. Expect a drop. | plan_only |
| J | grayscale | Convert both pages of a pair to gray, replicate to 3 channels, re-infer. | plan_only |

The served model and threshold stay fixed. Report the historical operating point as the
baseline. Do not select a new K or aggregation on the holdout.

### Cache format

One `.npz` per page: `tile_scores` (float32, one per tile), `tile_probabilities` (uint8 maps
or float16 if space allows), `tiles` (x, y, w, h), `width`, `height`. With 297 pairs and
about 20 tiles per page, a float16 cache is roughly a few gigabytes. Check disk before
starting. Available disk at planning time: 14.9 GB.

## Retraining experiments (blocked)

These need the training script, the training split, the optimizer state and a GPU. None is
available locally; the machine has no CUDA device.

| ID | Change | Controls |
| --- | --- | --- |
| A | standard U-Net baseline | same split, seed, epochs, augmentation |
| B | RGB only | remove the three residual channels; same stem width |
| C | RGB + residual | the served design |
| D | residual scale 1, 5, 10, 20 | same data and schedule |

Protocol for each: three seeds if compute allows, select the epoch and threshold on the
validation split only, then report on the untouched evaluation split. Keep the historical
metrics untouched. A Kaggle notebook is the intended runner; it is not written yet because
the training script is missing.

## Predefined decision rule

For inference-only experiments, report all values, not only the best. A change is called an
improvement only if the paired bootstrap difference in AUC has a 95 % interval that excludes
zero on the validation split, and the same direction appears on the evaluation split. No
such claim is made now.
