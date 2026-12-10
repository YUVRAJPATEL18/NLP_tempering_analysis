# Benchmark artifacts

Put `metrics.json`, `predictions.csv` and `history.json` from the **same training run as the
served checkpoint** in this directory. Nothing here is hard-coded in the app. Add these files
to `.gitignore` if your policy keeps run artifacts out of Git.

```text
artifacts/benchmarks/metrics.json
artifacts/benchmarks/predictions.csv
artifacts/benchmarks/history.json
```

## metrics.json

The API reads this file at request time. To show numbers on the *Model and performance* page
they should be tied to the served checkpoint:

```json
{
  "checkpoint_filename": "unet_best.pt",
  "checkpoint_sha256": "<sha256 of the checkpoint file>",
  "dataset": {
    "name": "AIForge-Doc v2",
    "license": "<licence or attribution text from the dataset card>",
    "source": "<dataset URL>",
    "notes": "<optional notes>"
  },
  "validation": {
    "n_pages": 590,
    "threshold": 0.999,
    "accuracy": 0.0,
    "roc_auc": 0.0
  },
  "holdout": {
    "n_pages": 594,
    "threshold": 0.999,
    "accuracy": 0.0,
    "roc_auc": 0.0
  }
}
```

Any numeric key/value pairs are shown as a table, so the training run's own names are kept.
`splits: { "validation": {...}, "holdout": {...} }` is also accepted.

### Provenance rules

| `checkpoint_sha256` in the file | What the page shows |
| --- | --- |
| matches the served checkpoint | Numbers, marked as verified. |
| does not match | No numbers. A "metrics withheld" notice instead. |
| absent | Numbers with an "unverified provenance" warning. |

The bundle supplied with this project has no `checkpoint_sha256`, so the page shows the
**unverified provenance** warning. To tie the numbers to the file, add the checksum of the
served checkpoint, which `GET /model-info` reports as `checkpoint_sha256`.

### What the splits are

`validation` and `holdout` are **grouped page splits of the AIForge-Doc v2 TrainingSet**.
They are internal estimates. They are not an untouched external test set, and earlier
exploratory runs inspected the official test partition. Do not relabel them.

## predictions.csv

Used only as a provenance fingerprint: the page shows whether the file is present, its size
and its SHA-256. The app does not recompute metrics from it.

## history.json

Shown as a presence fingerprint only. Per-epoch rows are not plotted.
