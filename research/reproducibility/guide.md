# Reproducibility guide

## Environment

- Python 3.13 virtual environment at `.venv` (project root).
- CPU only. No CUDA device. 8 logical CPUs, 8.6 GB RAM, 14.9 GB free disk at run time.
- Install: `.venv/bin/pip install -r research/reproducibility/requirements.txt`.

Measured versions: matplotlib 3.11.2, numpy 2.5.5, Pillow 13.0.0, torch 2.15.0,
torchvision 0.29.2, pymupdf 2.2, pydantic 2.14.4, fastapi 0.166.0.

## Seeds

- Bootstrap: `20261210`, 2,000 resamples, pair-level.
- No model training was run in this phase, so no training seed applies.

## Fixed hashes

| Artifact | SHA-256 |
| --- | --- |
| `artifacts/models/unet_best.pt` | `03bdfe0a08356f611869f22b548c1422f1fb6e00e2b1bb1f8b3e49df1ac5231b` |
| `artifacts/benchmarks/metrics.json` | `cc81ed0544cc0b6c0556a3be9670f438da6538a8df1b01afb9eede077de78f43` |
| `artifacts/benchmarks/history.json` | `83e95fb21757d09eddfba239752e9f4168996f615309aa649eb5de968fd17ff1` |
| `artifacts/benchmarks/predictions.csv` | `73d19b2a894ed864359f80d01172589e1142199230ea590cba977f77d09535d6` |
| `aiforge_unet_inference_reference.py` | `904dedc0a9c551868e377af33bc6f62bbc6a507426ee5a41ccc303c64ae5ddb9` |
| Holdout pair manifest | see `research/split_manifests/historical_holdout_pairs.sha256` |

Config hash of the default `Settings`: see `research/reproducibility/manifest.json`.

## Steps

```bash
# 1. recompute metrics, intervals and errors
.venv/bin/python research/scripts/analyze_holdout.py

# 2. figures and tables
.venv/bin/python research/scripts/make_figures.py

# 3. provenance manifest
.venv/bin/python research/scripts/provenance.py

# 4. application checks (unchanged by Phase 3)
cd backend && ../.venv/bin/python -m pytest -p no:warnings
cd frontend && npm run build
```

## Determinism

- The analysis scripts are deterministic except for the bootstrap, which is seeded.
- Figures depend on the matplotlib version; regenerate rather than copy.
- The app tests are deterministic with the fake predictor.

## What cannot be reproduced here

- Training: the notebook and script are absent.
- Official test-set evaluation: the 613 v2 test pairs are absent.
- Localization: masks and full-precision maps are absent.
- TruFor comparison: no TruFor prediction file exists for the pairs.
