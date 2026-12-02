# tfmshift

Reproducible pipeline comparing optimized gradient-boosted trees (XGBoost, LightGBM, CatBoost, RF, MLP) with tabular
foundation models (TabPFN v2, TabICL) for **PHQ-8 depression score regression** in a student-health dataset under
**temporal shift** (pre / during / post pandemic periods). UFJF 219044 course project.

## Run

```bash
uv sync                                  # Python 3.12, PyTorch CUDA 12.8 wheels
uv run python scripts/read_data.py       # verifies raw SHA-256, writes data/processed/analytic.csv and results/data_report.json
uv run pytest -v                         # tests
```

Run the experiment (resumable; skips recorded model/fold pairs, refuses changed folds):
`uv run python scripts/run_models.py --models all --tag main` (options `--schemes`, `--n-trials`). In `metrics.csv`,
`fit_seconds` = Optuna tuning time + final refit for classic models, and the fit alone for the (untuned) foundation
models, whose inference cost shows up in `predict_seconds`.

Coming: scripts for folds/benchmark, tuning, SHAP and sensitivity analyses.

## Data

Dolbier et al., DOI [10.6084/m9.figshare.27340773.v3](https://doi.org/10.6084/m9.figshare.27340773.v3), CC BY 4.0.
See `data/README.md`. Code: MIT (`LICENSE`).
