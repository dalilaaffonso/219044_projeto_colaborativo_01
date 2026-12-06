# tfmshift

Reproducible pipeline comparing optimized gradient-boosted trees (XGBoost, LightGBM, CatBoost) and classic baselines
(Random Forest, MLP, Ridge, mean predictor) with tabular foundation models (TabPFN v2, TabICL v2) for **PHQ-8 depression
score regression** in a student mental-health dataset under **temporal shift** (pre / during / post pandemic periods).
Course project, UFJF 219044 (Introduction to Data Science).

## Requirements

- Python 3.12 (pinned in `pyproject.toml`: `>=3.12,<3.13`) and [uv](https://docs.astral.sh/uv/).
- For the full experiment: an NVIDIA GPU with CUDA. The tabular foundation models refuse to run without CUDA
  (`make_tfm` raises `RuntimeError`). The main run used an RTX 3060 (12 GB), driver 621.01, CUDA 12.8 (PyTorch `cu128` wheels).
- Classic models (dummy, ridge, RF, XGBoost, LightGBM, CatBoost, MLP) run on CPU.
- The TabPFN v2 and TabICL v2 checkpoints are downloaded from Hugging Face on first use (no account or token needed);
  see `docs/tfm-versions.md`.

## How to run

```bash
uv sync                      # installs the locked environment (uv.lock)
uv run pytest -m "not gpu"   # tests; on CPU-only machines use this form (GPU tests are marked `gpu`)
uv run pytest -v             # all tests, including the GPU ones
```

Full pipeline (read data, make folds, run all models, report, sensitivity analyses):

```powershell
.\run_all.ps1                # Windows
```
```bash
./run_all.sh                 # POSIX
```

Smoke test (CPU only, a few minutes):

```powershell
.\run_all.ps1 -Quick         # or: ./run_all.sh --quick
```

Quick mode runs `dummy,ridge,xgboost` on schemes S1 and S2 with `n_trials=2`, tag `quick`, reports against itself
(`--reference-tag quick`; XGBoost is there so the report has a GBDT control) and skips the sensitivity analyses
(they need the GPU models). **It only checks that the pipeline runs end to end; its numbers are not the paper's results.**
It was tested in a fresh `git clone` followed by `uv sync` (about 2.5 min, 93 model-fold runs).

The steps, each also runnable alone:

| Step | Command | Writes |
|------|---------|--------|
| 1 | `uv run python scripts/read_data.py` | `data/processed/analytic.csv`, `results/data_report.json` (verifies the raw SHA-256) |
| 1b | `uv run python scripts/run_eda.py` | `results/eda/tables/`, `results/eda/figures/` (descriptive EDA per period on the full analytic table; nothing feeds the models, so it does not leak into the folds) |
| 2 | `uv run python scripts/make_folds.py` | `results/folds.json` (deterministic outer folds S1, S2, S3) |
| 3 | `uv run python scripts/run_models.py --models all --tag main` | `results/main/metrics.csv`, `results/main/preds/`, `results/environment.json` (other tags: `results/{tag}/environment.json`) |
| 4 | `uv run python scripts/generate_report.py --tag main` | `results/main/tables/`, `results/main/figures/` |
| 5 | `uv run python scripts/run_sensitivity.py` | `results/sens1`, `sens2`, `sens3`, `interpret`, `forward` (S4 expanding window, exploratory; options `--which`, `--models`, `--n-trials`) |
| 6 | `uv run python scripts/generate_report.py --tag sens1 --reference-tag main` (same for `sens2` and `forward`) | `results/sens1/tables/`, `results/sens2/tables/`, `results/forward/tables/` |
| 7 | `uv run python scripts/run_subgroups.py --tag main` | `results/main/tables/subgroups_s1.csv`, `subgroups_s2.csv`, `figures/subgroups_rmse_s1.png` (error by demographic subgroup, exploratory) |

`run_models.py` is resumable (skips recorded model/fold pairs) and refuses to run if `results/folds.json` changed.
In `metrics.csv`, `fit_seconds` = Optuna tuning time + final refit for classic models, and the fit alone for the
(untuned) foundation models, whose inference cost shows up in `predict_seconds`.

## Computational budget (main experiment)

- 324 (model, fold) pairs, all models on the same outer folds and metrics.
- Hyper-parameter tuning: Optuna, `n_trials = 30`, inner 3-fold CV inside each training fold only (search spaces in
  `config/search_spaces.yaml`, settings in `config/config.yaml`). Foundation models are used in-context with default settings,
  no tuning and no fine-tuning.
- Seeds: model seed 42; S1 repeats use seeds 0-4; sensitivity subsampling uses seeds 0-2.
- Wall-clock of the main run on 2026-12-02: about 01:28 to 03:14 (about 1 h 46 min); the sum of fit and predict seconds
  recorded in `metrics.csv` is about 1.75 h (log: `results/logs/main.log`).
- Hardware (`results/environment.json`): NVIDIA GeForce RTX 3060, 12 CPU threads, Windows 11 (`Windows-11-10.0.26300-SP0`).

## Software versions (`results/environment.json`)

| Package | Version |
|---------|---------|
| Python | 3.12.10 |
| torch | 2.11.0+cu128 |
| scikit-learn | 1.9.1 |
| xgboost | 3.4.1 |
| lightgbm | 4.7.0 |
| catboost | 1.2.10 |
| optuna | 5.1.0 |
| tabpfn | 10.3.0 |
| tabicl | 2.2.0 |
| pandas | 3.1.2 |
| numpy | 2.5.5 |

The complete lock is in `uv.lock`.

## Notes on the statistics and the numbers

- **Confirmatory family and control.** Confirmatory = the two foundation models against one control (the best GBDT by mean
  S1 RMSE, chosen post hoc), Holm over the two, **in S1 (corrected t) and for the H2 mean Delta_p only** (protocol T09; parecer B, D3,
  2026-12-06). Pooled and per-period S2 tests, per-period Delta_p tests, sensitivity tags (sens1, sens2) and S4 (`forward`) are
  exploratory/descriptive (`family = exploratory`, `p_holm` empty). `tests_by_control.csv` repeats the
  confirmatory tests with each of XGBoost, LightGBM and CatBoost as control (robustness to the choice); `generate_report.py --control NAME` overrides the control.
- **Smallest supported equivalence margin (`delta_star`).** For every test row, `delta_star = max(|ci90_low|, |ci90_high|)` (90% CI:
  corrected t in S1, bootstrap percentile elsewhere): the narrowest margin the data still declare equivalent, independent of the ±1 margin.
  `delta_star` is not multiplicity-adjusted. In exploratory rows only the Holm columns are blanked: their `p_tost` and `delta_star`
  are descriptive too. The `mean` column of `s4_by_period.csv` averages periods 2-6 (S4 has no period 1), so it is not comparable
  to the S2 mean over periods 1-6.
- **Equivalence (TOST, D-016).** `p_tost` tests equivalence within ±1 PHQ point (`equivalence_margin`, the practical-relevance
  threshold fixed in the protocol before any result; lenient, ≈ 43% of the best model's gain over the mean predictor, so secondary since D-019); `p_tost_holm` uses the same confirmatory family as `p_holm`. Corrected t (S1):
  max of the two one-sided corrected t-tests; bootstrap (S2, Delta_p): max of the +1-smoothed tail shares beyond ±margin, so
  `p_tost < 0.05` matches a 90% percentile CI inside ±margin (the printed `ci_low`/`ci_high` are 95% CIs). The bootstrap p floor is
  1/(n_boot+1). The TOST was added after the results were seen; the margin was not.
- **Pooled S2 bootstrap.** The pooled S2 bootstrap resamples test rows across periods (not stratified by period) and is descriptive;
  the H2 mean-Delta_p bootstrap resamples rows within each period.
- **Bootstrap p floor.** With `n_boot = 2000` the smallest attainable bootstrap p-value is about 0.001 (`2 (0 + 1) / (2000 + 1)`).
- **Pooled vs per-period RMSE.** The pooled S2 RMSE is not the mean of the per-period RMSEs (`s2_by_period.csv` has a `mean` column for the latter).
- **Learning curve.** The "full" level of `learning_curve.png` is plotted at the mean S2 `n_train` (all rows minus the held-out period), averaged over periods.
- **GPU memory.** `gpu_peak_mb` counts only the PyTorch allocator (not other CUDA allocations or driver overhead).
- **Fit time.** `fit_seconds` includes Optuna tuning for the classic models; it is the fit alone for the foundation models.
- **Determinism.** Results are bit-reproducible only on the same hardware and thread count: LightGBM runs with `n_jobs=-1`
  and the foundation models run on CUDA, so floating-point reductions can differ between machines.

## Outputs layout

```
data/raw/            original files from Figshare (never edited)
data/processed/      analytic.csv (derived)
config/              config.yaml, search_spaces.yaml
results/folds.json   outer folds
results/main/        metrics.csv, preds/, tables/, figures/   (main experiment)
results/sens1..3/    sensitivity analyses;  results/interpret/  SHAP / importance
results/environment.json (main run; other tags keep theirs in results/{tag}/environment.json), results/data_report.json, results/logs/
docs/tfm-versions.md exact foundation-model versions, checkpoints and licenses
```

## Results

The main tables are in `results/main/tables/` (`s1_summary.csv`, `s2_by_period.csv`, `tests_by_control.csv`, `s2_tests_by_period.csv`,
`s3_by_period.csv`, `delta_p.csv`, `delta_p_tests.csv`, `mean_ranks.csv`, `tests.csv`) and figures in `results/main/figures/`.
The interpretation is in the paper, not here.

## Data

Dolbier et al., "MH pre during post pandemic" student mental-health dataset, Figshare,
DOI [10.6084/m9.figshare.27340773.v3](https://doi.org/10.6084/m9.figshare.27340773.v3), license CC BY 4.0.
Redistributed in `data/raw/` with attribution; see `data/README.md` for file checksums and variables.

## License and attributions

- Code: MIT (`LICENSE`). Data: CC BY 4.0 (above).
- **Built with PriorLabs-TabPFN.** TabPFN v2 weights are under the Prior Labs License 1.1 (Apache 2.0 plus an attribution
  clause); weights are downloaded from Hugging Face, not redistributed here.
- TabICL (package and TabICLv2 weights): BSD-3-Clause, Copyright (c) 2025, Soda team @ Inria.

## How to cite

Cite the software with `CITATION.cff` (GitHub shows a "Cite this repository" button) and the data with the Figshare DOI
above. A Zenodo DOI for the code will be added when the repository is archived.
