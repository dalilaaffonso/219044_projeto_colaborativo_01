# Tabular Foundation Models versus Tuned Gradient Boosting for Estimating Depressive-Symptom Severity in College Students Across Pandemic Periods

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25310671.svg)](https://doi.org/10.5281/zenodo.25310671)

## Objective

Reproducible pipeline comparing optimized gradient-boosted trees (XGBoost, LightGBM, CatBoost) and classic baselines
(Random Forest, MLP, Ridge, mean predictor) with tabular foundation models (TabPFN v2, TabICL v2) for **PHQ-8 depression
score regression** in a student mental-health dataset under **temporal shift** (pre / during / post pandemic periods).
The code lives in the Python package `tfmshift` (`src/tfmshift/`).

**Scheme reported in the paper.** The paper reports only the expanding window (S4: train on periods 1…p−1, test on period p,
p = 2…6), with every model, including the simple baselines k-nearest neighbours and support vector regression: tables in
`results/forward/tables/` and `results/simple_forward/` (`s4_by_period.csv`, `s4_summary.csv`, `s4_vs_ridge.csv`). This design was chosen
after the initial analyses, so all its comparisons are exploratory. The pooled (S1), leave-one-period-out (S2) and pre-pandemic-only (S3)
analyses, the sensitivity analyses and the tests specified in the original protocol are kept in this repository (`results/main/` and the
other tags below) but are not reported in the paper.

## Requirements

- Python 3.12 (pinned in `pyproject.toml`: `>=3.12,<3.13`).
- For the full experiment: an NVIDIA GPU with CUDA. The tabular foundation models refuse to run without CUDA
  (`make_tfm` raises `RuntimeError`). The main run used an RTX 3060 (12 GB), driver 621.01, CUDA 12.8 (PyTorch `cu128` wheels).
- Classic models (dummy, ridge, RF, XGBoost, LightGBM, CatBoost, MLP) run on CPU.
- `requirements.txt` pins the CUDA 12.8 build of torch (`torch==2.11.0+cu128`), which targets Linux and Windows with an NVIDIA
  GPU. On macOS or a CPU-only machine, install torch from PyPI first (`pip install torch`), then the remaining packages (the
  other pins in `requirements.txt`, without the torch line), and use `--quick`.
- The TabPFN v2 and TabICL v2 checkpoints are downloaded from Hugging Face on first use (no account or token needed);
  see `docs/tfm-versions.md`.

## Install

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # Python 3.12; pinned versions exported from uv.lock
```

Alternatively, with [uv](https://docs.astral.sh/uv/): `uv sync` (installs the locked environment from `uv.lock`; then prefix the
commands below with `uv run`).

## How to run

The main sequence (each step reads what the previous one wrote):

```bash
python read_data.py        # raw data -> data/processed/analytic.csv, EDA, folds
python run_models.py       # fits the models on the folds, plus the sensitivity analyses (GPU for TabPFN/TabICL)
python analyze_results.py  # tables, statistical tests and figures
```

Options (also in `python <script> --help`):

| Script | Option | Meaning |
|--------|--------|---------|
| `read_data.py` | `--skip-eda` | do not write the descriptive EDA (`results/eda/`) |
| `read_data.py` | `--skip-folds` | do not write the S1/S2/S3 folds (`results/folds.json`) |
| `run_models.py` | `--analyses` | comma list or `all` of: main, sens1, sens2, sens3, importance, forward, tabpfn_noytf, simple, forward_interpret (default: all); `simple` = KNN and SVR on the S1/S2 folds and on the saved S4 folds of `forward` (CPU); `forward_interpret` = on the saved S4 folds, ridge, CatBoost and TabICLv2 with GAD-7 + PSS-10 only and their permutation importance (GPU for TabICLv2) |
| `run_models.py` | `--models` | comma list or `all`; used by main, sens1, sens2 and forward (default: all) |
| `run_models.py` | `--schemes` | main only (default: S1,S2,S3) |
| `run_models.py` | `--n-trials` | tuning trials (default: `n_trials` from `config/config.yaml`) |
| `run_models.py` | `--tag` | main only: write to `results/<tag>/` (default: main); report it with `analyze_results.py --tag` |
| `run_models.py` | `--quick` | overrides the other options; same as `--analyses main --models dummy,ridge,xgboost --schemes S1,S2 --n-trials 2 --tag quick` (CPU) |
| `analyze_results.py` | `--quick` | overrides the other options; only report the `results/quick/` run of `run_models.py --quick` |
| `analyze_results.py` | `--tag TAG` | report only `results/<tag>/` (no sensitivity, subgroup or paper-figure steps) when not `main` (default: main) |
| `analyze_results.py` | `--reference-tag TAG` | tag providing the reference S1/S2 results for `--tag` (default: main); use `--tag X --reference-tag X` for a custom `run_models.py --tag X` run |
| `analyze_results.py` | `--control NAME` | GBDT used as control in the main report (default: best GBDT by mean S1 RMSE) |

Smoke test (CPU only, a few minutes):

```bash
python read_data.py && python run_models.py --quick && python analyze_results.py --quick
```

Quick mode runs `dummy,ridge,xgboost` on schemes S1 and S2 with `n_trials=2`, tag `quick`, reports against itself
(XGBoost is there so the report has a GBDT control) and skips the sensitivity analyses (they need the GPU models).
**It only checks that the pipeline runs end to end; its numbers are not the paper's results.**

`run_models.py` is resumable for main, sens1, sens2, forward and tabpfn_noytf (it skips recorded model/fold pairs) and refuses
to run if `results/folds.json` changed. sens3 and importance always refit and overwrite their outputs
(`results/sens3/`, `results/interpret/`). Without CUDA it stops with a one-line message before writing anything when a
foundation model is requested.
`analyze_results.py` skips every step whose `results/<tag>/metrics.csv` is missing (the paper figures need both
`results/forward/` and `results/sens1/`). In `metrics.csv`, `fit_seconds` = Optuna tuning time + final refit for classic models,
and the fit alone for the (untuned) foundation models, whose inference cost shows up in `predict_seconds`.

Tests: `pytest -m "not gpu"` (CPU-only machines; GPU tests are marked `gpu`) or `pytest -v` for all of them.
The notebooks in `notebooks/` read the saved aggregate tables (`01_eda.ipynb`, `02_results.ipynb`). Jupyter is not in
`requirements.txt`; open them with `pip install jupyter` and `jupyter lab`, or `uv run --with jupyter jupyter lab`.

## Repository layout

```
README.md
requirements.txt
read_data.py             step 1
run_models.py            step 2
analyze_results.py       step 3
data/raw/                original files from Figshare (never edited)
data/processed/          analytic.csv (derived)
notebooks/               01_eda.ipynb, 02_results.ipynb (aggregates only)
src/tfmshift/            the package used by the three scripts
results/                 outputs (see "Outputs layout")
tests/                   pytest suite
config/                  config.yaml, search_spaces.yaml (settings and Optuna search spaces)
docs/                    tfm-versions.md (exact foundation-model versions, checkpoints, licenses)
```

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
  S1 RMSE, chosen post hoc), Holm over the two, **in S1 (corrected t) and for the H2 mean Delta_p only** (the study protocol,
  2026-12-06). Pooled and per-period S2 tests, per-period Delta_p tests, sensitivity tags (sens1, sens2) and S4 (`forward`) are
  exploratory/descriptive (`family = exploratory`, `p_holm` empty). `tests_by_control.csv` repeats the
  confirmatory tests with each of XGBoost, LightGBM and CatBoost as control (robustness to the choice); `analyze_results.py --control NAME` overrides the control.
- **Smallest supported equivalence margin (`delta_star`).** For every test row, `delta_star = max(|ci90_low|, |ci90_high|)` (90% CI:
  corrected t in S1, bootstrap percentile elsewhere): the narrowest margin the data still declare equivalent, independent of the ±1 margin.
  `delta_star` is not multiplicity-adjusted. In exploratory rows only the Holm columns are blanked: their `p_tost` and `delta_star`
  are descriptive too. The `mean` column of `s4_by_period.csv` averages periods 2-6 (S4 has no period 1), so it is not comparable
  to the S2 mean over periods 1-6.
- **Equivalence (TOST).** `p_tost` tests equivalence within ±1 PHQ point (`equivalence_margin`, the practical-relevance
  threshold fixed in the protocol before any result; lenient, ≈ 43% of the best model's gain over the mean predictor, so reported as secondary); `p_tost_holm` uses the same confirmatory family as `p_holm`. Corrected t (S1):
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
results/eda/         descriptive EDA per period (tables/, figures/)
results/main/        metrics.csv, preds/, tables/, figures/   (main experiment)
results/sens1..3/    sensitivity analyses;  results/forward/  S4 expanding window (exploratory; reported in the paper)
results/simple/      `simple`: KNN and SVR on the S1/S2 folds (same folds hash as main): s1_summary.csv, s1_vs_ridge.csv, s2_by_period.csv
results/simple_forward/  `simple`: KNN and SVR on the S4 folds of forward (same folds hash): s4_by_period.csv, s4_summary.csv (mean and SD over periods), s4_vs_ridge.csv
results/forward_gadpss/  `forward_interpret`: ridge, CatBoost, TabICLv2 on the S4 folds with GAD-7 + PSS-10 only: s4_reduced_vs_full.csv
results/forward_interpret/  `forward_interpret`: permutation importance (RMSE increase) on each S4 test period: permutation.csv, permutation_summary.csv (predictive, not causal)
results/sens_tabpfn_noytf/  `tabpfn_noytf`: TabPFN v2 without its internal target power transform (exploratory
                     sensitivity, S1 only, outside the confirmatory family): metrics.csv, preds/, summary.csv, comparisons.csv
results/interpret/   SHAP / importance;  results/paper_figures/  figures of the paper
results/environment.json (main run; other tags keep theirs in results/{tag}/environment.json), results/data_report.json, results/logs/
docs/tfm-versions.md exact foundation-model versions, checkpoints and licenses
```

## Results

The main tables are in `results/main/tables/` (`s1_summary.csv`, `s2_by_period.csv`, `tests_by_control.csv`, `s2_tests_by_period.csv`,
`s3_by_period.csv`, `delta_p.csv`, `delta_p_tests.csv`, `mean_ranks.csv`, `tests.csv`) and figures in `results/main/figures/`.
The tables reported in the paper are `results/forward/tables/` and `results/simple_forward/` (see "Scheme reported in the paper").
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

Cite the software with its Zenodo DOI, [10.5281/zenodo.25310671](https://doi.org/10.5281/zenodo.25310671), which always
resolves to the latest archived version (version 1.0.0: [10.5281/zenodo.25310672](https://doi.org/10.5281/zenodo.25310672)).
`CITATION.cff` holds the same metadata (GitHub shows a "Cite this repository" button). Cite the data with the Figshare DOI above.

> Gorne, I., Silva, P., & Affonso, D. (2026). *Tabular Foundation Models versus Tuned Gradient Boosting for Estimating
> Depressive-Symptom Severity in College Students Across Pandemic Periods* (Version 1.0.0) [Computer software]. Zenodo.
> https://doi.org/10.5281/zenodo.25310671
