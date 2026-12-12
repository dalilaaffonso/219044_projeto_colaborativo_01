"""Interpretation and sensitivity on the S4 expanding window (exploratory; the article's design).

Both analyses read the S4 folds saved by ``forward`` (results/forward/folds.json, as is: same hash).
- permutation: predictive permutation importance (RMSE increase) of ridge, CatBoost and TabICLv2 on each S4 test
  period, refitting each model on the fold's training rows with the params tuned in results/forward/metrics.csv
  (no re-tuning). Writes results/forward_interpret/permutation.csv and permutation_summary.csv.
- reduced: the same models trained with GAD-7 and PSS-10 totals only (tuned inside the training rows, same budget),
  tag "forward_gadpss"; the report compares their RMSE with the 17-predictor run of results/forward/.
Importances are predictive, not causal.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from tfmshift.data import clean, load_raw
from tfmshift.folds import Fold, check_folds_match, load_folds
from tfmshift.interpret import permutation_by_fold
from tfmshift.runner import run

MODELS = ["ridge", "catboost", "tabicl_v2"]
REDUCED_FEATURES = ["GADTotal", "PSSTotal"]
REDUCED_TAG = "forward_gadpss"
INTERPRET_DIR = "forward_interpret"


def _load(root: Path, cfg: dict, df: pd.DataFrame | None) -> tuple[pd.DataFrame, list[Fold], str]:
    if df is None:
        df = clean(load_raw(root / cfg["paths"]["raw_sav"], cfg["raw_sha256"]))
    folds, h = load_folds(root / "results" / "forward" / "folds.json")
    check_folds_match(folds, df)
    return df, folds, h


def run_forward_reduced(root: Path, cfg: dict, n_trials: int | None, df: pd.DataFrame | None = None) -> None:
    """MODELS on the saved S4 folds with GAD-7 and PSS-10 only (tag forward_gadpss)."""
    root = Path(root)
    df, folds, h = _load(root, cfg, df)
    n = cfg["n_trials"] if n_trials is None else n_trials
    run(df, folds, h, MODELS, root / "results", n, features=REDUCED_FEATURES, tag=REDUCED_TAG)


def run_forward_permutation(root: Path, cfg: dict, df: pd.DataFrame | None = None) -> None:
    """Permutation importance of MODELS on each saved S4 fold, params from results/forward/metrics.csv."""
    root = Path(root)
    df, folds, _ = _load(root, cfg, df)
    metrics = root / "results" / "forward" / "metrics.csv"
    period = {f.id: f.test_period for f in folds}
    out = pd.concat([permutation_by_fold(m, df, folds, metrics_path=metrics).assign(model=m) for m in MODELS],
                    ignore_index=True)
    out["test_period"] = out["fold_id"].map(period)
    d = root / "results" / INTERPRET_DIR
    d.mkdir(parents=True, exist_ok=True)
    out[["model", "feature", "fold_id", "test_period", "importance_mean", "importance_std"]].to_csv(
        d / "permutation.csv", index=False)


def report_forward_permutation(root: Path) -> None:
    """Mean, min and max importance over the test periods, ranked within each model."""
    d = Path(root) / "results" / INTERPRET_DIR
    p = pd.read_csv(d / "permutation.csv")
    s = (p.groupby(["model", "feature"])["importance_mean"].agg(["mean", "min", "max"]).reset_index()
         .rename(columns={"mean": "importance_mean_over_periods", "min": "importance_min", "max": "importance_max"}))
    s["rank"] = s.groupby("model")["importance_mean_over_periods"].rank(ascending=False, method="first").astype(int)
    s.sort_values(["model", "rank"]).to_csv(d / "permutation_summary.csv", index=False)


def report_forward_reduced(root: Path) -> None:
    """RMSE with GAD-7 + PSS-10 only versus all 17 predictors, by period and mean over periods."""
    res = Path(root) / "results"
    full = pd.read_csv(res / "forward" / "metrics.csv", dtype={"folds_hash": str})
    red = pd.read_csv(res / REDUCED_TAG / "metrics.csv", dtype={"folds_hash": str})
    if set(red["folds_hash"]) != set(full["folds_hash"]):
        raise ValueError("folds hash differs between forward and forward_gadpss runs")
    m = red[["model", "test_period", "rmse"]].merge(full[["model", "test_period", "rmse"]],
                                                    on=["model", "test_period"], suffixes=("_gad_pss", "_full"))
    m = m.rename(columns={"test_period": "period"})
    mean = m.groupby("model", as_index=False)[["rmse_full", "rmse_gad_pss"]].mean().assign(period="mean")
    t = pd.concat([m.astype({"period": str}), mean], ignore_index=True)
    t["diff"] = t["rmse_gad_pss"] - t["rmse_full"]
    t[["model", "period", "rmse_full", "rmse_gad_pss", "diff"]].to_csv(res / REDUCED_TAG / "s4_reduced_vs_full.csv",
                                                                         index=False)
