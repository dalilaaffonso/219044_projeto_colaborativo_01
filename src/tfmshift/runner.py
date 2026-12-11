"""Resumable experiment runner: every (model, fold) pair is computed once and appended to metrics.csv."""
from __future__ import annotations

import gc
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tfmshift.data import GROUP, PREDICTORS, TARGET
from tfmshift.folds import Fold
from tfmshift.models import CLASSIC, POSTHOC, make_estimator
from tfmshift.tfm import TFM, TFM_SENS, gpu_peak_mb, make_tfm, reset_gpu_peak
from tfmshift.tuning import tune

MODELS = CLASSIC + TFM
RUNNABLE = MODELS + TFM_SENS + POSTHOC  # sensitivity and post-hoc models run only when named explicitly
METRIC_COLUMNS = ["tag", "model", "fold_id", "scheme", "test_period", "rmse", "mae", "r2",
                  "fit_seconds", "predict_seconds", "gpu_peak_mb", "n_trials", "params_json", "folds_hash"]


def require_cuda(models: list[str]) -> None:
    """Raise RuntimeError if a tabular foundation model is requested and CUDA is not available."""
    if set(models) & set(TFM + TFM_SENS) and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for tabular foundation models but it is not available; "
                           "fix the GPU/driver setup before the run.")


def environment_path(results_dir: Path, tag: str) -> Path:
    """Where the environment record of a run lives: results/environment.json for the main run
    (keeps the committed path), results/{tag}/environment.json for every other tag."""
    results_dir = Path(results_dir)
    return results_dir / "environment.json" if tag == "main" else results_dir / tag / "environment.json"


def _load_done(metrics_path: Path, folds_hash: str) -> set[tuple[str, str]]:
    if not metrics_path.exists() or metrics_path.stat().st_size == 0:
        return set()
    raw = metrics_path.read_bytes()
    if not raw.endswith(b"\n"):
        # torn last line from a kill: drop everything after the last newline
        cut = raw.rfind(b"\n") + 1
        warnings.warn(f"{metrics_path}: dropping torn last line ({len(raw) - cut} bytes)")
        metrics_path.write_bytes(raw[:cut])
        if cut == 0:
            return set()
    m = pd.read_csv(metrics_path, dtype={"folds_hash": str})
    bad = set(m["folds_hash"].fillna("<missing>").unique()) - {folds_hash}
    if bad:
        raise ValueError(f"folds hash changed: recorded {sorted(bad)} != current {folds_hash}; "
                         "use a new --tag or delete the old results")
    return set(zip(m["model"], m["fold_id"]))


def _json_default(o):
    return o.item() if hasattr(o, "item") else str(o)


def _run_one(name, fold, df, n_trials, features, allow_cpu):
    """Fit and predict one pair. Returns (preds frame, metrics dict).

    fit_seconds = Optuna tuning time (outer-train rows only, groups = Sample) + final refit time;
    tabular foundation models are not tuned, so it is just the fit (context ingestion).
    """
    train, test = df.iloc[fold.train], df.iloc[fold.test]
    Xtr, ytr = train[features], train[TARGET].to_numpy()
    Xte, yte = test[features], test[TARGET].to_numpy()
    if name in TFM + TFM_SENS:
        params, n_eff = {}, 0
        est = make_tfm(name, seed=42, allow_cpu=allow_cpu, features=features)
        t0 = time.perf_counter()  # fit only: construction excluded
    else:
        t0 = time.perf_counter()
        params, n_eff = tune(name, Xtr, ytr, train[GROUP].to_numpy(), fold.scheme,
                             n_trials=n_trials, seed=42, features=features)
        est = make_estimator(name, params, seed=42, features=features)
    reset_gpu_peak()
    est.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    yhat = np.asarray(est.predict(Xte), dtype=float)
    pred_s = time.perf_counter() - t1
    peak = gpu_peak_mb()
    preds = pd.DataFrame({"row_id": test["row_id"].to_numpy(), "y": yte, "yhat": yhat})
    row = {
        "model": name, "fold_id": fold.id, "scheme": fold.scheme, "test_period": fold.test_period,
        "rmse": float(np.sqrt(mean_squared_error(yte, yhat))),
        "mae": float(mean_absolute_error(yte, yhat)), "r2": float(r2_score(yte, yhat)),
        "fit_seconds": fit_s, "predict_seconds": pred_s, "gpu_peak_mb": peak, "n_trials": n_eff,
        "params_json": json.dumps(params, sort_keys=True, default=_json_default),
    }
    return preds, row


def run(df: pd.DataFrame, folds: list[Fold], folds_hash: str, models: list[str], out_dir: Path,
        n_trials: int, features: list[str] = PREDICTORS, tag: str = "main",
        allow_cpu: bool = False) -> None:
    """Run every model on every fold, skipping pairs already in ``out_dir/tag/metrics.csv``.

    Raises ValueError (before any work) if recorded results carry a different folds hash.
    After each pair the preds file is written first, then one metrics row is appended and flushed.
    """
    if not allow_cpu:
        require_cuda(models)
    unknown = set(models) - set(RUNNABLE)
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}")
    root = Path(out_dir) / tag
    metrics_path = root / "metrics.csv"
    done = _load_done(metrics_path, folds_hash)
    (root / "preds").mkdir(parents=True, exist_ok=True)
    total = len(models) * len(folds)
    k = sum(1 for m in models for f in folds if (m, f.id) in done)
    for name in models:
        for fold in folds:
            if (name, fold.id) in done:
                continue
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            preds, row = _run_one(name, fold, df, n_trials, features, allow_cpu)
            preds.to_csv(root / "preds" / f"{name}__{fold.id}.csv", index=False)
            row = {"tag": tag, **row, "folds_hash": folds_hash}
            new_file = not metrics_path.exists() or metrics_path.stat().st_size == 0
            with open(metrics_path, "a", encoding="utf-8", newline="") as fh:
                pd.DataFrame([row], columns=METRIC_COLUMNS).to_csv(fh, header=new_file, index=False)
                fh.flush()
            done.add((name, fold.id))
            k += 1
            print(f"[{k}/{total}] {name:10s} {fold.id:10s} rmse={row['rmse']:.3f} "
                  f"fit={row['fit_seconds']:.1f}s pred={row['predict_seconds']:.2f}s", flush=True)
