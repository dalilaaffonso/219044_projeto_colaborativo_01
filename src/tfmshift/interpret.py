"""Interpretation of fitted models and sensitivity helpers.

All importances here are PREDICTIVE (how much a model's predictions or error depend on a
feature); they do not identify causal effects.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from tfmshift.data import PREDICTORS, TARGET
from tfmshift.folds import Fold
from tfmshift.models import CLASSIC, make_estimator
from tfmshift.tfm import TFM, make_tfm

DEFAULT_METRICS = Path(__file__).resolve().parents[2] / "results" / "main" / "metrics.csv"  # repo root, not CWD
IMPORTANCE_MODELS = [m for m in CLASSIC + TFM if m != "dummy"]  # permutation importance: every model
PD_GRIDS = {"GADTotal": np.arange(0, 22), "PSSTotal": np.arange(0, 41)}


def subsample_train(folds_s2: list[Fold], size: int | None, seed: int) -> list[Fold]:
    """Random training subsample without replacement (``np.random.default_rng(seed)``); test unchanged.

    ``size=None`` keeps all rows. A size >= the fold's train size raises ValueError (no silent cap).
    Ids: ``S2-p{p}-n{size}-s{seed}``.
    """
    out = []
    for f in folds_s2:
        if size is None:
            train, n = f.train, len(f.train)
        else:
            if size >= len(f.train):
                raise ValueError(f"size {size} >= train size {len(f.train)} of fold {f.id}")
            rng = np.random.default_rng(seed)
            train, n = np.sort(rng.choice(f.train, size=size, replace=False)), size
        out.append(Fold(f"S2-p{f.test_period}-n{n}-s{seed}", f.scheme, train, f.test, f.rep, f.test_period))
    return out


def _params(metrics_path: Path, model: str, fold_id: str) -> dict:
    m = pd.read_csv(metrics_path)
    hit = m[(m["model"] == model) & (m["fold_id"] == fold_id)]
    if hit.empty:
        raise ValueError(f"no row for ({model}, {fold_id}) in {metrics_path}")
    return json.loads(hit["params_json"].iloc[0])


def _fitted(model_name, params, train, features, allow_cpu=False):
    est = (make_tfm(model_name, seed=42, allow_cpu=allow_cpu, features=features) if model_name in TFM
           else make_estimator(model_name, params, seed=42, features=features))
    return est.fit(train[features], train[TARGET].to_numpy())


BATCHED = {"tabicl_v2"}  # exact (verified max |diff| 0.0): several copies per predict call
CHUNK_ROWS = 10_000  # rows per batched predict call (bounds GPU memory)


def _predict_many(est, frames: list[pd.DataFrame], batched: bool, chunk_rows: int = CHUNK_ROWS) -> list[np.ndarray]:
    """Predictions of ``est`` for each frame; ``batched`` stacks frames into chunked single calls."""
    if not batched:
        return [np.asarray(est.predict(f), dtype=float) for f in frames]
    out, i = [], 0
    per = max(1, chunk_rows // max(len(frames[0]), 1))
    while i < len(frames):
        chunk = frames[i:i + per]
        pred = np.asarray(est.predict(pd.concat(chunk, ignore_index=True)), dtype=float)
        out += np.split(pred, len(chunk))
        i += per
    return out


def permutation_importance_rmse(est, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 10, seed: int = 42,
                                batched: bool = False, chunk_rows: int = CHUNK_ROWS) -> pd.DataFrame:
    """Same definition as ``sklearn.inspection.permutation_importance`` with neg-RMSE scoring.

    Reproduces sklearn's random stream exactly (one seed drawn from ``RandomState(seed)``, reused for
    every column; the column is re-shuffled cumulatively across repeats), so results equal sklearn's;
    the only difference is that the permuted copies can be predicted in batched calls.
    Importance = RMSE(permuted) - RMSE(baseline); returns mean and std (ddof=0) over repeats.
    """
    y = np.asarray(y, dtype=float)
    rmse = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))  # noqa: E731
    base = rmse(np.asarray(est.predict(X), dtype=float))
    col_seed = np.random.RandomState(seed).randint(np.iinfo(np.int32).max + 1)
    rows = []
    for j, feat in enumerate(X.columns):
        rs = np.random.RandomState(col_seed)
        idx, col, frames = np.arange(len(X)), X.iloc[:, j].to_numpy().copy(), []
        for _ in range(n_repeats):
            rs.shuffle(idx)
            col = col[idx]
            f = X.copy()
            f[feat] = col
            frames.append(f)
        imp = np.array([rmse(p) - base for p in _predict_many(est, frames, batched, chunk_rows)])
        rows.append({"feature": feat, "importance_mean": imp.mean(), "importance_std": imp.std()})
    return pd.DataFrame(rows)


def permutation_by_fold(model_name: str, df: pd.DataFrame, folds_s2: list[Fold], n_repeats: int = 10,
                        seed: int = 42, metrics_path: str | Path = DEFAULT_METRICS,
                        features: list[str] = PREDICTORS, allow_cpu: bool = False) -> pd.DataFrame:
    """Predictive permutation importance (increase in RMSE) on each S2 test set.

    Params are the tuned ones recorded in ``metrics_path`` for (model, fold); the model is refit
    on the fold's training rows once and reused for all repeats. TabICL permuted copies are
    predicted in exact batched calls; TabPFN uses plain per-copy predicts (ruling R17).
    TFMs need a GPU at run time. Prints progress per fold.
    """
    rows = []
    for k, f in enumerate(folds_s2, 1):
        t0 = time.perf_counter()
        params = {} if model_name in TFM else _params(Path(metrics_path), model_name, f.id)
        est = _fitted(model_name, params, df.iloc[f.train], features, allow_cpu)
        test = df.iloc[f.test]
        r = permutation_importance_rmse(est, test[features], test[TARGET].to_numpy(), n_repeats, seed,
                                        batched=model_name in BATCHED)
        rows.append(r.assign(fold_id=f.id)[["feature", "fold_id", "importance_mean", "importance_std"]])
        print(f"[permutation {model_name}] fold {k}/{len(folds_s2)} {f.id} "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
    return pd.concat(rows, ignore_index=True)


def shap_best_gbdt(df: pd.DataFrame, folds_s2: list[Fold], model_name: str | None = None,
                   metrics_path: str | Path = DEFAULT_METRICS,
                   features: list[str] = PREDICTORS) -> pd.DataFrame:
    """Mean |TreeSHAP| per feature and S2 fold on the test rows (predictive attribution, not causal).

    ``model_name`` defaults to ``stats.best_gbdt`` (lowest mean S1 RMSE) read from ``metrics_path``.
    """
    if model_name is None:
        from tfmshift.stats import best_gbdt
        model_name = best_gbdt(pd.read_csv(metrics_path))
    rows = []
    for f in folds_s2:
        est = _fitted(model_name, _params(Path(metrics_path), model_name, f.id), df.iloc[f.train], features)
        X = pd.DataFrame(est.named_steps["prep"].transform(df.iloc[f.test][features]), columns=features)
        values = shap.TreeExplainer(est.named_steps["model"]).shap_values(X)
        rows.append(pd.DataFrame({"feature": features, "fold_id": f.id,
                                  "mean_abs_shap": np.abs(values).mean(axis=0)}))
    return pd.concat(rows, ignore_index=True)


def partial_dependence_grid(model, df: pd.DataFrame, feature: str, grid,
                            features: list[str] = PREDICTORS, batched: bool = False,
                            chunk_rows: int = CHUNK_ROWS) -> pd.DataFrame:
    """Fit ``model`` on all rows, then average predictions with ``feature`` set to each grid value.

    ``batched=True`` (TabICL only) stacks grid copies into chunked single predict calls (exact).
    Prints progress per call chunk / value.
    """
    model.fit(df[features], df[TARGET].to_numpy())
    frames = [df[features].assign(**{feature: v}) for v in grid]
    means = []
    step = max(1, chunk_rows // len(df)) if batched else 1
    for i in range(0, len(frames), step):
        means += [float(np.mean(p)) for p in _predict_many(model, frames[i:i + step], batched, chunk_rows)]
        print(f"[pd {feature}] {len(means)}/{len(frames)}", flush=True)
    return pd.DataFrame({"feature": feature, "value": list(grid), "mean_prediction": means})
