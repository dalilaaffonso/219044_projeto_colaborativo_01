import json

import numpy as np
import pandas as pd
import pytest

from tfmshift.data import GROUP, PREDICTORS, TARGET
from tfmshift.folds import Fold
from tfmshift.interpret import (PD_GRIDS, partial_dependence_grid, permutation_by_fold,
                                shap_best_gbdt, subsample_train)
from tfmshift.models import make_estimator

from test_tuning import synth

N_ROWS = 180
XGB = {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.2}


@pytest.fixture()
def tiny():
    X, y, g = synth(N_ROWS)
    df = X.copy()
    df[TARGET] = y
    df[GROUP] = g
    df["row_id"] = np.arange(N_ROWS)
    idx = np.arange(N_ROWS)
    folds = [Fold(f"S2-p{p}", "S2", idx[g != p], idx[g == p], None, p) for p in (1, 2)]
    return df, folds


def _metrics_file(tmp_path, folds, model, params):
    rows = [{"model": model, "fold_id": f.id, "params_json": json.dumps(params)} for f in folds]
    path = tmp_path / "metrics.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_subsample_sizes(tiny):
    _, folds = tiny
    out = subsample_train(folds, 50, 1)
    assert [f.id for f in out] == ["S2-p1-n50-s1", "S2-p2-n50-s1"]
    for new, old in zip(out, folds):
        assert len(new.train) == 50 and len(set(new.train)) == 50
        assert set(new.train) <= set(old.train)
        assert np.array_equal(new.test, old.test) and new.test_period == old.test_period
    with pytest.raises(ValueError):
        subsample_train(folds, len(folds[0].train), 0)


def test_subsample_deterministic(tiny):
    _, folds = tiny
    a, b, c = (subsample_train(folds, 40, s) for s in (0, 0, 1))
    assert all(np.array_equal(x.train, y.train) for x, y in zip(a, b))
    assert not np.array_equal(a[0].train, c[0].train)


def test_permutation_columns(tiny, tmp_path):
    df, folds = tiny
    mp = _metrics_file(tmp_path, folds, "xgboost", XGB)
    out = permutation_by_fold("xgboost", df, folds, n_repeats=2, metrics_path=mp)
    assert list(out.columns) == ["feature", "fold_id", "importance_mean", "importance_std"]
    assert len(out) == len(PREDICTORS) * len(folds)
    top = out[out.fold_id == "S2-p1"].sort_values("importance_mean").feature.iloc[-1]
    assert top in {"GADTotal", "PSSTotal"}


def test_shap_columns(tiny, tmp_path):
    df, folds = tiny
    mp = _metrics_file(tmp_path, folds, "xgboost", XGB)
    out = shap_best_gbdt(df, folds, model_name="xgboost", metrics_path=mp)
    assert list(out.columns) == ["feature", "fold_id", "mean_abs_shap"]
    assert len(out) == len(PREDICTORS) * len(folds) and (out.mean_abs_shap >= 0).all()


def test_pd_grid_range(tiny):
    df, _ = tiny
    assert list(PD_GRIDS["GADTotal"]) == list(range(22)) and list(PD_GRIDS["PSSTotal"]) == list(range(41))
    out = partial_dependence_grid(make_estimator("xgboost", XGB), df, "GADTotal", PD_GRIDS["GADTotal"])
    assert list(out.columns) == ["feature", "value", "mean_prediction"]
    assert out.value.min() == 0 and out.value.max() == 21 and len(out) == 22
    assert out.mean_prediction.iloc[-1] > out.mean_prediction.iloc[0]


def test_importance_models_are_all_but_dummy():
    from tfmshift.interpret import IMPORTANCE_MODELS
    assert IMPORTANCE_MODELS == ["ridge", "rf", "xgboost", "lightgbm", "catboost", "mlp",
                                 "tabpfn_v2", "tabicl_v2"]


def test_default_metrics_path_is_repo_root_not_cwd():
    import inspect
    from pathlib import Path
    from tfmshift.interpret import DEFAULT_METRICS
    for fn in (permutation_by_fold, shap_best_gbdt):
        assert inspect.signature(fn).parameters["metrics_path"].default == DEFAULT_METRICS
    assert Path(DEFAULT_METRICS).is_absolute()
    assert Path(DEFAULT_METRICS).parts[-3:] == ("results", "main", "metrics.csv")


def _fit_xgb(tiny):
    df, folds = tiny
    f = folds[0]
    est = make_estimator("xgboost", XGB, seed=42).fit(df.iloc[f.train][PREDICTORS], df.iloc[f.train][TARGET].to_numpy())
    return est, df.iloc[f.test][PREDICTORS], df.iloc[f.test][TARGET].to_numpy()


@pytest.mark.parametrize("batched", [False, True])
def test_custom_permutation_equals_sklearn(tiny, batched):
    from sklearn.inspection import permutation_importance
    from tfmshift.interpret import permutation_importance_rmse
    est, X, y = _fit_xgb(tiny)
    ref = permutation_importance(est, X, y, n_repeats=4, random_state=42,
                                 scoring="neg_root_mean_squared_error")
    got = permutation_importance_rmse(est, X, y, n_repeats=4, seed=42, batched=batched, chunk_rows=3 * len(X))
    assert np.allclose(got["importance_mean"], ref.importances_mean, atol=1e-12)
    assert np.allclose(got["importance_std"], ref.importances_std, atol=1e-12)


def test_batched_pd_equals_unbatched(tiny):
    df, _ = tiny
    a = partial_dependence_grid(make_estimator("xgboost", XGB), df, "GADTotal", PD_GRIDS["GADTotal"])
    b = partial_dependence_grid(make_estimator("xgboost", XGB), df, "GADTotal", PD_GRIDS["GADTotal"],
                                batched=True, chunk_rows=5 * len(df))
    assert np.allclose(a["mean_prediction"], b["mean_prediction"], atol=1e-12)


@pytest.mark.gpu
def test_tabicl_batched_equals_per_copy():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from tfmshift.interpret import permutation_importance_rmse
    from tfmshift.tfm import make_tfm
    from test_tfm import _synthetic
    X, y = _synthetic(260)
    est = make_tfm("tabicl_v2").fit(X.iloc[:200], y[:200])
    Xt, yt = X.iloc[200:], y[200:]
    a = permutation_importance_rmse(est, Xt, yt, n_repeats=3, batched=False)
    b = permutation_importance_rmse(est, Xt, yt, n_repeats=3, batched=True, chunk_rows=4 * len(Xt))
    assert np.abs(a["importance_mean"] - b["importance_mean"]).max() < 1e-5
