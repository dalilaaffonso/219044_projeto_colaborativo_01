import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from tfmshift.data import BINARY, CONTINUOUS, GROUP, PREDICTORS
from tfmshift.models import CLASSIC, make_estimator
from tfmshift.tuning import SPACES_PATH, inner_cv, tune

RANGES = {"GADTotal": (0, 21), "PSSTotal": (0, 40), "Age": (17, 40), "highestpared": (1, 8), "Studentyear": (1, 5)}


def synth(n=200, nan=True, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({c: rng.integers(0, 2, n).astype(float) for c in BINARY})
    for c in CONTINUOUS:
        lo, hi = RANGES[c]
        X[c] = rng.uniform(lo, hi, n)
    X = X[PREDICTORS]
    y = 0.5 * X["GADTotal"] + 0.3 * X["PSSTotal"] + rng.normal(0, 2, n)
    if nan:
        X.loc[rng.choice(n, 20, replace=False), "Age"] = np.nan
        X.loc[rng.choice(n, 20, replace=False), "Woman"] = np.nan
    groups = (np.arange(n) % 6 + 1).astype(int)
    return X, y.to_numpy(), groups


def test_inner_cv_s3_uses_kfold():
    assert isinstance(inner_cv("S3", np.ones(30, dtype=int)), KFold)


def test_inner_cv_s1_is_stratified():
    assert isinstance(inner_cv("S1", np.arange(30) % 3), StratifiedKFold)


def test_inner_cv_s2_groups():
    g = np.repeat([1, 2, 3, 4], 15)
    cv = inner_cv("S2", g)
    assert isinstance(cv, GroupKFold)
    for tr, va in cv.split(np.zeros((len(g), 1)), groups=g):
        assert not set(g[tr]) & set(g[va])


def test_tune_returns_params_in_space():
    X, y, g = synth(150)
    params, n = tune("xgboost", X, y, g, "S1", n_trials=3)
    assert n == 3
    space = yaml.safe_load(SPACES_PATH.read_text(encoding="utf-8"))["xgboost"]
    assert set(params) == set(space)
    for k, spec in space.items():
        assert spec["low"] <= params[k] <= spec["high"], k
    make_estimator("xgboost", {**params, "n_estimators": 5}).fit(X, y)


def test_tune_dummy_skips_optuna():
    X, y, g = synth(30)
    assert tune("dummy", X, y, g, "S1") == ({}, 0)


def test_tune_rf_params_usable():
    X, y, g = synth(90)
    params, _ = tune("rf", X, y, g, "S3", n_trials=2)
    assert isinstance(params["max_depth_none"], (bool, np.bool_))
    make_estimator("rf", {**params, "n_estimators": 10}).fit(X, y)


def test_make_estimator_all_classic():
    X, y, _ = synth(200)
    assert CLASSIC == ["dummy", "ridge", "rf", "xgboost", "lightgbm", "catboost", "mlp"]
    small = {"rf": {"n_estimators": 10}, "xgboost": {"n_estimators": 10},
             "lightgbm": {"n_estimators": 10}, "catboost": {"iterations": 10}}
    for name in CLASSIC:
        est = make_estimator(name, small.get(name, {}))
        pred = est.fit(X, y).predict(X)
        assert pred.shape == (200,) and np.isfinite(pred).all(), name


def test_inner_cv_s4_one_group_is_kfold():
    assert isinstance(inner_cv("S4", np.ones(30, dtype=int)), KFold)


def test_inner_cv_s4_two_groups():
    cv = inner_cv("S4", np.repeat([1, 2], 15))
    assert isinstance(cv, GroupKFold) and cv.get_n_splits() == 2


def test_inner_cv_s4_many_groups_caps_at_three():
    cv = inner_cv("S4", np.repeat([1, 2, 3, 4, 5], 6))
    assert isinstance(cv, GroupKFold) and cv.get_n_splits() == 3


def test_tune_s4_runs_with_two_groups():
    X, y, _ = synth(60)
    g = np.repeat([1, 2], 30)
    params, n = tune("ridge", X, y, g, "S4", n_trials=2)
    assert n == 2 and "alpha" in params
