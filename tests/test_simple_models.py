"""Post-hoc simple baselines (KNN, SVR) suggested by the professor on 2026-12-11.

They run in a separate tag (results/simple/) on the same folds, preprocessing, tuning budget and metrics
as the main run, so they are comparable, but they never enter the main tables or the confirmatory family.
"""
import numpy as np
import pandas as pd
import pytest
import yaml

from tfmshift.models import POSTHOC, make_estimator
from tfmshift.runner import MODELS, RUNNABLE
from tfmshift.tuning import SPACES_PATH, tune

from test_tuning import synth


def test_posthoc_list():
    assert POSTHOC == ["knn", "svr"]


def test_posthoc_not_in_main_models_but_runnable():
    for name in POSTHOC:
        assert name not in MODELS
        assert name in RUNNABLE


@pytest.mark.parametrize("name", ["knn", "svr"])
def test_posthoc_pipeline_is_scaled(name):
    est = make_estimator(name, {}, seed=42)
    prep = est.named_steps["prep"]
    steps = dict(prep.transformers[0][1].steps)
    assert "scale" in steps


@pytest.mark.parametrize("scheme", ["S1", "S2"])
@pytest.mark.parametrize("name", ["knn", "svr"])
def test_tune_posthoc_keys_match_yaml(name, scheme):
    X, y, g = synth(90)
    params, n = tune(name, X, y, g, scheme, n_trials=1)
    space = yaml.safe_load(SPACES_PATH.read_text(encoding="utf-8"))[name]
    assert n == 1 and set(params) == set(space)
    est = make_estimator(name, params, seed=42).fit(X, y)
    assert np.isfinite(est.predict(X)).all()


@pytest.mark.parametrize("scheme", ["S2", "S4"])
@pytest.mark.parametrize("name", ["knn", "svr"])
def test_run_one_posthoc_ignores_test_targets(name, scheme):
    from test_runner import _leak_folds
    from tfmshift.data import GROUP, PREDICTORS, TARGET
    from tfmshift.runner import _run_one
    X, y, g = synth(120)
    df = X.copy()
    df[TARGET] = y
    df[GROUP] = g
    df["row_id"] = np.arange(len(df))
    fold = _leak_folds(df)[scheme]
    _, row_a = _run_one(name, fold, df, 2, PREDICTORS, allow_cpu=True)
    pert = df.copy()
    pert.iloc[fold.test, pert.columns.get_loc(TARGET)] += 1000.0
    preds_b, row_b = _run_one(name, fold, pert, 2, PREDICTORS, allow_cpu=True)
    preds_a, _ = _run_one(name, fold, df, 2, PREDICTORS, allow_cpu=True)
    assert row_a["params_json"] == row_b["params_json"]
    np.testing.assert_allclose(preds_a.yhat.to_numpy(), preds_b.yhat.to_numpy())
