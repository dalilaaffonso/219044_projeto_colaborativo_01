import numpy as np
import pandas as pd
import pytest
import yaml

from tfmshift.data import GROUP, PREDICTORS, TARGET
from tfmshift.folds import Fold
from tfmshift.runner import METRIC_COLUMNS, run
from tfmshift.tuning import SPACES_PATH, tune

from test_tuning import synth

N_ROWS = 120


@pytest.fixture()
def tiny():
    X, y, g = synth(N_ROWS)
    df = X.copy()
    df[TARGET] = y
    df[GROUP] = g
    df["row_id"] = np.arange(1000, 1000 + N_ROWS)
    folds = []
    for p in (1, 2, 3):
        idx = np.arange(N_ROWS)
        folds.append(Fold(f"S2-p{p}", "S2", idx[g != p], idx[g == p], None, p))
    return df, folds


def _metrics(out, tag="t"):
    return pd.read_csv(out / tag / "metrics.csv")


def test_runner_writes_rows(tiny, tmp_path):
    df, folds = tiny
    run(df, folds, "h1", ["dummy", "ridge"], tmp_path, n_trials=2, tag="t")
    m = _metrics(tmp_path)
    assert list(m.columns) == METRIC_COLUMNS
    assert len(m) == 2 * 3
    assert set(m.model) == {"dummy", "ridge"} and (m.tag == "t").all() and (m.folds_hash == "h1").all()
    assert (m[m.model == "dummy"].n_trials == 0).all() and (m[m.model == "ridge"].n_trials == 2).all()
    assert m[["rmse", "mae", "r2", "fit_seconds", "predict_seconds"]].notna().all().all()
    assert (m.fit_seconds >= 0).all() and (m.rmse > 0).all()


def test_runner_skips_completed(tiny, tmp_path):
    df, folds = tiny
    run(df, folds, "h1", ["dummy", "ridge"], tmp_path, n_trials=2, tag="t")
    first = _metrics(tmp_path)
    run(df, folds, "h1", ["dummy", "ridge"], tmp_path, n_trials=2, tag="t")
    assert _metrics(tmp_path).equals(first)
    # partial resume: drop the last row; only that pair is recomputed
    lines = (tmp_path / "t" / "metrics.csv").read_text().splitlines()
    (tmp_path / "t" / "metrics.csv").write_text("\n".join(lines[:-1]) + "\n")
    run(df, folds, "h1", ["dummy", "ridge"], tmp_path, n_trials=2, tag="t")
    m = _metrics(tmp_path)
    assert len(m) == 6 and not m.duplicated(["model", "fold_id"]).any()


def test_runner_rejects_changed_folds(tiny, tmp_path):
    df, folds = tiny
    run(df, folds, "h1", ["dummy"], tmp_path, n_trials=2, tag="t")
    with pytest.raises(ValueError, match="folds"):
        run(df, folds, "h2", ["dummy", "ridge"], tmp_path, n_trials=2, tag="t")
    assert len(_metrics(tmp_path)) == 3  # nothing was added


def test_preds_cover_test_rows(tiny, tmp_path):
    df, folds = tiny
    run(df, folds, "h1", ["ridge"], tmp_path, n_trials=2, tag="t")
    for fo in folds:
        p = pd.read_csv(tmp_path / "t" / "preds" / f"ridge__{fo.id}.csv")
        assert list(p.columns) == ["row_id", "y", "yhat"]
        assert sorted(p.row_id) == sorted(df["row_id"].to_numpy()[fo.test])
        assert np.isfinite(p.yhat).all()


@pytest.mark.parametrize("scheme", ["S1", "S2", "S3"])
@pytest.mark.parametrize("name", ["ridge", "rf", "xgboost", "lightgbm", "catboost", "mlp"])
def test_tune_smoke_keys_match_yaml_space(name, scheme):
    """Catches search-space typos in every tunable model and scheme before the multi-hour run."""
    X, y, g = synth(90)
    params, n = tune(name, X, y, g, scheme, n_trials=1)
    space = yaml.safe_load(SPACES_PATH.read_text(encoding="utf-8"))[name]
    assert n == 1 and set(params) == set(space)
