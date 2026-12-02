import numpy as np
import pandas as pd
import pytest

from tfmshift import stats as st


def test_corrected_ttest_known_value():
    t, p = st.corrected_ttest(np.array([1, 2, 3, 4, 5.0]), n_train=4, n_test=1)
    assert t == pytest.approx(3 / np.sqrt((1 / 5 + 1 / 4) * 2.5))
    assert t == pytest.approx(2.828, abs=1e-3)
    assert 0 < p < 1


def test_corrected_ttest_larger_p_than_naive():
    d = np.array([0.3, 0.5, 0.1, 0.4, 0.6, 0.2, 0.35, 0.45])
    _, p_corr = st.corrected_ttest(d, n_train=80, n_test=20)
    _, p_naive = st.corrected_ttest(d, n_train=1, n_test=0)
    assert p_corr > p_naive


def test_bootstrap_ci_contains_true_diff():
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    a = y + rng.normal(scale=1.0, size=500)
    b = y + rng.normal(scale=0.5, size=500)
    diff, lo, hi = st.paired_bootstrap(y, a, b, n_boot=500, seed=42)
    true = st.rmse(y, a) - st.rmse(y, b)
    assert diff == pytest.approx(true)
    assert lo < true < hi and lo > 0
    assert st.paired_bootstrap(y, a, b, n_boot=500, seed=42) == (diff, lo, hi)


def test_bootstrap_p_small_for_clear_difference_and_large_for_none():
    rng = np.random.default_rng(1)
    y = rng.normal(size=400)
    a, b = y + rng.normal(size=400), y + rng.normal(scale=0.3, size=400)
    assert st.paired_bootstrap(y, a, b, n_boot=300, return_p=True)[3] < 0.01
    assert st.paired_bootstrap(y, a, a, n_boot=300, return_p=True)[3] == 1.0


def test_holm_monotone():
    p = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}
    adj = st.holm(p)
    ordered = [adj[k] for k in sorted(p, key=p.get)]
    assert ordered == sorted(ordered)
    assert adj["a"] == pytest.approx(0.04) and adj["c"] == pytest.approx(0.09)
    assert all(adj[k] >= p[k] and adj[k] <= 1 for k in p)
    assert st.holm({"x": 0.9, "y": 0.8}) == {"y": 1.0, "x": 1.0}


def _preds(rep=None, n=60, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"row_id": np.arange(n), "y": rng.normal(size=n)})
    df["yhat"] = df["y"] + rng.normal(size=n)
    if rep is not None:
        df["rep"] = rep
    return df


def test_delta_p_zero_when_same_preds():
    period = pd.Series(np.repeat([1, 2, 3], 20), index=np.arange(60))
    s2 = _preds()
    s1 = pd.concat([s2.assign(rep=r) for r in range(5)])
    r1 = st.rmse_s1_by_period(s1, period)
    r2 = st.rmse_by_period(s2, period)
    d = st.delta_p(pd.DataFrame({"m": r2}).T, pd.DataFrame({"m": r1}).T)
    assert np.allclose(d.to_numpy(), 0)
    y = s2["y"].to_numpy()
    diff, lo, hi = st.paired_bootstrap_delta(y, s2.yhat, s2.yhat, s2.yhat, s2.yhat, n_boot=50)
    assert diff == 0 and lo == 0 and hi == 0


def test_best_gbdt_picks_lowest_s1_mean():
    m = pd.DataFrame(
        {
            "scheme": ["S1"] * 4 + ["S2"],
            "model": ["xgboost", "lightgbm", "xgboost", "lightgbm", "catboost"],
            "rmse": [5.0, 4.0, 5.0, 4.5, 0.1],
        }
    )
    assert st.best_gbdt(m) == "lightgbm"


def test_holm_nan_propagates_and_is_excluded():
    adj = st.holm({"a": 0.01, "b": float("nan"), "c": 0.04})
    assert np.isnan(adj["b"])
    assert adj["a"] == pytest.approx(0.02) and adj["c"] == pytest.approx(0.04)


def test_delta_bootstrap_point_is_mean_of_per_rep_rmse():
    rng = np.random.default_rng(5)
    n = 80
    y = rng.normal(size=n)
    s2a, s2b = y + rng.normal(size=n), y + rng.normal(scale=0.5, size=n)
    s1a = y[:, None] + rng.normal(size=(n, 5))
    s1b = y[:, None] + rng.normal(scale=0.5, size=(n, 5))
    d, lo, hi = st.paired_bootstrap_delta(y, s2a, s1a, s2b, s1b, n_boot=200)
    da = st.rmse(y, s2a) - np.mean([st.rmse(y, s1a[:, r]) for r in range(5)])
    db = st.rmse(y, s2b) - np.mean([st.rmse(y, s1b[:, r]) for r in range(5)])
    assert d == pytest.approx(da - db)
    assert lo <= hi
    per = np.repeat([1, 2], n // 2)
    dm, _, _ = st.paired_bootstrap_delta_mean(y, per, s2a, s1a, s2b, s1b, n_boot=50)
    parts = [st.paired_bootstrap_delta(y[per == p], s2a[per == p], s1a[per == p], s2b[per == p],
                                       s1b[per == p], n_boot=50)[0] for p in (1, 2)]
    assert dm == pytest.approx(np.mean(parts))
