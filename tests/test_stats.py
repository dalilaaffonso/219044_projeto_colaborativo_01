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


# ---- TOST (equivalence), D-016: margin = practical-relevance threshold (1 PHQ point, T09)
def test_corrected_tost_known_value():
    from scipy import stats as sps
    d = np.array([1, 2, 3, 4, 5.0])
    se = np.sqrt((1 / 5 + 1 / 4) * 2.5)
    expected = max(sps.t.sf((3 + 10) / se, 4), sps.t.cdf((3 - 10) / se, 4))
    assert st.corrected_tost(d, n_train=4, n_test=1, margin=10.0) == pytest.approx(expected)


def test_corrected_tost_small_diff_is_equivalent_large_is_not():
    d = np.array([0.01, -0.02, 0.03, 0.0, -0.01, 0.02, 0.01, -0.01])
    assert st.corrected_tost(d, n_train=80, n_test=20, margin=1.0) < 0.001
    assert st.corrected_tost(d + 1.5, n_train=80, n_test=20, margin=1.0) > 0.5


def test_bootstrap_tost_p_counts_both_tails():
    boots = np.array([-0.5, -0.2, 0.0, 0.1, 0.3, 0.6, 0.9, 1.2])
    # share <= -1: 0 -> (0+1)/9 ; share >= 1: 1 -> (1+1)/9 ; TOST p = max
    assert st.bootstrap_tost_p(boots, margin=1.0) == pytest.approx(2 / 9)
    assert st.bootstrap_tost_p(boots, margin=0.1) > 0.5


def test_paired_bootstrap_returns_tost_when_margin_given():
    rng = np.random.default_rng(1)
    y = rng.normal(size=300)
    a, b = y + rng.normal(scale=0.5, size=300), y + rng.normal(scale=0.5, size=300)
    out = st.paired_bootstrap(y, a, b, n_boot=200, seed=42, return_p=True, tost_margin=1.0)
    assert len(out) == 5 and out[:4] == st.paired_bootstrap(y, a, b, 200, 42, return_p=True)
    assert out[4] == pytest.approx(1 / 201)


def test_delta_bootstraps_return_tost_when_margin_given():
    rng = np.random.default_rng(2)
    n = 120
    y, per = rng.normal(size=n), np.repeat([1, 2], n // 2)
    s2a, s2b = y + rng.normal(scale=.5, size=n), y + rng.normal(scale=.5, size=n)
    s1a, s1b = y[:, None] + rng.normal(scale=.5, size=(n, 2)), y[:, None] + rng.normal(scale=.5, size=(n, 2))
    one = st.paired_bootstrap_delta(y, s2a, s1a, s2b, s1b, 100, 42, return_p=True, tost_margin=1.0)
    mean = st.paired_bootstrap_delta_mean(y, per, s2a, s1a, s2b, s1b, 100, 42, return_p=True,
                                          tost_margin=1.0)
    assert len(one) == 5 and len(mean) == 5
    assert one[4] == pytest.approx(1 / 101) and mean[4] == pytest.approx(1 / 101)


def test_corrected_tost_matches_two_scipy_one_sided_tests_without_correction():
    from scipy import stats as sps
    d = np.array([0.3, -0.1, 0.2, 0.05, 0.15, -0.05])
    # n_test = 0 -> no correction: TOST = max of two one-sample one-sided t-tests
    p_lo = sps.ttest_1samp(d, -0.5, alternative="greater").pvalue
    p_hi = sps.ttest_1samp(d, 0.5, alternative="less").pvalue
    assert st.corrected_tost(d, n_train=1, n_test=0, margin=0.5) == pytest.approx(max(p_lo, p_hi))


def test_corrected_tost_zero_variance():
    assert st.corrected_tost(np.full(5, 0.2), 80, 20, margin=1.0) == 0.0
    assert st.corrected_tost(np.full(5, 1.0), 80, 20, margin=1.0) == 1.0


def test_tost_margin_requires_return_p():
    y = np.arange(10.0)
    with pytest.raises(ValueError):
        st.paired_bootstrap(y, y + 1, y, n_boot=10, tost_margin=1.0)


# --- B1.2 (parecer 03/12): IC 90% para a menor margem de equivalência sustentada (delta*) ---

def test_ci90_appended_and_nested_in_ci95():
    rng = np.random.default_rng(3)
    y = rng.normal(size=300)
    a, b = y + rng.normal(scale=0.5, size=300), y + rng.normal(scale=0.6, size=300)
    base = st.paired_bootstrap(y, a, b, 200, 42, return_p=True, tost_margin=1.0)
    out = st.paired_bootstrap(y, a, b, 200, 42, return_p=True, tost_margin=1.0, ci90=True)
    assert len(out) == 7 and out[:5] == base
    d, lo, hi, _, _, lo90, hi90 = out
    assert lo <= lo90 <= d <= hi90 <= hi


def test_ci90_in_delta_bootstraps():
    rng = np.random.default_rng(4)
    n = 120
    y, per = rng.normal(size=n), np.repeat([1, 2], n // 2)
    s2a, s2b = y + rng.normal(scale=.5, size=n), y + rng.normal(scale=.5, size=n)
    s1a, s1b = y[:, None] + rng.normal(scale=.5, size=(n, 2)), y[:, None] + rng.normal(scale=.5, size=(n, 2))
    one = st.paired_bootstrap_delta(y, s2a, s1a, s2b, s1b, 100, 42, return_p=True, tost_margin=1.0, ci90=True)
    mean = st.paired_bootstrap_delta_mean(y, per, s2a, s1a, s2b, s1b, 100, 42, return_p=True,
                                          tost_margin=1.0, ci90=True)
    assert len(one) == 7 and len(mean) == 7
    assert one[1] <= one[5] <= one[6] <= one[2]
