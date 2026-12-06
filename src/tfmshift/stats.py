"""Pure statistics: corrected t-test, paired bootstrap, Holm, delta_p, ranks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

GBDTS = ("xgboost", "lightgbm", "catboost")
TFMS = ("tabpfn_v2", "tabicl_v2")


def corrected_ttest(diffs: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test; returns (t, two-sided p), df = J-1."""
    d = np.asarray(diffs, dtype=float)
    j = len(d)
    var = d.var(ddof=1)
    se = np.sqrt((1.0 / j + n_test / n_train) * var)
    if se == 0:
        return (0.0, 1.0) if d.mean() == 0 else (float(np.sign(d.mean()) * np.inf), 0.0)
    t = d.mean() / se
    return float(t), float(2 * stats.t.sf(abs(t), j - 1))


def corrected_ttest_ci(diffs: np.ndarray, n_train: int, n_test: int, level: float = 0.95):
    """t-based CI of the mean difference using the corrected standard error."""
    d = np.asarray(diffs, dtype=float)
    j = len(d)
    se = np.sqrt((1.0 / j + n_test / n_train) * d.var(ddof=1))
    q = stats.t.ppf(0.5 + level / 2, j - 1)
    return float(d.mean() - q * se), float(d.mean() + q * se)


def corrected_tost(diffs: np.ndarray, n_train: int, n_test: int, margin: float) -> float:
    """Two one-sided tests (equivalence within +/-margin) with the corrected standard error.

    p = max(P(T >= (mean + margin)/se), P(T <= (mean - margin)/se)), T ~ t(J-1); small p means the
    mean difference lies inside (-margin, margin).
    """
    d = np.asarray(diffs, dtype=float)
    j = len(d)
    se = np.sqrt((1.0 / j + n_test / n_train) * d.var(ddof=1))
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    lower = stats.t.sf((d.mean() + margin) / se, j - 1)
    upper = stats.t.cdf((d.mean() - margin) / se, j - 1)
    return float(max(lower, upper))


def bootstrap_tost_p(boots: np.ndarray, margin: float) -> float:
    """Bootstrap TOST p: max of the (+1 smoothed) shares at or beyond -margin and +margin."""
    boots = np.asarray(boots, dtype=float)
    n = len(boots)
    lower = (np.sum(boots <= -margin) + 1) / (n + 1)
    upper = (np.sum(boots >= margin) + 1) / (n + 1)
    return float(min(1.0, max(lower, upper)))


def rmse(y, yhat) -> float:
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def _boot_index(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _boot_rmse(sq: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.sqrt(sq[idx].mean(axis=1))


def _summarize(point: float, boots: np.ndarray, return_p: bool, tost_margin: float | None = None,
               ci90: bool = False):
    if tost_margin is not None and not return_p:
        raise ValueError("tost_margin requires return_p=True (fixed tuple layout: d, lo, hi, p, p_tost)")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out = [float(point), float(lo), float(hi)]
    if return_p:
        n = len(boots)
        tail = min(np.sum(boots <= 0), np.sum(boots >= 0))
        out.append(float(min(1.0, 2 * (tail + 1) / (n + 1))))
    if tost_margin is not None:
        out.append(bootstrap_tost_p(boots, tost_margin))
    if ci90:  # appended last: 90% percentile CI, for the smallest supported equivalence margin (delta*)
        out += [float(v) for v in np.percentile(boots, [5, 95])]
    return tuple(out)


def paired_bootstrap(y, a, b, n_boot: int = 2000, seed: int = 42, return_p: bool = False,
                     tost_margin: float | None = None, ci90: bool = False):
    """RMSE(a) - RMSE(b) with a percentile 95% CI; rows resampled with replacement.

    With return_p=True a fourth value is returned: a two-sided bootstrap p
    (2 * min tail share of the resampled differences on each side of 0, with +1 smoothing).
    With tost_margin a value is appended: the bootstrap TOST p for equivalence within +/-margin.
    With ci90 the 90% percentile CI (low, high) is appended last.
    """
    y, a, b = (np.asarray(v, dtype=float) for v in (y, a, b))
    sq_a, sq_b = (y - a) ** 2, (y - b) ** 2
    idx = _boot_index(len(y), n_boot, seed)
    boots = _boot_rmse(sq_a, idx) - _boot_rmse(sq_b, idx)
    point = np.sqrt(sq_a.mean()) - np.sqrt(sq_b.mean())
    return _summarize(point, boots, return_p, tost_margin, ci90)


def _delta_boot(y, s2_a, s1_a, s2_b, s1_b, idx):
    """(point, boots) of Delta_p(a) - Delta_p(b) on the rows `y` for the resample `idx`.

    Delta(m) = RMSE(y, s2_m) - mean over reps r of RMSE(y, s1_m[:, r]); the RMSE of each
    rep is taken on the resampled rows (same idx for every rep, model and scheme).
    """
    y = np.asarray(y, dtype=float)

    def delta(s2, s1):
        s1 = np.asarray(s1, dtype=float).reshape(len(y), -1)
        sq2 = (y - np.asarray(s2, dtype=float)) ** 2
        sq1 = (y[:, None] - s1) ** 2
        point = np.sqrt(sq2.mean()) - np.sqrt(sq1.mean(axis=0)).mean()
        boot = _boot_rmse(sq2, idx) - np.mean([_boot_rmse(sq1[:, r], idx) for r in range(sq1.shape[1])], axis=0)
        return point, boot

    (pa, ba), (pb, bb) = delta(s2_a, s1_a), delta(s2_b, s1_b)
    return pa - pb, ba - bb


def paired_bootstrap_delta(
    y, s2_a, s1_a, s2_b, s1_b, n_boot: int = 2000, seed: int = 42, return_p: bool = False,
    tost_margin: float | None = None, ci90: bool = False,
):
    """Delta_p(a) - Delta_p(b) on the rows of one period, one shared row resample.

    s1_* have shape (n_rows, n_reps) (1-D = one rep); the estimand is the one of delta_p.csv:
    RMSE_S2(p) - mean over the S1 reps of the per-rep RMSE on the period-p rows.
    """
    idx = _boot_index(len(np.asarray(y)), n_boot, seed)
    point, boots = _delta_boot(y, s2_a, s1_a, s2_b, s1_b, idx)
    return _summarize(point, boots, return_p, tost_margin, ci90)


def paired_bootstrap_delta_mean(
    y, period, s2_a, s1_a, s2_b, s1_b, n_boot: int = 2000, seed: int = 42,
    return_p: bool = False, tost_margin: float | None = None, ci90: bool = False,
):
    """Mean over periods of [Delta_p(a) - Delta_p(b)]; rows resampled within each period.

    Period k uses the stream seed + k, so draw j of every period is paired across models.
    """
    y, period = np.asarray(y, dtype=float), np.asarray(period)
    s1_a, s1_b = (np.asarray(v, dtype=float).reshape(len(y), -1) for v in (s1_a, s1_b))
    s2_a, s2_b = np.asarray(s2_a, dtype=float), np.asarray(s2_b, dtype=float)
    points, boots = [], []
    for k, p in enumerate(np.unique(period)):
        sel = period == p
        idx = _boot_index(int(sel.sum()), n_boot, seed + k)
        pt, bt = _delta_boot(y[sel], s2_a[sel], s1_a[sel], s2_b[sel], s1_b[sel], idx)
        points.append(pt)
        boots.append(bt)
    return _summarize(float(np.mean(points)), np.mean(boots, axis=0), return_p, tost_margin, ci90)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1); NaN is propagated and excluded."""
    valid = {k: v for k, v in pvals.items() if not np.isnan(v)}
    order = sorted(valid, key=valid.get)
    m, running = len(order), 0.0
    out = {k: float("nan") for k in pvals}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * valid[k]))
        out[k] = running
    return out


def best_gbdt(metrics: pd.DataFrame) -> str:
    """GBDT with the lowest mean S1 RMSE."""
    s1 = metrics[(metrics["scheme"] == "S1") & metrics["model"].isin(GBDTS)]
    if s1.empty:
        raise ValueError("no S1 rows for any GBDT in metrics")
    return str(s1.groupby("model")["rmse"].mean().idxmin())


def rmse_by_period(preds: pd.DataFrame, period_of_row: pd.Series) -> pd.Series:
    """RMSE of a prediction frame (row_id, y, yhat) per period."""
    per = preds["row_id"].map(period_of_row)
    sq = (preds["y"] - preds["yhat"]) ** 2
    return np.sqrt(sq.groupby(per).mean())


def rmse_s1_by_period(preds_s1: pd.DataFrame, period_of_row: pd.Series) -> pd.Series:
    """Mean over the S1 repetitions (column 'rep') of the RMSE restricted to each period."""
    if "rep" not in preds_s1:
        return rmse_by_period(preds_s1, period_of_row)
    per_rep = [rmse_by_period(g, period_of_row) for _, g in preds_s1.groupby("rep")]
    return pd.concat(per_rep, axis=1).mean(axis=1)


def delta_p(rmse_s2: pd.DataFrame, rmse_s1: pd.DataFrame) -> pd.DataFrame:
    """Delta_p = RMSE_S2(p) - RMSE_S1(p); both inputs are model x period."""
    return rmse_s2 - rmse_s1.reindex(index=rmse_s2.index, columns=rmse_s2.columns)


def mean_ranks(rmse_wide: pd.DataFrame) -> tuple[pd.Series, float, float]:
    """Descriptive: mean rank per model (1 = best), Friedman statistic and p (folds = blocks)."""
    ranks = rmse_wide.rank(axis=1)
    stat, p = stats.friedmanchisquare(*[rmse_wide[c].to_numpy() for c in rmse_wide.columns])
    return ranks.mean().sort_values(), float(stat), float(p)
