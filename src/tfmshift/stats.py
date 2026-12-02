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


def rmse(y, yhat) -> float:
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def _boot_index(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _boot_rmse(sq: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.sqrt(sq[idx].mean(axis=1))


def _summarize(point: float, boots: np.ndarray, return_p: bool):
    lo, hi = np.percentile(boots, [2.5, 97.5])
    if not return_p:
        return float(point), float(lo), float(hi)
    n = len(boots)
    tail = min(np.sum(boots <= 0), np.sum(boots >= 0))
    return float(point), float(lo), float(hi), float(min(1.0, 2 * (tail + 1) / (n + 1)))


def paired_bootstrap(y, a, b, n_boot: int = 2000, seed: int = 42, return_p: bool = False):
    """RMSE(a) - RMSE(b) with a percentile 95% CI; rows resampled with replacement.

    With return_p=True a fourth value is returned: a two-sided bootstrap p
    (2 * min tail share of the resampled differences on each side of 0, with +1 smoothing).
    """
    y, a, b = (np.asarray(v, dtype=float) for v in (y, a, b))
    sq_a, sq_b = (y - a) ** 2, (y - b) ** 2
    idx = _boot_index(len(y), n_boot, seed)
    boots = _boot_rmse(sq_a, idx) - _boot_rmse(sq_b, idx)
    point = np.sqrt(sq_a.mean()) - np.sqrt(sq_b.mean())
    return _summarize(point, boots, return_p)


def paired_bootstrap_delta(
    y, s2_a, s1_a, s2_b, s1_b, n_boot: int = 2000, seed: int = 42, return_p: bool = False
):
    """Delta_p(a) - Delta_p(b) on the rows of one period, one shared row resample.

    Delta(m) = RMSE(y, s2_m) - RMSE(y, s1_m), where s1_m is the S1 prediction averaged over
    the 5 repetitions per row (the bootstrap works at row level).
    """
    y = np.asarray(y, dtype=float)
    sq = [(y - np.asarray(v, dtype=float)) ** 2 for v in (s2_a, s1_a, s2_b, s1_b)]
    idx = _boot_index(len(y), n_boot, seed)
    r = [_boot_rmse(s, idx) for s in sq]
    boots = (r[0] - r[1]) - (r[2] - r[3])
    m = [np.sqrt(s.mean()) for s in sq]
    return _summarize((m[0] - m[1]) - (m[2] - m[3]), boots, return_p)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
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
