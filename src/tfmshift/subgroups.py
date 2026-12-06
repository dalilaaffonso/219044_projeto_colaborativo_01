"""Model error by demographic subgroup (exploratory, D-023): reads saved predictions, no refitting.

Per subgroup and model: n, RMSE and bias (mean of yhat - y) with percentile bootstrap CIs over persons,
and the gap RMSE(group) - RMSE(rest of the rows with a known value of the same variable).
Rows with a missing demographic value are left out of both the group and the rest.
Predictive error only: a larger error in a group is not a causal statement about the group.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

SUBGROUPS: dict[str, list[str]] = {
    "gender": ["Woman", "Man", "Anothergender"],
    "race": ["White", "Black", "Asian", "Indigenous", "Multiracial", "Otherrace"],
    "latinx": ["Latinx"],
    "sexual_orientation": ["Hetero"],
    "first_gen": ["Firstgen"],
}
_CI = ("rmse_ci_low", "rmse_ci_high", "bias_ci_low", "bias_ci_high", "gap_ci_low", "gap_ci_high")


def row_errors(preds: pd.DataFrame) -> pd.DataFrame:
    """Per (model, row_id): mean squared error `se` and mean error `err` (yhat - y) over its predictions.

    S1 has one prediction per repetition; averaging first keeps each person once in the bootstrap.
    """
    if "size" in preds and preds["size"].nunique(dropna=True) > 1:
        raise ValueError("predictions mix training sizes (sensitivity tag): run per size, not pooled")
    e = preds.assign(_err=preds["yhat"] - preds["y"])
    e["_se"] = e["_err"] ** 2
    return e.groupby(["model", "row_id"], as_index=False).agg(se=("_se", "mean"), err=("_err", "mean"))


def group_masks(demo: pd.DataFrame,
                groups: dict[str, list[str]]) -> Iterator[tuple[str, str, np.ndarray, np.ndarray]]:
    """Yield (variable, group label, in-group mask, known-value mask) aligned with `demo` rows.

    A list of several columns is one-hot (group = column == 1, known = every column non-missing);
    a single column is binary and gives two groups, `col=1` and `col=0`.
    """
    for var, cols in groups.items():
        known = demo[cols].notna().all(axis=1).to_numpy()
        if len(cols) == 1:
            c = cols[0]
            for v in (1, 0):
                yield var, f"{c}={v}", known & (demo[c] == v).to_numpy(), known
        else:
            for c in cols:
                yield var, c, known & (demo[c] == 1).to_numpy(), known


def _ci(a: np.ndarray) -> list[float]:
    return np.percentile(a, [2.5, 97.5]).tolist()


def _boot(se: np.ndarray, err: np.ndarray, se_rest: np.ndarray, n_boot: int, seed: int,
          min_n: int) -> list[float]:
    """CIs of RMSE and bias (need n >= min_n) and of the gap (needs both sides >= min_n)."""
    nan2 = [np.nan, np.nan]
    if len(se) < min_n:
        return nan2 * 3
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(se), (n_boot, len(se)))
    rmse = np.sqrt(se[i].mean(axis=1))
    out = _ci(rmse) + _ci(err[i].mean(axis=1))
    if len(se_rest) < min_n:
        return out + nan2
    j = rng.integers(0, len(se_rest), (n_boot, len(se_rest)))
    return out + _ci(rmse - np.sqrt(se_rest[j].mean(axis=1)))


def subgroup_table(errors: pd.DataFrame, demo: pd.DataFrame, groups: dict[str, list[str]] = SUBGROUPS,
                   n_boot: int = 2000, seed: int = 42, min_n: int = 10) -> pd.DataFrame:
    """One row per (model, variable, group); RMSE/bias CIs are NaN if n < min_n, the gap CI also if n_rest < min_n."""
    if demo["row_id"].duplicated().any():
        raise ValueError("demographics row_id must be unique")
    missing = set(errors["row_id"]) - set(demo["row_id"])
    if missing:
        raise ValueError(f"{len(missing)} predicted row_ids are missing from the demographics")
    rows = []
    for model, e in errors.groupby("model", sort=True):
        d = demo.merge(e, on="row_id", how="inner", validate="one_to_one")
        se, err = d["se"].to_numpy(), d["err"].to_numpy()
        for var, label, mask, known in group_masks(d, groups):
            rest = known & ~mask
            n, n_rest = int(mask.sum()), int(rest.sum())
            if n == 0:
                continue
            rmse = float(np.sqrt(se[mask].mean()))
            row = {"model": model, "variable": var, "group": label, "n": n, "n_rest": n_rest,
                   "rmse": rmse, "bias": float(err[mask].mean()),
                   "gap": rmse - float(np.sqrt(se[rest].mean())) if n_rest else np.nan}
            ci = _boot(se[mask], err[mask], se[rest], n_boot, seed, min_n)
            rows.append({**row, **dict(zip(_CI, ci))})
    out = pd.DataFrame(rows)
    out["family"] = "exploratory"
    out["method"] = f"percentile bootstrap over persons ({n_boot}), 95% CI; gap = RMSE(group) - RMSE(rest)"
    return out
