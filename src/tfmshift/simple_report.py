"""Exploratory post-hoc baselines (KNN, SVR) against the main run (professor's suggestion, 2026-12-11).

results/simple/ comes from ``run_models.py --analyses simple``: the same saved folds, fold-safe preprocessing,
Optuna budget and metrics as results/main/. This report checks that the two runs used the same folds, puts
every model in one S1 table, and tests each model against Ridge (the linear reference) with the corrected
resampled t-test on the 25 S1 folds. Not part of the confirmatory family (no Holm).
Writes results/simple/s1_summary.csv, s1_vs_ridge.csv and, when S2 is present, s2_by_period.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tfmshift import stats as st
from tfmshift.folds import load_folds
from tfmshift.report import s1_summary

TAG = "simple"
REFERENCE = "ridge"


def _check_same_folds(main_m: pd.DataFrame, simple_m: pd.DataFrame) -> None:
    if set(simple_m["folds_hash"].astype(str)) != set(main_m["folds_hash"].astype(str)):
        raise ValueError("folds hash differs between main and simple runs")
    main_s1 = set(main_m.loc[main_m["scheme"] == "S1", "fold_id"])
    for model, g in simple_m[simple_m["scheme"] == "S1"].groupby("model"):
        if len(main_s1) != 25 or set(g["fold_id"]) != main_s1:
            raise ValueError(f"{model}: expected the same 25 S1 folds as the main run; got {g['fold_id'].nunique()}")


def report_simple(root: Path) -> None:
    res = Path(root) / "results"
    main_m = pd.read_csv(res / "main" / "metrics.csv", dtype={"folds_hash": str})
    simple_m = pd.read_csv(res / TAG / "metrics.csv", dtype={"folds_hash": str})
    _check_same_folds(main_m, simple_m)
    both = pd.concat([main_m, simple_m], ignore_index=True)
    out = res / TAG

    summary = s1_summary(both)
    summary.to_csv(out / "s1_summary.csv", index=False)

    s1 = both[both["scheme"] == "S1"].pivot(index="fold_id", columns="model", values="rmse")
    folds, _ = load_folds(res / "folds.json")
    s1_folds = [f for f in folds if f.id in set(s1.index)]
    n_train = int(round(np.mean([len(f.train) for f in s1_folds])))
    n_test = int(round(np.mean([len(f.test) for f in s1_folds])))
    rows = []
    for model in summary["model"]:
        if model in (REFERENCE, "dummy"):
            continue
        d = (s1[model] - s1[REFERENCE]).to_numpy()
        t, p = st.corrected_ttest(d, n_train, n_test)
        lo, hi = st.corrected_ttest_ci(d, n_train, n_test)
        rows.append({"model": model, "reference": REFERENCE, "mean_diff_rmse": d.mean(),
                     "rel_diff_pct": 100 * d.mean() / s1[REFERENCE].mean(), "ci95_low": lo, "ci95_high": hi,
                     "t": t, "p_corrected": p, "n_folds": len(d), "n_train": n_train, "n_test": n_test,
                     "family": "exploratory"})
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "s1_vs_ridge.csv", index=False)

    s2 = both[both["scheme"] == "S2"]
    if not s2.empty and set(simple_m["scheme"]) >= {"S2"}:
        wide = s2.assign(test_period=s2["test_period"].astype(int)).pivot_table(
            index="model", columns="test_period", values="rmse")
        wide["mean"] = wide.mean(axis=1)
        wide.sort_values("mean").to_csv(out / "s2_by_period.csv")
    print(summary[["model", "rmse", "r2", "fit_seconds_mean", "predict_seconds_mean", "gpu_peak_mb_mean"]]
          .round(3).to_string(index=False))
    print(comp.round(4).to_string(index=False))


FORWARD_TAG = "simple_forward"


def _load_preds(preds_dir: Path, model: str, fold_id: str) -> pd.DataFrame:
    return pd.read_csv(preds_dir / f"{model}__{fold_id}.csv").set_index("row_id")


def report_simple_forward(root: Path, n_boot: int = 2000) -> None:
    """S4 (train on periods < p, test on p): KNN/SVR (results/simple_forward/) against results/forward/.

    Same saved S4 folds (checked by folds hash), same paired bootstrap of the RMSE difference as the S4 report,
    per test period and pooled over every S4 test row (each row is predicted once). Reference = Ridge.
    Writes results/simple_forward/s4_by_period.csv, s4_summary.csv (accuracy means over periods + cost) and
    s4_vs_ridge.csv. Exploratory (no Holm).
    """
    res = Path(root) / "results"
    fwd = pd.read_csv(res / "forward" / "metrics.csv", dtype={"folds_hash": str})
    sim = pd.read_csv(res / FORWARD_TAG / "metrics.csv", dtype={"folds_hash": str})
    if set(sim["folds_hash"].astype(str)) != set(fwd["folds_hash"].astype(str)):
        raise ValueError("folds hash differs between forward and simple_forward runs")
    fold_ids = sorted(set(fwd["fold_id"]))
    for model, g in sim.groupby("model"):
        if set(g["fold_id"]) != set(fold_ids):
            raise ValueError(f"{model}: expected the same S4 folds as the forward run")
    both = pd.concat([fwd, sim], ignore_index=True)
    out = res / FORWARD_TAG

    wide = both.assign(test_period=both["test_period"].astype(int)).pivot_table(
        index="model", columns="test_period", values="rmse")
    wide["mean"] = wide.mean(axis=1)
    wide = wide.sort_values("mean")
    wide.to_csv(out / "s4_by_period.csv")
    g = both.groupby("model")
    summary = pd.DataFrame({
        "rmse_mean_over_periods": wide["mean"],
        "mae_mean_over_periods": g["mae"].mean(),
        "r2_mean_over_periods": g["r2"].mean(),
        "fit_seconds": g["fit_seconds"].mean(),
        "predict_seconds": g["predict_seconds"].mean(),
        "gpu_peak_mb_max": g["gpu_peak_mb"].max(),
        "rmse_sd_over_periods": g["rmse"].std(ddof=1),  # dispersion across the five test periods
        "mae_sd_over_periods": g["mae"].std(ddof=1),
        "r2_sd_over_periods": g["r2"].std(ddof=1),
    }).loc[wide.index]
    summary.to_csv(out / "s4_summary.csv")

    def preds_dir(m):
        return res / (FORWARD_TAG if m in set(sim["model"]) else "forward") / "preds"

    rows = []
    models = [m for m in wide.index if m not in (REFERENCE, "dummy")]
    for model in models:
        pooled = []
        for fid in fold_ids:
            period = int(both.loc[both["fold_id"] == fid, "test_period"].iloc[0])
            a = _load_preds(preds_dir(model), model, fid)
            b = _load_preds(preds_dir(REFERENCE), REFERENCE, fid).loc[a.index]
            if not np.allclose(a["y"], b["y"]):
                raise ValueError(f"{model} {fid}: test rows differ from the reference")
            pooled.append(pd.DataFrame({"y": a["y"], "a": a["yhat"], "b": b["yhat"]}))
            d, lo, hi, p = st.paired_bootstrap(a["y"], a["yhat"], b["yhat"], n_boot=n_boot, return_p=True)
            rows.append({"model": model, "reference": REFERENCE, "period": period, "diff": d, "ci_low": lo,
                         "ci_high": hi, "p_raw": p, "n": len(a)})
        pool = pd.concat(pooled, ignore_index=True)
        d, lo, hi, p = st.paired_bootstrap(pool["y"], pool["a"], pool["b"], n_boot=n_boot, return_p=True)
        rows.append({"model": model, "reference": REFERENCE, "period": "pooled", "diff": d, "ci_low": lo,
                     "ci_high": hi, "p_raw": p, "n": len(pool)})
    tests = pd.DataFrame(rows).assign(method=f"paired bootstrap ({n_boot}), percentile 95% CI",
                                      family="exploratory")
    tests.to_csv(out / "s4_vs_ridge.csv", index=False)
    print(wide.round(3).to_string())
    print(tests[tests["period"] == "pooled"].round(4).to_string(index=False))
