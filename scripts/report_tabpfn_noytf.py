"""Exploratory sensitivity: TabPFN v2 without its internal target power transform (S1 only).

Compares tabpfn_v2_noytf (tag sens_tabpfn_noytf) with tabpfn_v2 and the best GBDT of the main run on the
same 25 S1 folds. Not part of the confirmatory family (no Holm). Writes
results/sens_tabpfn_noytf/summary.csv and comparisons.csv.

Usage: uv run python scripts/report_tabpfn_noytf.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from tfmshift import stats as st
from tfmshift.folds import load_folds

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAG = "sens_tabpfn_noytf"
SENS = "tabpfn_v2_noytf"


def _bias(preds_dir: Path, model: str, fold_ids: list[str]) -> pd.Series:
    out = {}
    for fid in fold_ids:
        p = pd.read_csv(preds_dir / f"{model}__{fid}.csv")
        out[fid] = float((p["yhat"] - p["y"]).mean())
    return pd.Series(out)


def main() -> None:
    main_m = pd.read_csv(RES / "main" / "metrics.csv")
    sens_m = pd.read_csv(RES / TAG / "metrics.csv")
    main_s1 = main_m[main_m["scheme"] == "S1"]
    fold_ids = sorted(sens_m["fold_id"])
    if len(fold_ids) != 25 or set(fold_ids) != set(main_s1["fold_id"]):
        raise SystemExit(f"expected the same 25 S1 folds; got {len(fold_ids)}")
    if set(sens_m["folds_hash"]) != set(main_s1["folds_hash"]):
        raise SystemExit("folds hash differs between main and sensitivity runs")

    control = st.best_gbdt(main_m)
    rmse = main_s1.pivot(index="fold_id", columns="model", values="rmse")[["tabpfn_v2", control]]
    rmse[SENS] = sens_m.set_index("fold_id")["rmse"]
    rmse = rmse.loc[fold_ids]

    folds, _ = load_folds(RES / "folds.json")
    s1 = [f for f in folds if f.id in fold_ids]
    n_train = int(round(np.mean([len(f.train) for f in s1])))
    n_test = int(round(np.mean([len(f.test) for f in s1])))

    bias = pd.DataFrame({
        "tabpfn_v2": _bias(RES / "main" / "preds", "tabpfn_v2", fold_ids),
        control: _bias(RES / "main" / "preds", control, fold_ids),
        SENS: _bias(RES / TAG / "preds", SENS, fold_ids),
    })
    summary = pd.DataFrame({"rmse_mean": rmse.mean(), "rmse_sd": rmse.std(ddof=1),
                            "bias_mean": bias.mean(), "bias_min": bias.min(), "bias_max": bias.max()})

    rows = []
    for ref in ("tabpfn_v2", control):
        d = (rmse[SENS] - rmse[ref]).to_numpy()
        t, p = st.corrected_ttest(d, n_train, n_test)
        lo, hi = st.corrected_ttest_ci(d, n_train, n_test)
        rows.append({"model": SENS, "reference": ref, "mean_diff_rmse": d.mean(), "ci95_low": lo,
                     "ci95_high": hi, "t": t, "p_uncorrected": p, "n_folds": len(d),
                     "n_train": n_train, "n_test": n_test})
    comp = pd.DataFrame(rows)

    out = RES / TAG
    summary.to_csv(out / "summary.csv", index_label="model")
    comp.to_csv(out / "comparisons.csv", index=False)
    print(summary.round(3).to_string())
    print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
