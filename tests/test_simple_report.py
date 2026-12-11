import json

import numpy as np
import pandas as pd
import pytest

from tfmshift.simple_report import report_simple


def _setup(tmp_path, simple_hash="h", drop_fold=False):
    res = tmp_path / "results"
    (res / "main").mkdir(parents=True)
    (res / "simple").mkdir(parents=True)
    rng = np.random.default_rng(0)
    folds, rows_main, rows_simple = [], [], []
    for r in range(5):
        for k in range(5):
            fid = f"S1-r{r}-k{k}"
            folds.append({"id": fid, "scheme": "S1", "train": list(range(80)), "test": list(range(80, 100)),
                          "rep": r, "test_period": None})
            base = 3.6 + rng.normal(0, 0.05)
            for m, off in [("ridge", 0.0), ("tabicl_v2", -0.03), ("catboost", -0.01), ("dummy", 2.3)]:
                rows_main.append({"tag": "main", "model": m, "fold_id": fid, "scheme": "S1", "rmse": base + off,
                                  "mae": 2.8, "r2": 0.6, "fit_seconds": 1.0, "predict_seconds": 0.1,
                                  "gpu_peak_mb": 0.0, "n_trials": 30, "test_period": None, "folds_hash": "h"})
            for m, off in [("knn", 0.2), ("svr", 0.05)]:
                if drop_fold and fid == "S1-r0-k0":
                    continue
                rows_simple.append({"tag": "simple", "model": m, "fold_id": fid, "scheme": "S1",
                                    "rmse": base + off, "mae": 2.9, "r2": 0.58, "fit_seconds": 2.0,
                                    "predict_seconds": 0.2, "gpu_peak_mb": 0.0, "n_trials": 30, "test_period": None,
                                    "folds_hash": simple_hash})
    pd.DataFrame(rows_main).to_csv(res / "main" / "metrics.csv", index=False)
    pd.DataFrame(rows_simple).to_csv(res / "simple" / "metrics.csv", index=False)
    (res / "folds.json").write_text(json.dumps(folds))
    return res


def test_report_writes_summary_and_comparisons(tmp_path):
    res = _setup(tmp_path)
    report_simple(tmp_path)
    summary = pd.read_csv(res / "simple" / "s1_summary.csv")
    assert {"knn", "svr", "ridge", "tabicl_v2", "catboost", "dummy"} <= set(summary["model"])
    comp = pd.read_csv(res / "simple" / "s1_vs_ridge.csv")
    knn = comp[comp["model"] == "knn"].iloc[0]
    assert knn["mean_diff_rmse"] == pytest.approx(0.2)
    assert knn["reference"] == "ridge"
    assert "ridge" not in set(comp["model"])
    assert comp["family"].eq("exploratory").all()


def test_report_rejects_other_folds_hash(tmp_path):
    _setup(tmp_path, simple_hash="other")
    with pytest.raises(ValueError, match="folds hash"):
        report_simple(tmp_path)


def test_report_rejects_missing_folds(tmp_path):
    _setup(tmp_path, drop_fold=True)
    with pytest.raises(ValueError, match="same 25 S1 folds"):
        report_simple(tmp_path)
