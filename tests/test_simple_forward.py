"""S4 (expanding window) part of the post-hoc KNN/SVR analysis: same folds and tests as results/forward/."""
import numpy as np
import pandas as pd
import pytest

from tfmshift.simple_report import report_simple_forward

PERIODS = [2, 3, 4, 5, 6]


def _setup(tmp_path, simple_hash="h"):
    res = tmp_path / "results"
    rng = np.random.default_rng(0)
    for tag in ("forward", "simple_forward"):
        (res / tag / "preds").mkdir(parents=True)
    rows_f, rows_s = [], []
    for p in PERIODS:
        fid = f"S4-p{p}"
        y = rng.integers(0, 25, 200).astype(float)
        noise = rng.normal(0, 3.5, 200)
        offsets = {"ridge": 0.0, "tabicl_v2": -0.5, "catboost": 0.0, "dummy": 3.0, "knn": 1.0, "svr": 0.0}
        for m, sd in offsets.items():
            yhat = y + noise * (1 + sd / 10)
            tag = "simple_forward" if m in ("knn", "svr") else "forward"
            pd.DataFrame({"row_id": np.arange(200) + 1000 * p, "y": y, "yhat": yhat}).to_csv(
                res / tag / "preds" / f"{m}__{fid}.csv", index=False)
            row = {"tag": tag, "model": m, "fold_id": fid, "scheme": "S4", "test_period": p,
                   "rmse": float(np.sqrt(np.mean((y - yhat) ** 2))), "mae": 1.0, "r2": 0.5, "fit_seconds": 1.0,
                   "predict_seconds": 0.1, "gpu_peak_mb": 0.0, "n_trials": 30,
                   "folds_hash": simple_hash if tag == "simple_forward" else "h"}
            (rows_s if tag == "simple_forward" else rows_f).append(row)
    pd.DataFrame(rows_f).to_csv(res / "forward" / "metrics.csv", index=False)
    pd.DataFrame(rows_s).to_csv(res / "simple_forward" / "metrics.csv", index=False)
    return res


def test_forward_report_tables(tmp_path):
    res = _setup(tmp_path)
    report_simple_forward(tmp_path, n_boot=200)
    wide = pd.read_csv(res / "simple_forward" / "s4_by_period.csv", index_col=0)
    assert {"knn", "svr", "ridge", "tabicl_v2"} <= set(wide.index)
    assert list(wide.columns) == [str(p) for p in PERIODS] + ["mean"]
    tests = pd.read_csv(res / "simple_forward" / "s4_vs_ridge.csv")
    assert set(tests["period"].astype(str)) == {*(str(p) for p in PERIODS), "pooled"}
    assert "ridge" not in set(tests["model"]) and "dummy" not in set(tests["model"])
    knn_pooled = tests[(tests["model"] == "knn") & (tests["period"].astype(str) == "pooled")].iloc[0]
    assert knn_pooled["diff"] > 0 and knn_pooled["n"] == 1000
    tab = tests[(tests["model"] == "tabicl_v2") & (tests["period"].astype(str) == "pooled")].iloc[0]
    assert tab["diff"] < 0
    assert tests["family"].eq("exploratory").all()
    summary = pd.read_csv(res / "simple_forward" / "s4_summary.csv", index_col=0)
    for col in ("rmse_mean_over_periods", "mae_mean_over_periods", "r2_mean_over_periods",
                "fit_seconds", "predict_seconds", "gpu_peak_mb_max"):
        assert col in summary.columns
    assert summary.loc["knn", "mae_mean_over_periods"] == pytest.approx(1.0)
    for col in ("rmse_sd_over_periods", "mae_sd_over_periods", "r2_sd_over_periods"):
        assert col in summary.columns
    knn_rmse = [float(wide.loc["knn", str(p)]) for p in PERIODS]
    assert summary.loc["knn", "rmse_sd_over_periods"] == pytest.approx(np.std(knn_rmse, ddof=1), abs=1e-3)
    assert summary.loc["knn", "mae_sd_over_periods"] == pytest.approx(0.0)


def test_forward_report_rejects_other_folds_hash(tmp_path):
    _setup(tmp_path, simple_hash="other")
    with pytest.raises(ValueError, match="folds hash"):
        report_simple_forward(tmp_path, n_boot=50)


def test_run_simple_forward_reuses_saved_s4_folds(tmp_path, monkeypatch):
    """KNN/SVR on S4 must use results/forward/folds.json as saved (same hash), never regenerate it."""
    from test_runner import _leak_folds
    from test_tuning import synth
    from tfmshift import sensitivity
    from tfmshift.data import GROUP, TARGET
    from tfmshift.folds import save_folds
    X, y, g = synth(120)
    df = X.copy()
    df[TARGET], df[GROUP], df["row_id"] = y, g, np.arange(120)
    fold = _leak_folds(df)["S4"]
    path = tmp_path / "results" / "forward" / "folds.json"
    path.parent.mkdir(parents=True)
    h = save_folds([fold], path)
    before = path.read_bytes()
    seen = {}
    monkeypatch.setattr(sensitivity, "run", lambda df_, folds, h_, models, out, n, tag: seen.update(
        ids=[f.id for f in folds], h=h_, models=models, tag=tag, n=n))
    sensitivity.run_simple_forward(tmp_path, {"n_trials": 30}, None, df=df)
    assert seen == {"ids": ["S4-p4"], "h": h, "models": ["knn", "svr"], "tag": "simple_forward", "n": 30}
    assert path.read_bytes() == before
