"""S4 interpretation (exploratory): permutation importance and a GAD-7 + PSS-10 only sensitivity, on the saved S4 folds."""
import numpy as np
import pandas as pd
import pytest

from tfmshift import forward_interpret as fi
from tfmshift.folds import save_folds

PERIODS = [2, 3, 4, 5, 6]


def _df_and_folds(tmp_path):
    from test_runner import _leak_folds
    from test_tuning import synth
    from tfmshift.data import GROUP, TARGET
    X, y, g = synth(120)
    df = X.copy()
    df[TARGET], df[GROUP], df["row_id"] = y, g, np.arange(120)
    fold = _leak_folds(df)["S4"]
    path = tmp_path / "results" / "forward" / "folds.json"
    path.parent.mkdir(parents=True)
    h = save_folds([fold], path)
    return df, fold, path, h


def test_reduced_run_reuses_saved_s4_folds_with_gad_and_pss_only(tmp_path, monkeypatch):
    df, fold, path, h = _df_and_folds(tmp_path)
    before = path.read_bytes()
    seen = {}
    monkeypatch.setattr(fi, "run", lambda df_, folds, h_, models, out, n, features, tag: seen.update(
        ids=[f.id for f in folds], h=h_, models=models, tag=tag, n=n, features=features))
    fi.run_forward_reduced(tmp_path, {"n_trials": 30}, None, df=df)
    assert seen == {"ids": [fold.id], "h": h, "models": ["ridge", "catboost", "tabicl_v2"], "tag": "forward_gadpss",
                    "n": 30, "features": ["GADTotal", "PSSTotal"]}
    assert path.read_bytes() == before


def test_permutation_uses_forward_tuned_params_and_writes_table(tmp_path, monkeypatch):
    df, fold, _, _ = _df_and_folds(tmp_path)
    calls = []

    def fake(model, df_, folds, metrics_path):
        calls.append((model, [f.id for f in folds], metrics_path))
        return pd.DataFrame({"feature": ["GADTotal", "PSSTotal"], "fold_id": fold.id,
                             "importance_mean": [1.0, 0.5], "importance_std": [0.1, 0.1]})

    monkeypatch.setattr(fi, "permutation_by_fold", fake)
    fi.run_forward_permutation(tmp_path, {}, df=df)
    assert [c[0] for c in calls] == ["ridge", "catboost", "tabicl_v2"]
    assert all(c[1] == [fold.id] and c[2] == tmp_path / "results" / "forward" / "metrics.csv" for c in calls)
    out = pd.read_csv(tmp_path / "results" / "forward_interpret" / "permutation.csv")
    assert set(out["model"]) == {"ridge", "catboost", "tabicl_v2"}
    assert {"feature", "fold_id", "test_period", "importance_mean", "importance_std"} <= set(out.columns)
    assert out["test_period"].eq(fold.test_period).all()


def _metrics(tag, rmse_by_model, h="h"):
    return pd.DataFrame([{"tag": tag, "model": m, "fold_id": f"S4-p{p}", "scheme": "S4", "test_period": p,
                          "rmse": r + p / 100, "folds_hash": h} for m, r in rmse_by_model.items() for p in PERIODS])


def _write_reduced(tmp_path, h_reduced="h"):
    res = tmp_path / "results"
    for tag in ("forward", "forward_gadpss"):
        (res / tag).mkdir(parents=True, exist_ok=True)
    _metrics("forward", {"ridge": 3.7, "catboost": 3.6, "tabicl_v2": 3.5, "dummy": 6.0}).to_csv(
        res / "forward" / "metrics.csv", index=False)
    _metrics("forward_gadpss", {"ridge": 3.75, "catboost": 3.7, "tabicl_v2": 3.6}, h_reduced).to_csv(
        res / "forward_gadpss" / "metrics.csv", index=False)
    return res


def test_reduced_report_compares_with_full_predictor_set(tmp_path):
    res = _write_reduced(tmp_path)
    fi.report_forward_reduced(tmp_path)
    t = pd.read_csv(res / "forward_gadpss" / "s4_reduced_vs_full.csv")
    assert list(t.columns) == ["model", "period", "rmse_full", "rmse_gad_pss", "diff"]
    assert set(t["model"]) == {"ridge", "catboost", "tabicl_v2"}  # dummy has no reduced run
    assert set(t["period"].astype(str)) == {*(str(p) for p in PERIODS), "mean"}
    row = t[(t["model"] == "ridge") & (t["period"].astype(str) == "mean")].iloc[0]
    assert row["rmse_full"] == pytest.approx(3.74)
    assert row["diff"] == pytest.approx(0.05)


def test_reduced_report_rejects_other_folds(tmp_path):
    _write_reduced(tmp_path, h_reduced="other")
    with pytest.raises(ValueError, match="folds hash"):
        fi.report_forward_reduced(tmp_path)


def test_permutation_summary_ranks_features_within_model(tmp_path):
    d = tmp_path / "results" / "forward_interpret"
    d.mkdir(parents=True)
    rows = [{"model": m, "feature": f, "fold_id": f"S4-p{p}", "test_period": p, "importance_mean": v + p / 100,
             "importance_std": 0.0}
            for m in ("ridge", "tabicl_v2") for f, v in (("GADTotal", 2.0), ("PSSTotal", 1.0), ("Age", 0.0))
            for p in PERIODS]
    pd.DataFrame(rows).to_csv(d / "permutation.csv", index=False)
    fi.report_forward_permutation(tmp_path)
    s = pd.read_csv(d / "permutation_summary.csv")
    assert list(s.columns) == ["model", "feature", "importance_mean_over_periods", "importance_min", "importance_max",
                               "rank"]
    r = s[s["model"] == "ridge"].sort_values("rank")
    assert list(r["feature"]) == ["GADTotal", "PSSTotal", "Age"]
    assert r.iloc[0]["importance_mean_over_periods"] == pytest.approx(2.04)
    assert r.iloc[0]["importance_min"] == pytest.approx(2.02)
