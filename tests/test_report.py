import zlib

import numpy as np
import pandas as pd
import pytest

from tfmshift.report import build_report, parse_size_seed

N = 60
MODELS = {"dummy": 3.0, "xgboost": 1.0, "tabpfn_v2": 0.8}  # noise scale per model


def _period():
    return pd.Series(np.repeat([1, 2, 3], N // 3), index=np.arange(N))


def _fold_defs(sens=False):
    per = _period().to_numpy()
    folds = []
    if not sens:
        for r in range(2):
            ids = np.random.default_rng(r).permutation(N)
            for k in range(3):
                folds.append((f"S1-r{r}-k{k}", "S1", np.nan, ids[k::3]))
        for p in (2, 3):
            folds.append((f"S3-p{p}", "S3", p, np.where(per == p)[0]))
    for p in (1, 2, 3):
        fid = f"S2-p{p}-n30-s0" if sens else f"S2-p{p}"
        folds.append((fid, "S2", p, np.where(per == p)[0]))
    return folds


def _write_tag(root, tag, sens=False, models=None):
    y = np.random.default_rng(99).normal(8, 4, N)
    (root / tag / "preds").mkdir(parents=True)
    rows = []
    for mi, (model, scale) in enumerate((models or MODELS).items()):
        for fid, scheme, p, test in _fold_defs(sens):
            rng = np.random.default_rng(zlib.crc32(f"{model}{fid}".encode()))
            yhat = y[test] + rng.normal(scale=scale, size=len(test))
            frame = pd.DataFrame({"row_id": test, "y": y[test], "yhat": yhat})
            if model == "tabpfn_v2":  # rows deliberately out of file order between models
                frame = frame.sample(frac=1, random_state=3)
            frame.to_csv(
                root / tag / "preds" / f"{model}__{fid}.csv", index=False)
            rmse = float(np.sqrt(np.mean((y[test] - yhat) ** 2)))
            rows.append({"tag": tag, "model": model, "fold_id": fid, "scheme": scheme,
                         "test_period": p, "rmse": rmse, "mae": rmse, "r2": 0.1,
                         "fit_seconds": 1.0, "predict_seconds": 0.1, "gpu_peak_mb": 0.0,
                         "n_trials": 2, "params_json": "{}", "folds_hash": "h"})
    pd.DataFrame(rows).to_csv(root / tag / "metrics.csv", index=False)


def test_parse_size_seed():
    assert parse_size_seed("S2-p3-n500-s2") == (500.0, 2.0)
    assert all(np.isnan(parse_size_seed("S2-p3")))


def test_full_report(tmp_path):
    _write_tag(tmp_path, "main")
    tabs = build_report("main", tmp_path, _period(), "main", n_boot=100)
    tdir = tmp_path / "main"
    for name in ("s1_summary", "s2_by_period", "s3_by_period", "delta_p", "tests",
                 "s2_tests_by_period", "delta_p_tests", "mean_ranks"):
        assert (tdir / "tables" / f"{name}.csv").exists(), name
    for fig in ("rmse_s2_by_period", "rmse_s3_by_period", "delta_p", "mean_ranks"):
        assert (tdir / "figures" / f"{fig}.png").exists(), fig
    t = pd.read_csv(tdir / "tables" / "tests.csv")
    assert {"p_holm", "p_raw", "practically_relevant", "ci_low", "ci_high"} <= set(t.columns)
    assert set(t["scheme"]) == {"S1", "S2"} and (t["control"] == "xgboost").all()
    conf = t[t["family"] == "confirmatory"]  # only S1 in tests.csv
    assert set(conf["scheme"]) == {"S1"}
    assert (conf["p_holm"] >= conf["p_raw"]).all() and (conf["p_holm"] <= 1).all()
    assert list(tabs["s2_by_period"].columns) == [1, 2, 3, "mean"]


def test_sensitivity_tag_uses_reference_control(tmp_path):
    _write_tag(tmp_path, "main")
    _write_tag(tmp_path, "sens1", sens=True)
    build_report("sens1", tmp_path, _period(), "main", n_boot=100)
    tdir = tmp_path / "sens1"
    assert (tdir / "tables" / "s2_by_size.csv").exists()
    assert (tdir / "figures" / "learning_curve.png").exists()
    assert not (tdir / "tables" / "s1_summary.csv").exists()
    t = pd.read_csv(tdir / "tables" / "tests.csv")
    assert (t["control"] == "xgboost").all() and (t["size"] == 30).all()


def test_delta_p_tests_match_delta_p_table(tmp_path):
    _write_tag(tmp_path, "main")
    build_report("main", tmp_path, _period(), "main", n_boot=100)
    tb = tmp_path / "main" / "tables"
    dp = pd.read_csv(tb / "delta_p.csv", index_col=0)
    dt = pd.read_csv(tb / "delta_p_tests.csv", dtype={"period": str})
    per = dt[dt["period"] != "mean"]
    for r in per.itertuples():
        expect = dp.loc[r.model, r.period] - dp.loc[r.control, r.period]
        assert r.diff == pytest.approx(expect, abs=1e-9)
        assert r.ci_low <= r.ci_high
    mean = dt[dt["period"] == "mean"]
    assert list(mean["model"]) == ["tabpfn_v2"] and (mean["estimand"] == "H2_mean").all()
    expect = (dp.loc["tabpfn_v2"] - dp.loc["xgboost"]).mean()
    assert mean["diff"].iloc[0] == pytest.approx(expect, abs=1e-9)
    assert {"p_holm", "practically_relevant", "method"} <= set(dt.columns)


def test_missing_control_raises(tmp_path):
    _write_tag(tmp_path, "main")
    _write_tag(tmp_path, "sens1", sens=True)
    m = pd.read_csv(tmp_path / "sens1" / "metrics.csv")
    m[m["model"] != "xgboost"].to_csv(tmp_path / "sens1" / "metrics.csv", index=False)
    with pytest.raises(ValueError, match="control xgboost"):
        build_report("sens1", tmp_path, _period(), "main", n_boot=50)


def test_size_tag_warns_about_skipped_delta(tmp_path):
    _write_tag(tmp_path, "main")
    m = pd.read_csv(tmp_path / "main" / "metrics.csv")
    m.loc[m["scheme"] == "S2", "fold_id"] += "-n30-s0"
    m.to_csv(tmp_path / "main" / "metrics.csv", index=False)
    for f in (tmp_path / "main" / "preds").glob("*__S2-*.csv"):
        f.rename(f.with_name(f.stem + "-n30-s0.csv"))
    with pytest.warns(UserWarning, match="delta_p table/tests skipped"):
        build_report("main", tmp_path, _period(), "main", n_boot=50)


def test_incomplete_s1_folds_warn(tmp_path):
    _write_tag(tmp_path, "main")
    m = pd.read_csv(tmp_path / "main" / "metrics.csv")
    drop = (m["model"] == "tabpfn_v2") & (m["fold_id"] == "S1-r0-k0")
    m[~drop].to_csv(tmp_path / "main" / "metrics.csv", index=False)
    with pytest.warns(UserWarning, match="J reduced"):
        build_report("main", tmp_path, _period(), "main", n_boot=50)


def test_period_coverage_checked(tmp_path):
    _write_tag(tmp_path, "main")
    with pytest.raises(ValueError, match="period_of_row misses"):
        build_report("main", tmp_path, _period().iloc[:-5], "main", n_boot=50)


def test_sens_learning_curve_includes_full_level(tmp_path):
    _write_tag(tmp_path, "main")
    _write_tag(tmp_path, "sens1", sens=True)
    before = (tmp_path / "sens1" / "metrics.csv").read_bytes()
    tabs = build_report("sens1", tmp_path, _period(), "main", n_boot=100)
    t = pd.read_csv(tmp_path / "sens1" / "tables" / "s2_by_size.csv", index_col=0)
    n_full = float(round(np.mean([N - (_period() == p).sum() for p in (1, 2, 3)])))
    assert set(t.index) == set(MODELS) and list(t.columns) == ["30.0", str(n_full)]
    assert t.notna().all().all()
    tests = pd.read_csv(tmp_path / "sens1" / "tables" / "tests.csv")
    assert (tests["size"] == 30).all()  # bootstrap tests unaffected by the full level
    assert (tmp_path / "sens1" / "metrics.csv").read_bytes() == before


BIG = {"dummy": 3.0, "xgboost": 1.0, "lightgbm": 1.1, "catboost": 1.2, "ridge": 1.6, "rf": 1.4,
       "tabpfn_v2": 0.8, "tabicl_v2": 0.9}


def _holm2(p):
    lo, hi = sorted(p)
    return {lo: min(1.0, 2 * lo), hi: max(min(1.0, 2 * lo), min(1.0, hi))}


def _check_family(grp):
    """Holm family = the 2 TFMs only; others keep p_raw and NaN p_holm, labelled exploratory."""
    conf = grp[grp["model"].isin(["tabpfn_v2", "tabicl_v2"])]
    assert len(conf) == 2 and (conf["family"] == "confirmatory").all()
    p = dict(zip(conf["model"], conf["p_raw"]))
    lo, hi = sorted(p.values())
    expect = {lo: min(1.0, 2 * lo), hi: max(min(1.0, 2 * lo), min(1.0, hi))}
    for r in conf.itertuples():
        assert r.p_holm == pytest.approx(expect[r.p_raw])
    other = grp[~grp["model"].isin(["tabpfn_v2", "tabicl_v2"])]
    assert len(other) >= 2 and other["p_holm"].isna().all()
    assert (other["family"] == "exploratory").all()


def test_holm_family_is_the_two_tfms(tmp_path):
    _write_tag(tmp_path, "main", models=BIG)
    build_report("main", tmp_path, _period(), "main", n_boot=100)
    tb = tmp_path / "main" / "tables"
    t = pd.read_csv(tb / "tests.csv")
    _check_family(t[t["scheme"] == "S1"])
    # confirmatory = S1 and H2_mean only; pooled and per-period S2 are exploratory
    s2 = t[t["scheme"] == "S2"]
    assert (s2["family"] == "exploratory").all() and s2["p_holm"].isna().all()
    bp = pd.read_csv(tb / "s2_tests_by_period.csv")
    assert (bp["family"] == "exploratory").all() and bp["p_holm"].isna().all()
    dt = pd.read_csv(tb / "delta_p_tests.csv", dtype={"period": str})
    h2 = dt[dt["estimand"] == "H2_mean"]
    assert len(h2) == 2 and h2["p_holm"].notna().all() and (h2["family"] == "confirmatory").all()
    per = dt[dt["estimand"] == "per_period"]
    assert (per["family"] == "exploratory").all() and per["p_holm"].isna().all()


def test_tests_by_control_and_control_override(tmp_path):
    _write_tag(tmp_path, "main", models=BIG)
    tabs = build_report("main", tmp_path, _period(), "main", n_boot=100)
    tc = pd.read_csv(tmp_path / "main" / "tables" / "tests_by_control.csv")
    assert set(tc["control"]) == {"xgboost", "lightgbm", "catboost"}
    assert set(tc["model"]) == {"tabpfn_v2", "tabicl_v2"}
    assert {"S1", "S2", "H2_mean"} <= set(tc["scheme"])
    for (_, scheme), grp in tc.groupby(["control", "scheme"]):
        assert len(grp) == 2
        assert grp["p_holm"].notna().all() if scheme != "S2" else grp["p_holm"].isna().all()
    tabs2 = build_report("main", tmp_path, _period(), "main", n_boot=100, control="lightgbm")
    assert (tabs2["tests"]["control"] == "lightgbm").all()
    assert (tabs["tests"]["control"] == "xgboost").all()


def test_sens_tag_with_s1_and_s2_gets_delta_p(tmp_path):
    _write_tag(tmp_path, "main")
    _write_tag(tmp_path, "sens2")
    m = pd.read_csv(tmp_path / "sens2" / "metrics.csv")
    m[m["scheme"] != "S3"].to_csv(tmp_path / "sens2" / "metrics.csv", index=False)
    tabs = build_report("sens2", tmp_path, _period(), "main", n_boot=50)
    assert {"delta_p", "delta_p_tests"} <= set(tabs)


def test_period_tables_have_mean_column_and_int_headers(tmp_path):
    _write_tag(tmp_path, "main")
    build_report("main", tmp_path, _period(), "main", n_boot=50)
    for name in ("s2_by_period", "s3_by_period"):
        t = pd.read_csv(tmp_path / "main" / "tables" / f"{name}.csv", index_col=0)
        assert "mean" in t.columns and not any("." in c for c in t.columns)
        per = [c for c in t.columns if c != "mean"]
        assert np.allclose(t["mean"], t[per].mean(axis=1))


def test_size_tag_skips_by_period_outputs(tmp_path):
    _write_tag(tmp_path, "main")
    _write_tag(tmp_path, "sens1", sens=True)
    tabs = build_report("sens1", tmp_path, _period(), "main", n_boot=50)
    assert "s2_by_period" not in tabs
    assert not (tmp_path / "sens1" / "figures" / "rmse_s2_by_period.png").exists()
    assert "s2_by_size" in tabs


def test_tests_tables_carry_tost_with_holm_on_confirmatory(tmp_path):
    _write_tag(tmp_path, "main", models=BIG)
    build_report("main", tmp_path, _period(), "main", n_boot=100)
    tb = tmp_path / "main" / "tables"
    for name in ("tests", "s2_tests_by_period", "delta_p_tests", "tests_by_control"):
        t = pd.read_csv(tb / f"{name}.csv")
        assert {"p_tost", "p_tost_holm", "equivalence_margin"} <= set(t.columns), name
        assert t["p_tost"].between(0, 1).all(), name
        assert (t["equivalence_margin"] == 1.0).all(), name
        conf = t[t["family"] == "confirmatory"]
        assert conf["p_tost_holm"].notna().all() and (conf["p_tost_holm"] >= conf["p_tost"]).all()
        assert t.loc[t["family"] == "exploratory", "p_tost_holm"].isna().all(), name


# --- S4: janela crescente ---

def _write_forward(root, models=None):
    y = np.random.default_rng(99).normal(8, 4, N)
    per = _period().to_numpy()
    (root / "forward" / "preds").mkdir(parents=True)
    rows = []
    for model, scale in (models or MODELS).items():
        for p in (2, 3):
            test = np.where(per == p)[0]
            rng = np.random.default_rng(zlib.crc32(f"{model}S4{p}".encode()))
            yhat = y[test] + rng.normal(scale=scale, size=len(test))
            pd.DataFrame({"row_id": test, "y": y[test], "yhat": yhat}).to_csv(
                root / "forward" / "preds" / f"{model}__S4-p{p}.csv", index=False)
            rmse = float(np.sqrt(np.mean((y[test] - yhat) ** 2)))
            rows.append({"tag": "forward", "model": model, "fold_id": f"S4-p{p}", "scheme": "S4",
                         "test_period": p, "rmse": rmse, "mae": rmse, "r2": 0.1,
                         "fit_seconds": 1.0, "predict_seconds": 0.1, "gpu_peak_mb": 0.0,
                         "n_trials": 2, "params_json": "{}", "folds_hash": "h4"})
    pd.DataFrame(rows).to_csv(root / "forward" / "metrics.csv", index=False)


def test_forward_tag_report(tmp_path):
    _write_tag(tmp_path, "main")
    _write_forward(tmp_path)
    tabs = build_report("forward", tmp_path, _period(), "main", n_boot=50)
    tb = tmp_path / "forward" / "tables"
    t4 = pd.read_csv(tb / "s4_by_period.csv", index_col=0)
    assert list(t4.columns) == ["2", "3", "mean"]
    assert (tmp_path / "forward" / "figures" / "rmse_s4_by_period.png").exists()
    t = pd.read_csv(tb / "tests.csv")
    assert set(t["scheme"]) == {"S4"} and (t["control"] == "xgboost").all()
    assert (t["family"] == "exploratory").all()
    per = pd.read_csv(tb / "s4_tests_by_period.csv")
    assert set(per["period"]) == {2, 3} and (per["family"] == "exploratory").all()
    assert "s2_by_period" not in tabs


def test_sensitivity_tags_are_all_exploratory(tmp_path):
    _write_tag(tmp_path, "main", models=BIG)
    _write_tag(tmp_path, "sens2", models=BIG)
    build_report("sens2", tmp_path, _period(), "main", n_boot=50)
    for name in ("tests", "delta_p_tests", "tests_by_control"):
        t = pd.read_csv(tmp_path / "sens2" / "tables" / f"{name}.csv")
        assert (t["family"] == "exploratory").all() and t["p_holm"].isna().all(), name


def test_delta_star_is_widest_90ci_limit(tmp_path):
    _write_tag(tmp_path, "main", models=BIG)
    build_report("main", tmp_path, _period(), "main", n_boot=200)
    for name in ("tests", "delta_p_tests", "tests_by_control"):
        t = pd.read_csv(tmp_path / "main" / "tables" / f"{name}.csv")
        assert {"ci90_low", "ci90_high", "delta_star"} <= set(t.columns), name
        assert np.allclose(t["delta_star"], np.maximum(t["ci90_low"].abs(), t["ci90_high"].abs()))
        assert (t["delta_star"] >= t["diff"].abs() - 1e-12).all()
        assert (t["ci_low"] <= t["ci90_low"] + 1e-12).all() and (t["ci90_high"] <= t["ci_high"] + 1e-12).all()


def test_quick_mode_models_without_tfms(tmp_path):
    """run_models.py --quick runs only dummy, ridge and xgboost: the report must not need a TFM."""
    _write_tag(tmp_path, "quick", models={"dummy": 4.0, "ridge": 3.0, "xgboost": 2.0})
    tabs = build_report("quick", tmp_path, _period(), "quick", n_boot=50)
    assert "s1_summary" in tabs
    assert tabs["tests_by_control"].empty or "H2_mean" not in set(tabs["tests_by_control"]["scheme"])
