import zlib

import numpy as np
import pandas as pd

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


def _write_tag(root, tag, sens=False):
    y = np.random.default_rng(99).normal(8, 4, N)
    (root / tag / "preds").mkdir(parents=True)
    rows = []
    for mi, (model, scale) in enumerate(MODELS.items()):
        for fid, scheme, p, test in _fold_defs(sens):
            rng = np.random.default_rng(zlib.crc32(f"{model}{fid}".encode()))
            yhat = y[test] + rng.normal(scale=scale, size=len(test))
            pd.DataFrame({"row_id": test, "y": y[test], "yhat": yhat}).to_csv(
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
    assert (t["p_holm"] >= t["p_raw"]).all() and (t["p_holm"] <= 1).all()
    assert list(tabs["s2_by_period"].columns) == [1, 2, 3]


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
