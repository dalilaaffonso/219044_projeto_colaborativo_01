import numpy as np
import pandas as pd
import pytest
import yaml

from tfmshift.data import GROUP, PREDICTORS, TARGET
from tfmshift.folds import Fold
from tfmshift.runner import METRIC_COLUMNS, environment_path, run
from tfmshift.tuning import SPACES_PATH, tune

from test_tuning import synth

N_ROWS = 120


@pytest.fixture()
def tiny():
    X, y, g = synth(N_ROWS)
    df = X.copy()
    df[TARGET] = y
    df[GROUP] = g
    df["row_id"] = np.arange(1000, 1000 + N_ROWS)
    folds = []
    for p in (1, 2, 3):
        idx = np.arange(N_ROWS)
        folds.append(Fold(f"S2-p{p}", "S2", idx[g != p], idx[g == p], None, p))
    return df, folds


def _metrics(out, tag="t"):
    return pd.read_csv(out / tag / "metrics.csv")


def test_runner_writes_rows(tiny, tmp_path):
    df, folds = tiny
    run(df, folds, "h1", ["dummy", "ridge"], tmp_path, n_trials=2, tag="t")
    m = _metrics(tmp_path)
    assert list(m.columns) == METRIC_COLUMNS
    assert len(m) == 2 * 3
    assert set(m.model) == {"dummy", "ridge"} and (m.tag == "t").all() and (m.folds_hash == "h1").all()
    assert (m[m.model == "dummy"].n_trials == 0).all() and (m[m.model == "ridge"].n_trials == 2).all()
    assert m[["rmse", "mae", "r2", "fit_seconds", "predict_seconds"]].notna().all().all()
    assert (m.fit_seconds >= 0).all() and (m.rmse > 0).all()


def test_runner_skips_completed(tiny, tmp_path):
    df, folds = tiny
    run(df, folds, "h1", ["dummy", "ridge"], tmp_path, n_trials=2, tag="t")
    first = _metrics(tmp_path)
    run(df, folds, "h1", ["dummy", "ridge"], tmp_path, n_trials=2, tag="t")
    assert _metrics(tmp_path).equals(first)
    # partial resume: drop the last row; only that pair is recomputed
    lines = (tmp_path / "t" / "metrics.csv").read_text().splitlines()
    (tmp_path / "t" / "metrics.csv").write_text("\n".join(lines[:-1]) + "\n")
    run(df, folds, "h1", ["dummy", "ridge"], tmp_path, n_trials=2, tag="t")
    m = _metrics(tmp_path)
    assert len(m) == 6 and not m.duplicated(["model", "fold_id"]).any()


def test_runner_rejects_changed_folds(tiny, tmp_path):
    df, folds = tiny
    run(df, folds, "h1", ["dummy"], tmp_path, n_trials=2, tag="t")
    with pytest.raises(ValueError, match="folds"):
        run(df, folds, "h2", ["dummy", "ridge"], tmp_path, n_trials=2, tag="t")
    assert len(_metrics(tmp_path)) == 3  # nothing was added


def test_preds_cover_test_rows(tiny, tmp_path):
    df, folds = tiny
    run(df, folds, "h1", ["ridge"], tmp_path, n_trials=2, tag="t")
    for fo in folds:
        p = pd.read_csv(tmp_path / "t" / "preds" / f"ridge__{fo.id}.csv")
        assert list(p.columns) == ["row_id", "y", "yhat"]
        assert sorted(p.row_id) == sorted(df["row_id"].to_numpy()[fo.test])
        assert np.isfinite(p.yhat).all()


@pytest.mark.parametrize("scheme", ["S1", "S2", "S3"])
@pytest.mark.parametrize("name", ["ridge", "rf", "xgboost", "lightgbm", "catboost", "mlp"])
def test_tune_smoke_keys_match_yaml_space(name, scheme):
    """Catches search-space typos in every tunable model and scheme before the multi-hour run."""
    X, y, g = synth(90)
    params, n = tune(name, X, y, g, scheme, n_trials=1)
    space = yaml.safe_load(SPACES_PATH.read_text(encoding="utf-8"))[name]
    assert n == 1 and set(params) == set(space)


def _write_metrics(tmp_path, text):
    d = tmp_path / "t"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.csv").write_text(text)


def test_resume_zero_byte_file(tiny, tmp_path):
    df, folds = tiny
    _write_metrics(tmp_path, "")
    run(df, folds, "h1", ["dummy"], tmp_path, n_trials=2, tag="t")
    assert len(_metrics(tmp_path)) == 3


def test_resume_header_only_file(tiny, tmp_path):
    df, folds = tiny
    _write_metrics(tmp_path, ",".join(METRIC_COLUMNS) + "\n")
    run(df, folds, "h1", ["dummy"], tmp_path, n_trials=2, tag="t")
    assert len(_metrics(tmp_path)) == 3


def test_resume_torn_tail(tiny, tmp_path):
    df, folds = tiny
    run(df, folds, "h1", ["dummy"], tmp_path, n_trials=2, tag="t")
    path = tmp_path / "t" / "metrics.csv"
    txt = path.read_text()
    path.write_text(txt[:-40])  # cut the last row mid-line, no trailing newline
    with pytest.warns(UserWarning, match="torn"):
        run(df, folds, "h1", ["dummy"], tmp_path, n_trials=2, tag="t")
    m = _metrics(tmp_path)
    assert len(m) == 3 and not m.duplicated(["model", "fold_id"]).any()


def test_cuda_preflight(tiny, tmp_path, monkeypatch):
    import torch

    df, folds = tiny
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        run(df, folds, "h1", ["dummy", "tabpfn_v2"], tmp_path, n_trials=2, tag="t")
    assert not (tmp_path / "t" / "metrics.csv").exists()


def test_scheme_subset_then_all_no_duplicates(tiny, tmp_path):
    df, folds = tiny
    s1 = Fold("S1-r0-k0", "S1", folds[0].train, folds[0].test, 0, None)
    run(df, [folds[0]], "h1", ["dummy"], tmp_path, n_trials=2, tag="t")
    run(df, [s1, *folds], "h1", ["dummy"], tmp_path, n_trials=2, tag="t")
    m = _metrics(tmp_path)
    assert len(m) == 4 and not m.duplicated(["model", "fold_id"]).any()


def test_environment_path_main_keeps_committed_location(tmp_path):
    assert environment_path(tmp_path, "main") == tmp_path / "environment.json"


@pytest.mark.parametrize("tag", ["quick", "sens1", "sens2"])
def test_environment_path_other_tags_are_per_tag(tmp_path, tag):
    assert environment_path(tmp_path, tag) == tmp_path / tag / "environment.json"


def test_missing_folds_hash_counts_as_mismatch(tiny, tmp_path):
    df, folds = tiny
    run(df, folds, "h1", ["dummy"], tmp_path, n_trials=2, tag="t")
    m = _metrics(tmp_path)
    m.loc[0, "folds_hash"] = np.nan
    m.to_csv(tmp_path / "t" / "metrics.csv", index=False)
    with pytest.raises(ValueError, match="folds hash changed"):
        run(df, folds, "h1", ["dummy"], tmp_path, n_trials=2, tag="t")


# --- MEDIUM-5 (revisão 2026-12-03): vazamento de ponta a ponta ---

def _leak_folds(df):
    """S2 (folds[0] = leave-period-1-out) and S4 (train periods < 4, test period 4) on the tiny frame."""
    g = df[GROUP].to_numpy()
    idx = np.arange(len(df))
    s2 = Fold("S2-p1", "S2", idx[g != 1], idx[g == 1], None, 1)
    s4 = Fold("S4-p4", "S4", idx[g < 4], idx[g == 4], None, 4)
    return {"S2": s2, "S4": s4}


@pytest.mark.parametrize("scheme", ["S2", "S4"])
@pytest.mark.parametrize("name", ["dummy", "ridge", "rf", "xgboost", "lightgbm", "catboost", "mlp"])
def test_run_one_ignores_test_targets(tiny, name, scheme):
    """Mudar o y das linhas de teste não pode mudar params tunados nem predições:
    tuning, pré-processamento e ajuste só veem o treino externo (S2 agrupado e S4 janela crescente)."""
    from tfmshift.runner import _run_one
    df, _ = tiny
    fold = _leak_folds(df)[scheme]
    preds_a, row_a = _run_one(name, fold, df, 2, PREDICTORS, allow_cpu=True)
    pert = df.copy()
    pert.iloc[fold.test, pert.columns.get_loc(TARGET)] += 1000.0
    preds_b, row_b = _run_one(name, fold, pert, 2, PREDICTORS, allow_cpu=True)
    assert row_a["params_json"] == row_b["params_json"]
    np.testing.assert_allclose(preds_a.yhat.to_numpy(), preds_b.yhat.to_numpy())
    assert not np.allclose(preds_a.y.to_numpy(), preds_b.y.to_numpy())  # a perturbação chegou ao teste


def test_main_model_list_excludes_sensitivity_tfm():
    from tfmshift.runner import MODELS, RUNNABLE
    assert "tabpfn_v2_noytf" not in MODELS
    assert "tabpfn_v2_noytf" in RUNNABLE
