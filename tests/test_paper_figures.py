"""Tests for the data-shaping helpers of tfmshift.paper_figures (no plotting)."""
import pandas as pd
import pytest

from tfmshift import paper_figures as mpf


def test_subgroup_label_is_readable():
    assert mpf.subgroup_label("gender", "Anothergender", 50) == "Another gender (n = 50)"
    assert mpf.subgroup_label("sexual_orientation", "Hetero=0", 616) == "Not heterosexual (n = 616)"
    assert mpf.subgroup_label("race", "White", 3014) == "White (n = 3014)"


def test_subgroup_label_unknown_group_raises():
    with pytest.raises(KeyError):
        mpf.subgroup_label("race", "Martian", 1)


def test_tfm_vs_control_keeps_only_tfms_and_sorts():
    df = pd.DataFrame({
        "period": [2, 1, 1, 1], "control": ["catboost"] * 4,
        "model": ["tabicl_v2", "tabicl_v2", "xgboost", "tabpfn_v2"],
        "diff": [0.1, 0.2, 0.3, 0.4], "ci_low": [0] * 4, "ci_high": [1] * 4,
    })
    out = mpf.tfm_vs_control(df, x="period")
    assert set(out["model"]) == {"tabicl_v2", "tabpfn_v2"}
    assert list(out[out.model == "tabicl_v2"]["period"]) == [1, 2]


def test_size_summary_averages_seeds_and_keeps_range():
    df = pd.DataFrame({
        "size": [500.0] * 3 + [1000.0] * 3, "subsample_seed": [0, 1, 2] * 2,
        "control": ["catboost"] * 6, "model": ["tabicl_v2"] * 6,
        "diff": [-0.1, -0.2, -0.3, 0.0, -0.1, 0.1], "ci_low": [0] * 6, "ci_high": [0] * 6,
    })
    out = mpf.size_summary(df).set_index("size")
    assert out.loc[500.0, "mean"] == pytest.approx(-0.2)
    assert out.loc[500.0, "lo"] == pytest.approx(-0.3)
    assert out.loc[1000.0, "hi"] == pytest.approx(0.1)
    assert out.loc[1000.0, "n_seeds"] == 3


# --- S4 Figure 1: RMSE difference from ridge (pooled expanding window) ---

def _vs_ridge_rows():
    rows = []
    for model, d in (("knn", 0.59), ("tabicl_v2", -0.07), ("svr", -0.01)):
        rows.append({"model": model, "reference": "ridge", "period": "pooled", "diff": d,
                     "ci_low": d - 0.02, "ci_high": d + 0.02})
        rows.append({"model": model, "reference": "ridge", "period": "2", "diff": 9.0,
                     "ci_low": 8.0, "ci_high": 10.0})
    return pd.DataFrame(rows)


def test_pooled_vs_ridge_keeps_pooled_rows_sorted_best_first():
    out = mpf.pooled_vs_ridge(_vs_ridge_rows())
    assert list(out["model"]) == ["tabicl_v2", "svr", "knn"]
    assert (out["period"] == "pooled").all()


def test_pooled_vs_ridge_without_pooled_rows_raises():
    df = _vs_ridge_rows()
    with pytest.raises(ValueError, match="pooled"):
        mpf.pooled_vs_ridge(df[df["period"] != "pooled"])


def test_pooled_vs_ridge_rejects_other_reference():
    df = _vs_ridge_rows().assign(reference="catboost")
    with pytest.raises(ValueError, match="ridge"):
        mpf.pooled_vs_ridge(df)


def test_pooled_vs_ridge_rejects_duplicated_model():
    df = _vs_ridge_rows()
    with pytest.raises(ValueError, match="duplicated"):
        mpf.pooled_vs_ridge(pd.concat([df, df[df["model"] == "svr"]]))


def test_model_label_names_model_and_family():
    assert mpf.model_label("tabicl_v2") == "TabICLv2 (TFM)"
    assert mpf.model_label("knn") == "k-nearest neighbours"
    with pytest.raises(KeyError):
        mpf.model_label("martian")


def test_s4_figure_draws_zero_and_practical_margin_lines(tmp_path):
    (tmp_path / "simple_forward").mkdir()
    _vs_ridge_rows().to_csv(tmp_path / "simple_forward" / "s4_vs_ridge.csv", index=False)
    fig = mpf.fig_s4_vs_ridge(tmp_path)
    ax = fig.axes[0]
    vlines = sorted({round(line.get_xdata()[0], 6) for line in ax.get_lines()
                     if list(line.get_ydata()) == [0, 1]})  # axvline spans the axes height
    assert vlines == [-1.0, 0.0, 1.0]
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["TabICLv2 (TFM)", "Support vector regression", "k-nearest neighbours"]
    lo, hi = ax.get_xlim()
    assert lo < -1.0 and hi > 1.0
