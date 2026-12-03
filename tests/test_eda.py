import numpy as np
import pandas as pd
import pytest

from tfmshift import eda


@pytest.fixture
def toy():
    # 2 periods; PHQ has zeros; GAD tracks PHQ; one missing GAD and one missing Woman in period 2
    return pd.DataFrame({
        "Sample": [1, 1, 1, 1, 2, 2, 2, 2],
        "PHQTotal": [0, 4, 10, 12, 0, 0, 20, 8],
        "GADTotal": [1, 3, 9, 11, np.nan, 1, 18, 7],
        "PSSTotal": [10, 12, 20, 25, 5, 9, 30, 18],
        "Woman": [1, 0, 1, 1, 0, np.nan, 1, 1],
    })


def test_target_summary_per_period_and_overall(toy):
    t = eda.target_summary(toy)
    assert list(t.index) == [1, 2, "all"]
    assert t.loc[1, "n"] == 4 and t.loc["all", "n"] == 8
    assert t.loc[1, "mean"] == pytest.approx(6.5)
    assert t.loc[2, "pct_zero"] == pytest.approx(50.0)
    assert t.loc["all", "pct_ge10"] == pytest.approx(100 * 3 / 8)
    assert t.loc[2, "median"] == pytest.approx(4.0)


def test_predictors_by_period_mean_for_continuous_share_for_binary(toy):
    t = eda.predictors_by_period(toy, continuous=["GADTotal"], binary=["Woman"])
    assert t.loc["GADTotal", "stat"] == "mean (sd)"
    assert t.loc["GADTotal", 2] == pytest.approx(np.mean([1, 18, 7]))  # NaN ignored
    assert t.loc["Woman", "stat"] == "% = 1"
    assert t.loc["Woman", 2] == pytest.approx(100 * 2 / 3)
    assert t.loc["Woman", "all"] == pytest.approx(100 * 5 / 7)


def test_missing_by_period(toy):
    t = eda.missing_by_period(toy, ["GADTotal", "Woman", "PSSTotal"])
    assert t.loc["GADTotal", 1] == 0 and t.loc["GADTotal", 2] == pytest.approx(25.0)
    assert t.loc["Woman", "all"] == pytest.approx(12.5)
    assert (t.loc["PSSTotal"] == 0).all()


def test_spearman_with_target(toy):
    t = eda.spearman_with_target(toy, ["GADTotal", "PSSTotal"])
    assert t.loc["GADTotal", 1] == pytest.approx(1.0)
    assert -1 <= t.loc["PSSTotal", "all"] <= 1
    assert list(t.columns) == [1, 2, "all"]


def test_write_eda_creates_tables_and_figures(toy, tmp_path):
    eda.write_eda(toy, tmp_path, continuous=["GADTotal", "PSSTotal"], binary=["Woman"])
    for name in ("target_by_period", "predictors_by_period", "missing_by_period", "spearman_with_target"):
        assert (tmp_path / "tables" / f"{name}.csv").exists(), name
    for fig in ("phq_by_period", "gad_pss_vs_phq"):
        assert (tmp_path / "figures" / f"{fig}.png").exists(), fig


def test_float_period_codes_become_int_labels(toy):
    t = eda.target_summary(toy.astype({"Sample": float}))
    assert list(t.index) == [1, 2, "all"] and isinstance(t.index[0], int)
