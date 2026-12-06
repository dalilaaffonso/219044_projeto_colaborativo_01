"""Tests for the data-shaping helpers of scripts/make_paper_figures.py (no plotting)."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "make_paper_figures", Path(__file__).resolve().parents[1] / "scripts" / "make_paper_figures.py")
mpf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mpf)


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
