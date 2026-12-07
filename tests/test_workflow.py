"""Tests for the pipeline entry points in tfmshift.workflow."""
from pathlib import Path

import pytest

from tfmshift.workflow import load_config, run_main

REPO = Path(__file__).resolve().parents[1]


def test_load_config_reads_paths():
    cfg = load_config(REPO)
    assert "analytic_csv" in cfg["paths"]
    assert isinstance(cfg["n_boot"], int)


def test_run_main_rejects_unknown_scheme(tmp_path):
    with pytest.raises(ValueError):
        run_main(tmp_path, {}, ["dummy"], {"S9"}, None, "smoke")


def test_run_main_without_cuda_leaves_environment_untouched(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    (tmp_path / "results").mkdir()
    env = tmp_path / "results" / "environment.json"
    env.write_text("sentinel")
    with pytest.raises(RuntimeError, match="CUDA required"):
        run_main(tmp_path, {}, ["tabpfn_v2"], {"S1"}, None, "main")
    assert env.read_text() == "sentinel"


def test_run_sensitivity_rejects_unknown_analysis(tmp_path):
    from tfmshift.sensitivity import run_sensitivity

    with pytest.raises(ValueError, match="unknown analyses"):
        run_sensitivity(tmp_path, {}, ["sens9"], ["dummy"], None)


def test_run_sensitivity_without_cuda_writes_nothing(tmp_path, monkeypatch):
    import torch
    from tfmshift.sensitivity import run_sensitivity

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA required"):
        run_sensitivity(tmp_path, {"n_trials": 1}, ["sens3"], ["dummy"], None)
    assert not (tmp_path / "results").exists()
