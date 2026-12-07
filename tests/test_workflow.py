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
