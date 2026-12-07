"""config/config.yaml `seeds` is documentation only; it must match the seeds fixed in code."""
import re
from pathlib import Path

import yaml

from tfmshift.folds import S1_SEEDS

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))


def test_yaml_s1_seeds_match_folds():
    assert tuple(CFG["seeds"]["s1"]) == S1_SEEDS


def test_yaml_sens1_seeds_match_script():
    src = (ROOT / "scripts" / "run_sensitivity.py").read_text(encoding="utf-8")
    m = re.search(r"^SEEDS = \(([^)]*)\)", src, re.M)
    assert m and tuple(int(x) for x in m.group(1).split(",")) == tuple(CFG["seeds"]["sens1_subsample"])


def test_yaml_model_seed_matches_code():
    runner = (ROOT / "src" / "tfmshift" / "runner.py").read_text(encoding="utf-8")
    tuning = (ROOT / "src" / "tfmshift" / "tuning.py").read_text(encoding="utf-8")
    seed = CFG["seeds"]["model"]
    assert len(re.findall(r"seed=(\d+)", runner)) >= 3
    assert set(re.findall(r"seed=(\d+)", runner)) == {str(seed)}
    assert set(re.findall(r"random_state=(\d+)", tuning)) == {str(seed)}
    assert f"def tune(name, X, y, groups, scheme, n_trials: int = 30, seed: int = {seed}" in tuning
