from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config():
    return yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def raw(config):
    from tfmshift.data import load_raw

    return load_raw(ROOT / config["paths"]["raw_sav"], config["raw_sha256"])


@pytest.fixture(scope="session")
def df(raw):
    from tfmshift.data import clean

    return clean(raw)


@pytest.fixture(scope="session")
def f(df):
    from tfmshift.folds import make_folds

    return make_folds(df)
