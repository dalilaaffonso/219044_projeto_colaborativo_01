"""Build the S1/S2/S3 folds and write results/folds.json.

Usage: uv run python scripts/make_folds.py
"""

from pathlib import Path

import yaml

from tfmshift.data import clean, load_raw
from tfmshift.folds import make_folds, save_folds

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    df = clean(load_raw(ROOT / cfg["paths"]["raw_sav"], cfg["raw_sha256"]))
    folds = make_folds(df)
    sha = save_folds(folds, ROOT / "results" / "folds.json")
    print(len(folds), "folds; sha256", sha)


if __name__ == "__main__":
    main()
