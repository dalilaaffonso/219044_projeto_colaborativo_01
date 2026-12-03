"""Run the models on the saved folds (resumable) and record the environment.

Usage: uv run python scripts/run_models.py --models all --tag main
       uv run python scripts/run_models.py --models dummy,ridge --schemes S2 --n-trials 2 --tag smoke
"""
import argparse
import json
from pathlib import Path

import yaml

from tfmshift.data import clean, load_raw
from tfmshift.environment import environment
from tfmshift.folds import check_folds_match, load_folds
from tfmshift.runner import MODELS, environment_path, run

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all", help="comma list or 'all'")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--n-trials", type=int, default=None, help="default: n_trials from config")
    ap.add_argument("--schemes", default="S1,S2,S3")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    models = MODELS if a.models == "all" else a.models.split(",")
    schemes = {x.strip() for x in a.schemes.split(",")}
    if schemes - {"S1", "S2", "S3"}:
        raise SystemExit(f"unknown schemes: {sorted(schemes - {'S1', 'S2', 'S3'})}")
    df = clean(load_raw(ROOT / cfg["paths"]["raw_sav"], cfg["raw_sha256"]))
    folds, folds_hash = load_folds(ROOT / "results" / "folds.json")
    check_folds_match(folds, df)
    folds = [f for f in folds if f.scheme in schemes]
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    env_path = environment_path(out, a.tag)
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text(json.dumps(environment(ROOT), indent=2) + "\n", encoding="utf-8")
    run(df, folds, folds_hash, models, out, cfg["n_trials"] if a.n_trials is None else a.n_trials, tag=a.tag)


if __name__ == "__main__":
    main()
