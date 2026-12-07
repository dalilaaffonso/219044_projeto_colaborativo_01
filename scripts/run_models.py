"""Run the models on the saved folds (resumable) and record the environment.

Usage: uv run python scripts/run_models.py --models all --tag main
       uv run python scripts/run_models.py --models dummy,ridge --schemes S2 --n-trials 2 --tag smoke
"""
import argparse
from pathlib import Path

from tfmshift.runner import MODELS
from tfmshift.workflow import load_config, run_main

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all", help="comma list or 'all'")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--n-trials", type=int, default=None, help="default: n_trials from config")
    ap.add_argument("--schemes", default="S1,S2,S3")
    a = ap.parse_args()
    models = MODELS if a.models == "all" else a.models.split(",")
    schemes = {x.strip() for x in a.schemes.split(",")}
    try:
        run_main(ROOT, load_config(ROOT), models, schemes, a.n_trials, a.tag)
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
