"""Model error by demographic subgroup from saved predictions (exploratory; no refitting).

Usage: uv run python scripts/run_subgroups.py --tag main
Writes results/{tag}/tables/subgroups_s1.csv, subgroups_s2.csv and figures/subgroups_rmse_s1.png.
S1: each person's error is averaged over the 5 repetitions before the bootstrap over persons.
"""
import argparse
from pathlib import Path

from tfmshift.subgroups import write_subgroups
from tfmshift.workflow import load_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    write_subgroups(ROOT, load_config(ROOT), a.tag)


if __name__ == "__main__":
    main()
