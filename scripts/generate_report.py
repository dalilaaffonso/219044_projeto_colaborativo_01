"""Build tables and figures from results/{tag}/.

Usage: uv run python scripts/generate_report.py --tag main
       uv run python scripts/generate_report.py --tag sens1 --reference-tag main
       uv run python scripts/generate_report.py --tag main --control lightgbm   # control override
"""

import argparse
from pathlib import Path

from tfmshift.workflow import load_config, report_tag

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reference-tag", default="main")
    ap.add_argument("--control", default=None,
                    help="GBDT used as control (default: best GBDT by mean S1 RMSE in the reference tag)")
    a = ap.parse_args()
    report_tag(ROOT, load_config(ROOT), a.tag, a.reference_tag, a.control)


if __name__ == "__main__":
    main()
