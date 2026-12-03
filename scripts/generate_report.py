"""Build tables and figures from results/{tag}/.

Usage: uv run python scripts/generate_report.py --tag main
       uv run python scripts/generate_report.py --tag sens1 --reference-tag main
       uv run python scripts/generate_report.py --tag main --control lightgbm   # control override
"""

import argparse
from pathlib import Path

import yaml

from tfmshift.report import build_report, load_period_of_row

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reference-tag", default="main")
    ap.add_argument("--control", default=None,
                    help="GBDT used as control (default: best GBDT by mean S1 RMSE in the reference tag)")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    period = load_period_of_row(ROOT / cfg["paths"]["analytic_csv"])
    tabs = build_report(a.tag, ROOT / "results", period, a.reference_tag, cfg["n_boot"], a.control)
    print("tables:", ", ".join(sorted(tabs)))


if __name__ == "__main__":
    main()
