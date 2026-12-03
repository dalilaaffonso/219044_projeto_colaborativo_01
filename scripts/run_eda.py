"""Descriptive EDA of the analytic table (T14): tables and figures in results/eda/.

Usage: uv run python scripts/run_eda.py   (after scripts/read_data.py)
"""

from pathlib import Path

import pandas as pd
import yaml

from tfmshift.eda import write_eda

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / cfg["paths"]["analytic_csv"])
    tabs = write_eda(df, ROOT / "results" / "eda")
    print("tables:", ", ".join(sorted(tabs)))


if __name__ == "__main__":
    main()
