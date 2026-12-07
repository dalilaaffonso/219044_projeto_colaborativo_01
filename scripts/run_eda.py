"""Descriptive EDA of the analytic table (T14): tables and figures in results/eda/.

Usage: uv run python scripts/run_eda.py   (after scripts/read_data.py)
"""

from pathlib import Path

from tfmshift.workflow import load_config, write_eda

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    write_eda(ROOT, load_config(ROOT))
