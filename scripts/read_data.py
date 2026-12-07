"""Read the raw .sav, build the analytic table and write the data report.

Usage: uv run python scripts/read_data.py
"""

from pathlib import Path

from tfmshift.workflow import load_config, prepare_data

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    prepare_data(ROOT, load_config(ROOT))
