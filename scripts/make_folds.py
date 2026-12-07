"""Build the S1/S2/S3 folds and write results/folds.json.

Usage: uv run python scripts/make_folds.py
"""

from pathlib import Path

from tfmshift.workflow import load_config, write_main_folds

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    write_main_folds(ROOT, load_config(ROOT))
