"""Read the raw data, build the analytic table, write the EDA and the cross-validation folds.

Usage: uv run python read_data.py
       uv run python read_data.py --skip-eda --skip-folds
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from tfmshift.workflow import load_config, prepare_data, write_eda, write_main_folds  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-eda", action="store_true", help="do not write the descriptive EDA (results/eda/)")
    ap.add_argument("--skip-folds", action="store_true", help="do not write the S1/S2/S3 folds (results/folds.json)")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(ROOT)
    prepare_data(ROOT, cfg)
    if not args.skip_eda:
        write_eda(ROOT, cfg)
    if not args.skip_folds:
        write_main_folds(ROOT, cfg)


if __name__ == "__main__":
    main()
