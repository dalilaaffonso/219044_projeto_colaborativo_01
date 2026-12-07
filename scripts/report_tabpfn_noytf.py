"""Exploratory sensitivity: TabPFN v2 without its internal target power transform (S1 only).

Compares tabpfn_v2_noytf (tag sens_tabpfn_noytf) with tabpfn_v2 and the best GBDT of the main run on the
same 25 S1 folds. Not part of the confirmatory family (no Holm). Writes
results/sens_tabpfn_noytf/summary.csv and comparisons.csv.

Usage: uv run python scripts/report_tabpfn_noytf.py
"""

from pathlib import Path

from tfmshift.noytf_report import report_tabpfn_noytf

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    try:
        report_tabpfn_noytf(ROOT)
    except ValueError as e:
        raise SystemExit(str(e))
