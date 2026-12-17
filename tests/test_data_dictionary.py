"""The data dictionary must document every analytic column with its real missing count."""

import re
from pathlib import Path

import pandas as pd

from tfmshift.data import GROUP, PREDICTORS, TARGET

ROOT = Path(__file__).resolve().parents[1]
DICT = ROOT / "docs" / "data-dictionary.md"
ANALYTIC = ROOT / "data" / "processed" / "analytic.csv"
COLUMNS = PREDICTORS + [TARGET, GROUP, "row_id"]


def _rows() -> dict[str, list[str]]:
    """Map column name -> cells of its row in the analytic-columns table."""
    text = DICT.read_text(encoding="utf-8")
    section = text.split("## Analytic columns", 1)[1].split("\n## ", 1)[0]
    rows = {}
    for line in section.splitlines():
        m = re.match(r"\|\s*`([^`]+)`\s*\|(.*)\|\s*$", line)
        if m:
            rows[m.group(1)] = [c.strip() for c in m.group(2).split("|")]
    return rows


def test_every_analytic_column_is_documented():
    rows = _rows()
    missing = [c for c in COLUMNS if c not in rows]
    assert not missing, f"columns without a dictionary row: {missing}"


def test_missing_counts_match_analytic_csv():
    rows = _rows()
    data = pd.read_csv(ANALYTIC)
    assert list(data.columns) == COLUMNS
    for col in COLUMNS:
        # Column order in the table: role | type | values/range | missing | source | description
        documented = int(rows[col][3].replace(",", ""))
        assert documented == int(data[col].isna().sum()), col


def test_ranges_match_analytic_csv():
    rows = _rows()
    data = pd.read_csv(ANALYTIC)
    for col in ("PHQTotal", "GADTotal", "PSSTotal", "Age", "highestpared", "Studentyear", "Sample"):
        observed = f"{data[col].min():g}–{data[col].max():g}"
        assert observed in rows[col][2], f"{col}: expected observed range {observed} in '{rows[col][2]}'"
