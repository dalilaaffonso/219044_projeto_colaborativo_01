"""Data loading and cleaning for the PHQ-8 temporal-shift study."""

import hashlib
from pathlib import Path

import pandas as pd
import pyreadstat

TARGET = "PHQTotal"
GROUP = "Sample"

PREDICTORS: list[str] = [
    "GADTotal", "PSSTotal", "Age", "Firstgen", "Hetero", "Latinx", "Woman", "Man",
    "Anothergender", "Indigenous", "Asian", "Black", "Multiracial", "Otherrace",
    "White", "highestpared", "Studentyear",
]
CONTINUOUS: list[str] = ["GADTotal", "PSSTotal", "Age", "highestpared", "Studentyear"]
BINARY: list[str] = [c for c in PREDICTORS if c not in CONTINUOUS]

PHQ_ITEMS = [f"PHQ8_{i}" for i in range(1, 9)]
GAD_ITEMS = [f"GAD7_{i}" for i in range(1, 8)]
PSS_ITEMS = [
    "PSS10_1", "PSS10_2", "PSS10_3", "PSS10_4R", "PSS10_5R",
    "PSS10_6", "PSS10_7R", "PSS10_8R", "PSS10_9", "PSS10_10",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: Path, expected_sha256: str) -> pd.DataFrame:
    """Read the .sav after verifying its SHA-256; raise ValueError on mismatch."""
    path = Path(path)
    actual = _sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}")
    df, _meta = pyreadstat.read_sav(str(path))
    return df


def _strict_sum(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Sum of columns; NaN if any item is missing."""
    return df[cols].sum(axis=1, skipna=False)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return PREDICTORS + [TARGET, GROUP, 'row_id'] for rows with complete PHQ-8."""
    out = df.copy()
    out["row_id"] = df.index
    for c in ("PSS10_4", "PSS10_5", "PSS10_7", "PSS10_8"):
        out[c + "R"] = 4 - out[c]
    out[TARGET] = _strict_sum(out, PHQ_ITEMS)
    out["GADTotal"] = _strict_sum(out, GAD_ITEMS)
    out["PSSTotal"] = _strict_sum(out, PSS_ITEMS)
    out = out[out[PHQ_ITEMS].notna().all(axis=1) & out[TARGET].notna()]
    out = out.copy()
    out.loc[out["Studentyear"] == 5, "Studentyear"] = float("nan")
    return out[PREDICTORS + [TARGET, GROUP, "row_id"]].reset_index(drop=True)
