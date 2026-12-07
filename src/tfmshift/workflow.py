"""Pipeline steps taking the repository root: data preparation, EDA, folds, model runs, reports."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from tfmshift.data import clean, load_raw
from tfmshift.eda import write_eda as _write_eda_tables
from tfmshift.environment import environment
from tfmshift.folds import check_folds_match, load_folds, make_folds, save_folds
from tfmshift.report import build_report, load_period_of_row
from tfmshift.runner import environment_path, require_cuda, run

SCHEMES = ("S1", "S2", "S3")


def load_config(root: Path) -> dict:
    """Read config/config.yaml under ``root``."""
    return yaml.safe_load((root / "config" / "config.yaml").read_text(encoding="utf-8"))


def prepare_data(root: Path, cfg: dict) -> dict:
    """Read the raw .sav, write the analytic table and the data report; return the report."""
    raw = load_raw(root / cfg["paths"]["raw_sav"], cfg["raw_sha256"])
    df = clean(raw)

    out_csv = root / cfg["paths"]["analytic_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    report = {
        "n_raw": int(len(raw)),
        "n_analytic": int(len(df)),
        "n_per_period": {
            str(int(k)): int(v) for k, v in df["Sample"].value_counts().sort_index().items()
        },
        "n_raw_per_period": {
            str(int(k)): int(v) for k, v in raw["Sample"].value_counts().sort_index().items()
        },
        "pct_missing": {c: round(float(v), 4) for c, v in (df.isna().mean() * 100).items()},
    }
    out_json = root / cfg["paths"]["data_report"]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["n_per_period"]), "total", report["n_analytic"])
    return report


def write_eda(root: Path, cfg: dict) -> list[str]:
    """Descriptive tables and figures of the analytic table in results/eda/; return table names."""
    df = pd.read_csv(root / cfg["paths"]["analytic_csv"])
    tabs = sorted(_write_eda_tables(df, root / "results" / "eda"))
    print("tables:", ", ".join(tabs))
    return tabs


def write_main_folds(root: Path, cfg: dict) -> str:
    """Build the S1/S2/S3 folds, write results/folds.json and return its SHA-256."""
    df = clean(load_raw(root / cfg["paths"]["raw_sav"], cfg["raw_sha256"]))
    folds = make_folds(df)
    sha = save_folds(folds, root / "results" / "folds.json")
    print(len(folds), "folds; sha256", sha)
    return sha


def run_main(root: Path, cfg: dict, models: list[str], schemes: set[str],
             n_trials: int | None, tag: str) -> None:
    """Run ``models`` on the saved folds of ``schemes`` (resumable) and record the environment."""
    unknown = schemes - set(SCHEMES)
    if unknown:
        raise ValueError(f"unknown schemes: {sorted(unknown)}")
    require_cuda(models)  # before anything is written: a CPU-only machine must not touch results/
    df = clean(load_raw(root / cfg["paths"]["raw_sav"], cfg["raw_sha256"]))
    folds, folds_hash = load_folds(root / "results" / "folds.json")
    check_folds_match(folds, df)
    folds = [f for f in folds if f.scheme in schemes]
    out = root / "results"
    out.mkdir(exist_ok=True)
    env_path = environment_path(out, tag)
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text(json.dumps(environment(root), indent=2) + "\n", encoding="utf-8")
    run(df, folds, folds_hash, models, out, cfg["n_trials"] if n_trials is None else n_trials, tag=tag)


def report_tag(root: Path, cfg: dict, tag: str, reference_tag: str = "main",
               control: str | None = None) -> list[str]:
    """Build tables and figures from results/{tag}/; return table names.

    ``control`` defaults to the best GBDT by mean S1 RMSE in the reference tag.
    """
    period = load_period_of_row(root / cfg["paths"]["analytic_csv"])
    tabs = build_report(tag, root / "results", period, reference_tag, cfg["n_boot"], control)
    names = sorted(tabs)
    print("tables:", ", ".join(names))
    return names
