"""Read the raw .sav, build the analytic table and write the data report.

Usage: uv run python scripts/read_data.py
"""

import json
from pathlib import Path

import yaml

from tfmshift.data import clean, load_raw

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    raw = load_raw(ROOT / cfg["paths"]["raw_sav"], cfg["raw_sha256"])
    df = clean(raw)

    out_csv = ROOT / cfg["paths"]["analytic_csv"]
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
    out_json = ROOT / cfg["paths"]["data_report"]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["n_per_period"]), "total", report["n_analytic"])


if __name__ == "__main__":
    main()
