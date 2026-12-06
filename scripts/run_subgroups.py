"""Model error by demographic subgroup from saved predictions (exploratory, D-023; no refitting).

Usage: uv run python scripts/run_subgroups.py --tag main
Writes results/{tag}/tables/subgroups_s1.csv, subgroups_s2.csv and figures/subgroups_rmse_s1.png.
S1: each person's error is averaged over the 5 repetitions before the bootstrap over persons.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from tfmshift.report import COLORS, load_metrics, load_preds  # noqa: E402
from tfmshift.subgroups import SUBGROUPS, row_errors, subgroup_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG_MODELS = ("catboost", "tabicl_v2", "tabpfn_v2")


def _figure(t: pd.DataFrame, path: Path) -> None:
    t = t[t["model"].isin(FIG_MODELS)]
    labels = list(dict.fromkeys(f"{v}: {g} (n={n})" for v, g, n in zip(t["variable"], t["group"], t["n"])))
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(labels) + 1.2))
    for k, m in enumerate(FIG_MODELS):
        s = t[t["model"] == m]
        yy = [labels.index(f"{v}: {g} (n={n})") + (k - 1) * 0.22 for v, g, n in zip(s["variable"], s["group"], s["n"])]
        ax.errorbar(s["rmse"], yy, xerr=[s["rmse"] - s["rmse_ci_low"], s["rmse_ci_high"] - s["rmse"]],
                    fmt="o", ms=4, capsize=2, color=COLORS[m], label=m)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (PHQ-8 points), S1 out-of-fold, 95% bootstrap CI\n(predictive error, not causal)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    cols = ["row_id"] + [c for cs in SUBGROUPS.values() for c in cs]
    demo = pd.read_csv(ROOT / cfg["paths"]["analytic_csv"], usecols=cols)
    tag_dir = ROOT / "results" / a.tag
    metrics = load_metrics(tag_dir)
    (tag_dir / "tables").mkdir(exist_ok=True)
    (tag_dir / "figures").mkdir(exist_ok=True)
    for scheme in ("S1", "S2"):
        preds = load_preds(tag_dir, metrics, scheme)
        t = subgroup_table(row_errors(preds), demo, n_boot=cfg["n_boot"])
        t.to_csv(tag_dir / "tables" / f"subgroups_{scheme.lower()}.csv", index=False)
        if scheme == "S1":
            _figure(t, tag_dir / "figures" / "subgroups_rmse_s1.png")
    print("subgroup tables written to", tag_dir / "tables")


if __name__ == "__main__":
    main()
