"""Sensitivity analyses and interpretation (needs results/main/metrics.csv from run_models.py).

Usage: uv run python scripts/run_sensitivity.py                      # everything
       uv run python scripts/run_sensitivity.py --which sens1,sens2 --models xgboost,ridge --n-trials 2

sens1: S2 with training subsampled to 500/1000/2000 rows x seeds 0-2, tag "sens1". The "all rows"
       level is NOT rerun: report.build_report adds the reference tag's (main) S2 rows to the
       learning curve (s2_by_size.csv, learning_curve.png) at size = mean S2 n_train.
sens2: S1 and S2 without GADTotal/PSSTotal (same results/folds.json and folds hash as main), tag "sens2";
       S1 is needed so that generate_report can compute Delta_p for the reduced feature set.
sens3: partial dependence (GAD 0..21, PSS 0..40) for the best GBDT and the 2 TFMs, fit on all rows.
       The best GBDT uses its most frequent tuned params across the S1 folds of main (no re-tuning).
forward: S4 expanding window (train on periods < p, test on p; exploratory), tag "forward",
       folds in results/forward/folds.json (results/folds.json and its hash are not touched).
importance: permutation importance (every model except dummy) and
       TreeSHAP (best GBDT) on the S2 folds; figure "predictive importance by period". Predictive, not causal.
"""
import argparse
from pathlib import Path

from tfmshift.runner import MODELS
from tfmshift.sensitivity import ANALYSES, run_sensitivity
from tfmshift.workflow import load_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default=",".join(ANALYSES))
    ap.add_argument("--models", default="all", help="comma list or 'all' (sens1/sens2)")
    ap.add_argument("--n-trials", type=int, default=None)
    a = ap.parse_args()
    models = MODELS if a.models == "all" else a.models.split(",")
    try:
        run_sensitivity(ROOT, load_config(ROOT), a.which.split(","), models, a.n_trials)
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
