#!/usr/bin/env bash
# Reproduces the whole pipeline: read_data -> run_eda -> make_folds -> run_models -> generate_report -> run_sensitivity
#                                    -> report_sens1 -> report_sens2 (sensitivity reports against the main control).
#   ./run_all.sh          full pipeline (needs an NVIDIA GPU with CUDA; ~2 h of compute on an RTX 3060)
#   ./run_all.sh --quick  smoke test (CPU): models dummy,ridge,xgboost, schemes S1+S2, n_trials 2, tag "quick";
#                         skips the sensitivity analyses (GPU). NOT the paper's results.
set -euo pipefail
cd "$(dirname "$0")"

run() { echo "==> $1"; shift; uv run python "$@"; }

if [[ "${1:-}" == "--quick" ]]; then
  tag=quick
  run read_data scripts/read_data.py
  run run_eda scripts/run_eda.py
  run make_folds scripts/make_folds.py
  run run_models scripts/run_models.py --models dummy,ridge,xgboost --schemes S1,S2 --n-trials 2 --tag "$tag"
  run generate_report scripts/generate_report.py --tag "$tag" --reference-tag "$tag"
  echo "Quick mode: smoke test only, sensitivity analyses skipped. Tables in results/$tag/tables"
else
  run read_data scripts/read_data.py
  run run_eda scripts/run_eda.py
  run make_folds scripts/make_folds.py
  run run_models scripts/run_models.py --models all --tag main
  run generate_report scripts/generate_report.py --tag main
  run run_sensitivity scripts/run_sensitivity.py
  run report_sens1 scripts/generate_report.py --tag sens1 --reference-tag main
  run report_sens2 scripts/generate_report.py --tag sens2 --reference-tag main
  run report_forward scripts/generate_report.py --tag forward --reference-tag main
  run subgroups scripts/run_subgroups.py --tag main
  echo "Done. Tables in results/main/tables"
fi
