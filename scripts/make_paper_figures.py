"""Manuscript figures (T21) built only from saved result tables; no model is refit.

Usage: uv run python scripts/make_paper_figures.py
Reads results/{main,forward,sens1}/tables/*.csv and writes results/paper_figures/fig{1..4}.{png,pdf}.
Every panel shows differences against the pre-registered control (CatBoost) on the PHQ-8 point scale,
so the dummy baseline no longer compresses the y-axis (its RMSE is given in the captions).
"""

from pathlib import Path

from tfmshift.paper_figures import make_paper_figures

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    make_paper_figures(ROOT)
