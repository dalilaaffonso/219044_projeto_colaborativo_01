"""Sensitivity analyses and interpretation (needs results/main/metrics.csv from the main model run).

sens1: S2 with training subsampled to 500/1000/2000 rows x seeds 0-2, tag "sens1". The "all rows"
       level is NOT rerun: report.build_report adds the reference tag's (main) S2 rows to the
       learning curve (s2_by_size.csv, learning_curve.png) at size = mean S2 n_train.
sens2: S1 and S2 without GADTotal/PSSTotal (same results/folds.json and folds hash as main), tag "sens2";
       S1 is needed so that the report step can compute Delta_p for the reduced feature set.
sens3: partial dependence (GAD 0..21, PSS 0..40) for the best GBDT and the 2 TFMs, fit on all rows.
       The best GBDT uses its most frequent tuned params across the S1 folds of main (no re-tuning).
forward: S4 expanding window (train on periods < p, test on p; exploratory), tag "forward",
       folds in results/forward/folds.json (results/folds.json and its hash are not touched).
importance: permutation importance (every model except dummy) and
       TreeSHAP (best GBDT) on the S2 folds; figure "predictive importance by period". Predictive, not causal.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from tfmshift.data import PREDICTORS, TARGET, clean, load_raw  # noqa: E402
from tfmshift.environment import environment  # noqa: E402
from tfmshift.folds import check_folds_match, load_folds, make_forward_folds, save_folds  # noqa: E402
from tfmshift.interpret import (BATCHED, IMPORTANCE_MODELS, PD_GRIDS, partial_dependence_grid, permutation_by_fold,  # noqa: E402
                                shap_best_gbdt, subsample_train)
from tfmshift.models import POSTHOC, make_estimator  # noqa: E402
from tfmshift.runner import environment_path, require_cuda, run  # noqa: E402
from tfmshift.stats import best_gbdt  # noqa: E402
from tfmshift.tfm import TFM, make_tfm  # noqa: E402

SIZES = (500, 1000, 2000)
SEEDS = (0, 1, 2)
ANALYSES = ("sens1", "sens2", "sens3", "importance", "forward")


def _write_environment(root: Path, tag: str) -> None:
    path = environment_path(root / "results", tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(environment(root), indent=2) + "\n", encoding="utf-8")


def run_sens1(root, df, s2, models, n_trials):
    res = root / "results"
    _write_environment(root, "sens1")
    folds = [f for size in SIZES for seed in SEEDS for f in subsample_train(s2, size, seed)]
    h = save_folds(folds, res / "sens1" / "folds.json")
    run(df, folds, h, models, res, n_trials, tag="sens1")


def run_sens2(root, df, all_folds, folds_hash, models, n_trials):
    res = root / "results"
    _write_environment(root, "sens2")
    folds = [f for f in all_folds if f.scheme in ("S1", "S2")]
    feats = [c for c in PREDICTORS if c not in ("GADTotal", "PSSTotal")]
    run(df, folds, folds_hash, models, res, n_trials, features=feats, tag="sens2")


def run_forward(root, df, models, n_trials):
    res = root / "results"
    _write_environment(root, "forward")
    folds = make_forward_folds(df)
    check_folds_match(folds, df)
    h = save_folds(folds, res / "forward" / "folds.json")
    run(df, folds, h, models, res, n_trials, tag="forward")


def run_simple_forward(root: Path, cfg: dict, n_trials: int | None, df: pd.DataFrame | None = None) -> None:
    """Post-hoc KNN/SVR on the S4 folds saved by ``forward`` (results/forward/folds.json, read as is: same hash),
    tag "simple_forward"; comparable with results/forward/ (see simple_report.report_simple_forward)."""
    res = Path(root) / "results"
    if df is None:
        df = clean(load_raw(Path(root) / cfg["paths"]["raw_sav"], cfg["raw_sha256"]))
    folds, h = load_folds(res / "forward" / "folds.json")
    check_folds_match(folds, df)
    _write_environment(Path(root), "simple_forward")
    run(df, folds, h, POSTHOC, res, cfg["n_trials"] if n_trials is None else n_trials, tag="simple_forward")


def most_frequent_params(main: pd.DataFrame, model: str) -> dict:
    """Most frequent ``params_json`` across the S1 folds of ``model`` in main.

    Tie rule: when several parameter sets are equally frequent (typical with continuous
    hyper-parameters, where every fold has its own), ``Series.mode`` returns them sorted
    lexicographically by JSON string and the FIRST one is used, i.e. an arbitrary but
    deterministic pick, not the best-performing one.
    """
    s1 = main[(main["scheme"] == "S1") & (main["model"] == model)]
    return json.loads(s1["params_json"].mode().iloc[0])


def run_sens3(root, df):
    res = root / "results"
    main = pd.read_csv(res / "main" / "metrics.csv")
    best = best_gbdt(main)
    ests = {best: make_estimator(best, most_frequent_params(main, best), seed=42)}
    ests.update({t: make_tfm(t, seed=42) for t in TFM})
    out = pd.concat([partial_dependence_grid(e, df, feat, PD_GRIDS[feat], batched=name in BATCHED).assign(model=name)
                     for name, e in ests.items() for feat in PD_GRIDS], ignore_index=True)
    d = res / "sens3"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "pd.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, feat in zip(axes, PD_GRIDS):
        for name, g in out[out.feature == feat].groupby("model"):
            ax.plot(g["value"], g["mean_prediction"], label=name)
        ax.set(xlabel=feat, ylabel=f"mean predicted {TARGET}", title=f"Partial dependence: {feat}")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(d / "pd.png", dpi=200)
    plt.close(fig)


def _heat(ax, tab, title):
    im = ax.imshow(tab.to_numpy(), aspect="auto", cmap="viridis")
    ax.set(xticks=range(tab.shape[1]), xticklabels=tab.columns, yticks=range(tab.shape[0]),
           yticklabels=tab.index, xlabel="Held-out period", title=title)
    plt.colorbar(im, ax=ax)


def run_importance(root, df, s2):
    res = root / "results"
    metrics = res / "main" / "metrics.csv"
    main = pd.read_csv(metrics)
    best = best_gbdt(main)
    per = pd.concat([permutation_by_fold(m, df, s2, metrics_path=metrics).assign(model=m)
                     for m in IMPORTANCE_MODELS], ignore_index=True)
    shp = shap_best_gbdt(df, s2, model_name=best, metrics_path=metrics).assign(model=best)
    d = res / "interpret"
    d.mkdir(parents=True, exist_ok=True)
    per.to_csv(d / "permutation.csv", index=False)
    shp.to_csv(d / "shap.csv", index=False)
    period = {f.id: f.test_period for f in s2}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    p = per[per.model == best].assign(period=lambda x: x.fold_id.map(period))
    _heat(axes[0], p.pivot(index="feature", columns="period", values="importance_mean"),
          f"Predictive importance by period: permutation, RMSE increase ({best})")
    s = shp.assign(period=lambda x: x.fold_id.map(period))
    _heat(axes[1], s.pivot(index="feature", columns="period", values="mean_abs_shap"),
          f"Predictive importance by period: mean |SHAP| ({best})")
    fig.tight_layout()
    fig.savefig(d / "importance_by_period.png", dpi=200)
    plt.close(fig)


def models_needing_cuda(which: list[str], models: list[str]) -> list[str]:
    """Models the analyses in ``which`` will fit: sens3 and importance always use the TFMs."""
    needed = list(models) if set(which) & {"sens1", "sens2", "forward"} else []
    if set(which) & {"sens3", "importance"}:
        needed += TFM
    return needed


def run_sensitivity(root: Path, cfg: dict, which: list[str], models: list[str], n_trials: int | None) -> None:
    """Run the analyses in ``which`` (names from ANALYSES); ``n_trials=None`` uses cfg['n_trials']."""
    if set(which) - set(ANALYSES):
        raise ValueError(f"unknown analyses: {sorted(set(which) - set(ANALYSES))}")
    n_trials = cfg["n_trials"] if n_trials is None else n_trials
    require_cuda(models_needing_cuda(which, models))  # before anything is written
    res = root / "results"
    df = clean(load_raw(root / cfg["paths"]["raw_sav"], cfg["raw_sha256"]))
    all_folds, folds_hash = load_folds(res / "folds.json")
    check_folds_match(all_folds, df)
    s2 = [f for f in all_folds if f.scheme == "S2"]
    if "sens1" in which:
        run_sens1(root, df, s2, models, n_trials)
    if "sens2" in which:
        run_sens2(root, df, all_folds, folds_hash, models, n_trials)
    if "sens3" in which:
        run_sens3(root, df)
    if "importance" in which:
        run_importance(root, df, s2)
    if "forward" in which:
        run_forward(root, df, models, n_trials)
