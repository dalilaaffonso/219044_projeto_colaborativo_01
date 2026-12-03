"""Descriptive EDA of the analytic table (T14). Descriptive only: nothing here feeds the models.

Tables are per period (column/index = `Sample` code) plus an overall column "all".
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tfmshift.data import BINARY, CONTINUOUS, GROUP, PREDICTORS, TARGET  # noqa: E402

# Value labels of `Sample` in the source .sav (busca-datasets/auditoria-dolbier.md)
PERIOD_LABELS = {1: "Fall 2019", 2: "Spring 2020", 3: "AY 2020-21", 4: "AY 2021-22",
                 5: "AY 2022-23", 6: "Fall 2023"}
INK, MARK, GRID = "#1f2328", "#0072B2", "#d0d7de"


def _per_period(df: pd.DataFrame, fn) -> pd.DataFrame:
    """Apply fn(frame) -> Series to each period and to the whole table; columns = periods + 'all'."""
    cols = {int(p): fn(g) for p, g in df.groupby(GROUP)}
    cols["all"] = fn(df)
    return pd.DataFrame(cols)


def target_summary(df: pd.DataFrame) -> pd.DataFrame:
    def one(g):
        y = g[TARGET]
        return pd.Series({"n": len(y), "mean": y.mean(), "sd": y.std(), "median": y.median(),
                          "q1": y.quantile(.25), "q3": y.quantile(.75), "min": y.min(),
                          "max": y.max(), "pct_zero": 100 * (y == 0).mean(),
                          "pct_ge10": 100 * (y >= 10).mean()})
    return _per_period(df, one).T


def predictors_by_period(df: pd.DataFrame, continuous=CONTINUOUS, binary=BINARY) -> pd.DataFrame:
    """Mean of continuous predictors (sd in a companion row '<name> sd') and % of 1s of binaries; NaN ignored."""
    def one(g):
        out = {}
        for c in continuous:
            out[c], out[f"{c} sd"] = g[c].mean(), g[c].std()
        for c in binary:
            out[c] = 100 * g[c].dropna().mean()
        return pd.Series(out)
    t = _per_period(df, one)
    t.insert(0, "stat", ["sd" if i.endswith(" sd") else "mean (sd)" if i in continuous else "% = 1"
                         for i in t.index])
    return t


def missing_by_period(df: pd.DataFrame, cols=PREDICTORS) -> pd.DataFrame:
    return _per_period(df, lambda g: 100 * g[list(cols)].isna().mean())


def spearman_with_target(df: pd.DataFrame, cols=CONTINUOUS) -> pd.DataFrame:
    return _per_period(df, lambda g: g[list(cols)].corrwith(g[TARGET], method="spearman"))


def _axes_style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=8)


def _phq_figure(df: pd.DataFrame, path: Path) -> None:
    periods = sorted(df[GROUP].unique())
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharex=True, sharey=True)
    bins = np.arange(-0.5, 25.5, 1)
    for ax, p in zip(axes.flat, periods):
        y = df.loc[df[GROUP] == p, TARGET]
        ax.hist(y, bins=bins, color=MARK, edgecolor="white", linewidth=.5,
                weights=np.full(len(y), 100 / len(y)))
        ax.axvline(y.mean(), color=INK, linewidth=1, linestyle="--")
        ax.set_title(f"{PERIOD_LABELS.get(int(p), p)} (n = {len(y)}, mean {y.mean():.1f})",
                     fontsize=8, color=INK)
        _axes_style(ax)
    for ax in axes.flat[len(periods):]:
        ax.set_visible(False)
    fig.supxlabel("PHQ-8 total (0-24)", fontsize=9)
    fig.supylabel("% of respondents in the period", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _scatter_figure(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    hbs = []
    for ax, col, name in zip(axes, ("GADTotal", "PSSTotal"), ("GAD-7 total", "PSS-10 total")):
        d = df[[col, TARGET]].dropna()
        hb = ax.hexbin(d[col], d[TARGET], gridsize=22, cmap="Blues", mincnt=1, linewidths=.2,
                       norm=LogNorm())
        hbs.append(hb)
        rho = d[col].corr(d[TARGET], method="spearman")
        ax.set_title(f"{name} (Spearman rho = {rho:.2f})", fontsize=9, color=INK)
        ax.set_xlabel(name, fontsize=9)
        _axes_style(ax)
    axes[0].set_ylabel("PHQ-8 total", fontsize=9)
    vmax = max(h.get_array().max() for h in hbs)  # one colour scale for both panels
    for h in hbs:
        h.set_norm(LogNorm(1, vmax))
    fig.colorbar(hb, ax=axes, label="respondents per cell (log scale)", shrink=.85)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_eda(df: pd.DataFrame, out_dir: str | Path, continuous=CONTINUOUS, binary=BINARY) -> dict:
    out = Path(out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    tabs = {"target_by_period": target_summary(df),
            "predictors_by_period": predictors_by_period(df, continuous, binary),
            "missing_by_period": missing_by_period(df, [*continuous, *binary]),
            "spearman_with_target": spearman_with_target(df, continuous)}
    for name, t in tabs.items():
        t.to_csv(out / "tables" / f"{name}.csv", float_format="%.4g")
    _phq_figure(df, out / "figures" / "phq_by_period.png")
    _scatter_figure(df, out / "figures" / "gad_pss_vs_phq.png")
    return tabs
