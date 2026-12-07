"""Manuscript figures built only from saved result tables; no model is refit.

Reads results/{main,forward,sens1}/tables/*.csv and writes results/paper_figures/fig{1..4}.{png,pdf}.
Every panel shows differences against the pre-specified control (CatBoost) on the PHQ-8 point scale,
so the dummy baseline no longer compresses the y-axis (its RMSE is given in the captions).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

CONTROL = "catboost"
TFM_STYLE = {  # same Okabe-Ito hues as tfmshift.report.COLORS; marker shape is the secondary encoding
    "tabicl_v2": {"color": "#E69F00", "marker": "o", "label": "TabICLv2"},
    "tabpfn_v2": {"color": "#D55E00", "marker": "s", "label": "TabPFN v2"},
}
SUBGROUP_STYLE = {CONTROL: {"color": "#332288", "marker": "D", "label": "CatBoost"}, **TFM_STYLE}
GROUP_LABELS = {
    ("gender", "Woman"): "Woman", ("gender", "Man"): "Man", ("gender", "Anothergender"): "Another gender",
    ("race", "White"): "White", ("race", "Black"): "Black", ("race", "Asian"): "Asian",
    ("race", "Indigenous"): "Indigenous", ("race", "Multiracial"): "Multiracial",
    ("race", "Otherrace"): "Another race",
    ("latinx", "Latinx=1"): "Latinx", ("latinx", "Latinx=0"): "Not Latinx",
    ("sexual_orientation", "Hetero=1"): "Heterosexual", ("sexual_orientation", "Hetero=0"): "Not heterosexual",
    ("first_gen", "Firstgen=1"): "First generation", ("first_gen", "Firstgen=0"): "Not first generation",
}
VARIABLE_TITLES = {"gender": "Gender", "race": "Race", "latinx": "Ethnicity",
                   "sexual_orientation": "Sexual orientation", "first_gen": "First-generation student"}


def subgroup_label(variable: str, group: str, n: int) -> str:
    """Readable subgroup name with its size; unknown groups raise KeyError."""
    return f"{GROUP_LABELS[(variable, group)]} (n = {int(n)})"


def tfm_vs_control(df: pd.DataFrame, x: str) -> pd.DataFrame:
    """Rows comparing each TFM against the control, sorted by the x column."""
    keep = (df["control"] == CONTROL) & df["model"].isin(TFM_STYLE)
    return df.loc[keep].sort_values(["model", x]).reset_index(drop=True)


def size_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and min-max range over subsample seeds of the TFM - control difference, per training size."""
    sub = tfm_vs_control(df, x="size")
    g = sub.groupby(["model", "size"])["diff"]
    return pd.DataFrame({"mean": g.mean(), "lo": g.min(), "hi": g.max(), "n_seeds": g.size()}).reset_index()


def _style_axes(ax: plt.Axes, ylabel: str) -> None:
    ax.axhline(0, color="#333333", lw=1)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel(ylabel)


def _errorbars(ax: plt.Axes, df: pd.DataFrame, x: str, offset: float = 0.12) -> None:
    for i, (model, sty) in enumerate(TFM_STYLE.items()):
        d = df[df["model"] == model]
        xs = d[x].astype(float) + (i - 0.5) * 2 * offset
        ax.errorbar(xs, d["diff"], yerr=[d["diff"] - d["ci_low"], d["ci_high"] - d["diff"]],
                    fmt=sty["marker"], ms=6, lw=1.4, capsize=3, color=sty["color"], label=sty["label"])


def fig1_by_period(res: Path) -> plt.Figure:
    s2 = tfm_vs_control(pd.read_csv(res / "main/tables/s2_tests_by_period.csv"), x="period")
    s4 = tfm_vs_control(pd.read_csv(res / "forward/tables/s4_tests_by_period.csv"), x="period")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, df, title in ((axes[0], s2, "(a) S2: leave-one-period-out"), (axes[1], s4, "(b) S4: expanding window")):
        _errorbars(ax, df, "period")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Test period")
        ax.set_xticks(sorted(df["period"].unique()))
        _style_axes(ax, "")
    axes[0].set_ylabel("RMSE(TFM) − RMSE(CatBoost)\n(PHQ-8 points)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    return fig


def fig2_delta_p(res: Path) -> plt.Figure:
    df = pd.read_csv(res / "main/tables/delta_p_tests.csv")
    df = df[df["control"] == CONTROL].copy()
    df["x"] = pd.to_numeric(df["period"], errors="coerce").where(df["estimand"] == "per_period", 7.5)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    _errorbars(ax, tfm_vs_control(df, x="x"), "x")
    ax.axvline(6.75, color="#bbbbbb", lw=0.8, ls=":")
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7.5], ["1", "2", "3", "4", "5", "6", "Mean"])
    ax.set_xlabel("Held-out period p")
    _style_axes(ax, "Δp(TFM) − Δp(CatBoost)\n(PHQ-8 points)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def fig3_training_size(res: Path) -> plt.Figure:
    sub = size_summary(pd.read_csv(res / "sens1/tables/tests.csv"))
    full = pd.read_csv(res / "main/tables/tests.csv")
    full = tfm_vs_control(full[full["scheme"] == "S2"].assign(size=3565.0), x="size")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for model, sty in TFM_STYLE.items():
        d, f = sub[sub["model"] == model], full[full["model"] == model]
        ax.errorbar(d["size"], d["mean"], yerr=[d["mean"] - d["lo"], d["hi"] - d["mean"]], fmt=sty["marker"] + "-",
                    ms=6, lw=1.4, capsize=3, color=sty["color"], label=f"{sty['label']} (subsample: mean, seed range)")
        ax.errorbar(f["size"], f["diff"], yerr=[f["diff"] - f["ci_low"], f["ci_high"] - f["diff"]],
                    fmt=sty["marker"], mfc="white", ms=6, lw=1.4, capsize=3, color=sty["color"])
    ax.set_xscale("log")
    ax.set_xticks([500, 1000, 2000, 3565], ["500", "1000", "2000", "full"])
    ax.minorticks_off()
    ax.set_xlabel("Training-set size (S2, pooled over held-out periods)")
    _style_axes(ax, "RMSE(TFM) − RMSE(CatBoost)\n(PHQ-8 points)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig4_subgroups(res: Path) -> plt.Figure:
    df = pd.read_csv(res / "main/tables/subgroups_s1.csv")
    df = df[df["model"].isin(SUBGROUP_STYLE)]
    order = list(dict.fromkeys(zip(df["variable"], df["group"])))
    n_by = df.drop_duplicates(["variable", "group"]).set_index(["variable", "group"])["n"]
    fig, ax = plt.subplots(figsize=(7, 7.5))
    for j, (model, sty) in enumerate(SUBGROUP_STYLE.items()):
        d = df[df["model"] == model].set_index(["variable", "group"]).loc[order]
        ys = [i + (j - 1) * 0.22 for i in range(len(order))]
        ax.errorbar(d["rmse"], ys, xerr=[d["rmse"] - d["rmse_ci_low"], d["rmse_ci_high"] - d["rmse"]],
                    fmt=sty["marker"], ms=4.5, lw=1.2, capsize=2, color=sty["color"], label=sty["label"])
    ax.set_yticks(range(len(order)), [subgroup_label(v, g, n_by[(v, g)]) for v, g in order], fontsize=8.5)
    for i, (v, _) in enumerate(order):
        if i == 0 or order[i - 1][0] != v:
            ax.axhline(i - 0.5, color="#dddddd", lw=0.6)
            ax.text(1.0, i - 0.45, VARIABLE_TITLES[v], transform=ax.get_yaxis_transform(),
                    ha="right", va="top", fontsize=8, color="#555555", style="italic")
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("RMSE (PHQ-8 points), S1 out-of-fold, 95% bootstrap CI over persons")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    return fig


def make_paper_figures(root: Path) -> None:
    """Write fig1..fig4 as png and pdf into results/paper_figures/."""
    res = root / "results"
    out = res / "paper_figures"
    out.mkdir(parents=True, exist_ok=True)
    figures = {"fig1_tfm_vs_catboost_by_period": fig1_by_period, "fig2_delta_p": fig2_delta_p,
               "fig3_training_size": fig3_training_size, "fig4_subgroups_s1": fig4_subgroups}
    for name, make in figures.items():
        fig = make(res)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
