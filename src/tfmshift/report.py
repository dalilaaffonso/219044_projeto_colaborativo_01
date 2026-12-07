"""Aggregate results/{tag}/ into tables and figures (no model fitting here)."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tfmshift import stats as st  # noqa: E402
from tfmshift.stats import GBDTS, TFMS  # noqa: E402

PRACTICAL = 1.0  # PHQ-8 points
_SIZE_RE = re.compile(r"-n(\d+)-s(\d+)$")
_S1_RE = re.compile(r"^S1-r(\d+)-k\d+$")
COLORS = {  # Okabe-Ito: blues = GBDT, orange/vermillion = TFM, others neutral
    "dummy": "#999999", "ridge": "#CC79A7", "rf": "#009E73", "mlp": "#000000",
    "xgboost": "#0072B2", "lightgbm": "#56B4E9", "catboost": "#332288",
    "tabpfn_v2": "#D55E00", "tabicl_v2": "#E69F00",
}
_INDEXED = ("s2_by_period", "s3_by_period", "s4_by_period", "delta_p", "s2_by_size")


def _style(model: str) -> dict:
    ls = "--" if model in GBDTS else "-" if model in TFMS else ":"
    return {"color": COLORS.get(model, "#666666"), "ls": ls, "marker": "o", "lw": 1.8}


def parse_size_seed(fold_id: str) -> tuple[float, float]:
    m = _SIZE_RE.search(fold_id)
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def load_metrics(tag_dir: Path) -> pd.DataFrame:
    m = pd.read_csv(tag_dir / "metrics.csv", dtype={"folds_hash": str})
    ss = m["fold_id"].map(parse_size_seed)
    m["size"] = [s[0] for s in ss]
    m["subsample_seed"] = [s[1] for s in ss]
    return m


def load_preds(tag_dir: Path, metrics: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Long frame of one scheme's predictions: model, fold_id, row_id, y, yhat + fold keys."""
    frames = []
    for r in metrics[metrics["scheme"] == scheme].itertuples():
        p = pd.read_csv(tag_dir / "preds" / f"{r.model}__{r.fold_id}.csv")
        m = _S1_RE.match(r.fold_id)
        frames.append(p.assign(model=r.model, fold_id=r.fold_id, test_period=r.test_period,
                               size=r.size, subsample_seed=r.subsample_seed,
                               rep=int(m.group(1)) if m else np.nan))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_period_of_row(analytic_csv: str | Path) -> pd.Series:
    d = pd.read_csv(analytic_csv, usecols=["row_id", "Sample"])
    return pd.Series(d["Sample"].astype(int).to_numpy(), index=d["row_id"].to_numpy())


# ---------------------------------------------------------------- tables
def s1_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    g = metrics[metrics["scheme"] == "S1"].groupby("model")
    out = pd.DataFrame(index=g.size().index)
    for c in ("rmse", "mae", "r2"):
        out[f"{c}_mean"], out[f"{c}_sd"] = g[c].mean(), g[c].std(ddof=1)
        out[c] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(out[f"{c}_mean"], out[f"{c}_sd"])]
    for c in ("fit_seconds", "predict_seconds", "gpu_peak_mb", "n_trials"):
        out[f"{c}_mean"] = g[c].mean()
    out["n_folds"] = g.size()
    return out.sort_values("rmse_mean").reset_index()


def by_period(metrics: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """model x test_period mean RMSE (mean over subsample size/seed when present) + `mean` over periods."""
    s = metrics[metrics["scheme"] == scheme].assign(test_period=lambda d: d["test_period"].astype(int))
    t = s.pivot_table(index="model", columns="test_period", values="rmse", aggfunc="mean")
    t["mean"] = t.mean(axis=1)
    return t


def s2_by_size(metrics: pd.DataFrame) -> pd.DataFrame:
    s = metrics[(metrics["scheme"] == "S2") & metrics["size"].notna()]
    return s.pivot_table(index="model", columns="size", values="rmse", aggfunc="mean")


def full_level(ref: pd.DataFrame, models: set[str], period_of_row: pd.Series) -> pd.DataFrame:
    """Reference-tag S2 rows as the "full" training size (learning curve only, no tests/preds).

    size = mean over S2 folds of n_train (all rows minus the held-out period), the same for every row.
    """
    r = ref[(ref["scheme"] == "S2") & ref["model"].isin(models)].copy()
    n_train = r["test_period"].map(lambda p: len(period_of_row) - int((period_of_row == p).sum()))
    r["size"] = float(round(n_train.mean())) if len(r) else np.nan
    r["subsample_seed"] = np.nan
    return r


def mean_ranks_table(metrics: pd.DataFrame) -> pd.DataFrame:
    wide = metrics[metrics["scheme"] == "S1"].pivot(index="fold_id", columns="model", values="rmse")
    ranks, stat, p = st.mean_ranks(wide.dropna())
    out = ranks.rename("mean_rank").reset_index()
    out["friedman_stat"], out["friedman_p"], out["note"] = stat, p, "descriptive only"
    return out


def _finish(df: pd.DataFrame, family: list[str]) -> pd.DataFrame:
    """Holm, the practical-relevance flag and the TOST equivalence p.

    Study protocol: Holm over the p-values of each foundation model against ONE control, so the
    confirmatory family is the TFMs only, within each group of columns `family`. Every other model
    keeps its p_raw (p_holm = NaN) and is labelled exploratory in column `family`.
    TOST: margin = PRACTICAL (fixed in the study protocol before the results); p_tost_holm uses the same family.
    """
    if df.empty:
        return df
    df = df.copy()
    df["family"] = np.where(df["model"].isin(TFMS), "confirmatory", "exploratory")
    df["p_holm"], df["p_tost_holm"] = np.nan, np.nan
    for _, grp in df[df["family"] == "confirmatory"].groupby(family, dropna=False):
        for src, dst in (("p_raw", "p_holm"), ("p_tost", "p_tost_holm")):
            for i, v in st.holm({i: df.at[i, src] for i in grp.index}).items():
                df.at[i, dst] = v
    df["equivalence_margin"] = PRACTICAL
    df["practically_relevant"] = df["diff"].abs() >= PRACTICAL
    if {"ci90_low", "ci90_high"} <= set(df.columns):  # smallest supported equivalence margin
        df["delta_star"] = np.maximum(df["ci90_low"].abs(), df["ci90_high"].abs())
    return df


def _exploratory(df: pd.DataFrame) -> pd.DataFrame:
    """Relabel a test table as exploratory (no Holm family): S2, per-period, sensitivity tags and S4."""
    if df.empty:
        return df
    return df.assign(family="exploratory", p_holm=np.nan, p_tost_holm=np.nan)


def _others(wide, control, only):
    return [c for c in wide.columns if c not in (control, "dummy") and (only is None or c in only)]


def _s1_tests(metrics, control, n_train, n_test, only=None) -> pd.DataFrame:
    wide = metrics[metrics["scheme"] == "S1"].pivot(index="fold_id", columns="model", values="rmse")
    rows = []
    for m in _others(wide, control, only):
        d = (wide[m] - wide[control]).dropna().to_numpy()
        if len(d) < len(wide):
            warnings.warn(f"S1 test {m} vs {control}: only {len(d)} of {len(wide)} folds have both "
                          "models (J reduced)", stacklevel=2)
        t, p = st.corrected_ttest(d, n_train, n_test)
        lo, hi = st.corrected_ttest_ci(d, n_train, n_test)
        lo90, hi90 = st.corrected_ttest_ci(d, n_train, n_test, level=0.90)
        p_tost = st.corrected_tost(d, n_train, n_test, PRACTICAL)
        rows.append({"scheme": "S1", "control": control, "model": m, "diff": d.mean(),
                     "ci_low": lo, "ci_high": hi, "ci90_low": lo90, "ci90_high": hi90,
                     "p_raw": p, "p_tost": p_tost, "stat": t,
                     "n": len(d),
                     "method": "corrected t-test (Nadeau-Bengio), 95% t-CI"})
    return _finish(pd.DataFrame(rows), ["scheme"])


def _boot_family(y, wide, control, n_boot, meta, only=None) -> list[dict]:
    rows = []
    for m in _others(wide, control, only):
        d, lo, hi, p, pt, lo90, hi90 = st.paired_bootstrap(y, wide[m], wide[control], n_boot, 42,
                                                           return_p=True, tost_margin=PRACTICAL, ci90=True)
        rows.append({**meta, "control": control, "model": m, "diff": d, "ci_low": lo,
                     "ci_high": hi, "ci90_low": lo90, "ci90_high": hi90, "p_raw": p, "p_tost": pt, "n": len(y),
                     "method": f"paired bootstrap ({n_boot}), percentile 95% CI"})
    return rows


def _groups(s2: pd.DataFrame):
    """Yield (meta dict, frame) per (size, subsample_seed) group; one group if no sizes."""
    for (size, seed), g in s2.groupby(["size", "subsample_seed"], dropna=False):
        yield {"size": size, "subsample_seed": seed}, g


def _wide(g: pd.DataFrame):
    """(y array, row_id x model yhat frame) for rows predicted by every model."""
    w = g.pivot(index="row_id", columns="model", values="yhat")
    y = g.drop_duplicates("row_id").set_index("row_id")["y"].reindex(w.index)
    full = w.dropna(axis=1)
    if full.shape[1] < w.shape[1]:
        warnings.warn(f"models dropped for incomplete predictions: {sorted(set(w) - set(full))}",
                      stacklevel=2)
    return y.to_numpy(), full


def _s2_tests(s2, control, n_boot, period_of_row, only=None, by_period=True, scheme="S2"):
    """Paired bootstrap per (size, seed) group, pooled and per period; `scheme` labels the rows (S2 or S4)."""
    pooled, per_period = [], []
    for meta, g in _groups(s2):
        y, w = _wide(g)
        if control not in w:
            warnings.warn(f"{scheme} tests skipped for group {meta}: control {control} has no complete "
                          "predictions", stacklevel=2)
            continue
        pooled += _boot_family(y, w, control, n_boot, {"scheme": scheme, **meta}, only)
        per = period_of_row.reindex(w.index).to_numpy()
        for p in np.unique(per) if by_period else []:
            sel = per == p
            per_period += _boot_family(y[sel], w[sel], control, n_boot,
                                       {"scheme": scheme, **meta, "period": int(p)}, only)
    fam = ["scheme", "size", "subsample_seed"]
    return _finish(pd.DataFrame(pooled), fam), _finish(pd.DataFrame(per_period), fam + ["period"])


def _s1_reps(s1: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """model -> (row_id x rep) S1 predictions."""
    return {m: g.pivot(index="row_id", columns="rep", values="yhat") for m, g in s1.groupby("model")}


def _delta_tests(s1, s2, control, n_boot, period_of_row) -> pd.DataFrame:
    reps = _s1_reps(s1)
    y, w2 = _wide(s2)
    rows, per = [], period_of_row.reindex(w2.index).to_numpy()
    est = ("Delta_p(TFM) - Delta_p(control), Delta_p = RMSE_S2(p) - mean over S1 reps of RMSE; "
           f"paired bootstrap ({n_boot}), percentile 95% CI")
    for m in [t for t in TFMS if {t, control} <= set(w2) and {t, control} <= set(reps)]:
        args = lambda ids: (w2.loc[ids, m], reps[m].loc[ids], w2.loc[ids, control],  # noqa: E731
                            reps[control].loc[ids])
        for p in np.unique(per):
            sel = per == p
            ids = w2.index[sel]
            d, lo, hi, pv, pt, lo90, hi90 = st.paired_bootstrap_delta(
                y[sel], *args(ids), n_boot, 42, return_p=True, tost_margin=PRACTICAL, ci90=True)
            rows.append({"control": control, "model": m, "period": int(p), "estimand": "per_period",
                         "diff": d, "ci_low": lo, "ci_high": hi, "ci90_low": lo90, "ci90_high": hi90, "p_raw": pv, "p_tost": pt,
                         "n": len(ids),
                         "method": est})
        d, lo, hi, pv, pt, lo90, hi90 = st.paired_bootstrap_delta_mean(
            y, per, *args(w2.index), n_boot, 42, return_p=True, tost_margin=PRACTICAL, ci90=True)
        rows.append({"control": control, "model": m, "period": "mean", "estimand": "H2_mean",
                     "diff": d, "ci_low": lo, "ci_high": hi, "ci90_low": lo90, "ci90_high": hi90, "p_raw": pv, "p_tost": pt,
                     "n": len(y),
                     "method": "mean over periods of " + est + "; rows resampled within period"})
    out = _finish(pd.DataFrame(rows), ["control", "estimand", "period"])
    if out.empty:
        return out
    per = out["estimand"] == "per_period"  # only the H2 mean is confirmatory
    return pd.concat([out[~per], _exploratory(out[per])]).sort_index()


def _delta_table(s1, s2, period_of_row) -> pd.DataFrame:
    r1 = {m: st.rmse_s1_by_period(g, period_of_row) for m, g in s1.groupby("model")}
    r2 = {m: st.rmse_by_period(g, period_of_row) for m, g in s2.groupby("model")}
    return st.delta_p(pd.DataFrame(r2).T, pd.DataFrame(r1).T)


def _tests_by_control(metrics, s1, s2, n_boot, period_of_row, has_size, n_rows) -> pd.DataFrame:
    """Confirmatory tests (2 TFMs, Holm over the 2 within each control) for each GBDT as control."""
    parts = []
    for ctrl in [g for g in GBDTS if g in set(metrics["model"])]:
        if not s1.empty:
            parts.append(_s1_tests(metrics, ctrl, *_n_train_test(s1, n_rows), only=TFMS))
        if not s2.empty:
            parts.append(_exploratory(_s2_tests(s2, ctrl, n_boot, period_of_row, only=TFMS, by_period=False)[0]))
        if not s1.empty and not s2.empty and not has_size:
            dt = _delta_tests(s1, s2, ctrl, n_boot, period_of_row)
            if dt.empty:  # no TFM in this run (e.g. run_models.py --quick)
                continue
            h2 = dt[dt["estimand"] == "H2_mean"].assign(scheme="H2_mean")
            parts.append(h2.drop(columns="estimand"))
    return _concat(parts)


# --------------------------------------------------------------- figures
def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _lines(table: pd.DataFrame, path: Path, xlabel: str, ylabel: str, hline=None) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for m, row in table.iterrows():
        ax.plot(row.index, row.values, label=m, **_style(m))
    if hline is not None:
        ax.axhline(hline, color="k", lw=0.8)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_xticks(list(table.columns))
    ax.legend(fontsize=8, ncol=2, title="solid: TFM, dashed: GBDT, dotted: other")
    _save(fig, path)


def _ranks_fig(ranks: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    r = ranks.sort_values("mean_rank", ascending=False)
    ax.barh(r["model"], r["mean_rank"], color=[COLORS.get(m, "#666666") for m in r["model"]])
    ax.set(xlabel="Mean rank of RMSE over S1 folds (1 = best; descriptive)", ylabel="")
    _save(fig, path)


def _figures(tag_dir: Path, tabs: dict) -> None:
    fig_dir = tag_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    for key, name, xlab in (("s2_by_period", "rmse_s2_by_period.png", "Test period (S2)"),
                            ("s3_by_period", "rmse_s3_by_period.png", "Test period (S3)"),
                            ("s4_by_period", "rmse_s4_by_period.png",
                             "Test period (S4, expanding window: trained on earlier periods)")):
        if key in tabs:
            _lines(tabs[key].drop(columns="mean", errors="ignore"), fig_dir / name, xlab,
                   "RMSE (PHQ-8 points)")
    if "delta_p" in tabs:
        _lines(tabs["delta_p"], fig_dir / "delta_p.png", "Held-out period p",
               "Δ_p = RMSE_S2(p) − RMSE_S1(p) (PHQ-8 points)", hline=0)
    if "mean_ranks" in tabs:
        _ranks_fig(tabs["mean_ranks"], fig_dir / "mean_ranks.png")
    if "s2_by_size" in tabs:
        _lines(tabs["s2_by_size"], fig_dir / "learning_curve.png", "Training-set size",
               "RMSE (PHQ-8 points), mean over periods and subsample seeds")


# ------------------------------------------------------------------ main
def _n_train_test(s1: pd.DataFrame, n_rows: int) -> tuple[int, int]:
    """Mean S1 test size from the predictions; train = all rows - test."""
    n_test = float(s1.groupby(["model", "fold_id"]).size().mean())
    return int(round(n_rows - n_test)), int(round(n_test))


def _write(tabs: dict, tag_dir: Path) -> None:
    out = tag_dir / "tables"
    out.mkdir(exist_ok=True)
    for name, t in tabs.items():
        if not t.empty:
            t.to_csv(out / f"{name}.csv", index=name in _INDEXED)


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_report(tag: str, results_dir: str | Path, period_of_row: pd.Series,
                 reference_tag: str = "main", n_boot: int = 2000,
                 control: str | None = None) -> dict[str, pd.DataFrame]:
    """Build the tables/figures for the schemes present in results/{tag}; returns the tables.

    The control is `control` if given, else the best GBDT by mean S1 RMSE read from
    `reference_tag` (the tag itself when it equals `tag`). `tests_by_control.csv` repeats the
    confirmatory tests (S1, pooled S2, H2 mean) with each GBDT as control (robustness to the
    post hoc choice of the control).
    """
    root = Path(results_dir)
    tag_dir = root / tag
    metrics = load_metrics(tag_dir)
    ref = metrics if reference_tag == tag else load_metrics(root / reference_tag)
    control = control or st.best_gbdt(ref)
    if control not in set(metrics["model"]):
        raise ValueError(f"control {control} (from {reference_tag}) has no rows in tag {tag}")
    schemes, tabs, tests = set(metrics["scheme"]), {}, []
    has_size = bool(metrics["size"].notna().any())
    s1 = load_preds(tag_dir, metrics, "S1") if "S1" in schemes else pd.DataFrame()
    s2 = load_preds(tag_dir, metrics, "S2") if "S2" in schemes else pd.DataFrame()
    s4 = load_preds(tag_dir, metrics, "S4") if "S4" in schemes else pd.DataFrame()
    for df_ in (s1, s2, s4):
        missing = set(df_.get("row_id", [])) - set(period_of_row.index)
        if missing:
            raise ValueError(f"period_of_row misses {len(missing)} row_ids found in predictions")
    if "S1" in schemes:
        tabs["s1_summary"], tabs["mean_ranks"] = s1_summary(metrics), mean_ranks_table(metrics)
        tests.append(_s1_tests(metrics, control, *_n_train_test(s1, len(period_of_row))))
    if "S2" in schemes:
        if not has_size:  # sensitivity tags average over sizes: by-period views would mix them
            tabs["s2_by_period"] = by_period(metrics, "S2")
        if has_size:
            full = full_level(ref, set(metrics["model"]), period_of_row)
            tabs["s2_by_size"] = s2_by_size(pd.concat([metrics, full], ignore_index=True))
        pooled, per2 = _s2_tests(s2, control, n_boot, period_of_row)
        tabs["s2_tests_by_period"] = _exploratory(per2)  # S2 is descriptive
        tests.append(_exploratory(pooled))
    if "S3" in schemes:
        tabs["s3_by_period"] = by_period(metrics, "S3")
    if "S4" in schemes:  # exploratory: no confirmatory Holm family
        tabs["s4_by_period"] = by_period(metrics, "S4")
        pooled4, per4 = _s2_tests(s4, control, n_boot, period_of_row, scheme="S4")
        tabs["s4_tests_by_period"] = _exploratory(per4)
        tests.append(_exploratory(pooled4))
    if {"S1", "S2"} <= schemes and has_size:
        warnings.warn("delta_p table/tests skipped: tag has subsampled sizes (sensitivity tag)",
                      stacklevel=2)
    if {"S1", "S2"} <= schemes and not has_size:
        tabs["delta_p"] = _delta_table(s1, s2, period_of_row)
        tabs["delta_p_tests"] = _delta_tests(s1, s2, control, n_boot, period_of_row)
    tabs["tests"] = _concat(tests)
    tabs["tests_by_control"] = _tests_by_control(metrics, s1, s2, n_boot, period_of_row,
                                                 has_size, len(period_of_row))
    if tag != reference_tag:  # sensitivity/exploratory tags carry no confirmatory family
        for k in ("tests", "delta_p_tests", "tests_by_control"):
            if k in tabs:
                tabs[k] = _exploratory(tabs[k])
    _write(tabs, tag_dir)
    _figures(tag_dir, tabs)
    return tabs
