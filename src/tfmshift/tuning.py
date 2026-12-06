"""Optuna TPE tuning with an inner 3-fold CV (RMSE); search spaces live in config/search_spaces.yaml."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import optuna
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_score

from tfmshift.data import PREDICTORS
from tfmshift.models import make_estimator

SPACES_PATH = Path(__file__).resolve().parents[2] / "config" / "search_spaces.yaml"


def load_spaces(path: Path = SPACES_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def inner_cv(scheme: str, groups: np.ndarray):
    """S1: StratifiedKFold by period; S2: GroupKFold by period; S3 (one period): shuffled KFold;
    S4 (expanding window): GroupKFold by period with min(3, n periods) splits, shuffled KFold if one period."""
    if scheme == "S1":
        return StratifiedKFold(3, shuffle=True, random_state=42)
    if scheme == "S2":
        return GroupKFold(3)
    if scheme == "S3":
        return KFold(3, shuffle=True, random_state=42)
    if scheme == "S4":
        n_groups = len(np.unique(groups))
        return KFold(3, shuffle=True, random_state=42) if n_groups < 2 else GroupKFold(min(3, n_groups))
    raise ValueError(f"unknown scheme: {scheme!r}")


def _suggest(trial: optuna.Trial, name: str, spec: dict):
    t = spec["type"]
    if t == "int":
        return trial.suggest_int(name, spec["low"], spec["high"])
    if t == "float":
        return trial.suggest_float(name, spec["low"], spec["high"])
    if t == "loguniform":
        return trial.suggest_float(name, spec["low"], spec["high"], log=True)
    if t == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"unknown spec type {t!r} for {name!r}")


def tune(name, X, y, groups, scheme, n_trials: int = 30, seed: int = 42,
         features: list[str] = PREDICTORS) -> tuple[dict, int]:
    """Return (best params, number of trials run). Dummy returns ({}, 0)."""
    space = load_spaces()[name]
    if not space:
        return {}, 0
    groups = np.asarray(groups)
    y = np.asarray(y)
    cv = inner_cv(scheme, groups)
    # S1 stratifies on the period labels (passed as y); S2 and S4 (>= 2 periods) group by them.
    if scheme == "S1":
        splits = list(cv.split(X, groups))
    elif scheme == "S2" or isinstance(cv, GroupKFold):
        splits = list(cv.split(X, groups=groups))
    else:
        splits = list(cv.split(X))

    def objective(trial: optuna.Trial) -> float:
        params = {k: _suggest(trial, k, spec) for k, spec in space.items()}
        est = make_estimator(name, params, seed=seed, features=features)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            scores = cross_val_score(est, X, y, cv=splits, scoring="neg_root_mean_squared_error", n_jobs=1)
        return float(-np.mean(scores))

    prev = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials, n_jobs=1)
    finally:
        optuna.logging.set_verbosity(prev)
    return study.best_params, len(study.trials)
