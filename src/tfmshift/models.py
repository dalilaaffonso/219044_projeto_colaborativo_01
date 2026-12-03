"""Classic regressors wrapped in fold-safe Pipelines (preprocessing + model)."""
from __future__ import annotations

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from tfmshift.data import PREDICTORS
from tfmshift.preprocess import build_preprocessor

CLASSIC = ["dummy", "ridge", "rf", "xgboost", "lightgbm", "catboost", "mlp"]
SCALED = {"ridge", "mlp"}


def _hidden(value) -> tuple[int, ...]:
    if isinstance(value, str):
        return tuple(int(v) for v in value.split("-"))
    return tuple(value)


def _regressor(name: str, params: dict, seed: int):
    p = dict(params)
    if name == "dummy":
        return DummyRegressor(strategy="mean")
    if name == "ridge":
        return Ridge(random_state=seed, **p)
    if name == "rf":
        if p.pop("max_depth_none", False):
            p["max_depth"] = None
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **p)
    if name == "xgboost":
        return XGBRegressor(random_state=seed, n_jobs=-1, tree_method="hist", device="cpu", verbosity=0, **p)
    if name == "lightgbm":
        # subsample only takes effect with bagging enabled (subsample_freq >= 1)
        return LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, subsample_freq=1, **p)
    if name == "catboost":
        return CatBoostRegressor(
            random_seed=seed, thread_count=-1, verbose=0, allow_writing_files=False,
            bootstrap_type="Bernoulli", task_type="CPU", **p,
        )
    if name == "mlp":
        if "hidden_layer_sizes" in p:
            p["hidden_layer_sizes"] = _hidden(p["hidden_layer_sizes"])
        return MLPRegressor(max_iter=500, early_stopping=True, random_state=seed, **p)
    raise ValueError(f"unknown classic model: {name!r}")


def make_estimator(name: str, params: dict, seed: int = 42, features: list[str] = PREDICTORS) -> Pipeline:
    """Preprocessor (scaler only for ridge/mlp) + regressor; ``params`` as returned by ``tune``."""
    return Pipeline([
        ("prep", build_preprocessor(scale=name in SCALED, features=features)),
        ("model", _regressor(name, params, seed)),
    ])
