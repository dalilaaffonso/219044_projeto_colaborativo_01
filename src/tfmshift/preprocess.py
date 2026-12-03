"""Fold-safe preprocessing: all statistics are learned on the training fold only."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tfmshift.data import BINARY, CONTINUOUS, PREDICTORS


def build_preprocessor(scale: bool, features: list[str] = PREDICTORS) -> ColumnTransformer:
    """Median imputation (continuous/ordinal), mode imputation (binary), optional scaling.

    One transformer entry per column keeps the output columns in the order of
    ``features``. ``keep_empty_features=True`` keeps shape stable if a training
    fold has an all-NaN column (it is then imputed with 0).
    """
    entries = []
    for col in features:
        if col in CONTINUOUS:
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        elif col in BINARY:
            imputer = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
        else:
            raise ValueError(f"unknown feature: {col!r}")
        steps = [("impute", imputer)]
        if scale:
            steps.append(("scale", StandardScaler()))
        entries.append((col, Pipeline(steps), [col]))
    return ColumnTransformer(entries, remainder="drop", verbose_feature_names_out=False).set_output(
        transform="default"
    )
