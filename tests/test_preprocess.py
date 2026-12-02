import numpy as np
import pandas as pd
import pytest

from tfmshift.data import BINARY, CONTINUOUS, PREDICTORS
from tfmshift.preprocess import build_preprocessor


def _frame(n=10, features=PREDICTORS, seed=0):
    rng = np.random.default_rng(seed)
    data = {}
    for c in features:
        if c in CONTINUOUS:
            data[c] = rng.integers(0, 10, n).astype(float)
        else:
            data[c] = rng.integers(0, 2, n).astype(float)
    return pd.DataFrame(data, columns=features)


def test_imputer_uses_train_only():
    train = _frame()
    train["GADTotal"] = [1, 3, 5, 5, 5, 5, 5, 7, 9, 11]
    assert train["GADTotal"].median() == 5
    test = _frame(n=2, seed=1)
    test["GADTotal"] = [20.0, np.nan]
    pre = build_preprocessor(scale=False).fit(train)
    out = pre.transform(test)
    j = PREDICTORS.index("GADTotal")
    assert out[0, j] == 20
    assert out[1, j] == 5


def test_no_nan_after_transform():
    train = _frame()
    train.loc[0, "GADTotal"] = np.nan
    train.loc[1, BINARY[0]] = np.nan
    test = _frame(n=3, seed=2)
    test.loc[0, :] = np.nan
    pre = build_preprocessor(scale=False).fit(train)
    out = pre.transform(test)
    assert isinstance(out, np.ndarray)
    assert out.shape == (3, len(PREDICTORS))
    assert not np.isnan(out).any()


def test_scale_flag():
    train = _frame(n=50)
    scaled = build_preprocessor(scale=True).fit_transform(train)
    assert np.allclose(scaled.mean(axis=0), 0, atol=1e-8)
    unscaled = build_preprocessor(scale=False).fit_transform(train)
    assert not np.allclose(unscaled.mean(axis=0), 0)


def test_output_column_order_follows_features():
    # distinct constant per column -> output column j must be features[j]
    df = pd.DataFrame({c: [float(i + 1)] * 4 for i, c in enumerate(PREDICTORS)})
    out = build_preprocessor(scale=False).fit_transform(df)
    assert out.shape == (4, len(PREDICTORS))
    for j in range(len(PREDICTORS)):
        assert np.all(out[:, j] == j + 1)


def test_all_nan_column_keeps_shape():
    train = _frame()
    train["GADTotal"] = np.nan
    train[BINARY[0]] = np.nan
    test = _frame(n=3, seed=3)
    out = build_preprocessor(scale=False).fit(train).transform(test)
    assert out.shape == (3, len(PREDICTORS))
    assert not np.isnan(out).any()


def test_custom_feature_subset():
    feats = [c for c in PREDICTORS if c not in ("GADTotal", "PSSTotal")]
    df = pd.DataFrame({c: [float(i + 1)] * 4 for i, c in enumerate(feats)})
    out = build_preprocessor(scale=False, features=feats).fit_transform(df)
    assert out.shape == (4, len(feats))
    for j in range(len(feats)):
        assert np.all(out[:, j] == j + 1)
