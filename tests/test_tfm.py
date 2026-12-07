import numpy as np
import pandas as pd
import pytest
import torch

from tfmshift.data import BINARY, CONTINUOUS, PREDICTORS
from tfmshift.tfm import TFM, gpu_peak_mb, make_tfm, reset_gpu_peak


def _synthetic(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(index=range(n))
    for c in PREDICTORS:
        if c in BINARY:
            X[c] = rng.integers(0, 2, n).astype(float)
        else:
            X[c] = rng.normal(size=n)
    for c in CONTINUOUS[:2]:
        X.loc[rng.choice(n, 20, replace=False), c] = np.nan
    y = X.fillna(0.0).iloc[:, :3].sum(axis=1).to_numpy() + rng.normal(scale=0.3, size=n)
    return X, y


def test_tfm_names():
    assert TFM == ["tabpfn_v2", "tabicl_v2"]


@pytest.mark.parametrize("name", TFM)
def test_tfm_requires_cuda_unless_allowed(monkeypatch, name):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA required"):
        make_tfm(name)
    make_tfm(name, allow_cpu=True)  # construction only, no error


def test_unknown_tfm_raises():
    with pytest.raises(ValueError):
        make_tfm("nope", allow_cpu=True)


def test_tabpfn_uses_v2_weights():
    reg = make_tfm("tabpfn_v2", allow_cpu=True).named_steps["model"]
    assert reg.model_path.endswith("tabpfn-v2-regressor.ckpt")
    assert reg.random_state == 42


def test_tabicl_uses_v2_regressor_checkpoint():
    reg = make_tfm("tabicl_v2", allow_cpu=True).named_steps["model"]
    assert reg.checkpoint_version == "tabicl-regressor-v2-20260212.ckpt"
    assert reg.model_path is None and reg.random_state == 42


def test_gpu_peak_helpers_are_floats():
    reset_gpu_peak()
    assert isinstance(gpu_peak_mb(), float)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", TFM)
def test_tfm_fit_predict_small(name):
    X, y = _synthetic()
    est = make_tfm(name)
    reset_gpu_peak()
    est.fit(X.iloc[:240], y[:240])
    pred = est.predict(X.iloc[240:])
    assert pred.shape == (60,)
    assert np.isfinite(pred).all()
    assert gpu_peak_mb() > 0.0


# --- exploratory sensitivity, TabPFN v2 without the internal target power transform ---
def test_sensitivity_tfm_is_separate_from_confirmatory_set():
    from tfmshift.tfm import TFM_SENS
    assert TFM_SENS == ["tabpfn_v2_noytf"]
    assert not set(TFM_SENS) & set(TFM)


def test_tabpfn_noytf_disables_only_target_transform():
    reg = make_tfm("tabpfn_v2_noytf", allow_cpu=True).named_steps["model"]
    assert reg.model_path.endswith("tabpfn-v2-regressor.ckpt")
    assert reg.inference_config == {"REGRESSION_Y_PREPROCESS_TRANSFORMS": (None,)}


def test_tabpfn_default_config_untouched():
    reg = make_tfm("tabpfn_v2", allow_cpu=True).named_steps["model"]
    assert reg.inference_config is None
