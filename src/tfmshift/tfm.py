"""Tabular foundation models (in-context, default config, no fine-tuning) as fold-safe Pipelines."""
from __future__ import annotations

import torch
from sklearn.pipeline import Pipeline
from tabicl import TabICLRegressor
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

from tfmshift.data import PREDICTORS
from tfmshift.preprocess import build_preprocessor

TFM = ["tabpfn_v2", "tabicl_v2"]
TABICL_REGRESSOR_CHECKPOINT = "tabicl-regressor-v2-20260212.ckpt"


def _regressor(name: str, seed: int, device: str):
    if name == "tabpfn_v2":
        # v2 weights explicitly (tabpfn 10.x defaults to newer, gated weights).
        return TabPFNRegressor.create_default_for_version(
            ModelVersion.V2, device=device, random_state=seed
        )
    if name == "tabicl_v2":
        return TabICLRegressor(
            checkpoint_version=TABICL_REGRESSOR_CHECKPOINT, device=device, random_state=seed
        )
    raise ValueError(f"unknown tabular foundation model: {name!r}")


def make_tfm(
    name: str, seed: int = 42, allow_cpu: bool = False, features: list[str] = PREDICTORS
) -> Pipeline:
    """Unscaled preprocessor + foundation-model regressor; the whole fold training set is the context.

    Raises ``RuntimeError`` without CUDA unless ``allow_cpu`` (tests only), so a broken GPU
    never silently turns into hours of CPU inference.
    """
    if name not in TFM:
        raise ValueError(f"unknown tabular foundation model: {name!r}")
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError(
            "CUDA required for tabular foundation models but torch.cuda.is_available() is False; "
            "fix the GPU/driver setup (pass allow_cpu=True only in tests)."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return Pipeline([
        ("prep", build_preprocessor(scale=False, features=features)),
        ("model", _regressor(name, seed, device)),
    ])


def reset_gpu_peak() -> None:
    """Reset the CUDA peak-memory counter (no-op without CUDA); call before each fit."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def gpu_peak_mb() -> float:
    """Peak allocated CUDA memory in MiB since the last reset (0.0 without CUDA)."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 2**20
