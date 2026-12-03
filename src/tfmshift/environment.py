"""Environment record of a run: library versions, hardware, git commit and config checksums."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import os
import platform
import subprocess
import sys
from pathlib import Path

PACKAGES = ["torch", "scikit-learn", "xgboost", "lightgbm", "catboost", "optuna", "tabpfn", "tabicl",
            "pandas", "numpy", "shap", "scipy", "pyreadstat"]
CONFIG_FILES = ("config/config.yaml", "config/search_spaces.yaml")


def _git_sha(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return out or None


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def environment(root: str | Path) -> dict:
    """Versions, GPU, OS, git commit SHA of ``root`` and SHA-256 of the two config files."""
    import torch

    root = Path(root)
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    gpu = {"name": None, "driver": None}
    if torch.cuda.is_available():
        gpu["name"] = torch.cuda.get_device_name(0)
        try:
            gpu["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        except (OSError, subprocess.CalledProcessError, IndexError):
            pass
    return {"python": sys.version.split()[0], "packages": versions, "gpu": gpu,
            "cuda_version": torch.version.cuda, "cpu_count": os.cpu_count(),
            "os": platform.platform(), "git_commit": _git_sha(root),
            "config_sha256": {f: _sha256(root / f) for f in CONFIG_FILES}}
