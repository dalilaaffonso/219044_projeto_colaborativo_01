import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["pandas", "xgboost", "catboost", "lightgbm", "tabpfn", "tabicl", "torch", "shap", "optuna"]


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _lock_versions() -> dict[str, str]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf8"))
    return {_norm(p["name"]): p["version"] for p in lock["package"]}


def _requirements() -> dict[str, str]:
    pins = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", line)
        if m:
            pins[_norm(m.group(1))] = m.group(2)
    return pins


def test_requirements_pin_lock_versions():
    lock, pins = _lock_versions(), _requirements()
    for name in REQUIRED:
        assert name in pins, f"{name} missing from requirements.txt"
    for name, version in pins.items():
        assert name in lock, f"{name} not in uv.lock"
        assert lock[name] == version, f"{name}: requirements {version} != lock {lock[name]}"


def test_requirements_keep_cuda_index():
    text = (ROOT / "requirements.txt").read_text(encoding="utf8").splitlines()
    assert "--extra-index-url https://download.pytorch.org/whl/cu128" in text
