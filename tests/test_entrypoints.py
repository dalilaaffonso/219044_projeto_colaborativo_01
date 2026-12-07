import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

OPTIONS = {
    "read_data.py": ["--skip-eda", "--skip-folds"],
    "run_models.py": ["--analyses", "--models", "--schemes", "--n-trials", "--tag", "--quick"],
    "analyze_results.py": ["--quick", "--control"],
}


def _load(script: str):
    spec = importlib.util.spec_from_file_location(script[:-3], ROOT / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("script", list(OPTIONS))
def test_help_lists_options(script, tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / script), "--help"], cwd=tmp_path,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for opt in OPTIONS[script]:
        assert opt in r.stdout


def test_quick_expands():
    rm = _load("run_models.py")
    r = rm.resolve(rm.build_parser().parse_args(["--quick"]))
    assert r["analyses"] == ["main"]
    assert r["models"] == ["dummy", "ridge", "xgboost"]
    assert r["schemes"] == {"S1", "S2"}
    assert r["n_trials"] == 2
    assert r["tag"] == "quick"


def test_default_analyses():
    rm = _load("run_models.py")
    r = rm.resolve(rm.build_parser().parse_args([]))
    assert r["analyses"] == ["main", "sens1", "sens2", "sens3", "importance", "forward", "tabpfn_noytf"]


def test_unknown_analysis_errors():
    rm = _load("run_models.py")
    with pytest.raises(SystemExit) as e:
        rm.resolve(rm.build_parser().parse_args(["--analyses", "foo"]))
    assert e.value.code == 2


def test_analyze_skips_missing_tag(tmp_path, monkeypatch, capsys):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    ar = _load("analyze_results.py")
    monkeypatch.setattr(ar, "ROOT", tmp_path)
    ar.main(["--quick"])
    assert "skip quick" in capsys.readouterr().out


@pytest.mark.parametrize("present, expect_figs", [
    (("main",), False),
    (("main", "forward"), False),
    (("main", "sens1"), False),
    (("main", "sens1", "forward"), True),
])
def test_paper_figures_need_forward_and_sens1(tmp_path, monkeypatch, capsys, present, expect_figs):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    for tag in present:
        (tmp_path / "results" / tag).mkdir(parents=True)
        (tmp_path / "results" / tag / "metrics.csv").write_text("model\n")
    ar = _load("analyze_results.py")
    calls = []
    monkeypatch.setattr(ar, "ROOT", tmp_path)
    monkeypatch.setattr(ar, "report_tag", lambda *a, **k: None)
    monkeypatch.setattr(ar, "write_subgroups", lambda *a, **k: None)
    monkeypatch.setattr(ar, "make_paper_figures", lambda root: calls.append(root))
    ar.main([])
    out = capsys.readouterr().out
    assert bool(calls) is expect_figs
    if not expect_figs:
        assert "skip paper figures" in out
