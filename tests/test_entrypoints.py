import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

OPTIONS = {
    "read_data.py": ["--skip-eda", "--skip-folds"],
    "run_models.py": ["--analyses", "--models", "--schemes", "--n-trials", "--tag", "--quick"],
    "analyze_results.py": ["--quick", "--tag", "--reference-tag", "--control"],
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
    assert r["analyses"] == ["main", "sens1", "sens2", "sens3", "importance", "forward", "tabpfn_noytf", "simple",
                             "forward_interpret"]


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


@pytest.mark.parametrize("script", list(OPTIONS))
def test_every_option_has_help(script):
    parser = _load(script).build_parser()
    for action in parser._actions:
        assert action.help, f"{script}: {action.option_strings} has no help"


@pytest.mark.parametrize("script", ["run_models.py", "analyze_results.py"])
def test_quick_help_says_it_overrides(script):
    quick = next(a for a in _load(script).build_parser()._actions if "--quick" in a.option_strings)
    assert "overrides the other options" in quick.help


def test_analyze_custom_tag_reports_only_that_tag(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    (tmp_path / "results" / "smoke").mkdir(parents=True)
    (tmp_path / "results" / "smoke" / "metrics.csv").write_text("model\n")
    ar = _load("analyze_results.py")
    calls = []
    monkeypatch.setattr(ar, "ROOT", tmp_path)
    monkeypatch.setattr(ar, "report_tag", lambda *a, **k: calls.append((a[2], k)))
    monkeypatch.setattr(ar, "write_subgroups", lambda *a, **k: calls.append("subgroups"))
    monkeypatch.setattr(ar, "make_paper_figures", lambda root: calls.append("figures"))
    ar.main(["--tag", "smoke", "--reference-tag", "smoke"])
    assert calls == [("smoke", {"reference_tag": "smoke", "control": None})]


def test_analyze_custom_tag_missing_is_skipped(tmp_path, monkeypatch, capsys):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    ar = _load("analyze_results.py")
    monkeypatch.setattr(ar, "ROOT", tmp_path)
    ar.main(["--tag", "nope"])
    assert "skip nope" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["--analyses", "sens3"], ["--analyses", "importance"],
                                  ["--analyses", "tabpfn_noytf"],
                                  ["--analyses", "main", "--models", "tabpfn_v2"]])
def test_run_models_without_gpu_exits_cleanly(tmp_path, monkeypatch, argv):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    (tmp_path / "results").mkdir()
    env = tmp_path / "results" / "environment.json"
    env.write_text("sentinel")
    rm = _load("run_models.py")
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as e:
        rm.main(argv)
    assert isinstance(e.value.code, str) and "--quick" in e.value.code and "\n" not in e.value.code
    assert env.read_text() == "sentinel"
    assert sorted(p.name for p in (tmp_path / "results").iterdir()) == ["environment.json"]


def test_run_models_classic_models_do_not_need_gpu(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    rm = _load("run_models.py")
    calls = []
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(rm, "run_main", lambda *a: calls.append(a))
    rm.main(["--quick"])
    assert len(calls) == 1


@pytest.mark.parametrize("has_csv", [True, False])
def test_s4_figure_made_only_when_vs_ridge_table_exists(tmp_path, monkeypatch, capsys, has_csv):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    (tmp_path / "results" / "main").mkdir(parents=True)
    (tmp_path / "results" / "main" / "metrics.csv").write_text("model\n")
    if has_csv:
        (tmp_path / "results" / "simple_forward").mkdir(parents=True)
        (tmp_path / "results" / "simple_forward" / "s4_vs_ridge.csv").write_text("model\n")
    ar = _load("analyze_results.py")
    calls = []
    monkeypatch.setattr(ar, "ROOT", tmp_path)
    monkeypatch.setattr(ar, "report_tag", lambda *a, **k: None)
    monkeypatch.setattr(ar, "write_subgroups", lambda *a, **k: None)
    monkeypatch.setattr(ar, "make_s4_figures", lambda root: calls.append(root))
    ar.main([])
    assert bool(calls) is has_csv
    if not has_csv:
        assert "skip S4 figure" in capsys.readouterr().out


def test_forward_interpret_runs_reduced_then_permutation(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    rm = _load("run_models.py")
    calls = []
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    monkeypatch.setattr(rm, "require_cuda", lambda models: calls.append(("cuda", tuple(models))))
    monkeypatch.setattr(rm, "run_forward_reduced", lambda root, cfg, n: calls.append(("reduced", n)))
    monkeypatch.setattr(rm, "run_forward_permutation", lambda root, cfg: calls.append(("permutation",)))
    rm.main(["--analyses", "forward_interpret", "--n-trials", "3"])
    assert calls == [("cuda", ("tabicl_v2",)), ("reduced", 3), ("permutation",)]


@pytest.mark.parametrize("present", [True, False])
def test_analyze_reports_forward_interpret_only_when_present(tmp_path, monkeypatch, present):
    (tmp_path / "config").mkdir()
    shutil.copy(ROOT / "config" / "config.yaml", tmp_path / "config" / "config.yaml")
    (tmp_path / "results" / "main").mkdir(parents=True)
    (tmp_path / "results" / "main" / "metrics.csv").write_text("model\n")
    if present:
        for d, f in (("forward_gadpss", "metrics.csv"), ("forward_interpret", "permutation.csv")):
            (tmp_path / "results" / d).mkdir(parents=True)
            (tmp_path / "results" / d / f).write_text("model\n")
    ar = _load("analyze_results.py")
    calls = []
    monkeypatch.setattr(ar, "ROOT", tmp_path)
    monkeypatch.setattr(ar, "report_tag", lambda *a, **k: None)
    monkeypatch.setattr(ar, "write_subgroups", lambda *a, **k: None)
    monkeypatch.setattr(ar, "report_forward_reduced", lambda root: calls.append("reduced"))
    monkeypatch.setattr(ar, "report_forward_permutation", lambda root: calls.append("permutation"))
    ar.main([])
    assert calls == (["reduced", "permutation"] if present else [])
