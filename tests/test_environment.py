import hashlib

from tfmshift.environment import environment

from conftest import ROOT


def test_environment_record_has_provenance():
    env = environment(ROOT)
    assert {"shap", "scipy", "pyreadstat"} <= set(env["packages"])
    assert all(env["packages"][p] for p in ("shap", "scipy", "pyreadstat"))
    cfg = (ROOT / "config" / "config.yaml").read_bytes()
    assert env["config_sha256"]["config/config.yaml"] == hashlib.sha256(cfg).hexdigest()
    assert env["config_sha256"]["config/search_spaces.yaml"]
    assert len(env["git_commit"]) == 40
