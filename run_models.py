"""Run the models and the sensitivity analyses on the saved folds (resumable).

Usage: python run_models.py                      # everything (GPU needed for the TabPFN models)
       python run_models.py --quick              # small CPU run, not the numbers of the paper
       python run_models.py --analyses main --models dummy,ridge --schemes S2 --n-trials 2 --tag smoke

Analyses: main, sens1, sens2, sens3, importance, forward, tabpfn_noytf, simple, forward_interpret
("all" = every one, in this order).
simple = post-hoc KNN and SVR on the S1 and S2 folds (results/simple/, comparable with results/main/) and on the
         saved S4 folds of forward (results/simple_forward/, comparable with results/forward/); CPU only.
forward_interpret = on the saved S4 folds: ridge, CatBoost and TabICLv2 with GAD-7 + PSS-10 only (results/forward_gadpss/)
         and their permutation importance (results/forward_interpret/); GPU needed for TabICLv2.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from tfmshift.forward_interpret import run_forward_permutation, run_forward_reduced  # noqa: E402
from tfmshift.models import POSTHOC  # noqa: E402
from tfmshift.runner import MODELS, require_cuda  # noqa: E402
from tfmshift.sensitivity import ANALYSES, models_needing_cuda, run_sensitivity, run_simple_forward  # noqa: E402
from tfmshift.workflow import load_config, run_main  # noqa: E402

ALL_ANALYSES = ["main", *ANALYSES, "tabpfn_noytf", "simple", "forward_interpret"]
QUICK = {"analyses": "main", "models": "dummy,ridge,xgboost", "schemes": "S1,S2", "n_trials": 2, "tag": "quick"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyses", default=",".join(ALL_ANALYSES),
                    help="comma list or 'all'; valid names: " + ", ".join(ALL_ANALYSES)
                    + " (default: %(default)s)")
    ap.add_argument("--models", default="all",
                    help="comma list or 'all'; used by main, sens1, sens2 and forward (default: %(default)s)")
    ap.add_argument("--schemes", default="S1,S2,S3", help="main only (default: %(default)s)")
    ap.add_argument("--n-trials", type=int, default=None, help="tuning trials (default: n_trials from config)")
    ap.add_argument("--tag", default="main", help="main only: results/<tag>/ (default: %(default)s)")
    ap.add_argument("--quick", action="store_true",
                    help="overrides the other options; same as --analyses main --models dummy,ridge,xgboost --schemes S1,S2 "
                         "--n-trials 2 --tag quick (CPU; not the numbers of the paper)")
    return ap


def resolve(args: argparse.Namespace) -> dict:
    if args.quick:
        args = argparse.Namespace(**{**vars(args), **QUICK})
    analyses = ALL_ANALYSES if args.analyses == "all" else [a.strip() for a in args.analyses.split(",")]
    unknown = sorted(set(analyses) - set(ALL_ANALYSES))
    if unknown:
        build_parser().error(f"unknown analyses: {unknown}; valid: {ALL_ANALYSES}")
    models = MODELS if args.models == "all" else [m.strip() for m in args.models.split(",")]
    return {"analyses": analyses, "models": list(models), "n_trials": args.n_trials, "tag": args.tag,
            "schemes": {s.strip() for s in args.schemes.split(",")}}


def main(argv: list[str] | None = None) -> None:
    r = resolve(build_parser().parse_args(argv))
    cfg = load_config(ROOT)
    needed = (r["models"] if "main" in r["analyses"] else []) + models_needing_cuda(r["analyses"], r["models"])
    needed += ["tabpfn_v2_noytf"] if "tabpfn_noytf" in r["analyses"] else []
    needed += ["tabicl_v2"] if "forward_interpret" in r["analyses"] else []
    try:
        require_cuda(needed)  # fail before writing anything
    except RuntimeError as e:
        raise SystemExit(f"{e} On a CPU-only machine use --quick, or pass only classic models, "
                         "e.g. --analyses main --models dummy,ridge,rf,xgboost,lightgbm,catboost,mlp.")
    try:
        if "main" in r["analyses"]:
            run_main(ROOT, cfg, r["models"], r["schemes"], r["n_trials"], r["tag"])
        sens = [a for a in ANALYSES if a in r["analyses"]]
        if sens:
            run_sensitivity(ROOT, cfg, sens, r["models"], r["n_trials"])
        if "tabpfn_noytf" in r["analyses"]:
            run_main(ROOT, cfg, ["tabpfn_v2_noytf"], {"S1"}, r["n_trials"], "sens_tabpfn_noytf")
        if "simple" in r["analyses"]:
            run_main(ROOT, cfg, POSTHOC, {"S1", "S2"}, r["n_trials"], "simple")
            run_simple_forward(ROOT, cfg, r["n_trials"])
        if "forward_interpret" in r["analyses"]:
            run_forward_reduced(ROOT, cfg, r["n_trials"])
            run_forward_permutation(ROOT, cfg)
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
