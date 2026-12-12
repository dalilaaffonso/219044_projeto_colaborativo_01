"""Build the tables and figures from the saved results (results/<tag>/).

Usage: python analyze_results.py
       python analyze_results.py --quick               # only results/quick/
       python analyze_results.py --tag smoke --reference-tag smoke   # a custom run_models.py --tag run
       python analyze_results.py --control lightgbm    # GBDT control override for the main report

Steps whose results/<tag>/metrics.csv is missing are skipped.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from tfmshift.noytf_report import report_tabpfn_noytf  # noqa: E402
from tfmshift.paper_figures import make_paper_figures, make_s4_figures  # noqa: E402
from tfmshift.forward_interpret import report_forward_permutation, report_forward_reduced  # noqa: E402
from tfmshift.simple_report import report_simple, report_simple_forward  # noqa: E402
from tfmshift.subgroups import write_subgroups  # noqa: E402
from tfmshift.workflow import load_config, report_tag  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="overrides the other options; only report the results/quick/ run of run_models.py --quick")
    ap.add_argument("--tag", default="main",
                    help="report only results/<tag>/ (no sensitivity, subgroup or paper-figure steps) "
                         "when it is not 'main' (default: %(default)s)")
    ap.add_argument("--reference-tag", default="main",
                    help="tag providing the reference S1/S2 results for --tag (default: %(default)s)")
    ap.add_argument("--control", default=None,
                    help="GBDT used as control in the main report (default: best GBDT by mean S1 RMSE)")
    return ap


def _has(tag: str) -> bool:
    if (ROOT / "results" / tag / "metrics.csv").exists():
        return True
    print(f"skip {tag}: results/{tag}/metrics.csv not found")
    return False


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(ROOT)
    if args.quick:
        if _has("quick"):
            report_tag(ROOT, cfg, "quick", reference_tag="quick")
        return
    if args.tag != "main":
        if _has(args.tag):
            report_tag(ROOT, cfg, args.tag, reference_tag=args.reference_tag, control=args.control)
        return
    if not _has("main"):
        return
    report_tag(ROOT, cfg, "main", reference_tag=args.reference_tag, control=args.control)
    for tag in ("sens1", "sens2", "forward"):
        if _has(tag):
            report_tag(ROOT, cfg, tag, reference_tag="main")
    write_subgroups(ROOT, cfg, "main")
    if _has("sens_tabpfn_noytf"):
        try:
            report_tabpfn_noytf(ROOT)
        except ValueError as e:
            raise SystemExit(str(e))
    if _has("simple"):
        try:
            report_simple(ROOT)
            if _has("simple_forward"):
                report_simple_forward(ROOT)
        except ValueError as e:
            raise SystemExit(str(e))
    try:
        if _has("forward_gadpss"):
            report_forward_reduced(ROOT)
        if (ROOT / "results" / "forward_interpret" / "permutation.csv").exists():
            report_forward_permutation(ROOT)
    except ValueError as e:
        raise SystemExit(str(e))
    if (ROOT / "results" / "simple_forward" / "s4_vs_ridge.csv").exists():
        make_s4_figures(ROOT)
    else:
        print("skip S4 figure: results/simple_forward/s4_vs_ridge.csv not found")
    if all((ROOT / "results" / t / "metrics.csv").exists() for t in ("forward", "sens1")):
        make_paper_figures(ROOT)
    else:
        print("skip paper figures: results/forward/metrics.csv or results/sens1/metrics.csv not found")


if __name__ == "__main__":
    main()
