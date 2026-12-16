"""Command-line interface for roccheck: verify, study, and report."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from roccheck.report import format_summary_text, load_results, save_json
from roccheck.studies import (
    collect_environment,
    run_ci_coverage_study,
    run_oracle_audit,
    run_paired_and_ties_study,
    run_pr_inflation_study,
)


def _cmd_verify(args: argparse.Namespace) -> int:
    """Run exact rational oracle differential verification against installed libraries."""
    t0 = time.perf_counter()
    ora = run_oracle_audit(seed=args.seed)
    errs = ora["max_errors"]
    dt = time.perf_counter() - t0

    print(f"roccheck verify completed in {dt:.2f}s ({len(ora['cases'])} oracle cases)")
    print(f"  exact ROC trapezoid == exact Mann-Whitney: {errs['all_roc_trapezoid_match_mw']}")
    print(f"  max |sklearn roc_auc - exact|:      {errs['max_sklearn_roc_abs_err']:.3e}")
    print(f"  max |scipy mwu - exact|:            {errs['max_scipy_mwu_abs_err']:.3e}")
    print(f"  max |statsmodels prob1 - exact|:    {errs['max_statsmodels_prob1_abs_err']:.3e}")
    print(f"  max |fast DeLong var - exact|:      {errs['max_fast_delong_var_abs_err']:.3e}")
    print(f"  max |statsmodels var_prob - exact|: {errs['max_statsmodels_var_abs_err']:.3e}")
    print(f"  max |sklearn AP - exact step AP|:   {errs['max_sklearn_ap_abs_err']:.3e}")
    print(f"  max |sklearn trap - exact trap|:    {errs['max_sklearn_trap_abs_err']:.3e}")

    tol = 1e-12
    ok = (
        errs["all_roc_trapezoid_match_mw"]
        and errs["max_sklearn_roc_abs_err"] < tol
        and errs["max_scipy_mwu_abs_err"] < tol
        and errs["max_statsmodels_prob1_abs_err"] < tol
        and errs["max_fast_delong_var_abs_err"] < tol
        and errs["max_statsmodels_var_abs_err"] < tol
        and errs["max_sklearn_ap_abs_err"] < tol
        and errs["max_sklearn_trap_abs_err"] < tol
    )
    if not ok:
        print("ERROR: oracle verification tolerance exceeded!", file=sys.stderr)
        return 1
    return 0


def _cmd_study(args: argparse.Namespace) -> int:
    """Run all four reproducible studies and save JSON artifacts under --out-dir."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    n_pr_reps = 40 if args.quick else args.pr_reps
    n_ci_reps = 100 if args.quick else args.ci_reps
    n_boot_reps = 50 if args.quick else args.boot_reps
    n_boot = 60 if args.quick else args.n_boot
    n_paired_reps = 100 if args.quick else args.paired_reps
    n_binned_reps = 40 if args.quick else args.binned_reps

    env = collect_environment()
    save_json(out_dir / "environment.json", env)

    t0 = time.perf_counter()
    ora = run_oracle_audit(seed=202601)
    save_json(out_dir / "oracle_audit.json", ora)
    print(f"[1/4] oracle_audit.json written ({time.perf_counter() - t0:.2f}s)", flush=True)

    t0 = time.perf_counter()
    pr = run_pr_inflation_study(n=args.pr_n, n_reps=n_pr_reps, seed=202602)
    save_json(out_dir / "pr_inflation.json", pr)
    print(f"[2/4] pr_inflation.json written ({time.perf_counter() - t0:.2f}s)", flush=True)

    t0 = time.perf_counter()
    ci = run_ci_coverage_study(
        n_reps=n_ci_reps,
        n_reps_boot=n_boot_reps,
        n_boot=n_boot,
        seed=202603,
    )
    save_json(out_dir / "ci_coverage.json", ci)
    print(f"[3/4] ci_coverage.json written ({time.perf_counter() - t0:.2f}s)", flush=True)

    t0 = time.perf_counter()
    pt = run_paired_and_ties_study(
        n_reps_paired=n_paired_reps,
        n_reps_binned=n_binned_reps,
        seed=202604,
    )
    save_json(out_dir / "paired_and_ties.json", pt)
    print(f"[4/4] paired_and_ties.json written ({time.perf_counter() - t0:.2f}s)", flush=True)

    print(f"All studies finished in {time.perf_counter() - t_all:.2f}s -> {out_dir}", flush=True)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    """Read results/*.json and print (or write) a summary report."""
    results = load_results(Path(args.results_dir))
    summary = format_summary_text(results)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(summary, encoding="utf-8")
        print(f"Summary written to {out_path}")
    else:
        print(summary, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="roccheck",
        description=(
            "Exact rational references and numerical audits for ROC-AUC, PR-AUC, and DeLong CIs."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Verify libraries against exact Fraction oracles.")
    p_ver.add_argument("--seed", type=int, default=202601, help="Seed for random audit cases.")
    p_ver.set_defaults(func=_cmd_verify)

    p_stu = sub.add_parser("study", help="Run all reproducible empirical studies.")
    p_stu.add_argument("--out-dir", default="results", help="Directory for output JSON files.")
    p_stu.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced replications for smoke testing.",
    )
    p_stu.add_argument("--pr-n", type=int, default=5000, help="Sample size per PR-AUC draw.")
    p_stu.add_argument("--pr-reps", type=int, default=400, help="Replications per PR-AUC cell.")
    p_stu.add_argument("--ci-reps", type=int, default=2000, help="Replications per CI cell.")
    p_stu.add_argument("--boot-reps", type=int, default=2000, help="Replications per boot cell.")
    p_stu.add_argument("--n-boot", type=int, default=300, help="Bootstrap resamples per draw.")
    p_stu.add_argument(
        "--paired-reps",
        type=int,
        default=2000,
        help="Replications per paired DeLong cell.",
    )
    p_stu.add_argument(
        "--binned-reps",
        type=int,
        default=500,
        help="Replications per binning cell.",
    )
    p_stu.set_defaults(func=_cmd_study)

    p_rep = sub.add_parser("report", help="Render summary tables from saved results/*.json.")
    p_rep.add_argument(
        "--results-dir",
        default="results",
        help="Directory containing study JSON files.",
    )
    p_rep.add_argument("--out", default=None, help="Optional output file path.")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
