"""Result serialization and markdown table rendering from saved study JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_json(path: Path, payload: dict[str, Any]) -> None:
    """Write deterministic formatted JSON (converting NaN/Inf safely)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=True) + "\n"
    path.write_text(text, encoding="utf-8")


def load_results(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Load all expected study JSON files from results_dir."""
    expected = (
        "environment.json",
        "oracle_audit.json",
        "pr_inflation.json",
        "ci_coverage.json",
        "paired_and_ties.json",
    )
    loaded: dict[str, dict[str, Any]] = {}
    for fname in expected:
        fpath = results_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(
                f"Missing required result file: {fpath}. Run `roccheck study` first."
            )
        loaded[fname.removesuffix(".json")] = json.loads(fpath.read_text(encoding="utf-8"))
    return loaded


def format_summary_text(results: dict[str, dict[str, Any]]) -> str:
    """Build a concise plain-text / markdown summary directly from results/*.json."""
    env = results["environment"]
    ora = results["oracle_audit"]
    pr = results["pr_inflation"]
    ci = results["ci_coverage"]
    pt = results["paired_and_ties"]

    lines: list[str] = [
        "# roccheck Study Summary (generated from results/)",
        "",
        (
            f"Environment: Python {env['python']} | numpy {env['numpy']} | "
            f"scipy {env['scipy']} | scikit-learn {env['scikit_learn']} | "
            f"statsmodels {env['statsmodels']}"
        ),
        "",
        "## 1. Exact Oracle Differential Audit",
        f"- Max |sklearn roc_auc - exact|: {ora['max_errors']['max_sklearn_roc_abs_err']:.3e}",
        f"- Max |scipy mwu - exact|: {ora['max_errors']['max_scipy_mwu_abs_err']:.3e}",
        (
            "- Max |statsmodels prob1 - exact|: "
            f"{ora['max_errors']['max_statsmodels_prob1_abs_err']:.3e}"
        ),
        (
            "- Max |statsmodels var_prob - exact DeLong|: "
            f"{ora['max_errors']['max_statsmodels_var_abs_err']:.3e}"
        ),
        f"- Max |sklearn AP - exact step AP|: {ora['max_errors']['max_sklearn_ap_abs_err']:.3e}",
        (
            "- Max |sklearn trap PR - exact trap PR|: "
            f"{ora['max_errors']['max_sklearn_trap_abs_err']:.3e}"
        ),
        "",
        "## 2. PR-AUC Sign Flip & Silent Inflation (trap PR - step AP)",
        "| p | true AUC | regime | step AP | trap PR | DG PR | trap - step | frac(trap>step) |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]

    for c in pr["cells"]:
        if c["prevalence_target"] in (0.001, 0.01, 0.05) and c["true_roc_auc"] in (
            0.50,
            0.95,
            0.99,
        ):
            lines.append(
                f"| {c['prevalence_target']:.3f} | {c['true_roc_auc']:.2f} | {c['regime']} | "
                f"{c['mean_step_ap']:.4f} | {c['mean_trap_pr_auc']:.4f} | "
                f"{c['mean_davis_goadrich']:.4f} | {c['mean_trap_minus_step']:+.4f} | "
                f"{c['frac_inflated']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Finite-Sample 95% ROC-AUC CI Coverage (Binormal, R="
            + str(ci["n_reps"])
            + " per cell)",
            (
                "| n_pos/n | true AUC | P(AUC=1) | DeLong Wald | BM-t (SM) | "
                "Logit-DL | Newcombe M5 | HM-Score Asym |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in ci["binormal_cells"]:
        m = c["methods"]
        lines.append(
            f"| {c['n_pos']}/{c['n']} | {c['true_auc']:.3f} | {c['auc_eq_1_rate']:.3f} | "
            f"{m['delong_wald']['coverage']:.3f} | {m['brunner_munzel_t']['coverage']:.3f} | "
            f"{m['delong_logit']['coverage']:.3f} | {m['newcombe_m5']['coverage']:.3f} | "
            f"{m['hm_score_asym']['coverage']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Paired DeLong Null Type I Error (nominal 0.05, R="
            + str(pt["n_reps_paired"])
            + " per cell)",
            "| n_pos/n | true AUC | rho | Type I err | 95% CP CI | var_diff=0 rate |",
            "|---|---:|---:|---:|---|---:|",
        ]
    )
    for c in pt["paired_delong_null"]:
        lo, hi = c["type1_error_ci"]
        lines.append(
            f"| {c['n_pos']}/{c['n']} | {c['true_auc']:.2f} | {c['rho']:.1f} | "
            f"{c['type1_error']:.4f} | [{lo:.4f}, {hi:.4f}] | {c['zero_var_rate']:.4f} |"
        )

    return "\n".join(lines) + "\n"
