"""Verify that every quantitative table and headline claim in REPORT.md matches results/*.json."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORT = ROOT / "REPORT.md"


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _strip_bt(cell: str) -> str:
    return cell.replace("`", "").strip()


def _extract_section_table(report_text: str, heading_prefix: str) -> list[list[str]]:
    """Extract the first markdown table rows (excluding header & separator) under a heading."""
    lines = report_text.splitlines()
    in_section = False
    table_lines: list[str] = []
    for line in lines:
        if line.startswith(heading_prefix):
            in_section = True
            continue
        if in_section:
            if line.startswith("## ") or line.startswith("### "):
                break
            if line.strip().startswith("|"):
                table_lines.append(line.strip())
            elif table_lines:
                break
    assert len(table_lines) >= 3, f"Table under {heading_prefix!r} not found"
    rows: list[list[str]] = []
    for raw in table_lines[2:]:
        parts = [_strip_bt(p) for p in raw.strip("|").split("|")]
        rows.append(parts)
    return rows


def test_report_environment_matches_json() -> None:
    text = REPORT.read_text(encoding="utf-8")
    env = _load("environment.json")
    assert f"Python `{env['python']}`" in text
    assert f"`numpy {env['numpy']}`" in text
    assert f"`scipy {env['scipy']}`" in text
    assert f"`scikit-learn {env['scikit_learn']}`" in text
    assert f"`statsmodels {env['statsmodels']}`" in text


def test_report_section1_oracle_and_scipy_tables() -> None:
    text = REPORT.read_text(encoding="utf-8")
    ora = _load("oracle_audit.json")
    errs = ora["max_errors"]

    assert errs["all_roc_trapezoid_match_mw"] is True
    for key in (
        "max_sklearn_roc_abs_err",
        "max_sklearn_roc_drop_int_err",
        "max_scipy_mwu_abs_err",
        "max_statsmodels_prob1_abs_err",
        "max_fast_delong_var_abs_err",
        "max_statsmodels_var_abs_err",
        "max_sklearn_ap_abs_err",
        "max_sklearn_trap_abs_err",
    ):
        formatted = f"{errs[key]:.3e}"
        assert formatted in text, f"Expected {key}={formatted} in REPORT.md"

    # Section 1.2 scipy exact ties table
    rows = _extract_section_table(text, "### 1.2")
    by_name = {r["name"]: r for r in ora["scipy_exact_ties"]}
    assert len(rows) == len(by_name)
    for cols in rows:
        name = cols[0]
        rec = by_name[name]
        assert float(cols[1]) == rec["u_observed"]
        assert f"{rec['exact_p_greater']:.6f}" in cols[2]
        assert f"({rec['exact_p_greater_rational']})" in cols[2]
        assert cols[3] == f"{rec['scipy_exact_p_greater']:.6f}"
        assert cols[4] == f"{rec['scipy_exact_greater_err']:+.6f}"
        assert cols[5] == f"{rec['scipy_perm_greater_err']:.2e}"
        assert cols[6] == "none" and rec["scipy_exact_warnings"] == []


def test_report_section2_pr_inflation_table() -> None:
    text = REPORT.read_text(encoding="utf-8")
    pr = _load("pr_inflation.json")
    lookup = {(c["prevalence_target"], c["true_roc_auc"], c["regime"]): c for c in pr["cells"]}

    rows = _extract_section_table(text, "## 2. PR-AUC")
    assert len(rows) >= 15
    for cols in rows:
        p = float(cols[0])
        auc = float(cols[1])
        regime = cols[2]
        rec = lookup[(p, auc, regime)]
        assert cols[3] == f"{rec['mean_step_ap']:.4f}"
        assert cols[4] == f"{rec['mean_trap_pr_auc']:.4f}"
        assert cols[5] == f"{rec['mean_davis_goadrich']:.4f}"
        assert cols[6] == f"{rec['mean_trap_minus_step']:+.4f}"
        assert cols[7] == f"{rec['frac_inflated']:.3f}"


def test_report_section3_ci_coverage_tables() -> None:
    text = REPORT.read_text(encoding="utf-8")
    ci = _load("ci_coverage.json")

    # 3.1 Main binormal grid
    bin_lookup = {(c["n_pos"], c["n"], c["true_auc"]): c for c in ci["binormal_cells"]}
    rows_31 = _extract_section_table(text, "### 3.1")
    assert len(rows_31) >= 15
    for cols in rows_31:
        n_pos_s, n_s = cols[0].split("/")
        key = (int(n_pos_s), int(n_s), float(cols[1]))
        rec = bin_lookup[key]
        m = rec["methods"]
        assert cols[2] == f"{rec['auc_eq_1_rate']:.3f}"
        assert cols[3] == f"{m['delong_wald']['coverage']:.3f}"
        assert cols[4] == f"{m['brunner_munzel_t']['coverage']:.3f}"
        assert cols[5] == f"{m['delong_logit']['coverage']:.3f}"
        assert cols[6] == f"{m['hanley_mcneil']['coverage']:.3f}"
        assert cols[7] == f"{m['newcombe_m5']['coverage']:.3f}"
        assert cols[8] == f"{m['hm_score_asym']['coverage']:.3f}"
        assert cols[9] == f"{m['delong_wald']['overshoot_rate']:.3f}"

    # 3.2 DGP sensitivity
    dgp_lookup = {
        (c["dgp"], c["n_pos"], c["n"], c["true_auc"]): c for c in ci["dgp_sensitivity_cells"]
    }
    rows_32 = _extract_section_table(text, "### 3.2")
    assert len(rows_32) == len(dgp_lookup)
    for cols in rows_32:
        dgp = cols[0]
        n_pos_s, n_s = cols[1].split("/")
        rec = dgp_lookup[(dgp, int(n_pos_s), int(n_s), float(cols[2]))]
        m = rec["methods"]
        assert cols[3] == f"{rec['auc_eq_1_rate']:.3f}"
        assert cols[4] == f"{m['delong_wald']['coverage']:.3f}"
        assert cols[5] == f"{m['delong_logit']['coverage']:.3f}"
        m5 = m["newcombe_m5"]
        hm = m["hm_score_asym"]
        assert f"{m5['coverage']:.3f}" in cols[6]
        assert f"[{m5['coverage_ci'][0]:.3f}, {m5['coverage_ci'][1]:.3f}]" in cols[6]
        assert f"{hm['coverage']:.3f}" in cols[7]
        assert f"[{hm['coverage_ci'][0]:.3f}, {hm['coverage_ci'][1]:.3f}]" in cols[7]

    # 3.3 Bootstrap cells
    boot_lookup = {(c["n_pos"], c["n"], c["true_auc"]): c for c in ci["bootstrap_cells"]}
    rows_33 = _extract_section_table(text, "### 3.3")
    assert len(rows_33) == len(boot_lookup)
    for cols in rows_33:
        n_pos_s, n_s = cols[0].split("/")
        rec = boot_lookup[(int(n_pos_s), int(n_s), float(cols[1]))]
        m = rec["methods"]
        assert cols[2] == f"{rec['auc_eq_1_rate']:.3f}"
        assert cols[3] == f"{m['bootstrap_percentile']['coverage']:.3f}"
        assert cols[4] == f"{m['bootstrap_bca']['coverage']:.3f}"
        assert cols[5] == f"{m['delong_wald']['coverage']:.3f}"
        assert cols[6] == f"{m['delong_logit']['coverage']:.3f}"
        assert cols[7] == f"{m['newcombe_m5']['coverage']:.3f}"
        assert cols[8] == f"{m['hm_score_asym']['coverage']:.3f}"


def test_report_section4_paired_and_binned_tables() -> None:
    text = REPORT.read_text(encoding="utf-8")
    pt = _load("paired_and_ties.json")

    paired_lookup = {
        (c["n_pos"], c["n"], c["true_auc"], c["rho"]): c for c in pt["paired_delong_null"]
    }
    rows_41 = _extract_section_table(text, "### 4.1")
    assert len(rows_41) >= 10
    for cols in rows_41:
        n_pos_s, n_s = cols[0].split("/")
        rec = paired_lookup[(int(n_pos_s), int(n_s), float(cols[1]), float(cols[2]))]
        assert cols[3] == f"{rec['type1_error']:.4f}"
        lo, hi = rec["type1_error_ci"]
        assert cols[4] == f"[{lo:.4f}, {hi:.4f}]"
        assert cols[5] == f"{rec['zero_var_rate']:.4f}"

    binned_lookup = {r["label"]: r for r in pt["binned_score_distortions"]}
    rows_42 = _extract_section_table(text, "### 4.2")
    assert len(rows_42) == len(binned_lookup)
    for cols in rows_42:
        rec = binned_lookup[cols[0]]
        assert cols[1] == f"{rec['mean_roc_auc']:.4f}"
        assert cols[2] == f"{rec['roc_auc_loss_vs_true']:+.4f}"
        assert cols[3] == f"{rec['mean_delong_se']:.4f}"
        assert cols[4] == f"{rec['empirical_roc_sd']:.4f}"
        assert cols[5] == f"{rec['mean_step_ap']:.4f}"
        assert cols[6] == f"{rec['mean_trap_pr_auc']:.4f}"
        assert cols[7] == f"{rec['mean_davis_goadrich']:.4f}"
        assert cols[8] == f"{rec['mean_trap_minus_step']:+.4f}"

    # Verify the monotonic degradation paradox explicitly in results/
    trap_seq = [
        binned_lookup[lbl]["mean_trap_pr_auc"]
        for lbl in (
            "100_prob_bins",
            "20_prob_bins",
            "10_prob_bins",
            "5_prob_bins",
            "3_prob_bins",
            "2_prob_bins",
        )
    ]
    step_seq = [
        binned_lookup[lbl]["mean_step_ap"]
        for lbl in (
            "continuous",
            "100_prob_bins",
            "20_prob_bins",
            "10_prob_bins",
            "5_prob_bins",
            "3_prob_bins",
            "2_prob_bins",
        )
    ]
    assert all(a < b for a, b in zip(trap_seq, trap_seq[1:], strict=False))
    assert all(a > b for a, b in zip(step_seq, step_seq[1:], strict=False))
    diff_2bin = (
        binned_lookup["2_prob_bins"]["mean_trap_pr_auc"]
        - binned_lookup["continuous"]["mean_trap_pr_auc"]
    )
    assert math.isclose(diff_2bin, 0.0457, abs_tol=1e-4)

    # Confirm no personal paths or AI attribution appear in REPORT.md or README.md
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    for doc in (text, readme_text):
        assert not re.search(
            r"C:\\Users|/Users/|/home/|Co-Authored-By|generated with", doc, re.IGNORECASE
        )
