"""Differential oracle tests against scikit-learn, scipy, and statsmodels."""

from __future__ import annotations

import math

import numpy as np
from statsmodels.stats.nonparametric import rank_compare_2indep

from roccheck.audit import audit_case, audit_degenerate_edge_cases, audit_scipy_exact_ties
from roccheck.intervals import delong_brunner_munzel_ci


def test_differential_audit_matches_exact_to_machine_precision() -> None:
    rng = np.random.default_rng(777)
    y = np.array([1] * 25 + [0] * 175, dtype=np.int8)
    s = np.concatenate([rng.normal(1.8, 1.0, 25), rng.normal(0.0, 1.0, 175)])

    res = audit_case("diff_test", y, s)
    assert res.exact_roc_trapezoid_matches_mw
    assert res.sklearn_roc_abs_err < 1e-14
    assert res.sklearn_roc_drop_int_err < 1e-14
    assert res.scipy_mwu_abs_err < 1e-14
    assert res.statsmodels_prob1_abs_err < 1e-14
    assert res.fast_delong_var_abs_err is not None and res.fast_delong_var_abs_err < 1e-14
    assert res.statsmodels_var_abs_err is not None and res.statsmodels_var_abs_err < 1e-14
    assert res.sklearn_ap_abs_err < 1e-14
    assert res.sklearn_trap_abs_err < 1e-14

    # Verify our Brunner-Munzel t-df CI matches statsmodels rank_compare_2indep(use_t=True)
    sm_res = rank_compare_2indep(s[y == 1], s[y == 0], use_t=True)
    sm_lo, sm_hi = sm_res.conf_int()
    ours = delong_brunner_munzel_ci(y, s, clip=False)
    assert math.isclose(ours.lower, float(sm_lo), abs_tol=1e-13)
    assert math.isclose(ours.upper, float(sm_hi), abs_tol=1e-13)


def test_scipy_exact_ignores_ties_silently_while_permutation_matches_exact() -> None:
    rows = audit_scipy_exact_ties()
    by_name = {r["name"]: r for r in rows}

    # Untied control matches exact Fraction oracle
    ctrl = by_name["untied_control_5v5"]
    assert abs(ctrl["scipy_exact_greater_err"]) < 1e-14
    assert ctrl["scipy_perm_greater_err"] < 1e-14

    # Tied 4v4 case: scipy method='exact' is off by -5/70 (~ -0.0714) without warning,
    # whereas PermutationMethod() matches exact Fraction oracle
    tied = by_name["binary_tied_4v4"]
    assert tied["scipy_exact_warnings"] == []
    assert abs(tied["scipy_exact_greater_err"] - (-5.0 / 70.0)) < 1e-14
    assert tied["scipy_perm_greater_err"] < 1e-14


def test_degenerate_edge_cases_captured() -> None:
    rows = audit_degenerate_edge_cases()
    by_name = {r["name"]: r for r in rows}

    assert by_name["single_class_pos"]["sklearn_roc_auc"] == "nan"
    assert by_name["single_class_neg"]["sklearn_roc_auc"] == "nan"
    assert by_name["perfect_sep_5v95"]["statsmodels_ci_t"] == ["nan", "nan"]
    assert by_name["all_tied_rare_p001"]["exact_step_ap"] == 0.001
    assert by_name["all_tied_rare_p001"]["exact_trap_pr_auc"] == 0.5005
    assert "ValueError" in str(by_name["contains_inf"]["sklearn_roc_auc"])
