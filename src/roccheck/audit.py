"""Differential audits comparing installed Python statistical libraries against exact oracles."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import PermutationMethod, mannwhitneyu
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from statsmodels.stats.nonparametric import rank_compare_2indep

from roccheck.exact import (
    exact_average_precision,
    exact_delong,
    exact_permutation_test,
    exact_pr_auc_trapezoid,
    exact_roc_auc,
    exact_roc_curve_trapezoid,
    pr_auc_davis_goadrich,
)
from roccheck.fast import fast_delong, fast_pr_metrics


@dataclass(frozen=True)
class OracleCaseResult:
    """Single differential audit case comparing exact rational oracles vs libraries."""

    name: str
    n_pos: int
    n_neg: int
    has_ties: bool
    exact_roc_auc: str
    exact_roc_auc_float: float
    exact_roc_trapezoid_matches_mw: bool
    sklearn_roc_auc: float
    sklearn_roc_abs_err: float
    sklearn_roc_drop_int_err: float
    scipy_mwu_auc: float
    scipy_mwu_abs_err: float
    statsmodels_prob1: float
    statsmodels_prob1_abs_err: float
    exact_delong_var: str | None
    exact_delong_var_float: float | None
    fast_delong_var: float | None
    fast_delong_var_abs_err: float | None
    statsmodels_var_prob: float | None
    statsmodels_var_abs_err: float | None
    statsmodels_ci_t: list[float] | None
    statsmodels_ci_warnings: list[str]
    exact_step_ap: str
    exact_step_ap_float: float
    sklearn_ap: float
    sklearn_ap_abs_err: float
    exact_trap_pr_auc: str
    exact_trap_pr_auc_float: float
    sklearn_trap_pr_auc: float
    sklearn_trap_abs_err: float
    davis_goadrich_pr_auc: float
    trap_minus_step: float


def audit_case(
    name: str,
    y_true: NDArray[np.int8],
    y_score: NDArray[np.float64],
) -> OracleCaseResult:
    """Run all exact rational oracles and library implementations on a single test case."""
    ex_roc = exact_roc_auc(y_true, y_score)
    ex_roc_trap, _ = exact_roc_curve_trapezoid(y_true, y_score)
    ex_dl = exact_delong(y_true, y_score)
    ex_ap = exact_average_precision(y_true, y_score)
    ex_trap = exact_pr_auc_trapezoid(y_true, y_score)
    dg_pr = pr_auc_davis_goadrich(y_true, y_score)

    f_dl = fast_delong(y_true, y_score)
    _f_ap, _f_trap, _f_dg = fast_pr_metrics(y_true, y_score)

    sk_roc = float(roc_auc_score(y_true, y_score))
    fpr_d, tpr_d, _ = roc_curve(y_true, y_score, drop_intermediate=True)
    sk_roc_drop = float(sk_auc(fpr_d, tpr_d))

    pos_s = y_score[y_true == 1]
    neg_s = y_score[y_true == 0]
    mwu = mannwhitneyu(pos_s, neg_s, alternative="two-sided", method="asymptotic")
    scipy_auc = float(mwu.statistic) / float(pos_s.shape[0] * neg_s.shape[0])

    sm_warnings: list[str] = []
    sm_var_prob: float | None = None
    sm_var_err: float | None = None
    sm_ci: list[float] | None = None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sm_res = rank_compare_2indep(pos_s, neg_s, use_t=True)
        sm_prob1 = float(sm_res.prob1)
        if ex_dl.variance is not None:
            sm_var_prob = float(sm_res.var_prob)
            sm_var_err = abs(sm_var_prob - float(ex_dl.variance))
            ci_lo, ci_hi = sm_res.conf_int()
            sm_ci = [float(ci_lo), float(ci_hi)]
        sm_warnings = [str(item.message) for item in w]

    sk_ap = float(average_precision_score(y_true, y_score))
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    sk_trap = float(sk_auc(rec, prec))

    ex_roc_f = float(ex_roc)
    ex_ap_f = float(ex_ap)
    ex_trap_f = float(ex_trap)
    ex_var_f = float(ex_dl.variance) if ex_dl.variance is not None else None
    fast_var = f_dl.variance if ex_dl.variance is not None else None
    fast_var_err = (
        abs(fast_var - ex_var_f) if (fast_var is not None and ex_var_f is not None) else None
    )

    return OracleCaseResult(
        name=name,
        n_pos=ex_dl.n_pos,
        n_neg=ex_dl.n_neg,
        has_ties=ex_dl.has_ties,
        exact_roc_auc=str(ex_roc),
        exact_roc_auc_float=ex_roc_f,
        exact_roc_trapezoid_matches_mw=(ex_roc == ex_roc_trap),
        sklearn_roc_auc=sk_roc,
        sklearn_roc_abs_err=abs(sk_roc - ex_roc_f),
        sklearn_roc_drop_int_err=abs(sk_roc_drop - ex_roc_f),
        scipy_mwu_auc=scipy_auc,
        scipy_mwu_abs_err=abs(scipy_auc - ex_roc_f),
        statsmodels_prob1=sm_prob1,
        statsmodels_prob1_abs_err=abs(sm_prob1 - ex_roc_f),
        exact_delong_var=str(ex_dl.variance) if ex_dl.variance is not None else None,
        exact_delong_var_float=ex_var_f,
        fast_delong_var=fast_var,
        fast_delong_var_abs_err=fast_var_err,
        statsmodels_var_prob=sm_var_prob,
        statsmodels_var_abs_err=sm_var_err,
        statsmodels_ci_t=sm_ci,
        statsmodels_ci_warnings=sm_warnings,
        exact_step_ap=str(ex_ap),
        exact_step_ap_float=ex_ap_f,
        sklearn_ap=sk_ap,
        sklearn_ap_abs_err=abs(sk_ap - ex_ap_f),
        exact_trap_pr_auc=str(ex_trap),
        exact_trap_pr_auc_float=ex_trap_f,
        sklearn_trap_pr_auc=sk_trap,
        sklearn_trap_abs_err=abs(sk_trap - ex_trap_f),
        davis_goadrich_pr_auc=dg_pr,
        trap_minus_step=ex_trap_f - ex_ap_f,
    )


def audit_scipy_exact_ties() -> list[dict[str, Any]]:
    """Compare scipy.stats.mannwhitneyu(method='exact'|'asymptotic'|PermutationMethod) vs exact."""
    cases: list[tuple[str, list[int], list[float]]] = [
        ("binary_tied_4v4", [1, 1, 1, 1, 0, 0, 0, 0], [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        ("half_int_u_3v3", [1, 1, 1, 0, 0, 0], [2.0, 1.0, 0.0, 1.0, 0.0, 0.0]),
        (
            "three_level_5v7",
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            [2.0, 2.0, 2.0, 1.0, 0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        ),
        (
            "untied_control_5v5",
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            [9.0, 8.0, 6.0, 5.0, 2.0, 7.0, 4.0, 3.0, 1.0, 0.0],
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, y_list, s_list in cases:
        y = np.asarray(y_list, dtype=np.int8)
        s = np.asarray(s_list, dtype=np.float64)
        pos = s[y == 1]
        neg = s[y == 0]
        ex = exact_permutation_test(y, s)

        with warnings.catch_warnings(record=True) as w_ex:
            warnings.simplefilter("always")
            res_ex_g = mannwhitneyu(pos, neg, alternative="greater", method="exact")
            res_ex_2 = mannwhitneyu(pos, neg, alternative="two-sided", method="exact")
            exact_warn = [str(m.message) for m in w_ex]

        res_as_g = mannwhitneyu(pos, neg, alternative="greater", method="asymptotic")
        res_as_2 = mannwhitneyu(pos, neg, alternative="two-sided", method="asymptotic")
        perm_method = PermutationMethod()
        res_pm_g = mannwhitneyu(pos, neg, alternative="greater", method=perm_method)
        res_pm_2 = mannwhitneyu(pos, neg, alternative="two-sided", method=perm_method)

        rows.append(
            {
                "name": name,
                "n_pos": ex.n_pos,
                "n_neg": ex.n_neg,
                "u_observed": float(ex.u_observed),
                "exact_p_greater": float(ex.p_greater),
                "exact_p_greater_rational": str(ex.p_greater),
                "exact_p_two_sided_doubled": float(ex.p_two_sided_doubled),
                "exact_p_two_sided_symmetric": float(ex.p_two_sided_symmetric),
                "scipy_exact_p_greater": float(res_ex_g.pvalue),
                "scipy_exact_p_two_sided": float(res_ex_2.pvalue),
                "scipy_exact_greater_err": float(res_ex_g.pvalue) - float(ex.p_greater),
                "scipy_exact_two_sided_err": float(res_ex_2.pvalue) - float(ex.p_two_sided_doubled),
                "scipy_exact_warnings": exact_warn,
                "scipy_asymptotic_p_greater": float(res_as_g.pvalue),
                "scipy_asymptotic_p_two_sided": float(res_as_2.pvalue),
                "scipy_perm_p_greater": float(res_pm_g.pvalue),
                "scipy_perm_p_two_sided": float(res_pm_2.pvalue),
                "scipy_perm_greater_err": abs(float(res_pm_g.pvalue) - float(ex.p_greater)),
            }
        )
    return rows


def audit_degenerate_edge_cases() -> list[dict[str, Any]]:
    """Audit degenerate and extreme-float edge cases across sklearn, scipy, and statsmodels."""
    cases: list[tuple[str, NDArray[np.int8], NDArray[np.float64]]] = [
        ("single_class_pos", np.array([1, 1, 1], dtype=np.int8), np.array([0.1, 0.2, 0.3])),
        ("single_class_neg", np.array([0, 0, 0], dtype=np.int8), np.array([0.1, 0.2, 0.3])),
        (
            "all_tied_rare_p001",
            np.array([1] * 1 + [0] * 999, dtype=np.int8),
            np.zeros(1000, dtype=np.float64),
        ),
        (
            "perfect_sep_5v95",
            np.array([1] * 5 + [0] * 95, dtype=np.int8),
            np.array([10.0] * 5 + [0.0] * 95, dtype=np.float64),
        ),
        (
            "single_pos_1v99",
            np.array([1] + [0] * 99, dtype=np.int8),
            np.concatenate([np.array([10.0]), np.linspace(0.0, 9.0, 99)]),
        ),
        (
            "subnormal_floats",
            np.array([1, 0, 1, 0], dtype=np.int8),
            np.array([1e-320, 0.0, 2e-320, 1e-320], dtype=np.float64),
        ),
        (
            "extreme_float64_1e308",
            np.array([1, 0, 1, 0], dtype=np.int8),
            np.array([1e308, 1e307, 1e308, -1e308], dtype=np.float64),
        ),
        (
            "ulp_adjacent_1_0",
            np.array([1, 0, 1, 0], dtype=np.int8),
            np.array([1.0 + 2.220446049250313e-16, 1.0, 1.0, 1.0 - 1.1102230246251565e-16]),
        ),
        (
            "contains_inf",
            np.array([1, 0, 1, 0], dtype=np.int8),
            np.array([np.inf, 0.0, 1.0, -np.inf], dtype=np.float64),
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, y, s in cases:
        row: dict[str, Any] = {"name": name}

        # Exact oracle
        try:
            row["exact_roc_auc"] = float(exact_roc_auc(y, s))
            row["exact_step_ap"] = float(exact_average_precision(y, s))
            row["exact_trap_pr_auc"] = float(exact_pr_auc_trapezoid(y, s))
            dl = exact_delong(y, s)
            row["exact_delong_var"] = float(dl.variance) if dl.variance is not None else None
        except Exception as exc:
            row["exact_error"] = f"{type(exc).__name__}: {exc}"

        # sklearn roc_auc_score
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                val = float(roc_auc_score(y, s))
                row["sklearn_roc_auc"] = val if np.isfinite(val) else str(val)
            except Exception as exc:
                row["sklearn_roc_auc"] = f"{type(exc).__name__}: {exc}"
            row["sklearn_roc_warnings"] = [str(m.message) for m in w]

        # sklearn average_precision_score & trap PR-AUC
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                ap_val = float(average_precision_score(y, s))
                row["sklearn_ap"] = ap_val if np.isfinite(ap_val) else str(ap_val)
                p_arr, r_arr, _ = precision_recall_curve(y, s)
                tr_val = float(sk_auc(r_arr, p_arr))
                row["sklearn_trap_pr_auc"] = tr_val if np.isfinite(tr_val) else str(tr_val)
            except Exception as exc:
                row["sklearn_ap"] = f"{type(exc).__name__}: {exc}"
            row["sklearn_pr_warnings"] = [str(m.message) for m in w]

        # statsmodels rank_compare_2indep
        pos = s[y == 1]
        neg = s[y == 0]
        if pos.shape[0] > 0 and neg.shape[0] > 0:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    sm_res = rank_compare_2indep(pos, neg, use_t=True)
                    ci = sm_res.conf_int()
                    row["statsmodels_prob1"] = float(sm_res.prob1)
                    row["statsmodels_var_prob"] = (
                        float(sm_res.var_prob)
                        if np.isfinite(sm_res.var_prob)
                        else str(sm_res.var_prob)
                    )
                    row["statsmodels_ci_t"] = [
                        float(ci[0]) if np.isfinite(ci[0]) else str(ci[0]),
                        float(ci[1]) if np.isfinite(ci[1]) else str(ci[1]),
                    ]
                except Exception as exc:
                    row["statsmodels_error"] = f"{type(exc).__name__}: {exc}"
                row["statsmodels_warnings"] = [str(m.message) for m in w]

        results.append(row)
    return results
