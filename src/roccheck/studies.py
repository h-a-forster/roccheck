"""Reproducible, deterministic empirical audit studies for roccheck.

Every study takes explicit integer seeds, computes exact Clopper-Pearson CIs for Monte Carlo
proportions, and returns JSON-serializable dictionaries written to ``results/``.
"""

from __future__ import annotations

import math
import platform
import sys
from dataclasses import asdict
from typing import Any

import numpy as np
import scipy
import sklearn
import statsmodels
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.stats import norm
from scipy.stats import t as t_dist

from roccheck.audit import audit_case, audit_degenerate_edge_cases, audit_scipy_exact_ties
from roccheck.fast import fast_delong_from_groups, fast_paired_delong, fast_pr_metrics
from roccheck.intervals import (
    ConfidenceInterval,
    bootstrap_auc_both_cis,
    clopper_pearson_ci,
    delong_brunner_munzel_ci_from_result,
    delong_logit_ci_from_result,
    delong_wald_ci_from_result,
    hanley_mcneil_ci_from_auc,
    hanley_mcneil_score_ci_from_auc,
    newcombe_m5_ci_from_auc,
)


def collect_environment() -> dict[str, str]:
    """Capture runtime package versions without exposing machine names or user paths."""
    return {
        "python": platform.python_version(),
        "platform": sys.platform,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
    }


def _binormal_shift_for_auc(true_auc: float) -> float:
    """Exact mean shift mu so P(N(mu, 1) > N(0, 1)) = true_auc."""
    return float(math.sqrt(2.0) * norm.ppf(true_auc))


def _exponential_rate_for_auc(true_auc: float) -> float:
    """Exact rate lambda for X_1 ~ Exp(lambda), X_0 ~ Exp(1) giving P(X_1 > X_0) = true_auc."""
    return (1.0 - true_auc) / true_auc


def _student_t_shift_for_auc(true_auc: float, df: int = 3) -> float:
    """Numerical mean shift mu so P(T_df + mu > T_df') = true_auc (verified to 1e-10)."""
    # Exact convolution via Gauss-Hermite / fine quadrature on the Student-t density:
    # P(T1 - T2 < mu) = E_{T2}[F_t(T2 + mu)].
    grid_p = (np.arange(4000, dtype=np.float64) + 0.5) / 4000.0
    t2_nodes = t_dist.ppf(grid_p, df)

    def auc_at_mu(mu: float) -> float:
        return float(np.mean(t_dist.cdf(t2_nodes + mu, df))) - true_auc

    return float(brentq(auc_at_mu, 0.0, 100.0, xtol=1e-10, rtol=1e-10))


def _sample_scores(
    rng: np.random.Generator,
    n_pos: int,
    n_neg: int,
    dgp: str,
    param: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample positive and negative score arrays from the specified DGP."""
    if dgp == "binormal":
        pos = rng.normal(loc=param, scale=1.0, size=n_pos)
        neg = rng.normal(loc=0.0, scale=1.0, size=n_neg)
    elif dgp == "exponential":
        # np.random.Generator.exponential takes scale = 1 / rate
        pos = rng.exponential(scale=1.0 / param, size=n_pos)
        neg = rng.exponential(scale=1.0, size=n_neg)
    elif dgp == "student_t3":
        pos = rng.standard_t(df=3.0, size=n_pos) + param
        neg = rng.standard_t(df=3.0, size=n_neg)
    else:
        raise ValueError(f"Unknown DGP: {dgp!r}")
    return pos, neg


def _discretize_scores(
    scores: NDArray[np.float64],
    regime: str,
    *,
    p_prior: float,
    mu: float,
) -> NDArray[np.float64]:
    """Transform continuous binormal scores according to the score-tie regime."""
    if regime == "continuous":
        return scores
    if regime == "constant":
        return np.zeros_like(scores)

    # Exact Bayes posterior log-odds under equal-variance binormal scores:
    # log P(Y=1|s)/P(Y=0|s) = mu * s - 0.5 * mu^2 + log(p / (1 - p))
    if mu == 0.0:
        # Under null AUC=0.5, map standard normal CDF to [0, 1] so bins are non-degenerate
        probs = norm.cdf(scores)
    else:
        prior_lo = math.log(p_prior / (1.0 - p_prior))
        logits = mu * scores - 0.5 * mu * mu + prior_lo
        logits = np.clip(logits, -40.0, 40.0)
        probs = 1.0 / (1.0 + np.exp(-logits))

    if regime == "integer_0_10":
        # Simulates an 11-level integer rubric (e.g., 0..10 judge score) on calibrated probabilities
        return np.asarray(np.rint(10.0 * probs), dtype=np.float64)
    if regime == "coarse_5bin":
        # 5-level risk tiers on standard-normal probability scale
        u = norm.cdf(scores)
        return np.asarray(np.floor(np.clip(u * 5.0, 0.0, 4.999999)), dtype=np.float64)
    if regime == "capped_top5pct":
        # Continuous scores saturated/clipped at the 95th percentile
        cap = float(np.quantile(scores, 0.95))
        return np.minimum(scores, cap)
    raise ValueError(f"Unknown discretization regime: {regime!r}")


def run_oracle_audit(seed: int = 202601) -> dict[str, Any]:
    """Study 1: Exact rational oracle differential audit across sklearn, scipy, statsmodels."""
    rng = np.random.default_rng(seed)
    cases: list[tuple[str, NDArray[np.int8], NDArray[np.float64]]] = [
        (
            "small_untied_top_neg",
            np.array([0, 0, 1, 1, 0], dtype=np.int8),
            np.array([10.0, 9.0, 8.0, 5.0, 1.0], dtype=np.float64),
        ),
        (
            "small_top_tie",
            np.array([0, 0, 1, 1, 0], dtype=np.int8),
            np.array([10.0, 10.0, 10.0, 5.0, 1.0], dtype=np.float64),
        ),
        (
            "perfect_separation_5v95",
            np.array([1] * 5 + [0] * 95, dtype=np.int8),
            np.array([10.0] * 5 + [0.0] * 95, dtype=np.float64),
        ),
        (
            "anti_separated_5v95",
            np.array([1] * 5 + [0] * 95, dtype=np.int8),
            np.array([0.0] * 5 + [10.0] * 95, dtype=np.float64),
        ),
        (
            "constant_p001",
            np.array([1] * 10 + [0] * 990, dtype=np.int8),
            np.zeros(1000, dtype=np.float64),
        ),
        (
            "near_sep_5v95",
            np.array([1] * 5 + [0] * 95, dtype=np.int8),
            np.concatenate(
                [np.array([10.0, 9.0, 8.0, 7.0, 1.0]), np.linspace(0.0, 2.0, 95)]
            ).astype(np.float64),
        ),
    ]

    # Add realistic random continuous and quantized rare-positive cases
    for label, n_pos, n_neg, mu, quant in [
        ("rare_continuous_10v1990", 10, 1990, _binormal_shift_for_auc(0.95), False),
        ("rare_quantized_0_10_10v1990", 10, 1990, _binormal_shift_for_auc(0.95), True),
        ("moderate_ties_50v950", 50, 950, _binormal_shift_for_auc(0.90), True),
        ("balanced_continuous_100v100", 100, 100, _binormal_shift_for_auc(0.85), False),
    ]:
        pos, neg = _sample_scores(rng, n_pos, n_neg, "binormal", mu)
        y = np.concatenate([np.ones(n_pos, dtype=np.int8), np.zeros(n_neg, dtype=np.int8)])
        s = np.concatenate([pos, neg])
        if quant:
            s = _discretize_scores(s, "integer_0_10", p_prior=n_pos / (n_pos + n_neg), mu=mu)
        cases.append((label, y, s))

    # Extreme numerical scale cases
    cases.extend(
        [
            (
                "subnormal_4",
                np.array([1, 0, 1, 0], dtype=np.int8),
                np.array([1e-320, 0.0, 2e-320, 1e-320], dtype=np.float64),
            ),
            (
                "extreme_1e308_4",
                np.array([1, 0, 1, 0], dtype=np.int8),
                np.array([1e308, 1e307, 1e308, -1e308], dtype=np.float64),
            ),
        ]
    )

    audited = [asdict(audit_case(name, y, s)) for name, y, s in cases]
    max_errors = {
        "max_sklearn_roc_abs_err": max(c["sklearn_roc_abs_err"] for c in audited),
        "max_sklearn_roc_drop_int_err": max(c["sklearn_roc_drop_int_err"] for c in audited),
        "max_scipy_mwu_abs_err": max(c["scipy_mwu_abs_err"] for c in audited),
        "max_statsmodels_prob1_abs_err": max(c["statsmodels_prob1_abs_err"] for c in audited),
        "max_fast_delong_var_abs_err": max(
            c["fast_delong_var_abs_err"]
            for c in audited
            if c["fast_delong_var_abs_err"] is not None
        ),
        "max_statsmodels_var_abs_err": max(
            c["statsmodels_var_abs_err"]
            for c in audited
            if c["statsmodels_var_abs_err"] is not None
        ),
        "max_sklearn_ap_abs_err": max(c["sklearn_ap_abs_err"] for c in audited),
        "max_sklearn_trap_abs_err": max(c["sklearn_trap_abs_err"] for c in audited),
        "all_roc_trapezoid_match_mw": all(c["exact_roc_trapezoid_matches_mw"] for c in audited),
    }

    return {
        "study": "oracle_audit",
        "seed": seed,
        "cases": audited,
        "max_errors": max_errors,
        "scipy_exact_ties": audit_scipy_exact_ties(),
        "degenerate_edge_cases": audit_degenerate_edge_cases(),
    }


def run_pr_inflation_study(
    *,
    n: int = 5000,
    n_reps: int = 400,
    seed: int = 202602,
) -> dict[str, Any]:
    """Study 2: PR-AUC silent inflation & sign-flip under ties, quantization, and rare classes."""
    rng = np.random.default_rng(seed)
    prevalences = [0.001, 0.005, 0.01, 0.05]
    regimes = ["continuous", "integer_0_10", "coarse_5bin", "capped_top5pct", "constant"]
    true_aucs = [0.50, 0.85, 0.95, 0.99]

    cells: list[dict[str, Any]] = []
    for p in prevalences:
        n_pos = max(5, int(round(n * p)))
        n_neg = n - n_pos
        eff_p = n_pos / float(n)
        y = np.concatenate([np.ones(n_pos, dtype=np.int8), np.zeros(n_neg, dtype=np.int8)])

        for true_auc in true_aucs:
            mu = 0.0 if true_auc == 0.50 else _binormal_shift_for_auc(true_auc)
            # Constant classifier only depends on prevalence, so run once per prevalence (at 0.50)
            active_regimes = (
                regimes if true_auc == 0.50 else [r for r in regimes if r != "constant"]
            )

            for regime in active_regimes:
                reps = 1 if regime == "constant" else n_reps
                step_vals = np.empty(reps, dtype=np.float64)
                trap_vals = np.empty(reps, dtype=np.float64)
                dg_vals = np.empty(reps, dtype=np.float64)
                top_tie_count = 0

                for r in range(reps):
                    pos, neg = _sample_scores(rng, n_pos, n_neg, "binormal", mu)
                    s_raw = np.concatenate([pos, neg])
                    s = _discretize_scores(s_raw, regime, p_prior=eff_p, mu=mu)
                    step_ap, trap_auc, dg_auc = fast_pr_metrics(y, s)
                    step_vals[r] = step_ap
                    trap_vals[r] = trap_auc
                    dg_vals[r] = dg_auc

                    max_s = float(np.max(s))
                    top_mask = s == max_s
                    top_pos = int(np.sum(y[top_mask] == 1))
                    top_neg = int(np.sum(y[top_mask] == 0))
                    if top_pos > 0 and top_neg > 0:
                        top_tie_count += 1

                diff_step = trap_vals - step_vals
                diff_dg = trap_vals - dg_vals
                mean_step = float(np.mean(step_vals))
                mean_trap = float(np.mean(trap_vals))
                mean_dg = float(np.mean(dg_vals))
                mean_diff = float(np.mean(diff_step))
                se_diff = float(np.std(diff_step, ddof=1) / math.sqrt(reps)) if reps > 1 else 0.0
                n_inflated = int(np.sum(diff_step > 1e-12))
                n_deflated = int(np.sum(diff_step < -1e-12))
                infl_lo, infl_hi = clopper_pearson_ci(n_inflated, reps)

                cells.append(
                    {
                        "n": n,
                        "prevalence_target": p,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "true_roc_auc": true_auc,
                        "regime": regime,
                        "n_reps": reps,
                        "mean_step_ap": mean_step,
                        "mean_trap_pr_auc": mean_trap,
                        "mean_davis_goadrich": mean_dg,
                        "mean_trap_minus_step": mean_diff,
                        "se_trap_minus_step": se_diff,
                        "median_trap_minus_step": float(np.median(diff_step)),
                        "p95_trap_minus_step": float(np.quantile(diff_step, 0.95)),
                        "max_trap_minus_step": float(np.max(diff_step)),
                        "min_trap_minus_step": float(np.min(diff_step)),
                        "mean_trap_minus_dg": float(np.mean(diff_dg)),
                        "relative_gap_vs_step": mean_diff / mean_step if mean_step > 0 else 0.0,
                        "relative_gap_vs_dg": (
                            float(np.mean(diff_dg)) / mean_dg if mean_dg > 0 else 0.0
                        ),
                        "frac_inflated": n_inflated / float(reps),
                        "frac_inflated_ci": [infl_lo, infl_hi],
                        "frac_deflated": n_deflated / float(reps),
                        "top_mixed_tie_rate": top_tie_count / float(reps),
                    }
                )

    return {
        "study": "pr_inflation",
        "n": n,
        "n_reps": n_reps,
        "seed": seed,
        "cells": cells,
    }


def _evaluate_ci_cell(
    rng: np.random.Generator,
    *,
    n_pos: int,
    n_neg: int,
    true_auc: float,
    dgp: str,
    param: float,
    n_reps: int,
    alpha: float = 0.05,
    include_bootstrap: bool = False,
    n_boot: int = 300,
) -> dict[str, Any]:
    """Run n_reps Monte Carlo draws and evaluate all ROC-AUC CI methods on one cell."""
    methods = [
        "delong_wald",
        "brunner_munzel_t",
        "delong_logit",
        "hanley_mcneil",
        "newcombe_m5",
        "hm_score_asym",
    ]
    if include_bootstrap:
        methods.extend(["bootstrap_percentile", "bootstrap_bca"])

    covered = {m: 0 for m in methods}
    lower_miss = {m: 0 for m in methods}
    upper_miss = {m: 0 for m in methods}
    collapsed = {m: 0 for m in methods}
    nan_count = {m: 0 for m in methods}
    overshot = {m: 0 for m in methods}
    widths: dict[str, list[float]] = {m: [] for m in methods}

    # Cache exact score-inversion bounds by AUC value within this (n_pos, n_neg) cell
    m5_cache: dict[float, tuple[float, float]] = {}
    hm_cache: dict[float, tuple[float, float]] = {}

    auc_eq_1 = 0
    auc_vals = np.empty(n_reps, dtype=np.float64)

    for r in range(n_reps):
        pos, neg = _sample_scores(rng, n_pos, n_neg, dgp, param)
        res = fast_delong_from_groups(pos, neg)
        auc_vals[r] = res.auc
        if res.auc == 1.0:
            auc_eq_1 += 1

        cis = {
            "delong_wald": delong_wald_ci_from_result(res, alpha=alpha, clip=False),
            "brunner_munzel_t": delong_brunner_munzel_ci_from_result(res, alpha=alpha, clip=False),
            "delong_logit": delong_logit_ci_from_result(res, alpha=alpha),
            "hanley_mcneil": hanley_mcneil_ci_from_auc(
                res.auc, n_pos, n_neg, alpha=alpha, clip=False
            ),
        }

        if res.auc in m5_cache:
            lo_m5, hi_m5 = m5_cache[res.auc]
            cis["newcombe_m5"] = ConfidenceInterval(
                method="newcombe_m5",
                estimate=res.auc,
                lower=lo_m5,
                upper=hi_m5,
                raw_lower=lo_m5,
                raw_upper=hi_m5,
                alpha=alpha,
                collapsed=False,
                overshot=False,
            )
            lo_hm, hi_hm = hm_cache[res.auc]
            cis["hm_score_asym"] = ConfidenceInterval(
                method="hm_score_asym",
                estimate=res.auc,
                lower=lo_hm,
                upper=hi_hm,
                raw_lower=lo_hm,
                raw_upper=hi_hm,
                alpha=alpha,
                collapsed=False,
                overshot=False,
            )
        else:
            c_m5 = newcombe_m5_ci_from_auc(res.auc, n_pos, n_neg, alpha=alpha)
            c_hm = hanley_mcneil_score_ci_from_auc(res.auc, n_pos, n_neg, alpha=alpha)
            m5_cache[res.auc] = (c_m5.lower, c_m5.upper)
            hm_cache[res.auc] = (c_hm.lower, c_hm.upper)
            cis["newcombe_m5"] = c_m5
            cis["hm_score_asym"] = c_hm

        if include_bootstrap:
            b_seed = int(rng.integers(0, 2**31 - 1))
            ci_bp, ci_bb = bootstrap_auc_both_cis(
                pos, neg, res, n_boot=n_boot, alpha=alpha, seed=b_seed
            )
            cis["bootstrap_percentile"] = ci_bp
            cis["bootstrap_bca"] = ci_bb

        for m, ci in cis.items():
            if ci.collapsed:
                collapsed[m] += 1
            if ci.overshot:
                overshot[m] += 1
            if math.isnan(ci.lower) or math.isnan(ci.upper):
                nan_count[m] += 1
                continue
            widths[m].append(min(1.0, ci.upper) - max(0.0, ci.lower))
            if ci.lower <= true_auc <= ci.upper:
                covered[m] += 1
            elif true_auc < ci.lower:
                lower_miss[m] += 1
            else:
                upper_miss[m] += 1

    method_stats: dict[str, Any] = {}
    for m in methods:
        cov_lo, cov_hi = clopper_pearson_ci(covered[m], n_reps, alpha=0.05)
        col_lo, col_hi = clopper_pearson_ci(collapsed[m], n_reps, alpha=0.05)
        ovs_lo, ovs_hi = clopper_pearson_ci(overshot[m], n_reps, alpha=0.05)
        w_arr = np.asarray(widths[m], dtype=np.float64)
        method_stats[m] = {
            "coverage": covered[m] / float(n_reps),
            "coverage_ci": [cov_lo, cov_hi],
            "lower_miss_rate": lower_miss[m] / float(n_reps),
            "upper_miss_rate": upper_miss[m] / float(n_reps),
            "collapse_rate": collapsed[m] / float(n_reps),
            "collapse_ci": [col_lo, col_hi],
            "nan_rate": nan_count[m] / float(n_reps),
            "overshoot_rate": overshot[m] / float(n_reps),
            "overshoot_ci": [ovs_lo, ovs_hi],
            "mean_clipped_width": float(np.mean(w_arr)) if w_arr.size > 0 else float("nan"),
            "median_clipped_width": float(np.median(w_arr)) if w_arr.size > 0 else float("nan"),
        }

    eq1_lo, eq1_hi = clopper_pearson_ci(auc_eq_1, n_reps, alpha=0.05)
    return {
        "dgp": dgp,
        "n": n_pos + n_neg,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": n_pos / float(n_pos + n_neg),
        "true_auc": true_auc,
        "alpha": alpha,
        "n_reps": n_reps,
        "mean_auc_hat": float(np.mean(auc_vals)),
        "auc_eq_1_rate": auc_eq_1 / float(n_reps),
        "auc_eq_1_ci": [eq1_lo, eq1_hi],
        "methods": method_stats,
    }


def run_ci_coverage_study(
    *,
    n_reps: int = 2000,
    n_reps_boot: int = 2000,
    n_boot: int = 300,
    alpha: float = 0.05,
    seed: int = 202603,
) -> dict[str, Any]:
    """Study 3: Finite-sample ROC-AUC CI coverage, collapse, and overshoot Monte Carlo study."""
    rng = np.random.default_rng(seed)

    # Precompute exact DGP parameters
    t3_params = {auc: _student_t_shift_for_auc(auc, df=3) for auc in (0.95, 0.99)}

    main_configs: list[tuple[int, int]] = [
        (5, 995),  # n=1000, p=0.005
        (10, 990),  # n=1000, p=0.01
        (50, 950),  # n=1000, p=0.05
        (10, 190),  # n=200,  p=0.05
        (10, 1990),  # n=2000, p=0.005
        (100, 100),  # n=200,  p=0.50 (balanced control)
    ]
    main_aucs = [0.80, 0.95, 0.99, 0.999]

    binormal_cells: list[dict[str, Any]] = []
    for n_pos, n_neg in main_configs:
        for true_auc in main_aucs:
            mu = _binormal_shift_for_auc(true_auc)
            binormal_cells.append(
                _evaluate_ci_cell(
                    rng,
                    n_pos=n_pos,
                    n_neg=n_neg,
                    true_auc=true_auc,
                    dgp="binormal",
                    param=mu,
                    n_reps=n_reps,
                    alpha=alpha,
                    include_bootstrap=False,
                )
            )

    dgp_sensitivity_cells: list[dict[str, Any]] = []
    for dgp in ("exponential", "student_t3"):
        for n_pos, n_neg in ((10, 990), (50, 950)):
            for true_auc in (0.95, 0.99):
                param = (
                    _exponential_rate_for_auc(true_auc)
                    if dgp == "exponential"
                    else t3_params[true_auc]
                )
                dgp_sensitivity_cells.append(
                    _evaluate_ci_cell(
                        rng,
                        n_pos=n_pos,
                        n_neg=n_neg,
                        true_auc=true_auc,
                        dgp=dgp,
                        param=param,
                        n_reps=n_reps,
                        alpha=alpha,
                        include_bootstrap=False,
                    )
                )

    bootstrap_cells: list[dict[str, Any]] = []
    for n_pos, n_neg, true_auc in (
        (10, 990, 0.95),
        (10, 990, 0.99),
        (50, 950, 0.99),
        (100, 100, 0.95),
    ):
        mu = _binormal_shift_for_auc(true_auc)
        bootstrap_cells.append(
            _evaluate_ci_cell(
                rng,
                n_pos=n_pos,
                n_neg=n_neg,
                true_auc=true_auc,
                dgp="binormal",
                param=mu,
                n_reps=n_reps_boot,
                alpha=alpha,
                include_bootstrap=True,
                n_boot=n_boot,
            )
        )

    return {
        "study": "ci_coverage",
        "alpha": alpha,
        "nominal_coverage": 1.0 - alpha,
        "n_reps": n_reps,
        "n_reps_boot": n_reps_boot,
        "n_boot": n_boot,
        "seed": seed,
        "binormal_cells": binormal_cells,
        "dgp_sensitivity_cells": dgp_sensitivity_cells,
        "bootstrap_cells": bootstrap_cells,
    }


def run_paired_and_ties_study(
    *,
    n_reps_paired: int = 2000,
    n_reps_binned: int = 500,
    alpha: float = 0.05,
    seed: int = 202604,
) -> dict[str, Any]:
    """Study 4: Paired DeLong null Type I error/collapse and binned-score metric distortions."""
    rng = np.random.default_rng(seed)

    # Part 4A: Paired DeLong null calibration (true AUC_A == AUC_B == true_auc)
    paired_cells: list[dict[str, Any]] = []
    for n_pos, n_neg in ((10, 990), (50, 950), (100, 100)):
        y = np.concatenate([np.ones(n_pos, dtype=np.int8), np.zeros(n_neg, dtype=np.int8)])
        for true_auc in (0.80, 0.95, 0.99):
            mu = _binormal_shift_for_auc(true_auc)
            for rho in (0.5, 0.9):
                sd_orth = math.sqrt(1.0 - rho * rho)
                reject_count = 0
                zero_var_count = 0
                nonzero_diff_zero_var = 0

                for _ in range(n_reps_paired):
                    z1_p = rng.standard_normal(n_pos)
                    z2_p = rng.standard_normal(n_pos)
                    z1_n = rng.standard_normal(n_neg)
                    z2_n = rng.standard_normal(n_neg)

                    sa_p = mu + z1_p
                    sb_p = mu + rho * z1_p + sd_orth * z2_p
                    sa_n = z1_n
                    sb_n = rho * z1_n + sd_orth * z2_n

                    sa = np.concatenate([sa_p, sa_n])
                    sb = np.concatenate([sb_p, sb_n])
                    res = fast_paired_delong(y, sa, sb)
                    if res.var_diff <= 0.0:
                        zero_var_count += 1
                        if res.diff != 0.0:
                            nonzero_diff_zero_var += 1
                    elif res.p_value < alpha:
                        reject_count += 1

                rej_lo, rej_hi = clopper_pearson_ci(reject_count, n_reps_paired)
                zv_lo, zv_hi = clopper_pearson_ci(zero_var_count, n_reps_paired)
                valid_n = n_reps_paired - zero_var_count
                cond_rate = reject_count / float(valid_n) if valid_n > 0 else float("nan")
                cond_ci = (
                    list(clopper_pearson_ci(reject_count, valid_n))
                    if valid_n > 0
                    else [float("nan"), float("nan")]
                )

                paired_cells.append(
                    {
                        "n": n_pos + n_neg,
                        "n_pos": n_pos,
                        "n_neg": n_neg,
                        "true_auc": true_auc,
                        "rho": rho,
                        "alpha": alpha,
                        "n_reps": n_reps_paired,
                        "type1_error": reject_count / float(n_reps_paired),
                        "type1_error_ci": [rej_lo, rej_hi],
                        "conditional_type1_error": cond_rate,
                        "conditional_type1_error_ci": cond_ci,
                        "zero_var_rate": zero_var_count / float(n_reps_paired),
                        "zero_var_ci": [zv_lo, zv_hi],
                        "nonzero_diff_zero_var_count": nonzero_diff_zero_var,
                    }
                )

    # Part 4B: Binned/tied score distortions on ROC-AUC, DeLong SE, and PR-AUC
    n_pos_b, n_neg_b = 20, 1980
    true_auc_b = 0.95
    mu_b = _binormal_shift_for_auc(true_auc_b)
    p_b = n_pos_b / float(n_pos_b + n_neg_b)
    y_b = np.concatenate([np.ones(n_pos_b, dtype=np.int8), np.zeros(n_neg_b, dtype=np.int8)])

    bin_counts = [0, 100, 20, 10, 5, 3, 2]  # 0 = continuous untied baseline
    binned_rows: list[dict[str, Any]] = []

    # Draw shared continuous realizations so binning effects are paired across K
    raw_draws = [
        np.concatenate(_sample_scores(rng, n_pos_b, n_neg_b, "binormal", mu_b))
        for _ in range(n_reps_binned)
    ]

    for k_bins in bin_counts:
        roc_vals = np.empty(n_reps_binned, dtype=np.float64)
        se_vals = np.empty(n_reps_binned, dtype=np.float64)
        step_vals = np.empty(n_reps_binned, dtype=np.float64)
        trap_vals = np.empty(n_reps_binned, dtype=np.float64)
        dg_vals = np.empty(n_reps_binned, dtype=np.float64)

        for r, s_raw in enumerate(raw_draws):
            if k_bins == 0:
                s = s_raw
            else:
                # Equal-width probability bins on Bayes posterior probability in [0, 1]
                prior_lo = math.log(p_b / (1.0 - p_b))
                logits = np.clip(mu_b * s_raw - 0.5 * mu_b * mu_b + prior_lo, -40.0, 40.0)
                probs = 1.0 / (1.0 + np.exp(-logits))
                s = np.floor(np.clip(probs * k_bins, 0.0, float(k_bins) - 1e-12))

            dl = fast_delong_from_groups(s[:n_pos_b], s[n_pos_b:])
            step_ap, trap_pr, dg_pr = fast_pr_metrics(y_b, s)
            roc_vals[r] = dl.auc
            se_vals[r] = math.sqrt(max(0.0, dl.variance))
            step_vals[r] = step_ap
            trap_vals[r] = trap_pr
            dg_vals[r] = dg_pr

        binned_rows.append(
            {
                "k_bins": k_bins,
                "label": "continuous" if k_bins == 0 else f"{k_bins}_prob_bins",
                "n": n_pos_b + n_neg_b,
                "n_pos": n_pos_b,
                "n_neg": n_neg_b,
                "true_continuous_roc_auc": true_auc_b,
                "n_reps": n_reps_binned,
                "mean_roc_auc": float(np.mean(roc_vals)),
                "roc_auc_loss_vs_true": true_auc_b - float(np.mean(roc_vals)),
                "mean_delong_se": float(np.mean(se_vals)),
                "empirical_roc_sd": float(np.std(roc_vals, ddof=1)),
                "mean_step_ap": float(np.mean(step_vals)),
                "mean_trap_pr_auc": float(np.mean(trap_vals)),
                "mean_davis_goadrich": float(np.mean(dg_vals)),
                "mean_trap_minus_step": float(np.mean(trap_vals - step_vals)),
                "mean_trap_minus_dg": float(np.mean(trap_vals - dg_vals)),
            }
        )

    return {
        "study": "paired_and_ties",
        "alpha": alpha,
        "n_reps_paired": n_reps_paired,
        "n_reps_binned": n_reps_binned,
        "seed": seed,
        "paired_delong_null": paired_cells,
        "binned_score_distortions": binned_rows,
    }
