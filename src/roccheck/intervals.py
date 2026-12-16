"""Confidence interval methods for ROC-AUC and exact Clopper-Pearson intervals."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import betaincinv, expit, ndtr, ndtri, stdtrit

from roccheck._validation import validate_alpha, validate_array_inputs
from roccheck.fast import FastDeLongResult, fast_delong_from_groups


@dataclass(frozen=True)
class ConfidenceInterval:
    """ROC-AUC confidence interval with boundary and collapse diagnostics."""

    method: str
    estimate: float
    lower: float
    upper: float
    raw_lower: float
    raw_upper: float
    alpha: float
    collapsed: bool
    overshot: bool

    def covers(self, true_value: float) -> bool:
        """Return True if the interval contains true_value (False if NaN)."""
        if math.isnan(self.lower) or math.isnan(self.upper):
            return False
        return self.lower <= true_value <= self.upper

    @property
    def width(self) -> float:
        """Interval width (NaN if bounds are NaN)."""
        return self.upper - self.lower


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson two-sided binomial confidence interval for k / n."""
    a = validate_alpha(alpha)
    if n <= 0 or not (0 <= k <= n):
        raise ValueError(f"Expected 0 <= k <= n with n > 0, got k={k}, n={n}")
    lower = 0.0 if k == 0 else float(betaincinv(k, n - k + 1, a / 2.0))
    upper = 1.0 if k == n else float(betaincinv(k + 1, n - k, 1.0 - a / 2.0))
    return lower, upper


def delong_wald_ci_from_result(
    res: FastDeLongResult,
    *,
    alpha: float = 0.05,
    clip: bool = False,
) -> ConfidenceInterval:
    """Wald DeLong (1988) CI from a precomputed :class:`FastDeLongResult`."""
    a = validate_alpha(alpha)
    z = float(ndtri(1.0 - a / 2.0))
    se = math.sqrt(max(0.0, res.variance)) if not math.isnan(res.variance) else float("nan")
    raw_lo = res.auc - z * se
    raw_hi = res.auc + z * se
    lo = max(0.0, raw_lo) if clip else raw_lo
    hi = min(1.0, raw_hi) if clip else raw_hi
    collapsed = (not math.isnan(res.variance)) and res.variance <= 0.0
    overshot = (not math.isnan(raw_lo)) and (raw_lo < 0.0 or raw_hi > 1.0)
    return ConfidenceInterval(
        method="delong_wald_clipped" if clip else "delong_wald",
        estimate=res.auc,
        lower=lo,
        upper=hi,
        raw_lower=raw_lo,
        raw_upper=raw_hi,
        alpha=a,
        collapsed=collapsed,
        overshot=overshot,
    )


def delong_brunner_munzel_ci_from_result(
    res: FastDeLongResult,
    *,
    alpha: float = 0.05,
    clip: bool = False,
) -> ConfidenceInterval:
    """Brunner-Munzel Satterthwaite t-df DeLong CI (matches statsmodels rank_compare_2indep).

    When DeLong variance is zero, the Satterthwaite degrees of freedom evaluate to 0/0 (NaN),
    matching statsmodels' behavior on perfectly separated scores.
    """
    a = validate_alpha(alpha)
    if math.isnan(res.variance) or res.variance <= 0.0:
        return ConfidenceInterval(
            method="brunner_munzel_t_clipped" if clip else "brunner_munzel_t",
            estimate=res.auc,
            lower=float("nan"),
            upper=float("nan"),
            raw_lower=float("nan"),
            raw_upper=float("nan"),
            alpha=a,
            collapsed=True,
            overshot=False,
        )

    v1 = res.s10 / float(res.n_pos)
    v0 = res.s01 / float(res.n_neg)
    denom = (v1 * v1) / float(res.n_pos - 1) + (v0 * v0) / float(res.n_neg - 1)
    if denom <= 0.0:
        df = float("nan")
        crit = float("nan")
    else:
        df = ((v1 + v0) ** 2) / denom
        crit = float(stdtrit(df, 1.0 - a / 2.0))

    se = math.sqrt(res.variance)
    raw_lo = res.auc - crit * se
    raw_hi = res.auc + crit * se
    lo = max(0.0, raw_lo) if clip else raw_lo
    hi = min(1.0, raw_hi) if clip else raw_hi
    overshot = (not math.isnan(raw_lo)) and (raw_lo < 0.0 or raw_hi > 1.0)
    return ConfidenceInterval(
        method="brunner_munzel_t_clipped" if clip else "brunner_munzel_t",
        estimate=res.auc,
        lower=lo,
        upper=hi,
        raw_lower=raw_lo,
        raw_upper=raw_hi,
        alpha=a,
        collapsed=False,
        overshot=overshot,
    )


def delong_logit_ci_from_result(
    res: FastDeLongResult,
    *,
    alpha: float = 0.05,
) -> ConfidenceInterval:
    """Logit-transformed DeLong CI (Qin & Hotilovac 2008 / Sun & Xu 2014).

    Guarantees bounds in (0, 1) when 0 < auc < 1 and variance > 0, but collapses to
    [auc, auc] when auc in {0, 1} or variance == 0.
    """
    a = validate_alpha(alpha)
    if math.isnan(res.variance):
        return ConfidenceInterval(
            method="delong_logit",
            estimate=res.auc,
            lower=float("nan"),
            upper=float("nan"),
            raw_lower=float("nan"),
            raw_upper=float("nan"),
            alpha=a,
            collapsed=True,
            overshot=False,
        )
    if res.auc <= 0.0 or res.auc >= 1.0 or res.variance <= 0.0:
        return ConfidenceInterval(
            method="delong_logit",
            estimate=res.auc,
            lower=res.auc,
            upper=res.auc,
            raw_lower=res.auc,
            raw_upper=res.auc,
            alpha=a,
            collapsed=True,
            overshot=False,
        )

    z = float(ndtri(1.0 - a / 2.0))
    eta = math.log(res.auc / (1.0 - res.auc))
    se_eta = math.sqrt(res.variance) / (res.auc * (1.0 - res.auc))
    lo = float(expit(eta - z * se_eta))
    hi = float(expit(eta + z * se_eta))
    return ConfidenceInterval(
        method="delong_logit",
        estimate=res.auc,
        lower=lo,
        upper=hi,
        raw_lower=lo,
        raw_upper=hi,
        alpha=a,
        collapsed=False,
        overshot=False,
    )


def hanley_mcneil_variance(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) exponential-model variance approximation for ROC-AUC."""
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * auc * auc) / (1.0 + auc)
    num = auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)
    return max(0.0, num / float(n_pos * n_neg))


def hanley_mcneil_ci_from_auc(
    auc: float,
    n_pos: int,
    n_neg: int,
    *,
    alpha: float = 0.05,
    clip: bool = False,
) -> ConfidenceInterval:
    """Hanley & McNeil (1982) Wald CI."""
    a = validate_alpha(alpha)
    z = float(ndtri(1.0 - a / 2.0))
    var = hanley_mcneil_variance(auc, n_pos, n_neg)
    se = math.sqrt(var)
    raw_lo = auc - z * se
    raw_hi = auc + z * se
    lo = max(0.0, raw_lo) if clip else raw_lo
    hi = min(1.0, raw_hi) if clip else raw_hi
    return ConfidenceInterval(
        method="hanley_mcneil_clipped" if clip else "hanley_mcneil",
        estimate=auc,
        lower=lo,
        upper=hi,
        raw_lower=raw_lo,
        raw_upper=raw_hi,
        alpha=a,
        collapsed=(var <= 0.0),
        overshot=(raw_lo < 0.0 or raw_hi > 1.0),
    )


def _score_inversion_ci(
    auc: float,
    n_pos: int,
    n_neg: int,
    coef_pos: float,
    coef_neg: float,
    *,
    alpha: float,
    method: str,
) -> ConfidenceInterval:
    """Invert (auc - theta)^2 = z^2 * V(theta) for Wilson-style AUC score intervals.

    V(theta) = [theta * (1 - theta) / (n_pos * n_neg)]
               * [1 + coef_pos * (1 - theta) / (2 - theta) + coef_neg * theta / (1 + theta)].

    Setting coef_pos = coef_neg = (n_pos + n_neg)/2 - 1 gives Newcombe (2006) Method 5.
    Setting coef_pos = n_pos - 1, coef_neg = n_neg - 1 gives exact asymmetric Hanley-McNeil
    score inversion.
    """
    a = validate_alpha(alpha)
    z2 = float(ndtri(1.0 - a / 2.0)) ** 2
    denom = float(n_pos * n_neg)

    def factor(theta: float) -> float:
        return 1.0 + coef_pos * (1.0 - theta) / (2.0 - theta) + coef_neg * theta / (1.0 + theta)

    def eq(theta: float) -> float:
        var_t = (theta * (1.0 - theta) / denom) * factor(theta)
        return (auc - theta) ** 2 - z2 * var_t

    if auc <= 0.0:
        lower = 0.0

        def eq_hi_zero(theta: float) -> float:
            # Factored out theta > 0: theta - z2 * ((1 - theta) / denom) * factor(theta) = 0
            return theta - z2 * ((1.0 - theta) / denom) * factor(theta)

        upper = float(brentq(eq_hi_zero, 0.0, 1.0, xtol=1e-13, rtol=1e-13))
    elif auc >= 1.0:
        upper = 1.0

        def eq_lo_one(theta: float) -> float:
            # Factored out (1 - theta) > 0: (1 - theta) - z2 * (theta / denom) * factor(theta) = 0
            return (1.0 - theta) - z2 * (theta / denom) * factor(theta)

        lower = float(brentq(eq_lo_one, 0.0, 1.0, xtol=1e-13, rtol=1e-13))
    else:
        lower = float(brentq(eq, 0.0, auc, xtol=1e-13, rtol=1e-13))
        upper = float(brentq(eq, auc, 1.0, xtol=1e-13, rtol=1e-13))

    return ConfidenceInterval(
        method=method,
        estimate=auc,
        lower=lower,
        upper=upper,
        raw_lower=lower,
        raw_upper=upper,
        alpha=a,
        collapsed=False,
        overshot=False,
    )


def newcombe_m5_ci_from_auc(
    auc: float,
    n_pos: int,
    n_neg: int,
    *,
    alpha: float = 0.05,
) -> ConfidenceInterval:
    """Newcombe (2006) Method 5 symmetric score interval for ROC-AUC."""
    n_star = 0.5 * float(n_pos + n_neg) - 1.0
    return _score_inversion_ci(
        auc,
        n_pos,
        n_neg,
        coef_pos=n_star,
        coef_neg=n_star,
        alpha=alpha,
        method="newcombe_m5",
    )


def hanley_mcneil_score_ci_from_auc(
    auc: float,
    n_pos: int,
    n_neg: int,
    *,
    alpha: float = 0.05,
) -> ConfidenceInterval:
    """Asymmetric Hanley-McNeil score interval using exact (n_pos - 1, n_neg - 1) weights."""
    return _score_inversion_ci(
        auc,
        n_pos,
        n_neg,
        coef_pos=float(n_pos - 1),
        coef_neg=float(n_neg - 1),
        alpha=alpha,
        method="hm_score_asym",
    )


def delong_wald_ci(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    alpha: float = 0.05,
    clip: bool = False,
) -> ConfidenceInterval:
    """Compute DeLong (1988) Wald confidence interval for ROC-AUC."""
    y_int, s_flt = validate_array_inputs(y_true, y_score, require_both_classes=True)
    res = fast_delong_from_groups(s_flt[y_int == 1], s_flt[y_int == 0])
    return delong_wald_ci_from_result(res, alpha=alpha, clip=clip)


def delong_brunner_munzel_ci(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    alpha: float = 0.05,
    clip: bool = False,
) -> ConfidenceInterval:
    """Compute Brunner-Munzel Satterthwaite t-df DeLong CI for ROC-AUC."""
    y_int, s_flt = validate_array_inputs(y_true, y_score, require_both_classes=True)
    res = fast_delong_from_groups(s_flt[y_int == 1], s_flt[y_int == 0])
    return delong_brunner_munzel_ci_from_result(res, alpha=alpha, clip=clip)


def delong_logit_ci(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    alpha: float = 0.05,
) -> ConfidenceInterval:
    """Compute logit-transformed DeLong confidence interval for ROC-AUC."""
    y_int, s_flt = validate_array_inputs(y_true, y_score, require_both_classes=True)
    res = fast_delong_from_groups(s_flt[y_int == 1], s_flt[y_int == 0])
    return delong_logit_ci_from_result(res, alpha=alpha)


def hanley_mcneil_ci(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    alpha: float = 0.05,
    clip: bool = False,
) -> ConfidenceInterval:
    """Compute Hanley & McNeil (1982) Wald confidence interval for ROC-AUC."""
    y_int, s_flt = validate_array_inputs(y_true, y_score, require_both_classes=True)
    res = fast_delong_from_groups(s_flt[y_int == 1], s_flt[y_int == 0])
    return hanley_mcneil_ci_from_auc(res.auc, res.n_pos, res.n_neg, alpha=alpha, clip=clip)


def newcombe_m5_ci(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    alpha: float = 0.05,
) -> ConfidenceInterval:
    """Compute Newcombe (2006) Method 5 score confidence interval for ROC-AUC."""
    y_int, s_flt = validate_array_inputs(y_true, y_score, require_both_classes=True)
    res = fast_delong_from_groups(s_flt[y_int == 1], s_flt[y_int == 0])
    return newcombe_m5_ci_from_auc(res.auc, res.n_pos, res.n_neg, alpha=alpha)


def hanley_mcneil_score_ci(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    alpha: float = 0.05,
) -> ConfidenceInterval:
    """Compute asymmetric Hanley-McNeil score CI using exact (n_pos - 1, n_neg - 1) weights."""
    y_int, s_flt = validate_array_inputs(y_true, y_score, require_both_classes=True)
    res = fast_delong_from_groups(s_flt[y_int == 1], s_flt[y_int == 0])
    return hanley_mcneil_score_ci_from_auc(res.auc, res.n_pos, res.n_neg, alpha=alpha)


def _stratified_bootstrap_draws(
    pos: NDArray[np.float64],
    neg: NDArray[np.float64],
    *,
    n_boot: int,
    seed: int,
) -> NDArray[np.float64]:
    """Exact fast stratified bootstrap AUC draws via precomputed order-statistic indices."""
    m = pos.shape[0]
    n = neg.shape[0]
    neg_sorted = np.sort(neg)
    left = np.searchsorted(neg_sorted, pos, side="left")
    right = np.searchsorted(neg_sorted, pos, side="right")

    rng = np.random.default_rng(seed)
    boot_aucs = np.empty(n_boot, dtype=np.float64)
    p_draws = rng.integers(0, m, size=(n_boot, m))
    n_draws = rng.integers(0, n, size=(n_boot, n))
    denom = 2.0 * float(m * n)

    cw_pad = np.empty(n + 1, dtype=np.int64)
    cw_pad[0] = 0
    for b in range(n_boot):
        counts = np.bincount(n_draws[b], minlength=n)
        np.cumsum(counts, out=cw_pad[1:])
        pi = p_draws[b]
        boot_aucs[b] = float(np.sum(cw_pad[left[pi]] + cw_pad[right[pi]])) / denom
    return boot_aucs


def bootstrap_auc_both_cis(
    pos: NDArray[np.float64],
    neg: NDArray[np.float64],
    res: FastDeLongResult,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[ConfidenceInterval, ConfidenceInterval]:
    """Compute both stratified bootstrap percentile and BCa CIs from shared resamples."""
    a = validate_alpha(alpha)
    if n_boot < 20:
        raise ValueError(f"n_boot must be >= 20, got {n_boot}")

    m = pos.shape[0]
    n = neg.shape[0]
    est = res.auc
    boot_aucs = _stratified_bootstrap_draws(pos, neg, n_boot=n_boot, seed=seed)

    if float(np.max(boot_aucs) - np.min(boot_aucs)) == 0.0:
        val = float(boot_aucs[0])
        ci_p = ConfidenceInterval(
            method="bootstrap_percentile",
            estimate=est,
            lower=val,
            upper=val,
            raw_lower=val,
            raw_upper=val,
            alpha=a,
            collapsed=True,
            overshot=False,
        )
        ci_b = ConfidenceInterval(
            method="bootstrap_bca",
            estimate=est,
            lower=val,
            upper=val,
            raw_lower=val,
            raw_upper=val,
            alpha=a,
            collapsed=True,
            overshot=False,
        )
        return ci_p, ci_b

    lo_p = float(np.quantile(boot_aucs, a / 2.0))
    hi_p = float(np.quantile(boot_aucs, 1.0 - a / 2.0))
    ci_p = ConfidenceInterval(
        method="bootstrap_percentile",
        estimate=est,
        lower=lo_p,
        upper=hi_p,
        raw_lower=lo_p,
        raw_upper=hi_p,
        alpha=a,
        collapsed=(lo_p == hi_p),
        overshot=False,
    )

    if m < 2 or n < 2:
        lo_b, hi_b = lo_p, hi_p
    else:
        prop_less = float(np.mean(boot_aucs < est))
        eps = 1.0 / (2.0 * float(n_boot))
        prop_clipped = min(max(prop_less, eps), 1.0 - eps)
        z0 = float(ndtri(prop_clipped))

        jack_pos = (float(m) * est - res.v10) / float(m - 1)
        jack_neg = (float(n) * est - res.v01) / float(n - 1)
        jack = np.concatenate([jack_pos, jack_neg])
        jack_mean = float(np.mean(jack))
        diff = jack_mean - jack
        denom = float(np.sum(diff**2)) ** 1.5
        acc = 0.0 if denom == 0.0 else float(np.sum(diff**3)) / (6.0 * denom)

        z_lo = float(ndtri(a / 2.0))
        z_hi = float(ndtri(1.0 - a / 2.0))
        a1 = float(ndtr(z0 + (z0 + z_lo) / (1.0 - acc * (z0 + z_lo))))
        a2 = float(ndtr(z0 + (z0 + z_hi) / (1.0 - acc * (z0 + z_hi))))
        a1 = min(max(a1, 0.0), 1.0)
        a2 = min(max(a2, 0.0), 1.0)
        lo_b = float(np.quantile(boot_aucs, a1))
        hi_b = float(np.quantile(boot_aucs, a2))

    ci_b = ConfidenceInterval(
        method="bootstrap_bca",
        estimate=est,
        lower=lo_b,
        upper=hi_b,
        raw_lower=lo_b,
        raw_upper=hi_b,
        alpha=a,
        collapsed=(lo_b == hi_b),
        overshot=False,
    )
    return ci_p, ci_b


def bootstrap_auc_ci(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    method: str = "percentile",
    seed: int = 0,
) -> ConfidenceInterval:
    """Compute stratified bootstrap CI ('percentile' or 'bca') for ROC-AUC.

    Resamples positives (size n_pos) and negatives (size n_neg) independently with replacement.
    """
    if method not in ("percentile", "bca"):
        raise ValueError(f"method must be 'percentile' or 'bca', got {method!r}")

    y_int, s_flt = validate_array_inputs(y_true, y_score, require_both_classes=True)
    pos = s_flt[y_int == 1]
    neg = s_flt[y_int == 0]
    res = fast_delong_from_groups(pos, neg)
    ci_p, ci_b = bootstrap_auc_both_cis(pos, neg, res, n_boot=n_boot, alpha=alpha, seed=seed)
    return ci_p if method == "percentile" else ci_b
