"""Fast vectorized float64 O(n log n) implementations for ROC-AUC, PR-AUC, and DeLong.

Implements Sun & Xu (2014) fast midrank DeLong algorithm and vectorized PR-AUC routines
for large-scale Monte Carlo experiments. All formulas are verified against
:mod:`roccheck.exact`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

from roccheck._validation import validate_array_inputs


def _rankdata_average(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Fast 1D average-rank computation matching scipy.stats.rankdata(..., method='average')."""
    n = a.shape[0]
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    obs = np.empty(n, dtype=np.bool_)
    obs[0] = True
    obs[1:] = sorted_a[1:] != sorted_a[:-1]
    if bool(np.all(obs)):
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        return ranks
    dense = np.cumsum(obs)
    count = np.r_[np.flatnonzero(obs), n]
    mid = 0.5 * (count[dense] + count[dense - 1] + 1.0)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = mid
    return ranks


@dataclass(frozen=True)
class FastDeLongResult:
    """Float64 Sun & Xu (2014) DeLong AUC and variance decomposition."""

    auc: float
    n_pos: int
    n_neg: int
    v10: NDArray[np.float64]
    v01: NDArray[np.float64]
    s10: float
    s01: float
    variance: float


@dataclass(frozen=True)
class FastPairedDeLongResult:
    """Float64 paired DeLong covariance and difference variance."""

    auc_a: float
    auc_b: float
    diff: float
    var_a: float
    var_b: float
    cov_ab: float
    var_diff: float
    z_stat: float
    p_value: float


def _delong_placements(
    pos_scores: NDArray[np.float64],
    neg_scores: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Compute (auc, v10, v01) in O(n log n) via Sun & Xu (2014) midranks.

    For positives X (size m) and negatives Y (size n):
      - T_X = average ranks of X within X alone (1-based)
      - T_Y = average ranks of Y within Y alone (1-based)
      - T_Z = average ranks of [X, Y] in combined sample (1-based)
    Then:
      V10(i) = (T_Z(X_i) - T_X(X_i)) / n
      V01(j) = 1 - (T_Z(Y_j) - T_Y(Y_j)) / m
    """
    m = pos_scores.shape[0]
    n = neg_scores.shape[0]
    combined = np.concatenate([pos_scores, neg_scores])
    tz = _rankdata_average(combined)
    tx = _rankdata_average(pos_scores)
    ty = _rankdata_average(neg_scores)

    v10 = (tz[:m] - tx) / float(n)
    v01 = 1.0 - (tz[m:] - ty) / float(m)
    auc = float(np.mean(v10))
    return auc, v10, v01


def fast_delong_from_groups(
    pos_scores: NDArray[np.float64],
    neg_scores: NDArray[np.float64],
) -> FastDeLongResult:
    """Fast Sun & Xu (2014) DeLong directly from separated positive/negative score arrays."""
    m = pos_scores.shape[0]
    n = neg_scores.shape[0]
    if m == 0 or n == 0:
        raise ValueError(f"Both classes required, got n_pos={m}, n_neg={n}")

    auc, v10, v01 = _delong_placements(pos_scores, neg_scores)
    s10 = float(np.var(v10, ddof=1)) if m >= 2 else float("nan")
    s01 = float(np.var(v01, ddof=1)) if n >= 2 else float("nan")
    variance = s10 / float(m) + s01 / float(n) if (m >= 2 and n >= 2) else float("nan")
    return FastDeLongResult(
        auc=auc,
        n_pos=m,
        n_neg=n,
        v10=v10,
        v01=v01,
        s10=s10,
        s01=s01,
        variance=variance,
    )


def fast_delong(y_true: ArrayLike, y_score: ArrayLike) -> FastDeLongResult:
    """Compute Sun & Xu (2014) O(n log n) DeLong AUC and variance in float64."""
    y_int, s_flt = validate_array_inputs(y_true, y_score, require_both_classes=True)
    pos_scores = s_flt[y_int == 1]
    neg_scores = s_flt[y_int == 0]
    return fast_delong_from_groups(pos_scores, neg_scores)


def fast_paired_delong(
    y_true: ArrayLike,
    y_score_a: ArrayLike,
    y_score_b: ArrayLike,
) -> FastPairedDeLongResult:
    """Compute paired DeLong (1988) comparison for two models in O(n log n) float64.

    Computes var_diff from placement differences (v10_a - v10_b) and (v01_a - v01_b)
    directly to avoid catastrophic cancellation in var_a + var_b - 2 * cov_ab.
    """
    y_int, s_a = validate_array_inputs(y_true, y_score_a, require_both_classes=True)
    y_int_b, s_b = validate_array_inputs(y_true, y_score_b, require_both_classes=True)
    if not np.array_equal(y_int, y_int_b):
        raise ValueError("y_true arrays must match")

    pos_mask = y_int == 1
    neg_mask = ~pos_mask
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        raise ValueError("Paired DeLong requires at least 2 positives and 2 negatives")

    res_a = fast_delong_from_groups(s_a[pos_mask], s_a[neg_mask])
    res_b = fast_delong_from_groups(s_b[pos_mask], s_b[neg_mask])

    d10 = res_a.v10 - res_b.v10
    d01 = res_a.v01 - res_b.v01
    var_diff = float(np.var(d10, ddof=1)) / float(m) + float(np.var(d01, ddof=1)) / float(n)

    c10 = float(np.sum((res_a.v10 - res_a.auc) * (res_b.v10 - res_b.auc))) / float(m - 1)
    c01 = float(np.sum((res_a.v01 - res_a.auc) * (res_b.v01 - res_b.auc))) / float(n - 1)
    cov_ab = c10 / float(m) + c01 / float(n)

    diff = res_a.auc - res_b.auc
    if var_diff <= 0.0:
        z_stat = float("nan") if diff == 0.0 else float(np.copysign(np.inf, diff))
        p_val = float("nan") if diff == 0.0 else 0.0
    else:
        z_stat = diff / float(np.sqrt(var_diff))
        p_val = float(2.0 * ndtr(-abs(z_stat)))

    return FastPairedDeLongResult(
        auc_a=res_a.auc,
        auc_b=res_b.auc,
        diff=diff,
        var_a=res_a.variance,
        var_b=res_b.variance,
        cov_ab=cov_ab,
        var_diff=var_diff,
        z_stat=z_stat,
        p_value=p_val,
    )


def fast_pr_metrics(
    y_true: ArrayLike,
    y_score: ArrayLike,
) -> tuple[float, float, float]:
    """Compute (step_ap, trap_pr_auc, davis_goadrich_pr_auc) in O(n log n) float64."""
    y_int, s_flt = validate_array_inputs(y_true, y_score, require_both_classes=True)
    order = np.argsort(-s_flt, kind="mergesort")
    s_sorted = s_flt[order]
    y_sorted = y_int[order]

    # Unique descending score group end indices
    distinct_idx = np.flatnonzero(np.diff(s_sorted))
    group_ends = np.r_[distinct_idx, s_sorted.shape[0] - 1]

    tps = np.cumsum(y_sorted, dtype=np.int64)[group_ends]
    counts = group_ends + 1
    fps = counts - tps
    n_pos = int(tps[-1])

    # Stop at the first threshold reaching recall = 1.0 (matches sklearn precision_recall_curve)
    last_idx = int(np.searchsorted(tps, n_pos))
    tps = tps[: last_idx + 1]
    fps = fps[: last_idx + 1]
    counts = counts[: last_idx + 1]

    recalls = tps / float(n_pos)
    precisions = tps / counts.astype(np.float64)

    # Step-function Average Precision
    prev_recalls = np.r_[0.0, recalls[:-1]]
    step_ap = float(np.sum((recalls - prev_recalls) * precisions))

    # Trapezoidal PR-AUC with (0, 1) anchor
    r_curve = np.r_[0.0, recalls]
    p_curve = np.r_[1.0, precisions]
    trap_auc = float(np.sum(np.diff(r_curve) * 0.5 * (p_curve[:-1] + p_curve[1:])))

    # Continuous Davis-Goadrich (2006) / Keilwagen-Grosse-Grau (2014) nonlinear interpolation
    prev_tps = np.r_[0, tps[:-1]]
    prev_fps = np.r_[0, fps[:-1]]
    d_tp = tps - prev_tps
    d_fp = fps - prev_fps

    dg_area = 0.0
    pos_step = d_tp > 0
    if np.any(pos_step):
        dt = d_tp[pos_step].astype(np.float64)
        df = d_fp[pos_step].astype(np.float64)
        tp_a = prev_tps[pos_step].astype(np.float64)
        fp_a = prev_fps[pos_step].astype(np.float64)
        n_a = tp_a + fp_a
        n_b = n_a + dt + df

        h = df / dt
        m = 1.0 + h
        c = fp_a - h * tp_a
        linear_mask = (n_a == 0.0) | (np.abs(c) < 1e-15 * np.maximum(1.0, n_b))
        seg = np.empty_like(dt)
        seg[linear_mask] = dt[linear_mask] / m[linear_mask]
        nl = ~linear_mask
        if np.any(nl):
            seg[nl] = (dt[nl] - (c[nl] / m[nl]) * np.log(n_b[nl] / n_a[nl])) / m[nl]
        dg_area = float(np.sum(seg) / float(n_pos))

    return step_ap, trap_auc, dg_area
