"""Exact rational (fractions.Fraction) reference oracles for ROC-AUC, PR-AUC, and DeLong.

Every exact metric and variance in this module uses arbitrary-precision integer and
:class:`fractions.Fraction` arithmetic, avoiding floating-point rounding and catastrophic
cancellation. All O(n log n) tie-grouped algorithms are algebraically identical to the
defining O(n1 * n0) Mann-Whitney / DeLong formulas.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from roccheck._validation import ExactScalar, validate_exact_inputs


@dataclass(frozen=True)
class TieGroup:
    """Exact score tie group ordered from highest score to lowest score."""

    score: Fraction
    n_pos: int
    n_neg: int


@dataclass(frozen=True)
class ExactDeLongResult:
    """Exact rational DeLong (1988) AUC and variance decomposition."""

    auc: Fraction
    n_pos: int
    n_neg: int
    v10: tuple[Fraction, ...]
    v01: tuple[Fraction, ...]
    s10: Fraction | None
    s01: Fraction | None
    variance: Fraction | None
    n_unique_scores: int
    has_ties: bool

    @property
    def variance_collapsed(self) -> bool:
        """True if DeLong variance is defined and identically zero."""
        return self.variance is not None and self.variance == 0


@dataclass(frozen=True)
class ExactPairedDeLongResult:
    """Exact rational paired DeLong (1988) covariance for two models on shared labels."""

    auc_a: Fraction
    auc_b: Fraction
    diff: Fraction
    var_a: Fraction
    var_b: Fraction
    cov_ab: Fraction
    var_diff: Fraction
    s10_ab: Fraction
    s01_ab: Fraction
    n_pos: int
    n_neg: int


@dataclass(frozen=True)
class ExactPermutationResult:
    """Exact conditional permutation test result for Mann-Whitney ROC-AUC."""

    u_observed: Fraction
    auc_observed: Fraction
    p_greater: Fraction
    p_less: Fraction
    p_two_sided_doubled: Fraction
    p_two_sided_symmetric: Fraction
    n_permutations: int
    n_pos: int
    n_neg: int


def _group_sorted_descending(
    labels: list[int],
    scores: list[Fraction],
) -> tuple[list[TieGroup], list[int]]:
    """Group observations by exact Fraction score in descending order.

    Returns (groups, group_index_per_observation).
    """
    n = len(labels)
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    groups: list[TieGroup] = []
    obs_group = [0] * n

    cur_score = scores[order[0]]
    cur_pos = 0
    cur_neg = 0
    g_idx = 0
    for idx in order:
        sc = scores[idx]
        if sc != cur_score:
            groups.append(TieGroup(score=cur_score, n_pos=cur_pos, n_neg=cur_neg))
            g_idx += 1
            cur_score = sc
            cur_pos = 0
            cur_neg = 0
        if labels[idx] == 1:
            cur_pos += 1
        else:
            cur_neg += 1
        obs_group[idx] = g_idx

    groups.append(TieGroup(score=cur_score, n_pos=cur_pos, n_neg=cur_neg))
    return groups, obs_group


def exact_roc_auc(
    y_true: Sequence[int | bool] | NDArray[np.generic],
    y_score: Sequence[ExactScalar] | NDArray[np.generic],
) -> Fraction:
    """Compute exact Mann-Whitney ROC-AUC as a :class:`fractions.Fraction`.

    Uses exact tie handling: psi(x_+, x_-) = 1 if x_+ > x_-, 1/2 if x_+ == x_-, else 0.
    """
    labels, scores = validate_exact_inputs(y_true, y_score, require_both_classes=True)
    groups, _ = _group_sorted_descending(labels, scores)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos

    neg_below = n_neg
    twice_u = 0
    for g in groups:
        neg_below -= g.n_neg
        twice_u += g.n_pos * (2 * neg_below + g.n_neg)

    return Fraction(twice_u, 2 * n_pos * n_neg)


def exact_roc_curve_trapezoid(
    y_true: Sequence[int | bool] | NDArray[np.generic],
    y_score: Sequence[ExactScalar] | NDArray[np.generic],
) -> tuple[Fraction, list[tuple[Fraction, Fraction]]]:
    """Compute exact ROC curve points (FPR, TPR) and trapezoidal area as Fractions.

    Algebraically identical to :func:`exact_roc_auc`; included as an independent geometric
    cross-check.
    """
    labels, scores = validate_exact_inputs(y_true, y_score, require_both_classes=True)
    groups, _ = _group_sorted_descending(labels, scores)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos

    points: list[tuple[Fraction, Fraction]] = [(Fraction(0), Fraction(0))]
    tp = 0
    fp = 0
    area = Fraction(0)
    prev_fpr = Fraction(0)
    prev_tpr = Fraction(0)

    for g in groups:
        tp += g.n_pos
        fp += g.n_neg
        fpr = Fraction(fp, n_neg)
        tpr = Fraction(tp, n_pos)
        points.append((fpr, tpr))
        area += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
        prev_fpr = fpr
        prev_tpr = tpr

    return area, points


def exact_average_precision(
    y_true: Sequence[int | bool] | NDArray[np.generic],
    y_score: Sequence[ExactScalar] | NDArray[np.generic],
) -> Fraction:
    """Compute exact step-function Average Precision (PR-AUC) as a Fraction.

    Matches the definition AP = sum_g (R_g - R_{g-1}) * P_g over unique descending score
    thresholds g, which matches scikit-learn's ``average_precision_score`` in exact arithmetic.
    """
    labels, scores = validate_exact_inputs(y_true, y_score, require_both_classes=True)
    groups, _ = _group_sorted_descending(labels, scores)
    n_pos = sum(labels)

    tp = 0
    fp = 0
    ap = Fraction(0)
    for g in groups:
        tp += g.n_pos
        fp += g.n_neg
        if g.n_pos > 0:
            ap += Fraction(g.n_pos * tp, n_pos * (tp + fp))
    return ap


def exact_pr_curve(
    y_true: Sequence[int | bool] | NDArray[np.generic],
    y_score: Sequence[ExactScalar] | NDArray[np.generic],
) -> list[tuple[Fraction, Fraction]]:
    """Return exact (recall, precision) operating points matching sklearn's convention.

    Points are ordered from recall = 0 to recall = 1, starting with the (0, 1) anchor,
    followed by unique descending score thresholds up to the first threshold reaching
    recall = 1 (matching scikit-learn's ``precision_recall_curve``).
    """
    labels, scores = validate_exact_inputs(y_true, y_score, require_both_classes=True)
    groups, _ = _group_sorted_descending(labels, scores)
    n_pos = sum(labels)

    points: list[tuple[Fraction, Fraction]] = [(Fraction(0), Fraction(1))]
    tp = 0
    fp = 0
    for g in groups:
        tp += g.n_pos
        fp += g.n_neg
        recall = Fraction(tp, n_pos)
        precision = Fraction(tp, tp + fp)
        points.append((recall, precision))
        if tp == n_pos:
            break
    return points


def exact_pr_auc_trapezoid(
    y_true: Sequence[int | bool] | NDArray[np.generic],
    y_score: Sequence[ExactScalar] | NDArray[np.generic],
) -> Fraction:
    """Compute exact trapezoidal PR-AUC matching ``auc(recall, precision)`` in sklearn.

    Integrates linearly between consecutive points of :func:`exact_pr_curve`.
    """
    points = exact_pr_curve(y_true, y_score)
    area = Fraction(0)
    for (r0, p0), (r1, p1) in zip(points, points[1:], strict=False):
        if r1 != r0:
            area += (r1 - r0) * (p0 + p1) / 2
    return area


def pr_auc_davis_goadrich(
    y_true: Sequence[int | bool] | NDArray[np.generic],
    y_score: Sequence[ExactScalar] | NDArray[np.generic],
) -> float:
    """Compute continuous Davis-Goadrich (2006) / Keilwagen-Grosse-Grau (2014) PR-AUC.

    Uses exact rational grouping of operating points, then evaluates the closed-form
    nonlinear interpolation integral in float64 along each ROC-linear segment
    (TP_a, FP_a) -> (TP_b, FP_b):

        P(x) = x / ((1 + h) * x + (FP_a - h * TP_a)),  h = (FP_b - FP_a) / (TP_b - TP_a)

    For segments starting at (0, 0), P(x) is constant and equals TP_b / (TP_b + FP_b).
    """
    labels, scores = validate_exact_inputs(y_true, y_score, require_both_classes=True)
    groups, _ = _group_sorted_descending(labels, scores)
    n_pos = sum(labels)

    tp_a = 0
    fp_a = 0
    area = 0.0

    for g in groups:
        tp_b = tp_a + g.n_pos
        fp_b = fp_a + g.n_neg
        d_tp = g.n_pos
        d_fp = g.n_neg

        if d_tp > 0:
            h = d_fp / d_tp
            m = 1.0 + h
            c = fp_a - h * tp_a
            n_a = tp_a + fp_a
            n_b = tp_b + fp_b
            if n_a == 0 or abs(c) < 1e-15 * max(1.0, float(n_b)):
                seg = d_tp / m
            else:
                seg = (d_tp - (c / m) * math.log(n_b / n_a)) / m
            area += seg / n_pos

        tp_a = tp_b
        fp_a = fp_b
        if tp_a == n_pos:
            break

    return area


def exact_delong(
    y_true: Sequence[int | bool] | NDArray[np.generic],
    y_score: Sequence[ExactScalar] | NDArray[np.generic],
) -> ExactDeLongResult:
    """Compute exact rational DeLong (1988) AUC, structural components, and variance.

    Structural components:
      V10(i) = (1 / n_0) * sum_{j: y_j=0} psi(s_i, s_j)  for positives i (in input order)
      V01(j) = (1 / n_1) * sum_{i: y_i=1} psi(s_i, s_j)  for negatives j (in input order)
      S10 = (1 / (n_1 - 1)) * sum_i (V10(i) - theta)^2   (None if n_1 < 2)
      S01 = (1 / (n_0 - 1)) * sum_j (V01(j) - theta)^2   (None if n_0 < 2)
      Var = S10 / n_1 + S01 / n_0                         (None if n_1 < 2 or n_0 < 2)
    """
    labels, scores = validate_exact_inputs(y_true, y_score, require_both_classes=True)
    groups, obs_group = _group_sorted_descending(labels, scores)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos

    # Compute exact group-level V10 and V01 using integer numerators first.
    group_v10_num: list[int] = []  # V10(g) = group_v10_num[g] / (2 * n_neg)
    group_v01_num: list[int] = []  # V01(g) = group_v01_num[g] / (2 * n_pos)

    pos_above = 0
    neg_below = n_neg
    twice_u = 0

    for g in groups:
        neg_below -= g.n_neg
        v10_n = 2 * neg_below + g.n_neg
        v01_n = 2 * pos_above + g.n_pos
        group_v10_num.append(v10_n)
        group_v01_num.append(v01_n)
        twice_u += g.n_pos * v10_n
        pos_above += g.n_pos

    auc = Fraction(twice_u, 2 * n_pos * n_neg)
    group_v10 = [Fraction(num, 2 * n_neg) for num in group_v10_num]
    group_v01 = [Fraction(num, 2 * n_pos) for num in group_v01_num]

    v10_list = [group_v10[obs_group[i]] for i, y in enumerate(labels) if y == 1]
    v01_list = [group_v01[obs_group[i]] for i, y in enumerate(labels) if y == 0]

    # Exact integer sums of squared deviations:
    # V10(g) - auc = (n_pos * v10_n - twice_u) / (2 * n_pos * n_neg)
    denom_sq = (2 * n_pos * n_neg) ** 2
    s10: Fraction | None = None
    if n_pos >= 2:
        ss10_int = sum(
            g.n_pos * (n_pos * v10_n - twice_u) ** 2
            for g, v10_n in zip(groups, group_v10_num, strict=True)
            if g.n_pos > 0
        )
        s10 = Fraction(ss10_int, (n_pos - 1) * denom_sq)

    s01: Fraction | None = None
    if n_neg >= 2:
        ss01_int = sum(
            g.n_neg * (n_neg * v01_n - twice_u) ** 2
            for g, v01_n in zip(groups, group_v01_num, strict=True)
            if g.n_neg > 0
        )
        s01 = Fraction(ss01_int, (n_neg - 1) * denom_sq)

    variance: Fraction | None = None
    if s10 is not None and s01 is not None:
        variance = s10 / n_pos + s01 / n_neg

    return ExactDeLongResult(
        auc=auc,
        n_pos=n_pos,
        n_neg=n_neg,
        v10=tuple(v10_list),
        v01=tuple(v01_list),
        s10=s10,
        s01=s01,
        variance=variance,
        n_unique_scores=len(groups),
        has_ties=len(groups) < len(labels),
    )


def exact_paired_delong(
    y_true: Sequence[int | bool] | NDArray[np.generic],
    y_score_a: Sequence[ExactScalar] | NDArray[np.generic],
    y_score_b: Sequence[ExactScalar] | NDArray[np.generic],
) -> ExactPairedDeLongResult:
    """Compute exact rational paired DeLong (1988) covariance for two models."""
    res_a = exact_delong(y_true, y_score_a)
    res_b = exact_delong(y_true, y_score_b)
    if res_a.variance is None or res_b.variance is None:
        raise ValueError("Paired DeLong variance requires at least 2 positives and 2 negatives")

    n_pos = res_a.n_pos
    n_neg = res_a.n_neg

    # Use integer numerators (common denominator 2 * n_pos * n_neg) for speed.
    scale_10 = 2 * n_neg
    scale_01 = 2 * n_pos
    u2_a = int(res_a.auc * 2 * n_pos * n_neg)
    u2_b = int(res_b.auc * 2 * n_pos * n_neg)
    denom_sq = (2 * n_pos * n_neg) ** 2

    cov10_int = 0
    for va, vb in zip(res_a.v10, res_b.v10, strict=True):
        da = n_pos * int(va * scale_10) - u2_a
        db = n_pos * int(vb * scale_10) - u2_b
        cov10_int += da * db

    cov01_int = 0
    for va, vb in zip(res_a.v01, res_b.v01, strict=True):
        da = n_neg * int(va * scale_01) - u2_a
        db = n_neg * int(vb * scale_01) - u2_b
        cov01_int += da * db

    s10_ab = Fraction(cov10_int, (n_pos - 1) * denom_sq)
    s01_ab = Fraction(cov01_int, (n_neg - 1) * denom_sq)
    cov_ab = s10_ab / n_pos + s01_ab / n_neg
    var_diff = res_a.variance + res_b.variance - 2 * cov_ab

    return ExactPairedDeLongResult(
        auc_a=res_a.auc,
        auc_b=res_b.auc,
        diff=res_a.auc - res_b.auc,
        var_a=res_a.variance,
        var_b=res_b.variance,
        cov_ab=cov_ab,
        var_diff=var_diff,
        s10_ab=s10_ab,
        s01_ab=s01_ab,
        n_pos=n_pos,
        n_neg=n_neg,
    )


def exact_permutation_test(
    y_true: Sequence[int | bool] | NDArray[np.generic],
    y_score: Sequence[ExactScalar] | NDArray[np.generic],
    *,
    max_permutations: int = 250_000,
) -> ExactPermutationResult:
    """Compute exact conditional permutation p-values for Mann-Whitney ROC-AUC.

    Enumerates all C(n, n_pos) label assignments over the fixed observed scores
    (including exact tie structure). Raises ValueError if C(n, n_pos) exceeds
    ``max_permutations``.

    Returns both two-sided conventions:
      - ``p_two_sided_doubled`` = min(1, 2 * min(p_greater, p_less))
      - ``p_two_sided_symmetric`` = P(|U - n_pos*n_neg/2| >= |U_obs - n_pos*n_neg/2|)
    """
    labels, scores = validate_exact_inputs(y_true, y_score, require_both_classes=True)
    n = len(labels)
    n_pos = sum(labels)
    n_neg = n - n_pos
    total = math.comb(n, n_pos)
    if total > max_permutations:
        raise ValueError(f"C({n}, {n_pos}) = {total} exceeds max_permutations={max_permutations}")

    # Map scores to exact doubled midranks (integers!):
    # Twice the Mann-Whitney U for a subset S of size n_pos is:
    #   2*U(S) = sum_{i in S} 2*rank(i) - n_pos*(n_pos + 1)
    # where 1-based ascending midrank gives 2*rank(i) as an exact integer!
    order = sorted(range(n), key=lambda i: scores[i])
    twice_midrank = [0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and scores[order[j]] == scores[order[i]]:
            j += 1
        # 1-based positions are i+1 .. j; sum = (i+1 + j) * count / 2 => 2*midrank = i + j + 1
        tmr = i + j + 1
        for k in range(i, j):
            twice_midrank[order[k]] = tmr
        i = j

    offset = n_pos * (n_pos + 1)
    twice_u_obs = sum(twice_midrank[idx] for idx, y in enumerate(labels) if y == 1) - offset
    twice_u_mid = n_pos * n_neg  # 2 * (n_pos * n_neg / 2)
    abs_dev_obs = abs(twice_u_obs - twice_u_mid)

    ge_count = 0
    le_count = 0
    sym_count = 0
    for comb in combinations(twice_midrank, n_pos):
        tu = sum(comb) - offset
        if tu >= twice_u_obs:
            ge_count += 1
        if tu <= twice_u_obs:
            le_count += 1
        if abs(tu - twice_u_mid) >= abs_dev_obs:
            sym_count += 1

    p_greater = Fraction(ge_count, total)
    p_less = Fraction(le_count, total)
    p_doubled = min(Fraction(1), 2 * min(p_greater, p_less))
    p_sym = Fraction(sym_count, total)

    return ExactPermutationResult(
        u_observed=Fraction(twice_u_obs, 2),
        auc_observed=Fraction(twice_u_obs, 2 * n_pos * n_neg),
        p_greater=p_greater,
        p_less=p_less,
        p_two_sided_doubled=p_doubled,
        p_two_sided_symmetric=p_sym,
        n_permutations=total,
        n_pos=n_pos,
        n_neg=n_neg,
    )
