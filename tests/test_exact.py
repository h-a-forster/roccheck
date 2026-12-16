"""Unit tests for exact rational oracles and O(n log n) float64 equivalents."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from roccheck.exact import (
    exact_average_precision,
    exact_delong,
    exact_paired_delong,
    exact_permutation_test,
    exact_pr_auc_trapezoid,
    exact_roc_auc,
    exact_roc_curve_trapezoid,
    pr_auc_davis_goadrich,
)
from roccheck.fast import fast_delong, fast_paired_delong, fast_pr_metrics


def _naive_exact_delong(
    y_true: list[int],
    y_score: list[Fraction],
) -> tuple[Fraction, list[Fraction], list[Fraction], Fraction | None]:
    """Independent O(n_pos * n_neg) brute-force DeLong reference for cross-checking."""
    pos = [s for y, s in zip(y_true, y_score, strict=True) if y == 1]
    neg = [s for y, s in zip(y_true, y_score, strict=True) if y == 0]
    m = len(pos)
    n = len(neg)

    def psi(x: Fraction, y: Fraction) -> Fraction:
        if x > y:
            return Fraction(1)
        if x == y:
            return Fraction(1, 2)
        return Fraction(0)

    v10 = [sum((psi(x, y) for y in neg), Fraction(0)) / n for x in pos]
    v01 = [sum((psi(x, y) for x in pos), Fraction(0)) / m for y in neg]
    auc = sum(v10, Fraction(0)) / m
    assert auc == sum(v01, Fraction(0)) / n

    if m < 2 or n < 2:
        return auc, v10, v01, None
    s10 = sum(((v - auc) ** 2 for v in v10), Fraction(0)) / (m - 1)
    s01 = sum(((v - auc) ** 2 for v in v01), Fraction(0)) / (n - 1)
    return auc, v10, v01, s10 / m + s01 / n


def test_hand_computed_roc_and_delong() -> None:
    # 2 positives [10, 5], 3 negatives [8, 5, 1]
    # Pairs (10 vs 8,5,1): 1, 1, 1 -> V10(0) = 1
    # Pairs (5  vs 8,5,1): 0, 1/2, 1 -> V10(1) = 1/2
    # AUC = 3/4
    # V01: 8 loses to 10 only -> 1/2; 5 loses to 10, ties 5 -> 3/4; 1 loses to both -> 1
    # S10 = [(1 - 3/4)^2 + (1/2 - 3/4)^2] / 1 = 1/8
    # S01 = [(1/2 - 3/4)^2 + (3/4 - 3/4)^2 + (1 - 3/4)^2] / 2 = (1/16 + 0 + 1/16) / 2 = 1/16
    # Var = (1/8)/2 + (1/16)/3 = 1/16 + 1/48 = 4/48 = 1/12
    y = [1, 1, 0, 0, 0]
    s = [10, 5, 8, 5, 1]
    assert exact_roc_auc(y, s) == Fraction(3, 4)
    area, _ = exact_roc_curve_trapezoid(y, s)
    assert area == Fraction(3, 4)

    dl = exact_delong(y, s)
    assert dl.auc == Fraction(3, 4)
    assert dl.v10 == (Fraction(1), Fraction(1, 2))
    assert dl.v01 == (Fraction(1, 2), Fraction(3, 4), Fraction(1))
    assert dl.s10 == Fraction(1, 8)
    assert dl.s01 == Fraction(1, 16)
    assert dl.variance == Fraction(1, 12)
    assert not dl.variance_collapsed


def test_hand_computed_pr_sign_flip() -> None:
    # Case A: untied top negatives -> trapezoid DEFLATES relative to step AP
    y_a = [0, 0, 1, 1, 0]
    s_a = [10, 9, 8, 5, 1]
    # Thresholds: 10(tp=0,fp=1), 9(tp=0,fp=2), 8(tp=1,fp=2,p=1/3,r=1/2), 5(tp=2,fp=2,p=1/2,r=1)
    # Step AP = (1/2)*(1/3) + (1/2)*(1/2) = 5/12
    # Trap PR = (1/2)*(0 + 1/3)/2 + (1/2)*(1/3 + 1/2)/2 = 1/12 + 5/24 = 7/24 < 5/12
    assert exact_average_precision(y_a, s_a) == Fraction(5, 12)
    assert exact_pr_auc_trapezoid(y_a, s_a) == Fraction(7, 24)

    # Case B: top tie between positives and negatives -> trapezoid INFLATES via (0,1) anchor
    y_b = [0, 0, 1, 1, 0]
    s_b = [10, 10, 10, 5, 1]
    # Threshold 10: tp=1, fp=2 -> r=1/2, p=1/3; Threshold 5: tp=2, fp=2 -> r=1, p=1/2
    # Step AP = 5/12 (unchanged!)
    # Trap PR = (1/2)*(1 + 1/3)/2 + (1/2)*(1/3 + 1/2)/2 = 1/3 + 5/24 = 13/24 > 5/12
    assert exact_average_precision(y_b, s_b) == Fraction(5, 12)
    assert exact_pr_auc_trapezoid(y_b, s_b) == Fraction(13, 24)

    # Case C: constant uninformative score at prevalence 1/1000
    y_c = [1] + [0] * 999
    s_c = [0] * 1000
    assert exact_average_precision(y_c, s_c) == Fraction(1, 1000)
    assert exact_pr_auc_trapezoid(y_c, s_c) == Fraction(1001, 2000)
    assert math.isclose(pr_auc_davis_goadrich(y_c, s_c), 0.001, abs_tol=1e-15)


def test_exact_vs_naive_and_fast_randomized() -> None:
    rng = np.random.default_rng(12345)
    for trial in range(30):
        n_pos = int(rng.integers(2, 18))
        n_neg = int(rng.integers(2, 30))
        y = [1] * n_pos + [0] * n_neg
        rng.shuffle(y)
        if trial % 2 == 0:
            # Heavy ties (integer 0..4)
            s_raw = rng.integers(0, 5, size=len(y)).astype(np.float64)
        else:
            s_raw = rng.normal(size=len(y))

        s_frac = [Fraction(float(v)) for v in s_raw]
        naive_auc, naive_v10, naive_v01, naive_var = _naive_exact_delong(y, s_frac)

        dl = exact_delong(y, s_raw)
        assert dl.auc == naive_auc
        assert list(dl.v10) == naive_v10
        assert list(dl.v01) == naive_v01
        assert dl.variance == naive_var

        area, _ = exact_roc_curve_trapezoid(y, s_raw)
        assert area == naive_auc

        # Fast vectorized O(n log n) agrees to float64 precision
        fdl = fast_delong(y, s_raw)
        assert math.isclose(fdl.auc, float(dl.auc), abs_tol=1e-14)
        assert dl.variance is not None
        assert math.isclose(fdl.variance, float(dl.variance), abs_tol=1e-14)
        np.testing.assert_allclose(fdl.v10, [float(v) for v in dl.v10], atol=1e-14)
        np.testing.assert_allclose(fdl.v01, [float(v) for v in dl.v01], atol=1e-14)

        f_ap, f_trap, f_dg = fast_pr_metrics(y, s_raw)
        assert math.isclose(f_ap, float(exact_average_precision(y, s_raw)), abs_tol=1e-14)
        assert math.isclose(f_trap, float(exact_pr_auc_trapezoid(y, s_raw)), abs_tol=1e-14)
        assert math.isclose(f_dg, pr_auc_davis_goadrich(y, s_raw), abs_tol=1e-14)


def test_paired_delong_exact_vs_fast_and_identical_models() -> None:
    rng = np.random.default_rng(99)
    y = np.array([1] * 12 + [0] * 28, dtype=np.int8)
    sa = rng.normal(1.2, 1.0, size=40)
    sb = 0.7 * sa + 0.3 * rng.normal(1.0, 1.0, size=40)

    ex = exact_paired_delong(y, sa, sb)
    fa = fast_paired_delong(y, sa, sb)
    assert ex.var_diff >= 0
    assert math.isclose(fa.diff, float(ex.diff), abs_tol=1e-14)
    assert math.isclose(fa.cov_ab, float(ex.cov_ab), abs_tol=1e-14)
    assert math.isclose(fa.var_diff, float(ex.var_diff), abs_tol=1e-14)

    # Identical scores -> exact var_diff == 0 (never negative!)
    ex_same = exact_paired_delong(y, sa, sa)
    assert ex_same.var_diff == Fraction(0)
    fa_same = fast_paired_delong(y, sa, sa)
    assert fa_same.var_diff == 0.0
    assert math.isnan(fa_same.z_stat)


def test_exact_permutation_known_cases() -> None:
    # 4 pos, 4 neg, scores [1,1,1,1, 0,0,0,0], observed 3 pos in 1s, 1 pos in 0s
    # Ways to pick 3 of 4 ones and 1 of 4 zeros = 4*4 = 16; all 4 ones = 1 -> 17/70
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    s = [1, 1, 1, 0, 1, 0, 0, 0]
    res = exact_permutation_test(y, s)
    assert res.u_observed == Fraction(12)
    assert res.p_greater == Fraction(17, 70)
    assert res.p_two_sided_doubled == Fraction(34, 70)
    assert res.n_permutations == 70


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        exact_roc_auc([], [])
    with pytest.raises(ValueError, match="same length"):
        exact_roc_auc([1, 0], [0.5])
    with pytest.raises(ValueError, match="Both positive and negative"):
        exact_roc_auc([1, 1, 1], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="finite"):
        exact_roc_auc([1, 0], [float("inf"), 0.0])
    with pytest.raises(ValueError, match="boolean"):
        exact_roc_auc([1, 0], [True, False])
