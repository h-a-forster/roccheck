"""Unit tests for ROC-AUC confidence interval methods and Clopper-Pearson intervals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roccheck.intervals import (
    bootstrap_auc_ci,
    clopper_pearson_ci,
    delong_brunner_munzel_ci,
    delong_logit_ci,
    delong_wald_ci,
    hanley_mcneil_ci,
    hanley_mcneil_score_ci,
    newcombe_m5_ci,
)


def test_perfect_separation_collapse_vs_score_intervals() -> None:
    y = np.array([1] * 5 + [0] * 95, dtype=np.int8)
    s = np.array([10.0] * 5 + [0.0] * 95, dtype=np.float64)

    wald = delong_wald_ci(y, s)
    assert wald.collapsed and wald.lower == 1.0 and wald.upper == 1.0

    bm = delong_brunner_munzel_ci(y, s)
    assert bm.collapsed and math.isnan(bm.lower) and math.isnan(bm.upper)

    logit = delong_logit_ci(y, s)
    assert logit.collapsed and logit.lower == 1.0 and logit.upper == 1.0

    hm = hanley_mcneil_ci(y, s)
    assert hm.collapsed and hm.lower == 1.0 and hm.upper == 1.0

    boot_p = bootstrap_auc_ci(y, s, n_boot=100, method="percentile", seed=7)
    assert boot_p.collapsed and boot_p.lower == 1.0 and boot_p.upper == 1.0

    # Score intervals NEVER collapse at AUC = 1 and stay strictly inside [0, 1]
    m5 = newcombe_m5_ci(y, s)
    hm_asym = hanley_mcneil_score_ci(y, s)
    assert not m5.collapsed and not m5.overshot
    assert not hm_asym.collapsed and not hm_asym.overshot
    assert 0.0 < hm_asym.lower < m5.lower < 1.0
    assert m5.upper == 1.0 and hm_asym.upper == 1.0


def test_near_separation_overshoot_and_asymmetry() -> None:
    y = np.array([1] * 5 + [0] * 95, dtype=np.int8)
    s = np.concatenate([np.array([10.0, 9.0, 8.0, 7.0, 1.0]), np.linspace(0.0, 2.0, 95)])

    wald = delong_wald_ci(y, s, clip=False)
    assert wald.overshot and wald.raw_upper > 1.0

    wald_clip = delong_wald_ci(y, s, clip=True)
    assert wald_clip.overshot and wald_clip.upper == 1.0

    logit = delong_logit_ci(y, s)
    assert not logit.overshot and 0.0 < logit.lower < logit.estimate < logit.upper < 1.0

    m5 = newcombe_m5_ci(y, s)
    hm_asym = hanley_mcneil_score_ci(y, s)
    # Under extreme class imbalance (n_pos=5 << n_neg=95) and high AUC, asymmetric HM score
    # retains the O(1/n_pos) variance term while Newcombe M5 halves it via n*=(n1+n0)/2-1.
    assert hm_asym.width > m5.width
    assert 0.0 < hm_asym.lower < hm_asym.estimate < hm_asym.upper < 1.0


def test_zero_auc_boundary_score_intervals() -> None:
    y = np.array([1] * 5 + [0] * 95, dtype=np.int8)
    s = np.array([0.0] * 5 + [10.0] * 95, dtype=np.float64)

    m5 = newcombe_m5_ci(y, s)
    hm_asym = hanley_mcneil_score_ci(y, s)
    assert m5.lower == 0.0 and 0.0 < m5.upper < 1.0
    assert hm_asym.lower == 0.0 and 0.0 < hm_asym.upper < 1.0


def test_balanced_n_newcombe_equals_asymmetric_hm_score() -> None:
    # When n_pos == n_neg, n* = (n_pos + n_neg)/2 - 1 == n_pos - 1 == n_neg - 1 identically!
    rng = np.random.default_rng(42)
    y = np.array([1] * 50 + [0] * 50, dtype=np.int8)
    s = np.concatenate([rng.normal(1.5, 1.0, 50), rng.normal(0.0, 1.0, 50)])

    m5 = newcombe_m5_ci(y, s)
    hm_asym = hanley_mcneil_score_ci(y, s)
    assert math.isclose(m5.lower, hm_asym.lower, abs_tol=1e-12)
    assert math.isclose(m5.upper, hm_asym.upper, abs_tol=1e-12)


def test_bootstrap_percentile_and_bca_sanity() -> None:
    rng = np.random.default_rng(11)
    y = np.array([1] * 40 + [0] * 60, dtype=np.int8)
    s = np.concatenate([rng.normal(1.2, 1.0, 40), rng.normal(0.0, 1.0, 60)])

    bp = bootstrap_auc_ci(y, s, n_boot=400, method="percentile", seed=123)
    bb = bootstrap_auc_ci(y, s, n_boot=400, method="bca", seed=123)
    assert not bp.collapsed and not bb.collapsed
    assert 0.0 < bp.lower < bp.estimate < bp.upper < 1.0
    assert 0.0 < bb.lower < bb.estimate < bb.upper < 1.0


def test_clopper_pearson_exact_properties() -> None:
    lo0, hi0 = clopper_pearson_ci(0, 100, alpha=0.05)
    assert lo0 == 0.0
    assert math.isclose(hi0, 1.0 - 0.025 ** (1.0 / 100.0), abs_tol=1e-12)

    lo1, hi1 = clopper_pearson_ci(100, 100, alpha=0.05)
    assert hi1 == 1.0
    assert math.isclose(lo1, 0.025 ** (1.0 / 100.0), abs_tol=1e-12)

    lo_mid, hi_mid = clopper_pearson_ci(50, 100, alpha=0.05)
    assert math.isclose(lo_mid + hi_mid, 1.0, abs_tol=1e-12)

    with pytest.raises(ValueError):
        clopper_pearson_ci(101, 100)
