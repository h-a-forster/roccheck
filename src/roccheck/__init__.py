"""Exact rational references and finite-sample audits for ROC-AUC, PR-AUC, and DeLong CIs."""

from roccheck.exact import (
    ExactDeLongResult,
    ExactPairedDeLongResult,
    ExactPermutationResult,
    exact_average_precision,
    exact_delong,
    exact_paired_delong,
    exact_permutation_test,
    exact_pr_auc_trapezoid,
    exact_pr_curve,
    exact_roc_auc,
    exact_roc_curve_trapezoid,
    pr_auc_davis_goadrich,
)
from roccheck.fast import (
    FastDeLongResult,
    FastPairedDeLongResult,
    fast_delong,
    fast_paired_delong,
    fast_pr_metrics,
)
from roccheck.intervals import (
    ConfidenceInterval,
    bootstrap_auc_ci,
    clopper_pearson_ci,
    delong_brunner_munzel_ci,
    delong_logit_ci,
    delong_wald_ci,
    hanley_mcneil_ci,
    hanley_mcneil_score_ci,
    newcombe_m5_ci,
)

__version__ = "0.1.0"

__all__ = [
    "ConfidenceInterval",
    "ExactDeLongResult",
    "ExactPairedDeLongResult",
    "ExactPermutationResult",
    "FastDeLongResult",
    "FastPairedDeLongResult",
    "__version__",
    "bootstrap_auc_ci",
    "clopper_pearson_ci",
    "delong_brunner_munzel_ci",
    "delong_logit_ci",
    "delong_wald_ci",
    "exact_average_precision",
    "exact_delong",
    "exact_paired_delong",
    "exact_permutation_test",
    "exact_pr_auc_trapezoid",
    "exact_pr_curve",
    "exact_roc_auc",
    "exact_roc_curve_trapezoid",
    "fast_delong",
    "fast_paired_delong",
    "fast_pr_metrics",
    "hanley_mcneil_ci",
    "hanley_mcneil_score_ci",
    "newcombe_m5_ci",
    "pr_auc_davis_goadrich",
]
