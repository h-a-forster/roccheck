"""Input validation helpers for exact and fast ROC/PR/DeLong computations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import SupportsFloat

import numpy as np
from numpy.typing import ArrayLike, NDArray

ExactScalar = int | float | Fraction


def validate_exact_inputs(
    y_true: Sequence[int | bool] | NDArray[np.generic],
    y_score: Sequence[ExactScalar] | NDArray[np.generic],
    *,
    require_both_classes: bool = True,
) -> tuple[list[int], list[Fraction]]:
    """Validate binary labels and scores for exact rational computation.

    Converts each score to its exact :class:`fractions.Fraction` representation
    (preserving exact IEEE-754 float64 ordering and ties).
    """
    y_list = list(y_true)
    s_list = list(y_score)
    if len(y_list) != len(s_list):
        raise ValueError(
            f"y_true and y_score must have the same length, got {len(y_list)} and {len(s_list)}"
        )
    if len(y_list) == 0:
        raise ValueError("y_true and y_score must be non-empty")

    labels: list[int] = []
    for raw in y_list:
        if isinstance(raw, (bool, np.bool_)):
            labels.append(int(raw))
        elif isinstance(raw, (int, np.integer)):
            val = int(raw)
            if val not in (0, 1):
                raise ValueError(f"y_true must contain only 0 and 1, got {val}")
            labels.append(val)
        elif isinstance(raw, (float, np.floating)):
            fval = float(raw)
            if fval not in (0.0, 1.0):
                raise ValueError(f"y_true must contain only 0 and 1, got {fval}")
            labels.append(int(fval))
        else:
            raise ValueError(f"Unsupported label type: {type(raw).__name__}")

    scores: list[Fraction] = []
    for raw_s in s_list:
        if isinstance(raw_s, bool):
            raise ValueError("y_score cannot contain boolean values")
        if isinstance(raw_s, Fraction):
            scores.append(raw_s)
        elif isinstance(raw_s, (int, np.integer)):
            scores.append(Fraction(int(raw_s)))
        elif isinstance(raw_s, (float, np.floating)):
            fs = float(raw_s)
            if not math.isfinite(fs):
                raise ValueError(f"y_score must be finite, got {fs}")
            scores.append(Fraction(fs))
        else:
            raise ValueError(f"Unsupported score type: {type(raw_s).__name__}")

    if require_both_classes:
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        if n_pos == 0 or n_neg == 0:
            raise ValueError(
                f"Both positive and negative classes are required, got n_pos={n_pos}, n_neg={n_neg}"
            )

    return labels, scores


def validate_array_inputs(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    require_both_classes: bool = True,
) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
    """Validate binary labels and float64 scores for vectorized routines."""
    y_arr = np.asarray(y_true)
    s_arr = np.asarray(y_score)
    if y_arr.ndim != 1 or s_arr.ndim != 1:
        raise ValueError(
            f"y_true and y_score must be 1D, got shapes {y_arr.shape} and {s_arr.shape}"
        )
    if y_arr.shape[0] != s_arr.shape[0]:
        raise ValueError(
            "y_true and y_score must have the same length, "
            f"got {y_arr.shape[0]} and {s_arr.shape[0]}"
        )
    if y_arr.shape[0] == 0:
        raise ValueError("y_true and y_score must be non-empty")

    if y_arr.dtype == np.bool_:
        y_int = y_arr.astype(np.int8)
    else:
        y_float = y_arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(y_float)):
            raise ValueError("y_true contains non-finite values")
        if not np.all((y_float == 0.0) | (y_float == 1.0)):
            raise ValueError("y_true must contain only 0 and 1")
        y_int = y_float.astype(np.int8)

    if s_arr.dtype == np.bool_:
        raise ValueError("y_score cannot be boolean")
    s_float = s_arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(s_float)):
        raise ValueError("y_score contains non-finite values")

    if require_both_classes:
        n_pos = int(np.sum(y_int == 1))
        n_neg = int(y_int.shape[0] - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise ValueError(
                f"Both positive and negative classes are required, got n_pos={n_pos}, n_neg={n_neg}"
            )

    return y_int, s_float


def validate_alpha(alpha: SupportsFloat) -> float:
    """Validate two-sided significance level alpha in (0, 1)."""
    a = float(alpha)
    if not (0.0 < a < 1.0) or not math.isfinite(a):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {a}")
    return a
