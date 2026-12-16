# AGENTS.md

Guide for agents and maintainers working on `roccheck`.

## Verify

```bash
uv sync --no-build --group dev
uv run roccheck verify
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
```

To regenerate `results/` from scratch (deterministic seeds, ~4.6 minutes):

```bash
uv run roccheck study --out-dir results
uv run roccheck report
uv run pytest tests/test_report_numbers.py
```

## Architecture Map

| Path | Role |
|---|---|
| `src/roccheck/_validation.py` | Strict binary label and exact/float64 score validation |
| `src/roccheck/exact.py` | Arbitrary-precision `fractions.Fraction` oracles: Mann-Whitney ROC-AUC, ROC trapezoid, step AP, trapezoidal PR-AUC, DeLong (1988) structural components/variance, paired DeLong covariance, exact conditional permutation test; plus continuous Davis-Goadrich PR-AUC |
| `src/roccheck/fast.py` | Vectorized `O(n log n)` float64 implementations (Sun & Xu 2014 midrank DeLong, cancellation-safe paired DeLong, vectorized PR-AUC) |
| `src/roccheck/intervals.py` | ROC-AUC CIs (DeLong Wald, Brunner-Munzel Satterthwaite `t`, Logit-DeLong, Hanley-McNeil Wald, Newcombe Method 5, Asymmetric Hanley-McNeil score inversion, exact order-statistic stratified bootstrap percentile & BCa) and Clopper-Pearson binomial CIs |
| `src/roccheck/audit.py` | Differential audits against `scikit-learn`, `scipy`, and `statsmodels`, including degenerate and extreme-float edge cases |
| `src/roccheck/studies.py` | Deterministic empirical studies (`oracle_audit`, `pr_inflation`, `ci_coverage`, `paired_and_ties`) |
| `src/roccheck/report.py` | JSON serialization and summary table rendering from `results/` |
| `src/roccheck/cli.py` | `roccheck verify`, `roccheck study`, `roccheck report` |
| `tests/test_report_numbers.py` | Automated traceability test checking every table and number in `REPORT.md` against `results/*.json` |

## Invariants

- Every oracle in `exact.py` (except continuous Davis-Goadrich, which involves `math.log`) returns
  exact `fractions.Fraction` values with zero floating-point rounding.
- `exact.py` `O(n log n)` tie-grouped DeLong is cross-checked against an independent `O(n_pos * n_neg)`
  brute-force reference in `tests/test_exact.py`.
- `fast.py` paired DeLong computes `var_diff` from placement differences `(v10_a - v10_b)` and
  `(v01_a - v01_b)` directly so `var_diff >= 0` even when models are identical.
- `intervals.py` `delong_brunner_munzel_ci` matches `statsmodels.stats.nonparametric.rank_compare_2indep(use_t=True).conf_int()`
  to `< 1e-12`, including `(nan, nan)` when DeLong variance is zero.
- `results/*.json` are generated strictly by `roccheck study`; never edit result files by hand.
- Every number reported in `REPORT.md` must come from `results/*.json` and pass
  `tests/test_report_numbers.py`.
- Prebuilt wheels only (`uv sync --no-build`); never compile packages from source.

## Traps

- `precision_recall_curve` in `scikit-learn` prepends `(recall=0, precision=1)` and drops thresholds
  strictly below the first point reaching `recall=1`. `exact_pr_curve` matches this convention
  exactly so `exact_pr_auc_trapezoid` is an exact oracle for `auc(recall, precision)`.
- Never call `scipy.stats.norm.ppf` or `scipy.stats.t.ppf` inside Monte Carlo loops; use
  `scipy.special.ndtri`, `ndtr`, `stdtrit`, and `betaincinv` (orders of magnitude faster).
- Keep all committed files free of personal paths, machine names, and AI attribution.
