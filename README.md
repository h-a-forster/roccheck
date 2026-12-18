# roccheck

**In plain English:** ROC-AUC and Precision-Recall AUC are the default scorecards for binary classifiers—from medical screening and fraud detection to credit risk—and DeLong confidence intervals are how teams decide whether one model truly beats another. While standard Python libraries compute the headline AUC scores cleanly, subtle traps hide in tied scores, rare-positive datasets (like 1% or 0.1% fraud), and confidence-interval formulas: a careless PR-AUC implementation can make a *worse* model look *better*, and standard uncertainty intervals can miss the true score far more often than advertised.

`roccheck` builds exact arbitrary-precision rational (`fractions.Fraction`) oracles for ROC-AUC, PR-AUC, and DeLong variance, then audits `scikit-learn`, `scipy`, and `statsmodels` across normal, tied, and rare-positive regimes:
- **Point scores are exact, but boundary APIs have real traps:** `roc_auc_score`, `average_precision_score`, `mannwhitneyu`, and `rank_compare_2indep` match exact rational oracles to `<= 1.11e-16`. However, `statsmodels` returns `[nan, nan]` when variance is zero and overshoots `[0, 1]` near separation, while `scipy.stats.mannwhitneyu(..., method="exact")` silently ignores ties (returning `0.171429` instead of exact `0.242857` on a 4-vs-4 tied sample).
- **Trapezoidal PR-AUC can reward model degradation:** Under tied or coarse scores, `auc(recall, precision)` silently inflates scores (up to `+0.4627` / `25.9×` on top-5% capped scores at `p = 0.001`)—coarsening a calibrated model down to 2 bins destroys ROC-AUC (`0.9513 -> 0.6048`) yet *increases* trapezoidal PR-AUC (`0.4195 -> 0.4652`).
- **Confidence intervals break down on rare positives:** In rare-positive high-AUC regimes (`5/1000, AUC = 0.999`), nominal 95% DeLong Wald coverage collapses to **37.1%** (with 50.8% variance collapse), whereas asymmetric Hanley-McNeil score inversion never collapses or overshoots `[0, 1]` and holds **95.6%** coverage where symmetric Newcombe Method 5 drops to **87.1%**.

<details>
<summary>Key terms (plain English)</summary>

- **ROC-AUC:** The probability that a classifier ranks a randomly chosen positive example higher than a randomly chosen negative example (0.5 is random guessing; 1.0 is perfect separation).
- **PR-AUC & Average Precision:** Area under the Precision-Recall curve, preferred when positives are rare; step-function Average Precision (`average_precision_score`) handles tied scores cleanly, whereas trapezoidal `auc(recall, precision)` linearly interpolates across ties and can inflate scores.
- **DeLong variance & confidence interval:** A widely used nonparametric method for estimating the uncertainty of a single ROC-AUC or testing the difference between two classifiers' AUCs on the same dataset.
- **Rare-positive / class-imbalanced regime:** Settings where positive cases make up only a tiny fraction of the data (e.g., 0.1%–1%), causing normal-approximation intervals to under-cover or collapse.
- **Score inversion interval (Newcombe / Hanley-McNeil):** A confidence-interval construction that solves for the range of true AUC values consistent with the observed score, guaranteeing bounds stay strictly inside `[0, 1]` without collapsing at `AUC = 1`.
- **Exact rational oracle (`fractions.Fraction`):** Computing metrics with exact integer fractions instead of floating-point decimals so there is zero rounding error in the ground-truth reference.

</details>

---

## Technical Overview

Exact rational (`fractions.Fraction`) reference oracles and finite-sample numerical audits for
ROC-AUC, PR-AUC, and DeLong confidence intervals across `scikit-learn`, `scipy`, and `statsmodels`.

Numbers reported by ML evaluation pipelines and statistical software are rarely checked against an
exact or independent reference. `roccheck` builds the exact rational reference, cross-checks
installed Python libraries to machine precision, measures finite-sample distortion with exact
Clopper-Pearson intervals, and reports accurate library behavior just as plainly as failure modes.

## Key Verified Findings

Full tables, seeds, package versions, and Clopper-Pearson intervals are in [`REPORT.md`](REPORT.md),
backed by committed deterministic artifacts in `results/` and enforced by
`tests/test_report_numbers.py`.

1. **Point estimates in `scikit-learn`, `scipy`, and `statsmodels` are accurate to `<= 1.11e-16`.**
   Across 12 audited cases (including ties, rare positives, subnormals `1e-320`, and `1e308`),
   `roc_auc_score`, `average_precision_score`, `precision_recall_curve + auc`, `mannwhitneyu`, and
   `rank_compare_2indep` (`prob1` and `var_prob`) match exact rational oracles to 1 ULP of float64.
2. **Real boundary and tie traps in `statsmodels` and `scipy`.**
   - `statsmodels` `rank_compare_2indep(use_t=True)` returns `[nan, nan]` with divide-by-zero
     warnings whenever DeLong variance is zero (`AUC = 1`, `AUC = 0`, or all-tied `AUC = 0.5`),
     and overshoots `[0, 1]` near separation (`[0.6232, 1.1768]` at `n_pos=5, n_neg=95, AUC=0.90`).
   - `scipy.stats.mannwhitneyu(..., method="exact")` ignores ties silently (zero warnings): on a
     4-vs-4 binary-tied sample (`U = 12.0`), it returns `p_greater = 0.171429` vs exact rational
     conditional permutation `17/70 = 0.242857` (error `-0.071429`). Using
     `method=scipy.stats.PermutationMethod()` recovers `0.00e+00` error.
3. **Trapezoidal PR-AUC (`auc(recall, precision)`) flips sign under ties and rewards model degradation.**
   - On untied continuous scores, `auc(recall, precision)` is systematically **deflated** below
     `average_precision_score` (`0.000` inflation rate across all continuous cells).
   - Under ties, coarse rubrics, or top-score saturation, the `(0, 1)` anchor flips the sign to
     severe **silent inflation**: `+0.0611` for 0-10 integer scores (`p = 0.01, AUC = 0.95`),
     `+0.4627` (`25.9x`) for top-5% capped scores (`p = 0.001, AUC = 0.99`), and `+0.4995`
     (`500.5x`) for a constant uninformative classifier at `p = 0.001`.
   - **Monotonic paradox** (`n = 2000, p = 0.01`, true `AUC = 0.95`): coarsening calibrated
     probabilities down to 2 bins destroys ROC-AUC (`0.9513 -> 0.6048`) and step-AP
     (`0.4304 -> 0.1666`), yet **increases** trapezoidal `auc(recall, precision)` from `0.4195`
     to `0.4652` (`+0.0457`).
4. **DeLong, Brunner-Munzel, Logit-DeLong, and Stratified Bootstrap fail in rare-positive high-AUC regimes.**
   Across `R = 2000` replications per cell (nominal `95%`), DeLong Wald coverage drops to `76.2%`
   at `10/1000, AUC = 0.95` (`0%` collapse, `48.3%` overshoot), `51.6%` at `5/1000, AUC = 0.99`,
   and `37.1%` at `5/1000, AUC = 0.999` (`50.8%` variance collapse and `50.8%` `NaN` in
   `statsmodels`). Stratified bootstrap percentile (`63.7%`) and BCa (`70.3%`) also under-cover
   at `10/1000, AUC = 0.99` and collapse whenever `AUC = 1`.
5. **Newcombe Method 5 vs Asymmetric Hanley-McNeil Score Inversion.**
   Score intervals never collapse and never overshoot `[0, 1]`. Under class imbalance (`n_pos << n_neg`),
   Newcombe Method 5's symmetric `n* = (n_pos + n_neg)/2 - 1` halves the asymptotic variance: on
   exponential scores (`50/1000, AUC = 0.95`) where Hanley-McNeil is exact, Newcombe M5 drops to
   `87.1%` (`[85.5%, 88.5%]`), whereas asymmetric Hanley-McNeil score inversion (`n_pos - 1, n_neg - 1`)
   holds `95.6%` (`[94.6%, 96.4%]`).
6. **Paired DeLong null calibration is bi-directionally distorted.**
   At nominal `5%` (`R = 2000`), Type I error is oversized at `10/1000, AUC = 0.80` (`7.35%`) and
   severely conservative at `AUC = 0.99` (`0.50%` at `10/1000, rho = 0.9`; `1.85%` even on balanced
   `100/200, rho = 0.9`).

## Quick Start

```bash
uv sync --no-build --group dev
uv run roccheck verify
uv run roccheck report
uv run pytest
```

Re-run all four deterministic studies from scratch (~4.6 minutes):

```bash
uv run roccheck study --out-dir results
```

Quick smoke-test profile (~28 seconds):

```bash
uv run roccheck study --quick --out-dir tmp/quick_study
```

## Library Usage

```python
from roccheck import (
    exact_average_precision,
    exact_delong,
    exact_pr_auc_trapezoid,
    exact_roc_auc,
    hanley_mcneil_score_ci,
    newcombe_m5_ci,
)

y_true = [0, 0, 1, 1, 0]
y_score = [10, 10, 10, 5, 1]

print(exact_roc_auc(y_true, y_score))           # Fraction(1, 2)
print(exact_average_precision(y_true, y_score)) # Fraction(5, 12)
print(exact_pr_auc_trapezoid(y_true, y_score))  # Fraction(13, 24)
print(exact_delong(y_true, y_score).variance)   # Fraction(13, 144)
print(hanley_mcneil_score_ci(y_true, y_score))
```

## Scope & Limitations

- **Audited library versions**: Differential checks and empirical artifacts in `results/` reflect
  the exact versions recorded in [`results/environment.json`](results/environment.json)
  (Python `3.12.10`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `statsmodels 0.15.0`).
- **Synthetic DGPs**: Coverage, calibration, and PR-AUC inflation studies use seeded parametric
  data-generating processes (binormal, exponential/Lehmann, and Student-`t3`) with `n = 200` to
  `5000`; real-world score distributions may exhibit additional tie or calibration structure.
- **Exact vs. fast implementations**: `fractions.Fraction` oracles in `roccheck.exact` are meant
  for verification and small-to-medium sample auditing; for large production datasets, use the
  vectorized `O(n log n)` float64 routines in `roccheck.fast`.

## License

[MIT](LICENSE)
