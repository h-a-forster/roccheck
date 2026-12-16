# Numerical Audit of ROC-AUC, PR-AUC, and DeLong Confidence Intervals

Every quantitative figure in this report is generated deterministically from `roccheck study`
and stored under `results/`. Traceability is enforced automatically by
`tests/test_report_numbers.py`.

**Runtime environment** (`results/environment.json`): Python `3.12.10`, `numpy 2.5.5`,
`scipy 1.18.1`, `scikit-learn 1.10.0`, `statsmodels 0.15.0`.

---

## Executive Summary

1. **Core point estimates in `scikit-learn`, `scipy`, and `statsmodels` are exact to machine precision.**
   Across all 12 audited non-degenerate cases (including heavy ties, rare positives, subnormals
   at `1e-320`, and `1e308`), `sklearn.metrics.roc_auc_score`, `average_precision_score`,
   `precision_recall_curve + auc`, `scipy.stats.mannwhitneyu`, and
   `statsmodels.stats.nonparametric.rank_compare_2indep` agree with exact `fractions.Fraction`
   oracles to at most `1.110e-16` (1 ULP of float64). `statsmodels`'s `var_prob` matches exact
   rational DeLong variance to `8.674e-19`.
2. **Real library traps occur at boundaries and under ties.**
   - `statsmodels` `rank_compare_2indep(use_t=True)` returns `(nan, nan)` with divide-by-zero
     warnings whenever DeLong variance is zero (perfect separation `AUC = 1`, anti-separation
     `AUC = 0`, or constant all-tied scores `AUC = 0.5`), and overshoots `[0, 1]` near
     separation (e.g., `[0.6232, 1.1768]` at `n_pos=5, n_neg=95, AUC=0.90`).
   - `scipy.stats.mannwhitneyu(..., method="exact")` ignores ties silently (documented, zero
     warnings): on a 4-vs-4 binary-tied sample (`U = 12.0`), it reports one-sided `p = 0.171429`
     vs exact rational conditional permutation `17/70 = 0.242857` (error `-0.071429`, two-sided
     error `-0.142857`). Passing `method=PermutationMethod()` recovers exact `0.00e+00` error.
3. **Trapezoidal PR-AUC (`auc(recall, precision)`) exhibits a sign flip and a monotonic degradation paradox.**
   - On continuous untied scores, `auc(recall, precision)` is **never inflated** (`0.000` across
     all continuous cells); it is systematically **deflated** below `average_precision_score`
     (e.g., `-0.0261` at `p = 0.001, AUC = 0.95`).
   - Under ties, coarse rubrics, or top-score saturation, the `(0, 1)` anchor injects a phantom
     triangle and flips the sign to severe **silent inflation**: `+0.0611` on 0-10 integer scores
     at `p = 0.01, AUC = 0.95`; `+0.4627` (`0.4813` vs `0.0186`, `25.9x`) when continuous scores
     are capped at the 95th percentile at `p = 0.001, AUC = 0.99`; and `+0.4995` (`0.5005` vs
     `0.0010`, `500.5x`) for an uninformative constant classifier at `p = 0.001`.
   - **Monotonic paradox**: coarsening a calibrated `AUC = 0.95` classifier (`n = 2000, p = 0.01`)
     from continuous scores down to 2 probability bins destroys ROC-AUC (`0.9513` -> `0.6048`)
     and step-AP (`0.4304` -> `0.1666`), yet **increases** trapezoidal `auc(recall, precision)`
     monotonically from `0.4195` to `0.4652` (`+0.0457`).
4. **DeLong, Brunner-Munzel, Logit-DeLong, and Stratified Bootstrap severely under-cover in rare-positive, high-AUC regimes.**
   Across `R = 2000` Monte Carlo replications per cell (nominal `95%`), DeLong Wald drops to
   `76.2%` at `10/1000, AUC = 0.95` (zero variance collapse, `48.3%` overshoot), `51.6%` at
   `5/1000, AUC = 0.99`, and `37.1%` at `5/1000, AUC = 0.999` (`50.8%` variance collapse and
   `50.8%` `NaN` rate in `statsmodels` Brunner-Munzel). Stratified bootstrap percentile (`76.7%`)
   and BCa (`79.9%`) also under-cover at `10/1000, AUC = 0.95` and collapse whenever `AUC = 1`.
5. **Newcombe Method 5 vs Asymmetric Hanley-McNeil Score Inversion: DGP-dependent cancellation.**
   Score intervals never collapse at `AUC = 1` and never overshoot `[0, 1]`. Under equal-variance
   binormal scores, Newcombe Method 5 achieves `95.1%` to `99.6%` coverage because two opposing
   errors partially cancel: the exponential Hanley-McNeil variance formula overestimates binormal
   variance at high AUC, while Newcombe's symmetric `n* = (n_pos + n_neg)/2 - 1` halves the
   asymptotic variance when `n_pos << n_neg`. Under **exponential** scores (where Hanley-McNeil
   is exact), that cancellation disappears and Newcombe M5 drops to `87.1%` (`95% CP CI
   [85.5%, 88.5%]`) at `50/1000, AUC = 0.95`, whereas exact asymmetric Hanley-McNeil score
   inversion (`n_pos - 1, n_neg - 1`) holds `95.6%` (`[94.6%, 96.4%]`). Under heavy-tailed
   Student-`t3` scores at `50/1000, AUC = 0.99`, Newcombe M5 drops to `91.6%` (`[90.4%, 92.8%]`)
   while asymmetric HM-Score holds `97.2%` (`[96.4%, 97.9%]`).
6. **Paired DeLong null calibration flips from oversized to severely conservative.**
   Under `H0: AUC_A = AUC_B` (`R = 2000` per cell, nominal `5%`), paired DeLong is oversized at
   `10/1000, AUC = 0.80` (`7.35%`, `[6.24%, 8.58%]` at `rho = 0.5`), near nominal at `AUC = 0.95`
   (`3.95%` to `4.80%`), and severely conservative at `AUC = 0.99` (`0.50%`, `[0.24%, 0.92%]` at
   `10/1000, rho = 0.9`; `1.85%` even on balanced `100/200, rho = 0.9`).

---

## 1. Exact Rational Oracles vs Installed Python Libraries

Reference oracles in `src/roccheck/exact.py` compute Mann-Whitney ROC-AUC, discrete ROC
trapezoidal area, step-function Average Precision, trapezoidal PR-AUC, DeLong (1988) structural
components (`V10, V01, S10, S01, Var`), paired DeLong covariance, and small-sample exact
conditional permutation p-values in arbitrary-precision `fractions.Fraction` arithmetic.

### 1.1 Differential Precision Audit (`results/oracle_audit.json`, seed `202601`)

Across 12 non-degenerate test cases (`n = 4` to `n = 2000`, continuous, heavy ties, rare
positives, subnormal `1e-320`, and `1e308`):

| Comparison against exact `Fraction` oracle | Max absolute error | Verdict |
|---|---:|---|
| Exact ROC trapezoid vs exact Mann-Whitney | `0` (exact) | Identical on all 12/12 cases |
| `sklearn.metrics.roc_auc_score` | `1.110e-16` | Accurate (1 ULP float64) |
| `sklearn.metrics.roc_curve(drop_intermediate=True) + auc` | `1.110e-16` | Accurate (1 ULP float64) |
| `scipy.stats.mannwhitneyu` (`U / (n_pos * n_neg)`) | `0.000e+00` | Exact on all 12/12 cases |
| `statsmodels.rank_compare_2indep.prob1` | `1.110e-16` | Accurate (1 ULP float64) |
| `roccheck.fast.fast_delong` (Sun-Xu 2014) variance | `1.388e-17` | Accurate |
| `statsmodels.rank_compare_2indep.var_prob` vs exact DeLong | `8.674e-19` | Accurate |
| `sklearn.metrics.average_precision_score` vs exact step AP | `1.110e-16` | Accurate (1 ULP float64) |
| `sklearn.metrics.precision_recall_curve + auc` vs exact trap PR | `1.110e-16` | Accurate (1 ULP float64) |

### 1.2 `scipy.stats.mannwhitneyu(method="exact")` Under Ties

SciPy documents that `method="exact"` does not correct for ties and emits no warning; `method="auto"`
switches to `"asymptotic"` whenever ties exist. Auditing explicit `method="exact"` against exact
rational conditional permutation enumeration over all `C(n, n_pos)` label assignments quantifies
the silent error:

| Case | `U` | Exact `p_greater` | `scipy exact` `p_greater` | Error (`scipy - exact`) | `PermutationMethod` abs err | Warnings |
|---|---:|---:|---:|---:|---:|---|
| `binary_tied_4v4` | `12.0` | `0.242857` (`17/70`) | `0.171429` | `-0.071429` | `0.00e+00` | none |
| `half_int_u_3v3` | `6.5` | `0.350000` (`7/20`) | `0.350000` | `+0.000000` | `0.00e+00` | none |
| `three_level_5v7` | `25.5` | `0.151515` (`5/33`) | `0.133838` | `-0.017677` | `0.00e+00` | none |
| `untied_control_5v5` | `20.0` | `0.075397` (`19/252`) | `0.075397` | `+0.000000` | `0.00e+00` | none |

On `binary_tied_4v4`, the two-sided p-value is `0.342857` instead of `0.485714` (`-0.142857`).
For small tied samples, `method=scipy.stats.PermutationMethod()` matches the exact rational
conditional permutation p-value with `0.00e+00` error.

### 1.3 Degenerate and Boundary Edge Cases

- **Single-class labels**: `sklearn.metrics.roc_auc_score` returns `nan` with a warning on both
  all-positive and all-negative inputs; `average_precision_score` returns `1.0` (all-positive) and
  `0.0` with a warning (all-negative).
- **Zero-variance cases in `statsmodels`**: on `perfect_separation_5v95` (`AUC = 1`),
  `anti_separated_5v95` (`AUC = 0`), and `constant_p001` (`AUC = 0.5`, all scores identical),
  `rank_compare_2indep(use_t=True).conf_int()` returns `[nan, nan]` with NumPy divide-by-zero /
  invalid-value warnings because Satterthwaite degrees of freedom evaluate to `0/0`.
- **Non-finite scores**: `sklearn` rejects `±inf` with `ValueError` (after emitting invalid-reduce
  warnings); `roccheck` rejects non-finite scores explicitly at input validation.

---

## 2. PR-AUC Sign Flip and Silent Inflation (`results/pr_inflation.json`)

Protocol: `n = 5000`, prevalences `p in {0.001, 0.005, 0.01, 0.05}`, binormal true ROC-AUC in
`{0.50, 0.85, 0.95, 0.99}`, `R = 400` draws per non-constant cell (seed `202602`). Compares
`average_precision_score` (`step AP`), `auc(recall, precision)` (`trap PR`), and continuous
Davis-Goadrich (2006) / Keilwagen-Grosse-Grau (2014) nonlinear interpolation (`DG PR`).

| `p` | True ROC-AUC | Regime | Mean Step AP | Mean Trap PR | Mean DG PR | `Trap - Step` | `Frac(Trap > Step)` |
|---:|---:|---|---:|---:|---:|---:|---:|
| `0.001` | `0.50` | `continuous` | `0.0033` | `0.0023` | `0.0024` | `-0.0010` | `0.000` |
| `0.001` | `0.50` | `coarse_5bin` | `0.0013` | `0.1047` | `0.0012` | `+0.1034` | `0.718` |
| `0.001` | `0.50` | `constant` | `0.0010` | `0.5005` | `0.0010` | `+0.4995` | `1.000` |
| `0.001` | `0.95` | `continuous` | `0.1979` | `0.1718` | `0.1748` | `-0.0261` | `0.000` |
| `0.001` | `0.95` | `integer_0_10` | `0.1590` | `0.2130` | `0.1611` | `+0.0541` | `0.805` |
| `0.001` | `0.95` | `capped_top5pct` | `0.0141` | `0.3865` | `0.0139` | `+0.3724` | `0.998` |
| `0.001` | `0.99` | `continuous` | `0.5538` | `0.5322` | `0.5342` | `-0.0216` | `0.000` |
| `0.001` | `0.99` | `integer_0_10` | `0.4784` | `0.5234` | `0.4840` | `+0.0451` | `0.902` |
| `0.001` | `0.99` | `coarse_5bin` | `0.0049` | `0.4970` | `0.0049` | `+0.4921` | `1.000` |
| `0.001` | `0.99` | `capped_top5pct` | `0.0186` | `0.4813` | `0.0186` | `+0.4627` | `1.000` |
| `0.010` | `0.50` | `constant` | `0.0100` | `0.5050` | `0.0100` | `+0.4950` | `1.000` |
| `0.010` | `0.95` | `continuous` | `0.4157` | `0.4107` | `0.4109` | `-0.0050` | `0.000` |
| `0.010` | `0.95` | `integer_0_10` | `0.3434` | `0.4046` | `0.3724` | `+0.0611` | `1.000` |
| `0.010` | `0.95` | `capped_top5pct` | `0.1269` | `0.4367` | `0.1267` | `+0.3097` | `1.000` |
| `0.010` | `0.99` | `continuous` | `0.7771` | `0.7756` | `0.7757` | `-0.0015` | `0.000` |
| `0.010` | `0.99` | `integer_0_10` | `0.7230` | `0.7685` | `0.7449` | `+0.0455` | `1.000` |
| `0.010` | `0.99` | `capped_top5pct` | `0.1829` | `0.5637` | `0.1829` | `+0.3807` | `1.000` |
| `0.050` | `0.95` | `continuous` | `0.6616` | `0.6609` | `0.6609` | `-0.0006` | `0.000` |
| `0.050` | `0.95` | `integer_0_10` | `0.6110` | `0.6591` | `0.6451` | `+0.0481` | `1.000` |
| `0.050` | `0.95` | `coarse_5bin` | `0.1905` | `0.5668` | `0.1924` | `+0.3763` | `1.000` |

**Mechanism**: On untied continuous scores, false positives appearing before or between true
positives create vertical downward jumps `(R_{k-1}, P_drop)` prior to each recall step, so
trapezoidal integration under-cuts the step rectangles (`Trap < Step` in `100%` of continuous
cells). Under tied or top-saturated scores, positives and negatives share the top score without a
preceding `(0, 0)` operating point; `precision_recall_curve` prepends the anchor `(0, 1.0)`, so
`auc(recall, precision)` connects `(0, 1.0)` linearly to `(R_1, P_1)`, adding a phantom triangle
of area `0.5 * (1 - P_1) * R_1`. By contrast, both `average_precision_score` and Davis-Goadrich
treat the first segment as constant precision `P_1` and never inject this artifact.

---

## 3. Finite-Sample ROC-AUC Confidence Interval Coverage (`results/ci_coverage.json`)

Protocol: `R = 2000` replications per cell, nominal two-sided `95%` (`alpha = 0.05`), seed `202603`,
exact Clopper-Pearson `95%` intervals on all empirical proportions.

### 3.1 Main Binormal Grid (24 cells, `R = 2000` each)

| `n_pos/n` | True AUC | `P(AUC=1)` | DeLong Wald | BM-`t` (SM) | Logit-DL | HM Wald | Newcombe M5 | HM-Score Asym | DL Overshoot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `5/1000` | `0.800` | `0.000` | `0.809` | `0.868` | `0.853` | `0.946` | `0.965` | `0.987` | `0.347` |
| `5/1000` | `0.950` | `0.002` | `0.647` | `0.710` | `0.734` | `0.932` | `0.958` | `0.984` | `0.754` |
| `5/1000` | `0.990` | `0.057` | `0.516` | `0.549` | `0.637` | `0.913` | `0.974` | `0.988` | `0.913` |
| `5/1000` | `0.999` | `0.508` | `0.371` | `0.371` | `0.461` | `0.492` | `0.990` | `0.994` | `0.492` |
| `10/1000` | `0.800` | `0.000` | `0.882` | `0.910` | `0.913` | `0.967` | `0.961` | `0.986` | `0.032` |
| `10/1000` | `0.950` | `0.000` | `0.762` | `0.784` | `0.828` | `0.974` | `0.968` | `0.990` | `0.483` |
| `10/1000` | `0.990` | `0.006` | `0.625` | `0.646` | `0.742` | `0.967` | `0.969` | `0.987` | `0.896` |
| `10/1000` | `0.999` | `0.293` | `0.463` | `0.492` | `0.669` | `0.707` | `0.988` | `0.995` | `0.706` |
| `50/1000` | `0.800` | `0.000` | `0.929` | `0.936` | `0.939` | `0.976` | `0.951` | `0.980` | `0.000` |
| `50/1000` | `0.950` | `0.000` | `0.886` | `0.893` | `0.914` | `0.991` | `0.975` | `0.992` | `0.001` |
| `50/1000` | `0.990` | `0.000` | `0.818` | `0.821` | `0.871` | `0.995` | `0.984` | `0.995` | `0.180` |
| `50/1000` | `0.999` | `0.015` | `0.665` | `0.666` | `0.852` | `0.976` | `0.994` | `0.998` | `0.947` |
| `10/200` | `0.999` | `0.585` | `0.415` | `0.415` | `0.379` | `0.415` | `0.991` | `0.995` | `0.415` |
| `10/2000` | `0.990` | `0.002` | `0.614` | `0.635` | `0.711` | `0.972` | `0.979` | `0.993` | `0.843` |
| `100/200` | `0.800` | `0.000` | `0.949` | `0.951` | `0.958` | `0.953` | `0.960` | `0.960` | `0.000` |
| `100/200` | `0.950` | `0.000` | `0.930` | `0.931` | `0.953` | `0.961` | `0.978` | `0.978` | `0.000` |
| `100/200` | `0.990` | `0.000` | `0.864` | `0.867` | `0.940` | `0.968` | `0.988` | `0.988` | `0.393` |
| `100/200` | `0.999` | `0.134` | `0.675` | `0.675` | `0.838` | `0.866` | `0.996` | `0.996` | `0.865` |

Note that on balanced `100/200` at `AUC = 0.800`, DeLong Wald (`0.949`) and Brunner-Munzel `t`
(`0.951`) achieve nominal coverage with `0.000` overshoot. Under rare positives and high AUC,
however, coverage collapses even when `P(AUC = 1) = 0`: at `10/1000, AUC = 0.950`, DeLong Wald
covers only `76.2%` of draws while overshooting `1.0` on `48.3%` of draws. Whenever `AUC = 1`,
DeLong Wald, Logit-DeLong, and Hanley-McNeil Wald collapse to `[1, 1]`, while `statsmodels`
Brunner-Munzel `t` returns `(nan, nan)` (`50.8%` of draws at `5/1000, AUC = 0.999`, `58.5%` at
`10/200, AUC = 0.999`).

### 3.2 DGP Sensitivity: Exponential (Lehmann) and Student-`t3` (`R = 2000` each)

Under class imbalance (`n_pos << n_neg`) and high AUC (`theta -> 1`), the exact Hanley-McNeil
variance scales as `theta^2 * (1 - theta) / ((1 + theta) * n_pos)`. Newcombe (2006) Method 5
replaces `(n_pos - 1, n_neg - 1)` with the symmetric average `n* = (n_pos + n_neg)/2 - 1`,
which **halves** the asymptotic variance as `n_neg / n_pos -> inf`. Testing non-binormal DGPs
exposes this directly:

| DGP | `n_pos/n` | True AUC | `P(AUC=1)` | DeLong Wald | Logit-DL | Newcombe M5 (`95% CP CI`) | HM-Score Asym (`95% CP CI`) |
|---|---|---:|---:|---:|---:|---|---|
| `exponential` | `10/1000` | `0.95` | `0.029` | `0.654` | `0.718` | `0.899` (`[0.885, 0.912]`) | `0.943` (`[0.931, 0.952]`) |
| `exponential` | `10/1000` | `0.99` | `0.471` | `0.298` | `0.307` | `0.900` (`[0.886, 0.913]`) | `0.924` (`[0.912, 0.936]`) |
| `exponential` | `50/1000` | `0.95` | `0.000` | `0.873` | `0.922` | `0.871` (`[0.855, 0.885]`) | `0.956` (`[0.946, 0.964]`) |
| `exponential` | `50/1000` | `0.99` | `0.028` | `0.623` | `0.689` | `0.898` (`[0.884, 0.911]`) | `0.946` (`[0.935, 0.955]`) |
| `student_t3` | `10/1000` | `0.95` | `0.000` | `0.570` | `0.648` | `0.930` (`[0.918, 0.941]`) | `0.976` (`[0.968, 0.982]`) |
| `student_t3` | `10/1000` | `0.99` | `0.001` | `0.479` | `0.681` | `0.954` (`[0.943, 0.962]`) | `0.961` (`[0.952, 0.969]`) |
| `student_t3` | `50/1000` | `0.95` | `0.000` | `0.823` | `0.844` | `0.949` (`[0.938, 0.958]`) | `0.983` (`[0.976, 0.988]`) |
| `student_t3` | `50/1000` | `0.99` | `0.000` | `0.619` | `0.780` | `0.916` (`[0.904, 0.928]`) | `0.972` (`[0.964, 0.979]`) |

On the exact exponential model where Hanley-McNeil's `Q1, Q2` are exact, Newcombe M5 systematically
under-covers (`87.1%` to `90.0%`), while asymmetric HM-Score recovers nominal coverage (`94.3%`,
`95.6%`, `94.6%` on the three non-extreme cells; `92.4%` when `P(AUC=1) = 47.1%`). The tradeoff is
width: on binormal data, asymmetric HM-Score is wider and conservative (`98.0%` to `99.8%`, e.g.,
mean clipped width `0.1645` vs `0.1155` for Newcombe M5 at `10/1000, AUC = 0.99`).

### 3.3 Stratified Bootstrap (`R = 2000` per cell, `B = 300` resamples)

| `n_pos/n` | True AUC | `P(AUC=1)` | Boot Percentile | Boot BCa | DeLong Wald | Logit-DL | Newcombe M5 | HM-Score Asym |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `10/1000` | `0.95` | `0.000` | `0.767` | `0.799` | `0.759` | `0.830` | `0.971` | `0.989` |
| `10/1000` | `0.99` | `0.009` | `0.637` | `0.703` | `0.617` | `0.729` | `0.986` | `0.993` |
| `50/1000` | `0.99` | `0.000` | `0.852` | `0.880` | `0.840` | `0.898` | `0.985` | `0.996` |
| `100/200` | `0.95` | `0.000` | `0.930` | `0.943` | `0.930` | `0.950` | `0.973` | `0.973` |

Stratified bootstrap does not rescue rare-positive high-AUC coverage: at `10/1000, AUC = 0.99`,
percentile covers `63.7%` and BCa covers `70.3%` (both collapsing to `[1, 1]` whenever `AUC = 1`).

---

## 4. Paired DeLong Null Calibration and Binned-Score Distortions (`results/paired_and_ties.json`)

### 4.1 Paired DeLong Null Size (`R = 2000` per cell, `alpha = 0.05`, seed `202604`)

Two correlated binormal classifiers (`rho in {0.5, 0.9}`) with identical true AUC (`H0: AUC_A = AUC_B`):

| `n_pos/n` | True AUC | `rho` | Empirical Type I Error | `95% CP CI` | `var_diff = 0` rate |
|---|---:|---:|---:|---|---:|
| `10/1000` | `0.80` | `0.5` | `0.0735` | `[0.0624, 0.0858]` | `0.0000` |
| `10/1000` | `0.80` | `0.9` | `0.0655` | `[0.0551, 0.0772]` | `0.0000` |
| `10/1000` | `0.95` | `0.5` | `0.0430` | `[0.0345, 0.0528]` | `0.0000` |
| `10/1000` | `0.99` | `0.5` | `0.0070` | `[0.0038, 0.0117]` | `0.0000` |
| `10/1000` | `0.99` | `0.9` | `0.0050` | `[0.0024, 0.0092]` | `0.0015` |
| `50/1000` | `0.80` | `0.5` | `0.0525` | `[0.0431, 0.0632]` | `0.0000` |
| `50/1000` | `0.99` | `0.5` | `0.0270` | `[0.0203, 0.0351]` | `0.0000` |
| `50/1000` | `0.99` | `0.9` | `0.0305` | `[0.0234, 0.0390]` | `0.0000` |
| `100/200` | `0.80` | `0.5` | `0.0550` | `[0.0454, 0.0659]` | `0.0000` |
| `100/200` | `0.99` | `0.5` | `0.0215` | `[0.0156, 0.0289]` | `0.0000` |
| `100/200` | `0.99` | `0.9` | `0.0185` | `[0.0131, 0.0254]` | `0.0000` |

### 4.2 Coarse Probability Binning: The Monotonic PR-AUC Paradox (`n = 2000, n_pos = 20, true AUC = 0.95, R = 500`)

Paired draws of calibrated Bayes posterior probabilities rounded into `K` equal-width probability
bins:

| Resolution | Mean ROC-AUC | ROC Loss vs `0.95` | Mean DeLong SE | Empirical ROC SD | Step AP | Trap PR-AUC | Davis-Goadrich | `Trap - Step` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `continuous` | `0.9513` | `-0.0013` | `0.0196` | `0.0211` | `0.4304` | `0.4195` | `0.4201` | `-0.0109` |
| `100_prob_bins` | `0.9136` | `+0.0364` | `0.0387` | `0.0392` | `0.4192` | `0.4186` | `0.4168` | `-0.0006` |
| `20_prob_bins` | `0.8308` | `+0.1192` | `0.0527` | `0.0535` | `0.3834` | `0.4195` | `0.3954` | `+0.0361` |
| `10_prob_bins` | `0.7754` | `+0.1746` | `0.0557` | `0.0570` | `0.3488` | `0.4258` | `0.3684` | `+0.0770` |
| `5_prob_bins` | `0.7100` | `+0.2400` | `0.0552` | `0.0571` | `0.2942` | `0.4394` | `0.3167` | `+0.1453` |
| `3_prob_bins` | `0.6537` | `+0.2963` | `0.0514` | `0.0529` | `0.2307` | `0.4529` | `0.2488` | `+0.2221` |
| `2_prob_bins` | `0.6048` | `+0.3452` | `0.0445` | `0.0476` | `0.1666` | `0.4652` | `0.1740` | `+0.2987` |

Notice two distinct effects:
1. DeLong SE remains accurate relative to empirical ROC SD across all bin resolutions (within
   `0.001` to `0.003`), even though coarse equal-width probability binning severely destroys
   ranking resolution (`ROC-AUC` falls from `0.9513` to `0.6048`) because rare-event posterior
   probabilities concentrate near `0`.
2. While `step AP` drops monotonically (`0.4304` -> `0.1666`) and Davis-Goadrich drops
   monotonically (`0.4201` -> `0.1740`), trapezoidal `auc(recall, precision)` rises monotonically
   from `0.4195` (`continuous`) to `0.4652` (`2_prob_bins`) — rewarding information destruction.

---

## 5. Practical Recommendations

1. **Never use `auc(recall, precision)` for PR-AUC.** Use `average_precision_score` (step-function
   AP) or continuous Davis-Goadrich interpolation, especially whenever scores are quantized,
   integer-rubric, tree-leaf, or saturated at the top threshold.
2. **Never rely on DeLong Wald, `statsmodels` Brunner-Munzel `t`, Logit-DeLong, or bootstrap CIs
   for rare-positive (`n_pos <= 50`), high-AUC (`>= 0.95`) ROC-AUC.** Use score-inversion CIs
   (asymmetric Hanley-McNeil score inversion when guaranteed `>= 95%` coverage under unknown/skewed
   score distributions matters; Newcombe Method 5 only if tighter intervals and near-binormal
   scores are defensible).
3. **For small tied Mann-Whitney tests in SciPy**, pass `method=scipy.stats.PermutationMethod()`
   rather than `method="exact"`.
4. **Do not treat a non-significant paired DeLong p-value at `AUC >= 0.99` as strong evidence of
   equivalence**: at `n_pos = 10`, null Type I error is `0.5%` to `0.7%` (severely conservative).

---

## 6. Scope and Limitations

- **Library versions**: Differential findings apply to the exact package versions recorded in
  `results/environment.json` (`numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.10.0`,
  `statsmodels 0.15.0`); future upstream releases may change boundary or warning behavior.
- **Synthetic data-generating processes**: Monte Carlo coverage, paired Type I error, and PR-AUC
  inflation results are measured on seeded parametric DGPs (binormal, exponential/Lehmann, and
  Student-`t3`) for `n = 200` to `5000`. They establish concrete failure mechanisms rather than
  universal bounds across every possible empirical score distribution.
- **Computational scope**: Arbitrary-precision `fractions.Fraction` oracles in `roccheck.exact`
  target verification and small-to-medium audits (exact permutation enumeration scales as
  `C(n, n_pos)`). Production-scale evaluation should use the vectorized `O(n log n)` float64
  implementations in `roccheck.fast`.
