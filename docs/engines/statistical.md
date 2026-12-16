# Engine 03 — Statistical Engine (`statistical`)

## Problem solved
Classical frequentist analysis of tabular data with honest reporting: every inferential output gives
the sample size, an effect size, a confidence interval and the assumption checks it relies on.

## Scientific & mathematical foundations
- **Descriptive statistics**: moments, quantiles, IQR, Tukey outliers, t-based CI for the mean,
  Shapiro–Wilk normality.
- **Linear regression (OLS)**: Householder QR, `b = R⁻¹Qᵀy`, standard errors from the rows of `R⁻¹` (never
  from `(XᵀX)⁻¹`, which squares the condition number); statsmodels supplies the diagnostics, robust (HC3) errors,
  logistic and GLM fits.
- **Nonlinear least squares**: `y = f(x; b)` from the safe expression parser, exact symbolic Jacobian (sympy),
  MINPACK Levenberg–Marquardt or trust-region reflective (scipy), standard errors `s·√diag((JᵀJ)⁻¹)` via the
  SVD of J, t-based Wald intervals.
- **Correlation**: Pearson, Spearman, Kendall with p-values; Fisher-z CIs (Bonett–Wright SE for
  Spearman, Fieller SE for Kendall); covariance of complete cases.
- **Hypothesis tests**: one-sample/two-sample (Student and Welch)/paired t, Mann–Whitney U,
  Wilcoxon signed-rank, χ² test of independence, two-sample and normality KS, Shapiro–Wilk,
  one-way ANOVA and Kruskal–Wallis. Effect sizes: Cohen's d / Hedges' g with approximate CI, d_z,
  rank-biserial, common-language effect size, Cramér's V, η², ω², ε².
  One-way ANOVA also returns the ANOVA table (df, sums of squares, mean squares, F), R² and residual SD;
  its sums of squares are taken after shifting the data by one observation, so constant leading digits do
  not cost accuracy.
- **Regression** (statsmodels): OLS, logistic (Logit) and GLM (Gaussian, binomial, Poisson,
  Gamma-log) with optional HC3 robust errors; diagnostics: Breusch–Pagan, Durbin–Watson,
  Jarque–Bera, VIF, condition number.
- **Survival**: Kaplan–Meier product-limit estimator `Ŝ(t) = Π(1 − dᵢ/nᵢ)`, Greenwood variance
  with log(−log) confidence bands, median survival and the k-group log-rank test.
- **Power analysis**: statsmodels t, F (ANOVA) and two-proportion z power solving for any one unknown.
- **Bootstrap**: scipy `bootstrap` (percentile, basic, BCa) for mean, median, sd, variance, trimmed
  mean, Pearson r and paired mean difference.
- **Multiple testing**: Bonferroni, Holm (FWER), Benjamini–Hochberg and Benjamini–Yekutieli (FDR).
- **Distribution fitting**: maximum likelihood (scipy), AIC/BIC/Akaike weights, KS goodness of fit.

## Algorithms
| id | backend | status |
|---|---|---|
| `descriptive` | numpy/scipy.stats | implemented |
| `missing_data` | numpy | implemented (descriptive; MCAR test planned) |
| `correlation` | scipy.stats | implemented |
| `hypothesis_test` | scipy.stats | implemented |
| `regression` | Householder QR (OLS) + statsmodels (diagnostics, logistic, GLM) | implemented (requires statsmodels) |
| `nonlinear_regression` | scipy least_squares + sympy Jacobian | implemented |
| `kaplan_meier` | numpy | implemented |
| `power_analysis` | statsmodels.stats.power | implemented (requires statsmodels) |
| `bootstrap_ci` | scipy.stats.bootstrap | implemented |
| `multiple_testing` | numpy | implemented |
| `distribution_fit` | scipy.stats | implemented |
| `effect_size` | numpy/scipy | implemented |

## Package integrations
numpy, scipy; statsmodels (optional extra `statistical`, declared via `requires`). lifelines and
pingouin are planned adapters.

## Inputs
Columns are dicts `name -> list` with `null` for missing values (`descriptive`, `missing_data`,
`correlation`); samples are lists (`x`, `y`, `groups`); regression takes `X` as a dict of predictor
columns and `y`. Kaplan–Meier takes `times`, 0/1 `events` and optional `groups` labels.

## Output interpretation
`hypothesis_test` returns `statistic`, `p_value`, `effect_size`, CIs, `assumptions_check` and a plain
interpretation that warns that a p-value is not the probability that H0 is true. Regression
coefficients carry CIs in `uncertainty` (kind `confidence_interval`). KM curves give `survival`,
`ci_lower`, `ci_upper` at each event time. Correlations are associations, never causal claims.

## Assumptions
Independence (unless paired), complete-case handling of missing values (MCAR), test-specific
distributional assumptions which are checked and reported (normality, equal variances, expected
counts ≥ 5), correctly specified regression models, non-informative censoring.

## Computational complexity
Mostly O(n log n); regression O(n p²); bootstrap O(B n); KM and log-rank O(n · #event times).

## Known limitations
No mixed-effects models, Cox regression, repeated-measures ANOVA, post-hoc tests, Little's MCAR test or
multiple imputation. KS p-values with estimated parameters are optimistic (no Lilliefors correction).

## Example use cases
- Compare treatment and control with Welch's t-test plus Hedges' g and a CI.
- Fit a Poisson GLM for counts and inspect deviance.
- Survival curves per arm with a log-rank test.

```json
{"engine_id": "statistical", "algorithm_id": "hypothesis_test",
 "inputs": {"x": [5.1, 4.9, 5.6, 5.8, 6.0], "y": [6.2, 6.8, 7.1, 6.5, 6.9]},
 "parameters": {"test": "welch", "alpha": 0.05}}
```

## Validation benchmark
OLS on `y = 1 + 2x₁ − 3x₂ + N(0, 0.5²)` (n = 500, seed 0) recovers each coefficient inside its 95% CI and
within 0.1; logistic and Poisson GLM recover slopes; Welch p-value equals scipy; KM without censoring
equals the empirical survival function; BH/Holm adjustments match hand-computed values; power for
d = 0.5, 80% → 64 per group (`tests/engines/test_statistical.py`).

**External:** descriptive statistics, one-way ANOVA, OLS and nonlinear least squares are scored against all 58
NIST StRD univariate, ANOVA, linear and nonlinear datasets (certified values, both starting points for nonlinear problems).
The results, including the weak cases, are in `docs/EXTERNAL_VALIDATION.md`; `tests/validation/` keeps
them from regressing.

## Implementation status
Implemented: all algorithms above. Planned: Cox PH (lifelines), mixed models, Little's MCAR test,
multiple imputation, repeated-measures ANOVA and post-hoc tests.
