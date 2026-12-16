# External validation

Generated 2026-12-16T18:34:08+00:00 by `validation/run_external_validation.py` on Linux-6.18.44-fc-v2641-x86_64-with-glibc2.39 / Python 3.12.3 (numpy 2.5.5, scipy 1.18.1, statsmodels 0.15.0).

Reference data: the NIST Statistical Reference Datasets (StRD), https://www.itl.nist.gov/div898/strd/ (public domain). The files are stored unmodified in `validation/reference_data/nist_strd/` and checked against the SHA-256 hashes in its `MANIFEST.json` before every run. Certified values, data and (for nonlinear problems) the model formula are read from those files.

Scores are log relative errors (LRE, McCullough 1998, *The American Statistician* 52:358): the number of correct significant digits, `-log10(|estimate - certified| / |certified|)`, capped at the precision NIST certifies (15 digits for linear and univariate, 11 for nonlinear). Each cell is the minimum over the parameters of that dataset. Roughly: 4 or more digits is usable, 6 or more is good for double precision.

## Univariate summary statistics (`statistical.descriptive`)

| dataset | difficulty | mean | standard deviation |
|---|---|---|---|
| Lew | lower | 15.0 | 15.0 |
| Lottery | lower | 15.0 | 15.0 |
| Mavro | lower | 15.0 | 13.1 |
| Michelso | unknown | 15.0 | 13.8 |
| NumAcc1 | lower | 15.0 | 15.0 |
| NumAcc2 | average | 15.0 | 15.0 |
| NumAcc3 | average | 15.0 | 9.5 |
| NumAcc4 | higher | 15.0 | 8.3 |
| PiDigits | lower | 15.0 | 15.0 |

The certified lag-1 autocorrelation is not scored: `descriptive` does not report it.

## Linear least squares (`statistical.regression`, OLS)

| dataset | difficulty | estimates | standard errors | residual SD | R² |
|---|---|---|---|---|---|
| Filip | higher | 8.1 | 7.8 | 8.7 | 10.9 |
| Longley | higher | 10.9 | 12.7 | 14.4 | 15.0 |
| NoInt1 | average | 14.8 | 15.0 | 15.0 | 15.0 |
| NoInt2 | average | 15.0 | 14.9 | 15.0 | 15.0 |
| Norris | lower | 12.0 | 13.7 | 13.8 | 15.0 |
| Pontius | lower | 12.4 | 12.9 | 13.0 | 15.0 |
| Wampler1 | higher | 10.2 | 9.8 | 9.8 | 15.0 |
| Wampler2 | higher | 13.2 | 14.5 | 14.5 | 15.0 |
| Wampler3 | higher | 9.4 | 13.5 | 15.0 | 15.0 |
| Wampler4 | higher | 7.6 | 13.4 | 14.9 | 15.0 |
| Wampler5 | higher | 5.6 | 13.4 | 14.8 | 13.5 |

## Nonlinear least squares (`statistical.nonlinear_regression`)

Both NIST starting points are run; a fit from start 1 (far from the solution) can stop in a different local minimum, which shows as a low score.

| dataset | difficulty | start | estimates | standard errors | residual SS | status |
|---|---|---|---|---|---|---|
| Bennett5 | higher | 1 | 11.0 | 10.4 | 11.0 | converged |
| Bennett5 | higher | 2 | 11.0 | 10.5 | 11.0 | converged |
| BoxBOD | higher | 1 | 0.0 | 0.0 | 0.0 | converged |
| BoxBOD | higher | 2 | 9.2 | 9.1 | 10.4 | converged |
| Chwirut1 | lower | 1 | 9.7 | 10.0 | 11.0 | converged |
| Chwirut1 | lower | 2 | 10.0 | 10.3 | 11.0 | converged |
| Chwirut2 | lower | 1 | 8.9 | 9.3 | 11.0 | converged |
| Chwirut2 | lower | 2 | 10.8 | 11.0 | 11.0 | converged |
| DanWood | lower | 1 | 11.0 | 11.0 | 11.0 | converged |
| DanWood | lower | 2 | 8.7 | 8.8 | 11.0 | converged |
| ENSO | average | 1 | 6.6 | 7.8 | 11.0 | converged |
| ENSO | average | 2 | 6.5 | 7.7 | 11.0 | converged |
| Eckerle4 | higher | 1 | 10.5 | 10.5 | 10.7 | converged |
| Eckerle4 | higher | 2 | 9.6 | 9.6 | 10.7 | converged |
| Gauss1 | lower | 1 | 10.6 | 10.6 | 11.0 | converged |
| Gauss1 | lower | 2 | 10.6 | 10.4 | 11.0 | converged |
| Gauss2 | lower | 1 | 10.0 | 9.9 | 10.6 | converged |
| Gauss2 | lower | 2 | 9.9 | 9.9 | 10.6 | converged |
| Gauss3 | average | 1 | 9.2 | 8.6 | 11.0 | converged |
| Gauss3 | average | 2 | 9.5 | 9.3 | 11.0 | converged |
| Hahn1 | average | 1 | 7.5 | 8.3 | 10.6 | converged |
| Hahn1 | average | 2 | 8.2 | 8.8 | 10.6 | converged |
| Kirby2 | average | 1 | 7.4 | 7.8 | 11.0 | converged |
| Kirby2 | average | 2 | 10.5 | 10.8 | 11.0 | converged |
| Lanczos1 | average | 1 | 10.6 | 3.1 | 2.8 | converged |
| Lanczos1 | average | 2 | 10.6 | 2.9 | 2.6 | converged |
| Lanczos2 | average | 1 | 10.4 | 10.2 | 10.0 | converged |
| Lanczos2 | average | 2 | 10.4 | 10.3 | 10.1 | converged |
| Lanczos3 | lower | 1 | 8.2 | 8.2 | 10.6 | converged |
| Lanczos3 | lower | 2 | 6.4 | 6.4 | 10.6 | converged |
| MGH09 | higher | 1 | 7.1 | 7.2 | 11.0 | converged |
| MGH09 | higher | 2 | 8.0 | 8.1 | 11.0 | converged |
| MGH10 | higher | 1 | 8.8 | 8.9 | 11.0 | converged |
| MGH10 | higher | 2 | 9.0 | 9.0 | 11.0 | converged |
| MGH17 | average | 1 | 9.6 | 9.2 | 11.0 | converged |
| MGH17 | average | 2 | 9.7 | 9.2 | 11.0 | converged |
| Misra1a | lower | 1 | 11.0 | 10.9 | 10.5 | converged |
| Misra1a | lower | 2 | 11.0 | 10.8 | 10.5 | converged |
| Misra1b | lower | 1 | 11.0 | 10.8 | 11.0 | converged |
| Misra1b | lower | 2 | 9.3 | 9.1 | 11.0 | converged |
| Misra1c | average | 1 | 8.4 | 8.1 | 11.0 | converged |
| Misra1c | average | 2 | 10.8 | 10.6 | 11.0 | converged |
| Misra1d | average | 1 | 11.0 | 10.8 | 11.0 | converged |
| Misra1d | average | 2 | 11.0 | 10.9 | 11.0 | converged |
| Nelson | average | 1 | 7.9 | 8.0 | 10.9 | converged |
| Nelson | average | 2 | 8.3 | 8.4 | 10.9 | converged |
| Rat42 | higher | 1 | 10.4 | 10.1 | 11.0 | converged |
| Rat42 | higher | 2 | 9.5 | 9.2 | 11.0 | converged |
| Rat43 | higher | 1 | 7.5 | 7.5 | 11.0 | converged |
| Rat43 | higher | 2 | 8.4 | 8.4 | 11.0 | converged |
| Roszman1 | average | 1 | 7.5 | 8.1 | 11.0 | converged |
| Roszman1 | average | 2 | 8.6 | 9.1 | 11.0 | converged |
| Thurber | higher | 1 | 8.4 | 8.2 | 11.0 | converged |
| Thurber | higher | 2 | 8.0 | 7.3 | 11.0 | converged |

## Reading the results

- Low scores are reported, not hidden. NumAcc3/NumAcc4 standard deviations are limited by the binary representation of values such as 1000000.2. Wampler1-5 share one quintic design (identical x, condition number 6.4e+06 computed here); their certified residual standard deviations are 0.000000000000000, 0.000000000000000, 2360.14502379268, 236014.502379268, 23601450.2379268; for Wampler3-5, where it is nonzero, the estimate scores fall as it grows. Lanczos1's certified residual sum of squares is 1.4307867721E-25, so its standard errors sit at the limit of double precision. A start-1 fit with a low score stopped in a different local minimum from the certified one.
- Scope: these datasets validate the statistical engine's descriptive statistics, OLS and nonlinear least squares only. Other engines are validated against analytic solutions in their own test suites (`docs/BENCHMARK_REPORT.md`), not yet against published reference datasets.
