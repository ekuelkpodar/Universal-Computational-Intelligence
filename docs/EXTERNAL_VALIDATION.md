# External validation

Generated 2026-12-17T10:56:01+00:00 by `validation/run_external_validation.py` on Linux-6.18.44-fc-v2771-x86_64-with-glibc2.39 / Python 3.12.3 (numpy 2.5.5, scipy 1.18.1, statsmodels 0.15.0).

Reference data: the NIST Statistical Reference Datasets (StRD), https://www.itl.nist.gov/div898/strd/ (public domain). The files are stored unmodified in `validation/reference_data/nist_strd/` and checked against the SHA-256 hashes in its `MANIFEST.json` before every run. Certified values, data and (for nonlinear problems) the model formula are read from those files.

Scores are log relative errors (LRE, McCullough 1998, *The American Statistician* 52:358): the number of correct significant digits, `-log10(|estimate - certified| / |certified|)`, capped at the precision NIST certifies (15 digits for linear, univariate and ANOVA, 11 for nonlinear). Each cell is the minimum over the parameters of that dataset. Roughly: 4 or more digits is usable, 6 or more is good for double precision.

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

## One-way analysis of variance (`statistical.hypothesis_test`, `anova_oneway`)

Scored against the certified ANOVA table (between- and within-group sums of squares and mean squares, F, R² and residual SD); each score is the minimum over those. The responses reach the engine as float64 values, as from any client. `float64 bound` is the score of the exact ANOVA of those rounded values, computed here in rational arithmetic: no double-precision result can do better. On SmLs07-09 the responses carry 13 constant leading digits (1000000000000.4 and so on), so input rounding alone leaves about 4 correct digits.

| dataset | difficulty | observations | groups | engine | float64 bound | F | degrees of freedom |
|---|---|---|---|---|---|---|---|
| AtmWtAg | average | 48 | 2 | 10.2 | 10.2 | 10.2 | match |
| SiRstv | lower | 25 | 5 | 13.1 | 13.1 | 13.1 | match |
| SmLs01 | lower | 189 | 9 | 15.0 | 15.0 | 15.0 | match |
| SmLs02 | lower | 1809 | 9 | 15.0 | 15.0 | 15.0 | match |
| SmLs03 | lower | 18009 | 9 | 15.0 | 15.0 | 15.0 | match |
| SmLs04 | average | 189 | 9 | 10.1 | 10.1 | 10.4 | match |
| SmLs05 | average | 1809 | 9 | 9.9 | 9.9 | 10.2 | match |
| SmLs06 | average | 18009 | 9 | 9.9 | 9.9 | 10.2 | match |
| SmLs07 | higher | 189 | 9 | 4.0 | 4.0 | 4.4 | match |
| SmLs08 | higher | 1809 | 9 | 3.9 | 3.9 | 4.2 | match |
| SmLs09 | higher | 18009 | 9 | 3.9 | 3.9 | 4.2 | match |

## Markov chain Monte Carlo (`probability.metropolis_hastings`, `probability.mcmc_emcee`)

The six NIST StRD MCMC datasets (same files and manifest as above) give 11 observations of y_i = mu + e_i, e_i ~ N(0, sigma^2), with prior proportional to 1/sigma, and certify the posterior mean, standard deviation and 2.5/50/97.5% quantiles of mu and sigma. The datasets differ only in the number of constant leading digits (9 to 14). Each sampler gets that log-density in the engine's expression language, starts at the sample mean and standard deviation, and uses the engine's default proposals, seed 1: `metropolis_hastings`: n_steps = 20000, burn_in = 4000, n_chains = 4; `mcmc_emcee`: n_steps = 5000, burn_in = 1000, n_walkers = 32.

LRE would mostly count the constant leading digits here, so the columns give each error in units of the certified posterior standard deviation of that parameter. `z` is the error of the posterior mean divided by its Monte Carlo standard error (certified SD / sqrt(ESS)): sampling noise alone keeps it within about +-3.

| dataset | constant digits | sampler | parameter | mean | SD | 2.5% | 50% | 97.5% | z | ESS | split R-hat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mcmc01 | 9 | mcmc_emcee | mu | +0.007 | +0.001 | +0.007 | +0.002 | +0.024 | +0.43 | 3386 | 1.010 |
| mcmc01 | 9 | mcmc_emcee | sigma | -0.007 | -0.011 | +0.011 | -0.010 | -0.006 | -0.41 | 3161 | 1.008 |
| mcmc02 | 10 | mcmc_emcee | mu | +0.001 | +0.002 | -0.007 | +0.003 | -0.001 | +0.07 | 3721 | 1.010 |
| mcmc02 | 10 | mcmc_emcee | sigma | -0.014 | -0.033 | +0.006 | -0.005 | -0.092 | -0.82 | 3579 | 1.010 |
| mcmc03 | 11 | mcmc_emcee | mu | -0.027 | -0.002 | -0.047 | -0.026 | -0.054 | -1.66 | 3752 | 1.007 |
| mcmc03 | 11 | mcmc_emcee | sigma | -0.008 | +0.003 | -0.003 | -0.012 | -0.015 | -0.44 | 3164 | 1.010 |
| mcmc04 | 12 | mcmc_emcee | mu | +0.008 | -0.003 | +0.041 | -0.003 | +0.002 | +0.47 | 3752 | 1.009 |
| mcmc04 | 12 | mcmc_emcee | sigma | -0.023 | -0.002 | -0.006 | -0.020 | -0.021 | -1.36 | 3479 | 1.008 |
| mcmc05 | 13 | mcmc_emcee | mu | +0.000 | -0.004 | -0.004 | -0.007 | -0.036 | +0.00 | 3599 | 1.008 |
| mcmc05 | 13 | mcmc_emcee | sigma | +0.005 | +0.008 | -0.003 | -0.000 | +0.078 | +0.28 | 3277 | 1.009 |
| mcmc06 | 14 | mcmc_emcee | mu | +0.000 | +0.000 | -0.058 | +0.058 | -0.058 | +0.00 | 3579 | 1.008 |
| mcmc06 | 14 | mcmc_emcee | sigma | +0.043 | +0.033 | +0.016 | +0.040 | +0.105 | +2.43 | 3254 | 1.010 |
| mcmc01 | 9 | metropolis_hastings | mu | -0.005 | +0.019 | -0.053 | -0.013 | +0.040 | -0.41 | 6807 | 1.001 |
| mcmc01 | 9 | metropolis_hastings | sigma | +0.019 | +0.016 | +0.011 | +0.000 | +0.038 | +1.32 | 4612 | 1.001 |
| mcmc02 | 10 | metropolis_hastings | mu | -0.010 | +0.001 | -0.034 | -0.006 | -0.033 | -0.86 | 7065 | 1.001 |
| mcmc02 | 10 | metropolis_hastings | sigma | +0.001 | +0.002 | -0.013 | -0.003 | -0.001 | +0.10 | 5161 | 1.001 |
| mcmc03 | 11 | metropolis_hastings | mu | +0.010 | +0.031 | -0.026 | +0.011 | +0.107 | +0.77 | 5472 | 1.002 |
| mcmc03 | 11 | metropolis_hastings | sigma | +0.030 | +0.028 | +0.021 | +0.006 | +0.130 | +2.07 | 4834 | 1.000 |
| mcmc04 | 12 | metropolis_hastings | mu | +0.004 | +0.016 | -0.004 | -0.001 | +0.063 | +0.25 | 4855 | 1.001 |
| mcmc04 | 12 | metropolis_hastings | sigma | +0.021 | +0.002 | -0.008 | +0.015 | +0.093 | +1.62 | 5699 | 1.001 |
| mcmc05 | 13 | metropolis_hastings | mu | +0.007 | +0.017 | -0.029 | +0.007 | +0.062 | +0.64 | 7728 | 1.000 |
| mcmc05 | 13 | metropolis_hastings | sigma | +0.011 | +0.001 | -0.002 | +0.014 | +0.046 | +0.72 | 4234 | 1.000 |
| mcmc06 | 14 | metropolis_hastings | mu | +0.000 | +0.018 | +0.000 | +0.000 | +0.058 | +0.00 | 9458 | 1.000 |
| mcmc06 | 14 | metropolis_hastings | sigma | +0.012 | +0.008 | +0.010 | +0.016 | +0.017 | +0.52 | 1771 | 1.002 |

Findings, from the rows above:

- Every certified value is recovered within 0.13 posterior standard deviations, and every |z| is at most 2.4, on all six datasets with both samplers.
- On mcmc06 the float64 spacing at mu = 10000000000000.2 is 0.058 posterior SDs, so mu can only take values on that grid; quantile errors of that size are a representation limit, not sampler error.
- This comparison found a bug: in the first run (3000 steps), the ESS reported by `mcmc_emcee` for mu was 204 on mcmc05 and 33 on mcmc06 although the draws were fine. The diagnostics took chain means of draws like 10000000000000.2 along a non-contiguous axis, where NumPy's summation rounding was larger than the posterior spread. They now centre the draws first; `test_ess_and_rhat_do_not_depend_on_location` keeps it fixed.
- `mcmc_emcee` starts its walkers in a ball of relative size 1e-3 around the initial point, which for mu near 1e13 is far wider than the posterior; the burn-in contracts it here, but on stiff problems a user should centre the data or check the trace.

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

## Stiff initial-value problems (`numerical.ode_solve`)

Reference solutions: the Test Set for IVP Solvers (Mazzia, Magherini et al., University of Bari), https://archimede.uniba.it/~testset/. Its files are licensed for research use only with no redistribution grant, so they are not in this repository: `scripts/fetch_ivp_testset.py` caches them and checks the SHA-256 hashes in `validation/reference_data/ivp_testset/MANIFEST.json`. Interval, initial values, right-hand side and reference end-point values are all read from those files; `validation/ivp_testset.py` translates the Fortran right-hand side into the engine's expression language and refuses any construct it cannot translate exactly.

Problems: HIRES (8 equations, t_end = 321.812); ROBER (3 equations, t_end = 1e+11); OREGO (3 equations, t_end = 360); VDPOL (2 equations, t_end = 2); E5 (4 equations, t_end = 1e+13); POLLU (20 equations, t_end = 60). Reference values were computed by the test set authors (computed using true double precision RADAU5 on Cray C90 for HIRES).

Columns: `scd rel` is significant correct digits, `-log10(max |y - ref| / |ref|)`, over components whose reference exceeds atol (below that the solver controls absolute error only); `scd abs` is `-log10(max |y - ref|)`; `err/tol` is `max |y - ref| / (atol + rtol |ref|)`, the error in units of the requested tolerance (1 or less means the solver delivered what was asked).

| problem | method | rtol | atol | scd rel | scd abs | err/tol | f evals | note |
|---|---|---|---|---|---|---|---|---|
| hires | Radau | 1e-06 | 1e-06 | 4.8 | 7.2 | 0.065 | 803 | rel. excludes none |
| hires | Radau | 1e-08 | 1e-08 | 7.1 | 9.6 | 0.025 | 2027 | rel. excludes none |
| hires | Radau | 1e-10 | 1e-10 | 9.4 | 11.9 | 0.013 | 5749 | rel. excludes none |
| hires | BDF | 1e-06 | 1e-06 | 2.8 | 5.0 | 10 | 450 | rel. excludes none |
| hires | BDF | 1e-08 | 1e-08 | 4.8 | 7.0 | 10 | 824 | rel. excludes none |
| hires | BDF | 1e-10 | 1e-10 | 6.3 | 8.5 | 29 | 1696 | rel. excludes none |
| hires | LSODA | 1e-06 | 1e-06 | 3.0 | 5.2 | 6.1 | 710 | rel. excludes none |
| hires | LSODA | 1e-08 | 1e-08 | 4.8 | 7.0 | 9.9 | 1269 | rel. excludes none |
| hires | LSODA | 1e-10 | 1e-10 | 6.6 | 8.8 | 14 | 1934 | rel. excludes none |
| rober | Radau | 1e-06 | 1e-06 | 8.4 | 8.4 | 0.0018 | 1411 | rel. excludes y1, y2 |
| rober | Radau | 1e-08 | 1e-08 | 5.0 | 9.6 | 0.012 | 4050 | rel. excludes y2 |
| rober | Radau | 1e-10 | 1e-10 | 7.7 | 11.3 | 0.028 | 10530 | rel. excludes y2 |
| rober | BDF | 1e-06 | 1e-06 | -7.5 | -7.5 | 3.3e+13 | 2496 | rel. excludes y1, y2 |
| rober | BDF | 1e-08 | 1e-08 | 1.6 | 9.2 | 0.057 | 2234 | rel. excludes y2 |
| rober | BDF | 1e-10 | 1e-10 | 3.8 | 11.5 | 0.035 | 4143 | rel. excludes y2 |
| rober | LSODA | 1e-06 | 1e-06 | -7.6 | -7.6 | 4.4e+13 | 1698 | rel. excludes y1, y2 |
| rober | LSODA | 1e-08 | 1e-08 | 1.9 | 9.6 | 0.025 | 1450 | rel. excludes y2 |
| rober | LSODA | 1e-10 | 1e-10 | 2.6 | 9.6 | 1.3 | 2808 | rel. excludes y2 |
| orego | Radau | 1e-06 | 1e-06 | 7.4 | 5.2 | 0.044 | 8642 | rel. excludes none |
| orego | Radau | 1e-08 | 1e-08 | 9.8 | 7.7 | 0.016 | 24240 | rel. excludes none |
| orego | Radau | 1e-10 | 1e-10 | 12.3 | 10.2 | 0.0051 | 71807 | rel. excludes none |
| orego | BDF | 1e-06 | 1e-06 | 4.2 | 2.0 | 67 | 3934 | rel. excludes none |
| orego | BDF | 1e-08 | 1e-08 | 5.8 | 3.7 | 1.6e+02 | 8652 | rel. excludes none |
| orego | BDF | 1e-10 | 1e-10 | 7.5 | 5.4 | 3.3e+02 | 18781 | rel. excludes none |
| orego | LSODA | 1e-06 | 1e-06 | 4.5 | 2.4 | 30 | 3848 | rel. excludes none |
| orego | LSODA | 1e-08 | 1e-08 | 6.2 | 3.8 | 61 | 10049 | rel. excludes none |
| orego | LSODA | 1e-10 | 1e-10 | 7.8 | 5.6 | 1.7e+02 | 17705 | rel. excludes none |
| vdpol | Radau | 1e-06 | 1e-06 | 8.2 | 8.2 | 0.0031 | 7336 | rel. excludes none |
| vdpol | Radau | 1e-08 | 1e-08 | 10.5 | 10.6 | 0.0014 | 21838 | rel. excludes none |
| vdpol | Radau | 1e-10 | 1e-10 | 13.1 | 13.1 | 0.00039 | 65225 | rel. excludes none |
| vdpol | BDF | 1e-06 | 1e-06 | 4.8 | 4.8 | 7.6 | 3775 | rel. excludes none |
| vdpol | BDF | 1e-08 | 1e-08 | 6.6 | 6.6 | 13 | 7866 | rel. excludes none |
| vdpol | BDF | 1e-10 | 1e-10 | 8.6 | 8.6 | 13 | 18766 | rel. excludes none |
| vdpol | LSODA | 1e-06 | 1e-06 | 5.0 | 5.0 | 5.1 | 2566 | rel. excludes none |
| vdpol | LSODA | 1e-08 | 1e-08 | 6.6 | 6.7 | 11 | 4279 | rel. excludes none |
| vdpol | LSODA | 1e-10 | 1e-10 | 8.4 | 8.5 | 17 | 7212 | rel. excludes none |
| e5 | Radau | 1e-06 | 1e-06 | — | — | — | — | failed: Required step size is less than spacing between numbers. |
| e5 | Radau | 1e-06 | 1e-24 | -4.5 | 17.5 | 2.8e+06 | 10790 | rel. excludes y1, y4 |
| e5 | Radau | 1e-08 | 1e-08 | — | — | — | — | failed: Required step size is less than spacing between numbers. |
| e5 | Radau | 1e-08 | 1e-24 | -3.4 | 18.6 | 2.4e+05 | 26783 | rel. excludes y1, y4 |
| e5 | Radau | 1e-10 | 1e-10 | — | — | — | — | failed: Required step size is less than spacing between numbers. |
| e5 | Radau | 1e-10 | 1e-24 | -1.2 | 20.8 | 1.5e+03 | 66263 | rel. excludes y1, y4 |
| e5 | BDF | 1e-06 | 1e-06 | — | — | — | — | failed: Required step size is less than spacing between numbers. |
| e5 | BDF | 1e-06 | 1e-24 | -5.1 | 16.9 | 1.2e+07 | 2564 | rel. excludes y1, y4 |
| e5 | BDF | 1e-08 | 1e-08 | — | 9.8 | 0.016 | 706 | rel. excludes y1, y2, y3, y4 |
| e5 | BDF | 1e-08 | 1e-24 | -2.4 | 19.6 | 2.4e+04 | 8380 | rel. excludes y1, y4 |
| e5 | BDF | 1e-10 | 1e-10 | — | — | — | — | failed: Required step size is less than spacing between numbers. |
| e5 | BDF | 1e-10 | 1e-24 | 0.5 | 22.6 | 27 | 23070 | rel. excludes y1, y4 |
| e5 | LSODA | 1e-06 | 1e-06 | — | — | — | — | failed: Unexpected istate in LSODA. |
| e5 | LSODA | 1e-06 | 1e-24 | -4.7 | 17.4 | 4.4e+06 | 2826 | rel. excludes y1, y4 |
| e5 | LSODA | 1e-08 | 1e-08 | — | — | — | — | failed: Unexpected istate in LSODA. |
| e5 | LSODA | 1e-08 | 1e-24 | -2.7 | 19.3 | 4.7e+04 | 4097 | rel. excludes y1, y4 |
| e5 | LSODA | 1e-10 | 1e-10 | — | — | — | — | failed: Unexpected istate in LSODA. |
| e5 | LSODA | 1e-10 | 1e-24 | -1.4 | 20.6 | 2.4e+03 | 6609 | rel. excludes y1, y4 |
| pollu | Radau | 1e-06 | 1e-06 | 5.4 | 7.3 | 0.051 | 276 | rel. excludes y3, y5, y6, y10, y11, y16 |
| pollu | Radau | 1e-08 | 1e-08 | 7.6 | 9.5 | 0.033 | 581 | rel. excludes y3, y16 |
| pollu | Radau | 1e-10 | 1e-10 | 9.0 | 11.2 | 0.057 | 1566 | rel. excludes y16 |
| pollu | BDF | 1e-06 | 1e-06 | 4.2 | 5.9 | 1.1 | 173 | rel. excludes y3, y5, y6, y10, y11, y16 |
| pollu | BDF | 1e-08 | 1e-08 | 5.9 | 7.7 | 1.9 | 340 | rel. excludes y3, y16 |
| pollu | BDF | 1e-10 | 1e-10 | 7.1 | 8.9 | 12 | 641 | rel. excludes y16 |
| pollu | LSODA | 1e-06 | 1e-06 | — | — | — | — | failed: Unexpected istate in LSODA. |
| pollu | LSODA | 1e-08 | 1e-08 | — | — | — | — | failed: Unexpected istate in LSODA. |
| pollu | LSODA | 1e-10 | 1e-10 | 5.9 | 9.1 | 8.2 | 1473 | rel. excludes y16 |

Findings, from the rows above:

- Radau: largest err/tol over all non-E5 runs is 0.065. BDF and LSODA: err/tol ranges from 0.025 to 3.3e+02 over the non-E5 runs that finished (excluding the two ROBER failures below), so they can miss the requested tolerance by a wide margin; ask for a tighter rtol or use Radau when the global error matters.
- ROBER with BDF or LSODA at rtol = atol = 1e-6 reports success but returns a solution that is wrong by many orders of magnitude. `ode_solve` now has `global_error_check` (re-solve 100x tighter and compare), which flags exactly this case; it is off by default because it costs 2-5x.
- E5 is not solved: with atol = rtol the stiff solvers stop early or return noise, and with atol = 1e-24 the absolute errors are tiny but the ~1e-22 components have at best 0.5 correct digits. This is reported as a limitation of the scipy integrators behind `ode_solve`, not hidden.
- LSODA stops with 'Unexpected istate' on POLLU at loose tolerances; the engine used to raise an IndexError there and now reports the failure.

## Linear programming (`optimization.linear_program`)

Reference optima: netlib `lp/data/readme` (D. M. Gay). Problem data: the SuiteSparse Matrix Collection's LPnetlib group (CC-BY 4.0; Davis & Hu 2011, *ACM TOMS* 38(1)), which states each problem as `minimize c'x + z0, Ax = b, lo <= x <= hi`. Neither is committed: `scripts/fetch_netlib_lp.py` caches them and the run checks the hashes in `validation/reference_data/netlib_lp/MANIFEST.json`. Problems: every one in the readme's summary table with at most 1000 columns and 10000 nonzeros and a plain optimal value, except BOEING1, BOEING2 and FORPLAN, which SuiteSparse does not carry.

The readme's optimal values come from MINOS 5.3 on a VAX; it warns that solver settings, version and machine can change them, and for some problems lists the values CPLEX (Sparc) and MINOS 5.3 (MIPS) found. Each available value is scored separately (LRE, capped at the 11 digits printed). The objective scored is c'x: E226 has z0 = -7.113, and the readme value matches c'x without it.

| problem | rows × cols | nonzeros | objective c'x | LRE vs MINOS (VAX) | vs CPLEX | vs MINOS (MIPS) | max violation | seconds |
|---|---|---|---|---|---|---|---|---|
| ADLITTLE | 56 × 138 | 424 | 2.25494963162e+05 | 11.0 |  |  | 2e-13 | 0.01 |
| AFIRO | 27 × 51 | 102 | -4.64753142857e+02 | 11.0 |  |  | 1e-14 | 0.00 |
| AGG | 488 × 615 | 2862 | -3.59917672866e+07 | 10.9 |  |  | 3e-10 | 0.02 |
| AGG2 | 516 × 758 | 4740 | -2.02392523560e+07 | 11.0 |  |  | 6e-11 | 0.02 |
| AGG3 | 516 × 758 | 4756 | 1.03121159351e+07 | 11.0 |  |  | 1e-10 | 0.02 |
| BANDM | 305 × 472 | 2494 | -1.58628018450e+02 | 11.0 |  |  | 9e-13 | 0.02 |
| BEACONFD | 173 × 295 | 3408 | 3.35924858072e+04 | 11.0 |  |  | 8e-12 | 0.01 |
| BLEND | 74 × 114 | 522 | -3.08121498458e+01 | 11.0 |  |  | 1e-13 | 0.00 |
| BORE3D | 233 × 334 | 1448 | 1.37308039421e+03 | 11.0 |  |  | 2e-13 | 0.01 |
| BRANDY | 220 × 303 | 2202 | 1.51850989649e+03 | 11.0 |  |  | 7e-13 | 0.01 |
| CAPRI | 271 × 482 | 1896 | 2.69001291377e+03 | 10.9 |  |  | 7e-13 | 0.01 |
| DEGEN2 | 444 × 757 | 4201 | -1.43517800000e+03 | 11.0 |  |  | 4e-15 | 0.02 |
| E226 | 223 × 472 | 2768 | -1.87519290664e+01 | 10.7 |  |  | 8e-14 | 0.01 |
| ETAMACRO | 400 × 816 | 2537 | -7.55715233301e+02 | 7.7 | 10.0 | 7.8 | 2e-12 | 0.02 |
| FFFFF800 | 524 × 1028 | 6401 | 5.55679564817e+05 | 7.1 | 11.0 | 7.5 | 2e-11 | 0.02 |
| FINNIS | 497 × 1064 | 2760 | 1.72791065596e+05 | 6.2 |  |  | 2e-12 | 0.02 |
| GROW15 | 300 × 645 | 5620 | -1.06870941294e+08 | 10.5 |  |  | 5e-09 | 0.04 |
| GROW22 | 440 × 946 | 8252 | -1.60834336483e+08 | 10.8 |  |  | 4e-09 | 0.08 |
| GROW7 | 140 × 301 | 2612 | -4.77878118147e+07 | 11.0 |  |  | 4e-09 | 0.02 |
| ISRAEL | 174 × 316 | 2443 | -8.96644821863e+05 | 11.0 |  |  | 5e-10 | 0.01 |
| KB2 | 43 × 68 | 313 | -1.74990012991e+03 | 11.0 |  |  | 2e-12 | 0.00 |
| LOTFI | 153 × 366 | 1136 | -2.52647060619e+01 | 11.0 |  |  | 9e-10 | 0.01 |
| PILOT4 | 410 × 1123 | 5264 | -2.58113925888e+03 | 8.7 | 11.0 | 8.9 | 2e-09 | 0.04 |
| RECIPE | 91 × 204 | 687 | -2.66616000000e+02 | 11.0 |  |  | 0e+00 | 0.01 |
| SC105 | 105 × 163 | 340 | -5.22020612117e+01 | 11.0 |  |  | 8e-13 | 0.01 |
| SC205 | 205 × 317 | 665 | -5.22020612117e+01 | 11.0 |  |  | 9e-12 | 0.01 |
| SC50A | 50 × 78 | 160 | -6.45750770586e+01 | 11.0 |  |  | 6e-14 | 0.00 |
| SC50B | 50 × 78 | 148 | -7.00000000000e+01 | 11.0 |  |  | 6e-14 | 0.00 |
| SCAGR25 | 471 × 671 | 1725 | -1.47534330608e+07 | 10.8 |  |  | 2e-12 | 0.01 |
| SCAGR7 | 129 × 185 | 465 | -2.33138982433e+06 | 6.6 | 10.9 | 7.5 | 1e-12 | 0.01 |
| SCFXM1 | 330 × 600 | 2732 | 1.84167590283e+04 | 10.7 |  |  | 5e-12 | 0.01 |
| SCFXM2 | 660 × 1200 | 5469 | 3.66602615650e+04 | 11.0 |  |  | 5e-12 | 0.03 |
| SCORPION | 388 × 466 | 1534 | 1.87812482274e+03 | 10.7 |  |  | 3e-16 | 0.01 |
| SCSD1 | 77 × 760 | 2388 | 8.66666667433e+00 | 11.0 |  |  | 2e-16 | 0.01 |
| SCTAP1 | 300 × 660 | 1872 | 1.41225000000e+03 | 11.0 |  |  | 6e-15 | 0.01 |
| SHARE1B | 117 × 253 | 1179 | -7.65893185792e+04 | 11.0 |  |  | 3e-10 | 0.01 |
| SHARE2B | 96 × 162 | 777 | -4.15732240741e+02 | 11.0 |  |  | 9e-13 | 0.01 |
| STAIR | 356 × 614 | 4003 | -2.51266951193e+02 | 10.9 |  |  | 6e-12 | 0.02 |
| STOCFOR1 | 117 × 165 | 501 | -4.11319762194e+04 | 11.0 |  |  | 7e-15 | 0.01 |
| TUFF | 333 × 628 | 4561 | 2.92147765094e-01 | 10.9 |  |  | 9e-13 | 0.02 |
| VTP.BASE | 198 × 346 | 1051 | 1.29831462461e+05 | 11.0 |  |  | 2e-11 | 0.01 |

Findings: 40 of 41 problems agree with at least one of the readme's values to 10 or more digits. Below 10: FINNIS (6.2). FINNIS has only the MINOS (VAX) value; HiGHS interior point gives c'x = 1.72791065596e+05, 11.0 digits from the simplex answer above, so the two HiGHS methods agree with each other but not with MINOS; this is an open discrepancy (no independent third value here).

## Mixed-integer linear programming (`optimization.linear_program`, MILP)

Reference optima: the `=opt=` entries of MIPLIB 2017's `miplib2017-v38.solu` (Gleixner et al. 2021, *Mathematical Programming Computation* 13:443-490, https://miplib.zib.de/). Instances: every one in the collection that the MIPLIB site marks "easy" with at most 500 variables and 5000 nonzeros and a proven optimum, 55 in all, chosen by that rule before any was solved here. The site states no licence, so the files are not committed: `scripts/fetch_miplib.py` caches them and the run checks the hashes in `validation/reference_data/miplib/MANIFEST.json`.

`validation/miplib.py` reads the MPS files (tokens and `float` only; it refuses sections and bound types it does not handle). Its variable, binary, integer, continuous, constraint and nonzero counts equal the published ones for 55 of 55 instances. Each instance gets a 60 s limit in HiGHS (through SciPy), default settings, one run. `LRE` is the agreement of the objective found with the published optimum, capped at 9 digits or, for decimal values, at the digits the .solu file prints. Variables are listed as total (binary/integer/continuous).

| instance | variables | constraints | nonzeros | published optimum | objective found | LRE | proven bound | gap | status | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| noswot | 128 (75/25/28) | 182 | 735 | -41.00000885 | -41 | 6.7 | -43 | 4.9e-02 | time limit | 60.0 |
| gen-ip002 | 41 (0/41/0) | 24 | 922 | -4783.733392 | -4766.444749 | 2.4 | -4830.302851 | 1.3e-02 | time limit | 60.0 |
| gen-ip021 | 35 (0/35/0) | 28 | 945 | 2361.45419519 | 2362.76315 | 3.3 | 2339.067845 | 1.0e-02 | time limit | 60.0 |
| gen-ip036 | 29 (0/29/0) | 46 | 1303 | -4606.67961 | -4603.699211 | 3.2 | -4624.838505 | 4.6e-03 | time limit | 60.0 |
| gen-ip054 | 30 (0/30/0) | 27 | 532 | 6840.96564179 | 6873.256993 | 2.3 | 6774.392961 | 1.4e-02 | time limit | 60.0 |
| gen-ip016 | 28 (0/28/0) | 24 | 672 | -9476.155197 | -9454.815985 | 2.6 | -9503.777591 | 5.2e-03 | time limit | 60.0 |
| pk1 | 86 (55/0/31) | 45 | 915 | 11 | 14 | 0.6 | 2.149673818 | 8.5e-01 | time limit | 60.0 |
| neos-1425699 | 105 (5/80/20) | 89 | 430 | 3179698976.996124 | 3179698977 | 9.0 | 3179698977 | 0.0e+00 | optimal | 0.1 |
| blend2 | 353 (239/25/89) | 274 | 1409 | 7.598985 | 7.598985 | 7.0 | 7.598985 | 0.0e+00 | optimal | 2.6 |
| gr4x6 | 48 (24/0/24) | 34 | 96 | 202.3499999999979 | 202.35 | 9.0 | 202.35 | 0.0e+00 | optimal | 0.0 |
| enlight8 | 128 (64/64/0) | 64 | 352 | 27 | 27 | 9.0 | 27 | 0.0e+00 | optimal | 2.5 |
| p0201 | 201 (201/0/0) | 133 | 1923 | 7614.999999999997 | 7615 | 9.0 | 7615 | 0.0e+00 | optimal | 0.6 |
| nsa | 388 (36/0/352) | 1297 | 4204 | 120 | 126 | 1.3 | 95.05040338 | 2.5e-01 | time limit | 60.0 |
| markshare1 | 62 (50/0/12) | 6 | 312 | 0.9999999999990905 | 25 | 0.0 | 0 | 1.0e+00 | time limit | 60.0 |
| mas74 | 151 (150/0/1) | 13 | 1706 | 11801.18572 | 12121.39523 | 1.6 | 10763.38762 | 1.1e-01 | time limit | 60.0 |
| markshare_4_0 | 34 (30/0/4) | 4 | 123 | 1 | 1 | 9.0 | 1 | 0.0e+00 | optimal | 56.8 |
| nexp-50-20-1-1 | 490 (245/0/245) | 540 | 1225 | 28.99999999999999 | 29 | 9.0 | 29 | 0.0e+00 | optimal | 0.1 |
| k16x240b | 480 (240/0/240) | 256 | 960 | 11392.99999884458 | 11666 | 1.6 | 10380.11932 | 1.1e-01 | time limit | 60.0 |
| 22433 | 429 (231/0/198) | 198 | 3408 | 21477 | 21477 | 9.0 | 21477 | 0.0e+00 | optimal | 2.1 |
| neos-1430701 | 312 (156/0/156) | 668 | 2868 | -77.00000000000182 | -77 | 9.0 | -77 | 0.0e+00 | optimal | 24.1 |
| mas76 | 151 (150/0/1) | 12 | 1640 | 40005.05398999999 | 40005.05414 | 8.4 | 39357.23756 | 1.6e-02 | time limit | 60.0 |
| gt2 | 188 (24/164/0) | 29 | 376 | 21165.99999999978 | 21166 | 9.0 | 21166 | 0.0e+00 | optimal | 0.1 |
| 23588 | 368 (231/0/137) | 137 | 3701 | 8089.999999999998 | 8090 | 9.0 | 8090 | 0.0e+00 | optimal | 9.6 |
| ran13x13 | 338 (169/0/169) | 195 | 676 | 3252 | 3252 | 9.0 | 3252 | 0.0e+00 | optimal | 13.2 |
| rlp1 | 461 (450/0/11) | 68 | 836 | 14.99999999990919 | 15 | 9.0 | 15 | 0.0e+00 | optimal | 0.5 |
| neos5 | 63 (53/0/10) | 63 | 2016 | 15 | 15 | 9.0 | 14.25 | 5.0e-02 | time limit | 60.0 |
| flugpl | 18 (0/11/7) | 18 | 46 | 1201500 | 1201500 | 9.0 | 1201500 | 0.0e+00 | optimal | 0.1 |
| enlight_hard | 200 (100/100/0) | 100 | 560 | 37 | 37 | 9.0 | 37 | 0.0e+00 | optimal | 16.8 |
| timtab1CUTS | 397 (77/94/226) | 371 | 1742 | 764771.9999997859 | 764772 | 9.0 | 764771.9753 | 3.2e-08 | optimal | 53.7 |
| beavma | 390 (195/0/195) | 372 | 975 | 383285 | 383285 | 9.0 | 383285 | 0.0e+00 | optimal | 0.3 |
| markshare_5_0 | 45 (40/0/5) | 5 | 203 | 1 | 9 | 0.0 | 0 | 1.0e+00 | time limit | 60.0 |
| neos-3611447-jijia | 472 (85/0/387) | 377 | 1145 | 107 | 107 | 9.0 | 107 | 0.0e+00 | optimal | 1.8 |
| neos-3046601-motu | 308 (272/17/19) | 563 | 1430 | 1459 | 1488 | 1.7 | 342 | 7.7e-01 | time limit | 60.0 |
| neos-3611689-kaihu | 421 (88/0/333) | 323 | 1014 | 119 | 119 | 9.0 | 119 | 0.0e+00 | optimal | 1.5 |
| neos-3610040-iskar | 430 (85/0/345) | 335 | 1023 | 37 | 37 | 9.0 | 37 | 0.0e+00 | optimal | 1.7 |
| neos-5192052-neckar | 180 (24/0/156) | 57 | 545 | -11670000 | -11670000 | 9.0 | -11670000 | 0.0e+00 | optimal | 0.0 |
| neos-5140963-mincio | 196 (183/0/13) | 184 | 834 | 14393 | 14412 | 2.9 | 11234 | 2.2e-01 | time limit | 60.0 |
| neos-3046615-murg | 274 (240/16/18) | 498 | 1266 | 1600 | 1602 | 2.9 | 370 | 7.7e-01 | time limit | 60.0 |
| neos-3754480-nidda | 253 (50/0/203) | 402 | 1488 | 12939.7540104743 | 14632.43063 | 0.9 | -835913.2307 | 5.8e+01 | time limit | 60.0 |
| neos16 | 377 (336/41/0) | 1018 | 2801 | 446 | 446 | 9.0 | 432 | 3.1e-02 | time limit | 60.0 |
| b-ball | 100 (88/0/12) | 30 | 209 | -1.50000000000001 | -1.500001 | 6.2 | -1.500001 | 0.0e+00 | optimal | 0.1 |
| mad | 220 (200/0/20) | 51 | 2808 | 0.0268 | 0.1712 | 0.0 | 0 | 1.0e+00 | time limit | 60.0 |
| bppc8-02 | 232 (229/1/2) | 59 | 4387 | 506.9999999999998 | 507 | 9.0 | 507 | 0.0e+00 | optimal | 0.4 |
| glass4 | 322 (302/0/20) | 396 | 1815 | 1200012599.972384 | 1833350367 | 0.3 | 847746165.1 | 5.4e-01 | time limit | 60.0 |
| supportcase16 | 319 (319/0/0) | 130 | 1076 | 288 | 288 | 9.0 | 288 | 0.0e+00 | optimal | 0.0 |
| supportcase14 | 304 (304/0/0) | 234 | 1129 | 288 | 288 | 9.0 | 288 | 0.0e+00 | optimal | 0.1 |
| supportcase26 | 436 (396/0/40) | 870 | 2492 | 1745.123813 | 1757.862816 | 2.1 | 1461.685877 | 1.7e-01 | time limit | 60.0 |
| f2gap40400 | 400 (400/0/0) | 40 | 800 | 20771.99999999983 | 20772 | 9.0 | 20772 | 0.0e+00 | optimal | 0.0 |
| graphdraw-domain | 254 (180/20/54) | 865 | 2600 | 19685.99997550038 | 20283 | 1.5 | 13879.16396 | 3.2e-01 | time limit | 60.0 |
| graphdraw-gemcutter | 166 (112/16/38) | 474 | 1420 | 7118.5 | 7118.5 | 5.0 | 5251.290801 | 2.6e-01 | time limit | 60.0 |
| gsvm2rl3 | 241 (60/0/181) | 180 | 4020 | 0.33652753 | 0.336527534 | 7.9 | 0.336527534 | 0.0e+00 | optimal | 10.2 |
| timtab1 | 397 (77/94/226) | 171 | 829 | 764771.99999978 | 764772 | 9.0 | 696283.9037 | 9.0e-02 | time limit | 60.0 |
| ej | 3 (0/3/0) | 1 | 3 | 25508 | 25508 | 9.0 | 1045 | 9.6e-01 | time limit | 60.0 |
| assign1-5-8 | 156 (130/0/26) | 161 | 3720 | 211.999999999998 | 212 | 9.0 | 197 | 7.1e-02 | time limit | 60.0 |
| control30-3-2-3 | 332 (90/0/242) | 512 | 1472 | -17.25658927192 | 2.99721964 | 0.0 | -6526067.44 | 2.2e+06 | time limit | 60.0 |

Findings, from the rows above:

- 27 of 55 instances are solved to proven optimality within 60 s, and every one of them agrees with the published optimum (LRE 6.2 to 9.0). Below the cap: b-ball (6.2).
- 28 stop at the time limit; 7 of them already hold an incumbent equal to the published optimum to 6 or more digits but have not proven it. Small size does not mean easy: gen-ip002 (41 variables, 24 constraints), gen-ip021 (35 variables, 28 constraints), gen-ip036 (29 variables, 46 constraints), gen-ip054 (30 variables, 27 constraints), gen-ip016 (28 variables, 24 constraints), pk1 (86 variables, 45 constraints), markshare1 (62 variables, 6 constraints), neos5 (63 variables, 63 constraints), markshare_5_0 (45 variables, 5 constraints), ej (3 variables, 1 constraint) are not closed in that time.
- Consistency: in 55 of 55 runs the incumbent is no better than the published optimum and the proven lower bound no higher, within 1e-6 relative. A wrong model read from the MPS file, or a solver bug, would show up here as a bound above the optimum or a feasible point below it.
- b-ball: the objective found lies below the published optimum by about 1e-6 relative, with a constraint violation of the same size; this is HiGHS's default feasibility tolerance, not a better solution.
- Scope: one open-source solver at default settings with a short limit, on small instances. This checks that the engine passes models to HiGHS correctly and reports what HiGHS returns; it is not a solver benchmark.

## Geodesics and transverse Mercator on the WGS84 ellipsoid (`spatial`)

Reference: GeographicLib's short geodesic test set, `GeodTest-short.dat.gz` (C. F. F. Karney, *Test set for geodesics*, 2010, DOI 10.5281/zenodo.32156): 10000 WGS84 geodesics, 1/50 of the full set (which the manual describes as random, nearly antipodal, short, near-pole, nearly meridional and nearly equatorial cases). Each line was computed by a direct geodesic calculation in 100-digit arithmetic; the manual gives end-point accuracy of about 1e-18 degrees. The file states no licence, so it is not committed: `scripts/fetch_geodtest.py` caches it and the run checks the hash in `validation/reference_data/geodtest/MANIFEST.json`.

The engine solves the inverse problem (both end points given, as float64). Azimuth errors are expressed as the sideways displacement they cause at the far end, error (radians) x |m12| (the reduced length in the file), because for nearly antipodal geodesics the end points barely determine the azimuth.

| quantity | max | 99th percentile | median |
|---|---|---|---|
| distance error (m) | 7.5e-09 | 3.7e-09 | 4.7e-10 |
| azimuth error as displacement (m) | 3.2e-09 | 3.0e-09 | |
| haversine (sphere, R = 6371.0088 km) relative error | 0.56% | | 0.09% |

Findings:

- Ellipsoidal distances agree to 7.5 nm at worst (lat1 = 76.2968, s12 = 16910560 m), which is 2 unit(s) in the last place of a float64 distance of that length (the engine returns kilometres, so the value is divided by 1000 and multiplied back here, which can cost an ulp or two).
- The largest azimuth error is 4.3e-04 degrees, on a nearly antipodal geodesic (arc 179.9999999990 degrees, m12 = 1.1e-04 m); as a displacement every azimuth is within 3.2 nm.
- The spherical haversine distance the engine also returns is off by up to 0.56% (median 0.09%). Its documentation said about 0.5%; it now states the measured maximum. The engine's own warning threshold (0.6%) holds on every geodesic here.

### Transverse Mercator (`spatial.coordinate_transform`)

Reference: GeographicLib's transverse Mercator test set, `TMcoords.dat.gz` (C. F. F. Karney, *Test data for the transverse Mercator projection*, 2009, DOI 10.5281/zenodo.32470; same cache and manifest), computed with Lee's series in 80-digit arithmetic, eastings and northings accurate to 0.1 pm. Its first 250000 points are random in latitude 0-90 and longitude 0-90 degrees. They are projected with the test set's own CRS (`+proj=tmerc +lat_0=0 +lon_0=0 +k=0.9996 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs`, i.e. WGS84, scale 0.9996, central meridian 0), one request per band of longitude, so the longitude is the distance from the central meridian. Projection by pyproj 3.8.0 with PROJ 9.8.1.

| degrees from central meridian | points | max error (m) | 99th percentile (m) | median (m) | points off by > 1 mm | round-trip check passed | domain warning |
|---|---|---|---|---|---|---|---|
| 0-3 | 8362 | 5.6e-09 | 2.8e-09 | 2.3e-10 | 0 | yes | no |
| 3-6 | 8250 | 3.7e-09 | 1.9e-09 | 2.6e-10 | 0 | yes | no |
| 6-10 | 11129 | 3.7e-09 | 2.8e-09 | 4.2e-10 | 0 | yes | no |
| 10-20 | 27725 | 4.7e-09 | 2.8e-09 | 4.8e-10 | 0 | yes | no |
| 20-30 | 27973 | 3.8e-09 | 2.3e-09 | 6.6e-10 | 0 | yes | no |
| 30-45 | 41483 | 2.1e-08 | 1.2e-08 | 1.0e-09 | 0 | yes | no |
| 45-60 | 41615 | 1.1e-05 | 5.7e-06 | 1.4e-08 | 0 | yes | no |
| 60-70 | 27669 | 4.7e-03 | 2.0e-03 | 3.9e-07 | 722 | yes | yes |
| 70-80 | 27769 | 1.3e+02 | 1.4e+01 | 3.7e-06 | 7811 | no | yes |
| 80-90 | 28025 | rejected: InputValidationError: transformation produced non-finite coordinates (outside CRS area of use?) | | | | | |

Findings:

- Within 60 degrees of the central meridian every point is within 1.1e-05 m and no check fires; UTM zones use a few degrees of this range.
- Further out, PROJ's transverse Mercator loses accuracy while its forward and inverse stay consistent, so the engine's round-trip check passes on points that are off by millimetres. The engine now also warns when points lie more than 60 degrees from a transverse Mercator central meridian (`within_transverse_mercator_accuracy_domain`), the threshold taken from this table. No band has points off by more than 1 mm without a warning or a failed check.
- Near 90 degrees PROJ returns non-finite values and the engine rejects the request.

## Variance-based sensitivity indices (`sensitivity_analysis`)

Reference values: the exact Sobol' indices of two standard test functions, with the parameter values listed by the Virtual Library of Simulation Experiments (Surjanovic & Bingham, https://www.sfu.ca/~ssurjano/): the Ishigami function (Ishigami & Homma 1990) with a = 7, b = 0.1 (Crestaux et al. 2007; Marrel et al. 2009), and the Sobol' G-function (Saltelli & Sobol' 1995) with a_i = (i - 1)/2, d = 8 (Crestaux et al. 2007) and with a_i = 6.52, d = 10 (Kucherenko et al. 2011). Both have closed-form partial variances (in `validation/sensitivity_refs.py`); recomputed by SciPy quadrature they agree with the closed forms to 2e-15. Nothing is downloaded. Each function goes to the engine as a safe expression, once per seed for seeds 1 to 20; each cell is the worst over the parameters and the seeds.

### Sobol' (`sobol`, Saltelli sampling)

`coverage` is how often the exact S1 or ST lies inside the engine's 95% bootstrap interval.

| function | settings | evaluations | runs | max error S1 | max error ST | max error S2 | widest half-interval | coverage |
|---|---|---|---|---|---|---|---|---|
| Ishigami (a = 7, b = 0.1), d = 3 | n_base = 1024, second_order = True | 8192 | 20/20 | 0.022 | 0.025 | 0.046 | 0.092 | 100% |
| G-function, a_i = (i - 1)/2, d = 8 | n_base = 1024, second_order = True | 18432 | 20/20 | 0.036 | 0.055 | 0.077 | 0.104 | 97% |
| G-function, a_i = 6.52, d = 10 | n_base = 1024, second_order = False | 12288 | 20/20 | 0.021 | 0.008 | — | 0.031 | 100% |

### Extended FAST (`fast`)

The engine runs FAST twice with independent random phases, reports the mean, and flags the result (`fast_phase_replicates_agree`, warning) when the two disagree by more than 0.01.

| function | settings | evaluations | max error S1 | max error ST | replicate spread | flagged |
|---|---|---|---|---|---|---|
| Ishigami (a = 7, b = 0.1), d = 3 | n_samples = 3000 | 18000 | 0.006 | 0.021 | 6.4e-06 to 9.2e-05 | 0/20 |
| G-function, a_i = (i - 1)/2, d = 8 | n_samples = 1000 | 16000 | 0.151 | 0.103 | 1.3e-02 to 1.6e-01 | 20/20 |
| G-function, a_i = 6.52, d = 10 | n_samples = 1000 | 20000 | 0.037 | 0.033 | 4.3e-02 to 6.2e-02 | 20/20 |

### Morris and local derivatives

- `morris` on the d = 8 G-function, 200 trajectories, 20 seeds: Spearman rank correlation between mu* and the exact total indices at least 0.976 (mean 0.995); the three most important inputs ranked exactly in 20 of 20 runs. Morris has no exact target values, so only the ranking is scored.
- `local_derivative` on the Ishigami function at x = (1.0, -0.5, 2.0): largest relative error of the gradient against the analytic one 1.0e-08.

Findings, from the rows above:

- Sobol' recovers the exact first-order and total indices within 0.036 and 0.055 on all three functions, and its bootstrap intervals cover the exact values 97% of the time or more, close to the stated 95%.
- FAST is accurate on the Ishigami function but not on the G-function, where its S1 is off by up to 0.15. Calling SALib directly without the engine's evaluation cap (d = 8 G-function, M = 4, one seed), the largest S1 error is 0.079 at N = 1001, 0.068 at N = 4001, 0.069 at N = 20001, 0.110 at N = 50001 samples per curve: it does not shrink with N, so it is not sampling error (interference between search-curve frequencies is the likely cause; this was not isolated). The engine used to report SALib's bootstrap intervals for FAST; on the G-function they were exactly zero, because the function is symmetric about the centre of each range, so every half-length bootstrap window sees the same values. The engine now reports the spread of two random-phase replicates instead, and flags every G-function run here and no Ishigami run (largest error in an unflagged run: 0.021). This is a heuristic: two replicates can agree and both be wrong.
- Building the replicates found a second problem: `ctx.rng()` returns a new generator from the request seed on every call, so the two replicates first drew the same phase. `test_fast_replicates_use_different_phases` keeps it fixed.

## Boolean satisfiability (`formal_verification.sat_solve`)

Reference: SATLIB (Hoos & Stützle 2000, https://www.cs.ubc.ca/~hoos/SATLIB/benchm.html). Labels come from the publisher: the uniform random 3-SAT sets at the phase transition are listed as all satisfiable (uf*) or all unsatisfiable (uuf*); each AIM, DUBOIS and PHOLE file states "NOTE: Satisfiable" or "Not satisfiable" in its header and each PRET file calls itself unsatisfiable (AIM file names carry the same label, and the reader requires the two to agree). The site states no licence, so the archives are not committed: `scripts/fetch_satlib.py` caches them and the run checks the hashes in `validation/reference_data/satlib/MANIFEST.json`. They are read in memory, never extracted.

Every instance runs through the engine with two solvers (cadical153, glucose4; python-sat 1.9.dev27), default settings, no time limit. A SAT answer is checked here, outside the engine, by evaluating every clause under the returned model. An UNSAT answer has no certificate: it is compared with the label and with the other solver.

| set | label | instances | solver | agree with label | SAT models verified | max s | total s |
|---|---|---|---|---|---|---|---|
| uf50-218 | SAT | 1000 | cadical153 | 1000/1000 | 1000/1000 | 0.010 | 1.4 |
| uf50-218 | SAT | 1000 | glucose4 | 1000/1000 | 1000/1000 | 0.007 | 1.5 |
| uuf50-218 | UNSAT | 1000 | cadical153 | 1000/1000 | 0/0 | 0.002 | 1.1 |
| uuf50-218 | UNSAT | 1000 | glucose4 | 1000/1000 | 0/0 | 0.003 | 1.1 |
| uf100-430 | SAT | 1000 | cadical153 | 1000/1000 | 1000/1000 | 0.015 | 4.4 |
| uf100-430 | SAT | 1000 | glucose4 | 1000/1000 | 1000/1000 | 0.015 | 3.8 |
| uuf100-430 | UNSAT | 1000 | cadical153 | 1000/1000 | 0/0 | 0.348 | 5.6 |
| uuf100-430 | UNSAT | 1000 | glucose4 | 1000/1000 | 0/0 | 0.008 | 4.0 |
| uf250-1065 | SAT | 100 | cadical153 | 100/100 | 100/100 | 4.652 | 52.2 |
| uf250-1065 | SAT | 100 | glucose4 | 100/100 | 100/100 | 4.623 | 116.7 |
| uuf250-1065 | UNSAT | 100 | cadical153 | 100/100 | 0/0 | 8.281 | 315.1 |
| uuf250-1065 | UNSAT | 100 | glucose4 | 100/100 | 0/0 | 6.614 | 289.5 |
| aim | SAT/UNSAT | 72 | cadical153 | 72/72 | 48/48 | 0.009 | 0.2 |
| aim | SAT/UNSAT | 72 | glucose4 | 72/72 | 48/48 | 0.009 | 0.2 |
| dubois | UNSAT | 13 | cadical153 | 13/13 | 0/0 | 0.003 | 0.0 |
| dubois | UNSAT | 13 | glucose4 | 13/13 | 0/0 | 0.003 | 0.0 |
| pigeon-hole | UNSAT | 5 | cadical153 | 5/5 | 0/0 | 44.622 | 48.7 |
| pigeon-hole | UNSAT | 5 | glucose4 | 5/5 | 0/0 | 102.888 | 116.3 |
| pret | UNSAT | 8 | cadical153 | 8/8 | 0/0 | 0.010 | 0.1 |
| pret | UNSAT | 8 | glucose4 | 8/8 | 0/0 | 0.006 | 0.0 |

Findings, from the rows above:

- 8596 of 8596 runs (4298 instances, 2 solvers) agree with the published label. Every satisfying assignment returned passes the independent clause check.
- Slowest: hole10 with glucose4, 103 s. The pigeon-hole formulas are exponentially hard for resolution-based solvers (Haken 1985), so hole11 and up would run for a very long time. `sat_solve` had no time limit; it now takes `time_limit_s` and also honours the request timeout and cancellation, returning UNKNOWN, for the solvers python-sat can interrupt (glucose4, maplesat, minisat22). CaDiCaL and Lingeling cannot be interrupted, so an explicit limit with them is refused, and a request timeout is enforced for them only when the job runs with process isolation (the engine says so in a warning).
- 9 SATLIB files do not match their own headers, and the reader repairs them only when the header's clause count confirms the repair: the PRET files (8) end with a lone `0`, which read strictly is an empty clause and would make them trivially unsatisfiable; it is dropped. dubois100: 202 lines lack their terminating 0; read one clause per line, as the header count implies (the strict reading gives 598 clauses). hole9 has a clause split over two lines, which is valid DIMACS and needs no repair.

## Algebraic Riccati equations (`control_systems.lqr`)

Reference values: the exact solutions X of SLICOT's Riccati benchmark collections, CAREX (continuous time; Abels & Benner, SLICOT Working Note 1999-14) and DAREX (discrete time; Abels & Benner, SLICOT Working Note 1999-16), as generated by the routines BB01AD and BB02AD of the SLICOT reference library (https://github.com/SLICOT/SLICOT-Reference, BSD-3-Clause, read at commit 5eeb845d). Only the examples for which those routines return the exact X are used. Their definitions are transcribed into `validation/carex.py` (no SLICOT file is stored here) and checked rather than trusted: built in 50-digit arithmetic (mpmath), every exact X satisfies its equation to 6e-50 relative or better, and is the stabilizing solution except where noted. The parameter values are chosen here and include each routine's default; each sweep runs in the direction in which the collection says the example gets harder. — marks examples without a parameter.

Scores are correct significant digits of the engine's S against the exact X, `-log10(||S - X||_F / ||X||_F)`, capped at 16. `unrefined` is the same engine with `refine = false`: python-control 0.10.2 `lqr`/`dlqr` (without slycot, so SciPy's Schur-based solvers). `steps` is the number of Newton steps kept; `residual` is the engine's relative Riccati residual.

| example | parameter | n | unrefined | engine | steps | residual | note |
|---|---|---|---|---|---|---|---|
| CARE 1.1 | — | 2 | 15.1 | 15.1 | 0 | 7e-16 |  |
| CARE 1.2 | — | 2 | 14.2 | 15.6 | 1 | 3e-17 |  |
| CARE 2.1 | 1 | 2 | 16.0 | 16.0 | 0 | 9e-18 |  |
| CARE 2.1 | 0.01 | 2 | 14.5 | 15.7 | 1 | 9e-17 |  |
| CARE 2.1 | 0.0001 | 2 | 12.6 | 15.8 | 1 | 7e-17 |  |
| CARE 2.1 | 1e-06 | 2 | 9.7 | 16.0 | 1 | 0e+00 |  |
| CARE 2.1 | 1e-08 | 2 | 7.8 | 15.7 | 1 | 1e-17 |  |
| CARE 2.3 | 1 | 2 | 15.4 | 15.4 | 0 | 2e-16 |  |
| CARE 2.3 | 100 | 2 | 15.1 | 15.1 | 0 | 1e-16 |  |
| CARE 2.3 | 10000 | 2 | 14.9 | 14.9 | 0 | 9e-16 |  |
| CARE 2.3 | 1e+07 | 2 | 14.4 | 16.0 | 1 | 9e-17 |  |
| CARE 2.3 | 1e+10 | 2 | 13.7 | 16.0 | 1 | 1e-16 |  |
| CARE 2.4 | 1 | 2 | 15.4 | 15.4 | 0 | 2e-16 |  |
| CARE 2.4 | 0.01 | 2 | 15.2 | 15.2 | 0 | 3e-16 |  |
| CARE 2.4 | 0.0001 | 2 | 13.4 | 13.4 | 0 | 1e-16 |  |
| CARE 2.4 | 1e-07 | 2 | 10.3 | 10.3 | 0 | 1e-16 |  |
| CARE 2.4 | 1e-09 | 2 | 10.0 | 10.0 | 0 | 1e-16 | check failed: closed_loop_stable |
| CARE 2.5 | 0 | 2 | failed | failed | — | — | refused: Q indefinite; no stabilizing solution exists |
| CARE 2.5 | 1 | 2 | failed | failed | — | — | refused: Q indefinite |
| CARE 2.5 | 10 | 2 | 15.4 | 15.4 | 0 | 3e-16 |  |
| CARE 2.5 | 100 | 2 | 15.2 | 15.2 | 0 | 3e-16 |  |
| CARE 2.6 | 1 | 3 | 15.4 | 15.4 | 0 | 2e-16 |  |
| CARE 2.6 | 100 | 3 | 11.2 | 15.6 | 1 | 1e-16 |  |
| CARE 2.6 | 10000 | 3 | 7.3 | 15.9 | 2 | 4e-17 |  |
| CARE 2.6 | 1e+07 | 3 | 1.6 | 15.9 | 4 | 7e-17 |  |
| CARE 2.6 | 1e+09 | 3 | failed | failed | — | — | LinAlgError |
| CARE 3.2 | 64 | 64 | 14.5 | 16.0 | 1 | 8e-17 |  |
| DARE 1.3 | — | 2 | 15.7 | 15.7 | 0 | 6e-17 |  |
| DARE 2.1 | 1 | 2 | 15.0 | 15.0 | 0 | 3e-16 |  |
| DARE 2.1 | 100 | 2 | 13.4 | 15.2 | 1 | 3e-16 |  |
| DARE 2.1 | 10000 | 2 | 10.7 | 12.9 | 1 | 5e-16 |  |
| DARE 2.1 | 1e+06 | 2 | 9.5 | 12.2 | 2 | 6e-16 |  |
| DARE 2.1 | 1e+08 | 2 | 6.9 | 11.0 | 1 | 1e-15 |  |
| DARE 2.3 | 1 | 2 | 15.7 | 15.7 | 0 | 1e-16 |  |
| DARE 2.3 | 100 | 2 | 14.3 | 16.0 | 1 | 0e+00 |  |
| DARE 2.3 | 10000 | 2 | 13.5 | 16.0 | 1 | 0e+00 |  |
| DARE 2.3 | 1e+06 | 2 | 15.1 | 15.1 | 0 | 4e-16 |  |
| DARE 2.3 | 1e+08 | 2 | 12.2 | 16.0 | 1 | 5e-17 |  |
| DARE 2.4 | 1 | 3 | 15.5 | 15.5 | 0 | 6e-17 |  |
| DARE 2.4 | 100 | 3 | 14.6 | 14.6 | 0 | 1e-16 |  |
| DARE 2.4 | 10000 | 3 | 13.7 | 15.1 | 1 | 6e-17 |  |
| DARE 2.4 | 1e+06 | 3 | 12.4 | 15.1 | 1 | 6e-17 |  |
| DARE 2.4 | 1e+08 | 3 | 11.8 | 14.9 | 1 | 1e-16 |  |
| DARE 2.5 | 100 | 4 | 14.1 | 14.1 | 0 | 2e-16 |  |
| DARE 2.5 | 10000 | 4 | 12.1 | 12.1 | 0 | 2e-16 |  |
| DARE 2.5 | 1e+06 | 4 | 7.9 | 10.6 | 1 | 5e-17 |  |
| DARE 2.5 | 1e+08 | 4 | 7.8 | 7.8 | 0 | 4e-16 |  |
| DARE 4.1 | 20 | 20 | 13.3 | 16.0 | 1 | 1e-28 |  |
| DARE 4.1 | 100 | 100 | 12.5 | 16.0 | 1 | 3e-27 |  |

Findings, from the rows above:

- Of 49 solves, 46 succeed; the median accuracy is 15.4 digits and the worst is 7.8 (DARE 2.5 at 1e+08). Every successful solve passes the engine's own residual and cross-solver checks.
- The run found that the Schur-based solvers alone lose accuracy on badly scaled or ill-conditioned examples. Refinement gains 2 or more digits on 17 solves (CARE 2.1 at 0.0001: 12.6 to 15.8; CARE 2.1 at 1e-06: 9.7 to 16.0; CARE 2.1 at 1e-08: 7.8 to 15.7; CARE 2.3 at 1e+10: 13.7 to 16.0; CARE 2.6 at 100: 11.2 to 15.6; CARE 2.6 at 10000: 7.3 to 15.9; CARE 2.6 at 1e+07: 1.6 to 15.9; DARE 2.1 at 10000: 10.7 to 12.9; DARE 2.1 at 1e+06: 9.5 to 12.2; DARE 2.1 at 1e+08: 6.9 to 11.0; DARE 2.3 at 10000: 13.5 to 16.0; DARE 2.3 at 1e+08: 12.2 to 16.0; DARE 2.4 at 1e+06: 12.4 to 15.1; DARE 2.4 at 1e+08: 11.8 to 14.9; DARE 2.5 at 1e+06: 7.9 to 10.6; DARE 4.1 at 20: 13.3 to 16.0; DARE 4.1 at 100: 12.5 to 16.0). Without refinement the engine's cross-check flagged 1 of these (CARE 2.6 at 1e+07); the others were wrong in the same way in both solvers and passed it. The engine now refines both solutions by Newton's method on the Riccati equation (Kleinman 1968; Hewer 1971), keeping a step only if it at least halves the residual and leaves the closed loop stable, and requires the two refined solutions to agree.
- CAREX 2.5 (Laub 1992) has an indefinite Q for small parameters, and at the default 0 no stabilizing solution. `lqr` refuses any indefinite Q: that is a documented restriction of the engine, not a failure of the solver. CAREX 2.6 at 1e9 fails in both underlying solvers with no finite solution, so there is nothing to refine.
- CAREX 2.4 at 1e-9 is solved to about 10 digits, but its exact closed loop has an eigenvalue of about -1e-9, inside the engine's stability tolerance, so `closed_loop_stable` is reported failed: a true marginal case, reported rather than hidden.
- Where the equation itself is ill conditioned (CAREX 2.4 for small parameters, DAREX 2.1 and 2.5 for large ones) refinement helps only partly or not at all: the residual reaches rounding level while the error stays well above it, as the conditioning predicts. These rows set the worst scores.

## Treatment effect on the treated: NSW job training (`causal.estimate_ate`)

Reference: the National Supported Work demonstration randomised job training, so the experimental difference in mean 1978 earnings estimates the effect on the trained men (the ATT). LaLonde (1986, *American Economic Review* 76:604) and Dehejia & Wahba (1999, *JASA* 94:1053) replaced the experimental controls with survey samples (CPS-1, PSID-1) to test non-experimental estimators. Benchmarks as published and restated by Imbens & Xu (2025, *Journal of Economic Perspectives* 39(4):173; arXiv 2406.00827): $1,794 for the Dehejia-Wahba (LDW) sample and $886 for LaLonde's male sample. The cached files give $1,794.34 and $886.30. Data: Rajeev Dehejia's copies (CC BY-NC, fetched by `scripts/fetch_nsw.py`, not committed). Covariates as in Imbens & Xu: age, education, black, hispanic, married, nodegree, re74, u74, re75, u75. Every estimate is scored against the $1,794 experimental benchmark, as in that literature.

Cells are the point estimate and the engine's 95% bootstrap interval (200 replicates, seed 1); ✗ marks an interval that excludes $1,794. Flags are the engine's own failed checks.

| sample | estimand | treated / controls | naive difference | regression adjustment | IPW | AIPW | flags |
|---|---|---|---|---|---|---|---|
| LDW experimental | ATT | 185 / 260 | 1,794 | 1,706 [454, 3,229] | 1,755 [486, 3,183] | 1,719 [394, 3,093] | — |
| LDW experimental | ATE | 185 / 260 | 1,794 | 1,583 [397, 2,942] | 1,642 [462, 3,064] | 1,572 [414, 2,936] | — |
| LDW-CPS1 | ATT | 185 / 15,992 | -8,498 | 1,133 [37, 2,338] | 1,377 [93, 2,557] | 1,489 [207, 2,721] | ipw_balance, estimators_agree |
| LDW-CPS1 | ATE | 185 / 15,992 | -8,498 | -4,259 [-11,286, 2,427] | -7,621 [-8,985, -6,252] ✗ | -4,346 [-11,371, 2,367] | overlap_adequate, ipw_balance, estimators_agree |
| LDW-PSID1 | ATT | 185 / 2,490 | -15,205 | 688 [-1,222, 2,729] | 2,796 [595, 4,327] | 3,090 [962, 4,912] | ipw_balance, estimators_agree |
| LDW-PSID1 | ATE | 185 / 2,490 | -15,205 | -8,746 [-17,672, -1,249] ✗ | -10,923 [-14,953, -6,862] ✗ | -8,216 [-16,870, -677] ✗ | overlap_adequate, ipw_balance, estimators_agree |

Findings, from the rows above:

- The engine estimated only the ATE. On the survey samples that is a different quantity (the effect averaged over survey respondents unlike the trainees) and comes out large and negative; the engine now offers `estimand = "att"` (regression adjustment on the controls, odds-weighted IPW and their doubly robust combination). Its three ATT estimates agree with a direct statsmodels computation to $2.1e-10 on all three samples.
- The propensity model was fitted with scikit-learn's lbfgs on raw covariates (earnings in dollars next to indicators) with convergence warnings suppressed. On LDW-CPS1 that fit stops at its 2000-iteration cap after 1.1 s, with propensities up to 0.050 away from the maximum-likelihood fit, and a 200-replicate bootstrap repeats it 200 times. It is now a Newton maximum-likelihood fit on standardised covariates, reports whether it converged (`propensity_model_converged`), and the slowest run above took 14.2 s.
- On the experimental sample, adjustment moves the estimate by less than its standard error, as randomisation predicts. On LDW-CPS1 the ATT estimates are 1,133 to 1,489 and every interval covers the benchmark; on LDW-PSID1 they range from 688 to 3,090. On both survey samples the engine flags the disagreement between estimators and the remaining imbalance. Imbens & Xu find the same contrast across many estimators (close to the benchmark on LDW-CPS1, widely spread on LDW-PSID1). Agreement with the benchmark is evidence about the code only together with unconfoundedness given these covariates, which cannot be tested; the engine has no overlap trimming, which Imbens & Xu use to stabilise the estimates.

## Forecasting: the M4 competition (`forecasting`)

Reference: the M4 competition (Makridakis, Spiliotis & Assimakopoulos, *International Journal of Forecasting* 34:802, 2018, and 36:54, 2020): 100,000 series in six frequencies, each with a fixed horizon. The organisers published their statistical benchmarks as R code, their accuracy in `Evaluation and Ranks.xlsx` and their forecasts series by series. All are read from the organisers' repository (github.com/Mcompetitions/M4-methods, commit 6c1067e5a571; no licence stated, so fetched by `scripts/fetch_m4.py` and not committed). Accuracy is sMAPE and MASE as the organisers define them; interval scores are MSIS and ACD (absolute difference between coverage and 95%).

### Naive and seasonal naive on all 100,000 series

The engine's `baselines` on every series, scored with the engine's own `forecast_metrics`. These benchmarks are deterministic, so each published score (three decimals) must be reproduced exactly; ✗ marks one that is not. Cells are engine / published. `forecasts` is the largest relative difference from the organisers' per-series forecasts.

| frequency | series | Naive sMAPE | sNaive sMAPE | Naive MASE | sNaive MASE | Naive MSIS | Naive ACD | forecasts | failed |
|---|---|---|---|---|---|---|---|---|---|
| Yearly | 23,000 | 16.342 / 16.342 | 16.342 / 16.342 | 3.974 / 3.974 | 3.974 / 3.974 | 56.554 / 56.554 | 0.234 / 0.234 | 5e-10 | 0 |
| Quarterly | 24,000 | 11.610 / 11.610 | 12.521 / 12.521 | 1.477 / 1.477 | 1.602 / 1.602 | 14.073 / 14.073 | 0.084 / 0.084 | 5e-10 | 0 |
| Monthly | 48,000 | 15.256 / 15.256 | 15.988 / 15.988 | 1.205 / 1.205 | 1.260 / 1.260 | 12.300 / 12.300 | 0.023 / 0.023 | 5e-10 | 0 |
| Weekly | 359 | 9.161 / 9.161 | 9.161 / 9.161 | 2.777 / 2.777 | 2.777 / 2.777 | 26.358 / 26.358 | 0.001 / 0.001 | 0e+00 | 0 |
| Daily | 4,227 | 3.045 / 3.045 | 3.045 / 3.045 | 3.278 / 3.278 | 3.278 / 3.278 | 32.552 / 32.552 | 0.021 / 0.021 | 4e-10 | 0 |
| Hourly | 414 | 43.003 / 43.003 | 13.912 / 13.912 | 11.608 / 11.608 | 1.193 / 1.193 | 71.245 / 71.245 | 0.011 / 0.011 | 0e+00 | 0 |

Every score matches. The engine's sMAPE and MASE equal the organisers' definitions, recomputed here, to 6e-14. Run time 72 s.

### Exponential smoothing, ETS and ARIMA on a sample

300 series per frequency (a fixed random sample, seed 0; ARIMA on the first 50 of them). Naive2, SES, Holt and Damped forecast a seasonally adjusted series: the organisers test for seasonality (90% autocorrelation test) and divide by classical multiplicative indices. That step is ported from their R code (`validation/m4.py`) and checked by reproducing their Naive2 forecasts: largest relative difference 5e-10. SES, Holt and Damped are the engine's `exponential_smoothing` (no seasonal term) on the adjusted series, against the organisers' R `forecast` fits; Com is their mean. ETS and ARIMA are the engine's procedures as a user would call them (ETS(A,Ad,A) and the default ARIMA order search, with the season length) against the organisers' automatic `ets` and `auto.arima`: different procedures, so the rows measure the gap. Cells are engine / official on the same series; `within 1%` is the share of series whose median relative forecast difference is under 1%; `coverage` is the engine's 95% interval coverage.

| frequency | method | series | sMAPE | MASE | within 1% | coverage |
|---|---|---|---|---|---|---|
| Yearly | Naive2 | 300 | 16.651 / 16.651 | 4.332 / 4.332 | 1.00 | — |
| Yearly | SES | 300 | 16.912 / 16.897 | 4.357 / 4.356 | 0.98 | — |
| Yearly | Holt | 300 | 15.461 / 15.088 | 3.678 / 3.590 | 0.73 | — |
| Yearly | Damped | 300 | 13.931 / 14.207 | 3.474 / 3.454 | 0.70 | — |
| Yearly | Com | 300 | 13.987 / 14.277 | 3.495 / 3.470 | 0.72 | — |
| Yearly | ETS | 300 | 13.931 / 14.874 | 3.474 / 3.671 | 0.24 | 0.69 |
| Yearly | ARIMA | 50 | 11.402 / 11.538 | 3.135 / 3.178 | 0.38 | 0.58 |
| Quarterly | Naive2 | 300 | 11.306 / 11.306 | 1.376 / 1.376 | 1.00 | — |
| Quarterly | SES | 300 | 11.015 / 11.019 | 1.340 / 1.340 | 0.99 | — |
| Quarterly | Holt | 300 | 11.439 / 11.667 | 1.155 / 1.147 | 0.81 | — |
| Quarterly | Damped | 300 | 10.404 / 10.262 | 1.133 / 1.121 | 0.93 | — |
| Quarterly | Com | 300 | 10.538 / 10.335 | 1.158 / 1.145 | 0.87 | — |
| Quarterly | ETS | 300 | 10.203 / 10.336 | 1.115 / 1.109 | 0.41 | 0.88 |
| Quarterly | ARIMA | 50 | 13.109 / 12.724 | 1.419 / 1.416 | 0.30 | 0.82 |
| Monthly | Naive2 | 300 | 13.316 / 13.316 | 1.077 / 1.077 | 1.00 | — |
| Monthly | SES | 300 | 12.489 / 12.545 | 1.035 / 1.036 | 0.98 | — |
| Monthly | Holt | 300 | 14.068 / 13.700 | 1.037 / 1.013 | 0.71 | — |
| Monthly | Damped | 300 | 12.341 / 12.198 | 0.980 / 0.978 | 0.89 | — |
| Monthly | Com | 300 | 12.440 / 12.244 | 0.978 / 0.975 | 0.79 | — |
| Monthly | ETS | 300 | 11.901 / 12.795 | 0.946 / 0.988 | 0.36 | 0.92 |
| Monthly | ARIMA | 50 | 16.168 / 13.866 | 0.868 / 0.836 | 0.34 | 0.90 |
| Weekly | Naive2 | 300 | 8.836 / 8.836 | 2.773 / 2.773 | 1.00 | — |
| Weekly | SES | 300 | 8.638 / 8.645 | 2.694 / 2.671 | 0.98 | — |
| Weekly | Holt | 300 | 9.151 / 9.308 | 2.424 / 2.410 | 0.70 | — |
| Weekly | Damped | 300 | 8.609 / 8.562 | 2.421 / 2.415 | 0.97 | — |
| Weekly | Com | 300 | 8.532 / 8.610 | 2.447 / 2.437 | 0.82 | — |
| Weekly | ETS | 300 | 8.609 / 8.458 | 2.421 / 2.570 | 0.70 | 0.94 |
| Weekly | ARIMA | 50 | 8.519 / 10.987 | 2.477 / 3.453 | 0.42 | 0.95 |
| Daily | Naive2 | 300 | 3.245 / 3.245 | 3.500 / 3.500 | 1.00 | — |
| Daily | SES | 300 | 3.243 / 3.243 | 3.502 / 3.502 | 1.00 | — |
| Daily | Holt | 300 | 3.069 / 3.133 | 3.276 / 3.307 | 0.94 | — |
| Daily | Damped | 300 | 3.149 / 3.145 | 3.412 / 3.407 | 1.00 | — |
| Daily | Com | 300 | 3.153 / 3.175 | 3.382 / 3.396 | 0.99 | — |
| Daily | ETS | 300 | 3.149 / 3.119 | 3.412 / 3.397 | 0.98 | 0.93 |
| Daily | ARIMA | 50 | 3.920 / 4.132 | 3.880 / 4.237 | 0.90 | 0.92 |
| Hourly | Naive2 | 300 | 19.189 / 19.189 | 2.295 / 2.295 | 1.00 | — |
| Hourly | SES | 300 | 18.920 / 18.920 | 2.287 / 2.287 | 1.00 | — |
| Hourly | Holt | 300 | 28.178 / 30.867 | 6.176 / 8.865 | 0.60 | — |
| Hourly | Damped | 300 | 20.182 / 20.224 | 2.862 / 2.860 | 0.96 | — |
| Hourly | Com | 300 | 22.141 / 23.000 | 3.575 / 4.369 | 0.69 | — |
| Hourly | ETS | 300 | 19.597 / 18.414 | 1.590 / 1.901 | 0.29 | 0.97 |
| Hourly | ARIMA | 50 | 28.906 / 15.435 | 7.545 / 0.960 | 0.00 | 0.97 |

Findings, from the rows above:

- Naive2 is reproduced exactly on every frequency, so the seasonal adjustment port matches the organisers'. SES forecasts are within 1% of the organisers' on 0.98–1.00 of the series per frequency, Damped on 0.70–1.00 and Holt on 0.60–0.94. The rest differ in estimation: statsmodels and R `forecast` fit the smoothing parameters and initial states with different optimisers and starting values (not traced series by series). The differences go both ways in accuracy (compare the sMAPE columns).
- The engine has no automatic ETS model selection and no Theta method, so the organisers' automatic `ets` and Theta are not reproduced; the engine's fixed ETS(A,Ad,A) is compared with `ets` instead. Its 95% intervals cover 0.69 of the yearly and 0.88 of the quarterly test values (the organisers' `ets` has ACD 0.111 and 0.018 there on all series).
- The engine's ARIMA search is non-seasonal unless `seasonal_order` is given, and its interval coverage on yearly series is 0.58. Its sMAPE is more than 10% worse than `auto.arima` on Monthly, Hourly: hourly 28.9 against 15.4 (MASE 7.55 against 0.96) and monthly 16.2 against 13.9. For seasonal data, pass `seasonal_order` or use ETS.
- Failures: none. Time on the sample: Naive2 2 s, SES 13 s, Holt 22 s, Damped 21 s, Com 0 s, ETS 173 s, ARIMA 271 s.

## Reading the results

- Low scores are reported, not hidden. NumAcc3/NumAcc4 standard deviations are limited by the binary representation of values such as 1000000.2. Wampler1-5 share one quintic design (identical x, condition number 6.4e+06 computed here); their certified residual standard deviations are 0.000000000000000, 0.000000000000000, 2360.14502379268, 236014.502379268, 23601450.2379268; for Wampler3-5, where it is nonzero, the estimate scores fall as it grows. Lanczos1's certified residual sum of squares is 1.4307867721E-25, so its standard errors sit at the limit of double precision. A start-1 fit with a low score stopped in a different local minimum from the certified one.
- Scope: these datasets validate the statistical engine's descriptive statistics, one-way ANOVA, OLS and nonlinear least squares and the probability engine's two MCMC samplers, the IVP test set problems validate `numerical.ode_solve` on stiff problems, the Netlib LP problems validate the LP path of `optimization.linear_program` and the MIPLIB instances its MILP path, and the GeographicLib test sets validate `spatial.geodesic_distance` and `coordinate_transform` (transverse Mercator); the exact indices of the Ishigami and G-functions validate `sensitivity_analysis`, and SATLIB's labelled instances validate `formal_verification.sat_solve`; SLICOT's CAREX and DAREX examples validate `control_systems.lqr`, and the NSW experimental benchmark validates `causal.estimate_ate`; the M4 competition's benchmarks validate the `forecasting` baselines, metrics and exponential smoothing. Other engines are validated against analytic solutions in their own test suites (`docs/BENCHMARK_REPORT.md`), not yet against published reference datasets.
