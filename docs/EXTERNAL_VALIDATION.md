# External validation

Generated 2026-12-16T18:54:50+00:00 by `validation/run_external_validation.py` on Linux-6.18.44-fc-v2641-x86_64-with-glibc2.39 / Python 3.12.3 (numpy 2.5.5, scipy 1.18.1, statsmodels 0.15.0).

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

## Reading the results

- Low scores are reported, not hidden. NumAcc3/NumAcc4 standard deviations are limited by the binary representation of values such as 1000000.2. Wampler1-5 share one quintic design (identical x, condition number 6.4e+06 computed here); their certified residual standard deviations are 0.000000000000000, 0.000000000000000, 2360.14502379268, 236014.502379268, 23601450.2379268; for Wampler3-5, where it is nonzero, the estimate scores fall as it grows. Lanczos1's certified residual sum of squares is 1.4307867721E-25, so its standard errors sit at the limit of double precision. A start-1 fit with a low score stopped in a different local minimum from the certified one.
- Scope: these datasets validate the statistical engine's descriptive statistics, OLS and nonlinear least squares, and the IVP test set problems validate `numerical.ode_solve` on stiff problems. Other engines are validated against analytic solutions in their own test suites (`docs/BENCHMARK_REPORT.md`), not yet against published reference datasets.
