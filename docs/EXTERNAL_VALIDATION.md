# External validation

Generated 2026-12-16T23:10:14+00:00 by `validation/run_external_validation.py` on Linux-6.18.44-fc-v2641-x86_64-with-glibc2.39 / Python 3.12.3 (numpy 2.5.5, scipy 1.18.1, statsmodels 0.15.0).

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
| AGG | 488 × 615 | 2862 | -3.59917672866e+07 | 10.9 |  |  | 3e-10 | 0.01 |
| AGG2 | 516 × 758 | 4740 | -2.02392523560e+07 | 11.0 |  |  | 6e-11 | 0.02 |
| AGG3 | 516 × 758 | 4756 | 1.03121159351e+07 | 11.0 |  |  | 1e-10 | 0.02 |
| BANDM | 305 × 472 | 2494 | -1.58628018450e+02 | 11.0 |  |  | 9e-13 | 0.01 |
| BEACONFD | 173 × 295 | 3408 | 3.35924858072e+04 | 11.0 |  |  | 8e-12 | 0.01 |
| BLEND | 74 × 114 | 522 | -3.08121498458e+01 | 11.0 |  |  | 1e-13 | 0.00 |
| BORE3D | 233 × 334 | 1448 | 1.37308039421e+03 | 11.0 |  |  | 2e-13 | 0.01 |
| BRANDY | 220 × 303 | 2202 | 1.51850989649e+03 | 11.0 |  |  | 7e-13 | 0.01 |
| CAPRI | 271 × 482 | 1896 | 2.69001291377e+03 | 10.9 |  |  | 7e-13 | 0.01 |
| DEGEN2 | 444 × 757 | 4201 | -1.43517800000e+03 | 11.0 |  |  | 4e-15 | 0.02 |
| E226 | 223 × 472 | 2768 | -1.87519290664e+01 | 10.7 |  |  | 8e-14 | 0.01 |
| ETAMACRO | 400 × 816 | 2537 | -7.55715233301e+02 | 7.7 | 10.0 | 7.8 | 2e-12 | 0.02 |
| FFFFF800 | 524 × 1028 | 6401 | 5.55679564817e+05 | 7.1 | 11.0 | 7.5 | 2e-11 | 0.03 |
| FINNIS | 497 × 1064 | 2760 | 1.72791065596e+05 | 6.2 |  |  | 2e-12 | 0.02 |
| GROW15 | 300 × 645 | 5620 | -1.06870941294e+08 | 10.5 |  |  | 5e-09 | 0.04 |
| GROW22 | 440 × 946 | 8252 | -1.60834336483e+08 | 10.8 |  |  | 4e-09 | 0.08 |
| GROW7 | 140 × 301 | 2612 | -4.77878118147e+07 | 11.0 |  |  | 4e-09 | 0.02 |
| ISRAEL | 174 × 316 | 2443 | -8.96644821863e+05 | 11.0 |  |  | 5e-10 | 0.01 |
| KB2 | 43 × 68 | 313 | -1.74990012991e+03 | 11.0 |  |  | 2e-12 | 0.00 |
| LOTFI | 153 × 366 | 1136 | -2.52647060619e+01 | 11.0 |  |  | 9e-10 | 0.01 |
| PILOT4 | 410 × 1123 | 5264 | -2.58113925888e+03 | 8.7 | 11.0 | 8.9 | 2e-09 | 0.04 |
| RECIPE | 91 × 204 | 687 | -2.66616000000e+02 | 11.0 |  |  | 0e+00 | 0.00 |
| SC105 | 105 × 163 | 340 | -5.22020612117e+01 | 11.0 |  |  | 8e-13 | 0.00 |
| SC205 | 205 × 317 | 665 | -5.22020612117e+01 | 11.0 |  |  | 9e-12 | 0.01 |
| SC50A | 50 × 78 | 160 | -6.45750770586e+01 | 11.0 |  |  | 6e-14 | 0.00 |
| SC50B | 50 × 78 | 148 | -7.00000000000e+01 | 11.0 |  |  | 6e-14 | 0.00 |
| SCAGR25 | 471 × 671 | 1725 | -1.47534330608e+07 | 10.8 |  |  | 2e-12 | 0.01 |
| SCAGR7 | 129 × 185 | 465 | -2.33138982433e+06 | 6.6 | 10.9 | 7.5 | 1e-12 | 0.00 |
| SCFXM1 | 330 × 600 | 2732 | 1.84167590283e+04 | 10.7 |  |  | 5e-12 | 0.01 |
| SCFXM2 | 660 × 1200 | 5469 | 3.66602615650e+04 | 11.0 |  |  | 5e-12 | 0.03 |
| SCORPION | 388 × 466 | 1534 | 1.87812482274e+03 | 10.7 |  |  | 3e-16 | 0.01 |
| SCSD1 | 77 × 760 | 2388 | 8.66666667433e+00 | 11.0 |  |  | 2e-16 | 0.01 |
| SCTAP1 | 300 × 660 | 1872 | 1.41225000000e+03 | 11.0 |  |  | 6e-15 | 0.01 |
| SHARE1B | 117 × 253 | 1179 | -7.65893185792e+04 | 11.0 |  |  | 3e-10 | 0.01 |
| SHARE2B | 96 × 162 | 777 | -4.15732240741e+02 | 11.0 |  |  | 9e-13 | 0.01 |
| STAIR | 356 × 614 | 4003 | -2.51266951193e+02 | 10.9 |  |  | 6e-12 | 0.02 |
| STOCFOR1 | 117 × 165 | 501 | -4.11319762194e+04 | 11.0 |  |  | 7e-15 | 0.00 |
| TUFF | 333 × 628 | 4561 | 2.92147765094e-01 | 10.9 |  |  | 9e-13 | 0.02 |
| VTP.BASE | 198 × 346 | 1051 | 1.29831462461e+05 | 11.0 |  |  | 2e-11 | 0.01 |

Findings: 40 of 41 problems agree with at least one of the readme's values to 10 or more digits. Below 10: FINNIS (6.2). FINNIS has only the MINOS (VAX) value; HiGHS interior point gives c'x = 1.72791065596e+05, 11.0 digits from the simplex answer above, so the two HiGHS methods agree with each other but not with MINOS; this is an open discrepancy (no independent third value here).

## Mixed-integer linear programming (`optimization.linear_program`, MILP)

Reference optima: the `=opt=` entries of MIPLIB 2017's `miplib2017-v38.solu` (Gleixner et al. 2021, *Mathematical Programming Computation* 13:443-490, https://miplib.zib.de/). Instances: every one in the collection that the MIPLIB site marks "easy" with at most 500 variables and 5000 nonzeros and a proven optimum, 55 in all, chosen by that rule before any was solved here. The site states no licence, so the files are not committed: `scripts/fetch_miplib.py` caches them and the run checks the hashes in `validation/reference_data/miplib/MANIFEST.json`.

`validation/miplib.py` reads the MPS files (tokens and `float` only; it refuses sections and bound types it does not handle). Its variable, binary, integer, continuous, constraint and nonzero counts equal the published ones for 55 of 55 instances. Each instance gets a 60 s limit in HiGHS (through SciPy), default settings, one run. `LRE` is the agreement of the objective found with the published optimum, capped at 9 digits or, for decimal values, at the digits the .solu file prints. Variables are listed as total (binary/integer/continuous).

| instance | variables | constraints | nonzeros | published optimum | objective found | LRE | proven bound | gap | status | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| noswot | 128 (75/25/28) | 182 | 735 | -41.00000885 | -41 | 6.7 | -43 | 4.9e-02 | time limit | 60.0 |
| gen-ip002 | 41 (0/41/0) | 24 | 922 | -4783.733392 | -4766.444749 | 2.4 | -4829.596673 | 1.3e-02 | time limit | 60.0 |
| gen-ip021 | 35 (0/35/0) | 28 | 945 | 2361.45419519 | 2362.76315 | 3.3 | 2339.517297 | 9.8e-03 | time limit | 60.0 |
| gen-ip036 | 29 (0/29/0) | 46 | 1303 | -4606.67961 | -4603.699211 | 3.2 | -4624.576706 | 4.5e-03 | time limit | 60.0 |
| gen-ip054 | 30 (0/30/0) | 27 | 532 | 6840.96564179 | 6870.286191 | 2.4 | 6775.217679 | 1.4e-02 | time limit | 60.0 |
| gen-ip016 | 28 (0/28/0) | 24 | 672 | -9476.155197 | -9454.815985 | 2.6 | -9503.76042 | 5.2e-03 | time limit | 60.0 |
| pk1 | 86 (55/0/31) | 45 | 915 | 11 | 14 | 0.6 | 2.268760168 | 8.4e-01 | time limit | 60.0 |
| neos-1425699 | 105 (5/80/20) | 89 | 430 | 3179698976.996124 | 3179698977 | 9.0 | 3179698977 | 0.0e+00 | optimal | 0.1 |
| blend2 | 353 (239/25/89) | 274 | 1409 | 7.598985 | 7.598985 | 7.0 | 7.598985 | 0.0e+00 | optimal | 2.6 |
| gr4x6 | 48 (24/0/24) | 34 | 96 | 202.3499999999979 | 202.35 | 9.0 | 202.35 | 0.0e+00 | optimal | 0.0 |
| enlight8 | 128 (64/64/0) | 64 | 352 | 27 | 27 | 9.0 | 27 | 0.0e+00 | optimal | 2.5 |
| p0201 | 201 (201/0/0) | 133 | 1923 | 7614.999999999997 | 7615 | 9.0 | 7615 | 0.0e+00 | optimal | 0.6 |
| nsa | 388 (36/0/352) | 1297 | 4204 | 120 | 126 | 1.3 | 95.05040338 | 2.5e-01 | time limit | 60.0 |
| markshare1 | 62 (50/0/12) | 6 | 312 | 0.9999999999990905 | 25 | -1.4 | 0 | 1.0e+00 | time limit | 60.0 |
| mas74 | 151 (150/0/1) | 13 | 1706 | 11801.18572 | 12121.39523 | 1.6 | 10776.03919 | 1.1e-01 | time limit | 60.0 |
| markshare_4_0 | 34 (30/0/4) | 4 | 123 | 1 | 1 | 9.0 | 1 | 0.0e+00 | optimal | 54.2 |
| nexp-50-20-1-1 | 490 (245/0/245) | 540 | 1225 | 28.99999999999999 | 29 | 9.0 | 29 | 0.0e+00 | optimal | 0.1 |
| k16x240b | 480 (240/0/240) | 256 | 960 | 11392.99999884458 | 11666 | 1.6 | 10422.94619 | 1.1e-01 | time limit | 60.0 |
| 22433 | 429 (231/0/198) | 198 | 3408 | 21477 | 21477 | 9.0 | 21477 | 0.0e+00 | optimal | 2.0 |
| neos-1430701 | 312 (156/0/156) | 668 | 2868 | -77.00000000000182 | -77 | 9.0 | -77 | 0.0e+00 | optimal | 23.4 |
| mas76 | 151 (150/0/1) | 12 | 1640 | 40005.05398999999 | 40005.05414 | 8.4 | 39388.48713 | 1.5e-02 | time limit | 60.0 |
| gt2 | 188 (24/164/0) | 29 | 376 | 21165.99999999978 | 21166 | 9.0 | 21166 | 0.0e+00 | optimal | 0.1 |
| 23588 | 368 (231/0/137) | 137 | 3701 | 8089.999999999998 | 8090 | 9.0 | 8090 | 0.0e+00 | optimal | 8.5 |
| ran13x13 | 338 (169/0/169) | 195 | 676 | 3252 | 3252 | 9.0 | 3252 | 0.0e+00 | optimal | 10.7 |
| rlp1 | 461 (450/0/11) | 68 | 836 | 14.99999999990919 | 15 | 9.0 | 15 | 0.0e+00 | optimal | 0.5 |
| neos5 | 63 (53/0/10) | 63 | 2016 | 15 | 15 | 9.0 | 14.26754386 | 4.9e-02 | time limit | 60.0 |
| flugpl | 18 (0/11/7) | 18 | 46 | 1201500 | 1201500 | 9.0 | 1201500 | 0.0e+00 | optimal | 0.1 |
| enlight_hard | 200 (100/100/0) | 100 | 560 | 37 | 37 | 9.0 | 37 | 0.0e+00 | optimal | 15.1 |
| timtab1CUTS | 397 (77/94/226) | 371 | 1742 | 764771.9999997859 | 764772 | 9.0 | 764771.9753 | 3.2e-08 | optimal | 50.0 |
| beavma | 390 (195/0/195) | 372 | 975 | 383285 | 383285 | 9.0 | 383285 | 0.0e+00 | optimal | 0.3 |
| markshare_5_0 | 45 (40/0/5) | 5 | 203 | 1 | 9 | -0.9 | 0 | 1.0e+00 | time limit | 60.0 |
| neos-3611447-jijia | 472 (85/0/387) | 377 | 1145 | 107 | 107 | 9.0 | 107 | 0.0e+00 | optimal | 1.4 |
| neos-3046601-motu | 308 (272/17/19) | 563 | 1430 | 1459 | 1477 | 1.9 | 342 | 7.7e-01 | time limit | 60.0 |
| neos-3611689-kaihu | 421 (88/0/333) | 323 | 1014 | 119 | 119 | 9.0 | 119 | 0.0e+00 | optimal | 1.4 |
| neos-3610040-iskar | 430 (85/0/345) | 335 | 1023 | 37 | 37 | 9.0 | 37 | 0.0e+00 | optimal | 1.3 |
| neos-5192052-neckar | 180 (24/0/156) | 57 | 545 | -11670000 | -11670000 | 9.0 | -11670000 | 0.0e+00 | optimal | 0.0 |
| neos-5140963-mincio | 196 (183/0/13) | 184 | 834 | 14393 | 14412 | 2.9 | 11254 | 2.2e-01 | time limit | 60.0 |
| neos-3046615-murg | 274 (240/16/18) | 498 | 1266 | 1600 | 1602 | 2.9 | 370 | 7.7e-01 | time limit | 60.0 |
| neos-3754480-nidda | 253 (50/0/203) | 402 | 1488 | 12939.7540104743 | 14632.43063 | 0.9 | -787035.4844 | 5.5e+01 | time limit | 60.0 |
| neos16 | 377 (336/41/0) | 1018 | 2801 | 446 | 446 | 9.0 | 432 | 3.1e-02 | time limit | 60.0 |
| b-ball | 100 (88/0/12) | 30 | 209 | -1.50000000000001 | -1.500001 | 6.2 | -1.500001 | 0.0e+00 | optimal | 0.1 |
| mad | 220 (200/0/20) | 51 | 2808 | 0.0268 | 0.1712 | -0.7 | 0 | 1.0e+00 | time limit | 60.0 |
| bppc8-02 | 232 (229/1/2) | 59 | 4387 | 506.9999999999998 | 507 | 9.0 | 507 | 0.0e+00 | optimal | 0.4 |
| glass4 | 322 (302/0/20) | 396 | 1815 | 1200012599.972384 | 1833350367 | 0.3 | 847746867.7 | 5.4e-01 | time limit | 60.0 |
| supportcase16 | 319 (319/0/0) | 130 | 1076 | 288 | 288 | 9.0 | 288 | 0.0e+00 | optimal | 0.0 |
| supportcase14 | 304 (304/0/0) | 234 | 1129 | 288 | 288 | 9.0 | 288 | 0.0e+00 | optimal | 0.1 |
| supportcase26 | 436 (396/0/40) | 870 | 2492 | 1745.123813 | 1757.862816 | 2.1 | 1467.472785 | 1.7e-01 | time limit | 60.0 |
| f2gap40400 | 400 (400/0/0) | 40 | 800 | 20771.99999999983 | 20772 | 9.0 | 20772 | 0.0e+00 | optimal | 0.0 |
| graphdraw-domain | 254 (180/20/54) | 865 | 2600 | 19685.99997550038 | 20283 | 1.5 | 14012.81658 | 3.1e-01 | time limit | 60.0 |
| graphdraw-gemcutter | 166 (112/16/38) | 474 | 1420 | 7118.5 | 7118.5 | 5.0 | 5309.729353 | 2.5e-01 | time limit | 60.0 |
| gsvm2rl3 | 241 (60/0/181) | 180 | 4020 | 0.33652753 | 0.336527534 | 7.9 | 0.336527534 | 0.0e+00 | optimal | 10.2 |
| timtab1 | 397 (77/94/226) | 171 | 829 | 764771.99999978 | 764772 | 9.0 | 701732.5113 | 8.2e-02 | time limit | 60.0 |
| ej | 3 (0/3/0) | 1 | 3 | 25508 | 25508 | 9.0 | 1049 | 9.6e-01 | time limit | 60.0 |
| assign1-5-8 | 156 (130/0/26) | 161 | 3720 | 211.999999999998 | 212 | 9.0 | 197 | 7.1e-02 | time limit | 60.0 |
| control30-3-2-3 | 332 (90/0/242) | 512 | 1472 | -17.25658927192 | 2.99721964 | -0.1 | -6526067.44 | 2.2e+06 | time limit | 60.0 |

Findings, from the rows above:

- 27 of 55 instances are solved to proven optimality within 60 s, and every one of them agrees with the published optimum (LRE 6.2 to 9.0). Below the cap: b-ball (6.2).
- 28 stop at the time limit; 7 of them already hold an incumbent equal to the published optimum to 6 or more digits but have not proven it. Small size does not mean easy: gen-ip002 (41 variables, 24 constraints), gen-ip021 (35 variables, 28 constraints), gen-ip036 (29 variables, 46 constraints), gen-ip054 (30 variables, 27 constraints), gen-ip016 (28 variables, 24 constraints), pk1 (86 variables, 45 constraints), markshare1 (62 variables, 6 constraints), neos5 (63 variables, 63 constraints), markshare_5_0 (45 variables, 5 constraints), ej (3 variables, 1 constraints) are not closed in that time.
- Consistency: in 55 of 55 runs the incumbent is no better than the published optimum and the proven lower bound no higher, within 1e-6 relative. A wrong model read from the MPS file, or a solver bug, would show up here as a bound above the optimum or a feasible point below it.
- b-ball: the objective found lies below the published optimum by about 1e-6 relative, with a constraint violation of the same size; this is HiGHS's default feasibility tolerance, not a better solution.
- Scope: one open-source solver at default settings with a short limit, on small instances. This checks that the engine passes models to HiGHS correctly and reports what HiGHS returns; it is not a solver benchmark.

## Reading the results

- Low scores are reported, not hidden. NumAcc3/NumAcc4 standard deviations are limited by the binary representation of values such as 1000000.2. Wampler1-5 share one quintic design (identical x, condition number 6.4e+06 computed here); their certified residual standard deviations are 0.000000000000000, 0.000000000000000, 2360.14502379268, 236014.502379268, 23601450.2379268; for Wampler3-5, where it is nonzero, the estimate scores fall as it grows. Lanczos1's certified residual sum of squares is 1.4307867721E-25, so its standard errors sit at the limit of double precision. A start-1 fit with a low score stopped in a different local minimum from the certified one.
- Scope: these datasets validate the statistical engine's descriptive statistics, one-way ANOVA, OLS and nonlinear least squares, the IVP test set problems validate `numerical.ode_solve` on stiff problems, the Netlib LP problems validate the LP path of `optimization.linear_program` and the MIPLIB instances its MILP path. Other engines are validated against analytic solutions in their own test suites (`docs/BENCHMARK_REPORT.md`), not yet against published reference datasets.
