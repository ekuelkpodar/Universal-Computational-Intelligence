# Scientific validation

UCIP's rule: a number shown to a user must come from an executed computation that has provenance,
and its uncertainty and assumptions must be stated next to it. This document describes how that is
enforced and tested.

## Validation layers

| Layer | Mechanism | Where |
|---|---|---|
| Input validation | Pydantic schema per algorithm (`extra="forbid"`), finite-value checks, size limits, safe expression parser | `core/engine.py`, `core/expressions.py`, `engines/_shared/` |
| Algorithm self-checks | Each algorithm appends named checks (`Out.check`) such as residual norms, convergence, conservation, positivity and sample-size adequacy. They roll up into `ValidationResult.state` (`passed`/`warning`/`failed`/`not_validated`) | every engine |
| Reference-solution benchmarks | One or more tests per engine compare results against analytic or published reference solutions | `tests/engines/test_*.py`, `benchmarks/run_benchmarks.py` |
| Cross-backend checks | Where two independent implementations exist (e.g. NetworkX vs igraph centrality), results are compared with `cross_check` | graph engine |
| Reproducibility | Seeded RNG (`ctx.rng()`), canonical result hashing, `reproduce`/`replay` that re-executes without cache and compares hashes | `runtime/jobs.py`, `workflows/dag.py`, `sdk/client.py` |
| Held-out validation | The discovery pipeline never evaluates on fitted data: temporal split for dynamics, random split for relationships | `discovery/pipeline.py` |
| Baselines | Every discovered model is compared with a trivial baseline (persistence or mean) and with simple regression | `discovery/pipeline.py` |
| Robustness | Support stability of sparse models under 1% noise | `discovery/pipeline.py` |
| Hypothesis governance | Evidence-typed transitions; `provisionally_supported` needs supporting evidence; `independently_replicated` needs ≥2 independent sources; there is no "proven" state | `runtime/registries.py` |

## External validation

`validation/run_external_validation.py` scores engines against published reference data with certified
values and writes `docs/EXTERNAL_VALIDATION.md`. So far this covers the statistical engine against the 58 NIST
Statistical Reference Datasets (univariate summaries, one-way ANOVA, linear and nonlinear least squares), the probability
engine's MCMC samplers against the 6 NIST StRD MCMC datasets, and the numerical
engine's `ode_solve` against six stiff problems of the Test Set for IVP Solvers, and the optimization engine's
`linear_program` against the optimal values of 41 Netlib LP problems and 55 MIPLIB 2017 instances, and the spatial
engine's `geodesic_distance` and transverse Mercator `coordinate_transform` against GeographicLib's test sets, and the
sensitivity engine against the exact Sobol' indices of the Ishigami and G-functions (closed forms, checked by
quadrature; nothing to download), and `sat_solve` against SATLIB's published satisfiability labels, and the
control engine's `lqr` against the exact solutions of SLICOT's CAREX/DAREX Riccati benchmarks (example definitions
transcribed from the BSD-3 SLICOT source and checked in 50-digit arithmetic; nothing to download), and the causal
engine's `estimate_ate` against the NSW job-training experimental benchmark (LaLonde 1986; Dehejia & Wahba 1999), and the
forecasting engine against the M4 competition's published benchmark scores and forecasts. The NIST
files are stored
unmodified with a SHA-256 manifest, and the run refuses to start if any file changed. The IVP test set files are
licensed for research use only, and the Netlib readme, the MIPLIB site and the geodesic test file state no
licence, nor does SATLIB or the M4 repository, and the NSW data are CC BY-NC, so none of them is committed: `scripts/fetch_ivp_testset.py`,
`scripts/fetch_netlib_lp.py`, `scripts/fetch_miplib.py`, `scripts/fetch_geodtest.py`, `scripts/fetch_satlib.py`,
`scripts/fetch_nsw.py` and `scripts/fetch_m4.py` cache them and check them against committed hashes,
and their tests skip when the cache is absent. Agreement is the
log relative error (correct significant digits) against the certified values. `tests/validation/` holds
floors about one digit below the measured scores. Weak cases are listed in the report, not removed.

## Benchmark principles

1. Benchmarks use analytic solutions, closed forms, or problems with known optima (e.g. the harmonic
   oscillator against `cos(ωt)`, the heat equation against `exp(-π²αt) sin(πx)`, LP optima checked
   by hand, Lotka–Volterra coefficient recovery, ABC posteriors covering the true parameters).
2. The tolerances in tests are the tolerances we claim. If a tolerance is loosened, the docs change with it.
3. Benchmark reports are produced by `benchmarks/run_benchmarks.py` on the machine that runs them.
   The repository contains no hand-typed performance numbers.
4. A failing benchmark fails CI.

## Discovery pipeline criteria

Candidate models are reported against **separate** criteria. No single confidence percentage is computed.
Scores follow a versioned scoring policy, recorded on every result (`scoring_policy`). The current
policy is `ucip.scoring/2` (`packages/ucip/src/ucip/discovery/scoring.py`):

* **Dynamics:** the training endpoint is the ODE initial condition (the *forecast origin*). It is stored
  as metadata and never scored. Candidates, the persistence baseline, residuals, metrics, plots and
  exports all use the same strictly future observations. The solver reports at the observed times
  (`ode_solve.t_eval`), and integrations that stop early, diverge or go non-finite are recorded as
  solver failures, never extrapolated.
* **Errors** are kept per state in native units. Across several states they are aggregated as the mean of
  RMSE / scale, where the scale is the training-only standard deviation (or a declared `state_scales`).
* **R²** is reported per state, about the mean of the scored observations. It is `null`, with a reason, for
  constant targets or fewer than two points.
* **Skill** versus baseline is `1 - score_model / score_baseline`, `null` with a reason when the baseline error is zero.
* **Residual dependence** is the sample autocorrelation of each state's residuals at lags 1..min(5, n/10),
  in both signs; it fails when |ρ| ≥ 0.8 at any used lag in any state. Zero residuals make it
  `inapplicable`; too few points or zero-variance lagged slices make it `unavailable`.
* Complexity (number of terms) and stability of the model support under 1% noise are also reported.

The automated status rule (`provisionally_supported` if skill > 0.5, held-out R² > 0.8, residual
dependence `passed` or `inapplicable`, and support not changed by 1% noise) is a screening heuristic.
A missing or unavailable diagnostic never counts as a pass. The rule is documented as such in every
report, and every report states that independent replication is required.

Policy `ucip.scoring/1` (before December 2026) scored the forecast origin as a held-out point and
averaged lag-1 autocorrelation across states. Records scored that way are labelled
`ucip.scoring/1`. `ucip rescore-investigations` (dry run by default, `--apply` to write) replays them
into linked corrected records where the full held-out evidence is stored. It never edits the original
metrics or hypothesis statuses. See `docs/implementation/UCIP_PROGRESS.md` for the conclusions that changed.

## What UCIP does not do

* It does not mark hypotheses as proven or true.
* It does not fabricate citations: literature is recorded only as supplied by the user and labelled unverified.
* It does not infer causation from fit quality. Causal claims go through the Causal Engine, which
  separates discovery, identification and estimation and reports refutation and sensitivity analyses.
* It does not present a planned or optional capability as executed: PLANNED algorithms refuse to
  run, and algorithms with missing optional backends report `available: false` with the missing package names.

## Running validation

```bash
pytest tests/engines -q                      # reference-solution tests per engine
python benchmarks/run_benchmarks.py --output benchmark-report.md
pytest tests/integration -q                  # cross-engine workflows, domains, discovery, research
python scripts/fetch_ivp_testset.py          # optional: cache the IVP test set files
python scripts/fetch_netlib_lp.py            # optional: cache the Netlib LP files
python scripts/fetch_miplib.py               # optional: cache the MIPLIB 2017 instances
python scripts/fetch_geodtest.py             # optional: cache GeographicLib's geodesic and TM test sets
pytest tests/validation -q                   # NIST StRD and IVP test set comparisons
python validation/run_external_validation.py # regenerates docs/EXTERNAL_VALIDATION.md
```
