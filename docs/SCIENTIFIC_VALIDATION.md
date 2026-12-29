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

### Evaluation plan and nested selection (`ucip.nested-selection/1`)

Before anything is fitted, the pipeline stores an immutable **evaluation plan**
(`packages/ucip/src/ucip/evaluation/plan.py`). It records the dataset digest, keys, targets, allowed features,
the candidate families and budget, the split scheme, the preprocessing policy, the baseline, metrics, required
checks and decision rule. It also stores the **split assignment**. Splits are temporal (rolling origin, or
elapsed time for irregular sampling, with an optional gap), grouped by a declared entity key, or iid. An iid
split needs a recorded justification. Stored splits are re-validated: overlapping rows or entities,
inner folds that touch the outer test, time-order or gap violations, target or target-derived features, and
features known only after the prediction time raise `LeakageError`.

Candidate *configurations* (SINDy / weak SINDy degree × threshold, DMD; symbolic-regression complexity levels
and OLS) are scored on inner validation folds inside the outer-training rows. The best `max_outer_candidates`
are frozen with their configuration digests, refitted on all outer-training rows, and evaluated **once** on
the outer test. Profiling, structure and pattern stages, scales, divergence bounds and preprocessing see
outer-training rows only. Every outer-test access is audited: the first evaluation of a split is
`confirmatory`, and any later one of the same data and split is `exploratory`. DMD candidates are forecast from
the origin like ODE candidates (`dmd.forecast_initial_state`, `forecast_times`).

### Promotion policies (`ucip.promotion.dynamics/1`, `ucip.promotion.relationship/1`)

Each check evaluates to `passed`, `failed`, `unavailable` or `inapplicable` (with a rationale)
(`packages/ucip/src/ucip/evaluation/policy.py`). A candidate is `provisionally_supported` only if every
mandatory check is `passed` or `inapplicable`. A failed check with skill ≤ 0 gives `contradicted`. Any other
failure or missing evidence gives `inconclusive`, and the blocking checks are listed. A candidate that could
not be simulated or evaluated is `not_evaluated`: a numerical failure is not evidence against the model.

| Check | Dynamics | Relationship | Rule |
|---|---|---|---|
| simulation_completed | mandatory | – | integrates over the whole outer test |
| outer_skill | mandatory | mandatory | skill vs baseline > 0.5 |
| outer_r2 | mandatory | mandatory | R² > 0.8 |
| residual_dependence | mandatory | – | as above; inapplicable where a state's residual RMS is < 0.1% of its training scale |
| perturbation_stability | mandatory | – | refit on 1%-noise training data keeps the support |
| ensemble_support | mandatory | – | `ensemble_sindy` (30 block-bootstrap/noise members, same regression settings as the method): every candidate term in ≥ 60% of members, and no excluded term with a median contribution ≥ 2% of the derivative RMS |
| domain_valid | mandatory | mandatory | finite at every observed training state / outer-test row |
| distinct_from_alternatives | mandatory | mandatory | no non-nested form within 10% on the outer test; no simpler nested form within 10% (parsimony) |
| not_dominated | mandatory | mandatory | no frozen candidate more than 10% better |
| identifiability | advisory | – | Fisher-information rank and conditioning from calibration (local) |
| inner_outer_consistency | advisory | advisory | outer score < 3 × inner score |

DMD candidates mark the support-based checks `inapplicable` with a rationale. These thresholds are screening
heuristics. Their behaviour is measured by the calibration study
(`docs/validation/discovery_calibration/REPORT.md`, generated by `experiments/discovery_calibration/run.py`),
which reports false-discovery, true-support recovery and out-of-library promotion rates with Wilson and
Clopper–Pearson intervals. Two results from that study matter for interpretation. The policies promote
predictively adequate models of laws *outside* the library: an exponential relationship approximated by a
polynomial was promoted in 8 of 8 runs. On a 1%-noise Lotka–Volterra family, they promoted a wrong support in
2 of 8 runs. Promotion therefore says "this model forecasts the held-out data well and passed these checks",
not "this is the mechanism".

`independently_replicated` is reachable only through `replicate` (`POST /api/v1/discovery/runs/{id}/replicate`,
`UCIP.replicate`). It evaluates the frozen promoted model, with no refitting, on a different dataset (an
identical content digest is refused). The submitter's statement of how the data were collected
independently is recorded verbatim, because UCIP cannot verify independence.

Policy `ucip.scoring/1` (before December 2026) scored the forecast origin as a held-out point and
averaged lag-1 autocorrelation across states. Records scored that way are labelled
`ucip.scoring/1`. `ucip rescore-investigations` (dry run by default, `--apply` to write) replays them
into linked corrected records where the full held-out evidence is stored. It never edits the original
metrics or hypothesis statuses. See `docs/implementation/UCIP_PROGRESS.md` for the conclusions that changed.

### Auditable replay (`ucip.compare/1`, `ucip.evidence-chain/1`, `ucip.chain-replay/1`)

Every claim an investigation registers has an evidence chain: claim → supporting and contradicting
evidence → validation (scoring and promotion policy, blocking checks) → outer-test prediction (the
simulation job; the baseline is computed in-process) → model fit and calibration jobs → preprocessing →
evaluation plan and split digest → dataset revision (content digest, licence, units). Each job link carries
its environment, implementation fingerprint, input hash, seed (`None` stays distinct from 0), approvals,
warnings and artifact digests. The access check runs on every linked record. A denied link withholds its
content and marks the chain incomplete (`GET /api/v1/discovery/runs/{id}/evidence-chains`).

Replay (`POST /api/v1/discovery/runs/{id}/replay`, and the research orchestrator's reproducibility
auditor) walks chains in claim priority order. For each chain it re-runs, with the cache off, the jobs the
prediction depends on, within a rerun budget. Claims the budget cannot cover are listed as `uncovered`.
Jobs that cannot be rerun (failed, missing, access denied, or needing an approval, which a replay never
inherits) are listed under `skipped` with the cause. A chain passes only if every required job reran,
compared `exact` or `numerically_equivalent`, and was an independent execution.

One comparator serves job, research and workflow replay. It requires both executions to have succeeded
with outputs. It then reports separately: environment match, exact content match, numerical agreement,
statistical agreement and independent replication. Structure is compared before any tolerance: keys,
shapes, coordinate-label order, units and finite masks. Mapping key order is ignored, because PostgreSQL
JSONB reorders keys. Declared eigenpairs are compared through projectors onto each cluster of repeated
eigenvalues. Declared stochastic outputs use a prespecified two-sample KS test plus a standardised
mean-difference limit. Artifact references compare by content digest, never by id or storage URI. Two
unresolvable digests never compare equal. A cache hit can never count as an independent rerun.

The job cache key now also covers the implementation fingerprint (engine module and algorithm source),
dependency versions, backend, precision, the scientific policies in force, and the authorised scope
(owner, project). A hit is served only to the same owner and project. It records `produced_by` (the
original producing run).

`ucip bundle-export INV OUT` (or `GET /api/v1/discovery/runs/{id}/bundle`) writes a portable bundle: RO-Crate
1.1 metadata structured after the Process Run Crate profile 0.5, the investigation, evidence chains, plan,
the referenced jobs, the full-resolution evidence, a sha256 manifest and a standard-library-only
`verify.py`. Dataset bytes are included only on request, and only when the dataset declares a licence.
`python -I verify.py . --deep` checks the crate, the manifest, the file entities and the chain references
offline. If `ucip` is importable it also re-derives every held-out score from the evidence bytes;
otherwise it reports that check as skipped. The Workflow Run Crate profile is not claimed. The gaps are
listed in the bundle's README and in `ucip.evidence.bundle.PROFILE_GAPS`.

### Graph spectra and graph capabilities (M4)

`graph.spectral_analysis` has three modes. `dense` computes the exact full spectrum (LAPACK `eigh`). `partial`
computes the requested ends with ARPACK (`eigsh`) on a sparse CSR operator and never forms a dense matrix.
`auto` chooses dense up to `DENSE_AUTO_MAX_N` nodes and partial above it. The threshold comes from the measured
crossover in `docs/validation/graph_spectral/REPORT.md`. If an `auto` partial solve does not converge and the
graph is small enough, it is recomputed densely, and the switch is recorded (`escalated_from`). An explicit
`partial` request is never changed. Before any allocation, a request is refused when:

* its memory estimate exceeds `memory_budget_mb`;
* it asks for dense mode above 12 000 nodes;
* it asks for partial mode with `2k + 2 >= n`.

Each eigenpair reports its residual. Every solver call reports convergence, tolerance, iteration cap and seed. A
nonconverged end gives a failed check and a warning; nothing is silently replaced.

Partial mode handles the difficult spectra as follows:

* **Repeated eigenvalues.** Multiplicities are verified by deflation: the solver repeats with the found
  vectors projected out until the next eigenvalue is separated.
* **Disconnected graphs.** These are solved per component. Isolates are solved analytically, small components
  densely.
* **Smallest Laplacian eigenvalues.** These use shift-invert at a small negative shift.

Other rules:

* Component counts come from a direct traversal of the nonzero pattern, not from counting near-zero
  eigenvalues. The spectral count is reported alongside as a check.
* Directed input is refused by default. `symmetrize_sum` and `symmetrize_mean` must be chosen explicitly and
  produce a warning.
* Negative weights are refused unless `signed_policy` is `signed` (signed Laplacian) or `absolute`.
* Largest magnitude and largest algebraic are separate outputs.
* Graph energy is reported only for an exact full spectrum. Partial mode returns `null` with a note.
* A Fiedler vector is reported with its multiplicity and gap. On a disconnected graph it is labelled as a
  component indicator, and a non-unique one gives a warning.

`tests/engines/test_graph_spectral.py` compares partial against dense on small fixtures by eigenvalues and by
eigenspace projectors. It also checks invariance under relabelling.

Twenty-four further capabilities each map to one registered operation (`ucip.engines._shared.capabilities`,
rendered in `docs/validation/graph_capabilities.md`). Each has a typed input model, a reference case with a
known answer, a failure case, a complexity limit and an example. All of these are run by
`tests/engines/test_graph_capabilities.py`.

* `automorphisms` reports exact orbits, each pair tested by VF2. `color_refinement` reports 1-WL classes, which
  are labelled approximate. The Frucht graph shows the difference: one refinement class, but 12 orbits and a
  trivial automorphism group.
* `spectral_drift` and `structural_change_report` compare an observed change with a degree-preserving
  rewiring of the earlier snapshot. The null uses as many swaps as there were edge edits, so it accounts for
  both size and degree.
* `eigenspace_change` requires identical node sets, aligned by identifier.
* Normalised-Laplacian spectra, which lie in [0, 2] for any n, make drift comparable across sizes.
* The anomaly capability matrix lists 20 dimensions: 11 scored from topology, 6 mapped to operations that need
  other observations, and 3 unsupported (causal structure, function, systemic coupling). The reason for the
  unsupported three: topology alone cannot establish them.

### Flagship study: structural change as early warning (M5)

**Question.** Can structural change warn of simulated service loss earlier than traffic or degree thresholds, at
the same false-alarm budget?

**Data.** `ucip.studies.structural_change` generates synthetic modular dependency networks. They have:

* supply and demand nodes, and redundant links between modules;
* daily benign churn and weekly seasonal traffic;
* 3 % of observations missing;
* separate event and ingestion times (up to one day of delay).

Each changed run has one labelled change (path removal, a shared dependency, or load concentration) followed by
one stress 3–8 days later. Each changed run is paired with a matched control: same network, seed and stress,
and a benign change of the same edit size. Change labels and later impact labels are stored apart from the
observations, and detectors never receive them. A test checks that rewriting every observation ingested after a
decision day, and poisoning the labels, leaves that day's scores unchanged.

**Splits.** The study holds out graph families, seeds and the later window at once. Thresholds are calibrated
on the calibration split to 0.05 false alarms per monitored day, then frozen under a digest before test scores
are computed.

**Protocol.** These rules are fixed in `EvalProtocol` before evaluation:

* A day alerts when |score| exceeds the threshold.
* Consecutive alert days form one episode, and the first day of an episode counts.
* A warning is an episode that starts in [onset − 10 days, onset).
* A miss is reported, and its lead time is not imputed.
* Every alerted day outside an event window is one false alarm.

The last rule closes a loophole found during this work. With episode-level counting, a constant alarm met the
budget, and three detectors produced identical, meaningless rows. `test_constant_alarm_cannot_meet_the_budget`
now guards it.

**Detectors.** Baselines: persistence, traffic, degree, and the existing OddBall. Structural: spectral drift,
role change, community drift and redundancy loss. Combined: the maximum of the structural scores. Ablations drop
one structural member at a time.

**Statistics.** Intervals are bootstrapped over independent runs. The comparison with the best baseline is a
paired bootstrap over events. A post hoc table re-sets thresholds on the test split, as a diagnostic of
calibration shift; it is not a deployable result.

**Policies.** Simulated recovery policies run on the same runs and seeds with the same per-day edit cap: no
action, reactive repair and alert-triggered reinforcement. Their outcomes are reported separately from detector
performance. Temporal link prediction is optional and was skipped explicitly: no licensed TGB copy is available
offline, and no download was attempted.

**Outcome.** On the generated data, structural change did not beat the best baseline at the calibrated budget (traffic or
degree in the small study, traffic in the large one):

* small study: 6 test events, paired recall difference −0.33, 95 % CI [−0.83, 0.33];
* opt-in large study: 18 events, −0.28, 95 % CI [−0.56, 0.00].

Redundancy loss stayed within budget on test (0.026 alarms per day), while traffic exceeded it (0.053). See
`docs/validation/structural_change*/REPORT.md`. The simple baseline winning is recorded as the result. None of
this is evidence about real outages.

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
