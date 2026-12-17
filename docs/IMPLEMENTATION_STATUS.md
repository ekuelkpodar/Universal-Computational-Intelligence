# Implementation Status

_Last verified: 2026-12-16, Linux x86_64, Python 3.12.3. Every figure below comes from a run on that machine
(`pytest`, `benchmarks/run_benchmarks.py`, `ucip catalog`). Nothing is estimated or copied from elsewhere._

**UCIP is not production-ready.** It is a working research platform with tested engines and interfaces. It has
not been through independent security review, load testing, operational hardening or deployment validation,
and it must not be connected to real industrial, medical or other safety-critical systems.

## Status vocabulary

| Status | Meaning |
|---|---|
| implemented | Runs, validated against a reference solution in `tests/engines/`, documented. |
| partial | The listed algorithms are implemented and tested, but documented parts of the engine's scope are missing. |
| experimental | Runs, but validation is limited. Outputs carry a warning. |
| optional | Implemented as an adapter to a package that is not installed by default. Reported as unavailable until it is installed. |
| external | Requires an external service or system. Never connected implicitly. |
| planned | Not implemented. Never registered as a runnable algorithm. |

Status is declared per engine and per algorithm in code. `docs/ENGINE_CATALOG.md`, `docs/ALGORITHM_CATALOG.md` and
`docs/DEPENDENCY_MATRIX.md` are generated from the live registry by `ucip catalog`.

## Headline numbers

| Item | Value | Source |
|---|---|---|
| Engines registered | 40 of 40 (26 implemented, 14 partial) | `ucip catalog` |
| Algorithms registered | 422 (421 available here; the PySR adapter is optional and not installed) | `ucip catalog` |
| Engine benchmark suites | 40/40 pass, 367 reference tests, 0 failures, 178 s total | `docs/BENCHMARK_REPORT.md` |
| Full test suite | 808 passed, 0 failed, 33 skipped on SQLite (the opt-in examples and 13 PostgreSQL-only tests) with the IVP test set, Netlib LP, MIPLIB, GeographicLib, SATLIB, NSW and M4 files cached; without them (as in CI) 150 more skip. With `UCIP_DATABASE_URL` and `UCIP_TEST_DATABASE_URL` pointing at PostgreSQL 16: 821 passed, 20 skipped | `pytest tests` |
| External validation | statistical engine vs 58 NIST StRD datasets and the probability engine's two MCMC samplers vs the 6 NIST StRD MCMC datasets (72 certified-value tests, floors about 1 digit below measured); `numerical.ode_solve` vs 6 IVP test set problems (Radau within tolerance on 5; E5 unsolved); `optimization.linear_program` vs 41 Netlib LP optima (40 at 10+ digits) and 55 MIPLIB 2017 MILP optima (27 solved to proven optimality in 60 s, all matching; bounds bracket the optimum in all 55); `spatial.geodesic_distance` vs GeographicLib's 10,000-geodesic test set (distances within 7.5 nm) and `coordinate_transform` vs its transverse Mercator test set (250,000 points; nm-accurate within 45 degrees of the central meridian); `sensitivity_analysis` vs the exact Sobol' indices of the Ishigami and two G-functions (Sobol' within 0.055; FAST off by up to 0.15 on the G-function and now flagged); `formal_verification.sat_solve` vs SATLIB's published labels (4,298 instances, two solvers, all agree; SAT models verified); `control_systems.lqr` vs the exact solutions of SLICOT's CAREX/DAREX Riccati benchmarks (49 solves, median 15.4 digits, worst 7.8; Newton refinement added after badly scaled cases fell to 1.6 digits); `causal.estimate_ate` vs the NSW experimental benchmark of $1,794 (ATT added; propensity fit fixed; CPS-1 estimates 1,133-1,489, PSID-1 688-3,090, flagged); `forecasting` vs the M4 competition (published Naive/sNaive scores reproduced exactly on 100,000 series; organisers' Naive2 forecasts reproduced; SES within 1% on 98-100% of sampled series; non-seasonal ARIMA default found and documented) | `docs/EXTERNAL_VALIDATION.md` |
| Examples | 20/20 run with their assertions (`UCIP_RUN_EXAMPLES=1`) | `tests/integration/test_examples.py` |
| Notebooks | 20, generated from `examples/` by `scripts/make_notebooks.py` | `notebooks/` |
| Web workbench | 33 routes load with no console errors, failed API calls or error boundaries, in both themes (Playwright run by the web build) | `docs/WEB_WORKBENCH.md` |
| Lint | `ruff check packages tests scripts benchmarks examples`: clean | |
| Load test | One server, 4 CPUs, 16 clients, process isolation, `numerical.quad` jobs: 602 reads/s and 29.6 jobs/s on SQLite; 526 reads/s and 23.5 jobs/s on PostgreSQL; two servers sharing the PostgreSQL job queue 870 reads/s and 29.1 jobs/s, all on the same machine. Not a capacity figure (see the report) | `docs/LOAD_TEST_REPORT.md`, `scripts/load_test.py` |
| Security scans | `pip-audit`: no known vulnerabilities. `npm audit`: 0. `bandit -ll`: no medium/high findings. `detect-secrets`: no findings | CI `security` and `web-security` jobs |

## Engines

| # | Engine | Status | Algorithms | Main documented gaps |
|---|---|---|---|---|
| 01 | mathematical | implemented | 8 | |
| 02 | numerical | partial | 9 | FEM limited to 2-D steady problems on rectangles (scikit-fem). No FVM or DAE solver. Other PDEs are 1-D finite differences. `ode_solve` checked against six IVP test set problems; E5 is not solved (`docs/EXTERNAL_VALIDATION.md`). |
| 03 | statistical | implemented | 12 | Externally validated on NIST StRD (`docs/EXTERNAL_VALIDATION.md`). |
| 04 | probability | implemented | 8 | |
| 05 | graph | implemented | 17 | Exact algorithms are bounded by node limits. node2vec uses PPMI+SVD, not skip-gram. No 4-node motifs. |
| 06 | network_dynamics | implemented | 11 | No temporal motifs or evolutionary clustering. Betti numbers only for small complexes. |
| 07 | propagation | implemented | 14 | Univariate Hawkes only. No metapopulation or age structure. No CELF influence maximisation. |
| 08 | simulation | implemented | 8 | Single-station queues. No FMI. Thread-based sweeps. |
| 09 | agent_based | implemented | 8 | Mesa backend for Schelling only. Simulated individuals, not LLM agents. |
| 10 | system_dynamics | partial | 7 | No arrays, SMOOTH-family functions or macros; loop dominance without material delays. Vensim import is a native subset, not compared against Vensim. |
| 11 | optimization | implemented | 15 | Nonlinear global methods are heuristic (no certificate). DCP atom whitelist. `linear_program` checked against 41 Netlib LP optima (`docs/EXTERNAL_VALIDATION.md`). |
| 12 | decision | implemented | 10 | POMDP up to 8 states. No ELECTRE family. |
| 13 | causal | implemented | 14 | Backdoor/frontdoor/IV identification only (no full ID algorithm). No staggered DiD. `estimate_ate` (ATE or ATT) checked against the NSW experimental benchmark (`docs/EXTERNAL_VALIDATION.md`); no overlap trimming or matching. |
| 14 | forecasting | implemented | 11 | Small, non-seasonal AIC grid for ARIMA orders (pass `seasonal_order`). No automatic ETS selection, no Theta. GARCH(1,1) only. Two-level reconciliation. Baselines, metrics and exponential smoothing checked against the M4 competition (`docs/EXTERNAL_VALIDATION.md`). |
| 15 | temporal | implemented | 13 | Matrix profile bounded to n ≤ 5000. About 20 features, not full tsfresh. |
| 16 | spatial | implemented | 13 | Dense weights (≤ 5000 locations). No raster file I/O, osmnx or H3. |
| 17 | machine_learning | implemented | 6 | scikit-learn models only. No deep learning (torch not installed). |
| 18 | knowledge_graph | partial | 12 | No Neo4j adapter. RDFS/OWL-RL reasoning only. |
| 19 | reasoning | partial | 8 | Quantifier-free formulas. No negation-as-failure in Datalog. RDFS entailment, not OWL 2 DL. |
| 20 | complexity_analysis | implemented | 15 | Grid continuation (no pseudo-arclength). No transfer entropy or multifractal DFA. |
| 21 | resilience | implemented | 11 | No physics-based flows (wntr/pandapower planned). Exact reliability only for small graphs. |
| 22 | uncertainty | implemented | 8 | |
| 23 | digital_twin | partial | 11 | Live data only through read-only, anonymous OPC UA Read and MQTT subscribe, behind an admin allow-list and a per-run approval; tested against local test servers, not plant equipment. No FMI. Simulation-only control. |
| 24 | visualization | partial | 19 | No exact Plotly static export (kaleido). |
| 25 | experimentation | partial | 6 | No MLflow/W&B/DVC tracking adapters. |
| 26 | symbolic_computing | implemented | 10 | |
| 27 | information_theory | implemented | 8 | |
| 28 | signal_processing | implemented | 11 | |
| 29 | control_systems | partial | 14 | H∞ synthesis only for the DGKF-normalised problem; no μ-synthesis, adaptive control or nonlinear MPC. Simulation only; never connected to plant hardware. `lqr` checked against SLICOT's CAREX/DAREX exact solutions (`docs/EXTERNAL_VALIDATION.md`); refuses indefinite Q. |
| 30 | game_theory | partial | 11 | Small games for support/vertex enumeration. Perfect-information extensive form only. No nucleolus. |
| 31 | topological | partial | 10 | Cubical H0/H1 for 2-D images only. No alpha/witness complexes (gudhi bundles GPL-licensed CGAL code: a licensing decision for the organisation). |
| 32 | multiscale | partial | 11 | No OpenMM/ASE/MDAnalysis adapters. |
| 33 | stochastic_processes | implemented | 12 | Scalar SDEs. Direct-method Gillespie only. Discrete-emission HMMs. |
| 34 | anomaly_detection | implemented | 10 | No deep autoencoders or river online detectors. Matrix-profile discords are quadratic. |
| 35 | sensitivity_analysis | implemented | 4 | Checked against exact Sobol' indices (`docs/EXTERNAL_VALIDATION.md`); FAST is unreliable on non-smooth models with interactions and flags it. |
| 36 | inverse_problems | implemented | 8 | Dense linear algebra (≤ 3000 unknowns). Local identifiability only. |
| 37 | data_assimilation | implemented | 9 | Dense covariances, no localisation. Strong-constraint 4D-Var. |
| 38 | formal_verification | partial | 12 | No stormpy adapter (MDP reachability is unbounded max/min only, no rewards), IC3/PDR or full LTL liveness. cvc5 cross-check is optional. `sat_solve` checked against 4,298 SATLIB instances (`docs/EXTERNAL_VALIDATION.md`); the default CaDiCaL cannot be interrupted in-process. |
| 39 | scientific_discovery | partial | 15 (14 available) | PySR adapter optional (needs Julia). PDE-FIND is finite-difference only (no weak-form PDE); no SINDYc or ensembles. |
| 40 | autonomous_research | partial | 3 | POM/ABC, candidate ranking and planning only. The multi-agent loop lives in `ucip.discovery.research`. |

Each engine's own page under `docs/engines/` lists its algorithms, assumptions, references, benchmark and full
limitations.

## Platform components

| Component | Status | Notes |
|---|---|---|
| Engine framework, registry, entry-point plugins | implemented | Standard interface, schema generation, resource estimates, health checks. |
| Job manager, cache, provenance (W3C PROV-JSON) | implemented | Process isolation by default in the API and MCP servers: one worker per job, its own process group, memory budget above the worker baseline, CPU limit, thread cap, classified failures, limits recorded per job (`tests/integration/test_isolation.py`). Thread mode for the SDK and notebooks. Reproduction re-runs with the cache off and compares output hashes. |
| Orchestration runner and restart recovery | implemented | Bounded pool with per-user cap for workflow runs, replays, investigations and research. Orphaned records are marked interrupted at startup. |
| Method selector | implemented | Rule-based on data profiles and objectives. Not learned. |
| DAG workflows (conditions, sweeps, retries, approvals, `$ref` wiring) | implemented | Tested across engines in `tests/integration/test_cross_engine.py`. |
| Discovery pipeline (10 stages) | implemented | SINDy/DMD/symbolic regression/regression candidates, calibration through `inverse_problems`, holdout, residual and noise-robustness checks. Hypotheses are never marked proven. |
| Research orchestrator (18 roles, budgets, approval checkpoints) | partial | Deterministic roles built on the engines. The LLM proposer role is optional (see below). |
| Hypothesis registry and governance | implemented | Status transitions enforced. `independently_replicated` needs replication evidence. |
| Datasets (CSV/TSV/JSON/Parquet/Excel/NetCDF/HDF5/GraphML/GeoJSON…) | implemented | Pickle, joblib and `allow_pickle` formats rejected. Content hashes and versioning. |
| Knowledge graph (RDF, SPARQL, SHACL) | implemented | Built per reader with the same access rule as the rest of the API. |
| Model registry | implemented | Model cards and versions. No artifact signing. |
| REST API `/api/v1` + SSE | implemented | API-key auth with viewer/researcher/admin roles, audit log, rate limits per key. |
| Python SDK (local and remote) | implemented | |
| MCP server (stdio and streamable HTTP) | implemented | HTTP transport requires `UCIP_MCP_TOKEN`. No shell tool. |
| Web workbench (React, 33 routes) | implemented | See `docs/WEB_WORKBENCH.md`. |
| Domain plugins (11) | implemented | Manifests, synthetic datasets with fixed seeds and workflows. Datasets are synthetic, not real-world data. |
| Anthropic LLM adapter | optional | Off unless configured. Every call needs the `external_llm` approval. Uses server-side refusal fallbacks (`fallbacks: "default"`). Output is recorded as `origin=llm, status=proposed` and is never evidence. |
| Storage backends | implemented | Metadata on SQLite or PostgreSQL, artifacts on local files or S3-compatible storage, row-locked updates, heartbeats for several processes on one store, `ucip migrate-store` with verification, an optional shared job queue in the database (`UCIP_SHARED_QUEUE`, ADR-004). Tested against PostgreSQL 16 and moto's S3 emulation only. |
| Metrics and tracing | implemented | Prometheus text at `/api/v1/metrics`; OpenTelemetry spans for requests and jobs, linked across the job queue, exported over OTLP when configured (`tests/integration/test_observability.py`). No dashboards or alert rules are shipped. |
| Docker (`docker/Dockerfile`, `docker-compose.yml`) | implemented | Images not published. Not hardened for production. |

## Known gaps and defects (open)

API and runtime:
1. ~~Discovery runs do not store each candidate's predictions.~~ Fixed: hold-out window and per-candidate predictions are stored (at most 2,000 points, downsampling recorded).
2. ~~`ResearchRequest` has no engine allow-list.~~ Fixed: `allowed_engines` on research and investigation requests, enforced in the orchestrator and pipeline.
3. ~~`POST /workflow-runs/{id}/replay` runs synchronously inside the request.~~ Fixed: replay returns 202 and runs on the orchestration pool.
4. ~~Jobs do not record reproductions.~~ Fixed: `reproduction_of`, a stored verdict on the new job, and a `reproductions` list on the original.
5. ~~Execution defaults changed in Administration are lost on restart.~~ Fixed: defaults and engine switches are persisted in the store.
6. Uploaded datasets do not return their `domain` in the list endpoint, so the domain page cannot show
   "already registered".
7. ~~Engines import helpers from each other.~~ Fixed: `ucip.engines._shared`; `ExecutionContext.child()` for seeded sub-runs.
8. ~~The safe expression parser has no `IF THEN ELSE`, `MIN`/`MAX` or lookup functions.~~ Fixed, and used by system dynamics (model `lookups`, XMILE `IF/THEN/ELSE` and graphical functions).
9. ~~`to_jsonable` does not downsample very large arrays.~~ Fixed: arrays above `UCIP_MAX_OUTPUT_ELEMENTS` are stored whole as `.npy` artifacts (in both isolation modes) and replaced inline by a labelled summary. Large Python lists are not covered.

Security (see `docs/SECURITY_MODEL.md`):
10. ~~The knowledge graph is shared by all authenticated users.~~ Fixed: filtered per reader.
11. ~~`defusedxml` is not used throughout.~~ Fixed: all untrusted XML goes through `ucip.core.safexml`.
12. Jobs run in isolated worker processes with limits, but orchestration logic (DAG traversal, discovery and
    research bookkeeping) still runs on bounded threads in the API process. Workers share the host network
    and filesystem (no namespaces or cgroups). The memory budget is an address-space limit, not resident memory.
13. No independent security review. (Dependency audit, SAST and secret scanning now gate CI. The CI workflow file itself
    was invalid YAML until 2026-12-16, so no earlier CI run on this branch executed any job.)

Science:
14. Validation mostly uses synthetic benchmarks with known answers. Partly fixed: the statistical engine
    (descriptive, one-way ANOVA, OLS, nonlinear least squares) is scored against 58 NIST StRD datasets, the probability
    engine's MCMC samplers against the 6 NIST StRD MCMC datasets, and the numerical
    engine's `ode_solve` against six stiff problems of the IVP test set, and `linear_program` against 41 Netlib LP
    optima and 55 MIPLIB 2017 instances, and the spatial engine's geodesics and transverse Mercator against
    GeographicLib's test sets, the sensitivity engine against exact Sobol' indices, `sat_solve` against SATLIB, and
    `lqr` against SLICOT's CAREX/DAREX, and `causal.estimate_ate` against the NSW experimental benchmark,
    and the forecasting engine against the M4 competition (`docs/EXTERNAL_VALIDATION.md`). The other 30 engines have no external reference-dataset comparison yet, and no
    claims are made about real-world performance.
15. ~~Discovery supports polynomial-library ODEs only.~~ Partly fixed: weak-form SINDy (also used by the discovery pipeline), PDE-FIND and Hankel (delay-embedding) DMD. Noisy-PDE (weak-form) and stochastic model discovery are not covered.

## Continuation plan

Do these in order. Each step should keep `pytest tests`, `ruff check`, and `benchmarks/run_benchmarks.py` green.

1. ~~**Isolation.**~~ Done 2026-12-16. Process isolation hardened (process groups, memory budget above the
   worker baseline, thread caps, failure classification, recorded limits) and tested in process mode for the
   first time. Orchestrations moved to a bounded runner, replay made async, restart recovery added.
   Remaining for untrusted multi-tenant use: cgroup memory limits and network-less worker sandboxes (gap 12).
2. ~~**Security hardening.**~~ Done 2026-12-16: defusedxml for all untrusted XML, knowledge graph filtered per
   reader, administration settings persisted, CI gates on pip-audit/npm audit/bandit/detect-secrets (and the
   invalid CI workflow file fixed). Still open: an independent review before any deployment claims (gap 13).
3. ~~**Provenance completeness.**~~ Done 2026-12-16: stored hold-out predictions (1), recorded job
   reproductions with output-hash verdicts (4), and an enforced engine allow-list (2). Every job records
   its `outputs_hash`, so reproductions are compared on hashes rather than on externalized artifacts.
4. ~~**Framework cleanup.**~~ Done 2026-12-16: `ucip.engines._shared` and `ExecutionContext.child()` (7),
   parser conditionals/MIN/MAX/lookups (8), output size policy with `.npy` artifacts (9), and `GraphInput`
   edges that mix `[u, v]` and `[u, v, w]` (the web graph editor already sent these and was rejected) plus
   `node_attributes`/`edge_attributes`.
5. **Partial engines, by value.** Done 2026-12-16, except two items below:
   - System dynamics: loop dominance (loops-that-matter scores) and a Vensim `.mdl` importer. pysd was dropped
     because it executes generated Python.
   - Control: H∞ synthesis (DGKF).
   - Numerical: P1/P2 finite elements (scikit-fem).
   - Formal verification: cvc5 cross-check and MDP max/min reachability.
   - Digital twin: read-only OPC UA/MQTT connectors. They need the admin allow-list `UCIP_INDUSTRIAL_ENDPOINTS`
     plus a per-run `external_connection` approval, enforced by the engine framework and the job manager.
   - Topological: cubical H1 (Alexander duality), persistence landscapes and persistence images.

   Open:
   - **Knowledge graph Neo4j adapter.** Not attempted. No Neo4j server is available here to test against, and
     an untested adapter would be a placeholder. When one is available, it goes behind the same
     `external_connection` gate and runs in read-access sessions.
   - **Topological alpha/witness complexes.** gudhi's wheels bundle GPL-licensed CGAL code, so adding it is a
     licensing decision for the organization. It is not taken here.
6. **External validation.** In progress. Done 2026-12-16: the NIST StRD suites (vendored unmodified with a
   SHA-256 manifest, `scripts/fetch_nist_strd.py`) score the statistical engine. They found and fixed two real
   accuracy problems: OLS lost every digit on Filip (pinv on an ill-conditioned design; now Householder QR, 8.1
   digits) and there was no general nonlinear least squares (added `nonlinear_regression`). Also done: `ode_solve`
   against the reference solutions of six IVP test set problems (HIRES, ROBER, OREGO, VDPOL, E5, POLLU; the files
   are research-use only, so they are fetched into a git-ignored cache by `scripts/fetch_ivp_testset.py` and only
   their hashes are committed). It found that the engine raised IndexError when LSODA failed (fixed), that BDF and
   LSODA can report success with ROBER wrong by orders of magnitude at loose tolerances (added the opt-in
   `global_error_check`), and that no scipy integrator solves E5 (documented, not fixed). Whether research-use
   files may be used in the organization's validation is a licensing question for the organization. Also done:
   `linear_program` against the netlib readme's optimal values on 41 Netlib LP problems (data from SuiteSparse,
   fetched by `scripts/fetch_netlib_lp.py`, not committed); this added sparse COO constraint input. 40 of 41 agree
   with one of the readme's values to 10+ digits; FINNIS (6.2 digits, one reference) is open. Also done: one-way
   ANOVA against the 11 NIST StRD ANOVA datasets. The first comparison showed the engine's sums of squares losing
   1.5-1.7 digits on data with many constant leading digits (SmLs04-09, AtmWtAg); they are now taken after
   shifting by one observation, and every dataset reaches the bound set by float64 rounding of its inputs,
   which the report computes in rational arithmetic (4 digits on SmLs07-09, 10-15 elsewhere). Also done: the
   MILP path of `linear_program` on the 55 MIPLIB 2017 instances that the site marks easy with at most 500
   variables and 5000 nonzeros and a proven optimum (fetched by `scripts/fetch_miplib.py`, not committed; read by
   a small MPS reader that reproduces the published size counts for all 55). With 60 s each, 27 are
   solved to proven optimality and all match the published optimum; the rest stop at the limit with incumbent
   and bound bracketing the optimum. Also done: both MCMC samplers against the 6 NIST StRD MCMC datasets
   (certified posterior means, SDs and quantiles; every value within about 0.13 posterior SD). It found that ESS
   and split-R-hat collapsed for draws with 13-14 constant leading digits (summation rounding in the chain
   means, ESS 33 instead of about 2000); the diagnostics now centre the draws. Also done: `geodesic_distance`
   against GeographicLib's short geodesic test set (10,000 WGS84 geodesics in 100-digit arithmetic, fetched by
   `scripts/fetch_geodtest.py`, not committed): distances within 7.5 nm, azimuths within 3.2 nm as displacement;
   the haversine distance it also returns is off by up to 0.56%, not the 0.5% its documentation stated (fixed).
   And `coordinate_transform` against GeographicLib's transverse Mercator test set (250,000 points): within
   2.1e-8 m up to 45 degrees from the central meridian, but beyond 60 degrees PROJ is off by millimetres to
   metres while the round-trip check still passes; the engine now warns there. Done 2026-12-17:
   `sensitivity_analysis` against the exact Sobol' indices of the Ishigami function and two G-functions (closed
   forms, recomputed by quadrature; 20 seeds each). Sobol' is within 0.055 with about 95% interval coverage; Morris
   ranks like the exact total indices; local gradients are exact to 1e-8. FAST is off by up to 0.15 on the
   G-function at every sample size tried, and its bootstrap intervals there were exactly zero. FAST now reports
   the spread of two random-phase replicates and warns when they disagree (all G-function runs, no Ishigami run);
   the first version of that drew the same phase twice because `ctx.rng()` restarts from the seed on every call.
   Done 2026-12-17: `formal_verification.sat_solve` against SATLIB's published labels (4,298 instances: uniform
   random 3-SAT at 50/100/250 variables, AIM, DUBOIS, PHOLE, PRET; fetched by `scripts/fetch_satlib.py`, not
   committed). Every answer agrees with the label with CaDiCaL and with Glucose, and every model satisfies every
   clause. It found that `sat_solve` had no time limit (added `time_limit_s`; the request timeout and cancellation
   now interrupt Glucose, MiniSat and MapleSAT; CaDiCaL and Lingeling cannot be interrupted in-process) and that
   nine SATLIB files disagree with their own headers (reader repairs confirmed by the header counts).
   Done 2026-12-17: `control_systems.lqr` against the exact solutions of SLICOT's CAREX and DAREX Riccati benchmarks
   (examples transcribed from BB01AD/BB02AD in `validation/carex.py`, each exact solution checked in 50-digit
   arithmetic; BSD-3 notice in `validation/reference_data/slicot/`). 46 of 49 solves succeed, median 15.4 digits.
   The Schur-based solvers alone fell to 1.6 digits on the badly scaled CAREX 2.6 at 1e7; `lqr` now refines both
   solutions by Newton's method (Kleinman/Hewer), which recovers 15.9 there and 2+ digits on 17 solves. Not fixed:
   indefinite Q is refused, CAREX 2.6 at 1e9 has no finite SciPy solution, and ill-conditioned DAREX cases stay
   at 7.8-11 digits.
   Done 2026-12-17: `causal.estimate_ate` against the NSW job-training experimental benchmark ($1,794 for the
   Dehejia-Wahba sample; LaLonde 1986, Dehejia & Wahba 1999, restated by Imbens & Xu 2025), on the experimental
   sample and with the CPS-1 and PSID-1 comparison groups (`scripts/fetch_nsw.py`; CC BY-NC, not committed). It
   found that the engine estimated only the ATE, the wrong estimand for this benchmark (added `estimand = "att"`),
   and that the propensity model (lbfgs on unscaled covariates, warnings suppressed) hit its iteration cap with
   propensities 0.05-0.08 off the maximum-likelihood fit (now Newton on standardised covariates, with a
   convergence check). ATT estimates: 1,706-1,755 experimental, 1,133-1,489 CPS-1, 688-3,090 PSID-1 (flagged).
   Not done: overlap trimming, matching, CBPS/entropy balancing.
   Done 2026-12-17: `forecasting` against the M4 competition, read from the organisers' repository at a pinned
   commit (`scripts/fetch_m4.py`; no licence stated, not committed). `baselines` and `forecast_metrics` reproduce
   the published Naive and seasonal-naive sMAPE, MASE, MSIS and ACD exactly on all 100,000 series. The organisers'
   seasonal adjustment is ported (`validation/m4.py`) and reproduces their Naive2 forecasts to 5e-10; on 300
   series per frequency `exponential_smoothing` matches their SES forecasts within 1% on 98-100% of series, Damped
   on 70-100% and Holt on 60-94% (statsmodels and R `forecast` estimate differently). It found that the default ARIMA search
   is non-seasonal (hourly sMAPE 28.9 against auto.arima's 15.4) and that there is no automatic ETS selection or
   Theta method; documented as limitations and planned work, not fixed.
   Remaining: a published reference for each of the other 30 engines, recorded in `docs/EXTERNAL_VALIDATION.md` by
   `validation/run_external_validation.py`. Never use fabricated values.
7. ~~**Discovery scope.**~~ Done 2026-12-16: `weak_sindy`, `pde_find` and `hankel_dmd` (15). PDE-FIND is finite-difference based and fails on 1%-noise data (the test shows validation rejecting it); a weak-form PDE variant is the next step.
8. **Operations.** Partly done 2026-12-16: PostgreSQL metadata store (`UCIP_DATABASE_URL`), S3-compatible
   artifact storage (`UCIP_ARTIFACT_STORE`), row-locked `Collection.modify`, per-process heartbeats so several
   servers can share one store, Prometheus metrics at `/api/v1/metrics` and OpenTelemetry traces (ADR-004,
   `docs/ARCHITECTURE.md`). CI runs the suite on a PostgreSQL 16 service. Load test (`scripts/load_test.py`,
   `docs/LOAD_TEST_REPORT.md`): the first run found every process-isolated job re-importing the worker module
   and warming SymPy (about 0.3 s per job) and the 350 KB engine catalog being rebuilt per request; after the
   fixes, on the same machine, jobs went from 5.9/s to 27.5/s and idle reads from 65/s to 260/s. A py-spy
   profile then showed optional-backend checks, JSON-schema generation and the `@app.middleware` layers
   dominating; caching the first two and moving to plain ASGI middleware took idle reads to 602/s.
   `ucip migrate-store` moves a stopped store (SQLite to PostgreSQL, artifacts to S3) and verifies the copy.
   `UCIP_SHARED_QUEUE=1` keeps the job queue in the database, so any server runs jobs submitted to any other
   (exactly once, tested with threads and processes on both backends), queued jobs survive restarts and
   cancels cross servers. Load test with two servers on one PostgreSQL store and the shared queue (same
   4-CPU machine): 98 of 200 jobs ran on the server they were not submitted to; 870 reads/s and 29.1 jobs/s
   against 526 and 23.5 for one server. Remaining: a shared rate limiter (limits are per server); load tests on separate client and server machines and with heavier engines; Neo4j.
   A production-readiness claim needs all of these plus step 2's review.

## How to re-verify

```bash
source .venv/bin/activate
pytest tests                                   # full suite
UCIP_RUN_EXAMPLES=1 pytest tests/integration/test_examples.py
python benchmarks/run_benchmarks.py --output docs/BENCHMARK_REPORT.md
ucip catalog                                   # regenerates the three catalogs
python scripts/fetch_ivp_testset.py            # caches the IVP test set files (not committed; research-use licence)
python scripts/fetch_netlib_lp.py              # caches the Netlib LP files (not committed)
python scripts/fetch_miplib.py                 # caches the MIPLIB 2017 instances (not committed)
python scripts/fetch_geodtest.py               # caches GeographicLib's geodesic and TM test sets (not committed)
python scripts/fetch_satlib.py                 # caches SATLIB benchmark archives (not committed)
python scripts/fetch_nsw.py                    # caches the LaLonde / Dehejia-Wahba NSW data (CC BY-NC, not committed)
python scripts/fetch_m4.py                     # caches the M4 competition files (no licence stated, not committed; needs bsdtar)
python validation/run_external_validation.py   # NIST StRD + IVP test set + Netlib LP -> docs/EXTERNAL_VALIDATION.md
ruff check packages tests scripts benchmarks examples
(cd apps/web && npm ci && npm run build)
```
