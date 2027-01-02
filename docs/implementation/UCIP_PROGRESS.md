# UCIP roadmap progress ledger

This ledger records verified progress against the M1–M9 roadmap
("Claude Code implementation prompt for Universal Computational Intelligence"). Every row names the
command that was run and what it actually printed. A row is closed only when its acceptance test
passes; targets that have not been measured are listed as open, not as results.

## Baseline

| Item | Value |
|---|---|
| Review baseline | `64d833b3406d5cecbc5116239ff2e3636125dd66` (main, merge of PR #3) |
| Working branch | `claude/friendly-gauss-xs1tj0`, restarted from `64d833b` |
| Engines / algorithms (live recount) | 40 engines, 422 registered algorithms, 421 available in this environment (`python -c "...get_registry().describe_all()..."`); matches the brief |
| Environment | Python 3.12.3, repo `.venv` (`uv pip install -e ".[all,development]"`), Linux container, no GPU |
| Discovery tests before edits | `pytest tests/integration/test_discovery.py tests/integration/test_cross_engine.py`: 12 passed |
| AGENTS.md | none in the repository (only a vendored one under `.venv/.../xarray`) |

Test command used throughout (the documented `uv run pytest` is equivalent in this venv):
`python -m pytest -o addopts="" -q -W ignore -p no:cacheprovider <paths>`.

## M1: correct the scientific record

| Gate | Status | Evidence |
|---|---|---|
| Reproduce the defect with a fixed-candidate fixture | done | `tests/regression/test_forecast_scoring.py::test_future_only_scoring_of_fixed_candidate` failed against the baseline scorer with `assert 0.8944271909999159 == 1.0`, the legacy RMSE predicted in the brief |
| Hand-computed oracle, independent of the scorer | done | `test_hand_computed_constants`: sqrt(4/5), 1 - 4/110.8, 1 - 4/5 |
| Future-only scoring: RMSE 1, R² 0.2 on t = 20..23 | done | same test, now passing; `n_scored == 4`; origin t = 19 kept as metadata |
| One index set for candidate, baseline, residuals, metrics, plots, stored predictions, exports | done | `scoring.ForecastSplit`; `test_persistence_baseline_and_skill_use_same_index_set`; `test_full_path_with_real_solver` (real `numerical.ode_solve` job asked for `t_eval = [19..23]`, stored record `x = [20..23]`) |
| Irregular times integrated at observation times (no uniform-grid interpolation) | done | new additive `ode_solve.t_eval` input; `test_solver_receives_observation_times_not_a_uniform_grid`, `tests/engines/test_numerical.py::test_ode_t_eval_*` |
| Validate ordering, duplicates, shape, finite values | done | `tests/unit/test_scoring_policy.py::test_split_rejects_bad_time_axes`, `test_non_finite_or_misaligned_predictions_are_rejected` |
| No extrapolation past failed or incomplete integration | done | `_future_prediction` refuses short or non-finite solutions; `test_incomplete_integration_is_not_extrapolated` |
| Finite-time blow-up must not hang the pipeline | done (found during M1) | measured: LSODA on y' = y² past the singularity did not return within 60 s; new `ode_solve.divergence_bound` stops it in < 0.01 s; pipeline passes a bound of 1e6 × max observed magnitude; `test_ode_divergence_bound_stops_blow_up_quickly` |
| Full-resolution evidence stored before downsampling; recomputation agrees above the preview cap | done | JSON artifact with SHA-256, recomputed from bytes on every run (run fails if it disagrees); `test_large_export_downsampled_preview_matches_full_artifact` (100 points, preview cap 50) |
| Constant targets, zero baseline error, tiny samples, missing values, solver failure, perfect predictions | done | `test_constant_target_has_null_r2_with_reason`, `test_zero_baseline_error_gives_null_skill`, `test_single_future_point`, `test_perfect_prediction_is_inapplicable_not_passed_or_failed`; missing rows counted in `data_preparation.rows_with_missing_values_dropped` |
| JSON-safe nulls with machine-readable reasons | done | `test_api_export_is_json_safe_and_carries_policy` (strict JSON over the REST API) |
| Residual dependence per state, both signs, several lags, zero-variance slices | done | `test_alternating_residuals_fail_with_negative_sign`, `test_opposing_correlations_are_not_averaged_away`, `test_dependence_at_a_later_lag_is_detected`, `test_zero_variance_lagged_slice_is_reported` |
| Native-unit errors; training-only or declared scales for aggregation; unit conversion | done | `test_unit_conversion_preserves_native_errors_and_aggregate`, `test_declared_scales_override_training_std`, `test_missing_scale_blocks_aggregate_but_keeps_native_errors` |
| Missing diagnostics are not a pass | done | `scoring.meets_support_criteria` requires `passed` or `inapplicable`; a missing or `unavailable` check gives `inconclusive` |
| Scoring policy version in results, reports, APIs | done | `scoring_policy: ucip.scoring/2` on every investigation, validation record, ranking, held-out record, report header and `GET /discovery/runs` |
| Policy version in cache identity | not applicable yet | investigations are not cached; engine jobs do no scoring. Cache identity is extended in M3 |
| Dry-run, idempotent migration producing linked corrected records or `rerun_required` | done | `ucip rescore-investigations [--apply] [--summary]`, `POST /api/v1/discovery/rescore?apply=`, `UCIP.rescore_investigations()`; `tests/integration/test_rescore_legacy.py` (6 tests) on genuine baseline records |
| Replay agrees with a full rerun | done | `test_replay_agrees_with_a_fresh_policy2_rerun`: per-state RMSE of every common candidate matches to rel 1e-6 |
| Old records, CLI/SDK serialisation, UI labels | done | legacy fixture `tests/fixtures/legacy_investigations_policy1.json.gz`; `test_cli_and_sdk_serialise_the_report`; Discovery Lab shows legacy / corrected banners, score metric, residual dependence, origin marker (`npm run build` passes) |
| Compare examples before and after, explain changed conclusions | done | table below |

### Legacy fixture

Generated with the baseline code, not the corrected code:

```bash
git archive 64d833b packages/ucip/src | tar -x -C $SCRATCH/legacy_src
python -I make_legacy.py tests/fixtures/legacy_investigations_policy1.json.gz .   # script inserts the legacy src first on sys.path
```

The script asserts that the imported pipeline is the legacy one. Datasets: bundled predator–prey
CSV, a noisy Lotka–Volterra series (seed 3, 3% noise), and a linear relationship (seed 0).

### Before and after (examples)

"Legacy" is the stored baseline record. "Replay" is the corrected record from `rescore`.
"Rerun" is a fresh investigation with the corrected code. The replay score is the normalised RMSE
(mean over states of RMSE divided by the training standard deviation). It is not comparable in
magnitude with the legacy column, which averaged native RMSEs across states.

| Example | Candidate | Legacy status | Replay status | Rerun status | Cause |
|---|---|---|---|---|---|
| predator_prey | all 9 scored candidates | as recorded | unchanged | unchanged | — |
| lv_noisy | SINDy degree 2, threshold 0.01 | provisionally_supported | inconclusive | inconclusive | per-state residual check: state y lag-1 ρ = 0.814 ≥ 0.8 (the legacy check averaged x 0.646 and y 0.814 to 0.73) |
| lv_noisy | other 10 scored candidates | as recorded | unchanged | unchanged | — |
| linear (relationship) | all | as recorded | unaffected | unchanged | static scoring identical under both policies |

Removing the origin point changed R² only in the fourth decimal for these long horizons (for
example predator–prey SINDy degree 2 / 0.05: R² 0.99956 to 0.99956; lv_noisy persistence baseline:
R² −1.646 to −1.672). The defect is large only for short horizons, as in the four-point fixture
(R² 0.964 to 0.2). The one changed conclusion comes from the stricter residual-dependence
diagnostic, not from the index set. On these examples, replayed and rerun statuses agree for every
candidate.

### Remaining risks (M1)

* `residual_dependence` uses a fixed |ρ| ≥ 0.8 limit carried over from policy 1. It is a heuristic,
  not a calibrated test; M2 replaces global cut-offs with versioned per-task policies.
* The robustness refit still covers only the six best SINDy candidates (M2).
* `rescore` needs the original dataset to rebuild training scales. Without it a record is marked
  `rerun_required`.

M1 closed: full suite `python -m pytest -o addopts="" -q -W ignore -p no:cacheprovider tests` exited 0
(commit `26f3634`).

## M2: separate search from evaluation

| Gate | Status | Evidence |
|---|---|---|
| Immutable plan (dataset digest, units, keys, objective, families, budget, folds, gap, horizon, seed, features, preprocessing, baseline, metrics, tolerances, checks, decision and stopping rule) persisted with its split **before fitting** | done | `evaluation/plan.py` (`ucip.evaluation-plan/1`, frozen pydantic, id = content digest); new pipeline stage `plan` runs before `profiling`; `tests/unit/test_evaluation_plan.py::test_register_persists_before_fitting_and_classifies_test_access` |
| Temporal (rolling origin / elapsed time, gap), grouped (entity) and justified-iid splits | done | `evaluation/splits.py`; `test_temporal_split_is_ordered_disjoint_and_respects_gap`, `test_grouped_split_keeps_entities_apart_and_overlap_fails_validation`, `test_iid_split_needs_justification_and_plan_is_immutable`; `tests/integration/test_nested_selection.py::test_grouped_relationship_keeps_entities_out_of_training` |
| Gate: changing only outer targets cannot change selected configuration, fitted preprocessing or candidate list | done | `test_dynamics_outer_target_change_cannot_change_selection` (outer-test states +7: selection table, frozen list, equations, split digest and profile identical; outer scores differ), `test_relationship_outer_target_change_cannot_change_preprocessing_or_selection` (standardisation digest identical) |
| Gate: an entity-ID change that creates overlap fails validation | done | `test_grouped_split_keeps_entities_apart_and_overlap_fails_validation` (`LeakageError` from `assert_disjoint` and `plan.validate_split`) |
| Leakage: late features, target-derived features, insufficient data, null models | done | `test_late_and_target_derived_features_are_refused` (run fails at `plan`, `mechanism` never starts), `test_insufficient_data_fails_before_fitting` (no jobs), `test_random_walk_null_model_is_not_supported_and_repeat_access_is_exploratory` |
| Nested selection: configurations scored on inner folds; top-k frozen with digests; refit on outer training; outer test once, audited confirmatory/exploratory | done | `discovery/nested.py`; `doc["selection"]` table and `frozen_digest`; `record_test_access`; report sections "Evaluation plan" and "Model selection on inner folds" |
| Preprocessing fitted only on training rows | done | `evaluation/preprocess.py` (refuses rows outside the allowed set); `test_preprocessing_is_fitted_on_training_rows_only` |
| Versioned promotion policies with passed/failed/unavailable/inapplicable checks; missing evidence blocks | done | `evaluation/policy.py` (`ucip.promotion.dynamics/1`, `ucip.promotion.relationship/1`); `test_policy_missing_evidence_blocks_and_numerical_failure_is_not_evaluated` |
| Perturbation on every frozen candidate (was: top six by test score) | done | `_robustness_checks` runs on all frozen SINDy candidates, never filtered by outer score |
| Numerical failure is `not_evaluated`, not contradiction | done | `test_forecast_scoring_e2e.py::test_incomplete_integration_is_not_extrapolated` (decision `not_evaluated`, no hypothesis) |
| Ensemble SINDy (block/trajectory bootstrap, noise levels, seeds; inclusion frequencies, coefficient quantiles, forward error) | done | new algorithm `scientific_discovery.ensemble_sindy` (strong and weak form); `tests/engines/test_scientific_discovery.py::test_ensemble_sindy_*`; algorithm count 422 → 423 (`ucip catalog`) |
| DMD forecasts from the origin (was: reconstruction error only) | done | additive `dmd.forecast_initial_state` / `forecast_times`; `test_dmd_forecast_from_origin_matches_linear_system` (max error < 1e-8 against `expm`); DMD candidates are now simulated and scored like ODEs |
| Replication requires fresh data | done | `discovery/replication.py` (`ucip.replication/1`), `POST /api/v1/discovery/runs/{id}/replicate`, `UCIP.replicate`; `tests/integration/test_replication.py` (identical digest refused; reversed law → `contradicted`; fresh draw → `independently_replicated`) |
| Calibration study: noise-only, planted-law and out-of-family data; Wilson / Clopper–Pearson intervals; per family; budget; failures reported | done | `experiments/discovery_calibration/run.py --seeds 8` → `docs/validation/discovery_calibration/{REPORT.md,results.json}` (generated, 80 runs, 293 s); harness test `tests/integration/test_calibration_harness.py` |

### Calibration results (8 seeds per family; from the generated report)

| Family | Metric | k / n | Wilson 95% |
|---|---|---|---|
| dynamics random walk (null) | false discovery | 0 / 8 | [0.00, 0.32] |
| relationship noise (null) | false discovery | 0 / 8 | [0.00, 0.32] |
| Lotka–Volterra, clean | true-support recovery | 3 / 8 | [0.14, 0.69] |
| Lotka–Volterra, 1% noise | true-support recovery (wrong support promoted: 2) | 4 / 8 | [0.22, 0.78] |
| Lotka–Volterra, 3% noise | true-support recovery | 2 / 8 | [0.07, 0.59] |
| damped oscillator, 1% noise | true-support recovery | 8 / 8 | [0.68, 1.00] |
| pendulum (sin, outside library) | promotion | 0 / 8 | [0.00, 0.32] |
| linear / quadratic relationship | true-support recovery | 8 / 8 each | [0.68, 1.00] |
| exponential relationship (outside library) | promotion | 8 / 8 | [0.68, 1.00] |

Interpretation: on these generators no null dataset was promoted (upper bound ≈ 0.32 with 8 runs).
Recall on Lotka–Volterra is low and noise-dependent. The most frequent blockers are the 1%-noise
perturbation refit (clean data at threshold 0.01) and ensemble support (noisy data). The polynomial
library cannot separate LV's true support from near-collinear term combinations on a periodic orbit. A
polynomial approximation of an out-of-library law (exp) is promoted whenever it forecasts well. Promotion
is predictive adequacy plus stability, not mechanism.

### Policy decisions made during M2 (recorded, not tuned silently)

Each was introduced after a concrete observation, is a named constant recorded in every check's evidence,
and its effect is measured by the calibration study above:

* `distinct_from_alternatives` treats nested forms as nested. A strictly simpler nested form within 10%
  blocks (parsimony); a superset does not. Observed: on the linear example, every candidate blocked every
  other because supersets with near-zero extra terms scored within 10%.
* `not_dominated` (new mandatory check): no frozen candidate may score more than 10% better. Observed: a
  1-term quadratic fit (R² 0.96) was promoted next to a 2-term fit five times more accurate.
* `ensemble_support` uses the regression settings of the method it re-checks (weak form: ridge 1e-6, not
  the strong-form 0.05). Observed: a mismatched ridge penalty put `1` and `y²` in 100% of members for a
  model whose full-data fit excluded them. A frequent excluded term blocks only if its median contribution
  is ≥ 2% of the derivative RMS (`ENSEMBLE_MATERIAL_CONTRIBUTION`). Observed: a −0.05 constant on clean
  predator–prey data entered ~60% of members.
* `residual_dependence` is `inapplicable` when every failing state's residual RMS is < 0.1% of its training
  scale (`NEGLIGIBLE_RESIDUAL`). Observed: on noise-free data the residual is integration error (nRMSE 2e-5),
  and its autocorrelation says nothing about adequacy.
* Considered and **not** adopted: keeping the most regularised of several configurations that yield the same
  model. It fixed one clean LV case but put a true coefficient (0.2) at the threshold (0.2) and broke another.
  The rule kept is the selection rule's own ranking; the equivalent configurations are recorded.

### Before and after (M1 commit `26f3634` vs this tree, same datasets)

| Example | M1 promoted | M2 promoted | Change and cause |
|---|---|---|---|
| predator_prey | SINDy deg 2 / 0.05; weak SINDy deg 2 / 0.01; weak SINDy deg 2 / 0.05 | weak SINDy deg 2 / 0.05 (exactly the LV support) | the two forms with a fitted constant are blocked by parsimony (`distinct_from_alternatives`) |
| lv_noisy (3% noise) | weak SINDy deg 2 / 0.01 (6-term x equation); weak SINDy deg 2 / 0.05 (true support) | weak SINDy deg 2 / 0.01 only | **worse structural conclusion.** The true-support model is blocked by `ensemble_support` (the x-equation support is unstable under block resampling: with 95% of the training rows the same configuration selects the 6-term form) and by `not_dominated` (outer nRMSE 0.0569 vs 0.0485). The promoted 6-term model forecasts better, but its coefficients are practically non-identifiable: calibration condition number 1.1e5 vs 156, pairwise correlations > 0.99. `identifiability` is advisory in v1 and its rank/1e8 cutoff does not flag this |
| linear | OLS; SR 2, 3 and 4 terms | OLS; SR 2 terms (both exactly {1, x1, x2}) | supersets with near-zero interaction terms blocked by parsimony |

Jobs per investigation rose from 43 / 47 / 9 to 78 / 78 / 15 (inner folds, ensembles, DMD forecasts).
Wall time per dynamics investigation in the calibration run: 3.6–7.5 s mean per family.

### Remaining risks (M2)

* Recall on Lotka–Volterra is 0.25–0.5 with wide intervals. The policy is conservative there and still promotes
  wrong supports in some runs (2 / 8 at 1% noise). Making identifiability mandatory, with a calibrated
  condition-number or correlation limit, is the obvious next experiment. It is not done here.
* Eight seeds per family give intervals about ±0.3 wide. The study measures behaviour; it does not certify rates.
* The relationship null family uses an iid split by construction. Grouped and temporal relationship nulls are
  not in the study yet.
* Weak SINDy fits internally on 75% of the rows it is given (engine `holdout_fraction`), so its outer
  refit uses fewer rows than strong SINDy. This is unchanged engine behaviour, recorded here.
* The full UI evidence panel is M7. M2 adds the plan notice and a blocking-checks column only.

M2 closed: full suite 868 passed, 33 skipped (303 s); `ruff`, `bandit -ll`, secret scan, `npm run build` clean.

## M3: make conclusions auditable and replayable

| Gate | Status | Evidence |
|---|---|---|
| Claim → evidence → validation → prediction → fit → preprocessing → plan → dataset chain, with environment, implementation, parameters (input hash), seed, policy, units, warnings and artifacts | done | `evidence/chain.py` (`ucip.evidence-chain/1`); pipeline now records `simulation_job` and `perturbation_job` per candidate; `tests/integration/test_evidence_replay.py::test_chain_links_claim_to_immutable_dataset` |
| Access checked on every link | done | `test_cross_owner_access_is_enforced_on_every_link` (another user: every claim `denied`, every chain incomplete, 0 reruns) |
| Replay selects chains behind the highest-priority claims, not the first k jobs; budget kept; uncovered claims, skipped jobs and causes exposed | done | `evidence/replay.py` (`ucip.chain-replay/1`), used by `research._reproduce` and `POST /discovery/runs/{id}/replay`; `test_winning_simulation_preceded_by_ten_jobs_is_replayed` |
| Gate: ten profiling jobs precede a winning simulation | done | in the fixture the top claim's simulation job is at index ≥ 10 (observed in a scratch run: indices 65–67 of 74 jobs; the old first-5 replay covered only `descriptive`, `missing_data`, `correlation`, `dimensionality_reduction`, `statistical_outliers`) |
| Gate: a changed winning prediction fails the audit | done | `test_changed_winning_prediction_fails_audit` (ODE output ×(1+1e-4) on rerun → audit `failed`, verdict `different`) |
| One comparator for job, research and workflow replay; five facts recorded separately; structure (shape, coordinate order, units, finite masks) before tolerance; eigenspace projectors; prespecified distribution checks; digest-based artifact identity; cached evidence never an independent rerun | done | `evidence/compare.py` (`ucip.compare/1`); `jobs._record_reproduction`, `workflows/dag.compare_workflow_runs` (`reproduced` kept for existing clients); `tests/unit/test_compare.py` (9 tests) |
| Gate: moving an unchanged array to another storage URI preserves equivalence | done | `test_artifact_digest_independent_of_storage_uri` |
| Failed jobs, two missing hashes, partial evidence, cache hits, seed 0 vs absent, policy changes, cross-project access, large arrays | done | `test_preconditions_and_independence`, `test_two_missing_digests_never_compare_equal`, `test_failed_job_and_partial_evidence_are_incomplete`, `test_cache_identity_seed_policy_and_scope`, `test_large_arrays_compare` (300 000 values), `test_large_externalized_outputs_reproduce_by_value` (externalised outputs restored by the loader and compared by value) |
| Cache identity extended (implementation and dependency fingerprint, backend, precision, scientific policy, authorised scope); access rechecked on every hit; producing run preserved | done | `runtime/jobs.execution_identity`, `implementation_fingerprint`; hit served only for the same owner and project; `produced_by` |
| Portable research bundle (RO-Crate 1.1, Process Run Crate 0.5 layout) with manifest, verification command, digests, licences, permitted inputs; offline validation in a clean directory; unimplemented profile requirements documented | done | `evidence/bundle.py`, `evidence/verify_bundle.py` (stdlib only), `ucip bundle-export` / `ucip bundle-verify`, `GET /discovery/runs/{id}/bundle`; `test_bundle_exports_and_verifies_offline_in_clean_directory` (copied tree, `python -I verify.py . --deep`, all checks passed; one edited byte → manifest mismatch, exit 1); `test_bundle_without_licence_keeps_data_out` |

Command: `python -m pytest -o addopts="" -q -W ignore -p no:cacheprovider tests/unit/test_compare.py tests/integration/test_evidence_replay.py` → 18 passed.

### Behaviour changes (M3)

* Research replay used `seed=r.get("seed") or 0`, so an unseeded job was rerun with seed 0. It now goes
  through `jobs.reproduce`, which keeps the recorded seed (including `None`), namespaces and approvals rule.
* The job cache key changed. Cache entries written before M3 can no longer be hit. Their job records are
  untouched; the next run of each request recomputes once.
* A cache hit from another owner or project is no longer served (previously the key had no scope).
* `findings.reproducibility` keeps `job_id`, `rerun_job_id`, `identical_outputs` and adds `verdict`, `claim`,
  `audit`; `findings.replay` holds the full audit. The workflow `reproduced` flag now means every node
  compared exact or numerically equivalent, not "the combined output hash is equal".

### Remaining risks (M3)

* JSONB key reordering is handled in the comparator, but no test runs against a live PostgreSQL store here.
  The local/remote parity claim rests on the comparator design and the SQLite tests.
* In-process steps (baseline, scoring) are re-derived from the stored evidence bytes
  (`evidence_recompute`), not by rerunning the pipeline stage.
* Investigation records have no `project_id` field. Scope is checked per owner and on each linked record's
  own project.
* The implementation fingerprint hashes source text. A change in a helper module that the engine imports is
  not detected (the dependency versions cover third-party packages only).
* The bundle has not been checked with an external RO-Crate validator (none available offline here).

M3 closed: full suite 886 passed, 33 skipped (310 s); `ruff` and `bandit -ll` clean.

## M4: sparse spectral graph analysis and graph capabilities

| Requirement | State | Evidence |
|---|---|---|
| Exact dense mode kept; partial and auto modes on sparse CSR with requested quantities, memory estimate, node ordering, convergence metadata, tolerance, seed, iteration cap and per-eigenpair residuals | done | `engines/_shared/spectral.py`; `graph.spectral_analysis` (`CSRInput`, `mode`, `operators`, `adjacency_ends`, `laplacian_ends`, `tol`, `maxiter`, `memory_budget_mb`); `test_partial_matches_dense_on_fixtures`, `test_csr_input_matches_graph_input` |
| Mode chosen from measured costs; no dense materialisation on the sparse path; unsafe requests refused before allocation | done | `DENSE_AUTO_MAX_N = 1500` from the crossover in `docs/validation/graph_spectral/REPORT.md`; `test_auto_mode_choice`, `test_refusals` (over-budget dense, dense > 12 000 nodes, `2k+2 >= n`) |
| Directed and signed policies documented, no silent symmetrisation | done | `directed_policy` (default `refuse`), `signed_policy`; `test_refusals` |
| Component counts direct; largest magnitude vs algebraic; partial sums never reported as energy | done | csgraph components on the nonzero pattern; `adjacency_ends` LA/SA/LM; `graph_energy = null` with a note in partial mode |
| k near n, isolates, disconnected graphs, repeated eigenvalues, tiny gaps, null spaces, nonconvergence, degenerate Fiedler vectors | done | per-component solver, deflation-verified multiplicities, analytic isolates; `test_star_and_path_closed_forms`, `test_degenerate_fiedler_on_cycle`, `test_isolates`, `test_nonconvergence_reported`, `test_auto_escalates_to_dense_on_nonconvergence_and_partial_does_not`, `test_dense_component_check_uses_full_spectrum` |
| Subspace and relabelling invariance against dense fixtures | done | `test_relabeling_invariance` (eigenspace projectors) |
| Repeatable benchmark: paths, stars, disconnected blocks, modular, heterogeneous; construction, conversion, solver, serialisation, wall time, peak memory, residuals, accuracy, threads; old 3 000-node boundary plus opt-in larger sizes under a budget | done | `benchmarks/graph_spectral/run.py --large --crossover` → `docs/validation/graph_spectral/{results.json,REPORT.md}` (generated, 2 670 s, 4 CPUs, 2 048 MiB budget, 300 s per case) |
| 24 capabilities with typed contract, reference case, failure case, complexity limit and example; each mapped to an operation | done | `engines/_shared/graph_caps.py` (15 new `graph` algorithms), `network_dynamics.sync_bifurcation`, `experimentation.successive_halving`, `runtime/selector.plan`; manifest `engines/_shared/capabilities.py`; rendered `docs/validation/graph_capabilities.md`; `tests/engines/test_graph_capabilities.py` (27 tests) |
| Exact orbits distinguished from refinement classes | done | `test_automorphisms_orbits_differ_from_refinement_classes` (Frucht graph: 1 refinement class, 12 orbits, \|Aut\| = 1) |
| Node alignment and comparability across sizes; drift calibrated against size- and degree-aware nulls | done | `eigenspace_change` requires identical node sets; `spectral_drift` uses normalised-Laplacian spectra (in [0, 2] for any n) against degree-preserving rewiring matched to the edit count; `test_spectral_drift_null_and_detection` |
| Anomaly capability matrix over the 20 listed dimensions; supported detectors give inputs, baseline, score, supporting changes, uncertainty, limitations; no causal or functional reading of topology | done | `ANOMALY_MATRIX` (11 supported, 6 mapped, 3 unsupported); `anomaly_detection.structural_change_report` (Holm across dimensions, reports when `n_null` cannot reach alpha); `test_structural_change_report_detects_and_declines` |

Commands:

* `python -m pytest -o addopts="" -q -W ignore -p no:cacheprovider tests/engines/test_graph_spectral.py tests/engines/test_graph_capabilities.py` → 42 passed.
* `python benchmarks/graph_spectral/run.py --large --crossover --timeout 300`.

### Benchmark observations (this machine, generated report)

* Accuracy against dense up to n = 3 000: the largest eigenvalue error in partial mode is 4.7e-12, and the
  largest residual is 1.2e-9.
* The old 3 000-node boundary, auto mode, solve time: star 0.06 s, modular 0.47 s, blocks 2.0 s, heterogeneous
  2.2 s. Path takes 11 s: ARPACK does not converge on its tiny gaps, and auto recomputes densely, recorded in
  `escalated_from`. Dense takes 1.7–3.4 s at 383–472 MB peak RSS; partial needs 118–177 MB.
* Crossover, dense vs partial solve time:
  * modular: partial is faster from n = 800 (n = 4 000: 6.8 s vs 1.5 s);
  * heterogeneous: within 15 % up to n = 2 500, and dense is faster at 4 000 (7.4 s vs 8.8 s);
  * partial memory is always lower (n = 4 000: 236 MB vs 739 MB).
* Within the 300 s per-case limit:
  * star solves at 200 000 nodes (10.7 s);
  * path (200 s) and blocks (139 s) at 50 000;
  * modular (13 s) and heterogeneous (83 s) at 10 000.

  Modular and heterogeneous at 50 000, and every family except star at 200 000, timed out. These are the
  honest limits of the shift-invert smallest-Laplacian path (sparse LU fill) on 4 CPUs. Dense was refused
  before allocation at every size above 3 000 under the 2 048 MiB budget.

### Behaviour changes (M4)

* `spectral_analysis` now refuses directed input by default. It used to warn and convert silently. Pass
  `directed_policy: "symmetrize_sum"` (or `"symmetrize_mean"`) to keep the old behaviour explicitly.
* The `spectral_analysis` node limit rose from 3 000 to the shared 50 000 graph limit. Requests are governed by
  `memory_budget_mb` (default 1 024).
* Above 1 500 nodes, `auto` returns the requested ends only. `graph_energy` is then `null` and
  `n_components_from_spectrum` comes from the computed smallest eigenvalues. Pass `mode: "dense"` for the full
  spectrum.
* The algorithm count went from 423 to 441 (catalogs regenerated with `ucip catalog`).

### Remaining risks (M4)

* Smallest-Laplacian partial solves use sparse LU shift-invert. On dense-ish graphs with 50 000 or more nodes
  this exceeded 300 s. No multigrid or LOBPCG-preconditioned path is implemented.
* Automorphism orbits use VF2 pair tests (n ≤ 300). There is no nauty/bliss backend.
* `structural_change_report` nulls rewire the earlier node set only. Node additions and removals are reported
  but not modelled in the null.
* `selector.recommend` is rule-based. `selector.plan` relies on declared or hook estimates, and only
  `spectral_analysis` has an algorithm-specific memory hook among the graph algorithms.
* The successive-halving and bifurcation references use synthetic targets (a known quadratic response, and the
  mean-field Kuramoto Kc = 2γ).

M4 closed: full suite 928 passed, 33 skipped (334 s); `ruff` and `bandit -ll` clean.

## M5: flagship study (structural change as early warning of simulated service loss)

| Requirement | State | Evidence |
|---|---|---|
| Offline deterministic small example, CLI, generated notebook, workbench workflow, opt-in larger benchmark | done | `ucip.studies.structural_change`; `ucip study-structural-change OUT [--large]`, `ucip study-verify OUT`; `examples/21_structural_change_study.py` → `notebooks/21_structural_change_study.ipynb` (`scripts/make_notebooks.py`); `resilience.structural_change_study` + `examples/workflows/structural_change_study.json` + built-in study in the Workflows page; `docs/validation/structural_change{,_large}/` |
| Example count assertions kept meaningful | done | `test_examples_and_generated_notebooks_match`: 21 scripts, and the notebook stems must equal the script stems |
| Synthetic modular dependency networks with redundant paths, churn, seasonality, missing events, event vs ingestion time, explicit demand; benign changes (path removal, shared dependency, load concentration); change and impact labels separate; matched negative controls; no future data or labels in features | done | `generate_run`, `RunLabels`, `visible()`; `test_features_use_only_ingested_data_and_never_labels`, `test_splits_hold_out_families_seeds_and_later_windows` (no control shows loss) |
| Hold out families, seeds and later windows; frozen calibration and budgets; matching window, duplicate policy and misses defined before evaluation | done | `StudyConfig`, `EvalProtocol` (digest), `frozen_calibration.digest`; `test_calibration_is_frozen_before_test_scoring`, `test_matching_window_duplicates_and_misses_are_defined`, `test_constant_alarm_cannot_meet_the_budget` |
| Persistence, traffic, degree, OddBall vs spectral drift, role change, community drift, redundancy loss; ablations | done | `DETECTORS`, `structural_combined`, `traffic_or_degree`, `ablate_*` |
| Precision/recall, false alarms per day, lead time, misses, runtime, memory, bootstrap CIs over independent runs and events | done (runtime and memory as totals and a one-run peak, without intervals) | report tables; `_paired_recall_difference` |
| Detector performance separate from policy benefit; paired policies with equal per-day budgets and seeds, including no action; loss over time, restoration time, cost | done | `simulate_policy` (`no_action`, `reactive_repair`, `alert_reinforce`) |
| Optional temporal link prediction with official split, or an explicit skip | explicit skip | `temporal_link_prediction.status = skipped` (TGB not installed; no licensed copy offline; no download attempted) |
| Replayable report, figures, baseline table, negative results, sensitivity, evidence links; clean replay tested | done | `REPORT.md`, `results.json`, `replay.json`, `figures/example_scores.svg`; `test_clean_replay_reproduces_digest`, `test_replay_detects_changed_protocol`; `ucip study-verify docs/validation/structural_change` → reproduced |

Commands:

* `python -m pytest -o addopts="" -q -W ignore -p no:cacheprovider tests/integration/test_structural_change_study.py` → 10 passed.
* `ucip study-structural-change docs/validation/structural_change` (35 s), then `ucip study-verify` → reproduced.
* `ucip study-structural-change docs/validation/structural_change_large --large` (136 s).

### Observed result (M5)

The simple baseline won. At the frozen 0.05 alarms-per-day budget, the best baseline warned more events than
the structural combination:

| Study | Test events | Best baseline | Baseline recall | Structural recall | Paired difference (95 % CI) |
|---|---|---|---|---|---|
| Small | 6 | traffic_or_degree | 0.83 | 0.50 | −0.33 [−0.83, 0.33] |
| Large | 18 | traffic | 0.78 | 0.50 | −0.28 [−0.56, 0.00] |

Traffic overshot its budget on the test families (large: 0.053 per day, against 0.046 on calibration).
Redundancy loss stayed under budget (0.026). After a post hoc re-set of thresholds on the test split, traffic
still led (large: 0.72 vs 0.50). Redundancy loss carries the structural combination: dropping it takes recall to
0.0 in both studies. In the simulation, alert-triggered reinforcement reduced the loss area from 1.11 to 0.63
for 1.2 edits. Reactive repair reached 0.57 for 11.4 edits.

An earlier version of the protocol counted false alarms per episode. A constant alarm then met the budget, and
persistence, degree and redundancy loss gave identical rows. This was found in the large run and fixed before
the numbers above were produced.

### Remaining risks (M5)

* All data are synthetic. Detector rankings depend on the generator: traffic sees rerouted load directly. No
  claim about real outages is made.
* There are few independent events (6 small, 18 large), so intervals are wide.
* The policy comparison caps edits per day equally, but the policies spend different totals. Spend is reported,
  not normalised.
* Runtime and memory have no intervals. Memory is the peak Python allocation of one run (tracemalloc), not RSS.

M5 closed: full suite 939 passed, 34 skipped (390 s); example 21 runs (exit 0); `ruff` and `bandit -ll` clean.

## M6: durable, governed infrastructure

| Requirement | State | Evidence |
|---|---|---|
| Immutable uploads verified before the metadata commit; orphans handled; retention documented | done | `Store.put_artifact` (read-back hash check before INSERT); `runtime/durability.py` (`orphans`, `collect_orphans` with grace period); `test_corrupted_upload_is_never_committed`, `test_orphans_are_collected_only_after_the_grace_period` |
| Backup and restore verification in a fresh store; ephemeral labels and export path | done | `ucip backup`, `ucip restore-drill` (manifest hash, table counts/digests, every artifact hash, sample record); `test_backup_and_restore_drill` (SQLite and PostgreSQL), `test_restore_drill_detects_a_tampered_backup`; `UCIP_EPHEMERAL_STORAGE` label |
| Scoped project membership; OIDC through an established library | done | `runtime/membership.py`, `core/access.py` (`can_read`/`can_write`/`can_submit`), `api/oidc.py` (PyJWT + JWKS, RS256/ES256 only); `test_scoped_principals_see_only_their_projects`, `test_api_enforces_membership_role_changes_and_revocation`, `test_oidc_tokens_are_verified_strictly`, `test_oidc_memberships_in_store_override_claims` |
| Consistent checks across objects, datasets, job events, caches, workflows, exports and MCP | done (one rule) | all interfaces call `ucip.core.access`; cache hits require the same owner and project; delete, cancel and research approval use `can_write` |
| PostgreSQL RLS with a non-owner role; two fixture tenants; role changes; revocation; SQLite parity | done | `runtime/rls.py`, `ucip rls-install`; `tests/unit/test_rls_postgres.py` (5 tests, executed against PostgreSQL 16): policy = `can_read` for 6 principals, fail-closed connection, cross-tenant write refused, API filtered by the database with the app check disabled |
| No credentials in logs, exports or fixtures | done | `test_backup_holds_no_plaintext_credentials`; a failed OIDC token is not logged (`test_oidc_tokens_are_verified_strictly`); fixtures generate keys at run time |
| Bounded pools, fair scheduling, admission | done | `max_workers`, `max_queue`, `UCIP_MAX_QUEUED_PER_OWNER`; `claim_next(fair_by="owner")`; `test_fair_claim_prefers_the_owner_with_fewer_running`, `test_admission_caps_one_owners_waiting_jobs` |
| Renewable leases, fencing tokens, attempt history, idempotent publication, cancellation, transient-only retry | done | `runtime/leases.py`, JobManager integration; `tests/unit/test_leases.py` (16 with PostgreSQL) |
| Worker loss before and after persistence; exactly one authoritative result | done | `test_loss_before_persistence_gives_exactly_one_authoritative_result`, `test_loss_after_persistence_is_published_once`, `test_job_manager_stale_worker_cannot_overwrite`; benchmark worker-loss run: 0 stale writes accepted |
| Approval and budget state persisted | already present (M2/M3) | research approvals and budgets live in the `research_projects` record; approvals are on the job's stored request |
| Untrusted workloads isolated, external access denied by default | done | `deny_network()` in each isolated worker (network namespace here; Python guard fallback) unless an approval-gated algorithm has its approval; `tests/unit/test_worker_network.py` |
| Shared rate limiting for replicas | done | `SharedRateLimiter` (`UCIP_RATE_LIMIT_SHARED=1`); `test_shared_rate_limiter_is_one_budget_across_replicas` |
| Metrics with bounded labels: queue wait, runtime, failures, retries, cancellation, memory, throughput, transfer, cost per study | done | `runtime/metrics.py`: new peak memory, rejected, retries, leases lost, cancelled, bytes transferred, study cost; throughput from the job counters |
| Mixed-workload benchmarks | done | `benchmarks/queue_mixed/run.py` → `docs/validation/queue_mixed/results_{postgresql,sqlite}.json` |
| Dask/Ray/GPU only on demonstrated need, never in CI | not adopted | no demonstrated need (see runbook) |
| Deployment and rollback runbook, restore drill results, risks; no live deploy | done | `docs/operations/RUNBOOK.md` |

Test environment: a local PostgreSQL 16 cluster was started in this session at 127.0.0.1:55432. With
`UCIP_TEST_DATABASE_URL` set, the PostgreSQL-gated tests ran instead of skipping. Earlier milestones' "skipped"
counts were without it.

### Observed results (M6)

* **Restore drills.** SQLite (20 jobs, 1 MB): verified. PostgreSQL 16 (200 jobs, 20 × 0.5 MB): verified;
  backup took 0.38 s, restore and verification 0.053 s.
* **Fair claiming.** With 2 replicas × 2 workers, 60 bulk jobs and then 6 interactive jobs, fair claiming cut
  the interactive median wait from 35.6 s to 7.0 s on PostgreSQL, and from 35.3 s to 8.5 s on SQLite. Bulk
  median wait rose from 16.2 s to 19.9 s, and throughput was unchanged (1.71 / 1.76 jobs/s).
* **Worker loss.** 6 of 12 jobs were claimed by a lost worker. All 6 were requeued, 12/12 succeeded, the stale
  worker's 6 late writes were all refused, and every job was published once.

### Behaviour changes (M6)

* `can_read` now honours project scope. A principal with any membership record is scoped, and a scoped admin
  no longer sees other projects. Principals without memberships behave as before.
* `POST /engines/{id}/execute` accepts `project_id`. Scoped principals need researcher rights in that project.
* Job cancellation, dataset deletion and research approval/cancel now require write rights. Before, cancel
  and research approval only required read rights.
* Isolated workers have no outbound network unless an approval-gated algorithm's approval is on the request.
* PostgreSQL `init_schema` skips DDL when all tables exist, so a non-owner role can connect.
* Job records gain `attempt`, `attempts`, `lease`, `published_at` and `usage` (payload only; no migration).

### Remaining risks (M6)

See `docs/operations/RUNBOOK.md` § Known risks. In short:

* There was no multi-host or real-IdP test.
* Fair-claim and admission scans are not indexed.
* The network guard falls back to Python where namespaces are unavailable.
* Shared rate limiting was not load-tested.
* Leases depend on replica clocks.

M6 closed: full suite 990 passed, 21 skipped (436 s) with `UCIP_TEST_DATABASE_URL` pointing at the local PostgreSQL 16 cluster; `ruff`, `bandit -ll`, secret scan clean. (The skips are opt-in examples and optional extras, listed by `pytest -rs`.)

## Open gates

Next: M7 (evidence panel, ontology, contracts, integrations).

## M7: evidence panel, ontology, literature, lifecycle, contracts, integrations

| Requirement | State | Evidence |
|---|---|---|
| Evidence panel: split timeline, initialization vs forecast, policy version, baseline, native errors, uncertainty, passed and missing checks, conflicts, reproducibility, data tables, job links | done | `apps/web/src/components/EvidencePanel.tsx` (Evidence tab of an investigation) reading `ucip.result-summary/1` from `evidence/summary.py`; every value is copied from the record, and a missing value shows its reason |
| Chart downsampling and full-resolution export | done | display-only min/max bucketing (`lib/evidence.ts::displayIndices`), notice of points shown, CSV of stored points, link to the full-resolution evidence artifact; `evidence.test.ts` (vitest, 4 tests), `test_api_openapi_and_web_agree` (export hash = evidence hash) |
| Legacy records and unavailable optional services | done | `summarize` marks legacy records with warnings and accepts minimal records; `optional_services` lists what is unavailable; schema-checked in `test_discovery_summary_conforms` |
| OpenAPI, SDK, CLI, MCP and web updated together | done | `GET /discovery/runs/{id}/summary`, `UCIP.evidence_summary`, `ucip evidence-summary`, MCP `get_evidence_summary`; `test_sdk_cli_and_mcp_agree`; the web schema constant is checked against Python |
| MCP applies the same read and write rule | done (gap fixed) | `get_job` and `cancel_job` previously skipped the owner check; `test_mcp_applies_the_read_rule` |
| Ontology: theories, equations, variables, constraints, datasets, observations, claims, experiments, interventions, approval records | done | UCIP ontology 0.2.0 (`engines/knowledge_graph.py`) plus SHACL shapes for Claim, SourceVersion and ApprovalRecord; `test_graph_conforms_to_shapes` |
| Versioned citations, contradiction queries, claim-to-input traversal | done | `knowledge/evidence_graph.py` (`citation`, `contradictions`, `claim_inputs` via SPARQL property paths); `test_graph_contradictions_citations_and_traversal` |
| Local literature retrieval on licensed fixtures; passage grounding; date, version and correction status | done | `knowledge/literature.py` (BM25, latest version by default, retracted never supports); `examples/literature_fixtures/corpus.json` (invented sources, CC0, labelled); `ucip literature` |
| Irrelevant documents, contradictory evidence, abstention | done | `test_irrelevant_and_retracted_only_questions_abstain`, `test_contradictory_evidence_is_reported_not_resolved`, `test_grounded_answer_cites_passage_version_date_and_correction` |
| Generated text cannot alter results, approvals or hypothesis status | done | retrieval and graph building are pure; `test_literature_cannot_alter_results_approvals_or_hypotheses` fingerprints the store before and after |
| Research lifecycle, question to reporting, on the existing roles | done (map); partial (stages) | `discovery/lifecycle.py`: 18 stages, 12 implemented and 6 partial, each with its gap stated; `test_every_lifecycle_stage_is_mapped_honestly` |
| Planner vs fixed workflow under equal budgets: replication rate, spurious support, time, cost | done | `studies/planner_comparison.py`, `benchmarks/planner_comparison/run.py` → `docs/validation/planner_comparison/`; `test_planners_respect_equal_budgets_and_report_all_metrics` |
| Versioned JSON Schema contracts (graph snapshot, event stream, run request, evidence bundle, result summary, approval decision) | done | `contracts/v1/*.schema.json`, `ucip.contracts.validate` (schema plus semantic rules); `test_every_contract_is_a_valid_versioned_schema`, `test_semantic_rules_beyond_the_schema` |
| End-to-end fixture NDE → UCIP → CII with an independent AEGIS-T2A approval boundary | done (synthetic) | `integrations/critical_infrastructure.py`, `integrations/approval_boundary.py` (Ed25519; UCIP holds the public key only); `test_actions_are_gated_by_the_independent_boundary_and_stay_disabled` |
| Mappings for Complexity Atlas, Cloud Ontologies, MarketAnalytics360, Regulatory Intelligence, Disease Intelligence Graph, AI Ecosystem Intelligence, defensive monitoring | documented, **unverified** | `docs/integrations/MAPPINGS.md`; no compatibility is claimed, because no real schemas were available for contract tests |
| External actions disabled | done | `EXTERNAL_ACTIONS_ENABLED = False`; the best case is a recorded dry run; the test blocks `socket.create_connection` |

### Observed results (M7)

* **Planner comparison** (5 seeds × 18 synthetic questions, 260 jobs per planner per seed):

  | Planner | Supported | Replicated by oracle | Spurious | Mean recall | Jobs | Seconds |
  |---|---|---|---|---|---|---|
  | Adaptive | 30 | 30 | 0 | 0.50 | 1195 | 47.4 |
  | Fixed | 22 | 22 | 0 | 0.37 | 1190 | 48.7 |

  The adaptive planner's advantage is ordering alone. It investigates the questions its screen ranks
  strongest first, so more strong laws fit inside the budget. Neither planner promoted any weak law (slope
  0.35, noise 1.0), so recall cannot exceed 0.50 in this design. The null questions produced no spurious
  support under either planner, so this design does not tell the planners apart on spurious support.
  The adaptive planner is deterministic code, not a language model.
* **Literature fixtures.**
  - Of 4 probe questions, 2 abstain: one irrelevant, one covered only by a retracted source.
  - 1 is grounded, citing a corrected version.
  - 1 is contested, citing both sides.
  - The contradiction search finds 1 current contradiction and 2 when superseded versions are included.

### Behaviour changes (M7)

* The UCIP ontology is now version 0.2.0. It adds 10 classes, so the ontology summary now counts 20.
* The MCP `get_job` and `cancel_job` tools return "not found" for jobs the principal may not read. Before,
  they returned any job.
* `list_datasets` and `list_hypotheses` in MCP are filtered by the read rule.

### Risks (M7)

* The evidence panel is covered by unit tests of its pure helpers and a production build. No browser test
  drives the rendered panel yet.
* Contradiction detection uses curated, structured claims. It does not extract claims from free text.
* The integration mappings are proposals until they are tested against the real schemas.

M7 closed: full suite 1010 passed, 21 skipped (412 s; the skips are the opt-in example runs) with PostgreSQL enabled; web `vitest` 4 passed, `npm run build` clean; `ruff`, `bandit -ll`, secret scan clean.

Next: M8 (executable coverage registry for every engine algorithm).

## M8: scientific acceptance matrix

**State: closed (infrastructure and first acceptance pass). Not closed: the 19 known failures and 5 algorithms that no test executes.**

### Delivered (M8)

* `packages/ucip/src/ucip/coverage/acceptance.json` turns the review table into one row per engine (40). Each
  row records the review status and algorithm count, the proposed test, the supported range, the known
  failures, the gaps and the required test IDs.
  - The required-test lists hold 177 tests.
  - The review status column is kept as the review baseline only.
* `ucip.coverage.registry` reconciles the matrix with the live catalog. The catalog has 442 algorithms; the
  review table had fewer in several engines (graph 32 against 17, for example).
  - For each algorithm it records the implementation, dependency availability, the tests that executed it
    (traced in-process), the test types, reference sources, supported range, known failures, the last
    revision at which it passed, and gaps.
* `tests/acceptance/test_accept_<engine>.py`: 40 files. Each has at least one reference or metamorphic test
  and one edge-case test.
  - The references are independent: closed forms, exact enumeration, mpmath, scipy, brute force, or
    published test sets such as the IVP test set.
  - Totals: 157 passed and 21 strict xfails.
* `scripts/check_coverage.py` is the CI check. It fails when:
  - an engine has no mapping;
  - a matrix row no longer matches the catalog;
  - a required test did not run, or did not pass;
  - a row has no passing reference/metamorphic test or no passing edge test;
  - something regressed against the previous registry.
* The check is wired into `.github/workflows/ci.yml`.
* Correction (2026-12-30): this entry first said the CI workflow had not been executed. That was wrong. CI runs on
  every push to `claude/**`, and every run on this branch since the roadmap began had failed. See "CI remediation"
  below.
* `docs/validation/coverage/{registry.json,REPORT.md}` are generated by the script, never edited by hand.

### Measured (M8)

* Of 442 algorithms:
  - 437 are executed by at least one test.
  - 107 have a reference, metamorphic or published-data test.
  - 90 are exercised by an edge-case acceptance test.
* Five algorithms are executed by no test: `effect_size`, `traversal`, `clustering`, `stuart_landau` and
  `heatmap`.
* One engine test does not certify the rest of its engine. The registry lists per-algorithm coverage, so the
  335 algorithms without an independent reference test remain visible.

### Known failures found in M8 (strict xfail, engine code not changed)

| Engine | Failure |
|---|---|
| numerical | E5 is unresolved: every method reports success but misses the reference by about 2e4 to 2e5 tolerance units. It is flagged only when `global_error_check` is on. |
| statistical | HC3 with a leverage-one observation returns a finite SE with no warning. |
| probability | A single MH run on well-separated modes stays in one mode and passes R-hat and ESS. |
| network_dynamics | Floating-point window bounds let a future event into a past snapshot (window 0.1). |
| system_dynamics | A dt that does not divide the horizon ends the run early without a warning. |
| temporal | The as-of join is unstable with duplicate right-hand timestamps. |
| temporal | Interval durations are 1000x too small under pandas 3. |
| spatial | Points outside the CRS area of use are not reported. |
| spatial | `auto_utm` picks the wrong zone at the antimeridian. |
| symbolic_computing | Real-domain log equation keeps the extraneous root x=-1. |
| symbolic_computing | The limit of sin(1/x) at 0 is reported as existing. |
| game_theory | `support_enumeration` misses equilibria of generic games while labelled exact. |
| game_theory | `vertex_enumeration` raises TypeError on the all-zero game. |
| machine_learning | Duplicate records cross random CV folds (CV accuracy 0.93 on random labels). |
| resilience | Greedy restoration is 3.5% below the exact optimum on a feeder tree. |
| digital_twin | No stale-state warning. |
| digital_twin | `replay` silently fuses out-of-order readings. |
| digital_twin | `calibrate` fails whenever a lower bound is -inf. |
| visualization | `time_series` has no tabular alternative. |

The largest gaps the acceptance tests exposed:
* no grouped or nested CV;
* no cluster-robust covariance (since added: `robust_se="cluster"`, CR1 with G - 1 df, checked against a direct sandwich computation);
* no analytic Jacobian input for ODEs;
* no warm-up detection;
* no exact restoration scheduler;
* no named graphs in the knowledge graph;
* the result cache can hide runtime faults for the same owner;
* no native handling of missing samples in signal processing.

M8 closed: full suite 1168 passed, 21 skipped, 21 xfailed with PostgreSQL enabled, then 1 registry unit-test
fix; acceptance 157 passed, 21 xfailed (59 s); coverage check passed.

## M9: verification and release decision

**State: local verification complete. The release recommendation is below. CI and independent replication
are not done.**

### Delivered (M9)

`scripts/verify_release.py` runs every command in the brief through `uv run`, plus the web build and tests,
`git diff --check`, and the coverage check. It writes the following to `docs/validation/release/`:
* `VERIFICATION.json` (commands, exit codes, durations);
* `test_counts.json` (passed, failed, skipped, unavailable, xfailed, external validation, independent
  replication);
* `skip_ledger.json` (every skip with its reason and whether it is expected);
* `provenance.json` (git revision, Python, the pip-freeze digest, tool versions, hardware, seeds and
  precision policy);
* `benchmark-report.md`, which carries a section on negative and mixed results so those stay visible;
* `REPORT.md`.

Gates (any failure exits non-zero): every command succeeded, no failed tests, no unexpected skips, and the
required evidence is present.

### Measured (M9, local run of 2026-12-29)

* All 10 steps exited 0: discovery, cross-engine, ruff, the full suite (419 s), the examples (133 s),
  benchmarks (180 s), the catalog, the web build and tests, the diff check and the coverage check.
* Test counts: 1171 passed, 0 failed, 0 errors, 21 skipped, 0 unavailable, 21 xfailed.
  - 314 passed tests are marked as external validation.
  - 94 are marked as independent replication within the suite.
  - **These marks are test categories, not replication by an independent party.**
* All 21 skips are expected: they are the opt-in example tests in the default run, and the same examples
  passed in the `UCIP_RUN_EXAMPLES=1` step.
* Hardware: 4 logical CPUs (Xeon, 2.3 GHz), 15.7 GiB memory, Linux x86_64. Precision: float64 throughout.
* The recorded run is at commit 8116d50 (first run at 253514c, same counts). The run records
  `uncommitted changes: True` because it writes its own outputs (benchmark report, coverage registry)
  before provenance is captured; no source file differed from the commit.
* `uv run` resolved a `uv.lock` during the run. Its digest is in the provenance file. It was not committed.

### Release recommendation

| Use | Recommendation | Basis |
|---|---|---|
| Local research use | **Acceptable with stated limits** | All gates pass locally. Known failures and weak discovery results are recorded and visible. |
| Shared pilot | **Not yet** | CI is green as of 6bff74d (see "CI remediation"). OIDC is tested only against a local issuer. There has been no independent review of security or operations, and no independent replication of the flagship study. One known failure (E5) stays open and is documented. |
| Production | **No** | No deployment, security, performance or operational requirement has been independently satisfied. |

Next open gate: run the CI workflow on GitHub and get a green run. Then fix the known failures in priority
order (silent wrong answers first: the temporal 1000x unit, game-theory "exact" labels, the snapshot leak,
the digital-twin out-of-order fusion, duplicate leakage in CV), then an independent replication of the
flagship study.

## CI remediation and known-failure fixes (2026-12-30)

### Status

First fully green CI run on this branch: run 52704273029 on 6bff74d (all jobs: python 3.11 and 3.12, with the
coverage gate and examples; postgres, including the shared-queue step; security; web; web-security). The runs on
5f8e0da (52704758445) and 8ef9926 (52706203778) are also green.

### What CI showed

CI runs on every push to `claude/**`. It was green on main at 64d833b, and every run on this branch since the
first roadmap commit (8802727) failed. The handoff at the end of M9 said CI had never run; that was false and
is corrected above. Causes:

| Cause | Kind | Fix |
|---|---|---|
| uv resolved numba 0.63.0b1, a pre-release whose metadata lacks numba's `numpy<2.6` bound, with numpy 2.6.0. antropy then failed at import (`np.row_stack` removed), which broke complexity, anomaly-detection and temporal tests and made acceptance collection error out | dependency drift | `numba>=0.68` in the `complexity` extra, so the resolver keeps numpy at 2.5.x |
| pillow 13.0.0 CVE-2026-137940 (ImageMath INT32_MIN / -1 crash); no fixed release exists | dependency advisory | `scripts/audit_python.py` with `security/audit_exceptions.json`. The exception lapses when a fix is published, when its review date (2027-01-31) passes, or when UCIP code references `ImageMath`; `tests/unit/test_audit_exceptions.py` |
| vitest 3 (added in M7) pulled vulnerable `@vitest/mocker` and `tinypool` | introduced in M7 | vitest ^5.1.2; `npm audit` reports 0 vulnerabilities |
| `test_rls_postgres` built the application role's URL by replacing the literal `ucip_admin@`, my local superuser. On CI (user `ucip`) the "application" connection stayed a superuser, which bypasses RLS | test bug (M6) | URL built with `urlsplit`; the fixture now asserts the application role is not a superuser and has no BYPASSRLS |
| `test_rescore_legacy` reads the whole store; in the CI PostgreSQL job every test shares one database | test isolation (M1) | `isolated_store_url` in `tests/conftest.py`: a fresh database under `UCIP_DATABASE_URL`, private SQLite otherwise |
| `test_evidence_replay`: an identical investigation elsewhere in the shared database served the jobs from cache, and a cached original is correctly never counted as an independent replication | test isolation (M3) | same isolated store |
| `test_replay_agrees_with_a_fresh_policy2_rerun` on Python 3.11 (numpy 2.4.6, scipy 1.17.1): rerun differs from the stored fixture by 9.3e-6 relative, against a 1e-6 tolerance | cross-stack round-off | tolerance 1e-4 for this cross-environment comparison, with the measured drift in the test. Exact origin-point removal is still checked on one stack |

| `test_degenerate_designs` on Python 3.11: statsmodels' QR fit raises `LinAlgError` on an exactly collinear design with numpy 2.4.6 and returns NaN with 2.5.5 (found locally; CI stopped before reaching it) | engine fragility (cross-stack) | `statistical.regression` finds the rank of X by SVD before fitting, fits rank-deficient OLS by pseudo-inverse and nulls SE, statistic, p and CI exactly for the coefficients that touch the null space. The intercept of `[1, x, 2x]` keeps its SE on both stacks |

| First run after these fixes (8ada834): tests passed on Python 3.12. The coverage gate then failed because the two required E5 tests skip without the IVP test-set files, which CI never fetched (licence: research use only, so they are not committed) | CI gap (M8) | CI fetches them with `scripts/fetch_ivp_testset.py`, which checks each file against the committed SHA-256 manifest, behind `actions/cache` |
| Same run: the PostgreSQL job never started; the AWS public mirror refused the anonymous image pull ("Data limit exceeded"), as Docker Hub had (429) | CI infrastructure | PostgreSQL from the Ubuntu archive on the runner; superuser `ucip`, trust on loopback only |

| Second run (7c2d39e): PostgreSQL job green. Python 3.11 failed twice. The legacy rerun drifted 1.7e-4 relative on the runner (9.3e-6 locally, same package versions). `test_global_error_check_flags_rober_at_loose_tolerance`, which ran for the first time, assumed that BDF at 1e-6 diverges on ROBER. It does locally (y1 off by 3.3e7) but not on the runner | platform-dependent tests | Rerun tolerance: first 1e-6 on the fixture's package versions and 1e-3 elsewhere. That was wrong: on 814fe4e a runner with the same versions drifted 7.5e-6, because round-off depends on the CPU and BLAS kernels, not only on versions. Now 1e-3 everywhere, with all four measured drifts recorded in the test. ROBER: the check's verdict must match the true error against the published reference (flagged when above 1e3x tolerance, passed when below 10x) |

| Third run (68fcf36): Python 3.11 and 3.12 green, coverage gate included. The PostgreSQL full suite died with a segmentation fault in `tests/unit/test_shared_queue.py`: a job worker was publishing a result through `Store.modify` while the test's stores were being closed. `JobManager.close()` returned without waiting for its threads, `SQLiteBackend.close()` closed the shared connection without taking its lock, and one test never closed its manager | real defect (runtime) | `SQLiteBackend.close()` takes the lock, so it waits for an open transaction, and later use raises `ProgrammingError`. `JobManager.close(wait_s=...)` stops local workers with end markers and joins every thread. The shared-queue tests close and join all their managers before closing stores; `test_close_with_wait_stops_every_thread` covers both queue modes |

Test-isolation caveat found locally: three tests (`test_execute_memory_option_validated`,
`test_register_persists_before_fitting_and_classifies_test_access`, `test_dataset_ingest_profile_and_refs`) fail
when `UCIP_DATABASE_URL` points at a database that already holds results from earlier runs (cache hits and
dataset deduplication return older records). They pass on a fresh database, which is what CI provides each run. Fixed: their stores now use the
isolated-database fixtures, so they also pass against a database full of earlier results (checked against the
reused local database). `Platform.close(wait_s)` stops and joins the job manager and then closes the store. The
module fixtures that own an isolated database call it before the database is dropped, which removes the
"database does not exist" errors that leftover workers logged after teardown.

Reproduced locally before fixing, in a fresh venv resolved the way CI resolves it, with a PostgreSQL superuser
named `ucip` as on CI, and in a Python 3.11 venv.

### Known failures fixed (18 of 19)

| Engine | Was | Now |
|---|---|---|
| temporal | interval durations 1000x too small under pandas 3 (`asi8 / 1e9`) | `seconds_between()` divides by `timedelta64(1, "s")`, independent of the index unit; tested for ns, us, ms and s |
| temporal | as-of join with duplicate right timestamps chose an arbitrary row | stable sorts (the last row supplied wins) and a warning counting duplicates |
| game_theory | `support_enumeration` (nashpy) missed equilibria of generic games while labelled exact | UCIP's own enumeration of equal-size supports with verified best responses and degeneracy flags; agrees with the independent brute force; also used for ESS classification |
| game_theory | `vertex_enumeration` crashed on the all-zero game | the failure is caught; equilibria come from support enumeration, with a degenerate-game warning naming the failure |
| network_dynamics | float window bounds put an event at t = 0.3 into the [0.2, 0.3) snapshot | `window_index()` snaps quotients within 1e-9 of a boundary; bins assigned in one pass; tested on 4000 decimal boundaries. Events before t0 are now counted and warned |
| digital_twin | no stale-state warning | beliefs report `last_reading_time`, `seconds_since_last_reading` and `stale`; the default threshold is 10x the median interval between actual readings (`stale_after_s`) |
| digital_twin | `replay` fused out-of-order readings at the wrong time | refused, naming the offending sample, as `assimilate` does |
| digital_twin | `calibrate` failed for any -inf lower bound | the start is nudged only off finite bounds |
| machine_learning | duplicate records crossed CV folds (0.93 accuracy on random labels) | `supervised` takes `groups` and by default keeps identical feature rows together (GroupShuffleSplit plus StratifiedGroupKFold or GroupKFold), reporting `grouping`. `duplicate_policy="allow"` restores row-wise splits with a warning. Unchanged when there are no duplicates |
| statistical | HC3 with a leverage-one point reported a finite SE | failed check `hc3_leverage_below_one`, `max_leverage` and a warning naming the observations |
| system_dynamics | a dt not dividing the horizon ended the run early without a word | `TimeSpec` refuses it and suggests a dt or stop that divides the horizon |
| symbolic_computing | the real-domain log equation kept x = -1 | real-domain solutions are checked on every function application and fractional power; excluded roots are listed and warned |
| symbolic_computing | the limit of sin(1/x) at 0 was reported as existing (`AccumBounds`) | `exists: false`, with `accumulation_range` and a warning |
| spatial | points outside the CRS area of use were not reported | counted for the source and target CRS (antimeridian-crossing areas handled), with a warning check |
| spatial | `auto_utm` chose zone 31 for a cluster at 179.9E/W | circular mean of longitudes; lon 180 maps to zone 60 |
| visualization | `time_series` had no tabular alternative | a table with one row per bucket holding each series' min, max and mean, so no stored extreme is lost |

| probability | a single `metropolis_hastings` run started in one of two modes 24 apart passed R-hat and ESS with the posterior mean in one mode | after sampling, a mode probe runs local optimisations (Nelder-Mead) from 16 Latin-hypercube starts over a region several times wider than the draws. A mode within e^5 of the best sampled density, outside the visited range, fails the warning check `no_unvisited_mode_found` and is listed in `unvisited_modes`. The draws, summaries and `log_density_evaluations` are bit-identical to before (tested), so no seeded result changes; the probe's cost is reported separately. Flagged on 10 of 10 seeds; no false alarm on a normal target or the mixed a=1 mixture over 5 seeds each. It can miss modes; finding none proves nothing |
| resilience | no strategy attained the optimum: greedy was 3.5% below it on the feeder, and no exact scheduler existed | new `exact` strategy: dynamic programming over sets of restored nodes, with the same crew batching, up to 12 damaged nodes (refused above that, never replaced by a heuristic). It equals exhaustive enumeration of all 7! orders for crews 1, 2 and 3 and all 6! on the feeder. When it runs, the other strategies report `optimality_gap`. Greedy stays a heuristic |

Still open (1):

* numerical E5. Two remedies were tried and failed (scratch measurements, not committed code). Integrating in log
  time (tau = ln t) with scipy Radau, BDF and LSODA left the end point 1.9e3 to 1.2e4 tolerance units off.
  Tightening atol to 1e-30, 1e-36 and 1.1e-40 (the reference's own atol) left 7.8e2 to 2.6e4. The solutions
  violate the invariant y3 = y2 - y4 (f3 = f2 - f4) from t of about 1e11. The reference was computed in extended
  precision (unit round-off 1e-19, rtol 1.1e-18), so E5 is most likely out of reach for double-precision scipy
  solvers. It stays an explicit unresolved case, and the engine's global error check flags it.

### Behaviour changes

* `machine_learning.supervised`: data with identical feature rows now get entity-disjoint splits by default, so
  their scores change (they were optimistic). New outputs: `grouping`. New inputs: `groups`, `duplicate_policy`.
* `system_dynamics`: models whose dt does not divide `stop - start` are refused. They used to end early.
* `digital_twin.replay`: decreasing timestamps are refused. Beliefs gain four fields.
* `game_theory.nash_equilibria` with `support_enumeration` can return more equilibria than before (the missing
  ones), and its backend string changed, so cached results for it no longer match.
* `symbolic_computing.solve` (real domain) can return fewer solutions. `limit` can return `exists: false` where
  it said true.
* `spatial.coordinate_transform` can warn where it was silent, and `auto_utm` can choose another zone.
* `temporal`: interval statistics change by a factor of 1000 under pandas 3. Records computed with pandas 3 before
  this change need reevaluation.
* `statistical.regression` with HC3 can fail validation where it passed.
* `probability.metropolis_hastings` gains outputs `unvisited_modes` and `mode_probe_log_density_evaluations`, and
  can end in `warning` where it ended `passed`. Draws and summaries are unchanged.
* `resilience.restoration_ordering` accepts strategy `exact`, and then reports `optimality_gap` for the others.

### Regression: cluster-robust errors and rank reporting

* `robust_se="cluster"` with `clusters`: the CR1 sandwich (small-sample factor G/(G-1) (N-1)/(N-K)), with t
  intervals and p-values on G - 1 degrees of freedom. Fewer than 30 clusters gives a warning, since CR1 is biased
  downward then. `test_cluster_robust_standard_errors_match_the_sandwich` checks it against a direct computation
  of the sandwich, relabelling invariance, and the reduction to HC1 with one observation per cluster. Missing,
  mis-sized or single-cluster labels are refused.
* A rank-deficient design now reports `design_rank`, a failed `full_rank_design` check, `identifiable` per
  coefficient and a warning naming the coefficients that cannot be identified. Before, only the VIF warning
  showed. The matrix gap that said such designs return "meaningless estimates (~5.7e14)" was stale since the
  rank fix earlier tonight; it now describes the current behaviour.

### Reasoning: undecided results

Two mislabellings from the matrix gaps are fixed:
* `constraint_reasoning` labelled a solver "unknown" `formally_derived`.
* `entailment` and `consistency_check` turned "unknown" into an execution error.

Now all three report `epistemic_status: "undecided"`, verdict `unknown` (or `consistent: null`), the solver's
`reason_unknown`, a failed `decided` check and a warning.

Entailment no longer gives up when the KB's consistency is undecided. If KB ∧ ¬q is unsatisfiable, then KB ⊨ q, and
the same holds for ¬q. The acceptance test proves `x + y >= 2` and refutes `z < 1` against the Fermat n=3 premises,
which z3 cannot decide.

Two further bugs turned up on the way:
* In the optimisation branch, the unknown path referred to an undefined solver.
* Solution enumeration said `enumeration_complete` when the solver stopped with "unknown". It now requires a proof
  that no further model exists.

### ODE: exact Jacobian and per-state tolerances

* `ode_solve(jacobian="symbolic")`: for Radau, BDF and LSODA, the exact Jacobian comes from differentiating the
  parsed right-hand side with sympy. It is refused for explicit methods, and for expressions without a
  closed-form derivative.
* `atol` also accepts one value per state, and the global-error check scales by it. `njev` and `nlu` are reported.
* Tests:
  * `test_symbolic_jacobian_is_exact_and_used`: matches the hand-derived Robertson Jacobian to 1e-14, is
    actually called by the solver, agrees with finite differences and with the Hairer–Wanner values at t = 40.
  * `test_per_state_atol`: equal per-state values reproduce the scalar result bit for bit; bad entries are refused.

E5 with the exact Jacobian is another negative result (tolerance ratio, finite differences → symbolic):

| method | rtol 1e-8, atol 1e-24 | rtol 1e-10, atol 1e-26 |
|---|---|---|
| Radau | 2.4e5 → 67 | 8.1e3 → 7.2e5 |
| BDF | 2.4e4 → 2.1e3 | 5.6e4 → 1.5e6 |
| LSODA | 4.7e4 → 1.9e4 | 4.1e5 → 3.4e4 |

The exact Jacobian helps at the looser tolerance, but no run meets the tolerance (ratio ≤ 1), and tightening it
often makes things worse. E5 stays the one known failure; its test is unchanged.

### Queue simulation: M/G/1 theory and overload for every distribution

* Bug fixed: the unstable-queue warning came from the Erlang-C theory, so it existed only for exponential service.
  An overloaded M/D/1 or lognormal queue reported steady-state intervals with no warning at all. Stability now
  comes from rho = lambda / (c mu) for every distribution, with a `stable_queue` check. When rho ≥ 1, each summary
  row has `estimand: finite_horizon_mean` and its interval says it describes this horizon only.
* M/G/1 (one server, deterministic or lognormal service) gets `theory_mg1` by Pollaczek–Khinchine. It is compared
  with the simulation the same way Erlang C is. None is claimed for c > 1, which has no exact formula.
* Tests: `test_mg1_matches_pollaczek_khinchine` (lognormal cv 2, rho 0.6, Wq = 3.75) and
  `test_overload_is_flagged_for_every_service_distribution`.

Negative result: MSER-5 warm-up detection was implemented and rejected.

| ρ | MSER-5 on | truncation points | for comparison |
|---|---|---|---|
| 0.9 | each replication, 8 per seed | 0.1 to 1,908 | test bias −0.80 with no warm-up |
| 0.9 | replication-averaged series | 12 to 114 across seeds | |
| 0.5 | replication-averaged series | 2 to 333 | relaxation time about 12 |

MSER minimises mean squared error, which is not the point where the bias ends. A warning built on it would mostly
react to noise, so none ships, and the gap stays open.

### POMDP: an exact reference for two-state problems

`test_pomdp_bounds_bracket_the_exact_value` adds an independent exact solver for two-state POMDPs. It runs
infinite-horizon value iteration with full cross-sum backups, pruned to the exact upper envelope of alpha lines
(convex hull trick), and stops when the sup-norm change at every breakpoint is below 1e-10.

* Tiger problem, γ = 0.95: V*(0.5) = 19.37137, with 9 alpha vectors. The optimal policy listens when uncertain
  and opens the door once sure.
* PBVI is a lower bound and QMDP an upper bound at every query belief, on tiger and on four random two-state
  POMDPs.
* The PBVI gap on tiger is 1.8e-7, measured with a 21-point grid.

A first version took 254 s: round-off duplicates multiplied through the cross-sums. Pruning lines that are maximal
only on intervals narrower than 1e-9 brings it to 1.4 s, with the same value to 13 digits.

### Temporal: named IANA time zones

Five temporal algorithms take `timezone`: representation, resample, rolling window, point-in-time join and event
intervals. With a zone given:
* Timestamps without a UTC offset are wall-clock times in that zone, with daylight-saving rules from zoneinfo.
  Timestamps with an explicit offset keep it.
* A local time that a daylight-saving change skips or repeats is refused, naming the time; it is never guessed.
* An unknown zone is refused.
* Without a zone the behaviour is unchanged: naive times are UTC.

`test_named_time_zones` covers New York summer and winter offsets, the one-hour gap across spring-forward, a
Berlin bare date as local midnight, and both refusals. While writing it I found that a naive offset regex treated
bare dates such as `2026-01-01` as carrying offset `-01`. The pattern now requires a clock time first.

### Network SIR: exact final-size distribution

`test_discrete_network_sir_matches_exact_enumeration` enumerates the engine's synchronous discrete-time SIR
exactly, propagating the probability of all 3^5 states of a five-node graph. 2,000 engine runs fit the resulting
final-size distribution: chi-square 1.91 on 4 degrees of freedom, p = 0.75. Checked by hand: P(size 1) = 0.212,
which is (0.549 × 0.221) / (1 − 0.549 × 0.779).

### Knowledge graph: named graphs

`build_graph` and `sparql_query` accept TriG and N-Quads through an rdflib Dataset:
* `build_graph` reports triples per named graph and serializes only in a quad format. Asking for Turtle or N-Triples
  output, which would drop the graph names, is refused.
* SPARQL follows dataset semantics: the default graph is the unnamed one, and `GRAPH ?g` reaches the named ones.
* Every other algorithm refuses quad input rather than merging the graphs.

`test_named_graphs_round_trip_and_query` checks a TriG → N-Quads → TriG → N-Quads round trip with identical quads,
per-graph and default-graph queries, and the refusals.

### Causal: bootstrap interval coverage

`test_bootstrap_interval_coverage`: across 100 confounded datasets with true ATE 2, the 95% percentile-bootstrap
intervals covered the truth 92 times for regression adjustment, 93 for IPW and 94 for AIPW. Over 300 datasets
the range was 0.92–0.947. That is a mild undercoverage, recorded as a gap; the test requires at least 85 of 100.

### Display downsampling keeps extremes and gaps

The shared `downsample` helper, used by 76 call sites for charts, took a uniform stride, so a single-sample spike
could disappear from a chart. With an x axis and series, it now keeps every bucket's minimum, maximum and first
missing (NaN) sample of each series, plus both endpoints, in order. Single-array samples, used for histograms and
box plots, keep the stride, which leaves the sample unbiased.

Three tests that asserted the old behaviour were updated, including the one that showed the spike being dropped.
They now assert:
* every displayed point is a stored sample;
* each series' stored minimum and maximum are displayed;
* every NaN still shows as a gap.

The time-series warning says what is kept.

### Intervention comparison: per-run outcome distribution

Each scenario of `intervention_comparison` now reports:
* the per-run `attack_rates`;
* the 5/25/50/75/95% quantiles;
* `major_outbreak_probability`, with a `major_outbreak_threshold` input as in `network_epidemic`.

Outcomes are often bimodal, early extinction versus a major outbreak, and the mean alone hides that. This is
asserted in `test_paired_intervention_seeds`.

### Optimization: time-limited MILP

`test_time_limited_milp_reports_its_gap` runs a 120-variable multi-dimensional knapsack stopped at 0.2 s. It is
reported as `time_or_node_limit`, never as optimal. The reported gap equals |bound − incumbent| / |incumbent|
(measured: 0.011), and the dual bound lies above the incumbent. Both the gap and the optimality checks fail. If a
faster machine closes the problem, the test instead requires the gap to meet the tolerance.

### Job cache: entry visible with the status (race fix)

CI on 399ea13 (Python 3.12) failed `test_cache_identity_seed_policy_and_scope`: a request repeated right after
`run_sync` returned missed the cache. The cause was the order of writes. The worker set the job's status to
succeeded first and wrote the cache entry afterwards, so a caller that saw the status and resubmitted
immediately could miss.

The entry is now written before the status. Lookups serve an entry only for a succeeded job, so an entry whose job
then loses its lease is never served. `test_cache_entry_is_visible_when_the_job_is` delays the cache write: it
fails every time on the old order and passes on the new.

### Symbolic integration: non-convergent definite integrals

The integral of 1/x over [-1, 1] came back as `nan` with `found=True`, `numeric` set to nan, and no warning. The
same happened to any result that is not a finite number: `oo`, `zoo`, or an `AccumBounds` such as the one for
sin(x) over [0, oo). Each definite result now carries a `convergence` field:
* `convergent`: the only case reported as found, with a numeric value.
* `divergent`: ±oo.
* `undefined`: nan or zoo.
* `oscillating`: AccumBounds.

The three non-convergent cases also give a specific warning and a failed `integral_converges` check. The
acceptance test covers 1/x and 1/x² over [-1, 1], sin(x) and exp(−x) over [0, oo).

### Machine learning: entity-disjoint CV in model selection and search

`model_selection` and `hyperparameter_search` split rows independently, so duplicated records could appear in
both the training and evaluation folds. Only `supervised` guarded against this. Both now take `groups` and
`duplicate_policy`, like `supervised`:
* With `groups`, rows of one entity stay in the same fold.
* Without them, identical feature rows stay together by default.

Both use `StratifiedGroupKFold` for classification and `GroupKFold` otherwise, and report `grouping`.
`duplicate_policy='allow'` keeps the old behaviour and warns that scores may be optimistic.

`test_selection_and_search_keep_duplicates_in_one_fold` uses pure-noise labels with every record tripled.
Entity-disjoint CV stays below 0.70 accuracy, the chance level being 0.5. Row-wise 1-NN search scores above 0.85,
which is the leak this prevents. Fewer groups than folds is refused.

### Machine learning: nested CV in hyperparameter search

`hyperparameter_search` takes `nested_folds`. With it set, the whole search is rerun inside each outer training
fold and scored on the held-out outer fold. Outer folds are group-aware, like the inner ones. The engine reports
`nested_cv`: mean, std, per-fold scores, the parameters selected in each fold, and `optimism`, which is
best_score minus the nested mean. It warns when the selected parameters differ between folds.

Measured on pure-noise labels (120 rows, 10 k-NN candidates):

| Estimate | Accuracy |
|---|---|
| best_score | 0.575 |
| nested mean | 0.45 |
| chance | 0.5 |
| optimism | 0.125 |

`test_nested_cv_removes_selection_optimism` checks this against an independent sklearn nested loop.

### Sensitivity analysis: targeted refusal and a Morris reference

Correlation, copula and distribution fields used to be refused with pydantic's generic "Extra inputs are not
permitted". They now get an "unsupported input model" message that:
* names the field;
* explains that the indices assume independent uniform inputs;
* suggests reparameterising through a uniform u and the quantile function;
* points to `uncertainty.monte_carlo_propagation` for propagation without indices.

Unrelated typos still get the generic error.

`test_morris_matches_analytic_elementary_effects` checks a linear model. On the unit-normalised scale every
effect equals a_i·(hi − lo), so μ, μ* and σ = 0 must match to 1e-12. An a·b interaction gives σ > 0 for a and b,
and σ = 0 for the additive c.

### ODE: structural Jacobian sparsity

`ode_solve` takes `jac_sparsity="structural"` for Radau and BDF. The pattern marks the states that appear in each
right-hand side, using the new `ode_structure` helper, so it is a superset of the true non-zeros and cannot drop
a dependency. It is refused for explicit methods, LSODA and symbolic Jacobians, and its density is reported.

A new `rhs_evaluations` output counts every RHS call. SciPy's `nfev` leaves out the calls made for
finite-difference Jacobians.

Measured on a 60-state reaction–diffusion system (tridiagonal, 178 non-zeros):

| Solver | Jacobian | RHS evaluations | Per Jacobian |
|---|---|---|---|
| BDF | dense | 543 | 60 |
| BDF | structural | 433 | 6 |
| Radau | dense | 1230 | 60 |
| Radau | structural | 1010 | 5 |

The solutions agree within the tolerances. Tested in `test_structural_jacobian_sparsity`.

### Symbolic computing: symbol assumptions

Every symbolic algorithm except `dimensional_analysis` takes `assumptions`, for example
{'x': ['positive'], 'n': ['integer']}. The allowed values are positive, nonnegative, negative, nonpositive,
nonzero and integer. They are applied to every parsed symbol through a context variable that is reset when the
call returns. Contradictory sets are refused, and the outputs echo the assumptions.

SymPy's `solveset` ignores symbol assumptions, so `solve` intersects its domain with the assumed set, for
example (0, oo) or the integers. It reports `solution_domain`, and warns when the default complex domain was
narrowed.

`test_symbol_assumptions` checks identities that hold only under assumptions, against the unassumed results:
* sqrt(x²) = x, versus |x| without the assumption;
* sin(nπ) = 0 for integer n;
* the integral of e^(−kx) is 1/k, versus a Piecewise;
* lim x^a = 0 for a < 0;
* d|x|/dx = 1 for x > 0;
* the roots of x² = 4 are {2} or {−2}, and x² + 1 = 0 has no positive root.

### Signal processing: Lomb–Scargle for uneven or gappy data

New algorithm `signal_processing.lomb_scargle`, bringing the total to 443. It is the generalised, floating-mean
periodogram (Zechmeister & Kürster 2009), implemented in NumPy because the floating-mean option is missing from
SciPy before 1.15 and the project allows 1.11.
* Times can be in any order and spacing. Missing values (null or NaN) are dropped and counted.
* It reports the best frequency, period and least-squares sinusoid.

For the false-alarm probability I measured two methods on 300–400 pure-noise datasets:

| Method | Flagged at 5% | Flagged at 1% |
|---|---|---|
| Analytic, M = span × bandwidth independent frequencies | 0.105 | 0.023 |
| Permutation of the highest peak | 0.04 | 0.007 |

The analytic approximation is anti-conservative, so it is not reported. The permutation method is the one used.

`test_lomb_scargle_on_uneven_sampling_with_gaps` checks:
* the power against an independent least-squares R², to 1e-10;
* recovery of a sinusoid from 113 random-time samples with gaps;
* the FAP for that signal (1/200) and for white noise (> 0.05);
* refusals.

The engine and algorithm catalogs were regenerated. They had also been missing the earlier exact restoration
scheduler entry.

### SDE: weak convergence of the second moment

`test_weak_convergence_of_the_second_moment` covers Euler–Maruyama on GBM with μ 2, σ 0.2 and 20,000 paths. The
sample E[X_N²] matches the exact value ((1 + μdt)² + σ²dt)^N within 4 standard errors. The SE comes from the
exact EM fourth moment.

The error against the true e^(2μ+σ²) falls from 12.1 to 3.5 over N = 16, 32, 64, more than 20 SE at each N. Its
slope matches the closed-form 0.894.

### Anomaly detection: missing values

`statistical_outliers` and `time_series_anomalies` take `missing`. The default, `reject`, now refuses NaN or null
with a message naming the option.

With `missing='skip'`, missing values are never scored or alarmed and are listed in `missing_indices`. Label
metrics cover only observed values. For rolling robust z, the trailing windows are NaN-aware, and a point is
scored only when at least half its window is observed. The thinly covered points are counted in
`unscored_thin_window`. STL methods refuse gaps with a message.

`test_missing_values_are_skipped_not_scored` covers 300 values with 7 gaps and 2 planted spikes. It checks:
* the observed scores equal those from running the detector on the observed values alone, exactly;
* both spikes are found, with recall 1.0, and no gap is alarmed;
* `skip` without gaps gives exactly the unskipped result;
* STL refuses gaps.

### Anomaly detection: event-level metrics

Every labelled result now has `metrics.event_level`. Events are maximal runs of positive labels. For each event it
reports whether an alarm falls inside it, and the delay from the event start. It also gives event recall, the
number of alarm runs, false alarm runs (those overlapping no event), event precision, and mean and maximum delay.

`test_event_level_metrics` checks a hand-counted case: 3 events, 2 detected with delays 2 and 0, and 4 alarm runs
of which 2 are false. It then checks the engine's values for three planted 6-SD episodes against an independent
count from the alarm indices.

There is no tolerance window yet: an alarm just after an event counts as false.

### Control: actuator saturation, anti-windup and disturbances in PID simulation

`pid_simulation` takes `u_min`, `u_max`, `anti_windup` and `disturbance`, an input step. The anti-windup modes are
none, clamping (conditional integration) and back_calculation with `tracking_time`. When any of these is given,
the loop is simulated time-stepped:
* zero-order-hold plant;
* forward-Euler integral;
* backward-Euler filtered derivative;
* saturation.

It reports `u_unsaturated`, the integrator, and `saturated_fraction`. It warns when the actuator saturates,
because linear poles and margins then no longer describe the loop.

`test_actuator_saturation_and_anti_windup` checks the following, on the plant 1/(s+1)³ with PID (2, 1, 0.5):
* With non-binding limits, the response converges to the linear one at first order in dt, with differences of
  5.8e-3, 2.9e-3 and 1.4e-3.
* With |u| ≤ 1.2 the overshoot is 19.8% with no anti-windup, 8.9% with back-calculation and 0.5% with clamping.
* The control stays within the limits, and a 0.5 input-disturbance step is rejected.

A first draft started the derivative at the setpoint error, which removed the t = 0 kick and left a 0.10
difference from the linear response. The convergence test found it.

### Digital twin: beliefs propagated to the query time

A replay belief at time q used to be the estimate at the last sample at or before q, carried unchanged. It is now
that posterior propagated through the twin's model to q, both the state and the covariance, and it reports
`propagated_s`. The filter keeps full covariances only when beliefs are requested.

`test_beliefs_are_propagated_to_the_query_time` uses queries between samples, inside an outage and after the log
ends. Each must equal an exact Kalman filter (matrix exponential with Van Loan noise) run with the query time
appended as a sample without a reading: the state to 2e-6, the std to 1e-5 relative. Uncertainty must keep
growing past the last reading.

### Causal: propensity trimming

`estimate_ate` takes `trim_propensity` = a. It drops the units whose propensity, estimated without clipping, lies
outside [a, 1 − a] (for the ATT, those above 1 − a). It then refits the models on the kept units and reports
`trimming`: the counts dropped by arm, covariate means before and after, and a note that the estimand is now the
effect in the trimmed population. Without covariates it refuses.

`test_propensity_trimming_targets_the_overlap_population` uses τ(x) = 1 + x² and propensity logistic(3x), with
n = 3000:
* The ATE is 2. The effect among units with 0.1 ≤ e ≤ 0.9 is about 1.17.
* Untrimmed intervals cover 2 for RA, IPW and AIPW. Trimmed intervals cover 1.17 and exclude 2.
* Trimming removes every clipped propensity (from 11% to 0%) and doubles the effective sample size.

The threshold is fixed: there is no data-driven Crump optimal threshold and no overlap weights.

### Spatial: round trip at the exact pole

The geographic round-trip check compared raw longitudes. At a pole PROJ's inverse returns longitude 0, so
[45, −90] → EPSG:3031 → back reported a 45° error and failed the `round_trip` check, even though it is the same
point.

The error is now positional: |Δlat| and the wrapped Δlon × cos(lat), in degrees of arc. The raw value is kept as
`round_trip_raw_max_abs_error`. `test_exact_pole_round_trip_compares_positions` covers:
* both poles (raw error > 40°, positional error < 1e-6);
* the antimeridian;
* mid-latitude points, where the positional error never exceeds the raw one.

### Information theory: binned MI on continuous data

`test_binned_mi_on_continuous_data_bias_sweep` uses a bivariate Gaussian with ρ = 0.8, where
I = −½ ln(1 − ρ²) = 0.511 nats. Quantile-binned plug-in MI, averaged over 6 seeds:

| n | bins | plug-in MI (nats) | Miller–Madow | sample-size warning |
|---|---|---|---|---|
| 5000 | 4 | 0.358 | | no |
| 5000 | 8 | 0.449 | | |
| 5000 | 16 | 0.504 | | |
| 500 | 32 | 1.23 | 0.95 | yes, every seed |

At n = 5000, coarse bins lose information. At n = 500, sparse cells bias the estimate upwards, and
Miller–Madow removes only part of that bias. KSG at n = 500 is unbiased within 2 SE: over 20 seeds at
ρ = 0, 0.5, 0.8 and 0.95 its means were 0.001, 0.213, 0.739 and 1.704 bits, against true values of 0, 0.208,
0.737 and 1.679. This change adds a test only; no code changed.

### Signal: filter edge transients and padding

`filter` takes `padding` (odd, even, constant or none) and `padlen` for zero-phase filtering. It reports
`edge_transient`: the impulse-response length, where the envelope stays above 1e-3 of its peak, the samples
affected at each end, and which ends are affected. It warns when the affected span exceeds 5% of the record.

A first draft subtracted the pad length from the span. Measurements showed this was wrong: even and constant
padding leave a 0.13 edge error however long the pad is, because the extension itself is wrong.

`test_filter_edge_transients_and_padding` uses a Butterworth lowpass at 10 Hz, order 4, fs = 1 kHz, with a 296-sample
span:
* Outside the span, every padding choice and pad length agrees to 1.5e-3 to 5.7e-3 of the edge difference. The
  bound is 1e-2, because the 1e-3 envelope is applied twice by forward-backward filtering.
* Inside the span the choices differ by more than 0.01.
* A causal step response settles to within 6e-4 after the span.
* The span doubles when the cutoff halves, and grows with the order: 181, 296 and 624 samples.

### Game theory, optimization, knowledge graph, graph and stochastic processes

These five changes were developed in a separate worktree while a full suite ran on the frozen main tree, then
applied together.

**Game theory: Hedge.** `learning_dynamics` gains `dynamics="hedge"` (exponential weights on full-information
expected payoffs, with η = √(8 ln k / T) on payoffs scaled to [0, 1]). It reports external regret, the bound
range·√(T ln k / 2) and the ε-Nash gap. `test_hedge_regret_bound_and_zero_sum_convergence` uses a weighted
rock-paper-scissors with value 11/26:
* Regret is positive and within the bound, for example 14.5 against 93.7 at T = 1000.
* The gap is at most (R_row + R_col)/T and falls with T: 0.015, 0.005, 0.0025.
* The averages converge to the LP equilibrium within 0.01.

A first version of the test used plain rock-paper-scissors. There the uniform start is already the equilibrium
and regret stays exactly 0, so the test checked nothing. It was replaced.

**Optimization: a time-limited pure LP.** HiGHS returns no point, and the result used to say only
"iteration_or_time_limit". The status now distinguishes time_limit from iteration_limit, using the solver
message, and a warning says that no objective exists. A MILP stopped early now warns that its point is not
certified optimal and gives the gap. `test_time_limited_lp_reports_no_objective` uses a 600 × 800 LP at 1 ms.

**Knowledge graph: ontology version headers.** `ontology_summary` reports each owl:Ontology's versionIRI,
versionInfo, priorVersion and compatibility links. It checks these OWL 2 rules (section 3.1):
* at most one version IRI;
* none on an anonymous ontology;
* no self-reference;
* no version that is both compatible and incompatible;
* the version IRI number must match versionInfo.

It warns when no versionIRI is declared. The built-in UCIP ontology now declares
<https://applied-insight.org/ucip/0.2.0>.

**Graph.** These acceptance tests are new; the graph engine code did not change:
* Bellman–Ford by hand on a graph with a negative edge, with refusal of negative cycles and of negative
  undirected edges.
* Closed forms on the path P_n for betweenness, closeness and degree.
* PageRank against a dense eigenvector solve of the Google matrix, with dangling mass spread uniformly.

**Stochastic processes: Stratonovich.** `sde_simulation` takes `interpretation="stratonovich"`. The drift is
converted exactly by adding b·b′/2, computed symbolically, and the result reports `ito_drift`. For
dX = 0.5 X ∘ dW, `test_stratonovich_interpretation` measures:
* a mean of 1.140 against e^{1/8} = 1.133;
* a strong error of 5.7e-4 against x0·e^{σW};
* a Milstein strong order of 0.86.

Reading the same SDE as Itô gives a strong error above 0.05 against the Stratonovich solution.

### Workflow replay race (CI failure at eb1b6ab)

`tests/integration/test_interfaces.py::test_workflow_save_execute` failed on CI with `KeyError: 'reproduced'`.

The cause: `WorkflowRunner.replay` called `start()`, which stored the record as "succeeded". Only afterwards
did replay attach `replay_comparison` and `reproduced` and store the record again. A client polling between
the two writes saw a finished replay without its result. This is the same kind of race as the job-cache fix
at 5057ac1.

`start()` now takes a `finalize` callback, which runs on the finished record before the terminal write, and
replay attaches its comparison there. `test_replay_record_never_terminal_without_its_comparison` records every
stored snapshot of a replay and asserts that each terminal one carries `reproduced`, `replay_comparison` and
`replay_of`. It fails on the previous code and passes now.

### Data assimilation: observation coverage

Every filter and smoother now reports `observation_coverage`:
* observed values, and observed values per channel;
* steps without any observation;
* the longest unobserved run.

This covers KF, EKF, UKF, EnKF, PF, 3D-Var, 4D-Var and the ODE ensemble. Each also gets a
`has_observations` check. The algorithms warn in three cases:
* nothing was observed, so the result is the prior (the background, or the model forecast from x0);
* a channel has no values at all;
* the longest unobserved run is at least a quarter of the record.

Before this, an all-missing run returned the open-loop forecast with no warning.
`test_missing_observation_coverage_is_reported` covers all six sequential methods in three cases: all missing,
a 14-step gap, and complete data with no warning. A separate test checks that 3D-Var returns the background
unchanged.

### Job budgets are a hard cap

`InvestigationRequest.max_jobs`, default 400, was written into the evaluation plan but never enforced. The
research driver checked its own `max_jobs` only between steps, and it started each investigation with that
investigation's default budget, so a project could overshoot.

The fixes:
* The discovery pipeline checks the budget before each engine job. At the cap it records a `budget_exhausted`
  call and stops. The run is `failed` with `stop_reason: "budget_exhausted"`; the status stays `failed` so
  existing pollers still see a terminal state.
* The research driver checks the cap inside `_job`. It passes the remaining budget down as the investigation's
  `max_jobs`, and does not start an investigation with fewer than 10 jobs left.
* Replay reruns are capped by the remaining budget.

`test_job_budget_is_a_hard_cap` checks these:
* An investigation that needs 14 jobs starts exactly 10 under `max_jobs = 10`.
* Research projects with budgets of 12 and 17 stay within them, and the investigation receives the remainder.

### CI postgres job: test isolation in a shared store

CI's postgres job runs the whole suite with `UCIP_DATABASE_URL`, so every `Store` shares one database. The
job failed on 892bc30 in `test_unseeded_stochastic_runs_are_flagged_and_not_cached`. That test asserted that a
repeated seeded request is served from the first run's job id. In a shared store the first run can itself be a
cache hit on an identical request from an earlier run, which makes the assertion false. It was reproduced
locally: the test failed on the second run against a shared database. `test_cache_misses_after_a_helper_change`
has the same pattern and failed the same way.

Both tests now use inputs that are unique per run, and they pass repeatedly with `UCIP_DATABASE_URL` set and
with the file store. The platform behaviour was correct throughout; only the test assumptions were wrong.

### Seedless random runs were cached as deterministic

Algorithms default to `deterministic=True`, and the job manager caches deterministic algorithms even without a
seed. A static scan found at least 21 algorithms declared deterministic whose code draws from `ctx.rng()`, and
most others take the default. With no seed, that generator is unseeded (OS entropy). So a seedless bootstrap or
Monte Carlo was cached, and every later identical request got the first random draw back with no warning. This
was verified on 9aaf82d with `statistical.bootstrap_ci`.

The context now counts generators created without a seed. The count is shared with child contexts; seeds
derived from `derive_seed` are deterministic and not counted. The count is recorded as
`provenance.unseeded_random_draws`. A run with draws:
* carries a warning that it cannot be reproduced exactly;
* is never written to the cache.

Seeded runs and runs with no randomness are cached as before. `tests/unit/test_unseeded_randomness.py` covers
all three cases and child propagation. The unit and integration suites (277 passed, 21 skipped) pass with the
change.

Reproductions use the same count. `compare_runs` reports `unseeded_random_draws` for both runs, and a
reproduction that differs because a run was seedless carries a note saying the outputs are independent draws,
not a reproducibility failure. The verdict word stays `different`: the outputs do differ. A seeded run
reproduces identically with no note.

The metadata is corrected too. An AST scan found 61 algorithms whose body calls `ctx.rng()` but which were
declared deterministic: 41 by default and 20 explicitly, among them the bootstraps, MCMC, Monte Carlo, Sobol
and Morris, genetic and Bayesian optimisation, k-means and TransE. They now declare `deterministic=False`. The
workbench shows "stochastic (set a seed)" for them, and seedless requests are not looked up in the cache.

`tests/unit/test_determinism_flags.py` repeats the scan, so a new algorithm cannot reintroduce the mismatch.
Randomness reached only through helpers is still caught at run time by the unseeded-draw count.

### Full suites at 8cfd669, bc96191, 9aaf82d, 892bc30, 654b0fb, the input-hardening commit, fe5b68b, the degenerate-data commit and its follow-up

Both runs used PostgreSQL, on trees left unchanged during the run.
* **8cfd669 (trace19):** every test passed (exit 0); the coverage check reported the 1 problem described
  below.
* **bc96191 (trace20):** every test passed (exit 0); 443 of 443 algorithms executed, 0 problems, only E5
  xfailed. The registry was regenerated from this trace.
* **9aaf82d (trace21):** every test passed (exit 0); 443 of 443 executed, 0 problems, only E5 xfailed. The
  registry was regenerated from this trace.
* **892bc30 (trace22):** every test passed (exit 0); 443 of 443 executed, 0 problems, only E5 xfailed. The
  registry was not regenerated from this trace; the next commit was run in full, and its trace was used.
* **654b0fb (trace23):** every test passed (exit 0); 443 of 443 executed, 0 problems, only E5 xfailed. The
  registry was regenerated from this trace.
* **Input-hardening commit (trace24, run on the working tree before committing; only this ledger changed
  afterwards):** every test passed (exit 0); 443 of 443 executed, 0 problems, only E5 xfailed. The registry was
  regenerated from this trace.
* **fe5b68b (trace25):** every test passed (exit 0); 443 of 443 executed, 0 problems, only E5 xfailed. The
  registry was regenerated from this trace.
* **Degenerate-data commit.** trace26 failed the 12 NIST MCMC cases, as described in that section. trace27
  ran on the working tree before committing; only this ledger changed afterwards. Result: exit 0, with 1,331
  passed, 21 skipped (examples) and 1 xfailed (E5); 443 of 443 executed, 0 problems. The registry was
  regenerated from trace27. CI on 98e21b8: all six jobs succeeded.
* **Follow-up commit (duplicate states, untrusted child results; trace28).** Run on the working tree before
  committing; only this ledger changed afterwards. Result: exit 0, with 1,334 passed, 21 skipped and 1 xfailed
  (E5); 443 of 443 executed, 0 problems. The registry was regenerated from trace28.
* **Faster safety-net walks (trace29).** Run on the working tree before committing. Result: exit 0, with 1,334
  passed, 21 skipped and 1 xfailed (E5); 443 of 443 executed, 0 problems. The registry was regenerated from
  trace29.
* **Reproducibility commit.** trace30 does not count as a full run: a failed whitespace check stopped my
  command chain before `UCIP_TEST_DATABASE_URL` was exported, and pytest still ran, so 29 PostgreSQL tests
  were skipped (1,315 passed, 50 skipped). It was re-run as trace31 with the variable set, on the working tree
  before committing; only this ledger changed afterwards. Result: exit 0, with 1,344 passed, 21 skipped
  (examples only) and 1 xfailed (E5); 443 of 443 executed, 0 problems. The registry was regenerated from
  trace31.
* **Key-order commit.** trace32, with PostgreSQL, on the tree as committed except this ledger entry: exit 0,
  1,347 passed, 21 skipped (examples only), 1 xfailed (E5); 443 of 443 executed, 0 problems. Registry
  regenerated from trace32.

### Material created by the non_negative clamp

A `non_negative` stock stops falling at zero while its outflow keeps its equation value, so material is
created. This was flagged only by the conservation check, which exists only for closed models. Open models
(flows to or from a cloud) got no signal at all.

Euler and RK4 now accumulate `non_negative_material_created`: per stock, the outflow suppressed at an empty
stock (integrated with the method's stage weights) plus what the post-step clamp adds back. The run warns
with the amount. `test_non_negative_material_created_is_accounted` checks:
* on a closed A -> B model, the total equals `conservation_drift` to 1e-12 for both methods;
* on an open A -> cloud model, the hand count holds: 0.5 clamped + 19.5 suppressed = 20 over 14 steps;
* RK45 reports `tracked: false`;
* an inactive clamp reports 0 and no warning.

### Overdispersed MCMC chain starts

`metropolis_hastings` started every chain within 0.1 proposal scales of one point. Split-R-hat compares
chains, so it cannot detect a mode that no chain started in.

The test target is an equal mixture of N(-6, 0.5^2) and N(6, 0.5^2). With the default starts, R-hat passed at
1.002 while every draw sat in one mode with mean 6.0; only the mode probe flagged it. New inputs:
* `initial_spread` gives starts at initial + spread * z, redrawn until the log density is finite;
* `chain_initial` gives one explicit point per chain.

Starts are reported in `chain_starts`. Default starts now carry an assumption saying R-hat cannot see other
modes. With chains started in both modes, the sampler visits both: the positive-mode fraction was 0.31 to 0.59
over 4 seeds, and R-hat of 1.11 to 1.39 correctly reports incomplete mixing.

### model_coupling fixed-point stopping rule

Gauss-Seidel on an algebraic loop stopped when one sweep changed the outputs by less than `tol`. With
contraction factor q, the remaining error is up to q/(1-q) times that step. Measured on the loop y = a y + 1
(exact y* = 1/(1-a)), the old code reported `converged` with an error of 8.7 tol at a = 0.9 and 98.8 tol at
a = 0.99.

The iteration now stops on the a-posteriori estimate q/(1-q) x the last step, with q the ratio of the last two
unscaled steps. It reports `fixed_point` (contraction_estimate, last_step, error_bound, steps). It warns when
q >= 1; scaled steps hid divergence, giving a ratio of 1.0 for a = 1.5.

`test_model_coupling_fixed_point_under_tolerance_refinement` covers a = 0.5, 0.9, 0.99 and -0.9 at tol 1e-4,
1e-7 and 1e-10. It checks:
* the true error is within 1.01 tol and within the reported bound;
* q matches |a|;
* each 10^3 refinement of tol shrinks the error by more than 300;
* a = 1.5 is flagged as not contracting.

### CP-SAT time limits

`constraint_programming` and `job_shop_scheduling` reported CP-SAT's status word and nothing more. Two of its
values hide an important distinction:
* "feasible" is an incumbent at the time limit, not proven optimal;
* "unknown" is no solution and no infeasibility proof, which is easy to misread as "infeasible".

Both now output `stopped_by_time_limit` and `time_limit_s`, with a warning for each case.
`test_cp_sat_time_limits_are_reported` covers:
* a random 30 x 15 job shop at 1 s, which stays feasible and unproven (the gap is still about 10% at 5 s);
* the same job shop at 1e-6 s, which returns unknown;
* a 40-variable CP model at 1e-6 s, which also returns unknown;
* a 2-job instance proven optimal at makespan 6, with no limit warning.

### CI coverage failure on 9a545aa, e0244b5 and 8cfd669

The tests passed on all three, but `check_coverage.py` failed CI. The data-assimilation row listed
`test_missing_observation_coverage_is_reported` by its bare name. The test is parametrized, so the trace
records only `[kalman_filter-extra0]` and the other IDs, and the bare name reads as "not run". The full suite at
8cfd669 (trace19) gave the same single problem. The row now lists the six parametrized IDs, and the new
parametrized open-loop test is listed the same way. Every required ID in the matrix is checked as collectable
by pytest.

### POM without a reproduced pattern fails validation

When no parameter set reproduced all patterns, `pattern_oriented_modeling` still returned the nearest-quantile
rejection-ABC draws as credible intervals, and validation passed with only a warning. Those draws are the
closest misses, not a posterior. Now, in that case:
* no uncertainty estimates are reported;
* `abc_posterior_note` says what the draws are;
* a `patterns_reproduced` check fails, so validation fails.

A reachable pattern still passes: 18 of 200 samples were jointly accepted and 2 intervals reported. The
acceptance test with an unattainable pattern asserts the failure.

### Anomaly event tolerance window

`event_metrics` takes `tolerance`. An alarm up to that many samples after a labelled event still detects it,
and is not counted as a false alarm run. `time_series_anomalies` and `streaming_detector` expose it as
`event_tolerance`, defaulting to 0, which keeps the previous definition.

The worked case is counted by hand. In the engine case, a 1.5 SD shift is labelled on only its first 3
samples: CUSUM alarms at onset + 4, so the event is missed at tolerance 0 and detected with delay 4 at
tolerance 40.

### Nested CV inner seeds

In `hyperparameter_search` with `nested_folds`, every outer fold's inner splitter and random search reused the
outer seed. Each outer fold now gets its own seed, derived from `SeedSequence([seed, 2, i])`. The seeds are
reported as `nested_cv.inner_seeds`.

### HC0 to HC2 and Newey-West HAC

`regression` gains `robust_se` values HC0, HC1, HC2 and HAC, plus `hac_maxlags`. HAC uses the Bartlett kernel
and no small-sample factor; its default lag is floor(4 (n/100)^(2/9)). The leverage-one check now covers HC2
as well as HC3.

`test_heteroskedasticity_and_hac_sandwiches_match_closed_forms` writes each sandwich out in numpy, on AR(1)
heteroskedastic errors with n = 80, and matches all five estimators to 1e-10.

### Data-assimilation open-loop baseline

The KF, EKF, UKF, EnKF and particle filter now report `open_loop`: the model run from x0 with no updates. It
contains:
* `open_loop_observation_rmse`, the open loop against y_k;
* `filter_forecast_observation_rmse`, from the one-step forecast h(f(x^a_{k-1})) against y_k, for k >= 1 at
  observed entries;
* an observation skill score and, given `x_true`, a state skill score; the state skill is None when the open
  loop is exact;
* a check, `forecast_beats_open_loop`, with a warning when the assimilation degrades the state.

Tests:
* `test_open_loop_baseline_under_dropout` covers all five filters with 40% dropout. It checks the open loop
  against F^k x0 and the forecast RMSE against a numpy recomputation; for the KF it also checks the RMS of the
  innovations. Every filter scores above 0.9 on both skills.
* `test_open_loop_flags_an_assimilation_that_degrades_the_state` uses a filter told R = 1e-6 when the noise SD
  is 0.5. It chases the noise, its forecasts fit worse than the exact open loop, and the check fails.

### Cache identity covers shared helpers

The implementation fingerprint in the cache key and the execution identity hashed only the engine's own module
and the algorithm function. A change to a helper it uses did not change the key, so the cache could keep
serving results computed by the old code. Those helpers include `engines._shared`, `core.expressions` (safe
expression parsing) and `core.engine` (results and checks). This session's `_shared/numeric.py` ODE change was
such a case.

The fingerprint now hashes the engine module together with every `ucip` module it imports. The imports are
read transitively from the source with `ast`, so imports inside functions count; third-party code stays
covered by the dependency versions. Each engine's closure is 9 to 18 modules, hashed once per process in about
0.09 s.

`tests/unit/test_implementation_fingerprint.py` checks three things:
* the closure contains the shared helpers, including function-local imports in digital_twin and
  anomaly_detection, and not the whole platform;
* a changed helper file changes the digest;
* after a simulated helper edit, an identical request misses the cache.

The autonomous-research gap that described the key as "inputs and owner, not implementation" was out of date.
It now names what is still uncovered: faults outside the hashed code.

### Coverage registry

Note on the e331b11 run: `digital_twin.py` was edited for about a minute near 5% progress, then restored before any digital-twin test ran. Engines are imported once at session start, so the run tested the committed code. It is recorded here rather than presented as an untouched run.


Regenerated with `scripts/check_coverage.py --write` from a full local run of the suite (CI environment, Python
3.12, row-level-security tests on PostgreSQL), not edited by hand. Result: 442 of 442 algorithms executed by at
least one test, 0 problems, one known failure (E5). The trace came from the working tree that became 37a6136, run
before that commit's tolerance change, which touches no algorithm. Regenerated again from full runs at 84dc183, a9f5b44, edbee4c, 5057ac1, 315d39f, b1d87ed, e331b11, dc58e87, 81eb44a, bc96191, 9aaf82d, 654b0fb, the input-hardening commit, fe5b68b, the degenerate-data commit, the two commits after it and the reproducibility commit, each on a tree left unchanged during the run: every registered algorithm executed, 0 problems, only E5 xfailed. The registry grew to 443 algorithms partway through this list; the runs from bc96191 on, recorded in the full-suite section, each report 443 of 443.

### Algorithms no test executed (5, now 0)

`statistical.effect_size`, `graph.traversal`, `graph.clustering`, `network_dynamics.stuart_landau` and
`visualization.heatmap` now each have an acceptance test against an independent reference: definitions computed
in the test (with exact rational arithmetic for the 1e9-offset case), hand-countable graphs, the Stuart-Landau
limit cycle |z| = sqrt(lambda) and the two-oscillator linear stability boundary for amplitude death (K > 1 and
dw > 2 sqrt(2K - 1) at lambda = 1, only clearly decided cases asserted), and exact heatmap values.

### Gap found

With a shared result cache, replaying an investigation whose jobs were served from cache always failed audit: the
comparator correctly refuses to count a cached original as independent.

Fixed: `replay_job` follows a cache hit's `cached_from` link (up to 20 hops) to the job that computed the result.
It compares the fresh rerun with that producer, and checks that the cache hit is an exact copy of it. A copy that
differs marks the comparison not independent and fails the audit, naming the producer. Missing or unreadable
sources leave the chain `incomplete`, never passed. Each job entry reports `compared_against` and `cache_link`.
Covered by `test_cache_served_investigation_is_audited_against_the_producing_jobs`, which also tampers with a
cached result. Passes on SQLite and PostgreSQL.

### Inputs that were accepted and then ignored, and label lists of the wrong length

A static audit compared each algorithm's input model with the fields its body reads, including helpers and
decorators. The real cases it found are now fixed.

* **POMDP `states`:** the names were dropped. Outputs now carry `states`, `final_belief_by_state`,
  `most_likely_state` and a `belief_by_state` for each query.
* **Clustering `feature_names`:** the names were dropped. The output now has `cluster_profiles`, the feature
  means of each cluster in the original units, labelled by name. `centers_space` says whether `centers` is in
  standardized or original units; before this, the standardized centres were unlabelled.
* **Model selection `feature_names`:** the names were dropped. They are now checked against the number of
  columns and reported.
* **Divergence `discretize` and `bins`:** these settings came from a shared base class. They cannot apply,
  because `p` and `q` are already probability vectors, so the algorithm now warns that they were ignored.
* **Linear threshold `probability`:** this is the independent-cascade setting. It now draws a warning, because
  the linear threshold model does not use it.

The probes also found label lists of the wrong length:

* Too short a list crashed with an internal `IndexError` in the MDP, POMDP, AHP alternatives, weight
  sensitivity and CTMC.
* Too long a list was accepted silently in the MDP and AHP criteria, where labels could be mis-attached.

A shared `_names` check now raises an `InputValidationError` that names the count. The other uses of this
pattern already checked the length.

`tests/engines/test_ignored_inputs.py` covers every case above (6 tests). The decision, stochastic-process,
ML, information-theory and propagation engine and acceptance tests pass (67).

The remaining audit hits were false positives:

* symbolic `assumptions`, which a decorator applies;
* `particle_filter.observation_noise`, a one-value Literal that documents the model.

### Input hardening from a fuzz run over recorded inputs

**Method.** A pytest plugin recorded the smallest successful inputs of 440 of the 443 algorithms while the
engine and acceptance tests ran. A fuzzer then applied one change at a time to each input, 4,892 cases in all:
* an empty list;
* a list one element short;
* a ragged matrix;
* NaN or inf in a list;
* NaN, inf, 0 or -1 in a scalar.

It recorded internal exceptions (anything but a UCIP error), runs that took more than 30 s, and runs that
succeeded but produced non-finite output. The harness is a local scratch tool and is not committed; the
regression tests below are.

**First run.**
* 230 internal crashes in 80 algorithms, mostly `ValueError`, `OverflowError`, `KeyError`, `LinAlgError`,
  `ZeroDivisionError` and `IndexError`.
* 23 runs that did not finish, for example ODE solvers given `t_span=[0, inf]` or a parameter that sent the
  solver into endless step reduction.
* 84 runs given inf that "succeeded" with non-finite results.

**Fixes.**
* **Non-finite floats rejected at the boundary.** `Inputs` sets `allow_inf_nan=False`, and a new `Spec` base
  does the same for the 51 nested specs in engines and discovery and for the system definitions in
  `core.systems`.
* **Opt-ins where NaN or inf has a meaning.** Observation data takes `Obs`: series, signals, observation
  matrices and plot data whose engines treat NaN as missing or check values themselves with specific messages.
  The `quad` limits accept ±inf for improper integrals but reject NaN.
  `test_every_input_model_and_nested_spec_rejects_non_finite_floats` walks every registered input model, so
  a new nested model cannot slip through.
* **Undefined expressions.** `compile_numeric` rejects an expression that becomes `zoo` or `nan` after
  substitution, such as `P/K` with `K = 0`. It previously crashed in the SymPy printer with
  `KeyError: 'ComplexInfinity'` in system dynamics and the digital twin.
* **ODE guard.** `ucip.core.odeguard` raises at once on a non-finite derivative and stops integration when the
  state exceeds 1e100. It is used in the ensemble ODE assimilation and in POM sampling, where the four
  timeouts now finish in under 9 s.
* **Node ids.** Graph and temporal-network node ids are free-form, so the finite-float rule does not reach
  them; NaN or inf ids are now rejected explicitly.
* **Length, emptiness and raggedness checks** with clear messages in:
  * agent-based batch runs;
  * distribution drift;
  * DiD and synthetic control;
  * LQR and MPC;
  * the POMDP;
  * risk-sensitive decisions;
  * VAR and hierarchical forecasting;
  * n-player Nash;
  * entropy;
  * Bayesian linear-Gaussian inversion;
  * BVP and linear solve;
  * LP;
  * Bayesian network CPTs;
  * restoration ordering;
  * SINDy and ensemble SINDy validation data;
  * parameter sweeps;
  * queue replay;
  * raster zones;
  * experiment design bounds.

**Second run, same 4,892 cases.** 14 internal errors, 0 timeouts and 1 non-finite success remained. The
queue-replay, parameter-sweep, raster and design-bounds cases among them were fixed after that run (not
re-fuzzed; checked by direct calls). The other four were left as library errors at the time and were fixed
in the degenerate-data pass below:
* python-control dimension errors in LQG;
* sklearn's own check of free-form estimator `params`;
* a bargaining frontier with too few points;
* a root bracket under a negative carrying capacity.

The run_experiment case that succeeded with inf in a factor bound came from `quad`, which accepts inf as an
improper-integral limit; here it integrated x^2 to infinity. That led to a real defect, fixed in the next
commit: QUADPACK non-convergence went only to stderr as a Python warning, so divergent improper integrals were
reported with a finite value under a warning-level check. Examples are 1/x on [1, inf), which returned 352.9;
sin x on [0, inf), which returned 2.3e7; and x^2 on [0, inf), which returned -0.33. `quad` now reads
QUADPACK's status through `full_output`. A non-converged run reports `quadpack_converged: false`, fails
validation and carries QUADPACK's message as a warning. Convergent integrals, including improper ones such as
exp(-x) on [0, inf), are unchanged. A parametrized test covers all three divergent cases, and the 132 tests
that use `quad` pass.

**Tests.** `tests/unit/test_non_finite_inputs.py` has 6 tests and `tests/unit/test_malformed_inputs.py` has
13. Each malformed case asserts the intended message, so a rejection for an unrelated reason cannot pass.

### Degenerate but well-formed data

**Method.** A second fuzz pass used the same recorded inputs with mutations that keep inputs well formed but
degenerate, 2,077 cases:
* a numeric list made constant, shifted by one (duplicate first value), reversed, multiplied by 1e150, or cut
  to two elements;
* a matrix with all rows equal, or all zero;
* a scalar set to 1e300.

It recorded internal exceptions, runs over 30 s, and successes with non-finite output that carried neither a
warning nor a failed check. First result: 70 internal crashes, 20 runs that did not finish, and 27 silent
non-finite successes, 117 distinct cases. After the fixes below, all 117 were re-run through `Engine.execute`:
every one fails with a UCIP input error or succeeds, and 7 of the 8 successes carry the new `finite_outputs`
warning. The other success now returns finite values.

**Fixes.**
* **Magnitude cap.** `validate_input` rejects finite numbers above 1e100 in magnitude, naming their paths.
  Their squares overflow double precision, which caused most of the crashes (`OverflowError` in variance
  propagation, the twin's process noise, Tikhonov, brownian motion) and all 20 timeouts (ODE steps). This is
  a behaviour change: a problem stated in units that need such numbers must be rescaled. ±inf is still
  accepted where an input allows it, e.g. an improper `quad` limit.
  * **Open bounds.** The full suite then failed all 12 NIST MCMC cases. The harness wrote the support σ > 0
    as `bounds: {"sigma": [0, 1e300]}`, because JSON has no infinity and the MCMC bounds took two numbers.
    MCMC bounds now accept `null` for an open side, as optimization bounds already did; the harness uses
    `[0, null]`. The cap's message points to `null`.
* **Non-finite safety net.** `Engine.execute` adds a warning-level `finite_outputs` check, with the paths,
  when a result holds inf or NaN, so such a value is never presented as an ordinary number. An algorithm
  declares outputs whose NaN marks a missing value (`Out.nan_means_missing`): unmatched temporal-join rows,
  rolling-window warm-up, empty resample bins, missing anomaly-series points, and NIS where no measurement
  was taken. A scan of all 440 recorded inputs then flags 4 algorithms, each for a value that really is
  undefined or infinite: the std and CI of a single replicate (`run_experiment`), MASE with a zero naive scale
  (`rolling_origin_evaluation`), the condition number of a singular matrix (`tikhonov_regularization`), and
  log|det| of a singular matrix (`matrix_properties`).
* **Exact constant checks.** Five guards tested `std == 0` or `var == 0`, but `np.std([0.1] * 20)` is 1.4e-17,
  so constant data passed them and failed later, e.g. with a `LinAlgError` in the correlation heatmap's
  clustering. They now test `np.ptp == 0`: the heatmap, entropy measures, spatial autocorrelation, Sobol
  output and the discovery lag score.
* **Defects found.**
  * Nash bargaining on a two-vertex frontier crashed: NumPy 2 no longer accepts `np.cross` on 2-vectors. It
    also optimised over the whole line through the vertices rather than the segment; the frontier [[3, 1],
    [3.5, 0.5]] gave (2, 2), which is off the frontier. It is now bounded to the segment and checked
    against the analytic answers: (2, 2) on u1 + u2 = 4, (3, 1) with bargaining power 0.75, and the endpoint
    (3, 1) for the short segment.
  * `nonlinear_regression` returned an all-NaN parameter correlation for an exact fit, because the residual
    variance (0) was divided out. The correlation now comes from the unscaled (J^T J)^-1. A test checks it
    against an independent computation.
  * `rolling_origin_evaluation` ranked models by MASE where it was defined and by MAE where it was not,
    mixing scales in one ranking. It now ranks every model on one metric, reports which (`ranking_metric`),
    and warns when MASE is undefined.
  * The ODE guard stopped blow-ups with a terminal `solve_ivp` event. Near a blow-up the root-finder on the
    dense interpolant can see no sign change and raise `ValueError: f(a) and f(b) must have different
    signs` (ensemble assimilation with K = -1). The bound is now checked inside the guarded right-hand side,
    and the event is gone.
* **Clear messages for degenerate data:**
  * a constant series in VAR or Granger tests;
  * a single unit in DiD;
  * a constant feature in robust covariance;
  * fewer than 3 distinct x values in a scaling-law fit;
  * edgeless graphs in community detection and stress tests (graphlet counts on such a graph now return
    zeros);
  * rank-0 matrices in truncated SVD;
  * all-zero snapshots in DMD;
  * non-increasing simulation times in SINDy validation;
  * fewer than two distinct scales in scale-dependent parameters;
  * an invalid seasonal order in ARIMA;
  * a single duplicate-row group in supervised learning;
  * inconsistent LQG dimensions;
  * out-of-range sklearn hyperparameters, checked with sklearn's own constraints when the estimator is built.

**Tests.** `tests/unit/test_degenerate_inputs.py` has 21 tests, each asserting the intended message. Of the
first 20, run against the previous commit in a separate worktree, 19 fail. The 21st covers open MCMC bounds. The one that passes checks behaviour that must not
change: an infinite integration limit still works. Several of the 19 failed because the old code *succeeded*
rather than crashed, which is worse. For example, a hyperparameter grid containing `n_neighbors=-2` returned
a result: scikit-learn scored the invalid candidate's fits as NaN and the search picked another. Further tests are in
`tests/engines/test_game_theory.py` (bargaining), `test_control_systems.py` (LQG dimensions),
`test_forecasting.py` (one ranking metric) and `test_statistical.py` (exact-fit correlation).

### Fuzz re-runs after the degenerate-data commit, and two more defects

**Re-runs on 98e21b8.** Both fuzz passes were run again in full:
* first pass (4,892 cases: empty, short, ragged, NaN/inf): 0 internal crashes and 0 timeouts, down from 14
  crashes;
* degenerate pass (2,077 cases): 0 internal crashes and 0 timeouts, down from 70 and 20.

Both passes call `run` directly, which bypasses `Engine.execute`'s safety net. The degenerate pass's 2
non-finite results without a warning or check are Koopman EDMD on constant or zero snapshots. A Koopman
eigenvalue of 0 has continuous-time counterpart log(0)/dt = -inf, which is correct; through `execute` it
carries the `finite_outputs` warning.

**String lists.** A third, small pass reversed, duplicated or equalised every list of strings: 54 cases in 18
algorithms (ISO timestamps, state and node names, labels). One crash: `ctl_check` with a repeated state name
indexed past its state table (`IndexError`). DTMC reachability also did not check for duplicates, while FSM
and MDP did, each with its own check. The four formal-verification input models now share one validator:
"duplicate state names: [...]". Reversed timestamps in `resample` gave correct, re-paired bins.

**Untrusted child results were aggregated.** In the first pass's only remaining NaN-in, NaN-out case,
`run_experiment` swept `quad` up to inf on x^2. That child run reported `quadpack_converged: false` and failed
its own validation, yet the experiment recorded it as succeeded and averaged its meaningless value (-0.33)
into the summary.
* Each run row now records its validation state.
* A succeeded run that failed validation is listed in `invalid_runs` with its failed error-level checks and
  left out of summaries, effects and comparisons. The input `exclude_failed_validation` (default true)
  controls this; a warning says whether such runs were excluded or kept.
* The experiment engine's `successive_halving` and `hyperparameter_search` no longer let such a run's
  objective steer the search.
* Sensitivity analysis on an engine model stops with an input error naming the sample, rather than computing
  indices from an untrusted value.
* A test sweeps `quad` over [inf, 2, 3] and checks the exclusion, the 8/3 mean of the valid configuration,
  the warning, and that `exclude_failed_validation=false` keeps the value and says so.

**Open.** DAG workflows act on a step's validation only when the node sets `validation_required`, a
documented opt-in that is off by default. A downstream node can therefore consume a result that failed
validation. Changing the default would change a user-facing API, so it is recorded here rather than
changed.

**Cost of the input and output walks.** On a result of 2 million list floats plus a 1-million-element array,
the first version of the non-finite safety net took 1.33 s, twice the 0.63 s `to_jsonable` takes to serialise
the same result. The cost came from `np.isfinite` on Python scalars and a path string built for every element.
Scalars are now checked with `math.isfinite` inline, and a path is built only for a hit: 0.10 s for the
safety net and 0.11 s for the magnitude cap, with identical paths reported (measured once on this container;
not a benchmark).

### Results that depended on the process: hash seed and thread scheduling

**Method.** Every recorded input of the 440 algorithms was run, seeded, through `Engine.execute` in a 4-process
pool, three times, each time with two different `PYTHONHASHSEED` values (1/2, 3/4, 5/6), and the
`stable_hash` of the outputs was compared. For each algorithm that differed, the outputs were diffed path by
path. Three differ only in run metadata, as expected: execution ids in `run_experiment` rows, timings in
`spectral_analysis`, and CP-SAT's wall time and branch count from its parallel search; CP-SAT's solution was
the same.

**Hash-seed dependence (9 algorithms).** Set iteration order, or rdflib's random blank-node ids, decided the
order or content of the result, so the same seeded request gave a different result in another process and a
replay was reported as not reproduced.
* `knowledge_graph.infer`: which triples appear in `sample`, and in what order. The new triples are now sorted.
* `knowledge_graph.reify_statements` (and reification in `build_graph`): the Turtle order of reified
  statements. Reification nodes now get deterministic blank-node labels, numbered after any statements
  already in the graph.
* `optimization.network_flow`: the order of `cut_edges`, now sorted.
* `reasoning.ontology_reasoning`: the order of `inferred_triples`, and so which are listed when truncated.
  Now sorted.
* `visualization.dynamic_network`: node positions. The seeded layout depends on node insertion order, which
  came from a set; nodes are now added in sorted order.
* `graph.bipartite_projection`: edge order. The projection now receives the nodes sorted, not as a set.
* `system_dynamics.causal_loop_analysis` and `loop_dominance`, and `multiscale.model_coupling`: the rotation
  of each cycle, and therefore the loop order. In `loop_dominance`, loop L1 was the balancing loop in one
  process and the reinforcing loop in another. `ontology_summary` enumerates cycles the same way. All four
  now use a shared `canonical_cycle` (rotate to the smallest node) and sort the cycles.

**Thread-scheduling dependence.** `machine_learning.clustering` with k-means differed in one of six pool
runs. Repeating it 24 times, 4 at a time, gave two results: the inertia differed in the last bit in 7 runs.
scikit-learn's OpenMP k-means sums in an order that depends on scheduling. The fit now runs with one OpenMP
thread (`threadpoolctl`, a scikit-learn dependency), and 48 repeated runs gave one hash. No other algorithm
differed between pool runs, though six runs cannot rule out rarer cases.

**Tests.** `tests/unit/test_hash_seed_independence.py` runs each of the 9 algorithms in subprocesses under
three hash seeds and requires one result; on the code before the fix, the first five fail. A parallel-repeat
test runs k-means 16 times, 4 at once. It cannot fail falsely, but it can miss a regression.

### Input key order: the cache and input hash ignored a difference that changes results

**Finding.** The same 440 recorded inputs were run twice, the second time with the keys of every input object
reversed (same seed). The outputs of 33 algorithms changed. In some, only the listing order followed (correlation
variables, causal graph nodes). In others the numbers changed: a VAR's variable order sets its Cholesky ordering;
Monte Carlo, Sobol, Morris, FAST and polynomial chaos assign seeded draws to variables in key order. The job cache
key and the provenance `input_hash` both used `stable_hash`, which sorts keys. So a `{"y": .., "x": ..}` request
was served the cached result computed for `{"x": .., "y": ..}`: on the old code, a cache hit returned
`variables == ["x", "y"]` for the `y, x` request.

**Fix.** New `ordered_hash` (keeps key order) is used for the request inputs and parameters in the cache key
and for `input_hash`. Identical requests still hit the cache. A second pass found no algorithm that mutated its
inputs or gave a different result when the same request was repeated in the same process. The 33-algorithm
behaviour is not a defect: key order is part of the request.

**Tests.** `tests/unit/test_input_key_order.py`: the reordered request is not served from the other's cache entry
and gets its own input hash, and seeded Monte Carlo with the variables listed the other way round differs. The
cache test fails on the old code (it ran: the old code returned a cache hit).

### Workbench interface upgrade

Requested: make the workbench easier to use and more professional. Interface-only; no API or engine changes.
* **Design system** (`index.css`, `components/ui.tsx`): refined light/dark tokens, shadows, a visible
  keyboard-focus style, reduced-motion support; buttons, inputs, cards, tables, tabs, dialogs, empty states and
  page headers restyled once and inherited by every page. New `SearchInput` and `Segmented` controls.
* **Shell** (`App.tsx`, `nav.ts`): consistent icon set (lucide-react, MIT, no dependencies; `npm audit`
  0 vulnerabilities); foldable sidebar groups and an icon-rail mode (remembered); breadcrumbs; a connection
  menu replacing the raw status badges; skip-to-content link; mobile drawer. Duplicate in-page breadcrumbs removed.
* **Command palette** (`CommandPalette.tsx`): Ctrl/⌘+K or `/` searches pages, engines and all algorithms;
  choosing an algorithm opens its run form. Sections are ordered by best match.
* **Dashboard** rebuilt: four headline figures, a compact registry strip, quick actions, recent jobs with an
  outcome bar, and subsystems as bars. This fixed a mislabel: the old list headed "Algorithms by maturity
  label" counted engines by subsystem.
* **Fixes found while checking:** content overflowed the screen at phone width on the Engines page,
  Dashboard, two laboratories and Resources (grid items could not shrink); fixed with `min-w-0`, and a check
  for horizontal overflow at 390 px was added to the route sweep.
* **Checks run:** `npm run build` (strict tsc) clean; `npm test` 4 passed; `npm audit --audit-level=moderate`
  0 vulnerabilities. A Playwright sweep of 28 routes in light and dark at 1440 px and at 390 px found no console
  errors, uncaught exceptions, API responses of 400 or above, error-boundary renders or overflow. Palette
  interaction scripted: "kaplan" + Enter opens `statistical?algorithm=kaplan_meier` on the Run tab. The sweep
  script is a scratch tool, not committed. README screenshots regenerated from real runs (derivative and series,
  Lotka–Volterra ODE, that ODE job's validation tab).

### CI postgres failure on the PR run for c213d19: publication race in a test

`test_job_manager_records_attempts_and_publication[postgresql]` failed once (`KeyError: 'published_at'`) on the
pull-request run of c213d19; the push run of the same commit passed. Cause: the worker writes the terminal status and
then publication (`publish_once` only publishes terminal jobs; RUNBOOK: publication follows the result, and
`maintain()` publishes one a dead worker missed). `wait()` returns on the terminal status, so the test could read the
record between the two writes. The product behaviour matches its documented contract; the test asserted more than
the contract. The test now waits up to 10 s for publication and also checks the publication record (status
`succeeded`, attempt 1). Evidence: with a 0.5 s delay injected before `publish_once`, the old test failed on SQLite and
PostgreSQL and the new one passed; 20 undelayed runs of the new test passed on both.

### Release verification regenerated at 3c4ea2f

The committed release report described 8116d50 (29 December), which was 80-odd commits earlier. It was regenerated with
`UCIP_TEST_DATABASE_URL=… uv run python scripts/verify_release.py` from a clean tree at 3c4ea2f: all ten steps exit 0;
1347 passed, 0 failed, 0 errors, 21 skipped (all expected per the skip ledger), 1 xfailed (E5); 314 external-validation
and 98 independent-replication tests passed; all 40 engine benchmark rows pass; coverage 443 of 443 algorithms executed,
0 problems. All four gates pass.

Two labelling defects were found and fixed first. (1) `provenance.json`'s `uncommitted_changes` was read after every
step, when the run had already rewritten its own outputs, so it was always true. The tree is now recorded before the run,
with the uncommitted paths; this report says "none". (2) The coverage step had the same problem (label
`+uncommitted`); `check_coverage.py --revision` now takes the start state from `verify_release.py`. That fix landed
after this run, so `coverage/REPORT.md` from this run still reads `3c4ea2f+uncommitted`: at that moment the only
uncommitted files were the run's own outputs. `uv.lock`, which `uv run` resolves afresh, is now git-ignored.

Process note: during this run I edited web sources for about ten minutes before noticing that the run reads them. The
edits were stashed before the web step started (the full suite was still running); the only Python test that reads web
sources reads `apps/web/src/lib/evidence.ts`, which was never edited. The stashed edits were applied only after the run.

Not changed by this: no independent review or replication outside this environment; the Space has no persistent
storage; E5 remains the one known failure. This is research software, not production-certified.

### Workbench accessibility audit

An automated audit with axe-core 4.14.1 (WCAG 2.0 A/AA, 2.1 AA and best-practice rules; installed in a scratch
directory, not a project dependency) over the 28 workbench routes, as first loaded at 1440 px, found 6 rules
violated: colour contrast (198 elements), form controls without a label (36), selects without a name (35), skipped
heading levels (17 pages), links distinguished by colour alone (2), pages without an h1 (2).
Fixes:
* Contrast: the sidebar group headings and JSON summaries used the muted colour at 80% (3.7:1 light, 4.3:1 dark);
  now full strength (5.7:1, 6.0:1). Schema type hints lost an extra 80% opacity. Light `--warn` #a15c07 → #8f5106
  (4.4:1 → 5.1:1 on its badge tint). Danger buttons in dark mode had white text on #f0716a (2.9:1); a new
  `--danger-fg` gives 6.6:1.
* Names: `Field` now gives its label an id, and `Input`, `Select` and `Textarea` inside it use it as
  `aria-labelledby` unless given their own name. Filter selects (Engines, Jobs, Models), the centrality measure and
  the expression box got `aria-label`. On phones the status button is only a dot; it now has a label with the state.
* Structure: card titles are h2 under the page h1; the workflow builder has a visually hidden h1; the 404 page's
  title is its h1. The two inline links are underlined.
After the fixes: 0 violations on all 28 routes in light and dark, and in the open command palette, status menu and
mobile drawer in both themes. An automated audit cannot find every problem; no screen-reader or manual keyboard
review was done.

Related: closing the command palette now returns keyboard focus to where it was (the search button, or the element
"/" was pressed from) instead of dropping it to the page body. Searching "pagerank" or "betweenness" now puts the
Centrality algorithm first: algorithm entries include their own capabilities, and on otherwise equal evidence an
algorithm outranks its engine. Queries that name an engine or page ("graph", "statistical", "math") still rank it
first. "lotka", "predator" and "epidemic" now find the labs that have those models.
Checks: tsc, build, 4 unit tests, the 28-route sweep in both themes at 1440 and 390 px, and the scripted palette test
all pass.

### Keyboard behaviour of tabs and option switches

Tab strips (`Tabs`) and option switches (`Segmented`, e.g. Grid/Table) now follow the WAI-ARIA tabs and radio-group
patterns. Each row is one Tab stop; ←/→ (and ↑/↓), Home and End move focus and select; tabs and panels are linked
through `aria-controls`/`aria-labelledby`. Previously every tab was its own Tab stop and arrow keys did nothing.
Scripted in the browser on the Statistical engine page and the Engines view switch: each key moved focus and
selection together, wrapped at the ends, and the selected tab's panel was visible and linked; no page errors.
The arrow-key arithmetic (`lib/keyboard.ts`) and the palette ranking (`lib/search.ts`) moved out of the components
into React-free modules with 7 new unit tests (web tests 4 → 11). Writing them exposed one defect, fixed: with no
option selected, ← went to the second-to-last option instead of the last. With the "algorithm outranks its
engine" rule removed, the ranking test fails; with it, it passes.

### Workbench when the server is unreachable

With the API stopped (as when the hosted Space sleeps and the proxy answers 502), the Engines page showed only
"(HTTP 502)": an empty 502 body became an empty message. Failed requests retried once and then stayed failed, and
health was polled every 30 s, so after the server came back the status dot turned green but the page stayed empty
until a manual reload. Changes:
* An empty error body now falls back to the status text ("502 Bad Gateway").
* `errorHelp` gives a plain-language title and hint for unreachable (0, 502, 503, 504), 401 and 403 (with a link to
  Settings) and 429; other errors keep the API's own message. The error box is announced (`role="alert"`).
* Health is polled every 5 s while the server is unreachable (30 s otherwise), and when it answers again every
  failed request is refetched.
Checked in the browser: with the API stopped, /engines showed the new message; the API was then started without
reloading the page, and 6 s later the page listed all 40 engines with the error gone. 401/403/429 could not be
produced against the local development server (no authentication), so they are covered by unit tests only
(`lib/errors.test.ts`, 3 tests; web tests 11 → 14).

### Readable input-validation messages

Validating `numerical.quad` without bounds returned Pydantic's full text: for each problem the whole input was copied
back (`input_value={...}`) plus a documentation URL. With a large inline dataset the message would repeat it once per
error. `format_validation_error` (core/engine.py) now writes one "path: message" per problem (`points[1].x: Input
should be a valid number`), a count when there are several, at most 20 listed ("and N more"), validator messages
without Pydantic's "Value error, " prefix, and no input or URL. The API, SDK, CLI and MCP all receive this text.
The workbench shows it as a heading and a list; the client-side count now reads "2 fields need attention".
Tests: 4 new unit tests (`tests/unit/test_validation_messages.py`), including that a value from a 200-item input
does not appear in the message; 3 web tests for the list split (web tests 14 → 17). Full suite with PostgreSQL:
1350 passed, 1 failed, 21 skipped, 1 xfailed. The failure was an acceptance test that looked for Pydantic's
location spelling `signal.2`; the message now says `signal[2]`, and the assertion was updated to match (it still
checks that the null's position is named). That file and the new tests were rerun: 10 passed.
The job page showed a failed job's error twice (above the tabs and again under "Errors") and began it with the
Python class name. A shared `ProblemBox` (run form and job page) titles input-validation failures "Invalid input",
lists the problems, and the "Errors" list leaves out the entry already shown above. Checked on a job submitted
with `lower: "a"` and no `upper`.

### Malformed requests are not echoed back

FastAPI's default 422 answer copies the offending input into every error item, so a request with a large inline
payload and a missing field came back with the payload in the response. A `RequestValidationError` handler keeps the
list shape clients already read (`type`, `loc`, `msg`; at most 50 items) without the input. Test
`test_malformed_request_is_not_echoed_back` (integration) fails against the previous app and passes now. Full suite
with PostgreSQL: 1352 passed, 0 failed, 21 skipped, 1 xfailed.

### Uploads that are not UTF-8

A CSV exported in a legacy encoding (Latin-1 "Zürich") was rejected with Python's own text: "could not parse csv:
UnicodeDecodeError: 'utf-8' codec can't decode byte …". The message now says the file is not UTF-8 text, names the
byte, its position and line in the file, and says to save it as "CSV UTF-8". The position is recomputed over the
whole file: pandas reports it within its current chunk (it said position 1 for a byte at position 12). Test
`test_non_utf8_upload_says_how_to_fix_it`; checked on the Datasets page with a real upload. Files in other
encodings are still refused, not guessed: guessing an encoding can silently change the data.

### First-load size of the workbench

Measured on the production build (`vite preview`, Playwright counting `/assets/*.js` responses, uncompressed): every
page loaded the React Flow chunk (189 KiB), which only the Workflow Builder uses. The manual chunk rule for
`@xyflow` had drawn React itself into that chunk, so the entry bundle imported it. React, React DOM and the scheduler
now have a chunk of their own. JavaScript per first visit: home 537 → 359 KiB, dashboard 537 → 360, engines
534 → 357; the Workflow Builder still loads React Flow (589 KiB). Checked on the production build: all 28 routes in
both themes pass the sweep, and the builder's canvas renders and accepts two nodes with no console errors.
Compressed sizes were not measured in the browser; Vite reports 67.9 kB gzip for the React chunk and 58.5 kB
for React Flow.

### Empty install

Swept all routes against an API on an empty data folder (`ucip serve --port 8001` serving the built workbench):
27/27 load with no console errors or failed requests. Every list page explains what to do next, except Jobs,
which said "No jobs match" with no filter set and offered no action. It now says "No jobs yet" with a "Run an
algorithm" button (to the Engine Explorer), and "No jobs match these filters" with "Clear filters" when a filter
hides everything. Both checked in the browser: an empty install, and the populated install filtered to zero jobs
(clearing brought back its 62). Note for later sweeps: opening the math lab runs one example job, so an "empty"
install has a job after a full sweep.

### `ucip run` mistakes

Malformed JSON inputs and an unknown engine ended `ucip run` with a Python traceback. They, inputs that are not a
JSON object, and an unknown algorithm now print one line on stderr (`ucip run: inputs are not valid JSON
(Expecting property name enclosed in double quotes at character 2); …`) and exit 2. A run that fails (for example
invalid inputs) still prints its result JSON and exits 1; success exits 0. README documents the three codes.
`tests/unit/test_cli_run_errors.py`: 6 tests; the 4 mistake cases fail against the previous CLI.

### SDK remote errors

`UCIP.connect(...)` raised `UCIPError("HTTP 404: {\"detail\": ...}")` with up to 500 characters of the raw body,
while `UCIP.local()` raised the specific class. Remote mode now raises the class the server names in its `error`
field (looked up only among `ucip.core.errors` subclasses of `UCIPError`, otherwise plain `UCIPError`), with the
message (`HTTP 404: unknown engine 'nope'`; FastAPI's list form as `algorithm_id: Field required`) and a
`status_code` attribute. The "HTTP nnn:" prefix is kept. Test `test_remote_sdk_raises_the_error_the_server_named`
drives the SDK against the app in-process; it fails against the previous client. Nothing in the repository
matched on the old text.

### MCP tool failures reach the client

The MCP library passes a tool's failure message to the client only for its own `ToolError`; any other exception
reads as "Error executing tool describe_algorithm". An agent asking for an unknown engine, a missing job or a path
outside the data directory could not tell that from a crash. Each UCIP tool is now registered through a wrapper that
turns `UCIPError`, `PermissionError`, `FileNotFoundError`, `KeyError` (the "not found" the tools raise) and pydantic
`ValidationError` (formatted as in the engines) into `ToolError` with the message; anything else stays a crash,
logged with its traceback and hidden from the client. The 17 tools' descriptions and input/output schemas were
compared before and after: identical. Test `test_mcp_tool_failures_reach_the_client` (unknown engine, unknown
algorithm, missing job) fails against the previous server. Full suite with PostgreSQL: 1361 passed, 0 failed,
21 skipped, 1 xfailed.
