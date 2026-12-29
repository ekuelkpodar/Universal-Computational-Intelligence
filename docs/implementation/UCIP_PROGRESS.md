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

## Open gates

Next: M4 (sparse spectral graph analysis and the 24 graph capabilities).
