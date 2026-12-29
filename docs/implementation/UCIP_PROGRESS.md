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

## Open gates

M1 is closed when the full suite passes (see below). Next: M2, the immutable evaluation plan and
promotion policies.
