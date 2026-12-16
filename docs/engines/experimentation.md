# Engine 25 — Experimentation Engine (`experimentation`)

## Problem solved
Runs reproducible computational experiments over any registered UCIP engine: designs the experiment,
executes seeded child runs in-process, extracts metrics, aggregates repetitions with confidence
intervals, estimates factor effects and interactions, compares configurations, verifies reproducibility,
optimises hyperparameters and writes a Markdown report with the computational environment.

## Scientific & mathematical foundations
- **Designs**: full factorial; two-level fractional factorial `2^(k−p)` from generators (e.g. `D = ABC`)
  with the defining relation, resolution and alias structure; one-factor-at-a-time sweeps; Latin
  hypercube, scrambled Sobol and uniform random designs over continuous ranges (scipy.stats.qmc), with
  centred L2 discrepancy.
- **Seeds**: repetition seeds spawned from `numpy.random.SeedSequence(seed)`; with common random numbers
  the same seed is used for repetition r in every configuration (variance reduction for comparisons).
- **Aggregation**: mean, standard deviation and Student-t confidence interval per configuration.
- **Effects**: level means; for two-level factors main effect = ȳ(high) − ȳ(low) and two-factor
  interaction = ȳ(AB=+1) − ȳ(AB=−1); Type-II ANOVA (statsmodels OLS on categorical factors, with
  two-factor interactions when residual degrees of freedom allow) with η².
- **Space-filling designs**: standardised regression coefficients, R² and Spearman correlations as
  global sensitivity indicators.
- **Comparisons**: paired Wilcoxon signed-rank tests against a baseline configuration with Holm
  adjustment.
- **Reproducibility**: SHA-256 hash of canonical JSON outputs; the first run is re-executed and compared.
- **Hyperparameter optimisation**: random search, or Gaussian-process (Matérn 5/2 + white noise)
  Bayesian optimisation with expected improvement over a Latin-hypercube initial design.

## Algorithms
| id | backend | status |
|---|---|---|
| `design_experiment` | itertools + scipy.stats.qmc | implemented |
| `run_experiment` | in-process Engine.execute + scipy.stats + statsmodels ANOVA | implemented |
| `analyze_factorial` | numpy + statsmodels (Type II ANOVA) | implemented |
| `reproducibility_check` | stable SHA-256 hashing of child outputs | implemented |
| `hyperparameter_search` | random search / sklearn GaussianProcessRegressor + EI | implemented |
| `response_surface` | safe expression + seeded Gaussian noise (ground-truth target) | implemented |

## Package integrations
numpy, scipy (qmc, stats), statsmodels (ANOVA), scikit-learn (Gaussian processes), pandas.
Planned/optional: MLflow, Weights & Biases, DVC (tracking), Optuna (TPE, Hyperband).

## Inputs
`run_experiment.experiment` is a core `ExperimentDefinition`: `engine_id`, `algorithm_id`, `factors`
(input dot-paths → levels, e.g. `"values.A": [-1, 1]` or `"scheme": ["euler", "rk4"]`; numeric
`[low, high]` ranges for space-filling designs), `fixed_parameters` (base inputs), `repetitions`,
`seed`, `metrics` (dot-paths into the child result such as `outputs.max_abs_error`, `duration_s`,
`validation.checks_passed`). Parameters: `design` (auto maps the definition's design), `n_samples`,
`generators`, `max_runs` (≤ 500), `baseline_index`, `common_random_numbers`, `time_budget_s`.

## Output interpretation
`runs` (one row per child execution with seed, status and result hash), `summary` (per-configuration
mean/std/CI), `effects` (main effects, interactions, ANOVA; with aliasing warnings for resolution < V),
`global_sensitivity`, `comparisons`, `reproducibility`, `experiment_hash` (identical for an identical
re-run), `environment` and `report_markdown`. Confidence intervals reflect seed-to-seed variability only.

## Assumptions
Child runs are executed sequentially through `Engine.execute` with explicit seeds; experiments may not
target this engine except its leaf `response_surface` (no recursion); wall-clock metrics are not
reproducible.

## Computational complexity
O(configurations × repetitions × child cost); GP-EI adds O(trials × n³) for n observations.

## Known limitations
Sequential execution only; no external tracking servers; Bayesian optimisation is numeric-only
(categorical choices need random search); no D-optimal or central-composite designs.

## Example use cases
- Verify the convergence order of Euler/RK2/RK4 in the numerical engine as a factorial experiment.
- Estimate effects and interactions of model parameters on a simulation metric.
- Tune solver tolerances or model hyperparameters with GP-EI.

```json
{"engine_id": "experimentation", "algorithm_id": "run_experiment",
 "inputs": {"experiment": {"name": "ODE scheme convergence", "engine_id": "numerical",
                           "algorithm_id": "convergence_study", "design": "factorial",
                           "factors": {"scheme": ["euler", "rk2", "rk4"]},
                           "fixed_parameters": {"equations": {"y": "-y"}, "initial_conditions": {"y": 1},
                                                "t_span": [0, 1]},
                           "metrics": ["outputs.observed_order"], "seed": 0}}}
```

## Validation benchmark
A full factorial on `y = 3 + 2A − 1.5B + 0.5AB` recovers main effects 4 and −3 and interaction 1
exactly; ANOVA flags A, B and AB with replicated noisy runs; re-running with the same seed yields an
identical experiment hash while a different seed changes it; a `2^(4−1)` design with `D = ABC` has
resolution IV and recovers the main effects of a linear response; GP-EI finds the minimum of a quadratic
within 25 trials; the numerical engine's observed orders round to 1, 2, 4.

## Implementation status
**Partial.** 6 algorithms implemented and tested (8 tests). Planned: MLflow / W&B / DVC tracking,
Optuna TPE and multi-fidelity search, D-optimal and central-composite designs, parallel execution through
the job runtime, persistent experiment registry linked to Evidence records.
