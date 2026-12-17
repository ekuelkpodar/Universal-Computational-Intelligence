# Engine 35 — Sensitivity Analysis Engine (`sensitivity_analysis`)

## Problem solved
Determine which model parameters drive the output and how they interact — globally over parameter
ranges (Sobol, Morris, FAST) or locally around a nominal point (derivatives and elasticities) — for
models written as safe expressions **or for any other UCIP engine algorithm** used as a black box.

## Scientific & mathematical foundations
- **Sobol indices** (variance decomposition / ANOVA–HDMR): `S_i = Var(E[Y|X_i])/Var(Y)`,
  `S_Ti = E[Var(Y|X_~i)]/Var(Y)`, second-order `S_ij`; Saltelli sampling with Sobol sequences
  (N(2d+2) runs) and Saltelli/Jansen estimators with bootstrap confidence intervals. Interaction
  strength `S_Ti − S_i`.
- **Morris elementary effects**: `EE_i = [f(x + Δe_i) − f(x)]/Δ` along r trajectories; `μ*` (mean
  |EE|, influence) and `σ` (nonlinearity/interactions).
- **Extended FAST**: Fourier amplitudes of the output along search curves give first-order and total indices.
- **Local sensitivity**: central differences, elasticities `(∂Y/∂x)·x/Y`, range-scaled
  sensitivities `(∂Y/∂x)·(upper − lower)`.

## Algorithms
| id | backend | status |
|---|---|---|
| `sobol` | SALib (sobol sampler + analyzer) | implemented (requires SALib) |
| `morris` | SALib | implemented (requires SALib) |
| `fast` | SALib extended FAST | implemented (requires SALib) |
| `local_derivative` | central finite differences | implemented |

## Package integrations
SALib (optional extra `sensitivity`), numpy, and the UCIP registry for engine models
(`ucip.core.registry.get_registry().get(engine_id).execute(...)`). OpenTURNS is planned.

## Inputs
`parameters`: `{name: [lower, upper]}` (independent uniform). Exactly one model:
- `expression`: safe expression of the parameters, or
- `engine_model`: `{"engine_id", "algorithm_id", "inputs" (base inputs), "parameter_paths"
  ({param: "dot.path"} inside inputs, default top-level key = parameter name), "output_path"
  (dot path into the result outputs to a finite scalar; list indices allowed, e.g. "y.x.-1")}`.
Evaluation caps: 20 000 runs for expressions, 2 000 for engine models; recursion into this engine is refused.

## Output interpretation
`S1`/`ST` with `*_conf` half-widths (Sobol': bootstrap; Monte Carlo estimation error, not parameter
uncertainty; FAST reports `replicate_spread` instead), `S2` for pairs, `interaction = ST − S1`, rankings, number of evaluations. Indices are
fractions of output variance under the assumed uniform input ranges. Morris ranks but does not
apportion variance. Local results hold only near the nominal point.

## Assumptions
Independent uniform inputs over the given bounds; finite output variance; differentiability for local methods.

## Computational complexity
Sobol N(2d+2) (or N(d+2)) evaluations; Morris r(d+1); FAST 2N·d (two replicates); local 2d+1 — times the model cost
(engine models run sequentially in-process).

## Known limitations
No correlated or non-uniform inputs, no Shapley/delta/PAWN/DGSM indices, no parallel evaluation of
engine models. FAST can be badly wrong (0.15 on the G-function) on non-smooth models with interactions, and
more samples do not fix it; its only uncertainty measure is the spread of two random-phase replicates, which can
agree while both are wrong. Prefer `sobol` when the evaluation budget allows.

## Example use cases
- Screen 20 parameters of an epidemic model with Morris before calibrating the important ones.
- Quantify interactions in an engineering formula with Sobol S2.
- Sensitivity of an ODE solution computed by the numerical engine to its rate constants (engine model).

```json
{"engine_id": "sensitivity_analysis", "algorithm_id": "local_derivative",
 "inputs": {"parameters": {"k": [0.5, 2.0]},
            "engine_model": {"engine_id": "numerical", "algorithm_id": "ode_solve",
                             "inputs": {"equations": {"y": "-k*y"}, "initial_conditions": {"y": 1.0}, "t_span": [0, 1],
                                        "parameters": {"k": 1.0}},
                             "parameter_paths": {"k": "parameters.k"}, "output_path": "y.y.-1"}}}
```

## Validation benchmark
Ishigami function (a = 7, b = 0.1) on [−π, π]³ with N = 1024: S1 ≈ (0.314, 0.442, 0.000) and ST ≈
(0.558, 0.442, 0.244) within 0.05, S13 ≈ 0.244; FAST S1 within 0.06; Morris μ* of `5a + b` equals 5 for `a` and
0 for an inert `c`; local elasticities of `a·b²` are (1, 2); an engine model (`numerical.quad` of x² up to `upper`)
gives gradient 2.25 and elasticity 3 at upper = 1.5 (`tests/engines/test_sensitivity_analysis.py`).

**External:** scored against the exact Sobol' indices of the Ishigami function (a = 7, b = 0.1) and the Sobol'
G-function (a_i = (i − 1)/2, d = 8; a_i = 6.52, d = 10), whose closed forms are recomputed by quadrature, over
20 seeds each (`docs/EXTERNAL_VALIDATION.md`). Sobol' is within 0.055 of every S1 and ST, and its 95% bootstrap
intervals cover the exact values 97–100% of the time; Morris μ* ranks the G-function inputs like the exact
total indices; local gradients agree with the analytic ones to 1e-8. FAST is within 0.021 on Ishigami but off by
up to 0.15 on the G-function, and more samples do not help. SALib's bootstrap intervals for FAST were exactly
zero there, so the engine now runs FAST twice with independent random phases, reports the mean and the spread,
and warns when the two replicates disagree by more than 0.01 (every G-function run, no Ishigami run).

## Implementation status
Implemented: all algorithms above. Planned: correlated/non-uniform inputs (Shapley effects), delta
moment-independent measure, PAWN and DGSM, parallel engine-model evaluation via the job queue,
given-data estimators.
