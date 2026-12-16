# Engine 39 — Scientific Discovery Engine (`scientific_discovery`)

## Problem solved
Discovers candidate governing equations, invariants, scaling laws and dimensionless groups from data,
compares candidate models, tests for hidden variables and turns findings into falsifiable hypotheses.
Every discovered equation is reported with held-out validation and is labelled a **candidate**, never a
law.

## Scientific & mathematical foundations
- **SINDy**: `Ẋ ≈ Θ(X) Ξ` with a polynomial (+ trigonometric) library Θ, sparse Ξ by sequentially
  thresholded least squares (STLSQ, ridge α); derivatives by finite differences or Savitzky–Golay.
  Validation by simulating the identified ODE on held-out time.
- **Symbolic regression** (library form): exhaustive subset search over library terms up to `max_terms`
  plus the STLSQ path; Pareto front of complexity vs error; model selection by BIC/AIC.
- **Dynamic mode decomposition**: exact DMD `A ≈ X' X⁺` on a rank-r SVD subspace; eigenvalues → growth
  rates and frequencies; **EDMD** with a polynomial dictionary approximates the Koopman operator.
- **Conservation laws**: null space (small singular values) of `d/dt Θ(X)` gives combinations `cᵀΘ(X)`
  constant along trajectories; validated on separate trajectories.
- **Buckingham π**: integer/rational null space of the dimension matrix (sympy, exact); optional target
  variable isolated with exponent 1.
- **Scaling laws**: OLS in log–log space with t confidence intervals for exponents; comparison with
  expected exponents.
- **Latent SINDy**: PCA/SVD reduction to an energy-selected latent space followed by SINDy.
- **Hidden-variable test**: improvement from delay augmentation and false-nearest-neighbour embedding
  dimension (heuristic indicators).
- **Model comparison**: parameter fitting by derivative matching, AIC/BIC, out-of-sample simulation error.

## Algorithms
| id | backend | status |
|---|---|---|
| `sindy` | pysindy (STLSQ) + independent numpy STLSQ cross-check | implemented (requires pysindy) |
| `symbolic_regression` | numpy (library + subset OLS + STLSQ path), BIC/AIC | implemented |
| `pysr_regression` | PySR (Julia SymbolicRegression.jl) | optional (requires pysr; not installed) |
| `dmd` | pydmd.DMD + numpy exact DMD cross-check | implemented (requires pydmd) |
| `koopman_edmd` | numpy EDMD with polynomial dictionary | implemented |
| `conservation_laws` | numpy SVD null space of library time-derivatives | implemented |
| `buckingham_pi` | sympy exact rational null space | implemented |
| `scaling_law` | OLS in log space (numpy/scipy) | implemented |
| `latent_sindy` | numpy SVD/PCA + numpy STLSQ | implemented |
| `hidden_variable_test` | numpy (delay-augmented regression + false nearest neighbours) | implemented |
| `model_comparison` | scipy least_squares + AIC/BIC + solve_ivp out-of-sample simulation | implemented |
| `generate_hypotheses` | rule-based templates over discovered structure | implemented |

## Package integrations
pysindy 2.x, pydmd, sympy, scipy, numpy. Optional: PySR (Julia). Planned: DeepXDE (PINNs),
neuraloperator, PyKoopman.

## Inputs
Trajectories as `t` and `X` (time × variables) with `variables` names; regression data `X`, `y`;
snapshot matrices for DMD; dimension specs like `"M*L/T^2"` or `{"L": 1, "T": -2}`; candidate models as
safe-expression ODE systems.

## Output interpretation
Equations (text and LaTeX), coefficient tables, sparsity, training and held-out errors (NRMSE),
simulation-based validation, Pareto fronts, eigenvalues/modes, invariants with their validation drift,
π groups, exponent CIs, and ranked models with AIC/BIC weights. A high held-out error, a warning flag
on noise, or a hidden-variable indication means the candidate must not be trusted.

## Assumptions
The true dynamics are (approximately) sparse in the chosen library; sampling is dense enough for
derivative estimation; noise is moderate; variables are observed (unless testing for hidden ones).

## Computational complexity
SINDy O(iterations × n·p²) for p library terms; subset search O(C(p, k)) capped by `max_subsets`;
DMD O(n m r); Buckingham π O(variables³).

## Known limitations
Library-bound discovery (cannot find terms outside the library); derivative estimation amplifies noise;
no weak-form SINDy, control inputs (SINDYc), ensembles or PDE discovery; hidden-variable test is
heuristic; PySR requires a Julia installation.

## Example use cases
- Recover Lotka–Volterra equations from population time series.
- Find the energy invariant of a conservative oscillator.
- Derive π groups for a pendulum or drag problem and fit the scaling exponent.

```json
{"engine_id": "scientific_discovery", "algorithm_id": "buckingham_pi",
 "inputs": {"variables": {"T": "T", "L": "L", "g": "L/T^2", "m": "M"}, "target": "T"}}
```

## Validation benchmark
Noise-free Lotka–Volterra coefficients recovered within 5%, correct support with 1% noise (Savitzky–Golay);
Lorenz support recovered; pure noise flagged as having no structure; pendulum π group `T·√(g/L)`;
harmonic-oscillator energy found as an invariant.

## Implementation status
**Partial.** 11 algorithms implemented and tested plus the optional PySR adapter (14 tests). Planned:
DeepXDE PINNs, neural operators, weak-form SINDy, SINDYc, ensemble SINDy, PyKoopman, PDE-FIND.
