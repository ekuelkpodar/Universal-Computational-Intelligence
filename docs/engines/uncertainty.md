# Engine 22 — Uncertainty Quantification Engine (`uncertainty`)

## Problem solved
Forward uncertainty quantification: given uncertain inputs to a model, quantify the uncertainty of the
output, attribute it to inputs, separate reducible (epistemic) from irreducible (aleatoric) parts and
estimate failure probabilities. Every result uses `UncertaintyEstimate` with an explicit `kind` and
interpretation.

## Scientific & mathematical foundations
- **Monte Carlo propagation**: sample inputs from their marginals (normal, uniform, lognormal,
  triangular, beta, gamma, constant), impose correlation with a Gaussian copula `X = F⁻¹(Φ(LZ))`,
  evaluate `Y = f(X)`; report moments, quantiles, prediction interval and the CLT standard error of the mean.
- **Linear propagation (GUM / delta method)**: `Var(Y) ≈ J Σ Jᵀ` with the exact symbolic gradient `J`
  at the input means; second-order mean correction `½ tr(H Σ)` flags nonlinearity.
- **`uncertainties` backend**: independent first-order propagation with correlation tracking, for cross-checking.
- **Polynomial chaos expansion**: `Y ≈ Σ c_α Ψ_α(ξ)` with orthonormal probabilists' Hermite (normal) or
  Legendre (uniform) polynomials, total-degree basis, least-squares regression with oversampling;
  `E[Y] = c₀`, `Var(Y) = Σ_{α≠0} c_α²`, Sobol `S_i = Σ_{α ∈ A_i} c_α² / Var`, total `S_Ti`;
  leave-one-out error via the hat matrix and an independent validation R².
- **Bootstrap**: percentile and basic intervals.
- **Ensembles**: member spread; with member variances, law of total variance
  `Var = E[σ²_m] (aleatoric) + Var[μ_m] (epistemic)`.
- **Nested (double-loop) MC**: `Var(Y) = E_θ[Var(Y|θ)] + Var_θ[E(Y|θ)]` with θ epistemic.
- **Reliability**: `P_f = P[g(X) < 0]` by crude MC with Wilson interval and reliability index `β = −Φ⁻¹(P_f)`.

## Algorithms
| id | backend | status |
|---|---|---|
| `monte_carlo_propagation` | numpy + Gaussian copula | implemented |
| `linear_propagation` | sympy gradient | implemented |
| `uncertainties_propagation` | uncertainties | implemented (requires uncertainties) |
| `polynomial_chaos` | numpy least squares | implemented |
| `bootstrap_interval` | numpy | implemented |
| `ensemble_uncertainty` | numpy | implemented |
| `aleatoric_epistemic` | numpy nested MC | implemented |
| `reliability` | numpy MC + Wilson | implemented |

## Package integrations
numpy, scipy.stats, sympy, uncertainties (optional extra `uncertainty`). chaospy, OpenTURNS and UQpy are planned.

## Inputs
Model as a safe expression in the input names; inputs as `{"name": {"type": "normal", "mean": 1, "std": 0.5}}`;
optional `correlation` matrix in the order of `inputs`. Linear methods take `means` and `std` or a full
`covariance`. Limits: ≤ 2·10⁶ MC samples, ≤ 5·10⁶ nested evaluations, PCE ≤ 10 inputs, ≤ 2000 terms.

## Output interpretation
`prediction_interval` = range containing `level` of output variability; `confidence_interval` on E[Y]
or P_f = Monte Carlo sampling error only; `ensemble_spread` = disagreement between members (not
calibrated); PCE `loo_relative_error`/`validation_r2` indicate whether the surrogate (and hence its
Sobol indices) can be trusted.

## Assumptions
Correct input distributions; Gaussian-copula dependence; for linear propagation, approximate
linearity; for PCE, independent normal/uniform inputs and a smooth model.

## Computational complexity
MC O(N·cost f); linear O(d²); PCE O(N P²) with `P = C(d+p, p)`; nested O(n_outer·n_inner); reliability O(N).

## Known limitations
Expression models only (black-box engine models are supported by the sensitivity engine), no FORM/SORM,
no rare-event variance reduction, PCE limited to normal/uniform inputs, no inverse UQ / calibration.

## Example use cases
- Propagate measurement uncertainty through a physical formula and compare MC with the GUM result.
- Separate parameter uncertainty from natural variability in a risk model.
- Estimate failure probability of a structural limit state.

```json
{"engine_id": "uncertainty", "algorithm_id": "monte_carlo_propagation", "seed": 3,
 "inputs": {"expression": "x1*x2",
            "inputs": {"x1": {"type": "normal", "mean": 1, "std": 0.5}, "x2": {"type": "normal", "mean": 2, "std": 0.2}}},
 "parameters": {"n_samples": 100000, "level": 0.95}}
```

## Validation benchmark
`Y = 2X₁ + 3X₂` with `X₁~N(1,0.5²)`, `X₂~N(2,0.2²)`: MC variance within 2% of 1.36 and linear variance exact;
`Y = X₁X₂`: MC within 3% and PCE (degree 2) exact to 1e-8 of `μ₁²σ₂² + μ₂²σ₁² + σ₁²σ₂² = 1.05`; correlated
sums match `σ₁² + σ₂² + 2ρσ₁σ₂`; PCE Sobol of a linear model equals `a_i²σ_i²/Var`; P[N(0,1) > 3] = 0.00135 lies
in the Wilson interval (`tests/engines/test_uncertainty.py`).

## Implementation status
Implemented: all algorithms above. Planned: FORM/SORM, subset simulation, PCE for arbitrary marginals
(Nataf), Bayesian calibration, chaospy/OpenTURNS adapters.
