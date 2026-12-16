# Engine 36 — Inverse Problems Engine (`inverse_problems`)

Recovers causes from effects: ODE parameter identification with covariance, Fisher-information identifiability and profile likelihoods; Tikhonov (L-curve, GCV, discrepancy) and truncated-SVD regularization; sparse reconstruction (LASSO, ISTA/FISTA, OMP); Bayesian inversion (closed-form linear-Gaussian, emcee MCMC for ODE parameters); 1-D deconvolution and diffusion source localization with explicit non-uniqueness reporting.

## Problem solved

Recovers unknown causes (parameters, initial states, source terms, signals) from indirect, noisy observations of their effects, and quantifies how well — or whether — the data determine them.

## Scientific & mathematical foundations

- **Ill-posedness** (Hadamard): solutions may not exist, be unique, or depend continuously on the data. Ill-conditioning is diagnosed from singular values / condition numbers.
- **ODE parameter identification**: weighted nonlinear least squares `min sum ((y - g(x(t; theta)))/sigma)^2` with ODE solutions from LSODA; covariance `sigma^2 (J^T J)^-1` from the residual Jacobian; Fisher information rank and condition number (local identifiability); **profile likelihood** `Delta chi^2(theta_i) = (SSR_prof - SSR_min)/sigma^2` against the `chi^2_1` threshold — flat profiles indicate practical non-identifiability (Raue et al. 2009).
- **Tikhonov regularization**: `min ||A x - b||^2 + lambda^2 ||L x||^2` with L = I or difference operators; lambda by generalized cross-validation, L-curve maximum curvature, or Morozov's discrepancy principle `||A x - b|| ~ tau sigma sqrt(m)`.
- **Truncated SVD**: keep k dominant singular components; Picard plot `|u_i^T b|` vs `sigma_i`.
- **Sparse reconstruction**: LASSO / ISTA / FISTA (proximal gradient with soft thresholding), orthogonal matching pursuit; mutual coherence bound `k < (1 + 1/mu)/2` for guaranteed recovery.
- **Bayesian inversion**: linear-Gaussian posterior `C_post = (A^T C_n^-1 A + C_p^-1)^-1` with evidence and information gain; nonlinear ODE posteriors by affine-invariant ensemble MCMC (emcee) with split-R-hat and autocorrelation diagnostics.
- **Deconvolution**: Toeplitz blur operator; naive inverse vs Tikhonov, Wiener filter, Richardson-Lucy (early stopping as regularization).
- **Diffusion source estimation**: 1-D Green's function `M / sqrt(4 pi D t) exp(-(x - x0)^2 / 4 D t)` (method of images for reflecting walls); profile over source location exposes mirror-image non-uniqueness.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `ode_parameter_estimation` | scipy.optimize.least_squares (TRF) + scipy.integrate.odeint (LSODA) | — | implemented |
| `bayesian_ode_inference` | emcee affine-invariant ensemble MCMC + scipy odeint | emcee | implemented |
| `tikhonov_regularization` | numpy SVD / normal equations | — | implemented |
| `truncated_svd` | numpy SVD | — | implemented |
| `sparse_reconstruction` | FISTA/ISTA (numpy), scikit-learn Lasso/LassoCV and OrthogonalMatchingPursuit | — | implemented |
| `bayesian_linear_gaussian` | numpy closed form | — | implemented |
| `deconvolution_1d` | numpy (Toeplitz operator, FFT Wiener, Richardson-Lucy) | — | implemented |
| `diffusion_source_estimation` | analytic 1-D Green's function (method of images) + profile least squares + scipy least_squares | — | implemented |

## Package integrations

scipy (least_squares, odeint, stats), numpy, emcee, scikit-learn (Lasso/LassoCV, OMP), sympy (safe expressions). Optional/planned: PyLops (matrix-free operators), hIPPYlib (PDE-constrained inversion), DeepXDE (PINNs).

Primary packages: scipy, numpy, emcee, scikit-learn, sympy. Optional / not required: pylops, hippylib, deepxde.

## Inputs

ODE models as safe expressions per state (`{"N": "r*N*(1 - N/K)"}`), parameters with starting values and bounds, observation times and values (None for missing), optional observation functions and known noise std; linear problems as `A`, `b` with optional `x_true` for benchmarking; blurred signals with kernels; sensor positions/times/concentrations.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint.

## Output interpretation

Estimates with standard errors, Wald and profile-likelihood intervals, correlation matrices, FIM rank/condition number and unidentifiable directions, multi-start agreement; regularized solutions with the chosen lambda/k and rule, L-curve and GCV curves, Picard data, noise-propagated standard errors (explicitly excluding regularization bias); posterior means/covariances/credible intervals with variance reduction and evidence; MCMC summaries with convergence diagnostics; alternative (non-unique) source locations.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Inverse problems are generally ill-posed (Hadamard): existence, uniqueness or stability may fail; reported estimates depend on the noise model and on the regularization/prior.
- Forward model is correct up to additive Gaussian measurement noise unless stated
- Regularization / priors encode assumptions about the unknown (smoothness, sparsity, magnitude)
- Regularized and Bayesian solutions are biased toward the regularizer/prior; their uncertainty bands do not include this bias.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `ode_parameter_estimation`: O(n_starts * iterations * ODE solves); profiles add O(p * points) fits
- `bayesian_ode_inference`: O(n_walkers * n_steps) ODE solves
- `tikhonov_regularization`: O(min(m,n)^2 max(m,n)) + O(n_lambdas n^3) for L != I
- `truncated_svd`: O(min(m,n)^2 max(m,n))
- `sparse_reconstruction`: O(iterations * m n)
- `bayesian_linear_gaussian`: O(n^3 + m^3)
- `deconvolution_1d`: O(n^3) Tikhonov; O(n log n) Wiener
- `diffusion_source_estimation`: O(n_grid * n_data) profile + local refinement

## Known limitations

- Dense linear algebra only (<= 3000 unknowns); no matrix-free operators (pylops planned).
- ODE identifiability diagnostics are local (at the estimate); global structural identifiability (differential algebra) is not analyzed.
- Diffusion source estimation is 1-D with an instantaneous point release at t = 0.
- Sequential hidden-state estimation is delegated to the data_assimilation engine.

## Example use cases

- Estimating growth and carrying capacity from population counts
- Pharmacokinetic rate constants
- Deblurring a 1-D spectrum
- Locating a pollutant release from downstream sensors
- Compressed-sensing reconstruction

Example request:

```json
{
  "engine_id": "inverse_problems",
  "algorithm_id": "ode_parameter_estimation",
  "inputs": {
    "equations": {"x": "-k*x"},
    "state_vars": ["x"],
    "initial_state": {"x": 10.0},
    "parameters": {"k": {"initial": 0.3, "lower": 0.0, "upper": 5.0}},
    "t": [0, 1, 2, 3, 4, 5, 6, 7],
    "observations": {"x": [10.05, 4.46, 2.04, 0.89, 0.42, 0.18, 0.09, 0.03]}
  },
  "parameters": {"n_starts": 3, "profile_likelihood": true},
  "seed": 0
}
```

## Validation benchmark

Logistic growth r=0.5, K=100 recovered from noisy data within 10%; exponential decay rate within 5%; Tikhonov error on a Gaussian-blur Fredholm problem orders of magnitude below the naive inverse.

`tests/engines/test_inverse_problems.py` (16 test cases): logistic r = 0.5, K = 100 recovered within 10% from noisy data with identifiable profiles; exponential decay rate and initial state within 5%; product-only parameters (a*b) flagged non-identifiable (rank-deficient FIM, flat profile); Tikhonov (GCV, L-curve, discrepancy) and TSVD on a Gaussian-blur Fredholm problem with error > 10x below the naive inverse; sparse recovery (FISTA, ISTA, LASSO, OMP) with full support recall; closed-form Bayesian posterior and evidence checked against direct formulas and the Tikhonov equivalence; emcee posterior covering the true decay rate and seed-reproducible; deconvolution; diffusion source location/mass/diffusivity recovery and mirror ambiguity for a single sensor; unsafe expressions rejected.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 8 (table above).

Planned (not implemented):

- PDE-constrained inversion (hIPPYlib)
- physics-informed neural networks (DeepXDE)
- matrix-free operators (PyLops)
- total-variation regularization
- global structural identifiability (DAISY/SIAN-style)
- multi-dimensional source estimation
