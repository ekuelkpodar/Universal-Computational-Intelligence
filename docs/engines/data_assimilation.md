# Engine 37 — Data Assimilation Engine (`data_assimilation`)

Sequential and variational state estimation: Kalman filter + RTS smoother, EKF (symbolic Jacobians), UKF, stochastic EnKF with inflation, bootstrap particle filter, multi-sensor fusion, EnKF assimilation into ODE models with joint parameter estimation, 3D-Var and strong-constraint 4D-Var with adjoint gradients. Reports innovations, NIS/NEES consistency and log-likelihood.

## Problem solved

Estimates the evolving hidden state of a dynamical system (and optionally its parameters) by combining model forecasts with noisy, possibly incomplete observations — sequentially (filters/smoothers) or over a time window (variational methods) — and checks whether the assumed error statistics are consistent with the data.

## Scientific & mathematical foundations

- **State-space model**: `x_{k+1} = f(x_k) + w_k, w ~ N(0, Q)`; `y_k = h(x_k) + v_k, v ~ N(0, R)`.
- **Kalman filter** (optimal for linear-Gaussian models) with Joseph-form covariance update; **Rauch-Tung-Striebel smoother**; log-likelihood from the innovation decomposition.
- **Extended Kalman filter**: linearization with exact symbolic Jacobians (sympy) — for continuous models, the exact Jacobian of the RK4 one-step map (tangent-linear model).
- **Unscented Kalman filter**: scaled unscented transform with 2n + 1 sigma points (Van der Merwe).
- **Ensemble Kalman filter** (stochastic, perturbed observations; Evensen) with multiplicative inflation; converges to the KF as N -> infinity for linear-Gaussian models.
- **Particle filter**: bootstrap SIR with systematic resampling when the effective sample size `ESS = 1 / sum w_i^2` drops below a threshold; unbiased likelihood estimate.
- **Sensor fusion**: information-filter (BLUE) fusion of independent sensors; covariance intersection for unknown correlations; per-sensor chi-square consistency tests.
- **3D-Var**: `J(x) = 1/2 (x - x_b)^T B^-1 (x - x_b) + 1/2 (y - h(x))^T R^-1 (y - h(x))`; equals the KF analysis for linear h.
- **Strong-constraint 4D-Var**: optimize the initial state over a window with gradients from the adjoint (transpose of the tangent-linear model), verified by finite differences; equals the RTS smoother at t0 when Q = 0.
- **Consistency**: normalized innovation squared (NIS) and normalized estimation error squared (NEES) chi-square tests (NEES uses an autocorrelation-corrected effective sample size).

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `kalman_filter` | numpy (Joseph-form update) + RTS smoother; optional filterpy cross-check | — | implemented |
| `extended_kalman_filter` | numpy + sympy symbolic Jacobians (tangent-linear RK4 for continuous models) | — | implemented |
| `unscented_kalman_filter` | numpy (scaled unscented transform, Van der Merwe sigma points) | — | implemented |
| `ensemble_kalman_filter` | numpy stochastic EnKF (perturbed observations, multiplicative inflation) | — | implemented |
| `particle_filter` | numpy bootstrap SIR (systematic resampling) | — | implemented |
| `sensor_fusion` | numpy information filter / covariance intersection | — | implemented |
| `variational_3dvar` | scipy L-BFGS-B with analytic gradient (sympy Jacobian for nonlinear h) | — | implemented |
| `variational_4dvar` | scipy L-BFGS-B with adjoint (tangent-linear transpose) gradient | — | implemented |
| `ode_sequential_assimilation` | EnKF analysis + scipy.integrate.solve_ivp ensemble forecasts (vectorized RHS) | — | implemented |

## Package integrations

numpy, scipy (solve_ivp, L-BFGS-B, stats), sympy (symbolic Jacobians of safe expressions), filterpy (cross-check of the linear KF). Optional/planned: pykalman (EM learning of Q/R), DAPPER.

Primary packages: numpy, scipy, sympy, filterpy. Optional / not required: pykalman, dapper.

## Inputs

Either linear matrices (`transition_matrix`, `observation_matrix`) or safe expressions (`transition` per state — next value, or time derivative with `continuous: true`, `dt`, `substeps`; `observation` per measured quantity) with `parameters`; covariances `Q`, `R`, `P0` as scalars, variance vectors or matrices; prior mean `x0`; `observations` as a T x p array with `null` for missing values; optional `x_true` for benchmarking. ODE assimilation takes equations, observation times and per-state observations.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint.

## Output interpretation

Filtered (and smoothed) means and standard deviations, innovations, NIS/NEES with chi-square consistency verdicts and diagnostic warnings (e.g. 'R or Q too small'), log-likelihood, ensemble spread, particle ESS history and quantiles, fused estimates with per-sensor consistency, variational analyses with cost components, analysis covariance and adjoint-gradient checks, and errors versus truth when provided.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Process and measurement noise are zero-mean, white, mutually independent and Gaussian with the given covariances
- Model and observation operators are correctly specified
- Q and R are assumed known; misspecification is detected (NIS/NEES) but not corrected.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `kalman_filter`: O(T n^3)
- `extended_kalman_filter`: O(T n^3)
- `unscented_kalman_filter`: O(T n^3)
- `ensemble_kalman_filter`: O(T N n m + T m^3)
- `particle_filter`: O(T N n)
- `sensor_fusion`: O(S n^3)
- `variational_3dvar`: O(iterations * (n^2 + m n))
- `variational_4dvar`: O(iterations * T n^2)
- `ode_sequential_assimilation`: O(n_obs * (ODE solve of n*N system + N m^2))

## Known limitations

- Dense covariances: state dimension limited to small/medium systems (no localization).
- Model error in 4D-Var is not represented (strong constraint).
- Particle filters degenerate in high dimension; no auxiliary or regularized variants.
- Continuous models are discretized with fixed-step RK4 (Q is the per-step process noise).

## Example use cases

- Target tracking with a constant-velocity model
- Pendulum/robot state from nonlinear measurements
- Epidemic or population model state and growth-rate estimation from noisy counts
- Fusing redundant sensors with outlier detection
- Initial-condition estimation for chaotic models (Lorenz-63)

Example request:

```json
{
  "engine_id": "data_assimilation",
  "algorithm_id": "kalman_filter",
  "inputs": {
    "state_vars": ["pos", "vel"],
    "transition_matrix": [[1, 1], [0, 1]],
    "observation_matrix": [[1, 0]],
    "Q": [[0.0033, 0.005], [0.005, 0.01]],
    "R": 1.0,
    "x0": [0.0, 1.0],
    "P0": [1.0, 1.0],
    "observations": [[0.3], [-0.4], [2.9], [2.1], [null], [6.3], [5.1], [7.9]]
  },
  "parameters": {"smooth": true},
  "seed": 0
}
```

## Validation benchmark

Constant-velocity tracking: KF position RMSE below measurement RMSE with chi-square-consistent NEES; EnKF converges to the KF for large ensembles; 3D-Var equals the KF analysis for linear models; 4D-Var initial state equals the RTS smoother with Q = 0.

`tests/engines/test_data_assimilation.py` (11 test cases): constant-velocity tracking — KF position RMSE below measurement RMSE, smoother better than filter, NIS and NEES chi-square consistent, identical to filterpy to 1e-8; missing observations; misspecified R detected by the NIS test; EnKF with 4000 members within 0.15 of the KF mean and 10% of its std, seed-reproducible; EKF and UKF on a nonlinear pendulum observed through sin(theta); particle filter on the univariate nonstationary growth model; sensor fusion (inverse-variance weights, outlier sensor flagged, partial sensors, covariance intersection); 3D-Var equals the KF update and solves a nonlinear range observation; 4D-Var equals the RTS smoother with Q = 0 and recovers the Lorenz-63 initial state with verified adjoint gradients; ODE EnKF with joint growth-rate estimation; invalid covariances/expressions/shapes rejected.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 9 (table above).

Planned (not implemented):

- covariance localization (Gaspari-Cohn)
- ensemble square-root filters (ETKF/LETKF)
- weak-constraint 4D-Var
- adaptive Q/R estimation
- pykalman EM parameter learning
- DAPPER adapter
- auxiliary / regularized particle filters
