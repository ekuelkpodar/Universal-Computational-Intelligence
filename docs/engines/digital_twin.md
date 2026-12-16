# Engine 23 — Digital Twin Engine (`digital_twin`)

## Problem solved
Builds versioned, physics-based digital twins (ODE state model + sensor model + health thresholds),
synchronises them with sensor streams by data assimilation, replays history deterministically,
calibrates parameters, detects faults, forecasts remaining useful life and evaluates what-if scenarios.

## Scientific & mathematical foundations
- State model `ẋ = f(x, p, u(t))` (safe expressions), sensors `y = h(x, p, u, t) + v`, `v ~ N(0, R)`.
- **Extended Kalman filter**: RK4 propagation of the state with the Riccati covariance equation
  `Ṗ = F P + P Fᵀ + Q` (F = ∂f/∂x by sympy), Joseph-form update, missing measurements (NaN/None) skipped.
- **Innovation diagnostics**: normalised innovation squared (NIS) `νᵀS⁻¹ν ~ χ²(m)` per sample and in
  windows (sum ~ χ²(m·w)) for fault detection; Gaussian log-likelihood.
- **Calibration**: trust-region least squares on the simulated sensor residuals with parameter bounds,
  covariance from the Jacobian.
- **Predictive maintenance**: linear/exponential degradation fit, threshold crossing time, residual
  bootstrap interval for remaining useful life (RUL).
- **Versioning**: SHA-256 content hash of the canonical definition (excluding version/metadata); diff;
  linearised observability rank at the initial state.
- Synthetic streams with Euler–Maruyama process noise and injected faults (bias, drift, stuck, noise
  increase, parameter step).

## Algorithms
| id | backend | status |
|---|---|---|
| `twin_version` | sympy validation + SHA-256 content hash | implemented |
| `generate_sensor_stream` | RK4 / Euler–Maruyama (numpy) | implemented |
| `assimilate` | EKF (numpy RK4 + sympy Jacobians) | implemented |
| `replay` | EKF (deterministic) | implemented |
| `estimate_step` | EKF predict + update (one step) | implemented |
| `calibrate` | scipy.optimize.least_squares (trust-region reflective) | implemented |
| `predictive_maintenance` | scipy curve fitting + residual bootstrap | implemented |
| `scenario_analysis` | RK4 (numpy) | implemented |
| `health_monitoring` | EKF innovations + chi-square tests (scipy.stats) | implemented |

## Package integrations
numpy, scipy, sympy (Jacobians). Planned: asyncua (OPC UA), paho-mqtt, FMPy (FMI co-simulation),
filterpy (UKF/EnKF).

## Inputs
`twin`: `TwinDefinition` (name, version, assets, state_variables, parameters, inputs as expressions of t,
equations, initial_state, sensors `{name, expression, noise_std}`, process_noise_std, health thresholds,
units). Streams: `t` and `measurements` (sensor → values, `null` for missing).

## Output interpretation
Filtered states with ±σ bands, innovations, NIS and consistency fraction, log-likelihood, RMSE vs truth
(synthetic benchmarks), detected anomaly episodes with times, calibrated parameters with standard errors,
RUL estimate and bootstrap interval, scenario trajectories and health-threshold breaches, and a
`replay_hash` that identifies a replay bit-for-bit.

## Assumptions
Model structure is correct up to Gaussian process and measurement noise; the EKF linearisation is
adequate; sensors are independent; degradation follows the chosen trend family for RUL.

## Computational complexity
EKF O(samples × substeps × n³); calibration O(iterations × simulation); scenario runs O(scenarios × steps).

## Known limitations
No live connectors (OPC UA/MQTT/FMI), no UKF/EnKF/particle filters, no joint state–parameter estimation,
no persistent twin registry (versions are content-hashed but not stored by this engine).

## Example use cases
- Track a cooling tank temperature and detect a drifting sensor.
- Calibrate a heat-transfer coefficient from logged data, then forecast when a threshold is crossed.

```json
{"engine_id": "digital_twin", "algorithm_id": "generate_sensor_stream",
 "inputs": {"twin": {"name": "tank", "state_variables": ["T"], "parameters": {"k": 0.1, "Ta": 20},
                     "equations": {"T": "-k*(T - Ta)"}, "initial_state": {"T": 80},
                     "sensors": [{"name": "temp", "expression": "T", "noise_std": 0.5}],
                     "process_noise_std": {"T": 0.05}},
            "t_final": 30, "sample_dt": 0.5,
            "faults": [{"type": "sensor_bias", "target": "temp", "magnitude": 3.0, "t_start": 20}]}}
```

## Validation benchmark
EKF on a synthetic oscillator twin gives state RMSE < 0.3× the sensor noise and mean NIS per degree of
freedom in [0.5, 1.5]; an injected sensor bias at t = 20 is flagged by the windowed NIS test within one
time unit with no earlier false alarm; streaming `estimate_step` matches batch assimilation; calibration
recovers the true parameter; streams and replays are bit-reproducible.

## Implementation status
**Partial.** 9 algorithms implemented and tested (7 tests). Planned: OPC UA / MQTT / FMI adapters,
UKF/EnKF, joint state–parameter estimation, persistent twin registry and event streaming.
