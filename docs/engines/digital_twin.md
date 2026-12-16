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
| `opcua_read` | asyncua client, Read service only (anonymous) | implemented (requires asyncua; needs approval and allow-list) |
| `mqtt_subscribe` | paho-mqtt, QoS 0 SUBSCRIBE only | implemented (requires paho-mqtt; needs approval and allow-list) |

### Live connectors (read-only)
`opcua_read` polls node values and `mqtt_subscribe` collects numeric messages. Both return `t` and
`measurements` (sensor → values, `null` for a bad read or a message for another sensor), which is the
stream format `assimilate`, `replay` and `health_monitoring` take. Neither can change the remote system:

- **Off by default.** An administrator lists reachable endpoints in `UCIP_INDUSTRIAL_ENDPOINTS`
  (comma-separated URLs; scheme, host and port must match). Anything else is refused before a socket opens.
- **Approved per run.** The request must carry `approvals: ["external_connection"]`. The API audits the grant,
  the job manager refuses requests without it, and a reproduction needs a fresh approval. Research agents,
  workflows and the MCP server never add it. Results are never cached.
- **Read paths only.** The adapter module (`ucip/engines/_industrial.py`) has no write, method-call,
  node-management or publish code; a test scans its source, and the MQTT test broker records every packet
  the client sends (no PUBLISH).
- **Anonymous only.** Credentials are not accepted in inputs or URLs, because requests are stored in job
  records. MQTT over TLS (`mqtts://`) verifies the server against the system CA bundle.

## Package integrations
numpy, scipy, sympy (Jacobians); optional asyncua (OPC UA, LGPL-3.0, imported only by `opcua_read`) and
paho-mqtt (EPL-2.0/BSD-3-Clause) in the `twin` extra. Planned: FMPy (FMI co-simulation), filterpy (UKF/EnKF).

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
Live connectors are read-only and anonymous: no OPC UA subscriptions, history reads or signed/encrypted
sessions, MQTT QoS 0 only (losses are not detected), no FMI co-simulation. No UKF/EnKF/particle filters, no joint state–parameter estimation,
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
**Partial.** 11 algorithms implemented and tested; the connectors are tested against an in-process asyncua
server and a minimal local MQTT broker, not against plant equipment. Planned: secured OPC UA sessions, FMI,
UKF/EnKF, joint state–parameter estimation, persistent twin registry and event streaming.
