# Engine 08 — Simulation Engine (`simulation`)

General-purpose simulation: SimPy discrete-event queues with analytic Erlang-C comparison, replications and deterministic event-log replay; continuous simulation with event detection; Monte Carlo with random/LHS/Sobol sampling; random-parameter ensembles; parameter sweeps; hybrid discrete/continuous simulation; Jacobi/Gauss-Seidel co-simulation compared to the monolithic solution.

## Problem solved

General-purpose simulation: discrete-event queueing with replications and reproducible event logs, deterministic ODE simulation with events, Monte Carlo uncertainty propagation, ensembles and parameter sweeps, hybrid (continuous + discrete) simulation, and co-simulation of coupled subsystems.

## Scientific & mathematical foundations

- **Discrete-event simulation** (SimPy): M/M/c and M/G/c queues; warm-up deletion; replication-based confidence intervals (Student t).
- **Queueing theory**: Erlang-C waiting probability and Little's law for analytic cross-checks.
- **ODE integration**: SciPy solve_ivp with terminal/non-terminal events; safe symbolic right-hand sides.
- **Monte Carlo**: plain random, Latin hypercube and scrambled Sobol sampling; batch means; Wilson intervals for exceedance probabilities.
- **Hybrid systems**: periodic, scheduled and state events with state resets (e.g. dosing, bouncing ball).
- **Co-simulation**: Jacobi and Gauss-Seidel macro-step coupling compared with a monolithic DOP853 reference and an empirical convergence order.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `queue_simulation` | simpy | simpy | implemented |
| `queue_replay` | simpy | simpy | implemented |
| `ode_simulation` | scipy.integrate.solve_ivp (events) | — | implemented |
| `monte_carlo` | numpy + scipy.stats.qmc | — | implemented |
| `ode_ensemble` | scipy.integrate.solve_ivp | — | implemented |
| `parameter_sweep` | scipy.integrate.solve_ivp (+ joblib threads) | — | implemented |
| `hybrid_simulation` | scipy.integrate.solve_ivp + event scheduler | — | implemented |
| `co_simulation` | fixed-step Jacobi / Gauss-Seidel master + scipy subsolvers | — | implemented |

Algorithm summaries:

- `queue_simulation` — M/M/c (or M/G/c) queue in SimPy with warm-up, replications, CIs vs Erlang-C theory and a replayable event log.
- `queue_replay` — Deterministically replay a recorded queue event log; verifies identical events/statistics and reports a checkpoint state.
- `ode_simulation` — Continuous simulation of a safe-expression ODE with zero-crossing events and terminal stopping conditions.
- `monte_carlo` — Monte Carlo propagation through a safe-expression model with independent seeded batches and convergence trace.
- `ode_ensemble` — Ensemble of ODE simulations with random parameters / initial conditions: mean and percentile bands per state.
- `parameter_sweep` — Full-factorial parameter sweep of an ODE model with per-run summary metrics (final, max, argmax, mean).
- `hybrid_simulation` — Hybrid simulation: ODE flow interrupted by scheduled, periodic and state-triggered discrete updates (e.g. dosing, resets).
- `co_simulation` — Co-simulate two coupled ODE subsystems with a fixed-step master algorithm and compare to the monolithic solution.

## Package integrations

SimPy (discrete events), SciPy (ODEs, quasi-Monte Carlo), NumPy, joblib (optional threaded sweeps). FMI/FMPy, Ray and Dask adapters are planned.

Primary packages: simpy, scipy, numpy. Optional / not installed (adapters planned unless stated): joblib (parallel sweeps), salabim, PyFMI / FMPy (FMI co-simulation), ray.

## Inputs

Rates and distributions for queues; ODE equations as safe expressions (`{state: rhs}`) with parameters; `Distribution` specs for Monte Carlo inputs; sweep grids.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint. All randomness is drawn from the request `seed`, so results are reproducible.

## Output interpretation

Queue results report per-replication and pooled waiting times, utilisation and queue lengths with confidence intervals and analytic comparisons, plus an event log hash enabling exact replay; ODE results return trajectories and event times; Monte Carlo returns summary statistics, quantiles and exceedance probabilities with CIs.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Model expressions are parsed by the safe expression parser (no eval)
- Replications are independent (child seeds from a SeedSequence).

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `queue_simulation`: O(replications * customers * log c)
- `queue_replay`: O(customers log c)
- `ode_simulation`: O(steps * n_state)
- `monte_carlo`: O(n_samples)
- `ode_ensemble`: O(members * steps)
- `parameter_sweep`: O(prod(grid) * steps)
- `hybrid_simulation`: O(events * segment steps)
- `co_simulation`: O((T/H) * substeps)

## Known limitations

- Queue models are single-station FIFO c-server queues; networks of queues and priorities are not built in.
- Analytic queue comparison is available for M/M/c only (other service distributions are simulated only).
- Co-simulation uses zero-order-hold coupling (first-order accurate in the macro step); no FMI import.
- Parallel sweeps use joblib threads (GIL-bound for Python-level right-hand sides).

## Example use cases

- Staffing a service desk (M/M/c)
- Propagating parameter uncertainty through a model
- Simulating a periodic dosing regimen
- Testing coupling schemes for co-simulated subsystems

Example request:

```json
{
  "engine_id": "simulation",
  "algorithm_id": "queue_simulation",
  "parameters": {
    "arrival_rate": 0.7,
    "service_rate": 1.0,
    "servers": 1,
    "horizon": 5000,
    "warmup": 500,
    "replications": 10
  },
  "seed": 42
}
```

## Validation benchmark

M/M/1 with rho=0.7: simulated L and W within replication CIs of L=rho/(1-rho), W=1/(mu-lambda); periodic-dosing trough vs analytic steady state.

`tests/engines/test_simulation.py` (6 tests): M/M/1 mean wait vs theory within CI; exact replay of event logs; hybrid dosing trough and bouncing-ball events; ODE terminal events (t = 10/9.81); Monte Carlo/sweep/ensemble; co-simulation convergence; invalid input.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 8 (table above).

Planned (not implemented):

- FMI/FMU co-simulation import (FMPy adapter)
- queueing networks (Jackson) and priority queues
- distributed execution (Ray/Dask)
- higher-order co-simulation extrapolation
