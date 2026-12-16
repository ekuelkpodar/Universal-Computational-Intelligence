# Engine 33 — Stochastic Processes Engine (`stochastic_processes`)

Markov chains (DTMC/CTMC: classes, stationary laws, absorption, hitting times, transient expm), Brownian and geometric Brownian motion, random walks (lattice and graph), homogeneous and non-homogeneous Poisson processes, renewal processes, Ornstein-Uhlenbeck (exact discretisation and estimation), general SDEs (Euler-Maruyama/Milstein with strong-order check), birth-death processes, Gillespie SSA, Markovian queues via CTMC and discrete HMMs (forward-backward, Viterbi, Baum-Welch).

## Problem solved

Model, simulate and analyse random processes: Markov chains in discrete and continuous time, diffusion processes and SDEs, counting processes, birth-death and chemical reaction networks, Markovian queues and hidden Markov models.

## Scientific & mathematical foundations

- **DTMC**: communicating classes via strongly connected components, periods by BFS levels, stationary laws πP = π per closed class, fundamental matrix N = (I − Q)^{−1} for absorption times and probabilities, hitting times h = 1 + P h.
- **CTMC**: generator Q, transient law p(t) = p0 exp(Qt), stationary πQ = 0, holding times 1/q_i and the embedded jump chain.
- **Brownian motion**: Var[σ W_t] = σ² t; GBM exact solution S_t = S0 exp((μ − σ²/2) t + σ W_t), E[S_t] = S0 e^{μt}.
- **Random walks**: MSD ∝ t; on graphs the stationary law is d_i / 2m (non-bipartite connected graphs).
- **Poisson processes**: homogeneous and non-homogeneous via Lewis-Shedler thinning; time-rescaling theorem for goodness of fit.
- **Renewal processes**: elementary renewal theorem E[N(t)]/t → 1/μ, Var N(t) ~ σ² t / μ³.
- **Ornstein-Uhlenbeck**: exact updating X_{k+1} = μ + (X_k − μ)e^{−θΔ} + σ sqrt((1 − e^{−2θΔ})/(2θ)) ξ; stationary variance σ²/(2θ); estimation through the exact AR(1) likelihood.
- **SDE integration**: Euler-Maruyama (strong order 0.5) and Milstein (strong order 1.0, symbolic b'(x)); empirical strong-order estimation on nested Brownian paths.
- **Birth-death**: detailed balance π_n ∝ Π λ_{k−1}/μ_k; gambler's-ruin extinction probability; exact simulation.
- **Gillespie SSA** (direct method) for mass-action networks with combinatorial propensities; comparison with deterministic rate equations.
- **Queues**: M/M/c(/K) as birth-death CTMCs, Erlang-C, Little's law.
- **HMMs**: scaled forward-backward (numerically equivalent to log-space; cross-checked against a log-space forward pass), log-space Viterbi, Baum-Welch EM with restarts.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `dtmc` | numpy/scipy + networkx SCC | — | implemented |
| `ctmc` | scipy.linalg.expm + numpy | — | implemented |
| `brownian_motion` | numpy | — | implemented |
| `random_walk` | numpy | — | implemented |
| `poisson_process` | numpy + scipy.integrate | — | implemented |
| `renewal_process` | numpy/scipy.stats | — | implemented |
| `ornstein_uhlenbeck` | numpy | — | implemented |
| `sde_simulation` | numpy + sympy (safe expressions, symbolic b'(x)) | — | implemented |
| `birth_death` | numpy (detailed balance + exact simulation) | — | implemented |
| `gillespie_ssa` | numpy (direct method) | — | implemented |
| `markovian_queue` | scipy.linalg.expm (CTMC) + analytic formulas | — | implemented |
| `hidden_markov_model` | numpy (scaled forward-backward, log-space Viterbi) | — | implemented |

Algorithm summaries:

- `dtmc` — Discrete-time Markov chain analysis: classes/periods, stationary laws, absorption, hitting times, n-step laws, simulation.
- `ctmc` — Continuous-time Markov chain: generator validation, transient p(t) = p0 exp(Qt), stationary law, holding times, simulation.
- `brownian_motion` — Simulate (drifted) Brownian motion or exact GBM paths and compare moments with theory.
- `random_walk` — 1-D/2-D lattice walks (MSD, return probability) or walks on graphs (occupation vs degree-proportional stationary law, cover time).
- `poisson_process` — Homogeneous or non-homogeneous (Lewis-Shedler thinning) Poisson process with count and inter-arrival diagnostics.
- `renewal_process` — Renewal counting process with general inter-arrival laws; checks E[N(t)]/t -> 1/mu and Var N(t) ~ sigma^2 t / mu^3.
- `ornstein_uhlenbeck` — Exact OU simulation dX = theta (mu - X) dt + sigma dW; moments vs theory; optional exact-likelihood (AR(1)) estimation.
- `sde_simulation` — Scalar Ito SDE dX = a(X,t) dt + b(X,t) dW via Euler-Maruyama or Milstein, with optional strong-order convergence check.
- `birth_death` — Birth-death chain with state-dependent rates: detailed-balance stationary law, extinction probability and exact simulation.
- `gillespie_ssa` — Exact stochastic simulation of a mass-action reaction network; ensemble mean vs deterministic rate equations.
- `markovian_queue` — M/M/c(/K) queue as a birth-death CTMC: stationary law, L, Lq, W, Wq (Little), blocking, transient occupancy; analytic cross-check.
- `hidden_markov_model` — Discrete-emission HMM: decode (posteriors, Viterbi, log-likelihood), fit (Baum-Welch with restarts) or sample.

## Package integrations

NumPy, SciPy (expm, quadrature, ODE solvers, distributions), SymPy (safe drift/diffusion/rate expressions), NetworkX (class structure). hmmlearn, sdeint and GillesPy2 are optional alternatives (not required).

Primary packages: numpy, scipy, sympy, networkx. Optional / not installed (adapters planned unless stated): hmmlearn, sdeint, gillespy2, pomegranate.

## Inputs

Transition matrices or rate tables, process parameters, safe expressions for drift/diffusion/rates/intensities, reaction lists, symbol sequences for HMMs, optional `GraphInput` for walks.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint. All randomness is drawn from the request `seed`, so results are reproducible.

## Output interpretation

Analytic quantities (stationary laws, absorption, hitting times, queue metrics) alongside Monte Carlo summaries with theory overlays, ensemble bands, convergence-order estimates and validation checks comparing simulation with theory.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Markov property where stated
- Gaussian increments for Brownian-driven models
- Monte Carlo checks use tolerances proportional to the Monte Carlo standard error.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `dtmc`: O(n^3)
- `ctmc`: O(n^3 * len(times))
- `brownian_motion`: O(n_paths * n_steps)
- `random_walk`: O(n_walkers * n_steps)
- `poisson_process`: O(n_realizations * lambda_max T)
- `renewal_process`: O(n_realizations * T / mean)
- `ornstein_uhlenbeck`: O(n_paths * n_steps)
- `sde_simulation`: O(n_paths * n_steps)
- `birth_death`: O(max_n + n_runs * events)
- `gillespie_ssa`: O(events * reactions)
- `markovian_queue`: O(K^3)
- `hidden_markov_model`: O(T K^2) per iteration

## Known limitations

- Dense matrices for Markov chains (<= 2000 states for DTMC, <= 500 for transient CTMC)
- Scalar SDEs only (multi-dimensional SDE systems planned)
- Gillespie direct method only (tau-leaping planned)
- HMMs with discrete emissions only

## Example use cases

- Absorption analysis of a reliability or credit-rating chain
- Simulate mean-reverting rates (OU) and fit them to data
- Stochastic gene-expression simulation with the SSA
- Decode regimes in a discrete signal with an HMM

Example request:

```json
{
  "engine_id": "stochastic_processes",
  "algorithm_id": "ornstein_uhlenbeck",
  "parameters": {
    "theta": 2.0,
    "mu": 0.0,
    "sigma": 1.0,
    "x0": 3.0,
    "T": 5.0,
    "n_steps": 1000,
    "n_paths": 2000
  },
  "seed": 0
}
```

## Validation benchmark

Var[W_t] = sigma^2 t; OU stationary variance sigma^2/(2 theta); Poisson counts mean = variance = lambda T; A -> 0 SSA mean A0 e^{-kt}.

`tests/engines/test_stochastic_processes.py` (5 tests): Var[W_t] = σ² t and its slope, GBM mean, OU stationary variance σ²/(2θ) and parameter recovery, homogeneous and non-homogeneous Poisson means and time-rescaling KS, reproducibility; DTMC stationary law, hitting times (8, 6), gambler's ruin, periodicity, CTMC transient closed form, M/M/1 L = 4, W = 5, M/M/c vs Erlang-C, M/M/1/5 blocking 1/6; walk MSD slope 1, karate-club occupation vs degree law, renewal mean with O(1) correction, GBM strong orders ≈ 0.5 (EM) and ≈ 1.0 (Milstein); M/M/∞ birth-death Poisson(5), linear extinction (μ/λ)^n0, A → 0 SSA binomial mean/variance, HMM decoding/likelihood cross-check and Baum-Welch recovery; invalid input.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 12 (table above).

Planned (not implemented):

- multi-dimensional SDEs and Stratonovich calculus
- tau-leaping and next-reaction method
- Gaussian-emission HMMs
- fractional Brownian motion
- Levy and compound Poisson processes
- phase-type distributions
