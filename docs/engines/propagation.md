# Engine 07 — Propagation & Contagion Engine (`propagation`)

Spreading processes for public-health preparedness and systemic-risk analysis: mean-field compartmental models with analytic final-size checks, stochastic network epidemics (discrete-time and Gillespie), information cascades, complex contagion, rumours, Hawkes self-excitation, load-redistribution and interdependent-network cascades, interbank clearing (Eisenberg-Noe, DebtRank), behavioural adoption, temporal and multilayer diffusion, and comparative intervention scenarios.

## Problem solved

Spreading and cascade processes: epidemics (deterministic and stochastic on networks), information cascades and threshold contagion, rumours, self-exciting event streams, load-redistribution and interdependent cascades, financial contagion, product adoption, and comparison of interventions.

## Scientific & mathematical foundations

- **Compartmental ODEs**: SI, SIS, SIR, SEIR, SIRS with frequency-dependent transmission; R0 = β/γ; final size relation s∞ = s0 exp(−R0 (1 − s∞)).
- **Network epidemics**: discrete-time Reed-Frost-type updates and exact continuous-time Gillespie simulation (with degree-based thinning); epidemic threshold λ_c ≈ 1/ρ(A).
- **Independent cascade / linear threshold** (Kempe, Kleinberg & Tardos 2003) and **complex contagion** (fractional/absolute thresholds).
- **Rumour models**: Maki-Thompson and Daley-Kendall; the classic DK final ignorant fraction ≈ 0.203.
- **Hawkes processes**: λ(t) = μ + Σ α β e^{−β(t − t_i)}; Ogata thinning; MLE with numerical-Hessian standard errors; time-rescaling KS goodness-of-fit.
- **Cascading failures**: Motter-Lai load (betweenness) with capacity (1 + α) L0; Buldyrev et al. interdependent percolation (p_c = 2.4554/⟨k⟩ for ER pairs).
- **Financial contagion**: Eisenberg-Noe clearing vector (fixed point) and DebtRank.
- **Bass diffusion**: network vs mean-field adoption curves.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `compartmental_ode` | scipy.integrate.solve_ivp (LSODA) | — | implemented |
| `network_epidemic` | numpy/scipy.sparse (discrete) \| exact SSA with thinning | — | implemented |
| `independent_cascade` | numpy Monte Carlo | — | implemented |
| `linear_threshold` | numpy Monte Carlo | — | implemented |
| `complex_contagion` | numpy | — | implemented |
| `rumor_model` | numpy event-driven Monte Carlo | — | implemented |
| `hawkes_process` | numpy + scipy.optimize (L-BFGS-B) | — | implemented |
| `load_cascade` | networkx betweenness | — | implemented |
| `interdependent_cascade` | networkx | — | implemented |
| `financial_contagion` | numpy fixed point | — | implemented |
| `behavioral_contagion` | numpy (discrete-time network Bass model) | — | implemented |
| `temporal_si` | event-driven scan | — | implemented |
| `multilayer_epidemic` | numpy/scipy.sparse discrete-time | — | implemented |
| `intervention_comparison` | numpy/scipy.sparse discrete-time SIR/SEIR | — | implemented |

Algorithm summaries:

- `compartmental_ode` — Deterministic SI/SIS/SIR/SEIR/SIRS with R0, conservation, peak and final-size (SIR/SEIR) analytic checks.
- `network_epidemic` — Stochastic SIR/SIS/SEIR on a network over many seeded runs: mean timeline with percentile bands and attack rates.
- `independent_cascade` — Independent cascade: each newly active node gets one chance to activate each inactive neighbour.
- `linear_threshold` — Linear threshold model with random uniform thresholds.
- `complex_contagion` — Watts fractional-threshold (or absolute-threshold) complex contagion from seed adopters.
- `rumor_model` — Daley-Kendall / Maki-Thompson ignorant-spreader-stifler dynamics (well-mixed or on a network).
- `hawkes_process` — Simulate an exponential-kernel Hawkes process (Ogata thinning) and/or fit it by maximum likelihood.
- `load_cascade` — Motter-Lai load-capacity cascade after an initial node failure, optionally swept over the tolerance parameter.
- `interdependent_cascade` — Buldyrev-style cascade on two interdependent networks: mutual giant component vs fraction p of initially retained nodes.
- `financial_contagion` — Eisenberg-Noe clearing vector (greatest fixed point) with defaults/equity, plus DebtRank systemic impact.
- `behavioral_contagion` — Network Bass adoption: hazard = p + q * (adopting fraction of neighbours), optional abandonment; vs mean-field Bass curve.
- `temporal_si` — SI spreading over a timestamped contact sequence, optionally contrasted with a time-shuffled null model.
- `multilayer_epidemic` — SIR/SIS on a multiplex network with per-layer transmission rates and attribution of infections to layers.
- `intervention_comparison` — Compare public-health intervention scenarios (random vs degree-targeted vaccination, contact reduction, quarantine).

## Package integrations

NetworkX, NumPy, SciPy (solve_ivp, brentq, optimize). EoN and NDlib are optional comparators (not installed).

Primary packages: numpy, scipy, networkx. Optional / not installed (adapters planned unless stated): EoN, NDlib, tick (Hawkes), epydemic.

## Inputs

Network models take `GraphInput`; temporal SI takes a `TemporalNetwork`; multilayer epidemics take `MultilayerNetwork`. Rates, initial seeds, number of runs (≤ 500) and intervention scenarios are tunable parameters.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint. All randomness is drawn from the request `seed`, so results are reproducible.

## Output interpretation

Epidemic results include trajectories with ensemble bands, attack-rate distributions, probability of a major outbreak and analytic comparisons; cascade algorithms return activated sets and sizes; Hawkes fits return parameters with standard errors, branching ratio and KS goodness of fit; intervention comparison returns paired differences under common random numbers.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Models are idealised mechanistic descriptions intended for scenario comparison, preparedness and teaching, not calibrated forecasts unless fitted to data elsewhere.
- Homogeneous mixing for compartmental ODEs; independent transmission events on networks.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `compartmental_ode`: O(steps)
- `network_epidemic`: discrete O(steps * m * runs); Gillespie O(events * runs)
- `independent_cascade`: O(runs * m)
- `linear_threshold`: O(runs * steps * m)
- `complex_contagion`: O(runs * steps * m)
- `rumor_model`: O(runs * N)
- `hawkes_process`: simulation O(n); likelihood O(n) per evaluation
- `load_cascade`: O(rounds * n m)
- `interdependent_cascade`: O(runs * |p| * iterations * (n + m))
- `financial_contagion`: O(iter * n^2)
- `behavioral_contagion`: O(runs * steps * m)
- `temporal_si`: O(runs * E log E)
- `multilayer_epidemic`: O(runs * steps * sum_l m_l)
- `intervention_comparison`: O(scenarios * runs * steps * m)

## Known limitations

- Gillespie network simulation ignores edge weights (unweighted contacts); the discrete scheme uses weights as rate multipliers.
- Load cascades recompute exact betweenness each round (O(n m)); limited to small/medium graphs.
- Hawkes support is univariate with an exponential kernel.
- No age structure, vital dynamics or spatial metapopulation coupling in the mean-field models.

## Example use cases

- Compare vaccination strategies on a contact network
- Fit a Hawkes model to event times
- Assess cascading failure in an infrastructure graph
- Estimate systemic risk with Eisenberg-Noe/DebtRank

Example request:

```json
{
  "engine_id": "propagation",
  "algorithm_id": "compartmental_ode",
  "parameters": {
    "model": "SIR",
    "beta": 0.3,
    "gamma": 0.1,
    "population": 1000,
    "initial_infected": 1,
    "t_final": 200
  },
  "seed": 0
}
```

## Validation benchmark

SIR ODE: conservation S+I+R=N, peak I vs analytic formula and final size vs ln(S0/S_inf)=R0(1-S_inf/N); stochastic SIR on a complete graph close to the mean-field final size.

`tests/engines/test_propagation.py` (7 tests): SIR attack rate vs final-size equation (0.8926 for R0 = 3); stochastic SIR on a complete graph (N = 300) within 0.03 of mean field for both schemes; cascades and rumours (DK ≈ 0.203); Hawkes simulate-and-refit; load/interdependent/financial cascades; interventions, temporal SI, multilayer and behavioural contagion; invalid input.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 14 (table above).

Planned (not implemented):

- metapopulation (mobility-coupled) models
- multivariate Hawkes / non-exponential kernels
- EoN / NDlib adapters
- influence maximisation (CELF)
