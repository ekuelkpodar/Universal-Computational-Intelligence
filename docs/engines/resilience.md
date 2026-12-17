# Engine 21 — Resilience Engine (`resilience`)

Robustness and resilience of networked and engineered systems: random vs targeted attacks with the Schneider robustness index, Newman-Ziff percolation thresholds, Motter-Lai cascades with repair-crew recovery curves, redundancy (connectivity, k-cores, disjoint paths), reliability block diagrams, exact and Monte Carlo network reliability, lifetime/MTTF fitting with censoring, dependency criticality, scenario stress tests, restoration ordering and resilience-curve indicators.

## Problem solved

Quantify how networked and engineered systems withstand, degrade under and recover from failures: robustness to random and targeted node removal, percolation thresholds, cascading overload with repair, structural redundancy, component and network reliability, lifetime statistics, dependency-driven criticality, scenario stress tests and restoration planning.

## Scientific & mathematical foundations

- **Robustness index** R = (1/N) Σ_{Q=1}^{N} s(Q) (Schneider et al. 2011); giant-component curves computed in O(m α(n)) by reverse union-find for any removal order.
- **Targeted attacks**: static and adaptive (recomputed) degree and betweenness orders; scale-free networks are robust to random failure but fragile to hub removal (Albert, Jeong & Barabási 2000).
- **Percolation**: Newman-Ziff site/bond algorithm; threshold from the peak of the mean finite-cluster size; Molloy-Reed/Cohen p_c = ⟨k⟩/(⟨k²⟩ − ⟨k⟩).
- **Cascades and recovery**: Motter-Lai overload cascade (shared with the propagation engine) followed by repair crews; resilience triangle (Bruneau et al. 2003) ∫(1 − P(t)) dt, recovery time, rapidity.
- **Redundancy**: node/edge connectivity (Whitney inequality κ ≤ λ ≤ δ), Menger edge-/node-disjoint paths and minimum cuts, articulation points, bridges, k-cores, algebraic connectivity.
- **Reliability block diagrams**: series Π R_i, parallel 1 − Π(1 − R_i), k-out-of-n via Poisson-binomial DP; shared components by exact enumeration; Birnbaum and criticality importance; MTTF = ∫ R(t) dt.
- **Network reliability**: exact two-/all-terminal reliability by the factoring theorem R = p_e R(G·e) + (1 − p_e) R(G − e) with connectivity pruning; batched Monte Carlo with Wilson intervals.
- **Lifetime analysis**: censored MLE for exponential/Weibull/lognormal, exact χ² CI for exponential MTTF, bootstrap CIs, B10 life, Kaplan-Meier comparison.
- **Dependency analysis**: served demand via reachability from sources or max-flow with capacities; single-node removal impacts and single points of failure.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `attack_robustness` | numpy reverse union-find + networkx betweenness | — | implemented |
| `percolation_threshold` | numpy (Newman-Ziff union-find) | — | implemented |
| `cascade_recovery` | networkx (Motter-Lai) + discrete-time repair | — | implemented |
| `redundancy_analysis` | networkx | — | implemented |
| `reliability_block_diagram` | numpy/scipy (exact recursion, enumeration, Monte Carlo) | — | implemented |
| `network_reliability` | factoring (exact) \| batched scipy.sparse.csgraph Monte Carlo | — | implemented |
| `lifetime_analysis` | scipy.optimize (censored MLE) + bootstrap | — | implemented |
| `dependency_analysis` | networkx (reachability \| max-flow) | — | implemented |
| `stress_test` | networkx | — | implemented |
| `restoration_ordering` | networkx (greedy marginal gain) | — | implemented |
| `resilience_indicators` | numpy | — | implemented |

Algorithm summaries:

- `attack_robustness` — Giant-component curves S(q) under random failures and (adaptive) targeted attacks with robustness index R.
- `percolation_threshold` — Site/bond percolation curves (giant component and mean finite-cluster size) and threshold estimate vs Molloy-Reed theory.
- `cascade_recovery` — Motter-Lai overload cascade followed by repair-crew recovery; resilience triangle and recovery-time metrics.
- `redundancy_analysis` — Node/edge connectivity, articulation points, bridges, k-core decomposition, algebraic connectivity and disjoint paths.
- `reliability_block_diagram` — Series/parallel/k-out-of-n RBD reliability, Birnbaum importance, MTTF and Monte Carlo cross-check.
- `network_reliability` — Two-terminal (s-t) or all-terminal reliability with independent edge failures: exact factoring or Monte Carlo with CI.
- `lifetime_analysis` — Censored MLE of exponential/Weibull/lognormal lifetimes; MTTF, B10 life, hazard, Kaplan-Meier and bootstrap CIs.
- `dependency_analysis` — Rank nodes by the served demand lost when each one fails, through transitive dependencies.
- `stress_test` — Evaluate disruption scenarios: giant component, components, global efficiency and served demand (with replications).
- `restoration_ordering` — Compare restoration orders (greedy marginal gain, degree, betweenness) with a random baseline by area under the recovery curve.
- `resilience_indicators` — Robustness, resilience loss (triangle area), recovery time, rapidity and area-ratio index from a performance curve.

## Package integrations

NetworkX (connectivity, cuts, flows, betweenness), NumPy/SciPy (union-find percolation, sparse connected components, optimisation, quadrature). wntr (water networks) and pandapower (power systems) are planned physics-based adapters and are not installed; `reliability`/`lifelines` are optional alternatives.

Primary packages: networkx, numpy, scipy. Optional / not installed (adapters planned unless stated): wntr, pandapower, reliability, lifelines, networkit.

## Inputs

`GraphInput` for network algorithms; nested `Block` trees for RBDs; failure times with censoring flags; sources/demands maps; stress scenarios; performance time series.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint. All randomness is drawn from the request `seed`, so results are reproducible.

## Output interpretation

Robustness curves S(q) per strategy with R, ratio to random and collapse fractions; percolation curves and threshold estimates; resilience curves with loss area and recovery time; reliability values with importance measures and Monte Carlo cross-checks; ranked critical nodes; scenario tables.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Topological performance proxies (giant component, reachability) unless max-flow capacities are given
- Component failures independent in reliability computations unless shared components are declared
- Recovery models assume repaired components return to their original capacity without triggering new cascades.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `attack_robustness`: O(runs * m alpha(n)); adaptive betweenness O((1/recompute_fraction) * n m)
- `percolation_threshold`: O(runs * (n + m) alpha)
- `cascade_recovery`: O(rounds * n m) cascade + O(steps * crews * (n + m)) recovery
- `redundancy_analysis`: node connectivity O(n^1.5 m) for exact; k-core O(m)
- `reliability_block_diagram`: tree recursion O(size); shared components exact enumeration O(2^c)
- `network_reliability`: exact O(2^m) worst case with pruning; MC O(samples * (n + m))
- `lifetime_analysis`: O(n_bootstrap * n)
- `dependency_analysis`: O(candidates * (n + m)) reachability; O(candidates * maxflow)
- `stress_test`: O(scenarios * replications * (n + m))
- `restoration_ordering`: greedy O(d^2 (n + m)) for d damaged nodes
- `resilience_indicators`: O(n)

## Known limitations

- No physics-based flow models (AC power flow, hydraulics); wntr/pandapower adapters are planned.
- Adaptive betweenness attacks are O(n m) per recomputation and limited to moderate graph sizes.
- Exact network reliability is exponential (factoring) and restricted to small graphs; larger graphs use Monte Carlo.

## Example use cases

- Compare robustness of alternative network designs
- Find single points of failure in a supply network
- Evaluate redundancy of a k-out-of-n subsystem
- Prioritise repairs after a disruption

Example request:

```json
{
  "engine_id": "resilience",
  "algorithm_id": "reliability_block_diagram",
  "inputs": {
    "system": {
      "type": "series",
      "blocks": [
        {
          "name": "pump",
          "failure_rate": 0.01
        },
        {
          "type": "parallel",
          "blocks": [
            {
              "name": "valve_a",
              "failure_rate": 0.02
            },
            {
              "name": "valve_b",
              "failure_rate": 0.02
            }
          ]
        }
      ]
    }
  },
  "parameters": {
    "mission_time": 10,
    "n_monte_carlo": 20000
  },
  "seed": 0
}
```

## Validation benchmark

Barabasi-Albert graph more fragile under adaptive degree attack than random failure (R_targeted << R_random); analytic series/parallel/k-out-of-n reliability and MTTF; ER site percolation threshold <k>^-1.

`tests/engines/test_resilience.py` (5 tests): Barabási-Albert (n = 500) adaptive degree/betweenness attacks give R < 0.5 R_random and earlier collapse, reproducible random runs, ER bond percolation threshold ≈ 1/⟨k⟩; analytic series/parallel/2-of-3 reliability, MTTF = 2/0.03 − 1/0.05, shared-component enumeration, bridge-network two-terminal polynomial (exact and Monte Carlo CI), censored Weibull and exponential χ² CI; cascade recovery, Petersen-graph connectivity 3, dependency single points of failure and max-flow; stress test, restoration of a bridge node first, resilience-curve metrics; invalid input.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 11 (table above).

Planned (not implemented):

- wntr hydraulic resilience adapter
- pandapower N-1 contingency adapter
- common-cause failure models
- fault-tree analysis with minimal cut sets
- interdependent restoration scheduling (MILP)
