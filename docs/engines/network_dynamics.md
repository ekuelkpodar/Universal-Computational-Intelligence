# Engine 06 — Network Dynamics Engine (`network_dynamics`)

Time-varying and multi-relational networks: temporal snapshots, earliest-arrival time-respecting paths, temporal centralities, dynamic communities with Jaccard matching and life-cycle events, multiplex participation and interlayer correlations, simplicial statistics and homology, Kuramoto and Stuart-Landau synchronisation, adaptive voter co-evolution, event-driven growth and snapshot transitions.

## Problem solved

Dynamics on and of networks: time-respecting paths and centralities in temporal networks, evolving communities, multilayer and higher-order (simplicial) structure, synchronisation of coupled oscillators, adaptive networks whose topology co-evolves with node states, and growth models.

## Scientific & mathematical foundations

- **Temporal networks**: time-respecting paths (earliest arrival with optional delays and strict time ordering), temporal closeness/betweenness, snapshot aggregation.
- **Dynamic communities**: per-snapshot detection matched by Jaccard overlap; birth, death, merge, split and continuation events (Palla et al. 2007 style).
- **Multilayer networks**: participation coefficient across layers (Battiston et al. 2014), interlayer degree correlations, edge overlap.
- **Higher-order structure**: clique (flag) complexes, f-vector, Euler characteristic and Betti numbers from boundary-matrix ranks.
- **Kuramoto model**: dθ_i/dt = ω_i + (K/N) Σ_j A_ij sin(θ_j − θ_i − α); order parameter r = |⟨e^{iθ}⟩|; Lorentzian critical coupling K_c = 2γ; Stuart-Landau amplitude oscillators.
- **Adaptive voter model** (Holme-Newman 2006): rewiring probability φ vs opinion adoption; fragmentation transition near φ_c = (μ−2)/(μ−1) in mean-field approximations.
- **Growth**: preferential attachment with offset (Poisson arrivals), MLE of degree exponent.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `temporal_snapshots` | networkx | — | implemented |
| `temporal_paths` | one-pass earliest-arrival scan | — | implemented |
| `temporal_centrality` | earliest-arrival scans | — | implemented |
| `dynamic_communities` | networkx communities + Jaccard matching | — | implemented |
| `multilayer_analysis` | networkx + numpy/scipy.stats | — | implemented |
| `higher_order_stats` | numpy (boundary matrices over R) | — | implemented |
| `kuramoto` | scipy.integrate.solve_ivp (RK45) | — | implemented |
| `stuart_landau` | scipy.integrate.solve_ivp | — | implemented |
| `adaptive_voter` | numpy (link-update Monte Carlo) | — | implemented |
| `growth_model` | numpy (event-driven, Poisson arrivals) | — | implemented |
| `snapshot_transitions` | numpy | — | implemented |

Algorithm summaries:

- `temporal_snapshots` — Aggregate timestamped contacts into windowed snapshots with per-snapshot statistics.
- `temporal_paths` — Earliest-arrival time-respecting paths from a source, compared with static (aggregated) reachability.
- `temporal_centrality` — Temporal degree (contacts, distinct partners) and temporal harmonic closeness from earliest-arrival latencies.
- `dynamic_communities` — Per-snapshot communities matched across time by Jaccard similarity with birth/death/merge/split events.
- `multilayer_analysis` — Per-layer statistics, aggregate (overlay) network, multiplex participation coefficient, edge overlap and interlayer degree correlations.
- `higher_order_stats` — Hyperedge statistics plus simplicial f-vector, Euler characteristic, Betti numbers and simplicial closure ratio.
- `kuramoto` — Kuramoto(-Sakaguchi) phase oscillators on a network or all-to-all; order parameter r(t), r_inf(K) sweep and Kc estimate.
- `stuart_landau` — Diffusively coupled Stuart-Landau oscillators on a network: amplitudes, phase order parameter, amplitude-death detection.
- `adaptive_voter` — Adaptive (co-evolving) voter model: rewire discordant links with probability phi, otherwise copy the neighbour's opinion.
- `growth_model` — Event-driven growth: Poisson node arrivals attaching m links by (shifted) preferential or uniform attachment.
- `snapshot_transitions` — Edge/node persistence (Jaccard) between consecutive snapshots and empirical node-state transition matrix.

## Package integrations

NetworkX (graphs, communities), NumPy/SciPy (ODE integration with solve_ivp, sparse coupling). pathpy/teneto/XGI are optional and not required.

Primary packages: networkx, numpy, scipy. Optional / not installed (adapters planned unless stated): teneto, pathpy, raphtory, XGI, multinetx.

## Inputs

Temporal networks are `TemporalNetwork` objects (`events: [[u, v, t], ...]`, `directed`, `nodes`); multilayer inputs use `MultilayerNetwork` (layers of `NetworkDefinition`, interlayer edges); hypergraphs use `HypergraphDefinition`. Oscillator models accept an optional `GraphInput` (all-to-all mean field otherwise).

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint. All randomness is drawn from the request `seed`, so results are reproducible.

## Output interpretation

Temporal paths return earliest-arrival times and reconstructed paths; dynamic communities return per-snapshot partitions plus an event list and a Sankey diagram; Kuramoto returns r(t), the time-averaged order parameter, K_c estimates and optional sweep curves; the adaptive voter model returns the final outcome (consensus vs fragmentation), minority fraction and component statistics.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Contacts are instantaneous unless a traversal delay is given
- Snapshots aggregate events in half-open windows [t, t + window)
- Snapshot aggregation discards ordering within a window.
- Oscillator results are reported after a transient fraction of the run.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `temporal_snapshots`: O(E + S (n + m))
- `temporal_paths`: O(E log E)
- `temporal_centrality`: O(n E log E)
- `dynamic_communities`: O(S * community detection + S * C^2)
- `multilayer_analysis`: O(L (n + m) + L^2 n)
- `higher_order_stats`: O(S^3) dense rank (S simplices)
- `kuramoto`: O(steps * (n + m))
- `stuart_landau`: O(steps * (n + m))
- `adaptive_voter`: O(steps * k)
- `growth_model`: O(n m log n)
- `snapshot_transitions`: O(S (n + m))

## Known limitations

- Temporal closeness is O(n * events); bounded to 2000 nodes.
- Dynamic community tracking is a two-step (detect then match) approach; no evolutionary clustering smoothing.
- Betti numbers are computed over the reals by dense rank, so only small complexes are supported.
- Kuramoto critical coupling uses mean-field formulas (exact only for N -> infinity, all-to-all or annealed networks).

## Example use cases

- Reachability analysis in contact sequences
- Synchronisation thresholds in power-grid-like oscillator networks
- Tracking community evolution in communication networks
- Opinion fragmentation in adaptive social networks

Example request:

```json
{
  "engine_id": "network_dynamics",
  "algorithm_id": "kuramoto",
  "parameters": {
    "n": 200,
    "coupling": 2.0,
    "frequency_distribution": "lorentzian",
    "frequency_scale": 0.5,
    "t_final": 100
  },
  "seed": 1
}
```

## Validation benchmark

Hand-verifiable toy temporal paths (time-respecting reachability differs from static reachability); identical evolution for identical seeds; Kuramoto r_inf vs sqrt(1 - Kc/K) for Lorentzian frequencies.

`tests/engines/test_network_dynamics.py` (6 tests): toy temporal-path benchmark with hand-computed arrival times; reproducible growth and adaptive voter (φ = 0.9 fragmentation); Kuramoto order parameter vs sqrt(1 − K_c/K) with Lorentzian frequencies (K_c = 1); snapshots/communities/transitions; multilayer and simplicial statistics; invalid input.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 11 (table above).

Planned (not implemented):

- temporal motifs (Paranjape et al.)
- evolutionary clustering with temporal smoothing
- multilayer community detection (generalised modularity)
- pathpy higher-order path models (adapter)
