# Engine 09 — Agent-Based Modelling Engine (`agent_based`)

Agent-based and individual-based simulation of scientific agents (people, animals, particles, cells, voters) with explicit local rules: Schelling segregation, Vicsek/Boids flocking, opinion dynamics, predator-prey, cellular automata, Moran evolutionary dynamics, spatial prisoner's dilemma and batch experiments. Simulated scientific agents following explicit local rules; these are NOT LLM/software agents.

## Problem solved

Classic agent-based and lattice models of collective behaviour: segregation, flocking, opinion dynamics, predator-prey ecology, cellular automata, evolutionary dynamics and spatial games, with batch experimentation. Agents here are simulated individuals in a scientific model — NOT LLM/software agents.

## Scientific & mathematical foundations

- **Schelling segregation**: agents relocate when the like-neighbour fraction falls below a threshold; segregation index and dissimilarity.
- **Vicsek / boids flocking**: alignment with noise; polarisation order parameter and noise-driven order-disorder transition.
- **Opinion dynamics**: DeGroot averaging (consensus predicted by the left Perron eigenvector), Deffuant bounded confidence, voter model.
- **Wolf-sheep-grass predator-prey** with energy budgets and regrowth.
- **Cellular automata**: elementary (Wolfram rules) and Life-like (B/S rules) with cycle and spaceship detection.
- **Moran process**: fixation probability ρ = (1 − 1/r)/(1 − 1/r^N) (well-mixed and isothermal graphs; star amplifier).
- **Spatial prisoner's dilemma** (Nowak-May 1992) with synchronous and asynchronous updating.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `schelling` | numpy \| mesa | — | implemented |
| `flocking` | numpy + scipy.spatial.cKDTree (periodic) | — | implemented |
| `opinion_dynamics` | numpy/scipy.sparse | — | implemented |
| `predator_prey` | numpy | — | implemented |
| `cellular_automaton` | numpy/scipy.signal | — | implemented |
| `moran_process` | numpy (vectorised embedded chain \| agent-level on graphs) | — | implemented |
| `spatial_prisoners_dilemma` | numpy/scipy.signal | — | implemented |
| `batch_run` | engine-internal | — | implemented |

Algorithm summaries:

- `schelling` — Schelling segregation: unhappy agents relocate; reports segregation indices and unhappiness over time.
- `flocking` — Vicsek or Boids collective motion; polarisation order parameter vs time and (optionally) vs noise.
- `opinion_dynamics` — Network opinion dynamics: DeGroot averaging (consensus prediction), Deffuant bounded confidence, voter model.
- `predator_prey` — Individual-based predator-prey (wolf-sheep-grass) model on a grid with energy budgets and stochastic reproduction.
- `cellular_automaton` — Elementary (Wolfram rule 0-255) or Life-like 2-D cellular automata with period / still-life / spaceship detection.
- `moran_process` — Moran birth-death process: fixation probability and time vs the analytic (1-1/r^i)/(1-1/r^N) formula.
- `spatial_prisoners_dilemma` — Nowak-May spatial prisoner's dilemma with synchronous or random-sequential imitate-the-best updating.
- `batch_run` — Run any model of this engine over a parameter grid with seeded replications; aggregates a scalar metric with CIs.

## Package integrations

NumPy and SciPy (cKDTree neighbour search). Mesa 3 is used as an optional backend for Schelling (`backend="mesa"`); other Mesa ports are planned.

Primary packages: numpy, scipy, networkx. Optional / not installed (adapters planned unless stated): mesa (Schelling backend), agentpy, NetLogo (pyNetLogo), repast4py.

## Inputs

Model parameters (grid size, densities, thresholds, noise, rates, rules) and step counts; opinion dynamics and Moran processes optionally take a `GraphInput`.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint. All randomness is drawn from the request `seed`, so results are reproducible.

## Output interpretation

Time series of order parameters (segregation, polarisation, populations, cooperation level), final states/snapshots as heatmaps, analytic comparisons (DeGroot consensus value, Moran fixation probability) and batch summaries across seeds.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Simulated scientific agents following explicit local rules; these are NOT LLM/software agents.
- Periodic (torus) boundaries unless stated
- Discrete time steps
- Agents follow fixed behavioural rules; results are distributions over random seeds, not point predictions.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `schelling`: O(steps * L^2)
- `flocking`: O(steps * N log N)
- `opinion_dynamics`: DeGroot O(steps m); Deffuant/voter O(steps * n)
- `predator_prey`: O(steps * (prey + predators))
- `cellular_automaton`: O(steps * cells)
- `moran_process`: well-mixed O(runs * N); graph O(runs * N^2 log N)
- `spatial_prisoners_dilemma`: O(steps * L^2)
- `batch_run`: O(grid * replications * model cost)

## Known limitations

- Models are canonical/stylised; calibration to empirical data is out of scope here.
- Python-level loops bound asynchronous updates to moderate sizes (Field limits).
- Mesa backend is provided for Schelling only.

## Example use cases

- Explore segregation thresholds
- Study consensus formation on a social graph
- Compare evolutionary fixation on different topologies
- Teach emergence with cellular automata

Example request:

```json
{
  "engine_id": "agent_based",
  "algorithm_id": "schelling",
  "parameters": {
    "size": 40,
    "density": 0.9,
    "threshold": 0.5,
    "steps": 50
  },
  "seed": 7
}
```

## Validation benchmark

Seeded Schelling runs are reproducible and segregation increases from the random initial state; Moran fixation probability matches (1-1/r)/(1-1/r^N); Game-of-Life blinker/block/glider periods; rule 90 Sierpinski counts.

`tests/engines/test_agent_based.py` (6 tests): Schelling reproducibility and segregation increase (numpy sync/async and Mesa backends); Moran fixation vs (1 - 1/r)/(1 - 1/r^N), neutral 1/N and isothermal cycle graph; Life patterns (blinker/toad period 2, block period 1, glider spaceship period 4) and rule-90 population 2^popcount(t); Vicsek order-disorder sweep, DeGroot consensus vs left-eigenvector prediction, Deffuant clusters, voter consensus, Nowak-May cooperation levels, predator-prey run; batch runner; invalid input.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 8 (table above).

Planned (not implemented):

- Mesa backends for the remaining models
- GPU/vectorised large-scale ABMs
- pattern-oriented calibration (ABC)
