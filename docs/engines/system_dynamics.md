# Engine 10 — System Dynamics Engine (`system_dynamics`)

Stock-and-flow modelling: declarative stocks/flows/auxiliaries with safe expressions, first/third-order material delays, Euler (Vensim-style), RK4 and adaptive RK45 simulation, causal-loop extraction with reinforcing/balancing polarity, scenario/policy comparison, templates and XMILE import.

## Problem solved

Stock-and-flow modelling: build models from stocks, flows, auxiliaries and material delays; simulate them; extract causal loops and their polarity; compare scenarios; start from templates; and import XMILE models.

## Scientific & mathematical foundations

- **Stocks and flows**: dS/dt = Σ inflows − Σ outflows, auxiliaries resolved by topological substitution (algebraic loops rejected).
- **Material delays**: first- and third-order exponential delays (Erlang-distributed transit time with mean T) implemented as hidden stock chains.
- **Built-ins**: TIME, STEP, RAMP, PULSE translated to safe symbolic expressions (Heaviside with H(0) = 1).
- **Loop analysis**: feedback loops as cycles of the variable dependency graph; polarity from the sign of the product of partial derivatives at the initial state (reinforcing R / balancing B).
- **Templates**: logistic growth, Bass diffusion, SIR, inventory with delay, Solow growth — with analytic checks where available.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `simulate` | sympy compilation + Euler/RK4 \| scipy RK45 | — | implemented |
| `causal_loop_analysis` | sympy partial derivatives + networkx.simple_cycles | — | implemented |
| `scenario_comparison` | sympy + Euler/RK4/RK45 | — | implemented |
| `template` | sympy + Euler/RK4/RK45 | — | implemented |
| `import_xmile` | xml.etree (DTD/entities rejected) + safe expression translation | — | implemented |

Algorithm summaries:

- `simulate` — Compile a stock-flow model to an ODE and simulate it (Euler like Vensim, RK4, or adaptive RK45).
- `causal_loop_analysis` — Extract the causal-loop diagram, enumerate feedback loops and classify them as reinforcing or balancing.
- `scenario_comparison` — Run a model under several parameter/initial-condition scenarios and compare key outputs against the first scenario.
- `template` — Instantiate and simulate a template model (logistic, Bass, SIR, inventory with supply-line delay, Solow economy).
- `import_xmile` — Import basic XMILE (stocks, flows, auxiliaries/constants, sim_specs) into the stock-flow schema and optionally simulate.

## Package integrations

SymPy (safe parsing, symbolic substitution and derivatives), SciPy (RK45), NumPy (Euler and RK4). pysd (Vensim .mdl import) is planned (not installed).

Primary packages: sympy, scipy, numpy, networkx. Optional / not installed (adapters planned unless stated): pysd (Vensim .mdl / full XMILE), BPTK-Py.

## Inputs

`StockFlowModel` JSON (stocks, flows, auxiliaries, delays, parameters, time spec) or XMILE text; templates take parameter overrides.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint. All randomness is drawn from the request `seed`, so results are reproducible.

## Output interpretation

Trajectories of all stocks/flows/auxiliaries, loop lists with polarity and length, scenario overlays, analytic error metrics for templates, and causal loop diagrams.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Continuous-time deterministic dynamics
- Loop polarity is evaluated locally at the initial state
- Loop polarity is evaluated locally (at the initial state); polarity can change along a trajectory.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `simulate`: O(steps * size of RHS)
- `causal_loop_analysis`: O(#cycles * length) (bounded)
- `scenario_comparison`: O(scenarios * steps)
- `template`: O(steps)
- `import_xmile`: O(model size)

## Known limitations

- Algebraic loops (simultaneous auxiliaries) are rejected rather than solved iteratively.
- XMILE import covers stocks, flows, auxiliaries/constants and STEP/RAMP/PULSE; graphical functions, arrays, modules and DELAY/SMOOTH built-ins are not translated.
- Vensim .mdl files are not parsed (requires the optional pysd adapter, planned).
- Loop polarity from partial derivatives at one state can change elsewhere in state space (shifting loop dominance is not computed).
- Lookups/graphical functions, arrays (subscripts) and Vensim .mdl import are not implemented.

## Example use cases

- Explore inventory oscillations from supply-line delays
- Teach logistic and Bass diffusion
- Compare policy scenarios in an SIR stock-flow model
- Import a small XMILE model for analysis

Example request:

```json
{
  "engine_id": "system_dynamics",
  "algorithm_id": "template",
  "inputs": {
    "template": "logistic"
  },
  "parameters": {
    "method": "rk4",
    "parameter_overrides": {
      "r": 0.1,
      "K": 1000,
      "P0": 10
    }
  },
  "seed": 0
}
```

## Validation benchmark

Logistic growth template vs K/(1+((K-P0)/P0) e^{-rt}); third-order delay mean transit time; XMILE round-trip simulation.

`tests/engines/test_system_dynamics.py` (5 tests): logistic (rk4/rk45/euler) and Bass vs analytic solutions; third-order delay transit-time centroid; loop polarity for SIR, logistic and inventory models; scenarios and XMILE import; invalid input (unknown symbol, algebraic loop, DOCTYPE).

## Implementation status

Engine status: **partial**. Implemented algorithms: 5 (table above).

Status is **partial** because Vensim import, lookups, arrays and loop-dominance analysis are planned.

Planned (not implemented):

- Vensim .mdl import (pysd adapter)
- graphical (lookup) functions
- loop dominance analysis (LEEA/pathway participation)
- subscripted/array variables
