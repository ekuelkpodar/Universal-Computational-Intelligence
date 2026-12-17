# Engine 10 — System Dynamics Engine (`system_dynamics`)

Stock-and-flow modelling: declarative stocks/flows/auxiliaries with safe expressions, first/third-order material delays, Euler (Vensim-style), RK4 and adaptive RK45 simulation, causal-loop extraction with reinforcing/balancing polarity, loop dominance over time, scenario/policy comparison, templates, and XMILE and Vensim .mdl import.

## Problem solved

Stock-and-flow modelling: build models from stocks, flows, auxiliaries and material delays; simulate them; extract causal loops and their polarity; measure which loops dominate when; compare scenarios; start from templates; and import XMILE and Vensim models.

## Scientific & mathematical foundations

- **Stocks and flows**: dS/dt = Σ inflows − Σ outflows, auxiliaries resolved by topological substitution (algebraic loops rejected).
- **Material delays**: first- and third-order exponential delays (Erlang-distributed transit time with mean T) implemented as hidden stock chains.
- **Built-ins**: TIME, STEP, RAMP, PULSE translated to safe symbolic expressions (Heaviside with H(0) = 1).
- **Loop analysis**: feedback loops as cycles of the variable dependency graph; polarity from the sign of the product of partial derivatives at the initial state (reinforcing R / balancing B).
- **Loop dominance**: link scores computed from the simulation between consecutive steps. Information link x→z:
  |Δz_x / Δz| · sign(Δz_x / Δx), where Δz_x is the change in z when only x takes its new value. Flow→stock:
  ±|Δflow / Δ(net flow of the stock)| (+ inflow, − outflow). Loop score = product of link scores; relative loop
  score = loop score / Σ |loop scores|. The idea follows the Loops that Matter method (Schoenberg, Davidsen &
  Eberlein 2020, System Dynamics Review); the flow-to-stock convention is this engine's and values are not
  guaranteed to match other implementations.
- **Templates**: logistic growth, Bass diffusion, SIR, inventory with delay, Solow growth — with analytic checks where available.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `simulate` | sympy compilation + Euler/RK4 \| scipy RK45 | — | implemented |
| `causal_loop_analysis` | sympy partial derivatives + networkx.simple_cycles | — | implemented |
| `scenario_comparison` | sympy + Euler/RK4/RK45 | — | implemented |
| `template` | sympy + Euler/RK4/RK45 | — | implemented |
| `loop_dominance` | simulation + finite-difference link scores + networkx.simple_cycles | — | implemented |
| `import_xmile` | defusedxml (DTDs forbidden) + safe expression translation | — | implemented |
| `import_vensim` | native .mdl reader + safe expression translation (no generated code) | — | implemented |

Algorithm summaries:

- `simulate` — Compile a stock-flow model to an ODE and simulate it (Euler like Vensim, RK4, or adaptive RK45).
- `causal_loop_analysis` — Extract the causal-loop diagram, enumerate feedback loops and classify them as reinforcing or balancing.
- `scenario_comparison` — Run a model under several parameter/initial-condition scenarios and compare key outputs against the first scenario.
- `template` — Instantiate and simulate a template model (logistic, Bass, SIR, inventory with supply-line delay, Solow economy).
- `loop_dominance` — Which feedback loops drive behaviour when: link scores from the simulation, loop scores as their products, and relative loop scores normalised across loops at each step.
- `import_vensim` — Import a Vensim .mdl model (a documented subset) into the stock-flow schema and optionally simulate it.
- `import_xmile` — Import basic XMILE (stocks, flows, auxiliaries/constants, sim_specs) into the stock-flow schema and optionally simulate.

## Package integrations

SymPy (safe parsing, symbolic substitution and derivatives), SciPy (RK45), NumPy (Euler and RK4). Vensim .mdl files are read natively: pysd is deliberately not used because it executes Python generated from the model text.

Primary packages: sympy, scipy, numpy, networkx. Optional / not installed (adapters planned unless stated): BPTK-Py.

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

## Conditionals and lookups

Model expressions (flows, auxiliaries, delay inputs and times, stock initial values) accept:

- `IF THEN ELSE(condition, a, b)` (Vensim spelling) or `if_then_else(condition, a, b)`. Conditions are comparisons
  joined by `and`/`or`/`not`. They compile to a SymPy `Piecewise`, so loop polarity still differentiates them.
- `MIN`, `MAX` and the other upper-case Vensim/XMILE spellings of the whitelisted functions.
- Lookups: declare `"lookups": {"effect": {"x": [...], "y": [...]}}` on the model and call `effect(x)`. A lookup is
  clamped piecewise-linear interpolation (2–1000 points, x strictly increasing).

All of this goes through the AST-whitelist parser (`ucip.core.expressions`); nothing is evaluated with `eval`.

## Known limitations

- Algebraic loops (simultaneous auxiliaries) are rejected rather than solved iteratively.
- XMILE import covers stocks, flows, auxiliaries/constants, STEP/RAMP/PULSE, `IF … THEN … ELSE` (nested, with AND/OR/NOT, `=` and `<>`) and continuous graphical functions (inline `<gf>` or standalone, used with `LOOKUP(name, x)`). Arrays, modules, extrapolating or discrete graphical functions and DELAY/SMOOTH built-ins are not translated and are rejected with an error.
- Vensim import covers INTEG stocks, constants, auxiliaries, lookups (standalone and WITH LOOKUP), IF THEN ELSE with :AND:/:OR:/:NOT:, DELAY1/DELAY3 (whole equation), STEP/RAMP/PULSE and the control section. Subscripts, macros, SMOOTH, data functions and other built-ins are rejected with an error naming the equation. Results have not been compared against Vensim itself; the tests check closed-form results.
- `loop_dominance` does not support material delays yet; dominance is undefined where a denominator change is exactly zero (equilibrium, the inflection point itself).
- `causal_loop_analysis` evaluates polarity at the initial state only; `loop_dominance` shows how influence shifts over a run.
- Graphical functions are clamped (flat outside the table); extrapolation is not offered. Arrays (subscripts) are not implemented.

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

`tests/engines/test_system_dynamics.py` (14 tests): loop dominance for logistic growth (births/deaths) switching from the reinforcing to the balancing loop at the analytic inflection time, with relative scores matching K/(K+2P); Vensim import of a model with growth, a conserved transfer, lookups, IF THEN ELSE and DELAY3 against closed-form Euler results, and rejection of subscripts, SMOOTH, unknown names, macros and models without stocks; conditionals (`IF THEN ELSE` integrated exactly under Euler) and lookups (piecewise-linear table integrated exactly under RK4); XMILE `IF/THEN/ELSE`, inline and standalone graphical functions against closed-form Riemann sums; logistic (rk4/rk45/euler) and Bass vs analytic solutions; third-order delay transit-time centroid; loop polarity for SIR, logistic and inventory models; scenarios and XMILE import; invalid input (unknown symbol, algebraic loop, DOCTYPE).

## Implementation status

Engine status: **partial**. Implemented algorithms: 7 (table above).

Status is **partial** because arrays, SMOOTH-family functions, macros and loop dominance with material delays are not implemented.

Planned (not implemented):

- Vensim SMOOTH/subscripts/macros
- loop dominance for models with material delays
- subscripted/array variables
