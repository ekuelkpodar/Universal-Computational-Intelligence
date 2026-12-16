# Engine 11 — Optimization Engine (`optimization`)

Mathematical optimization from declarative, safely parsed models: LP/MILP (HiGHS), constraint programming (OR-Tools CP-SAT), convex programs (cvxpy, DCP-checked), nonlinear and global optimization, combinatorial problems (TSP, knapsack, assignment, job-shop), multiobjective Pareto analysis (NSGA-II, scalarizations, hypervolume), Bayesian optimization, genetic algorithms, robust (box-uncertainty) LP, stochastic sample-average approximation and network flows.

## Problem solved

Finds the best decision subject to constraints: linear and mixed-integer programs, constraint satisfaction, convex and general nonlinear programs, global (multimodal) search, classic combinatorial problems (TSP, knapsack, job-shop scheduling, assignment, network flows), multi-objective trade-offs, robust and stochastic optimization, and expensive black-box optimization.

## Scientific & mathematical foundations

- **Linear / mixed-integer programming**: `min c^T x s.t. A_ub x <= b_ub, A_eq x = b_eq, l <= x <= u`, solved by HiGHS (dual simplex / interior point; branch-and-cut for integers). In matrix form the constraint matrices can be given dense or as sparse COO (`A_ub_coo`, `A_eq_coo`), with an optional `objective_constant`. LP duality gives shadow prices (duals) and reduced costs; the MILP gap bounds sub-optimality.
- **Constraint programming**: CP-SAT combines clause learning SAT search with propagation of global constraints (`all_different`, no-overlap intervals).
- **Convex programming**: disciplined convex programming (DCP) rules guarantee that a problem built from convex atoms is convex, so any local optimum is global (cvxpy + Clarabel/SCS/OSQP).
- **Nonlinear programming**: KKT conditions; SLSQP / trust-region methods with exact symbolic gradients (sympy); multi-start to reduce sensitivity to the starting point.
- **Global optimization**: differential evolution, dual annealing, basin-hopping — stochastic heuristics without optimality certificates.
- **Multi-objective**: Pareto dominance; NSGA-II (non-dominated sorting + crowding distance), weighted sums (convex fronts only) and epsilon-constraint; 2-D hypervolume indicator.
- **Bayesian optimization**: Gaussian-process surrogate (Matern 5/2) with expected improvement acquisition.
- **Robust LP**: box uncertainty `a_ij in [a_ij - d_ij, a_ij + d_ij]` gives the counterpart `A x + D|x| <= b` (linearized with auxiliary variables).
- **Stochastic programming**: sample-average approximation (SAA) of `E[f(x, xi)]`, evaluated out of sample.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `linear_program` | scipy.optimize.linprog / scipy.optimize.milp (HiGHS) | — | implemented |
| `constraint_programming` | ortools.sat CP-SAT | ortools | implemented |
| `convex_program` | cvxpy (Clarabel/SCS/OSQP/HiGHS) | cvxpy | implemented |
| `nonlinear_minimize` | scipy.optimize.minimize (SLSQP / trust-constr / L-BFGS-B / Nelder-Mead / COBYLA) | — | implemented |
| `global_optimize` | scipy.optimize.differential_evolution / dual_annealing / basinhopping | — | implemented |
| `tsp` | Held-Karp dynamic programming (exact, n<=13) / OR-Tools routing (guided local search) | — | implemented |
| `knapsack` | exact dynamic programming (integer weights) / scipy.optimize.milp | — | implemented |
| `multiobjective` | NSGA-II (numpy) / weighted-sum & epsilon-constraint (scipy SLSQP) | — | implemented |
| `bayesian_optimization` | sklearn GaussianProcessRegressor (Matern 5/2) + expected improvement | sklearn | implemented |
| `genetic_algorithm` | real-coded GA (numpy): tournament, SBX crossover, polynomial mutation, elitism | — | implemented |
| `robust_lp` | box-uncertainty robust counterpart solved with scipy linprog (HiGHS) | — | implemented |
| `stochastic_saa` | sample average approximation + scipy differential_evolution (seeded) | — | implemented |
| `job_shop_scheduling` | ortools.sat CP-SAT (interval variables, no-overlap) | ortools | implemented |
| `resource_allocation` | scipy.optimize.linear_sum_assignment (Jonker-Volgenant) | — | implemented |
| `network_flow` | networkx (preflow-push max flow, network simplex min-cost flow) | networkx | implemented |

## Package integrations

scipy (linprog/milp/minimize/global optimizers), OR-Tools (CP-SAT, routing), cvxpy, networkx (flows), scikit-learn (GP for Bayesian optimization), sympy (safe expressions and gradients). Optional/planned: Pyomo, pymoo, optuna, Gurobi.

Primary packages: scipy, ortools, cvxpy, networkx, scikit-learn, numpy. Optional / not required: pyomo, pymoo, optuna, gurobipy.

## Inputs

Expression-based models use safe infix expressions (`3*x + 5*y`, constraints like `3*x + 2*y <= 18`) parsed by `ucip.core.expressions` (never `eval`). Variables are declared as `{name, lower, upper, integer}`; LP variables default to lower bound 0. Matrix forms (`c`, `A_ub`, `b_ub`, `A_eq`, `b_eq`, `bounds`) are accepted for large LPs. Combinatorial algorithms take distance matrices, item lists, job/machine lists or graph edge lists.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint.

## Output interpretation

Every algorithm reports `status` (optimal / feasible / infeasible / unbounded / heuristic), objective value, solution, and constraint diagnostics (slacks, maximum violation). LPs add duals and reduced costs; MILPs add the optimality gap; heuristics are labeled as such. Multi-objective results return the Pareto front and hypervolume; robust/stochastic results report out-of-sample or Monte Carlo feasibility.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Objective and constraints are deterministic functions of the decision variables unless stated (stochastic/robust algorithms).
- Variables default to lower bound 0 in LP/MILP/CP models; nonlinear models default to unbounded.
- Local NLP solvers return local optima; global heuristics carry no optimality certificate.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `linear_program`: polynomial (LP); NP-hard (MILP)
- `constraint_programming`: NP-hard in general
- `convex_program`: polynomial (interior point)
- `nonlinear_minimize`: O(iterations * (n^2 + m n))
- `global_optimize`: O(max_iter * population)
- `tsp`: O(n^2 2^n) exact; heuristic otherwise
- `knapsack`: O(n * capacity) DP; MILP otherwise
- `multiobjective`: O(G * M * N^2) for NSGA-II
- `bayesian_optimization`: O(n_iter * n_eval^3)
- `genetic_algorithm`: O(generations * population * cost(f))
- `robust_lp`: LP of size (m, 2n)
- `stochastic_saa`: O(n_samples * evaluations)
- `job_shop_scheduling`: NP-hard
- `resource_allocation`: O(n^3)
- `network_flow`: O(V^2 sqrt(E)) max flow; network simplex for min-cost

## Known limitations

- Expression form is bounded by the safe-expression size limit (2000 characters per expression); large LPs should use the matrix form.
- Nonlinear local solvers return local optima; global methods are heuristic and give no optimality certificate.
- Convex modelling accepts a whitelist of DCP atoms (affine, square/power, sqrt, abs, exp, log, max/min, inv_pos); products of variables are rejected.
- TSP above 13 cities uses OR-Tools guided local search (heuristic, no optimality proof).
- Robust LP covers box (interval) uncertainty only.

## Example use cases

- Production planning LP with shadow prices
- Shift rostering with CP-SAT
- Portfolio QP with cvxpy
- Job-shop scheduling
- Robust capacity planning under interval coefficients
- Hyper-parameter tuning with Bayesian optimization

Example request:

```json
{
  "engine_id": "optimization",
  "algorithm_id": "linear_program",
  "inputs": {
    "variables": [{"name": "x"}, {"name": "y"}],
    "objective": "3*x + 5*y",
    "constraints": ["x <= 4", "2*y <= 12", "3*x + 2*y <= 18"]
  },
  "parameters": {"sense": "maximize"},
  "seed": 0
}
```

## Validation benchmark

LP max 3x+5y s.t. x<=4, 2y<=12, 3x+2y<=18 -> 36 at (2,6); OR-Tools 3x3 job-shop makespan 11; newsvendor SAA approaches the critical-fractile quantile; NSGA-II front of Schaffer N.1 on [0,2].

`tests/engines/test_optimization.py` (14 tests): textbook LP optimum 36 at (2, 6) with duals (0, 1.5, 1); MILP; infeasibility detection; non-linear objective rejected; CP-SAT; convex QP and non-DCP rejection; Rosenbrock / Rastrigin; exact vs heuristic TSP; knapsack 220; NSGA-II Schaffer N.1 hypervolume within 0.1 of 16 - 8/3; Bayesian optimization / GA; robust LP and newsvendor critical fractile (q ~ 66.7); 3x3 job-shop makespan 11; assignment cost 5; max-flow 15 / min-cost flow 14; unsafe expressions rejected.

**External:** `linear_program` is scored against the optimal values in netlib's `lp/data/readme` on 41 Netlib LP
problems (up to 1000 columns; data from the SuiteSparse LPnetlib group). 40 agree with at least one of the readme's
values (MINOS on VAX, CPLEX, MINOS on MIPS) to 10 or more digits; FINNIS agrees with the only value given (MINOS) to
6.2 digits, an open discrepancy. The MILP path is run on 55 small MIPLIB 2017 instances (at most 500 variables,
marked easy, proven optimum) with a 60 s limit: 27 of them are solved to proven optimality and all of those
match the published optimum; the rest stop at the limit, and in every run the incumbent and the proven bound
bracket the published optimum. `validation/miplib.py` reads the MPS files itself (no evaluation) and reproduces
MIPLIB's published size counts for all 55. Results in `docs/EXTERNAL_VALIDATION.md`; the files are fetched, not
committed.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 15 (table above).

Planned (not implemented):

- Pyomo modelling adapter
- pymoo algorithm suite adapter (NSGA-III, MOEA/D)
- optuna adapter
- Bertsimas-Sim budgeted and ellipsoidal uncertainty sets
- chance-constrained programming
- two-stage stochastic programs with recourse in extensive form
- vehicle routing with time windows
- Gurobi backend
