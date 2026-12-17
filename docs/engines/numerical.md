# Engine 02 — Numerical Engine (`numerical`)

**Status: PARTIAL.** All nine algorithms below are implemented and tested. Finite elements cover 2-D steady
diffusion-reaction on rectangles only; finite volumes and DAE solving are not implemented.

## Problem solved
Numerical approximation and equation solving: initial and boundary value problems, 1-D parabolic PDEs, 2-D elliptic PDEs by finite elements,
quadrature, root finding, numerical differentiation, sparse/iterative linear systems and empirical
convergence-order studies.

## Algorithms
| id | backend | notes |
|---|---|---|
| `ode_solve` | `scipy.integrate.solve_ivp` (RK45, RK23, DOP853, Radau, BDF, LSODA) | Equations given as safe expressions, `{state: rhs}`. Explicit methods assume non-stiff dynamics. `global_error_check: true` re-solves with 100x tighter tolerances and reports the difference as a global error estimate (warning check if it exceeds 100x the requested tolerance). |
| `quad` | `scipy.integrate.quad` (QUADPACK) | Returns the QUADPACK error estimate. |
| `root_find` | `scipy.optimize.brentq` / `scipy.optimize.root` (hybr) | Bracketing for scalar roots, hybrid Powell for systems. |
| `differentiate` | central differences | |
| `linear_solve` | `scipy.sparse.linalg` (direct, CG, GMRES, BiCGSTAB, LSQR) | Reports the residual norm. |
| `heat_equation_1d` | finite differences + `scipy.sparse` | Crank–Nicolson or implicit Euler. Error against the analytic solution when it is supplied. |
| `bvp_solve` | `scipy.integrate.solve_bvp` | |
| `finite_element` | scikit-fem (optional extra `numerical`) | −∇·(k∇u) + c·u = f on a rectangle, u = g on the boundary; Lagrange P1/P2 triangles; L² and H¹-seminorm errors and observed orders against an exact solution. Rejects k ≤ 0 or c < 0 at mesh nodes. |
| `convergence_study` | fixed-step Euler/RK2/RK4 + Richardson | Observed order of accuracy. Assumes a smooth solution. |

## Inputs
Expressions use the safe expression parser (no Python `eval`). Algorithms that take model parameters read
them from an input named `parameters`. Over the API/SDK that input goes inside the request-level parameters:
`parameters={"parameters": {"k": 0.7}}`.

## Validation benchmark
Harmonic oscillator x″ = −ω²x against x(t) = cos ωt. 1-D heat equation against exp(−π²at)·sin πx.
The convergence study recovers order ≈ 4 for RK4. Finite elements: a variable-coefficient manufactured
solution (k = 1 + x², c = 1, u = sin πx · sin πy · eˣ, source derived symbolically) gives observed L² / H¹-seminorm
orders 2 / 1 for P1 and 3 / 2 for P2 (within 0.1), and a problem with f = 0 respects the maximum principle. See `tests/engines/test_numerical.py`.

**External:** `ode_solve` is scored against the reference solutions of six stiff problems from the Test Set for
IVP Solvers (HIRES, ROBER, OREGO, VDPOL, E5, POLLU) with Radau, BDF and LSODA at three tolerances. Radau stays within
the requested tolerance on every problem but E5; BDF and LSODA can miss it by up to a few hundred times; at
rtol = atol = 1e-6 BDF and LSODA return a badly wrong ROBER solution while reporting success (caught by
`global_error_check`). Results are in `docs/EXTERNAL_VALIDATION.md`; the test files are fetched, not committed.

## Known limitations
- Finite elements: rectangles only, Dirichlet data on the whole boundary, steady problems, 2-D. No Neumann/Robin
  data, general meshes, time dependence, 3-D or adaptivity. Finite volumes need a FiPy adapter (not bundled).
- No DAE solver. Stiff ODEs are supported through Radau/BDF/LSODA. None of them solves the E5 problem (components of
  order 1e-22 at t = 1e13) to even one correct digit. On a finite-time blow-up, scipy's LSODA can run without
  terminating. Under process isolation (the API, CLI server and MCP server) the job timeout kills it; in-process
  (thread isolation: SDK, notebooks, tests) it cannot be stopped, so prefer Radau or BDF there.
- Otherwise PDE support is 1-D finite differences. No distributed (PETSc) solvers.

## Planned
Finite elements on general meshes with Neumann/Robin data and time dependence, `finite_volume` (FiPy adapter), DAE solver, PETSc distributed solvers.
