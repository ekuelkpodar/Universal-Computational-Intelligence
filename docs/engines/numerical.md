# Engine 02 — Numerical Engine (`numerical`)

**Status: PARTIAL.** All eight algorithms below are implemented and tested. Finite element/volume methods
and DAE solving are not implemented.

## Problem solved
Numerical approximation and equation solving: initial and boundary value problems, 1-D parabolic PDEs,
quadrature, root finding, numerical differentiation, sparse/iterative linear systems and empirical
convergence-order studies.

## Algorithms
| id | backend | notes |
|---|---|---|
| `ode_solve` | `scipy.integrate.solve_ivp` (RK45, RK23, DOP853, Radau, BDF, LSODA) | Equations given as safe expressions, `{state: rhs}`. Explicit methods assume non-stiff dynamics. |
| `quad` | `scipy.integrate.quad` (QUADPACK) | Returns the QUADPACK error estimate. |
| `root_find` | `scipy.optimize.brentq` / `scipy.optimize.root` (hybr) | Bracketing for scalar roots, hybrid Powell for systems. |
| `differentiate` | central differences | |
| `linear_solve` | `scipy.sparse.linalg` (direct, CG, GMRES, BiCGSTAB, LSQR) | Reports the residual norm. |
| `heat_equation_1d` | finite differences + `scipy.sparse` | Crank–Nicolson or implicit Euler. Error against the analytic solution when it is supplied. |
| `bvp_solve` | `scipy.integrate.solve_bvp` | |
| `convergence_study` | fixed-step Euler/RK2/RK4 + Richardson | Observed order of accuracy. Assumes a smooth solution. |

## Inputs
Expressions use the safe expression parser (no Python `eval`). Algorithms that take model parameters read
them from an input named `parameters`. Over the API/SDK that input goes inside the request-level parameters:
`parameters={"parameters": {"k": 0.7}}`.

## Validation benchmark
Harmonic oscillator x″ = −ω²x against x(t) = cos ωt. 1-D heat equation against exp(−π²at)·sin πx.
The convergence study recovers order ≈ 4 for RK4. See `tests/engines/test_numerical.py`.

## Known limitations
- Finite element and finite volume methods need optional dolfinx/FiPy adapters, which are not bundled (planned).
- No DAE solver. Stiff ODEs are supported through Radau/BDF/LSODA.
- PDE support is 1-D finite differences. No distributed (PETSc) solvers.

## Planned
`finite_element` (dolfinx adapter), `finite_volume` (FiPy adapter), DAE solver, PETSc distributed solvers.
