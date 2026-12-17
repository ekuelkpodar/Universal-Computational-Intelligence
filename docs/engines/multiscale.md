# Engine 32 — Multiscale Engine (`multiscale`)

## Problem solved
Moves information between scales explicitly and verifiably: micro→meso→macro aggregation with unit
checks, particle→field coarse-graining, multiresolution signal analysis, network renormalisation,
random-walk→diffusion mapping, a heterogeneous multiscale method, unit-checked model coupling and
scale-dependent parameter estimation. Cross-scale operations require declared assumptions; conservation
is verified numerically, not assumed.

## Scientific & mathematical foundations
- **Dimensional analysis**: units mapped to exponents over (M, L, T, K, A, N, J) with SI scale factors;
  homogeneity propagated through sympy expressions (sums must agree, function arguments dimensionless).
- **Aggregation**: extensive quantities sum; intensive quantities use declared weights (weighted means);
  conservation checks compare totals across levels.
- **Coarse-graining**: nearest-grid-point and cloud-in-cell deposition (mass-conserving, CIC preserves the
  first moment), Gaussian KDE density.
- **Wavelet MRA** (PyWavelets): `x = A_J + Σ D_j`; energy by band, Parseval check for orthogonal wavelets.
- **Scale aggregation**: block means/sums; aggregated-variance Hurst estimate `Var(X^(m)) ∝ m^{2H−2}`.
- **Network coarse-graining**: Louvain communities → quotient (super-node) graph, total weight conserved.
- **Random walk → diffusion**: `MSD = 2 d D t` with `D = σ²/(2Δt)`; walker density vs heat kernel.
- **Heterogeneous multiscale method**: stochastic birth–death agents (tau-leaping) estimate the macro
  drift used by a macro ODE stepper (Heun), compared with the logistic ODE.
- **Model coupling**: dependency graph of algebraic interface relations solved in topological order or
  by fixed-point iteration, with unit compatibility enforced at each interface.

## Algorithms
| id | backend | status |
|---|---|---|
| `unit_check` | built-in unit registry + sympy dimension propagation | implemented |
| `hierarchical_aggregation` | numpy | implemented |
| `coarse_grain_particles` | numpy (NGP / cloud-in-cell / Gaussian KDE) | implemented |
| `wavelet_mra` | PyWavelets (wavedec/waverec) | implemented (requires pywt) |
| `scale_aggregation` | numpy block aggregation + log–log OLS | implemented |
| `network_coarse_grain` | networkx Louvain + quotient graph | implemented |
| `random_walk_diffusion` | numpy random walkers + MSD OLS + heat-kernel comparison | implemented |
| `heterogeneous_multiscale` | numpy tau-leaping agents + HMM macro stepping + scipy ODE | implemented |
| `model_coupling` | networkx dependency graph + unit registry + safe expressions | implemented |
| `scale_dependent_parameters` | numpy | implemented |
| `multiresolution_communities` | networkx Louvain + scikit-learn NMI | implemented (requires sklearn) |

## Package integrations
numpy, scipy, sympy, PyWavelets, networkx, scikit-learn. Planned/optional: OpenMM, ASE, MDAnalysis,
dolfinx, pint.

## Inputs
Entities with quantities and level maps plus aggregation rules `{quantity, unit, kind: extensive|intensive,
weight?}` and mandatory `assumptions`; particle positions/masses with bounds and bins; signals; graphs;
coupled models `{name, inputs, outputs, relations, units}`; unit expressions such as `kg*m/s^2`.

## Output interpretation
Aggregated tables per level with conservation checks, density fields and relative mass error, wavelet
band energies, Hurst estimates, super-node graphs, diffusion coefficient with z-score against theory,
micro vs macro trajectories, coupled-model solutions with unit checks, and scale-dependence fits.

## Assumptions
Scale separation where coupling is used; declared aggregation semantics are physically meaningful (the
engine verifies arithmetic, not physics); stationarity for Hurst estimates.

## Computational complexity
Deposition O(particles); wavelet O(n); Louvain ~O(m log n); random walks O(walkers × steps).

## Known limitations
No MD/DFT/FEM backends; HMM example is a toy birth–death model; small built-in unit table (no affine
units like °C); coupling is steady-state only (no dynamic co-simulation).

## Example use cases
- Aggregate cell-level masses and temperatures to tissue and organ levels with explicit assumptions.
- Check the dimensional consistency of a model before coupling it to another.

```json
{"engine_id": "multiscale", "algorithm_id": "unit_check",
 "inputs": {"expressions": [{"expression": "m*a + k*x",
                             "variables": {"m": "kg", "a": "m/s^2", "k": "N/m", "x": "m"}}]}}
```

## Validation benchmark
NGP/CIC deposition conserves total mass to 1e-13; wavelet energy satisfies Parseval to 1e-12; network
renormalisation conserves total edge weight; the random-walk diffusion coefficient matches σ²/(2Δt)
within statistical tolerance; aggregated-variance Hurst ≈ 0.5 for white noise.

## Implementation status
**Partial.** 11 algorithms implemented and tested (9 tests). Planned: OpenMM/ASE adapters, MDAnalysis
coarse-graining, dolfinx continuum solvers, dynamic co-simulation, pint units, equation-free projective
integration.
