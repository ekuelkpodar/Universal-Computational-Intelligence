# Package ecosystem

UCIP builds on established, peer-reviewed open-source scientific libraries and reimplements an
algorithm only when no suitable maintained package exists. The per-package table, with the engines
that use each package, its optional-extra group, license and the installed version, is generated
from the live environment in [DEPENDENCY_MATRIX.md](DEPENDENCY_MATRIX.md) (`ucip catalog`).

## Selection criteria
1. Scientific correctness and a citable method (paper or reference documentation).
2. Active maintenance and broad use in its community.
3. A permissive license (BSD, MIT, Apache-2.0, MPL-2.0). Copyleft packages are only optional
   extras, never imported by the core (e.g. `igraph` is GPL-2.0+, so it is optional).
4. Pure Python or wheels available for Linux, macOS and Windows on Python 3.11–3.13.
5. No arbitrary code execution on untrusted data (formats that need pickle are refused).

## Layers

| Layer | Packages |
|---|---|
| Core numerics | numpy, scipy, sympy, mpmath, pandas, pydantic, networkx |
| Statistics and inference | statsmodels, scikit-learn, emcee, causal-learn, uncertainties |
| Graphs and networks | networkx (core), igraph (optional cross-check) |
| Simulation | simpy (discrete event), mesa (agent-based), scipy.integrate |
| Optimisation | scipy.optimize, cvxpy, OR-Tools (CP-SAT, routing), HiGHS (highspy) |
| Reasoning and verification | z3-solver, python-sat, rdflib, pyshacl, owlrl |
| Dynamics and discovery | pysindy, pydmd, control, filterpy |
| Signals and complexity | pywavelets, nolds, antropy, ruptures |
| Topology | ripser, persim |
| Anomaly detection | pyod, scikit-learn |
| Sensitivity and decisions | SALib, pymcdm, nashpy |
| Spatial | shapely, pyproj |
| Data | pyarrow, duckdb, xarray (netCDF), h5py (optional) |
| Interfaces | fastapi, uvicorn, sse-starlette, httpx, mcp |
| Web | React, Vite, Tailwind, TanStack Query, Plotly.js, Cytoscape.js, React Flow (@xyflow/react), KaTeX |

## Optional heavy backends (not bundled, adapters planned)

dolfinx and FiPy (FEM/FVM), PETSc, JAX/diffrax, PyTorch (deep learning, PyG), PyMC/NumPyro (full
Bayesian workflows), PySR (Julia-backed symbolic regression), Neo4j (property graph), Ray/Dask
(distributed). An algorithm that needs one of these declares it in `requires=[...]` and reports
`available: false` until it is installed.
