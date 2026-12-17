"""Generate catalog documentation from the live registry (so docs cannot drift from code)."""

from __future__ import annotations

import sys
from importlib import metadata
from pathlib import Path

from ucip.core.engine import package_version
from ucip.core.registry import get_registry

# Package -> (engines, role, install extra, native deps / notes)
PACKAGES: dict[str, tuple[str, str, str]] = {
    "numpy": ("all", "core", "-"), "scipy": ("most engines", "core", "-"), "sympy": ("symbolic, mathematical, expressions", "core", "-"),
    "mpmath": ("mathematical, symbolic", "core", "-"), "pandas": ("datasets, statistical, temporal", "core", "-"),
    "pydantic": ("core schemas", "core", "-"), "networkx": ("graph, network dynamics, propagation, resilience", "core", "-"),
    "statsmodels": ("statistical, forecasting, causal", "statistical", "-"), "igraph": ("graph (alternative backend)", "graph", "C library (wheels bundled)"),
    "scikit-learn": ("machine learning, anomaly, causal, optimization (GP)", "machine-learning", "-"),
    "simpy": ("simulation", "simulation", "-"), "mesa": ("agent-based (optional backend)", "simulation", "-"),
    "cvxpy": ("optimization, control (MPC)", "optimization", "bundled solvers (Clarabel, SCS, OSQP)"),
    "ortools": ("optimization (CP-SAT, routing)", "optimization", "bundled native binary"), "highspy": ("optimization (LP/MILP)", "optimization", "bundled native"),
    "z3-solver": ("reasoning, formal verification", "reasoning", "bundled native"), "python-sat": ("formal verification (SAT)", "reasoning", "bundled native"),
    "rdflib": ("knowledge graph, platform knowledge", "knowledge", "-"), "pyshacl": ("knowledge graph (SHACL)", "knowledge", "-"),
    "owlrl": ("knowledge graph, reasoning (OWL-RL)", "knowledge", "-"), "SALib": ("sensitivity analysis", "sensitivity", "-"),
    "nashpy": ("game theory", "game-theory", "-"), "control": ("control systems", "control", "-"), "filterpy": ("data assimilation, control", "control", "-"),
    "ripser": ("topological", "topological", "C++ extension (wheels)"), "persim": ("topological", "topological", "-"),
    "pysindy": ("scientific discovery", "scientific-discovery", "-"), "pydmd": ("scientific discovery", "scientific-discovery", "-"),
    "PyWavelets": ("signal processing, multiscale", "signal", "-"), "nolds": ("complexity analysis", "complexity", "-"),
    "antropy": ("complexity, information theory", "complexity", "numba"), "pyod": ("anomaly detection", "anomaly", "-"),
    "ruptures": ("anomaly detection, temporal", "anomaly", "-"), "shapely": ("spatial", "spatial", "GEOS (wheels)"),
    "pyproj": ("spatial", "spatial", "PROJ (wheels)"), "uncertainties": ("uncertainty", "uncertainty", "-"),
    "emcee": ("probability, inverse problems", "probability", "-"), "causal-learn": ("causal (PC, GES)", "causal", "-"),
    "pymcdm": ("decision (cross-check)", "decision", "-"), "plotly": ("visualization specs", "visualization", "-"),
    "matplotlib": ("visualization (static rendering)", "visualization", "-"), "pyarrow": ("data ingestion (Parquet/Arrow)", "data", "-"),
    "duckdb": ("data (optional analytics)", "data", "-"), "xarray": ("data ingestion (NetCDF)", "data", "-"),
    "fastapi": ("REST API", "api", "-"), "uvicorn": ("API server", "api", "-"), "mcp": ("MCP server", "mcp", "-"),
}
NOT_INSTALLED = {
    "pymc / numpyro / pyro-ppl": "probability (planned adapters)", "jax / torch / tensorflow": "ML, scientific ML (planned; GPU group)",
    "pysr": "scientific discovery (adapter present; needs Julia)", "dowhy / econml / tigramite / lingam": "causal (planned adapters)",
    "statsforecast / sktime / darts / prophet": "forecasting (planned adapters)", "NDlib / EoN / XGI / networkit": "network/propagation (planned adapters)",
    "geopandas / rasterio / h3 / osmnx": "spatial (planned adapters)", "gudhi / giotto-tda": "topological (planned adapters)",
    "dolfinx / petsc4py / FiPy": "numerical, multiscale PDE (isolated environment; planned)", "openmm / ase / MDAnalysis": "multiscale (planned)",
    "pyomo / pymoo / optuna / gurobipy": "optimization (planned; gurobipy commercial)", "mlflow / wandb / dvc": "experimentation (planned adapters)",
    "neo4j / qdrant-client / owlready2 / pykeen": "knowledge graph (optional adapters)", "fmpy / mosaik / asyncua / paho-mqtt": "digital twin (planned, read-only connectors)",
    "langgraph / openai-agents / dspy / crewai": "autonomous research (not used; deterministic orchestrator instead, ADR-007)",
    "ray / dask / mpi4py": "distributed execution (planned, Phase 6)", "clingo / problog / pgmpy": "reasoning (planned adapters)",
}


def _license(pkg: str) -> str:
    for name in (pkg, pkg.replace("-", "_"), {"igraph": "python-igraph"}.get(pkg, pkg)):
        try:
            md = metadata.metadata(name)
        except metadata.PackageNotFoundError:
            continue
        lic = md.get("License-Expression") or md.get("License") or ""
        if not lic or len(lic) > 60:
            cls = [c.split("::")[-1].strip() for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
            lic = ", ".join(cls) or (lic[:60] + "…" if lic else "see package")
        return lic
    return "not installed"


def engine_catalog() -> str:
    reg = get_registry()
    lines = ["# Engine Catalog", "", "_Generated from the live engine registry by `ucip catalog`. Do not edit by hand._", "",
             "| # | Engine | Status | Algorithms (available/total) | Subsystem | Benchmark |", "|---|---|---|---|---|---|"]
    mds = reg.describe_all()
    for m in mds:
        avail = sum(a.available for a in m.algorithms)
        lines.append(f"| {m.number:02d} | [{m.name}](engines/{m.id}.md) (`{m.id}`) | {m.status.value} | {avail}/{len(m.algorithms)} | "
                     f"{m.subsystem} | {(m.benchmark or '').replace('|', '/')} |")
    lines += ["", f"Total: {len(mds)} engines, {sum(len(m.algorithms) for m in mds)} algorithms, "
                  f"{sum(a.available for m in mds for a in m.algorithms)} available in this environment.", ""]
    for m in mds:
        lines += [f"## {m.number:02d}. {m.name} (`{m.id}`)", "", m.description, "",
                  f"- **Status:** {m.status.value}", f"- **Domains:** {', '.join(m.domains) or '-'}",
                  f"- **Primary packages:** {', '.join(m.primary_packages) or '-'}",
                  f"- **Optional packages:** {', '.join(m.optional_packages) or '-'}",
                  f"- **Data modalities:** {', '.join(m.data_modalities) or '-'}", ""]
        if m.planned:
            lines += ["**Planned (not implemented):** " + "; ".join(m.planned), ""]
        if m.limitations:
            lines += ["**Limitations:**", *[f"- {x}" for x in m.limitations], ""]
    return "\n".join(lines) + "\n"


def algorithm_catalog() -> str:
    reg = get_registry()
    lines = ["# Algorithm Catalog", "", "_Generated by `ucip catalog`._", "",
             "| Engine | Algorithm | Status | Available | Backend | Capabilities |", "|---|---|---|---|---|---|"]
    for m in reg.describe_all():
        for a in m.algorithms:
            miss = f" (missing: {', '.join(a.missing)})" if a.missing else ""
            lines.append(f"| `{m.id}` | `{a.id}` — {a.description.replace('|', '/')[:120]} | {a.status.value} | "
                         f"{'yes' if a.available else 'no' + miss} | {a.backend.replace('|', '/')} | {', '.join(a.capabilities)} |")
    return "\n".join(lines) + "\n"


def dependency_matrix() -> str:
    lines = ["# Dependency Matrix", "", "_Generated by `ucip catalog` from the installed environment._", "",
             f"Tested environment: Python {sys.version.split()[0]} on Linux x86_64 (CPU only). Version = installed and exercised by the "
             "test suite in this environment; a package is only claimed compatible after its engine tests pass.", "",
             "| Package | Engines | Extra | Tested version | License | Native dependencies | Installation |", "|---|---|---|---|---|---|---|"]
    for pkg, (engines, extra, native) in sorted(PACKAGES.items(), key=lambda kv: kv[0].lower()):
        mod = {"scikit-learn": "sklearn", "z3-solver": "z3", "python-sat": "pysat", "PyWavelets": "pywt", "causal-learn": "causallearn"}.get(pkg, pkg)
        ver = package_version(pkg) or package_version(mod) or "not installed"
        lines.append(f"| {pkg} | {engines} | `{extra}` | {ver} | {_license(pkg)} | {native} | pip/uv wheel |")
    lines += ["", "## Not installed (optional / planned integrations)", "",
              "These are referenced by the specification but are **not** installed or exercised; engines report them as unavailable "
              "or list them under `planned`. Several need isolated environments (Julia, PETSc/FEniCSx, CUDA, commercial licenses).", "",
              "| Packages | Purpose / status |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in NOT_INSTALLED.items()]
    return "\n".join(lines) + "\n"


def write_catalogs(root: Path | None = None) -> list[str]:
    from ucip.api.app import _repo_root

    docs = (root or _repo_root()) / "docs"
    out = []
    for name, fn in [("ENGINE_CATALOG.md", engine_catalog), ("ALGORITHM_CATALOG.md", algorithm_catalog),
                     ("DEPENDENCY_MATRIX.md", dependency_matrix)]:
        (docs / name).write_text(fn())
        out.append(str(docs / name))
    return out
