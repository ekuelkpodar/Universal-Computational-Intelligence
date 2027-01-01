"""Engine 32 — Multiscale Engine: explicit, assumption-carrying aggregation across scales with unit checks and
numerically verified conservation; particle→field coarse-graining, wavelet multiresolution analysis, time-series scale
aggregation, network renormalization, random-walk→diffusion mapping, a heterogeneous multiscale method (stochastic
logistic agents ↔ logistic ODE), unit-checked model coupling, scale-dependent parameter estimation and
multi-resolution community analysis.

The engine never couples models implicitly: every cross-scale operation requires declared assumptions, declared
units or declared aggregation rules in its inputs.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import networkx as nx
import numpy as np
import sympy as sp
from pydantic import Field
from scipy import integrate, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate
from ucip.engines._shared import as_array, downsample
from ucip.engines._shared.graphs import canonical_cycles

# ============================================================================= unit registry
BASE_DIMS = ("M", "L", "T", "K", "A", "N", "J")  # mass, length, time, temperature, current, amount, luminous intensity


def _d(**kw: float) -> tuple[float, ...]:
    return tuple(float(kw.get(b, 0)) for b in BASE_DIMS)


# unit -> (scale to SI, dimension exponents)
UNIT_REGISTRY: dict[str, tuple[float, tuple[float, ...]]] = {
    "dimensionless": (1.0, _d()), "count": (1.0, _d()), "rad": (1.0, _d()), "percent": (0.01, _d()),
    "m": (1.0, _d(L=1)), "km": (1e3, _d(L=1)), "cm": (1e-2, _d(L=1)), "mm": (1e-3, _d(L=1)), "um": (1e-6, _d(L=1)),
    "nm": (1e-9, _d(L=1)), "kg": (1.0, _d(M=1)), "g": (1e-3, _d(M=1)), "mg": (1e-6, _d(M=1)), "tonne": (1e3, _d(M=1)),
    "s": (1.0, _d(T=1)), "ms": (1e-3, _d(T=1)), "us": (1e-6, _d(T=1)), "minute": (60.0, _d(T=1)), "h": (3600.0, _d(T=1)),
    "day": (86400.0, _d(T=1)), "year": (31557600.0, _d(T=1)), "K": (1.0, _d(K=1)), "A": (1.0, _d(A=1)),
    "mol": (1.0, _d(N=1)), "cd": (1.0, _d(J=1)), "Hz": (1.0, _d(T=-1)), "N": (1.0, _d(M=1, L=1, T=-2)),
    "J": (1.0, _d(M=1, L=2, T=-2)), "kJ": (1e3, _d(M=1, L=2, T=-2)), "W": (1.0, _d(M=1, L=2, T=-3)),
    "kW": (1e3, _d(M=1, L=2, T=-3)), "Pa": (1.0, _d(M=1, L=-1, T=-2)), "kPa": (1e3, _d(M=1, L=-1, T=-2)),
    "bar": (1e5, _d(M=1, L=-1, T=-2)), "liter": (1e-3, _d(L=3)), "C": (1.0, _d(A=1, T=1)),
    "V": (1.0, _d(M=1, L=2, T=-3, A=-1)), "ohm": (1.0, _d(M=1, L=2, T=-3, A=-2)), "eV": (1.602176634e-19, _d(M=1, L=2, T=-2)),
}


def parse_unit(text: str) -> tuple[float, tuple[float, ...]]:
    """Parse a unit expression such as 'kg*m/s^2' or 'mol/liter' into (SI scale, dimension exponents)."""
    t = (text or "").strip()
    if t in ("", "1"):
        return 1.0, _d()
    e = parse_expression(t, allowed_symbols=list(UNIT_REGISTRY))
    scale = 1.0
    dims = np.zeros(len(BASE_DIMS))
    for fac in sp.Mul.make_args(e):
        base, ex = fac.as_base_exp()
        if fac.is_number:
            scale *= float(fac)
            continue
        if not isinstance(base, sp.Symbol) or not ex.is_number:
            raise InputValidationError(f"cannot interpret unit {text!r}")
        sc, dm = UNIT_REGISTRY[str(base)]
        scale *= sc ** float(ex)
        dims += float(ex) * np.asarray(dm)
    return scale, tuple(float(x) for x in dims)


def dim_str(dims: tuple[float, ...]) -> str:
    parts = [f"{b}^{x:g}" if x != 1 else b for b, x in zip(BASE_DIMS, dims, strict=True) if abs(x) > 1e-12]
    return "*".join(parts) or "dimensionless"


def _dims_of(expr: sp.Expr, var_dims: dict[str, np.ndarray], where: str) -> np.ndarray:
    """Propagate dimensions through a sympy expression; raise on inhomogeneous sums or dimensional function arguments."""
    zero = np.zeros(len(BASE_DIMS))
    if expr.is_number:
        return zero
    if isinstance(expr, sp.Symbol):
        if str(expr) not in var_dims:
            raise InputValidationError(f"{where}: no unit declared for '{expr}'")
        return var_dims[str(expr)]
    if isinstance(expr, sp.Add):
        ds = [_dims_of(a, var_dims, where) for a in expr.args]
        for d in ds[1:]:
            if not np.allclose(d, ds[0]):
                raise InputValidationError(f"{where}: dimensionally inhomogeneous sum: [{dim_str(tuple(ds[0]))}] + [{dim_str(tuple(d))}]")
        return ds[0]
    if isinstance(expr, sp.Mul):
        return sum((_dims_of(a, var_dims, where) for a in expr.args), zero)
    if isinstance(expr, sp.Pow):
        b, ex = expr.args
        db = _dims_of(b, var_dims, where)
        if not ex.is_number:
            if np.any(db != 0) or np.any(_dims_of(ex, var_dims, where) != 0):
                raise InputValidationError(f"{where}: symbolic exponent requires dimensionless base and exponent")
            return zero
        return db * float(ex)
    if isinstance(expr, (sp.Abs,)) or expr.func in (sp.Min, sp.Max, sp.sign):
        ds = [_dims_of(a, var_dims, where) for a in expr.args]
        if expr.func is sp.sign:
            return zero
        for d in ds[1:]:
            if not np.allclose(d, ds[0]):
                raise InputValidationError(f"{where}: min/max of incompatible dimensions")
        return ds[0]
    if isinstance(expr, sp.Function) or expr.is_Function:
        for a in expr.args:
            if np.any(np.abs(_dims_of(a, var_dims, where)) > 1e-12):
                raise InputValidationError(f"{where}: argument of {expr.func.__name__} must be dimensionless, got [{dim_str(tuple(_dims_of(a, var_dims, where)))}]")
        return zero
    raise InputValidationError(f"{where}: unsupported construct {type(expr).__name__}")


# ============================================================================= inputs
class UnitExpression(Spec):
    expression: str = Field(..., max_length=2000, description="equation 'lhs = rhs' or expression whose terms must be homogeneous")
    variables: dict[str, str] = Field(..., description="symbol -> unit string")


class UnitCheckInputs(Inputs):
    expressions: list[UnitExpression] = Field([], max_length=200)
    conversions: list[tuple[float, str, str]] = Field([], max_length=200, description="[value, from_unit, to_unit]")
    units: list[str] = Field([], max_length=500, description="unit strings to analyse")


class AggregationRule(Spec):
    quantity: str
    unit: str
    kind: Literal["extensive", "intensive"] = Field(..., description="extensive: summed; intensive: weighted mean")
    weight: str | None = Field(None, description="extensive quantity used as weight for intensive aggregation")


class HierarchyInputs(Inputs):
    entities: list[dict[str, Any]] = Field(..., min_length=1, max_length=200_000, description="micro entities: {'id':..,'<quantity>': value}")
    levels: list[dict[str, str]] = Field(..., min_length=1, max_length=10,
                                         description="successive mappings child id -> parent id (micro->meso, meso->macro, ...)")
    level_names: list[str] = Field(["micro", "meso", "macro"], max_length=11)
    rules: list[AggregationRule] = Field(..., min_length=1, max_length=100)
    assumptions: list[str] = Field(..., min_length=1, description="explicit coupling/aggregation assumptions (required)")
    rtol: float = Field(1e-12, gt=0, le=1e-3)


class ParticleInputs(Inputs):
    positions: list[list[float]] = Field(..., description="n x d particle positions, d in {1,2,3}")
    masses: list[float] | None = None
    bounds: list[tuple[float, float]] = Field(..., min_length=1, max_length=3)
    bins: list[int] = Field(..., min_length=1, max_length=3)
    method: Literal["ngp", "cic", "kde"] = "cic"
    bandwidth: float | None = Field(None, gt=0, description="KDE bandwidth (same units as positions)")


class WaveletInputs(Inputs):
    signal: list[float] = Field(..., min_length=8, max_length=2_000_000)
    wavelet: str = Field("db4", max_length=20)
    level: int | None = Field(None, ge=1, le=20)
    mode: Literal["periodization", "symmetric", "zero", "periodic"] = "periodization"
    dt: float = Field(1.0, gt=0)


class AggregationInputs(Inputs):
    series: list[float] = Field(..., min_length=16, max_length=5_000_000)
    scales: list[int] | None = Field(None, max_length=60)
    method: Literal["mean", "sum"] = "mean"
    min_blocks: int = Field(8, ge=2, le=1000)


class NetworkCGInputs(Inputs):
    edges: list[tuple[Any, Any] | tuple[Any, Any, float]] = Field(..., min_length=1, max_length=2_000_000)
    partition: dict[str, Any] | None = Field(None, description="node -> block label; default: Louvain")
    resolution: float = Field(1.0, gt=0)
    levels: int = Field(1, ge=1, le=10, description="repeat coarse-graining (renormalization flow)")


class RandomWalkInputs(Inputs):
    n_walkers: int = Field(5000, ge=10, le=200_000)
    n_steps: int = Field(400, ge=10, le=20_000)
    dt: float = Field(0.01, gt=0)
    step_std: float = Field(0.1, gt=0, description="std of each Cartesian displacement per step")
    dimensions: int = Field(1, ge=1, le=3)
    fit_from_fraction: float = Field(0.1, ge=0, lt=0.9, description="ignore the earliest fraction of times in the MSD fit")
    density_bins: int = Field(60, ge=10, le=1000)


class HMMInputs(Inputs):
    r: float = Field(1.0, gt=0, description="per-capita birth rate (micro) = logistic growth rate (macro)")
    K: int = Field(500, ge=10, le=100_000, description="carrying capacity (system size)")
    n0: int = Field(20, ge=1)
    t_final: float = Field(10.0, gt=0, le=1000)
    macro_dt: float = Field(0.25, gt=0)
    micro_burst: float = Field(0.05, gt=0, description="micro simulation time per macro step (HMM estimator)")
    micro_replicates: int = Field(200, ge=1, le=10_000)
    ensemble_size: int = Field(100, ge=1, le=10_000, description="independent full micro simulations for comparison")
    tau: float = Field(0.005, gt=0, description="tau-leaping step")
    assumptions: list[str] = Field(["Well-mixed population (mean field)", "Large system size K (law of large numbers)",
                                    "Scale separation: micro relaxation faster than macro step"], min_length=1)


class InterfaceVar(Spec):
    unit: str
    expression: str | None = Field(None, description="for outputs: safe expression of the model inputs/parameters")


class CoupledModel(Spec):
    name: str
    inputs: dict[str, str] = Field({}, description="input variable -> unit")
    outputs: dict[str, InterfaceVar]
    parameters: dict[str, float] = {}
    scale: str | None = None


class Coupling(Spec):
    source: str = Field(..., description="'model.output'")
    target: str = Field(..., description="'model.input'")


class CouplingInputs(Inputs):
    models: list[CoupledModel] = Field(..., min_length=1, max_length=50)
    couplings: list[Coupling] = Field(..., max_length=500)
    external_inputs: dict[str, float] = Field({}, description="'model.input' -> value (in the input's declared unit)")
    assumptions: list[str] = Field(..., min_length=1, description="explicit coupling assumptions (required)")
    execute: bool = True
    max_iterations: int = Field(100, ge=1, le=10_000)
    tol: float = Field(1e-10, gt=0)


class ScaleParamInputs(Inputs):
    series: list[float] = Field(..., min_length=64, max_length=5_000_000)
    dt: float = Field(1.0, gt=0)
    scales: list[int] | None = Field(None, max_length=40)
    min_blocks: int = Field(30, ge=5, le=10_000)


class MultiresCommunityInputs(Inputs):
    edges: list[tuple[Any, Any] | tuple[Any, Any, float]] = Field(..., min_length=1, max_length=500_000)
    resolutions: list[float] = Field([0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0], min_length=2, max_length=50)
    repeats: int = Field(5, ge=1, le=50, description="Louvain runs (different seeds) per resolution for stability")


def _graph(edges: list) -> nx.Graph:
    g = nx.Graph()
    for e in edges:
        if len(e) == 3:
            u, v, w = e
            w = float(w)
            if w < 0 or not math.isfinite(w):
                raise InputValidationError("edge weights must be finite and non-negative")
        elif len(e) == 2:
            (u, v), w = e, 1.0
        else:
            raise InputValidationError("edges must be [u, v] or [u, v, w]")
        if g.has_edge(u, v):
            g[u][v]["weight"] += w
        else:
            g.add_edge(u, v, weight=w)
    return g


def _total_weight(g: nx.Graph) -> float:
    return float(sum(d["weight"] for *_, d in g.edges(data=True)))


# ============================================================================= engine
def _fp_bound(steps: list[float], raw: list[float]) -> float:
    """A-posteriori fixed-point error estimate q/(1-q) * last scaled step, with q the ratio of the last two
    unscaled steps (inf while q is unknown or >= 1)."""
    if steps[-1] == 0.0:
        return 0.0
    if len(raw) < 2 or raw[-2] <= 0:
        return float("inf")
    q = raw[-1] / raw[-2]
    return steps[-1] * q / (1 - q) if q < 1 else float("inf")


class MultiscaleEngine(Engine):
    id = "multiscale"
    number = 32
    name = "Multiscale Engine"
    description = ("Cross-scale analysis with explicit assumptions: hierarchical micro→meso→macro aggregation with unit "
                   "checks and verified conservation, particle-to-field coarse-graining, wavelet multiresolution analysis "
                   "(Parseval check), time-series scale aggregation and variance scaling, network renormalization into "
                   "supernodes, random-walk→diffusion mapping, a heterogeneous multiscale method (stochastic logistic "
                   "agents ↔ logistic ODE), unit-validated model coupling, scale-dependent parameter estimation and "
                   "multi-resolution community analysis.")
    subsystem = "complex-systems"
    domains = ["physics", "materials", "biology", "ecology", "climate", "networks", "engineering"]
    primary_packages = ["numpy", "scipy", "pywavelets", "networkx", "sympy", "scikit-learn"]
    optional_packages = ["openmm", "ase", "MDAnalysis", "dolfinx", "pint"]
    data_modalities = ["particles", "fields", "time_series", "networks", "hierarchies", "units"]
    assumptions = ["Coupling across scales is valid only under the assumptions declared in each request.",
                   "Conservation checks verify the aggregation arithmetic, not the physical validity of the scale bridge."]
    limitations = [
        "No molecular dynamics, DFT or finite-element backends (OpenMM/ASE/MDAnalysis/dolfinx adapters are planned).",
        "The heterogeneous multiscale method is a toy (birth-death agents ↔ logistic ODE) demonstrating the HMM pattern.",
        "Unit registry is a small built-in table (no affine units such as °C; no pint integration).",
        "Model coupling executes algebraic (steady-state) interface relations only, by topological order or fixed-point "
        "iteration; dynamic co-simulation with time-stepping is not implemented.",
    ]
    planned = ["OpenMM / ASE molecular simulation adapters", "MDAnalysis trajectory coarse-graining", "dolfinx continuum "
               "solvers for macro scale", "dynamic co-simulation of coupled models (time-stepping, waveform relaxation)",
               "pint-based unit registry", "equation-free projective integration"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("Aggregations conserve a known invariant: total particle mass after CIC/NGP coarse-graining, total edge "
                 "weight after network renormalization, wavelet energy (Parseval) and hierarchical sums all to machine "
                 "precision; the random-walk diffusion coefficient estimated from the MSD is within tolerance of σ²/(2Δt) "
                 "and the walker density matches the heat kernel.")

    # ------------------------------------------------------------------ units
    @algorithm("unit_check", inputs=UnitCheckInputs, capabilities=["unit_checking", "dimensional_homogeneity", "unit_conversion"],
               backend="built-in unit registry + sympy dimension propagation")
    def unit_check(self, p: UnitCheckInputs, ctx) -> Out:
        """Check dimensional homogeneity of expressions, analyse units and convert values between compatible units."""
        results = []
        for i, ue in enumerate(p.expressions):
            bad = set(ue.variables) & {"E", "e", "I", "pi", "oo", "inf"}
            if bad:
                raise InputValidationError(f"variable names {sorted(bad)} are reserved constants; rename them")
            vd = {}
            try:
                for v, u in ue.variables.items():
                    vd[v] = np.asarray(parse_unit(u)[1])
                if ue.expression.count("=") == 1 and not any(op in ue.expression for op in ("==", "<=", ">=")):
                    lhs, rhs = ue.expression.split("=")
                    dl = _dims_of(parse_expression(lhs, list(vd)), vd, f"expression {i} lhs")
                    dr = _dims_of(parse_expression(rhs, list(vd)), vd, f"expression {i} rhs")
                    if not np.allclose(dl, dr):
                        raise InputValidationError(f"expression {i}: lhs [{dim_str(tuple(dl))}] != rhs [{dim_str(tuple(dr))}]")
                    dims = dl
                else:
                    dims = _dims_of(parse_expression(ue.expression, list(vd)), vd, f"expression {i}")
                results.append({"expression": ue.expression, "homogeneous": True, "dimensions": dim_str(tuple(dims))})
            except InputValidationError as exc:
                if "unknown symbol" in str(exc) or "not allowed" in str(exc) or "syntax" in str(exc):
                    raise
                results.append({"expression": ue.expression, "homogeneous": False, "error": str(exc)})
        conv = []
        for val, fu, tu in p.conversions:
            s1, d1 = parse_unit(fu)
            s2, d2 = parse_unit(tu)
            ok = np.allclose(d1, d2)
            conv.append({"value": val, "from": fu, "to": tu, "compatible": bool(ok),
                         "result": val * s1 / s2 if ok else None, "factor": s1 / s2 if ok else None,
                         "from_dimensions": dim_str(d1), "to_dimensions": dim_str(d2)})
        units = [{"unit": u, "si_scale": parse_unit(u)[0], "dimensions": dim_str(parse_unit(u)[1])} for u in p.units]
        out = Out({"expressions": results, "conversions": conv, "units": units,
                   "all_homogeneous": all(r["homogeneous"] for r in results),
                   "all_conversions_compatible": all(c["compatible"] for c in conv), "base_dimensions": list(BASE_DIMS)})
        out.check("dimensionally_homogeneous", out.outputs["all_homogeneous"], [r for r in results if not r["homogeneous"]])
        out.check("conversions_compatible", out.outputs["all_conversions_compatible"], None)
        return out

    # ------------------------------------------------------------------ hierarchical aggregation
    @algorithm("hierarchical_aggregation", inputs=HierarchyInputs, capabilities=["micro_to_macro_aggregation",
               "conservation_checking", "unit_checking", "hierarchical_modeling"], backend="numpy",
               assumptions=["Extensive quantities add; intensive quantities aggregate as weighted means with an extensive weight"])
    def hierarchical_aggregation(self, p: HierarchyInputs, ctx) -> Out:
        """Aggregate micro entities through declared level mappings; verify conservation of extensive totals at every level."""
        names = p.level_names
        if len(names) < len(p.levels) + 1:
            names = names + [f"level{i}" for i in range(len(names), len(p.levels) + 1)]
        rules = {r.quantity: r for r in p.rules}
        units = {}
        for r in p.rules:
            units[r.quantity] = parse_unit(r.unit)
            if r.kind == "intensive":
                if not r.weight or r.weight not in rules or rules[r.weight].kind != "extensive":
                    raise InputValidationError(f"intensive quantity {r.quantity} needs an extensive weight quantity declared in rules")
        ids = []
        vals = {q: [] for q in rules}
        for i, e in enumerate(p.entities):
            if "id" not in e:
                raise InputValidationError(f"entity {i} has no id")
            ids.append(str(e["id"]))
            for q in rules:
                if q not in e:
                    raise InputValidationError(f"entity {e['id']} lacks quantity {q}")
                v = float(e[q])
                if not math.isfinite(v):
                    raise InputValidationError(f"entity {e['id']}: non-finite {q}")
                vals[q].append(v)
        if len(set(ids)) != len(ids):
            raise InputValidationError("duplicate entity ids")
        cur_ids = ids
        cur = {q: np.asarray(v) for q, v in vals.items()}
        totals0 = {q: float(np.sum(cur[q])) for q, r in rules.items() if r.kind == "extensive"}
        wmeans0 = {q: float(np.sum(cur[q] * cur[r.weight]) / np.sum(cur[r.weight])) for q, r in rules.items() if r.kind == "intensive"}
        tables = [{"level": names[0], "n_units": len(cur_ids)}]
        checks = []
        out_levels = []
        for li, mapping in enumerate(p.levels):
            ctx.check_cancelled()
            missing = [c for c in cur_ids if c not in mapping]
            if missing:
                raise InputValidationError(f"level {names[li + 1]}: no parent for {missing[:5]}")
            parents = sorted({str(mapping[c]) for c in cur_ids})
            pidx = {pp: k for k, pp in enumerate(parents)}
            idx = np.array([pidx[str(mapping[c])] for c in cur_ids])
            nxt = {}
            for q, r in rules.items():
                if r.kind == "extensive":
                    nxt[q] = np.bincount(idx, weights=cur[q], minlength=len(parents))
            for q, r in rules.items():
                if r.kind == "intensive":
                    wsum = np.bincount(idx, weights=cur[r.weight], minlength=len(parents))
                    num = np.bincount(idx, weights=cur[q] * cur[r.weight], minlength=len(parents))
                    nxt[q] = np.divide(num, wsum, out=np.full(len(parents), np.nan), where=wsum != 0)
            for q, tot in totals0.items():
                s = float(np.sum(nxt[q]))
                err = abs(s - tot) / max(abs(tot), 1e-300)
                checks.append({"level": names[li + 1], "quantity": q, "type": "extensive_total", "relative_error": err,
                               "passed": err <= p.rtol * max(1, math.log2(len(cur_ids) + 1))})
            for q, wm in wmeans0.items():
                r = rules[q]
                w = nxt[r.weight]
                ok = w != 0
                m = float(np.sum(nxt[q][ok] * w[ok]) / np.sum(w[ok]))
                err = abs(m - wm) / max(abs(wm), 1e-300)
                checks.append({"level": names[li + 1], "quantity": q, "type": "weighted_mean", "relative_error": err,
                               "passed": err <= 1e3 * p.rtol})
            cur_ids, cur = parents, nxt
            out_levels.append({"level": names[li + 1], "units": [{"id": pid, **{q: float(cur[q][k]) for q in rules}}
                                                                 for k, pid in enumerate(parents[:5000])]})
            tables.append({"level": names[li + 1], "n_units": len(parents)})
        out = Out({"levels": out_levels, "summary": tables, "conservation_checks": checks,
                   "units": {q: {"unit": rules[q].unit, "dimensions": dim_str(units[q][1])} for q in rules},
                   "declared_assumptions": p.assumptions, "micro_totals": totals0, "micro_weighted_means": wmeans0})
        out.check("conservation", all(c["passed"] for c in checks), [c for c in checks if not c["passed"]])
        out.assumptions.extend(p.assumptions)
        return out

    # ------------------------------------------------------------------ particles -> field
    @algorithm("coarse_grain_particles", inputs=ParticleInputs, capabilities=["coarse_graining", "particle_to_field",
               "mass_conservation"], backend="numpy (NGP / cloud-in-cell / Gaussian KDE on a grid)",
               complexity="O(n_particles * 2^d + n_cells)",
               assumptions=["Particles outside the bounds are excluded and reported", "KDE mass is renormalized on the grid"])
    def coarse_grain_particles(self, p: ParticleInputs, ctx) -> Out:
        """Deposit particle masses onto a regular grid (density field) preserving total mass; verify conservation."""
        X = as_array(p.positions, "positions", 2)
        n, d = X.shape
        if d != len(p.bounds) or d != len(p.bins):
            raise InputValidationError("positions dimension must match bounds and bins")
        if np.prod(p.bins) > 2_000_000:
            raise InputValidationError("grid too large (> 2e6 cells)")
        m = np.ones(n) if p.masses is None else as_array(p.masses, "masses", 1)
        if m.size != n or np.any(m < 0):
            raise InputValidationError("masses must be non-negative, one per particle")
        lo = np.array([b[0] for b in p.bounds], float)
        hi = np.array([b[1] for b in p.bounds], float)
        if np.any(hi <= lo):
            raise InputValidationError("bounds must satisfy lo < hi")
        nb = np.array(p.bins)
        h = (hi - lo) / nb
        inside = np.all((X >= lo) & (X <= hi), axis=1)
        Xi, mi = X[inside], m[inside]
        grid = np.zeros(tuple(nb))
        if p.method == "ngp":
            idx = np.minimum(((Xi - lo) / h).astype(int), nb - 1)
            np.add.at(grid, tuple(idx.T), mi)
        elif p.method == "cic":
            u = (Xi - lo) / h - 0.5  # cell-centred coordinates
            i0 = np.floor(u).astype(int)
            f = u - i0
            for corner in range(2**d):
                offs = np.array([(corner >> k) & 1 for k in range(d)])
                w = np.prod(np.where(offs == 1, f, 1 - f), axis=1)
                ii = np.clip(i0 + offs, 0, nb - 1)  # mass beyond the outer cell centres is folded into the edge cells
                np.add.at(grid, tuple(ii.T), mi * w)
        else:
            bw = p.bandwidth or float(np.mean(h)) * 2
            centers = [lo[k] + h[k] * (np.arange(nb[k]) + 0.5) for k in range(d)]
            mesh = np.stack(np.meshgrid(*centers, indexing="ij"), -1).reshape(-1, d)
            if mesh.shape[0] * Xi.shape[0] > 5e7:
                raise InputValidationError("KDE too expensive for this grid/particle count; use cic")
            dens = np.zeros(mesh.shape[0])
            for s in range(0, Xi.shape[0], 2000):
                ctx.check_cancelled()
                diff = mesh[:, None, :] - Xi[None, s:s + 2000, :]
                dens += (np.exp(-0.5 * np.sum(diff**2, -1) / bw**2) * mi[None, s:s + 2000]).sum(1)
            raw = dens.reshape(tuple(nb))
            grid = raw * (mi.sum() / raw.sum()) if raw.sum() > 0 else raw
        cell_vol = float(np.prod(h))
        density = grid / cell_vol
        total_in, total_grid = float(mi.sum()), float(grid.sum())
        rel = abs(total_grid - total_in) / max(abs(total_in), 1e-300)
        centers = [lo[k] + h[k] * (np.arange(nb[k]) + 0.5) for k in range(d)]
        com_p = (mi @ Xi) / total_in if total_in > 0 else np.full(d, np.nan)
        com_g = np.array([np.sum(grid * np.expand_dims(centers[k], tuple(j for j in range(d) if j != k))) for k in range(d)]) / max(total_grid, 1e-300)
        out = Out({"method": p.method, "density": density if density.size <= 200_000 else None, "cell_mass": grid if grid.size <= 200_000 else None,
                   "cell_volume": cell_vol, "cell_centers": centers, "total_mass_particles": total_in, "total_mass_field": total_grid,
                   "relative_mass_error": rel, "particles_outside_bounds": int((~inside).sum()),
                   "center_of_mass_particles": com_p, "center_of_mass_field": com_g})
        out.check("mass_conserved", rel < 1e-12, rel)
        if (~inside).any():
            out.warnings.append(f"{int((~inside).sum())} particles outside the bounds were excluded")
        if d == 1:
            out.visualizations.append(viz.bar("Coarse-grained density", np.round(centers[0], 6), density, "density"))
        elif d == 2:
            out.visualizations.append(viz.heatmap("Coarse-grained density", density.T.tolist(), x=np.round(centers[0], 4), y=np.round(centers[1], 4),
                                                  colorscale="Viridis"))
        return out

    # ------------------------------------------------------------------ wavelets
    @algorithm("wavelet_mra", inputs=WaveletInputs, capabilities=["multiresolution_analysis", "wavelet_decomposition",
               "energy_conservation"], backend="PyWavelets (wavedec/waverec)", requires=["pywt"], complexity="O(n)",
               assumptions=["Parseval (energy) equality holds exactly for orthogonal wavelets with periodization"])
    def wavelet_mra(self, p: WaveletInputs, ctx) -> Out:
        """Discrete wavelet multiresolution analysis: per-scale energies, Parseval check, perfect reconstruction."""
        import pywt

        x = as_array(p.signal, "signal", 1)
        try:
            w = pywt.Wavelet(p.wavelet)
        except ValueError:
            raise InputValidationError(f"unknown discrete wavelet '{p.wavelet}'") from None
        max_lvl = pywt.dwt_max_level(x.size, w.dec_len)
        lvl = min(p.level or max_lvl, max_lvl) if max_lvl > 0 else 1
        coeffs = pywt.wavedec(x, w, mode=p.mode, level=lvl)
        rec = pywt.waverec(coeffs, w, mode=p.mode)[: x.size]
        e_sig = float(x @ x)
        energies = [float(c @ c) for c in coeffs]
        e_coef = float(sum(energies))
        rel = abs(e_coef - e_sig) / max(e_sig, 1e-300)
        parseval_applicable = bool(w.orthogonal and p.mode == "periodization")
        labels = [f"A{lvl}"] + [f"D{lvl - i}" for i in range(lvl)]
        scales = [p.dt * 2 ** lvl] + [p.dt * 2 ** (lvl - i) for i in range(lvl)]
        out = Out({"wavelet": p.wavelet, "orthogonal": bool(w.orthogonal), "levels": lvl, "mode": p.mode,
                   "bands": [{"band": lb, "scale": sc, "energy": en, "energy_fraction": en / max(e_coef, 1e-300), "n_coefficients": len(c)}
                             for lb, sc, en, c in zip(labels, scales, energies, coeffs, strict=True)],
                   "signal_energy": e_sig, "coefficient_energy": e_coef, "relative_energy_error": rel,
                   "parseval_applicable": parseval_applicable,
                   "reconstruction_max_error": float(np.max(np.abs(rec - x)))})
        out.check("perfect_reconstruction", out.outputs["reconstruction_max_error"] < 1e-8 * max(1.0, float(np.max(np.abs(x)))), None)
        if parseval_applicable:
            out.check("parseval_energy_conservation", rel < 1e-10, rel)
        else:
            out.warnings.append("Energy equality is exact only for orthogonal wavelets with mode='periodization'.")
        out.visualizations.append(viz.bar("Wavelet energy by band", labels, energies, "energy"))
        return out

    # ------------------------------------------------------------------ scale aggregation
    @algorithm("scale_aggregation", inputs=AggregationInputs, capabilities=["temporal_aggregation", "variance_scaling",
               "hurst_exponent"], backend="numpy block aggregation + OLS in log-log",
               assumptions=["Stationary increments; aggregated-variance method assumes Var(X^(m)) ∝ m^(2H-2)"])
    def scale_aggregation(self, p: AggregationInputs, ctx) -> Out:
        """Aggregate a series over non-overlapping blocks at multiple scales; variance-scaling exponent and Hurst estimate."""
        x = as_array(p.series, "series", 1)
        n = x.size
        scales = p.scales or sorted({int(s) for s in np.unique(np.round(np.logspace(0, np.log10(n / p.min_blocks), 15)))})
        rows = []
        for m in scales:
            nb = n // m
            if m < 1 or nb < p.min_blocks:
                continue
            blocks = x[: nb * m].reshape(nb, m)
            agg = blocks.mean(1) if p.method == "mean" else blocks.sum(1)
            cons_err = None
            if p.method == "sum":
                cons_err = abs(float(agg.sum()) - float(x[: nb * m].sum())) / max(abs(float(x[: nb * m].sum())), 1e-300)
            rows.append({"scale": m, "n_blocks": nb, "mean": float(agg.mean()), "variance": float(agg.var(ddof=1)),
                         "total_preserved_relative_error": cons_err})
        if len(rows) < 3:
            raise InputValidationError("need at least 3 valid scales (series too short or min_blocks too large)")
        ms = np.array([r["scale"] for r in rows], float)
        vs = np.array([r["variance"] for r in rows])
        ok = vs > 0
        res = stats.linregress(np.log(ms[ok]), np.log(vs[ok]))
        slope = float(res.slope)
        beta = -slope if p.method == "mean" else 2 - slope
        H = 1 - beta / 2
        tq = stats.t.ppf(0.975, max(1, ok.sum() - 2))
        out = Out({"method": p.method, "table": rows, "variance_slope": slope, "beta": beta, "hurst_aggregated_variance": H,
                   "hurst_ci95": [H - tq * res.stderr / 2, H + tq * res.stderr / 2], "r2": float(res.rvalue**2),
                   "interpretation": "H≈0.5: short memory; H>0.5: persistent/long-range dependence; H<0.5: anti-persistent."})
        if p.method == "sum":
            out.check("sum_preserved", all((r["total_preserved_relative_error"] or 0) < 1e-12 for r in rows), None)
        out.uncertainty.append(UncertaintyEstimate(quantity="hurst_exponent", estimate=H, lower=out.outputs["hurst_ci95"][0],
                                                   upper=out.outputs["hurst_ci95"][1], level=0.95, kind="confidence_interval",
                                                   source="epistemic", method="OLS on log variance vs log scale",
                                                   interpretation="Ignores correlation between scales; nominal coverage is optimistic."))
        out.visualizations.append(viz.line("Variance vs aggregation scale (log-log)", np.log10(ms), {"log10 variance": np.log10(np.maximum(vs, 1e-300))},
                                           "log10 m", "log10 Var", mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ network renormalization
    @algorithm("network_coarse_grain", deterministic=False, inputs=NetworkCGInputs, capabilities=["network_coarse_graining", "renormalization",
               "supernodes", "weight_conservation"], backend="networkx Louvain + quotient graph",
               assumptions=["Community structure is a meaningful mesoscale; supernodes aggregate weights additively"])
    def network_coarse_grain(self, p: NetworkCGInputs, ctx) -> Out:
        """Community-based supernode coarse-graining (optionally iterated) preserving total edge weight exactly."""
        rng = ctx.rng()
        g = _graph(p.edges)
        w0 = _total_weight(g)
        flow = []
        cur = g
        mapping_total = {n: n for n in g.nodes}
        for lvl in range(p.levels):
            ctx.check_cancelled()
            if lvl == 0 and p.partition is not None:
                lab = {n: p.partition.get(str(n), p.partition.get(n)) for n in cur.nodes}
                if any(v is None for v in lab.values()):
                    raise InputValidationError("partition must label every node")
                blocks: dict[Any, set] = {}
                for nd, b in lab.items():
                    blocks.setdefault(b, set()).add(nd)
                comms = list(blocks.values())
            else:
                comms = nx.community.louvain_communities(cur, weight="weight", resolution=p.resolution,
                                                         seed=int(rng.integers(0, 2**31 - 1)))
            Q = float(nx.community.modularity(cur, comms, weight="weight", resolution=p.resolution))
            node2c = {nd: i for i, c in enumerate(comms) for nd in c}
            sg = nx.Graph()
            sg.add_nodes_from(range(len(comms)))
            for u, v, d in cur.edges(data=True):
                a, b = node2c[u], node2c[v]
                if sg.has_edge(a, b):
                    sg[a][b]["weight"] += d["weight"]
                else:
                    sg.add_edge(a, b, weight=d["weight"])
            wt = _total_weight(sg)
            internal = float(sum(d["weight"] for a, b, d in sg.edges(data=True) if a == b))
            flow.append({"level": lvl + 1, "n_nodes_before": cur.number_of_nodes(), "n_supernodes": sg.number_of_nodes(),
                         "n_superedges": sg.number_of_edges(), "modularity": Q, "total_weight": wt,
                         "internal_weight_fraction": internal / max(wt, 1e-300),
                         "relative_weight_error": abs(wt - w0) / max(w0, 1e-300),
                         "community_sizes": sorted((len(c) for c in comms), reverse=True)[:50]})
            mapping_total = {n: node2c[c] for n, c in mapping_total.items()}
            if sg.number_of_nodes() == cur.number_of_nodes():
                cur = sg
                break
            cur = sg
        out = Out({"original": {"n_nodes": g.number_of_nodes(), "n_edges": g.number_of_edges(), "total_weight": w0},
                   "renormalization_flow": flow, "final_membership": {str(k): int(v) for k, v in list(mapping_total.items())[:20000]},
                   "supergraph_edges": [[int(u), int(v), float(d["weight"])] for u, v, d in list(cur.edges(data=True))[:20000]]})
        out.check("edge_weight_conserved", all(f["relative_weight_error"] < 1e-12 for f in flow), [f["relative_weight_error"] for f in flow])
        out.visualizations.append(viz.network("Supernode graph", [{"id": int(n), "label": str(n)} for n in cur.nodes],
                                              [{"source": int(u), "target": int(v), "weight": float(d["weight"])} for u, v, d in cur.edges(data=True) if u != v]))
        return out

    # ------------------------------------------------------------------ random walk -> diffusion
    @algorithm("random_walk_diffusion", deterministic=False, inputs=RandomWalkInputs, capabilities=["cross_scale_mapping", "diffusion_coefficient_estimation",
               "micro_to_macro"], backend="numpy random walkers + OLS on MSD + heat kernel comparison",
               assumptions=["Independent, unbiased steps with finite variance (central limit regime)",
                            "Macro model: diffusion equation u_t = D Δu with D = σ²/(2Δt)"])
    def random_walk_diffusion(self, p: RandomWalkInputs, ctx) -> Out:
        """Map micro random walkers to the macro diffusion equation: estimate D from the MSD and compare to the heat kernel."""
        rng = ctx.rng()
        d = p.dimensions
        if p.n_walkers * d * p.n_steps > 5e8:
            raise InputValidationError("simulation too large")
        pos = np.zeros((p.n_walkers, d))
        msd = np.empty(p.n_steps)
        msd_se = np.empty(p.n_steps)
        for k in range(p.n_steps):
            if k % 200 == 0:
                ctx.check_cancelled()
                ctx.progress(k / p.n_steps, "walking")
            pos += rng.normal(0.0, p.step_std, size=pos.shape)
            r2 = np.sum(pos**2, axis=1)
            msd[k] = r2.mean()
            msd_se[k] = r2.std(ddof=1) / np.sqrt(p.n_walkers)
        t = p.dt * np.arange(1, p.n_steps + 1)
        k0 = int(p.fit_from_fraction * p.n_steps)
        # weighted least squares through the origin: MSD = 2 d D t
        w = 1 / np.maximum(msd_se[k0:], 1e-300) ** 2
        slope = float(np.sum(w * t[k0:] * msd[k0:]) / np.sum(w * t[k0:] ** 2))
        D_est = slope / (2 * d)
        D_true = p.step_std**2 / (2 * p.dt)
        # SE: the MSD curve is a single realization of correlated increments; use the final-time ensemble SE
        D_se = float(msd_se[-1] / (2 * d * t[-1]))
        T = t[-1]
        x = pos[:, 0]
        edges = np.linspace(-4 * np.sqrt(2 * D_true * T), 4 * np.sqrt(2 * D_true * T), p.density_bins + 1)
        hist, _ = np.histogram(x, bins=edges, density=True)
        centers = 0.5 * (edges[1:] + edges[:-1])
        kernel = np.exp(-centers**2 / (4 * D_est * T)) / np.sqrt(4 * np.pi * D_est * T)
        l1 = float(np.sum(np.abs(hist - kernel)) * (edges[1] - edges[0]))
        ks = stats.kstest(x, stats.norm(loc=0.0, scale=np.sqrt(2 * D_true * T)).cdf)
        rel_err = abs(D_est - D_true) / D_true
        out = Out({"D_estimate": D_est, "D_standard_error": D_se, "D_theory": D_true, "relative_error": rel_err,
                   "z_score": (D_est - D_true) / max(D_se, 1e-300), "msd_slope": slope, "dimensions": d,
                   "density_l1_vs_heat_kernel": l1, "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                   "t_final": T, "density": {"x": centers, "walkers": hist, "heat_kernel": kernel},
                   "coupling": {"micro": "random walk, step std σ per Δt", "macro": "u_t = D u_xx",
                                "mapping": "D = σ²/(2Δt) (Einstein relation, MSD = 2 d D t)"}})
        out.check("D_within_tolerance", abs(D_est - D_true) <= max(4 * D_se, 0.05 * D_true), {"estimate": D_est, "theory": D_true})
        out.check("density_matches_heat_kernel", l1 < 0.1, l1, severity="warning")
        out.uncertainty.append(UncertaintyEstimate(quantity="diffusion_coefficient", estimate=D_est, std=D_se, kind="standard_error",
                                                   source="aleatoric", method="ensemble SE of the final-time MSD",
                                                   interpretation="Finite-ensemble sampling error of the walker population."))
        out.visualizations.append(viz.line("Walker density vs heat kernel", centers, {"walkers": hist, "heat kernel": kernel}, "x", "density"))
        td, md = downsample(t, msd)
        out.visualizations.append(viz.line("Mean squared displacement", td, {"MSD": md, "2dDt (theory)": 2 * d * D_true * td}, "t", "MSD"))
        return out

    # ------------------------------------------------------------------ heterogeneous multiscale method
    @algorithm("heterogeneous_multiscale", inputs=HMMInputs, capabilities=["multiscale_simulation", "heterogeneous_multiscale_method",
               "agent_to_ode"], backend="numpy tau-leaping birth-death agents + HMM macro stepping + scipy ODE",
               deterministic=False, references=["E & Engquist 2003, The heterogeneous multiscale methods"],
               assumptions=["Mean-field limit (Kurtz): stochastic birth-death converges to the logistic ODE as K → ∞"])
    def heterogeneous_multiscale(self, p: HMMInputs, ctx) -> Out:
        """Couple stochastic logistic agents (micro) to the logistic ODE (macro) by HMM drift estimation; compare all three."""
        rng = ctx.rng()
        if p.n0 > 10 * p.K:
            raise InputValidationError("n0 unreasonably large relative to K")
        if p.micro_burst < 2 * p.tau or p.macro_dt < p.micro_burst:
            raise InputValidationError("require tau <= micro_burst/2 and micro_burst <= macro_dt")
        r, K = p.r, float(p.K)

        def micro(n: np.ndarray, duration: float) -> np.ndarray:
            steps = max(1, int(round(duration / p.tau)))
            h = duration / steps
            n = n.astype(float).copy()
            for _ in range(steps):
                births = rng.poisson(np.maximum(r * n * h, 0))
                deaths = rng.poisson(np.maximum(r * n * n / K * h, 0))
                n = np.maximum(n + births - deaths, 0)
            return n

        n_macro = int(math.ceil(p.t_final / p.macro_dt))
        tm = np.linspace(0, n_macro * p.macro_dt, n_macro + 1)
        # HMM: macro forward Euler (Heun) with drift estimated from micro bursts
        n_hmm = [float(p.n0)]
        drifts = []
        for k in range(n_macro):
            if k % 5 == 0:
                ctx.check_cancelled()
                ctx.progress(k / n_macro, "HMM macro steps")
            nk = n_hmm[-1]
            init = np.full(p.micro_replicates, int(round(nk)))
            F1 = (micro(init, p.micro_burst).mean() - nk) / p.micro_burst
            pred = max(nk + p.macro_dt * F1, 0.0)
            init2 = np.full(p.micro_replicates, int(round(pred)))
            F2 = (micro(init2, p.micro_burst).mean() - round(pred)) / p.micro_burst
            drifts.append({"n": nk, "estimated_drift": F1, "ode_drift": r * nk * (1 - nk / K)})
            n_hmm.append(max(nk + 0.5 * p.macro_dt * (F1 + F2), 0.0))
        n_hmm = np.array(n_hmm)
        sol = integrate.solve_ivp(lambda _t, y: r * y * (1 - y / K), (0, tm[-1]), [float(p.n0)], t_eval=tm, rtol=1e-10, atol=1e-10)
        n_ode = sol.y[0]
        # full micro ensemble
        ens = np.full(p.ensemble_size, p.n0)
        means, sds = [float(p.n0)], [0.0]
        cur = ens.astype(float)
        for k in range(n_macro):
            if k % 5 == 0:
                ctx.check_cancelled()
            cur = micro(cur, p.macro_dt)
            means.append(float(cur.mean()))
            sds.append(float(cur.std(ddof=1)) if p.ensemble_size > 1 else 0.0)
        means = np.array(means)
        rel_hmm = float(np.max(np.abs(n_hmm - n_ode)) / K)
        rel_micro = float(np.max(np.abs(means - n_ode)) / K)
        drift_err = np.array([abs(d["estimated_drift"] - d["ode_drift"]) for d in drifts]) / (r * K / 4)
        out = Out({"t": tm, "hmm": n_hmm, "ode": n_ode, "micro_ensemble_mean": means, "micro_ensemble_std": np.array(sds),
                   "max_error_hmm_vs_ode_over_K": rel_hmm, "max_error_micro_vs_ode_over_K": rel_micro,
                   "mean_relative_drift_error": float(drift_err.mean()), "drift_estimates": drifts[:500],
                   "extinctions_in_ensemble": int(np.sum(cur == 0)), "declared_assumptions": p.assumptions,
                   "expected_fluctuation_scale": 1 / math.sqrt(K)})
        out.assumptions.extend(p.assumptions)
        out.check("hmm_tracks_macro_model", rel_hmm < 0.05 + 5 / math.sqrt(K), rel_hmm, severity="warning")
        out.check("micro_mean_tracks_macro_model", rel_micro < 0.05 + 5 / math.sqrt(K), rel_micro, severity="warning")
        if out.outputs["extinctions_in_ensemble"]:
            out.warnings.append("Some micro replicates went extinct: the mean-field ODE does not capture demographic extinction.")
        out.visualizations.append(viz.line("Micro ↔ macro (logistic)", tm, {"HMM (micro-informed)": n_hmm, "logistic ODE": n_ode,
                                                                           "micro ensemble mean": means}, "t", "population"))
        return out

    # ------------------------------------------------------------------ coupling
    @algorithm("model_coupling", inputs=CouplingInputs, capabilities=["model_coupling", "interface_validation", "unit_checking",
               "coupling_schedule"], backend="networkx (dependency graph) + unit registry + safe expressions",
               assumptions=["Only declared interfaces are exchanged; coupled quantities must be dimensionally compatible"])
    def model_coupling(self, p: CouplingInputs, ctx) -> Out:
        """Validate declared model interfaces and units, build a coupling schedule, and evaluate algebraic couplings."""
        models = {m.name: m for m in p.models}
        if len(models) != len(p.models):
            raise InputValidationError("duplicate model names")
        issues: list[str] = []
        conv: dict[str, float] = {}
        G = nx.DiGraph()
        G.add_nodes_from(models)
        feeds: dict[str, str] = {}

        def split(ref: str) -> tuple[str, str]:
            if ref.count(".") != 1:
                raise InputValidationError(f"interface reference must be 'model.variable': {ref}")
            a, b = ref.split(".")
            if a not in models:
                raise InputValidationError(f"unknown model '{a}' in {ref}")
            return a, b

        for c in p.couplings:
            sm, sv = split(c.source)
            tm_, tv = split(c.target)
            if sv not in models[sm].outputs:
                raise InputValidationError(f"{c.source} is not a declared output")
            if tv not in models[tm_].inputs:
                raise InputValidationError(f"{c.target} is not a declared input")
            s_scale, s_dim = parse_unit(models[sm].outputs[sv].unit)
            t_scale, t_dim = parse_unit(models[tm_].inputs[tv])
            if not np.allclose(s_dim, t_dim):
                raise InputValidationError(f"incompatible units in coupling {c.source} [{models[sm].outputs[sv].unit} = {dim_str(s_dim)}] "
                                           f"-> {c.target} [{models[tm_].inputs[tv]} = {dim_str(t_dim)}]")
            if c.target in feeds:
                raise InputValidationError(f"{c.target} is fed by more than one coupling")
            feeds[c.target] = c.source
            conv[c.target] = s_scale / t_scale
            G.add_edge(sm, tm_)
        unconnected = [f"{m.name}.{i}" for m in p.models for i in m.inputs if f"{m.name}.{i}" not in feeds and f"{m.name}.{i}" not in p.external_inputs]
        if unconnected:
            issues.append(f"inputs with neither coupling nor external value: {unconnected}")
        cycles = canonical_cycles(nx.simple_cycles(G))
        order = list(nx.topological_sort(G)) if not cycles else None
        o: dict[str, Any] = {"valid": not unconnected, "issues": issues, "unit_conversion_factors": conv,
                             "has_algebraic_loops": bool(cycles), "cycles": cycles[:20], "schedule": order,
                             "declared_assumptions": p.assumptions}
        if p.execute and not unconnected:
            compiled = {}
            for m in p.models:
                args = [*m.inputs, *m.parameters]
                for ov, iv in m.outputs.items():
                    if iv.expression is None:
                        raise InputValidationError(f"output {m.name}.{ov} has no expression; cannot execute")
                    fn = compile_numeric(parse_expression(iv.expression, args), args)
                    try:  # check the expression's own dimensional consistency against declared units
                        dims = _dims_of(parse_expression(iv.expression, args), {**{k: np.asarray(parse_unit(u)[1]) for k, u in m.inputs.items()},
                                                                              **{k: np.zeros(len(BASE_DIMS)) for k in m.parameters}}, f"{m.name}.{ov}")
                        if not np.allclose(dims, parse_unit(iv.unit)[1]):
                            issues.append(f"{m.name}.{ov}: expression dimensions [{dim_str(tuple(dims))}] differ from declared "
                                          f"unit [{iv.unit}] (parameters are treated as dimensionless)")
                    except InputValidationError as exc:
                        issues.append(str(exc))
                    compiled[(m.name, ov)] = fn
            vals: dict[str, float] = {k: float(v) for k, v in p.external_inputs.items()}
            outs: dict[str, float] = {}
            seq = order or [m.name for m in p.models]
            converged = False
            steps: list[float] = []  # scaled sup-norm change per sweep (compared with tol)
            raw: list[float] = []  # unscaled sup-norm change per sweep (its ratio estimates the contraction factor)
            for it in range(1 if order else p.max_iterations):
                ctx.check_cancelled()
                prev = dict(outs)
                for name in seq:
                    m = models[name]
                    for iv in m.inputs:
                        ref = f"{name}.{iv}"
                        if ref in feeds:
                            src = feeds[ref]
                            if src in outs:
                                vals[ref] = outs[src] * conv[ref]
                            else:
                                vals.setdefault(ref, 0.0)
                    for ov in m.outputs:
                        argv = [vals[f"{name}.{iv}"] for iv in m.inputs] + list(m.parameters.values())
                        outs[f"{name}.{ov}"] = float(np.asarray(compiled[(name, ov)](*argv)))
                if order:
                    converged = True
                    o["iterations"] = 1
                    break
                if prev:
                    steps.append(max(abs(outs[k] - prev[k]) / max(1.0, abs(outs[k])) for k in outs))
                    raw.append(max(abs(outs[k] - prev[k]) for k in outs))
                    # A small step alone does not bound the error: with contraction factor q the distance to the fixed
                    # point is up to q / (1 - q) times the last step. Stop on that a-posteriori bound, with q estimated
                    # from successive steps.
                    if steps[-1] == 0.0 or _fp_bound(steps, raw) <= p.tol:
                        converged = True
                        o["iterations"] = it + 1
                        break
            o.update({"outputs": outs, "inputs": vals, "converged": converged})
            if not order:
                q = raw[-1] / raw[-2] if len(raw) >= 2 and raw[-2] > 0 else None
                o["fixed_point"] = {"contraction_estimate": q, "last_step": steps[-1] if steps else None,
                                    "error_bound": (None if not steps or not np.isfinite(_fp_bound(steps, raw))
                                                    else _fp_bound(steps, raw)),
                                    "steps": steps[-50:],
                                    "definition": "steps: sup-norm change per Gauss-Seidel sweep, scaled by max(1, |value|); "
                                                  "error bound q/(1-q) * last step, q = ratio of the last two unscaled "
                                                  "steps (an estimate, exact for a linear contraction)"}
                if q is not None and q >= 1:
                    issues.append(f"the fixed-point iteration is not contracting (step ratio {q:.3g} >= 1): the coupled "
                                  "loop diverges or oscillates under Gauss-Seidel; outputs are not a solution")
            o["issues"] = issues
        out = Out(o)
        out.assumptions.extend(p.assumptions)
        out.check("all_inputs_connected", not unconnected, unconnected)
        if cycles:
            out.warnings.append("algebraic loops present: evaluated by fixed-point (Gauss-Seidel) iteration")
            out.check("fixed_point_converged", o.get("converged", False), None, severity="warning")
        if issues:
            out.warnings.extend(issues)
        out.visualizations.append(viz.network("Coupling graph", [{"id": n, "label": n} for n in G.nodes],
                                              [{"source": u, "target": v} for u, v in G.edges], directed=True))
        return out

    # ------------------------------------------------------------------ scale-dependent parameters
    @algorithm("scale_dependent_parameters", inputs=ScaleParamInputs, capabilities=["scale_dependent_estimation",
               "parameter_estimation", "temporal_aggregation"], backend="numpy",
               assumptions=["For an Ornstein-Uhlenbeck process the implied rate θ = -ln(ρ_m)/(mΔt) is scale invariant"])
    def scale_dependent_parameters(self, p: ScaleParamInputs, ctx) -> Out:
        """Estimate mean, variance, lag-1 autocorrelation and implied OU relaxation rate at several aggregation scales."""
        x = as_array(p.series, "series", 1)
        n = x.size
        scales = p.scales or sorted({int(s) for s in np.unique(np.round(np.logspace(0, np.log10(n / p.min_blocks), 12)))})
        rows = []
        for m in scales:
            nb = n // m
            if nb < p.min_blocks:
                continue
            a = x[: nb * m].reshape(nb, m).mean(1)
            ac = a - a.mean()
            rho = float(ac[1:] @ ac[:-1] / (ac @ ac)) if ac @ ac > 0 else float("nan")
            se_rho = math.sqrt(max(1 - rho**2, 0) / nb) if np.isfinite(rho) else float("nan")
            theta = -math.log(rho) / (m * p.dt) if 0 < rho < 1 else float("nan")
            # delta-method SE for theta
            se_theta = se_rho / (abs(rho) * m * p.dt) if 0 < rho < 1 else float("nan")
            rows.append({"scale": m, "n_blocks": nb, "mean": float(a.mean()), "variance": float(a.var(ddof=1)),
                         "lag1_autocorrelation": rho, "lag1_se": se_rho, "ou_rate": theta, "ou_rate_se": se_theta})
        if len(rows) < 2:
            raise InputValidationError("need at least two valid scales")
        th = np.array([r["ou_rate"] for r in rows])
        se = np.array([r["ou_rate_se"] for r in rows])
        ok = np.isfinite(th) & np.isfinite(se) & (se > 0)
        chi2 = None
        pval = None
        if ok.sum() >= 2:
            wts = 1 / se[ok] ** 2
            pooled = float(np.sum(wts * th[ok]) / np.sum(wts))
            chi2 = float(np.sum(wts * (th[ok] - pooled) ** 2))
            pval = float(stats.chi2.sf(chi2, ok.sum() - 1))
        else:
            pooled = None
        ms = np.array([r["scale"] for r in rows], float)
        vs = np.array([r["variance"] for r in rows])
        if np.unique(ms).size < 2:
            raise InputValidationError("need at least two distinct scales to estimate the scaling slope")
        slope = float(np.polyfit(np.log(ms), np.log(np.maximum(vs, 1e-300)), 1)[0])
        out = Out({"table": rows, "pooled_ou_rate": pooled, "ou_rate_homogeneity_chi2": chi2, "ou_rate_homogeneity_pvalue": pval,
                   "scale_dependence_detected": bool(pval is not None and pval < 0.01), "variance_scaling_slope": slope,
                   "interpretation": ("Rates estimated at different aggregation scales disagree: a single-scale OU model is "
                                      "inadequate (multiple time scales, nonlinearity or long memory)."
                                      if pval is not None and pval < 0.01 else
                                      "No significant scale dependence of the implied OU rate at the tested scales.")})
        out.warnings.append("Scale-wise SEs ignore dependence between scales (same data); the homogeneity test is approximate.")
        out.visualizations.append(viz.line("Implied OU rate vs scale", ms, {"θ": np.nan_to_num(th)}, "aggregation scale", "θ", mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ multi-resolution communities
    @algorithm("multiresolution_communities", inputs=MultiresCommunityInputs, capabilities=["multiscale_network_analysis",
               "community_detection", "partition_stability"], backend="networkx Louvain + scikit-learn NMI", requires=["sklearn"],
               deterministic=False, assumptions=["Modularity resolution γ sets the characteristic community scale"])
    def multiresolution_communities(self, p: MultiresCommunityInputs, ctx) -> Out:
        """Community structure across Louvain resolution γ with stability (NMI across seeds and adjacent γ) and plateaus."""
        from sklearn.metrics import normalized_mutual_info_score as nmi

        rng = ctx.rng()
        g = _graph(p.edges)
        nodes = list(g.nodes)
        res = []
        labels_by_g = []
        for gm in p.resolutions:
            ctx.check_cancelled()
            runs = []
            for _ in range(p.repeats):
                comms = nx.community.louvain_communities(g, weight="weight", resolution=gm, seed=int(rng.integers(0, 2**31 - 1)))
                lab = {nd: i for i, c in enumerate(comms) for nd in c}
                runs.append(([lab[nd] for nd in nodes], comms))
            Qs = [nx.community.modularity(g, c, weight="weight", resolution=gm) for _, c in runs]
            best = int(np.argmax(Qs))
            pair = [nmi(runs[i][0], runs[j][0]) for i in range(len(runs)) for j in range(i + 1, len(runs))]
            res.append({"resolution": gm, "n_communities": len(runs[best][1]), "modularity": float(Qs[best]),
                        "seed_stability_nmi": float(np.mean(pair)) if pair else 1.0,
                        "community_sizes": sorted((len(c) for c in runs[best][1]), reverse=True)[:30]})
            labels_by_g.append(runs[best][0])
        for i in range(len(res) - 1):
            res[i]["nmi_to_next_resolution"] = float(nmi(labels_by_g[i], labels_by_g[i + 1]))
        plateaus, start = [], 0
        for i in range(1, len(res) + 1):
            if i == len(res) or res[i]["n_communities"] != res[start]["n_communities"] or res[i - 1].get("nmi_to_next_resolution", 1) < 0.95:
                if i - start >= 2:
                    plateaus.append({"from": res[start]["resolution"], "to": res[i - 1]["resolution"], "n_communities": res[start]["n_communities"]})
                start = i
        out = Out({"resolutions": res, "plateaus": plateaus, "n_nodes": len(nodes), "n_edges": g.number_of_edges()})
        out.warnings.append("Modularity maximization has a resolution limit; stable plateaus are suggestive, not proof, of natural scales.")
        out.visualizations.append(viz.line("Communities vs resolution", [r["resolution"] for r in res],
                                           {"n communities": [r["n_communities"] for r in res]}, "γ", "count", mode="lines+markers"))
        return out
