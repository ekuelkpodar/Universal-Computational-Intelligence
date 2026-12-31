"""Engine 39 — Scientific Discovery Engine: data-driven discovery of candidate governing equations (SINDy, sparse
symbolic regression), modal/operator decompositions (DMD, EDMD/Koopman), conservation laws, dimensional analysis
(Buckingham Pi), scaling laws, latent dynamics, hidden-variable heuristics, model comparison and hypothesis generation.

Every discovery output is a CANDIDATE: it includes a ``validation`` section computed on held-out data and is never
labelled as proven.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any, Literal

import numpy as np
import sympy as sp
from pydantic import Field
from scipy import integrate, signal, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate
from ucip.engines._shared import as_array, downsample, r2_score

LABEL = "candidate"
_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9]{0,30}")
_RESERVED = {"pi", "E", "e", "I", "oo", "inf", "sin", "cos", "exp", "log", "sqrt", "tan", "abs"}


# ============================================================================= libraries
class Library:
    """Candidate-function library with expression-syntax names (safe-parsable)."""

    def __init__(self, names: list[str], fns: list[Any]) -> None:
        self.names, self.fns = names, fns

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.column_stack([np.broadcast_to(f(X), (X.shape[0],)) for f in self.fns]) if self.fns else np.zeros((X.shape[0], 0))


def polynomial_library(var_names: list[str], degree: int, include_constant: bool = True, include_trig: bool = False,
                       extra_unary: tuple[str, ...] = (), include_interactions: bool = True) -> Library:
    names, fns = [], []
    d = len(var_names)
    if include_constant:
        names.append("1")
        fns.append(lambda X: np.ones(X.shape[0]))
    for deg in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(d), deg):
            if not include_interactions and len(set(combo)) > 1:
                continue
            counts = {i: combo.count(i) for i in sorted(set(combo))}
            nm = "*".join(var_names[i] if c == 1 else f"{var_names[i]}^{c}" for i, c in counts.items())
            names.append(nm)
            fns.append(lambda X, c=tuple(counts.items()): np.prod([X[:, i] ** k for i, k in c], axis=0))
    unary = {"sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "inv": lambda v: 1.0 / v}
    funcs = (("sin", "cos") if include_trig else ()) + tuple(extra_unary)
    for fn in funcs:
        for i, v in enumerate(var_names):
            names.append(f"1/{v}" if fn == "inv" else f"{fn}({v})")
            fns.append(lambda X, i=i, f=unary[fn]: f(X[:, i]))
    return Library(names, fns)


def _pysindy_name(n: str) -> str:
    n = re.sub(r"(sin|cos)\((\d+) (\w+)\)", lambda m: f"{m.group(1)}({'' if m.group(2) == '1' else m.group(2) + '*'}{m.group(3)})", n)
    return n.replace(" ", "*")


def stlsq(Theta: np.ndarray, dX: np.ndarray, threshold: float, alpha: float = 0.05, max_iter: int = 20,
          unbias: bool = True) -> np.ndarray:
    """Sequentially thresholded (ridge) least squares (Brunton et al. 2016) in numpy."""
    n_f = Theta.shape[1]
    dX = dX.reshape(dX.shape[0], -1)

    def ridge(A: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ y)

    Xi = ridge(Theta, dX)
    support = np.ones_like(Xi, bool)
    for _ in range(max_iter):
        new = np.abs(Xi) >= threshold
        Xi = np.zeros((n_f, dX.shape[1]))
        for j in range(dX.shape[1]):
            if new[:, j].any():
                Xi[new[:, j], j] = ridge(Theta[:, new[:, j]], dX[:, j])
        if np.array_equal(new, support):
            break
        support = new
    support = np.abs(Xi) >= threshold
    Xi[~support] = 0
    if unbias:
        for j in range(dX.shape[1]):
            if support[:, j].any():
                Xi[support[:, j], j] = np.linalg.lstsq(Theta[:, support[:, j]], dX[:, j], rcond=None)[0]
    return Xi


def _derivative(X: np.ndarray, t: np.ndarray, method: str, window: int, polyorder: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (smoothed states, derivative) along axis 0."""
    if method == "finite_difference":
        return X, np.gradient(X, t, axis=0, edge_order=2)
    dt = np.diff(t)
    if not np.allclose(dt, dt[0], rtol=1e-6):
        raise InputValidationError("Savitzky-Golay differentiation requires uniform sampling")
    n = X.shape[0]
    w = min(window if window % 2 else window + 1, n if n % 2 else n - 1)
    if w <= polyorder:
        raise InputValidationError("savgol window too small for polyorder")
    Xs = signal.savgol_filter(X, w, polyorder, axis=0, mode="interp")
    dX = signal.savgol_filter(X, w, polyorder, deriv=1, delta=float(dt[0]), axis=0, mode="interp")
    return Xs, dX


def _equation_strings(Xi: np.ndarray, names: list[str], targets: list[str], precision: int = 6) -> dict[str, str]:
    eqs = {}
    for j, tname in enumerate(targets):
        terms = []
        for i, c in enumerate(Xi[:, j]):
            if c == 0:
                continue
            cs = f"{c:.{precision}g}"
            terms.append(cs if names[i] == "1" else f"{cs}*{names[i]}")
        eqs[tname] = " + ".join(terms).replace("+ -", "- ") if terms else "0"
    return eqs


def _latex(eqs: dict[str, str], lhs: str = "dot") -> dict[str, str]:
    out = {}
    for v, rhs in eqs.items():
        try:
            e = parse_expression(rhs)
            body = sp.latex(e)
            ls = sp.latex(sp.Symbol(v))
            out[v] = (r"\dot{" + ls + "} = " if lhs == "dot" else ls + " = ") + body
        except Exception as exc:  # pragma: no cover - names come from our own library
            out[v] = f"(LaTeX unavailable: {exc})"
    return out


def _sympy_forms(eqs: dict[str, str]) -> dict[str, str]:
    return {v: str(parse_expression(rhs)) for v, rhs in eqs.items()}


def _check_names(names: list[str]) -> None:
    for n in names:
        if not _NAME_RE.fullmatch(n) or n in _RESERVED:
            raise InputValidationError(f"invalid variable name '{n}' (alphanumeric, not a reserved function/constant)")
    if len(set(names)) != len(names):
        raise InputValidationError("duplicate variable names")


def _simulate(rhs, x0: np.ndarray, t: np.ndarray, scale: float) -> tuple[np.ndarray, bool]:
    if t.size < 2 or not np.all(np.diff(t) > 0):
        raise InputValidationError("simulation times must be strictly increasing")

    def blow(_t, y):
        return float(np.max(np.abs(y)) - 1e3 * scale)

    blow.terminal = True
    try:
        sol = integrate.solve_ivp(lambda tt, y: rhs(y), (t[0], t[-1]), x0, t_eval=t, method="LSODA", rtol=1e-8, atol=1e-10,
                                  events=blow)
    except Exception:
        return np.full((t.size, x0.size), np.nan), False
    Y = np.full((t.size, x0.size), np.nan)
    Y[: sol.y.shape[1]] = sol.y.T
    return Y, bool(sol.success and sol.y.shape[1] == t.size)


def _nrmse(Y: np.ndarray, Yhat: np.ndarray) -> float:
    if np.any(~np.isfinite(Yhat)):
        return float("inf")
    return float(np.sqrt(np.mean((Y - Yhat) ** 2)) / max(np.std(Y), 1e-300))


def weak_system(t: np.ndarray, X: np.ndarray, theta, centers: np.ndarray, half: int, power: int) -> tuple[np.ndarray, np.ndarray]:
    """Weak-form regression system: G[k] = int phi_k Theta(x) dt, b[k] = -int phi_k' x dt (phi_k vanishes at its ends,
    so int phi_k x' dt = -int phi_k' x dt and no pointwise derivative is needed)."""
    rows_g, rows_b = [], []
    for c in centers:
        sl = slice(c - half, c + half + 1)
        tt, xx = t[sl], X[sl]
        a, b = tt[0], tt[-1]
        s = (tt - a) * (b - tt)
        phi = s ** power
        dphi = power * s ** (power - 1) * (a + b - 2 * tt)
        norm = np.trapezoid(phi, tt)
        if norm <= 0:
            continue
        rows_g.append(np.trapezoid(phi[:, None] * theta(xx), tt, axis=0) / norm)
        rows_b.append(-np.trapezoid(dphi[:, None] * xx, tt, axis=0) / norm)
    return np.array(rows_g), np.array(rows_b)


def _centers(lo: int, hi: int, half: int, k: int) -> np.ndarray:
    """Up to k evenly spaced window centres whose windows lie in [lo, hi)."""
    if hi - lo < 2 * half + 1:
        return np.array([], dtype=int)
    return np.unique(np.linspace(lo + half, hi - half - 1, k).round().astype(int))


def _fd(u: np.ndarray, h: float, axis: int, order: int) -> np.ndarray:
    """Repeated second-order central differences (one-sided at the ends) along ``axis``."""
    for _ in range(order):
        u = np.gradient(u, h, axis=axis, edge_order=2)
    return u


# ============================================================================= inputs
class TrajectoryInputs(Inputs):
    t: list[float] = Field(..., min_length=10, max_length=200_000)
    X: list[list[float]] = Field(..., description="samples x state variables (rows = time)")
    variables: list[str] = Field(..., min_length=1, max_length=20)


class SINDyInputs(TrajectoryInputs):
    degree: int = Field(2, ge=1, le=5)
    include_trig: bool = False
    threshold: float = Field(0.1, ge=0)
    alpha: float = Field(0.05, ge=0)
    max_iter: int = Field(20, ge=1, le=200)
    differentiation: Literal["finite_difference", "savgol"] = "finite_difference"
    savgol_window: int = Field(21, ge=5, le=1001)
    savgol_polyorder: int = Field(3, ge=2, le=6)
    backend: Literal["pysindy", "numpy", "both"] = "both"
    holdout_fraction: float = Field(0.25, ge=0.05, le=0.6)
    t_validation: list[float] | None = Field(None, description="independent validation trajectory times")
    X_validation: list[list[float]] | None = None
    min_validation_r2: float = Field(0.9, ge=-1, le=1)


class EnsembleSINDyInputs(TrajectoryInputs):
    degree: int = Field(2, ge=1, le=4)
    threshold: float = Field(0.05, ge=0)
    alpha: float = Field(0.05, ge=0)
    n_models: int = Field(40, ge=10, le=500)
    block_fraction: float = Field(0.6, gt=0.1, le=1.0, description="length of each contiguous training block, as a "
                                                                    "fraction of the trajectory (ignored with trajectory_ids)")
    noise_levels: list[float] = Field([0.0, 0.01], min_length=1, max_length=10,
                                      description="Gaussian noise added per member, as a fraction of each state's std")
    trajectory_ids: list[int] | None = Field(None, description="row -> trajectory id; members then resample whole "
                                                                "trajectories with replacement instead of blocks")
    inclusion_threshold: float = Field(0.6, gt=0, le=1)
    form: Literal["strong", "weak"] = Field("strong", description="strong: finite-difference derivatives; weak: the "
                                                                  "weak_sindy integral form (no pointwise derivatives)")
    window: int = Field(31, ge=5, le=2001, description="weak form: test-function window (samples)")
    power: int = Field(4, ge=2, le=8)
    n_test_functions: int = Field(200, ge=10, le=5000)
    t_validation: list[float] | None = Field(None, description="later or independent data for forward error")
    X_validation: list[list[float]] | None = None
    max_forward_members: int = Field(20, ge=0, le=200)


class SymRegInputs(Inputs):
    X: list[list[float]] = Field(..., description="samples x input variables")
    y: list[float]
    variables: list[str] = Field(..., min_length=1, max_length=10)
    degree: int = Field(2, ge=1, le=4)
    unary: list[Literal["sin", "cos", "exp", "log", "sqrt", "inv"]] = []
    max_terms: int = Field(4, ge=1, le=8)
    max_subsets: int = Field(200_000, ge=100, le=2_000_000)
    criterion: Literal["bic", "aic"] = "bic"
    holdout_fraction: float = Field(0.25, ge=0.05, le=0.6)


class PySRInputs(Inputs):
    X: list[list[float]]
    y: list[float]
    variables: list[str]
    niterations: int = Field(40, ge=1, le=1000)
    binary_operators: list[Literal["+", "-", "*", "/"]] = ["+", "-", "*", "/"]
    unary_operators: list[Literal["sin", "cos", "exp", "log", "sqrt"]] = []
    maxsize: int = Field(20, ge=5, le=50)


class DMDInputs(Inputs):
    snapshots: list[list[float]] = Field(..., description="time x features (rows are snapshots)")
    dt: float = Field(1.0, gt=0)
    rank: int | None = Field(None, ge=1, le=500, description="SVD truncation rank (default: energy criterion)")
    energy: float = Field(0.9999, gt=0, le=1)
    backend: Literal["pydmd", "numpy", "both"] = "both"
    holdout_fraction: float = Field(0.2, ge=0, le=0.6)
    forecast_initial_state: list[float] | None = Field(None, description="state at the forecast origin; with "
                                                                         "forecast_times, report an out-of-training forecast")
    forecast_times: list[float] | None = Field(None, description="times after the origin (same units as dt) at which "
                                                                  "to report the forecast")


class EDMDInputs(TrajectoryInputs):
    degree: int = Field(2, ge=1, le=5)
    rank: int | None = Field(None, ge=1, le=500)
    holdout_fraction: float = Field(0.25, ge=0.05, le=0.6)


class ConservationInputs(Inputs):
    trajectories: list[dict[str, Any]] = Field(..., min_length=1, max_length=50, description="[{'t': [...], 'X': [[...]]}, ...]")
    variables: list[str] = Field(..., min_length=1, max_length=10)
    degree: int = Field(2, ge=1, le=4)
    include_trig: bool = False
    tolerance: float = Field(1e-3, gt=0, lt=1, description="max singular-value ratio for a candidate invariant")
    sparsify: float = Field(1e-3, ge=0, lt=1, description="drop coefficients below this fraction of the largest")
    validation_trajectories: list[dict[str, Any]] = Field([], max_length=50)
    max_candidates: int = Field(5, ge=1, le=20)


class DimensionSpec(Spec):
    dimensions: dict[str, float] | str = Field(..., description="{'L': 1, 'T': -2} or 'L/T^2' over base dims M L T K A N J")


class BuckinghamInputs(Inputs):
    variables: dict[str, dict[str, float] | str] = Field(..., min_length=2, max_length=30)
    target: str | None = Field(None, description="variable to isolate in exactly one group (exponent 1)")


class ScalingInputs(Inputs):
    X: list[list[float]] = Field(..., description="samples x explanatory variables (all > 0)")
    y: list[float]
    variables: list[str] = Field(..., min_length=1, max_length=20)
    level: float = Field(0.95, gt=0.5, lt=1)
    expected_exponents: dict[str, float] | None = None
    holdout_fraction: float = Field(0.25, ge=0, le=0.6)


class LatentInputs(Inputs):
    t: list[float] = Field(..., min_length=20, max_length=100_000)
    X: list[list[float]] = Field(..., description="time x high-dimensional features")
    n_components: int | None = Field(None, ge=1, le=10)
    energy: float = Field(0.99, gt=0, le=1)
    degree: int = Field(2, ge=1, le=3)
    threshold: float = Field(0.05, ge=0)
    holdout_fraction: float = Field(0.25, ge=0.05, le=0.6)


class HiddenInputs(TrajectoryInputs):
    delay: int = Field(5, ge=1, le=500, description="delay (samples) for the augmented model")
    max_embedding_dim: int = Field(6, ge=1, le=12)
    degree: int = Field(2, ge=1, le=3)


class CandidateModel(Spec):
    name: str
    equations: dict[str, str]
    parameters: dict[str, float] = {}
    fit_parameters: bool = True


class ComparisonInputs(TrajectoryInputs):
    models: list[CandidateModel] = Field(..., min_length=1, max_length=20)
    holdout_fraction: float = Field(0.3, ge=0.05, le=0.6)
    differentiation: Literal["finite_difference", "savgol"] = "finite_difference"
    savgol_window: int = Field(21, ge=5, le=1001)


class WeakSINDyInputs(TrajectoryInputs):
    degree: int = Field(2, ge=1, le=5)
    include_trig: bool = False
    threshold: float = Field(0.1, ge=0)
    alpha: float = Field(1e-6, ge=0, description="ridge penalty in STLSQ")
    max_iter: int = Field(20, ge=1, le=200)
    n_test_functions: int = Field(200, ge=10, le=2000)
    window: int = Field(41, ge=7, le=5001, description="samples covered by each test function (odd)")
    power: int = Field(4, ge=2, le=12, description="p in phi(t) = ((t-a)(b-t))^p")
    holdout_fraction: float = Field(0.25, ge=0.05, le=0.6)
    min_validation_r2: float = Field(0.9, ge=-1, le=1)


class HankelDMDInputs(Inputs):
    t: list[float] = Field(..., min_length=10, max_length=200_000, description="uniform sample times")
    y: list[float] | list[list[float]] = Field(..., description="observable(s): a series or samples x observables")
    delays: int = Field(..., ge=2, le=2000, description="rows of the Hankel (delay) matrix per observable")
    rank: int | None = Field(None, ge=1, le=500)
    energy: float = Field(0.999999, gt=0, le=1)
    holdout_fraction: float = Field(0.2, ge=0, le=0.6)


class PDEFindInputs(Inputs):
    x: list[float] = Field(..., min_length=7, max_length=5000, description="uniform spatial grid")
    t: list[float] = Field(..., min_length=7, max_length=5000, description="uniform time grid")
    u: list[list[float]] = Field(..., description="field u[t_index][x_index]")
    max_derivative: int = Field(3, ge=1, le=4, description="highest spatial derivative in the library")
    degree: int = Field(2, ge=0, le=3, description="highest power of u multiplying each derivative")
    threshold: float = Field(0.05, ge=0)
    alpha: float = Field(1e-5, ge=0)
    max_iter: int = Field(20, ge=1, le=200)
    smoothing: Literal["none", "savgol"] = Field("none", description="Savitzky-Golay along both axes before differencing")
    savgol_window: int = Field(9, ge=5, le=101)
    savgol_polyorder: int = Field(4, ge=2, le=8)
    trim: int = Field(3, ge=0, le=50, description="grid points dropped at each boundary (one-sided differences there)")
    holdout_fraction: float = Field(0.25, ge=0.05, le=0.6)
    max_rows: int = Field(200_000, ge=1000, le=2_000_000, description="regression rows (subsampled uniformly beyond this)")
    min_validation_r2: float = Field(0.99, ge=-1, le=1, description="held-out u_t R^2 needed to call the model validated "
                                     "(a high fit does not prove the support is right)")


class HypothesisInputs(Inputs):
    equations: dict[str, str] = {}
    invariants: list[str] = []
    scaling_laws: list[dict[str, Any]] = Field([], description="[{'target': 'T', 'exponents': {'L': 0.5}}]")
    validation_score: float | None = None
    domain: str | None = None
    tolerance: float = Field(0.1, gt=0, description="NRMSE threshold used in falsification criteria")


# ============================================================================= engine
class ScientificDiscoveryEngine(Engine):
    id = "scientific_discovery"
    number = 39
    name = "Scientific Discovery Engine"
    description = ("Data-driven discovery of candidate scientific structure: SINDy (pysindy + independent numpy STLSQ), "
                   "weak-form SINDy for noisy data, PDE-FIND for spatio-temporal fields, Hankel (delay-embedding) DMD, "
                   "sparse symbolic regression with Pareto front, DMD and EDMD/Koopman, conservation-law discovery, "
                   "Buckingham Pi dimensional analysis, scaling laws, latent-space SINDy, hidden-variable heuristics, "
                   "model comparison with simulation-based validation, and hypothesis generation. Results are candidates "
                   "validated on held-out data, never proofs.")
    subsystem = "scientific-discovery"
    domains = ["physics", "biology", "ecology", "chemistry", "engineering", "climate", "neuroscience"]
    primary_packages = ["pysindy", "pydmd", "numpy", "scipy", "sympy"]
    optional_packages = ["pysr", "deepxde", "neuraloperator", "pykoopman"]
    data_modalities = ["time_series", "trajectories", "tabular", "snapshots", "dimensions"]
    assumptions = ["Discovered models are candidates selected by parsimony and fit; agreement with held-out data is "
                   "necessary but not sufficient evidence of mechanism.",
                   "Library-based methods can only find structure expressible in the chosen candidate library."]
    limitations = [
        "SINDy/regression accuracy depends strongly on derivative estimation; noisy data needs smoothing, the weak form "
        "or more samples.",
        "PDE-FIND uses finite differences: with 1% noise it already picks the wrong terms, and a high held-out R^2 does "
        "not certify the support. No weak-form PDE discovery.",
        "Hankel DMD assumes uniform sampling and a (near) finite-dimensional Koopman-invariant subspace.",
        "Exhaustive subset search is exponential in max_terms and is capped by max_subsets.",
        "Hidden-variable detection is heuristic (delay-embedding gain and false nearest neighbours), not a test with "
        "controlled error rates.",
        "PySR symbolic regression requires Julia and the pysr package (not bundled); PINNs and neural operators are not implemented.",
    ]
    planned = ["physics-informed neural networks (deepxde)", "neural operators (neuraloperator)", "weak-form PDE discovery",
               "HAVOK (forced delay-coordinate models)",
               "SINDy with control inputs", "Bayesian SINDy posteriors", "pykoopman deep Koopman models"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("Recover Lotka-Volterra (coefficients within 5% from clean data; correct support with 1% noise) and Lorenz "
                 "(σ=10, ρ=28, β=8/3) support; pure-noise data yields no validated model; Buckingham Pi for the pendulum "
                 "gives T·sqrt(g/L); harmonic-oscillator energy x²+v² is recovered as an invariant; weak SINDy finds the "
                 "Lotka-Volterra support in >= 18 of 20 draws of 5% noise (pointwise finite differences: <= 10); PDE-FIND "
                 "recovers Burgers (Cole-Hopf), two-soliton KdV and heat from exact solutions; Hankel DMD recovers the "
                 "eigenvalues of a two-mode signal from one observable to 1e-8.")

    # ------------------------------------------------------------------ shared
    @staticmethod
    def _traj(p: TrajectoryInputs) -> tuple[np.ndarray, np.ndarray]:
        _check_names(p.variables)
        t = as_array(p.t, "t", 1)
        X = as_array(p.X, "X", 2)
        if X.shape != (t.size, len(p.variables)):
            raise InputValidationError(f"X must have shape (len(t), n_variables) = {(t.size, len(p.variables))}, got {X.shape}")
        if np.any(np.diff(t) <= 0):
            raise InputValidationError("t must be strictly increasing")
        return t, X

    # ------------------------------------------------------------------ SINDy
    @algorithm("sindy", inputs=SINDyInputs, capabilities=["equation_discovery", "sparse_regression", "sindy",
               "model_validation"], backend="pysindy (STLSQ) + independent numpy STLSQ cross-check", requires=["pysindy"],
               references=["Brunton, Proctor, Kutz 2016, PNAS 113:3932"], complexity="O(n_samples * n_features^2 * iters)",
               assumptions=["Dynamics are autonomous and sparse in the candidate library", "Derivatives are estimated accurately"])
    def sindy(self, p: SINDyInputs, ctx) -> Out:
        """Discover sparse candidate ODEs dx/dt = Θ(x) Ξ; validate on held-out derivative and simulated trajectory."""
        t, X = self._traj(p)
        n = t.size
        n_tr = int(n * (1 - p.holdout_fraction))
        if n_tr < 10:
            raise InputValidationError("not enough training samples")
        Xs, dX = _derivative(X, t, p.differentiation, p.savgol_window, p.savgol_polyorder)
        names_np = polynomial_library(p.variables, p.degree, include_trig=p.include_trig)
        result: dict[str, Any] = {"label": LABEL, "variables": p.variables}
        Xi_ps = Xi_np = None
        if p.backend in ("pysindy", "both"):
            import pysindy as ps

            lib = ps.PolynomialLibrary(degree=p.degree)
            if p.include_trig:
                lib = lib + ps.FourierLibrary(n_frequencies=1)
            model = ps.SINDy(optimizer=ps.STLSQ(threshold=p.threshold, alpha=p.alpha, max_iter=p.max_iter), feature_library=lib)
            model.fit(Xs[:n_tr], t=t[:n_tr], x_dot=dX[:n_tr], feature_names=list(p.variables))
            names = [_pysindy_name(s) for s in model.feature_library.get_feature_names(list(p.variables))]
            Xi_ps = np.asarray(model.coefficients()).T

            def theta(Z: np.ndarray, _m=model) -> np.ndarray:
                return np.asarray(_m.feature_library.transform(np.atleast_2d(Z)))

            Theta_tr = theta(Xs[:n_tr])
            if p.backend == "both":
                Xi_np = stlsq(Theta_tr, dX[:n_tr], p.threshold, p.alpha, p.max_iter)
            Xi = Xi_ps
            result["backend"] = "pysindy"
        else:
            names = names_np.names
            theta = names_np
            Theta_tr = theta(Xs[:n_tr])
            Xi = Xi_np = stlsq(Theta_tr, dX[:n_tr], p.threshold, p.alpha, p.max_iter)
            result["backend"] = "numpy"
        eqs = _equation_strings(Xi, names, p.variables)
        result.update({"equations": eqs, "sympy": _sympy_forms(eqs), "latex": _latex(eqs), "feature_names": names,
                       "coefficients": {v: dict(zip(names, Xi[:, j].tolist(), strict=True)) for j, v in enumerate(p.variables)},
                       "n_active_terms": int(np.count_nonzero(Xi)), "threshold": p.threshold,
                       "differentiation": p.differentiation})
        if Xi_np is not None and Xi_ps is not None:
            same_support = bool(np.array_equal(Xi_np != 0, Xi_ps != 0))
            diff = float(np.max(np.abs(Xi_np - Xi_ps)))
            result["cross_check"] = {"numpy_equations": _equation_strings(Xi_np, names, p.variables),
                                     "same_support": same_support, "max_coefficient_difference": diff}
        # ----- validation on held-out data
        if p.t_validation is not None and p.X_validation is not None:
            tv, Xv = as_array(p.t_validation, "t_validation", 1), as_array(p.X_validation, "X_validation", 2)
            if Xv.shape[0] != tv.size or Xv.shape[1] != X.shape[1]:
                raise InputValidationError(f"X_validation must be {tv.size} x {X.shape[1]} (one row per t_validation "
                                           f"time, one column per state); got {Xv.shape[0]} x {Xv.shape[1]}")
            Xv_s, dXv = _derivative(Xv, tv, p.differentiation, p.savgol_window, p.savgol_polyorder)
            src = "independent trajectory"
        else:
            tv, Xv_s, dXv, Xv = t[n_tr:], Xs[n_tr:], dX[n_tr:], X[n_tr:]
            src = f"last {p.holdout_fraction:.0%} of the trajectory"
        pred = theta(Xv_s) @ Xi
        r2s = [r2_score(dXv[:, j], pred[:, j]) for j in range(X.shape[1])]
        Ysim, ok = _simulate(lambda y: (theta(y[None]) @ Xi)[0], Xv[0], tv, float(np.max(np.abs(X)) + 1e-12))
        nr = _nrmse(Xv, Ysim)
        val_r2 = float(np.nanmin(r2s)) if len(r2s) else float("nan")
        passed = bool(np.isfinite(val_r2) and val_r2 >= p.min_validation_r2 and np.count_nonzero(Xi) > 0)
        result["validation"] = {"data": src, "derivative_r2": dict(zip(p.variables, r2s, strict=True)),
                                "min_derivative_r2": val_r2, "simulation_nrmse": nr, "simulation_completed": ok,
                                "passed": passed, "criterion": f"min derivative R^2 >= {p.min_validation_r2}"}
        result["strong_model"] = passed
        out = Out(result)
        out.check("model_found", np.count_nonzero(Xi) > 0, None, severity="warning")
        out.check("held_out_validation", passed, result["validation"], severity="warning")
        if "cross_check" in result:
            out.check("pysindy_numpy_agree", result["cross_check"]["same_support"], result["cross_check"], severity="warning")
        if not passed:
            out.warnings.append("No candidate model passed held-out validation: treat any equations as unsupported.")
        out.warnings.append("Discovered equations are candidates (library-limited, data-dependent), not established laws.")
        out.visualizations.append(viz.latex("Candidate equations", list(result["latex"].values())))
        td, *ys = downsample(tv, *Xv.T, *np.nan_to_num(Ysim).T)
        k = X.shape[1]
        series = {f"{v} (data)": ys[j] for j, v in enumerate(p.variables)} | {f"{v} (model)": ys[k + j] for j, v in enumerate(p.variables)}
        out.visualizations.append(viz.line("Held-out validation: data vs simulated candidate", td, series, "t", "state"))
        return out

    # ------------------------------------------------------------------ ensemble SINDy
    @algorithm("ensemble_sindy", inputs=EnsembleSINDyInputs, capabilities=["equation_discovery", "sparse_regression",
               "sindy", "uncertainty_quantification", "model_validation"],
               backend="numpy STLSQ over block-bootstrap / trajectory-bootstrap and noise-level resamples",
               references=["Fasel, Kutz, Brunton, Brunton 2022, Proc. R. Soc. A 478:20210904 (ensemble SINDy)"],
               complexity="O(n_models * n_samples * n_features^2 * iters)",
               assumptions=["Each resample is a plausible draw of the training data (stationary regime)",
                            "Inclusion frequency measures support stability under resampling, not posterior probability"])
    def ensemble_sindy(self, p: EnsembleSINDyInputs, ctx) -> Out:
        """Support stability of sparse ODE models: inclusion frequencies, coefficient spread, forward error."""
        t, X = self._traj(p)
        n = t.size
        lib = polynomial_library(p.variables, p.degree)
        rng = np.random.default_rng(ctx.seed if ctx.seed is not None else 0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        if p.trajectory_ids is not None:
            ids = np.asarray(p.trajectory_ids)
            if ids.shape != (n,):
                raise InputValidationError("trajectory_ids must have one entry per row")
            groups = [np.flatnonzero(ids == g) for g in np.unique(ids)]
            if len(groups) < 2:
                raise InputValidationError("trajectory resampling needs at least 2 trajectories")
        else:
            groups = None
        L = max(10, int(round(p.block_fraction * n)))
        if groups is None and L > n:
            raise InputValidationError("block longer than the trajectory")
        members, specs = [], []
        for m in range(p.n_models):
            lvl = float(p.noise_levels[m % len(p.noise_levels)])
            Xn = X + rng.normal(0, 1, X.shape) * sd * lvl if lvl > 0 else X
            if groups is None:
                start = int(rng.integers(0, n - L + 1))
                rows = [np.arange(start, start + L)]
                spec = {"block_start": start, "block_length": L}
            else:
                pick = rng.integers(0, len(groups), len(groups))
                rows = [groups[g] for g in pick]
                spec = {"trajectories": pick.tolist()}
            Th, dX = [], []
            half = (p.window if p.window % 2 else p.window + 1) // 2
            for r in rows:
                if r.size < 5:
                    continue
                if p.form == "weak":
                    cs = _centers(0, r.size, half, max(10, int(p.n_test_functions * r.size / n)))
                    if cs.size == 0:
                        continue
                    G, b = weak_system(t[r], Xn[r], lib, cs, half, p.power)
                    Th.append(G)
                    dX.append(b)
                else:
                    _, d = _derivative(Xn[r], t[r], "finite_difference", 0, 0)
                    Th.append(lib(Xn[r]))
                    dX.append(d)
            if not Th or sum(x.shape[0] for x in Th) < len(lib.names):
                raise InputValidationError("resampled blocks are too short for the library (lower window or degree, or "
                                           "raise block_fraction)")
            Xi = stlsq(np.vstack(Th), np.vstack(dX), p.threshold, p.alpha)
            members.append(Xi)
            specs.append({**spec, "noise_level": lvl})
        A = np.stack(members)  # members x features x states
        incl = (A != 0).mean(axis=0)
        names = lib.names
        inclusion = {v: dict(zip(names, incl[:, j].round(6).tolist(), strict=True)) for j, v in enumerate(p.variables)}
        coef = {}
        # effect size: typical contribution of a term relative to the derivative scale (finite differences, all rows)
        Th_fd = lib(X)
        _, dX_fd = _derivative(X, t, "finite_difference", 0, 0)
        rms_th = np.sqrt(np.mean(Th_fd ** 2, axis=0))
        rms_d = np.maximum(np.sqrt(np.mean(dX_fd ** 2, axis=0)), 1e-300)
        for j, v in enumerate(p.variables):
            coef[v] = {}
            for i, nm in enumerate(names):
                vals = A[:, i, j][A[:, i, j] != 0]
                if vals.size:
                    med = float(np.median(vals))
                    coef[v][nm] = {"median": med, "p05": float(np.quantile(vals, 0.05)),
                                   "p95": float(np.quantile(vals, 0.95)), "n_included": int(vals.size),
                                   "relative_contribution": float(abs(med) * rms_th[i] / rms_d[j])}
        support = incl >= p.inclusion_threshold
        if p.form == "weak":
            half = (p.window if p.window % 2 else p.window + 1) // 2
            Th_all, dX_all = weak_system(t, X, lib, _centers(0, n, half, p.n_test_functions), half, p.power)
        else:
            _, dX_all = _derivative(X, t, "finite_difference", 0, 0)
            Th_all = lib(X)
        Xc = np.zeros((len(names), X.shape[1]))
        for j in range(X.shape[1]):
            if support[:, j].any():
                Xc[support[:, j], j] = np.linalg.lstsq(Th_all[:, support[:, j]], dX_all[:, j], rcond=None)[0]
        consensus = _equation_strings(Xc, names, p.variables)
        res: dict[str, Any] = {"label": LABEL, "variables": p.variables, "feature_names": names,
                               "inclusion_frequency": inclusion, "coefficients": coef, "consensus_equations": consensus,
                               "consensus_support": {v: [nm for i, nm in enumerate(names) if support[i, j]]
                                                     for j, v in enumerate(p.variables)},
                               "inclusion_threshold": p.inclusion_threshold, "n_models": p.n_models, "form": p.form,
                               "resampling": "trajectory bootstrap" if groups is not None else f"contiguous blocks of {L} rows",
                               "noise_levels": p.noise_levels, "member_specs": specs[:50]}
        if p.t_validation is not None and p.X_validation is not None:
            tv, Xv = as_array(p.t_validation, "t_validation", 1), as_array(p.X_validation, "X_validation", 2)
            if Xv.shape[0] != tv.size or Xv.shape[1] != X.shape[1]:
                raise InputValidationError(f"X_validation must be {tv.size} x {X.shape[1]} (one row per t_validation "
                                           f"time, one column per state); got {Xv.shape[0]} x {Xv.shape[1]}")
            scale = float(np.max(np.abs(X)) + 1e-12)

            def fwd(Xi):
                Y, ok = _simulate(lambda y, Xi=Xi: (lib(y[None]) @ Xi)[0], Xv[0], tv, scale)
                return _nrmse(Xv, Y), ok

            cons_err, cons_ok = fwd(Xc)
            mem = [fwd(A[k]) for k in range(min(p.max_forward_members, len(members)))]
            errs = np.asarray([e for e, _ in mem], float)
            res["forward_error"] = {"data": "supplied validation trajectory (simulated from its first state)",
                                    "consensus_nrmse": cons_err, "consensus_completed": cons_ok,
                                    "member_nrmse_median": float(np.median(errs)) if errs.size else None,
                                    "member_nrmse_p95": float(np.quantile(errs[np.isfinite(errs)], 0.95))
                                    if np.isfinite(errs).any() else None,
                                    "members_completed": int(sum(ok for _, ok in mem)), "members_simulated": len(mem)}
        out = Out(res)
        unstable = {v: [nm for nm, f in inc.items() if 0.2 < f < 0.8] for v, inc in inclusion.items()}
        out.check("support_stable", not any(unstable.values()), unstable, severity="warning")
        out.warnings.append("Inclusion frequencies describe stability under resampling of this dataset; they are not "
                            "posterior probabilities and do not validate the library.")
        return out

    # ------------------------------------------------------------------ symbolic regression
    @algorithm("symbolic_regression", deterministic=False, inputs=SymRegInputs, capabilities=["symbolic_regression", "equation_discovery",
               "model_selection", "pareto_front"], backend="numpy (library + exhaustive subset OLS + STLSQ path), BIC/AIC",
               complexity="O(sum_k C(n_terms, k) * n * k^2)",
               assumptions=["y = sum of library terms + i.i.d. Gaussian noise", "Information criteria compare models fit to the same data"])
    def symbolic_regression(self, p: SymRegInputs, ctx) -> Out:
        """Sparse symbolic regression y = f(X) over a term library with Pareto front (complexity vs error) and BIC/AIC."""
        _check_names(p.variables)
        X = as_array(p.X, "X", 2)
        y = as_array(p.y, "y", 1)
        if X.shape != (y.size, len(p.variables)):
            raise InputValidationError("X must be (n_samples, n_variables) matching y")
        if ("log" in p.unary or "sqrt" in p.unary) and np.any(X <= 0):
            raise InputValidationError("log/sqrt terms require strictly positive inputs")
        if "inv" in p.unary and np.any(X == 0):
            raise InputValidationError("1/x terms require non-zero inputs")
        lib = polynomial_library(p.variables, p.degree, include_constant=False, extra_unary=tuple(p.unary))
        rng = ctx.rng()
        perm = rng.permutation(y.size)
        n_te = int(round(p.holdout_fraction * y.size))
        te, tr = perm[:n_te], perm[n_te:]
        Th = lib(X)
        if not np.all(np.isfinite(Th)):
            raise InputValidationError("library evaluation produced non-finite values")
        Tt, yt = Th[tr], y[tr]
        n = yt.size
        m = Th.shape[1]
        best_per_k: dict[int, dict[str, Any]] = {}
        evaluated = 0

        def score(cols: tuple[int, ...]) -> dict[str, Any]:
            A = np.column_stack([np.ones(n), Tt[:, cols]]) if cols else np.ones((n, 1))
            coef, *_ = np.linalg.lstsq(A, yt, rcond=None)
            rss = float(np.sum((yt - A @ coef) ** 2))
            k = A.shape[1] + 1
            ll_term = n * math.log(max(rss / n, 1e-300))
            return {"cols": cols, "coef": coef, "rss": rss, "bic": ll_term + k * math.log(n), "aic": ll_term + 2 * k}

        all_models = []
        for k in range(0, p.max_terms + 1):
            ctx.check_cancelled()
            n_comb = math.comb(m, k)
            if evaluated + n_comb > p.max_subsets:
                break
            for cols in itertools.combinations(range(m), k):
                s = score(cols)
                evaluated += 1
                all_models.append(s)
                if k not in best_per_k or s["rss"] < best_per_k[k]["rss"]:
                    best_per_k[k] = s
        exhaustive_k = max(best_per_k)
        # STLSQ path for larger supports
        path = []
        if exhaustive_k < p.max_terms:
            scale = Tt.std(axis=0) + 1e-300
            for thr in np.logspace(-4, 1, 30):
                xi = stlsq((Tt - Tt.mean(0)) / scale, yt - yt.mean(), thr, 1e-8)[:, 0]
                cols = tuple(np.flatnonzero(xi))
                if 0 < len(cols) <= p.max_terms and len(cols) > exhaustive_k:
                    s = score(cols)
                    path.append(s)
                    if len(cols) not in best_per_k or s["rss"] < best_per_k[len(cols)]["rss"]:
                        best_per_k[len(cols)] = s
        crit = p.criterion

        def expr(s: dict[str, Any]) -> str:
            parts = [f"{s['coef'][0]:.6g}"] + [f"{c:.6g}*{lib.names[j]}" for c, j in zip(s["coef"][1:], s["cols"], strict=True)]
            return " + ".join(parts).replace("+ -", "- ")

        def test_r2(s: dict[str, Any]) -> float:
            if not n_te:
                return float("nan")
            A = np.column_stack([np.ones(n_te), Th[te][:, s["cols"]]]) if s["cols"] else np.ones((n_te, 1))
            return r2_score(y[te], A @ s["coef"])

        front = []
        best_rss = float("inf")
        for k in sorted(best_per_k):
            s = best_per_k[k]
            if s["rss"] < best_rss * (1 - 1e-12):
                best_rss = s["rss"]
                front.append({"complexity": k, "expression": expr(s), "train_mse": s["rss"] / n, "bic": s["bic"], "aic": s["aic"],
                              "test_r2": test_r2(s)})
        cand = list(best_per_k.values())
        sel = min(cand, key=lambda s: s[crit])
        best_expr = expr(sel)
        sym = parse_expression(best_expr)
        A = np.column_stack([np.ones(n), Tt[:, sel["cols"]]]) if sel["cols"] else np.ones((n, 1))
        resid = yt - A @ sel["coef"]
        dof = max(1, n - A.shape[1])
        cov = (resid @ resid / dof) * np.linalg.pinv(A.T @ A)
        se = np.sqrt(np.maximum(np.diag(cov), 0))
        tq = stats.t.ppf(0.975, dof)
        r2_te = test_r2(sel)
        out = Out({"label": LABEL, "expression": best_expr, "sympy": str(sym), "latex": sp.latex(sym),
                   "selected_by": crit, "complexity": len(sel["cols"]), "pareto_front": front,
                   "terms": ["1", *[lib.names[j] for j in sel["cols"]]], "coefficients": sel["coef"],
                   "coefficient_ci95": [[float(c - tq * e), float(c + tq * e)] for c, e in zip(sel["coef"], se, strict=True)],
                   "n_library_terms": m, "subsets_evaluated": evaluated, "exhaustive_up_to_terms": exhaustive_k,
                   "validation": {"data": f"random {p.holdout_fraction:.0%} hold-out", "test_r2": r2_te,
                                  "passed": bool(np.isfinite(r2_te) and r2_te > 0.9)}})
        out.check("held_out_validation", out.outputs["validation"]["passed"], r2_te, severity="warning")
        out.warnings.append("Selected expression is a candidate within the library; other functional forms may fit equally well.")
        out.visualizations.append(viz.scatter("Pareto front", [f["complexity"] for f in front], [f["train_mse"] for f in front],
                                              name="best per complexity", xlabel="number of terms", ylabel="training MSE"))
        out.visualizations.append(viz.latex("Selected candidate", [f"y = {out.outputs['latex']}"]))
        return out

    @algorithm("pysr_regression", inputs=PySRInputs, capabilities=["symbolic_regression", "genetic_programming"],
               backend="PySR (Julia SymbolicRegression.jl)", requires=["pysr"], status=ImplementationStatus.OPTIONAL,
               deterministic=False)
    def pysr_regression(self, p: PySRInputs, ctx) -> Out:
        """Genetic-programming symbolic regression via PySR (requires pysr + Julia)."""
        from pysr import PySRRegressor  # pragma: no cover - optional dependency

        _check_names(p.variables)
        X, y = as_array(p.X, "X", 2), as_array(p.y, "y", 1)
        model = PySRRegressor(niterations=p.niterations, binary_operators=list(p.binary_operators),
                              unary_operators=list(p.unary_operators), maxsize=p.maxsize, random_state=ctx.seed or 0,
                              deterministic=True, parallelism="serial", progress=False)
        model.fit(X, y, variable_names=list(p.variables))
        eqs = model.equations_
        front = [{"complexity": int(r["complexity"]), "loss": float(r["loss"]), "equation": str(r["equation"])} for _, r in eqs.iterrows()]
        best = model.get_best()
        return Out({"label": LABEL, "best_equation": str(best["equation"]), "pareto_front": front})

    # ------------------------------------------------------------------ DMD / Koopman
    @algorithm("dmd", inputs=DMDInputs, capabilities=["dynamic_mode_decomposition", "modal_analysis", "forecasting"],
               backend="pydmd.DMD + numpy exact DMD cross-check", requires=["pydmd"],
               references=["Schmid 2010; Tu et al. 2014 (exact DMD)"], complexity="O(m n r)",
               assumptions=["Snapshots evolve (approximately) linearly: x_{k+1} = A x_k", "Uniform sampling dt"])
    def dmd(self, p: DMDInputs, ctx) -> Out:
        """Dynamic mode decomposition: eigenvalues, growth rates, frequencies, modes, reconstruction and forecast error."""
        S = as_array(p.snapshots, "snapshots", 2)
        n_t = S.shape[0]
        n_fit = n_t - int(round(p.holdout_fraction * n_t))
        if n_fit < 3:
            raise InputValidationError("need at least 3 snapshots for fitting")
        D = S[:n_fit].T  # features x time
        X1, X2 = D[:, :-1], D[:, 1:]
        U, s, Vh = np.linalg.svd(X1, full_matrices=False)
        if s[0] == 0:
            raise InputValidationError("the snapshots are all zero: there are no dynamics to decompose")
        r = p.rank or int(np.searchsorted(np.cumsum(s**2) / np.sum(s**2), p.energy) + 1)
        r = max(1, min(r, int(np.sum(s > s[0] * 1e-12))))
        Ur, sr, Vr = U[:, :r], s[:r], Vh[:r].conj().T
        Atil = Ur.conj().T @ X2 @ Vr / sr
        lam, W = np.linalg.eig(Atil)
        Phi = X2 @ Vr / sr @ W
        b = np.linalg.lstsq(Phi, D[:, 0], rcond=None)[0]
        eig_np = lam
        res: dict[str, Any] = {"label": LABEL, "rank": r, "singular_values": s[: min(50, s.size)]}
        if p.backend in ("pydmd", "both"):
            from pydmd import DMD

            d = DMD(svd_rank=r)
            d.fit(D)
            eig_pd = np.asarray(d.eigs)
            if p.backend == "pydmd":
                lam, Phi, b = eig_pd, np.asarray(d.modes), np.asarray(d.amplitudes)
            match = float(max(np.min(np.abs(eig_pd - e)) for e in eig_np)) if eig_np.size else 0.0
            res["cross_check"] = {"pydmd_eigenvalues": eig_pd, "max_eigenvalue_mismatch": match}
        omega = np.log(lam.astype(complex)) / p.dt
        order = np.argsort(-np.abs(b))
        lam, omega, Phi, b = lam[order], omega[order], Phi[:, order], b[order]

        def recon(k_idx: np.ndarray) -> np.ndarray:
            return np.real(Phi @ (b[:, None] * lam[:, None] ** k_idx[None, :]))

        R = recon(np.arange(n_fit))
        rec_err = float(np.linalg.norm(R - D) / max(np.linalg.norm(D), 1e-300))
        res.update({"eigenvalues": lam, "continuous_eigenvalues": omega, "growth_rates": omega.real,
                    "frequencies": omega.imag / (2 * np.pi), "amplitudes": np.abs(b), "modes_real": Phi.real[:, : min(r, 20)],
                    "modes_imag": Phi.imag[:, : min(r, 20)], "reconstruction_relative_error": rec_err,
                    "stable_modes": int(np.sum(np.abs(lam) <= 1 + 1e-9))})
        val: dict[str, Any] = {"data": "held-out future snapshots" if n_fit < n_t else "none (holdout_fraction=0)"}
        if n_fit < n_t:
            F = recon(np.arange(n_fit, n_t))
            val["forecast_relative_error"] = float(np.linalg.norm(F - S[n_fit:].T) / max(np.linalg.norm(S[n_fit:]), 1e-300))
            val["passed"] = val["forecast_relative_error"] < 0.1
        res["validation"] = val
        if p.forecast_initial_state is not None and p.forecast_times is not None:
            x0 = np.asarray(p.forecast_initial_state, float)
            if x0.shape != (S.shape[1],):
                raise InputValidationError(f"forecast_initial_state must have {S.shape[1]} values")
            tau = np.asarray(p.forecast_times, float)
            if np.any(tau < 0) or not np.all(np.isfinite(tau)):
                raise InputValidationError("forecast_times must be finite and >= 0 (time since the origin)")
            b0 = np.linalg.lstsq(Phi, x0.astype(complex), rcond=None)[0]
            F = np.real(Phi @ (b0[:, None] * np.exp(omega[:, None] * tau[None, :])))
            res["forecast"] = {"times": tau, "states": F.T, "origin_residual": float(np.linalg.norm(np.real(Phi @ b0) - x0)),
                               "method": "continuous-time modes exp(omega * t) from the projected origin state; "
                                         "fitted on all supplied snapshots"}
            out_ok = bool(np.all(np.isfinite(F)))
            res["forecast"]["finite"] = out_ok
        out = Out(res)
        if "cross_check" in res:
            out.check("pydmd_numpy_agree", res["cross_check"]["max_eigenvalue_mismatch"] < 1e-6, res["cross_check"]["max_eigenvalue_mismatch"],
                      severity="warning")
        out.check("reconstruction_accurate", rec_err < 0.05, rec_err, severity="warning")
        out.visualizations.append(viz.scatter("DMD eigenvalues", lam.real, lam.imag, name="λ", xlabel="Re", ylabel="Im"))
        return out

    @algorithm("koopman_edmd", inputs=EDMDInputs, capabilities=["koopman_operator", "edmd", "forecasting"],
               backend="numpy EDMD with polynomial dictionary", references=["Williams, Kevrekidis, Rowley 2015"],
               assumptions=["The dictionary approximately spans a Koopman-invariant subspace", "Uniform sampling"])
    def koopman_edmd(self, p: EDMDInputs, ctx) -> Out:
        """Extended DMD: finite-dimensional Koopman approximation on a polynomial dictionary; eigenvalues and forecasts."""
        t, X = self._traj(p)
        dts = np.diff(t)
        if not np.allclose(dts, dts[0], rtol=1e-6):
            raise InputValidationError("EDMD requires uniform sampling")
        dt = float(dts[0])
        lib = polynomial_library(p.variables, p.degree)
        n_tr = int(t.size * (1 - p.holdout_fraction))
        Psi = lib(X)
        PX, PY = Psi[: n_tr - 1], Psi[1:n_tr]
        U, s, Vh = np.linalg.svd(PX, full_matrices=False)
        r = p.rank or int(np.sum(s > s[0] * 1e-10))
        pinv = (Vh[:r].T / s[:r]) @ U[:, :r].T
        K = pinv @ PY  # Psi(x_{k+1}) ≈ Psi(x_k) K
        lam, V = np.linalg.eig(K)
        order = np.argsort(-np.abs(lam))
        lam, V = lam[order], V[:, order]
        cont = np.log(lam.astype(complex)) / dt
        idx = [lib.names.index(v) for v in p.variables]
        # multi-step forecast on held-out
        z = Psi[n_tr - 1]
        preds = []
        for _ in range(t.size - n_tr):
            z = z @ K
            preds.append(z[idx])
        P = np.array(preds).reshape(-1, len(idx))
        Xv = X[n_tr:]
        nr = _nrmse(Xv, P) if len(P) else float("nan")
        one_step = float(np.linalg.norm(PX @ K - PY) / max(np.linalg.norm(PY), 1e-300))
        eigfun = [{"eigenvalue": {"real": float(lv.real), "imag": float(lv.imag)},
                   "continuous": {"real": float(c.real), "imag": float(c.imag)},
                   "eigenfunction": " + ".join(f"({complex(v).real:.4g}{complex(v).imag:+.4g}j)*{nm}" for v, nm in zip(V[:, i], lib.names, strict=True)
                                               if abs(v) > 1e-6 * np.abs(V[:, i]).max())}
                  for i, (lv, c) in enumerate(zip(lam, cont, strict=True))]
        out = Out({"label": LABEL, "dictionary": lib.names, "koopman_matrix": K, "eigenvalues": lam, "continuous_eigenvalues": cont,
                   "eigenfunctions": eigfun[:30], "one_step_relative_residual": one_step,
                   "validation": {"data": f"last {p.holdout_fraction:.0%} (multi-step forecast)", "forecast_nrmse": nr,
                                  "passed": bool(np.isfinite(nr) and nr < 0.1)}})
        out.check("held_out_forecast", out.outputs["validation"]["passed"], nr, severity="warning")
        return out

    # ------------------------------------------------------------------ invariants
    @algorithm("conservation_laws", inputs=ConservationInputs, capabilities=["conservation_law_discovery", "invariant_discovery"],
               backend="numpy SVD null space of library time-derivatives",
               assumptions=["Invariants are (sparse) linear combinations of library functions", "Trajectories are smooth"])
    def conservation_laws(self, p: ConservationInputs, ctx) -> Out:
        """Find candidate conserved quantities I(x) = Θ(x)c with dI/dt ≈ 0 (SVD null space), tested on held-out trajectories."""
        _check_names(p.variables)
        lib = polynomial_library(p.variables, p.degree, include_constant=False, include_trig=p.include_trig)

        def load(trs: list[dict[str, Any]]) -> list[tuple[np.ndarray, np.ndarray]]:
            res = []
            for i, tr in enumerate(trs):
                if set(tr) - {"t", "X"}:
                    raise InputValidationError(f"trajectory {i}: only keys 't' and 'X' are allowed")
                t, X = as_array(tr.get("t"), f"trajectories[{i}].t", 1), as_array(tr.get("X"), f"trajectories[{i}].X", 2)
                if X.shape != (t.size, len(p.variables)) or t.size < 5:
                    raise InputValidationError(f"trajectory {i}: X must be (len(t) >= 5, n_variables)")
                res.append((t, X))
            return res

        trs = load(p.trajectories)
        Ths, dThs = [], []
        for t, X in trs:
            Th = lib(X)
            Ths.append(Th)
            dThs.append(np.gradient(Th, t, axis=0, edge_order=2))
        Th, dTh = np.vstack(Ths), np.vstack(dThs)
        scale = Th.std(axis=0)
        keep = scale > 1e-12
        D = np.where(keep, scale, 1.0)
        M = dTh[:, keep] / D[keep]
        U, s, Vh = np.linalg.svd(M, full_matrices=False)
        ratios = s / s[0] if s[0] > 0 else s
        cands = []
        for i in np.argsort(ratios)[: p.max_candidates]:
            if ratios[i] > p.tolerance:
                continue
            c = np.zeros(len(lib.names))
            c[keep] = Vh[i] / D[keep]
            c /= c[np.argmax(np.abs(c))]
            c[np.abs(c) < p.sparsify * np.abs(c).max()] = 0
            expr = " + ".join(f"{v:.6g}*{nm}" for v, nm in zip(c, lib.names, strict=True) if v != 0).replace("+ -", "- ")

            def variation(pairs: list[tuple[np.ndarray, np.ndarray]], c=c) -> float:
                vals = []
                for _, Xv in pairs:
                    T = lib(Xv)
                    inv = T @ c
                    terms = np.mean([np.std(T[:, j] * c[j]) for j in np.flatnonzero(c)]) if np.any(c) else 1.0
                    vals.append(float(np.std(inv) / max(terms, 1e-300)))
                return float(max(vals))

            cand = {"expression": expr, "latex": sp.latex(parse_expression(expr)), "singular_value_ratio": float(ratios[i]),
                    "coefficients": dict(zip(lib.names, c.tolist(), strict=True)), "relative_variation_train": variation(trs)}
            if p.validation_trajectories:
                cand["relative_variation_validation"] = variation(load(p.validation_trajectories))
                cand["validated"] = cand["relative_variation_validation"] < 10 * p.tolerance + 1e-2
            cands.append(cand)
        out = Out({"label": LABEL, "library": lib.names, "singular_value_ratios": ratios, "candidates": cands,
                   "n_candidates": len(cands),
                   "validation": {"data": "independent trajectories" if p.validation_trajectories else "none supplied",
                                  "passed": bool(cands) and all(c.get("validated", False) for c in cands) if p.validation_trajectories else None}})
        if not cands:
            out.warnings.append("No candidate invariant below the tolerance.")
        if not p.validation_trajectories:
            out.warnings.append("No validation trajectories given: invariants are untested on independent data.")
        out.warnings.append("A quantity constant along the sampled trajectories may still fail elsewhere in state space.")
        out.visualizations.append(viz.bar("Singular-value ratios (small = candidate invariant)", list(range(len(ratios))), ratios, "ratio"))
        return out

    # ------------------------------------------------------------------ dimensional analysis
    @algorithm("buckingham_pi", inputs=BuckinghamInputs, capabilities=["dimensional_analysis", "buckingham_pi"],
               backend="sympy exact rational nullspace", references=["Buckingham 1914"],
               assumptions=["The list of variables is complete for the phenomenon"])
    def buckingham_pi(self, p: BuckinghamInputs, ctx) -> Out:
        """Buckingham Pi theorem: dimensionless groups from the exact rational null space of the dimension matrix."""
        base_all = ["M", "L", "T", "K", "A", "N", "J"]
        names = list(p.variables)
        _check_names(names)
        dims: dict[str, dict[str, sp.Rational]] = {}
        for v, d in p.variables.items():
            if isinstance(d, str):
                if d.strip() in ("1", ""):
                    dims[v] = {}
                    continue
                e = parse_expression(d, allowed_symbols=base_all)
                pw: dict[str, sp.Rational] = {}
                for fac in sp.Mul.make_args(e):
                    bse, ex = fac.as_base_exp()
                    if fac == 1:
                        continue
                    if not isinstance(bse, sp.Symbol) or not ex.is_rational:
                        raise InputValidationError(f"cannot interpret dimensions of {v}: {d!r} (use products/powers of M L T K A N J)")
                    pw[str(bse)] = pw.get(str(bse), 0) + sp.Rational(ex)
                dims[v] = pw
            else:
                if set(d) - set(base_all):
                    raise InputValidationError(f"unknown base dimension in {v}: {sorted(set(d) - set(base_all))}")
                dims[v] = {k: sp.nsimplify(x, rational=True) for k, x in d.items()}
        base = [b for b in base_all if any(dims[v].get(b, 0) != 0 for v in names)]
        order = names[:]
        if p.target:
            if p.target not in names:
                raise InputValidationError("target must be one of the variables")
            order.remove(p.target)
            order.append(p.target)
        Dm = sp.Matrix([[dims[v].get(b, 0) for v in order] for b in base]) if base else sp.zeros(1, len(order))
        rank = Dm.rank()
        ns = Dm.nullspace()
        groups = []
        for vec in ns:
            vec = list(vec)
            if p.target:
                ti = order.index(p.target)
                if vec[ti] != 0:
                    vec = [x / vec[ti] for x in vec]
            else:
                den = sp.ilcm(*[sp.fraction(x)[1] for x in vec if x != 0])
                vec = [x * den for x in vec]
                nz = next(x for x in vec if x != 0)
                if nz < 0:
                    vec = [-x for x in vec]
            ex = {v: vec[i] for i, v in enumerate(order) if vec[i] != 0}
            expr = sp.Mul(*[sp.Symbol(v, positive=True) ** e for v, e in ex.items()])
            groups.append({"exponents": {k: str(e) for k, e in ex.items()}, "exponents_float": {k: float(e) for k, e in ex.items()},
                           "expression": str(expr), "latex": sp.latex(expr), "contains_target": bool(p.target in ex) if p.target else None})
        # verify dimensionless
        ok = all(all(sum(dims[v].get(b, 0) * sp.Rational(g["exponents"][v]) for v in g["exponents"]) == 0 for b in base) for g in groups)
        relation = None
        if p.target:
            tg = [g for g in groups if g["contains_target"]]
            others = [g["expression"] for g in groups if not g["contains_target"]]
            if len(tg) == 1:
                relation = f"{tg[0]['expression']} = Phi({', '.join(others)})" if others else f"{tg[0]['expression']} = constant"
        out = Out({"base_dimensions": base, "dimension_matrix": [[str(x) for x in row] for row in Dm.tolist()],
                   "variable_order": order, "rank": int(rank), "n_groups": len(groups), "groups": groups, "relation": relation,
                   "validation": {"groups_dimensionless": ok, "pi_theorem_count": len(groups) == len(names) - rank}})
        out.check("groups_dimensionless", ok, None)
        out.check("pi_theorem_count", len(groups) == len(names) - rank, None)
        if relation:
            out.visualizations.append(viz.latex("Dimensionless relation", [g["latex"] for g in groups]))
        out.assumptions.append("Dimensional analysis constrains the form of a relation; the function Phi must be determined empirically.")
        return out

    @algorithm("scaling_law", deterministic=False, inputs=ScalingInputs, capabilities=["scaling_law_discovery", "power_law_fit", "allometry"],
               backend="OLS in log space (numpy/scipy)",
               assumptions=["Multiplicative log-normal errors", "Power-law form holds over the sampled range"])
    def scaling_law(self, p: ScalingInputs, ctx) -> Out:
        """Fit y = C * prod x_i^a_i by OLS in log space with confidence intervals and held-out validation."""
        _check_names(p.variables)
        X, y = as_array(p.X, "X", 2), as_array(p.y, "y", 1)
        if X.shape != (y.size, len(p.variables)):
            raise InputValidationError("X must be (n_samples, n_variables) matching y")
        if np.any(X <= 0) or np.any(y <= 0):
            raise InputValidationError("power-law fitting in log space requires strictly positive data")
        rng = ctx.rng()
        perm = rng.permutation(y.size)
        n_te = int(round(p.holdout_fraction * y.size))
        te, tr = perm[:n_te], perm[n_te:]
        A = np.column_stack([np.ones(y.size), np.log(X)])
        ly = np.log(y)
        coef, *_ = np.linalg.lstsq(A[tr], ly[tr], rcond=None)
        resid = ly[tr] - A[tr] @ coef
        dof = tr.size - A.shape[1]
        if dof <= 0:
            raise InputValidationError("not enough samples for the number of exponents")
        s2 = float(resid @ resid / dof)
        se = np.sqrt(np.diag(s2 * np.linalg.inv(A[tr].T @ A[tr])))
        tq = stats.t.ppf(0.5 + p.level / 2, dof)
        r2 = r2_score(ly[tr], A[tr] @ coef)
        exps = {v: float(coef[i + 1]) for i, v in enumerate(p.variables)}
        ci = {v: [float(coef[i + 1] - tq * se[i + 1]), float(coef[i + 1] + tq * se[i + 1])] for i, v in enumerate(p.variables)}
        expr = f"{math.exp(coef[0]):.6g}*" + "*".join(f"{v}^{exps[v]:.4g}" for v in p.variables)
        o: dict[str, Any] = {"label": LABEL, "prefactor": float(math.exp(coef[0])), "exponents": exps, "exponent_ci": ci,
                             "level": p.level, "r2_log": r2, "expression": expr, "residual_std_log": math.sqrt(s2)}
        if n_te:
            r2te = r2_score(ly[te], A[te] @ coef)
            o["validation"] = {"data": f"random {p.holdout_fraction:.0%} hold-out", "test_r2_log": r2te, "passed": r2te > 0.9}
        else:
            o["validation"] = {"data": "none", "passed": None}
        if p.expected_exponents:
            o["expected_comparison"] = {v: {"expected": e, "estimate": exps.get(v), "within_ci": ci[v][0] <= e <= ci[v][1]}
                                        for v, e in p.expected_exponents.items() if v in exps}
        out = Out(o)
        for v in p.variables:
            out.uncertainty.append(UncertaintyEstimate(quantity=f"exponent_{v}", estimate=exps[v], lower=ci[v][0], upper=ci[v][1],
                                                       level=p.level, kind="confidence_interval", source="parameter",
                                                       method="OLS on log-transformed data",
                                                       interpretation="Assumes i.i.d. Gaussian errors in log space."))
        if len(p.variables) == 1:
            out.visualizations.append(viz.scatter("log-log scaling", np.log(X[:, 0]), ly, xlabel=f"log {p.variables[0]}", ylabel="log y"))
        return out

    # ------------------------------------------------------------------ latent dynamics
    @algorithm("latent_sindy", inputs=LatentInputs, capabilities=["latent_dynamics_discovery", "dimensionality_reduction",
               "equation_discovery"], backend="numpy SVD/PCA + numpy STLSQ",
               assumptions=["Dynamics lie near a low-dimensional linear subspace", "Latent dynamics are sparse in polynomials"])
    def latent_sindy(self, p: LatentInputs, ctx) -> Out:
        """Reduce high-dimensional snapshots with PCA, then discover sparse latent ODEs (SINDy) and validate on held-out data."""
        t = as_array(p.t, "t", 1)
        X = as_array(p.X, "X", 2)
        if X.shape[0] != t.size:
            raise InputValidationError("X rows must match t")
        n_tr = int(t.size * (1 - p.holdout_fraction))
        mu = X[:n_tr].mean(0)
        U, s, Vh = np.linalg.svd(X[:n_tr] - mu, full_matrices=False)
        ev = s**2 / np.sum(s**2)
        r = p.n_components or int(np.searchsorted(np.cumsum(ev), p.energy) + 1)
        r = min(r, 10, len(s))
        Z = (X - mu) @ Vh[:r].T
        names = [f"z{i + 1}" for i in range(r)]
        lib = polynomial_library(names, p.degree)
        dZ = np.gradient(Z, t, axis=0, edge_order=2)
        Xi = stlsq(lib(Z[:n_tr]), dZ[:n_tr], p.threshold)
        eqs = _equation_strings(Xi, lib.names, names)
        tv = t[n_tr:]
        Zsim, ok = _simulate(lambda z: (lib(z[None]) @ Xi)[0], Z[n_tr], tv, float(np.max(np.abs(Z)) + 1e-12))
        Xrec = Zsim @ Vh[:r] + mu
        nr_lat = _nrmse(Z[n_tr:], Zsim)
        nr_full = _nrmse(X[n_tr:], Xrec)
        out = Out({"label": LABEL, "n_components": r, "explained_variance_ratio": ev[: max(r, min(10, ev.size))],
                   "projection_error": float(np.linalg.norm((X - mu) - Z @ Vh[:r]) / max(np.linalg.norm(X - mu), 1e-300)),
                   "latent_equations": eqs, "latex": _latex(eqs), "components": Vh[:r],
                   "validation": {"data": f"last {p.holdout_fraction:.0%}", "latent_nrmse": nr_lat, "full_state_nrmse": nr_full,
                                  "simulation_completed": ok, "passed": bool(ok and nr_lat < 0.2)}})
        out.check("held_out_validation", out.outputs["validation"]["passed"], nr_lat, severity="warning")
        out.warnings.append("Latent coordinates are PCA components; their equations are candidates and need not have physical meaning.")
        return out

    # ------------------------------------------------------------------ hidden variables
    @algorithm("hidden_variable_test", inputs=HiddenInputs, capabilities=["hidden_variable_detection", "delay_embedding",
               "false_nearest_neighbors"], backend="numpy (delay-augmented regression + false nearest neighbours)",
               assumptions=["HEURISTIC: improvement from delays or embedding dimension > observed dimension suggests, but does "
                            "not prove, unobserved state variables"])
    def hidden_variable_test(self, p: HiddenInputs, ctx) -> Out:
        """Heuristic check for unobserved state: delay-augmented prediction gain and false-nearest-neighbour dimension."""
        t, X = self._traj(p)
        n, d = X.shape
        tau = p.delay
        if n < 10 * (tau + 1):
            raise InputValidationError("series too short for the chosen delay")
        dX = np.gradient(X, t, axis=0, edge_order=2)
        lib = polynomial_library(p.variables, p.degree)
        idx = np.arange(tau, n)
        half = idx.size // 2
        a, b = idx[:half], idx[half:]

        def fit_eval(F: np.ndarray) -> float:
            coef, *_ = np.linalg.lstsq(F[a - tau], dX[a], rcond=None)
            pred = F[b - tau] @ coef
            return float(np.mean([r2_score(dX[b, j], pred[:, j]) for j in range(d)]))

        F0 = lib(X[idx])
        delayed = [f"{v}_lag" for v in p.variables]
        lib_aug = polynomial_library(p.variables + delayed, p.degree)
        F1 = lib_aug(np.hstack([X[idx], X[idx - tau]]))
        r2_0, r2_1 = fit_eval(F0), fit_eval(F1)
        # false nearest neighbours on the first variable's delay embedding (Kennel et al. 1992)
        x = (X[:, 0] - X[:, 0].mean()) / (X[:, 0].std() + 1e-300)
        fnn = []
        from scipy.spatial import cKDTree

        for m in range(1, p.max_embedding_dim + 1):
            ctx.check_cancelled()
            N = n - m * tau
            if N < 20:
                break
            E = np.column_stack([x[i * tau: i * tau + N] for i in range(m)])
            nxt = x[m * tau: m * tau + N]
            tree = cKDTree(E)
            dist, j = tree.query(E, k=2)
            dd, jj = dist[:, 1], j[:, 1]
            valid = dd > 0
            ratio = np.abs(nxt - nxt[jj])[valid] / dd[valid]
            fnn.append(float(np.mean(ratio > 10.0)))
        emb = next((i + 1 for i, f in enumerate(fnn) if f < 0.05), None)
        gain = r2_1 - r2_0
        indicated = bool((gain > 0.05 and r2_0 < 0.95) or (emb is not None and d == 1 and emb > d))
        out = Out({"label": "heuristic", "r2_observed_only": r2_0, "r2_with_delays": r2_1, "delay_gain": gain,
                   "fnn_fraction_by_dimension": fnn, "fnn_embedding_dimension_first_variable": emb, "observed_dimension": d,
                   "hidden_state_indicated": indicated,
                   "interpretation": ("Observed variables alone predict their own derivatives poorly and delays help, or the "
                                      "embedding dimension exceeds the observed dimension: an unobserved state is plausible."
                                      if indicated else "No evidence of a hidden state from these heuristics.")})
        out.warnings.append("Heuristic only: noise, non-autonomous forcing or an inadequate library can mimic hidden variables.")
        out.visualizations.append(viz.line("False nearest neighbours", list(range(1, len(fnn) + 1)), {"FNN fraction": fnn},
                                           "embedding dimension", "fraction", mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ model comparison
    @algorithm("model_comparison", inputs=ComparisonInputs, capabilities=["model_comparison", "model_selection",
               "simulation_validation", "parameter_estimation"],
               backend="scipy least_squares (derivative matching) + AIC/BIC + solve_ivp out-of-sample simulation",
               assumptions=["Gaussian i.i.d. derivative residuals for AIC/BIC", "Models are autonomous ODEs"])
    def model_comparison(self, p: ComparisonInputs, ctx) -> Out:
        """Compare candidate ODE models by AIC/BIC on training data and by simulation error on held-out data."""
        from scipy.optimize import least_squares

        t, X = self._traj(p)
        n_tr = int(t.size * (1 - p.holdout_fraction))
        Xs, dX = _derivative(X, t, p.differentiation, p.savgol_window, 3)
        rows = []
        for mdl in p.models:
            ctx.check_cancelled()
            pnames = list(mdl.parameters)
            missing = set(p.variables) - set(mdl.equations)
            if missing:
                raise InputValidationError(f"model {mdl.name}: missing equations for {sorted(missing)}")
            args = [*p.variables, *pnames]
            fns = [compile_numeric(parse_expression(mdl.equations[v], args), args) for v in p.variables]

            def rhs_all(Z: np.ndarray, theta: np.ndarray, fns=fns) -> np.ndarray:
                cols = [np.broadcast_to(np.asarray(f(*Z.T, *theta), float), (Z.shape[0],)) for f in fns]
                return np.column_stack(cols)

            theta0 = np.array([mdl.parameters[k] for k in pnames], float)
            if mdl.fit_parameters and pnames:
                res = least_squares(lambda th, fns=fns: (rhs_all(Xs[:n_tr], th, fns) - dX[:n_tr]).ravel(), theta0)
                theta = res.x
            else:
                theta = theta0
            resid = (rhs_all(Xs[:n_tr], theta) - dX[:n_tr]).ravel()
            N = resid.size
            rss = float(resid @ resid)
            k = len(pnames) if mdl.fit_parameters else 0
            ll = N * math.log(max(rss / N, 1e-300))
            Ysim, ok = _simulate(lambda y, th=theta, fns=fns: rhs_all(y[None], th, fns)[0], X[n_tr], t[n_tr:],
                                 float(np.max(np.abs(X)) + 1e-12))
            rows.append({"name": mdl.name, "parameters": dict(zip(pnames, theta.tolist(), strict=True)), "n_fitted_parameters": k,
                         "rss_derivative": rss, "aic": ll + 2 * k, "bic": ll + k * math.log(N),
                         "validation_simulation_nrmse": _nrmse(X[n_tr:], Ysim), "simulation_completed": ok})
        best_bic = min(r["bic"] for r in rows)
        best_aic = min(r["aic"] for r in rows)
        for r in rows:
            r["delta_bic"] = r["bic"] - best_bic
            r["delta_aic"] = r["aic"] - best_aic
        w = np.exp(-0.5 * np.array([r["delta_aic"] for r in rows]))
        for r, wi in zip(rows, w / w.sum(), strict=True):
            r["akaike_weight"] = float(wi)
        rank = sorted(rows, key=lambda r: r["bic"])
        best_val = min(rows, key=lambda r: r["validation_simulation_nrmse"])
        out = Out({"label": LABEL, "models": rank, "best_by_bic": rank[0]["name"], "best_by_validation": best_val["name"],
                   "agreement": rank[0]["name"] == best_val["name"],
                   "validation": {"data": f"last {p.holdout_fraction:.0%} simulated from its first state",
                                  "best_nrmse": best_val["validation_simulation_nrmse"]}})
        if not out.outputs["agreement"]:
            out.warnings.append("Information criteria and out-of-sample simulation disagree on the best model.")
        out.visualizations.append(viz.bar("ΔBIC", [r["name"] for r in rank], [r["delta_bic"] for r in rank], "ΔBIC"))
        out.visualizations.append(viz.table("Model comparison", ["model", "ΔBIC", "ΔAIC", "Akaike weight", "validation NRMSE"],
                                            [[r["name"], r["delta_bic"], r["delta_aic"], r["akaike_weight"], r["validation_simulation_nrmse"]] for r in rank]))
        return out

    # ------------------------------------------------------------------ hypothesis generation
    # ------------------------------------------------------------------ weak-form SINDy
    @algorithm("weak_sindy", inputs=WeakSINDyInputs, capabilities=["equation_discovery", "sparse_regression", "sindy",
               "weak_form", "noise_robust", "model_validation"], backend="numpy (Galerkin weak form + STLSQ)",
               references=["Messenger & Bortz 2021, Multiscale Model. Simul. 19:1474 (Weak SINDy)",
                           "Brunton, Proctor, Kutz 2016, PNAS 113:3932"],
               complexity="O(K * window * n_features + K * n_features^2)",
               assumptions=["Dynamics are autonomous and sparse in the candidate library",
                            "Noise is additive and roughly zero-mean, so integrals against smooth test functions average it"])
    def weak_sindy(self, p: WeakSINDyInputs, ctx) -> Out:
        """SINDy in weak form: regress -int phi' x on int phi Theta(x) over compactly supported test functions."""
        t, X = self._traj(p)
        n = t.size
        n_tr = int(n * (1 - p.holdout_fraction))
        half = (p.window if p.window % 2 else p.window + 1) // 2
        lib = polynomial_library(p.variables, p.degree, include_trig=p.include_trig)
        c_tr = _centers(0, n_tr, half, p.n_test_functions)
        c_va = _centers(n_tr, n, half, max(10, int(p.n_test_functions * p.holdout_fraction)))
        if c_tr.size < len(lib.names):
            raise InputValidationError(f"only {c_tr.size} test functions fit in the training data for {len(lib.names)} "
                                       "library terms: lower window or degree, or supply more samples")
        G, b = weak_system(t, X, lib, c_tr, half, p.power)
        Xi = stlsq(G, b, p.threshold, p.alpha, p.max_iter)
        eqs = _equation_strings(Xi, lib.names, p.variables)
        result: dict[str, Any] = {"label": LABEL, "variables": p.variables, "backend": "numpy weak form",
                                  "equations": eqs, "sympy": _sympy_forms(eqs), "latex": _latex(eqs),
                                  "feature_names": lib.names,
                                  "coefficients": {v: dict(zip(lib.names, Xi[:, j].tolist(), strict=True))
                                                   for j, v in enumerate(p.variables)},
                                  "n_active_terms": int(np.count_nonzero(Xi)), "n_test_functions": int(c_tr.size),
                                  "window_samples": 2 * half + 1, "threshold": p.threshold}
        val: dict[str, Any] = {"data": f"last {p.holdout_fraction:.0%} of the trajectory"}
        if c_va.size:
            Gv, bv = weak_system(t, X, lib, c_va, half, p.power)
            pred = Gv @ Xi
            r2s = [r2_score(bv[:, j], pred[:, j]) for j in range(X.shape[1])]
            val["weak_r2"] = dict(zip(p.variables, r2s, strict=True))
            val["min_weak_r2"] = float(np.nanmin(r2s))
        else:
            val["min_weak_r2"] = float("nan")
            val["note"] = "holdout too short for one test function"
        tv, Xv = t[n_tr:], X[n_tr:]
        x0 = np.mean(X[n_tr:n_tr + 3], axis=0)  # a short average, so the start point is not a single noisy sample
        Ysim, ok = _simulate(lambda y: (lib(y[None]) @ Xi)[0], x0, tv, float(np.max(np.abs(X)) + 1e-12))
        val.update({"simulation_nrmse": _nrmse(Xv, Ysim), "simulation_completed": ok})
        passed = bool(np.isfinite(val["min_weak_r2"]) and val["min_weak_r2"] >= p.min_validation_r2 and np.count_nonzero(Xi))
        val.update({"passed": passed, "criterion": f"min held-out weak-form R^2 >= {p.min_validation_r2}"})
        result["validation"] = val
        result["strong_model"] = passed
        out = Out(result)
        out.check("model_found", np.count_nonzero(Xi) > 0, None, severity="warning")
        out.check("held_out_validation", passed, val, severity="warning")
        if not passed:
            out.warnings.append("No candidate model passed held-out validation: treat any equations as unsupported.")
        out.warnings.append("Discovered equations are candidates (library-limited, data-dependent), not established laws.")
        out.visualizations.append(viz.latex("Candidate equations (weak SINDy)", list(result["latex"].values())))
        td, *ys = downsample(tv, *Xv.T, *np.nan_to_num(Ysim).T)
        k = X.shape[1]
        series = ({f"{v} (data)": ys[j] for j, v in enumerate(p.variables)}
                  | {f"{v} (model)": ys[k + j] for j, v in enumerate(p.variables)})
        out.visualizations.append(viz.line("Held-out validation: data vs simulated candidate", td, series, "t", "state"))
        return out

    # ------------------------------------------------------------------ delay-embedding (Hankel) DMD
    @algorithm("hankel_dmd", inputs=HankelDMDInputs, capabilities=["delay_embedding", "dynamic_mode_decomposition",
               "koopman_operator", "spectral_analysis", "forecasting"], backend="numpy exact DMD on a Hankel matrix",
               references=["Arbabi & Mezic 2017, SIAM J. Appl. Dyn. Syst. 16:2096 (Hankel DMD)",
                           "Tu et al. 2014, J. Comput. Dyn. 1:391 (exact DMD)"],
               complexity="O(delays * d * n * r)",
               assumptions=["Uniform sampling", "The observable lies (approximately) in a finite Koopman-invariant subspace "
                            "spanned by the delay coordinates"])
    def hankel_dmd(self, p: HankelDMDInputs, ctx) -> Out:
        """Koopman eigenvalues and forecasts from delay coordinates of measured observables (no full state needed)."""
        t = as_array(p.t, "t", 1)
        Y = as_array(p.y, "y", 1 if p.y and not isinstance(p.y[0], list) else 2)
        Y = Y.reshape(-1, 1) if Y.ndim == 1 else Y
        if Y.shape[0] != t.size:
            raise InputValidationError("y must have one row per time")
        dt = np.diff(t)
        if np.any(dt <= 0) or not np.allclose(dt, dt[0], rtol=1e-6):
            raise InputValidationError("t must be uniform and increasing")
        h = float(dt[0])
        n = t.size
        n_fit = n - int(round(p.holdout_fraction * n))
        if n_fit - p.delays < 3:
            raise InputValidationError("not enough samples for this many delays")
        d = Y.shape[1]

        def hankel(Z: np.ndarray) -> np.ndarray:
            cols = Z.shape[0] - p.delays + 1
            return np.vstack([Z[i:i + cols].T for i in range(p.delays)])  # (delays*d) x cols

        H = hankel(Y[:n_fit])
        X1, X2 = H[:, :-1], H[:, 1:]
        U, s, Vh = np.linalg.svd(X1, full_matrices=False)
        r = p.rank or int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), p.energy) + 1)
        r = max(1, min(r, int(np.sum(s > s[0] * 1e-12))))
        Ur, sr, Vr = U[:, :r], s[:r], Vh[:r].conj().T
        lam, W = np.linalg.eig(Ur.conj().T @ X2 @ Vr / sr)
        Phi = X2 @ Vr / sr @ W
        b = np.linalg.lstsq(Phi, H[:, 0], rcond=None)[0]
        order = np.argsort(-np.abs(b))
        lam, Phi, b = lam[order], Phi[:, order], b[order]
        omega = np.log(lam.astype(complex)) / h

        def series(k_idx: np.ndarray) -> np.ndarray:  # first block of the Hankel state = the observables at step k
            return np.real(Phi[:d] @ (b[:, None] * lam[:, None] ** k_idx[None, :])).T

        R = series(np.arange(n_fit))
        rec = float(np.linalg.norm(R - Y[:n_fit]) / max(np.linalg.norm(Y[:n_fit]), 1e-300))
        res: dict[str, Any] = {"label": LABEL, "rank": r, "delays": p.delays, "singular_values": s[: min(50, s.size)],
                               "eigenvalues": lam, "continuous_eigenvalues": omega, "growth_rates": omega.real,
                               "frequencies_hz": omega.imag / (2 * np.pi), "amplitudes": np.abs(b),
                               "reconstruction_relative_error": rec}
        val: dict[str, Any] = {"data": "held-out future samples" if n_fit < n else "none (holdout_fraction=0)"}
        if n_fit < n:
            F = series(np.arange(n_fit, n))
            val["forecast_relative_error"] = float(np.linalg.norm(F - Y[n_fit:]) / max(np.linalg.norm(Y[n_fit:]), 1e-300))
            val["passed"] = val["forecast_relative_error"] < 0.1
            res["forecast"] = F
        res["validation"] = val
        out = Out(res)
        out.check("reconstruction_accurate", rec < 0.05, rec, severity="warning")
        if n_fit < n:
            out.check("forecast_validated", val["passed"], val["forecast_relative_error"], severity="warning")
        out.visualizations.append(viz.scatter("Continuous-time eigenvalues", omega.real, omega.imag, name="λ",
                                              xlabel="growth rate", ylabel="angular frequency"))
        return out

    # ------------------------------------------------------------------ PDE-FIND
    @algorithm("pde_find", inputs=PDEFindInputs, capabilities=["equation_discovery", "pde_discovery", "sparse_regression"],
               backend="numpy finite differences + STRidge", references=["Rudy, Brunton, Proctor, Kutz 2017, Sci. Adv. "
                                                                          "3:e1602614 (PDE-FIND)"],
               complexity="O(rows * n_features^2 * iters)",
               assumptions=["u_t is a sparse combination of u^k * d^j u / dx^j", "Uniform grids; derivatives by finite "
                            "differences, so noise must be small or smoothed"])
    def pde_find(self, p: PDEFindInputs, ctx) -> Out:
        """Discover u_t = sum_k c_k u^a d^j u/dx^j by sparse regression over a library of products."""
        x, t = as_array(p.x, "x", 1), as_array(p.t, "t", 1)
        U = as_array(p.u, "u", 2)
        if U.shape != (t.size, x.size):
            raise InputValidationError(f"u must have shape (len(t), len(x)) = {(t.size, x.size)}, got {U.shape}")
        for nm, g in (("x", x), ("t", t)):
            dg = np.diff(g)
            if np.any(dg <= 0) or not np.allclose(dg, dg[0], rtol=1e-6):
                raise InputValidationError(f"{nm} must be uniform and increasing")
        dx, dt = float(x[1] - x[0]), float(t[1] - t[0])
        if p.smoothing == "savgol":
            for ax, m in ((0, t.size), (1, x.size)):
                w = min(p.savgol_window if p.savgol_window % 2 else p.savgol_window + 1, m if m % 2 else m - 1)
                if w <= p.savgol_polyorder:
                    raise InputValidationError("savgol window too small for this grid")
                U = signal.savgol_filter(U, w, p.savgol_polyorder, axis=ax, mode="interp")
        Ut = _fd(U, dt, 0, 1)
        derivs = {0: U}
        for j in range(1, p.max_derivative + 1):
            derivs[j] = _fd(derivs[j - 1], dx, 1, 1)
        dname = {0: "", 1: "u_x", 2: "u_xx", 3: "u_xxx", 4: "u_xxxx"}
        def pw(a: int) -> str:
            return "" if a == 0 else ("u" if a == 1 else f"u^{a}")

        names, cols = ["1"], [np.ones_like(U)]
        for a in range(1, p.degree + 1):
            names.append(pw(a))
            cols.append(U ** a)
        for j in range(1, p.max_derivative + 1):
            for a in range(p.degree + 1):
                names.append(dname[j] if a == 0 else f"{pw(a)}*{dname[j]}")
                cols.append(U ** a * derivs[j])
        k = p.trim
        inner = (slice(k, t.size - k or None), slice(k, x.size - k or None))
        n_t_in = t.size - 2 * k
        n_tr = int(n_t_in * (1 - p.holdout_fraction))
        if n_tr < 3 or n_t_in - n_tr < 1:
            raise InputValidationError("time grid too short after trimming for a training/holdout split")
        Theta_all = np.stack([c[inner] for c in cols], axis=-1)  # (t, x, features)
        Ut_in = Ut[inner]
        A_tr, y_tr = Theta_all[:n_tr].reshape(-1, len(names)), Ut_in[:n_tr].reshape(-1, 1)
        A_va, y_va = Theta_all[n_tr:].reshape(-1, len(names)), Ut_in[n_tr:].reshape(-1, 1)
        if A_tr.shape[0] > p.max_rows:
            idx = np.linspace(0, A_tr.shape[0] - 1, p.max_rows).round().astype(int)
            A_tr, y_tr = A_tr[idx], y_tr[idx]
        Xi = stlsq(A_tr, y_tr, p.threshold, p.alpha, p.max_iter)
        eq = _equation_strings(Xi, names, ["u_t"])["u_t"]
        r2_tr = r2_score(y_tr[:, 0], (A_tr @ Xi)[:, 0])
        r2_va = r2_score(y_va[:, 0], (A_va @ Xi)[:, 0])
        passed = bool(np.isfinite(r2_va) and r2_va >= p.min_validation_r2 and np.count_nonzero(Xi))
        res = {"label": LABEL, "equation": "u_t = " + eq, "terms": dict(zip(names, Xi[:, 0].tolist(), strict=True)),
               "library": names, "n_active_terms": int(np.count_nonzero(Xi)), "dx": dx, "dt": dt,
               "smoothing": p.smoothing, "rows_used": int(A_tr.shape[0]),
               "validation": {"data": f"last {p.holdout_fraction:.0%} of the time grid", "train_r2": r2_tr,
                              "holdout_r2": r2_va, "passed": passed,
                              "criterion": f"held-out u_t R^2 >= {p.min_validation_r2}"},
               "strong_model": passed}
        out = Out(res)
        out.check("model_found", np.count_nonzero(Xi) > 0, None, severity="warning")
        out.check("held_out_validation", passed, res["validation"], severity="warning")
        if not passed:
            out.warnings.append("The candidate PDE did not pass held-out validation: treat it as unsupported.")
        out.warnings.append("Discovered equations are candidates (library-limited, data-dependent), not established laws.")
        return out

    @algorithm("generate_hypotheses", inputs=HypothesisInputs, capabilities=["hypothesis_generation"],
               backend="rule-based templates over discovered structure",
               assumptions=["Generated hypotheses are proposals that require independent testing"])
    def generate_hypotheses(self, p: HypothesisInputs, ctx) -> Out:
        """Turn discovered equations, invariants and scaling laws into Hypothesis-shaped proposals with falsification criteria."""
        hyps = []
        base_assump = ["Data are representative of the regime of interest", "Measurement noise is small relative to signal"]
        for v, rhs in p.equations.items():
            e = parse_expression(rhs)
            terms = sp.Add.make_args(sp.expand(e))
            hyps.append({"statement": f"The rate of change of {v} is governed by d{v}/dt = {rhs}.",
                         "mathematical_form": f"d{v}/dt = {rhs}", "latex": r"\dot{" + sp.latex(sp.Symbol(v)) + "} = " + sp.latex(e),
                         "assumptions": base_assump + ["The system is autonomous over the observation window"],
                         "falsification_criteria": [
                             f"Simulating the model from an independent initial condition gives NRMSE > {p.tolerance}",
                             "Re-fitting on independent data changes the active term set",
                             "Removing any single term does not increase BIC by more than 2"],
                         "status": "proposed", "origin": "algorithm", "domain": p.domain,
                         "uncertainty": {"validation_score": p.validation_score}})
            for term in terms:
                syms = sorted(str(s) for s in term.free_symbols)
                if len(syms) >= 2:
                    hyps.append({"statement": f"An interaction between {' and '.join(syms)} contributes to the dynamics of {v}.",
                                 "mathematical_form": f"d{v}/dt contains {term}", "mechanism": "multiplicative coupling (e.g. mass action)",
                                 "assumptions": base_assump,
                                 "falsification_criteria": [f"The coefficient of {term} is not significantly different from 0 in an "
                                                            "independent experiment", f"Interventions holding one of {syms} fixed do "
                                                            f"not change d{v}/dt as predicted"],
                                 "status": "proposed", "origin": "algorithm", "domain": p.domain, "uncertainty": {}})
        for inv in p.invariants:
            parse_expression(inv)
            hyps.append({"statement": f"The quantity {inv} is conserved by the dynamics.", "mathematical_form": f"d/dt({inv}) = 0",
                         "assumptions": base_assump + ["No external forcing or dissipation"],
                         "falsification_criteria": [f"Relative variation of {inv} along an independent trajectory exceeds {p.tolerance}",
                                                    "A perturbation experiment changes the quantity without external input"],
                         "status": "proposed", "origin": "algorithm", "domain": p.domain, "uncertainty": {}})
        for sl in p.scaling_laws:
            tgt, ex = sl.get("target", "y"), sl.get("exponents", {})
            if not isinstance(ex, dict) or not ex:
                raise InputValidationError("scaling law needs a non-empty 'exponents' dict")
            form = f"{tgt} ∝ " + " * ".join(f"{k}^{v}" for k, v in ex.items())
            hyps.append({"statement": f"{tgt} scales as a power law: {form}.", "mathematical_form": form,
                         "assumptions": base_assump + ["Power-law form holds beyond the sampled range only if verified"],
                         "falsification_criteria": ["The exponent confidence interval on new data excludes the proposed value",
                                                    "Systematic curvature in log-log residuals"],
                         "status": "proposed", "origin": "algorithm", "domain": p.domain, "uncertainty": {}})
        out = Out({"hypotheses": hyps, "n_hypotheses": len(hyps), "label": "proposed"})
        out.check("all_have_falsification_criteria", all(h["falsification_criteria"] for h in hyps), None)
        out.warnings.append("Hypotheses are machine-generated proposals (status 'proposed'); none has been tested.")
        return out


def lotka_volterra_data(t: np.ndarray, a: float = 1.0, b: float = 0.5, c: float = 1.0, d: float = 0.2,
                        x0: tuple[float, float] = (4.0, 2.0)) -> np.ndarray:
    """Reference Lotka-Volterra trajectory (used by tests and docs)."""
    sol = integrate.solve_ivp(lambda _t, z: [a * z[0] - b * z[0] * z[1], -c * z[1] + d * z[0] * z[1]], (t[0], t[-1]), x0,
                              t_eval=t, rtol=1e-11, atol=1e-11)
    return sol.y.T


__all__ = ["ScientificDiscoveryEngine", "lotka_volterra_data", "polynomial_library", "stlsq"]
