"""Engine 20 — Complexity Analysis Engine: chaos indicators, fractal dimensions, entropies, long-range dependence,
recurrence quantification, power-law and scaling fits, early-warning indicators, surrogate-data tests, phase
synchronisation, bifurcation analysis, attractor reconstruction and emergence/complexity metrics.

No single indicator establishes chaos, criticality or emergence; results report assumptions and caveats, and the
combined ``assess_dynamics`` algorithm only gives a cautious qualitative reading of several indicators together.
"""

from __future__ import annotations

import math
import warnings
from itertools import permutations
from typing import Any, Literal

import numpy as np
import sympy as sp
from pydantic import Field
from scipy import optimize, signal, special, stats
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Obs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array, downsample

CAVEAT = ("No single indicator establishes chaos, criticality or emergence; finite length, noise, non-stationarity and "
          "parameter choices (embedding, tolerance, scaling range) strongly affect these estimates.")


# ============================================================================ helpers
def _series(x: list[float], name: str = "x", min_len: int = 20, max_len: int = 200_000) -> np.ndarray:
    a = as_array(x, name, 1)
    if len(a) < min_len:
        raise InputValidationError(f"{name}: need at least {min_len} points")
    if len(a) > max_len:
        raise InputValidationError(f"{name}: at most {max_len} points")
    if np.ptp(a) == 0:  # exact: std of a repeated 0.1 is ~1e-17, not 0
        raise InputValidationError(f"{name}: constant series")
    return a


def embed(x: np.ndarray, dim: int, lag: int) -> np.ndarray:
    n = len(x) - (dim - 1) * lag
    if n < 2:
        raise InputValidationError("series too short for the requested embedding")
    return np.column_stack([x[i * lag: i * lag + n] for i in range(dim)])


def ft_surrogate(x: np.ndarray, rng) -> np.ndarray:
    n = len(x)
    X = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0, 2 * np.pi, len(X))
    ph[0] = 0
    if n % 2 == 0:
        ph[-1] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), n) + x.mean()


def iaaft_surrogate(x: np.ndarray, rng, max_iter: int = 200) -> np.ndarray:
    sx = np.sort(x)
    amp = np.abs(np.fft.rfft(x))
    s = rng.permutation(x)
    prev = None
    for _ in range(max_iter):
        S = np.fft.rfft(s)
        s = np.fft.irfft(amp * np.exp(1j * np.angle(S)), len(x))
        rank = np.argsort(np.argsort(s))
        s = sx[rank]
        if prev is not None and np.array_equal(rank, prev):
            break
        prev = rank
    return s


def time_reversal_asymmetry(x: np.ndarray, lag: int = 1) -> float:
    d = x[lag:] - x[:-lag]
    return float(np.mean(d**3) / max(np.mean(d**2), 1e-300) ** 1.5)


def zero_one_test(x: np.ndarray, rng, n_c: int = 100) -> float:
    """Gottwald-Melbourne 0-1 test for chaos (modified mean-square displacement, correlation method)."""
    N = len(x)
    ncut = max(10, N // 10)
    js = np.arange(1, N + 1)
    ns = np.arange(1, ncut + 1)
    Ks = []
    xm = x.mean()
    for c in rng.uniform(np.pi / 5, 4 * np.pi / 5, n_c):
        p = np.cumsum(x * np.cos(js * c))
        q = np.cumsum(x * np.sin(js * c))
        M = np.array([np.mean((p[n:] - p[:-n]) ** 2 + (q[n:] - q[:-n]) ** 2) for n in ns])
        D = M - xm**2 * (1 - np.cos(ns * c)) / (1 - np.cos(c))
        if np.std(D) > 0:
            Ks.append(np.corrcoef(ns, D)[0, 1])
    return float(np.median(Ks)) if Ks else float("nan")


def ordinal_distribution(x: np.ndarray, order: int, delay: int) -> np.ndarray:
    E = embed(x, order, delay)
    codes = np.argsort(E, axis=1, kind="stable")
    pats = {p: i for i, p in enumerate(permutations(range(order)))}
    idx = np.array([pats[tuple(r)] for r in codes.tolist()])
    return np.bincount(idx, minlength=math.factorial(order)) / len(idx)


def correlation_dimension_quantile(x: np.ndarray, m: int, lag: int, max_points: int = 2000) -> float:
    """Grassberger-Procaccia D2 with radii at fixed quantiles (0.1%-10%) of the pair-distance distribution."""
    from scipy.spatial.distance import pdist

    E = embed(x[:max_points], m, lag)
    d = pdist(E)
    d = d[d > 0]
    if len(d) < 100:
        return float("nan")
    r = np.quantile(d, np.logspace(-3, -1, 10))
    C = np.array([np.mean(d <= ri) for ri in r])
    return float(np.polyfit(np.log(r), np.log(C), 1)[0])


def lmc_complexity(P: np.ndarray) -> tuple[float, float]:
    """Normalised permutation entropy H and Jensen-Shannon statistical complexity C = Q_J * H (Rosso et al. 2007)."""
    N = len(P)
    U = np.full(N, 1 / N)

    def S(p):
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    H = S(P) / np.log(N)
    JS = S((P + U) / 2) - S(P) / 2 - S(U) / 2
    Q0 = -2 / (((N + 1) / N) * np.log(N + 1) - 2 * np.log(2 * N) + np.log(N))
    return H, float(Q0 * JS * H)


def _nolds():
    """Import nolds, working around nolds 0.6.3 on Python < 3.12.

    nolds 0.6.3 loads its bundled datasets at import time with ``importlib.resources.files("nolds.datasets")``.
    ``nolds.datasets`` is a module, not a package, and Python 3.11 rejects that with
    ``TypeError: 'nolds.datasets' is not a package`` (3.12 accepts modules). The data files live in the
    ``nolds/datasets/`` directory, so for that one name we resolve against the ``nolds`` package instead.
    The measures used here never read those files.
    """
    import sys

    if "nolds" in sys.modules or sys.version_info >= (3, 12):
        import nolds

        return nolds
    from importlib import resources

    original = resources.files

    def files(anchor=None):
        if anchor == "nolds.datasets":
            return original("nolds")
        return original(anchor)

    resources.files = files
    try:
        import nolds
    finally:
        resources.files = original
    return nolds


def _with_quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# ---------------------------------------------------------------------------- power law (CSN)
def _pl_alpha_cont(xs_sorted_tail: np.ndarray, xmin: float) -> float:
    return 1 + len(xs_sorted_tail) / np.sum(np.log(xs_sorted_tail / xmin))


def _pl_ks(tail: np.ndarray, xmin: float, alpha: float, discrete: bool) -> float:
    n = len(tail)
    emp = np.arange(1, n + 1) / n
    if discrete:
        u = np.unique(tail)
        emp_u = np.searchsorted(tail, u, side="right") / n
        model = 1 - special.zeta(alpha, u + 1) / special.zeta(alpha, xmin)
        return float(np.max(np.abs(emp_u - model)))
    model = 1 - (tail / xmin) ** (1 - alpha)
    return float(max(np.max(np.abs(emp - model)), np.max(np.abs(emp - 1 / n - model))))


def _pl_alpha_disc(tail: np.ndarray, xmin: float) -> float:
    slog = np.sum(np.log(tail))
    n = len(tail)
    f = lambda a: n * np.log(special.zeta(a, xmin)) + a * slog  # noqa: E731
    r = optimize.minimize_scalar(f, bounds=(1.0001, 10), method="bounded", options={"xatol": 1e-6})
    return float(r.x)


def fit_power_law(x: np.ndarray, discrete: bool, max_candidates: int = 60, xmin: float | None = None) -> dict[str, Any]:
    xs = np.sort(x)
    if xmin is not None:
        cands = np.array([xmin])
    else:
        u = np.unique(xs[:-10]) if len(np.unique(xs)) > 12 else np.unique(xs)
        cands = u if len(u) <= max_candidates else np.unique(np.quantile(u, np.linspace(0, 1, max_candidates), method="nearest"))
    best = None
    for xm in cands:
        tail = xs[xs >= xm]
        if len(tail) < 10:
            continue
        a = 1 + len(tail) / np.sum(np.log(tail / (xm - 0.5))) if discrete else _pl_alpha_cont(tail, xm)
        if not np.isfinite(a) or a <= 1:
            continue
        D = _pl_ks(tail, xm, a, discrete)
        if best is None or D < best[0]:
            best = (D, xm, a)
    if best is None:
        raise InputValidationError("no valid xmin candidate (need >= 10 tail points)")
    D, xm, a = best
    tail = xs[xs >= xm]
    if discrete:
        a = _pl_alpha_disc(tail, xm)
        D = _pl_ks(tail, xm, a, True)
    return {"alpha": float(a), "xmin": float(xm), "ks": float(D), "n_tail": int(len(tail))}


def _pl_sample(n: int, xmin: float, alpha: float, discrete: bool, rng) -> np.ndarray:
    u = rng.uniform(size=n)
    if discrete:
        return np.floor((xmin - 0.5) * (1 - u) ** (-1 / (alpha - 1)) + 0.5)
    return xmin * (1 - u) ** (-1 / (alpha - 1))


def _loglik_alternatives(tail: np.ndarray, xmin: float, alpha: float, discrete: bool) -> dict[str, np.ndarray]:
    """Pointwise log-likelihoods of the tail under the fitted power law and truncated exponential / lognormal."""
    if discrete:
        lp = -alpha * np.log(tail) - np.log(special.zeta(alpha, xmin))
    else:
        lp = np.log((alpha - 1) / xmin) - alpha * np.log(tail / xmin)
    res = {"power_law": lp}
    # exponential truncated at xmin
    if discrete:
        def nll_e(lam):
            return -np.sum(np.log(1 - np.exp(-lam)) + lam * xmin - lam * tail)
        lam = optimize.minimize_scalar(nll_e, bounds=(1e-8, 50), method="bounded").x
        res["exponential"] = np.log(1 - np.exp(-lam)) + lam * xmin - lam * tail
    else:
        lam = 1 / max(np.mean(tail) - xmin, 1e-300)
        res["exponential"] = np.log(lam) - lam * (tail - xmin)
    # lognormal truncated at xmin

    def ll_ln(th, x):
        mu, s = th[0], np.exp(th[1])
        if discrete:
            lo = stats.norm.logsf((np.log(xmin - 0.5) - mu) / s)
            pr = stats.norm.cdf((np.log(x + 0.5) - mu) / s) - stats.norm.cdf((np.log(np.maximum(x - 0.5, 1e-300)) - mu) / s)
            return np.log(np.maximum(pr, 1e-300)) - lo
        z = (np.log(x) - mu) / s
        return -np.log(x * s * np.sqrt(2 * np.pi)) - z**2 / 2 - stats.norm.logsf((np.log(xmin) - mu) / s)

    lt = np.log(tail)
    th0 = np.array([lt.mean(), np.log(max(lt.std(), 1e-3))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = optimize.minimize(lambda th: -np.sum(ll_ln(th, tail)), th0, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-8})
    res["lognormal"] = ll_ln(r.x, tail)
    return res


def _vuong(l1: np.ndarray, l2: np.ndarray) -> tuple[float, float]:
    d = l1 - l2
    R = float(d.sum())
    s = float(d.std())
    if s == 0:
        return R, 1.0
    p = float(special.erfc(abs(R) / (np.sqrt(2 * len(d)) * s)))
    return R, p


# ============================================================================ inputs
class LogisticInputs(Inputs):
    r_values: list[float] | None = Field(None, max_length=5000)
    r_min: float = Field(2.5, ge=0, le=4)
    r_max: float = Field(4.0, ge=0, le=4)
    n_r: int = Field(300, ge=1, le=5000)
    x0: float = Field(0.2, gt=0, lt=1)
    transient: int = Field(1000, ge=0, le=100_000)
    n_iter: int = Field(1000, ge=10, le=100_000)
    keep_last: int = Field(100, ge=1, le=2000)


class SeriesInputs(Inputs):
    series: list[Obs]


class LyapunovInputs(Inputs):
    series: list[Obs]
    emb_dim: int = Field(10, ge=1, le=50)
    lag: int | None = Field(None, ge=1)
    min_tsep: int | None = Field(None, ge=0)
    trajectory_len: int = Field(20, ge=2, le=1000)
    sampling_interval: float = Field(1.0, gt=0, description="time between samples; lambda per unit time = lambda/dt")


class FractalInputs(Inputs):
    method: Literal["box_counting", "correlation_dimension"] = "box_counting"
    points: list[list[float]] | None = Field(None, description="2-D (or n-D) point set for box counting")
    series: list[Obs] | None = Field(None, description="time series for correlation dimension")
    emb_dim: int = Field(5, ge=1, le=30)
    lag: int = Field(1, ge=1)
    min_scale_exponent: int = Field(1, ge=0, le=20)
    max_scale_exponent: int | None = Field(None, ge=1, le=20)


class EntropyInputs(Inputs):
    series: list[Obs]
    order: int = Field(3, ge=2, le=8, description="permutation / embedding order")
    delay: int = Field(1, ge=1)
    sample_entropy_order: int = Field(2, ge=1, le=10)
    tolerance: float | None = Field(None, gt=0, description="sample entropy r (default 0.2 * std)")
    sampling_frequency: float = Field(1.0, gt=0)
    max_scale: int = Field(10, ge=1, le=50, description="multiscale entropy scales")


class HurstInputs(Inputs):
    series: list[Obs]
    dfa_order: int = Field(1, ge=1, le=3)


class RQAInputs(Inputs):
    series: list[Obs]
    emb_dim: int = Field(3, ge=1, le=20)
    lag: int = Field(1, ge=1)
    threshold: float | None = Field(None, gt=0, description="fixed distance threshold")
    recurrence_rate: float = Field(0.05, gt=0, lt=1, description="target RR when threshold is not given")
    min_line: int = Field(2, ge=2)
    theiler: int = Field(1, ge=0)
    max_points: int = Field(2500, ge=50, le=4000)


class PowerLawInputs(Inputs):
    data: list[Obs]
    discrete: bool = False
    xmin: float | None = Field(None, gt=0, description="fix xmin instead of KS minimisation")
    n_bootstrap: int = Field(100, ge=0, le=2000)
    max_candidates: int = Field(60, ge=5, le=500)


class ScalingInputs(Inputs):
    x: list[Obs]
    y: list[Obs]
    x_min: float | None = None
    x_max: float | None = None
    confidence: float = Field(0.95, gt=0.5, lt=1)


class EWSInputs(Inputs):
    series: list[Obs]
    window_fraction: float = Field(0.5, gt=0.05, lt=0.95)
    detrend: Literal["none", "linear", "gaussian"] = "gaussian"
    bandwidth_fraction: float = Field(0.1, gt=0, lt=1)
    n_surrogates: int = Field(200, ge=0, le=2000)
    surrogate_method: Literal["ar1", "phase"] = "ar1"


class SurrogateInputs(Inputs):
    series: list[Obs]
    method: Literal["iaaft", "phase_randomized"] = "iaaft"
    statistic: Literal["time_reversal_asymmetry"] = "time_reversal_asymmetry"
    lag: int = Field(1, ge=1)
    n_surrogates: int = Field(99, ge=19, le=2000)


class SyncInputs(Inputs):
    signals: list[list[Obs]] = Field(..., min_length=2, max_length=64)
    sampling_frequency: float = Field(1.0, gt=0)
    band: tuple[float, float] | None = Field(None, description="optional band-pass [low, high] in Hz before the Hilbert transform")
    n_surrogates: int = Field(100, ge=0, le=2000)
    n: int = Field(1, ge=1, le=10, description="n:m locking ratio n")
    m: int = Field(1, ge=1, le=10)


class BifurcationInputs(Inputs):
    kind: Literal["map", "ode"] = "map"
    expression: str | None = Field(None, description="map: x_{n+1} = f(x, parameter)")
    equations: dict[str, str] | None = Field(None, description="ode: state -> rhs(state, parameter)")
    parameter: str = "r"
    parameter_values: list[float] | None = Field(None, max_length=2000)
    parameter_range: tuple[float, float] = (2.5, 4.0)
    n_values: int = Field(200, ge=2, le=2000)
    fixed_parameters: dict[str, float] = {}
    x0: float = 0.3
    transient: int = Field(500, ge=0, le=100_000)
    n_iter: int = Field(500, ge=10, le=100_000)
    guess_range: tuple[float, float] = Field((-3.0, 3.0), description="ode: initial-guess range for equilibria")
    n_guesses: int = Field(15, ge=1, le=200)


class AttractorInputs(Inputs):
    series: list[Obs]
    max_lag: int = Field(50, ge=1, le=1000)
    max_dim: int = Field(10, ge=1, le=20)
    fnn_threshold: float = Field(0.02, gt=0, lt=1)
    bins: int = Field(32, ge=4, le=256)
    lag: int | None = Field(None, ge=1, description="override delay")


class EmergenceInputs(Inputs):
    series: list[Obs] | None = None
    multivariate: list[list[Obs]] | None = Field(None, description="variables x time matrix for integration/O-information")
    order: int = Field(5, ge=3, le=7)
    delay: int = Field(1, ge=1)
    max_scale: int = Field(10, ge=1, le=40)


class AssessInputs(Inputs):
    series: list[Obs]
    n_surrogates: int = Field(99, ge=19, le=500)
    emb_dim: int = Field(5, ge=2, le=20)
    max_points_expensive: int = Field(2000, ge=200, le=5000)


# ============================================================================ engine
class ComplexityAnalysisEngine(Engine):
    id = "complexity_analysis"
    number = 20
    name = "Complexity Analysis Engine"
    description = ("Nonlinear time-series and complex-systems diagnostics: logistic-map bifurcations and Lyapunov exponents, "
                   "Rosenstein Lyapunov estimation, correlation and box-counting dimensions, entropies, Hurst/DFA, RQA, "
                   "Clauset-Shalizi-Newman power laws, scaling laws, early-warning indicators, surrogate tests, phase "
                   "synchronisation, bifurcation continuation, attractor reconstruction, complexity/emergence proxies and a "
                   "cautious multi-indicator assessment.")
    subsystem = "complex-systems"
    domains = ["physics", "neuroscience", "climate", "ecology", "finance", "physiology", "engineering"]
    primary_packages = ["numpy", "scipy", "nolds", "antropy", "sympy"]
    optional_packages = ["powerlaw", "pyunicorn", "PyRQA", "EWSmethods", "neurokit2"]
    data_modalities = ["time series", "point sets", "event sizes", "maps and ODEs"]
    assumptions = [CAVEAT, "Time series are uniformly sampled"]
    limitations = [
        "RQA uses a dense recurrence matrix (<= 4000 points).",
        "Rosenstein Lyapunov and correlation dimension are sensitive to embedding, noise and scaling-range selection.",
        "Power-law LR tests against lognormal use a continuity-corrected lognormal for discrete data.",
        "Bifurcation continuation is grid-based (no pseudo-arclength continuation / AUTO-style branch switching).",
    ]
    planned = ["pseudo-arclength continuation", "transfer entropy / causal emergence measures", "multifractal DFA",
               "cross-recurrence and joint RQA"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = "Logistic map: r=2.8 fixed point with lambda<0, r=3.2 period-2, r=4 lambda ~ ln 2; CSN power law on synthetic Pareto data."

    # ------------------------------------------------------------------ logistic map
    @algorithm("logistic_map", inputs=LogisticInputs, capabilities=["chaos", "bifurcation_diagram", "lyapunov_exponent"],
               backend="numpy (vectorised over r)", complexity="O(n_r * (transient + n_iter))",
               references=["May 1976, Nature 261:459"])
    def logistic_map(self, p: LogisticInputs, ctx) -> Out:
        """Logistic map x -> r x (1 - x): orbit diagram data, period detection and analytic-derivative Lyapunov exponent."""
        r = np.asarray(p.r_values if p.r_values is not None else np.linspace(p.r_min, p.r_max, p.n_r), dtype=float)
        if np.any((r < 0) | (r > 4)):
            raise InputValidationError("r must lie in [0, 4]")
        x = np.full_like(r, p.x0)
        for _ in range(p.transient):
            x = r * x * (1 - x)
        lyap = np.zeros_like(r)
        keep = np.zeros((p.keep_last, len(r)))
        for k in range(p.n_iter):
            lyap += np.log(np.maximum(np.abs(r * (1 - 2 * x)), 1e-300))
            x = r * x * (1 - x)
            if k >= p.n_iter - p.keep_last:
                keep[k - (p.n_iter - p.keep_last)] = x
        lyap /= p.n_iter
        periods = []
        for j in range(len(r)):
            per = None
            for q in range(1, min(65, p.keep_last // 2)):
                if np.max(np.abs(keep[q:, j] - keep[:-q, j])) < 1e-6:
                    per = q
                    break
            periods.append(per)
        out = Out({"r": r, "lyapunov_exponent": lyap, "period": periods, "orbit_tail": keep.T,
                   "regime": ["fixed point" if q == 1 else f"period-{q}" if q else ("chaotic (lambda>0)" if lam > 0 else "aperiodic/long period")
                              for q, lam in zip(periods, lyap, strict=True)],
                   "fixed_point_theory": np.where(r > 1, 1 - 1 / np.maximum(r, 1e-12), 0.0),
                   "reference_values": {"lambda(r=4)": float(np.log(2)), "first_period_doubling_r": 3.0, "onset_of_chaos_r": 3.5699456}})
        out.check("finite_lyapunov", bool(np.all(np.isfinite(lyap))))
        rr = np.repeat(r, p.keep_last)[: 200_000]
        xx = keep.T.ravel()[: 200_000]
        out.visualizations.append(viz.scatter("Bifurcation diagram", rr, xx, xlabel="r", ylabel="x"))
        out.visualizations.append(viz.line("Lyapunov exponent", r, {"lambda": lyap, "zero": np.zeros_like(r)}, "r", "lambda"))
        out.assumptions.append("Lyapunov exponent uses the exact derivative f'(x) = r (1 - 2x) along the orbit.")
        return out

    # ------------------------------------------------------------------ lyapunov
    @algorithm("lyapunov_from_series", inputs=LyapunovInputs, capabilities=["lyapunov_exponent", "chaos_indicators"],
               backend="nolds.lyap_r (Rosenstein)", requires=["nolds"], complexity="O(n^2 * emb_dim)",
               references=["Rosenstein, Collins & De Luca 1993, Physica D 65:117"],
               assumptions=["Stationary, deterministic, noise-free enough for neighbour divergence to be exponential"])
    def lyapunov_from_series(self, p: LyapunovInputs, ctx) -> Out:
        """Largest Lyapunov exponent from a time series (Rosenstein divergence of nearest neighbours)."""
        nolds = _nolds()

        x = _series(p.series, max_len=20_000)
        kw: dict[str, Any] = {"emb_dim": p.emb_dim, "trajectory_len": p.trajectory_len, "fit": "poly"}
        if p.lag:
            kw["lag"] = p.lag
        if p.min_tsep is not None:
            kw["min_tsep"] = p.min_tsep
        try:
            lam, (ks, div, poly) = _with_quiet(nolds.lyap_r, x, debug_data=True, **kw)
        except Exception as exc:  # noqa: BLE001 - nolds raises several error types for bad settings
            raise InputValidationError(f"lyap_r failed: {exc}") from None
        out = Out({"lambda_per_sample": float(lam), "lambda_per_time": float(lam) / p.sampling_interval,
                   "divergence_curve": {"k": ks, "mean_log_divergence": div}, "settings": kw})
        out.warnings.append("A positive estimate is necessary but not sufficient for chaos; confirm with surrogates and other indicators. " + CAVEAT)
        out.check("finite_estimate", bool(np.isfinite(lam)))
        out.visualizations.append(viz.line("Mean log divergence", ks, {"<ln d(k)>": div}, "k (steps)", "ln divergence"))
        return out

    # ------------------------------------------------------------------ fractal dimension
    @algorithm("fractal_dimension", inputs=FractalInputs, capabilities=["fractal_dimension", "box_counting", "correlation_dimension"],
               backend="numpy (box counting) | nolds.corr_dim", requires=[], complexity="box counting O(n k); corr_dim O(n^2)",
               references=["Grassberger & Procaccia 1983"])
    def fractal_dimension(self, p: FractalInputs, ctx) -> Out:
        """Box-counting dimension of a point set or Grassberger-Procaccia correlation dimension of a time series."""
        if p.method == "box_counting":
            if p.points is None:
                raise InputValidationError("points required for box counting")
            P = as_array(p.points, "points", 2)
            if P.shape[0] < 50:
                raise InputValidationError("need at least 50 points")
            lo, hi = P.min(0), P.max(0)
            span = float(np.max(hi - lo))
            if span == 0:
                raise InputValidationError("degenerate point set")
            U = (P - lo) / span
            kmax = p.max_scale_exponent or max(p.min_scale_exponent + 3, min(12, int(np.log2(len(P)) / P.shape[1] * 2)))
            ks = np.arange(p.min_scale_exponent, kmax + 1)
            counts = []
            for k in ks:
                n = 2**k
                cells = np.minimum((U * n).astype(np.int64), n - 1)
                counts.append(len(np.unique(cells, axis=0)))
            counts = np.array(counts)
            logeps = np.log(1 / 2.0**ks)
            res = stats.linregress(-logeps, np.log(counts))
            out = Out({"method": "box_counting", "dimension": float(res.slope), "intercept": float(res.intercept),
                       "r_squared": float(res.rvalue**2), "scales": (1 / 2.0**ks), "box_counts": counts,
                       "embedding_dimension": P.shape[1]})
            t = stats.t.ppf(0.975, len(ks) - 2) if len(ks) > 2 else np.nan
            out.uncertainty.append(UncertaintyEstimate(quantity="dimension", estimate=float(res.slope), lower=float(res.slope - t * res.stderr),
                                                       upper=float(res.slope + t * res.stderr), level=0.95, kind="confidence_interval",
                                                       source="model", method="OLS slope over the chosen scale range",
                                                       interpretation="Regression uncertainty only; scale-range choice usually dominates."))
            out.check("good_linear_scaling", res.rvalue**2 > 0.98, float(res.rvalue**2), severity="warning")
            out.visualizations.append(viz.line("Box counting (log-log)", -logeps, {"log N(eps)": np.log(counts)}, "log(1/eps)", "log N",
                                               mode="lines+markers"))
            return out
        nolds = _nolds()

        if p.series is None:
            raise InputValidationError("series required for correlation dimension")
        x = _series(p.series, max_len=10_000)
        cd, (rvals, csums, poly) = _with_quiet(nolds.corr_dim, x, p.emb_dim, lag=p.lag, fit="poly", debug_data=True)
        out = Out({"method": "correlation_dimension", "dimension": float(cd), "emb_dim": p.emb_dim, "log_r": rvals, "log_C": csums})
        out.warnings.append("Correlation dimension saturating with emb_dim suggests low-dimensional structure; noise and short series bias it. " + CAVEAT)
        out.visualizations.append(viz.line("Correlation sum", rvals, {"log C(r)": csums}, "log r", "log C"))
        return out

    # ------------------------------------------------------------------ entropies
    @algorithm("entropy_measures", inputs=EntropyInputs, capabilities=["sample_entropy", "permutation_entropy", "spectral_entropy",
               "multiscale_entropy", "approximate_entropy"], backend="antropy", requires=["antropy"], complexity="O(n^2) for sample entropy",
               references=["Richman & Moorman 2000", "Bandt & Pompe 2002", "Costa, Goldberger & Peng 2002"])
    def entropy_measures(self, p: EntropyInputs, ctx) -> Out:
        """Sample, approximate, permutation, spectral and SVD entropies plus multiscale sample entropy."""
        import antropy as ant

        x = _series(p.series, max_len=50_000)
        tol = p.tolerance if p.tolerance is not None else 0.2 * float(np.std(x))
        res: dict[str, Any] = {
            "sample_entropy": float(_with_quiet(ant.sample_entropy, x, order=p.sample_entropy_order, tolerance=tol)),
            "approximate_entropy": float(_with_quiet(ant.app_entropy, x, order=p.sample_entropy_order, tolerance=tol)),
            "permutation_entropy_normalized": float(ant.perm_entropy(x, order=p.order, delay=p.delay, normalize=True)),
            "spectral_entropy_normalized": float(ant.spectral_entropy(x, sf=p.sampling_frequency, method="welch", normalize=True)),
            "svd_entropy_normalized": float(ant.svd_entropy(x, order=p.order, delay=p.delay, normalize=True)),
            "tolerance": tol}
        mse = []
        for s in range(1, p.max_scale + 1):
            m = len(x) // s
            if m < 50:
                break
            cg = x[: m * s].reshape(m, s).mean(1)
            v = float(_with_quiet(ant.sample_entropy, cg, order=p.sample_entropy_order, tolerance=tol))
            mse.append(v if np.isfinite(v) else None)
        res["multiscale_entropy"] = mse
        fin = [v for v in mse if v is not None]
        res["complexity_index"] = float(np.sum(fin)) if fin else None
        out = Out(res)
        out.check("permutation_entropy_in_unit_interval", 0 <= res["permutation_entropy_normalized"] <= 1 + 1e-12)
        if not np.isfinite(res["sample_entropy"]):
            out.warnings.append("sample entropy undefined (no template matches); increase tolerance or length")
        out.visualizations.append(viz.line("Multiscale entropy", list(range(1, len(mse) + 1)), {"SampEn": [v if v is not None else float("nan") for v in mse]},
                                           "scale", "sample entropy", mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ hurst / dfa
    @algorithm("long_range_dependence", inputs=HurstInputs, capabilities=["hurst_exponent", "detrended_fluctuation_analysis"],
               backend="nolds.hurst_rs / nolds.dfa", requires=["nolds"], complexity="O(n log n)",
               references=["Hurst 1951", "Peng et al. 1994"])
    def long_range_dependence(self, p: HurstInputs, ctx) -> Out:
        """Rescaled-range Hurst exponent (Anis-Lloyd corrected) and DFA scaling exponent."""
        nolds = _nolds()

        x = _series(p.series, min_len=100, max_len=200_000)
        h, (nv, rs, _) = _with_quiet(nolds.hurst_rs, x, fit="poly", debug_data=True)
        a, (nv2, fl, _) = _with_quiet(nolds.dfa, x, order=p.dfa_order, fit_exp="poly", debug_data=True)
        interp = ("anti-persistent" if a < 0.45 else "uncorrelated (white-noise-like)" if a < 0.55 else
                  "persistent long-range correlated" if a < 1.0 else "1/f-like" if a < 1.1 else "non-stationary (random-walk-like, alpha > 1)")
        out = Out({"hurst_rs": float(h), "dfa_alpha": float(a), "dfa_interpretation": interp,
                   "rs_curve": {"log_n": nv, "log_rs": rs}, "dfa_curve": {"log_n": nv2, "log_F": fl},
                   "reference": "white noise: H ~ alpha ~ 0.5; Brownian motion (integrated noise): alpha ~ 1.5"})
        out.warnings.append("Short-range correlations and trends can mimic long memory; check scaling linearity. " + CAVEAT)
        out.visualizations.append(viz.line("DFA", nv2, {"log F(n)": fl}, "log n", "log F", mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ RQA
    @staticmethod
    def _runs(v: np.ndarray) -> np.ndarray:
        d = np.diff(np.concatenate([[0], v.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        return ends - starts

    @algorithm("recurrence_analysis", inputs=RQAInputs, capabilities=["recurrence_plot", "recurrence_quantification_analysis"],
               backend="numpy/scipy (dense recurrence matrix)", complexity="O(n^2)",
               references=["Marwan, Romano, Thiel & Kurths 2007, Phys. Rep. 438:237"])
    def recurrence_analysis(self, p: RQAInputs, ctx) -> Out:
        """Recurrence matrix and RQA measures: RR, DET, L, Lmax, ENTR, LAM, TT."""
        x = _series(p.series)
        E = embed(x, p.emb_dim, p.lag)
        if len(E) > p.max_points:
            E = E[: p.max_points]
        from scipy.spatial.distance import cdist

        D = cdist(E, E)
        n = len(E)
        mask = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) >= max(p.theiler, 1)
        eps = p.threshold if p.threshold is not None else float(np.quantile(D[mask], p.recurrence_rate))
        R = (D <= eps) & mask
        rr = float(R.sum() / mask.sum())
        diag = []
        for k in range(max(p.theiler, 1), n):
            diag.append(self._runs(np.diagonal(R, k)))
        dl = np.concatenate(diag) if diag else np.array([], int)
        vl = np.concatenate([self._runs(R[:, j]) for j in range(n)]) if n else np.array([], int)
        lm = p.min_line

        def frac(lines):
            tot = lines.sum()
            return float(lines[lines >= lm].sum() / tot) if tot else 0.0

        dlong = dl[dl >= lm]
        hist = np.bincount(dlong) if len(dlong) else np.array([0])
        pl = hist[hist > 0] / hist.sum() if hist.sum() else np.array([1.0])
        res = {"recurrence_rate": rr, "determinism": frac(dl), "mean_diagonal_length": float(dlong.mean()) if len(dlong) else 0.0,
               "max_diagonal_length": int(dl.max()) if len(dl) else 0, "diagonal_entropy": float(-(pl * np.log(pl)).sum()),
               "laminarity": frac(vl), "trapping_time": float(vl[vl >= lm].mean()) if np.any(vl >= lm) else 0.0,
               "threshold": eps, "n_points": n, "embedding": {"dim": p.emb_dim, "lag": p.lag}, "theiler_window": p.theiler}
        out = Out(res)
        out.check("rr_in_unit_interval", 0 <= rr <= 1)
        step = max(1, n // 300)
        out.visualizations.append(viz.heatmap("Recurrence plot", R[::step, ::step].astype(int).tolist(), colorscale="Greys"))
        out.warnings.append("RQA values depend on threshold, embedding and Theiler window; compare across series with identical settings.")
        return out

    # ------------------------------------------------------------------ power law
    @algorithm("power_law_fit", inputs=PowerLawInputs, capabilities=["power_law_fitting", "heavy_tails", "goodness_of_fit",
               "likelihood_ratio_test"], backend="numpy/scipy (Clauset-Shalizi-Newman)", deterministic=False,
               complexity="O(candidates * n * (1 + n_bootstrap))",
               references=["Clauset, Shalizi & Newman 2009, SIAM Review 51:661", "Vuong 1989"])
    def power_law_fit(self, p: PowerLawInputs, ctx) -> Out:
        """CSN power-law fit: KS-optimal xmin, MLE alpha, bootstrap goodness-of-fit and Vuong LR tests vs lognormal/exponential."""
        x = as_array(p.data, "data", 1)
        x = x[x > 0]
        if p.discrete and not np.allclose(x, np.round(x)):
            raise InputValidationError("discrete=True requires integer data")
        if len(x) < 50 or len(x) > 200_000:
            raise InputValidationError("need 50..200000 positive values")
        fit = fit_power_law(x, p.discrete, p.max_candidates, p.xmin)
        a, xm, D, nt = fit["alpha"], fit["xmin"], fit["ks"], fit["n_tail"]
        rng = ctx.rng()
        below = np.sort(x)[np.sort(x) < xm]
        ptail = nt / len(x)
        ks_boot, alphas = [], []
        for b in range(p.n_bootstrap):
            if b % 10 == 0:
                ctx.check_cancelled()
                ctx.progress(b / max(1, p.n_bootstrap), "bootstrap")
            ntail_b = rng.binomial(len(x), ptail)
            syn = np.concatenate([_pl_sample(ntail_b, xm, a, p.discrete, rng),
                                  rng.choice(below, len(x) - ntail_b) if len(below) and len(x) - ntail_b > 0 else np.array([])])
            try:
                fb = fit_power_law(syn, p.discrete, min(p.max_candidates, 30), p.xmin)
                ks_boot.append(fb["ks"])
                alphas.append(fb["alpha"])
            except InputValidationError:
                continue
        pval = float(np.mean(np.array(ks_boot) >= D)) if ks_boot else None
        tail = np.sort(x)[np.sort(x) >= xm]
        ll = _loglik_alternatives(tail, xm, a, p.discrete)
        lr = {}
        for alt in ("lognormal", "exponential"):
            R, pv = _vuong(ll["power_law"], ll[alt])
            lr[alt] = {"log_likelihood_ratio": R, "p_value": pv,
                       "favoured": ("power_law" if R > 0 else alt) if pv < 0.1 else "inconclusive"}
        se = (a - 1) / np.sqrt(nt)
        out = Out({"alpha": a, "xmin": xm, "n_tail": nt, "tail_fraction": ptail, "ks_statistic": D, "discrete": p.discrete,
                   "gof_p_value": pval, "n_bootstrap_used": len(ks_boot), "alpha_std_error": se,
                   "alpha_bootstrap_std": float(np.std(alphas)) if alphas else None, "likelihood_ratio_tests": lr,
                   "interpretation": ("power law plausible (p >= 0.1)" if pval is not None and pval >= 0.1 else
                                      "power law rejected (p < 0.1)" if pval is not None else "goodness of fit not assessed")})
        out.uncertainty.append(UncertaintyEstimate(quantity="alpha", estimate=a, std=se, lower=a - 1.96 * se, upper=a + 1.96 * se, level=0.95,
                                                   kind="confidence_interval", source="parameter", method="asymptotic MLE standard error (alpha-1)/sqrt(n_tail)",
                                                   interpretation="Conditional on xmin; does not include xmin selection uncertainty."))
        out.warnings.append("A plausible power law does not establish criticality or a generative mechanism; alternatives (e.g. lognormal) often fit comparably.")
        xs = np.sort(tail)
        ccdf = 1 - np.arange(len(xs)) / len(xs)
        xs_d, cc_d = downsample(xs, ccdf)
        fitc = (xs_d / xm) ** (1 - a)
        out.visualizations.append(viz.line("Tail CCDF (log-log)", np.log10(xs_d), {"empirical": np.log10(cc_d), "power-law fit": np.log10(fitc)},
                                           "log10 x", "log10 P(X >= x)"))
        return out

    # ------------------------------------------------------------------ scaling law
    @algorithm("scaling_law_fit", inputs=ScalingInputs, capabilities=["scaling_laws", "allometry", "log_log_regression"],
               backend="scipy.stats.linregress", complexity="O(n)",
               assumptions=["Multiplicative (log-normal) errors: OLS in log-log space"])
    def scaling_law_fit(self, p: ScalingInputs, ctx) -> Out:
        """Fit y = c x^b by OLS in log-log space with a confidence interval for the exponent."""
        x, y = as_array(p.x, "x", 1), as_array(p.y, "y", 1)
        if len(x) != len(y):
            raise InputValidationError("x and y must have equal length")
        m = (x > 0) & (y > 0)
        if p.x_min is not None:
            m &= x >= p.x_min
        if p.x_max is not None:
            m &= x <= p.x_max
        if m.sum() < 3:
            raise InputValidationError("need at least 3 positive points in range")
        lx, ly = np.log10(x[m]), np.log10(y[m])
        if np.unique(lx).size < 3:
            raise InputValidationError("need at least 3 distinct x values to fit and test a scaling law")
        r = stats.linregress(lx, ly)
        t = stats.t.ppf(0.5 + p.confidence / 2, m.sum() - 2)
        resid = ly - (r.intercept + r.slope * lx)
        out = Out({"exponent": float(r.slope), "prefactor": float(10**r.intercept), "r_squared": float(r.rvalue**2),
                   "exponent_ci": [float(r.slope - t * r.stderr), float(r.slope + t * r.stderr)], "n_used": int(m.sum()),
                   "x_range": [float(x[m].min()), float(x[m].max())], "decades_spanned": float(lx.max() - lx.min()),
                   "residual_std_log10": float(resid.std(ddof=2)) if m.sum() > 2 else None,
                   "residual_curvature_test": None})
        if m.sum() >= 6:
            q = np.polyfit(lx, ly, 2)
            out.outputs["residual_curvature_test"] = {"quadratic_coefficient": float(q[0])}
        out.uncertainty.append(UncertaintyEstimate(quantity="exponent", estimate=float(r.slope), lower=out.outputs["exponent_ci"][0],
                                                   upper=out.outputs["exponent_ci"][1], level=p.confidence, kind="confidence_interval",
                                                   source="parameter", method="OLS t-interval in log-log space"))
        out.check("spans_at_least_one_decade", out.outputs["decades_spanned"] >= 1, out.outputs["decades_spanned"], severity="warning")
        out.visualizations.append(viz.line("Scaling fit (log10)", lx, {"data": ly, "fit": r.intercept + r.slope * lx}, "log10 x", "log10 y",
                                           mode="markers"))
        return out

    # ------------------------------------------------------------------ early warning
    @staticmethod
    def _rolling(x: np.ndarray, w: int) -> dict[str, np.ndarray]:
        c1 = np.concatenate([[0], np.cumsum(x)])
        c2 = np.concatenate([[0], np.cumsum(x**2)])
        c3 = np.concatenate([[0], np.cumsum(x**3)])
        s1, s2, s3 = c1[w:] - c1[:-w], c2[w:] - c2[:-w], c3[w:] - c3[:-w]
        m = s1 / w
        var = s2 / w - m**2
        var = np.maximum(var, 1e-300)
        m3 = s3 / w - 3 * m * s2 / w + 2 * m**3
        skew = m3 / var**1.5
        a, b = x[:-1], x[1:]
        ca = np.concatenate([[0], np.cumsum(a)])
        cb = np.concatenate([[0], np.cumsum(b)])
        cab = np.concatenate([[0], np.cumsum(a * b)])
        caa = np.concatenate([[0], np.cumsum(a * a)])
        cbb = np.concatenate([[0], np.cumsum(b * b)])
        k = w - 1
        sa, sb, sab, saa, sbb = ca[k:] - ca[:-k], cb[k:] - cb[:-k], cab[k:] - cab[:-k], caa[k:] - caa[:-k], cbb[k:] - cbb[:-k]
        cov = sab / k - sa * sb / k**2
        va, vb = saa / k - (sa / k) ** 2, sbb / k - (sb / k) ** 2
        ac1 = cov / np.sqrt(np.maximum(va * vb, 1e-300))
        return {"variance": var, "lag1_autocorrelation": ac1[: len(var)], "skewness": skew}

    @algorithm("early_warning", inputs=EWSInputs, capabilities=["early_warning_signals", "critical_slowing_down", "kendall_tau"],
               backend="numpy/scipy.stats", deterministic=False, complexity="O(n * n_surrogates)",
               references=["Scheffer et al. 2009, Nature 461:53", "Dakos et al. 2012, PLoS ONE 7:e41010"],
               assumptions=["Approach to a fold bifurcation with slowly changing forcing (critical slowing down)"])
    def early_warning(self, p: EWSInputs, ctx) -> Out:
        """Rolling variance, lag-1 autocorrelation and skewness with Kendall-tau trends and surrogate significance."""
        x = _series(p.series, min_len=50, max_len=50_000)
        n = len(x)
        t = np.arange(n)
        if p.detrend == "gaussian":
            trend = gaussian_filter1d(x, sigma=max(1.0, p.bandwidth_fraction * n), mode="nearest")
        elif p.detrend == "linear":
            trend = np.polyval(np.polyfit(t, x, 1), t)
        else:
            trend = np.zeros(n)
        res_ = x - trend
        w = max(10, int(p.window_fraction * n))
        ind = self._rolling(res_, w)
        tt = t[w - 1:]
        taus = {k: float(stats.kendalltau(tt, v)[0]) for k, v in ind.items()}
        rng = ctx.rng()
        pvals: dict[str, float | None] = {k: None for k in ind}
        if p.n_surrogates:
            phi = np.corrcoef(res_[:-1], res_[1:])[0, 1]
            sd = np.std(res_) * np.sqrt(max(1 - phi**2, 1e-12))
            exceed = {k: 0 for k in ind}
            for s in range(p.n_surrogates):
                if s % 20 == 0:
                    ctx.check_cancelled()
                if p.surrogate_method == "ar1":
                    e = rng.normal(0, sd, n)
                    z = np.empty(n)
                    z[0] = rng.normal(0, np.std(res_))
                    for i in range(1, n):
                        z[i] = phi * z[i - 1] + e[i]
                else:
                    z = ft_surrogate(res_, rng)
                si = self._rolling(z, w)
                for k, v in si.items():
                    if stats.kendalltau(tt, v)[0] >= taus[k]:
                        exceed[k] += 1
            pvals = {k: (exceed[k] + 1) / (p.n_surrogates + 1) for k in ind}
        out = Out({"time": tt, "indicators": ind, "kendall_tau": taus, "surrogate_p_values": pvals, "window": w,
                   "detrend": p.detrend, "residuals": res_,
                   "interpretation": "Rising variance and lag-1 autocorrelation (tau > 0, small p) are consistent with critical slowing down, "
                                     "but can also arise from changing noise or sampling; they do not prove an approaching transition."})
        out.warnings.append(CAVEAT)
        out.visualizations.append(viz.line("Early-warning indicators", tt, {"variance (scaled)": ind["variance"] / ind["variance"].max(),
                                           "AR(1)": ind["lag1_autocorrelation"]}, "time", "indicator"))
        return out

    # ------------------------------------------------------------------ surrogate test
    @algorithm("surrogate_test", inputs=SurrogateInputs, capabilities=["surrogate_data", "nonlinearity_test", "iaaft"],
               backend="numpy FFT", deterministic=False, complexity="O(n_surrogates * iterations * n log n)",
               references=["Theiler et al. 1992", "Schreiber & Schmitz 1996 (IAAFT)"],
               assumptions=["Null hypothesis: stationary linear Gaussian process, possibly observed through a static monotone transform (IAAFT)"])
    def surrogate_test(self, p: SurrogateInputs, ctx) -> Out:
        """Surrogate-data test for nonlinearity/time-irreversibility using phase-randomised or IAAFT surrogates."""
        x = _series(p.series, min_len=64, max_len=100_000)
        rng = ctx.rng()
        s0 = time_reversal_asymmetry(x, p.lag)
        sur = []
        for k in range(p.n_surrogates):
            if k % 10 == 0:
                ctx.check_cancelled()
                ctx.progress(k / p.n_surrogates, "surrogates")
            z = iaaft_surrogate(x, rng) if p.method == "iaaft" else ft_surrogate(x, rng)
            sur.append(time_reversal_asymmetry(z, p.lag))
        sur = np.array(sur)
        pv = float((1 + np.sum(np.abs(sur) >= abs(s0))) / (p.n_surrogates + 1))
        z = float((s0 - sur.mean()) / sur.std()) if sur.std() > 0 else float("nan")
        out = Out({"statistic": p.statistic, "observed": s0, "surrogate_mean": float(sur.mean()), "surrogate_std": float(sur.std()),
                   "z_score": z, "p_value_two_sided": pv, "reject_linear_null_at_0.05": pv <= 0.05, "method": p.method,
                   "surrogate_values": sur,
                   "interpretation": ("Linear-Gaussian null rejected: evidence of nonlinearity or time irreversibility (not proof of chaos)."
                                      if pv <= 0.05 else "Consistent with a linear Gaussian (possibly rescaled) process.")})
        out.warnings.append("Non-stationarity and end-point mismatch can cause false rejections. " + CAVEAT)
        out.visualizations.append(viz.histogram("Surrogate distribution of the statistic", sur.tolist(), 30))
        return out

    # ------------------------------------------------------------------ synchronisation
    @algorithm("phase_synchronization", inputs=SyncInputs, capabilities=["phase_synchronization", "phase_locking_value", "hilbert_transform"],
               backend="scipy.signal (Butterworth + Hilbert)", deterministic=False, complexity="O(k^2 n log n)",
               references=["Lachaux et al. 1999", "Rosenblum, Pikovsky & Kurths 1996"])
    def phase_synchronization(self, p: SyncInputs, ctx) -> Out:
        """Pairwise n:m phase-locking values from Hilbert phases with circular-shift surrogate significance."""
        X = as_array(p.signals, "signals", 2)
        if X.shape[1] < 64:
            raise InputValidationError("signals need at least 64 samples")
        if X.shape[1] > 500_000:
            raise InputValidationError("signals too long")
        if p.band is not None:
            lo, hi = p.band
            nyq = p.sampling_frequency / 2
            if not 0 < lo < hi < nyq:
                raise InputValidationError("band must satisfy 0 < low < high < fs/2")
            sos = signal.butter(4, [lo, hi], btype="band", fs=p.sampling_frequency, output="sos")
            X = signal.sosfiltfilt(sos, X, axis=1)
        ph = np.angle(signal.hilbert(X - X.mean(1, keepdims=True), axis=1))
        k = X.shape[0]
        n = X.shape[1]
        plv = np.eye(k)
        pv = np.zeros((k, k))
        rng = ctx.rng()
        for i in range(k):
            for j in range(i + 1, k):
                d = p.n * ph[i] - p.m * ph[j]
                v = float(np.abs(np.mean(np.exp(1j * d))))
                plv[i, j] = plv[j, i] = v
                if p.n_surrogates:
                    shifts = rng.integers(n // 10, n - n // 10, p.n_surrogates)
                    sur = [np.abs(np.mean(np.exp(1j * (p.n * ph[i] - p.m * np.roll(ph[j], s))))) for s in shifts]
                    pv[i, j] = pv[j, i] = (1 + np.sum(np.array(sur) >= v)) / (p.n_surrogates + 1)
        out = Out({"plv": plv, "p_values": pv if p.n_surrogates else None, "locking_ratio": f"{p.n}:{p.m}", "band": p.band,
                   "mean_plv_offdiagonal": float(plv[~np.eye(k, dtype=bool)].mean())})
        out.warnings.append("PLV is meaningful for narrow-band signals; volume conduction/common drive also yield high PLV. "
                            "Circular-shift surrogates have little power for strictly periodic signals (shifted copies stay locked).")
        out.visualizations.append(viz.heatmap("Phase-locking value", plv.tolist(), colorscale="Viridis"))
        return out

    # ------------------------------------------------------------------ bifurcation
    @algorithm("bifurcation_analysis", deterministic=False, inputs=BifurcationInputs, capabilities=["bifurcation_analysis", "equilibrium_continuation",
               "stability_analysis", "orbit_diagram"], backend="sympy (derivatives/Jacobians) + scipy.optimize.root",
               complexity="map O(n_values * n_iter); ode O(n_values * n_guesses * solve)",
               assumptions=["Grid-based continuation; equilibria found from multiple initial guesses may be missed"])
    def bifurcation_analysis(self, p: BifurcationInputs, ctx) -> Out:
        """1-D map orbit diagrams with Lyapunov exponents, or ODE equilibria continuation with Jacobian stability over a parameter."""
        vals = np.asarray(p.parameter_values if p.parameter_values is not None else np.linspace(*p.parameter_range, p.n_values), dtype=float)
        fixed = dict(p.fixed_parameters)
        if p.kind == "map":
            if not p.expression:
                raise InputValidationError("expression required for kind='map'")
            names = ["x", p.parameter, *fixed]
            e = parse_expression(p.expression, names)
            de = sp.diff(e, sp.Symbol("x", real=True))
            f = compile_numeric(e, names)
            df = compile_numeric(de, names)
            fv = list(fixed.values())
            x = np.full_like(vals, p.x0)
            with np.errstate(all="ignore"):
                for _ in range(p.transient):
                    x = np.broadcast_to(f(x, vals, *fv), vals.shape).astype(float)
                lyap = np.zeros_like(vals)
                keep = []
                for k in range(p.n_iter):
                    lyap += np.log(np.maximum(np.abs(np.broadcast_to(df(x, vals, *fv), vals.shape)), 1e-300))
                    x = np.broadcast_to(f(x, vals, *fv), vals.shape).astype(float)
                    if k >= p.n_iter - 100:
                        keep.append(x.copy())
            lyap /= p.n_iter
            K = np.array(keep)
            diverged = ~np.all(np.isfinite(K), axis=0)
            out = Out({"kind": "map", "parameter": p.parameter, "values": vals, "lyapunov_exponent": np.where(diverged, np.nan, lyap),
                       "orbit_tail": K.T, "diverged": diverged, "derivative": str(de)})
            if diverged.any():
                out.warnings.append(f"orbit diverged for {int(diverged.sum())} parameter values")
            ok = np.isfinite(K)
            rr = np.broadcast_to(vals, K.shape)[ok]
            out.visualizations.append(viz.scatter("Orbit diagram", rr[:200_000], K[ok][:200_000], xlabel=p.parameter, ylabel="x"))
            out.visualizations.append(viz.line("Lyapunov exponent", vals, {"lambda": np.where(diverged, np.nan, lyap)}, p.parameter, "lambda"))
            return out
        if not p.equations:
            raise InputValidationError("equations required for kind='ode'")
        state = list(p.equations)
        names = [*state, p.parameter, *fixed]
        exprs = [parse_expression(p.equations[v], names) for v in state]
        J = sp.Matrix(exprs).jacobian([sp.Symbol(v, real=True) for v in state])
        F = compile_numeric(sp.Tuple(*exprs), names)
        Jf = compile_numeric(sp.Tuple(*list(J)), names)
        fv = list(fixed.values())
        rng = ctx.rng()
        d = len(state)
        guesses = rng.uniform(p.guess_range[0], p.guess_range[1], (p.n_guesses, d))
        guesses[0] = 0.0
        branches = []
        for k, mu in enumerate(vals):
            if k % 20 == 0:
                ctx.check_cancelled()
                ctx.progress(k / len(vals), "continuation")
            found = []
            for g in guesses:
                sol = optimize.root(lambda y, mu=mu: np.array(F(*y, mu, *fv), dtype=float), g,
                                    jac=lambda y, mu=mu: np.array(Jf(*y, mu, *fv), dtype=float).reshape(d, d), tol=1e-12)
                if sol.success and np.all(np.isfinite(sol.x)) and np.max(np.abs(F(*sol.x, mu, *fv))) < 1e-8:
                    if not any(np.allclose(sol.x, f_, atol=1e-6) for f_ in found):
                        found.append(sol.x)
            for eq in found:
                ev = np.linalg.eigvals(np.array(Jf(*eq, mu, *fv), dtype=float).reshape(d, d))
                mx = float(np.max(ev.real))
                branches.append({"parameter": float(mu), "equilibrium": eq.tolist(), "eigenvalues_real": ev.real.tolist(),
                                 "eigenvalues_imag": ev.imag.tolist(),
                                 "stability": "stable" if mx < -1e-9 else "unstable" if mx > 1e-9 else "non-hyperbolic"})
        counts = []
        for mu in vals:
            pts = [b for b in branches if b["parameter"] == float(mu)]
            counts.append((len(pts), sum(b["stability"] == "stable" for b in pts)))
        events = []
        for k in range(1, len(vals)):
            if counts[k] != counts[k - 1]:
                kind = "change in number of equilibria (fold/pitchfork/transcritical)" if counts[k][0] != counts[k - 1][0] else \
                    "stability change (possible Hopf or transcritical)"
                events.append({"between": [float(vals[k - 1]), float(vals[k])], "from": counts[k - 1], "to": counts[k], "type": kind})
        out = Out({"kind": "ode", "parameter": p.parameter, "equilibria": branches, "candidate_bifurcations": events,
                   "jacobian": [[str(c) for c in J.row(i)] for i in range(d)],
                   "counts_format": "(number of equilibria, number stable)"})
        out.warnings.append("Grid-based detection: bifurcation locations are bracketed, not located exactly; periodic orbits are not tracked.")
        for i, v in enumerate(state[:3]):
            st = [b for b in branches if b["stability"] == "stable"]
            un = [b for b in branches if b["stability"] != "stable"]
            out.visualizations.append({"kind": "plotly", "title": f"Equilibria of {v}", "figure": {"data": [
                {"type": "scatter", "mode": "markers", "name": "stable", "x": [b["parameter"] for b in st], "y": [b["equilibrium"][i] for b in st]},
                {"type": "scatter", "mode": "markers", "name": "unstable", "x": [b["parameter"] for b in un], "y": [b["equilibrium"][i] for b in un],
                 "marker": {"symbol": "circle-open"}}], "layout": {"title": {"text": f"Bifurcation diagram ({v})"}}}})
        return out

    # ------------------------------------------------------------------ attractor reconstruction
    @staticmethod
    def _ami(x: np.ndarray, lag: int, bins: int) -> float:
        h, _, _ = np.histogram2d(x[:-lag], x[lag:], bins=bins)
        pxy = h / h.sum()
        px, py = pxy.sum(1), pxy.sum(0)
        nz = pxy > 0
        return float(np.sum(pxy[nz] * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz])))

    @staticmethod
    def _fnn(x: np.ndarray, lag: int, max_dim: int, rtol: float = 10.0, atol: float = 2.0) -> list[float]:
        Ra = np.std(x)
        fr = []
        for d in range(1, max_dim + 1):
            E = embed(x, d + 1, lag)
            Ed = E[:, :d]
            tree = cKDTree(Ed)
            dist, idx = tree.query(Ed, k=2)
            dd, j = dist[:, 1], idx[:, 1]
            dd = np.maximum(dd, 1e-12)
            extra = np.abs(E[:, d] - E[j, d])
            false = (extra / dd > rtol) | (np.sqrt(dd**2 + extra**2) / Ra > atol)
            fr.append(float(false.mean()))
        return fr

    @algorithm("attractor_reconstruction", inputs=AttractorInputs, capabilities=["delay_embedding", "false_nearest_neighbours",
               "mutual_information"], backend="numpy + scipy.spatial.cKDTree", complexity="O(max_dim * n log n + max_lag * n)",
               references=["Takens 1981", "Fraser & Swinney 1986", "Kennel, Brown & Abarbanel 1992"])
    def attractor_reconstruction(self, p: AttractorInputs, ctx) -> Out:
        """Choose delay by first minimum of average mutual information and dimension by false nearest neighbours; return the embedding."""
        x = _series(p.series, min_len=200, max_len=100_000)
        lags = list(range(1, min(p.max_lag, len(x) // 4) + 1))
        ami = [self._ami(x, k, p.bins) for k in lags]
        if p.lag is not None:
            lag = p.lag
        else:
            lag = lags[-1]
            for i in range(1, len(ami) - 1):
                if ami[i] < ami[i - 1] and ami[i] <= ami[i + 1]:
                    lag = lags[i]
                    break
            else:
                below = [lags[i] for i, v in enumerate(ami) if v < ami[0] / np.e]
                lag = below[0] if below else lags[-1]
        fnn = self._fnn(x, lag, min(p.max_dim, (len(x) - 1) // lag - 1))
        dim = next((d + 1 for d, f in enumerate(fnn) if f < p.fnn_threshold), len(fnn))
        E = embed(x, dim, lag)
        out = Out({"lag": lag, "embedding_dimension": dim, "ami": {"lag": lags, "mutual_information": ami},
                   "false_nearest_neighbour_fraction": {"dim": list(range(1, len(fnn) + 1)), "fraction": fnn},
                   "embedding": E[:5000], "embedding_truncated": len(E) > 5000})
        out.check("fnn_criterion_met", fnn[dim - 1] < p.fnn_threshold if dim - 1 < len(fnn) else False, fnn, severity="warning")
        out.visualizations.append(viz.line("Average mutual information", lags, {"AMI": ami}, "lag", "nats", mode="lines+markers"))
        out.visualizations.append(viz.line("False nearest neighbours", list(range(1, len(fnn) + 1)), {"FNN fraction": fnn}, "dimension", "fraction",
                                           mode="lines+markers"))
        if dim >= 3:
            e = E[:5000]
            out.visualizations.append(viz.scatter3d("Reconstructed attractor", e[:, 0], e[:, 1], e[:, 2]))
        elif dim == 2:
            out.visualizations.append(viz.scatter("Reconstructed attractor", E[:5000, 0], E[:5000, 1]))
        return out

    # ------------------------------------------------------------------ emergence
    @algorithm("emergence_metrics", inputs=EmergenceInputs, capabilities=["statistical_complexity", "multiscale_entropy",
               "integration", "o_information"], backend="numpy (+ antropy for sample entropy)", requires=["antropy"],
               complexity="O(n log n + k^3)",
               references=["Rosso et al. 2007, PRL 99:154102 (complexity-entropy plane)", "Rosas et al. 2019, PRE 100:032305 (O-information)",
                           "Costa et al. 2002 (MSE)"],
               assumptions=["O-information and total correlation use a Gaussian (linear) approximation"])
    def emergence_metrics(self, p: EmergenceInputs, ctx) -> Out:
        """Self-organisation/emergence proxies: complexity-entropy plane, multiscale entropy, Gaussian total correlation and O-information."""
        import antropy as ant

        if p.series is None and p.multivariate is None:
            raise InputValidationError("provide series and/or multivariate")
        res: dict[str, Any] = {}
        out = Out(res)
        if p.series is not None:
            x = _series(p.series, min_len=100, max_len=100_000)
            P = ordinal_distribution(x, p.order, p.delay)
            H, C = lmc_complexity(P)
            res["permutation_entropy_normalized"] = H
            res["statistical_complexity_jensen_shannon"] = C
            res["missing_ordinal_patterns"] = int(np.sum(P == 0))
            tol = 0.15 * float(np.std(x))
            mse = []
            for s in range(1, p.max_scale + 1):
                m = len(x) // s
                if m < 50:
                    break
                v = float(_with_quiet(ant.sample_entropy, x[: m * s].reshape(m, s).mean(1), order=2, tolerance=tol))
                mse.append(v if np.isfinite(v) else None)
            res["multiscale_entropy"] = mse
            fin = [v for v in mse if v is not None]
            res["complexity_index_mse"] = float(np.sum(fin)) if fin else None
            res["plane_reading"] = ("high H, low C: noise-like" if H > 0.9 and C < 0.15 else
                                    "low H: regular/periodic" if H < 0.5 else "intermediate H with elevated C: structured, possibly deterministic")
            out.visualizations.append(viz.scatter("Complexity-entropy plane", [H], [C], xlabel="normalised permutation entropy H",
                                                  ylabel="statistical complexity C"))
        if p.multivariate is not None:
            X = as_array(p.multivariate, "multivariate", 2)
            k = X.shape[0]
            if k < 2 or k > 50 or X.shape[1] < 3 * k:
                raise InputValidationError("multivariate must be k x n with 2 <= k <= 50 and n >= 3k")
            Cm = np.corrcoef(X)
            sign, logdet = np.linalg.slogdet(Cm)
            if sign <= 0:
                raise InputValidationError("singular correlation matrix (collinear variables)")

            def Hg(idx):
                if not len(idx):
                    return 0.0
                s, ld = np.linalg.slogdet(Cm[np.ix_(idx, idx)])
                return 0.5 * (len(idx) * np.log(2 * np.pi * np.e) + ld)

            all_idx = list(range(k))
            Hx = Hg(all_idx)
            tc = float(sum(Hg([i]) for i in all_idx) - Hx)
            omega = float((k - 2) * Hx + sum(Hg([i]) - Hg([j for j in all_idx if j != i]) for i in all_idx)) if k >= 3 else None
            res["gaussian_total_correlation_nats"] = tc
            res["o_information_nats"] = omega
            res["o_information_reading"] = (None if omega is None else "redundancy-dominated (Omega > 0)" if omega > 0 else
                                            "synergy-dominated (Omega < 0)")
        out.warnings.append("These are descriptive proxies; they do not by themselves demonstrate emergence or self-organisation. " + CAVEAT)
        return out

    # ------------------------------------------------------------------ combined assessment
    @algorithm("assess_dynamics", inputs=AssessInputs, capabilities=["dynamics_assessment", "chaos_indicators", "multi_indicator_summary"],
               backend="nolds + antropy + numpy surrogates", requires=["nolds", "antropy"], deterministic=False, long_running=True,
               complexity="O(n^2) (bounded by max_points_expensive)")
    def assess_dynamics(self, p: AssessInputs, ctx) -> Out:
        """Multi-indicator assessment (surrogate test, Lyapunov, 0-1 test, correlation dimension, entropies, DFA) with a cautious summary."""
        import antropy as ant
        nolds = _nolds()

        x = _series(p.series, min_len=200, max_len=100_000)
        rng = ctx.rng()
        xs = x[: p.max_points_expensive]
        ind: dict[str, Any] = {}
        ctx.progress(0.05, "surrogates")
        s0 = time_reversal_asymmetry(xs)
        surs = [iaaft_surrogate(xs, rng) for _ in range(p.n_surrogates)]
        sur = np.array([time_reversal_asymmetry(z) for z in surs])
        pv = float((1 + np.sum(np.abs(sur) >= abs(s0))) / (p.n_surrogates + 1))
        ind["surrogate_test"] = {"statistic": "time-reversal asymmetry", "p_value": pv, "reject_linear_null": pv <= 0.05}
        ctx.check_cancelled()
        ctx.progress(0.3, "lyapunov")

        def lyap(z):
            try:
                return float(_with_quiet(nolds.lyap_r, z, emb_dim=p.emb_dim, fit="poly", min_tsep=10))
            except Exception:  # noqa: BLE001 - nolds raises several error types
                return float("nan")

        lam = lyap(xs)
        lam_sur = [lyap(z) for z in surs[:5]]
        ind["largest_lyapunov_rosenstein"] = lam
        ind["lyapunov_on_5_iaaft_surrogates"] = lam_sur
        ctx.progress(0.5, "0-1 test")
        K = zero_one_test(xs[:2000], rng)
        ind["zero_one_test_K"] = K
        ctx.check_cancelled()
        ctx.progress(0.6, "correlation dimension")
        cds = [correlation_dimension_quantile(xs, m, 1) for m in (2, 4, 6, 8)]
        ind["correlation_dimension_vs_embedding"] = {"emb_dim": [2, 4, 6, 8], "D2": cds}
        saturates = bool(np.all(np.isfinite(cds)) and cds[-1] - cds[1] < 1.0 and cds[-1] < 4.0)
        ind["correlation_dimension_saturates"] = saturates
        ctx.progress(0.8, "entropies")
        ind["permutation_entropy_normalized"] = float(ant.perm_entropy(x, order=4, normalize=True))
        ind["spectral_entropy_normalized"] = float(ant.spectral_entropy(x, sf=1.0, method="welch", normalize=True))
        ind["sample_entropy"] = float(_with_quiet(ant.sample_entropy, xs, order=2))
        H, C = lmc_complexity(ordinal_distribution(x, 5, 1))
        ind["statistical_complexity"] = C
        try:
            ind["dfa_alpha"] = float(_with_quiet(nolds.dfa, x, fit_exp="poly"))
        except Exception:  # noqa: BLE001
            ind["dfa_alpha"] = None
        lam_ok = bool(np.isfinite(lam) and lam > 0.01 and (not np.all(np.isfinite(lam_sur)) or lam > max(lam_sur)))
        votes = {"nonlinearity (surrogate rejection)": ind["surrogate_test"]["reject_linear_null"],
                 "positive Lyapunov estimate exceeding surrogates": lam_ok,
                 "0-1 test K > 0.8": bool(np.isfinite(K) and K > 0.8),
                 "low-dimensional saturating D2": saturates}
        n_yes = sum(votes.values())
        regular = ind["spectral_entropy_normalized"] < 0.3 or (saturates and cds[-1] < 1.2 and not lam_ok)
        if regular and not votes["0-1 test K > 0.8"]:
            summary = "Indicators suggest regular (periodic or quasi-periodic) dynamics."
        elif not votes["nonlinearity (surrogate rejection)"]:
            summary = ("The linear-Gaussian surrogate null is not rejected: no consistent evidence beyond a linear stochastic process "
                       "(positive Lyapunov estimates and K ~ 1 also arise for noise).")
        elif n_yes == 4:
            summary = ("All four chaos-related indicators agree; the data are consistent with low-dimensional deterministic chaos, "
                       "though noise, non-stationarity and finite length still warrant caution.")
        elif n_yes >= 2:
            summary = "Mixed evidence: nonlinearity is detected and some indicators point to deterministic structure; inconclusive."
        else:
            summary = "Nonlinearity detected but other chaos indicators are not supportive."
        out = Out({"indicators": ind, "indicator_votes": votes, "n_supporting": n_yes, "qualitative_summary": summary,
                   "caveat": CAVEAT, "n_used_for_expensive": len(xs)})
        out.warnings.append(CAVEAT)
        out.visualizations.append(viz.bar("Chaos-indicator votes", list(votes), [int(v) for v in votes.values()], "supports (1) / not (0)"))
        tt, xx = downsample(np.arange(len(x)), x)
        out.visualizations.append(viz.line("Series", tt, {"x": xx}, "index", "x"))
        return out
