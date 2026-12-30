"""Engine 22 — Uncertainty Quantification Engine: Monte Carlo and first-order (delta-method)
propagation, `uncertainties` backend, polynomial chaos expansion with Sobol indices, bootstrap,
ensemble spread, aleatoric/epistemic decomposition and reliability analysis."""

from __future__ import annotations

import itertools
from math import factorial
from typing import Literal

import numpy as np
import sympy as sp
from numpy.polynomial import hermite_e, legendre
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array


class Dist(BaseModel):
    """Input distribution. Parameters by type: normal(mean, std); uniform(low, high); lognormal(mu, sigma of log);
    triangular(low, mode, high); beta(a, b, low=0, high=1); gamma(shape, scale); constant(value)."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["normal", "uniform", "lognormal", "triangular", "beta", "gamma", "constant"]
    mean: float | None = None
    std: float | None = Field(None, ge=0)
    low: float | None = None
    high: float | None = None
    mode: float | None = None
    mu: float | None = None
    sigma: float | None = Field(None, gt=0)
    a: float | None = Field(None, gt=0)
    b: float | None = Field(None, gt=0)
    shape: float | None = Field(None, gt=0)
    scale: float | None = Field(None, gt=0)
    value: float | None = None


def _need(d: Dist, *names: str):
    vals = [getattr(d, n) for n in names]
    if any(v is None for v in vals):
        raise InputValidationError(f"{d.type} distribution needs {list(names)}")
    return vals


def _frozen(d: Dist):
    """Return (frozen scipy distribution or None for constant, constant value)."""
    t = d.type
    if t == "constant":
        return None, _need(d, "value")[0]
    if t == "normal":
        m, s = _need(d, "mean", "std")
        if s <= 0:
            raise InputValidationError("normal std must be > 0 (use type 'constant' for a fixed value)")
        return stats.norm(m, s), None
    if t == "uniform":
        lo, hi = _need(d, "low", "high")
        if hi <= lo:
            raise InputValidationError("uniform needs high > low")
        return stats.uniform(lo, hi - lo), None
    if t == "lognormal":
        mu, s = _need(d, "mu", "sigma")
        return stats.lognorm(s, scale=np.exp(mu)), None
    if t == "triangular":
        lo, mo, hi = _need(d, "low", "mode", "high")
        if not lo <= mo <= hi or hi <= lo:
            raise InputValidationError("triangular needs low <= mode <= high, low < high")
        return stats.triang((mo - lo) / (hi - lo), lo, hi - lo), None
    if t == "beta":
        a, b = _need(d, "a", "b")
        lo, hi = d.low if d.low is not None else 0.0, d.high if d.high is not None else 1.0
        return stats.beta(a, b, lo, hi - lo), None
    sh, sc = _need(d, "shape", "scale")
    return stats.gamma(sh, scale=sc), None


def _sample(inputs: dict[str, Dist], n: int, rng, corr: list[list[float]] | None = None) -> dict[str, np.ndarray]:
    """Sample inputs; optional correlation imposed with a Gaussian copula (rank correlation approx.)."""
    names = list(inputs)
    k = len(names)
    Z = rng.standard_normal((n, k))
    if corr is not None:
        R = as_array(corr, "correlation", 2)
        if R.shape != (k, k) or not np.allclose(R, R.T) or not np.allclose(np.diag(R), 1):
            raise InputValidationError(f"correlation must be a symmetric {k}x{k} matrix with unit diagonal")
        try:
            L = np.linalg.cholesky(R)
        except np.linalg.LinAlgError:
            raise InputValidationError("correlation matrix is not positive definite") from None
        Z = Z @ L.T
    U = stats.norm.cdf(Z)
    out = {}
    for i, name in enumerate(names):
        fr, const = _frozen(inputs[name])
        if fr is None:
            out[name] = np.full(n, const)
        elif inputs[name].type == "normal":
            out[name] = fr.mean() + fr.std() * Z[:, i]  # exact, avoids cdf/ppf round-off
        else:
            out[name] = fr.ppf(np.clip(U[:, i], 1e-16, 1 - 1e-16))
    return out


def _model(expression: str, names: list[str]):
    expr = parse_expression(expression, names)
    fn = compile_numeric(expr, names)

    def f(samples: dict[str, np.ndarray]) -> np.ndarray:
        n = len(next(iter(samples.values())))
        with np.errstate(all="ignore"):
            y = np.broadcast_to(fn(*[samples[k] for k in names]), (n,)).astype(float)
        return y

    return expr, f


def _summary(y: np.ndarray, level: float) -> dict:
    a = (1 - level) / 2
    q = np.quantile(y, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, a, 1 - a])
    return {"mean": float(y.mean()), "std": float(y.std(ddof=1)), "variance": float(y.var(ddof=1)),
            "skewness": float(stats.skew(y)), "quantiles": dict(zip(["p01", "p05", "p25", "p50", "p75", "p95", "p99"], q[:7].tolist(), strict=True)),
            "interval": [float(q[7]), float(q[8])], "level": level,
            "mean_standard_error": float(y.std(ddof=1) / np.sqrt(y.size))}


class MCInputs(Inputs):
    expression: str = Field(..., description="model Y = f(inputs) as a safe expression")
    inputs: dict[str, Dist]
    correlation: list[list[float]] | None = Field(None, description="input correlation (Gaussian copula), order of 'inputs'")
    n_samples: int = Field(20_000, ge=100, le=2_000_000)
    level: float = Field(0.95, gt=0, lt=1)


class LinearInputs(Inputs):
    expression: str
    means: dict[str, float]
    std: dict[str, float] | None = Field(None, description="standard deviations (independent inputs)")
    covariance: list[list[float]] | None = Field(None, description="full covariance matrix in the order of 'means'")
    level: float = Field(0.95, gt=0, lt=1)


class UncertaintiesInputs(Inputs):
    expression: str
    means: dict[str, float]
    std: dict[str, float] | None = None
    covariance: list[list[float]] | None = None


class PCEInputs(Inputs):
    expression: str
    inputs: dict[str, Dist] = Field(..., description="independent normal or uniform inputs")
    degree: int = Field(3, ge=1, le=8)
    oversampling: float = Field(3.0, ge=1.5, le=20)
    n_validation: int = Field(2000, ge=0, le=100_000)


class BootInputs(Inputs):
    data: list[float] = Field(..., min_length=5, max_length=1_000_000)
    statistic: Literal["mean", "median", "std", "quantile"] = "mean"
    quantile: float = Field(0.9, gt=0, lt=1)
    n_resamples: int = Field(2000, ge=100, le=50_000)
    level: float = Field(0.95, gt=0, lt=1)


class EnsembleInputs(Inputs):
    predictions: list[list[float]] = Field(..., description="ensemble members x points (each member's predictions)")
    member_variances: list[list[float]] | None = Field(None, description="optional per-member predictive variances (same shape)")
    x: list[float] | None = None
    level: float = Field(0.95, gt=0, lt=1)


class NestedInputs(Inputs):
    expression: str
    epistemic: dict[str, Dist] = Field(..., description="inputs with reducible (knowledge) uncertainty: outer loop")
    aleatoric: dict[str, Dist] = Field(..., description="inputs with irreducible variability: inner loop")
    n_outer: int = Field(200, ge=10, le=5000)
    n_inner: int = Field(500, ge=10, le=20000)
    level: float = Field(0.95, gt=0, lt=1)


class ReliabilityInputs(Inputs):
    limit_state: str = Field(..., description="g(x); failure when g < 0")
    inputs: dict[str, Dist]
    correlation: list[list[float]] | None = None
    n_samples: int = Field(100_000, ge=1000, le=5_000_000)
    level: float = Field(0.95, gt=0, lt=1)


def _cov(means: dict[str, float], std: dict[str, float] | None, covariance) -> np.ndarray:
    names = list(means)
    if covariance is not None:
        C = as_array(covariance, "covariance", 2)
        if C.shape != (len(names),) * 2 or not np.allclose(C, C.T):
            raise InputValidationError("covariance must be symmetric with one row per variable")
        if np.linalg.eigvalsh(C).min() < -1e-12 * max(1.0, np.abs(C).max()):
            raise InputValidationError("covariance is not positive semidefinite")
        return C
    if std is None or set(std) != set(names):
        raise InputValidationError("give 'std' for every variable or a 'covariance' matrix")
    if any(v < 0 for v in std.values()):
        raise InputValidationError("std must be non-negative")
    return np.diag([std[k] ** 2 for k in names])


# ---------------------------------------------------------------- PCE helpers
def _multi_indices(d: int, p: int) -> list[tuple[int, ...]]:
    idx = [a for a in itertools.product(range(p + 1), repeat=d) if sum(a) <= p] if d <= 6 else None
    if idx is None:  # build total-degree set incrementally for higher d
        idx = [(0,) * d]
        for total in range(1, p + 1):
            for c in itertools.combinations_with_replacement(range(d), total):
                a = [0] * d
                for j in c:
                    a[j] += 1
                idx.append(tuple(a))
    return sorted(set(idx), key=lambda a: (sum(a), a[::-1]))


def _orthonormal_1d(kind: str, deg: int, xi: np.ndarray) -> np.ndarray:
    c = np.zeros(deg + 1)
    c[deg] = 1
    if kind == "normal":  # probabilists' Hermite He_n, E[He_n^2] = n!
        return hermite_e.hermeval(xi, c) / np.sqrt(factorial(deg))
    return legendre.legval(xi, c) * np.sqrt(2 * deg + 1)  # Legendre on [-1,1] w.r.t. uniform density


class UncertaintyEngine(Engine):
    id = "uncertainty"
    number = 22
    name = "Uncertainty Quantification Engine"
    description = ("Forward uncertainty quantification: Monte Carlo propagation with correlated inputs, first-order "
                   "(delta-method) propagation with exact symbolic derivatives, the `uncertainties` package backend, "
                   "regression-based polynomial chaos expansion with Sobol indices, bootstrap and ensemble intervals, "
                   "aleatoric vs epistemic decomposition by nested sampling, and Monte Carlo reliability analysis.")
    subsystem = "uncertainty-and-sensitivity"
    domains = ["engineering", "physics", "climate", "metrology", "finance", "biology", "risk"]
    primary_packages = ["numpy", "scipy", "sympy", "uncertainties"]
    optional_packages = ["chaospy", "openturns", "UQpy"]
    data_modalities = ["expressions", "distributions", "ensembles", "samples"]
    assumptions = ["Input distributions are specified correctly; results inherit any misspecification.",
                   "Correlations are imposed with a Gaussian copula (exact Pearson correlation only for normal marginals)."]
    limitations = ["Models are safe expressions; black-box simulators should be wrapped via the sensitivity engine's engine-model interface.",
                   "Polynomial chaos supports independent normal and uniform inputs only.",
                   "Reliability uses crude Monte Carlo; very small failure probabilities (< 1e-5) need many samples."]
    planned = ["FORM/SORM reliability methods", "subset simulation / importance sampling for rare events",
               "PCE for arbitrary marginals (Askey scheme, Nataf transform)", "Bayesian model calibration (inverse UQ)",
               "chaospy/OpenTURNS adapters"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Y = 2 X1 + 3 X2 with X1~N(1,0.5^2), X2~N(2,0.2^2): MC and linear variance equal 1.36 analytically; "
                 "Y = X1 X2 exact variance mu1^2 s2^2 + mu2^2 s1^2 + s1^2 s2^2 recovered by MC and PCE; PCE Sobol indices of a "
                 "linear model equal a_i^2 s_i^2 / Var(Y).")

    @algorithm("monte_carlo_propagation", deterministic=False, inputs=MCInputs, capabilities=["uncertainty_propagation", "monte_carlo", "prediction_intervals"],
               backend="numpy sampling + Gaussian copula", complexity="O(N * cost(f))",
               assumptions=["Inputs are specified by their marginal distributions and (optionally) a correlation matrix"])
    def monte_carlo_propagation(self, p: MCInputs, ctx) -> Out:
        """Propagate input distributions through a model by Monte Carlo sampling."""
        names = list(p.inputs)
        _, f = _model(p.expression, names)
        X = _sample(p.inputs, p.n_samples, ctx.rng(), p.correlation)
        y = f(X)
        bad = ~np.isfinite(y)
        out = Out({})
        if bad.any():
            out.warnings.append(f"{int(bad.sum())} samples gave non-finite outputs and were dropped.")
            y = y[~bad]
        if y.size < 10:
            raise InputValidationError("model output non-finite for almost all samples")
        s = _summary(y, p.level)
        z = stats.norm.ppf(0.975)
        half = np.arange(1, 21) * (y.size // 20)
        running = [float(y[:k].mean()) for k in half]
        s["convergence"] = {"n": half.tolist(), "running_mean": running}
        corr_in = {k: float(np.corrcoef(X[k][~bad], y)[0, 1]) if np.std(X[k]) > 0 else 0.0 for k in names}
        s["input_output_correlation"] = corr_in
        s["n_samples"] = int(y.size)
        out.outputs.update(s)
        out.uncertainty.append(UncertaintyEstimate(quantity="Y", estimate=s["mean"], lower=s["interval"][0], upper=s["interval"][1],
                                                   std=s["std"], level=p.level, kind="prediction_interval", source="mixed",
                                                   method="Monte Carlo propagation",
                                                   interpretation="Central interval containing `level` of the output distribution induced by input uncertainty."))
        out.uncertainty.append(UncertaintyEstimate(quantity="E[Y]", estimate=s["mean"], std=s["mean_standard_error"],
                                                   lower=s["mean"] - z * s["mean_standard_error"], upper=s["mean"] + z * s["mean_standard_error"],
                                                   level=0.95, kind="confidence_interval", source="numerical", method="CLT",
                                                   interpretation="Monte Carlo sampling error of the estimated mean."))
        out.visualizations.append(viz.histogram("Output distribution", y[:20000].tolist(), nbins=50))
        out.visualizations.append(viz.line("Running mean", half.tolist(), {"mean": running}, "n samples", "E[Y]"))
        return out

    @algorithm("linear_propagation", inputs=LinearInputs, capabilities=["uncertainty_propagation", "delta_method", "error_propagation"],
               backend="sympy exact gradient (first-order Taylor / GUM)", complexity="O(d^2)",
               assumptions=["Model is approximately linear over the input uncertainty range", "Output approximately normal for the interval"])
    def linear_propagation(self, p: LinearInputs, ctx) -> Out:
        """First-order (delta-method / GUM) propagation Var(Y) = J Sigma J^T with correlated inputs."""
        names = list(p.means)
        expr = parse_expression(p.expression, names)
        C = _cov(p.means, p.std, p.covariance)
        syms = [sp.Symbol(k, real=True) for k in names]
        point = [p.means[k] for k in names]
        grad_sym = [sp.diff(expr, s) for s in syms]
        J = np.array([float(compile_numeric(g, names)(*point)) for g in grad_sym])
        y0 = float(compile_numeric(expr, names)(*point))
        var = float(J @ C @ J)
        H = sp.hessian(expr, syms)
        Hn = np.array(compile_numeric(H, names)(*point), dtype=float).reshape(len(names), len(names))
        bias2 = 0.5 * float(np.sum(Hn * C))
        contrib = {k: float(J[i] * (C @ J)[i]) for i, k in enumerate(names)}
        z = stats.norm.ppf(0.5 + p.level / 2)
        sd = np.sqrt(max(var, 0))
        res = {"value_at_mean": y0, "variance": var, "std": sd, "gradient": dict(zip(names, J.tolist(), strict=True)),
               "gradient_symbolic": dict(zip(names, map(str, grad_sym), strict=True)), "variance_contributions": contrib,
               "contribution_fractions": {k: v / var if var > 0 else None for k, v in contrib.items()},
               "second_order_mean_correction": bias2, "interval": [y0 - z * sd, y0 + z * sd], "level": p.level}
        out = Out(res)
        nonlin = abs(bias2) / sd if sd > 0 else 0.0
        out.check("linearization_adequate", nonlin < 0.1, {"second_order_bias_over_std": nonlin}, severity="warning")
        if nonlin >= 0.1:
            out.warnings.append("Second-order mean correction exceeds 10% of the standard deviation: model is noticeably "
                                "nonlinear over the input range; prefer monte_carlo_propagation.")
        out.uncertainty.append(UncertaintyEstimate(quantity="Y", estimate=y0, std=sd, lower=y0 - z * sd, upper=y0 + z * sd, level=p.level,
                                                   kind="prediction_interval", source="mixed", method="first-order Taylor (delta method)",
                                                   interpretation="Normal-approximation interval of Y from linearized propagation of input covariance."))
        out.visualizations.append(viz.bar("Variance contributions", names, list(contrib.values()), "J_i (Sigma J)_i"))
        return out

    @algorithm("uncertainties_propagation", inputs=UncertaintiesInputs, capabilities=["uncertainty_propagation", "error_propagation"],
               backend="uncertainties (linear error propagation with correlation tracking)", requires=["uncertainties"],
               assumptions=["First-order (linear) propagation"])
    def uncertainties_propagation(self, p: UncertaintiesInputs, ctx) -> Out:
        """Linear error propagation via the `uncertainties` package (for cross-checking the delta method)."""
        from uncertainties import correlated_values, ufloat, umath

        names = list(p.means)
        expr = parse_expression(p.expression, names)
        C = _cov(p.means, p.std, p.covariance)
        if p.covariance is not None:
            vals = correlated_values([p.means[k] for k in names], C.tolist())
        else:
            vals = [ufloat(p.means[k], float(np.sqrt(C[i, i]))) for i, k in enumerate(names)]
        mapping = {n: getattr(umath, n) for n in ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh",
                                                    "tanh", "exp", "log", "sqrt", "erf", "gamma", "floor", "ceil")}
        mapping["Abs"] = abs
        fn = sp.lambdify([sp.Symbol(k, real=True) for k in names], expr, modules=[mapping, "math"])
        try:
            y = fn(*vals)
        except Exception as exc:  # function unsupported by uncertainties
            raise InputValidationError(f"expression not supported by the uncertainties backend: {exc}") from None
        nominal = float(getattr(y, "nominal_value", y))
        sd = float(getattr(y, "std_dev", 0.0))
        comps = {}
        if hasattr(y, "error_components"):
            for var, c in y.error_components().items():
                for k, v in zip(names, vals, strict=True):
                    if p.covariance is None and var is v:
                        comps[k] = float(c)
        out = Out({"nominal": nominal, "std": sd, "error_components": comps or None,
                   "note": "error_components are per-input contributions to sigma (independent inputs only)"})
        out.uncertainty.append(UncertaintyEstimate(quantity="Y", estimate=nominal, std=sd, kind="standard_error", source="mixed",
                                                   method="uncertainties (linear propagation)",
                                                   interpretation="First-order standard uncertainty of Y."))
        return out

    @algorithm("polynomial_chaos", deterministic=False, inputs=PCEInputs, capabilities=["polynomial_chaos_expansion", "surrogate_model", "sobol_indices"],
               backend="numpy least-squares PCE (Hermite / Legendre)", complexity="O(N P^2), P = C(d+p, p)",
               assumptions=["Independent normal or uniform inputs", "Model is smooth enough for a total-degree polynomial surrogate"])
    def polynomial_chaos(self, p: PCEInputs, ctx) -> Out:
        """Regression-based PCE: mean, variance and first/total Sobol indices from the coefficients."""
        names = list(p.inputs)
        d = len(names)
        if d > 10:
            raise InputValidationError("polynomial_chaos supports at most 10 inputs")
        kinds, loc, half = [], [], []
        for k in names:
            di = p.inputs[k]
            if di.type == "normal":
                m, s = _need(di, "mean", "std")
                kinds.append("normal")
                loc.append(m)
                half.append(s)
            elif di.type == "uniform":
                lo, hi = _need(di, "low", "high")
                kinds.append("uniform")
                loc.append((lo + hi) / 2)
                half.append((hi - lo) / 2)
            else:
                raise InputValidationError("polynomial_chaos supports only normal and uniform inputs")
        alphas = _multi_indices(d, p.degree)
        P = len(alphas)
        if P > 2000:
            raise InputValidationError(f"{P} basis terms; reduce degree or number of inputs")
        N = int(np.ceil(p.oversampling * P))
        rng = ctx.rng()
        _, f = _model(p.expression, names)

        def germ(n):
            return np.column_stack([rng.standard_normal(n) if kk == "normal" else rng.uniform(-1, 1, n) for kk in kinds])

        def phys(xi):
            return {k: loc[i] + half[i] * xi[:, i] for i, k in enumerate(names)}

        def design(xi):
            cache = {}
            Psi = np.ones((xi.shape[0], P))
            for j, a in enumerate(alphas):
                for i, deg in enumerate(a):
                    if deg:
                        key = (i, deg)
                        if key not in cache:
                            cache[key] = _orthonormal_1d(kinds[i], deg, xi[:, i])
                        Psi[:, j] *= cache[key]
            return Psi

        xi = germ(N)
        y = f(phys(xi))
        if not np.all(np.isfinite(y)):
            raise InputValidationError("model output is non-finite at some sample points")
        Psi = design(xi)
        c, *_ = np.linalg.lstsq(Psi, y, rcond=None)
        resid = y - Psi @ c
        hat = np.einsum("ij,ji->i", Psi, np.linalg.pinv(Psi))
        loo = float(np.mean((resid / np.clip(1 - hat, 1e-10, None)) ** 2) / max(y.var(), 1e-300))
        var = float(np.sum(c[1:] ** 2))
        A = np.array(alphas)
        S1, ST = {}, {}
        for i, k in enumerate(names):
            only_i = (A[:, i] > 0) & (A.sum(axis=1) == A[:, i])
            with_i = A[:, i] > 0
            S1[k] = float(np.sum(c[only_i] ** 2) / var) if var > 0 else 0.0
            ST[k] = float(np.sum(c[with_i] ** 2) / var) if var > 0 else 0.0
        res = {"mean": float(c[0]), "variance": var, "std": float(np.sqrt(var)), "first_order_sobol": S1, "total_sobol": ST,
               "n_terms": P, "n_samples": N, "degree": p.degree, "loo_relative_error": loo,
               "coefficients": [{"multi_index": list(a), "coefficient": float(ci)} for a, ci in zip(alphas, c, strict=True)
                                if abs(ci) > 1e-12 * max(1.0, abs(c).max())][:500],
               "basis": {k: ("orthonormal probabilists' Hermite" if kk == "normal" else "orthonormal Legendre")
                         for k, kk in zip(names, kinds, strict=True)}}
        out = Out(res)
        if p.n_validation:
            xv = germ(p.n_validation)
            yv = f(phys(xv))
            r2 = 1 - np.mean((yv - design(xv) @ c) ** 2) / max(np.var(yv), 1e-300)
            res["validation_r2"] = float(r2)
            out.check("surrogate_accurate", r2 > 0.99, r2, severity="warning")
        out.check("loo_error_small", loo < 0.01, loo, severity="warning")
        out.uncertainty.append(UncertaintyEstimate(quantity="Var(Y)", estimate=var, kind="tolerance", source="numerical",
                                                   method="PCE coefficients", std=None,
                                                   interpretation=f"Surrogate-based variance; relative LOO error {loo:.2e} indicates surrogate accuracy."))
        out.visualizations.append(viz.bar("Sobol indices (PCE)", names, list(S1.values()), "S1"))
        return out

    @algorithm("bootstrap_interval", deterministic=False, inputs=BootInputs, capabilities=["bootstrap", "confidence_intervals"],
               backend="numpy nonparametric bootstrap (percentile and basic)", complexity="O(B n)",
               assumptions=["i.i.d. observations"])
    def bootstrap_interval(self, p: BootInputs, ctx) -> Out:
        """Percentile and basic bootstrap intervals for a statistic of a sample."""
        x = as_array(p.data, "data", 1)
        if x.size * p.n_resamples > 2e8:
            raise InputValidationError("n * n_resamples exceeds 2e8")
        fn = {"mean": lambda a: a.mean(-1), "median": lambda a: np.median(a, -1), "std": lambda a: a.std(-1, ddof=1),
              "quantile": lambda a: np.quantile(a, p.quantile, axis=-1)}[p.statistic]
        rng = ctx.rng()
        est = float(fn(x))
        boots = np.concatenate([fn(x[rng.integers(0, x.size, (min(500, p.n_resamples - i), x.size))])
                                for i in range(0, p.n_resamples, 500)])
        a = (1 - p.level) / 2
        lo, hi = np.quantile(boots, [a, 1 - a])
        out = Out({"estimate": est, "percentile_interval": [float(lo), float(hi)], "basic_interval": [2 * est - float(hi), 2 * est - float(lo)],
                   "standard_error": float(boots.std(ddof=1)), "bias": float(boots.mean() - est), "n": x.size,
                   "n_resamples": p.n_resamples})
        out.uncertainty.append(UncertaintyEstimate(quantity=p.statistic, estimate=est, lower=float(lo), upper=float(hi),
                                                   std=float(boots.std(ddof=1)), level=p.level, kind="bootstrap_interval",
                                                   source="epistemic", method="percentile bootstrap",
                                                   interpretation="Sampling uncertainty of the statistic estimated by resampling the data."))
        if x.size < 20:
            out.warnings.append("Bootstrap intervals undercover for small samples (n < 20).")
        return out

    @algorithm("ensemble_uncertainty", inputs=EnsembleInputs, capabilities=["ensemble_uncertainty", "aleatoric_epistemic_decomposition"],
               backend="numpy", complexity="O(members * points)",
               assumptions=["Ensemble members are exchangeable samples of plausible models"])
    def ensemble_uncertainty(self, p: EnsembleInputs, ctx) -> Out:
        """Ensemble mean/spread per point; with member variances, total = aleatoric (E[var]) + epistemic (Var[mean])."""
        P = as_array(p.predictions, "predictions", 2)
        if P.shape[0] < 2:
            raise InputValidationError("need at least two ensemble members")
        a = (1 - p.level) / 2
        mean = P.mean(0)
        epi = P.var(0, ddof=1)
        lo, hi = np.quantile(P, [a, 1 - a], axis=0)
        res = {"n_members": P.shape[0], "mean": mean, "epistemic_variance": epi, "member_quantile_band": {"lower": lo, "upper": hi}}
        if p.member_variances is not None:
            V = as_array(p.member_variances, "member_variances", 2)
            if V.shape != P.shape or V.min() < 0:
                raise InputValidationError("member_variances must match predictions and be non-negative")
            ale = V.mean(0)
            tot = ale + epi
            res.update(aleatoric_variance=ale, total_variance=tot, epistemic_fraction=np.where(tot > 0, epi / tot, 0.0))
        out = Out(res)
        out.uncertainty.append(UncertaintyEstimate(quantity="prediction", estimate=mean.tolist(), lower=lo.tolist(), upper=hi.tolist(),
                                                   std=np.sqrt(epi).tolist(), level=p.level, kind="ensemble_spread", source="epistemic",
                                                   method="ensemble quantiles",
                                                   interpretation="Spread between ensemble members (model/epistemic uncertainty); "
                                                   "not a calibrated predictive interval unless the ensemble is calibrated."))
        x = p.x if p.x is not None and len(p.x) == P.shape[1] else list(range(P.shape[1]))
        out.visualizations.append(viz.band("Ensemble mean and spread", x, mean.tolist(), lo.tolist(), hi.tolist()))
        if P.shape[0] < 10:
            out.warnings.append("Fewer than 10 members: spread and quantiles are poorly estimated.")
        return out

    @algorithm("aleatoric_epistemic", deterministic=False, inputs=NestedInputs, capabilities=["aleatoric_epistemic_decomposition", "nested_monte_carlo"],
               backend="numpy nested (double-loop) Monte Carlo", complexity="O(n_outer * n_inner)",
               assumptions=["Epistemic and aleatoric inputs are independent"])
    def aleatoric_epistemic(self, p: NestedInputs, ctx) -> Out:
        """Law of total variance: Var(Y) = E_epi[Var_ale(Y)] + Var_epi[E_ale(Y)] by nested sampling."""
        if set(p.epistemic) & set(p.aleatoric):
            raise InputValidationError("a variable cannot be both epistemic and aleatoric")
        if p.n_outer * p.n_inner > 5_000_000:
            raise InputValidationError("n_outer * n_inner exceeds 5e6")
        names = [*p.epistemic, *p.aleatoric]
        _, f = _model(p.expression, names)
        rng = ctx.rng()
        E = _sample(p.epistemic, p.n_outer, rng)
        means, variances, q_lo, q_hi = [], [], [], []
        a = (1 - p.level) / 2
        for j in range(p.n_outer):
            if j % 50 == 0:
                ctx.check_cancelled()
                ctx.progress(j / p.n_outer, "outer loop")
            A = _sample(p.aleatoric, p.n_inner, rng)
            y = f({**{k: np.full(p.n_inner, E[k][j]) for k in p.epistemic}, **A})
            means.append(y.mean())
            variances.append(y.var(ddof=1))
            lo, hi = np.quantile(y, [a, 1 - a])
            q_lo.append(lo)
            q_hi.append(hi)
        means, variances = np.array(means), np.array(variances)
        ale = float(variances.mean())
        epi = float(means.var(ddof=1))
        tot = ale + epi
        res = {"total_variance": tot, "aleatoric_variance": ale, "epistemic_variance": epi,
               "epistemic_fraction": epi / tot if tot > 0 else 0.0, "aleatoric_fraction": ale / tot if tot > 0 else 0.0,
               "mean": float(means.mean()),
               "epistemic_band_of_mean": np.quantile(means, [a, 1 - a]).tolist(),
               "inner_interval_envelope": {"lower": float(np.quantile(q_lo, a)), "upper": float(np.quantile(q_hi, 1 - a))},
               "n_outer": p.n_outer, "n_inner": p.n_inner}
        out = Out(res)
        bias = float(np.var(variances, ddof=1) ** 0.5 / np.sqrt(p.n_outer))
        out.outputs["aleatoric_variance_standard_error"] = bias
        out.uncertainty.append(UncertaintyEstimate(quantity="E[Y]", estimate=res["mean"], lower=res["epistemic_band_of_mean"][0],
                                                   upper=res["epistemic_band_of_mean"][1], level=p.level, kind="credible_interval",
                                                   source="epistemic", method="outer loop of nested MC",
                                                   interpretation="Range of the conditional mean over epistemic uncertainty (reducible by more knowledge)."))
        out.uncertainty.append(UncertaintyEstimate(quantity="Y", lower=res["inner_interval_envelope"]["lower"],
                                                   upper=res["inner_interval_envelope"]["upper"], level=p.level, kind="prediction_interval",
                                                   source="mixed", method="envelope of inner-loop quantiles",
                                                   interpretation="Conservative interval covering aleatoric variability under most epistemic states."))
        out.warnings.append("Inner-loop variance estimates carry Monte Carlo error; the epistemic variance is slightly inflated "
                            "by Var(inner mean error) ~ E[Var_ale]/n_inner.")
        out.visualizations.append(viz.bar("Variance decomposition", ["aleatoric", "epistemic"], [ale, epi], "variance"))
        return out

    @algorithm("reliability", deterministic=False, inputs=ReliabilityInputs, capabilities=["reliability_analysis", "probability_of_failure"],
               backend="numpy crude Monte Carlo + Wilson interval", complexity="O(N * cost(g))",
               assumptions=["Failure domain is {g(x) < 0}"])
    def reliability(self, p: ReliabilityInputs, ctx) -> Out:
        """Probability of failure P[g(X) < 0] with a Wilson confidence interval and reliability index."""
        names = list(p.inputs)
        _, g = _model(p.limit_state, names)
        X = _sample(p.inputs, p.n_samples, ctx.rng(), p.correlation)
        gv = g(X)
        if not np.all(np.isfinite(gv)):
            raise InputValidationError("limit state is non-finite at some samples")
        n = gv.size
        k = int(np.sum(gv < 0))
        pf = k / n
        z = stats.norm.ppf(0.5 + p.level / 2)
        den = 1 + z**2 / n
        centre = (pf + z**2 / (2 * n)) / den
        hw = z * np.sqrt(pf * (1 - pf) / n + z**2 / (4 * n**2)) / den
        lo, hi = max(0.0, centre - hw), min(1.0, centre + hw)
        beta = float(-stats.norm.ppf(pf)) if 0 < pf < 1 else (float("inf") if pf == 0 else float("-inf"))
        cov = float(np.sqrt((1 - pf) / (n * pf))) if pf > 0 else None
        out = Out({"probability_of_failure": pf, "ci": [lo, hi], "n_failures": k, "n_samples": n, "reliability_index_beta": beta,
                   "coefficient_of_variation": cov, "g_mean": float(gv.mean()), "g_std": float(gv.std(ddof=1))})
        out.uncertainty.append(UncertaintyEstimate(quantity="P_f", estimate=pf, lower=lo, upper=hi, level=p.level,
                                                   kind="confidence_interval", source="numerical", method="Wilson score interval",
                                                   interpretation="Monte Carlo sampling uncertainty of the failure probability (given the input model)."))
        if k < 10:
            out.warnings.append(f"Only {k} failures observed: P_f estimate is imprecise; increase n_samples or use variance reduction.")
        out.check("enough_failures", k >= 10, k, severity="warning")
        out.visualizations.append(viz.histogram("Limit-state values g(X)", gv[:20000].tolist(), nbins=60))
        return out
