"""Engine 04 — Probability Engine: distributions, conjugate Bayesian inference, MCMC (emcee and
Metropolis-Hastings), Monte Carlo / importance-sampling integration, posterior predictive checks and
exact inference in small discrete Bayesian networks."""

from __future__ import annotations

import itertools
import math
from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field, field_validator
from scipy import optimize, stats
from scipy.special import logsumexp

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate
from ucip.engines._shared import as_array, downsample

CONTINUOUS = {
    "norm": stats.norm, "t": stats.t, "chi2": stats.chi2, "f": stats.f, "expon": stats.expon, "gamma": stats.gamma,
    "beta": stats.beta, "lognorm": stats.lognorm, "uniform": stats.uniform, "weibull_min": stats.weibull_min,
    "cauchy": stats.cauchy, "laplace": stats.laplace, "logistic": stats.logistic, "pareto": stats.pareto,
    "invgamma": stats.invgamma, "triang": stats.triang, "truncnorm": stats.truncnorm, "vonmises": stats.vonmises,
}
DISCRETE = {"binom": stats.binom, "poisson": stats.poisson, "nbinom": stats.nbinom, "geom": stats.geom,
            "bernoulli": stats.bernoulli, "hypergeom": stats.hypergeom, "betabinom": stats.betabinom,
            "randint": stats.randint}


def _freeze(name: str, params: dict[str, float]):
    dist = CONTINUOUS.get(name) or DISCRETE.get(name)
    if dist is None:
        raise InputValidationError(f"unknown distribution '{name}'; allowed: {sorted(CONTINUOUS | DISCRETE)}")
    shapes = [s.strip() for s in dist.shapes.split(",")] if dist.shapes else []
    allowed = set(shapes) | {"loc"} | ({"scale"} if name in CONTINUOUS else set())
    bad = set(params) - allowed
    if bad:
        raise InputValidationError(f"{name}: unknown parameters {sorted(bad)}; allowed {sorted(allowed)}")
    miss = [s for s in shapes if s not in params]
    if miss:
        raise InputValidationError(f"{name}: missing shape parameters {miss}")
    fr = dist(**params)
    if not np.all(dist._argcheck(*[params[s] for s in shapes])) or params.get("scale", 1) <= 0:
        raise InputValidationError(f"{name}: invalid parameter values {params}")
    return fr, name in DISCRETE


# ------------------------------------------------------------- MCMC diagnostics
def _autocov(x: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    f = np.fft.rfft(x - x.mean(axis=-1, keepdims=True), n=2 * n, axis=-1)
    return np.fft.irfft(f * np.conj(f), axis=-1)[..., :n] / n


def _centered(chains: np.ndarray) -> np.ndarray:
    """A C-contiguous copy shifted by its median.

    ESS and R-hat do not depend on location, but their means do lose digits on draws with many constant leading
    digits (a location of 1e13 and a spread of 0.03, as in NIST StRD mcmc06): NumPy sums a non-contiguous axis
    naively, and the rounding then exceeds the spread itself.
    """
    x = np.ascontiguousarray(chains, dtype=float)
    return x - np.median(x)


def ess(chains: np.ndarray) -> float:
    """Multi-chain effective sample size (Geyer initial positive sequence, Stan-style). chains: (m, n)."""
    chains = _centered(chains)
    m, n = chains.shape
    if n < 4:
        return float("nan")
    acov = _autocov(chains)
    W = acov[:, 0].mean() * n / (n - 1)
    if W <= 0:
        return float("nan")
    B = n * chains.mean(axis=1).var(ddof=1) if m > 1 else 0.0
    var_plus = W * (n - 1) / n + B / n
    rho = 1 - (W - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    tau, k = -1.0, 0
    while k + 1 < n:
        pair = rho[k] + rho[k + 1]
        if pair < 0:
            break
        tau += 2 * pair
        k += 2
    return float(m * n / max(tau, 1e-12)) if tau > 0 else float(m * n)


def split_rhat(chains: np.ndarray) -> float:
    """Split-R-hat (Gelman et al.): each chain split in halves. chains: (m, n)."""
    chains = _centered(chains)
    m, n = chains.shape
    h = n // 2
    if h < 2:
        return float("nan")
    sp = np.concatenate([chains[:, :h], chains[:, h:2 * h]], axis=0)
    W = sp.var(axis=1, ddof=1).mean()
    B = h * sp.mean(axis=1).var(ddof=1)
    if W <= 0:
        return float("nan")
    return float(np.sqrt(((h - 1) / h * W + B / h) / W))


def _summarize(samples: dict[str, np.ndarray], chains: dict[str, np.ndarray], level: float, out: Out, method: str) -> dict:
    summ = {}
    a = (1 - level) / 2
    for k, s in samples.items():
        lo, med, hi = np.quantile(s, [a, 0.5, 1 - a])
        summ[k] = {"mean": float(s.mean()), "std": float(s.std(ddof=1)), "median": float(med), "ci": [float(lo), float(hi)],
                   "ess": ess(chains[k]), "split_rhat": split_rhat(chains[k])}
        out.uncertainty.append(UncertaintyEstimate(quantity=k, estimate=float(s.mean()), lower=float(lo), upper=float(hi),
                                                   std=float(s.std(ddof=1)), level=level, kind="credible_interval",
                                                   source="parameter", method=method,
                                                   interpretation="Equal-tailed posterior credible interval estimated from MCMC draws."))
    return summ


class _LogDensity:
    """log p(theta | data) = sum_i loglik(theta, data_i) + logprior(theta), vectorized over a batch of thetas."""

    def __init__(self, params: list[str], log_likelihood: str, data: dict[str, list[float]], log_prior: str,
                 bounds: dict[str, tuple[float, float]]):
        if not params:
            raise InputValidationError("need at least one parameter")
        overlap = set(params) & set(data)
        if overlap:
            raise InputValidationError(f"names used both as parameters and data: {sorted(overlap)}")
        names = [*params, *data]
        self.params = params
        self.ll = compile_numeric(parse_expression(log_likelihood, names), names)
        self.lp = compile_numeric(parse_expression(log_prior, params), params)
        cols = [as_array(v, f"data.{k}", 1) for k, v in data.items()]
        if cols and len({c.size for c in cols}) != 1:
            raise InputValidationError("data columns must have equal length")
        self.data = [c[None, :] for c in cols]
        self.n = cols[0].size if cols else 0
        self.lo = np.array([bounds.get(k, (-np.inf, np.inf))[0] for k in params], dtype=float)
        self.hi = np.array([bounds.get(k, (-np.inf, np.inf))[1] for k in params], dtype=float)
        self.nevals = 0

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        self.nevals += theta.shape[0]
        out = np.full(theta.shape[0], -np.inf)
        ok = np.all((theta >= self.lo) & (theta <= self.hi), axis=1)
        if not ok.any():
            return out
        th = theta[ok]
        cols = [th[:, i:i + 1] for i in range(th.shape[1])]
        with np.errstate(all="ignore"):
            ll = np.broadcast_to(self.ll(*cols, *self.data), (th.shape[0], max(self.n, 1)))
            llsum = ll.sum(axis=1) if self.n else ll[:, 0]
            lp = np.broadcast_to(self.lp(*[c[:, 0] for c in cols]), (th.shape[0],))
        val = llsum + lp
        val = np.where(np.isfinite(val), val, -np.inf)
        out[ok] = val
        return out


# --------------------------------------------------------------------- inputs
class DistInputs(Inputs):
    distribution: str = Field(..., description="scipy.stats name from the whitelist, e.g. 'norm', 'gamma', 'binom'")
    params: dict[str, float] = Field({}, description="shape/loc/scale keyword parameters, e.g. {'a': 2, 'scale': 3}")
    operation: Literal["pdf", "cdf", "ppf", "sf", "moments", "sample", "interval", "logpdf"] = "moments"
    x: list[float] | None = Field(None, max_length=100_000, description="points (pdf/cdf/sf) or probabilities (ppf)")
    n_samples: int = Field(1000, ge=1, le=1_000_000)
    level: float = Field(0.95, gt=0, lt=1)


class ConjugateInputs(Inputs):
    model: Literal["beta_binomial", "normal_known_variance", "gamma_poisson"]
    data: list[float] = Field(..., min_length=1, max_length=10_000_000,
                              description="0/1 outcomes (beta_binomial), measurements (normal) or counts (gamma_poisson)")
    prior: dict[str, float] = Field({}, description="beta_binomial: alpha,beta; normal: mu0,tau0,sigma; gamma_poisson: shape,rate")
    level: float = Field(0.95, gt=0, lt=1)


class PPCInputs(ConjugateInputs):
    statistic: Literal["mean", "variance", "max", "min", "n_zeros"] = "mean"
    n_replicates: int = Field(2000, ge=100, le=100_000)


class MCMCInputs(Inputs):
    parameters: list[str] = Field(..., min_length=1, max_length=20)
    log_likelihood: str = Field(..., description="per-observation log-likelihood in parameters and data names; summed over rows")
    data: dict[str, list[float]] = Field({}, description="observation columns (equal length)")
    log_prior: str = Field("0", description="log prior density in the parameters (up to a constant)")
    bounds: dict[str, tuple[float | None, float | None]] = Field(
        {}, description="support of each parameter; outside -> log density -inf. null is an open side, e.g. "
                        "[0, null] for a scale parameter (JSON has no infinity)")
    initial: dict[str, float] = Field(..., description="starting point")
    n_steps: int = Field(3000, ge=100, le=200_000)
    burn_in: int = Field(1000, ge=0)
    level: float = Field(0.95, gt=0, lt=1)

    @field_validator("bounds")
    @classmethod
    def _open_sides(cls, v: dict) -> dict:
        return {k: (-math.inf if lo is None else lo, math.inf if hi is None else hi) for k, (lo, hi) in v.items()}


class EmceeInputs(MCMCInputs):
    n_walkers: int = Field(32, ge=4, le=1000)


class MHInputs(MCMCInputs):
    n_chains: int = Field(4, ge=2, le=64)
    proposal_scale: dict[str, float] = Field({}, description="initial random-walk std per parameter (adapted during burn-in)")
    initial_spread: float | dict[str, float] | None = Field(
        None, description="overdispersed starts: chain c starts at initial + spread * z_c, z_c ~ N(0, I) (redrawn up to "
                          "100 times until the log density is finite); default: a small jitter of 0.1 proposal scales")
    chain_initial: list[dict[str, float]] | None = Field(None, description="explicit starting point per chain (n_chains "
                                                                          "entries); overrides initial_spread")


class MCIntInputs(Inputs):
    expression: str = Field(..., description="integrand f(x1..xd)")
    bounds: dict[str, tuple[float, float]] = Field(..., description="box domain per variable")
    n_samples: int = Field(100_000, ge=100, le=5_000_000)
    method: Literal["plain", "sobol_qmc"] = "plain"
    level: float = Field(0.95, gt=0, lt=1)


class ISInputs(Inputs):
    expression: str = Field(..., description="integrand f(x) over R^d, e.g. 'exp(-x^2/2)'")
    variables: list[str] = Field(..., min_length=1, max_length=20)
    proposal_mean: list[float]
    proposal_std: list[float]
    proposal: Literal["normal", "student_t"] = "normal"
    df: float = Field(5.0, gt=1)
    n_samples: int = Field(100_000, ge=100, le=5_000_000)
    level: float = Field(0.95, gt=0, lt=1)


class BNNode(Spec):
    model_config = ConfigDict(extra="forbid")
    states: list[str] = Field(..., min_length=2, max_length=50)
    parents: list[str] = []
    cpt: list[list[float]] = Field(..., description="one probability row per parent configuration (itertools.product order)")


class BNInputs(Inputs):
    nodes: dict[str, BNNode]
    query: list[str] = Field(..., min_length=1, max_length=4)
    evidence: dict[str, str] = {}



PROBE_STARTS = 16
PROBE_LOG_DENSITY_GAP = 5.0  # a mode within a factor e^5 of the best sampled density would carry visible mass


def _probe_unvisited_modes(out: Out, logp, draws: np.ndarray, *, lp_max: float, bounds, rng) -> None:
    """Look for high-density modes that no chain visited, without touching the draws.

    R-hat and ESS compare chains with each other: when every chain starts in the same basin they agree and pass,
    whatever lies elsewhere. After sampling (so the draws and every summary are unchanged), local optimisations
    start from stratified points spread over a region several times wider than the draws. A local mode whose log density is
    within PROBE_LOG_DENSITY_GAP of the best sampled value, outside the visited range widened by one posterior SD
    in some coordinate, fails the warning check ``no_unvisited_mode_found``. Finding nothing proves nothing: the
    probe can miss modes; it only turns some silent failures into reported ones."""
    flat = draws.reshape(-1, draws.shape[-1])
    mean, sd = flat.mean(0), flat.std(0) + 1e-12
    lo_v, hi_v = flat.min(0) - sd, flat.max(0) + sd
    half = 3.0 * np.abs(mean) + 10.0 * sd
    lo_s, hi_s = mean - half, mean + half
    for i, b in enumerate(bounds):
        if b is not None:
            lo_s[i], hi_s[i] = max(lo_s[i], b[0]), min(hi_s[i], b[1])
    found = []
    # stratified (Latin hypercube) starts: every 1/PROBE_STARTS slice of each coordinate's range gets one start
    u = stats.qmc.LatinHypercube(d=flat.shape[1], seed=rng).random(PROBE_STARTS)
    for x_start in lo_s + u * (hi_s - lo_s):
        def neg(x):
            v = logp(np.asarray(x, float)[None, :])[0]
            return -v if np.isfinite(v) else 1e300

        if neg(x_start) >= 1e300:
            continue
        r = optimize.minimize(neg, x_start, method="Nelder-Mead",
                              options={"maxfev": 400, "xatol": 1e-6 * float(np.max(sd)), "fatol": 1e-9})
        if -r.fun >= lp_max - PROBE_LOG_DENSITY_GAP and (np.any(r.x < lo_v) or np.any(r.x > hi_v)):
            found.append({"location": r.x.tolist(), "log_density": float(-r.fun)})
    out.outputs["unvisited_modes"] = found
    out.check("no_unvisited_mode_found", not found, len(found), severity="warning")
    if found:
        out.warnings.append(f"a local mode with log density {found[0]['log_density']:.3g} (best sampled "
                            f"{lp_max:.3g}) lies at {np.round(found[0]['location'], 4).tolist()}, outside the region "
                            "the chains visited: the chains have not explored the posterior; start chains in each "
                            "mode or use a sampler that moves between modes, and treat these summaries as local")

class ProbabilityEngine(Engine):
    id = "probability"
    number = 4
    name = "Probability Engine"
    description = ("Probability and Bayesian computation: distribution operations, conjugate Bayesian updating with "
                   "credible intervals and posterior predictive checks, MCMC for user-specified log-densities (emcee "
                   "ensemble sampler and a NumPy Metropolis-Hastings fallback) with convergence diagnostics, Monte Carlo "
                   "and importance-sampling integration, and exact inference in discrete Bayesian networks.")
    subsystem = "statistics"
    domains = ["statistics", "physics", "biology", "epidemiology", "finance", "engineering", "machine-learning"]
    primary_packages = ["numpy", "scipy", "emcee"]
    optional_packages = ["pymc", "numpyro", "arviz", "pgmpy"]
    data_modalities = ["samples", "expressions", "probability-tables"]
    assumptions = ["MCMC targets are proper, (mostly) unimodal posteriors; multimodal targets may not mix."]
    limitations = ["MCMC log-densities are written as safe expressions (no arbitrary Python model code).",
                   "Bayesian-network inference is exact enumeration: joint state space limited to 2e6 configurations.",
                   "No gradient-based samplers (HMC/NUTS)."]
    planned = ["PyMC adapter (HMC/NUTS)", "NumPyro adapter", "variational inference", "Bayesian network structure learning",
               "approximate BN inference (variable elimination / loopy BP) for large networks"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Beta(2,2) prior + 7/10 successes gives Beta(9,5) exactly; MCMC (emcee and Metropolis-Hastings) for a "
                 "normal mean with known variance and normal prior matches the analytic posterior mean/sd within MC error. "
                 "External: the 6 NIST StRD MCMC datasets (docs/EXTERNAL_VALIDATION.md).")

    # ------------------------------------------------------------ distributions
    @algorithm("distribution", deterministic=False, inputs=DistInputs, capabilities=["probability_distributions", "random_sampling", "quantiles"],
               backend="scipy.stats", complexity="O(n)")
    def distribution(self, p: DistInputs, ctx) -> Out:
        """pdf/pmf, cdf, ppf, sf, moments, intervals and seeded sampling for whitelisted distributions."""
        fr, discrete = _freeze(p.distribution, p.params)
        res: dict = {"distribution": p.distribution, "params": p.params, "discrete": discrete, "operation": p.operation}
        out = Out(res)
        op = p.operation
        if op in ("pdf", "logpdf", "cdf", "sf", "ppf"):
            if p.x is None:
                raise InputValidationError(f"operation '{op}' needs x")
            x = as_array(p.x, "x", 1)
            if op == "ppf" and (x.min() < 0 or x.max() > 1):
                raise InputValidationError("ppf needs probabilities in [0, 1]")
            fn = {"pdf": fr.pmf if discrete else fr.pdf, "logpdf": fr.logpmf if discrete else fr.logpdf,
                  "cdf": fr.cdf, "sf": fr.sf, "ppf": fr.ppf}[op]
            res.update({"x": x, "values": fn(x)})
            if op in ("pdf", "cdf") and x.size > 1:
                xs = np.sort(x)
                out.visualizations.append(viz.line(f"{p.distribution} {op}", xs.tolist(), {op: fn(xs).tolist()}))
        elif op == "moments":
            m, v, s, k = fr.stats(moments="mvsk")
            res.update({"mean": float(m), "variance": float(v), "std": float(np.sqrt(v)) if np.isfinite(v) else float(v),
                        "skewness": float(s), "excess_kurtosis": float(k), "median": float(fr.median()),
                        "entropy": float(fr.entropy())})
        elif op == "interval":
            lo, hi = fr.interval(p.level)
            res.update({"level": p.level, "lower": float(lo), "upper": float(hi)})
        else:
            s = fr.rvs(size=p.n_samples, random_state=ctx.rng())
            res.update({"samples": s if p.n_samples <= 100_000 else s[:100_000], "sample_mean": float(s.mean()),
                        "sample_std": float(s.std(ddof=1)) if s.size > 1 else None,
                        "truncated_output": p.n_samples > 100_000})
            out.visualizations.append(viz.histogram(f"Samples from {p.distribution}", s[:20000].tolist()))
        return out

    # ---------------------------------------------------------------- conjugate
    def _posterior(self, p: ConjugateInputs) -> dict:
        x = as_array(p.data, "data", 1)
        n = x.size
        pr = p.prior
        if p.model == "beta_binomial":
            if not np.all(np.isin(x, [0, 1])):
                raise InputValidationError("beta_binomial data must be 0/1 outcomes")
            a0, b0 = pr.get("alpha", 1.0), pr.get("beta", 1.0)
            if a0 <= 0 or b0 <= 0:
                raise InputValidationError("alpha, beta must be > 0")
            s = float(x.sum())
            post = stats.beta(a0 + s, b0 + n - s)
            return {"x": x, "n": n, "prior": {"alpha": a0, "beta": b0}, "posterior": {"alpha": a0 + s, "beta": b0 + n - s},
                    "dist": post, "param": "p", "mle": s / n}
        if p.model == "normal_known_variance":
            mu0, tau0, sigma = pr.get("mu0", 0.0), pr.get("tau0", 10.0), pr.get("sigma")
            if sigma is None or sigma <= 0 or tau0 <= 0:
                raise InputValidationError("normal_known_variance needs prior sigma > 0 (known data sd) and tau0 > 0")
            prec = 1 / tau0**2 + n / sigma**2
            mu = (mu0 / tau0**2 + x.sum() / sigma**2) / prec
            return {"x": x, "n": n, "prior": {"mu0": mu0, "tau0": tau0, "sigma": sigma},
                    "posterior": {"mu": mu, "tau": float(np.sqrt(1 / prec))}, "dist": stats.norm(mu, np.sqrt(1 / prec)),
                    "param": "mu", "mle": float(x.mean()), "sigma": sigma}
        if np.any(x < 0) or not np.allclose(x, np.round(x)):
            raise InputValidationError("gamma_poisson data must be non-negative integer counts")
        a0, b0 = pr.get("shape", 1.0), pr.get("rate", 1e-3)
        if a0 <= 0 or b0 <= 0:
            raise InputValidationError("shape, rate must be > 0")
        return {"x": x, "n": n, "prior": {"shape": a0, "rate": b0}, "posterior": {"shape": a0 + x.sum(), "rate": b0 + n},
                "dist": stats.gamma(a0 + x.sum(), scale=1 / (b0 + n)), "param": "lambda", "mle": float(x.mean())}

    def _predictive(self, model: str, post: dict):
        q = post["posterior"]
        if model == "beta_binomial":
            return stats.bernoulli(q["alpha"] / (q["alpha"] + q["beta"]))
        if model == "normal_known_variance":
            return stats.norm(q["mu"], np.sqrt(q["tau"] ** 2 + post["sigma"] ** 2))
        return stats.nbinom(q["shape"], q["rate"] / (q["rate"] + 1))

    @algorithm("conjugate_inference", inputs=ConjugateInputs,
               capabilities=["bayesian_inference", "conjugate_priors", "credible_intervals", "posterior_predictive"],
               backend="scipy.stats (closed form)", complexity="O(n)",
               assumptions=["Likelihood family is correct", "Observations are exchangeable given the parameter"])
    def conjugate_inference(self, p: ConjugateInputs, ctx) -> Out:
        """Closed-form posterior, equal-tailed and HPD credible intervals, and posterior predictive."""
        post = self._posterior(p)
        d = post["dist"]
        lo, hi = d.interval(p.level)

        def width(u):
            return d.ppf(min(u + p.level, 1 - 1e-12)) - d.ppf(u)

        r = optimize.minimize_scalar(width, bounds=(1e-12, 1 - p.level - 1e-12), method="bounded")
        hpd = [float(d.ppf(r.x)), float(d.ppf(r.x + p.level))]
        pred = self._predictive(p.model, post)
        res = {"model": p.model, "n": post["n"], "prior": post["prior"], "posterior": post["posterior"],
               "parameter": post["param"], "posterior_mean": float(d.mean()), "posterior_sd": float(d.std()),
               "posterior_mode": None, "credible_interval": [float(lo), float(hi)], "hpd_interval": hpd,
               "mle": post["mle"], "level": p.level,
               "posterior_predictive": {"mean": float(pred.mean()), "sd": float(pred.std()),
                                        "interval": [float(v) for v in pred.interval(p.level)]}}
        q = post["posterior"]
        if p.model == "beta_binomial" and q["alpha"] > 1 and q["beta"] > 1:
            res["posterior_mode"] = (q["alpha"] - 1) / (q["alpha"] + q["beta"] - 2)
        elif p.model == "normal_known_variance":
            res["posterior_mode"] = q["mu"]
        elif p.model == "gamma_poisson" and q["shape"] >= 1:
            res["posterior_mode"] = (q["shape"] - 1) / q["rate"]
        out = Out(res)
        out.uncertainty.append(UncertaintyEstimate(quantity=post["param"], estimate=float(d.mean()), lower=float(lo), upper=float(hi),
                                                   std=float(d.std()), level=p.level, kind="credible_interval", source="parameter",
                                                   method=f"conjugate {p.model}",
                                                   interpretation="Posterior probability that the parameter lies in the interval is `level`, given prior and model."))
        out.uncertainty.append(UncertaintyEstimate(quantity="next_observation", estimate=float(pred.mean()),
                                                   lower=float(pred.interval(p.level)[0]), upper=float(pred.interval(p.level)[1]),
                                                   level=p.level, kind="prediction_interval", source="mixed",
                                                   method="posterior predictive",
                                                   interpretation="Interval for one new observation integrating over posterior uncertainty."))
        grid = np.linspace(*d.ppf([0.001, 0.999]), 200)
        out.visualizations.append(viz.line("Posterior density", grid.tolist(), {"posterior": d.pdf(grid).tolist()}, post["param"], "density"))
        out.check("interval_contains_mean", lo <= d.mean() <= hi, None)
        return out

    @algorithm("posterior_predictive_check", inputs=PPCInputs, capabilities=["posterior_predictive_check", "model_checking"],
               backend="numpy (simulation from conjugate posterior)", deterministic=False, complexity="O(R n)")
    def posterior_predictive_check(self, p: PPCInputs, ctx) -> Out:
        """Posterior predictive p-value of a test statistic for a conjugate model."""
        post = self._posterior(p)
        rng = ctx.rng()
        n, R = post["n"], p.n_replicates
        if n * R > 50_000_000:
            raise InputValidationError("n * n_replicates exceeds 5e7")
        theta = post["dist"].rvs(size=R, random_state=rng)
        if p.model == "beta_binomial":
            yrep = (rng.random((R, n)) < theta[:, None]).astype(float)
        elif p.model == "normal_known_variance":
            yrep = rng.normal(theta[:, None], post["sigma"], (R, n))
        else:
            yrep = rng.poisson(theta[:, None], (R, n)).astype(float)
        fn = {"mean": lambda a: a.mean(-1), "variance": lambda a: a.var(-1, ddof=1) if n > 1 else np.zeros(a.shape[:-1]),
              "max": lambda a: a.max(-1), "min": lambda a: a.min(-1), "n_zeros": lambda a: (a == 0).sum(-1)}[p.statistic]
        t_obs = float(fn(post["x"]))
        t_rep = fn(yrep)
        pval = float(np.mean(t_rep >= t_obs))
        out = Out({"statistic": p.statistic, "observed": t_obs, "replicated_mean": float(t_rep.mean()),
                   "replicated_interval": np.quantile(t_rep, [0.025, 0.975]), "posterior_predictive_p_value": pval,
                   "n_replicates": R})
        out.check("statistic_not_extreme", 0.025 < pval < 0.975 or np.all(t_rep == t_obs), pval, severity="warning")
        out.warnings.append("Posterior predictive p-values are not uniform under the model; values near 0 or 1 signal misfit, "
                            "mid-range values do not prove the model correct.")
        out.visualizations.append(viz.histogram(f"Replicated {p.statistic} (observed = {t_obs:.4g})", t_rep[:20000].tolist()))
        return out

    # --------------------------------------------------------------------- MCMC
    def _mcmc_common(self, p: MCMCInputs) -> tuple[_LogDensity, np.ndarray]:
        miss = [k for k in p.parameters if k not in p.initial]
        if miss:
            raise InputValidationError(f"initial values missing for {miss}")
        if p.burn_in >= p.n_steps:
            raise InputValidationError("burn_in must be smaller than n_steps")
        for k, (lo, hi) in p.bounds.items():
            if k not in p.parameters or not lo < hi:
                raise InputValidationError(f"invalid bound for '{k}'")
        logp = _LogDensity(p.parameters, p.log_likelihood, p.data, p.log_prior, p.bounds)
        x0 = np.array([p.initial[k] for k in p.parameters], dtype=float)
        if not np.isfinite(logp(x0[None, :])[0]):
            raise InputValidationError("log density is not finite at the initial point")
        return logp, x0

    @algorithm("mcmc_emcee", deterministic=False, inputs=EmceeInputs, capabilities=["mcmc", "bayesian_inference", "posterior_sampling"],
               backend="emcee affine-invariant ensemble sampler", requires=["emcee"], long_running=True,
               complexity="O(n_steps * n_walkers * n_obs)",
               assumptions=["Posterior is proper", "Chains reach stationarity after burn-in (check R-hat, ESS, tau)"])
    def mcmc_emcee(self, p: EmceeInputs, ctx) -> Out:
        """Ensemble MCMC for a user log-density with acceptance, autocorrelation time, ESS and split-R-hat."""
        import emcee

        logp, x0 = self._mcmc_common(p)
        if p.n_steps * p.n_walkers * max(logp.n, 1) > 2e9:
            raise InputValidationError("work budget exceeded (n_steps * n_walkers * n_obs > 2e9)")
        rng = ctx.rng()
        ndim = len(p.parameters)
        nw = max(p.n_walkers, 2 * ndim + 2)
        scale = np.maximum(np.abs(x0) * 1e-3, 1e-4)
        start = x0 + scale * rng.standard_normal((nw, ndim))
        bad = ~np.isfinite(logp(start))
        start[bad] = x0  # keep walkers inside the support
        sampler = emcee.EnsembleSampler(nw, ndim, logp, vectorize=True)
        sampler.random_state = np.random.RandomState(int(rng.integers(2**31 - 1))).get_state()
        step_chunk = max(1, p.n_steps // 20)
        state = start
        for done in range(0, p.n_steps, step_chunk):
            ctx.check_cancelled()
            n = min(step_chunk, p.n_steps - done)
            state = sampler.run_mcmc(state, n, progress=False)
            ctx.progress((done + n) / p.n_steps, "sampling")
        chain = sampler.get_chain(discard=p.burn_in)  # (steps, walkers, ndim)
        tau = sampler.get_autocorr_time(discard=p.burn_in, quiet=True, tol=0)
        chains = {k: chain[:, :, i].T for i, k in enumerate(p.parameters)}
        samples = {k: v.ravel() for k, v in chains.items()}
        out = Out({})
        summ = _summarize(samples, chains, p.level, out, "emcee")
        acc = float(np.mean(sampler.acceptance_fraction))
        n_kept = chain.shape[0]
        for i, k in enumerate(p.parameters):
            summ[k]["autocorr_time"] = float(tau[i])
            summ[k]["ess_from_tau"] = float(n_kept * nw / tau[i]) if tau[i] > 0 else None
        out.outputs.update({"parameters": summ, "acceptance_fraction": acc, "n_walkers": nw, "n_steps": p.n_steps,
                            "burn_in": p.burn_in, "n_samples": int(n_kept * nw), "log_density_evaluations": logp.nevals,
                            "samples": {k: downsample(v, max_points=5000)[0] for k, v in samples.items()}})
        self._diag_checks(out, summ, acc, n_kept, tau)
        for k in p.parameters[:4]:
            out.visualizations.append(viz.line(f"Trace of {k} (walker 0)", list(range(n_kept))[:5000],
                                               {k: chains[k][0][:5000].tolist()}, "step", k))
            out.visualizations.append(viz.histogram(f"Posterior of {k}", samples[k][:20000].tolist()))
        return out

    def _diag_checks(self, out: Out, summ: dict, acc: float, n_kept: int, tau=None) -> None:
        rh = max((s["split_rhat"] for s in summ.values() if np.isfinite(s["split_rhat"])), default=float("nan"))
        es = min((s["ess"] for s in summ.values() if np.isfinite(s["ess"])), default=float("nan"))
        out.check("split_rhat_below_1.01", bool(rh < 1.01), rh, severity="warning")
        out.check("ess_above_400", bool(es > 400), es, severity="warning")
        out.check("acceptance_in_range", 0.1 < acc < 0.9, acc, severity="warning")
        if tau is not None and np.any(n_kept < 50 * np.asarray(tau)):
            out.warnings.append("Chain is shorter than 50 autocorrelation times; the tau estimate (and ESS) may be unreliable.")
            out.check("chain_longer_than_50_tau", False, {"n_kept": n_kept, "tau": tau}, severity="warning")

    @algorithm("metropolis_hastings", deterministic=False, inputs=MHInputs, capabilities=["mcmc", "bayesian_inference", "posterior_sampling"],
               backend="numpy random-walk Metropolis (adaptive during burn-in)", long_running=True,
               complexity="O(n_steps * n_chains * n_obs)",
               assumptions=["Posterior is proper", "Chains reach stationarity after burn-in"])
    def metropolis_hastings(self, p: MHInputs, ctx) -> Out:
        """Multi-chain random-walk Metropolis with covariance adaptation in burn-in, split-R-hat and ESS."""
        logp, x0 = self._mcmc_common(p)
        if p.n_steps * p.n_chains * max(logp.n, 1) > 2e9:
            raise InputValidationError("work budget exceeded")
        rng = ctx.rng()
        d, m = len(p.parameters), p.n_chains
        sd0 = np.array([p.proposal_scale.get(k, max(abs(p.initial[k]) * 0.1, 0.1)) for k in p.parameters])
        L = np.diag(sd0)
        if p.chain_initial is not None:
            if len(p.chain_initial) != m:
                raise InputValidationError(f"chain_initial needs one starting point per chain ({m})")
            miss = [k for c in p.chain_initial for k in p.parameters if k not in c]
            if miss:
                raise InputValidationError(f"chain_initial entries miss parameters {sorted(set(miss))}")
            x = np.array([[c[k] for k in p.parameters] for c in p.chain_initial], dtype=float)
            lp = logp(x)
            if not np.all(np.isfinite(lp)):
                raise InputValidationError(f"log density is not finite at chain_initial {np.flatnonzero(~np.isfinite(lp)).tolist()}")
            start_kind = "explicit"
        elif p.initial_spread is not None:
            spread = np.array([p.initial_spread.get(k, 0.0) if isinstance(p.initial_spread, dict) else p.initial_spread
                               for k in p.parameters], dtype=float)
            if np.any(spread < 0) or not np.all(np.isfinite(spread)):
                raise InputValidationError("initial_spread must be finite and non-negative")
            x = x0 + spread * rng.standard_normal((m, d))
            lp = logp(x)
            for _ in range(100):
                bad = ~np.isfinite(lp)
                if not bad.any():
                    break
                x[bad] = x0 + spread * rng.standard_normal((int(bad.sum()), d))
                lp[bad] = logp(x[bad])
            bad = ~np.isfinite(lp)
            if bad.any():
                raise InputValidationError(f"no finite log density within initial_spread for chains {np.flatnonzero(bad).tolist()}")
            start_kind = "overdispersed"
        else:
            x = x0 + 0.1 * sd0 * rng.standard_normal((m, d))
            lp = logp(x)
            bad = ~np.isfinite(lp)
            x[bad], lp[bad] = x0, logp(x0[None, :])[0]
            start_kind = "jittered"
        starts = x.copy()
        keep = p.n_steps - p.burn_in
        draws = np.empty((m, keep, d))
        acc_total, acc_win, lam = 0, 0, 2.38 / np.sqrt(d)
        hist = []
        for t in range(p.n_steps):
            if t % 500 == 0:
                ctx.check_cancelled()
                ctx.progress(t / p.n_steps, "sampling")
            prop = x + lam * rng.standard_normal((m, d)) @ L.T
            lq = logp(prop)
            accept = np.log(rng.random(m)) < lq - lp
            x[accept], lp[accept] = prop[accept], lq[accept]
            if t < p.burn_in:
                acc_win += accept.sum()
                hist.append(x.copy())
                if (t + 1) % 100 == 0:
                    rate = acc_win / (100 * m)
                    lam *= np.exp(rate - 0.234)
                    acc_win = 0
                    if t + 1 >= 200:
                        H = np.concatenate(hist[len(hist) // 2:])
                        C = np.cov(H.T).reshape(d, d) + 1e-10 * np.eye(d)
                        try:
                            L = np.linalg.cholesky(C)
                        except np.linalg.LinAlgError:
                            pass
            else:
                acc_total += accept.sum()
                draws[:, t - p.burn_in] = x
        acc = acc_total / max(1, keep * m)
        chains = {k: draws[:, :, i] for i, k in enumerate(p.parameters)}
        samples = {k: v.ravel() for k, v in chains.items()}
        out = Out({})
        summ = _summarize(samples, chains, p.level, out, "random-walk Metropolis")
        out.outputs.update({"parameters": summ, "acceptance_rate": float(acc), "n_chains": m, "n_steps": p.n_steps,
                            "burn_in": p.burn_in, "n_samples": int(keep * m), "final_proposal_scale": float(lam),
                            "chain_starts": {"kind": start_kind,
                                             "points": [dict(zip(p.parameters, map(float, r), strict=True)) for r in starts]},
                            "log_density_evaluations": logp.nevals,
                            "samples": {k: downsample(v, max_points=5000)[0] for k, v in samples.items()}})
        self._diag_checks(out, summ, acc, keep)
        if start_kind == "jittered":
            out.assumptions.append("All chains started next to the same point, so split-R-hat can only detect drift within that "
                                "region, not chains stuck in different modes; set initial_spread or chain_initial for "
                                "overdispersed starts.")
        n_evals = logp.nevals
        _probe_unvisited_modes(out, logp, draws, lp_max=float(np.max(logp(draws.reshape(-1, d)[:: max(1, keep * m // 4000)]))),
                               bounds=[p.bounds.get(k) for k in p.parameters], rng=rng)
        out.outputs["mode_probe_log_density_evaluations"] = logp.nevals - n_evals
        out.outputs["log_density_evaluations"] = n_evals
        for k in p.parameters[:4]:
            out.visualizations.append(viz.line(f"Trace of {k}", list(range(keep))[:5000],
                                               {f"chain {c}": chains[k][c][:5000].tolist() for c in range(min(m, 4))}, "step", k))
        return out

    # ----------------------------------------------------------- Monte Carlo
    @algorithm("monte_carlo_integration", deterministic=False, inputs=MCIntInputs, capabilities=["monte_carlo_integration", "quasi_monte_carlo"],
               backend="numpy / scipy.stats.qmc (scrambled Sobol)", complexity="O(N)",
               assumptions=["Integrand has finite variance on the domain"])
    def monte_carlo_integration(self, p: MCIntInputs, ctx) -> Out:
        """Monte Carlo (or randomized quasi-Monte Carlo) integral over a box with standard error."""
        names = list(p.bounds)
        fn = compile_numeric(parse_expression(p.expression, names), names)
        lo = np.array([p.bounds[k][0] for k in names], dtype=float)
        hi = np.array([p.bounds[k][1] for k in names], dtype=float)
        if not np.all(np.isfinite(lo) & np.isfinite(hi) & (hi > lo)):
            raise InputValidationError("bounds must be finite with upper > lower")
        vol = float(np.prod(hi - lo))
        rng = ctx.rng()
        d = len(names)

        def evaluate(u):
            x = lo + u * (hi - lo)
            return np.broadcast_to(fn(*x.T), (u.shape[0],)).astype(float)

        if p.method == "plain":
            f = evaluate(rng.random((p.n_samples, d)))
            est = vol * f.mean()
            se = vol * f.std(ddof=1) / np.sqrt(f.size)
            method = "plain Monte Carlo"
        else:
            from scipy.stats import qmc

            reps = 16
            m = max(1, int(np.ceil(np.log2(max(p.n_samples // reps, 2)))))
            vals = []
            for _ in range(reps):
                s = qmc.Sobol(d, scramble=True, rng=rng)
                vals.append(vol * evaluate(s.random_base2(m)).mean())
            vals = np.array(vals)
            est, se = float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(reps))
            method = f"randomized QMC: {reps} scrambled Sobol replicates of 2^{m} points"
        if not np.isfinite(est):
            raise InputValidationError("integrand produced non-finite values on the domain")
        z = stats.norm.ppf(0.5 + p.level / 2)
        out = Out({"estimate": float(est), "standard_error": float(se), "ci": [est - z * se, est + z * se],
                   "volume": vol, "n_samples": p.n_samples, "method": method})
        out.uncertainty.append(UncertaintyEstimate(quantity="integral", estimate=float(est), lower=est - z * se, upper=est + z * se,
                                                   std=float(se), level=p.level, kind="confidence_interval", source="numerical",
                                                   method=method, interpretation="CLT-based interval for the Monte Carlo estimator."))
        return out

    @algorithm("importance_sampling", deterministic=False, inputs=ISInputs, capabilities=["importance_sampling", "monte_carlo_integration"],
               backend="numpy (Gaussian / Student-t proposal)", complexity="O(N d)",
               assumptions=["Proposal has heavier tails than |f| (finite variance of weights)"])
    def importance_sampling(self, p: ISInputs, ctx) -> Out:
        """Importance-sampling estimate of an integral over R^d with SE and weight effective sample size."""
        d = len(p.variables)
        mu, sd = as_array(p.proposal_mean, "proposal_mean", 1), as_array(p.proposal_std, "proposal_std", 1)
        if mu.size != d or sd.size != d or np.any(sd <= 0):
            raise InputValidationError("proposal_mean/std must have one entry per variable and std > 0")
        fn = compile_numeric(parse_expression(p.expression, p.variables), p.variables)
        rng = ctx.rng()
        if p.proposal == "normal":
            z = rng.standard_normal((p.n_samples, d))
            logq = stats.norm.logpdf(z).sum(1) - np.log(sd).sum()
        else:
            z = stats.t.rvs(p.df, size=(p.n_samples, d), random_state=rng)
            logq = stats.t.logpdf(z, p.df).sum(1) - np.log(sd).sum()
        x = mu + z * sd
        with np.errstate(all="ignore"):
            f = np.broadcast_to(fn(*x.T), (p.n_samples,)).astype(float)
        if not np.all(np.isfinite(f)):
            raise InputValidationError("integrand is not finite at some sampled points")
        w = f * np.exp(-logq)
        est = float(w.mean())
        se = float(w.std(ddof=1) / np.sqrt(w.size))
        aw = np.abs(f) > 0
        logw = np.log(np.abs(f[aw])) - logq[aw]
        nw = np.exp(logw - logsumexp(logw))
        ess_w = float(1 / np.sum(nw**2)) if aw.any() else 0.0
        zc = stats.norm.ppf(0.5 + p.level / 2)
        out = Out({"estimate": est, "standard_error": se, "ci": [est - zc * se, est + zc * se], "weight_ess": ess_w,
                   "weight_ess_fraction": ess_w / p.n_samples, "n_samples": p.n_samples, "proposal": p.proposal})
        out.check("weight_ess_fraction_above_1pct", ess_w / p.n_samples > 0.01, ess_w, severity="warning")
        out.uncertainty.append(UncertaintyEstimate(quantity="integral", estimate=est, lower=est - zc * se, upper=est + zc * se, std=se,
                                                   level=p.level, kind="confidence_interval", source="numerical",
                                                   method="importance sampling",
                                                   interpretation="CLT interval; unreliable if importance weights have infinite variance."))
        return out

    # ------------------------------------------------------------ Bayes network
    @algorithm("bayesian_network", inputs=BNInputs, capabilities=["probabilistic_graphical_models", "bayesian_network_inference"],
               backend="numpy exact enumeration", complexity="O(prod of state counts)",
               assumptions=["Network is a DAG with fully specified conditional probability tables"])
    def bayesian_network(self, p: BNInputs, ctx) -> Out:
        """Exact posterior marginals (and joint) of query variables given evidence in a discrete Bayesian network."""
        nodes = p.nodes
        for name, nd in nodes.items():
            for par in nd.parents:
                if par not in nodes:
                    raise InputValidationError(f"{name}: unknown parent '{par}'")
            n_cfg = int(np.prod([len(nodes[q].states) for q in nd.parents])) if nd.parents else 1
            try:
                cpt = np.asarray(nd.cpt, dtype=float)
            except (TypeError, ValueError):
                raise InputValidationError(f"{name}: cpt must be a rectangular numeric table") from None
            if cpt.shape != (n_cfg, len(nd.states)):
                raise InputValidationError(f"{name}: cpt must have shape ({n_cfg}, {len(nd.states)}), got {cpt.shape}")
            if np.any(cpt < 0) or not np.allclose(cpt.sum(1), 1, atol=1e-6):
                raise InputValidationError(f"{name}: each cpt row must be a probability vector")
        order, seen, temp = [], set(), set()

        def visit(n):
            if n in seen:
                return
            if n in temp:
                raise InputValidationError("network has a directed cycle")
            temp.add(n)
            for q in nodes[n].parents:
                visit(q)
            temp.discard(n)
            seen.add(n)
            order.append(n)

        for n in nodes:
            visit(n)
        for q in p.query:
            if q not in nodes:
                raise InputValidationError(f"unknown query variable '{q}'")
        for k, v in p.evidence.items():
            if k not in nodes or v not in nodes[k].states:
                raise InputValidationError(f"invalid evidence {k}={v}")
        names = list(nodes)
        card = [len(nodes[n].states) for n in names]
        total = int(np.prod(card, dtype=float))
        if total > 2_000_000:
            raise InputValidationError(f"joint state space {total} exceeds 2e6; exact enumeration infeasible")
        grids = np.indices(card).reshape(len(names), -1)  # (n_vars, total)
        logj = np.zeros(total)
        idx = {n: i for i, n in enumerate(names)}
        for n in names:
            nd = nodes[n]
            cfg = np.zeros(total, dtype=np.int64)
            for par in nd.parents:
                cfg = cfg * len(nodes[par].states) + grids[idx[par]]
            with np.errstate(divide="ignore"):
                logj += np.log(np.asarray(nd.cpt)[cfg, grids[idx[n]]])
        mask = np.ones(total, dtype=bool)
        for k, v in p.evidence.items():
            mask &= grids[idx[k]] == nodes[k].states.index(v)
        pe = float(np.exp(logsumexp(logj[mask]))) if mask.any() else 0.0
        if pe <= 0:
            raise InputValidationError("evidence has zero probability under the network")
        post = np.exp(logj - np.log(pe)) * mask
        marg = {}
        for q in p.query:
            probs = np.bincount(grids[idx[q]], weights=post, minlength=len(nodes[q].states))
            marg[q] = dict(zip(nodes[q].states, probs.tolist(), strict=True))
        res = {"marginals": marg, "evidence": p.evidence, "probability_of_evidence": pe, "topological_order": order}
        if len(p.query) > 1:
            qc = [len(nodes[q].states) for q in p.query]
            flat = np.zeros(total, dtype=np.int64)
            for q in p.query:
                flat = flat * len(nodes[q].states) + grids[idx[q]]
            jp = np.bincount(flat, weights=post, minlength=int(np.prod(qc)))
            res["joint"] = [{"assignment": dict(zip(p.query, [nodes[q].states[i] for i in combo], strict=True)), "probability": float(jp[j])}
                            for j, combo in enumerate(itertools.product(*[range(c) for c in qc]))]
        out = Out(res)
        out.check("marginals_normalized", all(abs(sum(m.values()) - 1) < 1e-9 for m in marg.values()), None)
        out.visualizations.append(viz.network("Bayesian network", [{"id": n, "label": n} for n in names],
                                              [{"source": par, "target": n} for n in names for par in nodes[n].parents], directed=True))
        return out
