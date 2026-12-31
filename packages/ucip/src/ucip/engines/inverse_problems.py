"""Engine 36 — Inverse Problems Engine: parameter identification of ODE models from data (least squares with
Jacobian covariance, Fisher-information identifiability diagnostics and profile likelihoods), regularized linear
inverse problems (Tikhonov with L-curve / GCV / discrepancy principle, truncated SVD), sparse reconstruction
(LASSO, ISTA/FISTA, OMP), Bayesian inversion (closed-form linear-Gaussian; MCMC via emcee for ODE parameters),
1-D deconvolution and 1-D diffusion source localization.

Inverse problems are typically ill-posed: solutions may be non-unique, unstable to noise, or determined mostly by
the regularization/prior. Every result reports conditioning, identifiability and the regularization assumptions it
depends on. Sequential hidden-state estimation (filters/smoothers) lives in the ``data_assimilation`` engine."""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal

import numpy as np
from pydantic import ConfigDict, Field
from scipy import integrate, optimize, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate
from ucip.engines._shared import as_array, downsample

ILL_POSED = ("Inverse problems are generally ill-posed (Hadamard): existence, uniqueness or stability may fail; "
             "reported estimates depend on the noise model and on the regularization/prior.")


# =========================================================================== ODE identification core


class ParamSpec(Spec):
    model_config = ConfigDict(extra="forbid")
    initial: float = Field(..., description="starting value for the optimizer")
    lower: float | None = Field(None, description="lower bound (required for Bayesian inference)")
    upper: float | None = Field(None, description="upper bound (required for Bayesian inference)")


class ODEModelInputs(Inputs):
    equations: dict[str, str] = Field(..., description="state -> safe expression for d(state)/dt (may use t, states, parameters)")
    state_vars: list[str] = Field(..., min_length=1, max_length=20)
    initial_state: dict[str, float] = Field(..., description="initial values at t0 (starting values if estimated)")
    parameters: dict[str, ParamSpec] = Field(..., min_length=1, max_length=20, description="parameters to estimate")
    fixed_parameters: dict[str, float] = Field(default_factory=dict)
    estimate_initial_state: list[str] = Field(default_factory=list, description="state names whose x(t0) is also estimated")
    initial_state_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    t: list[float] = Field(..., min_length=3, description="observation times (increasing)")
    observations: dict[str, list[float | None]] = Field(
        ..., description="observable name -> values at t (None = missing); names are state vars or observable keys")
    observables: dict[str, str] = Field(default_factory=dict,
                                        description="optional observation functions name -> safe expression of states/params")
    t0: float | None = Field(None, description="initial time (default: first observation time)")
    noise_sigma: float | dict[str, float] | None = Field(
        None, description="known measurement noise std (scalar or per observable); estimated from residuals if omitted")
    time_var: str = "t"


class _ODEProblem:
    """Compiled ODE model with a parameter vector theta = (estimated params, estimated initial states)."""

    def __init__(self, p: ODEModelInputs):
        self.p = p
        tv = p.time_var
        t = as_array(p.t, "t", 1)
        if np.any(np.diff(t) <= 0):
            raise InputValidationError("t must be strictly increasing")
        self.t = t
        self.t0 = float(t[0] if p.t0 is None else p.t0)
        if self.t0 > t[0]:
            raise InputValidationError("t0 must not exceed the first observation time")
        states = list(p.state_vars)
        if len(set(states)) != len(states):
            raise InputValidationError("duplicate state variable names")
        for s in states:
            if s not in p.initial_state:
                raise InputValidationError(f"initial_state missing '{s}'")
        overlap = set(p.parameters) & set(p.fixed_parameters)
        if overlap:
            raise InputValidationError(f"parameters both estimated and fixed: {sorted(overlap)}")
        for s in p.estimate_initial_state:
            if s not in states:
                raise InputValidationError(f"estimate_initial_state: unknown state '{s}'")
        self.est_names = list(p.parameters)
        self.all_param_names = self.est_names + list(p.fixed_parameters)
        names = [tv, *states, *self.all_param_names]
        self.rhs = []
        for s in states:
            if s not in p.equations:
                raise InputValidationError(f"missing equation for state variable '{s}'")
            self.rhs.append(compile_numeric(parse_expression(p.equations[s], allowed_symbols=names), names))
        extra = set(p.equations) - set(states)
        if extra:
            raise InputValidationError(f"equations for unknown states: {sorted(extra)}")
        self.obs_names = list(p.observations)
        self.obs_funcs = []
        for o in self.obs_names:
            if o in p.observables:
                self.obs_funcs.append(compile_numeric(parse_expression(p.observables[o], allowed_symbols=names), names))
            elif o in states:
                idx = states.index(o)
                self.obs_funcs.append(idx)
            else:
                raise InputValidationError(f"observation '{o}' is neither a state variable nor a defined observable")
        Y = np.full((len(t), len(self.obs_names)), np.nan)
        for j, o in enumerate(self.obs_names):
            vals = p.observations[o]
            if len(vals) != len(t):
                raise InputValidationError(f"observations['{o}'] has {len(vals)} values but t has {len(t)}")
            Y[:, j] = [np.nan if v is None else float(v) for v in vals]
        if not np.all(np.isfinite(Y[~np.isnan(Y)])):
            raise InputValidationError("observations contain infinite values")
        self.Y = Y
        self.mask = ~np.isnan(Y)
        self.n_obs = int(self.mask.sum())
        # parameter vector, bounds
        self.theta_names = self.est_names + [f"{s}(t0)" for s in p.estimate_initial_state]
        x0, lo, hi = [], [], []
        for k in self.est_names:
            ps = p.parameters[k]
            x0.append(ps.initial)
            lo.append(-np.inf if ps.lower is None else ps.lower)
            hi.append(np.inf if ps.upper is None else ps.upper)
        for s in p.estimate_initial_state:
            x0.append(p.initial_state[s])
            b = p.initial_state_bounds.get(s, (-np.inf, np.inf))
            lo.append(b[0])
            hi.append(b[1])
        self.theta0 = np.array(x0, float)
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)
        if np.any(self.lo >= self.hi):
            raise InputValidationError("every lower bound must be below its upper bound")
        self.theta0 = np.clip(self.theta0, self.lo, self.hi)
        self.n_theta = len(self.theta0)
        if self.n_obs <= self.n_theta:
            raise InputValidationError(f"need more observations ({self.n_obs}) than estimated quantities ({self.n_theta})")
        # noise
        sig = np.ones(len(self.obs_names))
        self.sigma_known = p.noise_sigma is not None
        if isinstance(p.noise_sigma, dict):
            for j, o in enumerate(self.obs_names):
                if o not in p.noise_sigma:
                    raise InputValidationError(f"noise_sigma missing observable '{o}'")
                sig[j] = p.noise_sigma[o]
        elif p.noise_sigma is not None:
            sig[:] = p.noise_sigma
        if np.any(sig <= 0):
            raise InputValidationError("noise_sigma must be positive")
        self.sig = sig
        self.t_eval = t if self.t0 == t[0] else np.concatenate([[self.t0], t])
        self.fixed_vals = list(p.fixed_parameters.values())

    def split(self, theta):
        k = len(self.est_names)
        pv = [*theta[:k], *self.fixed_vals]
        y0 = np.array([self.p.initial_state[s] for s in self.p.state_vars], float)
        for i, s in enumerate(self.p.estimate_initial_state):
            y0[self.p.state_vars.index(s)] = theta[k + i]
        return pv, y0

    def solve(self, theta, t_eval=None):
        pv, y0 = self.split(theta)
        te = self.t_eval if t_eval is None else t_eval
        rhs = self.rhs

        def f(t, y):
            args = (t, *y, *pv)
            return [float(fn(*args)) for fn in rhs]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                sol, info = integrate.odeint(f, y0, te, tfirst=True, rtol=1e-8, atol=1e-10, mxstep=20000,
                                             full_output=True)
            except (OverflowError, ValueError, ZeroDivisionError, FloatingPointError):
                return None
        if info.get("message", "") != "Integration successful." or not np.all(np.isfinite(sol)):
            return None
        return sol, pv

    def predict(self, theta, t_eval=None):
        r = self.solve(theta, t_eval)
        if r is None:
            return None
        sol, pv = r
        if t_eval is None and len(self.t_eval) > len(self.t):
            sol = sol[1:]
        te = self.t if t_eval is None else t_eval
        out = np.empty((len(sol), len(self.obs_names)))
        for j, fn in enumerate(self.obs_funcs):
            if isinstance(fn, int):
                out[:, j] = sol[:, fn]
            else:
                args = (te, *sol.T, *pv)
                out[:, j] = np.broadcast_to(fn(*args), (len(sol),))
        return out

    def residuals(self, theta):
        pred = self.predict(theta)
        if pred is None or not np.all(np.isfinite(pred)):
            return np.full(self.n_obs, 1e6)
        return ((pred - np.nan_to_num(self.Y)) / self.sig)[self.mask]

    def fit(self, theta_start, max_nfev=2000, fixed_index=None, fixed_value=None):
        if fixed_index is None:
            res = optimize.least_squares(self.residuals, theta_start, bounds=(self.lo, self.hi), x_scale="jac",
                                         max_nfev=max_nfev, method="trf")
            return res
        free = [i for i in range(self.n_theta) if i != fixed_index]

        def r(z):
            th = np.empty(self.n_theta)
            th[free] = z
            th[fixed_index] = fixed_value
            return self.residuals(th)

        z0 = np.clip(theta_start[free], self.lo[free], self.hi[free])
        res = optimize.least_squares(r, z0, bounds=(self.lo[free], self.hi[free]), x_scale="jac",
                                     max_nfev=max_nfev, method="trf")
        th = np.empty(self.n_theta)
        th[free] = res.x
        th[fixed_index] = fixed_value
        res.theta_full = th
        return res

    def random_start(self, rng):
        th = self.theta0.copy()
        for i in range(self.n_theta):
            lo, hi = self.lo[i], self.hi[i]
            if np.isfinite(lo) and np.isfinite(hi):
                if lo > 0 and hi / lo > 50:
                    th[i] = math.exp(rng.uniform(math.log(lo), math.log(hi)))
                else:
                    th[i] = rng.uniform(lo, hi)
            else:
                th[i] = self.theta0[i] * math.exp(rng.normal(0, 0.7)) if self.theta0[i] != 0 else rng.normal(0, 1)
                th[i] = min(max(th[i], lo), hi)
        return th


def _jacobian(prob: _ODEProblem, theta):
    """Central-difference Jacobian of the weighted residuals (more accurate than the optimizer's 2-point one)."""
    J = np.empty((prob.n_obs, prob.n_theta))
    for i in range(prob.n_theta):
        h = 1e-5 * max(abs(theta[i]), 1e-3)
        tp, tm = theta.copy(), theta.copy()
        tp[i] = min(theta[i] + h, prob.hi[i])
        tm[i] = max(theta[i] - h, prob.lo[i])
        J[:, i] = (prob.residuals(tp) - prob.residuals(tm)) / (tp[i] - tm[i])
    return J


def _identifiability(J, names, sigma2):
    """Local (Fisher-information) identifiability diagnostics from the weighted residual Jacobian."""
    fim = J.T @ J / sigma2
    s = np.linalg.svd(J, compute_uv=False)
    _, _, Vt = np.linalg.svd(J)
    tol = s.max() * max(J.shape) * np.finfo(float).eps * 1e3 if s.size and s.max() > 0 else 0
    rank = int(np.sum(s > tol))
    cond = float(s.max() / s.min()) if s.min() > 0 else float("inf")
    cov = sigma2 * np.linalg.pinv(J.T @ J)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    d = np.where(se > 0, se, np.nan)
    corr = cov / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    high = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if np.isfinite(corr[i, j]) and abs(corr[i, j]) > 0.95:
                high.append({"pair": [names[i], names[j]], "correlation": float(corr[i, j])})
    null_dirs = []
    if rank < len(names):
        for v in Vt[rank:]:
            null_dirs.append({n: float(c) for n, c in zip(names, v, strict=True)})
    weakest = Vt[-1] if Vt.size else np.array([])
    return {
        "fisher_information": fim, "fim_rank": rank, "n_parameters": len(names), "singular_values": s,
        "condition_number": cond, "structurally_or_locally_identifiable": rank == len(names) and cond < 1e8,
        "highly_correlated_pairs": high, "unidentifiable_directions": null_dirs,
        "weakest_direction": {n: float(c) for n, c in zip(names, weakest, strict=True)} if weakest.size else {},
    }, cov, se, corr


def _profile(prob: _ODEProblem, theta_hat, se, ssr_min, sigma2, level, n_points, range_se, ctx):
    """Profile likelihood per parameter: re-optimize all other quantities on a grid of fixed values."""
    thr = float(stats.chi2.ppf(level, 1))
    out = {}
    for i, name in enumerate(prob.theta_names):
        ctx.check_cancelled()
        est = theta_hat[i]
        width = range_se * se[i] if np.isfinite(se[i]) and se[i] > 0 else max(abs(est), 1.0)
        width = min(width, 5 * max(abs(est), 1e-3)) if np.isfinite(se[i]) and se[i] > 10 * abs(est) else width
        lo, hi = max(est - width, prob.lo[i]), min(est + width, prob.hi[i])
        if prob.lo[i] >= 0 and lo <= 0 < est:
            lo = est / 20
        grid = np.unique(np.concatenate([np.linspace(lo, hi, n_points), [est]]))
        delta = np.empty(len(grid))
        for g, val in enumerate(grid):
            if prob.n_theta == 1:
                th = np.array([val])
                ssr = float(np.sum(prob.residuals(th) ** 2))
            else:
                res = prob.fit(theta_hat, max_nfev=300, fixed_index=i, fixed_value=val)
                ssr = float(np.sum(res.fun ** 2))
            delta[g] = (ssr - ssr_min) / sigma2
        left, right = grid <= est, grid >= est
        lo_cross = hi_cross = None
        idx = np.where(left)[0][::-1]
        for a, b in zip(idx[:-1], idx[1:], strict=False):
            if delta[a] < thr <= delta[b]:
                lo_cross = float(np.interp(thr, [delta[a], delta[b]], [grid[a], grid[b]]))
                break
        idx = np.where(right)[0]
        for a, b in zip(idx[:-1], idx[1:], strict=False):
            if delta[a] < thr <= delta[b]:
                hi_cross = float(np.interp(thr, [delta[a], delta[b]], [grid[a], grid[b]]))
                break
        flat = lo_cross is None and hi_cross is None
        out[name] = {
            "grid": grid, "delta_chi2": delta, "threshold": thr,
            "profile_ci": [lo_cross, hi_cross],
            "classification": ("practically_non_identifiable (flat profile over scanned range)" if flat else
                               "partially_identifiable (one-sided bound)" if (lo_cross is None or hi_cross is None)
                               else "identifiable (finite profile-likelihood interval)"),
            "flat": flat,
        }
    return out


# =========================================================================== linear-inverse helpers


def _diff_matrix(n, order):
    if order == 0:
        return np.eye(n)
    D = np.eye(n)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D


def _reg_path(A, b, L, lambdas):
    """Tikhonov solutions, residual and solution (semi)norms and GCV for each lambda."""
    m, n = A.shape
    out = []
    if L is None:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        beta = U.T @ b
        b_perp = float(np.sum(b ** 2) - np.sum(beta ** 2))
        for lam in lambdas:
            f = s ** 2 / (s ** 2 + lam ** 2)
            x = Vt.T @ (f * beta / np.where(s > 0, s, 1))
            r2 = float(np.sum(((1 - f) * beta) ** 2) + max(b_perp, 0))
            dof = float(f.sum())
            gcv = r2 / max(m - dof, 1e-12) ** 2
            out.append((x, math.sqrt(r2), float(np.linalg.norm(x)), gcv, dof))
        return out
    AtA, Atb, LtL = A.T @ A, A.T @ b, L.T @ L
    for lam in lambdas:
        M = AtA + lam ** 2 * LtL
        try:
            x = np.linalg.solve(M, Atb)
            dof = float(np.trace(np.linalg.solve(M, AtA)))
        except np.linalg.LinAlgError:
            x = np.linalg.lstsq(M, Atb, rcond=None)[0]
            dof = float(np.trace(np.linalg.pinv(M) @ AtA))
        r = A @ x - b
        r2 = float(r @ r)
        out.append((x, math.sqrt(r2), float(np.linalg.norm(L @ x)), r2 / max(m - dof, 1e-12) ** 2, dof))
    return out


def _lcurve_corner(rho, eta):
    lr, le = np.log(np.maximum(rho, 1e-300)), np.log(np.maximum(eta, 1e-300))
    d1r, d1e = np.gradient(lr), np.gradient(le)
    d2r, d2e = np.gradient(d1r), np.gradient(d1e)
    kappa = (d1r * d2e - d2r * d1e) / np.maximum((d1r ** 2 + d1e ** 2) ** 1.5, 1e-300)
    kappa[[0, -1]] = -np.inf
    return int(np.argmax(kappa)), kappa


def _linear_diag(A):
    s = np.linalg.svd(A, compute_uv=False)
    tol = s.max() * max(A.shape) * np.finfo(float).eps if s.size else 0
    rank = int(np.sum(s > tol))
    cond = float(s[0] / s[-1]) if s[-1] > tol else float("inf")
    return {"singular_values": s, "rank": rank, "n_unknowns": A.shape[1], "n_data": A.shape[0],
            "null_space_dimension": A.shape[1] - rank, "condition_number": cond,
            "unique_solution": A.shape[1] - rank == 0,
            "ill_conditioned": bool(cond > 1e6)}


def _err(x, x_true):
    if x_true is None:
        return None
    if np.shape(x_true) != np.shape(x):
        raise InputValidationError(f"x_true has shape {np.shape(x_true)}; the solution has shape {np.shape(x)}")
    return float(np.linalg.norm(x - x_true) / max(np.linalg.norm(x_true), 1e-300))


class LinearInputs(Inputs):
    A: list[list[float]] = Field(..., description="forward operator matrix (m x n)")
    b: list[float] = Field(..., description="observed data (length m)")
    x_true: list[float] | None = Field(None, description="optional ground truth for benchmarking")
    noise_sigma: float | None = Field(None, gt=0, description="measurement noise std (enables discrepancy principle / SEs)")


def _lin(p):
    A = as_array(p.A, "A", 2)
    b = as_array(p.b, "b", 1)
    if A.shape[0] != len(b):
        raise InputValidationError(f"A has {A.shape[0]} rows but b has {len(b)} entries")
    if A.shape[1] > 3000:
        raise InputValidationError("at most 3000 unknowns for dense linear inversion")
    xt = None
    if p.x_true is not None:
        xt = as_array(p.x_true, "x_true", 1)
        if len(xt) != A.shape[1]:
            raise InputValidationError("x_true length must equal the number of columns of A")
    return A, b, xt


class TikhonovInputs(LinearInputs):
    regularization: Literal["identity", "first_difference", "second_difference"] = Field(
        "identity", description="regularization operator L in ||A x - b||^2 + lambda^2 ||L x||^2")
    regularization_parameter: float | None = Field(None, gt=0, description="fixed lambda (skips automatic selection)")
    selection: Literal["gcv", "lcurve", "discrepancy"] = Field("gcv", description="rule used when lambda is not given")
    discrepancy_tau: float = Field(1.02, ge=1, le=3)
    n_lambdas: int = Field(60, ge=10, le=400)


class TSVDInputs(LinearInputs):
    k: int | None = Field(None, ge=1, description="truncation index (number of singular components kept)")
    selection: Literal["gcv", "discrepancy", "picard"] = "gcv"
    discrepancy_tau: float = Field(1.02, ge=1, le=3)


class SparseInputs(LinearInputs):
    method: Literal["lasso", "ista", "fista", "omp"] = "fista"
    alpha: float | None = Field(None, gt=0, description="l1 weight in 0.5||Ax-b||^2 + alpha ||x||_1 (lasso/ista/fista)")
    n_nonzero: int | None = Field(None, ge=1, description="sparsity level for OMP")
    max_iter: int = Field(5000, ge=10, le=200_000)
    tol: float = Field(1e-8, gt=0)
    debias: bool = Field(True, description="least-squares refit on the recovered support")
    support_threshold: float = Field(1e-6, ge=0)


class BayesLinearInputs(Inputs):
    A: list[list[float]]
    b: list[float]
    prior_mean: float | list[float] = 0.0
    prior_std: float | list[float] | None = Field(1.0, description="independent prior std (scalar or per unknown)")
    prior_cov: list[list[float]] | None = Field(None, description="full prior covariance (overrides prior_std)")
    noise_std: float | list[float] = Field(..., description="measurement noise std (scalar or per datum)")
    credible_level: float = Field(0.95, gt=0.5, lt=1)
    n_samples: int = Field(0, ge=0, le=10_000, description="optional posterior samples to return")
    x_true: list[float] | None = None


class DeconvInputs(Inputs):
    signal: list[float] = Field(..., min_length=8, max_length=4000, description="observed blurred signal")
    kernel: list[float] | None = Field(None, description="point-spread function (odd length, centered)")
    kernel_gaussian_sigma: float | None = Field(None, gt=0, le=200, description="Gaussian PSF width in samples")
    method: Literal["naive", "tikhonov", "wiener", "richardson_lucy", "all"] = "all"
    noise_sigma: float | None = Field(None, gt=0)
    regularization: Literal["identity", "first_difference", "second_difference"] = "identity"
    rl_iterations: int = Field(50, ge=1, le=5000)
    x_true: list[float] | None = None


class DiffusionSourceInputs(Inputs):
    sensor_positions: list[float] = Field(..., min_length=1, max_length=200)
    times: list[float] = Field(..., min_length=1, max_length=2000, description="sampling times (> release time 0)")
    observations: list[list[float]] = Field(..., description="concentrations, shape (n_times, n_sensors)")
    diffusivity: float | None = Field(None, gt=0, description="known D; estimated if omitted")
    domain: tuple[float, float] = Field((0.0, 1.0), description="spatial domain [a, b] for the source search")
    boundary: Literal["infinite", "reflecting"] = "infinite"
    noise_sigma: float | None = Field(None, gt=0)
    n_grid: int = Field(400, ge=20, le=20_000, description="grid size for the source-location profile")
    confidence_level: float = Field(0.95, gt=0.5, lt=1)


class ODEFitInputs(ODEModelInputs):
    n_starts: int = Field(5, ge=1, le=50, description="multi-start least-squares restarts")
    profile_likelihood: bool = True
    profile_points: int = Field(15, ge=5, le=101)
    profile_range_se: float = Field(4.0, gt=0, le=50, description="profile half-width in standard errors")
    confidence_level: float = Field(0.95, gt=0.5, lt=1)


class ODEBayesInputs(ODEModelInputs):
    n_walkers: int = Field(24, ge=4, le=500)
    n_steps: int = Field(800, ge=50, le=100_000)
    burn_in: int = Field(300, ge=0)
    thin: int = Field(1, ge=1, le=100)
    credible_level: float = Field(0.95, gt=0.5, lt=1)
    estimate_noise: bool = Field(True, description="sample a common log noise std when noise_sigma is not given")


# =========================================================================== engine


class InverseProblemsEngine(Engine):
    id = "inverse_problems"
    number = 36
    name = "Inverse Problems Engine"
    description = ("Recovers causes from effects: ODE parameter identification with covariance, Fisher-information "
                   "identifiability and profile likelihoods; Tikhonov (L-curve, GCV, discrepancy) and truncated-SVD "
                   "regularization; sparse reconstruction (LASSO, ISTA/FISTA, OMP); Bayesian inversion "
                   "(closed-form linear-Gaussian, emcee MCMC for ODE parameters); 1-D deconvolution and diffusion "
                   "source localization with explicit non-uniqueness reporting.")
    subsystem = "modeling-and-inference"
    domains = ["systems-biology", "pharmacokinetics", "geophysics", "imaging", "environmental-science", "engineering"]
    primary_packages = ["scipy", "numpy", "emcee", "scikit-learn", "sympy"]
    optional_packages = ["pylops", "hippylib", "deepxde"]
    data_modalities = ["time-series", "matrices", "signals", "sensor-networks"]
    assumptions = [ILL_POSED, "Forward model is correct up to additive Gaussian measurement noise unless stated",
                   "Regularization / priors encode assumptions about the unknown (smoothness, sparsity, magnitude)"]
    limitations = ["Dense linear algebra only (<= 3000 unknowns); no matrix-free operators (pylops planned).",
                   "ODE identifiability diagnostics are local (at the estimate); global structural identifiability "
                   "(differential algebra) is not analyzed.",
                   "Diffusion source estimation is 1-D with an instantaneous point release at t = 0.",
                   "Sequential hidden-state estimation is delegated to the data_assimilation engine."]
    planned = ["PDE-constrained inversion (hIPPYlib)", "physics-informed neural networks (DeepXDE)",
               "matrix-free operators (PyLops)", "total-variation regularization", "global structural "
               "identifiability (DAISY/SIAN-style)", "multi-dimensional source estimation"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Logistic growth r=0.5, K=100 recovered from noisy data within 10%; exponential decay rate within 5%; "
                 "Tikhonov error on a Gaussian-blur Fredholm problem orders of magnitude below the naive inverse.")

    # ------------------------------------------------------------------ ODE least squares
    @algorithm("ode_parameter_estimation", inputs=ODEFitInputs,
               capabilities=["parameter_identification", "identifiability_analysis", "profile_likelihood"],
               backend="scipy.optimize.least_squares (TRF) + scipy.integrate.odeint (LSODA)",
               complexity="O(n_starts * iterations * ODE solves); profiles add O(p * points) fits",
               assumptions=["Independent Gaussian measurement errors with constant (or given) std per observable",
                            "Model structure is correct; parameters are constant in time",
                            "Covariance from the Gauss-Newton approximation (local, asymptotic)"],
               deterministic=False)
    def ode_parameter_estimation(self, p: ODEFitInputs, ctx) -> Out:
        """Fit ODE parameters (and optionally initial states) to observations with identifiability diagnostics."""
        prob = _ODEProblem(p)
        rng = ctx.rng()
        best, starts = None, []
        for s in range(p.n_starts):
            ctx.check_cancelled()
            ctx.progress(0.5 * s / p.n_starts, f"least-squares start {s + 1}/{p.n_starts}")
            th0 = prob.theta0 if s == 0 else prob.random_start(rng)
            res = prob.fit(th0)
            cost = float(np.sum(res.fun ** 2))
            starts.append({"start": th0, "estimate": res.x, "ssr": cost, "status": int(res.status)})
            if best is None or cost < best[1]:
                best = (res, cost)
        res, ssr = best
        theta = res.x
        if ssr >= 1e6 * 0.5 * prob.n_obs:
            raise InputValidationError("ODE integration failed for all starting points; check the model and bounds")
        dof = prob.n_obs - prob.n_theta
        sigma2 = 1.0 if prob.sigma_known else ssr / dof
        J = _jacobian(prob, theta)
        ident, cov, se, corr = _identifiability(J, prob.theta_names, sigma2)
        z = stats.norm.ppf(0.5 + p.confidence_level / 2)
        out_w = []
        multimodal = [s for s in starts if s["ssr"] < ssr * 1.05 + 1e-12
                      and not np.allclose(s["estimate"], theta, rtol=1e-2, atol=1e-6)]
        if multimodal:
            out_w.append(f"{len(multimodal)} other start(s) reached an equally good fit at different parameter values: "
                         "the solution may be non-unique")
        pred = prob.predict(theta)
        t_dense = np.linspace(prob.t0, prob.t[-1], 300)
        dense = prob.predict(theta, t_dense)
        resid = (pred - prob.Y)
        at_bound = [n for n, v, lo, hi in zip(prob.theta_names, theta, prob.lo, prob.hi, strict=True)
                    if np.isclose(v, lo, rtol=1e-6, atol=1e-9) or np.isclose(v, hi, rtol=1e-6, atol=1e-9)]
        if at_bound:
            out_w.append(f"estimates at a bound: {at_bound} (covariance not valid there)")
        prof = None
        if p.profile_likelihood:
            ctx.progress(0.6, "profile likelihoods")
            prof = _profile(prob, theta, se, ssr, sigma2, p.confidence_level, p.profile_points, p.profile_range_se, ctx)
            flat = [k for k, v in prof.items() if v["flat"]]
            if flat:
                out_w.append(f"flat profile likelihood (practically non-identifiable): {flat}")
        if not ident["structurally_or_locally_identifiable"]:
            out_w.append(f"Fisher information is rank {ident['fim_rank']}/{prob.n_theta} or ill-conditioned "
                         f"(cond {ident['condition_number']:.2e}): parameters are not locally identifiable from these data")
        if ident["highly_correlated_pairs"]:
            out_w.append("strongly correlated estimates: " + ", ".join(
                f"{d['pair'][0]}~{d['pair'][1]} ({d['correlation']:.3f})" for d in ident["highly_correlated_pairs"]))
        estimates = {n: float(v) for n, v in zip(prob.theta_names, theta, strict=True)}
        ses = {n: float(v) for n, v in zip(prob.theta_names, se, strict=True)}
        outputs = {
            "estimates": estimates, "standard_errors": ses,
            "wald_intervals": {n: [float(v - z * s), float(v + z * s)] for n, v, s in zip(prob.theta_names, theta, se, strict=True)},
            "covariance": cov, "correlation": corr, "parameter_names": prob.theta_names,
            "ssr_weighted": ssr, "noise_sigma_estimate": None if prob.sigma_known else math.sqrt(sigma2),
            "n_observations": prob.n_obs, "degrees_of_freedom": dof,
            "aic": float(prob.n_obs * math.log(ssr / prob.n_obs) + 2 * prob.n_theta) if not prob.sigma_known else float(ssr + 2 * prob.n_theta),
            "identifiability": ident, "profile_likelihood": prof, "multistart": starts,
            "fitted": {o: pred[:, j] for j, o in enumerate(prob.obs_names)},
            "residuals": {o: resid[:, j] for j, o in enumerate(prob.obs_names)},
            "optimizer": {"status": int(res.status), "message": res.message, "nfev": int(res.nfev)},
            "non_uniqueness_note": ("Local diagnostics only: rank/conditioning of the FIM and flat profiles indicate "
                                    "non-identifiability; a full-rank FIM does not exclude distant equally good fits."),
        }
        out = Out(outputs, warnings=out_w)
        out.check("optimizer_converged", res.status > 0, res.message, severity="warning")
        out.check("covariance_finite", bool(np.all(np.isfinite(se))), None, severity="warning")
        out.check("fim_full_rank", ident["fim_rank"] == prob.n_theta, ident["fim_rank"], severity="warning")
        if not prob.sigma_known:
            # residual whiteness (lag-1 autocorrelation per observable)
            ac = []
            for j in range(len(prob.obs_names)):
                r = resid[prob.mask[:, j], j]
                if len(r) > 3 and np.std(r) > 0:
                    ac.append(float(np.corrcoef(r[:-1], r[1:])[0, 1]))
            out.check("residuals_uncorrelated", all(abs(a) < 0.5 for a in ac), ac, severity="warning")
        else:
            chi2_red = ssr / dof
            out.check("reduced_chi2_consistent_with_noise", 0.3 < chi2_red < 3.0, chi2_red, severity="warning")
        for n, v, s in zip(prob.theta_names, theta, se, strict=True):
            out.uncertainty.append(UncertaintyEstimate(
                quantity=n, estimate=float(v), std=float(s), lower=float(v - z * s), upper=float(v + z * s),
                level=p.confidence_level, kind="confidence_interval", source="parameter",
                method="Gauss-Newton covariance sigma^2 (J^T J)^-1",
                interpretation="Asymptotic local interval; prefer the profile-likelihood interval if they differ"))
        series = {}
        for j, o in enumerate(prob.obs_names):
            series[f"{o} (model)"] = dense[:, j] if dense is not None else []
        out.visualizations.append(viz.line("Fitted model", t_dense, series, xlabel="t", ylabel="value"))
        for j, o in enumerate(prob.obs_names):
            m = prob.mask[:, j]
            out.visualizations.append(viz.scatter(f"Observations: {o}", prob.t[m], prob.Y[m, j], name=o, xlabel="t"))
        out.visualizations.append(viz.heatmap("Parameter correlation", corr, prob.theta_names, prob.theta_names))
        if prof:
            for k, v in prof.items():
                out.visualizations.append(viz.line(f"Profile: {k}", v["grid"], {"delta_chi2": v["delta_chi2"],
                                                   "threshold": [v["threshold"]] * len(v["grid"])}, xlabel=k,
                                                   ylabel="delta chi^2"))
        ctx.progress(1.0, "done")
        return out

    # ------------------------------------------------------------------ Bayesian ODE
    @algorithm("bayesian_ode_inference", inputs=ODEBayesInputs,
               capabilities=["bayesian_inversion", "parameter_identification", "posterior_sampling"],
               backend="emcee affine-invariant ensemble MCMC + scipy odeint", requires=["emcee"],
               complexity="O(n_walkers * n_steps) ODE solves",
               assumptions=["Uniform priors on the given finite bounds (log-uniform on noise std)",
                            "Independent Gaussian measurement errors", "Chain length sufficient for convergence"],
               deterministic=False)
    def bayesian_ode_inference(self, p: ODEBayesInputs, ctx) -> Out:
        """Posterior distribution of ODE parameters via ensemble MCMC (emcee)."""
        import emcee

        prob = _ODEProblem(p)
        if not (np.all(np.isfinite(prob.lo)) and np.all(np.isfinite(prob.hi))):
            raise InputValidationError("Bayesian inference needs finite lower and upper bounds for every estimated quantity")
        if p.burn_in >= p.n_steps:
            raise InputValidationError("burn_in must be smaller than n_steps")
        rng = ctx.rng()
        sample_sigma = (not prob.sigma_known) and p.estimate_noise
        if not prob.sigma_known and not p.estimate_noise:
            raise InputValidationError("give noise_sigma or set estimate_noise=true")
        res = prob.fit(prob.theta0)
        theta_ls = res.x
        ssr = float(np.sum(res.fun ** 2))
        ndim = prob.n_theta + (1 if sample_sigma else 0)
        n_obs = prob.n_obs
        lsig_lo, lsig_hi = math.log(1e-8), math.log(1e8)

        def log_post(z):
            th = z[:prob.n_theta]
            if np.any(th <= prob.lo) or np.any(th >= prob.hi):
                return -np.inf
            r = prob.residuals(th)
            if r[0] == 1e6 and np.all(r == 1e6):
                return -np.inf
            if sample_sigma:
                ls = z[-1]
                if not lsig_lo < ls < lsig_hi:
                    return -np.inf
                return float(-0.5 * np.sum(r ** 2) * math.exp(-2 * ls) - n_obs * ls)
            return float(-0.5 * np.sum(r ** 2))

        if p.n_walkers < 2 * ndim:
            raise InputValidationError(f"n_walkers must be at least 2 * ndim = {2 * ndim}")
        sig_hat = math.sqrt(ssr / max(n_obs - prob.n_theta, 1))
        center = np.concatenate([theta_ls, [math.log(max(sig_hat, 1e-6))]]) if sample_sigma else theta_ls.copy()
        width = np.maximum(1e-3 * np.abs(center), 1e-4)
        p0 = center + width * rng.standard_normal((p.n_walkers, ndim))
        p0[:, :prob.n_theta] = np.clip(p0[:, :prob.n_theta], prob.lo + 1e-12 * (prob.hi - prob.lo),
                                       prob.hi - 1e-12 * (prob.hi - prob.lo))
        sampler = emcee.EnsembleSampler(p.n_walkers, ndim, log_post)
        sampler.random_state = np.random.RandomState(int(rng.integers(2 ** 31 - 1))).get_state()
        state = p0
        chunk = max(50, p.n_steps // 10)
        done = 0
        while done < p.n_steps:
            ctx.check_cancelled()
            k = min(chunk, p.n_steps - done)
            state = sampler.run_mcmc(state, k, progress=False)
            done += k
            ctx.progress(done / p.n_steps, f"MCMC step {done}/{p.n_steps}")
        chain = sampler.get_chain(discard=p.burn_in, thin=p.thin, flat=True)
        names = prob.theta_names + (["log_noise_sigma"] if sample_sigma else [])
        a = (1 - p.credible_level) / 2
        summ = {}
        for i, n in enumerate(names):
            c = chain[:, i]
            summ[n] = {"mean": float(c.mean()), "median": float(np.median(c)), "std": float(c.std(ddof=1)),
                       "lower": float(np.quantile(c, a)), "upper": float(np.quantile(c, 1 - a))}
        try:
            tau = sampler.get_autocorr_time(discard=p.burn_in, quiet=True)
        except Exception:  # noqa: BLE001 - emcee raises on very short chains
            tau = np.full(ndim, np.nan)
        acc = float(np.mean(sampler.acceptance_fraction))
        n_eff = (p.n_steps - p.burn_in) * p.n_walkers / np.where(np.isfinite(tau) & (tau > 0), tau, np.nan)
        # split-R-hat using walkers as chains
        ch = sampler.get_chain(discard=p.burn_in, thin=p.thin)
        rhat = []
        for i in range(ndim):
            x = ch[:, :, i]
            nn = x.shape[0] // 2
            if nn < 2:
                rhat.append(float("nan"))
                continue
            chains = np.concatenate([x[:nn].T, x[nn:2 * nn].T])
            W = chains.var(axis=1, ddof=1).mean()
            B = nn * chains.mean(axis=1).var(ddof=1)
            var = (nn - 1) / nn * W + B / nn
            rhat.append(float(math.sqrt(var / W)) if W > 0 else float("nan"))
        corr = np.corrcoef(chain.T) if ndim > 1 else np.ones((1, 1))
        w = []
        if not 0.1 < acc < 0.8:
            w.append(f"mean acceptance fraction {acc:.2f} outside [0.1, 0.8]")
        if np.any(np.isfinite(tau)) and (p.n_steps - p.burn_in) < 50 * np.nanmax(tau):
            w.append("chain shorter than 50 autocorrelation times; posterior summaries may be unreliable")
        for i, n in enumerate(prob.theta_names):
            span = prob.hi[i] - prob.lo[i]
            if summ[n]["upper"] - summ[n]["lower"] > 0.8 * span:
                w.append(f"posterior of {n} spans most of its prior range: data are weakly informative (prior-dominated)")
        out = Out({
            "posterior_summary": summ, "parameter_names": names, "least_squares_estimate": dict(zip(prob.theta_names, theta_ls.tolist(), strict=True)),
            "acceptance_fraction": acc, "autocorrelation_time": tau, "effective_sample_size": n_eff,
            "split_rhat": rhat, "posterior_correlation": corr, "n_samples": int(len(chain)),
            "samples_thinned": chain[:: max(1, len(chain) // 1000)],
            "prior": {n: [float(lo), float(hi)] for n, lo, hi in zip(prob.theta_names, prob.lo, prob.hi, strict=True)},
        }, warnings=w)
        out.check("rhat_below_1.1", all((not np.isfinite(r)) or r < 1.1 for r in rhat), rhat, severity="warning")
        out.check("acceptance_reasonable", 0.1 < acc < 0.8, acc, severity="warning")
        for n in names:
            s = summ[n]
            out.uncertainty.append(UncertaintyEstimate(
                quantity=n, estimate=s["median"], lower=s["lower"], upper=s["upper"], std=s["std"],
                level=p.credible_level, kind="credible_interval", source="parameter", method="emcee posterior quantiles",
                interpretation="Equal-tailed posterior credible interval under the stated priors and noise model"))
        for i, n in enumerate(names):
            out.visualizations.append(viz.histogram(f"Posterior: {n}", chain[:, i][:: max(1, len(chain) // 5000)]))
        if ndim >= 2:
            out.visualizations.append(viz.scatter(f"Posterior {names[0]} vs {names[1]}",
                                                  chain[:: max(1, len(chain) // 2000), 0],
                                                  chain[:: max(1, len(chain) // 2000), 1], xlabel=names[0], ylabel=names[1]))
        return out

    # ------------------------------------------------------------------ Tikhonov
    @algorithm("tikhonov_regularization", inputs=TikhonovInputs,
               capabilities=["linear_inverse_problem", "regularization", "parameter_choice"],
               backend="numpy SVD / normal equations", complexity="O(min(m,n)^2 max(m,n)) + O(n_lambdas n^3) for L != I",
               assumptions=["Linear forward model with additive noise",
                            "Solution is small (L = I) or smooth (difference operators) in the chosen seminorm"])
    def tikhonov_regularization(self, p: TikhonovInputs, ctx) -> Out:
        """min ||A x - b||^2 + lambda^2 ||L x||^2 with lambda by GCV, L-curve corner or discrepancy principle."""
        A, b, xt = _lin(p)
        m, n = A.shape
        diag = _linear_diag(A)
        order = {"identity": 0, "first_difference": 1, "second_difference": 2}[p.regularization]
        L = None if order == 0 else _diff_matrix(n, order)
        if L is not None and n > 800:
            raise InputValidationError("difference regularization limited to 800 unknowns")
        s = diag["singular_values"]
        smax = float(s[0]) if s.size and s[0] > 0 else 1.0
        lambdas = np.logspace(math.log10(smax) - 10, math.log10(smax) + 1, p.n_lambdas)
        path = _reg_path(A, b, L, lambdas)
        rho = np.array([q[1] for q in path])
        eta = np.array([q[2] for q in path])
        gcv = np.array([q[3] for q in path])
        corner, kappa = _lcurve_corner(rho, eta)
        rule = p.selection
        w = []
        if p.regularization_parameter is not None:
            lam = p.regularization_parameter
            rule = "user"
        elif p.selection == "gcv":
            lam = float(lambdas[int(np.argmin(gcv))])
        elif p.selection == "lcurve":
            lam = float(lambdas[corner])
        else:
            if p.noise_sigma is None:
                raise InputValidationError("discrepancy principle needs noise_sigma")
            target = p.discrepancy_tau * p.noise_sigma * math.sqrt(m)
            ok = np.where(rho <= target)[0]
            if ok.size == 0:
                lam = float(lambdas[0])
                w.append("discrepancy level never reached: noise_sigma may be underestimated or model inadequate")
            else:
                lam = float(lambdas[ok.max()])
        x, rn, sn, g, dof = _reg_path(A, b, L, [lam])[0]
        # naive (least-squares / minimum-norm) inverse for comparison
        x_naive = np.linalg.lstsq(A, b, rcond=None)[0]
        outputs = {
            "x": x, "lambda": lam, "selection_rule": rule, "residual_norm": rn, "solution_seminorm": sn,
            "effective_degrees_of_freedom": dof, "conditioning": diag,
            "lcurve": {"lambda": lambdas, "residual_norm": rho, "solution_seminorm": eta, "curvature": kappa,
                       "corner_lambda": float(lambdas[corner])},
            "gcv": {"lambda": lambdas, "gcv": gcv, "gcv_lambda": float(lambdas[int(np.argmin(gcv))])},
            "x_naive_least_squares": x_naive,
            "regularization_assumption": {"identity": "minimum-norm (small x)", "first_difference": "piecewise-flat / smooth x",
                                          "second_difference": "smooth (low curvature) x"}[p.regularization],
        }
        if xt is not None:
            outputs["relative_error"] = _err(x, xt)
            outputs["relative_error_naive"] = _err(x_naive, xt)
        if diag["null_space_dimension"] > 0:
            w.append(f"A has a {diag['null_space_dimension']}-dimensional null space: data cannot distinguish solutions "
                     "differing by null-space components; the regularizer selects one")
        if diag["ill_conditioned"]:
            w.append(f"A is ill-conditioned (cond {diag['condition_number']:.2e}); the naive inverse amplifies noise")
        out = Out(outputs, warnings=w)
        if p.noise_sigma is not None:
            LtL = np.eye(n) if L is None else L.T @ L
            R = np.linalg.solve(A.T @ A + lam ** 2 * LtL, A.T)
            sd = p.noise_sigma * np.sqrt(np.sum(R ** 2, axis=1))
            outputs["noise_propagated_std"] = sd
            out.uncertainty.append(UncertaintyEstimate(
                quantity="x", estimate=x.tolist(), std=sd.tolist(), kind="standard_error", source="measurement",
                method="sigma^2 R R^T with R = (A^T A + lambda^2 L^T L)^-1 A^T",
                interpretation="Noise-propagated variance only; regularization bias is NOT included"))
            disc = rn / (p.noise_sigma * math.sqrt(m))
            out.check("residual_consistent_with_noise", 0.5 < disc < 2.0, disc, severity="warning")
        out.check("solution_finite", bool(np.all(np.isfinite(x))), None)
        if xt is not None:
            out.check("regularized_beats_naive", outputs["relative_error"] <= outputs["relative_error_naive"] + 1e-12,
                      [outputs["relative_error"], outputs["relative_error_naive"]], severity="warning")
        series = {"tikhonov": x}
        if xt is not None:
            series["true"] = xt
        out.visualizations.append(viz.line("Reconstruction", list(range(n)), series, xlabel="index", ylabel="x"))
        lc = viz.line("L-curve", rho, {"solution seminorm": eta}, xlabel="||Ax-b||", ylabel="||Lx||")
        lc["figure"]["layout"]["xaxis"]["type"] = lc["figure"]["layout"]["yaxis"]["type"] = "log"
        out.visualizations.append(lc)
        gv = viz.line("GCV function", lambdas, {"GCV": gcv}, xlabel="lambda", ylabel="GCV")
        gv["figure"]["layout"]["xaxis"]["type"] = gv["figure"]["layout"]["yaxis"]["type"] = "log"
        out.visualizations.append(gv)
        return out

    # ------------------------------------------------------------------ TSVD
    @algorithm("truncated_svd", inputs=TSVDInputs, capabilities=["linear_inverse_problem", "regularization", "picard_analysis"],
               backend="numpy SVD", complexity="O(min(m,n)^2 max(m,n))",
               assumptions=["Linear forward model", "Solution lies mostly in the span of the dominant right singular vectors"])
    def truncated_svd(self, p: TSVDInputs, ctx) -> Out:
        """Truncated-SVD solution with k by GCV, discrepancy principle or the Picard condition, plus a Picard plot."""
        A, b, xt = _lin(p)
        m, n = A.shape
        diag = _linear_diag(A)
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        beta = U.T @ b
        r = diag["rank"]
        if r == 0:
            raise InputValidationError("A has numerical rank 0 (all singular values are zero): nothing to invert")
        b_perp = max(float(b @ b - beta @ beta), 0.0)
        res2 = np.array([float(np.sum(beta[k:] ** 2) + b_perp) for k in range(1, r + 1)])
        kmax_gcv = max(1, min(r, m - 1))  # GCV is undefined when k = m (zero residual and zero denominator)
        gcv = res2[:kmax_gcv] / (m - np.arange(1, kmax_gcv + 1)) ** 2
        w = []
        if p.k is not None:
            k, rule = min(p.k, r), "user"
            if p.k > r:
                w.append(f"k reduced to numerical rank {r}")
        elif p.selection == "gcv":
            k, rule = int(np.argmin(gcv)) + 1, "gcv"
        elif p.selection == "discrepancy":
            if p.noise_sigma is None:
                raise InputValidationError("discrepancy selection needs noise_sigma")
            target = (p.discrepancy_tau * p.noise_sigma) ** 2 * m
            ok = np.where(res2 <= target)[0]
            k, rule = (int(ok[0]) + 1 if ok.size else r), "discrepancy"
        else:
            # Picard: keep components while |u_i^T b| decays faster than s_i (noise floor from the tail median)
            floor = np.median(np.abs(beta[r // 2:r])) if r > 4 else 0.0
            k = int(np.sum(np.abs(beta[:r]) > 3 * floor)) if floor > 0 else r
            k, rule = max(k, 1), "picard"
        x = Vt[:k].T @ (beta[:k] / s[:k])
        x_naive = Vt[:r].T @ (beta[:r] / s[:r])
        outputs = {"x": x, "k": k, "selection_rule": rule, "rank": r, "conditioning": diag,
                   "residual_norm": float(math.sqrt(res2[k - 1])), "solution_norm": float(np.linalg.norm(x)),
                   "picard": {"singular_values": s, "abs_coefficients": np.abs(beta), "solution_coefficients": np.abs(beta) / np.where(s > 0, s, np.nan)},
                   "gcv": gcv, "x_naive_full_rank": x_naive,
                   "regularization_assumption": f"components beyond the {k} largest singular values are discarded "
                                                "(treated as noise-dominated)"}
        if xt is not None:
            outputs["relative_error"] = _err(x, xt)
            outputs["relative_error_naive"] = _err(x_naive, xt)
        if diag["null_space_dimension"] > 0:
            w.append(f"null space dimension {diag['null_space_dimension']}: the minimum-norm solution is reported")
        out = Out(outputs, warnings=w)
        if p.noise_sigma is not None:
            sd = p.noise_sigma * np.sqrt(np.sum((Vt[:k].T / s[:k]) ** 2, axis=1))
            outputs["noise_propagated_std"] = sd
            out.uncertainty.append(UncertaintyEstimate(quantity="x", estimate=x.tolist(), std=sd.tolist(),
                                                       kind="standard_error", source="measurement",
                                                       method="sigma * ||V_k S_k^-1 row||",
                                                       interpretation="Noise propagation only; truncation bias excluded"))
        out.check("solution_finite", bool(np.all(np.isfinite(x))), None)
        pic = viz.line("Picard plot", list(range(1, len(s) + 1)),
                       {"sigma_i": s, "|u_i^T b|": np.abs(beta), "|u_i^T b|/sigma_i": np.abs(beta) / np.where(s > 0, s, np.nan)},
                       xlabel="i", ylabel="magnitude", mode="lines+markers")
        pic["figure"]["layout"]["yaxis"]["type"] = "log"
        out.visualizations.append(pic)
        series = {"tsvd": x}
        if xt is not None:
            series["true"] = xt
        out.visualizations.append(viz.line("Reconstruction", list(range(n)), series, xlabel="index", ylabel="x"))
        return out

    # ------------------------------------------------------------------ sparse
    @algorithm("sparse_reconstruction", inputs=SparseInputs,
               capabilities=["sparse_recovery", "compressed_sensing", "regularization"],
               backend="FISTA/ISTA (numpy), scikit-learn Lasso/LassoCV and OrthogonalMatchingPursuit",
               complexity="O(iterations * m n)",
               assumptions=["Unknown is (approximately) sparse", "A satisfies incoherence / restricted-isometry-type "
                            "conditions for exact support recovery"], deterministic=False)
    def sparse_reconstruction(self, p: SparseInputs, ctx) -> Out:
        """l1-regularized (LASSO, ISTA, FISTA) or greedy (OMP) sparse reconstruction."""
        A, b, xt = _lin(p)
        m, n = A.shape
        norms = np.linalg.norm(A, axis=0)
        An = A / np.where(norms > 0, norms, 1)
        G = np.abs(An.T @ An)
        np.fill_diagonal(G, 0)
        mu = float(G.max()) if n > 1 else 0.0
        w = []
        alpha = p.alpha
        alpha_rule = "user"
        info: dict[str, Any] = {}
        if p.method in ("ista", "fista", "lasso") and alpha is None and p.method != "lasso":
            if p.noise_sigma is not None:
                alpha = p.noise_sigma * math.sqrt(2 * math.log(max(n, 2))) * float(norms.max())
                alpha_rule = "universal threshold sigma sqrt(2 log n) max||a_j||"
            else:
                alpha = 0.05 * float(np.max(np.abs(A.T @ b)))
                alpha_rule = "5% of lambda_max = ||A^T b||_inf"
        if p.method in ("ista", "fista"):
            Lc = float(np.linalg.norm(A, 2) ** 2)
            x = np.zeros(n)
            y, tk = x.copy(), 1.0
            hist = []
            it = 0
            for it in range(1, p.max_iter + 1):  # noqa: B007 - iteration count reported after the loop
                if it % 500 == 0:
                    ctx.check_cancelled()
                z = (y if p.method == "fista" else x) - A.T @ (A @ (y if p.method == "fista" else x) - b) / Lc
                xn = np.sign(z) * np.maximum(np.abs(z) - alpha / Lc, 0)
                if p.method == "fista":
                    tn = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
                    y = xn + (tk - 1) / tn * (xn - x)
                    tk = tn
                dx = np.linalg.norm(xn - x) / max(np.linalg.norm(x), 1e-12)
                x = xn
                if it % 10 == 0 or it == 1:
                    hist.append(float(0.5 * np.sum((A @ x - b) ** 2) + alpha * np.sum(np.abs(x))))
                if dx < p.tol and it > 5:
                    break
            info = {"iterations": it, "objective_history": hist, "lipschitz_constant": Lc}
            converged = it < p.max_iter
            if not converged:
                w.append("maximum iterations reached before convergence")
        elif p.method == "lasso":
            from sklearn.linear_model import Lasso, LassoCV

            rng = ctx.rng()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if alpha is None:
                    cv = LassoCV(cv=min(5, m), fit_intercept=False, max_iter=p.max_iter, tol=p.tol,
                                 random_state=int(rng.integers(2 ** 31 - 1)), selection="random").fit(A, b)
                    alpha = float(cv.alpha_ * m)
                    alpha_rule = "5-fold cross-validation (LassoCV)"
                    x = cv.coef_.copy()
                else:
                    x = Lasso(alpha=alpha / m, fit_intercept=False, max_iter=p.max_iter, tol=p.tol).fit(A, b).coef_.copy()
            converged = True
        else:
            from sklearn.linear_model import OrthogonalMatchingPursuit

            kw = {}
            if p.n_nonzero is not None:
                kw["n_nonzero_coefs"] = min(p.n_nonzero, n, m)
                alpha_rule = "fixed sparsity"
            elif p.noise_sigma is not None:
                kw["tol"] = (p.noise_sigma ** 2) * m * 1.1
                alpha_rule = "residual tolerance 1.1 m sigma^2"
            else:
                raise InputValidationError("OMP needs n_nonzero or noise_sigma")
            x = OrthogonalMatchingPursuit(fit_intercept=False, **kw).fit(A, b).coef_.copy()
            converged = True
        support = np.where(np.abs(x) > p.support_threshold)[0]
        x_l1 = x.copy()
        if p.debias and support.size and p.method != "omp":
            if support.size <= m:
                x = np.zeros(n)
                x[support] = np.linalg.lstsq(A[:, support], b, rcond=None)[0]
            else:
                w.append("support larger than number of data; debiasing skipped")
        outputs = {"x": x, "x_before_debias": x_l1, "support": support, "support_size": int(support.size),
                   "alpha": alpha, "alpha_rule": alpha_rule, "mutual_coherence": mu,
                   "residual_norm": float(np.linalg.norm(A @ x - b)), "solver": info,
                   "coherence_recovery_bound": float(0.5 * (1 + 1 / mu)) if mu > 0 else float("inf"),
                   "regularization_assumption": "sparsity (few non-zero coefficients)"}
        if support.size >= outputs["coherence_recovery_bound"]:
            w.append("support size exceeds the mutual-coherence guarantee (1 + 1/mu)/2; exact recovery not guaranteed")
        if xt is not None:
            ts = set(np.where(np.abs(xt) > p.support_threshold)[0].tolist())
            es = set(support.tolist())
            outputs["relative_error"] = _err(x, xt)
            outputs["support_precision"] = len(ts & es) / max(len(es), 1)
            outputs["support_recall"] = len(ts & es) / max(len(ts), 1)
            outputs["relative_error_min_norm"] = _err(np.linalg.lstsq(A, b, rcond=None)[0], xt)
        if m < n:
            w.append(f"underdetermined system ({m} < {n}): uniqueness relies entirely on the sparsity assumption")
        out = Out(outputs, warnings=w)
        out.check("converged", converged, None, severity="warning")
        out.check("solution_finite", bool(np.all(np.isfinite(x))), None)
        series = {"estimate": x}
        if xt is not None:
            series["true"] = xt
        out.visualizations.append(viz.line("Sparse reconstruction", list(range(n)), series, xlabel="index",
                                           ylabel="x", mode="markers"))
        return out

    # ------------------------------------------------------------------ Bayesian linear Gaussian
    @algorithm("bayesian_linear_gaussian", inputs=BayesLinearInputs,
               capabilities=["bayesian_inversion", "uncertainty_quantification", "model_evidence"],
               backend="numpy closed form", complexity="O(n^3 + m^3)",
               assumptions=["Linear forward model", "Gaussian prior and Gaussian measurement noise (known covariances)"],
               deterministic=False)
    def bayesian_linear_gaussian(self, p: BayesLinearInputs, ctx) -> Out:
        """Exact Gaussian posterior, evidence and information gain for b = A x + e."""
        A = as_array(p.A, "A", 2)
        b = as_array(p.b, "b", 1)
        m, n = A.shape
        if len(b) != m:
            raise InputValidationError("b length must equal rows of A")
        if n > 3000 or m > 5000:
            raise InputValidationError("problem too large for dense closed form")
        mu = np.broadcast_to(as_array(p.prior_mean, "prior_mean"), (n,)).astype(float)
        if p.prior_cov is not None:
            Cp = as_array(p.prior_cov, "prior_cov", 2)
            if Cp.shape != (n, n) or not np.allclose(Cp, Cp.T):
                raise InputValidationError("prior_cov must be symmetric n x n")
        else:
            if p.prior_std is None:
                raise InputValidationError("give prior_std or prior_cov")
            sd = np.broadcast_to(as_array(p.prior_std, "prior_std"), (n,))
            if np.any(sd <= 0):
                raise InputValidationError("prior_std must be positive")
            Cp = np.diag(sd ** 2)
        ns = np.broadcast_to(as_array(p.noise_std, "noise_std"), (m,))
        if np.any(ns <= 0):
            raise InputValidationError("noise_std must be positive")
        try:
            Lp = np.linalg.cholesky(Cp)
        except np.linalg.LinAlgError:
            raise InputValidationError("prior covariance is not positive definite") from None
        Cn_inv = 1 / ns ** 2
        Cp_inv = np.linalg.inv(Cp)
        H = A.T @ (A * Cn_inv[:, None])
        Cpost = np.linalg.inv(H + Cp_inv)
        Cpost = 0.5 * (Cpost + Cpost.T)
        mpost = Cpost @ (A.T @ (Cn_inv * b) + Cp_inv @ mu)
        S = A @ Cp @ A.T + np.diag(ns ** 2)
        r = b - A @ mu
        sign, logdet = np.linalg.slogdet(S)
        log_ev = float(-0.5 * (r @ np.linalg.solve(S, r) + logdet + m * math.log(2 * math.pi)))
        # KL(posterior || prior)
        _, ld_post = np.linalg.slogdet(Cpost)
        ld_prior = 2 * float(np.sum(np.log(np.diag(Lp))))
        dmu = mpost - mu
        kl = 0.5 * (np.trace(Cp_inv @ Cpost) + dmu @ Cp_inv @ dmu - n + ld_prior - ld_post)
        post_sd = np.sqrt(np.diag(Cpost))
        prior_sd = np.sqrt(np.diag(Cp))
        z = stats.norm.ppf(0.5 + p.credible_level / 2)
        # data resolution / "number of parameters constrained by data"
        resolution = np.eye(n) - Cpost @ Cp_inv
        outputs = {
            "posterior_mean": mpost, "posterior_cov": Cpost, "posterior_std": post_sd,
            "credible_intervals": np.column_stack([mpost - z * post_sd, mpost + z * post_sd]),
            "prior_std": prior_sd, "variance_reduction": 1 - post_sd ** 2 / prior_sd ** 2,
            "log_evidence": log_ev, "information_gain_nats": float(kl),
            "degrees_of_freedom_for_signal": float(np.trace(resolution)), "model_resolution_matrix": resolution,
            "posterior_predictive_mean": A @ mpost,
            "map_equals_tikhonov_note": ("With iid prior std s_p and noise std s_n the posterior mean equals the "
                                         "Tikhonov solution with lambda = s_n / s_p around the prior mean."),
        }
        if p.n_samples:
            rng = ctx.rng()
            Lc = np.linalg.cholesky(Cpost + 1e-12 * np.eye(n) * np.trace(Cpost) / n)
            outputs["posterior_samples"] = mpost + rng.standard_normal((p.n_samples, n)) @ Lc.T
        if p.x_true is not None:
            xt = as_array(p.x_true, "x_true", 1)
            outputs["relative_error"] = _err(mpost, xt)
            outputs["credible_coverage"] = float(np.mean(np.abs(xt - mpost) <= z * post_sd))
        w = []
        weak = np.where(outputs["variance_reduction"] < 0.1)[0]
        if weak.size:
            w.append(f"{weak.size} unknown(s) have < 10% variance reduction: posterior there is prior-dominated")
        out = Out(outputs, warnings=w)
        out.check("posterior_variance_not_above_prior", bool(np.all(post_sd <= prior_sd * (1 + 1e-9))), None)
        out.check("posterior_cov_positive_definite", bool(np.all(np.linalg.eigvalsh(Cpost) > 0)), None)
        out.uncertainty.append(UncertaintyEstimate(
            quantity="x", estimate=mpost.tolist(), lower=(mpost - z * post_sd).tolist(), upper=(mpost + z * post_sd).tolist(),
            std=post_sd.tolist(), level=p.credible_level, kind="credible_interval", source="parameter",
            method="closed-form Gaussian posterior", interpretation="Exact under the linear-Gaussian model and stated prior"))
        idx = list(range(n))
        out.visualizations.append(viz.band("Posterior mean and credible band", idx, mpost, mpost - z * post_sd,
                                           mpost + z * post_sd, name="posterior mean"))
        out.visualizations.append(viz.bar("Variance reduction (data information)", idx, outputs["variance_reduction"],
                                          ylabel="1 - var_post/var_prior"))
        return out

    # ------------------------------------------------------------------ deconvolution
    @algorithm("deconvolution_1d", inputs=DeconvInputs, capabilities=["deconvolution", "regularization"],
               backend="numpy (Toeplitz operator, FFT Wiener, Richardson-Lucy)", complexity="O(n^3) Tikhonov; O(n log n) Wiener",
               assumptions=["Known, shift-invariant point-spread function", "Zero boundary outside the signal "
                            "(Wiener assumes periodic boundaries)", "Additive white noise"])
    def deconvolution_1d(self, p: DeconvInputs, ctx) -> Out:
        """Recover a 1-D signal blurred by a known kernel: naive inverse vs Tikhonov, Wiener, Richardson-Lucy."""
        bvec = as_array(p.signal, "signal", 1)
        n = len(bvec)
        if p.kernel is not None:
            k = as_array(p.kernel, "kernel", 1)
            if len(k) % 2 == 0:
                raise InputValidationError("kernel length must be odd (centered)")
        elif p.kernel_gaussian_sigma is not None:
            h = int(math.ceil(4 * p.kernel_gaussian_sigma))
            u = np.arange(-h, h + 1)
            k = np.exp(-0.5 * (u / p.kernel_gaussian_sigma) ** 2)
        else:
            raise InputValidationError("give kernel or kernel_gaussian_sigma")
        if k.sum() <= 0:
            raise InputValidationError("kernel must have positive sum")
        k = k / k.sum()
        c = len(k) // 2
        Kmat = np.zeros((n, n))
        for i in range(n):
            for j in range(max(0, i - c), min(n, i + c + 1)):
                Kmat[i, j] = k[c + i - j]
        xt = as_array(p.x_true, "x_true", 1) if p.x_true is not None else None
        if xt is not None and len(xt) != n:
            raise InputValidationError("x_true length must match signal")
        methods = ["naive", "tikhonov", "wiener", "richardson_lucy"] if p.method == "all" else [p.method]
        res: dict[str, Any] = {}
        w = []
        diag = _linear_diag(Kmat)
        for mth in methods:
            ctx.check_cancelled()
            if mth == "naive":
                x = np.linalg.lstsq(Kmat, bvec, rcond=None)[0]
                res[mth] = {"x": x}
            elif mth == "tikhonov":
                order = {"identity": 0, "first_difference": 1, "second_difference": 2}[p.regularization]
                L = None if order == 0 else _diff_matrix(n, order)
                s0 = float(diag["singular_values"][0])
                lambdas = np.logspace(math.log10(s0) - 8, math.log10(s0), 50)
                path = _reg_path(Kmat, bvec, L, lambdas)
                rho = np.array([q[1] for q in path])
                if p.noise_sigma is not None:
                    ok = np.where(rho <= 1.02 * p.noise_sigma * math.sqrt(n))[0]
                    i = int(ok.max()) if ok.size else 0
                    rule = "discrepancy"
                else:
                    i = int(np.argmin([q[3] for q in path]))
                    rule = "gcv"
                res[mth] = {"x": path[i][0], "lambda": float(lambdas[i]), "rule": rule}
            elif mth == "wiener":
                kpad = np.zeros(n)
                kpad[:len(k)] = k
                kpad = np.roll(kpad, -c)
                H = np.fft.rfft(kpad)
                B = np.fft.rfft(bvec)
                if p.noise_sigma is not None:
                    sig_pow = max(float(np.mean(bvec ** 2)) - p.noise_sigma ** 2, 1e-12)
                    nsr = p.noise_sigma ** 2 / sig_pow
                    rule = "NSR = sigma^2 / (signal power - sigma^2)"
                else:
                    nsr = 1e-2
                    rule = "default NSR = 0.01 (no noise_sigma given)"
                x = np.fft.irfft(np.conj(H) * B / (np.abs(H) ** 2 + nsr), n)
                res[mth] = {"x": x, "noise_to_signal": nsr, "rule": rule}
            else:
                if np.any(bvec < 0):
                    w.append("Richardson-Lucy assumes non-negative data; negative values clipped")
                bb = np.clip(bvec, 1e-12, None)
                x = np.full(n, bb.mean())
                ones = Kmat.T @ np.ones(n)
                for _ in range(p.rl_iterations):
                    x = x * (Kmat.T @ (bb / np.maximum(Kmat @ x, 1e-12))) / np.maximum(ones, 1e-12)
                res[mth] = {"x": x, "iterations": p.rl_iterations,
                            "note": "iteration count acts as the regularization parameter (early stopping)"}
            r = res[mth]
            r["residual_norm"] = float(np.linalg.norm(Kmat @ r["x"] - bvec))
            if xt is not None:
                r["relative_error"] = _err(r["x"], xt)
        if diag["ill_conditioned"]:
            w.append(f"blur operator condition number {diag['condition_number']:.2e}: naive inversion is unstable")
        outputs = {"methods": res, "kernel": k, "conditioning": diag}
        if xt is not None:
            errs = {mm: v["relative_error"] for mm, v in res.items()}
            outputs["best_method"] = min(errs, key=errs.get)
        out = Out(outputs, warnings=w)
        out.check("all_finite", all(np.all(np.isfinite(v["x"])) for v in res.values()), None)
        if xt is not None and "naive" in res and "tikhonov" in res:
            out.check("tikhonov_beats_naive", res["tikhonov"]["relative_error"] <= res["naive"]["relative_error"],
                      None, severity="warning")
        series = {"observed": bvec}
        for mm, v in res.items():
            if mm != "naive" or not diag["ill_conditioned"]:
                series[mm] = v["x"]
        if xt is not None:
            series["true"] = xt
        out.visualizations.append(viz.line("Deconvolution", list(range(n)), series, xlabel="sample", ylabel="value"))
        return out

    # ------------------------------------------------------------------ diffusion source
    @algorithm("diffusion_source_estimation", inputs=DiffusionSourceInputs,
               capabilities=["source_localization", "parameter_identification", "non_uniqueness_analysis"],
               backend="analytic 1-D Green's function (method of images) + profile least squares + scipy least_squares",
               complexity="O(n_grid * n_data) profile + local refinement",
               assumptions=["Instantaneous point release at t = 0", "Constant diffusivity, no advection or decay",
                            "Infinite line or reflecting walls at the domain ends", "Gaussian measurement noise"])
    def diffusion_source_estimation(self, p: DiffusionSourceInputs, ctx) -> Out:
        """Locate an instantaneous point source (position, mass, optionally diffusivity) from sensor time series."""
        xs = as_array(p.sensor_positions, "sensor_positions", 1)
        ts = as_array(p.times, "times", 1)
        Y = as_array(p.observations, "observations", 2)
        if Y.shape != (len(ts), len(xs)):
            raise InputValidationError(f"observations must have shape (n_times, n_sensors) = {(len(ts), len(xs))}")
        if np.any(ts <= 0):
            raise InputValidationError("sampling times must be > 0 (release at t = 0)")
        a, bnd = p.domain
        if not a < bnd:
            raise InputValidationError("domain must satisfy a < b")
        Lw = bnd - a
        T, X = np.meshgrid(ts, xs, indexing="ij")
        y = Y.ravel()
        n_images = 6

        def green(x0, D):
            tt = T
            g = np.exp(-(X - x0) ** 2 / (4 * D * tt))
            if p.boundary == "reflecting":
                for kk in range(-n_images, n_images + 1):
                    if kk == 0:
                        continue
                    shift = 2 * kk * Lw
                    g = g + np.exp(-(X - (x0 + shift)) ** 2 / (4 * D * tt))
                    g = g + np.exp(-(X - (2 * a - x0 + shift)) ** 2 / (4 * D * tt))
                g = g + np.exp(-(X - (2 * a - x0)) ** 2 / (4 * D * tt))
            return (g / np.sqrt(4 * np.pi * D * tt)).ravel()

        def best_mass(g):
            gg = float(g @ g)
            return max(float(g @ y) / gg, 0.0) if gg > 0 else 0.0

        grid = np.linspace(a, bnd, p.n_grid)
        D_candidates = [p.diffusivity] if p.diffusivity is not None else list(np.logspace(-4, 2, 25) * Lw ** 2 / max(ts.max(), 1e-12))
        prof = np.full(p.n_grid, np.inf)
        prof_D = np.zeros(p.n_grid)
        for i, x0 in enumerate(grid):
            if i % 50 == 0:
                ctx.check_cancelled()
            for D in D_candidates:
                g = green(x0, D)
                M = best_mass(g)
                ssr = float(np.sum((y - M * g) ** 2))
                if ssr < prof[i]:
                    prof[i], prof_D[i] = ssr, D

        def resid(th):
            x0, lm = th[0], th[1]
            D = p.diffusivity if p.diffusivity is not None else math.exp(th[2])
            return math.exp(lm) * green(x0, D) - y

        # refine each local minimum of the profile
        cand = [i for i in range(p.n_grid) if (i == 0 or prof[i] <= prof[i - 1]) and (i == p.n_grid - 1 or prof[i] <= prof[i + 1])]
        cand = sorted(cand, key=lambda i: prof[i])[:6]
        fits = []
        for i in cand:
            M0 = max(best_mass(green(grid[i], prof_D[i])), 1e-12)
            th0 = [grid[i], math.log(M0)] + ([] if p.diffusivity is not None else [math.log(prof_D[i])])
            lo = [a, -np.inf] + ([] if p.diffusivity is not None else [-np.inf])
            hi = [bnd, np.inf] + ([] if p.diffusivity is not None else [np.inf])
            r = optimize.least_squares(resid, th0, bounds=(lo, hi), x_scale="jac", max_nfev=500)
            fits.append((float(np.sum(r.fun ** 2)), r))
        fits.sort(key=lambda f: f[0])
        ssr, r = fits[0]
        nd = len(y)
        npar = 2 if p.diffusivity is not None else 3
        sigma2 = p.noise_sigma ** 2 if p.noise_sigma is not None else ssr / max(nd - npar, 1)
        thr = float(stats.chi2.ppf(p.confidence_level, 1))
        # alternative solutions: distinct local minima with comparable fit
        alts = []
        for s2, rr in fits[1:]:
            if (s2 - ssr) / sigma2 < thr and abs(rr.x[0] - r.x[0]) > 0.02 * Lw and \
                    all(abs(rr.x[0] - q["location"]) > 0.02 * Lw for q in alts):
                alts.append({"location": float(rr.x[0]), "mass": float(math.exp(rr.x[1])), "delta_chi2": float((s2 - ssr) / sigma2)})
        J = r.jac
        cov_raw = sigma2 * np.linalg.pinv(J.T @ J)
        se_x = float(math.sqrt(max(cov_raw[0, 0], 0)))
        M = float(math.exp(r.x[1]))
        se_M = float(M * math.sqrt(max(cov_raw[1, 1], 0)))
        D_hat = p.diffusivity if p.diffusivity is not None else float(math.exp(r.x[2]))
        dprof = (prof - prof.min()) / sigma2
        region = grid[dprof < thr]
        z = stats.norm.ppf(0.5 + p.confidence_level / 2)
        s = np.linalg.svd(J, compute_uv=False)
        cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
        w = []
        if alts:
            w.append(f"non-unique source location: {len(alts)} alternative location(s) fit the data equally well "
                     f"(e.g. mirror positions for a symmetric sensor layout): {[round(q['location'], 4) for q in alts]}")
        if len(xs) == 1:
            w.append("a single sensor cannot distinguish locations symmetric about it")
        outputs = {"location": float(r.x[0]), "mass": M, "diffusivity": D_hat,
                   "standard_errors": {"location": se_x, "mass": se_M,
                                       **({} if p.diffusivity is not None else {"diffusivity": float(D_hat * math.sqrt(max(cov_raw[2, 2], 0)))})},
                   "alternative_solutions": alts, "unique": not alts,
                   "location_profile": {"x": grid, "delta_chi2": dprof, "threshold": thr},
                   "profile_confidence_region": [float(region.min()), float(region.max())] if region.size else None,
                   "jacobian_condition_number": cond, "ssr": ssr,
                   "noise_sigma_estimate": None if p.noise_sigma is not None else math.sqrt(sigma2),
                   "fitted": (math.exp(r.x[1]) * green(r.x[0], D_hat)).reshape(Y.shape)}
        out = Out(outputs, warnings=w)
        out.check("refinement_converged", r.status > 0, r.message, severity="warning")
        out.check("location_unique", not alts, alts, severity="warning")
        out.uncertainty.append(UncertaintyEstimate(quantity="source_location", estimate=float(r.x[0]), std=se_x,
                                                   lower=float(r.x[0] - z * se_x), upper=float(r.x[0] + z * se_x),
                                                   level=p.confidence_level, kind="confidence_interval", source="parameter",
                                                   method="Gauss-Newton covariance", interpretation=(
                                                       "Local interval around the best solution; see alternative_solutions "
                                                       "and location_profile for global ambiguity")))
        out.uncertainty.append(UncertaintyEstimate(quantity="source_mass", estimate=M, std=se_M, kind="standard_error",
                                                   source="parameter", method="delta method on log-mass"))
        g, d = downsample(grid, dprof, max_points=1000)
        out.visualizations.append(viz.line("Source-location profile", g, {"delta chi^2": d, "threshold": [thr] * len(g)},
                                           xlabel="x0", ylabel="delta chi^2"))
        out.visualizations.append(viz.heatmap("Observed concentrations", Y, list(xs), list(ts)))
        return out
