"""Engine 37 — Data Assimilation Engine: combines dynamical models with noisy observations to estimate hidden
states. Linear Kalman filter + Rauch-Tung-Striebel smoother, extended (sympy Jacobians) and unscented Kalman
filters, stochastic ensemble Kalman filter with perturbed observations and inflation, bootstrap particle filter
(systematic resampling, ESS), static multi-sensor fusion, sequential EnKF assimilation into ODE models (with
optional joint parameter estimation), 3D-Var and strong-constraint 4D-Var (adjoint gradient).

All estimates are conditional on the stated model, noise covariances and observation operators; consistency
diagnostics (NIS/NEES, innovation statistics) are reported so mis-specified covariances can be detected."""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal

import numpy as np
import sympy as sp
from pydantic import Field
from scipy import integrate, optimize, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Obs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.odeguard import NonFiniteDerivative, blowup_event, guard
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array, downsample

GAUSS = ["Process and measurement noise are zero-mean, white, mutually independent and Gaussian with the given "
         "covariances", "Model and observation operators are correctly specified"]

Cov = float | list[float] | list[list[float]]


def _cov(v: Any, n: int, name: str, allow_zero: bool = False) -> np.ndarray:
    a = as_array(v, name)
    if a.ndim == 0:
        M = float(a) * np.eye(n)
    elif a.ndim == 1:
        if len(a) != n:
            raise InputValidationError(f"{name}: expected {n} variances, got {len(a)}")
        M = np.diag(a)
    elif a.ndim == 2:
        if a.shape != (n, n):
            raise InputValidationError(f"{name}: expected shape {(n, n)}, got {a.shape}")
        M = a
    else:
        raise InputValidationError(f"{name}: must be scalar, vector of variances or matrix")
    if not np.allclose(M, M.T, atol=1e-10 * max(1.0, np.abs(M).max())):
        raise InputValidationError(f"{name} must be symmetric")
    ev = np.linalg.eigvalsh(M) if n else np.array([1.0])
    if ev.min() < -1e-10 * max(1.0, ev.max()) or (not allow_zero and ev.min() <= 0):
        raise InputValidationError(f"{name} must be positive {'semi-' if allow_zero else ''}definite")
    return 0.5 * (M + M.T)


def _sym(P):
    return 0.5 * (P + P.T)


# =========================================================================== model


class SSMInputs(Inputs):
    state_vars: list[str] = Field(..., min_length=1, max_length=50)
    transition_matrix: list[list[float]] | None = Field(None, description="linear model x_{k+1} = F x_k")
    transition: dict[str, str] | None = Field(
        None, description="nonlinear model: state -> safe expression (next value, or time derivative if continuous)")
    continuous: bool = Field(False, description="transition expressions are ODE right-hand sides integrated over dt")
    dt: float = Field(1.0, gt=0, description="time step between observations (continuous models)")
    substeps: int = Field(1, ge=1, le=1000, description="RK4 substeps per dt (continuous models)")
    observation_matrix: list[list[float]] | None = Field(None, description="linear observation y = H x")
    observation: dict[str, str] | None = Field(None, description="nonlinear observation name -> expression of states")
    parameters: dict[str, float] = Field(default_factory=dict, description="constants used by the expressions")
    Q: Cov = Field(..., description="process-noise covariance per step (scalar, variances or matrix)")
    R: Cov = Field(..., description="measurement-noise covariance")
    x0: list[float] = Field(..., description="prior mean of the state at the first observation time")
    P0: Cov = Field(..., description="prior covariance at the first observation time")
    observations: list[list[Obs | None]] = Field(..., min_length=1, max_length=100_000,
                                                   description="T x p observations (None = missing)")
    x_true: list[list[float]] | None = Field(None, description="optional true states (T x n) for RMSE / NEES")


class _Model:
    def __init__(self, p: SSMInputs):
        self.names = list(p.state_vars)
        n = self.n = len(self.names)
        if len(set(self.names)) != n:
            raise InputValidationError("duplicate state names")
        self.pnames = list(p.parameters)
        self.pvals = [float(v) for v in p.parameters.values()]
        allowed = self.names + self.pnames
        syms = [sp.Symbol(s, real=True) for s in self.names]
        self.continuous = p.continuous
        self.dt, self.sub = p.dt, p.substeps
        if (p.transition_matrix is None) == (p.transition is None):
            raise InputValidationError("give exactly one of transition_matrix or transition")
        if p.transition_matrix is not None:
            self.F = as_array(p.transition_matrix, "transition_matrix", 2)
            if self.F.shape != (n, n):
                raise InputValidationError(f"transition_matrix must be {n} x {n}")
            if p.continuous:
                raise InputValidationError("continuous=true requires expression dynamics")
            self.linear_f = True
        else:
            self.linear_f = False
            missing = [s for s in self.names if s not in p.transition]
            if missing or set(p.transition) - set(self.names):
                raise InputValidationError("transition must define exactly one expression per state")
            exprs = [parse_expression(p.transition[s], allowed_symbols=allowed) for s in self.names]
            self.f_funcs = [compile_numeric(e, allowed) for e in exprs]
            Jm = sp.Matrix(exprs).jacobian(syms)
            self.jf_funcs = [[compile_numeric(Jm[i, j], allowed) for j in range(n)] for i in range(n)]
        if (p.observation_matrix is None) == (p.observation is None):
            raise InputValidationError("give exactly one of observation_matrix or observation")
        if p.observation_matrix is not None:
            self.H = as_array(p.observation_matrix, "observation_matrix", 2)
            if self.H.shape[1] != n:
                raise InputValidationError(f"observation_matrix must have {n} columns")
            self.linear_h = True
            self.obs_names = [f"y{i}" for i in range(self.H.shape[0])]
        else:
            self.linear_h = False
            self.obs_names = list(p.observation)
            exprs = [parse_expression(p.observation[o], allowed_symbols=allowed) for o in self.obs_names]
            self.h_funcs = [compile_numeric(e, allowed) for e in exprs]
            Jm = sp.Matrix(exprs).jacobian(syms)
            self.jh_funcs = [[compile_numeric(Jm[i, j], allowed) for j in range(n)] for i in range(len(exprs))]
        self.m = len(self.obs_names)
        self.linear = self.linear_f and self.linear_h

    # -- vectorized evaluation; x has shape (n,) or (n, N)
    def _ev(self, funcs, x):
        shape = x.shape[1:]
        return np.array([np.broadcast_to(np.asarray(fn(*x, *self.pvals), float), shape) for fn in funcs], dtype=float)

    def _jac(self, funcs, x):
        return np.array([[float(fn(*x, *self.pvals)) for fn in row] for row in funcs], dtype=float)

    def step(self, x):
        if self.linear_f:
            return self.F @ x
        if not self.continuous:
            return self._ev(self.f_funcs, x)
        h = self.dt / self.sub
        for _ in range(self.sub):
            k1 = self._ev(self.f_funcs, x)
            k2 = self._ev(self.f_funcs, x + 0.5 * h * k1)
            k3 = self._ev(self.f_funcs, x + 0.5 * h * k2)
            k4 = self._ev(self.f_funcs, x + h * k3)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def step_jac(self, x):
        """Exact Jacobian of the (discretized) one-step map at x (tangent-linear model)."""
        if self.linear_f:
            return self.F
        if not self.continuous:
            return self._jac(self.jf_funcs, x)
        h = self.dt / self.sub
        eye = np.eye(self.n)
        M = eye.copy()
        for _ in range(self.sub):
            k1 = self._ev(self.f_funcs, x)
            J1 = self._jac(self.jf_funcs, x)
            x2 = x + 0.5 * h * k1
            k2 = self._ev(self.f_funcs, x2)
            J2 = self._jac(self.jf_funcs, x2) @ (eye + 0.5 * h * J1)
            x3 = x + 0.5 * h * k2
            k3 = self._ev(self.f_funcs, x3)
            J3 = self._jac(self.jf_funcs, x3) @ (eye + 0.5 * h * J2)
            x4 = x + h * k3
            k4 = self._ev(self.f_funcs, x4)
            J4 = self._jac(self.jf_funcs, x4) @ (eye + h * J3)
            M = (eye + h / 6 * (J1 + 2 * J2 + 2 * J3 + J4)) @ M
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return M

    def h(self, x):
        return self.H @ x if self.linear_h else self._ev(self.h_funcs, x)

    def h_jac(self, x):
        return self.H if self.linear_h else self._jac(self.jh_funcs, x)


def _setup(p: SSMInputs):
    mdl = _Model(p)
    n, m = mdl.n, mdl.m
    Q = _cov(p.Q, n, "Q", allow_zero=True)
    R = _cov(p.R, m, "R")
    x0 = as_array(p.x0, "x0", 1)
    if len(x0) != n:
        raise InputValidationError(f"x0 must have {n} entries")
    P0 = _cov(p.P0, n, "P0", allow_zero=True)
    Y = np.array([[np.nan if v is None else float(v) for v in row] for row in p.observations], dtype=float)
    if Y.ndim != 2 or Y.shape[1] != m:
        raise InputValidationError(f"observations must be T x {m} (observation dimension)")
    if np.isinf(Y).any():
        raise InputValidationError("observations contain infinite values")
    xt = None
    if p.x_true is not None:
        xt = as_array(p.x_true, "x_true", 2)
        if xt.shape != (len(Y), n):
            raise InputValidationError(f"x_true must have shape {(len(Y), n)}")
    return mdl, Q, R, x0, P0, Y, xt


def _observation_coverage(out: Out, Y: np.ndarray) -> None:
    """Report how much of the observation array is present; warn when there is nothing to assimilate.

    With no observations a filter returns the prior propagated through the model (an open-loop forecast);
    the output must not read as an estimate informed by data.
    """
    Y = np.asarray(Y, float)
    obs = np.isfinite(Y)
    per_time = obs.any(axis=1)
    runs, longest = 0, 0
    for v in per_time:
        runs = 0 if v else runs + 1
        longest = max(longest, runs)
    cov = {"n_times": int(Y.shape[0]), "n_values": int(Y.size), "n_observed_values": int(obs.sum()),
           "fraction_observed": float(obs.mean()) if Y.size else 0.0,
           "n_times_without_observation": int((~per_time).sum()), "longest_unobserved_run": int(longest),
           "fraction_observed_per_channel": obs.mean(axis=0).tolist() if Y.size else []}
    out.outputs["observation_coverage"] = cov
    out.check("has_observations", bool(obs.any()), cov["n_observed_values"])
    if not obs.any():
        out.warnings.append("No observations at all: every value is missing, so the result is the prior (the "
                            "background, or the model forecast from x0), not an estimate informed by data.")
        return
    dead = [j for j in range(Y.shape[1]) if not obs[:, j].any()]
    if dead:
        out.warnings.append(f"Observation channel(s) {dead} have no values at all; those components are not "
                            "constrained by data.")
    if Y.shape[0] > 1 and longest >= max(2, Y.shape[0] // 4):
        out.warnings.append(f"The longest run without any observation is {longest} of {Y.shape[0]} steps; estimates "
                            "there are model predictions with growing uncertainty.")


def _open_loop(out: Out, mdl: _Model, x0, Y: np.ndarray, xt, est: np.ndarray) -> None:
    """Built-in no-assimilation baseline: the model run forward from x0 with no updates (open loop).

    Both sides are compared as forecasts of data they have not seen: the open loop at step k against y_k, and the
    one-step model forecast from the previous analysis, h(f(x^a_{k-1})), against y_k. Step 0 is identical for both
    and is left out. With true states, state RMSE and a skill score 1 - RMSE_filter / RMSE_open_loop are added.
    """
    T = len(Y)
    ol = np.full((T, mdl.n), np.nan)
    x = np.asarray(x0, float)
    with np.errstate(all="ignore"):
        for k in range(T):
            if k:
                x = mdl.step(x)
            if not np.all(np.isfinite(x)):
                break  # the free-running model diverged; later steps stay NaN
            ol[k] = x
        y_ol = np.array([mdl.h(v) if np.all(np.isfinite(v)) else np.full(mdl.m, np.nan) for v in ol])
        y_fc = np.full_like(Y, np.nan)
        for k in range(1, T):
            if np.all(np.isfinite(est[k - 1])):
                y_fc[k] = mdl.h(mdl.step(est[k - 1]))
    msk = np.isfinite(Y[1:]) & np.isfinite(y_ol[1:]) & np.isfinite(y_fc[1:])
    res: dict[str, Any] = {"open_loop_mean": ol, "n_compared_values": int(msk.sum()),
                           "definition": "open loop = model from x0 with no updates; filter forecast = h(f(analysis at "
                                         "k-1)); both compared with y_k for k >= 1 at observed entries"}
    if msk.any():
        rms = lambda a: float(np.sqrt(np.mean((a[1:][msk] - Y[1:][msk]) ** 2)))  # noqa: E731
        res["open_loop_observation_rmse"] = rms(y_ol)
        res["filter_forecast_observation_rmse"] = rms(y_fc)
        res["observation_skill_vs_open_loop"] = (1 - res["filter_forecast_observation_rmse"]
                                                 / res["open_loop_observation_rmse"]
                                                 if res["open_loop_observation_rmse"] > 0 else None)
        better = res["filter_forecast_observation_rmse"] <= res["open_loop_observation_rmse"]
        out.check("forecast_beats_open_loop", better, {k: res[k] for k in ("open_loop_observation_rmse",
                                                                           "filter_forecast_observation_rmse")},
                  severity="warning")
        if not better:
            out.warnings.append("The one-step forecasts from the analyses fit the observations worse than the model run "
                                "with no assimilation at all (open loop): the assimilation is degrading the state; "
                                "check Q, R, the observation operator and the observation timing.")
    if xt is not None and np.all(np.isfinite(ol)):
        res["open_loop_error"] = _rmse(ol, xt)
        f_err = float(np.sqrt(np.mean((est - xt) ** 2)))
        res["state_skill_vs_open_loop"] = (1 - f_err / res["open_loop_error"]["total_rmse"]
                                           if res["open_loop_error"]["total_rmse"] > 0 else None)
    out.outputs["open_loop"] = res


def _consistency(out: Out, nis, dofs, nees, n):
    """Chi-square consistency tests of time-averaged NIS and NEES (two-sided 95%)."""
    res = {}
    nis = np.asarray([v for v in nis if np.isfinite(v)])
    dofs = np.asarray(dofs)
    if nis.size:
        tot, df = float(nis.sum()), int(dofs.sum())
        lo, hi = stats.chi2.ppf([0.025, 0.975], df)
        res["nis_mean"] = float(nis.mean())
        res["nis_expected"] = float(dofs.mean())
        res["nis_95_interval_for_sum"] = [float(lo), float(hi)]
        res["nis_consistent"] = bool(lo <= tot <= hi)
        out.check("nis_chi2_consistent", res["nis_consistent"], {"sum": tot, "interval": [lo, hi]}, severity="warning")
        if not res["nis_consistent"]:
            out.warnings.append("innovations are inconsistent with the predicted covariance (NIS test): "
                                + ("R or Q too small / model error" if tot > hi else "R or Q too large"))
    if nees is not None and len(nees):
        nees = np.asarray(nees)
        T = len(nees)
        # estimation errors are autocorrelated in time (unlike innovations): use an effective sample size
        c = nees - nees.mean()
        var = float(c @ c) / T
        tau = 1.0
        if var > 0:
            for lag in range(1, min(T // 4, 200)):
                rho = float(c[:-lag] @ c[lag:]) / (T * var)
                if rho < 0.05:
                    break
                tau += 2 * rho
        t_eff = max(T / tau, 1.0)
        lo, hi = stats.chi2.ppf([0.025, 0.975], n * t_eff) / t_eff
        res["nees_mean"] = float(nees.mean())
        res["nees_expected"] = n
        res["nees_95_interval_for_mean"] = [float(lo), float(hi)]
        res["nees_effective_samples"] = float(t_eff)
        res["nees_consistent"] = bool(lo <= nees.mean() <= hi)
        out.check("nees_chi2_consistent", res["nees_consistent"], {"mean": float(nees.mean()), "interval": [lo, hi]},
                  severity="warning")
    return res


def _rmse(est, xt):
    if xt is None:
        return None
    return {"state_rmse": np.sqrt(np.mean((est - xt) ** 2, axis=0)), "total_rmse": float(np.sqrt(np.mean((est - xt) ** 2)))}


def _plots(out, mdl, X, sd, Y, xt, title, smoothed=None):
    T = len(X)
    k = np.arange(T)
    for i, name in enumerate(mdl.names[:4]):
        kk, mu, s = downsample(k, X[:, i], sd[:, i], max_points=1500)
        obs = None
        if mdl.linear_h:
            rows = [j for j in range(mdl.m) if np.count_nonzero(mdl.H[j]) == 1 and mdl.H[j, i] != 0]
            if rows:
                j = rows[0]
                msk = np.isfinite(Y[:, j])
                obs = (k[msk][:1500], (Y[msk, j] / mdl.H[j, i])[:1500])
        out.visualizations.append(viz.band(f"{title}: {name}", kk, mu, mu - 1.96 * s, mu + 1.96 * s, name="estimate",
                                           observed=obs))
        extra = {}
        if xt is not None:
            extra["true"] = xt[:, i]
        if smoothed is not None:
            extra["smoothed"] = smoothed[:, i]
        if extra:
            kk2, *vals = downsample(k, *extra.values(), max_points=1500)
            out.visualizations.append(viz.line(f"{name}: reference", kk2, dict(zip(extra, vals, strict=True)), xlabel="step"))


def _subset(y, R):
    msk = np.isfinite(y)
    return msk, y[msk], R[np.ix_(msk, msk)]


# =========================================================================== other inputs


class KFInputs(SSMInputs):
    smooth: bool = Field(True, description="also run the Rauch-Tung-Striebel smoother")
    cross_check_filterpy: bool = Field(True, description="compare with filterpy.kalman.KalmanFilter when available")


class UKFInputs(SSMInputs):
    alpha: float = Field(1.0, gt=0, le=1)
    beta: float = Field(2.0, ge=0)
    kappa: float = Field(0.0, ge=0)


class EnKFInputs(SSMInputs):
    n_ensemble: int = Field(100, ge=5, le=20_000)
    inflation: float = Field(1.0, ge=1.0, le=3.0, description="multiplicative inflation of forecast anomalies")


class PFInputs(SSMInputs):
    n_particles: int = Field(1000, ge=10, le=200_000)
    resample_threshold: float = Field(0.5, gt=0, le=1, description="resample when ESS < threshold * N")
    observation_noise: Literal["gaussian"] = "gaussian"


class FusionMeasurement(Inputs):
    value: list[Obs]
    covariance: Cov
    observation_matrix: list[list[float]] | None = Field(None, description="H mapping the state to this sensor (default I)")
    name: str | None = None


class FusionInputs(Inputs):
    measurements: list[FusionMeasurement] = Field(..., min_length=1, max_length=1000)
    prior_mean: list[float] | None = None
    prior_cov: Cov | None = None
    method: Literal["information_filter", "covariance_intersection"] = "information_filter"
    outlier_alpha: float = Field(0.01, gt=0, lt=0.5, description="significance level for the per-sensor consistency test")


class ThreeDVarInputs(Inputs):
    state_vars: list[str] = Field(..., min_length=1, max_length=2000)
    background: list[float]
    B: Cov
    observations: list[Obs | None]
    R: Cov
    observation_matrix: list[list[float]] | None = None
    observation: dict[str, str] | None = None
    parameters: dict[str, float] = Field(default_factory=dict)
    x_true: list[float] | None = None


class FourDVarInputs(SSMInputs):
    max_iter: int = Field(500, ge=1, le=100_000)
    gtol: float = Field(1e-8, gt=0)


class ODEAssimInputs(Inputs):
    equations: dict[str, str] = Field(..., description="state -> safe expression for d(state)/dt")
    state_vars: list[str] = Field(..., min_length=1, max_length=20)
    parameters: dict[str, float] = Field(default_factory=dict, description="parameter values (prior means if estimated)")
    estimate_parameters: dict[str, float] = Field(default_factory=dict,
                                                  description="parameter -> prior std; estimated jointly by state augmentation")
    parameter_drift_std: float = Field(0.0, ge=0, description="random-walk std per unit time for estimated parameters")
    x0: list[float]
    x0_std: float | list[float]
    t0: float = 0.0
    t_obs: list[float] = Field(..., min_length=1, max_length=20_000)
    observations: dict[str, list[Obs | None]] = Field(..., description="state name -> values at t_obs")
    obs_std: float | dict[str, float] = Field(..., description="measurement noise std (scalar or per observed state)")
    process_noise_std: float | list[float] = Field(0.0, description="additive state noise std per unit time")
    n_ensemble: int = Field(100, ge=5, le=5000)
    inflation: float = Field(1.0, ge=1.0, le=3.0)
    x_true: dict[str, list[float]] | None = None
    time_var: str = "t"


# =========================================================================== engine


class DataAssimilationEngine(Engine):
    id = "data_assimilation"
    number = 37
    name = "Data Assimilation Engine"
    description = ("Sequential and variational state estimation: Kalman filter + RTS smoother, EKF (symbolic "
                   "Jacobians), UKF, stochastic EnKF with inflation, bootstrap particle filter, multi-sensor fusion, "
                   "EnKF assimilation into ODE models with joint parameter estimation, 3D-Var and strong-constraint "
                   "4D-Var with adjoint gradients. Reports innovations, NIS/NEES consistency and log-likelihood.")
    subsystem = "modeling-and-inference"
    domains = ["navigation-tracking", "geoscience", "epidemiology", "robotics", "engineering", "ecology"]
    primary_packages = ["numpy", "scipy", "sympy", "filterpy"]
    optional_packages = ["pykalman", "dapper"]
    data_modalities = ["time-series", "sensor-streams", "state-space-models"]
    assumptions = GAUSS
    limitations = ["Dense covariances: state dimension limited to small/medium systems (no localization).",
                   "Model error in 4D-Var is not represented (strong constraint).",
                   "Particle filters degenerate in high dimension; no auxiliary or regularized variants.",
                   "Continuous models are discretized with fixed-step RK4 (Q is the per-step process noise)."]
    planned = ["covariance localization (Gaspari-Cohn)", "ensemble square-root filters (ETKF/LETKF)",
               "weak-constraint 4D-Var", "adaptive Q/R estimation", "pykalman EM parameter learning", "DAPPER adapter",
               "auxiliary / regularized particle filters"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Constant-velocity tracking: KF position RMSE below measurement RMSE with chi-square-consistent NEES; "
                 "EnKF converges to the KF for large ensembles; 3D-Var equals the KF analysis for linear models; "
                 "4D-Var initial state equals the RTS smoother with Q = 0.")

    # ------------------------------------------------------------------ KF
    @algorithm("kalman_filter", inputs=KFInputs, capabilities=["state_estimation", "smoothing", "likelihood"],
               backend="numpy (Joseph-form update) + RTS smoother; optional filterpy cross-check",
               complexity="O(T n^3)", assumptions=GAUSS + ["Linear dynamics and observations"])
    def kalman_filter(self, p: KFInputs, ctx) -> Out:
        """Linear Kalman filter with optional Rauch-Tung-Striebel smoother."""
        mdl, Q, R, x, P, Y, xt = _setup(p)
        if not mdl.linear:
            raise InputValidationError("kalman_filter needs transition_matrix and observation_matrix; use the EKF/UKF")
        F, H, n = mdl.F, mdl.H, mdl.n
        T = len(Y)
        Xf, Pf, Xp, Pp = np.zeros((T, n)), np.zeros((T, n, n)), np.zeros((T, n)), np.zeros((T, n, n))
        innov = np.full(Y.shape, np.nan)
        nis, dofs, nees, ll = [], [], [], 0.0
        for k in range(T):
            if k % 1000 == 0:
                ctx.check_cancelled()
            if k > 0:
                x = F @ x
                P = _sym(F @ P @ F.T + Q)
            Xp[k], Pp[k] = x, P
            msk, y, Rk = _subset(Y[k], R)
            if msk.any():
                Hk = H[msk]
                v = y - Hk @ x
                S = _sym(Hk @ P @ Hk.T + Rk)
                K = np.linalg.solve(S, Hk @ P).T
                x = x + K @ v
                IKH = np.eye(n) - K @ Hk
                P = _sym(IKH @ P @ IKH.T + K @ Rk @ K.T)
                e = float(v @ np.linalg.solve(S, v))
                nis.append(e)
                dofs.append(int(msk.sum()))
                ll += -0.5 * (e + np.linalg.slogdet(2 * np.pi * S)[1])
                innov[k, msk] = v
            Xf[k], Pf[k] = x, P
            if xt is not None:
                d = xt[k] - x
                nees.append(float(d @ np.linalg.lstsq(P, d, rcond=None)[0]))
        outputs: dict[str, Any] = {
            "filtered_mean": Xf, "filtered_std": np.sqrt(np.einsum("kii->ki", Pf)), "final_covariance": Pf[-1],
            "innovations": innov, "nis": nis, "log_likelihood": float(ll), "state_names": mdl.names,
        }
        Xs = None
        if p.smooth:
            Xs, Ps = Xf.copy(), Pf.copy()
            for k in range(T - 2, -1, -1):
                G = np.linalg.solve(Pp[k + 1].T, (Pf[k] @ F.T).T).T
                Xs[k] = Xf[k] + G @ (Xs[k + 1] - Xp[k + 1])
                Ps[k] = _sym(Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T)
            outputs["smoothed_mean"] = Xs
            outputs["smoothed_std"] = np.sqrt(np.clip(np.einsum("kii->ki", Ps), 0, None))
        out = Out(outputs)
        _observation_coverage(out, Y)
        _open_loop(out, mdl, p.x0, Y, xt, Xf)
        outputs["consistency"] = _consistency(out, nis, dofs, nees if xt is not None else None, n)
        if xt is not None:
            outputs["filter_error"] = _rmse(Xf, xt)
            if Xs is not None:
                outputs["smoother_error"] = _rmse(Xs, xt)
            outputs["nees"] = nees
            # compare with raw measurement error for directly observed components
            direct = {}
            for j in range(mdl.m):
                nz = np.nonzero(H[j])[0]
                if len(nz) == 1:
                    i = nz[0]
                    msk = np.isfinite(Y[:, j])
                    direct[mdl.names[i]] = {
                        "measurement_rmse": float(np.sqrt(np.mean((Y[msk, j] / H[j, i] - xt[msk, i]) ** 2))),
                        "filter_rmse": float(np.sqrt(np.mean((Xf[msk, i] - xt[msk, i]) ** 2)))}
            outputs["filter_vs_measurement"] = direct
        if p.cross_check_filterpy and not np.isnan(Y).any():
            try:
                from filterpy.kalman import KalmanFilter

                kf = KalmanFilter(dim_x=n, dim_z=mdl.m)
                kf.x, kf.P, kf.F, kf.H, kf.Q, kf.R = np.asarray(p.x0, float).copy(), _cov(p.P0, n, "P0", True), F, H, Q, R
                fx = []
                for k in range(T):
                    if k > 0:
                        kf.predict()
                    kf.update(Y[k])
                    fx.append(kf.x.copy())
                diff = float(np.max(np.abs(np.array(fx) - Xf)))
                outputs["filterpy_max_abs_difference"] = diff
                out.check("matches_filterpy", diff < 1e-6 * max(1.0, float(np.abs(Xf).max())), diff)
            except ImportError:
                outputs["filterpy_max_abs_difference"] = None
        out.check("covariances_positive", bool(np.all(np.einsum("kii->ki", Pf) >= -1e-12)), None)
        out.uncertainty.append(UncertaintyEstimate(
            quantity="final_state", estimate=Xf[-1].tolist(), std=np.sqrt(np.diag(Pf[-1])).tolist(),
            kind="standard_error", source="mixed", method="Kalman posterior covariance",
            interpretation="Posterior std of the final state; exact only if the model and Q/R are correct"))
        _plots(out, mdl, Xf, outputs["filtered_std"], Y, xt, "Kalman filter", Xs)
        return out

    # ------------------------------------------------------------------ EKF
    @algorithm("extended_kalman_filter", inputs=SSMInputs, capabilities=["state_estimation", "nonlinear_filtering"],
               backend="numpy + sympy symbolic Jacobians (tangent-linear RK4 for continuous models)",
               complexity="O(T n^3)", assumptions=GAUSS + ["Nonlinearities are mild over the scale of the uncertainty "
                                                           "(first-order linearization)"])
    def extended_kalman_filter(self, p: SSMInputs, ctx) -> Out:
        """Extended Kalman filter: propagate mean through f, covariance through its Jacobian."""
        mdl, Q, R, x, P, Y, xt = _setup(p)
        n, T = mdl.n, len(Y)
        Xf, Sd = np.zeros((T, n)), np.zeros((T, n))
        innov = np.full(Y.shape, np.nan)
        nis, dofs, nees, ll = [], [], [], 0.0
        for k in range(T):
            if k % 500 == 0:
                ctx.check_cancelled()
            if k > 0:
                M = mdl.step_jac(x)
                x = mdl.step(x)
                P = _sym(M @ P @ M.T + Q)
            msk, y, Rk = _subset(Y[k], R)
            if msk.any():
                Hk = mdl.h_jac(x)[msk]
                v = y - mdl.h(x)[msk]
                S = _sym(Hk @ P @ Hk.T + Rk)
                K = np.linalg.solve(S, Hk @ P).T
                x = x + K @ v
                IKH = np.eye(n) - K @ Hk
                P = _sym(IKH @ P @ IKH.T + K @ Rk @ K.T)
                e = float(v @ np.linalg.solve(S, v))
                nis.append(e)
                dofs.append(int(msk.sum()))
                ll += -0.5 * (e + np.linalg.slogdet(2 * np.pi * S)[1])
                innov[k, msk] = v
            if not np.all(np.isfinite(x)):
                raise InputValidationError(f"EKF diverged at step {k} (non-finite state)")
            Xf[k], Sd[k] = x, np.sqrt(np.clip(np.diag(P), 0, None))
            if xt is not None:
                d = xt[k] - x
                nees.append(float(d @ np.linalg.lstsq(P, d, rcond=None)[0]))
        outputs = {"filtered_mean": Xf, "filtered_std": Sd, "innovations": innov, "nis": nis,
                   "log_likelihood": float(ll), "state_names": mdl.names, "final_covariance": P,
                   "linearization_note": "Gaussian approximation via first-order Taylor expansion; can be biased or "
                                         "diverge for strong nonlinearity"}
        out = Out(outputs)
        _observation_coverage(out, Y)
        _open_loop(out, mdl, p.x0, Y, xt, Xf)
        outputs["consistency"] = _consistency(out, nis, dofs, nees if xt is not None else None, n)
        if xt is not None:
            outputs["filter_error"] = _rmse(Xf, xt)
            outputs["nees"] = nees
        out.uncertainty.append(UncertaintyEstimate(quantity="final_state", estimate=Xf[-1].tolist(), std=Sd[-1].tolist(),
                                                   kind="standard_error", source="mixed", method="EKF covariance",
                                                   interpretation="Linearized posterior std; may be over-confident"))
        _plots(out, mdl, Xf, Sd, Y, xt, "EKF")
        return out

    # ------------------------------------------------------------------ UKF
    @algorithm("unscented_kalman_filter", inputs=UKFInputs, capabilities=["state_estimation", "nonlinear_filtering"],
               backend="numpy (scaled unscented transform, Van der Merwe sigma points)", complexity="O(T n^3)",
               assumptions=GAUSS + ["Posterior well approximated by a Gaussian"])
    def unscented_kalman_filter(self, p: UKFInputs, ctx) -> Out:
        """Unscented Kalman filter with 2n+1 scaled sigma points (no Jacobians)."""
        mdl, Q, R, x, P, Y, xt = _setup(p)
        n, T = mdl.n, len(Y)
        lam = p.alpha ** 2 * (n + p.kappa) - n
        Wm = np.full(2 * n + 1, 1 / (2 * (n + lam)))
        Wc = Wm.copy()
        Wm[0] = lam / (n + lam)
        Wc[0] = lam / (n + lam) + (1 - p.alpha ** 2 + p.beta)

        def sigma(x, P):
            try:
                Lc = np.linalg.cholesky((n + lam) * _sym(P) + 1e-12 * np.eye(n))
            except np.linalg.LinAlgError:
                w, V = np.linalg.eigh(_sym(P))
                Lc = V @ np.diag(np.sqrt(np.clip(w, 0, None) * (n + lam)))
            return np.column_stack([x, x[:, None] + Lc, x[:, None] - Lc])

        Xf, Sd = np.zeros((T, n)), np.zeros((T, n))
        innov = np.full(Y.shape, np.nan)
        nis, dofs, nees, ll = [], [], [], 0.0
        for k in range(T):
            if k % 500 == 0:
                ctx.check_cancelled()
            if k > 0:
                Xs = mdl.step(sigma(x, P))
                x = Xs @ Wm
                D = Xs - x[:, None]
                P = _sym((D * Wc) @ D.T + Q)
            msk, y, Rk = _subset(Y[k], R)
            if msk.any():
                Xs = sigma(x, P)
                Zs = mdl.h(Xs)[msk]
                z = Zs @ Wm
                Dz, Dx = Zs - z[:, None], Xs - x[:, None]
                S = _sym((Dz * Wc) @ Dz.T + Rk)
                Pxz = (Dx * Wc) @ Dz.T
                K = np.linalg.solve(S, Pxz.T).T
                v = y - z
                x = x + K @ v
                P = _sym(P - K @ S @ K.T)
                e = float(v @ np.linalg.solve(S, v))
                nis.append(e)
                dofs.append(int(msk.sum()))
                ll += -0.5 * (e + np.linalg.slogdet(2 * np.pi * S)[1])
                innov[k, msk] = v
            if not np.all(np.isfinite(x)):
                raise InputValidationError(f"UKF diverged at step {k}")
            Xf[k], Sd[k] = x, np.sqrt(np.clip(np.diag(P), 0, None))
            if xt is not None:
                d = xt[k] - x
                nees.append(float(d @ np.linalg.lstsq(P, d, rcond=None)[0]))
        outputs = {"filtered_mean": Xf, "filtered_std": Sd, "innovations": innov, "nis": nis,
                   "log_likelihood": float(ll), "state_names": mdl.names, "final_covariance": P,
                   "sigma_point_parameters": {"alpha": p.alpha, "beta": p.beta, "kappa": p.kappa, "lambda": lam}}
        out = Out(outputs)
        _observation_coverage(out, Y)
        _open_loop(out, mdl, p.x0, Y, xt, Xf)
        outputs["consistency"] = _consistency(out, nis, dofs, nees if xt is not None else None, n)
        if xt is not None:
            outputs["filter_error"] = _rmse(Xf, xt)
            outputs["nees"] = nees
        out.check("weights_sum_to_one", abs(Wm.sum() - 1) < 1e-10, float(Wm.sum()))
        out.uncertainty.append(UncertaintyEstimate(quantity="final_state", estimate=Xf[-1].tolist(), std=Sd[-1].tolist(),
                                                   kind="standard_error", source="mixed", method="UKF covariance"))
        _plots(out, mdl, Xf, Sd, Y, xt, "UKF")
        return out

    # ------------------------------------------------------------------ EnKF
    @algorithm("ensemble_kalman_filter", inputs=EnKFInputs, capabilities=["state_estimation", "ensemble_methods"],
               backend="numpy stochastic EnKF (perturbed observations, multiplicative inflation)",
               complexity="O(T N n m + T m^3)", deterministic=False,
               assumptions=GAUSS + ["Ensemble large enough to represent the covariance (no localization applied)"])
    def ensemble_kalman_filter(self, p: EnKFInputs, ctx) -> Out:
        """Stochastic ensemble Kalman filter with perturbed observations and multiplicative inflation."""
        mdl, Q, R, x0, P0, Y, xt = _setup(p)
        rng = ctx.rng()
        n, T, N = mdl.n, len(Y), p.n_ensemble
        E = rng.multivariate_normal(x0, P0, size=N, method="eigh").T  # n x N
        Xf, Sd = np.zeros((T, n)), np.zeros((T, n))
        innov = np.full(Y.shape, np.nan)
        nis, dofs, nees, ll = [], [], [], 0.0
        zero_q = not np.any(Q)
        for k in range(T):
            if k % 200 == 0:
                ctx.check_cancelled()
                ctx.progress(k / T, f"step {k}/{T}")
            if k > 0:
                E = mdl.step(E)
                if not zero_q:
                    E = E + rng.multivariate_normal(np.zeros(n), Q, size=N, method="eigh").T
            if p.inflation != 1.0:
                mu = E.mean(axis=1, keepdims=True)
                E = mu + p.inflation * (E - mu)
            msk, y, Rk = _subset(Y[k], R)
            if msk.any():
                Z = mdl.h(E)[msk]
                xm, zm = E.mean(axis=1, keepdims=True), Z.mean(axis=1, keepdims=True)
                A, B = E - xm, Z - zm
                Pxz = A @ B.T / (N - 1)
                S = _sym(B @ B.T / (N - 1) + Rk)
                K = np.linalg.solve(S, Pxz.T).T
                eps = rng.multivariate_normal(np.zeros(len(y)), Rk, size=N, method="eigh").T
                E = E + K @ (y[:, None] + eps - Z)
                v = y - zm[:, 0]
                e = float(v @ np.linalg.solve(S, v))
                nis.append(e)
                dofs.append(int(msk.sum()))
                ll += -0.5 * (e + np.linalg.slogdet(2 * np.pi * S)[1])
                innov[k, msk] = v
            if not np.all(np.isfinite(E)):
                raise InputValidationError(f"EnKF diverged at step {k}")
            Xf[k] = E.mean(axis=1)
            Sd[k] = E.std(axis=1, ddof=1)
            if xt is not None:
                Pk = np.cov(E) if n > 1 else np.atleast_2d(np.var(E, ddof=1))
                d = xt[k] - Xf[k]
                nees.append(float(d @ np.linalg.lstsq(np.atleast_2d(Pk), d, rcond=None)[0]))
        outputs = {"filtered_mean": Xf, "ensemble_spread": Sd, "innovations": innov, "nis": nis,
                   "log_likelihood_gaussian_approx": float(ll), "state_names": mdl.names, "final_ensemble": E.T,
                   "n_ensemble": N, "inflation": p.inflation}
        out = Out(outputs)
        _observation_coverage(out, Y)
        _open_loop(out, mdl, p.x0, Y, xt, Xf)
        if N < 10 * n:
            out.warnings.append(f"ensemble size {N} < 10 x state dimension: sampling error and spurious correlations "
                                "likely (consider inflation/localization)")
        outputs["consistency"] = _consistency(out, nis, dofs, nees if xt is not None else None, n)
        if xt is not None:
            err = _rmse(Xf, xt)
            outputs["filter_error"] = err
            outputs["nees"] = nees
            outputs["spread_error_ratio"] = float(np.sqrt(np.mean(Sd ** 2)) / max(err["total_rmse"], 1e-300))
        out.uncertainty.append(UncertaintyEstimate(quantity="final_state", estimate=Xf[-1].tolist(), std=Sd[-1].tolist(),
                                                   kind="ensemble_spread", source="mixed", method="EnKF ensemble std",
                                                   interpretation="Ensemble spread (sampling error ~ 1/sqrt(N))"))
        _plots(out, mdl, Xf, Sd, Y, xt, "EnKF")
        return out

    # ------------------------------------------------------------------ particle filter
    @algorithm("particle_filter", inputs=PFInputs,
               capabilities=["state_estimation", "nonlinear_filtering", "non_gaussian_posteriors", "likelihood"],
               backend="numpy bootstrap SIR (systematic resampling)", complexity="O(T N n)", deterministic=False,
               assumptions=["Gaussian additive process and measurement noise", "Enough particles to avoid weight "
                            "degeneracy (monitored with ESS)"])
    def particle_filter(self, p: PFInputs, ctx) -> Out:
        """Bootstrap particle filter (sequential importance resampling) with ESS-triggered systematic resampling."""
        mdl, Q, R, x0, P0, Y, xt = _setup(p)
        rng = ctx.rng()
        n, T, N = mdl.n, len(Y), p.n_particles
        X = rng.multivariate_normal(x0, P0, size=N, method="eigh").T
        logw = np.full(N, -math.log(N))
        Xm, Sd, q05, q95 = (np.zeros((T, n)) for _ in range(4))
        ess_hist, resampled, ll = [], [], 0.0
        if not np.any(Q):
            ctx_w = "Q = 0: particles are never rejuvenated and will collapse; add process noise"
        else:
            ctx_w = None
        for k in range(T):
            if k % 200 == 0:
                ctx.check_cancelled()
                ctx.progress(k / T, f"step {k}/{T}")
            if k > 0:
                X = mdl.step(X)
                if np.any(Q):
                    X = X + rng.multivariate_normal(np.zeros(n), Q, size=N, method="eigh").T
            msk, y, Rk = _subset(Y[k], R)
            if msk.any():
                Z = mdl.h(X)[msk]
                D = y[:, None] - Z
                Ri = np.linalg.inv(Rk)
                lnorm = -0.5 * (np.linalg.slogdet(2 * np.pi * Rk)[1])
                lik = -0.5 * np.einsum("in,ij,jn->n", D, Ri, D) + lnorm
                lw = logw + np.where(np.isfinite(lik), lik, -np.inf)
                mx = lw.max()
                if not np.isfinite(mx):
                    raise InputValidationError(f"all particle weights vanished at step {k}; increase N, Q or R")
                s = np.exp(lw - mx).sum()
                ll += float(mx + math.log(s))  # log p(y_k | y_1:k-1) since logw are normalized
                logw = lw - (mx + math.log(s))
            w = np.exp(logw)
            ess = float(1.0 / np.sum(w ** 2))
            ess_hist.append(ess)
            Xm[k] = X @ w
            Sd[k] = np.sqrt(np.clip(((X - Xm[k][:, None]) ** 2) @ w, 0, None))
            order = np.argsort(X, axis=1)
            cw = np.cumsum(w[order], axis=1)
            for i in range(n):
                q05[k, i] = X[i, order[i, np.searchsorted(cw[i], 0.05)]] if cw[i, -1] > 0 else np.nan
                q95[k, i] = X[i, order[i, min(np.searchsorted(cw[i], 0.95), N - 1)]]
            if ess < p.resample_threshold * N:
                u = (rng.random() + np.arange(N)) / N
                idx = np.minimum(np.searchsorted(np.cumsum(w), u), N - 1)
                X = X[:, idx]
                logw = np.full(N, -math.log(N))
                resampled.append(k)
        outputs = {"filtered_mean": Xm, "filtered_std": Sd, "quantile_05": q05, "quantile_95": q95,
                   "effective_sample_size": ess_hist, "resampling_steps": resampled, "n_resamples": len(resampled),
                   "log_likelihood": float(ll), "state_names": mdl.names, "n_particles": N,
                   "min_ess_fraction": float(min(ess_hist) / N)}
        out = Out(outputs)
        _observation_coverage(out, Y)
        _open_loop(out, mdl, p.x0, Y, xt, Xm)
        if ctx_w:
            out.warnings.append(ctx_w)
        if min(ess_hist) < 0.01 * N:
            out.warnings.append("severe weight degeneracy (ESS < 1% of particles) at some step; estimates unreliable")
        out.check("ess_not_degenerate", min(ess_hist) >= 0.01 * N, min(ess_hist), severity="warning")
        if xt is not None:
            outputs["filter_error"] = _rmse(Xm, xt)
            cover = np.mean((xt >= q05) & (xt <= q95))
            outputs["coverage_90"] = float(cover)
        out.uncertainty.append(UncertaintyEstimate(
            quantity="final_state", estimate=Xm[-1].tolist(), lower=q05[-1].tolist(), upper=q95[-1].tolist(), level=0.9,
            kind="credible_interval", source="mixed", method="weighted particle quantiles",
            interpretation="Approximate filtering-posterior 90% interval (Monte Carlo error ~ 1/sqrt(ESS))"))
        _plots(out, mdl, Xm, Sd, Y, xt, "Particle filter")
        kk, ee = downsample(np.arange(T), np.asarray(ess_hist), max_points=1500)
        out.visualizations.append(viz.line("Effective sample size", kk, {"ESS": ee}, xlabel="step", ylabel="ESS"))
        return out

    # ------------------------------------------------------------------ sensor fusion
    @algorithm("sensor_fusion", inputs=FusionInputs, capabilities=["sensor_fusion", "outlier_detection"],
               backend="numpy information filter / covariance intersection", complexity="O(S n^3)",
               assumptions=["Sensor errors are unbiased Gaussian with the given covariances",
                            "Independent sensors (information filter) or unknown cross-correlation (covariance intersection)"])
    def sensor_fusion(self, p: FusionInputs, ctx) -> Out:
        """Fuse several (possibly partial) measurements of a static state; flag inconsistent sensors."""
        meas = []
        n = None
        for i, mm in enumerate(p.measurements):
            z = as_array(mm.value, f"measurements[{i}].value", 1)
            H = as_array(mm.observation_matrix, f"measurements[{i}].observation_matrix", 2) if mm.observation_matrix else np.eye(len(z))
            if H.shape[0] != len(z):
                raise InputValidationError(f"measurement {i}: H rows must equal value length")
            n = H.shape[1] if n is None else n
            if H.shape[1] != n:
                raise InputValidationError("all observation matrices must have the same number of columns")
            Rm = _cov(mm.covariance, len(z), f"measurements[{i}].covariance")
            meas.append((mm.name or f"sensor_{i}", z, H, Rm))
        info = np.zeros((n, n))
        ivec = np.zeros(n)
        if p.prior_mean is not None:
            if p.prior_cov is None:
                raise InputValidationError("prior_cov required with prior_mean")
            m0 = as_array(p.prior_mean, "prior_mean", 1)
            P0 = _cov(p.prior_cov, n, "prior_cov")
            meas_prior = [("prior", m0, np.eye(n), P0)]
        else:
            meas_prior = []
        allm = meas_prior + meas
        if p.method == "information_filter":
            for _, z, H, Rm in allm:
                Ri = np.linalg.inv(Rm)
                info += H.T @ Ri @ H
                ivec += H.T @ Ri @ z
            if np.linalg.matrix_rank(info) < n:
                raise InputValidationError("the sensors do not observe every state component (information matrix singular)")
            P = np.linalg.inv(info)
            x = P @ ivec
            omegas = None
        else:
            # covariance intersection: minimize trace over convex weights (full-state sensors only)
            for name, _, H, _ in allm:
                if H.shape[0] != n or np.linalg.matrix_rank(H) < n:
                    raise InputValidationError(f"covariance intersection needs full-state measurements ({name})")
            infos = [H.T @ np.linalg.inv(Rm) @ H for _, _, H, Rm in allm]
            vecs = [H.T @ np.linalg.inv(Rm) @ z for _, z, H, Rm in allm]
            k = len(allm)

            def tr(wr):
                w = np.exp(wr) / np.exp(wr).sum()
                return float(np.trace(np.linalg.inv(sum(wi * Im for wi, Im in zip(w, infos, strict=True)))))

            r = optimize.minimize(tr, np.zeros(k), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12})
            omegas = np.exp(r.x) / np.exp(r.x).sum()
            info = sum(wi * Im for wi, Im in zip(omegas, infos, strict=True))
            P = np.linalg.inv(info)
            x = P @ sum(wi * v for wi, v in zip(omegas, vecs, strict=True))
        rows = []
        chi_tot, df_tot = 0.0, 0
        flagged = []
        for name, z, H, Rm in allm:
            r = z - H @ x
            Sres = Rm - H @ P @ H.T if p.method == "information_filter" else Rm + H @ P @ H.T
            w, V = np.linalg.eigh(_sym(Sres))
            keep = w > 1e-10 * max(w.max(), 1e-300)
            c2 = float(np.sum((V[:, keep].T @ r) ** 2 / w[keep])) if keep.any() else 0.0
            df = int(keep.sum())
            pval = float(stats.chi2.sf(c2, df)) if df else 1.0
            chi_tot += c2
            df_tot += df
            rows.append([name, float(np.linalg.norm(r)), c2, df, pval])
            if pval < p.outlier_alpha:
                flagged.append(name)
        sd = np.sqrt(np.diag(P))
        outputs = {"fused_mean": x, "fused_covariance": P, "fused_std": sd, "method": p.method,
                   "ci_weights": omegas, "sensor_diagnostics": [dict(zip(["sensor", "residual_norm", "chi2", "dof", "p_value"], r, strict=True)) for r in rows],
                   "inconsistent_sensors": flagged,
                   "global_chi2": chi_tot, "global_p_value": float(stats.chi2.sf(chi_tot, max(df_tot - n, 1))) if p.method == "information_filter" else None}
        best_single = min(float(np.trace(np.linalg.pinv(H.T @ np.linalg.inv(Rm) @ H))) for _, _, H, Rm in allm
                          if np.linalg.matrix_rank(H) == n) if any(np.linalg.matrix_rank(H) == n for _, _, H, _ in allm) else None
        outputs["trace_reduction_vs_best_single_sensor"] = (1 - float(np.trace(P)) / best_single) if best_single else None
        out = Out(outputs)
        if flagged:
            out.warnings.append(f"sensors inconsistent with the fused estimate at alpha={p.outlier_alpha}: {flagged} "
                                "(bias, wrong covariance, or outlier)")
        out.check("all_sensors_consistent", not flagged, flagged, severity="warning")
        out.uncertainty.append(UncertaintyEstimate(quantity="fused_state", estimate=x.tolist(), std=sd.tolist(),
                                                   lower=(x - 1.96 * sd).tolist(), upper=(x + 1.96 * sd).tolist(), level=0.95,
                                                   kind="confidence_interval", source="measurement",
                                                   method=p.method, interpretation=(
                                                       "Valid if sensor errors are independent" if p.method == "information_filter"
                                                       else "Conservative bound for unknown sensor cross-correlations")))
        out.visualizations.append(viz.table("Sensor consistency", ["sensor", "|residual|", "chi2", "dof", "p"], rows))
        return out

    # ------------------------------------------------------------------ 3D-Var
    @algorithm("variational_3dvar", inputs=ThreeDVarInputs, capabilities=["variational_assimilation", "state_estimation"],
               backend="scipy L-BFGS-B with analytic gradient (sympy Jacobian for nonlinear h)",
               complexity="O(iterations * (n^2 + m n))",
               assumptions=["Gaussian background error N(0, B) and observation error N(0, R)",
                            "Single analysis time (no model dynamics)"])
    def variational_3dvar(self, p: ThreeDVarInputs, ctx) -> Out:
        """Minimize J(x) = 1/2 (x-xb)^T B^-1 (x-xb) + 1/2 (y-h(x))^T R^-1 (y-h(x))."""
        n = len(p.state_vars)
        xb = as_array(p.background, "background", 1)
        if len(xb) != n:
            raise InputValidationError("background length must equal number of state variables")
        B = _cov(p.B, n, "B")
        y_all = np.array([np.nan if v is None else float(v) for v in p.observations])
        m_all = len(y_all)
        R_all = _cov(p.R, m_all, "R")
        msk = np.isfinite(y_all)
        y, R = y_all[msk], R_all[np.ix_(msk, msk)]
        if (p.observation_matrix is None) == (p.observation is None):
            raise InputValidationError("give exactly one of observation_matrix or observation")
        if p.observation_matrix is not None:
            Hm = as_array(p.observation_matrix, "observation_matrix", 2)
            if Hm.shape != (m_all, n):
                raise InputValidationError(f"observation_matrix must be {m_all} x {n}")
            Hm = Hm[msk]

            def h(x):
                return Hm @ x

            def hj(x):
                return Hm
            linear = True
        else:
            if len(p.observation) != m_all:
                raise InputValidationError("one observation expression per observation value required")
            allowed = list(p.state_vars) + list(p.parameters)
            pv = list(p.parameters.values())
            syms = [sp.Symbol(s, real=True) for s in p.state_vars]
            exprs = [parse_expression(e, allowed_symbols=allowed) for e in p.observation.values()]
            exprs = [e for e, k in zip(exprs, msk, strict=True) if k]
            fs = [compile_numeric(e, allowed) for e in exprs]
            Jm = sp.Matrix(exprs).jacobian(syms)
            js = [[compile_numeric(Jm[i, j], allowed) for j in range(n)] for i in range(len(exprs))]

            def h(x):
                return np.array([float(f(*x, *pv)) for f in fs])

            def hj(x):
                return np.array([[float(f(*x, *pv)) for f in row] for row in js])
            linear = False
        Bi = np.linalg.inv(B)
        Ri = np.linalg.inv(R)

        def J(x):
            dx = x - xb
            r = y - h(x)
            jb, jo = 0.5 * dx @ Bi @ dx, 0.5 * r @ Ri @ r
            g = Bi @ dx - hj(x).T @ Ri @ r
            return float(jb + jo), g

        res = optimize.minimize(J, xb, jac=True, method="L-BFGS-B", options={"maxiter": 10_000, "gtol": 1e-10})
        xa = res.x
        if n <= 2000:  # Gauss-Newton polishing (exact in one step for linear h)
            Jc, g = J(xa)
            for _ in range(20):
                Hx = hj(xa)
                step = np.linalg.solve(Bi + Hx.T @ Ri @ Hx, g)
                Jn, gn = J(xa - step)
                if Jn > Jc + 1e-12 * abs(Jc):
                    break
                xa, Jc, g = xa - step, Jn, gn
                if np.linalg.norm(step) < 1e-12 * max(1.0, np.linalg.norm(xa)):
                    break
        Ha = hj(xa)
        A = np.linalg.inv(Bi + Ha.T @ Ri @ Ha)
        d = y - h(xb)
        r = y - h(xa)
        jb = float(0.5 * (xa - xb) @ Bi @ (xa - xb))
        jo = float(0.5 * r @ Ri @ r)
        outputs = {"analysis": xa, "analysis_covariance": A, "analysis_std": np.sqrt(np.diag(A)),
                   "background": xb, "increment": xa - xb, "innovation": d, "residual": r,
                   "cost": {"total": jb + jo, "background": jb, "observation": jo},
                   "expected_2Jmin": int(msk.sum()), "converged": bool(res.success), "iterations": int(res.nit),
                   "state_names": list(p.state_vars)}
        Hb = hj(xb)
        S = Hb @ B @ Hb.T + R
        dchi = float(d @ np.linalg.solve(S, d))
        outputs["innovation_chi2"] = dchi
        out = Out(outputs)
        _observation_coverage(out, y_all[None, :])
        lo, hi = stats.chi2.ppf([0.005, 0.995], max(len(y), 1))
        out.check("innovation_consistent_with_B_R", lo <= dchi <= hi, {"chi2": dchi, "interval": [lo, hi]}, severity="warning")
        out.check("converged", res.success, res.message, severity="warning")
        if linear:
            K = B @ Hm.T @ np.linalg.inv(Hm @ B @ Hm.T + R)
            xk = xb + K @ d
            outputs["kalman_update_difference"] = float(np.max(np.abs(xk - xa)))
            out.check("equals_kalman_analysis", outputs["kalman_update_difference"] < 1e-5 * max(1, np.abs(xk).max()),
                      outputs["kalman_update_difference"])
        if p.x_true is not None:
            xt = as_array(p.x_true, "x_true", 1)
            outputs["analysis_rmse"] = float(np.sqrt(np.mean((xa - xt) ** 2)))
            outputs["background_rmse"] = float(np.sqrt(np.mean((xb - xt) ** 2)))
        out.uncertainty.append(UncertaintyEstimate(quantity="analysis", estimate=xa.tolist(), std=outputs["analysis_std"].tolist(),
                                                   kind="standard_error", source="mixed", method="inverse Gauss-Newton Hessian",
                                                   interpretation="Analysis-error std (exact for linear h)"))
        idx = list(range(n)) if n > 40 else list(p.state_vars)
        out.visualizations.append(viz.line("3D-Var analysis", idx, {"background": xb, "analysis": xa}, xlabel="state",
                                           mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ 4D-Var
    @algorithm("variational_4dvar", deterministic=False, inputs=FourDVarInputs, capabilities=["variational_assimilation", "smoothing",
                                                                          "initial_state_estimation"],
               backend="scipy L-BFGS-B with adjoint (tangent-linear transpose) gradient", complexity="O(iterations * T n^2)",
               assumptions=GAUSS + ["Strong constraint: the model is perfect over the window (Q ignored)",
                                    "Background error N(0, P0) on the initial state x0"])
    def variational_4dvar(self, p: FourDVarInputs, ctx) -> Out:
        """Strong-constraint 4D-Var: estimate the initial state that best fits all observations in the window."""
        mdl, Q, R, xb, B, Y, xt = _setup(p)
        n, T = mdl.n, len(Y)
        if T > 20_000:
            raise InputValidationError("window too long for 4D-Var (max 20000 steps)")
        Bi = np.linalg.inv(B) if np.linalg.matrix_rank(B) == n else None
        if Bi is None:
            raise InputValidationError("P0 (background covariance B) must be positive definite for 4D-Var")
        masks = [np.isfinite(Y[k]) for k in range(T)]
        Ris = [np.linalg.inv(R[np.ix_(mk, mk)]) if mk.any() else None for mk in masks]
        evals = {"n": 0}

        def cost_grad(x0):
            evals["n"] += 1
            if evals["n"] % 20 == 0:
                ctx.check_cancelled()
            xs = [x0]
            for _ in range(T - 1):
                xs.append(mdl.step(xs[-1]))
            Ms = [mdl.step_jac(xs[k]) for k in range(T - 1)]
            dx = x0 - xb
            J = 0.5 * dx @ Bi @ dx
            gs = []
            for k in range(T):
                mk = masks[k]
                if mk.any():
                    r = Y[k, mk] - mdl.h(xs[k])[mk]
                    J += 0.5 * r @ Ris[k] @ r
                    gs.append(-mdl.h_jac(xs[k])[mk].T @ Ris[k] @ r)
                else:
                    gs.append(np.zeros(n))
            if not np.isfinite(J):
                return 1e300, np.zeros(n)
            adj = gs[-1]
            for k in range(T - 2, -1, -1):
                adj = gs[k] + Ms[k].T @ adj
            return float(J), Bi @ dx + adj

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            J0, g0 = cost_grad(xb)
            # adjoint gradient check (finite differences along a random direction)
            rng = ctx.rng()
            dvec = rng.standard_normal(n)
            dvec /= np.linalg.norm(dvec)
            eps = 1e-6 * max(1.0, float(np.linalg.norm(xb)))
            fd = (cost_grad(xb + eps * dvec)[0] - cost_grad(xb - eps * dvec)[0]) / (2 * eps)
            ad = float(g0 @ dvec)
            grad_rel = abs(fd - ad) / max(abs(fd), abs(ad), 1e-12)
            res = optimize.minimize(cost_grad, xb, jac=True, method="L-BFGS-B",
                                    options={"maxiter": p.max_iter, "gtol": p.gtol})
        xa0 = res.x
        traj = [xa0]
        for _ in range(T - 1):
            traj.append(mdl.step(traj[-1]))
        traj = np.array(traj)
        bg = [xb]
        for _ in range(T - 1):
            bg.append(mdl.step(bg[-1]))
        bg = np.array(bg)
        # Gauss-Newton Hessian -> analysis covariance of x0
        Hs = Bi.copy()
        G = np.eye(n)
        for k in range(T):
            mk = masks[k]
            if mk.any():
                Hk = mdl.h_jac(traj[k])[mk] @ G
                Hs += Hk.T @ Ris[k] @ Hk
            if k < T - 1:
                G = mdl.step_jac(traj[k]) @ G
        A0 = np.linalg.inv(Hs)
        outputs = {"analysis_initial_state": xa0, "analysis_initial_std": np.sqrt(np.diag(A0)),
                   "analysis_initial_covariance": A0, "analysis_trajectory": traj, "background_trajectory": bg,
                   "cost_initial": J0, "cost_final": float(res.fun), "iterations": int(res.nit),
                   "converged": bool(res.success), "function_evaluations": evals["n"],
                   "gradient_check_relative_error": grad_rel, "state_names": mdl.names,
                   "n_observations": int(sum(mk.sum() for mk in masks))}
        out = Out(outputs)
        _observation_coverage(out, Y)
        out.check("adjoint_gradient_matches_finite_difference", grad_rel < 1e-4, grad_rel)
        out.check("converged", res.success, str(res.message), severity="warning")
        out.check("cost_decreased", res.fun <= J0 + 1e-12, [J0, float(res.fun)])
        if xt is not None:
            outputs["analysis_error"] = _rmse(traj, xt)
            outputs["background_error"] = _rmse(bg, xt)
        if np.any(Q):
            out.warnings.append("Q is ignored by strong-constraint 4D-Var (perfect-model assumption)")
        out.uncertainty.append(UncertaintyEstimate(quantity="initial_state", estimate=xa0.tolist(),
                                                   std=outputs["analysis_initial_std"].tolist(), kind="standard_error",
                                                   source="mixed", method="inverse Gauss-Newton Hessian",
                                                   interpretation="Local (linearized) analysis-error std of x0"))
        _plots(out, mdl, traj, np.zeros_like(traj), Y, xt, "4D-Var analysis trajectory", None)
        return out

    # ------------------------------------------------------------------ ODE sequential assimilation
    @algorithm("ode_sequential_assimilation", inputs=ODEAssimInputs,
               capabilities=["state_estimation", "parameter_estimation", "ensemble_methods"],
               backend="EnKF analysis + scipy.integrate.solve_ivp ensemble forecasts (vectorized RHS)",
               complexity="O(n_obs * (ODE solve of n*N system + N m^2))", deterministic=False,
               assumptions=GAUSS + ["Parameters estimated by state augmentation (constant or slow random walk)",
                                    "Ensemble approximates the forecast distribution"])
    def ode_sequential_assimilation(self, p: ODEAssimInputs, ctx) -> Out:
        """Assimilate irregularly-timed observations into an ODE model with an EnKF, optionally estimating parameters."""
        rng = ctx.rng()
        states = list(p.state_vars)
        n = len(states)
        pnames = list(p.parameters)
        for k in p.estimate_parameters:
            if k not in p.parameters:
                raise InputValidationError(f"estimate_parameters: '{k}' must also be given in parameters (prior mean)")
        est = list(p.estimate_parameters)
        names = [p.time_var, *states, *pnames]
        funcs = []
        for s in states:
            if s not in p.equations:
                raise InputValidationError(f"missing equation for '{s}'")
            funcs.append(compile_numeric(parse_expression(p.equations[s], allowed_symbols=names), names))
        x0 = as_array(p.x0, "x0", 1)
        if len(x0) != n:
            raise InputValidationError("x0 length must equal number of states")
        x0s = np.broadcast_to(as_array(p.x0_std, "x0_std"), (n,))
        t_obs = as_array(p.t_obs, "t_obs", 1)
        if np.any(np.diff(t_obs) <= 0) or t_obs[0] < p.t0:
            raise InputValidationError("t_obs must be increasing and >= t0")
        obs_names = list(p.observations)
        for o in obs_names:
            if o not in states:
                raise InputValidationError(f"observed variable '{o}' is not a state")
            if len(p.observations[o]) != len(t_obs):
                raise InputValidationError(f"observations['{o}'] length must equal t_obs")
        oidx = [states.index(o) for o in obs_names]
        Y = np.array([[np.nan if v is None else float(v) for v in p.observations[o]] for o in obs_names]).T
        ostd = np.array([p.obs_std[o] if isinstance(p.obs_std, dict) else p.obs_std for o in obs_names], float)
        if np.any(ostd <= 0):
            raise InputValidationError("obs_std must be positive")
        R = np.diag(ostd ** 2)
        qs = np.broadcast_to(as_array(p.process_noise_std, "process_noise_std"), (n,))
        N = p.n_ensemble
        nz = n + len(est)
        E = np.empty((nz, N))
        E[:n] = x0[:, None] + x0s[:, None] * rng.standard_normal((n, N))
        pmean = np.array([p.parameters[k] for k in pnames], float)
        for j, k in enumerate(est):
            E[n + j] = p.parameters[k] + p.estimate_parameters[k] * rng.standard_normal(N)
        est_idx = [pnames.index(k) for k in est]

        def rhs_ens(t, yflat, P):
            Xm = yflat.reshape(n, N)
            args = [t, *Xm, *P]
            return np.array([np.broadcast_to(np.asarray(fn(*args), float), (N,)) for fn in funcs]).ravel()

        def forecast(E, t_a, t_b):
            if t_b <= t_a:
                return E
            P = [np.full(N, v) for v in pmean]
            for j, i in enumerate(est_idx):
                P[i] = E[n + j]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    sol = integrate.solve_ivp(guard(rhs_ens), (t_a, t_b), E[:n].ravel(), args=(P,), method="LSODA",
                                              rtol=1e-6, atol=1e-9, events=blowup_event())
                except NonFiniteDerivative as exc:
                    raise InputValidationError(f"ODE integration failed between t={t_a} and t={t_b}: {exc}") from None
            if sol.status != 0 or not np.all(np.isfinite(sol.y[:, -1])):
                raise InputValidationError(f"ODE integration failed between t={t_a} and t={t_b}: {sol.message}")
            En = E.copy()
            En[:n] = sol.y[:, -1].reshape(n, N)
            dtau = t_b - t_a
            if np.any(qs > 0):
                En[:n] += (qs * math.sqrt(dtau))[:, None] * rng.standard_normal((n, N))
            if est and p.parameter_drift_std > 0:
                En[n:] += p.parameter_drift_std * math.sqrt(dtau) * rng.standard_normal((len(est), N))
            return En

        T = len(t_obs)
        Xa, Sa = np.zeros((T, nz)), np.zeros((T, nz))
        Xfc = np.zeros((T, nz))
        innov = np.full(Y.shape, np.nan)
        nis, dofs = [], []
        t_prev = p.t0
        for k in range(T):
            ctx.check_cancelled()
            ctx.progress(k / T, f"assimilating observation {k + 1}/{T}")
            E = forecast(E, t_prev, t_obs[k])
            t_prev = t_obs[k]
            if p.inflation != 1:
                mu = E.mean(axis=1, keepdims=True)
                E = mu + p.inflation * (E - mu)
            Xfc[k] = E.mean(axis=1)
            msk = np.isfinite(Y[k])
            if msk.any():
                idx = np.array(oidx)[msk]
                Z = E[idx]
                y = Y[k, msk]
                Rk = R[np.ix_(msk, msk)]
                A = E - E.mean(axis=1, keepdims=True)
                Bz = Z - Z.mean(axis=1, keepdims=True)
                S = Bz @ Bz.T / (N - 1) + Rk
                K = np.linalg.solve(S, (A @ Bz.T / (N - 1)).T).T
                v = y - Z.mean(axis=1)
                eps = rng.standard_normal((len(y), N)) * np.sqrt(np.diag(Rk))[:, None]
                E = E + K @ (y[:, None] + eps - Z)
                innov[k, msk] = v
                nis.append(float(v @ np.linalg.solve(S, v)))
                dofs.append(int(msk.sum()))
            Xa[k], Sa[k] = E.mean(axis=1), E.std(axis=1, ddof=1)
        names_all = states + [f"param:{k}" for k in est]
        outputs = {"analysis_mean": {nm: Xa[:, i] for i, nm in enumerate(names_all)},
                   "analysis_spread": {nm: Sa[:, i] for i, nm in enumerate(names_all)},
                   "forecast_mean": {nm: Xfc[:, i] for i, nm in enumerate(names_all)},
                   "innovations": {o: innov[:, j] for j, o in enumerate(obs_names)},
                   "t": t_obs, "n_ensemble": N}
        if est:
            outputs["parameter_estimates"] = {k: {"mean": float(Xa[-1, n + j]), "std": float(Sa[-1, n + j])}
                                              for j, k in enumerate(est)}
        out = Out(outputs)
        _observation_coverage(out, Y)
        outputs["consistency"] = _consistency(out, nis, dofs, None, n)
        if p.x_true is not None:
            errs = {}
            for s, vals in p.x_true.items():
                if s not in states or len(vals) != T:
                    raise InputValidationError("x_true must map state names to arrays of length len(t_obs)")
                i = states.index(s)
                tv = np.asarray(vals, float)
                errs[s] = {"analysis_rmse": float(np.sqrt(np.mean((Xa[:, i] - tv) ** 2))),
                           "forecast_rmse": float(np.sqrt(np.mean((Xfc[:, i] - tv) ** 2)))}
                if s in obs_names:
                    j = obs_names.index(s)
                    mk = np.isfinite(Y[:, j])
                    errs[s]["measurement_rmse"] = float(np.sqrt(np.mean((Y[mk, j] - tv[mk]) ** 2)))
            outputs["errors"] = errs
        if est:
            for j, k in enumerate(est):
                out.uncertainty.append(UncertaintyEstimate(
                    quantity=k, estimate=float(Xa[-1, n + j]), std=float(Sa[-1, n + j]), kind="ensemble_spread",
                    source="parameter", method="EnKF state augmentation",
                    interpretation="Ensemble spread of the augmented parameter after the last analysis"))
                if Sa[-1, n + j] < 1e-3 * abs(p.estimate_parameters[k]):
                    out.warnings.append(f"parameter '{k}' ensemble collapsed (spread < 0.1% of prior std); "
                                        "consider parameter_drift_std > 0 or inflation")
        for i, nm in enumerate(names_all[:6]):
            obs = None
            if nm in obs_names:
                j = obs_names.index(nm)
                mk = np.isfinite(Y[:, j])
                obs = (t_obs[mk], Y[mk, j])
            out.visualizations.append(viz.band(f"EnKF analysis: {nm}", t_obs, Xa[:, i], Xa[:, i] - 1.96 * Sa[:, i],
                                               Xa[:, i] + 1.96 * Sa[:, i], name="analysis mean", observed=obs))
        return out
