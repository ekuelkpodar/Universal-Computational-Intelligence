"""Pattern-oriented modeling (POM) with rejection approximate Bayesian computation.

A candidate model (ODE system with uncertain parameters) is filtered by its ability to reproduce
*several* observed patterns at once (Grimm et al.'s pattern-oriented modeling). Each pattern is a
summary statistic of a simulated trajectory with an observed value and tolerance. We report:

* per-pattern acceptance rates (which patterns constrain the parameter space most),
* the joint POM-filtered parameter set (all patterns within tolerance),
* a rejection-ABC posterior (the closest ``accept_quantile`` fraction by normalised distance),
* posterior summaries (mean, sd, 2.5/97.5 percentiles) and prior-to-posterior contraction.

Simulation uses ``scipy.integrate.solve_ivp`` with safe-compiled right-hand sides.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field
from scipy.integrate import solve_ivp

from ucip.core.errors import InputValidationError
from ucip.core.odeguard import blowup_event, guard
from ucip.core.schemas import Spec
from ucip.engines._shared import ode_rhs

Statistic = Literal["mean", "final", "max", "min", "std", "time_of_max", "time_of_min", "dominant_period",
                    "value_at", "n_peaks"]


class Pattern(Spec):
    name: str
    variable: str
    statistic: Statistic
    observed: float
    tolerance: float = Field(..., gt=0)
    at_time: float | None = Field(None, description="for statistic 'value_at'")


class Prior(Spec):
    low: float
    high: float
    log: bool = False


def pattern_value(p: Pattern, t: np.ndarray, y: np.ndarray) -> float:
    if p.statistic == "mean":
        return float(np.mean(y))
    if p.statistic == "final":
        return float(y[-1])
    if p.statistic == "max":
        return float(np.max(y))
    if p.statistic == "min":
        return float(np.min(y))
    if p.statistic == "std":
        return float(np.std(y))
    if p.statistic == "time_of_max":
        return float(t[int(np.argmax(y))])
    if p.statistic == "time_of_min":
        return float(t[int(np.argmin(y))])
    if p.statistic == "value_at":
        if p.at_time is None:
            raise InputValidationError(f"pattern {p.name}: value_at needs at_time")
        return float(np.interp(p.at_time, t, y))
    if p.statistic == "n_peaks":
        d = np.diff(y)
        return float(np.sum((d[:-1] > 0) & (d[1:] <= 0)))
    if p.statistic == "dominant_period":
        yc = y - y.mean()
        if np.allclose(yc, 0):
            return float("inf")
        dt = float(np.mean(np.diff(t)))
        f = np.fft.rfftfreq(len(yc), dt)
        a = np.abs(np.fft.rfft(yc))
        k = int(np.argmax(a[1:]) + 1)
        return float(1.0 / f[k]) if f[k] > 0 else float("inf")
    raise InputValidationError(f"unknown statistic {p.statistic}")


def run_pom(equations: dict[str, str], initial_conditions: dict[str, float], t_span: tuple[float, float],
            priors: dict[str, Prior], patterns: list[Pattern], fixed_parameters: dict[str, float] | None = None,
            n_samples: int = 1000, n_points: int = 400, accept_quantile: float = 0.05, rng: np.random.Generator | None = None,
            progress=None, check_cancelled=None) -> dict[str, Any]:
    rng = rng or np.random.default_rng(0)
    state = list(initial_conditions)
    for p in patterns:
        if p.variable not in state:
            raise InputValidationError(f"pattern {p.name}: unknown variable {p.variable}")
    names = list(priors)
    fixed = dict(fixed_parameters or {})
    t_eval = np.linspace(t_span[0], t_span[1], n_points)
    y0 = np.array([initial_conditions[s] for s in state], float)
    # sample
    theta = np.empty((n_samples, len(names)))
    for j, nme in enumerate(names):
        pr = priors[nme]
        if pr.high <= pr.low:
            raise InputValidationError(f"prior {nme}: high must exceed low")
        if pr.log:
            if pr.low <= 0:
                raise InputValidationError(f"prior {nme}: log-uniform needs low > 0")
            theta[:, j] = np.exp(rng.uniform(np.log(pr.low), np.log(pr.high), n_samples))
        else:
            theta[:, j] = rng.uniform(pr.low, pr.high, n_samples)
    sims = np.full((n_samples, len(patterns)), np.nan)
    failures = 0
    for i in range(n_samples):
        if check_cancelled:
            check_cancelled()
        params = {**fixed, **dict(zip(names, theta[i], strict=False))}
        f = ode_rhs(equations, state, params)
        try:
            sol = solve_ivp(guard(f), t_span, y0, t_eval=t_eval, method="LSODA", rtol=1e-6, atol=1e-9,
                            events=blowup_event())
        except Exception:  # includes NonFiniteDerivative: the sample is counted as a failed simulation
            failures += 1
            continue
        if not sol.success or sol.y.shape[1] != n_points or not np.all(np.isfinite(sol.y)):
            failures += 1
            continue
        for k, p in enumerate(patterns):
            sims[i, k] = pattern_value(p, sol.t, sol.y[state.index(p.variable)])
        if progress and i % max(1, n_samples // 20) == 0:
            progress(i / n_samples, f"simulated {i}/{n_samples}")
    obs = np.array([p.observed for p in patterns])
    tol = np.array([p.tolerance for p in patterns])
    ok = np.all(np.isfinite(sims), axis=1)
    within = np.abs(sims - obs) <= tol
    within[~ok] = False
    per_pattern = {p.name: float(np.mean(within[ok, k])) if ok.any() else 0.0 for k, p in enumerate(patterns)}
    joint = np.all(within, axis=1)
    dist = np.where(ok, np.sqrt(np.nansum(((sims - obs) / tol) ** 2, axis=1)), np.inf)
    n_acc = max(1, int(round(accept_quantile * ok.sum()))) if ok.any() else 0
    abc_idx = np.argsort(dist)[:n_acc] if n_acc else np.array([], int)

    def summarise(idx: np.ndarray) -> dict[str, Any]:
        if len(idx) == 0:
            return {}
        out = {}
        for j, nme in enumerate(names):
            v = theta[idx, j]
            pr = priors[nme]
            prior_sd = (pr.high - pr.low) / np.sqrt(12) if not pr.log else float(np.std(theta[:, j]))
            out[nme] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        "q025": float(np.percentile(v, 2.5)), "q975": float(np.percentile(v, 97.5)),
                        "contraction": float(1 - (v.std() / prior_sd)) if prior_sd > 0 and len(v) > 1 else None}
        return out

    order = sorted(per_pattern, key=per_pattern.get)
    return {"n_samples": n_samples, "n_failed_simulations": failures, "parameter_names": names,
            "per_pattern_acceptance": per_pattern, "most_constraining_patterns": order,
            "n_joint_accepted": int(joint.sum()), "joint_acceptance_rate": float(joint.mean()),
            "pom_posterior": summarise(np.where(joint)[0]),
            "abc_posterior": summarise(abc_idx), "abc_n_accepted": int(len(abc_idx)),
            "abc_distance_threshold": float(dist[abc_idx[-1]]) if len(abc_idx) else None,
            "abc_samples": theta[abc_idx].tolist(), "pom_samples": theta[joint][:500].tolist(),
            "best_fit": {"parameters": dict(zip(names, theta[int(np.argmin(dist))].tolist(), strict=False)) if ok.any() else None,
                         "distance": float(np.min(dist)) if ok.any() else None}}
