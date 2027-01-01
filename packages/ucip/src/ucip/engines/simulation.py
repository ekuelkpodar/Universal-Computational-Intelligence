"""Engine 08 — Simulation Engine: discrete-event (SimPy) queues with analytic comparison and deterministic replay,
continuous simulation with events, Monte Carlo of safe-expression models, random-parameter ensembles, parameter
sweeps, hybrid (event-modified ODE) simulation and fixed-step co-simulation."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator
from scipy import integrate, special, stats
from scipy.stats import qmc

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate
from ucip.engines._shared import downsample, ode_rhs

MAX_LOG = 200_000


# ============================================================================ helpers
def erlang_c(lam: float, mu: float, c: int) -> dict[str, float]:
    """Analytic M/M/c steady state (Erlang C)."""
    a = lam / mu
    rho = a / c
    if rho >= 1:
        return {"rho": rho, "stable": False}
    # log-space terms for numerical stability
    logs = [k * math.log(a) - special.gammaln(k + 1) if a > 0 else (0.0 if k == 0 else -np.inf) for k in range(c)]
    last = (c * math.log(a) - special.gammaln(c + 1) - math.log(1 - rho)) if a > 0 else -np.inf
    lse = special.logsumexp(logs + [last])
    pw = math.exp(last - lse)
    lq = pw * rho / (1 - rho)
    wq = lq / lam if lam > 0 else 0.0
    w = wq + 1 / mu
    return {"rho": rho, "stable": True, "P_wait": pw, "Lq": lq, "Wq": wq, "W": w, "L": lam * w, "utilization": rho}


def _t_ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    m = float(np.mean(x))
    if len(x) < 2:
        return m, float("nan"), float("nan")
    h = float(stats.t.ppf(0.5 + level / 2, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def _queue_run(c: int, horizon: float, warmup: float, customers_iter, record: bool) -> dict[str, Any]:
    """Run a FIFO c-server queue in SimPy. ``customers_iter`` yields (interarrival, service_time)."""
    import simpy

    env = simpy.Environment()
    server = simpy.Resource(env, capacity=c)
    st = {"n": 0, "busy": 0, "last": 0.0, "area_n": 0.0, "area_q": 0.0, "area_b": 0.0}
    waits, sojourns, log, inputs = [], [], [], []

    def acc():
        now = env.now
        lo = max(st["last"], warmup)
        if now > lo:
            st["area_n"] += st["n"] * (now - lo)
            st["area_b"] += st["busy"] * (now - lo)
            st["area_q"] += (st["n"] - st["busy"]) * (now - lo)
        st["last"] = now

    def customer(cid, s_time):
        arrive = env.now
        acc()
        st["n"] += 1
        if record:
            log.append([arrive, "arrival", cid])
        with server.request() as req:
            yield req
            acc()
            st["busy"] += 1
            start = env.now
            if record:
                log.append([start, "start", cid])
            yield env.timeout(s_time)
        acc()
        st["busy"] -= 1
        st["n"] -= 1
        if record:
            log.append([env.now, "departure", cid])
        if arrive >= warmup:
            waits.append(start - arrive)
            sojourns.append(env.now - arrive)

    def source():
        t = 0.0
        for cid, (ia, s_time) in enumerate(customers_iter):
            t += ia
            if t > horizon:
                return
            yield env.timeout(ia)
            inputs.append([cid, env.now, s_time])
            env.process(customer(cid, s_time))

    env.process(source())
    env.run(until=horizon)
    acc()
    T = horizon - warmup
    return {"L": st["area_n"] / T, "Lq": st["area_q"] / T, "utilization": st["area_b"] / (c * T),
            "W": float(np.mean(sojourns)) if sojourns else float("nan"), "Wq": float(np.mean(waits)) if waits else float("nan"),
            "completed_after_warmup": len(sojourns), "arrivals": len(inputs), "log": log, "inputs": inputs}


def _log_hash(log: list) -> str:
    return hashlib.sha256(json.dumps([[round(float(t), 12), e, int(c)] for t, e, c in log]).encode()).hexdigest()


def _compile(exprs: dict[str, str], names: list[str]) -> dict[str, Any]:
    return {k: compile_numeric(parse_expression(v, names), names) for k, v in exprs.items()}


DISTS = Literal["normal", "uniform", "lognormal", "triangular", "exponential", "beta", "gamma", "constant"]


class Distribution(Spec):
    dist: DISTS = "normal"
    mean: float | None = None
    std: float | None = Field(None, ge=0)
    low: float | None = None
    high: float | None = None
    mode: float | None = None
    mu: float | None = Field(None, description="lognormal: mean of log")
    sigma: float | None = Field(None, gt=0, description="lognormal: std of log")
    rate: float | None = Field(None, gt=0)
    alpha: float | None = Field(None, gt=0)
    beta: float | None = Field(None, gt=0)
    shape: float | None = Field(None, gt=0)
    scale: float | None = Field(None, gt=0)
    value: float | None = None

    @model_validator(mode="after")
    def _req(self) -> Distribution:
        need = {"normal": ["mean", "std"], "uniform": ["low", "high"], "lognormal": ["mu", "sigma"],
                "triangular": ["low", "mode", "high"], "exponential": ["rate"], "beta": ["alpha", "beta"],
                "gamma": ["shape", "scale"], "constant": ["value"]}[self.dist]
        miss = [k for k in need if getattr(self, k) is None]
        if miss:
            raise ValueError(f"{self.dist} distribution requires {miss}")
        if self.dist in ("uniform", "triangular") and not self.low < self.high:
            raise ValueError("low must be < high")
        if self.dist == "triangular" and not self.low <= self.mode <= self.high:
            raise ValueError("mode must lie in [low, high]")
        return self

    def ppf(self, u: np.ndarray) -> np.ndarray:
        d = self
        if d.dist == "normal":
            return stats.norm.ppf(u, d.mean, d.std) if d.std > 0 else np.full_like(u, d.mean)
        if d.dist == "uniform":
            return d.low + (d.high - d.low) * u
        if d.dist == "lognormal":
            return stats.lognorm.ppf(u, s=d.sigma, scale=np.exp(d.mu))
        if d.dist == "triangular":
            return stats.triang.ppf(u, (d.mode - d.low) / (d.high - d.low), loc=d.low, scale=d.high - d.low)
        if d.dist == "exponential":
            return stats.expon.ppf(u, scale=1 / d.rate)
        if d.dist == "beta":
            return stats.beta.ppf(u, d.alpha, d.beta)
        if d.dist == "gamma":
            return stats.gamma.ppf(u, d.shape, scale=d.scale)
        return np.full_like(u, d.value)


def _sample(dists: dict[str, Distribution], n: int, rng, method: str) -> dict[str, np.ndarray]:
    k = len(dists)
    if method == "lhs":
        U = qmc.LatinHypercube(d=k, seed=rng).random(n)
    elif method == "sobol":
        U = qmc.Sobol(d=k, scramble=True, seed=rng).random(n)
    else:
        U = rng.uniform(size=(n, k))
    U = np.clip(U, 1e-12, 1 - 1e-12)
    return {name: d.ppf(U[:, j]) for j, (name, d) in enumerate(dists.items())}


# ============================================================================ inputs
class QueueInputs(Inputs):
    arrival_rate: float = Field(0.7, gt=0)
    service_rate: float = Field(1.0, gt=0)
    servers: int = Field(1, ge=1, le=1000)
    service_distribution: Literal["exponential", "deterministic", "lognormal"] = "exponential"
    service_cv: float = Field(1.0, gt=0, le=10, description="coefficient of variation for lognormal service")
    horizon: float = Field(10_000.0, gt=0, le=1e7)
    warmup: float = Field(500.0, ge=0)
    replications: int = Field(10, ge=1, le=500)
    record_event_log: bool = Field(True, description="store the event log of replication 1 for replay")
    confidence: float = Field(0.95, gt=0.5, lt=1)


class ReplayInputs(Inputs):
    event_log: dict[str, Any] = Field(..., description="event_log object returned by queue_simulation")
    checkpoint_time: float | None = Field(None, ge=0, description="also report the system state at this time")


class EventSpec(Spec):
    expression: str = Field(..., description="zero-crossing function of t, states and parameters, e.g. 'x - 10'")
    terminal: bool = True
    direction: Literal[-1, 0, 1] = 0
    name: str | None = None


class ODESimInputs(Inputs):
    equations: dict[str, str]
    initial_conditions: dict[str, float]
    t_span: tuple[float, float]
    parameters: dict[str, float] = {}
    events: list[EventSpec] = Field(default_factory=list, max_length=20)
    method: Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"] = "RK45"
    n_points: int = Field(500, ge=2, le=100_000)
    rtol: float = Field(1e-8, gt=0, lt=1)
    atol: float = Field(1e-10, gt=0)


class MonteCarloInputs(Inputs):
    expression: str = Field(..., description="model output as safe expression of the random inputs")
    inputs: dict[str, Distribution] = Field(..., min_length=1, max_length=50)
    n_samples: int = Field(10_000, ge=10, le=2_000_000)
    sampling: Literal["random", "lhs", "sobol"] = "random"
    batches: int = Field(10, ge=1, le=500, description="independent replications (child seeds) for batch-means CI")
    threshold: float | None = Field(None, description="report P(output > threshold)")
    confidence: float = Field(0.95, gt=0.5, lt=1)


class EnsembleInputs(Inputs):
    equations: dict[str, str]
    initial_conditions: dict[str, float]
    t_span: tuple[float, float]
    parameters: dict[str, float] = {}
    random_parameters: dict[str, Distribution] = Field(default_factory=dict)
    random_initial_conditions: dict[str, Distribution] = Field(default_factory=dict)
    members: int = Field(100, ge=2, le=5000)
    n_points: int = Field(200, ge=2, le=5000)
    sampling: Literal["random", "lhs", "sobol"] = "lhs"
    method: Literal["RK45", "LSODA", "DOP853", "BDF"] = "LSODA"


class SweepInputs(Inputs):
    equations: dict[str, str]
    initial_conditions: dict[str, float]
    t_span: tuple[float, float]
    parameters: dict[str, float] = {}
    grid: dict[str, list[float]] = Field(..., min_length=1, max_length=6, description="parameter -> values (full factorial)")
    max_runs: int = Field(2000, ge=1, le=20_000)
    n_points: int = Field(200, ge=2, le=5000)
    n_jobs: int = Field(1, ge=1, le=32, description="parallel workers (joblib threads)")
    method: Literal["RK45", "LSODA", "DOP853", "BDF"] = "LSODA"


class DiscreteEvent(Spec):
    updates: dict[str, str] = Field(..., description="state -> new value expression, e.g. {'x': 'x + dose'}")
    time: float | None = None
    start: float | None = None
    period: float | None = Field(None, gt=0)
    end: float | None = None
    condition: str | None = Field(None, description="state event: zero-crossing expression")
    direction: Literal[-1, 0, 1] = 0
    name: str | None = None

    @model_validator(mode="after")
    def _kind(self) -> DiscreteEvent:
        kinds = [self.time is not None, self.period is not None, self.condition is not None]
        if sum(kinds) != 1:
            raise ValueError("each event needs exactly one of: time, period (+start), condition")
        return self


class HybridInputs(Inputs):
    equations: dict[str, str]
    initial_conditions: dict[str, float]
    t_span: tuple[float, float]
    parameters: dict[str, float] = {}
    events: list[DiscreteEvent] = Field(..., min_length=1, max_length=50)
    max_events: int = Field(10_000, ge=1, le=100_000)
    n_points: int = Field(2000, ge=10, le=100_000)
    rtol: float = Field(1e-9, gt=0, lt=1)


class SubModel(Spec):
    equations: dict[str, str]
    initial_conditions: dict[str, float]


class CoSimInputs(Inputs):
    model_a: SubModel
    model_b: SubModel
    parameters: dict[str, float] = {}
    t_span: tuple[float, float]
    macro_step: float = Field(0.1, gt=0)
    scheme: Literal["jacobi", "gauss_seidel"] = "jacobi"
    convergence_steps: list[float] | None = Field(None, max_length=8, description="macro steps for an error-vs-H study")


# ============================================================================ engine
class SimulationEngine(Engine):
    id = "simulation"
    number = 8
    name = "Simulation Engine"
    description = ("General-purpose simulation: SimPy discrete-event queues with analytic Erlang-C comparison, replications "
                   "and deterministic event-log replay; continuous simulation with event detection; Monte Carlo with "
                   "random/LHS/Sobol sampling; random-parameter ensembles; parameter sweeps; hybrid discrete/continuous "
                   "simulation; Jacobi/Gauss-Seidel co-simulation compared to the monolithic solution.")
    subsystem = "simulation"
    domains = ["operations research", "engineering", "pharmacology", "logistics", "systems biology", "energy"]
    primary_packages = ["simpy", "scipy", "numpy"]
    optional_packages = ["joblib (parallel sweeps)", "salabim", "PyFMI / FMPy (FMI co-simulation)", "ray"]
    data_modalities = ["event logs", "time series", "parameter tables", "equations"]
    assumptions = ["Model expressions are parsed by the safe expression parser (no eval)"]
    limitations = [
        "Queue models are single-station FIFO c-server queues; networks of queues and priorities are not built in.",
        "Analytic queue comparison is available for M/M/c only (other service distributions are simulated only).",
        "Co-simulation uses zero-order-hold coupling (first-order accurate in the macro step); no FMI import.",
        "Parallel sweeps use joblib threads (GIL-bound for Python-level right-hand sides).",
    ]
    planned = ["FMI/FMU co-simulation import (FMPy adapter)", "queueing networks (Jackson) and priority queues",
               "distributed execution (Ray/Dask)", "higher-order co-simulation extrapolation"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = "M/M/1 with rho=0.7: simulated L and W within replication CIs of L=rho/(1-rho), W=1/(mu-lambda); periodic-dosing trough vs analytic steady state."

    # ------------------------------------------------------------------ queue
    @algorithm("queue_simulation", inputs=QueueInputs, capabilities=["discrete_event_simulation", "queueing", "replications",
               "event_log"], backend="simpy", requires=["simpy"], deterministic=False, long_running=True,
               complexity="O(replications * customers * log c)",
               assumptions=["Poisson arrivals, FIFO, infinite buffer", "Steady-state statistics after warm-up deletion"],
               references=["Kleinrock 1975", "Law 2015, Simulation Modeling and Analysis"])
    def queue_simulation(self, p: QueueInputs, ctx) -> Out:
        """M/M/c (or M/G/c) queue in SimPy with warm-up, replications, CIs vs Erlang-C theory and a replayable event log."""
        if p.warmup >= p.horizon:
            raise InputValidationError("warmup must be < horizon")
        if p.arrival_rate * p.horizon > 5_000_000:
            raise InputValidationError("expected number of arrivals too large (> 5e6)")
        seeds = np.random.SeedSequence(int(ctx.rng().integers(0, 2**63 - 1))).spawn(p.replications)
        mean_s = 1 / p.service_rate
        sig = np.sqrt(np.log(1 + p.service_cv**2))

        def gen(rng):
            while True:
                ia = rng.exponential(1 / p.arrival_rate)
                if p.service_distribution == "exponential":
                    s = rng.exponential(mean_s)
                elif p.service_distribution == "deterministic":
                    s = mean_s
                else:
                    s = rng.lognormal(np.log(mean_s) - sig**2 / 2, sig)
                yield ia, s

        reps = []
        log0 = None
        for r, ss in enumerate(seeds):
            ctx.check_cancelled()
            ctx.progress(r / p.replications, f"replication {r + 1}")
            res = _queue_run(p.servers, p.horizon, p.warmup, gen(np.random.default_rng(ss)), record=p.record_event_log and r == 0)
            if r == 0 and p.record_event_log:
                log0 = res
            reps.append({k: res[k] for k in ("L", "Lq", "W", "Wq", "utilization", "completed_after_warmup", "arrivals")})
        rho = p.arrival_rate / (p.servers * p.service_rate)
        stable = rho < 1
        theory = erlang_c(p.arrival_rate, p.service_rate, p.servers) if p.service_distribution == "exponential" else None
        theory_mg1 = None
        if p.servers == 1 and p.service_distribution != "exponential":
            cv2 = 0.0 if p.service_distribution == "deterministic" else p.service_cv**2
            theory_mg1 = {"rho": rho, "stable": stable, "service_cv2": cv2,
                          "formula": "Pollaczek-Khinchine: Wq = lambda E[S^2] / (2 (1 - rho)), E[S^2] = (1 + cv^2) / mu^2"}
            if stable:
                wq = p.arrival_rate * (1 + cv2) * mean_s**2 / (2 * (1 - rho))
                theory_mg1.update({"Wq": wq, "Lq": p.arrival_rate * wq, "W": wq + mean_s,
                                   "L": p.arrival_rate * (wq + mean_s), "utilization": rho})
        ref = theory if theory is not None else theory_mg1
        out = Out({})
        summary = {}
        for k in ("L", "Lq", "W", "Wq", "utilization"):
            arr = np.array([r[k] for r in reps], dtype=float)
            m, lo, hi = _t_ci(arr, p.confidence)
            summary[k] = {"mean": m, "ci_lower": lo, "ci_upper": hi}
            out.uncertainty.append(UncertaintyEstimate(quantity=k, estimate=m, lower=lo, upper=hi, level=p.confidence,
                                                       kind="confidence_interval", source="aleatoric",
                                                       method="Student-t across independent replications",
                                                       interpretation=(
                                                           "CI of the steady-state mean; assumes warm-up removed "
                                                           "initialisation bias." if stable else
                                                           f"CI of the mean over [{p.warmup:g}, {p.horizon:g}] only: "
                                                           "the queue is unstable, there is no steady-state mean and "
                                                           "this value grows with the horizon.")))
            summary[k]["estimand"] = "steady_state_mean" if stable else "finite_horizon_mean"
            if ref and ref.get("stable") and p.replications > 1:
                tv = ref[k]
                half = (hi - lo) / 2
                out.check(f"{k}_consistent_with_theory", abs(m - tv) <= max(1.5 * half, 1e-9), {"sim": m, "theory": tv, "half_width": half},
                          severity="warning")
        if not stable:
            out.warnings.append(f"Unstable queue (rho={rho:.3f} >= 1): no steady state; statistics grow with the "
                                "horizon, and their intervals describe this horizon only.")
        out.check("stable_queue", stable, {"rho": rho}, severity="warning")
        out.outputs.update({"replications": reps, "summary": summary, "theory_mmc": theory, "theory_mg1": theory_mg1,
                            "rho": rho,
                            "littles_law_check": {"L": summary["L"]["mean"], "lambda_W": p.arrival_rate * summary["W"]["mean"]}})
        out.check("littles_law", abs(summary["L"]["mean"] - p.arrival_rate * summary["W"]["mean"]) <= 0.05 * max(1.0, summary["L"]["mean"]),
                  out.outputs["littles_law_check"], severity="warning")
        if log0 is not None:
            truncated = len(log0["log"]) > MAX_LOG
            out.outputs["event_log"] = {"servers": p.servers, "horizon": p.horizon, "warmup": p.warmup,
                                        "customers": log0["inputs"][:MAX_LOG], "events": log0["log"][:MAX_LOG],
                                        "events_sha256": _log_hash(log0["log"]), "truncated": truncated,
                                        "statistics": {k: log0[k] for k in ("L", "Lq", "W", "Wq", "utilization")},
                                        "format": "customers: [id, arrival_time, service_time]; events: [time, kind, id]"}
            if truncated:
                out.warnings.append("event log truncated; replay requires the full log")
        out.visualizations.append(viz.bar("Mean in system per replication", list(range(1, len(reps) + 1)), [r["L"] for r in reps], "L"))
        if log0 is not None and log0["log"]:
            ts, ns, n = [], [], 0
            for t, e, _ in log0["log"][:20000]:
                n += 1 if e == "arrival" else (-1 if e == "departure" else 0)
                ts.append(t)
                ns.append(n)
            tt, nn = downsample(np.array(ts), np.array(ns))
            out.visualizations.append(viz.line("Number in system (replication 1)", tt, {"N(t)": nn}, "t", "customers", mode="lines"))
        return out

    @algorithm("queue_replay", inputs=ReplayInputs, capabilities=["checkpoint_replay", "deterministic_replay", "event_log"],
               backend="simpy", requires=["simpy"], complexity="O(customers log c)")
    def queue_replay(self, p: ReplayInputs, ctx) -> Out:
        """Deterministically replay a recorded queue event log; verifies identical events/statistics and reports a checkpoint state."""
        lg = p.event_log
        try:
            c, horizon, warmup = int(lg["servers"]), float(lg["horizon"]), float(lg["warmup"])
            cust = [(int(i), float(a), float(s)) for i, a, s in lg["customers"]]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise InputValidationError(f"malformed event_log: {exc}") from None
        if lg.get("truncated"):
            raise InputValidationError("cannot replay a truncated event log")
        if len(cust) > MAX_LOG or c < 1:
            raise InputValidationError("event log too large or invalid server count")
        if not horizon > 0 or warmup < 0 or warmup >= horizon:
            raise InputValidationError("event_log needs horizon > 0 and 0 <= warmup < horizon")
        arr = [a for _, a, _ in cust]
        if any(b < a for a, b in zip(arr, arr[1:], strict=False)):
            raise InputValidationError("arrival times must be non-decreasing")

        def gen():
            prev = 0.0
            for _, a, s in cust:
                yield a - prev, s
                prev = a

        res = _queue_run(c, horizon, warmup, gen(), record=True)
        h = _log_hash(res["log"])
        stats_new = {k: res[k] for k in ("L", "Lq", "W", "Wq", "utilization")}
        out = Out({"events_sha256": h, "identical_event_log": h == lg.get("events_sha256"), "statistics": stats_new,
                   "n_events": len(res["log"])})
        if "events_sha256" in lg:
            out.check("replay_reproduces_event_log", h == lg["events_sha256"], {"recorded": lg["events_sha256"], "replayed": h})
        if "statistics" in lg:
            same = all(abs(float(lg["statistics"][k]) - stats_new[k]) < 1e-9 or (np.isnan(stats_new[k]) and lg["statistics"][k] is None)
                       for k in stats_new)
            out.check("replay_reproduces_statistics", same)
        if p.checkpoint_time is not None:
            tc = p.checkpoint_time
            arrived = {cid for t, e, cid in res["log"] if e == "arrival" and t <= tc}
            started = {cid for t, e, cid in res["log"] if e == "start" and t <= tc}
            departed = {cid for t, e, cid in res["log"] if e == "departure" and t <= tc}
            in_service = sorted(started - departed)
            start_t = {cid: t for t, e, cid in res["log"] if e == "start"}
            svc = {i: s for i, _, s in cust}
            out.outputs["checkpoint"] = {"time": tc, "in_system": len(arrived - departed), "in_queue": len(arrived - started),
                                         "in_service": [[cid, start_t[cid] + svc[cid] - tc] for cid in in_service],
                                         "in_service_format": "[customer id, remaining service time]",
                                         "departed": len(departed)}
        return out

    # ------------------------------------------------------------------ continuous
    @algorithm("ode_simulation", inputs=ODESimInputs, capabilities=["continuous_simulation", "event_detection",
               "stopping_conditions"], backend="scipy.integrate.solve_ivp (events)", complexity="O(steps * n_state)")
    def ode_simulation(self, p: ODESimInputs, ctx) -> Out:
        """Continuous simulation of a safe-expression ODE with zero-crossing events and terminal stopping conditions."""
        state = list(p.initial_conditions)
        f = ode_rhs(p.equations, state, p.parameters)
        names = ["t", *state, *p.parameters]
        pv = list(p.parameters.values())
        evfns = []
        for ev in p.events:
            fn = compile_numeric(parse_expression(ev.expression, names), names)

            def g(t, y, fn=fn):
                return float(fn(t, *y, *pv))

            g.terminal = ev.terminal
            g.direction = ev.direction
            evfns.append(g)
        t_eval = np.linspace(p.t_span[0], p.t_span[1], p.n_points)
        sol = integrate.solve_ivp(f, p.t_span, [p.initial_conditions[v] for v in state], method=p.method, t_eval=t_eval,
                                  events=evfns or None, rtol=p.rtol, atol=p.atol, dense_output=True)
        evs = []
        if evfns:
            for i, ev in enumerate(p.events):
                for t, y in zip(sol.t_events[i], sol.y_events[i], strict=True):
                    evs.append({"event": ev.name or ev.expression, "t": float(t), "state": dict(zip(state, y.tolist(), strict=True))})
        stopped = sol.status == 1
        T, Yv = sol.t, sol.y
        if stopped and evs:
            te = min(e["t"] for e in evs if p.events[[x.name or x.expression for x in p.events].index(e["event"])].terminal)
            if not len(T) or te > T[-1]:
                T = np.append(T, te)
                Yv = np.column_stack([Yv, sol.sol(te)]) if Yv.size else sol.sol(te)[:, None]
        sol_t, sol_y = T, Yv
        out = Out({"t": sol_t, "y": {v: sol_y[i] for i, v in enumerate(state)}, "events": sorted(evs, key=lambda e: e["t"]),
                   "terminated_by_event": stopped, "t_end": float(sol_t[-1]) if len(sol_t) else p.t_span[0],
                   "message": sol.message, "nfev": int(sol.nfev)})
        out.check("solver_success", sol.status >= 0, sol.message)
        out.check("finite_solution", bool(np.all(np.isfinite(sol_y))))
        tt, *ys = downsample(sol_t, *sol_y)
        out.visualizations.append(viz.line("Simulation", tt, dict(zip(state, ys, strict=True)), "t", "state"))
        return out

    # ------------------------------------------------------------------ monte carlo
    @algorithm("monte_carlo", inputs=MonteCarloInputs, capabilities=["monte_carlo_simulation", "uncertainty_propagation",
               "latin_hypercube", "repeated_trials"], backend="numpy + scipy.stats.qmc", deterministic=False,
               complexity="O(n_samples)", assumptions=["Input variables are independent"])
    def monte_carlo(self, p: MonteCarloInputs, ctx) -> Out:
        """Monte Carlo propagation through a safe-expression model with independent seeded batches and convergence trace."""
        names = list(p.inputs)
        fn = compile_numeric(parse_expression(p.expression, names), names)
        root = np.random.SeedSequence(int(ctx.rng().integers(0, 2**63 - 1)))
        children = root.spawn(p.batches)
        per = max(1, p.n_samples // p.batches)
        ys, batch_means = [], []
        for b, ss in enumerate(children):
            ctx.check_cancelled()
            ctx.progress(b / p.batches, f"batch {b + 1}")
            X = _sample(p.inputs, per, np.random.default_rng(ss), p.sampling)
            y = np.broadcast_to(np.asarray(fn(*[X[k] for k in names]), dtype=float), (per,)).copy()
            ys.append(y)
            batch_means.append(float(y.mean()))
        y = np.concatenate(ys)
        bad = ~np.isfinite(y)
        out = Out({})
        if bad.any():
            out.warnings.append(f"{int(bad.sum())} non-finite outputs discarded")
            y = y[~bad]
        if y.size == 0:
            raise InputValidationError("model produced no finite outputs")
        m = float(y.mean())
        se_iid = float(y.std(ddof=1) / np.sqrt(len(y))) if len(y) > 1 else float("nan")
        bm, blo, bhi = _t_ci(np.array(batch_means), p.confidence)
        qs = np.quantile(y, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        idx = np.unique(np.geomspace(10, len(y), 50).astype(int))
        trace = np.cumsum(y)[idx - 1] / idx
        res = {"n_samples": int(len(y)), "mean": m, "std": float(y.std(ddof=1)), "standard_error": se_iid,
               "quantiles": dict(zip(["q01", "q05", "q25", "q50", "q75", "q95", "q99"], qs.tolist(), strict=True)),
               "min": float(y.min()), "max": float(y.max()), "batch_means": batch_means,
               "batch_seeds": [int(c.generate_state(1)[0]) for c in children],
               "convergence": {"n": idx, "running_mean": trace}, "sampling": p.sampling}
        if p.threshold is not None:
            pe = float(np.mean(y > p.threshold))
            res["exceedance_probability"] = pe
            w = stats.binomtest(int(np.sum(y > p.threshold)), len(y)).proportion_ci(p.confidence, method="wilson")
            res["exceedance_ci"] = [w.low, w.high]
        out.outputs.update(res)
        if p.batches > 1:
            out.uncertainty.append(UncertaintyEstimate(quantity="mean", estimate=bm, lower=blo, upper=bhi, level=p.confidence,
                                                       kind="confidence_interval", source="numerical",
                                                       method=f"batch means over {p.batches} independent seeded replications",
                                                       interpretation="Monte Carlo error of the estimated mean (not the spread of the output)."))
        out.check("finite_outputs", not bad.all())
        out.visualizations.append(viz.histogram("Output distribution", y[:200_000].tolist(), 50))
        out.visualizations.append(viz.line("Running mean", idx, {"mean": trace}, "samples", "mean"))
        return out

    # ------------------------------------------------------------------ ensemble
    def _solve_once(self, f, y0, p, t_eval):
        sol = integrate.solve_ivp(f, p.t_span, y0, method=p.method, t_eval=t_eval, rtol=1e-6, atol=1e-9)
        return sol

    @algorithm("ode_ensemble", inputs=EnsembleInputs, capabilities=["stochastic_simulation", "simulation_ensembles",
               "parametric_uncertainty"], backend="scipy.integrate.solve_ivp", deterministic=False,
               complexity="O(members * steps)", assumptions=["Random parameters/initial conditions are independent"])
    def ode_ensemble(self, p: EnsembleInputs, ctx) -> Out:
        """Ensemble of ODE simulations with random parameters / initial conditions: mean and percentile bands per state."""
        state = list(p.initial_conditions)
        all_params = {**p.parameters, **{k: 0.0 for k in p.random_parameters if k not in p.parameters}}
        names = ["t", *state, *all_params]
        fns = [compile_numeric(parse_expression(p.equations[v], names), names) for v in state]
        if set(p.equations) != set(state):
            raise InputValidationError("equations and initial_conditions must cover the same state variables")
        unknown = set(p.random_initial_conditions) - set(state)
        if unknown:
            raise InputValidationError(f"random_initial_conditions for unknown states: {sorted(unknown)}")
        rng = ctx.rng()
        Pd = _sample(p.random_parameters, p.members, rng, p.sampling) if p.random_parameters else {}
        Id = _sample(p.random_initial_conditions, p.members, rng, p.sampling) if p.random_initial_conditions else {}
        t_eval = np.linspace(p.t_span[0], p.t_span[1], p.n_points)
        Y = np.full((p.members, len(state), p.n_points), np.nan)
        fails = 0
        for m in range(p.members):
            if m % 10 == 0:
                ctx.check_cancelled()
                ctx.progress(m / p.members, "ensemble")
            pv = [Pd[k][m] if k in Pd else v for k, v in all_params.items()]

            def f(t, y, pv=pv):
                return np.array([np.broadcast_to(fn(t, *y, *pv), np.shape(t)) for fn in fns], dtype=float)

            y0 = [Id[v][m] if v in Id else p.initial_conditions[v] for v in state]
            sol = self._solve_once(f, y0, p, t_eval)
            if sol.success and sol.y.shape[1] == p.n_points:
                Y[m] = sol.y
            else:
                fails += 1
        ok = ~np.isnan(Y[:, 0, -1])
        if not ok.any():
            raise InputValidationError("all ensemble members failed to integrate")
        res = {"t": t_eval, "members_ok": int(ok.sum()), "members_failed": fails, "states": {}}
        for i, v in enumerate(state):
            yi = Y[ok, i]
            res["states"][v] = {"mean": yi.mean(0), "p05": np.percentile(yi, 5, 0), "p50": np.percentile(yi, 50, 0),
                                "p95": np.percentile(yi, 95, 0), "final_values": yi[:, -1]}
        out = Out(res)
        out.check("all_members_integrated", fails == 0, fails, severity="warning")
        for v in state[:4]:
            s = res["states"][v]
            out.visualizations.append(viz.band(f"Ensemble: {v}", t_eval, s["mean"], s["p05"], s["p95"], name=f"mean {v}"))
        out.uncertainty.append(UncertaintyEstimate(quantity=f"{state[0]}(t_final)", estimate=float(res["states"][state[0]]["mean"][-1]),
                                                   lower=float(res["states"][state[0]]["p05"][-1]), upper=float(res["states"][state[0]]["p95"][-1]),
                                                   level=0.90, kind="ensemble_spread", source="parameter", method="5-95% ensemble percentiles",
                                                   interpretation="Spread induced by the specified input distributions."))
        return out

    # ------------------------------------------------------------------ sweep
    @algorithm("parameter_sweep", inputs=SweepInputs, capabilities=["parameter_sweeps", "factorial_design", "parallel_execution"],
               backend="scipy.integrate.solve_ivp (+ joblib threads)", complexity="O(prod(grid) * steps)")
    def parameter_sweep(self, p: SweepInputs, ctx) -> Out:
        """Full-factorial parameter sweep of an ODE model with per-run summary metrics (final, max, argmax, mean)."""
        state = list(p.initial_conditions)
        empty = [k for k, v in p.grid.items() if len(v) == 0]
        if empty:
            raise InputValidationError(f"grid entries need at least one value: {empty}")
        all_params = {**p.parameters, **{k: v[0] for k, v in p.grid.items() if k not in p.parameters}}
        names = ["t", *state, *all_params]
        if set(p.equations) != set(state):
            raise InputValidationError("equations and initial_conditions must cover the same state variables")
        fns = [compile_numeric(parse_expression(p.equations[v], names), names) for v in state]
        keys = list(p.grid)
        combos = list(itertools.product(*[p.grid[k] for k in keys]))
        if len(combos) > p.max_runs:
            raise InputValidationError(f"grid has {len(combos)} combinations > max_runs={p.max_runs}")
        t_eval = np.linspace(p.t_span[0], p.t_span[1], p.n_points)
        y0 = [p.initial_conditions[v] for v in state]

        def one(combo):
            vals = {**all_params, **dict(zip(keys, combo, strict=True))}
            pv = list(vals.values())

            def f(t, y):
                return np.array([np.broadcast_to(fn(t, *y, *pv), np.shape(t)) for fn in fns], dtype=float)

            sol = integrate.solve_ivp(f, p.t_span, y0, method=p.method, t_eval=t_eval, rtol=1e-6, atol=1e-9)
            row: dict[str, Any] = dict(zip(keys, combo, strict=True))
            row["success"] = bool(sol.success)
            if sol.success and sol.y.shape[1] == len(t_eval):
                for i, v in enumerate(state):
                    yi = sol.y[i]
                    row[f"{v}_final"] = float(yi[-1])
                    row[f"{v}_max"] = float(yi.max())
                    row[f"{v}_t_max"] = float(t_eval[int(yi.argmax())])
                    row[f"{v}_mean"] = float(np.trapezoid(yi, t_eval) / (t_eval[-1] - t_eval[0])) if t_eval[-1] > t_eval[0] else float(yi[0])
            return row

        if p.n_jobs > 1:
            from joblib import Parallel, delayed

            rows = Parallel(n_jobs=p.n_jobs, backend="threading")(delayed(one)(c) for c in combos)
        else:
            rows = []
            for i, c in enumerate(combos):
                if i % 20 == 0:
                    ctx.check_cancelled()
                    ctx.progress(i / len(combos), "sweep")
                rows.append(one(c))
        cols = list(rows[0].keys())
        for r in rows:
            for c in cols:
                r.setdefault(c, None)
        out = Out({"n_runs": len(rows), "parameters_swept": keys, "columns": cols, "rows": rows,
                   "failed_runs": sum(not r["success"] for r in rows)})
        out.check("all_runs_succeeded", all(r["success"] for r in rows), severity="warning")
        metric = f"{state[0]}_final"
        if len(keys) == 1:
            out.visualizations.append(viz.line(f"{metric} vs {keys[0]}", p.grid[keys[0]], {metric: [r.get(metric) for r in rows]},
                                               keys[0], metric, mode="lines+markers"))
        elif len(keys) == 2:
            a, b = p.grid[keys[0]], p.grid[keys[1]]
            Z = np.array([r.get(metric) if r.get(metric) is not None else np.nan for r in rows], dtype=float).reshape(len(a), len(b))
            out.visualizations.append(viz.heatmap(f"{metric}", Z.T.tolist(), x=a, y=b, colorscale="Viridis"))
        out.visualizations.append(viz.table("Sweep results", cols, [[r[c] for c in cols] for r in rows]))
        return out

    # ------------------------------------------------------------------ hybrid
    @algorithm("hybrid_simulation", inputs=HybridInputs, capabilities=["hybrid_simulation", "discrete_continuous",
               "state_events", "scheduled_events"], backend="scipy.integrate.solve_ivp + event scheduler",
               complexity="O(events * segment steps)", assumptions=["Discrete updates are instantaneous state resets"])
    def hybrid_simulation(self, p: HybridInputs, ctx) -> Out:
        """Hybrid simulation: ODE flow interrupted by scheduled, periodic and state-triggered discrete updates (e.g. dosing, resets)."""
        state = list(p.initial_conditions)
        if set(p.equations) != set(state):
            raise InputValidationError("equations and initial_conditions must cover the same state variables")
        f = ode_rhs(p.equations, state, p.parameters)
        names = ["t", *state, *p.parameters]
        pv = list(p.parameters.values())
        t0, t1 = p.t_span
        timed: list[tuple[float, int]] = []
        for i, ev in enumerate(p.events):
            unknown = set(ev.updates) - set(state)
            if unknown:
                raise InputValidationError(f"event updates unknown states: {sorted(unknown)}")
            if ev.time is not None:
                if t0 <= ev.time <= t1:
                    timed.append((ev.time, i))
            elif ev.period is not None:
                start = ev.start if ev.start is not None else t0
                end = min(ev.end if ev.end is not None else t1, t1)
                k = 0
                while start + k * ev.period <= end + 1e-12:
                    timed.append((start + k * ev.period, i))
                    k += 1
                    if len(timed) > p.max_events:
                        raise InputValidationError("too many scheduled events")
        timed.sort()
        upd = [_compile(ev.updates, names) for ev in p.events]
        cond_idx = [i for i, ev in enumerate(p.events) if ev.condition is not None]
        conds = []
        for i in cond_idx:
            fn = compile_numeric(parse_expression(p.events[i].condition, names), names)

            def g(t, y, fn=fn):
                return float(fn(t, *y, *pv))

            g.terminal = True
            g.direction = p.events[i].direction
            conds.append(g)

        def apply(i, t, y):
            new = y.copy()
            for v, fn in upd[i].items():
                new[state.index(v)] = float(fn(t, *y, *pv))
            return new

        y = np.array([p.initial_conditions[v] for v in state], dtype=float)
        t = t0
        T, Y, log = [t0], [y.copy()], []
        k = 0
        n_ev = 0
        while t < t1 and n_ev <= p.max_events:
            ctx.check_cancelled()
            while k < len(timed) and timed[k][0] <= t + 1e-12:
                i = timed[k][1]
                before = y.copy()
                y = apply(i, t, y)
                log.append({"t": t, "event": p.events[i].name or f"event{i}", "before": dict(zip(state, before.tolist(), strict=True)),
                            "after": dict(zip(state, y.tolist(), strict=True))})
                T.append(t)
                Y.append(y.copy())
                k += 1
                n_ev += 1
            t_next = timed[k][0] if k < len(timed) else t1
            if t_next <= t:
                t_next = t1
            sol = integrate.solve_ivp(f, (t, t_next), y, method="LSODA", events=conds or None, rtol=p.rtol, atol=p.rtol * 1e-2,
                                      max_step=(t_next - t) / 10 if t_next > t else np.inf)
            T.extend(sol.t[1:].tolist())
            Y.extend(sol.y[:, 1:].T.tolist())
            y = sol.y[:, -1].copy()
            t = float(sol.t[-1])
            if sol.status == 1:
                for ci, te in enumerate(sol.t_events):
                    if len(te):
                        i = cond_idx[ci]
                        before = y.copy()
                        y = apply(i, t, y)
                        log.append({"t": t, "event": p.events[i].name or f"event{i}", "before": dict(zip(state, before.tolist(), strict=True)),
                                    "after": dict(zip(state, y.tolist(), strict=True))})
                        T.append(t)
                        Y.append(y.copy())
                        n_ev += 1
                        break
                # nudge forward to avoid re-triggering at the same instant
                if t < t1:
                    nudge = min(1e-9 * max(1.0, abs(t)), t1 - t)
                    sol2 = integrate.solve_ivp(f, (t, t + nudge), y, method="LSODA")
                    y, t = sol2.y[:, -1].copy(), float(sol2.t[-1])
            elif sol.status < 0:
                raise InputValidationError(f"integration failed: {sol.message}")
        T = np.array(T)
        Y = np.array(Y)
        out = Out({"t": T, "y": {v: Y[:, i] for i, v in enumerate(state)}, "event_log": log[:10_000], "n_events": n_ev,
                   "t_end": float(T[-1])})
        out.check("event_budget_respected", n_ev <= p.max_events, n_ev, severity="warning")
        out.check("finite_solution", bool(np.all(np.isfinite(Y))))
        tg = np.linspace(t0, t1, p.n_points)
        _, uniq = np.unique(T, return_index=True)
        out.visualizations.append(viz.line("Hybrid trajectory", T[: 20_000].tolist(), {v: Y[: 20_000, i] for i, v in enumerate(state)}, "t", "state"))
        out.outputs["resampled"] = {"t": tg, "y": {v: np.interp(tg, T[uniq], Y[uniq, i]) for i, v in enumerate(state)},
                                    "note": "linear interpolation; discontinuities at events are smoothed in this view"}
        return out

    # ------------------------------------------------------------------ co-simulation
    @algorithm("co_simulation", inputs=CoSimInputs, capabilities=["co_simulation", "master_algorithm", "coupled_models"],
               backend="fixed-step Jacobi / Gauss-Seidel master + scipy subsolvers", complexity="O((T/H) * substeps)",
               assumptions=["Coupling variables held constant over each macro step (zero-order hold)"],
               references=["Gomes et al. 2018, Co-simulation: a survey, ACM Comput. Surv. 51(3)"])
    def co_simulation(self, p: CoSimInputs, ctx) -> Out:
        """Co-simulate two coupled ODE subsystems with a fixed-step master algorithm and compare to the monolithic solution."""
        sa, sb = list(p.model_a.initial_conditions), list(p.model_b.initial_conditions)
        if set(sa) & set(sb):
            raise InputValidationError("subsystem state names must be distinct")
        if set(p.model_a.equations) != set(sa) or set(p.model_b.equations) != set(sb):
            raise InputValidationError("each subsystem needs one equation per state")
        names = ["t", *sa, *sb, *p.parameters]
        fa = [compile_numeric(parse_expression(p.model_a.equations[v], names), names) for v in sa]
        fb = [compile_numeric(parse_expression(p.model_b.equations[v], names), names) for v in sb]
        pv = list(p.parameters.values())
        ya0 = np.array([p.model_a.initial_conditions[v] for v in sa], dtype=float)
        yb0 = np.array([p.model_b.initial_conditions[v] for v in sb], dtype=float)
        t0, t1 = p.t_span
        if t1 <= t0:
            raise InputValidationError("t_span must be increasing")

        def mono(t, y):
            a, b = y[: len(sa)], y[len(sa):]
            return np.array([fn(t, *a, *b, *pv) for fn in fa + fb], dtype=float)

        ref = integrate.solve_ivp(mono, p.t_span, np.concatenate([ya0, yb0]), method="DOP853", rtol=1e-11, atol=1e-12, dense_output=True)

        def cosim(H):
            n = int(np.ceil((t1 - t0) / H - 1e-9))
            if n > 200_000:
                raise InputValidationError("too many macro steps")
            ts = t0 + H * np.arange(n + 1)
            ts[-1] = t1
            ya, yb = ya0.copy(), yb0.copy()
            hist = [np.concatenate([ya, yb])]
            for k in range(n):
                if k % 200 == 0:
                    ctx.check_cancelled()
                ta, tb_ = ts[k], ts[k + 1]
                yb_hold = yb.copy()

                def ra(t, y, yb_hold=yb_hold):
                    return np.array([fn(t, *y, *yb_hold, *pv) for fn in fa], dtype=float)

                ya_new = integrate.solve_ivp(ra, (ta, tb_), ya, rtol=1e-9, atol=1e-11).y[:, -1]
                ya_hold = (ya_new if p.scheme == "gauss_seidel" else ya).copy()

                def rb(t, y, ya_hold=ya_hold):
                    return np.array([fn(t, *ya_hold, *y, *pv) for fn in fb], dtype=float)

                yb = integrate.solve_ivp(rb, (ta, tb_), yb, rtol=1e-9, atol=1e-11).y[:, -1]
                ya = ya_new
                hist.append(np.concatenate([ya, yb]))
            Yc = np.array(hist)
            err = float(np.max(np.abs(Yc - ref.sol(ts).T)))
            return ts, Yc, err

        ts, Yc, err = cosim(p.macro_step)
        allv = sa + sb
        out = Out({"t": ts, "y": {v: Yc[:, i] for i, v in enumerate(allv)}, "scheme": p.scheme, "macro_step": p.macro_step,
                   "max_abs_error_vs_monolithic": err, "monolithic": {"t": ts, "y": {v: ref.sol(ts)[i] for i, v in enumerate(allv)}}})
        out.check("reference_solver_success", ref.success, ref.message)
        if p.convergence_steps:
            hs = sorted(p.convergence_steps, reverse=True)
            errs = [cosim(h)[2] for h in hs]
            ok = [e > 0 for e in errs]
            order = float(np.polyfit(np.log(np.array(hs)[ok]), np.log(np.array(errs)[ok]), 1)[0]) if sum(ok) >= 2 else None
            out.outputs["convergence"] = {"macro_steps": hs, "errors": errs, "observed_order": order,
                                          "expected_order": 1.0, "note": "zero-order-hold coupling is first-order in H"}
            if order is not None:
                out.check("first_order_convergence", order > 0.7, order, severity="warning")
            out.visualizations.append(viz.line("Co-simulation error vs macro step (log-log)", np.log10(hs), {"log10 error": np.log10(np.maximum(errs, 1e-300))},
                                               "log10 H", "log10 max error", mode="lines+markers"))
        series = {f"{v} (co-sim)": Yc[:, i] for i, v in enumerate(allv)}
        series.update({f"{v} (monolithic)": ref.sol(ts)[i] for i, v in enumerate(allv)})
        tt, *ys = downsample(ts, *series.values())
        out.visualizations.append(viz.line("Co-simulation vs monolithic", tt, dict(zip(series, ys, strict=True)), "t", "state"))
        return out
