"""Engine 33 — Stochastic Processes Engine: discrete- and continuous-time Markov chains, Brownian motion, random
walks, Poisson and renewal processes, Ornstein-Uhlenbeck, general SDE integration (Euler-Maruyama / Milstein),
birth-death processes, Gillespie stochastic simulation of reaction networks, M/M/1(/K) and M/M/c queues, and
discrete hidden Markov models (forward-backward, Viterbi, Baum-Welch).
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

import networkx as nx
import numpy as np
import sympy as sp
from pydantic import BaseModel, Field
from scipy import integrate, linalg, stats
from scipy.special import logsumexp

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.core.systems import GraphInput
from ucip.engines._shared import as_array, downsample

MAX_PATH_ELEMENTS = 5_000_000


# ============================================================================ helpers
def _vec(f, *args) -> np.ndarray:
    v = f(*args)
    shape = np.broadcast_shapes(*[np.shape(a) for a in args]) if args else ()
    return np.broadcast_to(np.asarray(v, dtype=float), shape).astype(float)


def _expr(text: str, names: list[str], params: dict[str, float]):
    e = parse_expression(text, [*names, *params])
    e = e.subs({sp.Symbol(k, real=True): sp.Float(v) for k, v in params.items()})
    return e, compile_numeric(e, names)


def _check_budget(n_paths: int, n_steps: int) -> None:
    if n_paths * (n_steps + 1) > MAX_PATH_ELEMENTS:
        raise InputValidationError(f"n_paths * n_steps exceeds {MAX_PATH_ELEMENTS}")


def _stochastic_matrix(P: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise InputValidationError("transition matrix must be square")
    if np.any(P < -tol):
        raise InputValidationError("transition probabilities must be non-negative")
    if not np.allclose(P.sum(1), 1, atol=1e-6):
        raise InputValidationError("rows of the transition matrix must sum to 1")
    return np.clip(P, 0, None) / P.clip(0, None).sum(1, keepdims=True)


def _classes(P: np.ndarray) -> list[dict[str, Any]]:
    n = len(P)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from(zip(*np.nonzero(P > 0), strict=True))
    out = []
    for comp in nx.strongly_connected_components(G):
        comp = sorted(comp)
        cs = set(comp)
        closed = all(v in cs for u in comp for v in G.successors(u))
        # period via BFS levels
        lvl = {comp[0]: 0}
        q = [comp[0]]
        while q:
            u = q.pop()
            for v in G.successors(u):
                if v in cs and v not in lvl:
                    lvl[v] = lvl[u] + 1
                    q.append(v)
        g = 0
        for u in comp:
            for v in G.successors(u):
                if v in cs:
                    g = math.gcd(g, lvl[u] + 1 - lvl[v])
        out.append({"states": comp, "closed": closed, "recurrent": closed, "period": abs(g) if g else None})
    return out


def _stationary_from_generator_like(M: np.ndarray) -> np.ndarray:
    """Solve pi M = 0, sum pi = 1 (M = P - I or Q) by least squares."""
    n = len(M)
    A = np.vstack([M.T, np.ones((1, n))])
    b = np.zeros(n + 1)
    b[-1] = 1
    pi = np.linalg.lstsq(A, b, rcond=None)[0]
    pi = np.clip(pi, 0, None)
    return pi / pi.sum()


def _band_viz(title: str, t: np.ndarray, X: np.ndarray, theory_mean=None, ylabel="value") -> dict:
    mean = X.mean(0)
    lo, hi = np.quantile(X, [0.05, 0.95], axis=0)
    td, md, lod, hid = downsample(t, mean, lo, hi)
    return viz.band(title, td, md, lod, hid, name="mean (5-95% band)")


# ============================================================================ inputs
class DTMCInputs(Inputs):
    transition_matrix: list[list[float]]
    states: list[str] | None = None
    initial_distribution: list[float] | None = None
    n_steps: list[int] = Field([1, 5, 10], max_length=50)
    target_states: list[str] | None = Field(None, description="for expected hitting times")
    simulate_steps: int = Field(10_000, ge=0, le=1_000_000)


class CTMCInputs(Inputs):
    generator: list[list[float]] | None = Field(None, description="Q matrix (rows sum to 0)")
    rates: list[tuple[str, str, float]] | None = Field(None, description="[from, to, rate] transitions")
    states: list[str] | None = None
    initial_distribution: list[float] | None = None
    times: list[float] = Field([0.5, 1.0, 5.0], max_length=200)
    simulate_time: float = Field(1000.0, ge=0, le=1e7)
    max_jumps: int = Field(1_000_000, ge=1, le=5_000_000)


class BMInputs(Inputs):
    kind: Literal["brownian", "geometric"] = "brownian"
    mu: float = 0.0
    sigma: float = Field(1.0, gt=0)
    x0: float = 0.0
    T: float = Field(1.0, gt=0)
    n_steps: int = Field(500, ge=1, le=100_000)
    n_paths: int = Field(2000, ge=1, le=100_000)


class RandomWalkInputs(Inputs):
    kind: Literal["1d", "2d", "graph"] = "1d"
    p_right: float = Field(0.5, ge=0, le=1)
    n_steps: int = Field(1000, ge=1, le=100_000)
    n_walkers: int = Field(2000, ge=1, le=100_000)
    graph: GraphInput | None = None
    start: Any = None
    lazy: bool = False


class PoissonInputs(Inputs):
    rate: float | None = Field(None, gt=0, description="homogeneous rate")
    rate_expression: str | None = Field(None, description="lambda(t) for non-homogeneous process (thinning)")
    parameters: dict[str, float] = {}
    rate_upper_bound: float | None = Field(None, gt=0)
    T: float = Field(10.0, gt=0, le=1e6)
    n_realizations: int = Field(500, ge=1, le=100_000)


class RenewalInputs(Inputs):
    distribution: Literal["exponential", "gamma", "weibull", "lognormal", "uniform"] = "gamma"
    params: dict[str, float] = {"shape": 2.0, "scale": 1.0}
    T: float = Field(100.0, gt=0, le=1e6)
    n_realizations: int = Field(500, ge=1, le=100_000)


class OUInputs(Inputs):
    theta: float = Field(1.0, gt=0)
    mu: float = 0.0
    sigma: float = Field(1.0, gt=0)
    x0: float = 0.0
    T: float = Field(10.0, gt=0)
    n_steps: int = Field(1000, ge=1, le=100_000)
    n_paths: int = Field(1000, ge=1, le=100_000)
    fit_series: list[float] | None = Field(None, description="optional observed series to estimate (theta, mu, sigma)")
    fit_dt: float = Field(1.0, gt=0)


class SDEInputs(Inputs):
    drift: str = Field(..., description="a(x, t)")
    diffusion: str = Field(..., description="b(x, t)")
    parameters: dict[str, float] = {}
    x0: float = 1.0
    T: float = Field(1.0, gt=0)
    n_steps: int = Field(256, ge=1, le=100_000)
    n_paths: int = Field(1000, ge=1, le=100_000)
    scheme: Literal["euler_maruyama", "milstein"] = "milstein"
    interpretation: Literal["ito", "stratonovich"] = Field(
        "ito", description="how the noise term is read; a Stratonovich SDE is converted exactly to the Ito SDE with "
                           "drift a + b db/dx / 2 and then integrated (scalar case)")
    exact_solution: str | None = Field(None, description="optional X(t, W) closed form using symbols t, W, x0 and parameters")
    convergence_check: bool = False
    convergence_levels: int = Field(5, ge=3, le=8)


class BirthDeathInputs(Inputs):
    birth_rate: str = Field("lam", description="lambda_n as expression of n")
    death_rate: str = Field("mu*n", description="mu_n as expression of n")
    parameters: dict[str, float] = {"lam": 5.0, "mu": 1.0}
    n0: int = Field(0, ge=0)
    max_n: int = Field(200, ge=1, le=100_000)
    T: float = Field(50.0, gt=0)
    n_runs: int = Field(200, ge=1, le=10_000)
    n_grid: int = Field(200, ge=10, le=5000)


class Reaction(BaseModel):
    reactants: dict[str, int] = {}
    products: dict[str, int] = {}
    rate: float = Field(..., ge=0)


class GillespieInputs(Inputs):
    reactions: list[Reaction] = Field(..., min_length=1, max_length=200)
    initial: dict[str, int]
    T: float = Field(10.0, gt=0)
    n_runs: int = Field(100, ge=1, le=10_000)
    n_grid: int = Field(200, ge=10, le=5000)
    max_events: int = Field(5_000_000, ge=1, le=50_000_000)
    volume: float = Field(1.0, gt=0, description="system size for deterministic rate-equation comparison")


class QueueInputs(Inputs):
    arrival_rate: float = Field(..., gt=0)
    service_rate: float = Field(..., gt=0)
    servers: int = Field(1, ge=1, le=1000)
    capacity: int | None = Field(None, ge=1, le=5000, description="system capacity K (None = infinite)")
    truncation: int = Field(500, ge=10, le=5000)
    times: list[float] = Field([1.0, 10.0], max_length=100)


class HMMInputs(Inputs):
    mode: Literal["decode", "fit", "sample"] = "decode"
    observations: list[int] | None = None
    transition_matrix: list[list[float]] | None = None
    emission_matrix: list[list[float]] | None = None
    initial_distribution: list[float] | None = None
    n_states: int = Field(2, ge=1, le=50)
    n_symbols: int | None = Field(None, ge=1, le=1000)
    n_iter: int = Field(100, ge=1, le=1000)
    tol: float = Field(1e-6, gt=0)
    n_restarts: int = Field(3, ge=1, le=50)
    sample_length: int = Field(1000, ge=1, le=1_000_000)


# ============================================================================ HMM core
def hmm_forward_backward(obs: np.ndarray, A: np.ndarray, B: np.ndarray, pi: np.ndarray):
    """Scaled forward-backward (Rabiner); returns gamma, xi_sum, loglik. Scaling is equivalent to log-space."""
    T, K = len(obs), len(pi)
    alpha = np.zeros((T, K))
    c = np.zeros(T)
    a = pi * B[:, obs[0]]
    c[0] = a.sum()
    if c[0] <= 0:
        raise InputValidationError("observation sequence has zero probability under the model")
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[:, obs[t]]
        c[t] = a.sum()
        if c[t] <= 0:
            raise InputValidationError("observation sequence has zero probability under the model")
        alpha[t] = a / c[t]
    beta = np.ones((T, K))
    xi = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        bb = B[:, obs[t + 1]] * beta[t + 1]
        beta[t] = (A @ bb) / c[t + 1]
        xi += np.outer(alpha[t], bb) * A / c[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(1, keepdims=True)
    return gamma, xi, float(np.log(c).sum())


def hmm_viterbi(obs: np.ndarray, A: np.ndarray, B: np.ndarray, pi: np.ndarray) -> tuple[np.ndarray, float]:
    with np.errstate(divide="ignore"):
        lA, lB, lp = np.log(A), np.log(B), np.log(pi)
    T, K = len(obs), len(pi)
    d = lp + lB[:, obs[0]]
    bp = np.zeros((T, K), dtype=np.int64)
    for t in range(1, T):
        s = d[:, None] + lA
        bp[t] = np.argmax(s, 0)
        d = s[bp[t], np.arange(K)] + lB[:, obs[t]]
    path = np.zeros(T, dtype=np.int64)
    path[-1] = int(np.argmax(d))
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return path, float(d.max())


def hmm_loglik_logspace(obs: np.ndarray, A: np.ndarray, B: np.ndarray, pi: np.ndarray) -> float:
    with np.errstate(divide="ignore"):
        lA, lB = np.log(A), np.log(B)
        la = np.log(pi) + lB[:, obs[0]]
    for t in range(1, len(obs)):
        la = logsumexp(la[:, None] + lA, axis=0) + lB[:, obs[t]]
    return float(logsumexp(la))


# ============================================================================ engine
class StochasticProcessesEngine(Engine):
    id = "stochastic_processes"
    number = 33
    name = "Stochastic Processes Engine"
    description = ("Markov chains (DTMC/CTMC: classes, stationary laws, absorption, hitting times, transient expm), Brownian "
                   "and geometric Brownian motion, random walks (lattice and graph), homogeneous and non-homogeneous Poisson "
                   "processes, renewal processes, Ornstein-Uhlenbeck (exact discretisation and estimation), general SDEs "
                   "(Euler-Maruyama/Milstein with strong-order check), birth-death processes, Gillespie SSA, Markovian "
                   "queues via CTMC and discrete HMMs (forward-backward, Viterbi, Baum-Welch).")
    subsystem = "probability"
    domains = ["physics", "finance", "biology", "chemistry", "operations research", "epidemiology", "signal processing"]
    primary_packages = ["numpy", "scipy", "sympy", "networkx"]
    optional_packages = ["hmmlearn", "sdeint", "gillespy2", "pomegranate"]
    data_modalities = ["transition matrices", "rate tables", "reaction networks", "symbolic drift/diffusion", "symbol sequences"]
    assumptions = ["Markov property where stated", "Gaussian increments for Brownian-driven models"]
    limitations = ["Dense matrices for Markov chains (<= 2000 states for DTMC, <= 500 for transient CTMC)",
                   "Scalar SDEs only (multi-dimensional SDE systems planned)",
                   "Gillespie direct method only (tau-leaping planned)", "HMMs with discrete emissions only"]
    planned = ["multi-dimensional SDEs and Stratonovich calculus", "tau-leaping and next-reaction method",
               "Gaussian-emission HMMs", "fractional Brownian motion", "Levy and compound Poisson processes", "phase-type distributions"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = "Var[W_t] = sigma^2 t; OU stationary variance sigma^2/(2 theta); Poisson counts mean = variance = lambda T; A -> 0 SSA mean A0 e^{-kt}."

    # ------------------------------------------------------------------ DTMC
    @algorithm("dtmc", inputs=DTMCInputs, capabilities=["markov_chain", "stationary_distribution", "absorption", "hitting_times",
               "communicating_classes"], backend="numpy/scipy + networkx SCC", deterministic=False, complexity="O(n^3)",
               references=["Norris, Markov Chains (1997)", "Kemeny & Snell, Finite Markov Chains (1960)"])
    def dtmc(self, p: DTMCInputs, ctx) -> Out:
        """Discrete-time Markov chain analysis: classes/periods, stationary laws, absorption, hitting times, n-step laws, simulation."""
        P = _stochastic_matrix(as_array(p.transition_matrix, "transition_matrix", 2))
        n = len(P)
        if n > 2000:
            raise InputValidationError("at most 2000 states")
        names = p.states or [str(i) for i in range(n)]
        if len(names) != n:
            raise InputValidationError("states length must match matrix")
        idx = {s: i for i, s in enumerate(names)}
        p0 = np.asarray(p.initial_distribution, float) if p.initial_distribution is not None else np.eye(n)[0]
        if len(p0) != n or abs(p0.sum() - 1) > 1e-6 or np.any(p0 < 0):
            raise InputValidationError("initial_distribution must be a probability vector of length n")
        cls = _classes(P)
        closed = [c for c in cls if c["closed"]]
        transient = sorted(s for c in cls if not c["closed"] for s in c["states"])
        res: dict[str, Any] = {"n_states": n, "classes": [{**c, "states": [names[i] for i in c["states"]]} for c in cls],
                               "irreducible": len(cls) == 1, "transient_states": [names[i] for i in transient]}
        stat = []
        for c in closed:
            S = c["states"]
            pi_c = _stationary_from_generator_like(P[np.ix_(S, S)] - np.eye(len(S)))
            full = np.zeros(n)
            full[S] = pi_c
            stat.append(full)
        res["stationary_distributions"] = [dict(zip(names, s.tolist(), strict=True)) for s in stat]
        out = Out(res)
        for s in stat:
            out.check("stationary_invariant", float(np.max(np.abs(s @ P - s))) < 1e-8)
        if transient:
            T_ = transient
            Q = P[np.ix_(T_, T_)]
            N = np.linalg.inv(np.eye(len(T_)) - Q)
            steps = N.sum(1)
            Babs = np.column_stack([P[np.ix_(T_, c["states"])].sum(1) for c in closed])
            Bc = N @ Babs
            res["absorption"] = {"expected_steps_to_absorption": dict(zip([names[i] for i in T_], steps.tolist(), strict=True)),
                                 "absorption_probabilities": {names[t]: {f"class_{k}": float(Bc[i, k]) for k in range(len(closed))}
                                                              for i, t in enumerate(T_)},
                                 "closed_classes": [[names[i] for i in c["states"]] for c in closed]}
            out.check("absorption_probabilities_sum_to_one", bool(np.allclose(Bc.sum(1), 1)))
        if p.target_states:
            tgt = [idx[s] if s in idx else None for s in p.target_states]
            if None in tgt:
                raise InputValidationError("unknown target state")
            others = [i for i in range(n) if i not in tgt]
            G = nx.DiGraph()
            G.add_nodes_from(range(n))
            G.add_edges_from(zip(*np.nonzero(P > 0), strict=True))
            can = set().union(*[nx.ancestors(G, t) | {t} for t in tgt])
            # expected hitting time finite only if target reached with probability 1
            sure = [i for i in others if i in can]
            h = {names[t]: 0.0 for t in tgt}
            if sure:
                Mx = np.eye(len(sure)) - P[np.ix_(sure, sure)]
                rhs = np.ones(len(sure))
                try:
                    hv = np.linalg.solve(Mx, rhs)
                except np.linalg.LinAlgError:
                    hv = np.full(len(sure), np.inf)
                leak = 1 - P[np.ix_(sure, sure)].sum(1) - P[np.ix_(sure, tgt)].sum(1)
                for i, s in enumerate(sure):
                    h[names[s]] = float(hv[i]) if hv[i] >= 0 and np.all(np.abs(leak) < 1e-12) else float("inf")
                if np.any(np.abs(leak) > 1e-12):
                    out.warnings.append("Some states can avoid the target with positive probability: expected hitting times infinite there.")
            for i in others:
                if i not in can:
                    h[names[i]] = float("inf")
            res["expected_hitting_times"] = h
        res["n_step_distributions"] = {str(k): dict(zip(names, (p0 @ np.linalg.matrix_power(P, k)).tolist(), strict=True)) for k in p.n_steps}
        if p.simulate_steps:
            rng = ctx.rng()
            cum = np.cumsum(P, 1)
            x = int(rng.choice(n, p=p0))
            u = rng.random(p.simulate_steps)
            path = np.empty(p.simulate_steps, dtype=np.int64)
            for k in range(p.simulate_steps):
                x = min(int(np.searchsorted(cum[x], u[k], side="right")), n - 1)
                path[k] = x
            freq = np.bincount(path, minlength=n) / p.simulate_steps
            res["simulation"] = {"empirical_frequencies": dict(zip(names, freq.tolist(), strict=True)), "path_head": [names[i] for i in path[:200]]}
            if len(cls) == 1:
                tv = 0.5 * float(np.abs(freq - stat[0]).sum())
                res["simulation"]["tv_distance_to_stationary"] = tv
                out.check("ergodic_average_close", tv < 0.05 + 5 / math.sqrt(p.simulate_steps), tv, severity="warning")
        out.visualizations.append(viz.heatmap("Transition matrix", P.tolist(), names, names, colorscale="Blues"))
        if stat:
            out.visualizations.append(viz.bar("Stationary distribution (first closed class)", names, stat[0].tolist(), "probability"))
        return out

    # ------------------------------------------------------------------ CTMC
    @algorithm("ctmc", inputs=CTMCInputs, capabilities=["continuous_time_markov_chain", "transient_analysis", "stationary_distribution"],
               backend="scipy.linalg.expm + numpy", deterministic=False, complexity="O(n^3 * len(times))")
    def ctmc(self, p: CTMCInputs, ctx) -> Out:
        """Continuous-time Markov chain: generator validation, transient p(t) = p0 exp(Qt), stationary law, holding times, simulation."""
        if p.generator is not None:
            Q = as_array(p.generator, "generator", 2)
            n = len(Q)
            names = p.states or [str(i) for i in range(n)]
            if len(names) != n:
                raise InputValidationError(f"states has {len(names)} names for {n} states")
        elif p.rates:
            names = p.states or list(dict.fromkeys([r[0] for r in p.rates] + [r[1] for r in p.rates]))
            idx = {s: i for i, s in enumerate(names)}
            n = len(names)
            Q = np.zeros((n, n))
            for a, b, r in p.rates:
                if a not in idx or b not in idx or r < 0 or a == b:
                    raise InputValidationError(f"invalid rate entry {a}->{b}: {r}")
                Q[idx[a], idx[b]] += r
            np.fill_diagonal(Q, -Q.sum(1))
        else:
            raise InputValidationError("give generator or rates")
        if Q.shape[0] != Q.shape[1] or n > 500:
            raise InputValidationError("generator must be square with at most 500 states")
        off = Q - np.diag(np.diag(Q))
        if np.any(off < -1e-12) or not np.allclose(Q.sum(1), 0, atol=1e-8):
            raise InputValidationError("generator must have non-negative off-diagonal entries and zero row sums")
        p0 = np.asarray(p.initial_distribution, float) if p.initial_distribution is not None else np.eye(n)[0]
        if len(p0) != n or abs(p0.sum() - 1) > 1e-6:
            raise InputValidationError("initial_distribution must be a probability vector")
        trans = {}
        for t in p.times:
            if t < 0:
                raise InputValidationError("times must be non-negative")
            trans[str(t)] = (p0 @ linalg.expm(Q * t)).tolist()
        cls = _classes((off > 0).astype(float) + np.eye(n) * 0)
        irreducible = len(cls) == 1
        pi = _stationary_from_generator_like(Q) if irreducible else None
        hold = {names[i]: (float(1 / -Q[i, i]) if Q[i, i] < 0 else float("inf")) for i in range(n)}
        res: dict[str, Any] = {"states": names, "generator": Q, "transient": trans, "irreducible": irreducible,
                               "stationary_distribution": dict(zip(names, pi.tolist(), strict=True)) if pi is not None else None,
                               "mean_holding_times": hold,
                               "embedded_jump_chain": np.where(off.sum(1, keepdims=True) > 0, off / np.maximum(off.sum(1, keepdims=True), 1e-300), np.eye(n))}
        out = Out(res)
        if pi is not None:
            out.check("pi_Q_zero", float(np.max(np.abs(pi @ Q))) < 1e-8)
        if p.simulate_time > 0:
            rng = ctx.rng()
            x = int(rng.choice(n, p=p0))
            t = 0.0
            occ = np.zeros(n)
            jumps = 0
            while t < p.simulate_time and jumps < p.max_jumps:
                q = -Q[x, x]
                if q <= 0:
                    occ[x] += p.simulate_time - t
                    break
                dt = rng.exponential(1 / q)
                occ[x] += min(dt, p.simulate_time - t)
                t += dt
                x = int(rng.choice(n, p=off[x] / q))
                jumps += 1
            occ /= occ.sum()
            res["simulation"] = {"time_average_occupancy": dict(zip(names, occ.tolist(), strict=True)), "jumps": jumps}
            if pi is not None:
                res["simulation"]["tv_distance_to_stationary"] = 0.5 * float(np.abs(occ - pi).sum())
        if len(p.times) > 1:
            ts = sorted(p.times)
            out.visualizations.append(viz.line("Transient probabilities", ts, {names[i]: [trans[str(t)][i] for t in ts] for i in range(min(n, 10))},
                                               "t", "P(X_t = state)", mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ Brownian motion
    @algorithm("brownian_motion", inputs=BMInputs, capabilities=["brownian_motion", "geometric_brownian_motion", "variance_scaling"],
               backend="numpy", deterministic=False, complexity="O(n_paths * n_steps)",
               references=["Karatzas & Shreve, Brownian Motion and Stochastic Calculus"])
    def brownian_motion(self, p: BMInputs, ctx) -> Out:
        """Simulate (drifted) Brownian motion or exact GBM paths and compare moments with theory."""
        _check_budget(p.n_paths, p.n_steps)
        rng = ctx.rng()
        dt = p.T / p.n_steps
        t = np.linspace(0, p.T, p.n_steps + 1)
        dW = rng.normal(0, math.sqrt(dt), (p.n_paths, p.n_steps))
        W = np.concatenate([np.zeros((p.n_paths, 1)), np.cumsum(dW, 1)], 1)
        if p.kind == "brownian":
            X = p.x0 + p.mu * t + p.sigma * W
            m_th, v_th = p.x0 + p.mu * t, p.sigma**2 * t
        else:
            if p.x0 <= 0:
                raise InputValidationError("GBM requires x0 > 0")
            X = p.x0 * np.exp((p.mu - p.sigma**2 / 2) * t + p.sigma * W)
            m_th = p.x0 * np.exp(p.mu * t)
            v_th = p.x0**2 * np.exp(2 * p.mu * t) * (np.exp(p.sigma**2 * t) - 1)
        m_emp, v_emp = X.mean(0), X.var(0, ddof=1)
        slope = float(np.polyfit(t[1:], v_emp[1:], 1)[0]) if p.kind == "brownian" else None
        se_mean = math.sqrt(v_th[-1] / p.n_paths)
        se_var = v_th[-1] * math.sqrt(2 / max(p.n_paths - 1, 1))
        out = Out({"t": downsample(t)[0], "mean_empirical": downsample(m_emp)[0], "mean_theory": downsample(m_th)[0],
                   "variance_empirical": downsample(v_emp)[0], "variance_theory": downsample(v_th)[0],
                   "terminal": {"mean": float(m_emp[-1]), "mean_theory": float(m_th[-1]), "var": float(v_emp[-1]), "var_theory": float(v_th[-1])},
                   "variance_slope": slope, "variance_slope_theory": p.sigma**2 if p.kind == "brownian" else None,
                   "sample_paths": X[: min(10, p.n_paths), :: max(1, p.n_steps // 500)]})
        if p.n_paths >= 30:
            out.check("terminal_mean_matches", abs(m_emp[-1] - m_th[-1]) < 4 * se_mean, [float(m_emp[-1]), float(m_th[-1])])
            if p.kind == "brownian":
                out.check("terminal_variance_matches", abs(v_emp[-1] - v_th[-1]) < 4 * se_var, [float(v_emp[-1]), float(v_th[-1])])
        out.uncertainty.append(UncertaintyEstimate(quantity="terminal_mean", estimate=float(m_emp[-1]), std=se_mean, lower=float(m_emp[-1] - 1.96 * se_mean),
                                                   upper=float(m_emp[-1] + 1.96 * se_mean), level=0.95, kind="confidence_interval", source="numerical",
                                                   method="Monte Carlo standard error"))
        out.visualizations.append(_band_viz("Simulated paths", t, X))
        out.visualizations.append(viz.line("Variance vs time", *downsample(t), {"empirical": downsample(v_emp)[0], "theory": downsample(v_th)[0]}, "t", "Var"))
        return out

    # ------------------------------------------------------------------ random walks
    @algorithm("random_walk", inputs=RandomWalkInputs, capabilities=["random_walk", "mean_squared_displacement", "graph_random_walk"],
               backend="numpy", deterministic=False, complexity="O(n_walkers * n_steps)")
    def random_walk(self, p: RandomWalkInputs, ctx) -> Out:
        """1-D/2-D lattice walks (MSD, return probability) or walks on graphs (occupation vs degree-proportional stationary law, cover time)."""
        rng = ctx.rng()
        _check_budget(p.n_walkers, p.n_steps)
        out = Out({})
        if p.kind in ("1d", "2d"):
            if p.kind == "1d":
                steps = np.where(rng.random((p.n_walkers, p.n_steps)) < p.p_right, 1, -1)
                X = np.cumsum(steps, 1)
                msd = (X.astype(float) ** 2).mean(0)
                drift = 2 * p.p_right - 1
                msd_th = (np.arange(1, p.n_steps + 1) * (1 - drift**2) + (np.arange(1, p.n_steps + 1) * drift) ** 2)
                returned = np.any(X == 0, 1).mean()
                final = X[:, -1]
            else:
                d = rng.integers(0, 4, (p.n_walkers, p.n_steps))
                dx = np.choose(d, [1, -1, 0, 0])
                dy = np.choose(d, [0, 0, 1, -1])
                X, Y = np.cumsum(dx, 1), np.cumsum(dy, 1)
                msd = (X.astype(float) ** 2 + Y**2).mean(0)
                msd_th = np.arange(1, p.n_steps + 1).astype(float)
                returned = np.any((X == 0) & (Y == 0), 1).mean()
                final = X[:, -1]
            k = np.arange(1, p.n_steps + 1)
            slope = float(np.polyfit(np.log(k[9:]), np.log(np.maximum(msd[9:], 1e-12)), 1)[0]) if p.n_steps > 20 else None
            out.outputs.update({"msd": downsample(msd)[0], "msd_theory": downsample(msd_th)[0], "msd_loglog_slope": slope,
                                "fraction_returned_to_origin": float(returned), "final_position_mean": float(final.mean()),
                                "final_position_var": float(final.var())})
            out.check("msd_matches_theory", abs(msd[-1] - msd_th[-1]) < 5 * max(msd_th[-1], 1) * math.sqrt(2 / p.n_walkers) + 1e-9, severity="warning")
            out.visualizations.append(viz.line("Mean squared displacement", *downsample(k.astype(float)), {"empirical": downsample(msd)[0], "theory": downsample(msd_th)[0]},
                                               "step", "MSD"))
            return out
        if p.graph is None:
            raise InputValidationError("graph required for kind='graph'")
        G = p.graph.to_networkx()
        if G.is_directed():
            raise InputValidationError("graph random walk requires an undirected graph")
        nodes = list(G.nodes())
        n = len(nodes)
        if n > 20000:
            raise InputValidationError("graph too large")
        ix = {v: i for i, v in enumerate(nodes)}
        nb = [np.array([ix[w] for w in G[v]], dtype=np.int64) for v in nodes]
        if any(len(a) == 0 for a in nb):
            raise InputValidationError("graph has isolated nodes")
        if p.start is not None:
            s = next((ix[v] for v in nodes if str(v) == str(p.start)), None)
            if s is None:
                raise InputValidationError("start node not in graph")
        else:
            s = 0
        deg = np.array([len(a) for a in nb], float)
        pos = np.full(p.n_walkers, s)
        occ = np.zeros(n)
        visited = np.zeros((p.n_walkers, n), dtype=bool) if p.n_walkers * n <= 5_000_000 else None
        cover = np.full(p.n_walkers, -1)
        if visited is not None:
            visited[np.arange(p.n_walkers), pos] = True
        for k in range(p.n_steps):
            if k % 200 == 0:
                ctx.check_cancelled()
            u = rng.random(p.n_walkers)
            stay = (rng.random(p.n_walkers) < 0.5) if p.lazy else np.zeros(p.n_walkers, bool)
            new = np.array([nb[x][int(u_ * len(nb[x]))] for x, u_ in zip(pos, u, strict=True)])
            pos = np.where(stay, pos, new)
            occ += np.bincount(pos, minlength=n)
            if visited is not None:
                visited[np.arange(p.n_walkers), pos] = True
                newly = (cover < 0) & visited.all(1)
                cover[newly] = k + 1
        occ /= occ.sum()
        pi = deg / deg.sum()
        tv = 0.5 * float(np.abs(occ - pi).sum())
        bip = nx.is_bipartite(G)
        out.outputs.update({"occupation": {str(v): float(occ[i]) for i, v in enumerate(nodes)},
                            "stationary_degree_proportional": {str(v): float(pi[i]) for i, v in enumerate(nodes)},
                            "tv_distance": tv, "connected": nx.is_connected(G), "bipartite": bip,
                            "cover_time_mean": float(cover[cover >= 0].mean()) if visited is not None and np.any(cover >= 0) else None,
                            "fraction_covered": float((cover >= 0).mean()) if visited is not None else None})
        if bip and not p.lazy:
            out.warnings.append("Bipartite graph: the simple walk is periodic; time averages still converge but distributions oscillate (use lazy=True).")
        out.check("occupation_close_to_degree_law", tv < 0.1 or not nx.is_connected(G), tv, severity="warning")
        out.visualizations.append(viz.scatter("Occupation vs degree-proportional law", pi.tolist(), occ.tolist(), xlabel="d_i / 2m", ylabel="occupation"))
        return out

    # ------------------------------------------------------------------ Poisson
    @algorithm("poisson_process", inputs=PoissonInputs, capabilities=["poisson_process", "non_homogeneous_poisson", "thinning"],
               backend="numpy + scipy.integrate", deterministic=False, complexity="O(n_realizations * lambda_max T)",
               references=["Lewis & Shedler 1979 (thinning)"])
    def poisson_process(self, p: PoissonInputs, ctx) -> Out:
        """Homogeneous or non-homogeneous (Lewis-Shedler thinning) Poisson process with count and inter-arrival diagnostics."""
        rng = ctx.rng()
        if (p.rate is None) == (p.rate_expression is None):
            raise InputValidationError("give exactly one of rate or rate_expression")
        if p.rate is not None:
            lam_f = None
            lmax = p.rate
            Lambda = p.rate * p.T
        else:
            _, f = _expr(p.rate_expression, ["t"], p.parameters)
            grid = np.linspace(0, p.T, 2001)
            vals = _vec(f, grid)
            if np.any(vals < 0) or not np.all(np.isfinite(vals)):
                raise InputValidationError("rate function must be finite and non-negative on [0, T]")
            lmax = p.rate_upper_bound or float(vals.max() * 1.1 + 1e-12)
            if vals.max() > lmax:
                raise InputValidationError("rate_upper_bound below the rate function maximum")
            lam_f = f
            Lambda = float(integrate.quad(lambda x: float(_vec(f, np.array(x))), 0, p.T, limit=200)[0])
        if lmax * p.T * p.n_realizations > 2e7:
            raise InputValidationError("expected number of candidate events too large")
        counts, inter, all_times = [], [], []
        for r in range(p.n_realizations):
            if r % 100 == 0:
                ctx.check_cancelled()
            m = rng.poisson(lmax * p.T)
            ts = np.sort(rng.uniform(0, p.T, m))
            if lam_f is not None and m:
                ts = ts[rng.random(m) < _vec(lam_f, ts) / lmax]
            counts.append(len(ts))
            if len(ts) > 1:
                inter.append(np.diff(ts))
            if r < 200:
                all_times.append(ts)
        counts = np.array(counts)
        res: dict[str, Any] = {"expected_count": Lambda, "count_mean": float(counts.mean()), "count_var": float(counts.var(ddof=1)) if len(counts) > 1 else 0.0,
                               "dispersion_index": float(counts.var(ddof=1) / counts.mean()) if counts.mean() > 0 and len(counts) > 1 else None,
                               "lambda_max_used": lmax, "first_realization": all_times[0]}
        out = Out(res)
        se = math.sqrt(max(Lambda, 1e-12) / p.n_realizations)
        out.check("count_mean_matches", abs(counts.mean() - Lambda) < 4 * se + 1e-9, [float(counts.mean()), Lambda])
        # conditional on N(T) = n, the rescaled times Lambda(t_i)/Lambda(T) are iid U(0, 1) (time-rescaling theorem)
        pooled = np.concatenate([ts for ts in all_times if len(ts)]) if any(len(ts) for ts in all_times) else np.array([])
        if len(pooled) >= 5:
            if lam_f is None:
                u = pooled / p.T
            else:
                cum_grid = np.linspace(0, p.T, 4001)
                lam_g = _vec(lam_f, cum_grid)
                cum = np.concatenate([[0.0], np.cumsum((lam_g[1:] + lam_g[:-1]) / 2 * np.diff(cum_grid))])
                u = np.interp(pooled, cum_grid, cum) / cum[-1]
            res["time_rescaling_ks_pvalue"] = float(stats.kstest(u, "uniform").pvalue)
        if p.rate is not None and inter:
            res["interarrival_mean_within_window"] = float(np.concatenate(inter).mean())
        edges = np.linspace(0, p.T, 51)
        h = sum(np.histogram(ts, edges)[0] for ts in all_times) / (len(all_times) * np.diff(edges))
        mid = (edges[1:] + edges[:-1]) / 2
        series = {"empirical intensity": h}
        if lam_f is not None:
            series["lambda(t)"] = _vec(lam_f, mid)
        else:
            series["lambda"] = np.full_like(mid, p.rate)
        out.visualizations.append(viz.line("Intensity", mid, series, "t", "rate"))
        out.visualizations.append(viz.histogram("Counts N(T)", counts.tolist(), 30))
        return out

    # ------------------------------------------------------------------ renewal
    @algorithm("renewal_process", inputs=RenewalInputs, capabilities=["renewal_process", "elementary_renewal_theorem"],
               backend="numpy/scipy.stats", deterministic=False, complexity="O(n_realizations * T / mean)")
    def renewal_process(self, p: RenewalInputs, ctx) -> Out:
        """Renewal counting process with general inter-arrival laws; checks E[N(t)]/t -> 1/mu and Var N(t) ~ sigma^2 t / mu^3."""
        pr = p.params
        try:
            dist = {"exponential": lambda: stats.expon(scale=pr.get("scale", 1.0)),
                    "gamma": lambda: stats.gamma(pr["shape"], scale=pr.get("scale", 1.0)),
                    "weibull": lambda: stats.weibull_min(pr["shape"], scale=pr.get("scale", 1.0)),
                    "lognormal": lambda: stats.lognorm(pr["sigma"], scale=math.exp(pr.get("mu", 0.0))),
                    "uniform": lambda: stats.uniform(pr.get("low", 0.0), pr["high"] - pr.get("low", 0.0))}[p.distribution]()
        except KeyError as exc:
            raise InputValidationError(f"missing distribution parameter {exc}") from None
        if dist.support()[0] < 0:
            raise InputValidationError("inter-arrival distribution must be non-negative")
        mu, var = float(dist.mean()), float(dist.var())
        if not (mu > 0 and np.isfinite(var)):
            raise InputValidationError("inter-arrival mean must be positive and variance finite")
        if p.T / mu * p.n_realizations > 2e7:
            raise InputValidationError("too many expected renewals")
        rng = ctx.rng()
        m = int(p.T / mu * 1.5 + 10 * math.sqrt(p.T / mu * max(var, 1e-12) / mu**2) + 20)
        counts = np.zeros(p.n_realizations, dtype=np.int64)
        for r in range(p.n_realizations):
            if r % 100 == 0:
                ctx.check_cancelled()
            total, c = 0.0, 0
            while True:
                x = dist.rvs(size=m, random_state=rng)
                cs = total + np.cumsum(x)
                k = int(np.searchsorted(cs, p.T, side="right"))
                c += k
                if k < m:
                    break
                total = cs[-1]
            counts[r] = c
        out = Out({"inter_arrival_mean": mu, "inter_arrival_var": var, "count_mean": float(counts.mean()), "count_var": float(counts.var(ddof=1)),
                   "renewal_theorem_mean": p.T / mu, "asymptotic_variance": var * p.T / mu**3,
                   "rate_estimate": float(counts.mean() / p.T), "rate_theory": 1 / mu})
        se = math.sqrt(max(counts.var(ddof=1), 1e-12) / p.n_realizations)
        out.check("elementary_renewal_theorem", abs(counts.mean() - p.T / mu) < 4 * se + 1 + var / mu**2, severity="warning")
        out.assumptions.append("Renewal-theorem comparisons are asymptotic (T >> mean inter-arrival); the O(1) bias is (sigma^2 - mu^2)/(2 mu^2).")
        out.visualizations.append(viz.histogram("N(T)", counts.tolist(), 30))
        return out

    # ------------------------------------------------------------------ OU
    @algorithm("ornstein_uhlenbeck", inputs=OUInputs, capabilities=["ornstein_uhlenbeck", "mean_reversion", "exact_discretization",
               "parameter_estimation"], backend="numpy", deterministic=False, complexity="O(n_paths * n_steps)",
               references=["Uhlenbeck & Ornstein 1930", "Gillespie 1996, PRE 54:2084 (exact updating)"])
    def ornstein_uhlenbeck(self, p: OUInputs, ctx) -> Out:
        """Exact OU simulation dX = theta (mu - X) dt + sigma dW; moments vs theory; optional exact-likelihood (AR(1)) estimation."""
        _check_budget(p.n_paths, p.n_steps)
        rng = ctx.rng()
        dt = p.T / p.n_steps
        a = math.exp(-p.theta * dt)
        s = p.sigma * math.sqrt((1 - a * a) / (2 * p.theta))
        X = np.empty((p.n_paths, p.n_steps + 1))
        X[:, 0] = p.x0
        Z = rng.normal(size=(p.n_paths, p.n_steps))
        for k in range(p.n_steps):
            X[:, k + 1] = p.mu + (X[:, k] - p.mu) * a + s * Z[:, k]
        t = np.linspace(0, p.T, p.n_steps + 1)
        m_th = p.mu + (p.x0 - p.mu) * np.exp(-p.theta * t)
        v_th = p.sigma**2 / (2 * p.theta) * (1 - np.exp(-2 * p.theta * t))
        vs = p.sigma**2 / (2 * p.theta)
        res: dict[str, Any] = {"stationary_variance_theory": vs, "terminal_variance": float(X[:, -1].var(ddof=1)) if p.n_paths > 1 else None, "terminal_mean": float(X[:, -1].mean()),
                               "terminal_mean_theory": float(m_th[-1]), "terminal_variance_theory": float(v_th[-1]),
                               "autocorrelation_time": 1 / p.theta, "t": downsample(t)[0], "mean": downsample(X.mean(0))[0],
                               "variance": downsample(X.var(0))[0]}
        out = Out(res)
        if p.n_paths >= 30:
            out.check("terminal_variance_matches", abs(res["terminal_variance"] - v_th[-1]) < 5 * v_th[-1] * math.sqrt(2 / p.n_paths) + 1e-12)
        if p.fit_series is not None:
            y = as_array(p.fit_series, "fit_series", 1)
            if len(y) < 10:
                raise InputValidationError("fit_series needs >= 10 points")
            x0_, x1_ = y[:-1], y[1:]
            b, c = np.polyfit(x0_, x1_, 1)
            if not 0 < b < 1:
                out.warnings.append(f"AR(1) coefficient {b:.3f} outside (0, 1): series not consistent with a stationary OU process.")
            else:
                th = -math.log(b) / p.fit_dt
                mu_hat = c / (1 - b)
                resid = x1_ - (b * x0_ + c)
                sig = math.sqrt(resid.var(ddof=2) * 2 * th / (1 - b * b))
                res["fit"] = {"theta": th, "mu": mu_hat, "sigma": sig, "ar1_coefficient": float(b), "method": "exact Gaussian likelihood via AR(1) regression"}
        out.visualizations.append(_band_viz("OU paths", t, X))
        return out

    # ------------------------------------------------------------------ SDE
    @algorithm("sde_simulation", inputs=SDEInputs, capabilities=["sde", "euler_maruyama", "milstein", "strong_convergence"],
               backend="numpy + sympy (safe expressions, symbolic b'(x))", deterministic=False, complexity="O(n_paths * n_steps)",
               references=["Kloeden & Platen, Numerical Solution of SDEs (1992)", "Higham 2001, SIAM Review 43:525"],
               assumptions=["Scalar SDE; Ito by default, Stratonovich through the exact drift conversion"])
    def sde_simulation(self, p: SDEInputs, ctx) -> Out:
        """Scalar Ito or Stratonovich SDE via Euler-Maruyama or Milstein, with optional strong-order convergence check."""
        _check_budget(p.n_paths, p.n_steps)
        a_e, a_f = _expr(p.drift, ["x", "t"], p.parameters)
        b_e, b_f = _expr(p.diffusion, ["x", "t"], p.parameters)
        db_e = sp.diff(b_e, sp.Symbol("x", real=True))
        db_f = compile_numeric(db_e, ["x", "t"])
        a_input = a_e
        if p.interpretation == "stratonovich":  # dX = a dt + b o dW  <=>  dX = (a + b b'/2) dt + b dW
            a_e = sp.simplify(a_e + sp.Rational(1, 2) * b_e * db_e)
            a_f = compile_numeric(a_e, ["x", "t"])
        rng = ctx.rng()

        def integrate_paths(dW: np.ndarray, scheme: str, T: float) -> np.ndarray:
            n_paths, n_steps = dW.shape
            dt = T / n_steps
            x = np.full(n_paths, float(p.x0))
            with np.errstate(over="ignore", invalid="ignore"):
                for k in range(n_steps):
                    tk = k * dt
                    tt = np.full(n_paths, tk)
                    b = _vec(b_f, x, tt)
                    x_new = x + _vec(a_f, x, tt) * dt + b * dW[:, k]
                    if scheme == "milstein":
                        x_new += 0.5 * b * _vec(db_f, x, tt) * (dW[:, k] ** 2 - dt)
                    x = x_new
            return x

        dt = p.T / p.n_steps
        dW = rng.normal(0, math.sqrt(dt), (p.n_paths, p.n_steps))
        t = np.linspace(0, p.T, p.n_steps + 1)
        X = np.empty((min(p.n_paths, 2000), p.n_steps + 1))
        # store a subset of full paths for visualisation; terminal values for all
        sub = X.shape[0]
        x = np.full(p.n_paths, float(p.x0))
        X[:, 0] = p.x0
        with np.errstate(over="ignore", invalid="ignore"):
            for k in range(p.n_steps):
                if k % 500 == 0:
                    ctx.check_cancelled()
                tt = np.full(p.n_paths, k * dt)
                b = _vec(b_f, x, tt)
                xn = x + _vec(a_f, x, tt) * dt + b * dW[:, k]
                if p.scheme == "milstein":
                    xn += 0.5 * b * _vec(db_f, x, tt) * (dW[:, k] ** 2 - dt)
                x = xn
                X[:, k + 1] = x[:sub]
        finite = np.isfinite(x)
        res: dict[str, Any] = {"scheme": p.scheme, "interpretation": p.interpretation,
                               "input_drift": str(a_input), "ito_drift": str(a_e), "terminal_mean": float(x[finite].mean()) if finite.any() else None,
                               "terminal_std": float(x[finite].std(ddof=1)) if finite.sum() > 1 else None,
                               "fraction_diverged": float(1 - finite.mean()), "drift": str(a_e), "diffusion": str(b_e),
                               "diffusion_derivative": str(sp.diff(b_e, sp.Symbol("x", real=True)))}
        out = Out(res)
        out.check("no_divergence", finite.all(), float(1 - finite.mean()))
        if p.exact_solution:
            ex_e, ex_f = _expr(p.exact_solution, ["t", "W", "x0"], p.parameters)
            WT = dW.sum(1)
            xe = _vec(ex_f, np.full(p.n_paths, p.T), WT, np.full(p.n_paths, p.x0))
            res["strong_error_vs_exact"] = float(np.mean(np.abs(x - xe)))
            res["weak_error_vs_exact_mean"] = float(abs(x.mean() - xe.mean()))
        if p.convergence_check:
            L = p.convergence_levels
            nfine = 2 ** (L + 2)
            M = min(p.n_paths, 2000)
            dWf = rng.normal(0, math.sqrt(p.T / nfine), (M, nfine))
            if p.exact_solution:
                ref = _vec(ex_f, np.full(M, p.T), dWf.sum(1), np.full(M, p.x0))
                ref_kind = "exact solution"
            else:
                ref = integrate_paths(dWf, "milstein", p.T)
                ref_kind = f"Milstein on {nfine}-step grid"
            errs = {"euler_maruyama": [], "milstein": []}
            dts = []
            for lev in range(1, L + 1):
                ns = 2**lev
                agg = dWf.reshape(M, ns, nfine // ns).sum(2)
                dts.append(p.T / ns)
                for sch in errs:
                    errs[sch].append(float(np.mean(np.abs(integrate_paths(agg, sch, p.T) - ref))))
            orders = {}
            for sch, e in errs.items():
                e_ = np.array(e)
                ok = e_ > 0
                orders[sch] = float(np.polyfit(np.log(np.array(dts)[ok]), np.log(e_[ok]), 1)[0]) if ok.sum() >= 2 else None
            res["convergence"] = {"dt": dts, "strong_errors": errs, "estimated_strong_order": orders, "reference": ref_kind,
                                  "theory": {"euler_maruyama": 0.5, "milstein": 1.0}}
            out.visualizations.append(viz.line("Strong error vs dt (log10)", np.log10(dts), {k: np.log10(np.maximum(v, 1e-300)) for k, v in errs.items()},
                                               "log10 dt", "log10 E|X - X_ref|", mode="lines+markers"))
        out.visualizations.append(_band_viz("SDE paths", t, X[np.all(np.isfinite(X), 1)] if np.any(np.all(np.isfinite(X), 1)) else X[:1]))
        return out

    # ------------------------------------------------------------------ birth-death
    @algorithm("birth_death", inputs=BirthDeathInputs, capabilities=["birth_death_process", "stationary_distribution", "gillespie"],
               backend="numpy (detailed balance + exact simulation)", deterministic=False, complexity="O(max_n + n_runs * events)")
    def birth_death(self, p: BirthDeathInputs, ctx) -> Out:
        """Birth-death chain with state-dependent rates: detailed-balance stationary law, extinction probability and exact simulation."""
        _, lf = _expr(p.birth_rate, ["n"], p.parameters)
        _, mf = _expr(p.death_rate, ["n"], p.parameters)
        ns = np.arange(p.max_n + 1, dtype=float)
        lam = _vec(lf, ns)
        mu = _vec(mf, ns)
        if np.any(lam < 0) or np.any(mu < 0) or not np.all(np.isfinite(lam + mu)):
            raise InputValidationError("rates must be finite and non-negative on 0..max_n")
        lam[-1] = 0.0  # truncation (reflecting at max_n)
        mu[0] = 0.0
        res: dict[str, Any] = {"truncated_at": p.max_n}
        if np.all(mu[1:] > 0):
            logw = np.concatenate([[0.0], np.cumsum(np.log(np.maximum(lam[:-1], 1e-300)) - np.log(mu[1:]))])
            logw[1:][np.cumsum(lam[:-1] <= 0) > 0] = -np.inf
            w = np.exp(logw - logw.max())
            pi = w / w.sum()
            res["stationary_distribution"] = pi
            res["stationary_mean"] = float((ns * pi).sum())
            res["stationary_variance"] = float(((ns - res["stationary_mean"]) ** 2 * pi).sum())
            if pi[-1] > 1e-6:
                res["truncation_warning"] = f"stationary mass {pi[-1]:.2e} at max_n: increase max_n"
        rng = ctx.rng()
        grid = np.linspace(0, p.T, p.n_grid)
        traj = np.zeros((p.n_runs, p.n_grid))
        extinct = 0
        for r in range(p.n_runs):
            if r % 20 == 0:
                ctx.check_cancelled()
            t, x, gi = 0.0, p.n0, 0
            events = 0
            while gi < p.n_grid:
                tot = lam[x] + mu[x]
                dt = rng.exponential(1 / tot) if tot > 0 else np.inf
                while gi < p.n_grid and grid[gi] < t + dt:
                    traj[r, gi] = x
                    gi += 1
                if tot == 0:
                    break
                t += dt
                x = x + 1 if rng.random() < lam[x] / tot else x - 1
                events += 1
                if events > 10_000_000:
                    raise InputValidationError("too many events: reduce T or rates")
            if traj[r, -1] == 0 and lam[0] == 0:
                extinct += 1
        res.update({"t": grid, "mean_trajectory": traj.mean(0), "std_trajectory": traj.std(0), "extinction_fraction_by_T": extinct / p.n_runs})
        if lam[0] == 0 and p.n0 > 0 and np.all(lam[1:-1] > 0):
            # embedded-chain gambler's ruin: P(hit 0 before max_n | n0) = sum_{k>=n0} rho_k / sum_{k>=0} rho_k, rho_k = prod_{i<=k} mu_i/lam_i
            logrho = np.concatenate([[0.0], np.cumsum(np.log(np.maximum(mu[1:-1], 1e-300)) - np.log(lam[1:-1]))])
            w = np.exp(logrho - logrho.max())
            res["extinction_probability_before_max_n"] = float(w[p.n0:].sum() / w.sum())
        out = Out(res)
        if "stationary_mean" in res and p.T > 0 and res["stationary_distribution"][-1] < 1e-6 and lam[0] > 0:
            out.check("late_time_mean_near_stationary", abs(traj[:, -1].mean() - res["stationary_mean"]) < 5 * math.sqrt(res["stationary_variance"] / p.n_runs) + 0.5,
                      [float(traj[:, -1].mean()), res["stationary_mean"]], severity="warning")
        out.visualizations.append(viz.band("Birth-death mean trajectory", grid, traj.mean(0), np.quantile(traj, 0.05, 0), np.quantile(traj, 0.95, 0)))
        if "stationary_distribution" in res:
            k = int(min(p.max_n, np.searchsorted(np.cumsum(res["stationary_distribution"]), 0.9999) + 1))
            out.visualizations.append(viz.bar("Stationary distribution", list(range(k + 1)), res["stationary_distribution"][: k + 1].tolist(), "P(n)"))
        return out

    # ------------------------------------------------------------------ Gillespie
    @algorithm("gillespie_ssa", inputs=GillespieInputs, capabilities=["gillespie", "stochastic_simulation_algorithm", "reaction_networks",
               "chemical_master_equation"], backend="numpy (direct method)", deterministic=False, complexity="O(events * reactions)",
               references=["Gillespie 1977, J. Phys. Chem. 81:2340"], assumptions=["Well-mixed system; mass-action kinetics with combinatorial propensities"])
    def gillespie_ssa(self, p: GillespieInputs, ctx) -> Out:
        """Exact stochastic simulation of a mass-action reaction network; ensemble mean vs deterministic rate equations."""
        species = list(dict.fromkeys([*p.initial, *(s for r in p.reactions for s in (*r.reactants, *r.products))]))
        for s in species:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s):
                raise InputValidationError(f"invalid species name {s!r}")
        si = {s: i for i, s in enumerate(species)}
        S = len(species)
        R = len(p.reactions)
        x0 = np.array([p.initial.get(s, 0) for s in species], dtype=np.int64)
        if np.any(x0 < 0):
            raise InputValidationError("initial counts must be non-negative")
        nu = np.zeros((R, S), dtype=np.int64)
        reac = []
        for j, r in enumerate(p.reactions):
            if any(v < 0 for v in [*r.reactants.values(), *r.products.values()]):
                raise InputValidationError("stoichiometries must be non-negative")
            for s, v in r.reactants.items():
                nu[j, si[s]] -= v
            for s, v in r.products.items():
                nu[j, si[s]] += v
            reac.append([(si[s], v) for s, v in r.reactants.items() if v > 0])
        rates = np.array([r.rate for r in p.reactions])

        def prop(x):
            a = rates.copy()
            for j, rs in enumerate(reac):
                for i, v in rs:
                    c = 1.0
                    for k in range(v):
                        c *= (x[i] - k) / (k + 1)
                    a[j] *= max(c, 0.0)
            return a

        rng = ctx.rng()
        grid = np.linspace(0, p.T, p.n_grid)
        traj = np.zeros((p.n_runs, p.n_grid, S))
        total_events = 0
        for r in range(p.n_runs):
            if r % 10 == 0:
                ctx.check_cancelled()
                ctx.progress(r / p.n_runs, "SSA runs")
            x = x0.copy()
            t, gi = 0.0, 0
            while gi < p.n_grid:
                a = prop(x)
                a0 = a.sum()
                dt = rng.exponential(1 / a0) if a0 > 0 else np.inf
                while gi < p.n_grid and grid[gi] < t + dt:
                    traj[r, gi] = x
                    gi += 1
                if a0 <= 0:
                    break
                t += dt
                j = min(int(np.searchsorted(np.cumsum(a), rng.random() * a0, side="right")), R - 1)
                x = x + nu[j]
                total_events += 1
                if total_events > p.max_events:
                    raise InputValidationError("max_events exceeded: reduce T, n_runs or rates")
        mean = traj.mean(0)
        # deterministic rate equations in concentrations c = x / V (macroscopic rate constants k_det = k * V^(order-1) * prod(v!))
        V = p.volume
        kdet = np.array([rates[j] * V ** (sum(v for _, v in reac[j]) - 1) / np.prod([math.factorial(v) for _, v in reac[j]]) if reac[j] else rates[j] / V
                         for j in range(R)])

        def rhs(_t, c):
            a = kdet.copy()
            for j, rs in enumerate(reac):
                for i, v in rs:
                    a[j] *= max(c[i], 0) ** v
            return a @ nu

        sol = integrate.solve_ivp(rhs, (0, p.T), x0 / V, t_eval=grid, rtol=1e-8, atol=1e-10, method="LSODA")
        det = sol.y.T * V if sol.success else None
        res = {"species": species, "t": grid, "mean": {s: mean[:, i] for s, i in si.items()}, "std": {s: traj.std(0)[:, i] for s, i in si.items()},
               "deterministic": {s: det[:, i] for s, i in si.items()} if det is not None else None, "total_events": total_events,
               "final_distribution_summary": {s: {"mean": float(traj[:, -1, i].mean()), "var": float(traj[:, -1, i].var())} for s, i in si.items()}}
        out = Out(res)
        if det is not None:
            out.outputs["max_relative_deviation_mean_vs_deterministic"] = float(np.max(np.abs(mean - det)) / max(np.max(np.abs(det)), 1e-12))
        out.assumptions.append("Deterministic comparison uses k_det = k V^(order-1) / prod(v_i!) (exact for first-order networks; "
                               "for nonlinear networks it is the large-volume limit).")
        out.visualizations.append(viz.line("SSA ensemble mean vs rate equations", grid,
                                           {**{f"{s} (SSA mean)": mean[:, i] for s, i in list(si.items())[:6]},
                                            **({f"{s} (ODE)": det[:, i] for s, i in list(si.items())[:6]} if det is not None else {})}, "t", "count"))
        return out

    # ------------------------------------------------------------------ queues
    @algorithm("markovian_queue", inputs=QueueInputs, capabilities=["mm1", "mmc", "mm1k", "queueing", "ctmc"],
               backend="scipy.linalg.expm (CTMC) + analytic formulas", complexity="O(K^3)",
               references=["Kleinrock, Queueing Systems Vol. 1 (1975)"])
    def markovian_queue(self, p: QueueInputs, ctx) -> Out:
        """M/M/c(/K) queue as a birth-death CTMC: stationary law, L, Lq, W, Wq (Little), blocking, transient occupancy; analytic cross-check."""
        lam, mu, c = p.arrival_rate, p.service_rate, p.servers
        K = p.capacity if p.capacity is not None else p.truncation
        if p.capacity is None and lam >= c * mu:
            raise InputValidationError("unstable queue (lambda >= c mu) with infinite capacity")
        n = np.arange(K + 1)
        birth = np.where(n < K, lam, 0.0)
        death = np.minimum(n, c) * mu
        logw = np.concatenate([[0.0], np.cumsum(np.log(birth[:-1]) - np.log(death[1:]))])
        pi = np.exp(logw - logw.max())
        pi /= pi.sum()
        L = float((n * pi).sum())
        Lq = float((np.maximum(n - c, 0) * pi).sum())
        block = float(pi[-1]) if p.capacity is not None else 0.0
        lam_eff = lam * (1 - block)
        res: dict[str, Any] = {"rho": lam / (c * mu), "L": L, "Lq": Lq, "W": L / lam_eff, "Wq": Lq / lam_eff, "blocking_probability": block,
                               "P0": float(pi[0]), "stationary_distribution_head": pi[: min(K + 1, 100)]}
        if p.capacity is None:
            a = lam / mu
            rho = a / c
            s = sum(a**k / math.factorial(k) for k in range(c))
            last = a**c / (math.factorial(c) * (1 - rho))
            Pw = last / (s + last)
            Lq_a = Pw * rho / (1 - rho)
            res["analytic"] = {"erlang_c_wait_probability": Pw, "Lq": Lq_a, "L": Lq_a + a, "W": (Lq_a + a) / lam}
            res["truncation_mass"] = float(pi[-1])
        out = Out(res)
        if "analytic" in res:
            out.check("ctmc_matches_analytic_L", abs(L - res["analytic"]["L"]) < 1e-6 * max(1, res["analytic"]["L"]) or pi[-1] > 1e-10,
                      [L, res["analytic"]["L"]])
        if K <= 600 and p.times:
            Q = np.zeros((K + 1, K + 1))
            Q[n[:-1], n[:-1] + 1] = birth[:-1]
            Q[n[1:], n[1:] - 1] = death[1:]
            np.fill_diagonal(Q, -Q.sum(1))
            p0 = np.eye(K + 1)[0]
            res["transient_mean_queue_length"] = {str(t): float((p0 @ linalg.expm(Q * t)) @ n) for t in p.times}
        kk = min(K + 1, 60)
        out.visualizations.append(viz.bar("Stationary number in system", list(range(kk)), pi[:kk].tolist(), "probability"))
        return out

    # ------------------------------------------------------------------ HMM
    @algorithm("hidden_markov_model", inputs=HMMInputs, capabilities=["hmm", "forward_backward", "viterbi", "baum_welch"],
               backend="numpy (scaled forward-backward, log-space Viterbi)", deterministic=False, complexity="O(T K^2) per iteration",
               references=["Rabiner 1989, Proc. IEEE 77:257"])
    def hidden_markov_model(self, p: HMMInputs, ctx) -> Out:
        """Discrete-emission HMM: decode (posteriors, Viterbi, log-likelihood), fit (Baum-Welch with restarts) or sample."""
        rng = ctx.rng()

        def prob_mat(M, name, rows=None):
            A = as_array(M, name, 2)
            if np.any(A < 0) or not np.allclose(A.sum(1), 1, atol=1e-6):
                raise InputValidationError(f"{name} rows must be probability vectors")
            if rows is not None and A.shape[0] != rows:
                raise InputValidationError(f"{name} must have {rows} rows")
            return A / A.sum(1, keepdims=True)

        if p.mode in ("decode", "sample"):
            if p.transition_matrix is None or p.emission_matrix is None:
                raise InputValidationError("transition_matrix and emission_matrix required")
            A = prob_mat(p.transition_matrix, "transition_matrix")
            K = len(A)
            if A.shape[1] != K:
                raise InputValidationError("transition_matrix must be square")
            B = prob_mat(p.emission_matrix, "emission_matrix", K)
            pi = np.asarray(p.initial_distribution, float) if p.initial_distribution is not None else np.full(K, 1 / K)
            if len(pi) != K or abs(pi.sum() - 1) > 1e-6:
                raise InputValidationError("initial_distribution invalid")
            if p.mode == "sample":
                z = np.zeros(p.sample_length, dtype=np.int64)
                o = np.zeros(p.sample_length, dtype=np.int64)
                z[0] = rng.choice(K, p=pi)
                for t in range(p.sample_length):
                    if t:
                        z[t] = rng.choice(K, p=A[z[t - 1]])
                    o[t] = rng.choice(B.shape[1], p=B[z[t]])
                return Out({"states": z, "observations": o})
            obs = np.asarray(p.observations or [], dtype=np.int64)
            if len(obs) == 0 or obs.min() < 0 or obs.max() >= B.shape[1]:
                raise InputValidationError("observations must be symbols 0..M-1")
            if len(obs) > 200_000:
                raise InputValidationError("at most 200000 observations")
            gamma, _, ll = hmm_forward_backward(obs, A, B, pi)
            path, lv = hmm_viterbi(obs, A, B, pi)
            out = Out({"log_likelihood": ll, "posterior_state_probabilities": gamma[:5000], "viterbi_path": path, "viterbi_log_probability": lv,
                       "posterior_decoding": gamma.argmax(1)})
            if len(obs) <= 5000:
                ll2 = hmm_loglik_logspace(obs, A, B, pi)
                out.check("scaled_equals_logspace_likelihood", abs(ll - ll2) < 1e-6 * max(1, abs(ll)), [ll, ll2])
            out.check("viterbi_le_likelihood", lv <= ll + 1e-9)
            out.visualizations.append(viz.line("Posterior state probabilities", list(range(min(len(obs), 2000))),
                                               {f"state {k}": gamma[:2000, k] for k in range(K)}, "t", "P(state)"))
            return out
        obs = np.asarray(p.observations or [], dtype=np.int64)
        if len(obs) < 2 or obs.min() < 0:
            raise InputValidationError("observations required (symbols 0..M-1)")
        if len(obs) > 100_000:
            raise InputValidationError("at most 100000 observations for fitting")
        M = p.n_symbols or int(obs.max()) + 1
        if obs.max() >= M:
            raise InputValidationError("observation symbol >= n_symbols")
        K = p.n_states
        best = None
        for rs in range(p.n_restarts):
            ctx.check_cancelled()
            A = rng.dirichlet(np.full(K, 5.0), K) + np.eye(K) * 0.5
            A /= A.sum(1, keepdims=True)
            B = rng.dirichlet(np.ones(M), K)
            pi = np.full(K, 1 / K)
            lls = []
            for it in range(p.n_iter):
                if it % 10 == 0:
                    ctx.progress((rs + it / p.n_iter) / p.n_restarts, "Baum-Welch")
                gamma, xi, ll = hmm_forward_backward(obs, A, B, pi)
                lls.append(ll)
                pi = gamma[0] + 1e-12
                pi /= pi.sum()
                A = xi + 1e-12
                A /= A.sum(1, keepdims=True)
                B = np.zeros((K, M)) + 1e-12
                np.add.at(B.T, obs, gamma)
                B /= B.sum(1, keepdims=True)
                if it > 0 and abs(lls[-1] - lls[-2]) < p.tol * max(1, abs(lls[-1])):
                    break
            ll_final = hmm_forward_backward(obs, A, B, pi)[2]
            lls.append(ll_final)
            if best is None or ll_final > best["ll"]:
                best = {"ll": ll_final, "A": A, "B": B, "pi": pi, "trace": lls, "restart": rs}
        A, B, pi = best["A"], best["B"], best["pi"]
        path, _ = hmm_viterbi(obs, A, B, pi)
        n_par = K * (K - 1) + K * (M - 1) + (K - 1)
        tr = np.array(best["trace"])
        out = Out({"transition_matrix": A, "emission_matrix": B, "initial_distribution": pi, "log_likelihood": best["ll"],
                   "aic": 2 * n_par - 2 * best["ll"], "bic": n_par * math.log(len(obs)) - 2 * best["ll"],
                   "log_likelihood_trace": tr, "best_restart": best["restart"], "viterbi_path": path})
        out.check("em_monotone", bool(np.all(np.diff(tr) >= -1e-6 * max(1, abs(tr[-1])))))
        out.warnings.append("Hidden-state labels are identifiable only up to permutation; Baum-Welch finds local optima (restarts mitigate).")
        out.visualizations.append(viz.line("Baum-Welch log-likelihood", list(range(len(tr))), {"log L": tr}, "iteration", "log-likelihood"))
        return out


