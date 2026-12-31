"""Engine 21 — Resilience Engine: network robustness to random failures and targeted attacks, percolation, cascading
failure with recovery, redundancy, reliability block diagrams, two-terminal network reliability, lifetime (MTTF)
analysis, dependency/criticality analysis, stress testing and restoration ordering.
"""

from __future__ import annotations

import heapq
import itertools
import math
from typing import Any, Literal

import networkx as nx
import numpy as np
from pydantic import Field
from scipy import integrate, optimize, sparse, special, stats
from scipy.sparse.csgraph import connected_components

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate
from ucip.core.systems import GraphInput
from ucip.engines._shared import build_graph, motter_lai

MAX_SIM_NODES = 20_000


# ============================================================================ helpers
def _resolve(G: nx.Graph, v: Any) -> Any:
    """Match a JSON node id to a graph node (tolerates int/str mismatches)."""
    if v in G:
        return v
    s = str(v)
    for n in G.nodes():
        if str(n) == s:
            return n
    raise InputValidationError(f"node {v!r} not in graph")


def _undirected(G: nx.Graph, out: Out | None = None) -> nx.Graph:
    if G.is_directed():
        if out is not None:
            out.warnings.append("Directed graph treated as undirected (weak connectivity) for this analysis.")
        return G.to_undirected()
    return G


def _giant_frac(G: nx.Graph, n_ref: int) -> float:
    if G.number_of_nodes() == 0:
        return 0.0
    U = G.to_undirected(as_view=True) if G.is_directed() else G
    return max(len(c) for c in nx.connected_components(U)) / n_ref


class _UF:
    def __init__(self, n: int):
        self.p = np.arange(n)
        self.s = np.ones(n, dtype=np.int64)

    def find(self, a: int) -> int:
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a: int, b: int) -> tuple[int, int, int] | None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return None
        sa, sb = self.s[ra], self.s[rb]
        if sa < sb:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.s[ra] = sa + sb
        return int(sa), int(sb), int(sa + sb)


def _index(G: nx.Graph) -> tuple[list, list[list[int]]]:
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    nbrs: list[list[int]] = [[] for _ in nodes]
    for u, v in G.edges():
        if u != v:
            nbrs[idx[u]].append(idx[v])
            nbrs[idx[v]].append(idx[u])
    return nodes, nbrs


def giant_curve_from_order(nbrs: list[list[int]], order: np.ndarray) -> np.ndarray:
    """S[q] = giant-component size after removing the first q nodes of ``order`` (reverse union-find, O(E alpha))."""
    n = len(nbrs)
    uf = _UF(n)
    present = np.zeros(n, dtype=bool)
    giant = 0
    sizes = np.zeros(n + 1, dtype=np.int64)  # sizes[m] = giant after adding m nodes (in reverse order)
    for m, v in enumerate(order[::-1], start=1):
        present[v] = True
        giant = max(giant, 1)
        for w in nbrs[v]:
            if present[w]:
                r = uf.union(v, w)
                if r is not None:
                    giant = max(giant, r[2])
        sizes[m] = giant
    return sizes[::-1].copy()  # index q = number removed


def _degree_adaptive_order(nbrs: list[list[int]], rng) -> np.ndarray:
    n = len(nbrs)
    deg = np.array([len(a) for a in nbrs])
    tie = rng.random(n)
    heap = [(-int(deg[i]), tie[i], i) for i in range(n)]
    heapq.heapify(heap)
    removed = np.zeros(n, dtype=bool)
    order = []
    while heap:
        d, _, v = heapq.heappop(heap)
        if removed[v] or -d != deg[v]:
            continue
        removed[v] = True
        order.append(v)
        for w in nbrs[v]:
            if not removed[w]:
                deg[w] -= 1
                heapq.heappush(heap, (-int(deg[w]), tie[w], w))
    return np.array(order)


def curve_metrics(t: np.ndarray, P: np.ndarray, baseline: float, recovered_level: float = 0.95) -> dict[str, Any]:
    """Resilience-curve metrics: robustness (min), loss (Bruneau triangle area), recovery time, resilience index."""
    t = np.asarray(t, float)
    P = np.asarray(P, float)
    rel = P / baseline if baseline else P
    loss = float(np.trapezoid(np.maximum(baseline - P, 0), t)) if len(t) > 1 else 0.0
    imin = int(np.argmin(rel))
    rec = None
    t_dis = None
    after = np.flatnonzero(rel[imin:] >= recovered_level)
    if rel[imin] < recovered_level:
        t_dis = float(t[int(np.flatnonzero(rel < recovered_level)[0])])
        if len(after):
            rec = float(t[imin + after[0]]) - t_dis
    else:
        rec = 0.0
    horizon = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    return {"robustness_min_performance": float(rel[imin]), "time_of_minimum": float(t[imin]),
            "resilience_loss_area": loss, "resilience_index_area_ratio": float(np.trapezoid(rel, t) / horizon) if horizon else float(rel[0]),
            "disruption_time": t_dis, "recovery_time": rec, "recovery_time_definition": "from first drop below recovered_level to first return above it",
            "final_relative_performance": float(rel[-1]),
            "rapidity": float((rel[-1] - rel[imin]) / (t[-1] - t[imin])) if t[-1] > t[imin] else None}


# ============================================================================ inputs
class AttackInputs(Inputs):
    graph: GraphInput
    strategies: list[Literal["random", "degree", "degree_adaptive", "betweenness", "betweenness_adaptive"]] = [
        "random", "degree_adaptive", "betweenness_adaptive"]
    n_random_runs: int = Field(20, ge=1, le=500)
    recompute_fraction: float = Field(0.01, gt=0, le=0.5, description="adaptive betweenness: recompute after this fraction removed")
    betweenness_samples: int | None = Field(None, ge=10, le=5000, description="pivot sampling for betweenness (None = exact if n <= 300, else 200 pivots)")
    collapse_threshold: float = Field(0.05, gt=0, lt=1)


class PercolationInputs(Inputs):
    graph: GraphInput
    kind: Literal["site", "bond"] = "site"
    n_runs: int = Field(50, ge=1, le=500)
    n_grid: int = Field(101, ge=11, le=1001)


class CascadeRecoveryInputs(Inputs):
    graph: GraphInput
    alpha: float = Field(0.2, ge=0, le=10, description="capacity tolerance: C = (1 + alpha) L0")
    initial_failures: list[Any] | None = None
    attack: Literal["highest_load", "highest_degree", "random"] = "highest_load"
    n_initial: int = Field(1, ge=1, le=1000)
    crews: int = Field(1, ge=1, le=1000)
    repair_time: int = Field(1, ge=1, le=1000)
    priority: Literal["degree", "initial_load", "random", "greedy"] = "degree"
    max_steps: int = Field(1000, ge=1, le=100_000)


class RedundancyInputs(Inputs):
    graph: GraphInput
    critical_pairs: list[tuple[Any, Any]] = Field([], max_length=200)
    exact_connectivity_max_nodes: int = Field(2000, ge=10, le=20_000)


class Block(Spec):
    type: Literal["component", "series", "parallel", "k_out_of_n"] = "component"
    name: str | None = None
    reliability: float | None = Field(None, ge=0, le=1, description="fixed probability of working")
    failure_rate: float | None = Field(None, ge=0, description="exponential lifetime")
    weibull_shape: float | None = Field(None, gt=0)
    weibull_scale: float | None = Field(None, gt=0)
    k: int | None = Field(None, ge=1)
    blocks: list[Block] = []


class RBDInputs(Inputs):
    system: Block
    mission_time: float | None = Field(None, ge=0, description="time at which to evaluate time-dependent components")
    n_monte_carlo: int = Field(20000, ge=0, le=2_000_000)
    curve_points: int = Field(100, ge=10, le=2000)


class NetRelInputs(Inputs):
    graph: GraphInput
    terminals: list[Any] | None = Field(None, description="[s, t] for two-terminal; None = all-terminal")
    edge_reliability: float = Field(0.9, ge=0, le=1)
    edge_reliabilities: list[tuple[Any, Any, float]] = Field([], description="per-edge overrides [u, v, p]")
    method: Literal["auto", "exact", "monte_carlo"] = "auto"
    n_samples: int = Field(20000, ge=100, le=2_000_000)
    exact_max_edges: int = Field(30, ge=1, le=60)


class LifetimeInputs(Inputs):
    times: list[float] = Field(..., min_length=3, max_length=100_000)
    observed: list[bool] | None = Field(None, description="False = right-censored")
    distribution: Literal["exponential", "weibull", "lognormal"] = "weibull"
    n_bootstrap: int = Field(200, ge=0, le=2000)
    confidence: float = Field(0.95, gt=0.5, lt=1)


class DependencyInputs(Inputs):
    graph: GraphInput = Field(..., description="directed edges supplier -> dependent; weight = capacity (max_flow mode)")
    sources: dict[str, float] = Field(..., description="source node -> supply capacity")
    demands: dict[str, float] = Field(..., description="demand node -> demand")
    mode: Literal["reachability", "max_flow"] = "reachability"
    candidates: list[Any] | None = None
    top_k: int = Field(20, ge=1, le=1000)


class StressScenario(Spec):
    name: str
    remove_nodes: list[Any] = []
    remove_edges: list[tuple[Any, Any]] = []
    remove_top_degree_fraction: float = Field(0.0, ge=0, le=1)
    random_node_failure_fraction: float = Field(0.0, ge=0, le=1)
    random_edge_failure_fraction: float = Field(0.0, ge=0, le=1)


class StressInputs(Inputs):
    graph: GraphInput
    scenarios: list[StressScenario] = Field(..., min_length=1, max_length=200)
    sources: list[Any] = []
    demands: dict[str, float] = {}
    replications: int = Field(20, ge=1, le=500)
    efficiency_max_nodes: int = Field(2000, ge=10, le=20_000)


EXACT_MAX_DAMAGED = 12


class RestorationInputs(Inputs):
    graph: GraphInput
    damaged: list[Any] | None = None
    n_damaged_random: int = Field(10, ge=1, le=2000)
    sources: list[Any] = []
    demands: dict[str, float] = {}
    strategies: list[Literal["greedy", "degree", "betweenness", "random", "exact"]] = Field(
        ["greedy", "degree", "random"],
        description="'exact' maximises the area by dynamic programming over restored sets (at most "
                    f"{EXACT_MAX_DAMAGED} damaged nodes); the others are heuristics")
    crews: int = Field(1, ge=1, le=100)
    n_random_runs: int = Field(30, ge=1, le=500)


class IndicatorInputs(Inputs):
    time: list[float] = Field(..., min_length=2)
    performance: list[float] = Field(..., min_length=2)
    baseline: float | None = Field(None, gt=0, description="pre-disruption performance (default: first value)")
    recovered_level: float = Field(0.95, gt=0, le=1.5)


# ============================================================================ RBD helpers
def _comp_rel(b: Block, t: float | None) -> float:
    if b.reliability is not None:
        return b.reliability
    if b.failure_rate is not None:
        if t is None:
            raise InputValidationError(f"component {b.name}: mission_time required for failure_rate")
        return math.exp(-b.failure_rate * t)
    if b.weibull_shape is not None and b.weibull_scale is not None:
        if t is None:
            raise InputValidationError(f"component {b.name}: mission_time required for Weibull")
        return math.exp(-((t / b.weibull_scale) ** b.weibull_shape))
    raise InputValidationError(f"component {b.name}: give reliability, failure_rate or weibull_shape+weibull_scale")


def _k_of_n(ps: list[float], k: int) -> float:
    dp = np.zeros(len(ps) + 1)
    dp[0] = 1.0
    for p in ps:
        dp[1:] = dp[1:] * (1 - p) + dp[:-1] * p
        dp[0] *= 1 - p
    return float(dp[k:].sum())


def _rbd_rel(b: Block, pm: dict[str, float]) -> float:
    if b.type == "component":
        return pm[b.name]
    rs = [_rbd_rel(c, pm) for c in b.blocks]
    if b.type == "series":
        return float(np.prod(rs))
    if b.type == "parallel":
        return float(1 - np.prod([1 - r for r in rs]))
    return _k_of_n(rs, b.k)


def _rbd_struct(b: Block, states: dict[str, np.ndarray]) -> np.ndarray:
    if b.type == "component":
        return states[b.name]
    rs = [_rbd_struct(c, states) for c in b.blocks]
    if b.type == "series":
        return np.logical_and.reduce(rs)
    if b.type == "parallel":
        return np.logical_or.reduce(rs)
    return np.sum(rs, axis=0) >= b.k


def _rbd_validate(b: Block, comps: list[Block], path: str = "system") -> None:
    if b.type == "component":
        if not b.name:
            raise InputValidationError(f"{path}: component needs a name")
        comps.append(b)
        return
    if not b.blocks:
        raise InputValidationError(f"{path}: {b.type} block needs sub-blocks")
    if b.type == "k_out_of_n" and (b.k is None or b.k > len(b.blocks)):
        raise InputValidationError(f"{path}: k_out_of_n needs 1 <= k <= number of sub-blocks")
    for i, c in enumerate(b.blocks):
        _rbd_validate(c, comps, f"{path}.blocks[{i}]")


# ============================================================================ engine
class StructuralChangeStudyInputs(Inputs):
    calibration_seeds: list[int] = Field([0, 1, 2], min_length=1, max_length=4)
    test_seeds: list[int] = Field([100, 101, 102], min_length=1, max_length=4)
    false_alarm_budget_per_day: float = Field(0.05, gt=0, lt=1)
    warning_window: int = Field(10, ge=1, le=30)


class ResilienceEngine(Engine):
    id = "resilience"
    number = 21
    name = "Resilience Engine"
    description = ("Robustness and resilience of networked and engineered systems: random vs targeted attacks with the "
                   "Schneider robustness index, Newman-Ziff percolation thresholds, Motter-Lai cascades with repair-crew "
                   "recovery curves, redundancy (connectivity, k-cores, disjoint paths), reliability block diagrams, exact and "
                   "Monte Carlo network reliability, lifetime/MTTF fitting with censoring, dependency criticality, scenario "
                   "stress tests, restoration ordering and resilience-curve indicators.")
    subsystem = "complex-systems"
    domains = ["infrastructure", "power grids", "water networks", "supply chains", "telecommunications", "reliability engineering"]
    primary_packages = ["networkx", "numpy", "scipy"]
    optional_packages = ["wntr", "pandapower", "reliability", "lifelines", "networkit"]
    data_modalities = ["graphs", "reliability block diagrams", "failure-time data", "performance time series"]
    assumptions = ["Topological performance proxies (giant component, reachability) unless max-flow capacities are given",
                   "Component failures independent in reliability computations unless shared components are declared"]
    limitations = ["No physics-based flow models (AC power flow, hydraulics); wntr/pandapower adapters are planned.",
                   "Adaptive betweenness attacks are O(n m) per recomputation and limited to moderate graph sizes.",
                   "Exact network reliability is exponential (factoring) and restricted to small graphs; larger graphs use Monte Carlo."]
    planned = ["wntr hydraulic resilience adapter", "pandapower N-1 contingency adapter", "common-cause failure models",
               "fault-tree analysis with minimal cut sets", "interdependent restoration scheduling (MILP)"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Barabasi-Albert graph more fragile under adaptive degree attack than random failure (R_targeted << R_random); "
                 "analytic series/parallel/k-out-of-n reliability and MTTF; ER site percolation threshold <k>^-1.")

    # ------------------------------------------------------------------ attack robustness
    @algorithm("attack_robustness", inputs=AttackInputs, capabilities=["robustness", "targeted_attack", "random_failure", "robustness_index"],
               backend="numpy reverse union-find + networkx betweenness", deterministic=False,
               complexity="O(runs * m alpha(n)); adaptive betweenness O((1/recompute_fraction) * n m)",
               references=["Albert, Jeong & Barabasi 2000, Nature 406:378", "Schneider et al. 2011, PNAS 108:3838"])
    def attack_robustness(self, p: AttackInputs, ctx) -> Out:
        """Giant-component curves S(q) under random failures and (adaptive) targeted attacks with robustness index R."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        out = Out({})
        U = _undirected(G, out)
        nodes, nbrs = _index(U)
        n = len(nodes)
        rng = ctx.rng()
        q = np.arange(n + 1) / n
        curves: dict[str, Any] = {}
        summary = {}
        for si, strat in enumerate(p.strategies):
            ctx.check_cancelled()
            ctx.progress(si / len(p.strategies), strat)
            if strat == "random":
                runs = np.array([giant_curve_from_order(nbrs, rng.permutation(n)) for _ in range(p.n_random_runs)]) / n
                S, sd = runs.mean(0), runs.std(0)
                Rs = runs[:, 1:].mean(1)
                curves[strat] = {"mean": S, "std": sd}
                R = float(Rs.mean())
                summary[strat] = {"R": R, "R_std": float(Rs.std(ddof=1)) if len(Rs) > 1 else 0.0}
                if len(Rs) > 1:
                    out.uncertainty.append(UncertaintyEstimate(quantity="R_random", estimate=R, std=float(Rs.std(ddof=1)),
                                                               kind="ensemble_spread", source="aleatoric", method=f"{p.n_random_runs} random removal orders"))
            else:
                if strat == "degree":
                    deg = np.array([len(a) for a in nbrs], float)
                    order = np.lexsort((rng.random(n), -deg))
                elif strat == "degree_adaptive":
                    order = _degree_adaptive_order(nbrs, rng)
                else:
                    if n > 5000:
                        raise InputValidationError("betweenness attacks limited to 5000 nodes")
                    k = p.betweenness_samples if p.betweenness_samples is not None else (None if n <= 300 else 200)
                    seed = int(rng.integers(0, 2**31 - 1))
                    if strat == "betweenness":
                        b = nx.betweenness_centrality(U, k=min(k, n) if k else None, seed=seed)
                        bv = np.array([b[v] for v in nodes])
                        order = np.lexsort((rng.random(n), -bv))
                        if k:
                            out.warnings.append(f"Betweenness approximated with {k} sampled pivots.")
                    else:
                        H = U.copy()
                        step = max(1, int(round(p.recompute_fraction * n)))
                        pos = {v: i for i, v in enumerate(nodes)}
                        order_l: list[int] = []
                        while H.number_of_nodes():
                            ctx.check_cancelled()
                            kk = min(k, H.number_of_nodes()) if k else None
                            b = nx.betweenness_centrality(H, k=kk, seed=seed)
                            if max(b.values()) <= 0:
                                rest = sorted(H.nodes(), key=lambda v: (-H.degree(v), pos[v]))
                                order_l.extend(pos[v] for v in rest)
                                break
                            top = sorted(b, key=lambda v: (-b[v], pos[v]))[:step]
                            order_l.extend(pos[v] for v in top)
                            H.remove_nodes_from(top)
                        order = np.array(order_l)
                        if k:
                            out.warnings.append(f"Betweenness approximated with {k} sampled pivots.")
                S = giant_curve_from_order(nbrs, order) / n
                curves[strat] = {"mean": S, "removal_order_head": [nodes[i] for i in order[:50]]}
                summary[strat] = {"R": float(S[1:].mean())}
            Sm = curves[strat]["mean"]
            below = np.flatnonzero(Sm < p.collapse_threshold)
            summary[strat]["collapse_fraction"] = float(q[below[0]]) if len(below) else None
        out.outputs.update({"n_nodes": n, "fraction_removed": q, "giant_component_curves": curves, "summary": summary,
                            "R_definition": "R = (1/N) sum_{Q=1..N} s(Q), s = giant-component fraction after removing Q nodes (max 0.5)"})
        if "random" in summary:
            for s_ in summary:
                if s_ != "random":
                    summary[s_]["R_ratio_vs_random"] = summary[s_]["R"] / summary["random"]["R"] if summary["random"]["R"] else None
        for v in summary.values():
            out.check("R_in_range", 0 <= v["R"] <= 0.5 + 1e-12, v["R"])
        qd = q if n <= 2000 else q[:: n // 2000 + 1]
        step_ = 1 if n <= 2000 else n // 2000 + 1
        out.visualizations.append(viz.line("Giant component under node removal", qd, {k: v["mean"][::step_] for k, v in curves.items()},
                                           "fraction removed q", "S(q)"))
        out.visualizations.append(viz.bar("Robustness index R", list(summary), [v["R"] for v in summary.values()], "R"))
        return out

    # ------------------------------------------------------------------ percolation
    @algorithm("percolation_threshold", inputs=PercolationInputs, capabilities=["percolation", "critical_threshold", "phase_transition"],
               backend="numpy (Newman-Ziff union-find)", deterministic=False, complexity="O(runs * (n + m) alpha)",
               references=["Newman & Ziff 2000, PRL 85:4104", "Molloy & Reed 1995; Cohen et al. 2000, PRL 85:4626"])
    def percolation_threshold(self, p: PercolationInputs, ctx) -> Out:
        """Site/bond percolation curves (giant component and mean finite-cluster size) and threshold estimate vs Molloy-Reed theory."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        out = Out({})
        U = _undirected(G, out)
        nodes, nbrs = _index(U)
        n = len(nodes)
        edges = np.array([(a, b) for a in range(n) for b in nbrs[a] if a < b], dtype=np.int64).reshape(-1, 2)
        m = len(edges)
        if m == 0:
            raise InputValidationError("graph has no edges")
        rng = ctx.rng()
        total = n if p.kind == "site" else m
        grid = np.linspace(0, 1, p.n_grid)
        gidx = np.round(grid * total).astype(int)
        S_runs, chi_runs = [], []
        for r in range(p.n_runs):
            if r % 5 == 0:
                ctx.check_cancelled()
                ctx.progress(r / p.n_runs, "percolation runs")
            uf = _UF(n)
            giant = 0
            sumsq = 0
            Sk = np.zeros(total + 1)
            Ck = np.zeros(total + 1)
            if p.kind == "site":
                present = np.zeros(n, dtype=bool)
                for k, v in enumerate(rng.permutation(n), start=1):
                    present[v] = True
                    sumsq += 1
                    giant = max(giant, 1)
                    for w in nbrs[v]:
                        if present[w]:
                            res = uf.union(v, w)
                            if res:
                                a, b, c = res
                                sumsq += c * c - a * a - b * b
                                giant = max(giant, c)
                    Sk[k] = giant
                    Ck[k] = (sumsq - giant**2) / n
            else:
                sumsq = n
                giant = 1
                Sk[0] = 1
                Ck[0] = (n - 1) / n
                for k, e in enumerate(rng.permutation(m), start=1):
                    res = uf.union(int(edges[e, 0]), int(edges[e, 1]))
                    if res:
                        a, b, c = res
                        sumsq += c * c - a * a - b * b
                        giant = max(giant, c)
                    Sk[k] = giant
                    Ck[k] = (sumsq - giant**2) / n
            S_runs.append(Sk[gidx] / n)
            chi_runs.append(Ck[gidx])
        S = np.mean(S_runs, 0)
        chi = np.mean(chi_runs, 0)
        pc_est = float(grid[int(np.argmax(chi))])
        deg = np.array([len(a) for a in nbrs], float)
        k1, k2 = deg.mean(), (deg**2).mean()
        pc_mr = float(k1 / (k2 - k1)) if k2 > k1 else None
        out.outputs.update({"kind": p.kind, "occupation_probability": grid, "giant_fraction_mean": S,
                            "giant_fraction_std": np.std(S_runs, 0), "mean_finite_cluster_size": chi,
                            "threshold_estimate_susceptibility_peak": pc_est, "threshold_molloy_reed": pc_mr,
                            "mean_degree": k1, "second_moment": k2, "n_runs": p.n_runs})
        out.assumptions.append("Molloy-Reed threshold <k>/(<k^2>-<k>) assumes a locally tree-like configuration-model graph.")
        out.check("giant_monotone_in_p", bool(np.all(np.diff(S) >= -1e-12)))
        out.visualizations.append(viz.line(f"{p.kind.title()} percolation", grid, {"S (giant fraction)": S, "chi (scaled)": chi / max(chi.max(), 1e-12)},
                                           "occupation probability", "value"))
        return out

    # ------------------------------------------------------------------ cascade + recovery
    @algorithm("cascade_recovery", inputs=CascadeRecoveryInputs, capabilities=["cascading_failure", "recovery", "resilience_curve",
               "repair_crews"], backend="networkx (Motter-Lai) + discrete-time repair", deterministic=False,
               complexity="O(rounds * n m) cascade + O(steps * crews * (n + m)) recovery",
               references=["Motter & Lai 2002, PRE 66:065102", "Bruneau et al. 2003, Earthquake Spectra 19:733"],
               assumptions=["Repaired nodes return with original capacity; no re-cascade during recovery"])
    def cascade_recovery(self, p: CascadeRecoveryInputs, ctx) -> Out:
        """Motter-Lai overload cascade followed by repair-crew recovery; resilience triangle and recovery-time metrics."""
        G = build_graph(p.graph, max_nodes=3000)
        out = Out({})
        U = _undirected(G, out)
        rng = ctx.rng()
        load0 = nx.betweenness_centrality(U, normalized=False)
        if p.initial_failures:
            init = [_resolve(U, v) for v in p.initial_failures]
        elif p.attack == "highest_load":
            init = sorted(U, key=lambda v: -load0[v])[: p.n_initial]
        elif p.attack == "highest_degree":
            init = sorted(U, key=lambda v: -U.degree(v))[: p.n_initial]
        else:
            nl = list(U)
            init = [nl[i] for i in rng.choice(len(nl), min(p.n_initial, len(nl)), replace=False)]
        cas = motter_lai(U, p.alpha, init, ctx)
        H = cas["remaining_graph"]
        n = U.number_of_nodes()
        g0 = _giant_frac(U, n)
        failed = [v for v in U if v not in H]
        perf = [1.0, _giant_frac(H, n) / g0 if H.number_of_nodes() else 0.0]
        t = [0, 0]
        if p.priority == "degree":
            queue = sorted(failed, key=lambda v: -U.degree(v))
        elif p.priority == "initial_load":
            queue = sorted(failed, key=lambda v: -load0[v])
        elif p.priority == "random":
            queue = [failed[i] for i in rng.permutation(len(failed))]
        else:
            queue = list(failed)
        in_repair: list[tuple[int, Any]] = []
        step = 0
        repaired_order = []
        Hc = H.copy()
        while (queue or in_repair) and step < p.max_steps:
            ctx.check_cancelled()
            while len(in_repair) < p.crews and queue:
                if p.priority == "greedy":
                    best, bv = None, -1.0
                    for v in queue:
                        Ht = Hc.copy()
                        Ht.add_node(v)
                        Ht.add_edges_from((v, w) for w in U[v] if w in Ht)
                        val = _giant_frac(Ht, n)
                        if val > bv:
                            best, bv = v, val
                    queue.remove(best)
                    v = best
                else:
                    v = queue.pop(0)
                in_repair.append((step + p.repair_time, v))
            step += 1
            done = [v for (tt, v) in in_repair if tt <= step]
            in_repair = [(tt, v) for (tt, v) in in_repair if tt > step]
            for v in done:
                Hc.add_node(v)
                Hc.add_edges_from((v, w) for w in U[v] if w in Hc)
                repaired_order.append(v)
            t.append(step)
            perf.append(_giant_frac(Hc, n) / g0)
        tt_ = np.array(t, float)
        P = np.array(perf)
        met = curve_metrics(tt_, P, 1.0)
        out.outputs.update({"initial_failures": init, "cascade": {k: v for k, v in cas.items() if k != "remaining_graph"},
                            "cascade_failed_nodes": failed, "n_failed": len(failed), "time": tt_, "performance": P,
                            "repair_order": repaired_order, "metrics": met, "performance_definition": "giant component relative to pre-event"})
        out.check("fully_restored", P[-1] >= 1 - 1e-12 or step >= p.max_steps, float(P[-1]), severity="warning")
        out.visualizations.append(viz.line("Resilience curve", tt_, {"performance": P}, "time step", "relative giant component", mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ redundancy
    @algorithm("redundancy_analysis", inputs=RedundancyInputs, capabilities=["redundancy", "connectivity", "k_core", "disjoint_paths",
               "articulation_points"], backend="networkx", complexity="node connectivity O(n^1.5 m) for exact; k-core O(m)")
    def redundancy_analysis(self, p: RedundancyInputs, ctx) -> Out:
        """Node/edge connectivity, articulation points, bridges, k-core decomposition, algebraic connectivity and disjoint paths."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        out = Out({})
        U = _undirected(G, out)
        U = nx.Graph(U)
        U.remove_edges_from(nx.selfloop_edges(U))
        n = U.number_of_nodes()
        res: dict[str, Any] = {"n_nodes": n, "n_edges": U.number_of_edges(), "connected": nx.is_connected(U)}
        art = list(nx.articulation_points(U))
        br = list(nx.bridges(U))
        res.update({"articulation_points": art, "articulation_fraction": len(art) / n, "bridges": [list(e) for e in br],
                    "bridge_fraction": len(br) / max(U.number_of_edges(), 1)})
        core = nx.core_number(U)
        res["core_number"] = {str(k): v for k, v in core.items()}
        res["max_core"] = max(core.values()) if core else 0
        res["max_core_size"] = sum(1 for v in core.values() if v == res["max_core"])
        if n <= p.exact_connectivity_max_nodes:
            res["node_connectivity"] = nx.node_connectivity(U)
            res["edge_connectivity"] = nx.edge_connectivity(U)
            if res["connected"] and n <= 5000 and n > 1:
                L = nx.laplacian_matrix(U).astype(float)
                if n <= 1500:
                    ev = np.linalg.eigvalsh(L.toarray())
                    res["algebraic_connectivity"] = float(ev[1])
                else:
                    res["algebraic_connectivity"] = float(nx.algebraic_connectivity(U, method="lanczos", seed=0))
        else:
            out.warnings.append("Graph too large for exact global connectivity; only local measures computed.")
        pairs = []
        for a, b in p.critical_pairs:
            s, t = _resolve(U, a), _resolve(U, b)
            if s == t:
                raise InputValidationError("critical pair endpoints must differ")
            ed = list(nx.edge_disjoint_paths(U, s, t)) if nx.has_path(U, s, t) else []
            nd = list(nx.node_disjoint_paths(U, s, t)) if nx.has_path(U, s, t) and not U.has_edge(s, t) else None
            pairs.append({"pair": [s, t], "edge_disjoint_paths": len(ed), "node_disjoint_paths": len(nd) if nd is not None else
                          "adjacent (node cut undefined)", "example_edge_disjoint_paths": ed[:5],
                          "min_edge_cut": [list(e) for e in nx.minimum_edge_cut(U, s, t)] if ed else []})
        res["critical_pairs"] = pairs
        out.outputs.update(res)
        if "edge_connectivity" in res:
            out.check("whitney_inequality", res["node_connectivity"] <= res["edge_connectivity"] <= min(d for _, d in U.degree()),
                      [res["node_connectivity"], res["edge_connectivity"]])
        for pr in pairs:
            out.check("menger_edge", len(pr["min_edge_cut"]) == pr["edge_disjoint_paths"], pr["pair"])
        cnt = np.bincount(list(core.values()))
        out.visualizations.append(viz.bar("k-core shell sizes", list(range(len(cnt))), cnt.tolist(), "nodes"))
        return out

    # ------------------------------------------------------------------ RBD
    @algorithm("reliability_block_diagram", inputs=RBDInputs, capabilities=["reliability_block_diagram", "series_parallel",
               "k_out_of_n", "mttf", "birnbaum_importance"], backend="numpy/scipy (exact recursion, enumeration, Monte Carlo)",
               deterministic=False, complexity="tree recursion O(size); shared components exact enumeration O(2^c)",
               references=["Rausand & Hoyland, System Reliability Theory (2004)"])
    def reliability_block_diagram(self, p: RBDInputs, ctx) -> Out:
        """Series/parallel/k-out-of-n RBD reliability, Birnbaum importance, MTTF and Monte Carlo cross-check."""
        comps: list[Block] = []
        _rbd_validate(p.system, comps)
        names = list(dict.fromkeys(c.name for c in comps))
        shared = len(names) < len(comps)
        spec = {}
        for c in comps:
            spec.setdefault(c.name, c)
        timed = any(c.reliability is None for c in spec.values())
        t = p.mission_time

        def system_rel(pm: dict[str, float]) -> float:
            if not shared:
                return _rbd_rel(p.system, pm)
            if len(names) > 20:
                raise InputValidationError("more than 20 distinct components with shared components: exact enumeration too large")
            grid = np.array(np.meshgrid(*[[0, 1]] * len(names), indexing="ij")).reshape(len(names), -1).astype(bool)
            states = {nm: grid[i] for i, nm in enumerate(names)}
            ok = _rbd_struct(p.system, states)
            pr = np.ones(grid.shape[1])
            for i, nm in enumerate(names):
                pr *= np.where(grid[i], pm[nm], 1 - pm[nm])
            return float(pr[ok].sum())

        out = Out({})
        if t is not None or not timed:
            pm = {nm: _comp_rel(spec[nm], t) for nm in names}
            R = system_rel(pm)
            birn = {nm: system_rel({**pm, nm: 1.0}) - system_rel({**pm, nm: 0.0}) for nm in names}
            out.outputs.update({"system_reliability": R, "component_reliability": pm, "birnbaum_importance": birn,
                                "criticality_importance": {nm: birn[nm] * (1 - pm[nm]) / max(1 - R, 1e-300) for nm in names}})
            if p.n_monte_carlo:
                rng = ctx.rng()
                states = {nm: rng.random(p.n_monte_carlo) < pm[nm] for nm in names}
                ok = _rbd_struct(p.system, states)
                est = float(ok.mean())
                se = math.sqrt(max(est * (1 - est), 1e-300) / p.n_monte_carlo)
                out.outputs["monte_carlo"] = {"estimate": est, "std_error": se, "n": p.n_monte_carlo}
                out.uncertainty.append(UncertaintyEstimate(quantity="system_reliability_mc", estimate=est, std=se, lower=est - 1.96 * se,
                                                           upper=est + 1.96 * se, level=0.95, kind="confidence_interval", source="numerical",
                                                           method="Monte Carlo over independent component states"))
                out.check("monte_carlo_agrees", abs(est - R) <= 4 * se + 1e-9, {"exact": R, "mc": est})
        if timed:
            def Rt(tt):
                return system_rel({nm: _comp_rel(spec[nm], tt) for nm in names})

            scales = [1 / c.failure_rate for c in spec.values() if c.failure_rate] + [c.weibull_scale * 1.0 for c in spec.values() if c.weibull_scale]
            if any(c.reliability is not None for c in spec.values()):
                out.warnings.append("Components with fixed reliability are treated as time-independent in R(t); MTTF may be infinite.")
            T = 10 * max(scales) if scales else 1.0
            mttf, err = integrate.quad(Rt, 0, np.inf, limit=200)
            tg = np.linspace(0, T / 3, p.curve_points)
            Rg = np.array([Rt(x) for x in tg])
            out.outputs.update({"mttf": mttf, "mttf_integration_error": err, "reliability_curve": {"t": tg, "R": Rg}})
            out.check("R_t_nonincreasing", bool(np.all(np.diff(Rg) <= 1e-12)))
            out.visualizations.append(viz.line("System reliability R(t)", tg, {"R(t)": Rg}, "t", "R"))
        out.outputs["shared_components"] = shared
        out.assumptions.append("Components fail independently; shared (repeated) components handled by exact enumeration.")
        return out

    # ------------------------------------------------------------------ network reliability
    @algorithm("network_reliability", inputs=NetRelInputs, capabilities=["two_terminal_reliability", "all_terminal_reliability",
               "monte_carlo_reliability"], backend="factoring (exact) | batched scipy.sparse.csgraph Monte Carlo", deterministic=False,
               complexity="exact O(2^m) worst case with pruning; MC O(samples * (n + m))",
               references=["Moskowitz 1958 (factoring)", "Colbourn, The Combinatorics of Network Reliability (1987)"],
               assumptions=["Nodes perfectly reliable; edges fail independently"])
    def network_reliability(self, p: NetRelInputs, ctx) -> Out:
        """Two-terminal (s-t) or all-terminal reliability with independent edge failures: exact factoring or Monte Carlo with CI."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        out = Out({})
        U = nx.Graph(_undirected(G, out))
        U.remove_edges_from(nx.selfloop_edges(U))
        nodes = list(U.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        E = [(idx[u], idx[v]) for u, v in U.edges()]
        pe = {frozenset(e): p.edge_reliability for e in E}
        for u, v, pr in p.edge_reliabilities:
            if not 0 <= pr <= 1:
                raise InputValidationError("edge reliabilities must be in [0, 1]")
            key = frozenset((idx[_resolve(U, u)], idx[_resolve(U, v)]))
            if key not in pe:
                raise InputValidationError(f"edge ({u}, {v}) not in graph")
            pe[key] = pr
        P = np.array([pe[frozenset(e)] for e in E])
        if p.terminals is not None:
            if len(p.terminals) != 2:
                raise InputValidationError("terminals must be [s, t]")
            term = [idx[_resolve(U, x)] for x in p.terminals]
        else:
            term = None
        m = len(E)
        method = p.method if p.method != "auto" else ("exact" if m <= p.exact_max_edges else "monte_carlo")
        res: dict[str, Any] = {"kind": "two-terminal" if term else "all-terminal", "n_edges": m, "method": method}

        def connected(edge_mask: np.ndarray) -> bool:
            A = sparse.coo_matrix((np.ones(int(edge_mask.sum())), (np.array([e[0] for e in E])[edge_mask], np.array([e[1] for e in E])[edge_mask])),
                                  shape=(n, n))
            _, lab = connected_components(A, directed=False)
            if term:
                return lab[term[0]] == lab[term[1]]
            return bool(np.all(lab == lab[0]))

        if method == "exact":
            if m > 60:
                raise InputValidationError("exact method limited to 60 edges")
            calls = [0]

            def factor(up: np.ndarray, undecided: np.ndarray) -> float:
                calls[0] += 1
                if calls[0] > 500_000:
                    raise InputValidationError("exact factoring exceeded 500000 states; use monte_carlo")
                if connected(up):
                    return 1.0
                if not connected(up | undecided):
                    return 0.0
                j = int(np.flatnonzero(undecided)[0])
                und = undecided.copy()
                und[j] = False
                u1 = up.copy()
                u1[j] = True
                return P[j] * factor(u1, und) + (1 - P[j]) * factor(up, und)

            if n == 1 or (term and term[0] == term[1]):
                R = 1.0
            else:
                R = factor(np.zeros(m, bool), np.ones(m, bool))
            res.update({"reliability": R, "factoring_states": calls[0]})
        else:
            rng = ctx.rng()
            B = max(1, min(2000, 2_000_000 // max(n, 1)))
            hits = 0
            done = 0
            ea, eb = np.array([e[0] for e in E], dtype=np.int64), np.array([e[1] for e in E], dtype=np.int64)
            while done < p.n_samples:
                ctx.check_cancelled()
                ctx.progress(done / p.n_samples, "sampling")
                b = min(B, p.n_samples - done)
                up = rng.random((b, m)) < P
                bi, ej = np.nonzero(up)
                A = sparse.coo_matrix((np.ones(len(bi)), (bi * n + ea[ej], bi * n + eb[ej])), shape=(b * n, b * n))
                _, lab = connected_components(A, directed=False)
                lab = lab.reshape(b, n)
                if term:
                    hits += int(np.sum(lab[:, term[0]] == lab[:, term[1]]))
                else:
                    hits += int(np.sum(np.all(lab == lab[:, :1], axis=1)))
                done += b
            est = hits / done
            z = stats.norm.ppf(0.975)
            den = 1 + z**2 / done
            c = (est + z**2 / (2 * done)) / den
            h = z * math.sqrt(est * (1 - est) / done + z**2 / (4 * done**2)) / den
            res.update({"reliability": est, "ci95_wilson": [c - h, c + h], "n_samples": done})
            out.uncertainty.append(UncertaintyEstimate(quantity="reliability", estimate=est, lower=c - h, upper=c + h, level=0.95,
                                                       kind="confidence_interval", source="numerical", method="Wilson interval, Monte Carlo"))
        out.outputs.update(res)
        out.check("probability_in_unit_interval", 0 <= res["reliability"] <= 1)
        return out

    # ------------------------------------------------------------------ lifetime
    @algorithm("lifetime_analysis", inputs=LifetimeInputs, capabilities=["mttf", "weibull_analysis", "censored_data", "kaplan_meier"],
               backend="scipy.optimize (censored MLE) + bootstrap", deterministic=False, complexity="O(n_bootstrap * n)",
               references=["Lawless, Statistical Models and Methods for Lifetime Data (2003)"])
    def lifetime_analysis(self, p: LifetimeInputs, ctx) -> Out:
        """Censored MLE of exponential/Weibull/lognormal lifetimes; MTTF, B10 life, hazard, Kaplan-Meier and bootstrap CIs."""
        t = np.asarray(p.times, float)
        if np.any(~np.isfinite(t)) or np.any(t <= 0):
            raise InputValidationError("times must be positive and finite")
        d = np.ones(len(t), bool) if p.observed is None else np.asarray(p.observed, bool)
        if len(d) != len(t):
            raise InputValidationError("observed must match times")
        if d.sum() < 2:
            raise InputValidationError("need at least two observed failures")

        def fit(tt, dd):
            if p.distribution == "exponential":
                lam = dd.sum() / tt.sum()
                return {"rate": lam}, 1 / lam, (lambda x: np.exp(-lam * x)), -math.log(0.9) / lam
            if p.distribution == "weibull":
                def nll(th):
                    k, lam = np.exp(th)
                    z = tt / lam
                    return -(np.sum(dd * (np.log(k / lam) + (k - 1) * np.log(z))) - np.sum(z**k))
                k0 = 1.2 / np.std(np.log(tt[dd])) if np.std(np.log(tt[dd])) > 0 else 1.0
                r = optimize.minimize(nll, [np.log(k0), np.log(np.mean(tt))], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 4000})
                k, lam = np.exp(r.x)
                return ({"shape": float(k), "scale": float(lam)}, lam * special.gamma(1 + 1 / k), (lambda x: np.exp(-((x / lam) ** k))),
                        lam * (-math.log(0.9)) ** (1 / k))

            def nll(th):
                mu, s = th[0], np.exp(th[1])
                z = (np.log(tt) - mu) / s
                return -(np.sum(dd * (stats.norm.logpdf(z) - np.log(s * tt))) + np.sum((~dd) * stats.norm.logsf(z)))
            lt = np.log(tt[dd])
            r = optimize.minimize(nll, [lt.mean(), np.log(max(lt.std(), 0.05))], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-10})
            mu, s = r.x[0], float(np.exp(r.x[1]))
            return ({"mu": float(mu), "sigma": s}, float(np.exp(mu + s**2 / 2)), (lambda x: stats.norm.sf((np.log(np.maximum(x, 1e-300)) - mu) / s)),
                    float(np.exp(mu + s * stats.norm.ppf(0.1))))

        params, mttf, Rf, b10 = fit(t, d)
        rng = ctx.rng()
        boots = []
        for b in range(p.n_bootstrap):
            if b % 20 == 0:
                ctx.check_cancelled()
            i = rng.integers(0, len(t), len(t))
            if d[i].sum() < 2:
                continue
            boots.append(fit(t[i], d[i])[1])
        out = Out({"distribution": p.distribution, "parameters": params, "mttf": float(mttf), "b10_life": float(b10),
                   "n": len(t), "n_failures": int(d.sum()), "n_censored": int((~d).sum())})
        a = (1 - p.confidence) / 2
        if p.distribution == "exponential" and d.all():
            lo, hi = 2 * t.sum() / stats.chi2.ppf(1 - a, 2 * len(t)), 2 * t.sum() / stats.chi2.ppf(a, 2 * len(t))
            out.outputs["mttf_ci_exact_chi2"] = [float(lo), float(hi)]
        if boots:
            lo, hi = np.quantile(boots, [a, 1 - a])
            out.outputs["mttf_ci_bootstrap"] = [float(lo), float(hi)]
            out.uncertainty.append(UncertaintyEstimate(quantity="mttf", estimate=float(mttf), lower=float(lo), upper=float(hi), level=p.confidence,
                                                       kind="bootstrap_interval", source="parameter", method=f"nonparametric bootstrap ({len(boots)})"))
        # Kaplan-Meier
        order = np.argsort(t)
        ts, ds = t[order], d[order]
        uniq = np.unique(ts[ds])
        S, km = 1.0, []
        for u in uniq:
            at_risk = np.sum(ts >= u)
            ev = np.sum((ts == u) & ds)
            S *= 1 - ev / at_risk
            km.append(S)
        out.outputs["kaplan_meier"] = {"t": uniq, "S": km}
        tg = np.linspace(0, ts.max() * 1.2, 200)
        Rg = Rf(tg)
        out.outputs["reliability_curve"] = {"t": tg, "R": Rg}
        out.outputs["max_abs_diff_model_vs_km"] = float(np.max(np.abs(Rf(uniq) - np.array(km)))) if len(uniq) else None
        out.visualizations.append(viz.line("Reliability: model vs Kaplan-Meier", tg, {"model R(t)": Rg}, "t", "R"))
        out.visualizations.append(viz.line("Kaplan-Meier", uniq, {"KM": km}, "t", "S", mode="lines+markers"))
        out.assumptions.append("Independent, non-informative right censoring; identically distributed units.")
        return out

    # ------------------------------------------------------------------ dependency
    @algorithm("dependency_analysis", inputs=DependencyInputs, capabilities=["dependency_analysis", "critical_nodes", "served_demand"],
               backend="networkx (reachability | max-flow)", complexity="O(candidates * (n + m)) reachability; O(candidates * maxflow)",
               assumptions=["A demand node is served if reachable from a working source (reachability) or by max-flow allocation"])
    def dependency_analysis(self, p: DependencyInputs, ctx) -> Out:
        """Rank nodes by the served demand lost when each one fails, through transitive dependencies."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES if p.mode == "reachability" else 2000)
        if not G.is_directed():
            G = G.to_directed()
        src = {_resolve(G, k): v for k, v in p.sources.items()}
        dem = {_resolve(G, k): v for k, v in p.demands.items()}
        if any(v < 0 for v in [*src.values(), *dem.values()]):
            raise InputValidationError("supplies and demands must be non-negative")
        total = sum(dem.values())
        if total <= 0:
            raise InputValidationError("total demand must be positive")

        def served(H: nx.DiGraph) -> float:
            if p.mode == "reachability":
                reach: set = set()
                for s in src:
                    if s in H:
                        reach |= nx.descendants(H, s) | {s}
                return float(sum(v for k, v in dem.items() if k in reach))
            F = nx.DiGraph()
            for u, v, dd in H.edges(data=True):
                F.add_edge(u, v, capacity=float(dd.get("weight", np.inf)))
            for s, c in src.items():
                if s in H:
                    F.add_edge("__S__", s, capacity=float(c))
            for k, v in dem.items():
                if k in H:
                    F.add_edge(k, "__T__", capacity=float(v))
            if "__S__" not in F or "__T__" not in F:
                return 0.0
            return float(nx.maximum_flow_value(F, "__S__", "__T__"))

        base = served(G)
        cands = [_resolve(G, c) for c in p.candidates] if p.candidates else list(G.nodes())
        if p.mode == "max_flow" and len(cands) > 500:
            raise InputValidationError("max_flow mode limited to 500 candidates")
        impact = {}
        for i, v in enumerate(cands):
            if i % 50 == 0:
                ctx.check_cancelled()
                ctx.progress(i / len(cands), "node removals")
            H = G.copy()
            H.remove_node(v)
            impact[v] = base - served(H)
        ranked = sorted(impact, key=lambda v: -impact[v])
        top = [{"node": v, "lost_demand": impact[v], "lost_fraction_of_total": impact[v] / total} for v in ranked[: p.top_k]]
        out = Out({"total_demand": total, "baseline_served": base, "baseline_served_fraction": base / total, "mode": p.mode,
                   "critical_nodes": top, "single_points_of_failure": [v for v in ranked if impact[v] >= base - 1e-9 and base > 0],
                   "impact": {str(k): v for k, v in impact.items()}})
        out.check("impacts_non_negative", all(v >= -1e-9 for v in impact.values()))
        out.visualizations.append(viz.bar("Demand lost by single-node failure", [str(t["node"]) for t in top], [t["lost_demand"] for t in top], "lost demand"))
        return out

    # ------------------------------------------------------------------ stress testing
    @algorithm("stress_test", inputs=StressInputs, capabilities=["stress_testing", "scenario_analysis", "contingency_analysis"],
               backend="networkx", deterministic=False, complexity="O(scenarios * replications * (n + m))")
    def stress_test(self, p: StressInputs, ctx) -> Out:
        """Evaluate disruption scenarios: giant component, components, global efficiency and served demand (with replications)."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        out = Out({})
        U = _undirected(G, out)
        if U.number_of_edges() == nx.number_of_selfloops(U):
            raise InputValidationError("the graph has no edges between distinct nodes: there is no network to stress")
        n = U.number_of_nodes()
        rng = ctx.rng()
        srcs = [_resolve(U, s) for s in p.sources]
        dem = {_resolve(U, k): v for k, v in p.demands.items()}
        tot = sum(dem.values())
        eff_ok = n <= p.efficiency_max_nodes
        e0 = nx.global_efficiency(U) if eff_ok else None
        deg_order = sorted(U, key=lambda v: -U.degree(v))
        nl, el = list(U.nodes()), list(U.edges())

        def metrics(H):
            r = {"giant_fraction": _giant_frac(H, n), "n_components": nx.number_connected_components(H) if H.number_of_nodes() else 0}
            if eff_ok:
                r["efficiency_relative"] = nx.global_efficiency(H) / e0 if e0 else None
            if srcs and tot > 0:
                reach: set = set()
                for s in srcs:
                    if s in H:
                        reach |= nx.node_connected_component(H, s)
                r["served_demand_fraction"] = sum(v for k, v in dem.items() if k in reach) / tot
            return r

        rows, results = [], []
        for si, sc in enumerate(p.scenarios):
            ctx.check_cancelled()
            ctx.progress(si / len(p.scenarios), sc.name)
            randomised = sc.random_node_failure_fraction > 0 or sc.random_edge_failure_fraction > 0
            reps = []
            for _ in range(p.replications if randomised else 1):
                H = U.copy()
                H.remove_nodes_from([_resolve(U, v) for v in sc.remove_nodes])
                H.remove_edges_from([(_resolve(U, a), _resolve(U, b)) for a, b in sc.remove_edges])
                H.remove_nodes_from(deg_order[: int(round(sc.remove_top_degree_fraction * n))])
                if sc.random_node_failure_fraction:
                    H.remove_nodes_from([nl[i] for i in rng.choice(n, int(round(sc.random_node_failure_fraction * n)), replace=False)])
                if sc.random_edge_failure_fraction and el:
                    H.remove_edges_from([el[i] for i in rng.choice(len(el), int(round(sc.random_edge_failure_fraction * len(el))), replace=False)])
                reps.append(metrics(H))
            keys = reps[0].keys()
            # a metric can be undefined (None) for a graph left without edges; average the defined values only
            mean = {k: (float(np.mean(v)) if (v := [r[k] for r in reps if r[k] is not None]) else None) for k in keys}
            std = {k: float(np.std([r[k] for r in reps], ddof=1)) if len(reps) > 1 else 0.0 for k in keys}
            results.append({"scenario": sc.name, "mean": mean, "std": std, "replications": len(reps)})
            rows.append([sc.name, *[round(mean[k], 4) if mean[k] is not None else None for k in keys]])
        out.outputs.update({"baseline": metrics(U), "scenarios": results})
        cols = ["scenario", *results[0]["mean"].keys()]
        out.visualizations.append(viz.table("Stress-test results", cols, rows))
        out.visualizations.append(viz.bar("Giant component by scenario", [r["scenario"] for r in results], [r["mean"]["giant_fraction"] for r in results], "S"))
        return out

    # ------------------------------------------------------------------ restoration ordering
    @algorithm("restoration_ordering", inputs=RestorationInputs,
               capabilities=["restoration", "recovery_scheduling", "greedy_heuristic", "exact_small_instance_scheduling"],
               backend="networkx (greedy marginal gain; exact: dynamic programming over restored sets)", deterministic=False,
               complexity="greedy O(d^2 (n + m)); exact O(sum over reachable sets of C(remaining, crews) (n + m)), "
                          f"d <= {EXACT_MAX_DAMAGED}")
    def restoration_ordering(self, p: RestorationInputs, ctx) -> Out:
        """Compare restoration orders (greedy marginal gain, degree, betweenness) with a random baseline by area under the recovery curve."""
        G = build_graph(p.graph, max_nodes=MAX_SIM_NODES)
        out = Out({})
        U = _undirected(G, out)
        n = U.number_of_nodes()
        rng = ctx.rng()
        if p.damaged:
            dmg = list(dict.fromkeys(_resolve(U, v) for v in p.damaged))
        else:
            nl = list(U)
            dmg = [nl[i] for i in rng.choice(n, min(p.n_damaged_random, n), replace=False)]
        if len(dmg) > 300:
            raise InputValidationError("at most 300 damaged nodes")
        srcs = [_resolve(U, s) for s in p.sources]
        dem = {_resolve(U, k): v for k, v in p.demands.items()}
        tot = sum(dem.values())
        use_demand = bool(srcs) and tot > 0

        def perf(H):
            if use_demand:
                reach: set = set()
                for s in srcs:
                    if s in H:
                        reach |= nx.node_connected_component(H, s)
                return sum(v for k, v in dem.items() if k in reach) / tot
            return _giant_frac(H, n)

        def add(H, v):
            H.add_node(v)
            H.add_edges_from((v, w) for w in U[v] if w in H)

        base_perf = perf(U)
        H0 = U.copy()
        H0.remove_nodes_from(dmg)

        def curve(order):
            H = H0.copy()
            P = [perf(H)]
            for i in range(0, len(order), p.crews):
                for v in order[i: i + p.crews]:
                    add(H, v)
                P.append(perf(H))
            return np.array(P)

        if "exact" in p.strategies and len(dmg) > EXACT_MAX_DAMAGED:
            raise InputValidationError(f"strategy 'exact' supports at most {EXACT_MAX_DAMAGED} damaged nodes "
                                       f"({len(dmg)} given); use the heuristics for larger instances")

        def exact_order():
            # Maximise the sum of performance after each step (the area up to the fixed initial term) over all
            # schedules restoring min(crews, remaining) nodes per step, as curve() batches them. State: the set of
            # restored nodes as a bitmask; perf of each set is computed once.
            d = len(dmg)
            full = (1 << d) - 1
            perf_of: dict[int, float] = {}

            def perf_set(mask):
                if mask not in perf_of:
                    H = H0.copy()
                    for i in range(d):
                        if mask >> i & 1:
                            add(H, dmg[i])
                    perf_of[mask] = perf(H)
                return perf_of[mask]

            best: dict[int, tuple[float, tuple[int, ...]]] = {full: (0.0, ())}

            def solve(mask):
                if mask in best:
                    return best[mask][0]
                ctx.check_cancelled()
                rem = [i for i in range(d) if not mask >> i & 1]
                top, choice = -1.0, ()
                for batch in itertools.combinations(rem, min(p.crews, len(rem))):
                    nxt = mask | sum(1 << i for i in batch)
                    val = perf_set(nxt) + solve(nxt)
                    if val > top + 1e-12:
                        top, choice = val, batch
                best[mask] = (top, choice)
                return top

            solve(0)
            order, mask = [], 0
            while mask != full:
                batch = best[mask][1]
                order += [dmg[i] for i in batch]
                mask |= sum(1 << i for i in batch)
            return order, len(perf_of)

        res: dict[str, Any] = {}
        for strat in p.strategies:
            ctx.check_cancelled()
            if strat == "random":
                cs = np.array([curve([dmg[i] for i in rng.permutation(len(dmg))]) for _ in range(p.n_random_runs)])
                res[strat] = {"curve": cs.mean(0), "curve_std": cs.std(0), "area": float(cs.mean(0).mean()),
                              "area_runs_std": float(cs.mean(1).std(ddof=1)) if len(cs) > 1 else 0.0}
                continue
            if strat == "degree":
                order = sorted(dmg, key=lambda v: -U.degree(v))
            elif strat == "exact":
                order, n_sets = exact_order()
            elif strat == "betweenness":
                b = nx.betweenness_centrality(U, k=min(n, 300) if n > 1000 else None, seed=int(rng.integers(2**31 - 1)))
                order = sorted(dmg, key=lambda v: -b[v])
            else:
                H = H0.copy()
                rem = list(dmg)
                order = []
                while rem:
                    ctx.check_cancelled()
                    best, bv = None, -1.0
                    for v in rem:
                        Ht = H.copy()
                        add(Ht, v)
                        val = perf(Ht) + 1e-9 * U.degree(v)  # degree tie-break
                        if val > bv:
                            best, bv = v, val
                    rem.remove(best)
                    order.append(best)
                    add(H, best)
            c = curve(order)
            res[strat] = {"order": order, "curve": c, "area": float(c.mean())}
        out.outputs.update({"damaged": dmg, "baseline_performance": base_perf, "initial_performance": perf(H0), "strategies": res,
                            "performance_definition": "served demand fraction" if use_demand else "giant component fraction",
                            "area_definition": "mean performance over restoration steps (higher is better)"})
        if "random" in res:
            for s, v in res.items():
                if s != "random":
                    v["improvement_over_random"] = v["area"] - res["random"]["area"]
        if "exact" in res:
            out.outputs["exact_sets_evaluated"] = n_sets
            for s, v in res.items():
                if s != "exact":
                    v["optimality_gap"] = res["exact"]["area"] - v["area"]  # >= 0: no schedule beats the optimum
        for s, v in res.items():
            out.check(f"{s}_restores_baseline", abs(v["curve"][-1] - base_perf) < 1e-9, float(v["curve"][-1]))
        if not res:
            raise InputValidationError("give at least one restoration strategy")
        steps = np.arange(len(next(iter(res.values()))["curve"]))
        out.visualizations.append(viz.line("Restoration curves", steps, {k: v["curve"] for k, v in res.items()}, "step", "performance", mode="lines+markers"))
        return out

    # ------------------------------------------------------------------ indicators
    @algorithm("structural_change_study", inputs=StructuralChangeStudyInputs,
               capabilities=["early_warning_study", "structural_change_detection", "frozen_calibration"],
               backend="ucip.studies.structural_change (synthetic, offline)",
               complexity="O(runs * days * detector cost); about 40 s for the default small study",
               assumptions=["Synthetic dependency networks and simulated service loss only; no real-outage claim",
                            "Seeds of the calibration and test splits must be disjoint"])
    def structural_change_study(self, p: StructuralChangeStudyInputs, ctx) -> Out:
        """Flagship M5 study: do structural-change detectors warn of simulated service loss earlier than traffic or
        degree thresholds at the same calibrated false-alarm budget?"""
        from ucip.studies.structural_change import StudyConfig, run_study

        if set(p.calibration_seeds) & set(p.test_seeds):
            raise InputValidationError("calibration and test seeds must be disjoint")
        cfg = StudyConfig(calibration_seeds=tuple(p.calibration_seeds), test_seeds=tuple(p.test_seeds),
                          false_alarm_budget_per_day=p.false_alarm_budget_per_day, warning_window=p.warning_window,
                          label="workflow")
        res = run_study(cfg, progress=lambda f, m: (ctx.check_cancelled(), ctx.progress(f, m)))
        out = Out({k: res[k] for k in ("verdict", "best_baseline", "paired_vs_best_baseline", "detectors", "events",
                                       "split_check", "frozen_calibration", "policy_benefit", "negative_results",
                                       "temporal_link_prediction", "evidence", "results_digest", "limitations")})
        out.check("splits_disjoint", all(res["split_check"].values()), res["split_check"])
        out.check("test_controls_have_no_loss", res["events"]["test_controls_with_loss"] == 0, res["events"],
                  severity="warning")
        out.warnings.append("Synthetic study: results say nothing about real outages.")
        return out

    @algorithm("resilience_indicators", inputs=IndicatorInputs, capabilities=["resilience_metrics", "resilience_triangle", "recovery_time"],
               backend="numpy", complexity="O(n)", references=["Bruneau et al. 2003", "Ouyang, Duenas-Osorio & Min 2012"])
    def resilience_indicators(self, p: IndicatorInputs, ctx) -> Out:
        """Robustness, resilience loss (triangle area), recovery time, rapidity and area-ratio index from a performance curve."""
        t = np.asarray(p.time, float)
        P = np.asarray(p.performance, float)
        if len(t) != len(P):
            raise InputValidationError("time and performance must have equal length")
        if np.any(np.diff(t) <= 0):
            raise InputValidationError("time must be strictly increasing")
        base = p.baseline if p.baseline is not None else float(P[0])
        if base <= 0:
            raise InputValidationError("baseline must be positive")
        met = curve_metrics(t, P, base, p.recovered_level)
        out = Out({"baseline": base, **met})
        out.check("index_in_range", met["resilience_index_area_ratio"] <= 1.5)
        out.visualizations.append(viz.line("Performance curve", t, {"performance": P, "baseline": np.full_like(t, base)}, "t", "performance"))
        return out
