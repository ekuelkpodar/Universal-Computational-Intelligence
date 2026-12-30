"""Engine 06 — Network Dynamics Engine: temporal networks, time-respecting paths, dynamic communities,
multilayer/multiplex structure, higher-order (simplicial) statistics, synchronisation (Kuramoto,
Stuart-Landau), adaptive voter networks, growth models and snapshot transition analysis."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Literal

import networkx as nx
import numpy as np
from pydantic import Field
from scipy import integrate, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.core.systems import GraphInput, HypergraphDefinition, MultilayerNetwork, TemporalNetwork
from ucip.engines._shared import build_graph, downsample, graph_viz

MAX_EVENTS = 500_000
MAX_SNAPSHOTS = 5000


def _check_temporal(tn: TemporalNetwork) -> None:
    if not tn.events:
        raise InputValidationError("temporal network has no events")
    if len(tn.events) > MAX_EVENTS:
        raise InputValidationError(f"too many events ({len(tn.events)} > {MAX_EVENTS})")
    for e in tn.events[:10]:
        if len(e) != 3:
            raise InputValidationError("events must be [u, v, t]")
    if not all(np.isfinite(float(e[2])) for e in tn.events):
        raise InputValidationError("event times must be finite")


def _snapshots(tn: TemporalNetwork, window: float, t0: float | None) -> list[tuple[float, nx.Graph]]:
    _check_temporal(tn)
    ts = [float(e[2]) for e in tn.events]
    start = min(ts) if t0 is None else t0
    if (max(ts) - start) / window + 1 > MAX_SNAPSHOTS:
        raise InputValidationError(f"window too small: more than {MAX_SNAPSHOTS} snapshots")
    return tn.snapshots(window, t0)


def _snapshot_list(temporal: TemporalNetwork | None, snapshots: list[GraphInput] | None, window: float | None,
                   t0: float | None) -> tuple[list[float], list[nx.Graph]]:
    if temporal is not None:
        if window is None:
            raise InputValidationError("window is required with a temporal network")
        snaps = _snapshots(temporal, window, t0)
        return [s[0] for s in snaps], [s[1] for s in snaps]
    if snapshots:
        if len(snapshots) > MAX_SNAPSHOTS:
            raise InputValidationError("too many snapshots")
        return list(range(len(snapshots))), [build_graph(g, max_nodes=20_000, name=f"snapshot[{i}]") if g.edges or g.nodes
                                             else nx.Graph() for i, g in enumerate(snapshots)]
    raise InputValidationError("provide either `temporal` (+ window) or `snapshots`")


class _IndexedSet:
    """Set with O(1) add / discard / uniform sampling."""

    def __init__(self, items: list[int]) -> None:
        self.items = list(items)
        self.pos = {x: i for i, x in enumerate(self.items)}

    def add(self, x: int) -> None:
        if x not in self.pos:
            self.pos[x] = len(self.items)
            self.items.append(x)

    def discard(self, x: int) -> None:
        i = self.pos.pop(x, None)
        if i is not None:
            last = self.items.pop()
            if i < len(self.items):
                self.items[i] = last
                self.pos[last] = i

    def sample(self, rng: np.random.Generator) -> int:
        return self.items[int(rng.integers(len(self.items)))]


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def _edge_set(G: nx.Graph) -> set:
    return {(u, v) if G.is_directed() else frozenset((u, v)) for u, v in G.edges()}


def earliest_arrival(events: list[tuple[Any, Any, float]], source: Any, t_start: float, directed: bool,
                     delay: float = 0.0, strict: bool = False) -> tuple[dict, dict]:
    """One-pass earliest-arrival time-respecting paths over time-sorted contact events.

    An event (u, v, t) can be used if the walker is at u by time t (``arrival[u] <= t``; ``<`` for relay nodes
    when ``strict``). Traversal takes ``delay`` time units. Simultaneous events are iterated to a fixpoint so that
    multi-hop chains at the same timestamp are found when delay = 0 and strict = False.
    """
    arr: dict[Any, float] = {source: t_start}
    pred: dict[Any, tuple[Any, float]] = {}
    evs = sorted(((u, v, float(t)) for u, v, t in events if float(t) >= t_start), key=lambda e: e[2])
    i = 0
    while i < len(evs):
        j = i
        while j < len(evs) and evs[j][2] == evs[i][2]:
            j += 1
        group = evs[i:j]
        changed = True
        while changed:
            changed = False
            for u, v, t in group:
                pairs = ((u, v),) if directed else ((u, v), (v, u))
                for a, b in pairs:
                    if a not in arr:
                        continue
                    ok = arr[a] <= t if (a == source or not strict) else arr[a] < t
                    if ok and t + delay < arr.get(b, np.inf) and b != source:
                        arr[b] = t + delay
                        pred[b] = (a, t)
                        changed = not strict and delay == 0
        i = j
    return arr, pred


def _path(pred: dict, target: Any) -> list[list[Any]]:
    hops = []
    cur = target
    seen = set()
    while cur in pred and cur not in seen:
        seen.add(cur)
        a, t = pred[cur]
        hops.append([a, cur, t])
        cur = a
    return hops[::-1]


# ----------------------------------------------------------------------------- inputs
class SnapshotInputs(Inputs):
    temporal: TemporalNetwork
    window: float = Field(..., gt=0)
    t0: float | None = None


class TemporalPathInputs(Inputs):
    temporal: TemporalNetwork
    source: Any
    t_start: float | None = Field(None, description="departure time (default: first event time)")
    delay: float = Field(0.0, ge=0, description="traversal time per contact")
    strict: bool = Field(False, description="relay nodes must depart strictly after arrival")
    target: Any | None = None


class TemporalCentralityInputs(Inputs):
    temporal: TemporalNetwork
    t_start: float | None = None
    delay: float = Field(0.0, ge=0)
    max_nodes: int = Field(1000, ge=2, le=2000)


class DynamicCommunityInputs(Inputs):
    temporal: TemporalNetwork | None = None
    snapshots: list[GraphInput] | None = None
    window: float | None = Field(None, gt=0)
    t0: float | None = None
    method: Literal["louvain", "greedy_modularity", "label_propagation"] = "louvain"
    match_threshold: float = Field(0.3, gt=0, le=1, description="minimum Jaccard similarity to link communities")
    min_size: int = Field(2, ge=1)


class MultilayerInputs(Inputs):
    network: MultilayerNetwork


class HigherOrderInputs(Inputs):
    hypergraph: HypergraphDefinition
    max_dimension: int = Field(3, ge=1, le=4, description="maximum simplex dimension for homology")
    max_simplices: int = Field(20_000, ge=10, le=100_000)


class KuramotoInputs(Inputs):
    graph: GraphInput | None = Field(None, description="coupling network; omit for all-to-all (mean-field)")
    n: int = Field(200, ge=2, le=5000, description="number of oscillators when graph is omitted")
    coupling: float = Field(1.0, ge=0)
    coupling_sweep: list[float] | None = Field(None, max_length=60, description="if given, compute r_inf(K) curve")
    frequency_distribution: Literal["normal", "lorentzian", "uniform"] = "lorentzian"
    frequency_scale: float = Field(0.5, gt=0, description="sigma (normal), gamma (lorentzian) or half-width (uniform)")
    frequency_sampling: Literal["random", "quantile"] = "quantile"
    natural_frequencies: list[float] | None = None
    normalization: Literal["n", "degree", "none"] = "n"
    phase_lag: float = Field(0.0, ge=-np.pi, le=np.pi, description="Sakaguchi phase lag alpha")
    t_final: float = Field(100.0, gt=0, le=10_000)
    n_points: int = Field(500, ge=10, le=20_000)


class SyncBifurcationInputs(Inputs):
    graph: GraphInput | None = Field(None, description="coupling network; omit for all-to-all (mean-field)")
    n: int = Field(300, ge=10, le=2000, description="oscillators when graph is omitted")
    coupling_values: list[float] = Field(..., min_length=4, max_length=60, description="increasing coupling values")
    frequency_distribution: Literal["normal", "lorentzian", "uniform"] = "lorentzian"
    frequency_scale: float = Field(0.5, gt=0)
    normalization: Literal["n", "degree"] = "n"
    replicates: int = Field(3, ge=1, le=20, description="independent initial phases (frequencies fixed)")
    t_transient: float = Field(40.0, gt=0, le=2000)
    t_measure: float = Field(40.0, gt=0, le=2000)
    threshold: float | None = Field(None, gt=0, lt=1, description="onset threshold on r; default 3/sqrt(N) above "
                                    "the incoherent baseline")


class StuartLandauInputs(Inputs):
    graph: GraphInput
    coupling: float = Field(0.5, ge=0)
    bifurcation_parameter: float = Field(1.0, description="lambda: >0 limit-cycle oscillators")
    frequency_mean: float = 1.0
    frequency_spread: float = Field(0.5, ge=0)
    t_final: float = Field(100.0, gt=0, le=10_000)
    n_points: int = Field(500, ge=10, le=20_000)


class AdaptiveVoterInputs(Inputs):
    graph: GraphInput | None = None
    n: int = Field(500, ge=4, le=20_000)
    mean_degree: float = Field(4.0, gt=0, le=100)
    rewire_probability: float = Field(0.3, ge=0, le=1)
    initial_fraction: float = Field(0.5, gt=0, lt=1)
    max_steps: int = Field(200_000, ge=1, le=2_000_000)
    record_every: int = Field(500, ge=1)
    rewire_rule: Literal["rewire_to_same", "rewire_to_random"] = "rewire_to_same"


class GrowthInputs(Inputs):
    n_final: int = Field(500, ge=3, le=20_000)
    m: int = Field(2, ge=1, le=50)
    attachment: Literal["preferential", "uniform"] = "preferential"
    offset: float = Field(0.0, gt=-1, le=1000, description="attachment kernel k + offset (offset > -m)")
    arrival_rate: float = Field(1.0, gt=0, description="Poisson node arrival rate")
    n_snapshots: int = Field(10, ge=1, le=200)
    return_events: bool = True


class TransitionInputs(Inputs):
    temporal: TemporalNetwork | None = None
    snapshots: list[GraphInput] | None = None
    window: float | None = Field(None, gt=0)
    t0: float | None = None
    node_states: list[dict[str, Any]] | None = Field(None, description="per snapshot: node -> categorical state")


class NetworkDynamicsEngine(Engine):
    id = "network_dynamics"
    number = 6
    name = "Network Dynamics Engine"
    description = ("Time-varying and multi-relational networks: temporal snapshots, earliest-arrival time-respecting paths, "
                   "temporal centralities, dynamic communities with Jaccard matching and life-cycle events, multiplex "
                   "participation and interlayer correlations, simplicial statistics and homology, Kuramoto and Stuart-Landau "
                   "synchronisation, adaptive voter co-evolution, event-driven growth and snapshot transitions.")
    subsystem = "networks"
    domains = ["social networks", "epidemiology", "neuroscience", "power grids", "ecology", "communication"]
    primary_packages = ["networkx", "numpy", "scipy"]
    optional_packages = ["teneto", "pathpy", "raphtory", "XGI", "multinetx"]
    data_modalities = ["temporal event streams", "graph snapshots", "multilayer networks", "hypergraphs"]
    assumptions = ["Contacts are instantaneous unless a traversal delay is given",
                   "Snapshots aggregate events in half-open windows [t, t + window)"]
    limitations = [
        "Temporal closeness is O(n * events); bounded to 2000 nodes.",
        "Dynamic community tracking is a two-step (detect then match) approach; no evolutionary clustering smoothing.",
        "Betti numbers are computed over the reals by dense rank, so only small complexes are supported.",
        "Kuramoto critical coupling uses mean-field formulas (exact only for N -> infinity, all-to-all or annealed networks).",
    ]
    planned = ["temporal motifs (Paranjape et al.)", "evolutionary clustering with temporal smoothing",
               "multilayer community detection (generalised modularity)", "pathpy higher-order path models (adapter)"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Hand-verifiable toy temporal paths (time-respecting reachability differs from static reachability); identical "
                 "evolution for identical seeds; Kuramoto r_inf vs sqrt(1 - Kc/K) for Lorentzian frequencies.")

    # ------------------------------------------------------------------ snapshots
    @algorithm("temporal_snapshots", inputs=SnapshotInputs, capabilities=["temporal_networks", "snapshot_aggregation"],
               backend="networkx", complexity="O(E + S (n + m))")
    def temporal_snapshots(self, p: SnapshotInputs, ctx) -> Out:
        """Aggregate timestamped contacts into windowed snapshots with per-snapshot statistics."""
        snaps = _snapshots(p.temporal, p.window, p.t0)
        rows = []
        for t, G in snaps:
            active = [v for v in G if G.degree(v) > 0]
            H = G.subgraph(active)
            ncc = (nx.number_weakly_connected_components(H) if G.is_directed() else nx.number_connected_components(H)) if active else 0
            rows.append({"t": t, "active_nodes": len(active), "edges": G.number_of_edges(),
                         "density_active": nx.density(H) if len(active) > 1 else 0.0, "components_active": ncc})
        agg = nx.DiGraph() if p.temporal.directed else nx.Graph()
        for u, v, _ in p.temporal.events:
            if agg.has_edge(u, v):
                agg[u][v]["weight"] += 1
            else:
                agg.add_edge(u, v, weight=1)
        times = [r["t"] for r in rows]
        start = p.t0 if p.t0 is not None else min(float(e[2]) for e in p.temporal.events)
        n_before = sum(float(e[2]) < start for e in p.temporal.events)
        out = Out({"window": p.window, "n_snapshots": len(snaps), "snapshots": rows,
                   "events_before_t0": n_before,
                   "aggregate": {"n_nodes": agg.number_of_nodes(), "n_edges": agg.number_of_edges(),
                                 "edges": [[u, v, d["weight"]] for u, v, d in agg.edges(data=True)][:100_000],
                                 "weight_meaning": "number of contacts"},
                   "n_events": len(p.temporal.events)})
        out.check("events_conserved", sum(d["weight"] for *_, d in agg.edges(data=True)) == len(p.temporal.events),
                  severity="warning")
        if n_before:
            out.warnings.append(f"{n_before} events occur before t0 = {start} and appear in no snapshot "
                                "(they are still counted in the aggregate graph)")
        out.visualizations.append(viz.line("Snapshot activity", times, {"edges": [r["edges"] for r in rows],
                                           "active nodes": [r["active_nodes"] for r in rows]}, "t", "count"))
        return out

    # ------------------------------------------------------------------ temporal paths
    @algorithm("temporal_paths", inputs=TemporalPathInputs, capabilities=["temporal_reachability", "time_respecting_paths",
               "earliest_arrival"], backend="one-pass earliest-arrival scan", complexity="O(E log E)",
               references=["Wu et al. 2014, Path problems in temporal graphs", "Holme & Saramaki 2012"])
    def temporal_paths(self, p: TemporalPathInputs, ctx) -> Out:
        """Earliest-arrival time-respecting paths from a source, compared with static (aggregated) reachability."""
        _check_temporal(p.temporal)
        evs = p.temporal.events
        t_start = min(float(e[2]) for e in evs) if p.t_start is None else p.t_start
        arr, pred = earliest_arrival(evs, p.source, t_start, p.temporal.directed, p.delay, p.strict)
        nodes = set(p.temporal.nodes or []) | {e[0] for e in evs} | {e[1] for e in evs}
        if p.source not in nodes:
            raise InputValidationError(f"source {p.source!r} does not appear in the temporal network")
        agg = nx.DiGraph() if p.temporal.directed else nx.Graph()
        agg.add_nodes_from(nodes)
        agg.add_edges_from((u, v) for u, v, _ in evs)
        static_reach = set(nx.descendants(agg, p.source)) if p.temporal.directed else set(nx.node_connected_component(agg, p.source)) - {p.source}
        temporal_reach = set(arr) - {p.source}
        res: dict[str, Any] = {
            "source": p.source, "t_start": t_start, "earliest_arrival": {str(k): v for k, v in arr.items()},
            "paths": {str(k): _path(pred, k) for k in temporal_reach},
            "temporally_reachable": sorted(temporal_reach, key=str), "statically_reachable": sorted(static_reach, key=str),
            "temporal_reachability_ratio": len(temporal_reach) / max(1, len(nodes) - 1),
            "static_reachability_ratio": len(static_reach) / max(1, len(nodes) - 1),
            "unreachable_due_to_timing": sorted(static_reach - temporal_reach, key=str),
            "path_semantics": "hops [u, v, t]: contact time t; arrival = t + delay; latency = arrival - t_start",
        }
        if p.target is not None:
            res["target"] = p.target
            res["target_arrival"] = arr.get(p.target)
            res["target_path"] = _path(pred, p.target) if p.target in arr else None
        out = Out(res)
        ok = all(h2[2] >= h1[2] + p.delay - 1e-12 for hops in res["paths"].values() for h1, h2 in zip(hops, hops[1:], strict=False))
        out.check("paths_time_respecting", ok)
        out.check("temporal_subset_of_static", temporal_reach <= static_reach)
        return out

    @algorithm("temporal_centrality", inputs=TemporalCentralityInputs, capabilities=["temporal_centrality", "temporal_closeness",
               "temporal_degree"], backend="earliest-arrival scans", complexity="O(n E log E)",
               assumptions=["Temporal closeness = mean of 1/latency over other nodes (unreachable contribute 0)"])
    def temporal_centrality(self, p: TemporalCentralityInputs, ctx) -> Out:
        """Temporal degree (contacts, distinct partners) and temporal harmonic closeness from earliest-arrival latencies."""
        _check_temporal(p.temporal)
        evs = p.temporal.events
        nodes = sorted(set(p.temporal.nodes or []) | {e[0] for e in evs} | {e[1] for e in evs}, key=str)
        if len(nodes) > p.max_nodes:
            raise InputValidationError(f"{len(nodes)} nodes > max_nodes={p.max_nodes}")
        t_start = min(float(e[2]) for e in evs) if p.t_start is None else p.t_start
        contacts: dict[Any, int] = defaultdict(int)
        partners: dict[Any, set] = defaultdict(set)
        for u, v, _ in evs:
            contacts[u] += 1
            contacts[v] += 1
            partners[u].add(v)
            partners[v].add(u)
        clos, reach = {}, {}
        n = len(nodes)
        for i, s in enumerate(nodes):
            if i % 20 == 0:
                ctx.check_cancelled()
                ctx.progress(i / n, "temporal closeness")
            arr, _ = earliest_arrival(evs, s, t_start, p.temporal.directed, p.delay)
            lat = [arr[v] - t_start for v in arr if v != s]
            clos[s] = float(sum(1.0 / max(x, 1e-12) if x > 0 else 1.0 for x in lat) / (n - 1)) if n > 1 else 0.0
            reach[s] = len(lat) / (n - 1) if n > 1 else 0.0
        out = Out({"t_start": t_start, "temporal_degree_contacts": {str(k): contacts[k] for k in nodes},
                   "temporal_degree_partners": {str(k): len(partners[k]) for k in nodes},
                   "temporal_closeness": {str(k): clos[k] for k in nodes},
                   "temporal_reachability": {str(k): reach[k] for k in nodes},
                   "mean_temporal_reachability": float(np.mean(list(reach.values()))),
                   "closeness_definition": "C(s) = (1/(n-1)) * sum_v 1/latency(s->v); zero-latency hops count as 1"})
        out.check("reachability_in_unit_interval", all(0 <= r <= 1 for r in reach.values()))
        top = sorted(clos.items(), key=lambda kv: -kv[1])[:20]
        out.visualizations.append(viz.bar("Temporal closeness (top 20)", [t[0] for t in top], [t[1] for t in top], "closeness"))
        return out

    # ------------------------------------------------------------------ dynamic communities
    @algorithm("dynamic_communities", inputs=DynamicCommunityInputs, capabilities=["dynamic_community_detection",
               "community_tracking", "community_events"], backend="networkx communities + Jaccard matching", deterministic=False,
               complexity="O(S * community detection + S * C^2)",
               references=["Greene, Doyle & Cunningham 2010", "Palla, Barabasi & Vicsek 2007"])
    def dynamic_communities(self, p: DynamicCommunityInputs, ctx) -> Out:
        """Per-snapshot communities matched across time by Jaccard similarity with birth/death/merge/split events."""
        times, graphs = _snapshot_list(p.temporal, p.snapshots, p.window, p.t0)
        rng = ctx.rng()
        next_id = 0
        prev: list[tuple[int, set]] = []
        timeline, events = [], []
        flows: list[tuple[str, str, int]] = []
        for k, (t, G) in enumerate(zip(times, graphs, strict=True)):
            ctx.check_cancelled()
            ctx.progress(k / max(1, len(graphs)), "snapshot communities")
            U = G.to_undirected() if G.is_directed() else G
            U = U.subgraph([v for v in U if U.degree(v) > 0])
            if U.number_of_edges() == 0:
                comms = []
            elif p.method == "louvain":
                comms = nx.community.louvain_communities(U, seed=int(rng.integers(0, 2**31 - 1)))
            elif p.method == "greedy_modularity":
                comms = nx.community.greedy_modularity_communities(U)
            else:
                comms = list(nx.community.asyn_lpa_communities(U, seed=int(rng.integers(0, 2**31 - 1))))
            comms = [set(c) for c in comms if len(c) >= p.min_size]
            J = np.array([[_jaccard(c, pc) for _, pc in prev] for c in comms]) if prev and comms else np.zeros((len(comms), len(prev)))
            ids = [None] * len(comms)
            claimed = set()
            for ci, pj in sorted(((i, j) for i in range(J.shape[0]) for j in range(J.shape[1]) if J[i, j] >= p.match_threshold),
                                 key=lambda ij: -J[ij]):
                if ids[ci] is None and prev[pj][0] not in claimed:
                    ids[ci] = prev[pj][0]
                    claimed.add(prev[pj][0])
            for ci in range(len(comms)):
                preds = [prev[j][0] for j in range(len(prev)) if J[ci, j] >= p.match_threshold]
                if ids[ci] is None:
                    ids[ci] = next_id
                    next_id += 1
                if not preds:
                    events.append({"t": t, "event": "birth", "community": ids[ci]})
                elif len(preds) > 1:
                    events.append({"t": t, "event": "merge", "community": ids[ci], "from": preds})
                elif ids[ci] == preds[0]:
                    events.append({"t": t, "event": "continue", "community": ids[ci],
                                   "size_change": len(comms[ci]) - len(dict(prev)[preds[0]])})
                for j in range(len(prev)):
                    if J[ci, j] >= p.match_threshold:
                        flows.append((f"t{k - 1}:{prev[j][0]}", f"t{k}:{ids[ci]}", len(comms[ci] & prev[j][1])))
            for j, (pid, _) in enumerate(prev):
                succ = [ids[i] for i in range(len(comms)) if J[i, j] >= p.match_threshold]
                if not succ:
                    events.append({"t": t, "event": "death", "community": pid})
                elif len(succ) > 1:
                    events.append({"t": t, "event": "split", "community": pid, "into": succ})
            prev = list(zip(ids, comms, strict=True))
            timeline.append({"t": t, "communities": {str(i): sorted(c, key=str) for i, c in prev},
                             "modularity": nx.community.modularity(U, [c for c in comms] + [{v} for v in set(U) - set().union(*comms)])
                             if comms and U.number_of_edges() else None})
        counts = defaultdict(int)
        for e in events:
            counts[e["event"]] += 1
        out = Out({"n_snapshots": len(graphs), "timeline": timeline, "events": events, "event_counts": dict(counts),
                   "n_persistent_ids": next_id, "match_threshold": p.match_threshold})
        out.check("ids_unique_per_snapshot", all(len(tl["communities"]) == len(set(tl["communities"])) for tl in timeline))
        out.warnings.append("Community identity across time depends on the Jaccard threshold and the per-snapshot detector's randomness.")
        if flows:
            labels = sorted({f[0] for f in flows} | {f[1] for f in flows})
            li = {lab: i for i, lab in enumerate(labels)}
            out.visualizations.append(viz.sankey("Community flows", labels, [li[f[0]] for f in flows], [li[f[1]] for f in flows],
                                                 [f[2] for f in flows]))
        out.visualizations.append(viz.line("Communities per snapshot", times, {"n_communities": [len(tl["communities"]) for tl in timeline]},
                                           "t", "count"))
        return out

    # ------------------------------------------------------------------ multilayer
    @algorithm("multilayer_analysis", inputs=MultilayerInputs, capabilities=["multilayer_networks", "multiplex_participation",
               "interlayer_degree_correlation"], backend="networkx + numpy/scipy.stats", complexity="O(L (n + m) + L^2 n)",
               references=["Battiston, Nicosia & Latora 2014, Phys. Rev. E 89, 032804"])
    def multilayer_analysis(self, p: MultilayerInputs, ctx) -> Out:
        """Per-layer statistics, aggregate (overlay) network, multiplex participation coefficient, edge overlap and interlayer degree correlations."""
        layers = {name: nd.to_networkx() for name, nd in p.network.layers.items()}
        if not layers:
            raise InputValidationError("no layers")
        if sum(G.number_of_nodes() for G in layers.values()) > 200_000:
            raise InputValidationError("multilayer network too large")
        names = list(layers)
        L = len(names)
        nodes = sorted(set().union(*[set(G) for G in layers.values()]), key=str)
        per_layer = {}
        for nm, G in layers.items():
            U = G.to_undirected() if G.is_directed() else G
            per_layer[nm] = {"n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(), "density": nx.density(G),
                             "mean_degree": 2 * U.number_of_edges() / max(1, U.number_of_nodes()),
                             "average_clustering": nx.average_clustering(nx.Graph(U)),
                             "components": nx.number_connected_components(nx.Graph(U))}
        K = np.array([[layers[nm].degree(v) if v in layers[nm] else 0 for nm in names] for v in nodes], dtype=float)
        o = K.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            P = np.where(o > 0, (L / (L - 1)) * (1 - ((K / o[:, None]) ** 2).sum(1)), 0.0) if L > 1 else np.zeros(len(nodes))
        agg = nx.Graph()
        agg.add_nodes_from(nodes)
        for G in layers.values():
            for u, v in G.edges():
                if agg.has_edge(u, v):
                    agg[u][v]["weight"] += 1
                else:
                    agg.add_edge(u, v, weight=1)
        corr, overlap = {}, {}
        for a in range(L):
            for b in range(a + 1, L):
                key = f"{names[a]}|{names[b]}"
                ka, kb = K[:, a], K[:, b]
                if np.std(ka) > 0 and np.std(kb) > 0:
                    corr[key] = {"pearson": float(np.corrcoef(ka, kb)[0, 1]), "spearman": float(stats.spearmanr(ka, kb)[0])}
                else:
                    corr[key] = {"pearson": None, "spearman": None}
                ea = {frozenset(e) for e in layers[names[a]].edges()}
                eb = {frozenset(e) for e in layers[names[b]].edges()}
                overlap[key] = _jaccard(ea, eb)
        inter = defaultdict(int)
        for r in p.network.interlayer_edges:
            inter[r.source] += 1
            inter[r.target] += 1
        classes = {"focused (P<0.3)": int(np.sum(P < 0.3)), "mixed (0.3<=P<=0.6)": int(np.sum((P >= 0.3) & (P <= 0.6))),
                   "truly multiplex (P>0.6)": int(np.sum(P > 0.6))}
        out = Out({"layers": names, "per_layer": per_layer, "n_nodes_union": len(nodes),
                   "overlapping_degree": {str(v): float(o[i]) for i, v in enumerate(nodes)},
                   "participation_coefficient": {str(v): float(P[i]) for i, v in enumerate(nodes)},
                   "mean_participation": float(P[o > 0].mean()) if np.any(o > 0) else 0.0, "participation_classes": classes,
                   "interlayer_degree_correlation": corr, "edge_overlap_jaccard": overlap,
                   "aggregate": {"n_edges": agg.number_of_edges(), "edges": [[u, v, d["weight"]] for u, v, d in agg.edges(data=True)][:100_000],
                                 "weight_meaning": "number of layers containing the edge"},
                   "interlayer_edges": len(p.network.interlayer_edges),
                   "interlayer_degree": {str(k): v for k, v in inter.items()}})
        out.check("participation_in_unit_interval", bool(np.all((P >= -1e-12) & (P <= 1 + 1e-12))))
        out.visualizations.append(viz.histogram("Multiplex participation coefficient", P[o > 0].tolist(), 20))
        if L > 1:
            M = np.corrcoef(K.T) if np.all(K.std(0) > 0) else np.eye(L)
            out.visualizations.append(viz.heatmap("Interlayer degree correlation", M.tolist(), names, names))
        return out

    # ------------------------------------------------------------------ higher order
    @algorithm("higher_order_stats", inputs=HigherOrderInputs, capabilities=["higher_order_networks", "simplicial_complexes",
               "betti_numbers"], backend="numpy (boundary matrices over R)", complexity="O(S^3) dense rank (S simplices)",
               assumptions=["Hyperedges are treated as simplices and closed downward (all faces included)"])
    def higher_order_stats(self, p: HigherOrderInputs, ctx) -> Out:
        """Hyperedge statistics plus simplicial f-vector, Euler characteristic, Betti numbers and simplicial closure ratio."""
        from itertools import combinations

        H = p.hypergraph
        if not H.hyperedges:
            raise InputValidationError("no hyperedges")
        if max(len(e) for e in H.hyperedges) > 12:
            raise InputValidationError("hyperedges larger than 12 nodes are not supported for simplicial closure")
        sizes = np.array([len(set(e)) for e in H.hyperedges])
        verts = sorted(set(H.nodes or []) | {v for e in H.hyperedges for v in e}, key=str)
        vid = {v: i for i, v in enumerate(verts)}
        simplices: dict[int, set] = defaultdict(set)
        for v in verts:
            simplices[0].add((vid[v],))
        for e in H.hyperedges:
            s = tuple(sorted({vid[v] for v in e}))
            for k in range(2, min(len(s), p.max_dimension + 1) + 1):
                for face in combinations(s, k):
                    simplices[k - 1].add(face)
            if sum(len(x) for x in simplices.values()) > p.max_simplices:
                raise InputValidationError(f"simplicial closure exceeds max_simplices={p.max_simplices}")
        dims = sorted(simplices)
        f = [len(simplices[d]) for d in range(max(dims) + 1)]
        euler = int(sum((-1) ** d * f[d] for d in range(len(f))))
        index = {d: {s: i for i, s in enumerate(sorted(simplices[d]))} for d in dims}
        ranks = {0: 0}
        for d in range(1, max(dims) + 1):
            B = np.zeros((f[d - 1], f[d]))
            for s, j in index[d].items():
                for i in range(len(s)):
                    face = s[:i] + s[i + 1:]
                    B[index[d - 1][face], j] = (-1) ** i
            ranks[d] = int(np.linalg.matrix_rank(B)) if B.size else 0
        ranks[max(dims) + 1] = 0
        betti = [f[d] - ranks[d] - ranks[d + 1] for d in range(len(f))]
        C = nx.Graph()
        C.add_nodes_from(range(len(verts)))
        C.add_edges_from(simplices[1])
        tri_graph = sum(nx.triangles(C).values()) // 3
        filled = len(simplices.get(2, ()))
        vals, counts = np.unique(sizes, return_counts=True)
        node_deg_by_order = defaultdict(lambda: defaultdict(int))
        for e in H.hyperedges:
            for v in set(e):
                node_deg_by_order[str(v)][len(set(e))] += 1
        out = Out({"n_nodes": len(verts), "n_hyperedges": len(H.hyperedges), "edge_size_distribution": {"size": vals, "count": counts},
                   "node_degree_by_order": {k: dict(v) for k, v in node_deg_by_order.items()},
                   "f_vector": f, "euler_characteristic": euler, "betti_numbers": betti,
                   "triangles_in_skeleton": tri_graph, "filled_triangles": filled,
                   "simplicial_closure_ratio": filled / tri_graph if tri_graph and p.max_dimension >= 2 else None,
                   "homology_field": "real coefficients", "max_dimension": p.max_dimension})
        out.check("euler_poincare", euler == sum((-1) ** d * b for d, b in enumerate(betti)), {"euler": euler, "betti": betti})
        out.check("betti_0_equals_components", betti[0] == nx.number_connected_components(C))
        out.visualizations.append(viz.bar("Hyperedge sizes", vals.tolist(), counts.tolist(), "count"))
        return out

    # ------------------------------------------------------------------ kuramoto
    def _frequencies(self, p, n, rng):
        if p.natural_frequencies is not None:
            w = np.asarray(p.natural_frequencies, dtype=float)
            if len(w) != n or not np.all(np.isfinite(w)):
                raise InputValidationError(f"natural_frequencies must have {n} finite entries")
            return w
        s = p.frequency_scale
        u = (np.arange(1, n + 1) / (n + 1)) if p.frequency_sampling == "quantile" else rng.uniform(size=n)
        if p.frequency_distribution == "normal":
            w = stats.norm.ppf(u, scale=s)
        elif p.frequency_distribution == "lorentzian":
            w = s * np.tan(np.pi * (u - 0.5))
        else:
            w = -s + 2 * s * u
        if p.frequency_sampling == "quantile":
            w = rng.permutation(w)
        return w

    @algorithm("kuramoto", inputs=KuramotoInputs, capabilities=["synchronization", "kuramoto_model", "order_parameter",
               "critical_coupling"], backend="scipy.integrate.solve_ivp (RK45)", deterministic=False,
               complexity="O(steps * (n + m))", references=["Kuramoto 1975", "Strogatz 2000", "Restrepo, Ott & Hunt 2005"],
               assumptions=["Phase-only oscillators with sinusoidal coupling", "Kc formulas are mean-field (large-N) approximations"])
    def kuramoto(self, p: KuramotoInputs, ctx) -> Out:
        """Kuramoto(-Sakaguchi) phase oscillators on a network or all-to-all; order parameter r(t), r_inf(K) sweep and Kc estimate."""
        rng = ctx.rng()
        out = Out({})
        if p.graph is not None:
            G = build_graph(p.graph, max_nodes=5000)
            if G.is_directed():
                out.warnings.append("Directed coupling: node i is driven by its in-neighbours j (A[j, i]).")
            nodes = list(G.nodes())
            n = len(nodes)
            A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", dtype=float, format="csr").T.tocsr()
            deg = np.asarray(A.sum(1)).ravel()
            norm = {"n": np.full(n, float(n)), "degree": np.maximum(deg, 1e-300), "none": np.ones(n)}[p.normalization]
        else:
            n, A, nodes = p.n, None, list(range(p.n))
            deg = np.full(n, n - 1.0)
            norm = np.full(n, float(n)) if p.normalization != "none" else np.ones(n)
        w = self._frequencies(p, n, rng)
        theta0 = rng.uniform(-np.pi, np.pi, n)
        ca, sa = np.cos(p.phase_lag), np.sin(p.phase_lag)

        def make_rhs(K):
            def rhs(t, th):
                s, c = np.sin(th), np.cos(th)
                if A is None:
                    S, Cc = s.sum(), c.sum()
                    sin_sum = c * S - s * Cc
                    cos_sum = c * Cc + s * S
                else:
                    As, Ac = A @ s, A @ c
                    sin_sum = c * As - s * Ac
                    cos_sum = c * Ac + s * As
                return w + K * (ca * sin_sum - sa * cos_sum) / norm
            return rhs

        t_eval = np.linspace(0, p.t_final, p.n_points)

        def simulate(K):
            sol = integrate.solve_ivp(make_rhs(K), (0, p.t_final), theta0, t_eval=t_eval, rtol=1e-6, atol=1e-8)
            r = np.abs(np.exp(1j * sol.y).mean(0))
            return sol, r

        sol, r = simulate(p.coupling)
        half = len(r) // 2
        r_inf, r_sd = float(r[half:].mean()), float(r[half:].std())
        # mean-field critical coupling
        s = p.frequency_scale
        g0 = {"normal": 1 / (s * np.sqrt(2 * np.pi)), "lorentzian": 1 / (np.pi * s), "uniform": 1 / (2 * s)}[p.frequency_distribution]
        kc0 = 2 / (np.pi * g0)
        if p.normalization == "none":
            kc = kc0 * deg.mean() / np.mean(deg**2) if np.mean(deg**2) > 0 else None
            kc_note = "Kc ~ 2/(pi g(0)) * <k>/<k^2> (annealed-network mean-field, Restrepo et al. 2005)"
        elif p.normalization == "degree":
            kc = kc0
            kc_note = "Kc ~ 2/(pi g(0)) (degree-normalised coupling, mean-field)"
        else:
            kc = kc0 * n / deg.mean() if p.graph is not None else kc0
            kc_note = "Kc = 2/(pi g(0)) (Kuramoto, all-to-all, N -> inf)" if p.graph is None else "Kc ~ 2/(pi g(0)) * N/<k> (mean-field, homogeneous network)"
        if p.natural_frequencies is not None:
            kc, kc_note = None, "Kc not estimated for user-supplied frequencies"
        freq = (sol.y[:, -1] - sol.y[:, half]) / (sol.t[-1] - sol.t[half])
        res: dict[str, Any] = {"n": n, "coupling": p.coupling, "t": sol.t, "r": r, "r_steady_mean": r_inf, "r_steady_std": r_sd,
                               "critical_coupling_estimate": kc, "critical_coupling_method": kc_note,
                               "effective_frequencies": freq, "natural_frequencies": w, "final_phases": np.mod(sol.y[:, -1], 2 * np.pi),
                               "frequency_locked_fraction": float(np.mean(np.abs(freq - np.median(freq)) < 1e-2 * max(1.0, np.abs(w).std()))),
                               "solver_success": bool(sol.success)}
        if p.frequency_distribution == "lorentzian" and p.graph is None and kc is not None:
            res["r_theory_lorentzian_mean_field"] = float(np.sqrt(max(0.0, 1 - kc / p.coupling))) if p.coupling > 0 else 0.0
        out.check("solver_success", sol.success, sol.message)
        out.check("order_parameter_in_unit_interval", bool(np.all((r >= 0) & (r <= 1 + 1e-9))))
        out.uncertainty.append(UncertaintyEstimate(quantity="r_steady", estimate=r_inf, std=r_sd, kind="ensemble_spread", source="numerical",
                                                   method="time average over second half",
                                                   interpretation="Temporal fluctuation of r; finite-N fluctuations scale ~1/sqrt(N)."))
        tt, rr = downsample(sol.t, r)
        out.visualizations.append(viz.line("Order parameter r(t)", tt, {"r": rr}, "t", "r"))
        if p.coupling_sweep:
            rs = []
            for i, K in enumerate(p.coupling_sweep):
                ctx.check_cancelled()
                ctx.progress(i / len(p.coupling_sweep), f"K={K}")
                _, rk = simulate(float(K))
                rs.append(float(rk[half:].mean()))
            res["sweep"] = {"K": p.coupling_sweep, "r_inf": rs}
            out.visualizations.append(viz.line("Synchronisation transition", p.coupling_sweep, {"r_inf": rs}, "K", "r", mode="lines+markers"))
        out.outputs.update(res)
        out.warnings.append("Finite-size systems show smeared transitions; r in the incoherent state is O(1/sqrt(N)).")
        return out

    @algorithm("sync_bifurcation", inputs=SyncBifurcationInputs,
               capabilities=["bifurcation_tracking", "synchronization_transition", "hysteresis", "critical_coupling"],
               backend="natural-parameter continuation with scipy.integrate.solve_ivp (forward and backward sweeps)",
               complexity="O(len(K) * 2 * replicates * steps * (n + m)); n <= 2000", deterministic=False,
               references=["Kuramoto 1975", "Strogatz 2000", "Gómez-Gardeñes et al. 2011 (explosive synchronisation)"],
               assumptions=["Onset is located where the steady order parameter leaves the finite-size incoherent level",
                            "Continuation: each coupling starts from the final state of the previous one"])
    def sync_bifurcation(self, p: SyncBifurcationInputs, ctx) -> Out:
        """Track the synchronisation transition r_inf(K) by forward and backward continuation; locate the onset with
        a replicate bootstrap interval and measure hysteresis."""
        K = np.asarray(p.coupling_values, float)
        if np.any(np.diff(K) <= 0) or K[0] < 0:
            raise InputValidationError("coupling_values must be non-negative and strictly increasing")
        rng = ctx.rng()
        out = Out({})
        if p.graph is not None:
            G = build_graph(p.graph, max_nodes=2000)
            nodes = list(G.nodes())
            n = len(nodes)
            A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", dtype=float, format="csr").T.tocsr()
            deg = np.asarray(A.sum(1)).ravel()
            norm = np.full(n, float(n)) if p.normalization == "n" else np.maximum(deg, 1e-300)
        else:
            n, A = p.n, None
            norm = np.full(n, float(n))
        fake = KuramotoInputs(n=n, frequency_distribution=p.frequency_distribution, frequency_scale=p.frequency_scale)
        w = self._frequencies(fake, n, rng)

        def rhs_for(k):
            def rhs(t, th):
                s_, c_ = np.sin(th), np.cos(th)
                if A is None:
                    S_, C_ = s_.sum(), c_.sum()
                    return w + k * (c_ * S_ - s_ * C_) / norm
                return w + k * (c_ * (A @ s_) - s_ * (A @ c_)) / norm
            return rhs

        def settle(k, th0):
            t_end = p.t_transient + p.t_measure
            te = np.linspace(p.t_transient, t_end, 200)
            sol = integrate.solve_ivp(rhs_for(k), (0, t_end), th0, t_eval=te, rtol=1e-6, atol=1e-8)
            if not sol.success:
                raise InputValidationError(f"integration failed at K={k}: {sol.message}")
            return float(np.abs(np.exp(1j * sol.y).mean(0)).mean()), sol.y[:, -1]

        fwd = np.zeros((p.replicates, len(K)))
        bwd = np.zeros((p.replicates, len(K)))
        total = 2 * p.replicates * len(K)
        step = 0
        for r_ in range(p.replicates):
            th = rng.uniform(-np.pi, np.pi, n)
            for i, k in enumerate(K):
                ctx.check_cancelled()
                ctx.progress(step / total, f"forward K={k:.3g}")
                step += 1
                fwd[r_, i], th = settle(float(k), th)
            for i in range(len(K) - 1, -1, -1):
                ctx.check_cancelled()
                ctx.progress(step / total, f"backward K={K[i]:.3g}")
                step += 1
                bwd[r_, i], th = settle(float(K[i]), th)
        base = float(fwd[:, 0].mean())
        thr = p.threshold if p.threshold is not None else base + 3 / np.sqrt(n)

        def onset(curve):
            above = np.flatnonzero(curve > thr)
            if above.size == 0 or above[0] == 0:
                return None
            j = above[0]
            k0, k1, r0, r1 = K[j - 1], K[j], curve[j - 1], curve[j]
            return float(k0 + (thr - r0) * (k1 - k0) / (r1 - r0)) if r1 != r0 else float(k1)

        kc = onset(fwd.mean(0))
        boot = []
        for _ in range(500):
            idx = rng.integers(0, p.replicates, p.replicates)
            v = onset(fwd[idx].mean(0))
            if v is not None:
                boot.append(v)
        bracketed = kc is not None
        hyst = float(np.trapezoid(np.abs(bwd.mean(0) - fwd.mean(0)), K) / (K[-1] - K[0]))
        res: dict[str, Any] = {
            "K": K.tolist(), "r_forward": fwd.mean(0).tolist(), "r_backward": bwd.mean(0).tolist(),
            "r_forward_sd": fwd.std(0).tolist(), "onset_threshold": float(thr), "incoherent_level": base,
            "onset_coupling": kc, "onset_bracketed": bracketed,
            "onset_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))] if len(boot) > 10 else None,
            "hysteresis_mean_gap": hyst, "n": n, "replicates": p.replicates,
            "interpretation": "onset where r leaves the finite-size incoherent level; a backward/forward gap well "
                              "above the replicate spread indicates a discontinuous (hysteretic) transition"}
        if p.graph is None and p.frequency_distribution == "lorentzian":
            res["mean_field_kc"] = 2 * p.frequency_scale
            res["r_theory"] = [float(np.sqrt(max(0.0, 1 - 2 * p.frequency_scale / k))) if k > 0 else 0.0 for k in K]
        if not bracketed:
            out.warnings.append("The transition is not bracketed by coupling_values (r never leaves, or already "
                                "exceeds, the incoherent level): onset_coupling is undefined.")
        out.check("onset_bracketed", bracketed, {"threshold": thr}, severity="warning")
        out.outputs.update(res)
        out.visualizations.append(viz.line("Synchronisation transition (continuation)", K.tolist(),
                                           {"forward": res["r_forward"], "backward": res["r_backward"]}, "K", "r",
                                           mode="lines+markers"))
        return out

    @algorithm("stuart_landau", inputs=StuartLandauInputs, capabilities=["coupled_oscillators", "amplitude_death", "synchronization"],
               backend="scipy.integrate.solve_ivp", deterministic=False, complexity="O(steps * (n + m))",
               references=["Aronson, Ermentrout & Kopell 1990 (amplitude death)"])
    def stuart_landau(self, p: StuartLandauInputs, ctx) -> Out:
        """Diffusively coupled Stuart-Landau oscillators on a network: amplitudes, phase order parameter, amplitude-death detection."""
        G = build_graph(p.graph, max_nodes=2000)
        nodes = list(G.nodes())
        n = len(nodes)
        A = nx.to_scipy_sparse_array(G.to_undirected() if G.is_directed() else G, nodelist=nodes, weight="weight", dtype=float, format="csr")
        deg = np.asarray(A.sum(1)).ravel()
        rng = ctx.rng()
        w = p.frequency_mean + p.frequency_spread * rng.uniform(-1, 1, n)
        z0 = 0.5 * np.exp(1j * rng.uniform(-np.pi, np.pi, n))
        lam = p.bifurcation_parameter

        def rhs(t, y):
            z = y[:n] + 1j * y[n:]
            dz = (lam + 1j * w - np.abs(z) ** 2) * z + p.coupling * (A @ z - deg * z)
            return np.concatenate([dz.real, dz.imag])

        t_eval = np.linspace(0, p.t_final, p.n_points)
        sol = integrate.solve_ivp(rhs, (0, p.t_final), np.concatenate([z0.real, z0.imag]), t_eval=t_eval, rtol=1e-6, atol=1e-9)
        Z = sol.y[:n] + 1j * sol.y[n:]
        amp = np.abs(Z)
        r = np.abs(np.exp(1j * np.angle(Z)).mean(0))
        half = len(sol.t) // 2
        mean_amp = float(amp[:, half:].mean())
        out = Out({"t": sol.t, "mean_amplitude": amp.mean(0), "phase_order_parameter": r, "final_amplitudes": amp[:, -1],
                   "steady_mean_amplitude": mean_amp, "steady_r": float(r[half:].mean()),
                   "amplitude_death": bool(mean_amp < 1e-3), "uncoupled_limit_cycle_amplitude": float(np.sqrt(max(lam, 0.0))),
                   "natural_frequencies": w})
        out.check("solver_success", sol.success, sol.message)
        tt, aa, rr = downsample(sol.t, amp.mean(0), r)
        out.visualizations.append(viz.line("Stuart-Landau dynamics", tt, {"mean |z|": aa, "phase r": rr}, "t", "value"))
        return out

    # ------------------------------------------------------------------ adaptive voter
    @algorithm("adaptive_voter", inputs=AdaptiveVoterInputs, capabilities=["adaptive_networks", "coevolving_networks",
               "voter_model"], backend="numpy (link-update Monte Carlo)", deterministic=False, complexity="O(steps * k)",
               references=["Holme & Newman 2006", "Vazquez, Eguiluz & San Miguel 2008, PRL 100, 108702"],
               assumptions=["Binary opinions; link-update dynamics on a random discordant link"])
    def adaptive_voter(self, p: AdaptiveVoterInputs, ctx) -> Out:
        """Adaptive (co-evolving) voter model: rewire discordant links with probability phi, otherwise copy the neighbour's opinion."""
        rng = ctx.rng()
        if p.graph is not None:
            G0 = build_graph(p.graph, max_nodes=20_000)
            G0 = nx.Graph(G0.to_undirected() if G0.is_directed() else G0)
        else:
            G0 = nx.gnm_random_graph(p.n, int(round(p.mean_degree * p.n / 2)), seed=int(rng.integers(0, 2**31 - 1)))
        G0.remove_edges_from(nx.selfloop_edges(G0))
        nodes = list(G0.nodes())
        n = len(nodes)
        idx = {v: i for i, v in enumerate(nodes)}
        adj = [set() for _ in range(n)]
        for u, v in G0.edges():
            adj[idx[u]].add(idx[v])
            adj[idx[v]].add(idx[u])
        state = (rng.uniform(size=n) < p.initial_fraction).astype(np.int8)
        groups = [_IndexedSet(np.flatnonzero(state == 0).tolist()), _IndexedSet(np.flatnonzero(state == 1).tolist())]
        disc: list[tuple[int, int]] = []
        pos: dict[tuple[int, int], int] = {}

        def add(e):
            e = (min(e), max(e))
            if e not in pos:
                pos[e] = len(disc)
                disc.append(e)

        def rem(e):
            e = (min(e), max(e))
            i = pos.pop(e, None)
            if i is not None:
                last = disc.pop()
                if i < len(disc):
                    disc[i] = last
                    pos[last] = i

        for u in range(n):
            for v in adj[u]:
                if u < v and state[u] != state[v]:
                    add((u, v))
        m = sum(len(a) for a in adj) // 2
        rec_t, rec_rho, rec_mag = [], [], []
        steps = 0
        for steps in range(p.max_steps):
            if steps % p.record_every == 0:
                rec_t.append(steps)
                rec_rho.append(len(disc) / max(1, m))
                rec_mag.append(float(state.mean()))
                if steps % (p.record_every * 50) == 0:
                    ctx.check_cancelled()
                    ctx.progress(steps / p.max_steps, "adaptive voter")
            if not disc:
                break
            e = disc[int(rng.integers(len(disc)))]
            u, v = (e if rng.uniform() < 0.5 else (e[1], e[0]))
            if rng.uniform() < p.rewire_probability:
                pool = groups[state[u]] if p.rewire_rule == "rewire_to_same" else None
                cand = None
                for _ in range(50):
                    c = pool.sample(rng) if pool is not None else int(rng.integers(n))
                    if c != u and c not in adj[u]:
                        cand = c
                        break
                if cand is None:
                    continue
                adj[u].discard(v)
                adj[v].discard(u)
                rem((u, v))
                adj[u].add(cand)
                adj[cand].add(u)
                if state[cand] != state[u]:
                    add((u, cand))
            else:
                groups[state[u]].discard(u)
                state[u] = state[v]
                groups[state[u]].add(u)
                for x in adj[u]:
                    if state[x] != state[u]:
                        add((u, x))
                    else:
                        rem((u, x))
        rec_t.append(steps + 1)
        rec_rho.append(len(disc) / max(1, m))
        rec_mag.append(float(state.mean()))
        Gf = nx.Graph()
        Gf.add_nodes_from(range(n))
        Gf.add_edges_from((u, v) for u in range(n) for v in adj[u] if u < v)
        comp_sets = sorted(nx.connected_components(Gf), key=len, reverse=True)
        comps = [len(c) for c in comp_sets]
        macro_ops = {int(state[next(iter(c))]) for c in comp_sets if len(c) >= max(2, 0.05 * n)}
        mu = 2 * m / n
        absorbed = len(disc) == 0
        out = Out({"n": n, "n_edges": m, "mean_degree": mu, "rewire_probability": p.rewire_probability,
                   "steps_executed": steps + 1, "absorbed": absorbed,
                   "time": rec_t, "active_link_density": rec_rho, "opinion_fraction_1": rec_mag,
                   "final_opinions": {str(nodes[i]): int(state[i]) for i in range(n)},
                   "final_component_sizes": comps[:50], "n_components_final": len(comps),
                   "outcome": ("fragmentation" if absorbed and len(macro_ops) > 1 else
                               "consensus (macroscopic components share one opinion)" if absorbed
                               else "active (not absorbed within max_steps)"),
                   "outcome_rule": "fragmentation = components with >= 5% of nodes hold different opinions",
                   "minority_fraction": float(min(state.mean(), 1 - state.mean())),
                   "phi_c_mean_field_rewire_to_same": (mu - 2) / (mu - 1) if mu > 1 else None,
                   "final_edges": [[nodes[u], nodes[v]] for u, v in Gf.edges()] if n <= 2000 else None})
        out.check("edge_count_conserved", Gf.number_of_edges() == m, {"initial": m, "final": Gf.number_of_edges()})
        out.check("discordant_links_consistent", all(state[u] != state[v] for u, v in disc))
        out.visualizations.append(viz.line("Adaptive voter", rec_t, {"active link density": rec_rho, "fraction opinion 1": rec_mag},
                                           "update steps", "value"))
        if n <= 1000:
            out.visualizations.append(graph_viz("Final network", nx.relabel_nodes(Gf, dict(enumerate(nodes))),
                                                groups={nodes[i]: int(state[i]) for i in range(n)}))
        return out

    # ------------------------------------------------------------------ growth
    @algorithm("growth_model", inputs=GrowthInputs, capabilities=["evolving_networks", "preferential_attachment",
               "network_growth"], backend="numpy (event-driven, Poisson arrivals)", deterministic=False, complexity="O(n m log n)",
               references=["Barabasi & Albert 1999", "Dorogovtsev, Mendes & Samukhin 2000"])
    def growth_model(self, p: GrowthInputs, ctx) -> Out:
        """Event-driven growth: Poisson node arrivals attaching m links by (shifted) preferential or uniform attachment."""
        rng = ctx.rng()
        m = p.m
        if p.attachment == "preferential" and p.offset <= -m:
            raise InputValidationError("offset must exceed -m")
        n0 = m + 1
        deg = np.zeros(p.n_final)
        events: list[list[Any]] = []
        birth = np.zeros(p.n_final)
        for u in range(n0):
            for v in range(u + 1, n0):
                events.append([u, v, 0.0])
                deg[u] += 1
                deg[v] += 1
        t = 0.0
        snap_every = max(1, (p.n_final - n0) // p.n_snapshots)
        snaps = []
        for new in range(n0, p.n_final):
            if new % 500 == 0:
                ctx.check_cancelled()
                ctx.progress(new / p.n_final, "growth")
            t += rng.exponential(1 / p.arrival_rate)
            birth[new] = t
            if p.attachment == "preferential":
                wts = deg[:new] + p.offset
            else:
                wts = np.ones(new)
            targets = rng.choice(new, size=m, replace=False, p=wts / wts.sum())
            for v in targets:
                events.append([new, int(v), t])
                deg[new] += 1
                deg[v] += 1
            if (new - n0) % snap_every == 0 or new == p.n_final - 1:
                snaps.append({"t": t, "n_nodes": new + 1, "n_edges": len(events), "max_degree": int(deg[: new + 1].max()),
                              "mean_degree": float(deg[: new + 1].mean())})
        kmin = m
        tail = deg[deg >= kmin]
        gamma_mle = 1 + len(tail) / np.sum(np.log(tail / (kmin - 0.5))) if len(tail) > 10 else None
        gamma_theory = 3 + p.offset / m if p.attachment == "preferential" else None
        # rich get richer: early nodes larger degree
        rho = float(stats.spearmanr(birth[n0:], deg[n0:])[0]) if p.n_final - n0 > 5 else None
        vals, counts = np.unique(deg.astype(int), return_counts=True)
        out = Out({"n_nodes": p.n_final, "n_edges": len(events), "final_time": t, "snapshots": snaps,
                   "degree_distribution": {"degree": vals, "count": counts},
                   "power_law_exponent_mle": gamma_mle, "power_law_exponent_theory": gamma_theory,
                   "spearman_birth_time_vs_degree": rho,
                   "events": events if p.return_events else None,
                   "events_format": "[u, v, t] contact list compatible with TemporalNetwork.events"})
        out.check("edge_count", len(events) == n0 * (n0 - 1) // 2 + (p.n_final - n0) * m)
        if p.attachment == "preferential":
            out.check("older_nodes_have_higher_degree", rho is None or rho < 0, rho, severity="warning")
        out.warnings.append("Exponent MLE uses the discrete approximation of Clauset et al. with k_min = m; finite-size bias is substantial for small n.")
        out.visualizations.append(viz.scatter("Degree distribution (log-log)", np.log10(vals[vals > 0]), np.log10(counts[vals > 0]),
                                              xlabel="log10 k", ylabel="log10 count"))
        out.visualizations.append(viz.line("Growth", [s["t"] for s in snaps], {"edges": [s["n_edges"] for s in snaps],
                                           "max degree": [s["max_degree"] for s in snaps]}, "t", "value"))
        return out

    # ------------------------------------------------------------------ transitions
    @algorithm("snapshot_transitions", inputs=TransitionInputs, capabilities=["snapshot_transition_analysis", "edge_persistence",
               "state_transition_matrix"], backend="numpy", complexity="O(S (n + m))")
    def snapshot_transitions(self, p: TransitionInputs, ctx) -> Out:
        """Edge/node persistence (Jaccard) between consecutive snapshots and empirical node-state transition matrix."""
        times, graphs = _snapshot_list(p.temporal, p.snapshots, p.window, p.t0)
        if len(graphs) < 2:
            raise InputValidationError("need at least two snapshots")
        rows = []
        for k in range(1, len(graphs)):
            a, b = graphs[k - 1], graphs[k]
            ea, eb = _edge_set(a), _edge_set(b)
            na = {v for v in a if a.degree(v) > 0}
            nb = {v for v in b if b.degree(v) > 0}
            rows.append({"t": times[k], "edge_jaccard": _jaccard(ea, eb), "node_jaccard": _jaccard(na, nb),
                         "edges_added": len(eb - ea), "edges_removed": len(ea - eb), "edges_persisting": len(ea & eb)})
        res: dict[str, Any] = {"transitions": rows, "mean_edge_jaccard": float(np.mean([r["edge_jaccard"] for r in rows]))}
        out = Out(res)
        if p.node_states is not None:
            if len(p.node_states) != len(graphs):
                raise InputValidationError(f"node_states must have one entry per snapshot ({len(graphs)})")
            cats = sorted({str(s) for d in p.node_states for s in d.values()})
            ci = {c: i for i, c in enumerate(cats)}
            T = np.zeros((len(cats), len(cats)))
            for k in range(1, len(graphs)):
                prev, cur = p.node_states[k - 1], p.node_states[k]
                for v in set(prev) & set(cur):
                    T[ci[str(prev[v])], ci[str(cur[v])]] += 1
            rs = T.sum(1, keepdims=True)
            Pm = np.divide(T, rs, out=np.zeros_like(T), where=rs > 0)
            stat = None
            if np.all(rs > 0):
                ev, evec = np.linalg.eig(Pm.T)
                v = np.real(evec[:, np.argmin(np.abs(ev - 1))])
                stat = (v / v.sum()).tolist()
            res.update({"states": cats, "transition_counts": T, "transition_matrix": Pm, "stationary_distribution": stat})
            out.check("rows_stochastic", bool(np.allclose(Pm[rs.ravel() > 0].sum(1), 1)))
            out.visualizations.append(viz.heatmap("State transition matrix", Pm.tolist(), cats, cats, colorscale="Viridis"))
        out.visualizations.append(viz.line("Snapshot persistence", [r["t"] for r in rows],
                                           {"edge Jaccard": [r["edge_jaccard"] for r in rows], "node Jaccard": [r["node_jaccard"] for r in rows]},
                                           "t", "Jaccard"))
        return out
