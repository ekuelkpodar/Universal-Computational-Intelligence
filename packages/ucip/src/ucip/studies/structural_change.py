"""Flagship study (roadmap M5): can structural change warn of simulated service loss earlier than traffic or degree
thresholds at the same false-alarm budget?

Everything here is synthetic and offline. Each run is a modular dependency network with supply and demand nodes,
daily snapshots, benign churn, weekly seasonal traffic, missing observations, and event vs ingestion times. A
labelled *change* (path removal, shared dependency or load concentration) happens first. A *stress* (one failure)
follows a few days later. Service loss happens only if the change removed the redundancy that would have absorbed
the stress. Every changed run has a matched negative control: the same network, seed and stress, but a benign
change of the same edit size.

Labels are kept in ``RunLabels`` and never reach a detector. Detectors receive ``Observation`` objects, and only
those ingested by the decision day. The splits hold out graph families, seeds and later windows at once.
Thresholds are calibrated on the calibration split to a false-alarm budget, then frozen (with a digest) before
the test split is scored. The event-matching window, duplicate policy and missed-alert treatment are fixed in
``EvalProtocol`` before evaluation.

Detector performance is reported separately from the simulated policy benefit. Nothing here is evidence about
real outages.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

SCHEMA = "ucip.study.structural-change/1"
CHANGE_TYPES = ("path_removal", "shared_dependency", "load_concentration")


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=_jsonable).encode()).hexdigest()


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (set, frozenset, tuple)):
        return sorted(x, key=str) if isinstance(x, (set, frozenset)) else list(x)
    raise TypeError(type(x))


# ============================================================================ configuration
@dataclass(frozen=True)
class Family:
    name: str
    n_modules: int
    module_size: int
    intra_degree: int
    inter_links: int  # redundant links between consecutive modules


FAMILIES = (Family("ring4", 4, 18, 4, 2), Family("ring5", 5, 16, 4, 2), Family("ring6", 6, 14, 4, 2),
            Family("ring4_dense", 4, 18, 6, 3), Family("ring5_sparse", 5, 16, 3, 2), Family("ring6_dense", 6, 14, 6, 3))


@dataclass(frozen=True)
class StudyConfig:
    days: int = 60
    calibration_families: tuple[str, ...] = ("ring4", "ring5", "ring6")
    test_families: tuple[str, ...] = ("ring4_dense", "ring5_sparse", "ring6_dense")
    calibration_seeds: tuple[int, ...] = (0, 1, 2)
    test_seeds: tuple[int, ...] = (100, 101, 102)
    calibration_window: tuple[int, int] = (0, 60)
    test_window: tuple[int, int] = (30, 60)  # later window: test changes and evaluation only here
    churn_rate: float = 0.02
    missing_rate: float = 0.03
    ingestion_delay_max: int = 1
    false_alarm_budget_per_day: float = 0.05
    warning_window: int = 10  # an alert in [onset - W, onset) is a warning
    lag_range: tuple[int, int] = (3, 8)  # stress happens this many days after the change
    repair_budget: int = 2  # edits per day for every recovery policy
    restoration_days: int = 5  # without action a failed element returns after this many days
    n_bootstrap: int = 500
    label: str = "small"


LARGE = StudyConfig(calibration_seeds=tuple(range(0, 8)), test_seeds=tuple(range(100, 108)), days=90,
                    test_window=(45, 90), calibration_window=(0, 90), label="large")


@dataclass(frozen=True)
class EvalProtocol:
    """Fixed before any test score is computed."""

    warning_window: int
    duplicate_policy: str = "alerts merge into episodes of consecutive days; only the first alert of an episode counts"
    matching: str = ("an episode is a true warning if its first alert lies in [onset - W, onset); an episode that "
                     "starts at or after onset is late and counts neither as warning nor false alarm")
    missed: str = "an event without a warning is a miss; its lead time is excluded (not imputed) and misses are reported"
    false_alarm: str = ("every alerted day outside every [onset - W, onset + restoration] window of the same run counts "
                        "as one false alarm (so a constant alarm cannot meet the budget); precision is computed on "
                        "episodes: warning episodes / (warning episodes + episodes starting outside those windows)")
    alert_rule: str = "a day alerts when |score| is strictly greater than the frozen threshold"


# ============================================================================ generation
@dataclass
class Observation:
    day: int
    ingested_day: int
    edges: list[tuple[int, int]]
    traffic: dict[tuple[int, int], float]
    observed_loss: float  # service loss visible in this day's telemetry


@dataclass
class RunLabels:
    change: dict[str, Any]
    impact: dict[str, Any]


@dataclass
class Run:
    run_id: str
    family: str
    seed: int
    control: bool
    split: str
    supply: list[int]
    demand: dict[int, float]
    observations: list[Observation]
    labels: RunLabels
    truth_graphs: list[nx.Graph] = field(repr=False, default_factory=list)


def _base_network(f: Family, rng: np.random.Generator) -> tuple[nx.Graph, list[list[int]], list[int], dict[int, float]]:
    G = nx.Graph()
    modules = []
    for m in range(f.n_modules):
        nodes = list(range(m * f.module_size, (m + 1) * f.module_size))
        H = nx.random_regular_graph(f.intra_degree, len(nodes), seed=int(rng.integers(0, 2**31 - 1)))
        G.add_edges_from((nodes[u], nodes[v]) for u, v in H.edges())
        modules.append(nodes)
    for m in range(f.n_modules):
        a, b = modules[m], modules[(m + 1) % f.n_modules]
        for j in range(f.inter_links):
            G.add_edge(a[j], b[-1 - j])
    supply = [mod[f.module_size // 2] for mod in modules[::2]]
    demand = {v: float(rng.uniform(0.5, 1.5)) for v in G.nodes() if v not in supply}
    return G, modules, supply, demand


def service_loss(G: nx.Graph, supply: list[int], demand: dict[int, float]) -> float:
    """Fraction of total demand at nodes that are up but cannot reach any supply node (a failed node's own
    demand is the failure itself, not downstream service loss)."""
    reach: set[int] = set()
    for s in supply:
        if s in G:
            reach |= nx.node_connected_component(G, s)
    total = sum(demand.values())
    return float(sum(w for v, w in demand.items() if v in G and v not in reach) / total)


def _traffic(G: nx.Graph, supply: list[int], demand: dict[int, float], scale: float, rng) -> dict[tuple[int, int], float]:
    load: dict[tuple[int, int], float] = {tuple(sorted(e)): 0.0 for e in G.edges()}
    paths = nx.multi_source_dijkstra_path(G, [s for s in supply if s in G]) if any(s in G for s in supply) else {}
    for v, w in demand.items():
        p = paths.get(v)
        if p is None:
            continue
        for a, b in zip(p[:-1], p[1:], strict=True):
            load[tuple(sorted((a, b)))] += w
    return {e: float(x * scale * rng.lognormal(0, 0.1)) for e, x in load.items()}


def _apply_change(G, modules, supply, demand, kind, target, control, rng) -> tuple[list, list, dict[int, float], Any]:
    """Return (removed edges, added edges, demand multipliers, stress element)."""
    mod = modules[target]
    nxt = modules[(target + 1) % len(modules)]
    prv = modules[target - 1]
    inter = [e for e in G.edges() if (e[0] in mod) != (e[1] in mod) and (e[0] in nxt or e[1] in nxt or
                                                                         e[0] in prv or e[1] in prv)]
    inter.sort()
    mult: dict[int, float] = {}
    if kind == "path_removal":
        # remove all but one link on each side of the module; stress: the last link toward supply fails
        keep = [inter[0]] if inter else []
        removed = [e for e in inter if e not in keep]
        stress = ("edge", keep[0]) if keep else ("edge", inter[0])
        if control:  # benign: remove the same number of intra-module edges that leave the module 2-connected
            removed = _benign_removals(G, mod, len(removed), rng)
        return removed, [], mult, stress
    if kind == "shared_dependency":
        # links of the module are rewired so that they all pass through one gateway node
        gw = mod[0]
        removed = [e for e in inter if gw not in e]
        added = [(gw, (e[1] if e[0] in mod else e[0])) for e in removed]
        added = [tuple(sorted(e)) for e in added if not G.has_edge(*e)]
        stress = ("node", gw)
        if control:
            removed = _benign_removals(G, mod, len(removed), rng)
            added = _benign_additions(G, mod, len(added), rng)
            stress = ("node", gw)
        return removed, added, mult, stress
    # load concentration: the module's demand triples; at the stress every link above its capacity fails
    mult = {v: 3.0 for v in mod if v in demand} if not control else {}
    stress = ("overload", None)
    removed = [] if not control else _benign_removals(G, mod, 0, rng)
    return removed, [], mult, stress


def _benign_removals(G: nx.Graph, mod: list[int], k: int, rng) -> list:
    cand = [e for e in G.edges() if e[0] in mod and e[1] in mod]
    rng.shuffle(cand)
    out, H = [], G.copy()
    for e in cand:
        if len(out) >= k:
            break
        H.remove_edge(*e)
        if nx.is_connected(H) and nx.node_connectivity(H.subgraph(mod)) >= 2:
            out.append(tuple(sorted(e)))
        else:
            H.add_edge(*e)
    return out


def _benign_additions(G: nx.Graph, mod: list[int], k: int, rng) -> list:
    out = []
    tries = 0
    while len(out) < k and tries < 100 * (k + 1):
        tries += 1
        u, v = (int(x) for x in rng.choice(mod, 2, replace=False))
        e = tuple(sorted((u, v)))
        if not G.has_edge(*e) and e not in out:
            out.append(e)
    return out


def generate_run(f: Family, seed: int, change_kind: str, control: bool, split: str, cfg: StudyConfig) -> Run:
    rng = np.random.default_rng([seed, FAMILIES.index(f), CHANGE_TYPES.index(change_kind)])
    G0, modules, supply, demand = _base_network(f, rng)
    lo, hi = cfg.test_window if split == "test" else cfg.calibration_window
    change_day = int(rng.integers(max(lo, 14) + 1, hi - cfg.lag_range[1] - cfg.restoration_days - 1))
    lag = int(rng.integers(cfg.lag_range[0], cfg.lag_range[1] + 1))
    target = int(rng.choice(range(1, len(modules), 2)))  # a module without its own supply node
    removed, added, mult, stress = _apply_change(G0, modules, supply, demand, change_kind, target, control,
                                                 np.random.default_rng([seed, 7]))
    stress_day = change_day + lag
    obs_rng = np.random.default_rng([seed, FAMILIES.index(f), CHANGE_TYPES.index(change_kind), 99])  # same for control
    churn_pool = [e for e in G0.edges() if e not in removed]
    churned: set = set()
    truth: list[nx.Graph] = []
    observations: list[Observation] = []
    failed_until = -1
    failed_elem: Any = None
    capacity: dict[tuple[int, int], float] = {}
    losses = []
    for day in range(cfg.days):
        G = G0.copy()
        if day >= change_day:
            G.remove_edges_from(removed)
            G.add_edges_from(added)
        # benign churn: a few redundant intra-module edges are down for a day, never bridges
        churned = set()
        for e in churn_pool:
            if obs_rng.random() < cfg.churn_rate and G.has_edge(*e):
                G.remove_edge(*e)
                if nx.is_connected(G):
                    churned.add(e)
                else:
                    G.add_edge(*e)
        dem = {v: w * (mult.get(v, 1.0) if day >= change_day else 1.0) for v, w in demand.items()}
        season = 1.0 + 0.3 * math.sin(2 * math.pi * day / 7)
        traffic = _traffic(G, supply, dem, season, obs_rng)
        if day < 14:  # link capacity: 1.8x the largest load seen in the first two weeks
            for e, x in traffic.items():
                capacity[e] = max(capacity.get(e, 0.0), 1.8 * x)
        if day == stress_day:
            kind, elem = stress
            if kind == "overload":
                failed_elem = ("edges", [e for e, x in traffic.items() if x > capacity.get(e, float("inf"))])
            else:
                failed_elem = stress
            failed_until = day + cfg.restoration_days
        if failed_elem is not None and day <= failed_until:
            if failed_elem[0] == "edge" and G.has_edge(*failed_elem[1]):
                G.remove_edge(*failed_elem[1])
            elif failed_elem[0] == "edges":
                G.remove_edges_from([e for e in failed_elem[1] if G.has_edge(*e)])
            elif failed_elem[0] == "node" and failed_elem[1] in G:
                G.remove_node(failed_elem[1])
            traffic = _traffic(G, supply, dem, season, obs_rng)
        loss = service_loss(G, supply, demand)
        losses.append(loss)
        truth.append(G)
        observed = [e for e in G.edges() if obs_rng.random() >= cfg.missing_rate]
        delay = int(obs_rng.integers(0, cfg.ingestion_delay_max + 1))
        observations.append(Observation(day=day, ingested_day=day + delay, edges=[tuple(sorted(e)) for e in observed],
                                        traffic={e: traffic[e] for e in map(lambda x: tuple(sorted(x)), observed)
                                                 if e in traffic}, observed_loss=loss))
    onset = next((d for d, x in enumerate(losses) if x > 0), None)
    impact = {"onset_day": onset, "max_loss": float(max(losses)), "loss_by_day": losses,
              "restored_day": (next((d for d in range(onset, cfg.days) if losses[d] == 0), None)
                               if onset is not None else None)}
    change = {"day": change_day, "kind": change_kind, "benign_control": control, "module": target,
              "edits": len(removed) + len(added) + len(mult), "stress_day": stress_day, "stress": str(stress)}
    rid = f"{f.name}-s{seed}-{change_kind}-{'ctl' if control else 'chg'}"
    return Run(rid, f.name, seed, control, split, supply, demand, observations, RunLabels(change, impact), truth)


def generate(cfg: StudyConfig) -> list[Run]:
    fam = {f.name: f for f in FAMILIES}
    runs = []
    for split, names, seeds in (("calibration", cfg.calibration_families, cfg.calibration_seeds),
                                ("test", cfg.test_families, cfg.test_seeds)):
        for name in names:
            for seed in seeds:
                kind = CHANGE_TYPES[(seed + FAMILIES.index(fam[name])) % len(CHANGE_TYPES)]
                for control in (False, True):
                    runs.append(generate_run(fam[name], seed, kind, control, split, cfg))
    return runs


# ============================================================================ detectors (labels never passed in)
def visible(observations: list[Observation], day: int) -> list[Observation]:
    """Observations a monitor can use when deciding on ``day``: ingested by then."""
    return [o for o in observations if o.ingested_day <= day]


def _graph(o: Observation) -> nx.Graph:
    G = nx.Graph()
    G.add_edges_from(o.edges)
    return G


def _robust_z(history: list[float], x: float) -> float:
    h = np.asarray(history[-14:], float)
    if h.size < 5:
        return 0.0
    med = float(np.median(h))
    mad = float(np.median(np.abs(h - med))) * 1.4826
    return (x - med) / max(mad, 1e-9 * max(1.0, abs(med)), 1e-6)


def _stat_persistence(G, o, prev):
    return o.observed_loss


def _stat_traffic(G, o, prev):
    return max(o.traffic.values(), default=0.0)


def _stat_degree(G, o, prev):
    return float(max((d for _, d in G.degree()), default=0))


def _stat_oddball(G, o, prev):
    from ucip.core.registry import get_registry
    from ucip.core.schemas import EngineRequest

    res = get_registry().get("anomaly_detection").execute(EngineRequest(
        engine_id="anomaly_detection", algorithm_id="network_anomalies",
        inputs={"graph": {"edges": [list(e) for e in o.edges]}, "top_k": 1}, seed=0))
    if res.status.value != "succeeded":
        return 0.0
    return float(np.max(np.asarray(res.outputs["scores"], float)))


def _stat_spectral(G, o, prev):
    from ucip.engines._shared.graph_caps import _norm_lap_spectrum, _w1_sorted

    if prev is None:
        return 0.0
    return _w1_sorted(_norm_lap_spectrum(prev), _norm_lap_spectrum(G))


def _roles(G):
    deg = dict(G.degree())
    tri = nx.triangles(G)
    return {v: (min(deg[v], 8), min(tri[v], 6)) for v in G}


def _stat_roles(G, o, prev):
    if prev is None:
        return 0.0
    a, b = _roles(prev), _roles(G)
    common = set(a) & set(b)
    return sum(a[v] != b[v] for v in common) / max(1, len(common))


def _stat_community(G, o, prev):
    from sklearn.metrics import normalized_mutual_info_score

    if prev is None:
        return 0.0
    common = sorted(set(G) & set(prev))

    def lab(H):
        comms = nx.community.louvain_communities(H, seed=0)
        m = {v: i for i, c in enumerate(comms) for v in c}
        return [m[v] for v in common]

    return 1.0 - float(normalized_mutual_info_score(lab(prev), lab(G)))


def _stat_redundancy(G, o, prev):
    return float(len(list(nx.bridges(G))) + len(list(nx.articulation_points(G))))


DETECTORS: dict[str, tuple[Callable, str]] = {
    "persistence": (_stat_persistence, "baseline"), "traffic": (_stat_traffic, "baseline"),
    "degree": (_stat_degree, "baseline"), "oddball": (_stat_oddball, "baseline"),
    "spectral_drift": (_stat_spectral, "structural"), "role_change": (_stat_roles, "structural"),
    "community_drift": (_stat_community, "structural"), "redundancy_loss": (_stat_redundancy, "structural"),
}
DIRECT = {"persistence"}  # thresholded on the raw value, not on a robust z


def score_run(run: Run, detectors: list[str]) -> tuple[dict[str, list[float]], dict[str, dict[str, float]]]:
    """Daily scores per detector, computed only from data visible on each day. Returns scores and cost."""
    raw: dict[str, list[float]] = {d: [] for d in detectors}
    scores: dict[str, list[float]] = {d: [] for d in detectors}
    cost = {d: {"seconds": 0.0} for d in detectors}
    last_used: int | None = None
    prev_G = None
    latest_vals: dict[str, float] = {}
    for day in range(len(run.observations)):
        vis = visible(run.observations, day)
        o = max(vis, key=lambda x: x.day) if vis else None
        if o is None:
            for d in detectors:
                scores[d].append(0.0)
            continue
        if o.day != last_used:  # new data arrived
            G = _graph(o)
            for d in detectors:
                t0 = time.perf_counter()
                latest_vals[d] = DETECTORS[d][0](G, o, prev_G)
                cost[d]["seconds"] += time.perf_counter() - t0
            prev_G, last_used = G, o.day
            for d in detectors:
                x = latest_vals[d]
                scores[d].append(x if d in DIRECT else _robust_z(raw[d], x))
                raw[d].append(x)
        else:  # no new data: the monitor repeats yesterday's decision input
            for d in detectors:
                scores[d].append(scores[d][-1] if scores[d] else 0.0)
    return scores, cost


def combined(scores: dict[str, list[float]], members: list[str]) -> list[float]:
    return [max(abs(scores[m][t]) for m in members) for t in range(len(scores[members[0]]))]


# ============================================================================ calibration and evaluation
def episodes(alerts: list[bool]) -> list[int]:
    """First day of each run of consecutive alerts (duplicate policy)."""
    return [t for t, a in enumerate(alerts) if a and (t == 0 or not alerts[t - 1])]


def _onset_windows(run: Run, cfg: StudyConfig) -> list[tuple[int, int]]:
    on = run.labels.impact["onset_day"]
    return [] if on is None else [(on - cfg.warning_window, on + cfg.restoration_days)]


def _eval_days(run: Run, cfg: StudyConfig) -> range:
    lo, hi = cfg.test_window if run.split == "test" else cfg.calibration_window
    return range(max(lo, 14), hi)


def calibrate(runs: list[Run], all_scores: dict[str, dict[str, list[float]]], name: str, cfg: StudyConfig) -> float:
    """Smallest threshold whose alerted days outside event windows, per monitored day, stay within budget."""
    vals = []
    for r in runs:
        s = all_scores[r.run_id][name]
        bad = _onset_windows(r, cfg)
        vals += [abs(s[t]) for t in _eval_days(r, cfg) if not any(a <= t <= b for a, b in bad)]
    if not vals:
        return 0.0
    v = np.sort(np.asarray(vals, float))
    allowed = int(math.floor(cfg.false_alarm_budget_per_day * v.size))  # days allowed above the threshold
    # threshold = the value with at most `allowed` values strictly above it
    thr = float(v[v.size - 1 - allowed]) if allowed < v.size else float(v[0]) - 1.0
    return thr


def evaluate(runs: list[Run], all_scores, name: str, thr: float, cfg: StudyConfig, W: int | None = None) -> dict:
    W = cfg.warning_window if W is None else W
    per_run = []
    for r in runs:
        s = all_scores[r.run_id][name]
        days = _eval_days(r, cfg)
        alerts = [abs(s[t]) > thr if t in days else False for t in range(len(s))]
        eps = episodes(alerts)
        on = r.labels.impact["onset_day"]

        def inside(t, on=on):
            return on is not None and on - W <= t <= on + cfg.restoration_days

        warn = [t for t in eps if on is not None and on - W <= t < on]
        late = [t for t in eps if on is not None and on <= t <= on + cfg.restoration_days]
        fa_eps = [t for t in eps if not inside(t)]
        fa_days = sum(1 for t in days if alerts[t] and not inside(t))
        per_run.append({"run_id": r.run_id, "event": on is not None, "warned": bool(warn),
                        "lead": (on - warn[0]) if warn else None, "false_alarms": fa_days,
                        "false_alarm_episodes": len(fa_eps), "late": len(late), "warnings": len(warn),
                        "days": len(days)})
    return {"per_run": per_run, **_summarise(per_run)}


def _summarise(per_run: list[dict]) -> dict:
    ev = [p for p in per_run if p["event"]]
    tp = sum(p["warnings"] > 0 for p in per_run)
    fa_ep = sum(p["false_alarm_episodes"] for p in per_run)
    fa = sum(p["false_alarms"] for p in per_run)
    leads = [p["lead"] for p in ev if p["lead"] is not None]
    return {"events": len(ev), "warned": sum(p["warned"] for p in ev), "missed": sum(not p["warned"] for p in ev),
            "recall": (sum(p["warned"] for p in ev) / len(ev)) if ev else None,
            "precision": tp / (tp + fa_ep) if tp + fa_ep else None,
            "false_alarms_per_day": fa / max(1, sum(p["days"] for p in per_run)),
            "median_lead_days": float(np.median(leads)) if leads else None}


def bootstrap_ci(per_run: list[dict], key: str, n: int, seed: int) -> list[float] | None:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        sample = [per_run[i] for i in rng.integers(0, len(per_run), len(per_run))]
        v = _summarise(sample)[key]
        if v is not None:
            vals.append(v)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if len(vals) > 20 else None


# ============================================================================ policies (simulated benefit)
def simulate_policy(run: Run, policy: str, cfg: StudyConfig, alerts: list[bool] | None = None) -> dict:
    """Replay the run's true graphs under a recovery policy with a fixed edit budget per day.

    no_action: failed elements return after ``restoration_days``. reactive_repair: from loss onset, restore up to
    ``repair_budget`` failed elements per day (needs no detector). alert_reinforce: on the first alert, add up to
    ``repair_budget`` links between the module flagged by redundancy and its neighbours (needs alerts)."""
    losses, cost = [], 0
    added: list[tuple[int, int]] = []
    on = run.labels.impact["onset_day"]
    first_alert = next((t for t, a in enumerate(alerts or []) if a), None)
    for day, G in enumerate(run.truth_graphs):
        H = G.copy()
        if policy == "alert_reinforce" and first_alert is not None and day >= first_alert:
            if not added:
                arts = list(nx.articulation_points(H)) or list(H.nodes())[:1]
                comps = sorted(nx.connected_components(H.copy()), key=len)
                cand = sorted(set(arts))[: cfg.repair_budget]
                for v in cand:
                    for u in sorted(H.nodes()):
                        if u != v and not H.has_edge(u, v) and abs(u - v) > 3:
                            added.append((v, u))
                            break
                del comps
                cost += len(added)
            H.add_edges_from(added)
            # added links are permanent infrastructure; they also exist on later days
        if policy == "reactive_repair" and on is not None and day >= on:
            H = _restore(run, day, H)
            if day < (run.labels.impact["restored_day"] or cfg.days):
                cost += cfg.repair_budget
        losses.append(service_loss(H, run.supply, run.demand))
    area = float(sum(losses))
    first = next((d for d, x in enumerate(losses) if x > 0), None)
    rest = next((d for d in range(first, len(losses)) if losses[d] == 0), None) if first is not None else None
    return {"loss_area": area, "max_loss": float(max(losses)), "restoration_days": (rest - first) if first is not None
            and rest is not None else (0 if first is None else None), "cost_edits": cost}


def _restore(run: Run, day: int, H: nx.Graph) -> nx.Graph:
    """Reactive repair: rebuild the graph of the last loss-free day (bounded by the per-day budget in edits)."""
    on = run.labels.impact["onset_day"]
    ref = run.truth_graphs[max(0, on - 1)]
    missing = [e for e in ref.edges() if not H.has_edge(*e)]
    H = H.copy()
    for e in missing[:2]:
        H.add_edge(*e)
    return H


# ============================================================================ study
def run_study(cfg: StudyConfig = StudyConfig(), out_dir: str | Path | None = None, progress=None) -> dict:
    t_start = time.perf_counter()
    protocol = EvalProtocol(warning_window=cfg.warning_window)
    protocol_digest = _digest(asdict(protocol))
    runs = generate(cfg)
    cal = [r for r in runs if r.split == "calibration"]
    test = [r for r in runs if r.split == "test"]
    split_check = {"families_disjoint": not ({r.family for r in cal} & {r.family for r in test}),
                   "seeds_disjoint": not ({r.seed for r in cal} & {r.seed for r in test}),
                   "test_changes_in_later_window": all(r.labels.change["day"] >= cfg.test_window[0] for r in test)}
    data_digest = _digest([[r.run_id, [[o.day, o.ingested_day, o.edges, sorted(o.traffic.items())]
                                       for o in r.observations]] for r in runs])
    labels_digest = _digest([[r.run_id, asdict(r.labels)] for r in runs])
    names = list(DETECTORS)
    all_scores: dict[str, dict[str, list[float]]] = {}
    cost = {d: 0.0 for d in names}
    for i, r in enumerate(runs):
        if progress:
            progress(i / len(runs), r.run_id)
        s, c = score_run(r, names)
        all_scores[r.run_id] = s
        for d in names:
            cost[d] += c[d]["seconds"]
    structural = [d for d, (_, kind) in DETECTORS.items() if kind == "structural"]
    baseline_traffic_degree = ["traffic", "degree"]
    for r in runs:
        s = all_scores[r.run_id]
        s["structural_combined"] = combined(s, structural)
        s["traffic_or_degree"] = combined(s, baseline_traffic_degree)
        for drop in structural:
            s[f"ablate_{drop}"] = combined(s, [m for m in structural if m != drop])
    evaluated = names + ["structural_combined", "traffic_or_degree"] + [f"ablate_{d}" for d in structural]
    # ---- freeze thresholds on calibration only
    thresholds = {d: calibrate(cal, all_scores, d, cfg) for d in evaluated}
    frozen = {"thresholds": thresholds, "false_alarm_budget_per_day": cfg.false_alarm_budget_per_day,
              "protocol_digest": protocol_digest}
    frozen["digest"] = _digest(frozen)
    # ---- evaluate on the held-out test split
    results = {}
    for d in evaluated:
        ev = evaluate(test, all_scores, d, thresholds[d], cfg)
        ev["ci95"] = {k: bootstrap_ci(ev["per_run"], k, cfg.n_bootstrap, 11)
                      for k in ("recall", "precision", "false_alarms_per_day", "median_lead_days")}
        ev["calibration_false_alarms_per_day"] = evaluate(cal, all_scores, d, thresholds[d], cfg)["false_alarms_per_day"]
        # post hoc, NOT deployable: threshold set on the test split itself to meet the budget there
        tm = evaluate(test, all_scores, d, calibrate(test, all_scores, d, cfg), cfg)
        ev["post_hoc_test_matched"] = {"recall": tm["recall"], "false_alarms_per_day": tm["false_alarms_per_day"]}
        results[d] = ev
    # ---- sensitivity: warning window and false-alarm budget
    sens = []
    for W in (5, 10, 15):
        for budget in (0.02, 0.05, 0.1):
            c2 = StudyConfig(**{**asdict(cfg), "warning_window": W, "false_alarm_budget_per_day": budget})
            row = {"warning_window": W, "budget": budget}
            for d in ("structural_combined", "traffic_or_degree", "persistence", "oddball"):
                thr = calibrate(cal, all_scores, d, c2)
                e = evaluate(test, all_scores, d, thr, c2, W)
                row[d] = {"recall": e["recall"], "false_alarms_per_day": e["false_alarms_per_day"]}
            sens.append(row)
    # ---- policies: identical budgets and seeds, paired by run
    policy_rows = []
    for r in test:
        if r.labels.impact["onset_day"] is None:
            continue
        s = all_scores[r.run_id]["structural_combined"]
        days = _eval_days(r, cfg)
        alerts = [abs(s[t]) > thresholds["structural_combined"] if t in days else False for t in range(len(s))]
        row = {"run_id": r.run_id}
        for pol in ("no_action", "reactive_repair", "alert_reinforce"):
            row[pol] = simulate_policy(r, pol, cfg, alerts if pol == "alert_reinforce" else None)
        policy_rows.append(row)

    def pol_summary(pol):
        if not policy_rows:
            return None
        a = [row[pol]["loss_area"] for row in policy_rows]
        return {"mean_loss_area": float(np.mean(a)), "mean_cost": float(np.mean([row[pol]["cost_edits"]
                                                                               for row in policy_rows])),
                "mean_restoration_days": float(np.mean([row[pol]["restoration_days"] or 0 for row in policy_rows]))}

    policies = {p: pol_summary(p) for p in ("no_action", "reactive_repair", "alert_reinforce")}
    # ---- memory of one scoring pass per detector family (tracemalloc, Python allocations only)
    mem = {}
    probe = test[0]
    for d in names:
        tracemalloc.start()
        score_run(probe, [d])
        mem[d] = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    tgb = {"status": "skipped",
           "reason": "temporal link prediction is optional and separate from this resilience study; the TGB package "
                     "is not installed and no download was attempted (no licensed copy in the offline environment)",
           "claim": "none: link prediction on public data would not validate outage warning"}
    best_baseline = max(("persistence", "traffic", "degree", "oddball", "traffic_or_degree"),
                        key=lambda d: (results[d]["recall"] or 0, -results[d]["false_alarms_per_day"]))
    sc = results["structural_combined"]
    bb = results[best_baseline]
    paired = _paired_recall_difference(sc["per_run"], bb["per_run"], cfg.n_bootstrap)
    if paired["ci95"] is not None and paired["ci95"][0] > 0:
        verdict = "structural change warned more events than the best baseline at the same calibrated budget"
    elif (sc["recall"] or 0) > (bb["recall"] or 0):
        verdict = ("structural change warned more events than the best baseline, but the paired interval includes "
                   "zero: not distinguishable with this many independent events")
    else:
        verdict = "structural change did not beat the best baseline at the same calibrated budget"
    negative = [f"{d}: recall {results[d]['recall']} at {results[d]['false_alarms_per_day']:.3f} false alarms/day"
                for d in structural if (results[d]["recall"] or 0) <= (bb["recall"] or 0)]
    over = [d for d in evaluated if results[d]["false_alarms_per_day"] > 2 * cfg.false_alarm_budget_per_day]
    res = {"schema": SCHEMA, "config": asdict(cfg), "protocol": asdict(protocol), "protocol_digest": protocol_digest,
           "split_check": split_check, "n_runs": {"calibration": len(cal), "test": len(test)},
           "events": {"calibration": sum(r.labels.impact["onset_day"] is not None for r in cal),
                      "test": sum(r.labels.impact["onset_day"] is not None for r in test),
                      "test_controls_with_loss": sum(r.control and r.labels.impact["onset_day"] is not None
                                                     for r in test)},
           "frozen_calibration": frozen,
           "detectors": {d: {k: v for k, v in results[d].items() if k != "per_run"} for d in evaluated},
           "per_run": {d: results[d]["per_run"] for d in ("structural_combined", best_baseline)},
           "best_baseline": best_baseline, "verdict": verdict, "paired_vs_best_baseline": paired, "negative_results": negative,
           "over_budget_on_test": over, "sensitivity": sens,
           "policy_benefit": {"note": "simulated policy outcomes on test events, paired by run; separate from detector "
                                      "performance", "summary": policies, "per_run": policy_rows},
           "runtime_s": {d: cost[d] for d in names}, "peak_python_memory_mib_one_run": mem,
           "temporal_link_prediction": tgb,
           "evidence": {"data_digest": data_digest, "labels_digest": labels_digest,
                        "calibration_digest": frozen["digest"], "code_fingerprint": _code_fingerprint()},
           "limitations": ["synthetic networks and simulated service loss only; no claim about real outages",
                           "small example: few independent graphs, so intervals are wide",
                           "detectors see daily snapshots; sub-daily dynamics are not modelled"]}
    res["results_digest"] = _digest({k: v for k, v in res.items() if k not in ("runtime_s",
                                                                                "peak_python_memory_mib_one_run")})
    res["wall_s"] = time.perf_counter() - t_start
    if out_dir is not None:
        export(res, all_scores, test, Path(out_dir))
    return res


def _paired_recall_difference(a: list[dict], b: list[dict], n: int) -> dict:
    """Recall difference on the same events, bootstrapped over events (paired)."""
    ia = {p["run_id"]: p for p in a if p["event"]}
    ib = {p["run_id"]: p for p in b if p["event"]}
    ids = sorted(ia)
    d = np.array([float(ia[i]["warned"]) - float(ib[i]["warned"]) for i in ids])
    if d.size == 0:
        return {"difference": None, "ci95": None, "n_events": 0}
    rng = np.random.default_rng(13)
    boots = [float(d[rng.integers(0, d.size, d.size)].mean()) for _ in range(n)]
    return {"difference": float(d.mean()), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "n_events": int(d.size)}


def _code_fingerprint() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ============================================================================ export and replay
def export(res: dict, all_scores, test: list[Run], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=_jsonable))
    (out / "replay.json").write_text(json.dumps({"schema": SCHEMA, "config": res["config"],
                                                 "results_digest": res["results_digest"],
                                                 "command": "ucip study-verify " + str(out)}, indent=2))
    ev = [r for r in test if r.labels.impact["onset_day"] is not None and not r.control]
    if ev:
        r = ev[0]
        on = r.labels.impact["onset_day"]
        series = {d: all_scores[r.run_id][d] for d in ("structural_combined", "traffic_or_degree")}
        (out / "figures" / "example_scores.svg").write_text(_svg_lines(series, on, r.labels.change["day"],
                                                                       f"Scores for {r.run_id}"))
    det = res["detectors"]
    lines = [f"# Structural change as early warning of simulated service loss ({res['config']['label']})", "",
             "Generated by `ucip.studies.structural_change` (do not edit). Synthetic data only; this does not "
             "predict real outages.", "", f"**Verdict:** {res['verdict']} (best baseline: `{res['best_baseline']}`; paired recall difference "
             f"{_f(res['paired_vs_best_baseline']['difference'])}, 95% CI {_ci(res['paired_vs_best_baseline']['ci95'])}"
             f", {res['paired_vs_best_baseline']['n_events']} events).",
             "", "## Protocol (fixed before evaluation)", ""]
    lines += [f"* {k}: {v}" for k, v in res["protocol"].items()]
    lines += ["", f"Split check: {res['split_check']}. Runs: {res['n_runs']}. Events: {res['events']}.",
              f"Calibration frozen before test scoring: digest `{res['frozen_calibration']['digest'][:16]}`, budget "
              f"{res['config']['false_alarm_budget_per_day']} false alarms/day.", "",
              "## Detector performance on the held-out test split (95% bootstrap over runs)", "",
              "| detector | recall | 95% CI | precision | false alarms/day | calib. FA/day | median lead (days) | missed |",
              "|---|---|---|---|---|---|---|---|"]
    for d, v in det.items():
        ci = v["ci95"]["recall"]
        lines.append(f"| {d} | {_f(v['recall'])} | {_ci(ci)} | {_f(v['precision'])} | {v['false_alarms_per_day']:.3f} | "
                     f"{v['calibration_false_alarms_per_day']:.3f} | {_f(v['median_lead_days'])} | {v['missed']} |")
    lines += ["", "## Post hoc: thresholds matched to the budget on the test split (not deployable)", "",
              "Calibration-to-test shift can push a frozen threshold over budget. This table re-sets each threshold "
              "on the test split itself so every detector meets the budget there; it is a diagnostic only.", "",
              "| detector | recall | false alarms/day |", "|---|---|---|"]
    for d, v in det.items():
        pm = v["post_hoc_test_matched"]
        lines.append(f"| {d} | {_f(pm['recall'])} | {pm['false_alarms_per_day']:.3f} |")
    lines += ["", "## Negative results", ""] + ([f"* {x}" for x in res["negative_results"]] or ["* none"])
    if res["over_budget_on_test"]:
        lines.append(f"* exceeded twice the false-alarm budget on test: {', '.join(res['over_budget_on_test'])}")
    lines += ["", "## Sensitivity (recall / false alarms per day)", "",
              "| W | budget | structural_combined | traffic_or_degree | persistence | oddball |", "|---|---|---|---|---|---|"]
    for row in res["sensitivity"]:
        cells = [f"{_f(row[d]['recall'])} / {row[d]['false_alarms_per_day']:.3f}"
                 for d in ("structural_combined", "traffic_or_degree", "persistence", "oddball")]
        lines.append(f"| {row['warning_window']} | {row['budget']} | " + " | ".join(cells) + " |")
    lines += ["", "## Simulated policy benefit (separate from detection; paired by run, equal budgets)", ""]
    for p, v in res["policy_benefit"]["summary"].items():
        lines.append(f"* {p}: {v}")
    lines += ["", "## Cost", "", f"Scoring time (s, all runs): {res['runtime_s']}",
              f"Peak Python allocation for one run (MiB): {res['peak_python_memory_mib_one_run']}", "",
              "## Temporal link prediction", "", f"{res['temporal_link_prediction']}", "", "## Evidence", "",
              f"{res['evidence']}", f"Results digest `{res['results_digest']}`; replay with `ucip study-verify {out}`.",
              "", "## Limitations", ""] + [f"* {x}" for x in res["limitations"]]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def _f(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def _ci(ci) -> str:
    return "n/a" if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def _svg_lines(series: dict[str, list[float]], onset: int, change: int, title: str) -> str:
    W, H, pad = 640, 260, 30
    n = len(next(iter(series.values())))
    ymax = max(max(map(abs, s)) for s in series.values()) or 1.0
    colors = ["#1f77b4", "#ff7f0e"]

    def pt(t, y):
        return f"{pad + t * (W - 2 * pad) / max(1, n - 1):.1f},{H - pad - abs(y) * (H - 2 * pad) / ymax:.1f}"

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><title>{title}</title>',
             f'<text x="{pad}" y="16" font-size="12">{title}</text>']
    for x, lab, col in ((change, "change", "#888"), (onset, "loss onset", "#d62728")):
        xs = pad + x * (W - 2 * pad) / max(1, n - 1)
        parts.append(f'<line x1="{xs:.1f}" y1="{pad}" x2="{xs:.1f}" y2="{H - pad}" stroke="{col}" stroke-dasharray="4"/>'
                     f'<text x="{xs + 3:.1f}" y="{pad + 10}" font-size="10">{lab}</text>')
    for (name, s), col in zip(series.items(), colors, strict=False):
        parts.append(f'<polyline fill="none" stroke="{col}" points="{" ".join(pt(t, y) for t, y in enumerate(s))}"/>')
        parts.append(f'<text x="{W - 200}" y="{20 + 14 * colors.index(col)}" font-size="11" fill="{col}">{name}</text>')
    parts.append("</svg>")
    return "".join(parts)


def verify(out_dir: str | Path) -> dict:
    """Clean replay: regenerate everything from the stored config and compare the results digest."""
    rec = json.loads((Path(out_dir) / "replay.json").read_text())
    cfg_d = rec["config"]
    cfg = StudyConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg_d.items()})
    res = run_study(cfg)
    return {"expected": rec["results_digest"], "observed": res["results_digest"],
            "reproduced": res["results_digest"] == rec["results_digest"]}
