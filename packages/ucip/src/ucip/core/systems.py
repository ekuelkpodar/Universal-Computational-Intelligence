"""Canonical, versioned representations of computational systems.

Each representation is small and capability-specific; they compose by reference (ids)
rather than through one monolithic schema. All carry ``schema_version`` for migration.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import networkx as nx
from pydantic import Field, model_validator

from ucip.core.schemas import SCHEMA_VERSION, Spec, new_id, utcnow


class _Versioned(Spec):
    schema_version: str = SCHEMA_VERSION


class Quantity(Spec):
    value: float | list[float] | None = None
    unit: str | None = Field(None, description="UCUM / SI unit string, e.g. 'm/s'")
    uncertainty: float | None = None


class Parameter(_Versioned):
    name: str
    value: float | None = None
    unit: str | None = None
    lower: float | None = None
    upper: float | None = None
    prior: dict[str, Any] | None = Field(None, description="e.g. {'dist': 'normal', 'mu': 0, 'sigma': 1}")
    description: str = ""
    fixed: bool = False


class Entity(_Versioned):
    id: str
    type: str = "entity"
    attributes: dict[str, Any] = {}
    scale: str | None = Field(None, description="micro | meso | macro or domain-specific level")
    coordinates: list[float] | None = None


class Relationship(_Versioned):
    source: str
    target: str
    type: str = "related_to"
    weight: float | None = None
    directed: bool = True
    attributes: dict[str, Any] = {}
    time: float | None = None
    layer: str | None = None


class NetworkDefinition(_Versioned):
    """Graph data: nodes and edges. Interoperates with NetworkX without losing attributes."""

    directed: bool = False
    multigraph: bool = False
    nodes: list[Entity] = []
    edges: list[Relationship] = []
    attributes: dict[str, Any] = {}

    @model_validator(mode="after")
    def _endpoints_exist(self) -> NetworkDefinition:
        ids = {n.id for n in self.nodes}
        if ids:
            bad = [(e.source, e.target) for e in self.edges if e.source not in ids or e.target not in ids]
            if bad:
                raise ValueError(f"edges reference unknown nodes: {bad[:5]}")
        return self

    def to_networkx(self) -> nx.Graph:
        cls = {(False, False): nx.Graph, (True, False): nx.DiGraph, (False, True): nx.MultiGraph,
               (True, True): nx.MultiDiGraph}[(self.directed, self.multigraph)]
        g = cls(**self.attributes)
        for n in self.nodes:
            g.add_node(n.id, type=n.type, **n.attributes)
        for e in self.edges:
            attrs = dict(e.attributes)
            if e.weight is not None:
                attrs["weight"] = e.weight
            if e.type != "related_to":
                attrs["type"] = e.type
            g.add_edge(e.source, e.target, **attrs)
        return g

    @classmethod
    def from_networkx(cls, g: nx.Graph) -> NetworkDefinition:
        nodes = [Entity(id=str(n), type=str(d.get("type", "node")), attributes={k: v for k, v in d.items() if k != "type"})
                 for n, d in g.nodes(data=True)]
        edges = []
        for u, v, d in g.edges(data=True):
            d = dict(d)
            w = d.pop("weight", None)
            t = d.pop("type", "related_to")
            edges.append(Relationship(source=str(u), target=str(v), weight=w, type=t, directed=g.is_directed(), attributes=d))
        return cls(directed=g.is_directed(), multigraph=g.is_multigraph(), nodes=nodes, edges=edges,
                   attributes=dict(g.graph))


def _check_node_ids(edges, nodes, what: str) -> None:
    """Node ids are free-form (Any), so the finite-float rule does not reach them: a NaN id never equals itself
    and breaks every lookup, and an infinite id is never meant."""
    for e in edges or []:
        for v in tuple(e)[:2]:
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"{what}: node id {v!r} is not a usable node identifier")
    for v in nodes or []:
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"{what}: node id {v!r} is not a usable node identifier")


class GraphInput(Spec):
    """Lightweight graph input used by engine algorithms: edge list with optional per-edge weights.

    Edges may mix ``[u, v]`` and ``[u, v, w]``; an edge without a weight counts as weight 1 in weighted
    algorithms. ``node_attributes`` attaches scalar attributes to nodes (keys are node ids; JSON object keys
    are strings, so ``"3"`` also matches the integer node ``3``). ``edge_attributes`` does the same for edges,
    keyed ``"u|v"``.
    """

    edges: list[tuple[Any, Any] | tuple[Any, Any, float]] = Field(..., description="[[u, v] or [u, v, w], ...]")
    nodes: list[Any] | None = None
    directed: bool = False
    node_attributes: dict[str, dict[str, float | int | str | bool]] | None = Field(
        None, description="{node_id: {attribute: scalar}}")
    edge_attributes: dict[str, dict[str, float | int | str | bool]] | None = Field(
        None, description="{'u|v': {attribute: scalar}}; 'weight' here is rejected (give it in the edge list)")

    @model_validator(mode="after")
    def _finite_node_ids(self):
        _check_node_ids(self.edges, self.nodes, "graph")
        return self

    def to_networkx(self) -> nx.Graph:
        g = nx.DiGraph() if self.directed else nx.Graph()
        if self.nodes:
            g.add_nodes_from(self.nodes)
        for e in self.edges:
            if len(e) == 3:
                g.add_edge(e[0], e[1], weight=float(e[2]))
            elif len(e) == 2:
                g.add_edge(e[0], e[1])
            else:
                raise ValueError("edges must be [u, v] or [u, v, w]")
        if self.node_attributes:
            by_key = {str(n): n for n in g.nodes()}
            unknown = [k for k in self.node_attributes if k not in by_key]
            if unknown:
                raise ValueError(f"node_attributes for unknown nodes: {unknown[:10]}")
            for k, attrs in self.node_attributes.items():
                g.nodes[by_key[k]].update(attrs)
        if self.edge_attributes:
            by_key = {f"{u}|{v}": (u, v) for u, v in g.edges()}
            if not g.is_directed():
                by_key.update({f"{v}|{u}": (u, v) for u, v in g.edges()})
            for k, attrs in self.edge_attributes.items():
                if k not in by_key:
                    raise ValueError(f"edge_attributes for unknown edge '{k}'")
                if "weight" in attrs:
                    raise ValueError("give edge weights in the edge list, not in edge_attributes")
                g.edges[by_key[k]].update(attrs)
        return g


class TemporalNetwork(_Versioned):
    """Event-driven representation: timestamped (u, v, t[, duration]) contacts."""

    events: list[tuple[Any, Any, float]] = []
    directed: bool = False
    nodes: list[Any] | None = None

    @model_validator(mode="after")
    def _finite_node_ids(self):
        _check_node_ids(self.events, self.nodes, "temporal network")
        return self

    def snapshots(self, window: float, t0: float | None = None) -> list[tuple[float, nx.Graph]]:
        """Half-open windows [start + b*window, start + (b+1)*window). Events before ``start`` are not included."""
        if not self.events:
            return []
        ts = [e[2] for e in self.events]
        start = min(ts) if t0 is None else t0
        bins = [window_index(t, start, window) for t in ts]
        n_bins = max(bins) + 1 if max(bins) >= 0 else 0
        members: list[list[tuple[Any, Any]]] = [[] for _ in range(n_bins)]
        for (u, v, _), b in zip(self.events, bins, strict=True):
            if b >= 0:
                members[b].append((u, v))
        out = []
        for b in range(n_bins):
            g = nx.DiGraph() if self.directed else nx.Graph()
            if self.nodes:
                g.add_nodes_from(self.nodes)
            g.add_edges_from(members[b])
            out.append((start + b * window, g))
        return out


def window_index(t: float, start: float, window: float, rel_tol: float = 1e-9) -> int:
    """Index b of the half-open window [start + b*window, start + (b+1)*window) containing t.

    Window bounds written in decimal (0.1, 0.3, ...) are not exact in binary floating point: 3 * 0.1 exceeds 0.3 and
    0.3 / 0.1 is 2.9999999999999996, so comparing against computed bounds puts an event at t = 0.3 into the window
    that ends at 0.3. A quotient within ``rel_tol`` of an integer is taken to lie on that boundary, which belongs to
    the later window. Returns a negative index for t < start."""
    q = (t - start) / window
    r = round(q)
    if abs(q - r) <= rel_tol * max(1.0, abs(q)):
        return int(r)
    return int(math.floor(q))


class MultilayerNetwork(_Versioned):
    layers: dict[str, NetworkDefinition]
    interlayer_edges: list[Relationship] = Field(default_factory=list, description="edges with attributes.source_layer/target_layer")
    multiplex: bool = True


class HypergraphDefinition(_Versioned):
    nodes: list[Any] = []
    hyperedges: list[list[Any]] = []
    weights: list[float] | None = None

    def incidence_matrix(self):
        import numpy as np

        idx = {n: i for i, n in enumerate(self.nodes or sorted({v for e in self.hyperedges for v in e}, key=str))}
        m = np.zeros((len(idx), len(self.hyperedges)))
        for j, e in enumerate(self.hyperedges):
            for v in e:
                m[idx[v], j] = 1.0
        return m


class EquationDefinition(_Versioned):
    id: str = Field(default_factory=lambda: new_id("eq"))
    lhs: str = Field(..., description="e.g. 'dx/dt' or 'y'")
    rhs: str = Field(..., description="safe-parsed expression")
    variables: list[str] = []
    parameters: dict[str, float] = {}
    units: dict[str, str] = {}
    latex: str | None = None


class DynamicModel(_Versioned):
    """Continuous-time ODE model: d state/dt = rhs(state, t; parameters)."""

    id: str = Field(default_factory=lambda: new_id("dyn"))
    name: str = "model"
    state_variables: list[str]
    equations: dict[str, str] = Field(..., description="state variable -> RHS expression")
    parameters: dict[str, float] = {}
    initial_conditions: dict[str, float] = {}
    time_variable: str = "t"
    units: dict[str, str] = {}
    assumptions: list[str] = []

    @model_validator(mode="after")
    def _consistent(self) -> DynamicModel:
        missing = set(self.state_variables) - set(self.equations)
        if missing:
            raise ValueError(f"no equation for state variables: {sorted(missing)}")
        return self


class Observation(_Versioned):
    variable: str
    times: list[float] | None = None
    values: list[float]
    unit: str | None = None
    noise_std: float | None = None
    source: str | None = None


class Constraint(_Versioned):
    expression: str = Field(..., description="safe-parsed relational expression, e.g. 'x + y <= 10'")
    kind: Literal["equality", "inequality", "conservation", "bound", "logical"] = "inequality"
    description: str = ""


class SystemState(_Versioned):
    time: float | None = None
    values: dict[str, float] = {}
    uncertainty: dict[str, float] = {}


class SystemDefinition(_Versioned):
    id: str = Field(default_factory=lambda: new_id("sys"))
    name: str
    domain: str | None = None
    entities: list[Entity] = []
    relationships: list[Relationship] = []
    state_variables: list[str] = []
    parameters: list[Parameter] = []
    constraints: list[Constraint] = []
    equations: list[EquationDefinition] = []
    observations: list[Observation] = []
    initial_state: SystemState | None = None
    boundary_conditions: dict[str, Any] = {}
    feedback_loops: list[list[str]] = []
    scales: list[str] = []
    assumptions: list[str] = []
    ontology_terms: dict[str, str] = {}
    provenance: dict[str, Any] = {}


class ExperimentDefinition(_Versioned):
    id: str = Field(default_factory=lambda: new_id("exp"))
    name: str
    description: str = ""
    design: Literal["single", "factorial", "sweep", "randomized", "repeated", "benchmark"] = "single"
    engine_id: str | None = None
    algorithm_id: str | None = None
    factors: dict[str, list[Any]] = {}
    fixed_parameters: dict[str, Any] = {}
    repetitions: int = 1
    seed: int | None = 0
    metrics: list[str] = []


class Evidence(_Versioned):
    id: str = Field(default_factory=lambda: new_id("ev"))
    hypothesis_id: str | None = None
    kind: Literal["supporting", "contradicting", "inconclusive"]
    description: str
    execution_id: str | None = None
    metric: str | None = None
    value: float | None = None
    quality: Literal["low", "moderate", "high"] = "moderate"
    source: str = "computation"
    created_at: str = Field(default_factory=lambda: utcnow().isoformat())


class HypothesisStatus(str):
    pass


HYPOTHESIS_STATUSES = ["proposed", "untested", "under_investigation", "provisionally_supported", "contradicted",
                       "inconclusive", "independently_replicated"]


class Hypothesis(_Versioned):
    id: str = Field(default_factory=lambda: new_id("hyp"))
    statement: str
    research_question: str = ""
    domain: str | None = None
    mathematical_form: str | None = None
    mechanism: str | None = None
    assumptions: list[str] = []
    falsification_criteria: list[str] = []
    status: Literal["proposed", "untested", "under_investigation", "provisionally_supported", "contradicted",
                    "inconclusive", "independently_replicated"] = "proposed"
    origin: Literal["human", "algorithm", "llm"] = "algorithm"
    evidence: list[Evidence] = []
    related_datasets: list[str] = []
    related_experiments: list[str] = []
    related_models: list[str] = []
    uncertainty: dict[str, Any] = {}
    revisions: list[dict[str, Any]] = []
    created_at: str = Field(default_factory=lambda: utcnow().isoformat())


class ScientificModel(_Versioned):
    id: str = Field(default_factory=lambda: new_id("mdl"))
    name: str
    kind: Literal["mathematical", "statistical", "machine_learning", "network", "simulation", "agent_based",
                  "system_dynamics", "causal", "digital_twin", "symbolic_equation", "foundation_model"]
    version: str = "1"
    representation: dict[str, Any] = {}
    parameters: dict[str, Any] = {}
    calibration_dataset: str | None = None
    metrics: dict[str, float] = {}
    validation: dict[str, Any] = {}
    assumptions: list[str] = []
    limitations: list[str] = []
    intended_use: str = ""
    dependencies: dict[str, str] = {}
    artifacts: list[str] = []
    source_execution: str | None = None
