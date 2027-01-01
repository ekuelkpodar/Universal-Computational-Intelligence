"""Graph helpers shared by the network-oriented engines (graph, propagation, resilience, agent-based,
network dynamics). Not an engine."""

from __future__ import annotations

import random
from typing import Any

import networkx as nx
import numpy as np

from ucip.core import viz
from ucip.core.errors import InputValidationError
from ucip.core.systems import GraphInput

MAX_NODES = 50_000
MAX_EDGES = 500_000


def build_graph(g: GraphInput, max_nodes: int = MAX_NODES, max_edges: int = MAX_EDGES, name: str = "graph") -> nx.Graph:
    """Convert a :class:`GraphInput` into NetworkX, enforcing size limits."""
    if len(g.edges) > max_edges:
        raise InputValidationError(f"{name}: {len(g.edges)} edges exceeds the limit of {max_edges}")
    try:
        G = g.to_networkx()
    except (ValueError, TypeError) as exc:
        raise InputValidationError(f"{name}: {exc}") from None
    if G.number_of_nodes() > max_nodes:
        raise InputValidationError(f"{name}: {G.number_of_nodes()} nodes exceeds the limit of {max_nodes} for this algorithm")
    if G.number_of_nodes() == 0:
        raise InputValidationError(f"{name}: graph has no nodes")
    for _, _, d in G.edges(data=True):
        if "weight" in d and not np.isfinite(d["weight"]):
            raise InputValidationError(f"{name}: non-finite edge weight")
    return G


def is_weighted(G: nx.Graph) -> bool:
    return any("weight" in d for _, _, d in G.edges(data=True))


def to_igraph(G: nx.Graph):
    """NetworkX -> igraph with an explicit node order; returns (igraph.Graph, node_list, weights|None)."""
    import igraph as ig

    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    edges = [(idx[u], idx[v]) for u, v in G.edges()]
    h = ig.Graph(n=len(nodes), edges=edges, directed=G.is_directed())
    w = [float(d.get("weight", 1.0)) for _, _, d in G.edges(data=True)] if is_weighted(G) else None
    return h, nodes, w


def seed_igraph(rng: np.random.Generator) -> None:
    import igraph as ig

    ig.set_random_number_generator(random.Random(int(rng.integers(0, 2**31 - 1))))


def node_map(G: nx.Graph, values: dict[Any, Any]) -> dict[str, Any]:
    return {str(n): values[n] for n in G.nodes() if n in values}


def graph_viz(title: str, G: nx.Graph, groups: dict[Any, Any] | None = None, values: dict[Any, float] | None = None) -> dict:
    nodes = []
    for n in G.nodes():
        d: dict[str, Any] = {"id": str(n), "label": str(n)}
        if groups is not None and n in groups:
            d["group"] = groups[n]
        if values is not None and n in values:
            d["value"] = float(values[n])
        nodes.append(d)
    edges = []
    for u, v, dd in G.edges(data=True):
        e: dict[str, Any] = {"source": str(u), "target": str(v)}
        if "weight" in dd:
            e["weight"] = float(dd["weight"])
        edges.append(e)
    return viz.network(title, nodes, edges, directed=G.is_directed())


def edge_list(G: nx.Graph) -> list[list[Any]]:
    return [[u, v, float(d["weight"])] if "weight" in d else [u, v] for u, v, d in G.edges(data=True)]


def canonical_cycle(cycle: list) -> list:
    """A cycle rotated to start at its smallest node (by string). networkx returns cycles starting wherever its
    traversal began, which follows node insertion order; when that order comes from a set it changes with the
    hash seed, and so did loop names, order and which loop came first."""
    if not cycle:
        return list(cycle)
    k = min(range(len(cycle)), key=lambda i: str(cycle[i]))
    return list(cycle[k:]) + list(cycle[:k])


def canonical_cycles(cycles) -> list[list]:
    return sorted((canonical_cycle(c) for c in cycles), key=lambda c: (len(c), [str(x) for x in c]))
