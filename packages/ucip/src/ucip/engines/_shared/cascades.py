"""Cascade models shared by the propagation and resilience engines. Not an engine."""

from __future__ import annotations

from typing import Any

import networkx as nx


def motter_lai(G: nx.Graph, alpha: float, removed: list, ctx=None, max_rounds: int = 100) -> dict[str, Any]:
    """Motter-Lai cascade: loads = betweenness, capacity = (1 + alpha) * initial load; overloaded nodes fail iteratively."""
    n0 = G.number_of_nodes()
    load0 = nx.betweenness_centrality(G, normalized=False)
    cap = {v: (1 + alpha) * load0[v] for v in G}
    H = G.copy()
    H.remove_nodes_from(removed)
    history = [{"round": 0, "failed": list(removed), "remaining": H.number_of_nodes()}]
    for rnd in range(1, max_rounds + 1):
        if ctx is not None:
            ctx.check_cancelled()
        load = nx.betweenness_centrality(H, normalized=False)
        failed = [v for v in H if load[v] > cap[v] + 1e-9]
        if not failed:
            break
        H.remove_nodes_from(failed)
        history.append({"round": rnd, "failed": failed, "remaining": H.number_of_nodes()})
    U = H.to_undirected() if H.is_directed() else H
    giant = max((len(c) for c in nx.connected_components(U)), default=0)
    G0 = G.to_undirected() if G.is_directed() else G
    giant0 = max(len(c) for c in nx.connected_components(G0))
    return {"history": history, "rounds": len(history) - 1, "surviving_nodes": H.number_of_nodes(),
            "giant_component_fraction": giant / n0, "relative_giant_component": giant / giant0,
            "failed_total": n0 - H.number_of_nodes(), "remaining_graph": H}
