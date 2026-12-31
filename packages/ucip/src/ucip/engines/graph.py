"""Engine 05 — Graph Engine: structure, paths, centrality, communities, spectra, motifs, similarity,
partitioning, link prediction, generators, bipartite/hypergraph tools and sparse conversion.

Graph helpers (``build_graph``, ``to_igraph``, ``graph_viz``) live in ``ucip.engines._shared.graphs``.
"""

from __future__ import annotations

from typing import Any, Literal

import networkx as nx
import numpy as np
from pydantic import Field
from scipy import sparse

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate
from ucip.core.systems import GraphInput, HypergraphDefinition
from ucip.engines._shared.graph_caps import GraphCapabilitiesMixin
from ucip.engines._shared.graphs import (  # noqa: F401 - re-exported for plugins that imported them from here
    MAX_EDGES,
    MAX_NODES,
    build_graph,
    edge_list,
    graph_viz,
    is_weighted,
    node_map,
    seed_igraph,
    to_igraph,
)


def _undirected(G: nx.Graph, out: Out, why: str) -> nx.Graph:
    if G.is_directed():
        out.warnings.append(f"Directed graph converted to undirected for {why}.")
        return G.to_undirected()
    return G


# ----------------------------------------------------------------------------- input models
class GraphOnly(Inputs):
    graph: GraphInput


class StatsInputs(Inputs):
    graph: GraphInput
    diameter_max_nodes: int = Field(5000, ge=1, le=20_000, description="compute exact diameter only below this size")


class TraversalInputs(Inputs):
    graph: GraphInput
    source: Any
    method: Literal["bfs", "dfs"] = "bfs"
    depth_limit: int | None = Field(None, ge=0)


class ShortestPathInputs(Inputs):
    graph: GraphInput
    source: Any | None = Field(None, description="source node; omit with all_pairs=True")
    target: Any | None = None
    method: Literal["auto", "bfs", "dijkstra", "bellman_ford"] = "auto"
    all_pairs: bool = False
    max_nodes_all_pairs: int = Field(1000, ge=2, le=3000)


class ComponentsInputs(Inputs):
    graph: GraphInput
    kind: Literal["auto", "connected", "strong", "weak"] = "auto"


class CentralityInputs(Inputs):
    graph: GraphInput
    measures: list[Literal["degree", "betweenness", "closeness", "eigenvector", "pagerank", "katz"]] = \
        ["degree", "betweenness", "closeness", "eigenvector", "pagerank"]
    backend: Literal["networkx", "igraph"] = "networkx"
    cross_check: bool = Field(False, description="compute with both backends and report max absolute differences")
    damping: float = Field(0.85, gt=0, lt=1)
    katz_alpha: float = Field(0.1, gt=0)
    use_weights: bool = True
    top_k: int = Field(10, ge=1, le=1000)


class CommunityInputs(Inputs):
    graph: GraphInput
    method: Literal["louvain", "label_propagation", "greedy_modularity", "leiden", "louvain_igraph"] = "louvain"
    resolution: float = Field(1.0, gt=0, le=100)
    use_weights: bool = True


class ClusteringInputs(Inputs):
    graph: GraphInput
    use_weights: bool = False


class CSRInput(Spec):
    """A sparse adjacency in CSR form: row i's neighbours are indices[indptr[i]:indptr[i+1]]."""

    shape: tuple[int, int]
    indptr: list[int]
    indices: list[int]
    data: list[float] | None = Field(None, description="edge weights (default 1.0)")
    nodes: list[Any] | None = Field(None, description="node labels in row order (default 0..n-1)")
    directed: bool = False


class SpectralInputs(Inputs):
    graph: GraphInput | None = None
    csr: CSRInput | None = Field(None, description="alternative to graph: sparse adjacency, never densified in partial mode")
    n_eigenvalues: int = Field(20, ge=1, le=3000, description="number of eigenvalues to report from each end")
    mode: Literal["auto", "dense", "partial"] = Field(
        "auto", description="dense: full LAPACK spectrum (exact; small graphs); partial: ARPACK extremal pairs on CSR; "
        "auto: chosen from n, k and the measured crossover")
    operators: list[Literal["adjacency", "laplacian", "normalized_laplacian"]] = \
        ["adjacency", "laplacian", "normalized_laplacian"]
    adjacency_ends: list[Literal["largest_algebraic", "smallest_algebraic", "largest_magnitude"]] = \
        ["largest_algebraic", "smallest_algebraic", "largest_magnitude"]
    laplacian_ends: list[Literal["smallest", "largest"]] = ["smallest", "largest"]
    fiedler: bool = True
    return_eigenvectors: bool = Field(False, description="also return the eigenvectors of the smallest Laplacian pairs")
    tol: float = Field(1e-10, ge=0, le=1e-2, description="ARPACK relative tolerance (0 = machine precision)")
    maxiter: int | None = Field(None, ge=10, le=1_000_000)
    memory_budget_mb: float = Field(1024, gt=0, le=65_536, description="refuse before allocation above this estimate")
    directed_policy: Literal["refuse", "symmetrize_sum", "symmetrize_mean"] = "refuse"
    signed_policy: Literal["refuse", "signed", "absolute"] = "refuse"
    degenerate_tol: float = Field(1e-8, gt=0, le=1e-2, description="relative gap below which eigenvalues count as repeated")


class EmbeddingInputs(Inputs):
    graph: GraphInput
    method: Literal["spectral", "node2vec_ppmi"] = "spectral"
    dimensions: int = Field(2, ge=1, le=64)
    walk_length: int = Field(20, ge=2, le=200)
    walks_per_node: int = Field(10, ge=1, le=100)
    window: int = Field(5, ge=1, le=20)
    p: float = Field(1.0, gt=0, description="node2vec return parameter")
    q: float = Field(1.0, gt=0, description="node2vec in-out parameter")


class MotifInputs(Inputs):
    graph: GraphInput


class SimilarityInputs(Inputs):
    graph_a: GraphInput
    graph_b: GraphInput
    edit_distance: bool = Field(True, description="exact graph edit distance (only when both graphs have <= ged_max_nodes nodes)")
    ged_max_nodes: int = Field(10, ge=1, le=14)
    ged_timeout_s: float = Field(10.0, gt=0, le=60)


class PartitionInputs(Inputs):
    graph: GraphInput
    method: Literal["kernighan_lin", "spectral"] = "kernighan_lin"
    max_iter: int = Field(10, ge=1, le=1000)


class LinkPredictionInputs(Inputs):
    graph: GraphInput
    method: Literal["jaccard", "adamic_adar", "resource_allocation", "preferential_attachment", "common_neighbors"] = "adamic_adar"
    evaluate: bool = True
    test_fraction: float = Field(0.1, gt=0, lt=0.5)
    top_k: int = Field(20, ge=1, le=1000)
    max_candidate_pairs: int = Field(200_000, ge=100, le=2_000_000)


class GeneratorInputs(Inputs):
    model: Literal["erdos_renyi", "barabasi_albert", "watts_strogatz", "stochastic_block", "configuration", "random_geometric"]
    n: int = Field(100, ge=1, le=20_000)
    p: float = Field(0.05, ge=0, le=1, description="ER edge probability / WS rewiring probability")
    m: int = Field(2, ge=1, le=100, description="BA edges per new node")
    k: int = Field(4, ge=2, le=100, description="WS ring degree (even)")
    block_sizes: list[int] | None = Field(None, max_length=100)
    block_probs: list[list[float]] | None = None
    degree_sequence: list[int] | None = Field(None, max_length=20_000)
    radius: float = Field(0.1, gt=0, le=2)
    dim: int = Field(2, ge=1, le=5)
    return_edges: bool = True


class BipartiteInputs(Inputs):
    graph: GraphInput
    project_onto: list[Any] = Field(..., description="nodes of the side to project onto")
    weighting: Literal["none", "shared_neighbors", "newman", "jaccard"] = "shared_neighbors"


class HypergraphInputs(Inputs):
    hypergraph: HypergraphDefinition
    weighted_clique_expansion: bool = True


class SparseInputs(Inputs):
    graph: GraphInput
    node_order: list[Any] | None = None
    include_laplacian: bool = False


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC = P(score_pos > score_neg) + 0.5 P(tie)."""
    from scipy.stats import rankdata

    allv = np.concatenate([pos, neg])
    r = rankdata(allv)
    rp = r[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class GraphEngine(GraphCapabilitiesMixin, Engine):
    id = "graph"
    number = 5
    name = "Graph Engine"
    description = ("Static graph analytics: statistics, traversal, shortest paths, components, centralities (NetworkX and "
                   "igraph backends with cross-checks), community detection with modularity, clustering, spectral analysis, "
                   "embeddings, motifs, similarity, partitioning, link prediction with held-out AUC, seeded random graph "
                   "generators, bipartite projection, hypergraph basics and weight/direction-preserving sparse adjacency.")
    subsystem = "networks"
    domains = ["social networks", "biology", "infrastructure", "transport", "knowledge graphs", "epidemiology"]
    primary_packages = ["networkx", "scipy", "numpy"]
    optional_packages = ["igraph (python-igraph)", "networkit", "graph-tool", "XGI", "gensim (skip-gram node2vec)"]
    data_modalities = ["graphs", "edge lists", "hypergraphs", "sparse matrices"]
    assumptions = ["Edge weights, when given, are non-negative costs for path algorithms and affinities for community/centrality algorithms (NetworkX convention)."]
    limitations = [
        "Exact algorithms (all-pairs paths, betweenness, dense spectra) are bounded by per-algorithm node limits.",
        "Graph edit distance is exponential and restricted to tiny graphs.",
        "node2vec_ppmi factorises the positive PMI matrix of biased walk co-occurrences instead of training skip-gram (Qiu et al. 2018 show equivalence in expectation).",
        "Multigraphs are collapsed to simple graphs by GraphInput.",
    ]
    planned = ["skip-gram (word2vec) node2vec training (gensim adapter)", "networkit / graph-tool backends for very large graphs",
               "directed 4-node motif census (undirected 4-node graphlets: graphlet_counts)"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Path graph P5 betweenness/closeness/degree and a weighted 5-node graph Dijkstra/Bellman-Ford distances "
                 "against hand-computed values; PageRank NetworkX vs igraph agreement.")

    def estimate_spectral_analysis(self, p: SpectralInputs):
        """Resource estimate before execution (used by admission and ``selector.plan``)."""
        from ucip.core.schemas import ResourceRequirements
        from ucip.engines._shared import spectral as S

        if p.csr is not None:
            n, nnz = p.csr.shape[0], len(p.csr.indices)
        else:
            nodes = {e[0] for e in p.graph.edges} | {e[1] for e in p.graph.edges} | set(p.graph.nodes or [])
            n, nnz = len(nodes), 2 * len(p.graph.edges)
        req = S.SpectralRequest(mode=p.mode, k=p.n_eigenvalues)
        mode, _ = S.choose_mode(n, nnz, req)
        est = S.memory_estimate(n, nnz, mode, len(p.operators), p.n_eigenvalues, p.return_eigenvectors)
        return ResourceRequirements(memory_mb=int(est["peak_bytes"] / 2**20) + 1,
                                    complexity="O(n^3)" if mode == "dense" else "O(nnz * ncv * iterations)",
                                    notes=f"{mode} mode for n={n}, nnz={nnz}")

    # ------------------------------------------------------------------ stats
    @algorithm("graph_stats", inputs=StatsInputs, capabilities=["graph_statistics", "degree_distribution"],
               backend="networkx", complexity="O(n + m) plus O(n m) for diameter")
    def graph_stats(self, p: StatsInputs, ctx) -> Out:
        """Size, density, degree distribution, connectivity, clustering, assortativity and diameter."""
        G = build_graph(p.graph)
        n, m = G.number_of_nodes(), G.number_of_edges()
        deg = np.array([d for _, d in G.degree()], dtype=float)
        stats: dict[str, Any] = {
            "n_nodes": n, "n_edges": m, "directed": G.is_directed(), "weighted": is_weighted(G),
            "density": nx.density(G), "self_loops": nx.number_of_selfloops(G),
            "degree": {"mean": float(deg.mean()), "std": float(deg.std()), "min": int(deg.min()), "max": int(deg.max()),
                       "median": float(np.median(deg))},
            "isolated_nodes": int(np.sum(deg == 0)),
        }
        if G.is_directed():
            stats["weakly_connected_components"] = nx.number_weakly_connected_components(G)
            stats["strongly_connected_components"] = nx.number_strongly_connected_components(G)
            stats["reciprocity"] = nx.reciprocity(G) if m else None
            connected = nx.is_strongly_connected(G)
        else:
            stats["connected_components"] = nx.number_connected_components(G)
            connected = nx.is_connected(G)
        stats["connected"] = connected
        U = G.to_undirected() if G.is_directed() else G
        stats["average_clustering"] = nx.average_clustering(U)
        stats["transitivity"] = nx.transitivity(U)
        try:
            with np.errstate(all="ignore"):
                stats["degree_assortativity"] = float(nx.degree_assortativity_coefficient(G)) if m > 1 else None
        except (ZeroDivisionError, ValueError):
            stats["degree_assortativity"] = None
        if stats["degree_assortativity"] is not None and not np.isfinite(stats["degree_assortativity"]):
            stats["degree_assortativity"] = None
        if n <= p.diameter_max_nodes:
            ctx.progress(0.5, "diameter")
            cc = max(nx.connected_components(U), key=len)
            H = U.subgraph(cc)
            stats["largest_component_size"] = len(cc)
            stats["diameter_largest_component"] = nx.diameter(H) if len(cc) > 1 else 0
            stats["average_shortest_path_length_largest_component"] = nx.average_shortest_path_length(H) if len(cc) > 1 else 0.0
        else:
            stats["diameter_largest_component"] = None
            stats["note"] = "diameter skipped (graph above diameter_max_nodes)"
        vals, counts = np.unique(deg.astype(int), return_counts=True)
        stats["degree_histogram"] = {"degree": vals, "count": counts}
        out = Out(stats)
        out.check("handshake_lemma", abs(deg.sum() - (m if G.is_directed() else 2 * m)) < 1e-9 or G.is_directed(),
                  {"sum_degree": float(deg.sum()), "edges": m})
        out.visualizations.append(viz.bar("Degree distribution", vals.tolist(), counts.tolist(), "count"))
        if n <= 2000:
            out.visualizations.append(graph_viz("Graph", G, values=dict(G.degree())))
        return out

    # ------------------------------------------------------------------ traversal
    @algorithm("traversal", inputs=TraversalInputs, capabilities=["graph_traversal", "bfs", "dfs"], backend="networkx",
               complexity="O(n + m)")
    def traversal(self, p: TraversalInputs, ctx) -> Out:
        """Breadth- or depth-first traversal order, tree edges and BFS depths from a source node."""
        G = build_graph(p.graph)
        if p.source not in G:
            raise InputValidationError(f"source {p.source!r} not in graph")
        if p.method == "bfs":
            edges = list(nx.bfs_edges(G, p.source, depth_limit=p.depth_limit))
            depth = nx.single_source_shortest_path_length(G, p.source, cutoff=p.depth_limit)
            order = [p.source] + [v for _, v in edges]
        else:
            edges = list(nx.dfs_edges(G, p.source, depth_limit=p.depth_limit))
            order = list(nx.dfs_preorder_nodes(G, p.source, depth_limit=p.depth_limit))
            depth = None
        out = Out({"method": p.method, "order": order, "tree_edges": edges, "n_reached": len(order),
                   "depth": node_map(G, depth) if depth is not None else None,
                   "neighbor_order": "insertion order of the edge list"})
        out.check("tree_has_n_minus_1_edges", len(edges) == len(order) - 1)
        return out

    # ------------------------------------------------------------------ shortest paths
    @algorithm("shortest_paths", inputs=ShortestPathInputs, capabilities=["shortest_paths", "dijkstra", "bellman_ford",
               "all_pairs_shortest_paths"], backend="networkx", complexity="Dijkstra O((n+m) log n); Bellman-Ford O(n m); all-pairs O(n (n+m) log n)")
    def shortest_paths(self, p: ShortestPathInputs, ctx) -> Out:
        """Single-source / single-pair / bounded all-pairs shortest paths (BFS, Dijkstra, Bellman-Ford)."""
        G = build_graph(p.graph)
        weighted = is_weighted(G)
        negative = weighted and any(d.get("weight", 1.0) < 0 for _, _, d in G.edges(data=True))
        method = p.method
        if method == "auto":
            method = "bellman_ford" if negative else ("dijkstra" if weighted else "bfs")
        if method == "dijkstra" and negative:
            raise InputValidationError("Dijkstra requires non-negative weights; use method='bellman_ford'")
        if negative and not G.is_directed():
            raise InputValidationError("negative weights on an undirected graph form negative cycles")
        w = "weight" if weighted and method != "bfs" else None
        out = Out({"method": method, "weighted": w is not None})
        if method == "bellman_ford" and nx.negative_edge_cycle(G, weight="weight"):
            raise InputValidationError("graph contains a negative-weight cycle; shortest paths are undefined")
        if p.all_pairs:
            if G.number_of_nodes() > p.max_nodes_all_pairs:
                raise InputValidationError(f"all_pairs limited to {p.max_nodes_all_pairs} nodes")
            nodes = list(G.nodes())
            idx = {n: i for i, n in enumerate(nodes)}
            D = np.full((len(nodes), len(nodes)), np.inf)
            if method == "bfs":
                it = nx.all_pairs_shortest_path_length(G)
            elif method == "dijkstra":
                it = nx.all_pairs_dijkstra_path_length(G, weight=w)
            else:
                it = nx.all_pairs_bellman_ford_path_length(G, weight=w)
            for k, (s, dd) in enumerate(it):
                if k % 50 == 0:
                    ctx.check_cancelled()
                    ctx.progress(k / len(nodes), "all pairs")
                for t, d in dd.items():
                    D[idx[s], idx[t]] = d
            fin = D[np.isfinite(D) & (D > 0)]
            out.outputs.update({"nodes": nodes, "distance_matrix": D, "reachable_fraction": float(np.isfinite(D).mean()),
                                "average_distance_reachable_pairs": float(fin.mean()) if fin.size else None,
                                "unreachable_encoding": "Infinity"})
            out.check("zero_diagonal", bool(np.all(np.diag(D) == 0)))
            if len(nodes) <= 200:
                out.visualizations.append(viz.heatmap("Distance matrix", np.where(np.isfinite(D), D, np.nan).tolist(),
                                                      x=nodes, y=nodes, colorscale="Viridis"))
            return out
        if p.source is None or p.source not in G:
            raise InputValidationError("source node missing or not in graph")
        if p.target is not None:
            if p.target not in G:
                raise InputValidationError(f"target {p.target!r} not in graph")
            try:
                if method == "bellman_ford":
                    path = nx.bellman_ford_path(G, p.source, p.target, weight=w)
                    length = nx.bellman_ford_path_length(G, p.source, p.target, weight=w)
                elif method == "dijkstra":
                    length, path = nx.single_source_dijkstra(G, p.source, p.target, weight=w)
                else:
                    path = nx.shortest_path(G, p.source, p.target)
                    length = len(path) - 1
                out.outputs.update({"source": p.source, "target": p.target, "path": path, "length": length, "reachable": True})
            except nx.NetworkXNoPath:
                out.outputs.update({"source": p.source, "target": p.target, "path": None, "length": None, "reachable": False})
            return out
        if method == "bellman_ford":
            pred, dist = nx.bellman_ford_predecessor_and_distance(G, p.source, weight=w)
            paths = {}
            for t in dist:
                path, cur = [t], t
                while pred.get(cur):
                    cur = pred[cur][0]
                    path.append(cur)
                paths[t] = path[::-1]
        elif method == "dijkstra":
            dist, paths = nx.single_source_dijkstra(G, p.source, weight=w)
        else:
            dist = nx.single_source_shortest_path_length(G, p.source)
            paths = nx.single_source_shortest_path(G, p.source)
        out.outputs.update({"source": p.source, "distances": node_map(G, dist), "paths": node_map(G, paths),
                            "unreachable": [n for n in G if n not in dist]})
        out.check("source_distance_zero", dist[p.source] == 0)
        return out

    # ------------------------------------------------------------------ components
    @algorithm("components", inputs=ComponentsInputs, capabilities=["connected_components", "strongly_connected_components"],
               backend="networkx", complexity="O(n + m)")
    def components(self, p: ComponentsInputs, ctx) -> Out:
        """Connected (undirected), strongly or weakly connected components with sizes and membership."""
        G = build_graph(p.graph)
        kind = p.kind
        if kind == "auto":
            kind = "strong" if G.is_directed() else "connected"
        if kind in ("strong", "weak") and not G.is_directed():
            kind = "connected"
            ctx.info("undirected graph: using connected components")
        fn = {"connected": nx.connected_components, "strong": nx.strongly_connected_components,
              "weak": nx.weakly_connected_components}[kind]
        if kind == "connected" and G.is_directed():
            fn = nx.weakly_connected_components
        comps = sorted((sorted(c, key=str) for c in fn(G)), key=len, reverse=True)
        membership = {str(n): i for i, c in enumerate(comps) for n in c}
        out = Out({"kind": kind, "n_components": len(comps), "sizes": [len(c) for c in comps], "components": comps,
                   "membership": membership, "giant_component_fraction": len(comps[0]) / G.number_of_nodes()})
        out.check("partition_covers_all_nodes", sum(len(c) for c in comps) == G.number_of_nodes())
        if G.number_of_nodes() <= 2000:
            out.visualizations.append(graph_viz("Components", G, groups={n: membership[str(n)] for n in G}))
        return out

    # ------------------------------------------------------------------ centrality
    def _nx_centrality(self, G, measure, p, w):
        if measure == "degree":
            return nx.in_degree_centrality(G) if G.is_directed() else nx.degree_centrality(G)
        if measure == "betweenness":
            return nx.betweenness_centrality(G, weight=w, normalized=True)
        if measure == "closeness":
            return nx.closeness_centrality(G, distance=w)
        if measure == "eigenvector":
            if G.number_of_nodes() <= 3000:
                return nx.eigenvector_centrality_numpy(G, weight=w)
            return nx.eigenvector_centrality(G, weight=w, max_iter=2000, tol=1e-8)
        if measure == "pagerank":
            return nx.pagerank(G, alpha=p.damping, weight=w, tol=1e-12, max_iter=1000)
        if measure == "katz":
            A = nx.to_scipy_sparse_array(G, weight=w, dtype=float)
            from scipy.sparse.linalg import eigs

            lam = float(np.max(np.abs(np.linalg.eigvals(A.toarray())))) if A.shape[0] <= 1500 else \
                float(np.abs(eigs(A.astype(float), k=1, which="LM", return_eigenvectors=False)[0]))
            if lam > 0 and p.katz_alpha >= 1.0 / lam:
                raise InputValidationError(f"katz_alpha={p.katz_alpha} must be < 1/lambda_max = {1.0 / lam:.6g}")
            return nx.katz_centrality(G, alpha=p.katz_alpha, weight=w, max_iter=5000, tol=1e-10, normalized=True)
        raise InputValidationError(measure)

    def _ig_centrality(self, G, measure, p, w):
        h, nodes, weights = to_igraph(G)
        weights = weights if w else None
        n = len(nodes)
        if measure == "degree":
            vals = h.degree(mode="in" if G.is_directed() else "all")
            vals = [v / (n - 1) if n > 1 else 0.0 for v in vals]
        elif measure == "betweenness":
            raw = h.betweenness(directed=G.is_directed(), weights=weights)
            scale = ((n - 1) * (n - 2)) if G.is_directed() else ((n - 1) * (n - 2) / 2)
            vals = [v / scale if scale > 0 else 0.0 for v in raw]
        elif measure == "closeness":
            raw = h.closeness(mode="in" if G.is_directed() else "all", weights=weights, normalized=True)
            # igraph normalises over reachable nodes; rescale by Wasserman-Faust (r-1)/(n-1) like NetworkX.
            reach = [len(h.subcomponent(i, mode="in" if G.is_directed() else "all")) for i in range(n)]
            vals = [0.0 if (c is None or np.isnan(c)) else c * (r - 1) / (n - 1) for c, r in zip(raw, reach, strict=True)]
        elif measure == "eigenvector":
            raw = np.array(h.eigenvector_centrality(weights=weights))
            nrm = np.linalg.norm(raw)
            vals = (raw / nrm if nrm > 0 else raw).tolist()
        elif measure == "pagerank":
            vals = h.pagerank(directed=G.is_directed(), damping=p.damping, weights=weights)
        else:
            return None
        return dict(zip(nodes, vals, strict=True))

    @algorithm("centrality", inputs=CentralityInputs, capabilities=["centrality", "pagerank", "betweenness", "closeness",
               "eigenvector_centrality", "katz_centrality"], backend="networkx | igraph", requires=[],
               complexity="betweenness O(n m); others O(m) per iteration",
               assumptions=["Weights are distances for betweenness/closeness and affinities for eigenvector/pagerank/katz (NetworkX convention)",
                            "Directed degree/closeness use incoming edges"])
    def centrality(self, p: CentralityInputs, ctx) -> Out:
        """Degree, betweenness, closeness, eigenvector, PageRank and Katz centralities with backend choice and cross-check."""
        G = build_graph(p.graph, max_nodes=20_000)
        w = "weight" if p.use_weights and is_weighted(G) else None
        use_ig = p.backend == "igraph" or p.cross_check
        if use_ig:
            from ucip.core.engine import module_available

            if not module_available("igraph"):
                raise InputValidationError("igraph backend requested but python-igraph is not installed")
        res: dict[str, dict] = {}
        diffs: dict[str, float] = {}
        out = Out({})
        for i, m in enumerate(p.measures):
            ctx.check_cancelled()
            ctx.progress(i / len(p.measures), m)
            vals = None
            if p.backend == "igraph":
                vals = self._ig_centrality(G, m, p, w)
                if vals is None:
                    out.warnings.append(f"{m}: not available in igraph backend; computed with NetworkX")
            if vals is None:
                vals = self._nx_centrality(G, m, p, w)
            res[m] = vals
            if p.cross_check:
                a = self._nx_centrality(G, m, p, w) if p.backend == "igraph" else vals
                b = self._ig_centrality(G, m, p, w) if p.backend != "igraph" else vals
                if b is not None:
                    if m == "eigenvector":  # sign/normalisation conventions
                        diffs[m] = float(max(abs(abs(a[n]) - abs(b[n])) for n in G))
                    else:
                        diffs[m] = float(max(abs(a[n] - b[n]) for n in G))
        top = {m: [[n, float(v)] for n, v in sorted(vals.items(), key=lambda kv: -kv[1])[: p.top_k]] for m, vals in res.items()}
        out.outputs.update({"backend": p.backend, "weighted": w is not None,
                            "centrality": {m: node_map(G, v) for m, v in res.items()}, "top": top,
                            "normalization": {"degree": "deg/(n-1)", "betweenness": "fraction of pairs (normalized=True)",
                                              "closeness": "Wasserman-Faust (r-1)/(n-1) scaling", "eigenvector": "unit L2 norm",
                                              "pagerank": "sums to 1"}})
        if p.cross_check:
            out.outputs["cross_check_max_abs_diff"] = diffs
            for m, d in diffs.items():
                out.check(f"cross_check_{m}", d < 1e-4, d, severity="warning")
        if "pagerank" in res:
            out.check("pagerank_sums_to_one", abs(sum(res["pagerank"].values()) - 1) < 1e-6, sum(res["pagerank"].values()))
        if G.number_of_nodes() <= 2000 and p.measures:
            out.visualizations.append(graph_viz(f"{p.measures[0]} centrality", G, values=res[p.measures[0]]))
        if len(res) >= 1:
            first = p.measures[0]
            out.visualizations.append(viz.bar(f"Top {first}", [t[0] for t in top[first]], [t[1] for t in top[first]], first))
        return out

    # ------------------------------------------------------------------ communities
    @algorithm("community_detection", inputs=CommunityInputs, capabilities=["community_detection", "modularity", "louvain",
               "leiden", "label_propagation"], backend="networkx | igraph (leiden, louvain_igraph)", deterministic=False,
               complexity="Louvain ~O(m log n)", assumptions=["Modularity null model: configuration model",
               "Modularity maximisation has a resolution limit and many near-optimal partitions"])
    def community_detection(self, p: CommunityInputs, ctx) -> Out:
        """Community detection (Louvain, label propagation, greedy modularity, Leiden) with modularity and partition quality."""
        G = build_graph(p.graph)
        out = Out({})
        w = "weight" if p.use_weights and is_weighted(G) else None
        rng = ctx.rng()
        seed = int(rng.integers(0, 2**31 - 1))
        if p.method == "louvain":
            comms = nx.community.louvain_communities(G, weight=w, resolution=p.resolution, seed=seed)
        elif p.method == "label_propagation":
            U = _undirected(G, out, "label propagation")
            comms = list(nx.community.asyn_lpa_communities(U, weight=w, seed=seed))
        elif p.method == "greedy_modularity":
            comms = nx.community.greedy_modularity_communities(G, weight=w, resolution=p.resolution)
        else:
            from ucip.core.engine import module_available

            if not module_available("igraph"):
                raise InputValidationError("method requires python-igraph")
            U = _undirected(G, out, p.method)
            h, nodes, weights = to_igraph(U)
            weights = weights if w else None
            seed_igraph(rng)
            if p.method == "leiden":
                cl = h.community_leiden(objective_function="modularity", weights=weights, resolution=p.resolution, n_iterations=-1)
            else:
                cl = h.community_multilevel(weights=weights, resolution=p.resolution)
            groups: dict[int, set] = {}
            for i, c in enumerate(cl.membership):
                groups.setdefault(c, set()).add(nodes[i])
            comms = list(groups.values())
        comms = sorted((set(c) for c in comms), key=len, reverse=True)
        membership = {n: i for i, c in enumerate(comms) for n in c}
        if G.number_of_edges() == nx.number_of_selfloops(G):
            raise InputValidationError("the graph has no edges between distinct nodes, so communities are undefined")
        Q = nx.community.modularity(G, comms, weight=w, resolution=p.resolution)
        coverage, performance = nx.community.partition_quality(G, comms)
        out.outputs.update({"method": p.method, "n_communities": len(comms), "sizes": [len(c) for c in comms],
                            "communities": [sorted(c, key=str) for c in comms], "membership": node_map(G, membership),
                            "modularity": Q, "coverage": coverage, "performance": performance, "resolution": p.resolution})
        out.check("partition_valid", nx.community.is_partition(G, comms))
        out.check("modularity_in_range", -0.5 - 1e-9 <= Q <= 1 + 1e-9, Q)
        out.warnings.append("Community partitions are heuristic optima of modularity; compare methods/seeds before interpreting.")
        if G.number_of_nodes() <= 2000:
            out.visualizations.append(graph_viz(f"Communities ({p.method})", G, groups=membership))
        return out

    # ------------------------------------------------------------------ clustering
    @algorithm("clustering", inputs=ClusteringInputs, capabilities=["clustering_coefficient", "transitivity"], backend="networkx",
               complexity="O(n d^2)")
    def clustering(self, p: ClusteringInputs, ctx) -> Out:
        """Local clustering coefficients, average clustering, transitivity and square clustering."""
        G = build_graph(p.graph)
        w = "weight" if p.use_weights and is_weighted(G) else None
        local = nx.clustering(G, weight=w)
        U = G.to_undirected() if G.is_directed() else G
        res = {"local": node_map(G, local), "average_clustering": float(np.mean(list(local.values()))),
               "transitivity": nx.transitivity(U), "weighted": w is not None}
        if G.number_of_nodes() <= 5000 and not G.is_directed():
            res["average_square_clustering"] = float(np.mean(list(nx.square_clustering(G).values())))
        out = Out(res)
        out.check("coefficients_in_unit_interval", all(0 <= v <= 1 + 1e-12 for v in local.values()))
        out.visualizations.append(viz.histogram("Local clustering", list(local.values())))
        return out

    # ------------------------------------------------------------------ spectral
    @algorithm("spectral_analysis", inputs=SpectralInputs, capabilities=["spectral_graph_theory", "algebraic_connectivity",
               "laplacian_spectrum", "sparse_eigensolver"],
               backend="numpy.linalg.eigh (dense) | scipy.sparse.linalg.eigsh ARPACK Lanczos and shift-invert (partial)",
               complexity="dense O(n^3) time, O(n^2) memory (n <= 12000); partial O(nnz * ncv * iterations) per end, "
               "memory O(nnz + n * ncv) plus the shift-invert factorization",
               assumptions=["Operators are symmetric; directed and signed inputs need an explicit policy",
                            "Isolated nodes contribute a zero row and column (eigenvalue 0) to every operator",
                            "An edge counts toward connectivity iff its weight is non-zero"],
               references=["Chung 1997, Spectral Graph Theory", "Lehoucq, Sorensen & Yang 1998 (ARPACK)",
                           "Kunegis et al. 2010 (signed Laplacian)"])
    def spectral_analysis(self, p: SpectralInputs, ctx) -> Out:
        """Adjacency, Laplacian and normalised Laplacian spectra (dense, partial or automatic), algebraic connectivity,
        Fiedler vector with uniqueness diagnostics, directly computed components, and per-eigenpair residuals."""
        from ucip.engines._shared import spectral as S

        out = Out({})
        if (p.graph is None) == (p.csr is None):
            raise InputValidationError("give exactly one of graph or csr")
        if p.graph is not None:
            G = build_graph(p.graph)
            nodes = list(G.nodes())
            A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", dtype=float, format="csr")
            directed, weighted = G.is_directed(), is_weighted(G)
        else:
            c = p.csr
            n = c.shape[0]
            if c.shape[0] != c.shape[1] or len(c.indptr) != n + 1 or c.indptr[0] != 0 or c.indptr[-1] != len(c.indices):
                raise InputValidationError("csr: need a square shape, len(indptr) = n + 1, indptr[0] = 0 and "
                                           "indptr[-1] = len(indices)")
            if n > MAX_NODES * 20 or len(c.indices) > MAX_EDGES * 20:
                raise InputValidationError(f"csr: at most {MAX_NODES * 20} nodes and {MAX_EDGES * 20} stored entries")
            data = np.ones(len(c.indices)) if c.data is None else np.asarray(c.data, float)
            if len(data) != len(c.indices) or (len(c.indices) and (min(c.indices) < 0 or max(c.indices) >= n)):
                raise InputValidationError("csr: data/indices length mismatch or index out of range")
            if np.any(np.diff(c.indptr) < 0):
                raise InputValidationError("csr: indptr must be non-decreasing")
            A = sparse.csr_matrix((data, np.asarray(c.indices), np.asarray(c.indptr)), shape=tuple(c.shape))
            A.sum_duplicates()
            nodes = list(c.nodes) if c.nodes is not None else list(range(n))
            if len(nodes) != n:
                raise InputValidationError("csr: nodes must have one label per row")
            directed, weighted = c.directed, c.data is not None
            G = None
        req = S.SpectralRequest(operators=tuple(dict.fromkeys(p.operators)), k=p.n_eigenvalues, mode=p.mode,
                                which_adjacency=tuple(p.adjacency_ends), want_fiedler=p.fiedler,
                                laplacian_ends=tuple(p.laplacian_ends),
                                want_vectors=p.return_eigenvectors, tol=p.tol, maxiter=p.maxiter, seed=ctx.seed or 0,
                                memory_budget_mb=p.memory_budget_mb, directed_policy=p.directed_policy,
                                signed_policy=p.signed_policy, degenerate_tol=p.degenerate_tol)
        r = S.spectra(A, req, directed=directed, check_cancel=ctx.check_cancelled)
        out.warnings += r.warnings
        sp = r.outputs["spectra"]
        k = p.n_eigenvalues
        n = r.outputs["n"]

        def ends(name):
            e = sp.get(name)
            if e is None:
                return None
            if e["exact_full_spectrum"]:
                allv = e["_all"]
                return allv.tolist() if len(allv) <= 2 * k else {"smallest": allv[:k].tolist(), "largest": allv[-k:].tolist()}
            return {kk: np.asarray(e[kk]).tolist() for kk in ("smallest", "largest") if kk in e}

        fied = r.outputs.get("fiedler")
        fvec = None
        if fied is not None:
            fv = np.asarray(fied["vector"])
            if fv.size and fv[int(np.argmax(np.abs(fv)))] < 0:
                fv = -fv  # sign convention: largest-magnitude entry positive
            fvec = {str(v): float(x) for v, x in zip(nodes, fv, strict=True)} if n <= 10_000 else fv
        diag = {name: {kk: v for kk, v in e.items() if not kk.startswith("_") and kk not in ("smallest", "largest")}
                for name, e in sp.items()}
        for name, e in sp.items():
            for kk in ("smallest", "largest"):
                if kk in e:
                    diag[name][f"{kk}_values"] = np.asarray(e[kk])
        out.outputs.update({
            "nodes": nodes if n <= 10_000 else None,
            "node_order": "graph: nodes list, then first appearance in edges; csr: row order",
            "mode": r.outputs["mode"], "mode_reason": r.outputs["mode_reason"],
            "memory_estimate_bytes": r.outputs["memory_estimate"]["peak_bytes"],
            "policies": r.outputs["policies"],
            "adjacency_eigenvalues": ends("adjacency"), "laplacian_eigenvalues": ends("laplacian"),
            "normalized_laplacian_eigenvalues": ends("normalized_laplacian"),
            "spectral_radius": r.outputs.get("spectral_radius"),
            "spectral_gap_adjacency": r.outputs.get("spectral_gap_adjacency"),
            "algebraic_connectivity": r.outputs.get("algebraic_connectivity"),
            "fiedler_vector": fvec,
            "fiedler": {kk: v for kk, v in (fied or {}).items() if kk != "vector"} or None,
            "n_components": r.outputs["n_components"], "n_isolated": r.outputs["n_isolated"],
            "n_components_from_spectrum": r.outputs.get("n_zero_laplacian_eigenvalues_found"),
            "graph_energy": r.outputs.get("graph_energy"),
            "graph_energy_note": (sp.get("adjacency") or {}).get("energy_note"),
            "max_residual": r.outputs["max_residual"], "eigen_details": diag, "timings_s": r.outputs["timings"],
            "weighted": weighted})
        if p.return_eigenvectors and "laplacian" in sp and sp["laplacian"].get("_vecs_small") is not None:
            out.outputs["laplacian_eigenvectors_smallest"] = sp["laplacian"]["_vecs_small"][:, :k]
        for name, passed, detail, sev in r.checks:
            out.check(name, passed, detail, severity=sev)
        lap = sp.get("laplacian")
        if lap is not None and lap["exact_full_spectrum"] and n <= 5000:
            out.visualizations.append(viz.line("Laplacian spectrum", list(range(n)), {"lambda": lap["_all"].tolist()},
                                               "index", "eigenvalue", mode="markers"))
        return out

    @algorithm("graph_embedding", inputs=EmbeddingInputs, capabilities=["graph_embedding", "spectral_embedding", "node2vec"],
               backend="numpy (Laplacian eigenmaps | biased random walks + PPMI + truncated SVD)", deterministic=False,
               complexity="spectral O(n^3); node2vec_ppmi O(n * walks * length + n^2 d)",
               references=["Belkin & Niyogi 2003", "Grover & Leskovec 2016", "Qiu et al. 2018 (NetMF)"])
    def graph_embedding(self, p: EmbeddingInputs, ctx) -> Out:
        """Node embeddings via Laplacian eigenmaps or node2vec-style biased walks factorised as PPMI+SVD."""
        G = build_graph(p.graph, max_nodes=3000)
        out = Out({})
        U = _undirected(G, out, "embedding")
        nodes = list(U.nodes())
        n = len(nodes)
        if p.dimensions >= n:
            raise InputValidationError("dimensions must be < number of nodes")
        idx = {v: i for i, v in enumerate(nodes)}
        if p.method == "spectral":
            A = nx.to_numpy_array(U, nodelist=nodes, weight="weight")
            deg = A.sum(1)
            dinv = np.where(deg > 0, 1 / np.sqrt(np.maximum(deg, 1e-300)), 0.0)
            Ln = np.eye(n) - dinv[:, None] * A * dinv[None, :]
            e, V = np.linalg.eigh(Ln)
            X = V[:, 1:p.dimensions + 1] * dinv[:, None]  # random-walk normalised eigenvectors
            out.outputs["eigenvalues_used"] = e[1:p.dimensions + 1]
        else:
            rng = ctx.rng()
            nbrs = [list(U.neighbors(v)) for v in nodes]
            nbr_idx = [[idx[u] for u in nb] for nb in nbrs]
            nbr_sets = [set(x) for x in nbr_idx]
            C = np.zeros((n, n))
            for r in range(p.walks_per_node):
                ctx.check_cancelled()
                ctx.progress(r / p.walks_per_node, "random walks")
                for s in rng.permutation(n):
                    walk = [int(s)]
                    while len(walk) < p.walk_length:
                        cur = walk[-1]
                        if not nbr_idx[cur]:
                            break
                        if len(walk) == 1:
                            walk.append(int(rng.choice(nbr_idx[cur])))
                            continue
                        prev = walk[-2]
                        cand = nbr_idx[cur]
                        wts = np.array([1 / p.p if x == prev else (1.0 if x in nbr_sets[prev] else 1 / p.q) for x in cand])
                        walk.append(int(cand[rng.choice(len(cand), p=wts / wts.sum())]))
                    for i, a in enumerate(walk):
                        for b in walk[i + 1:i + 1 + p.window]:
                            C[a, b] += 1
                            C[b, a] += 1
            tot = C.sum()
            if tot == 0:
                raise InputValidationError("graph has no edges to walk on")
            row = C.sum(1, keepdims=True)
            col = C.sum(0, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                pmi = np.log(C * tot / (row * col))
            ppmi = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
            Us, S, _ = np.linalg.svd(ppmi)
            X = Us[:, :p.dimensions] * np.sqrt(S[:p.dimensions])
            out.outputs["singular_values"] = S[:p.dimensions]
            out.warnings.append("node2vec_ppmi is a matrix-factorisation approximation of skip-gram node2vec, not SGD training.")
        out.outputs.update({"method": p.method, "nodes": nodes, "embedding": {str(v): X[i] for i, v in enumerate(nodes)},
                            "dimensions": p.dimensions})
        out.check("finite_embedding", bool(np.all(np.isfinite(X))))
        if p.dimensions >= 2:
            out.visualizations.append(viz.scatter("Node embedding", X[:, 0], X[:, 1], xlabel="dim 1", ylabel="dim 2"))
        return out

    # ------------------------------------------------------------------ motifs
    @algorithm("motifs", inputs=MotifInputs, capabilities=["motif_counting", "triangle_counting", "triad_census"],
               backend="networkx", complexity="triangles O(m^1.5); triad census O(n^2) worst case")
    def motifs(self, p: MotifInputs, ctx) -> Out:
        """Triangle counts (per node and total) and the directed triad census (16 MAN classes)."""
        G = build_graph(p.graph, max_nodes=20_000)
        U = G.to_undirected() if G.is_directed() else G
        tri = nx.triangles(U)
        total = sum(tri.values()) // 3
        res: dict[str, Any] = {"triangles_per_node": node_map(G, tri), "total_triangles": total,
                               "open_triads": int(sum(d * (d - 1) / 2 for _, d in U.degree()) - 3 * total)}
        out = Out(res)
        if G.is_directed():
            census = nx.triadic_census(G)
            res["triad_census"] = census
            n = G.number_of_nodes()
            out.check("triad_census_total", sum(census.values()) == n * (n - 1) * (n - 2) // 6)
            out.visualizations.append(viz.bar("Triad census", list(census), list(census.values()), "count"))
        out.check("triangle_count_divisible", sum(tri.values()) % 3 == 0)
        return out

    # ------------------------------------------------------------------ similarity
    @algorithm("graph_similarity", inputs=SimilarityInputs, capabilities=["graph_similarity", "graph_edit_distance",
               "spectral_distance"], backend="networkx + numpy", complexity="Jaccard O(m); spectral O(n^3); GED exponential")
    def graph_similarity(self, p: SimilarityInputs, ctx) -> Out:
        """Edge Jaccard (label-aligned), node Jaccard, Laplacian/adjacency spectral distance and exact GED for tiny graphs."""
        A = build_graph(p.graph_a, max_nodes=3000, name="graph_a")
        B = build_graph(p.graph_b, max_nodes=3000, name="graph_b")
        if A.is_directed() != B.is_directed():
            raise InputValidationError("graphs must both be directed or both undirected")

        def ekey(G):
            return {(u, v) if G.is_directed() else frozenset((u, v)) for u, v in G.edges()}

        ea, eb = ekey(A), ekey(B)
        na, nb = set(A), set(B)
        res: dict[str, Any] = {
            "edge_jaccard": len(ea & eb) / len(ea | eb) if ea | eb else 1.0,
            "node_jaccard": len(na & nb) / len(na | nb),
            "common_edges": len(ea & eb), "edges_only_in_a": len(ea - eb), "edges_only_in_b": len(eb - ea),
        }

        def spec(G, lap):
            Uh = G.to_undirected() if G.is_directed() else G
            M = nx.to_numpy_array(Uh, weight="weight")
            if lap:
                M = np.diag(M.sum(1)) - M
            return np.sort(np.linalg.eigvalsh(M))[::-1]

        for name, lap in (("laplacian", True), ("adjacency", False)):
            sa, sb = spec(A, lap), spec(B, lap)
            k = max(len(sa), len(sb))
            sa, sb = np.pad(sa, (0, k - len(sa))), np.pad(sb, (0, k - len(sb)))
            res[f"{name}_spectral_distance"] = float(np.linalg.norm(sa - sb))
        out = Out(res)
        if p.edit_distance:
            if A.number_of_nodes() <= p.ged_max_nodes and B.number_of_nodes() <= p.ged_max_nodes:
                import time

                t0 = time.perf_counter()
                ged = nx.graph_edit_distance(A, B, timeout=p.ged_timeout_s)
                exact = time.perf_counter() - t0 < p.ged_timeout_s * 0.99
                res["graph_edit_distance"] = ged
                res["ged_exact"] = exact
                res["ged_costs"] = "unit cost node/edge insertion, deletion; labels ignored (structural GED)"
                if not exact:
                    out.warnings.append("GED search timed out; value is an upper bound.")
            else:
                res["graph_edit_distance"] = None
                out.warnings.append(f"GED skipped: graphs exceed ged_max_nodes={p.ged_max_nodes}")
        out.check("jaccard_in_unit_interval", 0 <= res["edge_jaccard"] <= 1)
        return out

    # ------------------------------------------------------------------ partitioning
    @algorithm("partitioning", inputs=PartitionInputs, capabilities=["graph_partitioning", "bisection", "spectral_partitioning"],
               backend="networkx.kernighan_lin_bisection | Fiedler vector", deterministic=False,
               complexity="KL O(n^2 log n) per pass; spectral O(n^3)")
    def partitioning(self, p: PartitionInputs, ctx) -> Out:
        """Graph bisection by Kernighan-Lin or by the sign/median of the Fiedler vector; reports cut size and balance."""
        G = build_graph(p.graph, max_nodes=5000)
        out = Out({})
        U = _undirected(G, out, "partitioning")
        if U.number_of_nodes() < 2:
            raise InputValidationError("need at least two nodes")
        if p.method == "kernighan_lin":
            seed = int(ctx.rng().integers(0, 2**31 - 1))
            a, b = nx.algorithms.community.kernighan_lin_bisection(U, max_iter=p.max_iter, weight="weight", seed=seed)
        else:
            nodes = list(U.nodes())
            L = nx.laplacian_matrix(U, nodelist=nodes, weight="weight").toarray().astype(float)
            _, V = np.linalg.eigh(L)
            f = V[:, 1]
            med = np.median(f)
            a = {nodes[i] for i in range(len(nodes)) if f[i] < med}
            b = set(nodes) - a
            if not a or not b:  # ties: split by order
                order = np.argsort(f)
                a = {nodes[i] for i in order[: len(nodes) // 2]}
                b = set(nodes) - a
        cut = nx.cut_size(U, a, b, weight="weight")
        out.outputs.update({"method": p.method, "part_a": sorted(a, key=str), "part_b": sorted(b, key=str), "cut_size": cut,
                            "balance": min(len(a), len(b)) / max(len(a), len(b)),
                            "normalized_cut": nx.normalized_cut_size(U, a, b, weight="weight") if cut > 0 else 0.0})
        out.check("parts_cover_graph", len(a) + len(b) == U.number_of_nodes() and not (a & b))
        if U.number_of_nodes() <= 2000:
            out.visualizations.append(graph_viz("Bisection", U, groups={n: 0 if n in a else 1 for n in U}))
        return out

    # ------------------------------------------------------------------ link prediction
    @algorithm("link_prediction", inputs=LinkPredictionInputs, capabilities=["link_prediction", "held_out_evaluation"],
               backend="networkx", deterministic=False, complexity="O(#pairs * d)",
               assumptions=["Missing links are missing at random (random held-out edges)", "Undirected graph"])
    def link_prediction(self, p: LinkPredictionInputs, ctx) -> Out:
        """Neighbourhood-based link prediction with held-out-edge AUC and precision evaluation."""
        G = build_graph(p.graph, max_nodes=20_000)
        out = Out({})
        U = _undirected(G, out, "link prediction")
        U = nx.Graph(U)
        U.remove_edges_from(nx.selfloop_edges(U))
        fn = {"jaccard": nx.jaccard_coefficient, "adamic_adar": nx.adamic_adar_index,
              "resource_allocation": nx.resource_allocation_index, "preferential_attachment": nx.preferential_attachment,
              "common_neighbors": lambda g, eb: ((u, v, len(list(nx.common_neighbors(g, u, v)))) for u, v in eb)}[p.method]
        rng = ctx.rng()
        nodes = list(U.nodes())
        n = len(nodes)

        def sample_non_edges(g, k):
            res, seen = [], set()
            tries = 0
            while len(res) < k and tries < 50 * k + 1000:
                tries += 1
                i, j = rng.integers(0, n, 2)
                if i == j:
                    continue
                u, v = nodes[i], nodes[j]
                key = frozenset((u, v))
                if key in seen or g.has_edge(u, v):
                    continue
                seen.add(key)
                res.append((u, v))
            return res

        if p.evaluate:
            edges = list(U.edges())
            k = max(1, int(round(p.test_fraction * len(edges))))
            if len(edges) < 5:
                raise InputValidationError("need at least 5 edges for held-out evaluation")
            test_idx = rng.choice(len(edges), size=k, replace=False)
            test = [edges[i] for i in test_idx]
            train = U.copy()
            train.remove_edges_from(test)
            neg = sample_non_edges(U, k)
            sp = np.array([s for _, _, s in fn(train, test)], dtype=float)
            sn = np.array([s for _, _, s in fn(train, neg)], dtype=float)
            auc = _auc(sp, sn)
            # precision among top-k of pooled positives+negatives
            pooled = np.concatenate([sp, sn])
            lab = np.concatenate([np.ones(len(sp)), np.zeros(len(sn))])
            order = np.argsort(-pooled, kind="stable")
            prec = float(lab[order[:k]].mean())
            boot = []
            for _ in range(200):
                bp = rng.choice(sp, len(sp))
                bn = rng.choice(sn, len(sn))
                boot.append(_auc(bp, bn))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            out.outputs["evaluation"] = {"auc": auc, "precision_at_k_balanced": prec, "n_test_edges": k, "n_negative_samples": len(neg),
                                         "auc_meaning": "probability a held-out true edge scores higher than a random non-edge"}
            out.uncertainty.append(UncertaintyEstimate(quantity="auc", estimate=auc, lower=float(lo), upper=float(hi), level=0.95,
                                                       kind="bootstrap_interval", source="aleatoric", method="bootstrap over test pairs (200)",
                                                       interpretation="Sampling variability of AUC for this split only."))
            out.check("auc_better_than_random", auc > 0.5, auc, severity="warning")
        n_pairs = n * (n - 1) // 2 - U.number_of_edges()
        if n_pairs <= p.max_candidate_pairs:
            cands = nx.non_edges(U)
        else:
            cands = sample_non_edges(U, p.max_candidate_pairs)
            out.warnings.append(f"candidate pairs sampled ({p.max_candidate_pairs} of {n_pairs})")
        scored = sorted(((u, v, float(s)) for u, v, s in fn(U, cands)), key=lambda t: -t[2])[: p.top_k]
        out.outputs.update({"method": p.method, "predictions": [list(t) for t in scored]})
        return out

    # ------------------------------------------------------------------ generators
    @algorithm("random_graph", inputs=GeneratorInputs, capabilities=["random_graph_generation", "erdos_renyi", "barabasi_albert",
               "watts_strogatz", "stochastic_block_model", "configuration_model", "random_geometric_graph"],
               backend="networkx generators (seeded)", deterministic=False, complexity="O(n + m) (ER O(n^2) for dense p)")
    def random_graph(self, p: GeneratorInputs, ctx) -> Out:
        """Seeded random graph generators (ER, BA, WS, SBM, configuration, random geometric) with sanity checks."""
        seed = int(ctx.rng().integers(0, 2**31 - 1))
        out = Out({})
        n = p.n
        if p.model == "erdos_renyi":
            if n > 5000 and p.p > 0.01:
                raise InputValidationError("dense ER graph too large (n > 5000 with p > 0.01)")
            G = nx.fast_gnp_random_graph(n, p.p, seed=seed) if p.p < 0.1 else nx.gnp_random_graph(n, p.p, seed=seed)
            exp_m = p.p * n * (n - 1) / 2
            sd = np.sqrt(n * (n - 1) / 2 * p.p * (1 - p.p))
            out.check("edge_count_vs_expectation", abs(G.number_of_edges() - exp_m) <= 5 * sd + 1,
                      {"edges": G.number_of_edges(), "expected": exp_m}, severity="warning")
        elif p.model == "barabasi_albert":
            if p.m >= n:
                raise InputValidationError("m must be < n")
            G = nx.barabasi_albert_graph(n, p.m, seed=seed)
            out.check("edge_count", G.number_of_edges() == (n - p.m) * p.m)
        elif p.model == "watts_strogatz":
            if p.k >= n:
                raise InputValidationError("k must be < n")
            G = nx.watts_strogatz_graph(n, p.k, p.p, seed=seed)
            out.check("edge_count", G.number_of_edges() == n * (p.k // 2))
        elif p.model == "stochastic_block":
            if not p.block_sizes or not p.block_probs:
                raise InputValidationError("stochastic_block requires block_sizes and block_probs")
            P = np.asarray(p.block_probs, dtype=float)
            if P.shape != (len(p.block_sizes),) * 2 or not np.allclose(P, P.T) or P.min() < 0 or P.max() > 1:
                raise InputValidationError("block_probs must be a symmetric BxB matrix of probabilities")
            if sum(p.block_sizes) > 20_000:
                raise InputValidationError("total block size exceeds 20000")
            G = nx.stochastic_block_model(p.block_sizes, P.tolist(), seed=seed)
            for _v, d in G.nodes(data=True):
                d.pop("block", None)
            out.outputs["block_membership"] = [b for b, s in enumerate(p.block_sizes) for _ in range(s)]
        elif p.model == "configuration":
            if not p.degree_sequence:
                raise InputValidationError("configuration requires degree_sequence")
            if sum(p.degree_sequence) % 2 or min(p.degree_sequence) < 0:
                raise InputValidationError("degree sequence must be non-negative with even sum")
            M = nx.configuration_model(p.degree_sequence, seed=seed)
            multi = M.number_of_edges()
            G = nx.Graph(M)
            loops = nx.number_of_selfloops(G)
            G.remove_edges_from(nx.selfloop_edges(G))
            out.outputs["removed_multi_edges_and_self_loops"] = multi - G.number_of_edges()
            if multi - G.number_of_edges() > 0:
                out.warnings.append(f"Simplified the multigraph: removed {multi - G.number_of_edges()} parallel edges / {loops} self-loops; realised degrees differ slightly.")
        else:
            G = nx.random_geometric_graph(n, p.radius, dim=p.dim, seed=seed)
            out.outputs["positions"] = {v: d["pos"] for v, d in G.nodes(data=True)}
            for _, d in G.nodes(data=True):
                d.pop("pos", None)
        deg = np.array([d for _, d in G.degree()], dtype=float)
        out.outputs.update({"model": p.model, "seed_used": seed, "n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(),
                            "mean_degree": float(deg.mean()) if deg.size else 0.0,
                            "average_clustering": nx.average_clustering(G) if G.number_of_nodes() <= 20_000 else None,
                            "n_components": nx.number_connected_components(G)})
        if p.return_edges:
            out.outputs["graph"] = {"edges": [[u, v] for u, v in G.edges()], "nodes": list(G.nodes()), "directed": False}
        vals, counts = np.unique(deg.astype(int), return_counts=True)
        out.visualizations.append(viz.bar("Degree distribution", vals.tolist(), counts.tolist(), "count"))
        if G.number_of_nodes() <= 500:
            out.visualizations.append(graph_viz(f"{p.model} sample", G))
        return out

    # ------------------------------------------------------------------ bipartite
    @algorithm("bipartite_projection", inputs=BipartiteInputs, capabilities=["bipartite_graphs", "bipartite_projection"],
               backend="networkx.algorithms.bipartite", complexity="O(sum over bottom nodes of deg^2)")
    def bipartite_projection(self, p: BipartiteInputs, ctx) -> Out:
        """One-mode projection of a bipartite graph (unweighted, shared-neighbour count, Newman collaboration or Jaccard)."""
        from networkx.algorithms import bipartite

        G = build_graph(p.graph)
        out = Out({})
        U = _undirected(G, out, "bipartite projection")
        top = set(p.project_onto)
        missing = top - set(U)
        if missing:
            raise InputValidationError(f"project_onto nodes not in graph: {sorted(missing, key=str)[:5]}")
        bad = [(u, v) for u, v in U.edges() if (u in top) == (v in top)]
        if bad:
            raise InputValidationError(f"graph is not bipartite with respect to the given node set; offending edges: {bad[:5]}")
        top_nodes = sorted(top, key=str)  # a set's order is hash-dependent and would order the projected edges
        if p.weighting == "none":
            P = bipartite.projected_graph(U, top_nodes)
        elif p.weighting == "shared_neighbors":
            P = bipartite.weighted_projected_graph(U, top_nodes)
        elif p.weighting == "newman":
            P = bipartite.collaboration_weighted_projected_graph(U, top_nodes)
        else:
            P = bipartite.overlap_weighted_projected_graph(U, top_nodes, jaccard=True)
        out.outputs.update({"weighting": p.weighting, "n_nodes": P.number_of_nodes(), "n_edges": P.number_of_edges(),
                            "edges": edge_list(P), "density": nx.density(P)})
        out.check("is_bipartite", True)
        if P.number_of_nodes() <= 2000:
            out.visualizations.append(graph_viz("Projection", P))
        return out

    # ------------------------------------------------------------------ hypergraph
    @algorithm("hypergraph_analysis", inputs=HypergraphInputs, capabilities=["hypergraphs", "clique_expansion", "incidence_matrix"],
               backend="numpy + networkx", complexity="O(sum |e|^2)")
    def hypergraph_analysis(self, p: HypergraphInputs, ctx) -> Out:
        """Incidence matrix, node degrees, edge-size distribution, clique expansion and hyperedge line graph."""
        H = p.hypergraph
        if len(H.hyperedges) > 20_000 or sum(len(e) for e in H.hyperedges) > 500_000:
            raise InputValidationError("hypergraph too large (max 20000 hyperedges / 500000 incidences)")
        if not H.hyperedges:
            raise InputValidationError("hypergraph has no hyperedges")
        nodes = H.nodes or sorted({v for e in H.hyperedges for v in e}, key=str)
        unknown = {v for e in H.hyperedges for v in e} - set(nodes)
        if unknown:
            raise InputValidationError(f"hyperedges reference unknown nodes: {sorted(unknown, key=str)[:5]}")
        if len(nodes) > 20_000:
            raise InputValidationError("too many nodes (max 20000)")
        w = np.asarray(H.weights if H.weights is not None else [1.0] * len(H.hyperedges), dtype=float)
        if len(w) != len(H.hyperedges):
            raise InputValidationError("weights must have one entry per hyperedge")
        idx = {n: i for i, n in enumerate(nodes)}
        rows = [idx[v] for e in H.hyperedges for v in set(e)]
        cols = [j for j, e in enumerate(H.hyperedges) for _ in set(e)]
        Inc = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(nodes), len(H.hyperedges)))
        deg = np.asarray(Inc.sum(1)).ravel()
        wdeg = Inc @ w
        sizes = np.asarray(Inc.sum(0)).ravel()
        C = nx.Graph()
        C.add_nodes_from(nodes)
        for j, e in enumerate(H.hyperedges):
            members = sorted(set(e), key=str)
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    u, v = members[a], members[b]
                    inc = w[j] if p.weighted_clique_expansion else 1.0
                    if C.has_edge(u, v):
                        C[u][v]["weight"] += inc
                    else:
                        C.add_edge(u, v, weight=inc)
        overlap = (Inc.T @ Inc).tocoo()
        line_edges = [[int(i), int(j), float(v)] for i, j, v in zip(overlap.row, overlap.col, overlap.data, strict=True) if i < j]
        vals, counts = np.unique(sizes.astype(int), return_counts=True)
        out = Out({"n_nodes": len(nodes), "n_hyperedges": len(H.hyperedges), "nodes": nodes,
                   "node_degree": {str(n): int(deg[i]) for i, n in enumerate(nodes)},
                   "node_weighted_degree": {str(n): float(wdeg[i]) for i, n in enumerate(nodes)},
                   "edge_sizes": sizes.astype(int), "edge_size_distribution": {"size": vals, "count": counts},
                   "mean_edge_size": float(sizes.mean()), "max_edge_size": int(sizes.max()),
                   "incidence_coo": {"row": rows, "col": cols, "shape": [len(nodes), len(H.hyperedges)]},
                   "clique_expansion_edges": edge_list(C), "clique_expansion_components": nx.number_connected_components(C),
                   "line_graph_edges": line_edges[:100_000],
                   "line_graph_note": "hyperedge i - hyperedge j with weight = number of shared nodes"})
        out.check("degree_sum_equals_size_sum", abs(deg.sum() - sizes.sum()) < 1e-9)
        out.visualizations.append(viz.bar("Hyperedge size distribution", vals.tolist(), counts.tolist(), "count"))
        if len(nodes) <= 1000:
            out.visualizations.append(graph_viz("Clique expansion", C, values={n: deg[idx[n]] for n in nodes}))
        return out

    # ------------------------------------------------------------------ sparse
    @algorithm("sparse_adjacency", inputs=SparseInputs, capabilities=["sparse_matrix_conversion", "adjacency_matrix"],
               backend="scipy.sparse", complexity="O(n + m)")
    def sparse_adjacency(self, p: SparseInputs, ctx) -> Out:
        """Convert to a COO/CSR adjacency (and optional Laplacian) preserving weights, direction and node order."""
        G = build_graph(p.graph)
        nodes = list(p.node_order) if p.node_order is not None else list(G.nodes())
        if set(nodes) != set(G.nodes()) or len(nodes) != G.number_of_nodes():
            raise InputValidationError("node_order must be a permutation of the graph's nodes")
        weighted = is_weighted(G)
        A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", dtype=float, format="coo")
        csr = A.tocsr()
        symmetric = (abs(csr - csr.T) > 1e-12).nnz == 0
        res: dict[str, Any] = {
            "format": "coo", "row": A.row, "col": A.col, "data": A.data, "shape": list(A.shape), "nnz": int(A.nnz),
            "node_order": nodes, "csr": {"indptr": csr.indptr, "indices": csr.indices, "data": csr.data},
            "metadata": {"directed": G.is_directed(), "weighted": weighted, "symmetric": bool(symmetric), "dtype": "float64",
                         "convention": "A[i, j] = weight of edge node_order[i] -> node_order[j] (1.0 if unweighted)",
                         "undirected_storage": "both (i,j) and (j,i) stored" if not G.is_directed() else "one entry per arc",
                         "self_loops": nx.number_of_selfloops(G)},
        }
        if p.include_laplacian:
            Uh = G.to_undirected() if G.is_directed() else G
            Lp = nx.laplacian_matrix(Uh, nodelist=nodes, weight="weight").tocoo()
            res["laplacian"] = {"row": Lp.row, "col": Lp.col, "data": Lp.data.astype(float), "definition": "L = D - A (undirected)"}
        # round trip check
        R = nx.from_scipy_sparse_array(A, create_using=nx.DiGraph if G.is_directed() else nx.Graph)
        R = nx.relabel_nodes(R, dict(enumerate(nodes)))
        same = all(abs(R[u][v]["weight"] - d.get("weight", 1.0)) < 1e-12 for u, v, d in G.edges(data=True)) and \
            R.number_of_edges() == G.number_of_edges()
        out = Out(res)
        out.check("round_trip_preserves_edges_and_weights", same)
        out.check("undirected_is_symmetric", G.is_directed() or symmetric)
        return out
