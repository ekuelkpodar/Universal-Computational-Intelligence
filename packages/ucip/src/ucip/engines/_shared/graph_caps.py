"""Structure, symmetry, spectra and geometry capabilities of the Graph Engine (roadmap M4).

A mixin, so the algorithms register on the existing ``graph`` engine (no new engine). Each algorithm states its
complexity limit and refuses inputs above it before allocating. ``CAPABILITIES`` in
``ucip.engines._shared.capabilities`` maps every roadmap requirement to the operation that implements it, its
reference test and its failure test.

Interpretation rule: these are descriptions of topology. None of them on its own supports a causal or
functional conclusion about the system the graph represents.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Literal

import networkx as nx
import numpy as np
from pydantic import Field
from scipy import sparse
from scipy.sparse import linalg as sla

from ucip.core.engine import Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.systems import GraphInput
from ucip.engines._shared.graphs import build_graph

TOPOLOGY_ONLY = ("Describes topology only; it does not by itself support causal or functional interpretations "
                 "of the represented system.")


def _undirected_only(G: nx.Graph, what: str) -> None:
    if G.is_directed():
        raise InputValidationError(f"{what} is defined here for undirected graphs; give directed=false")


def _adj(G: nx.Graph, nodes: list[Any], weight: str | None = "weight") -> sparse.csr_matrix:
    return nx.to_scipy_sparse_array(G, nodelist=nodes, weight=weight, dtype=float, format="csr")


# ----------------------------------------------------------------------------- inputs
class StructEqInputs(Inputs):
    graph: GraphInput
    top_pairs: int = Field(20, ge=0, le=5000, description="most similar non-identical pairs to report")
    max_pairs: int = Field(2_000_000, ge=1000, le=50_000_000, description="refuse if A A^T would exceed this nnz")


class RoleInputs(Inputs):
    graph: GraphInput
    n_roles: int | None = Field(None, ge=2, le=50, description="None: choose 2..8 by silhouette")
    recursion: int = Field(2, ge=0, le=4)


class GraphletInputs(Inputs):
    graph: GraphInput
    max_wedges: int = Field(50_000_000, ge=1000, le=1_000_000_000)


class RedundancyChangeInputs(Inputs):
    before: GraphInput
    after: GraphInput
    pairs: list[tuple[Any, Any]] = Field(default_factory=list, max_length=200,
                                         description="source-target pairs whose redundancy is compared")


class AutomorphismInputs(Inputs):
    graph: GraphInput
    color_attribute: str | None = Field(None, description="node attribute that automorphisms must preserve")
    max_automorphisms: int = Field(10_000, ge=1, le=1_000_000)


class RefinementInputs(Inputs):
    graph: GraphInput
    color_attribute: str | None = None
    max_iterations: int = Field(50, ge=1, le=1000)


class InvariantInputs(Inputs):
    graph_a: GraphInput
    graph_b: GraphInput
    exact_max_nodes: int = Field(200, ge=0, le=2000, description="run an exact isomorphism test up to this size")


class DriftInputs(Inputs):
    before: GraphInput
    after: GraphInput
    n_null: int = Field(50, ge=10, le=2000)
    null_swaps: int | None = Field(None, ge=1, description="degree-preserving swaps per null draw; default = edge edits")


class FilterInputs(Inputs):
    graph: GraphInput
    signal: dict[str, float]
    kind: Literal["heat", "tikhonov", "high_pass"] = "heat"
    t: float = Field(1.0, gt=0, le=1e4, description="heat-kernel time")
    alpha: float = Field(1.0, gt=0, le=1e6, description="Tikhonov strength in (I + alpha L) x = y")
    missing: Literal["refuse", "zero"] = "refuse"


class EigenspaceInputs(Inputs):
    before: GraphInput
    after: GraphInput
    k: int = Field(4, ge=1, le=200)
    operator: Literal["laplacian", "normalized_laplacian", "adjacency"] = "laplacian"


class LocalizationInputs(Inputs):
    graph: GraphInput
    k: int = Field(5, ge=1, le=200)
    operator: Literal["adjacency", "laplacian"] = "adjacency"


class CurvatureInputs(Inputs):
    graph: GraphInput
    method: Literal["forman", "ollivier"] = "forman"
    alpha: float = Field(0.0, ge=0, lt=1, description="Ollivier idleness (mass kept at the node)")
    max_degree_ollivier: int = Field(200, ge=1, le=2000)


class ManifoldInputs(Inputs):
    graph: GraphInput
    n_sources: int = Field(50, ge=5, le=2000)
    n_quadruples: int = Field(2000, ge=10, le=200_000)


class EquivariantInputs(Inputs):
    graph: GraphInput
    layers: int = Field(2, ge=0, le=6)
    attributes: list[str] = Field(default_factory=list, description="numeric node attributes used as input features")


class LinkCompareInputs(Inputs):
    graph: GraphInput
    methods: list[Literal["jaccard", "adamic_adar", "resource_allocation", "preferential_attachment",
                          "common_neighbors"]] = ["resource_allocation", "jaccard", "preferential_attachment"]
    test_fraction: float = Field(0.1, gt=0, lt=0.5)
    n_bootstrap: int = Field(500, ge=50, le=10_000)


# ----------------------------------------------------------------------------- helpers
def _wl_colors(G: nx.Graph, init: dict[Any, Any], max_iter: int) -> tuple[dict[Any, int], int, bool]:
    colors = {v: hash(("c", init.get(v))) for v in G.nodes()}
    stable = False
    it = 0
    n_cls = len(set(colors.values()))
    while it < max_iter:
        it += 1
        new = {v: hash((colors[v], tuple(sorted(Counter(colors[u] for u in G.neighbors(v)).items())))) for v in G.nodes()}
        m = len(set(new.values()))
        colors = new
        if m == n_cls:
            stable = True
            break
        n_cls = m
    canon = {c: i for i, c in enumerate(sorted(set(colors.values())))}
    return {v: canon[c] for v, c in colors.items()}, it, stable


def _degree_preserving(G: nx.Graph, swaps: int, rng: np.random.Generator) -> nx.Graph:
    H = G.copy()
    if H.number_of_edges() < 2:
        return H
    try:
        nx.double_edge_swap(H, nswap=swaps, max_tries=swaps * 100, seed=int(rng.integers(0, 2**31 - 1)))
    except nx.NetworkXAlgorithmError:
        pass  # fewer swaps possible (e.g. near-complete graphs); the null draw keeps what was done
    return H


def _norm_lap_spectrum(G: nx.Graph) -> np.ndarray:
    nodes = list(G.nodes())
    A = _adj(G, nodes)
    deg = np.asarray(A.sum(1)).ravel()
    dinv = np.where(deg > 0, 1 / np.sqrt(np.where(deg > 0, deg, 1)), 0.0)
    Ln = np.diag((deg > 0).astype(float)) - (dinv[:, None] * A.toarray() * dinv[None, :])
    return np.linalg.eigvalsh(Ln)


def _w1_sorted(a: np.ndarray, b: np.ndarray) -> float:
    """Wasserstein-1 distance between two empirical distributions on the line (sizes may differ)."""
    from scipy.stats import wasserstein_distance

    return float(wasserstein_distance(a, b))


class GraphCapabilitiesMixin:
    """Mixed into :class:`ucip.engines.graph.GraphEngine`."""

    # ------------------------------------------------------------------ structure
    @algorithm("structural_equivalence", inputs=StructEqInputs,
               capabilities=["structural_equivalence", "neighbourhood_similarity"],
               backend="hashing of neighbour sets; sparse A A^T for similarity",
               complexity="exact classes O(sum of degrees); similarity O(nnz(A A^T)), refused above max_pairs",
               assumptions=[TOPOLOGY_ONLY], references=["Lorrain & White 1971"])
    def structural_equivalence(self, p: StructEqInputs, ctx) -> Out:
        """Exact structural-equivalence classes (identical neighbourhoods) and the most similar pairs (Jaccard)."""
        G = build_graph(p.graph)
        out = Out({})
        nodes = list(G.nodes())
        if G.is_directed():
            key_open = {v: (frozenset(G.successors(v)), frozenset(G.predecessors(v))) for v in nodes}
            key_closed = None
        else:
            key_open = {v: frozenset(G.neighbors(v)) for v in nodes}
            key_closed = {v: frozenset(G.neighbors(v)) | {v} for v in nodes}
        classes: dict[Any, list] = {}
        for v in nodes:
            classes.setdefault(key_open[v], []).append(v)
        eq = [c for c in classes.values() if len(c) > 1]
        adj_eq = []
        if key_closed is not None:
            cc: dict[Any, list] = {}
            for v in nodes:
                cc.setdefault(key_closed[v], []).append(v)
            adj_eq = [c for c in cc.values() if len(c) > 1]
        A = _adj(G, nodes, weight=None)
        A.data[:] = 1.0
        deg = np.asarray(A.sum(1)).ravel()
        est = float(np.sum(deg ** 2))
        pairs = []
        if p.top_pairs:
            if est > p.max_pairs:
                raise InputValidationError(f"similarity needs about {est:.0f} co-neighbour entries (> max_pairs "
                                           f"{p.max_pairs}); set top_pairs=0 for exact classes only")
            C = (A @ A.T).tocoo()
            m = C.row < C.col
            r, c, inter = C.row[m], C.col[m], C.data[m]
            union = deg[r] + deg[c] - inter
            jac = inter / np.maximum(union, 1)
            o = np.argsort(-jac, kind="stable")
            for i in o:
                if len(pairs) >= p.top_pairs:
                    break
                if jac[i] < 1.0 or key_open[nodes[r[i]]] != key_open[nodes[c[i]]]:
                    pairs.append({"u": str(nodes[r[i]]), "v": str(nodes[c[i]]), "jaccard": float(jac[i]),
                                  "common_neighbours": int(inter[i])})
        out.outputs.update({"classes_nonadjacent": [[str(x) for x in c] for c in eq],
                            "classes_adjacent": [[str(x) for x in c] for c in adj_eq],
                            "n_nodes_in_classes": int(sum(len(c) for c in eq) + sum(len(c) for c in adj_eq)),
                            "most_similar_pairs": pairs,
                            "definition": "u ~ v iff N(u) = N(v) (non-adjacent) or N[u] = N[v] (adjacent; closed "
                                          "neighbourhoods); directed: equal in- and out-neighbour sets"})
        out.check("classes_partition_subset", all(len(set(c)) == len(c) for c in eq))
        return out

    @algorithm("role_profiles", inputs=RoleInputs, capabilities=["role_discovery", "structural_roles"],
               backend="ReFeX-style recursive features + k-means (scikit-learn) with silhouette selection",
               complexity="O(recursion * edges) features + k-means; n <= 50000", deterministic=False,
               assumptions=[TOPOLOGY_ONLY, "Roles are clusters of structural features, not functions"],
               references=["Henderson et al. 2011 (ReFeX)", "Henderson et al. 2012 (RolX)"])
    def role_profiles(self, p: RoleInputs, ctx) -> Out:
        """Structural role profiles: recursive neighbourhood features clustered into roles."""
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        G = build_graph(p.graph)
        _undirected_only(G, "role_profiles")
        nodes = list(G.nodes())
        n = len(nodes)
        if n < 4:
            raise InputValidationError("role_profiles needs at least 4 nodes")
        idx = {v: i for i, v in enumerate(nodes)}
        A = _adj(G, nodes, weight=None)
        A.data[:] = 1.0
        deg = np.asarray(A.sum(1)).ravel()
        tri = np.array([nx.triangles(G, v) for v in nodes], float)
        ego_int = deg + tri
        ego_out = np.asarray(A @ deg).ravel() - deg - 2 * tri
        clus = np.where(deg > 1, 2 * tri / np.maximum(deg * (deg - 1), 1), 0.0)
        F = np.column_stack([deg, clus, ego_int, ego_out])
        names = ["degree", "clustering", "egonet_internal_edges", "egonet_boundary_edges"]
        base = F
        for r in range(p.recursion):
            mean_n = (A @ base) / np.maximum(deg, 1)[:, None]
            sum_n = A @ base
            base = np.column_stack([mean_n, sum_n])
            F = np.column_stack([F, base])
            names += [f"mean_nbr[{r}]:{i}" for i in range(base.shape[1] // 2)] + \
                [f"sum_nbr[{r}]:{i}" for i in range(base.shape[1] // 2)]
            base = np.log1p(np.abs(base))
        X = np.log1p(np.abs(F))
        sd = X.std(0)
        X = (X[:, sd > 1e-12] - X[:, sd > 1e-12].mean(0)) / sd[sd > 1e-12]
        rng = ctx.rng()
        out = Out({})
        uniq = len({tuple(np.round(r, 9)) for r in X}) if X.shape[1] else 1
        if X.shape[1] == 0 or uniq < 2:
            labels = np.zeros(n, int)
            chosen, sil = 1, None
            out.warnings.append("All nodes have identical structural features: one role.")
        else:
            ks = [p.n_roles] if p.n_roles else list(range(2, min(8, uniq) + 1))
            best = None
            for k in ks:
                km = KMeans(n_clusters=min(k, uniq), n_init=10, random_state=int(rng.integers(0, 2**31 - 1))).fit(X)
                s = silhouette_score(X, km.labels_) if 1 < len(set(km.labels_)) < n else -1.0
                if best is None or s > best[0]:
                    best = (s, k, km.labels_)
            sil, chosen, labels = best
        roles: dict[int, dict[str, Any]] = {}
        for r in sorted(set(labels.tolist())):
            m = labels == r
            roles[int(r)] = {"size": int(m.sum()), "mean_degree": float(deg[m].mean()),
                             "mean_clustering": float(clus[m].mean()),
                             "examples": [str(nodes[i]) for i in np.flatnonzero(m)[:5]]}
        out.outputs.update({"roles": {str(nodes[i]): int(labels[i]) for i in range(n)}, "role_summary": roles,
                            "n_roles": int(len(roles)), "silhouette": None if sil is None else float(sil),
                            "features": names[:40], "n_features": int(F.shape[1])})
        del idx
        return out

    @algorithm("graphlet_counts", inputs=GraphletInputs, capabilities=["higher_order_motifs", "graphlets"],
               backend="exact combinatorial counts (non-induced) converted to induced counts",
               complexity="O(sum d^2) for wedges and 4-cycles, O(m * d_max^2) for 4-cliques; refused above max_wedges",
               assumptions=[TOPOLOGY_ONLY], references=["Pržulj 2007", "Ortmann & Brandes 2017"])
    def graphlet_counts(self, p: GraphletInputs, ctx) -> Out:
        """Exact induced counts of all connected 3- and 4-node graphlets (undirected, simple)."""
        G = build_graph(p.graph)
        _undirected_only(G, "graphlet_counts")
        G = nx.Graph(G)
        G.remove_edges_from(nx.selfloop_edges(G))
        nodes = list(G.nodes())
        A = _adj(G, nodes, weight=None)
        A.data[:] = 1.0
        d = np.asarray(A.sum(1)).ravel()
        wedges = float(np.sum(d * (d - 1) / 2))
        if wedges > p.max_wedges:
            raise InputValidationError(f"{wedges:.0f} wedges exceed max_wedges={p.max_wedges}")
        A2 = (A @ A).tocsr()
        t_v = np.asarray((A2.multiply(A)).sum(1)).ravel() / 2  # triangles at each node
        T = float(t_v.sum() / 3)
        C = A2.tocoo()
        off = C.row < C.col
        cn = C.data[off]
        N_c4 = float(np.sum(cn * (cn - 1) / 2) / 2)
        E = sparse.triu(A, 1).tocoo()
        # common neighbours of each edge (an empty index would return a sparse object, not numbers)
        t_e = np.asarray(A2[E.row, E.col]).ravel().astype(float) if E.nnz else np.zeros(0)
        N_diamond = float(np.sum(t_e * (t_e - 1) / 2))
        N_path = float(np.sum((d[E.row] - 1) * (d[E.col] - 1)) - 3 * T)
        N_star = float(np.sum(d * (d - 1) * (d - 2) / 6))
        N_tailed = float(np.sum(t_v * (d - 2)))
        nbr = [set(G.neighbors(v)) for v in nodes]
        pos = {v: i for i, v in enumerate(nodes)}
        K4 = 0
        for u, v in G.edges():
            a, b = sorted((pos[u], pos[v]))
            common = [x for x in (nbr[a] & nbr[b]) if pos[x] > b]
            cs = set(common)
            K4 += sum(1 for x in common for y in nbr[pos[x]] if y in cs and pos[y] > pos[x])
        K4i = float(K4)
        Di = N_diamond - 6 * K4i
        C4i = N_c4 - Di - 3 * K4i
        Ti = N_tailed - 4 * Di - 12 * K4i
        Si = N_star - Ti - 2 * Di - 4 * K4i
        Pi = N_path - 2 * Ti - 4 * C4i - 6 * Di - 12 * K4i
        out = Out({"three_node": {"triangle": T, "path": wedges - 3 * T},
                   "four_node": {"path": Pi, "star": Si, "cycle": C4i, "tailed_triangle": Ti, "diamond": Di,
                                 "clique": K4i},
                   "definition": "induced, connected subgraphs; self-loops and multi-edges ignored; weights ignored"})
        out.check("counts_non_negative", all(x >= -1e-9 for x in (Pi, Si, C4i, Ti, Di, K4i)))
        return out

    @algorithm("redundancy_change", inputs=RedundancyChangeInputs,
               capabilities=["dependency_change", "redundancy_change", "structural_change"],
               backend="networkx (articulation points, bridges, node connectivity by max-flow)",
               complexity="O(n + m) for cut vertices and bridges; O(max-flow) per pair (<= 200 pairs, n <= 50000)",
               assumptions=[TOPOLOGY_ONLY, "Nodes are matched by identifier between snapshots"])
    def redundancy_change(self, p: RedundancyChangeInputs, ctx) -> Out:
        """How dependency (cut vertices, bridges, minimum node cuts) and redundancy (node-disjoint paths) changed."""
        from networkx.algorithms.connectivity import local_node_connectivity, minimum_st_node_cut

        B, Af = build_graph(p.before, name="before"), build_graph(p.after, name="after")
        _undirected_only(B, "redundancy_change")
        _undirected_only(Af, "redundancy_change")
        out = Out({})

        def summary(G):
            return {"articulation_points": {str(v) for v in nx.articulation_points(G)},
                    "bridges": {tuple(sorted((str(u), str(v)))) for u, v in nx.bridges(G)},
                    "components": nx.number_connected_components(G)}

        sb, sa = summary(B), summary(Af)
        pairs = []
        for s, t in p.pairs:
            ctx.check_cancelled()
            row: dict[str, Any] = {"source": str(s), "target": str(t)}
            for label, G in (("before", B), ("after", Af)):
                if s not in G or t not in G:
                    raise InputValidationError(f"pair ({s}, {t}) not in the {label} graph")
                if nx.has_path(G, s, t) and not G.has_edge(s, t):
                    row[f"{label}_node_disjoint_paths"] = int(local_node_connectivity(G, s, t))
                    row[f"{label}_min_node_cut"] = sorted(str(x) for x in minimum_st_node_cut(G, s, t))
                else:
                    row[f"{label}_node_disjoint_paths"] = None if not nx.has_path(G, s, t) else "adjacent"
                    row[f"{label}_min_node_cut"] = None
            bp, ap = row["before_node_disjoint_paths"], row["after_node_disjoint_paths"]
            row["redundancy_lost"] = isinstance(bp, int) and (ap is None or (isinstance(ap, int) and ap < bp))
            pairs.append(row)
        out.outputs.update({
            "new_cut_vertices": sorted(sa["articulation_points"] - sb["articulation_points"]),
            "removed_cut_vertices": sorted(sb["articulation_points"] - sa["articulation_points"]),
            "new_bridges": sorted(list(x) for x in sa["bridges"] - sb["bridges"]),
            "removed_bridges": sorted(list(x) for x in sb["bridges"] - sa["bridges"]),
            "components": {"before": sb["components"], "after": sa["components"]},
            "pairs": pairs, "n_pairs_with_redundancy_loss": sum(1 for r in pairs if r["redundancy_lost"]),
            "edges_added": int(sum(1 for e in Af.edges() if not B.has_edge(*e))),
            "edges_removed": int(sum(1 for e in B.edges() if not Af.has_edge(*e)))})
        return out

    # ------------------------------------------------------------------ symmetry
    @algorithm("automorphisms", inputs=AutomorphismInputs,
               capabilities=["graph_automorphisms", "orbits", "color_preserving_orbits", "symmetry"],
               backend="VF2 (networkx GraphMatcher); orbits by pairwise mapping tests within refinement classes",
               complexity="worst case exponential; n <= 300; enumeration capped at max_automorphisms",
               assumptions=[TOPOLOGY_ONLY], references=["Cordella et al. 2004 (VF2)"])
    def automorphisms(self, p: AutomorphismInputs, ctx) -> Out:
        """Exact orbits (optionally colour-preserving) and the automorphism group size when enumerable."""
        from networkx.algorithms import isomorphism as iso

        G = build_graph(p.graph, max_nodes=300)
        out = Out({})
        color = {v: (G.nodes[v].get(p.color_attribute) if p.color_attribute else None) for v in G.nodes()}
        if p.color_attribute and all(c is None for c in color.values()):
            raise InputValidationError(f"no node has attribute '{p.color_attribute}'")
        nx.set_node_attributes(G, color, "_c")
        wl, _, _ = _wl_colors(G.to_undirected() if G.is_directed() else G, color, 100)
        match = iso.categorical_node_match("_c", None)
        GM = iso.DiGraphMatcher if G.is_directed() else iso.GraphMatcher
        # exact orbits: within each refinement class, test whether some automorphism maps rep -> v
        orbits: list[list[Any]] = []
        for cls in sorted({c for c in wl.values()}):
            members = [v for v in G.nodes() if wl[v] == cls]
            remaining = list(members)
            while remaining:
                rep = remaining.pop(0)
                orbit = [rep]
                for v in list(remaining):
                    ctx.check_cancelled()
                    H1, H2 = G.copy(), G.copy()
                    nx.set_node_attributes(H1, {rep: ("pin",)}, "_pin")
                    nx.set_node_attributes(H2, {v: ("pin",)}, "_pin")
                    m = GM(H1, H2, node_match=iso.categorical_node_match(["_c", "_pin"], [None, None]))
                    if m.is_isomorphic():
                        orbit.append(v)
                        remaining.remove(v)
                orbits.append(orbit)
        count, complete = 0, True
        for _ in GM(G, G, node_match=match).isomorphisms_iter():
            count += 1
            if count >= p.max_automorphisms:
                complete = False
                break
        n_wl = len(set(wl.values()))
        out.outputs.update({
            "orbits": [[str(x) for x in o] for o in sorted(orbits, key=lambda o: (-len(o), str(o[0])))],
            "n_orbits": len(orbits), "refinement_classes": n_wl,
            "orbits_exact": True, "group_size": count if complete else None,
            "group_size_lower_bound": count, "enumeration_complete": complete,
            "color_attribute": p.color_attribute,
            "note": "Orbits are exact (each pair tested for an automorphism). Colour refinement classes can merge "
                    "nodes in different orbits; they are reported for comparison only."})
        out.check("orbits_refine_refinement_classes", len(orbits) >= n_wl, {"orbits": len(orbits), "classes": n_wl})
        if not complete:
            out.warnings.append(f"Automorphism enumeration stopped at {p.max_automorphisms}; group size is a lower bound.")
        return out

    @algorithm("color_refinement", inputs=RefinementInputs,
               capabilities=["approximate_neighbourhood_equivalence", "weisfeiler_lehman", "color_refinement"],
               backend="1-dimensional Weisfeiler-Lehman colour refinement", complexity="O((n + m) log n) per iteration",
               assumptions=[TOPOLOGY_ONLY, "Classes are an equitable partition; they can be coarser than orbits"],
               references=["Weisfeiler & Leman 1968", "Grohe et al. 2021"])
    def color_refinement(self, p: RefinementInputs, ctx) -> Out:
        """Colour-refinement (1-WL) classes: an approximate, efficiently computable neighbourhood equivalence."""
        G = build_graph(p.graph)
        U = G.to_undirected() if G.is_directed() else G
        init = {v: (G.nodes[v].get(p.color_attribute) if p.color_attribute else None) for v in G.nodes()}
        colors, it, stable = _wl_colors(U, init, p.max_iterations)
        classes: dict[int, list] = {}
        for v, c in colors.items():
            classes.setdefault(c, []).append(str(v))
        out = Out({"classes": sorted(classes.values(), key=lambda c: (-len(c), c[0])), "n_classes": len(classes),
                   "iterations": it, "stable": stable,
                   "graph_hash": nx.weisfeiler_lehman_graph_hash(U, iterations=min(it + 1, 10)),
                   "note": "Equal colours do not imply an automorphism maps one node to the other (use automorphisms "
                           "for exact orbits)."})
        if G.is_directed():
            out.warnings.append("Directed graph refined on its undirected version.")
        out.check("refinement_stable", stable, {"iterations": it}, severity="warning")
        return out

    @algorithm("invariant_check", inputs=InvariantInputs, capabilities=["graph_invariants", "isomorphism_screening"],
               backend="degree sequence, triangles, WL hash, Laplacian spectrum; exact VF2 test for small graphs",
               complexity="invariants O(n^3) (spectrum, n <= 3000); exact test exponential worst case (n <= exact_max_nodes)")
    def invariant_check(self, p: InvariantInputs, ctx) -> Out:
        """Compare isomorphism invariants of two graphs. A differing invariant proves non-isomorphism; agreeing
        invariants prove nothing unless the exact test runs."""
        A, B = build_graph(p.graph_a, max_nodes=3000, name="graph_a"), build_graph(p.graph_b, max_nodes=3000, name="graph_b")
        if A.is_directed() != B.is_directed():
            raise InputValidationError("both graphs must be directed or both undirected")
        inv: dict[str, Any] = {}

        def lap(G):
            U = G.to_undirected() if G.is_directed() else G
            return np.linalg.eigvalsh(nx.laplacian_matrix(U, weight=None).toarray().astype(float))

        checks = [("n_nodes", lambda G: G.number_of_nodes()), ("n_edges", lambda G: G.number_of_edges()),
                  ("degree_sequence", lambda G: sorted(d for _, d in G.degree())),
                  ("triangles", lambda G: sum(nx.triangles(G.to_undirected() if G.is_directed() else G).values()) // 3),
                  ("wl_hash", lambda G: nx.weisfeiler_lehman_graph_hash(G, iterations=4))]
        first_diff = None
        for name, f in checks:
            a, b = f(A), f(B)
            inv[name] = {"equal": a == b}
            if a != b and first_diff is None:
                first_diff = name
        sa, sb = lap(A), lap(B)
        same_spec = sa.shape == sb.shape and bool(np.allclose(sa, sb, atol=1e-8))
        inv["laplacian_spectrum"] = {"equal": same_spec}
        if not same_spec and first_diff is None:
            first_diff = "laplacian_spectrum"
        exact = None
        if first_diff is None and A.number_of_nodes() <= p.exact_max_nodes:
            exact = nx.is_isomorphic(A, B)
        verdict = ("not_isomorphic" if first_diff is not None else
                   "isomorphic" if exact else "not_isomorphic" if exact is False else "undetermined")
        return Out({"verdict": verdict, "distinguishing_invariant": first_diff, "invariants": inv,
                    "exact_test_run": exact is not None,
                    "certainty": ("proof: an invariant differs" if first_diff else
                                  "exact isomorphism test" if exact is not None else
                                  "none: all invariants agree but no exact test was run")})

    # ------------------------------------------------------------------ spectra
    @algorithm("spectral_drift", inputs=DriftInputs, capabilities=["spectral_drift", "structural_change_detection"],
               backend="normalised-Laplacian spectral distribution (Wasserstein-1) against a degree-preserving null",
               complexity="O(n^3) per spectrum (n <= 3000) times (n_null + 2)", deterministic=False,
               assumptions=[TOPOLOGY_ONLY,
                            "Comparable across sizes: normalised-Laplacian eigenvalues lie in [0, 2] for any n",
                            "Null: the 'before' graph after random degree-preserving swaps, as many as the observed "
                            "edge edits (size- and degree-aware)"],
               references=["Wilson & Zhu 2008", "Maslov & Sneppen 2002"])
    def spectral_drift(self, p: DriftInputs, ctx) -> Out:
        """Is the spectral change between two snapshots larger than random degree-preserving changes of the same size?"""
        B, A = build_graph(p.before, max_nodes=3000, name="before"), build_graph(p.after, max_nodes=3000, name="after")
        _undirected_only(B, "spectral_drift")
        _undirected_only(A, "spectral_drift")
        if B.number_of_edges() < 2 or A.number_of_edges() < 2:
            raise InputValidationError("spectral_drift needs at least two edges in each snapshot")
        rng = ctx.rng()
        sb, sa = _norm_lap_spectrum(B), _norm_lap_spectrum(A)
        obs = _w1_sorted(sb, sa)
        edits = sum(1 for e in A.edges() if not B.has_edge(*e)) + sum(1 for e in B.edges() if not A.has_edge(*e))
        swaps = p.null_swaps or max(1, edits // 2)
        null = []
        for i in range(p.n_null):
            ctx.check_cancelled()
            ctx.progress(i / p.n_null, "null draws")
            null.append(_w1_sorted(sb, _norm_lap_spectrum(_degree_preserving(B, swaps, rng))))
        null = np.asarray(null)
        sd = float(null.std(ddof=1)) if null.size > 1 else 0.0
        z = (obs - float(null.mean())) / sd if sd > 0 else None
        pval = float((1 + np.sum(null >= obs)) / (1 + null.size))
        from scipy.stats import ks_2samp

        db = [d for _, d in B.degree()]
        da = [d for _, d in A.degree()]
        out = Out({"drift": obs, "null_mean": float(null.mean()), "null_sd": sd, "z": z, "p_value": pval,
                   "n_null": int(null.size), "null_swaps": int(swaps), "edge_edits": int(edits),
                   "sizes": {"before": B.number_of_nodes(), "after": A.number_of_nodes()},
                   "common_nodes": len(set(B) & set(A)),
                   "degree_distribution_change": {"ks": float(ks_2samp(db, da).statistic),
                                                  "note": "the null preserves the before degrees; a degree change is "
                                                          "reported here, not absorbed into the null"},
                   "statistic": "W1 distance between normalised-Laplacian eigenvalue distributions"})
        if sd == 0:
            out.warnings.append("Null distances have zero spread (too few swappable edges): z is undefined.")
        return out

    @algorithm("graph_filter", inputs=FilterInputs, capabilities=["graph_signal_filtering", "heat_kernel", "smoothing"],
               backend="scipy.sparse.linalg.expm_multiply (heat) | sparse CG solve (Tikhonov); no dense matrices",
               complexity="O(nnz * Krylov steps); n <= 50000",
               references=["Shuman et al. 2013", "Kondor & Lafferty 2002"])
    def graph_filter(self, p: FilterInputs, ctx) -> Out:
        """Filter a node signal on the graph Laplacian: heat kernel exp(-tL) y, Tikhonov (I + alpha L)^-1 y, or the
        complementary high-pass y - exp(-tL) y."""
        G = build_graph(p.graph)
        U = G.to_undirected() if G.is_directed() else G
        nodes = list(U.nodes())
        lookup = {str(k): v for k, v in p.signal.items()}
        missing = [v for v in nodes if str(v) not in lookup]
        if missing and p.missing == "refuse":
            raise InputValidationError(f"signal missing for {len(missing)} nodes (e.g. {missing[:3]}); "
                                       "set missing='zero' to fill with 0")
        y = np.array([float(lookup.get(str(v), 0.0)) for v in nodes])
        if not np.all(np.isfinite(y)):
            raise InputValidationError("signal values must be finite")
        L = sparse.csr_matrix(nx.laplacian_matrix(U, nodelist=nodes, weight="weight"), dtype=float)
        out = Out({})
        if p.kind in ("heat", "high_pass"):
            x = sla.expm_multiply(-p.t * L, y)
            if p.kind == "high_pass":
                x = y - x
            resid = None
        else:
            M = sparse.identity(len(nodes), format="csr") + p.alpha * L
            x, info = sla.cg(M, y, rtol=1e-12, maxiter=10 * len(nodes))
            resid = float(np.linalg.norm(M @ x - y))
            out.check("tikhonov_solved", info == 0 and resid <= 1e-8 * max(1.0, float(np.linalg.norm(y))), resid)
        out.outputs.update({"filtered": {str(v): float(x[i]) for i, v in enumerate(nodes)} if len(nodes) <= 10_000 else x,
                            "kind": p.kind, "residual": resid,
                            "energy_before": float(y @ (L @ y)), "energy_after": float(x @ (L @ x)),
                            "mean_before": float(y.mean()), "mean_after": float(x.mean())})
        if p.kind != "high_pass":
            out.check("smoothing_reduces_dirichlet_energy", float(x @ (L @ x)) <= float(y @ (L @ y)) + 1e-9)
        return out

    @algorithm("eigenspace_change", inputs=EigenspaceInputs, capabilities=["eigenspace_change", "principal_angles"],
               backend="principal angles between leading eigenspaces (dense n <= 1500, else ARPACK)",
               complexity="dense O(n^3) / partial O(nnz k iterations)",
               assumptions=["Both snapshots must have the same node set; nodes are aligned by identifier"],
               references=["Davis & Kahan 1970", "Björck & Golub 1973"])
    def eigenspace_change(self, p: EigenspaceInputs, ctx) -> Out:
        """Principal angles between the k-dimensional eigenspaces of two snapshots on the same node set."""
        from scipy.linalg import subspace_angles

        from ucip.engines._shared import spectral as S

        B, A = build_graph(p.before, name="before"), build_graph(p.after, name="after")
        if set(B.nodes()) != set(A.nodes()):
            raise InputValidationError("eigenspace_change needs identical node sets (add missing nodes as isolates "
                                       f"explicitly): {len(set(B) ^ set(A))} nodes differ")
        nodes = sorted(B.nodes(), key=str)
        n = len(nodes)
        if p.k + 1 >= n:
            raise InputValidationError("k must be smaller than n - 1")
        side = "largest" if p.operator == "adjacency" else "smallest"

        def operator(G):
            M = _adj(G, nodes)
            if p.operator == "adjacency":
                return M
            deg = np.asarray(M.sum(1)).ravel()
            if p.operator == "laplacian":
                return (sparse.diags(deg) - M).tocsr()
            dinv = np.where(deg > 0, 1 / np.sqrt(np.where(deg > 0, deg, 1)), 0.0)
            return (sparse.diags((deg > 0).astype(float)) - sparse.diags(dinv) @ M @ sparse.diags(dinv)).tocsr()

        def basis(M):
            if n <= 1500:
                w, V = np.linalg.eigh(M.toarray())
            else:
                req = S.SpectralRequest(k=p.k + 1)
                w, V = (sla.eigsh(M, k=p.k + 1, which="LA", v0=np.ones(n), maxiter=req.maxiter) if side == "largest"
                        else sla.eigsh(M, k=p.k + 1, sigma=-1e-6, which="LM", v0=np.ones(n), maxiter=req.maxiter))
            o = np.argsort(w)[::-1] if side == "largest" else np.argsort(w)
            o = o[: p.k + 1]
            return w[o], V[:, o]

        MB, MA = operator(B), operator(A)
        vb, Vb = basis(MB)
        va, Va = basis(MA)
        gap_b = float(abs(vb[p.k] - vb[p.k - 1])) if len(vb) > p.k else None
        ang = subspace_angles(Vb[:, : p.k], Va[:, : p.k])
        dL = (MA - MB).tocsr()
        dL.eliminate_zeros()
        if dL.nnz == 0:
            pert = 0.0
        elif n <= 1500:
            pert = float(np.linalg.norm(dL.toarray(), 2))
        else:
            pert = float(abs(sla.eigsh(dL, k=1, which="LM", v0=np.ones(n))[0][0]))  # symmetric: spectral norm
        bound = pert / gap_b if gap_b else None
        out = Out({"principal_angles_rad": np.sort(ang).tolist(), "max_angle_rad": float(np.max(ang)),
                   "sin_max_angle": float(np.sin(np.max(ang))), "operator": p.operator, "k": p.k,
                   "eigengap_before": gap_b, "perturbation_norm": pert,
                   "davis_kahan_sin_bound": None if bound is None else min(1.0, bound),
                   "eigenvalues_before": vb[: p.k].tolist(), "eigenvalues_after": va[: p.k].tolist()})
        if gap_b is not None and gap_b < 1e-8 * max(1.0, abs(vb[p.k - 1])):
            out.warnings.append("No eigengap after the k-th eigenvalue: the k-dimensional eigenspace is not well "
                                "defined, so angles may reflect an arbitrary choice of basis.")
        return out

    @algorithm("eigenvector_localization", inputs=LocalizationInputs,
               capabilities=["eigenvector_localization", "inverse_participation_ratio"],
               backend="inverse participation ratio of unit eigenvectors (dense n <= 1500, else ARPACK)",
               complexity="dense O(n^3) / partial O(nnz k iterations)",
               references=["Goltsev et al. 2012", "Pastor-Satorras & Castellano 2016"])
    def eigenvector_localization(self, p: LocalizationInputs, ctx) -> Out:
        """Localization of leading eigenvectors: IPR = sum v_i^4 (1/n delocalised, 1 on a single node)."""
        G = build_graph(p.graph)
        U = G.to_undirected() if G.is_directed() else G
        nodes = list(U.nodes())
        n = len(nodes)
        k = min(p.k, n - 2) if n > 2 else 1
        M = _adj(U, nodes) if p.operator == "adjacency" else sparse.csr_matrix(
            nx.laplacian_matrix(U, nodelist=nodes, weight="weight"), dtype=float)
        if n <= 1500:
            w, V = np.linalg.eigh(M.toarray())
        else:
            w, V = sla.eigsh(M, k=k, which="LA" if p.operator == "adjacency" else "SM")
        o = np.argsort(w)[::-1][:k] if p.operator == "adjacency" else np.argsort(w)[:k]
        rows = []
        for j in o:
            v = V[:, j] / np.linalg.norm(V[:, j])
            ipr = float(np.sum(v ** 4))
            top = np.argsort(-np.abs(v))[:5]
            rows.append({"eigenvalue": float(w[j]), "ipr": ipr, "participation_ratio": 1.0 / ipr,
                         "ipr_times_n": ipr * n, "top_nodes": [str(nodes[i]) for i in top]})
        return Out({"eigenvectors": rows, "n": n, "operator": p.operator,
                    "reference": {"delocalised": 1.0 / n, "single_node": 1.0},
                    "note": "IPR * n near 1 means delocalised; growing with n means localised. Repeated eigenvalues "
                            "make individual vectors basis-dependent."})

    # ------------------------------------------------------------------ geometry
    @algorithm("curvature", inputs=CurvatureInputs, capabilities=["graph_curvature", "forman_ricci", "ollivier_ricci"],
               backend="Forman: closed form; Ollivier: exact optimal transport (scipy linprog) on neighbourhoods",
               complexity="Forman O(m * d); Ollivier O(m * LP(d^2)), n <= 2000 and degree <= max_degree_ollivier",
               assumptions=[TOPOLOGY_ONLY, "Unweighted hop distances for Ollivier transport costs"],
               references=["Forman 2003", "Ollivier 2009", "Sreejith et al. 2016"])
    def curvature(self, p: CurvatureInputs, ctx) -> Out:
        """Edge curvature: Forman-Ricci (augmented with triangles) or Ollivier-Ricci with idleness alpha."""
        from scipy.optimize import linprog

        G = build_graph(p.graph, max_nodes=2000 if p.method == "ollivier" else 50_000)
        _undirected_only(G, "curvature")
        G = nx.Graph(G)
        G.remove_edges_from(nx.selfloop_edges(G))
        out = Out({})
        curv: dict[tuple, float] = {}
        if p.method == "forman":
            for u, v in G.edges():
                t = len(set(G[u]) & set(G[v]))
                curv[(u, v)] = 4 - G.degree(u) - G.degree(v) + 3 * t
            out.outputs["definition"] = "augmented Forman-Ricci F(u,v) = 4 - d_u - d_v + 3 * triangles(u,v)"
        else:
            if max(dict(G.degree()).values(), default=0) > p.max_degree_ollivier:
                raise InputValidationError(f"maximum degree exceeds max_degree_ollivier={p.max_degree_ollivier}")
            for u, v in G.edges():
                ctx.check_cancelled()
                Nu, Nv = list(G[u]), list(G[v])
                su = [u] + Nu
                sv = [v] + Nv
                mu = np.array([p.alpha] + [(1 - p.alpha) / len(Nu)] * len(Nu))
                mv = np.array([p.alpha] + [(1 - p.alpha) / len(Nv)] * len(Nv))
                lengths = {}
                for a in su:
                    lengths[a] = nx.single_source_shortest_path_length(G, a, cutoff=3)
                D = np.array([[lengths[a].get(b, 3) for b in sv] for a in su], float)
                m1, m2 = len(su), len(sv)
                A_eq = []
                for i in range(m1):
                    row = np.zeros(m1 * m2)
                    row[i * m2:(i + 1) * m2] = 1
                    A_eq.append(row)
                for j in range(m2):
                    row = np.zeros(m1 * m2)
                    row[j::m2] = 1
                    A_eq.append(row)
                res = linprog(D.ravel(), A_eq=np.array(A_eq), b_eq=np.concatenate([mu, mv]), bounds=(0, None),
                              method="highs")
                if not res.success:
                    raise InputValidationError(f"transport problem failed on edge ({u}, {v}): {res.message}")
                curv[(u, v)] = 1.0 - float(res.fun)
            out.outputs["definition"] = f"Ollivier-Ricci kappa(u,v) = 1 - W1(m_u, m_v), idleness alpha = {p.alpha}"
        vals = np.array(list(curv.values()), float) if curv else np.array([])
        out.outputs.update({"edge_curvature": [[str(u), str(v), float(c)] for (u, v), c in curv.items()][:20_000],
                            "mean": float(vals.mean()) if vals.size else None,
                            "min": float(vals.min()) if vals.size else None,
                            "max": float(vals.max()) if vals.size else None, "method": p.method,
                            "n_edges": int(vals.size)})
        return out

    @algorithm("manifold_diagnostics", inputs=ManifoldInputs,
               capabilities=["manifold_diagnostics", "growth_dimension", "gromov_hyperbolicity"],
               backend="BFS ball growth (log-log slope) and sampled four-point Gromov delta",
               complexity="O(n_sources * (n + m)) BFS; O(n_quadruples) four-point checks on stored distances",
               deterministic=False, references=["Gromov 1987", "Shang 2011 (graph dimension)"])
    def manifold_diagnostics(self, p: ManifoldInputs, ctx) -> Out:
        """Is the graph metric low-dimensional (ball growth) or tree-like (Gromov delta)? On the largest component."""
        G = build_graph(p.graph)
        U = G.to_undirected() if G.is_directed() else G
        out = Out({})
        comps = sorted(nx.connected_components(U), key=len, reverse=True)
        H = U.subgraph(comps[0]).copy()
        if len(comps) > 1:
            out.warnings.append(f"Disconnected: diagnostics on the largest component ({H.number_of_nodes()} of "
                                f"{U.number_of_nodes()} nodes).")
        n = H.number_of_nodes()
        if n < 10:
            raise InputValidationError("manifold_diagnostics needs a component of at least 10 nodes")
        rng = ctx.rng()
        nodes = list(H.nodes())
        src = [nodes[i] for i in rng.choice(n, size=min(p.n_sources, n), replace=False)]
        dist = {s: nx.single_source_shortest_path_length(H, s) for s in src}
        rmax = max(max(d.values()) for d in dist.values())
        counts = np.zeros(rmax + 1)
        for d in dist.values():
            c = np.bincount(np.fromiter(d.values(), int), minlength=rmax + 1)
            counts += np.cumsum(c)
        counts /= len(src)
        r = np.arange(1, rmax + 1)
        ball = counts[1:]
        lo, hi = max(1, int(0.1 * rmax)), max(2, int(0.5 * rmax))
        sel = (r >= lo) & (r <= hi) & (ball < 0.5 * n)
        dim = float(np.polyfit(np.log(r[sel]), np.log(ball[sel]), 1)[0]) if sel.sum() >= 2 else None
        deltas = []
        S = list(dist)
        for _ in range(p.n_quadruples):
            x, y, z, w = (S[i] for i in rng.choice(len(S), size=4, replace=len(S) < 4))
            s = sorted([dist[x][y] + dist[z][w], dist[x][z] + dist[y][w], dist[x][w] + dist[y][z]])
            deltas.append((s[2] - s[1]) / 2)
        diam_est = int(rmax)
        delta = float(max(deltas)) if deltas else None
        out.outputs.update({"growth_dimension": dim, "fit_radius_range": [lo, hi], "ball_sizes": ball.tolist()[:200],
                            "gromov_delta_sampled": delta, "delta_over_diameter": delta / diam_est if diam_est else None,
                            "eccentricity_max_sampled": diam_est, "n_sources": len(src), "component_nodes": n,
                            "note": "delta is a lower bound on the true Gromov delta (sampled quadruples); 0 for trees"})
        if dim is None:
            out.warnings.append("Too few radii for a growth fit (small diameter): dimension undefined.")
        return out

    @algorithm("equivariant_features", inputs=EquivariantInputs,
               capabilities=["permutation_equivariant_features", "message_passing_features", "graph_invariant_readout"],
               backend="deterministic sum-aggregation message passing (no learned weights)",
               complexity="O(layers * nnz * features)",
               assumptions=["Features are a fixed function of the graph and attributes; equivariance is checked on "
                            "each call under a random relabelling"])
    def equivariant_features(self, p: EquivariantInputs, ctx) -> Out:
        """Node features that permute with the nodes, and graph-level readouts invariant to relabelling."""
        G = build_graph(p.graph)
        U = G.to_undirected() if G.is_directed() else G
        nodes = list(U.nodes())
        n = len(nodes)
        X0 = [np.ones(n), np.array([U.degree(v) for v in nodes], float)]
        for a in p.attributes:
            vals = [U.nodes[v].get(a) for v in nodes]
            if any(not isinstance(x, int | float) or isinstance(x, bool) for x in vals):
                raise InputValidationError(f"attribute '{a}' must be numeric on every node")
            X0.append(np.array(vals, float))
        X0 = np.column_stack(X0)
        A = _adj(U, nodes, weight=None)
        A.data[:] = 1.0

        def feats(Am, X):
            out_f = [X]
            H = X
            for _ in range(p.layers):
                H = np.column_stack([H, Am @ H])
                H = H / np.maximum(1.0, np.abs(H).max(0))
                out_f.append(H)
            return np.column_stack(out_f)

        F = feats(A, X0)
        perm = ctx.rng().permutation(n)
        Fp = feats(A[perm][:, perm], X0[perm])
        err = float(np.max(np.abs(Fp - F[perm]))) if n else 0.0
        out = Out({"features": F if n > 2000 else {str(v): F[i].tolist() for i, v in enumerate(nodes)},
                   "n_features": int(F.shape[1]), "readout_sum": F.sum(0).tolist(), "readout_mean": F.mean(0).tolist(),
                   "equivariance_max_error": err})
        out.check("permutation_equivariant", err <= 1e-9 * max(1.0, float(np.abs(F).max(initial=0.0))), err)
        return out

    # ------------------------------------------------------------------ model selection
    @algorithm("link_prediction_comparison", inputs=LinkCompareInputs,
               capabilities=["held_out_comparison", "link_prediction", "paired_bootstrap"],
               backend="one seeded held-out edge split shared by all methods; paired bootstrap of AUC differences",
               complexity="O(methods * (held-out + sampled non-edges) * d)", deterministic=False,
               references=["Liben-Nowell & Kleinberg 2007", "Lü & Zhou 2011"])
    def link_prediction_comparison(self, p: LinkCompareInputs, ctx) -> Out:
        """Compare link predictors on one held-out split with paired bootstrap intervals for AUC differences."""
        G = build_graph(p.graph)
        _undirected_only(G, "link_prediction_comparison")
        G = nx.Graph(G)
        rng = ctx.rng()
        edges = list(G.edges())
        n_test = max(1, int(round(p.test_fraction * len(edges))))
        if len(edges) - n_test < 2:
            raise InputValidationError("too few edges left for training after holding out the test edges")
        idx = rng.permutation(len(edges))
        test = [edges[i] for i in idx[:n_test]]
        train = G.copy()
        train.remove_edges_from(test)
        nodes = list(G.nodes())
        neg = set()
        tries = 0
        while len(neg) < n_test and tries < 50 * n_test:
            tries += 1
            u, v = (nodes[i] for i in rng.choice(len(nodes), 2, replace=False))
            if not G.has_edge(u, v):
                neg.add((u, v) if str(u) <= str(v) else (v, u))
        neg = list(neg)
        if len(neg) < n_test // 2:
            raise InputValidationError("graph is too dense to sample enough non-edges")
        funcs = {"jaccard": nx.jaccard_coefficient, "adamic_adar": nx.adamic_adar_index,
                 "resource_allocation": nx.resource_allocation_index,
                 "preferential_attachment": nx.preferential_attachment}
        scores = {}
        for m in p.methods:
            if m == "common_neighbors":
                pos = np.array([len(list(nx.common_neighbors(train, u, v))) for u, v in test], float)
                ng = np.array([len(list(nx.common_neighbors(train, u, v))) for u, v in neg], float)
            else:
                pos = np.array([s for _, _, s in funcs[m](train, test)], float)
                ng = np.array([s for _, _, s in funcs[m](train, neg)], float)
            scores[m] = (pos, ng)

        def auc(pos, ng):
            from scipy.stats import rankdata

            r = rankdata(np.concatenate([pos, ng]))
            return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(ng)))

        res = {m: auc(*s) for m, s in scores.items()}
        boots = {m: [] for m in scores}
        for _ in range(p.n_bootstrap):
            ip = rng.integers(0, n_test, n_test)
            ineg = rng.integers(0, len(neg), len(neg))
            for m, (pos, ng) in scores.items():
                boots[m].append(auc(pos[ip], ng[ineg]))
        ranking = sorted(res, key=lambda m: -res[m])
        diffs = {}
        for i, a in enumerate(ranking):
            for m in ranking[i + 1:]:
                d = np.array(boots[a]) - np.array(boots[m])
                lo, hi = float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))
                diffs[f"{a} - {m}"] = {"auc_difference": res[a] - res[m], "ci95": [lo, hi],
                                       "excludes_zero": bool(lo > 0 or hi < 0)}
        return Out({"auc": res, "ranking": ranking, "paired_differences": diffs,
                    "auc_ci95": {m: [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))] for m, b in boots.items()},
                    "n_test_edges": n_test, "n_negative_pairs": len(neg),
                    "split": "one seeded split shared by every method; negatives sampled uniformly from non-edges"})
