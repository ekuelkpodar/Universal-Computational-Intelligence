"""Acceptance tests for graph.spectral_analysis against dense fixtures built in the test: residual norms recomputed
from the returned eigenvectors, eigenvalue multiplicities against closed forms (hypercube, Petersen, complete
bipartite), and invariance under node relabelling and edge reordering of a weighted graph."""

from math import comb

import networkx as nx
import numpy as np
import pytest


def _weighted_fixture(n=40, p=0.15, seed=3):
    G = nx.gnp_random_graph(n, p, seed=seed)
    rng = np.random.default_rng(seed)
    for u, v in G.edges():
        G[u][v]["weight"] = float(rng.uniform(0.5, 2.0))
    return G


def _payload(G, nodes=None, edges=None):
    edges = edges if edges is not None else list(G.edges(data="weight", default=1.0))
    return {"nodes": list(nodes if nodes is not None else G.nodes()), "edges": [[u, v, float(w)] for u, v, w in edges]}


def _dense_operators(G, nodes):
    W = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
    d = W.sum(axis=1)
    L = np.diag(d) - W
    dm = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0.0)
    Ln = np.eye(len(nodes)) - dm[:, None] * W * dm[None, :]
    return W, L, Ln


def _full(values):
    return np.asarray(values if isinstance(values, list) else values["smallest"] + values["largest"])


@pytest.mark.acceptance(engine="graph", kind="reference",
                        reference="numpy.linalg.eigh of dense W, L = D - W and I - D^-1/2 W D^-1/2 built in the test; "
                                  "residuals ||L v - lambda v|| recomputed from the returned eigenvectors")
@pytest.mark.parametrize("mode", ["dense", "partial"])
def test_weighted_spectra_and_residuals_match_dense_fixture(run, mode):
    G = _weighted_fixture()
    k = 5
    r = run("graph", "spectral_analysis", graph=_payload(G), mode=mode, n_eigenvalues=k, return_eigenvectors=True,
            tol=1e-12)
    o = r.outputs
    nodes = o["nodes"]
    W, L, Ln = _dense_operators(G, nodes)
    ref = {"adjacency_eigenvalues": np.linalg.eigvalsh(W), "laplacian_eigenvalues": np.linalg.eigvalsh(L),
           "normalized_laplacian_eigenvalues": np.linalg.eigvalsh(Ln)}
    for key, ev in ref.items():
        got = o[key]
        if isinstance(got, list):  # dense: the whole spectrum (n <= 2k is not the case here, so ends are given)
            np.testing.assert_allclose(got, ev, atol=1e-10, err_msg=key)
        else:
            np.testing.assert_allclose(got["smallest"], ev[:k], atol=1e-8, err_msg=key)
            np.testing.assert_allclose(got["largest"], ev[-k:], atol=1e-8, err_msg=key)
    lam = np.sort(np.linalg.eigvalsh(L))[:k]
    V = np.asarray(o["laplacian_eigenvectors_smallest"])
    scale = np.linalg.norm(L, 2)
    resid = np.linalg.norm(L @ V - V * lam[None, :], axis=0)
    assert resid.max() <= 1e-8 * scale, resid
    np.testing.assert_allclose(V.T @ V, np.eye(k), atol=1e-8)  # orthonormal eigenbasis
    assert o["max_residual"] <= 1e-8 * scale
    assert o["algebraic_connectivity"] == pytest.approx(lam[1], abs=1e-9)
    assert {c["name"]: c["passed"] for c in r.validation.checks}["eigenpair_residuals_small"]


@pytest.mark.acceptance(engine="graph", kind="reference",
                        reference="closed-form Laplacian spectra: hypercube Q_d has 2j with multiplicity C(d, j); "
                                  "Petersen 0, 2^5, 5^4; K_{3,4} 0, 4^2, 3^3, 7")
def test_eigenvalue_multiplicities_match_closed_forms(run):
    d = 4
    q4 = nx.convert_node_labels_to_integers(nx.hypercube_graph(d))
    o = run("graph", "spectral_analysis", graph=_payload(q4), mode="dense", n_eigenvalues=16).outputs
    lap = o["eigen_details"]["laplacian"]
    assert lap["clusters_smallest"] == [comb(d, j) for j in range(d + 1)]
    np.testing.assert_allclose(o["laplacian_eigenvalues"], np.repeat(2.0 * np.arange(d + 1),
                               [comb(d, j) for j in range(d + 1)]), atol=1e-10)
    pet = run("graph", "spectral_analysis", graph=_payload(nx.petersen_graph()), mode="dense", n_eigenvalues=10).outputs
    assert pet["eigen_details"]["laplacian"]["clusters_smallest"] == [1, 5, 4]
    np.testing.assert_allclose(pet["adjacency_eigenvalues"], [-2] * 4 + [1] * 5 + [3], atol=1e-10)
    kb = run("graph", "spectral_analysis", graph=_payload(nx.complete_bipartite_graph(3, 4)), mode="dense",
             n_eigenvalues=7).outputs
    # K_{m,n}: Laplacian 0, m (n-1 times), n (m-1 times), m+n
    np.testing.assert_allclose(kb["laplacian_eigenvalues"], [0, 3, 3, 3, 4, 4, 7], atol=1e-10)
    assert kb["eigen_details"]["laplacian"]["clusters_smallest"] == [1, 3, 2, 1]
    # partial (Lanczos) on Q_7: the 10 smallest are 0, 2 (x7), 4 (x2) - repeated values must not be dropped
    d = 7
    q7 = nx.convert_node_labels_to_integers(nx.hypercube_graph(d))
    p = run("graph", "spectral_analysis", graph=_payload(q7), mode="partial", n_eigenvalues=10, tol=1e-12,
            operators=["laplacian"]).outputs
    np.testing.assert_allclose(p["laplacian_eigenvalues"]["smallest"], [0] + [2] * 7 + [4] * 2, atol=1e-8)
    assert p["eigen_details"]["laplacian"]["clusters_smallest"] == [1, 7, 2]
    assert p["fiedler"]["multiplicity_at_least"] >= 7 and p["fiedler"]["unique"] is False


@pytest.mark.acceptance(engine="graph", kind="metamorphic",
                        reference="permuting node labels (to strings), node order and edge order of a weighted graph "
                                  "leaves spectra unchanged and maps a unique Fiedler vector onto itself")
@pytest.mark.parametrize("mode", ["dense", "partial"])
def test_relabeling_and_reordering_invariance_weighted(run, mode):
    G = _weighted_fixture()
    rng = np.random.default_rng(5)
    perm = rng.permutation(G.number_of_nodes())
    label = {v: f"n{int(perm[v])}" for v in G.nodes()}
    edges = [(label[u], label[v], w) for u, v, w in G.edges(data="weight")]
    edges = [edges[i] for i in rng.permutation(len(edges))]
    edges = [(v, u, w) if rng.random() < 0.5 else (u, v, w) for u, v, w in edges]  # flip endpoint order too
    nodes_h = [label[v] for v in G.nodes()]
    nodes_h = [nodes_h[i] for i in rng.permutation(len(nodes_h))]
    a = run("graph", "spectral_analysis", graph=_payload(G), mode=mode, n_eigenvalues=5).outputs
    b = run("graph", "spectral_analysis", graph=_payload(None, nodes=nodes_h, edges=edges), mode=mode,
            n_eigenvalues=5).outputs
    for key in ("adjacency_eigenvalues", "laplacian_eigenvalues", "normalized_laplacian_eigenvalues"):
        np.testing.assert_allclose(_full(a[key]), _full(b[key]), atol=1e-9, err_msg=key)
    assert a["algebraic_connectivity"] == pytest.approx(b["algebraic_connectivity"], abs=1e-10)
    assert a["spectral_radius"] == pytest.approx(b["spectral_radius"], rel=1e-12)
    assert a["fiedler"]["unique"] and b["fiedler"]["unique"]
    fa = np.array([a["fiedler_vector"][str(v)] for v in G.nodes()])
    fb = np.array([b["fiedler_vector"][label[v]] for v in G.nodes()])
    # unique lambda_2 -> eigenvector unique up to sign; the engine fixes the sign by its largest-magnitude entry
    np.testing.assert_allclose(fa, fb, atol=1e-7)


@pytest.mark.acceptance(engine="graph", kind="edge",
                        reference="repeated lambda_2 (hypercube) must be flagged as a non-unique Fiedler vector; a "
                                  "zero-weight edge does not connect; an empty graph is refused")
def test_degenerate_spectral_inputs(run):
    q4 = nx.convert_node_labels_to_integers(nx.hypercube_graph(4))
    r = run("graph", "spectral_analysis", graph=_payload(q4), mode="dense")
    assert r.outputs["fiedler"]["unique"] is False and r.outputs["fiedler"]["multiplicity_at_least"] == 4
    assert any("not unique" in w for w in r.warnings)
    z = run("graph", "spectral_analysis", graph={"edges": [[0, 1, 1.0], [1, 2, 0.0], [2, 3, 1.0]]}, mode="dense")
    assert z.outputs["n_components"] == 2 == z.outputs["n_components_from_spectrum"]
    np.testing.assert_allclose(z.outputs["laplacian_eigenvalues"], [0, 0, 2, 2], atol=1e-12)
    assert z.outputs["algebraic_connectivity"] == pytest.approx(0.0, abs=1e-12)
    assert "disconnected" in z.outputs["fiedler"]["meaning"]
    single = run("graph", "spectral_analysis", graph={"nodes": ["only"], "edges": []}, mode="dense").outputs
    assert single["laplacian_eigenvalues"] == [0.0] and single["n_isolated"] == 1
    empty = run("graph", "spectral_analysis", expect_success=False, graph={"edges": []})
    assert empty.status.value == "failed" and "no nodes" in empty.errors[0]


@pytest.mark.acceptance(engine="graph", kind="reference",
                        reference="BFS depths on a path and a binary tree equal the hop distance; BFS and DFS orders "
                                  "visit every reachable node once with n_reached - 1 tree edges; depth_limit truncates")
def test_traversal_orders_and_depths(run):
    path = [[i, i + 1] for i in range(6)]
    o = run("graph", "traversal", graph={"edges": path}, source=0).outputs
    assert o["order"] == list(range(7)) and {int(k): v for k, v in o["depth"].items()} == {i: i for i in range(7)}
    tree = [[i, c] for i in range(7) for c in (2 * i + 1, 2 * i + 2)]  # complete binary tree, 15 nodes
    b = run("graph", "traversal", graph={"edges": tree}, source=0).outputs
    depth = {int(k): v for k, v in b["depth"].items()}
    assert all(depth[v] == int(np.floor(np.log2(v + 1))) for v in range(15))
    assert [depth[v] for v in b["order"]] == sorted(depth[v] for v in b["order"])  # BFS is level order
    d = run("graph", "traversal", graph={"edges": tree}, source=0, method="dfs").outputs
    assert sorted(d["order"]) == list(range(15)) and len(d["tree_edges"]) == 14
    parent = {c: u for u, c in d["tree_edges"]}
    for i, v in enumerate(d["order"][1:], start=1):  # preorder: each node's parent comes before it
        assert d["order"].index(parent[v]) < i
    lim = run("graph", "traversal", graph={"edges": tree}, source=0, depth_limit=2).outputs
    assert lim["n_reached"] == 7 and max(lim["depth"].values()) == 2
    miss = run("graph", "traversal", expect_success=False, graph={"edges": path}, source=99)
    assert miss.status.value == "failed"


@pytest.mark.acceptance(engine="graph", kind="reference",
                        reference="clustering by definition: C_v = 2 T_v / (k_v (k_v - 1)); transitivity = 3 triangles "
                                  "/ connected triples; K5 gives 1, a tree gives 0, the kite graph counted by hand")
def test_clustering_coefficients_by_definition(run):
    k5 = [[i, j] for i in range(5) for j in range(i + 1, 5)]
    o = run("graph", "clustering", graph={"edges": k5}).outputs
    assert o["average_clustering"] == pytest.approx(1.0) and o["transitivity"] == pytest.approx(1.0)
    tree = [[0, 1], [0, 2], [1, 3], [1, 4]]
    assert run("graph", "clustering", graph={"edges": tree}).outputs["transitivity"] == 0.0
    # kite: triangle 0-1-2, triangle 1-2-3, pendant 3-4
    kite = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4]]
    o = run("graph", "clustering", graph={"edges": kite}).outputs
    adj = {v: set() for v in range(5)}
    for u, v in kite:
        adj[u].add(v)
        adj[v].add(u)

    def local(v):
        k = len(adj[v])
        t = sum(1 for a in adj[v] for b in adj[v] if a < b and b in adj[a])
        return 0.0 if k < 2 else 2 * t / (k * (k - 1))

    assert {int(k): v for k, v in o["local"].items()} == pytest.approx({v: local(v) for v in range(5)})
    triangles = sum(1 for a in range(5) for b in range(a + 1, 5) for c in range(b + 1, 5)
                    if b in adj[a] and c in adj[a] and c in adj[b])
    triples = sum(comb(len(adj[v]), 2) for v in range(5))
    assert o["transitivity"] == pytest.approx(3 * triangles / triples)
    assert o["average_clustering"] == pytest.approx(np.mean([local(v) for v in range(5)]))


@pytest.mark.acceptance(engine="graph", kind="reference",
                        reference="Petersen graph: n 10, m 15, 3-regular, density 1/3, girth 5 (no triangles), diameter "
                                  "2, mean distance 15/9; path P5: diameter 4, mean distance 2, assortativity = Pearson "
                                  "correlation of edge-end degrees; directed reciprocity; components and isolated nodes")
def test_graph_stats_reference_values(run):
    pet = [[i, (i + 1) % 5] for i in range(5)] + [[i, i + 5] for i in range(5)] + [[5 + i, 5 + (i + 2) % 5] for i in range(5)]
    o = run("graph", "graph_stats", graph={"edges": pet}).outputs
    assert (o["n_nodes"], o["n_edges"], o["density"]) == (10, 15, pytest.approx(1 / 3))
    assert o["degree"] == {"mean": 3.0, "std": 0.0, "min": 3, "max": 3, "median": 3.0}
    assert o["average_clustering"] == 0.0 and o["transitivity"] == 0.0 and o["connected"] is True
    assert o["diameter_largest_component"] == 2
    assert o["average_shortest_path_length_largest_component"] == pytest.approx(15 / 9)
    assert o["degree_assortativity"] is None  # regular graph: the correlation is undefined, never reported as a number

    p5 = [[i, i + 1] for i in range(4)]
    o = run("graph", "graph_stats", graph={"edges": p5}).outputs
    assert o["diameter_largest_component"] == 4 and o["average_shortest_path_length_largest_component"] == pytest.approx(2.0)
    deg = {0: 1, 1: 2, 2: 2, 3: 2, 4: 1}
    ends = np.array([(deg[u], deg[v]) for u, v in p5] + [(deg[v], deg[u]) for u, v in p5], float)
    assert o["degree_assortativity"] == pytest.approx(np.corrcoef(ends[:, 0], ends[:, 1])[0, 1])

    d = run("graph", "graph_stats", graph={"edges": [[0, 1], [1, 0], [1, 2]], "directed": True}).outputs
    assert d["reciprocity"] == pytest.approx(2 / 3) and d["strongly_connected_components"] == 2
    assert d["weakly_connected_components"] == 1 and d["connected"] is False

    split = run("graph", "graph_stats", graph={"nodes": [0, 1, 2, 3, 4, 9], "edges": [[0, 1], [1, 2], [3, 4]]}).outputs
    assert split["connected_components"] == 3 and split["isolated_nodes"] == 1 and split["largest_component_size"] == 3


@pytest.mark.acceptance(engine="graph", kind="reference",
                        reference="shortest paths by hand on a directed graph with a negative edge (Bellman-Ford): "
                                  "a->c->b->d = 2 - 1 + 3 = 4; a negative cycle and a negative undirected edge are refused")
def test_shortest_paths_with_negative_edges(run):
    g = {"edges": [["a", "b", 4], ["a", "c", 2], ["c", "b", -1], ["b", "d", 3], ["c", "d", 6]], "directed": True,
         "weighted": True}
    o = run("graph", "shortest_paths", graph=g, source="a").outputs
    assert o["method"] == "bellman_ford"
    assert o["distances"] == {"a": 0, "b": 1.0, "c": 2.0, "d": 4.0}
    assert o["paths"]["d"] == ["a", "c", "b", "d"]
    for bad, why in (({"edges": [["a", "b", 1], ["b", "c", -3], ["c", "a", 1]], "directed": True, "weighted": True},
                      "negative-weight cycle"),
                     ({"edges": [["a", "b", 1], ["b", "c", -3]], "directed": False, "weighted": True},
                      "undirected graph")):
        r = run("graph", "shortest_paths", expect_success=False, graph=bad, source="a")
        assert r.status.value == "failed" and why in r.errors[0]


@pytest.mark.acceptance(engine="graph", kind="reference",
                        reference="closed forms on the path P_n: normalised betweenness i (n-1-i) / C(n-1, 2), closeness "
                                  "(n-1) / sum of distances, degree k / (n-1); PageRank equals the stationary vector of "
                                  "the Google matrix d (P + dangling / n) + (1 - d) / n, solved densely in the test")
def test_centrality_closed_forms_and_pagerank_reference(run):
    n = 7
    o = run("graph", "centrality", graph={"edges": [[i, i + 1] for i in range(n - 1)]},
            measures=["betweenness", "closeness", "degree"]).outputs["centrality"]
    for i in range(n):
        dist = sum(abs(i - j) for j in range(n))
        assert o["betweenness"][str(i)] == pytest.approx(i * (n - 1 - i) / ((n - 1) * (n - 2) / 2))
        assert o["closeness"][str(i)] == pytest.approx((n - 1) / dist)
        assert o["degree"][str(i)] == pytest.approx((1 if i in (0, n - 1) else 2) / (n - 1))

    edges = [[0, 1], [0, 2], [1, 2], [2, 0], [3, 2], [4, 3], [4, 1], [1, 5]]  # node 5 is dangling
    m, d = 6, 0.85
    P = np.zeros((m, m))
    for u, v in edges:
        P[u, v] = 1.0
    out_deg = P.sum(1)
    P[out_deg > 0] /= out_deg[out_deg > 0, None]
    P[out_deg == 0] = 1.0 / m  # dangling mass spread uniformly
    G = d * P + (1 - d) / m
    w, V = np.linalg.eig(G.T)
    pi = np.real(V[:, np.argmin(np.abs(w - 1))])
    pi /= pi.sum()
    pr = run("graph", "centrality", graph={"edges": edges, "directed": True}, measures=["pagerank"],
             damping=d).outputs["centrality"]["pagerank"]
    assert [pr[str(i)] for i in range(m)] == pytest.approx(pi.tolist(), abs=1e-6)
