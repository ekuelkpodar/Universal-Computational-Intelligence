import numpy as np
import pytest

P5 = {"edges": [[0, 1], [1, 2], [2, 3], [3, 4]]}
WEIGHTED = {"edges": [["a", "b", 4], ["a", "c", 1], ["c", "b", 2], ["b", "d", 1], ["c", "d", 5], ["d", "e", 3]]}


def test_benchmark_centrality_path_graph(run):
    r = run("graph", "centrality", graph=P5, measures=["degree", "betweenness", "closeness", "pagerank"])
    c = r.outputs["centrality"]
    # hand-computed: betweenness(2) = 4 pairs / C(4,2)=6; betweenness(1) = 3/6
    assert c["betweenness"]["2"] == pytest.approx(4 / 6)
    assert c["betweenness"]["1"] == pytest.approx(3 / 6)
    assert c["betweenness"]["0"] == pytest.approx(0.0)
    assert c["closeness"]["2"] == pytest.approx(4 / 6)
    assert c["closeness"]["0"] == pytest.approx(4 / 10)
    assert c["degree"]["2"] == pytest.approx(0.5)
    assert sum(c["pagerank"].values()) == pytest.approx(1.0)
    assert r.validation.state.value == "passed"


def test_benchmark_weighted_shortest_paths(run):
    # a->c (1), c->b (2) => d(a,b)=3; d(a,d)=4; d(a,e)=7
    for method in ["dijkstra", "bellman_ford"]:
        r = run("graph", "shortest_paths", graph=WEIGHTED, source="a", method=method)
        d = r.outputs["distances"]
        assert d == {"a": 0, "b": 3, "c": 1, "d": 4, "e": 7}
        assert r.outputs["paths"]["e"] == ["a", "c", "b", "d", "e"]
    r = run("graph", "shortest_paths", graph=WEIGHTED, all_pairs=True)
    D = np.array(r.outputs["distance_matrix"], dtype=float)
    assert np.allclose(D, D.T) and D.max() == 7
    r = run("graph", "shortest_paths", graph=P5, source=0, target=4)
    assert r.outputs["length"] == 4


def test_igraph_cross_check(run):
    import networkx as nx

    G = nx.karate_club_graph()
    g = {"edges": [[u, v] for u, v in G.edges()]}
    r = run("graph", "centrality", graph=g, measures=["pagerank", "betweenness", "closeness", "eigenvector", "degree"],
            backend="igraph", cross_check=True)
    for m, d in r.outputs["cross_check_max_abs_diff"].items():
        assert d < 1e-4, m


def test_communities_and_reproducibility(run):
    import networkx as nx

    G = nx.karate_club_graph()
    g = {"edges": [[u, v] for u, v in G.edges()]}
    a = run("graph", "community_detection", graph=g, method="louvain", seed=3)
    b = run("graph", "community_detection", graph=g, method="louvain", seed=3)
    assert a.outputs["membership"] == b.outputs["membership"]
    assert a.outputs["modularity"] > 0.35
    lei = run("graph", "community_detection", graph=g, method="leiden", seed=1)
    assert lei.outputs["modularity"] > 0.37
    for m in ["label_propagation", "greedy_modularity"]:
        assert run("graph", "community_detection", graph=g, method=m).outputs["modularity"] > 0.3


def test_spectral_and_components(run):
    two = {"edges": [[0, 1], [1, 2], [2, 0], [3, 4]]}
    s = run("graph", "spectral_analysis", graph=two)
    assert s.outputs["n_components_from_spectrum"] == 2
    assert s.outputs["algebraic_connectivity"] == pytest.approx(0.0, abs=1e-9)
    c = run("graph", "components", graph=two)
    assert c.outputs["sizes"] == [3, 2]
    # complete graph K4: Laplacian eigenvalues 0,4,4,4
    k4 = {"edges": [[i, j] for i in range(4) for j in range(i + 1, 4)]}
    assert run("graph", "spectral_analysis", graph=k4).outputs["algebraic_connectivity"] == pytest.approx(4.0)


def test_link_prediction_motifs_generators(run):
    r = run("graph", "random_graph", model="stochastic_block", n=100, block_sizes=[50, 50],
            block_probs=[[0.3, 0.01], [0.01, 0.3]], seed=4)
    g = r.outputs["graph"]
    lp = run("graph", "link_prediction", graph=g, method="resource_allocation", seed=1)
    assert lp.outputs["evaluation"]["auc"] > 0.75
    tri = run("graph", "motifs", graph={"edges": [[0, 1], [1, 2], [2, 0], [2, 3]]})
    assert tri.outputs["total_triangles"] == 1
    d = run("graph", "motifs", graph={"edges": [[0, 1], [1, 2], [2, 0]], "directed": True})
    assert d.outputs["triad_census"]["030C"] == 1
    ba1 = run("graph", "random_graph", model="barabasi_albert", n=200, m=2, seed=9)
    ba2 = run("graph", "random_graph", model="barabasi_albert", n=200, m=2, seed=9)
    assert ba1.outputs["graph"]["edges"] == ba2.outputs["graph"]["edges"]
    assert ba1.outputs["n_edges"] == 396


def test_similarity_partition_bipartite_hypergraph_sparse(run):
    s = run("graph", "graph_similarity", graph_a=P5, graph_b={"edges": [[0, 1], [1, 2], [2, 3]]})
    assert s.outputs["edge_jaccard"] == pytest.approx(0.75)
    assert s.outputs["graph_edit_distance"] == 2  # delete node 4 + edge (3,4)
    barbell = {"edges": [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3], [2, 3]]}
    for m in ["kernighan_lin", "spectral"]:
        assert run("graph", "partitioning", graph=barbell, method=m).outputs["cut_size"] == 1
    b = run("graph", "bipartite_projection", graph={"edges": [["u1", "x"], ["u2", "x"], ["u2", "y"], ["u3", "y"]]},
            project_onto=["u1", "u2", "u3"])
    assert sorted((tuple(sorted(e[:2])), e[2]) for e in b.outputs["edges"]) == [(("u1", "u2"), 1.0), (("u2", "u3"), 1.0)]
    h = run("graph", "hypergraph_analysis", hypergraph={"hyperedges": [[1, 2, 3], [3, 4]]})
    assert h.outputs["node_degree"]["3"] == 2 and h.outputs["mean_edge_size"] == 2.5
    sp = run("graph", "sparse_adjacency", graph={"edges": [["a", "b", 2.5], ["b", "c", 1.0]], "directed": True})
    assert sp.outputs["metadata"]["directed"] and sp.outputs["metadata"]["weighted"]
    assert sp.outputs["nnz"] == 2 and 2.5 in sp.outputs["data"]
    assert sp.validation.state.value == "passed"
    e = run("graph", "graph_embedding", graph=barbell, method="node2vec_ppmi", dimensions=2, seed=1)
    assert len(e.outputs["embedding"]) == 6


def test_invalid_inputs(run):
    r = run("graph", "shortest_paths", expect_success=False, graph=WEIGHTED, source="zzz")
    assert r.status.value == "failed"
    r = run("graph", "random_graph", expect_success=False, model="erdos_renyi", n=-5)
    assert r.status.value == "failed"
