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
