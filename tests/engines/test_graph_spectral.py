"""M4: dense, partial and automatic graph spectra checked against small dense fixtures and closed forms."""

import networkx as nx
import numpy as np
import pytest
from scipy import sparse
from ucip.evidence.compare import eigenspace_agreement


def _g(G, **kw):
    return {"edges": [[u, v, d["weight"]] if "weight" in d else [u, v] for u, v, d in G.edges(data=True)],
            "nodes": list(G.nodes()), **kw}


FIXTURES = {
    "path": nx.path_graph(120),
    "star": nx.star_graph(119),
    "blocks": nx.disjoint_union_all([nx.complete_graph(30), nx.cycle_graph(40), nx.path_graph(50)]),
    "modular": nx.stochastic_block_model([40, 40, 40], [[0.3, 0.01, 0.01], [0.01, 0.3, 0.01], [0.01, 0.01, 0.3]], seed=3),
    "heterogeneous": nx.barabasi_albert_graph(150, 2, seed=1),
}


@pytest.mark.parametrize("name", list(FIXTURES))
def test_partial_matches_dense(run, name):
    G = FIXTURES[name]
    d = run("graph", "spectral_analysis", graph=_g(G), mode="dense", n_eigenvalues=5).outputs
    p = run("graph", "spectral_analysis", graph=_g(G), mode="partial", n_eigenvalues=5, tol=1e-12).outputs
    assert d["mode"] == "dense" and p["mode"] == "partial"
    for op in ("adjacency_eigenvalues", "laplacian_eigenvalues", "normalized_laplacian_eigenvalues"):
        dv = d[op] if isinstance(d[op], dict) else {"smallest": d[op][:5], "largest": d[op][-5:]}
        for side in ("smallest", "largest"):
            np.testing.assert_allclose(p[op][side], dv[side], atol=1e-7, err_msg=f"{name} {op} {side}")
    assert p["n_components"] == d["n_components"] == nx.number_connected_components(G)
    assert p["algebraic_connectivity"] == pytest.approx(d["algebraic_connectivity"], abs=1e-7)
    assert p["spectral_radius"] == pytest.approx(d["spectral_radius"], rel=1e-8)
    assert p["max_residual"] < 1e-6
    assert d["graph_energy"] is not None and p["graph_energy"] is None and "full spectrum" in p["graph_energy_note"]


def test_closed_forms_and_repeated_eigenvalues(run):
    # star K_{1,m}: Laplacian 0, 1 (m-1 times), m+1
    m = 9
    o = run("graph", "spectral_analysis", graph=_g(nx.star_graph(m)), mode="dense", n_eigenvalues=10).outputs
    np.testing.assert_allclose(o["laplacian_eigenvalues"], [0] + [1] * (m - 1) + [m + 1], atol=1e-10)
    assert o["eigen_details"]["laplacian"]["clusters_smallest"] == [1, m - 1, 1]  # k = n: all ten values
    # path P_n: lambda_k = 2 - 2 cos(pi k / n)
    n = 30
    o = run("graph", "spectral_analysis", graph=_g(nx.path_graph(n)), mode="dense", n_eigenvalues=30).outputs
    np.testing.assert_allclose(o["laplacian_eigenvalues"], 2 - 2 * np.cos(np.pi * np.arange(n) / n), atol=1e-10)


def test_degenerate_fiedler_is_flagged(run):
    # cycle C_n: lambda_2 has multiplicity 2, so the Fiedler vector is not unique
    r = run("graph", "spectral_analysis", graph=_g(nx.cycle_graph(12)), mode="dense")
    f = r.outputs["fiedler"]
    assert f["multiplicity_at_least"] == 2 and not f["unique"]
    assert any("not unique" in w for w in r.warnings)
    connected = run("graph", "spectral_analysis", graph=_g(nx.path_graph(12)), mode="dense").outputs["fiedler"]
    assert connected["unique"] and "connected" in connected["meaning"]


def test_isolates_and_disconnected(run):
    G = nx.Graph([(0, 1), (1, 2)])
    G.add_nodes_from([7, 8])
    o = run("graph", "spectral_analysis", graph=_g(G), mode="dense").outputs
    assert o["n_components"] == 3 and o["n_isolated"] == 2 and o["n_components_from_spectrum"] == 3
    assert o["algebraic_connectivity"] == pytest.approx(0.0, abs=1e-12)
    assert "disconnected" in o["fiedler"]["meaning"]
    nl = o["normalized_laplacian_eigenvalues"]
    assert sum(abs(x) < 1e-12 for x in nl) == 3  # one zero per component (isolates by convention)


def test_relabeling_invariance_and_eigenspace(run):
    G = FIXTURES["modular"]
    perm = np.random.default_rng(0).permutation(G.number_of_nodes())
    H = nx.relabel_nodes(G, {i: int(perm[i]) for i in G.nodes()})
    H2 = nx.Graph()
    H2.add_nodes_from(sorted(H.nodes()))
    H2.add_edges_from(H.edges())
    a = run("graph", "spectral_analysis", graph=_g(G), mode="partial", n_eigenvalues=4, return_eigenvectors=True).outputs
    b = run("graph", "spectral_analysis", graph=_g(H2), mode="partial", n_eigenvalues=4, return_eigenvectors=True).outputs
    np.testing.assert_allclose(a["laplacian_eigenvalues"]["smallest"], b["laplacian_eigenvalues"]["smallest"], atol=1e-8)
    Va = np.asarray(a["laplacian_eigenvectors_smallest"])
    Vb = np.asarray(b["laplacian_eigenvectors_smallest"])
    order_b = {v: i for i, v in enumerate(b["nodes"])}
    Vb_aligned = Vb[[order_b[int(perm[v])] for v in a["nodes"]], :]
    agree = eigenspace_agreement(a["laplacian_eigenvalues"]["smallest"], Va, b["laplacian_eigenvalues"]["smallest"],
                                 Vb_aligned, tol=1e-6)
    assert agree["agree"], agree


def test_csr_input_matches_graph_input(run):
    G = FIXTURES["heterogeneous"]
    A = nx.to_scipy_sparse_array(G, nodelist=list(G.nodes()), format="csr", dtype=float)
    csr = {"shape": list(A.shape), "indptr": A.indptr.tolist(), "indices": A.indices.tolist(), "data": A.data.tolist()}
    a = run("graph", "spectral_analysis", csr=csr, mode="partial", n_eigenvalues=3).outputs
    b = run("graph", "spectral_analysis", graph=_g(G), mode="partial", n_eigenvalues=3).outputs
    np.testing.assert_allclose(a["laplacian_eigenvalues"]["smallest"], b["laplacian_eigenvalues"]["smallest"], atol=1e-9)


def test_auto_mode_choice(run):
    small = run("graph", "spectral_analysis", graph=_g(nx.path_graph(50))).outputs
    assert small["mode"] == "dense" and "exact full spectrum" in small["mode_reason"]
    big = nx.random_regular_graph(3, 2000, seed=2)
    A = nx.to_scipy_sparse_array(big, format="csr", dtype=float)
    o = run("graph", "spectral_analysis", csr={"shape": list(A.shape), "indptr": A.indptr.tolist(),
                                               "indices": A.indices.tolist()}, n_eigenvalues=4).outputs
    assert o["mode"] == "partial" and o["fiedler_vector"] is not None and o["max_residual"] < 1e-6


def test_refusals_happen_before_allocation(run):
    from ucip.engines._shared import spectral as S

    d = run("graph", "spectral_analysis", expect_success=False, graph={"edges": [[0, 1], [1, 2]], "directed": True})
    assert d.status.value == "failed" and "directed_policy" in d.errors[0]
    sym = run("graph", "spectral_analysis", graph={"edges": [[0, 1], [1, 2]], "directed": True},
              directed_policy="symmetrize_sum")
    assert any("symmetrized" in w for w in sym.warnings) and sym.outputs["policies"]["directed"] == "symmetrize_sum"
    neg = run("graph", "spectral_analysis", expect_success=False, graph={"edges": [[0, 1, -1.0], [1, 2, 2.0]]})
    assert "signed_policy" in neg.errors[0]
    signed = run("graph", "spectral_analysis", graph={"edges": [[0, 1, -1.0], [1, 2, 2.0]]}, signed_policy="signed").outputs
    assert min(signed["laplacian_eigenvalues"]) > -1e-10  # signed Laplacian is PSD
    near = run("graph", "spectral_analysis", expect_success=False, graph=_g(nx.path_graph(20)), mode="partial",
               n_eigenvalues=10)
    assert "2k+2 < n" in near.errors[0]
    # a dense request for a large graph is refused from the estimate, before any n x n allocation
    n = 11_000
    A = sparse.random(n, n, density=2e-4, random_state=0, format="csr")
    A = A + A.T
    with pytest.raises(Exception, match="refused before allocation"):
        S.spectra(A, S.SpectralRequest(mode="dense", memory_budget_mb=256))


def test_nonconvergence_is_reported_not_hidden(run):
    # a long path has eigenvalue gaps ~1e-6 at the spectrum edge: ARPACK cannot finish in 10 restarts
    A = nx.to_scipy_sparse_array(nx.path_graph(3000), format="csr", dtype=float)
    r = run("graph", "spectral_analysis", csr={"shape": list(A.shape), "indptr": A.indptr.tolist(),
                                               "indices": A.indices.tolist()},
            mode="partial", n_eigenvalues=5, maxiter=10, tol=1e-14, operators=["adjacency"],
            adjacency_ends=["smallest_algebraic"])
    assert any("did not converge" in w for w in r.warnings)
    solver = r.outputs["eigen_details"]["adjacency"]["solver"][0]
    assert solver["converged"] < solver["k"] and solver.get("nonconvergence")
    assert any(c["name"].endswith("_converged") and not c["passed"] for c in r.validation.checks)


def test_auto_escalates_to_dense_on_nonconvergence_and_partial_does_not():
    from ucip.engines._shared import spectral as S

    A = nx.to_scipy_sparse_array(nx.path_graph(2000), format="csr", dtype=float)
    auto = S.spectra(A, S.SpectralRequest(mode="auto", k=5, maxiter=10, operators=("adjacency",)))
    assert auto.outputs["mode"] == "dense" and auto.outputs["escalated_from"]["mode"] == "partial"
    assert "did not converge" in auto.outputs["mode_reason"]
    part = S.spectra(A, S.SpectralRequest(mode="partial", k=5, maxiter=10, operators=("adjacency",)))
    assert part.outputs["mode"] == "partial" and any(c[0].endswith("_converged") and not c[1] for c in part.checks)


def test_dense_component_check_uses_full_spectrum(run):
    G = nx.disjoint_union_all([nx.complete_graph(5)] * 9)  # 9 components, more than k
    o = run("graph", "spectral_analysis", graph=_g(G), mode="dense", n_eigenvalues=3)
    assert o.outputs["n_components_from_spectrum"] == 9 == o.outputs["n_components"]
    assert all(c["passed"] for c in o.validation.checks if c["name"] == "zero_eigs_equal_components")
