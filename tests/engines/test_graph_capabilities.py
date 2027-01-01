"""Roadmap M4: reference and failure cases for the 24 graph capabilities and the anomaly matrix."""

from __future__ import annotations

import itertools
import math

import networkx as nx
import numpy as np
import pytest
from ucip.engines._shared.capabilities import ANOMALY_MATRIX, CAPABILITIES, UNSUPPORTED


def _g(G: nx.Graph, **extra) -> dict:
    return {"edges": [[u, v] for u, v in G.edges()], "nodes": list(G.nodes()), **extra}


def _fail(run, engine, alg, **inputs):
    o = run(engine, alg, expect_success=False, **inputs)
    assert o.status.value == "failed", o.outputs
    return o


# ------------------------------------------------------------------ structure
def test_structural_equivalence_star_and_refusal(run):
    o = run("graph", "structural_equivalence", graph=_g(nx.star_graph(4)))
    assert sorted(map(sorted, o.outputs["classes_nonadjacent"])) == [["1", "2", "3", "4"]]
    o = run("graph", "structural_equivalence", graph=_g(nx.complete_graph(4)))
    assert len(o.outputs["classes_adjacent"]) == 1  # closed neighbourhoods coincide in K4
    _fail(run, "graph", "structural_equivalence", graph=_g(nx.star_graph(1500)), max_pairs=1000)


def test_role_profiles_barbell(run):
    o = run("graph", "role_profiles", graph=_g(nx.barbell_graph(5, 0)), n_roles=2, seed=0)
    roles = o.outputs["roles"]
    assert roles["4"] == roles["5"] and roles["0"] != roles["4"]  # the two bridge ends share a role
    _fail(run, "graph", "role_profiles", graph=_g(nx.path_graph(3)))


def _induced_bruteforce(G):
    kinds = {"path": 0, "star": 0, "cycle": 0, "tailed_triangle": 0, "diamond": 0, "clique": 0}
    for S in itertools.combinations(G.nodes(), 4):
        H = G.subgraph(S)
        if not nx.is_connected(H):
            continue
        m = H.number_of_edges()
        degs = sorted(d for _, d in H.degree())
        kind = {3: "star" if degs == [1, 1, 1, 3] else "path", 4: "cycle" if degs == [2, 2, 2, 2] else "tailed_triangle",
                5: "diamond", 6: "clique"}[m]
        kinds[kind] += 1
    return kinds


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_graphlet_counts_match_brute_force(run, seed):
    G = nx.gnp_random_graph(14, 0.35, seed=seed)
    o = run("graph", "graphlet_counts", graph=_g(G))
    assert {k: round(v) for k, v in o.outputs["four_node"].items()} == _induced_bruteforce(G)
    assert o.outputs["three_node"]["triangle"] == sum(nx.triangles(G).values()) / 3


def test_graphlet_counts_refuses_directed_and_large(run):
    _fail(run, "graph", "graphlet_counts", graph={"edges": [[0, 1], [1, 2]], "directed": True})
    _fail(run, "graph", "graphlet_counts", graph=_g(nx.star_graph(3000)), max_wedges=1000)


def test_redundancy_change_cycle_to_path(run):
    o = run("graph", "redundancy_change", before=_g(nx.cycle_graph(6)), after=_g(nx.path_graph(6)), pairs=[[0, 3]])
    row = o.outputs["pairs"][0]
    assert row["before_node_disjoint_paths"] == 2 and row["after_node_disjoint_paths"] == 1 and row["redundancy_lost"]
    assert sorted(o.outputs["new_cut_vertices"]) == ["1", "2", "3", "4"]
    _fail(run, "graph", "redundancy_change", before=_g(nx.cycle_graph(6)), after=_g(nx.path_graph(6)), pairs=[[0, 99]])


# ------------------------------------------------------------------ symmetry
def test_automorphisms_reference_groups(run):
    assert run("graph", "automorphisms", graph=_g(nx.cycle_graph(6))).outputs["group_size"] == 12
    assert run("graph", "automorphisms", graph=_g(nx.star_graph(4))).outputs["group_size"] == 24
    o = run("graph", "automorphisms", graph=_g(nx.path_graph(5)))
    assert sorted(map(sorted, o.outputs["orbits"])) == [["0", "4"], ["1", "3"], ["2"]]
    colored = _g(nx.cycle_graph(6), node_attributes={str(i): {"c": i % 2} for i in range(6)})
    o = run("graph", "automorphisms", graph=colored, color_attribute="c")
    assert o.outputs["group_size"] == 6 and o.outputs["n_orbits"] == 2


def test_automorphisms_orbits_differ_from_refinement_classes(run):
    # a 3-regular graph whose 1-WL refinement is a single class but whose automorphism group is not vertex-transitive:
    # the Frucht graph has a trivial automorphism group (12 orbits)
    G = nx.frucht_graph()
    a = run("graph", "automorphisms", graph=_g(G)).outputs
    r = run("graph", "color_refinement", graph=_g(G)).outputs
    assert r["n_classes"] == 1 and a["n_orbits"] == 12 and a["group_size"] == 1


def test_automorphism_failures(run):
    _fail(run, "graph", "automorphisms", graph=_g(nx.path_graph(400)))
    _fail(run, "graph", "automorphisms", graph=_g(nx.path_graph(4)), color_attribute="missing")
    o = run("graph", "automorphisms", graph=_g(nx.complete_graph(7)), max_automorphisms=100)
    assert o.outputs["group_size"] is None and o.outputs["group_size_lower_bound"] == 100


def test_invariant_check_cospectral_and_wl(run):
    two_triangles = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
    o = run("graph", "invariant_check", graph_a=_g(nx.cycle_graph(6)), graph_b=_g(two_triangles))
    assert o.outputs["invariants"]["wl_hash"]["equal"] is False or o.outputs["verdict"] == "not_isomorphic"
    assert o.outputs["verdict"] == "not_isomorphic"
    H = nx.relabel_nodes(nx.petersen_graph(), {i: (7 * i) % 10 for i in range(10)})
    o = run("graph", "invariant_check", graph_a=_g(nx.petersen_graph()), graph_b=_g(H))
    assert o.outputs["verdict"] == "isomorphic" and o.outputs["exact_test_run"]
    o = run("graph", "invariant_check", graph_a=_g(nx.petersen_graph()), graph_b=_g(H), exact_max_nodes=0)
    assert o.outputs["verdict"] == "undetermined"
    _fail(run, "graph", "invariant_check", graph_a=_g(nx.path_graph(3)),
          graph_b={"edges": [[0, 1], [1, 2]], "directed": True})


def test_color_refinement_regular_graph_one_class(run):
    o = run("graph", "color_refinement", graph=_g(nx.cycle_graph(8)))
    assert o.outputs["n_classes"] == 1 and o.outputs["stable"]
    o = run("graph", "color_refinement", graph=_g(nx.path_graph(5)))
    assert o.outputs["n_classes"] == 3


# ------------------------------------------------------------------ spectra
def test_spectral_drift_null_and_detection(run):
    G = nx.watts_strogatz_graph(60, 4, 0.0, seed=1)
    same = run("graph", "spectral_drift", before=_g(G), after=_g(G), n_null=20, seed=0).outputs
    assert same["drift"] < 1e-12 and same["edge_edits"] == 0
    two = nx.disjoint_union(nx.complete_graph(30), nx.complete_graph(30))
    two.add_edge(0, 30)
    d = run("graph", "spectral_drift", before=_g(G), after=_g(two), n_null=20, seed=0).outputs
    assert d["p_value"] <= 0.05 and d["z"] > 3
    _fail(run, "graph", "spectral_drift", before={"edges": [[0, 1]]}, after=_g(G))


def test_graph_filter_heat_and_tikhonov(run):
    G = nx.path_graph(7)
    sig = {str(i): float(i == 3) for i in range(7)}
    h = run("graph", "graph_filter", graph=_g(G), signal=sig, kind="heat", t=2.0).outputs
    assert math.isclose(h["mean_after"], h["mean_before"], rel_tol=1e-9) and h["energy_after"] < h["energy_before"]
    const = run("graph", "graph_filter", graph=_g(G), signal={str(i): 2.0 for i in range(7)}, kind="tikhonov").outputs
    assert all(abs(v - 2.0) < 1e-9 for v in const["filtered"].values())
    _fail(run, "graph", "graph_filter", graph=_g(G), signal={"0": 1.0})


def test_eigenspace_change_relabel_and_bound(run):
    G = nx.barbell_graph(6, 1)
    o = run("graph", "eigenspace_change", before=_g(G), after=_g(G), k=2).outputs
    assert o["max_angle_rad"] < 1e-6
    H = G.copy()
    H.add_edge(0, 12)
    o = run("graph", "eigenspace_change", before=_g(G), after=_g(H), k=2).outputs
    assert o["sin_max_angle"] <= o["davis_kahan_sin_bound"] + 1e-9
    _fail(run, "graph", "eigenspace_change", before=_g(G), after=_g(nx.path_graph(5)), k=2)


def test_localization_star_and_complete(run):
    m = 8
    o = run("graph", "eigenvector_localization", graph=_g(nx.star_graph(m)), k=1).outputs
    assert math.isclose(o["eigenvectors"][0]["ipr"], 0.25 + 1 / (4 * m), rel_tol=1e-9)
    o = run("graph", "eigenvector_localization", graph=_g(nx.complete_graph(10)), k=1).outputs
    assert math.isclose(o["eigenvectors"][0]["ipr"], 0.1, rel_tol=1e-9)


# ------------------------------------------------------------------ geometry
def test_curvature_references(run):
    for n in (4, 6):
        o = run("graph", "curvature", graph=_g(nx.complete_graph(n)), method="ollivier").outputs
        assert math.isclose(o["min"], (n - 2) / (n - 1), abs_tol=1e-9) and math.isclose(o["max"], (n - 2) / (n - 1), abs_tol=1e-9)
    o = run("graph", "curvature", graph=_g(nx.cycle_graph(6)), method="ollivier").outputs
    assert abs(o["mean"]) < 1e-9
    o = run("graph", "curvature", graph=_g(nx.cycle_graph(6)), method="forman").outputs
    assert o["mean"] == 0
    _fail(run, "graph", "curvature", graph={"edges": [[0, 1]], "directed": True})
    _fail(run, "graph", "curvature", graph=_g(nx.star_graph(30)), method="ollivier", max_degree_ollivier=10)


def test_manifold_diagnostics_dimension_and_tree(run):
    p = run("graph", "manifold_diagnostics", graph=_g(nx.path_graph(200)), seed=0).outputs
    g = run("graph", "manifold_diagnostics", graph=_g(nx.convert_node_labels_to_integers(nx.grid_2d_graph(30, 30))),
            seed=0).outputs
    t = run("graph", "manifold_diagnostics", graph=_g(nx.balanced_tree(2, 6)), seed=0).outputs
    assert 0.8 < p["growth_dimension"] < 1.2 and 1.6 < g["growth_dimension"] < 2.3
    assert t["gromov_delta_sampled"] == 0
    _fail(run, "graph", "manifold_diagnostics", graph=_g(nx.path_graph(5)))


def test_equivariant_features_relabel(run):
    G = nx.karate_club_graph()
    perm = {v: (v * 7) % 34 for v in G.nodes()}
    a = run("graph", "equivariant_features", graph=_g(G), seed=0).outputs
    b = run("graph", "equivariant_features", graph=_g(nx.relabel_nodes(G, perm)), seed=1).outputs
    assert np.allclose(a["readout_sum"], b["readout_sum"]) and a["equivariance_max_error"] < 1e-9
    for v in G.nodes():
        assert np.allclose(a["features"][str(v)], b["features"][str(perm[v])])
    bad = _g(G, node_attributes={str(v): {"club": "x"} for v in G.nodes()})
    _fail(run, "graph", "equivariant_features", graph=bad, attributes=["club"])


# ------------------------------------------------------------------ emergence
def test_sync_bifurcation_lorentzian_mean_field(run):
    o = run("network_dynamics", "sync_bifurcation", n=400, coupling_values=[0.4, 0.7, 0.9, 1.1, 1.3, 1.6, 2.0, 2.5],
            frequency_scale=0.5, replicates=2, t_transient=30, t_measure=30, seed=0).outputs
    assert o["mean_field_kc"] == 1.0 and 0.75 < o["onset_coupling"] < 1.35
    r = dict(zip(o["K"], o["r_forward"], strict=True))
    assert abs(r[2.5] - math.sqrt(1 - 1 / 2.5)) < 0.08
    assert o["hysteresis_mean_gap"] < 0.05  # supercritical: no hysteresis


def test_sync_bifurcation_unbracketed(run):
    o = run("network_dynamics", "sync_bifurcation", n=200, coupling_values=[0.1, 0.2, 0.3, 0.4], frequency_scale=0.5,
            replicates=1, t_transient=10, t_measure=10, seed=0)
    assert o.outputs["onset_coupling"] is None and any("not bracketed" in w for w in o.warnings)
    _fail(run, "network_dynamics", "sync_bifurcation", coupling_values=[1.0, 0.5, 0.2, 0.1])


# ------------------------------------------------------------------ model selection
def test_link_prediction_comparison_modular(run):
    G = nx.planted_partition_graph(4, 25, 0.5, 0.01, seed=3)
    o = run("graph", "link_prediction_comparison", graph=_g(G), seed=0, n_bootstrap=200).outputs
    assert o["auc"]["resource_allocation"] > o["auc"]["preferential_attachment"]
    pd_ = o["paired_differences"]
    key = next(k for k in pd_ if {"resource_allocation", "preferential_attachment"} == set(k.split(" - ")))
    assert key.startswith("resource_allocation") and pd_[key]["excludes_zero"]
    _fail(run, "graph", "link_prediction_comparison", graph={"edges": [[0, 1], [1, 2]]})


def test_selector_plan_resource_aware():
    from ucip.runtime.selector import plan

    big = {"edges": [[i, i + 1] for i in range(19_999)]}
    res = plan([{"engine_id": "graph", "algorithm_id": "spectral_analysis", "inputs": {"graph": big, "mode": "dense"}},
                {"engine_id": "graph", "algorithm_id": "spectral_analysis", "inputs": {"graph": big, "mode": "partial"}},
                {"engine_id": "graph", "algorithm_id": "no_such_algorithm"}], memory_budget_mb=512)
    assert [r["index"] for r in res["admitted"]] == [1]
    reasons = {r["index"]: r["reason"] for r in res["rejected"]}
    assert "exceeds" in reasons[0] and "unknown" in reasons[2]


def test_selector_recommend_graph_profile():
    from ucip.core.registry import get_registry
    from ucip.runtime.selector import recommend

    rec = recommend({"n_nodes": 100}, None)
    reg = get_registry()
    graph_recs = [r for r in rec["recommendations"] if r["objective"] == "network_analysis"]
    assert graph_recs and all(reg.get(r["engine_id"])._algo(r["algorithm_id"]) for r in graph_recs)
    assert recommend({}, "no_such_objective")["recommendations"] == []


def test_successive_halving_finds_minimum(run):
    arms = [{"values.A": float(a)} for a in range(8)]
    o = run("experimentation", "successive_halving", target_engine_id="experimentation",
            target_algorithm_id="response_surface", fixed_inputs={"expression": "(A - 3)**2", "values": {"A": 0.0},
                                                                   "noise_std": 0.5},
            arms=arms, objective="outputs.y", min_budget=2, max_budget=16, eta=2, seed=0).outputs
    assert o["best_config"]["values.A"] == 3.0
    assert o["target_runs"] < o["cost_vs_full_budget"]["full_runs"]
    _fail(run, "experimentation", "successive_halving", target_engine_id="experimentation",
          target_algorithm_id="response_surface", fixed_inputs={"expression": "A", "values": {"A": 0.0}},
          arms=arms, objective="outputs.y", min_budget=1, max_budget=1024, eta=2, max_total_runs=50)


# ------------------------------------------------------------------ anomaly matrix
def test_structural_change_report_detects_and_declines(run):
    G = nx.watts_strogatz_graph(80, 6, 0.05, seed=2)
    H = G.copy()
    hub_edges = [(0, v) for v in range(2, 60) if not H.has_edge(0, v)][:40]
    H.add_edges_from(hub_edges)
    o = run("anomaly_detection", "structural_change_report", before=_g(G), after=_g(H), seed=0).outputs
    assert {"motifs", "geometry"} <= set(o["anomalous_dimensions"])  # hub insertion: triangle density and curvature
    for r in o["dimensions"]:
        assert {"baseline", "score_z", "p_holm", "uncertainty", "limitations"} <= set(r)
    same = run("anomaly_detection", "structural_change_report", before=_g(G), after=_g(G), seed=0).outputs
    assert same["anomalous_dimensions"] == []
    low = run("anomaly_detection", "structural_change_report", before=_g(G), after=_g(H), n_null=20, seed=0)
    assert any(c["name"] == "null_resolution_reaches_alpha" and not c["passed"] for c in low.validation.checks)
    statuses = {r["dimension"]: r["status"] for r in o["capability_matrix"]}
    assert statuses["causal structure"] == statuses["function"] == UNSUPPORTED
    _fail(run, "anomaly_detection", "structural_change_report", before=_g(G), after=_g(H), dimensions=["causal structure"])


def test_capability_manifest_complete_and_examples_run(run):
    assert len(CAPABILITIES) == 24
    fams = {c["family"] for c in CAPABILITIES}
    assert fams == {"structure", "symmetry", "spectra", "geometry", "emergence", "model_selection"}
    from ucip.core.registry import get_registry

    reg = get_registry()
    for c in CAPABILITIES:
        for key in ("contract", "reference", "failure", "limit"):
            assert c[key], (c["capability"], key)
        if c["engine"] is None:
            continue
        reg.get(c["engine"])._algo(c["algorithm"])
        if c["example"] is not None:
            run(c["engine"], c["algorithm"], seed=0, **c["example"])
    dims = {r["dimension"] for r in ANOMALY_MATRIX}
    assert len(dims) == 20 and all(r.get("reason") for r in ANOMALY_MATRIX if r["status"] != "supported")
