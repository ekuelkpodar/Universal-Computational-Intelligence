import numpy as np
import pytest

# a-b at t=1, b-c at t=2, c-d at t=0 (too early), d-e at t=3
TOY = {"events": [["a", "b", 1], ["b", "c", 2], ["c", "d", 0], ["d", "e", 3]]}


def test_benchmark_toy_temporal_paths(run):
    r = run("network_dynamics", "temporal_paths", temporal=TOY, source="a", t_start=0)
    o = r.outputs
    assert o["earliest_arrival"] == {"a": 0, "b": 1, "c": 2}
    assert o["paths"]["c"] == [["a", "b", 1], ["b", "c", 2]]
    assert set(o["unreachable_due_to_timing"]) == {"d", "e"}
    assert o["static_reachability_ratio"] == 1.0 and o["temporal_reachability_ratio"] == 0.5
    assert r.validation.state.value == "passed"
    # with a traversal delay of 1.5, b is reached at 2.5 and the b-c contact at t=2 is missed
    r = run("network_dynamics", "temporal_paths", temporal=TOY, source="a", t_start=0, delay=1.5)
    assert r.outputs["earliest_arrival"] == {"a": 0, "b": 2.5}
    # simultaneous chain: allowed when non-strict, blocked when strict
    sim = {"events": [["x", "y", 5], ["y", "z", 5]]}
    assert "z" in run("network_dynamics", "temporal_paths", temporal=sim, source="x").outputs["earliest_arrival"]
    assert "z" not in run("network_dynamics", "temporal_paths", temporal=sim, source="x", strict=True).outputs["earliest_arrival"]


def test_benchmark_reproducible_evolution(run):
    a = run("network_dynamics", "growth_model", n_final=300, m=2, seed=11)
    b = run("network_dynamics", "growth_model", n_final=300, m=2, seed=11)
    c = run("network_dynamics", "growth_model", n_final=300, m=2, seed=12)
    assert a.outputs["events"] == b.outputs["events"]
    assert a.outputs["events"] != c.outputs["events"]
    assert a.outputs["spearman_birth_time_vs_degree"] < 0
    v1 = run("network_dynamics", "adaptive_voter", n=200, mean_degree=4, rewire_probability=0.9, seed=5)
    v2 = run("network_dynamics", "adaptive_voter", n=200, mean_degree=4, rewire_probability=0.9, seed=5)
    assert v1.outputs["final_opinions"] == v2.outputs["final_opinions"]
    assert v1.outputs["active_link_density"] == v2.outputs["active_link_density"]
    assert v1.validation.state.value == "passed"
    # strong rewiring (phi=0.9 > phi_c=(4-2)/(4-1)) fragments instead of reaching consensus
    assert v1.outputs["absorbed"]


def test_kuramoto_against_mean_field(run):
    r = run("network_dynamics", "kuramoto", n=400, coupling=3.0, frequency_distribution="lorentzian", frequency_scale=0.5,
            t_final=60, seed=1)
    o = r.outputs
    assert o["critical_coupling_estimate"] == pytest.approx(1.0)
    assert abs(o["r_steady_mean"] - np.sqrt(1 - 1 / 3)) < 0.06
    low = run("network_dynamics", "kuramoto", n=400, coupling=0.4, frequency_distribution="lorentzian", frequency_scale=0.5,
              t_final=60, seed=1)
    assert low.outputs["r_steady_mean"] < 0.2


def test_snapshots_communities_transitions(run):
    ev = []
    for t in range(6):
        for (u, v) in [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]:
            ev.append([u, v, t])
        if t >= 3:  # communities merge at t >= 3
            ev += [[2, 3, t], [0, 4, t], [1, 5, t], [0, 3, t], [1, 4, t], [2, 5, t]]
    tn = {"events": ev}
    s = run("network_dynamics", "temporal_snapshots", temporal=tn, window=1.0)
    assert s.outputs["n_snapshots"] == 6
    d = run("network_dynamics", "dynamic_communities", temporal=tn, window=1.0, method="greedy_modularity")
    assert d.outputs["event_counts"]["birth"] >= 2
    tr = run("network_dynamics", "snapshot_transitions", temporal=tn, window=1.0,
             node_states=[{str(i): ("x" if t < 3 else "y") for i in range(6)} for t in range(6)])
    assert tr.outputs["transitions"][0]["edge_jaccard"] == 1.0
    assert tr.outputs["transitions"][2]["edge_jaccard"] == pytest.approx(0.5)
    P = np.array(tr.outputs["transition_matrix"])
    assert np.allclose(P.sum(1), 1)


def test_multilayer_and_higher_order(run):
    lay = {"A": {"nodes": [{"id": "1"}, {"id": "2"}, {"id": "3"}], "edges": [{"source": "1", "target": "2"}]},
           "B": {"nodes": [{"id": "1"}, {"id": "2"}, {"id": "3"}], "edges": [{"source": "2", "target": "3"}]}}
    r = run("network_dynamics", "multilayer_analysis", network={"layers": lay})
    P = r.outputs["participation_coefficient"]
    assert P["2"] == pytest.approx(1.0) and P["1"] == pytest.approx(0.0)
    # hollow triangle: one 1-cycle; filled triangle: none
    h = run("network_dynamics", "higher_order_stats", hypergraph={"hyperedges": [[1, 2], [2, 3], [1, 3]]})
    assert h.outputs["betti_numbers"] == [1, 1]
    f = run("network_dynamics", "higher_order_stats", hypergraph={"hyperedges": [[1, 2, 3]]})
    assert f.outputs["betti_numbers"] == [1, 0, 0] and f.outputs["euler_characteristic"] == 1
    c = run("network_dynamics", "temporal_centrality", temporal=TOY)
    assert c.outputs["temporal_degree_contacts"]["b"] == 2


def test_invalid_input(run):
    r = run("network_dynamics", "temporal_paths", expect_success=False, temporal={"events": []}, source="a")
    assert r.status.value == "failed"
