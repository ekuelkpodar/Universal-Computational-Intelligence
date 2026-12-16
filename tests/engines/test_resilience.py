import math

import networkx as nx
import numpy as np
import pytest

E = "resilience"


def _edges(G):
    return [list(e) for e in G.edges()]


def test_benchmark_ba_targeted_vs_random(run):
    ba = nx.barabasi_albert_graph(500, 2, seed=1)
    r = run(E, "attack_robustness", graph={"edges": _edges(ba)}, strategies=["random", "degree_adaptive", "betweenness_adaptive"],
            n_random_runs=10, recompute_fraction=0.02)
    s = r.outputs["summary"]
    assert s["random"]["R"] > 0.35
    assert s["degree_adaptive"]["R"] < 0.5 * s["random"]["R"]
    assert s["betweenness_adaptive"]["R"] < 0.5 * s["random"]["R"]
    assert s["degree_adaptive"]["collapse_fraction"] < s["random"]["collapse_fraction"]
    # reproducibility
    r2 = run(E, "attack_robustness", graph={"edges": _edges(ba)}, strategies=["random"], n_random_runs=10)
    r3 = run(E, "attack_robustness", graph={"edges": _edges(ba)}, strategies=["random"], n_random_runs=10)
    assert r2.outputs["summary"] == r3.outputs["summary"]
    # ER percolation threshold ~ 1/<k>
    er = nx.gnp_random_graph(4000, 4 / 3999, seed=2)
    pc = run(E, "percolation_threshold", graph={"edges": _edges(er), "nodes": list(er.nodes())}, kind="bond", n_runs=10)
    assert pc.outputs["threshold_molloy_reed"] == pytest.approx(0.25, abs=0.02)
    assert pc.outputs["threshold_estimate_susceptibility_peak"] == pytest.approx(0.25, abs=0.04)


def test_reliability_analytic(run):
    sysb = {"type": "series", "blocks": [
        {"name": "A", "failure_rate": 0.01},
        {"type": "parallel", "blocks": [{"name": "B", "failure_rate": 0.02}, {"name": "C", "failure_rate": 0.02}]},
        {"type": "k_out_of_n", "k": 2, "blocks": [{"name": "D", "reliability": 0.9}, {"name": "E", "reliability": 0.8},
                                                  {"name": "F", "reliability": 0.7}]}]}
    r = run(E, "reliability_block_diagram", system=sysb, mission_time=10)
    rb = math.exp(-0.2)
    two_of_three = 0.9 * 0.8 * 0.7 + 0.9 * 0.8 * 0.3 + 0.9 * 0.2 * 0.7 + 0.1 * 0.8 * 0.7
    assert r.outputs["system_reliability"] == pytest.approx(math.exp(-0.1) * (1 - (1 - rb) ** 2) * two_of_three, rel=1e-12)
    assert r.validation.state.value == "passed"
    m = run(E, "reliability_block_diagram", system=sysb["blocks"][:2] and {"type": "series", "blocks": sysb["blocks"][:2]})
    assert m.outputs["mttf"] == pytest.approx(2 / 0.03 - 1 / 0.05, rel=1e-6)
    shared = {"type": "parallel", "blocks": [{"type": "series", "blocks": [{"name": "A", "reliability": 0.9}, {"name": "B", "reliability": 0.9}]},
                                             {"type": "series", "blocks": [{"name": "A", "reliability": 0.9}, {"name": "C", "reliability": 0.9}]}]}
    s = run(E, "reliability_block_diagram", system=shared)
    assert s.outputs["system_reliability"] == pytest.approx(0.9 * (1 - 0.1**2))
    bridge = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]]
    p = 0.9
    exact = 2 * p**2 + 2 * p**3 - 5 * p**4 + 2 * p**5
    nr = run(E, "network_reliability", graph={"edges": bridge}, terminals=[0, 3])
    assert nr.outputs["reliability"] == pytest.approx(exact, abs=1e-12)
    mc = run(E, "network_reliability", graph={"edges": bridge}, terminals=[0, 3], method="monte_carlo", n_samples=50000)
    lo, hi = mc.outputs["ci95_wilson"]
    assert lo - 0.002 < exact < hi + 0.002
    rng = np.random.default_rng(0)
    w = 10 * rng.weibull(2, 1000)
    lt = run(E, "lifetime_analysis", times=np.minimum(w, 15).tolist(), observed=(w < 15).tolist(), n_bootstrap=30)
    assert lt.outputs["parameters"]["shape"] == pytest.approx(2, rel=0.1)
    assert lt.outputs["mttf"] == pytest.approx(10 * math.gamma(1.5), rel=0.05)
    ex = run(E, "lifetime_analysis", times=rng.exponential(2, 500).tolist(), distribution="exponential", n_bootstrap=0)
    lo, hi = ex.outputs["mttf_ci_exact_chi2"]
    assert lo < 2 < hi


def test_cascade_redundancy_dependency(run):
    g = nx.barabasi_albert_graph(150, 2, seed=3)
    out = {}
    for pr in ("degree", "random"):
        r = run(E, "cascade_recovery", graph={"edges": _edges(g)}, alpha=0.1, n_initial=3, priority=pr, crews=2)
        assert r.outputs["performance"][-1] == pytest.approx(1.0)
        out[pr] = r.outputs["metrics"]["resilience_loss_area"]
    assert out["degree"] <= out["random"]
    red = run(E, "redundancy_analysis", graph={"edges": _edges(nx.petersen_graph())}, critical_pairs=[[0, 7]])
    assert red.outputs["node_connectivity"] == 3 and red.outputs["edge_connectivity"] == 3
    assert red.outputs["critical_pairs"][0]["edge_disjoint_paths"] == 3
    assert red.outputs["algebraic_connectivity"] == pytest.approx(2.0)
    path = run(E, "redundancy_analysis", graph={"edges": [[0, 1], [1, 2], [2, 3]]})
    assert sorted(path.outputs["articulation_points"]) == [1, 2]
    dep = {"edges": [["S", "A"], ["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"], ["D", "E"]], "directed": True}
    d = run(E, "dependency_analysis", graph=dep, sources={"S": 10}, demands={"B": 1, "C": 1, "D": 2, "E": 3})
    assert set(d.outputs["single_points_of_failure"]) == {"S", "A"}
    assert d.outputs["impact"]["D"] == 5 and d.outputs["impact"]["B"] == 1
    flow = {"edges": [["S", "A", 5], ["A", "B", 2], ["A", "C", 3], ["B", "D", 2], ["C", "D", 1]], "directed": True}
    f = run(E, "dependency_analysis", graph=flow, sources={"S": 10}, demands={"B": 1, "D": 4}, mode="max_flow")
    assert f.outputs["baseline_served"] == pytest.approx(3.0)  # cut {A->B, C->D} limits deliveries


def test_stress_restoration_indicators(run):
    ba = nx.barabasi_albert_graph(300, 2, seed=4)
    st = run(E, "stress_test", graph={"edges": _edges(ba)}, replications=5,
             scenarios=[{"name": "hubs", "remove_top_degree_fraction": 0.05}, {"name": "random", "random_node_failure_fraction": 0.05}])
    sc = {s["scenario"]: s["mean"] for s in st.outputs["scenarios"]}
    assert sc["hubs"]["giant_fraction"] < sc["random"]["giant_fraction"]
    # two cliques joined through a single bridge node: restoring the bridge first matters
    G = nx.disjoint_union(nx.complete_graph(10), nx.complete_graph(10))
    G.add_edges_from([(0, 20), (20, 10)])
    dmg = [20, 3, 4, 5, 13, 14, 15]
    r = run(E, "restoration_ordering", graph={"edges": _edges(G)}, damaged=dmg, strategies=["greedy", "random"], n_random_runs=20)
    s = r.outputs["strategies"]
    assert s["greedy"]["order"][0] == 20
    assert s["greedy"]["area"] > s["random"]["area"]
    ind = run(E, "resilience_indicators", time=[0, 1, 2, 3, 4, 5, 6], performance=[1, 1, 0.4, 0.6, 0.8, 1, 1])
    assert ind.outputs["resilience_loss_area"] == pytest.approx(1.2)
    assert ind.outputs["recovery_time"] == pytest.approx(3.0)
    assert ind.outputs["robustness_min_performance"] == pytest.approx(0.4)


def test_invalid(run):
    r = run(E, "reliability_block_diagram", expect_success=False, system={"type": "k_out_of_n", "k": 3, "blocks": [{"name": "a", "reliability": 0.9}]})
    assert r.status.value == "failed"
    r = run(E, "network_reliability", expect_success=False, graph={"edges": [[0, 1]]}, terminals=[0, 99])
    assert r.status.value == "failed"
    r = run(E, "lifetime_analysis", expect_success=False, times=[1.0, -2.0, 3.0])
    assert r.status.value == "failed"
