import numpy as np
import pytest


def _complete(n):
    return {"edges": [[i, j] for i in range(n) for j in range(i + 1, n)]}


def test_benchmark_sir_conservation_peak_final_size(run):
    r = run("propagation", "compartmental_ode", model="SIR", beta=0.5, gamma=0.2, population=10_000, initial_infected=10,
            t_final=400)
    o = r.outputs
    assert o["R0"] == pytest.approx(2.5)
    assert o["conservation_max_abs_error"] < 1e-4
    # final size relation: z = 1 - exp(-R0 z) -> 0.8926 for R0=2.5 (I0 small)
    assert o["final_size_analytic"]["attack_rate"] == pytest.approx(0.8926, abs=2e-3)
    assert o["final_size_relative_error"] < 1e-4
    assert abs(o["peak_infected"] - o["peak_infected_analytic"]) < 1.0
    assert r.validation.state.value == "passed"
    seir = run("propagation", "compartmental_ode", model="SEIR", beta=0.5, gamma=0.2, sigma=0.3, population=1000,
               initial_infected=1, t_final=600)
    assert seir.outputs["final_size_relative_error"] < 1e-4
    sis = run("propagation", "compartmental_ode", model="SIS", beta=0.4, gamma=0.1, t_final=300)
    assert sis.outputs["I"][-1] == pytest.approx(750, rel=1e-3)


def test_benchmark_stochastic_complete_graph_matches_mean_field(run):
    n = 300
    beta, gamma = 0.5, 0.2  # mean-field R0 = 2.5; per-edge rate beta/N
    common = dict(graph=_complete(n), model="SIR", beta=beta / n, gamma=gamma, n_initial=5, t_final=150, runs=30)
    mf = run("propagation", "compartmental_ode", model="SIR", beta=beta, gamma=gamma, population=n, initial_infected=5,
             t_final=400).outputs["final_size_analytic"]["attack_rate"]
    for scheme in ["gillespie", "discrete"]:
        r = run("propagation", "network_epidemic", scheme=scheme, dt=0.05, seed=2, **common)
        assert abs(r.outputs["attack_rate_major_mean"] - mf) < 0.03, scheme
    a = run("propagation", "network_epidemic", scheme="gillespie", seed=7, **{**common, "runs": 3})
    b = run("propagation", "network_epidemic", scheme="gillespie", seed=7, **{**common, "runs": 3})
    assert a.outputs["attack_rates"] == b.outputs["attack_rates"]


def test_cascades_and_rumor(run):
    line = {"edges": [[i, i + 1] for i in range(9)], "directed": True}
    ic = run("propagation", "independent_cascade", graph=line, seeds=[0], probability=1.0, runs=5)
    assert ic.outputs["expected_spread"] == 10
    ic2 = run("propagation", "independent_cascade", graph=line, seeds=[0], probability=0.5, runs=2000, seed=1)
    # expected spread = sum_{k=0}^{9} 0.5^k
    assert ic2.outputs["expected_spread"] == pytest.approx(sum(0.5**k for k in range(10)), abs=0.1)
    lt = run("propagation", "linear_threshold", graph=line, seeds=[0], runs=5)
    assert lt.outputs["expected_spread"] == 10  # in-degree 1 -> weight 1 >= any threshold
    cc = run("propagation", "complex_contagion", graph={"edges": [[i, (i + 1) % 20] for i in range(20)]}, seeds=[0, 1],
             threshold=0.5, runs=1)
    assert cc.outputs["expected_spread"] == 20
    rm = run("propagation", "rumor_model", population=2000, runs=20, seed=3)
    assert abs(rm.outputs["ignorant_fraction_mean"] - 0.2032) < 0.03


def test_hawkes_simulate_and_fit(run):
    r = run("propagation", "hawkes_process", horizon=3000, mu=0.5, alpha=0.8, beta=1.6, seed=4)
    f = r.outputs["fit"]
    assert abs(f["branching_ratio"] - 0.5) < 0.1
    assert abs(f["mu"] - 0.5) < 0.15
    assert r.outputs["empirical_mean_rate"] == pytest.approx(1.0, rel=0.15)


def test_load_interdependent_financial(run):
    star = {"edges": [[0, i] for i in range(1, 6)] + [[1, 2]]}
    lc = run("propagation", "load_cascade", graph=star, tolerance=0.1)
    assert lc.outputs["initial_failure"] == [0]
    import networkx as nx

    G = nx.gnp_random_graph(400, 4 / 400, seed=1)
    H = nx.gnp_random_graph(400, 4 / 400, seed=2)
    ga = {"edges": [list(e) for e in G.edges()], "nodes": list(range(400))}
    gb = {"edges": [list(e) for e in H.edges()], "nodes": list(range(400))}
    r = run("propagation", "interdependent_cascade", graph_a=ga, graph_b=gb, p_values=[0.3, 0.95], runs=3)
    assert r.outputs["mutual_giant_component"][0] < 0.05 < r.outputs["mutual_giant_component"][1]
    # Eisenberg-Noe: bank 0 owes 10 to bank 1 but has 5 of assets -> pays 5
    fin = run("propagation", "financial_contagion", liabilities=[[0, 10, 0], [0, 0, 4], [0, 0, 0]], external_assets=[5, 1, 1])
    o = fin.outputs
    assert o["clearing_payments"][0] == pytest.approx(5) and o["clearing_payments"][1] == pytest.approx(4)
    assert o["defaulted"] == [0]
    assert fin.validation.state.value == "passed"


def test_interventions_temporal_multilayer_behavioral(run):
    import networkx as nx

    G = nx.barabasi_albert_graph(300, 3, seed=1)
    g = {"edges": [list(e) for e in G.edges()]}
    sc = [{"name": "none"}, {"name": "random 20%", "vaccinate_random": 0.2}, {"name": "degree 20%", "vaccinate_degree": 0.2}]
    r = run("propagation", "intervention_comparison", graph=g, beta=0.08, gamma=0.1, runs=10, t_final=80, scenarios=sc)
    ar = {s["scenario"]: s["attack_rate_mean"] for s in r.outputs["scenarios"]}
    assert ar["degree 20%"] < ar["random 20%"] < ar["none"]
    tn = {"events": [["a", "b", 1], ["b", "c", 2], ["c", "d", 0]]}
    t = run("propagation", "temporal_si", temporal=tn, seeds=["a"], runs=3)
    assert t.outputs["final_prevalence_mean"] == pytest.approx(0.75)
    ml = run("propagation", "multilayer_epidemic", network={"layers": {
        "home": {"edges": [{"source": str(i), "target": str(i + 1)} for i in range(30)]},
        "work": {"edges": [{"source": str(i), "target": str((i * 7) % 31)} for i in range(31)]}}},
        beta={"home": 0.5, "work": 0.0}, gamma=0.1, runs=5, t_final=30)
    assert ml.outputs["infections_by_layer_fraction"]["work"] == 0.0
    bc = run("propagation", "behavioral_contagion", graph=_complete(100), innovation=0.03, imitation=0.4, runs=10, t_final=20)
    assert bc.outputs["max_abs_deviation_from_bass"] < 0.08


def test_invalid_input(run):
    r = run("propagation", "compartmental_ode", expect_success=False, population=10, initial_infected=50)
    assert r.status.value == "failed"
    r = run("propagation", "financial_contagion", expect_success=False, liabilities=[[1, 2], [0, 0]], external_assets=[1, 1])
    assert r.status.value == "failed"
