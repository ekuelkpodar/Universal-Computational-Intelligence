import numpy as np
import pytest


def test_benchmark_schelling_reproducible_and_segregating(run):
    a = run("agent_based", "schelling", size=30, threshold=0.5, steps=30, seed=7)
    b = run("agent_based", "schelling", size=30, threshold=0.5, steps=30, seed=7)
    assert a.outputs["final_grid"] == b.outputs["final_grid"]
    assert a.outputs["similar_neighbor_fraction"] == b.outputs["similar_neighbor_fraction"]
    o = a.outputs
    assert o["initial_segregation"] == pytest.approx(0.5, abs=0.05)
    assert o["final_segregation"] > o["initial_segregation"] + 0.2
    assert a.validation.state.value == "passed"
    asy = run("agent_based", "schelling", size=20, steps=10, scheduling="asynchronous", seed=1)
    assert asy.outputs["final_segregation"] > asy.outputs["initial_segregation"]
    m = run("agent_based", "schelling", size=20, steps=10, backend="mesa", seed=1)
    assert m.outputs["final_segregation"] > m.outputs["initial_segregation"]


def test_benchmark_moran_fixation(run):
    N, r = 10, 2.0
    res = run("agent_based", "moran_process", population=N, fitness=r, runs=20000, seed=3)
    analytic = (1 - 1 / r) / (1 - 1 / r**N)
    assert res.outputs["analytic_fixation_probability"] == pytest.approx(analytic)
    lo, hi = res.outputs["fixation_probability_ci95"]
    assert abs(res.outputs["fixation_probability"] - analytic) < 0.015
    assert lo - 0.01 < analytic < hi + 0.01
    neutral = run("agent_based", "moran_process", population=N, fitness=1.0, runs=20000, seed=4)
    assert neutral.outputs["fixation_probability"] == pytest.approx(0.1, abs=0.01)
    cyc = {"edges": [[i, (i + 1) % 8] for i in range(8)]}
    g = run("agent_based", "moran_process", graph=cyc, fitness=2.0, runs=1500, seed=5)
    assert abs(g.outputs["fixation_probability"] - (1 - 0.5) / (1 - 0.5**8)) < 0.05


def test_cellular_automata(run):
    for pat, period in (("blinker", 2), ("block", 1), ("toad", 2)):
        r = run("agent_based", "cellular_automaton", kind="life", initial="pattern", pattern=pat, width=12, height=12, steps=8)
        assert r.outputs["cycle"]["period"] == period, pat
    gl = run("agent_based", "cellular_automaton", kind="life", initial="pattern", pattern="glider", width=20, height=20, steps=10)
    assert gl.outputs["spaceship"]["period"] == 4 and gl.outputs["classification"] == "spaceship"
    assert tuple(map(abs, gl.outputs["spaceship"]["displacement"])) == (1, 1)
    e = run("agent_based", "cellular_automaton", kind="elementary", rule=90, width=129, steps=32)
    pop = e.outputs["population"]
    assert all(pop[t] == 2 ** bin(t).count("1") for t in range(32))


def test_flocking_opinions_pd_predator(run):
    f = run("agent_based", "flocking", n_agents=200, box_size=5, steps=150, noise=0.1, noise_sweep=[0.1, 6.0], seed=2)
    va = f.outputs["sweep"]["order_parameter"]
    assert va[0] > 0.8 and va[1] < 0.3
    d = run("agent_based", "opinion_dynamics", model="degroot", graph={"edges": [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]},
            initial_opinions=[0, 1, 0, 1], steps=500)
    assert d.outputs["consensus"]
    assert np.mean(d.outputs["final_opinions"]) == pytest.approx(d.outputs["consensus_prediction"], abs=1e-5)
    df = run("agent_based", "opinion_dynamics", model="deffuant", n=200, confidence=0.3, steps=50, seed=1)
    assert df.outputs["n_major_clusters"] in (1, 2)
    vt = run("agent_based", "opinion_dynamics", model="voter", n=50, steps=20000, scheduling="asynchronous", seed=1)
    assert vt.outputs["consensus"]
    pd = run("agent_based", "spatial_prisoners_dilemma", size=40, temptation=1.85, steps=60, seed=1)
    assert 0.15 < pd.outputs["mean_cooperator_fraction_last_half"] < 0.6
    pd_low = run("agent_based", "spatial_prisoners_dilemma", size=30, temptation=0.9, steps=30, seed=1)
    assert pd_low.outputs["final_cooperator_fraction"] > 0.95
    pda = run("agent_based", "spatial_prisoners_dilemma", size=20, temptation=1.85, steps=10, scheduling="asynchronous", seed=1)
    assert 0 <= pda.outputs["final_cooperator_fraction"] <= 1
    pp = run("agent_based", "predator_prey", size=30, steps=100, seed=1)
    assert len(pp.outputs["prey"]) == 101


def test_batch_runner(run):
    r = run("agent_based", "batch_run", algorithm="schelling", base_parameters={"size": 15, "steps": 5},
            grid={"threshold": [0.3, 0.6]}, replications=3, metric="final_segregation", seed=1)
    rows = r.outputs["results"]
    assert len(rows) == 2 and len(rows[0]["values"]) == 3
    assert rows[1]["mean"] > rows[0]["mean"]


def test_invalid_input(run):
    r = run("agent_based", "moran_process", expect_success=False, population=5, initial_mutants=5)
    assert r.status.value == "failed"
    r = run("agent_based", "cellular_automaton", expect_success=False, kind="life", life_rule="X9")
    assert r.status.value == "failed"
