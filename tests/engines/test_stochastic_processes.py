import math

import networkx as nx
import numpy as np
import pytest

E = "stochastic_processes"


def test_benchmark_bm_ou_poisson(run):
    bm = run(E, "brownian_motion", sigma=2.0, T=3.0, n_paths=4000)
    assert bm.outputs["terminal"]["var"] == pytest.approx(12.0, rel=0.08)  # Var[sigma W_t] = sigma^2 t
    assert bm.outputs["variance_slope"] == pytest.approx(4.0, rel=0.08)
    assert bm.validation.state.value == "passed"
    gbm = run(E, "brownian_motion", kind="geometric", mu=0.1, sigma=0.2, x0=100, T=1, n_paths=4000)
    assert gbm.outputs["terminal"]["mean"] == pytest.approx(100 * math.exp(0.1), rel=0.01)
    ou = run(E, "ornstein_uhlenbeck", theta=2.0, sigma=1.0, x0=3.0, T=5.0, n_paths=4000)
    assert ou.outputs["terminal_variance"] == pytest.approx(0.25, rel=0.08)  # sigma^2 / (2 theta)
    assert ou.outputs["terminal_mean"] == pytest.approx(0.0, abs=0.03)
    # estimation from one long exact path
    path = run(E, "ornstein_uhlenbeck", theta=0.5, sigma=1.0, mu=2.0, x0=2.0, T=4000, n_steps=4000, n_paths=1)
    fit = run(E, "ornstein_uhlenbeck", fit_series=path.outputs["mean"], fit_dt=4000 / (len(path.outputs["mean"]) - 1), n_paths=2, n_steps=2)
    assert fit.outputs["fit"]["mu"] == pytest.approx(2.0, abs=0.3)
    po = run(E, "poisson_process", rate=3.0, T=10.0, n_realizations=2000)
    assert po.outputs["count_mean"] == pytest.approx(30.0, rel=0.02)
    assert po.outputs["dispersion_index"] == pytest.approx(1.0, abs=0.1)
    nh = run(E, "poisson_process", rate_expression="a*(1+sin(t))", parameters={"a": 2.0}, T=10.0, n_realizations=2000)
    assert nh.outputs["expected_count"] == pytest.approx(2 * (10 + 1 - math.cos(10)), rel=1e-6)
    assert nh.outputs["count_mean"] == pytest.approx(nh.outputs["expected_count"], rel=0.03)
    assert nh.outputs["time_rescaling_ks_pvalue"] > 0.01
    # reproducibility
    a = run(E, "poisson_process", rate=3.0, T=10.0, n_realizations=50)
    b = run(E, "poisson_process", rate=3.0, T=10.0, n_realizations=50)
    assert a.outputs == b.outputs


def test_markov_chains_and_queues(run):
    r = run(E, "dtmc", transition_matrix=[[0.5, 0.5, 0], [0.25, 0.5, 0.25], [0, 0.5, 0.5]], target_states=["2"])
    assert r.outputs["stationary_distributions"][0] == pytest.approx({"0": 0.25, "1": 0.5, "2": 0.25})
    assert r.outputs["expected_hitting_times"] == pytest.approx({"0": 8.0, "1": 6.0, "2": 0.0})
    P = np.zeros((5, 5))
    P[0, 0] = P[4, 4] = 1
    for i in range(1, 4):
        P[i, i - 1] = P[i, i + 1] = 0.5
    g = run(E, "dtmc", transition_matrix=P.tolist())
    ab = g.outputs["absorption"]
    assert ab["absorption_probabilities"]["1"]["class_0"] == pytest.approx(0.75)
    assert ab["expected_steps_to_absorption"]["2"] == pytest.approx(4.0)  # i (N - i)
    per = run(E, "dtmc", transition_matrix=[[0, 1], [1, 0]], simulate_steps=0)
    assert per.outputs["classes"][0]["period"] == 2
    c = run(E, "ctmc", rates=[["a", "b", 2.0], ["b", "a", 1.0]], times=[1.0])
    assert c.outputs["stationary_distribution"] == pytest.approx({"a": 1 / 3, "b": 2 / 3})
    assert c.outputs["transient"]["1.0"][0] == pytest.approx(1 / 3 + 2 / 3 * math.exp(-3.0))
    q = run(E, "markovian_queue", arrival_rate=0.8, service_rate=1.0)
    assert q.outputs["L"] == pytest.approx(4.0, rel=1e-9) and q.outputs["W"] == pytest.approx(5.0, rel=1e-9)
    mmc = run(E, "markovian_queue", arrival_rate=3.0, service_rate=1.0, servers=4)
    assert mmc.outputs["L"] == pytest.approx(mmc.outputs["analytic"]["L"], rel=1e-9)
    k = run(E, "markovian_queue", arrival_rate=1.0, service_rate=1.0, capacity=5)
    assert k.outputs["blocking_probability"] == pytest.approx(1 / 6)


def test_walks_renewal_sde(run):
    w = run(E, "random_walk", n_steps=1000, n_walkers=2000)
    assert w.outputs["msd_loglog_slope"] == pytest.approx(1.0, abs=0.05)
    g = nx.karate_club_graph()
    gw = run(E, "random_walk", kind="graph", graph={"edges": [list(e) for e in g.edges()]}, n_steps=500, n_walkers=200)
    assert gw.outputs["tv_distance"] < 0.03
    rn = run(E, "renewal_process", params={"shape": 2.0, "scale": 1.0}, T=100, n_realizations=1000)
    assert rn.outputs["count_mean"] == pytest.approx(50 - 0.25, abs=0.6)  # T/mu + (sigma^2 - mu^2)/(2 mu^2)
    sde = run(E, "sde_simulation", drift="mu*x", diffusion="sig*x", parameters={"mu": 0.05, "sig": 0.5}, n_paths=2000,
              exact_solution="x0*exp((mu-sig**2/2)*t+sig*W)", convergence_check=True)
    orders = sde.outputs["convergence"]["estimated_strong_order"]
    assert orders["euler_maruyama"] == pytest.approx(0.5, abs=0.15)
    assert orders["milstein"] == pytest.approx(1.0, abs=0.2)
    assert sde.outputs["strong_error_vs_exact"] < 1e-3


def test_birth_death_gillespie_hmm(run):
    bd = run(E, "birth_death", n_runs=100)
    assert bd.outputs["stationary_mean"] == pytest.approx(5.0) and bd.outputs["stationary_variance"] == pytest.approx(5.0)
    lin = run(E, "birth_death", birth_rate="lam*n", death_rate="mu*n", parameters={"lam": 1.0, "mu": 0.5}, n0=1, T=5, max_n=500, n_runs=50)
    assert lin.outputs["extinction_probability_before_max_n"] == pytest.approx(0.5, abs=1e-6)  # (mu/lam)^n0
    ss = run(E, "gillespie_ssa", reactions=[{"reactants": {"A": 1}, "rate": 0.5}], initial={"A": 100}, T=5, n_runs=300)
    fin = ss.outputs["final_distribution_summary"]["A"]
    m = 100 * math.exp(-2.5)
    assert fin["mean"] == pytest.approx(m, abs=4 * math.sqrt(m * (1 - m / 100) / 300))  # binomial
    assert fin["var"] == pytest.approx(m * (1 - m / 100), rel=0.25)
    A = [[0.95, 0.05], [0.1, 0.9]]
    B = [[0.9, 0.1], [0.2, 0.8]]
    s = run(E, "hidden_markov_model", mode="sample", transition_matrix=A, emission_matrix=B, sample_length=3000)
    obs = [int(o) for o in s.outputs["observations"]]
    d = run(E, "hidden_markov_model", observations=obs, transition_matrix=A, emission_matrix=B)
    assert d.validation.state.value == "passed"
    assert np.mean(np.array(d.outputs["viterbi_path"]) == np.array(s.outputs["states"])) > 0.85
    f = run(E, "hidden_markov_model", mode="fit", observations=obs, n_states=2, n_restarts=2)
    assert f.outputs["log_likelihood"] >= d.outputs["log_likelihood"] - 1e-6
    Bf = np.array(f.outputs["emission_matrix"])
    order = np.argsort(-Bf[:, 0])
    assert Bf[order, 0] == pytest.approx([0.9, 0.2], abs=0.08)


def test_invalid(run):
    r = run(E, "dtmc", expect_success=False, transition_matrix=[[0.5, 0.6], [0.5, 0.5]])
    assert r.status.value == "failed"
    r = run(E, "sde_simulation", expect_success=False, drift="__import__('os').system('x')", diffusion="1")
    assert r.status.value == "failed"
    r = run(E, "markovian_queue", expect_success=False, arrival_rate=2.0, service_rate=1.0)
    assert r.status.value == "failed"
