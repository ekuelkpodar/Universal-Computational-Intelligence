import numpy as np
import pytest


def test_benchmark_mm1_vs_theory(run):
    lam, mu = 0.7, 1.0
    r = run("simulation", "queue_simulation", arrival_rate=lam, service_rate=mu, servers=1, horizon=6000, warmup=500,
            replications=8, seed=1)
    s = r.outputs["summary"]
    L, W = lam / (mu - lam), 1 / (mu - lam)
    assert r.outputs["theory_mmc"]["L"] == pytest.approx(L)
    assert r.outputs["theory_mmc"]["W"] == pytest.approx(W)
    for key, val in (("L", L), ("W", W), ("utilization", lam / mu)):
        half = (s[key]["ci_upper"] - s[key]["ci_lower"]) / 2
        assert abs(s[key]["mean"] - val) <= 2 * half + 0.02 * val, key
    assert r.validation.state.value in ("passed", "warning")


def test_replay_is_identical(run):
    r = run("simulation", "queue_simulation", arrival_rate=1.5, service_rate=1.0, servers=2, horizon=300, warmup=20,
            replications=2, seed=3)
    log = r.outputs["event_log"]
    rp = run("simulation", "queue_replay", event_log=log, checkpoint_time=100)
    assert rp.outputs["identical_event_log"]
    assert rp.outputs["statistics"] == pytest.approx(log["statistics"])
    assert rp.validation.state.value == "passed"
    assert rp.outputs["checkpoint"]["in_system"] >= len(rp.outputs["checkpoint"]["in_service"])
    # same seed -> same simulation
    r2 = run("simulation", "queue_simulation", arrival_rate=1.5, service_rate=1.0, servers=2, horizon=300, warmup=20,
             replications=2, seed=3)
    assert r2.outputs["event_log"]["events_sha256"] == log["events_sha256"]
    # erlang C for M/M/2: a=1.5, rho=0.75 -> P_wait = 0.642857
    assert r.outputs["theory_mmc"]["P_wait"] == pytest.approx(0.6428571, rel=1e-5)


def test_hybrid_periodic_dosing_trough(run):
    k, D, tau = 0.2, 100.0, 6.0
    r = run("simulation", "hybrid_simulation", equations={"x": "-k*x"}, initial_conditions={"x": 0.0}, parameters={"k": k, "D": D},
            t_span=[0, 120], events=[{"period": tau, "start": 0, "end": 119, "updates": {"x": "x + D"}, "name": "dose"}])
    last = r.outputs["event_log"][-1]
    trough = D * np.exp(-k * tau) / (1 - np.exp(-k * tau))
    assert last["before"]["x"] == pytest.approx(trough, rel=1e-4)
    # bouncing ball: state event with reset
    b = run("simulation", "hybrid_simulation", equations={"h": "v", "v": "-9.81"}, initial_conditions={"h": 1.0, "v": 0.0},
            t_span=[0, 1.5], events=[{"condition": "h", "direction": -1, "updates": {"v": "-0.9*v", "h": "0"}}])
    first = b.outputs["event_log"][0]
    assert first["t"] == pytest.approx(np.sqrt(2 / 9.81), rel=1e-4)


def test_ode_events_monte_carlo_sweep_ensemble(run):
    r = run("simulation", "ode_simulation", equations={"y": "-g"}, initial_conditions={"y": 10.0}, parameters={"g": 9.81},
            t_span=[0, 10], events=[{"expression": "y", "terminal": True, "direction": -1}])
    assert r.outputs["terminated_by_event"] and r.outputs["t_end"] == pytest.approx(10 / 9.81, rel=1e-6)
    mc = run("simulation", "monte_carlo", expression="x + y", inputs={"x": {"dist": "normal", "mean": 1, "std": 1},
             "y": {"dist": "uniform", "low": 0, "high": 2}}, n_samples=20000, sampling="lhs", threshold=3.0, seed=5)
    assert mc.outputs["mean"] == pytest.approx(2.0, abs=0.03)
    assert mc.outputs["std"] == pytest.approx(np.sqrt(1 + 4 / 12), abs=0.03)
    mc2 = run("simulation", "monte_carlo", expression="x + y", inputs={"x": {"dist": "normal", "mean": 1, "std": 1},
              "y": {"dist": "uniform", "low": 0, "high": 2}}, n_samples=20000, sampling="lhs", threshold=3.0, seed=5)
    assert mc.outputs["batch_means"] == mc2.outputs["batch_means"]
    sw = run("simulation", "parameter_sweep", equations={"x": "-k*x"}, initial_conditions={"x": 1.0}, t_span=[0, 1],
             grid={"k": [0.5, 1.0, 2.0]})
    finals = [row["x_final"] for row in sw.outputs["rows"]]
    assert finals == pytest.approx(np.exp(-np.array([0.5, 1.0, 2.0])), rel=1e-4)
    en = run("simulation", "ode_ensemble", equations={"x": "-k*x"}, initial_conditions={"x": 1.0}, t_span=[0, 1],
             random_parameters={"k": {"dist": "uniform", "low": 0.5, "high": 1.5}}, members=200, seed=2)
    # E[exp(-k)] for k~U(0.5,1.5) = (e^-0.5 - e^-1.5)
    assert en.outputs["states"]["x"]["mean"][-1] == pytest.approx(np.exp(-0.5) - np.exp(-1.5), rel=0.02)


def test_cosimulation_converges_to_monolithic(run):
    r = run("simulation", "co_simulation", model_a={"equations": {"x": "v"}, "initial_conditions": {"x": 1.0}},
            model_b={"equations": {"v": "-x"}, "initial_conditions": {"v": 0.0}}, t_span=[0, 5], macro_step=0.05,
            convergence_steps=[0.2, 0.1, 0.05])
    c = r.outputs["convergence"]
    assert c["errors"][0] > c["errors"][-1]
    assert 0.7 < c["observed_order"] < 1.5
    assert r.outputs["max_abs_error_vs_monolithic"] < 0.2


def test_invalid_input(run):
    r = run("simulation", "queue_simulation", expect_success=False, horizon=100, warmup=200)
    assert r.status.value == "failed"
    r = run("simulation", "monte_carlo", expect_success=False, expression="x", inputs={"x": {"dist": "uniform", "low": 2, "high": 1}})
    assert r.status.value == "failed"
