import numpy as np

E = "digital_twin"
TWIN = {
    "name": "mass-spring-damper", "version": "1.0.0",
    "assets": [{"id": "axis-1", "type": "actuator", "state_variables": ["x", "v"]}],
    "state_variables": ["x", "v"], "parameters": {"k": 4.0, "c": 0.4, "m": 1.0}, "inputs": {"u": "sin(0.5*t)"},
    "equations": {"x": "v", "v": "(-k*x - c*v + u)/m"}, "initial_state": {"x": 1.0, "v": 0.0},
    "sensors": [{"name": "pos", "expression": "x", "noise_std": 0.1}], "process_noise_std": {"v": 0.05},
    "health": [{"name": "amplitude", "expression": "abs(x)", "max": 2.0, "severity": "critical"}],
}


def _stream(run, faults=(), seed=0, **kw):
    return run(E, "generate_sensor_stream", seed=seed, twin=kw.pop("twin", TWIN), t_final=30, sample_dt=0.05,
               faults=list(faults), **kw).outputs


def test_benchmark_state_sync_rmse_and_fault(run):
    s = _stream(run, faults=[{"type": "sensor_bias", "target": "pos", "magnitude": 0.8, "t_start": 20}])
    t = np.array(s["t"])
    n = int(np.sum(t < 20))
    nominal = run(E, "assimilate", twin=TWIN, t=s["t"][:n], measurements={"pos": s["measurements"]["pos"][:n]},
                  truth={k: v[:n] for k, v in s["true_states"].items()}).outputs
    assert nominal["state_rmse"]["x"] < 0.3 * nominal["sensor_rmse_vs_truth"]["pos"]  # estimate << sensor noise
    assert 0.5 < nominal["mean_nis_per_dof"] < 1.5
    mon = run(E, "health_monitoring", twin=TWIN, t=s["t"], measurements=s["measurements"], window=10).outputs
    assert mon["status"] == "critical"
    win = [a for a in mon["alerts"] if a["type"] == "windowed_nis"]
    assert win and 20 <= win[0]["start_time"] < 21          # fault flagged right after injection
    assert all(a["start_time"] >= 20 for a in win)           # no windowed false alarm before the fault


def test_stream_reproducible_and_replay_deterministic(run):
    a, b = _stream(run, seed=5), _stream(run, seed=5)
    assert a["measurements"] == b["measurements"]
    assert _stream(run, seed=6)["measurements"] != a["measurements"]
    r1 = run(E, "replay", twin=TWIN, t=a["t"], measurements=a["measurements"], query_times=[10.0, -1.0]).outputs
    r2 = run(E, "replay", twin=TWIN, t=a["t"], measurements=a["measurements"]).outputs
    assert r1["replay_hash"] == r2["replay_hash"]
    assert r1["beliefs"][0]["as_of_sample_time"] == 10.0 and r1["beliefs"][1]["state"] is None
    w = run(E, "replay", twin=TWIN, t=a["t"], measurements=a["measurements"], t_start=5, t_end=10).outputs
    assert w["t"][0] >= 5 and w["t"][-1] <= 10


def test_estimate_step_streaming_matches_batch(run):
    s = _stream(run)
    batch = run(E, "assimilate", twin=TWIN, t=s["t"][:20], measurements={"pos": s["measurements"]["pos"][:20]}).outputs
    state, cov, tp = dict(TWIN["initial_state"]), [[1, 0], [0, 1]], s["t"][0]
    for k in range(20):
        o = run(E, "estimate_step", twin=TWIN, state=state, covariance=cov, t_prev=tp, t_now=s["t"][k],
                measurement={"pos": s["measurements"]["pos"][k]}).outputs
        state, cov, tp = o["state"], o["covariance"], s["t"][k]
    assert abs(state["x"] - batch["estimates"]["x"][-1]) < 1e-10 and abs(state["v"] - batch["estimates"]["v"][-1]) < 1e-10
    miss = run(E, "estimate_step", twin=TWIN, state=state, covariance=cov, t_prev=tp, t_now=tp + 0.1, measurement={"pos": None}).outputs
    assert miss["nis"] is None and not miss["alert"]


def test_calibration_recovers_parameter(run):
    twin = {**TWIN, "process_noise_std": {}}
    s = _stream(run, twin=twin, process_noise=False)
    wrong = {**twin, "parameters": {"k": 3.0, "c": 0.4, "m": 1.0}}
    c = run(E, "calibrate", twin=wrong, t=s["t"], measurements=s["measurements"], fit_parameters=["k", "c"],
            bounds={"k": [0.1, 10], "c": [0, 5]}).outputs
    assert abs(c["estimates"]["k"] - 4.0) < 3 * c["std_errors"]["k"] + 1e-3 and abs(c["estimates"]["k"] - 4) < 0.05
    assert c["identifiable"] and 0.5 < c["reduced_chi2"] < 2


def test_predictive_maintenance(run):
    t = np.linspace(0, 100, 51)
    lin = run(E, "predictive_maintenance", t=t.tolist(), health_indicator=(1 - 0.004 * t).tolist(), failure_threshold=0.5,
              models=["linear"]).outputs
    assert abs(lin["rul"] - 25) < 0.1
    rng = np.random.default_rng(0)
    t = np.linspace(0, 80, 81)
    h = 1 - 0.01 * np.exp(0.04 * t) + 0.002 * rng.normal(size=t.size)
    o = run(E, "predictive_maintenance", seed=1, t=t.tolist(), health_indicator=h.tolist(), failure_threshold=0.5, n_bootstrap=200).outputs
    true_rul = np.log(50) / 0.04 - 80
    assert o["best_model"] == "exponential" and abs(o["rul"] - true_rul) < 3
    assert o["rul_interval"][0] <= true_rul <= o["rul_interval"][1]


def test_scenarios_and_versioning(run):
    sc = run(E, "scenario_analysis", twin=TWIN, horizon=20,
             scenarios=[{"name": "base"}, {"name": "resonant", "parameters": {"c": 0.0}, "inputs": {"u": "3*sin(2*t)"}}]).outputs
    res = {r["name"]: r for r in sc["scenarios"]}
    assert res["base"]["first_violation_time"] is None and res["resonant"]["first_violation_time"] is not None
    v = run(E, "twin_version", twin=TWIN, other={**TWIN, "version": "1.1.0", "parameters": {"k": 5.0, "c": 0.4, "m": 1.0}}).outputs
    assert not v["same_content"] and {"path": "parameters.k", "change": "modified", "old": 4.0, "new": 5.0} in v["diff"]
    v2 = run(E, "twin_version", twin=TWIN, other={**TWIN, "version": "9", "metadata": {"owner": "x"}}).outputs
    assert v2["same_content"] and v2["observability_at_initial_state"]["rank"] == 2


def test_invalid_definitions(run):
    bad = {**TWIN, "equations": {"x": "v", "v": "__import__('os')"}}
    assert run(E, "twin_version", expect_success=False, twin=bad).status.value == "failed"
    missing = {**TWIN, "equations": {"x": "v"}}
    assert run(E, "twin_version", expect_success=False, twin=missing).status.value == "failed"
    r = run(E, "assimilate", expect_success=False, twin=TWIN, t=[0, 1], measurements={"temp": [1, 2]})
    assert "unknown sensors" in r.errors[0]
