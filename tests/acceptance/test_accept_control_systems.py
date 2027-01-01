"""Acceptance tests for control systems (simulation only): analytical vs simulated closed-loop responses under bounded
disturbances and actuator saturation."""

import numpy as np
import pytest
from scipy import linalg

E = "control_systems"


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="P control of G = 1/(s+1): y(t) = kp/(1+kp) (1 - exp(-(1+kp) t)), u = kp (1 - y); "
                                  "PI loop vs scipy.signal.step of the closed-loop transfer function")
def test_closed_loop_step_matches_analytical_solution(run):
    signal = pytest.importorskip("scipy.signal")
    plant = {"num": [1], "den": [1, 1]}
    for kp in (0.5, 3.0, 10.0):
        o = run(E, "pid_simulation", plant=plant, kp=kp, t_final=5, n_points=501).outputs
        t, y, u = np.array(o["t"]), np.array(o["y"]), np.array(o["u"])
        ya = kp / (1 + kp) * (1 - np.exp(-(1 + kp) * t))
        assert np.abs(y - ya).max() < 1e-9
        assert np.abs(u - kp * (1 - ya)).max() < 1e-8
        assert o["steady_state_error"] == pytest.approx(1 / (1 + kp), abs=1e-12)
        assert o["closed_loop_poles"][0]["real"] == pytest.approx(-(1 + kp), abs=1e-9)
        # first order, a = 1+kp: no overshoot, 10-90% rise time ln(9)/a, 2% settling time ln(50)/a (grid dt = 0.01)
        assert o["metrics"]["overshoot_pct"] == pytest.approx(0, abs=1e-6)
        assert o["metrics"]["rise_time"] == pytest.approx(np.log(9) / (1 + kp), abs=0.011)
        assert o["metrics"]["settling_time"] == pytest.approx(np.log(50) / (1 + kp), abs=0.011)
    # PI: T(s) = (kp s + ki) / (s^2 + (1+kp) s + ki), independent step via scipy.signal
    kp, ki = 2.0, 3.0
    o = run(E, "pid_simulation", plant=plant, kp=kp, ki=ki, t_final=10, n_points=1001).outputs
    _, ys = signal.step(signal.lti([kp, ki], [1, 1 + kp, ki]), T=np.array(o["t"]))
    assert np.abs(np.array(o["y"]) - ys).max() < 1e-6
    assert abs(o["steady_state_error"]) < 1e-12


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="disturbance-to-output loop 1/(s+1+kp): closed-form sinusoidal response, L1-norm bound "
                                  "sup|y| <= ||g||_1 sup|d| = sup|d|/(1+kp), steady-state gain = |G(j w)|")
def test_bounded_disturbance_response_and_bounds(run):
    kp = 3.0  # input disturbance d on 1/(s+1) under P control: Y/D = 1/(s + 4)
    a = 1 + kp
    sys_d = {"num": [1], "den": [1, a]}
    # sinusoidal disturbance: y = (a sin wt - w cos wt + w e^{-a t}) / (a^2 + w^2)
    w = 2.0
    o = run(E, "time_response", system=sys_d, kind="forced", input_expression="sin(2*t)", t_final=10, n_points=2001).outputs
    t, y = np.array(o["t"]), np.array(o["y"])
    ya = (a * np.sin(w * t) - w * np.cos(w * t) + w * np.exp(-a * t)) / (a**2 + w**2)
    assert np.abs(y - ya).max() < 1e-4  # grid ZOH/linear interpolation error, dt = 5 ms
    fr = run(E, "frequency_response", system=sys_d, omega_min=0.1, omega_max=100, n_points=2000).outputs
    mag = np.interp(w, fr["omega"], fr["magnitude"])
    assert mag == pytest.approx(1 / np.hypot(a, w), rel=1e-3)
    assert np.abs(y[t > 5]).max() == pytest.approx(mag, rel=2e-3)
    # arbitrary bounded disturbance |d| <= 1: impulse response e^{-a t} has L1 norm 1/a
    rng = np.random.default_rng(5)
    d = np.clip(rng.normal(0, 2, 2001), -1, 1)
    o = run(E, "time_response", system=sys_d, kind="forced", input_values=d.tolist(), t_final=20, n_points=2001).outputs
    assert np.abs(o["y"]).max() <= 1 / a + 1e-9
    worst = run(E, "time_response", system=sys_d, kind="forced", input_expression="1", t_final=20, n_points=2001).outputs
    assert worst["y"][-1] == pytest.approx(1 / a, abs=1e-9)  # the bound is attained by a constant disturbance
    n = run(E, "system_norms", system=sys_d).outputs
    assert n["hinf_norm"] == pytest.approx(1 / a, rel=1e-6)


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="MPC on the ZOH double integrator with |u| <= 1 and a constant velocity disturbance: "
                                  "trajectory re-simulated from the applied inputs, ZOH matrices in closed form, steady "
                                  "offset x* = (I - A + B K)^-1 d with K the DARE (LQR) gain from scipy")
def test_mpc_saturation_and_disturbance_offset(run):
    dt = 0.1
    Q, R = np.diag([1.0, 0.1]), np.array([[0.1]])
    d = np.array([0.0, 0.02])
    r = run(E, "mpc", A=[[0, 1], [0, 0]], B=[[0], [1]], dt=dt, Q=Q.tolist(), R=R.tolist(), x0=[5, 0], u_min=[-1],
            u_max=[1], horizon=20, steps=150, disturbance=d.tolist())
    o = r.outputs
    A = np.array([[1, dt], [0, 1]])
    B = np.array([[dt**2 / 2], [dt]])
    assert np.allclose(o["A_discrete"], A, atol=1e-12) and np.allclose(o["B_discrete"], B, atol=1e-12)
    X, U = np.array(o["x"]), np.array(o["u"])
    assert o["feasible_all_steps"] and U.shape == (150, 1)
    assert np.all(np.abs(U) <= 1 + 1e-6) and U[0, 0] == pytest.approx(-1, abs=1e-5)  # saturation is active
    sim = [np.array([5.0, 0.0])]
    for u in U:
        sim.append(A @ sim[-1] + B[:, 0] * u[0] + d)
    assert np.abs(np.array(sim) - X).max() < 1e-9
    # near the target the constraints are inactive: the MPC law with DARE terminal cost equals LQR, u = -K x
    P = linalg.solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    x_star = np.linalg.solve(np.eye(2) - A + B @ K, d)
    assert np.allclose(X[-1], x_star, atol=1e-4)
    assert U[-1, 0] == pytest.approx(-0.02 / dt, abs=1e-4)  # the input cancels the disturbance: B u = -d (velocity row)
    assert r.validation.state.value == "passed"


@pytest.mark.acceptance(engine=E, kind="edge",
                        reference="unstable closed loop (kp < 1 on 1/(s-1)) flagged by a failed closed_loop_stable check "
                                  "and no transient metrics; infeasible MPC flagged; discrete plant rejected for PID")
def test_unstable_infeasible_and_invalid_loops_are_flagged(run):
    r = run(E, "pid_simulation", plant={"num": [1], "den": [1, -1]}, kp=0.5, t_final=5)
    chk = {c["name"]: c for c in r.validation.checks}
    assert chk["closed_loop_stable"]["passed"] is False and r.validation.state.value == "failed"
    assert r.outputs["stable"] is False and "metrics" not in r.outputs
    assert r.outputs["closed_loop_poles"][0]["real"] == pytest.approx(0.5, abs=1e-9)  # s - 1 + kp = 0
    s = run(E, "pid_simulation", plant={"num": [1], "den": [1, -1]}, kp=2.0, t_final=5).outputs
    assert s["stable"] and s["steady_state_error"] == pytest.approx(1 - 2 / (2 - 1), abs=1e-9)  # T(0) = kp/(kp-1)
    t = run(E, "time_response", system={"num": [1], "den": [1, -1]}, t_final=5)
    assert any("not asymptotically stable" in w for w in t.warnings) and "metrics" not in t.outputs
    # x0 = 10 with x <= 5 and |u| <= 1 cannot be reached in one step: infeasible from the start
    m = run(E, "mpc", A=[[1.0]], B=[[1.0]], Q=[[1]], R=[[1]], x0=[10], u_min=[-1], u_max=[1], x_max=[5], horizon=5, steps=5)
    assert m.outputs["feasible_all_steps"] is False and m.outputs["solver_status"][-1] == "infeasible"
    assert {c["name"]: c["passed"] for c in m.validation.checks}["recursively_feasible"] is False
    bad = run(E, "pid_simulation", expect_success=False, plant={"num": [1], "den": [1, -0.5], "dt": 0.1}, kp=1.0)
    assert "continuous-time plant" in bad.errors[0]


@pytest.mark.acceptance(engine="control_systems", kind="reference",
                        reference="with limits too wide to bind, the time-stepped loop (ZOH plant, Euler PID) must "
                                  "converge to the linear closed-loop step response at first order in dt; with a "
                                  "binding limit, integrator windup without anti-windup gives the largest overshoot "
                                  "and conditional integration the smallest (Astrom & Hagglund); the control never "
                                  "leaves the limits; an integral controller rejects an input-disturbance step")
def test_actuator_saturation_and_anti_windup(run):
    base = dict(plant={"num": [1], "den": [1, 3, 3, 1]}, kp=2.0, ki=1.0, kd=0.5, t_final=30)
    diffs = []
    for n_points in (1500, 3000, 6000):
        lin = run("control_systems", "pid_simulation", n_points=n_points, **base).outputs
        wide = run("control_systems", "pid_simulation", n_points=n_points, u_min=-1e9, u_max=1e9, **base).outputs
        assert wide["saturated_fraction"] == 0.0
        diffs.append(float(np.max(np.abs(np.asarray(lin["y"]) - np.asarray(wide["y"])))))
    assert diffs[-1] < 2e-3
    order = np.log2(diffs[0] / diffs[1]), np.log2(diffs[1] / diffs[2])
    assert all(0.9 < o < 1.1 for o in order), (diffs, order)  # first order in dt

    res = {}
    for aw in ("none", "clamping", "back_calculation"):
        r = run("control_systems", "pid_simulation", n_points=3000, u_min=-1.2, u_max=1.2, anti_windup=aw, **base)
        o = r.outputs
        u = np.asarray(o["u"])
        assert u.min() >= -1.2 - 1e-12 and u.max() <= 1.2 + 1e-12
        assert {c["name"]: c["passed"] for c in r.validation.checks}["control_within_limits"]
        assert o["saturated_fraction"] > 0 and any("saturated" in w for w in r.warnings)
        assert o["final_sample_error"] < 1e-3  # still settles (integral action)
        res[aw] = o
    ov = {k: v["metrics"]["overshoot_pct"] for k, v in res.items()}
    assert ov["none"] > ov["back_calculation"] > ov["clamping"], ov
    assert max(res["none"]["integrator"]) > max(res["clamping"]["integrator"])  # the windup itself
    assert max(np.asarray(res["none"]["u_unsaturated"])) > 1.2

    d = run("control_systems", "pid_simulation", n_points=3000, disturbance={"time": 15, "magnitude": 0.5}, **base)
    y = np.asarray(d.outputs["y"])
    t = np.asarray(d.outputs["t"])
    assert y[(t > 15) & (t < 20)].max() > 1.05 and d.outputs["final_sample_error"] < 1e-3  # deviates, then rejected

    for bad, why in (({"u_min": 1.0, "u_max": 0.0}, "below u_max"),
                     ({"u_max": 1.0, "plant": {"num": [1, 0], "den": [1, 1]}}, "strictly proper"),
                     ({"disturbance": {"time": 1.0, "size": 2.0}}, "'time' and 'magnitude'")):
        r = run("control_systems", "pid_simulation", expect_success=False, **{**base, **bad})
        assert r.status.value == "failed" and why in r.errors[0], r.errors
