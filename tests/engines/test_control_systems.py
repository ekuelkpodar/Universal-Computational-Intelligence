import numpy as np
import pytest
from ucip.engines.control_systems import routh_table

E = "control_systems"
PLANT = {"num": [1], "den": [1, 2, 1]}


def test_benchmark_pid_closed_loop(run):
    r = run(E, "pid_simulation", plant=PLANT, kp=2.0, ki=1.0, kd=0.5, t_final=30)
    o = r.outputs
    assert o["stable"] and all(pp["real"] < 0 for pp in o["closed_loop_poles"])
    assert abs(o["steady_state_error"]) < 1e-9 and o["metrics"]["final_sample_error"] < 1e-3
    assert r.validation.state.value == "passed"
    # proportional only: steady-state error 1/(1+Kp)
    p = run(E, "pid_simulation", plant=PLANT, kp=4.0, t_final=30).outputs
    assert abs(p["steady_state_error"] - 1 / 5) < 1e-9


def test_benchmark_lqr_double_integrator(run):
    A, B = [[0, 1], [0, 0]], [[0], [1]]
    r = run(E, "lqr", A=A, B=B, Q=[[1, 0], [0, 1]], R=[[1]], x0=[1, 0])
    o = r.outputs
    assert np.allclose(o["K"], [[1, np.sqrt(3)]], atol=1e-8)
    assert o["stable"] and o["riccati_difference"] < 1e-8 and o["gain_difference"] < 1e-8
    assert abs(np.array(o["x"])[-1]).max() < 1e-2
    d = run(E, "lqr", A=[[1, 0.1], [0, 1]], B=[[0.005], [0.1]], Q=[[1, 0], [0, 1]], R=[[1]], dt=0.1).outputs
    assert d["stable"] and d["discrete"] and d["riccati_difference"] < 1e-8


def test_lti_model_and_routh(run):
    o = run(E, "lti_model", system=PLANT, discretize_dt=0.1).outputs
    assert o["stable"] and o["n_states"] == 2 and abs(o["dc_gain"] - 1) < 1e-12
    assert all(abs(p["real"] + 1) < 1e-6 for p in o["poles"]) and o["discretized"]["stable"]
    ss = run(E, "lti_model", system={"A": [[0, 1], [2, -1]], "B": [[0], [1]], "C": [[1, 0]]}).outputs
    assert ss["stable"] is False and ss["transfer_function"]["den"] == [1.0, 1.0, -2.0]
    # (s+1)(s-2)(s+3)(s-4): two RHP roots
    coeffs = np.poly([-1, 2, -3, 4]).tolist()
    r = run(E, "routh_hurwitz", coefficients=coeffs).outputs
    assert r["sign_changes"] == 2 and not r["stable"] and r["rhp_roots_numerical"] == 2
    assert run(E, "routh_hurwitz", coefficients=[1, 6, 11, 6]).outputs["stable"]
    T, changes, notes = routh_table([1, 0, 1, 0, 0][:4])  # s^3 + s: imaginary-axis roots -> zero row
    assert notes and changes == 0


def test_time_and_frequency_response(run):
    st = run(E, "time_response", system={"num": [1], "den": [1, 0.6, 1]}, t_final=40, n_points=4000).outputs
    zeta = 0.3
    assert abs(st["metrics"]["overshoot_pct"] - 100 * np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))) < 0.2
    fo = run(E, "time_response", system={"num": [1], "den": [1, 1]}, kind="forced", input_expression="1", t_final=5).outputs
    assert abs(fo["y"][-1] - (1 - np.exp(-5))) < 1e-3
    # G = 10 / (s (s+1)^2): GM = 2/10*... phase crossover at w = 1, |G| = 5 -> GM = 0.2
    fr = run(E, "frequency_response", system={"num": [10], "den": [1, 2, 1, 0]}).outputs
    assert abs(fr["gain_margin"] - 0.2) < 1e-6 and abs(fr["phase_crossover_frequency"] - 1) < 1e-6


def test_controllability_and_norms(run):
    o = run(E, "controllability_observability", system={"A": [[-1, 0], [0, -2]], "B": [[1], [0]], "C": [[1, 1]]}).outputs
    assert o["controllability_rank"] == 1 and not o["controllable"] and o["observable"] and o["stabilizable"]
    # G = 1/(s+1): Hinf = 1, H2 = 1/sqrt(2)
    n = run(E, "system_norms", system={"num": [1], "den": [1, 1]}).outputs
    assert abs(n["hinf_norm"] - 1) < 1e-6 and abs(n["h2_norm"] - 1 / np.sqrt(2)) < 1e-9
    # resonant: 1/(s^2 + 0.2 s + 1) peak = 1/(2 zeta sqrt(1-zeta^2)), zeta = 0.1
    n = run(E, "system_norms", system={"num": [1], "den": [1, 0.2, 1]}).outputs
    assert abs(n["hinf_norm"] - 1 / (2 * 0.1 * np.sqrt(1 - 0.01))) < 1e-5


def test_pid_tuning(run):
    plant = {"num": [1], "den": [1, 3, 3, 1]}  # 1/(s+1)^3: Ku = 8, wu = sqrt(3)
    zn = run(E, "pid_tuning", plant=plant, method="ziegler_nichols").outputs
    assert abs(zn["ultimate_gain"] - 8) < 1e-6 and abs(zn["kp"] - 4.8) < 1e-6 and zn["stable"]
    opt = run(E, "pid_tuning", plant=plant, method="optimize_ise", max_iter=150, t_final=20).outputs
    assert opt["stable"] and opt["ise_objective"] < 1.5
    bad = run(E, "pid_tuning", expect_success=False, plant=PLANT, method="ziegler_nichols")
    assert "not applicable" in bad.errors[0]


def test_mpc_constraints(run):
    r = run(E, "mpc", A=[[0, 1], [0, 0]], B=[[0], [1]], dt=0.1, Q=[[1, 0], [0, 0.1]], R=[[0.1]], x0=[5, 0],
            u_min=[-1], u_max=[1], horizon=30, steps=120)
    o = r.outputs
    assert o["feasible_all_steps"] and o["input_constraints_satisfied"]
    assert np.max(np.abs(o["u"])) <= 1 + 1e-5 and o["final_error"] < 0.05
    r = run(E, "mpc", A=[[1.0]], B=[[1.0]], Q=[[1]], R=[[0.01]], x0=[0], x_ref=[3], u_max=[0.5], horizon=5, steps=20)
    assert abs(r.outputs["final_state"][0] - 3) < 1e-3


def test_identification(run):
    rng = np.random.default_rng(1)
    N = 2000
    u = rng.normal(size=N)
    y = np.zeros(N)
    for k in range(2, N):
        y[k] = 1.5 * y[k - 1] - 0.7 * y[k - 2] + 0.5 * u[k - 1] + 0.25 * u[k - 2] + 0.01 * rng.normal()
    o = run(E, "arx_identification", u=u.tolist(), y=y.tolist(), na=2, nb=2, nk=1).outputs
    assert np.allclose(o["a"], [-1.5, 0.7], atol=5e-3) and np.allclose(o["b"], [0.5, 0.25], atol=5e-3)
    assert o["fit_simulation_validation_pct"] > 95 and o["stable"]
    t = np.linspace(0, 30, 600)
    K, tau, th = 2.0, 4.0, 1.5
    ys = np.where(t > th, K * (1 - np.exp(-(t - th) / tau)), 0) + 0.005 * rng.normal(size=t.size)
    f = run(E, "fopdt_identification", t=t.tolist(), y=ys.tolist()).outputs
    assert abs(f["K"] - K) < 0.02 and abs(f["tau"] - tau) < 0.1 and abs(f["theta"] - th) < 0.1


def test_lqg(run):
    o = run(E, "lqg", A=[[0, 1], [0, 0]], B=[[0], [1]], C=[[1, 0]], Q=[[1, 0], [0, 1]], R=[[1]],
            W=[[1, 0], [0, 1]], V=[[1]]).outputs
    assert o["stable"] and o["separation_error"] < 1e-8
    assert np.allclose(np.array(o["L"]).ravel(), [np.sqrt(3), 1], atol=1e-8)


def test_invalid_inputs(run):
    r = run(E, "lti_model", expect_success=False, system={"num": [1, 2, 3], "den": [1, 1]})
    assert "improper" in r.errors[0]
    r = run(E, "lqr", expect_success=False, A=[[0, 1], [0, 0]], B=[[0], [1]], Q=[[1, 0], [0, 1]], R=[[-1]])
    assert "positive definite" in r.errors[0]
    r = run(E, "time_response", expect_success=False, system=PLANT, kind="forced", input_expression="open('x')")
    assert r.status.value == "failed"


@pytest.mark.parametrize("a", [-2.0, 0.0, 1.0, 3.0])
def test_hinf_synthesis_scalar_optimum(run, a):
    # x' = a x + w1 + u, z = (x, u), y = x + w2. The coupling condition X_inf = gamma at the optimum gives
    # gamma^2 - 2 a gamma - 2 = 0, i.e. gamma_opt = a + sqrt(a^2 + 2) (sqrt 2 for an integrator).
    o = run("control_systems", "hinf_synthesis", A=[[a]], B1=[[1, 0]], B2=[[1]], C1=[[1], [0]], C2=[[1]],
            D12=[[0], [1]], D21=[[0, 1]]).outputs
    assert o["gamma_min"] == pytest.approx(a + np.sqrt(a * a + 2), rel=2e-6)
    cl = o["closed_loop"]
    assert cl["stable"] and cl["hinf_norm"] <= o["gamma"] * (1 + 1e-6)


def test_hinf_synthesis_two_state_and_validation(run):
    A = [[0, 1], [-1, -0.2]]  # lightly damped oscillator
    ok = run("control_systems", "hinf_synthesis", A=A, B1=[[0, 0], [1, 0]], B2=[[0], [1]], C1=[[1, 0], [0, 0]],
             C2=[[1, 0]], D12=[[0], [1]], D21=[[0, 1]]).outputs
    assert ok["closed_loop"]["stable"] and ok["closed_loop"]["hinf_norm"] <= ok["gamma"] * (1 + 1e-6)
    # an independent check of the Riccati solution: X_inf satisfies its equation at the reported gamma
    X, g = np.array(ok["X_inf"]), ok["gamma"]
    An, B1, B2, C1 = np.array(A), np.array([[0, 0], [1, 0]]), np.array([[0], [1]]), np.array([[1, 0], [0, 0]])
    res = An.T @ X + X @ An + X @ (B1 @ B1.T / g**2 - B2 @ B2.T) @ X + C1.T @ C1
    assert np.abs(res).max() < 1e-8
    bad = run("control_systems", "hinf_synthesis", expect_success=False, A=[[0]], B1=[[1, 0]], B2=[[1]],
              C1=[[1], [1]], C2=[[1]], D12=[[0], [1]], D21=[[0, 1]])
    assert "normalise" in bad.errors[0]


def test_lqr_newton_refinement_on_badly_scaled_care(run):
    # CAREX 2.6 (Petkov et al.) with eps = 1e4: the Schur solvers alone reach ~7 digits; refinement reaches ~15.
    eps = 1e4
    V = np.eye(3) - 2 / 3 * np.ones((3, 3))
    A = V @ np.diag([eps, 2 * eps, 3 * eps]) @ V
    Q = V @ np.diag([1 / eps, 1, eps]) @ V
    X = V @ np.diag([eps**2 + np.sqrt(eps**4 + 1), 2 * eps**2 + np.sqrt(4 * eps**4 + eps),
                     3 * eps**2 + eps * np.sqrt(9 * eps**2 + 1)]) @ V
    args = dict(A=A.tolist(), B=np.eye(3).tolist(), Q=Q.tolist(), R=(eps * np.eye(3)).tolist())
    o = run(E, "lqr", **args).outputs
    err = np.linalg.norm(np.asarray(o["S"]) - X) / np.linalg.norm(X)
    assert err < 1e-13 and o["newton_refinement_steps"]["python_control"] >= 1
    assert o["riccati_relative_residual"] < o["riccati_relative_residual_unrefined"]
    raw = run(E, "lqr", refine=False, **args).outputs
    assert raw["newton_refinement_steps"] == {"python_control": 0, "scipy": 0}
    assert np.linalg.norm(np.asarray(raw["S"]) - X) / np.linalg.norm(X) > 1e-10


def test_lqg_rejects_inconsistent_dimensions(run):
    base = dict(A=[[0, 1], [0, 0]], B=[[0], [1]], C=[[1, 0]], Q=[[1, 0], [0, 1]], R=[[1]], W=[[1, 0], [0, 1]], V=[[1]])
    assert run("control_systems", "lqg", **base).outputs["stable"] is True
    bad = run("control_systems", "lqg", expect_success=False, **{**base, "B": [[0]]})
    assert bad.status.value == "failed" and "B is 1x1, expected 2x1" in bad.errors[0]
