import numpy as np


def test_harmonic_oscillator_matches_analytic(run):
    w = 2.0
    r = run("numerical", "ode_solve", equations={"x": "v", "v": "-w^2*x"}, initial_conditions={"x": 1.0, "v": 0.0},
            parameters={"w": w}, t_span=[0, 10], method="DOP853", rtol=1e-10, atol=1e-12)
    t = np.array(r.outputs["t"])
    assert np.max(np.abs(np.array(r.outputs["y"]["x"]) - np.cos(w * t))) < 1e-7
    assert r.validation.state.value == "passed"
    assert r.provenance.input_hash and r.visualizations


def test_heat_equation_against_analytic(run):
    a = 0.1
    r = run("numerical", "heat_equation_1d", diffusivity=a, nx=101, t_final=0.5, dt=0.001,
            analytic=f"exp(-pi^2*{a}*t)*sin(pi*x)")
    assert r.outputs["max_abs_error_vs_analytic"] < 1e-3


def test_quad_root_and_convergence(run):
    assert abs(run("numerical", "quad", expression="exp(-x^2)", lower=-10, upper=10).outputs["value"] - np.sqrt(np.pi)) < 1e-9
    assert abs(run("numerical", "root_find", equations=["x^2 - 2"], variables=["x"], bracket=[0, 2]).outputs["solution"]["x"] - np.sqrt(2)) < 1e-10
    sys2 = run("numerical", "root_find", equations=["x + y - 3", "x - y - 1"], variables=["x", "y"]).outputs["solution"]
    assert abs(sys2["x"] - 2) < 1e-8 and abs(sys2["y"] - 1) < 1e-8
    c = run("numerical", "convergence_study", equations={"y": "-y"}, initial_conditions={"y": 1.0}, t_span=[0, 1], scheme="rk4")
    assert abs(c.outputs["observed_order"] - 4) < 0.3


def test_linear_solvers_and_bvp(run):
    A = [[4, 1, 0], [1, 3, 1], [0, 1, 2]]
    b = [1, 2, 3]
    exact = np.linalg.solve(A, b)
    for m in ["direct", "cg", "gmres"]:
        assert np.allclose(run("numerical", "linear_solve", A=A, b=b, method=m).outputs["x"], exact, atol=1e-8)
    # y'' = -y, y(0)=0, y(pi/2)=1 -> y = sin(x)
    r = run("numerical", "bvp_solve", equations={"y": "z", "z": "-y"}, variables=["y", "z"],
            boundary=["ya_y", "yb_y - 1"], x_span=[0, 1.5707963267948966])
    x = np.array(r.outputs["x"])
    assert np.max(np.abs(np.array(r.outputs["y"]["y"]) - np.sin(x))) < 1e-4


def test_unsafe_expression_rejected(run):
    r = run("numerical", "quad", expect_success=False, expression="__import__('os').system('true')", lower=0, upper=1)
    assert r.status.value == "failed" and "not allowed" in r.errors[0]
