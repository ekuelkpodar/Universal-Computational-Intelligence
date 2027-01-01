import numpy as np
import pytest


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


@pytest.mark.parametrize("element, l2_order, h1_order", [("P1", 2, 1), ("P2", 3, 2)])
def test_finite_element_manufactured_solution_orders(run, element, l2_order, h1_order):
    import sympy as sp

    x, y = sp.symbols("x y", real=True)
    k, c = 1 + x**2, sp.Integer(1)
    u = sp.sin(sp.pi * x) * sp.sin(sp.pi * y) * sp.exp(x)  # zero on the unit-square boundary
    f = sp.simplify(-sp.diff(k * sp.diff(u, x), x) - sp.diff(k * sp.diff(u, y), y) + c * u)
    o = run("numerical", "finite_element", k=str(k), c=str(c), f=str(f), exact=str(u), element=element, n=8,
            convergence_levels=3).outputs
    assert abs(o["observed_order_l2_error"][-1] - l2_order) < 0.1
    assert abs(o["observed_order_h1_seminorm_error"][-1] - h1_order) < 0.1
    errs = [r["l2_error"] for r in o["runs"]]
    assert all(a > b for a, b in zip(errs, errs[1:], strict=False))


def test_finite_element_maximum_principle_and_validation(run):
    # f = 0, c >= 0: the solution lies between the extremes of the boundary data (here 2 and 4 on the unit square)
    o = run("numerical", "finite_element", k="1+x", c="1", g="x^2-y^2+3", element="P2", n=16).outputs
    assert 2 - 1e-9 <= o["u_min"] and o["u_max"] <= 4 + 1e-9
    bad = run("numerical", "finite_element", expect_success=False, k="x-0.5")
    assert "k > 0" in bad.errors[0]
    assert run("numerical", "finite_element", expect_success=False, f="__import__('os')").status.value == "failed"


def test_ode_solver_failure_is_reported_not_raised(run):
    # y' = y^2, y(0) = 1 blows up at t = 1: the solver stops early and the run reports it.
    r = run("numerical", "ode_solve", equations={"y": "y^2"}, initial_conditions={"y": 1.0}, t_span=[0, 2], method="RK45",
            n_points=5)
    checks = {c["name"]: c["passed"] for c in r.validation.checks}
    assert r.outputs["success"] is False and checks["solver_success"] is False
    assert len(r.outputs["y"]["y"]) == len(r.outputs["t"])


def test_ode_global_error_check(run):
    # Exponential decay: the estimate from a 100x tighter re-solve tracks the true error to within its order.
    import numpy as np

    r = run("numerical", "ode_solve", equations={"y": "-y"}, initial_conditions={"y": 1.0}, t_span=[0, 5], rtol=1e-4,
            atol=1e-8, n_points=11, global_error_check=True)
    est = r.outputs["global_error_estimate"]["max_abs"]
    true = float(np.max(np.abs(np.asarray(r.outputs["y"]["y"]) - np.exp(-np.asarray(r.outputs["t"])))))
    assert 0.3 * true <= est <= 3 * true
    assert {c["name"]: c["passed"] for c in r.validation.checks}["global_error_within_tolerance"]


def test_ode_t_eval_reports_exactly_the_requested_irregular_times(run):
    times = [0.0, 0.3, 1.7, 2.0, 4.5]
    r = run("numerical", "ode_solve", equations={"y": "-y"}, initial_conditions={"y": 1.0}, t_span=[0, 4.5],
            t_eval=times, rtol=1e-10, atol=1e-12)
    assert r.outputs["t"] == times
    assert np.allclose(r.outputs["y"]["y"], np.exp(-np.asarray(times)), atol=1e-8)


@pytest.mark.parametrize("bad", [[0.0, 2.0, 1.0], [0.0, 1.0, 9.0]])
def test_ode_t_eval_must_be_monotone_and_inside_span(run, bad):
    r = run("numerical", "ode_solve", equations={"y": "-y"}, initial_conditions={"y": 1.0}, t_span=[0, 2], t_eval=bad,
            expect_success=False)
    assert r.status.value == "failed"


def test_ode_divergence_bound_stops_blow_up_quickly(run):
    # LSODA without a bound does not return on y' = y^2 past the singularity at t = 1 (measured: > 60 s)
    import time

    t0 = time.perf_counter()
    r = run("numerical", "ode_solve", equations={"y": "y^2"}, initial_conditions={"y": 1.0}, t_span=[0, 3],
            t_eval=[0.0, 0.5, 2.0, 3.0], method="LSODA", divergence_bound=1e8)
    assert time.perf_counter() - t0 < 10
    assert r.outputs["success"] is False and r.outputs["diverged"] is True
    assert "divergence_bound" in r.outputs["message"]
    assert r.outputs["t"] == [0.0, 0.5]  # never reports times beyond the stopping point
