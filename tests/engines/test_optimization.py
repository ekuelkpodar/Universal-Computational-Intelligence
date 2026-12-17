import numpy as np
import pytest

LP_VARS = [{"name": "x"}, {"name": "y"}]


def test_lp_benchmark_known_optimum(run):
    r = run("optimization", "linear_program", variables=LP_VARS, objective="3*x + 5*y", sense="maximize",
            constraints=["x <= 4", "2*y <= 12", "3*x + 2*y <= 18"])
    o = r.outputs
    assert o["status"] == "optimal" and abs(o["objective"] - 36) < 1e-8
    assert abs(o["solution"]["x"] - 2) < 1e-8 and abs(o["solution"]["y"] - 6) < 1e-8
    # shadow prices of the textbook (Hillier-Lieberman) problem: 0, 1.5, 1
    assert np.allclose(o["duals_ub"], [0, 1.5, 1], atol=1e-8)
    assert o["feasible"] and r.validation.state.value == "passed"
    # matrix form gives the same answer
    m = run("optimization", "linear_program", c=[3, 5], A_ub=[[1, 0], [0, 2], [3, 2]], b_ub=[4, 12, 18], sense="maximize")
    assert abs(m.outputs["objective"] - 36) < 1e-8


def test_milp_and_infeasible(run):
    r = run("optimization", "linear_program", variables=[{"name": "x", "integer": True}, {"name": "y", "integer": True}],
            objective="x + y", sense="maximize", constraints=["2*x + 2*y <= 7"])
    assert r.outputs["problem_type"] == "MILP" and abs(r.outputs["objective"] - 3) < 1e-9
    assert r.outputs["optimality_gap"] is not None and r.outputs["optimality_gap"] <= 1e-6
    inf = run("optimization", "linear_program", variables=LP_VARS, objective="x", constraints=["x + y <= -1"])
    assert inf.outputs["status"] == "infeasible" and inf.outputs["feasible"] is False


def test_nonlinear_rejected_by_lp(run):
    r = run("optimization", "linear_program", expect_success=False, variables=LP_VARS, objective="x*y", constraints=[])
    assert r.status.value == "failed" and "not linear" in r.errors[0]


def test_cp_sat_and_enumeration(run):
    vars_ = [{"name": n, "lower": 0, "upper": 2} for n in "abc"]
    r = run("optimization", "constraint_programming", variables=vars_, all_different=[["a", "b", "c"]],
            enumerate_solutions=True)
    assert r.outputs["n_solutions"] == 6 and r.outputs["enumeration_complete"]
    r2 = run("optimization", "constraint_programming", variables=[{"name": "x", "lower": 0, "upper": 10},
             {"name": "y", "lower": 0, "upper": 10}], constraints=["x + y <= 7", "x - y >= 1"], objective="2*x + 3*y",
             sense="maximize")
    assert r2.outputs["status"] == "optimal" and r2.outputs["objective"] == 17  # x=4, y=3


def test_convex_qp_and_non_dcp_rejected(run):
    r = run("optimization", "convex_program", variables=[{"name": "x"}, {"name": "y"}],
            objective="(x-1)^2 + (y-2)^2", constraints=["x + y <= 1"])
    s = r.outputs["solution"]
    assert abs(s["x"] - 0) < 1e-5 and abs(s["y"] - 1) < 1e-5 and abs(r.outputs["objective"] - 2) < 1e-5
    bad = run("optimization", "convex_program", expect_success=False, variables=[{"name": "x"}], objective="-x^2")
    assert "DCP" in bad.errors[0]


def test_nonlinear_and_global(run):
    r = run("optimization", "nonlinear_minimize", variables=[{"name": "x", "initial": -1.2}, {"name": "y", "initial": 1}],
            objective="(1-x)^2 + 100*(y-x^2)^2", method="SLSQP", max_iter=2000)
    assert abs(r.outputs["solution"]["x"] - 1) < 1e-3
    c = run("optimization", "nonlinear_minimize", variables=[{"name": "x"}, {"name": "y"}], objective="x^2 + y^2",
            constraints=["x + y = 1"])
    assert abs(c.outputs["solution"]["x"] - 0.5) < 1e-6 and c.outputs["max_constraint_violation"] < 1e-8
    vars_ = [{"name": "x", "lower": -5.12, "upper": 5.12}, {"name": "y", "lower": -5.12, "upper": 5.12}]
    rast = "20 + x^2 - 10*cos(2*pi*x) + y^2 - 10*cos(2*pi*y)"
    for m in ["differential_evolution", "dual_annealing"]:
        g = run("optimization", "global_optimize", variables=vars_, objective=rast, method=m)
        assert g.outputs["objective"] < 1e-6, m


def test_tsp_exact_vs_ortools(run):
    rng = np.random.default_rng(1)
    pts = rng.random((9, 2)).tolist()
    ex = run("optimization", "tsp", coordinates=pts, method="exact_dp")
    ot = run("optimization", "tsp", coordinates=pts, method="ortools", time_limit_s=1)
    assert ex.outputs["proven_optimal"] and ot.outputs["length"] >= ex.outputs["length"] - 1e-9
    assert ot.outputs["length"] < ex.outputs["length"] * 1.05
    # square: optimal tour = perimeter 4
    sq = run("optimization", "tsp", coordinates=[[0, 0], [1, 1], [1, 0], [0, 1]])
    assert abs(sq.outputs["length"] - 4) < 1e-12


def test_knapsack_dp_matches_milp(run):
    v, w = [60, 100, 120], [10, 20, 30]
    a = run("optimization", "knapsack", values=v, weights=w, capacity=50, method="dp")
    b = run("optimization", "knapsack", values=v, weights=w, capacity=50, method="milp")
    assert a.outputs["total_value"] == 220 and b.outputs["total_value"] == 220 and a.outputs["selected"] == [1, 2]


def test_multiobjective_schaffer(run):
    vars_ = [{"name": "x", "lower": -5, "upper": 5}]
    r = run("optimization", "multiobjective", variables=vars_, objectives=["x^2", "(x-2)^2"], population=40, generations=60)
    xs = np.array([s["x"] for s in r.outputs["pareto_set"]])
    assert np.all((xs > -1e-3) & (xs < 2 + 1e-3)) and r.outputs["n_pareto_points"] > 10
    # exact HV with ref (4,4): 16 - int_0^4 (2 - sqrt(u))^2 du = 16 - 8/3
    r2 = run("optimization", "multiobjective", variables=vars_, objectives=["x^2", "(x-2)^2"], population=100,
             generations=100, reference_point=[4, 4])
    assert abs(r2.outputs["hypervolume"] - (16 - 8 / 3)) < 0.1
    eps = run("optimization", "multiobjective", variables=vars_, objectives=["x^2", "(x-2)^2"], method="epsilon_constraint",
              n_points=11)
    assert eps.outputs["n_pareto_points"] >= 9
    # same seed -> same front
    r3 = run("optimization", "multiobjective", variables=vars_, objectives=["x^2", "(x-2)^2"], population=40, generations=60)
    assert r3.outputs["pareto_front"] == r.outputs["pareto_front"]


def test_bayesian_and_ga(run):
    vars_ = [{"name": "x", "lower": -2, "upper": 2}]
    bo = run("optimization", "bayesian_optimization", variables=vars_, objective="(x-0.7)^2 + 0.1*sin(5*x)",
             n_initial=5, n_iter=12)
    xs = np.linspace(-2, 2, 40001)
    ys = (xs - 0.7) ** 2 + 0.1 * np.sin(5 * xs)
    assert bo.outputs["best_objective"] - ys.min() < 5e-3 and bo.outputs["n_evaluations"] == 17
    bo2 = run("optimization", "bayesian_optimization", variables=vars_, objective="(x-0.7)^2 + 0.1*sin(5*x)",
              n_initial=5, n_iter=12)
    assert bo2.outputs["best_objective"] == bo.outputs["best_objective"]
    ga = run("optimization", "genetic_algorithm", variables=[{"name": "x", "lower": -5, "upper": 5},
             {"name": "y", "lower": -5, "upper": 5}], objective="(x-1)^2 + (y+2)^2", constraints=["x + y >= 0"])
    s = ga.outputs["solution"]
    # constrained optimum: projection of (1,-2) onto x+y>=0 -> (1.5, -1.5)
    assert abs(s["x"] - 1.5) < 0.1 and abs(s["y"] + 1.5) < 0.1


def test_robust_lp_and_saa(run):
    r = run("optimization", "robust_lp", c=[1, 1], A=[[-1, -1]], b=[-10], A_deviation=[[0.1, 0.1]], sense="minimize")
    o = r.outputs
    assert abs(o["nominal_objective"] - 10) < 1e-8 and abs(o["robust_objective"] - 10 / 0.9) < 1e-6
    assert o["robust_under_uncertainty"]["monte_carlo_feasibility_rate"] == 1.0
    assert o["nominal_under_uncertainty"]["monte_carlo_feasibility_rate"] < 0.9
    # newsvendor: cost c=1, price p=3, D ~ U(0,100) -> x* = 100 * (p-c)/p = 66.67
    s = run("optimization", "stochastic_saa", variables=[{"name": "q", "lower": 0, "upper": 100}],
            objective="q - 3*Min(q, D)", random_variables={"D": {"dist": "uniform", "params": {"low": 0, "high": 100}}},
            n_samples=5000)
    assert abs(s.outputs["solution"]["q"] - 200 / 3) < 3


def test_job_shop_assignment_flow(run):
    jobs = [[[0, 3], [1, 2], [2, 2]], [[0, 2], [2, 1], [1, 4]], [[1, 4], [2, 3]]]
    js = run("optimization", "job_shop_scheduling", jobs=jobs)
    assert js.outputs["makespan"] == 11 and js.outputs["status"] == "optimal"
    a = run("optimization", "resource_allocation", cost=[[4, 1, 3], [2, 0, 5], [3, 2, 2]])
    assert a.outputs["total"] == 5
    edges = [["s", "a", 10], ["s", "b", 5], ["a", "b", 15], ["a", "t", 5], ["b", "t", 10]]
    f = run("optimization", "network_flow", edges=edges, source="s", sink="t")
    assert f.outputs["max_flow_value"] == 15 and f.outputs["min_cut_value"] == 15
    mc = run("optimization", "network_flow", problem="min_cost_flow",
             edges=[["s", "a", 4, 2], ["s", "b", 2, 2], ["a", "b", 2, 1], ["a", "t", 3, 3], ["b", "t", 5, 1]],
             demands={"s": -4, "t": 4})
    assert mc.outputs["total_cost"] == 14


@pytest.mark.parametrize("bad", ["__import__('os')", "x.real"])
def test_unsafe_objective(run, bad):
    r = run("optimization", "nonlinear_minimize", expect_success=False, variables=[{"name": "x"}], objective=bad)
    assert r.status.value == "failed"


def test_lp_sparse_coo_matches_dense_and_constant(run):
    rng = np.random.default_rng(3)
    A = rng.uniform(0, 1, (6, 9)) * (rng.uniform(size=(6, 9)) < 0.5)
    b = A @ rng.uniform(1, 2, 9)
    c = rng.uniform(1, 3, 9)
    rows, cols = np.nonzero(A)
    coo = {"row": rows.tolist(), "col": cols.tolist(), "data": A[rows, cols].tolist(), "shape": [6, 9]}
    dense = run("optimization", "linear_program", c=c.tolist(), A_ub=(-A).tolist(), b_ub=(-b).tolist())
    sp = run("optimization", "linear_program", c=c.tolist(), A_ub_coo={**coo, "data": (-A[rows, cols]).tolist()},
             b_ub=(-b).tolist(), objective_constant=2.5)
    assert sp.outputs["status"] == "optimal"
    assert sp.outputs["objective"] == pytest.approx(dense.outputs["objective"] + 2.5, rel=1e-10)
    eq = run("optimization", "linear_program", c=c.tolist(), A_eq_coo=coo, b_eq=b.tolist())
    assert eq.outputs["feasible"] and eq.outputs["max_constraint_violation"] < 1e-9


@pytest.mark.parametrize("bad", [{"row": [0], "col": [5], "data": [1.0], "shape": [1, 2]},
                                 {"row": [0], "col": [0], "data": [1.0], "shape": [1, 3]},
                                 {"row": [0, 1], "col": [0], "data": [1.0], "shape": [2, 2]},
                                 {"row": [0], "col": [0], "data": [1.0]}])
def test_lp_coo_validation(run, bad):
    r = run("optimization", "linear_program", expect_success=False, c=[1, 1], A_eq_coo=bad, b_eq=[1.0] * bad.get("shape", [1])[0])
    assert r.status.value == "failed"
