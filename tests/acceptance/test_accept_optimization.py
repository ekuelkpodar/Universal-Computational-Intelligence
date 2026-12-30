"""Acceptance tests for the optimization engine: feasibility, dual bounds, objective gaps and time limits are checked
independently, and a feasible incumbent is kept separate from a certified optimum."""

import itertools

import numpy as np
import pytest
from scipy import optimize


def _verify_feasible(A_ub, b_ub, x, tol=1e-6):
    return bool(np.all(np.asarray(A_ub) @ np.asarray(x) <= np.asarray(b_ub) + tol))


@pytest.mark.acceptance(engine="optimization", kind="reference",
                        reference="brute-force enumeration of all integer points of small bounded MILPs; "
                                  "dual bound must bracket the enumerated optimum")
def test_small_milp_matches_exhaustive_enumeration(run):
    rng = np.random.default_rng(11)
    for _ in range(6):
        n, m, ub = 3, 3, 4
        A = rng.integers(1, 7, (m, n)).astype(float)
        b = rng.integers(8, 20, m).astype(float)
        c = rng.integers(1, 10, n).astype(float)
        best = -np.inf
        for pt in itertools.product(range(ub + 1), repeat=n):
            x = np.array(pt, float)
            if np.all(A @ x <= b):
                best = max(best, float(c @ x))
        r = run("optimization", "linear_program", c=c.tolist(), A_ub=A.tolist(), b_ub=b.tolist(),
                bounds=[(0, ub)] * n, integrality=[1] * n, sense="maximize")
        o = r.outputs
        assert o["status"] == "optimal"
        x = np.array([o["solution"][f"x{i}"] for i in range(n)])
        # Independent feasibility and integrality check of the returned point.
        assert _verify_feasible(A, b, x) and np.all(np.abs(x - np.round(x)) < 1e-6)
        assert np.all((x >= -1e-9) & (x <= ub + 1e-9))
        assert o["objective"] == pytest.approx(float(c @ x), abs=1e-9)
        assert o["objective"] == pytest.approx(best, abs=1e-6)
        # Certified optimum: for maximisation the proven dual bound is >= the optimum and the gap is closed.
        assert o["mip_dual_bound"] >= best - 1e-6
        assert (o["mip_dual_bound"] - o["objective"]) / max(abs(o["objective"]), 1e-9) <= 1e-6
        assert {c_["name"]: c_["passed"] for c_ in r.validation.checks}["solved_to_optimality"]


@pytest.mark.acceptance(engine="optimization", kind="reference",
                        reference="LP duality: reported shadow prices solve the dual LP (scipy linprog on the dual), "
                                  "are dual feasible, close the duality gap and satisfy complementary slackness")
def test_lp_duals_are_an_independent_optimality_certificate(run):
    rng = np.random.default_rng(5)
    for _ in range(5):
        m, n = 4, 6
        A = rng.uniform(0.5, 3.0, (m, n))
        b = rng.uniform(5.0, 15.0, m)
        c = rng.uniform(1.0, 5.0, n)
        o = run("optimization", "linear_program", c=c.tolist(), A_ub=A.tolist(), b_ub=b.tolist(), sense="maximize").outputs
        assert o["status"] == "optimal"
        x = np.array([o["solution"][f"x{i}"] for i in range(n)])
        y = np.asarray(o["duals_ub"])
        # Primal max c'x, Ax <= b, x >= 0  <->  dual min b'y, A'y >= c, y >= 0.
        assert np.all(y >= -1e-9) and np.all(A.T @ y >= c - 1e-8)
        assert float(b @ y) == pytest.approx(o["objective"], rel=1e-9)
        assert np.allclose(y * (b - A @ x), 0, atol=1e-8)
        dual = optimize.linprog(b, A_ub=-A.T, b_ub=-c, bounds=[(0, None)] * m, method="highs")
        assert dual.status == 0 and dual.fun == pytest.approx(o["objective"], rel=1e-9)


@pytest.mark.acceptance(engine="optimization", kind="edge",
                        reference="markshare-type MILP (Cornuejols-Dawande) under a 0.2 s time limit: feasible incumbent, "
                                  "not certified, gap and dual bound reported consistently")
def test_time_limit_separates_feasible_from_certified(run):
    rng = np.random.default_rng(3)
    m, n = 4, 30
    A = rng.integers(0, 100, (m, n))
    b = A.sum(1) // 2
    A_eq = np.hstack([A, np.eye(m), -np.eye(m)])
    c = np.r_[np.zeros(n), np.ones(2 * m)]
    r = run("optimization", "linear_program", c=c.tolist(), A_eq=A_eq.tolist(), b_eq=b.tolist(),
            bounds=[(0, 1)] * n + [(0, None)] * (2 * m), integrality=[1] * n + [0] * (2 * m), time_limit_s=0.2)
    o = r.outputs
    assert r.duration_s < 5
    assert o["status"] == "time_or_node_limit"
    # Independently verify the incumbent: equality rows hold, binaries are 0/1, objective is the slack sum.
    z = np.array([o["solution"][f"x{i}"] for i in range(n + 2 * m)])
    assert np.allclose(A_eq @ z, b, atol=1e-6)
    assert np.all(np.isclose(z[:n], 0) | np.isclose(z[:n], 1))
    assert o["objective"] == pytest.approx(float(c @ z), abs=1e-9)
    assert o["feasible"] is True
    # Not certified: the LP-relaxation-based bound (>= 0 for a sum of slacks) stays below the incumbent.
    assert 0.0 - 1e-9 <= o["mip_dual_bound"] < o["objective"]
    gap = (o["objective"] - o["mip_dual_bound"]) / abs(o["objective"])
    assert o["optimality_gap"] == pytest.approx(gap, rel=1e-6)
    checks = {c_["name"]: c_ for c_ in r.validation.checks}
    assert checks["feasible"]["passed"] and not checks["solved_to_optimality"]["passed"]
    assert checks["solved_to_optimality"]["severity"] == "warning"
    assert r.validation.state.value == "warning"


@pytest.mark.acceptance(engine="optimization", kind="edge",
                        reference="infeasible / unbounded statuses; Held-Karp certified tour vs heuristic tour against "
                                  "brute-force permutation enumeration")
def test_infeasible_unbounded_and_certified_vs_heuristic_tour(run):
    unb = run("optimization", "linear_program", variables=[{"name": "x"}, {"name": "y"}], objective="x + y",
              sense="maximize", constraints=["x - y <= 1"])
    assert unb.outputs["status"] == "unbounded" and unb.outputs["feasible"] is False and unb.outputs["objective"] is None
    inf = run("optimization", "linear_program", variables=[{"name": "x", "integer": True}, {"name": "y", "integer": True}],
              objective="x + y", sense="maximize", constraints=["2*x + 2*y <= 7", "2*x + 2*y >= 7"])
    assert inf.outputs["status"] == "infeasible" and inf.outputs["feasible"] is False
    for r in (unb, inf):
        assert not {c["name"]: c["passed"] for c in r.validation.checks}["solved_to_optimality"]

    rng = np.random.default_rng(2)
    P = rng.uniform(0, 10, (8, 2))
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    brute = min(sum(D[t[i], t[(i + 1) % 8]] for i in range(8)) for t in ((0, *q) for q in itertools.permutations(range(1, 8))))
    ex = run("optimization", "tsp", coordinates=P.tolist(), method="exact_dp").outputs
    assert ex["proven_optimal"] is True and ex["length"] == pytest.approx(brute, rel=1e-12)
    h = run("optimization", "tsp", coordinates=P.tolist(), method="ortools", time_limit_s=0.5)
    assert h.outputs["proven_optimal"] is False
    assert any("no optimality proof" in w for w in h.warnings)
    assert h.outputs["length"] >= brute - 1e-9


@pytest.mark.acceptance(engine="optimization", kind="edge",
                        reference="HiGHS MIP gap = |dual bound - incumbent| / |incumbent|; for maximisation the dual "
                                  "bound is >= the incumbent; a time-limited solve is reported as such, with its "
                                  "gap, and never as optimal")
def test_time_limited_milp_reports_its_gap(run):
    rng = np.random.default_rng(3)
    n, m = 120, 25  # a multi-dimensional 0-1 knapsack that HiGHS does not close in 0.2 s
    W = rng.integers(20, 100, (m, n))
    v = rng.integers(20, 100, n) + W.mean(0)
    r = run("optimization", "linear_program", c=v.tolist(), A_ub=W.tolist(), b_ub=(W.sum(1) * 0.4).tolist(),
            bounds=[[0, 1]] * n, integrality=[1] * n, sense="maximize", time_limit_s=0.2)
    o = r.outputs
    checks = {c["name"]: c["passed"] for c in r.validation.checks}
    assert o["feasible"] and checks["feasible"] and checks["integrality"]
    x = np.array([o["solution"][k] for k in sorted(o["solution"], key=lambda s: int(s[1:]))])
    assert float(v @ x) == pytest.approx(o["objective"], rel=1e-9)
    bound, obj, gap = o["mip_dual_bound"], o["objective"], o["optimality_gap"]
    assert bound >= obj - 1e-6 and gap == pytest.approx(abs(bound - obj) / abs(obj), rel=1e-6)
    if o["status"] == "optimal":  # a fast machine may close it: then the gap meets the tolerance
        assert gap <= 1e-4 and checks["solved_to_optimality"]
    else:
        assert o["status"] == "time_or_node_limit" and gap > 0
        assert checks["solved_to_optimality"] is False and checks["mip_gap_within_tolerance"] is False
        assert any("not certified optimal" in w and "relative gap" in w for w in r.warnings)


@pytest.mark.acceptance(engine="optimization", kind="edge",
                        reference="a pure LP (600 x 800 dense) stopped by a 1 ms time limit: HiGHS returns no point; the "
                                  "result must say which limit stopped it, report no objective, fail the optimality "
                                  "check and warn, while the same LP without a binding limit solves to optimality")
def test_time_limited_lp_reports_no_objective(run):
    rng = np.random.default_rng(0)
    A = rng.uniform(0, 1, (600, 800))
    kw = dict(c=(-rng.uniform(1, 2, 800)).tolist(), A_ub=A.tolist(), b_ub=(A.sum(1) * 0.3).tolist())
    r = run("optimization", "linear_program", time_limit_s=0.001, **kw)
    o = r.outputs
    if o["status"] == "optimal":  # an implausibly fast machine: nothing to assert about the limit
        pytest.skip("solved within 1 ms")
    assert o["status"] == "time_limit" and "Time limit reached" in o["solver_message"]
    assert o["objective"] is None and o["solution"] is None and o["feasible"] is False
    assert o["optimality_gap"] is None and "duals_ub" not in o  # no duals without an optimal basis
    assert {c["name"]: c["passed"] for c in r.validation.checks}["solved_to_optimality"] is False
    assert any("time limit" in w and "no objective value" in w for w in r.warnings)
    full = run("optimization", "linear_program", time_limit_s=60, **kw).outputs
    assert full["status"] == "optimal" and full["feasible"] and full["objective"] < 0


@pytest.mark.acceptance(engine="optimization", kind="failure",
                        reference="CP-SAT status semantics on a random 30 x 15 job shop: FEASIBLE = incumbent not "
                                  "proven optimal (bound below the makespan), UNKNOWN = no schedule and no infeasibility proof; the 2-job instance has "
                                  "makespan 6 = the load of machine 1, proven optimal")
def test_cp_sat_time_limits_are_reported(run):
    rng = np.random.default_rng(1)
    jobs = [[[int(m), int(rng.integers(1, 100))] for m in rng.permutation(15)] for _ in range(30)]
    # 30 x 15: an incumbent within 0.1 s but a gap of about 10% still open after 5 s (makespan 1775, bound 1590),
    # so 1 s leaves the result feasible and unproven on a fast or a slow machine
    r = run("optimization", "job_shop_scheduling", jobs=jobs, time_limit_s=1.0)
    o = r.outputs
    assert o["status"] == "feasible" and o["stopped_by_time_limit"] is True
    assert o["lower_bound"] < o["makespan"] and o["optimality_gap"] > 0
    assert any("not proven optimal" in w for w in r.warnings)
    assert {c["name"]: c["passed"] for c in r.validation.checks}["solved_to_optimality"] is False
    none = run("optimization", "job_shop_scheduling", jobs=jobs, time_limit_s=1e-6)
    assert none.outputs["status"] == "unknown" and none.outputs["stopped_by_time_limit"] is True
    assert "makespan" not in none.outputs and any("not shown to be infeasible" in w for w in none.warnings)
    cp = run("optimization", "constraint_programming", time_limit_s=1e-6,
             variables=[{"name": f"x{i}", "lower": 0, "upper": 40} for i in range(40)],
             all_different=[[f"x{i}" for i in range(40)]], objective=" + ".join(f"{i + 1}*x{i}" for i in range(40)),
             sense="maximize")
    assert cp.outputs["status"] == "unknown" and cp.outputs["solution"] is None and cp.outputs["stopped_by_time_limit"]
    small = run("optimization", "job_shop_scheduling", jobs=[[[0, 3], [1, 2]], [[1, 4], [0, 1]]], time_limit_s=5)
    assert small.outputs["status"] == "optimal" and small.outputs["makespan"] == 6
    assert small.outputs["stopped_by_time_limit"] is False and not any("time limit" in w for w in small.warnings)
