import numpy as np
import pytest
from ucip.core.errors import InputValidationError
from ucip.engines.formal_verification import parse_formula

E = "formal_verification"


def test_benchmark_sat_unsat(run):
    r = run(E, "smt_solve", variables={"x": "int"}, constraints=["x > 2", "x < 1"])
    assert r.outputs["result"] == "unsat" and r.outputs["verdict"] == "refuted" and r.outputs["evidence_type"] == "formal_proof"
    assert r.outputs["unsat_core"] == [0, 1]
    r = run(E, "smt_solve", variables={"x": "int", "y": "real", "b": "bool"},
            constraints=["x > 2", "x < 10", "y = x / 2", "b -> y > 3", "b"])
    m = r.outputs["model"]
    assert r.outputs["result"] == "sat" and m["b"] is True and 2 < m["x"] < 10 and m["y"] == m["x"] / 2 and m["y"] > 3
    r = run(E, "smt_solve", variables={"x": "int", "y": "int"}, constraints=["x + y <= 10", "x >= 0", "y >= 0"],
            objective="3*x + 2*y", sense="maximize")
    assert r.outputs["objective_value"] == 30


def test_json_ast_and_prove(run):
    r = run(E, "smt_solve", variables={"x": "real"},
            constraints=[{"op": "and", "args": [{"op": ">", "args": [{"var": "x"}, 2]}, {"op": "<", "args": [{"var": "x"}, 1]}]}])
    assert r.outputs["result"] == "unsat"
    r = run(E, "prove", variables={"a": "int", "b": "int"}, assumptions=["a > 0", "b > 0"], property="a + b > 1")
    assert r.outputs["verdict"] == "proved"
    r = run(E, "prove", variables={"a": "int", "b": "int"}, assumptions=["a >= 0"], property="a * b >= 0")
    assert r.outputs["verdict"] == "refuted"
    cex = r.outputs["counterexample"]
    assert cex["a"] * cex["b"] < 0 and cex["a"] >= 0
    r = run(E, "prove", variables={"p": "bool", "q": "bool"}, property="(p -> q) <-> (!q -> !p)")
    assert r.outputs["verdict"] == "proved"


COUNTER = dict(variables={"x": "int"}, init="x = 0", trans="x' = ite(x = 7, -8, x + 1)", property="x >= 0")


def test_benchmark_bmc_finds_wraparound(run):
    r = run(E, "bmc", bound=20, **COUNTER)
    o = r.outputs
    assert o["verdict"] == "refuted" and o["violation_depth"] == 8
    assert [s["x"] for s in o["counterexample"]] == [0, 1, 2, 3, 4, 5, 6, 7, -8]
    r = run(E, "bmc", bound=5, **COUNTER)
    assert r.outputs["verdict"] == "unknown" and r.outputs["evidence_type"] == "bounded_check"


def test_benchmark_k_induction(run):
    r = run(E, "k_induction", variables={"x": "int"}, init="x = 0", trans="x' = ite(x = 7, 0, x + 1)",
            property="x >= 0 and x <= 7", max_k=5)
    assert r.outputs["verdict"] == "proved" and r.outputs["evidence_type"] == "formal_proof" and r.outputs["k"] == 1
    # needs k = 2: x and y swap each step; property x <= 5 with y bounded only via the swap
    r = run(E, "k_induction", variables={"x": "int", "y": "int"}, init="x = 0 and y = 1",
            trans="x' = y and y' = x", property="x <= 1", max_k=4)
    assert r.outputs["verdict"] == "proved" and r.outputs["k"] == 2
    r = run(E, "k_induction", max_k=12, **COUNTER)
    assert r.outputs["verdict"] == "refuted" and r.outputs["violation_depth"] == 8


def test_ltl_safety(run):
    sys = dict(variables={"req": "bool", "grant": "bool"}, init="!req and !grant", trans="grant' = req")
    r = run(E, "ltl_safety_bmc", property="G(req -> X(grant))", bound=6, **sys)
    assert r.outputs["verdict"] == "unknown" and r.outputs["holds_up_to_bound"] == 6
    r = run(E, "ltl_safety_bmc", property="G(req -> X(X(grant)))", bound=6, **sys)
    assert r.outputs["verdict"] == "refuted"
    tr = r.outputs["counterexample"]
    i = r.outputs["violation_position"]
    assert tr[i]["req"] and not tr[i + 2]["grant"]


def test_fsm_and_ctl(run):
    states = ["n1n2", "t1n2", "n1t2", "c1n2", "t1t2", "n1c2", "c1t2", "t1c2", "c1c2"]
    trans = [("n1n2", "t1n2"), ("n1n2", "n1t2"), ("t1n2", "c1n2"), ("t1n2", "t1t2"), ("n1t2", "t1t2"), ("n1t2", "n1c2"),
             ("c1n2", "n1n2"), ("c1n2", "c1t2"), ("t1t2", "c1t2"), ("t1t2", "t1c2"), ("n1c2", "n1n2"), ("n1c2", "t1c2"),
             ("c1t2", "n1t2"), ("t1c2", "t1n2")]
    labels = {s: [s[:2], s[2:]] for s in states}
    r = run(E, "fsm_reachability", states=states, initial=["n1n2"], transitions=trans, labels=labels, invariant="!(c1 & c2)")
    assert r.outputs["verdict"] == "proved" and r.outputs["reachable_states"] == 8 and "c1c2" in r.outputs["unreachable"]
    bad = trans + [("t1t2", "c1c2")]
    r = run(E, "fsm_reachability", states=states, initial=["n1n2"], transitions=bad, labels=labels, invariant="!(c1 & c2)")
    assert r.outputs["verdict"] == "refuted" and [s["state"] for s in r.outputs["counterexample"]] == ["n1n2", "t1n2", "t1t2", "c1c2"]
    def ctl(f):
        return run(E, "ctl_check", states=states, initial=["n1n2"], transitions=trans, labels=labels, formula=f).outputs

    assert ctl("AG !(c1 & c2)")["verdict"] == "proved"
    assert ctl("AG(t1 -> AF c1)")["verdict"] == "refuted"   # no fairness: process 1 can starve
    assert ctl("AG(t1 -> EF c1)")["verdict"] == "proved"
    assert ctl("E[n1 U c2]")["verdict"] == "proved"
    assert ctl("A[n1 U c1]")["verdict"] == "refuted"
    assert ctl("EG !c1")["verdict"] == "proved"


def test_dtmc_gamblers_ruin(run):
    N, p = 6, 0.4
    states = [str(i) for i in range(N + 1)]
    tr = [("0", "0", 1.0), (str(N), str(N), 1.0)]
    for i in range(1, N):
        tr += [(str(i), str(i + 1), p), (str(i), str(i - 1), 1 - p)]
    q = (1 - p) / p
    exact = (1 - q**3) / (1 - q**N)
    r = run(E, "dtmc_reachability", states=states, transitions=tr, initial="3", target=[str(N)], threshold=0.2)
    assert abs(r.outputs["probability"] - exact) < 1e-10 and r.outputs["verdict"] == "proved"
    assert r.outputs["evidence_type"] == "numerical"
    rb = run(E, "dtmc_reachability", states=states, transitions=tr, initial="3", target=[str(N)], bound=3)
    assert abs(rb.outputs["probability"] - p**3) < 1e-12
    bad = run(E, "dtmc_reachability", expect_success=False, states=["a", "b"], transitions=[("a", "b", 0.5)], initial="a", target=["b"])
    assert bad.status.value == "failed"


def test_sat_and_cardinality(run):
    r = run(E, "sat_solve", clauses=[[1, 2], [-1, 2], [1, -2], [-1, -2]])
    assert r.outputs["result"] == "UNSAT" and r.outputs["verdict"] == "refuted"
    r = run(E, "sat_solve", clauses=[[1, 2, 3]], cardinality=[{"lits": [1, 2, 3], "type": "equals", "bound": 1}],
            enumerate_models=10)
    assert r.outputs["n_models_found"] == 3 and r.outputs["exhaustive"]
    for m in r.outputs["models"]:
        assert sum(1 for lit in m if lit > 0) == 1
    r = run(E, "sat_solve", clauses=[[1, 2]], assumptions=[-1, -2])
    assert r.outputs["result"] == "UNSAT" and r.outputs["unsat_core_assumptions"]


def test_property_test_empirical(run):
    r = run(E, "property_test", seed=1, variables={"x": {"type": "int", "min": -50, "max": 50}}, property="x*x >= x")
    assert r.outputs["verdict"] == "unknown" and r.outputs["evidence_type"] == "empirical_test" and r.outputs["label"] == "EMPIRICAL"
    r = run(E, "property_test", seed=1, variables={"x": {"type": "int", "min": -1000, "max": 1000},
            "y": {"type": "int", "min": -1000, "max": 1000}}, property="abs(x + y) <= abs(x) + abs(y) - 1",
            precondition="x != 0")
    assert r.outputs["verdict"] == "refuted"
    cex = r.outputs["shrunk_counterexample"]
    assert abs(cex["x"] + cex["y"]) > abs(cex["x"]) + abs(cex["y"]) - 1 and cex["x"] != 0
    a = run(E, "property_test", seed=5, variables={"x": {"type": "real", "min": 0, "max": 2}}, property="x < 1.999",
            include_boundaries=False)
    b = run(E, "property_test", seed=5, variables={"x": {"type": "real", "min": 0, "max": 2}}, property="x < 1.999",
            include_boundaries=False)
    assert a.outputs == b.outputs


def test_linear_consistency(run):
    r = run(E, "linear_consistency", variables=["x", "y"], constraints=["x + y <= 2", "x >= 1", "y >= 1.5", "x - y <= 10"])
    assert r.outputs["consistent"] is False and sorted(r.outputs["minimal_conflict_indices"]) == [0, 1, 2]
    assert r.outputs["numerical_cross_check"]["lp_feasible"] is False
    r = run(E, "linear_consistency", variables=["x", "y"], constraints=["x + y <= 2", "x >= 1", "y >= 0.5"])
    w = r.outputs["witness"]
    assert r.outputs["verdict"] == "proved" and w["x"] + w["y"] <= 2 + 1e-12 and w["x"] >= 1 and w["y"] >= 0.5
    bad = run(E, "linear_consistency", expect_success=False, variables=["x", "y"], constraints=["x*y <= 2"])
    assert "not linear" in bad.errors[0]
    r = run(E, "linear_consistency", variables=["x"], constraints=["2*x = 1"], integer=True)
    assert r.outputs["consistent"] is False


def test_invalid_inputs(run):
    for f in ["__import__('os')", "x >", "x > 1 and", "foo(x)"]:
        r = run(E, "smt_solve", expect_success=False, variables={"x": "int"}, constraints=[f])
        assert r.status.value == "failed"
    r = run(E, "smt_solve", expect_success=False, variables={"x": "int"}, constraints=["x + 1"])
    assert "Boolean" in r.errors[0]
    r = run(E, "smt_solve", expect_success=False, variables={"x": "int"}, constraints=["y > 1"])
    assert "undeclared" in r.errors[0]
    with pytest.raises(InputValidationError):
        parse_formula("1 < x < 3")


def _brute_force_mdp(states, transitions, target, avoid):
    """Exact Pmax/Pmin over all memoryless deterministic schedulers (optimal for reachability), independently."""
    import itertools

    idx = {s: i for i, s in enumerate(states)}
    acts = {}
    for s, a, t, q in transitions:
        acts.setdefault(s, {}).setdefault(a, []).append((t, q))
    choices = [sorted(acts.get(s, {"_": []})) if s not in target and s not in avoid else ["_"] for s in states]
    n = len(states)
    tg = np.array([s in target for s in states])
    best_max, best_min = np.zeros(n), np.ones(n)
    for pick in itertools.product(*choices):
        P = np.eye(n)
        for i, s in enumerate(states):
            if pick[i] != "_" and acts.get(s, {}).get(pick[i]):
                P[i] = 0
                for t, q in acts[s][pick[i]]:
                    P[i, idx[t]] += q
        reach = tg.copy()  # states that reach the target with positive probability
        for _ in range(n):
            reach = reach | ((P[:, reach] > 0).any(axis=1))
        x = tg.astype(float)
        m = np.where(reach & ~tg)[0]
        if m.size:
            x[m] = np.linalg.solve(np.eye(m.size) - P[np.ix_(m, m)], P[np.ix_(m, np.where(tg)[0])].sum(axis=1))
        best_max, best_min = np.maximum(best_max, x), np.minimum(best_min, x)
    return best_max, best_min


@pytest.mark.parametrize("seed", range(6))
def test_mdp_reachability_matches_brute_force(run, seed):
    rng = np.random.default_rng(seed)
    states = [f"s{i}" for i in range(6)]
    transitions = []
    for s in states[:5]:
        for a in ("a", "b", "c")[: rng.integers(1, 4)]:
            succ = rng.choice(6, size=rng.integers(1, 4), replace=False)
            w = rng.dirichlet(np.ones(len(succ)))
            transitions += [(s, a, states[t], float(q)) for t, q in zip(succ, w, strict=True)]
    target, avoid = ["s5"], (["s4"] if seed % 2 else [])
    bmax, bmin = _brute_force_mdp(states, transitions, set(target), set(avoid))
    for obj, ref in (("max", bmax), ("min", bmin)):
        o = run("formal_verification", "mdp_reachability", states=states, transitions=transitions, initial="s0",
                target=target, avoid=avoid, objective=obj).outputs
        got = np.array([o["values"][s] for s in states])
        assert np.max(np.abs(got - ref)) < 1e-7, (obj, got, ref)
        assert o["scheduler_value_gap"] < 1e-7


def test_mdp_end_component_and_threshold(run):
    T = [("s0", "safe", "goal", 0.5), ("s0", "safe", "fail", 0.5), ("s0", "risky", "goal", 0.2), ("s0", "risky", "s0", 0.8),
         ("s0", "wait", "s1", 1.0), ("s1", "stay", "s1", 1.0), ("s1", "go", "goal", 1.0)]
    common = dict(states=["s0", "s1", "goal", "fail"], transitions=T, initial="s0", target=["goal"])
    mx = run("formal_verification", "mdp_reachability", objective="max", threshold=0.99, **common).outputs
    assert mx["probability"] == pytest.approx(1.0) and mx["verdict"] == "proved"
    mn = run("formal_verification", "mdp_reachability", objective="min", **common).outputs
    assert mn["probability"] == pytest.approx(0.0) and mn["scheduler"]["s1"] == "stay"  # the end component avoids the goal
    bad = run("formal_verification", "mdp_reachability", expect_success=False,
              **{**common, "transitions": [*T, ("s1", "go", "fail", 0.5)]})
    assert "sum to 1" in bad.errors[0]


def test_smt_cvc5_cross_check(run):
    pytest.importorskip("cvc5")
    sat = run("formal_verification", "smt_solve", variables={"x": "int", "y": "real", "b": "bool"},
              constraints=["x + y == 10.5", "x > 3", "b == (x > 5)", "y >= 0.25"], cross_check=True).outputs
    assert sat["cross_check"]["result"] == "sat" and sat["cross_check"]["agrees_with_z3"]
    assert sat["cross_check"]["model_checked"] is True  # cvc5's own model satisfies the constraints
    pr = run("formal_verification", "prove", variables={"x": "real"}, property="x*x > 0", cross_check=True).outputs
    assert pr["verdict"] == "refuted" and pr["cross_check"]["agrees_with_z3"]
    ok = run("formal_verification", "prove", variables={"x": "int"}, assumptions=["x > 2"], property="x*x > 4",
             cross_check=True).outputs
    assert ok["verdict"] == "proved" and ok["cross_check"]["result"] == "unsat"


def _pigeon_hole(n):
    """n + 1 pigeons, n holes: unsatisfiable, and exponentially hard for resolution-based solvers."""
    v = lambda p, h: p * n + h + 1  # noqa: E731
    clauses = [[v(p, h) for h in range(n)] for p in range(n + 1)]
    clauses += [[-v(p, h), -v(q, h)] for h in range(n) for p in range(n + 1) for q in range(p + 1, n + 1)]
    return clauses


def test_sat_time_limit_returns_unknown(run):
    import time

    t = time.perf_counter()
    o = run("formal_verification", "sat_solve", clauses=_pigeon_hole(11), solver="glucose4", time_limit_s=0.5).outputs
    assert o["result"] == "UNKNOWN" and o["verdict"] == "unknown" and o["timed_out"] and time.perf_counter() - t < 5
    small = run("formal_verification", "sat_solve", clauses=_pigeon_hole(4), solver="minisat22", time_limit_s=10).outputs
    assert small["result"] == "UNSAT" and not small["timed_out"]


def test_sat_time_limit_refused_for_solvers_that_cannot_be_interrupted(run):
    r = run("formal_verification", "sat_solve", expect_success=False, clauses=[[1]], solver="cadical153", time_limit_s=1)
    assert r.status.value == "failed" and "cannot be interrupted" in r.errors[0]


def test_sat_request_timeout_interrupts_or_warns(registry):
    from ucip.core.schemas import EngineRequest

    e = registry.get("formal_verification")
    r = e.execute(EngineRequest(engine_id="formal_verification", algorithm_id="sat_solve",
                                inputs={"clauses": _pigeon_hole(11), "solver": "glucose4"}, timeout_s=0.5))
    assert r.outputs["result"] == "UNKNOWN"
    r = e.execute(EngineRequest(engine_id="formal_verification", algorithm_id="sat_solve",
                                inputs={"clauses": _pigeon_hole(3)}, timeout_s=5))
    assert r.outputs["result"] == "UNSAT" and any("process isolation" in w for w in r.warnings)
