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
