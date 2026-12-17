import itertools

import numpy as np


def test_socrates_and_ancestor_closure(run):
    r = run("reasoning", "forward_chaining", facts=["human(socrates)", "human(plato)"],
            rules=["mortal(X) :- human(X)."], queries=["mortal(X)"])
    ans = r.outputs["answers"]["mortal(X)"]
    assert {a["fact"] for a in ans} == {"mortal(socrates)", "mortal(plato)"}
    assert ans[0]["epistemic_status"] == "formally_derived" and ans[0]["derivation"]["premises"][0]["by"] == "given"
    chain = [f"parent(p{i}, p{i + 1})" for i in range(6)]
    a = run("reasoning", "forward_chaining", facts=chain,
            rules=["anc(X, Y) :- parent(X, Y).", "anc(X, Y) :- parent(X, Z), anc(Z, Y)."], queries=["anc(p0, Y)"])
    assert a.outputs["n_derived"] == 21 and len(a.outputs["answers"]["anc(p0, Y)"]) == 6  # C(7,2) = 21 pairs
    assert a.outputs["fixpoint_reached"]


def test_builtin_inequality_and_unsafe_rule(run):
    r = run("reasoning", "forward_chaining", facts=["parent(a, b)", "parent(a, c)"],
            rules=["sibling(X, Y) :- parent(P, X), parent(P, Y), X != Y."], queries=["sibling(X, Y)"])
    assert {d["fact"] for d in r.outputs["answers"]["sibling(X, Y)"]} == {"sibling(b, c)", "sibling(c, b)"}
    bad = run("reasoning", "forward_chaining", expect_success=False, facts=["p(a)"], rules=["q(X, Y) :- p(X)."])
    assert "unsafe rule" in bad.errors[0]


def test_entailment_checks(run):
    mp = run("reasoning", "entailment", knowledge_base={"r1": "rain -> wet", "f": "rain", "noise": "sunny or cloudy"},
             query="wet")
    assert mp.outputs["verdict"] == "entailed" and sorted(mp.outputs["proof_premises"]) == ["f", "r1"]
    assert mp.outputs["epistemic_status"] == "formally_derived"
    ind = run("reasoning", "entailment", knowledge_base=["rain -> wet"], query="rain")
    assert ind.outputs["verdict"] == "independent" and ind.outputs["countermodel"]["rain"] is False
    arith = run("reasoning", "entailment", knowledge_base=["x >= 3", "y == 2*x + 1"], query="y > 6",
                types={"x": "int", "y": "int"})
    assert arith.outputs["verdict"] == "entailed"
    con = run("reasoning", "entailment", knowledge_base=["x > 5"], query="x < 2", types={"x": "real"})
    assert con.outputs["verdict"] == "contradicted"
    ast = run("reasoning", "entailment", knowledge_base=[{"op": "and", "args": [{"var": "p"}, {"var": "q"}]}],
              query={"var": "q"})
    assert ast.outputs["verdict"] == "entailed"


def test_unsafe_formula_rejected(run):
    r = run("reasoning", "entailment", expect_success=False, knowledge_base=["__import__('os')"], query="p")
    assert r.status.value == "failed"
    r2 = run("reasoning", "entailment", expect_success=False, knowledge_base=["p.q"], query="p")
    assert r2.status.value == "failed"


def test_consistency_core_and_repair(run):
    r = run("reasoning", "consistency_check", statements={"a": "x > 10", "b": "x < 5", "c": "y == 1", "d": "x != 7"},
            types={"x": "int", "y": "int"})
    o = r.outputs
    assert not o["consistent"] and sorted(o["minimal_conflict"]) == ["a", "b"] and len(o["minimum_repair_drop"]) == 1


def test_constraint_reasoning(run):
    r = run("reasoning", "constraint_reasoning", constraints=["x + y <= 10", "x >= 2", "y >= 3"], objective="3*x + 2*y",
            sense="maximize", types={"x": "int", "y": "int"})
    assert r.outputs["objective_value"] == 3 * 7 + 2 * 3
    e = run("reasoning", "constraint_reasoning", constraints=["p or q"], enumerate_solutions=10)
    assert len(e.outputs["models"]) == 3 and e.outputs["enumeration_complete"]


def test_abduction(run):
    r = run("reasoning", "abduction", rules=["wet :- rain.", "wet :- sprinkler.", "slippery :- wet."],
            abducibles=["rain", "sprinkler"], observations=["slippery"])
    hyps = sorted(tuple(e["hypotheses"]) for e in r.outputs["explanations"])
    assert hyps == [("rain",), ("sprinkler",)] and r.outputs["epistemic_status"] == "conjecture"
    ic = run("reasoning", "abduction", rules=["wet :- rain.", "wet :- sprinkler."], abducibles=["rain", "sprinkler"],
             observations=["wet"], constraints=[["rain"]])
    assert [e["hypotheses"] for e in ic.outputs["explanations"]] == [["sprinkler"]]


def test_bayesian_network_sprinkler(run):
    vars_ = [
        {"name": "C", "states": ["T", "F"], "cpt": [0.5, 0.5]},
        {"name": "S", "states": ["T", "F"], "parents": ["C"], "cpt": [[0.1, 0.9], [0.5, 0.5]]},
        {"name": "R", "states": ["T", "F"], "parents": ["C"], "cpt": [[0.8, 0.2], [0.2, 0.8]]},
        {"name": "W", "states": ["T", "F"], "parents": ["S", "R"], "cpt": [[[0.99, 0.01], [0.9, 0.1]], [[0.9, 0.1], [0.0, 1.0]]]},
    ]
    r = run("reasoning", "bayesian_network_inference", variables=vars_, query=["R"], evidence={"W": "T"})
    # brute-force enumeration
    pc, ps, pr = [0.5, 0.5], [[0.1, 0.9], [0.5, 0.5]], [[0.8, 0.2], [0.2, 0.8]]
    pw = [[[0.99, 0.01], [0.9, 0.1]], [[0.9, 0.1], [0.0, 1.0]]]
    joint = {}
    for c, s, rr in itertools.product(range(2), repeat=3):
        joint[rr] = joint.get(rr, 0) + pc[c] * ps[c][s] * pr[c][rr] * pw[s][rr][0]
    exp = joint[0] / (joint[0] + joint[1])
    assert abs(r.outputs["posterior"]["T"] - exp) < 1e-12 and abs(exp - 0.7079) < 1e-3
    assert r.outputs["epistemic_status"] == "probabilistic"
    j = run("reasoning", "bayesian_network_inference", variables=vars_, query=["S", "R"], evidence={"W": "T"})
    assert abs(j.outputs["marginals"]["R"]["T"] - exp) < 1e-12


def test_ontology_rdfs(run):
    r = run("reasoning", "ontology_reasoning", triples=[["ex:Dog", "rdfs:subClassOf", "ex:Mammal"],
                                                        ["ex:Mammal", "rdfs:subClassOf", "ex:Animal"],
                                                        ["ex:rex", "a", "ex:Dog"],
                                                        ["ex:owns", "rdfs:range", "ex:Pet"],
                                                        ["ex:alice", "ex:owns", "ex:tom"]],
            queries=[["ex:rex", "a", "ex:Animal"], ["ex:tom", "a", "ex:Pet"], ["ex:rex", "a", "ex:Pet"]],
            instances_of=["ex:Mammal"])
    ans = [a["entailed"] for a in r.outputs["query_answers"]]
    assert ans == [True, True, False]
    assert r.outputs["instances"]["ex:Mammal"] == ["ex:rex"]


def test_rule_induction(run):
    facts = []
    for i in range(10):
        facts += [f"parent(f{i}, c{i})", f"parent(c{i}, g{i})", f"grandparent(f{i}, g{i})"]
    r = run("reasoning", "rule_induction", facts=facts, target="grandparent")
    top = r.outputs["rules"][0]
    assert top["rule"] == "grandparent(X, Y) :- parent(X, Z), parent(Z, Y)" and top["confidence"] == 1.0
    assert top["epistemic_status"] == "conjecture" and np.isclose(top["head_coverage"], 1.0)
