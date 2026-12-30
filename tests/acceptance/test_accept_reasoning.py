"""Acceptance tests for the reasoning engine.

Brief: test inconsistent premises and unsupported operators; keep unknown outcomes separate from false conclusions.
"""

import itertools

import numpy as np
import pytest

pytest.importorskip("z3")

VARS = ["p", "q", "r", "s"]


def _rand_formula(rng, depth):
    """Random propositional formula as (infix text, python evaluator)."""
    if depth == 0 or rng.random() < 0.25:
        v = VARS[int(rng.integers(len(VARS)))]
        if rng.random() < 0.3:
            return f"not {v}", lambda a, v=v: not a[v]
        return v, lambda a, v=v: a[v]
    op = ["and", "or", "->", "<->", "xor", "not"][int(rng.integers(6))]
    if op == "not":
        t, f = _rand_formula(rng, depth - 1)
        return f"not ({t})", lambda a, f=f: not f(a)
    lt, lf = _rand_formula(rng, depth - 1)
    rt, rf = _rand_formula(rng, depth - 1)
    fn = {"and": lambda x, y: x and y, "or": lambda x, y: x or y, "->": lambda x, y: (not x) or y,
          "<->": lambda x, y: x == y, "xor": lambda x, y: x != y}[op]
    return f"({lt}) {op} ({rt})", lambda a, lf=lf, rf=rf, fn=fn: fn(lf(a), rf(a))


def _truth_table_verdict(kb_fns, q_fn):
    models = [dict(zip(VARS, bits, strict=True)) for bits in itertools.product([False, True], repeat=len(VARS))]
    kb_models = [m for m in models if all(f(m) for f in kb_fns)]
    if not kb_models:
        return "kb_inconsistent"
    if all(q_fn(m) for m in kb_models):
        return "entailed"
    if not any(q_fn(m) for m in kb_models):
        return "contradicted"
    return "independent"


@pytest.mark.acceptance(engine="reasoning", kind="reference",
                        reference="exhaustive 16-row truth table over 4 atoms for 40 random KB/query pairs; verdicts "
                                  "entailed / contradicted / independent / kb_inconsistent must match, and negating "
                                  "the query swaps entailed and contradicted but leaves independent unchanged")
def test_entailment_verdicts_match_truth_table(run):
    rng = np.random.default_rng(2024)
    seen = set()
    mirror = {"entailed": "contradicted", "contradicted": "entailed", "independent": "independent",
              "kb_inconsistent": "kb_inconsistent"}
    for _ in range(40):
        kb = [_rand_formula(rng, 2) for _ in range(int(rng.integers(1, 4)))]
        qt, qf = _rand_formula(rng, 2)
        expect = _truth_table_verdict([f for _, f in kb], qf)
        seen.add(expect)
        out = run("reasoning", "entailment", knowledge_base=[t for t, _ in kb], query=qt).outputs
        assert out["verdict"] == expect, (kb, qt)
        assert out["kb_consistent"] is (expect != "kb_inconsistent")
        if expect == "independent":
            # "not entailed" is reported as unknown-from-the-KB, never as a false conclusion
            assert out["entailed"] is False and out["negation_entailed"] is False
            # both witnesses are genuine KB models (atoms absent from all formulas are irrelevant; fill with False)
            sup = {v: False for v in VARS} | out["supporting_model"]
            cm = {v: False for v in VARS} | out["countermodel"]
            assert all(f(sup) for _, f in kb) and qf(sup)
            assert all(f(cm) for _, f in kb) and not qf(cm)
        neg = run("reasoning", "entailment", knowledge_base=[t for t, _ in kb], query=f"not ({qt})").outputs
        assert neg["verdict"] == mirror[expect]
    assert {"entailed", "contradicted", "independent"} <= seen  # the sample exercises the three consistent verdicts


@pytest.mark.acceptance(engine="reasoning", kind="edge",
                        reference="ex falso: an inconsistent KB is reported as kb_inconsistent with a minimal core, "
                                  "never as 'entailed'; inconsistent background is flagged separately")
def test_inconsistent_premises_are_not_conclusions(run):
    out = run("reasoning", "entailment", knowledge_base={"a": "p", "b": "q -> not p", "c": "q", "d": "r"},
              query="r").outputs
    # {a, b, c} is the unique minimal unsatisfiable subset (p, q -> not p, q); d is irrelevant.
    assert out["verdict"] == "kb_inconsistent" and out["kb_consistent"] is False
    assert sorted(out["inconsistent_core"]) == ["a", "b", "c"]
    assert "entailed" not in out and "proof_premises" not in out

    cc = run("reasoning", "consistency_check", statements={"a": "p", "b": "q -> not p", "c": "q", "d": "r"})
    o = cc.outputs
    assert o["consistent"] is False and sorted(o["minimal_conflict"]) == ["a", "b", "c"]
    assert len(o["minimum_repair_drop"]) == 1 and o["minimum_repair_drop"][0] in {"a", "b", "c"}
    assert {c["name"]: c["passed"] for c in cc.validation.checks}["consistent"] is False

    bg = run("reasoning", "consistency_check", statements={"a": "q"}, background=["p", "not p"]).outputs
    assert bg["consistent"] is False and bg["background_inconsistent"] is True and bg["minimal_conflict"] == []


@pytest.mark.acceptance(engine="reasoning", kind="edge",
                        reference="operators outside the documented grammar (quantifiers, %, **, ^, function calls, "
                                  "ternary, unknown AST op, non-boolean premise) are rejected with an error, not "
                                  "silently read as a different formula")
def test_unsupported_operators_rejected(run):
    for f in ["forall x . p", "p % q", "p ** q", "p ^ q", "sin(x) > 0", "p ? q : r"]:
        r = run("reasoning", "entailment", expect_success=False, knowledge_base=[f], query="p")
        assert r.status.value == "failed" and r.errors and "UnsafeExpressionError" in r.errors[0], f
        assert r.outputs == {}
    ast = run("reasoning", "entailment", expect_success=False,
              knowledge_base=[{"op": "pow", "args": [{"var": "p"}, {"var": "q"}]}], query="p")
    assert ast.status.value == "failed" and "unknown operator 'pow'" in ast.errors[0]
    nb = run("reasoning", "entailment", expect_success=False, knowledge_base=["x + 1"], query="p", types={"x": "int"})
    assert nb.status.value == "failed" and "not boolean" in nb.errors[0]
    ty = run("reasoning", "constraint_reasoning", expect_success=False, constraints=["x > 1"], types={"x": "complex"})
    assert ty.status.value == "failed"


@pytest.mark.acceptance(engine="reasoning", kind="edge",
                        reference="Fermat n=3 (x^3 + y^3 = z^3 has no positive integer solutions) is beyond z3's "
                                  "nonlinear integer reasoning: the outcome must be 'unknown', kept apart from 'unsat' "
                                  "(false) and from a model, labelled undecided, while what linear reasoning settles "
                                  "is still proved")
def test_unknown_is_kept_separate_from_false(run):
    cons = ["x*x*x + y*y*y == z*z*z", "x >= 1", "y >= 1", "z >= 1"]
    types = {"x": "int", "y": "int", "z": "int"}
    cr = run("reasoning", "constraint_reasoning", constraints=cons, types=types, timeout_ms=200)
    o = cr.outputs
    assert o["status"] == "unknown" and "model" not in o and "unsat_core" not in o
    assert "unknown" in o["note"]
    chk = {c["name"]: c for c in cr.validation.checks}["decided"]
    assert chk["passed"] is False and chk["severity"] == "warning"

    assert o["epistemic_status"] == "undecided" and o["reason_unknown"]  # never labelled formally derived

    # Entailment reports 'unknown' as a verdict of its own (not entailed, contradicted or independent; not an error)
    en = run("reasoning", "entailment", knowledge_base=cons, query="x > 100", types=types, timeout_ms=200)
    e = en.outputs
    assert (e["verdict"], e["entailed"], e["negation_entailed"], e["epistemic_status"]) == ("unknown", None, None,
                                                                                              "undecided")
    assert {c["name"]: c for c in en.validation.checks}["decided"]["passed"] is False
    # ... but a query the premises settle by linear reasoning is proved even though the KB itself is undecided
    proved = run("reasoning", "entailment", knowledge_base=cons, query="x + y >= 2", types=types, timeout_ms=200).outputs
    assert proved["verdict"] == "entailed" and proved["epistemic_status"] == "formally_derived"
    assert proved["kb_consistent"] is None
    refuted = run("reasoning", "entailment", knowledge_base=cons, query="z < 1", types=types, timeout_ms=200).outputs
    assert refuted["verdict"] == "contradicted" and refuted["negation_entailed"] is True
    cc = run("reasoning", "consistency_check", statements={f"s{i}": c for i, c in enumerate(cons)}, types=types,
             timeout_ms=200).outputs
    assert cc["consistent"] is None and cc["verdict"] == "unknown" and cc["epistemic_status"] == "undecided"

    # Control: the decidable linear version of the same question is answered definitively.
    lin = run("reasoning", "constraint_reasoning", constraints=["x + y == z", "x >= 1", "y >= 1", "z <= 1"], types=types)
    assert lin.outputs["status"] == "unsat" and sorted(lin.outputs["unsat_core"]) == ["s0", "s1", "s2", "s3"]
