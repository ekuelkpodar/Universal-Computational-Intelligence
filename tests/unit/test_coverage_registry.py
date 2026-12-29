"""The coverage registry counts only what ran, and the CI check fails on missing mappings and unrun required tests."""

import copy

import pytest
from ucip.core.registry import get_registry
from ucip.coverage.registry import build, load_matrix, problems


@pytest.fixture(scope="module")
def catalog():
    return get_registry().describe_all()


def _trace(**tests):
    return {"tests": tests}


def _acc(engine, kind, outcome="passed", calls=None):
    return {"calls": calls or {}, "outcome": outcome, "acceptance": {"engine": engine, "kind": kind, "reference": "r"}}


def test_one_engine_test_does_not_certify_other_algorithms(catalog):
    md = next(m for m in catalog if m.id == "mathematical")
    first, second = md.algorithms[0].id, md.algorithms[1].id
    t = _trace(**{"tests/engines/test_mathematical.py::t": {"calls": {f"mathematical.{first}": ["succeeded"]},
                                                           "outcome": "passed", "acceptance": None}})
    reg = build(t, catalog=catalog, matrix=load_matrix(), revision="abc")
    by = {a["key"]: a for a in reg["algorithms"]}
    assert by[f"mathematical.{first}"]["tests"] and by[f"mathematical.{first}"]["last_successful_revision"] == "abc"
    assert by[f"mathematical.{second}"]["gaps"][0] == "no test executed this algorithm"
    assert by[f"mathematical.{first}"]["test_types"] == ["unit"]
    assert "no reference, metamorphic or validation test" in by[f"mathematical.{first}"]["gaps"]


def test_ci_check_fails_on_missing_mapping_unrun_required_tests_and_rows_without_acceptance(catalog):
    m = load_matrix()
    m2 = copy.deepcopy(m)
    m2["rows"] = [r for r in m2["rows"] if r["engine"] != "graph"]
    m2["rows"][0]["required_tests"] = ["tests/x.py::never_ran"]
    reg = build(_trace(), catalog=catalog, matrix=m2, revision="abc")
    p = problems(reg)
    assert "engine graph has no row in coverage/acceptance.json" in p
    assert any("never_ran did not pass (outcome: not run)" in x for x in p)
    assert any(x.endswith("no passing edge-case acceptance test ran") for x in p)


def test_rows_pass_with_reference_and_edge_and_regressions_are_caught(catalog):
    m = copy.deepcopy(load_matrix())
    for r in m["rows"]:
        r["required_tests"] = []  # this synthetic trace holds none of the real required tests
    tests = {}
    for md in catalog:
        tests[f"tests/acceptance/a.py::{md.id}_ref"] = _acc(md.id, "metamorphic", calls={f"{md.id}.{md.algorithms[0].id}": ["succeeded"]})
        tests[f"tests/acceptance/a.py::{md.id}_edge"] = _acc(md.id, "edge")
    reg = build(_trace(**tests), catalog=catalog, matrix=m, revision="r1")
    assert problems(reg) == []
    tests.pop(f"tests/acceptance/a.py::{catalog[0].id}_ref")
    reg2 = build(_trace(**tests), catalog=catalog, matrix=m, revision="r2", previous=reg)
    p = problems(reg2, reg)
    assert any("had executed tests at r1, none ran now" in x for x in p)
    assert any("no passing reference or metamorphic" in x for x in p)
    failing = {**tests, f"tests/acceptance/a.py::{catalog[1].id}_edge": _acc(catalog[1].id, "edge", outcome="failed")}
    assert any(x.startswith(f"{catalog[1].id}: no passing edge") for x in problems(build(_trace(**failing), catalog=catalog,
                                                                                        matrix=m, revision="r3")))


def test_matrix_covers_the_review_table():
    m = load_matrix()
    assert len(m["rows"]) == 40 and len({r["engine"] for r in m["rows"]}) == 40
    assert all(r["proposed_test"] for r in m["rows"])
