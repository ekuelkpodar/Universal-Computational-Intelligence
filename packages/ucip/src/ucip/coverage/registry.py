"""Build the algorithm coverage registry from a test-execution trace (roadmap M8).

The trace is written by ``tests/conftest.py`` when ``UCIP_COVERAGE_TRACE`` is set. For every test it holds:

* each ``engine.algorithm`` that the test executed in-process, with the result status of every call;
* the test's outcome;
* its ``acceptance`` marker, if it has one.

A test therefore counts for an algorithm only if it ran that algorithm. One passing engine test cannot
certify the engine's other algorithms. Jobs that run in a separate worker process are not traced.

For each algorithm the registry records:

* implementation status and dependency availability (live catalog);
* the tests that exercised it and their types;
* reference sources: the algorithm's declared references plus the references of acceptance tests that ran it;
* the supported range and known failures (from the engine's row in ``acceptance.json``);
* the last revision at which every test that exercised it passed;
* gaps.

For each engine row, the row from the review baseline is reconciled with the catalog, and the registry
records whether the row has a passing reference or metamorphic acceptance test and a passing edge test.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MATRIX = Path(__file__).with_name("acceptance.json")
SCHEMA = "ucip.coverage-registry/1"
PASSING = {"passed", "xfailed"}  # a strict xfail is a recorded known failure, not a pass of the property


def test_type(nodeid: str, acceptance: dict[str, Any] | None) -> str:
    if acceptance:
        return acceptance.get("kind", "acceptance")
    d = nodeid.split("/")[1] if nodeid.startswith("tests/") else ""
    return {"engines": "unit", "unit": "unit", "validation": "validation", "integration": "integration",
            "regression": "regression"}.get(d, "other")


def load_matrix(path: Path = MATRIX) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def build(trace: dict[str, Any], *, catalog: list[Any], matrix: dict[str, Any], revision: str | None,
          previous: dict[str, Any] | None = None) -> dict[str, Any]:
    tests = trace.get("tests", {})
    rows = {r["engine"]: r for r in matrix["rows"]}
    prev_alg = {a["key"]: a for a in (previous or {}).get("algorithms", [])}
    algorithms, engines = [], []
    for md in catalog:
        row = rows.get(md.id)
        eng_algs = []
        for a in md.algorithms:
            key = f"{md.id}.{a.id}"
            ran = {nid: rec for nid, rec in tests.items() if key in rec.get("calls", {})}
            types = sorted({test_type(nid, rec.get("acceptance")) for nid, rec in ran.items()})
            outcomes = {nid: rec.get("outcome") for nid, rec in ran.items()}
            refs = list(a.references) + sorted({rec["acceptance"]["reference"] for rec in ran.values()
                                                if (rec.get("acceptance") or {}).get("reference")})
            gaps = []
            if not ran:
                gaps.append("no test executed this algorithm")
            if not ({"reference", "metamorphic", "validation"} & set(types)):
                gaps.append("no reference, metamorphic or validation test")
            if "edge" not in types:
                gaps.append("no edge-case acceptance test")
            all_ok = bool(ran) and all(o in PASSING for o in outcomes.values())
            last_ok = revision if all_ok else (prev_alg.get(key) or {}).get("last_successful_revision")
            rec = {"key": key, "engine": md.id, "algorithm": a.id, "implementation": a.status.value,
                   "available": a.available, "missing_dependencies": list(a.missing), "backend": a.backend,
                   "tests": sorted(ran), "test_types": types,
                   "failing_tests": sorted(n for n, o in outcomes.items() if o not in PASSING),
                   "reference_sources": refs, "supported_range": (row or {}).get("supported_range"),
                   "known_failures": (row or {}).get("known_failures", []), "last_successful_revision": last_ok,
                   "gaps": gaps}
            algorithms.append(rec)
            eng_algs.append(rec)
        acc = {nid: rec for nid, rec in tests.items() if (rec.get("acceptance") or {}).get("engine") == md.id}
        kinds_ok = {rec["acceptance"].get("kind") for rec in acc.values() if rec.get("outcome") == "passed"}
        req = (row or {}).get("required_tests", [])
        engines.append({
            "engine": md.id, "mapped": row is not None,
            "review_status": (row or {}).get("review_status"), "catalog_status": md.status.value,
            "review_algorithm_count": (row or {}).get("review_algorithm_count"), "catalog_algorithm_count": len(md.algorithms),
            "proposed_test": (row or {}).get("proposed_test"),
            "acceptance_tests": {nid: {"kind": rec["acceptance"].get("kind"), "outcome": rec.get("outcome")}
                                 for nid, rec in sorted(acc.items())},
            "has_reference_or_metamorphic": bool({"reference", "metamorphic"} & kinds_ok),
            "has_edge": "edge" in kinds_ok,
            "required_tests": {t: (tests.get(t) or {}).get("outcome", "not run") for t in req},
            "algorithms_with_any_test": sum(bool(a["tests"]) for a in eng_algs),
            "algorithms_with_reference": sum(not any(g.startswith("no reference") for g in a["gaps"]) for a in eng_algs),
            "supported_range": (row or {}).get("supported_range"), "known_failures": (row or {}).get("known_failures", []),
            "gaps": (row or {}).get("gaps", [])})
    unknown_rows = sorted(set(rows) - {md.id for md in catalog})
    digest = hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest()
    return {"schema": SCHEMA, "revision": revision, "trace_sha256": digest,
            "n_tests_traced": len(tests), "n_algorithms": len(algorithms), "engines": engines,
            "unmapped_matrix_rows": unknown_rows, "algorithms": algorithms}


def problems(reg: dict[str, Any], previous: dict[str, Any] | None = None) -> list[str]:
    """What the CI check fails on."""
    out = [f"engine {e['engine']} has no row in coverage/acceptance.json" for e in reg["engines"] if not e["mapped"]]
    out += [f"acceptance.json row {r} names no engine in the catalog" for r in reg["unmapped_matrix_rows"]]
    for e in reg["engines"]:
        if not e["mapped"]:
            continue
        for t, o in e["required_tests"].items():
            if o != "passed" and not (o == "xfailed" and e["known_failures"]):
                out.append(f"{e['engine']}: required test {t} did not pass (outcome: {o})")
        if not e["has_reference_or_metamorphic"]:
            out.append(f"{e['engine']}: no passing reference or metamorphic acceptance test ran")
        if not e["has_edge"]:
            out.append(f"{e['engine']}: no passing edge-case acceptance test ran")
    if previous:
        before = {a["key"] for a in previous.get("algorithms", []) if a.get("tests")}
        now = {a["key"] for a in reg["algorithms"] if a["tests"]}
        out += [f"{k}: had executed tests at {previous.get('revision')}, none ran now" for k in sorted(before - now)
                if k in {a["key"] for a in reg["algorithms"]}]
    return out


def report_md(reg: dict[str, Any], probs: list[str]) -> str:
    algs = reg["algorithms"]
    n = len(algs)
    tested = sum(bool(a["tests"]) for a in algs)
    refd = sum(not any(g.startswith("no reference") for g in a["gaps"]) for a in algs)
    edged = sum("no edge-case acceptance test" not in a["gaps"] for a in algs)
    failing = [a for a in algs if a["failing_tests"]]
    L = ["# Scientific coverage registry", "",
         f"Revision `{reg['revision']}` · trace `{reg['trace_sha256'][:12]}` · {reg['n_tests_traced']} tests traced · "
         f"{n} algorithms in {len(reg['engines'])} engines.", "",
         "Generated by `python scripts/check_coverage.py`. A test counts for an algorithm only if it executed that "
         "algorithm (in-process trace). Jobs that ran in a separate worker process are not traced.", "",
         f"* Algorithms executed by at least one test: **{tested} / {n}**",
         f"* Algorithms with a reference, metamorphic or published-data validation test: **{refd} / {n}**",
         f"* Algorithms exercised by an edge-case acceptance test: **{edged} / {n}**",
         f"* Algorithms with a failing test in this trace: **{len(failing)}**", "",
         "## CI check", "", *(["Passed: every engine is mapped; every row has a passing reference or metamorphic test "
                              "and a passing edge test; every required test ran and passed."] if not probs else
                             [f"**Failed** ({len(probs)} problems):", "", *[f"- {p}" for p in probs]]), "",
         "## Engines", "",
         "| Engine | Review status | Catalog status | Algorithms (review → catalog) | Tested | With reference | Ref/metamorphic | Edge | Known failures |",
         "|---|---|---|---|---|---|---|---|---|"]
    for e in reg["engines"]:
        L.append(f"| {e['engine']} | {e['review_status']} | {e['catalog_status']} | {e['review_algorithm_count']} → "
                 f"{e['catalog_algorithm_count']} | {e['algorithms_with_any_test']} | {e['algorithms_with_reference']} | "
                 f"{'yes' if e['has_reference_or_metamorphic'] else '**no**'} | {'yes' if e['has_edge'] else '**no**'} | "
                 f"{len(e['known_failures'])} |")
    L += ["", "## Engine gaps and known failures", ""]
    for e in reg["engines"]:
        if e["gaps"] or e["known_failures"]:
            L.append(f"**{e['engine']}**: supported range: {e['supported_range'] or 'not stated'}")
            L += [f"- gap: {g}" for g in e["gaps"]] + [f"- known failure: {k}" for k in e["known_failures"]]
            L.append("")
    L += ["## Algorithms without any executed test", ""]
    L += [f"- `{a['key']}`" for a in algs if not a["tests"]] or ["- none"]
    L.append("")
    return "\n".join(L)
