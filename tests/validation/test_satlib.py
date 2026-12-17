"""External validation of formal_verification.sat_solve against SATLIB's published satisfiability labels.

The archives are not in the repository; run ``python scripts/fetch_satlib.py`` to cache them. Tests that need them
skip otherwise. The full run (all 4,298 instances, two solvers) is in docs/EXTERNAL_VALIDATION.md.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "validation" / "satlib.py"
_spec = importlib.util.spec_from_file_location("satlib", _PATH)
S = importlib.util.module_from_spec(_spec)
sys.modules["satlib"] = S
_spec.loader.exec_module(S)

FETCHED = S.missing_or_changed() == {}
needs_files = pytest.mark.skipif(not FETCHED, reason="SATLIB archives not cached: python scripts/fetch_satlib.py")
pytest.importorskip("pysat")


def test_manifest_records_source_and_hash():
    man = json.loads((S.ROOT / "MANIFEST.json").read_text())
    assert "Not stored in this repository" in man["license"]
    assert set(man["files"]) == {f"{s}.tar.gz" for s in S.RANDOM_SETS + S.DIMACS_SETS}
    assert all(len(m["sha256"]) == 64 for m in man["files"].values())


def test_reader_is_strict_and_repairs_only_what_the_header_confirms():
    ok = S.read_cnf("c x\np cnf 3 2\n1 -2\n 3 0\n-1 0\n%\n0\n")
    assert ok["clauses"] == [[1, -2, 3], [-1]] and ok["repairs"] == []
    trailing = S.read_cnf("p cnf 2 2\n1 2 0\n-1 0\n0\n")  # PRET files end like this
    assert trailing["clauses"] == [[1, 2], [-1]] and trailing["repairs"]
    by_line = S.read_cnf("p cnf 3 3\n1 2\n-1 3 0\n2 -3 0\n")  # dubois100 has lines like the first
    assert by_line["clauses"] == [[1, 2], [-1, 3], [2, -3]] and "1 lines lack" in by_line["repairs"][0]
    for bad in ["p cnf 2 2\n1 2 0\n", "p cnf 1 1\n2 0\n", "1 0\np cnf 1 1\n", "p cnf 2 1\n1 x 0\n", "p cnf 2 2\n0\n1 0\n"]:
        with pytest.raises(S.CNFError):
            S.read_cnf(bad)


@needs_files
def test_instance_counts_and_labels_match_the_satlib_listing():
    counts = {}
    for inst in S.instances():
        sat, unsat = counts.get(inst["set"], (0, 0))
        counts[inst["set"]] = (sat + (inst["label"] == "SAT"), unsat + (inst["label"] == "UNSAT"))
    assert counts == S.LISTED


@needs_files
def test_repairs_are_the_known_ones():
    repaired = {i["name"] for i in S.instances(S.DIMACS_SETS) if i["repairs"]}
    assert repaired == {"dubois100"} | {f"pret{n}_{k}" for n in (60, 150) for k in (25, 40, 60, 75)}


@needs_files
@pytest.mark.parametrize("sets,limit", [(("uf50-218", "uuf50-218", "uf100-430", "uuf100-430"), 100),
                                        (("aim", "dubois", "pret"), None), (("uf250-1065", "uuf250-1065"), 3)])
def test_sat_solve_agrees_with_published_labels(registry, sets, limit):
    seen = {}
    for inst in S.instances(sets):
        seen[inst["set"]] = seen.get(inst["set"], 0) + 1
        if limit and seen[inst["set"]] > limit:
            continue
        row = S.run(registry, inst)
        assert row["status"] == "succeeded" and row["agrees"], row
        assert row.get("model_checked", True), row


@needs_files
def test_pigeon_hole_small_instances(registry):
    for inst in S.instances(("pigeon-hole",)):
        if inst["name"] in ("hole6", "hole7", "hole8"):
            assert S.run(registry, inst)["result"] == "UNSAT"
