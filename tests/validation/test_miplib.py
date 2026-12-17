"""External validation of optimization.linear_program (MILP) against MIPLIB 2017 optimal values.

The files are not in the repository; run ``python scripts/fetch_miplib.py`` to cache them. Tests that need them skip
otherwise. See docs/EXTERNAL_VALIDATION.md for the full run, including the instances the solver does not finish.
"""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "validation" / "miplib.py"
_spec = importlib.util.spec_from_file_location("miplib", _PATH)
M = importlib.util.module_from_spec(_spec)
sys.modules["miplib"] = M
_spec.loader.exec_module(M)

FETCHED = M.missing_or_changed() == {}
needs_files = pytest.mark.skipif(not FETCHED, reason="MIPLIB files not cached: python scripts/fetch_miplib.py")
INSTANCES = M.instances()

# Solved to optimality in a few seconds in the measured run (docs/EXTERNAL_VALIDATION.md); kept short for the suite.
QUICK = ["neos-1425699", "blend2", "gr4x6", "enlight8", "p0201", "nexp-50-20-1-1", "22433", "gt2", "rlp1", "flugpl",
         "beavma", "neos-3611447-jijia", "neos-3611689-kaihu", "neos-3610040-iskar", "neos-5192052-neckar", "b-ball",
         "bppc8-02", "supportcase16", "supportcase14", "f2gap40400"]
# Not finished within the report's time limit; run briefly to check that the incumbent and the proven bound bracket
# the published optimum.
HARD = ["noswot", "pk1", "gen-ip002", "markshare1", "glass4", "ej"]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_manifest_records_licence_and_hashes():
    man = json.loads((M.ROOT / "MANIFEST.json").read_text())
    assert "Not stored in this repository" in man["license"]
    assert M.SOLU in man["files"] and len(INSTANCES) == 55 == len(M.SIZES)
    assert set(INSTANCES) == set(M.SIZES)
    assert all(len(m["sha256"]) == 64 and m["url"].startswith("https://miplib.zib.de/") for m in man["files"].values())


def test_significant_digits_and_bracket():
    assert M.significant_digits("0.33652753") == 8 and M.significant_digits("-41.00000885") == 10
    assert M.significant_digits("25508") == 5 and M.significant_digits("1.2e+05") == 2
    assert M.score_cap("288") == M.CAP and M.score_cap("0.33652753") == 8 and M.score_cap("2.5") == 2
    row = {"reference": "10", "objective": 12.0, "dual_bound": 9.0}
    assert M.bracket_ok(row) is True
    assert M.bracket_ok({**row, "objective": 9.9}) is False and M.bracket_ok({**row, "dual_bound": 10.1}) is False
    assert M.bracket_ok({"reference": "10", "objective": None, "dual_bound": None}) is None


def test_mps_reader_on_a_small_model():
    text = """NAME demo
ROWS
 N  obj
 L  c1
 G  c2
 E  c3
COLUMNS
    MARKER  'MARKER'  'INTORG'
    x  obj  1  c1  1
    x  c3  1
    MARKER  'MARKER'  'INTEND'
    y  obj  -2  c2  1
    y  c3  1
RHS
    rhs  c1  4  c2  1
    rhs  c3  3  obj  -5
RANGES
    rng  c1  2
BOUNDS
 UP bnd  y  2.5
 MI bnd  y
ENDATA
"""
    d = M.read_mps(text)
    assert d["shape"] == (3, 2) and d["integer"].tolist() == [True, False]
    assert d["c"].tolist() == [1, -2] and d["c0"] == 5
    assert d["row_lo"].tolist() == [2, 1, 3] and d["row_hi"].tolist()[0] == 4 and d["row_hi"][2] == 3
    assert d["bounds"] == [(0.0, None), (None, 2.5)]


@pytest.mark.parametrize("bad", ["NAME x\nROWS\n Q r\n", "NAME x\nSOS\n", "NAME x\nROWS\n N o\nCOLUMNS\n x zz 1\n",
                                 "NAME x\nROWS\n N o\nCOLUMNS\n x o 1\nBOUNDS\n SC b x 3\n"])
def test_mps_reader_refuses_what_it_does_not_handle(bad):
    with pytest.raises(M.MPSError):
        M.read_mps(bad)


@needs_files
@pytest.mark.parametrize("name", INSTANCES)
def test_reader_reproduces_published_sizes(name):
    assert M.counts(M.load(name)) == M.SIZES[name]


@needs_files
@pytest.mark.parametrize("name", QUICK)
def test_optimum_matches_miplib(registry, name):
    r = M.run(registry, name, M.optimal_values()[name], time_limit_s=60)
    assert r["status"] == "optimal", r
    assert r["lre"] >= 6, r
    assert r["max_violation"] <= 1e-6 and r["max_integrality_violation"] <= 1e-6, r


@needs_files
@pytest.mark.parametrize("name", HARD)
def test_bounds_bracket_the_optimum_when_stopped_early(registry, name):
    r = M.run(registry, name, M.optimal_values()[name], time_limit_s=3)
    assert r["status"] in {"optimal", "time_or_node_limit"}, r
    assert r["bracket_ok"] is not False, r
