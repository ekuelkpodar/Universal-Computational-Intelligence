"""External validation of optimization.linear_program against the Netlib LP optimal values.

The files are not in the repository; run ``python scripts/fetch_netlib_lp.py`` to cache them. Tests that need them
skip otherwise. Floors sit about half a digit below the measured agreement (docs/EXTERNAL_VALIDATION.md).
"""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "validation" / "netlib_lp.py"
_spec = importlib.util.spec_from_file_location("netlib_lp", _PATH)
L = importlib.util.module_from_spec(_spec)
sys.modules["netlib_lp"] = L
_spec.loader.exec_module(L)

FETCHED = L.missing_or_changed() == {}
needs_files = pytest.mark.skipif(not FETCHED, reason="Netlib LP files not cached: python scripts/fetch_netlib_lp.py")
PROBLEMS = L.problems()


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_manifest_records_licence_and_hashes():
    man = json.loads((L.ROOT / "MANIFEST.json").read_text())
    assert "CC-BY 4.0" in man["license"] and "Not stored in this repository" in man["license"]
    assert "readme" in man["files"] and len(PROBLEMS) == 41
    assert all(len(m["sha256"]) == 64 and m["url"].startswith("https://") for m in man["files"].values())


def test_lre():
    assert L.lre(1.0, 1.0) == L.CAP
    assert L.lre(1.0 + 1e-6, 1.0) == pytest.approx(6.0, abs=1e-6)


@needs_files
def test_readme_tables_parse():
    opt = L.optimal_values()
    assert len(opt) >= 90 and all(name in opt for name in PROBLEMS)
    assert opt["lp_afiro"]["minos"].startswith("-4.647") and opt["lp_afiro"]["cplex"] is None
    assert opt["lp_scagr7"]["cplex"] and opt["lp_scagr7"]["minos_mips"]
    assert opt["lp_forplan"]["cplex"] and opt["lp_forplan"]["minos_mips"] is None  # blank MINOS(MIPS) column


# Measured best agreement over the readme's references: 10.0 (ETAMACRO, vs CPLEX) to 11; FINNIS 6.2 (one reference).
FLOOR = {"lp_finnis": 5.7}


@needs_files
@pytest.mark.parametrize("name", PROBLEMS)
def test_optimum_matches_readme(registry, name):
    r = L.run(registry, name, L.optimal_values()[name])
    assert r["status"] == "optimal", r
    best = max(v for k, v in r.items() if k.startswith("lre_"))
    assert best >= FLOOR.get(name, 9.5), r
    assert r["max_violation"] <= 1e-6, r
