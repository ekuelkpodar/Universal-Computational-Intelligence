"""External validation of spatial.geodesic_distance and coordinate_transform against GeographicLib's test sets.

The files are not in the repository; run ``python scripts/fetch_geodtest.py`` to cache them. Tests that need it skip
otherwise. Bounds sit a few times above the measured values (docs/EXTERNAL_VALIDATION.md).
"""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "validation" / "geodtest.py"
_spec = importlib.util.spec_from_file_location("geodtest", _PATH)
G = importlib.util.module_from_spec(_spec)
sys.modules["geodtest"] = G
_spec.loader.exec_module(G)

FETCHED = G.missing_or_changed() == {}
needs_file = pytest.mark.skipif(not FETCHED, reason="GeographicLib test files not cached: python scripts/fetch_geodtest.py")


def test_manifest_records_source_and_hash():
    man = json.loads((G.ROOT / "MANIFEST.json").read_text())
    assert "Not stored in this repository" in man["license"] and set(man["files"]) == {G.FILE, G.TM_FILE}
    for meta in man["files"].values():
        assert len(meta["sha256"]) == 64
        assert meta["url"].startswith("https://downloads.sourceforge.net/project/geographiclib/")


def test_angle_difference_wraps():
    assert G._angle_diff(np.array([179.0]), np.array([-179.0]))[0] == pytest.approx(2.0)
    assert G._angle_diff(np.array([0.5]), np.array([359.5]))[0] == pytest.approx(1.0)


@needs_file
def test_geodesics_match_reference(registry):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = G.run(registry)
    assert r["status"] == "ok" and r["n"] == 10000, r
    assert r["s12_max_err_m"] <= 3e-8, r  # measured 7.5e-9 m (2 ulp of a 1.7e7 m distance)
    assert r["azimuth_max_displacement_m"] <= 1e-8, r  # measured 3.2e-9 m
    assert r["haversine_max_rel_err"] <= 0.006, r  # the engine's own warning threshold; measured 0.0056
    assert r["engine_max_relative_difference"] == pytest.approx(r["haversine_max_rel_err"], rel=1e-6)


@needs_file
def test_transverse_mercator_by_distance_from_central_meridian(registry):
    """Measured: <= 2.1e-8 m within 45 degrees, 1.1e-5 m at 45-60, 4.7 mm at 60-70, 134 m at 70-80."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = {r["band"]: r for r in G.run_tm(registry)}
    assert sum(r["n"] for r in rows.values()) == G.TM_RANDOM
    for band, r in rows.items():
        lo = band[0]
        if lo < 45:
            assert r["status"] == "ok" and r["max_err_m"] <= 1e-7 and not r["domain_warning"], r
        elif lo < 60:
            assert r["status"] == "ok" and r["max_err_m"] <= 1e-4 and not r["domain_warning"], r
        else:
            # Beyond 60 degrees the result is either rejected or flagged; it must never pass silently.
            assert r["status"] == "rejected" or r["domain_warning"], r
