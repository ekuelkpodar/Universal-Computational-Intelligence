"""GeographicLib geodesic test set: score ``spatial.geodesic_distance`` against Karney's reference geodesics.

``GeodTest-short.dat.gz`` (10,000 WGS84 geodesics, 1/50 of the full test set) gives on each line lat1, lon1, azi1,
lat2, lon2, azi2, s12, a12, m12, S12, computed by direct geodesic calculation in 100-digit arithmetic (format and
accuracy as documented in GeographicLib's manual, section "Test data for geodesics"). lat1, azi1 and s12 are exact
by construction; lat2, lon2 and azi2 are accurate to about 1e-18 degrees. The file is not committed:
``scripts/fetch_geodtest.py`` caches it and this module checks the SHA-256 hash in
``validation/reference_data/geodtest/MANIFEST.json``.

The engine solves the inverse problem: given both end points it returns the distance and the azimuths at both
ends. The scores are the distance error in metres against s12, and the azimuth errors against azi1 and azi2
expressed as the sideways displacement they cause at the far end (error in radians times the reduced length m12).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent / "reference_data" / "geodtest"
CACHE = ROOT / "cache"
FILE = "GeodTest-short.dat.gz"


def manifest() -> dict[str, Any]:
    return json.loads((ROOT / "MANIFEST.json").read_text())


def missing_or_changed() -> dict[str, str]:
    bad = {}
    for rel, meta in manifest()["files"].items():
        path = CACHE / rel
        if not path.exists():
            bad[rel] = "not fetched"
        elif hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            bad[rel] = "sha256 mismatch"
    return bad


def load() -> np.ndarray:
    """(n, 10) array: lat1 lon1 azi1 lat2 lon2 azi2 s12 a12 m12 S12."""
    with gzip.open(CACHE / FILE, "rt") as f:
        rows = [[float(v) for v in ln.split()] for ln in f if ln.strip()]
    data = np.array(rows)
    if data.ndim != 2 or data.shape[1] != 10:
        raise ValueError(f"{FILE}: expected 10 columns per line")
    return data


def _angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def run(registry) -> dict[str, Any]:
    from ucip.core.schemas import EngineRequest

    d = load()
    lat1, lon1, azi1, lat2, lon2, azi2, s12 = (d[:, i] for i in range(7))
    inputs = {"origins": np.column_stack([lon1, lat1]).tolist(), "destinations": np.column_stack([lon2, lat2]).tolist(),
              "ellipsoid": "WGS84"}
    res = registry.get("spatial").execute(EngineRequest(engine_id="spatial", algorithm_id="geodesic_distance",
                                                        inputs=inputs))
    if res.status.value != "succeeded":
        return {"status": "failed", "error": res.errors[:1], "n": len(d)}
    o = res.outputs
    dist_m = np.asarray(o["geodesic_km"], float) * 1000.0
    err_s = np.abs(dist_m - s12)
    fwd = np.asarray(o["forward_azimuth_deg"], float)
    back = np.asarray(o["back_azimuth_deg"], float)  # azimuth at point 2 pointing back to point 1
    err_a1 = _angle_diff(fwd, azi1)
    err_a2 = _angle_diff(back + 180.0, azi2)
    hav_m = np.asarray(o["haversine_km"], float) * 1000.0
    pos = s12 > 0
    hav_rel = np.abs(hav_m[pos] - s12[pos]) / s12[pos]
    # An azimuth error moves the far end point sideways by about (error in radians) x |m12| (the reduced length):
    # nearly antipodal geodesics (m12 -> 0) have azimuths that the end points barely determine, so the azimuth
    # error in degrees can be large there while the geodesic is still right. Score the displacement in metres.
    m12 = np.abs(d[:, 8])
    disp1, disp2 = np.deg2rad(err_a1) * m12, np.deg2rad(err_a2) * m12
    worst = int(np.argmax(err_s))
    worst_az = int(np.argmax(err_a1))
    return {
        "status": "ok", "n": len(d),
        "s12_max_err_m": float(err_s.max()), "s12_p99_err_m": float(np.quantile(err_s, 0.99)),
        "s12_median_err_m": float(np.median(err_s)),
        "s12_worst": {"lat1": float(lat1[worst]), "azi1": float(azi1[worst]), "s12": float(s12[worst]),
                      "err_m": float(err_s[worst])},
        "azimuth_max_displacement_m": float(max(disp1.max(), disp2.max())),
        "azimuth_p99_displacement_m": float(max(np.quantile(disp1, 0.99), np.quantile(disp2, 0.99))),
        "azimuth_max_err_deg": float(max(err_a1.max(), err_a2.max())),
        "azimuth_worst": {"lat1": float(lat1[worst_az]), "a12": float(d[worst_az, 7]), "m12": float(d[worst_az, 8]),
                          "err_deg": float(err_a1[worst_az])},
        "haversine_max_rel_err": float(hav_rel.max()), "haversine_median_rel_err": float(np.median(hav_rel)),
        "engine_max_relative_difference": float(o["max_relative_difference"]),
    }


# ----------------------------------------------------------------------------- transverse Mercator
TM_FILE = "TMcoords.dat.gz"
TM_CRS = "+proj=tmerc +lat_0=0 +lon_0=0 +k=0.9996 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
TM_RANDOM = 250_000  # the first 250,000 lines: random in lat [0, 90], lon [0, 90] (GeographicLib manual)
TM_BANDS = [(0, 3), (3, 6), (6, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 70), (70, 80), (80, 90)]


def load_tm() -> np.ndarray:
    """(250000, 6) array: lat, lon, easting, northing, convergence, scale (WGS84, k0 = 0.9996, lon0 = 0)."""
    with gzip.open(CACHE / TM_FILE, "rt") as f:
        rows = []
        for ln in f:
            if len(rows) == TM_RANDOM:
                break
            rows.append([float(v) for v in ln.split()])
    data = np.array(rows)
    if data.shape != (TM_RANDOM, 6):
        raise ValueError(f"{TM_FILE}: expected {TM_RANDOM} lines of 6 columns")
    return data


def run_tm(registry) -> list[dict[str, Any]]:
    """Project the random points with ``spatial.coordinate_transform``, one request per band of longitude.

    The CRS is the test set's own (central meridian 0, scale 0.9996, no false easting or northing), so the
    longitude is the distance from the central meridian. Each band reports the position error in metres and
    whether the engine's round-trip check and transverse Mercator domain warning fired.
    """
    from ucip.core.schemas import EngineRequest

    d = load_tm()
    lat, lon, x, y = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    rows = []
    for lo, hi in TM_BANDS:
        m = (lon >= lo) & (lon < hi) if hi < 90 else (lon >= lo) & (lon <= hi)
        inputs = {"points": np.column_stack([lon[m], lat[m]]).tolist(), "source_crs": "EPSG:4326", "target_crs": TM_CRS}
        res = registry.get("spatial").execute(EngineRequest(engine_id="spatial", algorithm_id="coordinate_transform",
                                                            inputs=inputs))
        row: dict[str, Any] = {"band": (lo, hi), "n": int(m.sum())}
        if res.status.value != "succeeded":
            rows.append({**row, "status": "rejected", "error": str(res.errors[0])[:160] if res.errors else "?"})
            continue
        P = np.asarray(res.outputs["points"], float)
        err = np.hypot(P[:, 0] - x[m], P[:, 1] - y[m])
        checks = {c["name"]: c["passed"] for c in res.validation.checks}
        rows.append({**row, "status": "ok", "max_err_m": float(err.max()), "p99_err_m": float(np.quantile(err, 0.99)),
                     "median_err_m": float(np.median(err)), "n_over_1mm": int((err > 1e-3).sum()),
                     "round_trip_passed": checks.get("round_trip"),
                     "domain_warning": checks.get("within_transverse_mercator_accuracy_domain") is False})
    return rows
