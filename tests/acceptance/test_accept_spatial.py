"""Acceptance tests for the spatial engine: coordinate round trips near projection limits and the antimeridian, reported
units and invalid regions."""

import numpy as np
import pytest

pytest.importorskip("pyproj")

A_WGS84 = 6378137.0  # semi-major axis (m); also the sphere radius of EPSG:3857
MERC_LAT_MAX = float(np.degrees(2 * np.arctan(np.exp(np.pi)) - np.pi / 2))  # 85.0511287798..., where y = pi * R
FT_US = 1200.0 / 3937.0  # metres per US survey foot (exact definition)


@pytest.mark.acceptance(engine="spatial", kind="reference",
                        reference="spherical Mercator closed form x = R lon, y = R ln tan(pi/4 + lat/2) (EPSG:3857, "
                                  "R = 6378137 m) at the latitude limit and the antimeridian; UTM central-meridian offset "
                                  "wraps across +-180")
def test_web_mercator_limits_and_antimeridian_round_trip(run):
    pts = np.array([[180.0, MERC_LAT_MAX], [-180.0, -MERC_LAT_MAX], [179.999999, 85.0], [-179.999999, -60.0],
                    [0.0, 0.0]])
    r = run("spatial", "coordinate_transform", points=pts.tolist(), target_crs="EPSG:3857")
    o = r.outputs
    lam, phi = np.radians(pts[:, 0]), np.radians(pts[:, 1])
    ref = np.column_stack([A_WGS84 * lam, A_WGS84 * np.log(np.tan(np.pi / 4 + phi / 2))])
    np.testing.assert_allclose(o["points"], ref, rtol=0, atol=1e-6)
    # The square world: at the latitude limit y equals the antimeridian x = pi R.
    assert o["points"][0][1] == pytest.approx(np.pi * A_WGS84, abs=1e-3)
    assert o["round_trip_max_abs_error"] < 1e-9 and o["round_trip_error_units"] == ["degree", "degree"]
    assert o["source_crs"]["axis_units"] == ["degree", "degree"] and o["target_crs"]["axis_units"] == ["metre", "metre"]
    assert o["axis_order"].startswith("x/lon")

    # UTM zone 60S (central meridian 177E) for points on both sides of the antimeridian: the offset from the central
    # meridian must wrap (179.9E -> 2.9 deg, 179.9W -> 3.1 deg), not be 356.9 deg.
    z = run("spatial", "coordinate_transform", points=[[179.9, -17.0], [-179.9, -17.2]], target_crs="EPSG:32760")
    assert z.outputs["max_degrees_from_central_meridian"] == pytest.approx(3.1, abs=1e-9)
    assert z.outputs["round_trip_max_abs_error"] < 1e-9
    # 179.9W is outside zone 60's declared area of use (174E..180E): exactly that point is reported, nothing else fails
    from pyproj import CRS

    a = CRS.from_epsg(32760).area_of_use
    assert (a.west, a.east) == (174.0, 180.0) and z.outputs["points_outside_target_area_of_use"] == 1
    assert {c["name"] for c in z.validation.checks if not c["passed"]} == {"within_target_area_of_use"}


@pytest.mark.acceptance(engine="spatial", kind="metamorphic",
                        reference="unit change: NAD83 / NY Long Island in US survey feet (EPSG:2263) = metres (EPSG:32118) "
                                  "/ (1200/3937); geodesics invariant under rotation about the polar axis across the "
                                  "antimeridian; equatorial arcs equal a * dlon (ellipsoid) and R * dlon (sphere)")
def test_units_and_antimeridian_geodesic_invariance(run):
    pts = [[-73.9, 40.7], [-72.5, 40.9], [-74.2, 40.55]]
    ft = run("spatial", "coordinate_transform", points=pts, target_crs="EPSG:2263").outputs
    m = run("spatial", "coordinate_transform", points=pts, target_crs="EPSG:32118").outputs
    assert ft["target_crs"]["axis_units"] == ["US survey foot", "US survey foot"]
    assert m["target_crs"]["axis_units"] == ["metre", "metre"]
    np.testing.assert_allclose(np.asarray(ft["points"]) * FT_US, m["points"], atol=1e-6)

    rng = np.random.default_rng(9)
    o = np.column_stack([rng.uniform(170, 180, 20), rng.uniform(-60, 60, 20)])
    d = np.column_stack([rng.uniform(-180, -170, 20), rng.uniform(-60, 60, 20)])
    base = run("spatial", "geodesic_distance", origins=o.tolist(), destinations=d.tolist()).outputs
    for shift in (-175.0, 90.0):
        so, sd = o.copy(), d.copy()
        so[:, 0] = (o[:, 0] + shift + 180.0) % 360.0 - 180.0
        sd[:, 0] = (d[:, 0] + shift + 180.0) % 360.0 - 180.0
        sh = run("spatial", "geodesic_distance", origins=so.tolist(), destinations=sd.tolist()).outputs
        np.testing.assert_allclose(sh["geodesic_km"], base["geodesic_km"], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(sh["haversine_km"], base["haversine_km"], rtol=1e-12, atol=1e-9)
    # Independent haversine with the longitude difference taken the short way across the antimeridian.
    lat1, lat2 = np.radians(o[:, 1]), np.radians(d[:, 1])
    dlon = np.radians((d[:, 0] + 360.0) - o[:, 0])
    hav = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    np.testing.assert_allclose(base["haversine_km"], 2 * 6371.0088 * np.arcsin(np.sqrt(hav)), rtol=1e-10)

    eq = run("spatial", "geodesic_distance", origins=[[179.5, 0.0]], destinations=[[-179.5, 0.0]]).outputs
    # On the equator a short geodesic runs along the equator: s = a * dlon; on the sphere s = R * dlon.
    assert eq["geodesic_km"][0] == pytest.approx(A_WGS84 * np.radians(1.0) / 1000, abs=1e-9)
    assert eq["haversine_km"][0] == pytest.approx(6371.0088 * np.radians(1.0), abs=1e-9)
    assert eq["forward_azimuth_deg"][0] == pytest.approx(90.0)


@pytest.mark.acceptance(engine="spatial", kind="edge",
                        reference="invalid inputs and regions: lon outside [-180, 180] rejected; unknown CRS rejected; "
                                  "non-finite projection result (lat 95) rejected; far-from-central-meridian TM flagged")
def test_invalid_coordinates_and_regions(run):
    r = run("spatial", "geodesic_distance", expect_success=False, origins=[[181.0, 0.0]], destinations=[[0.0, 0.0]])
    assert r.status.value == "failed" and any("[lon, lat]" in e for e in r.errors)
    r = run("spatial", "coordinate_transform", expect_success=False, points=[[0.0, 0.0]], target_crs="EPSG:99999")
    assert r.status.value == "failed" and any("invalid CRS" in e for e in r.errors)
    r = run("spatial", "coordinate_transform", expect_success=False, points=[[10.0, 95.0]], target_crs="EPSG:3857")
    assert r.status.value == "failed" and any("non-finite" in e for e in r.errors)
    far = run("spatial", "coordinate_transform", points=[[-100.0, 10.0]], target_crs="EPSG:32632")
    chk = {c["name"]: c for c in far.validation.checks}["within_transverse_mercator_accuracy_domain"]
    assert chk["passed"] is False and chk["severity"] == "warning"
    assert far.outputs["max_degrees_from_central_meridian"] == pytest.approx(109.0)
    # Near-pole polar stereographic round trip stays accurate.
    pol = run("spatial", "coordinate_transform", points=[[45.0, -89.9999], [-135.0, -89.99]], target_crs="EPSG:3031")
    assert pol.outputs["round_trip_max_abs_error"] < 1e-6


@pytest.mark.acceptance(engine="spatial", kind="edge",
                        reference="pyproj area of use of EPSG:3857 (south/north bound 85.06 deg) vs input latitude")
def test_points_outside_area_of_use_are_flagged(run):
    from pyproj import CRS

    aou = CRS.from_epsg(3857).area_of_use
    assert aou.north < 89.0
    r = run("spatial", "coordinate_transform", points=[[10.0, 89.0]], target_crs="EPSG:3857")
    flagged = r.warnings or any(not c["passed"] for c in r.validation.checks)
    assert flagged


@pytest.mark.acceptance(engine="spatial", kind="edge",
                        reference="UTM zone of a point cluster straddling the antimeridian is 60 or 1")
def test_auto_utm_zone_across_antimeridian(run):
    r = run("spatial", "coordinate_transform", points=[[179.9, -17.0], [-179.9, -17.2]], target_crs="auto_utm")
    assert r.outputs["target_crs_input"] in ("EPSG:32760", "EPSG:32701")


@pytest.mark.acceptance(engine="spatial", kind="edge",
                        reference="at a pole every longitude names the same point and PROJ's inverse returns lon 0: the "
                                  "round trip must compare positions (wrapped dlon * cos(lat)), not raw longitudes, so "
                                  "the exact pole passes with a ~0 error; 180 and -180 are the same meridian")
def test_exact_pole_round_trip_compares_positions(run):
    for crs, lat in (("EPSG:3031", -90.0), ("EPSG:3413", 90.0)):
        r = run("spatial", "coordinate_transform", points=[[45.0, lat], [-135.0, lat], [10.0, lat * 0.9999]],
                target_crs=crs)
        o = r.outputs
        assert o["round_trip_raw_max_abs_error"] > 40  # the longitude really comes back different ...
        assert o["round_trip_max_abs_error"] < 1e-6  # ... but the point is the same
        assert {c["name"]: c["passed"] for c in r.validation.checks}["round_trip"]
    # the antimeridian: 180 and -180 are one meridian
    r = run("spatial", "coordinate_transform", points=[[180.0, 10.0], [-180.0, -10.0]], target_crs="EPSG:3857")
    assert r.outputs["round_trip_max_abs_error"] < 1e-9
    # away from the poles the positional error is the raw error, longitude scaled by cos(lat) <= 1
    r = run("spatial", "coordinate_transform", points=[[12.0, 55.0], [-70.0, -33.0]], target_crs="EPSG:3857")
    assert r.outputs["round_trip_max_abs_error"] <= r.outputs["round_trip_raw_max_abs_error"] + 1e-15
