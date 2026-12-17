import numpy as np
import pytest

SQ1 = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}
SQ2_WKT = "POLYGON ((0.5 0.5, 1.5 0.5, 1.5 1.5, 0.5 1.5, 0.5 0.5))"


def test_geometry_intersection_benchmark(run):
    r = run("spatial", "geometry_operations", a=SQ1, b=SQ2_WKT,
            operations=["area", "intersection", "union", "intersects", "contains", "distance", "buffer"], buffer_distance=1)
    res = r.outputs["results"]
    assert abs(res["area"] - 1) < 1e-12 and abs(res["intersection_area"] - 0.25) < 1e-12
    assert abs(res["union_area"] - 1.75) < 1e-12 and res["intersects"] and not res["contains"] and res["distance"] == 0
    assert abs(res["buffer_area"] - (1 + 4 + np.pi)) < 0.01  # Minkowski sum of unit square and unit disk


def test_wgs84_utm_round_trip(run):
    pts = [[10.0, 50.0], [10.5, 50.2], [9.7, 49.9]]
    r = run("spatial", "coordinate_transform", points=pts, target_crs="auto_utm")
    o = r.outputs
    assert o["target_crs_input"] == "EPSG:32632" and o["round_trip_max_abs_error"] < 1e-6
    assert o["target_crs"]["is_projected"] and o["source_crs"]["epsg"] == 4326
    # central meridian of zone 32 is 9E: point at lon 9 has easting 500000
    c = run("spatial", "coordinate_transform", points=[[9.0, 0.0]], target_crs="EPSG:32632")
    assert abs(c.outputs["points"][0][0] - 500000) < 1e-6 and abs(c.outputs["points"][0][1]) < 1e-6


def test_transverse_mercator_far_from_central_meridian_is_flagged(run):
    """PROJ's tmerc is wrong by mm-m beyond ~60 degrees with a clean round trip (GeographicLib TM test set)."""
    near = run("spatial", "coordinate_transform", points=[[10.0, 50.0]], target_crs="EPSG:32632")
    assert near.outputs["max_degrees_from_central_meridian"] == pytest.approx(1.0)
    assert all(c["passed"] for c in near.validation.checks)
    far = run("spatial", "coordinate_transform", points=[[70.0, 7.0]], target_crs="EPSG:32632")
    flagged = {c["name"]: c for c in far.validation.checks}["within_transverse_mercator_accuracy_domain"]
    assert not flagged["passed"] and flagged["severity"] == "warning" and far.warnings
    back = run("spatial", "coordinate_transform", points=[[500000.0, 5500000.0]], source_crs="EPSG:32632",
               target_crs="EPSG:4326")  # projected source: the check uses the source CRS's central meridian
    assert back.outputs["max_degrees_from_central_meridian"] < 1e-9


def test_moran_checkerboard_is_minus_one(run):
    board = (np.indices((8, 8)).sum(0) % 2).ravel().astype(float)
    r = run("spatial", "spatial_autocorrelation", values=board.tolist(), grid_shape=[8, 8], weights="rook",
            n_permutations=199)
    assert abs(r.outputs["morans_i"] + 1) < 1e-12 and r.outputs["gearys_c"] > 1.5
    assert r.outputs["p_permutation_i"] <= 0.01
    # smooth gradient -> strong positive autocorrelation
    g = np.add.outer(np.arange(8), np.arange(8)).ravel().astype(float)
    r2 = run("spatial", "spatial_autocorrelation", values=g.tolist(), grid_shape=[8, 8], weights="queen", n_permutations=99)
    assert r2.outputs["morans_i"] > 0.7 and r2.outputs["gearys_c"] < 0.3
    # reproducible permutation p-values
    r3 = run("spatial", "spatial_autocorrelation", values=g.tolist(), grid_shape=[8, 8], weights="queen", n_permutations=99)
    assert r3.outputs["p_permutation_i"] == r2.outputs["p_permutation_i"]


def test_geodesics_and_index(run):
    # London -> Paris ~ 343.5 km (Vincenty ~ 343.9)
    r = run("spatial", "geodesic_distance", origins=[[-0.1278, 51.5074]], destinations=[[2.3522, 48.8566]])
    assert abs(r.outputs["geodesic_km"][0] - 343.9) < 1.0 and abs(r.outputs["haversine_km"][0] - 343.5) < 1.0
    q = run("spatial", "spatial_index_query", points=[[0, 0], [1, 0], [5, 5]], queries=[[0.9, 0.1]], k=2, radius=1.5)
    assert q.outputs["knn_indices"][0] == [1, 0] and q.outputs["radius_indices"][0] == [0, 1]
    g = run("spatial", "spatial_index_query", points=[[0, 0], [0, 1]], queries=[[0, 0.5]], k=1, geographic=True)
    assert abs(g.outputs["knn_distances"][0][0] - 0.5 * np.pi / 180 * 6371.0088) < 1e-6


def test_spatial_join_and_clustering(run):
    j = run("spatial", "spatial_join", points=[[0.2, 0.2], [0.7, 0.7], [3, 3]], polygons={"a": SQ1, "b": SQ2_WKT})
    assert j.outputs["assignments"][0] == "a" and set(j.outputs["assignments"][1]) == {"a", "b"}
    assert j.outputs["assignments"][2] is None and j.outputs["counts"] == {"a": 2, "b": 1}
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal([10, 50], 0.01, (30, 2)), rng.normal([11, 51], 0.01, (30, 2)), [[0, 0]]])
    c = run("spatial", "spatial_clustering", points=pts.tolist(), eps=5, min_samples=4)
    assert c.outputs["n_clusters"] == 2 and c.outputs["n_noise"] == 1


def test_interpolation_methods(run):
    rng = np.random.default_rng(1)
    C = rng.uniform(0, 10, (80, 2))
    z = 2 * C[:, 0] + C[:, 1]
    T = [[5.0, 5.0], [2.0, 7.0]]
    truth = [15.0, 11.0]
    for m in ["idw", "ordinary_kriging", "griddata_linear"]:
        r = run("spatial", "interpolation", coordinates=C.tolist(), values=z.tolist(), targets=T, method=m,
                variogram_model="gaussian", cross_validate=(m != "griddata_linear"))
        tol = 1.5 if m == "idw" else 0.2
        assert np.allclose(r.outputs["predictions"], truth, atol=tol), (m, r.outputs["predictions"])
    k = run("spatial", "interpolation", coordinates=C.tolist(), values=z.tolist(), targets=[C[0].tolist()],
            method="ordinary_kriging", cross_validate=False)
    assert abs(k.outputs["predictions"][0] - z[0]) < 1e-6  # exact interpolator at data points (zero nugget limit)


def test_hotspots_network_raster(run):
    g = np.zeros((10, 10))
    g[:3, :3] = 10
    gi = run("spatial", "getis_ord_gi_star", values=g.ravel().tolist(), grid_shape=[10, 10], weights="queen")
    assert gi.outputs["labels"][11] == "hot" and gi.outputs["n_hot"] >= 4
    nodes = {"a": [0, 0], "b": [1, 0], "c": [2, 0], "d": [10, 0]}
    n = run("spatial", "geographic_network", nodes=nodes, geographic=False, threshold=1.1, opportunities={"c": 5, "d": 7},
            facilities=["c"], accessibility_cutoff=2.0)
    o = n.outputs
    assert o["n_components"] == 2 and o["nearest_facility"]["a"]["network_distance"] == 2.0
    assert o["cumulative_opportunities"]["a"] == 5 and o["unreachable_from_all_facilities"] == ["d"]
    x = np.arange(6, dtype=float)
    plane = np.tile(2 * x, (5, 1))  # z increases eastward
    r = run("spatial", "raster_analysis", array=plane.tolist(), zones=[[0] * 3 + [1] * 3] * 5, crs="EPSG:32632")
    assert np.allclose(r.outputs["slope_deg"], np.degrees(np.arctan(2)))
    assert np.allclose(r.outputs["aspect_deg"], 270)  # downslope faces west
    assert r.outputs["zonal_statistics"]["0"]["mean"] == 2.0 and r.outputs["geotransform"][1] == 1.0


def test_diffusion_heat_kernel(run):
    D, t = 0.5, 20.0
    r = run("spatial", "spatial_diffusion", nx=81, ny=81, diffusivity=D, t_final=t, sources=[[40, 40, 1.0]])
    o = r.outputs
    assert r.validation.state.value == "passed" and abs(o["final_mass"] - 1) < 1e-9
    assert abs(o["variance_x"] - 2 * D * t) / (2 * D * t) < 0.02
    kpp = run("spatial", "spatial_diffusion", nx=20, ny=20, t_final=5, reaction="r*u*(1-u)", parameters={"r": 1.0},
              initial=(np.full((20, 20), 0.01)).tolist())
    assert abs(np.mean(kpp.outputs["final_field"]) - 0.01 * np.e**5 / (1 - 0.01 + 0.01 * np.e**5)) < 1e-2


def test_knox_detects_interaction(run):
    rng = np.random.default_rng(2)
    C, T = [], []
    for _k in range(10):  # clusters close in space and time
        c, t0 = rng.uniform(0, 100, 2), rng.uniform(0, 100)
        for _ in range(5):
            C.append((c + rng.normal(0, 1, 2)).tolist())
            T.append(t0 + rng.normal(0, 1))
    r = run("spatial", "spatiotemporal_test", coordinates=C, times=T, space_threshold=5, time_threshold=5, n_permutations=199)
    assert r.outputs["p_value_one_sided"] < 0.01
    m = run("spatial", "spatiotemporal_test", coordinates=C, times=T, test="mantel", n_permutations=99)
    assert m.outputs["statistic"] > 0


def test_invalid_geometry_rejected(run):
    r = run("spatial", "geometry_operations", expect_success=False, a="POLYGON ((0 0, 1 0", operations=["area"])
    assert r.status.value == "failed" and "invalid geometry" in r.errors[0]
