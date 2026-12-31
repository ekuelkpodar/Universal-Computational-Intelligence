"""Engine 16 — Spatial Analysis Engine: geometry operations, CRS transformations, geodesics, spatial
indexing and joins, spatial statistics (Moran's I, Geary's C, Getis-Ord Gi*), interpolation (IDW, ordinary
kriging, griddata), spatial clustering, geographic networks, raster analysis, spatial diffusion and
space-time interaction tests."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field
from scipy import stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array

EARTH_RADIUS_KM = 6371.0088  # IUGG mean radius
MAX_COORDS = 1_000_000
TM_ACCURATE_DEG = 60.0  # see coordinate_transform: PROJ transverse Mercator validated to < 1 mm within 67.8 degrees

Geometry = dict[str, Any] | str


def to_geom(g: Geometry, name: str = "geometry"):
    """GeoJSON-like dict or WKT string -> shapely geometry (no eval; bounded size)."""
    from shapely import wkt
    from shapely.geometry import shape

    try:
        geom = wkt.loads(g) if isinstance(g, str) else shape(g)
    except Exception as exc:  # noqa: BLE001 - shapely raises several types
        raise InputValidationError(f"{name}: invalid geometry ({exc})") from None
    import shapely

    if shapely.get_num_coordinates(geom) > MAX_COORDS:
        raise InputValidationError(f"{name}: too many coordinates")
    return geom


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _distance_matrix(C: np.ndarray, geographic: bool) -> np.ndarray:
    if geographic:
        return haversine_km(C[:, None, 0], C[:, None, 1], C[None, :, 0], C[None, :, 1])
    return np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1))


def _check_lonlat(C: np.ndarray):
    if np.any(np.abs(C[:, 0]) > 180) or np.any(np.abs(C[:, 1]) > 90):
        raise InputValidationError("geographic coordinates must be [lon, lat] in degrees")


def spatial_weights(coords: np.ndarray | None, kind: str, k: int = 4, band: float | None = None, power: float = 1.0,
                    grid_shape: tuple[int, int] | None = None, geographic: bool = False) -> np.ndarray:
    """Dense spatial weights matrix (not row-standardized), zero diagonal."""
    if grid_shape is not None:
        r, c = grid_shape
        n = r * c
        W = np.zeros((n, n))
        offs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if kind == "queen":
            offs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        elif kind != "rook":
            raise InputValidationError("grid weights must be 'rook' or 'queen'")
        for i in range(r):
            for j in range(c):
                for di, dj in offs:
                    a, b = i + di, j + dj
                    if 0 <= a < r and 0 <= b < c:
                        W[i * c + j, a * c + b] = 1.0
        return W
    if coords is None:
        raise InputValidationError("coordinates or grid_shape required")
    n = len(coords)
    if n > 5000:
        raise InputValidationError("dense weights limited to 5000 locations")
    D = _distance_matrix(coords, geographic)
    np.fill_diagonal(D, np.inf)
    if kind == "knn":
        if k >= n:
            raise InputValidationError("k must be < number of locations")
        W = np.zeros((n, n))
        idx = np.argsort(D, axis=1)[:, :k]
        W[np.arange(n)[:, None], idx] = 1.0
    elif kind == "distance_band":
        if band is None:
            raise InputValidationError("distance_band weights need 'band'")
        W = (D <= band).astype(float)
    elif kind == "inverse_distance":
        W = np.where(np.isfinite(D), 1.0 / np.maximum(D, 1e-12) ** power, 0.0)
        if band is not None:
            W[D > band] = 0
    else:
        raise InputValidationError(f"unknown weights kind '{kind}'")
    return W


def morans_i(x: np.ndarray, W: np.ndarray) -> float:
    z = x - x.mean()
    s0 = W.sum()
    return float(len(x) / s0 * (z @ W @ z) / (z @ z))


def gearys_c(x: np.ndarray, W: np.ndarray) -> float:
    z = x - x.mean()
    n, s0 = len(x), W.sum()
    return float((n - 1) * np.sum(W * (x[:, None] - x[None, :]) ** 2) / (2 * s0 * (z @ z)))


# --------------------------------------------------------------------------- inputs


class GeometryInputs(Inputs):
    a: Geometry = Field(..., description="GeoJSON geometry dict or WKT")
    b: Geometry | None = None
    operations: list[Literal["area", "length", "centroid", "bounds", "buffer", "intersection", "union", "difference",
                             "symmetric_difference", "contains", "within", "intersects", "touches", "distance",
                             "convex_hull", "is_valid", "hausdorff_distance"]] = Field(["area", "length"], max_length=20)
    buffer_distance: float = 0.0
    crs: str | None = Field(None, description="CRS of the coordinates (metadata; planar operations use its units)")


class TransformInputs(Inputs):
    points: list[tuple[float, float]] | list[tuple[float, float, float]] = Field(..., min_length=1, max_length=1_000_000)
    source_crs: str = Field("EPSG:4326", max_length=200)
    target_crs: str = Field(..., max_length=200, description="e.g. 'EPSG:32633' or 'auto_utm'")
    check_round_trip: bool = True


class GeodesicInputs(Inputs):
    origins: list[tuple[float, float]] = Field(..., min_length=1, max_length=1_000_000, description="[lon, lat] degrees")
    destinations: list[tuple[float, float]] = Field(..., min_length=1, max_length=1_000_000)
    ellipsoid: str = Field("WGS84", max_length=20)


class IndexInputs(Inputs):
    points: list[tuple[float, float]] = Field(..., min_length=1, max_length=1_000_000)
    queries: list[tuple[float, float]] = Field(..., min_length=1, max_length=100_000)
    k: int = Field(1, ge=1, le=1000)
    radius: float | None = Field(None, gt=0, description="radius query (km if geographic)")
    geographic: bool = Field(False, description="points are [lon, lat]; distances in km (great circle)")


class JoinInputs(Inputs):
    points: list[tuple[float, float]] = Field(..., min_length=1, max_length=1_000_000)
    polygons: dict[str, Geometry] = Field(..., min_length=1, max_length=100_000)
    predicate: Literal["within", "intersects"] = "within"


class AutocorrInputs(Inputs):
    values: list[float] = Field(..., min_length=4, max_length=5000)
    coordinates: list[tuple[float, float]] | None = None
    grid_shape: tuple[int, int] | None = Field(None, description="values are a row-major raster with this shape")
    weights: Literal["knn", "distance_band", "inverse_distance", "rook", "queen"] = "knn"
    k: int = Field(4, ge=1, le=100)
    band: float | None = Field(None, gt=0)
    geographic: bool = False
    row_standardize: bool = True
    n_permutations: int = Field(999, ge=0, le=20_000)


class GiInputs(AutocorrInputs):
    alpha: float = Field(0.05, gt=0, lt=1)
    weights: Literal["knn", "distance_band", "inverse_distance", "rook", "queen"] = "distance_band"


class InterpInputs(Inputs):
    coordinates: list[tuple[float, float]] = Field(..., min_length=3, max_length=5000)
    values: list[float]
    targets: list[tuple[float, float]] = Field(..., min_length=1, max_length=200_000)
    method: Literal["idw", "ordinary_kriging", "griddata_linear", "griddata_cubic", "griddata_nearest"] = "idw"
    power: float = Field(2.0, gt=0, le=10)
    variogram_model: Literal["spherical", "exponential", "gaussian"] = "spherical"
    n_lags: int = Field(12, ge=4, le=100)
    max_lag: float | None = Field(None, gt=0)
    cross_validate: bool = True


class ClusterInputs(Inputs):
    points: list[tuple[float, float]] = Field(..., min_length=2, max_length=200_000)
    eps: float = Field(..., gt=0, description="neighbourhood radius (km if geographic)")
    min_samples: int = Field(5, ge=1, le=10_000)
    geographic: bool = True


class NetInputs(Inputs):
    nodes: dict[str, tuple[float, float]] = Field(..., min_length=2, max_length=5000, description="id -> [x, y] or [lon, lat]")
    geographic: bool = True
    threshold: float = Field(..., gt=0, description="link nodes closer than this (km if geographic)")
    opportunities: dict[str, float] = Field({}, description="node -> opportunity mass (jobs, beds, ...)")
    facilities: list[str] = Field([], description="facility nodes for nearest-facility analysis")
    accessibility_cutoff: float | None = Field(None, gt=0, description="cumulative-opportunity network-distance cutoff")
    gravity_beta: float = Field(0.1, ge=0, description="gravity model exp(-beta d)")


class RasterInputs(Inputs):
    array: list[list[float]] = Field(..., min_length=3, max_length=5000)
    geotransform: tuple[float, float, float, float, float, float] = Field(
        (0.0, 1.0, 0.0, 0.0, 0.0, -1.0), description="GDAL order: x0, dx, rot1, y0, rot2, dy (dy < 0 for north-up)")
    crs: str | None = None
    zones: list[list[int]] | None = None
    focal_size: int = Field(3, ge=1, le=101)
    z_factor: float = Field(1.0, gt=0, description="vertical/horizontal unit conversion")


class DiffusionInputs(Inputs):
    nx: int = Field(64, ge=3, le=1000)
    ny: int = Field(64, ge=3, le=1000)
    dx: float = Field(1.0, gt=0)
    diffusivity: float = Field(1.0, gt=0)
    reaction: str | None = Field(None, description="f(u) in u_t = D lap(u) + f(u), e.g. 'r*u*(1-u)'")
    parameters: dict[str, float] = {}
    initial: list[list[float]] | None = None
    sources: list[tuple[int, int, float]] = Field([], description="[[i, j, amount], ...] initial point masses")
    t_final: float = Field(10.0, gt=0)
    boundary: Literal["neumann", "dirichlet"] = "neumann"
    n_snapshots: int = Field(5, ge=1, le=50)
    dt: float | None = Field(None, gt=0, description="time step (default: 0.2 dx^2/D, and <= 0.01 with a reaction term)")


class SpaceTimeInputs(Inputs):
    coordinates: list[tuple[float, float]] = Field(..., min_length=5, max_length=5000)
    times: list[float]
    test: Literal["knox", "mantel"] = "knox"
    space_threshold: float | None = Field(None, gt=0)
    time_threshold: float | None = Field(None, gt=0)
    geographic: bool = False
    n_permutations: int = Field(999, ge=9, le=20_000)


# --------------------------------------------------------------------------- engine


def _outside_area_of_use(crs, lonlat: np.ndarray) -> int | None:
    """Points (lon, lat in the CRS's own datum) outside ``crs.area_of_use``, or None when no area is declared.

    An area whose west bound exceeds its east bound crosses the antimeridian."""
    a = crs.area_of_use
    if a is None:
        return None
    lon = (lonlat[:, 0] + 180.0) % 360.0 - 180.0
    lat = lonlat[:, 1]
    in_lon = (lon >= a.west) & (lon <= a.east) if a.west <= a.east else (lon >= a.west) | (lon <= a.east)
    tol = 1e-9
    inside = in_lon & (lat >= a.south - tol) & (lat <= a.north + tol)
    return int(np.sum(~inside))


class SpatialEngine(Engine):
    id = "spatial"
    number = 16
    name = "Spatial Analysis Engine"
    description = ("Geospatial computation: shapely geometry operations from GeoJSON/WKT, pyproj CRS transformations "
                   "with round-trip checks, great-circle and ellipsoidal geodesics, KD-tree/STRtree spatial indexing, "
                   "point-in-polygon joins, spatial autocorrelation (Moran's I, Geary's C with permutation inference, "
                   "Getis-Ord Gi*), interpolation (IDW, ordinary kriging with fitted variograms, griddata), DBSCAN "
                   "clustering, geographic networks with accessibility, raster terrain/zonal/focal analysis, 2-D "
                   "reaction-diffusion and space-time interaction tests (Knox, Mantel).")
    subsystem = "data-and-signals"
    domains = ["geography", "epidemiology", "ecology", "urban-planning", "environment", "transport", "geology"]
    primary_packages = ["shapely", "pyproj", "scipy", "numpy", "scikit-learn", "networkx"]
    optional_packages = ["geopandas", "rasterio", "libpysal", "esda", "pykrige", "h3", "osmnx"]
    data_modalities = ["vector-geometries", "point-patterns", "rasters", "geographic-networks"]
    assumptions = ["Geographic coordinates are [lon, lat] in degrees (x, y order)",
                   "Planar operations (area, buffer, distance) use the units of the input CRS"]
    limitations = ["Spatial weights are dense matrices (<= 5000 locations).",
                   "Raster analysis works on in-memory 2-D arrays with an affine geotransform; no file I/O (rasterio optional).",
                   "Kriging is ordinary kriging with an isotropic variogram fitted by weighted least squares.",
                   "Road-network routing (osmnx) and H3 indexing are not available."]
    planned = ["geopandas/rasterio file I/O adapters", "libpysal/esda adapters", "universal kriging / anisotropy",
               "local Moran (LISA) maps", "osmnx road-network accessibility", "H3 hexagonal indexing",
               "geographically weighted regression"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Unit squares offset by 0.5 intersect with area 0.25; WGS84 -> UTM -> WGS84 round trip < 1e-6 deg; "
                 "Moran's I of a checkerboard with rook weights = -1; haversine vs the ellipsoidal geodesic (pyproj Geod, "
                 "Karney's algorithm) within 0.5%. External: GeographicLib's geodesic and transverse Mercator test "
                 "sets (docs/EXTERNAL_VALIDATION.md).")

    # ------------------------------------------------------------------ geometry
    @algorithm("geometry_operations", inputs=GeometryInputs, capabilities=["geometry_operations", "overlay", "predicates"],
               backend="shapely (GEOS)", requires=["shapely"], complexity="O(n log n) per overlay",
               assumptions=["Planar geometry in the coordinate units of the input"])
    def geometry_operations(self, p: GeometryInputs, ctx) -> Out:
        """Measures, overlays and predicates on GeoJSON/WKT geometries."""
        from shapely import validation
        from shapely.geometry import mapping

        a = to_geom(p.a, "a")
        b = to_geom(p.b, "b") if p.b is not None else None
        res: dict[str, Any] = {}
        binary = {"intersection", "union", "difference", "symmetric_difference", "contains", "within", "intersects",
                  "touches", "distance", "hausdorff_distance"}
        for op in p.operations:
            if op in binary and b is None:
                raise InputValidationError(f"operation '{op}' needs geometry b")
            if op == "area":
                res["area"] = a.area
            elif op == "length":
                res["length"] = a.length
            elif op == "centroid":
                res["centroid"] = mapping(a.centroid)
            elif op == "bounds":
                res["bounds"] = list(a.bounds)
            elif op == "buffer":
                res["buffer"] = mapping(a.buffer(p.buffer_distance))
                res["buffer_area"] = a.buffer(p.buffer_distance).area
            elif op == "convex_hull":
                res["convex_hull"] = mapping(a.convex_hull)
            elif op == "is_valid":
                res["is_valid"] = {"a": a.is_valid, "a_reason": validation.explain_validity(a)}
                if b is not None:
                    res["is_valid"].update({"b": b.is_valid, "b_reason": validation.explain_validity(b)})
            elif op in ("intersection", "union", "difference", "symmetric_difference"):
                g = getattr(a, op)(b)
                res[op] = mapping(g)
                res[f"{op}_area"] = g.area
            elif op in ("contains", "within", "intersects", "touches"):
                res[op] = bool(getattr(a, op)(b))
            elif op == "distance":
                res["distance"] = a.distance(b)
            elif op == "hausdorff_distance":
                res["hausdorff_distance"] = a.hausdorff_distance(b)
        out = Out({"results": res, "crs": p.crs, "geometry_type_a": a.geom_type,
                   "geometry_type_b": b.geom_type if b is not None else None})
        out.check("valid_input_geometry", a.is_valid and (b is None or b.is_valid), None, severity="warning")
        if p.crs is not None and p.crs.upper() in ("EPSG:4326", "WGS84", "OGC:CRS84") and \
                any(op in p.operations for op in ("area", "length", "buffer", "distance")):
            out.warnings.append("Planar measures on lon/lat degrees are not metric; project to an equal-area or UTM CRS first.")
        return out

    # ------------------------------------------------------------------ CRS
    @algorithm("coordinate_transform", inputs=TransformInputs, capabilities=["coordinate_transformation", "crs_handling"],
               backend="pyproj Transformer (PROJ), always_xy", requires=["pyproj"], complexity="O(n)",
               assumptions=["Axis order is x/lon first (always_xy=True)", "No datum grid files are downloaded"])
    def coordinate_transform(self, p: TransformInputs, ctx) -> Out:
        """Transform coordinates between CRSs; preserves CRS metadata and verifies the round trip."""
        from pyproj import CRS, Transformer

        P = as_array(p.points, "points", 2)
        tgt = p.target_crs
        if tgt == "auto_utm":
            src = CRS.from_user_input(p.source_crs)
            if not src.is_geographic:
                raise InputValidationError("auto_utm needs geographic source coordinates")
            # circular mean: the arithmetic mean of 179.9E and 179.9W is 0 (zone 31), 177 degrees from both points
            rad = np.radians(P[:, 0])
            lon = float(np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))))
            lat = float(np.mean(P[:, 1]))
            zone = int((lon + 180) // 6) % 60 + 1  # lon = 180 belongs to zone 60, not 61
            tgt = f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"
        try:
            src, dst = CRS.from_user_input(p.source_crs), CRS.from_user_input(tgt)
        except Exception as exc:  # noqa: BLE001 - pyproj CRSError
            raise InputValidationError(f"invalid CRS: {exc}") from None
        fwd = Transformer.from_crs(src, dst, always_xy=True)
        xs, ys = fwd.transform(P[:, 0], P[:, 1])
        res = np.column_stack([xs, ys])
        if not np.all(np.isfinite(res)):
            raise InputValidationError("transformation produced non-finite coordinates (outside CRS area of use?)")

        def meta(c):
            return {"name": c.name, "epsg": c.to_epsg(), "is_geographic": c.is_geographic, "is_projected": c.is_projected,
                    "axis_units": [a.unit_name for a in c.axis_info], "datum": c.datum.name if c.datum else None}
        out = Out({"points": res, "source_crs": meta(src), "target_crs": meta(dst), "target_crs_input": tgt,
                   "axis_order": "x/lon, y/lat (always_xy)"})
        if p.check_round_trip:
            back = np.column_stack(Transformer.from_crs(dst, src, always_xy=True).transform(xs, ys))
            d = back - P[:, :2]
            if src.is_geographic:
                # Longitude is undefined at a pole and periodic at the antimeridian: compare positions, not raw
                # numbers, by wrapping the longitude difference and scaling it by cos(lat) (degrees of arc).
                d[:, 0] = ((d[:, 0] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(P[:, 1]))
                out.outputs["round_trip_raw_max_abs_error"] = float(np.max(np.abs(back - P[:, :2])))
                out.outputs["round_trip_error_definition"] = "max over points of |dlat| and |wrapped dlon| * cos(lat), degrees"
            err = float(np.max(np.abs(d)))
            out.outputs["round_trip_max_abs_error"] = err
            out.outputs["round_trip_error_units"] = meta(src)["axis_units"]
            tol = 1e-6 if src.is_geographic else 1e-3
            out.check("round_trip", err < tol, err)
        # PROJ's transverse Mercator loses accuracy far from the central meridian while forward and inverse stay
        # consistent, so the round trip does not show it. Measured on GeographicLib's TM test set (UTM scale, WGS84;
        # docs/EXTERNAL_VALIDATION.md): errors stay below 1 mm within 67.8 degrees of the central meridian and
        # reach 0.68 m beyond, with the round trip passing.
        for crs, pts in ((src, P[:, :2]), (dst, res)):
            op = crs.coordinate_operation if crs.is_projected else None
            if op is None or op.method_name != "Transverse Mercator":
                continue
            lon0 = next((q.value for q in op.params if q.name == "Longitude of natural origin"), None)
            if lon0 is None:
                continue
            lon = np.asarray(Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True).transform(pts[:, 0], pts[:, 1])[0])
            off = float(np.max(np.abs((lon - lon0 + 180.0) % 360.0 - 180.0)))
            out.outputs["max_degrees_from_central_meridian"] = off
            out.check("within_transverse_mercator_accuracy_domain", off <= TM_ACCURATE_DEG, off, severity="warning")
            if off > TM_ACCURATE_DEG:
                out.warnings.append(f"Points lie up to {off:.1f} degrees from the transverse Mercator central meridian; "
                                    f"beyond {TM_ACCURATE_DEG:g} degrees PROJ's results can be wrong by centimetres to "
                                    "metres even though the round trip agrees.")
        lonlat = (P[:, :2] if src.is_geographic else np.column_stack(
            Transformer.from_crs(src, src.geodetic_crs, always_xy=True).transform(P[:, 0], P[:, 1])))
        for role, crs in (("source", src), ("target", dst)):
            n_out = _outside_area_of_use(crs, lonlat)
            if n_out is None:
                continue
            out.outputs[f"points_outside_{role}_area_of_use"] = n_out
            out.check(f"within_{role}_area_of_use", n_out == 0, n_out, severity="warning")
            if n_out:
                a = crs.area_of_use
                out.warnings.append(f"{n_out} of {len(P)} points lie outside the {role} CRS area of use ({a.name}: lon "
                                    f"{a.west}..{a.east}, lat {a.south}..{a.north}); results there are not supported "
                                    "by the CRS definition")
        return out

    # ------------------------------------------------------------------ geodesics
    @algorithm("geodesic_distance", inputs=GeodesicInputs, capabilities=["great_circle_distance", "geodesics"],
               backend="haversine (sphere) + pyproj.Geod (Karney, ellipsoidal)", requires=["pyproj"], complexity="O(n)",
               assumptions=["Haversine uses a spherical Earth of radius 6371.0088 km (relative error up to 0.56% on the "
                            "GeographicLib geodesic test set, docs/EXTERNAL_VALIDATION.md)"])
    def geodesic_distance(self, p: GeodesicInputs, ctx) -> Out:
        """Pairwise (origin_i, destination_i) distances: haversine and ellipsoidal geodesic with azimuths."""
        from pyproj import Geod

        Og, D = as_array(p.origins, "origins", 2), as_array(p.destinations, "destinations", 2)
        if len(Og) != len(D):
            if len(Og) == 1:
                Og = np.repeat(Og, len(D), axis=0)
            else:
                raise InputValidationError("origins and destinations must pair up (or a single origin)")
        _check_lonlat(Og)
        _check_lonlat(D)
        hv = haversine_km(Og[:, 0], Og[:, 1], D[:, 0], D[:, 1])
        g = Geod(ellps=p.ellipsoid)
        az, baz, dist = g.inv(Og[:, 0], Og[:, 1], D[:, 0], D[:, 1])
        gk = np.asarray(dist) / 1000
        rel = np.where(gk > 0, np.abs(hv - gk) / np.maximum(gk, 1e-12), 0)
        out = Out({"haversine_km": hv, "geodesic_km": gk, "forward_azimuth_deg": az, "back_azimuth_deg": baz,
                   "max_relative_difference": float(rel.max()), "ellipsoid": p.ellipsoid})
        out.check("spherical_vs_ellipsoidal_within_0.6pct", float(rel.max()) < 0.006, float(rel.max()), severity="warning")
        return out

    # ------------------------------------------------------------------ spatial index
    @algorithm("spatial_index_query", inputs=IndexInputs, capabilities=["spatial_indexing", "nearest_neighbours", "radius_query"],
               backend="scipy.spatial.cKDTree (3-D unit vectors for great-circle queries)", complexity="O(n log n + q log n)")
    def spatial_index_query(self, p: IndexInputs, ctx) -> Out:
        """k-nearest-neighbour and radius queries."""
        from scipy.spatial import cKDTree

        P, Q = as_array(p.points, "points", 2), as_array(p.queries, "queries", 2)
        if p.k > len(P):
            raise InputValidationError("k larger than number of points")
        if p.geographic:
            _check_lonlat(P)
            _check_lonlat(Q)

            def xyz(A):
                lo, la = np.radians(A[:, 0]), np.radians(A[:, 1])
                return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
            tree, q = cKDTree(xyz(P)), xyz(Q)
            chord_to_km = lambda c: 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(c / 2, 0, 1))  # noqa: E731
            km_to_chord = lambda d: 2 * np.sin(d / (2 * EARTH_RADIUS_KM))  # noqa: E731
        else:
            tree, q = cKDTree(P), Q
            chord_to_km = km_to_chord = lambda d: d  # noqa: E731
        d, i = tree.query(q, k=p.k)
        d, i = np.atleast_2d(chord_to_km(d)).reshape(len(Q), p.k), np.atleast_2d(i).reshape(len(Q), p.k)
        out = Out({"knn_indices": i, "knn_distances": d, "distance_units": "km (great circle)" if p.geographic else "input units"})
        if p.radius is not None:
            hits = tree.query_ball_point(q, km_to_chord(p.radius))
            out.outputs["radius_indices"] = [sorted(h) for h in hits]
            out.outputs["radius_counts"] = [len(h) for h in hits]
        return out

    # ------------------------------------------------------------------ spatial join
    @algorithm("spatial_join", inputs=JoinInputs, capabilities=["spatial_join", "point_in_polygon"],
               backend="shapely STRtree + vectorized predicates", requires=["shapely"], complexity="O((n + m) log m)",
               assumptions=["Points on a polygon boundary are not 'within' (use 'intersects' to include them)"])
    def spatial_join(self, p: JoinInputs, ctx) -> Out:
        """Assign points to polygons (point-in-polygon) and count points per polygon."""
        import shapely
        from shapely import STRtree

        ids = list(p.polygons)
        polys = [to_geom(p.polygons[k], k) for k in ids]
        P = as_array(p.points, "points", 2)
        pts = shapely.points(P)
        tree = STRtree(polys)
        pairs = tree.query(pts, predicate="within" if p.predicate == "within" else "intersects")
        assign: list[list[str]] = [[] for _ in range(len(P))]
        for pi, gi in zip(pairs[0], pairs[1], strict=True):
            assign[int(pi)].append(ids[int(gi)])
        counts = {k: 0 for k in ids}
        for a in assign:
            for k in a:
                counts[k] += 1
        out = Out({"assignments": [a[0] if len(a) == 1 else (a if a else None) for a in assign], "counts": counts,
                   "n_unassigned": sum(1 for a in assign if not a), "n_multiple": sum(1 for a in assign if len(a) > 1),
                   "predicate": p.predicate})
        out.visualizations.append(viz.bar("Points per polygon", ids, [counts[k] for k in ids], "count"))
        return out

    # ------------------------------------------------------------------ autocorrelation
    def _weights(self, p, x):
        if p.grid_shape is not None:
            if p.grid_shape[0] * p.grid_shape[1] != len(x):
                raise InputValidationError("grid_shape does not match number of values")
            W = spatial_weights(None, p.weights, grid_shape=tuple(p.grid_shape))
        else:
            if p.coordinates is None or len(p.coordinates) != len(x):
                raise InputValidationError("one coordinate per value required (or grid_shape)")
            C = as_array(p.coordinates, "coordinates", 2)
            if p.geographic:
                _check_lonlat(C)
            if p.weights in ("rook", "queen"):
                raise InputValidationError("rook/queen weights need grid_shape")
            W = spatial_weights(C, p.weights, k=p.k, band=p.band, geographic=p.geographic)
        if (W.sum(1) == 0).any():
            raise InputValidationError("some locations have no neighbours (islands); increase k or band")
        return W

    @algorithm("spatial_autocorrelation", inputs=AutocorrInputs,
               capabilities=["spatial_autocorrelation", "morans_i", "gearys_c", "permutation_inference"],
               backend="numpy (dense weights) with conditional-randomization permutation tests",
               deterministic=False, complexity="O(n^2 * permutations)",
               assumptions=["Spatial weights encode the relevant neighbourhood structure",
                            "Permutation null: values exchangeable across locations"])
    def spatial_autocorrelation(self, p: AutocorrInputs, ctx) -> Out:
        """Global Moran's I and Geary's C with analytic and permutation inference."""
        x = as_array(p.values, "values", 1)
        if np.ptp(x) == 0:  # exact: std of a repeated 0.1 is ~1e-17, not 0
            raise InputValidationError("values are constant")
        W = self._weights(p, x)
        if p.row_standardize:
            W = W / W.sum(1, keepdims=True)
        n = len(x)
        I, C = morans_i(x, W), gearys_c(x, W)  # noqa: E741
        EI = -1.0 / (n - 1)
        # normality-assumption variance of I
        S0 = W.sum()
        S1 = 0.5 * np.sum((W + W.T) ** 2)
        S2 = np.sum((W.sum(0) + W.sum(1)) ** 2)
        VI = (n**2 * S1 - n * S2 + 3 * S0**2) / ((n**2 - 1) * S0**2) - EI**2
        zI = (I - EI) / np.sqrt(VI) if VI > 0 else np.nan
        res = {"morans_i": I, "expected_i": EI, "z_normal": float(zI), "p_normal": float(2 * stats.norm.sf(abs(zI))),
               "gearys_c": C, "expected_c": 1.0, "weights": p.weights, "row_standardized": p.row_standardize, "n": n}
        if p.n_permutations:
            rng = ctx.rng()
            Ip, Cp = np.empty(p.n_permutations), np.empty(p.n_permutations)
            for k in range(p.n_permutations):
                if k % 200 == 0:
                    ctx.check_cancelled()
                xp = rng.permutation(x)
                Ip[k], Cp[k] = morans_i(xp, W), gearys_c(xp, W)
            res.update({"p_permutation_i": float((1 + np.sum(np.abs(Ip - EI) >= abs(I - EI))) / (p.n_permutations + 1)),
                        "p_permutation_c": float((1 + np.sum(np.abs(Cp - 1) >= abs(C - 1))) / (p.n_permutations + 1)),
                        "permutation_mean_i": float(Ip.mean()), "permutation_std_i": float(Ip.std())})
        res["interpretation"] = ("I > E[I] (C < 1): similar values cluster; I < E[I] (C > 1): dispersion "
                                 "(checkerboard-like); significance is two-sided.")
        out = Out(res)
        return out

    @algorithm("getis_ord_gi_star", inputs=GiInputs, capabilities=["hot_spot_analysis", "local_spatial_statistics"],
               backend="numpy closed-form Gi* z-scores (Ord & Getis 1995) with Benjamini-Hochberg FDR",
               complexity="O(n^2)", assumptions=["Binary (or given) weights including the focal location",
                                                 "Normal approximation for z-scores"])
    def getis_ord_gi_star(self, p: GiInputs, ctx) -> Out:
        """Local Getis-Ord Gi* hot/cold spot z-scores."""
        x = as_array(p.values, "values", 1)
        W = self._weights(p, x)
        np.fill_diagonal(W, 1.0)
        n = len(x)
        xb, s = x.mean(), np.sqrt(np.mean(x**2) - x.mean() ** 2)
        wi = W.sum(1)
        s1 = (W**2).sum(1)
        num = W @ x - xb * wi
        den = s * np.sqrt((n * s1 - wi**2) / (n - 1))
        z = num / np.where(den > 0, den, np.nan)
        pv = 2 * stats.norm.sf(np.abs(z))
        o = np.argsort(pv)
        bh = np.empty(n)
        bh[o] = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]
        bh = np.minimum(bh, 1)
        label = np.where(bh < p.alpha, np.where(z > 0, "hot", "cold"), "not_significant")
        out = Out({"z_scores": z, "p_values": pv, "p_fdr": bh, "labels": label.tolist(),
                   "n_hot": int(np.sum(label == "hot")), "n_cold": int(np.sum(label == "cold"))})
        if p.grid_shape is not None:
            out.visualizations.append(viz.heatmap("Gi* z-scores", z.reshape(p.grid_shape).tolist()))
        return out

    # ------------------------------------------------------------------ interpolation
    @algorithm("interpolation", inputs=InterpInputs, capabilities=["spatial_interpolation", "kriging", "idw"],
               backend="numpy IDW / ordinary kriging (fitted variogram, scipy curve_fit) / scipy griddata",
               complexity="O(m n) IDW; O(n^3 + m n^2) kriging",
               assumptions=["Kriging: second-order stationarity, isotropic variogram", "IDW: deterministic, no error model"])
    def interpolation(self, p: InterpInputs, ctx) -> Out:
        """Interpolate scattered values to target points; kriging returns prediction variances."""
        from scipy.interpolate import griddata
        from scipy.optimize import curve_fit

        C, z, T = as_array(p.coordinates, "coordinates", 2), as_array(p.values, "values", 1), as_array(p.targets, "targets", 2)
        if len(C) != len(z):
            raise InputValidationError("one value per coordinate required")
        n = len(C)
        info: dict[str, Any] = {}

        def idw(Cs, zs, Tq):
            D = np.sqrt(((Tq[:, None, :] - Cs[None, :, :]) ** 2).sum(-1))
            exact = D < 1e-12
            Wt = 1.0 / np.maximum(D, 1e-12) ** p.power
            pred = (Wt @ zs) / Wt.sum(1)
            rows = exact.any(1)
            pred[rows] = zs[np.argmax(exact[rows], axis=1)]
            return pred

        models = {
            "spherical": lambda h, nug, sill, a: np.where(h < a, nug + sill * (1.5 * h / a - 0.5 * (h / a) ** 3), nug + sill),
            "exponential": lambda h, nug, sill, a: nug + sill * (1 - np.exp(-3 * h / a)),
            "gaussian": lambda h, nug, sill, a: nug + sill * (1 - np.exp(-3 * (h / a) ** 2)),
        }
        gam = models[p.variogram_model]
        var = None

        def krige_setup(Cs, zs):
            D = np.sqrt(((Cs[:, None, :] - Cs[None, :, :]) ** 2).sum(-1))
            iu = np.triu_indices(len(Cs), 1)
            h, g = D[iu], 0.5 * (zs[iu[0]] - zs[iu[1]]) ** 2
            maxlag = p.max_lag or h.max() / 2
            edges = np.linspace(0, maxlag, p.n_lags + 1)
            mids, gv, cnt = [], [], []
            for a, b in zip(edges[:-1], edges[1:], strict=True):
                m = (h > a) & (h <= b)
                if m.sum() >= 3:
                    mids.append(h[m].mean())
                    gv.append(g[m].mean())
                    cnt.append(m.sum())
            if len(mids) < 3:
                raise InputValidationError("too few lag bins for variogram fitting")
            mids, gv, cnt = map(np.array, (mids, gv, cnt))
            p0 = [max(gv.min() * 0.1, 1e-9), max(gv.max(), 1e-9), maxlag / 2]
            try:
                prm, _ = curve_fit(gam, mids, gv, p0=p0, sigma=1 / np.sqrt(cnt),
                                   bounds=([0, 1e-12, 1e-9], [np.inf, np.inf, 10 * h.max()]), maxfev=20000)
            except RuntimeError as exc:
                raise InputValidationError(f"variogram fit failed: {exc}") from None
            G = gam(D, *prm)
            np.fill_diagonal(G, 0.0)
            K = np.ones((len(Cs) + 1, len(Cs) + 1))
            K[:-1, :-1] = G
            K[-1, -1] = 0
            return prm, K, (mids, gv, cnt)

        def krige(Cs, zs, Tq, prm, K):
            d = np.sqrt(((Tq[:, None, :] - Cs[None, :, :]) ** 2).sum(-1))
            g = gam(d, *prm)
            g[d < 1e-12] = 0.0
            rhs = np.vstack([g.T, np.ones(len(Tq))])
            sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
            w, mu = sol[:-1], sol[-1]
            return w.T @ zs, np.maximum((w * rhs[:-1]).sum(0) + mu, 0)

        if p.method == "idw":
            pred = idw(C, z, T)
        elif p.method == "ordinary_kriging":
            if n > 3000:
                raise InputValidationError("ordinary kriging limited to 3000 data points")
            prm, K, (mids, gv, cnt) = krige_setup(C, z)
            pred, var = krige(C, z, T, prm, K)
            info.update({"variogram_model": p.variogram_model, "nugget": prm[0], "partial_sill": prm[1], "range": prm[2],
                         "empirical_variogram": {"lag": mids, "semivariance": gv, "pairs": cnt}})
        else:
            kind = p.method.split("_")[1]
            pred = griddata(C, z, T, method=kind)
            info["n_outside_convex_hull"] = int(np.isnan(pred).sum())
        cv = None
        if p.cross_validate and p.method in ("idw", "ordinary_kriging") and n <= 1000:
            errs = []
            for i in range(n):
                if i % 100 == 0:
                    ctx.check_cancelled()
                m = np.arange(n) != i
                if p.method == "idw":
                    e = idw(C[m], z[m], C[i: i + 1])[0]
                else:
                    Kk = np.delete(np.delete(K, i, 0), i, 1)
                    e = krige(C[m], z[m], C[i: i + 1], prm, Kk)[0][0]
                errs.append(e - z[i])
            errs = np.array(errs)
            cv = {"loo_rmse": float(np.sqrt(np.mean(errs**2))), "loo_mae": float(np.mean(np.abs(errs))),
                  "loo_bias": float(errs.mean())}
        out = Out({"method": p.method, "predictions": pred, "prediction_variance": var, "cross_validation": cv, **info})
        if var is not None:
            sd = np.sqrt(var)
            out.uncertainty.append(UncertaintyEstimate(quantity="kriged_value", estimate=pred.tolist()[:10000],
                                                       std=sd.tolist()[:10000], kind="standard_error", source="model",
                                                       method="ordinary kriging variance",
                                                       interpretation="Conditional on the fitted variogram (its estimation "
                                                                      "uncertainty is not propagated)."))
        return out

    # ------------------------------------------------------------------ clustering
    @algorithm("spatial_clustering", inputs=ClusterInputs, capabilities=["spatial_clustering", "dbscan"],
               backend="sklearn DBSCAN (haversine metric with BallTree for lon/lat)", requires=["sklearn"],
               complexity="O(n log n) average")
    def spatial_clustering(self, p: ClusterInputs, ctx) -> Out:
        """Density-based clustering of point locations."""
        from sklearn.cluster import DBSCAN

        P = as_array(p.points, "points", 2)
        if p.geographic:
            _check_lonlat(P)
            X = np.radians(P[:, ::-1])  # [lat, lon] for haversine
            lab = DBSCAN(eps=p.eps / EARTH_RADIUS_KM, min_samples=p.min_samples, metric="haversine",
                         algorithm="ball_tree").fit_predict(X)
        else:
            lab = DBSCAN(eps=p.eps, min_samples=p.min_samples).fit_predict(P)
        clusters = []
        for c in sorted(set(lab) - {-1}):
            m = lab == c
            clusters.append({"cluster": int(c), "size": int(m.sum()), "centroid": P[m].mean(0).tolist()})
        out = Out({"labels": lab, "n_clusters": len(clusters), "n_noise": int((lab == -1).sum()), "clusters": clusters,
                   "eps_units": "km" if p.geographic else "input units"})
        out.visualizations.append(viz.scatter("DBSCAN clusters", P[:20000, 0], P[:20000, 1], "points", "x/lon", "y/lat",
                                              color=lab[:20000].tolist()))
        return out

    # ------------------------------------------------------------------ geographic network
    @algorithm("geographic_network", inputs=NetInputs, capabilities=["geographic_networks", "accessibility",
               "nearest_facility"], backend="networkx (distance-threshold graph, Dijkstra)", requires=["networkx"],
               complexity="O(n^2 + n (E + n log n))",
               assumptions=["Travel follows straight segments between nodes closer than the threshold"])
    def geographic_network(self, p: NetInputs, ctx) -> Out:
        """Distance-threshold network; cumulative-opportunity and gravity accessibility; nearest facility."""
        import networkx as nx

        ids = list(p.nodes)
        C = as_array([p.nodes[k] for k in ids], "nodes", 2)
        if p.geographic:
            _check_lonlat(C)
        D = _distance_matrix(C, p.geographic)
        G = nx.Graph()
        G.add_nodes_from(ids)
        iu = np.argwhere(np.triu(D <= p.threshold, 1))
        G.add_weighted_edges_from((ids[i], ids[j], float(D[i, j])) for i, j in iu)
        dist = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
        opp = {k: float(p.opportunities.get(k, 0.0)) for k in ids}
        cutoff = p.accessibility_cutoff or p.threshold * 3
        cum = {i: sum(opp[j] for j, d in dist[i].items() if d <= cutoff) for i in ids}
        grav = {i: sum(opp[j] * np.exp(-p.gravity_beta * d) for j, d in dist[i].items()) for i in ids}
        nearest = {}
        for f in p.facilities:
            if f not in G:
                raise InputValidationError(f"facility '{f}' not a node")
        if p.facilities:
            for i in ids:
                best = min(((dist[i].get(f, np.inf), f) for f in p.facilities), key=lambda t: t[0])
                nearest[i] = {"facility": best[1] if np.isfinite(best[0]) else None,
                              "network_distance": float(best[0]) if np.isfinite(best[0]) else None}
        comps = list(nx.connected_components(G))
        out = Out({"n_nodes": len(ids), "n_edges": G.number_of_edges(), "n_components": len(comps),
                   "component_sizes": sorted((len(c) for c in comps), reverse=True),
                   "cumulative_opportunities": cum, "gravity_accessibility": grav, "accessibility_cutoff": cutoff,
                   "nearest_facility": nearest, "distance_units": "km" if p.geographic else "input units",
                   "unreachable_from_all_facilities": [i for i, v in nearest.items() if v["facility"] is None]})
        out.visualizations.append(viz.network("Geographic network", [{"id": k, "label": k} for k in ids],
                                              [{"source": u, "target": v, "weight": d["weight"]} for u, v, d in G.edges(data=True)]))
        return out

    # ------------------------------------------------------------------ raster
    @algorithm("raster_analysis", inputs=RasterInputs, capabilities=["raster_analysis", "terrain_analysis", "zonal_statistics",
               "focal_statistics"], backend="numpy gradient + scipy.ndimage", complexity="O(rows * cols)",
               assumptions=["North-up raster without rotation terms", "Projected CRS with metric cell sizes for slope"])
    def raster_analysis(self, p: RasterInputs, ctx) -> Out:
        """Slope and aspect (degrees), focal mean and zonal statistics on a georeferenced 2-D array."""
        from scipy import ndimage

        A = as_array(p.array, "array", 2)
        x0, dx, r1, y0, r2, dy = p.geotransform
        if r1 != 0 or r2 != 0:
            raise InputValidationError("rotated geotransforms are not supported")
        gy, gx = np.gradient(A * p.z_factor, abs(dy), abs(dx))
        if dy < 0:
            gy = -gy  # row index increases southward in north-up rasters -> d/dnorth = -d/drow
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        aspect = (np.degrees(np.arctan2(-gx, -gy)) + 360) % 360  # direction of steepest descent, clockwise from north
        flat = np.hypot(gx, gy) < 1e-12
        aspect = np.where(flat, np.nan, aspect)
        focal = ndimage.uniform_filter(A, size=p.focal_size, mode="nearest")
        out: dict[str, Any] = {"slope_deg": slope, "aspect_deg": aspect, "focal_mean": focal,
                               "geotransform": list(p.geotransform), "crs": p.crs, "shape": list(A.shape),
                               "cell_centers_x0y0": [x0 + dx / 2, y0 + dy / 2],
                               "aspect_convention": "degrees clockwise from north, downslope direction; NaN on flats"}
        if p.zones is not None:
            try:
                Z = np.asarray(p.zones)
            except (TypeError, ValueError):
                raise InputValidationError("zones must be a rectangular grid") from None
            if Z.shape != A.shape:
                raise InputValidationError("zones must match array shape")
            out["zonal_statistics"] = {str(int(z)): {"count": int((Z == z).sum()), "mean": float(A[Z == z].mean()),
                                                     "min": float(A[Z == z].min()), "max": float(A[Z == z].max()),
                                                     "std": float(A[Z == z].std()), "sum": float(A[Z == z].sum())}
                                       for z in np.unique(Z)}
        o = Out(out)
        if p.crs and ("4326" in p.crs or "WGS 84" in p.crs):
            o.warnings.append("Slope on a geographic (degree) grid is not meaningful; reproject to a metric CRS.")
        o.visualizations.append(viz.heatmap("Slope (deg)", slope.tolist(), colorscale="Viridis"))
        return o

    # ------------------------------------------------------------------ diffusion
    @algorithm("spatial_diffusion", inputs=DiffusionInputs, capabilities=["spatial_diffusion", "reaction_diffusion"],
               backend="explicit finite differences (5-point Laplacian, stability-limited dt)",
               complexity="O(nx * ny * nt)",
               assumptions=["Homogeneous isotropic diffusivity", "Explicit Euler time stepping with dt <= dx^2/(4D)"])
    def spatial_diffusion(self, p: DiffusionInputs, ctx) -> Out:
        """2-D diffusion / reaction-diffusion on a regular grid."""
        u = np.zeros((p.ny, p.nx))
        if p.initial is not None:
            u = as_array(p.initial, "initial", 2).copy()
            if u.shape != (p.ny, p.nx):
                raise InputValidationError("initial must be ny x nx")
        for i, j, amt in p.sources:
            if not (0 <= i < p.ny and 0 <= j < p.nx):
                raise InputValidationError("source outside grid")
            u[int(i), int(j)] += amt / p.dx**2
        f = None
        if p.reaction:
            names = ["u", *p.parameters]
            fn = compile_numeric(parse_expression(p.reaction, names), names)
            pv = list(p.parameters.values())
            f = lambda v: np.broadcast_to(fn(v, *pv), v.shape)  # noqa: E731
        dt = 0.2 * p.dx**2 / p.diffusivity
        if p.reaction:
            dt = min(dt, 0.01)
        if p.dt is not None:
            dt = p.dt
        nt = int(np.ceil(p.t_final / dt))
        if nt * p.nx * p.ny > 5e9:
            raise InputValidationError("simulation too large")
        dt = p.t_final / nt
        r = p.diffusivity * dt / p.dx**2
        mass0 = float(u.sum() * p.dx**2)
        snaps, every = [], max(1, nt // p.n_snapshots)
        for k in range(nt):
            if k % 200 == 0:
                ctx.check_cancelled()
                ctx.progress(k / nt, "time stepping")
            up = np.pad(u, 1, mode="edge" if p.boundary == "neumann" else "constant")
            lap = up[:-2, 1:-1] + up[2:, 1:-1] + up[1:-1, :-2] + up[1:-1, 2:] - 4 * u
            u = u + r * lap + (dt * f(u) if f else 0)
            if (k + 1) % every == 0:
                snaps.append({"t": (k + 1) * dt, "field": u.copy()})
        mass = float(u.sum() * p.dx**2)
        yy, xx = np.mgrid[0: p.ny, 0: p.nx] * p.dx
        tot = u.sum()
        cm = [float((u * xx).sum() / tot), float((u * yy).sum() / tot)] if tot > 0 else None
        varx = float((u * (xx - cm[0]) ** 2).sum() / tot) if tot > 0 else None
        out = Out({"final_field": u, "dt": dt, "n_steps": nt, "stability_number": r, "initial_mass": mass0,
                   "final_mass": mass, "center_of_mass": cm, "variance_x": varx,
                   "snapshot_times": [s["t"] for s in snaps], "boundary": p.boundary})
        out.check("stable_explicit_scheme", r <= 0.25, r)
        out.outputs["time_discretization"] = "explicit Euler (first order in time, second order in space)"
        if p.boundary == "neumann" and not p.reaction:
            out.check("mass_conserved", abs(mass - mass0) <= 1e-9 * max(1, abs(mass0)), [mass0, mass])
        out.visualizations.append(viz.heatmap("Final field", u.tolist(), colorscale="Viridis"))
        return out

    # ------------------------------------------------------------------ space-time
    @algorithm("spatiotemporal_test", inputs=SpaceTimeInputs, capabilities=["space_time_interaction", "knox_test", "mantel_test"],
               backend="numpy Monte Carlo permutation of event times", deterministic=False,
               complexity="O(n^2 * permutations)",
               assumptions=["Under H0 event times are exchangeable across locations (no space-time interaction)",
                            "Population shifts can create spurious interaction"])
    def spatiotemporal_test(self, p: SpaceTimeInputs, ctx) -> Out:
        """Knox or Mantel test for space-time clustering of events."""
        C, t = as_array(p.coordinates, "coordinates", 2), as_array(p.times, "times", 1)
        if len(C) != len(t):
            raise InputValidationError("one time per event required")
        if p.geographic:
            _check_lonlat(C)
        DS = _distance_matrix(C, p.geographic)
        iu = np.triu_indices(len(t), 1)
        ds = DS[iu]
        rng = ctx.rng()

        def stat(tt):
            dtm = np.abs(tt[:, None] - tt[None, :])[iu]
            if p.test == "knox":
                return float(np.sum((ds <= p.space_threshold) & (dtm <= p.time_threshold)))
            return float(np.corrcoef(ds, dtm)[0, 1])

        if p.test == "knox" and (p.space_threshold is None or p.time_threshold is None):
            raise InputValidationError("knox test needs space_threshold and time_threshold")
        obs = stat(t)
        null = np.empty(p.n_permutations)
        for k in range(p.n_permutations):
            if k % 200 == 0:
                ctx.check_cancelled()
            null[k] = stat(rng.permutation(t))
        pv = float((1 + np.sum(null >= obs)) / (p.n_permutations + 1))
        out = Out({"test": p.test, "statistic": obs, "null_mean": float(null.mean()), "null_std": float(null.std()),
                   "p_value_one_sided": pv, "n_pairs": int(len(ds)),
                   "interpretation": "Small p: events close in space tend to be close in time (space-time interaction)."})
        if p.test == "knox":
            out.outputs["expected_close_pairs"] = float(null.mean())
        return out
