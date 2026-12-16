# Engine 16 — Spatial Analysis Engine (`spatial`)

Geospatial computation: shapely geometry operations from GeoJSON/WKT, pyproj CRS transformations with round-trip checks, great-circle and ellipsoidal geodesics, KD-tree/STRtree spatial indexing, point-in-polygon joins, spatial autocorrelation (Moran's I, Geary's C with permutation inference, Getis-Ord Gi*), interpolation (IDW, ordinary kriging with fitted variograms, griddata), DBSCAN clustering, geographic networks with accessibility, raster terrain/zonal/focal analysis, 2-D reaction-diffusion and space-time interaction tests (Knox, Mantel).

## Problem solved

Geospatial computation: geometry operations, coordinate reference system transforms, geodesic distances, spatial indexing and joins, spatial autocorrelation and hot-spot detection, spatial interpolation (IDW, kriging), density-based clustering, geographic networks, raster analysis, reaction-diffusion on grids and space-time interaction tests.

## Scientific & mathematical foundations

- **Geometry**: planar overlay predicates and measures (GEOS via shapely).
- **Projections**: PROJ transformations (pyproj, always x = lon, y = lat), automatic UTM zone selection with round-trip error checks.
- **Geodesics**: haversine on a sphere and Karney's ellipsoidal geodesics (pyproj.Geod).
- **Spatial autocorrelation**: global Moran's I and Geary's C with conditional-randomization permutation tests; Getis-Ord Gi* hot spots with Benjamini-Hochberg FDR control.
- **Geostatistics**: empirical semivariogram, weighted-least-squares fit (spherical/exponential/gaussian), ordinary kriging with kriging variance, leave-one-out cross-validation.
- **Clustering**: DBSCAN with haversine metric.
- **Diffusion**: explicit finite differences with CFL-limited time steps (optional logistic reaction, KPP fronts).
- **Space-time interaction**: Knox and Mantel tests with permutation p-values.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `geometry_operations` | shapely (GEOS) | shapely | implemented |
| `coordinate_transform` | pyproj Transformer (PROJ), always_xy | pyproj | implemented |
| `geodesic_distance` | haversine (sphere) + pyproj.Geod (Karney, ellipsoidal) | pyproj | implemented |
| `spatial_index_query` | scipy.spatial.cKDTree (3-D unit vectors for great-circle queries) | — | implemented |
| `spatial_join` | shapely STRtree + vectorized predicates | shapely | implemented |
| `spatial_autocorrelation` | numpy (dense weights) with conditional-randomization permutation tests | — | implemented |
| `getis_ord_gi_star` | numpy closed-form Gi* z-scores (Ord & Getis 1995) with Benjamini-Hochberg FDR | — | implemented |
| `interpolation` | numpy IDW / ordinary kriging (fitted variogram, scipy curve_fit) / scipy griddata | — | implemented |
| `spatial_clustering` | sklearn DBSCAN (haversine metric with BallTree for lon/lat) | sklearn | implemented |
| `geographic_network` | networkx (distance-threshold graph, Dijkstra) | networkx | implemented |
| `raster_analysis` | numpy gradient + scipy.ndimage | — | implemented |
| `spatial_diffusion` | explicit finite differences (5-point Laplacian, stability-limited dt) | — | implemented |
| `spatiotemporal_test` | numpy Monte Carlo permutation of event times | — | implemented |

## Package integrations

shapely, pyproj, scipy (cKDTree, ndimage, griddata), numpy, scikit-learn (DBSCAN), networkx. Optional/planned: geopandas, rasterio, libpysal/esda, pykrige, H3, osmnx.

Primary packages: shapely, pyproj, scipy, numpy, scikit-learn, networkx. Optional / not required: geopandas, rasterio, libpysal, esda, pykrige, h3, osmnx.

## Inputs

Geometries as WKT or GeoJSON-like dicts; points as `[lon, lat]` or projected `[x, y]`; CRS strings (`EPSG:4326`, `auto_utm`); values on grids (`grid_shape`) or at points with weights `rook`/`queen`/`knn`/`distance`; rasters as 2-D arrays with geotransforms.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint.

## Output interpretation

Geometry measures and WKT results, transformed coordinates with CRS metadata and round-trip error, distances, neighbour lists, join tables, Moran's I / Geary's C with permutation p-values, hot-spot classifications, interpolated surfaces with kriging variance and cross-validation errors, cluster labels, raster derivatives and diffusion snapshots.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Geographic coordinates are [lon, lat] in degrees (x, y order)
- Planar operations (area, buffer, distance) use the units of the input CRS
- Stationarity and isotropy for kriging; permutation tests assume exchangeability under the null.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `geometry_operations`: O(n log n) per overlay
- `coordinate_transform`: O(n)
- `geodesic_distance`: O(n)
- `spatial_index_query`: O(n log n + q log n)
- `spatial_join`: O((n + m) log m)
- `spatial_autocorrelation`: O(n^2 * permutations)
- `getis_ord_gi_star`: O(n^2)
- `interpolation`: O(m n) IDW; O(n^3 + m n^2) kriging
- `spatial_clustering`: O(n log n) average
- `geographic_network`: O(n^2 + n (E + n log n))
- `raster_analysis`: O(rows * cols)
- `spatial_diffusion`: O(nx * ny * nt)
- `spatiotemporal_test`: O(n^2 * permutations)

## Known limitations

- Spatial weights are dense matrices (<= 5000 locations).
- Raster analysis works on in-memory 2-D arrays with an affine geotransform; no file I/O (rasterio optional).
- Kriging is ordinary kriging with an isotropic variogram fitted by weighted least squares.
- Road-network routing (osmnx) and H3 indexing are not available.
- Transverse Mercator (UTM and similar) through PROJ is accurate to nanometres within 45 degrees of the central
  meridian and to 1.1e-5 m within 60, but is wrong by millimetres to metres further out while the round trip still
  agrees (GeographicLib's TM test set, `docs/EXTERNAL_VALIDATION.md`). `coordinate_transform` warns
  (`within_transverse_mercator_accuracy_domain`) when points lie more than 60 degrees from the central meridian.

## Example use cases

- Hot-spot analysis of incident data
- Interpolating air quality from monitoring stations
- Clustering GPS points
- Spread of an invasive species on a grid

Example request:

```json
{
  "engine_id": "spatial",
  "algorithm_id": "geodesic_distance",
  "inputs": {
    "origins": [[2.3522, 48.8566]],
    "destinations": [[-0.1276, 51.5072]]
  },
  "parameters": {},
  "seed": 0
}
```

## Validation benchmark

Unit squares offset by 0.5 intersect with area 0.25; WGS84 -> UTM -> WGS84 round trip < 1e-6 deg; Moran's I of a checkerboard with rook weights = -1; haversine vs the ellipsoidal geodesic (pyproj Geod, Karney's algorithm) within 0.5%. External: GeographicLib's geodesic and transverse Mercator test sets (docs/EXTERNAL_VALIDATION.md).

`tests/engines/test_spatial.py` (10 tests): unit-square intersection area 0.25; UTM round trip < 1e-6 degrees; checkerboard Moran's I = -1 with rook weights; smooth field strongly positive; kriging exact at data points and recovering a linear field; Gi* hot spot; DBSCAN clusters; geodesic distances; diffusion mass conservation; Knox test.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 13 (table above).

Planned (not implemented):

- geopandas/rasterio file I/O adapters
- libpysal/esda adapters
- universal kriging / anisotropy
- local Moran (LISA) maps
- osmnx road-network accessibility
- H3 hexagonal indexing
- geographically weighted regression
