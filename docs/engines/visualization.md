# Engine 24 — Visualization Engine (`visualization`)

## Problem solved
Turns scientific results into validated, machine-readable visualization specifications (Plotly figure
JSON, network specs, tables, LaTeX — the formats of `ucip.core.viz`) and renders any spec to a static
PNG or SVG. Anything that needs computation — layouts, correlation matrices, vector fields, trajectories,
bifurcation orbits, attractors, quantile bands — is computed server-side with seeded randomness, so the
browser only draws and results are reproducible.

## Scientific & mathematical foundations
- **Statistical charts**: histograms, box plots, empirical CDF, means with Student-t confidence intervals,
  OLS fit with the 95% confidence band of the mean response `ŷ ± t·s·√(1/n + (x−x̄)²/Sxx)`.
- **Graph layouts**: Fruchterman–Reingold (spring, seeded), Kamada–Kawai, circular/shell/spectral;
  dynamic networks laid out on the union graph so motion reflects topology, not layout jitter;
  multilayer networks stacked on a shared aggregate layout.
- **Correlation heatmaps**: Pearson/Spearman/Kendall with p-values; average-linkage ordering on
  `1 − |r|`.
- **Phase portraits** of autonomous planar systems: normalised direction field, nullclines (zero
  contours), trajectories (DOP853/RK45), fixed points by Newton from a seed grid classified by Jacobian
  eigenvalues (node, focus, saddle, centre/non-hyperbolic).
- **Bifurcation diagrams** of 1-D maps: orbit after transient, period detection, Lyapunov exponent
  `λ = ⟨ln|f'(x)|⟩`, period-doubling estimates.
- **Attractors**: Lorenz/Rössler/custom 3-D flows; largest Lyapunov exponent by the Benettin
  two-trajectory renormalisation method.
- **Uncertainty bands**: ensemble quantile fan charts and empirical coverage of observations.
- **Geographic maps**: WGS84 point maps with a spherical (unit-vector) centroid.
- **Sankey diagrams** with per-node flow balance.

## Algorithms
| id | backend | status |
|---|---|---|
| `render` | matplotlib (Agg/SVG) + networkx drawing | implemented |
| `validate_spec` | built-in schema checks | implemented |
| `statistical_chart` | numpy/scipy.stats | implemented |
| `scatter_fit` | numpy least squares (scipy linregress) | implemented |
| `time_series` | numpy | implemented |
| `network_graph` | networkx layouts (seeded) | implemented |
| `dynamic_network` | networkx union-graph layout + Plotly frames | implemented |
| `multilayer_network` | networkx aggregate layout + Plotly scatter3d | implemented |
| `correlation_heatmap` | scipy.stats + scipy.cluster.hierarchy | implemented |
| `heatmap` | numpy | implemented |
| `geographic_map` | Plotly scattergeo spec | implemented |
| `surface_plot` | sympy safe expression + numpy grid | implemented |
| `phase_portrait` | numpy grid + scipy solve_ivp/fsolve | implemented |
| `bifurcation_diagram` | numpy (vectorised iteration over r) | implemented |
| `attractor` | scipy solve_ivp (DOP853) + Benettin method | implemented |
| `sankey` | Plotly sankey spec | implemented |
| `uncertainty_band` | numpy quantiles | implemented |
| `simulation_animation` | Plotly frames | implemented |
| `scatter_3d` | Plotly scatter3d spec | implemented |

## Package integrations
matplotlib (static rendering, no pyplot global state), networkx, numpy, scipy, sympy (safe expressions
via `ucip.core.expressions`). Planned/optional: plotly + kaleido (exact static export of Plotly specs),
cartopy (basemaps), pyvista (volumes), datashader (millions of points).

## Inputs
`render`/`validate_spec` take any spec (`kind` ∈ plotly/network/table/latex). Builders take plain arrays
(`x`, `y`, `t`, `series`, `groups`), edge lists, matrices, safe expressions (`expression`,
`equations`, `map_expression`), ranges and resolution. Caps: 20 000 points per trace (uniform
downsampling, reported), 200 animation frames, 2 000 network nodes, 4000×4000 px images.

## Output interpretation
Builders return `spec` (also in `visualizations`) plus the computed quantities (fixed points and their
types, Lyapunov exponents, periods, correlation and p-value matrices, flow balances, coverage). `render`
returns `image_base64`, `media_type`, `sha256`, `size_bytes` and an artifact record (handed to the
runtime artifact sink when one is configured). Warnings report every static fallback (surfaces drawn as
filled contours, maps without coastlines, animations as their first frame, mathtext limitations).

## Assumptions
Specs are rendered as given (the engine does not judge chart suitability); downsampling by uniform
stride may drop narrow peaks; phase-portrait fixed points are searched only inside the plotting window.

## Computational complexity
Rendering O(points); spring layout O(iterations × n²); correlation O(k² n); bifurcation
O(n_r × (transient + keep)); Benettin O(lyapunov_time / dt).

## Known limitations
Static output is matplotlib, not Plotly: 3-D surfaces → contours, Sankey → simple column layout, no
coastline basemap, no animated GIF/MP4 export; very large data is downsampled rather than aggregated.

## Example use cases
- Phase portrait of a damped Duffing oscillator with fixed-point classification for a report.
- Logistic-map bifurcation diagram with Lyapunov exponents for teaching or model diagnostics.
- Render any engine's returned spec to PNG for a PDF report.

```json
{"engine_id": "visualization", "algorithm_id": "phase_portrait",
 "inputs": {"equations": {"x": "y", "y": "x - x^3 - 0.3*y"}, "x_range": [-2, 2], "y_range": [-2, 2],
            "initial_conditions": [[0.1, 0.05], [-1.5, 1.0]], "t_max": 40}}
```

## Validation benchmark
PNG output starts with the PNG signature and has the requested pixel size; SVG parses as XML with an
`<svg>` root; renders are byte-identical for the same spec and seed; every builder's spec passes
`validate_spec` and renders; the logistic map has period 1 at r = 2.9, period 2 at 3.2, period 4 at 3.5,
first doublings near 3.0 and 3.449; the Lorenz largest Lyapunov exponent ≈ 0.906 (±0.06); damped Duffing
fixed points (−1, 0, 1) are classified focus/saddle/focus.

## Implementation status
**Partial.** 19 algorithms implemented and tested (9 tests). Planned: Plotly+kaleido exact export,
cartopy basemaps, pyvista volume rendering, datashader aggregation, GIF/MP4 animation export, Vega-Lite.
