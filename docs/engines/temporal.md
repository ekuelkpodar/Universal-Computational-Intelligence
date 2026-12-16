# Engine 15 — Temporal Analysis Engine (`temporal`)

Temporal data handling and pattern analysis: time-zone-aware timestamp parsing to UTC with irregular-sampling diagnostics, resampling with explicit missing-value policy, rolling windows, as-of temporal joins, lagged cross-correlation, event-interval statistics (burstiness, memory), feature extraction, change-point detection, dynamic time warping and sequence similarity, time-windowed graph statistics, matrix-profile motif discovery and periodicity detection.

## Problem solved

Represents and analyses temporal data: timezone-safe timestamps, resampling, rolling windows, as-of joins, lead-lag relationships, event-interval statistics, feature extraction, change points, elastic similarity (DTW), temporal networks, motifs and periodicities.

## Scientific & mathematical foundations

- **Time representation**: conversion to a UTC DatetimeIndex, duplicate/irregularity detection.
- **Lag analysis**: normalized cross-correlation with significance bounds; optional AR prewhitening to avoid spurious correlation from autocorrelation.
- **Event intervals**: inter-event time distributions, burstiness `B = (sigma - mu)/(sigma + mu)` and memory coefficient (Goh & Barabasi).
- **Change points**: penalized segmentation (PELT, binary segmentation, window, dynamic programming) via ruptures.
- **DTW**: dynamic-programming alignment with a Sakoe-Chiba band (numba-compiled).
- **Matrix profile**: exact STOMP z-normalized distance profile for motif discovery.
- **Periodicity**: periodogram with Fisher's g test, Lomb-Scargle for irregular sampling, autocorrelation.
- **Sample entropy** and other features (tsfresh-like subset).

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `time_series_representation` | pandas (UTC DatetimeIndex) | — | implemented |
| `resample` | pandas.Series.resample | — | implemented |
| `rolling_window` | pandas rolling (count or time-based windows) | — | implemented |
| `temporal_join` | pandas.merge_asof | — | implemented |
| `lag_analysis` | numpy normalized cross-correlation (optional AR prewhitening via statsmodels) | — | implemented |
| `event_intervals` | numpy/scipy | — | implemented |
| `feature_extraction` | numpy/scipy (tsfresh-like subset) | — | implemented |
| `change_point_detection` | ruptures (PELT / binary segmentation / window / dynamic programming) | ruptures | implemented |
| `dynamic_time_warping` | numpy/numba DTW with Sakoe-Chiba band | — | implemented |
| `sequence_similarity` | DTW (numba) / Euclidean / correlation distance | — | implemented |
| `temporal_graph` | networkx snapshots (ucip.core.systems.TemporalNetwork) | networkx | implemented |
| `motif_discovery` | exact self-join matrix profile (STOMP recurrence, numpy) | — | implemented |
| `periodicity_detection` | scipy periodogram + Fisher's g test / Lomb-Scargle (irregular) + ACF | — | implemented |

## Package integrations

pandas, numpy, scipy, ruptures, networkx, numba. Optional/planned: tsfresh, stumpy, sktime, tslearn.

Primary packages: pandas, numpy, scipy, ruptures, networkx, numba. Optional / not required: tsfresh, stumpy, sktime, tslearn.

## Inputs

`timestamps` (ISO strings with or without offset — naive treated as UTC — or epoch seconds) and `values`; pairs of series for lag/DTW; event time lists; temporal edge lists `(u, v, t)` for temporal graphs.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint.

## Output interpretation

Normalized UTC timestamps and regularity diagnostics, resampled/rolled series with fill counts, best lags with significance, change-point indices with segment statistics, DTW distance and warping path, motif pairs with distances, dominant periods with p-values, and temporal-network snapshot metrics.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Naive ISO timestamps (no offset) are interpreted as UTC
- Numeric timestamps are epoch seconds

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `time_series_representation`: O(n log n)
- `resample`: O(n)
- `rolling_window`: O(n * window)
- `temporal_join`: O((n + m) log(n + m))
- `lag_analysis`: O(n * max_lag)
- `event_intervals`: O(n log n)
- `feature_extraction`: O(n log n)
- `change_point_detection`: O(n) to O(n^2) (PELT); O(K n^2) dynp
- `dynamic_time_warping`: O(n * window)
- `sequence_similarity`: O(k^2 * n * window)
- `temporal_graph`: O(windows * (V + E))
- `motif_discovery`: O(n^2)
- `periodicity_detection`: O(n log n)

## Known limitations

- Motif discovery is an exact O(n^2) matrix profile bounded to n <= 5000.
- Feature extraction is a compact tsfresh-like subset (about 20 features), not the full tsfresh catalogue.
- Lag analysis assumes equally spaced, aligned series; resample first.

## Example use cases

- Aligning sensor streams with as-of joins
- Detecting regime shifts in process data
- Finding repeated patterns (motifs) in ECG-like signals
- Lead-lag analysis between indicators

Example request:

```json
{
  "engine_id": "temporal",
  "algorithm_id": "resample",
  "inputs": {
    "timestamps": ["2024-01-01T00:00:00Z", "2024-01-01T00:30:00Z", "2024-01-01T02:10:00Z"],
    "values": [1, 3, 5]
  },
  "parameters": {"rule": "1h"},
  "seed": 0
}
```

## Validation benchmark

Known lag (y_t = x_{t-7} + noise) recovered by cross-correlation; injected mean shift detected by PELT.

`tests/engines/test_temporal.py` (10 tests): known lag 7 recovered (with and without prewhitening); injected mean shift at index 300 found by several change-point methods; DST/offset-aware timestamp normalization; resampling fill policies; DTW against a reference implementation; motif location; periodicity detection; sample entropy matches the reference definition.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 13 (table above).

Planned (not implemented):

- tsfresh full feature catalogue adapter
- stumpy-based scalable matrix profile
- multivariate DTW
- temporal motifs in networks
- Hawkes-process event models
