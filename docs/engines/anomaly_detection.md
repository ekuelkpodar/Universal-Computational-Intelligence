# Engine 34 — Anomaly Detection Engine (`anomaly_detection`)

Point, contextual, collective, temporal, graph and distributional anomalies: robust z/MAD/IQR/Grubbs/generalised ESD, Isolation Forest, LOF, one-class SVM, MCD, PCA reconstruction, PyOD ECOD/COPOD/kNN, rank ensembles, STL and seasonal-hybrid ESD, matrix-profile discords, OddBall egonets, EWMA/CUSUM streaming, ruptures change points with regime statistics, and KS/PSI/MMD drift tests.

## Problem solved

Detect unusual observations, subsequences, nodes and distribution changes, and explain each alert: point outliers in univariate and tabular data, temporal and seasonal anomalies, contextual and collective anomalies, graph anomalies, online alarms, change points / regime shifts and data drift.

## Scientific & mathematical foundations

- **Robust statistics**: modified z = 0.6745 (x − median)/MAD (threshold 3.5, Iglewicz-Hoaglin); Tukey IQR fences; classical z (masking-prone).
- **Hypothesis tests**: Grubbs (iterative, two-sided) and Rosner's generalized ESD for up to k outliers in approximately normal data.
- **Multivariate detectors**: Isolation Forest (path length), LOF (local density ratio), one-class SVM, Minimum Covariance Determinant Mahalanobis distance, PCA reconstruction error, ECOD and COPOD (empirical copula tails), kNN distance.
- **Ensembles**: averaged rank-normalised scores with inter-detector Kendall τ agreement.
- **Time series**: causal trailing-window robust z; STL decomposition residuals; Seasonal-Hybrid ESD (median/MAD generalized ESD on STL residuals).
- **Contextual anomalies**: robust z within context groups (with global fallback for small groups).
- **Collective anomalies**: matrix-profile discords — subsequences whose z-normalised nearest non-trivial neighbour is farthest (d² = 2m(1 − ρ)).
- **Graph anomalies**: OddBall egonet power laws E ∝ N^α (near-cliques vs near-stars) or W ∝ E^β, score = max/min ratio × log(|deviation| + 1).
- **Streaming**: EWMA mean/variance with anomaly-robust updates; two-sided CUSUM (Page) with allowance k and decision interval h (ARL0 ≈ 465 for k = 0.5, h = 5).
- **Change points**: penalised segmentation (PELT, binary segmentation, bottom-up, window, optimal dynamic programming) with l2/l1/rbf/normal/ar costs; BIC-like default penalties.
- **Drift**: two-sample KS with Benjamini-Hochberg control, population stability index, unbiased RBF-kernel MMD² with permutation p-value.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `statistical_outliers` | numpy/scipy.stats | — | implemented |
| `multivariate_outliers` | scikit-learn \| pyod | sklearn, pyod | implemented |
| `ensemble_outliers` | scikit-learn + pyod | sklearn, pyod | implemented |
| `time_series_anomalies` | numpy + statsmodels STL | statsmodels | implemented |
| `contextual_anomalies` | numpy | — | implemented |
| `collective_anomalies` | numpy (z-normalised matrix profile, blocked BLAS) | — | implemented |
| `network_anomalies` | networkx + numpy | — | implemented |
| `streaming_detector` | numpy (single pass, O(1) memory per step) | — | implemented |
| `change_points` | ruptures | ruptures | implemented |
| `distribution_drift` | scipy.stats + numpy (MMD permutation test) | — | implemented |

Algorithm summaries:

- `statistical_outliers` — Univariate outliers: z-score, modified z (median/MAD), Tukey IQR fences, iterative Grubbs or generalized ESD.
- `multivariate_outliers` — Tabular outlier detection with scikit-learn/PyOD detectors; per-alert feature attributions via robust z.
- `ensemble_outliers` — Average of rank-normalised scores from several detectors, with inter-detector agreement (Kendall tau).
- `time_series_anomalies` — Temporal point anomalies: causal rolling robust z-scores, STL residual robust z-scores or seasonal-hybrid ESD.
- `contextual_anomalies` — Values anomalous relative to their context group (robust z within group) even if unremarkable globally.
- `collective_anomalies` — Anomalous subsequences (discords): windows whose z-normalised nearest non-trivial neighbour is farthest.
- `network_anomalies` — OddBall egonet anomalies: deviation from the power law E ~ N^alpha (near-cliques/near-stars) or W ~ E^beta (heavy egonets).
- `streaming_detector` — Online detectors processed one observation at a time: EWMA mean/variance z-alarms or two-sided CUSUM for mean shifts.
- `change_points` — Offline change-point detection (ruptures) with per-regime statistics, adjacent-regime tests and recovery metrics.
- `distribution_drift` — Reference-vs-current drift: per-feature KS (Benjamini-Hochberg), PSI, and multivariate RBF-MMD permutation test.

## Package integrations

scikit-learn (Isolation Forest, LOF, one-class SVM, MinCovDet, PCA, metrics), PyOD (ECOD, COPOD, kNN), statsmodels (STL), ruptures (change points), NetworkX (egonets), SciPy (tests). river (online learning), stumpy (matrix profile), PyTorch autoencoders and alibi-detect are planned/optional.

Primary packages: numpy, scipy, scikit-learn, pyod, statsmodels, ruptures, networkx. Optional / not installed (adapters planned unless stated): river, stumpy, torch (autoencoders), alibi-detect, merlion.

## Inputs

1-D `data`/`series`, 2-D `data` (rows × features) with optional `feature_names`, `GraphInput`, reference/current samples; optional ground-truth `labels` (0/1) or `true_change_points` for evaluation.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint. All randomness is drawn from the request `seed`, so results are reproducible.

## Output interpretation

Every detector returns `scores` (higher = more anomalous), `threshold`, binary `labels`, `anomaly_indices`, and `alerts` with a human-readable explanation (e.g. top contributing features in robust-SD units, STL components, egonet deviation). With labels, `metrics` gives precision, recall, F1, ROC-AUC, average precision and the confusion matrix. Change-point results add per-regime statistics and adjacent-regime Welch/Levene tests (post-selection, optimistic).

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Anomalies are rare relative to normal data
- Thresholds (contamination, z) encode an analyst choice; they are not learned truths
- Contamination fractions and thresholds are analyst choices and must be justified for the application.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `statistical_outliers`: O(n log n); gESD O(k n)
- `multivariate_outliers`: IF O(n log n); LOF/kNN O(n^2) worst
- `ensemble_outliers`: sum of member costs
- `time_series_anomalies`: O(n * window) rolling; STL O(n)
- `contextual_anomalies`: O(n log n)
- `collective_anomalies`: O(n^2 m)
- `network_anomalies`: O(sum_i deg_i^2)
- `streaming_detector`: O(n)
- `change_points`: PELT O(n) to O(n^2); Binseg O(n log n)
- `distribution_drift`: KS/PSI O(n log n) per feature; MMD O(n^2 * permutations)

## Known limitations

- Deep autoencoder detectors are planned (torch not installed); PCA reconstruction is the linear analogue.
- Streaming detectors are implemented in batch-simulated online form (river adapter planned).
- Matrix-profile discord search is quadratic (bounded by n^2 m <= 5e9).

## Example use cases

- Flag faulty sensor readings
- Detect fraudulent transactions with an unsupervised ensemble
- Monitor a KPI stream with CUSUM alarms
- Check a deployed model's input data for drift

Example request:

```json
{
  "engine_id": "anomaly_detection",
  "algorithm_id": "statistical_outliers",
  "inputs": {
    "data": [
      10.1,
      9.8,
      10.3,
      9.9,
      10.0,
      25.0,
      10.2,
      9.7,
      10.1,
      10.4,
      9.9,
      -3.0
    ]
  },
  "parameters": {
    "method": "modified_zscore"
  },
  "seed": 0
}
```

## Validation benchmark

Injected point anomalies detected with high precision/recall; known change points recovered within a margin; drift detected for shifted distributions.

`tests/engines/test_anomaly_detection.py` (4 tests): injected univariate anomalies (recall 1.0, precision ≥ 0.8 for modified z, Grubbs, gESD); injected multivariate anomalies (ROC-AUC > 0.97 for Isolation Forest, LOF, MCD, ECOD, COPOD, kNN, PCA) with seeded reproducibility and ensemble F1 ≥ 0.9; seasonal spikes found by S-H-ESD and STL, rolling robust z, contextual-only anomalies, discord localisation; OddBall clique detection, CUSUM delay ≤ 20, PELT (normal cost) recovering change points at 200/400/600 exactly within margin, Binseg mean shift, per-feature drift and MMD significance (and no false drift); invalid input.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 10 (table above).

Planned (not implemented):

- river online detectors (Half-Space Trees)
- autoencoder / LSTM reconstruction detectors
- stumpy matrix profile backend
- multivariate time-series anomalies (VAR residuals)
- explainability via SHAP for tree detectors
