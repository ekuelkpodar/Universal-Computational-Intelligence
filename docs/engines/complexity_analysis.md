# Engine 20 — Complexity Analysis Engine (`complexity_analysis`)

Nonlinear time-series and complex-systems diagnostics: logistic-map bifurcations and Lyapunov exponents, Rosenstein Lyapunov estimation, correlation and box-counting dimensions, entropies, Hurst/DFA, RQA, Clauset-Shalizi-Newman power laws, scaling laws, early-warning indicators, surrogate tests, phase synchronisation, bifurcation continuation, attractor reconstruction, complexity/emergence proxies and a cautious multi-indicator assessment.

## Problem solved

Diagnose nonlinear, chaotic, fractal, long-memory and critical behaviour in time series and simple models, and quantify structural complexity — while being explicit that no single indicator establishes chaos, criticality or emergence.

## Scientific & mathematical foundations

- **Lyapunov exponents**: for 1-D maps λ = lim (1/n) Σ ln|f'(x_k)| with the exact derivative; from data via Rosenstein's mean log-divergence of nearest neighbours.
- **Fractal dimensions**: box counting N(ε) ~ ε^{−D}; Grassberger-Procaccia correlation dimension C(r) ~ r^{D2}.
- **Entropies**: sample and approximate entropy, permutation entropy (Bandt-Pompe), spectral and SVD entropy, multiscale entropy (Costa et al.).
- **Long-range dependence**: rescaled-range Hurst exponent (Anis-Lloyd corrected) and detrended fluctuation analysis (white noise α ≈ 0.5, Brownian motion α ≈ 1.5).
- **Recurrence quantification**: recurrence rate, determinism, average/maximum diagonal length, diagonal-line entropy, laminarity, trapping time.
- **Power laws** (Clauset-Shalizi-Newman 2009): x_min by KS minimisation, MLE α (continuous closed form, discrete Hurwitz-zeta), semi-parametric bootstrap p-value, Vuong likelihood-ratio tests against lognormal and exponential.
- **Early-warning signals** of critical slowing down: rolling variance, lag-1 autocorrelation and skewness with Kendall τ trends and AR(1)/phase surrogate significance.
- **Surrogate data**: phase-randomised and IAAFT surrogates; time-reversal asymmetry statistic; rank-based p-values.
- **Phase synchronisation**: Hilbert phases, n:m phase-locking value, circular-shift surrogates.
- **Bifurcation analysis**: orbit diagrams and Lyapunov exponents for arbitrary 1-D maps; ODE equilibria continuation with Jacobian eigenvalues (fold/pitchfork/transcritical/Hopf candidates).
- **Attractor reconstruction**: Takens delay embedding, delay from the first minimum of average mutual information, dimension from false nearest neighbours.
- **Complexity/emergence proxies**: Jensen-Shannon statistical complexity on the complexity-entropy plane, Gaussian total correlation and O-information (redundancy vs synergy).
- **0-1 test for chaos** (Gottwald-Melbourne) used in the combined assessment.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `logistic_map` | numpy (vectorised over r) | — | implemented |
| `lyapunov_from_series` | nolds.lyap_r (Rosenstein) | nolds | implemented |
| `fractal_dimension` | numpy (box counting) \| nolds.corr_dim | — | implemented |
| `entropy_measures` | antropy | antropy | implemented |
| `long_range_dependence` | nolds.hurst_rs / nolds.dfa | nolds | implemented |
| `recurrence_analysis` | numpy/scipy (dense recurrence matrix) | — | implemented |
| `power_law_fit` | numpy/scipy (Clauset-Shalizi-Newman) | — | implemented |
| `scaling_law_fit` | scipy.stats.linregress | — | implemented |
| `early_warning` | numpy/scipy.stats | — | implemented |
| `surrogate_test` | numpy FFT | — | implemented |
| `phase_synchronization` | scipy.signal (Butterworth + Hilbert) | — | implemented |
| `bifurcation_analysis` | sympy (derivatives/Jacobians) + scipy.optimize.root | — | implemented |
| `attractor_reconstruction` | numpy + scipy.spatial.cKDTree | — | implemented |
| `emergence_metrics` | numpy (+ antropy for sample entropy) | antropy | implemented |
| `assess_dynamics` | nolds + antropy + numpy surrogates | nolds, antropy | implemented |

Algorithm summaries:

- `logistic_map` — Logistic map x -> r x (1 - x): orbit diagram data, period detection and analytic-derivative Lyapunov exponent.
- `lyapunov_from_series` — Largest Lyapunov exponent from a time series (Rosenstein divergence of nearest neighbours).
- `fractal_dimension` — Box-counting dimension of a point set or Grassberger-Procaccia correlation dimension of a time series.
- `entropy_measures` — Sample, approximate, permutation, spectral and SVD entropies plus multiscale sample entropy.
- `long_range_dependence` — Rescaled-range Hurst exponent (Anis-Lloyd corrected) and DFA scaling exponent.
- `recurrence_analysis` — Recurrence matrix and RQA measures: RR, DET, L, Lmax, ENTR, LAM, TT.
- `power_law_fit` — CSN power-law fit: KS-optimal xmin, MLE alpha, bootstrap goodness-of-fit and Vuong LR tests vs lognormal/exponential.
- `scaling_law_fit` — Fit y = c x^b by OLS in log-log space with a confidence interval for the exponent.
- `early_warning` — Rolling variance, lag-1 autocorrelation and skewness with Kendall-tau trends and surrogate significance.
- `surrogate_test` — Surrogate-data test for nonlinearity/time-irreversibility using phase-randomised or IAAFT surrogates.
- `phase_synchronization` — Pairwise n:m phase-locking values from Hilbert phases with circular-shift surrogate significance.
- `bifurcation_analysis` — 1-D map orbit diagrams with Lyapunov exponents, or ODE equilibria continuation with Jacobian stability over a parameter.
- `attractor_reconstruction` — Choose delay by first minimum of average mutual information and dimension by false nearest neighbours; return the embedding.
- `emergence_metrics` — Self-organisation/emergence proxies: complexity-entropy plane, multiscale entropy, Gaussian total correlation and O-information.
- `assess_dynamics` — Multi-indicator assessment (surrogate test, Lyapunov, 0-1 test, correlation dimension, entropies, DFA) with a cautious summary.

## Package integrations

nolds (Rosenstein λ, correlation dimension, Hurst R/S, DFA — always with `fit="poly"` because the RANSAC fit is unseeded), antropy (entropies), SymPy (map derivatives and Jacobians via the safe expression parser), SciPy (signal processing, optimisation, statistics). powerlaw, pyunicorn, PyRQA and EWSmethods are optional alternatives (not required).

Primary packages: numpy, scipy, nolds, antropy, sympy. Optional / not installed (adapters planned unless stated): powerlaw, pyunicorn, PyRQA, EWSmethods, neurokit2.

## Inputs

Univariate series (`series`), point sets (`points`), event sizes (`data`), x/y pairs for scaling laws, multichannel `signals`, safe expressions for maps/ODEs.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint. All randomness is drawn from the request `seed`, so results are reproducible.

## Output interpretation

Each indicator is returned with its diagnostic curves (divergence curves, log-log scaling plots, recurrence plots, AMI/FNN curves) so the scaling range can be inspected. Power-law fits report the GOF p-value (p ≥ 0.1: plausible) and LR tests (sign and p-value). `assess_dynamics` returns all indicators, a vote table and a cautious qualitative summary gated on the surrogate test.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- No single indicator establishes chaos, criticality or emergence; finite length, noise, non-stationarity and parameter choices (embedding, tolerance, scaling range) strongly affect these estimates.
- Time series are uniformly sampled
- Estimates such as Lyapunov exponents and D2 are only meaningful for sufficiently long, stationary, low-noise series.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `logistic_map`: O(n_r * (transient + n_iter))
- `lyapunov_from_series`: O(n^2 * emb_dim)
- `fractal_dimension`: box counting O(n k); corr_dim O(n^2)
- `entropy_measures`: O(n^2) for sample entropy
- `long_range_dependence`: O(n log n)
- `recurrence_analysis`: O(n^2)
- `power_law_fit`: O(candidates * n * (1 + n_bootstrap))
- `scaling_law_fit`: O(n)
- `early_warning`: O(n * n_surrogates)
- `surrogate_test`: O(n_surrogates * iterations * n log n)
- `phase_synchronization`: O(k^2 n log n)
- `bifurcation_analysis`: map O(n_values * n_iter); ode O(n_values * n_guesses * solve)
- `attractor_reconstruction`: O(max_dim * n log n + max_lag * n)
- `emergence_metrics`: O(n log n + k^3)
- `assess_dynamics`: O(n^2) (bounded by max_points_expensive)

## Known limitations

- RQA uses a dense recurrence matrix (<= 4000 points).
- Rosenstein Lyapunov and correlation dimension are sensitive to embedding, noise and scaling-range selection.
- Power-law LR tests against lognormal use a continuity-corrected lognormal for discrete data.
- Bifurcation continuation is grid-based (no pseudo-arclength continuation / AUTO-style branch switching).

## Example use cases

- Check whether an irregular sensor signal is distinguishable from linear noise
- Fit and test a heavy-tailed size distribution
- Look for critical slowing down before a regime shift
- Locate bifurcations in a parameterised ODE

Example request:

```json
{
  "engine_id": "complexity_analysis",
  "algorithm_id": "logistic_map",
  "parameters": {
    "r_values": [
      2.8,
      3.2,
      4.0
    ],
    "n_iter": 20000
  },
  "seed": 0
}
```

## Validation benchmark

Logistic map: r=2.8 fixed point with lambda<0, r=3.2 period-2, r=4 lambda ~ ln 2; CSN power law on synthetic Pareto data.

`tests/engines/test_complexity_analysis.py` (6 tests): logistic map r = 2.8 (λ = ln 0.8 analytic, fixed point 1 − 1/r), r = 3.2 period 2, r = 4 λ ≈ ln 2 (map, generic bifurcation tool and Rosenstein estimate); CSN power law (Pareto α = 2.5, continuous and discrete) and scaling-law CI; Sierpinski box dimension ≈ 1.585, entropies, DFA (0.5 / 1.5), RQA; surrogate test rejects for chaos but not AR(1), EWS on an AR(1) with rising coefficient, PLV; pitchfork detection, Lorenz embedding (dimension 3), O-information, assess_dynamics for chaos vs noise; invalid input.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 15 (table above).

Planned (not implemented):

- pseudo-arclength continuation
- transfer entropy / causal emergence measures
- multifractal DFA
- cross-recurrence and joint RQA
