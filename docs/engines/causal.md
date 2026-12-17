# Engine 13 — Causal Inference Engine (`causal`)

Causal discovery (PC, GES, LiNGAM, Granger) producing candidate structures; graphical identification (backdoor/frontdoor/instrument checks, minimal adjustment sets via d-separation); effect estimation (regression adjustment, IPW, AIPW, CATE meta-learners, 2SLS, difference-in-differences, synthetic control, mediation), counterfactuals in structural causal models, refutation tests and sensitivity analysis (E-value, robustness value).

## Problem solved

Answers causal questions: which variables may cause which (discovery), whether an effect is identifiable from a causal graph (identification), how large it is (estimation under several designs), what would have happened otherwise (counterfactuals), and how robust conclusions are (refutation and sensitivity analysis).

## Scientific & mathematical foundations

- **Structural causal models and do-calculus**: interventions `do(X = x)`; backdoor criterion (adjustment sets blocking non-causal paths), frontdoor criterion, instrumental variables; d-separation via networkx.
- **Discovery**: PC (conditional-independence tests, Markov equivalence class/CPDAG), GES (BIC score search), DirectLiNGAM (non-Gaussian linear acyclic models, fully oriented), Granger causality (predictive, time series).
- **Estimation**: regression adjustment, inverse-propensity weighting, augmented IPW (doubly robust) with bootstrap CIs; T/S-learners for heterogeneous effects; 2SLS with first-stage F; difference-in-differences with clustered SEs and pre-trend tests; synthetic control (simplex-constrained weights, placebo inference); mediation (product of coefficients, Sobel, bootstrap).
- **Counterfactuals**: abduction-action-prediction (exact Gaussian conditioning for linear SCMs).
- **Sensitivity**: E-value (VanderWeele & Ding) and robustness value (Cinelli & Hazlett).

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `discovery_pc` | causallearn.search.ConstraintBased.PC | causallearn | implemented |
| `discovery_ges` | causallearn.search.ScoreBased.GES | causallearn | implemented |
| `discovery_lingam` | causallearn.search.FCMBased.lingam.DirectLiNGAM | causallearn | implemented |
| `discovery_granger` | statsmodels.tsa.stattools.grangercausalitytests | statsmodels | implemented |
| `identify_effect` | networkx d-separation (is_d_separator) | networkx | implemented |
| `estimate_ate` | numpy OLS + statsmodels Logit (Newton, standardised covariates; sklearn fallback); nonparametric bootstrap | sklearn | implemented |
| `estimate_cate` | sklearn regressors (T-learner / S-learner) | sklearn | implemented |
| `estimate_iv_2sls` | numpy 2SLS with HC1 robust SE | — | implemented |
| `estimate_did` | statsmodels OLS with unit-clustered SE | statsmodels, pandas | implemented |
| `estimate_synthetic_control` | constrained least squares (scipy SLSQP: w >= 0, sum w = 1) + in-space placebo tests | — | implemented |
| `estimate_mediation` | numpy OLS (Baron-Kenny / product of coefficients) + bootstrap + Sobel | — | implemented |
| `counterfactual_scm` | abduction-action-prediction (exact Gaussian conditioning for linear SCMs; additive-noise inversion otherwise) + Monte Carlo do() | — | implemented |
| `refute_estimate` | numpy/sklearn re-estimation under placebo treatment, random common cause and data subsets | — | implemented |
| `sensitivity_unmeasured_confounding` | closed-form E-value (VanderWeele-Ding) and robustness value (Cinelli-Hazlett) | — | implemented |

## Package integrations

causal-learn (PC, GES, DirectLiNGAM), statsmodels (Granger, DiD OLS), scikit-learn (propensity models, meta-learners), networkx (d-separation). Optional/planned: DoWhy, EconML, tigramite (PCMCI), lingam, pgmpy.

Primary packages: causal-learn, networkx, statsmodels, scikit-learn, numpy, scipy. Optional / not required: dowhy, econml, tigramite, lingam, pgmpy.

## Inputs

Tabular data as `{column: [values]}`; treatment, outcome and covariate names; causal graphs as edge lists (bidirected edges denote latent confounding); panel data for DiD/synthetic control; SCM equations as safe expressions for counterfactuals.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint.

## Output interpretation

Each result is labeled by `algorithm_family` (discovery / identification / estimation / counterfactual / refutation), lists `identification_assumptions` and `confounding_risks`, and carries a `causal_interpretation_note`. Discovery returns candidate edges labeled 'candidate structure, not proof'. Estimates include standard errors/CIs, balance and overlap diagnostics.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Discovery: causal Markov condition, faithfulness, causal sufficiency (PC/GES), non-Gaussian noise (LiNGAM).
- Estimation: consistency, positivity (overlap) and conditional exchangeability given the adjustment set (no unmeasured confounding) unless an IV/DiD/SC design is used.
- Discovery outputs are hypotheses; causal claims require design-based identification assumptions.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `discovery_pc`: exponential in max degree (worst case)
- `discovery_ges`: exponential worst case
- `discovery_lingam`: O(n p^3 + p^4)
- `discovery_granger`: O(pairs * max_lag * n)
- `identify_effect`: O(2^k) subset enumeration (k candidate covariates, bounded)
- `estimate_ate`: O(B * n p^2)
- `estimate_cate`: model dependent
- `estimate_iv_2sls`: O(n k^2)
- `estimate_did`: O(n k^2)
- `estimate_synthetic_control`: O(J * pre-periods * iterations) per fit; J+1 fits with placebos
- `estimate_mediation`: O(B n p^2)
- `counterfactual_scm`: O(V^3) linear; O(n V) Monte Carlo
- `refute_estimate`: O(n_simulations * estimator cost)
- `sensitivity_unmeasured_confounding`: O(1)

## Known limitations

- Discovery outputs are candidate structures (Markov equivalence classes at best), not proof of causation.
- Identification supports backdoor, frontdoor and instrument criteria, not the full do-calculus/ID algorithm.
- Estimators use linear outcome models and logistic propensity by default; misspecification biases regression adjustment and IPW (AIPW is doubly robust).
- Difference-in-differences implements the canonical 2x2 / TWFE design; staggered-adoption estimators (Callaway-Sant'Anna) are not implemented.

## Example use cases

- Effect of a programme on outcomes with observed confounders (AIPW)
- Policy evaluation with DiD
- Regional intervention with synthetic control
- Candidate causal graph from observational data

Example request:

```json
{
  "engine_id": "causal",
  "algorithm_id": "estimate_ate",
  "inputs": {
    "data": {"t": [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1], "y": [1.1, 3.9, 0.7, 4.2, 3.1, 1.6, 4.4, 0.2, 3.5, 1.0, 4.8, 3.3, 0.9, 1.4, 3.7, 0.5, 4.1, 1.2, 3.0, 4.0], "z": [0.1, 0.9, -0.3, 1.2, 0.4, 0.6, 1.1, -0.8, 0.5, 0.0, 1.5, 0.2, -0.1, 0.3, 0.7, -0.5, 0.8, 0.2, 0.1, 0.9]},
    "treatment": "t",
    "outcome": "y",
    "covariates": ["z"]
  },
  "parameters": {"n_bootstrap": 100},
  "seed": 0
}
```

## Validation benchmark

Synthetic SCM with confounder Z (true ATE = 2): naive difference is biased, adjustment/IPW/AIPW recover 2 within bootstrap CI; PC recovers the v-structure X -> Z <- Y.

`tests/engines/test_causal.py` (10 tests): synthetic confounded SCM (true ATE 2) where the naive difference is biased and adjustment/IPW/AIPW recover the effect; PC recovers a v-structure; GES skeleton and LiNGAM order/coefficients; Granger direction; backdoor/frontdoor/IV identification; 2SLS, DiD and synthetic control; mediation and counterfactuals; CATE, refutation, E-value (7.26 for RR 3.0); the ATT differs from the ATE under effect heterogeneity; the
propensity fit does not depend on covariate scale.

External: `estimate_ate` with `estimand = "att"` against the NSW experimental benchmark of $1,794 (LaLonde 1986;
Dehejia & Wahba 1999; restated by Imbens & Xu 2025), on the experimental sample and with LaLonde's CPS-1 and
PSID-1 comparison groups (`tests/validation/test_nsw.py`, `docs/EXTERNAL_VALIDATION.md`; data fetched by
`scripts/fetch_nsw.py`, CC BY-NC, not committed). The validation found that the engine offered only the ATE (the
wrong estimand for this benchmark: −4,259 to −10,923 on the survey samples) and that its propensity model, fitted
by lbfgs on unscaled covariates with warnings suppressed, did not converge. ATT estimation was added, and the
propensity model is now a Newton maximum-likelihood fit on standardised covariates with a convergence check. The
ATT estimates are 1,706–1,755 on the experimental sample, 1,133–1,489 with CPS-1 (all bootstrap intervals cover
the benchmark) and 688–3,090 with PSID-1 (flagged by `estimators_agree` and `ipw_balance`). Matching the benchmark
says something about the code only under unconfoundedness, which is untestable.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 14 (table above).

Planned (not implemented):

- full do-calculus ID algorithm
- FCI / latent-variable discovery
- PCMCI time-series discovery (tigramite adapter)
- DoWhy / EconML adapters
- double machine learning
- staggered DiD estimators
- regression discontinuity
- event-study plots
