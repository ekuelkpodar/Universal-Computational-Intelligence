# Engine 14 — Forecasting Engine (`forecasting`)

Statistical forecasting with prediction intervals: ARIMA/SARIMA and dynamic regression (SARIMAX), ETS / Holt-Winters, unobserved-components state-space models, STL decomposition, GARCH(1,1) volatility, VAR, hierarchical reconciliation (bottom-up, OLS), ensembles, leakage-free rolling-origin evaluation with MAE/RMSE/MAPE/sMAPE/MASE and interval coverage, and conformal interval calibration. Naive, seasonal-naive, drift and mean baselines are always reported.

## Problem solved

Produces probabilistic forecasts of univariate, multivariate and hierarchical time series, and evaluates them honestly against simple baselines with leakage-free rolling-origin backtesting and conformal prediction intervals.

## Scientific & mathematical foundations

- **Baselines**: naive, seasonal naive, drift and mean forecasts (Hyndman & Athanasopoulos) — every forecast is compared against them.
- **ARIMA/SARIMAX**: state-space representation estimated by Kalman-filter maximum likelihood; order selection by AIC grid.
- **Exponential smoothing**: ETS state-space models and Holt-Winters; **unobserved components** (local level/trend + seasonal).
- **STL**: LOESS-based seasonal-trend decomposition.
- **GARCH(1,1)**: conditional variance `sigma_t^2 = omega + alpha e_{t-1}^2 + beta sigma_{t-1}^2`, Gaussian or Student-t likelihood, numerical-Hessian standard errors.
- **VAR**: multivariate OLS with AIC lag selection.
- **Hierarchical reconciliation**: bottom-up and OLS projection `y~ = S (S^T S)^-1 S^T y^`.
- **Evaluation**: MAE, RMSE, MAPE, sMAPE, MASE; rolling (expanding) origins; split-conformal intervals from per-horizon absolute errors.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `baselines` | numpy (Hyndman & Athanasopoulos FPP formulas) | — | implemented |
| `arima` | statsmodels SARIMAX (Kalman filter MLE) | statsmodels | implemented |
| `exponential_smoothing` | statsmodels ETSModel (state space) / ExponentialSmoothing (Holt-Winters) | statsmodels | implemented |
| `unobserved_components` | statsmodels UnobservedComponents | statsmodels | implemented |
| `stl_decomposition` | statsmodels STL (LOESS) | statsmodels | implemented |
| `garch` | GARCH(1,1) maximum likelihood (scipy SLSQP); 'arch' package optional, not required | — | implemented |
| `var` | statsmodels VAR (OLS, AIC lag selection) | statsmodels | implemented |
| `hierarchical` | base forecasts + bottom-up and OLS reconciliation (numpy) | — | implemented |
| `ensemble` | mean/median of member forecasts | statsmodels | implemented |
| `rolling_origin_evaluation` | expanding-window rolling origin; statsmodels models + baselines | statsmodels | implemented |
| `conformal_forecast` | split-conformal over rolling origins (per-horizon absolute error quantiles) | statsmodels | implemented |

## Package integrations

statsmodels (SARIMAX, ETSModel, ExponentialSmoothing, UnobservedComponents, STL, VAR), numpy/scipy (GARCH MLE, conformal), pandas. Optional/planned: arch, statsforecast, sktime, darts, Prophet.

Primary packages: statsmodels, numpy, scipy, pandas. Optional / not required: arch, statsforecast, sktime, darts, prophet.

## Inputs

`y` (equally spaced values), optional ISO `timestamps` (checked for monotonicity), `horizon`, `season_length`, model orders, exogenous regressors for ARIMA, hierarchy definitions (bottom series) and model lists for ensembles/backtests.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint.

## Output interpretation

Point forecasts with prediction intervals, fitted parameters and information criteria, residual diagnostics, baseline forecasts for comparison, and for evaluations per-model error tables, empirical interval coverage, and a `leakage_free` flag.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Observations are equally spaced and time-ordered
- The data-generating process is sufficiently stable for the past to inform the future
- Prediction intervals from models assume correct specification; conformal intervals assume exchangeable errors across origins.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `baselines`: O(n)
- `arima`: O(n * state_dim^2 * iterations)
- `exponential_smoothing`: O(n * iterations)
- `unobserved_components`: O(n * state_dim^2)
- `stl_decomposition`: O(n)
- `garch`: O(n * iterations)
- `var`: O(n k^2 p)
- `hierarchical`: O(nodes * model cost)
- `ensemble`: sum of member costs
- `rolling_origin_evaluation`: O(n_origins * sum of model costs)
- `conformal_forecast`: O(n_calibration_origins * model cost)

## Known limitations

- Model-based intervals assume correct specification and Gaussian errors; check empirical coverage.
- GARCH is a Gaussian/Student-t GARCH(1,1) only (the 'arch' package is optional and not used).
- Hierarchical reconciliation supports a two-level hierarchy (total = sum of bottom series).
- Automatic ARIMA order search is a small AIC grid, not a full stepwise auto.arima, and is non-seasonal unless `seasonal_order` is given: on M4's hourly series its sMAPE is about twice auto.arima's (docs/EXTERNAL_VALIDATION.md).
- No automatic ETS model selection (the model is fixed by trend/damped/seasonal) and no Theta method.

## Example use cases

- Monthly demand forecasting with SARIMA vs ETS backtest
- Volatility forecasting with GARCH
- Coherent regional/national forecasts
- Forecast intervals with guaranteed empirical coverage

Example request:

```json
{
  "engine_id": "forecasting",
  "algorithm_id": "baselines",
  "inputs": {
    "y": [1, 2, 3, 4, 5, 6]
  },
  "parameters": {"horizon": 2, "season_length": 2},
  "seed": 0
}
```

## Validation benchmark

Seasonal synthetic series (trend + period-12 seasonality + noise): rolling-origin evaluation where SARIMA and ETS beat naive and seasonal-naive on MASE; GARCH(1,1) recovers simulated parameters. External: the M4 competition's published benchmark scores and forecasts (docs/EXTERNAL_VALIDATION.md).

`tests/engines/test_forecasting.py` (8 tests): seasonal synthetic series where SARIMA/ETS beat naive baselines on MASE in rolling-origin evaluation (leakage check passes; reversed timestamps rejected); exact baseline formulas; ARIMA/ETS/UCM accuracy against the known signal; GARCH parameter recovery; VAR, hierarchy coherence, ensembles and conformal coverage.

External: the M4 competition (Makridakis, Spiliotis & Assimakopoulos 2018, 2020), from the organisers' published
files (`tests/validation/test_m4.py`, `docs/EXTERNAL_VALIDATION.md`; fetched by `scripts/fetch_m4.py`, no licence
stated, not committed). `baselines` reproduces the published Naive and seasonal-naive sMAPE, MASE and Naive
interval scores (MSIS, ACD) exactly on all 100,000 series, and `forecast_metrics` equals the organisers' sMAPE and
MASE definitions. With the organisers' seasonal adjustment (ported in `validation/m4.py` and checked by reproducing
their Naive2 forecasts), `exponential_smoothing` matches their SES forecasts to within 1% on 98-100% of sampled
series; Holt and Damped differ more (the two libraries fit smoothing parameters and initial states differently).
The comparison found that the default ARIMA search is non-seasonal (hourly sMAPE 28.9 against auto.arima's 15.4 on
50 series) and that the engine has no automatic ETS selection or Theta method; these are listed as limitations.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 11 (table above).

Planned (not implemented):

- seasonal ARIMA order search
- automatic ETS model selection (AICc)
- Theta method
- MinT (trace minimisation) reconciliation
- multi-level/grouped hierarchies
- statsforecast/sktime/darts adapters
- Prophet adapter
- EGARCH/GJR-GARCH via arch
- TBATS / multiple seasonalities
- global ML forecasters
