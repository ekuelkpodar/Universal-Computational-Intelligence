"""Engine 14 — Forecasting Engine: statistical forecasting with mandatory baselines, honest prediction
intervals, leakage-free rolling-origin evaluation and interval calibration."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
from pydantic import Field
from scipy import optimize, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array

BASELINES = ("naive", "seasonal_naive", "drift", "mean")
MODELS = Literal["naive", "seasonal_naive", "drift", "mean", "arima", "ets", "holt_winters", "ucm"]


# --------------------------------------------------------------------------- metrics


def forecast_metrics(y: np.ndarray, f: np.ndarray, train: np.ndarray, m: int) -> dict[str, float]:
    e = y - f
    mae = float(np.mean(np.abs(e)))
    lag = m if len(train) > m else 1
    scale = float(np.mean(np.abs(train[lag:] - train[:-lag]))) if len(train) > lag else np.nan
    nz = np.abs(y) > 1e-12
    return {"MAE": mae, "RMSE": float(np.sqrt(np.mean(e**2))),
            "MAPE": float(np.mean(np.abs(e[nz] / y[nz])) * 100) if nz.any() else float("nan"),
            "sMAPE": float(np.mean(2 * np.abs(e) / np.maximum(np.abs(y) + np.abs(f), 1e-12)) * 100),
            "MASE": mae / scale if scale and np.isfinite(scale) and scale > 0 else float("nan")}


# --------------------------------------------------------------------------- model zoo


def _baseline(model: str, y: np.ndarray, h: int, m: int, level: float):
    T = len(y)
    z = stats.norm.ppf(0.5 + level / 2)
    hs = np.arange(1, h + 1)
    if model == "naive":
        mean = np.full(h, y[-1])
        res = np.diff(y)
        sd = np.sqrt(np.mean(res**2)) * np.sqrt(hs)
    elif model == "seasonal_naive":
        if T <= m:
            raise InputValidationError("seasonal_naive needs more than one season of data")
        mean = np.array([y[T - m + ((k - 1) % m)] for k in hs])
        res = y[m:] - y[:-m]
        sd = np.sqrt(np.mean(res**2)) * np.sqrt(np.floor((hs - 1) / m) + 1)
    elif model == "drift":
        slope = (y[-1] - y[0]) / (T - 1)
        mean = y[-1] + slope * hs
        res = np.diff(y) - slope
        sd = np.sqrt(np.sum(res**2) / max(T - 2, 1)) * np.sqrt(hs * (1 + hs / (T - 1)))
    else:
        mean = np.full(h, y.mean())
        sd = np.full(h, y.std(ddof=1) * np.sqrt(1 + 1 / T))
    return mean, mean - z * sd, mean + z * sd, {}


def fit_forecast(model: str, y: np.ndarray, h: int, m: int, level: float, *, order=(1, 0, 0), seasonal_order=None,
                 exog=None, exog_future=None, trend: str | None = "add", seasonal: str | None = "add",
                 damped: bool = False):
    """Return (mean, lower, upper, info) for an h-step forecast."""
    if model in BASELINES:
        return _baseline(model, y, h, m, level)
    import pandas as pd

    alpha = 1 - level
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model == "arima":
            from statsmodels.tsa.statespace.sarimax import SARIMAX

            so = tuple(seasonal_order) if seasonal_order else (0, 0, 0, 0)
            if any(v < 0 for v in so) or (any(so[:3]) and so[3] < 2) or (not any(so[:3]) and so[3] == 1):
                raise InputValidationError(f"seasonal_order (P, D, Q, s) = {so} is invalid: orders must be >= 0 and a "
                                           "seasonal model needs a period s >= 2")
            d_total = order[1] + so[1]
            res = SARIMAX(y, exog=exog, order=tuple(order), seasonal_order=so,
                          trend="c" if d_total <= 1 else "n").fit(disp=False)  # constant on differenced series = drift
            fc = res.get_forecast(h, exog=exog_future)
            ci = np.asarray(fc.conf_int(alpha=alpha))
            info = {"aic": float(res.aic), "bic": float(res.bic), "params": dict(zip(res.model.param_names,
                                                                                      np.asarray(res.params).tolist(), strict=True)),
                    "ljung_box_p": _ljung_box(np.asarray(res.resid)[max(sum(order), so[3] * (so[1] + so[0])) :])}
            return np.asarray(fc.predicted_mean), ci[:, 0], ci[:, 1], info
        if model == "ets":
            from statsmodels.tsa.exponential_smoothing.ets import ETSModel

            use_season = seasonal if (seasonal and m > 1 and len(y) >= 2 * m) else None
            mdl = ETSModel(pd.Series(y), error="add", trend=trend, damped_trend=damped and trend is not None,
                           seasonal=use_season, seasonal_periods=m if use_season else None)
            res = mdl.fit(disp=False)
            pr = res.get_prediction(start=len(y), end=len(y) + h - 1).summary_frame(alpha=alpha)
            info = {"aic": float(res.aic), "spec": f"ETS(A,{(trend or 'N')[0].upper()}{'d' if damped and trend else ''},"
                                                   f"{(use_season or 'N')[0].upper()})",
                    "ljung_box_p": _ljung_box(np.asarray(res.resid))}
            return pr["mean"].to_numpy(), pr["pi_lower"].to_numpy(), pr["pi_upper"].to_numpy(), info
        if model == "holt_winters":
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            use_season = seasonal if (seasonal and m > 1 and len(y) >= 2 * m) else None
            res = ExponentialSmoothing(y, trend=trend, damped_trend=damped and trend is not None, seasonal=use_season,
                                       seasonal_periods=m if use_season else None).fit()
            mean = np.asarray(res.forecast(h))
            sims = np.asarray(res.simulate(h, repetitions=500, error="add", random_state=0))
            lo, hi = np.quantile(sims, [alpha / 2, 1 - alpha / 2], axis=1)
            return mean, lo, hi, {"sse": float(res.sse), "interval_method": "simulation (500 paths)"}
        if model == "ucm":
            from statsmodels.tsa.statespace.structural import UnobservedComponents

            kw: dict[str, Any] = {"level": "local linear trend" if trend else "local level"}
            if m > 1 and len(y) >= 2 * m:
                kw["freq_seasonal"] = [{"period": m, "harmonics": max(1, min(m // 2, 4))}]
            res = UnobservedComponents(y, **kw).fit(disp=False)
            fc = res.get_forecast(h)
            ci = np.asarray(fc.conf_int(alpha=alpha))
            return np.asarray(fc.predicted_mean), ci[:, 0], ci[:, 1], {"aic": float(res.aic)}
    raise InputValidationError(f"unknown model {model}")


def _ljung_box(resid: np.ndarray, lags: int = 10) -> float | None:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    resid = resid[np.isfinite(resid)]
    if len(resid) < lags + 5:
        return None
    return float(acorr_ljungbox(resid, lags=[lags])["lb_pvalue"].iloc[0])


def _parse_times(timestamps, n):
    if timestamps is None:
        return None
    import pandas as pd

    if len(timestamps) != n:
        raise InputValidationError("timestamps length must equal series length")
    ts = pd.to_datetime(pd.Series(timestamps), utc=True, errors="raise") if isinstance(timestamps[0], str) \
        else pd.Series(np.asarray(timestamps, float))
    if not ts.is_monotonic_increasing or ts.duplicated().any():
        raise InputValidationError("timestamps must be strictly increasing")
    return ts


# --------------------------------------------------------------------------- inputs


class SeriesInputs(Inputs):
    y: list[float] = Field(..., min_length=4, max_length=100_000)
    horizon: int = Field(12, ge=1, le=1000)
    season_length: int = Field(1, ge=1, le=366)
    level: float = Field(0.95, gt=0.5, lt=1)


class ARIMAInputs(SeriesInputs):
    order: tuple[int, int, int] | None = Field(None, description="(p, d, q); None -> AIC search over a small grid")
    seasonal_order: tuple[int, int, int, int] | None = None
    exog: list[list[float]] | None = Field(None, description="dynamic regression: n x k regressors")
    exog_future: list[list[float]] | None = Field(None, description="horizon x k future regressors")
    max_p: int = Field(2, ge=0, le=5)
    max_q: int = Field(2, ge=0, le=5)


class ETSInputs(SeriesInputs):
    trend: Literal["add", "none"] = "add"
    seasonal: Literal["add", "none"] = "add"
    damped: bool = False
    implementation: Literal["ets", "holt_winters"] = "ets"


class UCMInputs(SeriesInputs):
    trend: bool = True


class STLInputs(Inputs):
    y: list[float] = Field(..., min_length=8, max_length=100_000)
    season_length: int = Field(..., ge=2, le=366)
    robust: bool = True


class GARCHInputs(Inputs):
    returns: list[float] = Field(..., min_length=50, max_length=100_000)
    horizon: int = Field(10, ge=1, le=1000)
    distribution: Literal["normal", "t"] = "normal"


class VARInputs(Inputs):
    series: dict[str, list[float]] = Field(..., min_length=2, max_length=20)
    horizon: int = Field(10, ge=1, le=500)
    max_lags: int = Field(8, ge=1, le=30)
    level: float = Field(0.95, gt=0.5, lt=1)


class HierInputs(Inputs):
    bottom: dict[str, list[float]] = Field(..., min_length=2, max_length=200, description="bottom-level series")
    horizon: int = Field(6, ge=1, le=500)
    model: MODELS = "ets"
    season_length: int = Field(1, ge=1, le=366)
    holdout: int = Field(0, ge=0, le=500, description="evaluate on the last `holdout` points")


class EnsembleInputs(SeriesInputs):
    models: list[MODELS] = Field(["naive", "seasonal_naive", "drift", "ets", "arima"], min_length=2, max_length=8)
    combination: Literal["mean", "median"] = "mean"


class RollingInputs(Inputs):
    y: list[float] = Field(..., min_length=10, max_length=20_000)
    timestamps: list[str] | list[float] | None = None
    models: list[MODELS] = Field(["ets", "arima"], min_length=1, max_length=8)
    horizon: int = Field(12, ge=1, le=500)
    season_length: int = Field(1, ge=1, le=366)
    initial_train: int | None = Field(None, ge=4, description="default: n - horizon - (n_origins-1)*step")
    step: int = Field(1, ge=1, le=1000)
    n_origins: int = Field(8, ge=1, le=60)
    level: float = Field(0.95, gt=0.5, lt=1)
    arima_order: tuple[int, int, int] = (1, 0, 0)
    arima_seasonal_order: tuple[int, int, int, int] | None = None
    conformal: bool = True


class ConformalInputs(SeriesInputs):
    model: MODELS = "ets"
    n_calibration_origins: int = Field(20, ge=5, le=200)
    arima_order: tuple[int, int, int] = (1, 0, 0)
    arima_seasonal_order: tuple[int, int, int, int] | None = None


# --------------------------------------------------------------------------- engine


class ForecastingEngine(Engine):
    id = "forecasting"
    number = 14
    name = "Forecasting Engine"
    description = ("Statistical forecasting with prediction intervals: ARIMA/SARIMA and dynamic regression (SARIMAX), "
                   "ETS / Holt-Winters, unobserved-components state-space models, STL decomposition, GARCH(1,1) "
                   "volatility, VAR, hierarchical reconciliation (bottom-up, OLS), ensembles, leakage-free rolling-origin "
                   "evaluation with MAE/RMSE/MAPE/sMAPE/MASE and interval coverage, and conformal interval calibration. "
                   "Naive, seasonal-naive, drift and mean baselines are always reported.")
    subsystem = "statistics-and-learning"
    domains = ["economics", "energy", "epidemiology", "operations", "climate", "finance", "demand-planning"]
    primary_packages = ["statsmodels", "numpy", "scipy", "pandas"]
    optional_packages = ["arch", "statsforecast", "sktime", "darts", "prophet"]
    data_modalities = ["time-series"]
    assumptions = ["Observations are equally spaced and time-ordered", "The data-generating process is sufficiently "
                   "stable for the past to inform the future"]
    limitations = ["Model-based intervals assume correct specification and Gaussian errors; check empirical coverage.",
                   "GARCH is a Gaussian/Student-t GARCH(1,1) only (the 'arch' package is optional and not used).",
                   "Hierarchical reconciliation supports a two-level hierarchy (total = sum of bottom series).",
                   "Automatic ARIMA order search is a small AIC grid, not a full stepwise auto.arima, and is "
                   "non-seasonal unless seasonal_order is given: on M4's hourly series its sMAPE is about twice "
                   "auto.arima's (docs/EXTERNAL_VALIDATION.md).",
                   "No automatic ETS model selection (the model is fixed by trend/damped/seasonal) and no Theta method."]
    planned = ["seasonal ARIMA order search", "automatic ETS model selection (AICc)", "Theta method",
               "MinT (trace minimisation) reconciliation", "multi-level/grouped hierarchies", "statsforecast/sktime/darts "
               "adapters", "Prophet adapter", "EGARCH/GJR-GARCH via arch", "TBATS / multiple seasonalities",
               "global ML forecasters"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Seasonal synthetic series (trend + period-12 seasonality + noise): rolling-origin evaluation where "
                 "SARIMA and ETS beat naive and seasonal-naive on MASE; GARCH(1,1) recovers simulated parameters. "
                 "External: the M4 competition's published benchmark scores and forecasts (docs/EXTERNAL_VALIDATION.md).")

    def _with_baselines(self, out: Out, y, h, m, level):
        base = {}
        for b in BASELINES:
            if b == "seasonal_naive" and (m <= 1 or len(y) <= m):
                continue
            mean, lo, hi, _ = _baseline(b, y, h, m, level)
            base[b] = {"mean": mean, "lower": lo, "upper": hi}
        out.outputs["baselines"] = base
        return out

    def _forecast_out(self, model, y, h, m, level, mean, lo, hi, info) -> Out:
        out = Out({"model": model, "horizon": h, "level": level, "forecast": mean, "lower": lo, "upper": hi,
                   "model_info": info})
        self._with_baselines(out, y, h, m, level)
        out.check("finite_forecast", bool(np.all(np.isfinite(mean))), None)
        lb = info.get("ljung_box_p")
        if lb is not None:
            out.check("residuals_white_noise_ljung_box", lb > 0.05, lb, severity="warning")
        out.uncertainty.append(UncertaintyEstimate(quantity="forecast", estimate=np.asarray(mean).tolist(),
                                                   lower=np.asarray(lo).tolist(), upper=np.asarray(hi).tolist(),
                                                   level=level, kind="prediction_interval", source="mixed", method=model,
                                                   interpretation="Model-based interval assuming correct specification; "
                                                                  "parameter uncertainty is usually not included."))
        n = len(y)
        xs = list(range(n, n + h))
        out.visualizations.append(viz.band(f"{model} forecast", xs, mean, lo, hi, name="forecast",
                                           observed=(list(range(max(0, n - 300), n)), y[-300:])))
        return out

    # ------------------------------------------------------------------ baselines
    @algorithm("baselines", inputs=SeriesInputs, capabilities=["baseline_forecasting"],
               backend="numpy (Hyndman & Athanasopoulos FPP formulas)", complexity="O(n)",
               assumptions=["Residuals are uncorrelated with constant variance (interval formulas)"])
    def baselines(self, p: SeriesInputs, ctx) -> Out:
        """Naive, seasonal naive, drift and mean forecasts with prediction intervals."""
        y = as_array(p.y, "y", 1)
        out = Out({"horizon": p.horizon, "level": p.level})
        self._with_baselines(out, y, p.horizon, p.season_length, p.level)
        out.visualizations.append(viz.line("Baseline forecasts", list(range(len(y), len(y) + p.horizon)),
                                           {k: v["mean"] for k, v in out.outputs["baselines"].items()}, "t", "forecast"))
        return out

    # ------------------------------------------------------------------ ARIMA / SARIMAX
    @algorithm("arima", inputs=ARIMAInputs, capabilities=["arima", "sarima", "dynamic_regression", "prediction_intervals"],
               backend="statsmodels SARIMAX (Kalman filter MLE)", requires=["statsmodels"],
               complexity="O(n * state_dim^2 * iterations)",
               assumptions=["Stationarity after differencing", "Gaussian innovations",
                            "Future regressors are known (dynamic regression)"])
    def arima(self, p: ARIMAInputs, ctx) -> Out:
        """(S)ARIMA(X) forecast with prediction intervals; optional AIC order search."""
        y = as_array(p.y, "y", 1)
        exog = as_array(p.exog, "exog", 2) if p.exog is not None else None
        exf = as_array(p.exog_future, "exog_future", 2) if p.exog_future is not None else None
        if exog is not None and (len(exog) != len(y) or exf is None or len(exf) != p.horizon):
            raise InputValidationError("exog must be n x k and exog_future horizon x k")
        search = []
        order = p.order
        if order is None:
            from statsmodels.tsa.stattools import adfuller

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = 0 if adfuller(y)[1] < 0.05 else 1
            best = None
            for pp in range(p.max_p + 1):
                for qq in range(p.max_q + 1):
                    ctx.check_cancelled()
                    try:
                        _, _, _, info = fit_forecast("arima", y, 1, p.season_length, p.level, order=(pp, d, qq),
                                                     seasonal_order=p.seasonal_order, exog=exog,
                                                     exog_future=exf[:1] if exf is not None else None)
                    except Exception:  # noqa: BLE001 - skip non-convergent orders
                        continue
                    search.append({"order": [pp, d, qq], "aic": info["aic"]})
                    if best is None or info["aic"] < best[1]:
                        best = ((pp, d, qq), info["aic"])
            if best is None:
                raise InputValidationError("no ARIMA order could be fitted")
            order = best[0]
        mean, lo, hi, info = fit_forecast("arima", y, p.horizon, p.season_length, p.level, order=order,
                                          seasonal_order=p.seasonal_order, exog=exog, exog_future=exf)
        info["order"] = list(order)
        info["seasonal_order"] = list(p.seasonal_order) if p.seasonal_order else None
        out = self._forecast_out("arima", y, p.horizon, p.season_length, p.level, mean, lo, hi, info)
        if search:
            out.outputs["order_search"] = search
        return out

    # ------------------------------------------------------------------ ETS
    @algorithm("exponential_smoothing", inputs=ETSInputs, capabilities=["exponential_smoothing", "holt_winters", "ets"],
               backend="statsmodels ETSModel (state space) / ExponentialSmoothing (Holt-Winters)", requires=["statsmodels"],
               complexity="O(n * iterations)", assumptions=["Additive errors", "Stable seasonal pattern"])
    def exponential_smoothing(self, p: ETSInputs, ctx) -> Out:
        """ETS / Holt-Winters forecast with prediction intervals."""
        y = as_array(p.y, "y", 1)
        model = "ets" if p.implementation == "ets" else "holt_winters"
        mean, lo, hi, info = fit_forecast(model, y, p.horizon, p.season_length, p.level,
                                          trend=None if p.trend == "none" else "add",
                                          seasonal=None if p.seasonal == "none" else "add", damped=p.damped)
        return self._forecast_out(model, y, p.horizon, p.season_length, p.level, mean, lo, hi, info)

    # ------------------------------------------------------------------ UCM
    @algorithm("unobserved_components", inputs=UCMInputs, capabilities=["state_space_models", "structural_time_series"],
               backend="statsmodels UnobservedComponents", requires=["statsmodels"], complexity="O(n * state_dim^2)",
               assumptions=["Gaussian disturbances", "Trend/level and trigonometric seasonal components"])
    def unobserved_components(self, p: UCMInputs, ctx) -> Out:
        """Structural (unobserved components) state-space forecast."""
        y = as_array(p.y, "y", 1)
        mean, lo, hi, info = fit_forecast("ucm", y, p.horizon, p.season_length, p.level, trend="add" if p.trend else None)
        return self._forecast_out("ucm", y, p.horizon, p.season_length, p.level, mean, lo, hi, info)

    # ------------------------------------------------------------------ STL
    @algorithm("stl_decomposition", inputs=STLInputs, capabilities=["seasonal_decomposition"],
               backend="statsmodels STL (LOESS)", requires=["statsmodels"], complexity="O(n)",
               assumptions=["Additive decomposition y = trend + seasonal + remainder"])
    def stl_decomposition(self, p: STLInputs, ctx) -> Out:
        """STL decomposition with strength of trend and seasonality (Wang, Smith & Hyndman)."""
        from statsmodels.tsa.seasonal import STL

        y = as_array(p.y, "y", 1)
        if len(y) < 2 * p.season_length:
            raise InputValidationError("need at least two full seasons")
        r = STL(y, period=p.season_length, robust=p.robust).fit()
        tr, se, re = np.asarray(r.trend), np.asarray(r.seasonal), np.asarray(r.resid)
        ft = max(0.0, 1 - np.var(re) / np.var(tr + re))
        fs = max(0.0, 1 - np.var(re) / np.var(se + re))
        out = Out({"trend": tr, "seasonal": se, "remainder": re, "strength_of_trend": float(ft),
                   "strength_of_seasonality": float(fs), "seasonal_profile": se[-p.season_length:]})
        out.check("reconstruction_exact", float(np.max(np.abs(tr + se + re - y))) < 1e-8, None)
        x = list(range(len(y)))
        out.visualizations.append(viz.line("STL decomposition", x, {"observed": y, "trend": tr, "seasonal": se,
                                                                     "remainder": re}, "t", "value"))
        return out

    # ------------------------------------------------------------------ GARCH
    @algorithm("garch", inputs=GARCHInputs, capabilities=["volatility_forecasting", "garch"],
               backend="GARCH(1,1) maximum likelihood (scipy SLSQP); 'arch' package optional, not required",
               complexity="O(n * iterations)",
               assumptions=["Constant conditional mean", "Gaussian or Student-t standardized innovations",
                            "Covariance stationarity (alpha + beta < 1)"])
    def garch(self, p: GARCHInputs, ctx) -> Out:
        """Fit GARCH(1,1) by MLE; report parameters with SEs, persistence, half-life and variance forecasts."""
        r = as_array(p.returns, "returns", 1)
        n = len(r)
        v0 = float(np.var(r))

        def sigma2(theta):
            mu, om, a, b = theta[:4]
            e = r - mu
            s2 = np.empty(n)
            s2[0] = v0
            for t in range(1, n):
                s2[t] = om + a * e[t - 1] ** 2 + b * s2[t - 1]
            return e, s2

        def nll(theta):
            e, s2 = sigma2(theta)
            s2 = np.maximum(s2, 1e-300)
            if p.distribution == "normal":
                return 0.5 * np.sum(np.log(2 * np.pi) + np.log(s2) + e**2 / s2)
            nu = theta[4]
            z2 = e**2 / s2
            from scipy.special import gammaln

            c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            return -np.sum(c - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(z2 / (nu - 2)))

        x0 = [float(np.mean(r)), 0.05 * v0, 0.08, 0.88] + ([8.0] if p.distribution == "t" else [])
        bounds = [(None, None), (1e-12, None), (0, 1), (0, 1)] + ([(2.05, 200)] if p.distribution == "t" else [])
        cons = [{"type": "ineq", "fun": lambda th: 0.9999 - th[2] - th[3]}]
        res = optimize.minimize(nll, x0, method="SLSQP", bounds=bounds, constraints=cons,
                                options={"maxiter": 500, "ftol": 1e-10})
        th = res.x
        # numerical Hessian for standard errors
        k = len(th)
        H = np.zeros((k, k))
        hstep = np.maximum(np.abs(th), 1e-4) * 1e-4
        for i in range(k):
            for j in range(i, k):
                ei, ej = np.eye(k)[i] * hstep[i], np.eye(k)[j] * hstep[j]
                H[i, j] = H[j, i] = (nll(th + ei + ej) - nll(th + ei - ej) - nll(th - ei + ej) + nll(th - ei - ej)) / (4 * hstep[i] * hstep[j])
        try:
            se = np.sqrt(np.maximum(np.diag(np.linalg.inv(H)), 0))
        except np.linalg.LinAlgError:
            se = np.full(k, np.nan)
        mu, om, a, b = th[:4]
        e, s2 = sigma2(th)
        pers = a + b
        lr = om / (1 - pers) if pers < 1 else np.inf
        nxt = om + a * e[-1] ** 2 + b * s2[-1]
        hs = np.arange(1, p.horizon + 1)
        fvar = lr + pers ** (hs - 1) * (nxt - lr) if pers < 1 else nxt + om * (hs - 1)
        names = ["mu", "omega", "alpha", "beta"] + (["nu"] if p.distribution == "t" else [])
        out = Out({"parameters": dict(zip(names, th.tolist(), strict=True)), "standard_errors": dict(zip(names, se.tolist(), strict=True)),
                   "persistence": float(pers), "long_run_variance": float(lr),
                   "half_life": float(np.log(0.5) / np.log(pers)) if 0 < pers < 1 else None,
                   "conditional_volatility": np.sqrt(s2), "variance_forecast": fvar, "volatility_forecast": np.sqrt(fvar),
                   "log_likelihood": float(-res.fun), "converged": bool(res.success), "distribution": p.distribution,
                   "backend_note": "native GARCH(1,1) MLE; the optional 'arch' package is not used"})
        out.check("converged", res.success, str(res.message))
        out.check("stationary", pers < 1, float(pers))
        z = e / np.sqrt(s2)
        lb = _ljung_box(z**2)
        out.outputs["ljung_box_p_squared_std_resid"] = lb
        if lb is not None:
            out.check("no_remaining_arch_effects", lb > 0.05, lb, severity="warning")
        out.visualizations.append(viz.line("Conditional volatility", list(range(n)), {"sigma_t": np.sqrt(s2)}, "t", "sigma"))
        return out

    # ------------------------------------------------------------------ VAR
    @algorithm("var", inputs=VARInputs, capabilities=["multivariate_forecasting", "vector_autoregression"],
               backend="statsmodels VAR (OLS, AIC lag selection)", requires=["statsmodels"], complexity="O(n k^2 p)",
               assumptions=["Stationary multivariate series", "Linear dynamics", "Gaussian innovations for intervals"])
    def var(self, p: VARInputs, ctx) -> Out:
        """Vector autoregression with AIC lag selection, stability check and forecast intervals."""
        from statsmodels.tsa.api import VAR

        names = list(p.series)
        if len({len(v) for v in p.series.values()}) > 1:
            raise InputValidationError(f"series must have equal length: { {k: len(v) for k, v in p.series.items()} }")
        Y = np.column_stack([as_array(p.series[k], k, 1) for k in names])
        if len(Y) < 3 * p.max_lags + 10:
            raise InputValidationError("series too short for max_lags")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            flat = [k for k, col in zip(names, Y.T, strict=True) if np.ptp(col) == 0]
        if flat:
            raise InputValidationError(f"constant series cannot enter a VAR (singular covariance): {flat}")
        res = VAR(Y).fit(maxlags=p.max_lags, ic="aic")
        lag = max(res.k_ar, 1)
        if res.k_ar == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = VAR(Y).fit(1)
        mean, lo, hi = res.forecast_interval(Y[-lag:], p.horizon, alpha=1 - p.level)
        out = Out({"variables": names, "lag_order": int(res.k_ar), "is_stable": bool(res.is_stable()),
                   "forecast": {k: mean[:, i] for i, k in enumerate(names)},
                   "lower": {k: lo[:, i] for i, k in enumerate(names)}, "upper": {k: hi[:, i] for i, k in enumerate(names)},
                   "coefficients": res.coefs, "aic": float(res.aic), "level": p.level})
        out.check("stable_var", res.is_stable(), None)
        out.visualizations.append(viz.line("VAR forecast", list(range(len(Y), len(Y) + p.horizon)),
                                           {k: mean[:, i] for i, k in enumerate(names)}, "t", "forecast"))
        return out

    # ------------------------------------------------------------------ hierarchical
    @algorithm("hierarchical", inputs=HierInputs, capabilities=["hierarchical_forecasting", "forecast_reconciliation"],
               backend="base forecasts + bottom-up and OLS reconciliation (numpy)", complexity="O(nodes * model cost)",
               assumptions=["Two-level hierarchy: total = sum of bottom series", "OLS reconciliation assumes equal "
                            "base-forecast error variances"])
    def hierarchical(self, p: HierInputs, ctx) -> Out:
        """Coherent forecasts for a total and its components (bottom-up and OLS projection)."""
        names = list(p.bottom)
        if len({len(v) for v in p.bottom.values()}) > 1:
            raise InputValidationError(f"bottom series must have equal length: { {k: len(v) for k, v in p.bottom.items()} }")
        B = np.column_stack([as_array(p.bottom[k], k, 1) for k in names])
        n, k = B.shape
        if p.holdout >= n - 4:
            raise InputValidationError("holdout too large")
        train = B[: n - p.holdout] if p.holdout else B
        h = p.holdout or p.horizon
        total = train.sum(1)
        S = np.vstack([np.ones((1, k)), np.eye(k)])
        series = [total] + [train[:, j] for j in range(k)]
        base = np.array([fit_forecast(p.model, s, h, p.season_length, 0.95)[0] for s in series])  # (k+1) x h
        bu = S @ base[1:]
        P = np.linalg.solve(S.T @ S, S.T)
        ols = S @ P @ base
        labels = ["total"] + names
        out = Out({"nodes": labels, "base": dict(zip(labels, base, strict=True)), "bottom_up": dict(zip(labels, bu, strict=True)),
                   "ols_reconciled": dict(zip(labels, ols, strict=True)), "model": p.model,
                   "base_incoherence": float(np.max(np.abs(base[0] - base[1:].sum(0))))})
        out.check("bottom_up_coherent", float(np.max(np.abs(bu[0] - bu[1:].sum(0)))) < 1e-8, None)
        out.check("ols_coherent", float(np.max(np.abs(ols[0] - ols[1:].sum(0)))) < 1e-8, None)
        if p.holdout:
            actual = np.vstack([B[n - p.holdout:].sum(1), B[n - p.holdout:].T])
            out.outputs["holdout_mae"] = {m: dict(zip(labels, np.mean(np.abs(f - actual), axis=1).tolist(), strict=True))
                                          for m, f in (("base", base), ("bottom_up", bu), ("ols", ols))}
        return out

    # ------------------------------------------------------------------ ensembles
    @algorithm("ensemble", inputs=EnsembleInputs, capabilities=["forecast_combination", "ensemble_forecasting"],
               backend="mean/median of member forecasts", requires=["statsmodels"], complexity="sum of member costs",
               assumptions=["Ensemble interval = combination of member bounds (heuristic, not calibrated)"])
    def ensemble(self, p: EnsembleInputs, ctx) -> Out:
        """Combine forecasts from several models (mean or median)."""
        y = as_array(p.y, "y", 1)
        members = {}
        for mdl in p.models:
            ctx.check_cancelled()
            so = (0, 1, 1, p.season_length) if mdl == "arima" and p.season_length > 1 and len(y) > 2 * p.season_length else None
            mean, lo, hi, _ = fit_forecast(mdl, y, p.horizon, p.season_length, p.level, seasonal_order=so)
            members[mdl] = {"mean": mean, "lower": lo, "upper": hi}
        agg = np.mean if p.combination == "mean" else np.median
        mean = agg([m["mean"] for m in members.values()], axis=0)
        lo = agg([m["lower"] for m in members.values()], axis=0)
        hi = agg([m["upper"] for m in members.values()], axis=0)
        out = self._forecast_out(f"ensemble_{p.combination}", y, p.horizon, p.season_length, p.level, mean, lo, hi,
                                 {"members": list(members)})
        out.outputs["members"] = members
        out.warnings.append("Ensemble intervals combine member bounds heuristically; check coverage with rolling-origin evaluation.")
        return out

    # ------------------------------------------------------------------ rolling origin
    @algorithm("rolling_origin_evaluation", inputs=RollingInputs,
               capabilities=["forecast_evaluation", "backtesting", "interval_calibration", "conformal_prediction"],
               backend="expanding-window rolling origin; statsmodels models + baselines", requires=["statsmodels"],
               complexity="O(n_origins * sum of model costs)",
               assumptions=["Training data at each origin strictly precede the forecast origin (verified)",
                            "Exchangeable forecast errors across origins for conformal calibration"])
    def rolling_origin_evaluation(self, p: RollingInputs, ctx) -> Out:
        """Leakage-free backtest: metrics (MAE/RMSE/MAPE/sMAPE/MASE), interval coverage and conformal calibration."""
        y = as_array(p.y, "y", 1)
        n, h, m = len(y), p.horizon, p.season_length
        ts = _parse_times(p.timestamps, n)
        init = p.initial_train or n - h - (p.n_origins - 1) * p.step
        if init < max(4, 2 * m if m > 1 else 4):
            raise InputValidationError("not enough data for the requested origins/horizon/season length")
        origins = [init + i * p.step for i in range(p.n_origins) if init + i * p.step + h <= n]
        models = list(dict.fromkeys(list(p.models) + list(BASELINES if m > 1 else ("naive", "drift", "mean"))))
        res: dict[str, dict[str, list]] = {mm: {"f": [], "lo": [], "hi": [], "y": [], "metrics": []} for mm in models}
        leakage_checks = []
        for i, o in enumerate(origins):
            ctx.check_cancelled()
            ctx.progress(i / len(origins), f"origin {o}")
            train, test = y[:o], y[o: o + h]
            ok = (len(train) == o) and (o - 1 < o)
            if ts is not None:
                ok = ok and bool(ts.iloc[o - 1] < ts.iloc[o])
            leakage_checks.append(ok)
            for mm in models:
                mean, lo, hi, _ = fit_forecast(mm, train, h, m, p.level, order=p.arima_order,
                                               seasonal_order=p.arima_seasonal_order)
                r = res[mm]
                r["f"].append(mean)
                r["lo"].append(lo)
                r["hi"].append(hi)
                r["y"].append(test)
                r["metrics"].append(forecast_metrics(test, mean, train, m))
        summary = {}
        for mm, r in res.items():
            F, Lo, Hi, Yt = map(np.array, (r["f"], r["lo"], r["hi"], r["y"]))
            met = {k: float(np.nanmean([d[k] for d in r["metrics"]])) for k in r["metrics"][0]}
            met["coverage"] = float(np.mean((Yt >= Lo) & (Yt <= Hi)))
            met["mean_interval_width"] = float(np.mean(Hi - Lo))
            met["mae_by_horizon"] = np.mean(np.abs(Yt - F), axis=0).tolist()
            if p.conformal and len(origins) >= 4:
                half = len(origins) // 2
                q = np.quantile(np.abs(Yt[:half] - F[:half]), p.level, axis=0, method="higher")
                met["conformal_halfwidth_by_horizon"] = q.tolist()
                met["conformal_coverage_on_later_origins"] = float(np.mean(np.abs(Yt[half:] - F[half:]) <= q))
                met["model_coverage_on_later_origins"] = float(np.mean((Yt[half:] >= Lo[half:]) & (Yt[half:] <= Hi[half:])))
            summary[mm] = met
        # one metric for every model: MASE when it is defined for all of them, otherwise MAE (mixing the two
        # compares numbers on different scales). MASE is undefined when the in-sample naive error is zero, e.g.
        # a training window that is constant.
        metric = "MASE" if all(np.isfinite(summary[k]["MASE"]) for k in summary) else "MAE"
        ranking = sorted(summary, key=lambda k: summary[k][metric])
        best_base = min((b for b in summary if b in BASELINES), key=lambda k: summary[k][metric])
        out = Out({"origins": origins, "horizon": h, "metrics": summary, "ranking_metric": metric,
                   "ranking_by_MASE": ranking if metric == "MASE" else None, "ranking": ranking,
                   "best_baseline": best_base, "level": p.level,
                   "beats_best_baseline": {mm: bool(summary[mm][metric] < summary[best_base][metric])
                                           for mm in p.models if mm not in BASELINES},
                   "leakage_free": all(leakage_checks),
                   "split_rule": "expanding window: training = y[:origin], test = y[origin:origin+horizon]"})
        out.check("no_temporal_leakage", all(leakage_checks), leakage_checks)
        if metric == "MAE":
            undefined = sorted(k for k in summary if not np.isfinite(summary[k]["MASE"]))
            out.warnings.append(f"MASE is undefined for {', '.join(undefined)} (the in-sample naive error is zero in "
                                "some training window, e.g. a constant stretch); models are ranked by MAE instead.")
        for mm in p.models:
            cov = summary[mm]["coverage"]
            out.check(f"coverage_{mm}", abs(cov - p.level) < 0.15, cov, severity="warning")
        out.visualizations.append(viz.bar("MASE by model (rolling origin)", list(summary),
                                          [summary[k]["MASE"] for k in summary], "MASE"))
        return out

    # ------------------------------------------------------------------ conformal forecast
    @algorithm("conformal_forecast", inputs=ConformalInputs, capabilities=["probabilistic_forecasting", "conformal_prediction"],
               backend="split-conformal over rolling origins (per-horizon absolute error quantiles)",
               requires=["statsmodels"], complexity="O(n_calibration_origins * model cost)",
               assumptions=["Forecast errors at recent origins are exchangeable with future errors"])
    def conformal_forecast(self, p: ConformalInputs, ctx) -> Out:
        """Forecast with conformally calibrated, distribution-free prediction intervals."""
        y = as_array(p.y, "y", 1)
        n, h = len(y), p.horizon
        first = n - h - p.n_calibration_origins + 1
        if first < max(8, 2 * p.season_length):
            raise InputValidationError("series too short for the calibration origins")
        errs = []
        for i, o in enumerate(range(first, n - h + 1)):
            ctx.check_cancelled()
            ctx.progress(i / p.n_calibration_origins, "calibration")
            f = fit_forecast(p.model, y[:o], h, p.season_length, p.level, order=p.arima_order,
                             seasonal_order=p.arima_seasonal_order)[0]
            errs.append(np.abs(y[o: o + h] - f))
        E = np.array(errs)
        k = len(E)
        qlev = min(1.0, np.ceil((k + 1) * p.level) / k)
        q = np.quantile(E, qlev, axis=0, method="higher")
        mean, lo, hi, info = fit_forecast(p.model, y, h, p.season_length, p.level, order=p.arima_order,
                                          seasonal_order=p.arima_seasonal_order)
        out = self._forecast_out(p.model, y, h, p.season_length, p.level, mean, mean - q, mean + q, info)
        out.outputs.update({"model_lower": lo, "model_upper": hi, "conformal_halfwidth": q, "n_calibration": k,
                            "interval_method": "split conformal (finite-sample (k+1) quantile correction)"})
        out.uncertainty[0].method = f"split conformal over {k} rolling origins ({p.model} point forecast)"
        out.uncertainty[0].interpretation = ("Marginal coverage guarantee under exchangeability of errors; no "
                                             "guarantee under regime change.")
        return out
