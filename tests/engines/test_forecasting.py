import numpy as np


def _seasonal(n=144, seed=0):
    t = np.arange(n)
    return (10 + 0.05 * t + 3 * np.sin(2 * np.pi * t / 12) + np.random.default_rng(seed).normal(0, 0.5, n)).tolist()


def test_rolling_origin_benchmark_models_beat_baselines(run):
    y = _seasonal()
    r = run("forecasting", "rolling_origin_evaluation", y=y, models=["ets", "arima"], horizon=12, season_length=12,
            n_origins=6, step=3, arima_order=(1, 0, 0), arima_seasonal_order=(0, 1, 1, 12))
    o = r.outputs
    assert o["leakage_free"] and r.validation.checks[0]["name"] == "no_temporal_leakage"
    for mdl in ["ets", "arima"]:
        for b in ["naive", "seasonal_naive"]:
            assert o["metrics"][mdl]["MASE"] < o["metrics"][b]["MASE"], (mdl, b, o["metrics"])
        assert o["beats_best_baseline"][mdl]
    assert set(o["metrics"]["ets"]) >= {"MAE", "RMSE", "MAPE", "sMAPE", "MASE", "coverage"}


def test_rolling_origin_with_timestamps_checks_order(run):
    y = _seasonal(60)
    ts = [f"2024-01-{d:02d}T00:00:00+02:00" for d in range(1, 31)] + [f"2024-02-{d:02d}T00:00:00Z" for d in range(1, 30)] + \
         ["2024-03-01T00:00:00Z"]
    r = run("forecasting", "rolling_origin_evaluation", y=y, timestamps=ts, models=["drift"], horizon=3, n_origins=4)
    assert r.outputs["leakage_free"]
    bad = run("forecasting", "rolling_origin_evaluation", expect_success=False, y=y, timestamps=ts[::-1], models=["drift"],
              horizon=3, n_origins=4)
    assert bad.status.value == "failed" and "increasing" in bad.errors[0]


def test_baseline_formulas(run):
    y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    r = run("forecasting", "baselines", y=y, horizon=2, season_length=2)
    b = r.outputs["baselines"]
    assert b["naive"]["mean"] == [6, 6] and b["seasonal_naive"]["mean"] == [5, 6]
    assert np.allclose(b["drift"]["mean"], [7, 8]) and np.allclose(b["mean"]["mean"], [3.5, 3.5])
    # drift residuals are exactly 0 -> zero-width interval
    assert np.allclose(b["drift"]["lower"], b["drift"]["upper"])


def test_arima_ets_ucm_produce_intervals_and_baselines(run):
    y = _seasonal(120)
    a = run("forecasting", "arima", y=y, horizon=12, season_length=12, order=(1, 0, 0), seasonal_order=(0, 1, 1, 12))
    e = run("forecasting", "exponential_smoothing", y=y, horizon=12, season_length=12)
    u = run("forecasting", "unobserved_components", y=y, horizon=12, season_length=12)
    t = np.arange(120, 132)
    truth = 10 + 0.05 * t + 3 * np.sin(2 * np.pi * t / 12)
    for r in (a, e, u):
        f, lo, hi = map(np.array, (r.outputs["forecast"], r.outputs["lower"], r.outputs["upper"]))
        assert np.all(lo < f) and np.all(f < hi) and np.mean(np.abs(f - truth)) < 0.6
        assert "naive" in r.outputs["baselines"]
    auto = run("forecasting", "arima", y=np.cumsum(np.random.default_rng(1).normal(size=150)).tolist(), horizon=5,
               max_p=1, max_q=1)
    assert auto.outputs["model_info"]["order"][1] == 1 and len(auto.outputs["order_search"]) == 4


def test_dynamic_regression(run):
    rng = np.random.default_rng(2)
    x = rng.normal(size=130)
    y = 2 + 3 * x + rng.normal(0, 0.1, 130)
    r = run("forecasting", "arima", y=y[:120].tolist(), exog=x[:120, None].tolist(), exog_future=x[120:, None].tolist(),
            horizon=10, order=(0, 0, 0))
    assert np.max(np.abs(np.array(r.outputs["forecast"]) - y[120:])) < 0.5


def test_stl_and_garch(run):
    s = run("forecasting", "stl_decomposition", y=_seasonal(96), season_length=12)
    assert s.outputs["strength_of_seasonality"] > 0.9
    rng = np.random.default_rng(3)
    n, om, al, be = 4000, 0.1, 0.1, 0.8
    r, s2 = np.zeros(n), om / (1 - al - be)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.normal()
        s2 = om + al * r[t] ** 2 + be * s2
    g = run("forecasting", "garch", returns=r.tolist(), horizon=5)
    prm = g.outputs["parameters"]
    assert abs(prm["alpha"] - al) < 0.04 and abs(prm["beta"] - be) < 0.08 and abs(g.outputs["persistence"] - 0.9) < 0.05
    assert g.outputs["variance_forecast"][-1] < g.outputs["long_run_variance"] * 2


def test_var_hierarchical_ensemble_conformal(run):
    rng = np.random.default_rng(4)
    n = 300
    Y = np.zeros((n, 2))
    for t in range(1, n):
        Y[t] = [0.5 * Y[t - 1, 0] + 0.2 * Y[t - 1, 1], 0.3 * Y[t - 1, 1]] + rng.normal(0, 1, 2)
    v = run("forecasting", "var", series={"a": Y[:, 0].tolist(), "b": Y[:, 1].tolist()}, horizon=5, max_lags=4)
    assert v.outputs["is_stable"] and v.outputs["lag_order"] >= 1
    assert abs(np.array(v.outputs["coefficients"])[0][0][0] - 0.5) < 0.15
    bottom = {"x": _seasonal(72, 5), "y": _seasonal(72, 6)}
    h = run("forecasting", "hierarchical", bottom=bottom, model="drift", horizon=4, holdout=4)
    assert h.validation.state.value == "passed" and "holdout_mae" in h.outputs
    en = run("forecasting", "ensemble", y=_seasonal(96), season_length=12, horizon=6, models=["seasonal_naive", "drift", "ets"])
    assert len(en.outputs["members"]) == 3
    cf = run("forecasting", "conformal_forecast", y=_seasonal(120), model="ets", season_length=12, horizon=6,
             n_calibration_origins=10)
    q = np.array(cf.outputs["conformal_halfwidth"])
    assert np.all(q > 0) and cf.outputs["n_calibration"] == 10


def test_invalid_input(run):
    r = run("forecasting", "arima", expect_success=False, y=[1, 2, float("nan"), 4, 5], horizon=2)
    assert r.status.value == "failed"


def test_rolling_origin_ranks_on_one_metric_and_says_when_mase_is_undefined(run):
    import numpy as np

    flat = [5.0] * 40  # constant: the in-sample naive error is 0 in every training window
    o = run("forecasting", "rolling_origin_evaluation", y=flat, horizon=4, season_length=4, n_origins=3).outputs
    assert o["ranking_metric"] == "MAE" and o["ranking_by_MASE"] is None
    assert o["ranking"] == sorted(o["metrics"], key=lambda k: o["metrics"][k]["MAE"])
    r = run("forecasting", "rolling_origin_evaluation", y=flat, horizon=4, season_length=4, n_origins=3)
    assert any("MASE is undefined" in w for w in r.warnings)
    rng = np.random.default_rng(0)
    y = (np.sin(np.arange(60) / 3) + 0.1 * rng.normal(size=60)).tolist()
    o = run("forecasting", "rolling_origin_evaluation", y=y, horizon=4, season_length=4, n_origins=4).outputs
    assert o["ranking_metric"] == "MASE" and o["ranking_by_MASE"] == o["ranking"]
    assert o["ranking"] == sorted(o["metrics"], key=lambda k: o["metrics"][k]["MASE"])
