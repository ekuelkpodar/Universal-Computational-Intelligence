"""Acceptance tests for the forecasting engine: rolling-origin backtests by horizon against seasonal-naive forecasts,
interval coverage and error by regime."""

import numpy as np
import pytest
from scipy import stats

M = 12


def _series(n, sigma, seed):
    """Deterministic period-12 seasonality plus iid N(0, sigma_t^2) noise."""
    t = np.arange(n)
    return 10 + 3 * np.sin(2 * np.pi * t / M) + np.asarray(sigma) * np.random.default_rng(seed).normal(size=n)


def _independent_backtest(y, init, step, n_origins, h, level):
    """Expanding-window backtest of the naive and seasonal-naive forecasts (FPP 5.5 interval formulas)."""
    z = stats.norm.ppf(0.5 + level / 2)
    hs = np.arange(1, h + 1)
    out = {"naive": {"err": [], "cov": [], "mase": []}, "seasonal_naive": {"err": [], "cov": [], "mase": []}}
    origins = [init + i * step for i in range(n_origins) if init + i * step + h <= len(y)]
    for o in origins:
        tr, te = y[:o], y[o:o + h]
        scale = np.mean(np.abs(tr[M:] - tr[:-M]))
        sn = tr[o - M + (hs - 1) % M]
        sn_sd = np.sqrt(np.mean((tr[M:] - tr[:-M]) ** 2)) * np.sqrt(np.floor((hs - 1) / M) + 1)
        nv = np.full(h, tr[-1])
        nv_sd = np.sqrt(np.mean(np.diff(tr) ** 2)) * np.sqrt(hs)
        for k, f, sd in (("naive", nv, nv_sd), ("seasonal_naive", sn, sn_sd)):
            out[k]["err"].append(te - f)
            out[k]["cov"].append(np.abs(te - f) <= z * sd)
            out[k]["mase"].append(np.mean(np.abs(te - f)) / scale)
    return origins, out


@pytest.mark.acceptance(engine="forecasting", kind="reference",
                        reference="independent numpy rolling-origin backtest of naive / seasonal-naive (FPP formulas): "
                                  "origins, MAE by horizon, interval coverage and MASE match; h > m widens SN intervals")
def test_rolling_origin_by_horizon_matches_independent_backtest(run):
    y = _series(300, 1.0, seed=3)
    h, init, step, n_or = 18, 60, 9, 20
    r = run("forecasting", "rolling_origin_evaluation", y=y.tolist(), models=["seasonal_naive"], horizon=h,
            season_length=M, initial_train=init, step=step, n_origins=n_or, conformal=False)
    o = r.outputs
    origins, ref = _independent_backtest(y, init, step, n_or, h, 0.95)
    assert o["origins"] == origins and o["leakage_free"]
    for k in ("naive", "seasonal_naive"):
        E = np.array(ref[k]["err"])
        met = o["metrics"][k]
        np.testing.assert_allclose(met["mae_by_horizon"], np.abs(E).mean(0), rtol=1e-12)
        assert met["coverage"] == pytest.approx(np.mean(ref[k]["cov"]), abs=1e-12)
        assert met["MASE"] == pytest.approx(np.mean(ref[k]["mase"]), rel=1e-12)
    # Seasonal naive is the right baseline for a seasonal series: lower mean MASE than naive.
    assert o["metrics"]["seasonal_naive"]["MASE"] < o["metrics"]["naive"]["MASE"]
    assert o["best_baseline"] == "seasonal_naive"


@pytest.mark.acceptance(engine="forecasting", kind="metamorphic",
                        reference="error and coverage by regime: SN error e = eps_t - eps_{t-12} has MAE = 2 sigma/sqrt(pi), "
                                  "so a 4x noise regime scales MAE ~4x; SN intervals are calibrated within a stationary "
                                  "regime and under-cover after a variance break; affine invariance of MASE/coverage")
def test_error_and_coverage_by_regime(run, record_property):
    n_lo = 360
    sigma = np.where(np.arange(600) < n_lo, 1.0, 4.0)
    y = _series(600, sigma, seed=0)
    common = {"models": ["seasonal_naive"], "horizon": 12, "season_length": M, "step": 12, "conformal": False}
    lo = run("forecasting", "rolling_origin_evaluation", y=y[:n_lo].tolist(), initial_train=48, n_origins=26, **common)
    hi = run("forecasting", "rolling_origin_evaluation", y=y.tolist(), initial_train=n_lo, n_origins=20, **common)
    m_lo, m_hi = lo.outputs["metrics"]["seasonal_naive"], hi.outputs["metrics"]["seasonal_naive"]
    record_property("regime_metrics", {"low_noise": {"MAE": m_lo["MAE"], "coverage": m_lo["coverage"]},
                                       "high_noise": {"MAE": m_hi["MAE"], "coverage": m_hi["coverage"]}})
    # Low-noise regime: 26 non-overlapping 12-step windows = 312 forecasts. MAE of e ~ N(0, 2) is 2/sqrt(pi) = 1.128;
    # the relative SE of a half-normal mean over ~300 draws is sqrt(pi/2 - 1)/sqrt(300) ~ 4.4%, so +-15% is > 3 SE.
    assert m_lo["MAE"] == pytest.approx(2 / np.sqrt(np.pi), rel=0.15)
    # Coverage: for h <= m the SN interval sd equals the true error sd sqrt(2) sigma, so coverage should be 0.95;
    # binomial SE with 312 draws is 0.012 (errors 12 apart are correlated at -0.5), +-0.05 is ~ 4 SE.
    assert m_lo["coverage"] == pytest.approx(0.95, abs=0.05)
    # High-noise regime: expected MAE ratio is just under 4 (the first season after the break mixes regimes);
    # band [3, 5] is > 4 SE of the ratio (~7%).
    assert 3.0 < m_hi["MAE"] / m_lo["MAE"] < 5.0
    # Intervals estimated mostly from low-noise history under-cover in the new regime.
    assert m_hi["coverage"] < m_lo["coverage"] - 0.15
    assert not {c["name"]: c["passed"] for c in hi.validation.checks}["coverage_seasonal_naive"]

    a, b = 7.5, -40.0
    sc = run("forecasting", "rolling_origin_evaluation", y=(a * y[:n_lo] + b).tolist(), initial_train=48, n_origins=26,
             **common).outputs["metrics"]["seasonal_naive"]
    assert sc["MASE"] == pytest.approx(m_lo["MASE"], rel=1e-9)
    assert sc["coverage"] == pytest.approx(m_lo["coverage"], abs=1e-12)
    np.testing.assert_allclose(sc["mae_by_horizon"], a * np.asarray(m_lo["mae_by_horizon"]), rtol=1e-9)


@pytest.mark.acceptance(engine="forecasting", kind="edge",
                        reference="constant series: zero error and undefined (None) MASE scale; too little data for the "
                                  "requested origins is rejected; seasonal naive needs more than one season")
def test_degenerate_series(run):
    r = run("forecasting", "rolling_origin_evaluation", y=[5.0] * 40, models=["seasonal_naive"], horizon=4,
            season_length=4, n_origins=3)
    met = r.outputs["metrics"]["seasonal_naive"]
    assert met["MAE"] == 0.0 and met["coverage"] == 1.0 and met["mean_interval_width"] == 0.0
    assert met["MASE"] is None or not np.isfinite(met["MASE"])  # in-sample seasonal differences are all zero
    short = run("forecasting", "rolling_origin_evaluation", expect_success=False, y=list(range(30)),
                models=["seasonal_naive"], horizon=12, season_length=12, n_origins=8)
    assert short.status.value == "failed" and any("not enough data" in e for e in short.errors)
    b = run("forecasting", "baselines", y=[1.0, 2.0, 3.0, 4.0], horizon=2, season_length=4)
    # One season only: seasonal naive is skipped from the baseline set rather than extrapolated.
    assert "seasonal_naive" not in b.outputs["baselines"]
