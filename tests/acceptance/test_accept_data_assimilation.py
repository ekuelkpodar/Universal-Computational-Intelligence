"""Acceptance tests for data_assimilation: innovation statistics and forecast errors of the Kalman filter compared with
an open-loop (no-assimilation) baseline under observation dropout, on a scalar AR(1) system with closed-form answers."""

import math

import numpy as np
import pytest

E = "data_assimilation"
A_, Q_, R_, T_ = 0.95, 0.1, 0.5, 2000
P_STAT = Q_ / (1 - A_**2)  # stationary variance of x_{k+1} = a x_k + w
# steady-state predicted variance from the scalar Riccati equation P^2 + P (R(1 - a^2) - Q) - Q R = 0
_BQ = R_ * (1 - A_**2) - Q_
P_INF = (-_BQ + math.sqrt(_BQ * _BQ + 4 * Q_ * R_)) / 2


@pytest.fixture(scope="module")
def ar1():
    rng = np.random.default_rng(0)
    x = np.zeros(T_)
    x[0] = rng.normal(0, math.sqrt(P_STAT))  # truth drawn from the prior N(0, P_stat)
    for k in range(1, T_):
        x[k] = A_ * x[k - 1] + rng.normal(0, math.sqrt(Q_))
    y = x + rng.normal(0, math.sqrt(R_), T_)
    return x, y, rng.random(T_)


def _kf(run, y, x, drop_mask):
    obs = [[None] if d else [float(v)] for v, d in zip(y, drop_mask, strict=True)]
    return run(E, "kalman_filter", state_vars=["x"], transition_matrix=[[A_]], observation_matrix=[[1.0]], Q=Q_, R=R_,
               x0=[0.0], P0=P_STAT, observations=obs, x_true=[[v] for v in x])


def _manual_kf(y, drop_mask):
    """Independent scalar Kalman filter (predict / update) for the same model."""
    m, P = 0.0, P_STAT
    out, innov, S_all = [], [], []
    for k in range(len(y)):
        if k > 0:
            m, P = A_ * m, A_ * A_ * P + Q_
        if not drop_mask[k]:
            S = P + R_
            K = P / S
            innov.append(y[k] - m)
            S_all.append(S)
            m, P = m + K * (y[k] - m), (1 - K) * P
        out.append((m, P))
    return np.array(out), np.array(innov), np.array(S_all)


@pytest.mark.acceptance(engine="data_assimilation", kind="reference",
                        reference="steady-state innovation variance P+R from the scalar Riccati equation; whiteness of "
                                  "innovations; independent scalar KF reproduces the filtered means under 50% dropout")
def test_innovation_statistics_with_dropout(run, ar1):
    x, y, u = ar1
    full = _kf(run, y, x, np.zeros(T_, bool)).outputs
    inn = np.array([v[0] for v in full["innovations"]], float)[100:]  # skip the transient
    # sample variance of ~1900 Gaussian innovations: relative SE sqrt(2/n) = 3.2%; allow 4 SE
    assert np.var(inn) == pytest.approx(P_INF + R_, rel=4 * math.sqrt(2 / inn.size))
    # whiteness: lag-1 autocorrelation of an i.i.d. sequence has SD 1/sqrt(n); allow 4 SD
    assert abs(np.corrcoef(inn[:-1], inn[1:])[0, 1]) < 4 / math.sqrt(inn.size)
    assert full["consistency"]["nis_consistent"] and full["consistency"]["nees_consistent"]

    drop = u < 0.5
    r = _kf(run, y, x, drop)
    o = r.outputs
    ref, ref_inn, ref_S = _manual_kf(y, drop)
    assert np.array(o["filtered_mean"])[:, 0] == pytest.approx(ref[:, 0], abs=1e-9)
    assert np.array(o["filtered_std"])[:, 0] == pytest.approx(np.sqrt(ref[:, 1]), abs=1e-9)
    eng_inn = np.array([v[0] for v, d in zip(o["innovations"], drop, strict=True) if not d], float)
    assert eng_inn == pytest.approx(ref_inn, abs=1e-9)
    # normalized innovations stay chi2(1) under dropout: mean NIS = 1 with SE sqrt(2/n) ~ 0.045 (n ~ 1000); 4 SE
    nis = np.asarray(o["nis"])
    assert nis == pytest.approx(ref_inn**2 / ref_S, rel=1e-9)
    assert nis.mean() == pytest.approx(1.0, abs=4 * math.sqrt(2 / nis.size))
    assert o["consistency"]["nis_consistent"]


@pytest.mark.acceptance(engine="data_assimilation", kind="metamorphic",
                        reference="open-loop baseline (all observations dropped) equals the closed-form prior "
                                  "propagation a^k x0, P_k; filter error grows monotonically with nested dropout and "
                                  "stays below the open-loop error, which approaches the stationary variance")
def test_forecast_errors_vs_open_loop_baseline(run, ar1):
    x, y, u = ar1
    k = np.arange(T_)
    open_loop = _kf(run, y, x, np.ones(T_, bool)).outputs
    # with no observations the filter is pure prior propagation: mean a^k * 0 = 0, var a^{2k} P0 + Q (1 - a^{2k})/(1 - a^2)
    assert np.array(open_loop["filtered_mean"])[:, 0] == pytest.approx(np.zeros(T_), abs=1e-12)
    P_k = A_ ** (2 * k) * P_STAT + Q_ * (1 - A_ ** (2 * k)) / (1 - A_**2)
    assert np.array(open_loop["filtered_std"])[:, 0] == pytest.approx(np.sqrt(P_k), rel=1e-9)
    ol_rmse = open_loop["filter_error"]["total_rmse"]
    # open-loop error = the state itself; its mean square estimates P_stat = 1.026. The AR(1) samples are correlated
    # (tau ~ (1+a)/(1-a) = 39 steps), so the effective n is ~51 and the relative SE of the mean square ~ sqrt(2/51) = 20%;
    # a 3 SE band:
    assert ol_rmse**2 == pytest.approx(P_STAT, rel=0.6)

    rmse, one_step = [], []
    for frac in (0.0, 0.5, 0.9, 0.99):
        drop = u < frac  # nested masks: every observation dropped at 50% is also dropped at 90% and 99%
        o = _kf(run, y, x, drop).outputs
        rmse.append(o["filter_error"]["total_rmse"])
        inn = np.array([v[0] for v, d in zip(o["innovations"], drop, strict=True) if not d], float)
        one_step.append(float(np.sqrt(np.mean(inn**2))))
    # monotone degradation with dropout (each step removes information); all better than open loop
    assert all(a < b for a, b in zip(rmse, rmse[1:], strict=False)), rmse
    assert rmse[-1] < ol_rmse and rmse[0] < 0.5 * ol_rmse
    # one-step forecast (innovation) error of the assimilating filter is below the open-loop forecast error
    # sqrt(E[(y - 0)^2]) = sqrt(P_stat + R) = 1.23 when observations are frequent
    assert one_step[0] < math.sqrt(P_STAT + R_)
    # steady-state one-step forecast RMSE sqrt(P_inf + R); sample RMS of ~2000 innovations has ~2% SE, so 10% is loose
    assert one_step[0] == pytest.approx(math.sqrt(P_INF + R_), rel=0.1)


@pytest.mark.acceptance(engine="data_assimilation", kind="edge",
                        reference="all observations missing gives the open-loop forecast with no NIS and no consistency "
                                  "verdict; infinite observations, non-positive R and wrong observation shape rejected")
def test_degenerate_observations(run):
    base = dict(state_vars=["x"], transition_matrix=[[A_]], observation_matrix=[[1.0]], Q=Q_, R=R_, x0=[1.0], P0=0.2)
    r = run(E, "kalman_filter", observations=[[None]] * 20, **base)
    assert r.outputs["nis"] == [] and "nis_consistent" not in r.outputs["consistency"]
    assert r.outputs["log_likelihood"] == 0.0
    assert np.array(r.outputs["filtered_mean"])[:, 0] == pytest.approx(A_ ** np.arange(20), rel=1e-12)
    bad = run(E, "kalman_filter", expect_success=False, observations=[[float("inf")]] * 5, **base)
    assert bad.status.value == "failed" and "infinite" in bad.errors[0]
    r0 = run(E, "kalman_filter", expect_success=False, observations=[[1.0]] * 5, **{**base, "R": 0.0})
    assert r0.status.value == "failed" and "positive definite" in r0.errors[0]
    shp = run(E, "kalman_filter", expect_success=False, observations=[[1.0, 2.0]] * 5, **base)
    assert shp.status.value == "failed" and "observations must be" in shp.errors[0]


@pytest.mark.parametrize("alg,extra", [("kalman_filter", {}), ("extended_kalman_filter", {}),
                                       ("unscented_kalman_filter", {}), ("ensemble_kalman_filter", {"n_ensemble": 200}),
                                       ("particle_filter", {"n_particles": 500}), ("variational_4dvar", {})])
@pytest.mark.acceptance(engine="data_assimilation", kind="edge",
                        reference="with every observation missing a filter or smoother returns the prior propagated "
                                  "through the model; the result must say so (warning and a failed has_observations "
                                  "check) instead of reading as a data-informed estimate; a long unobserved run is "
                                  "flagged; complete data gives no coverage warning")
def test_missing_observation_coverage_is_reported(run, alg, extra):
    base = dict(state_vars=["x"], transition_matrix=[[A_]], observation_matrix=[[1.0]], Q=Q_, R=R_, x0=[1.0], P0=0.2,
                **extra)
    none = run(E, alg, seed=0, observations=[[None]] * 20, **base)
    cov = none.outputs["observation_coverage"]
    assert cov["n_observed_values"] == 0 and cov["n_times_without_observation"] == 20
    assert {c["name"]: c["passed"] for c in none.validation.checks}["has_observations"] is False
    assert any("No observations at all" in w for w in none.warnings)
    gap = run(E, alg, seed=0, observations=[[None]] * 5 + [[1.0]] + [[None]] * 14, **base)
    assert gap.outputs["observation_coverage"]["longest_unobserved_run"] == 14
    assert any("longest run without any observation is 14" in w for w in gap.warnings)
    assert not any("No observations at all" in w for w in gap.warnings)
    full = run(E, alg, seed=0, observations=[[1.0]] * 20, **base)
    assert full.outputs["observation_coverage"]["fraction_observed"] == 1.0
    assert not any("observation" in w.lower() and ("no " in w.lower() or "longest" in w) for w in full.warnings)


@pytest.mark.acceptance(engine="data_assimilation", kind="edge",
                        reference="3D-Var with every observation missing returns the background unchanged and says so")
def test_3dvar_without_observations_returns_the_background(run):
    r = run(E, "variational_3dvar", state_vars=["a", "b"], background=[1.0, 2.0], B=1.0, observations=[None, None],
            R=[0.25, 0.25], observation_matrix=[[1, 0], [0, 1]])
    assert r.outputs["analysis"] == pytest.approx([1.0, 2.0])
    assert any("the background" in w for w in r.warnings)
    assert {c["name"]: c["passed"] for c in r.validation.checks}["has_observations"] is False


def _cv_problem(T=120, seed=3, deterministic=False):
    rng = np.random.default_rng(seed)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    x = np.array([0.0, 0.3])
    xs, ys = [], []
    for k in range(T):
        if k and not deterministic:
            x = F @ x + rng.normal(0, [0.05, 0.05])
        elif k:
            x = F @ x
        xs.append(x.copy())
        ys.append([x[0] + rng.normal(0, 0.5)])
    return F, np.array(xs), np.array(ys)


_CV_MODELS = {"kalman_filter": {"transition_matrix": [[1, 1], [0, 1]], "observation_matrix": [[1, 0]]},
              **{a: {"transition": {"p": "p+v", "v": "v"}, "observation": {"y": "p"}}
                 for a in ("extended_kalman_filter", "unscented_kalman_filter", "ensemble_kalman_filter",
                           "particle_filter")}}


@pytest.mark.acceptance(engine="data_assimilation", kind="reference",
                        reference="open loop = F^k x0 and filter forecast = H F x^a_{k-1}, computed in numpy; for the "
                                  "linear KF the forecast residuals are its innovations, so their RMS must equal the "
                                  "reported filter_forecast_observation_rmse; with 40% dropout every filter beats the "
                                  "open loop on a drifting constant-velocity target")
@pytest.mark.parametrize("alg", list(_CV_MODELS))
def test_open_loop_baseline_under_dropout(run, alg):
    F, xs, ys = _cv_problem()
    obs = [[None] if k % 5 in (1, 3) else list(y) for k, y in enumerate(ys)]  # 40% of steps missing
    r = run(E, alg, state_vars=["p", "v"], Q=[0.0025, 0.0025], R=0.25, x0=[0, 0], P0=[1, 1], observations=obs,
            x_true=xs.tolist(), **_CV_MODELS[alg])
    o = r.outputs
    ol = o["open_loop"]
    ref_ol = np.array([np.linalg.matrix_power(F, k) @ np.zeros(2) for k in range(len(ys))])
    np.testing.assert_allclose(ol["open_loop_mean"], ref_ol, atol=1e-12)
    Y = np.array([[np.nan if v[0] is None else v[0]] for v in obs])
    est = np.asarray(o["filtered_mean"])
    fc = np.array([(F @ est[k - 1])[0] for k in range(1, len(ys))])
    m = np.isfinite(Y[1:, 0])
    assert ol["n_compared_values"] == int(m.sum())
    assert ol["filter_forecast_observation_rmse"] == pytest.approx(np.sqrt(np.mean((fc[m] - Y[1:, 0][m]) ** 2)),
                                                                   rel=1e-10)
    assert ol["open_loop_observation_rmse"] == pytest.approx(np.sqrt(np.mean(Y[1:, 0][m] ** 2)), rel=1e-10)
    if alg == "kalman_filter":
        innov = np.asarray(o["innovations"], float)[1:, 0]
        assert ol["filter_forecast_observation_rmse"] == pytest.approx(np.sqrt(np.nanmean(innov ** 2)), rel=1e-10)
    assert ol["state_skill_vs_open_loop"] > 0.9 and ol["observation_skill_vs_open_loop"] > 0.9
    assert {c["name"]: c["passed"] for c in r.validation.checks}["forecast_beats_open_loop"] is True


@pytest.mark.acceptance(engine="data_assimilation", kind="failure",
                        reference="deterministic truth started at a known x0, so the open loop is exact; a filter told "
                                  "R = 1e-6 when the noise SD is 0.5 chases the noise, and its forecasts fit the data "
                                  "worse than the open loop: the check fails and a warning names the cause")
def test_open_loop_flags_an_assimilation_that_degrades_the_state(run):
    F, xs, ys = _cv_problem(deterministic=True)
    r = run(E, "kalman_filter", state_vars=["p", "v"], transition_matrix=F.tolist(), observation_matrix=[[1, 0]],
            Q=[1e-8, 1e-8], R=1e-6, x0=[0, 0.3], P0=[1e-6, 1e-6], observations=ys.tolist(), x_true=xs.tolist())
    ol = r.outputs["open_loop"]
    assert ol["filter_forecast_observation_rmse"] > ol["open_loop_observation_rmse"]
    assert ol["observation_skill_vs_open_loop"] < 0
    # the open loop is exact here, so a state skill relative to it is undefined, not a number
    assert ol["open_loop_error"]["total_rmse"] < 1e-12 and ol["state_skill_vs_open_loop"] is None
    assert {c["name"]: c["passed"] for c in r.validation.checks}["forecast_beats_open_loop"] is False
    assert any("worse than the model run with no assimilation" in w for w in r.warnings)
