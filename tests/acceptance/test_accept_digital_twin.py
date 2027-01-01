"""Acceptance tests for the digital_twin engine (no network: only synthetic telemetry, no live connectors).

Brief: replay recorded synthetic telemetry with delayed and missing readings; require a stale-state warning and
validated recalibration.
"""

import numpy as np
import pytest
from scipy.linalg import expm

E = "digital_twin"
K, C, QV, RSTD = 4.0, 0.4, 0.05, 0.05
LIN_TWIN = {
    "name": "linear-oscillator", "version": "1.0.0",
    "state_variables": ["x", "v"], "parameters": {"k": K, "c": C},
    "equations": {"x": "v", "v": "-k*x - c*v"}, "initial_state": {"x": 1.0, "v": 0.0},
    "sensors": [{"name": "pos", "expression": "x", "noise_std": RSTD, "unit": "m"}],
    "process_noise_std": {"v": QV},
}


def _stream(run, twin=LIN_TWIN, seed=3, **kw):
    return run(E, "generate_sensor_stream", seed=seed, twin=twin, t_final=kw.pop("t_final", 20), sample_dt=0.05,
               **kw).outputs


def _with_missing(z, t, seed=1, frac=0.25, gap=(10.0, 13.0)):
    rng = np.random.default_rng(seed)
    out = [None if (rng.random() < frac or gap[0] <= ti < gap[1]) else float(v) for v, ti in zip(z, t, strict=True)]
    out[0] = float(z[0])
    return out


def _kalman_reference(t, z, x0, P0):
    """Exact discrete-time KF for the linear oscillator: Phi = expm(A dt), Qd by Van Loan; None = no update."""
    A = np.array([[0.0, 1.0], [-K, -C]])
    Qc = np.diag([0.0, QV**2])
    H = np.array([[1.0, 0.0]])
    x, P = np.array(x0, float), np.array(P0, float)
    X, S = [], []
    tp = t[0]
    for tk, zk in zip(t, z, strict=True):
        dt = tk - tp
        if dt > 0:
            M = expm(np.block([[-A, Qc], [np.zeros((2, 2)), A.T]]) * dt)
            Phi = M[2:, 2:].T
            Qd = Phi @ M[:2, 2:]
            x, P = Phi @ x, Phi @ P @ Phi.T + Qd
        if zk is not None:
            Sk = H @ P @ H.T + RSTD**2
            Kg = P @ H.T / Sk
            x = x + (Kg * (zk - H @ x)).ravel()
            P = (np.eye(2) - Kg @ H) @ P @ (np.eye(2) - Kg @ H).T + Kg @ Kg.T * RSTD**2
        X.append(x.copy())
        S.append(np.sqrt(np.diag(P)))
        tp = tk
    return np.array(X), np.array(S)


@pytest.mark.acceptance(engine="digital_twin", kind="reference",
                        reference="replay of a linear twin with 25% random missing readings and a 3 s outage equals an "
                                  "exact discrete Kalman filter (matrix exponential + Van Loan process noise) that skips "
                                  "updates for missing readings; posterior std grows across the outage")
def test_replay_with_missing_readings_matches_exact_kalman(run):
    s = _stream(run)
    t = np.array(s["t"])
    zm = _with_missing(s["measurements"]["pos"], t)
    out = run(E, "replay", twin=LIN_TWIN, t=t.tolist(), measurements={"pos": zm}, P0_std=1.0, max_step=0.01).outputs
    X_ref, S_ref = _kalman_reference(t, zm, [1.0, 0.0], np.eye(2))
    # RK4 (h=0.01) on the mean and Riccati ODEs vs exact discretisation: local error O(h^5 |A|^5) ~ 1e-8 per step.
    np.testing.assert_allclose(out["estimates"]["x"], X_ref[:, 0], atol=2e-6)
    np.testing.assert_allclose(out["estimates"]["v"], X_ref[:, 1], atol=2e-6)
    np.testing.assert_allclose(out["std"]["x"], S_ref[:, 0], rtol=1e-5)
    missing = np.array([v is None for v in zm])
    assert np.all(np.isnan(np.array(out["nis"], float)[missing]))  # no innovation test without a reading
    i0, i1 = np.searchsorted(t, 10.0) - 1, np.searchsorted(t, 13.0) - 1
    assert out["std"]["x"][i1] > out["std"]["x"][i0]  # uncertainty grows while no reading arrives
    assert {c["name"]: c["passed"] for c in run(E, "replay", twin=LIN_TWIN, t=t.tolist(),
                                                     measurements={"pos": zm}).validation.checks}["filter_consistent_nis"]


@pytest.mark.acceptance(engine="digital_twin", kind="metamorphic",
                        reference="a missing reading (null) at a sample time is equivalent to that row being absent "
                                  "from the recorded log: estimates at every other time are unchanged")
def test_missing_reading_equals_dropped_row(run):
    s = _stream(run, t_final=8)
    t = list(s["t"])
    z = [float(v) for v in s["measurements"]["pos"]]
    drop = {17, 18, 19, 60, 61, 100}
    with_null = [None if i in drop else v for i, v in enumerate(z)]
    a = run(E, "replay", twin=LIN_TWIN, t=t, measurements={"pos": with_null}).outputs
    keep = [i for i in range(len(t)) if i not in drop]
    b = run(E, "replay", twin=LIN_TWIN, t=[t[i] for i in keep], measurements={"pos": [z[i] for i in keep]}).outputs
    for st in ("x", "v"):
        np.testing.assert_allclose(np.array(a["estimates"][st])[keep], b["estimates"][st], atol=1e-9)
        np.testing.assert_allclose(np.array(a["std"][st])[keep], b["std"][st], atol=1e-9)


@pytest.mark.acceptance(engine="digital_twin", kind="edge",
                        reference="telemetry stops (null readings) after t=6 s and the twin is queried at t=11 s, 5 s after "
                                  "the last actual reading: a stale-state warning is required")
def test_stale_state_warning_after_outage(run):
    s = _stream(run, t_final=10)
    t = np.array(s["t"])
    zm = [None if ti > 6.0 else float(v) for v, ti in zip(s["measurements"]["pos"], t, strict=True)]
    res = run(E, "replay", twin=LIN_TWIN, t=t.tolist(), measurements={"pos": zm}, query_times=[11.0])
    belief = res.outputs["beliefs"][0]
    assert belief["as_of_sample_time"] == pytest.approx(10.0)  # last sample; the belief is propagated 1 s from there
    assert any("stale" in w.lower() for w in res.warnings) or belief.get("stale") is True


@pytest.mark.acceptance(engine="digital_twin", kind="edge",
                        reference="a delayed reading recorded out of timestamp order: assimilate rejects a decreasing "
                                  "time axis; replay of the same log must reject it, warn, or reorder it")
def test_delayed_out_of_order_reading(run):
    s = _stream(run, t_final=4)
    t = list(s["t"])
    z = [float(v) for v in s["measurements"]["pos"]]
    t[30], t[31], z[30], z[31] = t[31], t[30], z[31], z[30]  # reading for t[30] arrives after t[31]
    a = run(E, "assimilate", expect_success=False, twin=LIN_TWIN, t=t, measurements={"pos": z})
    assert a.status.value == "failed" and any("non-decreasing" in e for e in a.errors)
    r = run(E, "replay", expect_success=False, twin=LIN_TWIN, t=t, measurements={"pos": z})
    ordered = run(E, "replay", twin=LIN_TWIN, t=sorted(t), measurements={"pos": [z[i] for i in np.argsort(t)]}).outputs
    rejected = r.status.value == "failed"
    warned = r.status.value == "succeeded" and any("order" in w.lower() for w in r.warnings)
    reordered = r.status.value == "succeeded" and r.outputs["replay_hash"] == ordered["replay_hash"]
    assert rejected or warned or reordered


@pytest.mark.acceptance(engine="digital_twin", kind="edge",
                        reference="assimilate refuses a log whose timestamps go backwards, naming the violated rule")
def test_assimilate_refuses_out_of_order_readings(run):
    s = _stream(run, t_final=4)
    t = list(s["t"])
    z = [float(v) for v in s["measurements"]["pos"]]
    t[30], t[31], z[30], z[31] = t[31], t[30], z[31], z[30]
    a = run(E, "assimilate", expect_success=False, twin=LIN_TWIN, t=t, measurements={"pos": z})
    assert a.status.value == "failed" and any("non-decreasing" in e for e in a.errors)
    ok = run(E, "assimilate", twin=LIN_TWIN, t=sorted(t), measurements={"pos": [z[i] for i in np.argsort(t)]})
    assert ok.status.value == "succeeded"


C_LOW = 0.05  # light damping keeps the oscillation well above sensor noise over 30 s (amplitude e^-0.75 at t=30)
DRIFT_TWIN = {**LIN_TWIN, "parameters": {"k": K, "c": C_LOW}, "process_noise_std": {}}


@pytest.mark.acceptance(engine="digital_twin", kind="reference",
                        reference="synthetic plant with true k=6, c=0.05 (stale twin k=4), 30% missing readings: "
                                  "bounded calibration recovers k within 3 SE and 0.05 of the truth, and the "
                                  "recalibrated twin validates on a held-out window (NIS consistent, alerts near the "
                                  "alpha false-alarm rate) where the stale twin raises many alerts")
def test_validated_recalibration_with_missing_readings(run):
    plant = {**DRIFT_TWIN, "parameters": {"k": 6.0, "c": C_LOW}}
    s = _stream(run, twin=plant, t_final=30, process_noise=False, seed=8)
    t = np.array(s["t"])
    zm = _with_missing(s["measurements"]["pos"], t, seed=2, frac=0.3, gap=(5.0, 6.0))
    fit = t <= 20.0
    cal = run(E, "calibrate", twin=DRIFT_TWIN, t=t[fit].tolist(), measurements={"pos": list(np.array(zm, object)[fit])},
              fit_parameters=["k", "c"], bounds={"k": [0.5, 20.0], "c": [0.0, 5.0]})
    est, se = cal.outputs["estimates"], cal.outputs["std_errors"]
    assert abs(est["k"] - 6.0) < 3 * se["k"] and abs(est["k"] - 6.0) < 0.05
    assert abs(est["c"] - C_LOW) < 3 * se["c"] + 1e-3
    checks = {c["name"]: c["passed"] for c in cal.validation.checks}
    assert checks == {"converged": True, "identifiable": True, "noise_consistent_fit": True}
    assert cal.outputs["n_observations"] == sum(v is not None for v in np.array(zm, object)[fit])

    # Held-out validation window (t > 20), never used for fitting. EKF starts from the plant's true state there.
    hold = t > 20.0
    i0 = int(np.flatnonzero(hold)[0])
    x0 = {"x": float(s["true_states"]["x"][i0]), "v": float(s["true_states"]["v"][i0])}
    kw = dict(t=t[hold].tolist(), measurements={"pos": list(np.array(zm, object)[hold])}, x0=x0, P0_std=0.01, alpha=0.01)
    recal = run(E, "assimilate", twin={**DRIFT_TWIN, "parameters": {"k": est["k"], "c": est["c"]}}, **kw)
    stale = run(E, "assimilate", twin=DRIFT_TWIN, **kw)
    n_valid = int(np.isfinite(np.array(recal.outputs["nis"], float)).sum())
    # Under a correct model alerts ~ Binomial(n_valid, 0.01): mean ~1.4, so <= 6 is beyond the 99.9th percentile.
    assert recal.outputs["n_alerts"] <= 6
    assert {c["name"]: c["passed"] for c in recal.validation.checks}["filter_consistent_nis"] is True
    assert stale.outputs["n_alerts"] > 5 * max(recal.outputs["n_alerts"], 1) and n_valid > 100


@pytest.mark.acceptance(engine="digital_twin", kind="edge",
                        reference="recalibration that also fits the unknown post-fault initial state (unbounded, as "
                                  "documented: bounds apply to parameters only) must run")
def test_recalibration_fitting_initial_state(run):
    plant = {**DRIFT_TWIN, "parameters": {"k": 6.0, "c": C_LOW}}
    s = _stream(run, twin=plant, t_final=10, process_noise=False, seed=8)
    cal = run(E, "calibrate", twin=DRIFT_TWIN, t=s["t"], measurements=s["measurements"], fit_parameters=["k"],
              bounds={"k": [0.5, 20.0]}, fit_initial_state=["x", "v"])
    assert abs(cal.outputs["estimates"]["k"] - 6.0) < 0.05


@pytest.mark.acceptance(engine="digital_twin", kind="reference",
                        reference="a belief queried between or after samples is the posterior at the last sample "
                                  "propagated to the query time; it must equal the exact Kalman filter run with the "
                                  "query time appended as a sample without a reading (matrix exponential + Van Loan)")
def test_beliefs_are_propagated_to_the_query_time(run):
    s = _stream(run, t_final=10)
    t = np.array(s["t"])
    zm = [None if ti > 6.0 else float(v) for v, ti in zip(s["measurements"]["pos"], t, strict=True)]
    queries = [3.025, 7.5, 11.0, 14.0]  # between samples, inside the outage, and after the log ends
    res = run(E, "replay", twin=LIN_TWIN, t=t.tolist(), measurements={"pos": zm}, query_times=queries)
    x0 = [LIN_TWIN["initial_state"]["x"], LIN_TWIN["initial_state"]["v"]]
    stds = []
    for q, b in zip(queries, res.outputs["beliefs"], strict=True):
        k = int(np.searchsorted(t, q, side="right") - 1)
        X_ref, S_ref = _kalman_reference(np.append(t[:k + 1], q), zm[:k + 1] + [None], x0, np.eye(2))
        assert b["propagated_s"] == pytest.approx(q - t[k])
        assert [b["state"]["x"], b["state"]["v"]] == pytest.approx(X_ref[-1].tolist(), abs=2e-6)
        assert [b["std"]["x"], b["std"]["v"]] == pytest.approx(S_ref[-1].tolist(), rel=1e-5)
        stds.append(b["std"]["x"])
    assert stds[2] < stds[3]  # uncertainty keeps growing the longer the query is past the last reading
    assert res.outputs["beliefs"][2]["stale"] and res.outputs["beliefs"][3]["stale"]
