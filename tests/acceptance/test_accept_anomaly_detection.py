"""Acceptance tests for anomaly_detection: event-level detection, delay and false alarms of the online detectors under
benign regime shifts, and the documented behaviour with missing data.

With labels the engine reports point-level and event-level metrics; the streaming test also derives event quantities
(first alarm per event, delay, alarms outside the event) from the returned alarm indices.
"""

import math

import numpy as np
import pytest

E = "anomaly_detection"


def _cusum_reference(x, warmup, k, h):
    """Independent two-sided CUSUM (Page 1954) with restart after each alarm, reference from the warm-up segment."""
    mu0, sd0 = x[:warmup].mean(), x[:warmup].std(ddof=1)
    sp = sn = 0.0
    alarms = []
    for t in range(warmup, len(x)):
        z = (x[t] - mu0) / sd0
        sp, sn = max(0.0, sp + z - k), max(0.0, sn - z - k)
        if max(sp, sn) > h:
            alarms.append(t)
            sp = sn = 0.0
    return alarms


@pytest.mark.acceptance(engine="anomaly_detection", kind="reference",
                        reference="independent CUSUM re-implementation (alarms identical); in-control alarm count vs "
                                  "Siegmund's ARL0 approximation for k=0.5, h=5")
def test_cusum_events_delay_and_false_alarm_rate(run):
    rng = np.random.default_rng(7)
    # one event: mean shift of 1 SD at t = 600
    x = np.concatenate([rng.normal(0, 1, 600), rng.normal(1.0, 1, 400)])
    o = run(E, "streaming_detector", series=x.tolist(), method="cusum", warmup=200, true_change_point=600).outputs
    assert o["alarms"] == _cusum_reference(x, 200, 0.5, 5.0)
    first_after = min(a for a in o["alarms"] if a >= 600)
    assert o["detection_delay"] == first_after - 600
    # Siegmund: one-sided ARL for a shift of 1 SD with k = 0.5, h = 5 is about (e^{-2Db} + 2Db - 1)/(2D^2) with
    # D = 0.5, b = h + 1.166, i.e. ~10.4 steps; allow up to 40 for the randomness of a single run
    assert 0 <= o["detection_delay"] <= 40
    assert o["false_alarms_before_change"] == sum(a < 600 for a in o["alarms"])

    # In-control false alarms. Siegmund with D = -k = -0.5, b = h + 1.166: one-sided ARL0 = (e^{2*0.5*b} - 2*0.5*b - 1)
    # / (2*0.25) = 938; two-sided ARL0 = 1/(2/938) = 469. Restarting after every alarm makes alarms a renewal process,
    # so 45,000 monitored steps give ~96 alarms. Run lengths are roughly geometric (SD ~ mean), so the count has
    # SD ~ sqrt(96) ~ 10; the 5000-point warm-up keeps the reference error (~0.014 SD) small. +-4 SD band:
    y = np.random.default_rng(11).normal(0, 1, 50_000)
    n_alarms = len(run(E, "streaming_detector", series=y.tolist(), method="cusum", warmup=5000).outputs["alarms"])
    expected = 45_000 / 469
    assert abs(n_alarms - expected) < 4 * math.sqrt(expected), n_alarms


@pytest.mark.acceptance(engine="anomaly_detection", kind="metamorphic",
                        reference="alarms are invariant under affine rescaling x -> a x + b (a > 0); a benign slow drift "
                                  "is absorbed by EWMA but not by fixed-reference CUSUM; a step shift gives a bounded "
                                  "alarm burst for the trailing-window robust z")
def test_benign_regime_shifts(run):
    rng = np.random.default_rng(3)
    ramp = rng.normal(0, 1, 1500) + np.concatenate([np.zeros(500), np.linspace(0, 3, 1000)])
    base = {m: run(E, "streaming_detector", series=ramp.tolist(), method=m, warmup=200).outputs["alarms"] for m in ("ewma", "cusum")}
    for m in ("ewma", "cusum"):
        scaled = run(E, "streaming_detector", series=(25.0 * ramp - 7.0).tolist(), method=m, warmup=200).outputs["alarms"]
        assert scaled == base[m]
    # EWMA (alpha = 0.05) tracks a drift of 0.003 SD/step with a lag of ~0.06 SD, so |z| > 4 stays rare: under
    # N(0,1) P(|z| > 4) = 6.3e-5 per step, ~0.1 expected alarms in 1300 steps; allow 2
    assert len(base["ewma"]) <= 2
    # CUSUM keeps the warm-up reference, so a benign 3-SD drift is reported as a sustained shift (many alarms)
    assert sum(a >= 1000 for a in base["cusum"]) > 20

    # step shift of 5 SD at t = 500: rolling robust z (window 50) re-centres once the trailing median crosses over,
    # i.e. within window/2 = 25 points, so alarms after the shift are confined to [500, 550)
    x = np.concatenate([rng.normal(0, 1, 500), rng.normal(5, 1, 500)])
    idx = np.asarray(run(E, "time_series_anomalies", series=x.tolist(), window=50).outputs["anomaly_indices"])
    after = idx[idx >= 500]
    assert after.size >= 5 and after.min() == 500 and after.max() < 550
    # false alarms before the shift: P(|robust z| > 3.5) ~ 5e-4 per point for Gaussian data, ~0.2 in 450 points
    assert (idx < 500).sum() <= 2


@pytest.mark.acceptance(engine="anomaly_detection", kind="edge",
                        reference="missing values (NaN) are rejected with a clear error rather than silently imputed; "
                                  "series shorter than the warm-up are rejected")
def test_missing_data_and_short_series_are_rejected(run):
    x = np.random.default_rng(0).normal(size=200)
    x[[50, 120]] = np.nan
    for alg, kw in [("streaming_detector", {}), ("time_series_anomalies", {}), ("statistical_outliers", {})]:
        key = "data" if alg == "statistical_outliers" else "series"
        r = run(E, alg, expect_success=False, **{key: x.tolist()}, **kw)
        assert r.status.value == "failed" and "NaN" in r.errors[0], (alg, r.errors)
    short = run(E, "streaming_detector", expect_success=False, series=[0.0] * 40, warmup=50)
    assert short.status.value == "failed" and "warmup" in short.errors[0]


@pytest.mark.acceptance(engine="anomaly_detection", kind="edge",
                        reference="missing='skip': missing values are never scored or alarmed and are listed; on the "
                                  "observed values the result equals running the detector on those values alone "
                                  "(statistical outliers) and the planted spikes are still found (rolling robust z, "
                                  "NaN-aware trailing windows); the default refuses NaN with a message naming the "
                                  "option; STL methods refuse gaps")
def test_missing_values_are_skipped_not_scored(run):
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    x[[50, 180]] = [9.0, -8.0]
    gappy = x.tolist()
    holes = [5, 6, 7, 100, 101, 250]
    for i in holes:
        gappy[i] = None
    gappy[120] = float("nan")
    holes = sorted(holes + [120])
    keep = np.array([i not in holes for i in range(300)])

    refused = run(E, "statistical_outliers", expect_success=False, data=gappy)
    assert refused.status.value == "failed" and "missing='skip'" in refused.errors[0]

    r = run(E, "statistical_outliers", data=gappy, missing="skip", method="modified_zscore")
    o = r.outputs
    dense = run(E, "statistical_outliers", data=x[keep].tolist(), method="modified_zscore").outputs
    obs = np.flatnonzero(keep)
    assert list(o["missing_indices"]) == holes and o["n_missing"] == len(holes)
    assert list(o["anomaly_indices"]) == list(obs[np.asarray(dense["anomaly_indices"], int)])
    assert {50, 180} <= set(o["anomaly_indices"]) and not set(holes) & set(o["anomaly_indices"])
    np.testing.assert_allclose(np.asarray(o["scores"], float)[keep], dense["scores"], rtol=0, atol=0)
    assert all(np.isnan(np.asarray(o["scores"], float)[~keep]))
    assert all(a["index"] in o["anomaly_indices"] for a in o["alerts"])
    labels = np.zeros(300, int)
    labels[[50, 180]] = 1
    with_labels = run(E, "statistical_outliers", data=gappy, missing="skip", labels=labels.tolist()).outputs
    assert with_labels["metrics"]["recall"] == 1.0

    ts = run(E, "time_series_anomalies", series=gappy, missing="skip", window=30).outputs
    assert {50, 180} <= set(ts["anomaly_indices"]) and not set(holes) & set(ts["anomaly_indices"])
    assert list(ts["missing_indices"]) == holes
    full = run(E, "time_series_anomalies", series=x.tolist(), window=30).outputs
    no_gap = run(E, "time_series_anomalies", series=x.tolist(), window=30, missing="skip").outputs
    assert no_gap["anomaly_indices"] == full["anomaly_indices"] and "missing_indices" not in no_gap  # unchanged

    stl = run(E, "time_series_anomalies", expect_success=False, series=gappy, missing="skip",
              method="stl_residual", period=12)
    assert stl.status.value == "failed" and "gap-free" in stl.errors[0]


@pytest.mark.acceptance(engine="anomaly_detection", kind="reference",
                        reference="event-level metrics on hand-counted cases (events = maximal positive-label runs; "
                                  "detected when an alarm falls inside; delay from the event start; alarm runs "
                                  "overlapping no event are false); then the engine's event metrics for rolling "
                                  "robust z on three planted level-shift episodes equal an independent count from "
                                  "its alarm indices")
def test_event_level_metrics(run):
    from ucip.engines.anomaly_detection import event_metrics

    y = np.array([0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    pred = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1])
    m = event_metrics(pred, y)
    # events (1,3) hit at 3 (delay 2), (6,7) missed, (11,11) hit at 11 (delay 0); alarm runs (0,0) (3,4) (9,11) (13,13):
    # (3,4) and (9,11) overlap events, (0,0) and (13,13) are false
    assert (m["n_events"], m["events_detected"], m["n_alarm_runs"], m["false_alarm_runs"]) == (3, 2, 4, 2)
    assert m["event_recall"] == pytest.approx(2 / 3) and m["event_precision"] == pytest.approx(0.5)
    assert [e["delay"] for e in m["events"]] == [2, None, 0] and m["mean_delay"] == 1.0 and m["max_delay"] == 2
    none = event_metrics(np.zeros(5, int), np.zeros(5, int))
    assert none["event_recall"] is None and none["event_precision"] is None and none["n_events"] == 0

    rng = np.random.default_rng(9)
    x = rng.normal(size=1200)
    labels = np.zeros(1200, int)
    for a in (300, 600, 900):
        x[a:a + 15] += 6.0
        labels[a:a + 15] = 1
    o = run(E, "time_series_anomalies", series=x.tolist(), window=50, labels=labels.tolist()).outputs
    ev = o["metrics"]["event_level"]
    alarms = set(np.asarray(o["anomaly_indices"], int).tolist())
    ref_delays = [next((i - a for i in range(a, a + 15) if i in alarms), None) for a in (300, 600, 900)]
    assert [e["delay"] for e in ev["events"]] == ref_delays
    assert ev["events_detected"] == 3 and ev["max_delay"] == 0  # a 6 SD shift is flagged on its first sample
    pred = np.zeros(1200, int)
    pred[list(alarms)] = 1
    d = np.diff(np.concatenate([[0], pred, [0]]))
    runs = list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1, strict=True))
    false = sum(not any(r0 <= a + 14 and a <= r1 for a in (300, 600, 900)) for r0, r1 in runs)
    assert ev["n_alarm_runs"] == len(runs) and ev["false_alarm_runs"] == false


@pytest.mark.acceptance(engine="anomaly_detection", kind="reference",
                        reference="counted by hand: event (1,2) with a single alarm at index 4 is missed and the alarm "
                                  "is false at tolerance 0 and 1, and detected with delay 3 and no false alarm at "
                                  "tolerance 2; the tolerance never moves an event's start, so an alarm before the "
                                  "event stays false; engines pass event_tolerance through")
def test_event_detection_tolerance_window(run):
    from ucip.engines.anomaly_detection import event_metrics

    y = np.array([0, 1, 1, 0, 0, 0, 0, 0])
    pred = np.array([0, 0, 0, 0, 1, 0, 0, 0])
    for tol, detected, false in ((0, 0, 1), (1, 0, 1), (2, 1, 0), (5, 1, 0)):
        m = event_metrics(pred, y, tol)
        assert (m["events_detected"], m["false_alarm_runs"], m["tolerance"]) == (detected, false, tol)
    assert event_metrics(pred, y, 2)["events"][0]["delay"] == 3
    early = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    assert event_metrics(early, y, 5)["false_alarm_runs"] == 1  # an alarm before the event is not credited

    rng = np.random.default_rng(4)
    x = rng.normal(size=800)
    labels = np.zeros(800, int)
    x[400:] += 1.5  # a sustained shift, labelled only on its first 3 samples: a slow detector alarms after them
    labels[400:403] = 1
    for alg, kw in (("streaming_detector", {"method": "cusum", "warmup": 100}),
                    ("time_series_anomalies", {"window": 50})):
        outs = {t: run(E, alg, series=x.tolist(), labels=labels.tolist(), event_tolerance=t, **kw).outputs
                for t in (0, 40)}
        for t, o in outs.items():
            pred = np.zeros(800, int)
            pred[np.asarray(o["anomaly_indices"], int)] = 1
            assert o["metrics"]["event_level"] == event_metrics(pred, labels, t)  # passed through unchanged
        if alg == "streaming_detector":  # CUSUM first alarms 4 samples after onset, after the 3 labelled samples
            assert outs[0]["metrics"]["event_level"]["events_detected"] == 0
            assert outs[40]["metrics"]["event_level"]["events_detected"] == 1
            assert outs[40]["metrics"]["event_level"]["events"][0]["delay"] == 4
