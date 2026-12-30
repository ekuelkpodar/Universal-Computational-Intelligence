"""Acceptance tests for the temporal engine: duplicates, time zones, daylight-saving transitions and late observations
with point-in-time (as-of) joins."""

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pytest

NY = ZoneInfo("America/New_York")
UTC = dt.UTC
# US DST 2024: spring forward at 2024-03-10 07:00Z (02:00 EST -> 03:00 EDT), fall back at 2024-11-03 06:00Z.
DST_STARTS = [dt.datetime(2024, 3, 10, 1, tzinfo=UTC), dt.datetime(2024, 11, 3, 1, tzinfo=UTC)]


def _halfhourly(start, n=24):
    return [start + dt.timedelta(minutes=30 * k) for k in range(n)]


@pytest.mark.acceptance(engine="temporal", kind="reference",
                        reference="brute-force point-in-time join (latest right row with time <= left time, within "
                                  "tolerance) over instants written in New York local time across both DST transitions; "
                                  "late observations keyed by arrival time never leak into earlier left rows")
def test_point_in_time_join_matches_brute_force_across_dst(run):
    rng = np.random.default_rng(5)
    for start in DST_STARTS:
        right_ev = sorted(start + dt.timedelta(minutes=int(m)) for m in rng.choice(720, 25, replace=False))
        # Late observations: each value becomes available 0-90 minutes after its event time.
        delay = [dt.timedelta(minutes=int(d)) for d in rng.integers(0, 91, 25)]
        arrival = [e + d for e, d in zip(right_ev, delay, strict=True)]
        left = sorted(start + dt.timedelta(minutes=int(m)) for m in rng.choice(np.arange(5, 800), 30, replace=False))
        vals = list(range(25))
        tol = dt.timedelta(minutes=120)
        for key in (right_ev, arrival):
            r = run("temporal", "temporal_join", left_timestamps=[t.astimezone(NY).isoformat() for t in left],
                    right_timestamps=[t.astimezone(NY).isoformat() for t in key], right_values={"q": vals},
                    tolerance="120min")
            o = r.outputs
            assert {c["name"]: c["passed"] for c in r.validation.checks}["no_future_leakage"]
            assert o["timestamps_utc"] == [t.isoformat() for t in left]
            for k, t in enumerate(left):
                cand = [(rt, v) for rt, v in zip(key, vals, strict=True) if rt <= t and t - rt <= tol]
                if not cand:
                    assert o["matched_right_time_utc"][k] is None
                    continue
                rt, v = max(cand)
                assert o["matched_right_time_utc"][k] == rt.isoformat()
                assert o["columns"]["q"][k] == v
                assert o["time_offset_s"][k] == pytest.approx((t - rt).total_seconds())
        # Joining on event time instead of arrival time would use values that were not yet known: show it differs.
        ev = run("temporal", "temporal_join", left_timestamps=[t.isoformat() for t in left],
                 right_timestamps=[t.isoformat() for t in right_ev], right_values={"q": vals}).outputs["columns"]["q"]
        ar = run("temporal", "temporal_join", left_timestamps=[t.isoformat() for t in left],
                 right_timestamps=[t.isoformat() for t in arrival], right_values={"q": vals}).outputs["columns"]["q"]
        assert any(a != b for a, b in zip(ev, ar, strict=True))


@pytest.mark.acceptance(engine="temporal", kind="metamorphic",
                        reference="the same instants written with New York DST offsets, as UTC 'Z' strings and as epoch "
                                  "seconds give identical UTC representations and identical UTC resampling")
def test_offsets_are_representation_invariant_across_dst(run):
    for start in DST_STARTS:
        u = _halfhourly(start)
        forms = {"ny": [t.astimezone(NY).isoformat() for t in u], "utc": [t.isoformat().replace("+00:00", "Z") for t in u],
                 "epoch": [t.timestamp() for t in u]}
        # The local offsets really change inside the window (-05:00/-04:00).
        assert len({s[-6:] for s in forms["ny"]}) == 2
        reps = {k: run("temporal", "time_series_representation", timestamps=v, values=list(range(24))).outputs
                for k, v in forms.items()}
        for o in reps.values():
            assert o["timestamps_utc"] == [t.isoformat() for t in u]
            assert o["regular"] and o["n_duplicates"] == 0 and o["was_sorted"] and o["gaps"] == []
            assert o["inferred_frequency"] == "30min"
        bins = {k: run("temporal", "resample", timestamps=v, values=[1.0] * 24, rule="1h", aggregation="count").outputs
                for k, v in forms.items()}
        assert bins["ny"] == bins["utc"] == bins["epoch"]
        assert bins["ny"]["values"] == [2.0] * 12  # exactly two half-hours per UTC hour, also across the transition


@pytest.mark.acceptance(engine="temporal", kind="edge",
                        reference="naive local wall-clock strings are taken as UTC (documented): the fall-back hour "
                                  "repeats -> duplicates and unsorted input flagged; spring-forward hour missing -> "
                                  "irregular sampling warning; duplicate timestamps are aggregated, not dropped, by resample")
def test_naive_local_times_and_duplicates_are_flagged(run):
    spring, fall = (_halfhourly(s) for s in DST_STARTS)
    naive_fall = [t.astimezone(NY).replace(tzinfo=None).isoformat() for t in fall]
    o = run("temporal", "time_series_representation", timestamps=naive_fall, values=list(range(24)))
    assert o.outputs["n_duplicates"] == 2 and o.outputs["was_sorted"] is False and o.outputs["regular"] is False
    assert any("Irregular sampling" in w for w in o.warnings)
    naive_spring = [t.astimezone(NY).replace(tzinfo=None).isoformat() for t in spring]
    o = run("temporal", "time_series_representation", timestamps=naive_spring, values=list(range(24)))
    assert o.outputs["n_duplicates"] == 0 and o.outputs["regular"] is False
    assert any("Irregular sampling" in w for w in o.warnings)

    ts = ["2024-01-01T00:10:00Z", "2024-01-01T00:10:00Z", "2024-01-01T00:40:00+00:00", "2024-01-01T01:15:00Z"]
    r = run("temporal", "resample", timestamps=ts, values=[1.0, 3.0, 5.0, 7.0], rule="1h", aggregation="mean").outputs
    assert r["observations_per_bin"] == [3, 1] and r["values"] == [3.0, 7.0]

    bad = run("temporal", "temporal_join", expect_success=False, left_timestamps=["2024-13-01T00:00:00Z"],
              right_timestamps=["2024-01-01T00:00:00Z"], right_values={"q": [1.0]})
    assert bad.status.value == "failed" and any("cannot parse" in e for e in bad.errors)


@pytest.mark.acceptance(engine="temporal", kind="edge",
                        reference="as-of join with duplicate right keys must be invariant to row order or flag the duplicates")
def test_join_with_duplicate_right_times_is_order_invariant_or_flagged(run):
    rng = np.random.default_rng(0)
    rt = np.sort(rng.integers(0, 50, 200)) * 60.0
    rng.shuffle(rt)
    lt = rng.integers(0, 55, 30) * 60.0 + 30
    vals = np.arange(200.0)
    a = run("temporal", "temporal_join", left_timestamps=lt.tolist(), right_timestamps=rt.tolist(),
            right_values={"q": vals.tolist()})
    p = rng.permutation(200)
    b = run("temporal", "temporal_join", left_timestamps=lt.tolist(), right_timestamps=rt[p].tolist(),
            right_values={"q": vals[p].tolist()})
    assert a.outputs["matched_right_time_utc"] == b.outputs["matched_right_time_utc"]  # the matched instant is right
    flagged = any("duplicate" in w.lower() for w in a.warnings)
    assert flagged or a.outputs["columns"]["q"] == b.outputs["columns"]["q"]


@pytest.mark.acceptance(engine="temporal", kind="edge",
                        reference="units: a regular 30-minute series has a median interval of 1800 s; mean inter-event "
                                  "time of 0, 30, 60, 300 min is 6000 s")
def test_interval_seconds_have_correct_units(run):
    ts = ["2024-01-01T00:00:00Z", "2024-01-01T00:30:00Z", "2024-01-01T01:00:00Z", "2024-01-01T05:00:00Z"]
    rep = run("temporal", "time_series_representation", timestamps=ts).outputs
    ev = run("temporal", "event_intervals", timestamps=ts).outputs
    assert rep["median_interval_s"] == pytest.approx(1800.0)
    assert rep["gaps"][0]["seconds"] == pytest.approx(14400.0)
    assert ev["mean_interval_s"] == pytest.approx(6000.0)


@pytest.mark.acceptance(engine="temporal", kind="edge",
                        reference="seconds_between gives the same seconds for ns, us, ms and s storage units")
def test_seconds_between_is_independent_of_the_index_unit():
    import pandas as pd
    from ucip.engines.temporal import seconds_between

    base = pd.date_range("2024-01-01", periods=4, freq="30min", tz="UTC")
    for unit in ("ns", "us", "ms", "s"):
        assert seconds_between(base.as_unit(unit)).tolist() == [1800.0, 1800.0, 1800.0], unit


@pytest.mark.acceptance(engine="temporal", kind="reference",
                        reference="IANA tz database via zoneinfo: New York is UTC-4 in July and UTC-5 in January; "
                                  "01:00 to 03:00 on 2026-03-08 (spring forward) is one hour; 02:30 that day does not "
                                  "exist and 01:30 on 2026-11-01 occurs twice, so both are refused; explicit offsets "
                                  "and bare dates are handled as written")
def test_named_time_zones(run):
    ny = "America/New_York"
    rep = run("temporal", "time_series_representation", timezone=ny,
              timestamps=["2026-01-15T12:00", "2026-07-01T12:00", "2026-07-01T12:00+02:00", "2026-07-01T12:00Z"]).outputs
    want = [dt.datetime(2026, 1, 15, 12, tzinfo=ZoneInfo(ny)), dt.datetime(2026, 7, 1, 12, tzinfo=ZoneInfo(ny)),
            dt.datetime(2026, 7, 1, 10, tzinfo=dt.UTC), dt.datetime(2026, 7, 1, 12, tzinfo=dt.UTC)]
    got = sorted(dt.datetime.fromisoformat(t) for t in rep["timestamps_utc"])
    assert got == sorted(w.astimezone(dt.UTC) for w in want)
    spring = run("temporal", "time_series_representation", timezone=ny,
                 timestamps=["2026-03-08T01:00", "2026-03-08T03:00"]).outputs
    assert spring["median_interval_s"] == 3600.0
    # without a zone the same wall-clock strings are UTC and two hours apart (the documented default)
    assert run("temporal", "time_series_representation",
               timestamps=["2026-03-08T01:00", "2026-03-08T03:00"]).outputs["median_interval_s"] == 7200.0
    days = run("temporal", "time_series_representation", timezone="Europe/Berlin",
               timestamps=["2026-01-01", "2026-01-02"]).outputs  # bare dates are local midnight, not an offset
    assert days["start_utc"] == "2025-12-31T23:00:00+00:00"
    ev = run("temporal", "event_intervals", timezone=ny,  # 00:30, 01:30, then 03:30 is one hour later
             timestamps=["2026-03-08T00:30", "2026-03-08T01:30", "2026-03-08T03:30"]).outputs
    assert ev["mean_interval_s"] == 3600.0
    for bad, msg in ((["2026-03-08T02:30", "2026-03-08T04:00"], "2026-03-08 02:30:00 does not exist"),
                     (["2026-11-01T01:30", "2026-11-01T04:00"], "2026-11-01 01:30:00 is ambiguous"),):
        r = run("temporal", "time_series_representation", expect_success=False, timezone=ny, timestamps=bad)
        assert r.status.value == "failed" and msg in r.errors[0] and "explicit UTC offset" in r.errors[0], r.errors
    r = run("temporal", "time_series_representation", expect_success=False, timezone="Mars/Olympus",
            timestamps=["2026-01-01", "2026-01-02"])
    assert r.status.value == "failed" and "unknown IANA time zone" in r.errors[0]
