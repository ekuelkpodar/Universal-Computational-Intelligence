"""Acceptance tests for network_dynamics: replaying one event stream at several window sizes against a brute-force
binning done in the test, and checking that events after a cutoff never change snapshots, transitions or
earliest-arrival times that end before it (no look-ahead leakage)."""

import networkx as nx
import numpy as np
import pytest

WINDOWS = [0.5, 1.0, 2.0, 4.0]  # binary fractions: window boundaries are exact in floating point


def _stream(seed=0, n_nodes=12, n_events=300, horizon=24.0):
    rng = np.random.default_rng(seed)
    ev = []
    for _ in range(n_events):
        u, v = rng.choice(n_nodes, 2, replace=False)
        t = float(np.round(rng.uniform(0, horizon) * 4) / 4)  # times on a 0.25 grid: many fall on boundaries
        ev.append([f"v{u}", f"v{v}", t])
    return ev


def _brute_snapshots(events, window, t0):
    """Bin [t0 + k w, t0 + (k + 1) w) by exact integer arithmetic on the 0.25 grid."""
    q = int(round(window * 4))
    n_bins = int(round((max(e[2] for e in events) - t0) * 4)) // q + 1
    rows = []
    for b in range(n_bins):
        G = nx.Graph()
        G.add_edges_from((u, v) for u, v, t in events if b * q <= int(round((t - t0) * 4)) < (b + 1) * q)
        rows.append({"t": t0 + b * window, "edges": G.number_of_edges(), "active_nodes": G.number_of_nodes(),
                     "components_active": nx.number_connected_components(G) if G.number_of_nodes() else 0})
    return rows


@pytest.mark.acceptance(engine="network_dynamics", kind="reference",
                        reference="brute-force binning of the event stream into half-open windows [t0+kw, t0+(k+1)w) "
                                  "with integer arithmetic, for w in {0.5, 1, 2, 4}")
def test_snapshots_match_brute_force_at_multiple_windows(run):
    ev = _stream()
    t0 = min(e[2] for e in ev)
    for w in WINDOWS:
        r = run("network_dynamics", "temporal_snapshots", temporal={"events": ev}, window=w)
        rows = r.outputs["snapshots"]
        ref = _brute_snapshots(ev, w, t0)
        assert r.outputs["n_snapshots"] == len(ref), w
        for got, exp in zip(rows, ref, strict=True):
            assert got["t"] == exp["t"] and got["edges"] == exp["edges"], (w, got, exp)
            assert got["active_nodes"] == exp["active_nodes"] and got["components_active"] == exp["components_active"]
        assert r.outputs["n_events"] == len(ev)
        assert {c["name"]: c["passed"] for c in r.validation.checks}["events_conserved"]
    # refinement consistency: each 2w window's edge set is the union of its two w windows (counts can only merge)
    for w in WINDOWS[:-1]:
        fine = run("network_dynamics", "temporal_snapshots", temporal={"events": ev}, window=w).outputs["snapshots"]
        coarse = run("network_dynamics", "temporal_snapshots", temporal={"events": ev}, window=2 * w).outputs["snapshots"]
        for k, row in enumerate(coarse):
            parts = fine[2 * k: 2 * k + 2]
            assert max(p["edges"] for p in parts) <= row["edges"] <= sum(p["edges"] for p in parts), (w, k)


@pytest.mark.acceptance(engine="network_dynamics", kind="metamorphic",
                        reference="appending and rewiring events at or after a cutoff T leaves every snapshot ending "
                                  "by T, every transition between such snapshots and every arrival before T unchanged")
def test_future_events_never_enter_past_snapshots(run):
    ev = _stream(seed=1)
    T = 12.0  # a boundary of every window in WINDOWS (t0 = 0 below)
    rng = np.random.default_rng(9)
    future = [e for e in ev if e[2] >= T]
    rewired = [[f"v{int(rng.integers(12))}", f"x{int(rng.integers(5))}", float(e[2])] for e in future]
    extra = [["v0", "v1", T], ["v2", "v3", T + 0.25], ["v4", "v5", 30.0]]  # includes an event exactly at T
    ev2 = [e for e in ev if e[2] < T] + rewired + extra
    for w in WINDOWS:
        a = run("network_dynamics", "temporal_snapshots", temporal={"events": ev}, window=w, t0=0.0).outputs["snapshots"]
        b = run("network_dynamics", "temporal_snapshots", temporal={"events": ev2}, window=w, t0=0.0).outputs["snapshots"]
        past_a = [r for r in a if r["t"] + w <= T]
        past_b = [r for r in b if r["t"] + w <= T]
        assert len(past_a) == int(T / w) and past_a == past_b, w
        ta = run("network_dynamics", "snapshot_transitions", temporal={"events": ev}, window=w, t0=0.0).outputs
        tb = run("network_dynamics", "snapshot_transitions", temporal={"events": ev2}, window=w, t0=0.0).outputs
        keep = int(T / w) - 1  # transitions between snapshots that both end by T
        assert ta["transitions"][:keep] == tb["transitions"][:keep], w
    pa = run("network_dynamics", "temporal_paths", temporal={"events": ev}, source="v0", t_start=0.0).outputs
    pb = run("network_dynamics", "temporal_paths", temporal={"events": ev2}, source="v0", t_start=0.0).outputs
    early_a = {k: t for k, t in pa["earliest_arrival"].items() if t < T}
    early_b = {k: t for k, t in pb["earliest_arrival"].items() if t < T}
    assert early_a == early_b and len(early_a) > 1
    for k in early_a:  # the paths realising those arrivals use only contacts before T
        assert all(h[2] < T for h in pb["paths"].get(k, []))


@pytest.mark.acceptance(engine="network_dynamics", kind="edge",
                        reference="windows that are not binary fractions: an event at t = 0.3 must not enter the "
                                  "snapshot [0.2, 0.3) and an event at t = 0.7 must not enter [0.6, 0.7)")
def test_decimal_window_boundaries_do_not_leak_future_events(run):
    ev = [["a", "b", 0.0], ["c", "d", 0.3], ["x", "y", 0.7]]
    rows = run("network_dynamics", "temporal_snapshots", temporal={"events": ev}, window=0.1).outputs["snapshots"]
    by_label = {round(r["t"], 9): r["edges"] for r in rows}
    assert by_label.get(0.2, 0) == 0 and by_label.get(0.6, 0) == 0, rows
    assert by_label[0.3] == 1 and by_label[0.7] == 1


@pytest.mark.acceptance(engine="network_dynamics", kind="edge",
                        reference="empty streams, too many windows and missing windows are refused; events before t0 "
                                  "never appear in a snapshot")
def test_invalid_streams_and_pre_t0_events(run):
    empty = run("network_dynamics", "temporal_snapshots", expect_success=False, temporal={"events": []}, window=1.0)
    assert empty.status.value == "failed" and "no events" in empty.errors[0]
    tiny = run("network_dynamics", "temporal_snapshots", expect_success=False,
               temporal={"events": [["a", "b", 0.0], ["a", "b", 1e6]]}, window=1.0)
    assert tiny.status.value == "failed" and "window too small" in tiny.errors[0]
    nowin = run("network_dynamics", "snapshot_transitions", expect_success=False,
                temporal={"events": [["a", "b", 0.0], ["b", "c", 1.0]]})
    assert nowin.status.value == "failed" and "window is required" in nowin.errors[0]
    one = run("network_dynamics", "snapshot_transitions", expect_success=False,
              temporal={"events": [["a", "b", 0.0]]}, window=1.0)
    assert one.status.value == "failed" and "at least two snapshots" in one.errors[0]
    r = run("network_dynamics", "temporal_snapshots", temporal={"events": [["a", "b", 0.0], ["c", "d", 3.0]]},
            window=1.0, t0=1.0).outputs
    assert [row["t"] for row in r["snapshots"]] == [1.0, 2.0, 3.0]
    assert sum(row["edges"] for row in r["snapshots"]) == 1  # the t = 0 event is outside every window


@pytest.mark.acceptance(engine="network_dynamics", kind="edge",
                        reference="decimal boundaries: t = b * w lies in window b for w in {0.1, 0.2, 0.3, 0.7}, "
                                  "b < 1000; points strictly inside stay in their window; t < start gives b < 0")
def test_window_index_on_decimal_boundaries():
    from ucip.core.systems import window_index

    for w in (0.1, 0.2, 0.3, 0.7):
        for b in range(1000):
            t = float(f"{b * w:.10f}")  # the decimal value a user would write
            assert window_index(t, 0.0, w) == b, (w, b)
            assert window_index(t + w / 2, 0.0, w) == b, (w, b)
    assert window_index(-0.05, 0.0, 0.1) == -1


@pytest.mark.acceptance(engine="network_dynamics", kind="edge",
                        reference="events before t0 are counted in events_before_t0 and warned about, never dropped silently")
def test_events_before_t0_are_reported(run):
    tn = {"events": [["a", "b", 0.0], ["b", "c", 1.0], ["c", "d", 2.5]], "directed": False}
    o = run("network_dynamics", "temporal_snapshots", temporal=tn, window=1.0, t0=1.0)
    assert o.outputs["events_before_t0"] == 1 and any("before t0" in w for w in o.warnings)


@pytest.mark.acceptance(engine="network_dynamics", kind="reference",
                        reference="Stuart-Landau: uncoupled oscillators settle on |z| = sqrt(lambda); for two coupled "
                                  "oscillators with lambda = 1 the origin is linearly stable iff K > 1 and "
                                  "dw > 2 sqrt(2K - 1) (eigenvalues 1 - K + i w_mean +- sqrt(K^2 - dw^2 / 4); "
                                  "Aronson, Ermentrout & Kopell 1990)")
def test_stuart_landau_limit_cycle_and_amplitude_death(run):
    ring = {"edges": [[i, (i + 1) % 6] for i in range(6)]}
    free = run("network_dynamics", "stuart_landau", graph=ring, coupling=0.0, bifurcation_parameter=2.0,
               t_final=60, seed=1).outputs
    np.testing.assert_allclose(free["final_amplitudes"], np.sqrt(2.0), rtol=1e-4)
    assert free["uncoupled_limit_cycle_amplitude"] == pytest.approx(np.sqrt(2.0)) and not free["amplitude_death"]

    pair = {"edges": [[0, 1]]}
    decided = 0
    for K in (0.3, 2.0, 5.0):
        for seed in range(6):
            o = run("network_dynamics", "stuart_landau", graph=pair, coupling=K, bifurcation_parameter=1.0,
                    frequency_mean=0.0, frequency_spread=6.0, t_final=200, n_points=2000, seed=seed).outputs
            dw = abs(o["natural_frequencies"][0] - o["natural_frequencies"][1])
            margin = dw - 2 * np.sqrt(max(2 * K - 1, 0.0))
            if K > 1.2 and margin > 1.0:  # clearly inside the death region
                assert o["amplitude_death"] is True, (K, dw)
                decided += 1
            elif K < 1.0 or margin < -1.0:  # clearly outside: the origin is unstable
                assert o["amplitude_death"] is False, (K, dw)
                decided += 1
    assert decided >= 10
