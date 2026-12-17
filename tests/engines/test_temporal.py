import numpy as np


def test_known_lag_recovered(run):
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.normal(size=n + 7)
    y = x[:-7] * 0.9 + 0.3 * rng.normal(size=n)  # y(t) = x(t - 7)
    r = run("temporal", "lag_analysis", x=x[7:].tolist(), y=y.tolist(), max_lag=20)
    assert r.outputs["best_lag"] == 7 and r.outputs["significant"]
    pw = run("temporal", "lag_analysis", x=x[7:].tolist(), y=y.tolist(), max_lag=20, prewhiten=True)
    assert pw.outputs["best_lag"] == 7


def test_injected_change_point_detected(run):
    rng = np.random.default_rng(1)
    sig = np.concatenate([rng.normal(0, 1, 300), rng.normal(3, 1, 200)])
    for method in ["pelt", "binseg"]:
        kw = {"n_breakpoints": 1} if method == "binseg" else {}
        r = run("temporal", "change_point_detection", values=sig.tolist(), method=method, **kw)
        cps = r.outputs["change_points"]
        assert len(cps) == 1 and abs(cps[0] - 300) <= 5, (method, cps)


def test_timezones_to_utc_and_irregular(run):
    # 01:00-05:00 and 07:00+01:00 are both 06:00Z (duplicate); 05:30Z comes first in UTC
    ts = ["2024-03-10T01:00:00-05:00", "2024-03-10T07:00:00+01:00", "2024-03-10T05:30:00Z", "2024-03-10T09:00:00Z"]
    r = run("temporal", "time_series_representation", timestamps=ts, values=[1, 2, 3, 4])
    o = r.outputs
    assert o["timestamps_utc"][0] == "2024-03-10T05:30:00+00:00" and o["timestamps_utc"][1] == "2024-03-10T06:00:00+00:00"
    assert o["n_duplicates"] == 1 and not o["was_sorted"] and not o["regular"] and o["values"][0] == 3


def test_resample_missing_policies(run):
    ts = ["2024-01-01T00:10:00Z", "2024-01-01T00:20:00Z", "2024-01-01T02:30:00Z"]
    keep = run("temporal", "resample", timestamps=ts, values=[1, 3, 5], rule="1h")
    assert keep.outputs["n_empty_bins"] == 1 and keep.outputs["values"][0] == 2 and keep.outputs["values"][1] is None
    interp = run("temporal", "resample", timestamps=ts, values=[1, 3, 5], rule="1h", missing="interpolate")
    assert interp.outputs["values"][1] == 3.5 and interp.outputs["n_filled"] == 1 and interp.warnings
    s = run("temporal", "resample", timestamps=ts, values=[1, 3, 5], rule="1h", aggregation="sum", missing="zero")
    assert s.outputs["values"] == [4, 0, 5]


def test_rolling_and_asof_join(run):
    r = run("temporal", "rolling_window", values=[1, 2, 3, 4, 5], window=3, statistics=["mean", "max"])
    assert r.outputs["statistics"]["mean"][2:] == [2, 3, 4]
    ts = ["2024-01-01T00:00:00Z", "2024-01-01T00:30:00Z", "2024-01-01T02:00:00Z"]
    tw = run("temporal", "rolling_window", timestamps=ts, values=[1, 2, 3], window="1h", statistics=["sum"])
    assert tw.outputs["statistics"]["sum"] == [1, 3, 3]
    j = run("temporal", "temporal_join", left_timestamps=["2024-01-01T00:05:00Z", "2024-01-01T00:20:00Z"],
            right_timestamps=["2024-01-01T00:00:00Z", "2024-01-01T00:10:00Z"], right_values={"q": [10, 20]},
            tolerance="6min")
    assert j.outputs["columns"]["q"][0] == 10 and j.outputs["n_unmatched"] == 1
    assert j.validation.state.value == "passed"


def test_event_burstiness(run):
    periodic = run("temporal", "event_intervals", timestamps=[float(i) for i in range(100)])
    assert abs(periodic.outputs["burstiness"] + 1) < 1e-9
    rng = np.random.default_rng(2)
    pois = np.cumsum(rng.exponential(1.0, 5000))
    r = run("temporal", "event_intervals", timestamps=pois.tolist())
    assert abs(r.outputs["burstiness"]) < 0.05 and abs(r.outputs["memory_coefficient"]) < 0.05


def test_dtw_and_similarity(run):
    a = [0, 0, 1, 2, 1, 0, 0]
    b = [0, 1, 2, 1, 0, 0, 0]
    r = run("temporal", "dynamic_time_warping", a=a, b=b)
    assert r.outputs["distance"] < 1e-12 and r.outputs["euclidean_distance"] > 0
    # band of width 0 forces diagonal alignment -> equals Euclidean
    r0 = run("temporal", "dynamic_time_warping", a=a, b=b, window=0)
    assert abs(r0.outputs["distance"] - r0.outputs["euclidean_distance"]) < 1e-12
    t = np.linspace(0, 6, 80)
    s = run("temporal", "sequence_similarity", sequences={"sin": np.sin(t).tolist(), "sin_shift": np.sin(t - 0.3).tolist(),
                                                           "noise": np.random.default_rng(3).normal(size=80).tolist()})
    assert s.outputs["nearest_neighbour"]["sin"] == "sin_shift"


def test_motif_matrix_profile_against_brute_force(run):
    rng = np.random.default_rng(4)
    x = rng.normal(size=300)
    pat = np.sin(np.linspace(0, 2 * np.pi, 25)) * 3
    x[40:65] += pat
    x[200:225] += pat
    r = run("temporal", "motif_discovery", values=x.tolist(), window=25, top_k=1)
    m = r.outputs["motifs"][0]
    assert abs(m["index_a"] - 40) <= 6 and abs((m["index_b"] - m["index_a"]) - 160) <= 1
    # brute-force check of one matrix-profile entry
    def zn(v):
        return (v - v.mean()) / v.std()
    i = 10
    d = [np.linalg.norm(zn(x[i:i + 25]) - zn(x[j:j + 25])) for j in range(len(x) - 24) if abs(j - i) > 6]
    assert abs(r.outputs["matrix_profile"][i] - min(d)) < 1e-6


def test_periodicity_and_features_and_graph(run):
    t = np.arange(512)
    x = np.sin(2 * np.pi * t / 32) + 0.3 * np.random.default_rng(5).normal(size=512)
    r = run("temporal", "periodicity_detection", values=x.tolist())
    assert abs(r.outputs["dominant_period"] - 32) < 0.5 and r.outputs["significance"]["fisher_p_value"] < 1e-6
    rng = np.random.default_rng(6)
    ti = np.sort(rng.uniform(0, 100, 300))
    ls = run("temporal", "periodicity_detection", values=np.sin(2 * np.pi * ti / 10).tolist(), timestamps=ti.tolist())
    assert abs(ls.outputs["dominant_period"] - 10) < 0.2
    f = run("temporal", "feature_extraction", values=x.tolist())
    assert abs(f.outputs["features"]["dominant_frequency"] - 1 / 32) < 1e-9
    g = run("temporal", "temporal_graph", events=[["a", "b", 0.5], ["b", "c", 0.7], ["a", "c", 1.5]], window=1.0)
    w = g.outputs["windows"]
    assert [x["n_edges"] for x in w] == [2, 1] and abs(w[0]["density"] - 2 / 3) < 1e-12


def test_invalid_timestamps(run):
    r = run("temporal", "time_series_representation", expect_success=False, timestamps=["not a date", "x"])
    assert r.status.value == "failed"
