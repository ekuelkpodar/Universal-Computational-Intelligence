"""Acceptance tests for the visualization engine.

Brief: verify displayed points, axes and units against stored results after downsampling; include accessible
tabular alternatives. Units are only carried as free-text axis labels (no unit metadata field).
"""

import numpy as np
import pytest
from scipy import stats

E = "visualization"


def _trace(spec, name):
    return next(d for d in spec["figure"]["data"] if d.get("name") == name)


@pytest.mark.acceptance(engine="visualization", kind="reference",
                        reference="after min/max downsampling every displayed (x, y) pair is a stored sample, in "
                                  "order, endpoints kept; each series' stored maximum and minimum are displayed; every "
                                  "NaN still shows as a gap (None); axis titles carry the requested labels with units")
def test_time_series_displayed_points_match_stored(run):
    n, m = 12_345, 500
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.5, 1.5, n))  # irregular sampling
    a = np.sin(t / 50) + 0.1 * rng.normal(size=n)
    b = np.cos(t / 30)
    a[[0, 4000, 7777]] = np.nan
    r = run(E, "time_series", t=t.tolist(), series={"a": a.tolist(), "b": b.tolist()},  # NaN = missing sample
            max_points=m, xlabel="time [s]", ylabel="voltage [mV]")
    out = r.outputs
    for name, arr in (("a", a), ("b", b)):
        tr = _trace(out["spec"], name)
        assert len(tr["x"]) == len(tr["y"]) <= m
        x = np.asarray(tr["x"], float)
        pos = np.searchsorted(t, x)  # every displayed x is a stored time, in order, endpoints kept
        np.testing.assert_array_equal(t[pos], x)
        assert np.all(np.diff(pos) > 0) and pos[0] == 0 and pos[-1] == n - 1
        shown = np.array([np.nan if v is None else v for v in tr["y"]], float)
        np.testing.assert_array_equal(np.isnan(shown), np.isnan(arr[pos]))  # each pair is the stored sample
        np.testing.assert_array_equal(shown[~np.isnan(shown)], arr[pos][~np.isnan(arr[pos])])
        assert np.nanmax(shown) == np.nanmax(arr) and np.nanmin(shown) == np.nanmin(arr)  # extremes kept
        assert set(np.flatnonzero(np.isnan(arr))) <= set(pos)  # every missing sample still shows as a gap
    lay = out["spec"]["figure"]["layout"]
    assert lay["xaxis"]["title"]["text"] == "time [s]" and lay["yaxis"]["title"]["text"] == "voltage [mV]"
    assert out["n_points"] == n and out["downsampled"] is True
    assert out["missing_values"] == {"a": 3, "b": 0}
    assert any(f"{n} samples downsampled to at most {m}" in w for w in r.warnings)
    v = run(E, "validate_spec", spec=out["spec"]).outputs
    assert v["valid"] is True


@pytest.mark.acceptance(engine="visualization", kind="reference",
                        reference="the 'Group summary' table alternative of a bar_mean_ci chart equals an independent "
                                  "scipy computation (n, mean, sd, median, t-interval) and the bars/error bars show "
                                  "exactly those stored values")
def test_statistical_chart_table_alternative_matches_independent_summary(run):
    rng = np.random.default_rng(1)
    groups = {"control": rng.normal(10, 2, 37), "treated": rng.normal(12, 3, 23), "pilot": rng.normal(11, 1, 5)}
    r = run(E, "statistical_chart", groups={k: v.tolist() for k, v in groups.items()}, chart="bar_mean_ci",
            confidence=0.9)
    out = r.outputs
    tables = [s for s in r.visualizations if s.get("kind") == "table"]
    assert len(tables) == 1 and tables[0]["title"] == "Group summary"
    tab = tables[0]
    assert tab["columns"] == ["group", "n", "mean", "sd", "median", "ci_low", "ci_high"]
    assert [row[0] for row in tab["rows"]] == list(groups)
    bar = out["spec"]["figure"]["data"][0]
    for row, (name, x) in zip(tab["rows"], groups.items(), strict=True):
        n = len(x)
        half = stats.t.ppf(0.95, n - 1) * x.std(ddof=1) / np.sqrt(n)
        ref = [name, n, x.mean(), x.std(ddof=1), np.median(x), x.mean() - half, x.mean() + half]
        assert row[0] == ref[0] and row[1] == ref[1]
        np.testing.assert_allclose(row[2:], ref[2:], rtol=1e-12)
    np.testing.assert_allclose(bar["y"], [r_[2] for r_ in tab["rows"]], rtol=0)
    np.testing.assert_allclose(bar["error_y"]["array"], [r_[6] - r_[2] for r_ in tab["rows"]], rtol=1e-12)
    rend = run(E, "render", spec=tab, format="png", width_px=400, height_px=200)
    assert rend.validation.state.value == "passed" and rend.outputs["spec_kind"] == "table"


@pytest.mark.acceptance(engine="visualization", kind="reference",
                        reference="ensemble fan chart: displayed band edges equal numpy quantiles of the stored "
                                  "samples, and the reported empirical coverage equals an independent count of "
                                  "observations inside the interpolated band")
def test_uncertainty_band_display_and_coverage(run):
    rng = np.random.default_rng(2)
    x = np.linspace(0, 10, 60)
    S = np.sin(x) + rng.normal(0, 0.5, (200, x.size))
    ox = np.sort(rng.uniform(0, 10, 300))
    oy = np.sin(ox) + rng.normal(0, 0.5, ox.size)
    out = run(E, "uncertainty_band", x=x.tolist(), samples=S.tolist(), levels=[0.5, 0.9], observed_x=ox.tolist(),
              observed_y=oy.tolist()).outputs
    data = out["spec"]["figure"]["data"]
    for lv in (0.5, 0.9):
        lower = next(d for d in data if d.get("name") == f"{lv:.0%} interval")
        upper = data[data.index(lower) - 1]
        lo_ref = np.quantile(S, (1 - lv) / 2, axis=0)
        hi_ref = np.quantile(S, (1 + lv) / 2, axis=0)
        np.testing.assert_allclose(lower["y"], lo_ref, rtol=1e-12)
        np.testing.assert_allclose(upper["y"], hi_ref, rtol=1e-12)
        inside = (oy >= np.interp(ox, x, lo_ref)) & (oy <= np.interp(ox, x, hi_ref))
        assert out["empirical_coverage"][str(lv)] == pytest.approx(inside.mean(), abs=1e-15)
    np.testing.assert_allclose(_trace(out["spec"], "median")["y"], np.median(S, axis=0), rtol=1e-12)


@pytest.mark.acceptance(engine="visualization", kind="edge",
                        reference="a single-sample spike that uniform-stride sampling would drop is displayed by "
                                  "min/max downsampling, with the downsampling warning; no downsampling and no warning at n <= max_points; render caps traces "
                                  "at 20000 points and tables at 40 rows with warnings")
def test_downsampling_boundaries_and_warnings(run):
    n, m = 1000, 100
    t = np.arange(n, dtype=float)
    y = np.zeros(n)
    idx = np.linspace(0, n - 1, m).astype(int)
    spike = next(i for i in range(1, n) if i not in set(idx))
    y[spike] = 50.0
    r = run(E, "time_series", t=t.tolist(), series={"y": y.tolist()}, max_points=m)
    shown = _trace(r.outputs["spec"], "y")["y"]
    assert max(shown) == y.max() == 50.0 and len(shown) <= m
    assert any("extremes and gaps are shown" in w for w in r.warnings)

    exact = run(E, "time_series", t=t[:m].tolist(), series={"y": y[:m].tolist()}, max_points=m)
    assert exact.outputs["downsampled"] is False and not exact.warnings
    np.testing.assert_array_equal(_trace(exact.outputs["spec"], "y")["y"], y[:m])

    big = 25_000
    spec = {"kind": "plotly", "title": "big", "figure": {"data": [
        {"type": "scatter", "mode": "lines", "name": "s", "x": list(range(big)), "y": [float(i % 7) for i in range(big)]}],
        "layout": {"xaxis": {"title": {"text": "index [-]"}}}}}
    rr = run(E, "render", spec=spec, format="png", width_px=300, height_px=200)
    assert rr.outputs["data_points"] == big
    assert any(f"{big} points downsampled to 20000" in w for w in rr.warnings)
    tab = {"kind": "table", "title": "t", "columns": ["i", "v"], "rows": [[i, i * 0.5] for i in range(45)]}
    rt = run(E, "render", spec=tab, format="png", width_px=300, height_px=300)
    assert any("45 rows; first 40 rendered" in w for w in rt.warnings)

    bad = run(E, "time_series", expect_success=False, t=[0, 2, 1], series={"y": [1, 2, 3]})
    assert bad.status.value == "failed" and any("non-decreasing" in e for e in bad.errors)


@pytest.mark.acceptance(engine="visualization", kind="edge",
                        reference="a downsampled time-series chart must ship an accessible tabular alternative "
                                  "(kind 'table') holding the stored values, as statistical_chart does")
def test_time_series_has_tabular_alternative(run):
    t = np.arange(3000, dtype=float)
    r = run(E, "time_series", t=t.tolist(), series={"y": np.sin(t / 100).tolist()}, max_points=200)
    tables = [s for s in r.visualizations if s.get("kind") == "table"]
    assert tables and tables[0]["columns"][0] in ("t", "x", "time")
    rows = np.array(tables[0]["rows"], float)
    y = np.sin(t / 100)
    assert rows.shape[0] == 200 and rows[:, 3].max() == pytest.approx(y.max()) and rows[:, 2].min() == pytest.approx(y.min())
    assert rows[0, 0] == 0 and rows[-1, 1] == 2999  # buckets cover every sample


@pytest.mark.acceptance(engine="visualization", kind="edge",
                        reference="heatmap spec carries the matrix unchanged with its min and max; ragged, mislabelled "
                                  "and non-finite matrices are refused")
def test_heatmap_values_and_validation(run):
    z = [[0.0, 1.5, -2.0], [3.25, 4.0, 5.0]]
    o = run(E, "heatmap", z=z, x_labels=["a", "b", "c"], y_labels=["r1", "r2"]).outputs
    assert o["shape"] == [2, 3] and (o["min"], o["max"]) == (-2.0, 5.0)
    trace = o["spec"]["figure"]["data"][0] if "figure" in o["spec"] else o["spec"]["data"][0]
    assert np.array_equal(np.array(trace["z"], float), np.array(z)) and list(trace["x"]) == ["a", "b", "c"]
    for bad in ({"z": [[1.0, 2.0], [3.0]]}, {"z": z, "x_labels": ["a"]}, {"z": [[1.0, float("nan")]]}):
        assert run(E, "heatmap", expect_success=False, **bad).status.value == "failed", bad
