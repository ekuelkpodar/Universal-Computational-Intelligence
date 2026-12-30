import base64
import xml.etree.ElementTree as ET

import numpy as np
from ucip.engines.visualization import validate_spec

E = "visualization"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _line_spec():
    return {"kind": "plotly", "title": "line", "figure": {"data": [
        {"type": "scatter", "mode": "lines+markers", "name": "a", "x": [0, 1, 2, 3], "y": [0, 1, 4, 9]}],
        "layout": {"xaxis": {"title": {"text": "x"}}}}}


def test_benchmark_png_svg_and_determinism(run):
    r = run(E, "render", spec=_line_spec(), format="png", width_px=640, height_px=400)
    img = base64.b64decode(r.outputs["image_base64"])
    assert img[:8] == PNG_MAGIC
    assert (int.from_bytes(img[16:20], "big"), int.from_bytes(img[20:24], "big")) == (640, 400)
    assert r.outputs["size_bytes"] == len(img) and r.validation.state.value == "passed"
    assert r.artifacts and r.artifacts[0].media_type == "image/png" and r.artifacts[0].sha256 == r.outputs["sha256"]
    r2 = run(E, "render", spec=_line_spec(), format="png", width_px=640, height_px=400)
    assert r2.outputs["sha256"] == r.outputs["sha256"]  # byte-identical re-render
    s = run(E, "render", spec=_line_spec(), format="svg")
    root = ET.fromstring(base64.b64decode(s.outputs["image_base64"]))
    assert root.tag.endswith("svg") and s.outputs["media_type"] == "image/svg+xml"
    s2 = run(E, "render", spec=_line_spec(), format="svg")
    assert s2.outputs["sha256"] == s.outputs["sha256"]


def test_every_builder_spec_validates_and_renders(run):
    rng = np.random.default_rng(0)
    g = {"a": rng.normal(size=40).tolist(), "b": (rng.normal(size=30) + 1).tolist()}
    specs = [run(E, "statistical_chart", groups=g, chart=c).outputs["spec"] for c in ("histogram", "box", "bar_mean_ci", "ecdf")]
    specs.append(run(E, "scatter_fit", x=list(range(10)), y=[2 * i + 1 for i in range(10)]).outputs["spec"])
    specs.append(run(E, "time_series", t=list(range(100)), series={"s": np.sin(np.arange(100)).tolist()}, rolling_window=5).outputs["spec"])
    ng = run(E, "network_graph", edges=[[0, 1], [1, 2], [2, 0], [2, 3]]).outputs
    specs += [ng["spec"], ng["network_spec"]]
    specs.append(run(E, "dynamic_network", snapshots=[{"time": 0, "edges": [[1, 2]]}, {"time": 1, "edges": [[1, 2], [2, 3]]}]).outputs["spec"])
    specs.append(run(E, "multilayer_network", layers={"A": [[1, 2], [2, 3]], "B": [[1, 3]]}).outputs["spec"])
    specs.append(run(E, "correlation_heatmap", data={k: rng.normal(size=20).tolist() for k in "abc"}).outputs["spec"])
    specs.append(run(E, "geographic_map", lat=[10, -20], lon=[100, -50], values=[1, 2]).outputs["spec"])
    specs.append(run(E, "surface_plot", expression="sin(x)*cos(y)", resolution=20).outputs["spec"])
    specs.append(run(E, "sankey", flows=[{"source": "a", "target": "b", "value": 2}, {"source": "b", "target": "c", "value": 2}]).outputs["spec"])
    specs.append(run(E, "simulation_animation", t=list(range(30)), series={"y": list(range(30))}, n_frames=10).outputs["spec"])
    specs.append(run(E, "scatter_3d", x=[1, 2, 3], y=[3, 2, 1], z=[0, 1, 0], color=[1, 2, 3]).outputs["spec"])
    specs.append({"kind": "table", "title": "t", "columns": ["a", "b"], "rows": [[1, 2.5], [3, "x"]]})
    specs.append({"kind": "latex", "title": "eq", "expressions": [r"\frac{dx}{dt} = \sigma (y - x)"]})
    for spec in specs:
        errors, _, _ = validate_spec(spec)
        assert not errors, (spec.get("title"), errors)
        r = run(E, "render", spec=spec, format="png", width_px=300, height_px=200)
        assert base64.b64decode(r.outputs["image_base64"])[:8] == PNG_MAGIC


def test_validate_spec_detects_errors(run):
    bad = {"kind": "plotly", "title": "x", "figure": {"data": [{"type": "scatter", "x": [1, 2], "y": [1]},
                                                               {"type": "heatmap", "z": [[1, 2], [3]]},
                                                               {"type": "pie", "values": [1]}]}}
    o = run(E, "validate_spec", spec=bad).outputs
    assert not o["valid"] and len(o["errors"]) == 3
    o = run(E, "validate_spec", spec={"kind": "network", "nodes": [{"id": 1}], "edges": [{"source": 1, "target": 2}]}).outputs
    assert not o["valid"] and "endpoint" in o["errors"][0]
    assert run(E, "validate_spec", spec={"kind": "video"}).outputs["valid"] is False
    r = run(E, "render", expect_success=False, spec=bad)
    assert r.status.value == "failed" and "invalid spec" in r.errors[0]


def test_bifurcation_logistic_map(run):
    o = run(E, "bifurcation_diagram", r_range=[2.8, 3.6], n_r=161, transient=3000, keep=64).outputs
    r = np.array(o["r"])
    per = o["period"]
    j1 = int(np.argmin(abs(r - 2.9)))
    assert per[j1] == 1 and o["lyapunov"][j1] < 0
    j2 = int(np.argmin(abs(r - 3.2)))
    assert per[j2] == 2
    j4 = int(np.argmin(abs(r - 3.5)))
    assert per[j4] == 4
    first = o["period_doubling_estimates"][0]
    assert abs(first - 3.0) < 0.02 and abs(o["period_doubling_estimates"][1] - 3.449) < 0.01
    full = run(E, "bifurcation_diagram", r_range=[3.9, 4.0], n_r=20).outputs
    assert full["chaotic_fraction"] > 0.8 and abs(full["lyapunov"][-1] - np.log(2)) < 0.1


def test_attractor_lyapunov_and_seed(run):
    o = run(E, "attractor", system="lorenz", t_max=30).outputs
    assert abs(o["largest_lyapunov"] - 0.906) < 0.06
    assert o["bounds"]["z"][1] < 60 and o["bounds"]["z"][0] > 0
    o2 = run(E, "attractor", system="rossler", t_max=50, estimate_lyapunov=False).outputs
    assert "largest_lyapunov" not in o2
    run(E, "attractor", expect_success=False, system="lorenz", parameters={"kappa": 1.0})


def test_phase_portrait_fixed_points(run):
    o = run(E, "phase_portrait", equations={"x": "y", "y": "x - x^3 - 0.3*y"}, initial_conditions=[[0.1, 0.05]],
            t_max=120).outputs
    fps = sorted(o["fixed_points"], key=lambda q: q["x"])
    assert [round(q["x"], 6) for q in fps] == [-1.0, 0.0, 1.0]
    assert [q["type"] for q in fps] == ["stable focus", "saddle", "stable focus"]
    assert abs(abs(o["trajectories"][0]["final"][0]) - 1) < 1e-3  # damped Duffing settles in a well
    o = run(E, "phase_portrait", equations={"x": "y", "y": "-x"}).outputs
    assert o["fixed_points"][0]["type"].startswith("center")
    r = run(E, "phase_portrait", expect_success=False, equations={"x": "y", "y": "-x + t"})
    assert "autonomous" in r.errors[0]
    r = run(E, "phase_portrait", expect_success=False, equations={"x": "__import__('os')", "y": "x"})
    assert r.status.value == "failed"


def test_network_layout_seeded(run):
    edges = [[i, (i * 7 + 3) % 20] for i in range(20)]
    a = run(E, "network_graph", seed=5, edges=edges).outputs["positions"]
    b = run(E, "network_graph", seed=5, edges=edges).outputs["positions"]
    c = run(E, "network_graph", seed=6, edges=edges).outputs["positions"]
    assert a == b and a != c
    d = run(E, "dynamic_network", snapshots=[{"edges": [[1, 2]]}, {"edges": [[2, 3], [3, 4]]}]).outputs
    assert d["n_frames"] == 2 and d["frame_statistics"][1]["edges"] == 2


def test_correlation_sankey_band(run):
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    o = run(E, "correlation_heatmap", data={"x": x.tolist(), "y": (x + 0.1 * rng.normal(size=500)).tolist(),
                                             "z": rng.normal(size=500).tolist()}).outputs
    assert o["correlation"]["x"]["y"] > 0.99 and abs(o["correlation"]["x"]["z"]) < 0.15
    assert abs(o["order"].index("x") - o["order"].index("y")) == 1  # clustered together
    run(E, "correlation_heatmap", expect_success=False, data={"a": [1, 1, 1], "b": [1, 2, 3]})
    s = run(E, "sankey", flows=[{"source": "in", "target": "hub", "value": 5}, {"source": "hub", "target": "out", "value": 3}])
    assert not [c for c in s.validation.checks if c["name"] == "intermediate_flow_conservation"][0]["passed"]
    samples = rng.normal(size=(4000, 30))
    obs = rng.normal(size=(1, 30))[0]
    o = run(E, "uncertainty_band", x=list(range(30)), samples=samples.tolist(), levels=[0.9],
            observed_x=list(range(30)), observed_y=obs.tolist()).outputs
    assert abs(o["mean_width"]["0.9"] - 2 * 1.645) < 0.15 and o["empirical_coverage"]["0.9"] >= 0.7
    run(E, "uncertainty_band", expect_success=False, x=[0, 1], mean=[0, 0], lower=[1, 1], upper=[0, 0])


def test_invalid_inputs_and_caps(run):
    run(E, "geographic_map", expect_success=False, lat=[95], lon=[0])
    run(E, "render", expect_success=False, spec=_line_spec(), width_px=10000)
    run(E, "surface_plot", expect_success=False, expression="open('x')")
    o = run(E, "time_series", t=list(range(50000)), series={"s": [0.0] * 50000}, max_points=1000).outputs
    assert o["downsampled"] and 2 <= len(o["spec"]["figure"]["data"][0]["x"]) <= 1000
