import numpy as np
import pytest

XMILE = """<?xml version="1.0" encoding="utf-8"?>
<xmile version="1.0" xmlns="http://docs.oasis-open.org/xmile/ns/XMILE/v1.0">
  <header><name>population</name></header>
  <sim_specs><start>0</start><stop>50</stop><dt>0.01</dt></sim_specs>
  <model><variables>
    <stock name="Population"><eqn>100</eqn><inflow>births</inflow><outflow>deaths</outflow></stock>
    <flow name="births"><eqn>Population * birth_rate</eqn></flow>
    <flow name="deaths"><eqn>Population * death_rate</eqn></flow>
    <aux name="birth rate"><eqn>0.03</eqn></aux>
    <aux name="death rate"><eqn>0.01</eqn></aux>
  </variables></model>
</xmile>"""


def test_benchmark_logistic_vs_analytic(run):
    for method, tol in (("rk4", 1e-7), ("rk45", 1e-6), ("euler", 1e-2)):
        r = run("system_dynamics", "template", template="logistic", method=method,
                parameter_overrides={"r": 0.1, "K": 1000, "P0": 10})
        t = np.array(r.outputs["t"])
        ana = 1000 / (1 + (990 / 10) * np.exp(-0.1 * t))
        assert np.max(np.abs(np.array(r.outputs["variables"]["P"]) - ana)) / 1000 < tol, method
    bass = run("system_dynamics", "template", template="bass", method="rk4")
    assert bass.outputs["max_relative_error_vs_analytic"] < 1e-6
    assert bass.validation.state.value == "passed"  # closed system conserves Potential + Adopters


def test_third_order_delay_transit_time(run):
    model = {"stocks": [{"name": "Sink", "initial": 0}],
             "auxiliaries": [{"name": "inflow_rate", "expression": "10*PULSE(0, 10)"}],
             "delays": [{"name": "outflow", "input": "inflow_rate", "delay_time": "T", "order": 3, "target": "Sink",
                         "initialize_steady_state": False}],
             "parameters": {"T": 8.0}, "time": {"start": 0, "stop": 150, "dt": 0.02}}
    r = run("system_dynamics", "simulate", model=model, method="rk4")
    t = np.array(r.outputs["t"])
    out = np.array(r.outputs["variables"]["outflow"])
    assert r.outputs["final"]["Sink"] == pytest.approx(100, rel=1e-3)
    centroid = np.trapezoid(t * out, t) / np.trapezoid(out, t)
    assert centroid == pytest.approx(5 + 8, abs=0.05)


def test_loop_polarity(run):
    sir = run("system_dynamics", "template", template="sir").outputs["model_definition"]
    r = run("system_dynamics", "causal_loop_analysis", model=sir)
    assert r.outputs["n_reinforcing"] == 1 and r.outputs["n_balancing"] == 2
    log = run("system_dynamics", "template", template="logistic").outputs["model_definition"]
    lo = run("system_dynamics", "causal_loop_analysis", model=log).outputs["loops"]
    assert lo[0]["type"] == "reinforcing"  # P0 < K/2
    log["parameters"]["P0"] = 900.0
    hi = run("system_dynamics", "causal_loop_analysis", model=log).outputs["loops"]
    assert hi[0]["type"] == "balancing"  # P0 > K/2
    inv = run("system_dynamics", "template", template="inventory").outputs["model_definition"]
    il = run("system_dynamics", "causal_loop_analysis", model=inv).outputs["loops"]
    assert any(lp["contains_delay"] and lp["type"] == "balancing" for lp in il)


def test_scenarios_and_xmile(run):
    log = run("system_dynamics", "template", template="logistic").outputs["model_definition"]
    sc = run("system_dynamics", "scenario_comparison", model=log, outputs=["net_growth"],
             scenarios=[{"name": "slow", "parameters": {"r": 0.1}}, {"name": "fast", "parameters": {"r": 0.2}}])
    rows = sc.outputs["scenarios"]
    assert rows[1]["net_growth_t_max"] < rows[0]["net_growth_t_max"]
    x = run("system_dynamics", "import_xmile", xml=XMILE)
    sim = x.outputs["simulation"]
    t = np.array(sim["t"])
    assert np.max(np.abs(np.array(sim["variables"]["Population"]) - 100 * np.exp(0.02 * t))) / (100 * np.exp(1)) < 2e-3
    assert x.outputs["renamed_identifiers"]["birth rate"] == "birth_rate"


def test_invalid_inputs(run):
    bad = {"stocks": [{"name": "A", "initial": 1}], "flows": [{"name": "f", "rate": "undefined_thing*A", "target": "A"}]}
    r = run("system_dynamics", "simulate", expect_success=False, model=bad)
    assert r.status.value == "failed"
    loop = {"stocks": [{"name": "A", "initial": 1}], "auxiliaries": [{"name": "x", "expression": "y+1"},
            {"name": "y", "expression": "x*2"}], "flows": [{"name": "f", "rate": "x", "target": "A"}]}
    r = run("system_dynamics", "simulate", expect_success=False, model=loop)
    assert "algebraic loop" in r.errors[0]
    r = run("system_dynamics", "import_xmile", expect_success=False, xml='<!DOCTYPE x [<!ENTITY a "b">]><xmile/>')
    assert r.status.value == "failed"
