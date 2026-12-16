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


def test_conditionals_and_lookups(run):
    # dA/dt = 2 while t < 10, else 0  ->  A(20) = 20 (exact under Euler: 40 steps of 0.25 * 2)
    # dB/dt = clamp(t / 10, 0, 1)    ->  B(20) = 5 + 10 = 15 (exact under RK4: linear pieces, kink on the grid)
    model = {"stocks": [{"name": "A", "initial": 0}, {"name": "B", "initial": 0}],
             "flows": [{"name": "fa", "rate": "IF THEN ELSE(t < 10, 2, 0)", "target": "A"},
                       {"name": "fb", "rate": "ramp_up(t)", "target": "B"}],
             "lookups": {"ramp_up": {"x": [0, 10], "y": [0, 1]}},
             "time": {"start": 0, "stop": 20, "dt": 0.25}}
    e = run("system_dynamics", "simulate", model=model, method="euler").outputs
    assert e["final"]["A"] == pytest.approx(20, abs=1e-9)
    k = run("system_dynamics", "simulate", model=model, method="rk4").outputs
    assert k["final"]["B"] == pytest.approx(15, abs=1e-9)
    bad = {**model, "lookups": {"ramp_up": {"x": [0, 0], "y": [0, 1]}}}
    assert run("system_dynamics", "simulate", expect_success=False, model=bad).status.value == "failed"


XMILE_LOGIC = """<?xml version="1.0" encoding="utf-8"?>
<xmile version="1.0" xmlns="http://docs.oasis-open.org/xmile/ns/XMILE/v1.0">
  <header><name>logic</name></header>
  <sim_specs><start>0</start><stop>20</stop><dt>0.25</dt></sim_specs>
  <model><variables>
    <stock name="S"><eqn>0</eqn><inflow>in</inflow></stock>
    <stock name="Q"><eqn>0</eqn><inflow>g</inflow></stock>
    <stock name="R"><eqn>0</eqn><inflow>h</inflow></stock>
    <flow name="in"><eqn>IF TIME &lt; 5 AND NOT TIME &lt; 0 THEN 1 ELSE IF TIME = 100 THEN 99 ELSE 0</eqn></flow>
    <aux name="effect"><eqn>TIME</eqn><gf><xscale min="0" max="10"/><ypts>0,1</ypts></gf></aux>
    <flow name="g"><eqn>effect</eqn></flow>
    <gf name="table"><xpts>0,20</xpts><ypts>2,2</ypts></gf>
    <flow name="h"><eqn>LOOKUP(table, TIME)</eqn></flow>
  </variables></model>
</xmile>"""


def test_xmile_conditionals_and_graphical_functions(run):
    x = run("system_dynamics", "import_xmile", xml=XMILE_LOGIC, method="euler").outputs
    md = x["model_definition"]
    assert set(md["lookups"]) == {"effect_lookup", "table"}
    fin = x["simulation"]["final"]
    # Euler (left Riemann sums, dt = 0.25): S = 20 steps * 0.25 * 1; Q = 0.25 * sum_{k<40} k/40 + 10 = 4.875 + 10; R = 2 * 20
    assert fin["S"] == pytest.approx(5, abs=1e-9)
    assert fin["Q"] == pytest.approx(14.875, abs=1e-9)
    assert fin["R"] == pytest.approx(40, abs=1e-9)
    arr = XMILE_LOGIC.replace("<model>", "<dimensions><dim name='d' size='2'/></dimensions><model>")
    assert run("system_dynamics", "import_xmile", expect_success=False, xml=arr).status.value == "failed"


def test_loop_dominance_logistic_switches_at_inflection(run):
    # births = r P, deaths = r P^2 / K. With this engine's link scores the reinforcing loop's relative score is
    # K / (K + 2 P) and the balancing loop's -2 P / (K + 2 P) (evaluated at the step midpoint), so dominance
    # passes from R to B exactly at P = K / 2, i.e. at t* = ln((K - P0) / P0) / r.
    r, K, P0 = 0.1, 1000.0, 10.0
    model = {"stocks": [{"name": "P", "initial": P0}],
             "flows": [{"name": "births", "rate": "r*P", "target": "P"}, {"name": "deaths", "rate": "r*P^2/K", "source": "P"}],
             "parameters": {"r": r, "K": K}, "time": {"stop": 120, "dt": 0.05}}
    o = run("system_dynamics", "loop_dominance", model=model, method="rk4", n_output_points=5000).outputs
    R = next(lp for lp in o["loops"] if "births" in lp["variables"])
    B = next(lp for lp in o["loops"] if "deaths" in lp["variables"])
    assert R["polarity_over_time"] == "reinforcing" and B["polarity_over_time"] == "balancing"
    t_star = np.log((K - P0) / P0) / r
    first, second = o["dominance_periods"]
    assert first["loop"] == R["id"] and second["loop"] == B["id"]
    assert abs(second["from"] - t_star) <= 0.05 + 1e-9  # one step
    P = np.array(o["stocks"]["P"])
    rel_R = np.array(o["relative_loop_scores"][R["id"]])
    t = np.array(o["t"])
    away = np.abs(t - t_star) > 1.0  # the denominator vanishes at the inflection itself
    assert np.max(np.abs(rel_R[away] - K / (K + 2 * P[away]))) < 2e-3
    none = run("system_dynamics", "loop_dominance", expect_success=False,
               model={**model, "flows": [{"name": "f", "rate": "r", "target": "P"}]})
    assert "no feedback loops" in none.errors[0]


VENSIM = r"""{UTF-8}
Population= INTEG (
	births-deaths,
		100)
	~	people
	~		|

births=
	Population*Birth Rate
	~	people/Year
	~		|

deaths=
	Population * "death-rate"
	~	people/Year
	~		|

Birth Rate=
	0.03
	~	1/Year
	~		|

"death-rate"=
	1e-2
	~	1/Year
	~		|

Tank A= INTEG (
	-transfer,
		50)
	~	litres
	~		|

Tank B= INTEG (
	transfer,
		0)
	~	litres
	~		|

transfer=
	IF THEN ELSE(Time < 10 :AND: Tank A > 0, 2, 0)
	~	litres/Year
	~		|

ramp effect= WITH LOOKUP (
	Time,
		([(0,0)-(20,1)],(0,0),(10,1),(20,1)))
	~
	~		|

gain table(
	[(0,0)-(10,10)],(0,0),(10,5))
	~
	~		|

Accum= INTEG (
	ramp effect + gain table(2),
		0)
	~
	~		|

shipments=
	DELAY3(orders, lead time)
	~
	~		|

orders=
	5 + STEP(5, 2)
	~
	~		|

lead time=
	3
	~
	~		|

Delivered= INTEG (
	shipments,
		0)
	~
	~		|

********************************************************
	.Control
********************************************************~
		Simulation Control Parameters
	|

FINAL TIME  = 20
	~	Year
	~	The final time for the simulation.
	|

INITIAL TIME  = 0
	~	Year
	~	The initial time for the simulation.
	|

SAVEPER  =
        TIME STEP
	~	Year [0,?]
	~	The frequency with which output is stored.
	|

TIME STEP  = 0.125
	~	Year [0,?]
	~	The time step for the simulation.
	|

\\\---/// Sketch information - do not modify anything except names
V300  Do not put anything below this section - it will be ignored
*View 1
$192-192-192,0,Times New Roman|12||0-0-0|0-0-0|0-0-255|-1--1--1|-1--1--1|96,96,100,0
"""


def test_vensim_import_against_closed_forms(run):
    o = run("system_dynamics", "import_vensim", mdl=VENSIM, method="euler").outputs
    md, fin = o["model_definition"], o["simulation"]["final"]
    flows = {f["name"]: f for f in md["flows"]}
    assert flows["transfer"]["source"] == "tank_a" and flows["transfer"]["target"] == "tank_b"  # conserved flow kept
    assert flows["births"]["target"] == "population" and flows["deaths"]["source"] == "population"
    assert o["renamed_identifiers"]['"death-rate"'] == "death_rate"
    # Euler with dt = 0.125 over 20 years (160 steps):
    assert fin["population"] == pytest.approx(100 * (1 + 0.02 * 0.125) ** 160, rel=1e-12)
    assert fin["tank_a"] == pytest.approx(30, abs=1e-9) and fin["tank_b"] == pytest.approx(20, abs=1e-9)
    # ramp lookup t/10 then 1 (left Riemann sum 4.9375 + 10) plus gain_table(2) = 1 for 20 years
    assert fin["accum"] == pytest.approx(34.9375, abs=1e-9)
    # DELAY3: 5/yr in steady state, +5/yr from t = 2; after 18 years about 5 * 3 is still in transit
    assert fin["delivered"] == pytest.approx(175, abs=1e-3)


@pytest.mark.parametrize("bad, why", [
    ("x[region]= INTEG(1, 0) ~~|", "subscript"),
    ("x= INTEG(SMOOTH(y, 2), 0) ~~|\ny= 1 ~~|", "SMOOTH"),
    ("x= INTEG(unknown thing, 0) ~~|", "unknown"),
    (":MACRO: f(a)\nf = a ~~|\n:END OF MACRO:", "macro"),
    ("y = 2 ~~|", "no stocks"),
])
def test_vensim_import_rejects_unsupported(run, bad, why):
    r = run("system_dynamics", "import_vensim", expect_success=False, mdl=bad)
    assert r.status.value == "failed" and why.lower() in r.errors[0].lower(), r.errors
