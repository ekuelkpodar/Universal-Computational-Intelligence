"""Acceptance tests for the system-dynamics engine: mass balance and delay semantics under timestep refinement.

No published reference model's data is available offline, so the references are analytic stock-flow models
(first-order material delay with a constant inflow) whose continuous and discrete (Euler) solutions are exact.
"""

import numpy as np
import pytest

U, TAU, STOP = 10.0, 4.0, 20.0


def _delay1(dt: float) -> dict:
    """Constant inflow U from a cloud into a first-order material delay (time TAU) draining into Sink."""
    return {"stocks": [{"name": "Sink", "initial": 0}],
            "delays": [{"name": "out", "input": "u", "delay_time": "T", "order": 1, "target": "Sink",
                        "initialize_steady_state": False}],
            "parameters": {"u": U, "T": TAU}, "time": {"start": 0, "stop": STOP, "dt": dt}}


def _euler_discrete(dt: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euler recurrence: s_{k+1} = s_k (1 - h/T) + u h  =>  s_k = u T (1 - (1 - h/T)^k); Sink_{k+1} = Sink_k + h s_k / T."""
    k = np.arange(n + 1)
    s = U * TAU * (1 - (1 - dt / TAU) ** k)
    sink = np.concatenate([[0.0], np.cumsum(dt * s[:-1] / TAU)])
    return s / TAU, sink


@pytest.mark.acceptance(engine="system_dynamics", kind="reference",
                        reference="first-order delay with constant inflow: out(t)=u(1-e^{-t/T}), Sink=u t - u T (1-e^{-t/T}); "
                                  "exact Euler recurrence; convergence order 1 (Euler) and 4 (RK4) under dt halving; "
                                  "mass balance u t = T*out + Sink")
def test_first_order_delay_exact_solution_and_refinement(run):
    errs = {"euler": [], "rk4": []}
    dts = [0.5, 0.25, 0.125]
    for method in errs:
        for dt in dts:
            o = run("system_dynamics", "simulate", model=_delay1(dt), method=method).outputs
            t = np.asarray(o["t"])
            out = np.asarray(o["variables"]["out"])
            sink = np.asarray(o["variables"]["Sink"])
            assert t[-1] == pytest.approx(STOP)
            # Mass balance: cumulative inflow = material in transit (T * outflow for a first-order delay) + delivered.
            np.testing.assert_allclose(U * t, TAU * out + sink, atol=1e-9 * U * STOP)
            if method == "euler":
                d_out, d_sink = _euler_discrete(dt, len(t) - 1)
                np.testing.assert_allclose(out, d_out, atol=1e-10)
                np.testing.assert_allclose(sink, d_sink, atol=1e-9)
            exact = U * t - U * TAU * (1 - np.exp(-t / TAU))
            errs[method].append(float(np.max(np.abs(sink - exact))))
    e, r = np.array(errs["euler"]), np.array(errs["rk4"])
    # Halving dt divides the global error by ~2 for Euler (order 1) and ~16 for RK4 (order 4); bands allow the
    # asymptotic regime not being fully reached at dt = T/8.
    assert np.all((e[:-1] / e[1:] > 1.8) & (e[:-1] / e[1:] < 2.2)), e
    assert np.all((r[:-1] / r[1:] > 12) & (r[:-1] / r[1:] < 20)), r
    assert r[-1] < 1e-6


@pytest.mark.acceptance(engine="system_dynamics", kind="metamorphic",
                        reference="closed stock -> DELAY3 -> stock chain conserves total material at every dt and method; "
                                  "steady-state initialisation adds exactly input(t0)*T in transit; constant input with "
                                  "steady-state init gives output == input for all t")
def test_third_order_delay_mass_balance_and_steady_state_semantics(run):
    finals = []
    for dt in (0.5, 0.25, 0.125):
        for method in ("euler", "rk4"):
            for steady in (False, True):
                model = {"stocks": [{"name": "A", "initial": 100}, {"name": "B", "initial": 0}],
                         "delays": [{"name": "d", "input": "A/5", "delay_time": "T", "order": 3, "source": "A",
                                     "target": "B", "initialize_steady_state": steady}],
                         "parameters": {"T": 6.0}, "time": {"stop": 150, "dt": dt}}
                r = run("system_dynamics", "simulate", model=model, method=method)
                o = r.outputs
                assert o["conservation_drift"] < 1e-9
                assert {c["name"]: c["passed"] for c in r.validation.checks}["closed_system_conserves_material"]
                # Without steady-state init the pipeline starts empty; with it each of the 3 stages holds
                # input(t0) * T / 3, i.e. (100/5) * 6 = 120 in total. By t = 150 (30 drain time constants of A, 25 delay
                # times) all material sits in B, so B_final = 100 + initial in-transit material.
                in_transit0 = 120.0 if steady else 0.0
                assert o["final"]["B"] == pytest.approx(100 + in_transit0, abs=1e-6)
                if not steady and method == "rk4":
                    t = np.asarray(o["t"])
                    finals.append(float(np.asarray(o["variables"]["B"])[np.argmin(np.abs(t - 10.0))]))
    # Refinement consistency: successive RK4 values of B(10) agree ever more closely.
    d = np.abs(np.diff(finals))
    assert d[1] < d[0] and d[1] < 1e-4

    const = {"stocks": [{"name": "Sink", "initial": 0}],
             "delays": [{"name": "out", "input": "u", "delay_time": "T", "order": 3, "target": "Sink"}],
             "parameters": {"u": 7.0, "T": 9.0}, "time": {"stop": 40, "dt": 0.25}}
    o = run("system_dynamics", "simulate", model=const, method="rk4").outputs
    np.testing.assert_allclose(o["variables"]["out"], 7.0, atol=1e-12)


@pytest.mark.acceptance(engine="system_dynamics", kind="edge",
                        reference="non-negative stock clamp breaks mass balance and must be flagged; empty horizon rejected")
def test_non_negative_clamp_is_flagged_and_empty_horizon_rejected(run):
    model = {"stocks": [{"name": "A", "initial": 10, "non_negative": True}, {"name": "B", "initial": 0}],
             "flows": [{"name": "f", "rate": "3", "source": "A", "target": "B"}], "time": {"stop": 10, "dt": 0.5}}
    r = run("system_dynamics", "simulate", model=model, method="euler")
    assert r.outputs["final"]["A"] == 0.0
    # The clamp stops A at zero but the constant flow keeps filling B (30 delivered from 10 available): the
    # engine must report the 20-unit drift as a failed (warning-severity) conservation check.
    chk = {c["name"]: c for c in r.validation.checks}["closed_system_conserves_material"]
    assert chk["passed"] is False and chk["severity"] == "warning"
    assert chk["detail"] == pytest.approx(20.0)
    assert r.validation.state.value == "warning"

    bad = dict(model, time={"start": 5, "stop": 5, "dt": 1})
    r = run("system_dynamics", "simulate", expect_success=False, model=bad)
    assert r.status.value == "failed" and any("time.stop must exceed time.start" in e for e in r.errors)


@pytest.mark.acceptance(engine="system_dynamics", kind="edge",
                        reference="TimeSpec contract: a fixed-step trajectory never ends silently before time.stop; a dt "
                                  "that does not divide the horizon is refused with a corrective message")
def test_dt_not_dividing_horizon_is_refused(run):
    model = _delay1(0.3)
    model["time"]["stop"] = 1.0
    r = run("system_dynamics", "simulate", expect_success=False, model=model, method="euler")
    assert r.status.value == "failed" and any("does not divide" in e for e in r.errors), r.errors
    model["time"]["dt"] = 0.25  # divides 1.0: reaches stop exactly
    ok = run("system_dynamics", "simulate", model=model, method="euler")
    assert ok.outputs["t"][-1] == pytest.approx(1.0)
    model["time"].update(stop=0.9, dt=0.3)  # 0.9 / 0.3 = 2.9999999999999996 in floats: accepted as 3 steps
    assert run("system_dynamics", "simulate", model=model, method="euler").outputs["t"][-1] == pytest.approx(0.9)


@pytest.mark.acceptance(engine="system_dynamics", kind="edge",
                        reference="closed A -> B model: the material the non_negative rule creates must equal the "
                                  "conservation drift exactly (Euler and RK4). Open A -> cloud model, Euler dt 0.5, flow 3: "
                                  "A reaches 1.0 at step 6, the step to -0.5 is clamped (+0.5) and 13 steps of 1.5 are "
                                  "suppressed (+19.5): 20 units, the flow's 30 minus the 10 available")
def test_non_negative_material_created_is_accounted(run):
    closed = {"stocks": [{"name": "A", "initial": 10, "non_negative": True}, {"name": "B", "initial": 0}],
              "flows": [{"name": "f", "rate": "3 + 0.1*B", "source": "A", "target": "B"}],
              "time": {"stop": 10, "dt": 0.5}}
    for method in ("euler", "rk4"):
        o = run("system_dynamics", "simulate", model=closed, method=method).outputs
        made = o["non_negative_material_created"]
        assert made["tracked"] and made["total"] > 0
        assert made["total"] == pytest.approx(o["conservation_drift"], rel=1e-12), method
    opened = {"stocks": [{"name": "A", "initial": 10, "non_negative": True}],
              "flows": [{"name": "f", "rate": "3", "source": "A", "target": None}], "time": {"stop": 10, "dt": 0.5}}
    r = run("system_dynamics", "simulate", model=opened, method="euler")
    made = r.outputs["non_negative_material_created"]
    assert "conservation_drift" not in r.outputs  # an open system has no mass-balance check to fall back on
    assert made["added_by_clamp"] == pytest.approx(0.5) and made["suppressed_outflow"] == pytest.approx(19.5)
    assert made["total"] == pytest.approx(20.0) and made["per_stock"] == {"A": pytest.approx(20.0)}
    assert made["steps_active"] == 14
    assert any("added 20 units of material" in w for w in r.warnings)
    adaptive = run("system_dynamics", "simulate", model=opened, method="rk45").outputs
    assert adaptive["non_negative_material_created"]["tracked"] is False
    quiet = run("system_dynamics", "simulate", model=dict(opened, time={"stop": 2, "dt": 0.5}), method="euler")
    assert quiet.outputs["non_negative_material_created"]["total"] == 0.0
    assert not any("non_negative rule" in w for w in quiet.warnings)
