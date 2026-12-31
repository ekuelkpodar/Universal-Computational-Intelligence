"""Non-finite numbers in inputs are rejected up front unless a field gives them a meaning.

A fuzz run over recorded inputs of 440 algorithms found NaN/inf parameters surfacing as internal library errors
(ValueError, OverflowError, LinAlgError), runs that never finished (an infinite time span), and runs that
"succeeded" with non-finite results. Inputs and nested Specs now refuse NaN/inf; observation data (``Obs``)
and improper-integral limits opt in, and the algorithms check those themselves.
"""

import typing

import pydantic
import pytest
from ucip.core.registry import get_registry
from ucip.core.schemas import EngineRequest


def _execute(engine, algo, **inputs):
    return get_registry().get(engine).execute(EngineRequest(engine_id=engine, algorithm_id=algo, inputs=inputs, seed=0))


def _nested_models(tp, seen):
    if isinstance(tp, type) and issubclass(tp, pydantic.BaseModel):
        if tp in seen:
            return
        seen.add(tp)
        for f in tp.model_fields.values():
            _nested_models(f.annotation, seen)
        return
    for a in typing.get_args(tp):
        _nested_models(a, seen)


def test_every_input_model_and_nested_spec_rejects_non_finite_floats():
    reg = get_registry()
    seen: set = set()
    for eng in reg.engines():
        for spec in eng._algorithms.values():
            _nested_models(spec.input_model, seen)
    assert len(seen) > 400
    lax = sorted(m.__qualname__ for m in seen if m.model_config.get("allow_inf_nan", True))
    assert lax == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_parameters_are_validation_errors(bad):
    r = _execute("numerical", "ode_solve", equations={"y": "-k*y"}, parameters={"k": 1.0},
                 initial_conditions={"y": 1.0}, t_span=[0.0, bad])
    assert r.status.value == "failed" and r.errors[0].startswith("InputValidationError")
    r = _execute("signal_processing", "spectrum", signal=[1.0, 2.0, 3.0, 4.0, 5.0], sampling_rate=bad)
    assert r.status.value == "failed" and r.errors[0].startswith("InputValidationError")


def test_improper_integral_limits_still_accept_infinity_but_not_nan():
    r = _execute("numerical", "quad", expression="exp(-x)", lower=0, upper=float("inf"))
    assert r.status.value == "succeeded" and abs(r.outputs["value"] - 1) < 1e-8
    r = _execute("numerical", "quad", expression="exp(-x)", lower=0, upper=float("nan"))
    assert r.status.value == "failed" and "integration limits" in r.errors[0]


def test_observation_data_keeps_its_missing_value_semantics():
    # NaN marks a gap in Lomb-Scargle data and is skipped, as documented on the field
    t = [0.1 * i for i in range(40)]
    v = [float(i % 5) for i in range(40)]
    v[7] = float("nan")
    r = _execute("signal_processing", "lomb_scargle", times=t, values=v)
    assert r.status.value == "succeeded", r.errors


def test_division_by_zero_after_substitution_is_a_validation_error():
    model = {"stocks": [{"name": "P", "initial": 10}],
             "flows": [{"name": "g", "rate": "r*P*(1 - P/K)", "source": None, "target": "P"}],
             "parameters": {"r": 0.1, "K": 0}, "time": {"stop": 5, "dt": 0.5}}
    r = _execute("system_dynamics", "simulate", model=model)
    assert r.status.value == "failed" and "undefined for the given values" in r.errors[0], r.errors


@pytest.mark.parametrize("expr,lower", [("1/x", 1), ("sin(x)", 0), ("x^2", 0)])
def test_divergent_improper_integrals_are_not_reported_as_converged(expr, lower):
    # QUADPACK returns a finite number for these (352.9 for 1/x on [1, inf)); its non-convergence used to go
    # only to stderr as a Python warning while the result validated with a warning-level check
    r = _execute("numerical", "quad", expression=expr, lower=lower, upper=float("inf"))
    assert r.outputs["quadpack_converged"] is False and r.validation.state.value == "failed"
    assert any("QUADPACK did not converge" in w for w in r.warnings)
    ok = _execute("numerical", "quad", expression="exp(-x)", lower=0, upper=float("inf"))
    assert ok.outputs["quadpack_converged"] is True and ok.validation.state.value == "passed"
