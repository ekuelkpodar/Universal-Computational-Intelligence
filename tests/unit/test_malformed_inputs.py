"""Malformed inputs found by fuzzing recorded inputs must fail as input validation, not as internal errors.

Each case was an internal exception before (IndexError, ZeroDivisionError, StopIteration, OverflowError,
KeyError, or a NumPy shape/ragged-array ValueError), or a run that did not finish.
"""

import pytest
from ucip.core.registry import get_registry
from ucip.core.schemas import EngineRequest

NAN = float("nan")
DID = {"unit": [1, 1, 2, 2], "time": [0, 1, 0, 1], "y": [1.0, 2.0, 1.5, 3.0], "treated": [0, 0, 1, 1]}

MESSAGES = ["non-empty A x S x S", "actions with no outcomes", "payoffs must have shape", "rectangular numeric array",
            "must not be empty", "no variables", "b has 2 entries for 3", "series must have equal length",
            "columns must have equal length", "rows of equal length", "undefined for the given values",
            "not a usable node identifier"]

CASES = [
    ("decision", "pomdp", dict(transitions=[], observations=[], rewards=[])),
    ("decision", "risk_sensitive", dict(outcomes={"safe": [1.0, 2.0], "risky": []})),
    ("game_theory", "n_player_pure_nash", dict(payoffs=[])),
    ("game_theory", "n_player_pure_nash", dict(payoffs=[[[1, 2], [3]], [[1, 2], [3, 4]]])),
    ("information_theory", "entropy", dict(probabilities=[])),
    ("optimization", "linear_program", dict(c=[], A_ub=[[1, 1]], b_ub=[1])),
    ("numerical", "linear_solve", dict(A=[[2, 0, 0], [0, 2, 0], [0, 0, 2]], b=[1, 2])),
    ("forecasting", "var", dict(series={"a": [float(i % 7) for i in range(40)], "b": [float(i % 5) for i in range(39)]})),
    ("causal", "estimate_did", dict(data={**DID, "y": [1.0, 2.0, 1.5]}, treatment_start=1)),
    ("anomaly_detection", "distribution_drift", dict(reference=[[1, 2], [3]], current=[[1, 2], [3, 4]])),
    ("system_dynamics", "simulate", dict(model={"stocks": [{"name": "P", "initial": 10}],
                                                "flows": [{"name": "g", "rate": "r*P*(1 - P/K)", "target": "P"}],
                                                "parameters": {"r": 0.1, "K": 0}, "time": {"stop": 5, "dt": 0.5}})),
    ("resilience", "redundancy_analysis", dict(graph={"edges": [[NAN, 1], [1, 2], [2, 0]]})),
]


@pytest.mark.parametrize("case", range(len(CASES)), ids=[f"{c[1]}-{i}" for i, c in enumerate(CASES)])
def test_malformed_input_is_a_validation_error(case):
    engine, algo, inputs = CASES[case]
    r = get_registry().get(engine).execute(EngineRequest(engine_id=engine, algorithm_id=algo, inputs=inputs, seed=0))
    assert r.status.value == "failed"
    assert r.errors[0].startswith("InputValidationError") and MESSAGES[case] in r.errors[0], r.errors


def test_blowing_up_ode_in_assimilation_fails_fast():
    import time
    inputs = dict(equations={"N": "r*N*(1 - N/K)"}, state_vars=["N"], parameters={"r": 0.5, "K": 0.0},
                  x0=[1.0], x0_std=0.1, t_obs=[0.5, 1.0, 1.5], observations={"N": [1.2, 1.4, 1.6]}, obs_std=0.1)
    e = get_registry().get("data_assimilation")
    t0 = time.perf_counter()
    r = e.execute(EngineRequest(engine_id="data_assimilation", algorithm_id="ode_sequential_assimilation",
                                inputs=inputs, seed=0))
    assert r.status.value == "failed" and "right-hand side is not finite" in r.errors[0], r.errors
    assert time.perf_counter() - t0 < 20
