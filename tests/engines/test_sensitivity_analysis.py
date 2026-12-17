import numpy as np

PI = float(np.pi)
ISHIGAMI = dict(expression="sin(x1) + 7*sin(x2)^2 + 0.1*x3^4*sin(x1)",
                parameters={"x1": [-PI, PI], "x2": [-PI, PI], "x3": [-PI, PI]})


def test_ishigami_sobol_benchmark(run):
    r = run("sensitivity_analysis", "sobol", n_base=1024, **ISHIGAMI)
    o = r.outputs
    for k, s1, st in [("x1", 0.314, 0.558), ("x2", 0.442, 0.442), ("x3", 0.0, 0.244)]:
        assert abs(o["S1"][k] - s1) < 0.05, (k, o["S1"][k])
        assert abs(o["ST"][k] - st) < 0.05, (k, o["ST"][k])
    assert abs(o["S2"]["x1,x3"] - 0.244) < 0.08
    assert o["ranking_by_ST"][0] == "x1" and o["n_evaluations"] == 1024 * 8
    assert abs(o["interaction"]["x3"] - 0.244) < 0.06


def test_morris_and_fast(run):
    m = run("sensitivity_analysis", "morris", n_trajectories=100, **ISHIGAMI).outputs
    assert m["mu_star"]["x2"] > m["mu_star"]["x3"] * 0.5 and m["sigma"]["x3"] > 0
    lin = run("sensitivity_analysis", "morris", expression="5*a + b", parameters={"a": [0, 1], "b": [0, 1], "c": [0, 1]},
              n_trajectories=20).outputs
    assert abs(lin["mu_star"]["a"] - 5) < 1e-9 and abs(lin["mu_star"]["c"]) < 1e-12
    f = run("sensitivity_analysis", "fast", n_samples=2000, **ISHIGAMI).outputs
    assert abs(f["S1"]["x1"] - 0.314) < 0.06 and abs(f["S1"]["x2"] - 0.442) < 0.06 and f["S1"]["x3"] < 0.05


def test_local_derivative_elasticities(run):
    o = run("sensitivity_analysis", "local_derivative", expression="a*b^2", parameters={"a": [1, 3], "b": [1, 3]},
            nominal={"a": 2, "b": 2}).outputs
    assert abs(o["elasticity"]["a"] - 1) < 1e-6 and abs(o["elasticity"]["b"] - 2) < 1e-6
    assert abs(o["gradient"]["b"] - 8) < 1e-6


def test_engine_model_through_registry(run):
    em = {"engine_id": "numerical", "algorithm_id": "quad", "inputs": {"expression": "x^2", "lower": 0}, "output_path": "value"}
    o = run("sensitivity_analysis", "local_derivative", engine_model=em, parameters={"upper": [1, 2]}).outputs
    assert abs(o["gradient"]["upper"] - 1.5**2) < 1e-5 and abs(o["elasticity"]["upper"] - 3) < 1e-5
    assert o["model"] == "engine numerical.quad"
    mo = run("sensitivity_analysis", "morris", engine_model=em, parameters={"upper": [1, 2]}, n_trajectories=4).outputs
    assert mo["n_evaluations"] == 8


def test_invalid_inputs(run):
    both = run("sensitivity_analysis", "sobol", expect_success=False, expression="a", parameters={"a": [0, 1]},
               engine_model={"engine_id": "numerical", "algorithm_id": "quad", "output_path": "value"})
    assert both.status.value == "failed"
    big = run("sensitivity_analysis", "sobol", expect_success=False, n_base=8192, **ISHIGAMI)
    assert "exceeds the cap" in big.errors[0]
    rec = run("sensitivity_analysis", "local_derivative", expect_success=False, parameters={"a": [0, 1]},
              engine_model={"engine_id": "sensitivity_analysis", "algorithm_id": "sobol", "output_path": "x"})
    assert "recursive" in rec.errors[0]
    bad_path = run("sensitivity_analysis", "local_derivative", expect_success=False, parameters={"upper": [1, 2]},
                   engine_model={"engine_id": "numerical", "algorithm_id": "quad", "inputs": {"expression": "x", "lower": 0},
                                 "output_path": "nope"})
    assert "not found" in bad_path.errors[0]


def test_fast_replicates_use_different_phases(run):
    # ctx.rng() restarts from the request seed on every call; both replicates once drew the same phase
    o = run("sensitivity_analysis", "fast", n_samples=500, seed=3, **ISHIGAMI).outputs
    assert o["S1_replicates"][0] != o["S1_replicates"][1]
    assert o["n_evaluations"] == 2 * 500 * 3
