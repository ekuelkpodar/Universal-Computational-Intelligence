from ucip.engines.experimentation import fractional_factorial, get_path

E = "experimentation"
LIN = "3 + 2*A - 1.5*B + 0.5*A*B"


def _exp(**kw):
    base = {"name": "linear response", "engine_id": E, "algorithm_id": "response_surface",
            "factors": {"values.A": [-1, 1], "values.B": [-1, 1]}, "fixed_parameters": {"expression": LIN},
            "metrics": ["outputs.y"], "design": "factorial", "seed": 11}
    base.update(kw)
    return base


def test_benchmark_factorial_effects_known_linear_response(run):
    o = run(E, "run_experiment", experiment=_exp(), include_git=False).outputs
    eff = o["effects"]["outputs.y"]
    assert abs(eff["main_effects"]["values.A"]["effect_high_minus_low"] - 4.0) < 1e-12
    assert abs(eff["main_effects"]["values.B"]["effect_high_minus_low"] + 3.0) < 1e-12
    assert abs(eff["interaction_effects"]["values.A:values.B"] - 1.0) < 1e-12
    assert o["n_runs"] == 4 and o["reproducibility"]["identical"]
    # with noise and repetitions: ANOVA with interaction, CIs cover the true cell means
    o = run(E, "run_experiment", experiment=_exp(repetitions=8, fixed_parameters={"expression": LIN, "noise_std": 0.2}),
            include_git=False).outputs
    eff = o["effects"]["outputs.y"]
    assert abs(eff["main_effects"]["values.A"]["effect_high_minus_low"] - 4.0) < 0.3
    terms = {a["term"]: a for a in eff["anova"]}
    assert terms["values.A"]["p_value"] < 1e-6 and terms["values.A:values.B"]["p_value"] < 1e-3
    truth = {(-1, -1): 3 - 2 + 1.5 + 0.5, (1, 1): 3 + 2 - 1.5 + 0.5}
    for s in o["summary"]:
        key = (s["values.A"], s["values.B"])
        if key in truth:
            assert s["outputs.y"]["ci_low"] - 0.05 < truth[key] < s["outputs.y"]["ci_high"] + 0.05


def test_benchmark_reproducible_rerun(run):
    ex = _exp(repetitions=3, fixed_parameters={"expression": LIN, "noise_std": 1.0})
    a = run(E, "run_experiment", experiment=ex, report=False).outputs
    b = run(E, "run_experiment", experiment=ex, report=False).outputs
    assert a["experiment_hash"] == b["experiment_hash"]
    assert [r["outputs.y"] for r in a["runs"]] == [r["outputs.y"] for r in b["runs"]]
    c = run(E, "run_experiment", experiment={**ex, "seed": 12}, report=False).outputs
    assert c["experiment_hash"] != a["experiment_hash"]
    r = run(E, "reproducibility_check", target_engine_id=E, target_algorithm_id="response_surface",
            inputs={"expression": "A", "values": {"A": 1.0}, "noise_std": 1.0}).outputs
    assert r["identical"] and r["seed_sensitive"]


def test_fractional_factorial_alias_structure(run):
    X, info = fractional_factorial(list("ABCD"), {"D": "A*B*C"})
    assert X.shape == (8, 4) and info["resolution"] == 4
    assert "C*D" in info["two_factor_interaction_aliases"]["A*B"]
    X, info = fractional_factorial(list("ABCDE"), {"D": "A*B", "E": "A*C"})
    assert X.shape == (8, 5) and info["resolution"] == 3
    assert info["main_effect_aliases_up_to_2fi"]["A"] == ["B*D", "C*E"]  # I = ABD = ACE = BCDE
    d = run(E, "design_experiment", factors={k: [-1, 1] for k in "ABCD"}, design="fractional_factorial",
            generators={"D": "A*B*C"})
    assert d.outputs["n_configurations"] == 8 and d.validation.state.value == "passed"
    ex = _exp(factors={f"values.{k}": [-1, 1] for k in "ABCD"}, fixed_parameters={"expression": "10 + 3*A + 2*B - C"})
    o = run(E, "run_experiment", experiment=ex, design="fractional_factorial",
            generators={"values.D": "values.A*values.B*values.C"}, report=False).outputs
    me = o["effects"]["outputs.y"]["main_effects"]
    assert [round(me[f"values.{k}"]["effect_high_minus_low"], 12) for k in "ABCD"] == [6, 4, -2, 0]


def test_numerical_engine_targets(run):
    ex = {"name": "convergence", "engine_id": "numerical", "algorithm_id": "convergence_study",
          "factors": {"scheme": ["euler", "rk2", "rk4"]},
          "fixed_parameters": {"equations": {"y": "-y"}, "initial_conditions": {"y": 1}, "t_span": [0, 1]},
          "metrics": ["outputs.observed_order"], "design": "factorial"}
    o = run(E, "run_experiment", experiment=ex, include_git=False).outputs
    orders = [s["outputs.observed_order"]["mean"] for s in o["summary"]]
    assert [round(v) for v in orders] == [1, 2, 4]
    assert "## Environment" in o["report_markdown"] and "numerical.convergence_study" in o["report_markdown"]
    ex = {"name": "quad sweep", "engine_id": "numerical", "algorithm_id": "quad", "factors": {"upper": [1, 2, 3]},
          "fixed_parameters": {"expression": "x^2", "lower": 0}, "metrics": ["outputs.value", "outputs.nope"], "design": "sweep"}
    r = run(E, "run_experiment", experiment=ex, report=False)
    assert [round(s["outputs.value"]["mean"], 9) for s in r.outputs["summary"]] == [round(u**3 / 3, 9) for u in (1, 2, 3)]
    assert any("outputs.nope" in w for w in r.warnings)


def test_space_filling_designs_and_sensitivity(run):
    ex = _exp(factors={"values.A": [0, 1], "values.B": [0, 1]}, fixed_parameters={"expression": "5*A + 0.1*B"})
    o = run(E, "run_experiment", experiment=ex, design="latin_hypercube", n_samples=24, report=False).outputs
    s = o["global_sensitivity"]["outputs.y"]
    assert s["r_squared"] > 0.999 and abs(s["spearman"]["values.A"]) > 0.95
    d = run(E, "design_experiment", factors={"a": [0, 1], "b": [10, 20]}, design="sobol", n_samples=16).outputs
    assert all(0 <= c["a"] <= 1 and 10 <= c["b"] <= 20 for c in d["configurations"])


def test_paired_comparison_and_analyze(run):
    ex = _exp(repetitions=8, fixed_parameters={"expression": LIN, "noise_std": 0.5})
    o = run(E, "run_experiment", experiment=ex, baseline_index=0, report=False).outputs
    comps = {c["config"]: c for c in o["comparisons"]}
    assert all(c["n_pairs"] == 8 for c in comps.values())
    assert comps[1]["p_holm"] < 0.05  # A: -1 -> 1 at B=-1 shifts the mean by 3 with common random numbers
    rows = [{"A": a, "B": b, "y": 3 + 2 * a - 1.5 * b} for a in (-1, 1) for b in (-1, 1) for _ in range(2)]
    a = run(E, "analyze_factorial", rows=rows, factors=["A", "B"], responses=["y"]).outputs
    assert abs(a["effects"]["y"]["main_effects"]["A"]["effect_high_minus_low"] - 4) < 1e-12


def test_hyperparameter_search(run):
    common = dict(target_engine_id=E, target_algorithm_id="response_surface", fixed_inputs={"expression": "(A - 0.3)^2 + (B + 1)^2"},
                  search_space={"values.A": {"low": -2, "high": 2}, "values.B": {"low": -2, "high": 2}},
                  objective="outputs.y", n_trials=25)
    g = run(E, "hyperparameter_search", method="gp_ei", **common).outputs
    assert g["best_objective"] < 1e-2 and abs(g["best_params"]["values.A"] - 0.3) < 0.1
    r = run(E, "hyperparameter_search", method="random", **common).outputs
    assert r["best_objective"] >= 0 and r["best_so_far"] == sorted(r["best_so_far"], reverse=True)
    g2 = run(E, "hyperparameter_search", method="gp_ei", **common).outputs
    assert g2["best_params"] == g["best_params"]  # seeded
    run(E, "hyperparameter_search", expect_success=False, method="gp_ei",
        **{**common, "search_space": {"values.A": {"choices": [1, 2]}}})


def test_invalid_inputs(run):
    run(E, "run_experiment", expect_success=False, experiment=_exp(metrics=[]))
    r = run(E, "run_experiment", expect_success=False, experiment=_exp(algorithm_id="run_experiment"))
    assert "recursive" in r.errors[0]
    run(E, "run_experiment", expect_success=False, experiment=_exp(factors={f"values.{k}": [1, 2, 3] for k in "ABCDEFG"}))
    run(E, "run_experiment", expect_success=False, experiment=_exp(engine_id="nonexistent"))
    run(E, "response_surface", expect_success=False, expression="__import__('os')", values={"A": 1})
    run(E, "design_experiment", expect_success=False, factors={"A": [1, 0]}, design="latin_hypercube")
    assert get_path({"a": [{"b": 2}]}, "a.0.b") == 2


def test_child_runs_that_fail_their_own_validation_are_left_out(run):
    """x^2 integrated to infinity diverges: quad reports quadpack_converged=false and fails validation, while its
    'value' is a meaningless finite number (-0.33). The experiment used to aggregate that number as a result."""
    ex = {"name": "quad sweep", "engine_id": "numerical", "algorithm_id": "quad",
          "factors": {"upper": [float("inf"), 2, 3]}, "fixed_parameters": {"expression": "x^2", "lower": 0},
          "metrics": ["outputs.value"], "design": "sweep"}
    r = run("experimentation", "run_experiment", experiment=ex, report=False)
    o = r.outputs
    assert o["n_failed_validation"] == 1
    assert o["invalid_runs"] == [{"config": 0, "repetition": 0, "failed_checks": ["quadpack_converged"]}]
    assert o["summary"][0]["outputs.value"]["n"] == 0
    assert abs(o["summary"][1]["outputs.value"]["mean"] - 8 / 3) < 1e-9
    assert o["runs"][0]["validation"] == "failed" and o["runs"][0]["outputs.value"] is None
    assert any("failed their own validation (quadpack_converged)" in w for w in r.warnings)
    kept = run("experimentation", "run_experiment", experiment=ex, report=False, exclude_failed_validation=False)
    assert kept.outputs["summary"][0]["outputs.value"]["n"] == 1
    assert any("INCLUDED in the summaries" in w for w in kept.warnings)
