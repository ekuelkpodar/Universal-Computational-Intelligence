"""Engine 40 benchmarks: POM/ABC parameter recovery and Pareto ranking."""


def test_pom_abc_recovers_logistic_parameters(run):
    import numpy as np
    from scipy.integrate import solve_ivp

    r, K = 0.8, 100.0
    t = np.linspace(0, 15, 400)
    sol = solve_ivp(lambda _t, y: r * y * (1 - y / K), (0, 15), [5.0], t_eval=t, rtol=1e-9)
    N = sol.y[0]
    patterns = [
        {"name": "carrying_capacity", "variable": "N", "statistic": "final", "observed": float(N[-1]), "tolerance": 3.0},
        {"name": "half_saturation_time", "variable": "N", "statistic": "value_at", "at_time": 3.68, "observed": float(np.interp(3.68, t, N)), "tolerance": 5.0},
        {"name": "mean_level", "variable": "N", "statistic": "mean", "observed": float(N.mean()), "tolerance": 3.0},
    ]
    res = run("autonomous_research", "pattern_oriented_modeling", seed=1,
              equations={"N": "r*N*(1 - N/K)"}, initial_conditions={"N": 5.0}, t_span=[0, 15],
              priors={"r": {"low": 0.1, "high": 2.0}, "K": {"low": 50, "high": 150}}, patterns=patterns,
              n_samples=1500, n_points=400, accept_quantile=0.03)
    o = res.outputs
    post = o["abc_posterior"]
    assert post["r"]["q025"] <= r <= post["r"]["q975"]
    assert post["K"]["q025"] <= K <= post["K"]["q975"]
    assert abs(post["K"]["mean"] - K) < 5
    assert o["n_joint_accepted"] > 0
    assert post["K"]["contraction"] > 0.5
    # reproducible with the same seed
    res2 = run("autonomous_research", "pattern_oriented_modeling", seed=1,
               equations={"N": "r*N*(1 - N/K)"}, initial_conditions={"N": 5.0}, t_span=[0, 15],
               priors={"r": {"low": 0.1, "high": 2.0}, "K": {"low": 50, "high": 150}}, patterns=patterns,
               n_samples=1500, n_points=400, accept_quantile=0.03)
    assert res2.outputs["abc_posterior"] == post


def test_rank_candidates_pareto(run):
    cands = [{"name": "a", "error": 1.0, "complexity": 1}, {"name": "b", "error": 0.5, "complexity": 3},
             {"name": "c", "error": 0.6, "complexity": 5}, {"name": "d", "error": 0.1, "complexity": 10},
             {"name": "e", "error": 0.45, "complexity": 4}]
    o = run("autonomous_research", "rank_candidates", candidates=cands).outputs
    assert set(o["pareto_front"]) == {"a", "b", "e", "d"}
    assert "c" not in o["pareto_front"]
    assert o["knee_candidate"] in o["pareto_front"]


def test_research_plan(run):
    prof = {"n_rows": 500, "n_columns": 4, "modality_hints": ["time_series"], "columns": []}
    o = run("autonomous_research", "research_plan", profile=prof, objective="forecast").outputs
    assert o["objective"] == "forecast"
    assert isinstance(o["steps"], list)
