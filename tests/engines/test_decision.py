import numpy as np


def test_topsis_hand_computed_benchmark(run):
    # X = [[3,0],[4,4],[0,3]], w = (0.6, 0.4), both benefit. Column norms are 5 and 5, so
    # V = [[.36,0],[.48,.32],[0,.24]], ideal = (.48,.32), anti-ideal = (0,0).
    # A1: d+ = sqrt(.0144+.1024) = .341760, d- = .36 -> C = .512996
    # A2: d+ = 0 -> C = 1
    # A3: d+ = sqrt(.2304+.0064) = .486621, d- = .24 -> C = .330296
    r = run("decision", "mcda_rank", matrix=[[3, 0], [4, 4], [0, 3]], weights=[0.6, 0.4], method="topsis")
    assert np.allclose(r.outputs["scores"], [0.512996, 1.0, 0.330296], atol=1e-6)
    assert r.outputs["ranking"] == ["A2", "A1", "A3"]
    assert r.outputs["pymcdm_cross_check_max_abs_diff"] < 1e-12
    assert set(r.outputs["decision_frame"]) >= {"objectives", "constraints", "assumptions", "tradeoffs"}


def test_topsis_cost_criterion_matches_pymcdm(run):
    m = [[250, 16, 12, 5], [200, 16, 8, 3], [300, 32, 16, 4], [275, 32, 8, 4], [225, 16, 16, 2]]
    r = run("decision", "mcda_rank", matrix=m, criteria_types=["cost", "benefit", "benefit", "benefit"], method="topsis")
    assert r.validation.state.value == "passed"
    assert r.outputs["recommended"] == "A3"


def test_other_mcda_methods(run):
    m = [[3, 0], [4, 4], [0, 3]]
    for meth in ["weighted_sum", "vikor", "promethee_ii"]:
        r = run("decision", "mcda_rank", matrix=m, weights=[0.6, 0.4], method=meth)
        assert r.outputs["recommended"] == "A2", meth  # A2 dominates
    ws = run("decision", "mcda_rank", matrix=m, weights=[0.6, 0.4], method="weighted_sum")
    assert np.allclose(ws.outputs["scores"], [0.45, 1.0, 0.3])  # min-max normalised by hand


def test_ahp_consistent_matrix_cr_zero(run):
    w = np.array([0.5, 0.3, 0.2])
    M = (w[:, None] / w[None, :]).tolist()
    r = run("decision", "ahp", criteria_matrix=M)
    assert abs(r.outputs["consistency_ratio"]) < 1e-10 and abs(r.outputs["lambda_max"] - 3) < 1e-10
    assert np.allclose(r.outputs["criteria_weights"], w)
    g = run("decision", "ahp", criteria_matrix=M, method="geometric_mean")
    assert np.allclose(g.outputs["criteria_weights"], w)
    inc = run("decision", "ahp", criteria_matrix=[[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]])
    assert inc.outputs["consistency_ratio"] > 0.1 and inc.validation.state.value == "warning"
    # hierarchy with alternatives
    A = [[[1, 2], [0.5, 1]], [[1, 0.25], [4, 1]], [[1, 1], [1, 1]]]
    h = run("decision", "ahp", criteria_matrix=M, alternative_matrices=A, alternatives=["p", "q"])
    exp = np.array([[2 / 3, 0.2, 0.5], [1 / 3, 0.8, 0.5]]) @ w
    assert np.allclose(h.outputs["global_priorities"], exp)


def test_decision_tree_rollback(run):
    tree = {"type": "decision", "name": "invest?", "children": [
        {"label": "invest", "payoff": -50, "node": {"type": "chance", "children": [
            {"label": "boom", "probability": 0.6, "node": {"type": "terminal", "value": 150}},
            {"label": "bust", "probability": 0.4, "node": {"type": "terminal", "value": 0}}]}},
        {"label": "safe", "node": {"type": "terminal", "value": 30}}]}
    r = run("decision", "decision_tree", tree=tree)
    assert r.outputs["optimal_policy"]["invest?"] == "invest" and abs(r.outputs["expected_value"] - 40) < 1e-12
    # strong risk aversion switches to the safe option
    ra = run("decision", "decision_tree", tree=tree, risk_attitude="exponential", risk_tolerance=20)
    assert ra.outputs["optimal_policy"]["invest?"] == "safe"
    assert abs(ra.outputs["certainty_equivalent"] - 30) < 1e-9
    bad = {"type": "chance", "children": [{"label": "a", "probability": 0.3, "node": {"type": "terminal", "value": 1}}]}
    assert run("decision", "decision_tree", expect_success=False, tree=bad).status.value == "failed"


def test_uncertainty_criteria_textbook(run):
    P = [[200, 100, -120], [90, 50, -30], [40, 30, 20]]  # actions x states
    r = run("decision", "uncertainty_criteria", payoffs=P, hurwicz_alpha=0.5)
    rec = r.outputs["recommended_by_criterion"]
    assert rec["maximin"] == "a3" and rec["maximax"] == "a1"
    # regrets: a1 max 140, a2 max 110, a3 max 160 -> a2
    assert rec["minimax_regret"] == "a2" and np.allclose(r.outputs["max_regret"], [140, 110, 160])


def test_risk_measures_cvar(run):
    r = run("decision", "risk_sensitive", outcomes={"risky": [-100, 0, 100, 200], "safe": [40, 50, 50, 60]}, alpha=0.75,
            criterion="cvar")
    m = r.outputs["measures"]
    # risky losses {100, 0, -100, -200}, alpha = .75 -> VaR = 0 (75% quantile), CVaR = 0 + 0.25*100/0.25 = 100
    assert abs(m["risky"]["VaR"] - 0) < 1e-12 and abs(m["risky"]["CVaR"] - 100) < 1e-9
    assert r.outputs["recommended"] == "safe" and r.outputs["risk_neutral_choice"] == "risky"


def test_mdp_vi_equals_pi(run):
    # 2-state, 2-action MDP
    P = [[[0.9, 0.1], [0.2, 0.8]], [[0.5, 0.5], [0.0, 1.0]]]
    R = [[1, 0], [0, 2]]
    r = run("decision", "mdp", transitions=P, rewards=R, gamma=0.9)
    assert r.validation.state.value == "passed"
    V = np.array(r.outputs["optimal_values"])
    # verify the Bellman equation independently
    Pn, Rn = np.array(P), np.array(R)
    assert np.allclose((Rn + 0.9 * Pn @ V).max(0), V, atol=1e-8)


def test_pomdp_tiger(run):
    T = [[[1, 0], [0, 1]], [[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]]  # listen, open-left, open-right
    Obs = [[[0.85, 0.15], [0.15, 0.85]], [[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]]
    R = [[-1, -1], [-100, 10], [10, -100]]  # state 0 = tiger-left
    r = run("decision", "pomdp", transitions=T, observations=Obs, rewards=R, gamma=0.95, belief_resolution=20,
            query_beliefs=[[0.5, 0.5], [0.99, 0.01], [0.01, 0.99]], action_observation_sequence=[[0, 0], [0, 0]],
            actions=["listen", "open-left", "open-right"])
    acts = [q["action"] for q in r.outputs["policy_at_queries"]]
    assert acts == ["listen", "open-right", "open-left"]
    assert abs(r.outputs["final_belief"][0] - 0.85**2 / (0.85**2 + 0.15**2)) < 1e-12
    assert r.outputs["solution_quality"] == "approximate"
    # PBVI (lower bound) <= QMDP (upper bound)
    for q, ub in zip(r.outputs["policy_at_queries"], r.outputs["qmdp_upper_bound_values"], strict=True):
        assert q["value_estimate"] <= ub + 1e-6


def test_scenarios_and_cba(run):
    sc = [{"name": "low", "payoffs": {"A": 10, "B": 5}}, {"name": "high", "payoffs": {"A": -5, "B": 6}}]
    r = run("decision", "scenario_analysis", scenarios=sc)
    assert r.outputs["recommended_by_rule"]["worst_case"] == "B"
    cba = run("decision", "cost_benefit", discount_rate=0.1, budget=150, interventions=[
        {"name": "x", "costs": [100], "benefits": [0, 110]},          # NPV 0, IRR 10%
        {"name": "y", "costs": [100], "benefits": [0, 60, 60]},
        {"name": "z", "costs": [50], "benefits": [0, 70]}])
    rows = {x["name"]: x for x in cba.outputs["interventions"]}
    assert abs(rows["x"]["npv"]) < 1e-9 and abs(rows["x"]["irr"] - 0.1) < 1e-9
    assert abs(rows["y"]["npv"] - (60 / 1.1 + 60 / 1.21 - 100)) < 1e-9
    assert set(cba.outputs["portfolio"]["selected"]) == {"y", "z"}


def test_weight_sensitivity_reproducible(run):
    m = [[3, 0], [4, 4], [0, 3], [5, 1]]
    a = run("decision", "weight_sensitivity", matrix=m, weights=[0.6, 0.4], n_monte_carlo=300, seed=3)
    b = run("decision", "weight_sensitivity", matrix=m, weights=[0.6, 0.4], n_monte_carlo=300, seed=3)
    assert a.outputs["rank_acceptability"] == b.outputs["rank_acceptability"]
    th = {d["criterion"]: d for d in a.outputs["rank_reversal_thresholds"]}
    # weighted sum: A2 (norm .8, 1) vs A4 (1, .25): A4 wins when w1 > 0.75/0.95 = 0.789
    assert abs(th["C1"]["reversal_weight"] - 0.79) < 0.01 and th["C1"]["new_top"] == "A4"


def test_invalid_weights(run):
    r = run("decision", "mcda_rank", expect_success=False, matrix=[[1, 2], [3, 4]], weights=[1, 2, 3])
    assert r.status.value == "failed"
