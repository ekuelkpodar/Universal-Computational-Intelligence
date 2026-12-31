import numpy as np
import pytest

MP = [[1, -1], [-1, 1]]
PD_A, PD_B = [[3, 0], [5, 1]], [[3, 5], [0, 1]]  # strategies: C, D
BOS_A, BOS_B = [[2, 0], [0, 1]], [[1, 0], [0, 2]]
RPS = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]


def test_matching_pennies(run):
    r = run("game_theory", "nash_equilibria", A=MP)
    eq = r.outputs["equilibria"]
    assert len(eq) == 1 and np.allclose(list(eq[0]["row_strategy"].values()), [0.5, 0.5])
    assert abs(eq[0]["payoffs"][0]) < 1e-12 and r.outputs["zero_sum"]
    z = run("game_theory", "zero_sum_minimax", A=MP)
    assert abs(z.outputs["value"]) < 1e-9 and np.allclose(z.outputs["row_strategy"], [0.5, 0.5])
    assert r.outputs["equilibrium_assumptions"]


def test_prisoners_dilemma(run):
    r = run("game_theory", "nash_equilibria", A=PD_A, B=PD_B, row_labels=["C", "D"], col_labels=["C", "D"])
    eq = r.outputs["equilibria"]
    assert len(eq) == 1 and eq[0]["row_strategy"]["D"] == 1 and eq[0]["col_strategy"]["D"] == 1 and eq[0]["pure"]
    d = run("game_theory", "dominance_and_pure_equilibria", A=PD_A, B=PD_B, row_labels=["C", "D"], col_labels=["C", "D"])
    assert d.outputs["dominance_solvable"] and d.outputs["surviving_rows"] == ["D"]
    assert d.outputs["pure_nash_equilibria"] == [{"row": "D", "col": "D", "payoffs": [1.0, 1.0]}]


@pytest.mark.parametrize("method", ["support_enumeration", "vertex_enumeration"])
def test_battle_of_sexes_three_equilibria(run, method):
    r = run("game_theory", "nash_equilibria", A=BOS_A, B=BOS_B, method=method)
    eqs = r.outputs["equilibria"]
    assert len(eqs) == 3 and r.validation.state.value == "passed"
    mixed = [e for e in eqs if not e["pure"]][0]
    assert np.allclose(list(mixed["row_strategy"].values()), [2 / 3, 1 / 3])
    assert np.allclose(list(mixed["col_strategy"].values()), [1 / 3, 2 / 3])
    lh = run("game_theory", "nash_equilibria", A=BOS_A, B=BOS_B, method="lemke_howson")
    assert lh.outputs["n_equilibria"] == 1 and "subset" in lh.outputs["solution_type"]


def test_rps_uniform_and_not_ess(run):
    z = run("game_theory", "zero_sum_minimax", A=RPS)
    assert abs(z.outputs["value"]) < 1e-9 and np.allclose(z.outputs["row_strategy"], [1 / 3] * 3, atol=1e-9)
    ne = run("game_theory", "nash_equilibria", A=RPS)
    assert ne.outputs["n_equilibria"] == 1
    rep = run("game_theory", "replicator_dynamics", A=RPS, x0=[0.5, 0.3, 0.2], t_final=30)
    assert rep.outputs["symmetric_equilibria"][0]["is_ess"] is False


def test_hawk_dove_ess_and_replicator(run):
    A = [[-1, 2], [0, 1]]  # V=2, C=4 -> mixed ESS with hawk share V/C = 0.5
    r = run("game_theory", "replicator_dynamics", A=A, x0=[0.1, 0.9], t_final=60, labels=["hawk", "dove"])
    assert abs(r.outputs["final_state"]["hawk"] - 0.5) < 1e-4
    ess = r.outputs["ess"]
    assert len(ess) == 1 and abs(ess[0]["hawk"] - 0.5) < 1e-9
    # stag hunt: both pure strategies are ESS, the mixed equilibrium is not
    sh = run("game_theory", "replicator_dynamics", A=[[4, 0], [3, 3]])
    assert sorted(e["is_ess"] for e in sh.outputs["symmetric_equilibria"]) == [False, True, True]


def test_moran_neutral_and_simulation(run):
    r = run("game_theory", "moran_process", A=[[1, 1], [1, 1]], population=20)
    assert abs(r.outputs["fixation_probability"] - 1 / 20) < 1e-12
    s = run("game_theory", "moran_process", A=[[3, 3], [1, 1]], population=10, selection_intensity=0.5, n_simulations=2000)
    assert s.outputs["favoured_by_selection"] and s.validation.state.value == "passed"
    s2 = run("game_theory", "moran_process", A=[[3, 3], [1, 1]], population=10, selection_intensity=0.5, n_simulations=2000)
    assert s2.outputs["simulated_fixation"] == s.outputs["simulated_fixation"]
    # constant fitness r = 2 vs 1: rho = (1 - 1/r)/(1 - 1/r^N)
    c = run("game_theory", "moran_process", A=[[2, 2], [1, 1]], population=10, selection_intensity=1.0)
    assert abs(c.outputs["fixation_probability"] - (1 - 0.5) / (1 - 0.5**10)) < 1e-12


def test_backward_induction_entry_game(run):
    tree = {"player": 0, "name": "entrant", "children": [
        {"action": "out", "node": {"payoffs": [0, 2]}},
        {"action": "in", "node": {"player": 1, "name": "incumbent", "children": [
            {"action": "fight", "node": {"payoffs": [-1, -1]}},
            {"action": "accommodate", "node": {"payoffs": [1, 1]}}]}}]}
    r = run("game_theory", "backward_induction", tree=tree)
    assert r.outputs["spe_strategy_profile"] == {"entrant": "in", "incumbent": "accommodate"}
    assert r.outputs["equilibrium_path"] == ["in", "accommodate"] and r.outputs["equilibrium_payoffs"] == [1, 1]


def test_shapley_glove_game(run):
    r = run("game_theory", "cooperative_game", players=["L", "R1", "R2"],
            values={"L,R1": 1, "L,R2": 1, "L,R1,R2": 1})
    s = r.outputs["shapley_value"]
    assert abs(s["L"] - 2 / 3) < 1e-12 and abs(s["R1"] - 1 / 6) < 1e-12
    assert r.outputs["core_nonempty"] and not r.outputs["shapley_in_core"]
    assert np.allclose(list(r.outputs["least_core_allocation"].values()), [1, 0, 0], atol=1e-9)


def test_bargaining(run):
    rb = run("game_theory", "bargaining", model="rubinstein", delta1=0.9, delta2=0.9)
    assert abs(rb.outputs["proposer_share"] - 1 / 1.9) < 1e-12
    nb = run("game_theory", "bargaining", frontier=[[0, 0], [1, 0], [0, 1]])
    assert np.allclose(nb.outputs["solution"], [0.5, 0.5], atol=1e-5)
    asym = run("game_theory", "bargaining", frontier=[[0, 0], [1, 0], [0, 1]], bargaining_power=0.75)
    assert np.allclose(asym.outputs["solution"], [0.75, 0.25], atol=1e-5)


def test_learning_and_tournament(run):
    fp = run("game_theory", "learning_dynamics", A=MP, iterations=20000)
    assert np.allclose(fp.outputs["empirical_row"], [0.5, 0.5], atol=0.02) and fp.outputs["approximately_nash"]
    t = run("game_theory", "repeated_game_tournament", strategies=["tit_for_tat", "always_defect", "always_cooperate"],
            rounds=100, repetitions=2)
    m = t.outputs["mean_payoff_per_round"]
    M = np.array(t.outputs["pairwise_mean_payoff"])
    assert M[1, 2] == 5 and M[2, 1] == 0 and M[0, 2] == 3 and abs(M[0, 1] - 0.99) < 1e-12
    assert m["always_defect"] > m["always_cooperate"]
    n1 = run("game_theory", "repeated_game_tournament", rounds=50, noise=0.05)
    n2 = run("game_theory", "repeated_game_tournament", rounds=50, noise=0.05)
    assert n1.outputs["mean_payoff_per_round"] == n2.outputs["mean_payoff_per_round"]


def test_n_player_and_invalid(run):
    # 3-player coordination: everyone gets 1 if all choose the same action
    U = np.zeros((3, 2, 2, 2))
    U[:, 0, 0, 0] = 1
    U[:, 1, 1, 1] = 2
    r = run("game_theory", "n_player_pure_nash", payoffs=U.tolist())
    profs = sorted(tuple(e["profile"]) for e in r.outputs["pure_nash_equilibria"])
    assert ("s0", "s0", "s0") in profs and ("s1", "s1", "s1") in profs
    bad = run("game_theory", "nash_equilibria", expect_success=False, A=[[1, 2]], B=[[1], [2]])
    assert bad.status.value == "failed"


def test_nash_bargaining_on_a_two_vertex_frontier(run):
    """A two-vertex frontier is a segment. The solver once crashed here (np.cross on 2-vectors), then optimised
    over the whole line through the vertices; the solution must lie on the segment and beat the disagreement
    point for both players."""
    import numpy as np

    sym = run("game_theory", "bargaining", frontier=[[4, 0], [0, 4]]).outputs["solution"]
    assert np.allclose(sym, [2, 2], atol=1e-6)
    asym = run("game_theory", "bargaining", frontier=[[4, 0], [0, 4]], bargaining_power=0.75).outputs["solution"]
    assert np.allclose(asym, [3, 1], atol=1e-6)  # argmax 0.75 ln u1 + 0.25 ln u2 on u1 + u2 = 4
    # on u1 + u2 = 4 restricted to u1 in [3, 3.5] the product u1*u2 is largest at the endpoint (3, 1); the
    # unrestricted line optimum (2, 2) is not on the frontier
    end = run("game_theory", "bargaining", frontier=[[3, 1], [3.5, 0.5]]).outputs["solution"]
    assert np.allclose(end, [3, 1], atol=1e-6)
    none = run("game_theory", "bargaining", frontier=[[0, 0], [1, 0]], expect_success=False)
    assert none.status.value == "failed" and "improving on the disagreement point" in none.errors[0]
