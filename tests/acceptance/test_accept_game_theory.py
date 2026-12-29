"""Acceptance tests for game theory: regret of mixed equilibria, multiple equilibria and degenerate payoffs."""

import itertools

import numpy as np
import pytest

E = "game_theory"


def _regret(A, B, x, y):
    """Largest gain from a unilateral deviation (0 at a Nash equilibrium)."""
    return max((A @ y).max() - x @ A @ y, (x @ B).max() - x @ B @ y)


def _brute_force_equilibria(A, B, tol=1e-9):
    """Independent support enumeration for non-degenerate bimatrix games (equal-size supports, indifference systems)."""
    m, n = A.shape
    found = []
    for k in range(1, min(m, n) + 1):
        for rows in itertools.combinations(range(m), k):
            for cols in itertools.combinations(range(n), k):
                # column mix y on cols makes the row player indifferent over rows; row mix x on rows does the same for cols
                My = np.vstack([np.hstack([A[np.ix_(rows, cols)], -np.ones((k, 1))]), np.r_[np.ones(k), 0]])
                Mx = np.vstack([np.hstack([B[np.ix_(rows, cols)].T, -np.ones((k, 1))]), np.r_[np.ones(k), 0]])
                try:
                    sy = np.linalg.solve(My, np.r_[np.zeros(k), 1])
                    sx = np.linalg.solve(Mx, np.r_[np.zeros(k), 1])
                except np.linalg.LinAlgError:
                    continue
                if sy[:k].min() < -tol or sx[:k].min() < -tol:
                    continue
                x, y = np.zeros(m), np.zeros(n)
                x[list(rows)], y[list(cols)] = sx[:k], sy[:k]
                if _regret(A, B, x, y) <= tol:
                    found.append((x, y))
    return found


def _as_pairs(out):
    return [(np.array(list(e["row_strategy"].values())), np.array(list(e["col_strategy"].values()))) for e in out["equilibria"]]


def _same_set(p, q, atol=1e-8):
    return len(p) == len(q) and all(any(np.allclose(a, c, atol=atol) and np.allclose(b, d, atol=atol) for c, d in q) for a, b in p)


def _random_game(seed):
    rng = np.random.default_rng(seed)
    shape = [(3, 3), (3, 4), (4, 4)][seed % 3]
    return rng.normal(size=shape), rng.normal(size=shape)  # continuous payoffs: non-degenerate with probability 1


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="independent brute-force support enumeration on random Gaussian 3x3 / 3x4 / 4x4 games; "
                                  "regret of every returned mixed equilibrium recomputed in the test")
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5, 6])
def test_mixed_equilibria_match_brute_force_with_zero_regret(run, seed):
    A, B = _random_game(seed)
    ref = _brute_force_equilibria(A, B)
    assert len(ref) % 2 == 1  # Wilson's oddness theorem for non-degenerate games
    r = run(E, "nash_equilibria", A=A.tolist(), B=B.tolist(), method="vertex_enumeration")
    got = _as_pairs(r.outputs)
    assert _same_set(got, ref)
    for (x, y), e in zip(got, r.outputs["equilibria"], strict=True):
        assert _regret(A, B, x, y) <= 1e-9 and e["verified_best_responses"]
        assert e["payoffs"] == pytest.approx([x @ A @ y, x @ B @ y], abs=1e-12)
    assert not r.outputs["degenerate_game_warning"] and r.validation.state.value == "passed"
    for method in ("lemke_howson", "lemke_howson_enumeration"):
        sub = _as_pairs(run(E, "nash_equilibria", A=A.tolist(), B=B.tolist(), method=method).outputs)
        assert 1 <= len(sub) <= len(ref)
        assert all(any(np.allclose(a, c, atol=1e-8) and np.allclose(b, d, atol=1e-8) for c, d in ref) for a, b in sub)


@pytest.mark.xfail(strict=True, reason="known failure: support_enumeration misses equilibria of "
                                       "generic Gaussian games: seed 1 finds 2 of 3, seed 4 finds 0 of 1, seed 6 finds 1 of 3 "
                                       "(seed 6 without any degenerate-game warning) while labelling the result exact")
@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="independent brute-force support enumeration (agrees with vertex enumeration)")
@pytest.mark.parametrize("seed", [1, 4, 6])
def test_support_enumeration_finds_all_equilibria_of_generic_games(run, seed):
    A, B = _random_game(seed)
    ref = _brute_force_equilibria(A, B)
    r = run(E, "nash_equilibria", A=A.tolist(), B=B.tolist(), method="support_enumeration")
    assert _same_set(_as_pairs(r.outputs), ref)


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="3x3 pure coordination game A = B = I: exactly 2^3 - 1 = 7 equilibria, uniform on each "
                                  "common support S with payoff 1/|S|; Lemke-Howson enumeration returns a subset")
def test_multiple_equilibria_of_coordination_game(run):
    I3 = np.eye(3)
    expected = []
    for k in (1, 2, 3):
        for S in itertools.combinations(range(3), k):
            v = np.zeros(3)
            v[list(S)] = 1 / k
            expected.append((v, v.copy()))
    for method in ("support_enumeration", "vertex_enumeration"):
        o = run(E, "nash_equilibria", A=I3.tolist(), B=I3.tolist(), method=method).outputs
        got = _as_pairs(o)
        assert o["n_equilibria"] == 7 and _same_set(got, expected)
        for (x, _), e in zip(got, o["equilibria"], strict=True):
            assert e["payoffs"] == pytest.approx([1 / np.count_nonzero(x)] * 2)
    lh = _as_pairs(run(E, "nash_equilibria", A=I3.tolist(), B=I3.tolist(), method="lemke_howson_enumeration").outputs)
    assert 1 <= len(lh) <= 7 and all(any(np.allclose(a, c) and np.allclose(b, d) for c, d in expected) for a, b in lh)


@pytest.mark.acceptance(engine=E, kind="metamorphic",
                        reference="equilibria invariant under positive affine payoff maps and covariant under strategy "
                                  "permutation; 2x2 zero-sum value (ad-bc)/(a+d-b-c); fictitious-play regret recomputed "
                                  "and shrinking (Robinson 1951)")
def test_invariances_value_formula_and_learning_regret(run):
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3))
    B = rng.normal(size=(3, 3))
    base = _as_pairs(run(E, "nash_equilibria", A=A.tolist(), B=B.tolist()).outputs)
    aff = _as_pairs(run(E, "nash_equilibria", A=(2.5 * A + 7).tolist(), B=(0.3 * B - 4).tolist()).outputs)
    assert _same_set(base, aff)
    pr, pc = [2, 0, 1], [1, 2, 0]
    perm = _as_pairs(run(E, "nash_equilibria", A=A[np.ix_(pr, pc)].tolist(), B=B[np.ix_(pr, pc)].tolist()).outputs)
    assert _same_set([(x[pr], y[pc]) for x, y in base], perm)
    # 2x2 zero-sum without saddle point: v = (ad - bc)/(a + d - b - c), x1 = (d - c)/(a + d - b - c)
    a, b, c, d = 2.0, -1.0, -1.0, 1.0
    z = run(E, "zero_sum_minimax", A=[[a, b], [c, d]]).outputs
    den = a + d - b - c
    assert z["value"] == pytest.approx((a * d - b * c) / den, abs=1e-9)
    assert z["row_strategy"][0] == pytest.approx((d - c) / den, abs=1e-9)
    z2 = run(E, "zero_sum_minimax", A=[[3 * a + 1, 3 * b + 1], [3 * c + 1, 3 * d + 1]]).outputs
    assert z2["value"] == pytest.approx(3 * z["value"] + 1, abs=1e-9)
    # fictitious play on rock-paper-scissors: the reported epsilon-Nash gap is the regret of the empirical mixes
    rps = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)
    gaps = []
    for it in (200, 2000, 20000):
        o = run(E, "learning_dynamics", A=rps.tolist(), iterations=it).outputs
        x, y = np.array(o["empirical_row"]), np.array(o["empirical_col"])
        assert o["epsilon_nash_gap"] == pytest.approx(_regret(rps, -rps, x, y), abs=1e-12)
        gaps.append(o["epsilon_nash_gap"])
    assert gaps[2] < gaps[0] and gaps[2] < 0.01


@pytest.mark.acceptance(engine=E, kind="edge",
                        reference="degenerate payoffs (ties) raise the documented degenerate-game warning; every returned "
                                  "profile still has zero regret; constant zero-sum game has value equal to the constant")
def test_degenerate_payoffs_are_flagged(run):
    A, B = np.array([[1.0, 1.0], [0.0, 0.0]]), np.ones((2, 2))  # column player indifferent: continuum of equilibria
    r = run(E, "nash_equilibria", A=A.tolist(), B=B.tolist())
    assert r.outputs["degenerate_game_warning"] is True
    assert any("Degenerate game" in w for w in r.warnings)
    assert "odd_number_of_equilibria" not in {c["name"] for c in r.validation.checks}  # oddness not asserted
    for x, y in _as_pairs(r.outputs):
        assert _regret(A, B, x, y) <= 1e-12 and x[0] == pytest.approx(1)
    Z = np.zeros((2, 2))
    z = run(E, "nash_equilibria", A=Z.tolist(), B=Z.tolist(), method="support_enumeration")
    assert z.outputs["degenerate_game_warning"] is True and z.outputs["n_equilibria"] >= 1
    c = run(E, "zero_sum_minimax", A=[[3, 3], [3, 3]]).outputs
    assert c["value"] == pytest.approx(3) and c["row_guarantee"] == pytest.approx(3)
    bad = run(E, "nash_equilibria", expect_success=False, A=np.zeros((13, 13)).tolist(), method="support_enumeration")
    assert "min(rows, cols) <= 12" in bad.errors[0]


@pytest.mark.xfail(strict=True, reason="known failure: vertex_enumeration on the all-zero 2x2 game crashes with "
                                       "\"TypeError: 'NoneType' object is not subscriptable\" instead of returning "
                                       "equilibria with the degenerate-game warning")
@pytest.mark.acceptance(engine=E, kind="edge",
                        reference="all-zero game: every profile is an equilibrium; documented behaviour for degenerate games "
                                  "is a degenerate_game_warning, not a crash")
def test_all_zero_game_vertex_enumeration(run):
    Z = np.zeros((2, 2))
    r = run(E, "nash_equilibria", A=Z.tolist(), B=Z.tolist(), method="vertex_enumeration")
    assert r.outputs["degenerate_game_warning"] is True and r.outputs["n_equilibria"] >= 1
