"""Engine 30 — Game Theory Engine: equilibria of normal-form games (nashpy), zero-sum minimax LP, dominance,
n-player pure equilibria, iterated prisoner's dilemma tournaments, evolutionary dynamics (replicator, ESS,
Moran fixation), backward induction, cooperative games (Shapley value, core), bargaining and learning dynamics.

Equilibrium concepts are predictions only under their assumptions (rationality, common knowledge of
rationality and of the game, correct payoffs); every result states them."""

from __future__ import annotations

import itertools
import math
import warnings
from typing import Any, Literal

import numpy as np
from pydantic import Field
from scipy import integrate, optimize

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus
from ucip.engines._shared import as_array

RATIONALITY = ["Players are rational expected-payoff maximizers",
               "Common knowledge of rationality and of the game (payoffs, strategies)",
               "Payoffs are von Neumann-Morgenstern utilities"]


def _bimatrix(A, B):
    A = as_array(A, "A", 2)
    B = -A if B is None else as_array(B, "B", 2)
    if A.shape != B.shape:
        raise InputValidationError("A and B must have the same shape")
    if A.size > 400 * 400:
        raise InputValidationError("game too large")
    return A, B


def _is_ne(A, B, x, y, tol=1e-8) -> bool:
    u1, u2 = x @ A @ y, x @ B @ y
    return bool((A @ y).max() <= u1 + tol and (x @ B).max() <= u2 + tol)


def _dedupe(eqs, tol=1e-8):
    out = []
    for x, y in eqs:
        if not any(np.allclose(x, a, atol=tol) and np.allclose(y, b, atol=tol) for a, b in out):
            out.append((x, y))
    return out


def _indifferent_mix(M: np.ndarray):
    """Probabilities p (summing to 1) making every row of M p equal, with that common value, or None if singular."""
    k = M.shape[1]
    lhs = np.zeros((M.shape[0] + 1, k + 1))
    lhs[:-1, :k], lhs[:-1, k], lhs[-1, :k] = M, -1.0, 1.0
    rhs = np.zeros(M.shape[0] + 1)
    rhs[-1] = 1.0
    if lhs.shape[0] != lhs.shape[1] or np.linalg.matrix_rank(lhs) < lhs.shape[0]:
        return None
    sol = np.linalg.solve(lhs, rhs)
    return sol[:k], float(sol[k])


def support_enumeration(A: np.ndarray, B: np.ndarray, tol: float = 1e-9):
    """All Nash equilibria of a non-degenerate bimatrix game by enumeration of equal-size supports.

    For supports I (rows) and J (columns) of size k, y on J makes the row player indifferent over I and x on I makes
    the column player indifferent over J; the pair is kept only if both are probability vectors and no pure strategy
    earns more than the support (verified best responses). Returns (equilibria, degenerate): ``degenerate`` is set
    when an indifference system is singular, a support probability is ~0, or a strategy outside a support ties with
    it; equilibria of a degenerate game may then be missing (for example continua)."""
    m, n = A.shape
    eqs, degenerate = [], False
    for k in range(1, min(m, n) + 1):
        for rows in itertools.combinations(range(m), k):
            for cols in itertools.combinations(range(n), k):
                ry = _indifferent_mix(A[np.ix_(rows, cols)])
                rx = _indifferent_mix(B[np.ix_(rows, cols)].T)
                if ry is None or rx is None:
                    degenerate = True
                    continue
                (yJ, v), (xI, u) = ry, rx
                if yJ.min() < -tol or xI.min() < -tol:
                    continue
                x, y = np.zeros(m), np.zeros(n)
                x[list(rows)], y[list(cols)] = np.clip(xI, 0, None), np.clip(yJ, 0, None)
                x, y = x / x.sum(), y / y.sum()
                Ay, xB = A @ y, x @ B
                if Ay.max() > v + tol or xB.max() > u + tol:
                    continue
                outside_r = np.setdiff1d(np.arange(m), rows)
                outside_c = np.setdiff1d(np.arange(n), cols)
                if (min(xI.min(), yJ.min()) <= tol or (outside_r.size and Ay[outside_r].max() >= v - tol)
                        or (outside_c.size and xB[outside_c].max() >= u - tol)):
                    degenerate = True
                eqs.append((x, y))
    return _dedupe(eqs), degenerate


def solve_zero_sum(A: np.ndarray):
    """Value and maximin strategies of the row player (maximizer of A) and the column player."""
    m, n = A.shape
    shift = A.min() - 1.0
    M = A - shift  # positive
    # row: max v s.t. M^T x >= v, sum x = 1  <=> min -v
    c = np.zeros(m + 1)
    c[-1] = -1
    A_ub = np.hstack([-M.T, np.ones((n, 1))])
    res = optimize.linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=np.hstack([np.ones((1, m)), [[0]]]), b_eq=[1],
                           bounds=[(0, None)] * m + [(None, None)], method="highs")
    x = res.x[:m]
    c2 = np.zeros(n + 1)
    c2[-1] = 1
    A_ub2 = np.hstack([M, -np.ones((m, 1))])
    res2 = optimize.linprog(c2, A_ub=A_ub2, b_ub=np.zeros(m), A_eq=np.hstack([np.ones((1, n)), [[0]]]), b_eq=[1],
                            bounds=[(0, None)] * n + [(None, None)], method="highs")
    y = res2.x[:n]
    return float(res.x[-1] + shift), x, y, float(res2.x[-1] + shift)


# --------------------------------------------------------------------------- inputs


class BimatrixInputs(Inputs):
    A: list[list[float]] = Field(..., description="row player payoffs")
    B: list[list[float]] | None = Field(None, description="column player payoffs (default -A: zero-sum)")
    method: Literal["support_enumeration", "vertex_enumeration", "lemke_howson", "lemke_howson_enumeration"] = "support_enumeration"
    row_labels: list[str] | None = None
    col_labels: list[str] | None = None


class ZeroSumInputs(Inputs):
    A: list[list[float]] = Field(..., description="payoffs to the row (maximizing) player")


class DominanceInputs(Inputs):
    A: list[list[float]]
    B: list[list[float]] | None = None
    mixed_dominance: bool = Field(True, description="also eliminate strategies dominated by mixed strategies (LP)")
    row_labels: list[str] | None = None
    col_labels: list[str] | None = None


class NPlayerInputs(Inputs):
    payoffs: list[Any] = Field(..., description="array shaped (n_players, s_1, ..., s_n)")
    strategy_labels: list[list[str]] | None = None


class IPDInputs(Inputs):
    strategies: list[Literal["tit_for_tat", "always_defect", "always_cooperate", "grim_trigger", "pavlov", "random",
                             "tit_for_two_tats", "suspicious_tit_for_tat", "generous_tit_for_tat"]] = Field(
        ["tit_for_tat", "always_defect", "always_cooperate", "grim_trigger", "pavlov", "random"], min_length=2, max_length=20)
    payoffs: tuple[float, float, float, float] = Field((5, 3, 1, 0), description="(T, R, P, S) with T > R > P > S")
    rounds: int = Field(200, ge=1, le=100_000)
    repetitions: int = Field(5, ge=1, le=1000)
    noise: float = Field(0.0, ge=0, le=0.5, description="probability that an intended move is flipped")
    self_play: bool = False


class ReplicatorInputs(Inputs):
    A: list[list[float]] = Field(..., description="symmetric game: payoff of row strategy vs column strategy")
    x0: list[float] | None = None
    t_final: float = Field(50.0, gt=0, le=1e6)
    n_points: int = Field(500, ge=10, le=100_000)
    labels: list[str] | None = None


class MoranInputs(Inputs):
    A: list[list[float]] = Field(..., description="2x2 symmetric game [[a, b], [c, d]]: mutant = strategy 0, resident = 1")
    population: int = Field(..., ge=2, le=100_000)
    selection_intensity: float = Field(0.1, ge=0, le=1, description="w in fitness 1 - w + w * payoff")
    n_simulations: int = Field(0, ge=0, le=100_000, description="optional Monte Carlo check")


class TreeInputs(Inputs):
    tree: dict[str, Any] = Field(..., description="{player, name, children: [{action, node}]} | {payoffs: [...]}")
    n_players: int = Field(2, ge=1, le=20)


class CoopInputs(Inputs):
    players: list[str] = Field(..., min_length=1, max_length=12)
    values: dict[str, float] = Field(..., description="coalition 'A,B' -> v; missing coalitions default to 0; '' is empty")


class BargainInputs(Inputs):
    model: Literal["nash", "rubinstein"] = "nash"
    frontier: list[tuple[float, float]] | None = Field(None, description="vertices of the convex feasible utility set")
    disagreement: tuple[float, float] = (0.0, 0.0)
    bargaining_power: float = Field(0.5, gt=0, lt=1, description="asymmetric Nash: weight of player 1")
    delta1: float = Field(0.9, gt=0, lt=1)
    delta2: float = Field(0.9, gt=0, lt=1)
    pie: float = Field(1.0, gt=0)


class LearningInputs(Inputs):
    A: list[list[float]]
    B: list[list[float]] | None = None
    dynamics: Literal["fictitious_play", "best_response", "hedge"] = "fictitious_play"
    iterations: int = Field(2000, ge=1, le=1_000_000)
    tol: float = Field(0.02, gt=0)
    learning_rate: float | None = Field(None, gt=0, description="hedge step on payoffs scaled to [0, 1] (default "
                                                                "sqrt(8 ln k / T), the rate behind the regret bound)")


# --------------------------------------------------------------------------- IPD strategies


def _ipd_move(name: str, my: list[int], opp: list[int], rng, state: dict) -> int:
    """1 = cooperate, 0 = defect."""
    if name == "always_cooperate":
        return 1
    if name == "always_defect":
        return 0
    if name == "random":
        return int(rng.random() < 0.5)
    if name in ("tit_for_tat", "suspicious_tit_for_tat"):
        if not opp:
            return 1 if name == "tit_for_tat" else 0
        return opp[-1]
    if name == "generous_tit_for_tat":
        if not opp or opp[-1] == 1:
            return 1
        return int(rng.random() < 1 / 3)
    if name == "tit_for_two_tats":
        return 0 if len(opp) >= 2 and opp[-1] == 0 and opp[-2] == 0 else 1
    if name == "grim_trigger":
        if 0 in opp[-1:]:
            state["triggered"] = True
        return 0 if state.get("triggered") else 1
    if name == "pavlov":  # win-stay lose-shift
        if not my:
            return 1
        return my[-1] if my[-1] == opp[-1] else 1 - my[-1]
    raise InputValidationError(f"unknown strategy {name}")


# --------------------------------------------------------------------------- engine


class GameTheoryEngine(Engine):
    id = "game_theory"
    number = 30
    name = "Game Theory Engine"
    description = ("Strategic interaction analysis: Nash equilibria of bimatrix games (support/vertex enumeration, "
                   "Lemke-Howson via nashpy), zero-sum minimax by LP, dominance elimination and pure equilibria, n-player "
                   "pure equilibria, iterated prisoner's dilemma tournaments, replicator dynamics with ESS tests, Moran "
                   "fixation probabilities, subgame-perfect equilibria by backward induction, Shapley value and core, "
                   "Nash/Rubinstein bargaining, and fictitious-play / best-response learning dynamics.")
    subsystem = "decision-and-optimization"
    domains = ["economics", "political-science", "biology", "security", "multi-agent-systems", "ecology"]
    primary_packages = ["nashpy", "numpy", "scipy"]
    optional_packages = ["axelrod", "openspiel", "gambit"]
    data_modalities = ["payoff-matrices", "game-trees", "coalitional-games"]
    assumptions = RATIONALITY
    limitations = ["Support/vertex enumeration are exponential and limited to small games; they assume non-degenerate "
                   "games for completeness.", "Extensive-form analysis covers perfect information only.",
                   "Shapley value is exact up to 12 players (2^n coalitions)."]
    planned = ["nucleolus", "coalition formation / stable partitions", "imperfect-information extensive games "
               "(OpenSpiel adapter)", "correlated equilibria", "axelrod library adapter", "Bayesian games"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("Matching pennies (1/2, 1/2) with value 0; prisoner's dilemma unique NE (D, D); battle of the sexes "
                 "three equilibria; rock-paper-scissors uniform; Rubinstein split (1-d2)/(1-d1 d2).")

    def _labels(self, labels, k, prefix):
        return labels if labels and len(labels) == k else [f"{prefix}{i}" for i in range(k)]

    # ------------------------------------------------------------------ Nash
    @algorithm("nash_equilibria", inputs=BimatrixInputs, capabilities=["nash_equilibrium", "mixed_strategies"],
               backend="numpy support enumeration; nashpy vertex enumeration and Lemke-Howson", requires=["nashpy"],
               complexity="exponential in game size (enumeration); Lemke-Howson worst-case exponential",
               assumptions=RATIONALITY + ["Non-degenerate game for the enumeration to be complete"])
    def nash_equilibria(self, p: BimatrixInputs, ctx) -> Out:
        """Nash equilibria of a two-player normal-form game (exact enumeration or Lemke-Howson)."""
        import nashpy as nash

        A, B = _bimatrix(p.A, p.B)
        m, n = A.shape
        if p.method in ("support_enumeration", "vertex_enumeration") and min(m, n) > 12:
            raise InputValidationError("enumeration limited to games with min(rows, cols) <= 12; use lemke_howson")
        g = nash.Game(A, B)
        own_degenerate, notes = False, []
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            if p.method == "support_enumeration":
                eqs, own_degenerate = support_enumeration(A, B)
            elif p.method == "vertex_enumeration":
                try:
                    eqs = list(g.vertex_enumeration())
                except (TypeError, ValueError, IndexError) as exc:  # nashpy fails on some degenerate games
                    eqs, own_degenerate = support_enumeration(A, B)
                    own_degenerate = True
                    notes.append(f"vertex enumeration failed ({type(exc).__name__}: {exc}); the equilibria listed come "
                                 "from support enumeration of the same game")
            elif p.method == "lemke_howson":
                eqs = [g.lemke_howson(initial_dropped_label=0)]
            else:
                eqs = list(g.lemke_howson_enumeration())
        degenerate = own_degenerate or any("degenerate" in str(w.message).lower() for w in wl)
        eqs = _dedupe([(np.asarray(x, float), np.asarray(y, float)) for x, y in eqs
                       if np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and abs(np.sum(x) - 1) < 1e-6])
        rl, cl = self._labels(p.row_labels, m, "r"), self._labels(p.col_labels, n, "c")
        res = []
        for x, y in eqs:
            res.append({"row_strategy": dict(zip(rl, x.tolist(), strict=True)), "col_strategy": dict(zip(cl, y.tolist(), strict=True)),
                        "payoffs": [float(x @ A @ y), float(x @ B @ y)], "pure": bool(x.max() > 1 - 1e-9 and y.max() > 1 - 1e-9),
                        "verified_best_responses": _is_ne(A, B, x, y)})
        exact = p.method in ("support_enumeration", "vertex_enumeration")
        out = Out({"equilibria": res, "n_equilibria": len(res), "method": p.method,
                   "solution_type": "exact (all equilibria of a non-degenerate game)" if exact else
                   "exact pivoting, but returns a subset of equilibria (not necessarily all)",
                   "degenerate_game_warning": degenerate, "zero_sum": bool(np.allclose(A, -B)),
                   "odd_number_check": len(res) % 2 == 1, "equilibrium_assumptions": RATIONALITY})
        out.check("all_verified", all(r["verified_best_responses"] for r in res), None)
        if exact and not degenerate:
            out.check("odd_number_of_equilibria", len(res) % 2 == 1, len(res), severity="warning")
        if degenerate:
            out.warnings.append("Degenerate game: enumeration may miss equilibria (continua of equilibria possible).")
        out.warnings.extend(notes)
        out.visualizations.append(viz.heatmap("Row player payoffs", A.tolist(), x=cl, y=rl))
        return out

    # ------------------------------------------------------------------ zero-sum
    @algorithm("zero_sum_minimax", inputs=ZeroSumInputs, capabilities=["zero_sum_games", "minimax"],
               backend="scipy.optimize.linprog (HiGHS)", complexity="polynomial (LP)",
               assumptions=["Strictly competitive game: column player's payoff = -A"])
    def zero_sum_minimax(self, p: ZeroSumInputs, ctx) -> Out:
        """Game value and optimal (maximin/minimax) mixed strategies via linear programming."""
        A = as_array(p.A, "A", 2)
        v, x, y, v2 = solve_zero_sum(A)
        out = Out({"value": v, "row_strategy": x, "col_strategy": y, "minimax_value_from_column_lp": v2,
                   "row_guarantee": float((x @ A).min()), "col_guarantee": float((A @ y).max()),
                   "equilibrium_assumptions": RATIONALITY + ["Zero-sum (strictly competitive) payoffs"]})
        out.check("minimax_theorem_holds", abs(v - v2) < 1e-7, [v, v2])
        out.check("strategies_guarantee_value", abs((x @ A).min() - v) < 1e-7 and abs((A @ y).max() - v) < 1e-7, None)
        return out

    # ------------------------------------------------------------------ dominance
    @algorithm("dominance_and_pure_equilibria", inputs=DominanceInputs,
               capabilities=["dominance_elimination", "pure_strategy_equilibria"],
               backend="iterated elimination (pure and LP-based mixed dominance) + best-response enumeration",
               complexity="O(rounds * (m n) LP)", assumptions=RATIONALITY)
    def dominance_and_pure_equilibria(self, p: DominanceInputs, ctx) -> Out:
        """Iterated elimination of strictly dominated strategies and all pure-strategy Nash equilibria."""
        A, B = _bimatrix(p.A, p.B)
        m, n = A.shape
        rl, cl = self._labels(p.row_labels, m, "r"), self._labels(p.col_labels, n, "c")
        R, C = list(range(m)), list(range(n))
        log = []

        def dominated(P, own, other, axis):
            # is strategy own[k] strictly dominated (by pure or mixed strategy over own \ {k})?
            for k in own:
                others = [j for j in own if j != k]
                if not others:
                    continue
                M = P[np.ix_(own, other)] if axis == 0 else P[np.ix_(other, own)].T
                row = M[own.index(k)]
                for j in others:
                    if np.all(M[own.index(j)] > row):
                        return k, f"pure strategy {j}"
                if p.mixed_dominance and len(others) >= 2:
                    Mo = np.array([M[own.index(j)] for j in others])
                    # max eps s.t. sigma^T Mo >= row + eps, sigma in simplex
                    c = np.zeros(len(others) + 1)
                    c[-1] = -1
                    A_ub = np.hstack([-Mo.T, np.ones((len(other), 1))])
                    r = optimize.linprog(c, A_ub=A_ub, b_ub=-row, A_eq=np.hstack([np.ones((1, len(others))), [[0]]]),
                                         b_eq=[1], bounds=[(0, None)] * len(others) + [(None, None)], method="highs")
                    if r.status == 0 and -r.fun > 1e-9:
                        return k, f"mixed strategy over {others}"
            return None

        changed = True
        while changed:
            ctx.check_cancelled()
            changed = False
            d = dominated(A, R, C, 0)
            if d:
                R.remove(d[0])
                log.append({"player": "row", "eliminated": rl[d[0]], "dominated_by": d[1]})
                changed = True
                continue
            d = dominated(B, C, R, 1)
            if d:
                C.remove(d[0])
                log.append({"player": "col", "eliminated": cl[d[0]], "dominated_by": d[1]})
                changed = True
        pure = [{"row": rl[i], "col": cl[j], "payoffs": [float(A[i, j]), float(B[i, j])]}
                for i in range(m) for j in range(n) if A[i, j] >= A[:, j].max() - 1e-12 and B[i, j] >= B[i, :].max() - 1e-12]
        out = Out({"elimination_log": log, "surviving_rows": [rl[i] for i in R], "surviving_cols": [cl[j] for j in C],
                   "dominance_solvable": len(R) == 1 and len(C) == 1, "pure_nash_equilibria": pure,
                   "equilibrium_assumptions": RATIONALITY})
        if len(R) == 1 and len(C) == 1:
            out.check("dominance_solution_is_nash", any(e["row"] == rl[R[0]] and e["col"] == cl[C[0]] for e in pure), None)
        return out

    # ------------------------------------------------------------------ n-player
    @algorithm("n_player_pure_nash", inputs=NPlayerInputs, capabilities=["n_player_games", "pure_strategy_equilibria"],
               backend="numpy exhaustive best-response check", complexity="O(n * prod(s_i))",
               assumptions=RATIONALITY)
    def n_player_pure_nash(self, p: NPlayerInputs, ctx) -> Out:
        """All pure-strategy Nash equilibria of a small n-player normal-form game."""
        try:
            U = np.asarray(p.payoffs, dtype=float)
        except (TypeError, ValueError):
            raise InputValidationError("payoffs must be a rectangular numeric array (n_players, s_1, ..., s_n)") from None
        n = U.shape[0]
        if U.size == 0 or U.ndim != n + 1:
            raise InputValidationError("payoffs must have shape (n_players, s_1, ..., s_n)")
        if U[0].size > 2_000_000:
            raise InputValidationError("too many strategy profiles")
        best = np.ones(U.shape[1:], bool)
        for i in range(n):
            best &= U[i] >= U[i].max(axis=i, keepdims=True) - 1e-12
        profiles = [tuple(int(k) for k in idx) for idx in np.argwhere(best)]
        labels = p.strategy_labels or [[f"s{k}" for k in range(U.shape[1 + i])] for i in range(n)]
        eqs = [{"profile": [labels[i][s] for i, s in enumerate(prof)], "payoffs": U[(slice(None), *prof)].tolist()}
               for prof in profiles]
        # Pareto-efficiency among equilibria
        for e in eqs:
            e["pareto_dominated_by_another_equilibrium"] = any(
                all(a >= b for a, b in zip(o["payoffs"], e["payoffs"], strict=True)) and o["payoffs"] != e["payoffs"] for o in eqs)
        return Out({"n_players": n, "pure_nash_equilibria": eqs, "n_equilibria": len(eqs),
                    "equilibrium_assumptions": RATIONALITY})

    # ------------------------------------------------------------------ IPD
    @algorithm("repeated_game_tournament", inputs=IPDInputs, capabilities=["repeated_games", "iterated_prisoners_dilemma",
               "strategic_simulation"], backend="numpy round-robin simulation (axelrod optional, not required)",
               deterministic=False, complexity="O(k^2 * rounds * repetitions)",
               assumptions=["Fixed, known number of rounds per match (end effects ignored by these strategies)",
                            "Noise flips intended moves independently"])
    def repeated_game_tournament(self, p: IPDInputs, ctx) -> Out:
        """Axelrod-style round-robin iterated prisoner's dilemma tournament."""
        T, R, P, S = p.payoffs
        if not (T > R > P > S and 2 * R > T + S):
            raise InputValidationError("payoffs must satisfy T > R > P > S and 2R > T + S")
        pay = {(1, 1): (R, R), (1, 0): (S, T), (0, 1): (T, S), (0, 0): (P, P)}
        rng = ctx.rng()
        names = list(p.strategies)
        k = len(names)
        M = np.zeros((k, k))
        coop = np.zeros(k)
        moves = np.zeros(k)
        for i in range(k):
            for j in range(i if p.self_play else i + 1, k):
                ctx.check_cancelled()
                si = sj = 0.0
                for _ in range(p.repetitions):
                    hi, hj, sti, stj = [], [], {}, {}
                    for _ in range(p.rounds):
                        a = _ipd_move(names[i], hi, hj, rng, sti)
                        b = _ipd_move(names[j], hj, hi, rng, stj)
                        if p.noise:
                            a = 1 - a if rng.random() < p.noise else a
                            b = 1 - b if rng.random() < p.noise else b
                        x, y = pay[(a, b)]
                        si += x
                        sj += y
                        hi.append(a)
                        hj.append(b)
                    coop[i] += sum(hi)
                    coop[j] += sum(hj)
                    moves[i] += len(hi)
                    moves[j] += len(hj)
                M[i, j] = si / (p.repetitions * p.rounds)
                M[j, i] = sj / (p.repetitions * p.rounds)
        opp = (k if p.self_play else k - 1)
        avg = M.sum(1) / opp
        order = np.argsort(-avg)
        out = Out({"strategies": names, "mean_payoff_per_round": dict(zip(names, avg.tolist(), strict=True)),
                   "ranking": [names[i] for i in order], "pairwise_mean_payoff": M,
                   "cooperation_rate": dict(zip(names, (coop / np.maximum(moves, 1)).tolist(), strict=True)),
                   "payoffs_TRPS": [T, R, P, S], "noise": p.noise,
                   "note": "Tournament rankings depend on the strategy population; they are not equilibrium predictions."})
        out.visualizations.append(viz.heatmap("Pairwise mean payoff (row vs column)", M.tolist(), x=names, y=names,
                                              colorscale="Viridis"))
        return out

    # ------------------------------------------------------------------ replicator
    @algorithm("replicator_dynamics", deterministic=False, inputs=ReplicatorInputs, capabilities=["evolutionary_game_theory",
               "replicator_dynamics", "evolutionarily_stable_strategies"],
               backend="scipy solve_ivp + nashpy symmetric equilibria + Haigh ESS test", requires=["nashpy"],
               complexity="O(steps * k^2) + enumeration",
               assumptions=["Infinite well-mixed population", "Payoff = reproductive fitness", "Random pairwise matching"])
    def replicator_dynamics(self, p: ReplicatorInputs, ctx) -> Out:
        """Integrate replicator dynamics and classify symmetric equilibria as ESS or not."""
        A = as_array(p.A, "A", 2)
        k = A.shape[0]
        if A.shape != (k, k) or k > 10:
            raise InputValidationError("A must be square (k <= 10)")
        labels = self._labels(p.labels, k, "s")
        x0 = as_array(p.x0, "x0", 1) if p.x0 is not None else np.full(k, 1.0 / k)
        if len(x0) != k or np.any(x0 < 0) or abs(x0.sum() - 1) > 1e-6:
            raise InputValidationError("x0 must be a distribution over strategies")

        def f(t, x):
            fit = A @ x
            return x * (fit - x @ fit)

        ts = np.linspace(0, p.t_final, p.n_points)
        sol = integrate.solve_ivp(f, (0, p.t_final), x0, t_eval=ts, rtol=1e-9, atol=1e-12)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eqs = support_enumeration(A, A.T)[0]
        sym = [x for x, y in eqs if np.allclose(x, y, atol=1e-8)]
        rng = ctx.rng()
        results = []
        for x in sym:
            fit = A @ x
            u = x @ fit
            S = np.flatnonzero(x > 1e-9)
            Bset = np.flatnonzero(fit >= u - 1e-9)
            if len(Bset) == len(S):
                if len(S) == 1:
                    ess, method = True, "strict Nash equilibrium (unique best reply) => ESS"
                else:
                    Z = np.zeros((k, len(S) - 1))
                    for c in range(len(S) - 1):
                        Z[S[c], c], Z[S[-1], c] = 1, -1
                    H = Z.T @ (A + A.T) / 2 @ Z
                    ess = bool(np.max(np.linalg.eigvalsh(H)) < -1e-10)
                    method = "Haigh criterion: A negative definite on the support tangent space"
            else:
                ys = [np.eye(k)[j] for j in Bset] + [np.abs(x + 0.05 * rng.normal(size=k) * (fit >= u - 1e-9)) for _ in range(500)]
                ys = [y / y.sum() for y in ys if not np.allclose(y / y.sum(), x)]
                ess = all(x @ A @ y > y @ A @ y + 1e-12 for y in ys)
                method = "numerical local-superiority check (non-regular equilibrium; not a proof)"
            results.append({"strategy": dict(zip(labels, x.tolist(), strict=True)), "payoff": float(u),
                            "is_ess": ess, "ess_test": method})
        out = Out({"t": sol.t, "trajectory": {lab: sol.y[i] for i, lab in enumerate(labels)},
                   "final_state": dict(zip(labels, sol.y[:, -1].tolist(), strict=True)),
                   "symmetric_equilibria": results, "ess": [r["strategy"] for r in results if r["is_ess"]],
                   "equilibrium_assumptions": ["Infinite well-mixed population", "Fitness = expected payoff"]})
        out.check("simplex_preserved", float(np.max(np.abs(sol.y.sum(0) - 1))) < 1e-6, None)
        out.visualizations.append(viz.line("Replicator dynamics", sol.t, {lab: sol.y[i] for i, lab in enumerate(labels)},
                                           "time", "frequency"))
        return out

    # ------------------------------------------------------------------ Moran
    @algorithm("moran_process", deterministic=False, inputs=MoranInputs, capabilities=["evolutionary_game_theory", "fixation_probability"],
               backend="exact birth-death formula (Nowak et al. 2004) + optional seeded simulation",
               complexity="O(N) exact; O(sims * N^2) simulation",
               assumptions=["Finite well-mixed population of size N", "Frequency-dependent Moran birth-death process",
                            "Fitness 1 - w + w * expected payoff (self-interaction excluded)"])
    def moran_process(self, p: MoranInputs, ctx) -> Out:
        """Fixation probability of a single mutant (strategy 0) in a resident population (strategy 1)."""
        A = as_array(p.A, "A", 2)
        if A.shape != (2, 2):
            raise InputValidationError("A must be 2x2")
        (a, b), (c, d) = A
        N, w = p.population, p.selection_intensity
        i = np.arange(1, N)
        fi = 1 - w + w * (a * (i - 1) + b * (N - i)) / (N - 1)
        gi = 1 - w + w * (c * i + d * (N - i - 1)) / (N - 1)
        if np.any(fi <= 0) or np.any(gi <= 0):
            raise InputValidationError("non-positive fitness: lower selection_intensity")
        ratios = np.cumprod(gi / fi)
        rho = float(1.0 / (1.0 + ratios.sum()))
        out: dict[str, Any] = {"fixation_probability": rho, "neutral_fixation": 1.0 / N,
                               "favoured_by_selection": rho > 1.0 / N,
                               "one_third_rule_applicable": "weak selection, large N",
                               "mutant_fitness": fi, "resident_fitness": gi}
        if p.n_simulations:
            rng = ctx.rng()
            fixed = 0
            for s in range(p.n_simulations):
                if s % 500 == 0:
                    ctx.check_cancelled()
                k = 1
                while 0 < k < N:
                    f_ = 1 - w + w * (a * (k - 1) + b * (N - k)) / (N - 1)
                    g_ = 1 - w + w * (c * k + d * (N - k - 1)) / (N - 1)
                    tot = k * f_ + (N - k) * g_
                    birth_mut = rng.random() < k * f_ / tot
                    death_mut = rng.random() < k / N
                    k += int(birth_mut) - int(death_mut)
                fixed += k == N
            est = fixed / p.n_simulations
            se = np.sqrt(max(est * (1 - est), 1e-12) / p.n_simulations)
            out.update({"simulated_fixation": est, "simulation_se": float(se)})
        o = Out(out)
        if p.n_simulations:
            o.check("simulation_agrees_with_exact", abs(out["simulated_fixation"] - rho) < 4 * out["simulation_se"] + 1e-3,
                    [rho, out["simulated_fixation"]], severity="warning")
        return o

    # ------------------------------------------------------------------ backward induction
    @algorithm("backward_induction", inputs=TreeInputs, capabilities=["extensive_form_games", "subgame_perfect_equilibrium"],
               backend="recursive backward induction", complexity="O(nodes)",
               assumptions=RATIONALITY + ["Perfect information (every information set is a singleton)", "Finite tree"])
    def backward_induction(self, p: TreeInputs, ctx) -> Out:
        """Subgame-perfect equilibrium of a finite perfect-information game tree."""
        strategy: dict[str, str] = {}
        ties: list[str] = []
        count = [0]

        def solve(node, path):
            count[0] += 1
            if count[0] > 200_000:
                raise InputValidationError("tree too large")
            if "payoffs" in node:
                u = np.asarray(node["payoffs"], float)
                if len(u) != p.n_players:
                    raise InputValidationError(f"terminal at {path} must have {p.n_players} payoffs")
                return u, []
            pl = node.get("player")
            ch = node.get("children") or []
            if not isinstance(pl, int) or not 0 <= pl < p.n_players or not ch:
                raise InputValidationError(f"decision node at {path} needs player index and children")
            name = str(node.get("name", path))
            best = None
            for c in ch:
                act = str(c.get("action"))
                u, path_ = solve(c.get("node", {}), f"{path}/{act}")
                if best is None or u[pl] > best[0][pl] + 1e-12:
                    best = (u, [act, *path_], act)
                elif abs(u[pl] - best[0][pl]) <= 1e-12:
                    ties.append(name)
            strategy[name] = best[2]
            return best[0], best[1]

        u, eq_path = solve(p.tree, "root")
        out = Out({"spe_strategy_profile": strategy, "equilibrium_path": eq_path, "equilibrium_payoffs": u,
                   "nodes_with_ties": sorted(set(ties)), "unique": not ties, "equilibrium_assumptions":
                   RATIONALITY + ["Sequential rationality at every node, including off the equilibrium path"]})
        if ties:
            out.warnings.append("Indifference at some nodes: the first maximizing action was selected; other SPE exist.")
        return out

    # ------------------------------------------------------------------ cooperative
    @algorithm("cooperative_game", inputs=CoopInputs, capabilities=["cooperative_games", "shapley_value", "core"],
               backend="exact Shapley enumeration (n <= 12) + core / least-core LP (HiGHS)",
               complexity="O(n 2^n)", assumptions=["Transferable utility", "Grand coalition forms",
                                                     "Characteristic function v(S) is known"])
    def cooperative_game(self, p: CoopInputs, ctx) -> Out:
        """Shapley value, Banzhaf index, core non-emptiness and least-core of a TU game."""
        n = len(p.players)
        idx = {pl: i for i, pl in enumerate(p.players)}
        v = np.zeros(1 << n)
        for key, val in p.values.items():
            mask = 0
            for name in [s.strip() for s in key.split(",") if s.strip()]:
                if name not in idx:
                    raise InputValidationError(f"unknown player {name!r} in coalition {key!r}")
                mask |= 1 << idx[name]
            v[mask] = val
        full = (1 << n) - 1
        fact = [math.factorial(k) for k in range(n + 1)]
        phi = np.zeros(n)
        banz = np.zeros(n)
        for S in range(1 << n):
            s = bin(S).count("1")
            for i in range(n):
                if not S >> i & 1:
                    mc = v[S | 1 << i] - v[S]
                    phi[i] += fact[s] * fact[n - s - 1] / fact[n] * mc
                    banz[i] += mc / 2 ** (n - 1)
        # least core: min eps s.t. x(S) >= v(S) - eps for proper S, x(N) = v(N)
        rows, rhs = [], []
        for S in range(1, full):
            rows.append([-(S >> i & 1) for i in range(n)] + [-1])
            rhs.append(-v[S])
        res = optimize.linprog(np.r_[np.zeros(n), 1], A_ub=np.array(rows) if rows else None, b_ub=np.array(rhs) if rows else None,
                               A_eq=np.array([[1] * n + [0]]), b_eq=[v[full]], bounds=[(None, None)] * (n + 1), method="highs")
        eps = float(res.x[-1]) if res.status == 0 else None
        in_core = all(sum(phi[i] for i in range(n) if S >> i & 1) >= v[S] - 1e-9 for S in range(1, full))
        superadd = all(v[S | T] >= v[S] + v[T] - 1e-9 for S in range(1 << n) for T in range(1 << n) if not S & T) if n <= 8 else None
        out = Out({"players": p.players, "shapley_value": dict(zip(p.players, phi.tolist(), strict=True)),
                   "banzhaf_index": dict(zip(p.players, banz.tolist(), strict=True)), "grand_coalition_value": float(v[full]),
                   "core_nonempty": eps is not None and eps <= 1e-9, "least_core_epsilon": eps,
                   "least_core_allocation": dict(zip(p.players, res.x[:n].tolist(), strict=True)) if res.status == 0 else None,
                   "shapley_in_core": in_core, "superadditive": superadd,
                   "solution_assumptions": ["Transferable utility", "Shapley axioms: efficiency, symmetry, dummy, additivity"]})
        out.check("efficiency", abs(phi.sum() - v[full]) < 1e-9, float(phi.sum()))
        out.visualizations.append(viz.bar("Shapley value", p.players, phi.tolist(), "value"))
        return out

    # ------------------------------------------------------------------ bargaining
    @algorithm("bargaining", inputs=BargainInputs, capabilities=["bargaining", "nash_bargaining_solution", "rubinstein"],
               backend="scipy SLSQP over the convex feasible set / Rubinstein closed form", complexity="O(vertices)",
               assumptions=["Nash axioms (Pareto, symmetry or given power, IIA, scale invariance)",
                            "Rubinstein: infinite-horizon alternating offers, complete information, player 1 proposes first"])
    def bargaining(self, p: BargainInputs, ctx) -> Out:
        """Nash bargaining solution or Rubinstein alternating-offers subgame-perfect split."""
        if p.model == "rubinstein":
            x1 = (1 - p.delta2) / (1 - p.delta1 * p.delta2)
            return Out({"model": "rubinstein", "proposer_share": x1 * p.pie, "responder_share": (1 - x1) * p.pie,
                        "agreement_in_first_period": True,
                        "limit_note": "As both discount factors -> 1 with equal patience the split -> 1/2.",
                        "equilibrium_assumptions": RATIONALITY + ["Unique SPE of the alternating-offers game"]})
        if not p.frontier or len(p.frontier) < 2:
            raise InputValidationError("nash model needs at least 2 frontier vertices")
        from scipy.spatial import ConvexHull

        V = as_array(p.frontier, "frontier", 2)
        d = np.asarray(p.disagreement, float)
        pts = np.vstack([V, d])
        cons = []
        if len(pts) >= 3:
            try:
                hull = ConvexHull(pts)
                for eq in hull.equations:
                    cons.append({"type": "ineq", "fun": lambda u, eq=eq: -(eq[:2] @ u + eq[2])})
            except Exception:  # noqa: BLE001 - degenerate (collinear) sets
                cons = []
        box = None
        if not cons:  # segment between two vertices
            a, b = V[0], V[-1]
            box = list(zip(np.minimum(a, b), np.maximum(a, b), strict=True))  # the segment, not the whole line
            # 2-D cross product written out: np.cross no longer accepts 2-vectors
            cons = [{"type": "eq", "fun": lambda u: (b - a)[0] * (u - a)[1] - (b - a)[1] * (u - a)[0]}]
        al = p.bargaining_power

        def neg(u):
            g = np.maximum(u - d, 1e-12)
            return -(al * np.log(g[0]) + (1 - al) * np.log(g[1]))

        best = None
        for start in [V.mean(0), *V]:
            x0 = np.maximum(start, d + 1e-6)
            if box is not None:
                x0 = np.clip(x0, [lo for lo, _ in box], [hi for _, hi in box])
            r = optimize.minimize(neg, x0, method="SLSQP", constraints=cons, bounds=box, options={"ftol": 1e-12, "maxiter": 500})
            if r.success and (best is None or r.fun < best.fun):
                best = r
        if best is None or np.any(best.x - d <= 1e-9 * max(1.0, float(np.abs(V).max()))):
            # the Nash solution needs a feasible point strictly better than the disagreement point for both players
            raise InputValidationError("no feasible point improving on the disagreement point for both players")
        u = best.x
        out = Out({"model": "nash", "solution": u, "gains_over_disagreement": u - d, "nash_product": float(np.prod(u - d)),
                   "bargaining_power": al, "equilibrium_assumptions": ["Nash bargaining axioms", "Convex, compact feasible set"]})
        return out

    # ------------------------------------------------------------------ learning dynamics
    @algorithm("learning_dynamics", inputs=LearningInputs, capabilities=["fictitious_play", "best_response_dynamics",
               "multi_agent_learning"], backend="numpy", complexity="O(iterations * m n)",
               assumptions=["Myopic players best-responding to beliefs (empirical frequencies or last play)",
                            "Convergence is guaranteed only for special classes (zero-sum, potential, 2x2 generic)"])
    def learning_dynamics(self, p: LearningInputs, ctx) -> Out:
        """Fictitious play or simultaneous best-response dynamics with convergence diagnostics."""
        A, B = _bimatrix(p.A, p.B)
        if p.dynamics == "hedge":
            return self._hedge(A, B, p, ctx)
        m, n = A.shape
        cr, cc = np.zeros(m), np.zeros(n)
        i, j = 0, 0
        cr[i] += 1
        cc[j] += 1
        hist, cycle_seen = [], {}
        cycle = None
        for t in range(1, p.iterations):
            if t % 5000 == 0:
                ctx.check_cancelled()
            if p.dynamics == "fictitious_play":
                i = int(np.argmax(A @ (cc / cc.sum())))
                j = int(np.argmax((cr / cr.sum()) @ B))
            else:
                i, j = int(np.argmax(A[:, j])), int(np.argmax(B[i, :]))
                if (i, j) in cycle_seen and cycle is None:
                    cycle = t - cycle_seen[(i, j)]
                cycle_seen.setdefault((i, j), t)
            cr[i] += 1
            cc[j] += 1
            if t % max(1, p.iterations // 200) == 0:
                hist.append((cr / cr.sum()).tolist())
        x, y = cr / cr.sum(), cc / cc.sum()
        regret = max((A @ y).max() - x @ A @ y, (x @ B).max() - x @ B @ y)
        out = Out({"dynamics": p.dynamics, "empirical_row": x, "empirical_col": y, "last_play": [i, j],
                   "epsilon_nash_gap": float(regret), "approximately_nash": bool(regret < p.tol),
                   "best_response_cycle_length": cycle, "row_frequency_history": hist,
                   "note": "Empirical frequencies of fictitious play converge to NE in zero-sum and potential games; "
                           "cycling (e.g. Shapley's game) is possible otherwise."})
        out.check("converged_to_epsilon_nash", regret < p.tol, float(regret), severity="warning")
        return out

    def _hedge(self, A: np.ndarray, B: np.ndarray, p: LearningInputs, ctx) -> Out:
        """Both players run Hedge (exponential weights) on full-information expected payoffs."""
        m, n = A.shape
        T = p.iterations
        ra, rb = float(A.max() - A.min()) or 1.0, float(B.max() - B.min()) or 1.0  # payoff ranges for scaling
        eta_r = p.learning_rate or float(np.sqrt(8 * np.log(max(m, 2)) / T))
        eta_c = p.learning_rate or float(np.sqrt(8 * np.log(max(n, 2)) / T))
        Ur, Uc = np.zeros(m), np.zeros(n)  # cumulative (unscaled) payoff of each pure action
        gain_r = gain_c = 0.0
        sx, sy = np.zeros(m), np.zeros(n)
        hist = []
        for t in range(T):
            if t % 5000 == 0:
                ctx.check_cancelled()
            wr = eta_r * Ur / ra
            wc = eta_c * Uc / rb
            x = np.exp(wr - wr.max())
            x /= x.sum()
            y = np.exp(wc - wc.max())
            y /= y.sum()
            ur, uc = A @ y, x @ B
            gain_r += float(x @ ur)
            gain_c += float(uc @ y)
            Ur += ur
            Uc += uc
            sx += x
            sy += y
            if t % max(1, T // 200) == 0:
                hist.append((sx / (t + 1)).tolist())
        reg_r, reg_c = float(Ur.max() - gain_r), float(Uc.max() - gain_c)
        bound_r = ra * float(np.sqrt(T * np.log(max(m, 2)) / 2)) if p.learning_rate is None else None
        bound_c = rb * float(np.sqrt(T * np.log(max(n, 2)) / 2)) if p.learning_rate is None else None
        xa, ya = sx / T, sy / T
        gap = max((A @ ya).max() - xa @ A @ ya, (xa @ B).max() - xa @ B @ ya)
        zero_sum = bool(np.allclose(A + B, 0))
        out = Out({"dynamics": "hedge", "iterations": T, "learning_rate": {"row": eta_r, "col": eta_c},
                   "external_regret": {"row": reg_r, "col": reg_c},
                   "average_regret": {"row": reg_r / T, "col": reg_c / T},
                   "regret_bound": {"row": bound_r, "col": bound_c,
                                    "formula": "range * sqrt(T ln k / 2) at eta = sqrt(8 ln k / T) "
                                               "(Cesa-Bianchi & Lugosi 2006, Thm 2.2)"},
                   "empirical_row": xa, "empirical_col": ya, "epsilon_nash_gap": float(gap),
                   "approximately_nash": bool(gap < p.tol), "row_frequency_history": hist, "zero_sum": zero_sum,
                   "note": "Time-averaged Hedge play converges to the coarse correlated equilibria; in zero-sum games "
                           "the averages are an epsilon-Nash equilibrium with epsilon <= (R_row + R_col) / T."})
        if bound_r is not None:
            out.check("regret_within_bound", reg_r <= bound_r + 1e-9 and reg_c <= bound_c + 1e-9,
                      {"row": [reg_r, bound_r], "col": [reg_c, bound_c]})
        if zero_sum:
            out.check("zero_sum_gap_within_regret", gap <= (reg_r + reg_c) / T + 1e-9, [gap, (reg_r + reg_c) / T])
        else:
            out.warnings.append("General-sum game: no-regret averages approach the coarse correlated equilibrium set, "
                                "not necessarily a Nash equilibrium.")
        out.check("converged_to_epsilon_nash", gap < p.tol, float(gap), severity="warning")
        return out


__all__ = ["GameTheoryEngine", "solve_zero_sum"]
