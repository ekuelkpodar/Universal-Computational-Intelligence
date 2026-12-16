# Engine 30 — Game Theory Engine (`game_theory`)

Strategic interaction analysis: Nash equilibria of bimatrix games (support/vertex enumeration, Lemke-Howson via nashpy), zero-sum minimax by LP, dominance elimination and pure equilibria, n-player pure equilibria, iterated prisoner's dilemma tournaments, replicator dynamics with ESS tests, Moran fixation probabilities, subgame-perfect equilibria by backward induction, Shapley value and core, Nash/Rubinstein bargaining, and fictitious-play / best-response learning dynamics.

## Problem solved

Analyses strategic interaction: equilibria of normal-form games, zero-sum value, dominance, n-player pure equilibria, repeated games and tournaments, evolutionary dynamics (replicator, ESS, Moran fixation), extensive-form games with perfect information, cooperative games (Shapley, core), bargaining and learning dynamics.

## Scientific & mathematical foundations

- **Nash equilibrium**: mutual best responses; support enumeration and vertex enumeration (complete for non-degenerate games), Lemke-Howson (one equilibrium per starting label).
- **Zero-sum games**: von Neumann minimax theorem; value and optimal mixed strategies by linear programming.
- **Dominance**: iterated elimination of strictly dominated strategies, including domination by mixed strategies (LP test).
- **Evolutionary game theory**: replicator equation `x_i' = x_i ((A x)_i - x^T A x)`; ESS (Maynard Smith; Haigh's criterion); Moran process fixation probabilities (Nowak et al. 2004).
- **Extensive form**: subgame-perfect equilibrium by backward induction.
- **Cooperative games**: Shapley value (exact enumeration), Banzhaf index, core and least-core (LP).
- **Bargaining**: Nash bargaining solution (generalized with bargaining power), Rubinstein alternating offers `(1 - d2)/(1 - d1 d2)`.
- **Learning**: fictitious play and best-response dynamics.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `nash_equilibria` | nashpy (support enumeration, vertex enumeration, Lemke-Howson) | nashpy | implemented |
| `zero_sum_minimax` | scipy.optimize.linprog (HiGHS) | — | implemented |
| `dominance_and_pure_equilibria` | iterated elimination (pure and LP-based mixed dominance) + best-response enumeration | — | implemented |
| `n_player_pure_nash` | numpy exhaustive best-response check | — | implemented |
| `repeated_game_tournament` | numpy round-robin simulation (axelrod optional, not required) | — | implemented |
| `replicator_dynamics` | scipy solve_ivp + nashpy symmetric equilibria + Haigh ESS test | nashpy | implemented |
| `moran_process` | exact birth-death formula (Nowak et al. 2004) + optional seeded simulation | — | implemented |
| `backward_induction` | recursive backward induction | — | implemented |
| `cooperative_game` | exact Shapley enumeration (n <= 12) + core / least-core LP (HiGHS) | — | implemented |
| `bargaining` | scipy SLSQP over the convex feasible set / Rubinstein closed form | — | implemented |
| `learning_dynamics` | numpy | — | implemented |

## Package integrations

nashpy, numpy, scipy. Optional/planned: axelrod, OpenSpiel, gambit.

Primary packages: nashpy, numpy, scipy. Optional / not required: axelrod, openspiel, gambit.

## Inputs

Payoff matrices `A` (row player) and `B` (column player; default `-A`), n-player payoff arrays, strategy lists and payoff tuples `(T, R, P, S)` for repeated prisoner's dilemmas, game trees `{player, children: [{action, node}]}` / `{payoffs}`, coalition values `{'A,B': v}`.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint.

## Output interpretation

Equilibria with strategy profiles, payoffs and whether the list is exhaustive or a subset (Lemke-Howson), game values, eliminated strategies and survivors, tournament scores, trajectories and ESS classification, fixation probabilities vs neutral 1/N, SPE paths, Shapley values and core feasibility, bargaining splits. Every result restates the rationality and common-knowledge assumptions.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Players are rational expected-payoff maximizers
- Common knowledge of rationality and of the game (payoffs, strategies)
- Payoffs are von Neumann-Morgenstern utilities

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `nash_equilibria`: exponential in game size (enumeration); Lemke-Howson worst-case exponential
- `zero_sum_minimax`: polynomial (LP)
- `dominance_and_pure_equilibria`: O(rounds * (m n) LP)
- `n_player_pure_nash`: O(n * prod(s_i))
- `repeated_game_tournament`: O(k^2 * rounds * repetitions)
- `replicator_dynamics`: O(steps * k^2) + enumeration
- `moran_process`: O(N) exact; O(sims * N^2) simulation
- `backward_induction`: O(nodes)
- `cooperative_game`: O(n 2^n)
- `bargaining`: O(vertices)
- `learning_dynamics`: O(iterations * m n)

## Known limitations

- Support/vertex enumeration are exponential and limited to small games; they assume non-degenerate games for completeness.
- Extensive-form analysis covers perfect information only.
- Shapley value is exact up to 12 players (2^n coalitions).

## Example use cases

- Market entry deterrence (backward induction)
- Security games (zero-sum minimax)
- Evolution of cooperation (tournaments, replicator dynamics)
- Fair cost allocation (Shapley value)

Example request:

```json
{
  "engine_id": "game_theory",
  "algorithm_id": "nash_equilibria",
  "inputs": {
    "A": [[2, 0], [0, 1]],
    "B": [[1, 0], [0, 2]]
  },
  "parameters": {"method": "support_enumeration"},
  "seed": 0
}
```

## Validation benchmark

Matching pennies (1/2, 1/2) with value 0; prisoner's dilemma unique NE (D, D); battle of the sexes three equilibria; rock-paper-scissors uniform; Rubinstein split (1-d2)/(1-d1 d2).

`tests/engines/test_game_theory.py` (12 test cases): matching pennies (1/2, 1/2) value 0; prisoner's dilemma unique (D, D) and dominance solvability; battle of the sexes three equilibria with mixed (2/3, 1/3) by two enumeration methods; RPS uniform; tournaments; replicator/ESS; Moran fixation vs exact formula; backward induction; Shapley/core; Rubinstein split; fictitious play convergence.

## Implementation status

Engine status: **partial**. Implemented algorithms: 11 (table above).

Planned (not implemented):

- nucleolus
- coalition formation / stable partitions
- imperfect-information extensive games (OpenSpiel adapter)
- correlated equilibria
- axelrod library adapter
- Bayesian games
