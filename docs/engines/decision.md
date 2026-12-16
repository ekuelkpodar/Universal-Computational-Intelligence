# Engine 12 — Decision Engine (`decision`)

Decision analysis: multi-criteria ranking (weighted sum, TOPSIS, VIKOR, PROMETHEE II), AHP with consistency ratio, decision trees with expected value / utility rollback, criteria under uncertainty, risk measures (VaR, CVaR, exponential utility), MDP and small POMDP solvers, scenario analysis, cost-benefit analysis (NPV, BCR, IRR, budgeted portfolios) and weight sensitivity (tornado data, rank-reversal thresholds, rank acceptability).

## Problem solved

Supports structured choices among alternatives: multi-criteria ranking, pairwise-comparison weighting, decision trees under risk, decisions under deep uncertainty, risk measures, sequential decisions (MDP/POMDP), scenario analysis, cost-benefit analysis and sensitivity of recommendations to weights.

## Scientific & mathematical foundations

- **MCDA**: weighted sum (additive value theory, requires preferential independence), TOPSIS (closeness to ideal/anti-ideal points), VIKOR (compromise ranking with group utility S and individual regret R), PROMETHEE II (outranking with preference functions, net flows).
- **AHP**: principal eigenvector of a reciprocal pairwise matrix; consistency index `CI = (lambda_max - n)/(n - 1)` and ratio `CR = CI/RI` (Saaty random index), CR < 0.1 acceptable.
- **Decision trees**: expected-value / expected-utility rollback (exponential CARA utility), certainty equivalents and risk profiles.
- **Uncertainty criteria**: maximin (Wald), maximax, Hurwicz, minimax regret (Savage), Laplace.
- **Risk measures**: VaR, CVaR (expected shortfall), certainty equivalents.
- **MDP**: Bellman optimality, value iteration and policy iteration (exact policy evaluation).
- **POMDP**: Bayes belief updates; point-based value iteration (PBVI) and QMDP approximations.
- **Cost-benefit**: NPV, benefit-cost ratio, IRR (Brent root finding), payback; budget-constrained project selection as a MILP.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `mcda_rank` | numpy (weighted sum, TOPSIS, VIKOR, PROMETHEE II); TOPSIS cross-checked with pymcdm | — | implemented |
| `ahp` | numpy eigen-decomposition (Saaty) / geometric mean | — | implemented |
| `decision_tree` | recursive rollback (numpy) | — | implemented |
| `uncertainty_criteria` | numpy | — | implemented |
| `risk_sensitive` | numpy | — | implemented |
| `mdp` | numpy value iteration / exact policy iteration | — | implemented |
| `pomdp` | numpy: Bayes belief filter + point-based value iteration (PBVI) or QMDP | — | implemented |
| `scenario_analysis` | numpy | — | implemented |
| `cost_benefit` | numpy + scipy (brentq IRR, milp portfolio) | — | implemented |
| `weight_sensitivity` | numpy (one-at-a-time perturbation, weight scans, Dirichlet Monte Carlo) | — | implemented |

## Package integrations

numpy, scipy (brentq, milp), pymcdm (TOPSIS cross-check). Optional/planned: pymdptoolbox, pomdp-py.

Primary packages: numpy, scipy, pymcdm. Optional / not required: pymdptoolbox, pomdp-py.

## Inputs

Decision matrices (alternatives x criteria) with `criteria_types` (benefit/cost) and weights; pairwise comparison matrices; recursive trees of decision/chance/terminal nodes; payoff tables; transition/reward arrays for MDPs and observation models for POMDPs; cash-flow streams.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint.

## Output interpretation

Rankings and scores with the method used, consistency ratios, optimal policies and value functions, certainty equivalents, risk profiles, NPV/IRR tables, and weight-sensitivity results (tornado data, rank-reversal thresholds, rank acceptability from Dirichlet sampling). Each result includes a decision frame (objectives, constraints, assumptions, trade-offs).

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Criteria are preferentially independent for additive (weighted-sum) aggregation
- Probabilities are given (subjective or frequentist) and outcomes are on a common scale
- Decision outputs are conditional on the stated objectives and weights

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `mcda_rank`: O(m n) (O(m^2 n) PROMETHEE)
- `ahp`: O(n^3)
- `decision_tree`: O(nodes)
- `uncertainty_criteria`: O(actions * states)
- `risk_sensitive`: O(samples log samples)
- `mdp`: O(A S^2) per sweep; O(S^3) per PI step
- `pomdp`: O(H |B| A Z S^2 |Gamma|)
- `scenario_analysis`: O(options * scenarios)
- `cost_benefit`: O(k T); MILP for budgets
- `weight_sensitivity`: O(n * grid * cost(method) + n_mc * cost(method))

## Known limitations

- MCDA rankings depend on normalisation and weights; TOPSIS and VIKOR can show rank reversal when alternatives are added or removed.
- POMDP solvers are restricted to tiny problems (<= 8 states); PBVI and QMDP are approximations.
- Decision-tree utilities support risk-neutral and exponential (constant absolute risk aversion) only.

## Example use cases

- Supplier selection with TOPSIS and sensitivity analysis
- Weighting policy criteria with AHP
- R&D go/no-go decision tree
- Maintenance policy as an MDP
- Public project NPV screening

Example request:

```json
{
  "engine_id": "decision",
  "algorithm_id": "mcda_rank",
  "inputs": {
    "matrix": [[3, 0], [4, 4], [0, 3]],
    "weights": [0.6, 0.4]
  },
  "parameters": {"method": "topsis"},
  "seed": 0
}
```

## Validation benchmark

Hand-computed TOPSIS example (closeness coefficients to 1e-6, cross-checked with pymcdm); AHP CR = 0 for a perfectly consistent matrix; MDP value iteration equals policy iteration; tiger POMDP listens at the uniform belief.

`tests/engines/test_decision.py` (12 tests): hand-computed TOPSIS closeness [0.512996, 1, 0.330296] cross-checked with pymcdm; dominance respected by all MCDA methods; AHP CR = 0 for consistent matrices and > 0.1 flagged; decision-tree rollback; MDP VI = PI; tiger POMDP; cost-benefit and sensitivity analyses.

## Implementation status

Engine status: **implemented**. Implemented algorithms: 10 (table above).

Planned (not implemented):

- ELECTRE family
- fuzzy AHP
- multi-attribute utility elicitation
- value of information (EVPI/EVSI) for general trees
- large-scale POMDP (SARSOP) via pomdp-py
