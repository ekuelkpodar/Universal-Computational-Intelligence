# Engine 40 — Autonomous Research Engine (`autonomous_research`)

**Status: PARTIAL.** This is decision support. Humans approve consequential steps and interpret results.

## Problem solved
Bounded research automation building blocks: pattern-oriented modelling with approximate Bayesian
computation, multi-criteria ranking of candidate models, and deterministic research planning. The
role-based orchestration loop (18 roles, budgets, approval checkpoints) lives in
`ucip.discovery.research` and is exposed at `/api/v1/research`. See `docs/USER_GUIDE.md`.

## Algorithms
| id | what it does |
|---|---|
| `pattern_oriented_modeling` | Simulates an ODE model over priors and scores each draw against several observed patterns (mean, final value, extrema, timing, dominant period, peak count…). Reports per-pattern acceptance, the most constraining patterns, the jointly accepted set and a rejection-ABC posterior (mean, sd, 95% interval, contraction). |
| `rank_candidates` | Pareto front over error, complexity and optional stability, plus a knee-point recommendation. |
| `research_plan` | Builds a staged plan from a dataset profile and objective, using the method selector. |

## Validation benchmark
POM/ABC on logistic growth N′ = rN(1 − N/K) with r = 0.8, K = 100: the true parameters lie inside the 95% ABC
posterior intervals. Pareto ranking recovers the known non-dominated set. See
`tests/engines/test_autonomous_research.py`.

## Governance
- Hypotheses produced by research runs start as `proposed` and can never be marked proven.
- The optional LLM proposer (Anthropic adapter) runs only after the `external_llm` approval. Its output is
  recorded with `origin=llm` and is never treated as evidence.

## Known limitations
- No literature retrieval. References are recorded only when the user supplies them.
- Orchestration is rule-based. LLM use is optional, approval-gated and limited to proposing hypotheses.
- ABC uses rejection sampling (no SMC-ABC) and may need many simulations for tight posteriors.

## Planned
SMC-ABC, an active-learning experiment-selection loop, approval-gated literature retrieval connectors.
