# Implementation plan

The initial build followed this plan. Live status is in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Phase 0: Foundations (done)
1. Repository assessment (empty apart from README). Greenfield monorepo: `packages/ucip` (Python core),
   `apps/web` (workbench), `apps/api`, `apps/worker`, `domains/`, `docs/`, `tests/`, `benchmarks/`, `examples/`.
2. Core contracts: `Engine` base class, `@algorithm` decorator, Pydantic input and parameter schemas,
   `EngineResult` with validation, uncertainty, provenance, visualizations and artifacts.
3. Safe expression parser (AST whitelist, never `eval`). Engine registry with built-in discovery and
   the `ucip.engines` entry points.
4. Reference engine (Numerical) plus the engine development guide, which the other engines follow.

## Phase 1: Runtime (done)
5. SQLite document store plus content-addressed artifact store (`UCIP_HOME`).
6. Job manager: priority queue, worker threads, optional process isolation with rlimits, timeouts,
   cancellation, caching by canonical hash, progress events, large-output externalisation.
7. Dataset registry: format detection, safe parsing (no pickle), profiling, versioned declarative transforms, `$ref` resolution.
8. Workflow DAG: validation, parallel levels, conditions, sweeps, retries, approvals, sub-workflows,
   checkpoint, resume, replay, versioning.
9. Hypothesis, model and experiment registries with governance rules.

## Phase 2: Engines (done to the levels shown in the catalog)
10. Forty engines implemented in parallel streams (math/statistics; networks/complex systems;
    decision/inference; advanced science), each with reference-solution tests.
11. Algorithm selector (rule-based, explainable).

## Phase 3: Interfaces (done)
12. FastAPI REST API (`/api/v1`): auth with API keys and roles, rate limiting, audit, SSE job events, PROV-JSON.
13. Python SDK (local and remote backends). CLI. MCP server (stdio, plus token-gated HTTP).
14. React workbench (20 pages) built with Vite and served by the API.

## Phase 4: Discovery and research (done, v1)
15. Ten-stage discovery pipeline built entirely from engine jobs, with held-out validation and baselines.
16. Pattern-oriented modeling with rejection ABC (Engine 40).
17. Research orchestrator: 18 roles, budgets, approval checkpoints, reproducibility audit, optional approval-gated LLM.
18. Platform knowledge graph (RDF, SPARQL read-only, SHACL).

## Phase 5: Domains, docs and delivery (done, v1)
19. Eleven domain plugins with synthetic datasets and workflows that run end to end.
20. Generated catalogs (engines, algorithms, dependency matrix). Benchmarks. Examples. Docker. CI.

## Next phases
See [ROADMAP.md](ROADMAP.md).
