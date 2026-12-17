# Architecture Decision Records

## ADR-001 — One Python distribution with subpackages instead of eight distributions
**Context.** The specification suggests `packages/ucip-core`, `ucip-engines`, `ucip-runtime`, and so on.
**Decision.** Ship one distribution, `ucip`, at `packages/ucip/src/ucip`, with subpackages `core`,
`engines`, `runtime`, `workflows`, `discovery`, `knowledge`, `sdk`, `mcp`, `api` and `domains`. Optional
dependency groups (`pyproject.toml` extras) supply the modularity that matters for installation.
**Consequences.** It installs and versions as one unit, and imports stay simple. The core has no
dependency on engines, and engines depend only on `ucip.core`, so the package can be split later without
code changes. Third-party engines are already separate distributions, registered through entry points.

## ADR-002 — Engines are logical capabilities, not microservices
Each engine is a Python module and class. Isolation happens per job (an isolated worker process), not
per engine. This avoids running 40 services while still protecting the API from crashes and runaway memory
in native code.

## ADR-003 — Single input model per algorithm; defaults mark parameters
One pydantic model per algorithm keeps engine code short and the JSON Schema complete for generated forms.
`get_parameter_schema` derives the parameter subset (the fields with defaults).

## ADR-004 — SQLite + content-addressed files for local mode
Local mode must need no infrastructure. The store exposes a narrow document-collection interface, so the same
code runs on two metadata backends and two artifact backends (added 2026-12-16):

* Metadata: SQLite (WAL, `BEGIN IMMEDIATE` per write transaction) or PostgreSQL (`UCIP_DATABASE_URL`, psycopg 3
  with a connection pool). Documents stay JSON text in a `payload` column in both, so no schema migration
  is needed between them. Read-modify-write goes through `Collection.modify`, which locks the row
  (`SELECT ... FOR UPDATE` on PostgreSQL) so concurrent API replicas cannot lose updates. The contract tests in
  `tests/unit/test_store_backends.py` run against both, and CI runs the whole suite on a PostgreSQL 16 service.
* Artifacts: a local directory or S3-compatible object storage (`UCIP_ARTIFACT_STORE`), addressed by SHA-256
  and verified on every read.

Several server processes can share one PostgreSQL store. Each records a heartbeat; recovery at startup only
marks another host's jobs interrupted when its heartbeat is older than `UCIP_HEARTBEAT_STALE_S`. With
`UCIP_SHARED_QUEUE=1` the job queue lives in the store too: submitted jobs wait as `queued` rows and every
replica's workers claim the next one (lowest priority number, then oldest) with `SELECT ... FOR UPDATE SKIP
LOCKED` on PostgreSQL or the exclusive write transaction on SQLite, so each job runs exactly once, queued jobs
survive restarts, and a cancel sent to any replica reaches the one running the job (polled every
`UCIP_QUEUE_POLL_S`). A database queue was chosen over Redis because it needs no further infrastructure and
keeps the job record and its queue entry in one transaction; polling makes it unsuitable for very high job
rates. A job runs under the settings of the server that claims it (isolation, memory and output limits), so
servers sharing a queue must use the same configuration; servers without the shared queue keep their own jobs.
Rate limits remain per process: with N replicas set `UCIP_RATE_PER_S` to the total divided by N.
`ucip migrate-store` (`ucip.runtime.migrate`) copies a stopped store into an empty one (SQLite to PostgreSQL, or
back for a local backup, and artifact bytes between a directory and S3), keeping ids and timestamps, and
verifies row counts, per-table digests and each artifact's SHA-256.

## ADR-005 — Safe expression language instead of code execution
Users write models as mathematical expressions (ODE right-hand sides, objectives, constraints, conditions).
The parser walks the Python AST against a whitelist and builds SymPy objects directly. There is no `eval`,
`sympify` or pickle. Size, node-count and exponent limits block resource-exhaustion inputs.

## ADR-006 — Workflows are DAGs; iteration lives in the orchestrator
Unmanaged cycles make provenance and termination hard to reason about. Sweeps cover parameter iteration.
Adaptive loops (iterative experimentation) belong to the research orchestrator, which has explicit budgets
and termination conditions.

## ADR-007 — Deterministic research orchestrator; LLM optional
A deterministic, rule-based orchestrator implements the research agents (planning, data quality, statistics,
networks, causal, discovery, simulation, validation, critique, reproducibility, report, and so on). It runs
without an API key and is fully reproducible. LangGraph, OpenAI Agents SDK and DSPy were not adopted: they
add moving parts without adding computational capability here. A provider-independent `LLMProvider`
(Anthropic SDK; OpenAI-compatible endpoint for local models) can be enabled for conjecture generation and
narrative text. Anything it produces is labeled `origin="llm"` and never counted as evidence.

## ADR-008 — Forkserver-isolated worker processes
`fork` from a multithreaded server process risks deadlocks, and `spawn` re-imports the scientific stack for
every job (seconds). A single-threaded forkserver preloads the registry once, so children start fast and
safely. Children get `RLIMIT_AS`/`RLIMIT_CPU` and are killed on timeout or cancellation.

## ADR-009 — Honest maturity labels enforced by the runtime
Every engine and algorithm carries an `ImplementationStatus`. `PLANNED` algorithms cannot run. Algorithms
with missing optional modules report `available=false` and the missing modules. Status documents are
generated from the registry (`ucip catalog`), so they cannot drift from the code.

## ADR-010 — Hypothesis status transitions are constrained
The hypothesis registry enforces a transition graph. `provisionally_supported` requires supporting evidence.
`independently_replicated` requires supporting evidence from at least two independent sources. No path leads
to "proven".

## ADR-011 — No separate workflow orchestrator (Prefect/Temporal) yet
The local DAG runner covers the requirements of Phases 0–5. Adding Prefect or Temporal now would mean two
overlapping orchestrators. Revisit when distributed execution (Phase 6) needs durable cross-host scheduling.

## ADR-012 — Local mode runs without authentication only when no keys are configured
When no API keys are configured, the server runs in "local development" mode with an admin principal,
and `/health` says so. Configuring any key (environment variable or admin-created) turns on
authentication for every route except `/health`. The Docker Compose file requires keys.
