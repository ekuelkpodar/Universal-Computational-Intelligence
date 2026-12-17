# UCIP Architecture

Universal Computational Intelligence Platform (Applied Insight). "Universal" refers to reusable
computational abstractions and extensibility. It does not claim that every scientific problem is
computable, identifiable or transferable across domains.

## Repository assessment (start of work)

The repository held one commit with a one-line `README.md`. There was no existing code, so no
Network Dynamics Engine or Universal Scientific Discovery Engine existed to reuse or adapt. Nothing was
deleted. The platform was initialized from scratch (see `IMPLEMENTATION_PLAN.md`).

## Layers

```mermaid
flowchart TB
  subgraph L1[1 Applications]
    WEB[Web workbench<br/>apps/web] ---|REST/SSE| API
    SDK[Python SDK<br/>ucip.sdk] ---|HTTP or in-process| API
    MCP[MCP server<br/>ucip.mcp] --> PLAT
    CLI[ucip CLI]
  end
  subgraph L2[2 Domain plugins]
    DOM[domains/*/domain.json<br/>ontology · units · workflows · datasets · rules]
  end
  subgraph L3[3 Discovery & decision intelligence]
    DISC[DiscoveryPipeline<br/>10 stages + pattern-oriented modeling]
    RES[ResearchOrchestrator<br/>18 agent roles, budgets, approvals]
    HYP[Hypothesis registry]
  end
  subgraph L4[4 Engine layer]
    ENG[40 engines · 422 algorithms<br/>ucip.engines.*]
  end
  subgraph L5[5 Shared runtime]
    REG[Engine registry<br/>entry points] --- JOBS[JobManager<br/>priorities · cache · isolation · timeouts]
    JOBS --- WF[Workflow DAG runner<br/>sweeps · conditions · approvals · checkpoints]
    SEL[Algorithm selector]
  end
  subgraph L6[6 Data & knowledge]
    STORE[(SQLite or PostgreSQL metadata<br/>+ content-addressed artifacts: files or S3)]
    DS[Dataset registry<br/>ingestion · profiling · versions]
    KG[RDF knowledge graph<br/>SPARQL · SHACL]
  end
  subgraph L7[7 Compute]
    CPU[Local CPU · forkserver-isolated worker processes]
    FUT[Planned: Ray/Dask clusters · GPU · MPI/HPC]
  end
  API[FastAPI /api/v1] --> PLAT[Platform facade]
  PLAT --> DISC & RES & JOBS & WF & DS & KG & HYP
  DOM --> REG
  DISC & RES --> JOBS
  WF --> JOBS --> ENG --> REG
  JOBS --> CPU
  DS & HYP & JOBS --> STORE
```

## Core contracts (`ucip.core`)

| Object | Purpose |
|---|---|
| `Engine` | Base class with `describe`, `list_capabilities`, `list_algorithms`, `get_input_schema`, `get_output_schema`, `get_parameter_schema`, `validate_input`, `estimate_resources`, `execute`, `validate_result`, `get_visualization_specs`, `health_check` |
| `@algorithm` | Declares one algorithm: pydantic input model, capabilities, backend, required modules, assumptions, maturity status, complexity |
| `EngineMetadata`, `AlgorithmMetadata` | Machine-readable description, including availability and missing optional modules |
| `EngineRequest` / `EngineResult` | Request (inputs, parameters, seed, dataset refs, timeout) and result (outputs, warnings, errors, assumptions, validation, uncertainty, visualizations, artifacts, provenance, duration) |
| `ExecutionContext` | Seeded RNG, progress callback, cooperative cancellation |
| `UncertaintyEstimate` | Standard uncertainty object with an explicit `kind` (confidence / credible / prediction interval, tolerance, ...) and `source` (aleatoric, epistemic, ...) |
| `ValidationResult` | Named checks with severity, giving a passed, warning or failed state |
| `ProvenanceRecord` | Activity, engine version, input hash, seed, package versions, platform, code revision. Exports W3C PROV-JSON |
| `systems.*` | Canonical, versioned representations: `SystemDefinition`, `Entity`, `Relationship`, `NetworkDefinition`, `TemporalNetwork`, `MultilayerNetwork`, `HypergraphDefinition`, `DynamicModel`, `EquationDefinition`, `Observation`, `Parameter`, `Constraint`, `ExperimentDefinition`, `Hypothesis`, `Evidence`, `ScientificModel` |
| `expressions` | `ast`-whitelisted parser for untrusted maths. It never calls `eval`/`sympify` on user text |

**Input convention:** in an algorithm's input model, fields without defaults are *inputs* and fields with
defaults are *parameters*. `get_parameter_schema` returns the second group.

## Execution path

1. A request arrives through the API, SDK, MCP, a workflow or the research orchestrator.
2. `JobManager.submit` resolves `{"$ref": "dataset:…"}` and `{"$ref": "node:…"}` references,
   computes a cache key (engine version, algorithm, inputs, parameters, seed) and, for deterministic or
   seeded requests, returns an earlier identical result.
3. A worker thread takes the highest-priority job. In `process` isolation it forks a child from a
   single-threaded forkserver that has the registry preloaded. The child starts its own process group,
   measures its baseline address space and applies `RLIMIT_AS` = baseline + the job's memory budget,
   `RLIMIT_CPU` = 2 × the timeout, and a numeric-thread cap. The supervisor kills the whole group on
   timeout or cancellation, and turns abnormal exits into a `failure_kind` (`timeout`, `cancelled`,
   `memory_limit`, `cpu_limit`, `crash`, `invalid_input`, `error`). The limits applied are stored on the job
   under `limits`. In `thread` mode cancellation and timeouts are cooperative and no memory limit applies.
4. `Engine.execute` validates input, runs the algorithm, wraps outputs, validation, uncertainty,
   visualizations and provenance, and catches every exception into a failed result.
5. Outputs over 2 MB move to content-addressed artifact storage, leaving a reference behind.

## Orchestration and recovery

Workflow runs, replays, discovery investigations and research projects coordinate many jobs. The API runs
them on `ucip.runtime.tasks.TaskRunner`, a bounded thread pool with a per-user cap, so requests return 202
at once and a burst of requests cannot create unbounded threads. Each record an orchestration or job drives
carries a `supervisor` tag (`host:pid:boot`). At startup the API and MCP servers call `Platform.recover()`,
which marks records whose supervising process has gone as interrupted (`failure_kind="interrupted"` for jobs).
Runs waiting for approval are left as they are, since they can be resumed.

## Workflows

`ucip.workflows.dag` holds DAGs of engine, approval and sub-workflow nodes, with implicit dependencies from
`node:` references. Levels run in parallel. A workflow can also use conditions (safe comparisons), parameter sweeps
(cartesian product, capped at 500), retries only for timeouts or crashed workers, a checkpoint after every level,
resume after approval, versioned definitions, and replay with an output-hash comparison. Cycles are rejected:
bounded iteration belongs to the research orchestrator, which runs explicit loops with budgets.

## Discovery and research

* `ucip.discovery.pipeline.DiscoveryPipeline` runs the 10 stages: question, profiling, structure, patterns,
  mechanism, calibration, simulation, validation, hypothesis comparison and report. Every computational
  step is an engine job, so every number in a report traces back to a job with provenance.
* `ucip.discovery.pom` implements pattern-oriented modeling with ABC rejection.
* `ucip.discovery.research.ResearchOrchestrator` runs deterministic multi-agent research with role-specific
  agents that call engines. It has budgets, termination conditions, human approval checkpoints and an
  optional LLM adapter (off by default).

## Persistence

`ucip.runtime.store.Store` keeps metadata as JSON documents in collections, on SQLite (WAL, default) or
PostgreSQL (`UCIP_DATABASE_URL`). Artifact bytes go to a `ucip.runtime.blobs.BlobStore`: content-addressed
files under `UCIP_HOME` by default, or S3-compatible object storage (`UCIP_ARTIFACT_STORE=s3://...`). See ADR-004.
`GET /api/v1/resources` reports which backends are in use, with any database password masked.

## Observability

* Metrics: `ucip.runtime.metrics` is a small dependency-free Prometheus registry, served at
  `GET /api/v1/metrics` (viewer role). It counts HTTP requests by method, route template and status, request
  and job durations, jobs submitted and finished (by engine, status and failure kind), cache hits, queue wait,
  queue depth, running jobs and workers. Route labels are templates such as `/api/v1/jobs/{job_id}`, so
  identifiers never become label values.
* Traces: with `opentelemetry-sdk` installed and `OTEL_EXPORTER_OTLP_ENDPOINT` set, each HTTP request and each
  job is a span. The submitting request's trace context is stored on the job record, so the job span (run
  later, possibly in another thread) joins the request's trace. Without the SDK the span helpers do nothing.

## Interfaces

* REST: `ucip.api.app.create_app` — `/api/v1` with OpenAPI at `/api/v1/docs` and SSE job progress.
* SDK: `ucip.sdk.UCIP.local()` / `UCIP.connect(url, key)`, with the same methods for both.
* MCP: `ucip-mcp` (stdio, or streamable HTTP with a bearer token), 16 tools.
* Web: `apps/web` (React/TypeScript), served by the API at `/` once built.
