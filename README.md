# Universal Computational Intelligence Platform (UCIP)

**Applied Insight**: a composable scientific computing platform. It provides 40 computational
engines behind one standard interface, a workflow engine, a governed discovery pipeline, bounded
research orchestration, a knowledge graph, a REST API, a Python SDK, an MCP server and a web workbench.

UCIP runs established scientific libraries (SciPy, statsmodels, scikit-learn, NetworkX, CVXPY,
OR-Tools, Z3, rdflib, PySINDy, SALib and others) behind validated schemas. Every result carries
validation checks, uncertainty, assumptions and W3C-PROV provenance, and it can be reproduced
exactly from its record.

> **Status: research software (v0.1).** It is not production-certified. See
> [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) for what is implemented, partial,
> optional or planned, and [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md) for known gaps.

## See it in action

The web workbench is the easiest way in: no code needed. Its home page explains what the platform does,
offers eight plain-language tasks ("Work with equations", "Simulate a system", "Find cause and effect"…)
and shows how each result is checked.

![UCIP workbench home page: a short introduction, buttons to start, and eight task cards](docs/images/screenshots/home.png)

<table>
  <tr>
    <td width="50%"><img src="docs/images/screenshots/math-lab.png" alt="Mathematical laboratory: derivative and series expansion rendered as equations"></td>
    <td width="50%"><img src="docs/images/screenshots/ode-solver.png" alt="ODE solver: a predator-prey model with time series and phase portrait"></td>
  </tr>
  <tr>
    <td><b>Work with equations.</b> Type an expression and click an action; each answer is rendered as maths and saved as a job.</td>
    <td><b>Simulate a system.</b> Pick an example such as Lotka–Volterra, press Solve, and read the trajectories and phase portrait.</td>
  </tr>
  <tr>
    <td><img src="docs/images/screenshots/job.png" alt="Job record: validation checks passed, assumptions and uncertainty"></td>
    <td><img src="docs/images/screenshots/engines.png" alt="Engine Explorer: searchable cards for all 40 engines with honest status labels"></td>
  </tr>
  <tr>
    <td><b>See how a result was checked.</b> Every run lists its validation checks, assumptions, uncertainty and provenance, and can be reproduced.</td>
    <td><b>Browse all 40 engines.</b> Search and filter by subject, data type or status; labels say plainly what is implemented, partial or planned.</td>
  </tr>
</table>

<details>
<summary>Dark theme</summary>

![UCIP workbench home page in the dark theme](docs/images/screenshots/home-dark.png)

</details>

To open it yourself, run `ucip serve` and visit http://127.0.0.1:8000 (see [Quick start](#quick-start)).
A hosted copy runs at https://app.universalcomputationalintelligence.com (an access key is required), with a
short introduction at https://universalcomputationalintelligence.com; see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

```mermaid
flowchart LR
  subgraph Interfaces
    W[Web workbench] --- API[REST API /api/v1] --- SDK[Python SDK] --- MCP[MCP server] --- CLI
  end
  Interfaces --> RT[Runtime: jobs · cache · isolation · provenance]
  RT --> REG[Engine registry]
  REG --> E[40 engines]
  RT --> WF[Workflow DAGs]
  RT --> DS[Datasets]
  RT --> HR[Hypotheses · models · experiments]
  RT --> KG[Knowledge graph]
  DISC[Discovery pipeline · research orchestrator] --> RT
  DOM[Domain plugins] --> REG
```

## Quick start

```bash
# Python 3.11–3.13
pip install -e ".[all]"            # or: uv pip install -e ".[all]"
ucip engines                       # list engines and backend availability
ucip run numerical quad '{"expression": "exp(-x^2)", "lower": -3, "upper": 3}'
                                   # prints the result as JSON; exit 0 succeeded, 1 the run failed
                                   # (its errors say why), 2 a mistake in the command line
ucip serve                         # API + workbench on http://127.0.0.1:8000 (local-dev mode: no keys set);
                                   # the workbench home page walks you through a first calculation
```

Python SDK:

```python
from ucip.sdk import UCIP

u = UCIP.local()                                   # or UCIP.connect("http://host:8000", api_key="...")
r = u.run("numerical", "ode_solve", equations={"x": "v", "v": "-x"},
          initial_conditions={"x": 1, "v": 0}, t_span=[0, 10])
print(r.outputs["y"]["x"][-1], r.job["result"]["validation"]["state"])
u.reproduce(r.job["id"])                           # re-executes without cache, compares hashes

ds = u.upload("data.csv")
inv = u.investigate("What governs these dynamics?", dataset_id=ds["id"])
print(inv["report_markdown"])
```

Twenty runnable demonstrations are in [`examples/`](examples) (scripts that assert their scientific claims)
and [`notebooks/`](notebooks) (generated from the scripts by `python scripts/make_notebooks.py`).

## Install options

| Extra | Adds |
|---|---|
| *(core)* | numpy, scipy, sympy, mpmath, pandas, pydantic, networkx |
| `statistical`, `machine-learning`, `causal`, `probability` | statsmodels, scikit-learn, causal-learn, emcee |
| `graph`, `simulation`, `optimization` | igraph, simpy, mesa, cvxpy, ortools, highspy |
| `knowledge`, `reasoning` | rdflib, pyshacl, owlrl, z3-solver, python-sat |
| `scientific-discovery`, `control`, `signal`, `complexity`, `topological` | pysindy, pydmd, control, filterpy, pywavelets, nolds, antropy, ripser, persim |
| `api`, `mcp` | fastapi, uvicorn, sse-starlette, httpx, mcp |
| `postgres`, `s3`, `observability` | psycopg + psycopg-pool, boto3, opentelemetry-sdk + OTLP exporter |
| `all` | everything above |

Algorithms whose optional backend is missing report `available: false` with the missing package
names. They are never silently replaced.

## Docker

```bash
export UCIP_API_KEYS="$(openssl rand -hex 24):admin:me"   # required by docker-compose
docker compose up --build                                 # API + workbench on :8000
docker compose --profile mcp up ucip-mcp                  # optional MCP over HTTP (needs UCIP_MCP_TOKEN)
```

The container runs as a non-root user on a read-only root filesystem, with all capabilities dropped
and jobs in process isolation with resource limits.

## Configuration

| Variable | Meaning |
|---|---|
| `UCIP_HOME` | data directory (default `~/.ucip`): SQLite store and content-addressed artifacts, unless the two settings below point elsewhere |
| `UCIP_API_KEYS` | `key:role[:name],...` with roles `viewer` < `researcher` < `admin`. If unset, local-dev mode applies (bind to localhost only) |
| `UCIP_ISOLATION` | `process` (default for the server: forkserver, rlimits, killable) or `thread` |
| `UCIP_MAX_JOB_MEMORY_MB` | largest memory budget a caller may request per job (default 16384). The default budget is 4096 MB above the worker's baseline |
| `UCIP_WORKER_THREADS` | numeric-library threads per isolated worker (default: CPUs ÷ job workers) |
| `UCIP_INDUSTRIAL_ENDPOINTS` | comma-separated `opc.tcp://`, `mqtt://` or `mqtts://` endpoints the read-only digital twin connectors may reach (default: none). Each run also needs the `external_connection` approval |
| `UCIP_MAX_OUTPUT_ELEMENTS` | arrays in engine outputs larger than this are stored as `.npy` artifacts instead of inline JSON (default 1000000) |
| `UCIP_MAX_ORCHESTRATIONS`, `UCIP_MAX_ORCHESTRATIONS_PER_OWNER` | concurrent workflow/discovery/research runs in total (8) and per user (4) |
| `UCIP_DATABASE_URL` | `postgresql://user@host:port/db` to keep metadata in PostgreSQL instead of SQLite (needs the `postgres` extra). Put the password in `PGPASSWORD` or `~/.pgpass` rather than the URL; status pages mask it either way. To move an existing SQLite store, stop the server and run `ucip migrate-store --target-database-url postgresql://...` (add `--target-artifacts s3://...` to move artifact bytes too) |
| `UCIP_DB_POOL_SIZE`, `UCIP_DB_CONNECT_TIMEOUT_S` | PostgreSQL connection pool size per process (10) and connect timeout (15 s) |
| `UCIP_ARTIFACT_STORE` | `file://<dir>` (default `UCIP_HOME/artifacts`) or `s3://<bucket>/<prefix>` (needs the `s3` extra; credentials come from boto3's standard chain, never from UCIP) |
| `UCIP_S3_ENDPOINT_URL` | endpoint for MinIO, Ceph or another S3-compatible service |
| `UCIP_SHARED_QUEUE`, `UCIP_QUEUE_POLL_S` | `1` to keep the job queue in the store, so every server sharing it runs jobs submitted to any of them and queued jobs survive restarts (default off: each server runs its own jobs); idle workers check the queue every 0.25 s. Rate limits stay per server, so divide `UCIP_RATE_PER_S` by the number of servers |
| `UCIP_HEARTBEAT_INTERVAL_S`, `UCIP_HEARTBEAT_STALE_S` | how often each server process records that it is alive in a shared store (15 s), and how old a heartbeat must be before another host's jobs are marked interrupted (90 s) |
| `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME` | send OpenTelemetry traces (HTTP requests and jobs) over OTLP/HTTP (needs the `observability` extra). Prometheus metrics are always at `GET /api/v1/metrics` (viewer role) |
| `UCIP_CORS_ORIGINS` | allowed browser origins |
| `UCIP_DOMAINS_PATH` | extra domain plugin directories |
| `UCIP_LLM_PROVIDER` | `none` (default), `anthropic`, or `openai_compatible` (local models). Optional; see below |
| `UCIP_MCP_ALLOWED_ENGINES`, `UCIP_MCP_MAX_TIMEOUT_S`, `UCIP_MCP_TOKEN`, `UCIP_MCP_DATA_DIR` | MCP server guards |

## What's inside

* **40 engines**: mathematical, numerical, statistical, probability, graph, network dynamics,
  propagation, simulation, agent-based, system dynamics, optimization, decision, causal, forecasting,
  temporal, spatial, machine learning, knowledge graph, reasoning, game theory, complexity, uncertainty,
  digital twin, resilience, anomaly detection, symbolic, information theory, signal processing,
  inverse problems, data assimilation, topological, visualization, experimentation, control systems,
  sensitivity analysis, multiscale, formal verification, stochastic processes, scientific discovery and
  autonomous research. See [docs/ENGINE_CATALOG.md](docs/ENGINE_CATALOG.md) and
  [docs/ALGORITHM_CATALOG.md](docs/ALGORITHM_CATALOG.md).
* **Workflows**: DAGs with node references, sweeps, conditions, retries, approval gates,
  sub-workflows, checkpoint and resume, exact replay, and versioning.
* **Discovery pipeline**: ten stages, every step an engine job, held-out validation against
  baselines, robustness checks and hypothesis registration with typed evidence. Nothing is ever marked "proven".
* **Research orchestrator**: 18 roles, budgets, approval checkpoints, a skeptic review, a
  reproducibility audit and reports written from recorded outputs only.
* **Domains**: physics, biology, systems biology, healthcare, drug discovery, finance, critical
  infrastructure, cybersecurity, supply chains, social systems and energy. Synthetic data only, with field-appropriate disclaimers.
* **Interfaces**: REST API (OpenAPI at `/api/v1/docs`), SSE job events, Python SDK, CLI, MCP server, and a
  React workbench with a guided home page ([docs/WEB_WORKBENCH.md](docs/WEB_WORKBENCH.md)).

### Optional LLM assistance

By default UCIP uses no LLM, and every component works deterministically. If
`UCIP_LLM_PROVIDER=anthropic` is set, the research orchestrator may ask Claude to *propose*
hypotheses. They are stored with status `proposed` and origin `llm`, and the LLM never sets results
or statuses. Sending text to an external provider needs an explicit `external_llm` approval on each
project. The adapter uses the official `anthropic` SDK with server-side refusal fallbacks enabled
(`fallbacks="default"`) and treats `stop_reason == "refusal"` as a declined proposal.

## Documentation

| Topic | File |
|---|---|
| Architecture and decisions | [ARCHITECTURE.md](docs/ARCHITECTURE.md), [ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) |
| Status, plan and roadmap | [IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md), [IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md), [ROADMAP.md](docs/ROADMAP.md) |
| Engines | [ENGINE_CATALOG.md](docs/ENGINE_CATALOG.md), [ALGORITHM_CATALOG.md](docs/ALGORITHM_CATALOG.md), [docs/engines/](docs/engines), [ENGINE_DEVELOPMENT.md](docs/ENGINE_DEVELOPMENT.md) |
| Dependencies | [PACKAGE_ECOSYSTEM.md](docs/PACKAGE_ECOSYSTEM.md), [DEPENDENCY_MATRIX.md](docs/DEPENDENCY_MATRIX.md) |
| Science and security | [SCIENTIFIC_VALIDATION.md](docs/SCIENTIFIC_VALIDATION.md), [EXTERNAL_VALIDATION.md](docs/EXTERNAL_VALIDATION.md), [SECURITY_MODEL.md](docs/SECURITY_MODEL.md) |
| Performance | [BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) (engine reference tests), [LOAD_TEST_REPORT.md](docs/LOAD_TEST_REPORT.md) (API under concurrent load) |
| Guides | [USER_GUIDE.md](docs/USER_GUIDE.md) (SDK, API, workflows, MCP, troubleshooting), [DOMAIN_INTEGRATION.md](docs/DOMAIN_INTEGRATION.md), [WEB_WORKBENCH.md](docs/WEB_WORKBENCH.md) |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Development

```bash
uv venv --python 3.12 && uv pip install -e ".[all,development]"
pytest -q                                          # unit, engine, integration tests
UCIP_RUN_EXAMPLES=1 pytest tests/integration/test_examples.py
python benchmarks/run_benchmarks.py --output benchmark-report.md
ruff check packages tests
cd apps/web && npm ci && npm run build             # the API serves apps/web/dist
ucip catalog                                       # regenerate the catalogs and dependency matrix
```

## Responsible use

UCIP is decision support for research. It is not a medical device, investment adviser or controller
for real infrastructure. Control engines are simulation-only. Cybersecurity and infrastructure
content is for authorised defensive analysis on synthetic or appropriately aggregated data.
Hypotheses are never marked proven, and citations are never generated.
