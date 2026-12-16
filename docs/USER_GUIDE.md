# User guide

## 1. Concepts

| Concept | What it is |
|---|---|
| Engine | A family of algorithms with a standard interface (`describe`, `list_algorithms`, schemas, `validate_input`, `estimate_resources`, `execute`, `validate_result`, `health_check`) |
| Algorithm | One computation, with a Pydantic input schema. Fields without defaults are *inputs*; fields with defaults are *parameters* |
| Job | One execution of an algorithm: queued → running → succeeded / failed / cancelled / timed_out. It stores the result, validation, uncertainty, provenance and artifacts |
| Dataset | An uploaded file, parsed safely, profiled, versioned and content-hashed. Referenced as `{"$ref": "dataset:<id>#col1,col2"}` |
| Workflow | A DAG of nodes (engine, approval, sub-workflow). Nodes reference earlier outputs with `{"$ref": "node:<id>.outputs.<path>"}` |
| Hypothesis | A falsifiable statement with typed evidence and governed status transitions. It is never marked "proven" |
| Investigation | A 10-stage discovery pipeline run over one dataset |
| Research project | A budgeted, approval-gated orchestration of investigations and reviews |

## 2. Python SDK

```python
from ucip.sdk import UCIP, WorkflowBuilder, dataset_ref

u = UCIP.local()                       # in-process; UCIP.connect(url, api_key=...) for a server
u.search("sobol")                      # find algorithms
u.algorithm("sensitivity_analysis", "sobol")   # schemas, assumptions, availability
r = u.run("statistical", "descriptive", data={"a": [1, 2, 3]})
r.ok, r.outputs, r.figures()           # Plotly specs; r.show() renders them if plotly is installed
```

**Parameters versus inputs.** `run(engine, algo, parameters={...}, **inputs)`. Algorithm fields can
be passed either way. If an algorithm has an *input* that is itself named `parameters` (ODE
parameters, Sobol bounds), put it inside the request-level dict: `parameters={"parameters": {...}}`.

Datasets:

```python
ds = u.upload("measurements.csv")                     # csv, tsv, json, jsonl, parquet, arrow, xlsx, netcdf, hdf5, geojson, graphml, gexf, edge lists, rdf
u.recommend(ds["id"], objective="forecast")           # rule-based algorithm recommendations, with reasons
u.run("forecasting", "baselines", y=dataset_ref(ds["id"], "load"), parameters={"horizon": 24})
```

Pickle, joblib, `npy`/`npz` and other formats that can execute code are refused.

## 3. Workflows

```python
wf = (WorkflowBuilder("pendulum")
      .node("sim", "numerical", "ode_solve", equations={"th": "w", "w": "-9.81*sin(th)"},
            initial_conditions={"th": 0.5, "w": 0}, t_span=[0, 10], parameters={"n_points": 1024})
      .node("fft", "signal_processing", "spectrum", depends_on=["sim"],
            signal=WorkflowBuilder.ref("sim", "outputs.y.th"), parameters={"sampling_rate": 102.3})
      .approval("review", label="Check the spectrum before continuing", depends_on=["fft"]))
saved = u.save_workflow(wf)            # validated: unknown fields, missing inputs, cycles, availability
run = u.run_workflow(saved["id"])      # parallel levels, checkpointed; pauses at approvals
```

* `sweep={"beta": [0.1, 0.2]}` runs the Cartesian product (at most 500 runs).
* `condition={"expression": "r2 > 0.9", "bindings": {"r2": "node:fit.outputs.r2"}}` skips the node when the condition is false.
* Retries apply only to timeouts and worker crashes. Validation errors never retry.
* Replay (`POST /api/v1/workflow-runs/{id}/replay`) re-executes without cache and compares output hashes.

## 4. REST API

The OpenAPI UI is at `/api/v1/docs` (schema at `/api/v1/openapi.json`). Authenticate with `X-API-Key: <key>` or `Authorization: Bearer <key>`.

```bash
curl -s -H "X-API-Key: $KEY" localhost:8000/api/v1/engines | jq '.[].id'
curl -s -H "X-API-Key: $KEY" -X POST "localhost:8000/api/v1/engines/numerical/execute?wait=30" \
     -H 'content-type: application/json' \
     -d '{"algorithm_id":"quad","inputs":{"expression":"x^2","lower":0,"upper":3}}'
curl -N -H "X-API-Key: $KEY" localhost:8000/api/v1/jobs/<job_id>/events     # Server-Sent Events
curl -s -H "X-API-Key: $KEY" localhost:8000/api/v1/jobs/<job_id>/provenance # PROV-JSON
```

| Role | May |
|---|---|
| viewer | read engines, its own and shared resources, the knowledge graph |
| researcher | the above, plus execute jobs, upload data, run workflows, investigations and research, manage hypotheses |
| admin | the above, plus audit log, API keys, settings, enabling and disabling engines, reading all users' resources |

## 5. Discovery and research

```python
inv = u.investigate("How does y depend on x1 and x2?", dataset_id=ds["id"], objective="relationship", target_columns=["y"])
proj = u.research("What drives the oscillations?", dataset_ids=[ds["id"]], approval_checkpoints=["plan", "final"],
                  budget={"max_jobs": 300, "max_seconds": 1800})
# then approve: POST /api/v1/research/{id}/approve {"approvals": {"plan": true}}
```

Statuses: `queued`, `running`, `awaiting_approval`, `completed`, `failed`, `cancelled` and
`budget_exhausted` (which still produces a partial report).

## 6. MCP server

```bash
ucip mcp                                   # stdio, for desktop MCP clients
UCIP_MCP_TOKEN=... ucip-mcp --transport streamable-http   # bearer token required
```

The server exposes 16 tools: list and search engines and algorithms, run or submit jobs, datasets
(paths confined to `UCIP_MCP_DATA_DIR`), workflows, investigations, hypotheses and knowledge
queries. It has no shell or code execution, and no tool can approve research checkpoints, create
keys or delete data. Restrict engines with `UCIP_MCP_ALLOWED_ENGINES=numerical,statistical`.

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `available: false` on an algorithm | An optional backend is missing. The algorithm detail lists `missing` packages; install the matching extra |
| `InputValidationError ... Extra inputs are not permitted` | A misspelt field name. Check `GET /api/v1/engines/{e}/algorithms/{a}` for the schema |
| `UnsafeExpressionError` | The expression uses a function or attribute outside the whitelist. Only arithmetic, standard math functions and declared symbols are allowed |
| Job `timed_out` | Raise `timeout_s` (the server caps it) or reduce the problem size. Process isolation kills the worker |
| Job failed with `failure_kind: memory_limit` | The job used more than its memory budget. Pass a larger `memory_mb` (up to the server's `UCIP_MAX_JOB_MEMORY_MB`) or reduce the problem size. `limits` on the job shows what applied |
| Job failed with `failure_kind: crash` | Native code in a backend crashed. The server is unaffected. Report the inputs if it is reproducible |
| Job or run failed with "interrupted" | The server stopped while it was running. Submit it again |
| 429 on starting a workflow, investigation or research project | You already have the per-user maximum of active orchestrations (default 4). Wait for one to finish |
| 401 / 403 | Missing or wrong key / insufficient role |
| 429 | Rate limit. Back off and retry |
| `cache hit` message | The same inputs ran before. Pass `use_cache=False` to force re-execution |
| SymPy-heavy calls slow in scripts | Wrap the script entry point in `if __name__ == "__main__":` (the symbolic engine uses a child process for its timeout budget) |
| Web UI shows "API unreachable" | Start `ucip serve`, and build the UI with `cd apps/web && npm run build` |
