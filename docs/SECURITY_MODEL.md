# Security Model

UCIP executes computation on user-supplied data and models. This document lists the threats, the controls
that are **implemented**, and the controls that are **planned**. Never deploy UCIP to the internet without
API keys and a TLS-terminating reverse proxy.

## Implemented controls

| Threat | Control | Where |
|---|---|---|
| Arbitrary code execution via expressions | AST whitelist parser. No `eval`/`exec`/`sympify` on user text. Size, node and exponent limits. Conditionals, boolean conditions and lookup tables are built as SymPy `Piecewise` objects by the same parser; lookup tables are capped at 1000 points | `ucip/core/expressions.py` |
| Arbitrary code via workflows/conditions | Conditions use the same safe comparator. Workflows reference registered algorithms only | `ucip/workflows/dag.py` |
| Unsafe deserialization | `pkl`, `pickle`, `joblib`, `npy`, `npz`, `dill` and `sav` uploads rejected. No pickle anywhere in the platform | `ucip/runtime/datasets.py` |
| XML attacks (XXE, entity expansion, external DTDs) | Every untrusted XML document (GraphML, GEXF and RDF/XML uploads, RDF/XML engine input, XMILE models) passes `ucip.core.safexml` first: `defusedxml` with DTDs forbidden, so no entity can be declared and nothing external is fetched. Excel files are read by openpyxl, which uses defusedxml when installed. Tests: `tests/unit/test_safexml.py` | `ucip/core/safexml.py` |
| Cross-user disclosure through the knowledge graph | The platform graph is built per reader. User records appear only if `can_read` allows them, and links are added only when their targets are visible, so other users' record IDs never appear. Admins see everything. The engine/algorithm/domain catalog is shared | `ucip/knowledge/platform_graph.py`, `ucip/core/access.py` |
| Vulnerable dependencies, leaked secrets, unsafe code patterns | CI fails on any known Python vulnerability (`pip-audit --strict`), any moderate+ npm advisory, any detect-secrets finding, and any medium+ bandit finding. Low bandit findings were reviewed (fixed-argument subprocess calls for `git rev-parse` and `nvidia-smi`) | `.github/workflows/ci.yml` |
| Path traversal | Artifact names sanitized. Artifacts addressed by SHA-256 checked as hex. Domain dataset paths and MCP data dir confined with `resolve()` + parent checks | store, domains, MCP |
| Resource exhaustion | Upload size limit (200 MB), request body limit (20 MB), array element caps, pydantic `Field` bounds, sweep caps, per-job timeout, `RLIMIT_AS`/`RLIMIT_CPU` in isolated workers, queue length cap, rate limiting | runtime, API |
| Crashes in native libraries | Jobs run in forked worker processes (process isolation, the default for the API and MCP servers). Each worker leads its own process group, which is killed as a whole on timeout or cancellation. Abnormal exits are classified (`failure_kind`: memory_limit, cpu_limit, crash) and the server keeps running | `ucip/runtime/jobs.py` |
| Runaway orchestration | Workflow runs, replays, investigations and research projects run on a bounded pool (`UCIP_MAX_ORCHESTRATIONS`, default 8) with a per-user cap (`UCIP_MAX_ORCHESTRATIONS_PER_OWNER`, default 4; excess requests get 429). Their computation runs as isolated jobs | `ucip/runtime/tasks.py` |
| Records stuck after a crash or restart | At startup, jobs and orchestrations whose supervising process (host:pid tag) no longer exists are marked interrupted. Records driven by another live process sharing the store are left alone; for another host this is judged by its heartbeat in the store | `ucip/runtime/tasks.py` |
| Lost or interleaved updates with several server processes | Read-modify-write of a record runs in one transaction with a row lock (`Collection.modify`; tested with threads and processes against SQLite and PostgreSQL) | `ucip/runtime/store.py` |
| Tampered artifacts in shared storage | Artifacts are named by SHA-256 and the hash is checked on every read, so a changed object in a directory or bucket is refused | `ucip/runtime/store.py`, `ucip/runtime/blobs.py` |
| Credentials for the database and object storage | Never read from inputs or written to records. The database URL is masked wherever it is shown; S3 credentials come only from boto3's standard chain. Metrics carry route templates and engine names, never identifiers, inputs or user names | `store.py`, `blobs.py`, `metrics.py` |
| Unauthorized access | API keys (SHA-256 hashed at rest, constant-time compare), roles `viewer` < `researcher` < `admin`, owner-scoped datasets/jobs/workflows/hypotheses/models (`can_read`) | `ucip/api/security.py` |
| Abuse | Per-principal token-bucket rate limit | API |
| Repudiation | Audit log of uploads, executions, cancellations, approvals, key and setting changes | `audit_log` collection |
| SPARQL injection / updates | Knowledge queries are read-only (UPDATE, INSERT, DELETE, LOAD, SERVICE, ... rejected) | `ucip/knowledge/platform_graph.py`, knowledge graph engine |
| Prompt injection via research documents | The default research orchestrator uses no LLM. Document text is data, never instructions. With an LLM enabled, its output is labeled conjecture and cannot trigger tools that act externally | `ucip/discovery/research.py` |
| Agent overreach | No shell access for agents. Research agents call registered engines only. Budgets, iteration limits and timeouts. Approval checkpoints for external data transfer, paid services and external LLM calls | research orchestrator |
| MCP exposure | stdio by default. HTTP requires a bearer token. Engine allow-list, time caps, data-dir confinement. No destructive or approval tools exposed | `ucip/mcp/server.py` |
| Secrets in source/logs | Keys come from the environment or a hashed store and are never logged. `.env` is git-ignored. The API returns a created key exactly once | API |
| Safety-critical control | The Control Systems and Digital Twin engines are simulation-only. The only industrial connectors (`digital_twin.opcua_read`, `digital_twin.mqtt_subscribe`) are read-only: OPC UA Read service and MQTT QoS 0 subscribe, no write, method-call or publish code (a test scans the adapter source; the MQTT test broker shows the client never publishes) | `ucip/engines/_industrial.py` |
| External connections (SSRF, unapproved data transfer) | Connectors reach only endpoints an administrator lists in `UCIP_INDUSTRIAL_ENDPOINTS` (exact scheme, host, port); every run needs `approvals: ["external_connection"]` on its request, which the API audits and the job manager enforces. Research agents, workflows and MCP never grant it; reproductions need a new approval; results are never cached; credentials are refused in inputs and URLs | `core/engine.py`, `runtime/jobs.py`, `api/app.py` |
| Supply chain | CI runs `pip-audit` and generates a CycloneDX SBOM | `.github/workflows/ci.yml` |
| Container hardening | Non-root user, read-only root filesystem, `no-new-privileges`, all capabilities dropped, ports bound to localhost | `docker/`, `docker-compose.yml` |

## Known gaps (planned)

* Multi-tenant isolation is owner-based within one store. Project-level tenancy with separate storage roots
  is planned.
* Worker processes share the host network and filesystem. Network-less sandboxes (namespaces, gVisor,
  containers per job) are planned for untrusted multi-tenant deployments.
* OAuth/OIDC single sign-on is not implemented (API keys only).
* Rate limiting is per process (in memory). A shared limiter (Redis) is needed for multiple replicas.
* The PostgreSQL and S3 backends were tested against PostgreSQL 16 and moto's S3 emulation, not against a
  managed cloud service. Encryption at rest, TLS to the database and bucket policies are the deployer's
  responsibility.
* No secrets manager integration (Vault, cloud KMS).
* No independent security review or penetration test has been done. The CI checks above find known
  patterns and published advisories only.
* Orchestration logic (workflow DAG traversal, discovery stage bookkeeping, research planning) runs on bounded
  threads in the API process. Only its engine calls run in isolated workers. A bug in that logic can affect
  the API process.
* The memory budget is an address-space limit (`RLIMIT_AS`), not resident memory. It stops runaway allocation
  but does not account for memory-mapped files exactly. cgroup limits per job are planned.
* Thread isolation (`UCIP_ISOLATION=thread`, used by the SDK's local mode and notebooks) enforces timeouts
  only cooperatively and applies no memory limit. Job records say so in `limits`.
