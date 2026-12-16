# Roadmap

Items are ordered roughly by value and dependency. Nothing here is implemented unless it is marked
otherwise in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Near term
* **Distributed execution**: a Redis- or Postgres-backed job queue with a standalone worker
  (`apps/worker` is a stub today), and Ray/Dask adapters for parameter sweeps.
* **PostgreSQL store** behind the existing `Store` interface. Object storage (S3-compatible) for artifacts.
* **OIDC/SSO** and per-project RBAC on top of the existing API-key roles.
* **Sandboxed user code**: a separate execution service with gVisor or Firecracker for user-supplied
  model code. Today user models are restricted to safe expressions.
* **SMC-ABC** and active-learning experiment selection in Engine 40.
* **Literature connectors**, approval-gated, with citation verification against DOI/PubMed records.

## Medium term
* FEM/FVM adapters (dolfinx, FiPy). DAE solver. PETSc for large sparse systems.
* GPU paths (JAX/CuPy) for Monte Carlo, ensemble ODEs and ML training.
* Neo4j property-graph backend option for the knowledge graph (docker-compose profile exists).
* Digital-twin connectors (OPC UA, MQTT), read-only by default with signed configuration.
* Workflow scheduling (cron), notifications and team workspaces.
* Model cards and data cards exported as standalone documents. Model registry promotion stages.

## Long term
* Federated execution across institutions with policy-enforced data residency.
* Formal verification of workflow properties (budget and approval invariants) with the Formal Verification Engine.
* Independent external security and scientific audits before any production-readiness claim.
