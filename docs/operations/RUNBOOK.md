# UCIP operations runbook: deployment, rollback, backup and restore (M6)

This runbook covers the governed-infrastructure features added in M6. **No live deployment was made while
writing it.** The commands were run against a local PostgreSQL 16 cluster and local SQLite stores; the
measured results are under "Drill results".

## Topology

* **API replicas.** One or more run `ucip serve`, all with the same `UCIP_DATABASE_URL` (PostgreSQL) and
  `UCIP_ARTIFACT_STORE` (a shared directory or `s3://bucket/prefix`).
* **Shared queue** (`UCIP_SHARED_QUEUE=1`). Any replica may claim a job. A claim takes a lease (`UCIP_LEASE_S`,
  default 60 s) and a fencing token. The lease is renewed on every heartbeat, at least every lease/3.
* **Lease expiry.** Every replica runs `maintain()` on its heartbeat; `ucip queue-maintain` does the same by
  hand. A job whose lease expired is requeued while attempts remain (`UCIP_MAX_ATTEMPTS`, default 3), and failed
  as `interrupted` after that.
  * Only the loss of a worker is retried. Errors, timeouts, memory limits and cancellations are final.
  * A worker whose lease was taken over cannot write: every write it makes is fenced by its token.
* **Publication.** It happens once per job (`published_at`). A result persisted by a worker that died before
  publishing is published by the next `maintain()`.
* **Admission.**
  * `max_queue` is the global queue limit.
  * `UCIP_MAX_QUEUED_PER_OWNER` caps the jobs one owner may have waiting; above it, submissions get HTTP 429.
  * Fair claiming (on by default) takes, from the first 50 candidates, the owner with the fewest running jobs.
* **Worker isolation** (`UCIP_ISOLATION=process`, the API default). Each job runs in its own process group,
  with address-space and CPU limits and **no outbound network**:
  * the network is cut by an empty network namespace where the kernel allows it, otherwise by a Python-level
    socket guard; `limits.network` on the job says which applied;
  * only algorithms that need a person's approval for external access get the network, and only once the
    approval is on the request.
* **Rate limiting.** It is per process by default. Set `UCIP_RATE_LIMIT_SHARED=1` so that all replicas share
  one token bucket per principal, kept in the database. This costs one row update per request. Replicas need
  NTP-synchronised clocks.

## Access control

* **API keys.** They are stored as SHA-256 hashes. OIDC bearer tokens are accepted when `UCIP_OIDC_ISSUER`,
  `UCIP_OIDC_AUDIENCE` and `UCIP_OIDC_JWKS_URL` are set. Verification uses PyJWT and the JWKS, with RS256 or
  ES256 only, and the issuer, audience, expiry and subject are required. Tokens are never logged.
* **Project membership** (`ucip.runtime.membership`). Granting, changing a role and revoking take effect on the
  next request. A principal with any membership record is project-scoped: it sees records of other projects
  only if it is a member, whatever its global role. Revoking every membership leaves it scoped to nothing.
* **One rule everywhere.** The same checks (`can_read`, `can_write`, `can_submit`) guard records, datasets,
  job events, cache hits (which require the same owner and project), workflows, evidence exports and MCP.
* **PostgreSQL row-level security** (optional, defence in depth):
  1. As the table owner, run `ucip rls-install --admin-database-url postgresql://owner@db/ucip --app-role
     ucip_app`.
  2. Create `ucip_app` as `LOGIN NOSUPERUSER NOBYPASSRLS`.
  3. Run the API as `ucip_app` with `UCIP_RLS=1`.

  Each transaction states its principal, and a connection that states none sees no rows.
  `tests/unit/test_rls_postgres.py` checks that the policy and `can_read` agree. SQLite has no RLS; the
  application check is the only one there.

## Deployment

1. **Back up first** with `ucip backup /backups/ucip-$(date +%F)`, then `ucip restore-drill
   /backups/ucip-$(date +%F)`. Do not deploy unless the drill prints `"verified": true`.
2. **Schema.** Tables are created with `IF NOT EXISTS`. M6 adds no columns: the new fields (`attempt`,
   `attempts`, `lease`, `published_at`, `usage`) live in the JSON payload. Old records without them read as
   attempt 0, unleased and unpublished.
3. **Roll replicas one at a time.**
   * A job claimed by an old replica has no lease. Old replicas' `recover_orphans` handles it, as before.
   * A job claimed by a new replica is leased.
   * Old and new replicas can share a queue during the roll, but an old replica does not fence. Finish the
     roll before relying on exactly-once results.
4. **RLS.** If you use it, install it after every replica runs the M6 code, then set `UCIP_RLS=1` and switch
   the database role.

## Rollback

* **Code.** Redeploy the previous image. M6 payload fields are ignored by older code.
* **RLS.** Unset `UCIP_RLS` and switch the API back to the owner role. Alternatively, run `ALTER TABLE …
  DISABLE ROW LEVEL SECURITY` as the owner.
* **Data.** Restore the pre-deployment backup into an empty database with `ucip migrate-store` from the backup
  directory (`UCIP_HOME=<backup>`) to the target URL. The drill has already shown that this backup restores
  cleanly.

## Retention and orphans

* UCIP deletes nothing automatically.
* **Write order.** Artifact bytes are written first, read back and hash-checked, and only then is the metadata
  row committed. A crash in between leaves orphaned bytes, never a dangling row.
* **Collecting orphans.** `ucip orphans` lists them. `ucip orphans --delete` removes those older than
  `UCIP_ORPHAN_GRACE_S` (default 24 h), re-checking references just before deleting.
* **Ephemeral hosts.** Set `UCIP_EPHEMERAL_STORAGE=1` on hosts with ephemeral disks, such as free container
  tiers, so the store is labelled `ephemeral`. Their only export path is `ucip backup` to storage that survives
  the host.
* **What a backup holds.** It contains API key hashes and membership records (needed to restore access) but no
  plaintext credentials. `tests/unit/test_durability.py::test_backup_holds_no_plaintext_credentials` checks
  this.

## Metrics

`/metrics` exposes:

* `ucip_job_queue_wait_seconds`, `ucip_job_duration_seconds` and `ucip_job_peak_memory_mb`;
* `ucip_jobs_finished_total{status,failure_kind}`, `ucip_jobs_cancelled_total`, `ucip_jobs_rejected_total{reason}`,
  `ucip_job_retries_total{reason}` and `ucip_job_leases_lost_total`;
* `ucip_bytes_transferred_total{direction}`;
* `ucip_study_cost_cpu_seconds_total{study}`, which is wall seconds of study jobs labelled by algorithm id.

Labels are bounded: engine, algorithm, status and reason. They never include a job id, user or project.

Dask, Ray and GPU executors are **not** adopted. The mixed-workload benchmark shows the work is bound by
worker count (GIL-bound in thread mode), not by the queue, which needs neither. CI requires none of them.

## Drill results (local, 2026-12-29)

| Drill | Store | Result |
|---|---|---|
| Backup + restore drill | SQLite, 20 jobs, 1 MB artifact | verified (5/5 checks), restore 0.014 s |
| Backup + restore drill | PostgreSQL 16, 200 jobs, 20 × 0.5 MB artifacts | verified (5/5 checks), backup 0.38 s, restore 0.053 s, 11 MB |
| Tampered blob in backup | SQLite | drill fails: "does not match its hash" |
| Edited manifest | SQLite | drill reports `verified: false` (manifest hash) |
| Worker loss (6 of 12 jobs claimed, then lost) | PostgreSQL and SQLite | 6 requeued, 12/12 succeeded, 0 stale writes accepted, each published once, max attempt 2 |

Mixed workload (`benchmarks/queue_mixed/run.py`): 2 replicas × 2 thread workers, 60 bulk jobs then 6
interactive jobs (≈0.3 s each), 4 CPUs.

| Backend | Claiming | Interactive median wait | Bulk median wait | Throughput |
|---|---|---|---|---|
| PostgreSQL | FIFO | 35.6 s | 16.2 s | 1.71 jobs/s |
| PostgreSQL | fair | 7.0 s | 19.9 s | 1.71 jobs/s |
| SQLite | FIFO | 35.3 s | 16.2 s | 1.76 jobs/s |
| SQLite | fair | 8.5 s | 19.9 s | 1.76 jobs/s |

Raw numbers are in `docs/validation/queue_mixed/results_{postgresql,sqlite}.json`.

## Known risks

* Fair claiming looks only at the first 50 queued candidates. On PostgreSQL it briefly locks them
  (`SKIP LOCKED`), so concurrent claimers skip ahead. This is fine at these sizes and not measured at scale.
* The per-owner admission count scans the queued rows on each submission. That is O(queued) and not indexed.
* Network denial falls back to the Python guard where namespaces are unavailable. Native code could bypass
  the guard; the job records which mode applied.
* The shared rate limiter adds one database write per request. It was not load-tested here.
* Leases depend on replica clocks being within the lease period of each other.
* No test exercised a real multi-host deployment, a real OIDC provider, or S3 in production. OIDC was tested
  with locally generated keys; S3 with moto in earlier milestones.
