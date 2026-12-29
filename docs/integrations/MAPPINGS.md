# Integration mappings (M7)

UCIP publishes versioned local contracts in `packages/ucip/src/ucip/contracts/v1/`:

| Contract | Schema id | Produced or accepted by |
|---|---|---|
| graph snapshot | `ucip.graph-snapshot/1` | accepted: graph inputs (`GraphInput` edges and nodes) |
| event stream | `ucip.event-stream/1` | accepted: time-stamped events; ingestion time may not precede event time |
| run request | `ucip.run-request/1` | accepted: `POST /api/v1/engines/{engine}/execute` body plus engine and algorithm |
| result summary | `ucip.result-summary/1` | produced: `GET /api/v1/discovery/runs/{id}/summary`, SDK, CLI, MCP |
| evidence bundle | `ucip.research-bundle/1` RO-Crate metadata | produced: `ucip bundle` |
| approval decision | `ucip.approval-decision/1` | accepted: Ed25519-signed decisions from an independent approver |

`ucip.contracts.validate(name, obj)` checks the schema and also the rules a schema cannot express. Tests:
`tests/integration/test_contracts_and_cii.py`.

## What is verified and what is not

**No external compatibility is claimed.** This workspace has none of the systems below, and none of
their published schemas. Each mapping is a proposal for how that system's data *could* map onto UCIP's
contracts. A mapping becomes a compatibility claim only after a contract test runs against that system's
real, documented schema. Until then the status is **unverified**.

| System | Direction | Proposed mapping | Status |
|---|---|---|---|
| Network Dynamics Engine | into UCIP | network states → `graph-snapshot`; changes and telemetry → `event-stream` | fixture only (synthetic, `integrations/critical_infrastructure.py`) |
| Critical Infrastructure Intelligence | out of UCIP | detection findings → `result-summary`; proposed actions → approval request (dry run) | fixture only |
| AEGIS-T2A | approval boundary | decisions → `approval-decision` (Ed25519, request-digest bound, expiry, no self-approval) | fixture only; UCIP holds the public key, never the signing key |
| Complexity Atlas | into UCIP | system graphs → `graph-snapshot`; indicator series → `event-stream` (observation) | unverified |
| Cloud Ontologies | both | ontology terms → UCIP ontology 0.2.0 classes (`Theory`, `Variable`, `Constraint`); exports as Turtle | unverified |
| MarketAnalytics360 | into UCIP | aggregated market series → `event-stream` (observation); entity networks → `graph-snapshot` | unverified; aggregated data only |
| Regulatory Intelligence | into UCIP | rules and guidance → literature corpus (`ucip.literature-fixture/1` shape) with version, date and correction status | unverified |
| Disease Intelligence Graph | into UCIP | aggregated surveillance graphs → `graph-snapshot`; counts → `event-stream` | unverified; aggregated, de-identified data only, no clinical advice |
| AI Ecosystem Intelligence | into UCIP | organisation and model graphs → `graph-snapshot`; release events → `event-stream` | unverified |
| Defensive monitoring | into UCIP | aggregated, authorized telemetry → `event-stream`; asset graphs → `graph-snapshot`; findings → `result-summary` | unverified; defensive analysis only |

## End-to-end fixture: Network Dynamics Engine → UCIP → Critical Infrastructure Intelligence

`ucip.integrations.critical_infrastructure` runs these steps:

1. It takes two synthetic network states and an event stream from the M5 generator. They are validated
   against `graph-snapshot` and `event-stream`, and their provenance says `synthetic: true` and `CC0-1.0`.
2. It submits `anomaly_detection.structural_change_report` as a `run-request`. UCIP runs it as an
   ordinary job, and the finding is returned as a `result-summary`.
3. CII turns the finding into an advisory proposal. The proposal goes to the independent approval
   boundary (`integrations/approval_boundary.py`, standing in for AEGIS-T2A).
4. UCIP verifies the signed decision. A decision is refused if any of these is true:
   - it was signed by another key;
   - it was edited after signing;
   - it is for another request;
   - it has expired;
   - it was made by the requester.
5. `EXTERNAL_ACTIONS_ENABLED = False`. Even an approved proposal ends as a recorded **dry run**: nothing
   leaves the process. The test replaces `socket.create_connection` to prove that no network is used.

A real deployment needs three things this fixture does not show:
- the boundary in a separate trust domain;
- a validated, separately authorized deployment process for any action against a real system (see
  the security constraints in the README);
- contract tests against the real NDE, CII and AEGIS-T2A schemas.
