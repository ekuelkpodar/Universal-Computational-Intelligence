"""End-to-end fixture: Network Dynamics Engine → UCIP → Critical Infrastructure Intelligence (roadmap M7).

1. **Network Dynamics Engine side** (simulated here). Synthetic, read-only graph snapshots and an event stream
   are taken from the M5 generator and checked against ``ucip.graph-snapshot/1`` and ``ucip.event-stream/1``.
2. **UCIP.** It runs ``anomaly_detection.structural_change_report`` as an ordinary job, submitted through a
   ``ucip.run-request/1``. The result is summarised as a detection finding.
3. **Critical Infrastructure Intelligence side.** It receives the finding and may *propose* a defensive
   action. The proposal goes to the independent approval boundary (``approval_boundary``, standing in for
   AEGIS-T2A).
4. **External actions are disabled.** Even with a valid approval, the outcome is a recorded dry run. Nothing
   leaves the process, and no connector is called.

Nothing here is evidence about any real network or system.
"""

from __future__ import annotations

from typing import Any

from ucip.contracts import validate
from ucip.core.schemas import EngineRequest
from ucip.integrations.approval_boundary import DecisionRejected, request_digest, verify_decision

EXTERNAL_ACTIONS_ENABLED = False


def snapshots_from_study(seed: int = 100, family: str = "ring5_sparse") -> tuple[dict, dict, dict]:
    from ucip.studies.structural_change import FAMILIES, StudyConfig, generate_run

    cfg = StudyConfig()
    fam = next(f for f in FAMILIES if f.name == family)
    run = generate_run(fam, seed, "path_removal", False, "test", cfg)
    obs = run.observations
    onset = run.labels.change["day"]

    def snap(o, sid):
        nodes = sorted({u for e in o.edges for u in e})
        return {"schema": "ucip.graph-snapshot/1", "snapshot_id": sid, "as_of": o.day, "ingested_at": o.ingested_day,
                "directed": False, "nodes": [{"id": int(n)} for n in nodes],
                "edges": [{"source": int(u), "target": int(v)} for u, v in sorted(o.edges)],
                "provenance": {"source": "ucip.studies.structural_change", "synthetic": True, "license": "CC0-1.0",
                               "generator": f"{family}/seed{seed}"}}

    before = next(o for o in reversed(obs) if o.day < onset and o.edges)
    after = next(o for o in obs if o.day > onset and o.edges)
    events = []
    for o in obs:
        if o.day <= after.day:
            events.append({"event_id": f"obs-{o.day}", "event_time": o.day, "ingest_time": o.ingested_day,
                           "kind": "observation", "metric": "total_traffic", "value": float(sum(o.traffic.values()))})
    stream = {"schema": "ucip.event-stream/1", "stream_id": f"{family}-{seed}", "events": events,
              "provenance": {"source": "ucip.studies.structural_change", "synthetic": True, "license": "CC0-1.0"}}
    a, b = snap(before, "before"), snap(after, "after")
    for name, obj in (("graph-snapshot", a), ("graph-snapshot", b), ("event-stream", stream)):
        validate(name, obj)
    return a, b, stream


def run_request(a: dict, b: dict) -> dict[str, Any]:
    def g(s):
        return {"nodes": [n["id"] for n in s["nodes"]], "edges": [[e["source"], e["target"]] for e in s["edges"]]}

    req = {"schema": "ucip.run-request/1", "engine_id": "anomaly_detection", "algorithm_id": "structural_change_report",
           "inputs": {"before": g(a), "after": g(b)}, "seed": 0, "use_cache": False}
    validate("run-request", req)
    return req


def ucip_finding(platform, req: dict[str, Any], *, owner: str = "cii-fixture") -> dict[str, Any]:
    body = {k: v for k, v in req.items() if k != "schema"}
    job = platform.jobs.submit(EngineRequest(**body), owner=owner)
    done = platform.jobs.wait(job["id"], timeout=300)
    out = (done.get("result") or {}).get("outputs") or {}
    checks = (done.get("result") or {}).get("checks") or []
    return {"schema": "ucip.result-summary/1", "kind": "detection", "run_id": done["id"], "status": done["status"],
            "legacy": False, "warnings": list((done.get("result") or {}).get("warnings") or []),
            "policies": {"scoring": "not applicable (detection)", "promotion": None, "selection": None},
            "candidates": [{"name": "structural_change_report", "decision": out.get("verdict") or out.get("summary"),
                            "checks": {"items": [{"name": c["name"], "status": "passed" if c.get("passed") else "failed"}
                                                 for c in checks],
                                       "passed": sum(bool(c.get("passed")) for c in checks),
                                       "failed": sum(not c.get("passed") for c in checks), "unavailable": 0,
                                       "missing": []}}],
            "conflicts": [], "reproducibility": {"status": "not replicated", "outputs_hash": done.get("outputs_hash")},
            "jobs": [done["id"]], "outputs": out}


def propose_action(finding: dict[str, Any], *, requester: str = "cii-analyst") -> dict[str, Any]:
    return {"action": "recommend_reinforcing_redundant_path", "requester": requester, "finding_run_id": finding["run_id"],
            "scope": "synthetic fixture network", "mode": "advisory"}


def execute_with_approval(proposal: dict[str, Any], decision: dict[str, Any] | None, public_key) -> dict[str, Any]:
    """Gate a proposed action on an independent decision. External actions stay disabled: the best case is a dry run."""
    if decision is None:
        return {"status": "blocked", "reason": "no approval decision", "request_digest": request_digest(proposal)}
    try:
        verify_decision(decision, proposal, public_key)
    except DecisionRejected as exc:
        return {"status": "blocked", "reason": str(exc), "request_digest": request_digest(proposal)}
    if decision["decision"] != "approve":
        return {"status": "denied", "decision_id": decision["decision_id"]}
    if not EXTERNAL_ACTIONS_ENABLED:
        return {"status": "dry_run", "decision_id": decision["decision_id"],
                "note": "approved, but external actions are disabled in UCIP; nothing was executed"}
    raise RuntimeError("external actions are not implemented")  # pragma: no cover - flag is a constant False
