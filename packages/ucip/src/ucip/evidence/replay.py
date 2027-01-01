"""Replay the evidence chains behind the highest-priority claims (roadmap M3).

Earlier, replay re-ran the first *k* jobs of an investigation. Those are profiling jobs, so the job
that produced a winning prediction was never re-checked. Now replay walks the chains in claim
priority order (replicated, then supported, then the rest; ties go to the better ranking score). For
each chain it re-runs the jobs the outer-test prediction depends on (fit, calibration, simulation)
with the cache off, and compares every rerun with the original using the shared comparator.

* The budget counts reruns. When it runs out, the remaining claims are listed as ``uncovered``.
* A job that cannot be rerun (it failed, is missing, access is denied, or it needs an approval,
  which a replay never inherits) is reported under ``skipped`` with the cause. Its chain then
  counts as ``incomplete``, never as passed.
* A chain passes its audit only when every required job reran, every comparison is ``exact`` or
  ``numerically_equivalent``, and each rerun was independent (no cache hit).
* A required job that was itself a cache hit is compared through its ``cached_from`` link: the rerun is compared
  with the job that computed the result, and the cache hit must be an exact copy of that job.
"""

from __future__ import annotations

from typing import Any

from ucip.evidence import compare as C
from ucip.evidence.chain import build_chains

REPLAY_SCHEMA = "ucip.chain-replay/1"


def replay_job(platform, job_id: str, *, owner: str | None, can_read=None, pol: C.ComparePolicy = C.DEFAULT,
               timeout: float = 600.0) -> dict[str, Any]:
    orig = platform.store.jobs.get(job_id)
    if orig is None:
        return {"job_id": job_id, "status": "skipped", "cause": "job record missing"}
    if can_read is not None and not can_read(orig):
        return {"job_id": job_id, "status": "skipped", "cause": "access denied"}
    if orig.get("status") != "succeeded":
        return {"job_id": job_id, "status": "skipped", "cause": f"original job {orig.get('status')}"}
    approvals = (orig.get("request") or {}).get("approvals") or []
    if approvals:
        return {"job_id": job_id, "status": "skipped",
                "cause": f"needs fresh authorization ({', '.join(approvals)}); replay never inherits approvals"}
    # A cache hit carries the result of the job that computed it. Comparing a rerun with the cache hit can never
    # count as independent, so the rerun is compared with that producing job, and the cache hit is checked to be an
    # exact copy of it (a cache hit that differs from its producer is itself a failure).
    producer, cache_link = orig, None
    hops = 0
    while producer.get("cached_from"):
        nxt = platform.store.jobs.get(producer["cached_from"])
        hops += 1
        if nxt is None or hops > 20:
            return {"job_id": job_id, "status": "skipped",
                    "cause": f"cache source {producer['cached_from']} missing" if nxt is None else "cache chain too long"}
        if can_read is not None and not can_read(nxt):
            return {"job_id": job_id, "status": "skipped", "cause": "access denied to the cache source"}
        producer = nxt
    if producer is not orig:
        if producer.get("status") != "succeeded":
            return {"job_id": job_id, "status": "skipped", "cause": f"cache source job {producer.get('status')}"}
        link = C.compare_runs(producer, {**orig, "cached_from": None, "result": {**(orig.get("result") or {}),
                                                                                   "cached": False}},
                              pol, loader=platform.store.get_artifact_bytes)
        cache_link = {"producer_job_id": producer["id"], "hops": hops, "verdict": C.verdict(link)}
    try:
        new = platform.jobs.reproduce(job_id, owner=owner)
        new = platform.jobs.wait(new["id"], timeout=timeout)
    except (PermissionError, ValueError, TimeoutError) as exc:
        return {"job_id": job_id, "status": "skipped", "cause": f"rerun refused: {exc}"}
    cmp = C.compare_runs(producer, new, pol, loader=platform.store.get_artifact_bytes)
    if cache_link is not None and cache_link["verdict"] != "exact":
        cmp = {**cmp, "independent_replication": False,
               "independence_reason": f"cache hit {job_id} differs from its producer {producer['id']} "
                                      f"({cache_link['verdict']})"}
    return {"job_id": job_id, "rerun_job_id": new["id"], "compared_against": producer["id"], "cache_link": cache_link,
            "status": "compared", "verdict": C.verdict(cmp),
            "comparison": {k: cmp.get(k) for k in ("comparable", "reason", "environment_match", "exact_content_match",
                                                   "numerical_agreement", "statistical_agreement",
                                                   "independent_replication", "independence_reason",
                                                   "structure_issues", "numeric_issues", "worst_path", "seed")}}


def _recompute(platform, inv: dict[str, Any], can_read) -> dict[str, Any]:
    """Re-derive every recorded held-out score from the stored full-resolution evidence bytes."""
    from ucip.discovery.scoring import recompute_from_evidence

    ev = (inv.get("holdout") or {}).get("evidence") or {}
    aid = ev.get("artifact_id")
    if not aid:
        return {"status": "unavailable", "cause": "no full-resolution evidence artifact recorded"}
    meta = platform.store.artifact_meta(aid)
    if meta is None:
        return {"status": "unavailable", "cause": f"artifact {aid} missing"}
    if can_read is not None and not can_read(meta):
        return {"status": "skipped", "cause": "access denied"}
    try:
        data = platform.store.get_artifact_bytes(aid)
    except (OSError, ValueError) as exc:  # a digest mismatch raises: the bytes changed under the record
        return {"status": "failed", "cause": f"artifact unreadable or altered: {exc}"}
    vals = {c["name"]: c.get("validation") or {} for c in inv.get("candidates") or []}
    r = recompute_from_evidence(data, vals)
    return {"status": "passed" if r.get("agrees") else "failed", **r}


def replay_investigation(platform, inv: dict[str, Any], *, budget: int = 6, owner: str | None = None, can_read=None,
                         pol: C.ComparePolicy = C.DEFAULT) -> dict[str, Any]:
    chains = build_chains(platform, inv, can_read=can_read)["chains"]
    used, audits, uncovered = 0, [], []
    done: dict[str, dict[str, Any]] = {}  # a job shared by several chains is rerun once
    for ch in chains:
        claim = ch.get("claim") or {}
        need = [j for j in ch.get("required_jobs") or [] if j not in done]
        if used + len(need) > budget:
            uncovered.append({"hypothesis_id": claim.get("hypothesis_id"), "candidate": ch.get("candidate"),
                              "priority": ch.get("priority"), "cause": f"replay budget {budget} exhausted "
                              f"(needs {len(need)} more reruns, {budget - used} left)"})
            continue
        for jid in need:
            done[jid] = replay_job(platform, jid, owner=owner, can_read=can_read, pol=pol)
            used += 1 if done[jid]["status"] == "compared" else 0
        results = [done[j] for j in ch.get("required_jobs") or []]
        skipped = [r for r in results if r["status"] != "compared"]
        bad = [r for r in results if r["status"] == "compared"
               and (r["verdict"] not in ("exact", "numerically_equivalent")
                    or not r["comparison"].get("independent_replication"))]
        if not ch.get("complete") or skipped:
            status = "incomplete"
        elif bad:
            status = "failed"
        else:
            status = "passed"
        audits.append({"priority": ch.get("priority"), "hypothesis_id": claim.get("hypothesis_id"),
                       "candidate": ch.get("candidate"), "claim_status": claim.get("status"), "audit": status,
                       "missing_evidence": ch.get("missing"), "skipped": skipped, "differences": bad, "jobs": results})
    return {"schema": REPLAY_SCHEMA, "investigation_id": inv["id"], "compare_policy": pol.describe(), "budget": budget,
            "evidence_recompute": _recompute(platform, inv, can_read),
            "reruns_used": used, "audits": audits, "uncovered": uncovered,
            "summary": {s: sum(1 for a in audits if a["audit"] == s) for s in ("passed", "failed", "incomplete")}
            | {"uncovered": len(uncovered)}}
