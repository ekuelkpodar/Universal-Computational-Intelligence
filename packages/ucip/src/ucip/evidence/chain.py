"""Claim evidence chains (roadmap M3).

For every hypothesis an investigation registered, the chain links:

claim -> supporting and contradicting evidence -> validation (scoring and promotion policy, checks) ->
outer-test prediction (simulation job, baseline) -> model fit (fit job, calibration job, configuration) ->
preprocessing -> evaluation plan and split -> immutable dataset revision (content digest).

Each job link carries its environment, algorithm revision (implementation fingerprint), parameters
digest, seed (``None`` is kept distinct from 0), warnings and artifacts. ``can_read`` (a callable on a
stored record) is applied to **every** linked record. A denied link is reported as ``access: denied``,
its content is withheld, and the chain is marked incomplete. Nothing is inferred across a denied link.
"""

from __future__ import annotations

from typing import Any

CHAIN_SCHEMA = "ucip.evidence-chain/1"
STATUS_PRIORITY = {"independently_replicated": 0, "provisionally_supported": 1, "inconclusive": 2, "contradicted": 3}


def _job_ref(platform, jid: str | None, role: str, can_read) -> dict[str, Any] | None:
    if not jid:
        return None
    job = platform.store.jobs.get(jid)
    if job is None:
        return {"id": jid, "role": role, "access": "missing"}
    if can_read is not None and not can_read(job):
        return {"id": jid, "role": role, "access": "denied"}
    res = job.get("result") or {}
    prov = res.get("provenance") or {}
    req = job.get("request") or {}
    return {"id": jid, "role": role, "access": "ok", "status": job.get("status"), "engine": job.get("engine_id"),
            "algorithm": job.get("algorithm_id"), "engine_version": prov.get("engine_version"),
            "implementation": (job.get("identity") or {}).get("implementation"),
            "dependencies": (job.get("identity") or {}).get("dependencies") or prov.get("package_versions"),
            "python": prov.get("python_version"), "input_hash": prov.get("input_hash"), "seed": req.get("seed"),
            "seed_given": "seed" in req and req.get("seed") is not None, "outputs_hash": job.get("outputs_hash"),
            "cached_from": job.get("cached_from"), "approvals": req.get("approvals") or [],
            "warnings": (res.get("warnings") or [])[:10],
            "artifacts": [{"id": a.get("id"), "sha256": a.get("sha256")} for a in res.get("artifacts") or []]}


def build_chains(platform, inv: dict[str, Any], *, can_read=None) -> dict[str, Any]:
    """Evidence chains for every hypothesis of an investigation, highest-priority claims first."""
    store = platform.store
    plan = store.evaluation_plans.get(inv["evaluation_plan_id"]) if inv.get("evaluation_plan_id") else None
    ds = store.datasets.get(inv["dataset_id"]) if inv.get("dataset_id") else None
    if ds is not None and can_read is not None and not can_read(ds):
        dataset = {"id": inv["dataset_id"], "access": "denied"}
    elif ds is not None:
        dataset = {"id": ds["id"], "access": "ok", "content_hash": ds.get("content_hash"), "version": ds.get("version"),
                   "license": ds.get("license"), "units": ds.get("units")}
    else:
        dataset = {"id": None, "access": "inline", "note": "inline data: no registered dataset revision"}
    ho = inv.get("holdout") or {}
    ev = ho.get("evidence") or {}
    evidence_art = {"id": ev.get("artifact_id"), "sha256": ev.get("sha256"),
                    "recomputed": (ev.get("recomputed_from_full_resolution") or {}).get("agrees")}
    if ev.get("artifact_id") and can_read is not None:
        meta = store.artifact_meta(ev["artifact_id"])
        if meta is not None and not can_read(meta):
            evidence_art = {"id": ev["artifact_id"], "access": "denied"}
    chains = []
    for idx, c in enumerate(inv.get("candidates") or []):
        hid = c.get("hypothesis_id")
        if not hid or c.get("family") == "baseline":
            continue
        h = store.hypotheses.get(hid)
        if h is None:
            chains.append({"schema": CHAIN_SCHEMA, "claim": {"hypothesis_id": hid, "access": "missing"}, "complete": False,
                           "missing": ["hypothesis record"]})
            continue
        if can_read is not None and not can_read(h):
            chains.append({"schema": CHAIN_SCHEMA, "claim": {"hypothesis_id": hid, "access": "denied"}, "complete": False,
                           "missing": ["hypothesis (access denied)"]})
            continue
        v = c.get("validation") or {}
        cal = c.get("calibration") or {}
        links = {"model_fit": _job_ref(platform, c.get("source_job"), "model_fit", can_read),
                 "calibration": _job_ref(platform, cal.get("source_job"), "calibration", can_read),
                 "simulation": _job_ref(platform, c.get("simulation_job"), "simulation", can_read),
                 "perturbation": _job_ref(platform, v.get("perturbation_job"), "robustness", can_read),
                 "ensemble": _job_ref(platform, (v.get("ensemble") or {}).get("job_id"), "robustness", can_read)}
        objective = (inv.get("stages", {}).get("question", {}).get("summary") or {}).get("objective")
        # required for re-deriving the outer-test prediction: the fit, calibration if used, and the simulation
        required = [k for k in ("model_fit", "calibration", "simulation") if links[k] is not None]
        missing = []
        if objective == "dynamics" and links["simulation"] is None:
            missing.append("simulation job (no recorded producing job for the outer-test prediction)")
        for k in required:
            if links[k]["access"] != "ok":
                missing.append(f"{k} job {links[k]['id']} ({links[k]['access']})")
            elif links[k]["status"] != "succeeded":
                missing.append(f"{k} job {links[k]['id']} is {links[k]['status']}")
        if dataset.get("access") == "denied":
            missing.append("dataset (access denied)")
        if evidence_art.get("access") == "denied" or not evidence_art.get("id"):
            missing.append("full-resolution evidence artifact" + (" (access denied)" if evidence_art.get("id") else ""))
        prom = c.get("promotion") or {}
        chains.append({
            "schema": CHAIN_SCHEMA, "candidate_index": idx, "candidate": c["name"],
            "claim": {"hypothesis_id": hid, "access": "ok", "statement": h.get("statement"), "status": h.get("status"),
                      "mathematical_form": h.get("mathematical_form")},
            "evidence": [{k: e.get(k) for k in ("kind", "description", "metric", "value", "source", "execution_id")}
                         for e in h.get("evidence") or []],
            "validation": {"scoring_policy": v.get("scoring_policy"), "promotion_policy": prom.get("policy"),
                           "decision": prom.get("decision"), "blocking": prom.get("blocking"),
                           "ranking_metric": v.get("ranking_metric"), "ranking_score": v.get("ranking_score"),
                           "holdout_r2": v.get("holdout_r2"), "skill_vs_baseline": v.get("skill_vs_baseline"),
                           "units": "native units per state" if v.get("per_state") else None},
            "prediction": {"simulation": links["simulation"], "baseline": "persistence from the forecast origin, computed "
                           "in-process" if objective == "dynamics" else "training mean, computed in-process",
                           "origin": inv.get("forecast_origin")},
            "model_fit": {"fit": links["model_fit"], "calibration": links["calibration"], "config_id": c.get("config_id"),
                          "config": c.get("config"), "equivalent_configs": c.get("equivalent_configs")},
            "robustness": {"perturbation": links["perturbation"], "ensemble": links["ensemble"]},
            "preprocessing": inv.get("preprocessing") or inv.get("data_preparation"),
            "plan": {"id": plan["id"], "plan_digest": plan["plan_digest"], "split_digest": plan["split_digest"]}
            if plan else None,
            "dataset": dataset, "evidence_artifact": evidence_art,
            "assumptions": h.get("assumptions"), "required_jobs": [links[k]["id"] for k in required],
            "complete": not missing, "missing": missing,
        })
    chains.sort(key=lambda ch: (STATUS_PRIORITY.get((ch.get("claim") or {}).get("status"), 9),
                                (ch.get("validation") or {}).get("ranking_score") or float("inf")))
    for i, ch in enumerate(chains):
        ch["priority"] = i + 1
    return {"schema": CHAIN_SCHEMA, "investigation_id": inv["id"], "chains": chains,
            "n_complete": sum(1 for ch in chains if ch["complete"])}
