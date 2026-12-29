"""Replay legacy (``ucip.scoring/1``) investigations under scoring policy 2, without rewriting them.

For every stored investigation:

* already scored under policy 2, or already linked to a correction: ``current`` / ``already_corrected``,
  nothing to do (the tool is idempotent);
* relationship objective: ``unaffected`` (static row-split scoring is identical in both policies); the
  record is labelled with its policy;
* dynamics objective with full evidence: the stored held-out record (observations and every
  candidate's predictions, not downsampled) is checked against the dataset: its first point must be
  the training endpoint, which policy 1 scored by mistake. If so, a **new, linked** corrected record is
  written with recomputed metrics and a list of conclusions that would change. The original record
  keeps its metrics and conclusions, gains a ``scoring_policy: ucip.scoring/1`` label and a link;
  hypothesis statuses in the registry are not changed: they are listed for re-evaluation;
* otherwise: ``rerun_required`` with the reason (downsampled evidence, missing predictions, dataset
  unavailable, or a record that does not match the expected legacy layout).

Run with ``apply=False`` (the default) for a dry run that writes nothing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ucip.core.schemas import new_id, utcnow
from ucip.discovery import scoring

TOOL_VERSION = "ucip.rescore/1"


def _objective(doc: dict[str, Any]) -> str | None:
    q = ((doc.get("stages") or {}).get("question") or {}).get("summary") or {}
    return q.get("objective") or (doc.get("request") or {}).get("objective")


def _load_frame(platform, doc):
    import pandas as pd

    req = doc.get("request") or {}
    if req.get("dataset_id"):
        try:
            return platform.datasets.load_frame(req["dataset_id"]), None
        except Exception as exc:
            return None, f"dataset {req['dataset_id']} unavailable: {type(exc).__name__}"
    if req.get("data"):
        return pd.DataFrame(req["data"]), None
    return None, "no dataset or inline data on the request"


def classify(platform, doc: dict[str, Any]) -> dict[str, Any]:
    """Decide what the rescoring tool would do with one record. Pure: writes nothing."""
    base = {"id": doc["id"], "question": doc.get("question")}
    if doc.get("corrected_record_id"):
        return {**base, "action": "already_corrected", "corrected_record_id": doc["corrected_record_id"]}
    if doc.get("corrected_from"):
        return {**base, "action": "current", "reason": "this is a corrected record"}
    if doc.get("scoring_policy") == scoring.SCORING_POLICY:
        return {**base, "action": "current"}
    if doc.get("status") != "succeeded":
        return {**base, "action": "not_scored", "reason": f"status {doc.get('status')}"}
    obj = _objective(doc)
    if obj == "relationship":
        return {**base, "action": "unaffected", "reason": "static relationship scoring is unchanged by policy 2"}
    if obj != "dynamics":
        return {**base, "action": "not_scored", "reason": f"objective {obj} has no held-out forecast scores"}
    ho = doc.get("holdout")
    if not ho:
        return {**base, "action": "rerun_required", "reason": "no stored held-out record"}
    if ho.get("downsampled"):
        return {**base, "action": "rerun_required", "reason": "stored held-out evidence is downsampled"}
    scored = [c for c in doc.get("candidates") or [] if (c.get("validation") or {}).get("holdout_rmse") is not None]
    missing = [c["name"] for c in scored if not c.get("holdout_prediction")]
    if missing:
        return {**base, "action": "rerun_required", "reason": f"predictions not stored for {missing[:3]}"}
    df, err = _load_frame(platform, doc)
    if df is None:
        return {**base, "action": "rerun_required", "reason": err}
    tcol = ((doc["stages"].get("question") or {}).get("summary") or {}).get("time_column")
    states = list(ho["variables"])
    try:
        d = df[[tcol, *states]].dropna().sort_values(tcol, kind="mergesort")
    except KeyError as exc:
        return {**base, "action": "rerun_required", "reason": f"dataset no longer has column {exc}"}
    frac = float((doc.get("request") or {}).get("holdout_fraction", 0.25))
    n_train = max(5, int(round(len(d) * (1 - frac))))
    times = d[tcol].to_numpy(float)
    legacy_x = np.asarray(ho["x"], float)
    if len(legacy_x) != len(d) - n_train + 1 or not np.allclose(legacy_x, times[n_train - 1:], rtol=0, atol=0):
        return {**base, "action": "rerun_required",
                "reason": "stored held-out times do not match the legacy layout (training endpoint + future points)"}
    try:
        scoring.forecast_split(times, n_train)
    except Exception as exc:
        return {**base, "action": "rerun_required", "reason": f"time axis no longer valid under policy 2: {exc}"}
    return {**base, "action": "correct", "n_train": n_train, "states": states, "time_column": tcol,
            "n_legacy_points": len(legacy_x), "n_future_points": len(legacy_x) - 1,
            "_d": d, "_n_train": n_train}


def _corrected(doc: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    d, n_train, states = plan["_d"], plan["_n_train"], plan["states"]
    req = doc.get("request") or {}
    scales = scoring.training_scales({s: d[s].to_numpy(float)[:n_train] for s in states}, req.get("state_scales"))
    ho = doc["holdout"]
    observed = {s: np.asarray(ho["observed"][s], float)[1:] for s in states}  # drop the forecast origin
    cands, changes = [], []
    base_score = None
    rescored = []
    for c in doc.get("candidates") or []:
        legacy_v = c.get("validation") or {}
        pred = c.get("holdout_prediction")
        if pred is None or legacy_v.get("holdout_rmse") is None:
            cands.append({**c, "validation": {**legacy_v, "scoring_policy": scoring.SCORING_POLICY,
                                              "status": legacy_v.get("status") or "not_scored"}})
            continue
        fut = {s: np.asarray(pred[s], float)[1:] for s in states}
        v = {k: legacy_v.get(k) for k in ("name", "family", "complexity", "robust_to_1pct_noise")}
        v.update(scoring.score_dynamics(observed, fut, scales))
        v["legacy"] = {k: legacy_v.get(k) for k in ("holdout_rmse", "holdout_r2", "skill_vs_baseline",
                                                       "residual_lag1_autocorr")}
        rescored.append((c, v, fut))
        if c.get("family") == "baseline" and v.get("ranking_score") is not None and base_score is None:
            base_score = v
    out_cands = []
    for c, v, fut in rescored:
        if v is not base_score:
            v["skill_vs_baseline"], v["skill_reason"] = scoring.skill(v["ranking_score"], base_score["ranking_score"]
                                                                      if base_score else None)
            if base_score:
                v["skill_per_state"] = scoring.per_state_skill(v, base_score)
        would = None
        if c.get("family") != "baseline":
            would = scoring.status_under_policy(v)
            if c.get("status") and would != c["status"]:
                changes.append({"candidate": c["name"], "hypothesis_id": c.get("hypothesis_id"),
                                "recorded_status": c["status"], "status_under_policy_2": would,
                                "legacy": v["legacy"], "corrected": {k: v.get(k) for k in
                                                                     ("ranking_metric", "ranking_score", "holdout_r2",
                                                                      "skill_vs_baseline")}})
        out_cands.append({**c, "validation": v, "holdout_prediction": {s: x.tolist() for s, x in fut.items()},
                          "status_under_policy_2": would})
    names = {c["name"] for c, _, _ in rescored}
    out_cands += [c for c in cands if c["name"] not in names]
    ranked = sorted([c for c in out_cands if (c.get("validation") or {}).get("ranking_score") is not None],
                    key=lambda c: (c["validation"]["ranking_score"], c.get("complexity") or 0))
    table = [{"rank": i + 1, "name": c["name"], "ranking_metric": c["validation"]["ranking_metric"],
              "ranking_score": c["validation"]["ranking_score"], "holdout_rmse": c["validation"].get("holdout_rmse"),
              "holdout_nrmse": c["validation"].get("holdout_nrmse"), "holdout_r2": c["validation"].get("holdout_r2"),
              "skill_vs_baseline": c["validation"].get("skill_vs_baseline"),
              "residual_dependence": (c["validation"].get("residual_dependence") or {}).get("status"),
              "complexity": c.get("complexity"), "status_under_policy_2": c.get("status_under_policy_2") or "baseline",
              "recorded_status": c.get("status", "baseline")} for i, c in enumerate(ranked)]
    origin_t = float(ho["x"][0])
    new_ho = {**ho, "x": list(ho["x"][1:]), "observed": {s: observed[s].tolist() for s in states},
              "n_points": len(ho["x"]) - 1, "stored_points": len(ho["x"]) - 1, "scoring_policy": scoring.SCORING_POLICY,
              "origin": {"time": origin_t, "state": {s: float(ho["observed"][s][0]) for s in states},
                         "role": "initial condition (training endpoint); not a held-out observation"}}
    payload = scoring.evidence_payload({"objective": "dynamics", "x": new_ho["x"], "variables": states,
                                        "origin": new_ho["origin"], "observed": new_ho["observed"],
                                        "scales": scales},
                                       {f"{i}:{c['name']}": c["holdout_prediction"] for i, c in enumerate(out_cands)
                                        if c.get("holdout_prediction") is not None})
    check = scoring.recompute_from_evidence(payload, {f"{i}:{c['name']}": c["validation"] for i, c in enumerate(out_cands)})
    new_ho["evidence"] = {"sha256": check["sha256"], "recomputed_from_full_resolution":
                          {k: check[k] for k in ("agrees", "checked", "mismatches")}}
    return {"id": new_id("inv"), "kind": "investigation", "status": "succeeded", "question": doc.get("question"),
            "request": doc.get("request"), "owner": doc.get("owner"), "dataset_id": doc.get("dataset_id"),
            "corrected_from": doc["id"], "correction": {"tool": TOOL_VERSION, "at": utcnow().isoformat(),
                                                       "method": "replay of the stored full-resolution held-out record "
                                                                 "with the forecast origin removed"},
            "scoring_policy": scoring.SCORING_POLICY, "scoring_policy_detail": scoring.POLICY_2,
            "stages": {"comparison": {"status": "completed", "summary": {"ranking": table,
                                                                         "scoring_policy": scoring.SCORING_POLICY}}},
            "jobs": list(doc.get("jobs") or []), "hypothesis_ids": list(doc.get("hypothesis_ids") or []),
            "candidates": out_cands, "holdout": new_ho, "forecast_origin": new_ho["origin"],
            "conclusion_changes": changes, "requires_reevaluation": sorted({x["hypothesis_id"] for x in changes
                                                                            if x.get("hypothesis_id")}),
            "note": "Hypothesis statuses in the registry were not changed by this correction; re-evaluate those listed."}, \
        payload


def rescore(platform, *, apply: bool = False, limit: int = 10_000) -> dict[str, Any]:
    """Dry-run (default) or apply the policy-2 replay over every stored investigation."""
    store = platform.store
    results = []
    for doc in store.research_projects.list(kind="investigation", limit=limit):
        plan = classify(platform, doc)
        entry = {k: v for k, v in plan.items() if not k.startswith("_")}
        if plan["action"] == "correct":
            corrected, payload = _corrected(doc, plan)
            entry["conclusion_changes"] = corrected["conclusion_changes"]
            entry["evidence_agrees"] = corrected["holdout"]["evidence"]["recomputed_from_full_resolution"]["agrees"]
            if apply:
                art = store.put_artifact(payload, f"{corrected['id']}-holdout-evidence.json", "application/json",
                                         description=f"corrected held-out evidence for {doc['id']}", owner=doc.get("owner"))
                corrected["holdout"]["evidence"]["artifact_id"] = art.id
                store.research_projects.put(corrected, kind="investigation")

                def link(d, cid=corrected["id"]):
                    d.update(scoring_policy=scoring.LEGACY_SCORING_POLICY, legacy_metrics=True, corrected_record_id=cid)
                    return d

                store.research_projects.modify(doc["id"], link)
                entry["corrected_record_id"] = corrected["id"]
        elif plan["action"] in ("unaffected", "rerun_required") and apply and not doc.get("scoring_policy"):
            def label(d, act=plan["action"], why=plan.get("reason")):
                d.update(scoring_policy=scoring.LEGACY_SCORING_POLICY, legacy_metrics=act == "rerun_required",
                         rescore={"action": act, "reason": why, "tool": TOOL_VERSION})
                return d

            store.research_projects.modify(doc["id"], label)
        results.append(entry)
    counts: dict[str, int] = {}
    for r in results:
        counts[r["action"]] = counts.get(r["action"], 0) + 1
    if apply:
        store.audit("system", "rescore_investigations", "", {"counts": counts, "tool": TOOL_VERSION})
    return {"tool": TOOL_VERSION, "policy": scoring.SCORING_POLICY, "dry_run": not apply, "counts": counts,
            "records": results}
