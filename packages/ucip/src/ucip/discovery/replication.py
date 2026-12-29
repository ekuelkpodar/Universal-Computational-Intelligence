"""Replication of a promoted discovery on fresh data (roadmap M2).

A candidate promoted to ``provisionally_supported`` can become ``independently_replicated`` only here:
its *frozen* model (no refitting, no reselection) is evaluated on a different dataset. For dynamics,
it is simulated from the first fresh observation over every later one. For relationships, its expression
is evaluated on every fresh row with the original preprocessing. The original investigation's
criteria apply: skill > 0.5 against the same kind of baseline, R² > 0.8 and (dynamics) no failed
residual-dependence check.

"Independent" is a property of how the data were collected, which UCIP cannot verify. The submitter
states it in ``independence_note`` and it is recorded verbatim. Data identical to the original
(same content digest) is refused.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ucip.core.errors import InputValidationError
from ucip.core.schemas import new_id, utcnow
from ucip.core.systems import Evidence
from ucip.discovery import scoring

PROTOCOL = "ucip.replication/1"
SKILL_MIN, R2_MIN = 0.5, 0.8


def replicate(platform, inv_id: str, dataset_id: str, *, independence_note: str, owner: str | None = None,
              time_column: str | None = None) -> dict[str, Any]:
    from ucip.discovery import nested
    from ucip.discovery.pipeline import _divergence_bound, _future_prediction
    from ucip.evaluation import preprocess as PRE

    if not independence_note or len(independence_note.strip()) < 10:
        raise InputValidationError("state how the fresh data were collected independently (independence_note)")
    inv = platform.store.research_projects.get(inv_id)
    if inv is None or inv.get("kind") != "investigation" or inv.get("status") != "succeeded":
        raise InputValidationError(f"{inv_id} is not a succeeded investigation")
    promoted = [c for c in inv.get("candidates", []) if c.get("status") == "provisionally_supported"]
    if not promoted:
        raise InputValidationError("the investigation has no provisionally supported candidate to replicate")
    new = platform.datasets.get(dataset_id)
    orig = platform.datasets.get(inv["dataset_id"]) if inv.get("dataset_id") else None
    if orig and new.get("content_hash") and new["content_hash"] == orig.get("content_hash"):
        raise InputValidationError("replication needs fresh data: the dataset is identical to the original")
    df = platform.datasets.load_frame(dataset_id)
    req = inv["request"]
    objective = inv["stages"]["question"]["summary"]["objective"]
    rec: dict[str, Any] = {"id": new_id("rep"), "kind": "replication", "protocol": PROTOCOL, "investigation_id": inv_id,
                           "dataset_id": dataset_id, "dataset_content_hash": new.get("content_hash"),
                           "independence_note": independence_note.strip(), "owner": owner, "created_at": utcnow().isoformat(),
                           "criteria": {"skill_min": SKILL_MIN, "r2_min": R2_MIN, "residual_dependence": "not failed"},
                           "results": []}
    if objective == "dynamics":
        t = time_column or inv["stages"]["question"]["summary"]["time_column"]
        states = list(inv["holdout"]["variables"])
        missing = [c for c in [t, *states] if c not in df.columns]
        if missing:
            raise InputValidationError(f"fresh dataset lacks columns {missing}")
        d = df[[t, *states]].dropna().sort_values(t, kind="mergesort")
        times = d[t].to_numpy(float)
        scoring.forecast_split(times, 1)  # ordering, duplicates, at least one future point
        obs = {s: d[s].to_numpy(float)[1:] for s in states}
        x0 = {s: float(d[s].iloc[0]) for s in states}
        scales = scoring.training_scales({s: d[s].to_numpy(float) for s in states}, req.get("state_scales"))
        base = scoring.score_dynamics(obs, {s: [x0[s]] * (len(d) - 1) for s in states}, scales)
        bound = _divergence_bound(d, states)
        for c in promoted:
            row: dict[str, Any] = {"candidate": c["name"], "hypothesis_id": c.get("hypothesis_id")}
            eqs = c.get("calibrated_equations") or c.get("equations")
            if c["family"] == "dmd" or not eqs:
                row.update(decision="not_evaluated", reason="frozen DMD operators are not stored; refit would be required")
                rec["results"].append(row)
                continue
            job = platform.jobs.run_sync(_ode_request(eqs, x0, times.tolist(), bound), owner=owner, parent=rec["id"])
            pred, why = _future_prediction(job.get("result") if job["status"] == "succeeded" else None, times.tolist(), states)
            if pred is None:
                row.update(decision="not_evaluated", reason=why, job_id=job["id"])
                rec["results"].append(row)
                continue
            v = scoring.score_dynamics(obs, pred, scales)
            v["skill_vs_baseline"], v["skill_reason"] = scoring.skill(v["ranking_score"], base["ranking_score"])
            row.update(validation=scoring.json_safe(v), job_id=job["id"], decision=_decide(v, dynamics=True))
            rec["results"].append(row)
    else:
        target = inv["holdout"]["variables"][0]
        prep = inv.get("preprocessing")
        feats = (prep or {}).get("columns") or req.get("feature_columns") or [c for c in df.columns if c != target]
        missing = [c for c in [*feats, target] if c not in df.columns]
        if missing:
            raise InputValidationError(f"fresh dataset lacks columns {missing}")
        d = df[[*feats, target]].dropna()
        te = PRE.transform(prep, d) if prep else d
        y = te[target].to_numpy(float)
        base_expr = next((c["expression"] for c in inv["candidates"] if c["family"] == "baseline"), None)
        base_rmse = nested.rmse(y, nested.eval_expression(base_expr, feats, te)) if base_expr else None
        for c in promoted:
            row = {"candidate": c["name"], "hypothesis_id": c.get("hypothesis_id")}
            try:
                yh = nested.eval_expression(c["expression"], feats, te)
                rmse = nested.rmse(y, yh)
                if rmse is None:
                    raise ValueError("non-finite predictions")
            except Exception as exc:
                row.update(decision="not_evaluated", reason=f"could not evaluate: {exc}")
                rec["results"].append(row)
                continue
            r2, r2_reason = scoring.r2_score(y, yh)
            sk, sk_reason = scoring.skill(rmse, base_rmse)
            v = {"holdout_rmse": rmse, "holdout_r2": r2, "holdout_r2_reason": r2_reason, "n_scored": int(len(y)),
                 "skill_vs_baseline": sk, "skill_reason": sk_reason,
                 "residual_dependence": {"status": "inapplicable", "reason": "rows are not ordered"}}
            row.update(validation=v, decision=_decide(v, dynamics=False))
            rec["results"].append(row)
    for row in rec["results"]:
        hid = row.get("hypothesis_id")
        if not hid or row["decision"] == "not_evaluated":
            continue
        v = row["validation"]
        kind = {"replicated": "supporting", "failed": "contradicting"}.get(row["decision"], "inconclusive")
        platform.hypotheses.add_evidence(hid, Evidence(
            kind=kind, quality="moderate", source=f"replication:{rec['id']} dataset:{dataset_id}",
            description=f"Frozen model evaluated on fresh dataset {dataset_id} (content {str(new.get('content_hash'))[:12]}): "
                        f"R²={_f(v.get('holdout_r2'))}, skill vs baseline={_f(v.get('skill_vs_baseline'))}, "
                        f"residual dependence {(v.get('residual_dependence') or {}).get('status')}; "
                        f"independence (as declared): {rec['independence_note'][:200]} [{PROTOCOL}]"))
        target_status = {"replicated": "independently_replicated", "failed": "contradicted"}.get(row["decision"])
        if target_status:
            try:
                platform.hypotheses.set_status(hid, target_status, f"{PROTOCOL} on {dataset_id}", actor=owner or "system")
                row["hypothesis_status"] = target_status
            except InputValidationError as exc:  # transition rules are enforced by the registry, and reported
                row["hypothesis_status_error"] = str(exc)
    platform.store.research_projects.put(rec, kind="replication")
    return rec


def _decide(v: dict[str, Any], *, dynamics: bool) -> str:
    sk, r2 = v.get("skill_vs_baseline"), v.get("holdout_r2")
    dep = (v.get("residual_dependence") or {}).get("status")
    if sk is not None and sk <= 0:
        return "failed"
    if sk is None or r2 is None or (dynamics and dep in (None, "unavailable")):
        return "inconclusive"
    if sk > SKILL_MIN and r2 > R2_MIN and dep != "failed":
        return "replicated"
    return "inconclusive"


def _ode_request(eqs, x0, times, bound):
    from ucip.core.schemas import EngineRequest

    return EngineRequest(engine_id="numerical", algorithm_id="ode_solve",
                         inputs={"equations": eqs, "initial_conditions": x0, "t_span": [times[0], times[-1]],
                                 "t_eval": times, "n_points": len(times), "method": "LSODA", "rtol": 1e-6, "atol": 1e-9,
                                 "divergence_bound": bound}, timeout_s=300)


def _f(x: Any) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3g}"
