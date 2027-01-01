"""Evidence summary of a discovery run (roadmap M7): one normalized record behind the workbench evidence panel,
the SDK, the CLI and MCP. Its JSON Schema is ``contracts/v1/result-summary.schema.json``.

The summary is a *view* of what is stored. It computes nothing new: every number in it comes from the run
record. Fields the record does not have are reported as missing (``null`` plus a reason), never filled in.
Records written before the current scoring policy are labelled ``legacy`` and keep their stored values.

Contents:

* the split timeline (training range, forecast origin used as the initial condition, held-out range) and the
  downsampling of the stored chart series;
* the scoring and promotion policy versions, and the baseline;
* each candidate's native errors per state, normalized error with its reason, R², skill against the baseline,
  parameter uncertainty (standard errors) where calibration produced it, and promotion checks counted as
  passed, failed, unavailable and missing;
* conflicting findings (a replication that disagrees with the original decision, or several supported
  candidates with different structure), the reproducibility state and links to the jobs.
"""

from __future__ import annotations

from typing import Any

from ucip.discovery import scoring

SCHEMA = "ucip.result-summary/1"
# used only for records whose promotion policy is not stored with them
FALLBACK_REQUIRED_CHECKS = ("simulation_completed", "outer_skill", "outer_r2", "residual_dependence",
                            "perturbation_stability")


def _range(xs: list[Any]) -> dict[str, Any] | None:
    return {"start": xs[0], "end": xs[-1], "n": len(xs)} if xs else None


def _checks(promotion: dict[str, Any] | None, required: tuple[str, ...]) -> dict[str, Any]:
    checks = list((promotion or {}).get("checks") or [])
    names = {c["name"] for c in checks}
    counts = {k: sum(c["status"] == k for c in checks) for k in ("passed", "failed", "unavailable")}
    missing = [n for n in required if n not in names]
    return {"items": [{k: c.get(k) for k in ("name", "status", "value", "threshold", "rationale", "mandatory")}
                      for c in checks], **counts, "missing": missing}


def _candidate(c: dict[str, Any], required: tuple[str, ...]) -> dict[str, Any]:
    v = c.get("validation") or {}
    per_state = {s: {"rmse": d.get("rmse"), "mae": d.get("mae"), "r2": d.get("r2"), "r2_reason": d.get("r2_reason"),
                     "n": d.get("n")} for s, d in (v.get("per_state") or {}).items()}
    cal = c.get("calibration") or {}
    se = cal.get("standard_errors")
    return {
        "name": c.get("name"), "family": c.get("family"), "kind": c.get("kind"), "status": c.get("status"),
        "equations": c.get("calibrated_equations") or c.get("equations"), "complexity": c.get("complexity"),
        "native_errors": per_state or None,
        "native_errors_reason": None if per_state else (v.get("reason") or "not scored"),
        "holdout_rmse": v.get("holdout_rmse"), "holdout_rmse_reason": v.get("holdout_rmse_reason"),
        "holdout_nrmse": v.get("holdout_nrmse"), "holdout_nrmse_reason": v.get("holdout_nrmse_reason"),
        "holdout_r2": v.get("holdout_r2"), "holdout_r2_reason": v.get("holdout_r2_reason"),
        "skill_vs_baseline": v.get("skill_vs_baseline"), "skill_reason": v.get("skill_reason"),
        "uncertainty": {"standard_errors": se, "identifiability": cal.get("identifiability"),
                        "source_job": cal.get("source_job")} if se is not None else None,
        "uncertainty_reason": None if se is not None else "no calibration standard errors in the record",
        "decision": (v.get("promotion") or c.get("promotion") or {}).get("decision"),
        "checks": _checks(v.get("promotion") or c.get("promotion"), required if c.get("kind") != "baseline" else ()),
        "jobs": [j for j in (c.get("simulation_job"), c.get("source_job"), cal.get("source_job")) if j],
    }


def _conflicts(cands: list[dict[str, Any]], replications: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    supported = [c for c in cands if c["decision"] in ("supported", "provisionally_supported")]
    structures = {str(sorted((c["equations"] or {}).items())) for c in supported}
    if len(structures) > 1:
        out.append({"kind": "multiple_supported_structures", "candidates": [c["name"] for c in supported],
                    "detail": "more than one structurally different candidate passed promotion"})
    for rep in replications:
        for row in rep.get("results") or []:
            orig = next((c for c in cands if c["name"] == row.get("candidate")), None)
            if orig and orig["decision"] in ("supported", "provisionally_supported") and row.get("decision") in (
                    "not_replicated", "failed", "refuted"):
                out.append({"kind": "replication_disagrees", "candidates": [orig["name"]], "replication_id": rep["id"],
                            "detail": f"original {orig['decision']}, replication {row.get('decision')}"})
    return out


def summarize(doc: dict[str, Any], *, replications: list[dict[str, Any]] | None = None,
              optional_services: dict[str, bool] | None = None) -> dict[str, Any]:
    ho = doc.get("holdout") or {}
    policy = doc.get("scoring_policy")
    legacy = policy != scoring.SCORING_POLICY
    origin = ho.get("origin") or doc.get("forecast_origin")
    xs = list(ho.get("x") or [])
    pol = doc.get("promotion_policy")
    pol_id = pol.get("id") if isinstance(pol, dict) else pol
    required = (tuple(ch["name"] for ch in pol.get("checks") or [] if ch.get("mandatory"))
                if isinstance(pol, dict) else FALLBACK_REQUIRED_CHECKS)
    cands = [_candidate(c, required) for c in doc.get("candidates") or []]
    base_name = ((doc.get("stages") or {}).get("validation", {}).get("summary") or {}).get("baseline")
    base = next((c for c in cands if c["name"] == base_name or c["kind"] == "baseline"), None)
    preds = {c["name"]: c.get("holdout_prediction") for c in doc.get("candidates") or [] if c.get("holdout_prediction")}
    reps = replications or []
    evidence = ho.get("evidence") or {}
    warnings = []
    if legacy:
        warnings.append(f"legacy record: scored under {policy or 'ucip.scoring/1 (unlabelled)'}; values are shown as "
                        "stored and are not comparable with the current policy")
    if not ho:
        warnings.append("no held-out record stored; timeline and series unavailable")
    return {
        "schema": SCHEMA, "run_id": doc.get("id"), "question": doc.get("question"), "status": doc.get("status"),
        "legacy": legacy, "warnings": warnings,
        "policies": {"scoring": policy or "ucip.scoring/1", "promotion": pol_id,
                     "selection": doc.get("selection_protocol")},
        "timeline": {
            "x_label": ho.get("x_label"),
            "initialization": ({"time": origin.get("time"), "index": origin.get("index"), "state": origin.get("state"),
                                "role": origin.get("role")} if origin else None),
            "forecast": _range(xs),
            "n_points": ho.get("n_points"), "stored_points": ho.get("stored_points"),
            "downsampled": bool(ho.get("downsampled")),
        },
        "baseline": {"name": base["name"], "holdout_rmse": base["holdout_rmse"], "holdout_nrmse": base["holdout_nrmse"]}
        if base else None,
        "candidates": cands,
        "conflicts": _conflicts(cands, reps),
        "reproducibility": {
            "evidence_sha256": evidence.get("sha256"),
            "full_resolution_artifact": evidence.get("artifact_id"),
            "recomputed_from_full_resolution": evidence.get("recomputed_from_full_resolution"),
            "replications": [{"id": r["id"], "decisions": [x.get("decision") for x in r.get("results") or []]}
                             for r in reps],
            "status": "replicated" if reps else "not replicated",
        },
        "series": {"x": xs, "observed": ho.get("observed") or {}, "predictions": preds,
                   "downsampled": bool(ho.get("downsampled")),
                   "full_resolution_export": (f"/api/v1/artifacts/{evidence['artifact_id']}"
                                              if evidence.get("artifact_id") else None)},
        "jobs": list(doc.get("jobs") or []),
        "optional_services": optional_services or {},
    }
