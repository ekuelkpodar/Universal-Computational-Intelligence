"""Portable research bundle for one investigation (roadmap M3).

The layout follows RO-Crate 1.1 and the Process Run Crate profile 0.5
(https://w3id.org/ro/wfrun/process/0.5). Each engine job and the investigation itself are recorded as a
``CreateAction`` with an ``instrument`` (``SoftwareApplication``), an ``object`` (inputs) and a
``result`` (outputs).

Files::

    ro-crate-metadata.json   crate graph (RO-Crate 1.1 JSON-LD)
    investigation.json       the investigation record (credential-like keys removed)
    evidence_chains.json     claim -> ... -> dataset chains (ucip.evidence-chain/1)
    evaluation_plan.json     the immutable plan and split, if one was registered
    jobs/<id>.json           request, result and provenance of every job a chain references
    artifacts/<sha256>.json  full-resolution evidence (and other readable job artifacts)
    data/<name>              dataset bytes, only with include_data=True and a declared licence
    verify.py                standalone verifier (standard library only)
    MANIFEST.sha256          sha256sum-format digest of every other file
    README.md                how to verify; what the bundle does and does not claim

What the bundle does **not** implement is listed in ``PROFILE_GAPS`` and copied into README.md and
the crate.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from ucip.core.schemas import utcnow
from ucip.evidence.chain import build_chains

BUNDLE_SCHEMA = "ucip.research-bundle/1"
RO_CRATE = "https://w3id.org/ro/crate/1.1"
PROCESS_RUN_CRATE = "https://w3id.org/ro/wfrun/process/0.5"
CODE_LICENSE = "https://spdx.org/licenses/Apache-2.0"
VERIFY_COMMAND = "python -I verify.py . --deep"
PROFILE_GAPS = [
    "Workflow Run Crate (https://w3id.org/ro/wfrun/workflow/0.5) is not claimed: the discovery pipeline is not "
    "exported as a ComputationalWorkflow with FormalParameter inputs and outputs.",
    "Provenance Run Crate step-level ControlActions / HowToSteps are not emitted.",
    "Job parameters are stored as JSON files, not as PropertyValue entities linked to FormalParameters.",
    "Agents are recorded as the UCIP runtime; persons are referenced by user name only (no ORCID).",
    "The crate is not validated against an external RO-Crate validator in CI; verify.py checks structure, "
    "digests and internal references only.",
]
_SECRETISH = re.compile(r"(token|secret|password|passwd|api[_-]?key|credential|authorization)", re.I)


def _scrub(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: ("<removed>" if _SECRETISH.search(str(k)) else _scrub(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


def _write(root: Path, rel: str, data: bytes) -> dict[str, Any]:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return {"@id": rel, "sha256": hashlib.sha256(data).hexdigest(), "contentSize": len(data)}


def _jdump(obj: Any) -> bytes:
    return json.dumps(obj, indent=2, sort_keys=True, default=str).encode()


def export_bundle(platform, inv_id: str, out_dir: str | os.PathLike, *, can_read=None, include_data: bool = False,
                  license: str | None = None) -> dict[str, Any]:
    """Write the bundle for ``inv_id`` into ``out_dir``, which must be empty or absent. Returns a summary."""
    inv = platform.store.research_projects.get(inv_id)
    if inv is None or "candidates" not in inv:
        raise ValueError(f"unknown investigation {inv_id}")
    if can_read is not None and not can_read(inv):
        raise PermissionError(f"investigation {inv_id} not found")
    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty")
    root.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    software: dict[str, dict[str, Any]] = {}
    excluded: list[dict[str, Any]] = []

    chains = build_chains(platform, inv, can_read=can_read)
    files.append({**_write(root, "investigation.json", _jdump(_scrub(inv))), "@type": "File",
                  "encodingFormat": "application/json", "name": "Investigation record"})
    plan = platform.store.evaluation_plans.get(inv["evaluation_plan_id"]) if inv.get("evaluation_plan_id") else None
    if plan is not None:
        files.append({**_write(root, "evaluation_plan.json", _jdump(_scrub(plan))), "@type": "File",
                      "encodingFormat": "application/json", "name": "Evaluation plan (fixed before fitting)"})

    # evidence artifact
    ev = (inv.get("holdout") or {}).get("evidence") or {}
    ev_ref: dict[str, Any] = {"sha256": ev.get("sha256"), "artifact_id": ev.get("artifact_id")}
    if ev.get("artifact_id"):
        meta = platform.store.artifact_meta(ev["artifact_id"])
        if meta is None or (can_read is not None and not can_read(meta)):
            ev_ref["excluded"] = "missing" if meta is None else "access denied"
            excluded.append({"what": f"evidence artifact {ev['artifact_id']}", "why": ev_ref["excluded"]})
        else:
            data = platform.store.get_artifact_bytes(ev["artifact_id"])
            files.append({**_write(root, f"artifacts/{meta['sha256']}.json", data), "@type": "File",
                          "encodingFormat": "application/json", "name": "Full-resolution held-out evidence"})
    chains["evidence_artifact"] = ev_ref

    # jobs behind the chains (and the robustness jobs they cite)
    job_ids: list[str] = []
    for ch in chains["chains"]:
        for section in ("prediction", "model_fit", "robustness"):
            for v in (ch.get(section) or {}).values():
                if isinstance(v, dict) and v.get("id") and v.get("access") == "ok" and v["id"] not in job_ids:
                    job_ids.append(v["id"])
    for jid in job_ids:
        job = platform.store.jobs.get(jid)
        if job is None or (can_read is not None and not can_read(job)):
            excluded.append({"what": f"job {jid}", "why": "missing" if job is None else "access denied"})
            continue
        rec = _scrub({k: job.get(k) for k in ("id", "engine_id", "algorithm_id", "status", "request", "result", "identity",
                                               "cache_key", "cached_from", "produced_by", "outputs_hash", "created_at",
                                               "started_at", "ended_at", "reproduction_of", "reproduction")})
        fe = _write(root, f"jobs/{jid}.json", _jdump(rec))
        files.append({**fe, "@type": "File", "encodingFormat": "application/json", "name": f"Job {jid}"})
        sw_id = f"#software-{job['engine_id']}.{job['algorithm_id']}"
        prov = (job.get("result") or {}).get("provenance") or {}
        software.setdefault(sw_id, {"@id": sw_id, "@type": "SoftwareApplication",
                                    "name": f"UCIP {job['engine_id']}.{job['algorithm_id']}",
                                    "softwareVersion": prov.get("engine_version"),
                                    "identifier": (job.get("identity") or {}).get("implementation")})
        actions.append({"@id": f"#run-{jid}", "@type": "CreateAction", "name": f"{job['engine_id']}.{job['algorithm_id']}",
                        "instrument": {"@id": sw_id}, "object": [{"@id": f"jobs/{jid}.json"}],
                        "result": [{"@id": f"jobs/{jid}.json"}], "startTime": job.get("started_at"),
                        "endTime": job.get("ended_at"), "agent": {"@id": "#ucip-runtime"},
                        "actionStatus": {"@id": "http://schema.org/CompletedActionStatus" if job.get("status") ==
                                         "succeeded" else "http://schema.org/FailedActionStatus"}})
        for art in (job.get("result") or {}).get("artifacts") or []:
            meta = platform.store.artifact_meta(art.get("id", "")) if art.get("id") else None
            if meta is None or (can_read is not None and not can_read(meta)):
                excluded.append({"what": f"artifact {art.get('id')} of job {jid}",
                                 "why": "missing" if meta is None else "access denied"})
                continue
            rel = f"artifacts/{meta['sha256']}.json" if meta.get("media_type") == "application/json" \
                else f"artifacts/{meta['sha256']}.bin"
            if not (root / rel).exists():
                files.append({**_write(root, rel, platform.store.get_artifact_bytes(art["id"])), "@type": "File",
                              "encodingFormat": meta.get("media_type"), "name": meta.get("name")})

    # dataset: bytes only when asked and licensed; otherwise the digest stands in
    ds = platform.store.datasets.get(inv["dataset_id"]) if inv.get("dataset_id") else None
    data_entities: list[dict[str, Any]] = []
    if ds is not None:
        lic = ds.get("license")
        allowed = include_data and lic not in (None, "", "unspecified") and (can_read is None or can_read(ds))
        ent = {"@id": f"#dataset-{ds['id']}", "@type": "Dataset", "name": ds.get("name"), "version": ds.get("version"),
               "identifier": f"sha256:{ds.get('content_hash')}", "license": lic or "NOASSERTION"}
        if allowed:
            data = platform.store.get_artifact_bytes(ds["artifact_id"])
            name = re.sub(r"[^A-Za-z0-9._-]", "_", f"{ds['id']}.{ds.get('format') or 'bin'}")
            fe = {**_write(root, f"data/{name}", data), "@type": "File", "encodingFormat": ds.get("format"),
                  "name": ds.get("name"), "license": lic}
            files.append(fe)
            ent["hasPart"] = [{"@id": fe["@id"]}]
        else:
            excluded.append({"what": f"dataset {ds['id']} bytes",
                             "why": "include_data not requested" if not include_data else
                             "no licence declared on the dataset" if lic in (None, "", "unspecified") else "access denied"})
        data_entities.append(ent)

    files.append({**_write(root, "evidence_chains.json", _jdump(_scrub(chains))), "@type": "File",
                  "encodingFormat": "application/json", "name": "Evidence chains"})
    verifier = Path(__file__).with_name("verify_bundle.py").read_bytes()
    files.append({**_write(root, "verify.py", verifier), "@type": ["File", "SoftwareSourceCode"],
                  "programmingLanguage": "Python", "name": "Offline bundle verifier", "license": CODE_LICENSE})
    inv_action = {"@id": f"#investigation-{inv_id}", "@type": "CreateAction", "name": "UCIP discovery investigation",
                  "instrument": {"@id": "#ucip-discovery"}, "agent": {"@id": "#ucip-runtime"},
                  "object": [{"@id": e["@id"]} for e in data_entities] + ([{"@id": "evaluation_plan.json"}] if plan else []),
                  "result": [{"@id": "investigation.json"}, {"@id": "evidence_chains.json"}],
                  "startTime": inv.get("created_at"), "endTime": inv.get("completed_at") or inv.get("updated_at"),
                  "actionStatus": {"@id": "http://schema.org/CompletedActionStatus" if inv.get("status") == "completed"
                                   else "http://schema.org/FailedActionStatus"}}
    readme = _readme(inv, excluded).encode()
    files.append({**_write(root, "README.md", readme), "@type": "File", "encodingFormat": "text/markdown",
                  "name": "Bundle README"})
    import ucip

    root_ent = {"@id": "./", "@type": "Dataset", "name": f"UCIP research bundle for {inv_id}",
                "description": (inv.get("request") or {}).get("question") or "UCIP investigation",
                "datePublished": utcnow().isoformat(), "license": {"@id": license or "NOASSERTION"},
                "conformsTo": [{"@id": PROCESS_RUN_CRATE}], "hasPart": [{"@id": f["@id"]} for f in files],
                "mentions": [{"@id": inv_action["@id"]}] + [{"@id": a["@id"]} for a in actions],
                "ucip:bundleSchema": BUNDLE_SCHEMA, "ucip:verifyCommand": VERIFY_COMMAND,
                "ucip:profileGaps": PROFILE_GAPS, "ucip:excluded": excluded}
    graph = [{"@id": "ro-crate-metadata.json", "@type": "CreativeWork", "conformsTo": {"@id": RO_CRATE},
              "about": {"@id": "./"}},
             root_ent,
             {"@id": PROCESS_RUN_CRATE, "@type": "CreativeWork", "name": "Process Run Crate", "version": "0.5"},
             {"@id": "#ucip-runtime", "@type": "SoftwareApplication", "name": "UCIP runtime",
              "softwareVersion": ucip.__version__},
             {"@id": "#ucip-discovery", "@type": "SoftwareApplication", "name": "UCIP discovery pipeline",
              "softwareVersion": ucip.__version__, "license": {"@id": CODE_LICENSE}},
             {"@id": CODE_LICENSE, "@type": "CreativeWork", "name": "Apache License 2.0"},
             inv_action, *actions, *software.values(), *data_entities, *files]
    meta = json.dumps({"@context": f"{RO_CRATE}/context", "@graph": graph}, indent=2, default=str).encode()
    (root / "ro-crate-metadata.json").write_bytes(meta)
    lines = []
    for d, _, fs in os.walk(root):
        for f in sorted(fs):
            rel = os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/")
            if rel != "MANIFEST.sha256":
                lines.append(f"{hashlib.sha256((root / rel).read_bytes()).hexdigest()}  {rel}")
    (root / "MANIFEST.sha256").write_text("\n".join(sorted(lines, key=lambda s: s.split('  ', 1)[1])) + "\n")
    return {"schema": BUNDLE_SCHEMA, "path": str(root), "n_files": len(lines) + 1, "n_jobs": len(actions),
            "n_chains": len(chains["chains"]), "excluded": excluded, "verify_command": VERIFY_COMMAND}


def _readme(inv: dict[str, Any], excluded: list[dict[str, Any]]) -> str:
    L = [f"# UCIP research bundle: `{inv['id']}`", "",
         f"Question: {(inv.get('request') or {}).get('question', '')}", "",
         "## Verify (offline, no install needed)", "", "```", VERIFY_COMMAND, "```", "",
         "`--deep` re-derives every held-out score from the evidence bytes if the `ucip` package is importable; "
         "without it that check is reported as `skipped`.", "",
         "## Conformance", "", f"- RO-Crate 1.1 ({RO_CRATE}) metadata.",
         f"- Structured after the Process Run Crate profile 0.5 ({PROCESS_RUN_CRATE}).", "",
         "Not implemented:", ""] + [f"- {g}" for g in PROFILE_GAPS]
    L += ["", "## Excluded content", ""] + ([f"- {e['what']}: {e['why']}" for e in excluded] or ["- none"])
    L += ["", "Research artefact only. Nothing here is validated for operational decisions.", ""]
    return "\n".join(L)


def copy_bundle(src: str | os.PathLike, dst: str | os.PathLike) -> None:
    shutil.copytree(src, dst)
