"""UCIP REST API (FastAPI, versioned under /api/v1).

Long-running computation never runs inside request handlers: execution endpoints enqueue a job on
the JobManager (isolated worker processes in server mode) and return 202 with the job record.
Progress is streamed with Server-Sent Events at ``/api/v1/jobs/{id}/events``.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import ucip
from ucip.api.oidc import OIDCVerifier
from ucip.api.security import (
    KeyStore,
    Principal,
    can_read,
    can_submit,
    can_write,
    make_rate_limiter,
    principal_dependency,
    require,
)
from ucip.core.errors import (
    AlgorithmNotFoundError,
    EngineNotFoundError,
    InputValidationError,
    UCIPError,
)
from ucip.core.schemas import EngineRequest, utcnow
from ucip.runtime import metrics, resources, selector
from ucip.runtime.datasets import MAX_UPLOAD_BYTES, resolve_refs
from ucip.runtime.platform import Platform

API = "/api/v1"
TERMINAL = {"succeeded", "failed", "cancelled", "timed_out"}


class ExecuteBody(BaseModel):
    algorithm_id: str
    inputs: dict[str, Any] = {}
    parameters: dict[str, Any] = {}
    seed: int | None = None
    experiment_id: str | None = None
    timeout_s: float | None = Field(None, gt=0, le=86_400)
    use_cache: bool = True
    priority: int = Field(5, ge=0, le=9)
    memory_mb: int | None = Field(None, ge=64, description="memory budget (MB) for an isolated worker above its baseline; capped by the server")
    project_id: str | None = Field(None, max_length=120, description="project the job belongs to; project-scoped principals must be members with researcher rights")
    approvals: list[Literal["external_connection"]] = Field(
        [], description="approvals the caller grants for this run (audited); needed by live industrial reads")


class TransformBody(BaseModel):
    operations: list[dict[str, Any]]


class ExperimentBody(BaseModel):
    name: str
    description: str = ""
    definition: dict[str, Any] = {}
    tags: list[str] = []


class EvidenceBody(BaseModel):
    kind: str
    description: str
    execution_id: str | None = None
    metric: str | None = None
    value: float | None = None
    quality: str = "moderate"
    source: str = "computation"


class StatusBody(BaseModel):
    status: str
    reason: str


class KnowledgeQuery(BaseModel):
    sparql: str | None = None
    search: str | None = None
    limit: int = Field(100, ge=1, le=5000)


class RecommendBody(BaseModel):
    dataset_id: str | None = None
    profile: dict[str, Any] | None = None
    objective: str | None = None
    budget_s: float | None = None


class KeyBody(BaseModel):
    name: str
    role: str


class ApprovalBody(BaseModel):
    approvals: dict[str, bool]


def create_app(platform: Platform | None = None, *, serve_web: bool = True, recover_on_start: bool | None = None) -> FastAPI:
    """Build the API. ``recover_on_start`` (default: only when the app creates its own platform) marks
    jobs and orchestrations orphaned by a previous server process as interrupted."""
    plat = platform or Platform(isolation=os.environ.get("UCIP_ISOLATION", "process"))
    if recover_on_start or (recover_on_start is None and platform is None):
        plat.recover()
    keys = KeyStore(plat.store, oidc=OIDCVerifier.from_env())
    limiter = make_rate_limiter(plat.store)
    auth = principal_dependency(keys, limiter)
    viewer, researcher, admin = require("viewer", auth), require("researcher", auth), require("admin", auth)

    app = FastAPI(title="Universal Computational Intelligence Platform (UCIP)", version=ucip.__version__,
                  description="Applied Insight — composable scientific computing engines, workflows, discovery and research orchestration.",
                  openapi_url=f"{API}/openapi.json", docs_url=f"{API}/docs", redoc_url=f"{API}/redoc")
    app.state.platform = plat
    origins = [o for o in os.environ.get("UCIP_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

    metrics.register_job_gauges(plat.jobs)
    metrics.configure_tracing()

    # plain ASGI middleware: ``@app.middleware("http")`` re-streams every response body through an extra task
    # and queue, which the load test showed as a large share of the time spent on catalog responses
    app.add_middleware(ObserveMiddleware)
    app.add_middleware(BodyLimitMiddleware)

    @app.exception_handler(RequestValidationError)
    async def request_invalid(_: Request, exc: RequestValidationError):
        # FastAPI's default answer copies the offending input into every error item; a request with a large inline
        # dataset came back once per problem. Keep the usual list shape (type, loc, msg) without it.
        items = [{"type": e.get("type"), "loc": list(e.get("loc", ())), "msg": e.get("msg")} for e in exc.errors()[:50]]
        return JSONResponse({"detail": items}, status_code=422)

    @app.exception_handler(UCIPError)
    async def ucip_error(_: Request, exc: UCIPError):
        code = 404 if isinstance(exc, (EngineNotFoundError, AlgorithmNotFoundError)) else 422 if isinstance(exc, InputValidationError) else 400
        return JSONResponse({"detail": str(exc), "error": type(exc).__name__}, status_code=code)

    def audit(p: Principal, action: str, target: str = "", detail: Any = None) -> None:
        plat.store.audit(p.name, action, target, detail)

    def _writable(doc: dict | None, p: Principal, what: str) -> dict:
        if not can_write(p, owned(doc, p, what)):
            raise HTTPException(403, f"not allowed to change this {what}")
        return doc

    def owned(doc: dict | None, p: Principal, what: str) -> dict:
        if doc is None or not can_read(p, doc):
            raise HTTPException(404, f"{what} not found")
        return doc

    # ------------------------------------------------------------------ system
    @app.get(f"{API}/health")
    def health():
        return {"status": "ok", "version": ucip.__version__, "auth_enabled": keys.auth_enabled,
                "mode": "secured" if keys.auth_enabled else "local-development (no API keys configured)",
                "isolation": plat.isolation, "engines": len(plat.registry.ids())}

    @app.get(f"{API}/metrics", response_class=PlainTextResponse)
    def prometheus_metrics(p: Principal = Depends(viewer)):
        """Prometheus text exposition for this process (scrape every replica)."""
        return PlainTextResponse(metrics.REGISTRY.render(), media_type="text/plain; version=0.0.4")

    @app.get(f"{API}/overview")
    def overview(p: Principal = Depends(viewer)):
        ov = plat.overview()
        ov["resources"] = resources.snapshot()
        return ov

    @app.get(f"{API}/resources")
    def resource_view(p: Principal = Depends(viewer)):
        jobs = plat.store.jobs.list(limit=500)
        durations = [j["runtime_s"] for j in jobs if j.get("runtime_s")]
        by_engine: dict[str, dict[str, int]] = {}
        for j in jobs:
            e = by_engine.setdefault(j["engine_id"], {"total": 0, "failed": 0})
            e["total"] += 1
            e["failed"] += j["status"] in ("failed", "timed_out")
        return {"system": resources.snapshot(plat.store), "jobs": plat.jobs.stats(), "orchestrations": plat.tasks.stats(),
                "recent_durations_s": durations[:200], "by_engine": by_engine,
                "queue": [{"id": j["id"], "engine_id": j["engine_id"], "algorithm_id": j["algorithm_id"], "status": j["status"],
                           "priority": j.get("priority")} for j in jobs if j["status"] in ("queued", "running")]}

    # ----------------------------------------------------------------- engines
    catalog_cache: dict[tuple, bytes] = {}

    @app.get(f"{API}/engines")
    def list_engines(subsystem: str | None = None, domain: str | None = None, status: str | None = None,
                     p: Principal = Depends(viewer)):
        # the catalog is about 350 KB of JSON and changes only when an engine is enabled or disabled, so the
        # serialized bytes are cached per filter and enabled-state (docs/LOAD_TEST_REPORT.md has before and after)
        key = (subsystem, domain, status, tuple((e.id, e.enabled) for e in plat.registry.engines()))
        body = catalog_cache.get(key)
        if body is None:
            out = []
            for md in plat.registry.describe_all():
                if subsystem and md.subsystem != subsystem or domain and domain not in md.domains or status and md.status.value != status:
                    continue
                d = md.model_dump(mode="json")
                d["n_algorithms"] = len(md.algorithms)
                d["n_available"] = sum(a.available for a in md.algorithms)
                out.append(d)
            body = json.dumps(out, separators=(",", ":")).encode()
            if len(catalog_cache) > 256:
                catalog_cache.clear()
            catalog_cache[key] = body
        return Response(content=body, media_type="application/json")

    @app.get(f"{API}/engines/{{engine_id}}")
    def get_engine(engine_id: str, p: Principal = Depends(viewer)):
        eng = plat.registry.get(engine_id)
        d = eng.describe().model_dump(mode="json")
        d["health"] = eng.health_check()
        d["documentation"] = _engine_doc(engine_id)
        return d

    @app.get(f"{API}/engines/{{engine_id}}/algorithms")
    def get_algorithms(engine_id: str, p: Principal = Depends(viewer)):
        eng = plat.registry.get(engine_id)
        return [dict(a.model_dump(mode="json"), input_schema=eng.get_input_schema(a.id)) for a in eng.list_algorithms()]

    @app.get(f"{API}/engines/{{engine_id}}/algorithms/{{algorithm_id}}")
    def get_algorithm(engine_id: str, algorithm_id: str, p: Principal = Depends(viewer)):
        eng = plat.registry.get(engine_id)
        md = eng.algorithm_metadata(eng._algo(algorithm_id))
        return {**md.model_dump(mode="json"), "input_schema": eng.get_input_schema(algorithm_id),
                "parameter_schema": eng.get_parameter_schema(algorithm_id), "output_schema": eng.get_output_schema(algorithm_id),
                "resources": eng.estimate_resources(algorithm_id).model_dump()}

    @app.post(f"{API}/engines/{{engine_id}}/validate")
    def validate_input(engine_id: str, body: ExecuteBody, p: Principal = Depends(viewer)):
        eng = plat.registry.get(engine_id)
        try:
            # resolve dataset references the same way execute does (node refs only exist inside workflows)
            merged = resolve_refs({**body.inputs, **body.parameters}, datasets=plat.datasets)
            eng.validate_input(body.algorithm_id, merged)
            return {"valid": True, "resources": eng.estimate_resources(body.algorithm_id, merged).model_dump()}
        except (InputValidationError, KeyError, ValueError) as exc:
            return {"valid": False, "error": str(exc)}

    @app.post(f"{API}/engines/{{engine_id}}/execute", status_code=202)
    def execute(engine_id: str, body: ExecuteBody, wait: float = Query(0, ge=0, le=60), p: Principal = Depends(researcher)):
        req = EngineRequest(engine_id=engine_id, algorithm_id=body.algorithm_id, inputs=body.inputs, parameters=body.parameters,
                            seed=body.seed, experiment_id=body.experiment_id, timeout_s=body.timeout_s, use_cache=body.use_cache,
                            approvals=body.approvals)
        if not can_submit(p, body.project_id):
            raise HTTPException(403, "not a member of this project with researcher rights")
        if body.approvals:
            audit(p, "approval_granted", f"{engine_id}.{body.algorithm_id}", {"approvals": body.approvals})
        try:
            job = plat.jobs.submit(req, owner=p.name, priority=body.priority, memory_mb=body.memory_mb,
                                   project_id=body.project_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(429, str(exc)) from None
        audit(p, "execute", f"{engine_id}.{body.algorithm_id}", {"job_id": job["id"]})
        if wait:
            job = plat.jobs.wait(job["id"], timeout=wait)
        return job

    @app.post(f"{API}/jobs/{{job_id}}/reproduce", status_code=202)
    def reproduce_job(job_id: str, wait: float = Query(0, ge=0, le=60), p: Principal = Depends(researcher)):
        """Re-run a job without cache; the new job records ``reproduction_of`` and a ``reproduction`` verdict."""
        owned(plat.store.jobs.get(job_id), p, "job")
        try:
            job = plat.jobs.reproduce(job_id, owner=p.name)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        audit(p, "job_reproduce", job_id, {"job_id": job["id"]})
        return plat.jobs.wait(job["id"], timeout=wait) if wait else job

    @app.get(f"{API}/engines/{{engine_id}}/health")
    def engine_health(engine_id: str, p: Principal = Depends(viewer)):
        return plat.registry.get(engine_id).health_check()

    @app.post(f"{API}/engines/{{engine_id}}/enabled")
    def set_engine_enabled(engine_id: str, enabled: bool = Body(..., embed=True), p: Principal = Depends(admin)):
        plat.set_engine_enabled(engine_id, enabled)  # persisted: survives restarts
        audit(p, "engine_enabled", engine_id, enabled)
        return {"engine_id": engine_id, "enabled": enabled}

    @app.get(f"{API}/algorithms/search")
    def search_algorithms(q: str | None = None, capability: str | None = None, domain: str | None = None,
                          available_only: bool = False, p: Principal = Depends(viewer)):
        return plat.registry.search(q, capability=capability, domain=domain, available_only=available_only)

    @app.post(f"{API}/recommend")
    def recommend(body: RecommendBody, p: Principal = Depends(viewer)):
        profile = body.profile
        if body.dataset_id:
            profile = owned(plat.store.datasets.get(body.dataset_id), p, "dataset")["profile"]
        if body.objective and body.objective not in selector.OBJECTIVES:
            raise HTTPException(422, f"unknown objective {body.objective!r}; choose from {selector.OBJECTIVES}")
        return selector.recommend(profile, body.objective, body.budget_s, plat.registry)

    # ---------------------------------------------------------------- datasets
    @app.post(f"{API}/datasets", status_code=201)
    async def upload_dataset(file: UploadFile = File(...), name: str | None = Form(None), description: str = Form(""),
                             format: str | None = Form(None), license: str = Form("unspecified"), domain: str | None = Form(None),
                             source: str = Form("upload"), units: str | None = Form(None), p: Principal = Depends(researcher)):
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "file too large")
        try:
            unit_map = json.loads(units) if units else None
        except json.JSONDecodeError:
            raise HTTPException(422, "units must be a JSON object") from None
        doc = plat.datasets.register_bytes(data, file.filename or "upload", fmt=format, name=name, description=description,
                                           license=license, domain=domain, source=source, units=unit_map, owner=p.name)
        audit(p, "dataset_upload", doc["id"], {"name": doc["name"], "sha256": doc["content_hash"]})
        return doc

    @app.get(f"{API}/datasets")
    def list_datasets(search: str | None = None, limit: int = 100, p: Principal = Depends(viewer)):
        return [d for d in plat.store.datasets.list(search=search, limit=limit) if can_read(p, d)]

    @app.get(f"{API}/datasets/{{dataset_id}}")
    def get_dataset(dataset_id: str, p: Principal = Depends(viewer)):
        return owned(plat.store.datasets.get(dataset_id), p, "dataset")

    @app.get(f"{API}/datasets/{{dataset_id}}/preview")
    def preview_dataset(dataset_id: str, n: int = Query(50, ge=1, le=1000), p: Principal = Depends(viewer)):
        owned(plat.store.datasets.get(dataset_id), p, "dataset")
        return plat.datasets.preview(dataset_id, n)

    @app.get(f"{API}/datasets/{{dataset_id}}/versions")
    def dataset_versions(dataset_id: str, p: Principal = Depends(viewer)):
        chain, cur = [], owned(plat.store.datasets.get(dataset_id), p, "dataset")
        while cur:
            chain.append({"id": cur["id"], "version": cur["version"], "transformations": cur.get("transformations"),
                          "created_at": cur["created_at"]})
            cur = plat.store.datasets.get(cur["parent_id"]) if cur.get("parent_id") else None
        children = [{"id": d["id"], "version": d["version"]} for d in plat.store.datasets.list(where={"parent_id": dataset_id})]
        return {"lineage": chain, "children": children}

    @app.post(f"{API}/datasets/{{dataset_id}}/transform", status_code=201)
    def transform_dataset(dataset_id: str, body: TransformBody, p: Principal = Depends(researcher)):
        owned(plat.store.datasets.get(dataset_id), p, "dataset")
        doc = plat.datasets.transform(dataset_id, body.operations, owner=p.name)
        audit(p, "dataset_transform", doc["id"], body.operations)
        return doc

    @app.delete(f"{API}/datasets/{{dataset_id}}")
    def delete_dataset(dataset_id: str, p: Principal = Depends(researcher)):
        doc = owned(plat.store.datasets.get(dataset_id), p, "dataset")
        if not can_write(p, doc):
            raise HTTPException(403, "only the owner, or a project admin, can delete")
        plat.store.datasets.delete(dataset_id)
        audit(p, "dataset_delete", dataset_id)
        return {"deleted": dataset_id}

    # -------------------------------------------------------------------- jobs
    @app.get(f"{API}/jobs")
    def list_jobs(status: str | None = None, engine_id: str | None = None, limit: int = 100, p: Principal = Depends(viewer)):
        where = {"engine_id": engine_id} if engine_id else None
        jobs = [j for j in plat.store.jobs.list(status=status, where=where, limit=limit) if can_read(p, j)]
        for j in jobs:  # list view: keep it light
            if j.get("result"):
                j["result"] = {k: j["result"].get(k) for k in ("status", "duration_s", "validation", "warnings", "errors")}
        return jobs

    @app.get(f"{API}/jobs/{{job_id}}")
    def get_job(job_id: str, p: Principal = Depends(viewer)):
        return owned(plat.store.jobs.get(job_id), p, "job")

    @app.post(f"{API}/jobs/{{job_id}}/cancel")
    def cancel_job(job_id: str, p: Principal = Depends(researcher)):
        if not can_write(p, owned(plat.store.jobs.get(job_id), p, "job")):
            raise HTTPException(403, "only the owner, or a project admin, can cancel this job")
        audit(p, "job_cancel", job_id)
        return plat.jobs.cancel(job_id)

    @app.get(f"{API}/jobs/{{job_id}}/provenance")
    def job_provenance(job_id: str, p: Principal = Depends(viewer)):
        job = owned(plat.store.jobs.get(job_id), p, "job")
        prov = (job.get("result") or {}).get("provenance")
        if not prov:
            raise HTTPException(404, "no provenance (job not finished)")
        from ucip.core.schemas import ProvenanceRecord

        return ProvenanceRecord.model_validate(prov).to_prov_json()

    @app.get(f"{API}/jobs/{{job_id}}/events")
    async def job_events(job_id: str, request: Request, p: Principal = Depends(viewer)):
        owned(plat.store.jobs.get(job_id), p, "job")

        async def gen():
            last = None
            for _ in range(36_000):
                if await request.is_disconnected():
                    break
                job = plat.store.jobs.get(job_id) or {}
                snap = (job.get("status"), job.get("progress"), job.get("message"))
                if snap != last:
                    last = snap
                    yield f"data: {json.dumps({'status': snap[0], 'progress': snap[1], 'message': snap[2]})}\n\n"
                if job.get("status") in TERMINAL:
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # --------------------------------------------------------------- workflows
    @app.post(f"{API}/workflows", status_code=201)
    def save_workflow(definition: dict[str, Any] = Body(...), p: Principal = Depends(researcher)):
        from ucip.workflows.dag import WorkflowDefinition, validate_workflow

        wf = WorkflowDefinition.model_validate(definition)
        check = validate_workflow(wf, plat.registry)
        doc = plat.workflows.save(wf, owner=p.name)
        audit(p, "workflow_save", wf.id)
        return {**doc, "validation": check}

    @app.post(f"{API}/workflows/validate")
    def validate_wf(definition: dict[str, Any] = Body(...), p: Principal = Depends(viewer)):
        from ucip.workflows.dag import WorkflowDefinition, validate_workflow

        try:
            return validate_workflow(WorkflowDefinition.model_validate(definition), plat.registry)
        except Exception as exc:
            return {"valid": False, "errors": [str(exc)], "warnings": [], "order": []}

    @app.get(f"{API}/workflows")
    def list_workflows(p: Principal = Depends(viewer)):
        return [{k: d.get(k) for k in ("id", "name", "version", "owner", "created_at", "updated_at")} | {
            "n_nodes": len(d["definition"]["nodes"]), "description": d["definition"].get("description")}
            for d in plat.store.workflows.list(limit=500) if can_read(p, d)]

    @app.get(f"{API}/workflows/{{workflow_id}}")
    def get_workflow(workflow_id: str, p: Principal = Depends(viewer)):
        doc = owned(plat.store.workflows.get(workflow_id), p, "workflow")
        doc["runs"] = [{k: r.get(k) for k in ("id", "status", "workflow_version", "started_at", "ended_at", "reproduced")}
                       for r in plat.store.workflow_runs.list(where={"workflow_id": workflow_id}, limit=50)]
        return doc

    def _bg(kind: str, coll: str, target_id: str, fn, *args, owner: str | None = None, **kw) -> None:
        """Run an orchestration on the bounded task runner. Failures are written to the target record."""
        def failed(exc: BaseException) -> None:
            getattr(plat.store, coll).update(target_id, status="failed", error=f"{type(exc).__name__}: {exc}",
                                             ended_at=utcnow().isoformat())
        try:
            plat.tasks.submit(kind, target_id, fn, *args, owner=owner, on_error=failed, **kw)
        except RuntimeError as exc:
            getattr(plat.store, coll).update(target_id, status="failed", error=str(exc))
            raise HTTPException(429, str(exc)) from None

    @app.post(f"{API}/workflows/{{workflow_id}}/execute", status_code=202)
    def execute_workflow(workflow_id: str, version: int | None = None, use_cache: bool = True, p: Principal = Depends(researcher)):
        from ucip.core.schemas import new_id
        from ucip.workflows.dag import validate_workflow

        owned(plat.store.workflows.get(workflow_id), p, "workflow")
        wf = plat.workflows.load(workflow_id, version)
        check = validate_workflow(wf, plat.registry)
        if not check["valid"]:
            raise HTTPException(422, {"errors": check["errors"]})
        run_id = new_id("wfr")
        plat.store.workflow_runs.put({"id": run_id, "workflow_id": wf.id, "workflow_version": wf.version, "status": "running",
                                      "nodes": {n.id: {"status": "pending"} for n in wf.nodes}, "owner": p.name, "approvals": {}})
        _bg("workflow", "workflow_runs", run_id, plat.workflows.start, wf, owner=p.name, use_cache=use_cache, run_id=run_id)
        audit(p, "workflow_execute", workflow_id, {"run_id": run_id})
        return {"run_id": run_id, "status": "running"}

    @app.get(f"{API}/workflow-runs/{{run_id}}")
    def get_run(run_id: str, p: Principal = Depends(viewer)):
        return owned(plat.store.workflow_runs.get(run_id), p, "run")

    @app.post(f"{API}/workflow-runs/{{run_id}}/resume", status_code=202)
    def resume_run(run_id: str, body: ApprovalBody, p: Principal = Depends(researcher)):
        owned(plat.store.workflow_runs.get(run_id), p, "run")
        audit(p, "workflow_approval", run_id, body.approvals)
        _bg("workflow_resume", "workflow_runs", run_id, plat.workflows.resume, run_id, approvals=body.approvals, owner=p.name)
        return {"run_id": run_id, "status": "resuming"}

    @app.post(f"{API}/workflow-runs/{{run_id}}/replay", status_code=202)
    def replay_run(run_id: str, p: Principal = Depends(researcher)):
        """Start a cache-free replay in the background; poll the returned run for ``reproduced``."""
        owned(plat.store.workflow_runs.get(run_id), p, "run")
        try:
            new = plat.workflows.prepare_replay(run_id, owner=p.name)
        except InputValidationError as exc:
            raise HTTPException(409, str(exc)) from None
        _bg("workflow_replay", "workflow_runs", new["id"], plat.workflows.replay, run_id, owner=p.name, new_run_id=new["id"])
        audit(p, "workflow_replay", run_id, {"run_id": new["id"]})
        return {"run_id": new["id"], "replay_of": run_id, "status": "queued"}

    # ------------------------------------------------------------- experiments
    @app.post(f"{API}/experiments", status_code=201)
    def create_experiment(body: ExperimentBody, p: Principal = Depends(researcher)):
        return plat.experiments.create(body.name, body.description, body.definition, owner=p.name, tags=body.tags)

    @app.get(f"{API}/experiments")
    def list_experiments(search: str | None = None, p: Principal = Depends(viewer)):
        out = []
        for d in plat.store.experiments.list(search=search, limit=500):
            if can_read(p, d):
                d["n_runs"] = plat.store.jobs.count() and len(plat.store.jobs.list(where={"experiment_id": d["id"]}, limit=1000))
                out.append(d)
        return out

    @app.get(f"{API}/experiments/{{experiment_id}}")
    def get_experiment(experiment_id: str, p: Principal = Depends(viewer)):
        owned(plat.store.experiments.get(experiment_id), p, "experiment")
        return plat.experiments.get(experiment_id)

    # ------------------------------------------------------------------ models
    @app.post(f"{API}/models", status_code=201)
    def register_model(model: dict[str, Any] = Body(...), p: Principal = Depends(researcher)):
        doc = plat.models.register(model, owner=p.name)
        audit(p, "model_register", doc["id"])
        return doc

    @app.get(f"{API}/models")
    def list_models(kind: str | None = None, search: str | None = None, p: Principal = Depends(viewer)):
        return [d for d in plat.store.models.list(kind=kind, search=search, limit=500) if can_read(p, d)]

    @app.get(f"{API}/models/{{model_id}}")
    def get_model(model_id: str, p: Principal = Depends(viewer)):
        doc = owned(plat.store.models.get(model_id), p, "model")
        doc["versions"] = [{"id": d["id"], "version": d["version"], "created_at": d["created_at"], "metrics": d.get("metrics")}
                           for d in plat.store.models.list(where={"name": doc["name"]}, limit=100)]
        return doc

    @app.post(f"{API}/models/compare")
    def compare_models(ids: list[str] = Body(..., embed=True), p: Principal = Depends(viewer)):
        return plat.models.compare(ids)

    # -------------------------------------------------------------- hypotheses
    @app.get(f"{API}/hypotheses")
    def list_hypotheses(status: str | None = None, search: str | None = None, p: Principal = Depends(viewer)):
        return [d for d in plat.store.hypotheses.list(status=status, search=search, limit=500) if can_read(p, d)]

    @app.post(f"{API}/hypotheses", status_code=201)
    def create_hypothesis(h: dict[str, Any] = Body(...), p: Principal = Depends(researcher)):
        h.setdefault("origin", "human")
        return plat.hypotheses.create(h, owner=p.name)

    @app.get(f"{API}/hypotheses/{{hid}}")
    def get_hypothesis(hid: str, p: Principal = Depends(viewer)):
        return owned(plat.store.hypotheses.get(hid), p, "hypothesis")

    @app.post(f"{API}/hypotheses/{{hid}}/evidence")
    def add_evidence(hid: str, body: EvidenceBody, p: Principal = Depends(researcher)):
        owned(plat.store.hypotheses.get(hid), p, "hypothesis")
        return plat.hypotheses.add_evidence(hid, body.model_dump(), actor=p.name)

    @app.post(f"{API}/hypotheses/{{hid}}/status")
    def set_status(hid: str, body: StatusBody, p: Principal = Depends(researcher)):
        owned(plat.store.hypotheses.get(hid), p, "hypothesis")
        return plat.hypotheses.set_status(hid, body.status, body.reason, actor=p.name)

    # --------------------------------------------------------------- discovery
    @app.post(f"{API}/discovery/investigate", status_code=202)
    def investigate(body: dict[str, Any] = Body(...), p: Principal = Depends(researcher)):
        from ucip.discovery.pipeline import InvestigationRequest

        req = InvestigationRequest.model_validate(body)
        if req.dataset_id:
            owned(plat.store.datasets.get(req.dataset_id), p, "dataset")
        rec = plat.discovery.create(req, owner=p.name)
        _bg("investigation", "research_projects", rec["id"], plat.discovery.run, rec["id"], owner=p.name)
        audit(p, "investigate", rec["id"], {"question": req.question})
        return rec

    @app.get(f"{API}/discovery/runs")
    def list_investigations(p: Principal = Depends(viewer)):
        return [{**{k: d.get(k) for k in ("id", "question", "status", "created_at", "stage", "corrected_record_id",
                                         "corrected_from")},
                 "scoring_policy": d.get("scoring_policy") or "ucip.scoring/1", "legacy_metrics": d.get("legacy_metrics")}
                for d in plat.store.research_projects.list(kind="investigation", limit=200) if can_read(p, d)]

    @app.post(f"{API}/discovery/rescore")
    def rescore_investigations(apply: bool = False, p: Principal = Depends(admin)):
        """Replay legacy investigations under the current scoring policy; dry run unless apply=true."""
        from ucip.discovery.rescore import rescore

        report = rescore(plat, apply=apply)
        audit(p, "rescore_investigations", "", {"apply": apply, "counts": report["counts"]})
        return report

    @app.post(f"{API}/discovery/runs/{{run_id}}/replicate")
    def replicate_investigation(run_id: str, body: dict[str, Any], p: Principal = Depends(researcher)):
        """Evaluate the frozen promoted models of an investigation on a fresh dataset (no refitting)."""
        from ucip.discovery.replication import replicate

        owned(plat.store.research_projects.get(run_id), p, "investigation")
        ds_id = str(body.get("dataset_id") or "")
        owned(plat.store.datasets.get(ds_id), p, "dataset")
        rec = replicate(plat, run_id, ds_id, independence_note=str(body.get("independence_note") or ""), owner=p.name)
        audit(p, "replicate_investigation", run_id, {"dataset_id": ds_id, "replication_id": rec["id"]})
        return rec

    @app.get(f"{API}/discovery/runs/{{run_id}}/evidence-chains")
    def investigation_evidence_chains(run_id: str, p: Principal = Depends(viewer)):
        """Claim -> evidence -> validation -> prediction -> fit -> preprocessing -> plan -> dataset, access-checked."""
        from ucip.evidence.chain import build_chains

        inv = owned(plat.store.research_projects.get(run_id), p, "investigation")
        return build_chains(plat, inv, can_read=lambda rec: can_read(p, rec))

    @app.post(f"{API}/discovery/runs/{{run_id}}/replay")
    def replay_investigation_chains(run_id: str, budget: int = Query(4, ge=0, le=20), p: Principal = Depends(researcher)):
        """Re-run, without cache, the jobs behind the highest-priority claims and compare them (shared comparator)."""
        from ucip.evidence.replay import replay_investigation

        inv = owned(plat.store.research_projects.get(run_id), p, "investigation")
        rep = replay_investigation(plat, inv, budget=budget, owner=p.name, can_read=lambda rec: can_read(p, rec))
        audit(p, "replay_investigation", run_id, {"budget": budget, "summary": rep["summary"]})
        return rep

    @app.get(f"{API}/discovery/runs/{{run_id}}/bundle")
    def investigation_bundle(run_id: str, include_data: bool = False, p: Principal = Depends(researcher)):
        """A zipped RO-Crate (Process Run Crate 0.5 layout) research bundle with an offline verifier."""
        import io
        import tempfile
        import zipfile

        from ucip.evidence.bundle import export_bundle

        owned(plat.store.research_projects.get(run_id), p, "investigation")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bundle"
            export_bundle(plat, run_id, out, can_read=lambda rec: can_read(p, rec), include_data=include_data)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(out.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(out).as_posix())
        audit(p, "export_bundle", run_id, {"include_data": include_data})
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}-bundle.zip"'})

    @app.get(f"{API}/discovery/runs/{{run_id}}/summary")
    def get_evidence_summary(run_id: str, p: Principal = Depends(viewer)):
        """Normalized evidence summary (``ucip.result-summary/1``) behind the workbench evidence panel."""
        from ucip.evidence.summary import summarize

        doc = owned(plat.store.research_projects.get(run_id), p, "investigation")
        reps = [r for r in plat.store.research_projects.list(kind="replication", limit=500)
                if r.get("investigation_id") == run_id and can_read(p, r)]
        return summarize(doc, replications=reps, optional_services=plat.optional_services())

    @app.get(f"{API}/discovery/runs/{{run_id}}")
    def get_investigation(run_id: str, p: Principal = Depends(viewer)):
        return owned(plat.store.research_projects.get(run_id), p, "investigation")

    @app.get(f"{API}/reports/{{project_id}}")
    def get_report(project_id: str, format: str = "markdown", p: Principal = Depends(viewer)):
        doc = owned(plat.store.research_projects.get(project_id), p, "report")
        md = doc.get("report_markdown")
        if not md:
            raise HTTPException(404, "report not generated yet")
        if format == "json":
            return {"id": project_id, "markdown": md}
        return Response(md, media_type="text/markdown")

    # ---------------------------------------------------------------- research
    @app.post(f"{API}/research", status_code=202)
    def create_research(body: dict[str, Any] = Body(...), p: Principal = Depends(researcher)):
        from ucip.discovery.research import ResearchRequest

        req = ResearchRequest.model_validate(body)
        rec = plat.research.create(req, owner=p.name)
        _bg("research", "research_projects", rec["id"], plat.research.run, rec["id"], owner=p.name)
        audit(p, "research_create", rec["id"], {"question": req.question})
        return rec

    @app.get(f"{API}/research")
    def list_research(p: Principal = Depends(viewer)):
        return [{k: d.get(k) for k in ("id", "question", "status", "created_at", "budget")}
                for d in plat.store.research_projects.list(kind="research", limit=200) if can_read(p, d)]

    @app.get(f"{API}/research/{{project_id}}")
    def get_research(project_id: str, p: Principal = Depends(viewer)):
        return owned(plat.store.research_projects.get(project_id), p, "research project")

    @app.post(f"{API}/research/{{project_id}}/approve", status_code=202)
    def approve_research(project_id: str, body: ApprovalBody, p: Principal = Depends(researcher)):
        _writable(plat.store.research_projects.get(project_id), p, "research project")
        plat.research.approve(project_id, body.approvals, actor=p.name)
        audit(p, "research_approval", project_id, body.approvals)
        _bg("research", "research_projects", project_id, plat.research.run, project_id, owner=p.name)
        return {"id": project_id, "status": "resuming"}

    @app.post(f"{API}/research/{{project_id}}/cancel")
    def cancel_research(project_id: str, p: Principal = Depends(researcher)):
        _writable(plat.store.research_projects.get(project_id), p, "research project")
        return plat.research.cancel(project_id)

    # --------------------------------------------------------------- knowledge
    def kg_view(p: Principal) -> dict[str, Any]:
        """Knowledge-graph view for this caller: only records they may read (admins see everything)."""
        return {"reader": lambda doc: can_read(p, doc), "key": f"{p.role}:{p.name}"}

    @app.post(f"{API}/knowledge/query")
    def knowledge_query(body: KnowledgeQuery, p: Principal = Depends(viewer)):
        kg = plat.knowledge
        if body.sparql:
            return kg.sparql(body.sparql, limit=body.limit, **kg_view(p))
        if body.search:
            return kg.search(body.search, limit=body.limit, **kg_view(p))
        raise HTTPException(422, "provide sparql or search")

    @app.get(f"{API}/knowledge/graph")
    def knowledge_graph(focus: str | None = None, depth: int = Query(1, ge=0, le=3), types: str | None = None,
                        limit: int = Query(800, ge=1, le=5000), p: Principal = Depends(viewer)):
        return plat.knowledge.subgraph(focus=focus, depth=depth, types=types.split(",") if types else None, limit=limit,
                                      **kg_view(p))

    @app.get(f"{API}/knowledge/ontology")
    def knowledge_ontology(p: Principal = Depends(viewer)):
        return plat.knowledge.ontology()

    @app.post(f"{API}/knowledge/validate")
    def knowledge_validate(p: Principal = Depends(viewer)):
        return plat.knowledge.validate(**kg_view(p))

    # --------------------------------------------------------------- artifacts
    @app.get(f"{API}/artifacts")
    def list_artifacts(p: Principal = Depends(viewer)):
        return [a for a in plat.store.list_artifacts(200) if a and a.get("owner") in (None, p.name) or p.role == "admin"]

    @app.get(f"{API}/artifacts/{{artifact_id}}")
    def get_artifact(artifact_id: str, p: Principal = Depends(viewer)):
        meta = plat.store.artifact_meta(artifact_id)
        if meta is None or not can_read(p, {"owner": meta.get("owner")}):
            raise HTTPException(404, "artifact not found")
        data = plat.store.get_artifact_bytes(artifact_id)
        return Response(data, media_type="application/octet-stream",
                        headers={"Content-Disposition": f'attachment; filename="{meta["name"]}"', "X-SHA256": meta["sha256"]})

    # ----------------------------------------------------------------- domains
    @app.get(f"{API}/domains")
    def list_domains(p: Principal = Depends(viewer)):
        return plat.domains.list()

    @app.get(f"{API}/domains/{{domain_id}}")
    def get_domain(domain_id: str, p: Principal = Depends(viewer)):
        try:
            return plat.domains.get(domain_id).model_dump(mode="json")
        except KeyError:
            raise HTTPException(404, "domain not found") from None

    @app.post(f"{API}/domains/{{domain_id}}/datasets/{{name}}/register", status_code=201)
    def register_domain_dataset(domain_id: str, name: str, p: Principal = Depends(researcher)):
        try:
            dom = plat.domains.get(domain_id)
        except KeyError:
            raise HTTPException(404, "domain not found") from None
        meta = next((d for d in dom.datasets if d.get("file") == name), None)
        if meta is None:
            raise HTTPException(404, "dataset not declared by domain")
        path = plat.domains.dataset_path(domain_id, name)
        return plat.datasets.register_bytes(path.read_bytes(), name, name=meta.get("name", name), description=meta.get("description", ""),
                                            license=meta.get("license", "unspecified"), domain=domain_id,
                                            source=meta.get("source", f"domain:{domain_id}"), units=meta.get("units"),
                                            owner=p.name, access="public")

    # ------------------------------------------------------------------- admin
    @app.get(f"{API}/admin/audit")
    def audit_log(limit: int = Query(200, le=1000), p: Principal = Depends(admin)):
        return plat.store.audit_log.list(limit=limit)

    @app.get(f"{API}/admin/keys")
    def list_keys(p: Principal = Depends(admin)):
        return {"auth_enabled": keys.auth_enabled, "keys": keys.list(), "env_keys": len(keys.env_keys)}

    @app.post(f"{API}/admin/keys", status_code=201)
    def create_key(body: KeyBody, p: Principal = Depends(admin)):
        key, meta = keys.create(body.name, body.role)
        audit(p, "api_key_create", meta["id"], {"name": body.name, "role": body.role})
        return {"api_key": key, **meta, "note": "Store this key now; it is not retrievable later."}

    @app.delete(f"{API}/admin/keys/{{key_id}}")
    def revoke_key(key_id: str, p: Principal = Depends(admin)):
        keys.revoke(key_id)
        audit(p, "api_key_revoke", key_id)
        return {"revoked": key_id}

    @app.get(f"{API}/admin/settings")
    def get_settings(p: Principal = Depends(admin)):
        return {"isolation": plat.isolation, "max_workers": plat.jobs.max_workers, "default_timeout_s": plat.jobs.default_timeout_s,
                "default_memory_mb": plat.jobs.default_memory_mb, "max_memory_mb": plat.jobs.max_memory_mb,
                "worker_threads": plat.jobs.worker_threads, "settings_persisted": True,
                "max_upload_bytes": MAX_UPLOAD_BYTES,
                "rate_limit": {"per_s": limiter.rate, "burst": limiter.burst}, "ucip_home": str(plat.store.home),
                "engines": [{"id": e.id, "enabled": e.enabled} for e in plat.registry.engines()],
                "domain_load_errors": plat.domains.errors, "engine_load_errors": plat.registry.load_errors,
                "external_integrations": {"llm_provider": os.environ.get("UCIP_LLM_PROVIDER", "none (deterministic mode)"),
                                          "neo4j": bool(os.environ.get("UCIP_NEO4J_URI")),
                                          "postgres": plat.store.db.dialect == "postgresql", "redis": False},
                "storage": plat.store.describe()}

    @app.post(f"{API}/admin/settings")
    def update_settings(body: dict[str, Any] = Body(...), p: Principal = Depends(admin)):
        try:
            plat.update_settings(**body)  # validated and persisted in the store
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        audit(p, "settings_update", "", body)
        return get_settings(p)

    # ------------------------------------------------------------- web client
    web_dist = Path(os.environ.get("UCIP_WEB_DIST", _repo_root() / "apps" / "web" / "dist"))
    if serve_web and (web_dist / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=web_dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            # top-level static files (favicon, robots.txt); resolved strictly inside dist
            candidate = (web_dist / path).resolve()
            if path and candidate.is_file() and candidate.is_relative_to(web_dist.resolve()):
                return FileResponse(candidate)
            return Response((web_dist / "index.html").read_text(), media_type="text/html")

    return app


class ObserveMiddleware:
    """Request metrics and a trace span per HTTP request, labelled with the route template, not the raw path."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope["method"]
        t0 = time.perf_counter()
        status = 500

        async def send_status(message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        with metrics.span(f"HTTP {method}", {"http.request.method": method}) as sp:
            try:
                await self.app(scope, receive, send_status)
            finally:
                # the router stores the matched route in this same scope dict
                route = getattr(scope.get("route"), "path", None) or "unmatched"
                metrics.HTTP_REQUESTS.inc(method=method, route=route, status=str(status))
                metrics.HTTP_DURATION.observe(time.perf_counter() - t0, method=method, route=route)
                if sp is not None:
                    sp.update_name(f"HTTP {method} {route}")
                    sp.set_attribute("http.route", route)
                    sp.set_attribute("http.response.status_code", status)


class BodyLimitMiddleware:
    """Refuse oversized request bodies by Content-Length, and add security headers to every response."""

    SECURITY_HEADERS = [(b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer")]

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        cl = headers.get(b"content-length", b"").decode("latin-1")
        limit = MAX_UPLOAD_BYTES if scope["path"].endswith("/datasets") else 20 * 1024 * 1024
        if cl.isdigit() and int(cl) > limit:
            resp = JSONResponse({"detail": "request body too large"}, status_code=413,
                                headers={k.decode(): v.decode() for k, v in self.SECURITY_HEADERS})
            await resp(scope, receive, send)
            return

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                names = {k.lower() for k, _ in message.get("headers", [])}
                extra = [(k, v) for k, v in self.SECURITY_HEADERS if k not in names]
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        await self.app(scope, receive, send_with_headers)


_DOC_CACHE: dict[str, tuple[float, str]] = {}


def _engine_doc(engine_id: str) -> str | None:
    """The engine's Markdown page, re-read only when the file changes."""
    path = _repo_root() / "docs" / "engines" / f"{engine_id}.md"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    hit = _DOC_CACHE.get(engine_id)
    if hit is None or hit[0] != mtime:
        hit = (mtime, path.read_text())
        _DOC_CACHE[engine_id] = hit
    return hit[1]


@functools.lru_cache(maxsize=1)
def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "docs").exists():
            return parent
    return here.parents[4]
