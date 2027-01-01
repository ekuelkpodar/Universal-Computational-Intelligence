"""Directed-acyclic computational workflows over registered engines.

Nodes reference engine algorithms; inputs may contain ``{"$ref": "node:<id>.outputs.<path>"}`` or
``{"$ref": "dataset:<id>#col"}``. Supported constructs: parallel levels, conditions, parameter
sweeps, retries, timeouts, human approval gates, sub-workflows, caching (via the JobManager),
checkpoint/resume, replay and versioning. Loops are not allowed in the graph; bounded iteration
is provided by sweeps and by the Autonomous Research Engine (explicit orchestration, ADR-006).
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import networkx as nx
from pydantic import BaseModel, Field

from ucip.core.errors import InputValidationError
from ucip.core.expressions import safe_compare
from ucip.core.registry import EngineRegistry, get_registry
from ucip.core.schemas import EngineRequest, new_id, utcnow
from ucip.core.serialization import stable_hash
from ucip.runtime.datasets import get_path, resolve_refs
from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store
from ucip.runtime.tasks import supervisor_tag

MAX_NODES = 200
MAX_SWEEP = 500


class Condition(BaseModel):
    expression: str = Field(..., description="safe comparison, e.g. 'r2 > 0.9'")
    bindings: dict[str, str] = Field(default_factory=dict, description="variable -> 'node:<id>.<path>'")


class RetryPolicy(BaseModel):
    max_attempts: int = Field(1, ge=1, le=5)
    retry_on: list[str] = Field(default_factory=lambda: ["timed_out", "worker_crash"])


class WorkflowNode(BaseModel):
    id: str = Field(..., pattern=r"^[A-Za-z][A-Za-z0-9_\-]{0,63}$")
    type: Literal["engine", "approval", "subworkflow"] = "engine"
    engine_id: str | None = None
    algorithm_id: str | None = None
    inputs: dict[str, Any] = {}
    parameters: dict[str, Any] = {}
    depends_on: list[str] = []
    condition: Condition | None = None
    sweep: dict[str, list[Any]] | None = Field(None, description="parameter -> values; runs the cartesian product")
    retry: RetryPolicy = Field(default_factory=RetryPolicy)
    timeout_s: float | None = None
    seed: int | None = None
    validation_required: bool = False
    workflow_id: str | None = Field(None, description="for type=subworkflow")
    label: str | None = None
    position: dict[str, float] | None = Field(None, description="canvas position for the visual builder")


class WorkflowDefinition(BaseModel):
    id: str = Field(default_factory=lambda: new_id("wf"))
    name: str
    description: str = ""
    version: int = 1
    nodes: list[WorkflowNode]
    seed: int | None = 0
    tags: list[str] = []


def _refs_in(value: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(value, dict):
        if set(value) == {"$ref"} and isinstance(value["$ref"], str) and value["$ref"].startswith("node:"):
            out.add(value["$ref"][5:].split(".", 1)[0])
        else:
            for v in value.values():
                out |= _refs_in(v)
    elif isinstance(value, list):
        for v in value:
            out |= _refs_in(v)
    return out


def build_graph(wf: WorkflowDefinition) -> nx.DiGraph:
    g = nx.DiGraph()
    ids = [n.id for n in wf.nodes]
    if len(ids) != len(set(ids)):
        raise InputValidationError("duplicate node ids")
    for n in wf.nodes:
        g.add_node(n.id)
    for n in wf.nodes:
        deps = set(n.depends_on) | _refs_in(n.inputs) | _refs_in(n.parameters)
        if n.condition:
            deps |= {b[5:].split(".", 1)[0] for b in n.condition.bindings.values() if b.startswith("node:")}
        for d in deps:
            if d not in g:
                raise InputValidationError(f"node '{n.id}' depends on unknown node '{d}'")
            g.add_edge(d, n.id)
    if not nx.is_directed_acyclic_graph(g):
        raise InputValidationError(f"workflow contains a cycle: {nx.find_cycle(g)}")
    return g


def validate_workflow(wf: WorkflowDefinition, registry: EngineRegistry | None = None) -> dict[str, Any]:
    """Structural and engine-compatibility validation. Returns {valid, errors, warnings, order}."""
    reg = registry or get_registry()
    errors, warnings = [], []
    if len(wf.nodes) > MAX_NODES:
        errors.append(f"too many nodes (> {MAX_NODES})")
    try:
        g = build_graph(wf)
        order = list(nx.topological_sort(g))
    except InputValidationError as exc:
        return {"valid": False, "errors": [str(exc)], "warnings": [], "order": []}
    for n in wf.nodes:
        if n.type == "engine":
            if not n.engine_id or not n.algorithm_id:
                errors.append(f"{n.id}: engine nodes need engine_id and algorithm_id")
                continue
            try:
                eng = reg.get(n.engine_id)
                spec = eng._algo(n.algorithm_id)
            except Exception as exc:
                errors.append(f"{n.id}: {exc}")
                continue
            md = eng.algorithm_metadata(spec)
            if not md.available:
                errors.append(f"{n.id}: {n.engine_id}.{n.algorithm_id} unavailable (missing {md.missing}, status {md.status.value})")
            fields = spec.input_model.model_fields
            given = set(n.inputs) | set(n.parameters) | set((n.sweep or {}).keys())
            unknown = given - set(fields)
            if unknown:
                errors.append(f"{n.id}: unknown fields {sorted(unknown)} for {n.engine_id}.{n.algorithm_id}")
            required = {k for k, f in fields.items() if f.is_required()}
            missing = required - given
            if missing:
                errors.append(f"{n.id}: missing required inputs {sorted(missing)}")
            if n.sweep:
                size = 1
                for v in n.sweep.values():
                    size *= max(1, len(v))
                if size > MAX_SWEEP:
                    errors.append(f"{n.id}: sweep of {size} runs exceeds limit {MAX_SWEEP}")
        elif n.type == "subworkflow" and not n.workflow_id:
            errors.append(f"{n.id}: subworkflow nodes need workflow_id")
    return {"valid": not errors, "errors": errors, "warnings": warnings, "order": order}


class WorkflowRunner:
    def __init__(self, jobs: JobManager, store: Store | None = None) -> None:
        self.jobs = jobs
        self.store = store or jobs.store

    # -------------------------------------------------------------- registry
    def save(self, wf: WorkflowDefinition, owner: str | None = None) -> dict[str, Any]:
        existing = self.store.workflows.get(wf.id)
        if existing:
            if stable_hash(existing["definition"]["nodes"]) != stable_hash(wf.model_dump(mode="json")["nodes"]):
                wf.version = existing["definition"]["version"] + 1
                history = existing.get("history", []) + [existing["definition"]]
            else:
                history = existing.get("history", [])
        else:
            history = []
        doc = {"id": wf.id, "name": wf.name, "definition": wf.model_dump(mode="json"), "history": history[-50:],
               "owner": owner, "kind": "workflow", "status": "saved", "version": wf.version}
        self.store.workflows.put(doc)
        return doc

    def load(self, workflow_id: str, version: int | None = None) -> WorkflowDefinition:
        doc = self.store.workflows.get(workflow_id)
        if doc is None:
            raise InputValidationError(f"unknown workflow {workflow_id}")
        if version is not None and version != doc["definition"]["version"]:
            for h in doc.get("history", []):
                if h["version"] == version:
                    return WorkflowDefinition.model_validate(h)
            raise InputValidationError(f"workflow {workflow_id} has no version {version}")
        return WorkflowDefinition.model_validate(doc["definition"])

    # ------------------------------------------------------------- execution
    def start(self, wf: WorkflowDefinition, *, owner: str | None = None, use_cache: bool = True,
              approvals: dict[str, bool] | None = None, run_id: str | None = None, depth: int = 0,
              finalize: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        """Execute synchronously (callers run it in a thread). Returns the run record.

        ``finalize`` is called on the finished record before it is stored with its terminal status, so that
        fields derived from the outcome (a replay comparison) become visible together with that status.
        """
        check = validate_workflow(wf, self.jobs.registry)
        if not check["valid"]:
            raise InputValidationError("; ".join(check["errors"]))
        if depth > 3:
            raise InputValidationError("sub-workflow nesting too deep")
        run = self.store.workflow_runs.get(run_id) if run_id else None
        if run is None:
            run = {"id": run_id or new_id("wfr"), "workflow_id": wf.id, "workflow_version": wf.version, "status": "running",
                   "nodes": {n.id: {"status": "pending"} for n in wf.nodes}, "owner": owner, "started_at": utcnow().isoformat(),
                   "definition_hash": stable_hash(wf.model_dump(mode="json")["nodes"]), "approvals": {}}
        run["status"] = "running"
        run["supervisor"] = supervisor_tag()
        run["approvals"].update(approvals or {})
        self.store.workflow_runs.put(run)
        g = build_graph(wf)
        by_id = {n.id: n for n in wf.nodes}
        outputs: dict[str, Any] = {nid: st["result"] for nid, st in run["nodes"].items() if st.get("status") == "succeeded"}
        blocked = False
        for level in nx.topological_generations(g):
            todo = []
            for nid in level:
                st = run["nodes"][nid]
                if st.get("status") in ("succeeded", "skipped"):
                    continue  # checkpoint: completed nodes are not re-run on resume
                preds = list(g.predecessors(nid))
                if any(run["nodes"][p]["status"] in ("failed", "cancelled", "timed_out", "blocked", "awaiting_approval") for p in preds):
                    run["nodes"][nid] = {"status": "blocked", "reason": "upstream node did not succeed"}
                    continue
                if any(run["nodes"][p]["status"] == "skipped" for p in preds) and _refs_in(by_id[nid].inputs) & {
                        p for p in preds if run["nodes"][p]["status"] == "skipped"}:
                    run["nodes"][nid] = {"status": "skipped", "reason": "depends on skipped node outputs"}
                    continue
                todo.append(by_id[nid])
            with ThreadPoolExecutor(max_workers=max(1, min(len(todo), 8))) as pool:
                futs = {n.id: pool.submit(self._run_node, wf, n, outputs, run, owner, use_cache, depth) for n in todo}
                for nid, fut in futs.items():
                    state = fut.result()
                    run["nodes"][nid] = state
                    if state["status"] == "succeeded":
                        outputs[nid] = state["result"]
                    if state["status"] == "awaiting_approval":
                        blocked = True
            self.store.workflow_runs.put(run)  # checkpoint after each level
        statuses = {s["status"] for s in run["nodes"].values()}
        if blocked:
            run["status"] = "awaiting_approval"
        elif statuses & {"failed", "timed_out", "cancelled", "blocked"}:
            run["status"] = "failed"
        else:
            run["status"] = "succeeded"
        run["ended_at"] = utcnow().isoformat()
        run["outputs_hash"] = stable_hash({k: (v or {}).get("outputs") for k, v in outputs.items()})
        if finalize is not None:
            finalize(run)
        self.store.workflow_runs.put(run)
        return run

    def resume(self, run_id: str, approvals: dict[str, bool] | None = None, owner: str | None = None) -> dict[str, Any]:
        run = self.store.workflow_runs.get(run_id)
        if run is None:
            raise InputValidationError(f"unknown run {run_id}")
        wf = self.load(run["workflow_id"], run["workflow_version"])
        for nid, ok in (approvals or {}).items():
            if run["nodes"].get(nid, {}).get("status") == "awaiting_approval":
                run["nodes"][nid] = {"status": "pending"}
            run["approvals"][nid] = ok
        for nid, st in run["nodes"].items():
            if st["status"] == "blocked":
                run["nodes"][nid] = {"status": "pending"}
        self.store.workflow_runs.put(run)
        return self.start(wf, owner=owner, run_id=run_id, approvals=approvals)

    def replay(self, run_id: str, owner: str | None = None, new_run_id: str | None = None) -> dict[str, Any]:
        """Re-execute a finished run from scratch (no cache) and report whether outputs are identical.

        ``new_run_id`` lets a caller create the replay record first (see :meth:`prepare_replay`) and run
        the replay in the background.
        """
        run = self.store.workflow_runs.get(run_id)
        if run is None:
            raise InputValidationError(f"unknown run {run_id}")
        wf = self.load(run["workflow_id"], run["workflow_version"])
        def attach(new: dict[str, Any]) -> None:
            # Attached before the terminal status is stored: a client polling for "succeeded" must also see the
            # comparison (CI caught a poll that read the finished replay before "reproduced" was written).
            new["replay_of"] = run_id
            new["replay_comparison"] = compare_workflow_runs(run, new, self.store)
            # kept for existing clients: true only if every node compared exact or numerically equivalent
            new["reproduced"] = new["replay_comparison"]["reproduced"]

        return self.start(wf, owner=owner, use_cache=False, approvals=run.get("approvals"), run_id=new_run_id,
                          finalize=attach)

    def prepare_replay(self, run_id: str, owner: str | None = None) -> dict[str, Any]:
        """Create the record for a background replay of ``run_id`` and return it (status ``queued``)."""
        run = self.store.workflow_runs.get(run_id)
        if run is None:
            raise InputValidationError(f"unknown run {run_id}")
        if run.get("status") not in ("succeeded", "failed", "cancelled"):
            raise InputValidationError(f"run {run_id} has not finished (status {run.get('status')})")
        wf = self.load(run["workflow_id"], run["workflow_version"])
        new = {"id": new_id("wfr"), "workflow_id": wf.id, "workflow_version": wf.version, "status": "queued",
               "nodes": {n.id: {"status": "pending"} for n in wf.nodes}, "owner": owner, "replay_of": run_id,
               "definition_hash": stable_hash(wf.model_dump(mode="json")["nodes"]), "approvals": {},
               "supervisor": supervisor_tag()}
        self.store.workflow_runs.put(new)
        return new

    def _run_node(self, wf: WorkflowDefinition, n: WorkflowNode, outputs: dict[str, Any], run: dict[str, Any],
                  owner: str | None, use_cache: bool, depth: int) -> dict[str, Any]:
        started = utcnow().isoformat()
        try:
            if n.condition is not None:
                vals = {k: float(resolve_refs({"$ref": ref}, node_outputs=outputs)) for k, ref in n.condition.bindings.items()}
                if not safe_compare(n.condition.expression, vals):
                    return {"status": "skipped", "reason": f"condition '{n.condition.expression}' is false", "bindings": vals}
            if n.type == "approval":
                decision = run["approvals"].get(n.id)
                if decision is None:
                    return {"status": "awaiting_approval", "label": n.label or n.id, "started_at": started}
                return {"status": "succeeded" if decision else "cancelled", "result": {"outputs": {"approved": bool(decision)}}}
            if n.type == "subworkflow":
                sub = self.load(n.workflow_id)  # type: ignore[arg-type]
                sub_run = self.start(sub, owner=owner, use_cache=use_cache, depth=depth + 1)
                return {"status": sub_run["status"], "result": {"outputs": {"run_id": sub_run["id"]}}, "subrun": sub_run["id"]}
            inputs = resolve_refs(n.inputs, node_outputs=outputs)
            params = resolve_refs(n.parameters, node_outputs=outputs)
            seed = n.seed if n.seed is not None else wf.seed
            if n.sweep:
                keys = list(n.sweep)
                runs, job_ids = [], []
                for combo in itertools.product(*(n.sweep[k] for k in keys)):
                    p = {**params, **dict(zip(keys, combo, strict=False))}
                    job = self._submit_with_retry(n, inputs, p, seed, owner, use_cache, run)
                    job_ids.append(job["id"])
                    runs.append({"parameters": dict(zip(keys, combo, strict=False)), "status": job["status"],
                                 "outputs": (job.get("result") or {}).get("outputs")})
                ok = all(r["status"] == "succeeded" for r in runs)
                return {"status": "succeeded" if ok else "failed", "job_ids": job_ids, "started_at": started,
                        "result": {"outputs": {"runs": runs}}, "ended_at": utcnow().isoformat()}
            job = self._submit_with_retry(n, inputs, params, seed, owner, use_cache, run)
            state = {"status": job["status"], "job_id": job["id"], "started_at": started, "ended_at": utcnow().isoformat(),
                     "result": job.get("result"), "error": job.get("error"), "attempts": job.get("_attempts", 1)}
            if state["status"] == "succeeded" and n.validation_required:
                vstate = (job.get("result") or {}).get("validation", {}).get("state")
                if vstate == "failed":
                    state["status"] = "failed"
                    state["error"] = "scientific validation failed"
            return state
        except Exception as exc:
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "started_at": started}

    def _submit_with_retry(self, n: WorkflowNode, inputs: dict[str, Any], params: dict[str, Any], seed: int | None,
                           owner: str | None, use_cache: bool, run: dict[str, Any]) -> dict[str, Any]:
        job: dict[str, Any] = {}
        for attempt in range(1, n.retry.max_attempts + 1):
            req = EngineRequest(engine_id=n.engine_id, algorithm_id=n.algorithm_id, inputs=inputs, parameters=params,
                                seed=seed, timeout_s=n.timeout_s, use_cache=use_cache)
            job = self.jobs.wait(self.jobs.submit(req, owner=owner, parent=run["id"])["id"])
            job["_attempts"] = attempt
            err = job.get("error") or ""
            crashed = "worker exited unexpectedly" in err
            retryable = (job["status"] == "timed_out" and "timed_out" in n.retry.retry_on) or (crashed and "worker_crash" in n.retry.retry_on)
            if job["status"] == "succeeded" or not retryable:
                break  # deterministic invalid inputs are never retried
        return job


def workflow_from_json(text: str) -> WorkflowDefinition:
    return WorkflowDefinition.model_validate(json.loads(text))


def node_output(run: dict[str, Any], node_id: str, path: str = "outputs") -> Any:
    return get_path(run["nodes"][node_id]["result"], path)


def compare_workflow_runs(a: dict[str, Any], b: dict[str, Any], store=None) -> dict[str, Any]:
    """Compare two workflow runs node by node with the shared comparator (``ucip.evidence.compare``)."""
    from ucip.evidence import compare as C

    loader = store.get_artifact_bytes if store is not None else None
    nodes: dict[str, Any] = {}
    for nid, sa in (a.get("nodes") or {}).items():
        sb = (b.get("nodes") or {}).get(nid) or {}
        if sa.get("status") == "skipped" and sb.get("status") == "skipped":
            nodes[nid] = {"verdict": "skipped_in_both"}
            continue
        ja = {"id": sa.get("job_id") or f"{a.get('id')}:{nid}", "status": sa.get("status"), "result": sa.get("result")}
        jb = {"id": sb.get("job_id") or f"{b.get('id')}:{nid}", "status": sb.get("status"), "result": sb.get("result")}
        if store is not None and sa.get("job_id") and sb.get("job_id"):
            ja = store.jobs.get(sa["job_id"]) or ja
            jb = store.jobs.get(sb["job_id"]) or jb
        cmp = C.compare_runs(ja, jb, loader=loader)
        nodes[nid] = {"verdict": C.verdict(cmp), "comparable": cmp.get("comparable"), "reason": cmp.get("reason"),
                      "independent_replication": cmp.get("independent_replication"),
                      "structure_issues": cmp.get("structure_issues"), "numeric_issues": cmp.get("numeric_issues")}
    ok = bool(nodes) and all(n["verdict"] in ("exact", "numerically_equivalent", "skipped_in_both") for n in nodes.values())
    return {"policy": C.COMPARE_POLICY, "reproduced": ok and a.get("status") == b.get("status") == "succeeded",
            "statuses": {"a": a.get("status"), "b": b.get("status")}, "nodes": nodes}
