"""Model Context Protocol server exposing UCIP computational capabilities as tools.

Transports
----------
* ``stdio`` (default): for local MCP clients (Claude Desktop/Code, other MCP hosts). The calling
  user is the local OS user.
* ``streamable-http``: requires ``UCIP_MCP_TOKEN``; every request must send
  ``Authorization: Bearer <token>``. Without a token configured the HTTP transport refuses to start.

Guardrails
----------
* Engine allow-list: ``UCIP_MCP_ALLOWED_ENGINES`` (comma-separated; default all).
* Time cap per job: ``UCIP_MCP_MAX_TIMEOUT_S`` (default 300).
* Dataset registration from files is limited to ``UCIP_MCP_DATA_DIR`` (no path traversal).
* No tool approves research checkpoints, deletes data, creates API keys or calls external
  services: those consequential actions require a human in the workbench or REST API.
* Long-running work returns a ``job_id``/``run_id`` to poll (task-style).
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
from typing import Any

from ucip.core.schemas import EngineRequest
from ucip.core.serialization import to_jsonable

MAX_TEXT = 60_000


def _clip(obj: Any) -> Any:
    """Keep tool responses within a reasonable size for model context windows."""
    text = json.dumps(to_jsonable(obj), default=str)
    if len(text) <= MAX_TEXT:
        return json.loads(text)
    return {"truncated": True, "preview": text[:MAX_TEXT], "note": "result too large; fetch fields with get_job(fields=...)"}


def _summarize_job(job: dict[str, Any], fields: list[str] | None = None) -> dict[str, Any]:
    res = job.get("result") or {}
    out = {"job_id": job["id"], "status": job["status"], "progress": job.get("progress"), "error": job.get("error"),
           "engine_id": job["engine_id"], "algorithm_id": job["algorithm_id"]}
    if res:
        outputs = res.get("outputs", {})
        if fields:
            outputs = {k: outputs.get(k) for k in fields}
        out.update(outputs=outputs, warnings=res.get("warnings"), assumptions=res.get("assumptions"),
                   validation=res.get("validation"), uncertainty=res.get("uncertainty"),
                   provenance={k: (res.get("provenance") or {}).get(k) for k in ("activity_id", "engine_version", "seed", "input_hash")})
    return _clip(out)


def build_server(platform=None):
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from pydantic import ValidationError

    from ucip.core.access import Principal, can_read, can_write
    from ucip.core.engine import format_validation_error
    from ucip.core.errors import UCIPError
    from ucip.runtime.platform import Platform

    # the MCP client acts as the user "mcp": it sees its own records, unowned ones and anything shared with it
    mcp_principal = Principal(name="mcp", role="researcher")
    mcp_view = {"reader": lambda doc: can_read(mcp_principal, doc), "key": "researcher:mcp"}
    if platform is None:
        plat = Platform(isolation=os.environ.get("UCIP_ISOLATION", "process"))
        plat.recover()  # interrupt records orphaned by an earlier server process (live processes are left alone)
    else:
        plat = platform
    allowed = {e.strip() for e in os.environ.get("UCIP_MCP_ALLOWED_ENGINES", "").split(",") if e.strip()}
    max_timeout = float(os.environ.get("UCIP_MCP_MAX_TIMEOUT_S", "300"))
    data_dir = Path(os.environ.get("UCIP_MCP_DATA_DIR", Path.cwd())).resolve()

    def visible(doc: dict[str, Any] | None, what: str, key: str) -> dict[str, Any]:
        # the same read rule as the REST API; an invisible record reads as missing
        if doc is None or not can_read(mcp_principal, doc):
            raise KeyError(f"{what} {key} not found")
        return doc

    def check_engine(engine_id: str) -> None:
        if allowed and engine_id not in allowed:
            raise PermissionError(f"engine '{engine_id}' is not permitted for MCP clients")

    srv = MCPServer(name="ucip", title="Universal Computational Intelligence Platform",
                    instructions=("UCIP exposes 40 scientific computing engines. Use list_engines / describe_algorithm to "
                                  "discover input schemas, then run_algorithm (short tasks) or submit_job + get_job (long tasks). "
                                  "Results include assumptions, validation and uncertainty: report them; do not present candidate "
                                  "discoveries or causal graphs as proven."))

    def tool(**kw: Any):
        # The MCP library shows the client only a ToolError's message; any other exception reads as "Error executing
        # tool X", so an agent could not tell an unknown engine from a crash. Failures these tools raise on purpose
        # (and UCIP's own errors) become ToolErrors with their message; anything else stays a crash.
        def register(fn):
            @functools.wraps(fn)
            def guarded(*args: Any, **kwargs: Any):
                try:
                    return fn(*args, **kwargs)
                except (UCIPError, PermissionError, FileNotFoundError) as exc:
                    raise ToolError(str(exc)) from exc
                except KeyError as exc:  # str(KeyError) adds quotes around the message
                    raise ToolError(str(exc.args[0]) if exc.args else "not found") from exc
                except ValidationError as exc:
                    raise ToolError(f"invalid request: {format_validation_error(exc)}") from exc

            return srv.tool(**kw)(guarded)

        return register

    @tool(description="List computational engines with status and algorithm availability.")
    def list_engines(subsystem: str | None = None) -> list[dict[str, Any]]:
        return [{"id": m.id, "name": m.name, "subsystem": m.subsystem, "status": m.status.value, "description": m.description,
                 "algorithms": [a.id for a in m.algorithms if a.available]}
                for m in plat.registry.describe_all() if (not subsystem or m.subsystem == subsystem) and (not allowed or m.id in allowed)]

    @tool(description="Search algorithms across all engines by keywords or capability.")
    def search_algorithms(query: str, capability: str | None = None) -> list[dict[str, Any]]:
        return [h for h in plat.registry.search(query, capability=capability) if not allowed or h["engine_id"] in allowed][:50]

    @tool(description="Describe one algorithm: description, assumptions, availability and JSON input schema.")
    def describe_algorithm(engine_id: str, algorithm_id: str) -> dict[str, Any]:
        check_engine(engine_id)
        e = plat.registry.get(engine_id)
        md = e.algorithm_metadata(e._algo(algorithm_id))
        return _clip({**md.model_dump(mode="json"), "input_schema": e.get_input_schema(algorithm_id),
                      "resources": e.estimate_resources(algorithm_id).model_dump()})

    @tool(description="Run an algorithm and wait up to wait_s seconds (max 120). Returns results or a job_id to poll.")
    def run_algorithm(engine_id: str, algorithm_id: str, inputs: dict[str, Any], seed: int | None = 0,
                      wait_s: float = 60.0, fields: list[str] | None = None) -> dict[str, Any]:
        check_engine(engine_id)
        job = plat.jobs.submit(EngineRequest(engine_id=engine_id, algorithm_id=algorithm_id, inputs=inputs, seed=seed,
                                             timeout_s=max_timeout), owner="mcp")
        job = plat.jobs.wait(job["id"], timeout=min(max(wait_s, 0.0), 120.0))
        return _summarize_job(job, fields)

    @tool(description="Submit a long-running computation; returns a job_id. Poll with get_job.")
    def submit_job(engine_id: str, algorithm_id: str, inputs: dict[str, Any], seed: int | None = 0,
                   timeout_s: float | None = None) -> dict[str, Any]:
        check_engine(engine_id)
        t = min(timeout_s or max_timeout, max_timeout)
        job = plat.jobs.submit(EngineRequest(engine_id=engine_id, algorithm_id=algorithm_id, inputs=inputs, seed=seed, timeout_s=t),
                               owner="mcp")
        return {"job_id": job["id"], "status": job["status"]}

    @tool(description="Get status and (when finished) results of a job. Optionally select output fields.")
    def get_job(job_id: str, fields: list[str] | None = None) -> dict[str, Any]:
        return _summarize_job(visible(plat.store.jobs.get(job_id), "job", job_id), fields)

    @tool(description="Cancel a queued or running job.")
    def cancel_job(job_id: str) -> dict[str, Any]:
        if not can_write(mcp_principal, visible(plat.store.jobs.get(job_id), "job", job_id)):
            raise PermissionError("only the job's owner can cancel it")
        return {"job_id": job_id, "status": plat.jobs.cancel(job_id)["status"]}

    @tool(description="List registered datasets (id, name, modality, dimensions).")
    def list_datasets() -> list[dict[str, Any]]:
        return [{k: d.get(k) for k in ("id", "name", "modality", "dimensions", "domain", "license", "version")}
                for d in plat.store.datasets.list(limit=200) if can_read(mcp_principal, d)]

    @tool(description="Register a dataset from a file inside the permitted data directory (UCIP_MCP_DATA_DIR).")
    def register_dataset(relative_path: str, name: str | None = None, license: str = "unspecified") -> dict[str, Any]:
        p = (data_dir / relative_path).resolve()
        if data_dir not in p.parents or not p.is_file():
            raise PermissionError("path is outside the permitted data directory or not a file")
        doc = plat.datasets.register_bytes(p.read_bytes(), p.name, name=name, license=license, owner="mcp", source=f"mcp:{p.name}")
        return {k: doc[k] for k in ("id", "name", "modality", "dimensions", "quality")}

    @tool(description="Profile a dataset and recommend engines/algorithms with reasons and validation methods.")
    def analyze_dataset(dataset_id: str, objective: str | None = None) -> dict[str, Any]:
        from ucip.runtime.selector import recommend

        ds = plat.datasets.get(dataset_id)
        prof = ds["profile"]
        brief = {k: prof.get(k) for k in ("n_rows", "n_columns", "n_nodes", "n_edges", "completeness", "potential_leakage",
                                          "modality_hints")}
        brief["columns"] = [{k: c.get(k) for k in ("name", "kind", "missing_frac", "mean", "std")} for c in prof.get("columns", [])][:50]
        return _clip({"profile": brief, "recommendation": recommend(prof, objective)})

    @tool(description="Execute a saved workflow by id; returns the run record (node statuses and outputs).")
    def run_workflow(workflow_id: str) -> dict[str, Any]:
        run = plat.workflows.start(plat.workflows.load(workflow_id), owner="mcp")
        return _clip({"run_id": run["id"], "status": run["status"],
                      "nodes": {k: {"status": v["status"], "error": v.get("error")} for k, v in run["nodes"].items()}})

    @tool(description="Start an automated scientific investigation of a dataset (returns run id; poll get_investigation).")
    def investigate(question: str, dataset_id: str, objective: str = "auto", target_columns: list[str] | None = None,
                    time_column: str | None = None) -> dict[str, Any]:
        import threading

        from ucip.discovery.pipeline import InvestigationRequest

        req = InvestigationRequest(question=question, dataset_id=dataset_id, objective=objective, target_columns=target_columns,
                                   time_column=time_column)
        rec = plat.discovery.create(req, owner="mcp")
        threading.Thread(target=plat.discovery.run, args=(rec["id"],), daemon=True).start()
        return {"run_id": rec["id"], "status": rec["status"]}

    @tool(description="Get an investigation's stage results, candidate models, hypotheses and report.")
    def get_investigation(run_id: str) -> dict[str, Any]:
        doc = visible(plat.store.research_projects.get(run_id), "investigation", run_id)
        return _clip({k: doc.get(k) for k in ("id", "status", "stage", "stages", "hypothesis_ids", "report_markdown", "error")})

    @tool(description="Evidence summary of an investigation (ucip.result-summary/1): split timeline, policies, "
                          "baseline, native errors, uncertainty, passed/missing checks, conflicts, reproducibility, jobs.")
    def get_evidence_summary(run_id: str) -> dict[str, Any]:
        from ucip.evidence.summary import summarize

        doc = visible(plat.store.research_projects.get(run_id), "investigation", run_id)
        reps = [r for r in plat.store.research_projects.list(kind="replication", limit=500)
                if r.get("investigation_id") == run_id and can_read(mcp_principal, r)]
        out = summarize(doc, replications=reps, optional_services=plat.optional_services())
        out["series"] = {**out["series"], "observed": "omitted in MCP; use full_resolution_export", "predictions": "omitted"}
        return _clip(out)

    @tool(description="Compare runs in an experiment: parameters, status and validation per run.")
    def compare_experiment(experiment_id: str) -> dict[str, Any]:
        return _clip(plat.experiments.get(experiment_id))

    @tool(description="List hypotheses with status and evidence counts.")
    def list_hypotheses(status: str | None = None) -> list[dict[str, Any]]:
        return [{"id": h["id"], "statement": h["statement"], "status": h["status"], "origin": h.get("origin"),
                 "supporting": sum(e["kind"] == "supporting" for e in h["evidence"]),
                 "contradicting": sum(e["kind"] == "contradicting" for e in h["evidence"])}
                for h in plat.store.hypotheses.list(status=status, limit=200) if can_read(mcp_principal, h)]

    @tool(description="Query the scientific knowledge graph with read-only SPARQL, or search entities by text.")
    def knowledge_query(sparql: str | None = None, search: str | None = None) -> dict[str, Any]:
        if sparql:
            return _clip(plat.knowledge.sparql(sparql, limit=200, **mcp_view))
        return _clip(plat.knowledge.search(search or "", limit=50, **mcp_view))

    srv._ucip_platform = plat  # for tests
    return srv


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="UCIP MCP server")
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = build_server()
    if args.transport == "stdio":
        srv.run("stdio")
        return
    token = os.environ.get("UCIP_MCP_TOKEN")
    if not token:
        raise SystemExit("UCIP_MCP_TOKEN must be set to use the HTTP transport")
    import hmac

    import uvicorn
    from starlette.responses import JSONResponse

    inner = srv.streamable_http_app()

    async def app(scope, receive, send):
        if scope["type"] == "http":
            hdrs = dict(scope.get("headers") or [])
            auth = hdrs.get(b"authorization", b"").decode()
            if not hmac.compare_digest(auth, f"Bearer {token}"):
                await JSONResponse({"detail": "unauthorized"}, status_code=401)(scope, receive, send)
                return
        await inner(scope, receive, send)

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
