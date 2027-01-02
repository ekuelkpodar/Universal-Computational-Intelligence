"""UCIP Python SDK.

Two interchangeable backends with the same methods:

>>> from ucip.sdk import UCIP
>>> u = UCIP.local()                                   # in-process, no server needed
>>> u = UCIP.connect("http://localhost:8000", api_key)  # remote platform instance
>>> r = u.run("numerical", "ode_solve", equations={"x": "v", "v": "-x"},
...           initial_conditions={"x": 1, "v": 0}, t_span=[0, 10])
>>> r.outputs["y"]["x"][:3]; r.figures()
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

from ucip.core.errors import UCIPError


class Result:
    """Convenience wrapper around a finished job record."""

    def __init__(self, job: dict[str, Any]) -> None:
        self.job = job
        self.raw = job.get("result") or {}

    @property
    def ok(self) -> bool:
        return self.job.get("status") == "succeeded"

    @property
    def status(self) -> str:
        return self.job.get("status", "unknown")

    @property
    def outputs(self) -> dict[str, Any]:
        return self.raw.get("outputs", {})

    @property
    def warnings(self) -> list[str]:
        return self.raw.get("warnings", [])

    @property
    def validation(self) -> dict[str, Any]:
        return self.raw.get("validation", {})

    @property
    def uncertainty(self) -> list[dict[str, Any]]:
        return self.raw.get("uncertainty", [])

    @property
    def provenance(self) -> dict[str, Any]:
        return self.raw.get("provenance", {})

    @property
    def error(self) -> str | None:
        return self.job.get("error")

    def raise_for_status(self) -> Result:
        if not self.ok:
            raise UCIPError(f"job {self.job.get('id')} {self.status}: {self.error}")
        return self

    def figures(self) -> list[Any]:
        """Plotly figures for every plotly visualization spec (requires plotly)."""
        import plotly.graph_objects as go

        return [go.Figure(v["figure"]) for v in self.raw.get("visualizations", []) if v.get("kind") == "plotly"]

    def show(self) -> None:
        for f in self.figures():
            f.show()

    def __repr__(self) -> str:
        keys = list(self.outputs)[:8]
        return f"<Result {self.job.get('engine_id')}.{self.job.get('algorithm_id')} status={self.status} outputs={keys}>"


class WorkflowBuilder:
    """Fluent construction of workflow definitions."""

    def __init__(self, name: str, description: str = "", seed: int | None = 0) -> None:
        self.doc: dict[str, Any] = {"name": name, "description": description, "seed": seed, "nodes": []}

    def node(self, id: str, engine_id: str, algorithm_id: str, *, depends_on: list[str] | None = None,
             sweep: dict[str, list[Any]] | None = None, condition: dict[str, Any] | None = None,
             parameters: dict[str, Any] | None = None, **inputs: Any) -> WorkflowBuilder:
        """Add an engine node. Keyword arguments are inputs; ``parameters`` is the request-level parameter dict
        (as in :meth:`UCIP.submit`). An algorithm input that is itself named ``parameters`` goes inside it:
        ``parameters={"parameters": {...}}``."""
        n: dict[str, Any] = {"id": id, "engine_id": engine_id, "algorithm_id": algorithm_id, "inputs": inputs,
                             "parameters": parameters or {}, "depends_on": depends_on or []}
        if sweep:
            n["sweep"] = sweep
        if condition:
            n["condition"] = condition
        self.doc["nodes"].append(n)
        return self

    def approval(self, id: str, label: str, depends_on: list[str] | None = None) -> WorkflowBuilder:
        self.doc["nodes"].append({"id": id, "type": "approval", "label": label, "depends_on": depends_on or []})
        return self

    @staticmethod
    def ref(node_id: str, path: str) -> dict[str, str]:
        return {"$ref": f"node:{node_id}.{path}"}

    def build(self) -> dict[str, Any]:
        return self.doc


def dataset_ref(dataset_id: str, column: str | list[str] | None = None) -> dict[str, str]:
    if column is None:
        return {"$ref": f"dataset:{dataset_id}"}
    return {"$ref": f"dataset:{dataset_id}#{column if isinstance(column, str) else ','.join(column)}"}


class UCIP:
    def __init__(self, backend: _Local | _Remote) -> None:
        self._b = backend

    @classmethod
    def local(cls, home: str | Path | None = None, isolation: str = "thread") -> UCIP:
        return cls(_Local(home, isolation))

    @classmethod
    def connect(cls, url: str = "http://localhost:8000", api_key: str | None = None, timeout: float = 60.0) -> UCIP:
        return cls(_Remote(url, api_key, timeout))

    # discovery of capabilities
    def engines(self) -> list[dict[str, Any]]:
        return self._b.engines()

    def engine(self, engine_id: str) -> dict[str, Any]:
        return self._b.engine(engine_id)

    def algorithm(self, engine_id: str, algorithm_id: str) -> dict[str, Any]:
        return self._b.algorithm(engine_id, algorithm_id)

    def search(self, text: str) -> list[dict[str, Any]]:
        return self._b.search(text)

    # execution
    def submit(self, engine_id: str, algorithm_id: str, *, seed: int | None = 0, parameters: dict[str, Any] | None = None,
               experiment_id: str | None = None, timeout_s: float | None = None, use_cache: bool = True, **inputs: Any) -> dict[str, Any]:
        body = {"algorithm_id": algorithm_id, "inputs": inputs, "parameters": parameters or {}, "seed": seed,
                "experiment_id": experiment_id, "timeout_s": timeout_s, "use_cache": use_cache}
        return self._b.submit(engine_id, body)

    def run(self, engine_id: str, algorithm_id: str, *, timeout: float = 3600, **kw: Any) -> Result:
        job = self.submit(engine_id, algorithm_id, **kw)
        return Result(self.wait(job["id"], timeout))

    def wait(self, job_id: str, timeout: float = 3600) -> dict[str, Any]:
        t0 = time.time()
        while True:
            job = self._b.job(job_id)
            if job["status"] in ("succeeded", "failed", "cancelled", "timed_out") or time.time() - t0 > timeout:
                return job
            time.sleep(0.1)

    def job(self, job_id: str) -> Result:
        return Result(self._b.job(job_id))

    def cancel(self, job_id: str) -> dict[str, Any]:
        return self._b.cancel(job_id)

    def reproduce(self, job_id: str, timeout: float = 3600) -> dict[str, Any]:
        """Re-run a job without cache and compare output hashes with the original.

        The new job is linked to the original (``reproduction_of``), and the original lists it under
        ``reproductions``, so the check is part of the provenance record.
        """
        new = self.wait(self._b.reproduce(job_id)["id"], timeout=timeout)
        verdict = new.get("reproduction") or {}
        return {"original_job": job_id, "new_job": new["id"], "status": new["status"],
                "identical_outputs": bool(verdict.get("identical_outputs")),
                "original_hash": verdict.get("original_hash"), "new_hash": verdict.get("new_hash")}

    # data
    def upload(self, data: str | Path | Any, name: str | None = None, **meta: Any) -> dict[str, Any]:
        """Register a file path or a pandas DataFrame as a dataset."""
        try:
            import pandas as pd

            if isinstance(data, pd.DataFrame):
                buf = data.to_csv(index=False).encode()
                return self._b.upload(buf, (name or "dataframe") + ".csv", name=name, **meta)
        except ImportError:  # pragma: no cover
            pass
        p = Path(data)
        return self._b.upload(p.read_bytes(), p.name, name=name or p.stem, **meta)

    def datasets(self) -> list[dict[str, Any]]:
        return self._b.datasets()

    def dataset(self, dataset_id: str) -> dict[str, Any]:
        return self._b.dataset(dataset_id)

    def recommend(self, dataset_id: str, objective: str | None = None) -> dict[str, Any]:
        return self._b.recommend(dataset_id, objective)

    # workflows
    def save_workflow(self, wf: dict[str, Any] | WorkflowBuilder) -> dict[str, Any]:
        return self._b.save_workflow(wf.build() if isinstance(wf, WorkflowBuilder) else wf)

    def run_workflow(self, workflow_id: str, timeout: float = 3600) -> dict[str, Any]:
        return self._b.run_workflow(workflow_id, timeout)

    # discovery, research, knowledge
    def investigate(self, question: str, dataset_id: str | None = None, wait: bool = True, timeout: float = 3600, **kw: Any) -> dict[str, Any]:
        return self._b.investigate({"question": question, "dataset_id": dataset_id, **kw}, wait, timeout)

    def research(self, question: str, wait: bool = True, timeout: float = 3600, **kw: Any) -> dict[str, Any]:
        return self._b.research({"question": question, **kw}, wait, timeout)

    def hypotheses(self) -> list[dict[str, Any]]:
        return self._b.hypotheses()

    def evidence_summary(self, investigation_id: str) -> dict[str, Any]:
        """The normalized evidence summary (``ucip.result-summary/1``) of an investigation."""
        return self._b.evidence_summary(investigation_id)

    def replicate(self, investigation_id: str, dataset_id: str, independence_note: str) -> dict[str, Any]:
        """Evaluate an investigation's frozen promoted models on fresh data (no refitting)."""
        return self._b.replicate(investigation_id, dataset_id, independence_note)

    def rescore_investigations(self, apply: bool = False) -> dict[str, Any]:
        """Replay legacy investigations under the current scoring policy (dry run unless apply=True)."""
        return self._b.rescore_investigations(apply)

    def knowledge(self, sparql: str | None = None, search: str | None = None) -> dict[str, Any]:
        return self._b.knowledge(sparql, search)

    def artifact(self, artifact_id: str) -> bytes:
        return self._b.artifact(artifact_id)


class _Local:
    def __init__(self, home: str | Path | None, isolation: str) -> None:
        import os

        if home:
            os.environ["UCIP_HOME"] = str(home)
        from ucip.runtime.platform import Platform
        from ucip.runtime.store import Store

        self.p = Platform(store=Store(home) if home else None, isolation=isolation)

    def engines(self):
        return [m.model_dump(mode="json") for m in self.p.registry.describe_all()]

    def engine(self, eid):
        return self.p.registry.get(eid).describe().model_dump(mode="json")

    def algorithm(self, eid, aid):
        e = self.p.registry.get(eid)
        return {**e.algorithm_metadata(e._algo(aid)).model_dump(mode="json"), "input_schema": e.get_input_schema(aid)}

    def search(self, text):
        return self.p.registry.search(text)

    def submit(self, eid, body):
        from ucip.core.schemas import EngineRequest

        return self.p.jobs.submit(EngineRequest(engine_id=eid, **body), owner="local")

    def job(self, jid):
        return self.p.jobs.get(jid)

    def reproduce(self, jid):
        return self.p.jobs.reproduce(jid, owner="local")

    def cancel(self, jid):
        return self.p.jobs.cancel(jid)

    def upload(self, data, filename, **meta):
        meta = {k: v for k, v in meta.items() if v is not None}
        return self.p.datasets.register_bytes(data, filename, owner="local", **meta)

    def datasets(self):
        return self.p.store.datasets.list()

    def dataset(self, did):
        return self.p.datasets.get(did)

    def recommend(self, did, objective):
        from ucip.runtime.selector import recommend

        return recommend(self.p.datasets.get(did)["profile"], objective)

    def save_workflow(self, wf):
        from ucip.workflows.dag import WorkflowDefinition, validate_workflow

        d = WorkflowDefinition.model_validate(wf)
        return {**self.p.workflows.save(d, owner="local"), "validation": validate_workflow(d)}

    def run_workflow(self, wid, timeout):
        return self.p.workflows.start(self.p.workflows.load(wid), owner="local")

    def investigate(self, body, wait, timeout):
        from ucip.discovery.pipeline import InvestigationRequest

        rec = self.p.discovery.create(InvestigationRequest.model_validate(body), owner="local")
        if wait:
            return self.p.discovery.run(rec["id"])
        import threading

        threading.Thread(target=self.p.discovery.run, args=(rec["id"],), daemon=True).start()
        return rec

    def evidence_summary(self, inv_id):
        from ucip.evidence.summary import summarize

        doc = self.p.store.research_projects.get(inv_id)
        if doc is None:
            raise KeyError(inv_id)
        reps = [r for r in self.p.store.research_projects.list(kind="replication", limit=500)
                if r.get("investigation_id") == inv_id]
        return summarize(doc, replications=reps, optional_services=self.p.optional_services())

    def research(self, body, wait, timeout):
        from ucip.discovery.research import ResearchRequest

        rec = self.p.research.create(ResearchRequest.model_validate(body), owner="local")
        return self.p.research.run(rec["id"]) if wait else rec

    def hypotheses(self):
        return self.p.store.hypotheses.list()

    def replicate(self, investigation_id, dataset_id, independence_note):
        from ucip.discovery.replication import replicate

        return replicate(self.p, investigation_id, dataset_id, independence_note=independence_note, owner="local")

    def rescore_investigations(self, apply):
        from ucip.discovery.rescore import rescore

        return rescore(self.p, apply=apply)

    def knowledge(self, sparql, search):
        return self.p.knowledge.sparql(sparql) if sparql else self.p.knowledge.search(search or "")

    def artifact(self, aid):
        return self.p.store.get_artifact_bytes(aid)


def _http_error(r) -> UCIPError:
    """The error a server answer stands for: the class the server named (so remote and local mode raise the same
    ``InputValidationError``, ``EngineNotFoundError`` ...), with its message rather than the raw JSON body."""
    from ucip.core import errors

    try:
        body = r.json()
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list):  # FastAPI's list of {loc, msg} items
        parts = []
        for d in detail[:20]:
            if isinstance(d, dict) and "msg" in d:
                loc = [str(x) for x in d.get("loc", []) if x != "body"]
                parts.append(f"{'.'.join(loc) + ': ' if loc else ''}{d['msg']}")
            else:
                parts.append(str(d))
        text = "; ".join(parts)
    elif detail is not None:
        text = str(detail)
    else:
        text = (r.text or getattr(r, "reason_phrase", "") or "").strip()[:500]
    name = body.get("error") if isinstance(body, dict) else None
    cls = getattr(errors, name, None) if isinstance(name, str) and name.isidentifier() else None
    if not (isinstance(cls, type) and issubclass(cls, UCIPError)):
        cls = UCIPError
    exc = cls(f"HTTP {r.status_code}: {text}" if text else f"HTTP {r.status_code}")
    exc.status_code = r.status_code
    return exc


class _Remote:
    def __init__(self, url: str, api_key: str | None, timeout: float) -> None:
        import httpx

        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.c = httpx.Client(base_url=url.rstrip("/") + "/api/v1", headers=headers, timeout=timeout)

    def _j(self, r):
        if r.status_code >= 400:
            raise _http_error(r)
        return r.json()

    def engines(self):
        return self._j(self.c.get("/engines"))

    def engine(self, eid):
        return self._j(self.c.get(f"/engines/{eid}"))

    def algorithm(self, eid, aid):
        return self._j(self.c.get(f"/engines/{eid}/algorithms/{aid}"))

    def search(self, text):
        return self._j(self.c.get("/algorithms/search", params={"q": text}))

    def submit(self, eid, body):
        return self._j(self.c.post(f"/engines/{eid}/execute", json=body))

    def job(self, jid):
        return self._j(self.c.get(f"/jobs/{jid}"))

    def reproduce(self, jid):
        return self._j(self.c.post(f"/jobs/{jid}/reproduce"))

    def cancel(self, jid):
        return self._j(self.c.post(f"/jobs/{jid}/cancel"))

    def upload(self, data, filename, **meta):
        form = {k: str(v) for k, v in meta.items() if v is not None and not isinstance(v, dict)}
        return self._j(self.c.post("/datasets", files={"file": (filename, io.BytesIO(data))}, data=form))

    def datasets(self):
        return self._j(self.c.get("/datasets"))

    def dataset(self, did):
        return self._j(self.c.get(f"/datasets/{did}"))

    def recommend(self, did, objective):
        return self._j(self.c.post("/recommend", json={"dataset_id": did, "objective": objective}))

    def save_workflow(self, wf):
        return self._j(self.c.post("/workflows", json=wf))

    def run_workflow(self, wid, timeout):
        run_id = self._j(self.c.post(f"/workflows/{wid}/execute"))["run_id"]
        return self._poll(f"/workflow-runs/{run_id}", timeout, ("succeeded", "failed", "awaiting_approval"))

    def _poll(self, path, timeout, done):
        t0 = time.time()
        while True:
            doc = self._j(self.c.get(path))
            if doc.get("status") in done or time.time() - t0 > timeout:
                return doc
            time.sleep(0.5)

    def investigate(self, body, wait, timeout):
        rec = self._j(self.c.post("/discovery/investigate", json=body))
        return self._poll(f"/discovery/runs/{rec['id']}", timeout, ("succeeded", "failed", "cancelled")) if wait else rec

    def research(self, body, wait, timeout):
        rec = self._j(self.c.post("/research", json=body))
        return self._poll(f"/research/{rec['id']}", timeout, ("completed", "failed", "cancelled", "awaiting_approval",
                                                               "budget_exhausted")) if wait else rec

    def hypotheses(self):
        return self._j(self.c.get("/hypotheses"))

    def evidence_summary(self, inv_id):
        return self._j(self.c.get(f"/discovery/runs/{inv_id}/summary"))

    def replicate(self, investigation_id, dataset_id, independence_note):
        return self._j(self.c.post(f"/discovery/runs/{investigation_id}/replicate",
                                   json={"dataset_id": dataset_id, "independence_note": independence_note}))

    def rescore_investigations(self, apply):
        return self._j(self.c.post("/discovery/rescore", params={"apply": str(bool(apply)).lower()}))

    def knowledge(self, sparql, search):
        return self._j(self.c.post("/knowledge/query", json={"sparql": sparql, "search": search}))

    def artifact(self, aid):
        r = self.c.get(f"/artifacts/{aid}")
        if r.status_code >= 400:
            raise _http_error(r)
        return r.content
