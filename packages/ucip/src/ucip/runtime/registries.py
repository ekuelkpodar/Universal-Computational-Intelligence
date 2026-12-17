"""Experiment, model and hypothesis registries (persistent, versioned, evidence-aware)."""

from __future__ import annotations

from typing import Any

from ucip.core.errors import InputValidationError
from ucip.core.schemas import new_id, utcnow
from ucip.core.systems import Evidence, Hypothesis, ScientificModel
from ucip.runtime.store import Store

# Allowed transitions keep hypothesis status honest: nothing jumps straight to "replicated".
_TRANSITIONS = {
    "proposed": {"untested", "under_investigation", "contradicted", "inconclusive"},
    "untested": {"under_investigation", "contradicted", "inconclusive"},
    "under_investigation": {"provisionally_supported", "contradicted", "inconclusive"},
    "provisionally_supported": {"independently_replicated", "contradicted", "inconclusive", "under_investigation"},
    "inconclusive": {"under_investigation", "contradicted", "provisionally_supported"},
    "contradicted": {"under_investigation"},
    "independently_replicated": {"contradicted", "under_investigation"},
}


class HypothesisRegistry:
    def __init__(self, store: Store) -> None:
        self.store = store

    def create(self, h: Hypothesis | dict[str, Any], owner: str | None = None) -> dict[str, Any]:
        hyp = h if isinstance(h, Hypothesis) else Hypothesis.model_validate(h)
        doc = hyp.model_dump(mode="json")
        doc.update(owner=owner, kind=hyp.origin)
        doc["revisions"] = [{"at": utcnow().isoformat(), "change": "created", "status": hyp.status}]
        self.store.hypotheses.put(doc)
        return doc

    def get(self, hid: str) -> dict[str, Any]:
        d = self.store.hypotheses.get(hid)
        if d is None:
            raise InputValidationError(f"unknown hypothesis {hid}")
        return d

    def add_evidence(self, hid: str, ev: Evidence | dict[str, Any], actor: str = "system") -> dict[str, Any]:
        e = ev if isinstance(ev, Evidence) else Evidence.model_validate(ev)
        e.hypothesis_id = hid
        doc = self.get(hid)
        doc["evidence"].append(e.model_dump(mode="json"))
        doc["revisions"].append({"at": utcnow().isoformat(), "change": f"evidence:{e.kind}", "by": actor, "evidence_id": e.id})
        self.store.hypotheses.put(doc)
        return doc

    def set_status(self, hid: str, status: str, reason: str, actor: str = "system") -> dict[str, Any]:
        doc = self.get(hid)
        cur = doc["status"]
        if status == cur:
            return doc
        if status not in _TRANSITIONS.get(cur, set()):
            raise InputValidationError(f"status transition {cur} -> {status} not allowed")
        if status == "provisionally_supported" and not any(e["kind"] == "supporting" for e in doc["evidence"]):
            raise InputValidationError("cannot mark provisionally_supported without supporting evidence")
        if status == "independently_replicated":
            sources = {e.get("source") for e in doc["evidence"] if e["kind"] == "supporting"}
            if len(sources) < 2:
                raise InputValidationError("independent replication requires supporting evidence from ≥2 independent sources")
        doc["status"] = status
        doc["revisions"].append({"at": utcnow().isoformat(), "change": f"status:{cur}->{status}", "reason": reason, "by": actor})
        self.store.hypotheses.put(doc)
        return doc

    def list(self, **kw: Any) -> list[dict[str, Any]]:
        return self.store.hypotheses.list(**kw)


class ModelRegistry:
    def __init__(self, store: Store) -> None:
        self.store = store

    def register(self, m: ScientificModel | dict[str, Any], owner: str | None = None) -> dict[str, Any]:
        model = m if isinstance(m, ScientificModel) else ScientificModel.model_validate(m)
        same = [d for d in self.store.models.list(limit=1000, where={"name": model.name})]
        if same:
            model.version = str(max(int(d.get("version", "1")) for d in same) + 1)
        doc = model.model_dump(mode="json")
        doc.update(owner=owner, status="registered", model_card=self.model_card(doc))
        self.store.models.put(doc, kind=model.kind)
        return doc

    @staticmethod
    def model_card(doc: dict[str, Any]) -> dict[str, Any]:
        return {"name": doc["name"], "version": doc["version"], "kind": doc["kind"],
                "intended_use": doc.get("intended_use") or "Research use only; not validated for operational decisions.",
                "training_or_calibration_data": doc.get("calibration_dataset"), "metrics": doc.get("metrics", {}),
                "validation": doc.get("validation", {}), "assumptions": doc.get("assumptions", []),
                "limitations": doc.get("limitations", []), "dependencies": doc.get("dependencies", {}),
                "provenance": {"source_execution": doc.get("source_execution")}}

    def get(self, mid: str) -> dict[str, Any]:
        d = self.store.models.get(mid)
        if d is None:
            raise InputValidationError(f"unknown model {mid}")
        return d

    def compare(self, ids: list[str]) -> dict[str, Any]:
        docs = [self.get(i) for i in ids]
        metrics = sorted({k for d in docs for k in d.get("metrics", {})})
        return {"models": [{"id": d["id"], "name": d["name"], "version": d["version"]} for d in docs], "metrics": metrics,
                "table": [[d.get("metrics", {}).get(m) for m in metrics] for d in docs]}


class ExperimentRegistry:
    def __init__(self, store: Store) -> None:
        self.store = store

    def create(self, name: str, description: str = "", definition: dict[str, Any] | None = None, owner: str | None = None,
               tags: list[str] | None = None) -> dict[str, Any]:
        doc = {"id": new_id("exp"), "name": name, "description": description, "definition": definition or {},
               "owner": owner, "tags": tags or [], "status": "open"}
        self.store.experiments.put(doc)
        return doc

    def get(self, eid: str) -> dict[str, Any]:
        d = self.store.experiments.get(eid)
        if d is None:
            raise InputValidationError(f"unknown experiment {eid}")
        d["runs"] = [{"job_id": j["id"], "engine_id": j["engine_id"], "algorithm_id": j["algorithm_id"], "status": j["status"],
                      "parameters": j["request"].get("parameters"), "seed": j["request"].get("seed"),
                      "created_at": j["created_at"], "runtime_s": j.get("runtime_s"),
                      "validation": ((j.get("result") or {}).get("validation") or {}).get("state")}
                     for j in self.store.jobs.list(limit=1000, where={"experiment_id": eid})]
        return d
