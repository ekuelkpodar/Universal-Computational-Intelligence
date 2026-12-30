"""The Platform facade: one object wiring store, registry, jobs, datasets, workflows and registries.

Used by the REST API, the Python SDK (local mode), the MCP server and the CLI so that every
interface exposes identical behaviour.
"""

from __future__ import annotations

import os
import threading
from functools import cached_property
from typing import Any

from ucip.core.registry import EngineRegistry, get_registry
from ucip.runtime.datasets import DatasetRegistry
from ucip.runtime.jobs import JobManager
from ucip.runtime.registries import ExperimentRegistry, HypothesisRegistry, ModelRegistry
from ucip.runtime.store import Store, get_store
from ucip.runtime.tasks import TaskRunner, recover

SETTINGS_ID = "runtime-settings"


class Platform:
    def __init__(self, store: Store | None = None, registry: EngineRegistry | None = None, *,
                 isolation: str | None = None, max_workers: int | None = None) -> None:
        self.store = store or get_store()
        self.registry = registry or get_registry()
        self.isolation = isolation or os.environ.get("UCIP_ISOLATION", "thread")
        self.jobs = JobManager(self.store, self.registry, isolation=self.isolation, max_workers=max_workers)
        self.datasets = DatasetRegistry(self.store)
        self.hypotheses = HypothesisRegistry(self.store)
        self.models = ModelRegistry(self.store)
        self.experiments = ExperimentRegistry(self.store)
        self.tasks = TaskRunner()
        self.load_settings()

    # ------------------------------------------------------------- settings
    def close(self, wait_s: float = 30.0) -> bool:
        """Stop the job manager, wait up to ``wait_s`` for its threads, then close the store.

        Returns whether every job-manager thread stopped. The store is closed either way; a thread still running
        then fails with an error from the closed store instead of writing to it."""
        stopped = self.jobs.close(wait_s=wait_s)
        self.store.close()
        return stopped

    def runtime_settings(self) -> dict[str, Any]:
        return {"default_timeout_s": self.jobs.default_timeout_s, "default_memory_mb": self.jobs.default_memory_mb,
                "disabled_engines": sorted(e.id for e in self.registry.engines() if not e.enabled)}

    def load_settings(self) -> dict[str, Any]:
        """Apply administration settings saved in this store (engine switches, execution defaults)."""
        doc = self.store.settings.get(SETTINGS_ID)
        if doc:
            self._apply(doc)
        return self.runtime_settings()

    def update_settings(self, **changes: Any) -> dict[str, Any]:
        """Validate, apply and persist administration settings. Unknown keys are rejected."""
        unknown = set(changes) - {"default_timeout_s", "default_memory_mb", "disabled_engines"}
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        if "default_timeout_s" in changes:
            changes["default_timeout_s"] = float(min(max(1.0, float(changes["default_timeout_s"])), 86_400.0))
        if "default_memory_mb" in changes:
            changes["default_memory_mb"] = int(min(max(64, int(changes["default_memory_mb"])), self.jobs.max_memory_mb))
        if "disabled_engines" in changes:
            ids = set(self.registry.ids())
            bad = [e for e in changes["disabled_engines"] if e not in ids]
            if bad:
                raise ValueError(f"unknown engines: {bad}")
        self._apply(changes)
        current = self.runtime_settings()
        self.store.settings.put({**current, "id": SETTINGS_ID}, kind="runtime")
        return current

    def set_engine_enabled(self, engine_id: str, enabled: bool) -> dict[str, Any]:
        self.registry.get(engine_id)  # raises for unknown engines
        disabled = set(self.runtime_settings()["disabled_engines"])
        disabled.discard(engine_id) if enabled else disabled.add(engine_id)
        return self.update_settings(disabled_engines=sorted(disabled))

    def _apply(self, doc: dict[str, Any]) -> None:
        if "default_timeout_s" in doc:
            self.jobs.default_timeout_s = float(doc["default_timeout_s"])
        if "default_memory_mb" in doc:
            self.jobs.default_memory_mb = int(doc["default_memory_mb"])
        if "disabled_engines" in doc:
            disabled = set(doc["disabled_engines"])
            for eid in self.registry.ids():
                self.registry.set_enabled(eid, eid not in disabled)

    def recover(self) -> dict[str, int]:
        """Mark jobs and orchestrations orphaned by a previous server process as interrupted."""
        return recover(self.store, self.jobs)

    @cached_property
    def workflows(self):
        from ucip.workflows.dag import WorkflowRunner

        return WorkflowRunner(self.jobs, self.store)

    @cached_property
    def domains(self):
        from ucip.domains.registry import DomainRegistry

        return DomainRegistry()

    @cached_property
    def knowledge(self):
        from ucip.knowledge.platform_graph import PlatformKnowledgeGraph

        return PlatformKnowledgeGraph(self)

    @cached_property
    def discovery(self):
        from ucip.discovery.pipeline import DiscoveryPipeline

        return DiscoveryPipeline(self)

    @cached_property
    def research(self):
        from ucip.discovery.research import ResearchOrchestrator

        return ResearchOrchestrator(self)

    def optional_services(self) -> dict[str, bool]:
        """Optional components the evidence views may use; a missing one degrades its panel, nothing else."""
        import importlib.util

        return {"knowledge_graph": importlib.util.find_spec("rdflib") is not None,
                "shape_validation": importlib.util.find_spec("pyshacl") is not None,
                "postgresql": self.store.describe().get("backend") == "postgresql",
                "tracing": importlib.util.find_spec("opentelemetry") is not None}

    def overview(self) -> dict[str, Any]:
        reg = self.registry.summary()
        s = self.store
        recent_findings = [{"id": h["id"], "statement": h["statement"], "status": h["status"]}
                           for h in s.hypotheses.list(limit=5)]
        return {
            "engines": reg["engines"], "enabled_engines": reg["enabled_engines"], "algorithms": reg["algorithms"],
            "available_algorithms": reg["available_algorithms"], "engine_load_errors": reg["load_errors"],
            "jobs": {"running": s.jobs.count(status="running"), "queued": s.jobs.count(status="queued"),
                     "succeeded": s.jobs.count(status="succeeded"), "failed": s.jobs.count(status="failed"),
                     "total": s.jobs.count()},
            "experiments": s.experiments.count(), "datasets": s.datasets.count(), "models": s.models.count(),
            "hypotheses": s.hypotheses.count(), "workflows": s.workflows.count(), "workflow_runs": s.workflow_runs.count(),
            "research_projects": s.research_projects.count(), "recent_findings": recent_findings,
            "job_stats": self.jobs.stats(),
        }


_platform: Platform | None = None
_lock = threading.Lock()


def get_platform() -> Platform:
    global _platform
    with _lock:
        if _platform is None:
            _platform = Platform()
        return _platform
