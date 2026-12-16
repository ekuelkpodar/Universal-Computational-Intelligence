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
