"""Domain plugin registry.

A domain plugin is a directory containing ``domain.json`` (manifest + ontology + entities +
relationships + units + constraints + workflows + model templates + validation rules) and optional
``datasets/``. Plugins consume engines only through the engine registry; no domain ships its own
engine. Search path: ``$UCIP_DOMAINS_PATH`` (os.pathsep-separated) then the repository ``domains/``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ucip.core.registry import get_registry


class DomainWorkflow(BaseModel):
    id: str
    name: str
    description: str = ""
    workflow: dict[str, Any] = Field(..., description="WorkflowDefinition JSON")


class DomainManifest(BaseModel):
    id: str
    name: str
    version: str = "0.1.0"
    description: str
    disciplines: list[str] = []
    ontology: dict[str, Any] = Field(default_factory=dict, description="{'classes': [...], 'relations': [...]}")
    entities: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    units: dict[str, str] = {}
    constraints: list[dict[str, Any]] = []
    known_relationships: list[dict[str, Any]] = []
    supported_engines: list[str] = []
    workflows: list[DomainWorkflow] = []
    model_templates: list[dict[str, Any]] = []
    datasets: list[dict[str, Any]] = []
    visualization_templates: list[dict[str, Any]] = []
    validation_rules: list[dict[str, Any]] = []
    assumptions: list[str] = []
    disclaimers: list[str] = []
    license: str = "Apache-2.0"


def _search_paths() -> list[Path]:
    paths = [Path(p) for p in os.environ.get("UCIP_DOMAINS_PATH", "").split(os.pathsep) if p]
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "domains"
        if (cand / "README.md").exists() or any(cand.glob("*/domain.json")):
            paths.append(cand)
            break
    return paths


class DomainRegistry:
    def __init__(self) -> None:
        self.domains: dict[str, DomainManifest] = {}
        self.paths: dict[str, Path] = {}
        self.errors: dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        self.domains.clear()
        for base in _search_paths():
            for manifest in sorted(base.glob("*/domain.json")):
                try:
                    d = DomainManifest.model_validate(json.loads(manifest.read_text()))
                    self.domains[d.id] = d
                    self.paths[d.id] = manifest.parent
                except Exception as exc:
                    self.errors[str(manifest)] = f"{type(exc).__name__}: {exc}"

    def list(self) -> list[dict[str, Any]]:
        return [self.summary(d) for d in self.domains.values()]

    def summary(self, d: DomainManifest) -> dict[str, Any]:
        reg = get_registry()
        avail = [e for e in d.supported_engines if e in reg.ids()]
        return {"id": d.id, "name": d.name, "version": d.version, "description": d.description, "disciplines": d.disciplines,
                "supported_engines": d.supported_engines, "available_engines": avail,
                "n_workflows": len(d.workflows), "n_datasets": len(d.datasets), "disclaimers": d.disclaimers}

    def get(self, domain_id: str) -> DomainManifest:
        if domain_id not in self.domains:
            raise KeyError(domain_id)
        return self.domains[domain_id]

    def dataset_path(self, domain_id: str, filename: str) -> Path:
        base = (self.paths[domain_id] / "datasets").resolve()
        p = (base / filename).resolve()
        if base not in p.parents:
            raise ValueError("path traversal rejected")
        return p
