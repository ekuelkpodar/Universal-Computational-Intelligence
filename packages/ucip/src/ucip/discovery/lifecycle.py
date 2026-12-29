"""The research lifecycle, from question to report, mapped onto UCIP's deterministic roles (roadmap M7).

Each stage names the role that owns it, where the code lives, and an honest status:

* ``implemented``: runs today, with tests;
* ``partial``: some of the stage runs, and the ``gap`` says what is missing;
* ``not_implemented``: no code. The stage is listed so the gap stays visible.

``ucip.discovery.research.ResearchOrchestrator`` runs the implemented stages in order, under budgets that
are checked between every step. Nothing here runs an external action.
"""

from __future__ import annotations

from typing import Any

from ucip.discovery.research import ROLES

LIFECYCLE: list[dict[str, Any]] = [
    {"stage": "question", "role": "research_director", "status": "implemented",
     "where": "discovery.research.ResearchRequest; discovery.pipeline stage 'question'"},
    {"stage": "literature", "role": "literature_curator", "status": "partial",
     "where": "knowledge.literature (local licensed corpus, passage grounding, abstention); research._literature records user references",
     "gap": "the orchestrator does not yet call knowledge.literature; no remote retrieval by design"},
    {"stage": "gap_analysis", "role": "literature_curator", "status": "partial",
     "where": "knowledge.literature.contradictions / near_conflicts; knowledge.evidence_graph.contradictions",
     "gap": "contradictions are found among curated claims only; there is no automated gap ranking"},
    {"stage": "authorized_data_ingestion", "role": "data_curator", "status": "implemented",
     "where": "runtime.datasets (pickle refused, hashes, licenses); approvals for external connections"},
    {"stage": "quality_checks", "role": "data_curator", "status": "implemented",
     "where": "discovery.pipeline stage 'profiling'; evaluation.plan leakage and availability checks"},
    {"stage": "exploration", "role": "structure_analyst", "status": "implemented",
     "where": "discovery.pipeline stages 'structure' and 'patterns'"},
    {"stage": "hypothesis_and_model_generation", "role": "mechanism_modeler", "status": "implemented",
     "where": "discovery.pipeline stage 'mechanism'; optional LLM proposals are status 'proposed' only"},
    {"stage": "design", "role": "experiment_designer", "status": "partial",
     "where": "discovery.research (_experiments); engines.experimentation",
     "gap": "designs are proposed, not executed against new data collection"},
    {"stage": "calibration", "role": "calibration_specialist", "status": "implemented",
     "where": "discovery.pipeline stage 'calibration' (standard errors, identifiability)"},
    {"stage": "simulation", "role": "simulation_engineer", "status": "implemented",
     "where": "discovery.pipeline stage 'simulation'"},
    {"stage": "uncertainty", "role": "uncertainty_analyst", "status": "partial",
     "where": "discovery.pipeline calibration standard errors; engines.uncertainty",
     "gap": "the pipeline does not propagate parameter uncertainty into forecast intervals"},
    {"stage": "sensitivity", "role": "uncertainty_analyst", "status": "partial",
     "where": "engines.sensitivity_analysis",
     "gap": "not yet called by the discovery pipeline"},
    {"stage": "comparison", "role": "validation_analyst", "status": "implemented",
     "where": "discovery.pipeline stage 'comparison'; promotion policies against baselines"},
    {"stage": "independent_validation", "role": "validation_analyst", "status": "implemented",
     "where": "nested selection with a single outer evaluation (discovery.nested)"},
    {"stage": "alternative_explanations", "role": "skeptic", "status": "implemented",
     "where": "discovery.research (_skeptic); evaluation.policy checks distinct_from_alternatives and not_dominated"},
    {"stage": "replication", "role": "reproducibility_auditor", "status": "implemented",
     "where": "discovery.replication (fresh data); evidence replay of job chains"},
    {"stage": "registration", "role": "research_director", "status": "partial",
     "where": "evaluation.plan.register (frozen evaluation plan, digest)",
     "gap": "no external pre-registration service; registration is local and hash-anchored"},
    {"stage": "reporting", "role": "report_writer", "status": "implemented",
     "where": "discovery.research (_report), discovery.report from recorded job outputs; evidence.summary"},
]

STATUSES = ("implemented", "partial", "not_implemented")


def lifecycle() -> list[dict[str, Any]]:
    for s in LIFECYCLE:
        if s["role"] not in ROLES or s["status"] not in STATUSES or (s["status"] != "implemented" and not s.get("gap")):
            raise ValueError(f"lifecycle stage {s['stage']} is inconsistent")
    return [dict(s) for s in LIFECYCLE]
