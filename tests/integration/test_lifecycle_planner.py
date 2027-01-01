"""Research lifecycle mapping and the equal-budget planner comparison (M7)."""

import importlib
import re
import tempfile

from ucip.discovery.lifecycle import lifecycle
from ucip.runtime.platform import Platform
from ucip.runtime.store import Store
from ucip.studies import planner_comparison as PC

BRIEF_STAGES = ["question", "literature", "gap_analysis", "authorized_data_ingestion", "quality_checks", "exploration",
                "hypothesis_and_model_generation", "design", "calibration", "simulation", "uncertainty", "sensitivity",
                "comparison", "independent_validation", "alternative_explanations", "replication", "registration",
                "reporting"]


def test_every_lifecycle_stage_is_mapped_honestly():
    stages = lifecycle()
    assert [s["stage"] for s in stages] == BRIEF_STAGES
    for s in stages:
        mods = re.findall(r"\b((?:discovery|knowledge|runtime|evaluation|evidence|engines)\.[a-z_]+)", s["where"])
        assert mods, s
        for m in mods:
            importlib.import_module("ucip." + m)  # every named module exists
        if s["status"] != "implemented":
            assert s["gap"]


def _make():
    return Platform(store=Store(tempfile.mkdtemp(prefix="ucip-pc-"), database_url=""), isolation="thread", max_workers=2)


def test_planners_respect_equal_budgets_and_report_all_metrics():
    cfg = PC.Config(n_per_kind=2, n_rows=120, budget_jobs=90, seed=0)
    res = PC.compare(_make, cfg)
    for r in res["results"]:
        assert r["jobs_used"] <= cfg.budget_jobs
        assert {"replication_rate", "spurious_support", "recall", "seconds", "jobs_used"} <= set(r)
        assert all(a["role"] in __import__("ucip.discovery.research", fromlist=["ROLES"]).ROLES for a in r["log"])
    fixed, adaptive = res["results"]
    assert fixed["planner"] == "fixed" and adaptive["planner"] == "adaptive"
    assert adaptive["log"][0]["action"].startswith("screen")
