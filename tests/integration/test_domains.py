"""Every bundled domain manifest loads, references real engines, and its workflows run end to end."""

import pytest
from ucip.domains.registry import DomainRegistry
from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store
from ucip.workflows import WorkflowDefinition, WorkflowRunner, validate_workflow

REG = DomainRegistry()
EXPECTED = {"physics", "biology", "systems_biology", "healthcare", "drug_discovery", "finance_economics",
            "critical_infrastructure", "cybersecurity", "supply_chain", "social_systems", "energy"}


def test_all_domains_load():
    assert not REG.errors, REG.errors
    assert EXPECTED <= set(REG.domains)
    for d in REG.domains.values():
        assert d.disclaimers, f"{d.id} lacks disclaimers"
        for ds in d.datasets:
            assert ds.get("synthetic") is True
            assert REG.dataset_path(d.id, ds["file"]).exists()


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("dom"))
    return WorkflowRunner(JobManager(store, isolation="thread", max_workers=4), store)


@pytest.mark.parametrize("domain_id,wf_id", [(d.id, w.id) for d in REG.domains.values() for w in d.workflows])
def test_domain_workflow_runs(runner, domain_id, wf_id):
    w = next(x for x in REG.get(domain_id).workflows if x.id == wf_id)
    definition = WorkflowDefinition.model_validate(w.workflow)
    v = validate_workflow(definition)
    assert v["valid"], v
    run = runner.start(definition)
    assert run["status"] == "succeeded", {k: (n["status"], n.get("error")) for k, n in run["nodes"].items()}


def test_dataset_path_traversal_blocked():
    with pytest.raises(ValueError, match="traversal"):
        REG.dataset_path("physics", "../../pyproject.toml")
