import pytest
from ucip.core.errors import InputValidationError
from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store
from ucip.workflows import WorkflowDefinition, WorkflowRunner, validate_workflow


@pytest.fixture
def runner(tmp_path):
    store = Store(tmp_path)
    return WorkflowRunner(JobManager(store, isolation="thread", max_workers=4), store)


def wf(nodes):
    return WorkflowDefinition(name="t", nodes=nodes)


def test_chained_nodes_condition_sweep_and_replay(runner):
    w = wf([
        {"id": "solve", "engine_id": "numerical", "algorithm_id": "ode_solve",
         "inputs": {"equations": {"y": "-y"}, "initial_conditions": {"y": 1.0}, "t_span": [0, 1]}, "parameters": {"n_points": 5}},
        {"id": "deriv", "engine_id": "numerical", "algorithm_id": "differentiate",
         "inputs": {"expression": "exp(-x)", "at": {"$ref": "node:solve.outputs.t"}}},
        {"id": "gate", "engine_id": "numerical", "algorithm_id": "quad", "inputs": {"expression": "x", "lower": 0, "upper": 1},
         "condition": {"expression": "n > 100", "bindings": {"n": "node:solve.outputs.nfev"}}},
        {"id": "sweep", "engine_id": "numerical", "algorithm_id": "quad", "inputs": {"expression": "x^2", "lower": 0},
         "sweep": {"upper": [1, 2, 3]}},
    ])
    run = runner.start(w)
    assert run["status"] == "succeeded", run["nodes"]
    assert len(run["nodes"]["deriv"]["result"]["outputs"]["derivative"]) == 5
    assert run["nodes"]["gate"]["status"] == "skipped"
    vals = [r["outputs"]["value"] for r in run["nodes"]["sweep"]["result"]["outputs"]["runs"]]
    assert vals == pytest.approx([1 / 3, 8 / 3, 9.0])
    runner.save(w)
    again = runner.replay(run["id"])
    assert again["reproduced"] is True


def test_cycle_and_schema_errors(runner):
    with pytest.raises(InputValidationError):
        runner.start(wf([{"id": "a", "engine_id": "numerical", "algorithm_id": "quad", "depends_on": ["b"],
                          "inputs": {"expression": "x", "lower": 0, "upper": 1}},
                         {"id": "b", "engine_id": "numerical", "algorithm_id": "quad", "depends_on": ["a"],
                          "inputs": {"expression": "x", "lower": 0, "upper": 1}}]))
    v = validate_workflow(wf([{"id": "a", "engine_id": "numerical", "algorithm_id": "quad", "inputs": {"bogus": 1}}]))
    assert not v["valid"] and any("unknown fields" in e for e in v["errors"])


def test_approval_gate_and_resume(runner):
    w = wf([{"id": "approve", "type": "approval", "label": "Run expensive step?"},
            {"id": "step", "engine_id": "numerical", "algorithm_id": "quad", "depends_on": ["approve"],
             "inputs": {"expression": "x", "lower": 0, "upper": 2}}])
    runner.save(w)
    run = runner.start(w)
    assert run["status"] == "awaiting_approval" and run["nodes"]["step"]["status"] == "blocked"
    done = runner.resume(run["id"], approvals={"approve": True})
    assert done["status"] == "succeeded"
    assert done["nodes"]["step"]["result"]["outputs"]["value"] == pytest.approx(2.0)


def test_failure_isolation(runner):
    w = wf([{"id": "bad", "engine_id": "numerical", "algorithm_id": "quad", "inputs": {"expression": "import os", "lower": 0, "upper": 1}},
            {"id": "after", "engine_id": "numerical", "algorithm_id": "quad", "depends_on": ["bad"],
             "inputs": {"expression": "x", "lower": 0, "upper": 1}},
            {"id": "independent", "engine_id": "numerical", "algorithm_id": "quad", "inputs": {"expression": "1", "lower": 0, "upper": 1}}])
    run = runner.start(w)
    assert run["nodes"]["bad"]["status"] == "failed" and run["nodes"]["after"]["status"] == "blocked"
    assert run["nodes"]["independent"]["status"] == "succeeded"


def test_replay_record_never_terminal_without_its_comparison(runner):
    """A poller that sees a terminal replay status must also see `reproduced` (CI race at eb1b6ab)."""
    w = wf([{"id": "q", "engine_id": "numerical", "algorithm_id": "quad", "inputs": {"expression": "x", "lower": 0,
                                                                                     "upper": 2}}])
    runner.save(w)
    run = runner.start(w)
    snapshots = []
    put = runner.store.workflow_runs.put

    def recording_put(rec):
        snapshots.append({k: rec.get(k) for k in ("status", "replay_of", "reproduced", "replay_comparison")})
        return put(rec)

    runner.store.workflow_runs.put = recording_put
    try:
        again = runner.replay(run["id"])
    finally:
        runner.store.workflow_runs.put = put
    assert again["reproduced"] is True and again["replay_of"] == run["id"]
    terminal = [s for s in snapshots if s["status"] in ("succeeded", "failed", "awaiting_approval")]
    assert terminal, snapshots
    assert all(s["reproduced"] is not None and s["replay_comparison"] is not None and s["replay_of"] == run["id"]
               for s in terminal), snapshots
