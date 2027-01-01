"""Roadmap M5: the flagship structural-change study is leak-free, frozen, replayable and honest."""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest
from ucip.studies import structural_change as sc

SMALL = sc.StudyConfig(calibration_seeds=(0, 1), test_seeds=(100, 101), n_bootstrap=200, label="test")


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    out = tmp_path_factory.mktemp("study")
    return sc.run_study(SMALL, out_dir=out), out


def test_splits_hold_out_families_seeds_and_later_windows(study):
    res, _ = study
    assert res["split_check"] == {"families_disjoint": True, "seeds_disjoint": True, "test_changes_in_later_window": True}
    assert res["events"]["test"] > 0 and res["events"]["test_controls_with_loss"] == 0


def test_features_use_only_ingested_data_and_never_labels():
    f = sc.FAMILIES[0]
    run = sc.generate_run(f, 3, "path_removal", False, "calibration", SMALL)
    day = 30
    base, _ = sc.score_run(run, ["traffic", "redundancy_loss", "spectral_drift"])
    future = copy.deepcopy(run)
    for o in future.observations:  # rewrite every observation ingested after the decision day
        if o.ingested_day > day:
            o.edges = o.edges[: len(o.edges) // 2]
            o.traffic = {e: 1e6 for e in o.traffic}
    future.labels = sc.RunLabels(change={"poison": True}, impact={"onset_day": 0, "max_loss": 1.0})
    alt, _ = sc.score_run(future, ["traffic", "redundancy_loss", "spectral_drift"])
    for d in base:
        assert base[d][: day + 1] == alt[d][: day + 1], d
    assert all(o.ingested_day >= o.day for o in run.observations)


def test_calibration_is_frozen_before_test_scoring(study):
    res, _ = study
    frozen = res["frozen_calibration"]
    body = {k: v for k, v in frozen.items() if k != "digest"}
    assert sc._digest(body) == frozen["digest"] and frozen["protocol_digest"] == res["protocol_digest"]
    for d in res["detectors"].values():  # budget met where it was calibrated
        assert d["calibration_false_alarms_per_day"] <= SMALL.false_alarm_budget_per_day + 1e-12
    runs = sc.generate(SMALL)
    cal = [r for r in runs if r.split == "calibration"]
    scores = {r.run_id: sc.score_run(r, ["traffic"])[0] for r in cal}
    assert sc.calibrate(cal, scores, "traffic", SMALL) == pytest.approx(frozen["thresholds"]["traffic"])


def test_matching_window_duplicates_and_misses_are_defined():
    assert sc.episodes([False, True, True, False, True]) == [1, 4]
    run = sc.generate_run(sc.FAMILIES[0], 0, "path_removal", False, "calibration", SMALL)
    on = run.labels.impact["onset_day"]
    assert on is not None
    n = len(run.observations)
    base = [0.0] * n
    warn = list(base)
    warn[on - 3] = warn[on - 2] = 10.0  # one episode, three days ahead
    late = list(base)
    late[on] = 10.0
    scores = {run.run_id: {"warn": warn, "late": late, "none": base}}
    w = sc.evaluate([run], scores, "warn", 5.0, SMALL)
    assert w["warned"] == 1 and w["per_run"][0]["lead"] == 3 and w["false_alarms_per_day"] == 0
    lt = sc.evaluate([run], scores, "late", 5.0, SMALL)
    assert lt["missed"] == 1 and lt["per_run"][0]["late"] == 1 and lt["false_alarms_per_day"] == 0
    nn = sc.evaluate([run], scores, "none", 5.0, SMALL)
    assert nn["missed"] == 1 and nn["median_lead_days"] is None  # misses are not imputed


def test_report_contents_and_honesty(study):
    res, out = study
    for f in ("REPORT.md", "results.json", "replay.json", "figures/example_scores.svg"):
        assert (out / f).exists(), f
    text = (out / "REPORT.md").read_text()
    for section in ("Negative results", "Sensitivity", "Simulated policy benefit", "Temporal link prediction",
                    "Evidence", "Limitations"):
        assert section in text
    assert res["temporal_link_prediction"]["status"] == "skipped" and res["temporal_link_prediction"]["reason"]
    assert set(res["policy_benefit"]["summary"]) == {"no_action", "reactive_repair", "alert_reinforce"}
    assert "baseline" in res["best_baseline"] or res["best_baseline"] in {"persistence", "traffic", "degree",
                                                                         "oddball", "traffic_or_degree"}
    assert "real outages" in " ".join(res["limitations"])
    json.loads((out / "results.json").read_text())


def test_clean_replay_reproduces_digest(study):
    res, out = study
    rep = sc.verify(out)
    assert rep["reproduced"] and rep["observed"] == res["results_digest"]


def test_replay_detects_changed_protocol(study):
    res, _ = study
    other = sc.run_study(replace(SMALL, false_alarm_budget_per_day=0.1))
    assert other["results_digest"] != res["results_digest"]


def test_workflow_definition_validates():
    from pathlib import Path

    from ucip.workflows.dag import validate_workflow, workflow_from_json

    wf = workflow_from_json((Path(__file__).resolve().parents[2] / "examples" / "workflows" /
                             "structural_change_study.json").read_text())
    v = validate_workflow(wf)
    assert v["valid"], v


def test_study_algorithm_refuses_overlapping_seeds(run):
    o = run("resilience", "structural_change_study", expect_success=False, calibration_seeds=[1], test_seeds=[1])
    assert o.status.value == "failed"


def test_constant_alarm_cannot_meet_the_budget():
    runs = [r for r in sc.generate(SMALL) if r.split == "calibration"]
    scores = {r.run_id: {"const": [1.0] * len(r.observations)} for r in runs}
    thr = sc.calibrate(runs, scores, "const", SMALL)
    ev = sc.evaluate(runs, scores, "const", thr, SMALL)
    assert ev["false_alarms_per_day"] <= SMALL.false_alarm_budget_per_day  # it is silenced, not admitted
    assert ev["warned"] == 0
