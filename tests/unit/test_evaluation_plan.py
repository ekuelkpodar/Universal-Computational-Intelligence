"""Evaluation plans, splits, promotion policies and training-only preprocessing (roadmap M2)."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from ucip.core.errors import InputValidationError
from ucip.evaluation import plan as P
from ucip.evaluation import policy as POL
from ucip.evaluation import preprocess as PRE
from ucip.evaluation import splits as S


def _plan(scheme="rolling_origin", **kw):
    split = P.SplitSpec(scheme=scheme, iid_justification=kw.pop("iid_justification", None),
                        **{k: kw.pop(k) for k in list(kw) if k in ("gap", "inner_folds", "holdout_fraction", "seed")})
    base = dict(investigation_id="inv_x", dataset={"content_hash": "h", "n_rows": 100}, objective="dynamics",
                targets=["a"], candidate_families=["sindy"], split=split, baseline="persistence", metrics=["rmse"],
                required_checks=["outer_skill"], decision_rule=POL.DYNAMICS_V1.id, time_key="t")
    base.update(kw)
    return P.EvaluationPlan(**base)


def test_temporal_split_is_ordered_disjoint_and_respects_gap():
    t = np.arange(100.0)
    sp = S.temporal_split(t, holdout_fraction=0.25, gap=3, inner_folds=2)
    assert sp["outer_train"] == list(range(75)) and sp["outer_test"][0] == 78 and sp["outer_gap"] == [75, 76, 77]
    assert sp["origin"] == 74
    for f in sp["inner"]:
        assert max(f["train"]) + 3 < min(f["validation"]) and max(f["validation"]) < 75
        assert f["origin"] == max(f["train"])
    S.assert_disjoint(sp, times=t, gap=3)
    bad = {**sp, "outer_test": [74, *sp["outer_test"]]}
    with pytest.raises(S.LeakageError):
        S.assert_disjoint(bad, times=t, gap=3)


def test_temporal_split_rejects_unsorted_duplicate_or_too_short_series():
    for t in ([0, 2, 1, 3, 4, 5, 6, 7, 8, 9], [0, 1, 1, 2, 3, 4, 5, 6, 7, 8]):
        with pytest.raises(InputValidationError):
            S.temporal_split(np.asarray(t, float), holdout_fraction=0.25)
    with pytest.raises(InputValidationError, match="no held-out future point"):
        S.temporal_split(np.arange(6.0), holdout_fraction=0.1, gap=2)


def test_grouped_split_keeps_entities_apart_and_overlap_fails_validation():
    ents = np.repeat([f"e{i}" for i in range(10)], 5)
    sp = S.grouped_split(ents, holdout_fraction=0.3, inner_folds=3, seed=1)
    S.assert_disjoint(sp, entities=ents)
    # change one entity ID so a test row now belongs to a training entity: validation must fail
    ents2 = ents.copy()
    ents2[sp["outer_test"][0]] = ents[sp["outer_train"][0]]
    with pytest.raises(S.LeakageError, match="entities appear in both"):
        S.assert_disjoint(sp, entities=ents2)
    frame = pd.DataFrame({"g": ents2, "y": np.arange(50.0), "x": np.arange(50.0)})
    plan = _plan("grouped", objective="relationship", entity_key="g", time_key=None, targets=["y"], allowed_features=["x"])
    with pytest.raises(S.LeakageError):
        P.validate_split(plan, frame, sp)


def test_iid_split_needs_justification_and_plan_is_immutable():
    with pytest.raises(ValidationError, match="iid_justification"):
        P.SplitSpec(scheme="iid")
    pl = _plan()
    with pytest.raises(ValidationError):
        pl.targets = ["b"]  # frozen
    assert _plan().digest() == pl.digest() and _plan(gap=2).digest() != pl.digest()


def test_feature_leakage_rules():
    S.check_features(["x"], targets=["y"])
    with pytest.raises(S.LeakageError, match="target columns"):
        S.check_features(["x", "y"], targets=["y"])
    with pytest.raises(S.LeakageError, match="derived from the target"):
        S.check_features(["x", "y_lag0"], targets=["y"], target_derived=["y_lag0"])
    with pytest.raises(S.LeakageError, match="only after the prediction time"):
        S.check_features(["x", "z"], targets=["y"], availability_lag={"z": 1.0})


def test_register_persists_before_fitting_and_classifies_test_access(tmp_path, isolated_database_url):
    from ucip.runtime.store import Store

    store = Store(tmp_path, database_url=isolated_database_url)  # earlier accesses to this split would count
    frame = pd.DataFrame({"t": np.arange(40.0), "a": np.sin(np.arange(40.0))})
    pl = _plan()
    sp = P.make_split(pl, frame)
    rec = P.register(store, pl, sp)
    assert store.evaluation_plans.get(rec["id"])["split_digest"] == rec["split_digest"]
    assert P.register(store, pl, sp)["id"] == rec["id"]  # idempotent
    with pytest.raises(InputValidationError, match="different content"):
        P.register(store, pl, {**sp, "outer_test": sp["outer_test"][:-1]})
    a1 = P.record_test_access(store, rec["id"], ["cfg_a", "cfg_b"])
    a2 = P.record_test_access(store, rec["id"], ["cfg_c"])
    assert (a1["purpose"], a2["purpose"]) == ("confirmatory", "exploratory")
    # a second study of the same split (different investigation) is exploratory from its first access
    pl2 = _plan(investigation_id="inv_y")
    rec2 = P.register(store, pl2, P.make_split(pl2, frame))
    assert rec2["id"] != rec["id"] and pl2.split_key() == pl.split_key()
    assert P.record_test_access(store, rec2["id"], ["cfg_d"])["purpose"] == "exploratory"


def test_policy_missing_evidence_blocks_and_numerical_failure_is_not_evaluated():
    ok = {c.name: POL.check(c.name, POL.PASSED) for c in POL.DYNAMICS_V1.checks}
    assert POL.decide(POL.DYNAMICS_V1, ok, skill=0.9)["decision"] == "provisionally_supported"
    missing = {k: v for k, v in ok.items() if k != "ensemble_support"}
    d = POL.decide(POL.DYNAMICS_V1, missing, skill=0.9)
    assert d["decision"] == "inconclusive" and d["blocking"] == [{"name": "ensemble_support", "status": "unavailable"}]
    unavailable = {**ok, "residual_dependence": POL.check("residual_dependence", POL.UNAVAILABLE)}
    assert POL.decide(POL.DYNAMICS_V1, unavailable, skill=0.9)["decision"] == "inconclusive"
    failed = {**ok, "outer_skill": POL.check("outer_skill", POL.FAILED)}
    assert POL.decide(POL.DYNAMICS_V1, failed, skill=-0.2)["decision"] == "contradicted"
    assert POL.decide(POL.DYNAMICS_V1, failed, skill=0.3)["decision"] == "inconclusive"
    advisory = {**ok, "identifiability": POL.check("identifiability", POL.FAILED)}
    assert POL.decide(POL.DYNAMICS_V1, advisory, skill=0.9)["decision"] == "provisionally_supported"
    inap = {**ok, "ensemble_support": POL.check("ensemble_support", POL.INAPPLICABLE, rationale="linear operator")}
    assert POL.decide(POL.DYNAMICS_V1, inap, skill=0.9)["decision"] == "provisionally_supported"
    assert POL.decide(POL.DYNAMICS_V1, {}, skill=None, evaluated=False)["decision"] == "not_evaluated"
    assert POL.threshold_check("outer_r2", None, 0.8, reason="constant target")["status"] == POL.UNAVAILABLE


def test_preprocessing_is_fitted_on_training_rows_only():
    frame = pd.DataFrame({"x": [1.0, 2.0, np.nan, 100.0], "y": [0.0, 1.0, 2.0, 3.0]})
    st = PRE.fit(frame, ["x"], [0, 1, 2], ["impute_mean", "standardize"], allowed_rows=[0, 1, 2])
    assert st["stats"]["x"]["mean"] == 1.5  # row 3 (outlier, test) never seen
    out = PRE.transform(st, frame)
    assert out["x"].iloc[2] == 0.0 and out["x"].iloc[3] == pytest.approx((100 - 1.5) / 0.5)
    with pytest.raises(S.LeakageError):
        PRE.fit(frame, ["x"], [0, 1, 3], ["standardize"], allowed_rows=[0, 1, 2])
    with pytest.raises(ValueError):
        PRE.fit(frame, ["x"], [0], ["log"], allowed_rows=[0])
