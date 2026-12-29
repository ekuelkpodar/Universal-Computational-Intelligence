"""Immutable evaluation plans.

A plan fixes, before any model is fitted: the dataset revision (content digest), units, keys, objective,
candidate families and budget, the split scheme (folds, gap, horizon, seed), allowed features, the
preprocessing policy, baseline, metrics, tolerances, required checks, decision rule and stopping rule.

``register`` persists the plan *and its split assignment* and returns the stored record. A plan id is
the digest of its content, so a changed plan is a different plan. Re-registering the same content is a
no-op. Outer-test access is audited: the first evaluation of a split is ``confirmatory``. Any later
evaluation of the same dataset split (same data digest, scheme, seed and fractions) by a different
candidate set is ``exploratory`` and says so.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ucip.core.errors import InputValidationError
from ucip.core.schemas import utcnow
from ucip.core.serialization import stable_hash
from ucip.evaluation import splits as S

PLAN_VERSION = "ucip.evaluation-plan/1"


class SplitSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    scheme: Literal["rolling_origin", "elapsed_time", "grouped", "iid"]
    holdout_fraction: float = Field(0.25, ge=0.05, le=0.6)
    inner_folds: int = Field(2, ge=1, le=10)
    inner_fraction: float = Field(0.2, gt=0, le=0.5, description="temporal schemes: share of the training block used "
                                                                    "for inner validation blocks")
    gap: int = Field(0, ge=0, description="rows excluded between training and validation/test (temporal schemes)")
    horizon: int | None = Field(None, ge=1, description="maximum scored steps ahead (temporal); None = whole block")
    seed: int = 0
    iid_justification: str | None = None

    @model_validator(mode="after")
    def _justify(self):
        if self.scheme == "iid" and not (self.iid_justification and len(self.iid_justification) >= 10):
            raise ValueError("an iid split needs an explicit iid_justification (why rows are exchangeable)")
        return self


class EvaluationPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    plan_version: str = PLAN_VERSION
    investigation_id: str
    dataset: dict[str, Any] = Field(..., description="id, content_hash, version, n_rows (after declared row filtering)")
    units: dict[str, str] = {}
    entity_key: str | None = None
    time_key: str | None = None
    objective: Literal["dynamics", "relationship"]
    targets: list[str]
    allowed_features: list[str] = []
    feature_availability_lag: dict[str, float] = {}
    target_derived_features: list[str] = []
    candidate_families: list[str]
    budget: dict[str, int] = Field(default_factory=lambda: {"max_outer_candidates": 4, "max_jobs": 400})
    split: SplitSpec
    preprocessing: dict[str, Any] = Field(default_factory=lambda: {"policy": "fit on outer-training rows only",
                                                                   "steps": []})
    baseline: str
    metrics: list[str]
    tolerances: dict[str, float] = {}
    required_checks: list[str]
    decision_rule: str
    stopping_rule: str = "evaluate the frozen candidate set once on the outer test; no further tuning in this study"

    def digest(self) -> str:
        return stable_hash(self.model_dump(mode="json"))

    def split_key(self) -> str:
        """Identity of the outer split independent of the study: same data and split spec -> same key."""
        return stable_hash({"data": self.dataset.get("content_hash"), "n": self.dataset.get("n_rows"),
                            "split": self.split.model_dump(mode="json"), "targets": self.targets})


def make_split(plan: EvaluationPlan, frame) -> dict[str, Any]:
    sp = plan.split
    if sp.scheme in ("rolling_origin", "elapsed_time"):
        if not plan.time_key:
            raise InputValidationError("temporal split needs a time key")
        out = S.temporal_split(frame[plan.time_key].to_numpy(float), holdout_fraction=sp.holdout_fraction, gap=sp.gap,
                               inner_folds=sp.inner_folds, inner_fraction=sp.inner_fraction,
                               by_time=sp.scheme == "elapsed_time")
        if sp.horizon:
            out["outer_test"] = out["outer_test"][: sp.horizon]
            for f in out["inner"]:
                f["validation"] = f["validation"][: sp.horizon]
    elif sp.scheme == "grouped":
        if not plan.entity_key:
            raise InputValidationError("grouped split needs an entity key")
        out = S.grouped_split(frame[plan.entity_key].tolist(), holdout_fraction=sp.holdout_fraction,
                              inner_folds=sp.inner_folds, seed=sp.seed)
    else:
        out = S.iid_split(len(frame), holdout_fraction=sp.holdout_fraction, inner_folds=sp.inner_folds, seed=sp.seed)
    validate_split(plan, frame, out)
    return out


def validate_split(plan: EvaluationPlan, frame, split: dict[str, Any]) -> dict[str, Any]:
    """Re-check a (stored) split against the frame. Raises LeakageError on overlap or ordering violations."""
    if split.get("n_rows") != len(frame):
        raise S.LeakageError(f"split was made for {split.get('n_rows')} rows, frame has {len(frame)}")
    times = frame[plan.time_key].to_numpy(float) if plan.time_key and plan.split.scheme in ("rolling_origin",
                                                                                             "elapsed_time") else None
    ents = frame[plan.entity_key].tolist() if plan.entity_key else None
    S.check_features(plan.allowed_features, targets=plan.targets, availability_lag=plan.feature_availability_lag,
                     target_derived=plan.target_derived_features)
    return S.assert_disjoint(split, times=times, entities=ents, gap=plan.split.gap)


def register(store, plan: EvaluationPlan, split: dict[str, Any]) -> dict[str, Any]:
    """Persist plan + split assignment (before fitting). Immutable: same id must mean same content."""
    pid = "plan_" + plan.digest()[:24]
    rec = {"id": pid, "kind": "evaluation_plan", "plan": plan.model_dump(mode="json"), "plan_digest": plan.digest(),
           "split_key": plan.split_key(), "split": split, "split_digest": stable_hash(split),
           "created_at": utcnow().isoformat(), "test_access": []}
    prev = store.evaluation_plans.get(pid)
    if prev is not None:
        if prev["plan_digest"] != rec["plan_digest"] or prev["split_digest"] != rec["split_digest"]:
            raise InputValidationError(f"evaluation plan {pid} already exists with different content")
        return prev
    store.evaluation_plans.put(rec, id=pid, kind="evaluation_plan")
    return rec


def record_test_access(store, plan_id: str, candidate_digests: list[str], *, actor: str | None = None) -> dict[str, Any]:
    """Audit one evaluation on the outer test and classify it as confirmatory or exploratory."""
    rec = store.evaluation_plans.get(plan_id)
    if rec is None:
        raise InputValidationError(f"unknown evaluation plan {plan_id}")
    cand = stable_hash(sorted(candidate_digests))
    prior = [r for r in store.evaluation_plans.list(kind="evaluation_plan", limit=10_000)
             if r.get("split_key") == rec["split_key"] for a in r.get("test_access", [])
             if a["candidates_digest"] != cand]
    prior_ids = sorted({r["id"] for r in prior})
    entry = {"at": utcnow().isoformat(), "candidates_digest": cand, "actor": actor,
             "purpose": "exploratory" if prior_ids or rec["test_access"] else "confirmatory",
             "prior_access_by": prior_ids}

    def add(d):
        d["test_access"] = [*d.get("test_access", []), entry]
        return d

    store.evaluation_plans.modify(plan_id, add)
    return entry
