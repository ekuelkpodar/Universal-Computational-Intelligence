"""Versioned promotion policies.

A policy is a list of named checks with thresholds. Each check evaluates to exactly one of
``passed``, ``failed``, ``unavailable`` (the evidence needed was not produced) or ``inapplicable`` (the
check does not apply, with a rationale). Missing evidence is never a pass:

* every mandatory check ``passed`` or ``inapplicable``  -> ``provisionally_supported``;
* a mandatory check ``failed``, with skill <= 0           -> ``contradicted``;
* any other mandatory failure or an ``unavailable`` one  -> ``inconclusive`` (promotion blocked; the
  blocking checks are listed);
* the candidate could not be simulated or evaluated      -> ``not_evaluated`` (a numerical failure is not
  scientific contradiction).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PASSED, FAILED, UNAVAILABLE, INAPPLICABLE = "passed", "failed", "unavailable", "inapplicable"


@dataclass(frozen=True)
class CheckSpec:
    name: str
    mandatory: bool
    description: str
    threshold: float | None = None


@dataclass(frozen=True)
class PromotionPolicy:
    id: str
    task: str
    checks: tuple[CheckSpec, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "task": self.task, "notes": list(self.notes),
                "checks": [{"name": c.name, "mandatory": c.mandatory, "threshold": c.threshold,
                            "description": c.description} for c in self.checks]}


DYNAMICS_V1 = PromotionPolicy(
    id="ucip.promotion.dynamics/1", task="dynamics",
    checks=(
        CheckSpec("simulation_completed", True, "the frozen candidate integrates over the whole outer test window"),
        CheckSpec("outer_skill", True, "skill vs persistence baseline on the outer test", 0.5),
        CheckSpec("outer_r2", True, "mean per-state R² on the outer test", 0.8),
        CheckSpec("residual_dependence", True, "no state has |residual autocorrelation| >= 0.8 at a justified lag "
                                               "(inapplicable where residual RMS < 0.1% of the state's training scale)"),
        CheckSpec("perturbation_stability", True, "refit on training data with 1% noise keeps the same support"),
        CheckSpec("ensemble_support", True, "every term of the candidate appears in >= 60% of block-bootstrap "
                                            "ensemble fits, and no excluded term with a material effect (median "
                                            "contribution >= 2% of the derivative RMS) does", 0.6),
        CheckSpec("domain_valid", True, "every equation evaluates to finite values over the observed state range"),
        CheckSpec("distinct_from_alternatives", True, "no frozen candidate of a different, non-nested form scores "
                                                     "within 10% on the outer test, and no simpler nested form does", 0.10),
        CheckSpec("not_dominated", True, "no frozen candidate scores more than 10% better on the outer test", 0.10),
        CheckSpec("identifiability", False, "calibrated coefficients are locally identifiable (advisory)"),
        CheckSpec("inner_outer_consistency", False, "outer score not more than 3x the inner selection score "
                                                   "(advisory; flags optimistic selection)", 3.0),
    ),
    notes=("Predictive accuracy alone cannot establish causality or mechanism.",
           "Thresholds are screening heuristics, not calibrated error rates; see the calibration study."))

RELATIONSHIP_V1 = PromotionPolicy(
    id="ucip.promotion.relationship/1", task="relationship",
    checks=(
        CheckSpec("outer_skill", True, "skill vs mean baseline on the outer test", 0.5),
        CheckSpec("outer_r2", True, "R² on the outer test", 0.8),
        CheckSpec("domain_valid", True, "the expression evaluates to finite values on the outer test"),
        CheckSpec("distinct_from_alternatives", True, "no frozen candidate of a different, non-nested form scores "
                                                     "within 10%, and no simpler nested form does", 0.10),
        CheckSpec("not_dominated", True, "no frozen candidate scores more than 10% better on the outer test", 0.10),
        CheckSpec("inner_outer_consistency", False, "outer score not more than 3x the inner score (advisory)", 3.0),
    ),
    notes=("A row split assumes exchangeable rows unless an entity or time key is declared.",))

POLICIES = {p.task: p for p in (DYNAMICS_V1, RELATIONSHIP_V1)}
BY_ID = {p.id: p for p in POLICIES.values()}


def check(name: str, status: str, *, value: Any = None, threshold: Any = None, rationale: str = "",
          evidence: Any = None) -> dict[str, Any]:
    assert status in (PASSED, FAILED, UNAVAILABLE, INAPPLICABLE)
    return {"name": name, "status": status, "value": value, "threshold": threshold, "rationale": rationale,
            "evidence": evidence}


def threshold_check(name: str, value: float | None, threshold: float, *, reason: str | None = None,
                    higher_is_better: bool = True, evidence: Any = None) -> dict[str, Any]:
    if value is None:
        return check(name, UNAVAILABLE, threshold=threshold, rationale=reason or "value not computed", evidence=evidence)
    ok = value > threshold if higher_is_better else value < threshold
    return check(name, PASSED if ok else FAILED, value=value, threshold=threshold, evidence=evidence,
                 rationale=f"{value:.4g} {'>' if higher_is_better else '<'} {threshold} required")


def decide(policy: PromotionPolicy, results: dict[str, dict[str, Any]], *, skill: float | None,
           evaluated: bool = True) -> dict[str, Any]:
    """Combine check results under a policy. Unknown or missing mandatory checks block promotion."""
    if not evaluated:
        return {"policy": policy.id, "decision": "not_evaluated", "checks": list(results.values()), "blocking": [],
                "reason": "candidate could not be evaluated on the outer test (numerical failure)"}
    checks, blocking = [], []
    for spec in policy.checks:
        r = results.get(spec.name) or check(spec.name, UNAVAILABLE, rationale="check was not run")
        r = {**r, "mandatory": spec.mandatory}
        checks.append(r)
        if spec.mandatory and r["status"] not in (PASSED, INAPPLICABLE):
            blocking.append({"name": spec.name, "status": r["status"]})
    extra = [r for k, r in results.items() if k not in {c.name for c in policy.checks}]
    if not blocking:
        decision = "provisionally_supported"
    elif any(b["status"] == FAILED for b in blocking) and skill is not None and skill <= 0:
        decision = "contradicted"
    else:
        decision = "inconclusive"
    return {"policy": policy.id, "decision": decision, "checks": checks + extra, "blocking": blocking}
