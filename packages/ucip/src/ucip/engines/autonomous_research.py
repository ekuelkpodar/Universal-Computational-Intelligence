"""Engine 40: Autonomous Research Engine.

The engine holds the *computational* parts of research orchestration that make sense as single jobs:

* ``pattern_oriented_modeling``: multi-pattern filtering + rejection ABC over ODE model parameters;
* ``rank_candidates``: Pareto (error vs complexity) and per-criterion ranking without a fabricated
  composite "confidence";
* ``research_plan``: a deterministic, budgeted analysis plan from a dataset profile and objective
  (uses the algorithm selector).

Multi-step orchestration with roles, budgets, approvals and reports lives in
:mod:`ucip.discovery.research` and is reached through ``POST /api/v1/research``; it submits
engine jobs and cannot be a single job itself.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.discovery.pom import Pattern, Prior, run_pom


class POMInputs(Inputs):
    equations: dict[str, str] = Field(..., description="state -> RHS using parameter names, e.g. {'N': 'r*N*(1-N/K)'}")
    initial_conditions: dict[str, float]
    t_span: tuple[float, float]
    priors: dict[str, Prior] = Field(..., description="parameter -> {'low','high','log'} uniform prior")
    patterns: list[Pattern] = Field(..., min_length=1)
    fixed_parameters: dict[str, float] = {}
    n_samples: int = Field(1000, ge=20, le=50_000)
    n_points: int = Field(400, ge=20, le=10_000)
    accept_quantile: float = Field(0.05, gt=0, le=0.5)


class Candidate(BaseModel):
    name: str
    error: float = Field(..., description="held-out error (lower is better)")
    complexity: float = Field(..., ge=0)
    stability: float | None = Field(None, description="optional: 1 = stable under perturbation, 0 = unstable")
    interpretability: float | None = Field(None, ge=0, le=1)


class RankInputs(Inputs):
    candidates: list[Candidate] = Field(..., min_length=1, max_length=10_000)


class PlanInputs(Inputs):
    profile: dict[str, Any] = Field(..., description="dataset profile (from dataset registry)")
    objective: Literal["explore", "forecast", "classify", "regress", "cluster", "causal", "discover_equations",
                       "network_analysis", "anomaly", "simulate", "optimize", "uncertainty", "complexity", "spatial",
                       "signal"] | None = None
    budget_s: float | None = Field(None, gt=0)


class AutonomousResearchEngine(Engine):
    id = "autonomous_research"
    number = 40
    name = "Autonomous Research Engine"
    description = ("Bounded research orchestration: pattern-oriented modeling with ABC, multi-criteria candidate ranking, "
                   "deterministic research planning; role-based orchestration with budgets and approvals via /api/v1/research.")
    subsystem = "scientific-discovery"
    domains = ["all"]
    primary_packages = ["numpy", "scipy"]
    optional_packages = ["anthropic (optional narrative/hypothesis proposals; external transfer needs approval)"]
    data_modalities = ["equations", "tabular", "time_series"]
    status = ImplementationStatus.PARTIAL
    assumptions = ["Automated research is decision support; humans approve consequential steps and interpret results."]
    limitations = ["No literature retrieval: references are recorded only when supplied by the user.",
                   "Orchestration is rule-based; LLM use is optional, approval-gated and limited to proposing hypotheses.",
                   "ABC uses rejection sampling (no SMC-ABC) and may need many simulations for tight posteriors."]
    planned = ["SMC-ABC", "active-learning experiment selection loop", "literature retrieval connectors (approval-gated)"]
    benchmark = ("POM/ABC on logistic growth N' = r N (1 - N/K) with r=0.8, K=100: the true parameters lie inside the 95% "
                 "ABC posterior intervals; Pareto ranking recovers the known non-dominated set.")

    @algorithm("pattern_oriented_modeling", inputs=POMInputs, long_running=True, deterministic=False,
               capabilities=["pattern_oriented_modeling", "approximate_bayesian_computation", "parameter_inference",
                             "model_filtering"], backend="scipy.integrate.solve_ivp + rejection ABC",
               complexity="O(n_samples * ODE solve)",
               assumptions=["Uniform (or log-uniform) independent priors", "Patterns are informative summary statistics",
                            "Tolerances reflect observation uncertainty"],
               references=["Grimm V. et al. (2005) Pattern-oriented modeling of agent-based complex systems. Science 310:987-991",
                           "Beaumont M.A., Zhang W., Balding D.J. (2002) Approximate Bayesian computation in population genetics. Genetics 162:2025-2035"])
    def pattern_oriented_modeling(self, p: POMInputs, ctx) -> Out:
        """Filter ODE parameterisations by multiple observed patterns; rejection-ABC posterior."""
        res = run_pom(p.equations, p.initial_conditions, p.t_span, p.priors, p.patterns, p.fixed_parameters, p.n_samples,
                      p.n_points, p.accept_quantile, ctx.rng(), progress=ctx.progress, check_cancelled=ctx.check_cancelled)
        samples = np.asarray(res.pop("abc_samples"))
        pom_samples = res.pop("pom_samples")
        res["n_pom_samples_returned"] = len(pom_samples)
        out = Out(res, assumptions=["Posterior is approximate; its accuracy depends on the tolerance and summary statistics"])
        reproduced = res["n_joint_accepted"] > 0
        if not reproduced:
            # rejection ABC keeps the nearest quantile whatever its distance: with no sample inside the tolerances
            # those draws are the closest misses, not a posterior, and must not be reported as credible intervals
            res["abc_posterior_note"] = ("not a posterior: no sample reproduced all patterns within tolerance; these are "
                                         "the nearest-quantile draws, shown only to locate the closest misses")
        for nme, s in (res["abc_posterior"].items() if reproduced else ()):
            out.uncertainty.append(UncertaintyEstimate(quantity=nme, kind="credible_interval", lower=s["q025"], upper=s["q975"],
                                                       level=0.95, source="parameter", method="rejection ABC",
                                                       interpretation="approximate posterior given priors, patterns and tolerances"))
        out.check("simulations_succeeded", res["n_failed_simulations"] < 0.5 * p.n_samples,
                  {"failed": res["n_failed_simulations"]}, severity="warning")
        out.check("some_samples_accepted", res["abc_n_accepted"] > 1, res["abc_n_accepted"])
        out.check("patterns_reproduced", reproduced, {"n_joint_accepted": res["n_joint_accepted"],
                                                      "best_distance": (res.get("best_fit") or {}).get("distance")})
        if res["n_joint_accepted"] == 0:
            out.warnings.append("No parameter set reproduced all patterns within tolerance: the model structure may be "
                                "inadequate, or the tolerances or priors too narrow.")
        names = res["parameter_names"]
        out.visualizations.append(viz.bar("Per-pattern acceptance rate (lower = more constraining)",
                                          list(res["per_pattern_acceptance"]), list(res["per_pattern_acceptance"].values()),
                                          ylabel="acceptance rate"))
        if samples.size and len(names) >= 2:
            out.visualizations.append(viz.scatter(f"ABC posterior samples: {names[0]} vs {names[1]}",
                                                  samples[:, 0].tolist(), samples[:, 1].tolist(), name="accepted",
                                                  xlabel=names[0], ylabel=names[1]))
        elif samples.size:
            out.visualizations.append(viz.histogram(f"ABC posterior: {names[0]}", samples[:, 0].tolist()))
        return out

    @algorithm("rank_candidates", inputs=RankInputs, capabilities=["model_ranking", "pareto_front", "multi_criteria"],
               backend="numpy")
    def rank_candidates(self, p: RankInputs, ctx) -> Out:
        """Pareto front over (error, complexity) and per-criterion ranks; no composite confidence score."""
        c = p.candidates
        err = np.array([x.error for x in c])
        cx = np.array([x.complexity for x in c])
        if not np.all(np.isfinite(err)):
            raise InputValidationError("candidate errors must be finite")
        n = len(c)
        dominated = np.zeros(n, bool)
        for i in range(n):
            dominated[i] = bool(np.any((err <= err[i]) & (cx <= cx[i]) & ((err < err[i]) | (cx < cx[i]))))
        order_err = np.argsort(err, kind="stable")
        order_cx = np.argsort(cx, kind="stable")
        rank_err = np.empty(n, int)
        rank_err[order_err] = np.arange(1, n + 1)
        rank_cx = np.empty(n, int)
        rank_cx[order_cx] = np.arange(1, n + 1)
        rows = [{"name": x.name, "error": x.error, "complexity": x.complexity, "pareto_optimal": not dominated[i],
                 "rank_by_error": int(rank_err[i]), "rank_by_complexity": int(rank_cx[i]), "stability": x.stability,
                 "interpretability": x.interpretability} for i, x in enumerate(c)]
        front = sorted([r for r in rows if r["pareto_optimal"]], key=lambda r: r["complexity"])
        # knee: max distance to the line joining the front's extremes (normalised)
        knee = None
        if len(front) >= 3:
            fe = np.array([r["error"] for r in front])
            fc = np.array([r["complexity"] for r in front], float)
            ne = (fe - fe.min()) / (np.ptp(fe) or 1)
            nc = (fc - fc.min()) / (np.ptp(fc) or 1)
            dx, dy = nc[-1] - nc[0], ne[-1] - ne[0]
            d = np.abs(dx * (ne[0] - ne) - dy * (nc[0] - nc)) / (np.hypot(dx, dy) or 1)
            knee = front[int(np.argmax(d))]["name"]
        elif front:
            knee = front[0]["name"]
        out = Out({"candidates": rows, "pareto_front": [r["name"] for r in front], "knee_candidate": knee,
                   "note": "Criteria are reported separately; the knee is a heuristic suggestion, not a confidence."})
        out.visualizations.append({"kind": "plotly", "title": "Error vs complexity (Pareto front highlighted)", "figure": {
            "data": [{"type": "scatter", "mode": "markers+text", "x": cx.tolist(), "y": err.tolist(),
                      "text": [x.name for x in c], "textposition": "top center", "name": "candidates"},
                     {"type": "scatter", "mode": "lines+markers", "x": [r["complexity"] for r in front],
                      "y": [r["error"] for r in front], "name": "Pareto front"}],
            "layout": {"xaxis": {"title": "complexity"}, "yaxis": {"title": "held-out error"}}}})
        return out

    @algorithm("research_plan", inputs=PlanInputs, capabilities=["research_planning", "algorithm_selection"],
               backend="rule-based selector")
    def research_plan(self, p: PlanInputs, ctx) -> Out:
        """Deterministic analysis plan (recommended engines, preprocessing, validation) from a data profile."""
        from ucip.runtime.selector import recommend

        rec = recommend(p.profile, p.objective, p.budget_s)
        steps = [{"order": i + 1, **r} for i, r in enumerate(rec.get("recommendations", []))]
        out = Out({"objective": p.objective, "steps": steps, "preprocessing": rec.get("preprocessing", []),
                   "validation": rec.get("validation", []), "rejected_alternatives": rec.get("rejected", []),
                   "warnings": rec.get("warnings", [])})
        out.check("has_steps", bool(steps), len(steps), severity="warning")
        return out
