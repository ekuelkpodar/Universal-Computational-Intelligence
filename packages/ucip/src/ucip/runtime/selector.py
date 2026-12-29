"""Transparent, rule-based algorithm selection and recommendation.

Given a dataset profile (from :mod:`ucip.runtime.datasets`) and an objective, deterministic rules
propose engines/algorithms, preprocessing and validation methods, each with a reason; rejected
alternatives are listed with the reason for rejection. Only algorithms that exist in the registry
and are available are recommended. Learned/LLM-assisted selection can be layered on later.
"""

from __future__ import annotations

from typing import Any

from ucip.core.registry import EngineRegistry, get_registry

OBJECTIVES = ["explore", "forecast", "classify", "regress", "cluster", "causal", "discover_equations", "network_analysis",
              "anomaly", "simulate", "optimize", "uncertainty", "complexity", "spatial", "signal"]

# objective -> list of (engine_id, preferred algorithm ids in order, reason)
_RULES: dict[str, list[tuple[str, list[str], str]]] = {
    "explore": [("statistical", ["descriptive", "describe", "correlation"], "summary statistics and correlation structure"),
                ("information_theory", ["mutual_information_ksg", "information_measures"], "nonlinear dependence beyond correlation")],
    "forecast": [("forecasting", ["rolling_origin_evaluation", "backtest", "arima", "ets", "auto_forecast"],
                  "temporal data with a forecasting objective; rolling-origin evaluation against naive baselines"),
                 ("temporal", ["periodicity_detection", "change_point_detection"], "check seasonality and structural breaks first")],
    "classify": [("machine_learning", ["model_selection", "classify", "supervised"], "labelled categorical target")],
    "regress": [("statistical", ["regression"], "interpretable baseline with diagnostics"),
                ("machine_learning", ["model_selection", "regress", "supervised"], "nonlinear alternatives with cross-validation")],
    "cluster": [("machine_learning", ["cluster", "clustering"], "unlabelled structure discovery"),
                ("topological", ["persistent_homology", "mapper"], "shape-based structure robust to metric distortions")],
    "causal": [("causal", ["discovery_pc", "discovery_ges"], "candidate causal structure (not proof)"),
               ("causal", ["identify_effect"], "identification requires an explicit causal graph"),
               ("causal", ["ate", "estimate_ate", "aipw"], "effect estimation after identification")],
    "discover_equations": [("scientific_discovery", ["sindy", "symbolic_regression"], "sparse governing-equation discovery"),
                           ("scientific_discovery", ["dmd"], "linear modal decomposition as a competing model")],
    "network_analysis": [("graph", ["centrality", "communities", "summary", "graph_stats"], "topology, centrality and communities"),
                         ("resilience", ["attack_robustness", "percolation_threshold"], "robustness to failures and attacks"),
                         ("propagation", ["network_epidemic", "independent_cascade"], "spreading dynamics on the observed topology")],
    "anomaly": [("anomaly_detection", ["ensemble_outliers", "multivariate_outliers", "statistical_outliers"], "unsupervised outlier scoring"),
                ("anomaly_detection", ["change_points"], "regime shifts in sequences")],
    "simulate": [("simulation", ["monte_carlo", "ensemble"], "stochastic simulation ensembles"),
                 ("numerical", ["ode_solve"], "deterministic dynamics from equations")],
    "optimize": [("optimization", ["linear_program", "lp", "nonlinear", "minimize"], "solver matched to problem class")],
    "uncertainty": [("uncertainty", ["monte_carlo_propagation", "mc_propagation"], "propagate input uncertainty"),
                    ("sensitivity_analysis", ["sobol"], "attribute output variance to inputs")],
    "complexity": [("complexity_analysis", ["assess_dynamics"], "multiple indicators plus surrogate tests")],
    "spatial": [("spatial", ["spatial_autocorrelation", "getis_ord_gi_star"], "spatial autocorrelation")],
    "signal": [("signal_processing", ["spectrum", "fft", "welch_psd", "psd"], "frequency content")],
}


def _pick(registry: EngineRegistry, engine_id: str, prefs: list[str]) -> tuple[str | None, list[str]]:
    try:
        eng = registry.get(engine_id)
    except Exception:
        return None, []
    algos = {a.id: a for a in eng.list_algorithms()}
    for p in prefs:
        if p in algos and algos[p].available:
            return p, [a for a in algos if a != p][:5]
    for p in prefs:  # fuzzy: any algorithm id containing the preferred token
        for aid, a in algos.items():
            if p in aid and a.available:
                return aid, []
    return None, list(algos)[:5]


def recommend(profile: dict[str, Any] | None, objective: str | None = None, budget_s: float | None = None,
              registry: EngineRegistry | None = None) -> dict[str, Any]:
    reg = registry or get_registry()
    profile = profile or {}
    hints = profile.get("modality_hints", [])
    n = profile.get("n_rows") or profile.get("n_nodes") or 0
    objectives = [objective] if objective else []
    reasons: list[str] = []
    if not objectives:
        if "graph_edge_list" in hints or "n_nodes" in profile:
            objectives.append("network_analysis")
            reasons.append("graph structure detected")
        if "time_series" in hints:
            objectives += ["forecast", "anomaly"]
            reasons.append("temporal column detected")
        if "spatial" in hints:
            objectives.append("spatial")
            reasons.append("coordinates/geometry detected")
        objectives.append("explore")
    recs, rejected = [], []
    for obj in objectives:
        for engine_id, prefs, why in _RULES.get(obj, []):
            alg, _ = _pick(reg, engine_id, prefs)
            if alg is None:
                rejected.append({"engine_id": engine_id, "reason": f"no available algorithm among {prefs} (engine missing or optional backend not installed)"})
                continue
            md = reg.get(engine_id).algorithm_metadata(reg.get(engine_id)._algo(alg))
            recs.append({"objective": obj, "engine_id": engine_id, "algorithm_id": alg, "reason": why,
                         "assumptions": md.assumptions, "status": md.status.value})
    preprocessing, validation, warnings = [], [], []
    miss = [c["name"] for c in profile.get("columns", []) if c.get("missing_frac", 0) > 0]
    if miss:
        preprocessing.append({"step": "handle_missing", "columns": miss,
                              "reason": "missing values present; choose imputation consistent with the missingness mechanism"})
    if any(c.get("outliers_iqr", 0) > 0 for c in profile.get("columns", [])):
        preprocessing.append({"step": "inspect_outliers", "reason": "IQR outliers detected; verify before removal"})
    if profile.get("potential_leakage"):
        warnings += profile["potential_leakage"]
    if "forecast" in objectives:
        validation.append("rolling-origin evaluation with temporal splits; compare against naive and seasonal-naive")
    if {"classify", "regress"} & set(objectives):
        validation.append("k-fold cross-validation on training data plus an untouched test set")
    if "causal" in objectives:
        validation.append("refutation tests (placebo treatment, random common cause, subset) and sensitivity analysis")
    if "discover_equations" in objectives:
        validation.append("held-out trajectory simulation; compare to alternative model classes")
    if n and n < 30:
        warnings.append(f"small sample (n={n}); prefer simple models and report wide uncertainty")
    if budget_s is not None and n > 100_000:
        warnings.append("large dataset relative to budget; consider sampling or distributed execution")
    return {"objectives": objectives, "detection_reasons": reasons, "recommendations": recs, "rejected": rejected,
            "preprocessing": preprocessing, "validation": validation, "warnings": warnings,
            "method": "deterministic rules over dataset profile + registry availability (v1)"}


def plan(candidates: list[dict[str, Any]], memory_budget_mb: float, time_budget_s: float | None = None,
         registry: EngineRegistry | None = None) -> dict[str, Any]:
    """Resource-aware plan: admit candidate runs in the given order while their estimated peak memory fits the
    budget (each run alone) and, when a time budget is given, their summed estimated time fits it.

    Candidates are ``{"engine_id", "algorithm_id", "inputs"}``. Estimates come from each engine's
    ``estimate_resources`` (algorithm-specific ``estimate_<id>`` hooks where defined, otherwise declared defaults).
    A candidate without a time estimate is admitted against memory only and flagged. Nothing is executed here."""
    reg = registry or get_registry()
    admitted, rejected = [], []
    used_s = 0.0
    for i, c in enumerate(candidates):
        try:
            eng = reg.get(c["engine_id"])
            eng._algo(c["algorithm_id"])
        except Exception as exc:  # unknown engine or algorithm
            rejected.append({"index": i, **{k: c.get(k) for k in ("engine_id", "algorithm_id")},
                             "reason": f"unknown: {exc}"})
            continue
        est = eng.estimate_resources(c["algorithm_id"], c.get("inputs"))
        row = {"index": i, "engine_id": c["engine_id"], "algorithm_id": c["algorithm_id"], "memory_mb": est.memory_mb,
               "est_seconds": est.est_seconds, "complexity": est.complexity, "notes": est.notes,
               "estimate_source": ("algorithm hook" if hasattr(eng, f"estimate_{c['algorithm_id']}") and c.get("inputs")
                                   is not None else "declared default")}
        if est.memory_mb > memory_budget_mb:
            rejected.append({**row, "reason": f"estimated {est.memory_mb} MB exceeds the {memory_budget_mb} MB budget"})
            continue
        if time_budget_s is not None and est.est_seconds is not None and used_s + est.est_seconds > time_budget_s:
            rejected.append({**row, "reason": f"time budget: {used_s:.1f} s used + {est.est_seconds:.1f} s > {time_budget_s} s"})
            continue
        if est.est_seconds is not None:
            used_s += est.est_seconds
        elif time_budget_s is not None:
            row["warning"] = "no time estimate: admitted against the memory budget only"
        admitted.append(row)
    return {"admitted": admitted, "rejected": rejected, "memory_budget_mb": memory_budget_mb,
            "time_budget_s": time_budget_s, "estimated_seconds": used_s,
            "method": "greedy admission in the given order using pre-execution resource estimates (v1)"}
