"""Nested model search for the discovery pipeline (roadmap M2).

Search and evaluation are separated:

1. An immutable evaluation plan and its split assignment are stored before anything is fitted.
2. Candidate *configurations* (method, library degree, threshold, ...) are fitted on each inner fold's
   training rows and scored on that fold's validation rows. Only outer-training rows are touched.
3. The best configurations (by mean inner score) are *frozen* (config digest, inner scores) and refitted
   on all outer-training rows.
4. The frozen set is evaluated once on the outer test. That access is audited.

Nothing in steps 1-3 reads an outer-test row, so changing outer-test targets cannot change the plan's
split, the selected configurations, the fitted preprocessing or the candidate list.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ucip.core.errors import InputValidationError
from ucip.core.serialization import stable_hash
from ucip.discovery import scoring
from ucip.evaluation import plan as P
from ucip.evaluation import policy as POL
from ucip.evaluation import preprocess as PRE

THRESHOLDS = (0.01, 0.05, 0.2)
MIN_WEAK_ROWS = 60


# ------------------------------------------------------------------ plan
def irregular(times: np.ndarray) -> bool:
    dt = np.diff(np.asarray(times, float))
    return bool(dt.size > 1 and np.std(dt) > 0.05 * np.mean(dt))


def build_plan(doc: dict[str, Any], req, ctx: dict[str, Any]) -> tuple[P.EvaluationPlan, dict[str, Any]]:
    obj, d = ctx["objective"], ctx["d"]
    meta = ctx.get("dataset_meta") or {}
    dataset = {"id": meta.get("id"), "content_hash": meta.get("content_hash") or stable_hash(d.to_dict("list")),
               "version": meta.get("version"), "n_rows": int(len(d)),
               "row_filter": "rows with missing values in the used columns dropped; sorted by time" if obj == "dynamics"
               else "rows with missing values in the used columns dropped"}
    units = {k: str(v) for k, v in (meta.get("units") or {}).items()}
    if obj == "dynamics":
        scheme = "elapsed_time" if irregular(d[ctx["time_column"]].to_numpy(float)) else "rolling_origin"
        split = P.SplitSpec(scheme=scheme, holdout_fraction=req.holdout_fraction, inner_folds=req.inner_folds,
                            gap=req.gap, seed=req.seed)
        families = ["sindy", "weak_sindy", "dmd"]
        plan = P.EvaluationPlan(investigation_id=doc["id"], dataset=dataset, units=units, time_key=ctx["time_column"],
                                objective="dynamics", targets=list(ctx["states"]), allowed_features=[],
                                candidate_families=families,
                                budget={"max_outer_candidates": req.max_outer_candidates, "max_jobs": req.max_jobs},
                                split=split, baseline="persistence (x(t) = x(origin))",
                                metrics=["per-state RMSE (native units)", "normalised RMSE", "per-state R²",
                                         "residual autocorrelation"],
                                tolerances={"distinct_from_alternatives_rel": 0.10},
                                required_checks=[c.name for c in POL.DYNAMICS_V1.checks if c.mandatory],
                                decision_rule=POL.DYNAMICS_V1.id,
                                preprocessing={"policy": "none (raw states; scales from outer-training rows only)",
                                               "steps": []})
    else:
        if req.entity_column:
            split = P.SplitSpec(scheme="grouped", holdout_fraction=req.holdout_fraction, inner_folds=max(2, req.inner_folds),
                                seed=req.seed)
        else:
            just = req.iid_justification or ("no entity or time key was declared, so rows are treated as exchangeable; "
                                             "this is an assumption of the study, not a verified property")
            split = P.SplitSpec(scheme="iid", holdout_fraction=req.holdout_fraction, inner_folds=max(3, req.inner_folds),
                                seed=req.seed, iid_justification=just)
        plan = P.EvaluationPlan(investigation_id=doc["id"], dataset=dataset, units=units, entity_key=req.entity_column,
                                objective="relationship", targets=[ctx["target"]], allowed_features=list(ctx["feats"]),
                                feature_availability_lag=dict(req.feature_availability_lag or {}),
                                target_derived_features=list(req.target_derived_features or []),
                                candidate_families=["symbolic_regression", "linear"],
                                budget={"max_outer_candidates": req.max_outer_candidates, "max_jobs": req.max_jobs},
                                split=split, baseline="training mean", metrics=["RMSE (native units)", "R²"],
                                tolerances={"distinct_from_alternatives_rel": 0.10},
                                required_checks=[c.name for c in POL.RELATIONSHIP_V1.checks if c.mandatory],
                                decision_rule=POL.RELATIONSHIP_V1.id,
                                preprocessing={"policy": "fit on outer-training rows only (inner folds: on their own "
                                                         "training rows)", "steps": list(req.preprocessing)})
    assignment = P.make_split(plan, d)
    return plan, assignment


# ------------------------------------------------------------------ dynamics configs
def dynamics_configs(req, n_rows_min: int) -> list[dict[str, Any]]:
    out = []
    for deg in range(1, req.max_polynomial_degree + 1):
        for thr in THRESHOLDS:
            out.append({"method": "sindy", "degree": deg, "threshold": thr})
    if n_rows_min >= MIN_WEAK_ROWS:
        for deg in range(1, req.max_polynomial_degree + 1):
            for thr in THRESHOLDS:
                out.append({"method": "weak_sindy", "degree": deg, "threshold": thr})
    out.append({"method": "dmd"})
    for c in out:
        c["id"] = config_id(c)
    return out


def config_id(c: dict[str, Any]) -> str:
    return "cfg_" + stable_hash({k: v for k, v in c.items() if k != "id"})[:16]


def config_name(c: dict[str, Any]) -> str:
    if c["method"] == "sindy":
        return f"SINDy degree {c['degree']}, threshold {c['threshold']}"
    if c["method"] == "weak_sindy":
        return f"Weak SINDy degree {c['degree']}, threshold {c['threshold']}"
    if c["method"] == "dmd":
        return "DMD linear modal model"
    if c["method"] == "symbolic_regression":
        return f"Symbolic regression ({c['complexity']} terms)"
    if c["method"] == "ols":
        return "Linear regression (OLS)"
    return c["method"]


def weak_window(n: int) -> int:
    return min(41, (n // 5) | 1)


def fit_dynamics(pipe, doc, stage: str, cfg: dict[str, Any], d, rows: list[int], states: list[str], t: str,
                 noise: tuple[float, int] | None = None) -> dict[str, Any] | None:
    """Fit one configuration on the given rows. Returns a candidate dict or None (job failed/unavailable)."""
    tr = d.iloc[rows]
    X = tr[states].to_numpy(float)
    if noise is not None:
        lvl, seed = noise
        X = X + np.random.default_rng(seed).normal(0, lvl * np.std(X, axis=0), X.shape)
    X, tt = X.tolist(), tr[t].astype(float).tolist()
    m = cfg["method"]
    if m in ("sindy", "weak_sindy"):
        args = {"X": X, "t": tt, "variables": states, "degree": cfg["degree"], "threshold": cfg["threshold"]}
        if m == "weak_sindy":
            args["window"] = weak_window(len(rows))
        res = pipe._call(doc, stage, "scientific_discovery", m, args)
        if not res:
            return None
        c = pipe._candidate_from_sindy(res, config_name(cfg), states, cfg["degree"])
        c.update(threshold=cfg["threshold"], source_job=doc["jobs"][-1], config_id=cfg["id"], config=cfg)
        if m == "weak_sindy":
            c["variant"] = "weak_form"
        return c
    if m == "dmd":
        dt = float(np.median(np.diff(np.asarray(tt, float))))
        return {"name": config_name(cfg), "kind": "linear_operator", "family": "dmd", "equations": None,
                "complexity": len(states) ** 2, "config_id": cfg["id"], "config": cfg,
                "_dmd_fit": {"snapshots": X, "dt": dt, "t_last": tt[-1]}}
    raise ValueError(m)


def simulate_dynamics(pipe, doc, stage: str, cand: dict[str, Any], d, origin: int, eval_rows: list[int],
                      states: list[str], t: str, bound: float) -> tuple[dict[str, list[float]] | None, str | None]:
    times = d[t].to_numpy(float)
    x0 = {s: float(d[s].iloc[origin]) for s in states}
    t_eval = [float(times[origin]), *[float(times[i]) for i in eval_rows]]
    if cand["family"] == "baseline":
        return {s: [x0[s]] * len(eval_rows) for s in states}, None
    if cand["family"] == "dmd":
        fit = cand["_dmd_fit"]
        res = pipe._call(doc, stage, "scientific_discovery", "dmd",
                         {"snapshots": fit["snapshots"], "dt": fit["dt"], "holdout_fraction": 0.0, "backend": "numpy",
                          "forecast_initial_state": [x0[s] for s in states],
                          "forecast_times": [tt - t_eval[0] for tt in t_eval[1:]]})
        if not res or not (res["outputs"].get("forecast") or {}).get("finite"):
            return None, "DMD job failed or produced a non-finite forecast"
        F = np.asarray(res["outputs"]["forecast"]["states"], float)
        if np.max(np.abs(F)) > bound:
            return None, "DMD forecast diverged (exceeded the divergence bound)"
        cand.setdefault("detail", {})["reconstruction_error"] = res["outputs"].get("reconstruction_relative_error")
        cand["detail"]["continuous_eigenvalues"] = res["outputs"].get("continuous_eigenvalues")
        return {s: F[:, j].tolist() for j, s in enumerate(states)}, None
    eqs = cand.get("calibrated_equations") or cand.get("equations")
    if not eqs:
        return None, "no equations"
    res = pipe._call(doc, stage, "numerical", "ode_solve",
                     {"equations": eqs, "initial_conditions": x0, "t_span": [t_eval[0], t_eval[-1]], "t_eval": t_eval,
                      "n_points": len(t_eval), "method": "LSODA", "rtol": 1e-6, "atol": 1e-9, "divergence_bound": bound})
    from ucip.discovery.pipeline import _future_prediction

    return _future_prediction(res, t_eval, states)


def select(configs: list[dict[str, Any]], inner: dict[str, list[float | None]], k: int,
           complexity: dict[str, float]) -> dict[str, Any]:
    """Rank configurations by mean inner score; a config must complete every inner fold to be selectable."""
    rows = []
    for c in configs:
        sc = inner.get(c["id"], [])
        ok = bool(sc) and all(s is not None and np.isfinite(s) for s in sc)
        rows.append({"config_id": c["id"], "name": config_name(c), "inner_scores": sc,
                     "mean_inner_score": float(np.mean(sc)) if ok else None, "complexity": complexity.get(c["id"]),
                     "selectable": ok})
    ranked = sorted([r for r in rows if r["selectable"]], key=lambda r: (r["mean_inner_score"], r["complexity"] or 0))
    frozen = [r["config_id"] for r in ranked[:k]]
    return {"table": rows, "frozen": frozen, "k": k, "rule": "lowest mean inner-validation score; ties by complexity"}


# ------------------------------------------------------------------ relationship
def relationship_fit(pipe, doc, stage: str, d, rows: list[int], feats: list[str], target: str, degree: int,
                     prep_steps: list[str], allowed_rows: list[int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit symbolic regression and OLS on rows; return configs-as-candidates and the fitted preprocessing state."""
    state = PRE.fit(d, feats, rows, prep_steps, allowed_rows=allowed_rows)
    tr = PRE.transform(state, d.iloc[rows])
    out = []
    sr = pipe._call(doc, stage, "scientific_discovery", "symbolic_regression",
                    {"X": tr[feats].to_numpy().tolist(), "y": tr[target].tolist(), "variables": feats, "degree": degree})
    if sr:
        for m in sr["outputs"].get("pareto_front") or []:
            if not m.get("complexity"):
                continue
            cfg = {"method": "symbolic_regression", "complexity": int(m["complexity"]), "degree": degree}
            cfg["id"] = config_id(cfg)
            out.append({"name": config_name(cfg), "kind": "equation", "family": "symbolic_regression",
                        "expression": m.get("expression"), "complexity": m.get("complexity"), "train_error": m.get("train_mse"),
                        "source_job": doc["jobs"][-1], "config_id": cfg["id"], "config": cfg})
    ols = pipe._call(doc, stage, "statistical", "regression",
                     {"X": {f: tr[f].tolist() for f in feats}, "y": tr[target].tolist(), "model": "ols"})
    if ols:
        coef = ols["outputs"].get("coefficients") or {}
        if isinstance(coef, dict):
            est = {k: (v.get("estimate") if isinstance(v, dict) else v) for k, v in coef.items()}
            terms = [f"({float(v):.10g})*{k}" if k not in ("const", "intercept", "Intercept") else f"({float(v):.10g})"
                     for k, v in est.items() if isinstance(v, (int, float))]
            cfg = {"method": "ols"}
            cfg["id"] = config_id(cfg)
            out.append({"name": config_name(cfg), "kind": "equation", "family": "linear", "expression": " + ".join(terms) or "0",
                        "complexity": len(terms), "source_job": doc["jobs"][-1], "config_id": cfg["id"], "config": cfg,
                        "detail": {"r2": ols["outputs"].get("r_squared"), "aic": ols["outputs"].get("aic")}})
    return out, state


def eval_expression(expr: str, feats: list[str], frame) -> np.ndarray:
    from ucip.core.expressions import compile_numeric, parse_expression

    f = compile_numeric(parse_expression(expr, feats), feats)
    return np.broadcast_to(np.asarray(f(*[frame[x].to_numpy(float) for x in feats]), float), (len(frame),)).astype(float)


def rmse(y: np.ndarray, yh: np.ndarray) -> float | None:
    if not np.all(np.isfinite(yh)):
        return None
    return float(np.sqrt(np.mean((y - yh) ** 2)))


def domain_check(eqs: dict[str, str], states: list[str], X: np.ndarray) -> dict[str, Any]:
    """Every equation evaluates to finite values at every observed (training) state."""
    from ucip.core.expressions import compile_numeric, parse_expression

    bad = []
    for s, e in eqs.items():
        try:
            f = compile_numeric(parse_expression(e, states), states)
            with np.errstate(all="ignore"):
                v = np.broadcast_to(np.asarray(f(*[X[:, j] for j in range(X.shape[1])]), float), (X.shape[0],))
            if not np.all(np.isfinite(v)):
                bad.append(s)
        except Exception as exc:
            bad.append(f"{s} ({type(exc).__name__})")
    return POL.check("domain_valid", POL.FAILED if bad else POL.PASSED,
                     rationale=f"non-finite or unevaluable at observed training states: {bad}" if bad
                     else f"finite at all {X.shape[0]} observed training states", evidence={"failing": bad})


def require_outer_split(assign: dict[str, Any]) -> None:
    if not assign["outer_test"]:
        raise InputValidationError("no viable outer test split")


__all__ = ["build_plan", "dynamics_configs", "fit_dynamics", "simulate_dynamics", "select", "relationship_fit",
           "eval_expression", "rmse", "domain_check", "scoring"]
