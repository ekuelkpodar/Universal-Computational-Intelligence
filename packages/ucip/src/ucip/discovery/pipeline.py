"""Universal Scientific Discovery pipeline (10 stages).

Every computational step is an engine job submitted through the JobManager, so each number in the
final report traces back to a job with provenance. Candidate models are *candidates*: hypotheses
are created as ``under_investigation`` and can reach ``provisionally_supported`` only if they pass
held-out validation and beat baselines; nothing is ever marked proven.
"""

from __future__ import annotations

import math
import traceback
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from ucip.core.errors import InputValidationError
from ucip.core.schemas import EngineRequest, new_id, utcnow
from ucip.core.systems import Evidence, Hypothesis
from ucip.discovery import scoring
from ucip.runtime.tasks import supervisor_tag

if TYPE_CHECKING:  # pragma: no cover
    from ucip.runtime.platform import Platform

STAGES = ["question", "profiling", "structure", "patterns", "mechanism", "calibration", "simulation", "validation",
          "comparison", "report"]


MAX_STORED_POINTS = 2000  # per variable, for held-out observations and each candidate's predictions


class InvestigationRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    dataset_id: str | None = None
    data: dict[str, list[float]] | None = Field(None, description="inline columns (alternative to dataset_id)")
    domain: str | None = None
    objective: Literal["auto", "dynamics", "relationship", "structure"] = "auto"
    target_columns: list[str] | None = Field(None, description="dynamics: state variables; relationship: [target]")
    feature_columns: list[str] | None = None
    time_column: str | None = None
    known_constraints: list[str] = []
    existing_hypotheses: list[str] = []
    literature: list[str] = Field([], description="user-supplied references (recorded, not fetched)")
    holdout_fraction: float = Field(0.25, ge=0.1, le=0.5)
    max_polynomial_degree: int = Field(2, ge=1, le=4)
    budget_s: float = Field(600, gt=0, le=86_400)
    seed: int = 0
    state_scales: dict[str, float] | None = Field(
        None, description="dynamics: declared per-state scale (native units) used to aggregate errors across states; "
                          "default: the training-only standard deviation of each state")
    allowed_engines: list[str] | None = Field(
        None, description="restrict the engines this run may use (None = any registered engine); calls to others are "
                          "skipped and logged")


def check_allowed_engines(registry, allowed: list[str] | None) -> None:
    """Reject allow-lists naming engines that are not registered (a typo would silently disable everything)."""
    if allowed is None:
        return
    unknown = sorted(set(allowed) - set(registry.ids()))
    if unknown:
        raise InputValidationError(f"allowed_engines names unknown engines: {unknown}")


class DiscoveryPipeline:
    def __init__(self, platform: Platform) -> None:
        self.p = platform

    # ----------------------------------------------------------------- records
    def create(self, req: InvestigationRequest, owner: str | None = None) -> dict[str, Any]:
        if not req.dataset_id and not req.data:
            raise InputValidationError("provide dataset_id or inline data")
        check_allowed_engines(self.p.registry, req.allowed_engines)
        doc = {"id": new_id("inv"), "kind": "investigation", "status": "queued", "stage": None, "question": req.question,
               "request": req.model_dump(mode="json"), "owner": owner, "dataset_id": req.dataset_id,
               "stages": {s: {"status": "pending"} for s in STAGES}, "jobs": [], "hypothesis_ids": [], "candidates": [],
               "scoring_policy": scoring.SCORING_POLICY, "scoring_policy_detail": scoring.POLICY_2}
        self.p.store.research_projects.put(doc, kind="investigation")
        return doc

    def _save(self, doc: dict[str, Any]) -> None:
        self.p.store.research_projects.put(doc, kind="investigation")

    def _call(self, doc: dict[str, Any], stage: str, engine_id: str, algorithm_id: str, inputs: dict[str, Any],
              seed: int = 0, timeout_s: float = 300) -> dict[str, Any] | None:
        """Run an engine job; record it in the stage log. Returns the result dict or None if unavailable/failed."""
        log = doc["stages"][stage].setdefault("calls", [])
        allowed = (doc.get("request") or {}).get("allowed_engines")
        if allowed is not None and engine_id not in allowed:
            log.append({"engine": engine_id, "algorithm": algorithm_id, "status": "not_allowed",
                        "reason": "engine not in this run's allowed_engines"})
            return None
        try:
            eng = self.p.registry.get(engine_id)
            md = eng.algorithm_metadata(eng._algo(algorithm_id))
            if not md.available:
                log.append({"engine": engine_id, "algorithm": algorithm_id, "status": "unavailable", "missing": md.missing})
                return None
        except Exception as exc:
            log.append({"engine": engine_id, "algorithm": algorithm_id, "status": "unavailable", "error": str(exc)})
            return None
        job = self.p.jobs.run_sync(EngineRequest(engine_id=engine_id, algorithm_id=algorithm_id, inputs=inputs, seed=seed,
                                                 timeout_s=timeout_s), owner=doc.get("owner"), parent=doc["id"])
        doc["jobs"].append(job["id"])
        entry = {"engine": engine_id, "algorithm": algorithm_id, "job_id": job["id"], "status": job["status"]}
        if job["status"] != "succeeded":
            entry["error"] = (job.get("error") or "")[:500]
            log.append(entry)
            return None
        res = job["result"]
        entry["validation"] = res.get("validation", {}).get("state")
        log.append(entry)
        return res

    # --------------------------------------------------------------- execution
    def run(self, inv_id: str) -> dict[str, Any]:
        doc = self.p.store.research_projects.get(inv_id)
        if doc is None:
            raise InputValidationError(f"unknown investigation {inv_id}")
        req = InvestigationRequest.model_validate(doc["request"])
        doc["status"], doc["started_at"] = "running", utcnow().isoformat()
        doc["supervisor"] = supervisor_tag()
        self._save(doc)
        ctx: dict[str, Any] = {}
        try:
            for stage in STAGES:
                doc["stage"] = stage
                doc["stages"][stage]["status"] = "running"
                self._save(doc)
                summary = getattr(self, f"_stage_{stage}")(doc, req, ctx)
                doc["stages"][stage].update(status="completed", summary=summary)
                self._save(doc)
            doc["status"] = "succeeded"
        except Exception as exc:
            doc["status"] = "failed"
            doc["error"] = f"{type(exc).__name__}: {exc}"
            doc["stages"][doc["stage"]]["status"] = "failed"
            doc["traceback"] = traceback.format_exc()[-4000:]
        doc["ended_at"] = utcnow().isoformat()
        self._save(doc)
        return doc

    # ------------------------------------------------------------------ stages
    def _stage_question(self, doc, req: InvestigationRequest, ctx) -> dict[str, Any]:
        if req.dataset_id:
            ds = self.p.datasets.get(req.dataset_id)
            df = self.p.datasets.load_frame(req.dataset_id)
            ctx["dataset_meta"] = {k: ds.get(k) for k in ("id", "name", "source", "license", "content_hash", "version", "units")}
        else:
            import pandas as pd

            df = pd.DataFrame(req.data)
            ctx["dataset_meta"] = {"id": None, "name": "inline data", "license": "user-supplied"}
        ctx["df"] = df
        numeric = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
        objective = req.objective
        if objective == "auto":
            if req.time_column or any(str(c).lower() in ("t", "time") for c in df.columns):
                objective = "dynamics"
            elif req.target_columns:
                objective = "relationship"
            else:
                objective = "structure"
        tcol = req.time_column or next((c for c in df.columns if str(c).lower() in ("t", "time")), None)
        ctx.update(objective=objective, time_column=tcol, numeric=numeric)
        return {"question": req.question, "objective": objective, "time_column": tcol, "domain": req.domain,
                "constraints": req.known_constraints, "existing_hypotheses": req.existing_hypotheses,
                "literature": req.literature, "budget_s": req.budget_s,
                "note": "Literature is recorded as provided; UCIP does not fetch or summarize publications in this pipeline."}

    def _stage_profiling(self, doc, req, ctx) -> dict[str, Any]:
        from ucip.runtime.datasets import profile_dataframe

        df = ctx["df"]
        prof = profile_dataframe(df)
        ctx["profile"] = prof
        cols = {c: df[c].dropna().astype(float).tolist() for c in ctx["numeric"]}
        desc = self._call(doc, "profiling", "statistical", "descriptive", {"data": cols}) if cols else None
        miss = self._call(doc, "profiling", "statistical", "missing_data", {"data": {c: df[c].astype(float).where(df[c].notna(), None).tolist()
                                                                                     for c in ctx["numeric"]}}) if cols else None
        return {"n_rows": prof["n_rows"], "n_columns": prof["n_columns"], "completeness": prof["completeness"],
                "duplicate_rows": prof["duplicate_rows"], "leakage_warnings": prof["potential_leakage"],
                "outliers": {c["name"]: c.get("outliers_iqr") for c in prof["columns"] if c.get("outliers_iqr")},
                "noise_ratio": {c["name"]: c.get("noise_ratio") for c in prof["columns"] if c.get("noise_ratio") is not None},
                "descriptive_job": bool(desc), "missing_data_job": bool(miss)}

    def _stage_structure(self, doc, req, ctx) -> dict[str, Any]:
        df = ctx["df"]
        vars_ = [c for c in ctx["numeric"] if c != ctx["time_column"]]
        out: dict[str, Any] = {"variables": vars_}
        if len(vars_) >= 2:
            clean = df[vars_].dropna()
            corr = self._call(doc, "structure", "statistical", "correlation", {"data": {c: clean[c].tolist() for c in vars_}})
            if corr:
                out["correlation"] = corr["outputs"].get("matrix") or corr["outputs"]
            pca = self._call(doc, "structure", "machine_learning", "dimensionality_reduction",
                             {"X": clean.to_numpy().tolist(), "feature_names": vars_, "method": "pca", "n_components": min(len(vars_), 5)})
            if pca:
                ev = pca["outputs"].get("explained_variance_ratio")
                out["pca_explained_variance_ratio"] = ev
                if ev:
                    cum = np.cumsum(ev)
                    out["latent_dimension_estimate_90pct"] = int(np.searchsorted(cum, 0.9) + 1)
        return out

    def _stage_patterns(self, doc, req, ctx) -> dict[str, Any]:
        df, t = ctx["df"], ctx["time_column"]
        out: dict[str, Any] = {}
        vars_ = [c for c in ctx["numeric"] if c != t][:6]
        for v in vars_:
            series = df[v].dropna().astype(float).tolist()
            if len(series) < 20:
                continue
            res = self._call(doc, "patterns", "anomaly_detection", "statistical_outliers",
                             {"data": series, "method": "modified_zscore"})
            if res:
                out.setdefault("anomalies", {})[v] = res["outputs"].get("n_anomalies")
            if t:
                fs = 1.0 / float(np.median(np.diff(df[t].astype(float)))) if len(df) > 2 else 1.0
                spec = self._call(doc, "patterns", "signal_processing", "spectrum", {"signal": series, "sampling_rate": fs})
                if spec:
                    out.setdefault("dominant_frequency", {})[v] = spec["outputs"].get("dominant_frequency")
        out["note"] = "Pattern indicators are descriptive; none alone establishes periodicity, chaos or a regime shift."
        return out

    # --- mechanism discovery ---------------------------------------------------
    def _split(self, n: int, frac: float) -> int:
        return max(5, int(round(n * (1 - frac))))

    def _stage_mechanism(self, doc, req, ctx) -> dict[str, Any]:
        df, obj = ctx["df"], ctx["objective"]
        cands: list[dict[str, Any]] = []
        if obj == "dynamics":
            t = ctx["time_column"]
            if t is None:
                raise InputValidationError("dynamics objective needs a time column")
            states = req.target_columns or [c for c in ctx["numeric"] if c != t]
            raw = df[[t, *states]]
            d = raw.dropna().sort_values(t, kind="mergesort")
            vals = d[[t, *states]].to_numpy(float)
            if not np.all(np.isfinite(vals)):
                raise InputValidationError("dynamics data contain infinite values")
            n_train = self._split(len(d), req.holdout_fraction)
            split = scoring.forecast_split(d[t].to_numpy(float), n_train)  # ordering, duplicates, enough future points
            ctx.update(states=states, d=d, n_train=n_train, split=split,
                       data_preparation={"rows": int(len(raw)), "rows_with_missing_values_dropped": int(len(raw) - len(d)),
                                         "sorted_by": t, "n_train": n_train, "n_future": len(split.future)})
            tr = d.iloc[:n_train]
            X, tt = tr[states].to_numpy().tolist(), tr[t].tolist()
            seen: set[str] = set()
            for deg in range(1, req.max_polynomial_degree + 1):
                for thr in (0.01, 0.05, 0.2):
                    res = self._call(doc, "mechanism", "scientific_discovery", "sindy",
                                     {"X": X, "t": tt, "variables": states, "degree": deg, "threshold": thr})
                    if not res:
                        continue
                    c = self._candidate_from_sindy(res, f"SINDy degree {deg}, threshold {thr}", states, deg)
                    c["threshold"], c["source_job"] = thr, doc["jobs"][-1]
                    key = repr(sorted(c["equations"].items()))
                    if c["complexity"] and key not in seen:
                        seen.add(key)
                        cands.append(c)
            # weak-form SINDy needs no pointwise derivatives, so it is the more robust variant on noisy data
            window = min(41, (n_train // 5) | 1)
            if n_train >= 60 and window >= 7:
                for deg in range(1, req.max_polynomial_degree + 1):
                    for thr in (0.01, 0.05, 0.2):
                        res = self._call(doc, "mechanism", "scientific_discovery", "weak_sindy",
                                         {"X": X, "t": tt, "variables": states, "degree": deg, "threshold": thr,
                                          "window": window})
                        if not res:
                            continue
                        c = self._candidate_from_sindy(res, f"Weak SINDy degree {deg}, threshold {thr}", states, deg)
                        c["threshold"], c["source_job"], c["variant"] = thr, doc["jobs"][-1], "weak_form"
                        key = repr(sorted(c["equations"].items()))
                        if c["complexity"] and key not in seen:
                            seen.add(key)
                            cands.append(c)
            dt = float(np.median(np.diff(np.asarray(tt, float))))
            dmd = self._call(doc, "mechanism", "scientific_discovery", "dmd", {"snapshots": X, "dt": dt})
            if dmd:
                cands.append({"name": "DMD linear modal model", "kind": "linear_operator", "family": "dmd",
                              "equations": None, "complexity": len(states) ** 2, "source_job": doc["jobs"][-1],
                              "detail": {"reconstruction_error": dmd["outputs"].get("reconstruction_relative_error"),
                                         **{k: dmd["outputs"].get(k) for k in ("continuous_eigenvalues", "growth_rates", "frequencies")}}})
            cands.append({"name": "Persistence baseline (x(t+dt) = x(t))", "kind": "baseline", "family": "baseline",
                          "equations": {s: "0" for s in states}, "complexity": 0})
        elif obj == "relationship":
            target = (req.target_columns or [ctx["numeric"][-1]])[0]
            feats = req.feature_columns or [c for c in ctx["numeric"] if c != target and c != ctx["time_column"]]
            d = df[[*feats, target]].dropna()
            rng = np.random.default_rng(req.seed)
            idx = rng.permutation(len(d))
            n_train = self._split(len(d), req.holdout_fraction)
            ctx.update(target=target, feats=feats, d=d, train_idx=idx[:n_train], test_idx=idx[n_train:])
            tr = d.iloc[idx[:n_train]]
            sr = self._call(doc, "mechanism", "scientific_discovery", "symbolic_regression",
                            {"X": tr[feats].to_numpy().tolist(), "y": tr[target].tolist(), "variables": feats,
                             "degree": req.max_polynomial_degree})
            if sr:
                for m in (sr["outputs"].get("pareto_front") or [])[:6]:
                    if not m.get("complexity"):
                        continue  # the constant model duplicates the mean baseline
                    cands.append({"name": f"Symbolic regression ({m.get('complexity')} terms)", "kind": "equation",
                                  "family": "symbolic_regression", "expression": m.get("expression"),
                                  "complexity": m.get("complexity"), "train_error": m.get("train_mse"),
                                  "source_job": doc["jobs"][-1]})
            ols = self._call(doc, "mechanism", "statistical", "regression",
                             {"X": {f: tr[f].tolist() for f in feats}, "y": tr[target].tolist(), "model": "ols"})
            if ols:
                coef = ols["outputs"].get("coefficients") or {}
                if isinstance(coef, dict):
                    est = {k: (v.get("estimate") if isinstance(v, dict) else v) for k, v in coef.items()}
                    terms = [f"({float(v):.10g})*{k}" if k not in ("const", "intercept", "Intercept") else f"({float(v):.10g})"
                             for k, v in est.items() if isinstance(v, (int, float))]
                    cands.append({"name": "Linear regression (OLS)", "kind": "equation", "family": "linear",
                                  "expression": " + ".join(terms) or "0", "complexity": len(terms), "source_job": doc["jobs"][-1],
                                  "detail": {"r2": ols["outputs"].get("r_squared"), "aic": ols["outputs"].get("aic")}})
            cands.append({"name": "Mean baseline", "kind": "baseline", "family": "baseline",
                          "expression": f"{float(tr[target].mean()):.6g}", "complexity": 0})
        else:
            vars_ = [c for c in ctx["numeric"]]
            if len(vars_) >= 2:
                cl = self._call(doc, "mechanism", "machine_learning", "clustering",
                                {"X": df[vars_].dropna().to_numpy().tolist(), "method": "kmeans", "n_clusters": 3})
                if cl:
                    cands.append({"name": "k-means cluster structure", "kind": "structure", "family": "clustering",
                                  "complexity": 3, "detail": {"silhouette": cl["outputs"].get("silhouette")}})
        ctx["candidates"] = cands
        return {"n_candidates": len(cands), "families": sorted({c["family"] for c in cands})}

    @staticmethod
    def _candidate_from_sindy(res: dict[str, Any], name: str, states: list[str], deg: int) -> dict[str, Any]:
        o = res["outputs"]
        eqs = o.get("equations") or {}
        if isinstance(eqs, list):
            eqs = dict(zip(states, eqs, strict=False))
        clean = {}
        for s in states:
            e = str(eqs.get(s, "0"))
            if "=" in e:
                e = e.split("=", 1)[1]
            clean[s] = e.strip() or "0"
        n_terms = o.get("n_active_terms")
        if n_terms is None:
            n_terms = sum(len(_support(e)) for e in clean.values() if e != "0")
        return {"name": name, "kind": "ode", "family": "sindy", "degree": deg, "equations": clean, "complexity": n_terms,
                "latex": o.get("latex"), "detail": {"engine_validation": o.get("validation"), "strong_model": o.get("strong_model")}}

    def _stage_calibration(self, doc, req, ctx) -> dict[str, Any]:
        """Refine ODE candidate coefficients by trajectory least squares (Inverse Problems engine)."""
        if ctx["objective"] != "dynamics":
            return {"note": "coefficients were estimated during mechanism discovery (least squares)"}
        d, t, states, n_train = ctx["d"], ctx["time_column"], ctx["states"], ctx["n_train"]
        tr = d.iloc[:n_train]
        refined = 0
        for c in ctx["candidates"]:
            if c["family"] != "sindy" or not c.get("equations"):
                continue
            from ucip.discovery.parametrize import parametrize_equations

            peqs, p0 = parametrize_equations(c["equations"], states)
            if not p0 or len(p0) > 30:
                continue
            res = self._call(doc, "calibration", "inverse_problems", "ode_parameter_estimation",
                             {"equations": peqs, "state_vars": states, "t": tr[t].astype(float).tolist(),
                              "observations": {s: tr[s].astype(float).tolist() for s in states},
                              "parameters": {k: {"initial": v} for k, v in p0.items()},
                              "initial_state": {s: float(tr[s].iloc[0]) for s in states},
                              "n_starts": 2, "profile_likelihood": False}, timeout_s=600)
            if res and res["outputs"].get("estimates"):
                from ucip.discovery.parametrize import substitute

                est = res["outputs"]["estimates"]
                est = {k: (v.get("estimate") if isinstance(v, dict) else v) for k, v in est.items()}
                c["calibrated_equations"] = substitute(peqs, est)
                c["calibration"] = {"standard_errors": res["outputs"].get("standard_errors"),
                                    "identifiability": res["outputs"].get("identifiability"),
                                    "ssr": res["outputs"].get("ssr"), "source_job": doc["jobs"][-1]}
                refined += 1
        return {"calibrated_candidates": refined,
                "method": "trajectory least squares (inverse_problems.ode_parameter_estimation) initialised at SINDy coefficients"}

    def _stage_simulation(self, doc, req, ctx) -> dict[str, Any]:
        if ctx["objective"] != "dynamics":
            return {"note": "static relationship candidates evaluated directly on held-out data"}
        d, t, states, n_train = ctx["d"], ctx["time_column"], ctx["states"], ctx["n_train"]
        split = ctx.get("split") or scoring.forecast_split(d[t].to_numpy(float), n_train)
        ctx["split"] = split
        solver_times = split.solver_times
        origin_state = {s: float(d[s].iloc[split.origin]) for s in states}
        # The training endpoint is the initial condition: recorded as origin metadata, never scored.
        ctx["forecast_origin"] = {"index": split.origin, "time": split.origin_time, "state": origin_state,
                                  "role": "initial condition (training endpoint); not a held-out observation"}
        ctx["test_times"] = split.future_times
        nf = len(split.future)
        sims = 0
        for c in ctx["candidates"]:
            eqs = c.get("calibrated_equations") or c.get("equations")
            if c["family"] == "baseline":
                c["prediction"] = {s: [origin_state[s]] * nf for s in states}
                continue
            if not eqs:
                continue
            res = self._call(doc, "simulation", "numerical", "ode_solve",
                             {"equations": eqs, "initial_conditions": origin_state,
                              "t_span": [solver_times[0], solver_times[-1]], "t_eval": solver_times,
                              "n_points": len(solver_times), "method": "LSODA", "rtol": 1e-6, "atol": 1e-9,
                              "divergence_bound": _divergence_bound(d, states)})
            pred, reason = _future_prediction(res, solver_times, states)
            if pred is not None:
                c["prediction"] = pred
                sims += 1
            else:
                c["simulation_failed"] = True
                c["simulation_failure"] = reason
        return {"simulated_candidates": sims, "forecast_origin": ctx["forecast_origin"],
                "horizon": [ctx["test_times"][0], ctx["test_times"][-1]], "n_test_points": nf,
                "failed": [{"candidate": c["name"], "reason": c["simulation_failure"]} for c in ctx["candidates"]
                           if c.get("simulation_failed")]}

    def _stage_validation(self, doc, req, ctx) -> dict[str, Any]:
        from ucip.core.expressions import compile_numeric, parse_expression

        obj = ctx["objective"]
        ctx["scoring_policy"] = scoring.SCORING_POLICY
        results = []
        for c in ctx["candidates"]:
            v: dict[str, Any] = {"name": c["name"], "family": c["family"], "complexity": c.get("complexity")}
            if obj == "dynamics" and "prediction" in c:
                observed, scales = self._future_observations(ctx, req)
                v.update(scoring.score_dynamics(observed, c["prediction"], scales))
            elif obj == "dynamics" and c.get("simulation_failed"):
                v.update(status="solver_failed", reason=c.get("simulation_failure"), scoring_policy=scoring.SCORING_POLICY,
                         note="numerical failure of the forward simulation; not evidence for or against the model")
            elif obj == "relationship" and c.get("expression"):
                d, feats, target = ctx["d"], ctx["feats"], ctx["target"]
                te = d.iloc[ctx["test_idx"]]
                try:
                    f = compile_numeric(parse_expression(c["expression"], feats), feats)
                    yh = np.broadcast_to(np.asarray(f(*[te[x].to_numpy(float) for x in feats]), float), (len(te),))
                    y = te[target].to_numpy(float)
                    c["prediction"] = {target: yh.tolist()}
                    r2, r2_reason = scoring.r2_score(y, yh)
                    rmse = float(np.sqrt(np.mean((y - yh) ** 2)))
                    v.update(holdout_rmse=rmse, holdout_r2=r2, holdout_r2_reason=r2_reason, n_scored=int(len(y)),
                             ranking_metric="holdout_rmse", ranking_score=rmse, scoring_policy=scoring.SCORING_POLICY,
                             residual_dependence={"status": "inapplicable",
                                                  "reason": "iid_row_split: rows are scored in random order"})
                except Exception as exc:
                    v["error"] = f"could not evaluate candidate: {exc}"
            elif c["kind"] == "linear_operator":
                v["note"] = "DMD evaluated by reconstruction error only (not simulated forward)"
                v["reconstruction_error"] = (c.get("detail") or {}).get("reconstruction_error")
            c["validation"] = v
            results.append(v)
        base = next((r for r in results if r["family"] == "baseline" and r.get("ranking_score") is not None), None)
        for r in results:
            if r is base or r.get("ranking_score") is None:
                continue
            r["skill_vs_baseline"], r["skill_reason"] = scoring.skill(r["ranking_score"], base["ranking_score"] if base else None)
            if base and r.get("per_state"):
                r["skill_per_state"] = scoring.per_state_skill(r, base)
        # robustness: refit every promising SINDy candidate on data with 1% added noise and compare model support
        robust = []
        if obj == "dynamics":
            d, t, states, n_train = ctx["d"], ctx["time_column"], ctx["states"], ctx["n_train"]
            tr = d.iloc[:n_train]
            rng = np.random.default_rng(req.seed + 1)
            Xn = tr[states].to_numpy(float)
            Xn = (Xn + rng.normal(0, 0.01 * np.std(Xn, axis=0), Xn.shape)).tolist()
            promising = [c for c in ctx["candidates"] if c["family"] == "sindy"
                         and (c.get("validation", {}).get("skill_vs_baseline") or 0) > 0.5]
            for c in sorted(promising, key=lambda c: c["validation"]["ranking_score"])[:6]:
                weak = c.get("variant") == "weak_form"
                args = {"X": Xn, "t": tr[t].tolist(), "variables": states, "degree": c["degree"],
                        "threshold": c.get("threshold", 0.05)}
                if weak:
                    args["window"] = min(41, (len(Xn) // 5) | 1)
                res = self._call(doc, "validation", "scientific_discovery", "weak_sindy" if weak else "sindy", args)
                if res:
                    alt = self._candidate_from_sindy(res, "perturbed", states, c["degree"])
                    same = all(_support(alt["equations"][s]) == _support(c["equations"][s]) for s in states)
                    c["validation"]["robust_to_1pct_noise"] = same
                    robust.append({"candidate": c["name"], "same_support": same})
        ctx["validation"] = results
        return {"results": results, "baseline": base["name"] if base else None,
                "robustness": {"perturbation": "1% Gaussian noise added to training data", "checks": robust},
                "scoring_policy": scoring.SCORING_POLICY,
                "criteria": ["held-out error on strictly future points (dynamics) or a random row split (relationship), "
                             "never used in fitting", "skill vs baseline",
                             "residual autocorrelation |rho| < 0.8 per state at every justified lag, either sign",
                             "complexity (number of terms)", "support stability under perturbation"]}

    def _stage_comparison(self, doc, req, ctx) -> dict[str, Any]:
        ranked = sorted([c for c in ctx["candidates"] if c.get("validation", {}).get("ranking_score") is not None],
                        key=lambda c: (c["validation"]["ranking_score"], c.get("complexity") or 0))
        hyps = []
        for c in ranked:
            if c["family"] == "baseline":
                continue
            v = c["validation"]
            form = c.get("expression") or "; ".join(f"d{s}/dt = {e}" for s, e in (c.get("calibrated_equations") or c.get("equations") or {}).items())
            h = Hypothesis(statement=f"The observed system is described by the candidate model '{c['name']}': {form}",
                           research_question=req.question, domain=req.domain, mathematical_form=form, mechanism=c["family"],
                           assumptions=["Candidate drawn from a restricted function library; true mechanism may lie outside it",
                                        "Observations are representative of the regime of interest"],
                           falsification_criteria=["Held-out error not better than baseline",
                                                   "Prediction fails on independently collected data or new initial conditions",
                                                   "Coefficients unstable under small perturbations of the data"],
                           status="under_investigation", origin="algorithm",
                           related_datasets=[req.dataset_id] if req.dataset_id else [])
            rec = self.p.hypotheses.create(h, owner=doc.get("owner"))
            skill = v.get("skill_vs_baseline")
            dep = (v.get("residual_dependence") or {}).get("status")
            good = scoring.meets_support_criteria(v)  # a missing diagnostic is not a pass
            ev = Evidence(kind="supporting" if good else ("contradicting" if skill is not None and skill <= 0 else "inconclusive"),
                          description=f"Held-out {v['ranking_metric']}={v['ranking_score']:.4g} on {v.get('n_scored')} "
                                      f"points, R²={_fmt(v.get('holdout_r2'))}, skill vs baseline={_fmt(skill)}, "
                                      f"residual dependence {dep}, complexity={c.get('complexity')} "
                                      f"[scoring policy {scoring.SCORING_POLICY}]",
                          metric=v["ranking_metric"], value=v["ranking_score"], quality="moderate",
                          source=f"investigation:{doc['id']}", execution_id=c.get("source_job"))
            self.p.hypotheses.add_evidence(rec["id"], ev)
            if dep == "failed":
                rd = v["residual_dependence"]
                worst = {s: (v["per_state"][s]["residual_dependence"].get("max_abs_lag"),
                             v["per_state"][s]["residual_dependence"].get("sign")) for s in rd["failing_states"]}
                self.p.hypotheses.add_evidence(rec["id"], Evidence(kind="contradicting", quality="moderate", source=f"investigation:{doc['id']}",
                                                                   description="Residuals strongly autocorrelated (|rho| >= 0.8) "
                                                                               f"in {worst} (state: (lag, sign)): systematic "
                                                                               "structure is left unexplained"))
            if v.get("robust_to_1pct_noise") is False:
                self.p.hypotheses.add_evidence(rec["id"], Evidence(kind="contradicting", quality="moderate", source=f"investigation:{doc['id']}",
                                                                   description="Model support changed when 1% noise was added (unstable)"))
            new_status = scoring.status_under_policy(v)
            self.p.hypotheses.set_status(rec["id"], new_status, "automated held-out validation in discovery pipeline")
            c["hypothesis_id"] = rec["id"]
            c["status"] = new_status
            hyps.append(rec["id"])
            if new_status == "provisionally_supported":
                self.p.models.register({"name": f"{req.question[:60]} :: {c['name']}", "kind": "symbolic_equation" if c.get("expression") else "mathematical",
                                        "representation": {"equations": c.get("calibrated_equations") or c.get("equations"),
                                                           "expression": c.get("expression")},
                                        "calibration_dataset": req.dataset_id,
                                        "metrics": {**{k: v[k] for k in ("holdout_rmse", "holdout_nrmse", "holdout_r2")
                                                       if v.get(k) is not None}},
                                        "validation": v, "assumptions": h.assumptions, "source_execution": c.get("source_job"),
                                        "limitations": ["Validated only on a held-out split of one dataset; needs independent replication"],
                                        "intended_use": "Research hypothesis; not for operational decisions"}, owner=doc.get("owner"))
        doc["hypothesis_ids"] = hyps
        holdout, keep = self._holdout_record(ctx)
        if holdout is not None:
            holdout["evidence"] = self._store_full_evidence(doc, ctx)
        doc["holdout"] = holdout
        doc["forecast_origin"] = ctx.get("forecast_origin")
        doc["data_preparation"] = ctx.get("data_preparation")
        doc["candidates"] = [{**{k: c.get(k) for k in ("name", "family", "kind", "equations", "calibrated_equations", "expression",
                                                        "complexity", "validation", "status", "hypothesis_id", "latex",
                                                        "variant")},
                              "holdout_prediction": ({v: [c["prediction"][v][i] for i in keep] for v in c["prediction"]}
                                                     if c.get("prediction") and keep is not None else None)}
                             for c in ctx["candidates"]]
        table = [{"rank": i + 1, "name": c["name"], "ranking_metric": c["validation"]["ranking_metric"],
                  "ranking_score": c["validation"]["ranking_score"], "holdout_rmse": c["validation"].get("holdout_rmse"),
                  "holdout_nrmse": c["validation"].get("holdout_nrmse"), "holdout_r2": c["validation"].get("holdout_r2"),
                  "residual_dependence": (c["validation"].get("residual_dependence") or {}).get("status"), "skill_vs_baseline": c["validation"].get("skill_vs_baseline"),
                  "complexity": c.get("complexity"), "status": c.get("status", "baseline")} for i, c in enumerate(ranked)]
        ctx["ranking"] = table
        return {"ranking": table, "hypotheses": hyps, "scoring_policy": scoring.SCORING_POLICY,
                "note": "Criteria are reported separately (predictive skill, complexity, stability); no single confidence percentage is computed."}

    @staticmethod
    def _holdout_record(ctx: dict[str, Any], max_points: int | None = None) -> tuple[dict[str, Any] | None, list[int] | None]:
        """The held-out observations every candidate was scored on, and which points are stored.

        Predictions are stored at the same (uniformly downsampled) indices, so the record shows exactly
        what validation compared, without re-simulating.
        """
        max_points = MAX_STORED_POINTS if max_points is None else max_points
        d = ctx.get("d")
        if d is None:
            return None, None
        if ctx.get("objective") == "dynamics" and ctx.get("test_times") is not None:
            te = d.iloc[list(ctx["split"].future)]  # the same future index set the candidates were scored on
            x, x_label, variables = list(ctx["test_times"]), ctx["time_column"], ctx["states"]
        elif ctx.get("objective") == "relationship" and ctx.get("test_idx") is not None:
            te = d.iloc[ctx["test_idx"]]
            x, x_label, variables = [int(i) for i in te.index], "row", [ctx["target"]]
        else:
            return None, None
        n = len(te)
        keep = list(range(n)) if n <= max_points else np.linspace(0, n - 1, max_points).round().astype(int).tolist()
        record = {"x_label": x_label, "x": [x[i] for i in keep], "variables": variables, "n_points": n,
                  "stored_points": len(keep), "downsampled": n > max_points, "scoring_policy": scoring.SCORING_POLICY,
                  "origin": ctx.get("forecast_origin"),
                  "observed": {v: [float(te[v].iloc[i]) for i in keep] for v in variables}}
        return record, keep

    def _future_observations(self, ctx, req) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        if "observed_future" not in ctx:
            d, states, split, n_train = ctx["d"], ctx["states"], ctx["split"], ctx["n_train"]
            fut = list(split.future)
            ctx["observed_future"] = {s: d[s].to_numpy(float)[fut] for s in states}
            ctx["scales"] = scoring.training_scales({s: d[s].to_numpy(float)[:n_train] for s in states}, req.state_scales)
        return ctx["observed_future"], ctx["scales"]

    def _store_full_evidence(self, doc, ctx) -> dict[str, Any]:
        """Write full-resolution held-out evidence as an artifact, then recompute every score from its bytes."""
        d = ctx["d"]
        if ctx["objective"] == "dynamics":
            te, x, variables = d.iloc[list(ctx["split"].future)], list(ctx["test_times"]), ctx["states"]
        else:
            te, variables = d.iloc[ctx["test_idx"]], [ctx["target"]]
            x = [int(i) for i in te.index]
        full = {"objective": ctx["objective"], "x": x, "variables": variables, "origin": ctx.get("forecast_origin"),
                "observed": {v: te[v].astype(float).tolist() for v in variables}, "scales": ctx.get("scales")}
        preds, vals = {}, {}
        for i, c in enumerate(ctx["candidates"]):
            if c.get("prediction") is None:
                continue
            key = f"{i}:{c['name']}"
            preds[key] = {v: [float(y) for y in c["prediction"][v]] for v in variables}
            vals[key] = c.get("validation") or {}
        payload = scoring.evidence_payload(scoring.json_safe(full), preds)
        check = scoring.recompute_from_evidence(payload, vals)
        out: dict[str, Any] = {"sha256": check["sha256"], "n_points": len(x), "candidates": len(preds),
                               "recomputed_from_full_resolution": {k: check[k] for k in ("agrees", "checked", "mismatches")}}
        try:
            art = self.p.store.put_artifact(payload, f"{doc['id']}-holdout-evidence.json", "application/json",
                                            description="full-resolution held-out observations and predictions "
                                                        f"(scoring policy {scoring.SCORING_POLICY})", owner=doc.get("owner"))
            out["artifact_id"] = art.id
        except Exception as exc:  # storage failure is recorded, never hidden
            out["artifact_error"] = f"{type(exc).__name__}: {exc}"
        if not check["agrees"]:
            raise RuntimeError(f"full-resolution recomputation disagrees with recorded scores: {check['mismatches'][:3]}")
        return out

    def _stage_report(self, doc, req, ctx) -> dict[str, Any]:
        from ucip.discovery.report import investigation_report

        doc["report_markdown"] = investigation_report(doc, req, ctx)
        return {"length": len(doc["report_markdown"])}


def _divergence_bound(d, states: list[str]) -> float:
    """A generous bound (1e6 x the largest observed magnitude) beyond which a forward simulation is diverging."""
    m = float(np.nanmax(np.abs(d[states].to_numpy(float)))) if len(d) else 1.0
    return 1e6 * max(m, 1.0)


def _future_prediction(res: dict[str, Any] | None, solver_times: list[float],
                       states: list[str]) -> tuple[dict[str, list[float]] | None, str | None]:
    """Strip the initial condition from a solver result, refusing incomplete or non-finite integrations.

    Never extrapolates: a solution that stops before the last requested time is a failure, not a
    shorter forecast.
    """
    if not res:
        return None, "solver job failed or unavailable"
    o = res.get("outputs") or {}
    if not o.get("success"):
        return None, f"solver reported failure: {o.get('message') or 'unknown'}"
    tt = np.asarray(o.get("t") or [], float)
    want = np.asarray(solver_times, float)
    if tt.shape != want.shape or not np.allclose(tt, want, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(want).max()))):
        reached = float(tt[-1]) if tt.size else None
        return None, f"incomplete integration: solver reported {tt.size} of {want.size} times (last t={reached})"
    pred = {}
    for s in states:
        y = np.asarray((o.get("y") or {}).get(s, []), float)
        if y.shape != want.shape:
            return None, f"solver output for {s} has {y.size} values, expected {want.size}"
        if not np.all(np.isfinite(y)):
            return None, f"non-finite solution for {s}"
        pred[s] = y[1:].tolist()  # index 0 is the initial condition at the forecast origin
    return pred, None


def _support(expr: str) -> frozenset[str]:
    import re

    terms = re.split(r"(?<![eE])[+-]", expr.replace(" ", ""))
    out = set()
    for t in terms:
        t = re.sub(r"^[0-9.eE]+\*?", "", t)
        if t and t != "0":
            out.add(t)
    return frozenset(out)


def _fmt(x: Any) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3g}"
