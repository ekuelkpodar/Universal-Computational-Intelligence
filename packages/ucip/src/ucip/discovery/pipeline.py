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
from ucip.core.serialization import stable_hash
from ucip.core.systems import Evidence, Hypothesis
from ucip.discovery import scoring
from ucip.evaluation import preprocess as PRE
from ucip.runtime.tasks import supervisor_tag

if TYPE_CHECKING:  # pragma: no cover
    from ucip.runtime.platform import Platform

STAGES = ["question", "plan", "profiling", "structure", "patterns", "mechanism", "calibration", "simulation", "validation",
          "comparison", "report"]


MAX_STORED_POINTS = 2000
# ensemble_support: a frequently included term that is absent from the candidate blocks promotion only if its median
# contribution is at least this fraction of the derivative's RMS (effect size; recorded with every check)
ENSEMBLE_MATERIAL_CONTRIBUTION = 0.02
# residual_dependence is inapplicable for a state whose residual RMS is below this fraction of its training scale
NEGLIGIBLE_RESIDUAL = 1e-3  # per variable, for held-out observations and each candidate's predictions


class JobBudgetExhausted(RuntimeError):
    """The investigation reached its max_jobs before starting another engine job."""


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
    inner_folds: int = Field(2, ge=1, le=10, description="inner validation folds used for model selection (outer "
                                                          "test is never used for selection)")
    gap: int = Field(0, ge=0, le=10_000, description="dynamics: rows excluded between training and validation/test")
    max_outer_candidates: int = Field(4, ge=1, le=20, description="configurations frozen for the single outer evaluation")
    max_jobs: int = Field(400, ge=10, le=10_000)
    entity_column: str | None = Field(None, description="relationship: entity/group key; rows of one entity never "
                                                        "straddle train and test")
    iid_justification: str | None = Field(None, description="relationship without entity/time key: why rows are "
                                                             "exchangeable (recorded in the plan)")
    feature_availability_lag: dict[str, float] | None = Field(None, description="feature -> delay after the prediction "
                                                                                  "time before it is known; > 0 is refused")
    target_derived_features: list[str] | None = Field(None, description="features computed from the target (refused)")
    preprocessing: list[Literal["impute_mean", "standardize"]] = Field(
        [], description="relationship feature preprocessing, always fitted on training rows only")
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
               "scoring_policy": scoring.SCORING_POLICY, "scoring_policy_detail": scoring.POLICY_2,
               "selection_protocol": "ucip.nested-selection/1"}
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
        limit = int((doc.get("request") or {}).get("max_jobs") or 400)
        if len(doc["jobs"]) >= limit:  # enforced before the job starts, so the budget is never exceeded
            log.append({"engine": engine_id, "algorithm": algorithm_id, "status": "budget_exhausted",
                        "reason": f"max_jobs = {limit} already used"})
            raise JobBudgetExhausted(f"job budget exhausted: {len(doc['jobs'])} of max_jobs = {limit} used before "
                                     f"{engine_id}.{algorithm_id}")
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
            if isinstance(exc, JobBudgetExhausted):
                doc["stop_reason"] = "budget_exhausted"  # a stop, not a fault; the stages before it are kept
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

    def _stage_plan(self, doc, req, ctx) -> dict[str, Any]:
        """Prepare the analysis frame, then fix and persist the evaluation plan and split before any fitting."""
        from ucip.discovery import nested
        from ucip.evaluation import plan as P

        df, obj = ctx["df"], ctx["objective"]
        if obj == "dynamics":
            t = ctx["time_column"]
            if t is None:
                raise InputValidationError("dynamics objective needs a time column")
            states = req.target_columns or [c for c in ctx["numeric"] if c != t]
            raw = df[[t, *states]]
            d = raw.dropna().sort_values(t, kind="mergesort")
            if not np.all(np.isfinite(d[[t, *states]].to_numpy(float))):
                raise InputValidationError("dynamics data contain infinite values")
            scoring.forecast_split(d[t].to_numpy(float), min(len(d) - 1, max(2, len(d) // 2)))  # ordering + duplicates
            ctx.update(states=states, d=d)
            n_raw = len(raw)
        elif obj == "relationship":
            target = (req.target_columns or [ctx["numeric"][-1]])[0]
            feats = req.feature_columns or [c for c in ctx["numeric"] if c not in (target, ctx["time_column"], req.entity_column)]
            cols = [*feats, target] + ([req.entity_column] if req.entity_column else [])
            raw = df[cols]
            d = raw.dropna(subset=[target] + ([req.entity_column] if req.entity_column else []) +
                           ([] if "impute_mean" in req.preprocessing else feats))
            ctx.update(target=target, feats=feats, d=d)
            n_raw = len(raw)
        else:
            return {"note": f"objective '{obj}' has no held-out evaluation; results are descriptive"}
        plan, assign = nested.build_plan(doc, req, ctx)
        rec = P.register(self.p.store, plan, assign)
        ctx.update(plan=plan, plan_rec=rec, assign=assign, fit_rows=assign["outer_train"])
        if obj == "dynamics":
            n_train = len(assign["outer_train"])
            times = d[ctx["time_column"]].to_numpy(float)
            ctx["n_train"] = n_train
            ctx["split"] = scoring.ForecastSplit(origin=assign["origin"], future=tuple(assign["outer_test"]),
                                                 times=tuple(float(x) for x in times))
        else:
            ctx["train_idx"], ctx["test_idx"] = assign["outer_train"], assign["outer_test"]
        ctx["data_preparation"] = {"rows": int(n_raw), "rows_with_missing_values_dropped": int(n_raw - len(d)),
                                   "n_outer_train": len(assign["outer_train"]), "n_outer_test": len(assign["outer_test"]),
                                   "n_gap": len(assign.get("outer_gap", [])), "split_scheme": assign["scheme"]}
        doc["evaluation_plan_id"] = rec["id"]
        return {"evaluation_plan_id": rec["id"], "plan_digest": rec["plan_digest"], "split_digest": rec["split_digest"],
                "scheme": assign["scheme"], "n_outer_train": len(assign["outer_train"]),
                "n_outer_test": len(assign["outer_test"]), "inner_folds": len(assign["inner"]),
                "decision_rule": plan.decision_rule, "iid_justification": plan.split.iid_justification,
                "note": "plan and split assignment were stored before any model was fitted"}

    def _fit_frame(self, ctx):
        """Rows profiling, structure and pattern stages may look at: outer-training rows when a plan exists."""
        if ctx.get("assign") is not None:
            return ctx["d"].iloc[ctx["assign"]["outer_train"]], "outer-training rows only"
        return ctx["df"], "all rows (no evaluation plan for this objective)"

    def _stage_profiling(self, doc, req, ctx) -> dict[str, Any]:
        from ucip.runtime.datasets import profile_dataframe

        df, scope = self._fit_frame(ctx)
        numeric = [c for c in ctx["numeric"] if c in df.columns]
        prof = profile_dataframe(df)
        ctx["profile"] = prof
        cols = {c: df[c].dropna().astype(float).tolist() for c in numeric}
        desc = self._call(doc, "profiling", "statistical", "descriptive", {"data": cols}) if cols else None
        miss = self._call(doc, "profiling", "statistical", "missing_data", {"data": {c: df[c].astype(float).where(df[c].notna(), None).tolist()
                                                                                     for c in numeric}}) if cols else None
        return {"scope": scope, "n_rows": prof["n_rows"], "n_columns": prof["n_columns"], "completeness": prof["completeness"],
                "duplicate_rows": prof["duplicate_rows"], "leakage_warnings": prof["potential_leakage"],
                "outliers": {c["name"]: c.get("outliers_iqr") for c in prof["columns"] if c.get("outliers_iqr")},
                "noise_ratio": {c["name"]: c.get("noise_ratio") for c in prof["columns"] if c.get("noise_ratio") is not None},
                "descriptive_job": bool(desc), "missing_data_job": bool(miss)}

    def _stage_structure(self, doc, req, ctx) -> dict[str, Any]:
        df, scope = self._fit_frame(ctx)
        vars_ = [c for c in ctx["numeric"] if c != ctx["time_column"] and c in df.columns]
        out: dict[str, Any] = {"variables": vars_, "scope": scope}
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
        df, scope = self._fit_frame(ctx)
        t = ctx["time_column"]
        out: dict[str, Any] = {"scope": scope}
        vars_ = [c for c in ctx["numeric"] if c != t and c in df.columns][:6]
        for v in vars_:
            series = df[v].dropna().astype(float).tolist()
            if len(series) < 20:
                continue
            res = self._call(doc, "patterns", "anomaly_detection", "statistical_outliers",
                             {"data": series, "method": "modified_zscore"})
            if res:
                out.setdefault("anomalies", {})[v] = res["outputs"].get("n_anomalies")
            if t and t in df.columns:
                fs = 1.0 / float(np.median(np.diff(df[t].astype(float)))) if len(df) > 2 else 1.0
                spec = self._call(doc, "patterns", "signal_processing", "spectrum", {"signal": series, "sampling_rate": fs})
                if spec:
                    out.setdefault("dominant_frequency", {})[v] = spec["outputs"].get("dominant_frequency")
        out["note"] = "Pattern indicators are descriptive; none alone establishes periodicity, chaos or a regime shift."
        return out

    # --- mechanism discovery ---------------------------------------------------
    def _stage_mechanism(self, doc, req, ctx) -> dict[str, Any]:
        obj = ctx["objective"]
        if obj == "dynamics":
            return self._mechanism_dynamics(doc, req, ctx)
        if obj == "relationship":
            return self._mechanism_relationship(doc, req, ctx)
        cands: list[dict[str, Any]] = []
        df = ctx["df"]
        vars_ = [c for c in ctx["numeric"]]
        if len(vars_) >= 2:
            cl = self._call(doc, "mechanism", "machine_learning", "clustering",
                            {"X": df[vars_].dropna().to_numpy().tolist(), "method": "kmeans", "n_clusters": 3})
            if cl:
                cands.append({"name": "k-means cluster structure", "kind": "structure", "family": "clustering",
                              "complexity": 3, "detail": {"silhouette": cl["outputs"].get("silhouette")}})
        ctx["candidates"] = cands
        return {"n_candidates": len(cands), "families": sorted({c["family"] for c in cands})}

    def _mechanism_dynamics(self, doc, req, ctx) -> dict[str, Any]:
        from ucip.discovery import nested

        d, t, states, assign = ctx["d"], ctx["time_column"], ctx["states"], ctx["assign"]
        train = assign["outer_train"]
        bound = _divergence_bound(d.iloc[train], states)
        ctx["divergence_bound"] = bound
        folds = assign["inner"]
        min_rows = min([len(f["train"]) for f in folds] + [len(train)])
        configs = nested.dynamics_configs(req, min_rows)
        inner: dict[str, list[float | None]] = {c["id"]: [] for c in configs}
        cx: dict[str, list[float]] = {c["id"]: [] for c in configs}
        base_inner = []
        for fold in folds:
            obs = {s: d[s].to_numpy(float)[fold["validation"]] for s in states}
            scales = scoring.training_scales({s: d[s].to_numpy(float)[fold["train"]] for s in states}, req.state_scales)
            base = {"family": "baseline"}
            bp, _ = nested.simulate_dynamics(self, doc, "mechanism", base, d, fold["origin"], fold["validation"], states, t, bound)
            base_inner.append(scoring.score_dynamics(obs, bp, scales)["ranking_score"])
            for cfg in configs:
                cand = nested.fit_dynamics(self, doc, "mechanism", cfg, d, fold["train"], states, t)
                if cand is None or (cand["family"] != "dmd" and not cand.get("complexity")):
                    inner[cfg["id"]].append(None)  # fit failed, or every coefficient was thresholded away
                    continue
                cx[cfg["id"]].append(float(cand.get("complexity") or 0))
                pred, _why = nested.simulate_dynamics(self, doc, "mechanism", cand, d, fold["origin"], fold["validation"],
                                                      states, t, bound)
                inner[cfg["id"]].append(scoring.score_dynamics(obs, pred, scales)["ranking_score"] if pred else None)
        k = int(ctx["plan"].budget.get("max_outer_candidates", 4))
        if folds:
            sel = nested.select(configs, inner, k, {c: float(np.mean(v)) if v else None for c, v in cx.items()})
            ctx["selection_on_inner"] = True
        else:
            sel = {"table": [{"config_id": c["id"], "name": nested.config_name(c), "inner_scores": [], "mean_inner_score": None,
                              "selectable": True} for c in configs], "frozen": [c["id"] for c in configs], "k": None,
                   "rule": "no inner fold could be formed: every configuration is evaluated and promotion is blocked"}
            ctx["selection_on_inner"] = False
        sel["baseline_inner_scores"] = base_inner
        by_id = {c["id"]: c for c in configs}
        cands: list[dict[str, Any]] = []
        groups: dict[str, list[dict[str, Any]]] = {}
        for cid in sel["frozen"]:
            cand = nested.fit_dynamics(self, doc, "mechanism", by_id[cid], d, train, states, t)
            if cand is None or (cand["family"] != "dmd" and not cand.get("complexity")):
                continue
            key = (cand.get("variant") or cand["family"]) + repr(sorted((cand.get("equations") or {}).items())) \
                if cand.get("equations") else cid
            row = next(r for r in sel["table"] if r["config_id"] == cid)
            cand["inner"] = {"scores": row["inner_scores"], "mean": row["mean_inner_score"]}
            groups.setdefault(key, []).append(cand)
        dedup = []
        for grp in groups.values():
            # identical fitted models: keep the configuration the selection rule ranked first (no second rule);
            # the others are recorded as equivalent
            keep = grp[0]
            keep["equivalent_configs"] = [c["config_id"] for c in grp if c is not keep]
            cands.append(keep)
            if len(grp) > 1:
                dedup.append({"kept": keep["config_id"], "dropped": keep["equivalent_configs"]})
        sel["duplicates"] = dedup
        cands.append({"name": "Persistence baseline (x(t+dt) = x(t))", "kind": "baseline", "family": "baseline",
                      "equations": {s: "0" for s in states}, "complexity": 0,
                      "inner": {"scores": base_inner, "mean": float(np.mean(base_inner)) if base_inner else None}})
        ctx["candidates"], ctx["selection"] = cands, sel
        doc["selection"] = {**sel, "evaluation_plan_id": doc.get("evaluation_plan_id"),
                            "frozen_candidates": [c["name"] for c in cands],
                            "frozen_digest": stable_hash(sorted(sel["frozen"]))}
        return {"n_configurations": len(configs), "inner_folds": len(folds), "frozen": [c["name"] for c in cands],
                "selection_rule": sel["rule"], "families": sorted({c["family"] for c in cands})}

    def _mechanism_relationship(self, doc, req, ctx) -> dict[str, Any]:
        from ucip.discovery import nested

        d, feats, target, assign = ctx["d"], ctx["feats"], ctx["target"], ctx["assign"]
        train = assign["outer_train"]
        inner: dict[str, list[float | None]] = {}
        cx: dict[str, list[float]] = {}
        cfgs: dict[str, dict[str, Any]] = {}
        base_inner = []
        for fold in assign["inner"]:
            cands, state = nested.relationship_fit(self, doc, "mechanism", d, fold["train"], feats, target,
                                                   req.max_polynomial_degree, list(req.preprocessing), fold["train"])
            va = PRE.transform(state, d.iloc[fold["validation"]])
            y = va[target].to_numpy(float)
            base_inner.append(nested.rmse(y, np.full_like(y, float(d.iloc[fold["train"]][target].mean()))))
            for c in cands:
                cfgs.setdefault(c["config_id"], c["config"])
                try:
                    sc = nested.rmse(y, nested.eval_expression(c["expression"], feats, va))
                except Exception:
                    sc = None
                inner.setdefault(c["config_id"], []).append(sc)
                cx.setdefault(c["config_id"], []).append(float(c.get("complexity") or 0))
        n_folds = len(assign["inner"])
        for cid in list(inner):  # a configuration missing from a fold (e.g. no front member of that size) is unselectable
            inner[cid] += [None] * (n_folds - len(inner[cid]))
        k = int(ctx["plan"].budget.get("max_outer_candidates", 4))
        configs = [{**c, "id": cid} for cid, c in cfgs.items()]
        sel = nested.select(configs, inner, k, {c: float(np.mean(v)) for c, v in cx.items()})
        ctx["selection_on_inner"] = bool(assign["inner"])
        sel["baseline_inner_scores"] = base_inner
        outer, state = nested.relationship_fit(self, doc, "mechanism", d, train, feats, target, req.max_polynomial_degree,
                                               list(req.preprocessing), train)
        ctx["prep_state"] = state
        frozen = set(sel["frozen"])
        cands = []
        for c in outer:
            if c["config_id"] in frozen:
                row = next(r for r in sel["table"] if r["config_id"] == c["config_id"])
                c["inner"] = {"scores": row["inner_scores"], "mean": row["mean_inner_score"]}
                cands.append(c)
        tr = PRE.transform(state, d.iloc[train])
        cands.append({"name": "Mean baseline", "kind": "baseline", "family": "baseline",
                      "expression": f"{float(tr[target].mean()):.6g}", "complexity": 0,
                      "inner": {"scores": base_inner, "mean": float(np.mean(base_inner)) if base_inner else None}})
        ctx["candidates"], ctx["selection"] = cands, sel
        doc["preprocessing"] = state
        doc["selection"] = {**sel, "evaluation_plan_id": doc.get("evaluation_plan_id"),
                            "frozen_candidates": [c["name"] for c in cands],
                            "frozen_digest": stable_hash(sorted(sel["frozen"])), "preprocessing_digest": state["digest"]}
        return {"n_configurations": len(configs), "inner_folds": len(assign["inner"]),
                "frozen": [c["name"] for c in cands], "selection_rule": sel["rule"],
                "families": sorted({c["family"] for c in cands})}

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
        from ucip.discovery import nested

        if ctx["objective"] != "dynamics":
            return {"note": "static relationship candidates evaluated directly on held-out data"}
        d, t, states, n_train = ctx["d"], ctx["time_column"], ctx["states"], ctx["n_train"]
        split = ctx.get("split") or scoring.forecast_split(d[t].to_numpy(float), n_train)
        ctx["split"] = split
        origin_state = {s: float(d[s].iloc[split.origin]) for s in states}
        # The training endpoint is the initial condition: recorded as origin metadata, never scored.
        ctx["forecast_origin"] = {"index": split.origin, "time": split.origin_time, "state": origin_state,
                                  "role": "initial condition (training endpoint); not a held-out observation"}
        ctx["test_times"] = split.future_times
        self._audit_test_access(doc, ctx)
        bound = ctx.get("divergence_bound") or _divergence_bound(d.iloc[: split.origin + 1], states)
        sims = 0
        for c in ctx["candidates"]:
            if c["family"] != "baseline" and c["family"] != "dmd" and not (c.get("calibrated_equations") or c.get("equations")):
                continue
            n_jobs = len(doc["jobs"])
            pred, reason = nested.simulate_dynamics(self, doc, "simulation", c, d, split.origin, list(split.future), states,
                                                    t, bound)
            if len(doc["jobs"]) > n_jobs:
                c["simulation_job"] = doc["jobs"][-1]  # the job behind this candidate's outer-test prediction
            if pred is not None:
                c["prediction"] = pred
                sims += c["family"] != "baseline"
            else:
                c["simulation_failed"] = True
                c["simulation_failure"] = reason
        return {"simulated_candidates": sims, "forecast_origin": ctx["forecast_origin"],
                "horizon": [ctx["test_times"][0], ctx["test_times"][-1]], "n_test_points": len(split.future),
                "test_access": ctx.get("test_access"),
                "failed": [{"candidate": c["name"], "reason": c["simulation_failure"]} for c in ctx["candidates"]
                           if c.get("simulation_failed")]}

    def _audit_test_access(self, doc, ctx) -> None:
        from ucip.evaluation import plan as P

        if ctx.get("plan_rec") and "test_access" not in ctx:
            ctx["test_access"] = P.record_test_access(self.p.store, ctx["plan_rec"]["id"],
                                                      [c.get("config_id") or c["name"] for c in ctx["candidates"]],
                                                      actor=doc.get("owner"))
            doc["test_access"] = ctx["test_access"]

    def _stage_validation(self, doc, req, ctx) -> dict[str, Any]:
        from ucip.discovery import nested

        obj = ctx["objective"]
        ctx["scoring_policy"] = scoring.SCORING_POLICY
        results = []
        if obj == "relationship":
            self._audit_test_access(doc, ctx)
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
                if ctx.get("prep_state"):
                    te = PRE.transform(ctx["prep_state"], te)
                try:
                    yh = nested.eval_expression(c["expression"], feats, te)
                    y = te[target].to_numpy(float)
                    if not np.all(np.isfinite(yh)):
                        raise ValueError("non-finite predictions")
                    c["prediction"] = {target: yh.tolist()}
                    r2, r2_reason = scoring.r2_score(y, yh)
                    rmse = float(np.sqrt(np.mean((y - yh) ** 2)))
                    v.update(holdout_rmse=rmse, holdout_r2=r2, holdout_r2_reason=r2_reason, n_scored=int(len(y)),
                             ranking_metric="holdout_rmse", ranking_score=rmse, scoring_policy=scoring.SCORING_POLICY,
                             residual_dependence={"status": "inapplicable",
                                                  "reason": "iid_row_split: rows are scored in random order"})
                except Exception as exc:
                    v.update(status="not_evaluated", error=f"could not evaluate candidate: {exc}")
            elif c["kind"] == "linear_operator":
                v["note"] = "DMD forecast was not produced"
            if c.get("inner"):
                v["inner_selection"] = c["inner"]
            c["validation"] = v
            results.append(v)
        base = next((r for r in results if r["family"] == "baseline" and r.get("ranking_score") is not None), None)
        for r in results:
            if r is base or r.get("ranking_score") is None:
                continue
            r["skill_vs_baseline"], r["skill_reason"] = scoring.skill(r["ranking_score"], base["ranking_score"] if base else None)
            if base and r.get("per_state"):
                r["skill_per_state"] = scoring.per_state_skill(r, base)
        robust = self._robustness_checks(doc, req, ctx) if obj == "dynamics" else []
        ctx["validation"] = results
        return {"results": results, "baseline": base["name"] if base else None,
                "robustness": {"perturbation": "1% Gaussian noise added to outer-training data; every frozen candidate",
                               "checks": robust},
                "scoring_policy": scoring.SCORING_POLICY,
                "criteria": ["held-out error on the outer test only (strictly future points for dynamics), never used "
                             "for fitting or selection", "skill vs baseline",
                             "residual autocorrelation |rho| < 0.8 per state at every justified lag, either sign",
                             "complexity (number of terms)", "support stability under perturbation and resampling"]}

    def _robustness_checks(self, doc, req, ctx) -> list[dict[str, Any]]:
        """Perturbation refit and ensemble resampling for every frozen SINDy candidate (no outer-test filtering)."""
        from ucip.discovery import nested
        from ucip.evaluation import policy as POL

        d, t, states, train = ctx["d"], ctx["time_column"], ctx["states"], list(range(ctx["n_train"]))
        out = []
        Xtr = d.iloc[train][states].to_numpy(float)
        for c in ctx["candidates"]:
            v = c.setdefault("validation", {})
            if c["family"] != "sindy" or not c.get("config"):
                continue
            cfg = c["config"]
            n_jobs = len(doc["jobs"])
            alt = nested.fit_dynamics(self, doc, "validation", cfg, d, train, states, t, noise=(0.01, req.seed + 1))
            if len(doc["jobs"]) > n_jobs:
                v["perturbation_job"] = doc["jobs"][-1]
            if alt is None:
                v["robust_to_1pct_noise"] = None
                v["perturbation_check"] = POL.check("perturbation_stability", POL.UNAVAILABLE, rationale="refit job failed")
            else:
                same = all(_support(alt["equations"][s]) == _support(c["equations"][s]) for s in states)
                v["robust_to_1pct_noise"] = same
                v["perturbation_check"] = POL.check("perturbation_stability", POL.PASSED if same else POL.FAILED,
                                                    rationale="same support after refit on 1%-noise training data" if same
                                                    else "support changed after refit on 1%-noise training data",
                                                    evidence={"perturbed_equations": alt["equations"]})
            args = {"X": Xtr.tolist(), "t": d.iloc[train][t].astype(float).tolist(), "variables": states,
                    "degree": cfg["degree"], "threshold": cfg["threshold"], "n_models": 30, "block_fraction": 0.8,
                    "noise_levels": [0.0, 0.01], "form": "weak" if cfg["method"] == "weak_sindy" else "strong"}
            # resample with the same regression settings as the method being checked (its engine defaults)
            from ucip.engines.scientific_discovery import SINDyInputs, WeakSINDyInputs

            spec = WeakSINDyInputs if cfg["method"] == "weak_sindy" else SINDyInputs
            args["alpha"] = spec.model_fields["alpha"].default
            if cfg["method"] == "weak_sindy":
                args.update(window=nested.weak_window(len(train)), power=spec.model_fields["power"].default,
                            n_test_functions=spec.model_fields["n_test_functions"].default)
            fut = list(ctx["split"].future) if ctx.get("split") else []
            if fut:
                rows = [ctx["split"].origin, *fut]
                args.update(t_validation=d.iloc[rows][t].astype(float).tolist(),
                            X_validation=d.iloc[rows][states].to_numpy(float).tolist())
            ens = self._call(doc, "validation", "scientific_discovery", "ensemble_sindy", args, seed=req.seed)
            if ens is None:
                v["ensemble_check"] = POL.check("ensemble_support", POL.UNAVAILABLE, rationale="ensemble job failed or unavailable")
            else:
                inc = ens["outputs"]["inclusion_frequency"]
                thr = ens["outputs"]["inclusion_threshold"]
                coefs = ens["outputs"]["coefficients"]
                weak_terms, extra_terms, negligible = {}, {}, {}
                for s in states:
                    have = _terms(c["equations"][s])
                    weak_terms[s] = sorted(x for x in have if inc[s].get(x, 0.0) < thr)
                    frequent = [x for x, f in inc[s].items() if f >= thr and x not in have]
                    rel = {x: (coefs[s].get(x) or {}).get("relative_contribution", float("inf")) for x in frequent}
                    extra_terms[s] = sorted(x for x in frequent if rel[x] >= ENSEMBLE_MATERIAL_CONTRIBUTION)
                    negligible[s] = {x: rel[x] for x in frequent if rel[x] < ENSEMBLE_MATERIAL_CONTRIBUTION}
                ok = not any(weak_terms.values()) and not any(extra_terms.values())
                v["ensemble"] = {"inclusion_frequency": inc, "consensus_support": ens["outputs"]["consensus_support"],
                                 "forward_error": ens["outputs"].get("forward_error"), "form": ens["outputs"].get("form"),
                                 "job_id": doc["jobs"][-1]}
                v["ensemble_check"] = POL.check("ensemble_support", POL.PASSED if ok else POL.FAILED, threshold=thr,
                                                rationale="candidate support matches the ensemble consensus" if ok
                                                else f"terms below inclusion threshold {weak_terms}; frequent terms not in "
                                                     f"the candidate {extra_terms}",
                                                evidence={"low": weak_terms, "extra": extra_terms,
                                                          "frequent_but_negligible": negligible,
                                                          "material_contribution": ENSEMBLE_MATERIAL_CONTRIBUTION})
            out.append({"candidate": c["name"], "same_support": v.get("robust_to_1pct_noise"),
                        "ensemble": v["ensemble_check"]["status"]})
            v["domain_check"] = nested.domain_check(c.get("calibrated_equations") or c["equations"], states, Xtr)
        return out

    def _policy_checks(self, ctx, c: dict[str, Any], others: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        from ucip.evaluation import policy as POL

        v = c["validation"]
        obj = ctx["objective"]
        res: dict[str, dict[str, Any]] = {}
        if obj == "dynamics":
            res["simulation_completed"] = POL.check("simulation_completed", POL.PASSED, rationale="integrated over the outer test")
        res["outer_skill"] = POL.threshold_check("outer_skill", v.get("skill_vs_baseline"), 0.5, reason=v.get("skill_reason"))
        res["outer_r2"] = POL.threshold_check("outer_r2", v.get("holdout_r2"), 0.8, reason=v.get("holdout_r2_reason"))
        if obj == "dynamics":
            rd = v.get("residual_dependence") or {}
            st = rd.get("status")
            if st == "failed":
                small = {s: v["per_state"][s]["rmse"] / v["scales"][s]["value"] for s in rd.get("failing_states", [])
                         if v["scales"][s]["value"] > 0}
                if small and len(small) == len(rd["failing_states"]) and max(small.values()) < NEGLIGIBLE_RESIDUAL:
                    st = "inapplicable"
                    rd = {**rd, "policy_note": f"residual RMS below {NEGLIGIBLE_RESIDUAL:g} of the training scale in every "
                                               f"failing state ({ {k: float(f'{x:.3g}') for k, x in small.items()} }): "
                                               "the residual is numerical error, its autocorrelation is not informative"}
            res["residual_dependence"] = POL.check("residual_dependence", st if st in (POL.PASSED, POL.FAILED,
                                                                                    POL.INAPPLICABLE) else POL.UNAVAILABLE,
                                                   rationale=rd.get("policy_note") or
                                                   (f"failing states {rd.get('failing_states')}" if st == "failed"
                                                   else (f"unavailable for {rd.get('unavailable_states')}" if st == "unavailable"
                                                         else "per-state residual autocorrelation")), evidence=rd)
            if c["family"] == "sindy":
                res["perturbation_stability"] = v.get("perturbation_check") or POL.check(
                    "perturbation_stability", POL.UNAVAILABLE, rationale="perturbation refit not run")
                res["ensemble_support"] = v.get("ensemble_check") or POL.check(
                    "ensemble_support", POL.UNAVAILABLE, rationale="ensemble resampling not run")
                res["domain_valid"] = v.get("domain_check") or POL.check("domain_valid", POL.UNAVAILABLE,
                                                                         rationale="domain check not run")
            else:
                why = "linear operator model: no sparse support to perturb or resample; DMD modes are reported instead"
                res["perturbation_stability"] = POL.check("perturbation_stability", POL.INAPPLICABLE, rationale=why)
                res["ensemble_support"] = POL.check("ensemble_support", POL.INAPPLICABLE, rationale=why)
                res["domain_valid"] = POL.check("domain_valid", POL.INAPPLICABLE,
                                                rationale="linear model: finite for every finite state")
            cal = c.get("calibration") or {}
            ident = cal.get("identifiability")
            if ident is None:
                res["identifiability"] = POL.check("identifiability", POL.UNAVAILABLE, rationale="no calibration result")
            else:
                flag = ident.get("structurally_or_locally_identifiable") if isinstance(ident, dict) else None
                if flag is None:
                    res["identifiability"] = POL.check("identifiability", POL.UNAVAILABLE, evidence=ident,
                                                       rationale="calibration did not report local identifiability")
                else:
                    res["identifiability"] = POL.check(
                        "identifiability", POL.PASSED if flag else POL.FAILED, evidence=ident,
                        value=ident.get("condition_number"),
                        rationale="Fisher-information rank and conditioning at the calibrated estimate "
                                  f"(condition number {ident.get('condition_number'):.3g}; local, not global)")
        else:
            res["domain_valid"] = POL.check("domain_valid", POL.PASSED if v.get("ranking_score") is not None else POL.FAILED,
                                            rationale="finite predictions on every outer-test row")
        # competing explanations: another form scoring about as well on the outer test. A strictly simpler nested
        # form (subset of terms) that fits as well also blocks this one (parsimony); a superset does not.
        tol = 0.10
        mine = _cand_support(c)
        rivals, simpler = [], []
        for o in others:
            if o is c or o["family"] == "baseline" or (o.get("validation") or {}).get("ranking_score") is None:
                continue
            theirs = _cand_support(o)
            if theirs == mine or abs(o["validation"]["ranking_score"] - v["ranking_score"]) > tol * max(v["ranking_score"], 1e-300):
                continue
            if theirs < mine:
                simpler.append(o["name"])
            elif not theirs > mine:
                rivals.append(o["name"])
        better = [o["name"] for o in others if o is not c and o["family"] != "baseline"
                  and (o.get("validation") or {}).get("ranking_score") is not None
                  and o["validation"]["ranking_score"] < (1 - tol) * v["ranking_score"]]
        res["not_dominated"] = POL.check(
            "not_dominated", POL.FAILED if better else POL.PASSED, threshold=tol,
            rationale=f"frozen candidates score more than {tol:.0%} better on the outer test: {better}" if better
            else f"no frozen candidate scores more than {tol:.0%} better", evidence={"better": better})
        why = []
        if rivals:
            why.append(f"indistinguishable (within {tol:.0%}) from candidates of a different, non-nested form: {rivals}")
        if simpler:
            why.append(f"a simpler nested form fits as well: {simpler}")
        res["distinct_from_alternatives"] = POL.check(
            "distinct_from_alternatives", POL.FAILED if why else POL.PASSED, threshold=tol,
            rationale="; ".join(why) or f"no other form scores within {tol:.0%} except nested supersets",
            evidence={"rivals": rivals, "simpler_nested": simpler})
        inner_mean = (c.get("inner") or {}).get("mean")
        if not ctx.get("selection_on_inner", True):
            res["selection_on_inner_validation"] = POL.check(
                "selection_on_inner_validation", POL.UNAVAILABLE,
                rationale="no inner fold could be formed; the outer test is the only held-out data (exploratory)")
        if inner_mean is None:
            res["inner_outer_consistency"] = POL.check("inner_outer_consistency", POL.UNAVAILABLE,
                                                       rationale="no inner selection score")
        else:
            ratio = v["ranking_score"] / inner_mean if inner_mean > 0 else None
            res["inner_outer_consistency"] = POL.threshold_check("inner_outer_consistency", ratio, 3.0,
                                                                 higher_is_better=False,
                                                                 reason="inner score is zero")
        return res

    def _stage_comparison(self, doc, req, ctx) -> dict[str, Any]:
        from ucip.evaluation import policy as POL

        ranked = sorted([c for c in ctx["candidates"] if c.get("validation", {}).get("ranking_score") is not None],
                        key=lambda c: (c["validation"]["ranking_score"], c.get("complexity") or 0))
        pol = POL.POLICIES.get(ctx["objective"])
        hyps = []
        for c in ctx["candidates"]:
            if c["family"] != "baseline" and c.get("validation", {}).get("ranking_score") is None and pol is not None:
                c["promotion"] = POL.decide(pol, {}, skill=None, evaluated=False)
                c["status"] = "not_evaluated"  # a numerical failure: no hypothesis is registered or changed
        for c in ranked:
            if c["family"] == "baseline":
                continue
            v = c["validation"]
            checks = self._policy_checks(ctx, c, ranked)
            if pol is None:
                continue
            if not ctx.get("selection_on_inner", True):
                checks["selection_on_inner_validation"]["mandatory_override"] = True
            dec = POL.decide(pol, checks, skill=v.get("skill_vs_baseline"))
            if "selection_on_inner_validation" in checks and dec["decision"] == "provisionally_supported":
                dec["decision"] = "inconclusive"
                dec["blocking"].append({"name": "selection_on_inner_validation", "status": "unavailable"})
            c["promotion"] = dec
            v["promotion"] = dec
            form = c.get("expression") or "; ".join(f"d{s}/dt = {e}" for s, e in (c.get("calibrated_equations") or c.get("equations") or {}).items())
            if c["family"] == "dmd":
                form = "linear modal model (DMD) with continuous eigenvalues " + str((c.get("detail") or {}).get("continuous_eigenvalues"))
            h = Hypothesis(statement=f"The observed system is described by the candidate model '{c['name']}': {form}",
                           research_question=req.question, domain=req.domain, mathematical_form=form, mechanism=c["family"],
                           assumptions=["Candidate drawn from a restricted function library; true mechanism may lie outside it",
                                        "Observations are representative of the regime of interest",
                                        "Predictive accuracy alone does not establish causality or mechanism"],
                           falsification_criteria=["Held-out error not better than baseline",
                                                   "Prediction fails on independently collected data or new initial conditions",
                                                   "Coefficients unstable under small perturbations of the data"],
                           status="under_investigation", origin="algorithm",
                           related_datasets=[req.dataset_id] if req.dataset_id else [])
            rec = self.p.hypotheses.create(h, owner=doc.get("owner"))
            skill = v.get("skill_vs_baseline")
            new_status = dec["decision"]
            ev = Evidence(kind="supporting" if new_status == "provisionally_supported" else
                          ("contradicting" if new_status == "contradicted" else "inconclusive"),
                          description=f"Outer-test {v['ranking_metric']}={v['ranking_score']:.4g} on {v.get('n_scored')} "
                                      f"points, R²={_fmt(v.get('holdout_r2'))}, skill vs baseline={_fmt(skill)}, "
                                      f"complexity={c.get('complexity')}; policy {dec['policy']}: "
                                      f"{new_status}; blocking {[b['name'] + ':' + b['status'] for b in dec['blocking']]} "
                                      f"[scoring policy {scoring.SCORING_POLICY}, plan {doc.get('evaluation_plan_id')}]",
                          metric=v["ranking_metric"], value=v["ranking_score"], quality="moderate",
                          source=f"investigation:{doc['id']}", execution_id=c.get("source_job"))
            self.p.hypotheses.add_evidence(rec["id"], ev)
            for chk in dec["checks"]:
                if chk.get("mandatory") and chk["status"] == POL.FAILED:
                    self.p.hypotheses.add_evidence(rec["id"], Evidence(
                        kind="contradicting", quality="moderate", source=f"investigation:{doc['id']}",
                        description=f"Check '{chk['name']}' failed: {chk.get('rationale')}"))
            self.p.hypotheses.set_status(rec["id"], new_status, f"automated outer-test validation under {dec['policy']}")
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
        doc["promotion_policy"] = pol.describe() if pol else None
        holdout, keep = self._holdout_record(ctx)
        if holdout is not None:
            holdout["evidence"] = self._store_full_evidence(doc, ctx)
        doc["holdout"] = holdout
        doc["forecast_origin"] = ctx.get("forecast_origin")
        doc["data_preparation"] = ctx.get("data_preparation")
        doc["candidates"] = [{**{k: c.get(k) for k in ("name", "family", "kind", "equations", "calibrated_equations", "expression",
                                                        "complexity", "validation", "status", "hypothesis_id", "latex",
                                                        "variant", "config_id", "config", "inner", "promotion",
                                                        "simulation_failure", "source_job", "simulation_job",
                                                        "calibration", "equivalent_configs")},
                              "holdout_prediction": ({v: [c["prediction"][v][i] for i in keep] for v in c["prediction"]}
                                                     if c.get("prediction") and keep is not None else None)}
                             for c in ctx["candidates"]]
        table = [{"rank": i + 1, "name": c["name"], "ranking_metric": c["validation"]["ranking_metric"],
                  "ranking_score": c["validation"]["ranking_score"], "holdout_rmse": c["validation"].get("holdout_rmse"),
                  "holdout_nrmse": c["validation"].get("holdout_nrmse"), "holdout_r2": c["validation"].get("holdout_r2"),
                  "residual_dependence": (c["validation"].get("residual_dependence") or {}).get("status"),
                  "skill_vs_baseline": c["validation"].get("skill_vs_baseline"),
                  "blocking_checks": [b["name"] for b in (c.get("promotion") or {}).get("blocking", [])],
                  "complexity": c.get("complexity"), "status": c.get("status") or "baseline"} for i, c in enumerate(ranked)]
        ctx["ranking"] = table
        return {"ranking": table, "hypotheses": hyps, "scoring_policy": scoring.SCORING_POLICY,
                "promotion_policy": pol.id if pol else None,
                "note": "Criteria are reported separately (predictive skill, complexity, stability); no single confidence "
                        "percentage is computed. The outer test was used once, after selection; ranking here is a report, "
                        "not a selection step."}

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


def _terms(expr: str) -> frozenset[str]:
    """Library terms of a SINDy equation, with "1" for a non-zero constant term (``_support`` drops constants)."""
    import re

    out = set(_support(expr))
    for t in re.split(r"(?<![eE])[+-]", expr.replace(" ", "")):
        if t and re.fullmatch(r"[0-9.eE]+", t) and float(t) != 0:
            out.add("1")
    return frozenset(out)


def _cand_support(c: dict[str, Any]) -> frozenset:
    """Structural identity of a candidate as a set of terms, so nesting is a subset relation."""
    if c.get("equations") and c["family"] not in ("dmd", "baseline"):
        return frozenset((s, t) for s, e in c["equations"].items() for t in _terms(e))
    if c.get("expression"):
        try:
            import sympy as sp

            from ucip.core.expressions import parse_expression

            e = sp.expand(parse_expression(c["expression"]))
            return frozenset(str(t.as_coeff_Mul()[1]) for t in sp.Add.make_args(e) if t != 0)
        except Exception:
            return frozenset({("expr-text", c["expression"])})
    return frozenset({("family", c["family"])})


def _fmt(x: Any) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3g}"
