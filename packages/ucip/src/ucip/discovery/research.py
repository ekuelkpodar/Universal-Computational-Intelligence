"""Autonomous research orchestration (bounded, auditable, approval-gated).

A research project is a deterministic state machine whose steps are carried out by named *roles*.
Every role is ordinary code that calls engines through the job manager. An optional LLM provider
may draft narrative text or *propose* additional hypotheses (status ``proposed``, origin ``llm``).
It never sets statuses or results. Sending anything to an external LLM is an external data transfer,
so it needs the ``external_llm`` approval first.

Guarantees:

* budgets (jobs, wall time, investigations) are checked between every step → ``budget_exhausted``;
* approval checkpoints pause the project as ``awaiting_approval`` until :meth:`approve`;
* cancellation is checked between steps;
* every step is appended to an audit trail (`steps`) with role, action, inputs and job ids;
* the orchestrator cannot run shell commands, install packages, fetch URLs or call paid services.
"""

from __future__ import annotations

import threading
import time
import traceback
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from ucip.core.errors import InputValidationError
from ucip.core.schemas import EngineRequest, new_id, utcnow
from ucip.core.systems import Hypothesis
from ucip.runtime.tasks import supervisor_tag

if TYPE_CHECKING:  # pragma: no cover
    from ucip.runtime.platform import Platform

ROLES: dict[str, str] = {
    "research_director": "Owns the question, scope, budget and stopping rules; coordinates the other roles.",
    "research_planner": "Turns the question and available data into an ordered, budgeted plan.",
    "domain_analyst": "Maps the question onto a domain plugin, its variables, constraints and safety notes.",
    "literature_curator": "Records user-supplied references; does not fetch or fabricate citations.",
    "data_curator": "Profiles datasets, flags missingness, leakage and outliers, and checks licenses and provenance.",
    "statistician": "Descriptive statistics, tests, effect sizes and multiple-testing control.",
    "structure_analyst": "Correlation, dimensionality and network structure.",
    "pattern_analyst": "Anomalies, regimes, periodicity and complexity indicators.",
    "mechanism_modeler": "Sparse and symbolic equation discovery against simple baselines.",
    "calibration_specialist": "Parameter estimation and identifiability.",
    "simulation_engineer": "Forward simulation of candidate models with convergence-aware settings.",
    "validation_analyst": "Held-out evaluation, residual diagnostics and robustness checks.",
    "uncertainty_analyst": "Quantifies and propagates uncertainty and reports intervals rather than single numbers.",
    "skeptic": "Red-teams every supported hypothesis: alternative explanations, confounding, overfitting.",
    "experiment_designer": "Proposes the next most informative experiments or data collection.",
    "reproducibility_auditor": "Re-executes the jobs behind the highest-priority claims without cache and compares them with one comparator.",
    "safety_reviewer": "Checks domain safety constraints (simulation-only control, defensive-only cyber, no clinical advice).",
    "report_writer": "Assembles the report strictly from recorded job outputs, with limitations.",
}

CHECKPOINTS = ("plan", "external_llm", "final")
TERMINAL = {"completed", "failed", "cancelled", "budget_exhausted"}


class ResearchBudget(BaseModel):
    max_jobs: int = Field(200, ge=1, le=10_000)
    max_seconds: float = Field(1800, gt=0, le=7 * 86_400)
    max_investigations: int = Field(5, ge=1, le=100)


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=4000)
    dataset_ids: list[str] = []
    domain: str | None = None
    objective: Literal["auto", "dynamics", "relationship", "structure"] = "auto"
    target_columns: list[str] | None = None
    time_column: str | None = None
    known_constraints: list[str] = []
    literature: list[str] = []
    budget: ResearchBudget = ResearchBudget()
    approval_checkpoints: list[Literal["plan", "external_llm", "final"]] = Field(
        default_factory=list, description="checkpoints that pause for human approval ('external_llm' is always enforced)")
    use_llm: bool = Field(False, description="allow the configured LLM provider to draft narrative and propose hypotheses")
    reproduce_top_k: int = Field(2, ge=0, le=20)
    seed: int = 0
    allowed_engines: list[str] | None = Field(
        None, description="restrict the engines this run may use (None = any registered engine); calls to others are "
                          "skipped and logged")


class _Budget(Exception):
    pass


class _Paused(Exception):
    pass


class ResearchOrchestrator:
    def __init__(self, platform: Platform) -> None:
        self.p = platform
        self._locks: dict[str, threading.Lock] = {}

    # ---------------------------------------------------------------- records
    def create(self, req: ResearchRequest, owner: str | None = None) -> dict[str, Any]:
        from ucip.discovery.pipeline import check_allowed_engines

        for d in req.dataset_ids:
            self.p.datasets.get(d)  # raises if unknown
        check_allowed_engines(self.p.registry, req.allowed_engines)
        doc = {"id": new_id("rp"), "kind": "research", "question": req.question, "request": req.model_dump(mode="json"),
               "owner": owner, "status": "queued", "budget": req.budget.model_dump(), "usage": {"jobs": 0, "seconds": 0.0,
               "investigations": 0}, "steps": [], "completed_steps": [], "approvals": {}, "pending_approval": None,
               "investigation_ids": [], "hypothesis_ids": [], "roles": ROLES, "plan": None, "findings": {},
               "cancel_requested": False}
        self.p.store.research_projects.put(doc, kind="research")
        return doc

    def get(self, rid: str) -> dict[str, Any]:
        doc = self.p.store.research_projects.get(rid)
        if doc is None or doc.get("kind") != "research":
            raise InputValidationError(f"unknown research project {rid}")
        return doc

    def _save(self, doc: dict[str, Any]) -> None:
        self.p.store.research_projects.put(doc, kind="research")

    def approve(self, rid: str, approvals: dict[str, bool], actor: str = "user") -> dict[str, Any]:
        doc = self.get(rid)
        for k, v in approvals.items():
            if k not in CHECKPOINTS:
                raise InputValidationError(f"unknown checkpoint '{k}' (expected one of {CHECKPOINTS})")
            doc["approvals"][k] = {"approved": bool(v), "by": actor, "at": utcnow().isoformat()}
        if doc["status"] == "awaiting_approval":
            doc["status"] = "queued"
        self._save(doc)
        return doc

    def cancel(self, rid: str) -> dict[str, Any]:
        doc = self.get(rid)
        if doc["status"] in TERMINAL:
            return doc
        doc["cancel_requested"] = True
        if doc["status"] in ("queued", "awaiting_approval"):
            doc["status"] = "cancelled"
        self._save(doc)
        return doc

    # ---------------------------------------------------------------- helpers
    def _log(self, doc, role: str, action: str, **detail: Any) -> None:
        doc["steps"].append({"at": utcnow().isoformat(), "role": role, "action": action, **detail})
        self._save(doc)

    def _check(self, doc, t0: float) -> None:
        fresh = self.get(doc["id"])
        if fresh.get("cancel_requested"):
            doc["cancel_requested"] = True
            raise InterruptedError("cancelled")
        doc["usage"]["seconds"] = round(doc["usage"].get("seconds_before", 0.0) + time.time() - t0, 3)
        b = doc["budget"]
        if doc["usage"]["jobs"] >= b["max_jobs"] or doc["usage"]["seconds"] >= b["max_seconds"]:
            raise _Budget(f"budget exhausted: {doc['usage']}")

    def _gate(self, doc, checkpoint: str, req: ResearchRequest, reason: str) -> bool:
        """Returns True if approved; raises _Paused when awaiting; False when explicitly rejected."""
        required = checkpoint in req.approval_checkpoints or checkpoint == "external_llm"
        if not required:
            return True
        a = doc["approvals"].get(checkpoint)
        if a is None:
            doc["pending_approval"] = {"checkpoint": checkpoint, "reason": reason}
            raise _Paused(checkpoint)
        doc["pending_approval"] = None
        return bool(a["approved"])

    def _job(self, doc, role: str, engine_id: str, algorithm_id: str, inputs: dict[str, Any], use_cache: bool = True,
             seed: int = 0) -> dict[str, Any] | None:
        allowed = (doc.get("request") or {}).get("allowed_engines")
        if allowed is not None and engine_id not in allowed:
            self._log(doc, role, f"skip {engine_id}.{algorithm_id}", reason="engine not in this run's allowed_engines")
            return None
        try:
            eng = self.p.registry.get(engine_id)
            if not eng.algorithm_metadata(eng._algo(algorithm_id)).available:
                self._log(doc, role, f"skip {engine_id}.{algorithm_id}", reason="backend unavailable")
                return None
        except Exception as exc:
            self._log(doc, role, f"skip {engine_id}.{algorithm_id}", reason=str(exc))
            return None
        if doc["usage"]["jobs"] >= doc["budget"]["max_jobs"]:  # hard cap, also between the step-level checks
            raise _Budget(f"budget exhausted before {engine_id}.{algorithm_id}: {doc['usage']}")
        job = self.p.jobs.run_sync(EngineRequest(engine_id=engine_id, algorithm_id=algorithm_id, inputs=inputs,
                                                 use_cache=use_cache, seed=seed), owner=doc.get("owner"), parent=doc["id"])
        doc["usage"]["jobs"] += 1
        self._log(doc, role, f"{engine_id}.{algorithm_id}", job_id=job["id"], status=job["status"])
        return job

    # ---------------------------------------------------------------- driver
    def run(self, rid: str) -> dict[str, Any]:
        lock = self._locks.setdefault(rid, threading.Lock())
        if not lock.acquire(blocking=False):
            return self.get(rid)
        try:
            return self._run(rid)
        finally:
            lock.release()

    def _run(self, rid: str) -> dict[str, Any]:
        doc = self.get(rid)
        if doc["status"] in TERMINAL:
            return doc
        req = ResearchRequest.model_validate(doc["request"])
        doc["status"] = "running"
        doc["supervisor"] = supervisor_tag()
        doc["usage"]["seconds_before"] = doc["usage"].get("seconds", 0.0)
        doc.setdefault("started_at", utcnow().isoformat())
        self._save(doc)
        t0 = time.time()
        steps = [("plan", self._plan), ("domain", self._domain), ("literature", self._literature),
                 ("llm_proposals", self._llm_proposals), ("investigate", self._investigate), ("skeptic", self._skeptic),
                 ("experiments", self._experiments), ("reproduce", self._reproduce), ("safety", self._safety),
                 ("final_gate", self._final_gate), ("report", self._report)]
        try:
            for name, fn in steps:
                if name in doc["completed_steps"]:
                    continue
                self._check(doc, t0)
                fn(doc, req, t0)
                doc["completed_steps"].append(name)
                self._save(doc)
            doc["status"] = "completed"
        except _Paused as p:
            doc["status"] = "awaiting_approval"
            self._log(doc, "research_director", f"paused at checkpoint '{p}'", detail=doc["pending_approval"])
        except _Budget as b:
            doc["status"] = "budget_exhausted"
            self._log(doc, "research_director", "stopped", reason=str(b))
            self._report(doc, req, t0, partial=True)
        except InterruptedError:
            doc["status"] = "cancelled"
            self._log(doc, "research_director", "cancelled by user")
        except Exception as exc:
            doc["status"] = "failed"
            doc["error"] = f"{type(exc).__name__}: {exc}"
            doc["traceback"] = traceback.format_exc()[-4000:]
        doc["usage"]["seconds"] = round(doc["usage"].get("seconds_before", 0.0) + time.time() - t0, 3)
        if doc["status"] in TERMINAL:
            doc["ended_at"] = utcnow().isoformat()
        self._save(doc)
        return doc

    # ---------------------------------------------------------------- steps
    def _plan(self, doc, req: ResearchRequest, t0) -> None:
        if doc.get("plan") is None:
            datasets = [self.p.datasets.get(d) for d in req.dataset_ids]
            plan = {"question": req.question, "objective": req.objective, "datasets": [
                {"id": d["id"], "name": d.get("name"), "kind": d.get("kind"), "rows": (d.get("profile") or {}).get("n_rows")}
                for d in datasets], "steps": [
                {"role": "domain_analyst", "do": "map the question onto a domain plugin and its constraints"},
                {"role": "data_curator", "do": "profile every dataset (inside each investigation)"},
                {"role": "mechanism_modeler", "do": f"run the 10-stage discovery pipeline on up to "
                                                    f"{min(len(datasets), req.budget.max_investigations)} dataset(s)"},
                {"role": "skeptic", "do": "challenge every provisionally supported hypothesis"},
                {"role": "experiment_designer", "do": "propose discriminating experiments"},
                {"role": "reproducibility_auditor", "do": f"replay the evidence chains of the top claims (budget {req.reproduce_top_k} reruns, no cache)"},
                {"role": "safety_reviewer", "do": "check domain safety constraints"},
                {"role": "report_writer", "do": "assemble the report from recorded outputs"}],
                "budget": req.budget.model_dump(), "stopping_rules": [
                "stop when the budget is exhausted", "stop at any rejected approval checkpoint",
                "never escalate a hypothesis beyond 'provisionally_supported' without independent data"]}
            if not datasets:
                plan["warnings"] = ["No datasets were supplied: the project can only plan and propose; nothing will be tested."]
            doc["plan"] = plan
            self._log(doc, "research_planner", "plan drafted", n_steps=len(plan["steps"]))
        if "plan" in req.approval_checkpoints and not self._gate(doc, "plan", req,
                                                                 "Review the research plan before any computation runs"):
            raise InterruptedError("plan rejected")

    def _domain(self, doc, req, t0) -> None:
        info: dict[str, Any] = {"domain": req.domain}
        if req.domain:
            try:
                m = self.p.domains.get(req.domain)
                info.update(name=m.name, safety_notes=m.disclaimers, constraints=m.constraints[:20],
                            assumptions=m.assumptions, recommended_engines=m.supported_engines)
            except Exception as exc:
                info["warning"] = f"domain plugin not found: {exc}"
        doc["findings"]["domain"] = info
        self._log(doc, "domain_analyst", "domain mapped", domain=req.domain)

    def _literature(self, doc, req, t0) -> None:
        doc["findings"]["literature"] = {"user_supplied": req.literature,
                                         "note": "References are recorded as supplied. UCIP did not search, fetch or verify literature."}
        self._log(doc, "literature_curator", "recorded user-supplied references", n=len(req.literature))

    def _llm_proposals(self, doc, req, t0) -> None:
        if not req.use_llm:
            return
        from ucip.discovery.llm import get_provider

        prov = get_provider()
        if prov.name == "none":
            self._log(doc, "research_director", "LLM requested but no provider configured; continuing deterministically")
            return
        if prov.external and not self._gate(doc, "external_llm", req,
                                            f"The question text will be sent to the external provider '{prov.name}'"):
            self._log(doc, "research_director", "external LLM use rejected; continuing deterministically")
            return
        system = ("You assist a scientific computing platform. Propose at most 3 concise, falsifiable hypotheses for the "
                  "research question. One per line, no numbering, no citations, no claims of fact.")
        try:
            reply = prov.complete(system, f"Research question: {req.question}\nKnown constraints: {req.known_constraints}", 600)
        except Exception as exc:
            self._log(doc, "research_director", "LLM call failed", error=str(exc)[:300])
            return
        if reply.refused:
            self._log(doc, "research_director", "LLM declined the request", provider=reply.provider)
            return
        for line in [x.strip("-• ").strip() for x in reply.text.splitlines() if x.strip()][:3]:
            h = self.p.hypotheses.create(Hypothesis(statement=line[:1000], research_question=req.question, domain=req.domain,
                                                    origin="llm", status="proposed",
                                                    falsification_criteria=["To be defined by a human reviewer before testing"]),
                                         owner=doc.get("owner"))
            doc["hypothesis_ids"].append(h["id"])
        self._log(doc, "research_director", "LLM proposals recorded (status=proposed, untested)", provider=reply.provider,
                  model=reply.model)

    def _investigate(self, doc, req, t0) -> None:
        from ucip.discovery.pipeline import InvestigationRequest

        for ds in req.dataset_ids[: req.budget.max_investigations]:
            if any(i["dataset_id"] == ds for i in doc["findings"].get("investigations", [])):
                continue
            self._check(doc, t0)
            remaining = doc["budget"]["max_jobs"] - doc["usage"]["jobs"]
            if remaining < 10:  # an investigation needs at least 10 jobs (its own minimum max_jobs)
                raise _Budget(f"budget exhausted: {remaining} jobs left, below the 10 an investigation needs")
            ir = InvestigationRequest(max_jobs=remaining, question=req.question, dataset_id=ds, domain=req.domain, objective=req.objective,
                                      target_columns=req.target_columns, time_column=req.time_column,
                                      known_constraints=req.known_constraints, literature=req.literature, seed=req.seed,
                                      allowed_engines=req.allowed_engines,
                                      budget_s=max(1.0, req.budget.max_seconds - doc["usage"]["seconds"]))
            inv = self.p.discovery.create(ir, owner=doc.get("owner"))
            doc["investigation_ids"].append(inv["id"])
            self._log(doc, "mechanism_modeler", "investigation started", investigation_id=inv["id"], dataset_id=ds)
            res = self.p.discovery.run(inv["id"])
            doc["usage"]["jobs"] += len(res.get("jobs", []))
            doc["usage"]["investigations"] += 1
            doc["hypothesis_ids"].extend(res.get("hypothesis_ids", []))
            doc["findings"].setdefault("investigations", []).append(
                {"id": inv["id"], "dataset_id": ds, "status": res["status"], "error": res.get("error"),
                 "ranking": (res["stages"]["comparison"].get("summary") or {}).get("ranking")})
            self._log(doc, "validation_analyst", "investigation finished", investigation_id=inv["id"], status=res["status"])

    def _skeptic(self, doc, req, t0) -> None:
        challenges = []
        for hid in doc["hypothesis_ids"]:
            h = self.p.hypotheses.get(hid)
            if h["status"] != "provisionally_supported":
                continue
            issues = ["Validated on a single dataset: requires independent replication.",
                      "Function library restricts the hypothesis space; an unlisted mechanism may fit equally well.",
                      "Observational data: unmeasured confounders or shared drivers could produce the same dynamics."]
            n_sup = sum(e["kind"] == "supporting" for e in h["evidence"])
            n_con = sum(e["kind"] == "contradicting" for e in h["evidence"])
            if n_con:
                issues.append(f"{n_con} contradicting evidence item(s) recorded.")
            challenges.append({"hypothesis_id": hid, "supporting": n_sup, "contradicting": n_con, "issues": issues})
        doc["findings"]["skeptic"] = challenges
        self._log(doc, "skeptic", "challenged supported hypotheses", n=len(challenges))

    def _experiments(self, doc, req, t0) -> None:
        sugg = []
        for inv in doc["findings"].get("investigations", []):
            rk = [r for r in (inv.get("ranking") or []) if r.get("status") != "baseline"]
            if len(rk) >= 2:
                sugg.append({"investigation_id": inv["id"], "discriminate": [rk[0]["name"], rk[1]["name"]],
                             "design": "Collect trajectories from new initial conditions where the two top candidates' "
                                       "predictions diverge most; compare held-out error."})
            elif rk:
                sugg.append({"investigation_id": inv["id"], "design": f"Test '{rk[0]['name']}' on an independent dataset."})
        job = None
        if req.dataset_ids:
            job = self._job(doc, "experiment_designer", "experimentation", "design_experiment",
                            {"factors": {"initial_condition_scale": [0.5, 2.0], "noise_level": [0.0, 0.05]},
                             "design": "latin_hypercube", "n_samples": 8}, seed=req.seed)
        doc["findings"]["experiments"] = {"suggestions": sugg,
                                          "design_job": job["id"] if job and job["status"] == "succeeded" else None,
                                          "candidate_conditions": ((job or {}).get("result") or {}).get("outputs", {}).get("configurations")
                                          if job and job["status"] == "succeeded" else None}

    def _reproduce(self, doc, req, t0) -> None:
        """Replay the evidence chains behind the highest-priority claims (not the first k jobs).

        ``reproduce_top_k`` is the rerun budget shared by all investigations. Each rerun goes through
        ``jobs.reproduce`` (cache off, seed and namespaces exactly as recorded, approvals never inherited)
        and is compared with the shared comparator. Claims the budget cannot cover are listed.
        """
        from ucip.core.access import Principal, can_read
        from ucip.evidence.replay import replay_investigation, replay_job

        who = Principal(name=doc.get("owner") or "anonymous", role="researcher")
        reader = (lambda rec: can_read(who, rec)) if doc.get("owner") else None
        left, replays, checked = req.reproduce_top_k, [], []
        for inv_id in doc["investigation_ids"]:
            self._check(doc, t0)
            inv = self.p.store.research_projects.get(inv_id)
            if inv is None:
                continue
            left = min(left, doc["budget"]["max_jobs"] - doc["usage"]["jobs"])  # reruns count against max_jobs too
            if left <= 0:
                break
            rep = replay_investigation(self.p, inv, budget=left, owner=doc.get("owner"), can_read=reader)
            left -= rep["reruns_used"]
            doc["usage"]["jobs"] += rep["reruns_used"]
            replays.append(rep)
            for a in rep["audits"]:
                checked += [{"job_id": j["job_id"], "rerun_job_id": j.get("rerun_job_id"), "claim": a["hypothesis_id"],
                             "audit": a["audit"], "verdict": j.get("verdict"), "cause": j.get("cause"),
                             "identical_outputs": j.get("verdict") == "exact"} for j in a["jobs"]]
        # jobs the roles ran directly (no claim depends on them) use what budget is left
        for s in doc["steps"]:
            left = min(left, doc["budget"]["max_jobs"] - doc["usage"]["jobs"])
            if left <= 0 or not s.get("job_id") or any(c["job_id"] == s["job_id"] for c in checked):
                continue
            self._check(doc, t0)
            r = replay_job(self.p, s["job_id"], owner=doc.get("owner"), can_read=reader)
            if r["status"] == "compared":
                left -= 1
                doc["usage"]["jobs"] += 1
            checked.append({"job_id": s["job_id"], "rerun_job_id": r.get("rerun_job_id"), "claim": None, "audit": None,
                            "verdict": r.get("verdict"), "cause": r.get("cause"),
                            "identical_outputs": r.get("verdict") == "exact"})
        doc["findings"]["reproducibility"] = [c for c in checked if c["rerun_job_id"]]
        doc["findings"]["replay"] = {"budget": req.reproduce_top_k, "investigations": replays,
                                     "skipped": [c for c in checked if not c["rerun_job_id"]]}
        self._log(doc, "reproducibility_auditor", "evidence chains replayed",
                  reruns=req.reproduce_top_k - left, uncovered=sum(len(r["uncovered"]) for r in replays))

    def _safety(self, doc, req, t0) -> None:
        notes = list((doc["findings"].get("domain") or {}).get("safety_notes") or [])
        notes += ["All models are research artefacts; none is validated for operational, clinical or financial decisions.",
                  "Any control policy produced is simulation-only."]
        doc["findings"]["safety"] = notes
        self._log(doc, "safety_reviewer", "safety review recorded", n=len(notes))

    def _final_gate(self, doc, req, t0) -> None:
        if "final" in req.approval_checkpoints and not self._gate(doc, "final", req, "Review findings before the report is finalised"):
            raise InterruptedError("final report rejected")

    def _report(self, doc, req, t0, partial: bool = False) -> None:
        f = doc["findings"]
        L = [f"# Research report: {req.question}", "", f"- Project `{doc['id']}`{' (PARTIAL: budget exhausted)' if partial else ''}",
             f"- Usage: {doc['usage']['jobs']} jobs, {doc['usage'].get('seconds', 0):.1f} s, "
             f"{doc['usage']['investigations']} investigation(s)", "", "## Plan", ""]
        L += [f"- **{s['role']}**: {s['do']}" for s in (doc.get("plan") or {}).get("steps", [])]
        L += ["", "## Investigations", ""]
        for inv in f.get("investigations", []):
            L.append(f"### `{inv['id']}` (dataset `{inv['dataset_id']}`): {inv['status']}")
            for r in inv.get("ranking") or []:
                L.append(f"- {r['rank']}. {r['name']}: held-out {r.get('ranking_metric', 'holdout_rmse')} "
                         f"{(r.get('ranking_score') if r.get('ranking_score') is not None else r.get('holdout_rmse')):.4g}, status {r['status']}")
            L.append("")
        L += ["## Hypotheses", ""]
        for hid in doc["hypothesis_ids"]:
            h = self.p.hypotheses.get(hid)
            L.append(f"- `{hid}` [{h['status']}, origin {h['origin']}]: {h['statement'][:300]}")
        L += ["", "## Skeptic review", ""]
        for c in f.get("skeptic", []):
            L.append(f"- `{c['hypothesis_id']}`: " + " ".join(c["issues"]))
        L += ["", "## Proposed next experiments", ""] + [f"- {s['design']}" for s in (f.get("experiments") or {}).get("suggestions", [])]
        L += ["", "## Reproducibility", ""] + [
            f"- job `{c['job_id']}` re-run as `{c['rerun_job_id']}`: {c.get('verdict')}"
            + (f" (claim `{c['claim']}`, chain audit {c['audit']})" if c.get("claim") else "")
            for c in f.get("reproducibility", [])]
        for rep in (f.get("replay") or {}).get("investigations", []):
            L += [f"- investigation `{rep['investigation_id']}`: {rep['summary']}; evidence recompute "
                  f"{rep['evidence_recompute'].get('status')}"]
            L += [f"  - not covered: `{u['hypothesis_id']}` ({u['cause']})" for u in rep["uncovered"]]
        L += [f"- skipped `{c['job_id']}`: {c['cause']}" for c in (f.get("replay") or {}).get("skipped", [])]
        L += ["", "## Safety", ""] + [f"- {n}" for n in f.get("safety", [])]
        L += ["", "## Literature", "", (f.get("literature") or {}).get("note", "")]
        from ucip.discovery.report import LIMITATIONS

        L += ["", "## Limitations", ""] + [f"- {x}" for x in LIMITATIONS]
        doc["report_markdown"] = "\n".join(L) + "\n"
        self._log(doc, "report_writer", "report assembled", partial=partial)
