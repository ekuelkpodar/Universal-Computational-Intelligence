"""Adaptive planning vs a fixed workflow under equal job budgets (roadmap M7).

Both planners use the same roles as the research orchestrator (``discovery.research.ROLES``):
``data_curator`` screens, ``mechanism_modeler`` investigates and ``reproducibility_auditor`` replicates.
Both call the same discovery pipeline and the same replication protocol, and both stop before an action
that could exceed the job budget.

* **fixed**: investigate questions in the given order, then replicate supported claims with what is left.
* **adaptive**: a deterministic, agent-style planner; *no language model is involved*. It screens every
  question with one correlation job (Holm across questions), investigates screened-in questions first,
  strongest first, and replicates each supported claim straight away. Only then does it spend what is
  left on the rest.

Questions are synthetic. A third have a strong linear law, a third a weak one and a third no law at all.
Each question has a fresh draw for the planner's own replication, plus a second, never-seen draw. After
both planners finish, an oracle uses the second draw to judge every supported claim the same way.

Metrics, all measured:

* replication rate: the share of final supported claims that the oracle replicates;
* spurious support: supported claims on questions with no law;
* recall: the share of questions with a law that end with a supported claim;
* jobs and wall time.

The comparison accepts either outcome.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ucip.discovery.pipeline import InvestigationRequest
from ucip.discovery.replication import replicate
from ucip.discovery.research import ROLES

INVESTIGATION_JOB_BOUND = 24  # observed 17 for this design; an action is skipped unless this many jobs remain
REPLICATION_JOB_BOUND = 8
SCREEN_JOBS = 1


@dataclass(frozen=True)
class Config:
    n_per_kind: int = 6
    n_rows: int = 120
    budget_jobs: int = 260
    alpha: float = 0.05
    seed: int = 0


KINDS = {"strong": (2.0, 0.5), "weak": (0.35, 1.0), "null": (0.0, 1.0)}


def _draw(kind: str, rng: np.random.Generator, n: int) -> pd.DataFrame:
    b, sd = KINDS[kind]
    X = rng.normal(size=(n, 4))
    return pd.DataFrame({**{f"x{i}": X[:, i] for i in range(4)}, "y": b * X[:, 0] + rng.normal(0, sd, n)})


def questions(cfg: Config) -> list[dict[str, Any]]:
    rng = np.random.default_rng(cfg.seed)
    qs = []
    for kind in KINDS:
        for i in range(cfg.n_per_kind):
            qs.append({"qid": f"{kind}-{i}", "kind": kind, "data": _draw(kind, rng, cfg.n_rows),
                       "replicate": _draw(kind, rng, cfg.n_rows), "oracle": _draw(kind, rng, cfg.n_rows)})
    order = rng.permutation(len(qs))  # the fixed workflow's order is arbitrary, not sorted by kind
    return [qs[i] for i in order]


class _Run:
    def __init__(self, plat, name: str, budget: int) -> None:
        self.p, self.name, self.budget, self.used, self.log = plat, name, budget, 0, []
        self.claims: dict[str, dict[str, Any]] = {}

    def _jobs(self) -> int:
        return self.p.store.jobs.count()

    def can(self, bound: int) -> bool:
        return self.budget - self.used >= bound

    def act(self, role: str, action: str, fn):
        assert role in ROLES
        j0, t0 = self._jobs(), time.perf_counter()
        out = fn()
        n = self._jobs() - j0
        self.used += n
        self.log.append({"role": role, "action": action, "jobs": n, "seconds": round(time.perf_counter() - t0, 3)})
        if self.used > self.budget:  # pragma: no cover - the bounds above make this unreachable
            raise RuntimeError(f"{self.name} exceeded its budget")
        return out

    def investigate(self, q) -> None:
        ds = self.p.datasets.register_dataframe(q["data"], name=f"{self.name}-{q['qid']}")
        req = InvestigationRequest(question=f"What determines y in {q['qid']}?", dataset_id=ds["id"],
                                   target_columns=["y"], iid_justification="synthetic independent draws",
                                   max_jobs=max(10, self.budget - self.used))
        inv = self.act("mechanism_modeler", f"investigate {q['qid']}",
                       lambda: self.p.discovery.run(self.p.discovery.create(req)["id"]))
        sup = [c for c in inv.get("candidates", []) if c.get("status") == "provisionally_supported"]
        if sup:
            self.claims[q["qid"]] = {"investigation": inv["id"], "kind": q["kind"], "replicated": None}

    def replicate(self, q) -> None:
        c = self.claims[q["qid"]]
        ds = self.p.datasets.register_dataframe(q["replicate"], name=f"{self.name}-{q['qid']}-rep")
        rec = self.act("reproducibility_auditor", f"replicate {q['qid']}",
                       lambda: replicate(self.p, c["investigation"], ds["id"], independence_note="fresh synthetic draw from the same process"))
        c["replicated"] = all(r["decision"] == "replicated" for r in rec["results"])
        if not c["replicated"]:
            c["dropped"] = True


def run_fixed(plat, qs, cfg: Config) -> _Run:
    r = _Run(plat, "fixed", cfg.budget_jobs)
    for q in qs:
        if not r.can(INVESTIGATION_JOB_BOUND):
            break
        r.investigate(q)
    for q in qs:
        if q["qid"] in r.claims and r.can(REPLICATION_JOB_BOUND):
            r.replicate(q)
    return r


def run_adaptive(plat, qs, cfg: Config) -> _Run:
    r = _Run(plat, "adaptive", cfg.budget_jobs)
    pv = {}
    for q in qs:
        if not r.can(SCREEN_JOBS):
            break
        cols = {k: q["data"][k].tolist() for k in q["data"].columns}
        job = r.act("data_curator", f"screen {q['qid']}", lambda cols=cols: plat.jobs.wait(plat.jobs.submit(
            __import__("ucip.core.schemas", fromlist=["EngineRequest"]).EngineRequest(
                engine_id="statistical", algorithm_id="correlation", inputs={"data": cols}))["id"], timeout=120))
        out = job["result"]["outputs"]
        iy = out["variables"].index("y")
        pv[q["qid"]] = min(out["p_values"][iy][j] for j in range(len(out["variables"])) if j != iy) * 4  # Bonferroni over features
    ranked = sorted(pv, key=pv.get)
    m = len(ranked)
    screened_in = set()
    for k, qid in enumerate(ranked):  # Holm across questions
        if pv[qid] <= cfg.alpha / (m - k):
            screened_in.add(qid)
        else:
            break
    by = {q["qid"]: q for q in qs}
    for qid in [*[x for x in ranked if x in screened_in], *[x for x in ranked if x not in screened_in]]:
        if not r.can(INVESTIGATION_JOB_BOUND + REPLICATION_JOB_BOUND):
            break
        r.investigate(by[qid])
        if qid in r.claims:
            r.replicate(by[qid])
    r.screened_in = sorted(screened_in)
    return r


def oracle(plat, qs, run: _Run) -> dict[str, Any]:
    by = {q["qid"]: q for q in qs}
    final = {qid: c for qid, c in run.claims.items() if not c.get("dropped")}
    rep = {}
    for qid, c in final.items():
        ds = plat.datasets.register_dataframe(by[qid]["oracle"], name=f"oracle-{run.name}-{qid}")
        rec = replicate(plat, c["investigation"], ds["id"], independence_note="oracle draw never seen by either planner")
        rep[qid] = all(x["decision"] == "replicated" for x in rec["results"])
    with_law = [q for q in qs if q["kind"] != "null"]
    return {"planner": run.name, "budget_jobs": run.budget, "jobs_used": run.used,
            "seconds": round(sum(a["seconds"] for a in run.log), 2),
            "questions_investigated": sum(a["action"].startswith("investigate") for a in run.log),
            "supported_claims": len(final), "dropped_by_own_replication": sum(bool(c.get("dropped")) for c in run.claims.values()),
            "replication_rate": (sum(rep.values()) / len(rep)) if rep else None,
            "spurious_support": sum(c["kind"] == "null" for c in final.values()),
            "recall": sum(q["qid"] in final for q in with_law) / len(with_law),
            "by_kind": {k: sum(c["kind"] == k for c in final.values()) for k in KINDS},
            "screened_in": getattr(run, "screened_in", None), "log": run.log}


def compare(make_platform, cfg: Config = Config()) -> dict[str, Any]:
    """Each planner gets a fresh platform (no shared cache). The order alternates with the seed, so warm-up
    favours neither planner."""
    qs = questions(cfg)
    planners = [("fixed", run_fixed), ("adaptive", run_adaptive)]
    if cfg.seed % 2:
        planners.reverse()
    results = {}
    for name, fn in planners:
        plat = make_platform()
        try:
            results[name] = oracle(plat, qs, fn(plat, qs, cfg))
        finally:
            plat.jobs.close()
    return {"seed": cfg.seed, "results": [results["fixed"], results["adaptive"]]}


def study(make_platform, seeds=(0, 1, 2, 3, 4), **cfg_kw) -> dict[str, Any]:
    runs = [compare(make_platform, Config(seed=s, **cfg_kw)) for s in seeds]
    agg = {}
    for name in ("fixed", "adaptive"):
        rows = [next(r for r in run["results"] if r["planner"] == name) for run in runs]
        claims = sum(r["supported_claims"] for r in rows)
        agg[name] = {"supported_claims": claims,
                     "replicated_by_oracle": sum(round((r["replication_rate"] or 0) * r["supported_claims"]) for r in rows),
                     "replication_rate": (sum((r["replication_rate"] or 0) * r["supported_claims"] for r in rows) / claims)
                     if claims else None,
                     "spurious_support": sum(r["spurious_support"] for r in rows),
                     "mean_recall": float(np.mean([r["recall"] for r in rows])),
                     "jobs_used": sum(r["jobs_used"] for r in rows), "seconds": round(sum(r["seconds"] for r in rows), 2)}
    cfg = Config(**cfg_kw)
    return {"schema": "ucip.planner-comparison/1", "config": {**cfg.__dict__, "seeds": list(seeds)},
            "kinds": {k: {"slope": v[0], "noise_sd": v[1]} for k, v in KINDS.items()},
            "n_questions_per_seed": 3 * cfg.n_per_kind, "aggregate": agg,
            "runs": [{"seed": r["seed"], "results": [{k: v for k, v in x.items() if k != "log"} for x in r["results"]]}
                     for r in runs],
            "example_log": runs[0]["results"][1]["log"],
            "notes": ["The adaptive planner is deterministic code, not a language model.",
                      "Costs are job counts and wall time on this machine; no paid service is used.",
                      "Both planners share the same pipeline, promotion policy and replication protocol.",
                      "Synthetic questions only; no claim about real research workloads."]}
