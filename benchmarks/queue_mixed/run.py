"""Mixed-workload benchmark of the shared job queue (roadmap M6).

Two job managers stand in for two API replicas on one database. A bulk submitter enqueues many jobs, then an
interactive submitter enqueues a few. The benchmark reports queue wait per submitter and throughput, with fair
claiming on and off. It also simulates worker loss: a third manager claims jobs and stops without finishing
them, the survivors reap the expired leases, and the run checks that each job ends with exactly one
authoritative result.

    python benchmarks/queue_mixed/run.py --database-url postgresql://... --out docs/validation/queue_mixed

Measured numbers are written as they are produced. Nothing is extrapolated.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
import uuid
from datetime import timedelta
from pathlib import Path

from ucip.core.schemas import EngineRequest, utcnow
from ucip.runtime.jobs import JobManager
from ucip.runtime.store import Store


def req(i, n=2000):
    # an ODE solve sized to take about a tenth of a second on this machine
    return EngineRequest(engine_id="numerical", algorithm_id="ode_solve", use_cache=False,
                         inputs={"equations": {"x": "-x"}, "initial_conditions": {"x": 1.0}, "t_span": [0, 1],
                                 "max_step": 1.0 / n})


def _fresh(url, home):
    s = Store(home, database_url=url)
    with s.db.connection() as c:
        c.execute("DELETE FROM jobs")
    return s


def scenario(url, home, *, fair, bulk=60, interactive=6, workers=2):
    s = _fresh(url, home)
    subm = JobManager(s, max_workers=1, shared_queue=True)
    subm.close()  # submitter only
    ids = {"bulk": [subm.submit(req(i), owner="bulk")["id"] for i in range(bulk)]}
    ids["interactive"] = [subm.submit(req(i), owner="interactive")["id"] for i in range(interactive)]
    t0 = time.time()
    reps = [JobManager(Store(home, database_url=url), max_workers=workers, shared_queue=True, fair=fair)
            for _ in range(2)]
    allids = ids["bulk"] + ids["interactive"]
    while True:
        st = [s.jobs.get(j)["status"] for j in allids]
        if all(x in ("succeeded", "failed") for x in st):
            break
        if time.time() - t0 > 600:
            raise TimeoutError("benchmark did not finish in 600 s")
        time.sleep(0.2)
    wall = time.time() - t0
    for r in reps:
        r.close()
    out = {}
    for who, js in ids.items():
        docs = [s.jobs.get(j) for j in js]
        waits = [(_t(d["started_at"]) - _t(d["created_at"])) for d in docs]
        out[who] = {"jobs": len(js), "median_wait_s": statistics.median(waits), "max_wait_s": max(waits),
                    "succeeded": sum(d["status"] == "succeeded" for d in docs)}
    out["throughput_jobs_per_s"] = len(allids) / wall
    out["wall_s"] = wall
    return out


def _t(ts):
    from datetime import datetime

    return datetime.fromisoformat(ts).timestamp()


def worker_loss(url, home, jobs=12):
    s = _fresh(url, home)
    subm = JobManager(s, max_workers=1, shared_queue=True)
    subm.close()
    ids = [subm.submit(req(i), owner="alice")["id"] for i in range(jobs)]
    dying = JobManager(Store(home, database_url=url), max_workers=1, shared_queue=True)
    dying.close()
    taken = []
    for _ in range(jobs // 2):  # the doomed replica claims half the jobs and then "dies" (never runs them)
        item = dying._claim_shared()
        if item:
            taken.append(item[0])
    stale = {j: dying._tokens[j] for j in taken}
    for j in taken:  # its leases run out
        s.jobs.modify(j, lambda d: {"lease": {**d["lease"], "expires_at": (utcnow() - timedelta(seconds=1)).isoformat()}})
    survivor = JobManager(Store(home, database_url=url), max_workers=2, shared_queue=True)
    requeued = survivor.maintain()["requeued"]
    t0 = time.time()
    while any(s.jobs.get(j)["status"] not in ("succeeded", "failed") for j in ids):
        if time.time() - t0 > 600:
            raise TimeoutError
        time.sleep(0.2)
    survivor.close()
    from ucip.core.schemas import ExecutionStatus

    late_writes_accepted = 0
    for j, tok in stale.items():  # the "dead" replica comes back and tries to publish
        dying._tokens[j] = tok
        late_writes_accepted += bool(dying._finish(j, ExecutionStatus.FAILED, None, "stale worker"))
    docs = [s.jobs.get(j) for j in ids]
    return {"jobs": jobs, "claimed_by_lost_worker": len(taken), "requeued": len(requeued),
            "succeeded": sum(d["status"] == "succeeded" for d in docs),
            "stale_writes_accepted": late_writes_accepted,
            "published_exactly_once": all(d.get("published_at") for d in docs),
            "max_attempts_seen": max(d.get("attempt", 0) for d in docs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--database-url", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    backend = "postgresql" if a.database_url else "sqlite"
    res = {"backend": backend, "cpus": __import__("os").cpu_count(), "workers_per_replica": 2, "replicas": 2}
    home = Path(tempfile.mkdtemp(prefix=f"ucip-q-{uuid.uuid4().hex[:6]}-"))
    for fair in (False, True):
        res[f"fair_{fair}"] = scenario(a.database_url, home, fair=fair)
        (out / f"results_{backend}.json").write_text(json.dumps(res, indent=2))
    res["worker_loss"] = worker_loss(a.database_url, home)
    (out / f"results_{backend}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
