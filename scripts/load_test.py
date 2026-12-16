"""Load test: start a real API server and drive it over HTTP from concurrent clients.

    python scripts/load_test.py                                   # SQLite, process isolation
    python scripts/load_test.py --database-url postgresql://ucip@127.0.0.1:5432/ucip_load
    python scripts/load_test.py --report docs/LOAD_TEST_REPORT.md --json load.json

Phases (each against the same server):

1. ``reads``: C clients issue catalog/job-list/health requests for D seconds.
2. ``jobs``: C clients submit N small engine jobs (``numerical.quad``, cache off, distinct inputs) and poll each
   to completion. Measures submit latency, end-to-end job latency and completed jobs per second.
3. ``mixed``: the read phase again while a job backlog keeps every worker busy, to show how reads degrade
   when the server is also running jobs.

Every number in the report is measured by this run on the machine it ran on. Nothing here is a
capacity guarantee: one machine, one server process, synthetic requests, client and server sharing CPUs.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import shutil
import signal
import socket
import statistics
import subprocess  # nosec B404 - starts this repository's own server with fixed arguments
import sys
import tempfile
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
READ_PATHS = ["/api/v1/engines", "/api/v1/engines/numerical", "/api/v1/jobs?limit=20", "/api/v1/health",
              "/api/v1/engines/statistical/algorithms"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _summary(lat: list[float]) -> dict:
    return {"n": len(lat), "p50_ms": 1000 * _pct(lat, 0.5), "p95_ms": 1000 * _pct(lat, 0.95),
            "p99_ms": 1000 * _pct(lat, 0.99), "max_ms": 1000 * max(lat) if lat else float("nan"),
            "mean_ms": 1000 * statistics.fmean(lat) if lat else float("nan")}


class Server:
    def __init__(self, home: Path, key: str, database_url: str | None, isolation: str, code_root: Path = ROOT,
                 shared_queue: bool = False) -> None:
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        env = {**os.environ, "UCIP_HOME": str(home), "UCIP_API_KEYS": f"{key}:admin:loadtest",
               "UCIP_RATE_PER_S": "100000", "UCIP_RATE_BURST": "100000", "PYTHONUNBUFFERED": "1"}
        env.pop("UCIP_DATABASE_URL", None)
        env["PYTHONPATH"] = str(code_root / "packages" / "ucip" / "src")
        if database_url:
            env["UCIP_DATABASE_URL"] = database_url
        env["UCIP_SHARED_QUEUE"] = "1" if shared_queue else "0"
        self.log = open(home / f"server-{self.port}.log", "w")  # noqa: SIM115 - closed in stop()
        self.proc = subprocess.Popen(  # nosec B603 - fixed argv, no shell
            [sys.executable, "-m", "ucip.cli", "serve", "--host", "127.0.0.1", "--port", str(self.port),
             "--isolation", isolation], env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.time() + 60
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited; see {home / 'server.log'}")
            try:
                if httpx.get(self.base + "/api/v1/health", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise RuntimeError("server did not start in 60 s")

    def stop(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.log.close()


def read_phase(bases: list[str], headers: dict, clients: int, duration: float, stop: threading.Event | None = None) -> dict:
    lat: list[float] = []
    by_path: dict[str, list[float]] = {p: [] for p in READ_PATHS}
    codes: Counter = Counter()
    lock = threading.Lock()
    end = time.perf_counter() + duration

    def worker(i: int) -> None:
        with httpx.Client(base_url=bases[i % len(bases)], headers=headers, timeout=30) as c:
            j = i
            while time.perf_counter() < end and not (stop and stop.is_set()):
                path = READ_PATHS[j % len(READ_PATHS)]
                j += 1
                t0 = time.perf_counter()
                try:
                    code = c.get(path).status_code
                except httpx.HTTPError as exc:
                    code = type(exc).__name__
                dt = time.perf_counter() - t0
                with lock:
                    lat.append(dt)
                    by_path[path].append(dt)
                    codes[str(code)] += 1

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    return {"clients": clients, "duration_s": wall, "requests_per_s": len(lat) / wall, "status_codes": dict(codes),
            "latency": _summary(lat), "by_path": {p: _summary(v) for p, v in by_path.items()}}


def job_phase(bases: list[str], headers: dict, clients: int, n_jobs: int, offset: int = 0,
              pids: list[int] | None = None) -> dict:
    """Job ``i`` is submitted to server ``i % len(bases)``; with ``pids``, records which server ran each job."""
    submit_lat: list[float] = []
    e2e: list[float] = []
    statuses: Counter = Counter()
    errors: Counter = Counter()
    lock = threading.Lock()
    counter = iter(range(offset, offset + n_jobs))
    counter_lock = threading.Lock()
    placement: Counter = Counter()  # (server the job was submitted to, server that ran it)

    def ran_on(job: dict) -> str:
        parts = (job.get("supervisor") or "").split(":")  # host:pid:nonce
        pid = parts[1] if len(parts) == 3 else ""
        return str(pids.index(int(pid))) if pids and pid.isdigit() and int(pid) in pids else "other"

    def worker() -> None:
        clients_by_server = [httpx.Client(base_url=b, headers=headers, timeout=60) for b in bases]
        try:
            while True:
                with counter_lock:
                    i = next(counter, None)
                if i is None:
                    return
                k = (i - offset) % len(bases)
                c = clients_by_server[k]
                body = {"algorithm_id": "quad", "use_cache": False,
                        "inputs": {"expression": "sin(x)^2 + x", "lower": 0, "upper": 1 + i / 1000}}
                t0 = time.perf_counter()
                try:
                    r = c.post("/api/v1/engines/numerical/execute", json=body)
                except httpx.HTTPError as exc:
                    with lock:
                        errors[type(exc).__name__] += 1
                    continue
                t1 = time.perf_counter()
                if r.status_code != 202:
                    with lock:
                        errors[f"submit_{r.status_code}"] += 1
                    continue
                job_id = r.json()["id"]
                status, j = "timeout", {}
                while time.perf_counter() - t0 < 120:
                    j = c.get(f"/api/v1/jobs/{job_id}").json()
                    if j["status"] not in ("queued", "running"):
                        status = j["status"]
                        break
                    time.sleep(0.02)
                t2 = time.perf_counter()
                with lock:
                    submit_lat.append(t1 - t0)
                    e2e.append(t2 - t0)
                    statuses[status] += 1
                    if pids:
                        placement[f"submitted to {k}, ran on {ran_on(j)}"] += 1
        finally:
            for cl in clients_by_server:
                cl.close()

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    done = sum(statuses.values())
    return {"clients": clients, "jobs": n_jobs, "duration_s": wall, "completed_jobs_per_s": done / wall,
            "statuses": dict(statuses), "errors": dict(errors), "submit_latency": _summary(submit_lat),
            "end_to_end_latency": _summary(e2e), "placement": dict(sorted(placement.items()))}


def scrape(bases: list[str], headers: dict) -> dict:
    """A few server-side figures from the Prometheus endpoints (sums and counts, added over servers)."""
    text = "\n".join(httpx.get(b + "/api/v1/metrics", headers=headers, timeout=10).text for b in bases)
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith(("ucip_job_queue_wait_seconds_sum", "ucip_job_queue_wait_seconds_count",
                            "ucip_job_duration_seconds_sum", "ucip_job_duration_seconds_count", "ucip_job_workers")):
            name, _, value = line.rpartition(" ")
            key = name.split("{")[0]
            out[key] = out.get(key, 0.0) + float(value)
    if out.get("ucip_job_queue_wait_seconds_count"):
        out["mean_queue_wait_s"] = out["ucip_job_queue_wait_seconds_sum"] / out["ucip_job_queue_wait_seconds_count"]
    if out.get("ucip_job_duration_seconds_count"):
        out["mean_job_run_s"] = out["ucip_job_duration_seconds_sum"] / out["ucip_job_duration_seconds_count"]
    return out


def run(args: argparse.Namespace) -> dict:
    home = Path(tempfile.mkdtemp(prefix="ucip-load-"))
    key = secrets.token_hex(16)
    headers = {"X-API-Key": key}
    if args.servers > 1 and not args.database_url:
        raise SystemExit("--servers > 1 needs --database-url (servers share one PostgreSQL store)")
    servers: list[Server] = []
    try:
        for _ in range(args.servers):
            servers.append(Server(home, key, args.database_url, args.isolation, args.code_root, args.shared_queue))
        bases, pids = [s.base for s in servers], [s.proc.pid for s in servers]
        settings = httpx.get(bases[0] + "/api/v1/admin/settings", headers=headers, timeout=10).json()
        # warm-up: start the worker pools and import the engine once per server
        job_phase(bases, headers, 2, 2 * len(bases), offset=10_000_000)
        reads = read_phase(bases, headers, args.clients, args.duration)
        jobs = job_phase(bases, headers, args.clients, args.jobs, pids=pids)
        server_side = scrape(bases, headers)

        # mixed: keep the workers busy with a backlog while measuring reads
        stop = threading.Event()
        backlog = threading.Thread(target=lambda: job_phase(bases, headers, args.clients, args.jobs, offset=20_000_000))
        backlog.start()
        time.sleep(1.0)
        mixed = read_phase(bases, headers, args.clients, args.duration, stop)
        backlog.join()
        stop.set()
        return {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=args.code_root, capture_output=True,  # nosec
                                     text=True, check=False).stdout.strip(),
            "machine": {"cpus": os.cpu_count(), "python": platform.python_version(), "platform": platform.platform()},
            "server": {"isolation": settings.get("isolation"), "job_workers": settings.get("max_workers"),
                       "servers": len(servers), "shared_queue": args.shared_queue,
                       "metadata": settings.get("storage", {}).get("metadata"),
                       "artifacts": settings.get("storage", {}).get("artifacts", {}).get("backend")},
            "label": args.label,
            "params": {"clients": args.clients, "duration_s": args.duration, "jobs": args.jobs},
            "reads": reads, "jobs": jobs, "jobs_server_side": server_side, "reads_during_jobs": mixed,
        }
    finally:
        for s in servers:
            s.stop()
        if not args.keep:
            shutil.rmtree(home, ignore_errors=True)


def _row(name: str, s: dict) -> str:
    return f"| {name} | {s['n']} | {s['p50_ms']:.1f} | {s['p95_ms']:.1f} | {s['p99_ms']:.1f} | {s['max_ms']:.1f} |"


def markdown(results: list[dict]) -> str:
    lines = ["# Load test report", "",
             "Generated by `scripts/load_test.py`. Each run starts a real `ucip serve` process and drives it over HTTP",
             "from concurrent client threads on the same machine. Every figure below was measured by that run.", "",
             "**What this does not show.** These are single-machine, single-server-process figures for synthetic",
             "requests, with the load generator competing with the server for the same CPUs. They are not a",
             "capacity guarantee, say nothing about other engines or larger inputs, and are not evidence of",
             "production readiness.", "",
             "Each client keeps one job in flight, so with more clients than job workers the end-to-end job time",
             "includes queue wait. The server-side mean run time includes the warm-up jobs, which start the",
             "forkserver (about 1.5 s once per server).", ""]
    if len(results) > 1:
        lines += ["## Summary", "", "| Run | Reads/s idle | Reads/s, workers busy | Jobs/s | Job end-to-end p50 ms | "
                  "Mean job run s (server) |", "|---|---|---|---|---|---|"]
        for r in results:
            title = r.get("label") or f"{r['server']['metadata']}, {r['server']['isolation']}"
            lines.append(f"| {title} | {r['reads']['requests_per_s']:.0f} | {r['reads_during_jobs']['requests_per_s']:.0f} | "
                         f"{r['jobs']['completed_jobs_per_s']:.1f} | {r['jobs']['end_to_end_latency']['p50_ms']:.0f} | "
                         f"{r['jobs_server_side'].get('mean_job_run_s', float('nan')):.3f} |")
        lines += [""]
    for r in results:
        sv, p = r["server"], r["params"]
        title = r.get("label") or f"{sv['metadata']} metadata, {sv['isolation']} isolation"
        lines += [f"## {title}", "",
                  f"Commit `{r['commit']}`, {r['timestamp']}. {r['machine']['cpus']} CPUs, Python {r['machine']['python']}, "
                  f"{sv.get('servers', 1)} server(s) with {sv['job_workers']} job workers each"
                  f"{', shared job queue' if sv.get('shared_queue') else ''}, artifacts on {sv['artifacts'] or 'local (not reported by this commit)'}. "
                  f"{p['clients']} client threads, {p['duration_s']:.0f} s per read phase, {p['jobs']} jobs.", "",
                  "| Phase | Requests or jobs | p50 ms | p95 ms | p99 ms | max ms |", "|---|---|---|---|---|---|",
                  _row("Reads, idle server", r["reads"]["latency"]),
                  _row("Job submit (POST execute)", r["jobs"]["submit_latency"]),
                  _row("Job end to end (submit to finished, polled every 20 ms)", r["jobs"]["end_to_end_latency"]),
                  _row("Reads while all workers are busy", r["reads_during_jobs"]["latency"]), "",
                  f"* Reads, idle server: {r['reads']['requests_per_s']:.0f} requests/s; status codes "
                  f"{r['reads']['status_codes']}.",
                  f"* Jobs: {r['jobs']['jobs']} `numerical.quad` jobs, {r['jobs']['completed_jobs_per_s']:.1f} completed/s; "
                  f"final statuses {r['jobs']['statuses']}; client errors {r['jobs']['errors'] or 'none'}"
                  + (f"; where they ran: {r['jobs']['placement']}." if r["jobs"].get("placement") else "."),
                  f"* Server side (from `/api/v1/metrics`, all jobs so far including warm-up): mean queue wait "
                  f"{r['jobs_server_side'].get('mean_queue_wait_s', float('nan')):.3f} s, mean run time "
                  f"{r['jobs_server_side'].get('mean_job_run_s', float('nan')):.3f} s per job.",
                  f"* Reads while all workers are busy: {r['reads_during_jobs']['requests_per_s']:.0f} requests/s; "
                  f"status codes {r['reads_during_jobs']['status_codes']}.", ""]
        if r["reads"].get("by_path"):
            lines += ["Reads on an idle server, by endpoint:", "", "| Endpoint | Requests | p50 ms | p95 ms | p99 ms | max ms |",
                      "|---|---|---|---|---|---|"]
            lines += [_row(f"`{path}`", s) for path, s in r["reads"]["by_path"].items()]
            lines += [""]
    lines += ["## Reproduce", "", "```bash",
              "python scripts/load_test.py --json load.json --label 'SQLite, process isolation'",
              "python scripts/load_test.py --json load.json --append --database-url postgresql://user@host:port/empty_db",
              "git worktree add /tmp/before <commit>   # to measure an earlier commit with the same script",
              "python scripts/load_test.py --json load.json --append --code-root /tmp/before",
              "python scripts/load_test.py --json load.json --render --report docs/LOAD_TEST_REPORT.md",
              "```", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clients", type=int, default=16)
    ap.add_argument("--duration", type=float, default=15.0, help="seconds per read phase")
    ap.add_argument("--jobs", type=int, default=200)
    ap.add_argument("--isolation", choices=["process", "thread"], default="process")
    ap.add_argument("--database-url", help="postgresql:// URL of an empty database (default: SQLite)")
    ap.add_argument("--json", type=Path, help="write raw results here")
    ap.add_argument("--report", type=Path, help="write a Markdown report here")
    ap.add_argument("--append", action="store_true", help="add this run to the results already in --json")
    ap.add_argument("--keep", action="store_true", help="keep the server's temporary UCIP_HOME")
    ap.add_argument("--label", help="heading for this run in the report")
    ap.add_argument("--code-root", type=Path, default=ROOT,
                    help="checkout whose packages/ucip/src the server runs (to measure another commit)")
    ap.add_argument("--servers", type=int, default=1, help="API server processes sharing one store (needs --database-url)")
    ap.add_argument("--shared-queue", action="store_true", help="run the servers with UCIP_SHARED_QUEUE=1")
    ap.add_argument("--render", action="store_true", help="only rewrite --report from the results in --json")
    args = ap.parse_args()
    if args.render:
        args.report.write_text(markdown(json.loads(args.json.read_text())))
        return
    result = run(args)
    results = [result]
    if args.append and args.json and args.json.exists():
        results = json.loads(args.json.read_text()) + results
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")
    if args.report:
        args.report.write_text(markdown(results))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
