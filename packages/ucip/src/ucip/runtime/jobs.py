"""Asynchronous job execution with priorities, caching, timeouts, cancellation and worker isolation.

Isolation modes
---------------
* ``process`` (default for the API): every job runs in a child process forked from a single-threaded
  *forkserver* that has the engine registry pre-loaded. The child gets an address-space limit
  (``RLIMIT_AS``) and CPU-time limit; the supervisor kills it on timeout or cancellation. A crash
  in scientific native code cannot take down the API.
* ``thread``: in-process execution with cooperative cancellation (used by tests, the SDK and
  notebooks). Timeouts are cooperative in this mode.
"""

from __future__ import annotations

import itertools
import json
import logging
import multiprocessing as mp
import os
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

from ucip.core.registry import EngineRegistry, get_registry
from ucip.core.schemas import EngineRequest, EngineResult, ExecutionContext, ExecutionStatus, new_id, utcnow
from ucip.core.serialization import stable_hash, to_jsonable
from ucip.runtime.datasets import DatasetRegistry, resolve_refs
from ucip.runtime.store import Store, get_store

log = logging.getLogger(__name__)
LARGE_OUTPUT_BYTES = 2 * 1024 * 1024
TERMINAL = {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED, ExecutionStatus.TIMED_OUT}


def _child_main(conn, request_json: str, execution_id: str, memory_mb: int | None, cpu_s: float | None) -> None:
    """Entry point of an isolated worker process."""
    try:
        import resource

        if memory_mb:
            lim = int(memory_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        if cpu_s:
            c = int(cpu_s) + 1
            resource.setrlimit(resource.RLIMIT_CPU, (c, c + 1))
    except (ImportError, ValueError, OSError):
        pass
    try:
        req = EngineRequest.model_validate_json(request_json)
        reg = get_registry()

        def progress(frac: float, msg: str) -> None:
            try:
                conn.send(("progress", frac, msg))
            except (BrokenPipeError, OSError):
                pass

        ctx = ExecutionContext(execution_id=execution_id, seed=req.seed, timeout_s=req.timeout_s, progress_cb=progress)
        res = reg.get(req.engine_id).execute(req, ctx)
        conn.send(("result", res.model_dump_json()))
    except MemoryError:
        conn.send(("error", "MemoryError: worker exceeded its memory limit"))
    except BaseException as exc:  # noqa: BLE001 - report everything back to the supervisor
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


_mp_ctx = None
_mp_lock = threading.Lock()


def _mp_context():
    global _mp_ctx
    with _mp_lock:
        if _mp_ctx is None:
            method = os.environ.get("UCIP_MP_START", "forkserver")
            if method not in mp.get_all_start_methods():
                method = "spawn"
            ctx = mp.get_context(method)
            if method == "forkserver":
                ctx.set_forkserver_preload(["ucip.runtime._preload"])
            _mp_ctx = ctx
        return _mp_ctx


class JobManager:
    def __init__(self, store: Store | None = None, registry: EngineRegistry | None = None, *, max_workers: int | None = None,
                 isolation: str = "thread", default_timeout_s: float = 600.0, max_queue: int = 1000,
                 default_memory_mb: int | None = 4096) -> None:
        self.store = store or get_store()
        self.registry = registry or get_registry()
        self.datasets = DatasetRegistry(self.store)
        self.isolation = isolation
        self.default_timeout_s = default_timeout_s
        self.default_memory_mb = default_memory_mb
        self.max_queue = max_queue
        self._q: queue.PriorityQueue = queue.PriorityQueue()
        self._seq = itertools.count()
        self._cancel: dict[str, threading.Event] = {}
        self._listeners: dict[str, list[Callable[[dict[str, Any]], None]]] = {}
        self._running: set[str] = set()
        self._stats = {"submitted": 0, "succeeded": 0, "failed": 0, "cancelled": 0, "timed_out": 0, "cache_hits": 0,
                       "total_runtime_s": 0.0}
        self._lock = threading.Lock()
        self._threads = []
        n = max_workers or max(2, (os.cpu_count() or 2))
        for i in range(n):
            t = threading.Thread(target=self._worker, name=f"ucip-worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)
        self.max_workers = n

    # --------------------------------------------------------------- public
    def submit(self, request: EngineRequest, *, owner: str | None = None, priority: int = 5, project_id: str | None = None,
               memory_mb: int | None = None, parent: str | None = None) -> dict[str, Any]:
        engine = self.registry.get(request.engine_id)
        if not engine.enabled:
            raise PermissionError(f"engine '{request.engine_id}' is disabled")
        algo_md = engine.algorithm_metadata(engine._algo(request.algorithm_id))
        if self._q.qsize() >= self.max_queue:
            raise RuntimeError("job queue is full; try again later")
        used: list[str] = list(request.dataset_refs)
        inputs = resolve_refs(request.inputs, datasets=self.datasets, used=used)
        params = resolve_refs(request.parameters, datasets=self.datasets, used=used)
        resolved = request.model_copy(update={"inputs": inputs, "parameters": params, "dataset_refs": sorted(set(used))})
        cache_key = stable_hash({"e": engine.id, "v": engine.version, "a": request.algorithm_id, "i": inputs, "p": params,
                                 "s": request.seed})
        job_id = new_id("job")
        job = {"id": job_id, "engine_id": request.engine_id, "algorithm_id": request.algorithm_id, "status": "queued",
               "progress": 0.0, "message": "queued", "request": request.model_dump(mode="json"), "owner": owner,
               "priority": priority, "experiment_id": request.experiment_id, "project_id": project_id,
               "cache_key": cache_key, "parent": parent, "created_at": utcnow().isoformat(), "result": None,
               "resources": engine.estimate_resources(request.algorithm_id, {**inputs, **params}).model_dump()}
        cacheable = request.use_cache and (algo_md.deterministic or request.seed is not None)
        if cacheable and (hit := self.store.cache_get(cache_key)):
            prev = self.store.jobs.get(hit)
            if prev and prev.get("status") == "succeeded":
                job.update(status="succeeded", progress=1.0, message="cache hit", result=prev["result"], cached_from=hit,
                           started_at=job["created_at"], ended_at=utcnow().isoformat())
                job["result"]["cached"] = True
                self.store.jobs.put(job)
                with self._lock:
                    self._stats["cache_hits"] += 1
                    self._stats["submitted"] += 1
                return job
        self.store.jobs.put(job)
        self._cancel[job_id] = threading.Event()
        with self._lock:
            self._stats["submitted"] += 1
        self._q.put((priority, next(self._seq), job_id, resolved.model_dump_json(), cacheable, memory_mb))
        return job

    def run_sync(self, request: EngineRequest, **kw: Any) -> dict[str, Any]:
        job = self.submit(request, **kw)
        return self.wait(job["id"])

    def wait(self, job_id: str, timeout: float | None = None) -> dict[str, Any]:
        t0 = time.time()
        while True:
            job = self.get(job_id)
            if job["status"] in {s.value for s in TERMINAL}:
                return job
            if timeout is not None and time.time() - t0 > timeout:
                return job
            time.sleep(0.02)

    def get(self, job_id: str) -> dict[str, Any]:
        job = self.store.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job["status"] in {s.value for s in TERMINAL}:
            return job
        ev = self._cancel.get(job_id)
        if ev:
            ev.set()
        if job["status"] == "queued":
            self._finish(job_id, ExecutionStatus.CANCELLED, None, "cancelled before start")
        return self.get(job_id)

    def subscribe(self, job_id: str, fn: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.setdefault(job_id, []).append(fn)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            s = dict(self._stats)
        s.update(queued=self._q.qsize(), running=len(self._running), workers=self.max_workers, isolation=self.isolation)
        return s

    # -------------------------------------------------------------- internals
    def _emit(self, job_id: str, event: dict[str, Any]) -> None:
        for fn in list(self._listeners.get(job_id, [])):
            try:
                fn(event)
            except Exception:  # listener errors must not break execution
                pass

    def _progress(self, job_id: str, frac: float, msg: str) -> None:
        try:
            self.store.jobs.update(job_id, progress=round(frac, 4), message=msg)
        except KeyError:
            return
        self._emit(job_id, {"type": "progress", "job_id": job_id, "progress": frac, "message": msg})

    def _worker(self) -> None:
        while True:
            _, _, job_id, req_json, cacheable, memory_mb = self._q.get()
            try:
                job = self.store.jobs.get(job_id)
                if job is None or job["status"] != "queued":
                    continue
                self._running.add(job_id)
                self.store.jobs.update(job_id, status="running", started_at=utcnow().isoformat(), message="running")
                self._emit(job_id, {"type": "status", "job_id": job_id, "status": "running"})
                req = EngineRequest.model_validate_json(req_json)
                timeout = req.timeout_s or self.default_timeout_s
                if self.isolation == "process":
                    status, result, err = self._run_process(job_id, req_json, req, timeout, memory_mb or self.default_memory_mb)
                else:
                    status, result, err = self._run_thread(job_id, req, timeout)
                if result is not None:
                    result = self._externalize_large(result, job.get("owner"))
                self._finish(job_id, status, result, err)
                if status == ExecutionStatus.SUCCEEDED and cacheable:
                    self.store.cache_put(job["cache_key"], job_id)
            except Exception as exc:  # pragma: no cover - defensive
                log.exception("job %s crashed", job_id)
                self._finish(job_id, ExecutionStatus.FAILED, None, f"internal error: {exc}")
            finally:
                self._running.discard(job_id)
                self._q.task_done()

    def _run_thread(self, job_id: str, req: EngineRequest, timeout: float):
        ev = self._cancel[job_id]
        ctx = ExecutionContext(execution_id=job_id, seed=req.seed, timeout_s=timeout, cancel_flag=ev,
                               progress_cb=lambda f, m: self._progress(job_id, f, m))
        res = self.registry.get(req.engine_id).execute(req, ctx)
        return res.status, res.model_dump(mode="json"), "; ".join(res.errors) or None

    def _run_process(self, job_id: str, req_json: str, req: EngineRequest, timeout: float, memory_mb: int | None):
        ctx = _mp_context()
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_child_main, args=(child_conn, req_json, job_id, memory_mb, timeout * 2), daemon=True)
        proc.start()
        child_conn.close()
        t0 = time.time()
        ev = self._cancel[job_id]
        try:
            while True:
                if ev.is_set():
                    proc.kill()
                    return ExecutionStatus.CANCELLED, None, "cancelled by user"
                if time.time() - t0 > timeout:
                    proc.kill()
                    return ExecutionStatus.TIMED_OUT, None, f"exceeded time limit of {timeout:.0f}s"
                if parent_conn.poll(0.05):
                    try:
                        msg = parent_conn.recv()
                    except EOFError:
                        proc.join(1)
                        return ExecutionStatus.FAILED, None, f"worker exited unexpectedly (code {proc.exitcode})"
                    if msg[0] == "progress":
                        self._progress(job_id, msg[1], msg[2])
                    elif msg[0] == "result":
                        res = json.loads(msg[1])
                        return ExecutionStatus(res["status"]), res, "; ".join(res.get("errors", [])) or None
                    else:
                        return ExecutionStatus.FAILED, None, msg[1]
                elif not proc.is_alive() and not parent_conn.poll(0):
                    return ExecutionStatus.FAILED, None, f"worker exited unexpectedly (code {proc.exitcode}); possible memory limit"
        finally:
            parent_conn.close()
            proc.join(1)
            if proc.is_alive():
                proc.kill()

    def _externalize_large(self, result: dict[str, Any], owner: str | None) -> dict[str, Any]:
        """Move very large outputs into artifact storage and keep a reference in the job record."""
        blob = json.dumps(result.get("outputs", {})).encode()
        if len(blob) <= LARGE_OUTPUT_BYTES:
            return result
        art = self.store.put_artifact(blob, f"{result.get('execution_id', 'result')}-outputs.json", "application/json",
                                      "full outputs (externalized because of size)", owner=owner)
        outs = result.get("outputs", {})
        summary = {k: (v if len(json.dumps(v)) < 2000 else f"<{type(v).__name__} stored in artifact>") for k, v in outs.items()}
        result["outputs"] = {**summary, "$artifact": art.id}
        result.setdefault("artifacts", []).append(art.model_dump(mode="json"))
        result.setdefault("warnings", []).append(f"outputs larger than {LARGE_OUTPUT_BYTES} bytes stored as artifact {art.id}")
        return result

    def _finish(self, job_id: str, status: ExecutionStatus, result: dict[str, Any] | None, err: str | None) -> None:
        job = self.store.jobs.get(job_id) or {}
        started = job.get("started_at")
        runtime = None
        if started:
            from datetime import datetime

            runtime = (utcnow() - datetime.fromisoformat(started)).total_seconds()
        self.store.jobs.update(job_id, status=status.value, result=to_jsonable(result), error=err, ended_at=utcnow().isoformat(),
                               progress=1.0 if status == ExecutionStatus.SUCCEEDED else job.get("progress", 0.0),
                               message=status.value, runtime_s=runtime)
        with self._lock:
            key = status.value if status.value in self._stats else None
            if key:
                self._stats[key] += 1
            if runtime:
                self._stats["total_runtime_s"] += runtime
        self._cancel.pop(job_id, None)
        self._emit(job_id, {"type": "status", "job_id": job_id, "status": status.value, "error": err})
        self._listeners.pop(job_id, None)


def result_of(job: dict[str, Any]) -> EngineResult:
    return EngineResult.model_validate(job["result"])
