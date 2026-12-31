"""Asynchronous job execution with priorities, caching, timeouts, cancellation and worker isolation.

Isolation modes
---------------
* ``process`` (default for the API, CLI server and MCP server): every job runs in a child process
  forked from a single-threaded *forkserver* that has the engine registry pre-loaded. The child
  runs in its own process group with an address-space limit (``RLIMIT_AS``), a CPU-time limit
  (twice the wall-clock timeout) and a cap on numeric-library threads. The supervisor kills the
  whole group on timeout or cancellation, and classifies abnormal exits (memory limit, CPU limit,
  native crash) into ``failure_kind``. A crash in scientific native code cannot take down the API.
  The limits applied are recorded on the job under ``limits``.
* ``thread``: in-process execution with cooperative cancellation (used by tests, the SDK and
  notebooks). Timeouts are cooperative in this mode.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import queue
import re
import threading
import time
from collections.abc import Callable
from typing import Any

from ucip.core.registry import EngineRegistry, get_registry
from ucip.core.schemas import (
    ComputationalArtifact,
    EngineRequest,
    EngineResult,
    ExecutionContext,
    ExecutionStatus,
    new_id,
    utcnow,
)
from ucip.core.serialization import MAX_OUTPUT_ELEMENTS, ordered_hash, stable_hash, to_jsonable
from ucip.runtime import leases, metrics
from ucip.runtime.datasets import DatasetRegistry, resolve_refs
from ucip.runtime.mp import worker_context
from ucip.runtime.store import Store, get_store
from ucip.runtime.tasks import HEARTBEAT_INTERVAL_S, supervisor_alive, supervisor_tag

log = logging.getLogger(__name__)
LARGE_OUTPUT_BYTES = 2 * 1024 * 1024
TERMINAL = {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED, ExecutionStatus.TIMED_OUT}


def _vm_size_mb() -> int | None:
    """Current virtual address-space size of this process in MB (Linux), or None."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmSize:"):
                    return int(line.split()[1]) // 1024 + 1
    except OSError:
        return None
    return None


_THREADPOOL_CONTROLLER: Any = None


def threadpool_controller() -> Any:
    """One ``threadpoolctl`` controller per process; creating it scans every loaded library (about 10 ms).

    The forkserver creates it once (see ``_preload``) and forked workers inherit it.
    """
    global _THREADPOOL_CONTROLLER
    if _THREADPOOL_CONTROLLER is None:
        try:
            from threadpoolctl import ThreadpoolController
        except ImportError:
            return None
        _THREADPOOL_CONTROLLER = ThreadpoolController()
    return _THREADPOOL_CONTROLLER


def deny_network() -> str:
    """Cut this process off from the network. Returns how: ``namespace`` (an empty network namespace, which
    the kernel enforces; only loopback, which is down) or ``python-guard`` (socket creation for internet
    families refused inside Python; native code could bypass it, so the limits record says which applied)."""
    import socket

    how = "python-guard"
    for flags in (getattr(os, "CLONE_NEWNET", 0), getattr(os, "CLONE_NEWNET", 0) | getattr(os, "CLONE_NEWUSER", 0)):
        if not flags or not hasattr(os, "unshare"):
            break
        try:
            os.unshare(flags)
            how = "namespace"
            break
        except OSError:
            continue
    real = socket.socket

    class _Guarded(real):  # type: ignore[misc, valid-type]
        def __init__(self, family=-1, type=-1, proto=-1, fileno=None):  # noqa: A002 - socket's own signature
            fam = socket.AF_INET if family == -1 else family
            if fileno is None and fam in (socket.AF_INET, socket.AF_INET6):
                raise PermissionError("network access is disabled for this job (external access requires approval)")
            super().__init__(family, type, proto, fileno)

    socket.socket = _Guarded  # type: ignore[misc]
    socket.create_connection = lambda *a, **k: (_ for _ in ()).throw(  # type: ignore[assignment]
        PermissionError("network access is disabled for this job (external access requires approval)"))
    return how


def _child_main(conn, request_json: str, execution_id: str, memory_mb: int | None, cpu_s: float | None,
                threads: int | None = None, max_output_elements: int | None = None,
                allow_network: bool = False) -> None:
    """Entry point of an isolated worker process."""
    try:
        os.setsid()  # own process group: the supervisor kills helpers this job starts along with it
    except OSError:
        pass
    # load engines before the memory limit applies: the forkserver normally preloaded them (cheap no-op),
    # but if another component started the forkserver without the preload they are loaded here
    get_registry()
    baseline_mb = _vm_size_mb()
    applied: dict[str, Any] = {"baseline_mb": baseline_mb,
                               "network": "allowed (approved external access)" if allow_network else deny_network()}
    try:
        import resource

        if memory_mb:
            # the budget is on top of the warm worker's own address space (preloaded engines and libraries),
            # so a job gets the memory it asked for whatever the platform has preloaded
            lim_mb = int(memory_mb) + (baseline_mb or 0)
            resource.setrlimit(resource.RLIMIT_AS, (lim_mb * 1024 * 1024, lim_mb * 1024 * 1024))
            applied["address_space_limit_mb"] = lim_mb
        if cpu_s:
            c = int(cpu_s) + 1
            resource.setrlimit(resource.RLIMIT_CPU, (c, c + 1))
    except (ImportError, ValueError, OSError):
        pass
    try:
        conn.send(("limits", applied))
    except (BrokenPipeError, OSError):
        return
    if threads:
        # numeric libraries were imported by the forkserver, so environment variables are too late here
        controller = threadpool_controller()
        if controller is not None:
            controller.limit(limits=int(threads))
    try:
        req = EngineRequest.model_validate_json(request_json)
        reg = get_registry()

        def progress(frac: float, msg: str) -> None:
            try:
                conn.send(("progress", frac, msg))
            except (BrokenPipeError, OSError):
                pass

        def sink(name: str, data: bytes, media_type: str, description: str) -> ComputationalArtifact:
            """Artifacts produced in the worker go to the supervisor, which writes them to the store."""
            import hashlib

            art = ComputationalArtifact(name=name, media_type=media_type, sha256=hashlib.sha256(data).hexdigest(),
                                        size_bytes=len(data), description=description)
            art.uri = f"ucip-artifact://{art.sha256}"
            conn.send(("artifact", art.id, name, data, media_type, description))
            return art

        ctx = ExecutionContext(execution_id=execution_id, seed=req.seed, timeout_s=req.timeout_s, progress_cb=progress,
                               artifact_sink=sink, max_output_elements=max_output_elements)
        res = reg.get(req.engine_id).execute(req, ctx)
        import resource as _r
        conn.send(("usage", {"peak_rss_mb": _r.getrusage(_r.RUSAGE_SELF).ru_maxrss / 1024}))  # Linux: KiB
        conn.send(("result", res.model_dump_json()))
    except MemoryError:
        conn.send(("error", "MemoryError: worker exceeded its memory limit"))
    except BaseException as exc:  # noqa: BLE001 - report everything back to the supervisor
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def classify_exit(exitcode: int | None, memory_mb: int | None, cpu_s: float | None) -> tuple[str, str]:
    """Explain why an isolated worker died without reporting a result: (failure_kind, message)."""
    import signal

    mem = f"{memory_mb} MB memory budget" if memory_mb else "memory limit"
    if exitcode is None:
        return "crash", "worker ended without an exit code"
    if exitcode == -signal.SIGXCPU:
        return "cpu_limit", f"exceeded the CPU-time limit of {cpu_s:.0f}s" if cpu_s else "exceeded the CPU-time limit"
    if exitcode == -signal.SIGKILL:
        return "memory_limit", "killed by SIGKILL (usually the operating system's out-of-memory killer)"
    if exitcode == -signal.SIGABRT and memory_mb:
        return "memory_limit", f"aborted (SIGABRT); this usually means a native allocation failed under the {mem}"
    if exitcode == -signal.SIGSEGV:
        return "crash", "crashed with a segmentation fault in native code; the server was not affected"
    if exitcode < 0:
        return "crash", f"terminated by signal {-exitcode}"
    if memory_mb and exitcode == 1:
        return "memory_limit", (f"exited with code 1 without a result; the {mem} may be too small "
                                "(an allocation can fail before the error is reported)")
    return "crash", f"worker exited with code {exitcode} without a result"


def execution_identity(engine, algorithm_id: str, payload: dict[str, Any], *, owner: str | None,
                       project_id: str | None) -> dict[str, Any]:
    """Everything besides inputs that determines a result or who may reuse it (part of the cache key)."""
    from ucip.core.engine import package_version
    from ucip.discovery.scoring import SCORING_POLICY
    from ucip.evaluation.policy import BY_ID
    from ucip.evidence.compare import COMPARE_POLICY

    spec = engine._algo(algorithm_id)
    return {"implementation": implementation_fingerprint(type(engine), algorithm_id),
            "dependencies": {p: package_version(p) for p in sorted({"numpy", "scipy", *spec.requires})},
            "backend": str(payload.get("backend") or spec.backend),
            "precision": str(payload.get("precision") or payload.get("dtype") or "float64"),
            "scientific_policy": [SCORING_POLICY, *sorted(BY_ID), COMPARE_POLICY],
            "scope": {"owner": owner, "project_id": project_id}}


_FINGERPRINTS: dict[tuple[type, str], str] = {}


def ucip_module_closure(module_name: str) -> dict[str, str]:
    """Module name -> source file for ``module_name`` and every ``ucip`` module it imports, transitively.

    Imports are read from the source (``ast``), so imports inside functions count too. Only modules of the ucip
    package are followed; third-party code is covered by the dependency versions in the execution identity.
    """
    import ast
    import importlib.util

    seen: dict[str, str] = {}
    todo = [module_name]
    while todo:
        name = todo.pop()
        if name in seen or not (name == "ucip" or name.startswith("ucip.")):
            continue
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        if spec is None or not spec.origin or not spec.origin.endswith(".py"):
            continue
        seen[name] = spec.origin
        is_pkg = spec.submodule_search_locations is not None
        package = name if is_pkg else name.rpartition(".")[0]
        with open(spec.origin, "rb") as fh:
            tree = ast.parse(fh.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                todo += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = package.split(".")
                    parts = parts[: len(parts) - (node.level - 1)]
                    base = ".".join(parts + ([base] if base else []))
                todo.append(base)
                todo += [f"{base}.{a.name}" for a in node.names]  # "from pkg import submodule"
    return seen


_CLOSURE_DIGESTS: dict[str, str] = {}


def _module_closure_digest(module_name: str) -> str:
    if module_name not in _CLOSURE_DIGESTS:
        import hashlib

        h = hashlib.sha256()
        for name, path in sorted(ucip_module_closure(module_name).items()):
            with open(path, "rb") as fh:
                h.update(name.encode() + b"\0" + hashlib.sha256(fh.read()).digest())
        _CLOSURE_DIGESTS[module_name] = h.hexdigest()
    return _CLOSURE_DIGESTS[module_name]


def implementation_fingerprint(engine_cls: type, algorithm_id: str) -> str:
    """SHA-256 of the algorithm function source and of the engine module together with every ucip module it
    imports, transitively (cached per process). A change to a shared helper (``engines._shared``, safe expression
    parsing, result checks) therefore changes the fingerprint and the cache key, not only an edit to the engine."""
    key = (engine_cls, algorithm_id)
    if key not in _FINGERPRINTS:
        import hashlib
        import inspect

        h = hashlib.sha256()
        try:
            h.update(_module_closure_digest(engine_cls.__module__).encode())
            h.update(inspect.getsource(engine_cls._algorithms[algorithm_id].func).encode())
        except (OSError, TypeError):  # frozen or dynamically defined code: fall back to the qualified name
            h.update(f"{engine_cls.__module__}.{engine_cls.__qualname__}:{algorithm_id}".encode())
        _FINGERPRINTS[key] = h.hexdigest()
    return _FINGERPRINTS[key]


def _result_failure_kind(status: ExecutionStatus, result: dict[str, Any] | None) -> str | None:
    """failure_kind for a job whose engine reported back (as opposed to a worker that died)."""
    if status == ExecutionStatus.SUCCEEDED:
        return None
    if status == ExecutionStatus.TIMED_OUT:
        return "timeout"
    if status == ExecutionStatus.CANCELLED:
        return "cancelled"
    errors = " ".join((result or {}).get("errors", []))
    if "MemoryError" in errors:
        return "memory_limit"
    if "InputValidationError" in errors:
        return "invalid_input"
    return "error"


def _kill_group(proc) -> None:
    import signal

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.kill()
    except (ProcessLookupError, OSError, ValueError):
        pass


class JobManager:
    def __init__(self, store: Store | None = None, registry: EngineRegistry | None = None, *, max_workers: int | None = None,
                 isolation: str = "thread", default_timeout_s: float = 600.0, max_queue: int = 1000,
                 default_memory_mb: int | None = 4096, max_memory_mb: int | None = None,
                 worker_threads: int | None = None, max_output_elements: int | None = None,
                 shared_queue: bool | None = None, max_queued_per_owner: int | None = None,
                 lease_s: float | None = None, max_attempts: int | None = None, fair: bool = True) -> None:
        self.store = store or get_store()
        # admission: a cap on one submitter's waiting jobs, so a burst from one owner cannot fill the whole queue
        env_cap = os.environ.get("UCIP_MAX_QUEUED_PER_OWNER")
        self.max_queued_per_owner = max_queued_per_owner or (int(env_cap) if env_cap else None)
        self.lease_s = lease_s or leases.LEASE_S
        self.max_attempts = max_attempts or leases.MAX_ATTEMPTS
        self.fair = fair
        self._tokens: dict[str, int] = {}  # fencing token of each shared-queue job this process runs
        # Shared queue: jobs wait in the store and any process using it (other replicas included) may run them.
        # Otherwise jobs wait in this process's memory and only it runs them.
        self.shared_queue = (os.environ.get("UCIP_SHARED_QUEUE", "").lower() in ("1", "true", "yes")
                             if shared_queue is None else shared_queue)
        self.queue_poll_s = float(os.environ.get("UCIP_QUEUE_POLL_S", "0.25"))
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.registry = registry or get_registry()
        self.datasets = DatasetRegistry(self.store)
        self.isolation = isolation
        self.default_timeout_s = default_timeout_s
        self.default_memory_mb = default_memory_mb
        self.max_memory_mb = max_memory_mb or int(os.environ.get("UCIP_MAX_JOB_MEMORY_MB", "16384"))
        self.max_queue = max_queue
        self.max_output_elements = max_output_elements or MAX_OUTPUT_ELEMENTS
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
        # Heartbeat, so replicas sharing a database can tell a live supervisor from a dead one (see recover_orphans).
        self.store.heartbeat(supervisor_tag())
        self._hb_stop = threading.Event()
        self._background = [threading.Thread(target=self._heartbeat_loop, name="ucip-heartbeat", daemon=True)]
        if self.shared_queue:
            self._background.append(threading.Thread(target=self._cancel_watch_loop, name="ucip-cancel-watch",
                                                     daemon=True))
        for t in self._background:
            t.start()
        # numeric threads per isolated worker: share the CPUs between concurrent jobs instead of oversubscribing
        env_threads = os.environ.get("UCIP_WORKER_THREADS")
        self.worker_threads = worker_threads or (int(env_threads) if env_threads else max(1, (os.cpu_count() or 1) // n))

    def close(self, wait_s: float = 0.0) -> bool:
        """Stop taking new jobs and stop the heartbeat; jobs already running (and local jobs already queued) finish.

        With ``wait_s`` > 0, wait up to that long for every thread of this manager to exit, so its store can be
        closed safely afterwards. Returns whether all of them have exited."""
        self._stop.set()
        self._hb_stop.set()
        self._wake.set()
        if not self.shared_queue:
            for _ in self._threads:  # one end marker per worker, after any job already queued
                self._q.put((math.inf, next(self._seq), None, None, False, None))
        deadline = time.monotonic() + max(0.0, wait_s)
        for t in [*self._threads, *self._background]:
            if wait_s > 0:
                t.join(max(0.0, deadline - time.monotonic()))
        return not any(t.is_alive() for t in [*self._threads, *self._background])

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.wait(min(HEARTBEAT_INTERVAL_S, self.lease_s / 3)):
            try:
                self.store.heartbeat(supervisor_tag())
                for job_id, token in list(self._tokens.items()):
                    if not leases.renew(self.store, job_id, token, self.lease_s):
                        metrics.LEASES_LOST.inc()
                if self.shared_queue:
                    self.maintain()
            except Exception:  # a database hiccup must not kill the job manager; the next beat retries
                log.warning("heartbeat write failed", exc_info=True)

    def maintain(self) -> dict[str, Any]:
        """Return jobs whose worker vanished (expired lease) to the queue, or fail them after ``max_attempts``,
        and publish finished jobs whose worker died between persisting the result and publishing it."""
        out = leases.reap_expired(self.store, max_attempts=self.max_attempts)
        if out["requeued"]:
            metrics.JOB_RETRIES.inc(len(out["requeued"]), reason="worker_lost")
            self._wake.set()
        out["published"] = leases.publish_pending(self.store)
        return out

    # --------------------------------------------------------------- public
    def submit(self, request: EngineRequest, *, owner: str | None = None, priority: int = 5, project_id: str | None = None,
               memory_mb: int | None = None, parent: str | None = None, reproduction_of: str | None = None) -> dict[str, Any]:
        engine = self.registry.get(request.engine_id)
        if not engine.enabled:
            raise PermissionError(f"engine '{request.engine_id}' is disabled")
        algo_md = engine.algorithm_metadata(engine._algo(request.algorithm_id))
        if algo_md.approval_required and algo_md.approval_required not in request.approvals:
            raise PermissionError(f"{request.engine_id}.{request.algorithm_id} needs the '{algo_md.approval_required}' "
                                  "approval, which a person must grant on the request")
        if memory_mb is not None and not (64 <= memory_mb <= self.max_memory_mb):
            raise ValueError(f"memory_mb must be between 64 and {self.max_memory_mb}")
        if self._queued_count() >= self.max_queue:
            metrics.JOBS_REJECTED.inc(reason="queue_full")
            raise RuntimeError("job queue is full; try again later")
        if self.max_queued_per_owner is not None and self._queued_for(owner) >= self.max_queued_per_owner:
            metrics.JOBS_REJECTED.inc(reason="owner_quota")
            raise RuntimeError(f"admission refused: {self.max_queued_per_owner} jobs of this owner are already waiting")
        used: list[str] = list(request.dataset_refs)
        inputs = resolve_refs(request.inputs, datasets=self.datasets, used=used)
        params = resolve_refs(request.parameters, datasets=self.datasets, used=used)
        resolved = request.model_copy(update={"inputs": inputs, "parameters": params, "dataset_refs": sorted(set(used))})
        identity = execution_identity(engine, request.algorithm_id, {**inputs, **params}, owner=owner,
                                      project_id=project_id)
        # the key covers what can change a result or who may see it: inputs, parameters, seed (None differs from 0),
        # implementation and dependency fingerprints, backend, precision, scientific policy and authorised scope
        # inputs and parameters hashed with their key order: algorithms read it (see ordered_hash)
        cache_key = stable_hash({"e": engine.id, "v": engine.version, "a": request.algorithm_id, "i": ordered_hash(inputs),
                                 "p": ordered_hash(params), "s": request.seed, "id": identity})
        job_id = new_id("job")
        job = {"id": job_id, "engine_id": request.engine_id, "algorithm_id": request.algorithm_id, "status": "queued",
               "progress": 0.0, "message": "queued", "request": request.model_dump(mode="json"), "owner": owner,
               "priority": priority, "experiment_id": request.experiment_id, "project_id": project_id,
               "cache_key": cache_key, "identity": identity, "parent": parent, "created_at": utcnow().isoformat(), "result": None,
               "supervisor": supervisor_tag(), "reproduction_of": reproduction_of,
               "trace": metrics.current_trace_carrier() or None,
               "resources": engine.estimate_resources(request.algorithm_id, {**inputs, **params}).model_dump()}
        # live external reads are never served from (or written to) the cache
        cacheable = request.use_cache and not algo_md.approval_required and (algo_md.deterministic or request.seed is not None)
        if cacheable and (hit := self.store.cache_get(cache_key)):
            prev = self.store.jobs.get(hit)
            # access is rechecked on every hit: the cached run must belong to the same owner and project
            in_scope = prev is not None and prev.get("owner") == owner and prev.get("project_id") == project_id
            if prev and in_scope and prev.get("status") == "succeeded":
                job.update(status="succeeded", progress=1.0, message="cache hit", result=prev["result"], cached_from=hit,
                           produced_by=prev.get("produced_by") or hit, outputs_hash=prev.get("outputs_hash"),
                           started_at=job["created_at"], ended_at=utcnow().isoformat())
                job["result"]["cached"] = True
                self.store.jobs.put(job)
                with self._lock:
                    self._stats["cache_hits"] += 1
                    self._stats["submitted"] += 1
                metrics.JOBS_SUBMITTED.inc(engine=request.engine_id, algorithm=request.algorithm_id)
                metrics.JOB_CACHE_HITS.inc(engine=request.engine_id)
                return job
        job["queue"] = {"shared": self.shared_queue, "cacheable": cacheable, "memory_mb": memory_mb}
        job["shared_queue"] = self.shared_queue  # top level, so claimers can filter on it in SQL
        self.store.jobs.put(job)
        if not self.shared_queue:  # with the shared queue the process that claims the job creates its event
            self._cancel[job_id] = threading.Event()
        with self._lock:
            self._stats["submitted"] += 1
        metrics.JOBS_SUBMITTED.inc(engine=request.engine_id, algorithm=request.algorithm_id)
        if self.shared_queue:
            self._wake.set()  # a local worker can start at once; other processes find it on their next poll
        else:
            self._q.put((priority, next(self._seq), job_id, resolved.model_dump_json(), cacheable, memory_mb))
        return job

    def _queued_for(self, owner: str | None) -> int:
        with self.store.db.connection() as c:
            n = 0
            for (payload,) in c.execute("SELECT payload FROM jobs WHERE status='queued'").fetchall():
                n += json.loads(payload).get("owner") == owner
        return n

    def _queued_count(self) -> int:
        return self.store.jobs.count(status="queued") if self.shared_queue else self._q.qsize()

    def recover_orphans(self) -> int:
        """Mark jobs left queued or running by a previous server process as failed (interrupted).

        The in-memory queue does not survive a restart, so such jobs would otherwise never finish.
        Call once at startup, before submitting new work.
        """
        n = 0
        for st in ("queued", "running"):
            for job in self.store.jobs.list(status=st, limit=100_000):
                if st == "running" and job.get("lease"):
                    continue  # leased (shared queue): an expired lease is requeued or failed by maintain()
                if job["id"] in self._cancel or supervisor_alive(job.get("supervisor"), self.store):
                    continue  # still owned by this or another live process
                if st == "queued" and (job.get("queue") or {}).get("shared") and self.shared_queue:
                    continue  # waiting in the shared queue, which survives restarts: it will still run
                self.store.jobs.update(job["id"], status=ExecutionStatus.FAILED.value, failure_kind="interrupted",
                                       error="interrupted: the server stopped before this job finished; resubmit it",
                                       message="failed", ended_at=utcnow().isoformat())
                n += 1
        return n

    def reproduce(self, job_id: str, *, owner: str | None = None) -> dict[str, Any]:
        """Re-run a finished job from its recorded request with the cache off.

        The new job carries ``reproduction_of``. When it finishes it gets a ``reproduction`` verdict
        (identical output hash or not), and the original job lists it under ``reproductions``.
        """
        orig = self.get(job_id)
        if orig["status"] != ExecutionStatus.SUCCEEDED.value:
            raise ValueError(f"only succeeded jobs can be reproduced (job {job_id} is {orig['status']})")
        # an approval covers one run: a reproduction of a live read must be approved again
        req = EngineRequest.model_validate({**orig["request"], "use_cache": False, "approvals": []})
        return self.submit(req, owner=owner, priority=orig.get("priority", 5), reproduction_of=job_id,
                           memory_mb=(orig.get("limits") or {}).get("memory_mb"))

    def _record_reproduction(self, job_id: str, orig_id: str, status: ExecutionStatus, outputs_hash: str | None,
                             result: dict[str, Any] | None = None) -> None:
        from ucip.evidence import compare as C

        orig = self.store.jobs.get(orig_id)
        if orig is None:
            return
        original_hash = orig.get("outputs_hash") or stable_hash((orig.get("result") or {}).get("outputs"))
        identical = status == ExecutionStatus.SUCCEEDED and outputs_hash == original_hash
        new = {**(self.store.jobs.get(job_id) or {}), "status": status.value, "result": to_jsonable(result)}
        cmp = C.compare_runs(orig, new, loader=self.store.get_artifact_bytes)
        verdict = {"of": orig_id, "identical_outputs": identical, "original_hash": original_hash, "new_hash": outputs_hash,
                   "status": status.value, "checked_at": utcnow().isoformat(), "comparison": cmp,
                   "verdict": C.verdict(cmp)}
        if any((cmp.get("unseeded_random_draws") or {}).values()) and not identical:
            verdict["note"] = ("a run drew from an unseeded generator (no seed given), so the outputs are independent "
                               "random draws and are not expected to match; rerun with a seed to test reproducibility")
        self.store.jobs.update(job_id, reproduction=verdict)
        entry = {"job_id": job_id, "identical_outputs": identical, "verdict": verdict["verdict"],
                 "checked_at": verdict["checked_at"]}
        self.store.jobs.modify(orig_id, lambda doc: {"reproductions": [*(doc.get("reproductions") or []), entry]})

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
        if job["status"] == "queued" and self._finish(job_id, ExecutionStatus.CANCELLED, None, "cancelled before start",
                                                      failure_kind="cancelled", only_if_status="queued"):
            return self.get(job_id)
        # running (or claimed a moment ago): stop it here, or flag it for the process that is running it
        ev = self._cancel.get(job_id)
        if ev:
            ev.set()
        if self.get(job_id)["status"] not in {s.value for s in TERMINAL}:
            self.store.jobs.update(job_id, cancel_requested=True)
        return self.get(job_id)

    def subscribe(self, job_id: str, fn: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.setdefault(job_id, []).append(fn)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            s = dict(self._stats)
        s.update(queued=self._queued_count(), running=len(self._running), workers=self.max_workers, isolation=self.isolation,
                 shared_queue=self.shared_queue)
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

    def _claim_local(self, job_id: str) -> dict[str, Any] | None:
        """Move one of this process's queued jobs to running, unless it was cancelled meanwhile."""
        out: dict[str, Any] = {}

        def fn(doc: dict[str, Any]) -> dict[str, Any] | None:
            if doc.get("status") != "queued":
                return None
            out["ok"] = True
            attempt = int(doc.get("attempt") or 0) + 1
            hist = [*(doc.get("attempts") or []), {"attempt": attempt, "holder": supervisor_tag(),
                                                   "started_at": utcnow().isoformat(), "outcome": None}]
            return {"status": "running", "started_at": utcnow().isoformat(), "message": "running",
                    "attempt": attempt, "attempts": hist}

        try:
            doc = self.store.jobs.modify(job_id, fn)
        except KeyError:
            return None
        return doc if out else None

    def _claim_shared(self) -> tuple[str, dict[str, Any], str, bool, int | None] | None:
        """Take the next queued job from the shared queue in the store, whichever process submitted it."""
        # only jobs submitted to the shared queue: a server running its own in-memory queue keeps its jobs
        holder = supervisor_tag()

        def fields(doc: dict[str, Any]) -> dict[str, Any]:
            return {"status": "running", "started_at": utcnow().isoformat(), "message": "running",
                    "supervisor": holder, **leases.claim_fields(doc, holder, self.lease_s)}

        job = self.store.jobs.claim_next("queued", fields, where={"shared_queue": True},
                                         fair_by="owner" if self.fair else None)
        if job is None:
            return None
        self._tokens[job["id"]] = job["lease"]["token"]
        self._cancel.setdefault(job["id"], threading.Event())
        try:
            req = EngineRequest.model_validate(job["request"])
            used: list[str] = list(req.dataset_refs)
            resolved = req.model_copy(update={"inputs": resolve_refs(req.inputs, datasets=self.datasets, used=used),
                                              "parameters": resolve_refs(req.parameters, datasets=self.datasets, used=used),
                                              "dataset_refs": sorted(set(used))})
        except Exception as exc:  # noqa: BLE001 - e.g. a dataset deleted while the job waited
            self._finish(job["id"], ExecutionStatus.FAILED, None, f"could not prepare the job: {exc}",
                         failure_kind="invalid_input")
            return None
        queue_info = job.get("queue") or {}
        return job["id"], job, resolved.model_dump_json(), bool(queue_info.get("cacheable")), queue_info.get("memory_mb")

    def _next_job(self) -> tuple[str, dict[str, Any], str, bool, int | None] | None:
        if self.shared_queue:
            item = self._claim_shared()
            if item is None:
                self._wake.wait(self.queue_poll_s)
                self._wake.clear()
            return item
        _, _, job_id, req_json, cacheable, memory_mb = self._q.get()
        self._q.task_done()
        if job_id is None:  # end marker from close()
            return None
        job = self._claim_local(job_id)
        return (job_id, job, req_json, cacheable, memory_mb) if job else None

    def _worker(self) -> None:
        while not self._stop.is_set():
            item = self._next_job()
            if item is None:
                continue
            job_id, job, req_json, cacheable, memory_mb = item
            try:
                self._running.add(job_id)
                started = _parse_ts(job["started_at"])
                metrics.JOB_QUEUE_WAIT.observe(max(0.0, (started - _parse_ts(job["created_at"])).total_seconds()),
                                               engine=job["engine_id"])
                with metrics.span("ucip.job", {"ucip.job_id": job_id, "ucip.engine": job["engine_id"],
                                               "ucip.algorithm": job["algorithm_id"]}, parent=job.get("trace")) as sp:
                    status, kind = self._execute(job_id, job, req_json, cacheable, memory_mb)
                    if sp is not None:
                        sp.set_attribute("ucip.status", status.value)
                        if kind:
                            sp.set_attribute("ucip.failure_kind", kind)
            except Exception as exc:  # pragma: no cover - defensive
                log.exception("job %s crashed", job_id)
                self._finish(job_id, ExecutionStatus.FAILED, None, f"internal error: {exc}")
            finally:
                self._running.discard(job_id)

    def _cancel_watch_loop(self) -> None:
        """Shared queue: a job may be cancelled through another process; pass the request on to the worker."""
        while not self._stop.wait(self.queue_poll_s):
            for job_id in list(self._running):
                try:
                    doc = self.store.jobs.get(job_id) or {}
                except Exception:  # noqa: BLE001 - a database hiccup; check again next round
                    log.warning("cancel check failed", exc_info=True)
                    break
                if doc.get("cancel_requested") and (ev := self._cancel.get(job_id)):
                    ev.set()

    def _execute(self, job_id: str, job: dict[str, Any], req_json: str, cacheable: bool,
                 memory_mb: int | None) -> tuple[ExecutionStatus, str | None]:
        self._emit(job_id, {"type": "status", "job_id": job_id, "status": "running"})
        req = EngineRequest.model_validate_json(req_json)
        timeout = req.timeout_s or self.default_timeout_s
        mem = memory_mb or self.default_memory_mb
        process = self.isolation == "process"
        limits = {"isolation": self.isolation, "timeout_s": timeout,
                  "timeout_enforcement": "kill" if process else "cooperative",
                  "memory_mb": mem if process else None, "cpu_s": timeout * 2 if process else None,
                  "threads": self.worker_threads if process else None}
        if not self._fenced(job_id, limits=limits):
            self._tokens.pop(job_id, None)
            self._cancel.pop(job_id, None)
            return ExecutionStatus.FAILED, "lease_lost"
        if process:
            status, result, err, kind = self._run_process(job_id, req_json, req, timeout, mem)
        else:
            status, result, err = self._run_thread(job_id, req, timeout)
            kind = _result_failure_kind(status, result)
        outputs_hash = None
        if result is not None:
            # hash before large outputs move to artifacts, so reproductions compare the actual values
            outputs_hash = stable_hash(result.get("outputs"))
            self._fenced(job_id, outputs_hash=outputs_hash)
            result = self._externalize_large(result, job.get("owner"))
        if job.get("reproduction_of"):  # before _finish, so anyone waiting sees the verdict with the status
            self._record_reproduction(job_id, job["reproduction_of"], status, outputs_hash, result)
        # The cache entry is written before the status becomes visible: a caller that waits for this job and then
        # submits the same request must find it. (Written after _finish, there was a window in which the identical
        # request missed the cache.) Lookups serve an entry only if its job has succeeded, so an entry written
        # here for a job that then loses its lease, or whose status write fails, is never served.
        # a run that drew from an unseeded generator is one random draw, not the answer to the request: never cached
        unseeded = int(((result or {}).get("provenance") or {}).get("unseeded_random_draws") or 0)
        if status == ExecutionStatus.SUCCEEDED and cacheable and not unseeded:
            self.store.cache_put(job["cache_key"], job_id)
        authoritative = self._finish(job_id, status, result, err, failure_kind=kind)
        if not authoritative:  # another attempt owns the job now: its result stands, this one is discarded
            metrics.LEASES_LOST.inc()
            log.warning("job %s: result discarded, lease lost to a newer attempt", job_id)
            return status, "lease_lost"
        leases.publish_once(self.store, job_id, {"status": status.value, "by": supervisor_tag()})
        return status, kind

    def _fenced(self, job_id: str, **fields: Any) -> bool:
        """Write fields only while this process still holds the job's lease (always, for unleased jobs)."""
        try:
            return leases.fenced_update(self.store, job_id, self._tokens.get(job_id), fields) is not None
        except KeyError:
            return False

    def _sink(self, job_id: str):
        owner = (self.store.jobs.get(job_id) or {}).get("owner")

        def sink(name: str, data: bytes, media_type: str, description: str, artifact_id: str | None = None):
            # ids from a worker are accepted only if well-formed and unused; otherwise the store mints one
            # (outputs reference artifacts by sha256, so the result stays valid either way)
            if artifact_id is not None and (not re.fullmatch(r"art_[0-9A-Za-z]{6,40}", artifact_id)
                                            or self.store.artifact_meta(artifact_id) is not None):
                artifact_id = None
            return self.store.put_artifact(data, str(name)[:200], str(media_type)[:100], str(description)[:500],
                                           owner=owner, artifact_id=artifact_id)

        return sink

    def _run_thread(self, job_id: str, req: EngineRequest, timeout: float):
        ev = self._cancel[job_id]
        ctx = ExecutionContext(execution_id=job_id, seed=req.seed, timeout_s=timeout, cancel_flag=ev,
                               progress_cb=lambda f, m: self._progress(job_id, f, m), artifact_sink=self._sink(job_id),
                               max_output_elements=self.max_output_elements)
        res = self.registry.get(req.engine_id).execute(req, ctx)
        return res.status, res.model_dump(mode="json"), "; ".join(res.errors) or None

    def _run_process(self, job_id: str, req_json: str, req: EngineRequest, timeout: float, memory_mb: int | None):
        """Run one job in a fresh worker process. Returns (status, result, error, failure_kind)."""
        ctx = worker_context()
        cpu_s = timeout * 2
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        algo_md = (lambda e: e.algorithm_metadata(e._algo(req.algorithm_id)))(self.registry.get(req.engine_id))
        # external reads are allowed only for algorithms that require a person's approval, and only once granted
        allow_net = bool(algo_md.approval_required) and algo_md.approval_required in req.approvals
        proc = ctx.Process(target=_child_main, args=(child_conn, req_json, job_id, memory_mb, cpu_s, self.worker_threads,
                                                          self.max_output_elements, allow_net),
                           daemon=True)
        proc.start()
        sink = self._sink(job_id)
        child_conn.close()
        self._fenced(job_id, worker_pid=proc.pid)
        t0 = time.time()
        ev = self._cancel[job_id]
        try:
            while True:
                if ev.is_set():
                    _kill_group(proc)
                    return ExecutionStatus.CANCELLED, None, "cancelled by user", "cancelled"
                if time.time() - t0 > timeout:
                    _kill_group(proc)
                    return ExecutionStatus.TIMED_OUT, None, f"exceeded time limit of {timeout:.0f}s", "timeout"
                if parent_conn.poll(0.05):
                    try:
                        msg = parent_conn.recv()
                    except EOFError:
                        proc.join(2)
                        kind, why = classify_exit(proc.exitcode, memory_mb, cpu_s)
                        return ExecutionStatus.FAILED, None, f"worker {why}", kind
                    if msg[0] == "progress":
                        self._progress(job_id, msg[1], msg[2])
                    elif msg[0] == "artifact":
                        _, art_id, name, data, media_type, description = msg
                        sink(name, data, media_type, description, artifact_id=art_id)
                    elif msg[0] == "limits":
                        job_limits = (self.store.jobs.get(job_id) or {}).get("limits") or {}
                        self._fenced(job_id, limits={**job_limits, **msg[1]})
                    elif msg[0] == "usage":
                        metrics.JOB_PEAK_MEMORY.observe(msg[1]["peak_rss_mb"], engine=req.engine_id)
                        self._fenced(job_id, usage=msg[1])
                    elif msg[0] == "result":
                        res = json.loads(msg[1])
                        status = ExecutionStatus(res["status"])
                        return status, res, "; ".join(res.get("errors", [])) or None, _result_failure_kind(status, res)
                    else:
                        kind = "memory_limit" if msg[1].startswith("MemoryError") else "error"
                        return ExecutionStatus.FAILED, None, msg[1], kind
                elif not proc.is_alive() and not parent_conn.poll(0):
                    proc.join(2)
                    kind, why = classify_exit(proc.exitcode, memory_mb, cpu_s)
                    return ExecutionStatus.FAILED, None, f"worker {why}", kind
        finally:
            parent_conn.close()
            # reap helpers the job left behind in its process group, then the worker itself
            _kill_group(proc)
            proc.join(1)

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

    def _finish(self, job_id: str, status: ExecutionStatus, result: dict[str, Any] | None, err: str | None,
                failure_kind: str | None = None, *, only_if_status: str | None = None) -> bool:
        """Record a final status. With ``only_if_status`` the change is made only if the job is still in that
        status, checked and written in one transaction (a queued job cancelled while a worker claims it)."""
        seen: dict[str, Any] = {}

        token = self._tokens.pop(job_id, None)

        def fields(doc: dict[str, Any]) -> dict[str, Any] | None:
            if only_if_status is not None and doc.get("status") != only_if_status:
                return None
            if token is not None and (doc.get("lease") or {}).get("token") != token:
                return None  # fenced: a newer attempt holds the job
            seen.update(doc)
            hist = [dict(a) for a in doc.get("attempts") or []]
            if hist and hist[-1].get("outcome") is None:
                hist[-1].update(outcome=status.value, ended_at=utcnow().isoformat())
            started = doc.get("started_at")
            runtime = (utcnow() - _parse_ts(started)).total_seconds() if started else None
            seen["_runtime"] = runtime
            return {"status": status.value, "result": to_jsonable(result), "error": err, "ended_at": utcnow().isoformat(),
                    "progress": 1.0 if status == ExecutionStatus.SUCCEEDED else doc.get("progress", 0.0),
                    "message": status.value, "runtime_s": runtime, "attempts": hist, "lease": None,
                    "failure_kind": failure_kind if status != ExecutionStatus.SUCCEEDED else None}

        try:
            self.store.jobs.modify(job_id, fields)
        except KeyError:
            return False
        if not seen:
            return False
        job, runtime = seen, seen["_runtime"]
        engine = job.get("engine_id", "unknown")
        metrics.JOBS_FINISHED.inc(engine=engine, status=status.value,
                                  failure_kind=(failure_kind or "") if status != ExecutionStatus.SUCCEEDED else "")
        if runtime is not None:
            metrics.JOB_DURATION.observe(runtime, engine=engine)
            if str(job.get("algorithm_id", "")).endswith("_study"):  # bounded label set: study algorithm ids
                metrics.STUDY_COST.inc(runtime, study=job["algorithm_id"])
            if status == ExecutionStatus.CANCELLED:
                metrics.JOBS_CANCELLED.inc(engine=engine)
        with self._lock:
            key = status.value if status.value in self._stats else None
            if key:
                self._stats[key] += 1
            if runtime:
                self._stats["total_runtime_s"] += runtime
        self._cancel.pop(job_id, None)
        self._emit(job_id, {"type": "status", "job_id": job_id, "status": status.value, "error": err})
        self._listeners.pop(job_id, None)
        return True


def _parse_ts(ts: str):
    from datetime import datetime

    return datetime.fromisoformat(ts)


def result_of(job: dict[str, Any]) -> EngineResult:
    return EngineResult.model_validate(job["result"])
