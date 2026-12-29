"""Operational metrics (Prometheus text exposition, no dependency) and OpenTelemetry tracing hooks.

Metrics are process-local: with several API replicas, scrape each one (Prometheus sums them). Label values are
bounded: HTTP routes use the route template (``/api/v1/jobs/{job_id}``), never the raw path; engines and
algorithms come from the registry.

Tracing uses the OpenTelemetry API when it is installed and is a no-op otherwise. Spans are exported only when a
tracer provider is configured: either by the deployment (``opentelemetry-instrument``) or by ``configure_tracing()``
when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set and the ``observability`` extra is installed. Job spans are linked to the
HTTP request that submitted them through a W3C ``traceparent`` stored on the job.
"""

from __future__ import annotations

import bisect
import logging
import os
import threading
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from typing import Any

log = logging.getLogger(__name__)

DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)


def _escape(v: str) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(names: tuple[str, ...], values: tuple[str, ...], extra: str = "") -> str:
    parts = [f'{n}="{_escape(v)}"' for n, v in zip(names, values, strict=True)]
    if extra:
        parts.append(extra)
    return "{" + ",".join(parts) + "}" if parts else ""


class _Metric:
    kind = ""

    def __init__(self, name: str, help_: str, labels: Iterable[str] = ()) -> None:
        self.name, self.help, self.labelnames = name, help_, tuple(labels)
        self._lock = threading.Lock()

    def _key(self, labels: dict[str, Any]) -> tuple[str, ...]:
        if set(labels) != set(self.labelnames):
            raise ValueError(f"{self.name}: labels must be {self.labelnames}")
        return tuple(str(labels[n]) for n in self.labelnames)

    def header(self) -> list[str]:
        return [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} {self.kind}"]


class Counter(_Metric):
    kind = "counter"

    def __init__(self, *a: Any, **k: Any) -> None:
        super().__init__(*a, **k)
        self._v: dict[tuple[str, ...], float] = {}

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        key = self._key(labels)
        with self._lock:
            self._v[key] = self._v.get(key, 0.0) + amount

    def value(self, **labels: Any) -> float:
        return self._v.get(self._key(labels), 0.0)

    def render(self) -> list[str]:
        with self._lock:
            items = sorted(self._v.items())
        return [*self.header(), *(f"{self.name}{_labels(self.labelnames, k)} {v:g}" for k, v in items)]


class Gauge(_Metric):
    """A gauge read from a callback at scrape time."""

    kind = "gauge"

    def __init__(self, name: str, help_: str, fn: Callable[[], float]) -> None:
        super().__init__(name, help_)
        self.fn = fn

    def render(self) -> list[str]:
        try:
            v = float(self.fn())
        except Exception:  # a failing callback must not break the scrape
            return self.header()
        return [*self.header(), f"{self.name} {v:g}"]


class Histogram(_Metric):
    kind = "histogram"

    def __init__(self, name: str, help_: str, labels: Iterable[str] = (), buckets: Iterable[float] = DURATION_BUCKETS):
        super().__init__(name, help_, labels)
        self.buckets = tuple(sorted(buckets))
        self._v: dict[tuple[str, ...], list[float]] = {}  # per label set: bucket counts..., count, sum

    def observe(self, value: float, **labels: Any) -> None:
        key = self._key(labels)
        with self._lock:
            row = self._v.setdefault(key, [0.0] * (len(self.buckets) + 2))
            i = bisect.bisect_left(self.buckets, value)
            if i < len(self.buckets):
                row[i] += 1
            row[-2] += 1
            row[-1] += value

    def count(self, **labels: Any) -> float:
        row = self._v.get(self._key(labels))
        return row[-2] if row else 0.0

    def render(self) -> list[str]:
        out = self.header()
        with self._lock:
            items = sorted((k, list(v)) for k, v in self._v.items())
        for key, row in items:
            cum = 0.0
            for b, c in zip(self.buckets, row, strict=False):
                cum += c
                le = 'le="' + format(b, "g") + '"'
                out.append(f"{self.name}_bucket{_labels(self.labelnames, key, le)} {cum:g}")
            inf = 'le="+Inf"'
            out.append(f"{self.name}_bucket{_labels(self.labelnames, key, inf)} {row[-2]:g}")
            out.append(f"{self.name}_count{_labels(self.labelnames, key)} {row[-2]:g}")
            out.append(f"{self.name}_sum{_labels(self.labelnames, key)} {row[-1]:g}")
        return out


class Registry:
    def __init__(self) -> None:
        self._metrics: dict[str, _Metric] = {}
        self._lock = threading.Lock()

    def add(self, metric: _Metric) -> Any:
        with self._lock:
            self._metrics[metric.name] = metric
        return metric

    def render(self) -> str:
        with self._lock:
            metrics = list(self._metrics.values())
        return "\n".join(line for m in metrics for line in m.render()) + "\n"


REGISTRY = Registry()
HTTP_REQUESTS = REGISTRY.add(Counter("ucip_http_requests_total", "HTTP requests by method, route template and status.",
                                     ("method", "route", "status")))
HTTP_DURATION = REGISTRY.add(Histogram("ucip_http_request_duration_seconds", "HTTP request latency.",
                                       ("method", "route")))
JOBS_SUBMITTED = REGISTRY.add(Counter("ucip_jobs_submitted_total", "Jobs submitted (cache hits included).",
                                      ("engine", "algorithm")))
JOBS_FINISHED = REGISTRY.add(Counter("ucip_jobs_finished_total", "Jobs finished, by final status and failure kind.",
                                     ("engine", "status", "failure_kind")))
JOB_CACHE_HITS = REGISTRY.add(Counter("ucip_job_cache_hits_total", "Jobs answered from the result cache.", ("engine",)))
JOB_DURATION = REGISTRY.add(Histogram("ucip_job_duration_seconds", "Job run time (start to finish).", ("engine",)))
JOB_QUEUE_WAIT = REGISTRY.add(Histogram("ucip_job_queue_wait_seconds", "Time from submission to start.", ("engine",)))
MEMORY_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
JOB_PEAK_MEMORY = REGISTRY.add(Histogram("ucip_job_peak_memory_mb", "Peak resident memory of isolated job workers.",
                                         ("engine",), buckets=MEMORY_BUCKETS))
JOBS_REJECTED = REGISTRY.add(Counter("ucip_jobs_rejected_total", "Submissions refused by admission control.",
                                     ("reason",)))
JOB_RETRIES = REGISTRY.add(Counter("ucip_job_retries_total", "Jobs returned to the queue after a transient loss.",
                                   ("reason",)))
LEASES_LOST = REGISTRY.add(Counter("ucip_job_leases_lost_total", "Workers that found their lease taken by a newer "
                                   "attempt (their writes were fenced off)."))
BYTES_TRANSFERRED = REGISTRY.add(Counter("ucip_bytes_transferred_total", "Bytes moved through artifact and dataset "
                                         "storage, by direction.", ("direction",)))
JOBS_CANCELLED = REGISTRY.add(Counter("ucip_jobs_cancelled_total", "Jobs cancelled, queued or running.", ("engine",)))
STUDY_COST = REGISTRY.add(Counter("ucip_study_cost_cpu_seconds_total", "Job CPU-wall seconds attributed to a study "
                                  "kind (bounded: algorithm id, not run id).", ("study",)))


def register_job_gauges(jobs: Any) -> None:
    """Queue depth, running jobs and worker count of a JobManager, read at scrape time."""
    REGISTRY.add(Gauge("ucip_job_queue_depth", "Jobs waiting: in this process, or in the shared queue (UCIP_SHARED_QUEUE).", lambda: jobs.stats()["queued"]))
    REGISTRY.add(Gauge("ucip_jobs_running", "Jobs running in this process.", lambda: jobs.stats()["running"]))
    REGISTRY.add(Gauge("ucip_job_workers", "Job worker threads in this process.", lambda: jobs.max_workers))


# ------------------------------------------------------------------------------------------------- tracing

try:  # the API package is light; the SDK and exporters are the optional 'observability' extra
    from opentelemetry import context as _otel_context
    from opentelemetry import trace as _otel_trace
    from opentelemetry.propagate import extract as _otel_extract
    from opentelemetry.propagate import inject as _otel_inject

    _TRACER = _otel_trace.get_tracer("ucip")
except ImportError:  # pragma: no cover - opentelemetry-api not installed
    _TRACER = None


@contextmanager
def span(name: str, attributes: dict[str, Any] | None = None, parent: dict[str, str] | None = None):
    """A tracing span (no-op without OpenTelemetry); ``parent`` is a carrier with a W3C ``traceparent``."""
    if _TRACER is None:
        yield None
        return
    ctx = _otel_extract(parent) if parent else None
    with _TRACER.start_as_current_span(name, context=ctx, attributes={k: v for k, v in (attributes or {}).items()
                                                                       if v is not None}) as s:
        yield s


def current_trace_carrier() -> dict[str, str]:
    """The active span context as a W3C carrier (empty when nothing is being traced)."""
    carrier: dict[str, str] = {}
    if _TRACER is not None:
        _otel_inject(carrier, context=_otel_context.get_current())
    return carrier


def configure_tracing() -> bool:
    """Install an OTLP exporter when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set and the SDK is available."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or _TRACER is None:
        return False
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        log.warning("OTEL_EXPORTER_OTLP_ENDPOINT is set but the 'observability' extra is not installed; no traces")
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", "ucip")}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    _otel_trace.set_tracer_provider(provider)
    return True
