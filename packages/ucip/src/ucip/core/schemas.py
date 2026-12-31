"""Typed objects shared by every engine, the runtime, the API, the SDK and the MCP server.

These are the contracts of the platform. They are intentionally small: capability-specific
data lives in each algorithm's own pydantic input model, not in one oversized schema.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def utcnow() -> datetime:
    return datetime.now(UTC)



class Spec(BaseModel):
    """Base for nested input specifications (parameters, priors, sub-models, graphs).

    Like the top-level algorithm inputs, NaN and infinite floats are rejected: a non-finite number in an input is
    almost always a mistake, and it otherwise surfaces as an internal library error, a hang or a NaN result.
    Fields where infinity or a missing-value NaN has a meaning opt in with ``Field(allow_inf_nan=True)``.
    """

    model_config = ConfigDict(allow_inf_nan=False)

class ImplementationStatus(str, Enum):
    """Honest maturity label attached to every engine and algorithm."""

    IMPLEMENTED = "implemented"  # working, tested against a reference benchmark
    EXPERIMENTAL = "experimental"  # working, limited validation
    PARTIAL = "partial"  # some documented sub-features missing
    OPTIONAL = "optional"  # needs an optional package; reports availability
    EXTERNAL = "external"  # needs external infrastructure (cluster, solver, service)
    PLANNED = "planned"  # not implemented; never executable


class ExecutionStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    AWAITING_APPROVAL = "awaiting_approval"
    SKIPPED = "skipped"


class ValidationState(str, Enum):
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"
    NOT_VALIDATED = "not_validated"


class ResourceRequirements(BaseModel):
    cpu_cores: float = 1.0
    memory_mb: int = 512
    gpu: bool = False
    est_seconds: float | None = None
    complexity: str | None = Field(None, description="Asymptotic complexity, e.g. 'O(n^3)'")
    notes: str | None = None


class AlgorithmMetadata(BaseModel):
    id: str
    name: str
    description: str
    capabilities: list[str] = []
    status: ImplementationStatus = ImplementationStatus.IMPLEMENTED
    backend: str = "numpy/scipy"
    requires: list[str] = Field(default_factory=list, description="Importable modules needed")
    available: bool = True
    missing: list[str] = []
    assumptions: list[str] = []
    references: list[str] = []
    complexity: str | None = None
    deterministic: bool = True
    long_running: bool = False
    approval_required: str | None = Field(
        None, description="approval a request must carry (e.g. 'external_connection'); never granted automatically")


class EngineMetadata(BaseModel):
    id: str
    number: int
    name: str
    version: str
    description: str
    subsystem: str
    domains: list[str] = []
    capabilities: list[str] = []
    algorithms: list[AlgorithmMetadata] = []
    primary_packages: list[str] = []
    optional_packages: list[str] = []
    data_modalities: list[str] = []
    assumptions: list[str] = []
    limitations: list[str] = []
    planned: list[str] = Field(default_factory=list, description="Capabilities not yet implemented")
    status: ImplementationStatus = ImplementationStatus.IMPLEMENTED
    license: str = "Apache-2.0"
    benchmark: str | None = None
    enabled: bool = True


class EngineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine_id: str
    algorithm_id: str
    inputs: dict[str, Any] = {}
    parameters: dict[str, Any] = {}
    seed: int | None = None
    dataset_refs: list[str] = []
    experiment_id: str | None = None
    timeout_s: float | None = None
    use_cache: bool = True
    approvals: list[Literal["external_connection"]] = Field(
        [], description="approvals a person granted for this request; algorithms that need one refuse to run without it")


class UncertaintyEstimate(BaseModel):
    """Standardized uncertainty object; interpretation must be explicit."""

    quantity: str
    estimate: float | list[float] | None = None
    lower: float | list[float] | None = None
    upper: float | list[float] | None = None
    std: float | list[float] | None = None
    level: float | None = Field(None, description="Coverage level, e.g. 0.95")
    kind: Literal[
        "confidence_interval",
        "credible_interval",
        "prediction_interval",
        "standard_error",
        "ensemble_spread",
        "bootstrap_interval",
        "tolerance",
    ]
    source: Literal["aleatoric", "epistemic", "parameter", "model", "measurement", "numerical", "mixed"] = "mixed"
    method: str = ""
    interpretation: str = ""


class ValidationResult(BaseModel):
    state: ValidationState = ValidationState.NOT_VALIDATED
    checks: list[dict[str, Any]] = []
    messages: list[str] = []

    @classmethod
    def from_checks(cls, checks: list[dict[str, Any]]) -> ValidationResult:
        if not checks:
            return cls()
        failed = [c for c in checks if not c.get("passed", False) and c.get("severity", "error") == "error"]
        warned = [c for c in checks if not c.get("passed", False) and c.get("severity") == "warning"]
        state = ValidationState.FAILED if failed else ValidationState.WARNING if warned else ValidationState.PASSED
        return cls(state=state, checks=checks)


class ComputationalArtifact(BaseModel):
    id: str = Field(default_factory=lambda: new_id("art"))
    name: str
    media_type: str
    sha256: str | None = None
    size_bytes: int | None = None
    uri: str | None = None
    description: str = ""
    created_at: datetime = Field(default_factory=utcnow)


class ProvenanceRecord(BaseModel):
    """Machine-readable provenance aligned with W3C PROV concepts (entity/activity/agent)."""

    activity_id: str
    engine_id: str
    engine_version: str
    algorithm_id: str
    started_at: datetime
    ended_at: datetime | None = None
    input_hash: str
    parameters: dict[str, Any] = {}
    seed: int | None = None
    unseeded_random_draws: int = Field(0, description="random generators the run created with no seed (OS entropy); "
                                                      "when > 0 the result cannot be reproduced exactly")
    dataset_refs: list[str] = []
    used_artifacts: list[str] = []
    generated_artifacts: list[str] = []
    package_versions: dict[str, str] = {}
    python_version: str = ""
    platform: str = ""
    code_revision: str | None = None
    agent: str = "ucip-runtime"
    ai_generated: bool = False
    human_interventions: list[str] = []

    def to_prov_json(self) -> dict[str, Any]:
        """Export as a W3C PROV-JSON document."""
        act = f"ucip:{self.activity_id}"
        doc: dict[str, Any] = {
            "prefix": {"ucip": "https://applied-insight.org/ucip#", "prov": "http://www.w3.org/ns/prov#"},
            "activity": {
                act: {
                    "prov:startTime": self.started_at.isoformat(),
                    "prov:endTime": self.ended_at.isoformat() if self.ended_at else None,
                    "ucip:engine": self.engine_id,
                    "ucip:engineVersion": self.engine_version,
                    "ucip:algorithm": self.algorithm_id,
                    "ucip:seed": self.seed,
                    "ucip:inputHash": self.input_hash,
                }
            },
            "agent": {f"ucip:{self.agent}": {"prov:type": "prov:SoftwareAgent"}},
            "entity": {},
            "used": {},
            "wasGeneratedBy": {},
            "wasAssociatedWith": {f"_:assoc_{self.activity_id}": {"prov:activity": act, "prov:agent": f"ucip:{self.agent}"}},
        }
        for i, ref in enumerate(self.dataset_refs + self.used_artifacts):
            doc["entity"][f"ucip:{ref}"] = {}
            doc["used"][f"_:u{i}_{self.activity_id}"] = {"prov:activity": act, "prov:entity": f"ucip:{ref}"}
        for i, ref in enumerate(self.generated_artifacts):
            doc["entity"][f"ucip:{ref}"] = {}
            doc["wasGeneratedBy"][f"_:g{i}_{self.activity_id}"] = {"prov:entity": f"ucip:{ref}", "prov:activity": act}
        return doc


class EngineResult(BaseModel):
    execution_id: str
    engine_id: str
    algorithm_id: str
    status: ExecutionStatus
    outputs: dict[str, Any] = {}
    parameters: dict[str, Any] = {}
    dataset_refs: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []
    assumptions: list[str] = []
    duration_s: float | None = None
    resource_usage: dict[str, Any] = {}
    validation: ValidationResult = Field(default_factory=ValidationResult)
    uncertainty: list[UncertaintyEstimate] = []
    visualizations: list[dict[str, Any]] = []
    artifacts: list[ComputationalArtifact] = []
    provenance: ProvenanceRecord | None = None
    cached: bool = False
    schema_version: str = SCHEMA_VERSION


class ExecutionContext(BaseModel):
    """Runtime context handed to algorithms: seed, progress, cancellation, artifact sink."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    execution_id: str = Field(default_factory=lambda: new_id("exe"))
    seed: int | None = None
    timeout_s: float | None = None
    max_iterations: int | None = None
    progress_cb: Any = None
    cancel_flag: Any = None  # object with is_set()
    artifact_sink: Any = None  # callable(name, bytes, media_type, description) -> ComputationalArtifact
    max_output_elements: int | None = None  # arrays above this are stored as artifacts / summarized (None = default)
    log: list[str] = []
    # shared with child contexts: how many generators were created with no seed (each is irreproducible)
    rng_audit: Any = Field(default_factory=lambda: {"unseeded": 0})

    def rng(self):
        import numpy as np

        if self.seed is None:
            self.rng_audit["unseeded"] += 1
        return np.random.default_rng(self.seed)

    def derive_seed(self, key: int) -> int:
        """Deterministic, well-separated seed for sub-run ``key`` (``numpy.random.SeedSequence`` spawn key).

        The same (seed, key) always gives the same value; different keys give statistically independent streams.
        With no parent seed the result is still deterministic per key (entropy 0)."""
        import numpy as np

        ss = np.random.SeedSequence(entropy=self.seed if self.seed is not None else 0, spawn_key=(int(key),))
        return int(ss.generate_state(1, dtype=np.uint32)[0])

    def child(self, seed: int | None = None, *, key: int | None = None,
              progress_range: tuple[float, float] | None = None) -> ExecutionContext:
        """Context for a seeded sub-run inside this execution.

        The child shares cancellation, timeout, iteration cap and artifact sink with the parent, keeps its own log,
        and gets ``seed`` (or, if ``key`` is given instead, :meth:`derive_seed` of it). ``progress_range=(a, b)``
        maps the child's progress 0..1 onto ``a..b`` of the parent; without it the child reports no progress."""
        if seed is not None and key is not None:
            raise ValueError("give seed or key, not both")
        if key is not None:
            seed = self.derive_seed(key)
        cb = None
        if progress_range is not None and self.progress_cb is not None:
            lo, hi = progress_range
            parent = self.progress

            def cb(fraction: float, message: str = "") -> None:
                parent(lo + (hi - lo) * fraction, message)

        return ExecutionContext(execution_id=f"{self.execution_id}.{seed}", seed=seed, timeout_s=self.timeout_s,
                                max_iterations=self.max_iterations, progress_cb=cb, cancel_flag=self.cancel_flag,
                                artifact_sink=self.artifact_sink, max_output_elements=self.max_output_elements, log=[],
                                rng_audit=self.rng_audit)

    def progress(self, fraction: float, message: str = "") -> None:
        if self.progress_cb is not None:
            self.progress_cb(max(0.0, min(1.0, float(fraction))), message)

    def check_cancelled(self) -> None:
        if self.cancel_flag is not None and self.cancel_flag.is_set():
            from ucip.core.errors import CancelledError

            raise CancelledError("execution cancelled")

    def info(self, msg: str) -> None:
        self.log.append(msg)
