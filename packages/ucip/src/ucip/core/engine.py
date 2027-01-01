"""Standardized computational engine interface.

An engine is a logical computational capability (e.g. the Numerical Engine). It groups
algorithms. Each algorithm is a method decorated with :func:`algorithm`, which declares a
pydantic input model, capabilities, backend requirements, assumptions and maturity status.

Convention: fields of the input model *without* defaults are inputs (data); fields *with*
defaults are parameters. ``EngineRequest.inputs`` and ``EngineRequest.parameters`` are merged
before validation (duplicate keys are rejected).
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
import platform
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar

import numpy as np
from pydantic import AllowInfNan, BaseModel, ConfigDict, ValidationError

from ucip.core.errors import (
    AlgorithmNotFoundError,
    ApprovalRequiredError,
    BackendUnavailableError,
    CancelledError,
    InputValidationError,
    NotImplementedCapabilityError,
    UCIPError,
)
from ucip.core.schemas import (
    AlgorithmMetadata,
    ComputationalArtifact,
    EngineMetadata,
    EngineRequest,
    EngineResult,
    ExecutionContext,
    ExecutionStatus,
    ImplementationStatus,
    ProvenanceRecord,
    ResourceRequirements,
    UncertaintyEstimate,
    ValidationResult,
    new_id,
    utcnow,
)
from ucip.core.serialization import MAX_OUTPUT_ELEMENTS, array_summary, ordered_hash, to_jsonable

# Finite input numbers above this magnitude are rejected: their squares exceed double precision (1.8e308), so
# variances, norms and ODE steps overflow, and no physical or statistical quantity needs them (rescale instead).
MAX_INPUT_MAGNITUDE = 1e100


def format_validation_error(exc: ValidationError, limit: int = 20) -> str:
    """One line per problem, "field.path: message", for people reading an error in the workbench or a log.

    Pydantic's own text repeats the whole input after every problem (a large inline dataset would be copied into the
    message once per error) and adds a documentation URL; neither helps someone fix the request.
    """
    errs = exc.errors(include_url=False, include_input=False, include_context=False)
    parts = []
    for e in errs[:limit]:
        loc = "".join(f"[{p}]" if isinstance(p, int) else (f".{p}" if i else str(p)) for i, p in enumerate(e["loc"]))
        msg = e["msg"]
        for prefix in ("Value error, ", "Assertion failed, "):
            if msg.startswith(prefix):
                msg = msg[len(prefix):]
        parts.append(f"{loc}: {msg}" if loc else msg)
    more = f"; and {len(errs) - limit} more" if len(errs) > limit else ""
    head = f"{len(errs)} problems: " if len(errs) > 1 else ""
    return head + "; ".join(parts) + more


def _huge_numbers(x: Any, path: str = "inputs", found: list[str] | None = None, limit: int = 5) -> list[str]:
    found = [] if found is None else found
    if len(found) >= limit:
        return found
    if isinstance(x, float):
        if abs(x) > MAX_INPUT_MAGNITUDE and math.isfinite(x):
            found.append(path)
    elif isinstance(x, dict):
        for k, v in x.items():
            _huge_numbers(v, f"{path}.{k}", found, limit)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            if isinstance(v, float):  # inline: a path string is built only for a hit
                if abs(v) > MAX_INPUT_MAGNITUDE and math.isfinite(v):
                    found.append(f"{path}[{i}]")
            elif isinstance(v, (dict, list, tuple)):
                _huge_numbers(v, f"{path}[{i}]", found, limit)
            if len(found) >= limit:
                break
    return found


def non_finite_paths(x: Any, path: str = "outputs", found: list[str] | None = None, limit: int = 5) -> list[str]:
    """Paths of up to ``limit`` non-finite floats in a nested result (dicts, lists, NumPy arrays)."""
    found = [] if found is None else found
    if len(found) >= limit:
        return found
    if isinstance(x, float):  # includes np.float64
        if not math.isfinite(x):
            found.append(path)
    elif isinstance(x, np.floating):
        if not np.isfinite(x):
            found.append(path)
    elif isinstance(x, np.ndarray):
        if x.dtype.kind in "fc" and x.size and not np.all(np.isfinite(x)):
            idx = np.argwhere(~np.isfinite(x))[0]
            found.append(f"{path}[{']['.join(str(int(i)) for i in idx)}]")
    elif isinstance(x, dict):
        for k, v in x.items():
            non_finite_paths(v, f"{path}.{k}", found, limit)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            if isinstance(v, float):  # inline: a path string is built only for a hit
                if not math.isfinite(v):
                    found.append(f"{path}[{i}]")
            elif isinstance(v, (dict, list, tuple, np.ndarray, np.floating)):
                non_finite_paths(v, f"{path}[{i}]", found, limit)
            if len(found) >= limit:
                break
    return found


# Observation data that may hold NaN (a missing value) or inf. Inputs reject non-finite floats elsewhere; an
# algorithm that takes Obs handles them itself (missing-value policies, or its own finite checks and messages).
Obs = Annotated[float, AllowInfNan()]


class Inputs(BaseModel):
    """Base class for algorithm input models. Unknown fields are rejected."""

    # NaN/inf are rejected in every float field (see ucip.core.schemas.Spec); fields that give them a meaning opt in
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=False, allow_inf_nan=False)


class EmptyInputs(Inputs):
    pass


@dataclass
class Out:
    """What an algorithm returns. The engine wraps it into an :class:`EngineResult`."""

    outputs: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    uncertainty: list[UncertaintyEstimate] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    visualizations: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[ComputationalArtifact] = field(default_factory=list)
    # top-level output keys whose NaN entries are documented missing values (an unmatched join row, the first
    # window-1 entries of a rolling mean): the non-finite safety net does not flag those
    nan_means_missing: set[str] = field(default_factory=set)

    def check(self, name: str, passed: bool, detail: Any = None, severity: str = "error") -> Out:
        self.checks.append({"name": name, "passed": bool(passed), "detail": to_jsonable(detail), "severity": severity})
        return self


@dataclass
class AlgorithmSpec:
    id: str
    name: str
    description: str
    input_model: type[BaseModel]
    func: Callable[..., Out]
    capabilities: tuple[str, ...] = ()
    status: ImplementationStatus = ImplementationStatus.IMPLEMENTED
    backend: str = "numpy/scipy"
    requires: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    complexity: str | None = None
    deterministic: bool = True
    long_running: bool = False
    resources: ResourceRequirements | None = None
    output_model: type[BaseModel] | None = None
    approval: str | None = None


def algorithm(
    id: str,
    *,
    name: str | None = None,
    description: str = "",
    inputs: type[BaseModel] = EmptyInputs,
    capabilities: tuple[str, ...] | list[str] = (),
    status: ImplementationStatus = ImplementationStatus.IMPLEMENTED,
    backend: str = "numpy/scipy",
    requires: tuple[str, ...] | list[str] = (),
    assumptions: tuple[str, ...] | list[str] = (),
    references: tuple[str, ...] | list[str] = (),
    complexity: str | None = None,
    deterministic: bool = True,
    long_running: bool = False,
    resources: ResourceRequirements | None = None,
    outputs: type[BaseModel] | None = None,
    approval: str | None = None,
):
    """Decorator registering an engine method as an algorithm."""

    def deco(func: Callable[..., Out]) -> Callable[..., Out]:
        func._ucip_algo = AlgorithmSpec(  # type: ignore[attr-defined]
            id=id,
            name=name or id.replace("_", " ").title(),
            description=description or (func.__doc__ or "").strip().split("\n")[0],
            input_model=inputs,
            func=func,
            capabilities=tuple(capabilities),
            status=status,
            backend=backend,
            requires=tuple(requires),
            assumptions=tuple(assumptions),
            references=tuple(references),
            complexity=complexity,
            deterministic=deterministic,
            long_running=long_running,
            resources=resources,
            output_model=outputs,
            approval=approval,
        )
        return func

    return deco


@functools.lru_cache(maxsize=512)
def module_available(name: str) -> bool:
    """Whether an optional backend can be imported. Cached per process: installing a package needs a restart.

    ``find_spec`` takes the import lock and stats the file system; uncached it was the largest single cost of
    the catalog endpoints under load.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@functools.lru_cache(maxsize=256)
def package_version(name: str) -> str | None:
    from importlib import metadata

    candidates = {name, name.lower(), name.replace("_", "-"), {"sklearn": "scikit-learn", "z3": "z3-solver", "pywt": "PyWavelets",
                  "igraph": "python-igraph", "causallearn": "causal-learn", "pysat": "python-sat", "mesa": "Mesa", "cvxpy": "cvxpy", "sindy": "pysindy", "ortools": "ortools"}.get(name, name)}
    for c in candidates:
        try:
            return metadata.version(c)
        except metadata.PackageNotFoundError:
            continue
    return None



@functools.lru_cache(maxsize=2048)
def _cached_json_schema(model: type) -> str:
    return json.dumps(model.model_json_schema())


def _json_schema(model: type) -> dict[str, Any]:
    """JSON schema of a pydantic model; generated once per class, a fresh copy per call (callers may mutate it)."""
    return json.loads(_cached_json_schema(model))


@functools.lru_cache(maxsize=1)
def _platform_string() -> str:
    """``platform.platform()`` runs ``uname`` in a subprocess; the answer cannot change while the process runs."""
    return platform.platform()


class Engine:
    """Base class for every UCIP computational engine."""

    id: ClassVar[str]
    number: ClassVar[int]
    name: ClassVar[str]
    version: ClassVar[str] = "0.1.0"
    description: ClassVar[str] = ""
    subsystem: ClassVar[str] = "general"
    domains: ClassVar[list[str]] = []
    primary_packages: ClassVar[list[str]] = []
    optional_packages: ClassVar[list[str]] = []
    data_modalities: ClassVar[list[str]] = []
    assumptions: ClassVar[list[str]] = []
    limitations: ClassVar[list[str]] = []
    planned: ClassVar[list[str]] = []
    benchmark: ClassVar[str | None] = None
    status: ClassVar[ImplementationStatus] = ImplementationStatus.PARTIAL

    _algorithms: ClassVar[dict[str, AlgorithmSpec]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        algos: dict[str, AlgorithmSpec] = {}
        for base in reversed(cls.__mro__):
            for attr in vars(base).values():
                spec = getattr(attr, "_ucip_algo", None)
                if isinstance(spec, AlgorithmSpec):
                    algos[spec.id] = spec
        cls._algorithms = algos

    def __init__(self) -> None:
        self.enabled = True

    # ---------------------------------------------------------------- metadata
    def _algo(self, algorithm_id: str) -> AlgorithmSpec:
        try:
            return self._algorithms[algorithm_id]
        except KeyError:
            raise AlgorithmNotFoundError(
                f"engine '{self.id}' has no algorithm '{algorithm_id}'. Available: {sorted(self._algorithms)}"
            ) from None

    def algorithm_metadata(self, spec: AlgorithmSpec) -> AlgorithmMetadata:
        missing = [m for m in spec.requires if not module_available(m)]
        return AlgorithmMetadata(
            id=spec.id,
            name=spec.name,
            description=spec.description,
            capabilities=list(spec.capabilities),
            status=spec.status,
            backend=spec.backend,
            requires=list(spec.requires),
            available=not missing and spec.status != ImplementationStatus.PLANNED,
            missing=missing,
            assumptions=list(spec.assumptions),
            references=list(spec.references),
            complexity=spec.complexity,
            deterministic=spec.deterministic,
            long_running=spec.long_running,
            approval_required=spec.approval,
        )

    def describe(self) -> EngineMetadata:
        algos = [self.algorithm_metadata(s) for s in self._algorithms.values()]
        return EngineMetadata(
            id=self.id,
            number=self.number,
            name=self.name,
            version=self.version,
            description=self.description,
            subsystem=self.subsystem,
            domains=list(self.domains),
            capabilities=self.list_capabilities(),
            algorithms=algos,
            primary_packages=list(self.primary_packages),
            optional_packages=list(self.optional_packages),
            data_modalities=list(self.data_modalities),
            assumptions=list(self.assumptions),
            limitations=list(self.limitations),
            planned=list(self.planned),
            status=self.status,
            benchmark=self.benchmark,
            enabled=self.enabled,
        )

    def list_capabilities(self) -> list[str]:
        caps: list[str] = []
        for s in self._algorithms.values():
            for c in s.capabilities:
                if c not in caps:
                    caps.append(c)
        return caps

    def list_algorithms(self) -> list[AlgorithmMetadata]:
        return [self.algorithm_metadata(s) for s in self._algorithms.values()]

    def get_input_schema(self, algorithm_id: str) -> dict[str, Any]:
        return _json_schema(self._algo(algorithm_id).input_model)

    def get_parameter_schema(self, algorithm_id: str) -> dict[str, Any]:
        """Subset of the input schema made of fields with defaults (tunable parameters)."""
        model = self._algo(algorithm_id).input_model
        full = _json_schema(model)
        props = {k: v for k, v in full.get("properties", {}).items() if not model.model_fields[k].is_required()}
        return {"title": f"{model.__name__}Parameters", "type": "object", "properties": props, "$defs": full.get("$defs", {})}

    def get_output_schema(self, algorithm_id: str) -> dict[str, Any]:
        spec = self._algo(algorithm_id)
        if spec.output_model is not None:
            return _json_schema(spec.output_model)
        return {"type": "object", "description": "Algorithm-specific outputs; see engine documentation."}

    # --------------------------------------------------------------- execution
    def validate_input(self, algorithm_id: str, payload: dict[str, Any]) -> BaseModel:
        spec = self._algo(algorithm_id)
        huge = _huge_numbers(payload)
        if huge:
            raise InputValidationError(
                f"invalid input for {self.id}.{algorithm_id}: numbers larger than {MAX_INPUT_MAGNITUDE:.0e} in "
                f"magnitude at {', '.join(huge)} (rescale the problem; squares of such values overflow double "
                "precision; for an open bound use null where the field allows it)")
        try:
            return spec.input_model.model_validate(payload)
        except ValidationError as exc:
            raise InputValidationError(f"invalid input for {self.id}.{algorithm_id}: {format_validation_error(exc)}") from exc

    def estimate_resources(self, algorithm_id: str, payload: dict[str, Any] | None = None) -> ResourceRequirements:
        spec = self._algo(algorithm_id)
        est = spec.resources or ResourceRequirements(complexity=spec.complexity)
        hook = getattr(self, f"estimate_{algorithm_id}", None)
        if hook is not None and payload is not None:
            try:
                est = hook(self.validate_input(algorithm_id, payload))
            except UCIPError:
                pass
        return est

    def validate_result(self, algorithm_id: str, out: Out) -> ValidationResult:
        return ValidationResult.from_checks(out.checks)

    def get_visualization_specs(self, algorithm_id: str, out: Out) -> list[dict[str, Any]]:
        return out.visualizations

    def health_check(self) -> dict[str, Any]:
        algos = self.list_algorithms()
        return {
            "engine_id": self.id,
            "healthy": any(a.available for a in algos),
            "available_algorithms": [a.id for a in algos if a.available],
            "unavailable_algorithms": {a.id: a.missing for a in algos if not a.available},
        }

    def run(self, algorithm_id: str, inputs: BaseModel, ctx: ExecutionContext) -> Out:
        spec = self._algo(algorithm_id)
        if spec.status == ImplementationStatus.PLANNED:
            raise NotImplementedCapabilityError(f"{self.id}.{algorithm_id} is planned and not implemented")
        missing = [m for m in spec.requires if not module_available(m)]
        if missing:
            raise BackendUnavailableError(
                f"{self.id}.{algorithm_id} requires missing packages: {missing}. Install the matching optional extra."
            )
        out = spec.func(self, inputs, ctx)
        if not isinstance(out, Out):
            raise TypeError(f"algorithm {self.id}.{algorithm_id} must return Out")
        return out

    def execute(self, request: EngineRequest, ctx: ExecutionContext | None = None) -> EngineResult:
        """Validate, run and wrap a request. Pure: no persistence (the runtime adds that)."""
        if request.engine_id != self.id:
            raise InputValidationError(f"request targets engine '{request.engine_id}', not '{self.id}'")
        ctx = ctx or ExecutionContext(seed=request.seed, timeout_s=request.timeout_s)
        if ctx.seed is None:
            ctx.seed = request.seed
        spec = self._algo(request.algorithm_id)
        overlap = set(request.inputs) & set(request.parameters)
        if overlap:
            raise InputValidationError(f"keys given both as inputs and parameters: {sorted(overlap)}")
        payload = {**request.inputs, **request.parameters}
        started = utcnow()
        t0 = time.perf_counter()
        prov = ProvenanceRecord(
            activity_id=ctx.execution_id,
            engine_id=self.id,
            engine_version=self.version,
            algorithm_id=spec.id,
            started_at=started,
            input_hash=ordered_hash(payload),  # key order can change a result
            parameters=to_jsonable(request.parameters),
            seed=ctx.seed,
            dataset_refs=list(request.dataset_refs),
            package_versions={p: v for p in ("numpy", "scipy", *spec.requires) if (v := package_version(p))},
            python_version=sys.version.split()[0],
            platform=_platform_string(),
        )
        result = EngineResult(
            execution_id=ctx.execution_id,
            engine_id=self.id,
            algorithm_id=spec.id,
            status=ExecutionStatus.RUNNING,
            parameters=to_jsonable(request.parameters),
            dataset_refs=list(request.dataset_refs),
        )
        try:
            if spec.approval and spec.approval not in request.approvals:
                raise ApprovalRequiredError(
                    f"{self.id}.{spec.id} needs the '{spec.approval}' approval; resubmit with approvals=['{spec.approval}'] "
                    "once a person has authorised it")
            model = self.validate_input(spec.id, payload)
            ctx.check_cancelled()
            draws_before = ctx.rng_audit["unseeded"]
            out = self.run(spec.id, model, ctx)
            bad = non_finite_paths({k: v for k, v in out.outputs.items() if k not in out.nan_means_missing})
            if bad:
                # a safety net under every algorithm: an infinite or NaN number in a result is never reported as
                # if it were an ordinary value (it can be legitimate, e.g. an infinite KL divergence, so warning)
                out.check("finite_outputs", False, bad, severity="warning")
                out.warnings.append(f"The result contains non-finite numbers (inf or NaN) at {', '.join(bad)}"
                                    f"{' and elsewhere' if len(bad) == 5 else ''}; they are not ordinary "
                                    "values (overflow, a degenerate input or an undefined quantity).")
            prov.unseeded_random_draws = ctx.rng_audit["unseeded"] - draws_before
            if prov.unseeded_random_draws:
                out.warnings.append("No seed was given and the algorithm drew random numbers, so this result cannot be "
                                    "reproduced exactly (and is not cached); pass a seed for a reproducible run.")
            large: list[dict[str, Any]] = []
            stored: list[ComputationalArtifact] = []
            limit = ctx.max_output_elements or MAX_OUTPUT_ELEMENTS
            result.outputs = to_jsonable(out.outputs, max_elements=limit,
                                         on_large=lambda a, path: _large_output(a, path, ctx, large, stored))
            result.warnings = out.warnings
            if large:
                kept = sum(1 for r in large if r["stored"] == "artifact")
                result.warnings.append(
                    f"{len(large)} array output(s) larger than {limit} elements are not inlined: "
                    f"{kept} stored as .npy artifacts (referenced by sha256), {len(large) - kept} kept only as a summary "
                    f"({', '.join(r['path'] for r in large)})")
            result.assumptions = list(spec.assumptions) + [a for a in out.assumptions if a not in spec.assumptions]
            result.uncertainty = out.uncertainty
            result.validation = self.validate_result(spec.id, out)
            result.visualizations = to_jsonable(self.get_visualization_specs(spec.id, out))
            result.artifacts = [*out.artifacts, *stored]
            result.status = ExecutionStatus.SUCCEEDED
        except CancelledError as exc:
            result.status = ExecutionStatus.CANCELLED
            result.errors.append(str(exc))
        except UCIPError as exc:
            result.status = ExecutionStatus.FAILED
            result.errors.append(f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # scientific libraries raise many exception types
            result.status = ExecutionStatus.FAILED
            result.errors.append(f"{type(exc).__name__}: {exc}")
        result.duration_s = time.perf_counter() - t0
        prov.ended_at = utcnow()
        prov.generated_artifacts = [a.id for a in result.artifacts]
        result.provenance = prov
        result.resource_usage = {"wall_time_s": result.duration_s}
        return result


def _large_output(arr: np.ndarray, path: str, ctx: ExecutionContext, large: list, stored: list) -> dict[str, Any]:
    """Replace an oversized array output: store it whole as .npy when the runtime gives an artifact sink, and
    always return a summary that says where the data went. The reference carries the sha256, not the artifact id,
    so identical outputs hash identically across runs."""
    import io

    ref = array_summary(arr, path)
    ref["stored"] = "summary_only"
    if ctx.artifact_sink is not None:
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
        name = "output-" + re.sub(r"[^0-9A-Za-z_.-]+", "_", path or "array")[:80] + ".npy"
        art = ctx.artifact_sink(name, buf.getvalue(), "application/x-npy", f"array output '{path}' {list(arr.shape)}")
        if art is not None:
            stored.append(art)
            ref.update(stored="artifact", sha256=art.sha256, artifact_name=art.name, media_type="application/x-npy")
    large.append(ref)
    return ref


def new_execution_id() -> str:
    return new_id("exe")
