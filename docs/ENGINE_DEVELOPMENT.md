# Engine Plugin Development Guide

An engine is a logical computational capability made of algorithms. It is a Python class that
subclasses `ucip.core.engine.Engine`. Built-in engines live in
`packages/ucip/src/ucip/engines/<engine_id>.py` and are found automatically. Third-party engines
register through the `ucip.engines` entry-point group, with no change to the core:

```toml
[project.entry-points."ucip.engines"]
my_engine = "my_pkg.engine:MyEngine"
```

## Anatomy

```python
from typing import Literal
from pydantic import Field
from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate

class FitInputs(Inputs):                       # extra fields are rejected
    x: list[float]                             # no default  -> "input" (data)
    y: list[float]
    degree: int = Field(1, ge=0, le=10)        # has default -> "parameter"

class MyEngine(Engine):
    id = "my_engine"; number = 99; name = "My Engine"
    description = "..."; subsystem = "statistics"
    domains = ["physics"]; primary_packages = ["numpy"]; optional_packages = []
    data_modalities = ["tabular"]; limitations = ["..."]; planned = ["feature not built yet"]
    status = ImplementationStatus.PARTIAL       # be honest
    benchmark = "What the reference benchmark checks"

    @algorithm("poly_fit", inputs=FitInputs, capabilities=["regression"],
               backend="numpy.polyfit", requires=[],          # importable module names
               assumptions=["Gaussian i.i.d. residuals"], complexity="O(n d^2)")
    def poly_fit(self, p: FitInputs, ctx) -> Out:
        """One-line description used in the catalog."""
        rng = ctx.rng()                        # seeded numpy Generator; never use global RNG
        ctx.progress(0.5, "fitting")           # progress reporting
        ctx.check_cancelled()                  # cooperative cancellation in long loops
        out = Out({"coefficients": ...})       # JSON-serializable after to_jsonable (numpy ok)
        out.check("residuals_finite", True)    # validation checks -> ValidationResult
        out.uncertainty.append(UncertaintyEstimate(quantity="slope", estimate=1.0, lower=0.9, upper=1.1,
                               level=0.95, kind="confidence_interval", source="parameter", method="OLS"))
        out.visualizations.append(viz.scatter("Fit", x, y))   # machine-readable Plotly spec
        out.warnings.append("...")
        return out
```

## Rules

1. **No placeholders presented as working.** A capability that is not built goes in `planned`, or is
   declared with `status=ImplementationStatus.PLANNED` (the runtime refuses to run it).
2. **Optional backends.** Put needed modules in `requires=[...]`. The registry reports
   `available=False`, along with the missing modules, when they are not installed. Do not import optional
   packages at module top level; import them inside the algorithm.
3. **Never `eval` user text.** Use `ucip.core.expressions.parse_expression` / `compile_numeric`.
   Never unpickle untrusted data.
4. **Reproducibility.** All randomness comes from `ctx.rng()` (seeded from the request). For sub-runs
   (replications, nested executions) use `ctx.child(key=i)` or `ctx.child(seed)`: the child shares
   cancellation and the artifact sink, gets a deterministic, independent seed and its own log, and can map
   its progress into a range of the parent's with `progress_range=(a, b)`.
5. **Science honesty.** Report assumptions, diagnostics, convergence, uncertainty and what the
   interval means. Never label correlation as causation, a fitted model as proven, or a single
   indicator as evidence of chaos, criticality or emergence.
6. **Bounded resources.** Validate sizes with pydantic `Field(le=...)`. Use `_shared.as_array`
   (it rejects NaN/inf and oversized arrays). Shared helpers live in the private package
   `ucip.engines._shared` (array checks, ODE right-hand sides, `GraphInput` conversion, Motter–Lai cascades);
   engines import from there, never from another engine module. Return NumPy arrays rather than lists for
   bulk numeric outputs: arrays above `UCIP_MAX_OUTPUT_ELEMENTS` (default 1,000,000 elements) are not inlined
   in JSON; the runtime stores each whole as a `.npy` artifact and the output keeps a summary (shape, dtype,
   statistics, a labelled strided sample, sha256). Python lists are not subject to this policy.
7. **Tests.** Each engine has `tests/engines/test_<id>.py`, with at least one independently checkable
   reference benchmark (analytical solution, known optimum or known ground truth) and tolerances
   suited to the method. Use the `run` fixture from `tests/conftest.py`.
8. **Docs.** `docs/engines/<id>.md` covers: problem solved, foundations, algorithms, package
   integrations, inputs, output interpretation, assumptions, complexity, limitations, example use
   cases, validation benchmark and implementation status.

## Contract surface (implemented by the base class)

`describe()`, `list_capabilities()`, `list_algorithms()`, `get_input_schema(alg)`,
`get_output_schema(alg)`, `get_parameter_schema(alg)`, `validate_input(alg, payload)`,
`estimate_resources(alg, payload)` (override with `estimate_<alg>(self, inputs)`), `execute(request)`,
`validate_result(alg, out)`, `get_visualization_specs(alg, out)`, `health_check()`.
