"""Imported once by the forkserver so that isolated workers start warm.

A forked worker inherits every module the forkserver has imported and every cache it has filled. Anything
done here is paid once per server; anything missing is paid again by every job. Measured per job on the
development machine before each item was added: importing ``ucip.runtime.jobs`` (the worker entry point)
about 0.23 s, SymPy's lazy imports on first arithmetic and in ``lambdify`` about 0.07 s, package-version
lookups and ``platform.platform()`` about 0.03 s, the ``threadpoolctl`` library scan about 0.01 s.
Nothing here is engine-specific; it only warms code every job uses.
"""

import ucip.runtime.jobs as _jobs
from ucip.core.engine import _platform_string, package_version
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.registry import get_registry

_registry = get_registry()
compile_numeric(parse_expression("sin(x)^2 + x*y - exp(z)/2"), ["x", "y", "z"])
_platform_string()
for _pkg in {"numpy", "scipy", *(r for e in _registry.engines() for a in e._algorithms.values() for r in a.requires)}:
    package_version(_pkg)
_jobs.threadpool_controller()
