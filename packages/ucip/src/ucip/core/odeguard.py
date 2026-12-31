"""Guards for ODE integration with user-supplied right-hand sides.

A parameter such as K = 0 in r*N*(1 - N/K), or a state started where the model blows up, gives a right-hand
side that returns inf/NaN or a solution that diverges. LSODA and the other adaptive solvers then shrink the step
without bound and a run can take minutes before failing. ``guard`` makes a non-finite derivative raise at once,
and ``blowup_event`` stops the integration once any state component exceeds ``bound`` in magnitude.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

BLOWUP_BOUND = 1e100


class NonFiniteDerivative(ArithmeticError):
    """The right-hand side returned NaN or infinity."""


def guard(f: Callable) -> Callable:
    def g(t, y, *args):
        d = f(t, y, *args)
        if not np.all(np.isfinite(d)):
            raise NonFiniteDerivative(f"right-hand side is not finite at t={float(t):.6g}")
        return d

    return g


def blowup_event(bound: float = BLOWUP_BOUND) -> Callable:
    def ev(t, y, *args):
        return bound - float(np.max(np.abs(y))) if np.all(np.isfinite(y)) else -1.0

    ev.terminal = True
    return ev
