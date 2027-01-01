"""Guards for ODE integration with user-supplied right-hand sides.

A parameter such as K = 0 in r*N*(1 - N/K), or a state started where the model blows up, gives a right-hand
side that returns inf/NaN or a solution that diverges. LSODA and the other adaptive solvers then shrink the step
without bound and a run can take minutes before failing. ``guard`` makes the integration stop at once, by
raising ``NonFiniteDerivative``, when the right-hand side returns a non-finite value or is evaluated at a state
whose magnitude exceeds ``bound``.

The bound is checked inside the right-hand side rather than with a terminal ``solve_ivp`` event: an event is
located by root-finding on the dense interpolant, which near a blow-up can disagree with the stepped state, and
the root-finder then fails with "f(a) and f(b) must have different signs".
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

BLOWUP_BOUND = 1e100


class NonFiniteDerivative(ArithmeticError):
    """The right-hand side returned NaN or infinity, or the state diverged beyond the bound."""


def guard(f: Callable, bound: float = BLOWUP_BOUND) -> Callable:
    def g(t, y, *args):
        if not np.all(np.isfinite(y)) or float(np.max(np.abs(y), initial=0.0)) > bound:
            raise NonFiniteDerivative(f"the solution diverged (|state| > {bound:.0e}) near t={float(t):.6g}")
        d = f(t, y, *args)
        if not np.all(np.isfinite(d)):
            raise NonFiniteDerivative(f"right-hand side is not finite at t={float(t):.6g}")
        return d

    return g
