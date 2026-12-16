"""Turn numeric coefficients of discovered equations into named parameters (and back).

Uses the safe expression parser; never ``eval``.
"""

from __future__ import annotations

import sympy as sp

from ucip.core.expressions import parse_expression


def parametrize_equations(equations: dict[str, str], state_vars: list[str]) -> tuple[dict[str, str], dict[str, float]]:
    """Replace each numeric coefficient by a parameter ``c0, c1, ...``.

    Returns ``(parametrized_equations, initial_values)``. Integer exponents are left untouched.
    """
    out: dict[str, str] = {}
    p0: dict[str, float] = {}
    k = 0
    for var, text in equations.items():
        expr = sp.expand(parse_expression(text, state_vars))
        terms = sp.Add.make_args(expr)
        new_terms = []
        for term in terms:
            coeff, rest = term.as_coeff_Mul()
            if coeff == 0:
                continue
            name = f"c{k}"
            k += 1
            p0[name] = float(coeff)
            new_terms.append(sp.Symbol(name) * rest)
        out[var] = str(sp.Add(*new_terms)) if new_terms else "0"
    return out, p0


def substitute(equations: dict[str, str], params: dict[str, float]) -> dict[str, str]:
    res = {}
    for var, text in equations.items():
        expr = parse_expression(text)  # parameters and state variables are both free symbols here
        subs = {s: sp.Float(float(params[s.name]), 8) for s in expr.free_symbols if s.name in params}
        res[var] = str(expr.subs(subs))
    return res
