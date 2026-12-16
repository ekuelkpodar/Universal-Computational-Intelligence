# Engine 26 — Symbolic Computing Engine (`symbolic_computing`)

## Problem solved
Exact computer algebra on user-supplied expressions, safely: every input string is parsed by
`ucip.core.expressions` (an AST whitelist; `sympify`/`eval` never see user text), every result comes
with LaTeX, and potentially unbounded SymPy calls run under a wall-clock budget in a killable process.

## Scientific & mathematical foundations
SymPy's algorithms: heuristic simplification and rewriting, exact differentiation, the Risch–Norman /
heuristic / Meijer-G integration pipeline, `solveset` for single equations over ℝ or ℂ and `solve` for
systems, sparse polynomial arithmetic (`Poly`: degree, coefficients, factorization, roots, gcd/lcm,
division, discriminant), series expansion, the Gruntz algorithm for limits and symbolic matrix algebra.
Dimensional analysis uses exact rational exponent vectors over user-declared base dimensions:
products add exponents, powers scale them (numeric exponents only), every additive term and both
sides of an equation must agree, and transcendental function arguments must be dimensionless.

## Algorithms
| id | backend | status |
|---|---|---|
| `transform` (simplify, expand, factor, together, apart, cancel, trigsimp, expand_trig, powsimp, logcombine, radsimp, collect, nsimplify) | sympy | implemented |
| `differentiate` | sympy.diff | implemented |
| `integrate` | sympy.integrate | implemented |
| `solve` | sympy.solveset / sympy.solve | implemented |
| `polynomial` | sympy.Poly | implemented |
| `series` | sympy.series | implemented |
| `limit` | sympy.limit | implemented |
| `matrix` | sympy.Matrix | implemented |
| `substitute` | sympy.subs | implemented |
| `dimensional_analysis` | exact exponent algebra | implemented |

## Package integrations
SymPy only (core dependency). symengine is a planned faster backend.

## Inputs
Expressions in the safe language (`^` or `**` for powers; functions such as `sin`, `exp`, `log`,
`sqrt`, `Abs`); equations as `"lhs = rhs"`; limits/points as expressions (`"oo"`, `"-oo"`, `"0"`);
matrices as rows of expression strings (≤ 6×6); dimensions as
`{"v": {"L": 1, "T": -1}, "m": {"M": 1}}`. `timeout_s` (≤ 60 s) bounds each SymPy call.
Note: `E`, `e`, `I`, `pi`, `oo` are reserved constants.

## Output interpretation
Each result has `result` (SymPy string) and `latex`. `found: false` with a message means the
computation did not finish within the budget ("not found within budget"), not that no answer exists.
`integrate` warns when SymPy returns an unevaluated integral (no closed form found) and checks
indefinite results by differentiation; `transform` checks equivalence to the input; `solve` checks
that solutions satisfy the equations.

## Assumptions
All symbols are real (parser convention) — except `solve` with `domain="complex"`, which re-declares
the unknowns as complex. Integration constants are omitted.

## Computational complexity
Simplification, integration and solving are heuristic and can be exponential in expression size;
the parser bounds input size (≤ 2000 characters, ≤ 400 AST nodes) and the budget bounds wall time.

## Known limitations
Budgeted calls run in a forkserver child process that is killed on timeout; where processes cannot be
started (daemonic workers, unimportable `__main__`) or `UCIP_SYMBOLIC_ISOLATION=thread` is set, a
daemon thread is used instead, which cannot be killed and keeps consuming CPU until it finishes.
Scripts using this engine should guard their entry point with `if __name__ == "__main__":`.
No `dsolve`, unit conversion or Gröbner bases yet. SymPy canonicalizes on parsing (`x - x → 0`), so
cancelled terms are invisible to dimensional analysis.

## Example use cases
- Derive and simplify a gradient for a model, with LaTeX for a report.
- Solve an equilibrium condition symbolically.
- Check that a proposed physical law is dimensionally consistent.

```json
{"engine_id": "symbolic_computing", "algorithm_id": "dimensional_analysis",
 "inputs": {"expression": "En = m*c^2",
            "dimensions": {"En": {"M": 1, "L": 2, "T": -2}, "m": {"M": 1}, "c": {"L": 1, "T": -1}}}}
```

## Validation benchmark
`d/dx sin(x²) = 2x cos(x²)`; `∂³(x³y²)/∂x²∂y = 12xy`; `simplify(sin²x + cos²x) = 1`;
`factor(x² − 5x + 6) = (x − 3)(x − 2)`; `∫exp(−x²)dx over ℝ = √π`; roots of `x² − 5x + 6` are {2, 3};
`x² + 1 = 0` has {±i} over ℂ and ∅ over ℝ; `E = mc² + mgh` is consistent while `E = mc + mv²/2` is
not; a hard integral with a 0.2 s budget returns `found: false` (`tests/engines/test_symbolic_computing.py`).

## Implementation status
Implemented: all algorithms above. Planned: `dsolve`, unit conversion via `sympy.physics.units`,
Gröbner bases, symengine backend.
