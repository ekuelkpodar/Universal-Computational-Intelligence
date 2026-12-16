# Contributing

1. **Read** [docs/ENGINE_DEVELOPMENT.md](docs/ENGINE_DEVELOPMENT.md) and use `packages/ucip/src/ucip/engines/numerical.py` as the reference engine.
2. **Use established libraries.** Reimplement only when no maintained, permissively licensed package exists, and say so in the docstring.
3. **Be honest about status.** Mark algorithms `IMPLEMENTED`, `EXPERIMENTAL`, `PARTIAL`, `OPTIONAL`, `EXTERNAL` or `PLANNED`.
   Declare optional backends with `requires=[...]`. Never return placeholder numbers.
4. **Validate.** Every algorithm adds self-checks (`out.check(...)`). Every engine has reference-solution tests in
   `tests/engines/test_<engine>.py` that compare against analytic or published solutions, with tight tolerances.
5. **Never evaluate untrusted text.** Use `ucip.core.expressions` for formulas. No `eval`, `exec`, `pickle` or `sympify` on user input.
6. **Seed everything** through `ctx.rng()`. Report progress with `ctx.progress()` and honour `ctx.check_cancelled()` in loops.
7. **Uncertainty and assumptions** belong in the result (`Out.uncertainty`, `Out.assumptions`), not only in the docs.
8. **Checks before a PR:** `ruff check packages tests`, `pytest -q`, `python benchmarks/run_benchmarks.py`, and `ucip catalog` when engines change.
9. **Security:** no secrets in code, tests or fixtures. Add domain data only if it is synthetic or properly licensed and de-identified.
