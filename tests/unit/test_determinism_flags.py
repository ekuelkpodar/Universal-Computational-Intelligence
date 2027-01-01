"""Algorithm metadata must not call an algorithm deterministic when its code draws from the run's generator.

``deterministic`` decides whether a seedless result may be cached and whether the workbench says "set a seed".
A static scan of the algorithm bodies keeps the flag honest; the runtime additionally counts unseeded draws
(see test_unseeded_randomness.py) for randomness reached through helpers.
"""

import ast
import pathlib
import re

import ucip.engines

ROOT = pathlib.Path(ucip.engines.__file__).parent


def test_no_algorithm_declared_deterministic_draws_from_ctx_rng():
    wrong = []
    for f in sorted(ROOT.glob("*.py")):
        src = f.read_text()
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, ast.FunctionDef):
                continue
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "id", None) == "algorithm":
                    det = {k.arg: k.value for k in d.keywords}.get("deterministic")
                    declared = True if det is None else getattr(det, "value", None)
                    if declared is not False and re.search(r"ctx\.rng\(", ast.get_source_segment(src, node)):
                        wrong.append(f"{f.stem}.{d.args[0].value}")
    assert wrong == []


def test_registry_reports_stochastic_algorithms():
    from ucip.core.registry import get_registry

    eng = get_registry().get("statistical")
    assert eng.algorithm_metadata(eng._algo("bootstrap_ci")).deterministic is False
    assert eng.algorithm_metadata(eng._algo("regression")).deterministic is True
