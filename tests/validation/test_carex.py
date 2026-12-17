"""External validation of control_systems.lqr against the exact solutions of SLICOT's CAREX and DAREX Riccati
benchmarks (example definitions transcribed from BB01AD/BB02AD; see validation/carex.py). Nothing is downloaded,
so these always run. Floors sit below the accuracy measured in docs/EXTERNAL_VALIDATION.md.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "validation" / "carex.py"
_spec = importlib.util.spec_from_file_location("carex", _PATH)
C = importlib.util.module_from_spec(_spec)
sys.modules["carex"] = C
_spec.loader.exec_module(C)

pytest.importorskip("control")
pytest.importorskip("mpmath")

EXAMPLES = list(C.all_examples())
IDS = [f"{e['kind']}{e['no']}-{e['param']}" for e in EXAMPLES]


@pytest.mark.parametrize("ex", EXAMPLES, ids=IDS)
def test_transcribed_solution_is_exact_and_stabilizing(ex):
    chk = C.exact_check(ex)
    assert chk["relative_residual"] < 1e-30 and chk["symmetric"] < 1e-30, chk
    assert chk["stabilizing"] == (C.key(ex) not in C.NO_STABILIZING_SOLUTION), chk


def test_transcription_spot_values():
    # values that can be checked by hand against the BB01AD/BB02AD documentation
    assert C.to_float(C.build("CARE", "1.1", None)["X"]) == [[2.0, 1.0], [1.0, 2.0]]
    assert C.to_float(C.build("DARE", "4.1", 5)["X"]) == [[float(i + 1) if i == j else 0.0 for j in range(5)] for i in range(5)]
    x = C.to_float(C.build("DARE", "1.3", None)["X"])
    assert abs(x[1][1] - (2 + 5**0.5)) < 1e-15


@pytest.fixture(scope="module")
def rows(registry):
    return {C.key(ex): C.run(registry, ex) for ex in EXAMPLES}


def test_engine_accuracy_against_exact_solutions(rows):
    solved = {k: r for k, r in rows.items() if r["status"] == "succeeded"}
    assert min(r["digits"] for r in solved.values()) >= 7.0, sorted((r["digits"], k) for k, r in solved.items())[:3]
    good = sorted(r["digits"] for r in solved.values())
    assert good[len(good) // 2] >= 14.5
    for k, r in solved.items():
        assert r["checks"]["matches_scipy_are"] and r["checks"]["riccati_residual_small"], (k, r["checks"])


def test_refinement_recovers_badly_scaled_carex_2_6(rows):
    # without Newton refinement eps = 1e4 gave 7 digits and eps = 1e7 gave 1.6 digits
    for eps in (1e2, 1e4, 1e7):
        assert rows[("CARE", "2.6", eps)]["digits"] >= 14, rows[("CARE", "2.6", eps)]


def test_expected_refusals_and_failures(rows):
    for k in C.REFUSED_Q_INDEFINITE:
        assert rows[k]["status"] == "failed" and "positive semidefinite" in rows[k]["errors"][0]
    r = rows[("CARE", "2.6", 1e9)]  # the Schur-based solvers do not return a finite solution here
    assert r["status"] == "failed" or r["digits"] >= 10, r
    unexpected = [k for k, r in rows.items() if r["status"] != "succeeded"
                  and k not in C.REFUSED_Q_INDEFINITE and k != ("CARE", "2.6", 1e9)]
    assert not unexpected, unexpected


def test_marginal_closed_loop_is_flagged(rows):
    # CAREX 2.4 with eps = 1e-9: the exact closed loop has an eigenvalue near -1e-9, inside the stability tolerance
    r = rows[("CARE", "2.4", 1e-9)]
    assert r["digits"] >= 9 and r["checks"]["closed_loop_stable"] is False
