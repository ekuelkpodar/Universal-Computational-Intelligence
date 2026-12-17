"""CAREX / DAREX: score ``control_systems.lqr`` against the exact solutions of SLICOT's Riccati benchmarks.

Source: SLICOT's benchmark generators BB01AD (CAREX, continuous time; Abels & Benner, SLICOT Working Note 1999-14)
and BB02AD (DAREX, discrete time; Abels & Benner, SLICOT Working Note 1999-16), in the SLICOT reference library
(https://github.com/SLICOT/SLICOT-Reference, BSD-3-Clause; read at commit 5eeb845d). The examples below are
transcribed from those routines: only the ones for which the routine returns the exact solution X, so that the
engine is compared with a known answer rather than with another solver. Notation as in the routines:

    CARE  0 = Q + A'X + XA - X B R^-1 B' X
    DARE  0 = A'XA - X - A'XB (R + B'XB)^-1 B'XA + Q        (S = 0 in every example used here)

The transcription is checked, not trusted: every example is built in 50-digit arithmetic (mpmath) and its exact X
must satisfy its equation to 1e-30 relative, and must be the stabilizing solution. The parameter sweeps are chosen
here (the routines' defaults are included); the SLICOT notes say in which direction each example gets harder.
SLICOT is BSD-3-Clause, Copyright (c) 1996-2026, The SLICOT Team; see reference_data/slicot/ for the licence.
"""

from __future__ import annotations

from typing import Any

import mpmath as mp
import numpy as np

DPS = 50  # working precision (decimal digits) for building and checking the examples
SLICOT_COMMIT = "5eeb845d"  # full hash in reference_data/slicot/NOTICE.md


def _m(rows) -> mp.matrix:
    return mp.matrix([[mp.mpf(v) for v in r] for r in rows])


def _eye(n: int) -> mp.matrix:
    return mp.eye(n)


def _diag(vals) -> mp.matrix:
    return mp.diag([mp.mpf(v) if not isinstance(v, mp.mpf) else v for v in vals])


def _reflector3() -> mp.matrix:
    """The symmetric orthogonal V = I - (2/3) 11' used by CAREX 2.6 and DAREX 2.4 (DLASET with -2/3, 1/3)."""
    t = mp.mpf(2) / 3
    return mp.matrix([[1 - t if i == j else -t for j in range(3)] for i in range(3)])


# --------------------------------------------------------------------------- CAREX (BB01AD)
def carex(no: str, p: float | None = None) -> dict[str, Any]:
    """Build CAREX example ``no`` ('1.1', ..., '3.2') with parameter ``p`` (BB01AD's DPAR(1); None = default)."""
    one, two = mp.mpf(1), mp.mpf(2)
    if no == "1.1":  # Laub 1979, Ex. 1
        A, B, Q, R = _m([[0, 1], [0, 0]]), _m([[0], [1]]), _diag([1, 2]), _eye(1)
        X = _m([[2, 1], [1, 2]])
    elif no == "1.2":  # Laub 1979, Ex. 2: uncontrollable-unobservable data
        A, B = _m([[4, 3], [-4.5, -3.5]]), _m([[1], [-1]])
        Q, R = _m([[9, 6], [6, 4]]), _eye(1)
        t = one + mp.sqrt(two)
        X = _m([[9, 6], [6, 4]]) * t
    elif no == "2.1":  # Arnold/Laub 1984, Ex. 1: (A,B) unstabilizable as eps -> 0
        e = mp.mpf(1e-6 if p is None else p)
        A, B = _diag([1, -2]), mp.matrix([[e], [0]])
        C = _m([[1, 1]])
        Q, R = C.T * C, _eye(1)
        t = mp.sqrt(1 + e * e)
        x12 = one / (2 + t)
        X = mp.matrix([[(1 + t) / e / e, x12], [x12, (1 - e * x12) * (1 + e * x12) / 4]])
    elif no == "2.3":  # Kenney/Laub/Wette 1989, Ex. 2: ill conditioned as eps -> oo
        e = mp.mpf(1e7 if p is None else p)
        A, B, Q, R = mp.matrix([[0, e], [0, 0]]), _m([[0], [1]]), _eye(2), _eye(1)
        t = mp.sqrt(1 + 2 * e)
        X = mp.matrix([[t / e, 1], [1, t]])
    elif no == "2.4":  # Bai/Qian 1994: ill-conditioned Hamiltonian as eps -> 0
        e = mp.mpf(1e-7 if p is None else p)
        T = e + 1
        A, B, Q, R = mp.matrix([[T, 1], [1, T]]), _eye(2), _diag([e * e, e * e]), _eye(2)
        x11 = (2 * T + mp.sqrt(two) * (mp.sqrt(T * T + 1) + e)) / 2
        x12 = x11 / (x11 - T)
        X = mp.matrix([[x11, x12], [x12, x11]])
    elif no == "2.5":  # Laub 1992: H-infinity problem, Hamiltonian eigenvalues +/- eps +/- i
        e = mp.mpf(0 if p is None else p)
        A, B = mp.matrix([[3 - e, 1], [4, 2 - e]]), _m([[1], [1]])
        Q = mp.matrix([[4 * e - 11, 2 * e - 5], [2 * e - 5, 2 * e - 2]])
        R, X = _eye(1), _m([[2, 1], [1, 1]])
    elif no == "2.6":  # Petkov et al. 1987: increasingly badly scaled Hamiltonian as eps -> oo
        e = mp.mpf(1e7 if p is None else p)
        V = _reflector3()
        A = V * _diag([e, 2 * e, 3 * e]) * V
        B, R = _eye(3), _diag([e, e, e])
        Q = V * _diag([1 / e, 1, e]) * V
        t = e * e
        X = V * _diag([t + mp.sqrt(t * t + 1), 2 * t + mp.sqrt(4 * t * t + e), 3 * t + e * mp.sqrt(9 * t + 1)]) * V
    elif no == "3.2":  # Laub 1979, Ex. 5: circulant, scalable (default n = 64)
        n = 64 if p is None else int(p)
        A = mp.matrix(n, n)
        for i in range(n):
            A[i, i] = -2
            A[i, (i + 1) % n] = 1
            A[(i + 1) % n, i] = 1
        B, Q, R = _eye(n), _eye(n), _eye(n)
        th = 2 * mp.pi / n
        c = [mp.cos(th * i) for i in range(n)]
        lam = [-2 + 2 * ci + mp.sqrt(5 + 4 * ci * (ci - 2)) for ci in c]
        col = [mp.fsum(lam[i] * mp.cos(th * i * j) for i in range(n)) / n for j in range(n)]
        X = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                X[i, j] = col[(i - j) % n]
    else:
        raise KeyError(no)
    return {"kind": "CARE", "no": no, "param": p if p is not None else _DEFAULTS.get(("CARE", no)),
            "A": A, "B": B, "Q": Q, "R": R, "X": X}


# --------------------------------------------------------------------------- DAREX (BB02AD)
def darex(no: str, p: float | None = None) -> dict[str, Any]:
    """Build DAREX example ``no`` with parameter ``p`` (BB02AD's DPAR(1), or n for 4.1; None = default)."""
    if no == "1.3":  # Jonckheere 1981
        A, B, Q, R = _m([[0, 1], [0, 0]]), _m([[0], [1]]), _m([[1, 2], [2, 4]]), _eye(1)
        X = mp.matrix([[1, 2], [2, 2 + mp.sqrt(5)]])
    elif no == "2.1":  # Laub 1979, Ex. 2 (discrete): R = eps
        e = mp.mpf(1e6 if p is None else p)
        A, B = _m([[4, 3], [-4.5, -3.5]]), _m([[1], [-1]])
        Q, R = _m([[9, 6], [6, 4]]), mp.matrix([[e]])
        X = Q * ((1 + mp.sqrt(1 + 4 * e)) / 2)
    elif no == "2.3":  # increasingly badly scaled as eps -> oo
        e = mp.mpf(1e6 if p is None else p)
        A, B, Q, R = mp.matrix([[0, e], [0, 0]]), _m([[0], [1]]), _eye(2), _eye(1)
        X = _diag([1, 1 + e * e])
    elif no == "2.4":  # Petkov et al. 1989: increasingly bad scaling as eps -> oo
        e = mp.mpf(1e6 if p is None else p)
        V = _reflector3()
        A = V * _diag([0, 1, 3]) * V
        B, R, Q = _eye(3), _diag([e, e, e]), V * _diag([e, e, e]) * V
        X = V * _diag([e, e * (1 + mp.sqrt(5)) / 2, e * (9 + mp.sqrt(85)) / 2]) * V
    elif no == "2.5":  # Pappas et al. 1980: process control of a paper machine (n = 4)
        tau = mp.mpf(1e8 if p is None else p)
        D, K, r = mp.mpf(1), mp.mpf(1), mp.mpf(0.25)
        t = D / tau
        beta, alpha = K * t, 1 - t
        A = mp.matrix(4, 4)
        A[0, 0] = alpha
        for i in range(3):
            A[i + 1, i] = 1
        B = mp.matrix(4, 1)
        B[0, 0] = beta
        C = mp.matrix(1, 4)
        C[0, 3] = 1
        Q, R = C.T * C, mp.matrix([[r]])
        b2 = beta * beta
        tt = r * (alpha + 1) * (alpha - 1) + b2
        X = _eye(4)
        X[0, 0] = (tt + mp.sqrt(tt * tt + 4 * b2 * r)) / 2 / b2
    elif no == "4.1":  # Pappas et al. 1980, Ex. 3: scalable (default n = 100), R = 1
        n = 100 if p is None else int(p)
        A = mp.matrix(n, n)
        for i in range(n - 1):
            A[i, i + 1] = 1
        B = mp.matrix(n, 1)
        B[n - 1, 0] = 1
        Q, R = _eye(n), _eye(1)
        X = _diag(list(range(1, n + 1)))
    else:
        raise KeyError(no)
    return {"kind": "DARE", "no": no, "param": p if p is not None else _DEFAULTS.get(("DARE", no)),
            "A": A, "B": B, "Q": Q, "R": R, "X": X}


_DEFAULTS = {("CARE", "2.1"): 1e-6, ("CARE", "2.3"): 1e7, ("CARE", "2.4"): 1e-7, ("CARE", "2.5"): 0.0,
             ("CARE", "2.6"): 1e7, ("CARE", "3.2"): 64, ("DARE", "2.1"): 1e6, ("DARE", "2.3"): 1e6,
             ("DARE", "2.4"): 1e6, ("DARE", "2.5"): 1e8, ("DARE", "4.1"): 100}

# (kind, number, parameter values); None is the routine's default. Harder direction per the SLICOT notes.
CASES: list[tuple[str, str, list]] = [
    ("CARE", "1.1", [None]), ("CARE", "1.2", [None]),
    ("CARE", "2.1", [1.0, 1e-2, 1e-4, None, 1e-8]),  # unstabilizable as eps -> 0
    ("CARE", "2.3", [1.0, 1e2, 1e4, None, 1e10]),  # ill conditioned as eps -> oo
    ("CARE", "2.4", [1.0, 1e-2, 1e-4, None, 1e-9]),  # ill-conditioned Hamiltonian as eps -> 0
    ("CARE", "2.5", [None, 1.0, 10.0, 100.0]),  # no stabilizing X at eps = 0; Q indefinite for eps < 2.77
    ("CARE", "2.6", [1.0, 1e2, 1e4, None, 1e9]),  # badly scaled as eps -> oo
    ("CARE", "3.2", [None]),
    ("DARE", "1.3", [None]),
    ("DARE", "2.1", [1.0, 1e2, 1e4, None, 1e8]),
    ("DARE", "2.3", [1.0, 1e2, 1e4, None, 1e8]),  # badly scaled as eps -> oo
    ("DARE", "2.4", [1.0, 1e2, 1e4, None, 1e8]),  # bad scaling as eps -> oo
    ("DARE", "2.5", [1e2, 1e4, 1e6, None]),
    ("DARE", "4.1", [20, None]),
]


# Outcomes that are not a solve, and why. Anything else must succeed.
NO_STABILIZING_SOLUTION = {("CARE", "2.5", 0.0)}  # Hamiltonian eigenvalues +/- eps +/- i lie on the imaginary axis
REFUSED_Q_INDEFINITE = {("CARE", "2.5", 0.0), ("CARE", "2.5", 1.0)}  # lqr requires Q >= 0; Q is indefinite for eps < 2.77


def key(ex: dict[str, Any]) -> tuple:
    return (ex["kind"], ex["no"], ex["param"])


def build(kind: str, no: str, p) -> dict[str, Any]:
    with mp.workdps(DPS):
        return carex(no, p) if kind == "CARE" else darex(no, p)


def _fro(M: mp.matrix) -> mp.mpf:
    return mp.sqrt(mp.fsum(M[i, j] ** 2 for i in range(M.rows) for j in range(M.cols)))


def exact_check(ex: dict[str, Any]) -> dict[str, Any]:
    """Relative residual of the exact X in 50-digit arithmetic, and whether X is the stabilizing solution."""
    with mp.workdps(DPS):
        return _exact_check(ex)


def _exact_check(ex: dict[str, Any]) -> dict[str, Any]:
    A, B, Q, R, X = ex["A"], ex["B"], ex["Q"], ex["R"], ex["X"]
    if ex["kind"] == "CARE":
        K = mp.inverse(R) * B.T * X
        res = Q + A.T * X + X * A - X * B * K
        terms = _fro(Q) + 2 * _fro(A.T * X) + _fro(X * B * K)
        Acl, disc = A - B * K, False
    else:
        K = mp.inverse(R + B.T * X * B) * (B.T * X * A)
        res = A.T * X * A - X - A.T * X * B * K + Q
        terms = _fro(A.T * X * A) + _fro(X) + _fro(A.T * X * B * K) + _fro(Q)
        Acl, disc = A - B * K, True
    acl = np.array(Acl.tolist(), dtype=float)
    eig = np.linalg.eigvals(acl)
    stab = bool(np.all(np.abs(eig) < 1)) if disc else bool(np.all(eig.real < 0))
    sym = _fro(X - X.T) / _fro(X)
    return {"relative_residual": float(_fro(res) / terms), "stabilizing": stab, "symmetric": float(sym)}


def to_float(M: mp.matrix) -> list[list[float]]:
    return [[float(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]


def run(registry, ex: dict[str, Any], refine: bool = True) -> dict[str, Any]:
    from ucip.core.schemas import EngineRequest

    inputs: dict[str, Any] = {k: to_float(ex[k]) for k in ("A", "B", "Q", "R")}
    inputs["refine"] = refine
    if ex["kind"] == "DARE":
        inputs["dt"] = 1.0
    res = registry.get("control_systems").execute(EngineRequest(engine_id="control_systems", algorithm_id="lqr",
                                                                inputs=inputs))
    row = {"kind": ex["kind"], "no": ex["no"], "param": ex["param"], "n": ex["A"].rows, "m": ex["B"].cols,
           "status": res.status.value}
    if res.status.value != "succeeded":
        row["errors"] = res.errors
        return row
    Xe = np.array(to_float(ex["X"]))
    S = np.asarray(res.outputs["S"], dtype=float)
    row["rel_err"] = float(np.linalg.norm(S - Xe) / np.linalg.norm(Xe))
    row["digits"] = float(min(16.0, -np.log10(row["rel_err"]))) if row["rel_err"] > 0 else 16.0
    row["checks"] = {c["name"]: c["passed"] for c in res.validation.checks}
    row["stable"] = res.outputs["stable"]
    row["warnings"] = res.warnings
    row["residual"] = res.outputs["riccati_relative_residual"]
    row["steps"] = res.outputs["newton_refinement_steps"]["python_control"]
    return row


def all_examples():
    for kind, no, params in CASES:
        for p in params:
            yield build(kind, no, p)
