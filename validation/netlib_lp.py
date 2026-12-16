"""Netlib LP external validation: score ``optimization.linear_program`` against the published optimal objectives.

Optimal values are parsed from netlib's ``lp/data/readme`` (PROBLEM SUMMARY TABLE, 11 significant digits); problem
data from the SuiteSparse Matrix Collection's LPnetlib group, which states each problem as
``minimize c'x + z0 subject to Ax = b, lo <= x <= hi`` (inequalities already turned into equalities with slack
columns). Neither is committed: ``scripts/fetch_netlib_lp.py`` caches them and this module checks the SHA-256 hashes
in ``validation/reference_data/netlib_lp/MANIFEST.json``. The archives are read in memory, by expected member name,
never extracted.

Accuracy is the log relative error of the objective, ``-log10(|f - f*| / |f*|)``, capped at 11 (the digits the
readme prints). The readme gives the MINOS 5.3 values of its summary table and, for problems where other solvers
disagreed, CPLEX and MINOS-on-MIPS values; each available reference is scored separately.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent / "reference_data" / "netlib_lp"
CACHE = ROOT / "cache"
CAP = 11.0
INF = 1e300  # SuiteSparse writes infinite bounds as +-1e308


def manifest() -> dict[str, Any]:
    return json.loads((ROOT / "MANIFEST.json").read_text())


def missing_or_changed() -> dict[str, str]:
    bad = {}
    for rel, meta in manifest()["files"].items():
        path = CACHE / rel
        if not path.exists():
            bad[rel] = "not fetched"
        elif hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            bad[rel] = "sha256 mismatch"
    return bad


def problems() -> list[str]:
    return sorted(rel[: -len(".tar.gz")] for rel in manifest()["files"] if rel.endswith(".tar.gz"))


def _key(problem: str) -> str:
    return "lp_" + problem.lower().replace(".", "_")


def optimal_values() -> dict[str, dict[str, str | None]]:
    """Reference optima as printed in the readme, by SuiteSparse name.

    ``minos``: the PROBLEM SUMMARY TABLE (MINOS 5.3 on a VAX). ``cplex`` and ``minos_mips``: the later table of values
    that "differ from those shown above" (CPLEX on a Sparc; MINOS 5.3 on a MIPS processor), where given.
    """
    text = (CACHE / "readme").read_text(errors="replace")
    start = re.search(r"^\s*PROBLEM SUMMARY TABLE\s*$", text, re.M)
    end = re.search(r"^\s*BOUND-TYPE TABLE\s*$", text, re.M)
    if not start or not end or end.start() < start.end():
        raise ValueError("readme: PROBLEM SUMMARY TABLE heading not found")
    out: dict[str, dict[str, str | None]] = {}
    for ln in text[start.end():end.start()].splitlines():
        m = re.match(rf"^(\S+)\s+\d+\s+\d+\s+\d+\s+\d+\s+(?:BR|B|R)?\s*({_VAL})\s*$", ln.rstrip())
        if m:
            out[_key(m.group(1))] = {"minos": m.group(2), "cplex": None, "minos_mips": None}
    head = re.search(r"^Problem\s+CPLEX\(Sparc\)\s+MINOS\(MIPS\)\s*$", text, re.M)
    if not head:
        raise ValueError("readme: CPLEX/MINOS(MIPS) table not found")
    split = head.group(0).index("MINOS(MIPS)") - 4  # values right-aligned under each heading
    for ln in text[head.end():].splitlines()[1:]:
        if not ln.strip():
            if out and any(v["cplex"] or v["minos_mips"] for v in out.values()):
                break
            continue
        name = ln.split()[0]
        for m in re.finditer(_VAL, ln):
            col = "cplex" if m.start() < split else "minos_mips"
            if _key(name) in out:
                out[_key(name)][col] = m.group(0)
    return out


_VAL = r"[-+]?\d\.\d+E[-+]\d+"


def _mm(tar: tarfile.TarFile, member: str):
    from scipy.io import mmread

    f = tar.extractfile(member)
    if f is None:
        raise ValueError(f"{member} missing or not a regular file")
    return mmread(io.BytesIO(f.read()))


def load(name: str) -> dict[str, Any]:
    with tarfile.open(CACHE / f"{name}.tar.gz", "r:gz") as tar:
        A = _mm(tar, f"{name}/{name}.mtx").tocoo()
        vec = {k: np.asarray(_mm(tar, f"{name}/{name}_{k}.mtx"), dtype=float).ravel() for k in ("b", "c", "lo", "hi", "z0")}
    return {"name": name, "A": A, **vec}


def lre(est: float, ref: float, cap: float = CAP) -> float:
    err = abs(est - ref) / abs(ref) if ref != 0 else abs(est)
    return cap if err == 0 else min(cap, -math.log10(err))


def run(registry, name: str, refs: dict[str, str | None]) -> dict[str, Any]:
    """Solve one problem; the objective scored is c'x (the readme's values exclude the constant z0)."""
    from ucip.core.schemas import EngineRequest

    d = load(name)
    A = d["A"]
    bounds = [(None if lo <= -INF else float(lo), None if hi >= INF else float(hi))
              for lo, hi in zip(d["lo"], d["hi"], strict=True)]
    inputs = {"c": d["c"].tolist(), "A_eq_coo": {"row": A.row.tolist(), "col": A.col.tolist(), "data": A.data.tolist(),
                                                 "shape": list(A.shape)},
              "b_eq": d["b"].tolist(), "bounds": bounds}
    t0 = time.perf_counter()
    res = registry.get("optimization").execute(EngineRequest(engine_id="optimization", algorithm_id="linear_program",
                                                             inputs=inputs))
    secs = time.perf_counter() - t0
    row: dict[str, Any] = {"problem": name[3:].upper().replace("_BASE", ".BASE"), "rows": A.shape[0],
                           "cols": A.shape[1], "nnz": int(A.nnz), "z0": float(d["z0"][0]), "seconds": secs, **refs}
    if res.status.value != "succeeded" or res.outputs.get("objective") is None:
        return {**row, "status": "failed", "error": (res.errors or [res.outputs.get("status")])[:1]}
    o = res.outputs
    scores = {f"lre_{k}": lre(o["objective"], float(v)) for k, v in refs.items() if v is not None}
    return {**row, "status": o["status"], "objective": o["objective"], "max_violation": o["max_constraint_violation"],
            **scores}


def ipm_objective(name: str) -> float | None:
    """c'x from HiGHS interior point (scipy directly), as an internal consistency check, not a reference."""
    from scipy import optimize

    d = load(name)
    bounds = [(None if lo <= -INF else lo, None if hi >= INF else hi) for lo, hi in zip(d["lo"], d["hi"], strict=True)]
    r = optimize.linprog(d["c"], A_eq=d["A"].tocsr(), b_eq=d["b"], bounds=bounds, method="highs-ipm")
    return float(r.fun) if r.status == 0 else None
