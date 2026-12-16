"""MIPLIB 2017 external validation: score ``optimization.linear_program`` (MILP) against published optimal values.

Optimal values are the ``=opt=`` entries of ``miplib2017-v38.solu``; instances are the collection's ``.mps.gz`` files.
Neither is committed: ``scripts/fetch_miplib.py`` caches them and this module checks the SHA-256 hashes in
``validation/reference_data/miplib/MANIFEST.json``.

The MPS reader below handles the subset these files use (ROWS N/L/G/E, COLUMNS with INTORG/INTEND markers, RHS,
RANGES, BOUNDS UP/LO/FX/FR/MI/PL/BV/LI/UI) and refuses anything else. It only splits text into tokens and parses
numbers with ``float``; nothing in a file is evaluated. Integer variables without an upper bound get [0, +inf): the
MIPLIB collection table counts such variables as general integers, not binaries, and ``SIZES`` below (copied from
that table) lets the tests check the reader against it.

Accuracy is the log relative error of the objective, capped at 9 digits (the solver stops at a relative MIP gap of
1e-6 by default) or, for a decimal value, at the significant digits the .solu file prints, whichever is fewer.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent / "reference_data" / "miplib"
CACHE = ROOT / "cache"
CAP = 9.0
SOLU = "miplib2017-v38.solu"

# Published sizes from https://miplib.zib.de/tag_collection.html (read 2026-12-16):
# (variables, binaries, integers, continuous, constraints, nonzeros).
SIZES: dict[str, tuple[int, int, int, int, int, int]] = {
    "noswot": (128, 75, 25, 28, 182, 735),
    "gen-ip002": (41, 0, 41, 0, 24, 922),
    "gen-ip021": (35, 0, 35, 0, 28, 945),
    "gen-ip036": (29, 0, 29, 0, 46, 1303),
    "gen-ip054": (30, 0, 30, 0, 27, 532),
    "gen-ip016": (28, 0, 28, 0, 24, 672),
    "pk1": (86, 55, 0, 31, 45, 915),
    "neos-1425699": (105, 5, 80, 20, 89, 430),
    "blend2": (353, 239, 25, 89, 274, 1409),
    "gr4x6": (48, 24, 0, 24, 34, 96),
    "enlight8": (128, 64, 64, 0, 64, 352),
    "p0201": (201, 201, 0, 0, 133, 1923),
    "nsa": (388, 36, 0, 352, 1297, 4204),
    "markshare1": (62, 50, 0, 12, 6, 312),
    "mas74": (151, 150, 0, 1, 13, 1706),
    "markshare_4_0": (34, 30, 0, 4, 4, 123),
    "nexp-50-20-1-1": (490, 245, 0, 245, 540, 1225),
    "k16x240b": (480, 240, 0, 240, 256, 960),
    "22433": (429, 231, 0, 198, 198, 3408),
    "neos-1430701": (312, 156, 0, 156, 668, 2868),
    "mas76": (151, 150, 0, 1, 12, 1640),
    "gt2": (188, 24, 164, 0, 29, 376),
    "23588": (368, 231, 0, 137, 137, 3701),
    "ran13x13": (338, 169, 0, 169, 195, 676),
    "rlp1": (461, 450, 0, 11, 68, 836),
    "neos5": (63, 53, 0, 10, 63, 2016),
    "flugpl": (18, 0, 11, 7, 18, 46),
    "enlight_hard": (200, 100, 100, 0, 100, 560),
    "timtab1CUTS": (397, 77, 94, 226, 371, 1742),
    "beavma": (390, 195, 0, 195, 372, 975),
    "markshare_5_0": (45, 40, 0, 5, 5, 203),
    "neos-3611447-jijia": (472, 85, 0, 387, 377, 1145),
    "neos-3046601-motu": (308, 272, 17, 19, 563, 1430),
    "neos-3611689-kaihu": (421, 88, 0, 333, 323, 1014),
    "neos-3610040-iskar": (430, 85, 0, 345, 335, 1023),
    "neos-5192052-neckar": (180, 24, 0, 156, 57, 545),
    "neos-5140963-mincio": (196, 183, 0, 13, 184, 834),
    "neos-3046615-murg": (274, 240, 16, 18, 498, 1266),
    "neos-3754480-nidda": (253, 50, 0, 203, 402, 1488),
    "neos16": (377, 336, 41, 0, 1018, 2801),
    "b-ball": (100, 88, 0, 12, 30, 209),
    "mad": (220, 200, 0, 20, 51, 2808),
    "bppc8-02": (232, 229, 1, 2, 59, 4387),
    "glass4": (322, 302, 0, 20, 396, 1815),
    "supportcase16": (319, 319, 0, 0, 130, 1076),
    "supportcase14": (304, 304, 0, 0, 234, 1129),
    "supportcase26": (436, 396, 0, 40, 870, 2492),
    "f2gap40400": (400, 400, 0, 0, 40, 800),
    "graphdraw-domain": (254, 180, 20, 54, 865, 2600),
    "graphdraw-gemcutter": (166, 112, 16, 38, 474, 1420),
    "gsvm2rl3": (241, 60, 0, 181, 180, 4020),
    "timtab1": (397, 77, 94, 226, 171, 829),
    "ej": (3, 0, 3, 0, 1, 3),
    "assign1-5-8": (156, 130, 0, 26, 161, 3720),
    "control30-3-2-3": (332, 90, 0, 242, 512, 1472),
}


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


def instances() -> list[str]:
    return [rel[: -len(".mps.gz")] for rel in manifest()["files"] if rel.endswith(".mps.gz")]


def optimal_values() -> dict[str, str]:
    """``=opt=`` lines of the solution file, as printed."""
    out = {}
    for ln in (CACHE / SOLU).read_text().splitlines():
        p = ln.split()
        if len(p) >= 3 and p[0] == "=opt=":
            out[p[1]] = p[2]
    return out


class MPSError(ValueError):
    pass


def read_mps(text: str) -> dict[str, Any]:
    """Parse free-format MPS into ``minimize c'x + c0`` subject to row bounds ``lo <= Ax <= hi`` and column bounds."""
    section = None
    obj_row = None
    row_type: dict[str, str] = {}
    row_index: dict[str, int] = {}
    col_index: dict[str, int] = {}
    integer: list[bool] = []
    entries: list[tuple[int, int, float]] = []
    obj: dict[int, float] = {}
    rhs: dict[int, float] = {}
    rng: dict[int, float] = {}
    obj_const = 0.0
    bounds: dict[int, list[float | None]] = {}
    explicit_ub: set[int] = set()
    in_int = False

    def col(name: str) -> int:
        if name not in col_index:
            col_index[name] = len(col_index)
            integer.append(in_int)
        return col_index[name]

    for lineno, raw in enumerate(text.splitlines(), 1):
        if not raw.strip() or raw.startswith("*"):
            continue
        tok = raw.split()
        if not raw[0].isspace():
            section = tok[0]
            if section not in {"NAME", "ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "ENDATA"}:
                raise MPSError(f"line {lineno}: unsupported section {section}")
            if section == "ENDATA":
                break
            continue
        if section == "ROWS":
            kind, name = tok[0], tok[1]
            if kind not in {"N", "L", "G", "E"}:
                raise MPSError(f"line {lineno}: row type {kind}")
            if kind == "N":
                if obj_row is None:
                    obj_row = name
                row_type[name] = "N"  # further free rows are ignored, as by other readers
                continue
            row_type[name] = kind
            row_index[name] = len(row_index)
        elif section == "COLUMNS":
            if len(tok) >= 3 and tok[1] == "'MARKER'":
                if tok[2] not in {"'INTORG'", "'INTEND'"}:
                    raise MPSError(f"line {lineno}: marker {tok[2]}")
                in_int = tok[2] == "'INTORG'"
                continue
            if len(tok) not in (3, 5):
                raise MPSError(f"line {lineno}: expected 3 or 5 fields in COLUMNS")
            j = col(tok[0])
            for r, v in zip(tok[1::2], tok[2::2], strict=True):
                if r not in row_type:
                    raise MPSError(f"line {lineno}: unknown row {r}")
                if r == obj_row:
                    obj[j] = obj.get(j, 0.0) + float(v)
                elif row_type[r] != "N":
                    entries.append((row_index[r], j, float(v)))
        elif section in {"RHS", "RANGES"}:
            pairs = tok[1:] if len(tok) % 2 == 1 else tok
            for r, v in zip(pairs[0::2], pairs[1::2], strict=True):
                if r not in row_type:
                    raise MPSError(f"line {lineno}: unknown row {r}")
                if r == obj_row:
                    if section == "RHS":
                        obj_const = -float(v)  # MPS convention: RHS on the objective row is minus the constant
                elif row_type[r] != "N":
                    (rhs if section == "RHS" else rng)[row_index[r]] = float(v)
        elif section == "BOUNDS":
            kind = tok[0]
            if kind in {"FR", "MI", "PL", "BV"}:
                name, val = tok[2] if len(tok) >= 3 else tok[1], None
            else:
                if len(tok) < 4:
                    raise MPSError(f"line {lineno}: bound {kind} needs a value")
                name, val = tok[2], float(tok[3])
            if name not in col_index:
                raise MPSError(f"line {lineno}: unknown column {name}")
            j = col_index[name]
            b = bounds.setdefault(j, [0.0, None])
            if kind in {"UP", "UI"}:
                if val is not None and val < 0 and b[0] == 0.0:
                    raise MPSError(f"line {lineno}: negative upper bound with default lower bound is ambiguous")
                b[1] = val
                explicit_ub.add(j)
            elif kind in {"LO", "LI"}:
                b[0] = val
            elif kind == "FX":
                b[0] = b[1] = val
                explicit_ub.add(j)
            elif kind == "FR":
                b[0], b[1] = None, None
            elif kind == "MI":
                b[0] = None
            elif kind == "PL":
                b[1] = None
            elif kind == "BV":
                b[0], b[1] = 0.0, 1.0
                explicit_ub.add(j)
            else:
                raise MPSError(f"line {lineno}: unsupported bound type {kind}")
            if kind in {"UI", "LI", "BV"}:
                integer[j] = True
        elif section == "NAME" or section is None:
            raise MPSError(f"line {lineno}: data outside a section")
    if obj_row is None:
        raise MPSError("no objective row")
    m, n = len(row_index), len(col_index)
    lo = np.full(m, -np.inf)
    hi = np.full(m, np.inf)
    for name, i in row_index.items():
        b = rhs.get(i, 0.0)
        r = rng.get(i)
        kind = row_type[name]
        if kind == "E":
            lo[i] = hi[i] = b
            if r is not None and r > 0:
                hi[i] = b + r
            elif r is not None:
                lo[i] = b + r
        elif kind == "L":
            hi[i] = b
            if r is not None:
                lo[i] = b - abs(r)
        else:
            lo[i] = b
            if r is not None:
                hi[i] = b + abs(r)
    col_bounds = [tuple(bounds.get(j, [0.0, None])) for j in range(n)]
    c = np.zeros(n)
    for j, v in obj.items():
        c[j] = v
    rows, cols, vals = (np.array(x) for x in zip(*entries, strict=True)) if entries else (np.zeros(0),) * 3
    return {"c": c, "c0": obj_const, "rows": rows.astype(int), "cols": cols.astype(int), "vals": vals.astype(float),
            "shape": (m, n), "row_lo": lo, "row_hi": hi, "bounds": col_bounds, "integer": np.array(integer, bool)}


def load(name: str) -> dict[str, Any]:
    with gzip.open(CACHE / f"{name}.mps.gz", "rt") as f:
        return read_mps(f.read())


def counts(d: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
    """(variables, binaries, integers, continuous, constraints, nonzeros), as the collection table counts them."""
    integ = d["integer"]
    binary = np.array([bool(i) and b[0] is not None and b[1] is not None and b[0] >= 0 and b[1] <= 1
                       for i, b in zip(integ, d["bounds"], strict=True)])
    nnz = int(np.count_nonzero(d["vals"]))
    return (len(integ), int(binary.sum()), int(integ.sum() - binary.sum()), int((~integ).sum()), d["shape"][0], nnz)


def engine_inputs(d: dict[str, Any], time_limit_s: float) -> dict[str, Any]:
    """Row bounds ``lo <= Ax <= hi`` as the engine's ``A_ub x <= b_ub`` and ``A_eq x = b_eq`` in COO form."""
    rows, cols, vals = d["rows"], d["cols"], d["vals"]
    lo, hi = d["row_lo"], d["row_hi"]
    m, n = d["shape"]
    eq = np.isfinite(lo) & np.isfinite(hi) & (lo == hi)
    ub_rows = [i for i in range(m) if not eq[i] and np.isfinite(hi[i])]
    lb_rows = [i for i in range(m) if not eq[i] and np.isfinite(lo[i])]
    eq_rows = [i for i in range(m) if eq[i]]
    by_row: dict[int, list[int]] = {}
    for k, i in enumerate(rows.tolist()):
        by_row.setdefault(i, []).append(k)

    def stack(selected: list[int], sign: float) -> tuple[list[int], list[int], list[float]]:
        r, cc, v = [], [], []
        for new, i in enumerate(selected):
            for k in by_row.get(i, []):
                r.append(new)
                cc.append(int(cols[k]))
                v.append(sign * float(vals[k]))
        return r, cc, v

    up_r, up_c, up_v = stack(ub_rows, 1.0)
    dn_r, dn_c, dn_v = stack(lb_rows, -1.0)
    ub_r, ub_c, ub_v = up_r + [r + len(ub_rows) for r in dn_r], up_c + dn_c, up_v + dn_v
    b_ub = [float(hi[i]) for i in ub_rows] + [-float(lo[i]) for i in lb_rows]
    eq_r, eq_c, eq_v = stack(eq_rows, 1.0)
    b_eq = [float(lo[i]) for i in eq_rows]
    inputs: dict[str, Any] = {"c": d["c"].tolist(), "objective_constant": float(d["c0"]),
                              "bounds": [list(b) for b in d["bounds"]], "integrality": d["integer"].astype(int).tolist(),
                              "time_limit_s": time_limit_s}
    if b_ub:
        inputs.update(A_ub_coo={"row": ub_r, "col": ub_c, "data": ub_v, "shape": [len(b_ub), n]}, b_ub=b_ub)
    if b_eq:
        inputs.update(A_eq_coo={"row": eq_r, "col": eq_c, "data": eq_v, "shape": [len(b_eq), n]}, b_eq=b_eq)
    return inputs


def significant_digits(printed: str) -> int:
    """Significant digits in a printed reference value, e.g. "0.33652753" -> 8, "-1.50000000000001" -> 15."""
    mant = printed.lstrip("+-").lower().split("e")[0].replace(".", "").lstrip("0")
    return max(1, len(mant))


def score_cap(printed: str) -> float:
    """LRE cap for a printed optimum: 9, or fewer if a decimal value is printed to fewer digits.

    A value printed as a plain integer ("288") is taken as exact.
    """
    if "." not in printed and "e" not in printed.lower():
        return CAP
    return min(CAP, significant_digits(printed))


def bracket_ok(row: dict[str, Any]) -> bool | None:
    """Whether the incumbent and the proven bound bracket the published optimum (all these instances minimize).

    A feasible point cannot beat the optimum and a valid lower bound cannot exceed it; the tolerance is the solver's
    default relative feasibility/gap scale, 1e-6.
    """
    ref = float(row["reference"])
    tol = 1e-6 * max(1.0, abs(ref))
    obj, bound = row.get("objective"), row.get("dual_bound")
    if obj is None and bound is None:
        return None
    return (obj is None or obj >= ref - tol) and (bound is None or bound <= ref + tol)


def lre(est: float, ref: float, cap: float = CAP) -> float:
    err = abs(est - ref) / abs(ref) if ref != 0 else abs(est)
    return cap if err == 0 else max(0.0, min(cap, -math.log10(err)))


def run(registry, name: str, ref: str, time_limit_s: float = 60.0) -> dict[str, Any]:
    from ucip.core.schemas import EngineRequest

    d = load(name)
    inputs = engine_inputs(d, time_limit_s)
    t0 = time.perf_counter()
    res = registry.get("optimization").execute(EngineRequest(engine_id="optimization", algorithm_id="linear_program",
                                                             inputs=inputs))
    secs = time.perf_counter() - t0
    v, b, i, c, m, nz = counts(d)
    row: dict[str, Any] = {"instance": name, "variables": v, "binaries": b, "integers": i, "continuous": c,
                           "constraints": m, "nonzeros": nz, "reference": ref, "seconds": secs}
    if res.status.value != "succeeded":
        return {**row, "status": "failed", "error": (res.errors or ["?"])[:1]}
    o = res.outputs
    out = {**row, "status": o["status"], "objective": o.get("objective"), "gap": o.get("optimality_gap"),
           "dual_bound": o.get("mip_dual_bound"), "max_violation": o.get("max_constraint_violation"),
           "max_integrality_violation": o.get("max_integrality_violation")}
    if o.get("objective") is not None:
        out["lre"] = lre(o["objective"], float(ref), score_cap(ref))
    out["bracket_ok"] = bracket_ok(out)
    return out
