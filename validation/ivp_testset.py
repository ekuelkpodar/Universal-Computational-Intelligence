"""IVP test set external validation: score ``numerical.ode_solve`` against published reference solutions.

Source: the Test Set for IVP Solvers (F. Mazzia, C. Magherini et al., University of Bari / CWI),
https://archimede.uniba.it/~testset/. Each problem is a Fortran file whose ``prob``, ``init``, ``feval`` and ``solut``
subroutines give the time interval, initial values, right-hand side and a high-accuracy reference solution at the end
point. Those files are copyrighted and licensed for research use only, with no redistribution grant, so they are NOT
stored in this repository: ``scripts/fetch_ivp_testset.py`` downloads them into a git-ignored cache and checks each
against the SHA-256 hash in ``validation/reference_data/ivp_testset/MANIFEST.json``.

Nothing about a problem is typed in by hand. ``translate`` turns the straight-line Fortran of ``feval`` (``parameter``
statements, scalar and array-element assignments, continuation lines) into expressions for the engine's safe
expression parser, and refuses anything else (loops, conditionals, calls), so a problem it cannot translate exactly is
rejected rather than approximated.

Accuracy is reported as the number of significant correct digits, as in the test set's own reports:
``scd = -log10(max_i |y_i - ref_i| / |ref_i|)`` over components whose reference exceeds the absolute tolerance
(relative), and separately ``-log10(max_i |y_i - ref_i|)`` (absolute), because some components (E5, ROBER) are tiny and
the solver controls only their absolute error. The error in units of the requested tolerance,
``max_i |y_i - ref_i| / (atol + rtol |ref_i|)``, is reported too.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent / "reference_data" / "ivp_testset"
CACHE = ROOT / "cache"
PROBLEMS = ["hires", "rober", "orego", "vdpol", "e5", "pollu"]
# Run matrix: atol = rtol everywhere, plus E5 with an absolute tolerance below the 1e-22 scale of its small components
# (with atol = rtol those components are pure noise and the stiff solvers mostly stop early).
RTOLS = [1e-6, 1e-8, 1e-10]
METHODS = ["Radau", "BDF", "LSODA"]
EXTRA_ATOL = {"e5": 1e-24}
INTRINSICS = {"exp", "sqrt", "log", "sin", "cos", "tan", "atan", "tanh", "abs"}


class UnsupportedFortran(ValueError):
    """The file uses a construct the translator does not handle exactly."""


@dataclass
class Problem:
    name: str
    neqn: int
    t0: float
    tend: float
    y0: list[float]
    rhs: list[str]
    reference: list[float]
    reference_note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def manifest() -> dict[str, Any]:
    return json.loads((ROOT / "MANIFEST.json").read_text())


def missing_or_changed() -> dict[str, str]:
    """{file: problem} for cached files that are absent or differ from the manifest hash (empty when all match)."""
    bad = {}
    for rel, meta in manifest()["files"].items():
        path = CACHE / rel
        if not path.exists():
            bad[rel] = "not fetched"
        elif hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            bad[rel] = "sha256 mismatch"
    return bad


# --- fixed-form Fortran reading -------------------------------------------------------------------------------------

def _statements(text: str) -> list[str]:
    """Fixed-form source -> lower-case logical statements (comments dropped, continuation lines joined)."""
    out: list[str] = []
    for raw in text.splitlines():
        if not raw.strip() or raw[0] in "cC*!":
            continue
        line = raw.split("!", 1)[0].rstrip()
        if len(line) > 5 and line[:5].strip() == "" and line[5] not in " 0":
            if not out:
                raise UnsupportedFortran("continuation line with nothing to continue")
            out[-1] += " " + line[6:].strip()
        else:
            out.append(line.strip())
    return [s.lower() for s in out if s]


def _units(stmts: list[str]) -> dict[str, list[str]]:
    """Program units by name: the statements between the header and its ``end``."""
    units: dict[str, list[str]] = {}
    name: str | None = None
    for s in stmts:
        m = re.match(r"(?:(?:integer|double precision|real|logical)\s+function|subroutine)\s+(\w+)", s)
        if m:
            name = m.group(1)
            units[name] = []
        elif s == "end":
            name = None
        elif name is not None:
            units[name].append(s)
    return units


_LIT = r"(?:\d+\.?\d*|\.\d+)(?:[de][-+]?\d+)?"
_TOKEN = re.compile(rf"(?P<num>{_LIT})|(?P<ref>[a-z]\w*)(?:\s*\(\s*(?P<idx>\d+)\s*\))?|(?P<op>\*\*|[-+*/(),])|(?P<ws>\s+)")
_DECL = re.compile(r"(integer|double precision|real|logical|character)\b")


def _literal(s: str) -> float:
    return float(s.replace("d", "e"))


def translate(expr: str, scalars: dict[str, str], arrays: dict[tuple[str, int], str]) -> str:
    """One Fortran expression -> a Python-syntax expression over t, y1..yn, with earlier assignments substituted."""
    parts: list[str] = []
    pos = 0
    toks = list(_TOKEN.finditer(expr))
    for k, m in enumerate(toks):
        if m.start() != pos:
            raise UnsupportedFortran(f"cannot read {expr[pos:m.start()]!r} in {expr!r}")
        pos = m.end()
        if m.group("ws"):
            continue
        if m.group("num"):
            lit = m.group("num")
            is_int = re.fullmatch(r"\d+", lit) is not None
            after_pow = bool(parts) and parts[-1] == "**"
            nxt = next((t for t in toks[k + 1:] if not t.group("ws")), None)
            if is_int and not after_pow and nxt is not None and nxt.group("op") == "/":
                raise UnsupportedFortran(f"integer division in {expr!r}")
            parts.append(lit if is_int and after_pow else repr(_literal(lit)))
        elif m.group("ref"):
            name, idx = m.group("ref"), m.group("idx")
            if idx is not None:
                if name == "y":
                    parts.append(f"y{int(idx)}")
                elif (name, int(idx)) in arrays:
                    parts.append(f"({arrays[(name, int(idx))]})")
                else:
                    raise UnsupportedFortran(f"{name}({idx}) used before it is assigned")
            elif name == "t":
                parts.append("t")
            elif name in scalars:
                parts.append(f"({scalars[name]})")
            elif name in INTRINSICS:
                parts.append(name)
            else:
                raise UnsupportedFortran(f"unknown name {name!r} in {expr!r}")
        else:
            op = m.group("op")
            if op == ",":
                raise UnsupportedFortran(f"unexpected ',' in {expr!r}")
            parts.append(op)
    if pos != len(expr):
        raise UnsupportedFortran(f"cannot read {expr[pos:]!r}")
    return "".join(parts)


def _split_top(s: str) -> list[str]:
    depth, cur, out = 0, "", []
    for ch in s:
        depth += ch == "("
        depth -= ch == ")"
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return [*out, cur]


_ASSIGN = re.compile(r"([a-z]\w*)\s*(?:\(\s*(\d+)\s*\))?\s*=\s*(.+)")


def _feval(stmts: list[str], neqn: int) -> list[str]:
    scalars: dict[str, str] = {}
    arrays: dict[tuple[str, int], str] = {}
    for s in stmts:
        if _DECL.match(s) or s == "return":
            continue
        m = re.fullmatch(r"parameter\s*\((.*)\)", s)
        if m:
            for item in _split_top(m.group(1)):
                name, _, value = item.partition("=")
                scalars[name.strip()] = translate(value.strip(), scalars, arrays)
            continue
        m = _ASSIGN.fullmatch(s)
        if not m or m.group(1) in {"if", "do", "call", "goto"}:
            raise UnsupportedFortran(f"feval statement not supported: {s!r}")
        name, idx, rhs = m.groups()
        value = translate(rhs, scalars, arrays)
        if idx is None:
            scalars[name] = value
        else:
            arrays[(name, int(idx))] = value
    missing = [i for i in range(1, neqn + 1) if ("f", i) not in arrays]
    if missing:
        raise UnsupportedFortran(f"feval does not assign f{missing}")
    return [arrays[("f", i)] for i in range(1, neqn + 1)]


def _vector(stmts: list[str], neqn: int, unit: str, zero_fill_ok: bool) -> list[float]:
    """y(i) = literal assignments (``init``, ``solut``); a ``do`` loop setting every y(i) to 0 is allowed in init."""
    vals: dict[int, float] = {}
    filled = False
    i = 0
    while i < len(stmts):
        s = stmts[i]
        if _DECL.match(s) or s == "return":
            i += 1
            continue
        loop = re.fullmatch(r"do\s+(\d+)\s+(\w+)\s*=\s*1\s*,\s*neqn", s)
        if loop and zero_fill_ok and i + 2 < len(stmts):
            label, var = loop.groups()
            body = re.fullmatch(rf"y\(\s*{var}\s*\)\s*=\s*({_LIT})", stmts[i + 1])
            if body and _literal(body.group(1)) == 0.0 and stmts[i + 2] == f"{label} continue":
                filled = True
                i += 3
                continue
        m = re.fullmatch(rf"y\(\s*(\d+)\s*\)\s*=\s*([-+]?{_LIT})", s)
        if not m:
            raise UnsupportedFortran(f"{unit} statement not supported: {s!r}")
        vals[int(m.group(1))] = _literal(m.group(2))
        i += 1
    if not filled and len(vals) != neqn:
        raise UnsupportedFortran(f"{unit} assigns {len(vals)} of {neqn} components")
    return [vals.get(k, 0.0) for k in range(1, neqn + 1)]


def parse(path: Path) -> Problem:
    text = path.read_text()
    units = _units(_statements(text))
    prob = " ; ".join(units["prob"])
    neqn = int(re.search(r"neqn\s*=\s*(\d+)", prob).group(1))
    if re.search(r"ndisc\s*=\s*([1-9])", prob):
        raise UnsupportedFortran("problems with discontinuities are not supported")
    t0 = _literal(re.search(rf"t\(0\)\s*=\s*({_LIT})", prob).group(1))
    tend = _literal(re.search(rf"t\(1\)\s*=\s*({_LIT})", prob).group(1))
    note = re.search(r"subroutine solut[^\n]*\n(?:[^\n]*\n){0,3}?((?:[cC][^\n]*\n)+)", text)
    return Problem(name=path.stem, neqn=neqn, t0=t0, tend=tend,
                   y0=_vector(units["init"], neqn, "init", zero_fill_ok=True),
                   rhs=_feval(units["feval"], neqn),
                   reference=_vector(units["solut"], neqn, "solut", zero_fill_ok=False),
                   reference_note=" ".join(ln[1:].strip() for ln in note.group(1).splitlines() if ln[1:].strip())
                   if note else "")


def scd(est: list[float], ref: list[float], rtol: float, atol: float) -> dict[str, Any]:
    """Accuracy of an end-point solution against the reference.

    ``scd_rel``: significant correct digits over components with ``|ref| > atol`` (below that the solver controls
    absolute, not relative, error); ``scd_abs``: ``-log10`` of the largest absolute error; ``tolerance_ratio``: the
    largest ``|err| / (atol + rtol |ref|)``, the error in units of what was asked for (<= 1 means within tolerance).
    """
    pairs = list(enumerate(zip(est, ref, strict=True), start=1))
    rel = [(abs(e - r) / abs(r), i) for i, (e, r) in pairs if abs(r) > atol]
    ab = [(abs(e - r), i) for i, (e, r) in pairs]
    ratio = max(abs(e - r) / (atol + rtol * abs(r)) for _, (e, r) in pairs)

    def digits(err: float) -> float:
        return math.inf if err == 0 else -math.log10(err)

    worst_rel = max(rel) if rel else (math.nan, None)
    worst_abs = max(ab)
    return {"scd_rel": digits(worst_rel[0]) if rel else None, "worst_rel_component": worst_rel[1],
            "rel_components_excluded": [i for i, (_, r) in pairs if abs(r) <= atol],
            "scd_abs": digits(worst_abs[0]), "worst_abs_component": worst_abs[1], "tolerance_ratio": ratio}


def run(registry, p: Problem, method: str, rtol: float, atol: float) -> dict[str, Any]:
    from ucip.core.schemas import EngineRequest

    names = [f"y{i}" for i in range(1, p.neqn + 1)]
    inputs = {"equations": dict(zip(names, p.rhs, strict=True)), "initial_conditions": dict(zip(names, p.y0, strict=True)),
              "t_span": [p.t0, p.tend], "method": method, "rtol": rtol, "atol": atol, "n_points": 2}
    res = registry.get("numerical").execute(EngineRequest(engine_id="numerical", algorithm_id="ode_solve", inputs=inputs))
    row: dict[str, Any] = {"problem": p.name, "method": method, "rtol": rtol, "atol": atol}
    if res.status.value != "succeeded" or not res.outputs.get("success"):
        return {**row, "status": "failed", "error": (res.errors or [res.outputs.get("message")])[:1]}
    est = [float(res.outputs["y"][v][-1]) for v in names]
    return {**row, "status": "ok", "nfev": res.outputs["nfev"], **scd(est, p.reference, rtol, atol)}
