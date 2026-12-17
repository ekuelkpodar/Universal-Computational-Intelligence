"""SATLIB benchmark instances: score ``formal_verification.sat_solve`` against published satisfiability labels.

Labels come from the publisher, never from a solver run here:

- uniform random 3-SAT at the phase transition: SATLIB's benchmark page lists every instance of the uf* sets as
  satisfiable and every instance of the uuf* sets as unsatisfiable;
- DIMACS challenge sets: each AIM, DUBOIS and PHOLE file states "NOTE: Satisfiable" or "NOTE: Not satisfiable" in
  its header, and each PRET file describes itself as "Unsatisfiable instances"; AIM file names carry the same label
  ("yes"/"no"), and the two must agree.

A SAT answer is checked here, independently of the engine, by evaluating every clause under the returned model. An
UNSAT answer carries no certificate, so it is compared with the label and with a second solver.

The archives are not committed (``scripts/fetch_satlib.py``); they are read in memory with ``tarfile`` and never
extracted to disk. The DIMACS reader accepts only comments, one ``p cnf`` header, integer literals and SATLIB's
``%`` end marker, and checks the declared variable and clause counts.
"""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent / "reference_data" / "satlib"
CACHE = ROOT / "cache"
RANDOM_SETS = ("uf50-218", "uuf50-218", "uf100-430", "uuf100-430", "uf250-1065", "uuf250-1065")
DIMACS_SETS = ("aim", "dubois", "pigeon-hole", "pret")
# Instance counts and labels as listed on https://www.cs.ubc.ca/~hoos/SATLIB/benchm.html
LISTED = {"uf50-218": (1000, 0), "uuf50-218": (0, 1000), "uf100-430": (1000, 0), "uuf100-430": (0, 1000),
          "uf250-1065": (100, 0), "uuf250-1065": (0, 100), "aim": (48, 24), "dubois": (0, 13),
          "pigeon-hole": (0, 5), "pret": (0, 8)}  # (satisfiable, unsatisfiable)


class CNFError(ValueError):
    pass


def manifest() -> dict[str, Any]:
    return json.loads((ROOT / "MANIFEST.json").read_text())


def missing_or_changed() -> dict[str, str]:
    bad = {}
    for rel, meta in manifest()["files"].items():
        path = CACHE / rel
        if not path.exists():
            bad[rel] = "not fetched"
        elif hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            bad[rel] = "hash differs"
    return bad


def _strict_clauses(lines: list[str]) -> list[list[int]]:
    """DIMACS proper: literals separated by whitespace, each clause ended by 0, line breaks irrelevant."""
    clauses, cur = [], []
    for s in lines:
        for tok in s.split():
            if not re.fullmatch(r"-?\d+", tok):
                raise CNFError(f"bad token {tok!r}")
            lit = int(tok)
            if lit == 0:
                clauses.append(cur)
                cur = []
            else:
                cur.append(lit)
    if cur:
        clauses.append(cur)  # a last clause without its terminating 0
    return clauses


def read_cnf(text: str) -> dict[str, Any]:
    """Read a DIMACS CNF file strictly; two repairs are allowed, each only when the header's clause count confirms
    it, and both are recorded in ``repairs``:

    - a lone trailing ``0`` (an empty last clause, which would make any formula unsatisfiable) is dropped;
    - if the strict reading gives the wrong clause count because some lines lack their terminating 0, each line is
      read as one clause.
    """
    comments, header, body = [], None, []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("c"):
            comments.append(s[1:].strip())
        elif s.startswith("%"):  # SATLIB end marker; anything after it is ignored
            break
        elif s.startswith("p"):
            parts = s.split()
            if header is not None or len(parts) != 4 or parts[1] != "cnf":
                raise CNFError(f"bad header: {s!r}")
            header = (int(parts[2]), int(parts[3]))
        elif header is None:
            raise CNFError("clause before header")
        else:
            body.append(s)
    if header is None:
        raise CNFError("no header")
    n_vars, n_clauses = header
    repairs = []
    clauses = _strict_clauses(body)
    if len(clauses) == n_clauses + 1 and clauses[-1] == [] and all(clauses[:-1]):
        clauses = clauses[:-1]
        repairs.append("dropped a lone trailing 0 (empty last clause)")
    if len(clauses) != n_clauses:
        by_line = [c for line in body for c in _strict_clauses([line])]
        if len(body) == n_clauses and len(by_line) == n_clauses and all(by_line):
            missing = sum(1 for line in body if line.split()[-1] != "0")
            clauses = by_line
            repairs.append(f"{missing} lines lack their terminating 0; read one clause per line, as the header count implies "
                           f"(the strict reading gives {len(_strict_clauses(body))} clauses)")
        else:
            raise CNFError(f"header declares {n_clauses} clauses, found {len(clauses)}")
    if any(not c for c in clauses):
        raise CNFError("empty clause")
    if max(abs(x) for c in clauses for x in c) > n_vars:
        raise CNFError("literal exceeds the declared number of variables")
    return {"n_vars": n_vars, "n_clauses": n_clauses, "clauses": clauses, "comments": comments, "repairs": repairs}


def _label(set_name: str, file_name: str, comments: list[str]) -> tuple[str, str]:
    if set_name in RANDOM_SETS:
        return ("UNSAT" if set_name.startswith("uuf") else "SAT"), "SATLIB listing"
    text = " ".join(comments).lower()
    notes = re.findall(r"note:\s*(not satisfiable|satisfiable)", text)
    if notes:
        lab = "UNSAT" if notes[0] == "not satisfiable" else "SAT"
        src = "file header NOTE"
    elif "unsatisfiable instances" in text:
        lab, src = "UNSAT", "file header DESCRIPTION"
    else:
        raise CNFError(f"{file_name}: no satisfiability statement in the header")
    if set_name == "aim":
        by_name = "SAT" if "-yes" in file_name else "UNSAT" if "-no-" in file_name else None
        if by_name != lab:
            raise CNFError(f"{file_name}: file name and header disagree")
    return lab, src


def instances(sets=RANDOM_SETS + DIMACS_SETS):
    for set_name in sets:
        with tarfile.open(CACHE / f"{set_name}.tar.gz", mode="r:gz") as tf:
            for m in sorted((m for m in tf.getmembers() if m.isreg() and m.name.endswith(".cnf")), key=lambda m: m.name):
                f = tf.extractfile(m)
                cnf = read_cnf(f.read().decode("ascii"))
                name = m.name.rsplit("/", 1)[-1][:-4]
                label, source = _label(set_name, name, cnf["comments"])
                yield {"set": set_name, "name": name, "label": label, "label_source": source, **cnf}


def satisfies(clauses: list[list[int]], model: list[int]) -> bool:
    true = set(model)
    return all(any(lit in true for lit in c) for c in clauses)


def run(registry, inst: dict[str, Any], solver: str = "cadical153") -> dict[str, Any]:
    from ucip.core.schemas import EngineRequest

    t = time.perf_counter()
    res = registry.get("formal_verification").execute(EngineRequest(
        engine_id="formal_verification", algorithm_id="sat_solve", inputs={"clauses": inst["clauses"], "solver": solver}))
    row = {"set": inst["set"], "name": inst["name"], "label": inst["label"], "solver": solver, "repairs": inst["repairs"],
           "seconds": time.perf_counter() - t, "status": res.status.value}
    if res.status.value != "succeeded":
        row["errors"] = res.errors
        return row
    o = res.outputs
    row["result"] = o["result"]
    row["agrees"] = o["result"] == inst["label"]
    if o["result"] == "SAT":
        row["model_checked"] = satisfies(inst["clauses"], o["model"])
    return row


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for key in dict.fromkeys((r["set"], r["solver"]) for r in rows):
        rs = [r for r in rows if (r["set"], r["solver"]) == key]
        ok = [r for r in rs if r["status"] == "succeeded"]
        sat = [r for r in ok if r["result"] == "SAT"]
        out.append({"set": key[0], "solver": key[1], "instances": len(rs), "label": "/".join(sorted({r["label"] for r in rs})),
                    "succeeded": len(ok), "agree": sum(r["agrees"] for r in ok),
                    "sat_models_checked": sum(r["model_checked"] for r in sat), "sat_answers": len(sat),
                    "max_seconds": max(r["seconds"] for r in rs), "total_seconds": sum(r["seconds"] for r in rs),
                    "disagreements": [r["name"] for r in ok if not r["agrees"]],
                    "failures": [r["name"] for r in rs if r["status"] != "succeeded"]})
    return out
