"""NIST StRD external validation: parse the vendored reference files and score UCIP engines against them.

Certified values, data and model text are all read from the unmodified NIST files in
``validation/reference_data/nist_strd`` (verified against MANIFEST.json); nothing is typed in by hand except the
linear models' design (which predictor powers form the regression), which the files state in prose.

Accuracy is reported as the log relative error (LRE) of McCullough (1998, The American Statistician 52:358):
``LRE = -log10(|estimate - certified| / |certified|)`` (absolute error when the certified value is 0), i.e. the
number of correct significant digits, capped at the precision NIST certifies: 15 significant digits for the linear and
univariate suites, 11 for the nonlinear suite (short values such as ``1`` in the files are exact).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent / "reference_data" / "nist_strd"
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"

# Linear models: the design each file describes in its "Model:" section.
LLS_DESIGN: dict[str, dict[str, Any]] = {
    "Norris": {"powers": 1, "intercept": True},
    "Pontius": {"powers": 2, "intercept": True},
    "NoInt1": {"powers": 1, "intercept": False},
    "NoInt2": {"powers": 1, "intercept": False},
    "Filip": {"powers": 10, "intercept": True},
    "Longley": {"columns": ["x1", "x2", "x3", "x4", "x5", "x6"], "intercept": True},
    **{f"Wampler{i}": {"powers": 5, "intercept": True} for i in range(1, 6)},
}


def verify_manifest() -> dict[str, str]:
    """Return {relative path: problem} for files whose SHA-256 differs from the manifest (empty when all match)."""
    man = json.loads((ROOT / "MANIFEST.json").read_text())
    bad = {}
    for rel, meta in man["files"].items():
        data = (ROOT / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            bad[rel] = "sha256 mismatch"
    return bad


def _data_block(lines: list[str]) -> tuple[list[str], np.ndarray]:
    idx = max(i for i, ln in enumerate(lines) if ln.lstrip().startswith("Data:"))
    header = lines[idx].split(":", 1)[1].split()
    rows = [[float(v) for v in ln.split()] for ln in lines[idx + 1:] if re.fullmatch(rf"\s*{NUM}(\s+{NUM})*\s*", ln)]
    return header, np.array(rows)


def _difficulty(text: str) -> str:
    m = re.search(r"(Lower|Average|Higher) Level of Difficulty", text)
    return m.group(1).lower() if m else "unknown"


CAP = {"lls": 15.0, "univ": 15.0, "nls": 11.0}


def parse(path: Path) -> dict[str, Any]:
    text = path.read_text()
    lines = text.splitlines()
    kind = path.parent.name
    out: dict[str, Any] = {"name": path.stem, "kind": kind, "difficulty": _difficulty(text)}
    header, data = _data_block(lines)
    out["columns"], out["data"] = header, data
    if kind == "lls":
        params = {}
        for ln in lines:
            m = re.fullmatch(rf"\s*B(\d+)\s+({NUM})\s+({NUM})\s*", ln)
            if m:
                params[int(m.group(1))] = (m.group(2), m.group(3))
        out["certified"] = {"estimates": [params[k][0] for k in sorted(params)],
                            "std_errors": [params[k][1] for k in sorted(params)]}
        m = re.search(rf"Residual\s+Standard Deviation\s+({NUM})", text)
        out["certified"]["residual_std"] = m.group(1)
        out["certified"]["r_squared"] = re.search(rf"R-Squared\s+({NUM})", text).group(1)
    elif kind == "nls":
        starts1, starts2, est, se = [], [], [], []
        for ln in lines:
            m = re.fullmatch(rf"\s*b\d+\s*=\s*({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s*", ln)
            if m:
                starts1.append(float(m.group(1)))
                starts2.append(float(m.group(2)))
                est.append(m.group(3))
                se.append(m.group(4))
        out["start"] = [starts1, starts2]
        out["certified"] = {"estimates": est, "std_errors": se,
                            "residual_sum_of_squares": re.search(rf"Residual Sum of Squares:\s+({NUM})", text).group(1),
                            "residual_std": re.search(rf"Residual Standard Deviation:\s+({NUM})", text).group(1)}
        mi = next(i for i, ln in enumerate(lines) if ln.startswith("Model:"))
        first = next(i for i in range(mi, len(lines)) if re.search(r"\by\]?\s*=", lines[i]))
        model = []
        for ln in lines[first:]:
            model.append(ln.strip())
            if re.search(r"\+\s*e\s*$", ln):
                break
        out["model_text"] = " ".join(model)
    else:  # univariate
        out["certified"] = {"mean": re.search(rf"ybar:\s+({NUM})", text).group(1),
                            "std": re.search(rf"\bs:\s+({NUM})", text).group(1),
                            "lag1_autocorrelation": re.search(rf"r\(1\):\s+({NUM})", text).group(1)}
    return out


def translate_model(model_text: str) -> tuple[str, str]:
    """NIST model text -> (response transform, expression for the safe parser)."""
    lhs, rhs = model_text.split("=", 1)
    rhs = re.sub(r"\+\s*e\s*$", "", rhs.strip()).strip()
    rhs = rhs.replace("[", "(").replace("]", ")").replace("arctan", "atan")
    response = "log" if lhs.strip().startswith("log") else "identity"
    return response, rhs


def lre(estimate: float, certified: str, cap: float = 15.0) -> float:
    c = float(certified)
    if not math.isfinite(estimate):
        return 0.0
    err = abs(estimate - c) if c == 0 else abs(estimate - c) / abs(c)
    if err == 0:
        return cap
    return float(max(0.0, min(cap, -math.log10(err))))


def datasets(kind: str) -> list[Path]:
    return sorted((ROOT / kind).glob("*.dat"))


# --------------------------------------------------------------------------- runners
def _execute(registry, engine: str, algorithm: str, inputs: dict[str, Any]):
    from ucip.core.schemas import EngineRequest

    return registry.get(engine).execute(EngineRequest(engine_id=engine, algorithm_id=algorithm, inputs=inputs))


def run_lls(registry, ds: dict[str, Any]) -> dict[str, Any]:
    design = LLS_DESIGN[ds["name"]]
    y = ds["data"][:, ds["columns"].index("y")]
    if "powers" in design:
        x = ds["data"][:, ds["columns"].index("x")]
        X = {("x" if k == 1 else f"x{k}"): (x ** k).tolist() for k in range(1, design["powers"] + 1)}
    else:
        X = {c: ds["data"][:, ds["columns"].index(c)].tolist() for c in design["columns"]}
    res = _execute(registry, "statistical", "regression", {"X": X, "y": y.tolist(), "add_intercept": design["intercept"]})
    if res.status.value != "succeeded":
        return {"name": ds["name"], "status": "failed", "error": res.errors[:1]}
    o = res.outputs
    est = [c["estimate"] for c in o["coefficients"].values()]
    se = [c["std_error"] for c in o["coefficients"].values()]
    cert = ds["certified"]
    return {"name": ds["name"], "status": "ok", "difficulty": ds["difficulty"],
            "lre_estimates": min(lre(e, c) for e, c in zip(est, cert["estimates"], strict=True)),
            "lre_std_errors": min(lre(e, c) for e, c in zip(se, cert["std_errors"], strict=True)),
            "lre_residual_std": lre(o["residual_std"], cert["residual_std"]),
            "lre_r_squared": lre(o["r_squared"], cert["r_squared"])}


def run_nls(registry, ds: dict[str, Any], start: int) -> dict[str, Any]:
    response, expr = translate_model(ds["model_text"])
    cols = ds["columns"]
    y = ds["data"][:, cols.index("y")]
    if response == "log":
        y = np.log(y)
    X = {c: ds["data"][:, i].tolist() for i, c in enumerate(cols) if c != "y"}
    names = [f"b{i + 1}" for i in range(len(ds["certified"]["estimates"]))]
    inputs = {"model": expr, "X": X, "y": y.tolist(), "start": dict(zip(names, ds["start"][start], strict=True))}
    res = _execute(registry, "statistical", "nonlinear_regression", inputs)
    base = {"name": ds["name"], "start": start + 1, "difficulty": ds["difficulty"], "model": expr}
    if res.status.value != "succeeded":
        return {**base, "status": "failed", "error": res.errors[:1], "lre_estimates": 0.0, "lre_std_errors": 0.0,
                "lre_rss": 0.0}
    o = res.outputs
    cert = ds["certified"]
    est = [o["coefficients"][b]["estimate"] for b in names]
    se = [o["coefficients"][b]["std_error"] for b in names]
    return {**base, "status": "ok", "converged": o["converged"],
            "lre_estimates": min(lre(e, c, 11) for e, c in zip(est, cert["estimates"], strict=True)),
            "lre_std_errors": min(lre(e, c, 11) for e, c in zip(se, cert["std_errors"], strict=True)),
            "lre_rss": lre(o["residual_sum_of_squares"], cert["residual_sum_of_squares"], 11),
            "lre_residual_std": lre(o["residual_std"], cert["residual_std"], 11)}


def run_univ(registry, ds: dict[str, Any]) -> dict[str, Any]:
    y = ds["data"][:, 0]
    res = _execute(registry, "statistical", "descriptive", {"data": {"y": y.tolist()}})
    if res.status.value != "succeeded":
        return {"name": ds["name"], "status": "failed", "error": res.errors[:1]}
    o = res.outputs
    col = o["columns"]["y"] if "columns" in o else o["y"]
    cert = ds["certified"]
    return {"name": ds["name"], "status": "ok", "difficulty": ds["difficulty"],
            "lre_mean": lre(col["mean"], cert["mean"]), "lre_std": lre(col["std"], cert["std"])}
