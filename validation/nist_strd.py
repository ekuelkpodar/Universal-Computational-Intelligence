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


CAP = {"lls": 15.0, "univ": 15.0, "nls": 11.0, "anova": 15.0, "mcmc": 15.0}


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
    elif kind == "anova":
        b = re.search(rf"^Between \w+\s+(\d+)\s+({NUM})\s+({NUM})\s+({NUM})\s*$", text, re.M)
        w = re.search(rf"^Within \w+\s+(\d+)\s+({NUM})\s+({NUM})\s*$", text, re.M)
        out["certified"] = {"df_between": int(b.group(1)), "ss_between": b.group(2), "ms_between": b.group(3),
                            "F": b.group(4), "df_within": int(w.group(1)), "ss_within": w.group(2),
                            "ms_within": w.group(3),
                            "r_squared": re.search(rf"Certified R-Squared\s+({NUM})", text).group(1),
                            "residual_sd": re.search(rf"Standard Deviation\s+({NUM})", text).group(1)}
        out["constant_digits"] = int(m.group(1)) if (m := re.search(r"(\d+) Constant Leading Digits", text)) else 0
    elif kind == "mcmc":
        cert: dict[str, dict[str, str]] = {"mu": {}, "sigma": {}}
        labels = {"Posterior mean": "mean", "Posterior standard deviation": "std", "2.5% posterior quantile": "q025",
                  "50.0% posterior quantile": "q50", "97.5% posterior quantile": "q975"}
        for ln in lines:
            m = re.fullmatch(rf"\s*(.+?) of (mu|sigma)\s+({NUM})\s*", ln)
            if m and m.group(1) in labels:
                cert[m.group(2)][labels[m.group(1)]] = m.group(3)
        if any(len(v) != 5 for v in cert.values()):
            raise ValueError(f"{path.name}: expected 5 certified values for mu and for sigma")
        if "(mu, sigma) ~ 1/sigma" not in text or "epsilon_{i} ~ N(0, sigma^2)" not in text:
            raise ValueError(f"{path.name}: model or prior differs from the one run_mcmc implements")
        out["certified"] = cert
        out["constant_digits"] = int(m.group(1)) if (m := re.search(r"(\d+) Constant Leading Digits", text)) else 0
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


ANOVA_KEYS = {"ss_between": ("between", "sum_sq"), "ms_between": ("between", "mean_sq"), "F": ("between", "F"),
              "ss_within": ("within", "sum_sq"), "ms_within": ("within", "mean_sq")}


def run_anova(registry, ds: dict[str, Any]) -> dict[str, Any]:
    """One-way ANOVA (``statistical.hypothesis_test``, ``anova_oneway``) against the certified ANOVA table.

    The responses go to the engine as the float64 values a client would send; on SmLs07-09 (13 constant leading
    digits) that rounding alone bounds the attainable accuracy.
    """
    labels, y = ds["data"][:, 0], ds["data"][:, 1]
    groups = [y[labels == g].tolist() for g in sorted(set(labels.tolist()))]
    res = _execute(registry, "statistical", "hypothesis_test", {"test": "anova_oneway", "groups": groups})
    if res.status.value != "succeeded":
        return {"name": ds["name"], "status": "failed", "error": res.errors[:1]}
    o, cert = res.outputs, ds["certified"]
    table = o["anova_table"]
    lres = {k: lre(table[row][col], cert[k]) for k, (row, col) in ANOVA_KEYS.items()}
    lres["r_squared"] = lre(o["r_squared"], cert["r_squared"])
    lres["residual_sd"] = lre(o["residual_sd"], cert["residual_sd"])
    df_ok = table["between"]["df"] == cert["df_between"] and table["within"]["df"] == cert["df_within"]
    return {"name": ds["name"], "status": "ok", "difficulty": ds["difficulty"], "constant_digits": ds["constant_digits"],
            "n": int(y.size), "groups": len(groups), "df_match": df_ok, "lre": lres, "lre_min": min(lres.values())}


def anova_float64_bound(ds: dict[str, Any]) -> dict[str, float]:
    """LRE of the exact ANOVA table of the float64-rounded responses, computed in rational arithmetic.

    This is the best any double-precision client can score: the error left is the rounding of the inputs
    themselves, before the engine sees them.
    """
    from fractions import Fraction

    labels, y = ds["data"][:, 0], ds["data"][:, 1]
    groups = [[Fraction(float(v)) for v in y[labels == g]] for g in sorted(set(labels.tolist()))]
    k, n = len(groups), sum(len(g) for g in groups)
    means = [sum(g) / len(g) for g in groups]
    gm = sum(sum(g) for g in groups) / n
    ss_b = sum(len(g) * (m - gm) ** 2 for g, m in zip(groups, means, strict=True))
    ss_w = sum(sum((v - m) ** 2 for v in g) for g, m in zip(groups, means, strict=True))
    ms_b, ms_w = ss_b / (k - 1), ss_w / (n - k)
    exact = {"ss_between": ss_b, "ms_between": ms_b, "F": ms_b / ms_w, "ss_within": ss_w, "ms_within": ms_w,
             "r_squared": ss_b / (ss_b + ss_w)}
    cert = ds["certified"]
    out = {k_: lre(float(v), cert[k_]) for k_, v in exact.items()}
    out["residual_sd"] = lre(math.sqrt(float(ms_w)), cert["residual_sd"])
    out["min"] = min(out.values())
    return out


MCMC_SETTINGS = {"metropolis_hastings": {"n_steps": 20000, "burn_in": 4000, "n_chains": 4},
                 "mcmc_emcee": {"n_steps": 5000, "burn_in": 1000, "n_walkers": 32}}


def run_mcmc(registry, ds: dict[str, Any], algorithm: str, seed: int = 1) -> dict[str, Any]:
    """Sample the NIST model with one of the probability engine's samplers and compare with the certified posterior.

    The model and prior are the ones the file states (``parse`` checks the text): y_i ~ N(mu, sigma^2), prior
    proportional to 1/sigma. The sampler starts at the sample mean and standard deviation, as a user would, with
    the engine's default proposal settings. Errors are given in units of the certified posterior standard
    deviation of the same parameter; ``z_mean`` divides the error of the posterior mean by its Monte Carlo
    standard error (certified SD / sqrt(ESS)), so values within about +-3 are what sampling noise alone gives.
    """
    from ucip.core.schemas import EngineRequest

    y = ds["data"][:, 0]
    inputs = {"parameters": ["mu", "sigma"], "log_likelihood": "-log(sigma) - (y - mu)^2 / (2*sigma^2)",
              "log_prior": "-log(sigma)", "data": {"y": y.tolist()}, "bounds": {"sigma": [0.0, 1e300]},
              "initial": {"mu": float(np.mean(y)), "sigma": float(np.std(y, ddof=1))}, **MCMC_SETTINGS[algorithm]}
    res = registry.get("probability").execute(EngineRequest(engine_id="probability", algorithm_id=algorithm,
                                                            inputs=inputs, seed=seed))
    row: dict[str, Any] = {"name": ds["name"], "algorithm": algorithm, "constant_digits": ds["constant_digits"],
                           "difficulty": ds["difficulty"]}
    if res.status.value != "succeeded":
        return {**row, "status": "failed", "error": res.errors[:1]}
    est_all = res.outputs["parameters"]
    for p in ("mu", "sigma"):
        c = {k: float(v) for k, v in ds["certified"][p].items()}
        e = est_all[p]
        est = {"mean": e["mean"], "std": e["std"], "q025": e["ci"][0], "q50": e["median"], "q975": e["ci"][1]}
        err = {k: (est[k] - c[k]) / c["std"] for k in est}
        row[p] = {"error_sd": err, "max_abs_error_sd": max(abs(v) for v in err.values()), "ess": e["ess"],
                  "split_rhat": e["split_rhat"], "z_mean": err["mean"] * math.sqrt(e["ess"]) if e["ess"] > 0 else None}
    row["status"] = "ok"
    row["max_abs_error_sd"] = max(row["mu"]["max_abs_error_sd"], row["sigma"]["max_abs_error_sd"])
    return row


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
