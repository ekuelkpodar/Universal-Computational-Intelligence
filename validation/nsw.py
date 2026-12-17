"""LaLonde / Dehejia-Wahba NSW: score ``causal.estimate_ate`` against the experimental benchmark.

The National Supported Work demonstration randomised job-training assignment, so the difference in mean 1978
earnings between its treated and control men is an unbiased estimate of the effect of training on the treated.
LaLonde (1986) replaced the experimental controls with survey samples (CPS-1, PSID-1) to see whether
non-experimental estimators recover it; Dehejia & Wahba (1999) used the subsample with 1974 earnings (LDW).
Published benchmarks, restated by Imbens & Xu (2025, *Journal of Economic Perspectives* 39(4):173; arXiv
2406.00827): $1,794 for the LDW experimental sample (185 treated, 260 controls) and $886 for LaLonde's male sample
(297, 425). Imbens & Xu take the ATT as the estimand and adjust for age, education, black, hispanic, married,
nodegree, re74, u74, re75 and u75 (u = zero earnings that year); the same covariates are used here.

The experimental benchmark is the target for every sample, as in that literature. Matching it is evidence about
the estimator only under unconfoundedness given these covariates, which is untestable (Imbens & Xu's point); a
miss on CPS or PSID can be a failure of that assumption, not of the code. The files are fetched by
``scripts/fetch_nsw.py`` (CC BY-NC, not committed) and checked against ``reference_data/nsw/MANIFEST.json``.
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent / "reference_data" / "nsw"
CACHE = ROOT / "cache"
COLS = ["treat", "age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75", "re78"]
COVARIATES = ["age", "educ", "black", "hisp", "married", "nodegree", "re74", "u74", "re75", "u75"]
PUBLISHED = {"ldw_experimental": 1794.0, "lalonde_experimental": 886.0}  # dollars, rounded as published
SIZES = {"nswre74_treated.txt": 185, "nswre74_control.txt": 260, "nsw_treated.txt": 297, "nsw_control.txt": 425,
         "cps_controls.txt": 15992, "psid_controls.txt": 2490}
SAMPLES = ("ldw_experimental", "ldw_cps1", "ldw_psid1")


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


def _read(rel: str, ncol: int) -> np.ndarray:
    a = np.loadtxt(CACHE / rel, dtype=float, ndmin=2)
    if a.shape != (SIZES[rel], ncol):
        raise ValueError(f"{rel}: expected {SIZES[rel]} rows of {ncol} columns, got {a.shape}")
    return a


def lalonde_experimental() -> tuple[np.ndarray, np.ndarray]:
    """LaLonde's male NSW sample, re78 of treated and controls (no re74 in these files)."""
    return _read("nsw_treated.txt", 9)[:, -1], _read("nsw_control.txt", 9)[:, -1]


def frame(sample: str) -> dict[str, list[float]]:
    treated = _read("nswre74_treated.txt", 10)
    controls = {"ldw_experimental": "nswre74_control.txt", "ldw_cps1": "cps_controls.txt",
                "ldw_psid1": "psid_controls.txt"}[sample]
    X = np.vstack([treated, _read(controls, 10)])
    if not (np.all(X[: len(treated), 0] == 1) and np.all(X[len(treated):, 0] == 0)):
        raise ValueError(f"{sample}: treatment indicators do not match the file roles")
    d = {c: X[:, i].tolist() for i, c in enumerate(COLS)}
    d["u74"] = (X[:, 7] == 0).astype(float).tolist()
    d["u75"] = (X[:, 8] == 0).astype(float).tolist()
    return d


def experimental_benchmarks() -> dict[str, float]:
    t, c = lalonde_experimental()
    d = frame("ldw_experimental")
    y, w = np.array(d["re78"]), np.array(d["treat"]) == 1
    return {"ldw_experimental": float(y[w].mean() - y[~w].mean()), "lalonde_experimental": float(t.mean() - c.mean())}


def run(registry, sample: str, estimand: str = "att", n_bootstrap: int = 200, seed: int = 1) -> dict[str, Any]:
    from ucip.core.schemas import EngineRequest

    t0 = time.perf_counter()
    res = registry.get("causal").execute(EngineRequest(
        engine_id="causal", algorithm_id="estimate_ate", seed=seed,
        inputs={"data": frame(sample), "treatment": "treat", "outcome": "re78", "covariates": COVARIATES,
                "estimand": estimand, "n_bootstrap": n_bootstrap}))
    row: dict[str, Any] = {"sample": sample, "estimand": estimand, "status": res.status.value,
                           "seconds": time.perf_counter() - t0}
    if res.status.value != "succeeded":
        row["errors"] = res.errors
        return row
    o = res.outputs
    row.update({"estimates": o["estimates"], "ci": o["bootstrap_ci"], "naive": o["naive_difference_in_means"],
                "aipw_se": o.get("aipw_influence_function_se"), "n": o["n"], "n_treated": o["n_treated"],
                "propensity_model": o.get("propensity_model"), "overlap": o.get("overlap"),
                "checks": {c["name"]: c["passed"] for c in res.validation.checks}})
    return row


def independent_att(sample: str) -> dict[str, float]:
    """The three ATT estimators computed directly with statsmodels (Logit MLE, OLS on the controls)."""
    import statsmodels.api as sm

    d = frame(sample)
    X = sm.add_constant(np.column_stack([d[c] for c in COVARIATES]))
    t, y = np.array(d["treat"]) == 1, np.array(d["re78"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = sm.Logit(t.astype(float), X).fit(disp=0, maxiter=200).predict()
    mu0 = sm.OLS(y[~t], X[~t]).fit().predict(X)
    w = np.where(t, 0.0, e / (1 - e))
    w *= t.sum() / w.sum()
    r = y - mu0
    return {"regression_adjustment": float(r[t].mean()), "ipw": float(y[t].mean() - w @ y / t.sum()),
            "aipw": float((r[t].sum() - w @ r) / t.sum())}


def unscaled_propensity_probe(sample: str = "ldw_cps1") -> dict[str, float]:
    """The propensity fit the engine used before: sklearn lbfgs, C = 1e6, max_iter = 2000, raw covariates.
    Compared with the Logit maximum-likelihood fit, to show why the engine now standardises and uses Newton."""
    import statsmodels.api as sm
    from sklearn.linear_model import LogisticRegression

    d = frame(sample)
    X = np.column_stack([d[c] for c in COVARIATES])
    t = np.array(d["treat"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e_ml = sm.Logit(t, sm.add_constant(X)).fit(disp=0, maxiter=200).predict()
        t0 = time.perf_counter()
        m = LogisticRegression(C=1e6, max_iter=2000).fit(X, t)
        secs = time.perf_counter() - t0
    return {"seconds": secs, "iterations": int(np.max(m.n_iter_)), "max_abs_diff": float(np.abs(m.predict_proba(X)[:, 1] - e_ml).max())}
