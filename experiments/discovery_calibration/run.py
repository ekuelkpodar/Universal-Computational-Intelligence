"""Calibration study for the discovery promotion policies (roadmap M2).

Runs the full discovery pipeline on synthetic datasets whose ground truth is known and measures how
often a candidate is promoted to ``provisionally_supported``:

* ``null``       - no law to find (random walks, independent noise): any promotion is a false discovery;
* ``planted``    - a law inside the candidate library: promotion of the exact true support is a true
                   discovery, promotion of a different support is a false structure;
* ``out_of_family`` - a law outside the library (pendulum sin term, exponential relationship):
                   promotion says the model predicts well, but its structure cannot be the true one.

Rates are reported with Wilson and Clopper-Pearson 95% intervals. Every run is listed, failures included.

    python experiments/discovery_calibration/run.py --seeds 8 --out docs/validation/discovery_calibration

Writes ``results.json`` (every run) and ``REPORT.md`` (generated; do not edit by hand).
"""

from __future__ import annotations

import argparse
import json
import platform as pyplatform
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import integrate, stats

Z = 1.959963984540054  # 97.5% normal quantile


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + Z ** 2 / n
    c = (p + Z ** 2 / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return (lo, hi)


# ------------------------------------------------------------------ datasets
def _ode(f, x0, t):
    s = integrate.solve_ivp(lambda _t, z: f(z), (t[0], t[-1]), x0, t_eval=t, rtol=1e-10, atol=1e-10)
    return s.y.T


def _noisy(X, rng, level):
    return X + level * X.std(axis=0) * rng.standard_normal(X.shape) if level else X


def lv(seed, noise):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 20, 401)
    x0 = [rng.uniform(3, 6), rng.uniform(1.5, 3)]
    X = _noisy(_ode(lambda z: [z[0] - 0.5 * z[0] * z[1], -z[1] + 0.2 * z[0] * z[1]], x0, t), rng, noise)
    return pd.DataFrame({"t": t, "x": X[:, 0], "y": X[:, 1]}), {"x": {"x", "x*y"}, "y": {"y", "x*y"}}


def oscillator(seed, noise):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 20, 401)
    x0 = [rng.uniform(1, 2), rng.uniform(-1, 1)]
    X = _noisy(_ode(lambda z: [z[1], -z[0] - 0.1 * z[1]], x0, t), rng, noise)
    return pd.DataFrame({"t": t, "x": X[:, 0], "y": X[:, 1]}), {"x": {"y"}, "y": {"x", "y"}}


def pendulum(seed, noise):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 20, 401)
    x0 = [rng.uniform(1.8, 2.4), 0.0]
    X = _noisy(_ode(lambda z: [z[1], -np.sin(z[0])], x0, t), rng, noise)
    return pd.DataFrame({"t": t, "x": X[:, 0], "y": X[:, 1]}), None


def random_walk(seed, _noise):
    rng = np.random.default_rng(seed)
    t = np.arange(400) * 0.05
    return pd.DataFrame({"t": t, "a": rng.normal(0, 0.1, 400).cumsum(), "b": rng.normal(0, 0.1, 400).cumsum()}), None


def rel_noise(seed, _noise):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x1": rng.normal(size=200), "x2": rng.normal(size=200), "y": rng.normal(size=200)}), None


def rel_linear(seed, _noise):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(0, 5, 200), rng.uniform(0, 5, 200)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": 3 * x1 - 2 * x2 + 0.5 + rng.normal(0, 0.1, 200)}), {"x1", "x2"}


def rel_quadratic(seed, _noise):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(0, 3, 200), rng.uniform(0, 3, 200)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": x1 ** 2 + 0.5 * x2 + rng.normal(0, 0.1, 200)}), {"x1**2", "x2"}


def rel_exp(seed, _noise):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(0, 3, 200), rng.uniform(0, 3, 200)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": np.exp(x1) + rng.normal(0, 0.1, 200)}), None


FAMILIES: list[dict[str, Any]] = [
    {"id": "dyn_null_random_walk", "kind": "null", "objective": "dynamics", "gen": random_walk, "noise": 0},
    {"id": "dyn_lv_clean", "kind": "planted", "objective": "dynamics", "gen": lv, "noise": 0.0},
    {"id": "dyn_lv_noise1pct", "kind": "planted", "objective": "dynamics", "gen": lv, "noise": 0.01},
    {"id": "dyn_lv_noise3pct", "kind": "planted", "objective": "dynamics", "gen": lv, "noise": 0.03},
    {"id": "dyn_damped_oscillator_1pct", "kind": "planted", "objective": "dynamics", "gen": oscillator, "noise": 0.01},
    {"id": "dyn_pendulum_out_of_library", "kind": "out_of_family", "objective": "dynamics", "gen": pendulum, "noise": 0.01},
    {"id": "rel_null_noise", "kind": "null", "objective": "relationship", "gen": rel_noise, "noise": 0},
    {"id": "rel_linear", "kind": "planted", "objective": "relationship", "gen": rel_linear, "noise": 0},
    {"id": "rel_quadratic", "kind": "planted", "objective": "relationship", "gen": rel_quadratic, "noise": 0},
    {"id": "rel_exp_out_of_library", "kind": "out_of_family", "objective": "relationship", "gen": rel_exp, "noise": 0},
]


# ------------------------------------------------------------------ support comparison
def _dyn_support(eqs: dict[str, str]) -> dict[str, set[str]]:
    from ucip.discovery.pipeline import _terms

    return {s: set(_terms(e)) for s, e in eqs.items()}


def _rel_support(expr: str) -> set[str]:
    import sympy as sp
    from ucip.core.expressions import parse_expression

    e = sp.expand(parse_expression(expr))
    return {str(t.as_coeff_Mul()[1]) for t in sp.Add.make_args(e) if t != 0}



def run_one(plat, fam: dict[str, Any], seed: int) -> dict[str, Any]:
    from ucip.discovery.pipeline import InvestigationRequest

    df, truth = fam["gen"](seed, fam["noise"])
    ds = plat.datasets.register_dataframe(df, name=f"{fam['id']}-{seed}")
    kw: dict[str, Any] = {"question": f"calibration {fam['id']} seed {seed}", "dataset_id": ds["id"], "seed": seed,
                          "objective": fam["objective"]}
    if fam["objective"] == "relationship":
        kw.update(target_columns=["y"], iid_justification="independent synthetic draws from one distribution")
    t0 = time.time()
    res = plat.discovery.run(plat.discovery.create(InvestigationRequest(**kw))["id"])
    row: dict[str, Any] = {"family": fam["id"], "kind": fam["kind"], "seed": seed, "status": res["status"],
                           "error": res.get("error"), "wall_s": round(time.time() - t0, 2), "jobs": len(res["jobs"]),
                           "investigation_id": res["id"]}
    if res["status"] != "succeeded":
        return row
    sup = [c for c in res["candidates"] if c.get("status") == "provisionally_supported"]
    row["n_supported"] = len(sup)
    row["supported"] = [c["name"] for c in sup]
    row["decisions"] = {c["name"]: c.get("status") for c in res["candidates"] if c["family"] != "baseline"}
    row["blocking"] = {c["name"]: [b["name"] for b in (c.get("promotion") or {}).get("blocking", [])]
                       for c in res["candidates"] if c["family"] != "baseline"}
    exact, wrong = 0, 0
    for c in sup:
        if truth is None:
            wrong += 1
            continue
        got = _dyn_support(c["equations"]) if fam["objective"] == "dynamics" and c.get("equations") else (
            _rel_support(c["expression"]) if c.get("expression") else None)
        if fam["objective"] == "relationship" and got is not None:
            got = got - {"1"}  # symbolic regression always fits an intercept; structure = non-constant monomials
        if got == truth:
            exact += 1
        else:
            wrong += 1
    row.update(n_supported_true_support=exact, n_supported_wrong_support=wrong)
    return row


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for fam in FAMILIES:
        rs = [r for r in rows if r["family"] == fam["id"]]
        ok = [r for r in rs if r["status"] == "succeeded"]
        n = len(ok)
        any_sup = sum(1 for r in ok if r["n_supported"] > 0)
        true_sup = sum(1 for r in ok if r.get("n_supported_true_support", 0) > 0)
        wrong_sup = sum(1 for r in ok if r.get("n_supported_wrong_support", 0) > 0)
        s = {"family": fam["id"], "kind": fam["kind"], "runs": len(rs), "failed_runs": len(rs) - n,
             "any_promotion": any_sup, "true_support_promoted": true_sup, "wrong_support_promoted": wrong_sup,
             "mean_wall_s": float(np.mean([r["wall_s"] for r in rs])) if rs else None,
             "mean_jobs": float(np.mean([r["jobs"] for r in rs])) if rs else None}
        metric = {"null": ("false_discovery_rate", any_sup), "planted": ("true_support_recovery", true_sup),
                  "out_of_family": ("out_of_library_promotion", any_sup)}[fam["kind"]]
        s["metric"], s["k"] = metric
        s["rate"] = metric[1] / n if n else None
        s["wilson95"], s["clopper_pearson95"] = wilson(metric[1], n), clopper_pearson(metric[1], n)
        if fam["kind"] == "planted":
            s["wrong_support_rate"] = wrong_sup / n if n else None
            s["wrong_support_wilson95"] = wilson(wrong_sup, n)
        out.append(s)
    return out


def _f(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def report(summary, rows, meta) -> str:
    L = ["# Discovery promotion-policy calibration study", "",
         "_Generated by `experiments/discovery_calibration/run.py`; do not edit by hand._", "",
         "- Policies: `ucip.promotion.dynamics/1`, `ucip.promotion.relationship/1`; scoring `ucip.scoring/2`; "
         "selection `ucip.nested-selection/1`",
         f"- Seeds per family: {meta['seeds']}; total runs: {len(rows)}; wall time {meta['wall_s']:.0f} s; "
         f"Python {meta['python']}; numpy {meta['numpy']}",
         f"- Command: `{meta['command']}`", "",
         "Interpretation: rates are measured on small synthetic families and carry wide intervals. They describe this "
         "pipeline on these generators only; they are not error-rate guarantees for other data.", "",
         "## Rates by family", "",
         "| family | kind | metric | k / n | rate | Wilson 95% | Clopper-Pearson 95% | wrong-support promoted | failed runs | mean s / run | mean jobs |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        n = s["runs"] - s["failed_runs"]
        L.append(f"| {s['family']} | {s['kind']} | {s['metric']} | {s['k']} / {n} | {_f(s['rate'])} | "
                 f"[{_f(s['wilson95'][0])}, {_f(s['wilson95'][1])}] | "
                 f"[{_f(s['clopper_pearson95'][0])}, {_f(s['clopper_pearson95'][1])}] | "
                 f"{s['wrong_support_promoted'] if s['kind'] == 'planted' else '–'} | {s['failed_runs']} | "
                 f"{_f(s['mean_wall_s'])} | {_f(s['mean_jobs'])} |")
    L += ["", "Metrics: `false_discovery_rate` = runs promoting any candidate when no law exists; "
          "`true_support_recovery` = runs promoting a candidate with exactly the planted support (dynamics: every term "
          "including constants; relationships: non-constant monomials, since an intercept is always fitted); "
          "`out_of_library_promotion` = runs promoting a candidate although the true law is outside the library "
          "(predictively adequate at best, structurally wrong by construction).", "",
          "## Failures and wrong-structure promotions", ""]
    bad = [r for r in rows if r["status"] != "succeeded" or r.get("n_supported_wrong_support")
           or (r["kind"] == "null" and r.get("n_supported"))]
    if not bad:
        L.append("_none_")
    for r in bad:
        L.append(f"- `{r['family']}` seed {r['seed']}: status {r['status']}"
                 + (f", error: {str(r.get('error'))[:200]}" if r.get("error") else "")
                 + (f", promoted {r.get('supported')}" if r.get("supported") else "")
                 + f" (investigation `{r['investigation_id']}`)")
    L += ["", "## Most frequent blocking checks (non-baseline candidates)", ""]
    for s in summary:
        cnt: dict[str, int] = {}
        for r in rows:
            if r["family"] == s["family"]:
                for bl in (r.get("blocking") or {}).values():
                    for b in bl:
                        cnt[b] = cnt.get(b, 0) + 1
        top = ", ".join(f"{k} ({v})" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])[:5]) or "none"
        L.append(f"- {s['family']}: {top}")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--out", default="docs/validation/discovery_calibration")
    a = ap.parse_args(argv)
    from ucip.runtime.platform import Platform
    from ucip.runtime.store import Store

    fams = [f for f in FAMILIES if a.families is None or f["id"] in a.families]
    plat = Platform(store=Store(tempfile.mkdtemp(prefix="ucip-calib-")), isolation="thread", max_workers=2)
    rows, t0 = [], time.time()
    for fam in fams:
        for seed in range(a.seeds):
            try:
                r = run_one(plat, fam, 1000 + seed)
            except Exception as exc:  # recorded, never hidden
                r = {"family": fam["id"], "kind": fam["kind"], "seed": 1000 + seed, "status": "harness_error",
                     "error": f"{type(exc).__name__}: {exc}", "wall_s": 0.0, "jobs": 0, "investigation_id": None}
            rows.append(r)
            print(f"{fam['id']:32s} seed {r['seed']}: {r['status']:10s} supported={r.get('supported')} "
                  f"({r['wall_s']}s)", flush=True)
    summary = summarize(rows)
    meta = {"seeds": a.seeds, "wall_s": time.time() - t0, "python": pyplatform.python_version(), "numpy": np.__version__,
            "command": "python " + " ".join([Path(sys.argv[0]).as_posix(), *(argv or sys.argv[1:])])}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"meta": meta, "summary": summary, "runs": rows}, indent=1, default=str))
    (out / "REPORT.md").write_text(report(summary, rows, meta))
    print(re.sub(r"\n{3,}", "\n\n", report(summary, rows, meta)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
