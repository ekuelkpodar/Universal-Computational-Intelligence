"""Variance-based sensitivity indices with exact published values: score ``sensitivity_analysis``.

Two standard test functions whose Sobol' indices have closed forms, with the parameter values listed by the
Virtual Library of Simulation Experiments (Surjanovic & Bingham, https://www.sfu.ca/~ssurjano/):

- Ishigami function (Ishigami & Homma 1990), y = sin x1 + a sin^2 x2 + b x3^4 sin x1, x_i ~ U[-pi, pi],
  a = 7, b = 0.1 (the values of Crestaux et al. 2007 and Marrel et al. 2009). Partial variances
  V1 = (1 + b pi^4 / 5)^2 / 2, V2 = a^2 / 8, V3 = 0, V13 = 8 b^2 pi^8 / 225, and no other terms.
- Sobol' G-function (Saltelli & Sobol' 1995), y = prod_i (|4 x_i - 2| + a_i) / (1 + a_i), x_i ~ U[0, 1].
  Partial variance of each factor V_i = 1 / (3 (1 + a_i)^2); V = prod (1 + V_i) - 1;
  S_i = V_i / V and S_Ti = V_i prod_{j != i} (1 + V_j) / V. Two parameter sets: a_i = (i - 1) / 2 for
  d = 8 (Crestaux et al. 2007), and a_i = 6.52 for d = 10 (Kucherenko et al. 2011, "type B").

The closed forms are not taken on trust: ``quadrature_check`` recomputes the partial variances by numerical
integration with SciPy and the tests require agreement to 1e-9.

Nothing is downloaded. The engine runs each function as a safe expression, with several seeds because the
estimators are random; the scores are the absolute errors of the indices.
"""

from __future__ import annotations

from typing import Any

import numpy as np

PI = float(np.pi)
SEEDS = tuple(range(1, 21))

ISHIGAMI_A, ISHIGAMI_B = 7.0, 0.1
G_CRESTAUX = tuple(i / 2 for i in range(8))
G_TYPE_B = (6.52,) * 10


def ishigami_exact(a: float = ISHIGAMI_A, b: float = ISHIGAMI_B) -> dict[str, Any]:
    v1 = 0.5 * (1 + b * PI**4 / 5) ** 2
    v2 = a**2 / 8
    v13 = 8 * b**2 * PI**8 / 225
    v = v1 + v2 + v13
    return {"V": v, "S1": np.array([v1, v2, 0.0]) / v, "ST": np.array([v1 + v13, v2, v13]) / v,
            "S2": {"x1,x3": v13 / v, "x1,x2": 0.0, "x2,x3": 0.0}}


def g_exact(a) -> dict[str, Any]:
    a = np.asarray(a, dtype=float)
    vi = 1 / (3 * (1 + a) ** 2)
    v = float(np.prod(1 + vi) - 1)
    st = np.array([vi[i] * np.prod(np.delete(1 + vi, i)) for i in range(a.size)]) / v
    s2 = {f"x{i + 1},x{j + 1}": float(vi[i] * vi[j] / v) for i in range(a.size) for j in range(i + 1, a.size)}
    return {"V": v, "S1": vi / v, "ST": st, "S2": s2}


def quadrature_check() -> dict[str, float]:
    """Largest absolute difference between the closed forms and SciPy quadrature of the same partial variances."""
    from scipy import integrate

    a, b, p = ISHIGAMI_A, ISHIGAMI_B, 1 / (2 * PI)

    def f(x1, x2, x3):
        return np.sin(x1) + a * np.sin(x2) ** 2 + b * x3**4 * np.sin(x1)

    mean = integrate.tplquad(lambda z, y, x: f(x, y, z) * p**3, -PI, PI, -PI, PI, -PI, PI, epsabs=1e-12)[0]
    m2 = integrate.tplquad(lambda z, y, x: f(x, y, z) ** 2 * p**3, -PI, PI, -PI, PI, -PI, PI, epsabs=1e-12)[0]
    ex34 = integrate.quad(lambda t: t**4 * p, -PI, PI)[0]
    es2 = integrate.quad(lambda t: np.sin(t) ** 2 * p, -PI, PI)[0]
    v1 = integrate.quad(lambda t: (np.sin(t) * (1 + b * ex34) + a * es2 - mean) ** 2 * p, -PI, PI)[0]
    v2 = integrate.quad(lambda t: (a * np.sin(t) ** 2 - a * es2) ** 2 * p, -PI, PI)[0]
    # E[Y | x1, x3] - E[Y | x1] - E[Y | x3] + E[Y]: the x1-x3 interaction, integrated over both
    v13 = integrate.dblquad(lambda z, x: (b * (z**4 - ex34) * np.sin(x)) ** 2 * p**2, -PI, PI, -PI, PI, epsabs=1e-12)[0]
    ref = ishigami_exact()
    out = {"ishigami_V": abs(m2 - mean**2 - ref["V"]), "ishigami_V1": abs(v1 - ref["S1"][0] * ref["V"]),
           "ishigami_V2": abs(v2 - ref["S1"][1] * ref["V"]), "ishigami_V13": abs(v13 - ref["S2"]["x1,x3"] * ref["V"])}
    g_err = 0.0
    for ai in sorted(set(G_CRESTAUX + G_TYPE_B)):
        q = integrate.quad(lambda x, ai=ai: ((abs(4 * x - 2) + ai) / (1 + ai)) ** 2, 0, 1, points=[0.5], epsabs=1e-14)[0] - 1
        g_err = max(g_err, abs(q - 1 / (3 * (1 + ai) ** 2)))
    out["g_Vi"] = g_err
    return out


def _g_expression(a) -> str:
    return " * ".join(f"((abs(4*x{i + 1} - 2) + {ai!r}) / {1 + ai!r})" for i, ai in enumerate(a))


# Sample sizes chosen to fit the engine's 20,000-evaluation cap for expressions.
CASES: dict[str, dict[str, Any]] = {
    "ishigami": {"label": "Ishigami (a = 7, b = 0.1), d = 3",
                 "inputs": {"expression": "sin(x1) + 7*sin(x2)^2 + 0.1*x3^4*sin(x1)",
                            "parameters": {f"x{i}": [-PI, PI] for i in (1, 2, 3)}},
                 "exact": ishigami_exact, "sobol": {"n_base": 1024, "second_order": True}, "fast": {"n_samples": 3000}},
    "g_crestaux": {"label": "G-function, a_i = (i - 1)/2, d = 8",
                   "inputs": {"expression": _g_expression(G_CRESTAUX), "parameters": {f"x{i + 1}": [0, 1] for i in range(8)}},
                   "exact": lambda: g_exact(G_CRESTAUX), "sobol": {"n_base": 1024, "second_order": True},
                   "fast": {"n_samples": 1000}},
    "g_type_b": {"label": "G-function, a_i = 6.52, d = 10",
                 "inputs": {"expression": _g_expression(G_TYPE_B), "parameters": {f"x{i + 1}": [0, 1] for i in range(10)}},
                 "exact": lambda: g_exact(G_TYPE_B), "sobol": {"n_base": 1024, "second_order": False},
                 "fast": {"n_samples": 1000}},
}


def _execute(registry, algorithm: str, inputs: dict, seed: int):
    from ucip.core.schemas import EngineRequest

    return registry.get("sensitivity_analysis").execute(
        EngineRequest(engine_id="sensitivity_analysis", algorithm_id=algorithm, inputs=inputs, seed=seed))


def run(registry, case: str, algorithm: str, seeds=SEEDS) -> dict[str, Any]:
    """Run ``algorithm`` (sobol or fast) on ``case`` once per seed and score S1, ST (and S2) against the exact values."""
    c = CASES[case]
    ref = c["exact"]()
    names = list(c["inputs"]["parameters"])
    rows = []
    for seed in seeds:
        res = _execute(registry, algorithm, {**c["inputs"], **c[algorithm]}, seed)
        if res.status.value != "succeeded":
            rows.append({"seed": seed, "status": res.status.value, "errors": res.errors})
            continue
        o = res.outputs
        s1 = np.array([o["S1"][k] for k in names])
        st = np.array([o["ST"][k] for k in names])
        row = {"seed": seed, "status": "ok", "n_evaluations": o["n_evaluations"],
               "err_S1": float(np.abs(s1 - ref["S1"]).max()), "err_ST": float(np.abs(st - ref["ST"]).max()),
               "checks": {ch["name"]: ch["passed"] for ch in res.validation.checks}}
        if algorithm == "sobol":
            c1 = np.array([o["S1_conf"][k] for k in names])
            ct = np.array([o["ST_conf"][k] for k in names])
            row["covered_S1"] = int((np.abs(s1 - ref["S1"]) <= c1).sum())
            row["covered_ST"] = int((np.abs(st - ref["ST"]) <= ct).sum())
            row["max_conf"] = float(max(c1.max(), ct.max()))
            if "S2" in o:
                row["err_S2"] = max(abs(o["S2"][k] - ref["S2"][k]) for k in o["S2"])
        else:
            row["spread"] = float(max(o["replicate_spread"].values()))
            row["flagged"] = not row["checks"]["fast_phase_replicates_agree"]
        rows.append(row)
    ok = [r for r in rows if r["status"] == "ok"]
    summary = {"case": case, "label": c["label"], "algorithm": algorithm, "d": len(names), "runs": len(rows),
               "succeeded": len(ok), "settings": c[algorithm], "rows": rows}
    if ok:
        summary["n_evaluations"] = ok[0]["n_evaluations"]
        summary["max_err_S1"] = max(r["err_S1"] for r in ok)
        summary["max_err_ST"] = max(r["err_ST"] for r in ok)
        if algorithm == "sobol":
            summary["coverage"] = sum(r["covered_S1"] + r["covered_ST"] for r in ok) / (2 * len(names) * len(ok))
            summary["max_conf"] = max(r["max_conf"] for r in ok)
            if "err_S2" in ok[0]:
                summary["max_err_S2"] = max(r["err_S2"] for r in ok)
        else:
            summary["flagged"] = sum(r["flagged"] for r in ok)
            unflagged = [r for r in ok if not r["flagged"]]
            summary["max_err_unflagged"] = max((max(r["err_S1"], r["err_ST"]) for r in unflagged), default=None)
            summary["max_spread"] = max(r["spread"] for r in ok)
            summary["min_spread"] = min(r["spread"] for r in ok)
    return summary


def morris_ranking(registry, seeds=SEEDS, n_trajectories: int = 200) -> dict[str, Any]:
    """Morris mu* on the d = 8 G-function: rank correlation with the exact total indices (which fall as a_i grows)."""
    from scipy.stats import spearmanr

    c = CASES["g_crestaux"]
    names = list(c["inputs"]["parameters"])
    exact_st = c["exact"]()["ST"]
    rhos, top3 = [], 0
    for seed in seeds:
        o = _execute(registry, "morris", {**c["inputs"], "n_trajectories": n_trajectories}, seed).outputs
        mu = np.array([o["mu_star"][k] for k in names])
        rhos.append(float(spearmanr(mu, exact_st).statistic))
        top3 += o["ranking_by_mu_star"][:3] == names[:3]
    return {"n_trajectories": n_trajectories, "runs": len(rhos), "min_spearman": min(rhos),
            "mean_spearman": float(np.mean(rhos)), "top3_exact": top3}


def local_gradient(registry, point=(1.0, -0.5, 2.0)) -> dict[str, Any]:
    """Central-difference gradient of the Ishigami function against its analytic gradient."""
    a, b = ISHIGAMI_A, ISHIGAMI_B
    x1, x2, x3 = point
    exact = np.array([np.cos(x1) * (1 + b * x3**4), 2 * a * np.sin(x2) * np.cos(x2), 4 * b * x3**3 * np.sin(x1)])
    c = CASES["ishigami"]
    o = _execute(registry, "local_derivative", {**c["inputs"], "nominal": dict(zip(["x1", "x2", "x3"], point, strict=True))},
                 1).outputs
    got = np.array([o["gradient"][k] for k in ("x1", "x2", "x3")])
    return {"point": point, "max_rel_err": float(np.max(np.abs(got - exact) / np.abs(exact)))}


def fast_convergence(sizes=(1001, 4001, 20001, 50001), seed: int = 3) -> list[dict[str, Any]]:
    """SALib eFAST called directly (no evaluation cap) on the d = 8 G-function: does the S1 error shrink with N?"""
    import warnings

    from SALib.analyze import fast
    from SALib.sample import fast_sampler

    a = np.asarray(G_CRESTAUX)
    exact = g_exact(a)["S1"]
    prob = {"num_vars": a.size, "names": [f"x{i + 1}" for i in range(a.size)], "bounds": [[0.0, 1.0]] * a.size}
    out = []
    for n in sizes:
        X = fast_sampler.sample(prob, n, M=4, seed=seed)
        Y = np.prod((np.abs(4 * X - 2) + a) / (1 + a), axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            s1 = np.asarray(fast.analyze(prob, Y, M=4, num_resamples=10, seed=seed)["S1"])
        out.append({"n_per_curve": n, "max_err_S1": float(np.abs(s1 - exact).max())})
    return out
