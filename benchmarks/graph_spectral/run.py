"""Repeatable benchmark for graph spectra (roadmap M4).

Every case runs in its own subprocess, so its peak resident memory (``ru_maxrss``) is measured cleanly. The
phases are timed separately:

* ``construct_s``: graph generation and edge list (not attributed to the engine)
* ``to_csr_s``: networkx -> CSR adjacency (the conversion the engine performs for ``graph`` inputs)
* ``solve_s``: ``spectra`` (operators, solvers, verification)
* ``serialize_s``: ``to_jsonable`` + ``json.dumps`` of the outputs

Accuracy: where n <= 3000, eigenvalues of the partial solve are compared with a dense ``eigh`` reference on the
same matrix. Path and star graphs are also compared with their closed forms. Residuals are reported per case.

Usage::

    python benchmarks/graph_spectral/run.py                     # default sizes, writes docs/validation/graph_spectral
    python benchmarks/graph_spectral/run.py --large             # adds 10k, 50k, 200k nodes (opt-in)
    python benchmarks/graph_spectral/run.py --crossover         # dense vs partial timings that set DENSE_AUTO_MAX_N

Timings depend on this machine. They are measured here, never copied from elsewhere.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "validation" / "graph_spectral"
FAMILIES = ("path", "star", "blocks", "modular", "heterogeneous")


def make(family: str, n: int, seed: int = 0):
    import networkx as nx

    if family == "path":
        return nx.path_graph(n)
    if family == "star":
        return nx.star_graph(n - 1)
    if family == "blocks":  # disconnected: complete, cycle and path blocks plus isolates
        b = max(4, n // 4)
        G = nx.disjoint_union_all([nx.complete_graph(min(b, 60)), nx.cycle_graph(b), nx.path_graph(b),
                                   nx.random_regular_graph(3, b - (b % 2), seed=seed)])
        G.add_nodes_from(range(G.number_of_nodes(), n))
        return G
    if family == "modular":
        blocks = 8
        sizes = [n // blocks] * blocks
        sizes[-1] += n - sum(sizes)
        p_in, p_out = min(1.0, 12 / max(1, n // blocks)), 0.5 / n
        return nx.stochastic_block_model(sizes, [[p_in if i == j else p_out for j in range(blocks)] for i in range(blocks)],
                                         seed=seed, sparse=True)
    if family == "heterogeneous":
        return nx.barabasi_albert_graph(n, 3, seed=seed)
    raise ValueError(family)


BASELINE_RSS_MB = None


def case(family: str, n: int, mode: str, k: int, budget_mb: float) -> dict:
    import resource

    global BASELINE_RSS_MB

    import networkx as nx
    import numpy as np
    from ucip.core.serialization import to_jsonable
    from ucip.engines._shared import spectral as S

    BASELINE_RSS_MB = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # after imports, before any graph
    t0 = time.perf_counter()
    G = make(family, n)
    nodes = list(G.nodes())
    construct = time.perf_counter() - t0
    t0 = time.perf_counter()
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", dtype=float)
    to_csr = time.perf_counter() - t0
    req = S.SpectralRequest(mode=mode, k=k, memory_budget_mb=budget_mb, operators=("adjacency", "laplacian"))
    t0 = time.perf_counter()
    try:
        r = S.spectra(A, req)
    except Exception as exc:  # a refusal is a result: record it
        return {"family": family, "n": n, "nnz": int(A.nnz), "mode": mode, "k": k, "status": "refused",
                "reason": str(exc)[:300], "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    solve = time.perf_counter() - t0
    t0 = time.perf_counter()
    blob = json.dumps(to_jsonable({k_: v for k_, v in r.outputs.items() if k_ != "component_labels"}), default=str)
    serialize = time.perf_counter() - t0
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # before the dense accuracy reference
    sp = r.outputs["spectra"]
    acc: dict = {}
    if n <= 3000:
        for op, M in (("adjacency", A), ("laplacian", S._operators(A, req, S.SpectralResult())["laplacian"])):
            ref = np.linalg.eigvalsh(M.toarray())
            e = sp[op]
            err = 0.0
            if "smallest" in e and len(e["smallest"]):
                err = max(err, float(np.max(np.abs(np.asarray(e["smallest"]) - ref[: len(e["smallest"])]))))
            if "largest" in e and len(e["largest"]):
                err = max(err, float(np.max(np.abs(np.asarray(e["largest"]) - ref[-len(e["largest"]):]))))
            acc[f"{op}_max_abs_err_vs_dense"] = err
    if family == "path" and "laplacian" in sp and len(sp["laplacian"].get("smallest", [])):
        exact = 2 - 2 * np.cos(np.pi * np.arange(n) / n)
        acc["laplacian_smallest_err_vs_closed_form"] = float(np.max(np.abs(np.sort(exact)[:k] - sp["laplacian"]["smallest"])))
    if family == "star" and "laplacian" in sp and len(sp["laplacian"].get("largest", [])):
        acc["laplacian_max_err_vs_closed_form"] = abs(float(sp["laplacian"]["largest"][-1]) - n)
    conv = []
    for e in sp.values():
        for i in e["solver"] if isinstance(e["solver"], list) else [e["solver"]]:
            conv.append({k_: i.get(k_) for k_ in ("which", "converged", "k", "multiplicity_verified", "nonconvergence",
                                                    "seconds", "solver")})
    return {"family": family, "n": n, "nnz": int(A.nnz), "mode": r.outputs["mode"], "requested_mode": mode, "k": k,
            "status": "ok", "construct_s": construct, "to_csr_s": to_csr, "solve_s": solve, "serialize_s": serialize,
            "serialized_bytes": len(blob), "wall_s": construct + to_csr + solve + serialize,
            "phase_timings": r.outputs["timings"], "memory_estimate_mb": r.outputs["memory_estimate"]["peak_bytes"] / 2**20,
            "peak_rss_mb": peak_rss, "baseline_rss_mb": BASELINE_RSS_MB, "max_residual": r.outputs["max_residual"],
            "escalated_from": (r.outputs.get("escalated_from") or {}).get("mode"),
            "n_components": r.outputs["n_components"], "warnings": r.warnings,
            "failed_checks": [c[0] for c in r.checks if not c[1]], "accuracy": acc, "solvers": conv}


def run_case(family, n, mode, k, budget_mb, timeout):
    cmd = [sys.executable, __file__, "--worker", family, str(n), mode, str(k), str(budget_mb)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        return {"family": family, "n": n, "mode": mode, "k": k, "status": "timeout", "timeout_s": timeout}
    if p.returncode != 0:
        return {"family": family, "n": n, "mode": mode, "k": k, "status": "error", "stderr": p.stderr[-800:]}
    out = json.loads(p.stdout.strip().splitlines()[-1])
    out["subprocess_s"] = time.perf_counter() - t0
    return out


def env_info() -> dict:
    import numpy as np
    import scipy

    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    try:
        blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {}).get("name")
    except Exception:  # older numpy has no dict mode
        blas = None
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__, "blas": blas,
            "cpu_count": os.cpu_count(), "platform": platform.platform(), "threads_env": {k: os.environ.get(k) for k in keys}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=5)
    ap.add_argument("--large", action="store_true")
    ap.add_argument("--crossover", action="store_true")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--budget-mb", type=float, default=2048)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if a.worker:
        f, n, mode, k, b = a.worker
        print(json.dumps(case(f, int(n), mode, int(k), float(b)), default=float))
        return 0
    sizes = [500, 3000] + ([10_000, 50_000, 200_000] if a.large else [])
    rows: list[dict] = []
    cross: list[dict] = []
    t_all = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def flush(final: bool = False) -> None:  # written after every case so an interrupted run keeps its results
        res = {"benchmark": "ucip.graph-spectral/1", "env": env_info(), "k": a.k, "budget_mb": a.budget_mb,
               "sizes": sizes, "total_s": time.perf_counter() - t_all, "complete": final, "cases": rows,
               "crossover": cross}
        (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
        (out / "REPORT.md").write_text(report(res))
    for fam in FAMILIES:
        for n in sizes:
            modes = ["dense", "partial", "auto"] if n <= 3000 else ["auto", "dense"]
            for mode in modes:
                r = run_case(fam, n, mode, a.k, a.budget_mb, a.timeout)
                rows.append(r)
                flush()
                print(f"{fam:14s} n={n:>7d} {mode:7s} {r.get('status'):8s} solve={r.get('solve_s', float('nan')):8.3f}s "
                      f"rss={r.get('peak_rss_mb', float('nan')):7.1f}MB resid={r.get('max_residual', float('nan')):.1e}",
                      flush=True)
    if a.crossover:
        for fam in ("modular", "heterogeneous"):
            for n in (300, 800, 1500, 2500, 4000):
                for mode in ("dense", "partial"):
                    r = run_case(fam, n, mode, a.k, a.budget_mb, a.timeout)
                    cross.append({k_: r.get(k_) for k_ in ("family", "n", "mode", "status", "solve_s", "peak_rss_mb")})
                    print("crossover", cross[-1], flush=True)
                    flush()
    flush(final=True)
    print(f"wrote {out}/results.json and REPORT.md")
    return 0


def report(res: dict) -> str:
    e = res["env"]
    L = ["# Graph spectra benchmark (generated)", "",
         f"Generated by `benchmarks/graph_spectral/run.py` on this machine: Python {e['python']}, NumPy {e['numpy']}, "
         f"SciPy {e['scipy']}, BLAS {e['blas']}, {e['cpu_count']} CPUs, thread env {e['threads_env']}. "
         f"{'Complete run' if res.get('complete') else 'INCOMPLETE run (interrupted)'}; "
         f"k = {res['k']} per end, memory budget {res['budget_mb']:.0f} MiB, total {res['total_s']:.0f} s. "
         "Operators: adjacency and Laplacian. Each case ran in its own process; peak RSS is read before the dense "
         "accuracy reference and includes the interpreter and imports (the `baseline` column).", "",
         "| family | n | nnz | requested | used | status | to CSR s | solve s | serialize s | peak RSS MB | baseline MB | "
         "est. MB | max residual | max err vs dense | notes |", "|" + "---|" * 15]
    for r in res["cases"]:
        acc = r.get("accuracy") or {}
        err = max([v for k_, v in acc.items() if "vs_dense" in k_] or [float("nan")])
        notes = "; ".join((["escalated from partial (nonconvergence)"] if r.get("escalated_from") else [])
                          + (r.get("failed_checks") or [])
                          + [w[:60] for w in r.get("warnings") or [] if "did not converge" in w][:2])
        if r.get("status") != "ok":
            notes = r.get("reason", r.get("status", ""))[:120]
        L.append(f"| {r['family']} | {r['n']} | {r.get('nnz', '')} | {r.get('requested_mode', r.get('mode'))} | "
                 f"{r.get('mode', '')} | {r['status']} | {r.get('to_csr_s', float('nan')):.3f} | "
                 f"{r.get('solve_s', float('nan')):.3f} | {r.get('serialize_s', float('nan')):.3f} | "
                 f"{r.get('peak_rss_mb', float('nan')):.0f} | {r.get('baseline_rss_mb') or float('nan'):.0f} | "
                 f"{r.get('memory_estimate_mb', float('nan')):.0f} | "
                 f"{r.get('max_residual', float('nan')):.1e} | {err:.1e} | {notes} |")
    if res["crossover"]:
        L += ["", "## Dense vs partial crossover (solve seconds)", "", "| family | n | dense | partial |", "|---|---|---|---|"]
        by: dict = {}
        for c in res["crossover"]:
            by.setdefault((c["family"], c["n"]), {})[c["mode"]] = c
        for (f, n), d in sorted(by.items()):
            L.append(f"| {f} | {n} | {(d.get('dense') or {}).get('solve_s') or float('nan'):.3f} | "
                     f"{(d.get('partial') or {}).get('solve_s') or float('nan'):.3f} |")
    L += ["", "Limits observed here are properties of this machine and these families; see the ledger for how "
          "they set `DENSE_AUTO_MAX_N` and the iteration cap.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
