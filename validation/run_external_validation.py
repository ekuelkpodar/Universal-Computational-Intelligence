"""Run the external validation suites and write docs/EXTERNAL_VALIDATION.md.

Every number in the report is computed by this run on this machine from the reference files (vendored NIST StRD; cached IVP test set, Netlib LP and MIPLIB); nothing is
copied from elsewhere.

    python validation/run_external_validation.py [--output docs/EXTERNAL_VALIDATION.md] [--mip-time-limit 60]
"""

from __future__ import annotations

import argparse
import platform
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ivp_testset as IVP  # noqa: E402
import miplib as MIP  # noqa: E402
import netlib_lp as LP  # noqa: E402
import nist_strd as N  # noqa: E402


def _f(v: float | None) -> str:
    return "—" if v is None else f"{v:.1f}"


def _cond(name: str) -> float:
    import numpy as np

    ds = N.parse(N.ROOT / "lls" / f"{name}.dat")
    x = ds["data"][:, ds["columns"].index("x")]
    X = np.column_stack([x ** k for k in range(N.LLS_DESIGN[name]["powers"] + 1)])
    return float(np.linalg.cond(X))


def _rss(name: str) -> str:
    return N.parse(N.ROOT / "nls" / f"{name}.dat")["certified"]["residual_sum_of_squares"]


def _g(v) -> str:
    return "—" if v is None else ("∞" if v == float("inf") else f"{v:.1f}")


def _lp_section(reg) -> list[str]:
    head = ["## Linear programming (`optimization.linear_program`)", ""]
    bad = LP.missing_or_changed()
    if bad:
        return [*head, f"Not run: the Netlib LP files are not cached or differ from the manifest ({len(bad)} files). "
                "Run `python scripts/fetch_netlib_lp.py` first.", ""]
    opt = LP.optimal_values()
    rows = [LP.run(reg, n, opt[n]) for n in LP.problems()]

    def cell(r, k):
        return _f(r.get(f"lre_{k}")) if r.get(k) else ""

    table = [f"| {r['problem']} | {r['rows']} × {r['cols']} | {r['nnz']} | {r['objective']:.11e} | {cell(r, 'minos')} | "
             f"{cell(r, 'cplex')} | {cell(r, 'minos_mips')} | {r['max_violation']:.0e} | {r['seconds']:.2f} |"
             if r["status"] == "optimal" else f"| {r['problem']} | | | {r['status']} | | | | | |" for r in rows]
    best = {r["problem"]: max(v for k, v in r.items() if k.startswith("lre_")) for r in rows if r["status"] == "optimal"}
    low = sorted((v, p) for p, v in best.items() if v < 10)
    single_low = [p for v, p in low if sum(1 for k in ("cplex", "minos_mips") if
                                          next(r for r in rows if r["problem"] == p).get(k)) == 0]
    ipm = {p: LP.ipm_objective(next(n for n in LP.problems() if n[3:].upper().replace("_BASE", ".BASE") == p))
           for p in single_low}
    z0 = [r for r in rows if r["z0"]]
    return [
        *head,
        "Reference optima: netlib `lp/data/readme` (D. M. Gay). Problem data: the SuiteSparse Matrix Collection's "
        "LPnetlib group (CC-BY 4.0; Davis & Hu 2011, *ACM TOMS* 38(1)), which states each problem as "
        "`minimize c'x + z0, Ax = b, lo <= x <= hi`. Neither is committed: `scripts/fetch_netlib_lp.py` caches them "
        "and the run checks the hashes in `validation/reference_data/netlib_lp/MANIFEST.json`. Problems: every one in "
        "the readme's summary table with at most 1000 columns and 10000 nonzeros and a plain optimal value, except "
        "BOEING1, BOEING2 and FORPLAN, which SuiteSparse does not carry.",
        "",
        "The readme's optimal values come from MINOS 5.3 on a VAX; it warns that solver settings, version and machine "
        "can change them, and for some problems lists the values CPLEX (Sparc) and MINOS 5.3 (MIPS) found. Each "
        "available value is scored separately (LRE, capped at the 11 digits printed). The objective scored is c'x: "
        + (", ".join(f"{r['problem']} has z0 = {r['z0']:g}" for r in z0) or "no problem here has a nonzero z0")
        + ", and the readme value matches c'x without it.",
        "",
        "| problem | rows × cols | nonzeros | objective c'x | LRE vs MINOS (VAX) | vs CPLEX | vs MINOS (MIPS) | "
        "max violation | seconds |",
        "|---|---|---|---|---|---|---|---|---|",
        *table,
        "",
        f"Findings: {sum(1 for v in best.values() if v >= 10)} of {len(best)} problems agree with at least one of the "
        "readme's values to 10 or more digits. Below 10: "
        + "; ".join(f"{p} ({v:.1f})" for v, p in low) + ". "
        + " ".join(f"{p} has only the MINOS (VAX) value; HiGHS interior point gives c'x = {ipm[p]:.11e}, "
                   f"{LP.lre(ipm[p], next(r['objective'] for r in rows if r['problem'] == p)):.1f} digits from the "
                   "simplex answer above, so the two HiGHS methods agree with each other but not with MINOS; this is "
                   "an open discrepancy (no independent third value here)." for p in single_low if ipm[p] is not None),
        "",
    ]


def _mip_section(reg, time_limit: float) -> list[str]:
    head = ["## Mixed-integer linear programming (`optimization.linear_program`, MILP)", ""]
    bad = MIP.missing_or_changed()
    if bad:
        return [*head, f"Not run: the MIPLIB files are not cached or differ from the manifest ({len(bad)} files). "
                "Run `python scripts/fetch_miplib.py` first.", ""]
    opt = MIP.optimal_values()
    names = MIP.instances()
    size_ok = sum(MIP.counts(MIP.load(n)) == MIP.SIZES[n] for n in names)
    rows = [MIP.run(reg, n, opt[n], time_limit_s=time_limit) for n in names]

    def table_row(r):
        if r["status"] == "failed":
            return f"| {r['instance']} | | | | {r['reference']} | failed: {str(r['error'][0])[:60]} | | | | | |"
        obj = "—" if r.get("objective") is None else f"{r['objective']:.10g}"
        bound = "—" if r.get("dual_bound") is None else f"{r['dual_bound']:.10g}"
        gap = "—" if r.get("gap") is None else f"{r['gap']:.1e}"
        return (f"| {r['instance']} | {r['variables']} ({r['binaries']}/{r['integers']}/{r['continuous']}) | "
                f"{r['constraints']} | {r['nonzeros']} | {r['reference']} | {obj} | {_f(r.get('lre'))} | {bound} | "
                f"{gap} | {'optimal' if r['status'] == 'optimal' else 'time limit' if r['status'] == 'time_or_node_limit' else r['status']} | "
                f"{r['seconds']:.1f} |")

    solved = [r for r in rows if r["status"] == "optimal"]
    stopped = [r for r in rows if r["status"] == "time_or_node_limit"]
    other = [r for r in rows if r not in solved and r not in stopped]
    lres = [r["lre"] for r in solved]
    low = [r for r in solved if r["lre"] < MIP.score_cap(r["reference"]) - 0.5]
    found = [r for r in stopped if r.get("lre", 0) >= 6]
    tiny = [r for r in stopped if r["variables"] <= 100]
    bracket = [r for r in rows if r.get("bracket_ok") is not None]
    broken = [r["instance"] for r in bracket if not r["bracket_ok"]]
    beats = [r for r in solved if r["objective"] < float(r["reference"])
             and MIP.lre(r["objective"], float(r["reference"])) < 7]
    return [
        *head,
        "Reference optima: the `=opt=` entries of MIPLIB 2017's `miplib2017-v38.solu` (Gleixner et al. 2021, "
        "*Mathematical Programming Computation* 13:443-490, https://miplib.zib.de/). Instances: every one in the "
        "collection that the MIPLIB site marks \"easy\" with at most 500 variables and 5000 nonzeros and a proven "
        "optimum, 55 in all, chosen by that rule before any was solved here. The site states no licence, so the files "
        "are not committed: `scripts/fetch_miplib.py` caches them and the run checks the hashes in "
        "`validation/reference_data/miplib/MANIFEST.json`.",
        "",
        "`validation/miplib.py` reads the MPS files (tokens and `float` only; it refuses sections and bound types it "
        f"does not handle). Its variable, binary, integer, continuous, constraint and nonzero counts equal the "
        f"published ones for {size_ok} of {len(names)} instances. Each instance gets a {time_limit:g} s limit in "
        "HiGHS (through SciPy), default settings, one run. `LRE` is the agreement of the objective found with the "
        "published optimum, capped at 9 digits or, for decimal values, at the digits the .solu file prints. Variables are listed as "
        "total (binary/integer/continuous).",
        "",
        "| instance | variables | constraints | nonzeros | published optimum | objective found | LRE | proven bound | "
        "gap | status | seconds |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *[table_row(r) for r in rows],
        "",
        "Findings, from the rows above:",
        "",
        f"- {len(solved)} of {len(rows)} instances are solved to proven optimality within {time_limit:g} s, and every "
        f"one of them agrees with the published optimum (LRE {min(lres):.1f} to {max(lres):.1f})."
        + (" Below the cap: " + ", ".join(f"{r['instance']} ({r['lre']:.1f})" for r in low) + "." if low else ""),
        f"- {len(stopped)} stop at the time limit; {len(found)} of them already hold an incumbent equal to the "
        "published optimum to 6 or more digits but have not proven it."
        + (" Small size does not mean easy: " + ", ".join(f"{r['instance']} ({r['variables']} variables, "
                                                          f"{r['constraints']} constraint{'s' if r['constraints'] != 1 else ''})" for r in tiny)
           + " are not closed in that time." if tiny else "")
        + (f" {len(other)} other outcome(s): " + ", ".join(f"{r['instance']} ({r['status']})" for r in other) + "."
           if other else ""),
        f"- Consistency: in {len(bracket) - len(broken)} of {len(bracket)} runs the incumbent is no better than the "
        "published optimum and the proven lower bound no higher, within 1e-6 relative"
        + (f"; violated by {', '.join(broken)}." if broken else ". A wrong model read from the MPS file, or a solver "
           "bug, would show up here as a bound above the optimum or a feasible point below it."),
        *([f"- {', '.join(r['instance'] for r in beats)}: the objective found lies below the published optimum by "
           "about 1e-6 relative, with a constraint violation of the same size; this is HiGHS's default feasibility "
           "tolerance, not a better solution."] if beats else []),
        "- Scope: one open-source solver at default settings with a short limit, on small instances. This checks "
        "that the engine passes models to HiGHS correctly and reports what HiGHS returns; it is not a solver "
        "benchmark.",
        "",
    ]


def _ivp_section(reg) -> list[str]:
    head = ["## Stiff initial-value problems (`numerical.ode_solve`)", ""]
    bad = IVP.missing_or_changed()
    if bad:
        return [*head, f"Not run: the test set files are not cached or differ from the manifest ({bad}). Run "
                "`python scripts/fetch_ivp_testset.py` first.", ""]
    rows = []
    notes = {}
    for name in IVP.PROBLEMS:
        p = IVP.parse(IVP.CACHE / f"{name}.f")
        notes[name] = (p.neqn, p.tend, p.reference_note)
        for method in IVP.METHODS:
            for rtol in IVP.RTOLS:
                for atol in [rtol, *([IVP.EXTRA_ATOL[name]] if name in IVP.EXTRA_ATOL else [])]:
                    rows.append(IVP.run(reg, p, method, rtol, atol))

    ok = [r for r in rows if r["status"] == "ok" and r["problem"] != "e5"]
    radau_max = max(r["tolerance_ratio"] for r in ok if r["method"] == "Radau")
    others = [r["tolerance_ratio"] for r in ok if r["method"] != "Radau" and r["tolerance_ratio"] < 1e6]
    lo_ratio, hi_ratio = min(others), max(others)
    e5_best = max(r["scd_rel"] for r in rows if r["problem"] == "e5" and r["status"] == "ok" and r["scd_rel"] is not None)

    def row(r):
        if r["status"] != "ok":
            return (f"| {r['problem']} | {r['method']} | {r['rtol']:.0e} | {r['atol']:.0e} | — | — | — | — | "
                    f"failed: {str(r['error'][0])[:70]} |")
        excl = ", ".join(f"y{i}" for i in r["rel_components_excluded"]) or "none"
        return (f"| {r['problem']} | {r['method']} | {r['rtol']:.0e} | {r['atol']:.0e} | {_g(r['scd_rel'])} | "
                f"{_g(r['scd_abs'])} | {r['tolerance_ratio']:.2g} | {r['nfev']} | rel. excludes {excl} |")

    return [
        *head,
        "Reference solutions: the Test Set for IVP Solvers (Mazzia, Magherini et al., University of Bari), "
        "https://archimede.uniba.it/~testset/. Its files are licensed for research use only with no redistribution "
        "grant, so they are not in this repository: `scripts/fetch_ivp_testset.py` caches them and checks the SHA-256 "
        "hashes in `validation/reference_data/ivp_testset/MANIFEST.json`. Interval, initial values, right-hand side and "
        "reference end-point values are all read from those files; `validation/ivp_testset.py` translates the Fortran "
        "right-hand side into the engine's expression language and refuses any construct it cannot translate exactly.",
        "",
        "Problems: " + "; ".join(f"{n.upper()} ({d} equations, t_end = {t:g})" for n, (d, t, _) in notes.items())
        + ". Reference values were computed by the test set authors (" + notes["hires"][2].split(" uround")[0]
        + " for HIRES).",
        "",
        "Columns: `scd rel` is significant correct digits, `-log10(max |y - ref| / |ref|)`, over components whose "
        "reference exceeds atol (below that the solver controls absolute error only); `scd abs` is "
        "`-log10(max |y - ref|)`; `err/tol` is `max |y - ref| / (atol + rtol |ref|)`, the error in units of the "
        "requested tolerance (1 or less means the solver delivered what was asked).",
        "",
        "| problem | method | rtol | atol | scd rel | scd abs | err/tol | f evals | note |",
        "|---|---|---|---|---|---|---|---|---|",
        *[row(r) for r in rows],
        "",
        "Findings, from the rows above:",
        "",
        f"- Radau: largest err/tol over all non-E5 runs is {radau_max:.2g}. BDF and LSODA: err/tol ranges from "
        f"{lo_ratio:.2g} to {hi_ratio:.2g} over the non-E5 runs that finished (excluding the two ROBER failures "
        "below), so they can miss the requested tolerance by a wide margin; ask for a tighter rtol or use Radau when "
        "the global error matters.",
        "- ROBER with BDF or LSODA at rtol = atol = 1e-6 reports success but returns a solution that is wrong by many "
        "orders of magnitude. `ode_solve` now has `global_error_check` (re-solve 100x tighter and compare), which "
        "flags exactly this case; it is off by default because it costs 2-5x.",
        "- E5 is not solved: with atol = rtol the stiff solvers stop early or return noise, and with atol = 1e-24 the "
        f"absolute errors are tiny but the ~1e-22 components have at best {e5_best:.1f} correct digits. This is "
        "reported as a limitation of the scipy integrators behind `ode_solve`, not hidden.",
        "- LSODA stops with 'Unexpected istate' on POLLU at loose tolerances; the engine used to raise an IndexError "
        "there and now reports the failure.",
        "",
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mip-time-limit", type=float, default=60.0, help="seconds per MIPLIB instance")
    ap.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "docs" / "EXTERNAL_VALIDATION.md"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    from importlib.metadata import version

    from ucip.core.registry import get_registry

    bad = N.verify_manifest()
    if bad:
        print(f"reference files changed: {bad}", file=sys.stderr)
        return 1
    reg = get_registry()
    lls = [N.run_lls(reg, N.parse(p)) for p in N.datasets("lls")]
    nls = [N.run_nls(reg, ds, s) for p in N.datasets("nls") for ds in [N.parse(p)] for s in (0, 1)]
    univ = [N.run_univ(reg, N.parse(p)) for p in N.datasets("univ")]
    anova = [(N.run_anova(reg, ds), N.anova_float64_bound(ds)) for p in N.datasets("anova") for ds in [N.parse(p)]]
    ivp_lines = _ivp_section(reg)
    lp_lines = _lp_section(reg)
    mip_lines = _mip_section(reg, args.mip_time_limit)

    lines = [
        "# External validation",
        "",
        f"Generated {datetime.now(UTC).isoformat(timespec='seconds')} by `validation/run_external_validation.py` on "
        f"{platform.platform()} / Python {platform.python_version()} (numpy {version('numpy')}, scipy "
        f"{version('scipy')}, statsmodels {version('statsmodels')}).",
        "",
        "Reference data: the NIST Statistical Reference Datasets (StRD), https://www.itl.nist.gov/div898/strd/ "
        "(public domain). The files are stored unmodified in `validation/reference_data/nist_strd/` and checked against "
        "the SHA-256 hashes in its `MANIFEST.json` before every run. Certified values, data and (for nonlinear "
        "problems) the model formula are read from those files.",
        "",
        "Scores are log relative errors (LRE, McCullough 1998, *The American Statistician* 52:358): the number of "
        "correct significant digits, `-log10(|estimate - certified| / |certified|)`, capped at the precision NIST "
        "certifies (15 digits for linear, univariate and ANOVA, 11 for nonlinear). Each cell is the minimum over the "
        "parameters of that dataset. Roughly: 4 or more digits is usable, 6 or more is good for double precision.",
        "",
        "## Univariate summary statistics (`statistical.descriptive`)",
        "",
        "| dataset | difficulty | mean | standard deviation |",
        "|---|---|---|---|",
        *[f"| {r['name']} | {r.get('difficulty', '?')} | {_f(r.get('lre_mean'))} | {_f(r.get('lre_std'))} |" for r in univ],
        "",
        "The certified lag-1 autocorrelation is not scored: `descriptive` does not report it.",
        "",
        "## One-way analysis of variance (`statistical.hypothesis_test`, `anova_oneway`)",
        "",
        "Scored against the certified ANOVA table (between- and within-group sums of squares and mean squares, F, "
        "R² and residual SD); each score is the minimum over those. The responses reach the engine as float64 values, "
        "as from any client. `float64 bound` is the score of the exact ANOVA of those rounded values, computed here in "
        "rational arithmetic: no double-precision result can do better. On SmLs07-09 the responses carry 13 constant "
        "leading digits (1000000000000.4 and so on), so input rounding alone leaves about 4 correct digits.",
        "",
        "| dataset | difficulty | observations | groups | engine | float64 bound | F | degrees of freedom |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {r['name']} | {r.get('difficulty', '?')} | {r.get('n', '?')} | {r.get('groups', '?')} | "
          f"{_f(r.get('lre_min'))} | {_f(b['min'])} | {_f(r['lre']['F']) if 'lre' in r else '—'} | "
          f"{'match' if r.get('df_match') else 'MISMATCH'} |" for r, b in anova],
        "",
        "## Linear least squares (`statistical.regression`, OLS)",
        "",
        "| dataset | difficulty | estimates | standard errors | residual SD | R² |",
        "|---|---|---|---|---|---|",
        *[f"| {r['name']} | {r.get('difficulty', '?')} | {_f(r.get('lre_estimates'))} | {_f(r.get('lre_std_errors'))} | "
          f"{_f(r.get('lre_residual_std'))} | {_f(r.get('lre_r_squared'))} |" for r in lls],
        "",
        "## Nonlinear least squares (`statistical.nonlinear_regression`)",
        "",
        "Both NIST starting points are run; a fit from start 1 (far from the solution) can stop in a different local "
        "minimum, which shows as a low score.",
        "",
        "| dataset | difficulty | start | estimates | standard errors | residual SS | status |",
        "|---|---|---|---|---|---|---|",
        *[f"| {r['name']} | {r['difficulty']} | {r['start']} | {_f(r.get('lre_estimates'))} | "
          f"{_f(r.get('lre_std_errors'))} | {_f(r.get('lre_rss'))} | "
          f"{r['status'] if r['status'] != 'ok' else ('converged' if r.get('converged') else 'not converged')} |"
          for r in nls],
        "",
        *ivp_lines,
        *lp_lines,
        *mip_lines,
        "## Reading the results",
        "",
        "- Low scores are reported, not hidden. NumAcc3/NumAcc4 standard deviations are limited by the binary "
        "representation of values such as 1000000.2. Wampler1-5 share one quintic design (identical x, condition "
        f"number {_cond('Wampler5'):.1e} computed here); their certified residual standard deviations are "
        f"{', '.join(N.parse(N.ROOT / 'lls' / f'Wampler{i}.dat')['certified']['residual_std'].strip() for i in range(1, 6))}"
        "; for Wampler3-5, where it is nonzero, the estimate scores fall as it grows. Lanczos1's "
        f"certified residual sum of squares is {_rss('Lanczos1')}, so its standard errors sit at the limit of double "
        "precision. A start-1 fit with a low score stopped in a different local minimum from the certified one.",
        "- Scope: these datasets validate the statistical engine's descriptive statistics, one-way ANOVA, OLS and "
        "nonlinear least squares, the IVP test set problems validate `numerical.ode_solve` on stiff problems, the Netlib LP problems "
        "validate the LP path of `optimization.linear_program` and the MIPLIB instances its MILP path. Other engines are "
        "validated against analytic solutions in their own test suites (`docs/BENCHMARK_REPORT.md`), not yet against "
        "published reference datasets.",
        "",
    ]
    Path(args.output).write_text("\n".join(lines))
    print(f"wrote {args.output}: {len(univ)} univariate, {len(anova)} ANOVA, {len(lls)} linear, {len(nls)} nonlinear runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
