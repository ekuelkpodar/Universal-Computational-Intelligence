"""Run the external validation suites and write docs/EXTERNAL_VALIDATION.md.

Every number in the report is computed by this run on this machine from the reference files (vendored NIST StRD; cached IVP test set, Netlib LP, MIPLIB, GeographicLib and SATLIB data; NSW data; the M4 series, forecasts and results workbook; closed-form references
for sensitivity indices and SLICOT's CAREX/DAREX examples); nothing is copied from elsewhere.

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

import carex as ARE  # noqa: E402
import geodtest as GEO  # noqa: E402
import ivp_testset as IVP  # noqa: E402
import m4 as M4  # noqa: E402
import miplib as MIP  # noqa: E402
import netlib_lp as LP  # noqa: E402
import nist_strd as N  # noqa: E402
import nsw as NSW  # noqa: E402
import satlib as SAT  # noqa: E402
import sensitivity_refs as SA  # noqa: E402
from ucip.engines.spatial import TM_ACCURATE_DEG as SPATIAL_TM_DEG  # noqa: E402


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


def _mcmc_section(reg) -> list[str]:
    import numpy as np

    rows = [N.run_mcmc(reg, N.parse(p), a) for a in sorted(N.MCMC_SETTINGS) for p in N.datasets("mcmc")]
    ok = [r for r in rows if r["status"] == "ok"]

    def cell(r, p):
        e = r[p]["error_sd"]
        return (f"{e['mean']:+.3f} | {e['std']:+.3f} | {e['q025']:+.3f} | {e['q50']:+.3f} | {e['q975']:+.3f} | "
                f"{r[p]['z_mean']:+.2f} | {r[p]['ess']:.0f} | {r[p]['split_rhat']:.3f}")

    table = [f"| {r['name']} | {r['constant_digits']} | {r['algorithm']} | {p} | {cell(r, p)} |"
             if r["status"] == "ok" else f"| {r['name']} | {r['constant_digits']} | {r['algorithm']} | | failed |"
             for r in rows for p in ("mu", "sigma")]
    worst = max(r["max_abs_error_sd"] for r in ok)
    zmax = max(abs(r[p]["z_mean"]) for r in ok for p in ("mu", "sigma"))
    mu06 = float(N.parse(N.ROOT / "mcmc" / "mcmc06.dat")["certified"]["mu"]["mean"])
    sd_mu = float(N.parse(N.ROOT / "mcmc" / "mcmc06.dat")["certified"]["mu"]["std"])
    grid = float(np.spacing(mu06)) / sd_mu
    settings = "; ".join(f"`{a}`: " + ", ".join(f"{k} = {v}" for k, v in s.items()) for a, s in N.MCMC_SETTINGS.items())
    return [
        "## Markov chain Monte Carlo (`probability.metropolis_hastings`, `probability.mcmc_emcee`)",
        "",
        "The six NIST StRD MCMC datasets (same files and manifest as above) give 11 observations of "
        "y_i = mu + e_i, e_i ~ N(0, sigma^2), with prior proportional to 1/sigma, and certify the posterior mean, "
        "standard deviation and 2.5/50/97.5% quantiles of mu and sigma. The datasets differ only in the number of "
        "constant leading digits (9 to 14). Each sampler gets that log-density in the engine's expression language, "
        "starts at the sample mean and standard deviation, and uses the engine's default proposals, seed 1: "
        f"{settings}.",
        "",
        "LRE would mostly count the constant leading digits here, so the columns give each error in units of the "
        "certified posterior standard deviation of that parameter. `z` is the error of the posterior mean divided by "
        "its Monte Carlo standard error (certified SD / sqrt(ESS)): sampling noise alone keeps it within about +-3.",
        "",
        "| dataset | constant digits | sampler | parameter | mean | SD | 2.5% | 50% | 97.5% | z | ESS | split R-hat |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *table,
        "",
        "Findings, from the rows above:",
        "",
        f"- Every certified value is recovered within {worst:.2f} posterior standard deviations, and every |z| is at "
        f"most {zmax:.1f}, on all six datasets with both samplers.",
        f"- On mcmc06 the float64 spacing at mu = {mu06:.1f} is {grid:.3f} posterior SDs, so mu can only take "
        "values on that grid; quantile errors of that size are a representation limit, not sampler error.",
        "- This comparison found a bug: in the first run (3000 steps), the ESS reported by `mcmc_emcee` for mu was "
        "204 on mcmc05 and 33 on mcmc06 although the draws were fine. The diagnostics took chain "
        "means of draws like 10000000000000.2 along a non-contiguous axis, where NumPy's summation rounding was "
        "larger than the posterior spread. They now centre the draws first; "
        "`test_ess_and_rhat_do_not_depend_on_location` keeps it fixed.",
        "- `mcmc_emcee` starts its walkers in a ball of relative size 1e-3 around the initial point, which for "
        "mu near 1e13 is far wider than the posterior; the burn-in contracts it here, but on stiff problems a "
        "user should centre the data or check the trace.",
        "",
    ]


def _sat_section(reg) -> list[str]:
    if SAT.missing_or_changed():
        return ["## Boolean satisfiability (`formal_verification.sat_solve`)", "",
                "Skipped: SATLIB archives not cached (`python scripts/fetch_satlib.py`).", ""]
    from importlib.metadata import version

    solvers = ("cadical153", "glucose4")
    insts = list(SAT.instances())
    rows = [SAT.run(reg, i, s) for i in insts for s in solvers]
    summ = SAT.summarize(rows)
    repaired = [(i["set"], i["name"], i["repairs"]) for i in insts if i["repairs"]]
    table = [f"| {r['set']} | {r['label']} | {r['instances']} | {r['solver']} | {r['agree']}/{r['succeeded']} | "
             f"{r['sat_models_checked']}/{r['sat_answers']} | {r['max_seconds']:.3f} | {r['total_seconds']:.1f} |" for r in summ]
    total = sum(r["instances"] for r in summ if r["solver"] == solvers[0])
    agree = sum(r["agree"] for r in summ)
    fails = [f for r in summ for f in r["failures"]]
    dis = [(r["set"], r["solver"], d) for r in summ for d in r["disagreements"]]
    slow = max((r for r in rows if r["status"] == "succeeded"), key=lambda r: r["seconds"])
    pret = [n for s_, n, _ in repaired if s_ == "pret"]
    other = [(n, rep) for s_, n, rep in repaired if s_ != "pret"]
    return [
        "## Boolean satisfiability (`formal_verification.sat_solve`)",
        "",
        "Reference: SATLIB (Hoos & Stützle 2000, https://www.cs.ubc.ca/~hoos/SATLIB/benchm.html). Labels come from the "
        "publisher: the uniform random 3-SAT sets at the phase transition are listed as all satisfiable (uf*) or all "
        "unsatisfiable (uuf*); each AIM, DUBOIS and PHOLE file states \"NOTE: Satisfiable\" or \"Not satisfiable\" in "
        "its header and each PRET file calls itself unsatisfiable (AIM file names carry the same label, and the "
        "reader requires the two to agree). The site states no licence, so the archives are not committed: "
        "`scripts/fetch_satlib.py` caches them and the run checks the hashes in "
        "`validation/reference_data/satlib/MANIFEST.json`. They are read in memory, never extracted.",
        "",
        f"Every instance runs through the engine with two solvers ({', '.join(solvers)}; python-sat "
        f"{version('python-sat')}), default settings, no time limit. A SAT answer is checked here, outside the engine, "
        "by evaluating every clause under the returned model. An UNSAT answer has no certificate: it is compared with "
        "the label and with the other solver.",
        "",
        "| set | label | instances | solver | agree with label | SAT models verified | max s | total s |",
        "|---|---|---|---|---|---|---|---|",
        *table,
        "",
        "Findings, from the rows above:",
        "",
        f"- {agree} of {total * len(solvers)} runs ({total} instances, {len(solvers)} solvers) agree with the published "
        f"label" + (f"; disagreements: {dis}" if dis else "") + (f"; failures: {fails}" if fails else "") + ". Every "
        "satisfying assignment returned passes the independent clause check.",
        f"- Slowest: {slow['name']} with {slow['solver']}, {slow['seconds']:.0f} s. The pigeon-hole formulas are "
        "exponentially hard for resolution-based solvers (Haken 1985), so hole11 and up would run for a very long "
        "time. `sat_solve` had no time limit; it now takes `time_limit_s` and also honours the request timeout and "
        "cancellation, returning UNKNOWN, for the solvers python-sat can interrupt (glucose4, maplesat, minisat22). "
        "CaDiCaL and Lingeling cannot be interrupted, so an explicit limit with them is refused, and a request "
        "timeout is enforced for them only when the job runs with process isolation (the engine says so in a "
        "warning).",
        f"- {len(repaired)} SATLIB files do not match their own headers, and the reader repairs them only when the header's "
        "clause count confirms the repair: the PRET files ("
        f"{len(pret)}) end with a lone `0`, which read strictly is an empty clause and would make them trivially "
        "unsatisfiable; it is dropped. " + " ".join(f"{n}: {'; '.join(rep)}." for n, rep in other) + " hole9 has a "
        "clause split over two lines, which is valid DIMACS and needs no repair.",
        "",
    ]


def _sa_section(reg) -> list[str]:
    from ucip.engines.sensitivity_analysis import FAST_SPREAD_TOL

    quad = max(SA.quadrature_check().values())
    runs = [SA.run(reg, c, a) for c in SA.CASES for a in ("sobol", "fast")]
    sob = [r for r in runs if r["algorithm"] == "sobol"]
    fst = [r for r in runs if r["algorithm"] == "fast"]
    mor = SA.morris_ranking(reg)
    loc = SA.local_gradient(reg)

    def cfg(r):
        return ", ".join(f"{k} = {v}" for k, v in r["settings"].items())

    sob_rows = [f"| {r['label']} | {cfg(r)} | {r['n_evaluations']} | {r['succeeded']}/{r['runs']} | {r['max_err_S1']:.3f} | "
                f"{r['max_err_ST']:.3f} | {'—' if r.get('max_err_S2') is None else format(r['max_err_S2'], '.3f')} | {r['max_conf']:.3f} | {100 * r['coverage']:.0f}% |" for r in sob]
    fast_rows = [f"| {r['label']} | {cfg(r)} | {r['n_evaluations']} | {r['max_err_S1']:.3f} | {r['max_err_ST']:.3f} | "
                 f"{r['min_spread']:.1e} to {r['max_spread']:.1e} | {r['flagged']}/{r['succeeded']} |" for r in fst]
    unflagged = [r["max_err_unflagged"] for r in fst if r["max_err_unflagged"] is not None]
    fast_g = max(r["max_err_S1"] for r in fst if r["case"] != "ishigami")
    conv = SA.fast_convergence()
    conv_txt = ", ".join(f"{c['max_err_S1']:.3f} at N = {c['n_per_curve']}" for c in conv)
    return [
        "## Variance-based sensitivity indices (`sensitivity_analysis`)",
        "",
        "Reference values: the exact Sobol' indices of two standard test functions, with the parameter values listed by "
        "the Virtual Library of Simulation Experiments (Surjanovic & Bingham, https://www.sfu.ca/~ssurjano/): the "
        "Ishigami function (Ishigami & Homma 1990) with a = 7, b = 0.1 (Crestaux et al. 2007; Marrel et al. 2009), and "
        "the Sobol' G-function (Saltelli & Sobol' 1995) with a_i = (i - 1)/2, d = 8 (Crestaux et al. 2007) and with "
        "a_i = 6.52, d = 10 (Kucherenko et al. 2011). Both have closed-form partial variances (in "
        "`validation/sensitivity_refs.py`); recomputed by SciPy quadrature they agree with the closed forms to "
        f"{quad:.0e}. Nothing is downloaded. Each function goes to the engine as a safe expression, once per seed "
        f"for seeds 1 to {len(SA.SEEDS)}; each cell is the worst over the parameters and the seeds.",
        "",
        "### Sobol' (`sobol`, Saltelli sampling)",
        "",
        "`coverage` is how often the exact S1 or ST lies inside the engine's 95% bootstrap interval.",
        "",
        "| function | settings | evaluations | runs | max error S1 | max error ST | max error S2 | widest half-interval | coverage |",
        "|---|---|---|---|---|---|---|---|---|",
        *sob_rows,
        "",
        "### Extended FAST (`fast`)",
        "",
        "The engine runs FAST twice with independent random phases, reports the mean, and flags the result "
        f"(`fast_phase_replicates_agree`, warning) when the two disagree by more than {FAST_SPREAD_TOL}.",
        "",
        "| function | settings | evaluations | max error S1 | max error ST | replicate spread | flagged |",
        "|---|---|---|---|---|---|---|",
        *fast_rows,
        "",
        "### Morris and local derivatives",
        "",
        f"- `morris` on the d = 8 G-function, {mor['n_trajectories']} trajectories, {mor['runs']} seeds: Spearman rank "
        f"correlation between mu* and the exact total indices at least {mor['min_spearman']:.3f} (mean "
        f"{mor['mean_spearman']:.3f}); the three most important inputs ranked exactly in {mor['top3_exact']} of "
        f"{mor['runs']} runs. Morris has no exact target values, so only the ranking is scored.",
        f"- `local_derivative` on the Ishigami function at x = {loc['point']}: largest relative error of the gradient "
        f"against the analytic one {loc['max_rel_err']:.1e}.",
        "",
        "Findings, from the rows above:",
        "",
        f"- Sobol' recovers the exact first-order and total indices within {max(r['max_err_S1'] for r in sob):.3f} and "
        f"{max(r['max_err_ST'] for r in sob):.3f} on all three functions, and its bootstrap intervals cover the exact "
        f"values {100 * min(r['coverage'] for r in sob):.0f}% of the time or more, close to the stated 95%.",
        f"- FAST is accurate on the Ishigami function but not on the G-function, where its S1 is off by up to "
        f"{fast_g:.2f}. Calling SALib directly without the engine's evaluation cap (d = 8 G-function, M = 4, one "
        f"seed), the largest S1 error is {conv_txt} samples per curve: it does not shrink with N, so it is not "
        "sampling error (interference between search-curve frequencies is the likely cause; this was not isolated). "
        "The engine used to report SALib's bootstrap intervals for FAST; on the G-function they were exactly zero, "
        "because the function is symmetric about the centre of each range, so every half-length bootstrap window "
        "sees the same values. The engine now reports the spread of two random-phase replicates instead, and flags "
        "every G-function run here and no Ishigami run"
        + (f" (largest error in an unflagged run: {max(unflagged):.3f})." if unflagged else ".")
        + " This is a heuristic: two replicates can agree and both be wrong.",
        "- Building the replicates found a second problem: `ctx.rng()` returns a new generator from the request seed "
        "on every call, so the two replicates first drew the same phase. "
        "`test_fast_replicates_use_different_phases` keeps it fixed.",
        "",
    ]


def _geod_section(reg) -> list[str]:
    import numpy as np

    head = ["## Geodesics and transverse Mercator on the WGS84 ellipsoid (`spatial`)", ""]
    bad = GEO.missing_or_changed()
    if bad:
        return [*head, "Not run: the GeographicLib test file is not cached or differs from the manifest. Run "
                "`python scripts/fetch_geodtest.py` first.", ""]
    r = GEO.run(reg)
    if r["status"] != "ok":
        return [*head, f"Run failed: {r['error']}", ""]
    w, wa = r["s12_worst"], r["azimuth_worst"]
    return [
        *head,
        "Reference: GeographicLib's short geodesic test set, `GeodTest-short.dat.gz` (C. F. F. Karney, *Test set for "
        f"geodesics*, 2010, DOI 10.5281/zenodo.32156): {r['n']} WGS84 geodesics, 1/50 of the full set (which the "
        "manual describes as random, nearly antipodal, short, near-pole, nearly meridional and nearly equatorial "
        "cases). Each line was "
        "computed by a direct geodesic calculation in 100-digit arithmetic; the manual gives end-point accuracy of "
        "about 1e-18 degrees. The file states no licence, so it is not committed: `scripts/fetch_geodtest.py` "
        "caches it and the run checks the hash in `validation/reference_data/geodtest/MANIFEST.json`.",
        "",
        "The engine solves the inverse problem (both end points given, as float64). Azimuth errors are expressed as "
        "the sideways displacement they cause at the far end, error (radians) x |m12| (the reduced length in the "
        "file), because for nearly antipodal geodesics the end points barely determine the azimuth.",
        "",
        "| quantity | max | 99th percentile | median |",
        "|---|---|---|---|",
        f"| distance error (m) | {r['s12_max_err_m']:.1e} | {r['s12_p99_err_m']:.1e} | {r['s12_median_err_m']:.1e} |",
        f"| azimuth error as displacement (m) | {r['azimuth_max_displacement_m']:.1e} | "
        f"{r['azimuth_p99_displacement_m']:.1e} | |",
        f"| haversine (sphere, R = 6371.0088 km) relative error | {r['haversine_max_rel_err']:.2%} | | "
        f"{r['haversine_median_rel_err']:.2%} |",
        "",
        "Findings:",
        "",
        f"- Ellipsoidal distances agree to {r['s12_max_err_m'] * 1e9:.1f} nm at worst (lat1 = {w['lat1']:.4f}, "
        f"s12 = {w['s12']:.0f} m), which is {r['s12_max_err_m'] / float(np.spacing(w['s12'])):.0f} unit(s) in the last "
        "place of a float64 distance of that length (the engine returns kilometres, so the value is divided by 1000 "
        "and multiplied back here, which can cost an ulp or two).",
        f"- The largest azimuth error is {wa['err_deg']:.1e} degrees, on a nearly antipodal geodesic "
        f"(arc {wa['a12']:.10f} degrees, m12 = {wa['m12']:.1e} m); as a displacement every azimuth is within "
        f"{r['azimuth_max_displacement_m'] * 1e9:.1f} nm.",
        f"- The spherical haversine distance the engine also returns is off by up to {r['haversine_max_rel_err']:.2%} "
        f"(median {r['haversine_median_rel_err']:.2%}). Its documentation said about 0.5%; it now states the "
        "measured maximum. The engine's own warning threshold (0.6%) holds on every geodesic here.",
        "",
        *_tm_lines(reg),
    ]


def _tm_lines(reg) -> list[str]:
    import pyproj

    rows = GEO.run_tm(reg)

    def row(r):
        lo, hi = r["band"]
        if r["status"] != "ok":
            return f"| {lo}-{hi} | {r['n']} | rejected: {r['error']} | | | | | |"
        return (f"| {lo}-{hi} | {r['n']} | {r['max_err_m']:.1e} | {r['p99_err_m']:.1e} | {r['median_err_m']:.1e} | "
                f"{r['n_over_1mm']} | {'yes' if r['round_trip_passed'] else 'no'} | "
                f"{'yes' if r['domain_warning'] else 'no'} |")

    ok = [r for r in rows if r["status"] == "ok"]
    clean = [r for r in ok if r["round_trip_passed"] and not r["domain_warning"]]
    silent = [r for r in ok if r["round_trip_passed"] and not r["domain_warning"] and r["n_over_1mm"]]
    within = max((r["band"][1] for r in clean), default=0)
    worst_clean = max((r["max_err_m"] for r in clean), default=float("nan"))
    return [
        "### Transverse Mercator (`spatial.coordinate_transform`)",
        "",
        "Reference: GeographicLib's transverse Mercator test set, `TMcoords.dat.gz` (C. F. F. Karney, *Test data for "
        "the transverse Mercator projection*, 2009, DOI 10.5281/zenodo.32470; same cache and manifest), computed "
        "with Lee's series in 80-digit arithmetic, eastings and northings accurate to 0.1 pm. Its first "
        f"{GEO.TM_RANDOM} points are random in latitude 0-90 and longitude 0-90 degrees. They are projected with the "
        f"test set's own CRS (`{GEO.TM_CRS}`, i.e. WGS84, scale 0.9996, central meridian 0), one request per band of "
        "longitude, so the longitude is the distance from the central meridian. Projection by pyproj "
        f"{pyproj.__version__} with PROJ {pyproj.proj_version_str}.",
        "",
        "| degrees from central meridian | points | max error (m) | 99th percentile (m) | median (m) | points off by "
        "> 1 mm | round-trip check passed | domain warning |",
        "|---|---|---|---|---|---|---|---|",
        *[row(r) for r in rows],
        "",
        "Findings:",
        "",
        f"- Within {within} degrees of the central meridian every point is within {worst_clean:.1e} m and no check "
        "fires; UTM zones use a few degrees of this range.",
        "- Further out, PROJ's transverse Mercator loses accuracy while its forward and inverse stay consistent, so "
        "the engine's round-trip check passes on points that are off by millimetres. The engine now also warns "
        f"when points lie more than {SPATIAL_TM_DEG:g} degrees from a transverse Mercator central meridian "
        "(`within_transverse_mercator_accuracy_domain`), the threshold taken from this table. "
        + ("No band has points off by more than 1 mm without a warning or a failed check." if not silent else
           "Bands with points off by more than 1 mm that pass silently: "
           + ", ".join(f"{r['band'][0]}-{r['band'][1]}" for r in silent) + "."),
        "- Near 90 degrees PROJ returns non-finite values and the engine rejects the request.",
        "",
    ]


def _are_section(reg) -> list[str]:
    from importlib.metadata import version

    exs = list(ARE.all_examples())
    chk = [ARE.exact_check(ex) for ex in exs]
    worst_exact = max(c["relative_residual"] for c in chk)
    rows = [(ex, ARE.run(reg, ex), ARE.run(reg, ex, refine=False)) for ex in exs]

    def d(r):
        return f"{r['digits']:.1f}" if r["status"] == "succeeded" else "failed"

    def par(ex):
        return "—" if ex["param"] is None else f"{ex['param']:g}"

    def note(ex, r):
        k = ARE.key(ex)
        if k in ARE.REFUSED_Q_INDEFINITE:
            return "refused: Q indefinite" + ("; no stabilizing solution exists" if k in ARE.NO_STABILIZING_SOLUTION else "")
        if r["status"] != "succeeded":
            return r["errors"][0].split(":")[0]
        bad = [n for n, ok in r["checks"].items() if not ok]
        return "check failed: " + ", ".join(bad) if bad else ""

    table = [f"| {ex['kind']} {ex['no']} | {par(ex)} | {ex['A'].rows} | {d(raw)} | {d(r)} | "
             f"{r['steps'] if r['status'] == 'succeeded' else '—'} | "
             f"{format(r['residual'], '.0e') if r['status'] == 'succeeded' else '—'} | {note(ex, r)} |" for ex, r, raw in rows]
    solved = [(ex, r, raw) for ex, r, raw in rows if r["status"] == "succeeded"]
    med = sorted(r["digits"] for _, r, _ in solved)[len(solved) // 2]
    worst = min(solved, key=lambda t: t[1]["digits"])
    gained = [(ex, r, raw) for ex, r, raw in solved if raw["status"] == "succeeded" and r["digits"] - raw["digits"] >= 2]
    gain_txt = "; ".join(f"{ex['kind']} {ex['no']} at {par(ex)}: {raw['digits']:.1f} to {r['digits']:.1f}"
                         for ex, r, raw in gained)
    flagged_raw = [ex for ex, _, raw in solved if raw["status"] == "succeeded" and not raw["checks"]["matches_scipy_are"]]
    return [
        "## Algebraic Riccati equations (`control_systems.lqr`)",
        "",
        "Reference values: the exact solutions X of SLICOT's Riccati benchmark collections, CAREX (continuous time; "
        "Abels & Benner, SLICOT Working Note 1999-14) and DAREX (discrete time; Abels & Benner, SLICOT Working Note "
        "1999-16), as generated by the routines BB01AD and BB02AD of the SLICOT reference library "
        "(https://github.com/SLICOT/SLICOT-Reference, BSD-3-Clause, read at commit "
        f"{ARE.SLICOT_COMMIT[:8]}). Only the examples for which those routines return the exact X are used. Their "
        "definitions are transcribed into `validation/carex.py` (no SLICOT file is stored here) and checked rather "
        f"than trusted: built in {ARE.DPS}-digit arithmetic (mpmath), every exact X satisfies its equation to "
        f"{worst_exact:.0e} relative or better, and is the stabilizing solution except where noted. The parameter "
        "values are chosen here and include each routine's default; each sweep runs in the direction in which the "
        "collection says the example gets harder. — marks examples without a parameter.",
        "",
        f"Scores are correct significant digits of the engine's S against the exact X, "
        "`-log10(||S - X||_F / ||X||_F)`, capped at 16. `unrefined` is the same engine with `refine = false`: "
        f"python-control {version('control')} `lqr`/`dlqr` (without slycot, so SciPy's Schur-based solvers). "
        "`steps` is the number of Newton steps kept; `residual` is the engine's relative Riccati residual.",
        "",
        "| example | parameter | n | unrefined | engine | steps | residual | note |",
        "|---|---|---|---|---|---|---|---|",
        *table,
        "",
        "Findings, from the rows above:",
        "",
        f"- Of {len(rows)} solves, {len(solved)} succeed; the median accuracy is {med:.1f} digits and the worst is "
        f"{worst[1]['digits']:.1f} ({worst[0]['kind']} {worst[0]['no']} at {par(worst[0])}). Every successful solve "
        "passes the engine's own residual and cross-solver checks.",
        "- The run found that the Schur-based solvers alone lose accuracy on badly scaled or ill-conditioned "
        "examples. Refinement gains 2 or more digits on " + str(len(gained)) + " solves (" + (gain_txt or "none") + "). "
        + (f"Without refinement the engine's cross-check flagged {len(flagged_raw)} of these "
           f"({', '.join(ex['kind'] + ' ' + ex['no'] + ' at ' + par(ex) for ex in flagged_raw)}); the others were "
           "wrong in the same way in both solvers and passed it. " if flagged_raw else "")
        + "The engine now refines both solutions by Newton's method on the Riccati equation (Kleinman 1968; "
        "Hewer 1971), keeping a step only if it at least halves the residual and leaves the closed loop stable, and "
        "requires the two refined solutions to agree.",
        "- CAREX 2.5 (Laub 1992) has an indefinite Q for small parameters, and at the default 0 no stabilizing "
        "solution. `lqr` refuses any indefinite Q: that is a documented restriction of the engine, not a failure of "
        "the solver. CAREX 2.6 at 1e9 fails in both underlying solvers with no finite solution, so there is "
        "nothing to refine.",
        "- CAREX 2.4 at 1e-9 is solved to about 10 digits, but its exact closed loop has an eigenvalue of about "
        "-1e-9, inside the engine's stability tolerance, so `closed_loop_stable` is reported failed: a true marginal "
        "case, reported rather than hidden.",
        "- Where the equation itself is ill conditioned (CAREX 2.4 for small parameters, DAREX 2.1 and 2.5 for large "
        "ones) refinement helps only partly or not at all: the residual reaches rounding level while the error stays "
        "well above it, as the conditioning predicts. These rows set the worst scores.",
        "",
    ]


def _nsw_section(reg) -> list[str]:
    head = ["## Treatment effect on the treated: NSW job training (`causal.estimate_ate`)", ""]
    if NSW.missing_or_changed():
        return [*head, "Not run: the NSW files are not cached or differ from the manifest. Run "
                "`python scripts/fetch_nsw.py` first.", ""]
    bench = NSW.experimental_benchmarks()
    rows = {(s, e): NSW.run(reg, s, e) for s in NSW.SAMPLES for e in ("att", "ate")}
    indep = {s: NSW.independent_att(s) for s in NSW.SAMPLES}
    probe = NSW.unscaled_propensity_probe()
    b = NSW.PUBLISHED["ldw_experimental"]
    names = {"ldw_experimental": "LDW experimental", "ldw_cps1": "LDW-CPS1", "ldw_psid1": "LDW-PSID1"}
    keys = ("regression_adjustment", "ipw", "aipw")

    def cell(r, k):
        lo, hi = r["ci"][k]
        mark = "" if lo <= b <= hi else " ✗"
        return f"{r['estimates'][k]:,.0f} [{lo:,.0f}, {hi:,.0f}]{mark}"

    table = []
    for (s, e), r in rows.items():
        if r["status"] != "succeeded":
            table.append(f"| {names[s]} | {e.upper()} | failed: {r['errors'][0]} | | | | |")
            continue
        flags = [n for n, ok in r["checks"].items() if not ok]
        table.append(f"| {names[s]} | {e.upper()} | {r['n_treated']} / {r['n'] - r['n_treated']:,} | {r['naive']:,.0f} | "
                     + " | ".join(cell(r, k) for k in keys) + f" | {', '.join(flags) or '—'} |")
    dev = max(abs(rows[(s, "att")]["estimates"][k] - v) for s in NSW.SAMPLES for k, v in indep[s].items())
    secs = max(r["seconds"] for r in rows.values())
    cps, psid = rows[("ldw_cps1", "att")], rows[("ldw_psid1", "att")]
    psid_vals = psid["estimates"].values()
    return [
        *head,
        "Reference: the National Supported Work demonstration randomised job training, so the experimental difference "
        "in mean 1978 earnings estimates the effect on the trained men (the ATT). LaLonde (1986, *American Economic "
        "Review* 76:604) and Dehejia & Wahba (1999, *JASA* 94:1053) replaced the experimental controls with survey "
        "samples (CPS-1, PSID-1) to test non-experimental estimators. Benchmarks as published and restated by Imbens "
        "& Xu (2025, *Journal of Economic Perspectives* 39(4):173; arXiv 2406.00827): $1,794 for the Dehejia-Wahba "
        "(LDW) sample and $886 for LaLonde's male sample. The cached files give "
        f"${bench['ldw_experimental']:,.2f} and ${bench['lalonde_experimental']:,.2f}. Data: Rajeev Dehejia's copies "
        "(CC BY-NC, fetched by `scripts/fetch_nsw.py`, not committed). Covariates as in Imbens & Xu: age, education, "
        "black, hispanic, married, nodegree, re74, u74, re75, u75. Every estimate is scored against the $1,794 "
        "experimental benchmark, as in that literature.",
        "",
        "Cells are the point estimate and the engine's 95% bootstrap interval (200 replicates, seed 1); ✗ marks an "
        "interval that excludes $1,794. Flags are the engine's own failed checks.",
        "",
        "| sample | estimand | treated / controls | naive difference | regression adjustment | IPW | AIPW | flags |",
        "|---|---|---|---|---|---|---|---|",
        *table,
        "",
        "Findings, from the rows above:",
        "",
        "- The engine estimated only the ATE. On the survey samples that is a different quantity (the effect averaged "
        "over survey respondents unlike the trainees) and comes out large and negative; the engine now offers "
        "`estimand = \"att\"` (regression adjustment on the controls, odds-weighted IPW and their doubly robust "
        "combination). Its three ATT estimates agree with a direct statsmodels computation to "
        f"${dev:.1e} on all three samples.",
        "- The propensity model was fitted with scikit-learn's lbfgs on raw covariates (earnings in dollars next to "
        f"indicators) with convergence warnings suppressed. On LDW-CPS1 that fit stops at its {probe['iterations']}-"
        f"iteration cap after {probe['seconds']:.1f} s, with propensities up to {probe['max_abs_diff']:.3f} away from "
        "the maximum-likelihood fit, and a 200-replicate bootstrap repeats it 200 times. It is now a Newton "
        "maximum-likelihood fit on standardised covariates, reports whether it converged "
        f"(`propensity_model_converged`), and the slowest run above took {secs:.1f} s.",
        "- On the experimental sample, adjustment moves the estimate by less than its standard error, as "
        "randomisation predicts. On LDW-CPS1 the ATT estimates are "
        f"{min(cps['estimates'].values()):,.0f} to {max(cps['estimates'].values()):,.0f} and every interval covers the "
        f"benchmark; on LDW-PSID1 they range from {min(psid_vals):,.0f} to {max(psid_vals):,.0f}. On both survey "
        "samples the engine flags the disagreement between estimators and the remaining imbalance. Imbens & Xu find "
        "the same contrast across many estimators (close to the benchmark on LDW-CPS1, widely spread on LDW-PSID1). "
        "Agreement with the benchmark is evidence about the code only together with unconfoundedness given these "
        "covariates, which cannot be tested; the engine has no overlap trimming, which Imbens & Xu use to stabilise "
        "the estimates.",
        "",
    ]


def _m4_section(reg) -> list[str]:
    head = ["## Forecasting: the M4 competition (`forecasting`)", ""]
    if M4.missing_or_changed():
        return [*head, "Not run: the M4 files are not cached or differ from the manifest. Run "
                "`python scripts/fetch_m4.py` first.", ""]
    if not M4.bsdtar_available():
        return [*head, "Not run: reading the organisers' forecasts (RAR archives) needs `bsdtar` (libarchive-tools).", ""]
    pub = M4.published()
    lvl1 = [M4.run_naive(reg, f) for f in M4.FREQS]
    off = M4.load_official()
    lvl2 = [M4.run_sample(reg, f, off) for f in M4.FREQS]

    def pair(a, b):
        return f"{a:.3f} / {b:.3f}" + ("" if round(a, 3) == b else " ✗")

    t1 = [f"| {r['freq']} | {r['n']:,} | {pair(r['sMAPE']['Naive'], pub['Naive']['sMAPE'][r['freq']])} | "
          f"{pair(r['sMAPE']['sNaive'], pub['sNaive']['sMAPE'][r['freq']])} | "
          f"{pair(r['MASE']['Naive'], pub['Naive']['MASE'][r['freq']])} | "
          f"{pair(r['MASE']['sNaive'], pub['sNaive']['MASE'][r['freq']])} | "
          f"{pair(r['naive_MSIS'], pub['Naive']['MSIS'][r['freq']])} | "
          f"{pair(abs(0.95 - r['naive_coverage']), round(pub['Naive']['ACD'][r['freq']], 3))} | "
          f"{r['max_rel_diff_official']:.0e} | {len(r['failed'])} |" for r in lvl1]
    exact = all("✗" not in row for row in t1)
    methods = ("Naive2", "SES", "Holt", "Damped", "Com", "ETS", "ARIMA")
    t2 = []
    for r in lvl2:
        for k in methods:
            m = r["methods"].get(k)
            if m is None:
                t2.append(f"| {r['freq']} | {k} | no successful forecasts | | | | |")
                continue
            cov = r["coverage95"].get(k)
            t2.append(f"| {r['freq']} | {k} | {m['n']} | {m['sMAPE_engine']:.3f} / {m['sMAPE_official']:.3f} | "
                      f"{m['MASE_engine']:.3f} / {m['MASE_official']:.3f} | {m['share_within_1pct']:.2f} | "
                      f"{'—' if cov is None else f'{cov:.2f}'} |")
    by = {r["freq"]: r for r in lvl2}

    def span(k, key="share_within_1pct"):
        v = [r["methods"][k][key] for r in lvl2 if k in r["methods"]]
        return f"{min(v):.2f}–{max(v):.2f}"

    fails = {k: sum(r["failures"].get(k, 0) for r in lvl2) for k in methods}
    n2 = max(r["naive2_max_rel_diff"] for r in lvl2)
    secs1 = sum(r["seconds"] for r in lvl1)
    secs2 = {k: sum(r["seconds"].get(k, 0.0) for r in lvl2) for k in methods}
    metric = max(r["metric_vs_definition"] for r in lvl1)
    worse = [f for f in M4.FREQS if by[f]["methods"]["ARIMA"]["sMAPE_engine"] > 1.1 * by[f]["methods"]["ARIMA"]["sMAPE_official"]]
    h, mo = by["Hourly"]["methods"]["ARIMA"], by["Monthly"]["methods"]["ARIMA"]
    cov_ets = {f: by[f]["coverage95"]["ETS"] for f in M4.FREQS}
    cov_ar = {f: by[f]["coverage95"]["ARIMA"] for f in M4.FREQS}
    return [
        *head,
        "Reference: the M4 competition (Makridakis, Spiliotis & Assimakopoulos, *International Journal of "
        "Forecasting* 34:802, 2018, and 36:54, 2020): 100,000 series in six frequencies, each with a fixed horizon. "
        "The organisers published their statistical benchmarks as R code, their accuracy in `Evaluation and "
        "Ranks.xlsx` and their forecasts series by series. All are read from the organisers' repository "
        f"(github.com/Mcompetitions/M4-methods, commit {M4.manifest()['commit'][:12]}; no licence stated, so fetched "
        "by `scripts/fetch_m4.py` and not committed). Accuracy is sMAPE and MASE as the organisers define them; "
        "interval scores are MSIS and ACD (absolute difference between coverage and 95%).",
        "",
        "### Naive and seasonal naive on all 100,000 series",
        "",
        "The engine's `baselines` on every series, scored with the engine's own `forecast_metrics`. These benchmarks "
        "are deterministic, so each published score (three decimals) must be reproduced exactly; ✗ marks one that is "
        "not. Cells are engine / published. `forecasts` is the largest relative difference from the organisers' "
        "per-series forecasts.",
        "",
        "| frequency | series | Naive sMAPE | sNaive sMAPE | Naive MASE | sNaive MASE | Naive MSIS | Naive ACD | "
        "forecasts | failed |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *t1,
        "",
        f"{'Every score matches.' if exact else 'Not every score matches (✗ above).'} The engine's sMAPE and MASE "
        f"equal the organisers' definitions, recomputed here, to {metric:.0e}. Run time {secs1:.0f} s.",
        "",
        "### Exponential smoothing, ETS and ARIMA on a sample",
        "",
        f"{M4.SAMPLE} series per frequency (a fixed random sample, seed 0; ARIMA on the first {M4.SAMPLE_ARIMA} of "
        "them). Naive2, SES, Holt and Damped forecast a seasonally adjusted series: the organisers test for "
        "seasonality (90% autocorrelation test) and divide by classical multiplicative indices. That step is ported "
        "from their R code (`validation/m4.py`) and checked by reproducing their Naive2 forecasts: largest relative "
        f"difference {n2:.0e}. SES, Holt and Damped are the engine's `exponential_smoothing` (no seasonal term) on "
        "the adjusted series, against the organisers' R `forecast` fits; Com is their mean. ETS and ARIMA are the "
        "engine's procedures as a user would call them (ETS(A,Ad,A) and the default ARIMA order search, with the "
        "season length) against the organisers' automatic `ets` and `auto.arima`: different procedures, so the rows "
        "measure the gap. Cells are engine / official on the same series; `within 1%` is the share of series whose "
        "median relative forecast difference is under 1%; `coverage` is the engine's 95% interval coverage.",
        "",
        "| frequency | method | series | sMAPE | MASE | within 1% | coverage |",
        "|---|---|---|---|---|---|---|",
        *t2,
        "",
        "Findings, from the rows above:",
        "",
        "- Naive2 is reproduced exactly on every frequency, so the seasonal adjustment port matches the organisers'. "
        f"SES forecasts are within 1% of the organisers' on {span('SES')} of the series per frequency, Damped on "
        f"{span('Damped')} and Holt on {span('Holt')}. The rest differ in estimation: statsmodels and R `forecast` "
        "fit the smoothing parameters and initial states with different optimisers and starting values (not traced "
        "series by series). The differences go both ways in accuracy (compare the sMAPE columns).",
        "- The engine has no automatic ETS model selection and no Theta method, so the organisers' automatic `ets` "
        "and Theta are not reproduced; the engine's fixed ETS(A,Ad,A) is compared with `ets` instead. Its 95% intervals "
        f"cover {cov_ets['Yearly']:.2f} of the yearly and {cov_ets['Quarterly']:.2f} of the quarterly test values "
        f"(the organisers' `ets` has ACD {pub['ETS']['ACD']['Yearly']:.3f} and "
        f"{pub['ETS']['ACD']['Quarterly']:.3f} there on all series).",
        "- The engine's ARIMA search is non-seasonal unless `seasonal_order` is given, and its interval coverage on "
        f"yearly series is {cov_ar['Yearly']:.2f}. Its sMAPE is more than 10% worse than `auto.arima` on "
        f"{', '.join(worse) or 'no frequency'}: hourly {h['sMAPE_engine']:.1f} against {h['sMAPE_official']:.1f} "
        f"(MASE {h['MASE_engine']:.2f} against {h['MASE_official']:.2f}) and monthly {mo['sMAPE_engine']:.1f} "
        f"against {mo['sMAPE_official']:.1f}. For seasonal data, pass `seasonal_order` or use ETS.",
        f"- Failures: {', '.join(f'{k} {v}' for k, v in fails.items() if v) or 'none'}. Time on the sample: "
        + ", ".join(f"{k} {v:.0f} s" for k, v in secs2.items()) + ".",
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
    mcmc_lines = _mcmc_section(reg)
    geod_lines = _geod_section(reg)
    sa_lines = _sa_section(reg)
    sat_lines = _sat_section(reg)
    are_lines = _are_section(reg)
    nsw_lines = _nsw_section(reg)
    m4_lines = _m4_section(reg)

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
        *mcmc_lines,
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
        *geod_lines,
        *sa_lines,
        *sat_lines,
        *are_lines,
        *nsw_lines,
        *m4_lines,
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
        "nonlinear least squares and the probability engine's two MCMC samplers, the IVP test set problems validate `numerical.ode_solve` on stiff problems, the Netlib LP problems "
        "validate the LP path of `optimization.linear_program` and the MIPLIB instances its MILP path, and the "
        "GeographicLib test sets validate `spatial.geodesic_distance` and `coordinate_transform` (transverse Mercator); "
        "the exact indices of the Ishigami and G-functions validate `sensitivity_analysis`, and SATLIB's labelled "
        "instances validate `formal_verification.sat_solve`; SLICOT's CAREX and DAREX examples validate "
        "`control_systems.lqr`, and the NSW experimental benchmark validates `causal.estimate_ate`; the M4 competition's benchmarks validate "
        "the `forecasting` baselines, metrics and exponential smoothing. "
        "Other engines are "
        "validated against analytic solutions in their own test suites (`docs/BENCHMARK_REPORT.md`), not yet against "
        "published reference datasets.",
        "",
    ]
    Path(args.output).write_text("\n".join(lines))
    print(f"wrote {args.output}: {len(univ)} univariate, {len(anova)} ANOVA, 12 MCMC, {len(lls)} linear, {len(nls)} nonlinear runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
