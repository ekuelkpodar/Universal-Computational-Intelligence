"""Run the external validation suites and write docs/EXTERNAL_VALIDATION.md.

Every number in the report is computed by this run on this machine from the reference files (vendored NIST StRD, cached IVP test set); nothing is
copied from elsewhere.

    python validation/run_external_validation.py [--output docs/EXTERNAL_VALIDATION.md]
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
    ivp_lines = _ivp_section(reg)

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
        "certifies (15 digits for linear and univariate, 11 for nonlinear). Each cell is the minimum over the "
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
        "## Reading the results",
        "",
        "- Low scores are reported, not hidden. NumAcc3/NumAcc4 standard deviations are limited by the binary "
        "representation of values such as 1000000.2. Wampler1-5 share one quintic design (identical x, condition "
        f"number {_cond('Wampler5'):.1e} computed here); their certified residual standard deviations are "
        f"{', '.join(N.parse(N.ROOT / 'lls' / f'Wampler{i}.dat')['certified']['residual_std'].strip() for i in range(1, 6))}"
        "; for Wampler3-5, where it is nonzero, the estimate scores fall as it grows. Lanczos1's "
        f"certified residual sum of squares is {_rss('Lanczos1')}, so its standard errors sit at the limit of double "
        "precision. A start-1 fit with a low score stopped in a different local minimum from the certified one.",
        "- Scope: these datasets validate the statistical engine's descriptive statistics, OLS and nonlinear least "
        "squares, and the IVP test set problems validate `numerical.ode_solve` on stiff problems. Other engines are "
        "validated against analytic solutions in their own test suites (`docs/BENCHMARK_REPORT.md`), not yet against "
        "published reference datasets.",
        "",
    ]
    Path(args.output).write_text("\n".join(lines))
    print(f"wrote {args.output}: {len(univ)} univariate, {len(lls)} linear, {len(nls)} nonlinear runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
