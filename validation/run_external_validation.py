"""Run the external validation suites and write docs/EXTERNAL_VALIDATION.md.

Every number in the report is computed by this run on this machine from the vendored reference files; nothing is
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
        "squares only. Other engines are validated against analytic solutions in their own test suites "
        "(`docs/BENCHMARK_REPORT.md`), not yet against published reference datasets.",
        "",
    ]
    Path(args.output).write_text("\n".join(lines))
    print(f"wrote {args.output}: {len(univ)} univariate, {len(lls)} linear, {len(nls)} nonlinear runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
