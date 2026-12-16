"""External validation against NIST StRD certified values (see docs/EXTERNAL_VALIDATION.md).

Floors sit about one digit below what this suite measured, to absorb BLAS/LAPACK and library-version differences;
a regression larger than that fails. They are floors on agreement with the certified values, not claims of exactness.
"""

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "validation" / "nist_strd.py"
_spec = importlib.util.spec_from_file_location("nist_strd", _PATH)
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_reference_files_match_manifest():
    assert N.verify_manifest() == {}
    assert len(N.datasets("lls")) == 11 and len(N.datasets("nls")) == 27 and len(N.datasets("univ")) == 9
    assert len(N.datasets("anova")) == 11 and len(N.datasets("mcmc")) == 6


@pytest.mark.parametrize("path", N.datasets("univ"), ids=lambda p: p.stem)
def test_univariate(registry, path):
    r = N.run_univ(registry, N.parse(path))
    assert r["lre_mean"] >= 14
    floor = {"NumAcc3": 8.5, "NumAcc4": 7.3}.get(path.stem, 12)
    assert r["lre_std"] >= floor, r


LLS_FLOOR = {"Filip": 7, "Wampler4": 6.5, "Wampler5": 4.5, "Wampler3": 8.4, "Wampler1": 9}


@pytest.mark.parametrize("path", N.datasets("lls"), ids=lambda p: p.stem)
def test_linear_least_squares(registry, path):
    r = N.run_lls(registry, N.parse(path))
    assert r["status"] == "ok", r
    assert r["lre_estimates"] >= LLS_FLOOR.get(path.stem, 10), r
    assert r["lre_std_errors"] >= (6.8 if path.stem == "Filip" else 8.8), r
    assert r["lre_residual_std"] >= (7.7 if path.stem == "Filip" else 8.8), r


# Start 1 of BoxBOD stops in another local minimum; every other start reaches the certified solution.
NLS_KNOWN_LOCAL_MINIMUM = {("BoxBOD", 1)}


@pytest.mark.parametrize("path", N.datasets("nls"), ids=lambda p: p.stem)
def test_nonlinear_least_squares(registry, path):
    ds = N.parse(path)
    for start in (0, 1):
        r = N.run_nls(registry, ds, start)
        assert r["status"] == "ok", r
        if (path.stem, start + 1) in NLS_KNOWN_LOCAL_MINIMUM:
            continue
        assert r["lre_estimates"] >= 5.4, r
        assert r["lre_rss"] >= (1.6 if path.stem == "Lanczos1" else 9), r
        assert r["lre_std_errors"] >= (1.9 if path.stem == "Lanczos1" else 6.3), r


ANOVA_FLOOR = {"SmLs07": 3, "SmLs08": 2.9, "SmLs09": 2.9, "SiRstv": 12, "AtmWtAg": 9.2}


@pytest.mark.parametrize("path", N.datasets("anova"), ids=lambda p: p.stem)
def test_one_way_anova(registry, path):
    ds = N.parse(path)
    r = N.run_anova(registry, ds)
    assert r["status"] == "ok" and r["df_match"], r
    floor = ANOVA_FLOOR.get(path.stem, 14 if path.stem in {"SmLs01", "SmLs02", "SmLs03"} else 8.9)
    assert r["lre_min"] >= floor, r
    # The float64 rounding of the inputs bounds every double-precision result; stay within half a digit of it.
    assert r["lre_min"] >= N.anova_float64_bound(ds)["min"] - 0.5, r


@pytest.mark.parametrize("algorithm", sorted(N.MCMC_SETTINGS))
@pytest.mark.parametrize("path", N.datasets("mcmc"), ids=lambda p: p.stem)
def test_mcmc_posterior(registry, path, algorithm):
    """Measured: every certified mean, SD and 2.5/50/97.5% quantile within 0.13 posterior SDs (seed 1)."""
    r = N.run_mcmc(registry, N.parse(path), algorithm)
    assert r["status"] == "ok", r
    assert r["max_abs_error_sd"] <= 0.25, r
    for p in ("mu", "sigma"):
        assert abs(r[p]["z_mean"]) <= 4, r
        assert r[p]["split_rhat"] < 1.02 and r[p]["ess"] > 1000, r


def test_ess_and_rhat_do_not_depend_on_location():
    """mcmc06-like draws (location 1e13, spread 0.03) in a transposed array lost the ESS to rounding before."""
    from ucip.engines.probability import ess, split_rhat

    rng = np.random.default_rng(0)
    z = 0.2 + 0.034 * rng.standard_normal((2400, 32))
    for chains in (z.T, (1e13 + z).T):  # .T: non-contiguous, as the emcee path builds it; 1e13 + 0.2 as in mcmc06
        assert ess(chains) == pytest.approx(ess(np.ascontiguousarray(z.T)), rel=0.01)
        assert split_rhat(chains) == pytest.approx(split_rhat(np.ascontiguousarray(z.T)), abs=1e-3)


def test_nonlinear_model_text_is_parsed_not_evaluated():
    ds = N.parse(N.ROOT / "nls" / "Roszman1.dat")
    assert N.translate_model(ds["model_text"]) == ("identity", "b1 - b2*x - atan(b3/(x-b4))/pi")
    assert N.translate_model(N.parse(N.ROOT / "nls" / "Nelson.dat")["model_text"])[0] == "log"


def test_manifest_holds_only_hashes_of_vendored_files():
    """The secret scan skips this manifest because of its hex hashes; pin its structure so nothing else hides there."""
    import json
    import re

    man = json.loads((N.ROOT / "MANIFEST.json").read_text())
    assert set(man) == {"source", "license", "fetched", "files"}
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", man["fetched"])
    on_disk = {str(p.relative_to(N.ROOT)) for p in N.ROOT.rglob("*.dat")}
    assert set(man["files"]) == on_disk
    for meta in man["files"].values():
        assert set(meta) == {"url", "sha256", "bytes"}
        assert meta["url"].startswith("https://www.itl.nist.gov/div898/strd/")
        assert re.fullmatch(r"[0-9a-f]{64}", meta["sha256"])
