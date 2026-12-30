"""External validation of numerical.ode_solve against the IVP test set reference solutions.

The problem files are not in the repository (research-only licence); run ``python scripts/fetch_ivp_testset.py`` to
cache them. Tests that need them skip when the cache is absent; the translator tests use small Fortran snippets written
for this file. Floors sit about half a digit below what the suite measured (docs/EXTERNAL_VALIDATION.md).
"""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "validation" / "ivp_testset.py"
_spec = importlib.util.spec_from_file_location("ivp_testset", _PATH)
I = importlib.util.module_from_spec(_spec)  # noqa: E741
sys.modules["ivp_testset"] = I
_spec.loader.exec_module(I)

FETCHED = I.missing_or_changed() == {} if (I.ROOT / "MANIFEST.json").exists() else False
needs_files = pytest.mark.skipif(not FETCHED, reason="IVP test set files not cached: python scripts/fetch_ivp_testset.py")


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


SNIPPET = """\
c     a comment line
      subroutine prob(fullnm,problm,type,neqn,ndisc,t,numjac,mljac,mujac,
     +                nummas,mlmas,mumas,ind)
      neqn   = 2
      ndisc  = 0
      t(0)   = 0d0
      t(1)   = 2.5D-1
      return
      end
      subroutine init(neqn,t,y,yprime,consis)
      integer i
      do 10 i=1,neqn
         y(i) = 0d0
   10 continue
      y(2) = .5d0
      return
      end
      subroutine feval(neqn,t,y,yprime,f,ierr,rpar,ipar)
      double precision k1, r(2)
      parameter (k1=1.5d1, k2=-2d0)
      r(1) = k1*y(1)
      r(2) = k2*y(2)**2
      f(1) = -r(1)+
     +       r(2)
      f(2) = -f(1) + 1.D0
      return
      end
      subroutine solut(neqn,t,y)
      y(1) = 0.1d+01
      y(2) = -0.25D-02
      return
      end
"""


def test_translator_on_snippet(tmp_path):
    f = tmp_path / "toy.f"
    f.write_text(SNIPPET)
    p = I.parse(f)
    assert (p.neqn, p.t0, p.tend, p.y0, p.reference) == (2, 0.0, 0.25, [0.0, 0.5], [1.0, -0.0025])
    assert p.rhs[0] == "-((15.0)*y1)+((-2.0)*y2**2)"
    assert p.rhs[1] == "-(-((15.0)*y1)+((-2.0)*y2**2))+1.0"


@pytest.mark.parametrize("stmt", ["      do 10 i=1,neqn", "      if (y(1).gt.0) f(1)=0d0", "      call foo(y)",
                                  "      f(1) = y(i+1)", "      f(1) = 1/2*y(1)", "      f(1) = q*y(1)"])
def test_translator_refuses_unsupported(tmp_path, stmt):
    text = SNIPPET.replace("      f(2) = -f(1) + 1.D0\n", f"{stmt}\n      f(2) = 0d0\n")
    f = tmp_path / "bad.f"
    f.write_text(text)
    with pytest.raises(I.UnsupportedFortran):
        I.parse(f)


def test_scd_definitions():
    s = I.scd([1.0 + 1e-6, 2e-9], [1.0, 1e-9], rtol=1e-6, atol=1e-8)
    assert s["rel_components_excluded"] == [2]
    assert s["scd_rel"] == pytest.approx(6.0, abs=1e-6)
    assert s["scd_abs"] == pytest.approx(6.0, abs=1e-6)
    assert s["tolerance_ratio"] == pytest.approx(1e-6 / (1e-8 + 1e-6), rel=1e-6)


def test_manifest_records_licence_and_hashes():
    man = json.loads((I.ROOT / "MANIFEST.json").read_text())
    assert "research purposes" in man["license"] and "Not stored in this repository" in man["license"]
    assert sorted(man["files"]) == sorted(f"{n}.f" for n in I.PROBLEMS)
    assert all(len(m["sha256"]) == 64 and m["url"].startswith("https://") for m in man["files"].values())
    tracked = [p for p in I.ROOT.rglob("*.f")]
    assert all(p.parent.name == "cache" for p in tracked)


# Radau at rtol = atol = 1e-8; measured: hires 7.06, rober 4.95 (abs 9.62), orego 9.80, vdpol 10.54, pollu 7.63.
FLOORS = {"hires": ("scd_rel", 6.5), "rober": ("scd_abs", 9.0), "orego": ("scd_rel", 9.3), "vdpol": ("scd_rel", 10.0),
          "pollu": ("scd_rel", 7.1)}


@needs_files
@pytest.mark.parametrize("name", sorted(FLOORS))
def test_radau_matches_reference(registry, name):
    r = I.run(registry, I.parse(I.CACHE / f"{name}.f"), "Radau", 1e-8, 1e-8)
    key, floor = FLOORS[name]
    assert r["status"] == "ok" and r[key] >= floor, r
    assert r["tolerance_ratio"] <= 1.0, r


@needs_files
def test_e5_is_a_documented_failure(registry):
    """E5's ~1e-22 components are not resolved by scipy's solvers; keep that visible rather than tuned away."""
    r = I.run(registry, I.parse(I.CACHE / "e5.f"), "Radau", 1e-8, 1e-24)
    assert r["status"] == "ok" and r["tolerance_ratio"] > 1.0


@needs_files
def test_global_error_check_flags_rober_at_loose_tolerance(run):
    p = I.parse(I.CACHE / "rober.f")
    names = [f"y{i}" for i in range(1, p.neqn + 1)]
    res = run("numerical", "ode_solve", equations=dict(zip(names, p.rhs, strict=True)),
              initial_conditions=dict(zip(names, p.y0, strict=True)), t_span=[p.t0, p.tend], method="BDF", rtol=1e-6,
              atol=1e-6, n_points=2, global_error_check=True)
    checks = {c["name"]: c["passed"] for c in res.validation.checks}
    assert checks["solver_success"]
    # Whether BDF at 1e-6 diverges on ROBER depends on the floating-point platform: locally y1 ends 3.3e7 off
    # (the check flags it), on a GitHub runner with the same package versions it stayed accurate. What must hold
    # on every platform is that the check's verdict matches the true error against the published reference.
    end = [float(res.outputs["y"][v][-1]) for v in names]
    true_ratio = I.scd(end, p.reference, 1e-6, 1e-6)["tolerance_ratio"]
    if true_ratio > 1e3:
        assert checks["global_error_within_tolerance"] is False, true_ratio
    elif true_ratio < 10:
        assert checks["global_error_within_tolerance"] is True, true_ratio


@needs_files
def test_lsoda_failure_on_pollu_is_reported_not_raised(registry):
    # scipy's LSODA stops with "Unexpected istate" here and returns an empty y; the engine used to raise IndexError.
    r = I.run(registry, I.parse(I.CACHE / "pollu.f"), "LSODA", 1e-6, 1e-6)
    assert r["status"] == "failed" and "IndexError" not in str(r["error"]), r
