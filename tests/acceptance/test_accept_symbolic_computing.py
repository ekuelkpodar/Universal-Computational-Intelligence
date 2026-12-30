"""Acceptance tests for symbolic computing: domain restrictions, singularities and extraneous roots, each cross-checked
symbolically (SymPy, independently of the engine call) and numerically (math / SciPy)."""

import math

import numpy as np
import pytest
import sympy as sp
from scipy import integrate

E = "symbolic_computing"
x = sp.Symbol("x", real=True)


def _real_root_candidates(poly_coeffs):
    return sorted(float(r.real) for r in np.roots(poly_coeffs) if abs(r.imag) < 1e-12)


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="squaring sqrt(x+2)=x gives x^2-x-2=0 (roots -1, 2, numpy.roots); only roots that satisfy "
                                  "the original equation numerically are genuine")
def test_extraneous_root_of_squared_radical_is_rejected(run):
    candidates = _real_root_candidates([1, -1, -2])
    assert candidates == pytest.approx([-1.0, 2.0])
    genuine = [c for c in candidates if abs(math.sqrt(c + 2) - c) < 1e-12]
    assert genuine == pytest.approx([2.0])
    for domain in ("real", "complex"):
        r = run(E, "solve", equations=["sqrt(x + 2) = x"], variables=["x"], domain=domain)
        assert r.outputs["finite"] and [float(v) for v in r.outputs["numeric"]] == pytest.approx(genuine)
        assert {c["name"]: c["passed"] for c in r.validation.checks}["solutions_satisfy_equation"] is True


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="x(x-1)=2 gives candidates -1, 2 (numpy.roots); only x=2 lies in the real domain of "
                                  "log(x) + log(x-1) and satisfies it numerically with math.log")
def test_log_equation_real_domain_excludes_extraneous_root(run):
    genuine = []
    for c in _real_root_candidates([1, -1, -2]):
        if c > 1 and abs(math.log(c) + math.log(c - 1) - math.log(2)) < 1e-12:
            genuine.append(c)
    assert genuine == pytest.approx([2.0])
    r = run(E, "solve", equations=["log(x) + log(x - 1) = log(2)"], variables=["x"], domain="real")
    assert [float(v) for v in r.outputs["numeric"]] == pytest.approx(genuine)


@pytest.mark.acceptance(engine=E, kind="edge",
                        reference="poles and removable singularities excluded from solution sets; substitution at 0/0 "
                                  "gives nan while the limit is finite; extraneous log root excluded and reported")
def test_singular_points_are_excluded_and_flagged(run):
    # x = 1 is the only root of the cleared equation x = 1, but it is a pole of both sides -> no solution
    pole = run(E, "solve", equations=["x/(x - 1) = 1/(x - 1)"], variables=["x"], domain="real").outputs
    assert pole["solution_set"] == "EmptySet"
    # (x^2-1)/(x-1) = 2 -> cleared x + 1 = 2 -> x = 1, a removable singularity of the lhs -> no solution
    rem = run(E, "solve", equations=["(x^2 - 1)/(x - 1) = 2"], variables=["x"], domain="real").outputs
    assert rem["solution_set"] == "EmptySet"
    sub = run(E, "substitute", expression="(x^2 - 1)/(x - 1)", substitutions={"x": "1"}).outputs
    assert sub["result"] == "nan"
    lim = run(E, "limit", expression="(x^2 - 1)/(x - 1)", point="1").outputs
    f = lambda t: (t * t - 1) / (t - 1)  # noqa: E731
    assert lim["result"] == "2" and f(1 + 1e-7) == pytest.approx(2, abs=1e-6) and f(1 - 1e-7) == pytest.approx(2, abs=1e-6)
    # pole of 1/x: one-sided limits +oo / -oo (numeric signs agree); the two-sided limit does not exist
    plus = run(E, "limit", expression="1/x", direction="+").outputs
    minus = run(E, "limit", expression="1/x", direction="-").outputs
    both = run(E, "limit", expression="1/x").outputs
    assert (plus["result"], minus["result"]) == ("oo", "-oo") and 1 / 1e-12 > 0 > 1 / -1e-12
    assert both["exists"] is False and both["infinite"] is True
    # the extraneous root of the log equation is excluded and reported; the remaining root satisfies the equation
    r = run(E, "solve", equations=["log(x) + log(x - 1) = log(2)"], variables=["x"], domain="real")
    assert r.outputs["excluded_outside_real_domain"] == ["-1"] and any("excluded -1" in w for w in r.warnings)
    assert {c["name"]: c["passed"] for c in r.validation.checks}["solutions_satisfy_equation"] is True


@pytest.mark.acceptance(engine=E, kind="reference",
                        reference="improper integrals vs scipy.integrate.quad and the naive FTC value; Laurent series of "
                                  "1/sin(x) vs direct numeric evaluation (truncation error O(x^5))")
def test_integrals_through_singularities_and_laurent_series(run):
    # integrable endpoint singularity: int_0^1 x^(-1/2) dx = 2
    r = run(E, "integrate", expression="1/sqrt(x)", lower="0", upper="1").outputs
    q, _ = integrate.quad(lambda t: t ** -0.5, 0, 1)
    assert r["found"] and r["numeric"] == pytest.approx(q, rel=1e-8) and r["numeric"] == pytest.approx(2.0, abs=1e-12)
    # interior non-integrable singularity: naive FTC gives [-1/x]_{-1}^{1} = -2, but the integral diverges
    naive = float((-1 / x).subs(x, 1) - (-1 / x).subs(x, -1))
    assert naive == -2.0
    dr = run(E, "integrate", expression="1/x^2", lower="-1", upper="1")
    d = dr.outputs
    assert d["result"] == "oo" and d["convergence"] == "divergent" and d["found"] is False and "numeric" not in d
    assert any("diverges" in w for w in dr.warnings)
    grow = [integrate.quad(lambda t: t ** -2, eps, 1)[0] for eps in (1e-2, 1e-3, 1e-4)]
    assert grow == pytest.approx([1 / e - 1 for e in (1e-2, 1e-3, 1e-4)], rel=1e-6)  # unbounded as eps -> 0
    # 1/x on [-1, 1]: no finite value may be reported (the principal value 0 is not the improper integral)
    pvr = run(E, "integrate", expression="1/x", lower="-1", upper="1")
    pv = pvr.outputs
    assert pv["result"] in ("nan", "zoo", "oo", "-oo")
    assert pv["found"] is False and pv["convergence"] in ("undefined", "divergent") and "numeric" not in pv
    assert any("no value" in w or "diverges" in w for w in pvr.warnings)
    assert {c["name"]: c["passed"] for c in pvr.validation.checks}["integral_converges"] is False
    # an oscillating improper integral is not reported as a value
    osc = run(E, "integrate", expression="sin(x)", lower="0", upper="oo")
    assert osc.outputs["convergence"] == "oscillating" and osc.outputs["found"] is False
    assert "numeric" not in osc.outputs and any("oscillates" in w for w in osc.warnings)
    # a convergent improper integral still is
    ok = run(E, "integrate", expression="exp(-x)", lower="0", upper="oo").outputs
    assert ok["convergence"] == "convergent" and ok["found"] and ok["numeric"] == pytest.approx(1.0, abs=1e-15)
    # Laurent series about the pole of 1/sin(x)
    s = run(E, "series", expression="1/sin(x)", order=4).outputs
    lau = sp.sympify(s["polynomial_part"], locals={"x": x})
    assert sp.simplify(lau - (1 / x + x / 6 + 7 * x**3 / 360)) == 0
    for t in (0.05, 0.1, 0.2):
        assert abs(float(lau.subs(x, t)) - 1 / math.sin(t)) < 0.01 * t**5  # next term 31 x^5 / 15120


@pytest.mark.acceptance(engine=E, kind="edge",
                        reference="sin(1/x) takes the values +1 and -1 at x = 1/(pi/2 + 2 k pi) and 1/(3 pi/2 + 2 k pi) -> 0")
def test_oscillatory_singularity_limit_does_not_exist(run):
    ks = np.arange(1000, 1005)
    assert np.allclose(np.sin(np.pi / 2 + 2 * np.pi * ks), 1) and np.allclose(np.sin(3 * np.pi / 2 + 2 * np.pi * ks), -1)
    r = run(E, "limit", expression="sin(1/x)").outputs
    assert r["exists"] is False


@pytest.mark.acceptance(engine="symbolic_computing", kind="reference",
                        reference="textbook identities that hold only under assumptions: sqrt(x^2) = x for x > 0 "
                                  "(|x| otherwise), sin(n pi) = 0 for integer n, int_0^oo exp(-k x) dx = 1/k for "
                                  "k > 0, lim_{x->oo} x^a = 0 for a < 0, d|x|/dx = 1 for x > 0; x^2 = 4 has the "
                                  "single root 2 for x > 0 and -2 for x < 0; x^2 + 1 = 0 has no positive root")
def test_symbol_assumptions(run):
    def out(alg, **kw):
        return run(E, alg, **kw).outputs

    pos = {"x": ["positive"]}
    assert out("transform", expression="sqrt(x^2)", operation="simplify", assumptions=pos)["result"] == "x"
    assert out("transform", expression="sqrt(x^2)", operation="simplify")["result"] == "Abs(x)"
    r = out("transform", expression="sin(n*pi)", operation="simplify", assumptions={"n": ["integer"]})
    assert r["result"] == "0" and r["assumptions"] == {"n": ["integer"]}
    assert out("integrate", expression="exp(-k*x)", lower="0", upper="oo",
               assumptions={"k": ["positive"]})["result"] == "1/k"
    assert "Piecewise" in out("integrate", expression="exp(-k*x)", lower="0", upper="oo")["result"]
    assert out("limit", expression="x^a", point="oo", assumptions={"a": ["negative"]})["result"] == "0"
    assert out("differentiate", expression="Abs(x)", variables=["x"], assumptions=pos)["result"] == "1"
    assert out("solve", equations=["x^2 - 4"], variables=["x"], assumptions=pos)["solutions"] == ["2"]
    neg = run(E, "solve", equations=["x^2 - 4"], variables=["x"], assumptions={"x": ["negative"]})
    assert neg.outputs["solutions"] == ["-2"] and neg.outputs["domain"] == "real"
    assert any("make it real" in w for w in neg.warnings)  # default domain was complex
    assert out("solve", equations=["x^2 + 1"], variables=["x"], assumptions=pos)["solution_set"] == "EmptySet"
    assert out("solve", equations=["x^3 - x"], variables=["x"],
               assumptions={"x": ["nonzero"]})["solutions"] == ["-1", "1"]
    assert out("solve", equations=["x^2 - 4"], variables=["x"])["solution_set"] == "{-2, 2}"  # none: unchanged
    bad = run(E, "transform", expect_success=False, expression="x", operation="simplify",
              assumptions={"x": ["positive", "negative"]})
    assert bad.status.value == "failed" and "inconsistent assumptions for 'x'" in bad.errors[0]
    typo = run(E, "transform", expect_success=False, expression="x", operation="simplify",
               assumptions={"x": ["postive"]})
    assert typo.status.value == "failed"
