"""Acceptance tests for sensitivity_analysis: Sobol and FAST on analytical cases across sample sizes, invariances, and
rejection of unsupported dependent-input specifications."""

import pytest

E = "sensitivity_analysis"
U3 = {"x1": [0.0, 1.0], "x2": [0.0, 1.0], "x3": [0.0, 1.0]}
U2 = {"x1": [0.0, 1.0], "x2": [0.0, 1.0]}
# y = 1 x1 + 2 x2 + 3 x3 with x_i ~ U(0,1) independent: V_i = a_i^2 / 12, so S_i = ST_i = a_i^2 / sum a^2 = (1, 4, 9) / 14
LIN_EXACT = {"x1": 1 / 14, "x2": 4 / 14, "x3": 9 / 14}
# y = x1 x2: Var y = E[x1^2] E[x2^2] - 1/16 = 1/9 - 1/16 = 7/144; V_1 = Var(x1 / 2) = 1/48 = 3/144
# -> S1_i = 3/7, S12 = 1 - 6/7 = 1/7, ST_i = S1_i + S12 = 4/7
PROD_S1, PROD_ST, PROD_S12 = 3 / 7, 4 / 7, 1 / 7


@pytest.mark.acceptance(engine="sensitivity_analysis", kind="reference",
                        reference="exact Sobol indices of an additive linear model (a_i^2/sum a^2) and of x1*x2 "
                                  "(S1 = 3/7, ST = 4/7, S12 = 1/7) derived in closed form; Sobol at N = 128, 512, 2048")
def test_sobol_on_analytical_cases_across_sample_sizes(run):
    errs, confs = [], []
    for n in (128, 512, 2048):
        o = run(E, "sobol", expression="1*x1 + 2*x2 + 3*x3", parameters=U3, n_base=n, second_order=False).outputs
        for k, s in LIN_EXACT.items():
            # bootstrap 95% half-widths; 2x covers the 9 simultaneous comparisons (Bonferroni 95% needs ~1.4x)
            assert abs(o["S1"][k] - s) <= 2 * o["S1_conf"][k] + 1e-3, (n, k, o["S1"][k])
            assert abs(o["ST"][k] - s) <= 2 * o["ST_conf"][k] + 1e-3, (n, k, o["ST"][k])
        errs.append(max(abs(o["S1"][k] - s) for k, s in LIN_EXACT.items()))
        confs.append(max(o["S1_conf"].values()))
        assert o["n_evaluations"] == n * (3 + 2)
    # refinement: 16x more samples should shrink the CI by ~4x (root-N); require at least 2.5x and a small final error
    assert confs[-1] < confs[0] / 2.5
    assert errs[-1] < 0.01

    p = run(E, "sobol", expression="x1*x2", parameters=U2, n_base=1024).outputs
    for k in U2:
        assert p["S1"][k] == pytest.approx(PROD_S1, abs=max(0.03, 2 * p["S1_conf"][k]))
        assert p["ST"][k] == pytest.approx(PROD_ST, abs=max(0.03, 2 * p["ST_conf"][k]))
    assert p["S2"]["x1,x2"] == pytest.approx(PROD_S12, abs=max(0.05, 2 * p["S2_conf"]["x1,x2"]))


@pytest.mark.acceptance(engine="sensitivity_analysis", kind="reference",
                        reference="eFAST against the same closed-form indices at n_samples = 300, 1000, 3000")
def test_fast_on_analytical_cases_across_sample_sizes(run):
    for n in (300, 1000, 3000):
        r = run(E, "fast", expression="1*x1 + 2*x2 + 3*x3", parameters=U3, n_samples=n)
        o = r.outputs
        for k, s in LIN_EXACT.items():
            # eFAST is near-exact for additive models; the residual interference bias is ~0.002 here. 0.01 is the
            # engine's own replicate tolerance (FAST_SPREAD_TOL) and well below any index gap that matters
            assert o["S1"][k] == pytest.approx(s, abs=0.01), (n, k)
            assert o["ST"][k] == pytest.approx(s, abs=0.01), (n, k)
        assert r.validation.state.value == "passed"
    p = run(E, "fast", expression="x1*x2", parameters=U2, n_samples=2000).outputs
    for k in U2:
        assert p["S1"][k] == pytest.approx(PROD_S1, abs=0.02)
        assert p["ST"][k] == pytest.approx(PROD_ST, abs=0.02)


@pytest.mark.acceptance(engine="sensitivity_analysis", kind="metamorphic",
                        reference="indices are invariant under affine output transforms y -> 3y + 5, under input "
                                  "rescaling x -> 10 x with matching bounds, and under renaming of parameters")
def test_sobol_and_fast_invariances(run):
    base = "x1 + 2*x2^2 + x1*x3"
    for alg, kw in [("sobol", {"n_base": 256}), ("fast", {"n_samples": 400})]:
        ref = run(E, alg, expression=base, parameters=U3, **kw).outputs
        aff = run(E, alg, expression=f"3*({base}) + 5", parameters=U3, **kw).outputs
        resc = run(E, alg, expression="x1/10 + 2*(x2/10)^2 + (x1/10)*(x3/10)",
                   parameters={k: [0.0, 10.0] for k in U3}, **kw).outputs
        ren = run(E, alg, expression="a + 2*b^2 + a*c", parameters={"a": [0, 1], "b": [0, 1], "c": [0, 1]}, **kw).outputs
        for k, kk in zip(U3, "abc", strict=True):
            for other in (aff, resc):
                assert other["S1"][k] == pytest.approx(ref["S1"][k], abs=1e-9)
                assert other["ST"][k] == pytest.approx(ref["ST"][k], abs=1e-9)
            assert ren["S1"][kk] == pytest.approx(ref["S1"][k], abs=1e-12)
            assert ren["ST"][kk] == pytest.approx(ref["ST"][k], abs=1e-12)


@pytest.mark.acceptance(engine="sensitivity_analysis", kind="edge",
                        reference="dependent-input specifications (correlation / copula / distribution fields) are "
                                  "rejected with a message naming the field and the alternative, not silently "
                                  "ignored; constant output and FAST n_samples <= 4M^2 rejected")
def test_dependent_inputs_and_degenerate_models_rejected(run):
    for extra in ({"correlation": [[1.0, 0.8], [0.8, 1.0]]}, {"copula": "gaussian"},
                  {"distributions": {"x1": "normal", "x2": "normal"}}):
        for alg in ("sobol", "fast", "morris"):
            r = run(E, alg, expect_success=False, expression="x1 + x2", parameters=U2, **extra)
            err = r.errors[0]
            assert r.status.value == "failed" and "unsupported input model" in err, (alg, extra)
            assert next(iter(extra)) in err and "monte_carlo_propagation" in err  # names the field and the alternative
    # an unrelated unknown field still gets the generic schema error
    typo = run(E, "sobol", expect_success=False, expression="x1 + x2", parameters=U2, n_bse=64)
    assert "Extra inputs are not permitted" in typo.errors[0]
    const = run(E, "sobol", expect_success=False, expression="0*x1 + 2", parameters=U2, n_base=64)
    assert "constant" in const.errors[0]
    few = run(E, "fast", expect_success=False, expression="x1 + x2", parameters=U2, n_samples=80, M=5)
    assert few.status.value == "failed" and "4 M^2" in few.errors[0]
    bad = run(E, "sobol", expect_success=False, expression="x1", parameters={"x1": [1.0, 1.0]})
    assert bad.status.value == "failed" and "invalid bounds" in bad.errors[0]


@pytest.mark.acceptance(engine="sensitivity_analysis", kind="reference",
                        reference="Morris elementary effects on the unit-normalised scale: for y = sum a_i x_i, "
                                  "every effect of x_i equals a_i (hi_i - lo_i), so mu = a_i (hi_i - lo_i), "
                                  "mu* = |mu| and sigma = 0 exactly; an interaction term a*b gives sigma > 0 for "
                                  "a and b and leaves a purely additive c at sigma = 0")
def test_morris_matches_analytic_elementary_effects(run):
    bounds = {"a": [0.0, 1.0], "b": [0.0, 2.0], "c": [-1.0, 1.0]}
    lin = run(E, "morris", expression="3*a - 2*b + 0.5*c", parameters=bounds).outputs
    for k, coef in (("a", 3.0), ("b", -2.0), ("c", 0.5)):
        width = bounds[k][1] - bounds[k][0]
        assert lin["mu"][k] == pytest.approx(coef * width, abs=1e-12)
        assert lin["mu_star"][k] == pytest.approx(abs(coef) * width, abs=1e-12)
        assert lin["sigma"][k] == pytest.approx(0.0, abs=1e-12)
    assert lin["ranking_by_mu_star"][0] == "b"
    inter = run(E, "morris", expression="a*b + c", parameters=bounds).outputs
    assert inter["sigma"]["a"] > 0.1 and inter["sigma"]["b"] > 0.1
    assert inter["sigma"]["c"] == pytest.approx(0.0, abs=1e-12) and inter["mu"]["c"] == pytest.approx(2.0, abs=1e-12)
