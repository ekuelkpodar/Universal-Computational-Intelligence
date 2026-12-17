import numpy as np
import pytest


def _confounded(n=2000, seed=0, effect=2.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (0.8 * z + rng.normal(size=n) > 0).astype(float)
    y = effect * t + 1.5 * z + rng.normal(size=n)
    return {"t": t.tolist(), "y": y.tolist(), "z": z.tolist()}


def test_adjustment_recovers_known_effect_naive_biased(run):
    d = _confounded()
    r = run("causal", "estimate_ate", data=d, treatment="t", outcome="y", covariates=["z"], n_bootstrap=100)
    o = r.outputs
    assert abs(o["naive_difference_in_means"] - 2.0) > 1.0  # confounding bias
    for k in ["regression_adjustment", "ipw", "aipw"]:
        lo, hi = o["bootstrap_ci"][k]
        assert lo < 2.0 < hi, (k, o["estimates"][k], lo, hi)
        assert abs(o["estimates"][k] - 2.0) < 0.25
    assert o["algorithm_family"] == "estimation" and "not causation" in o["causal_interpretation_note"]
    assert o["identification_assumptions"] and o["confounding_risks"]
    # seed reproducibility of the bootstrap
    r2 = run("causal", "estimate_ate", data=d, treatment="t", outcome="y", covariates=["z"], n_bootstrap=100)
    assert r2.outputs["bootstrap_ci"] == o["bootstrap_ci"]


def test_pc_recovers_v_structure(run):
    rng = np.random.default_rng(1)
    n = 2000
    x, y = rng.normal(size=n), rng.normal(size=n)
    z = x + y + 0.5 * rng.normal(size=n)
    r = run("causal", "discovery_pc", data={"X": x.tolist(), "Y": y.tolist(), "Z": z.tolist()})
    edges = {(e["source"], e["target"], e["type"]) for e in r.outputs["edges"]}
    assert edges == {("X", "Z", "directed"), ("Y", "Z", "directed")}
    assert r.outputs["label"] == "candidate structure, not proof" and r.outputs["algorithm_family"] == "discovery"


def test_ges_and_lingam(run):
    rng = np.random.default_rng(2)
    n = 2000
    x = rng.uniform(-1, 1, n)
    y = 2 * x + rng.uniform(-1, 1, n)
    w = -1.5 * y + rng.uniform(-1, 1, n)
    data = {"x": x.tolist(), "y": y.tolist(), "w": w.tolist()}
    g = run("causal", "discovery_ges", data=data)
    pairs = {frozenset((e["source"], e["target"])) for e in g.outputs["edges"]}
    assert pairs == {frozenset(("x", "y")), frozenset(("y", "w"))}  # chain skeleton (orientation unidentified)
    lg = run("causal", "discovery_lingam", data=data)
    assert lg.outputs["causal_order"] == ["x", "y", "w"]
    B = np.array(lg.outputs["adjacency_matrix"])
    assert abs(B[1, 0] - 2) < 0.1 and abs(B[2, 1] + 1.5) < 0.1


def test_granger_detects_lagged_driver(run):
    rng = np.random.default_rng(3)
    n = 500
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.3 * y[t - 1] + 0.8 * x[t - 2] + 0.3 * rng.normal()
    r = run("causal", "discovery_granger", data={"x": x.tolist(), "y": y.tolist()}, max_lag=3)
    res = {(t["cause"], t["effect"]): t for t in r.outputs["tests"]}
    assert res[("x", "y")]["granger_causes"] and not res[("y", "x")]["granger_causes"]


def test_identification_backdoor_frontdoor_iv(run):
    # classic: Z confounds X->Y; W is a collider; M mediates
    edges = [["Z", "X"], ["Z", "Y"], ["X", "M"], ["M", "Y"], ["X", "W"], ["Y", "W"], ["I", "X"]]
    r = run("causal", "identify_effect", edges=edges, treatment=["X"], outcome=["Y"], adjustment_set=["W"],
            instruments=["I", "Z"])
    o = r.outputs
    assert o["minimal_adjustment_sets"] == [["Z"]] and o["backdoor_identifiable"]
    assert o["given_set_satisfies_backdoor"] is False  # collider/descendant
    assert o["instruments"]["I"]["valid_instrument"] and not o["instruments"]["Z"]["valid_instrument"]
    # frontdoor with latent confounding between X and Y
    f = run("causal", "identify_effect", edges=[["X", "M"], ["M", "Y"]], bidirected=[["X", "Y"]], treatment=["X"],
            outcome=["Y"], mediators=["M"])
    assert f.outputs["frontdoor"]["satisfied"] and not f.outputs["backdoor_identifiable"]


def test_iv_2sls_recovers_effect_under_confounding(run):
    rng = np.random.default_rng(4)
    n = 5000
    u = rng.normal(size=n)
    z = rng.normal(size=n)
    x = 0.8 * z + u + rng.normal(size=n)
    y = 1.5 * x + 2 * u + rng.normal(size=n)
    r = run("causal", "estimate_iv_2sls", data={"x": x.tolist(), "y": y.tolist(), "z": z.tolist()}, treatment="x",
            outcome="y", instruments=["z"])
    o = r.outputs
    assert o["ci95"][0] < 1.5 < o["ci95"][1] and abs(o["ols_estimate"] - 1.5) > 0.4 and o["first_stage_F"] > 100


def test_did_and_synthetic_control(run):
    rng = np.random.default_rng(5)
    rows = {"unit": [], "time": [], "y": [], "treated": []}
    for u in range(40):
        g = int(u < 20)
        a = rng.normal()
        for t in range(6):
            rows["unit"].append(u)
            rows["time"].append(t)
            rows["treated"].append(g)
            rows["y"].append(a + 0.5 * t + 1.0 * g + 3.0 * g * (t >= 3) + 0.3 * rng.normal())
    r = run("causal", "estimate_did", data=rows, treatment_start=3)
    assert abs(r.outputs["did_estimate"] - 3.0) < 0.2 and not r.outputs["pre_trend_check"]["parallel_trends_rejected_at_5pct"]
    # synthetic control: treated = 0.5 A + 0.5 B + effect 5 after t=15
    t = np.arange(25)
    donors = {k: (np.sin(t / 3 + i) * 2 + i + 0.05 * t * i) for i, k in enumerate(["A", "B", "C", "D", "E"])}
    treated = 0.5 * donors["A"] + 0.5 * donors["B"] + np.where(t >= 15, 5.0, 0.0)
    outc = {k: v.tolist() for k, v in donors.items()} | {"T": treated.tolist()}
    sc = run("causal", "estimate_synthetic_control", outcomes=outc, treated_unit="T", treatment_index=15)
    assert abs(sc.outputs["average_post_effect"] - 5.0) < 0.05 and sc.outputs["pre_rmspe"] < 1e-3
    assert sc.outputs["placebo_p_value"] == pytest.approx(1 / 6)


def test_mediation_and_counterfactual(run):
    rng = np.random.default_rng(6)
    n = 3000
    x = rng.normal(size=n)
    m = 0.5 * x + rng.normal(size=n)
    y = 0.7 * m + 0.2 * x + rng.normal(size=n)
    r = run("causal", "estimate_mediation", data={"x": x.tolist(), "m": m.tolist(), "y": y.tolist()}, treatment="x",
            mediator="m", outcome="y", n_bootstrap=300)
    lo, hi = r.outputs["bootstrap_ci_indirect"]
    assert lo < 0.35 < hi
    # linear SCM: X = U_x, Y = 2X + U_y. Observed X=1, Y=3 -> U_y = 1 -> Y_{do(X=0)} = 1
    cf = run("causal", "counterfactual_scm", equations={"X": "0", "Y": "2*X"}, evidence={"X": 1, "Y": 3},
             interventions={"X": 0})
    assert abs(cf.outputs["counterfactual_mean"]["Y"] - 1.0) < 1e-9 and cf.outputs["counterfactual_std"]["Y"] < 1e-6
    assert abs(cf.outputs["interventional_means"]["Y"]) < 0.05
    nl = run("causal", "counterfactual_scm", equations={"X": "0", "Y": "X^2"}, evidence={"X": 2, "Y": 5},
             interventions={"X": 3})
    assert abs(nl.outputs["counterfactual_mean"]["Y"] - 10) < 1e-9


def test_cate_refute_sensitivity(run):
    rng = np.random.default_rng(7)
    n = 2000
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    t = rng.integers(0, 2, n).astype(float)
    y = t * (1 + 2 * x1) + x2 + 0.1 * rng.normal(size=n)
    data = {"t": t.tolist(), "y": y.tolist(), "x1": x1.tolist(), "x2": x2.tolist()}
    c = run("causal", "estimate_cate", data=data, treatment="t", outcome="y", covariates=["x1", "x2"],
            query={"x1": [0, 1], "x2": [0, 0]})
    assert np.allclose(c.outputs["cate_at_query"], [1, 3], atol=0.05)
    rf = run("causal", "refute_estimate", data=data, treatment="t", outcome="y", covariates=["x1", "x2"], n_simulations=10)
    assert rf.outputs["tests"]["placebo_treatment"]["passed"] and rf.outputs["tests"]["random_common_cause"]["passed"]
    s = run("causal", "sensitivity_unmeasured_confounding", estimate=3.9, ci_lower=1.8, ci_upper=8.7, t_statistic=4.0, dof=100)
    # VanderWeele & Ding: RR=3.9 -> E-value 7.26; CI 1.8 -> 3.0
    assert abs(s.outputs["e_value_point"] - 7.26) < 0.01 and abs(s.outputs["e_value_ci"] - 3.0) < 0.01
    assert 0 < s.outputs["robustness_value"] < 1


def test_invalid_treatment(run):
    r = run("causal", "estimate_ate", expect_success=False, data={"t": [0, 1, 2], "y": [1, 2, 3]}, treatment="t", outcome="y")
    assert r.status.value == "failed" and "binary" in r.errors[0]
    cyc = run("causal", "identify_effect", expect_success=False, edges=[["a", "b"], ["b", "a"]], treatment=["a"],
              outcome=["b"])
    assert "acyclic" in cyc.errors[0]


def test_estimate_att_differs_from_ate_under_heterogeneity(run):
    # effect 1 + 2z, treatment more likely for large z: ATT = 1 + 2 E[z | t = 1] > ATE = 1 + 2 E[z]
    rng = np.random.default_rng(0)
    n = 4000
    z = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-1.5 * z))).astype(float)
    y = z + t * (1 + 2 * z) + rng.normal(0, 0.5, n)
    d = {"t": t.tolist(), "y": y.tolist(), "z": z.tolist()}
    att_true, ate_true = 1 + 2 * z[t == 1].mean(), 1 + 2 * z.mean()
    att = run("causal", "estimate_ate", data=d, treatment="t", outcome="y", covariates=["z"], estimand="att", n_bootstrap=0).outputs
    ate = run("causal", "estimate_ate", data=d, treatment="t", outcome="y", covariates=["z"], estimand="ate", n_bootstrap=0).outputs
    assert att["estimand"] == "att" and att_true - ate_true > 1
    for k in ("regression_adjustment", "ipw", "aipw"):
        assert abs(att["estimates"][k] - att_true) < 0.15, (k, att["estimates"][k], att_true)
        assert abs(ate["estimates"][k] - ate_true) < 0.15, (k, ate["estimates"][k], ate_true)


def test_propensity_fit_is_scale_invariant(run):
    # a covariate in the tens of thousands (earnings) next to an indicator: the fit must still converge to the MLE
    rng = np.random.default_rng(1)
    n = 3000
    earn = rng.gamma(2.0, 8000.0, n)
    ind = rng.integers(0, 2, n).astype(float)
    t = (rng.random(n) < 1 / (1 + np.exp(1.0 - earn / 16000 + ind))).astype(float)
    y = earn / 1000 + t + rng.normal(size=n)
    d = {"t": t.tolist(), "y": y.tolist(), "earn": earn.tolist(), "ind": ind.tolist()}
    a = run("causal", "estimate_ate", data=d, treatment="t", outcome="y", covariates=["earn", "ind"], n_bootstrap=0).outputs
    d["earn"] = (earn / 1000).tolist()
    b = run("causal", "estimate_ate", data=d, treatment="t", outcome="y", covariates=["earn", "ind"], n_bootstrap=0).outputs
    assert a["propensity_model"]["converged"] and a["propensity_model"]["method"].startswith("maximum likelihood")
    assert abs(a["estimates"]["ipw"] - b["estimates"]["ipw"]) < 1e-8
