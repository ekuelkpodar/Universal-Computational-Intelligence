import numpy as np

rng = np.random.default_rng(0)


def test_entropy_benchmarks(run):
    o = run("information_theory", "entropy", probabilities=[0.5, 0.5]).outputs
    assert abs(o["entropy"] - 1.0) < 1e-12
    coin = rng.integers(0, 2, 20000).tolist()
    s = run("information_theory", "entropy", data=coin).outputs
    assert abs(s["entropy"] - 1.0) < 0.01
    mm = run("information_theory", "entropy", data=coin[:50], estimator="miller_madow").outputs
    pl = run("information_theory", "entropy", data=coin[:50]).outputs
    assert mm["entropy"] > pl["entropy"]


def test_mutual_information_independent_and_dependent(run):
    x = rng.integers(0, 4, 20000)
    y = rng.integers(0, 4, 20000)
    ind = run("information_theory", "information_measures", x=x.tolist(), y=y.tolist()).outputs
    assert ind["mutual_information"] < 0.01
    dep = run("information_theory", "information_measures", x=x.tolist(), y=x.tolist(), z=y.tolist()).outputs
    assert abs(dep["mutual_information"] - 2.0) < 0.01 and abs(dep["conditional_mutual_information"] - 2.0) < 0.01
    assert abs(dep["H_X_given_Y"]) < 1e-12


def test_ksg_gaussian(run):
    rho = 0.8
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 3000)
    o = run("information_theory", "mutual_information_ksg", x=z[:, 0].tolist(), y=z[:, 1].tolist(), base="e").outputs
    assert abs(o["mutual_information"] - (-0.5 * np.log(1 - rho**2))) < 0.05


def test_divergence_and_gain(run):
    d = run("information_theory", "divergence", p=[0.5, 0.5], q=[0.9, 0.1]).outputs
    exact = 0.5 * np.log2(0.5 / 0.9) + 0.5 * np.log2(0.5 / 0.1)
    assert abs(d["kl_p_q"] - exact) < 1e-12 and 0 < d["js_divergence"] <= 1
    t = rng.integers(0, 2, 2000)
    g = run("information_theory", "information_gain", features={"copy": t.tolist(), "noise": rng.integers(0, 2, 2000).tolist()},
            target=t.tolist()).outputs
    assert g["ranking"][0]["feature"] == "copy" and abs(g["ranking"][0]["information_gain"] - g["target_entropy"]) < 1e-12


def test_transfer_entropy_detects_lagged_coupling(run):
    x = rng.integers(0, 2, 3000)
    y = np.roll(x, 1)
    flip = rng.random(3000) < 0.1
    y = np.where(flip, 1 - y, y)
    r = run("information_theory", "transfer_entropy", source=x.tolist(), target=y.tolist(), n_permutations=100).outputs
    assert r["te_source_to_target"] > 0.3 and r["p_value"] < 0.02
    assert r["te_target_to_source"] < 0.01 and r["p_value_reverse"] > 0.05
    w = rng.integers(0, 2, 1000)
    net = run("information_theory", "transfer_entropy_network",
              series={"x": x[:1000].tolist(), "y": y[:1000].tolist(), "w": w.tolist()}, n_permutations=200).outputs
    sig = {(e["source"], e["target"]) for e in net["significant_edges"]}
    assert ("x", "y") in sig and ("y", "x") not in sig and not any("w" in s for s in sig)


def test_pid_xor_and_copy(run):
    a = np.array([0, 0, 1, 1] * 50)
    b = np.array([0, 1, 0, 1] * 50)
    xor = run("information_theory", "partial_information_decomposition", source1=a.tolist(), source2=b.tolist(),
              target=(a ^ b).tolist()).outputs
    assert abs(xor["synergy"] - 1) < 1e-9 and abs(xor["redundancy"]) < 1e-9
    red = run("information_theory", "partial_information_decomposition", source1=a.tolist(), source2=a.tolist(), target=a.tolist()).outputs
    assert abs(red["redundancy"] - 1) < 1e-9 and abs(red["synergy"]) < 1e-9


def test_invalid_and_small_sample_warning(run):
    bad = run("information_theory", "information_measures", expect_success=False, x=[1, 2, 3], y=[1, 2])
    assert bad.status.value == "failed"
    bad2 = run("information_theory", "entropy", expect_success=False, data=[0.5, 1.7])
    assert "discretize" in bad2.errors[0]
    small = run("information_theory", "information_measures", x=[0, 1, 2, 3, 0, 1], y=[1, 2, 3, 0, 1, 1])
    assert any("biased" in w for w in small.warnings)
