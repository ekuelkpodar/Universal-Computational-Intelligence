import networkx as nx
import numpy as np
import pytest

E = "anomaly_detection"


def _injected(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(10, 1, 500)
    lab = np.zeros(500, int)
    ii = rng.choice(500, 10, replace=False)
    x[ii] += rng.choice([-1, 1], 10) * rng.uniform(5, 8, 10)
    lab[ii] = 1
    return x, lab


def test_benchmark_injected_point_anomalies(run):
    x, lab = _injected()
    for m in ("modified_zscore", "grubbs", "generalized_esd"):
        r = run(E, "statistical_outliers", data=x.tolist(), method=m, labels=lab.tolist())
        assert r.outputs["metrics"]["recall"] == 1.0, m
        assert r.outputs["metrics"]["precision"] >= 0.8, m
        assert "robust SDs" in r.outputs["alerts"][0]["explanation"]
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 4))
    y = np.zeros(500, int)
    X[:25] += rng.normal(0, 1, (25, 4)) + 4 * rng.choice([-1, 1], (25, 4))
    y[:25] = 1
    for m in ("isolation_forest", "lof", "robust_covariance", "ecod", "copod", "knn", "pca_reconstruction"):
        r = run(E, "multivariate_outliers", data=X.tolist(), method=m, labels=y.tolist())
        assert r.outputs["metrics"]["roc_auc"] > 0.97, m
        assert r.outputs["metrics"]["recall"] >= 0.85, m
    a = run(E, "multivariate_outliers", data=X.tolist(), method="isolation_forest")
    b = run(E, "multivariate_outliers", data=X.tolist(), method="isolation_forest")
    assert a.outputs["scores"] == b.outputs["scores"]  # seeded
    ens = run(E, "ensemble_outliers", data=X.tolist(), labels=y.tolist())
    assert ens.outputs["metrics"]["f1"] >= 0.9


def test_time_series_contextual_collective(run):
    rng = np.random.default_rng(2)
    t = np.arange(1000)
    s = 10 + 3 * np.sin(2 * np.pi * t / 50) + rng.normal(0, 0.3, 1000)
    tl = np.zeros(1000, int)
    jj = [200, 450, 700, 880]
    s[jj] += [3, -3, 3, -3]
    tl[jj] = 1
    sh = run(E, "time_series_anomalies", series=s.tolist(), method="seasonal_hybrid_esd", period=50, labels=tl.tolist())
    assert sh.outputs["metrics"]["recall"] == 1.0 and sh.outputs["metrics"]["precision"] >= 0.8
    stl = run(E, "time_series_anomalies", series=s.tolist(), method="stl_residual", period=50, threshold=5.0, labels=tl.tolist())
    assert stl.outputs["metrics"]["recall"] == 1.0
    flat = rng.normal(0, 1, 800)
    fl = np.zeros(800, int)
    flat[[300, 600]] += [8, -8]
    fl[[300, 600]] = 1
    rz = run(E, "time_series_anomalies", series=flat.tolist(), method="rolling_robust_z", window=50, threshold=5.0, labels=fl.tolist())
    assert rz.outputs["metrics"]["recall"] == 1.0
    v = np.concatenate([rng.normal(10, 1, 200), rng.normal(30, 1, 200)])
    v[5] = v[300] = 20.0  # globally typical, contextually extreme
    c = run(E, "contextual_anomalies", values=v.tolist(), contexts=["a"] * 200 + ["b"] * 200)
    assert sorted(c.outputs["contextual_only_indices"]) == [5, 300]
    ss = np.sin(np.arange(2000) * 2 * np.pi / 40) + rng.normal(0, 0.05, 2000)
    ss[1000:1040] = rng.normal(0, 0.5, 40)
    col = run(E, "collective_anomalies", series=ss.tolist(), window=40, top_k=1)
    assert abs(col.outputs["discords"][0]["start"] - 1000) <= 40


def test_network_streaming_changepoints_drift(run):
    G = nx.barabasi_albert_graph(300, 3, seed=1)
    clique = list(range(250, 262))
    G.add_edges_from((a, b) for a in clique for b in clique if a < b)
    net = run(E, "network_anomalies", graph={"edges": [list(e) for e in G.edges()]}, top_k=12)
    top = {int(a["explanation"].split(":")[0].split()[1]) for a in net.outputs["alerts"]}
    assert len(top & set(clique)) >= 9
    rng = np.random.default_rng(3)
    st = np.concatenate([rng.normal(0, 1, 500), rng.normal(1.5, 1, 500)])
    cu = run(E, "streaming_detector", series=st.tolist(), method="cusum", true_change_point=500)
    assert cu.outputs["detection_delay"] is not None and cu.outputs["detection_delay"] <= 20
    cp = np.concatenate([rng.normal(0, 1, 200), rng.normal(3, 1, 200), rng.normal(-1, 1, 200), rng.normal(-1, 3, 200)])
    r = run(E, "change_points", series=cp.tolist(), method="pelt", model="normal", true_change_points=[200, 400, 600])
    assert r.outputs["metrics"]["recall"] == 1.0 and r.outputs["metrics"]["precision"] == 1.0
    b = run(E, "change_points", series=cp[:600].tolist(), method="binseg", model="l2", n_breakpoints=2, true_change_points=[200, 400])
    assert b.outputs["metrics"]["f1"] == 1.0
    assert b.outputs["adjacent_regime_tests"][0]["mean_shift"] == pytest.approx(3.0, abs=0.4)
    ref = rng.normal(size=(500, 3))
    cur = rng.normal(size=(500, 3))
    cur[:, 1] += 0.5
    d = run(E, "distribution_drift", reference=ref.tolist(), current=cur.tolist())
    assert [f["drift"] for f in d.outputs["features"]] == [False, True, False]
    assert d.outputs["mmd_pvalue"] < 0.05
    nd = run(E, "distribution_drift", reference=ref.tolist(), current=rng.normal(size=(500, 3)).tolist())
    assert nd.outputs["mmd_pvalue"] > 0.05


def test_invalid(run):
    r = run(E, "statistical_outliers", expect_success=False, data=[1.0, 2.0])
    assert r.status.value == "failed"
    r = run(E, "multivariate_outliers", expect_success=False, data=[[1.0, 2.0]] * 20, labels=[0, 1])
    assert r.status.value == "failed"
    r = run(E, "change_points", expect_success=False, series=list(range(100)), method="pelt", n_breakpoints=2)
    assert r.status.value == "failed"
