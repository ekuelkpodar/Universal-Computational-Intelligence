import numpy as np
from sklearn.datasets import make_classification

X, Y = make_classification(n_samples=600, n_features=8, n_informative=4, n_redundant=2, random_state=0)
rng = np.random.default_rng(0)
XR = rng.normal(size=(300, 3))
YR = 3 * XR[:, 0] - 2 * XR[:, 1] + 0.5 * XR[:, 2] + rng.normal(0, 0.1, 300)


def test_classification_benchmark(run):
    r = run("machine_learning", "supervised", X=X.tolist(), y=Y.tolist(), task="classification", model="random_forest",
            params={"n_estimators": 100})
    o = r.outputs
    assert o["test_metrics"]["accuracy"] > 0.85
    assert o["cv_metrics"]["accuracy"]["mean"] > 0.85
    assert "model_card" in o and o["model_card"]["training_data"]["n_samples"] == 600
    assert len(o["feature_importances"]) == 8
    again = run("machine_learning", "supervised", X=X.tolist(), y=Y.tolist(), task="classification", model="random_forest",
                params={"n_estimators": 100}).outputs
    assert again["test_metrics"] == o["test_metrics"]  # deterministic under the same seed


def test_linear_regression_recovers_coefficients(run):
    o = run("machine_learning", "supervised", X=XR.tolist(), y=YR.tolist(), task="regression", model="linear",
            X_predict=[[1, 0, 0]]).outputs
    assert np.allclose(list(o["coefficients"].values()), [3, -2, 0.5], atol=0.05)
    assert o["test_metrics"]["r2"] > 0.99 and abs(o["predictions"][0] - 3) < 0.1


def test_clustering_and_pca(run):
    centers = np.array([[0, 0], [6, 6], [0, 6]])
    pts = np.vstack([c + rng.normal(0, 0.5, (50, 2)) for c in centers])
    for m in ["kmeans", "agglomerative", "gmm"]:
        o = run("machine_learning", "clustering", X=pts.tolist(), method=m, n_clusters=3).outputs
        assert o["n_clusters_found"] == 3 and o["silhouette"] > 0.6, m
    db = run("machine_learning", "clustering", X=pts.tolist(), method="dbscan", eps=0.5).outputs
    assert db["n_clusters_found"] == 3
    lat = rng.normal(size=(200, 1))
    D = np.hstack([lat, 2 * lat, -lat]) + rng.normal(0, 0.01, (200, 3))
    pca = run("machine_learning", "dimensionality_reduction", X=D.tolist(), n_components=2).outputs
    assert pca["explained_variance_ratio"][0] > 0.99


def test_selection_search_importance(run):
    sel = run("machine_learning", "model_selection", X=XR.tolist(), y=YR.tolist(), task="regression",
              models=["linear", "knn", "random_forest"], cv_folds=3).outputs
    assert sel["best_model"] == "linear"
    hs = run("machine_learning", "hyperparameter_search", X=X[:200].tolist(), y=Y[:200].tolist(), task="classification",
             model="knn", param_grid={"n_neighbors": [1, 5, 15]}, cv_folds=3).outputs
    assert hs["n_candidates"] == 3 and hs["best_params"]["n_neighbors"] in (1, 5, 15)
    pi = run("machine_learning", "permutation_importance", X=XR.tolist(), y=YR.tolist(), task="regression", model="linear",
             feature_names=["a", "b", "c"], n_repeats=5).outputs
    assert [i["feature"] for i in pi["importances"]] == ["a", "b", "c"]


def test_invalid_inputs(run):
    bad = run("machine_learning", "supervised", expect_success=False, X=X.tolist(), y=Y.tolist(), task="classification",
              model="random_forest", params={"__class__": 1})
    assert bad.status.value == "failed" and "not allowed" in bad.errors[0]
    bad2 = run("machine_learning", "supervised", expect_success=False, X=X.tolist(), y=Y[:10].tolist(), task="classification")
    assert bad2.status.value == "failed"
