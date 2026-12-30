"""Acceptance tests for the machine_learning engine.

Brief: entity-disjoint nested evaluation, training-only preprocessing, duplicates must not cross folds.
supervised, model_selection and hyperparameter_search take entity ids (`groups`) and, without them, keep identical
feature rows in one fold. Nested evaluation is a reported gap.
"""

import numpy as np
import pytest

sk = pytest.importorskip("sklearn")

from sklearn.model_selection import (  # noqa: E402
    GroupKFold,
    KFold,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def _regression_data(seed=3, n=80):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3)) * np.array([1.0, 50.0, 0.01]) + np.array([0.0, 200.0, -5.0])
    y = np.sin(X[:, 0]) + X[:, 1] / 50.0 + 100.0 * X[:, 2] + 0.1 * rng.normal(size=n)
    return X, y


@pytest.mark.acceptance(engine="machine_learning", kind="reference",
                        reference="independent sklearn re-run: StandardScaler fitted inside each CV training fold "
                                  "(Pipeline) reproduces the engine's fold scores; a leaky globally-scaled variant does not")
def test_preprocessing_is_fitted_on_training_folds_only(run):
    X, y = _regression_data()
    res = run("machine_learning", "supervised", X=X.tolist(), y=y.tolist(), task="regression", model="knn",
              params={"n_neighbors": 3}, cv_folds=5, test_size=0.25)
    out = res.outputs
    seed = out["seed"]
    # Reproduce the documented protocol independently: random split, then K-fold CV on the training part only.
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    cv = KFold(5, shuffle=True, random_state=seed)
    pipe = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3))
    ref = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=["r2"])["test_r2"]
    np.testing.assert_allclose(out["cv_metrics"]["r2"]["folds"], ref, rtol=0, atol=1e-12)

    # Leaky variant: scaler fitted on the whole training set before splitting into folds.
    Xtr_leaky = StandardScaler().fit_transform(Xtr)
    leaky = cross_val_score(KNeighborsRegressor(n_neighbors=3), Xtr_leaky, ytr, cv=cv, scoring="r2")
    assert np.max(np.abs(np.asarray(out["cv_metrics"]["r2"]["folds"]) - leaky)) > 1e-6

    # Held-out test metric: scaler fitted on the training split only, never on the test rows.
    pipe.fit(Xtr, ytr)
    from sklearn.metrics import r2_score

    assert out["test_metrics"]["r2"] == pytest.approx(r2_score(yte, pipe.predict(Xte)), abs=1e-12)
    assert out["n_train"] == len(ytr) and out["n_test"] == len(yte)


@pytest.mark.acceptance(engine="machine_learning", kind="metamorphic",
                        reference="per-feature positive affine rescaling x -> a x + b is absorbed by the training-only "
                                  "StandardScaler, so kNN CV and test scores are invariant")
def test_affine_feature_rescaling_invariance(run):
    X, y = _regression_data(seed=11, n=90)
    a = np.array([7.0, 0.001, 1e4])
    b = np.array([-3.0, 12.0, 0.5])
    kw = dict(task="regression", model="knn", params={"n_neighbors": 4}, cv_folds=4, seed=5)
    r1 = run("machine_learning", "supervised", X=X.tolist(), y=y.tolist(), **kw).outputs
    r2 = run("machine_learning", "supervised", X=(X * a + b).tolist(), y=y.tolist(), **kw).outputs
    assert r1["seed"] == r2["seed"]
    np.testing.assert_allclose(r1["cv_metrics"]["r2"]["folds"], r2["cv_metrics"]["r2"]["folds"], atol=1e-9)
    assert r1["test_metrics"]["rmse"] == pytest.approx(r2["test_metrics"]["rmse"], abs=1e-9)


@pytest.mark.acceptance(engine="machine_learning", kind="reference",
                        reference="entity-disjoint GroupKFold on pure-noise labels gives chance accuracy (~0.5); "
                                  "duplicated records must not lift the engine's CV/test accuracy above chance")
def test_duplicate_records_cannot_cross_folds(run):
    rng = np.random.default_rng(7)
    n_entities = 100
    Xe = rng.normal(size=(n_entities, 4))
    ye = rng.integers(0, 2, n_entities)  # labels independent of features: no learnable signal
    X = np.repeat(Xe, 3, axis=0)
    y = np.repeat(ye, 3)
    groups = np.repeat(np.arange(n_entities), 3)

    # Independent reference: entity-disjoint CV is at chance. With 100 entities, accuracy averages
    # ~100 independent fair coin flips (each entity's 3 copies are scored together), so its sd is
    # ~sqrt(0.25/100)=0.05; 0.70 is 4 sd above 0.5, and a correct protocol stays below it.
    ref = cross_val_score(KNeighborsClassifier(1), X, y, cv=GroupKFold(5), groups=groups).mean()
    assert ref < 0.70

    out = run("machine_learning", "supervised", X=X.tolist(), y=y.tolist(), task="classification", model="knn",
              params={"n_neighbors": 1}, cv_folds=5).outputs
    # Same bound for the engine (~75 training entities in CV, ~25 test entities; 0.70 is >2.5 sd for both).
    assert out["cv_metrics"]["accuracy"]["mean"] < 0.70
    assert out["test_metrics"]["accuracy"] < 0.75


@pytest.mark.acceptance(engine="machine_learning", kind="edge",
                        reference="documented validation: one class, too few training rows for cv_folds")
def test_degenerate_supervised_inputs_rejected(run):
    X = np.arange(40, dtype=float).reshape(20, 2)
    one_class = run("machine_learning", "supervised", expect_success=False, X=X.tolist(), y=["a"] * 20,
                    task="classification", model="logistic")
    assert one_class.status.value == "failed"
    assert any("at least two classes" in e for e in one_class.errors)

    # 12 rows, test_size 0.5 -> 6 training rows < 10 folds.
    few = run("machine_learning", "supervised", expect_success=False, X=X[:12].tolist(), y=list(range(12)),
              task="regression", model="ridge", cv_folds=10, test_size=0.5)
    assert few.status.value == "failed"
    assert any("cv_folds" in e for e in few.errors)

    wrong_model = run("machine_learning", "supervised", expect_success=False, X=X.tolist(), y=[0, 1] * 10,
                      task="classification", model="linear")
    assert wrong_model.status.value == "failed" and any("logistic" in e for e in wrong_model.errors)


@pytest.mark.acceptance(engine="machine_learning", kind="edge",
                        reference="explicit entity ids: no entity appears in both the training and the test split; "
                                  "'allow' restores row-wise splitting and warns")
def test_explicit_groups_and_allow_policy(run):
    rng = np.random.default_rng(3)
    Xe = rng.normal(size=(60, 3))
    X = np.repeat(Xe, 2, axis=0) + rng.normal(scale=1e-3, size=(120, 3))  # near-duplicates: not identical rows
    y = (X[:, 0] > 0).astype(int)
    groups = np.repeat(np.arange(60), 2)
    o = run("machine_learning", "supervised", X=X.tolist(), y=y.tolist(), task="classification", model="knn",
            params={"n_neighbors": 1}, cv_folds=5, groups=groups.tolist()).outputs
    assert o["grouping"] == {"source": "groups", "n_groups": 60, "n_duplicate_rows": 0, "split": "entity-disjoint"}
    assert o["n_train"] % 2 == 0 and o["n_test"] % 2 == 0  # whole entities only
    exact = np.repeat(Xe, 2, axis=0)
    r = run("machine_learning", "supervised", X=exact.tolist(), y=(exact[:, 0] > 0).astype(int).tolist(),
            task="classification", model="knn", params={"n_neighbors": 1}, cv_folds=5, duplicate_policy="allow")
    assert r.outputs["grouping"]["split"] == "row-wise" and any("optimistic" in w for w in r.warnings)


@pytest.mark.acceptance(engine="machine_learning", kind="reference",
                        reference="model selection and hyperparameter search on pure-noise labels with every record "
                                  "tripled: entity-disjoint CV gives chance accuracy (~0.5, sd ~0.05), while "
                                  "row-wise CV lets 1-NN find each copy and scores ~1; the engine must report the "
                                  "former by default and the latter only with duplicate_policy='allow' (shown with 1-NN in the search)")
def test_selection_and_search_keep_duplicates_in_one_fold(run):
    rng = np.random.default_rng(11)
    n_entities = 100
    Xe = rng.normal(size=(n_entities, 4))
    ye = rng.integers(0, 2, n_entities)
    X, y = np.repeat(Xe, 3, axis=0).tolist(), np.repeat(ye, 3).tolist()
    ids = np.repeat(np.arange(n_entities), 3).tolist()

    sel = run("machine_learning", "model_selection", X=X, y=y, task="classification", models=["knn", "ridge"]).outputs
    knn = next(r for r in sel["ranking"] if r["model"] == "knn")
    assert sel["grouping"] == {"source": "identical_feature_rows", "n_groups": 100, "n_duplicate_rows": 200,
                               "split": "entity-disjoint"}
    assert knn["mean"] < 0.70
    explicit = run("machine_learning", "model_selection", X=X, y=y, task="classification", models=["knn", "ridge"],
                   groups=ids).outputs
    assert explicit["grouping"]["source"] == "groups" and explicit["grouping"]["n_groups"] == 100
    leaky = run("machine_learning", "model_selection", X=X, y=y, task="classification", models=["knn", "ridge"],
                duplicate_policy="allow")
    assert leaky.outputs["grouping"]["split"] == "row-wise"
    assert any("may be optimistic" in w for w in leaky.warnings)

    grid = {"n_neighbors": [1, 3]}
    hs = run("machine_learning", "hyperparameter_search", X=X, y=y, task="classification", model="knn",
             param_grid=grid).outputs
    assert hs["grouping"]["split"] == "entity-disjoint" and hs["best_score"] < 0.70
    hs_leak = run("machine_learning", "hyperparameter_search", X=X, y=y, task="classification", model="knn",
                  param_grid=grid, duplicate_policy="allow").outputs
    assert hs_leak["best_score"] > 0.85 and hs_leak["best_params"] == {"n_neighbors": 1}

    few = run("machine_learning", "model_selection", X=X[:12], y=y[:12], task="classification",
              models=["knn", "ridge"], groups=[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], expect_success=False)
    assert few.status.value == "failed" and any("distinct groups" in e for e in few.errors)


@pytest.mark.acceptance(engine="machine_learning", kind="reference",
                        reference="pure-noise labels: the selected-on-the-same-folds best_score is biased upward by "
                                  "the maximum over many candidates, while nested CV is unbiased for chance (0.5). "
                                  "Reference: an independent sklearn nested loop (GridSearchCV inside StratifiedKFold) "
                                  "on the same data")
def test_nested_cv_removes_selection_optimism(run):
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 5))
    y = rng.integers(0, 2, 120)
    grid = {"n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 25, 31]}
    r = run("machine_learning", "hyperparameter_search", X=X.tolist(), y=y.tolist(), task="classification",
            model="knn", param_grid=grid, nested_folds=5)
    o = r.outputs
    n = o["nested_cv"]
    assert len(n["folds"]) == 5 and len(n["selected_params"]) == 5
    assert len(set(n["inner_seeds"])) == 5  # each outer fold's inner search has its own recorded seed
    assert n["mean"] == pytest.approx(np.mean(n["folds"])) and n["optimism"] == pytest.approx(o["best_score"] - n["mean"])
    assert o["best_score"] > n["mean"]  # selection on the same folds is optimistic
    assert abs(n["mean"] - 0.5) < 0.15  # nested estimate is near chance (sd of a 120-row accuracy ~0.046)
    assert not any("optimistically biased" in w for w in r.warnings)
    # independent nested loop on the same data gives a chance-level estimate too
    ref = [GridSearchCV(KNeighborsClassifier(), grid, cv=StratifiedKFold(5, shuffle=True, random_state=0))
           .fit(X[tr], y[tr]).score(X[te], y[te]) for tr, te in StratifiedKFold(5, shuffle=True, random_state=1).split(X, y)]
    assert abs(np.mean(ref) - 0.5) < 0.15
    plain = run("machine_learning", "hyperparameter_search", X=X.tolist(), y=y.tolist(), task="classification",
                model="knn", param_grid=grid)
    assert "nested_cv" not in plain.outputs and any("optimistically biased" in w for w in plain.warnings)
