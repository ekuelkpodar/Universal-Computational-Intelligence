"""Engine 17 — Machine Learning Engine: supervised learning with cross-validation, clustering,
dimensionality reduction, model comparison, bounded hyperparameter search, permutation importance
and model cards (scikit-learn backend)."""

from __future__ import annotations

import copy
from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array

ModelName = Literal["linear", "ridge", "lasso", "logistic", "random_forest", "gradient_boosting", "svm", "knn", "mlp"]
Scalar = float | int | str | bool | None
MAX_ROWS = 200_000
MAX_FEATURES = 2_000

# Hyperparameters accepted per model (anything else is rejected before reaching scikit-learn).
ALLOWED_PARAMS: dict[str, set[str]] = {
    "linear": {"fit_intercept"},
    "ridge": {"alpha", "fit_intercept"},
    "lasso": {"alpha", "fit_intercept", "max_iter"},
    "logistic": {"C", "penalty", "max_iter", "class_weight", "l1_ratio"},
    "random_forest": {"n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "class_weight"},
    "gradient_boosting": {"n_estimators", "learning_rate", "max_depth", "subsample", "min_samples_leaf"},
    "svm": {"C", "kernel", "gamma", "degree", "epsilon", "class_weight"},
    "knn": {"n_neighbors", "weights", "p"},
    "mlp": {"hidden_layer_sizes", "alpha", "learning_rate_init", "max_iter", "activation"},
}


def _check_params(model: str, params: dict[str, Any]) -> dict[str, Any]:
    bad = set(params) - ALLOWED_PARAMS[model]
    if bad:
        raise InputValidationError(f"hyperparameters {sorted(bad)} not allowed for '{model}'; allowed: {sorted(ALLOWED_PARAMS[model])}")
    out = dict(params)
    if "n_estimators" in out and (not isinstance(out["n_estimators"], int) or not 1 <= out["n_estimators"] <= 2000):
        raise InputValidationError("n_estimators must be an int in [1, 2000]")
    if "hidden_layer_sizes" in out:
        h = out["hidden_layer_sizes"]
        h = [h] if isinstance(h, int) else list(h)
        if not h or len(h) > 5 or any(not isinstance(v, int) or not 1 <= v <= 1024 for v in h):
            raise InputValidationError("hidden_layer_sizes must be up to 5 ints in [1, 1024]")
        out["hidden_layer_sizes"] = tuple(h)
    if "max_iter" in out and (not isinstance(out["max_iter"], int) or out["max_iter"] > 100_000):
        raise InputValidationError("max_iter must be an int <= 100000")
    return out


def _make(model: str, task: str, params: dict[str, Any], seed: int):
    from sklearn import ensemble, linear_model, neighbors, neural_network, svm
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    p = _check_params(model, params)
    clf = task == "classification"
    if model == "linear":
        if clf:
            raise InputValidationError("'linear' is for regression; use 'logistic' for classification")
        est = linear_model.LinearRegression(**p)
    elif model == "ridge":
        est = linear_model.RidgeClassifier(**p) if clf else linear_model.Ridge(**p)
    elif model == "lasso":
        if clf:
            raise InputValidationError("'lasso' is for regression; use 'logistic' with penalty='l1'")
        est = linear_model.Lasso(random_state=seed, **p)
    elif model == "logistic":
        if not clf:
            raise InputValidationError("'logistic' is for classification")
        if p.get("penalty") == "l1":
            p.pop("penalty")
            p.setdefault("l1_ratio", 1.0)
            p["solver"] = "saga"
        elif "penalty" in p:
            pen = p.pop("penalty")
            if pen not in ("l2", None, "none"):
                raise InputValidationError("penalty must be 'l1' or 'l2'")
        p.setdefault("max_iter", 2000)
        est = linear_model.LogisticRegression(random_state=seed, **p)
    elif model == "random_forest":
        est = (ensemble.RandomForestClassifier if clf else ensemble.RandomForestRegressor)(random_state=seed, **p)
    elif model == "gradient_boosting":
        est = (ensemble.GradientBoostingClassifier if clf else ensemble.GradientBoostingRegressor)(random_state=seed, **p)
    elif model == "svm":
        if clf:
            p.pop("epsilon", None)
            est = svm.SVC(random_state=seed, **p)
        else:
            p.pop("class_weight", None)
            est = svm.SVR(**p)
    elif model == "knn":
        est = (neighbors.KNeighborsClassifier if clf else neighbors.KNeighborsRegressor)(**p)
    else:
        p.setdefault("max_iter", 1000)
        est = (neural_network.MLPClassifier if clf else neural_network.MLPRegressor)(random_state=seed, **p)
    _validate_hyperparameters(est, model)
    scaled = model in ("ridge", "lasso", "logistic", "svm", "knn", "mlp")
    return make_pipeline(StandardScaler(), est) if scaled else est


def _validate_hyperparameters(est, model: str) -> None:
    """Run scikit-learn's own parameter constraints now, so a bad value (n_neighbors=0, a negative alpha) is an
    input error naming the parameter rather than a failure deep inside fit or cross-validation."""
    check = getattr(est, "_validate_params", None)  # scikit-learn >= 1.2; without it, fit reports the error
    if check is None:
        return
    try:
        check()
    except (ValueError, TypeError) as e:  # InvalidParameterError subclasses both
        raise InputValidationError(f"invalid hyperparameter for '{model}': {e}") from None


def _xy(X, y, task: str | None) -> tuple[np.ndarray, np.ndarray, list | None]:
    Xa = as_array(X, "X", 2)
    if Xa.shape[0] > MAX_ROWS or Xa.shape[1] > MAX_FEATURES:
        raise InputValidationError(f"X shape {Xa.shape} exceeds limits ({MAX_ROWS} rows, {MAX_FEATURES} features)")
    if y is None:
        return Xa, None, None
    if len(y) != Xa.shape[0]:
        raise InputValidationError("X and y have different numbers of rows")
    if task == "classification":
        classes, ya = np.unique(np.asarray([str(v) for v in y]), return_inverse=True)
        if classes.size < 2:
            raise InputValidationError("classification needs at least two classes")
        return Xa, ya, classes.tolist()
    return Xa, as_array(y, "y", 1), None


def _metrics(task: str, y, yhat, proba=None) -> dict[str, float]:
    from sklearn import metrics as M

    if task == "classification":
        out = {"accuracy": M.accuracy_score(y, yhat), "balanced_accuracy": M.balanced_accuracy_score(y, yhat),
               "f1_macro": M.f1_score(y, yhat, average="macro"), "precision_macro": M.precision_score(y, yhat, average="macro", zero_division=0),
               "recall_macro": M.recall_score(y, yhat, average="macro")}
        if proba is not None and proba.shape[1] == 2 and len(np.unique(y)) == 2:
            out["roc_auc"] = M.roc_auc_score(y, proba[:, 1])
        return {k: float(v) for k, v in out.items()}
    return {"r2": float(M.r2_score(y, yhat)), "rmse": float(np.sqrt(M.mean_squared_error(y, yhat))),
            "mae": float(M.mean_absolute_error(y, yhat))}


def _feature_names(names: list[str] | None, d: int) -> list[str]:
    if names is None:
        return [f"x{i}" for i in range(d)]
    if len(names) != d:
        raise InputValidationError(f"feature_names has {len(names)} entries for {d} features")
    return names


def _row_groups(X: np.ndarray, groups, policy: str):
    """(group ids or None, source, number of rows that duplicate an earlier row)."""
    _, first, inv = np.unique(X, axis=0, return_index=True, return_inverse=True)
    n_dup = int(X.shape[0] - first.size)
    if groups is not None:
        if len(groups) != X.shape[0]:
            raise InputValidationError(f"groups has {len(groups)} entries for {X.shape[0]} rows")
        return np.unique(np.asarray([str(g) for g in groups]), return_inverse=True)[1], "groups", n_dup
    if policy == "group" and n_dup:
        return inv.ravel(), "identical_feature_rows", n_dup
    return None, None, n_dup


def _cv(task: str, k: int, seed: int):
    from sklearn.model_selection import KFold, StratifiedKFold

    return StratifiedKFold(k, shuffle=True, random_state=seed) if task == "classification" else KFold(k, shuffle=True, random_state=seed)


class _Base(Inputs):
    X: list[list[float]] = Field(..., description="feature matrix (rows = samples)")
    feature_names: list[str] | None = None


class _Grouped(Inputs):
    groups: list[str | int] | None = Field(None, description="entity id per row; rows of one entity are kept in the same "
                                           "CV fold (entity-disjoint evaluation)")
    duplicate_policy: Literal["group", "allow"] = Field(
        "group", description="without `groups`: 'group' keeps identical feature rows in one fold so duplicates cannot "
                             "leak between training and evaluation; 'allow' splits rows independently")


def _grouped_cv(task: str, k: int, seed: int, X: np.ndarray, groups, policy: str):
    """(splitter, group ids or None, grouping report) for cross-validation over all rows."""
    g, source, n_dup = _row_groups(X, groups, policy)
    report = {"source": source, "n_groups": int(np.unique(g).size) if g is not None else None,
              "n_duplicate_rows": n_dup, "split": "entity-disjoint" if g is not None else "row-wise"}
    if g is None:
        return _cv(task, k, seed), None, report
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    if np.unique(g).size < k:
        raise InputValidationError(f"only {np.unique(g).size} distinct groups for {k} folds")
    splitter = (StratifiedGroupKFold(k, shuffle=True, random_state=seed) if task == "classification"
                else GroupKFold(k, shuffle=True, random_state=seed))
    return splitter, g, report


class SupervisedInputs(_Base):
    y: list[Scalar] = Field(..., description="targets: class labels (classification) or numbers (regression)")
    task: Literal["classification", "regression"]
    model: ModelName = "random_forest"
    params: dict[str, Scalar | list[int]] = Field({}, description="whitelisted hyperparameters for the chosen model")
    test_size: float = Field(0.25, gt=0, lt=0.9)
    cv_folds: int = Field(5, ge=2, le=20)
    X_predict: list[list[float]] | None = Field(None, description="optional new rows to predict")
    intended_use: str = Field("", max_length=2000, description="free text recorded in the model card")
    groups: list[str | int] | None = Field(None, description="entity id per row; rows of one entity are kept in the same "
                                           "split and CV fold (entity-disjoint evaluation)")
    duplicate_policy: Literal["group", "allow"] = Field(
        "group", description="without `groups`: 'group' keeps identical feature rows together so duplicates cannot "
                             "leak between training and evaluation; 'allow' splits rows independently")

    @field_validator("params")
    @classmethod
    def _small(cls, v):
        if len(v) > 20:
            raise ValueError("too many hyperparameters")
        return v


class ClusterInputs(_Base):
    method: Literal["kmeans", "dbscan", "agglomerative", "gmm"] = "kmeans"
    n_clusters: int = Field(3, ge=2, le=200)
    eps: float = Field(0.5, gt=0)
    min_samples: int = Field(5, ge=1, le=1000)
    linkage: Literal["ward", "complete", "average", "single"] = "ward"
    standardize: bool = True


class DimRedInputs(_Base):
    method: Literal["pca", "tsne", "isomap"] = "pca"
    n_components: int = Field(2, ge=1, le=100)
    perplexity: float = Field(30.0, gt=1, le=100)
    n_neighbors: int = Field(10, ge=2, le=200)
    standardize: bool = True


class SelectionInputs(_Base, _Grouped):
    y: list[Scalar]
    task: Literal["classification", "regression"]
    models: list[ModelName] = Field(["ridge", "random_forest", "gradient_boosting", "knn"], min_length=2, max_length=9)
    cv_folds: int = Field(5, ge=2, le=20)


class SearchInputs(_Base, _Grouped):
    y: list[Scalar]
    task: Literal["classification", "regression"]
    model: ModelName = "random_forest"
    param_grid: dict[str, list[Scalar | list[int]]] = Field(..., description="hyperparameter -> candidate values")
    search: Literal["grid", "random"] = "grid"
    n_iter: int = Field(20, ge=1, le=100)
    cv_folds: int = Field(5, ge=2, le=10)
    nested_folds: int | None = Field(None, ge=2, le=10, description="if set, nested CV: the whole search is rerun "
                                     "inside each of this many outer training folds and scored on the outer "
                                     "held-out fold, giving a performance estimate not biased by the selection")


class ImportanceInputs(_Base):
    y: list[Scalar]
    task: Literal["classification", "regression"]
    model: ModelName = "random_forest"
    params: dict[str, Scalar | list[int]] = {}
    test_size: float = Field(0.3, gt=0, lt=0.9)
    n_repeats: int = Field(10, ge=1, le=100)


class MachineLearningEngine(Engine):
    id = "machine_learning"
    number = 17
    name = "Machine Learning Engine"
    description = ("Supervised learning (linear, ridge, lasso, logistic, random forest, gradient boosting, SVM, kNN, MLP) "
                   "with held-out and cross-validated metrics, clustering with internal validity indices, dimensionality "
                   "reduction, cross-validated model comparison, bounded hyperparameter search, permutation importance "
                   "and structured model cards.")
    subsystem = "learning"
    domains = ["biology", "medicine", "materials", "finance", "engineering", "social-science", "climate"]
    primary_packages = ["scikit-learn", "numpy"]
    optional_packages = ["torch", "torch_geometric", "xgboost", "lightgbm", "shap"]
    data_modalities = ["tabular", "feature-matrices"]
    assumptions = ["Rows are i.i.d. samples; random K-fold CV is invalid for time series or grouped data.",
                   "Features are numeric (encode categorical variables beforehand)."]
    limitations = [f"In-memory data only: at most {MAX_ROWS} rows and {MAX_FEATURES} features.",
                   "Hyperparameters are restricted to a per-model whitelist.",
                   "No deep learning or graph neural networks (planned via torch adapters).",
                   "Permutation importance measures predictive reliance, not causal effect."]
    planned = ["PyTorch deep learning adapter", "graph neural networks (torch_geometric)", "SHAP explanations",
               "time-series / grouped cross-validation", "categorical feature encoding pipeline", "conformal prediction intervals"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("make_classification(n=600, 8 features, 4 informative, seed 0): random forest test accuracy > 0.85; "
                 "linear regression on y = 3 x0 - 2 x1 + 0.5 x2 + noise recovers coefficients within 0.05.")

    # ------------------------------------------------------------- supervised
    @algorithm("supervised", deterministic=False, inputs=SupervisedInputs, capabilities=["classification", "regression", "cross_validation", "model_card"],
               backend="scikit-learn", requires=["sklearn"], complexity="model dependent (e.g. RF O(T n log n d))",
               assumptions=["i.i.d. samples", "test split is representative of deployment data"])
    def supervised(self, p: SupervisedInputs, ctx) -> Out:
        """Train a model with a held-out test split and K-fold CV; returns metrics, importances and a model card."""
        from sklearn.base import clone
        from sklearn.metrics import confusion_matrix
        from sklearn.model_selection import cross_validate, train_test_split

        X, y, classes = _xy(p.X, p.y, p.task)
        names = _feature_names(p.feature_names, X.shape[1])
        seed = int(ctx.rng().integers(2**31 - 1))
        est = _make(p.model, p.task, p.params, seed)
        g, g_source, n_dup = _row_groups(X, p.groups, p.duplicate_policy)
        if g is not None and np.unique(g).size < 2:
            raise InputValidationError(f"all rows fall in one group ({g_source}), so no train/test split keeps groups "
                                       "apart; identical rows cannot be both trained and tested on")
        scoring = ["accuracy", "f1_macro"] if p.task == "classification" else ["r2", "neg_root_mean_squared_error"]
        if g is None:
            strat = y if p.task == "classification" and np.min(np.bincount(y)) >= 2 else None
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=p.test_size, random_state=seed, stratify=strat)
            if len(ytr) < p.cv_folds:
                raise InputValidationError("not enough training rows for the requested cv_folds")
            ctx.progress(0.1, "cross-validation")
            cv = cross_validate(clone(est), Xtr, ytr, cv=_cv(p.task, p.cv_folds, seed), scoring=scoring)
        else:
            from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold

            tr, te = next(GroupShuffleSplit(1, test_size=p.test_size, random_state=seed).split(X, y, g))
            Xtr, Xte, ytr, yte, gtr = X[tr], X[te], y[tr], y[te], g[tr]
            if np.unique(gtr).size < p.cv_folds:
                raise InputValidationError(f"only {np.unique(gtr).size} distinct groups in the training split for "
                                           f"{p.cv_folds} folds")
            ctx.progress(0.1, "cross-validation (entity-disjoint)")
            splitter = (StratifiedGroupKFold(p.cv_folds, shuffle=True, random_state=seed) if p.task == "classification"
                        else GroupKFold(p.cv_folds, shuffle=True, random_state=seed))
            cv = cross_validate(clone(est), Xtr, ytr, cv=splitter, groups=gtr, scoring=scoring)
        ctx.progress(0.7, "fitting")
        est.fit(Xtr, ytr)
        proba = est.predict_proba(Xte) if hasattr(est, "predict_proba") and p.task == "classification" else None
        test_m = _metrics(p.task, yte, est.predict(Xte), proba)
        train_m = _metrics(p.task, ytr, est.predict(Xtr))
        cv_summary = {k.replace("test_", ""): {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "folds": v}
                      for k, v in cv.items() if k.startswith("test_")}
        res: dict = {"task": p.task, "model": p.model, "n_train": len(ytr), "n_test": len(yte), "n_features": X.shape[1],
                     "train_metrics": train_m, "test_metrics": test_m, "cv_metrics": cv_summary, "seed": seed,
                     "grouping": {"source": g_source, "n_groups": int(np.unique(g).size) if g is not None else None,
                                  "n_duplicate_rows": n_dup,
                                  "split": "entity-disjoint" if g is not None else "row-wise"}}
        final = est.steps[-1][1] if hasattr(est, "steps") else est
        if hasattr(final, "feature_importances_"):
            res["feature_importances"] = dict(zip(names, map(float, final.feature_importances_), strict=True))
        if hasattr(final, "coef_"):
            coef = np.asarray(final.coef_)
            res["coefficients"] = (dict(zip(names, coef.ravel().tolist(), strict=True)) if coef.ndim == 1 or coef.shape[0] == 1
                                   else {str(classes[i] if classes else i): dict(zip(names, row.tolist(), strict=True))
                                         for i, row in enumerate(coef)})
            res["intercept"] = np.asarray(final.intercept_).tolist()
            if hasattr(est, "steps"):
                res["coefficients_note"] = "coefficients refer to standardized features (StandardScaler in pipeline)"
        if p.task == "classification":
            res["classes"] = classes
            res["confusion_matrix"] = confusion_matrix(yte, est.predict(Xte), labels=list(range(len(classes))))
        if p.X_predict is not None:
            Xp = as_array(p.X_predict, "X_predict", 2)
            if Xp.shape[1] != X.shape[1]:
                raise InputValidationError("X_predict has the wrong number of features")
            pred = est.predict(Xp)
            res["predictions"] = [classes[int(i)] for i in pred] if classes else pred
        key = "accuracy" if p.task == "classification" else "r2"
        gap = train_m[key] - test_m[key]
        res["model_card"] = {
            "model": p.model, "backend": "scikit-learn", "task": p.task, "hyperparameters": p.params,
            "intended_use": p.intended_use or "Not specified by the requester.",
            "training_data": {"n_samples": int(X.shape[0]), "n_features": int(X.shape[1]), "feature_names": names,
                              "classes": classes, "test_fraction": p.test_size},
            "evaluation": {"held_out": test_m, "cross_validation": {k: v["mean"] for k, v in cv_summary.items()}},
            "limitations": ["Performance estimates assume future data follow the training distribution.",
                            "Associations learned are not causal effects.",
                            "No fairness or subgroup evaluation was performed."],
            "reproducibility": {"seed": seed, "split": ("random train/test split, stratified for classification"
                                                        if g is None else f"entity-disjoint split and CV ({g_source})")},
        }
        out = Out(res)
        if g_source == "identical_feature_rows":
            out.warnings.append(f"{n_dup} rows duplicate an earlier row; identical rows were kept in the same split and "
                                "fold (duplicate_policy='group') so they cannot leak between training and evaluation")
        elif n_dup and g is None:
            out.warnings.append(f"{n_dup} rows duplicate an earlier row and were split independently "
                                "(duplicate_policy='allow'): CV and test scores may be optimistic")
        cvk = cv_summary[key]
        out.uncertainty.append(UncertaintyEstimate(quantity=f"cv_{key}", estimate=cvk["mean"], std=cvk["std"],
                                                   kind="ensemble_spread", source="epistemic", method=f"{p.cv_folds}-fold CV",
                                                   interpretation="Spread of the metric across CV folds (not a formal CI)."))
        out.check("generalization_gap_small", gap < 0.15, gap, severity="warning")
        if gap >= 0.15:
            out.warnings.append(f"Train-test gap of {gap:.3f} in {key} suggests overfitting.")
        if "feature_importances" in res:
            imp = res["feature_importances"]
            out.visualizations.append(viz.bar("Impurity-based feature importance", list(imp), list(imp.values()), "importance"))
        if p.task == "classification":
            out.visualizations.append(viz.heatmap("Confusion matrix (test)", res["confusion_matrix"].tolist(), classes, classes,
                                                  colorscale="Blues"))
        else:
            out.visualizations.append(viz.scatter("Predicted vs observed (test)", yte.tolist(), est.predict(Xte).tolist(),
                                                  xlabel="observed", ylabel="predicted"))
        return out

    # ------------------------------------------------------------- clustering
    @algorithm("clustering", deterministic=False, inputs=ClusterInputs, capabilities=["clustering", "unsupervised_learning"],
               backend="scikit-learn (KMeans, DBSCAN, AgglomerativeClustering, GaussianMixture)", requires=["sklearn"],
               complexity="kmeans O(n k d iter); agglomerative O(n^2)", assumptions=["Distance in (standardized) feature space is meaningful"])
    def clustering(self, p: ClusterInputs, ctx) -> Out:
        """Cluster rows and report silhouette, Calinski-Harabasz and Davies-Bouldin indices."""
        from sklearn import cluster, metrics, mixture
        from sklearn.preprocessing import StandardScaler

        X, _, _ = _xy(p.X, None, None)
        if p.method == "agglomerative" and X.shape[0] > 20_000:
            raise InputValidationError("agglomerative clustering limited to 20000 rows")
        Z = StandardScaler().fit_transform(X) if p.standardize else X
        seed = int(ctx.rng().integers(2**31 - 1))
        res: dict = {"method": p.method}
        if p.method == "kmeans":
            from threadpoolctl import threadpool_limits

            # one OpenMP thread: scikit-learn's threaded k-means sums in an order that varies with load, so the
            # same seed gave inertia differing in the last bit (7 of 24 parallel runs), and a different result hash
            with threadpool_limits(limits=1, user_api="openmp"):
                m = cluster.KMeans(p.n_clusters, n_init=10, random_state=seed).fit(Z)
            labels = m.labels_
            res["inertia"] = float(m.inertia_)
            res["centers"] = m.cluster_centers_
        elif p.method == "dbscan":
            labels = cluster.DBSCAN(eps=p.eps, min_samples=p.min_samples).fit_predict(Z)
            res["n_noise"] = int(np.sum(labels == -1))
        elif p.method == "agglomerative":
            labels = cluster.AgglomerativeClustering(p.n_clusters, linkage=p.linkage).fit_predict(Z)
        else:
            g = mixture.GaussianMixture(p.n_clusters, random_state=seed, n_init=3).fit(Z)
            labels = g.predict(Z)
            res.update(bic=float(g.bic(Z)), aic=float(g.aic(Z)), converged=bool(g.converged_), weights=g.weights_,
                       membership_probabilities=g.predict_proba(Z)[:5000])
        uniq = sorted(set(labels.tolist()) - {-1})
        names = _feature_names(p.feature_names, X.shape[1])
        if "centers" in res:
            res["centers_space"] = "standardized" if p.standardize else "original"
        # per-cluster feature means in the original units (noise points excluded), labelled by feature name
        res["feature_names"] = names
        res["cluster_profiles"] = {str(k): dict(zip(names, X[labels == k].mean(0).tolist(), strict=True)) for k in uniq}
        res.update(labels=labels, n_clusters_found=len(uniq),
                   cluster_sizes={str(k): int(np.sum(labels == k)) for k in sorted(set(labels.tolist()))})
        out = Out(res)
        mask = labels != -1
        if len(uniq) >= 2 and mask.sum() > len(uniq):
            sample = min(int(mask.sum()), 5000)
            res["silhouette"] = float(metrics.silhouette_score(Z[mask], labels[mask], sample_size=sample, random_state=seed))
            res["calinski_harabasz"] = float(metrics.calinski_harabasz_score(Z[mask], labels[mask]))
            res["davies_bouldin"] = float(metrics.davies_bouldin_score(Z[mask], labels[mask]))
            out.check("silhouette_positive", res["silhouette"] > 0, res["silhouette"], severity="warning")
        else:
            out.warnings.append("Fewer than two clusters found; validity indices are undefined.")
        out.warnings.append("Clusters are a property of the algorithm, its parameters and the feature scaling; they are not "
                            "evidence of natural groups without external validation.")
        P = Z[:, :2] if Z.shape[1] >= 2 else np.column_stack([Z[:, 0], np.zeros(len(Z))])
        axes = " vs ".join(names[:2]) + (" (standardized)" if p.standardize else "")
        out.visualizations.append(viz.scatter(f"Clusters: {axes}", P[:5000, 0].tolist(), P[:5000, 1].tolist(),
                                              color=labels[:5000].tolist()))
        return out

    @algorithm("dimensionality_reduction", deterministic=False, inputs=DimRedInputs, capabilities=["dimensionality_reduction", "pca", "manifold_learning"],
               backend="scikit-learn (PCA, TSNE, Isomap)", requires=["sklearn"], complexity="PCA O(n d^2); t-SNE O(n log n) per iter")
    def dimensionality_reduction(self, p: DimRedInputs, ctx) -> Out:
        """Low-dimensional embedding; PCA reports explained variance and loadings."""
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE, Isomap
        from sklearn.preprocessing import StandardScaler

        X, _, _ = _xy(p.X, None, None)
        names = _feature_names(p.feature_names, X.shape[1])
        if p.n_components > min(X.shape):
            raise InputValidationError("n_components must be <= min(n_samples, n_features)")
        Z = StandardScaler().fit_transform(X) if p.standardize else X
        seed = int(ctx.rng().integers(2**31 - 1))
        res: dict = {"method": p.method, "n_components": p.n_components}
        out = Out(res)
        if p.method == "pca":
            m = PCA(p.n_components, random_state=seed).fit(Z)
            E = m.transform(Z)
            res.update(explained_variance_ratio=m.explained_variance_ratio_, cumulative_explained_variance=np.cumsum(m.explained_variance_ratio_),
                       singular_values=m.singular_values_,
                       loadings={f"PC{i + 1}": dict(zip(names, m.components_[i].tolist(), strict=True)) for i in range(p.n_components)})
            out.visualizations.append(viz.bar("Explained variance ratio", [f"PC{i + 1}" for i in range(p.n_components)],
                                              m.explained_variance_ratio_.tolist(), "fraction"))
        elif p.method == "tsne":
            if X.shape[0] > 5000:
                raise InputValidationError("t-SNE limited to 5000 rows")
            if p.perplexity >= X.shape[0]:
                raise InputValidationError("perplexity must be smaller than the number of samples")
            if p.n_components > 3:
                raise InputValidationError("t-SNE supports n_components <= 3")
            tsne = TSNE(p.n_components, perplexity=p.perplexity, random_state=seed, init="pca")
            E = tsne.fit_transform(Z)
            res["kl_divergence"] = float(tsne.kl_divergence_)
            out.warnings.append("t-SNE preserves local neighbourhoods only; inter-cluster distances and cluster sizes are not meaningful.")
        else:
            if X.shape[0] > 10_000:
                raise InputValidationError("Isomap limited to 10000 rows")
            iso = Isomap(n_neighbors=min(p.n_neighbors, X.shape[0] - 1), n_components=p.n_components)
            E = iso.fit_transform(Z)
            res["reconstruction_error"] = float(iso.reconstruction_error())
        res["embedding"] = E[:10000]
        if E.shape[1] >= 2:
            out.visualizations.append(viz.scatter(f"{p.method.upper()} embedding", E[:5000, 0].tolist(), E[:5000, 1].tolist(),
                                                  xlabel="dim 1", ylabel="dim 2"))
        return out

    # ------------------------------------------------------------- selection
    @algorithm("model_selection", deterministic=False, inputs=SelectionInputs, capabilities=["automated_model_selection", "cross_validation"],
               backend="scikit-learn cross_val_score", requires=["sklearn"], complexity="sum over models of CV cost")
    def model_selection(self, p: SelectionInputs, ctx) -> Out:
        """Compare candidate models with identical K-fold splits and rank by mean CV score."""
        from sklearn.model_selection import cross_val_score

        X, y, classes = _xy(p.X, p.y, p.task)
        seed = int(ctx.rng().integers(2**31 - 1))
        cv, g, grouping = _grouped_cv(p.task, p.cv_folds, seed, X, p.groups, p.duplicate_policy)
        scoring = "accuracy" if p.task == "classification" else "r2"
        rows = []
        for i, m in enumerate(p.models):
            ctx.check_cancelled()
            ctx.progress(i / len(p.models), f"evaluating {m}")
            try:
                est = _make(m, p.task, {}, seed)
            except InputValidationError as exc:
                rows.append({"model": m, "error": str(exc)})
                continue
            s = cross_val_score(est, X, y, cv=cv, scoring=scoring, groups=g)
            rows.append({"model": m, "mean": float(s.mean()), "std": float(s.std(ddof=1)), "folds": s})
        ok = sorted([r for r in rows if "mean" in r], key=lambda r: -r["mean"])
        if not ok:
            raise InputValidationError("no candidate model is applicable to this task")
        best = ok[0]
        for r in ok:
            r["within_one_se_of_best"] = bool(r["mean"] >= best["mean"] - best["std"] / np.sqrt(p.cv_folds))
        out = Out({"scoring": scoring, "ranking": ok, "skipped": [r for r in rows if "error" in r], "best_model": best["model"],
                   "cv_folds": p.cv_folds, "classes": classes, "grouping": grouping,
                   "feature_names": _feature_names(p.feature_names, X.shape[1])})
        if grouping["n_duplicate_rows"] and g is None:
            out.warnings.append(f"{grouping['n_duplicate_rows']} rows duplicate an earlier row and were split independently "
                                "(duplicate_policy='allow'): CV scores may be optimistic.")
        out.warnings.append("Models within one standard error of the best are statistically hard to distinguish; prefer the simplest.")
        out.visualizations.append(viz.bar(f"CV {scoring} by model", [r["model"] for r in ok], [r["mean"] for r in ok], scoring))
        return out

    @algorithm("hyperparameter_search", deterministic=False, inputs=SearchInputs, capabilities=["hyperparameter_optimization", "cross_validation"],
               backend="scikit-learn GridSearchCV / RandomizedSearchCV", requires=["sklearn"],
               complexity="O(candidates * folds * fit cost)")
    def hyperparameter_search(self, p: SearchInputs, ctx) -> Out:
        """Bounded grid or random search over whitelisted hyperparameters with K-fold CV."""
        from sklearn.base import clone
        from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

        X, y, classes = _xy(p.X, p.y, p.task)
        for k, v in p.param_grid.items():
            if not v:
                raise InputValidationError(f"empty candidate list for '{k}'")
            for val in v:
                _make(p.model, p.task, {k: tuple(val) if isinstance(val, list) else val}, 0)  # whitelist + ranges
        n_comb = int(np.prod([len(v) for v in p.param_grid.values()]))
        if p.search == "grid" and n_comb > 200:
            raise InputValidationError(f"grid has {n_comb} combinations (> 200); use search='random'")
        seed = int(ctx.rng().integers(2**31 - 1))
        est = _make(p.model, p.task, {}, seed)
        prefix = f"{est.steps[-1][0]}__" if hasattr(est, "steps") else ""
        grid = {prefix + k: [tuple(x) if isinstance(x, list) else x for x in v] for k, v in p.param_grid.items()}
        scoring = "accuracy" if p.task == "classification" else "r2"
        cv, g, grouping = _grouped_cv(p.task, p.cv_folds, seed, X, p.groups, p.duplicate_policy)
        def _search(cv=cv, rs=seed):
            if p.search == "grid":
                return GridSearchCV(clone(est), grid, cv=cv, scoring=scoring)
            return RandomizedSearchCV(clone(est), grid, n_iter=min(p.n_iter, n_comb), cv=cv, scoring=scoring,
                                      random_state=rs)

        s = _search()
        s.fit(X, y, groups=g)
        cr = s.cv_results_
        table = [{"params": {k.removeprefix(prefix): v for k, v in prm.items()}, "mean": float(m), "std": float(sd), "rank": int(r)}
                 for prm, m, sd, r in zip(cr["params"], cr["mean_test_score"], cr["std_test_score"], cr["rank_test_score"], strict=True)]
        table.sort(key=lambda r: r["rank"])
        out = Out({"best_params": {k.removeprefix(prefix): v for k, v in s.best_params_.items()}, "best_score": float(s.best_score_),
                   "scoring": scoring, "n_candidates": len(table), "results": table[:200], "classes": classes,
                   "grouping": grouping})
        if grouping["n_duplicate_rows"] and g is None:
            out.warnings.append(f"{grouping['n_duplicate_rows']} rows duplicate an earlier row and were split independently "
                                "(duplicate_policy='allow'): CV scores may be optimistic.")
        if p.nested_folds is None:
            out.warnings.append("best_score is optimistically biased (selected on the same folds); set nested_folds "
                                "for a nested-CV estimate, or use a held-out set.")
            return out
        from sklearn.metrics import get_scorer

        outer, _, _ = _grouped_cv(p.task, p.nested_folds, seed + 1, X, p.groups, p.duplicate_policy)
        scorer = get_scorer(scoring)
        folds, chosen, inner_seeds = [], [], []
        for i, (tr, te) in enumerate(outer.split(X, y, g)):
            ctx.check_cancelled()
            ctx.progress(0.5 + 0.5 * i / p.nested_folds, f"nested CV outer fold {i + 1}")
            gtr = g[tr] if g is not None else None
            if gtr is not None and np.unique(gtr).size < p.cv_folds:
                raise InputValidationError(f"outer fold {i + 1} has only {np.unique(gtr).size} groups for "
                                           f"{p.cv_folds} inner folds")
            # each outer fold gets its own recorded seed for the inner splitter and random search
            s_i = int(np.random.SeedSequence([seed, 2, i]).generate_state(1)[0] % (2**31 - 1))
            inner_cv = copy.copy(cv)
            if getattr(inner_cv, "shuffle", False):
                inner_cv.random_state = s_i
            inner = _search(inner_cv, s_i)
            inner_seeds.append(s_i)
            inner.fit(X[tr], y[tr], groups=gtr)  # selection sees the outer training fold only
            folds.append(float(scorer(inner.best_estimator_, X[te], y[te])))
            chosen.append({k.removeprefix(prefix): v for k, v in inner.best_params_.items()})
        f = np.asarray(folds)
        out.outputs["nested_cv"] = {"outer_folds": p.nested_folds, "mean": float(f.mean()),
                                    "std": float(f.std(ddof=1)), "folds": folds, "selected_params": chosen,
                                    "inner_seeds": inner_seeds,
                                    "optimism": float(s.best_score_ - f.mean())}
        if len({str(c) for c in chosen}) > 1:
            out.warnings.append("The selected hyperparameters differ between outer folds: the choice is unstable.")
        return out

    @algorithm("permutation_importance", deterministic=False, inputs=ImportanceInputs, capabilities=["explainability", "feature_importance"],
               backend="sklearn.inspection.permutation_importance", requires=["sklearn"],
               complexity="O(n_repeats * d * predict cost)",
               assumptions=["Correlated features share importance (permuting one leaves its correlate informative)"])
    def permutation_importance(self, p: ImportanceInputs, ctx) -> Out:
        """Held-out permutation importance (mean +/- std over repeats) for a fitted model."""
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split

        X, y, classes = _xy(p.X, p.y, p.task)
        names = _feature_names(p.feature_names, X.shape[1])
        seed = int(ctx.rng().integers(2**31 - 1))
        est = _make(p.model, p.task, p.params, seed)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=p.test_size, random_state=seed)
        est.fit(Xtr, ytr)
        scoring = "accuracy" if p.task == "classification" else "r2"
        r = permutation_importance(est, Xte, yte, n_repeats=p.n_repeats, random_state=seed, scoring=scoring)
        order = np.argsort(-r.importances_mean)
        imp = [{"feature": names[i], "mean": float(r.importances_mean[i]), "std": float(r.importances_std[i])} for i in order]
        out = Out({"importances": imp, "scoring": scoring, "baseline_test_score": float(est.score(Xte, yte)) if p.task == "regression"
                   else float(np.mean(est.predict(Xte) == yte)), "n_repeats": p.n_repeats, "classes": classes})
        for it in imp[:20]:
            out.uncertainty.append(UncertaintyEstimate(quantity=f"importance[{it['feature']}]", estimate=it["mean"], std=it["std"],
                                                       kind="ensemble_spread", source="numerical", method="permutation repeats",
                                                       interpretation="Spread of the score drop over random permutations of the feature."))
        out.warnings.append("Permutation importance measures how much the model relies on a feature for prediction, not causal influence.")
        out.visualizations.append(viz.bar("Permutation importance", [i["feature"] for i in imp], [i["mean"] for i in imp], f"drop in {scoring}"))
        return out

