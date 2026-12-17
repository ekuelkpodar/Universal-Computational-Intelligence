# Engine 17 — Machine Learning Engine (`machine_learning`)

## Problem solved
Reproducible, honestly evaluated machine learning on tabular feature matrices: supervised models with
held-out and cross-validated metrics, clustering with validity indices, dimensionality reduction,
model comparison, bounded hyperparameter search, permutation importance and model cards.

## Scientific & mathematical foundations
- Empirical risk minimization with generalization estimated on a held-out split (stratified for
  classification) and K-fold cross-validation on the training part.
- Models: ordinary least squares, ridge (L2), lasso (L1), logistic regression, random forests,
  gradient boosting, support vector machines, k-nearest neighbours, multilayer perceptrons. Scale-
  sensitive models are wrapped in a `StandardScaler` pipeline (coefficients refer to standardized features).
- Clustering: k-means (Lloyd, 10 restarts), DBSCAN, agglomerative (Ward/complete/average/single),
  Gaussian mixtures (EM, AIC/BIC); internal indices: silhouette, Calinski–Harabasz, Davies–Bouldin.
- Dimensionality reduction: PCA (explained variance, loadings), t-SNE (local structure only), Isomap
  (geodesic distances).
- Model selection on identical folds with the one-standard-error rule; grid/random search with
  nested-CV caveat; permutation importance as the drop in held-out score.

## Algorithms
| id | backend | status |
|---|---|---|
| `supervised` | scikit-learn | implemented |
| `clustering` | scikit-learn | implemented |
| `dimensionality_reduction` | scikit-learn (PCA, TSNE, Isomap) | implemented |
| `model_selection` | scikit-learn cross_val_score | implemented |
| `hyperparameter_search` | GridSearchCV / RandomizedSearchCV | implemented |
| `permutation_importance` | sklearn.inspection | implemented |

All algorithms declare `requires=["sklearn"]`.

## Package integrations
scikit-learn (optional extra `machine-learning`). PyTorch, torch_geometric, XGBoost, LightGBM and SHAP
are planned/optional and not used.

## Inputs
`X` as a list of rows (numeric), `y` labels (strings/ints for classification, numbers for regression),
optional `feature_names`. Hyperparameters go in `params` and are validated against a per-model
whitelist (e.g. `n_estimators`, `max_depth`, `C`, `alpha`, `n_neighbors`, `hidden_layer_sizes`).
Limits: 200 000 rows, 2 000 features, grid ≤ 200 combinations, random search ≤ 100 draws.

## Output interpretation
`supervised` returns `train_metrics`, `test_metrics`, `cv_metrics` (mean, sd, per fold), importances
or coefficients, a confusion matrix and `model_card` (intended use, data, evaluation, limitations,
reproducibility). A large train–test gap is flagged as overfitting. Best-score from searches is
optimistically biased. Cluster labels are algorithm outputs, not evidence of natural groups.

## Assumptions
i.i.d. rows (random K-fold is invalid for time series or grouped data), numeric features, a test split
representative of deployment data.

## Computational complexity
Model dependent: random forest O(T n log n · d), kNN prediction O(n d), SVM O(n²–n³), k-means
O(n k d iter), agglomerative O(n²) memory, t-SNE O(n log n) per iteration.

## Known limitations
No deep learning, GNNs, categorical encoding pipeline, time-series/grouped CV, SHAP or conformal
prediction. Permutation importance measures reliance, not causal effect.

## Example use cases
- Classify samples with a random forest and report a model card for review.
- Compare linear vs nonlinear regressors with identical CV folds.
- Reduce a 20-dimensional dataset with PCA and check how many components explain 90% variance.

```json
{"engine_id": "machine_learning", "algorithm_id": "supervised", "seed": 0,
 "inputs": {"X": [[0.1, 1.2], [0.4, 0.9], [1.5, 0.2], [1.7, 0.1], [0.2, 1.0], [1.6, 0.3]],
            "y": ["a", "a", "b", "b", "a", "b"]},
 "parameters": {"task": "classification", "model": "logistic", "test_size": 0.33, "cv_folds": 2}}
```

## Validation benchmark
`make_classification(n=600, 8 features, 4 informative, seed 0)`: random forest test and CV accuracy
> 0.85 and identical metrics on re-run with the same seed; linear regression on
`y = 3x₀ − 2x₁ + 0.5x₂ + N(0, 0.1²)` recovers coefficients within 0.05; three Gaussian blobs are
recovered by k-means/agglomerative/GMM (silhouette > 0.6) and DBSCAN
(`tests/engines/test_machine_learning.py`).

## Implementation status
Implemented: all algorithms above. Planned: PyTorch deep learning, GNNs, SHAP, time-series/grouped CV,
categorical encoding, conformal prediction intervals.
