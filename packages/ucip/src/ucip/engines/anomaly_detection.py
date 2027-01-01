"""Engine 34 — Anomaly Detection Engine: univariate statistical tests, multivariate detectors (scikit-learn and PyOD),
ensembles, time-series anomalies (robust rolling scores, STL residuals, seasonal-hybrid ESD), contextual and collective
(discord) anomalies, graph anomalies (OddBall egonets), streaming detectors (EWMA, CUSUM), change points (ruptures)
with regime summaries, and distribution drift (KS, PSI, MMD).

All detectors return scores where larger means more anomalous, a threshold, binary labels, per-alert explanations and,
when ground-truth labels are supplied, precision / recall / F1 / ROC-AUC.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal

import networkx as nx
import numpy as np
from pydantic import Field
from scipy import stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Obs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.core.systems import GraphInput
from ucip.engines._shared import as_array, downsample

MAD_SCALE = 1.4826


# ============================================================================ helpers
def robust_z(x: np.ndarray, center: float | None = None, scale: float | None = None) -> np.ndarray:
    med = np.median(x) if center is None else center
    mad = MAD_SCALE * np.median(np.abs(x - med)) if scale is None else scale
    if mad <= 0:
        mad = 1.2533 * np.mean(np.abs(x - med)) or 1.0  # mean absolute deviation fallback
    return (x - med) / mad


def _runs(b: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True as (start, end) with end inclusive."""
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist(), strict=True))


def event_metrics(pred: np.ndarray, y: np.ndarray, tolerance: int = 0) -> dict[str, Any]:
    """Event-level scores, in index order: an event is a maximal run of positive labels and is detected when at
    least one alarm falls inside it or within ``tolerance`` samples after its end (delay = first alarm - event
    start); an alarm run is false when it overlaps no such tolerance-extended event window."""
    events, alarm_runs = _runs(y == 1), _runs(pred == 1)
    windows = [(a, min(b + tolerance, len(pred) - 1)) for a, b in events]
    per_event, delays = [], []
    for (a, b), (_, bw) in zip(events, windows, strict=True):
        hits = np.flatnonzero(pred[a:bw + 1])
        delay = int(hits[0]) if hits.size else None
        per_event.append({"start": a, "end": b, "detected": delay is not None, "delay": delay})
        if delay is not None:
            delays.append(delay)
    false_runs = [r for r in alarm_runs if not any(r[0] <= b and a <= r[1] for a, b in windows)]
    return {"n_events": len(events), "events_detected": len(delays),
            "event_recall": len(delays) / len(events) if events else None,
            "n_alarm_runs": len(alarm_runs), "false_alarm_runs": len(false_runs),
            "event_precision": (len(alarm_runs) - len(false_runs)) / len(alarm_runs) if alarm_runs else None,
            "mean_delay": float(np.mean(delays)) if delays else None,
            "max_delay": int(max(delays)) if delays else None, "events": per_event[:200],
            "tolerance": tolerance,
            "definition": "event = maximal run of consecutive positive labels; detected if an alarm falls inside it "
                          "or within `tolerance` samples after its end; delay counted in samples from the event start; "
                          "false alarm run = alarm run overlapping no tolerance-extended event"}


def metrics(scores: np.ndarray, pred: np.ndarray, y: list[int] | list[bool] | None,
            tolerance: int = 0) -> dict[str, Any] | None:
    if y is None:
        return None
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    yt = np.asarray(y).astype(int)
    if len(yt) != len(pred):
        raise InputValidationError("labels must have the same length as the data")
    res: dict[str, Any] = {"precision": float(precision_score(yt, pred, zero_division=0)),
                           "recall": float(recall_score(yt, pred, zero_division=0)),
                           "f1": float(f1_score(yt, pred, zero_division=0)),
                           "n_true_anomalies": int(yt.sum()), "n_flagged": int(pred.sum()),
                           "confusion": {"tp": int(((yt == 1) & (pred == 1)).sum()), "fp": int(((yt == 0) & (pred == 1)).sum()),
                                         "fn": int(((yt == 1) & (pred == 0)).sum()), "tn": int(((yt == 0) & (pred == 0)).sum())}}
    res["event_level"] = event_metrics(np.asarray(pred).astype(int), yt, tolerance)
    s = np.nan_to_num(scores, nan=-np.inf)
    if 0 < yt.sum() < len(yt) and np.all(np.isfinite(s)):
        res["roc_auc"] = float(roc_auc_score(yt, s))
        res["average_precision"] = float(average_precision_score(yt, s))
    return res


def _threshold(scores: np.ndarray, contamination: float | None, threshold: float | None) -> float:
    if threshold is not None:
        return float(threshold)
    if contamination is None:
        raise InputValidationError("give contamination or threshold")
    return float(np.quantile(scores[np.isfinite(scores)], 1 - contamination))


def _alerts(idx: np.ndarray, scores: np.ndarray, explain, limit: int = 100) -> list[dict[str, Any]]:
    order = idx[np.argsort(-scores[idx])][:limit]
    return [{"index": int(i), "score": float(scores[i]), "explanation": explain(int(i))} for i in order]


def _finish(out: Out, scores: np.ndarray, thr: float, labels: list | None, explain, x_plot: np.ndarray | None = None,
            tolerance: int = 0) -> Out:
    pred = (scores > thr).astype(int)
    idx = np.flatnonzero(pred)
    out.outputs.update({"scores": scores, "threshold": thr, "labels": pred, "n_anomalies": int(pred.sum()),
                        "anomaly_indices": idx, "alerts": _alerts(idx, scores, explain)})
    m = metrics(scores, pred, labels, tolerance=tolerance)
    if m is not None:
        out.outputs["metrics"] = m
    out.check("scores_finite", bool(np.all(np.isfinite(scores))), severity="warning")
    if x_plot is not None:
        t = np.arange(len(x_plot))
        out.visualizations.append({"kind": "plotly", "title": "Detected anomalies", "figure": {"data": [
                                      {"type": "scatter", "mode": "lines", "name": "value", "x": downsample(t)[0].tolist(), "y": downsample(x_plot)[0].tolist()},
                                      {"type": "scatter", "mode": "markers", "name": "anomaly", "x": idx[:5000].tolist(), "y": x_plot[idx[:5000]].tolist(),
                                       "marker": {"color": "red", "size": 8}}], "layout": {"title": {"text": "Detected anomalies"}}}})
    fs = scores[np.isfinite(scores)]
    if len(fs):
        out.visualizations.append(viz.histogram("Anomaly scores", downsample(np.sort(fs), max_points=5000)[0].tolist(), 50))
    return out


Missing = Literal["reject", "skip"]
MISSING_FIELD = Field("reject", description="NaN/null values: 'reject' refuses the input; 'skip' leaves them "
                                            "unscored (never an alarm) and reports them in missing_indices")


def _observed(values, name: str, policy: str) -> tuple[np.ndarray, np.ndarray]:
    """(array with NaN for missing, observed mask). Infinity is never treated as missing."""
    a = np.array([np.nan if v is None else v for v in values], dtype=float)
    if a.ndim != 1:
        raise InputValidationError(f"{name}: expected a 1-D array")
    if np.any(np.isinf(a)):
        raise InputValidationError(f"{name}: contains infinite values")
    mask = np.isfinite(a)
    if not mask.all() and policy == "reject":
        raise InputValidationError(f"{name}: contains {int((~mask).sum())} missing (NaN/null) values; pass "
                                   "missing='skip' to leave them unscored")
    return a, mask


def _finish_observed(out: Out, scores_obs: np.ndarray, thr: float, labels, explain_obs, x_full: np.ndarray,
                     mask: np.ndarray, tolerance: int = 0) -> Out:
    """_finish on the full series when only observed points were scored: missing points get NaN scores, are never
    alarms and are excluded from label metrics."""
    obs_idx = np.flatnonzero(mask)
    full = np.full(mask.size, np.nan)
    full[obs_idx] = scores_obs
    out.nan_means_missing.add("scores")  # NaN marks a missing input point, documented above
    if mask.all():
        return _finish(out, scores_obs, thr, labels, explain_obs, x_full, tolerance=tolerance)
    lab_obs = None if labels is None else [labels[i] for i in obs_idx] if len(labels) == mask.size else labels
    _finish(out, scores_obs, thr, lab_obs, explain_obs, x_full[mask], tolerance=tolerance)
    pred = np.zeros(mask.size, dtype=int)
    pred[obs_idx] = out.outputs["labels"]
    out.outputs.update({"scores": full, "labels": pred, "anomaly_indices": obs_idx[out.outputs["anomaly_indices"]],
                        "missing_indices": np.flatnonzero(~mask), "n_missing": int((~mask).sum())})
    for a in out.outputs["alerts"]:
        a["index"] = int(obs_idx[a["index"]])
    out.warnings.append(f"{int((~mask).sum())} missing values were not scored; scores and labels cover the "
                        f"{int(mask.sum())} observed values.")
    return out


def gesd(x: np.ndarray, max_outliers: int, alpha: float) -> tuple[list[int], list[dict[str, float]]]:
    """Rosner's generalized ESD test; returns outlier indices and the test table."""
    n = len(x)
    idx = np.arange(n)
    vals = x.astype(float).copy()
    removed, table = [], []
    for i in range(1, max_outliers + 1):
        m, s = vals.mean(), vals.std(ddof=1)
        if s == 0:
            break
        dev = np.abs(vals - m) / s
        j = int(np.argmax(dev))
        R = float(dev[j])
        nn = n - i + 1
        tq = stats.t.ppf(1 - alpha / (2 * nn), nn - 2)
        lam = (nn - 1) * tq / math.sqrt((nn - 2 + tq**2) * nn)
        table.append({"i": i, "index": int(idx[j]), "R": R, "critical": float(lam)})
        removed.append(int(idx[j]))
        vals = np.delete(vals, j)
        idx = np.delete(idx, j)
        if len(vals) < 3:
            break
    k = max((r["i"] for r in table if r["R"] > r["critical"]), default=0)
    return removed[:k], table


# ============================================================================ inputs
class StatInputs(Inputs):
    data: list[Obs | None]
    method: Literal["zscore", "modified_zscore", "iqr", "grubbs", "generalized_esd"] = "modified_zscore"
    threshold: float | None = Field(None, gt=0, description="z: 3, modified z: 3.5, IQR k: 1.5 (defaults)")
    alpha: float = Field(0.05, gt=0, lt=0.5)
    max_outliers: int | None = Field(None, ge=1)
    labels: list[int] | None = None
    missing: Missing = MISSING_FIELD


class MultiInputs(Inputs):
    data: list[list[Obs]]
    feature_names: list[str] | None = None
    method: Literal["isolation_forest", "lof", "one_class_svm", "robust_covariance", "pca_reconstruction", "ecod", "copod", "knn"] = "isolation_forest"
    contamination: float | None = Field(0.05, gt=0, le=0.5)
    threshold: float | None = None
    standardize: bool = True
    n_neighbors: int = Field(20, ge=1, le=500)
    n_components: int | float | None = Field(None, description="PCA components (int) or explained-variance fraction")
    labels: list[int] | None = None


class EnsembleInputs(Inputs):
    data: list[list[Obs]]
    methods: list[Literal["isolation_forest", "lof", "robust_covariance", "pca_reconstruction", "ecod", "copod", "knn"]] = [
        "isolation_forest", "lof", "ecod", "robust_covariance"]
    contamination: float = Field(0.05, gt=0, le=0.5)
    labels: list[int] | None = None


class TSInputs(Inputs):
    series: list[Obs | None]
    method: Literal["rolling_robust_z", "stl_residual", "seasonal_hybrid_esd"] = "rolling_robust_z"
    window: int = Field(50, ge=5, le=100_000)
    period: int | None = Field(None, ge=2)
    stl_seasonal: int | None = Field(None, ge=7, description="STL seasonal smoother (odd); default: odd >= number of cycles")
    threshold: float = Field(3.5, gt=0)
    max_anomaly_fraction: float = Field(0.05, gt=0, le=0.49)
    alpha: float = Field(0.05, gt=0, lt=0.5)
    labels: list[int] | None = None
    event_tolerance: int = Field(0, ge=0, le=100_000, description="event metrics: an alarm up to this many samples "
                                                                    "after a labelled event still detects it")
    missing: Missing = Field("reject", description="NaN/null values: 'reject' refuses the input; 'skip' (rolling_robust_z "
                                                   "only) leaves them unscored and scores a point only when at least "
                                                   "half of its trailing window is observed")


class ContextInputs(Inputs):
    values: list[Obs]
    contexts: list[str]
    threshold: float = Field(3.5, gt=0)
    min_group_size: int = Field(10, ge=3)
    labels: list[int] | None = None


class CollectiveInputs(Inputs):
    series: list[Obs]
    window: int = Field(50, ge=4, le=2000)
    top_k: int = Field(3, ge=1, le=100)
    labels: list[int] | None = None


class NetworkInputs(Inputs):
    graph: GraphInput
    top_k: int = Field(10, ge=1, le=1000)
    feature_pair: Literal["edges_vs_nodes", "weight_vs_edges"] = "edges_vs_nodes"
    labels: list[int] | None = Field(None, description="aligned with graph node order")


class StreamInputs(Inputs):
    series: list[Obs]
    method: Literal["ewma", "cusum"] = "ewma"
    alpha: float = Field(0.05, gt=0, lt=1, description="EWMA smoothing")
    threshold: float = Field(4.0, gt=0, description="EWMA |z| alarm threshold")
    cusum_h: float = Field(5.0, gt=0, description="CUSUM decision interval h (in reference SDs)")
    drift: float = Field(0.5, ge=0, description="CUSUM allowance k (in SDs)")
    warmup: int = Field(50, ge=2)
    true_change_point: int | None = None
    labels: list[int] | None = None
    event_tolerance: int = Field(0, ge=0, le=100_000, description="event metrics: an alarm up to this many samples "
                                                                    "after a labelled event still detects it")


class CPInputs(Inputs):
    series: list[Obs] | list[list[Obs]]
    method: Literal["pelt", "binseg", "bottomup", "window", "dynp"] = "pelt"
    model: Literal["l2", "l1", "rbf", "normal", "ar"] = "l2"
    penalty: float | None = Field(None, gt=0, description="default: BIC-like 2 * sigma^2 * log(n) * d (l2) / scaled for others")
    n_breakpoints: int | None = Field(None, ge=1, le=1000)
    min_size: int = Field(5, ge=2)
    jump: int = Field(1, ge=1)
    window_width: int = Field(50, ge=4)
    true_change_points: list[int] | None = None
    margin: int = Field(10, ge=0)


class DriftInputs(Inputs):
    reference: list[list[Obs]] | list[Obs]
    current: list[list[Obs]] | list[Obs]
    feature_names: list[str] | None = None
    n_bins: int = Field(10, ge=2, le=100)
    n_permutations: int = Field(200, ge=0, le=5000)
    alpha: float = Field(0.05, gt=0, lt=0.5)
    max_mmd_samples: int = Field(1000, ge=50, le=5000)


def _as_2d(x, name) -> np.ndarray:
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(f"{name}: not a numeric array with rows of equal length ({exc})") from None
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or not np.all(np.isfinite(a)):
        raise InputValidationError(f"{name} must be a finite 1-D or 2-D numeric array")
    return a


# ============================================================================ engine
class StructuralChangeInputs(Inputs):
    before: GraphInput
    after: GraphInput
    n_null: int = Field(220, ge=10, le=2000, description="null draws; Holm over m dimensions needs n_null >= m/alpha - 1")
    alpha: float = Field(0.05, gt=0, lt=0.5, description="family-wise level (Holm across supported dimensions)")
    dimensions: list[str] | None = Field(None, description="subset of supported dimensions; default all")


class AnomalyDetectionEngine(Engine):
    id = "anomaly_detection"
    number = 34
    name = "Anomaly Detection Engine"
    description = ("Point, contextual, collective, temporal, graph and distributional anomalies: robust z/MAD/IQR/Grubbs/"
                   "generalised ESD, Isolation Forest, LOF, one-class SVM, MCD, PCA reconstruction, PyOD ECOD/COPOD/kNN, "
                   "rank ensembles, STL and seasonal-hybrid ESD, matrix-profile discords, OddBall egonets, EWMA/CUSUM "
                   "streaming, ruptures change points with regime statistics, and KS/PSI/MMD drift tests.")
    subsystem = "data-analytics"
    domains = ["operations monitoring", "fraud", "cybersecurity", "industrial sensors", "finance", "healthcare", "networks"]
    primary_packages = ["numpy", "scipy", "scikit-learn", "pyod", "statsmodels", "ruptures", "networkx"]
    optional_packages = ["river", "stumpy", "torch (autoencoders)", "alibi-detect", "merlion"]
    data_modalities = ["univariate series", "tabular features", "graphs", "data streams", "reference/current samples"]
    assumptions = ["Anomalies are rare relative to normal data", "Thresholds (contamination, z) encode an analyst choice; they are not learned truths"]
    limitations = ["Deep autoencoder detectors are planned (torch not installed); PCA reconstruction is the linear analogue.",
                   "Streaming detectors are implemented in batch-simulated online form (river adapter planned).",
                   "Matrix-profile discord search is quadratic (bounded by n^2 m <= 5e9)."]
    planned = ["river online detectors (Half-Space Trees)", "autoencoder / LSTM reconstruction detectors", "stumpy matrix profile backend",
               "multivariate time-series anomalies (VAR residuals)", "explainability via SHAP for tree detectors"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = "Injected point anomalies detected with high precision/recall; known change points recovered within a margin; drift detected for shifted distributions."

    # ------------------------------------------------------------------ statistical
    @algorithm("statistical_outliers", inputs=StatInputs, capabilities=["zscore", "mad", "iqr", "grubbs_test", "generalized_esd"],
               backend="numpy/scipy.stats", complexity="O(n log n); gESD O(k n)",
               references=["Iglewicz & Hoaglin 1993 (modified z)", "Grubbs 1969", "Rosner 1983 (generalized ESD)"])
    def statistical_outliers(self, p: StatInputs, ctx) -> Out:
        """Univariate outliers: z-score, modified z (median/MAD), Tukey IQR fences, iterative Grubbs or generalized ESD."""
        x_full, mask = _observed(p.data, "data", p.missing)
        x = x_full[mask]
        if len(x) < 5:
            raise InputValidationError("need at least 5 observed values")
        med = float(np.median(x))
        mad = MAD_SCALE * float(np.median(np.abs(x - med)))
        out = Out({"method": p.method, "median": med, "mad_scaled": mad, "mean": float(x.mean()), "std": float(x.std(ddof=1))})
        if p.method == "zscore":
            scores = np.abs(x - x.mean()) / (x.std(ddof=1) or 1.0)
            thr = p.threshold or 3.0
            out.warnings.append("Classical z-scores are masked by the outliers themselves (mean and SD are not robust); prefer modified_zscore.")
        elif p.method == "modified_zscore":
            scores = np.abs(robust_z(x))
            thr = p.threshold or 3.5
        elif p.method == "iqr":
            q1, q3 = np.quantile(x, [0.25, 0.75])
            iqr = q3 - q1 or 1e-12
            k = p.threshold or 1.5
            scores = np.maximum(q1 - x, x - q3) / iqr
            thr = k
            out.outputs["fences"] = [float(q1 - k * iqr), float(q3 + k * iqr)]
        else:
            if p.method == "grubbs":
                vals, idx, flagged = x.copy(), np.arange(len(x)), []
                table = []
                while len(vals) > 3:
                    m, s = vals.mean(), vals.std(ddof=1)
                    if s == 0:
                        break
                    j = int(np.argmax(np.abs(vals - m)))
                    G = abs(vals[j] - m) / s
                    nn = len(vals)
                    tq = stats.t.ppf(1 - p.alpha / (2 * nn), nn - 2)
                    Gc = (nn - 1) / math.sqrt(nn) * math.sqrt(tq**2 / (nn - 2 + tq**2))
                    table.append({"index": int(idx[j]), "G": float(G), "critical": float(Gc)})
                    if G <= Gc or (p.max_outliers and len(flagged) >= p.max_outliers):
                        break
                    flagged.append(int(idx[j]))
                    vals, idx = np.delete(vals, j), np.delete(idx, j)
                out.assumptions.append("Grubbs assumes normally distributed data apart from the outliers; applied iteratively it can suffer masking (use generalized_esd).")
            else:
                flagged, table = gesd(x, p.max_outliers or max(1, len(x) // 10), p.alpha)
                out.assumptions.append("Generalized ESD assumes approximately normal data apart from at most max_outliers outliers.")
            out.outputs["test_table"] = table
            scores = np.abs(x - x.mean()) / (x.std(ddof=1) or 1.0)
            lab = np.zeros(len(x))
            lab[flagged] = 1
            thr = float(scores[flagged].min()) - 1e-12 if flagged else float(scores.max()) + 1e-12
            scores = np.where(lab == 1, np.maximum(scores, thr + 1e-9), np.minimum(scores, thr))

        def explain(i):
            rz = (x[i] - med) / mad if mad > 0 else float("nan")
            return f"value {x[i]:.4g} is {rz:+.2f} robust SDs from the median {med:.4g}"

        return _finish_observed(out, scores, thr, p.labels, explain, x_full, mask)

    # ------------------------------------------------------------------ multivariate
    def _detector_scores(self, X: np.ndarray, method: str, contamination: float, n_neighbors: int, n_components, seed: int) -> np.ndarray:
        n = len(X)
        if method == "isolation_forest":
            from sklearn.ensemble import IsolationForest

            m = IsolationForest(n_estimators=200, contamination="auto", random_state=seed).fit(X)
            return -m.score_samples(X)
        if method == "lof":
            from sklearn.neighbors import LocalOutlierFactor

            m = LocalOutlierFactor(n_neighbors=min(n_neighbors, n - 1)).fit(X)
            return -m.negative_outlier_factor_
        if method == "one_class_svm":
            from sklearn.svm import OneClassSVM

            if n > 20000:
                raise InputValidationError("one-class SVM limited to 20000 samples")
            m = OneClassSVM(nu=contamination, gamma="scale").fit(X)
            return -m.decision_function(X)
        if method == "robust_covariance":
            from sklearn.covariance import MinCovDet

            if X.shape[1] >= n // 2:
                raise InputValidationError("robust covariance needs n > 2 * n_features")
            if np.any(np.ptp(X, axis=0) == 0):
                raise InputValidationError("a feature is constant: its covariance is singular, so robust "
                                           "Mahalanobis distances are undefined (drop constant columns)")
            m = MinCovDet(random_state=seed).fit(X)
            return np.sqrt(m.mahalanobis(X))
        if method == "pca_reconstruction":
            from sklearn.decomposition import PCA

            nc = n_components if n_components is not None else 0.9
            if isinstance(nc, float) and not 0 < nc < 1:
                raise InputValidationError("fractional n_components must be in (0, 1)")
            if isinstance(nc, int) and not 1 <= nc < X.shape[1]:
                raise InputValidationError("n_components must be < n_features")
            if X.shape[1] < 2:
                raise InputValidationError("PCA reconstruction needs >= 2 features")
            pca = PCA(n_components=nc, svd_solver="full", random_state=seed).fit(X)
            R = X - pca.inverse_transform(pca.transform(X))
            return np.sqrt((R**2).sum(1))
        from pyod.models.copod import COPOD
        from pyod.models.ecod import ECOD
        from pyod.models.knn import KNN

        cls = {"ecod": ECOD, "copod": COPOD, "knn": KNN}[method]
        kw = {"n_neighbors": min(n_neighbors, n - 1)} if method == "knn" else {}
        m = cls(contamination=contamination, **kw).fit(X)
        return np.asarray(m.decision_scores_, float)

    @algorithm("multivariate_outliers", inputs=MultiInputs, capabilities=["isolation_forest", "local_outlier_factor", "one_class_svm",
               "robust_covariance", "pca_reconstruction", "ecod", "copod", "knn_outlier"],
               backend="scikit-learn | pyod", requires=["sklearn", "pyod"], deterministic=False, complexity="IF O(n log n); LOF/kNN O(n^2) worst",
               references=["Liu, Ting & Zhou 2008 (Isolation Forest)", "Breunig et al. 2000 (LOF)", "Li et al. 2022 (ECOD)", "Li et al. 2020 (COPOD)"])
    def multivariate_outliers(self, p: MultiInputs, ctx) -> Out:
        """Tabular outlier detection with scikit-learn/PyOD detectors; per-alert feature attributions via robust z."""
        X = as_array(p.data, "data", 2)
        n, d = X.shape
        if n < 10 or n > 200_000:
            raise InputValidationError("need 10..200000 rows")
        names = p.feature_names or [f"x{j}" for j in range(d)]
        if len(names) != d:
            raise InputValidationError("feature_names length mismatch")
        med = np.median(X, 0)
        mad = MAD_SCALE * np.median(np.abs(X - med), 0)
        mad[mad == 0] = X.std(0)[mad == 0] + 1e-12
        Z = (X - med) / mad if p.standardize else X
        seed = int(ctx.rng().integers(0, 2**31 - 1))
        scores = self._detector_scores(Z, p.method, p.contamination or 0.05, p.n_neighbors, p.n_components, seed)
        thr = _threshold(scores, p.contamination, p.threshold)
        RZ = (X - med) / mad

        def explain(i):
            top = np.argsort(-np.abs(RZ[i]))[:3]
            return "; ".join(f"{names[j]}={X[i, j]:.4g} ({RZ[i, j]:+.1f} robust SD)" for j in top)

        out = Out({"method": p.method, "n_samples": n, "n_features": d, "standardized": p.standardize})
        out.assumptions.append("Labels flag the top `contamination` fraction of scores; contamination is an analyst assumption.")
        if d == 2:
            pred = scores > thr
            out.visualizations.append(viz.scatter("Data coloured by anomaly label", X[:, 0], X[:, 1], xlabel=names[0], ylabel=names[1],
                                                  color=pred.astype(int).tolist()))
        return _finish(out, scores, thr, p.labels, explain)

    @algorithm("ensemble_outliers", deterministic=False, inputs=EnsembleInputs, capabilities=["outlier_ensemble", "rank_aggregation"],
               backend="scikit-learn + pyod", requires=["sklearn", "pyod"], complexity="sum of member costs",
               references=["Aggarwal & Sathe, Outlier Ensembles (2017)"])
    def ensemble_outliers(self, p: EnsembleInputs, ctx) -> Out:
        """Average of rank-normalised scores from several detectors, with inter-detector agreement (Kendall tau)."""
        X = as_array(p.data, "data", 2)
        if len(X) < 10:
            raise InputValidationError("need at least 10 rows")
        med = np.median(X, 0)
        mad = MAD_SCALE * np.median(np.abs(X - med), 0)
        mad[mad == 0] = X.std(0)[mad == 0] + 1e-12
        Z = (X - med) / mad
        seed = int(ctx.rng().integers(0, 2**31 - 1))
        ranks, member = [], {}
        for k, m in enumerate(p.methods):
            ctx.check_cancelled()
            ctx.progress(k / len(p.methods), m)
            s = self._detector_scores(Z, m, p.contamination, 20, None, seed)
            r = stats.rankdata(s) / len(s)
            ranks.append(r)
            member[m] = r
        R = np.array(ranks)
        score = R.mean(0)
        agree = {f"{a}|{b}": float(stats.kendalltau(member[a], member[b])[0]) for i, a in enumerate(p.methods) for b in p.methods[i + 1:]}
        thr = _threshold(score, p.contamination, None)
        out = Out({"methods": p.methods, "member_rank_scores": {k: v for k, v in member.items()}, "pairwise_kendall_tau": agree,
                   "score_spread_across_members": R.std(0)})
        return _finish(out, score, thr, p.labels, lambda i: f"mean rank {score[i]:.3f}; members " +
                       ", ".join(f"{m}={member[m][i]:.2f}" for m in p.methods))

    # ------------------------------------------------------------------ time series
    @algorithm("time_series_anomalies", inputs=TSInputs, capabilities=["rolling_zscore", "stl_decomposition", "seasonal_hybrid_esd"],
               backend="numpy + statsmodels STL", requires=["statsmodels"], complexity="O(n * window) rolling; STL O(n)",
               references=["Cleveland et al. 1990 (STL)", "Hochenbaum, Vallis & Kejariwal 2017 (S-H-ESD)"])
    def time_series_anomalies(self, p: TSInputs, ctx) -> Out:
        """Temporal point anomalies: causal rolling robust z-scores, STL residual robust z-scores or seasonal-hybrid ESD."""
        x, observed = _observed(p.series, "series", p.missing)
        n = len(x)
        if n < 20 or n > 1_000_000:
            raise InputValidationError("series length must be 20..1e6")
        gaps = not observed.all()
        if gaps and p.method != "rolling_robust_z":
            raise InputValidationError(f"{p.method} needs a gap-free series (STL cannot decompose across missing "
                                       "values); use method='rolling_robust_z' with missing='skip', or impute first")
        out = Out({"method": p.method})
        if p.method == "rolling_robust_z":
            from numpy.lib.stride_tricks import sliding_window_view

            w = min(p.window, n - 1)
            W = sliding_window_view(x[:-1], w)  # trailing windows (causal): window ending at t-1 predicts t
            if gaps:
                n_obs = np.isfinite(W).sum(1)
                enough = n_obs >= max(3, (w + 1) // 2)
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows are masked below
                    med = np.nanmedian(W, 1)
                    mad = MAD_SCALE * np.nanmedian(np.abs(W - med[:, None]), 1)
                    sd = np.nanstd(W, 1)
                mad = np.where(mad > 0, mad, np.maximum(np.nan_to_num(sd), 1e-12))
            else:
                med = np.median(W, 1)
                mad = MAD_SCALE * np.median(np.abs(W - med[:, None]), 1)
                mad = np.where(mad > 0, mad, np.maximum(W.std(1), 1e-12))
            z = np.zeros(n)
            z[w:] = (x[w:] - med) / mad
            scores = np.abs(z)
            if gaps:
                scored = np.zeros(n, bool)
                scored[w:] = enough & observed[w:]
                scored[:w] = observed[:w]  # warm-up points are observed but unscorable (score 0), as without gaps
                z = np.where(scored, np.nan_to_num(z), 0.0)
                scores = np.abs(z)
                thin = int((observed[w:] & ~enough).sum())
                out.outputs["unscored_thin_window"] = thin
                if thin:
                    out.warnings.append(f"{thin} observed points were not scored: fewer than half of their trailing "
                                        "window was observed.")
            out.outputs["warmup"] = w
            out.assumptions.append("Causal (trailing) window: the first `window` points cannot be scored.")
            thr = p.threshold

            def explain(i):
                return f"value {x[i]:.4g} deviates {z[i]:+.1f} robust SDs from the trailing-window median"

            if gaps:
                obs_idx = np.flatnonzero(observed)
                return _finish_observed(out, scores[observed], thr, p.labels,
                                        lambda k: explain(int(obs_idx[k])), x, observed,
                                        tolerance=p.event_tolerance)
        else:
            from statsmodels.tsa.seasonal import STL

            if not p.period:
                raise InputValidationError("period required for STL-based methods")
            if n < 2 * p.period + 1:
                raise InputValidationError("series must cover at least two periods")
            seas = p.stl_seasonal or max(7, n // p.period)
            seas += 1 - seas % 2
            stl = STL(x, period=p.period, seasonal=seas, robust=True).fit()
            out.outputs["stl_seasonal_smoother"] = seas
            resid = stl.resid
            z = robust_z(resid)
            out.outputs.update({"trend": downsample(stl.trend)[0], "seasonal": downsample(stl.seasonal)[0], "residual_robust_z": z})
            if p.method == "stl_residual":
                scores = np.abs(z)
                thr = p.threshold
            else:
                # S-H-ESD: generalized ESD on (residual - median) with median/MAD, as in Twitter AnomalyDetection
                k = max(1, int(p.max_anomaly_fraction * n))
                r = resid - np.median(resid)
                flagged, table = [], []
                vals, idx = r.copy(), np.arange(n)
                for i in range(1, k + 1):
                    md = np.median(vals)
                    mad = MAD_SCALE * np.median(np.abs(vals - md)) or 1e-12
                    dev = np.abs(vals - md) / mad
                    j = int(np.argmax(dev))
                    nn = n - i + 1
                    tq = stats.t.ppf(1 - p.alpha / (2 * nn), nn - 2)
                    lam = (nn - 1) * tq / math.sqrt((nn - 2 + tq**2) * nn)
                    table.append((int(idx[j]), float(dev[j]), float(lam)))
                    vals, idx = np.delete(vals, j), np.delete(idx, j)
                last = max((i for i, (_, R, lam_) in enumerate(table, start=1) if R > lam_), default=0)
                flagged = [t[0] for t in table[:last]]
                scores = np.abs(z)
                thr = float(min(scores[flagged])) - 1e-9 if flagged else float(scores.max()) + 1e-9
                scores = np.where(np.isin(np.arange(n), flagged), np.maximum(scores, thr + 1e-9), np.minimum(scores, thr))
                out.outputs["esd_max_anomalies"] = k

            def explain(i):
                return f"STL residual {resid[i]:.4g} ({z[i]:+.1f} robust SD) after removing trend {stl.trend[i]:.4g} and seasonal {stl.seasonal[i]:.4g}"
        return _finish(out, scores, thr, p.labels, explain, x, tolerance=p.event_tolerance)

    # ------------------------------------------------------------------ contextual
    @algorithm("contextual_anomalies", inputs=ContextInputs, capabilities=["contextual_anomalies", "group_robust_z"],
               backend="numpy", complexity="O(n log n)")
    def contextual_anomalies(self, p: ContextInputs, ctx) -> Out:
        """Values anomalous relative to their context group (robust z within group) even if unremarkable globally."""
        x = as_array(p.values, "values", 1)
        if len(p.contexts) != len(x):
            raise InputValidationError("contexts must align with values")
        c = np.asarray(p.contexts, dtype=object)
        z = np.zeros(len(x))
        gz = robust_z(x)
        groups = {}
        for g in dict.fromkeys(p.contexts):
            m = c == g
            if m.sum() >= p.min_group_size:
                z[m] = robust_z(x[m])
                groups[g] = {"n": int(m.sum()), "median": float(np.median(x[m])), "mad_scaled": float(MAD_SCALE * np.median(np.abs(x[m] - np.median(x[m]))))}
            else:
                z[m] = gz[m]
                groups[g] = {"n": int(m.sum()), "fallback": "global"}
        scores = np.abs(z)
        out = Out({"groups": groups, "global_robust_z": gz, "contextual_robust_z": z})
        ctx_only = np.flatnonzero((scores > p.threshold) & (np.abs(gz) <= p.threshold))
        out.outputs["contextual_only_indices"] = ctx_only

        def explain(i):
            return (f"value {x[i]:.4g} is {z[i]:+.1f} robust SDs from context '{c[i]}' median "
                    f"(globally {gz[i]:+.1f}){' -- contextual-only anomaly' if abs(gz[i]) <= p.threshold else ''}")

        return _finish(out, scores, p.threshold, p.labels, explain)

    # ------------------------------------------------------------------ collective
    @algorithm("collective_anomalies", inputs=CollectiveInputs, capabilities=["collective_anomalies", "discord_discovery", "matrix_profile"],
               backend="numpy (z-normalised matrix profile, blocked BLAS)", complexity="O(n^2 m)",
               references=["Yeh et al. 2016 (Matrix Profile I)", "Keogh, Lin & Fu 2005 (HOT SAX discords)"])
    def collective_anomalies(self, p: CollectiveInputs, ctx) -> Out:
        """Anomalous subsequences (discords): windows whose z-normalised nearest non-trivial neighbour is farthest."""
        from numpy.lib.stride_tricks import sliding_window_view

        x = as_array(p.series, "series", 1)
        m = p.window
        if len(x) < 3 * m:
            raise InputValidationError("series must be at least 3 windows long")
        W = sliding_window_view(x, m)
        N = len(W)
        if N * N * m > 5e9:
            raise InputValidationError("series too long for exact matrix profile (n^2 m > 5e9)")
        mu = W.mean(1, keepdims=True)
        sd = W.std(1, keepdims=True)
        flat = sd[:, 0] < 1e-12
        Zw = np.where(sd > 1e-12, (W - mu) / np.maximum(sd, 1e-12), 0.0)
        excl = max(1, m // 2)
        mp = np.full(N, np.inf)
        mpi = np.zeros(N, dtype=np.int64)
        B = max(1, int(2e7 // max(N, 1)))
        for s in range(0, N, B):
            ctx.check_cancelled()
            ctx.progress(s / N, "matrix profile")
            C = Zw[s: s + B] @ Zw.T / m
            D = np.sqrt(np.maximum(2 * m * (1 - C), 0))
            rows = np.arange(s, min(s + B, N))
            for k, i in enumerate(rows):
                lo, hi = max(0, i - excl), min(N, i + excl + 1)
                D[k, lo:hi] = np.inf
            mpi[rows] = np.argmin(D, 1)
            mp[rows] = D[np.arange(len(rows)), mpi[rows]]
        if flat.any():
            out_warn = "constant windows are z-normalised to zero (distance treats them as flat shapes)"
        else:
            out_warn = None
        # discords: top-k non-overlapping
        order = np.argsort(-np.where(np.isfinite(mp), mp, -np.inf))
        discords = []
        taken = np.zeros(N, bool)
        for i in order:
            if len(discords) >= p.top_k:
                break
            if not taken[i]:
                discords.append(int(i))
                taken[max(0, i - m): i + m] = True
        # point score = largest matrix-profile value among windows covering the point
        mpf = np.where(np.isfinite(mp), mp, 0.0)
        padded = np.concatenate([np.zeros(m - 1), mpf, np.zeros(m - 1)])
        pt = sliding_window_view(padded, m).max(1)[: len(x)]
        lab = np.zeros(len(x), int)
        for d in discords:
            lab[d: d + m] = 1
        thr = float(min(mp[d] for d in discords)) - 1e-9
        out = Out({"window": m, "matrix_profile": mp, "matrix_profile_index": mpi, "discords": [{"start": d, "end": d + m, "distance": float(mp[d]),
                   "nearest_neighbour_start": int(mpi[d])} for d in discords], "max_possible_distance": 2 * math.sqrt(m)})
        if out_warn:
            out.warnings.append(out_warn)
        out.outputs.update({"point_scores": pt, "labels": lab, "anomaly_indices": np.flatnonzero(lab), "threshold": thr,
                            "alerts": [{"index": d, "score": float(mp[d]), "explanation": f"subsequence [{d}, {d + m}) has nearest z-normalised "
                                        f"neighbour at distance {mp[d]:.3g} (start {int(mpi[d])}); typical {np.median(mp[np.isfinite(mp)]):.3g}"}
                                       for d in discords]})
        mm = metrics(pt, lab, p.labels)
        if mm:
            out.outputs["metrics"] = mm
        out.visualizations.append(viz.line("Series and matrix profile", *downsample(np.arange(N).astype(float)),
                                           {"series (window start)": downsample(x[:N])[0], "matrix profile": downsample(mp)[0]}, "index", "value"))
        return out

    # ------------------------------------------------------------------ network
    @algorithm("structural_change_report", inputs=StructuralChangeInputs,
               capabilities=["structural_change_anomalies", "graph_change_detection", "anomaly_capability_matrix"],
               backend="graph statistics against a degree-preserving null of the earlier snapshot",
               complexity="O((n_null + 2) * cost of each statistic); n <= 3000", deterministic=False,
               assumptions=["Null: the 'before' graph after as many random degree-preserving swaps as there were "
                            "edge edits; a change is anomalous when it exceeds random rewiring of the same size",
                            "Topology alone never supports causal or functional interpretations"],
               references=["Maslov & Sneppen 2002", "Holm 1979"])
    def structural_change_report(self, p: StructuralChangeInputs, ctx) -> Out:
        """Which structural aspects changed more than random rewiring of the same size would change them? Returns the
        anomaly capability matrix with, for each supported dimension: inputs, baseline, score, supporting changes,
        uncertainty and limitations."""
        from ucip.engines._shared.capabilities import ANOMALY_MATRIX, SUPPORTED
        from ucip.engines._shared.graph_caps import _degree_preserving, _norm_lap_spectrum, _w1_sorted
        from ucip.engines._shared.graphs import build_graph

        B = build_graph(p.before, max_nodes=3000, name="before")
        A = build_graph(p.after, max_nodes=3000, name="after")
        if B.is_directed() or A.is_directed():
            raise InputValidationError("structural_change_report is defined for undirected graphs")
        B, A = nx.Graph(B), nx.Graph(A)
        supported = [r["dimension"] for r in ANOMALY_MATRIX if r["status"] == SUPPORTED]
        dims = p.dimensions or supported
        bad = [d for d in dims if d not in supported]
        if bad:
            raise InputValidationError(f"not supported by this detector: {bad} (see the capability matrix)")
        sB = _norm_lap_spectrum(B) if "spectra" in dims else None
        btw_ref: dict[str, dict] = {}

        def giant(G):
            return max((len(c) for c in nx.connected_components(G)), default=0) / max(1, G.number_of_nodes())

        def stat(G, d, ref):
            if d == "connectivity":
                return giant(G)
            if d == "centrality":
                common = [v for v in ref if v in G]
                if len(common) < 3:
                    return float("nan")
                k = None if ref.number_of_nodes() <= 500 else 200

                def btw(H):
                    return nx.betweenness_centrality(H, k=k, seed=0) if k else nx.betweenness_centrality(H)

                cache = btw_ref.setdefault("ref", btw(ref))
                bg = btw(G)
                rho = stats.spearmanr([cache[v] for v in common], [bg[v] for v in common]).statistic
                return 1.0 - float(rho) if np.isfinite(rho) else 0.0
            if d == "communities":
                if G.number_of_edges() == 0:
                    return 0.0
                c = nx.community.greedy_modularity_communities(G)
                return float(nx.community.modularity(G, c))
            if d == "motifs":
                return float(nx.transitivity(G))
            if d == "symmetry":
                from ucip.engines._shared.graph_caps import _wl_colors

                cols, _, _ = _wl_colors(G, {}, 50)
                return len(set(cols.values())) / max(1, G.number_of_nodes())
            if d == "spectra":
                return _w1_sorted(sB, _norm_lap_spectrum(G))
            if d == "dependency":
                return len(list(nx.articulation_points(G))) / max(1, G.number_of_nodes())
            if d == "redundancy":
                return len(list(nx.bridges(G))) / max(1, G.number_of_edges())
            if d == "resilience":
                H = G.copy()
                k = max(1, int(round(0.05 * H.number_of_nodes())))
                H.remove_nodes_from([v for v, _ in sorted(H.degree(), key=lambda x: -x[1])[:k]])
                return giant(H) * H.number_of_nodes() / max(1, G.number_of_nodes())
            if d == "geometry":
                vals = [4 - G.degree(u) - G.degree(v) + 3 * len(set(G[u]) & set(G[v])) for u, v in G.edges()]
                return float(np.mean(vals)) if vals else 0.0
            if d == "hierarchy":
                try:
                    r = nx.degree_assortativity_coefficient(G)
                except (ZeroDivisionError, ValueError):
                    return 0.0
                return float(r) if np.isfinite(r) else 0.0
            raise AssertionError(d)

        rng = ctx.rng()
        added = [e for e in A.edges() if not B.has_edge(*e)]
        removed = [e for e in B.edges() if not A.has_edge(*e)]
        edits = len(added) + len(removed)
        swaps = max(1, edits // 2)
        nulls = []
        for i in range(p.n_null):
            ctx.check_cancelled()
            ctx.progress(i / p.n_null, "null rewiring")
            nulls.append(_degree_preserving(B, swaps, rng))
        rows, pvals = [], []
        nodes_added = sorted(str(v) for v in set(A) - set(B))
        nodes_removed = sorted(str(v) for v in set(B) - set(A))
        for d in dims:
            ctx.check_cancelled()
            b0, a0 = stat(B, d, B), stat(A, d, B)
            null = np.array([stat(G, d, B) for G in nulls], float)
            delta = a0 - b0
            nd = null - b0
            sd = float(np.nanstd(nd, ddof=1))
            z = (delta - float(np.nanmean(nd))) / sd if sd > 0 else None
            if edits == 0 and not (nodes_added or nodes_removed):
                pv = 1.0  # identical snapshots: nothing changed, whatever random rewiring would do
            elif d == "spectra":  # a distance: only more drift than random rewiring is anomalous (one-sided)
                pv = float((1 + np.sum(nd >= delta)) / (1 + nd.size))
            else:
                pv = float((1 + np.sum(np.abs(nd - np.nanmean(nd)) >= abs(delta - np.nanmean(nd)))) / (1 + nd.size))
            pvals.append(pv)
            meta = next(r for r in ANOMALY_MATRIX if r["dimension"] == d)
            rows.append({"dimension": d, "statistic": meta["statistic"], "before": b0, "after": a0, "change": delta,
                         "baseline": {"kind": "degree-preserving rewiring of 'before'", "swaps": swaps,
                                      "null_change_mean": float(np.nanmean(nd)), "null_change_sd": sd},
                         "score_z": z, "p_value": pv,
                         "uncertainty": {"null_draws": int(nd.size),
                                         "p_value_resolution": 1.0 / (1 + nd.size)},
                         "limitations": "statistic of topology only; " + (
                             "rank change uses nodes present in both snapshots" if d == "centrality" else
                             "size changes (added/removed nodes) are not in the null" if nodes_added or nodes_removed
                             else "same node set")})
        order = np.argsort(pvals)
        m = len(pvals)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * pvals[i]))
            rows[i]["p_holm"] = running
            rows[i]["anomalous"] = running <= p.alpha
        matrix = [dict(r, detector=("this algorithm" if r["status"] == SUPPORTED else None)) for r in ANOMALY_MATRIX]
        resolution = len(dims) / (1 + p.n_null)
        out_res_ok = resolution <= p.alpha
        out = Out({"dimensions": rows, "anomalous_dimensions": [r["dimension"] for r in rows if r["anomalous"]],
                   "supporting_changes": {"edges_added": len(added), "edges_removed": len(removed),
                                          "nodes_added": nodes_added[:200], "nodes_removed": nodes_removed[:200],
                                          "examples_added": [[str(u), str(v)] for u, v in added[:20]],
                                          "examples_removed": [[str(u), str(v)] for u, v in removed[:20]]},
                   "capability_matrix": matrix, "alpha": p.alpha,
                   "interpretation": "An anomalous dimension changed more than random rewiring of the same size would "
                                     "change it. This is a description of structure; it does not establish why the "
                                     "change happened or what it does to the system's function."})
        out.outputs["holm_min_attainable_p"] = resolution
        out.check("null_resolution_reaches_alpha", out_res_ok,
                  {"min_attainable_holm_p": resolution, "alpha": p.alpha,
                   "n_null_needed": int(math.ceil(len(dims) / p.alpha)) - 1}, severity="warning")
        if not out_res_ok:
            out.warnings.append(f"With {p.n_null} null draws and {len(dims)} dimensions no dimension can reach "
                                f"alpha={p.alpha} after Holm; use n_null >= {int(math.ceil(len(dims) / p.alpha)) - 1}.")
        if edits == 0:
            out.warnings.append("No edge edits between snapshots.")
        if nodes_added or nodes_removed:
            out.warnings.append("Node sets differ; the null rewires the earlier node set only.")
        return out

    @algorithm("network_anomalies", inputs=NetworkInputs, capabilities=["graph_anomalies", "oddball", "egonet_features"],
               backend="networkx + numpy", complexity="O(sum_i deg_i^2)", references=["Akoglu, McGlohon & Faloutsos 2010 (OddBall)"])
    def network_anomalies(self, p: NetworkInputs, ctx) -> Out:
        """OddBall egonet anomalies: deviation from the power law E ~ N^alpha (near-cliques/near-stars) or W ~ E^beta (heavy egonets)."""
        G = p.graph.to_networkx()
        if G.is_directed():
            G = G.to_undirected()
        if G.number_of_nodes() > 100_000:
            raise InputValidationError("graph too large")
        nodes = list(G.nodes())
        N = np.array([G.degree(v) for v in nodes], float)
        Ecount, Wsum = np.zeros(len(nodes)), np.zeros(len(nodes))
        for k, v in enumerate(nodes):
            if k % 1000 == 0:
                ctx.check_cancelled()
            ego = nx.ego_graph(G, v)
            Ecount[k] = ego.number_of_edges()
            Wsum[k] = ego.size(weight="weight")
        if p.feature_pair == "edges_vs_nodes":
            fx, fy, lx, ly = N, Ecount, "N (egonet neighbours)", "E (egonet edges)"
        else:
            fx, fy, lx, ly = Ecount, Wsum, "E (egonet edges)", "W (egonet weight)"
        ok = (fx > 0) & (fy > 0)
        if ok.sum() < 3:
            raise InputValidationError("too few non-trivial egonets")
        slope, intercept = np.polyfit(np.log(fx[ok]), np.log(fy[ok]), 1)
        pred = np.exp(intercept) * np.where(fx > 0, fx, 1) ** slope
        y = np.where(fy > 0, fy, 1e-12)
        score = np.where(ok, np.maximum(y, pred) / np.minimum(y, pred) * np.log(np.abs(y - pred) + 1), 0.0)
        order = np.argsort(-score)[: p.top_k]
        thr = float(score[order[-1]]) - 1e-12 if len(order) else float("inf")

        def explain(i):
            kind = ("near-clique / dense egonet" if fy[i] > pred[i] else "near-star / sparse egonet") if p.feature_pair == "edges_vs_nodes" else \
                ("heavy egonet" if fy[i] > pred[i] else "light egonet")
            return f"node {nodes[i]}: {ly}={fy[i]:.4g} vs power-law expectation {pred[i]:.4g} ({kind})"

        out = Out({"nodes": [str(v) for v in nodes], "power_law_exponent": float(slope), "prefactor": float(np.exp(intercept)),
                   "features": {"N": N, "E": Ecount, "W": Wsum}, "feature_pair": p.feature_pair,
                   "reference_exponent_range": "edges_vs_nodes typically 1 (stars) .. 2 (cliques); OddBall reports ~1.1-1.7 in real graphs"})
        out.visualizations.append(viz.scatter("Egonet power law (log-log)", np.log10(np.maximum(fx, 1e-12)).tolist(), np.log10(np.maximum(fy, 1e-12)).tolist(),
                                              xlabel=f"log10 {lx}", ylabel=f"log10 {ly}", color=score.tolist()))
        return _finish(out, score, thr, p.labels, explain)

    # ------------------------------------------------------------------ streaming
    @algorithm("streaming_detector", inputs=StreamInputs, capabilities=["online_detection", "ewma", "cusum", "streaming"],
               backend="numpy (single pass, O(1) memory per step)", complexity="O(n)",
               references=["Page 1954 (CUSUM)", "Roberts 1959 (EWMA)"])
    def streaming_detector(self, p: StreamInputs, ctx) -> Out:
        """Online detectors processed one observation at a time: EWMA mean/variance z-alarms or two-sided CUSUM for mean shifts."""
        x = as_array(p.series, "series", 1)
        n = len(x)
        if n <= p.warmup + 1:
            raise InputValidationError("series shorter than warmup")
        mu0, sd0 = float(x[: p.warmup].mean()), float(x[: p.warmup].std(ddof=1) or 1.0)
        scores = np.zeros(n)
        alarms = []
        if p.method == "ewma":
            m, v = mu0, sd0**2
            for t in range(p.warmup, n):
                z = (x[t] - m) / math.sqrt(max(v, 1e-300))
                scores[t] = abs(z)
                if abs(z) > p.threshold:
                    alarms.append(t)
                else:  # update only with non-anomalous points to avoid absorbing anomalies
                    d = x[t] - m
                    m += p.alpha * d
                    v = (1 - p.alpha) * (v + p.alpha * d * d)
            thr = p.threshold

            def explain(i):
                return f"value {x[i]:.4g}: |z| = {scores[i]:.1f} relative to the EWMA mean/variance"
        else:
            sp_, sn = 0.0, 0.0
            k, h = p.drift, p.cusum_h
            for t in range(p.warmup, n):
                z = (x[t] - mu0) / sd0
                sp_ = max(0.0, sp_ + z - k)
                sn = max(0.0, sn - z - k)
                scores[t] = max(sp_, sn)
                if scores[t] > h:
                    alarms.append(t)
                    sp_, sn = 0.0, 0.0  # restart after alarm
            thr = h
            out_arl = {"note": "ARL0 for k=0.5, h=4 is about 168 for unit-variance Gaussian data; h=5 gives about 465"}

            def explain(i):
                return f"CUSUM statistic exceeded h={h} at index {i} (reference mean {mu0:.4g}, SD {sd0:.4g})"
        out = Out({"method": p.method, "alarms": alarms, "reference_mean": mu0, "reference_std": sd0})
        if p.method == "cusum":
            out.outputs["arl_reference"] = out_arl
        if p.true_change_point is not None:
            after = [a for a in alarms if a >= p.true_change_point]
            out.outputs["detection_delay"] = (after[0] - p.true_change_point) if after else None
            out.outputs["false_alarms_before_change"] = len([a for a in alarms if a < p.true_change_point])
        out.assumptions.append("Reference statistics estimated from the warm-up segment, assumed anomaly-free.")
        return _finish(out, scores, thr, p.labels, explain, x, tolerance=p.event_tolerance)

    # ------------------------------------------------------------------ change points
    @algorithm("change_points", inputs=CPInputs, capabilities=["change_point_detection", "pelt", "binary_segmentation", "regime_shift"],
               backend="ruptures", requires=["ruptures"], complexity="PELT O(n) to O(n^2); Binseg O(n log n)",
               references=["Killick, Fearnhead & Eckley 2012 (PELT)", "Truong, Oudre & Vayatis 2020 (ruptures)"])
    def change_points(self, p: CPInputs, ctx) -> Out:
        """Offline change-point detection (ruptures) with per-regime statistics, adjacent-regime tests and recovery metrics."""
        import ruptures as rpt

        X = _as_2d(p.series, "series")
        n, d = X.shape
        if n < 3 * p.min_size or n > 200_000:
            raise InputValidationError("series length out of range")
        if p.method == "dynp" and n > 5000:
            raise InputValidationError("dynp is O(n^2 K); limited to 5000 points")
        if p.model == "rbf" and n > 20000:
            raise InputValidationError("rbf cost is O(n^2) memory; limited to 20000 points")
        if p.method == "dynp" and p.n_breakpoints is None:
            raise InputValidationError("dynp requires n_breakpoints")
        kw = {"model": p.model, "min_size": p.min_size, "jump": p.jump}
        warnings.filterwarnings("ignore", message="New behaviour in v1.1.5", category=UserWarning)
        algo = {"pelt": rpt.Pelt, "binseg": rpt.Binseg, "bottomup": rpt.BottomUp, "dynp": rpt.Dynp,
                "window": lambda **k: rpt.Window(width=p.window_width, **k)}[p.method](**kw).fit(X)
        sigma2 = float(np.median([np.var(np.diff(X[:, j])) / 2 for j in range(d)])) or 1.0
        if p.n_breakpoints is not None:
            if p.method == "pelt":
                raise InputValidationError("PELT uses a penalty; give penalty or choose binseg/bottomup/window/dynp for a fixed number")
            bk = algo.predict(n_bkps=p.n_breakpoints)
            pen = None
        else:
            if p.penalty is not None:
                pen = p.penalty
            elif p.model == "l2":
                pen = 2 * sigma2 * math.log(n) * d
            elif p.model == "normal":
                pen = 2 * math.log(n) * (d + d * (d + 1) / 2)
            elif p.model == "l1":
                pen = 2 * math.sqrt(sigma2) * math.log(n) * d
            else:
                pen = 2 * math.log(n) * d
            bk = algo.predict(pen=pen)
        cps = [int(b) for b in bk[:-1]]
        bounds = [0, *cps, n]
        regimes = []
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            seg = X[a:b]
            regimes.append({"start": a, "end": b, "mean": seg.mean(0), "std": seg.std(0, ddof=1) if b - a > 1 else np.zeros(d)})
        tests = []
        for i in range(len(regimes) - 1):
            s1, s2 = X[bounds[i]: bounds[i + 1], 0], X[bounds[i + 1]: bounds[i + 2], 0]
            tests.append({"change_point": cps[i], "welch_t_pvalue": float(stats.ttest_ind(s1, s2, equal_var=False).pvalue),
                          "levene_pvalue": float(stats.levene(s1, s2).pvalue), "mean_shift": float(s2.mean() - s1.mean()),
                          "std_ratio": float(s2.std(ddof=1) / max(s1.std(ddof=1), 1e-300))})
        out = Out({"change_points": cps, "n_change_points": len(cps), "penalty": pen, "regimes": regimes, "adjacent_regime_tests": tests,
                   "noise_variance_estimate": sigma2, "method": p.method, "model": p.model})
        out.warnings.append("Adjacent-regime p-values are post-selection (computed on detected boundaries) and are therefore optimistic.")
        if p.true_change_points is not None:
            tp = [c for c in p.true_change_points if any(abs(c - e) <= p.margin for e in cps)]
            matched = [e for e in cps if any(abs(c - e) <= p.margin for c in p.true_change_points)]
            prec = len(matched) / len(cps) if cps else 0.0
            rec = len(tp) / len(p.true_change_points) if p.true_change_points else 1.0
            haus = (max(max(min(abs(a - b) for b in cps) for a in p.true_change_points), max(min(abs(a - b) for b in p.true_change_points) for a in cps))
                    if cps and p.true_change_points else None)
            out.outputs["metrics"] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                                      "hausdorff": haus, "margin": p.margin}
        t = np.arange(n)
        series = {"series": downsample(X[:, 0])[0]}
        fitted = np.concatenate([np.full(r["end"] - r["start"], r["mean"][0]) for r in regimes])
        series["regime mean"] = downsample(fitted)[0]
        out.visualizations.append(viz.line("Change points", downsample(t)[0], series, "index", "value"))
        return out

    # ------------------------------------------------------------------ drift
    @algorithm("distribution_drift", inputs=DriftInputs, capabilities=["data_drift", "ks_test", "psi", "mmd", "covariate_shift"],
               backend="scipy.stats + numpy (MMD permutation test)", deterministic=False,
               complexity="KS/PSI O(n log n) per feature; MMD O(n^2 * permutations)",
               references=["Gretton et al. 2012 (MMD)", "Siddiqi 2006 (PSI)"])
    def distribution_drift(self, p: DriftInputs, ctx) -> Out:
        """Reference-vs-current drift: per-feature KS (Benjamini-Hochberg), PSI, and multivariate RBF-MMD permutation test."""
        R = _as_2d(p.reference, "reference")
        C = _as_2d(p.current, "current")
        if R.shape[1] != C.shape[1]:
            raise InputValidationError("reference and current must have the same number of features")
        if len(R) < 10 or len(C) < 10:
            raise InputValidationError("need at least 10 samples in each set")
        d = R.shape[1]
        names = p.feature_names or [f"x{j}" for j in range(d)]
        if len(names) != d:
            raise InputValidationError("feature_names length mismatch")
        feats = []
        pv = []
        for j in range(d):
            ks = stats.ks_2samp(R[:, j], C[:, j])
            edges = np.unique(np.quantile(R[:, j], np.linspace(0, 1, p.n_bins + 1)))
            edges[0], edges[-1] = -np.inf, np.inf
            pr = np.histogram(R[:, j], edges)[0] / len(R)
            pc = np.histogram(C[:, j], edges)[0] / len(C)
            pr, pc = np.clip(pr, 1e-4, None), np.clip(pc, 1e-4, None)
            psi = float(np.sum((pc - pr) * np.log(pc / pr)))
            feats.append({"feature": names[j], "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue), "psi": psi,
                          "psi_band": "no significant shift" if psi < 0.1 else "moderate shift" if psi < 0.25 else "major shift",
                          "mean_shift_in_ref_sd": float((C[:, j].mean() - R[:, j].mean()) / (R[:, j].std(ddof=1) or 1.0))})
            pv.append(ks.pvalue)
        pv = np.array(pv)
        order = np.argsort(pv)
        bh = np.empty(d)
        bh[order] = np.minimum.accumulate((pv[order] * d / np.arange(1, d + 1))[::-1])[::-1]
        for j in range(d):
            feats[j]["ks_pvalue_bh"] = float(min(bh[j], 1.0))
            feats[j]["drift"] = bool(bh[j] < p.alpha)
        rng = ctx.rng()
        Rs = R[rng.choice(len(R), min(len(R), p.max_mmd_samples), replace=False)]
        Cs = C[rng.choice(len(C), min(len(C), p.max_mmd_samples), replace=False)]
        mu, sd = Rs.mean(0), Rs.std(0) + 1e-12
        Z = np.vstack([(Rs - mu) / sd, (Cs - mu) / sd])
        from scipy.spatial.distance import cdist

        D2 = cdist(Z, Z, "sqeuclidean")
        bw = np.median(D2[np.triu_indices(len(Z), 1)]) or 1.0
        K = np.exp(-D2 / bw)
        nr = len(Rs)

        def mmd2(perm):
            a, b = perm[:nr], perm[nr:]
            Kaa, Kbb, Kab = K[np.ix_(a, a)], K[np.ix_(b, b)], K[np.ix_(a, b)]
            m_, n_ = len(a), len(b)
            return ((Kaa.sum() - np.trace(Kaa)) / (m_ * (m_ - 1)) + (Kbb.sum() - np.trace(Kbb)) / (n_ * (n_ - 1)) - 2 * Kab.mean())

        idx = np.arange(len(Z))
        stat = float(mmd2(idx))
        mmd_p = None
        if p.n_permutations:
            null = []
            for k in range(p.n_permutations):
                if k % 50 == 0:
                    ctx.check_cancelled()
                null.append(mmd2(rng.permutation(idx)))
            mmd_p = float((1 + np.sum(np.array(null) >= stat)) / (p.n_permutations + 1))
        out = Out({"features": feats, "mmd2_unbiased": stat, "mmd_pvalue": mmd_p, "mmd_bandwidth": float(bw),
                   "n_drifted_features": int(sum(f["drift"] for f in feats)),
                   "overall_drift": bool((mmd_p is not None and mmd_p < p.alpha) or any(f["drift"] for f in feats))})
        out.assumptions.append("Samples within each set are i.i.d.; temporal autocorrelation inflates false drift alarms.")
        out.visualizations.append(viz.bar("PSI by feature", names, [f["psi"] for f in feats], "PSI"))
        if mmd_p is not None:
            out.uncertainty.append(UncertaintyEstimate(quantity="mmd_pvalue", estimate=mmd_p, std=math.sqrt(mmd_p * (1 - mmd_p) / (p.n_permutations + 1)),
                                                       kind="standard_error", source="numerical", method="permutation Monte Carlo error"))
        return out
