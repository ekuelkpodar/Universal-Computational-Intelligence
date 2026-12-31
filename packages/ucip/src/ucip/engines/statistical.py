"""Engine 03 — Statistical Engine: descriptive statistics, tests, regression, survival, power,
bootstrap, multiple testing, distribution fitting, missing data and effect sizes."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field
from scipy import stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Obs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array

MAX_N = 1_000_000
Column = list[float | None]

FIT_DISTRIBUTIONS = {
    "norm": stats.norm, "lognorm": stats.lognorm, "expon": stats.expon, "gamma": stats.gamma,
    "weibull_min": stats.weibull_min, "beta": stats.beta, "t": stats.t, "logistic": stats.logistic,
    "laplace": stats.laplace, "uniform": stats.uniform, "gumbel_r": stats.gumbel_r, "pareto": stats.pareto,
    "cauchy": stats.cauchy, "chi2": stats.chi2,
}


def _clean(x, name: str, min_n: int = 2) -> np.ndarray:
    """Drop None/NaN entries (missing) and validate the remainder."""
    a = np.array([np.nan if v is None else v for v in x], dtype=float)
    if a.size > MAX_N:
        raise InputValidationError(f"{name}: more than {MAX_N} values")
    if np.any(np.isinf(a)):
        raise InputValidationError(f"{name}: contains infinite values")
    a = a[~np.isnan(a)]
    if a.size < min_n:
        raise InputValidationError(f"{name}: needs at least {min_n} non-missing values, got {a.size}")
    return a


def _mean_ci(a: np.ndarray, level: float) -> tuple[float, float]:
    n = a.size
    se = a.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return float(a.mean() - h), float(a.mean() + h)


def _cohen_d(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    nx, ny = x.size, y.size
    sp_ = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    d = (x.mean() - y.mean()) / sp_ if sp_ > 0 else float("nan")
    J = 1 - 3 / (4 * (nx + ny) - 9)
    g = d * J
    se_d = np.sqrt((nx + ny) / (nx * ny) + d**2 / (2 * (nx + ny)))
    return {"cohen_d": float(d), "hedges_g": float(g), "se_d": float(se_d),
            "d_ci95": [float(d - 1.959964 * se_d), float(d + 1.959964 * se_d)],
            "g_ci95": [float((d - 1.959964 * se_d) * J), float((d + 1.959964 * se_d) * J)]}


def _adjust(p: np.ndarray, method: str) -> np.ndarray:
    m = p.size
    order = np.argsort(p)
    ps = p[order]
    if method == "bonferroni":
        adj = np.minimum(ps * m, 1)
    elif method == "holm":
        adj = np.minimum(np.maximum.accumulate(ps * (m - np.arange(m))), 1)
    elif method in ("bh", "by"):
        c = np.sum(1.0 / np.arange(1, m + 1)) if method == "by" else 1.0
        raw = ps * m * c / np.arange(1, m + 1)
        adj = np.minimum(np.minimum.accumulate(raw[::-1])[::-1], 1)
    else:  # pragma: no cover - guarded by Literal
        raise InputValidationError(method)
    out = np.empty(m)
    out[order] = adj
    return out


def _normality(a: np.ndarray) -> dict[str, float | bool | None]:
    if a.size < 3:
        return {"shapiro_p": None, "normal_at_0.05": None}
    sub = a[:5000]
    p = float(stats.shapiro(sub).pvalue)
    return {"shapiro_p": p, "normal_at_0.05": p > 0.05}


# --------------------------------------------------------------------- inputs
class DescriptiveInputs(Inputs):
    data: dict[str, Column] = Field(..., description="column name -> values (null = missing)")
    confidence_level: float = Field(0.95, gt=0.5, lt=1)


class MissingInputs(Inputs):
    data: dict[str, Column]


class CorrelationInputs(Inputs):
    data: dict[str, Column] = Field(..., description="two or more numeric columns of equal length")
    method: Literal["pearson", "spearman", "kendall"] = "pearson"
    confidence_level: float = Field(0.95, gt=0.5, lt=1)


class TestInputs(Inputs):
    test: Literal["t_one_sample", "t_two_sample", "welch", "paired_t", "mann_whitney", "wilcoxon", "chi_square",
                  "ks_two_sample", "ks_normal", "shapiro", "anova_oneway", "kruskal"]
    x: Column | None = None
    y: Column | None = None
    groups: list[Column] | None = Field(None, max_length=100, description="samples for ANOVA/Kruskal")
    table: list[list[float]] | None = Field(None, description="contingency table for chi_square")
    mu: float = Field(0.0, description="null mean for t_one_sample / null median shift for wilcoxon")
    alternative: Literal["two-sided", "less", "greater"] = "two-sided"
    alpha: float = Field(0.05, gt=0, lt=1)


class RegressionInputs(Inputs):
    X: dict[str, list[float]] = Field(..., description="predictor name -> values")
    y: list[Obs]
    model: Literal["ols", "logistic", "glm"] = "ols"
    family: Literal["gaussian", "binomial", "poisson", "gamma"] = "gaussian"
    add_intercept: bool = True
    robust_se: Literal["none", "HC0", "HC1", "HC2", "HC3", "HAC", "cluster"] = Field(
        "none", description="HC0 (White), HC1 (HC0 * n/(n-k)), HC2 (1/(1-h_ii)), HC3 (1/(1-h_ii)^2), HAC (Newey-West, "
                            "Bartlett kernel, rows in time order), cluster (CR1)")
    hac_maxlags: int | None = Field(None, ge=0, description="HAC lag truncation; default floor(4 (n/100)^(2/9)) "
                                                            "(Newey and West 1994)")
    clusters: list[str | int] | None = Field(None, description="cluster label per observation (robust_se='cluster'): "
                                                              "CR1 sandwich, t inference with G - 1 df")
    confidence_level: float = Field(0.95, gt=0.5, lt=1)


def _ols_qr(X: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray] | None:
    """OLS by Householder QR: b = R^-1 Q'y and se_i = s * ||row_i(R^-1)||. None when X is rank deficient."""
    from scipy.linalg import solve_triangular

    Q, R = np.linalg.qr(X)
    d = np.abs(np.diag(R))
    if d.size == 0 or d.min() <= d.max() * max(X.shape) * np.finfo(float).eps:
        return None
    b = solve_triangular(R, Q.T @ y)
    r = y - X @ b
    s2 = float(r @ r) / (y.size - X.shape[1])
    Ri = solve_triangular(R, np.eye(R.shape[0]))
    return {"params": b, "bse": np.sqrt(s2 * np.sum(Ri ** 2, axis=1)), "resid": r}


class NonlinearRegressionInputs(Inputs):
    model: str = Field(..., max_length=2000, description="expression for y in the predictors and parameters, e.g. "
                       "'b1*(1 - exp(-b2*x))' (parsed by the safe expression parser, never eval)")
    X: dict[str, list[float]] = Field(..., min_length=1, max_length=20, description="predictor name -> values")
    y: list[Obs] = Field(..., min_length=2, max_length=MAX_N)
    start: dict[str, float] = Field(..., min_length=1, max_length=50, description="parameter name -> starting value")
    method: Literal["lm", "trf"] = Field("lm", description="lm: MINPACK Levenberg-Marquardt; trf: trust-region reflective")
    max_evaluations: int = Field(20_000, ge=10, le=1_000_000)
    tolerance: float = Field(1e-15, gt=0, le=1e-4, description="xtol = ftol = gtol")
    confidence_level: float = Field(0.95, gt=0.5, lt=1)


class KMInputs(Inputs):
    times: list[float] = Field(..., max_length=MAX_N)
    events: list[int] = Field(..., description="1 = event observed, 0 = right-censored")
    groups: list[str] | None = None
    confidence_level: float = Field(0.95, gt=0.5, lt=1)


class PowerInputs(Inputs):
    test: Literal["t_two_sample", "t_one_sample", "anova", "proportions_z"] = "t_two_sample"
    effect_size: float | None = Field(None, gt=0, description="Cohen d (t), Cohen f (anova) or Cohen h (proportions)")
    nobs: float | None = Field(None, gt=1, description="n per group (t_two_sample, proportions), n (one sample), total n (anova)")
    alpha: float | None = Field(0.05, gt=0, lt=1)
    power: float | None = Field(None, gt=0, lt=1)
    k_groups: int = Field(3, ge=2, le=100)
    ratio: float = Field(1.0, gt=0, description="n2/n1 for two-sample tests")
    alternative: Literal["two-sided", "larger", "smaller"] = "two-sided"


class BootstrapInputs(Inputs):
    x: list[Obs] = Field(..., min_length=3)
    y: list[Obs] | None = Field(None, description="second sample (paired) for correlation / mean difference")
    statistic: Literal["mean", "median", "std", "var", "trimmed_mean", "pearson_r", "mean_difference"] = "mean"
    method: Literal["percentile", "basic", "BCa"] = "BCa"
    n_resamples: int = Field(5000, ge=100, le=100_000)
    confidence_level: float = Field(0.95, gt=0.5, lt=1)


class MultipleTestingInputs(Inputs):
    p_values: list[float] = Field(..., min_length=1, max_length=1_000_000)
    method: Literal["bonferroni", "holm", "bh", "by"] = "bh"
    alpha: float = Field(0.05, gt=0, lt=1)


class FitInputs(Inputs):
    x: list[Obs] = Field(..., min_length=5)
    candidates: list[str] = Field(["norm", "lognorm", "expon", "gamma", "weibull_min"], min_length=1, max_length=14)


class EffectInputs(Inputs):
    x: list[Obs] | None = None
    y: list[Obs] | None = None
    groups: list[list[Obs]] | None = None


class StatisticalEngine(Engine):
    id = "statistical"
    number = 3
    name = "Statistical Engine"
    description = ("Classical statistics: descriptive analysis/EDA, correlation, hypothesis tests with effect sizes and "
                   "assumption checks, OLS/logistic/GLM regression with diagnostics, nonlinear least squares, Kaplan-Meier survival with log-rank "
                   "test, power analysis, bootstrap confidence intervals, multiple-testing correction, distribution "
                   "fitting and missing-data analysis.")
    subsystem = "statistics"
    domains = ["biology", "medicine", "social-science", "economics", "engineering", "psychology", "ecology"]
    primary_packages = ["numpy", "scipy", "statsmodels"]
    optional_packages = ["lifelines", "pingouin"]
    data_modalities = ["tabular", "samples", "contingency-tables", "time-to-event"]
    assumptions = ["Observations are independent unless a paired/repeated design is declared.",
                   "Missing values (null) are dropped per analysis (complete-case), which assumes MCAR."]
    limitations = ["Mixed-effects and multilevel models are not provided.",
                   "Missing-data analysis is descriptive; Little's MCAR test and multiple imputation are not implemented.",
                   "Survival analysis offers Kaplan-Meier and log-rank only (no Cox model)."]
    planned = ["Cox proportional hazards (lifelines adapter)", "mixed-effects models", "Little's MCAR test",
               "multiple imputation", "repeated-measures ANOVA / post-hoc tests"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("OLS on synthetic data y = 1 + 2 x1 - 3 x2 + N(0, 0.5^2) (n=500, seed 0) recovers coefficients within "
                 "their 95% CIs; Kaplan-Meier on a censoring-free sample equals the empirical survival function. External: "
                 "all 58 NIST StRD univariate, ANOVA, linear and nonlinear datasets against certified values "
                 "(docs/EXTERNAL_VALIDATION.md).")

    # -------------------------------------------------------------- descriptive
    @algorithm("descriptive", inputs=DescriptiveInputs, capabilities=["descriptive_statistics", "exploratory_data_analysis"],
               backend="numpy/scipy.stats", complexity="O(n log n) per column")
    def descriptive(self, p: DescriptiveInputs, ctx) -> Out:
        """Per-column summary statistics with a t-based confidence interval for the mean and a normality check."""
        res = {}
        out = Out({"columns": res})
        for name, col in p.data.items():
            a = _clean(col, name, 1)
            n = a.size
            q = np.percentile(a, [0, 5, 25, 50, 75, 95, 100])
            r = {"n": n, "missing": len(col) - n, "mean": float(a.mean()), "std": float(a.std(ddof=1)) if n > 1 else None,
                 "sem": float(a.std(ddof=1) / np.sqrt(n)) if n > 1 else None, "min": q[0], "p05": q[1], "q1": q[2],
                 "median": q[3], "q3": q[4], "p95": q[5], "max": q[6], "iqr": q[4] - q[2],
                 "skewness": float(stats.skew(a)) if n > 2 else None, "excess_kurtosis": float(stats.kurtosis(a)) if n > 3 else None,
                 "n_unique": int(np.unique(a).size)}
            if n > 1:
                lo, hi = _mean_ci(a, p.confidence_level)
                r["mean_ci"] = [lo, hi]
                r.update(_normality(a))
                out.uncertainty.append(UncertaintyEstimate(quantity=f"mean({name})", estimate=r["mean"], lower=lo, upper=hi,
                                                           level=p.confidence_level, kind="confidence_interval",
                                                           source="parameter", method="Student t",
                                                           interpretation="Frequentist CI for the population mean (assumes i.i.d., approx. normal mean)."))
            out_lo, out_hi = q[2] - 1.5 * r["iqr"], q[4] + 1.5 * r["iqr"]
            r["n_outliers_tukey"] = int(np.sum((a < out_lo) | (a > out_hi)))
            res[name] = r
            if len(res) <= 6:
                out.visualizations.append(viz.histogram(f"Distribution of {name}", a[:20000].tolist()))
            if n < 30:
                out.warnings.append(f"{name}: small sample (n={n}); estimates of skewness/kurtosis are unreliable.")
        return out

    @algorithm("missing_data", inputs=MissingInputs, capabilities=["missing_data_analysis"], backend="numpy")
    def missing_data(self, p: MissingInputs, ctx) -> Out:
        """Missingness counts, patterns and co-missingness correlation (descriptive; no MCAR test)."""
        lens = {len(v) for v in p.data.values()}
        if len(lens) != 1:
            raise InputValidationError("all columns must have equal length")
        names = list(p.data)
        M = np.array([[v is None or (isinstance(v, float) and np.isnan(v)) for v in p.data[c]] for c in names]).T
        n = M.shape[0]
        patterns: dict[str, int] = {}
        for row in M:
            key = "".join("M" if b else "." for b in row)
            patterns[key] = patterns.get(key, 0) + 1
        corr = None
        if M.shape[1] > 1:
            std = M.std(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = np.where(np.outer(std, std) > 0, np.corrcoef(M.T.astype(float)), np.nan)
        out = Out({"n_rows": n, "columns": names,
                   "missing_count": dict(zip(names, M.sum(axis=0).tolist(), strict=True)),
                   "missing_fraction": dict(zip(names, (M.mean(axis=0)).tolist(), strict=True)),
                   "complete_rows": int(np.sum(~M.any(axis=1))),
                   "patterns": dict(sorted(patterns.items(), key=lambda kv: -kv[1])[:50]),
                   "pattern_legend": "one character per column in order: 'M' missing, '.' observed",
                   "missingness_correlation": corr})
        frac = M.mean()
        if frac > 0.05:
            out.warnings.append(f"{frac:.1%} of cells are missing; complete-case analysis may be biased unless data are MCAR.")
        out.visualizations.append(viz.bar("Missing fraction per column", names, M.mean(axis=0).tolist(), "fraction missing"))
        return out

    # -------------------------------------------------------------- correlation
    @algorithm("correlation", inputs=CorrelationInputs, capabilities=["correlation_analysis", "covariance"],
               backend="scipy.stats pearsonr/spearmanr/kendalltau", complexity="O(k^2 n log n)",
               assumptions=["Pearson measures linear association; rank methods measure monotone association",
                            "Correlation does not imply causation"])
    def correlation(self, p: CorrelationInputs, ctx) -> Out:
        """Pairwise correlation matrix with p-values and CIs, plus covariance (pairwise-complete rows)."""
        names = list(p.data)
        if len(names) < 2:
            raise InputValidationError("need at least two columns")
        if len({len(v) for v in p.data.values()}) != 1:
            raise InputValidationError("columns must have equal length")
        X = np.array([[np.nan if v is None else v for v in p.data[c]] for c in names], dtype=float).T
        k = len(names)
        R, P, N = np.eye(k), np.zeros((k, k)), np.zeros((k, k), dtype=int)
        pairs = []
        fn = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[p.method]
        for i in range(k):
            for j in range(i + 1, k):
                ok = ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
                xi, xj = X[ok, i], X[ok, j]
                if ok.sum() < 3:
                    raise InputValidationError(f"{names[i]}/{names[j]}: fewer than 3 complete pairs")
                res = fn(xi, xj)
                r, pv = float(res.statistic), float(res.pvalue)
                R[i, j] = R[j, i] = r
                P[i, j] = P[j, i] = pv
                N[i, j] = N[j, i] = ok.sum()
                n = ok.sum()
                ci = None
                if n > 3 and abs(r) < 1:
                    se = 1 / np.sqrt(n - 3) * (np.sqrt(1 + r**2 / 2) if p.method == "spearman" else 1.0)
                    if p.method == "kendall":
                        se = np.sqrt(0.437 / (n - 4)) if n > 4 else np.nan
                    z = np.arctanh(r)
                    h = stats.norm.ppf(0.5 + p.confidence_level / 2) * se
                    ci = [float(np.tanh(z - h)), float(np.tanh(z + h))]
                pairs.append({"x": names[i], "y": names[j], "r": r, "p_value": pv, "n": int(n), "ci": ci})
                if ci is not None:
                    out_ci = UncertaintyEstimate(quantity=f"{p.method}({names[i]},{names[j]})", estimate=r, lower=ci[0],
                                                 upper=ci[1], level=p.confidence_level, kind="confidence_interval",
                                                 source="parameter", method="Fisher z-transform (Bonett-Wright / Fieller SE for rank methods)",
                                                 interpretation="Approximate frequentist CI for the population correlation.")
                    pairs[-1]["_u"] = out_ci
        complete = ~np.isnan(X).any(axis=1)
        cov = np.cov(X[complete].T) if complete.sum() > 1 else None
        unc = [pp.pop("_u") for pp in pairs if "_u" in pp]
        out = Out({"method": p.method, "variables": names, "correlation": R, "p_values": P, "n_pairs": N,
                   "pairs": pairs, "covariance_complete_cases": cov, "n_complete_cases": int(complete.sum())})
        out.uncertainty.extend(unc)
        out.visualizations.append(viz.heatmap(f"{p.method.title()} correlation", R.tolist(), names, names))
        out.warnings.append("Correlation coefficients describe association only; they do not establish causation. "
                            "p-values are not adjusted for multiple comparisons (use multiple_testing).")
        return out

    # ---------------------------------------------------------------- tests
    @algorithm("hypothesis_test", inputs=TestInputs,
               capabilities=["hypothesis_testing", "t_test", "nonparametric_tests", "anova", "chi_square_test", "normality_test"],
               backend="scipy.stats", complexity="O(n log n)")
    def hypothesis_test(self, p: TestInputs, ctx) -> Out:
        """Classical hypothesis tests reporting statistic, p-value, effect size, CI and assumption checks."""
        t = p.test
        res: dict = {"test": t, "alternative": p.alternative, "alpha": p.alpha}
        out = Out(res)

        def need(v, name, min_n=2):
            if v is None:
                raise InputValidationError(f"test '{t}' requires '{name}'")
            return _clean(v, name, min_n)

        if t == "t_one_sample":
            x = need(p.x, "x")
            r = stats.ttest_1samp(x, p.mu, alternative=p.alternative)
            ci = r.confidence_interval(1 - p.alpha)
            d = (x.mean() - p.mu) / x.std(ddof=1)
            res.update(statistic=r.statistic, df=r.df, p_value=r.pvalue, n=x.size, mean=x.mean(),
                       effect_size={"cohen_d": d, "hedges_g": d * (1 - 3 / (4 * (x.size - 1) - 1))},
                       mean_ci=[ci.low, ci.high], assumptions_check={"normality_x": _normality(x)})
        elif t in ("t_two_sample", "welch"):
            x, y = need(p.x, "x"), need(p.y, "y")
            r = stats.ttest_ind(x, y, equal_var=(t == "t_two_sample"), alternative=p.alternative)
            ci = r.confidence_interval(1 - p.alpha)
            lev = stats.levene(x, y)
            res.update(statistic=r.statistic, df=r.df, p_value=r.pvalue, n=[x.size, y.size],
                       mean_difference=x.mean() - y.mean(), mean_difference_ci=[ci.low, ci.high],
                       effect_size=_cohen_d(x, y),
                       assumptions_check={"normality_x": _normality(x), "normality_y": _normality(y),
                                          "levene_p": float(lev.pvalue), "equal_variance_at_0.05": bool(lev.pvalue > 0.05)})
            if t == "t_two_sample" and lev.pvalue < 0.05:
                out.warnings.append("Levene test suggests unequal variances; prefer the Welch test.")
        elif t == "paired_t":
            x, y = need(p.x, "x"), need(p.y, "y")
            if x.size != y.size:
                raise InputValidationError("paired test needs equal-length x and y (no missing values)")
            r = stats.ttest_rel(x, y, alternative=p.alternative)
            ci = r.confidence_interval(1 - p.alpha)
            dd = x - y
            dz = dd.mean() / dd.std(ddof=1)
            res.update(statistic=r.statistic, df=r.df, p_value=r.pvalue, n=x.size, mean_difference=dd.mean(),
                       mean_difference_ci=[ci.low, ci.high], effect_size={"cohen_dz": dz},
                       assumptions_check={"normality_differences": _normality(dd)})
        elif t == "mann_whitney":
            x, y = need(p.x, "x"), need(p.y, "y")
            r = stats.mannwhitneyu(x, y, alternative=p.alternative)
            u = float(r.statistic)
            res.update(statistic=u, p_value=r.pvalue, n=[x.size, y.size],
                       effect_size={"common_language_effect_size": u / (x.size * y.size),
                                    "rank_biserial": 2 * u / (x.size * y.size) - 1},
                       hodges_lehmann_shift=float(np.median(np.subtract.outer(x, y))) if x.size * y.size <= 4_000_000 else None)
        elif t == "wilcoxon":
            x = need(p.x, "x")
            dd = x - (_clean(p.y, "y") if p.y is not None else p.mu)
            r = stats.wilcoxon(dd, alternative=p.alternative)
            npos = np.sum(dd != 0)
            T = float(r.statistic)
            res.update(statistic=T, p_value=r.pvalue, n=int(npos),
                       effect_size={"matched_pairs_rank_biserial_magnitude": float(1 - 4 * T / (npos * (npos + 1))) if p.alternative == "two-sided" else None})
        elif t == "chi_square":
            if p.table is None:
                raise InputValidationError("chi_square requires 'table'")
            tab = as_array(p.table, "table", 2)
            if tab.min() < 0:
                raise InputValidationError("contingency table must be non-negative counts")
            r = stats.chi2_contingency(tab)
            n = tab.sum()
            k = min(tab.shape) - 1
            v = np.sqrt(r.statistic / (n * k)) if k > 0 else float("nan")
            res.update(statistic=r.statistic, df=r.dof, p_value=r.pvalue, n=n, expected=r.expected_freq,
                       effect_size={"cramers_v": v},
                       assumptions_check={"min_expected": float(r.expected_freq.min()),
                                          "expected_ge_5": bool(np.all(r.expected_freq >= 5))})
            if np.any(r.expected_freq < 5):
                out.warnings.append("Some expected counts < 5: the chi-square approximation may be poor (consider Fisher's exact test).")
        elif t == "ks_two_sample":
            x, y = need(p.x, "x"), need(p.y, "y")
            r = stats.ks_2samp(x, y, alternative=p.alternative)
            res.update(statistic=r.statistic, p_value=r.pvalue, n=[x.size, y.size])
        elif t == "ks_normal":
            x = need(p.x, "x", 5)
            r = stats.kstest((x - x.mean()) / x.std(ddof=1), "norm")
            res.update(statistic=r.statistic, p_value=r.pvalue, n=x.size)
            out.warnings.append("Parameters are estimated from the data, so the KS p-value is conservative (Lilliefors correction not applied).")
        elif t == "shapiro":
            x = need(p.x, "x", 3)
            if x.size > 5000:
                out.warnings.append("Shapiro-Wilk p-value is approximate for n > 5000.")
            r = stats.shapiro(x)
            res.update(statistic=r.statistic, p_value=r.pvalue, n=x.size)
        else:  # anova_oneway, kruskal
            if not p.groups or len(p.groups) < 2:
                raise InputValidationError(f"{t} requires 'groups' with >= 2 samples")
            gs = [_clean(g, f"groups[{i}]") for i, g in enumerate(p.groups)]
            # Shift by one observation first: for data with many constant leading digits (1e12 + 0.1, NIST StRD
            # SmLs07-09) the subtraction is exact, and the means and sums of squares are then taken on small
            # numbers. Means of the raw values lose digits there.
            shift = float(gs[0][0])
            ds = [g - shift for g in gs]
            alld = np.concatenate(ds)
            gm = alld.mean()
            ss_b = float(sum(d.size * (d.mean() - gm) ** 2 for d in ds))
            ss_t = float(np.sum((alld - gm) ** 2))
            k, N = len(gs), alld.size
            if t == "anova_oneway":
                if N <= k:
                    raise InputValidationError("anova_oneway needs more observations than groups")
                # within-group sum of squares from deviations, not as total minus between
                ss_w = float(sum(np.sum((d - d.mean()) ** 2) for d in ds))
                ms_b, ms_w = ss_b / (k - 1), ss_w / (N - k)
                F = ms_b / ms_w if ms_w > 0 else float("inf")
                omega = (ss_b - (k - 1) * ms_w) / (ss_t + ms_w)
                lev = stats.levene(*gs)
                res.update(statistic=F, df=[k - 1, N - k], p_value=float(stats.f.sf(F, k - 1, N - k)), n=[g.size for g in gs],
                           anova_table={"between": {"df": k - 1, "sum_sq": float(ss_b), "mean_sq": float(ms_b), "F": F},
                                        "within": {"df": N - k, "sum_sq": ss_w, "mean_sq": float(ms_w)},
                                        "total": {"df": N - 1, "sum_sq": ss_t}},
                           r_squared=float(ss_b / (ss_b + ss_w)), residual_sd=float(np.sqrt(ms_w)),
                           effect_size={"eta_squared": ss_b / ss_t, "omega_squared": omega},
                           assumptions_check={"levene_p": float(lev.pvalue),
                                              "normality_groups": [_normality(g) for g in gs]})
            else:
                r = stats.kruskal(*gs)
                H = float(r.statistic)
                res.update(statistic=H, df=k - 1, p_value=r.pvalue, n=[g.size for g in gs],
                           effect_size={"epsilon_squared": H / ((N**2 - 1) / (N + 1)),
                                        "eta_squared_H": (H - k + 1) / (N - k)})
            out.visualizations.append(viz.bar("Group means", [f"group {i}" for i in range(k)], [g.mean() for g in gs], "mean"))
        res["reject_null"] = bool(res["p_value"] < p.alpha)
        res["interpretation"] = (f"p = {res['p_value']:.4g} {'<' if res['reject_null'] else '>='} alpha = {p.alpha}: "
                                 f"{'reject' if res['reject_null'] else 'fail to reject'} H0. A p-value is not the probability "
                                 "that H0 is true; consider the effect size and CI.")
        ac = res.get("assumptions_check", {})
        for key, v in ac.items():
            if isinstance(v, dict) and v.get("normal_at_0.05") is False:
                out.check(f"normality:{key}", False, v, severity="warning")
        return out

    # -------------------------------------------------------------- regression
    @algorithm("regression", inputs=RegressionInputs, capabilities=["linear_regression", "logistic_regression", "glm",
               "regression_diagnostics"], backend="statsmodels OLS/Logit/GLM", requires=["statsmodels"],
               complexity="O(n p^2)", assumptions=["Correct model specification", "Independent observations",
                                                   "OLS: homoscedastic, normally distributed errors for exact inference"])
    def regression(self, p: RegressionInputs, ctx) -> Out:
        """OLS / logistic / GLM with coefficients, CIs, p-values, fit statistics and residual diagnostics."""
        import statsmodels.api as sm
        from statsmodels.stats.diagnostic import het_breuschpagan
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        from statsmodels.stats.stattools import durbin_watson, jarque_bera

        names = list(p.X)
        if not names:
            raise InputValidationError("X needs at least one predictor")
        y = as_array(p.y, "y", 1)
        X = np.column_stack([as_array(p.X[k], f"X.{k}", 1) for k in names])
        if X.shape[0] != y.size:
            raise InputValidationError("X columns and y must have equal length")
        if p.add_intercept:
            X = np.column_stack([np.ones(y.size), X])
            names = ["const", *names]
        if y.size <= X.shape[1]:
            raise InputValidationError("need more observations than parameters")
        alpha = 1 - p.confidence_level
        kw: dict = {"cov_type": p.robust_se} if p.robust_se in ("HC0", "HC1", "HC2", "HC3") else {}
        hac_lags = None
        if p.robust_se == "HAC":
            hac_lags = p.hac_maxlags if p.hac_maxlags is not None else int(np.floor(4 * (y.size / 100) ** (2 / 9)))
            if hac_lags >= y.size:
                raise InputValidationError(f"hac_maxlags must be below the number of observations ({y.size})")
            # plain Newey-West: Bartlett weights 1 - l/(L+1), no n/(n-k) small-sample factor
            kw = {"cov_type": "HAC", "cov_kwds": {"maxlags": hac_lags, "kernel": "bartlett", "use_correction": False}}
        elif p.hac_maxlags is not None:
            raise InputValidationError("hac_maxlags is only used with robust_se='HAC'")
        n_clusters = None
        if p.robust_se == "cluster":
            if p.clusters is None or len(p.clusters) != y.size:
                raise InputValidationError("robust_se='cluster' needs one cluster label per observation (clusters)")
            codes = np.unique(np.asarray([str(c) for c in p.clusters]), return_inverse=True)[1]
            n_clusters = int(codes.max()) + 1
            if n_clusters < 2:
                raise InputValidationError("cluster-robust standard errors need at least 2 clusters")
            # CR1: G/(G-1) * (N-1)/(N-K) small-sample factor; t (and F) inference with G - 1 degrees of freedom
            kw = {"cov_type": "cluster", "cov_kwds": {"groups": codes, "use_correction": True, "df_correction": True},
                  "use_t": True}
        elif p.clusters is not None:
            raise InputValidationError("clusters is only used with robust_se='cluster'")
        # Coefficients with a component in the null space of X are not identifiable. Whether statsmodels' QR fit
        # raises or returns NaN for them depends on the LAPACK build (numpy 2.4 raises, 2.5 returns NaN), so the
        # rank-deficient case is decided here, the same way on every stack.
        sv, Vt = np.linalg.svd(X, full_matrices=False)[1:]
        x_rank = int(np.sum(sv > sv[0] * max(X.shape) * np.finfo(float).eps)) if sv.size and sv[0] > 0 else 0
        unidentified = (np.any(np.abs(Vt[x_rank:]) > 1e-8, axis=0) if x_rank < X.shape[1]
                        else np.zeros(X.shape[1], bool))
        if p.model == "ols":
            fit = sm.OLS(y, X).fit(method="qr" if x_rank == X.shape[1] else "pinv", **kw)
        elif p.model == "logistic":
            if not np.all(np.isin(y, [0, 1])):
                raise InputValidationError("logistic regression needs y in {0, 1}")
            fit = sm.Logit(y, X).fit(disp=0, **kw)
        else:
            fam = {"gaussian": sm.families.Gaussian(), "binomial": sm.families.Binomial(),
                   "poisson": sm.families.Poisson(), "gamma": sm.families.Gamma(sm.families.links.Log())}[p.family]
            fit = sm.GLM(y, X, family=fam).fit(**kw)
        ci = np.asarray(fit.conf_int(alpha))
        coefs = {n: {"estimate": float(fit.params[i]), "std_error": float(fit.bse[i]), "statistic": float(fit.tvalues[i]),
                     "p_value": float(fit.pvalues[i]), "ci": [float(ci[i, 0]), float(ci[i, 1])]} for i, n in enumerate(names)}
        for i, n in enumerate(names):
            if unidentified[i]:
                coefs[n].update(std_error=None, statistic=None, p_value=None, ci=[None, None])
        qr = _ols_qr(X, y) if p.model == "ols" else None
        if qr is not None and p.robust_se == "none":
            # Householder QR with standard errors from R^-1, never from (X'X)^-1: this keeps ill-conditioned designs
            # (e.g. high-degree polynomials) accurate; see docs/EXTERNAL_VALIDATION.md (NIST StRD).
            dof = y.size - X.shape[1]
            tq = float(stats.t.ppf(1 - alpha / 2, dof))
            for i, n in enumerate(names):
                b, se = float(qr["params"][i]), float(qr["bse"][i])
                tv = b / se if se > 0 else float("inf")
                coefs[n] = {"estimate": b, "std_error": se, "statistic": tv,
                            "p_value": float(2 * stats.t.sf(abs(tv), dof)), "ci": [b - tq * se, b + tq * se]}
        res: dict = {"model": p.model, "n": int(y.size), "n_parameters": X.shape[1], "coefficients": coefs,
                     "aic": float(fit.aic), "bic": float(fit.bic), "log_likelihood": float(fit.llf),
                     "covariance_type": p.robust_se}
        out = Out(res)
        res["design_rank"] = x_rank
        for i, n in enumerate(names):
            coefs[n]["identifiable"] = not bool(unidentified[i])
        out.check("full_rank_design", x_rank == X.shape[1], {"rank": x_rank, "parameters": X.shape[1]},
                  severity="warning")
        if x_rank < X.shape[1]:
            out.warnings.append(f"the design has rank {x_rank} < {X.shape[1]} parameters: coefficients "
                                f"{[n for i, n in enumerate(names) if unidentified[i]]} are not identifiable. Their "
                                "estimates are one (minimum-norm) solution among infinitely many and carry no "
                                "standard error, p-value or interval; drop or combine the collinear predictors")
        if hac_lags is not None:
            res["hac_maxlags"] = hac_lags
            out.assumptions.append("HAC: observations are in time order and serial correlation dies out within "
                                   f"{hac_lags} lags")
        if n_clusters is not None:
            res["n_clusters"] = n_clusters
            res["inference_df"] = n_clusters - 1
            if n_clusters < 30:
                out.warnings.append(f"only {n_clusters} clusters: CR1 cluster-robust standard errors are biased "
                                    "downward with few clusters, so intervals may be too narrow (consider a wild "
                                    "cluster bootstrap)")
        if p.robust_se in ("HC2", "HC3") and p.model == "ols":
            # HC2/HC3 weight each squared residual by 1 / (1 - h_ii) or 1 / (1 - h_ii)^2. A point with h_ii = 1 is fitted
            # exactly (residual 0), so its contribution is 0 / 0: the robust covariance, and every SE, CI and p-value,
            # is not estimable.
            q = np.linalg.qr(X)[0]
            h = np.sum(q * q, axis=1)
            res["max_leverage"] = float(h.max())
            bad = np.flatnonzero(h > 1 - 1e-8)
            out.check(f"{p.robust_se.lower()}_leverage_below_one", bad.size == 0, res["max_leverage"])
            if bad.size:
                out.warnings.append(f"{p.robust_se} is not estimable: observations {bad.tolist()} have leverage 1 (each is fitted "
                                    "exactly), so the reported robust standard errors, intervals and p-values are "
                                    "meaningless; remove or model these points, or use robust_se='none'")
        for n, c in coefs.items():
            out.uncertainty.append(UncertaintyEstimate(quantity=f"coef[{n}]", estimate=c["estimate"], lower=c["ci"][0],
                                                       upper=c["ci"][1], std=c["std_error"], level=p.confidence_level,
                                                       kind="confidence_interval", source="parameter", method=p.model,
                                                       interpretation="Frequentist CI; valid if model assumptions hold."))
        resid = np.asarray(fit.resid if p.model == "ols" else fit.resid_pearson if p.model == "glm" else fit.resid_pearson)
        fitted = np.asarray(fit.fittedvalues if p.model != "logistic" else fit.predict(X))
        diag: dict = {"durbin_watson": float(durbin_watson(resid))}
        if p.model == "ols":
            res.update(r_squared=float(fit.rsquared), adj_r_squared=float(fit.rsquared_adj),
                       f_statistic=float(fit.fvalue) if fit.fvalue is not None else None,
                       f_p_value=float(fit.f_pvalue) if fit.f_pvalue is not None else None,
                       residual_std=float(np.sqrt(fit.scale)), solver="Householder QR")
            if qr is not None:
                rss = float(qr["resid"] @ qr["resid"])
                tss = float(np.sum((y - y.mean()) ** 2)) if p.add_intercept else float(y @ y)
                res.update(residual_std=float(np.sqrt(rss / (y.size - X.shape[1]))),
                           r_squared=1 - rss / tss if tss > 0 else None)
            jb, jbp, skew, kurt = jarque_bera(resid)
            diag.update(jarque_bera={"statistic": float(jb), "p_value": float(jbp), "skew": float(skew), "kurtosis": float(kurt)})
            if p.add_intercept and X.shape[1] > 1:
                bp = het_breuschpagan(resid, X)
                diag["breusch_pagan"] = {"lm_statistic": float(bp[0]), "p_value": float(bp[1])}
                out.check("homoscedasticity_breusch_pagan", bp[1] > 0.05, bp[1], severity="warning")
            out.check("residual_normality_jarque_bera", jbp > 0.05, jbp, severity="warning")
        elif p.model == "logistic":
            res.update(pseudo_r_squared_mcfadden=float(fit.prsquared), converged=bool(fit.mle_retvals.get("converged", True)),
                       odds_ratios={n: float(np.exp(c["estimate"])) for n, c in coefs.items()},
                       accuracy=float(np.mean((fitted > 0.5) == (y == 1))))
            out.check("converged", res["converged"], None)
        else:
            res.update(deviance=float(fit.deviance), null_deviance=float(fit.null_deviance), family=p.family,
                       pseudo_r_squared_deviance=float(1 - fit.deviance / fit.null_deviance) if fit.null_deviance > 0 else None)
        res["condition_number"] = float(np.linalg.cond(X))
        if X.shape[1] - int(p.add_intercept) > 1:
            start = 1 if p.add_intercept else 0
            diag["vif"] = {names[i]: float(variance_inflation_factor(X, i)) for i in range(start, X.shape[1])}
            if any(v > 10 for v in diag["vif"].values()):
                out.warnings.append("VIF > 10 for some predictors: strong multicollinearity inflates coefficient uncertainty.")
        res["diagnostics"] = diag
        out.check("durbin_watson_near_2", 1.5 < diag["durbin_watson"] < 2.5, diag["durbin_watson"], severity="warning")
        out.visualizations.append(viz.scatter("Residuals vs fitted", fitted[:5000].tolist(), resid[:5000].tolist(),
                                              xlabel="fitted", ylabel="residual"))
        out.warnings.append("Regression coefficients quantify conditional association; causal interpretation requires a causal design.")
        return out

    # ---------------------------------------------------------------- nonlinear least squares
    @algorithm("nonlinear_regression", inputs=NonlinearRegressionInputs, capabilities=["nonlinear_regression",
               "nonlinear_least_squares", "curve_fitting", "parameter_estimation"],
               backend="scipy.optimize.least_squares with exact symbolic Jacobian (sympy)",
               complexity="O(iterations * n * p^2)",
               assumptions=["Additive, independent errors with constant variance",
                            "Standard errors use the linearisation at the optimum: s^2 (J^T J)^-1"],
               references=["NIST StRD nonlinear regression datasets (certified values) are used to validate this "
                           "algorithm; see docs/EXTERNAL_VALIDATION.md"])
    def nonlinear_regression(self, p: NonlinearRegressionInputs, ctx) -> Out:
        """Least-squares fit of a user model y = f(x; b) with estimates, standard errors, CIs and residual statistics."""
        import sympy as sp
        from scipy.optimize import least_squares

        from ucip.core.expressions import compile_numeric, parse_expression

        preds, params = list(p.X), list(p.start)
        clash = set(preds) & set(params)
        if clash:
            raise InputValidationError(f"names used both as predictor and parameter: {sorted(clash)}")
        expr = parse_expression(p.model, allowed_symbols=[*preds, *params])
        missing = [b for b in params if sp.Symbol(b, real=True) not in expr.free_symbols]
        if missing:
            raise InputValidationError(f"parameters not in the model: {missing}")
        y = as_array(p.y, "y", 1)
        cols = [as_array(p.X[k], f"X.{k}", 1) for k in preds]
        if any(c.size != y.size for c in cols):
            raise InputValidationError("X columns and y must have equal length")
        n, k = y.size, len(params)
        if n <= k:
            raise InputValidationError("need more observations than parameters")
        f = compile_numeric(expr, [*params, *preds])
        grads = [compile_numeric(sp.diff(expr, sp.Symbol(b, real=True)), [*params, *preds]) for b in params]

        def resid(b):
            return np.broadcast_to(f(*b, *cols), y.shape) - y

        def jac(b):
            return np.column_stack([np.broadcast_to(g(*b, *cols), y.shape) for g in grads])

        b0 = np.array([p.start[b] for b in params], float)
        with np.errstate(all="ignore"):
            sol = least_squares(resid, b0, jac=jac, method=p.method, x_scale="jac", xtol=p.tolerance,
                                ftol=p.tolerance, gtol=p.tolerance, max_nfev=p.max_evaluations)
        r = resid(sol.x)
        if not np.all(np.isfinite(r)):
            raise InputValidationError("the model is not finite at the solution; try other starting values")
        rss = float(r @ r)
        dof = n - k
        s2 = rss / dof
        J = jac(sol.x)
        U, sv, Vt = np.linalg.svd(J, full_matrices=False)
        rank = int(np.sum(sv > sv[0] * max(n, k) * np.finfo(float).eps)) if sv.size and sv[0] > 0 else 0
        cov = (Vt[:rank].T / sv[:rank] ** 2) @ Vt[:rank] * s2 if rank else np.full((k, k), np.nan)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        tq = float(stats.t.ppf(0.5 + p.confidence_level / 2, dof))
        coefs = {b: {"estimate": float(sol.x[i]), "std_error": float(se[i]),
                     "ci": [float(sol.x[i] - tq * se[i]), float(sol.x[i] + tq * se[i])]} for i, b in enumerate(params)}
        # correlation from the unscaled (J^T J)^-1: the residual variance s2 cancels, so an exact fit (s2 = 0,
        # all standard errors 0) still has a defined parameter correlation
        C0 = (Vt[:rank].T / sv[:rank] ** 2) @ Vt[:rank] if rank else np.full((k, k), np.nan)
        d0 = np.sqrt(np.clip(np.diag(C0), 0, None))
        with np.errstate(all="ignore"):
            corr = C0 / np.outer(d0, d0)
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        res = {"model": p.model, "n": n, "n_parameters": k, "degrees_of_freedom": dof, "coefficients": coefs,
               "residual_sum_of_squares": rss, "residual_std": float(np.sqrt(s2)),
               "r_squared": 1 - rss / ss_tot if ss_tot > 0 else None, "parameter_correlation": corr,
               "jacobian_rank": rank, "jacobian_condition_number": float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
               "converged": bool(sol.status > 0), "termination": sol.message, "evaluations": int(sol.nfev),
               "method": p.method}
        out = Out(res)
        out.check("converged", sol.status > 0, sol.message)
        out.check("full_rank_jacobian", rank == k, {"rank": rank, "parameters": k}, severity="warning")
        if sol.status <= 0:
            out.warnings.append("The optimiser stopped without meeting its convergence tolerance.")
        if rank < k:
            out.warnings.append("The Jacobian is rank deficient at the solution: some parameters are not identifiable "
                                "and their standard errors are not meaningful.")
        out.warnings.append("A local optimum: a different starting point can give a different (better or worse) fit.")
        for b, c in coefs.items():
            out.uncertainty.append(UncertaintyEstimate(quantity=f"param[{b}]", estimate=c["estimate"], lower=c["ci"][0],
                                                       upper=c["ci"][1], std=c["std_error"], level=p.confidence_level,
                                                       kind="confidence_interval", source="parameter",
                                                       method="linearised least squares",
                                                       interpretation="Wald interval from the Jacobian at the optimum; "
                                                                      "approximate for strongly nonlinear models."))
        if len(preds) == 1:
            order = np.argsort(cols[0])
            xs = cols[0][order][:5000]
            out.visualizations.append(viz.scatter("Data and fitted model", xs.tolist(), y[order][:5000].tolist(),
                                                  name="data", xlabel=preds[0], ylabel="y"))
        return out

    # ---------------------------------------------------------------- survival
    @algorithm("kaplan_meier", inputs=KMInputs, capabilities=["survival_analysis", "kaplan_meier", "log_rank_test"],
               backend="numpy (product-limit estimator, Greenwood variance)", complexity="O(n log n)",
               assumptions=["Non-informative right censoring", "Survival probabilities do not depend on entry time"])
    def kaplan_meier(self, p: KMInputs, ctx) -> Out:
        """Kaplan-Meier survival curves with Greenwood log(-log) CIs, median survival and a log-rank test."""
        t = as_array(p.times, "times", 1)
        e = np.asarray(p.events, dtype=int)
        if e.size != t.size or not np.all(np.isin(e, [0, 1])):
            raise InputValidationError("events must be 0/1 with the same length as times")
        if np.any(t < 0):
            raise InputValidationError("times must be non-negative")
        g = np.asarray(p.groups if p.groups is not None else ["all"] * t.size)
        if g.size != t.size:
            raise InputValidationError("groups must match times in length")
        z = stats.norm.ppf(0.5 + p.confidence_level / 2)
        curves = {}
        series_viz = {}
        for lab in np.unique(g):
            m = g == lab
            tt, ee = t[m], e[m]
            ut = np.unique(tt[ee == 1])
            S, var_sum, surv, lo, hi, at_risk, d_list = 1.0, 0.0, [], [], [], [], []
            for u in ut:
                n_r = int(np.sum(tt >= u))
                d = int(np.sum((tt == u) & (ee == 1)))
                S *= 1 - d / n_r
                if n_r > d:
                    var_sum += d / (n_r * (n_r - d))
                surv.append(S)
                at_risk.append(n_r)
                d_list.append(d)
                if 0 < S < 1 and var_sum > 0:
                    se_ll = np.sqrt(var_sum) / abs(np.log(S))
                    ll = np.log(-np.log(S))
                    lo.append(float(np.exp(-np.exp(ll + z * se_ll))))
                    hi.append(float(np.exp(-np.exp(ll - z * se_ll))))
                else:  # S in {0, 1} or no variance: interval degenerates to the point estimate
                    lo.append(float(S))
                    hi.append(float(S))
            surv_a = np.array(surv)
            med = float(ut[np.argmax(surv_a <= 0.5)]) if surv_a.size and np.any(surv_a <= 0.5) else None
            curves[str(lab)] = {"time": ut, "survival": surv_a, "ci_lower": lo, "ci_upper": hi, "n_at_risk": at_risk,
                                "n_events": d_list, "n": int(m.sum()), "n_events_total": int(ee.sum()),
                                "n_censored": int((ee == 0).sum()), "median_survival": med}
            series_viz[str(lab)] = (np.concatenate([[0.0], ut]), np.concatenate([[1.0], surv_a]))
        out = Out({"curves": curves, "confidence_level": p.confidence_level,
                   "ci_method": "Greenwood variance on the log(-log S) scale"})
        labels = list(np.unique(g))
        if len(labels) >= 2:
            ut = np.unique(t[e == 1])
            k = len(labels)
            obs, E = np.zeros(k), np.zeros(k)
            V = np.zeros((k, k))
            for u in ut:
                n_j = np.array([np.sum((t >= u) & (g == lab)) for lab in labels], dtype=float)
                d_j = np.array([np.sum((t == u) & (e == 1) & (g == lab)) for lab in labels], dtype=float)
                N, D = n_j.sum(), d_j.sum()
                obs += d_j
                E += D * n_j / N
                if N > 1:
                    f = D * (N - D) / (N - 1) / N
                    V += f * (np.diag(n_j) - np.outer(n_j, n_j) / N)
            dv = (obs - E)[:-1]
            chi = float(dv @ np.linalg.pinv(V[:-1, :-1]) @ dv)
            out.outputs["log_rank_test"] = {"statistic": chi, "df": k - 1, "p_value": float(stats.chi2.sf(chi, k - 1)),
                                            "observed": dict(zip(map(str, labels), obs.tolist(), strict=True)),
                                            "expected": dict(zip(map(str, labels), E.tolist(), strict=True))}
        fig = viz.line("Kaplan-Meier survival", [], {}, "time", "S(t)")
        fig["figure"]["data"] = [{"type": "scatter", "mode": "lines", "line": {"shape": "hv"}, "name": k,
                                  "x": v[0].tolist(), "y": v[1].tolist()} for k, v in series_viz.items()]
        out.visualizations.append(fig)
        out.check("monotone_survival", all(np.all(np.diff(c["survival"]) <= 1e-12) for c in curves.values()), None)
        return out

    # ------------------------------------------------------------------- power
    @algorithm("power_analysis", inputs=PowerInputs, capabilities=["power_analysis", "sample_size_calculation"],
               backend="statsmodels.stats.power", requires=["statsmodels"])
    def power_analysis(self, p: PowerInputs, ctx) -> Out:
        """Solve for the one missing quantity among effect size, sample size, alpha and power."""
        from statsmodels.stats import power as smp

        given = {"effect_size": p.effect_size, "nobs": p.nobs, "alpha": p.alpha, "power": p.power}
        missing = [k for k, v in given.items() if v is None]
        if len(missing) != 1:
            raise InputValidationError(f"exactly one of effect_size, nobs, alpha, power must be null (missing: {missing})")
        target = missing[0]
        if p.test == "t_two_sample":
            val = smp.TTestIndPower().solve_power(effect_size=p.effect_size, nobs1=p.nobs, alpha=p.alpha, power=p.power,
                                                  ratio=p.ratio, alternative=p.alternative)
        elif p.test == "t_one_sample":
            val = smp.TTestPower().solve_power(effect_size=p.effect_size, nobs=p.nobs, alpha=p.alpha, power=p.power,
                                               alternative=p.alternative)
        elif p.test == "anova":
            val = smp.FTestAnovaPower().solve_power(effect_size=p.effect_size, nobs=p.nobs, alpha=p.alpha, power=p.power,
                                                    k_groups=p.k_groups)
        else:
            val = smp.NormalIndPower().solve_power(effect_size=p.effect_size, nobs1=p.nobs, alpha=p.alpha, power=p.power,
                                                   ratio=p.ratio, alternative=p.alternative)
        val = float(np.asarray(val).ravel()[0])
        res = {**given, target: val, "solved_for": target, "test": p.test}
        if target == "nobs":
            res["nobs_ceil"] = int(np.ceil(val))
        out = Out(res)
        out.check("solution_finite", np.isfinite(val), val)
        out.assumptions.append("Effect sizes are standardized (Cohen d / f / h); power assumes the test's distributional assumptions.")
        return out

    # --------------------------------------------------------------- bootstrap
    @algorithm("bootstrap_ci", inputs=BootstrapInputs, capabilities=["bootstrap", "confidence_intervals"],
               backend="scipy.stats.bootstrap", deterministic=False, complexity="O(B n)",
               assumptions=["Observations are i.i.d. (pairs for two-sample statistics)",
                            "The statistic is smooth enough for bootstrap consistency"])
    def bootstrap_ci(self, p: BootstrapInputs, ctx) -> Out:
        """Nonparametric bootstrap confidence interval (percentile, basic or BCa)."""
        x = as_array(p.x, "x", 1)
        fns = {"mean": np.mean, "median": np.median, "std": lambda a, axis=-1: np.std(a, ddof=1, axis=axis),
               "var": lambda a, axis=-1: np.var(a, ddof=1, axis=axis),
               "trimmed_mean": lambda a, axis=-1: stats.trim_mean(a, 0.1, axis=axis)}
        if p.statistic in ("pearson_r", "mean_difference"):
            if p.y is None or len(p.y) != x.size:
                raise InputValidationError(f"{p.statistic} needs y of the same length as x (paired)")
            y = as_array(p.y, "y", 1)
            if p.statistic == "pearson_r":
                def fn(a, b, axis=-1):
                    am, bm = a - a.mean(axis=axis, keepdims=True), b - b.mean(axis=axis, keepdims=True)
                    return (am * bm).sum(axis) / np.sqrt((am**2).sum(axis) * (bm**2).sum(axis))
            else:
                def fn(a, b, axis=-1):
                    return np.mean(a - b, axis=axis)
            data, paired = (x, y), True
            est = float(fn(x, y))
        else:
            fn0 = fns[p.statistic]

            def fn(a, axis=-1):
                return fn0(a, axis=axis)
            data, paired = (x,), False
            est = float(fn(x))
        r = stats.bootstrap(data, fn, n_resamples=p.n_resamples, confidence_level=p.confidence_level, method=p.method,
                            paired=paired, vectorized=True, rng=ctx.rng())
        lo, hi = float(r.confidence_interval.low), float(r.confidence_interval.high)
        dist = np.asarray(r.bootstrap_distribution)
        out = Out({"statistic": p.statistic, "estimate": est, "ci": [lo, hi], "standard_error": float(r.standard_error),
                   "bias": float(dist.mean() - est), "method": p.method, "n": x.size, "n_resamples": p.n_resamples})
        out.uncertainty.append(UncertaintyEstimate(quantity=p.statistic, estimate=est, lower=lo, upper=hi,
                                                   std=float(r.standard_error), level=p.confidence_level,
                                                   kind="bootstrap_interval", source="parameter", method=f"bootstrap {p.method}",
                                                   interpretation="Approximate sampling-distribution interval from resampling the observed data."))
        out.check("finite_interval", np.isfinite(lo) and np.isfinite(hi), [lo, hi])
        if x.size < 20:
            out.warnings.append("Bootstrap intervals are unreliable for very small samples (n < 20).")
        out.visualizations.append(viz.histogram("Bootstrap distribution", dist[:20000].tolist()))
        return out

    @algorithm("multiple_testing", inputs=MultipleTestingInputs, capabilities=["multiple_testing_correction", "false_discovery_rate"],
               backend="numpy (Bonferroni, Holm, Benjamini-Hochberg, Benjamini-Yekutieli)", complexity="O(m log m)")
    def multiple_testing(self, p: MultipleTestingInputs, ctx) -> Out:
        """Adjust p-values for multiple comparisons (FWER or FDR control)."""
        pv = as_array(p.p_values, "p_values", 1)
        if pv.min() < 0 or pv.max() > 1:
            raise InputValidationError("p-values must lie in [0, 1]")
        adj = _adjust(pv, p.method)
        out = Out({"method": p.method, "adjusted_p_values": adj, "reject": adj <= p.alpha, "n_rejected": int(np.sum(adj <= p.alpha)),
                   "n_tests": pv.size, "controls": "FWER" if p.method in ("bonferroni", "holm") else "FDR"})
        if p.method == "bh":
            out.assumptions.append("Benjamini-Hochberg controls FDR under independence or positive regression dependence.")
        out.check("adjusted_ge_raw", bool(np.all(adj >= pv - 1e-15)), None)
        return out

    @algorithm("distribution_fit", inputs=FitInputs, capabilities=["distribution_fitting", "goodness_of_fit", "model_selection"],
               backend="scipy.stats (MLE) + KS test + AIC/BIC", complexity="O(k n) per candidate")
    def distribution_fit(self, p: FitInputs, ctx) -> Out:
        """Fit candidate distributions by maximum likelihood; rank by AIC with KS goodness of fit."""
        x = as_array(p.x, "x", 1)
        bad = [c for c in p.candidates if c not in FIT_DISTRIBUTIONS]
        if bad:
            raise InputValidationError(f"unsupported distributions {bad}; allowed: {sorted(FIT_DISTRIBUTIONS)}")
        fits = []
        out = Out({})
        for c in p.candidates:
            dist = FIT_DISTRIBUTIONS[c]
            if c in ("lognorm", "gamma", "weibull_min", "expon", "pareto", "chi2") and x.min() <= 0:
                out.warnings.append(f"{c} skipped: requires positive data")
                continue
            if c == "beta" and (x.min() <= 0 or x.max() >= 1):
                out.warnings.append("beta skipped: requires data in (0, 1)")
                continue
            try:
                kw = {"floc": 0} if c in ("lognorm", "gamma", "weibull_min", "expon", "chi2") else {}
                if c == "beta":
                    kw = {"floc": 0, "fscale": 1}
                params = dist.fit(x, **kw)
            except Exception as exc:  # scipy optimizers raise various errors
                out.warnings.append(f"{c} fit failed: {exc}")
                continue
            ll = float(np.sum(dist.logpdf(x, *params)))
            k = len(params) - len(kw)
            ks = stats.kstest(x, dist.cdf, args=params)
            fits.append({"distribution": c, "params": list(map(float, params)), "param_names":
                         ([s.strip() for s in dist.shapes.split(",")] if dist.shapes else []) + ["loc", "scale"],
                         "fixed": list(kw), "log_likelihood": ll, "aic": 2 * k - 2 * ll, "bic": k * np.log(x.size) - 2 * ll,
                         "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue)})
        if not fits:
            raise InputValidationError("no candidate distribution could be fitted")
        fits.sort(key=lambda f: f["aic"] if np.isfinite(f["aic"]) else np.inf)
        best = fits[0]
        aics = np.array([f["aic"] for f in fits])
        w = np.exp(-(aics - aics.min()) / 2)
        for f, wi in zip(fits, w / w.sum(), strict=True):
            f["akaike_weight"] = float(wi)
        out.outputs.update({"n": x.size, "fits": fits, "best": best["distribution"]})
        out.check("best_fit_not_rejected_by_ks", best["ks_p_value"] > 0.05, best["ks_p_value"], severity="warning")
        out.warnings.append("KS p-values use parameters estimated from the same data and are therefore optimistic.")
        out.visualizations.append(viz.bar("AIC by distribution", [f["distribution"] for f in fits], [f["aic"] for f in fits], "AIC"))
        return out

    @algorithm("effect_size", inputs=EffectInputs, capabilities=["effect_size"], backend="numpy/scipy")
    def effect_size(self, p: EffectInputs, ctx) -> Out:
        """Standardized effect sizes: Cohen's d / Hedges' g (two groups) or eta^2 / omega^2 (k groups)."""
        if p.groups is not None:
            gs = [as_array(g, f"groups[{i}]", 1) for i, g in enumerate(p.groups)]
            if len(gs) < 2 or any(g.size < 2 for g in gs):
                raise InputValidationError("need >= 2 groups with >= 2 values")
            ds = [g - float(gs[0][0]) for g in gs]  # shifted, as in hypothesis_test's anova_oneway
            alld = np.concatenate(ds)
            gm = alld.mean()
            ss_b = float(sum(d.size * (d.mean() - gm) ** 2 for d in ds))
            ss_t = float(np.sum((alld - gm) ** 2))
            k, N = len(gs), alld.size
            ms_w = float(sum(np.sum((d - d.mean()) ** 2) for d in ds)) / (N - k)
            eta = ss_b / ss_t
            return Out({"eta_squared": eta, "omega_squared": (ss_b - (k - 1) * ms_w) / (ss_t + ms_w),
                        "cohen_f": float(np.sqrt(eta / (1 - eta))) if eta < 1 else float("inf"), "k": k, "N": N})
        if p.x is None or p.y is None:
            raise InputValidationError("give x and y (two groups) or groups")
        x, y = as_array(p.x, "x", 1), as_array(p.y, "y", 1)
        if x.size < 2 or y.size < 2:
            raise InputValidationError("each group needs >= 2 values")
        d = _cohen_d(x, y)
        u = stats.mannwhitneyu(x, y).statistic
        res = {**d, "glass_delta": float((x.mean() - y.mean()) / y.std(ddof=1)),
               "common_language_effect_size": float(u / (x.size * y.size)), "n": [x.size, y.size],
               "magnitude": ("negligible" if abs(d["cohen_d"]) < 0.2 else "small" if abs(d["cohen_d"]) < 0.5
                             else "medium" if abs(d["cohen_d"]) < 0.8 else "large")}
        out = Out(res)
        out.uncertainty.append(UncertaintyEstimate(quantity="cohen_d", estimate=d["cohen_d"], lower=d["d_ci95"][0],
                                                   upper=d["d_ci95"][1], std=d["se_d"], level=0.95, kind="confidence_interval",
                                                   source="parameter", method="large-sample normal approximation (Hedges & Olkin)",
                                                   interpretation="Approximate CI for the standardized mean difference."))
        return out
