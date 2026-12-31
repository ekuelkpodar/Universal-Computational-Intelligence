"""Engine 27 — Information Theory Engine: entropies, mutual information (plug-in, Miller-Madow, KSG),
divergences, information gain, transfer entropy with permutation tests, information-transfer
networks and Williams-Beer partial information decomposition."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field
from scipy.spatial import cKDTree
from scipy.special import digamma

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array

MAX_N = 1_000_000
Series = list[float | int | str]
Disc = Literal["none", "uniform", "quantile"]
Estimator = Literal["plugin", "miller_madow"]


def _encode(values, name: str, discretize: str, bins: int) -> np.ndarray:
    """Map a sequence to integer state codes 0..K-1 (optionally binning numeric data first)."""
    if len(values) > MAX_N:
        raise InputValidationError(f"{name}: more than {MAX_N} values")
    if len(values) == 0:
        raise InputValidationError(f"{name}: empty")
    if discretize == "none":
        if any(isinstance(v, float) and not float(v).is_integer() for v in values):
            raise InputValidationError(f"{name}: non-integer numeric values need discretize='uniform' or 'quantile'")
        _, codes = np.unique(np.asarray([str(v) if isinstance(v, str) else int(v) for v in values], dtype=object).astype(str),
                             return_inverse=True)
        return codes.astype(np.int64)
    a = as_array(values, name, 1)
    if discretize == "uniform":
        edges = np.linspace(a.min(), a.max(), bins + 1)
    else:
        edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    return np.clip(np.searchsorted(edges, a, side="right") - 1, 0, max(len(edges) - 2, 0)).astype(np.int64)


def _joint(*codes: np.ndarray) -> np.ndarray:
    """Combine several code arrays into a single code array (unique joint states)."""
    if len(codes) == 1:
        return codes[0]
    _, j = np.unique(np.column_stack(codes), axis=0, return_inverse=True)
    return j.ravel()


def _H(codes: np.ndarray, estimator: str = "plugin") -> float:
    """Entropy in nats of a code array with the chosen estimator."""
    counts = np.bincount(codes)
    counts = counts[counts > 0]
    n = counts.sum()
    p = counts / n
    h = float(-np.sum(p * np.log(p)))
    if estimator == "miller_madow":
        h += (counts.size - 1) / (2 * n)
    return h


def _mi(x, y, est="plugin") -> float:
    return _H(x, est) + _H(y, est) - _H(_joint(x, y), est)


def _cmi(x, y, z, est="plugin") -> float:
    return _H(_joint(x, z), est) + _H(_joint(y, z), est) - _H(_joint(x, y, z), est) - _H(z, est)


def _states_warning(out: Out, n: int, n_states: int, what: str) -> None:
    if n < 10 * n_states:
        out.warnings.append(f"{what}: n = {n} < 10 x {n_states} joint states; plug-in estimates are biased "
                            "(entropy down, MI up). Consider fewer bins or the Miller-Madow / KSG estimators.")
        out.check(f"sample_size_adequate:{what}", False, {"n": n, "states": n_states}, severity="warning")


def _embed(codes: np.ndarray, k: int, start: int, end: int) -> np.ndarray:
    """History vectors (codes[t-k+1..t]) for t in [start, end) combined into joint codes."""
    cols = [codes[start - j:end - j] for j in range(k)]
    return _joint(*cols)


def _te(src: np.ndarray, tgt: np.ndarray, k: int, lh: int, delay: int, est: str = "plugin") -> tuple[float, int]:
    """TE_{src->tgt} in nats: I(Y_{t+1}; X^{(l)}_{t+1-delay} | Y^{(k)}_t)."""
    start = max(k - 1, lh - 1 + delay - 1)
    n = tgt.size
    t_end = n - 1
    if t_end - start < 10:
        raise InputValidationError("series too short for the requested history lengths")
    y_next = tgt[start + 1:t_end + 1]
    y_hist = _embed(tgt, k, start, t_end)
    x_hist = _embed(src, lh, start - (delay - 1), t_end - (delay - 1))
    return _cmi(y_next, x_hist, y_hist, est), int(y_next.size)


def _bh(p: np.ndarray) -> np.ndarray:
    m = p.size
    o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(adj, 1)
    return out


class _Base(Inputs):
    base: Literal[2, "e", 10] = Field(2, description="logarithm base: 2 (bits), 'e' (nats), 10 (hartleys)")
    discretize: Disc = "none"
    bins: int = Field(8, ge=2, le=256)


def _conv(base) -> float:
    return {2: np.log(2), "e": 1.0, 10: np.log(10)}[base]


def _unit(base) -> str:
    return {2: "bits", "e": "nats", 10: "hartleys"}[base]


class EntropyInputs(_Base):
    data: Series | None = Field(None, description="samples (labels or numbers)")
    probabilities: list[float] | None = Field(None, description="alternatively, a probability vector")
    estimator: Estimator = "plugin"


class MeasuresInputs(_Base):
    x: Series
    y: Series
    z: Series | None = Field(None, description="conditioning variable for conditional MI")
    estimator: Estimator = "plugin"


class DivergenceInputs(_Base):
    p: list[float] = Field(..., min_length=1, max_length=1_000_000)
    q: list[float] = Field(..., min_length=1, max_length=1_000_000)


class GainInputs(_Base):
    features: dict[str, Series] = Field(..., description="feature name -> values")
    target: Series


class KSGInputs(Inputs):
    x: list[list[float]] | list[float]
    y: list[list[float]] | list[float]
    k: int = Field(4, ge=1, le=50)
    base: Literal[2, "e", 10] = 2
    jitter: float = Field(1e-10, ge=0, description="relative noise added to break ties (Kraskov et al.)")


class TEInputs(_Base):
    source: Series
    target: Series
    k: int = Field(1, ge=1, le=10, description="target history length")
    source_history: int = Field(1, ge=1, le=10, description="source history length l")
    delay: int = Field(1, ge=1, le=100, description="source-target delay u: source ends at t+1-u")
    n_permutations: int = Field(200, ge=0, le=5000)
    surrogate: Literal["shuffle", "circular_shift"] = "shuffle"


class NetworkInputs(_Base):
    series: dict[str, Series] = Field(..., description="name -> time series (equal lengths)")
    k: int = Field(1, ge=1, le=5)
    source_history: int = Field(1, ge=1, le=5)
    delay: int = Field(1, ge=1, le=50)
    n_permutations: int = Field(100, ge=10, le=2000)
    alpha: float = Field(0.05, gt=0, lt=1)


class PIDInputs(_Base):
    source1: Series
    source2: Series
    target: Series


class InformationTheoryEngine(Engine):
    id = "information_theory"
    number = 27
    name = "Information Theory Engine"
    description = ("Shannon information measures on samples: entropies, (conditional) mutual information with plug-in, "
                   "Miller-Madow and Kraskov kNN estimators, KL/JS divergence, information gain, transfer entropy with "
                   "permutation significance, pairwise information-transfer networks with FDR control and Williams-Beer "
                   "partial information decomposition.")
    subsystem = "complexity-and-information"
    domains = ["neuroscience", "biology", "climate", "finance", "machine-learning", "complex-systems", "communications"]
    primary_packages = ["numpy", "scipy"]
    optional_packages = ["dit", "IDTxl", "pyinform", "JIDT"]
    data_modalities = ["discrete-samples", "time-series", "probability-vectors", "continuous-samples"]
    assumptions = ["Samples are i.i.d. (entropy/MI) or stationary (transfer entropy).",
                   "Discretization choices change estimates; report them alongside results."]
    limitations = ["Plug-in estimators are biased for small samples relative to the number of states.",
                   "Transfer entropy uses discrete plug-in estimation only (no KSG-based TE).",
                   "PID uses the Williams-Beer I_min redundancy, which is known to overestimate redundancy in some cases.",
                   "Transfer entropy measures predictive information flow, not causal influence."]
    planned = ["KSG (kNN) transfer entropy for continuous data", "multivariate / conditional TE network inference (IDTxl)",
               "alternative PID measures (BROJA, I_ccs)", "NSB / Chao-Shen entropy estimators", "dit adapter"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Fair coin entropy = 1 bit; MI of independent uniform variables ~ 0 (plug-in < 0.01 bits at n=20000); KSG MI of a "
                 "bivariate Gaussian (rho=0.8) within 0.05 nats of -0.5 ln(1-rho^2); TE detects y_t = x_{t-1} coupling (p < 0.01) "
                 "and not the reverse; PID of XOR is 1 bit synergy.")

    @algorithm("entropy", inputs=EntropyInputs, capabilities=["shannon_entropy"], backend="numpy (plug-in / Miller-Madow)",
               complexity="O(n log n)")
    def entropy(self, p: EntropyInputs, ctx) -> Out:
        """Shannon entropy of samples or a probability vector, with normalized entropy."""
        c = _conv(p.base)
        if p.probabilities is not None:
            pr = as_array(p.probabilities, "probabilities", 1)
            if pr.size == 0:
                raise InputValidationError("probabilities must not be empty")
            if pr.min() < 0 or abs(pr.sum() - 1) > 1e-6:
                raise InputValidationError("probabilities must be non-negative and sum to 1")
            nz = pr[pr > 0]
            h = float(-np.sum(nz * np.log(nz)))
            k = pr.size
            out = Out({"entropy": h / c, "unit": _unit(p.base), "n_states": k, "max_entropy": np.log(k) / c,
                       "normalized_entropy": h / np.log(k) if k > 1 else 0.0, "source": "probabilities"})
            return out
        if p.data is None:
            raise InputValidationError("give data or probabilities")
        codes = _encode(p.data, "data", p.discretize, p.bins)
        h = _H(codes, p.estimator)
        k = int(codes.max()) + 1
        counts = np.bincount(codes)
        out = Out({"entropy": h / c, "unit": _unit(p.base), "estimator": p.estimator, "n": codes.size, "n_states_observed": k,
                   "max_entropy": np.log(k) / c, "normalized_entropy": h / np.log(k) if k > 1 else 0.0,
                   "state_frequencies": counts / counts.sum(), "discretize": p.discretize})
        _states_warning(out, codes.size, k, "entropy")
        out.visualizations.append(viz.bar("State frequencies", list(range(k)), (counts / counts.sum()).tolist(), "p"))
        return out

    @algorithm("information_measures", inputs=MeasuresInputs,
               capabilities=["joint_entropy", "conditional_entropy", "mutual_information", "conditional_mutual_information"],
               backend="numpy (plug-in / Miller-Madow)", complexity="O(n log n)")
    def information_measures(self, p: MeasuresInputs, ctx) -> Out:
        """H(X), H(Y), H(X,Y), H(X|Y), H(Y|X), I(X;Y), normalized MI and optional I(X;Y|Z)."""
        if len(p.x) != len(p.y) or (p.z is not None and len(p.z) != len(p.x)):
            raise InputValidationError("x, y (and z) must have equal length")
        c = _conv(p.base)
        x = _encode(p.x, "x", p.discretize, p.bins)
        y = _encode(p.y, "y", p.discretize, p.bins)
        e = p.estimator
        hx, hy, hxy = _H(x, e), _H(y, e), _H(_joint(x, y), e)
        mi = hx + hy - hxy
        res = {"unit": _unit(p.base), "estimator": e, "n": x.size, "H_X": hx / c, "H_Y": hy / c, "H_XY": hxy / c,
               "H_X_given_Y": (hxy - hy) / c, "H_Y_given_X": (hxy - hx) / c, "mutual_information": mi / c,
               "normalized_mi": mi / np.sqrt(hx * hy) if hx > 0 and hy > 0 else 0.0,
               "variation_of_information": (2 * hxy - hx - hy) / c}
        out = Out(res)
        nstates = (int(x.max()) + 1) * (int(y.max()) + 1)
        if p.z is not None:
            z = _encode(p.z, "z", p.discretize, p.bins)
            res["conditional_mutual_information"] = _cmi(x, y, z, e) / c
            nstates *= int(z.max()) + 1
        _states_warning(out, x.size, nstates, "joint distribution")
        if mi < 0:
            out.warnings.append("Negative MI estimate (bias-corrected estimators can go below zero): treat as ~0.")
        out.warnings.append("Mutual information quantifies statistical dependence, not causation.")
        return out

    @algorithm("divergence", inputs=DivergenceInputs, capabilities=["kl_divergence", "js_divergence"], backend="numpy")
    def divergence(self, p: DivergenceInputs, ctx) -> Out:
        """Kullback-Leibler (both directions) and Jensen-Shannon divergence/distance between distributions."""
        P, Q = as_array(p.p, "p", 1), as_array(p.q, "q", 1)
        if P.size != Q.size or P.min() < 0 or Q.min() < 0 or P.sum() <= 0 or Q.sum() <= 0:
            raise InputValidationError("p and q must be non-negative vectors of equal length with positive mass")
        P, Q = P / P.sum(), Q / Q.sum()
        c = _conv(p.base)

        def kl(a, b):
            m = a > 0
            if np.any(b[m] == 0):
                return float("inf")
            return float(np.sum(a[m] * np.log(a[m] / b[m])))

        M = (P + Q) / 2
        js = 0.5 * kl(P, M) + 0.5 * kl(Q, M)
        out = Out({"unit": _unit(p.base), "kl_p_q": kl(P, Q) / c, "kl_q_p": kl(Q, P) / c, "js_divergence": js / c,
                   "js_distance": float(np.sqrt(js / c)), "total_variation": float(0.5 * np.abs(P - Q).sum()),
                   "hellinger": float(np.sqrt(0.5 * np.sum((np.sqrt(P) - np.sqrt(Q)) ** 2)))})
        if not np.isfinite(out.outputs["kl_p_q"]):
            out.warnings.append("KL(p||q) is infinite: q assigns zero probability where p is positive.")
        ignored = sorted({"discretize", "bins"} & p.model_fields_set)
        if ignored:
            out.warnings.append(f"{' and '.join(ignored)} do not apply here: p and q are already probability vectors, "
                                "so they were ignored.")
        return out

    @algorithm("information_gain", inputs=GainInputs, capabilities=["information_gain", "feature_ranking"], backend="numpy")
    def information_gain(self, p: GainInputs, ctx) -> Out:
        """Information gain I(feature; target) and gain ratio per feature, ranked."""
        c = _conv(p.base)
        t = _encode(p.target, "target", "none", p.bins)  # target is categorical
        ht = _H(t)
        rows = []
        out = Out({})
        for name, v in p.features.items():
            if len(v) != t.size:
                raise InputValidationError(f"feature '{name}' length differs from target")
            f = _encode(v, name, p.discretize, p.bins)
            ig = _mi(f, t)
            hf = _H(f)
            rows.append({"feature": name, "information_gain": ig / c, "gain_ratio": ig / hf if hf > 0 else 0.0,
                         "n_states": int(f.max()) + 1})
            _states_warning(out, t.size, (int(f.max()) + 1) * (int(t.max()) + 1), name)
        rows.sort(key=lambda r: -r["information_gain"])
        out.outputs.update({"unit": _unit(p.base), "target_entropy": ht / c, "ranking": rows})
        out.visualizations.append(viz.bar("Information gain", [r["feature"] for r in rows], [r["information_gain"] for r in rows], _unit(p.base)))
        return out

    @algorithm("mutual_information_ksg", deterministic=False, inputs=KSGInputs, capabilities=["mutual_information", "continuous_estimators"],
               backend="scipy.spatial.cKDTree (Kraskov-Stoegbauer-Grassberger estimator 1)", complexity="O(n log n)",
               assumptions=["Continuous variables with densities", "i.i.d. samples"],
               references=["Kraskov, Stoegbauer & Grassberger (2004) Phys. Rev. E 69, 066138"])
    def mutual_information_ksg(self, p: KSGInputs, ctx) -> Out:
        """Kraskov kNN mutual-information estimator for continuous (multivariate) data."""
        X = as_array(p.x, "x")
        Y = as_array(p.y, "y")
        X = X[:, None] if X.ndim == 1 else X
        Y = Y[:, None] if Y.ndim == 1 else Y
        if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
            raise InputValidationError("x and y must have the same number of samples")
        n = X.shape[0]
        if n <= p.k + 1 or n > 200_000:
            raise InputValidationError("need k+1 < n <= 200000 samples")
        rng = ctx.rng()
        if p.jitter > 0:
            X = X + p.jitter * X.std(0, keepdims=True).clip(1e-300) * rng.standard_normal(X.shape)
            Y = Y + p.jitter * Y.std(0, keepdims=True).clip(1e-300) * rng.standard_normal(Y.shape)
        J = np.hstack([X, Y])
        eps = cKDTree(J).query(J, k=p.k + 1, p=np.inf)[0][:, -1]
        r = np.nextafter(eps, 0)
        nx = cKDTree(X).query_ball_point(X, r, p=np.inf, return_length=True) - 1
        ny = cKDTree(Y).query_ball_point(Y, r, p=np.inf, return_length=True) - 1
        mi = digamma(p.k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1))
        c = _conv(p.base)
        local = digamma(p.k) + digamma(n) - digamma(nx + 1) - digamma(ny + 1)
        se = float(local.std(ddof=1) / np.sqrt(n))
        out = Out({"mutual_information": float(mi) / c, "unit": _unit(p.base), "k": p.k, "n": n,
                   "standard_error_approx": se / c})
        out.uncertainty.append(UncertaintyEstimate(quantity="mutual_information", estimate=float(mi) / c, std=se / c,
                                                   kind="standard_error", source="numerical", method="SE of local KSG terms",
                                                   interpretation="Rough sampling SE treating local estimates as independent; "
                                                   "does not include estimator bias."))
        if n < 100:
            out.warnings.append("KSG estimates are noisy for n < 100.")
        return out

    def _te_full(self, src, tgt, k, lh, delay, n_perm, surrogate, rng):
        te, n_eff = _te(src, tgt, k, lh, delay)
        null = []
        for _ in range(n_perm):
            if surrogate == "shuffle":
                s = rng.permutation(src)
            else:
                s = np.roll(src, int(rng.integers(max(1, src.size // 10), max(2, src.size - src.size // 10))))
            null.append(_te(s, tgt, k, lh, delay)[0])
        null = np.array(null)
        pval = float((1 + np.sum(null >= te)) / (1 + n_perm)) if n_perm else None
        return te, n_eff, null, pval

    @algorithm("transfer_entropy", deterministic=False, inputs=TEInputs, capabilities=["transfer_entropy", "information_flow", "permutation_test"],
               backend="numpy discrete plug-in estimator + surrogate test", complexity="O(n_perm * n log n)",
               assumptions=["Stationary series", "History lengths k, l capture the relevant memory"],
               references=["Schreiber (2000) Phys. Rev. Lett. 85, 461"])
    def transfer_entropy(self, p: TEInputs, ctx) -> Out:
        """Transfer entropy source -> target (and reverse) with a permutation significance test."""
        if len(p.source) != len(p.target):
            raise InputValidationError("source and target must have equal length")
        c = _conv(p.base)
        src = _encode(p.source, "source", p.discretize, p.bins)
        tgt = _encode(p.target, "target", p.discretize, p.bins)
        rng = ctx.rng()
        te, n_eff, null, pval = self._te_full(src, tgt, p.k, p.source_history, p.delay, p.n_permutations, p.surrogate, rng)
        te_r, _, null_r, pval_r = self._te_full(tgt, src, p.k, p.source_history, p.delay, p.n_permutations, p.surrogate, rng)
        res = {"unit": _unit(p.base), "te_source_to_target": te / c, "te_target_to_source": te_r / c,
               "p_value": pval, "p_value_reverse": pval_r, "n_effective": n_eff, "k": p.k, "source_history": p.source_history, "delay": p.delay,
               "surrogate": p.surrogate, "n_permutations": p.n_permutations,
               "effective_te": (te - null.mean()) / c if null.size else None,
               "null_mean": float(null.mean()) / c if null.size else None,
               "null_95th": float(np.quantile(null, 0.95)) / c if null.size else None, "net_flow": (te - te_r) / c}
        out = Out(res)
        ks = int(tgt.max()) + 1
        _states_warning(out, n_eff, ks ** (p.k + 1) * (int(src.max()) + 1) ** p.source_history, "transfer entropy")
        out.warnings.append("Transfer entropy measures directed predictive information, not causal influence; "
                            "common drivers and unobserved variables can produce non-zero TE.")
        if null.size:
            out.visualizations.append(viz.histogram(f"Surrogate TE (observed = {te / c:.4g} {_unit(p.base)})", (null / c).tolist()))
        return out

    @algorithm("transfer_entropy_network", deterministic=False, inputs=NetworkInputs, capabilities=["information_transfer_network", "transfer_entropy",
               "multiple_testing_correction"], backend="numpy pairwise TE + permutation tests + Benjamini-Hochberg",
               complexity="O(m^2 * n_perm * n log n)", long_running=True,
               assumptions=["Pairwise (bivariate) TE: indirect and common-driver links are not removed"])
    def transfer_entropy_network(self, p: NetworkInputs, ctx) -> Out:
        """Directed network of significant pairwise transfer entropies (BH-adjusted permutation p-values)."""
        names = list(p.series)
        if not 2 <= len(names) <= 20:
            raise InputValidationError("need between 2 and 20 series")
        if len({len(v) for v in p.series.values()}) != 1:
            raise InputValidationError("series must have equal length")
        codes = {k: _encode(v, k, p.discretize, p.bins) for k, v in p.series.items()}
        rng = ctx.rng()
        c = _conv(p.base)
        rows = []
        pairs = [(a, b) for a in names for b in names if a != b]
        for i, (a, b) in enumerate(pairs):
            ctx.check_cancelled()
            ctx.progress(i / len(pairs), f"TE {a}->{b}")
            te, n_eff, null, pv = self._te_full(codes[a], codes[b], p.k, p.source_history, p.delay, p.n_permutations, "shuffle", rng)
            rows.append({"source": a, "target": b, "te": te / c, "effective_te": (te - null.mean()) / c, "p_value": pv})
        adj = _bh(np.array([r["p_value"] for r in rows]))
        for r, q in zip(rows, adj, strict=True):
            r["q_value"] = float(q)
            r["significant"] = bool(q <= p.alpha)
        M = np.zeros((len(names), len(names)))
        for r in rows:
            M[names.index(r["source"]), names.index(r["target"])] = r["te"]
        sig = [r for r in rows if r["significant"]]
        out = Out({"unit": _unit(p.base), "edges": rows, "significant_edges": sig, "te_matrix": M, "nodes": names,
                   "alpha": p.alpha, "correction": "Benjamini-Hochberg", "min_p_value_attainable": 1 / (1 + p.n_permutations)})
        out.warnings.append("Bivariate TE networks contain spurious links from indirect paths and common drivers; edges denote "
                            "directed predictive information, not causation.")
        out.visualizations.append(viz.network("Information-transfer network", [{"id": n, "label": n} for n in names],
                                              [{"source": r["source"], "target": r["target"], "weight": r["te"]} for r in sig], directed=True))
        out.visualizations.append(viz.heatmap("TE matrix (row -> column)", M.tolist(), names, names, colorscale="Viridis"))
        return out

    @algorithm("partial_information_decomposition", inputs=PIDInputs, capabilities=["partial_information_decomposition"],
               backend="numpy (Williams-Beer I_min)", complexity="O(n log n)",
               references=["Williams & Beer (2010) arXiv:1004.2515"])
    def partial_information_decomposition(self, p: PIDInputs, ctx) -> Out:
        """Decompose I(T; S1, S2) into redundant, unique and synergistic parts (I_min)."""
        if not len(p.source1) == len(p.source2) == len(p.target):
            raise InputValidationError("source1, source2 and target must have equal length")
        s1 = _encode(p.source1, "source1", p.discretize, p.bins)
        s2 = _encode(p.source2, "source2", p.discretize, p.bins)
        t = _encode(p.target, "target", p.discretize, p.bins)
        n = t.size
        pt = np.bincount(t) / n

        def spec_info(s):
            joint = np.zeros((int(s.max()) + 1, pt.size))
            np.add.at(joint, (s, t), 1)
            joint /= n
            ps = joint.sum(1)
            out = np.zeros(pt.size)
            for tv in range(pt.size):
                if pt[tv] == 0:
                    continue
                for sv in range(ps.size):
                    if joint[sv, tv] > 0:
                        p_s_given_t = joint[sv, tv] / pt[tv]
                        p_t_given_s = joint[sv, tv] / ps[sv]
                        out[tv] += p_s_given_t * np.log(p_t_given_s / pt[tv])
            return out

        i1, i2 = spec_info(s1), spec_info(s2)
        red = float(np.sum(pt * np.minimum(i1, i2)))
        mi1, mi2 = _mi(s1, t), _mi(s2, t)
        mi12 = _mi(_joint(s1, s2), t)
        c = _conv(p.base)
        u1, u2 = mi1 - red, mi2 - red
        syn = mi12 - u1 - u2 - red
        out = Out({"unit": _unit(p.base), "redundancy": red / c, "unique_source1": u1 / c, "unique_source2": u2 / c,
                   "synergy": syn / c, "I_T_S1": mi1 / c, "I_T_S2": mi2 / c, "I_T_S1S2": mi12 / c, "measure": "Williams-Beer I_min", "n": n})
        out.check("atoms_non_negative", min(red, u1, u2, syn) > -1e-9, {"red": red, "u1": u1, "u2": u2, "syn": syn}, severity="warning")
        _states_warning(out, n, (int(s1.max()) + 1) * (int(s2.max()) + 1) * pt.size, "PID joint")
        out.visualizations.append(viz.bar("PID atoms", ["redundancy", "unique S1", "unique S2", "synergy"],
                                          [red / c, u1 / c, u2 / c, syn / c], _unit(p.base)))
        return out
