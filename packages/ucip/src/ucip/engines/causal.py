"""Engine 13 — Causal Inference Engine.

Three strictly separated algorithm families (the prefix of each algorithm id says which):

* ``discovery_*``  — DISCOVERY: propose *candidate* causal structures from data (PC, GES, LiNGAM, Granger).
  Outputs are hypotheses, never proof.
* ``identify_*``   — IDENTIFICATION: given a user-supplied DAG, decide whether an effect is identifiable
  (backdoor, frontdoor, instruments) using d-separation. No data involved.
* ``estimate_*`` / ``refute_*`` / ``sensitivity_*`` / ``counterfactual_*`` — ESTIMATION: quantify an effect
  whose identification assumptions the user accepts, then stress-test it.

Correlation is not causation: every output carries its identification assumptions and confounding risks.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any, Literal

import numpy as np
import sympy as sp
from pydantic import Field

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, UncertaintyEstimate
from ucip.engines._shared import as_array

CAUSATION_NOTE = ("Correlation is not causation: these numbers have a causal interpretation only if the stated "
                  "identification assumptions hold; they cannot be verified from the data alone.")


def _notes(out: Out, family: str, assumptions: list[str], risks: list[str]) -> Out:
    out.outputs["algorithm_family"] = family
    out.outputs["identification_assumptions"] = assumptions
    out.outputs["confounding_risks"] = risks
    out.outputs["causal_interpretation_note"] = CAUSATION_NOTE
    for a in assumptions:
        if a not in out.assumptions:
            out.assumptions.append(a)
    return out


def _columns(data: dict[str, list[float]], names: list[str]) -> np.ndarray:
    miss = [n for n in names if n not in data]
    if miss:
        raise InputValidationError(f"data is missing columns {miss}")
    cols = [as_array(data[n], n, 1) for n in names]
    if len({len(c) for c in cols}) != 1:
        raise InputValidationError("all data columns must have the same length")
    return np.column_stack(cols) if cols else np.zeros((0, 0))


def _ols(X: np.ndarray, y: np.ndarray, hc: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """OLS with intercept prepended; returns (beta, HC1 robust SE)."""
    Xd = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    res = y - Xd @ beta
    n, k = Xd.shape
    XtXi = np.linalg.pinv(Xd.T @ Xd)
    if hc:
        meat = (Xd * res[:, None] ** 2).T @ Xd
        cov = XtXi @ meat @ XtXi * n / max(n - k, 1)
    else:
        cov = XtXi * (res @ res) / max(n - k, 1)
    return beta, np.sqrt(np.maximum(np.diag(cov), 0))


def _graph(edges: list[tuple[str, str]], bidirected: list[tuple[str, str]], nodes: list[str] | None):
    import networkx as nx

    G = nx.DiGraph()
    if nodes:
        G.add_nodes_from(nodes)
    G.add_edges_from((str(u), str(v)) for u, v in edges)
    latents = []
    for i, (u, v) in enumerate(bidirected):
        lat = f"__U{i}_{u}_{v}"
        G.add_edge(lat, str(u))
        G.add_edge(lat, str(v))
        latents.append(lat)
    if not nx.is_directed_acyclic_graph(G):
        raise InputValidationError("the causal graph must be acyclic (a DAG)")
    return G, set(latents)


def _dsep(G, x: set, y: set, z: set) -> bool:
    import networkx as nx

    return bool(nx.is_d_separator(G, x, y, z))


def _backdoor_ok(G, X: set, Y: set, Z: set) -> bool:
    import networkx as nx

    desc = set().union(*[nx.descendants(G, x) for x in X])
    if Z & desc or Z & (X | Y):
        return False
    Gb = G.copy()
    Gb.remove_edges_from([(x, c) for x in X for c in list(G.successors(x))])
    return _dsep(Gb, X, Y, Z)


def _frontdoor_ok(G, X: set, Y: set, M: set) -> dict[str, bool]:
    import networkx as nx

    Gm = G.copy()
    Gm.remove_nodes_from(M)
    c1 = not any(nx.has_path(Gm, x, y) for x in X for y in Y)
    Gx = G.copy()
    Gx.remove_edges_from([(x, c) for x in X for c in list(G.successors(x))])
    c2 = _dsep(Gx, X, M, set())
    Gmo = G.copy()
    Gmo.remove_edges_from([(m, c) for m in M for c in list(G.successors(m))])
    c3 = _dsep(Gmo, M, Y, X)
    return {"intercepts_all_directed_paths": c1, "no_unblocked_backdoor_X_to_M": c2,
            "backdoor_M_to_Y_blocked_by_X": c3, "satisfied": c1 and c2 and c3}


# --------------------------------------------------------------------------- inputs


class DiscoveryInputs(Inputs):
    data: dict[str, list[float]] = Field(..., min_length=2, max_length=50, description="column name -> values")
    alpha: float = Field(0.05, gt=0, lt=1)
    indep_test: Literal["fisherz", "chisq", "gsq", "kci"] = "fisherz"
    max_conditioning_set: int | None = Field(None, ge=0, le=10)


class GESInputs(Inputs):
    data: dict[str, list[float]] = Field(..., min_length=2, max_length=30)
    score: Literal["local_score_BIC", "local_score_BDeu"] = "local_score_BIC"


class LiNGAMInputs(Inputs):
    data: dict[str, list[float]] = Field(..., min_length=2, max_length=30)
    threshold: float = Field(0.05, ge=0, description="report |B_ij| above this as edges")


class GrangerInputs(Inputs):
    data: dict[str, list[float]] = Field(..., min_length=2, max_length=20, description="time-ordered series")
    max_lag: int = Field(4, ge=1, le=50)
    alpha: float = Field(0.05, gt=0, lt=1)
    pairs: list[tuple[str, str]] | None = Field(None, description="[[cause, effect], ...]; default all ordered pairs")


class IdentifyInputs(Inputs):
    edges: list[tuple[str, str]] = Field(..., max_length=2000, description="directed edges [cause, effect]")
    bidirected: list[tuple[str, str]] = Field([], description="latent confounding between two nodes")
    nodes: list[str] | None = None
    treatment: list[str] = Field(..., min_length=1, max_length=5)
    outcome: list[str] = Field(..., min_length=1, max_length=5)
    adjustment_set: list[str] | None = Field(None, description="check this set against the backdoor criterion")
    mediators: list[str] | None = Field(None, description="check this set against the frontdoor criterion")
    instruments: list[str] | None = Field(None, description="check these candidate instruments")
    max_set_size: int = Field(4, ge=0, le=8, description="enumeration bound for minimal adjustment sets")
    unobserved: list[str] = Field([], description="nodes that cannot be adjusted for")


class ATEInputs(Inputs):
    data: dict[str, list[float]] = Field(..., min_length=2, max_length=200)
    treatment: str
    outcome: str
    covariates: list[str] = Field([], max_length=200)
    method: Literal["regression_adjustment", "ipw", "aipw", "all"] = "all"
    estimand: Literal["ate", "att"] = Field("ate", description="average treatment effect, or on the treated")
    n_bootstrap: int = Field(200, ge=0, le=5000)
    propensity_clip: float = Field(0.01, ge=0, lt=0.5, description="propensity clipped to [c, 1 - c] for the ATE; "
                                   "for the ATT only the upper end is clipped (a small propensity is harmless there)")
    level: float = Field(0.95, gt=0.5, lt=1)
    trim_propensity: float | None = Field(
        None, gt=0, lt=0.5, description="drop units with estimated propensity outside [a, 1 - a] (ATT: above 1 - a) "
                                        "before estimating (Crump et al. 2009); the estimand becomes the effect in the "
                                        "trimmed population, which is reported")


class CATEInputs(Inputs):
    data: dict[str, list[float]] = Field(..., min_length=2, max_length=200)
    treatment: str
    outcome: str
    covariates: list[str] = Field(..., min_length=1, max_length=200)
    learner: Literal["t_learner", "s_learner"] = "t_learner"
    model: Literal["linear", "gradient_boosting", "random_forest"] = "linear"
    query: dict[str, list[float]] | None = Field(None, description="covariate values where CATE is reported")


class IVInputs(Inputs):
    data: dict[str, list[float]] = Field(..., min_length=2, max_length=200)
    treatment: str
    outcome: str
    instruments: list[str] = Field(..., min_length=1, max_length=20)
    covariates: list[str] = Field([], max_length=100)


class DiDInputs(Inputs):
    data: dict[str, list[float]] = Field(..., description="long panel: columns unit, time, outcome, group")
    unit: str = "unit"
    time: str = "time"
    outcome: str = "y"
    group: str = Field("treated", description="1 for units in the treated group, 0 otherwise")
    treatment_start: float = Field(..., description="first post-treatment time")
    two_way_fixed_effects: bool = False


class SCInputs(Inputs):
    outcomes: dict[str, list[float]] = Field(..., min_length=3, max_length=500, description="unit -> outcome series")
    treated_unit: str
    treatment_index: int = Field(..., ge=2, description="index of first post-treatment period")
    times: list[float] | None = None
    placebo_tests: bool = True


class MediationInputs(Inputs):
    data: dict[str, list[float]] = Field(..., min_length=3, max_length=100)
    treatment: str
    mediator: str
    outcome: str
    covariates: list[str] = []
    n_bootstrap: int = Field(1000, ge=0, le=10_000)
    level: float = Field(0.95, gt=0.5, lt=1)


class SCMInputs(Inputs):
    equations: dict[str, str] = Field(..., min_length=1, max_length=100,
                                      description="V -> f(parents); additive noise U_V is implicit: V = f(pa) + U_V")
    noise_std: dict[str, float] = Field({}, description="std of U_V (default 1) for Gaussian noise")
    evidence: dict[str, float] = Field({}, description="observed (factual) values")
    interventions: dict[str, float] = Field(..., min_length=1, description="do(V = value)")
    n_samples: int = Field(20000, ge=100, le=1_000_000, description="Monte Carlo samples for interventional distribution")


class RefuteInputs(Inputs):
    data: dict[str, list[float]] = Field(..., min_length=2, max_length=200)
    treatment: str
    outcome: str
    covariates: list[str] = []
    estimator: Literal["regression", "aipw"] = "regression"
    n_simulations: int = Field(30, ge=5, le=500)
    subset_fraction: float = Field(0.8, gt=0.1, lt=1)


class SensitivityInputs(Inputs):
    estimate: float | None = Field(None, description="point estimate on the chosen scale")
    ci_lower: float | None = None
    ci_upper: float | None = None
    scale: Literal["risk_ratio", "odds_ratio", "hazard_ratio", "smd"] = "risk_ratio"
    rare_outcome: bool = True
    t_statistic: float | None = Field(None, description="treatment t-statistic from the outcome regression")
    dof: int | None = Field(None, ge=1, description="residual degrees of freedom of that regression")
    q: float = Field(1.0, gt=0, le=1, description="fraction of the estimate to be explained away (robustness value)")


# --------------------------------------------------------------------------- estimators


def _propensity(Xc: np.ndarray, T: np.ndarray, clip: float, estimand: str = "ate") -> tuple[np.ndarray, dict]:
    """Logistic propensity score by maximum likelihood (Newton) on standardised covariates.

    Standardising matters: on raw covariates of very different scales (earnings in dollars next to indicators) a
    first-order solver can stop far from the optimum. If Newton fails (e.g. quasi-separation), a lightly penalised
    lbfgs fit on the same standardised design is used, and the fallback is reported."""
    if Xc.shape[1] == 0:
        return np.full(len(T), T.mean()), {"method": "constant", "converged": True}
    sd = Xc.std(0)
    keep = sd > 0
    Z = (Xc[:, keep] - Xc[:, keep].mean(0)) / sd[keep]
    e, info = None, {}
    try:
        import statsmodels.api as sm

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sm.Logit(T, sm.add_constant(Z, has_constant="add")).fit(method="newton", maxiter=100, disp=0)
        e = np.asarray(fit.predict())
        info = {"method": "maximum likelihood (Newton)", "converged": bool(fit.mle_retvals.get("converged", False))}
        if not info["converged"] or not np.all(np.isfinite(e)):
            e = None
    except Exception:  # noqa: BLE001 - singular Hessian or perfect separation: fall back below
        e = None
    if e is None:
        from sklearn.linear_model import LogisticRegression

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m = LogisticRegression(C=1e4, max_iter=5000).fit(Z, T)
        e = m.predict_proba(Z)[:, 1]
        info = {"method": "penalised logistic (lbfgs, C = 1e4) after Newton failed",
                "converged": not any(issubclass(w.category, Warning) and "converge" in str(w.message).lower()
                                     for w in caught)}
    e = np.minimum(e, 1 - clip) if estimand == "att" else np.clip(e, clip, 1 - clip)
    return e, info


def _outcome_models(Xc, T, Y):
    """Linear outcome models fit separately in each arm; returns mu0(X), mu1(X)."""
    def fit_pred(mask):
        beta, _ = _ols(Xc[mask], Y[mask], hc=False)
        return np.column_stack([np.ones(len(Y)), Xc]) @ beta
    return fit_pred(T == 0), fit_pred(T == 1)


def _estimators(Xc, T, Y, clip, which, estimand="ate"):
    if estimand == "att":
        return _estimators_att(Xc, T, Y, clip, which)
    res = {}
    mu0, mu1 = _outcome_models(Xc, T, Y)
    if which in ("regression_adjustment", "all"):
        res["regression_adjustment"] = float(np.mean(mu1 - mu0))
    if which in ("ipw", "aipw", "all"):
        e, res["_pinfo"] = _propensity(Xc, T, clip)
        if which in ("ipw", "all"):
            w1, w0 = T / e, (1 - T) / (1 - e)
            res["ipw"] = float((w1 @ Y) / w1.sum() - (w0 @ Y) / w0.sum())
        if which in ("aipw", "all"):
            psi = mu1 - mu0 + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e)
            res["aipw"] = float(psi.mean())
            res["_aipw_se"] = float(psi.std(ddof=1) / np.sqrt(len(Y)))
        res["_e"] = e
    return res


def _estimators_att(Xc, T, Y, clip, which):
    """ATT: regression adjustment (control-arm outcome model averaged over the treated), IPW with odds weights
    e/(1 - e) on the controls (normalised), and the doubly robust combination of the two."""
    res = {}
    t = T == 1
    mu0, _ = _outcome_models(Xc, T, Y)
    n1 = t.sum()
    if which in ("regression_adjustment", "all"):
        res["regression_adjustment"] = float(np.mean(Y[t] - mu0[t]))
    if which in ("ipw", "aipw", "all"):
        e, res["_pinfo"] = _propensity(Xc, T, clip, "att")
        w = np.where(t, 0.0, e / (1 - e))
        w_hat = w * n1 / w.sum()  # control weights normalised to sum to the number of treated
        if which in ("ipw", "all"):
            res["ipw"] = float(Y[t].mean() - (w_hat @ Y) / n1)
        if which in ("aipw", "all"):
            r = Y - mu0
            tau = float((r[t].sum() - w_hat @ r) / n1)
            psi = (len(Y) / n1) * (np.where(t, r - tau, 0.0) - w_hat * r)
            res["aipw"] = tau
            res["_aipw_se"] = float(np.sqrt(np.sum(psi**2)) / len(Y))
        res["_e"] = e
    return res


# --------------------------------------------------------------------------- engine


class CausalEngine(Engine):
    id = "causal"
    number = 13
    name = "Causal Inference Engine"
    description = ("Causal discovery (PC, GES, LiNGAM, Granger) producing candidate structures; graphical "
                   "identification (backdoor/frontdoor/instrument checks, minimal adjustment sets via d-separation); "
                   "effect estimation (regression adjustment, IPW, AIPW, CATE meta-learners, 2SLS, "
                   "difference-in-differences, synthetic control, mediation), counterfactuals in structural causal "
                   "models, refutation tests and sensitivity analysis (E-value, robustness value).")
    subsystem = "inference-and-reasoning"
    domains = ["epidemiology", "economics", "social-science", "public-health", "climate", "biology", "policy"]
    primary_packages = ["causal-learn", "networkx", "statsmodels", "scikit-learn", "numpy", "scipy"]
    optional_packages = ["dowhy", "econml", "tigramite", "lingam", "pgmpy"]
    data_modalities = ["tabular", "time-series", "panel", "graphs"]
    assumptions = ["Discovery: causal Markov condition, faithfulness, causal sufficiency (PC/GES), non-Gaussian "
                   "noise (LiNGAM).",
                   "Estimation: consistency, positivity (overlap) and conditional exchangeability given the "
                   "adjustment set (no unmeasured confounding) unless an IV/DiD/SC design is used."]
    limitations = [
        "Discovery outputs are candidate structures (Markov equivalence classes at best), not proof of causation.",
        "Identification supports backdoor, frontdoor and instrument criteria, not the full do-calculus/ID algorithm.",
        "Estimators use linear outcome models and logistic propensity by default; misspecification biases "
        "regression adjustment and IPW (AIPW is doubly robust).",
        "Difference-in-differences implements the canonical 2x2 / TWFE design; staggered-adoption estimators "
        "(Callaway-Sant'Anna) are not implemented.",
        "estimate_ate has no overlap trimming (e.g. Crump et al. 2009) and no matching, weighting-by-balance (CBPS, "
        "entropy balancing) or machine-learning nuisance models; on the NSW survey comparison groups its ATT "
        "estimates spread widely (docs/EXTERNAL_VALIDATION.md).",
    ]
    planned = ["overlap trimming for estimate_ate", "full do-calculus ID algorithm", "FCI / latent-variable discovery", "PCMCI time-series discovery "
               "(tigramite adapter)", "DoWhy / EconML adapters", "double machine learning", "staggered DiD "
               "estimators", "regression discontinuity", "event-study plots"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Synthetic SCM with confounder Z (true ATE = 2): naive difference is biased, adjustment/IPW/AIPW "
                 "recover 2 within bootstrap CI; PC recovers the v-structure X -> Z <- Y. External: the NSW experimental "
                 "benchmark (LaLonde 1986; Dehejia & Wahba 1999) for the ATT (docs/EXTERNAL_VALIDATION.md).")

    # ================================================================== DISCOVERY
    def _discovery_out(self, names, G, method, extra=None) -> Out:
        edges = []
        k = len(names)
        for i in range(k):
            for j in range(i + 1, k):
                a, b = G[i, j], G[j, i]
                if a == 0 and b == 0:
                    continue
                if a == -1 and b == 1:
                    edges.append({"source": names[i], "target": names[j], "type": "directed"})
                elif a == 1 and b == -1:
                    edges.append({"source": names[j], "target": names[i], "type": "directed"})
                elif a == -1 and b == -1:
                    edges.append({"source": names[i], "target": names[j], "type": "undirected"})
                elif a == 1 and b == 1:
                    edges.append({"source": names[i], "target": names[j], "type": "bidirected"})
                else:
                    edges.append({"source": names[i], "target": names[j], "type": f"mark({a},{b})"})
        out = Out({"method": method, "nodes": names, "edges": edges, "graph_kind": "CPDAG (Markov equivalence class)",
                   "label": "candidate structure, not proof", **(extra or {})})
        out.visualizations.append(viz.network(f"{method} candidate causal structure", [{"id": n, "label": n} for n in names],
                                              [{"source": e["source"], "target": e["target"], "type": e["type"]} for e in edges],
                                              directed=True))
        out.warnings.append("Discovered structure is a hypothesis: validate with domain knowledge and interventions.")
        return out

    @algorithm("discovery_pc", inputs=DiscoveryInputs, capabilities=["causal_discovery", "constraint_based_discovery"],
               backend="causallearn.search.ConstraintBased.PC", requires=["causallearn"],
               complexity="exponential in max degree (worst case)",
               assumptions=["Causal Markov condition", "Faithfulness", "Causal sufficiency (no latent confounders)",
                            "Fisher-z assumes linear-Gaussian relations; chisq/gsq assume discrete data"])
    def discovery_pc(self, p: DiscoveryInputs, ctx) -> Out:
        """DISCOVERY: PC algorithm -> CPDAG (candidate structure, not proof)."""
        from causallearn.search.ConstraintBased.PC import pc

        names = list(p.data)
        X = _columns(p.data, names)
        if X.shape[0] < 10:
            raise InputValidationError("need at least 10 samples")
        kw = {"max_k": p.max_conditioning_set} if p.max_conditioning_set is not None else {}
        cg = pc(X, p.alpha, p.indep_test, stable=True, show_progress=False, node_names=names, **kw)
        out = self._discovery_out(names, cg.G.graph, "PC", {"alpha": p.alpha, "indep_test": p.indep_test, "n": len(X)})
        return _notes(out, "discovery", ["Causal Markov condition", "faithfulness", "causal sufficiency",
                                         f"validity of the {p.indep_test} independence test"],
                      ["latent confounders produce spurious edges", "finite-sample test errors propagate to orientations"])

    @algorithm("discovery_ges", inputs=GESInputs, capabilities=["causal_discovery", "score_based_discovery"],
               backend="causallearn.search.ScoreBased.GES", requires=["causallearn"], complexity="exponential worst case",
               assumptions=["Causal sufficiency", "Faithfulness", "BIC assumes linear-Gaussian; BDeu assumes discrete"])
    def discovery_ges(self, p: GESInputs, ctx) -> Out:
        """DISCOVERY: Greedy Equivalence Search -> CPDAG (candidate structure, not proof)."""
        from causallearn.search.ScoreBased.GES import ges

        names = list(p.data)
        X = _columns(p.data, names)
        rec = ges(X, score_func=p.score, node_names=names)
        out = self._discovery_out(names, rec["G"].graph, "GES", {"score": p.score, "n": len(X)})
        return _notes(out, "discovery", ["causal sufficiency", "faithfulness", f"score {p.score} model class"],
                      ["latent confounders", "score misspecification"])

    @algorithm("discovery_lingam", inputs=LiNGAMInputs, capabilities=["causal_discovery", "functional_causal_models"],
               backend="causallearn.search.FCMBased.lingam.DirectLiNGAM", requires=["causallearn"], complexity="O(n p^3 + p^4)",
               assumptions=["Linear structural equations", "Non-Gaussian independent noise", "Acyclicity", "No latent confounders"])
    def discovery_lingam(self, p: LiNGAMInputs, ctx) -> Out:
        """DISCOVERY: DirectLiNGAM -> fully oriented DAG with edge weights (candidate structure, not proof)."""
        from causallearn.search.FCMBased.lingam import DirectLiNGAM

        names = list(p.data)
        X = _columns(p.data, names)
        m = DirectLiNGAM(random_state=int(ctx.seed or 0))
        m.fit(X)
        B = np.asarray(m.adjacency_matrix_)
        edges = [{"source": names[j], "target": names[i], "type": "directed", "weight": float(B[i, j])}
                 for i in range(len(names)) for j in range(len(names)) if abs(B[i, j]) > p.threshold]
        out = Out({"method": "DirectLiNGAM", "nodes": names, "edges": edges, "adjacency_matrix": B,
                   "causal_order": [names[i] for i in m.causal_order_], "graph_kind": "DAG",
                   "label": "candidate structure, not proof"})
        out.warnings.append("LiNGAM orientation relies on non-Gaussian noise; Gaussian data make directions unidentifiable.")
        out.visualizations.append(viz.network("LiNGAM candidate DAG", [{"id": n, "label": n} for n in names],
                                              [{"source": e["source"], "target": e["target"], "weight": e["weight"]} for e in edges],
                                              directed=True))
        return _notes(out, "discovery", ["linear non-Gaussian acyclic model", "no latent confounders"],
                      ["Gaussian noise or latent confounders invalidate orientations"])

    @algorithm("discovery_granger", inputs=GrangerInputs, capabilities=["granger_causality", "time_series_causality"],
               backend="statsmodels.tsa.stattools.grangercausalitytests", requires=["statsmodels"],
               complexity="O(pairs * max_lag * n)",
               assumptions=["Stationary series", "Linear VAR dynamics", "All relevant series observed"])
    def discovery_granger(self, p: GrangerInputs, ctx) -> Out:
        """DISCOVERY: pairwise Granger (predictive) causality with Bonferroni over lags."""
        from statsmodels.tsa.stattools import adfuller, grangercausalitytests

        names = list(p.data)
        X = _columns(p.data, names)
        if len(X) < 3 * p.max_lag + 10:
            raise InputValidationError("series too short for the requested max_lag")
        pairs = p.pairs or [(a, b) for a in names for b in names if a != b]
        res, edges = [], []
        for c, e in pairs:
            if c not in names or e not in names:
                raise InputValidationError(f"unknown series in pair {(c, e)}")
            for nm in (c, e):
                if np.ptp(np.asarray(p.data[nm], float)) == 0:
                    raise InputValidationError(f"series '{nm}' is constant: Granger tests are undefined for it")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = grangercausalitytests(np.column_stack([p.data[e], p.data[c]]), maxlag=p.max_lag)
            pv = {lag: float(r[lag][0]["ssr_ftest"][1]) for lag in r}
            best = min(pv, key=pv.get)
            padj = min(1.0, pv[best] * p.max_lag)
            sig = padj < p.alpha
            res.append({"cause": c, "effect": e, "p_values_by_lag": pv, "best_lag": best, "p_bonferroni": padj,
                        "granger_causes": sig})
            if sig:
                edges.append({"source": c, "target": e, "lag": best, "p": padj})
        stationarity = {}
        for i, n in enumerate(names):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stationarity[n] = float(adfuller(X[:, i], autolag="AIC")[1])
        out = Out({"method": "Granger", "tests": res, "edges": edges, "adf_p_values": stationarity,
                   "label": "candidate structure, not proof",
                   "interpretation": "Granger causality = incremental predictive power of past values, not structural causation."})
        if any(v > 0.05 for v in stationarity.values()):
            out.warnings.append("ADF test does not reject a unit root for some series; difference them before testing.")
        return _notes(out, "discovery", ["stationarity", "no unobserved common drivers", "correct lag length"],
                      ["a common driver of both series creates spurious Granger causality", "sampling frequency aliasing"])

    # ================================================================== IDENTIFICATION
    @algorithm("identify_effect", inputs=IdentifyInputs,
               capabilities=["causal_identification", "backdoor_criterion", "frontdoor_criterion", "instrument_check",
                             "d_separation"],
               backend="networkx d-separation (is_d_separator)", requires=["networkx"],
               complexity="O(2^k) subset enumeration (k candidate covariates, bounded)",
               assumptions=["The user-supplied DAG (with bidirected = latent confounding) is correct and complete"])
    def identify_effect(self, p: IdentifyInputs, ctx) -> Out:
        """IDENTIFICATION: backdoor adjustment sets, frontdoor and instrument checks on a user DAG."""
        import networkx as nx

        G, latents = _graph(p.edges, p.bidirected, p.nodes)
        X, Y = set(p.treatment), set(p.outcome)
        for v in X | Y:
            if v not in G:
                raise InputValidationError(f"node '{v}' not in graph")
        desc = set().union(*[nx.descendants(G, x) for x in X])
        directed_path = any(nx.has_path(G, x, y) for x in X for y in Y)
        forbidden = X | Y | desc | latents | set(p.unobserved)
        cands = sorted(n for n in G if n not in forbidden)
        out: dict[str, Any] = {"treatment": sorted(X), "outcome": sorted(Y), "directed_path_exists": directed_path,
                               "candidate_covariates": cands}
        if len(cands) > 25:
            raise InputValidationError("too many candidate covariates for exhaustive enumeration (> 25)")
        minimal = []
        for k in range(0, min(p.max_set_size, len(cands)) + 1):
            for S in itertools.combinations(cands, k):
                Sset = set(S)
                if any(set(m) <= Sset for m in minimal):
                    continue
                if _backdoor_ok(G, X, Y, Sset):
                    minimal.append(S)
            ctx.check_cancelled()
        out["minimal_adjustment_sets"] = [list(s) for s in minimal]
        out["backdoor_identifiable"] = bool(minimal)
        try:
            Gb = G.copy()
            Gb.remove_edges_from([(x, c) for x in X for c in list(G.successors(x))])
            md = nx.find_minimal_d_separator(Gb, X, Y, included=set(), restricted=set(cands))
            out["networkx_minimal_separator"] = sorted(md) if md is not None else None
        except Exception:  # noqa: BLE001 - optional cross-check only
            out["networkx_minimal_separator"] = None
        if p.adjustment_set is not None:
            Z = set(p.adjustment_set)
            out["given_set_satisfies_backdoor"] = _backdoor_ok(G, X, Y, Z)
            out["given_set_contains_descendant_of_treatment"] = bool(Z & desc)
        if p.mediators is not None:
            out["frontdoor"] = _frontdoor_ok(G, X, Y, set(p.mediators))
        if p.instruments is not None:
            ivs = {}
            for z in p.instruments:
                if z not in G:
                    raise InputValidationError(f"instrument '{z}' not in graph")
                relevance = not _dsep(G, {z}, X, set())
                Gx = G.copy()
                Gx.remove_edges_from([(x, c) for x in X for c in list(G.successors(x))])
                exclusion_independence = _dsep(Gx, {z}, Y, set())
                ivs[z] = {"relevance_structural": relevance, "exclusion_and_independence": exclusion_independence,
                          "valid_instrument": relevance and exclusion_independence and z not in desc}
            out["instruments"] = ivs
        if not directed_path:
            out["note"] = "No directed path from treatment to outcome: the causal effect is zero under this DAG."
        o = Out(out)
        o.visualizations.append(viz.network("Causal DAG", [{"id": n, "label": n, "group": "latent" if n in latents else
                                                            ("treatment" if n in X else "outcome" if n in Y else "covariate")}
                                                           for n in G],
                                            [{"source": u, "target": v} for u, v in G.edges], directed=True))
        return _notes(o, "identification", ["the DAG encodes all common causes (bidirected edges mark latent ones)",
                                            "no measurement error in adjusted variables", "positivity for estimation"],
                      ["omitted edges or nodes (unmeasured confounding) invalidate the adjustment sets",
                       "adjusting for colliders or mediators introduces bias"])

    # ================================================================== ESTIMATION
    @algorithm("estimate_ate", inputs=ATEInputs,
               capabilities=["average_treatment_effect", "regression_adjustment", "inverse_probability_weighting",
                             "doubly_robust_estimation"],
               backend="numpy OLS + statsmodels Logit (Newton, standardised covariates; sklearn fallback); nonparametric bootstrap", requires=["sklearn"],
               deterministic=False, complexity="O(B * n p^2)",
               assumptions=["Binary treatment", "Conditional exchangeability given covariates (no unmeasured confounding)",
                            "Positivity (overlap)", "SUTVA (no interference, consistent treatment)",
                            "Linear outcome model / logistic propensity (AIPW is consistent if either is correct)"])
    def estimate_ate(self, p: ATEInputs, ctx) -> Out:
        """ESTIMATION: ATE or ATT via regression adjustment, IPW and AIPW with bootstrap CIs and overlap diagnostics."""
        names = [p.treatment, p.outcome, *p.covariates]
        D = _columns(p.data, names)
        T, Y, Xc = D[:, 0], D[:, 1], D[:, 2:]
        if not set(np.unique(T)) <= {0.0, 1.0} or len(np.unique(T)) != 2:
            raise InputValidationError("treatment must be binary 0/1 with both arms present")
        trim_info = None
        if p.trim_propensity is not None:
            if not p.covariates:
                raise InputValidationError("trim_propensity needs covariates: without them every unit has the same "
                                           "propensity")
            a_ = p.trim_propensity
            e_full, _ = _propensity(Xc, T, 0.0, p.estimand)
            keep = (e_full <= 1 - a_) if p.estimand == "att" else (e_full >= a_) & (e_full <= 1 - a_)
            if keep.sum() < 10 or len(np.unique(T[keep])) < 2:
                raise InputValidationError(f"trimming at {a_} leaves {int(keep.sum())} units or one arm only")
            trim_info = {"threshold": a_, "rule": "keep e <= 1 - a" if p.estimand == "att" else "keep a <= e <= 1 - a",
                         "n_before": int(T.size), "n_after": int(keep.sum()),
                         "n_dropped_treated": int(((~keep) & (T == 1)).sum()),
                         "n_dropped_control": int(((~keep) & (T == 0)).sum()),
                         "covariate_means_before": {c: float(Xc[:, j].mean()) for j, c in enumerate(p.covariates)},
                         "covariate_means_after": {c: float(Xc[keep, j].mean()) for j, c in enumerate(p.covariates)},
                         "estimand_note": f"{p.estimand.upper()} in the trimmed population (units with overlap), not in "
                                          "the original population; the propensity is refitted on the kept units"}
            T, Y, Xc = T[keep], Y[keep], Xc[keep]
        naive = float(Y[T == 1].mean() - Y[T == 0].mean())
        est = _estimators(Xc, T, Y, p.propensity_clip, p.method, p.estimand)
        e = est.pop("_e", None)
        aipw_se = est.pop("_aipw_se", None)
        pinfo = est.pop("_pinfo", None)
        rng = ctx.rng()
        boots: dict[str, list[float]] = {k: [] for k in est}
        n = len(Y)
        n_boot_unconverged = 0
        for b in range(p.n_bootstrap):
            if b % 50 == 0:
                ctx.check_cancelled()
                ctx.progress(b / max(p.n_bootstrap, 1), "bootstrap")
            idx = rng.integers(0, n, n)
            if len(np.unique(T[idx])) < 2:
                continue
            r = _estimators(Xc[idx], T[idx], Y[idx], p.propensity_clip, p.method, p.estimand)
            for k in boots:
                boots[k].append(r[k])
            if r.get("_pinfo") and not r["_pinfo"]["converged"]:
                n_boot_unconverged += 1
        a = (1 - p.level) / 2
        ci = {k: [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))] for k, v in boots.items() if v}
        out = Out({"estimand": p.estimand, "estimates": est, "naive_difference_in_means": naive, "bootstrap_ci": ci, "level": p.level,
                   "n": n, "n_treated": int(T.sum()), "covariates_adjusted": p.covariates})
        if trim_info is not None:
            out.outputs["trimming"] = trim_info
            out.warnings.append(f"Trimmed {trim_info['n_before'] - trim_info['n_after']} of {trim_info['n_before']} "
                                f"units with poor overlap: the estimates refer to the trimmed population.")
        if aipw_se is not None:
            out.outputs["aipw_influence_function_se"] = aipw_se
        if pinfo is not None:
            out.outputs["propensity_model"] = {**pinfo, "bootstrap_fits_not_converged": n_boot_unconverged}
            out.check("propensity_model_converged", pinfo["converged"] and n_boot_unconverged == 0,
                      out.outputs["propensity_model"], severity="warning")
        for k, v in est.items():
            if k in ci:
                out.uncertainty.append(UncertaintyEstimate(quantity=f"{p.estimand.upper()}_{k}", estimate=v, lower=ci[k][0], upper=ci[k][1],
                                                           level=p.level, kind="bootstrap_interval", source="parameter",
                                                           method=f"nonparametric bootstrap (B={p.n_bootstrap})",
                                                           interpretation="Sampling uncertainty only; excludes bias from "
                                                                          "unmeasured confounding or misspecification."))
        if e is not None:
            def smd(x, w=None):
                w = np.ones(n) if w is None else w
                m1 = np.average(x[T == 1], weights=w[T == 1])
                m0 = np.average(x[T == 0], weights=w[T == 0])
                s = np.sqrt((x[T == 1].var() + x[T == 0].var()) / 2) or 1.0
                return float((m1 - m0) / s)
            wts = np.where(T == 1, 1.0, e / (1 - e)) if p.estimand == "att" else np.where(T == 1, 1 / e, 1 / (1 - e))
            bal = {c: {"smd_unweighted": smd(Xc[:, j]), "smd_ipw": smd(Xc[:, j], wts)} for j, c in enumerate(p.covariates)}
            ess = {"treated": float(wts[T == 1].sum() ** 2 / (wts[T == 1] ** 2).sum()),
                   "control": float(wts[T == 0].sum() ** 2 / (wts[T == 0] ** 2).sum())}
            ov = {"propensity_min": float(e.min()), "propensity_max": float(e.max()),
                  "share_clipped": float(np.mean((e >= 1 - p.propensity_clip - 1e-12) if p.estimand == "att" else
                                                 (e <= p.propensity_clip + 1e-12) | (e >= 1 - p.propensity_clip - 1e-12))),
                  "effective_sample_size": ess}
            out.outputs.update({"balance": bal, "overlap": ov})
            out.check("overlap_adequate", ov["share_clipped"] < 0.05, ov, severity="warning")
            out.check("ipw_balance", all(abs(b["smd_ipw"]) < 0.1 for b in bal.values()), bal, severity="warning")
            out.visualizations.append(viz.histogram("Propensity scores", e.tolist()))
        vals = list(est.values())
        if len(vals) > 1:
            out.check("estimators_agree", (max(vals) - min(vals)) <= 0.2 * max(abs(np.mean(vals)), 1e-9) + 1e-9,
                      est, severity="warning")
        return _notes(out, "estimation",
                      ["conditional exchangeability given the covariates (no unmeasured confounding)",
                       "positivity / overlap", "SUTVA", "covariates are pre-treatment (not mediators or colliders)"],
                      ["unmeasured confounders", "adjusting for post-treatment variables",
                       f"naive difference ({naive:.4g}) differs from adjusted estimates when confounding is present"])

    @algorithm("estimate_cate", inputs=CATEInputs, capabilities=["heterogeneous_treatment_effects", "meta_learners"],
               backend="sklearn regressors (T-learner / S-learner)", requires=["sklearn"], complexity="model dependent",
               assumptions=["Conditional exchangeability and positivity given covariates", "Binary treatment"])
    def estimate_cate(self, p: CATEInputs, ctx) -> Out:
        """ESTIMATION: conditional average treatment effects with T- or S-learner meta-learners."""
        from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
        from sklearn.linear_model import LinearRegression

        D = _columns(p.data, [p.treatment, p.outcome, *p.covariates])
        T, Y, Xc = D[:, 0], D[:, 1], D[:, 2:]
        if not set(np.unique(T)) <= {0.0, 1.0} or len(np.unique(T)) != 2:
            raise InputValidationError("treatment must be binary 0/1 with both arms present")
        seed = int(ctx.seed or 0)

        def mk():
            if p.model == "linear":
                return LinearRegression()
            if p.model == "gradient_boosting":
                return GradientBoostingRegressor(random_state=seed)
            return RandomForestRegressor(n_estimators=200, random_state=seed, min_samples_leaf=5)

        if p.learner == "t_learner":
            m0, m1 = mk().fit(Xc[T == 0], Y[T == 0]), mk().fit(Xc[T == 1], Y[T == 1])
            pred = lambda Z: m1.predict(Z) - m0.predict(Z)  # noqa: E731
        else:
            Xs = np.column_stack([Xc, T]) if p.model != "linear" else np.column_stack([Xc, T, Xc * T[:, None]])
            m = mk().fit(Xs, Y)

            def pred(Z):
                o, z = np.ones(len(Z)), np.zeros(len(Z))
                if p.model == "linear":
                    return m.predict(np.column_stack([Z, o, Z])) - m.predict(np.column_stack([Z, z, 0 * Z]))
                return m.predict(np.column_stack([Z, o])) - m.predict(np.column_stack([Z, z]))
        cate = pred(Xc)
        out = Out({"learner": p.learner, "model": p.model, "ate_from_cate": float(cate.mean()),
                   "att_from_cate": float(cate[T == 1].mean()), "cate_std": float(cate.std()),
                   "cate_quantiles": {str(q): float(np.quantile(cate, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
                   "cate_covariate_correlation": {c: float(np.corrcoef(Xc[:, j], cate)[0, 1]) if np.std(Xc[:, j]) > 0 and np.std(cate) > 0 else 0.0
                                                  for j, c in enumerate(p.covariates)},
                   "cate_sample": cate[:1000]})
        if p.query:
            Q = _columns(p.query, p.covariates)
            out.outputs["cate_at_query"] = pred(Q)
        out.visualizations.append(viz.histogram("Estimated CATE distribution", cate[:5000].tolist()))
        out.warnings.append("Individual-level CATE predictions are noisy; interpret distribution and subgroup patterns.")
        return _notes(out, "estimation", ["conditional exchangeability", "positivity", "SUTVA",
                                          f"{p.model} outcome model adequately flexible"],
                      ["unmeasured effect modifiers/confounders", "regularisation bias of S-learner toward zero effect"])

    @algorithm("estimate_iv_2sls", inputs=IVInputs, capabilities=["instrumental_variables", "two_stage_least_squares"],
               backend="numpy 2SLS with HC1 robust SE", complexity="O(n k^2)",
               assumptions=["Relevance (instrument predicts treatment)", "Exclusion restriction",
                            "Instrument independence (as-good-as-random)", "Homogeneous effect or monotonicity (LATE)"])
    def estimate_iv_2sls(self, p: IVInputs, ctx) -> Out:
        """ESTIMATION: two-stage least squares with first-stage F (weak-instrument diagnostic)."""
        D = _columns(p.data, [p.treatment, p.outcome, *p.instruments, *p.covariates])
        T, Y = D[:, 0], D[:, 1]
        Z = D[:, 2: 2 + len(p.instruments)]
        C = D[:, 2 + len(p.instruments):]
        n = len(Y)
        ones = np.ones((n, 1))
        W = np.column_stack([ones, C])
        Zf = np.column_stack([W, Z])
        # first stage
        g, *_ = np.linalg.lstsq(Zf, T, rcond=None)
        That = Zf @ g
        rss_u = np.sum((T - That) ** 2)
        gr, *_ = np.linalg.lstsq(W, T, rcond=None)
        rss_r = np.sum((T - W @ gr) ** 2)
        q, k = Z.shape[1], Zf.shape[1]
        F = ((rss_r - rss_u) / q) / (rss_u / (n - k))
        X2 = np.column_stack([That, W])
        b, *_ = np.linalg.lstsq(X2, Y, rcond=None)
        Xs = np.column_stack([T, W])
        resid = Y - Xs @ b  # structural residuals use actual T
        A = np.linalg.pinv(X2.T @ X2)
        meat = (X2 * resid[:, None] ** 2).T @ X2
        cov = A @ meat @ A * n / (n - X2.shape[1])
        se = float(np.sqrt(cov[0, 0]))
        bo, seo = _ols(np.column_stack([T, C]), Y)
        out = Out({"iv_estimate": float(b[0]), "iv_se_robust": se, "ci95": [float(b[0] - 1.96 * se), float(b[0] + 1.96 * se)],
                   "first_stage_F": float(F), "first_stage_coefficients": g[W.shape[1]:], "ols_estimate": float(bo[1]),
                   "ols_se": float(seo[1]), "n": n, "weak_instrument_rule": "first-stage F > 10 (Staiger-Stock)"})
        out.check("strong_instrument", F > 10, float(F), severity="warning")
        out.uncertainty.append(UncertaintyEstimate(quantity="iv_effect", estimate=float(b[0]), lower=float(b[0] - 1.96 * se),
                                                   upper=float(b[0] + 1.96 * se), level=0.95, kind="confidence_interval",
                                                   source="parameter", method="2SLS HC1 asymptotic",
                                                   interpretation="Valid only under the IV assumptions; weak instruments "
                                                                  "make this interval unreliable."))
        if q > 1:
            out.outputs["overidentification_note"] = "More instruments than treatments; Sargan/Hansen test not implemented."
        return _notes(out, "estimation", ["instrument relevance", "exclusion restriction",
                                          "instrument independence from unobserved confounders", "monotonicity for LATE"],
                      ["exclusion violations are untestable with a single instrument", "weak instruments bias 2SLS toward OLS"])

    @algorithm("estimate_did", inputs=DiDInputs, capabilities=["difference_in_differences", "panel_causal_inference"],
               backend="statsmodels OLS with unit-clustered SE", requires=["statsmodels", "pandas"],
               complexity="O(n k^2)",
               assumptions=["Parallel trends in the absence of treatment", "No anticipation", "Stable group composition",
                            "Common treatment timing (canonical 2x2 / TWFE)"])
    def estimate_did(self, p: DiDInputs, ctx) -> Out:
        """ESTIMATION: difference-in-differences with a pre-period parallel-trends check."""
        import pandas as pd
        import statsmodels.formula.api as smf

        lens = {k: len(p.data[k]) for k in (p.unit, p.time, p.outcome, p.group) if k in p.data}
        if len(set(lens.values())) > 1:
            raise InputValidationError(f"data columns must have equal length: {lens}")
        df = pd.DataFrame({k: p.data[k] for k in (p.unit, p.time, p.outcome, p.group) if k in p.data})
        if df.shape[1] != 4:
            raise InputValidationError(f"data needs columns {p.unit}, {p.time}, {p.outcome}, {p.group}")
        df.columns = ["unit", "time", "y", "g"]
        if df.isna().any().any():
            raise InputValidationError("missing values in panel")
        if df["unit"].nunique() < 2:
            raise InputValidationError("difference-in-differences needs at least two units (standard errors are "
                                       "clustered by unit)")
        df["post"] = (df["time"] >= p.treatment_start).astype(float)
        df["did"] = df["g"] * df["post"]
        if df["did"].sum() == 0 or (df["post"] == 0).sum() == 0:
            raise InputValidationError("need pre and post periods and treated units")
        formula = "y ~ did + C(unit) + C(time)" if p.two_way_fixed_effects else "y ~ g + post + did"
        m = smf.ols(formula, df).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["unit"])[0]})
        est, se = float(m.params["did"]), float(m.bse["did"])
        means = df.groupby(["g", "post"])["y"].mean()
        pre = df[df["post"] == 0]
        pt: dict[str, Any] = {"testable": pre["time"].nunique() >= 2}
        if pt["testable"]:
            mp = smf.ols("y ~ C(time) + g + g:time", pre).fit(cov_type="cluster",
                                                                cov_kwds={"groups": pd.factorize(pre["unit"])[0]})
            pt.update({"differential_pre_trend": float(mp.params["g:time"]), "p_value": float(mp.pvalues["g:time"]),
                       "parallel_trends_rejected_at_5pct": bool(mp.pvalues["g:time"] < 0.05)})
        out = Out({"did_estimate": est, "se_clustered": se, "ci95": [est - 1.96 * se, est + 1.96 * se],
                   "p_value": float(m.pvalues["did"]), "group_period_means": {f"g={int(g)},post={int(q)}": float(v)
                                                                             for (g, q), v in means.items()},
                   "specification": formula, "pre_trend_check": pt, "n_obs": len(df), "n_units": int(df["unit"].nunique())})
        out.check("parallel_pre_trends_not_rejected", pt.get("parallel_trends_rejected_at_5pct") is False, pt, severity="warning")
        tm = df.groupby(["time", "g"])["y"].mean().unstack()
        out.visualizations.append(viz.line("Group mean outcomes", tm.index.tolist(),
                                           {f"group {int(c)}": tm[c].tolist() for c in tm.columns}, "time", "mean outcome",
                                           mode="lines+markers"))
        out.warnings.append("A non-significant pre-trend test does not prove parallel trends (low power is common).")
        return _notes(out, "estimation", ["parallel trends", "no anticipation", "no spillovers between groups",
                                          "homogeneous effect across time (TWFE)"],
                      ["time-varying confounders affecting groups differently", "differential shocks at treatment time"])

    @algorithm("estimate_synthetic_control", inputs=SCInputs, capabilities=["synthetic_control", "comparative_case_study"],
               backend="constrained least squares (scipy SLSQP: w >= 0, sum w = 1) + in-space placebo tests",
               complexity="O(J * pre-periods * iterations) per fit; J+1 fits with placebos",
               assumptions=["Treated unit's counterfactual is a convex combination of donor units",
                            "No spillovers to donors", "Good pre-treatment fit"])
    def estimate_synthetic_control(self, p: SCInputs, ctx) -> Out:
        """ESTIMATION: synthetic control weights, pre-fit RMSPE, post-treatment gaps and placebo inference."""
        from scipy import optimize

        units = list(p.outcomes)
        if p.treated_unit not in units:
            raise InputValidationError("treated_unit not in outcomes")
        lens = {u: len(p.outcomes[u]) for u in units}
        if len(set(lens.values())) > 1:
            raise InputValidationError(f"every unit needs an outcome series of the same length: {lens}")
        Ymat = np.array([as_array(p.outcomes[u], u, 1) for u in units])
        Tn = Ymat.shape[1]
        if p.treatment_index >= Tn:
            raise InputValidationError("treatment_index beyond series length")
        t0 = p.treatment_index

        def fit(ti, donors):
            y1, Y0 = Ymat[ti], Ymat[donors]
            J = len(donors)
            obj = lambda w: float(np.sum((y1[:t0] - w @ Y0[:, :t0]) ** 2))  # noqa: E731
            jac = lambda w: -2 * Y0[:, :t0] @ (y1[:t0] - w @ Y0[:, :t0])  # noqa: E731
            r = optimize.minimize(obj, np.full(J, 1 / J), jac=jac, method="SLSQP", bounds=[(0, 1)] * J,
                                  constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(J)}],
                                  options={"maxiter": 1000, "ftol": 1e-12})
            w = np.clip(r.x, 0, 1)
            w /= w.sum()
            synth = w @ Y0
            gap = y1 - synth
            pre = float(np.sqrt(np.mean(gap[:t0] ** 2)))
            post = float(np.sqrt(np.mean(gap[t0:] ** 2)))
            return w, synth, gap, pre, post

        ti = units.index(p.treated_unit)
        donors = [i for i in range(len(units)) if i != ti]
        w, synth, gap, pre, post = fit(ti, donors)
        out = Out({"weights": {units[d]: float(x) for d, x in zip(donors, w, strict=True) if x > 1e-6},
                   "pre_rmspe": pre, "post_rmspe": post, "rmspe_ratio": post / max(pre, 1e-12),
                   "average_post_effect": float(gap[t0:].mean()), "gaps": gap, "synthetic": synth,
                   "treated": Ymat[ti]})
        if p.placebo_tests:
            ratios = []
            for k, d in enumerate(donors):
                ctx.check_cancelled()
                ctx.progress(k / len(donors), "placebo fits")
                dd = [i for i in donors if i != d]
                _, _, _, pr, po = fit(d, dd)
                ratios.append({"unit": units[d], "pre_rmspe": pr, "rmspe_ratio": po / max(pr, 1e-12)})
            allr = [out.outputs["rmspe_ratio"]] + [r["rmspe_ratio"] for r in ratios]
            pval = float(np.mean(np.array(allr) >= out.outputs["rmspe_ratio"]))
            out.outputs.update({"placebos": ratios, "placebo_p_value": pval,
                                "placebo_p_value_note": f"rank of treated post/pre RMSPE ratio among {len(allr)} units; "
                                                        f"minimum attainable p = {1 / len(allr):.3f}"})
        sd_pre = float(np.std(Ymat[ti, :t0])) or 1.0
        out.check("good_pre_treatment_fit", pre < 0.1 * sd_pre + 1e-12 or pre < 0.05 * abs(Ymat[ti, :t0].mean()),
                  pre, severity="warning")
        x = p.times or list(range(Tn))
        out.visualizations.append(viz.line("Treated vs synthetic", x, {"treated": Ymat[ti].tolist(),
                                                                       "synthetic": synth.tolist()}, "time", "outcome"))
        return _notes(out, "estimation", ["convex-hull: treated pre-trajectory reproducible by donors",
                                          "no interference / spillovers to donors", "no other shock at treatment time"],
                      ["interpolation bias when the treated unit is outside the donor convex hull",
                       "overfitting pre-period noise with many donors and few pre-periods"])

    @algorithm("estimate_mediation", inputs=MediationInputs, capabilities=["mediation_analysis"],
               backend="numpy OLS (Baron-Kenny / product of coefficients) + bootstrap + Sobel",
               deterministic=False, complexity="O(B n p^2)",
               assumptions=["Linear models without treatment-mediator interaction",
                            "No unmeasured treatment-outcome, mediator-outcome or treatment-mediator confounding",
                            "No mediator-outcome confounder affected by treatment"])
    def estimate_mediation(self, p: MediationInputs, ctx) -> Out:
        """ESTIMATION: natural indirect/direct effects via product of coefficients with bootstrap CI."""
        D = _columns(p.data, [p.treatment, p.mediator, p.outcome, *p.covariates])
        Xv, M, Y, C = D[:, 0], D[:, 1], D[:, 2], D[:, 3:]

        def paths(Xv, M, Y, C):
            ba, sa = _ols(np.column_stack([Xv, C]), M)
            bb, sb = _ols(np.column_stack([Xv, M, C]), Y)
            bc, _ = _ols(np.column_stack([Xv, C]), Y)
            return ba[1], sa[1], bb[2], sb[2], bb[1], bc[1]

        a, sa, b, sb, cp, c = paths(Xv, M, Y, C)
        rng = ctx.rng()
        n = len(Y)
        boots = []
        for i in range(p.n_bootstrap):
            if i % 200 == 0:
                ctx.check_cancelled()
            idx = rng.integers(0, n, n)
            r = paths(Xv[idx], M[idx], Y[idx], C[idx])
            boots.append(r[0] * r[2])
        al = (1 - p.level) / 2
        ci = [float(np.quantile(boots, al)), float(np.quantile(boots, 1 - al))] if boots else None
        sobel_se = float(np.sqrt(b**2 * sa**2 + a**2 * sb**2))
        from scipy import stats

        z = a * b / sobel_se if sobel_se > 0 else np.nan
        out = Out({"a_path_treatment_to_mediator": float(a), "b_path_mediator_to_outcome": float(b),
                   "direct_effect_c_prime": float(cp), "total_effect_c": float(c), "indirect_effect_ab": float(a * b),
                   "proportion_mediated": float(a * b / c) if abs(c) > 1e-12 else None,
                   "bootstrap_ci_indirect": ci, "sobel_z": float(z), "sobel_p": float(2 * stats.norm.sf(abs(z))),
                   "decomposition_check": float(c - (cp + a * b))})
        out.check("total_equals_direct_plus_indirect", abs(c - (cp + a * b)) < 1e-6 * max(1, abs(c)), None)
        if ci:
            out.uncertainty.append(UncertaintyEstimate(quantity="indirect_effect", estimate=float(a * b), lower=ci[0],
                                                       upper=ci[1], level=p.level, kind="bootstrap_interval",
                                                       source="parameter", method="percentile bootstrap"))
        return _notes(out, "estimation", ["sequential ignorability", "no treatment-mediator interaction",
                                          "correct linear specification"],
                      ["unmeasured mediator-outcome confounding biases the indirect effect even in randomized trials"])

    @algorithm("counterfactual_scm", inputs=SCMInputs, capabilities=["counterfactual_reasoning", "structural_causal_models",
               "interventions"], backend="abduction-action-prediction (exact Gaussian conditioning for linear SCMs; "
               "additive-noise inversion otherwise) + Monte Carlo do()",
               deterministic=False, complexity="O(V^3) linear; O(n V) Monte Carlo",
               assumptions=["Structural equations and noise distributions are correct", "Acyclic SCM",
                            "Additive, mutually independent noise terms (no hidden confounding)"])
    def counterfactual_scm(self, p: SCMInputs, ctx) -> Out:
        """ESTIMATION: interventional and counterfactual queries in a (linear-Gaussian) structural causal model."""
        import networkx as nx

        V = list(p.equations)
        exprs = {v: parse_expression(p.equations[v], allowed_symbols=V) for v in V}
        G = nx.DiGraph()
        G.add_nodes_from(V)
        for v, e in exprs.items():
            for s in e.free_symbols:
                G.add_edge(str(s), v)
        if not nx.is_directed_acyclic_graph(G):
            raise InputValidationError("structural equations must be acyclic")
        order = list(nx.topological_sort(G))
        for k in list(p.interventions) + list(p.evidence):
            if k not in V:
                raise InputValidationError(f"unknown variable '{k}'")
        sd = np.array([p.noise_std.get(v, 1.0) for v in V])
        syms = {v: sp.Symbol(v, real=True) for v in V}
        linear = all(all(sp.diff(e, syms[u]).is_number for u in V) for e in exprs.values())
        idx = {v: i for i, v in enumerate(V)}
        out: dict[str, Any] = {"topological_order": order, "linear": linear}
        # interventional distribution by Monte Carlo
        rng = ctx.rng()
        fns = {v: compile_numeric(exprs[v], V) for v in V}

        def simulate(U, do):
            vals = np.zeros((U.shape[0], len(V)))
            for v in order:
                i = idx[v]
                if v in do:
                    vals[:, i] = do[v]
                else:
                    vals[:, i] = np.broadcast_to(fns[v](*vals.T), (U.shape[0],)) + U[:, i]
            return vals

        U = rng.normal(0, 1, (p.n_samples, len(V))) * sd
        obs = simulate(U, {})
        intv = simulate(U, p.interventions)
        out["interventional_means"] = dict(zip(V, intv.mean(0).tolist(), strict=True))
        out["interventional_std"] = dict(zip(V, intv.std(0).tolist(), strict=True))
        out["observational_means"] = dict(zip(V, obs.mean(0).tolist(), strict=True))
        if p.evidence:
            if linear:
                B = np.zeros((len(V), len(V)))
                c = np.zeros(len(V))
                for v, e in exprs.items():
                    for u in V:
                        B[idx[v], idx[u]] = float(sp.diff(e, syms[u]))
                    c[idx[v]] = float(e.subs(dict.fromkeys(syms.values(), 0)))
                A = np.linalg.inv(np.eye(len(V)) - B)
                Sig_u = np.diag(sd**2)
                ob = [idx[k] for k in p.evidence]
                xo = np.array([p.evidence[k] for k in p.evidence])
                Ao = A[ob]
                S_oo = Ao @ Sig_u @ Ao.T
                K = Sig_u @ Ao.T @ np.linalg.pinv(S_oo)
                mu_u = K @ (xo - Ao @ c)
                Sig_post = Sig_u - K @ Ao @ Sig_u
                Bs, cs, Mk = B.copy(), c.copy(), np.eye(len(V))
                for k, val in p.interventions.items():
                    Bs[idx[k]] = 0
                    cs[idx[k]] = val
                    Mk[idx[k], idx[k]] = 0
                As = np.linalg.inv(np.eye(len(V)) - Bs)
                cf_mean = As @ (cs + Mk @ mu_u)
                cf_cov = As @ Mk @ Sig_post @ Mk.T @ As.T
                fact_mean = A @ (c + mu_u)
                out.update({"method": "exact Gaussian abduction (linear SCM)",
                            "abducted_noise_mean": dict(zip(V, mu_u.tolist(), strict=True)),
                            "factual_posterior_mean": dict(zip(V, fact_mean.tolist(), strict=True)),
                            "counterfactual_mean": dict(zip(V, cf_mean.tolist(), strict=True)),
                            "counterfactual_std": dict(zip(V, np.sqrt(np.maximum(np.diag(cf_cov), 0)).tolist(), strict=True))})
            else:
                if set(p.evidence) != set(V):
                    raise InputValidationError("nonlinear SCM counterfactuals need every variable observed (additive-noise "
                                               "abduction)")
                x = np.array([[p.evidence[v] for v in V]])
                Uo = np.zeros((1, len(V)))
                for v in order:
                    Uo[0, idx[v]] = x[0, idx[v]] - float(fns[v](*x[0]))
                cf = simulate(Uo, p.interventions)[0]
                out.update({"method": "additive-noise abduction (deterministic)",
                            "abducted_noise": dict(zip(V, Uo[0].tolist(), strict=True)),
                            "counterfactual_mean": dict(zip(V, cf.tolist(), strict=True)),
                            "counterfactual_std": dict.fromkeys(V, 0.0)})
        o = Out(out)
        o.outputs["query_semantics"] = ("interventional_* = population-level E[V | do(.)]; counterfactual_* = unit-level "
                                        "'what would V have been had we intervened, given what was observed'.")
        return _notes(o, "estimation", ["the structural equations (including functional form) are correct",
                                        "independent noise terms (no unmodelled confounding)"],
                      ["counterfactuals are not testable from data; they inherit every modelling assumption"])

    @algorithm("refute_estimate", inputs=RefuteInputs, capabilities=["refutation_tests", "robustness_checks"],
               backend="numpy/sklearn re-estimation under placebo treatment, random common cause and data subsets",
               deterministic=False, complexity="O(n_simulations * estimator cost)",
               assumptions=["Refutations can falsify, never confirm, a causal estimate"])
    def refute_estimate(self, p: RefuteInputs, ctx) -> Out:
        """Refutation tests: placebo treatment, random common cause, data subset."""
        D = _columns(p.data, [p.treatment, p.outcome, *p.covariates])
        T, Y, Xc = D[:, 0], D[:, 1], D[:, 2:]
        rng = ctx.rng()

        def estimate(T_, Y_, X_):
            if p.estimator == "regression":
                b, se = _ols(np.column_stack([T_, X_]), Y_)
                return float(b[1]), float(se[1])
            r = _estimators(X_, T_, Y_, 0.01, "aipw")
            return r["aipw"], r["_aipw_se"]

        est, se = estimate(T, Y, Xc)
        n = len(Y)
        plac = []
        rcc = []
        subs = []
        for _i in range(p.n_simulations):
            ctx.check_cancelled()
            plac.append(estimate(rng.permutation(T), Y, Xc)[0])
            rcc.append(estimate(T, Y, np.column_stack([Xc, rng.normal(size=n)]))[0])
            idx = rng.choice(n, int(p.subset_fraction * n), replace=False)
            subs.append(estimate(T[idx], Y[idx], Xc[idx])[0])
        plac, rcc, subs = map(np.array, (plac, rcc, subs))
        lo, hi = np.quantile(plac, [0.025, 0.975])
        tests = {
            "placebo_treatment": {"mean_effect": float(plac.mean()), "range95": [float(lo), float(hi)],
                                  "passed": bool(abs(plac.mean()) < 3 * se and not (lo <= est <= hi)),
                                  "expectation": "placebo effects near 0; original estimate outside their range"},
            "random_common_cause": {"mean_estimate": float(rcc.mean()), "max_abs_change": float(np.max(np.abs(rcc - est))),
                                    "passed": bool(np.max(np.abs(rcc - est)) < se),
                                    "expectation": "adding an independent random covariate leaves the estimate unchanged"},
            "data_subset": {"mean_estimate": float(subs.mean()), "std": float(subs.std()),
                            "passed": bool(abs(subs.mean() - est) < 2 * se),
                            "expectation": "estimates on random subsets agree with the full-data estimate"},
        }
        out = Out({"estimate": est, "standard_error": se, "estimator": p.estimator, "tests": tests,
                   "all_passed": all(t["passed"] for t in tests.values())})
        for k, t in tests.items():
            out.check(k, t["passed"], t, severity="warning")
        out.warnings.append("Passing refutation tests does not prove the absence of unmeasured confounding.")
        return _notes(out, "estimation", ["same assumptions as the refuted estimator"],
                      ["refutations cannot detect confounding by unmeasured variables"])

    @algorithm("sensitivity_unmeasured_confounding", inputs=SensitivityInputs,
               capabilities=["sensitivity_analysis", "e_value", "omitted_variable_bias"],
               backend="closed-form E-value (VanderWeele-Ding) and robustness value (Cinelli-Hazlett)",
               complexity="O(1)",
               assumptions=["E-value: risk-ratio scale conversions (approximate for OR/HR/SMD)",
                            "Robustness value: linear outcome regression"])
    def sensitivity_unmeasured_confounding(self, p: SensitivityInputs, ctx) -> Out:
        """How strong would unmeasured confounding have to be to explain away the estimate?"""
        out: dict[str, Any] = {}

        def to_rr(x):
            if p.scale == "risk_ratio":
                return x
            if p.scale in ("odds_ratio", "hazard_ratio"):
                return x if p.rare_outcome else (np.sqrt(x) if p.scale == "odds_ratio" else
                                                 (1 - 0.5 ** np.sqrt(x)) / (1 - 0.5 ** np.sqrt(1 / x)))
            return float(np.exp(0.91 * x))

        def evalue(rr):
            rr = 1 / rr if rr < 1 else rr
            return float(rr + np.sqrt(rr * (rr - 1)))

        if p.estimate is not None:
            if p.scale != "smd" and p.estimate <= 0:
                raise InputValidationError("ratio estimates must be > 0")
            rr = to_rr(p.estimate)
            out["rr_approximation"] = float(rr)
            out["e_value_point"] = evalue(rr)
            if p.ci_lower is not None and p.ci_upper is not None:
                lo, hi = to_rr(p.ci_lower), to_rr(p.ci_upper)
                out["e_value_ci"] = 1.0 if lo <= 1 <= hi else evalue(lo if rr > 1 else hi)
            out["e_value_interpretation"] = ("Minimum strength of association (risk-ratio scale) that an unmeasured "
                                             "confounder would need with both treatment and outcome, beyond measured "
                                             "covariates, to fully explain away the estimate.")
        if p.t_statistic is not None:
            if p.dof is None:
                raise InputValidationError("dof is required with t_statistic")
            f = p.q * abs(p.t_statistic) / np.sqrt(p.dof)
            rv = 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)
            out.update({"robustness_value": float(rv), "partial_r2_treatment_outcome": float(p.t_statistic**2 / (p.t_statistic**2 + p.dof)),
                        "robustness_value_interpretation": (f"Confounders explaining {100 * rv:.1f}% of the residual variance "
                                                            f"of both treatment and outcome would reduce the estimate by "
                                                            f"{100 * p.q:.0f}%.")})
        if not out:
            raise InputValidationError("give an estimate (E-value) and/or t_statistic + dof (robustness value)")
        o = Out(out)
        return _notes(o, "estimation", ["the sensitivity model's parametrisation of confounding"],
                      ["a large E-value / RV makes confounding explanations less plausible, not impossible"])
