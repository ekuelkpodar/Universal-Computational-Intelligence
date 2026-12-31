"""Engine 12 — Decision Engine: multi-criteria ranking, AHP, decision trees, decisions under risk and
uncertainty, MDP/POMDP, scenario analysis, cost-benefit analysis and decision sensitivity.

Every recommendation is returned with an explicit decision frame (objectives, constraints,
assumptions and trade-offs): the engine supports decisions, it does not make value judgements.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import ConfigDict, Field, model_validator
from scipy import optimize

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, Spec
from ucip.engines._shared import as_array

# Saaty random consistency index (n = 1..15)
SAATY_RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
            11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59}


def _names(given: list[str] | None, n: int, kind: str, prefix: str, start: int = 0) -> list[str]:
    """User labels for n items (checked to be exactly n), or generated ones."""
    if given is None:
        return [f"{prefix}{i + start}" for i in range(n)]
    if len(given) != n:
        raise InputValidationError(f"{kind} has {len(given)} names for {n} {kind}")
    return list(given)


def _frame(objectives: list[str], constraints: list[str], assumptions: list[str], tradeoffs: list[str]) -> dict[str, Any]:
    return {"objectives": objectives, "constraints": constraints, "assumptions": assumptions, "tradeoffs": tradeoffs,
            "note": "Decision support only: the recommendation is conditional on the stated objectives, weights and "
                    "assumptions; stakeholders remain responsible for value judgements."}


# --------------------------------------------------------------------------- MCDA core


def _check_matrix(matrix, weights, types):
    X = as_array(matrix, "matrix", 2)
    m, n = X.shape
    w = as_array(weights, "weights", 1) if weights is not None else np.full(n, 1.0 / n)
    if len(w) != n or np.any(w < 0) or w.sum() <= 0:
        raise InputValidationError("weights must be non-negative, one per criterion, with positive sum")
    w = w / w.sum()
    t = np.array([1 if s in ("benefit", 1, "max") else -1 if s in ("cost", -1, "min") else 0 for s in types]) \
        if types is not None else np.ones(n, int)
    if len(t) != n or np.any(t == 0):
        raise InputValidationError("criteria_types: one of 'benefit'/'cost' per criterion")
    if m < 2:
        raise InputValidationError("need at least 2 alternatives")
    return X, w, t


def weighted_sum_scores(X, w, t):
    lo, hi = X.min(0), X.max(0)
    rng = np.where(hi > lo, hi - lo, 1.0)
    N = np.where(t > 0, (X - lo) / rng, (hi - X) / rng)
    return N @ w


def topsis_scores(X, w, t):
    norm = np.sqrt((X**2).sum(0))
    if np.any(norm == 0):
        raise InputValidationError("TOPSIS: a criterion column is all zeros")
    V = X / norm * w
    best = np.where(t > 0, V.max(0), V.min(0))
    worst = np.where(t > 0, V.min(0), V.max(0))
    dp = np.sqrt(((V - best) ** 2).sum(1))
    dm = np.sqrt(((V - worst) ** 2).sum(1))
    return dm / (dp + dm), dp, dm


def vikor(X, w, t, v=0.5):
    fstar = np.where(t > 0, X.max(0), X.min(0))
    fminus = np.where(t > 0, X.min(0), X.max(0))
    den = np.where(fstar != fminus, fstar - fminus, 1.0)
    D = w * (fstar - X) / den
    S, R = D.sum(1), D.max(1)
    sS = (S.max() - S.min()) or 1.0
    sR = (R.max() - R.min()) or 1.0
    Q = v * (S - S.min()) / sS + (1 - v) * (R - R.min()) / sR
    return S, R, Q


def promethee_ii(X, w, t, pref: str = "usual", p_thr=None, q_thr=None):
    m, n = X.shape
    D = (X[:, None, :] - X[None, :, :]) * t  # d_j(a, b), oriented so larger is better
    if pref == "usual":
        P = (D > 0).astype(float)
    else:
        p_ = np.asarray(p_thr if p_thr is not None else np.ptp(X, 0), float)
        q_ = np.asarray(q_thr if q_thr is not None else np.zeros(n), float)
        P = np.clip((D - q_) / np.where(p_ - q_ > 0, p_ - q_, 1.0), 0, 1)
    pi = (P * w).sum(2)
    phi_plus = pi.sum(1) / (m - 1)
    phi_minus = pi.sum(0) / (m - 1)
    return phi_plus - phi_minus, phi_plus, phi_minus


def _score(method, X, w, t):
    if method == "weighted_sum":
        return weighted_sum_scores(X, w, t)
    if method == "topsis":
        return topsis_scores(X, w, t)[0]
    if method == "vikor":
        return 1.0 - vikor(X, w, t)[2]
    return promethee_ii(X, w, t)[0]


def _ranks(scores):  # 1 = best (higher score)
    order = np.argsort(-scores, kind="stable")
    r = np.empty(len(scores), int)
    r[order] = np.arange(1, len(scores) + 1)
    return r


# --------------------------------------------------------------------------- inputs


class MCDAInputs(Inputs):
    matrix: list[list[float]] = Field(..., min_length=2, max_length=5000, description="alternatives x criteria")
    weights: list[float] | None = None
    criteria_types: list[Literal["benefit", "cost"]] | None = Field(None, description="default: all benefit")
    alternatives: list[str] | None = None
    criteria: list[str] | None = None
    method: Literal["weighted_sum", "topsis", "vikor", "promethee_ii"] = "topsis"
    vikor_v: float = Field(0.5, ge=0, le=1)
    promethee_preference: Literal["usual", "linear"] = "usual"
    constraints: list[str] = Field([], description="decision constraints recorded in the decision frame")


class AHPInputs(Inputs):
    criteria_matrix: list[list[float]] = Field(..., min_length=1, max_length=15, description="reciprocal pairwise matrix")
    criteria: list[str] | None = None
    alternative_matrices: list[list[list[float]]] | None = Field(None, description="one pairwise matrix per criterion")
    alternatives: list[str] | None = None
    method: Literal["eigenvector", "geometric_mean"] = "eigenvector"
    cr_threshold: float = Field(0.10, gt=0, le=1)


class TreeInputs(Inputs):
    tree: dict[str, Any] = Field(..., description="node: {type: decision|chance|terminal, name?, value?, "
                                 "children: [{label, payoff?, probability? (chance), node}]}")
    risk_attitude: Literal["neutral", "exponential"] = "neutral"
    risk_tolerance: float = Field(1000.0, gt=0, description="R in u(x) = 1 - exp(-x/R) (risk-averse)")
    objective: Literal["maximize", "minimize"] = "maximize"


class UncertaintyInputs(Inputs):
    payoffs: list[list[float]] = Field(..., min_length=1, max_length=1000, description="actions x states (higher is better)")
    actions: list[str] | None = None
    states: list[str] | None = None
    hurwicz_alpha: float = Field(0.5, ge=0, le=1, description="weight of the best outcome")
    probabilities: list[float] | None = Field(None, description="optional state probabilities for expected value")


class RiskInputs(Inputs):
    outcomes: dict[str, list[float]] = Field(..., min_length=1, max_length=200, description="action -> outcome samples or support")
    probabilities: dict[str, list[float]] | None = Field(None, description="action -> probabilities (discrete); else equal")
    alpha: float = Field(0.95, gt=0.5, lt=1, description="VaR/CVaR confidence level (losses = -outcome)")
    risk_tolerance: float = Field(1000.0, gt=0, description="exponential utility tolerance R")
    criterion: Literal["expected_value", "cvar", "certainty_equivalent", "mean_cvar"] = "certainty_equivalent"
    lambda_risk: float = Field(0.5, ge=0, le=1, description="mean_cvar weight on CVaR")


class MDPInputs(Inputs):
    transitions: list[list[list[float]]] = Field(..., description="P[a][s][s'] row-stochastic")
    rewards: list[list[float]] = Field(..., description="R[a][s] expected immediate reward")
    gamma: float = Field(0.95, ge=0, lt=1)
    states: list[str] | None = None
    actions: list[str] | None = None
    method: Literal["value_iteration", "policy_iteration", "both"] = "both"
    tol: float = Field(1e-10, gt=0)
    max_iter: int = Field(100_000, ge=1, le=1_000_000)


class POMDPInputs(Inputs):
    transitions: list[list[list[float]]] = Field(..., description="T[a][s][s']")
    observations: list[list[list[float]]] = Field(..., description="O[a][s'][z] = P(z | s', a)")
    rewards: list[list[float]] = Field(..., description="R[a][s]")
    gamma: float = Field(0.95, ge=0, lt=1)
    initial_belief: list[float] | None = None
    action_observation_sequence: list[tuple[int, int]] = Field([], max_length=1000, description="[[a, z], ...] for belief tracking")
    method: Literal["pbvi", "qmdp"] = "pbvi"
    belief_resolution: int = Field(10, ge=1, le=50, description="PBVI simplex grid resolution")
    horizon: int = Field(200, ge=1, le=2000, description="PBVI backups")
    query_beliefs: list[list[float]] = Field([], max_length=200)
    states: list[str] | None = None
    actions: list[str] | None = None

    @model_validator(mode="after")
    def _size(self):
        if not self.transitions or not self.transitions[0]:
            raise ValueError("transitions must be a non-empty A x S x S array")
        if len(self.transitions[0]) > 8:
            raise ValueError("POMDP solver restricted to <= 8 states (tiny problems)")
        return self


class Scenario(Spec):
    model_config = ConfigDict(extra="forbid")
    name: str
    probability: float | None = Field(None, ge=0, le=1)
    payoffs: dict[str, float] = Field(..., description="option -> payoff in this scenario")


class ScenarioInputs(Inputs):
    scenarios: list[Scenario] = Field(..., min_length=1, max_length=1000)
    loss_threshold: float = Field(0.0, description="payoff below which an outcome counts as a loss")
    regret_tolerance: float = Field(0.1, ge=0, description="satisficing: within this fraction of the scenario-best payoff")


class Intervention(Spec):
    model_config = ConfigDict(extra="forbid")
    name: str
    costs: list[float] = Field(..., max_length=500, description="cost per period, period 0 first")
    benefits: list[float] = Field(..., max_length=500)


class CBAInputs(Inputs):
    interventions: list[Intervention] = Field(..., min_length=1, max_length=500)
    discount_rate: float = Field(0.03, gt=-0.99, le=1)
    budget: float | None = Field(None, ge=0, description="optional budget on PV of costs: portfolio selection")
    sensitivity_rates: list[float] = Field([0.0, 0.03, 0.07, 0.10], max_length=20)
    rank_by: Literal["npv", "bcr"] = "npv"


class SensitivityInputs(Inputs):
    matrix: list[list[float]] = Field(..., min_length=2, max_length=2000)
    weights: list[float]
    criteria_types: list[Literal["benefit", "cost"]] | None = None
    alternatives: list[str] | None = None
    criteria: list[str] | None = None
    method: Literal["weighted_sum", "topsis", "vikor", "promethee_ii"] = "weighted_sum"
    delta: float = Field(0.2, gt=0, lt=1, description="relative one-at-a-time weight perturbation (tornado)")
    n_monte_carlo: int = Field(2000, ge=0, le=100_000)
    concentration: float = Field(50.0, gt=0, description="Dirichlet concentration around the weights")
    grid: int = Field(201, ge=11, le=5001)


# --------------------------------------------------------------------------- engine


class DecisionEngine(Engine):
    id = "decision"
    number = 12
    name = "Decision Engine"
    description = ("Decision analysis: multi-criteria ranking (weighted sum, TOPSIS, VIKOR, PROMETHEE II), AHP with "
                   "consistency ratio, decision trees with expected value / utility rollback, criteria under "
                   "uncertainty, risk measures (VaR, CVaR, exponential utility), MDP and small POMDP solvers, scenario "
                   "analysis, cost-benefit analysis (NPV, BCR, IRR, budgeted portfolios) and weight sensitivity "
                   "(tornado data, rank-reversal thresholds, rank acceptability).")
    subsystem = "decision-and-optimization"
    domains = ["policy", "public-health", "engineering", "business", "environment", "operations"]
    primary_packages = ["numpy", "scipy", "pymcdm"]
    optional_packages = ["pymdptoolbox", "pomdp-py"]
    data_modalities = ["tabular", "matrices", "trees"]
    assumptions = ["Criteria are preferentially independent for additive (weighted-sum) aggregation",
                   "Probabilities are given (subjective or frequentist) and outcomes are on a common scale",
                   "Decision outputs are conditional on the stated objectives and weights"]
    limitations = ["MCDA rankings depend on normalisation and weights; TOPSIS and VIKOR can show rank reversal when "
                   "alternatives are added or removed.",
                   "POMDP solvers are restricted to tiny problems (<= 8 states); PBVI and QMDP are approximations.",
                   "Decision-tree utilities support risk-neutral and exponential (constant absolute risk aversion) only."]
    planned = ["ELECTRE family", "fuzzy AHP", "multi-attribute utility elicitation", "value of information (EVPI/EVSI) "
               "for general trees", "large-scale POMDP (SARSOP) via pomdp-py"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Hand-computed TOPSIS example (closeness coefficients to 1e-6, cross-checked with pymcdm); AHP CR = 0 "
                 "for a perfectly consistent matrix; MDP value iteration equals policy iteration; tiger POMDP listens "
                 "at the uniform belief.")

    # ------------------------------------------------------------------ MCDA
    @algorithm("mcda_rank", inputs=MCDAInputs, capabilities=["multi_criteria_decision_analysis", "ranking"],
               backend="numpy (weighted sum, TOPSIS, VIKOR, PROMETHEE II); TOPSIS cross-checked with pymcdm",
               complexity="O(m n) (O(m^2 n) PROMETHEE)",
               assumptions=["Criteria weights reflect stakeholder preferences", "Compensatory aggregation "
                            "(a weak criterion can be offset by strong ones), except partially in VIKOR"])
    def mcda_rank(self, p: MCDAInputs, ctx) -> Out:
        """Rank alternatives on a decision matrix."""
        X, w, t = _check_matrix(p.matrix, p.weights, p.criteria_types)
        m, n = X.shape
        alts = p.alternatives or [f"A{i + 1}" for i in range(m)]
        crits = p.criteria or [f"C{j + 1}" for j in range(n)]
        if len(alts) != m or len(crits) != n:
            raise InputValidationError("alternatives/criteria names must match the matrix shape")
        details: dict[str, Any] = {}
        if p.method == "weighted_sum":
            scores = weighted_sum_scores(X, w, t)
            details["normalization"] = "min-max per criterion (cost criteria reversed)"
        elif p.method == "topsis":
            scores, dp, dm = topsis_scores(X, w, t)
            details.update({"distance_to_ideal": dp, "distance_to_anti_ideal": dm, "normalization": "vector"})
            try:
                from pymcdm import normalizations
                from pymcdm.methods import TOPSIS

                ref = TOPSIS(normalization_function=normalizations.vector_normalization)(X, w, t)
                details["pymcdm_cross_check_max_abs_diff"] = float(np.max(np.abs(ref - scores)))
            except ImportError:  # pragma: no cover
                details["pymcdm_cross_check_max_abs_diff"] = None
        elif p.method == "vikor":
            S, R, Q = vikor(X, w, t, p.vikor_v)
            scores = -Q
            order = np.argsort(Q)
            dq = 1.0 / (m - 1)
            adv = bool(Q[order[1]] - Q[order[0]] >= dq)
            stab = bool(np.argmin(S) == order[0] or np.argmin(R) == order[0])
            details.update({"S_group_utility": S, "R_individual_regret": R, "Q": Q,
                            "acceptable_advantage": adv, "acceptable_stability": stab,
                            "compromise_note": "Q is minimized; if a condition fails the compromise set contains "
                                               "several alternatives."})
        else:
            net, pp, pm = promethee_ii(X, w, t, p.promethee_preference)
            scores = net
            details.update({"phi_plus": pp, "phi_minus": pm, "preference_function": p.promethee_preference})
        ranks = _ranks(scores)
        best = alts[int(np.argmin(ranks))]
        out = Out({"method": p.method, "alternatives": alts, "scores": scores, "ranks": ranks,
                   "ranking": [alts[i] for i in np.argsort(ranks)], "recommended": best, "weights_normalized": w,
                   **details})
        if "pymcdm_cross_check_max_abs_diff" in details and details["pymcdm_cross_check_max_abs_diff"] is not None:
            out.check("pymcdm_agrees", details["pymcdm_cross_check_max_abs_diff"] < 1e-9, details["pymcdm_cross_check_max_abs_diff"])
        top2 = np.sort(scores)[::-1][:2]
        margin = float(top2[0] - top2[1])
        out.outputs["top_margin"] = margin
        out.outputs["decision_frame"] = _frame(
            [f"{'maximize' if tt > 0 else 'minimize'} {c} (weight {wi:.3f})" for c, tt, wi in zip(crits, t, w, strict=True)],
            p.constraints, ["weights and criteria directions as given", f"{p.method} aggregation and its normalisation"],
            [f"{crits[j]} vs {crits[k]}: the recommended option is not best on every criterion"
             for j in range(n) for k in range(j + 1, n)
             if np.argmax(X[:, j] * t[j]) != np.argmax(X[:, k] * t[k])][:10])
        if margin < 0.02 * max(abs(top2[0]), 1e-12):
            out.warnings.append("Top two alternatives are nearly tied; run weight_sensitivity before deciding.")
        out.visualizations.append(viz.bar(f"{p.method} scores", alts, np.asarray(scores).tolist(), "score"))
        return out

    # ------------------------------------------------------------------ AHP
    @algorithm("ahp", inputs=AHPInputs, capabilities=["analytic_hierarchy_process", "pairwise_comparison"],
               backend="numpy eigen-decomposition (Saaty) / geometric mean", complexity="O(n^3)",
               assumptions=["Pairwise judgments on Saaty's 1-9 ratio scale", "Matrices are reciprocal",
                            "CR < 0.10 is conventionally acceptable"])
    def ahp(self, p: AHPInputs, ctx) -> Out:
        """Priority vector, lambda_max, CI and CR (Saaty RI) for criteria and optional alternatives."""

        def analyze(M, label):
            A = as_array(M, label, 2)
            k = A.shape[0]
            if A.shape != (k, k) or np.any(A <= 0):
                raise InputValidationError(f"{label}: square positive matrix required")
            if not np.allclose(A * A.T, 1.0, atol=1e-6):
                raise InputValidationError(f"{label}: matrix must be reciprocal (a_ji = 1/a_ij)")
            if p.method == "eigenvector":
                vals, vecs = np.linalg.eig(A)
                i = int(np.argmax(vals.real))
                wv = np.abs(vecs[:, i].real)
                lam = float(vals[i].real)
            else:
                wv = np.exp(np.log(A).mean(1))
                wv_ = wv / wv.sum()
                lam = float(np.mean((A @ wv_) / wv_))
            wv = wv / wv.sum()
            ci = (lam - k) / (k - 1) if k > 2 else 0.0
            ri = SAATY_RI.get(k, 1.59)
            cr = ci / ri if ri > 0 else 0.0
            return wv, lam, max(ci, 0.0), max(cr, 0.0)

        wc, lam, ci, cr = analyze(p.criteria_matrix, "criteria_matrix")
        k = len(wc)
        crits = _names(p.criteria, k, "criteria", "C", 1)
        out = Out({"criteria": crits, "criteria_weights": wc, "lambda_max": lam, "consistency_index": ci,
                   "random_index": SAATY_RI.get(k, 1.59), "consistency_ratio": cr, "consistent": cr < p.cr_threshold,
                   "method": p.method})
        out.check("criteria_consistency", cr < p.cr_threshold, cr, severity="warning")
        if p.alternative_matrices:
            if len(p.alternative_matrices) != k:
                raise InputValidationError("one alternative matrix per criterion is required")
            local, crs = [], []
            for j, M in enumerate(p.alternative_matrices):
                wa, _, _, cra = analyze(M, f"alternative_matrices[{j}]")
                local.append(wa)
                crs.append(cra)
                out.check(f"alternative_consistency_{crits[j]}", cra < p.cr_threshold, cra, severity="warning")
            L = np.array(local).T  # alternatives x criteria
            if len({len(x) for x in local}) != 1:
                raise InputValidationError("all alternative matrices must have the same size")
            glob = L @ wc
            alts = _names(p.alternatives, L.shape[0], "alternatives", "A", 1)
            out.outputs.update({"alternatives": alts, "local_priorities": L, "alternative_consistency_ratios": crs,
                                "global_priorities": glob, "ranking": [alts[i] for i in np.argsort(-glob)],
                                "recommended": alts[int(np.argmax(glob))]})
            out.outputs["decision_frame"] = _frame([f"criterion {c} (weight {x:.3f})" for c, x in zip(crits, wc, strict=True)],
                                                   [], ["additive synthesis of local priorities (distributive mode)",
                                                        "judgments are ratio-scale"],
                                                   ["AHP synthesis can show rank reversal when alternatives are added"])
            out.visualizations.append(viz.bar("AHP global priorities", alts, glob.tolist(), "priority"))
        else:
            out.visualizations.append(viz.bar("AHP criteria weights", crits, wc.tolist(), "weight"))
        if cr >= p.cr_threshold:
            out.warnings.append(f"Consistency ratio {cr:.3f} >= {p.cr_threshold}: revise pairwise judgments.")
        return out

    # ------------------------------------------------------------------ decision trees
    @algorithm("decision_tree", inputs=TreeInputs, capabilities=["decision_trees", "expected_utility"],
               backend="recursive rollback (numpy)", complexity="O(nodes)",
               assumptions=["Chance-node probabilities sum to 1", "Payoffs are additive along a path",
                            "Expected utility maximization (von Neumann-Morgenstern)"])
    def decision_tree(self, p: TreeInputs, ctx) -> Out:
        """Roll back a decision tree (EV or exponential utility) to an optimal policy and risk profile."""
        sgn = 1.0 if p.objective == "maximize" else -1.0
        R = p.risk_tolerance
        u = (lambda x: x) if p.risk_attitude == "neutral" else (lambda x: 1.0 - np.exp(-x / R))
        uinv = (lambda v: v) if p.risk_attitude == "neutral" else (lambda v: -R * np.log(max(1.0 - v, 1e-300)))
        policy: dict[str, str] = {}
        count = [0]

        def roll(node, acc, path):
            count[0] += 1
            if count[0] > 100_000:
                raise InputValidationError("tree too large (> 100000 nodes)")
            if not isinstance(node, dict) or node.get("type") not in ("decision", "chance", "terminal"):
                raise InputValidationError(f"invalid node at {path}: needs type decision|chance|terminal")
            name = str(node.get("name", path))
            if node["type"] == "terminal":
                x = acc + float(node.get("value", 0.0))
                return u(sgn * x), [(1.0, x)], {}
            ch = node.get("children") or []
            if not ch:
                raise InputValidationError(f"node '{name}' has no children")
            res = []
            for i, c in enumerate(ch):
                lbl = str(c.get("label", i))
                eu, dist, pol = roll(c.get("node", {"type": "terminal", "value": 0.0}),
                                     acc + float(c.get("payoff", 0.0)), f"{path}/{lbl}")
                res.append((lbl, eu, dist, pol, c.get("probability")))
            if node["type"] == "chance":
                probs = np.array([r[4] if r[4] is not None else np.nan for r in res], float)
                if np.any(np.isnan(probs)) or np.any(probs < 0) or abs(probs.sum() - 1) > 1e-6:
                    raise InputValidationError(f"chance node '{name}': probabilities must be given and sum to 1")
                eu = float(sum(pr * r[1] for pr, r in zip(probs, res, strict=True)))
                dist = [(pr * q, x) for pr, r in zip(probs, res, strict=True) for q, x in r[2]]
                pol = {}
                for r in res:
                    pol.update(r[3])
                return eu, dist, pol
            j = int(np.argmax([r[1] for r in res]))
            pol = dict(res[j][3])
            pol[name] = res[j][0]
            policy_values = {r[0]: (sgn * uinv(r[1]) if p.risk_attitude == "exponential" else sgn * r[1]) for r in res}
            pol[f"{name}::values"] = policy_values  # type: ignore[assignment]
            return res[j][1], res[j][2], pol

        eu, dist, pol = roll(p.tree, 0.0, "root")
        values = {k[:-8]: v for k, v in pol.items() if k.endswith("::values")}
        policy = {k: v for k, v in pol.items() if not k.endswith("::values")}
        xs = np.array([x for _, x in dist])
        ps = np.array([q for q, _ in dist])
        ev = float(ps @ xs)
        ce = float(sgn * uinv(eu))
        out = Out({"optimal_policy": policy, "decision_values": values, "expected_value": ev,
                   "expected_utility": float(eu) if p.risk_attitude != "neutral" else None,
                   "certainty_equivalent": ce, "risk_premium": ev - ce if p.objective == "maximize" else ce - ev,
                   "risk_profile": [{"outcome": float(x), "probability": float(q)} for q, x in sorted(dist, key=lambda d: d[1])],
                   "probability_of_loss": float(ps[xs < 0].sum()), "risk_attitude": p.risk_attitude})
        out.check("risk_profile_sums_to_one", abs(ps.sum() - 1) < 1e-9, float(ps.sum()))
        out.outputs["decision_frame"] = _frame([f"{p.objective} expected {'utility' if p.risk_attitude != 'neutral' else 'value'}"],
                                               [], ["probabilities and payoffs as specified", f"risk attitude: {p.risk_attitude}"],
                                               ["higher expected value may come with higher probability of loss (see risk_profile)"])
        out.visualizations.append(viz.bar("Risk profile of optimal policy", [f"{x:g}" for _, x in sorted(dist, key=lambda d: d[1])],
                                          [q for q, _ in sorted(dist, key=lambda d: d[1])], "probability"))
        return out

    # ------------------------------------------------------------------ uncertainty criteria
    @algorithm("uncertainty_criteria", inputs=UncertaintyInputs,
               capabilities=["decision_under_uncertainty", "minimax_regret"],
               backend="numpy", complexity="O(actions * states)",
               assumptions=["Payoffs are known for each action/state pair; state probabilities unknown "
                            "(except for the optional expected-value column)"])
    def uncertainty_criteria(self, p: UncertaintyInputs, ctx) -> Out:
        """Maximin, maximax, Hurwicz, minimax regret, Laplace (and EV if probabilities given)."""
        P = as_array(p.payoffs, "payoffs", 2)
        a, s = P.shape
        acts = _names(p.actions, a, "actions", "a", 1)
        sts = _names(p.states, s, "states", "s", 1)
        regret = P.max(0) - P
        crit = {"maximin": P.min(1), "maximax": P.max(1),
                "hurwicz": p.hurwicz_alpha * P.max(1) + (1 - p.hurwicz_alpha) * P.min(1),
                "minimax_regret": -regret.max(1), "laplace": P.mean(1)}
        if p.probabilities is not None:
            pr = as_array(p.probabilities, "probabilities", 1)
            if len(pr) != s or abs(pr.sum() - 1) > 1e-6 or np.any(pr < 0):
                raise InputValidationError("probabilities must be one per state and sum to 1")
            crit["expected_value"] = P @ pr
        choice = {k: acts[int(np.argmax(v))] for k, v in crit.items()}
        out = Out({"actions": acts, "states": sts, "criterion_values": {k: v for k, v in crit.items()},
                   "max_regret": regret.max(1), "regret_matrix": regret, "recommended_by_criterion": choice,
                   "consensus": len(set(choice.values())) == 1})
        out.outputs["decision_frame"] = _frame(["choose an action without reliable state probabilities"], [],
                                               ["the state set is exhaustive", f"Hurwicz optimism alpha = {p.hurwicz_alpha}"],
                                               ["maximin protects the worst case at the cost of upside; maximax the reverse; "
                                                "minimax regret limits missed opportunity"])
        out.visualizations.append(viz.heatmap("Regret matrix", regret.tolist(), x=sts, y=acts, colorscale="Reds"))
        return out

    # ------------------------------------------------------------------ risk measures
    @algorithm("risk_sensitive", inputs=RiskInputs, capabilities=["risk_analysis", "cvar", "expected_utility"],
               backend="numpy", complexity="O(samples log samples)",
               assumptions=["Outcomes are gains (losses = -outcome)", "Exponential utility = constant absolute risk aversion"])
    def risk_sensitive(self, p: RiskInputs, ctx) -> Out:
        """Expected value, variance, VaR, CVaR (expected shortfall) and certainty equivalents per action."""
        rows = {}
        empty = [a for a, xs in p.outcomes.items() if len(xs) == 0]
        if empty:
            raise InputValidationError(f"actions with no outcomes: {empty}")
        for a, xs in p.outcomes.items():
            x = as_array(xs, f"outcomes[{a}]", 1)
            if p.probabilities and a in p.probabilities:
                q = as_array(p.probabilities[a], f"probabilities[{a}]", 1)
                if len(q) != len(x) or abs(q.sum() - 1) > 1e-6 or np.any(q < 0):
                    raise InputValidationError(f"probabilities for '{a}' must match outcomes and sum to 1")
            else:
                q = np.full(len(x), 1.0 / len(x))
            loss = -x
            o = np.argsort(loss)
            L, Q = loss[o], q[o]
            cum = np.cumsum(Q)
            k = int(np.searchsorted(cum, p.alpha - 1e-12))
            var = float(L[min(k, len(L) - 1)])
            # Rockafellar-Uryasev CVaR = VaR + E[(L - VaR)^+]/(1 - alpha)
            cvar = float(var + (Q * np.maximum(L - var, 0)).sum() / (1 - p.alpha))
            ev = float(q @ x)
            eu = float(q @ (1 - np.exp(-x / p.risk_tolerance)))
            ce = float(-p.risk_tolerance * np.log(max(1 - eu, 1e-300)))
            rows[a] = {"expected_value": ev, "std": float(np.sqrt(q @ (x - ev) ** 2)), "VaR": var, "CVaR": cvar,
                       "certainty_equivalent": ce, "probability_of_loss": float(q[x < 0].sum())}
        key = {"expected_value": lambda r: r["expected_value"], "cvar": lambda r: -r["CVaR"],
               "certainty_equivalent": lambda r: r["certainty_equivalent"],
               "mean_cvar": lambda r: (1 - p.lambda_risk) * r["expected_value"] - p.lambda_risk * r["CVaR"]}[p.criterion]
        ranking = sorted(rows, key=lambda a: -key(rows[a]))
        out = Out({"measures": rows, "criterion": p.criterion, "alpha": p.alpha, "ranking": ranking,
                   "recommended": ranking[0],
                   "risk_neutral_choice": max(rows, key=lambda a: rows[a]["expected_value"]),
                   "loss_convention": "VaR/CVaR are reported as losses (positive = loss) at the alpha level."})
        out.outputs["decision_frame"] = _frame([f"optimize {p.criterion}"], [],
                                               ["outcome distributions are correctly specified", f"risk tolerance R = {p.risk_tolerance}"],
                                               ["expected value vs tail risk (CVaR)"])
        out.visualizations.append(viz.scatter("Mean vs CVaR", [rows[a]["CVaR"] for a in rows],
                                              [rows[a]["expected_value"] for a in rows], "actions", "CVaR (loss)", "expected value"))
        return out

    # ------------------------------------------------------------------ MDP
    @algorithm("mdp", inputs=MDPInputs, capabilities=["markov_decision_process", "dynamic_programming"],
               backend="numpy value iteration / exact policy iteration", complexity="O(A S^2) per sweep; O(S^3) per PI step",
               assumptions=["Markov property", "Stationary transitions and rewards", "Infinite horizon, discount gamma < 1"])
    def mdp(self, p: MDPInputs, ctx) -> Out:
        """Optimal stationary policy and value of a finite discounted MDP."""
        P = as_array(p.transitions, "transitions", 3)
        R = as_array(p.rewards, "rewards", 2)
        A, S, S2 = P.shape
        if S != S2 or R.shape != (A, S):
            raise InputValidationError("transitions must be A x S x S and rewards A x S")
        if S > 5000:
            raise InputValidationError("at most 5000 states")
        if np.any(P < -1e-12) or not np.allclose(P.sum(2), 1, atol=1e-8):
            raise InputValidationError("each transition row must be a probability distribution")
        sts = _names(p.states, S, "states", "s")
        acts = _names(p.actions, A, "actions", "a")
        out: dict[str, Any] = {}
        V_vi = pol_vi = V_pi = pol_pi = None
        if p.method in ("value_iteration", "both"):
            V = np.zeros(S)
            it = 0
            for it in range(1, p.max_iter + 1):  # noqa: B007
                Q = R + p.gamma * P @ V
                Vn = Q.max(0)
                diff = np.max(np.abs(Vn - V))
                V = Vn
                if diff < p.tol * (1 - p.gamma) / max(2 * p.gamma, 1e-12):
                    break
                if it % 1000 == 0:
                    ctx.check_cancelled()
            V_vi, pol_vi = V, Q.argmax(0)
            out["value_iteration"] = {"iterations": it, "values": V, "policy": [acts[a] for a in pol_vi]}
        if p.method in ("policy_iteration", "both"):
            pol = np.zeros(S, int)
            for k in range(1, 1001):  # noqa: B007
                Pp = P[pol, np.arange(S)]
                Rp = R[pol, np.arange(S)]
                V = np.linalg.solve(np.eye(S) - p.gamma * Pp, Rp)
                Q = R + p.gamma * P @ V
                newpol = np.where(Q[pol, np.arange(S)] >= Q.max(0) - 1e-12, pol, Q.argmax(0))
                if np.array_equal(newpol, pol):
                    break
                pol = newpol
            V_pi, pol_pi = V, pol
            out["policy_iteration"] = {"iterations": k, "values": V, "policy": [acts[a] for a in pol]}
        V, pol = (V_pi, pol_pi) if V_pi is not None else (V_vi, pol_vi)
        Q = R + p.gamma * P @ V
        out.update({"states": sts, "actions": acts, "optimal_values": V, "optimal_policy": {s: acts[a] for s, a in zip(sts, pol, strict=True)},
                    "Q": Q.T, "bellman_residual": float(np.max(np.abs(Q.max(0) - V)))})
        o = Out(out)
        o.check("bellman_optimality", out["bellman_residual"] < 1e-6, out["bellman_residual"])
        if V_vi is not None and V_pi is not None:
            o.check("vi_matches_pi", float(np.max(np.abs(V_vi - V_pi))) < 1e-6 * max(1, np.max(np.abs(V_pi))),
                    float(np.max(np.abs(V_vi - V_pi))))
        o.outputs["decision_frame"] = _frame([f"maximize expected discounted reward (gamma={p.gamma})"], [],
                                             ["Markov, stationary, fully observed state"],
                                             ["immediate vs future reward governed by gamma"])
        o.visualizations.append(viz.bar("Optimal state values", sts[:500], V[:500].tolist(), "V*"))
        return o

    # ------------------------------------------------------------------ POMDP
    @algorithm("pomdp", inputs=POMDPInputs, capabilities=["pomdp", "belief_update"],
               backend="numpy: Bayes belief filter + point-based value iteration (PBVI) or QMDP",
               complexity="O(H |B| A Z S^2 |Gamma|)",
               assumptions=["Tiny discrete POMDP", "PBVI over a fixed simplex grid is an approximation (lower bound)",
                            "QMDP assumes full observability after one step and ignores information-gathering value"])
    def pomdp(self, p: POMDPInputs, ctx) -> Out:
        """Belief tracking and approximate POMDP policy (APPROXIMATE: PBVI or QMDP)."""
        T = as_array(p.transitions, "transitions", 3)
        Obs = as_array(p.observations, "observations", 3)
        R = as_array(p.rewards, "rewards", 2)
        A, S, _ = T.shape
        Z = Obs.shape[2]
        if T.shape != (A, S, S) or Obs.shape[:2] != (A, S) or R.shape != (A, S):
            raise InputValidationError("shapes: T[A][S][S], Obs[A][S][Z], R[A][S]")
        if not np.allclose(T.sum(2), 1) or not np.allclose(Obs.sum(2), 1):
            raise InputValidationError("T and Obs rows must be probability distributions")
        b0 = as_array(p.initial_belief, "initial_belief", 1) if p.initial_belief else np.full(S, 1.0 / S)
        acts = _names(p.actions, A, "actions", "a")
        snames = _names(p.states, S, "states", "s")

        def update(b, a, z):
            bp = Obs[a, :, z] * (b @ T[a])
            nz = bp.sum()
            if nz <= 0:
                raise InputValidationError(f"observation {z} impossible after action {a} under current belief")
            return bp / nz, float(nz)

        track = [b0.tolist()]
        b = b0
        loglik = 0.0
        for a, z in p.action_observation_sequence:
            if not (0 <= a < A and 0 <= z < Z):
                raise InputValidationError("action/observation index out of range")
            b, pz = update(b, a, z)
            loglik += np.log(pz)
            track.append(b.tolist())
        # QMDP
        V = np.zeros(S)
        for _ in range(10_000):
            Qm = R + p.gamma * T @ V
            Vn = Qm.max(0)
            if np.max(np.abs(Vn - V)) < 1e-10:
                V = Vn
                break
            V = Vn
        Qm = R + p.gamma * T @ V  # A x S
        if p.method == "qmdp":
            def value(bb):
                q = Qm @ bb
                return float(q.max()), int(q.argmax())
            alphas, alpha_act = Qm, list(range(A))
        else:
            # simplex grid
            res = p.belief_resolution

            def comps(n, k):
                if k == 1:
                    yield (n,)
                    return
                for i in range(n + 1):
                    for rest in comps(n - i, k - 1):
                        yield (i, *rest)

            B = np.array(list(comps(res, S)), float) / res
            if len(B) > 5000:
                raise InputValidationError("belief grid too large; lower belief_resolution")
            B = np.vstack([B, b0[None, :]])
            Gam = np.full((1, S), R.min() / (1 - p.gamma))
            Gact = [0]
            # precompute T Obs products: M[a, z] = T[a] * Obs[a, :, z]  (S x S')
            M = T[:, None, :, :] * np.transpose(Obs, (0, 2, 1))[:, :, None, :]
            for h in range(p.horizon):
                if h % 20 == 0:
                    ctx.check_cancelled()
                    ctx.progress(h / p.horizon, "PBVI backups")
                G = p.gamma * np.einsum("azsk,gk->azgs", M, Gam)  # g_{a,z}^alpha(s)
                newG, newA = [], []
                for bb in B:
                    best_v, best_alpha, best_a = -np.inf, None, 0
                    for a in range(A):
                        vals = G[a] @ bb  # Z x |Gam|
                        idx = vals.argmax(1)
                        alpha = R[a] + G[a][np.arange(Z), idx].sum(0)
                        v = alpha @ bb
                        if v > best_v:
                            best_v, best_alpha, best_a = v, alpha, a
                    newG.append(best_alpha)
                    newA.append(best_a)
                newG = np.array(newG)
                _, uq = np.unique(np.round(newG, 9), axis=0, return_index=True)
                Gn, An = newG[uq], [newA[i] for i in uq]
                conv = Gn.shape == Gam.shape and np.max(np.abs(np.sort(Gn, 0) - np.sort(Gam, 0))) < 1e-8
                Gam, Gact = Gn, An
                if conv:
                    break
            alphas, alpha_act = Gam, Gact

            def value(bb):
                v = alphas @ bb
                i = int(v.argmax())
                return float(v[i]), int(alpha_act[i])
        qb = [as_array(q, "query_belief", 1) for q in p.query_beliefs] or [b0, b]
        queries = []
        for q in qb:
            if len(q) != S or abs(q.sum() - 1) > 1e-6:
                raise InputValidationError("query beliefs must be distributions over states")
            v, a = value(q)
            queries.append({"belief": q.tolist(), "belief_by_state": dict(zip(snames, q.tolist(), strict=True)),
                            "value_estimate": v, "action": acts[a]})
        out = Out({"method": p.method, "solution_quality": "approximate", "belief_trajectory": track,
                   "final_belief": b.tolist(), "states": snames,
                   "final_belief_by_state": dict(zip(snames, b.tolist(), strict=True)),
                   "most_likely_state": snames[int(np.argmax(b))], "observation_log_likelihood": loglik,
                   "policy_at_queries": queries, "n_alpha_vectors": int(len(alphas)),
                   "qmdp_upper_bound_values": [float((Qm @ np.asarray(q["belief"])).max()) for q in queries],
                   "approximation_note": ("PBVI value is a lower bound on the optimal value at grid beliefs; QMDP is an "
                                          "upper bound that ignores information gathering. Neither is exact.")})
        out.check("beliefs_normalized", all(abs(sum(t) - 1) < 1e-9 for t in track), None)
        out.outputs["decision_frame"] = _frame(["maximize expected discounted reward under partial observability"], [],
                                               ["known T, Obs, R models", "discrete states/observations"],
                                               ["information gathering vs immediate reward"])
        return out

    # ------------------------------------------------------------------ scenarios
    @algorithm("scenario_analysis", inputs=ScenarioInputs, capabilities=["scenario_analysis", "robust_decision_making"],
               backend="numpy", complexity="O(options * scenarios)",
               assumptions=["Scenarios span the plausible futures of interest; probabilities (if any) are subjective"])
    def scenario_analysis(self, p: ScenarioInputs, ctx) -> Out:
        """Compare options across scenarios: expected, worst case, regret, robustness (satisficing) and loss probability."""
        opts = sorted({o for s in p.scenarios for o in s.payoffs})
        for s in p.scenarios:
            if set(s.payoffs) != set(opts):
                raise InputValidationError(f"scenario '{s.name}' must give a payoff for every option {opts}")
        P = np.array([[s.payoffs[o] for s in p.scenarios] for o in opts])
        probs = np.array([s.probability for s in p.scenarios], dtype=object)
        if all(x is None for x in probs):
            pr = np.full(len(p.scenarios), 1.0 / len(p.scenarios))
            prob_note = "equal scenario weights (no probabilities given)"
        elif any(x is None for x in probs):
            raise InputValidationError("give probabilities for all scenarios or none")
        else:
            pr = probs.astype(float)
            if abs(pr.sum() - 1) > 1e-6:
                raise InputValidationError("scenario probabilities must sum to 1")
            prob_note = "user-supplied scenario probabilities"
        best_s = P.max(0)
        regret = best_s - P
        within = P >= best_s - p.regret_tolerance * np.abs(best_s)
        rows = {o: {"expected": float(P[i] @ pr), "worst": float(P[i].min()), "best": float(P[i].max()),
                    "std": float(np.sqrt(pr @ (P[i] - P[i] @ pr) ** 2)), "max_regret": float(regret[i].max()),
                    "probability_of_loss": float(pr[P[i] < p.loss_threshold].sum()),
                    "robustness_satisficing": float(pr[within[i]].sum())} for i, o in enumerate(opts)}
        recs = {"expected": max(opts, key=lambda o: rows[o]["expected"]),
                "worst_case": max(opts, key=lambda o: rows[o]["worst"]),
                "minimax_regret": min(opts, key=lambda o: rows[o]["max_regret"]),
                "most_robust": max(opts, key=lambda o: rows[o]["robustness_satisficing"])}
        out = Out({"options": opts, "scenarios": [s.name for s in p.scenarios], "summary": rows,
                   "recommended_by_rule": recs, "weighting": prob_note, "regret_matrix": regret})
        out.outputs["decision_frame"] = _frame(["perform acceptably across scenarios"], [f"loss threshold {p.loss_threshold}"],
                                               [prob_note, "scenario list is plausible but not exhaustive"],
                                               ["expected performance vs worst-case protection vs regret"])
        out.visualizations.append(viz.heatmap("Payoff by option and scenario", P.tolist(), x=[s.name for s in p.scenarios], y=opts))
        return out

    # ------------------------------------------------------------------ cost-benefit
    @algorithm("cost_benefit", inputs=CBAInputs, capabilities=["cost_benefit_analysis", "intervention_ranking"],
               backend="numpy + scipy (brentq IRR, milp portfolio)", complexity="O(k T); MILP for budgets",
               assumptions=["Constant discount rate (exponential discounting)", "Costs and benefits are monetized "
                            "and additive", "Interventions are independent (no interactions) in portfolio selection"])
    def cost_benefit(self, p: CBAInputs, ctx) -> Out:
        """NPV, BCR, IRR, payback; ranking; budget-constrained portfolio; discount-rate sensitivity."""
        r = p.discount_rate

        def pv(xs, rate):
            xs = np.asarray(xs, float)
            return float((xs / (1 + rate) ** np.arange(len(xs))).sum())

        rows = []
        for iv in p.interventions:
            T = max(len(iv.costs), len(iv.benefits))
            c = np.zeros(T)
            b = np.zeros(T)
            c[: len(iv.costs)] = iv.costs
            b[: len(iv.benefits)] = iv.benefits
            net = b - c
            pvc, pvb = pv(c, r), pv(b, r)
            irr = None
            f = lambda rate, net=net: pv(net, rate)  # noqa: E731
            try:
                if f(-0.99) * f(10.0) < 0:
                    irr = float(optimize.brentq(f, -0.99, 10.0))
            except (ValueError, RuntimeError):
                irr = None
            cum = np.cumsum(net)
            dcum = np.cumsum(net / (1 + r) ** np.arange(T))
            rows.append({"name": iv.name, "pv_costs": pvc, "pv_benefits": pvb, "npv": pvb - pvc,
                         "bcr": pvb / pvc if pvc > 0 else None, "irr": irr,
                         "payback_period": int(np.argmax(cum >= 0)) if np.any(cum >= 0) else None,
                         "discounted_payback_period": int(np.argmax(dcum >= 0)) if np.any(dcum >= 0) else None,
                         "npv_by_rate": {str(q): pv(net, q) for q in p.sensitivity_rates}})
        key = (lambda x: x["npv"]) if p.rank_by == "npv" else (lambda x: x["bcr"] if x["bcr"] is not None else np.inf)
        ranking = [x["name"] for x in sorted(rows, key=lambda x: -key(x))]
        out = Out({"discount_rate": r, "interventions": rows, "ranking": ranking,
                   "worthwhile": [x["name"] for x in rows if x["npv"] > 0]})
        if p.budget is not None:
            npv = np.array([x["npv"] for x in rows])
            cost = np.array([x["pv_costs"] for x in rows])
            res = optimize.milp(-npv, integrality=np.ones(len(rows)), bounds=optimize.Bounds(0, 1),
                                constraints=[optimize.LinearConstraint(cost[None, :], -np.inf, p.budget)])
            sel = [rows[i]["name"] for i in range(len(rows)) if res.x is not None and res.x[i] > 0.5]
            out.outputs["portfolio"] = {"selected": sel, "total_npv": float(-res.fun) if res.x is not None else None,
                                        "total_pv_cost": float(cost[[res.x[i] > 0.5 for i in range(len(rows))]].sum()) if res.x is not None else None,
                                        "budget": p.budget, "status": "optimal" if res.status == 0 else str(res.message)}
        rank_by_rate = {str(q): max(rows, key=lambda x, q=q: x["npv_by_rate"][str(q)])["name"] for q in p.sensitivity_rates}
        out.outputs["best_by_discount_rate"] = rank_by_rate
        out.outputs["ranking_stable_across_rates"] = len(set(rank_by_rate.values())) == 1
        out.outputs["decision_frame"] = _frame([f"maximize {p.rank_by.upper()}"],
                                               [f"budget {p.budget}"] if p.budget is not None else [],
                                               [f"discount rate {r}", "all relevant effects monetized"],
                                               ["NPV favours scale, BCR favours efficiency; rankings can differ",
                                                "higher discount rates penalize long-term benefits"])
        out.visualizations.append(viz.bar("Net present value", [x["name"] for x in rows], [x["npv"] for x in rows], "NPV"))
        return out

    # ------------------------------------------------------------------ sensitivity
    @algorithm("weight_sensitivity", inputs=SensitivityInputs, capabilities=["decision_sensitivity", "rank_reversal_analysis",
               "tornado_analysis"], backend="numpy (one-at-a-time perturbation, weight scans, Dirichlet Monte Carlo)",
               deterministic=False, complexity="O(n * grid * cost(method) + n_mc * cost(method))",
               assumptions=["When one weight changes the others are rescaled proportionally"])
    def weight_sensitivity(self, p: SensitivityInputs, ctx) -> Out:
        """Tornado data, rank-reversal weight thresholds and rank acceptability indices."""
        X, w, t = _check_matrix(p.matrix, p.weights, p.criteria_types)
        m, n = X.shape
        alts = _names(p.alternatives, m, "alternatives", "A", 1)
        crits = _names(p.criteria, n, "criteria", "C", 1)
        base = _score(p.method, X, w, t)
        top = int(np.argmax(base))

        def reweight(j, wj):
            rest = 1 - w[j]
            nw = w * ((1 - wj) / rest) if rest > 0 else np.full(n, (1 - wj) / max(n - 1, 1))
            nw[j] = wj
            return nw

        tornado = []
        for j in range(n):
            lo_w, hi_w = max(w[j] * (1 - p.delta), 0), min(w[j] * (1 + p.delta), 1)
            s_lo = _score(p.method, X, reweight(j, lo_w), t)
            s_hi = _score(p.method, X, reweight(j, hi_w), t)
            tornado.append({"criterion": crits[j], "weight_low": lo_w, "weight_high": hi_w,
                            "top_score_low": float(s_lo[top]), "top_score_high": float(s_hi[top]),
                            "swing": float(abs(s_hi[top] - s_lo[top])),
                            "top_changes": bool(np.argmax(s_lo) != top or np.argmax(s_hi) != top)})
        tornado.sort(key=lambda d: -d["swing"])
        thresholds = []
        grid = np.linspace(0, 1, p.grid)
        for j in range(n):
            ctx.check_cancelled()
            winners = np.array([np.argmax(_score(p.method, X, reweight(j, g), t)) for g in grid])
            changed = np.where(winners != top)[0]
            if len(changed):
                k = changed[np.argmin(np.abs(grid[changed] - w[j]))]
                thresholds.append({"criterion": crits[j], "current_weight": float(w[j]),
                                   "reversal_weight": float(grid[k]), "new_top": alts[int(winners[k])],
                                   "absolute_change": float(abs(grid[k] - w[j]))})
            else:
                thresholds.append({"criterion": crits[j], "current_weight": float(w[j]), "reversal_weight": None,
                                   "new_top": None, "absolute_change": None})
        rai = None
        if p.n_monte_carlo:
            rng = ctx.rng()
            W = rng.dirichlet(np.maximum(w * p.concentration, 1e-3), p.n_monte_carlo)
            counts = np.zeros((m, m))
            for i, ww in enumerate(W):
                if i % 500 == 0:
                    ctx.check_cancelled()
                rk = _ranks(_score(p.method, X, ww, t))
                counts[np.arange(m), rk - 1] += 1
            rai = counts / p.n_monte_carlo
        crit_min = [d for d in thresholds if d["absolute_change"] is not None]
        most_sensitive = min(crit_min, key=lambda d: d["absolute_change"]) if crit_min else None
        out = Out({"method": p.method, "base_scores": base, "base_top": alts[top], "tornado": tornado,
                   "rank_reversal_thresholds": thresholds, "most_sensitive_criterion": most_sensitive,
                   "rank_acceptability": rai, "first_rank_acceptability": None if rai is None else
                   {a: float(rai[i, 0]) for i, a in enumerate(alts)}, "alternatives": alts})
        out.visualizations.append(viz.bar("Tornado: swing of top alternative score", [d["criterion"] for d in tornado],
                                          [d["swing"] for d in tornado], "score swing"))
        if rai is not None:
            out.visualizations.append(viz.heatmap("Rank acceptability", rai.tolist(), x=[f"rank {k + 1}" for k in range(m)], y=alts,
                                                  colorscale="Viridis"))
        return out
