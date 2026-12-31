"""Engine 35 — Sensitivity Analysis Engine: Sobol (Saltelli), Morris elementary effects, FAST and local
derivative-based sensitivity for safe-expression models or models defined by another UCIP engine
algorithm."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from pydantic import ConfigDict, Field, model_validator

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate

MAX_EXPR_EVALS = 20_000
MAX_ENGINE_EVALS = 2_000
FAST_REPLICATES = 2
FAST_SPREAD_TOL = 0.01  # replicate disagreement above which FAST indices are flagged (see docs/EXTERNAL_VALIDATION.md)


class EngineModel(Spec):
    """A model evaluated by running another registered UCIP engine algorithm once per sample."""

    model_config = ConfigDict(extra="forbid")
    engine_id: str
    algorithm_id: str
    inputs: dict[str, Any] = Field({}, description="base inputs; sampled parameters are written into them")
    parameter_paths: dict[str, str] = Field({}, description="parameter -> dot path inside inputs (default: top-level key "
                                            "named like the parameter), e.g. {'k': 'parameters.k'}")
    output_path: str = Field(..., description="dot path into the result outputs to a scalar, e.g. 'value' or 'y.x.-1'")


_DEPENDENCE_FIELDS = frozenset({"correlation", "correlations", "correlation_matrix", "covariance", "cov", "copula",
                                "dependence", "rank_correlation"})
_DISTRIBUTION_FIELDS = frozenset({"distributions", "distribution", "dists", "marginals", "input_distributions"})


class _ModelInputs(Inputs):
    parameters: dict[str, tuple[float, float]] = Field(..., description="parameter -> [lower, upper] (uniform)")
    expression: str | None = Field(None, description="model output as a safe expression of the parameters")
    engine_model: EngineModel | None = None

    @model_validator(mode="before")
    @classmethod
    def _unsupported_input_models(cls, data):
        # Say plainly what is not supported, instead of a generic "extra inputs are not permitted".
        if isinstance(data, dict):
            dep = sorted(k for k in data if k in _DEPENDENCE_FIELDS)
            dist = sorted(k for k in data if k in _DISTRIBUTION_FIELDS)
            if dep or dist:
                raise ValueError(
                    f"unsupported input model ({', '.join(dep + dist)}): these indices assume independent inputs, "
                    "uniform over 'parameters' bounds. Dependent inputs (correlation, copula) and non-uniform "
                    "marginals are not supported here: with dependence, Sobol, Morris and FAST indices lose their "
                    "variance-decomposition meaning. For a non-uniform but independent input, reparameterise: use "
                    "a uniform parameter u in [0, 1] and write its quantile function into the expression. To "
                    "propagate dependent or non-uniform inputs (without indices), use "
                    "uncertainty.monte_carlo_propagation.")
        return data

    @model_validator(mode="after")
    def _one_model(self):
        if (self.expression is None) == (self.engine_model is None):
            raise ValueError("give exactly one of 'expression' or 'engine_model'")
        if not 1 <= len(self.parameters) <= 50:
            raise ValueError("between 1 and 50 parameters")
        for k, (lo, hi) in self.parameters.items():
            if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                raise ValueError(f"invalid bounds for '{k}'")
        return self


class SobolInputs(_ModelInputs):
    n_base: int = Field(1024, ge=16, le=65536, description="Saltelli base sample size N (power of 2 recommended)")
    second_order: bool = True
    num_resamples: int = Field(200, ge=10, le=5000)
    conf_level: float = Field(0.95, gt=0.5, lt=1)


class MorrisInputs(_ModelInputs):
    n_trajectories: int = Field(50, ge=4, le=2000)
    num_levels: int = Field(4, ge=2, le=20)
    conf_level: float = Field(0.95, gt=0.5, lt=1)


class FASTInputs(_ModelInputs):
    n_samples: int = Field(1000, ge=65, le=100_000)
    M: int = Field(4, ge=1, le=10, description="interference factor")
    conf_level: float = Field(0.95, gt=0.5, lt=1, description="ignored: FAST reports the spread of two replicates, not a "
                              "bootstrap interval; kept so that existing requests still validate")


class LocalInputs(_ModelInputs):
    nominal: dict[str, float] | None = Field(None, description="evaluation point (default: centre of bounds)")
    relative_step: float = Field(1e-4, gt=0, le=0.1)


def _set_path(obj: Any, path: str, value: float) -> None:
    keys = path.split(".")
    cur = obj
    for k in keys[:-1]:
        if isinstance(cur, list):
            cur = cur[int(k)]
        else:
            if k not in cur:
                cur[k] = {}
            cur = cur[k]
    last = keys[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def _get_path(obj: Any, path: str) -> Any:
    cur = obj
    for k in path.split("."):
        try:
            cur = cur[int(k)] if isinstance(cur, list) else cur[k]
        except (KeyError, IndexError, ValueError, TypeError):
            raise InputValidationError(f"output_path '{path}' not found in engine outputs (failed at '{k}')") from None
    return cur


def _evaluator(p: _ModelInputs, ctx, self_id: str) -> tuple[Callable[[np.ndarray], np.ndarray], int, str]:
    names = list(p.parameters)
    if p.expression is not None:
        fn = compile_numeric(parse_expression(p.expression, names), names)

        def f(X: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                y = np.broadcast_to(fn(*X.T), (X.shape[0],)).astype(float)
            if not np.all(np.isfinite(y)):
                raise InputValidationError("model produced non-finite outputs inside the parameter bounds")
            return y

        return f, MAX_EXPR_EVALS, "expression"

    from ucip.core.registry import get_registry
    from ucip.core.schemas import EngineRequest, ExecutionStatus

    m = p.engine_model
    if m.engine_id == self_id:
        raise InputValidationError("recursive sensitivity analysis of the sensitivity engine is not allowed")
    engine = get_registry().get(m.engine_id)
    engine._algo(m.algorithm_id)  # raises AlgorithmNotFoundError early
    paths = {k: m.parameter_paths.get(k, k) for k in names}
    unknown = set(m.parameter_paths) - set(names)
    if unknown:
        raise InputValidationError(f"parameter_paths for unknown parameters {sorted(unknown)}")

    def f(X: np.ndarray) -> np.ndarray:
        y = np.empty(X.shape[0])
        for i, row in enumerate(X):
            if i % 10 == 0:
                ctx.check_cancelled()
                ctx.progress(i / X.shape[0], f"engine evaluations {i}/{X.shape[0]}")
            inp = copy.deepcopy(m.inputs)
            for k, v in zip(names, row, strict=True):
                _set_path(inp, paths[k], float(v))
            res = engine.execute(EngineRequest(engine_id=m.engine_id, algorithm_id=m.algorithm_id, inputs=inp, seed=ctx.seed))
            at = dict(zip(names, row.tolist(), strict=True))
            if res.status != ExecutionStatus.SUCCEEDED:
                raise InputValidationError(f"engine model failed at sample {i} ({at}): {res.errors}")
            if res.validation is not None and res.validation.state.value == "failed":
                bad = [c["name"] for c in res.validation.checks if not c["passed"] and c.get("severity") == "error"]
                raise InputValidationError(f"engine model's result failed its own validation at sample {i} ({at}): "
                                           f"{bad}; sensitivity indices would rest on an untrusted value")
            v = _get_path(res.outputs, m.output_path)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v):
                raise InputValidationError(f"output_path must reference a finite scalar, got {v!r:.80}")
            y[i] = float(v)
        return y

    return f, MAX_ENGINE_EVALS, f"engine {m.engine_id}.{m.algorithm_id}"


def _problem(p: _ModelInputs) -> dict:
    names = list(p.parameters)
    return {"num_vars": len(names), "names": names, "bounds": [list(p.parameters[k]) for k in names]}


def _rank(values: dict[str, float]) -> list[str]:
    return [k for k, _ in sorted(values.items(), key=lambda kv: -kv[1])]


class SensitivityAnalysisEngine(Engine):
    id = "sensitivity_analysis"
    number = 35
    name = "Sensitivity Analysis Engine"
    description = ("Global and local sensitivity analysis: variance-based Sobol indices (first, total, second order with "
                   "bootstrap confidence intervals), Morris elementary-effects screening, FAST, and derivative-based local "
                   "elasticities, for safe-expression models or for models defined by any other UCIP engine algorithm.")
    subsystem = "uncertainty-and-sensitivity"
    domains = ["engineering", "environmental-modelling", "epidemiology", "economics", "systems-biology", "climate"]
    primary_packages = ["SALib", "numpy"]
    optional_packages = ["openturns"]
    data_modalities = ["expressions", "engine-models", "parameter-ranges"]
    assumptions = ["Parameters are independent and uniformly distributed over the given bounds.",
                   "Variance-based indices assume the output has finite variance."]
    limitations = [f"At most {MAX_EXPR_EVALS} model evaluations for expressions and {MAX_ENGINE_EVALS} for engine models.",
                   "Only uniform independent inputs (no correlated inputs or non-uniform marginals).",
                   "Engine models are evaluated sequentially in-process."]
    planned = ["non-uniform / correlated input distributions (Shapley effects)", "delta moment-independent measure",
               "PAWN and DGSM indices", "parallel evaluation of engine models via the runtime job queue",
               "given-data (sampling-free) sensitivity estimators"]
    status = ImplementationStatus.IMPLEMENTED
    benchmark = ("Ishigami function (a=7, b=0.1) on [-pi, pi]^3: Sobol S1 ~ (0.314, 0.442, 0.000) and ST ~ (0.558, 0.442, 0.244) "
                 "within 0.05 at N=1024; S13 ~ 0.244; Morris ranks x3 non-influential on its own; local elasticities of y = a b^2 are (1, 2). "
                 "External: exact Sobol' indices of the Ishigami and G-functions (docs/EXTERNAL_VALIDATION.md).")

    def _budget(self, n: int, cap: int, kind: str) -> None:
        if n > cap:
            raise InputValidationError(f"{n} model evaluations requested exceeds the cap of {cap} for {kind} models")

    @algorithm("sobol", deterministic=False, inputs=SobolInputs, capabilities=["global_sensitivity_analysis", "sobol_indices", "interaction_effects",
               "parameter_ranking"], backend="SALib (Saltelli/Sobol sampling + Jansen/Saltelli estimators)", requires=["SALib"],
               complexity="N (2d + 2) model evaluations (N (d + 2) without second order)",
               references=["Saltelli et al. (2010) Comput. Phys. Commun. 181, 259"])
    def sobol(self, p: SobolInputs, ctx) -> Out:
        """Variance-based Sobol indices S1, ST (and S2) with bootstrap confidence intervals."""
        from SALib.analyze import sobol as sobol_an
        from SALib.sample import sobol as sobol_sa

        f, cap, kind = _evaluator(p, ctx, self.id)
        prob = _problem(p)
        d = prob["num_vars"]
        n_eval = p.n_base * (2 * d + 2 if p.second_order else d + 2)
        self._budget(n_eval, cap, kind)
        seed = int(ctx.rng().integers(2**31 - 1))
        X = sobol_sa.sample(prob, p.n_base, calc_second_order=p.second_order, seed=seed)
        Y = f(X)
        if np.ptp(Y) == 0:  # exact: var of a repeated 0.1 is ~1e-34, not 0
            raise InputValidationError("model output is constant over the parameter space; indices undefined")
        S = sobol_an.analyze(prob, Y, calc_second_order=p.second_order, num_resamples=p.num_resamples,
                             conf_level=p.conf_level, seed=seed)
        names = prob["names"]
        S1 = dict(zip(names, map(float, S["S1"]), strict=True))
        ST = dict(zip(names, map(float, S["ST"]), strict=True))
        res = {"S1": S1, "S1_conf": dict(zip(names, map(float, S["S1_conf"]), strict=True)), "ST": ST,
               "ST_conf": dict(zip(names, map(float, S["ST_conf"]), strict=True)),
               "interaction": {k: ST[k] - S1[k] for k in names}, "sum_S1": float(sum(S1.values())),
               "ranking_by_ST": _rank(ST), "n_evaluations": int(X.shape[0]), "model": kind,
               "output_mean": float(Y.mean()), "output_variance": float(Y.var())}
        if p.second_order and d >= 2:
            S2 = np.nan_to_num(S["S2"])
            res["S2"] = {f"{names[i]},{names[j]}": float(S2[i, j]) for i in range(d) for j in range(i + 1, d)}
            res["S2_conf"] = {f"{names[i]},{names[j]}": float(np.nan_to_num(S["S2_conf"])[i, j]) for i in range(d) for j in range(i + 1, d)}
        out = Out(res)
        for k in names:
            out.uncertainty.append(UncertaintyEstimate(quantity=f"ST[{k}]", estimate=ST[k], lower=ST[k] - res["ST_conf"][k],
                                                       upper=ST[k] + res["ST_conf"][k], level=p.conf_level, kind="bootstrap_interval",
                                                       source="numerical", method="SALib bootstrap",
                                                       interpretation="Monte Carlo estimation uncertainty of the index (not parameter uncertainty)."))
        out.check("S1_le_ST", all(S1[k] <= ST[k] + res["ST_conf"][k] + res["S1_conf"][k] for k in names), None, severity="warning")
        out.check("sum_S1_le_1", res["sum_S1"] <= 1 + max(res["S1_conf"].values()), res["sum_S1"], severity="warning")
        if any(v > 0.1 for v in res["S1_conf"].values()):
            out.warnings.append("Some S1 confidence half-widths exceed 0.1: increase n_base.")
        fig = viz.bar("Sobol indices", names, list(S1.values()), "index")
        fig["figure"]["data"] = [
            {"type": "bar", "name": "S1", "x": names, "y": list(S1.values()), "error_y": {"type": "data", "array": list(res["S1_conf"].values())}},
            {"type": "bar", "name": "ST", "x": names, "y": list(ST.values()), "error_y": {"type": "data", "array": list(res["ST_conf"].values())}},
        ]
        fig["figure"]["layout"]["barmode"] = "group"
        out.visualizations.append(fig)
        return out

    @algorithm("morris", deterministic=False, inputs=MorrisInputs, capabilities=["screening", "elementary_effects", "parameter_ranking"],
               backend="SALib Morris (trajectory design)", requires=["SALib"], complexity="r (d + 1) model evaluations",
               references=["Campolongo, Cariboni & Saltelli (2007) Environ. Model. Softw. 22, 1509"])
    def morris(self, p: MorrisInputs, ctx) -> Out:
        """Morris elementary-effects screening: mu, mu*, sigma per parameter."""
        from SALib.analyze import morris as morris_an
        from SALib.sample import morris as morris_sa

        f, cap, kind = _evaluator(p, ctx, self.id)
        prob = _problem(p)
        d = prob["num_vars"]
        self._budget(p.n_trajectories * (d + 1), cap, kind)
        seed = int(ctx.rng().integers(2**31 - 1))
        X = morris_sa.sample(prob, p.n_trajectories, num_levels=p.num_levels, seed=seed)
        Y = f(X)
        S = morris_an.analyze(prob, X, Y, num_levels=p.num_levels, conf_level=p.conf_level, seed=seed)
        names = prob["names"]
        mu_star = dict(zip(names, map(float, S["mu_star"]), strict=True))
        sigma = dict(zip(names, map(float, S["sigma"]), strict=True))
        res = {"mu": dict(zip(names, map(float, S["mu"]), strict=True)), "mu_star": mu_star, "sigma": sigma,
               "mu_star_conf": dict(zip(names, map(float, S["mu_star_conf"]), strict=True)),
               "sigma_over_mu_star": {k: sigma[k] / mu_star[k] if mu_star[k] > 0 else None for k in names},
               "ranking_by_mu_star": _rank(mu_star), "n_evaluations": int(X.shape[0]), "model": kind,
               "interpretation": "high mu*: influential; high sigma/mu*: nonlinear effects or interactions"}
        out = Out(res)
        out.visualizations.append(viz.scatter("Morris mu* vs sigma", list(mu_star.values()), list(sigma.values()), xlabel="mu*", ylabel="sigma"))
        out.warnings.append("Morris is a screening method: it ranks parameters but does not apportion output variance.")
        return out

    @algorithm("fast", deterministic=False, inputs=FASTInputs, capabilities=["global_sensitivity_analysis", "fast"], backend="SALib extended FAST",
               requires=["SALib"], complexity="2 N d model evaluations (two random-phase replicates)",
               references=["Saltelli, Tarantola & Chan (1999) Technometrics 41, 39"])
    def fast(self, p: FASTInputs, ctx) -> Out:
        """Extended Fourier Amplitude Sensitivity Test: first-order and total indices from two random-phase replicates.

        The indices are the mean of the two replicates; their disagreement is reported as the uncertainty."""
        from SALib.analyze import fast as fast_an
        from SALib.sample import fast_sampler

        if p.n_samples <= 4 * p.M**2:
            raise InputValidationError(f"n_samples must exceed 4 M^2 = {4 * p.M**2}")
        f, cap, kind = _evaluator(p, ctx, self.id)
        prob = _problem(p)
        names = prob["names"]
        self._budget(FAST_REPLICATES * p.n_samples * prob["num_vars"], cap, kind)
        reps = []
        n_eval = 0
        rng = ctx.rng()  # one generator: ctx.rng() restarts from the request seed on every call
        for _ in range(FAST_REPLICATES):
            seed = int(rng.integers(2**31 - 1))
            X = fast_sampler.sample(prob, p.n_samples, M=p.M, seed=seed)
            Y = f(X)
            n_eval += X.shape[0]
            with warnings.catch_warnings():  # bootstrap CIs are not used (SALib flags them as unreliable)
                warnings.simplefilter("ignore", UserWarning)
                S = fast_an.analyze(prob, Y, M=p.M, num_resamples=10, seed=seed)
            reps.append((np.asarray(S["S1"], float), np.asarray(S["ST"], float)))
        s1 = np.mean([r[0] for r in reps], axis=0)
        st = np.mean([r[1] for r in reps], axis=0)
        spread = np.max([np.abs(reps[0][0] - reps[1][0]), np.abs(reps[0][1] - reps[1][1])], axis=0)
        S1 = dict(zip(names, map(float, s1), strict=True))
        ST = dict(zip(names, map(float, st), strict=True))
        out = Out({"S1": S1, "ST": ST, "replicate_spread": dict(zip(names, map(float, spread), strict=True)),
                   "S1_replicates": [dict(zip(names, map(float, r[0]), strict=True)) for r in reps],
                   "ST_replicates": [dict(zip(names, map(float, r[1]), strict=True)) for r in reps],
                   "interaction": {k: ST[k] - S1[k] for k in names}, "ranking_by_ST": _rank(ST),
                   "n_evaluations": n_eval, "model": kind})
        worst = float(spread.max())
        out.check("fast_phase_replicates_agree", worst <= FAST_SPREAD_TOL,
                  f"largest difference between the two random-phase replicates: {worst:.3f} (tolerance {FAST_SPREAD_TOL})",
                  severity="warning")
        if worst > FAST_SPREAD_TOL:
            out.warnings.append(f"The two FAST replicates disagree by up to {worst:.3f}: the indices are unreliable for this "
                                "model (FAST suffers interference between frequencies, which does not shrink with more samples). "
                                "Use the sobol algorithm.")
        out.uncertainty.extend(
            UncertaintyEstimate(quantity=f"S1[{k}]", estimate=S1[k], lower=S1[k] - float(spread[i]), upper=S1[k] + float(spread[i]),
                                kind="ensemble_spread", source="numerical", method="two random-phase eFAST replicates",
                                interpretation="Difference between two independent replicates; an indication of estimation "
                                               "error, not a confidence interval.")
            for i, k in enumerate(names))
        out.visualizations.append(viz.bar("FAST first-order indices", names, list(S1.values()), "S1"))
        return out

    @algorithm("local_derivative", inputs=LocalInputs, capabilities=["local_sensitivity_analysis", "elasticities", "parameter_ranking"],
               backend="central finite differences", complexity="2d + 1 model evaluations",
               assumptions=["Model is differentiable at the nominal point", "Results are local: valid only near the nominal point"])
    def local_derivative(self, p: LocalInputs, ctx) -> Out:
        """Central-difference gradient, normalized elasticities (dY/dx * x/Y) and range-scaled sensitivities."""
        f, cap, kind = _evaluator(p, ctx, self.id)
        names = list(p.parameters)
        d = len(names)
        self._budget(2 * d + 1, cap, kind)
        x0 = np.array([(p.nominal or {}).get(k, sum(p.parameters[k]) / 2) for k in names], dtype=float)
        h = p.relative_step * np.maximum(np.abs(x0), np.array([p.parameters[k][1] - p.parameters[k][0] for k in names]) * 1e-3)
        X = np.vstack([x0] + [x0 + s * h[i] * np.eye(d)[i] for i in range(d) for s in (1, -1)])
        Y = f(X)
        y0 = float(Y[0])
        grad = np.array([(Y[1 + 2 * i] - Y[2 + 2 * i]) / (2 * h[i]) for i in range(d)])
        elast = {k: float(grad[i] * x0[i] / y0) if y0 != 0 else None for i, k in enumerate(names)}
        rng_s = {k: float(grad[i] * (p.parameters[k][1] - p.parameters[k][0])) for i, k in enumerate(names)}
        res = {"nominal": dict(zip(names, x0.tolist(), strict=True)), "output_at_nominal": y0,
               "gradient": dict(zip(names, grad.tolist(), strict=True)), "elasticity": elast, "range_scaled": rng_s,
               "ranking_by_abs_range_scaled": _rank({k: abs(v) for k, v in rng_s.items()}), "steps": dict(zip(names, h.tolist(), strict=True)),
               "n_evaluations": int(X.shape[0]), "model": kind}
        out = Out(res)
        if y0 == 0:
            out.warnings.append("Output is zero at the nominal point: elasticities undefined.")
        out.warnings.append("Local sensitivities ignore nonlinearity and interactions away from the nominal point.")
        out.visualizations.append(viz.bar("Range-scaled local sensitivity", names, list(rng_s.values()), "dY/dx * range"))
        return out
