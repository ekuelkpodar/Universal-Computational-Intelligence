"""Engine 25 — Experimentation Engine: designs and executes computational experiments over other UCIP engines
in-process, with explicit seeds, extracts metrics by dot-path, aggregates repetitions with confidence intervals,
estimates main and interaction effects (ANOVA), compares configurations with paired tests, verifies reproducibility
by result hashing, searches hyperparameters (random search, Gaussian-process Bayesian optimisation) and writes a
Markdown report with the computational environment.

Child runs are ordinary ``Engine.execute`` calls: they are validated, sandboxed and provenance-tracked exactly as
direct requests. The engine never runs code it was not given through a registered engine algorithm.
"""

from __future__ import annotations

import itertools
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field
from scipy import stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm, package_version
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import (
    EngineRequest,
    ExecutionStatus,
    ImplementationStatus,
    UncertaintyEstimate,
    ValidationState,
)
from ucip.core.serialization import stable_hash, to_jsonable
from ucip.core.systems import ExperimentDefinition

MAX_RUNS = 500
SELF_TARGETS = {"response_surface"}  # leaf algorithms of this engine that experiments may target
DESIGNS = ("single", "full_factorial", "fractional_factorial", "sweep", "latin_hypercube", "sobol", "random")
_DEF_DESIGN_MAP = {"single": "single", "factorial": "full_factorial", "sweep": "sweep", "randomized": "random",
                   "repeated": "single", "benchmark": "full_factorial"}


# ============================================================================= helpers
def _set_path(d: dict[str, Any], path: str, value: Any) -> None:
    """Set d['a']['b'] = value for path 'a.b' (creating dicts)."""
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    cur[keys[-1]] = value


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def get_path(obj: Any, path: str) -> Any:
    """Resolve a dot-path ('outputs.errors.0', 'duration_s') through dicts and lists; KeyError if absent."""
    cur = obj
    for k in path.split("."):
        if isinstance(cur, dict):
            if k not in cur:
                raise KeyError(path)
            cur = cur[k]
        elif isinstance(cur, list):
            try:
                cur = cur[int(k)]
            except (ValueError, IndexError):
                raise KeyError(path) from None
        else:
            raise KeyError(path)
    return cur


def _metric_value(view: dict[str, Any], path: str) -> float | None:
    try:
        v = get_path(view, path)
    except KeyError:
        return None
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v)
    return None


def _failed_validation(res) -> list[str]:
    """Error-severity checks a succeeded child run failed: a result its own engine does not trust (a solver that
    did not converge, say). Empty when the run is usable."""
    if res.status != ExecutionStatus.SUCCEEDED or res.validation is None or \
            res.validation.state != ValidationState.FAILED:
        return []
    return [c["name"] for c in res.validation.checks if not c["passed"] and c.get("severity") == "error"] or ["validation"]


def _result_view(res) -> dict[str, Any]:
    return {"outputs": res.outputs, "status": res.status.value, "duration_s": res.duration_s,
            "n_warnings": len(res.warnings),
            "validation": {"state": res.validation.state.value,
                           "checks_passed": float(sum(c["passed"] for c in res.validation.checks)) if res.validation.checks else None,
                           "checks_total": float(len(res.validation.checks))},
            "uncertainty": [u.model_dump(mode="json") for u in res.uncertainty]}


def _t_ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float, float, float]:
    n = len(x)
    m = float(np.mean(x))
    if n < 2:
        return m, float("nan"), float("nan"), float("nan")
    sd = float(np.std(x, ddof=1))
    h = float(stats.t.ppf(0.5 + level / 2, n - 1) * sd / math.sqrt(n))
    return m, sd, m - h, m + h


def _holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def environment_info(include_git: bool = True) -> dict[str, Any]:
    """Python, platform, package versions and (if available) the git commit of the UCIP source checkout."""
    pk = {p: package_version(p) for p in ("ucip", "numpy", "scipy", "statsmodels", "scikit-learn", "pydantic", "sympy")}
    info: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(),
                            "packages": {k: v for k, v in pk.items() if v}}
    commit = None
    if include_git:
        try:  # read-only query; any failure (no git, not a checkout, timeout) is reported as unavailable
            r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parent), capture_output=True,
                               text=True, timeout=3, check=False)
            if r.returncode == 0 and len(r.stdout.strip()) in (40, 64):
                commit = r.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            commit = None
    info["git_commit"] = commit or "unavailable"
    return info


# ============================================================================= designs
def fractional_factorial(names: list[str], generators: dict[str, str]) -> tuple[np.ndarray, dict[str, Any]]:
    """2^(k-p) design in coded units (-1/+1). `generators` maps a generated factor to a product of base factors,
    e.g. {'D': 'A*B*C'} or {'D': '-A*B*C'}. Returns the coded matrix (columns in `names` order) and alias info."""
    base = [n for n in names if n not in generators]
    if not base:
        raise InputValidationError("at least one base factor is required")
    for g, word in generators.items():
        if g not in names:
            raise InputValidationError(f"generator for unknown factor {g!r}")
        toks = word.replace(" ", "").lstrip("-").split("*")
        if not toks or any(t not in base for t in toks):
            raise InputValidationError(f"generator {g}={word}: factors must be base (non-generated) factors {base}")
    full = np.array(list(itertools.product([-1, 1], repeat=len(base))), dtype=float)
    cols = {b: full[:, i] for i, b in enumerate(base)}
    words = []
    for g, word in generators.items():
        sign = -1.0 if word.strip().startswith("-") else 1.0
        toks = word.replace(" ", "").lstrip("-").split("*")
        cols[g] = sign * np.prod([cols[t] for t in toks], axis=0)
        words.append((frozenset([g, *toks]), sign))
    # defining relation: all products of generator words (symmetric difference of letter sets)
    relation: dict[frozenset, float] = {}
    for r in range(1, len(words) + 1):
        for combo in itertools.combinations(words, r):
            s: frozenset = frozenset()
            sign = 1.0
            for w, sg in combo:
                s = s ^ w
                sign *= sg
            relation[s] = sign
    resolution = min((len(w) for w in relation), default=None)
    fi_aliases = {}
    for a, b in itertools.combinations(names, 2):
        al = []
        for w, sg in relation.items():
            x = w ^ {a, b}
            if 0 < len(x) <= 2:
                al.append(("-" if sg < 0 else "") + "*".join(sorted(x)))
        if al:
            fi_aliases[f"{a}*{b}"] = sorted(al)
    aliases = {}
    for n in names:
        al = []
        for w, sg in relation.items():
            a = w ^ {n}
            if 0 < len(a) <= 2:
                al.append(("-" if sg < 0 else "") + "*".join(sorted(a)))
        aliases[n] = sorted(al)
    X = np.column_stack([cols[n] for n in names])
    if len({tuple(r) for r in X}) != len(X):
        raise InputValidationError("generators produce duplicate runs")
    return X, {"defining_relation": ["I = " + ("-" if sg < 0 else "") + "*".join(sorted(w)) for w, sg in relation.items()],
               "resolution": resolution, "main_effect_aliases_up_to_2fi": aliases,
               "two_factor_interaction_aliases": fi_aliases}


def make_design(factors: dict[str, list[Any]], design: str, rng: np.random.Generator, n_samples: int = 20,
                generators: dict[str, str] | None = None, max_runs: int = MAX_RUNS) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return a list of configurations (factor -> value) and design metadata."""
    names = list(factors)
    meta: dict[str, Any] = {"design": design, "factors": names}
    if design == "single":
        if any(len(v) != 1 for v in factors.values()):
            raise InputValidationError("design 'single' needs exactly one level per factor")
        return [{k: v[0] for k, v in factors.items()}], meta
    if any(len(v) == 0 for v in factors.values()):
        raise InputValidationError("every factor needs at least one level")
    if design == "full_factorial":
        n = math.prod(len(v) for v in factors.values())
        if n > max_runs:
            raise InputValidationError(f"full factorial has {n} configurations > max {max_runs}")
        configs = [dict(zip(names, combo, strict=True)) for combo in itertools.product(*factors.values())]
        return configs, meta
    if design == "fractional_factorial":
        if any(len(v) != 2 for v in factors.values()):
            raise InputValidationError("fractional factorial designs need exactly two levels per factor")
        X, info = fractional_factorial(names, generators or {})
        meta.update(info)
        configs = [{n: factors[n][0 if x < 0 else 1] for n, x in zip(names, row, strict=True)} for row in X]
        return configs, meta
    if design == "sweep":
        # one-factor-at-a-time around the baseline (first level of every factor)
        baseline = {k: v[0] for k, v in factors.items()}
        configs = [dict(baseline)]
        for k, levels in factors.items():
            for lv in levels[1:]:
                c = dict(baseline)
                c[k] = lv
                configs.append(c)
        if len(configs) > max_runs:
            raise InputValidationError(f"sweep has {len(configs)} configurations > max {max_runs}")
        meta["baseline"] = baseline
        return configs, meta
    # space-filling / random designs over continuous [low, high] ranges
    if n_samples > max_runs:
        raise InputValidationError(f"n_samples {n_samples} > max {max_runs}")
    for k, v in factors.items():
        if len(v) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) or v[0] >= v[1]:
            raise InputValidationError(f"design {design!r}: factor {k!r} must be a numeric range [low, high] with low < high")
    from scipy.stats import qmc

    d = len(names)
    seed = int(rng.integers(0, 2**31 - 1))
    if design == "latin_hypercube":
        U = qmc.LatinHypercube(d=d, seed=seed).random(n_samples)
    elif design == "sobol":
        U = qmc.Sobol(d=d, scramble=True, seed=seed).random(n_samples)
        if n_samples & (n_samples - 1):
            meta["note"] = "Sobol balance properties hold for n_samples a power of two"
    else:
        U = rng.random((n_samples, d))
    lo = np.array([factors[k][0] for k in names], float)
    hi = np.array([factors[k][1] for k in names], float)
    bad = [k for k, a, b in zip(names, lo, hi, strict=True) if not (np.isfinite(a) and np.isfinite(b) and a < b)]
    if bad:
        raise InputValidationError(f"continuous factors need finite bounds [low, high] with low < high: {bad}")
    X = qmc.scale(U, lo, hi)
    meta["discrepancy_cd2"] = float(qmc.discrepancy(U))
    return [{k: float(x) for k, x in zip(names, row, strict=True)} for row in X], meta


# ============================================================================= analysis
def analyze_effects(rows: list[dict[str, Any]], factors: list[str], metric: str) -> dict[str, Any]:
    """Main effects (level means; high-minus-low for 2-level factors), two-factor interaction effects for 2-level
    factors and a Type-II ANOVA (statsmodels OLS with categorical factors) when residual degrees of freedom allow."""
    y = np.array([r[metric] for r in rows], dtype=float)
    res: dict[str, Any] = {"metric": metric, "n": len(y), "grand_mean": float(y.mean())}
    main = {}
    coded: dict[str, np.ndarray] = {}
    for f in factors:
        levels = list(dict.fromkeys(str(r[f]) for r in rows))
        means = {lv: float(np.mean([r[metric] for r in rows if str(r[f]) == lv])) for lv in levels}
        entry: dict[str, Any] = {"level_means": means}
        if len(levels) == 2:
            entry["effect_high_minus_low"] = means[levels[1]] - means[levels[0]]
            entry["low"], entry["high"] = levels
            coded[f] = np.array([1.0 if str(r[f]) == levels[1] else -1.0 for r in rows])
        else:
            entry["range_of_means"] = max(means.values()) - min(means.values())
        main[f] = entry
    res["main_effects"] = main
    inter = {}
    for a, b in itertools.combinations(coded, 2):
        ab = coded[a] * coded[b]
        if np.all(ab == ab[0]):
            continue
        inter[f"{a}:{b}"] = float(y[ab > 0].mean() - y[ab < 0].mean())
    res["interaction_effects"] = inter
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
        from statsmodels.stats.anova import anova_lm

        alias = {f: f"f{i}" for i, f in enumerate(factors)}
        df = pd.DataFrame({alias[f]: [str(r[f]) for r in rows] for f in factors})
        df["y"] = y
        lv = {f: df[alias[f]].nunique() for f in factors}
        used = [f for f in factors if lv[f] > 1]
        p_main = 1 + sum(lv[f] - 1 for f in used)
        p_int = sum((lv[a] - 1) * (lv[b] - 1) for a, b in itertools.combinations(used, 2))
        if used and len(y) > p_main:
            terms = [f"C({alias[f]})" for f in used]
            with_int = len(y) > p_main + p_int and len(used) > 1
            if with_int:
                terms += [f"C({alias[a]}):C({alias[b]})" for a, b in itertools.combinations(used, 2)]
            model = smf.ols("y ~ " + " + ".join(terms), data=df).fit()
            if model.df_resid > 0:
                tab = anova_lm(model, typ=2)
                back = {f"C({alias[f]})": f for f in used}
                back.update({f"C({alias[a]}):C({alias[b]})": f"{a}:{b}" for a, b in itertools.combinations(used, 2)})
                ss_total = float(((y - y.mean()) ** 2).sum())
                res["anova"] = [{"term": back.get(str(idx), str(idx)), "sum_sq": float(row["sum_sq"]), "df": float(row["df"]),
                                 "F": None if not np.isfinite(row["F"]) else float(row["F"]),
                                 "p_value": None if not np.isfinite(row["PR(>F)"]) else float(row["PR(>F)"]),
                                 "eta_sq": float(row["sum_sq"]) / ss_total if ss_total > 0 else None}
                                for idx, row in tab.iterrows()]
                res["anova_includes_interactions"] = with_int
                res["r_squared"] = float(model.rsquared)
            else:
                res["anova_note"] = "no residual degrees of freedom (saturated model); add repetitions for ANOVA"
        else:
            res["anova_note"] = "too few runs for ANOVA"
    except ImportError:
        res["anova_note"] = "statsmodels not available"
    return res


# ============================================================================= inputs
class RunExperimentInputs(Inputs):
    experiment: ExperimentDefinition = Field(..., description="core ExperimentDefinition: engine_id, algorithm_id, "
                                             "factors (input paths -> levels), fixed_parameters, repetitions, seed, metrics")
    design: Literal["auto", "single", "full_factorial", "fractional_factorial", "sweep", "latin_hypercube", "sobol",
                    "random"] = Field("auto", description="'auto' maps experiment.design onto a design")
    n_samples: int = Field(20, ge=1, le=MAX_RUNS, description="samples for latin_hypercube / sobol / random designs")
    generators: dict[str, str] = Field({}, description="fractional factorial generators, e.g. {'C': 'A*B'}")
    max_runs: int = Field(200, ge=1, le=MAX_RUNS)
    common_random_numbers: bool = Field(True, description="repetition r uses the same seed in every configuration")
    baseline_index: int | None = Field(None, ge=0, description="configuration compared against all others (paired)")
    verify_reproducibility: bool = True
    time_budget_s: float = Field(300.0, gt=0, le=3600)
    confidence: float = Field(0.95, gt=0.5, lt=1)
    report: bool = True
    include_git: bool = True
    exclude_failed_validation: bool = Field(
        True, description="leave a child run whose own validation failed (e.g. a solver that did not converge) out "
                          "of the summaries, effects and comparisons; it is still listed in runs and invalid_runs")


class DesignInputs(Inputs):
    factors: dict[str, list[Any]] = Field(..., min_length=1)
    design: Literal["single", "full_factorial", "fractional_factorial", "sweep", "latin_hypercube", "sobol",
                    "random"] = "full_factorial"
    n_samples: int = Field(20, ge=1, le=MAX_RUNS)
    generators: dict[str, str] = {}


class AnalyzeInputs(Inputs):
    rows: list[dict[str, Any]] = Field(..., min_length=2, description="one row per run: factor values and responses")
    factors: list[str] = Field(..., min_length=1)
    responses: list[str] = Field(..., min_length=1)


class ReproInputs(Inputs):
    target_engine_id: str
    target_algorithm_id: str
    inputs: dict[str, Any] = {}
    seed: int = 0
    n_reruns: int = Field(3, ge=2, le=20)
    check_seed_sensitivity: bool = True
    ignore_paths: list[str] = Field([], description="output keys excluded from hashing (e.g. timings)")


class HPOInputs(Inputs):
    target_engine_id: str
    target_algorithm_id: str
    fixed_inputs: dict[str, Any] = {}
    search_space: dict[str, dict[str, Any]] = Field(..., min_length=1, description="name -> {low, high, log?, "
                                                    "integer?} or {choices: [...]} (dot-paths into the request inputs)")
    objective: str = Field(..., description="metric dot-path, e.g. 'outputs.y'")
    direction: Literal["minimize", "maximize"] = "minimize"
    method: Literal["random", "gp_ei"] = "gp_ei"
    n_trials: int = Field(30, ge=2, le=200)
    n_initial: int = Field(8, ge=2, le=100)
    repetitions: int = Field(1, ge=1, le=10)


class HalvingInputs(Inputs):
    target_engine_id: str
    target_algorithm_id: str
    fixed_inputs: dict[str, Any] = {}
    arms: list[dict[str, Any]] = Field(..., min_length=2, max_length=128, description="configurations: dot-path -> value")
    objective: str = Field(..., description="metric dot-path, e.g. 'outputs.y'")
    direction: Literal["minimize", "maximize"] = "minimize"
    fidelity_parameter: str | None = Field(None, description="input dot-path set to the round's budget (e.g. "
                                           "'max_iter'); omit to use the budget as the number of seeded repetitions")
    min_budget: int = Field(1, ge=1, le=10_000)
    max_budget: int = Field(16, ge=1, le=100_000)
    eta: int = Field(2, ge=2, le=8, description="keep the best 1/eta arms per round and multiply the budget by eta")
    max_total_runs: int = Field(500, ge=1, le=MAX_RUNS)


class ResponseSurfaceInputs(Inputs):
    expression: str = Field(..., description="safe expression in the factor names, e.g. '3 + 2*A - 1.5*B + 0.5*A*B'")
    values: dict[str, float] = Field(..., description="factor values")
    noise_std: float = Field(0.0, ge=0)


# ============================================================================= engine
class ExperimentationEngine(Engine):
    id = "experimentation"
    number = 25
    name = "Experimentation Engine"
    description = ("Designs (full/fractional factorial with alias structure, one-factor sweeps, Latin hypercube, Sobol, "
                   "random) and executes reproducible computational experiments over any registered engine in-process; "
                   "extracts metrics by dot-path, aggregates repetitions with t confidence intervals, estimates main and "
                   "interaction effects with ANOVA, compares configurations with paired Wilcoxon tests (Holm-adjusted), "
                   "verifies reproducibility by hashing outputs, runs random-search and Gaussian-process Bayesian "
                   "hyperparameter optimisation and writes a Markdown report with environment information.")
    subsystem = "research-automation"
    domains = ["all"]
    primary_packages = ["numpy", "scipy", "statsmodels", "scikit-learn", "pandas"]
    optional_packages = ["mlflow", "wandb", "dvc", "optuna"]
    data_modalities = ["experiment_definitions", "run_tables", "metrics"]
    assumptions = ["Child runs are executed sequentially in-process through Engine.execute with explicit seeds.",
                   "Metrics are numeric values reachable by dot-path in the child result (outputs.*, duration_s, ...)."]
    limitations = [
        "Sequential execution only, capped at 500 child runs per request and a wall-clock budget.",
        "No external experiment tracking (MLflow / Weights & Biases / DVC adapters are planned).",
        "Bayesian optimisation supports numeric search dimensions only (categorical choices require random search).",
        "Wall-clock metrics (duration_s) are not reproducible and are excluded from reproducibility hashes.",
    ]
    planned = ["MLflow / Weights & Biases / DVC run tracking adapters", "Optuna TPE and Hyperband/ASHA (successive halving is implemented)",
               "D-optimal and central-composite designs", "parallel child execution through the job runtime",
               "persistent experiment registry linked to Evidence records"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("A full-factorial experiment on a known linear response y = 3 + 2A - 1.5B + 0.5AB recovers main effects "
                 "4 and -3 and interaction 1 exactly; re-running an experiment with the same seed yields identical "
                 "result hashes; a 2^(4-1) design with D = ABC has resolution IV; Bayesian optimisation locates the "
                 "minimum of a quadratic response.")

    # ------------------------------------------------------------------ child execution
    def _child(self, engine_id: str, algorithm_id: str, inputs: dict[str, Any], seed: int | None, ctx):
        from ucip.core.registry import get_registry

        if engine_id == self.id and algorithm_id not in SELF_TARGETS:
            raise InputValidationError(f"experiments may target this engine only for leaf algorithms {sorted(SELF_TARGETS)} "
                                       "(no recursive experiments)")
        eng = get_registry().get(engine_id)
        child_ctx = ctx.child(seed)
        return eng.execute(EngineRequest(engine_id=engine_id, algorithm_id=algorithm_id, inputs=inputs, seed=seed),
                           child_ctx)

    @staticmethod
    def _inputs_for(fixed: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        payload = _deep_merge({}, fixed)
        for k, v in config.items():
            _set_path(payload, k, v)
        return payload

    # ------------------------------------------------------------------ algorithms
    @algorithm("design_experiment", deterministic=False, inputs=DesignInputs, capabilities=["design_of_experiments", "full_factorial",
               "fractional_factorial", "latin_hypercube", "sobol_sequences", "parameter_sweeps"],
               backend="itertools + scipy.stats.qmc")
    def design_experiment(self, p: DesignInputs, ctx) -> Out:
        """Generate a design without executing it (alias structure and resolution for fractional factorials)."""
        configs, meta = make_design(p.factors, p.design, ctx.rng(), p.n_samples, p.generators)
        out = Out({"configurations": configs, "n_configurations": len(configs), "design_info": meta})
        if p.design in ("full_factorial", "fractional_factorial") and all(len(v) == 2 for v in p.factors.values()):
            X = np.array([[1.0 if c[k] == p.factors[k][1] else -1.0 for k in p.factors] for c in configs])
            out.check("orthogonal_main_effects", bool(np.allclose(X.T @ X, len(X) * np.eye(X.shape[1]))))
        if "discrepancy_cd2" in meta:
            out.check("space_filling_discrepancy_reported", True, meta["discrepancy_cd2"], severity="info")
        out.visualizations.append(viz.table("Design", list(p.factors), [[c[k] for k in p.factors] for c in configs]))
        return out

    @algorithm("run_experiment", inputs=RunExperimentInputs, capabilities=["experiment_execution", "repeated_runs",
               "seed_management", "metric_extraction", "comparative_evaluation", "main_effects", "interaction_effects",
               "anova", "reproducibility_verification", "experiment_reports"],
               backend="in-process Engine.execute + scipy.stats + statsmodels ANOVA", complexity="O(configs × repetitions × child cost)",
               deterministic=True)
    def run_experiment(self, p: RunExperimentInputs, ctx) -> Out:
        """Execute an ExperimentDefinition: design → seeded child runs → metrics → aggregates, effects, comparisons."""
        ex = p.experiment
        if not ex.engine_id or not ex.algorithm_id:
            raise InputValidationError("experiment.engine_id and experiment.algorithm_id are required")
        if not ex.metrics:
            raise InputValidationError("experiment.metrics must list at least one metric dot-path (e.g. 'outputs.value')")
        if ex.repetitions < 1 or ex.repetitions > MAX_RUNS:
            raise InputValidationError(f"repetitions must be in [1, {MAX_RUNS}]")
        from ucip.core.registry import get_registry

        if ex.engine_id == self.id and ex.algorithm_id not in SELF_TARGETS:
            raise InputValidationError(f"experiments may target this engine only for leaf algorithms {sorted(SELF_TARGETS)} "
                                       "(no recursive experiments)")
        get_registry().get(ex.engine_id)._algo(ex.algorithm_id)  # raises for unknown engine / algorithm
        design = _DEF_DESIGN_MAP[ex.design] if p.design == "auto" else p.design
        factors = dict(ex.factors) or {}
        base_seed = ex.seed if ex.seed is not None else (ctx.seed or 0)
        rng = np.random.default_rng(base_seed)
        configs, meta = make_design(factors, design, rng, p.n_samples, p.generators, p.max_runs) if factors else \
            ([{}], {"design": "single", "factors": []})
        n_total = len(configs) * ex.repetitions
        if n_total > p.max_runs:
            raise InputValidationError(f"{len(configs)} configurations × {ex.repetitions} repetitions = {n_total} runs "
                                       f"> max_runs {p.max_runs}")
        ss = np.random.SeedSequence(base_seed)
        rep_seeds = [int(s.generate_state(1)[0] % (2**31 - 1)) for s in ss.spawn(ex.repetitions)]
        rows: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        invalid_runs: list[dict[str, Any]] = []
        missing_metrics: set[str] = set()
        t0 = time.perf_counter()
        stopped_early = False
        k = 0
        for ci, cfg in enumerate(configs):
            for rep in range(ex.repetitions):
                ctx.check_cancelled()
                if time.perf_counter() - t0 > p.time_budget_s:
                    stopped_early = True
                    break
                seed = rep_seeds[rep] if p.common_random_numbers else \
                    int(np.random.SeedSequence([base_seed, ci, rep]).generate_state(1)[0] % (2**31 - 1))
                payload = self._inputs_for(ex.fixed_parameters, cfg)
                res = self._child(ex.engine_id, ex.algorithm_id, payload, seed, ctx)
                view = _result_view(res)
                vstate = res.validation.state.value if res.validation else None
                row: dict[str, Any] = {"config": ci, "repetition": rep, "seed": seed, **cfg, "status": res.status.value,
                                       "validation": vstate, "execution_id": res.execution_id,
                                       "result_hash": stable_hash(res.outputs) if res.status == ExecutionStatus.SUCCEEDED else None}
                bad = _failed_validation(res)
                invalid = bool(bad)
                if invalid:
                    invalid_runs.append({"config": ci, "repetition": rep, "failed_checks": bad})
                for m in ex.metrics:
                    v = _metric_value(view, m) if res.status == ExecutionStatus.SUCCEEDED else None
                    if v is None and res.status == ExecutionStatus.SUCCEEDED:
                        missing_metrics.add(m)
                    if invalid and p.exclude_failed_validation:
                        row[f"{m} (excluded)"] = v
                        v = None
                    row[m] = v
                if res.status != ExecutionStatus.SUCCEEDED:
                    failures.append({"config": ci, "repetition": rep, "errors": res.errors[:3]})
                rows.append(row)
                k += 1
                ctx.progress(k / n_total, f"run {k}/{n_total}")
            if stopped_early:
                break
        out = Out({"design_info": meta, "n_configurations": len(configs), "n_runs": len(rows), "n_failed": len(failures),
                   "configurations": configs, "runs": rows, "failures": failures[:50],
                   "n_failed_validation": len(invalid_runs), "invalid_runs": invalid_runs[:50]})
        if stopped_early:
            out.warnings.append(f"time budget {p.time_budget_s}s exhausted after {len(rows)} of {n_total} runs")
        if missing_metrics:
            out.warnings.append(f"metrics not found or not numeric in some runs: {sorted(missing_metrics)}")
        if failures:
            out.warnings.append(f"{len(failures)} child runs failed (see outputs.failures)")
        if invalid_runs:
            checks = sorted({c for r in invalid_runs for c in r["failed_checks"]})
            out.warnings.append(
                f"{len(invalid_runs)} child runs succeeded but failed their own validation ({', '.join(checks)}); "
                + ("their metrics are left out of the summaries (see outputs.invalid_runs; "
                   "exclude_failed_validation=false keeps them)." if p.exclude_failed_validation
                   else "their metrics are INCLUDED in the summaries because exclude_failed_validation=false."))
        fnames = list(factors)
        # ---- aggregates per configuration
        summary = []
        for ci, cfg in enumerate(configs):
            ent: dict[str, Any] = {"config": ci, **cfg}
            for m in ex.metrics:
                vals = np.array([r[m] for r in rows if r["config"] == ci and r[m] is not None], float)
                if len(vals):
                    mean, sd, lo, hi = _t_ci(vals, p.confidence)
                    ent[m] = {"mean": mean, "std": sd, "ci_low": lo, "ci_high": hi, "n": len(vals)}
                else:
                    ent[m] = {"mean": None, "n": 0}
            summary.append(ent)
        out.outputs["summary"] = summary
        for m in ex.metrics:
            cols = ["config", *fnames, f"{m} mean", "std", f"{p.confidence:.0%} CI low", "CI high", "n"]
            out.visualizations.append(viz.table(f"Comparison: {m}", cols, [
                [s["config"], *[s[f] for f in fnames], s[m].get("mean"), s[m].get("std"), s[m].get("ci_low"),
                 s[m].get("ci_high"), s[m]["n"]] for s in summary]))
        # ---- effects (discrete designs)
        complete = [r for r in rows if all(r[m] is not None for m in ex.metrics)]
        if fnames and design in ("full_factorial", "fractional_factorial", "sweep") and len(complete) >= 2:
            effects = {m: analyze_effects(complete, fnames, m) for m in ex.metrics}
            if design == "sweep":
                for m in ex.metrics:
                    effects[m].pop("anova", None)
                    effects[m]["note"] = "one-factor-at-a-time sweep: effects are conditional on the baseline levels"
            if design == "fractional_factorial" and (meta.get("resolution") or 99) < 5:
                for m in ex.metrics:
                    effects[m]["aliasing_warning"] = (f"resolution {meta.get('resolution')}: effects are aliased per "
                                                      "design_info.main_effect_aliases_up_to_2fi")
            out.outputs["effects"] = effects
            for m in ex.metrics:
                me = effects[m]["main_effects"]
                series = {f: list(me[f]["level_means"].values()) for f in fnames if len(me[f]["level_means"]) > 1}
                if series and len({len(v) for v in series.values()}) == 1:
                    out.visualizations.append(viz.line(f"Main effects: {m}", list(range(len(next(iter(series.values()))))),
                                                       series, "level index", m, mode="lines+markers"))
                elif series:
                    out.visualizations.append(viz.bar(f"Main effects (range of level means): {m}", list(series),
                                                      [max(v) - min(v) for v in series.values()]))
        elif fnames and design in ("latin_hypercube", "sobol", "random") and len(complete) > len(fnames) + 1:
            sens = {}
            for m in ex.metrics:
                X = np.array([[r[f] for f in fnames] for r in complete], float)
                y = np.array([r[m] for r in complete], float)
                Xs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
                A = np.column_stack([np.ones(len(y)), Xs])
                beta, *_ = np.linalg.lstsq(A, y, rcond=None)
                yhat = A @ beta
                ss_tot = float(((y - y.mean()) ** 2).sum())
                sens[m] = {"standardized_coefficients": dict(zip(fnames, beta[1:].tolist(), strict=True)),
                           "r_squared": 1 - float(((y - yhat) ** 2).sum()) / ss_tot if ss_tot > 0 else None,
                           "spearman": {f: float(stats.spearmanr(X[:, i], y)[0]) if np.ptp(X[:, i]) > 0 else None
                                        for i, f in enumerate(fnames)}}
                for i, f in enumerate(fnames):
                    out.visualizations.append(viz.scatter(f"{m} vs {f}", X[:, i], y, xlabel=f, ylabel=m))
            out.outputs["global_sensitivity"] = sens
        # ---- paired comparisons against a baseline
        if p.baseline_index is not None:
            if p.baseline_index >= len(configs):
                raise InputValidationError("baseline_index out of range")
            comps = []
            for m in ex.metrics:
                pvals = []
                for ci in range(len(configs)):
                    if ci == p.baseline_index:
                        continue
                    a = {r["repetition"]: r[m] for r in rows if r["config"] == p.baseline_index and r[m] is not None}
                    b = {r["repetition"]: r[m] for r in rows if r["config"] == ci and r[m] is not None}
                    reps = sorted(set(a) & set(b))
                    d = np.array([b[r] - a[r] for r in reps])
                    ent = {"metric": m, "config": ci, "baseline": p.baseline_index, "n_pairs": len(reps),
                           "mean_difference": float(d.mean()) if len(d) else None}
                    if len(d) >= 2 and np.any(d != 0):
                        w = stats.wilcoxon(d)
                        ent["wilcoxon_p"] = float(w.pvalue)
                        pvals.append((len(comps), float(w.pvalue)))
                        if len(d) < 6:
                            ent["note"] = "fewer than 6 pairs: the exact Wilcoxon test cannot reach p < 0.05"
                    else:
                        ent["wilcoxon_p"] = None
                    comps.append(ent)
                if pvals:
                    adj = _holm([pv for _, pv in pvals])
                    for (idx, _), a_ in zip(pvals, adj, strict=True):
                        comps[idx]["p_holm"] = a_
            out.outputs["comparisons"] = comps
            if not p.common_random_numbers:
                out.warnings.append("paired comparisons without common random numbers pair repetitions by index only")
        # ---- reproducibility
        if p.verify_reproducibility and rows and rows[0]["status"] == "succeeded":
            r0 = rows[0]
            again = self._child(ex.engine_id, ex.algorithm_id, self._inputs_for(ex.fixed_parameters, configs[0]),
                                r0["seed"], ctx)
            h = stable_hash(again.outputs) if again.status == ExecutionStatus.SUCCEEDED else None
            out.outputs["reproducibility"] = {"rerun_hash": h, "original_hash": r0["result_hash"],
                                              "identical": h == r0["result_hash"]}
            out.check("rerun_reproduces_first_run", h == r0["result_hash"], out.outputs["reproducibility"])
        out.outputs["experiment_hash"] = stable_hash([{k: v for k, v in r.items() if k != "execution_id"} for r in rows])
        out.check("no_failed_runs", not failures, len(failures), severity="warning")
        out.check("all_metrics_extracted", not missing_metrics, sorted(missing_metrics), severity="warning")
        for s in summary[:20]:
            for m in ex.metrics:
                st = s[m]
                if st.get("n", 0) >= 2 and st.get("std") is not None and np.isfinite(st["std"]):
                    out.uncertainty.append(UncertaintyEstimate(
                        quantity=f"{m} @ config {s['config']}", estimate=st["mean"], std=st["std"],
                        lower=st["ci_low"], upper=st["ci_high"], level=p.confidence, kind="confidence_interval",
                        source="aleatoric", method="Student t over repetitions",
                        interpretation="Interval for the mean metric over seeds; reflects run-to-run (seed) variability only."))
        if p.report:
            out.outputs["environment"] = environment_info(p.include_git)
            out.outputs["report_markdown"] = self._report(ex, design, meta, summary, out.outputs, fnames, p)
        return out

    @staticmethod
    def _report(ex: ExperimentDefinition, design: str, meta: dict[str, Any], summary: list[dict[str, Any]],
                o: dict[str, Any], fnames: list[str], p: RunExperimentInputs) -> str:
        def fmt(v: Any) -> str:
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                return "–"
            if isinstance(v, float):
                return f"{v:.6g}"
            return str(v)

        env = o["environment"]
        L = [f"# Experiment report: {ex.name}", "", *([ex.description, ""] if ex.description else []),
             "## Setup", f"- Target: `{ex.engine_id}.{ex.algorithm_id}`", f"- Design: {design}"
             + (f" (resolution {meta['resolution']})" if meta.get("resolution") else ""),
             f"- Factors: {', '.join(fnames) or 'none'}", f"- Repetitions: {ex.repetitions}; base seed: {ex.seed}; "
             f"common random numbers: {p.common_random_numbers}",
             f"- Runs: {o['n_runs']} ({o['n_failed']} failed)", f"- Metrics: {', '.join(ex.metrics)}",
             f"- Fixed inputs hash: `{stable_hash(ex.fixed_parameters)[:16]}`", f"- Experiment hash: `{o['experiment_hash'][:16]}`",
             ""]
        for m in ex.metrics:
            L += [f"## Results: `{m}`", "", "| config | " + " | ".join(fnames) + f" | mean | std | {p.confidence:.0%} CI | n |",
                  "|" + "---|" * (len(fnames) + 5)]
            for s in summary:
                st = s[m]
                ci = f"[{fmt(st.get('ci_low'))}, {fmt(st.get('ci_high'))}]"
                L.append(f"| {s['config']} | " + " | ".join(fmt(s[f]) for f in fnames)
                         + f" | {fmt(st.get('mean'))} | {fmt(st.get('std'))} | {ci} | {st['n']} |")
            eff = (o.get("effects") or {}).get(m)
            if eff:
                L += ["", "### Effects", ""]
                for f, e in eff["main_effects"].items():
                    if "effect_high_minus_low" in e:
                        L.append(f"- main effect {f} ({e['low']} → {e['high']}): {fmt(e['effect_high_minus_low'])}")
                    else:
                        L.append(f"- {f}: level means {', '.join(f'{k}={fmt(v)}' for k, v in e['level_means'].items())}")
                for k, v in eff.get("interaction_effects", {}).items():
                    L.append(f"- interaction {k}: {fmt(v)}")
                if eff.get("anova"):
                    L += ["", "| term | SS | df | F | p | η² |", "|---|---|---|---|---|---|"]
                    L += [f"| {a['term']} | {fmt(a['sum_sq'])} | {fmt(a['df'])} | {fmt(a['F'])} | {fmt(a['p_value'])} | "
                          f"{fmt(a['eta_sq'])} |" for a in eff["anova"]]
                if eff.get("aliasing_warning"):
                    L.append(f"\n> {eff['aliasing_warning']}")
            L.append("")
        if o.get("comparisons"):
            L += ["## Paired comparisons vs baseline", "", "| metric | config | mean diff | Wilcoxon p | Holm p |",
                  "|---|---|---|---|---|"]
            L += [f"| {c['metric']} | {c['config']} | {fmt(c['mean_difference'])} | {fmt(c.get('wilcoxon_p'))} | "
                  f"{fmt(c.get('p_holm'))} |" for c in o["comparisons"]]
            L.append("")
        if "reproducibility" in o:
            L += ["## Reproducibility", f"- Re-run of config 0 / repetition 0 with the same seed produced "
                  f"{'an identical' if o['reproducibility']['identical'] else 'a DIFFERENT'} output hash.", ""]
        L += ["## Environment", f"- Python {env['python']} on {env['platform']}", f"- Git commit: {env['git_commit']}",
              "- Packages: " + ", ".join(f"{k} {v}" for k, v in env["packages"].items()), ""]
        return "\n".join(L)

    @algorithm("analyze_factorial", inputs=AnalyzeInputs, capabilities=["main_effects", "interaction_effects", "anova"],
               backend="numpy + statsmodels (Type II ANOVA)")
    def analyze_factorial(self, p: AnalyzeInputs, ctx) -> Out:
        """Effects and ANOVA for an externally produced run table (factor columns + numeric responses)."""
        for r in p.rows:
            for f in p.factors + p.responses:
                if f not in r:
                    raise InputValidationError(f"row missing column {f!r}")
            for m in p.responses:
                if not isinstance(r[m], (int, float)) or isinstance(r[m], bool) or not math.isfinite(r[m]):
                    raise InputValidationError(f"response {m!r} must be a finite number in every row")
        eff = {m: analyze_effects(p.rows, p.factors, m) for m in p.responses}
        out = Out({"effects": eff})
        for m, e in eff.items():
            if e.get("anova"):
                out.visualizations.append(viz.table(f"ANOVA: {m}", ["term", "sum_sq", "df", "F", "p_value", "eta_sq"],
                                                    [[a[k] for k in ("term", "sum_sq", "df", "F", "p_value", "eta_sq")]
                                                     for a in e["anova"]]))
        return out

    @algorithm("reproducibility_check", inputs=ReproInputs, capabilities=["reproducibility_verification", "seed_management"],
               backend="stable SHA-256 hashing of child outputs")
    def reproducibility_check(self, p: ReproInputs, ctx) -> Out:
        """Re-run one request n times with the same seed and compare output hashes; optionally show seed sensitivity."""
        def h(res) -> str | None:
            if res.status != ExecutionStatus.SUCCEEDED:
                return None
            o = to_jsonable(res.outputs)
            for path in p.ignore_paths:
                o.pop(path, None)
            return stable_hash(o)

        hashes, errs = [], []
        for _ in range(p.n_reruns):
            ctx.check_cancelled()
            r = self._child(p.target_engine_id, p.target_algorithm_id, p.inputs, p.seed, ctx)
            hashes.append(h(r))
            if r.errors:
                errs.append(r.errors[:2])
        identical = len(set(hashes)) == 1 and hashes[0] is not None
        res: dict[str, Any] = {"hashes": hashes, "identical": identical, "errors": errs}
        if p.check_seed_sensitivity:
            r2 = self._child(p.target_engine_id, p.target_algorithm_id, p.inputs, p.seed + 1, ctx)
            res["different_seed_hash"] = h(r2)
            res["seed_sensitive"] = h(r2) != hashes[0]
            from ucip.core.registry import get_registry

            res["target_declared_deterministic"] = bool(get_registry().get(p.target_engine_id)._algo(p.target_algorithm_id).deterministic)
        out = Out(res)
        out.check("same_seed_identical_outputs", identical, hashes)
        if errs:
            out.warnings.append("some reruns failed")
        return out

    @algorithm("successive_halving", inputs=HalvingInputs,
               capabilities=["adaptive_budget_allocation", "successive_halving", "multi_fidelity_selection"],
               backend="successive halving (Jamieson & Talwalkar 2016) over in-process child executions",
               complexity="O(arms * log_eta(max/min)) target runs per budget unit",
               references=["Jamieson & Talwalkar 2016", "Li et al. 2018 (Hyperband)"],
               assumptions=["Low-budget rankings are informative about high-budget rankings (the method's premise)",
                            "With repetitions as the budget, noise averages out as 1/sqrt(budget)"])
    def successive_halving(self, p: HalvingInputs, ctx) -> Out:
        """Spend more budget on promising configurations: evaluate all arms cheaply, keep the best 1/eta, multiply the
        budget by eta, repeat. Reports the ranking per round and the cost against evaluating every arm at full budget."""
        if p.min_budget > p.max_budget:
            raise InputValidationError("min_budget must be <= max_budget")
        rounds = []
        b = p.min_budget
        while True:
            rounds.append(min(b, p.max_budget))
            if b >= p.max_budget:
                break
            b *= p.eta
        sign = 1.0 if p.direction == "minimize" else -1.0
        planned, k = 0, len(p.arms)
        for rb in rounds:
            planned += k * (1 if p.fidelity_parameter else rb)
            k = max(1, math.ceil(k / p.eta))
        if planned > p.max_total_runs:
            raise InputValidationError(f"schedule needs {planned} target runs > max_total_runs={p.max_total_runs}")
        alive = list(range(len(p.arms)))
        history, runs = [], 0
        scores: dict[int, float | None] = {}
        for ri, rb in enumerate(rounds):
            scores = {}
            for a in alive:
                ctx.check_cancelled()
                cfg = dict(p.arms[a])
                if p.fidelity_parameter:
                    cfg[p.fidelity_parameter] = rb
                    seeds = [ctx.derive_seed(a)]  # the same seed for an arm at every budget
                else:
                    seeds = [ctx.derive_seed(10_000 * a + j) for j in range(rb)]
                vals = []
                for sd in seeds:
                    res = self._child(p.target_engine_id, p.target_algorithm_id, self._inputs_for(p.fixed_inputs, cfg),
                                      sd, ctx)
                    runs += 1
                    v = _metric_value(_result_view(res), p.objective) if res.status == ExecutionStatus.SUCCEEDED else None
                    if v is not None and not _failed_validation(res):  # an untrusted value must not steer the search
                        vals.append(v)
                scores[a] = float(np.mean(vals)) if vals else None
            ranked = sorted([a for a in alive if scores[a] is not None], key=lambda a: sign * scores[a])
            failed = [a for a in alive if scores[a] is None]
            keep = max(1, math.ceil(len(alive) / p.eta)) if ri < len(rounds) - 1 else 1
            history.append({"round": ri, "budget": rb, "evaluated": len(alive),
                            "scores": {str(a): scores[a] for a in alive}, "kept": ranked[:keep], "failed_arms": failed})
            if not ranked:
                raise InputValidationError(f"every arm failed in round {ri} (objective {p.objective!r} missing?)")
            alive = ranked[:keep]
        best = alive[0]
        full_cost = len(p.arms) * (1 if p.fidelity_parameter else p.max_budget)
        out = Out({"best_arm": best, "best_config": p.arms[best], "best_score": scores[best], "rounds": history,
                   "target_runs": runs, "budget_schedule": rounds,
                   "cost_vs_full_budget": {"runs": runs, "full_runs": full_cost,
                                           "note": "with a fidelity parameter each run costs its budget; runs are "
                                                   "counted, not budget units"}})
        out.check("schedule_within_limit", runs <= p.max_total_runs, runs)
        out.warnings.append("Successive halving can drop the best arm when low-budget rankings are noisy; check "
                            "round-0 score spread against the differences between arms.")
        return out

    @algorithm("hyperparameter_search", deterministic=False, inputs=HPOInputs, capabilities=["hyperparameter_optimization", "random_search",
               "bayesian_optimization"], backend="numpy random search / sklearn GaussianProcessRegressor + expected improvement",
               assumptions=["The objective is evaluated by executing the target algorithm; noise is averaged over repetitions"])
    def hyperparameter_search(self, p: HPOInputs, ctx) -> Out:
        """Random search or GP-EI Bayesian optimisation over a mixed search space of the target algorithm's inputs."""
        if p.n_trials * p.repetitions > MAX_RUNS:
            raise InputValidationError(f"n_trials × repetitions exceeds {MAX_RUNS}")
        names = list(p.search_space)
        dims = []
        for n in names:
            s = p.search_space[n]
            if "choices" in s:
                if not isinstance(s["choices"], list) or not s["choices"]:
                    raise InputValidationError(f"{n}: choices must be a non-empty list")
                dims.append(("cat", s["choices"]))
            else:
                try:
                    lo, hi = float(s["low"]), float(s["high"])
                except (KeyError, TypeError, ValueError):
                    raise InputValidationError(f"{n}: need numeric low and high (or choices)") from None
                if not lo < hi:
                    raise InputValidationError(f"{n}: low must be < high")
                log = bool(s.get("log", False))
                if log and lo <= 0:
                    raise InputValidationError(f"{n}: log scale needs low > 0")
                dims.append(("int" if s.get("integer") else "float", (lo, hi, log)))
        if p.method == "gp_ei" and any(d[0] == "cat" for d in dims):
            raise InputValidationError("gp_ei supports numeric dimensions only; use method='random' for categorical choices")
        rng = ctx.rng()
        sign = 1.0 if p.direction == "minimize" else -1.0

        def decode(u: np.ndarray) -> dict[str, Any]:
            cfg = {}
            for n, (kind, spec), ui in zip(names, dims, u, strict=True):
                if kind == "cat":
                    cfg[n] = spec[min(int(ui * len(spec)), len(spec) - 1)]
                else:
                    lo, hi, log = spec
                    v = math.exp(math.log(lo) + ui * (math.log(hi) - math.log(lo))) if log else lo + ui * (hi - lo)
                    cfg[n] = int(round(v)) if kind == "int" else float(v)
            return cfg

        seeds = [int(s.generate_state(1)[0] % (2**31 - 1)) for s in np.random.SeedSequence(ctx.seed or 0).spawn(p.repetitions)]

        def evaluate(cfg: dict[str, Any]) -> tuple[float | None, list[str]]:
            vals, errs = [], []
            for sd in seeds:
                res = self._child(p.target_engine_id, p.target_algorithm_id, self._inputs_for(p.fixed_inputs, cfg), sd, ctx)
                if res.status != ExecutionStatus.SUCCEEDED:
                    errs += res.errors[:1]
                    continue
                if bad := _failed_validation(res):
                    errs.append(f"run failed its own validation ({', '.join(bad)}); objective not used")
                    continue
                v = _metric_value(_result_view(res), p.objective)
                if v is None:
                    errs.append(f"objective {p.objective!r} missing or non-numeric")
                else:
                    vals.append(v)
            return (float(np.mean(vals)) if vals else None), errs

        U_hist: list[np.ndarray] = []
        y_hist: list[float] = []
        trials = []
        n_init = min(p.n_initial, p.n_trials)
        from scipy.stats import qmc

        init_U = qmc.LatinHypercube(d=len(names), seed=int(rng.integers(0, 2**31 - 1))).random(n_init) \
            if p.method == "gp_ei" else rng.random((p.n_trials, len(names)))
        gp = None
        for t in range(p.n_trials):
            ctx.check_cancelled()
            if p.method == "random" or t < n_init or len(y_hist) < 2:
                u = init_U[t] if t < len(init_U) else rng.random(len(names))
                how = "random" if p.method == "random" else "initial"
            else:
                from sklearn.gaussian_process import GaussianProcessRegressor
                from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

                Y = np.array(y_hist)
                mu_y, sd_y = Y.mean(), Y.std() or 1.0
                gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=np.full(len(names), 0.3), nu=2.5)
                                              + WhiteKernel(1e-4, (1e-8, 1e-1)), normalize_y=False, n_restarts_optimizer=2,
                                              random_state=int(rng.integers(0, 2**31 - 1)))
                import warnings

                from sklearn.exceptions import ConvergenceWarning

                with warnings.catch_warnings():  # hyperparameter bounds hits are routine on small, noise-free data
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    gp.fit(np.array(U_hist), (Y - mu_y) / sd_y)
                cand = rng.random((2048, len(names)))
                best_u = np.array(U_hist)[int(np.argmin(Y))]
                local = np.clip(best_u + 0.05 * rng.standard_normal((512, len(names))), 0, 1)
                cand = np.vstack([cand, local])
                m, s = gp.predict(cand, return_std=True)
                s = np.maximum(s, 1e-12)
                best = ((Y - mu_y) / sd_y).min()
                z = (best - m) / s
                ei = (best - m) * stats.norm.cdf(z) + s * stats.norm.pdf(z)
                u = cand[int(np.argmax(ei))]
                how = "gp_ei"
            cfg = decode(u)
            val, errs = evaluate(cfg)
            trials.append({"trial": t, "proposal": how, "params": cfg, "objective": val, "errors": errs[:2]})
            if val is not None:
                U_hist.append(np.asarray(u, float))
                y_hist.append(sign * val)
            ctx.progress((t + 1) / p.n_trials, f"trial {t + 1}/{p.n_trials}")
        ok = [tr for tr in trials if tr["objective"] is not None]
        if not ok:
            raise InputValidationError("every trial failed: " + "; ".join(sum((tr["errors"] for tr in trials), [])[:3]))
        best = min(ok, key=lambda tr: sign * tr["objective"])
        trace = list(np.minimum.accumulate([sign * tr["objective"] if tr["objective"] is not None else np.inf
                                            for tr in trials]) * sign)
        out = Out({"best_params": best["params"], "best_objective": best["objective"], "best_trial": best["trial"],
                   "trials": trials, "best_so_far": [None if not np.isfinite(v) else float(v) for v in trace],
                   "n_failed": len(trials) - len(ok), "method": p.method, "direction": p.direction},
                  assumptions=["Search is over the unit cube mapped to the declared ranges (log-uniform where log=true)."])
        out.visualizations.append(viz.line("Best objective so far", list(range(len(trace))),
                                           {"best": [float(v) if np.isfinite(v) else None for v in trace],
                                            "trial": [tr["objective"] for tr in trials]}, "trial", p.objective,
                                           mode="lines+markers"))
        out.check("no_failed_trials", len(ok) == len(trials), len(trials) - len(ok), severity="warning")
        return out

    @algorithm("response_surface", deterministic=False, inputs=ResponseSurfaceInputs, capabilities=["synthetic_response", "benchmark_functions"],
               backend="sympy safe expression + seeded Gaussian noise")
    def response_surface(self, p: ResponseSurfaceInputs, ctx) -> Out:
        """Evaluate a known response y = f(factors) + N(0, noise_std²); a ground-truth target for experiments."""
        names = list(p.values)
        expr = parse_expression(p.expression, names)
        unknown = {str(s) for s in expr.free_symbols} - set(names)
        if unknown:
            raise InputValidationError(f"expression uses factors without values: {sorted(unknown)}")
        y_true = float(compile_numeric(expr, names)(*p.values.values()))
        if not math.isfinite(y_true):
            raise InputValidationError("response is not finite at these values")
        noise = float(ctx.rng().normal(0, p.noise_std)) if p.noise_std > 0 else 0.0
        return Out({"y": y_true + noise, "y_true": y_true, "noise": noise})
