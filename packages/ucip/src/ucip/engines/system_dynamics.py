"""Engine 10 — System Dynamics Engine: stock-and-flow models with safe expressions, material delays, Euler/RK4/RK45
simulation, causal-loop extraction with loop polarity, scenario comparison, model templates and XMILE import."""

from __future__ import annotations

import re
from typing import Any, Literal

import networkx as nx
import numpy as np
import sympy as sp
from pydantic import Field, model_validator
from scipy import integrate

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.safexml import parse_xml
from ucip.core.schemas import ImplementationStatus, Spec
from ucip.engines._shared import downsample
from ucip.engines._shared.graphs import canonical_cycle

RESERVED = {"t", "pi", "E", "e", "I", "oo", "inf"}
MAX_VARS = 500
MAX_STEPS = 2_000_000


# ============================================================================ schema
class Stock(Spec):
    name: str
    initial: float | str = Field(0.0, description="number or expression of parameters")
    non_negative: bool = Field(False, description="stop outflow-driven decrease below zero")
    units: str | None = None


class Flow(Spec):
    name: str
    rate: str = Field(..., description="safe expression of stocks, auxiliaries, flows, delays, parameters and t")
    source: str | None = Field(None, description="stock drained by the flow (None = cloud/source)")
    target: str | None = Field(None, description="stock filled by the flow (None = cloud/sink)")
    units: str | None = None


class Auxiliary(Spec):
    name: str
    expression: str
    units: str | None = None


class MaterialDelay(Spec):
    name: str = Field(..., description="name of the delayed outflow (usable in expressions)")
    input: str = Field(..., description="inflow rate expression entering the delay")
    delay_time: float | str = Field(..., description="average delay (number or expression)")
    order: Literal[1, 3] = 3
    source: str | None = Field(None, description="stock drained by the delay input")
    target: str | None = Field(None, description="stock receiving the delay output")
    initialize_steady_state: bool = Field(True, description="initialise hidden stocks at input(t0) * T / order")


class Lookup(Spec):
    """Graphical (table) function: clamped piecewise-linear interpolation through (x, y) points."""

    x: list[float] = Field(..., min_length=2, max_length=1000, description="strictly increasing")
    y: list[float] = Field(..., min_length=2, max_length=1000)

    @model_validator(mode="after")
    def _check(self) -> Lookup:
        from ucip.core.expressions import check_lookup

        check_lookup("lookup", self.x, self.y)
        return self


class TimeSpec(Spec):
    start: float = 0.0
    stop: float = 100.0
    dt: float = Field(0.25, gt=0)
    save_every: int = Field(1, ge=1)

    @model_validator(mode="after")
    def _dt_tiles_horizon(self):
        span = self.stop - self.start
        steps = span / self.dt
        if span > 0 and abs(steps - round(steps)) > 1e-9 * max(1.0, steps):
            # A fixed-step run would end before (or after) time.stop; never truncate silently.
            n = max(1, int(steps))
            raise ValueError(f"time.dt = {self.dt} does not divide stop - start = {span} ({steps:.4g} steps); "
                             f"use dt = {span / n:.6g} or {span / (n + 1):.6g}, or stop = {self.start + n * self.dt:.6g}")
        return self


class StockFlowModel(Spec):
    name: str = "model"
    stocks: list[Stock] = Field(..., min_length=1)
    flows: list[Flow] = []
    auxiliaries: list[Auxiliary] = []
    delays: list[MaterialDelay] = []
    parameters: dict[str, float] = {}
    lookups: dict[str, Lookup] = Field({}, description="graphical functions, callable in expressions as name(x)")
    time: TimeSpec = Field(default_factory=TimeSpec)

    @model_validator(mode="after")
    def _names(self) -> StockFlowModel:
        names = ([s.name for s in self.stocks] + [f.name for f in self.flows] + [a.name for a in self.auxiliaries]
                 + [d.name for d in self.delays] + list(self.parameters) + list(self.lookups))
        if len(names) > MAX_VARS:
            raise ValueError(f"model too large (> {MAX_VARS} variables)")
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError(f"duplicate names: {sorted(dup)}")
        bad = [n for n in names if not n.isidentifier() or n.startswith("_") or n in RESERVED or "__" in n]
        if bad:
            raise ValueError(f"invalid identifiers (use letters/digits/single underscores, not reserved words): {bad}")
        stocks = {s.name for s in self.stocks}
        for f in [*self.flows, *self.delays]:
            for end in (f.source, f.target):
                if end is not None and end not in stocks:
                    raise ValueError(f"'{f.name}' connects to unknown stock '{end}'")
        if self.time.stop <= self.time.start:
            raise ValueError("time.stop must exceed time.start")
        return self


def translate_builtins(text: str) -> str:
    """Translate SD built-ins STEP/RAMP/PULSE, IF THEN ELSE and TIME into whitelisted expressions."""
    text = re.sub(r"\bTIME\b", "t", text)
    text = re.sub(r"\bIF\s+THEN\s+ELSE\s*\(", "if_then_else(", text, flags=re.IGNORECASE)

    def args_of(s: str, start: int) -> tuple[list[str], int]:
        depth, cur, out, i = 0, "", [], start
        while i < len(s):
            ch = s[i]
            if ch == "(":
                depth += 1
                if depth > 1:
                    cur += ch
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    out.append(cur)
                    return out, i
                cur += ch
            elif ch == "," and depth == 1:
                out.append(cur)
                cur = ""
            else:
                cur += ch
            i += 1
        raise InputValidationError("unbalanced parentheses")

    for _ in range(100):
        m = re.search(r"\b(STEP|RAMP|PULSE)\s*\(", text, flags=re.IGNORECASE)
        if not m:
            break
        fn = m.group(1).upper()
        args, end = args_of(text, m.end() - 1)
        a = [f"({x.strip()})" for x in args]
        if fn == "STEP" and len(a) == 2:
            rep = f"({a[0]}*Heaviside(t-{a[1]}, 1))"
        elif fn == "RAMP" and len(a) in (2, 3):
            rep = f"({a[0]}*(Max(t-{a[1]},0)" + (f"-Max(t-{a[2]},0)))" if len(a) == 3 else "))")
        elif fn == "PULSE" and len(a) == 2:
            rep = f"(Heaviside(t-{a[0]}, 1)-Heaviside(t-{a[0]}-{a[1]}, 1))"
        else:
            raise InputValidationError(f"unsupported arguments for {fn}")
        text = text[: m.start()] + rep + text[end + 1:]
    return text


class CompiledModel:
    """Symbolic compilation of a stock-flow model into an ODE right-hand side."""

    def __init__(self, m: StockFlowModel, param_overrides: dict[str, float] | None = None,
                 initial_overrides: dict[str, float] | None = None) -> None:
        self.m = m
        self.params = {**m.parameters, **(param_overrides or {})}
        unknown = set(param_overrides or {}) - set(m.parameters)
        if unknown:
            raise InputValidationError(f"unknown parameters overridden: {sorted(unknown)}")
        self.stocks = [s.name for s in m.stocks]
        self.lookups = {k: (lk.x, lk.y) for k, lk in m.lookups.items()}
        self.hidden: list[str] = []
        for d in m.delays:
            self.hidden += [f"{d.name}__s{k}" for k in range(1, d.order + 1)]
        self.state = self.stocks + self.hidden
        self.aux = {a.name: a.expression for a in m.auxiliaries}
        self.flows = {f.name: f.rate for f in m.flows}
        self.delay_inputs = {f"{d.name}__in": d.input for d in m.delays}
        names = ["t", *self.stocks, *self.params, *self.aux, *self.flows, *[d.name for d in m.delays], *self.delay_inputs]
        self.sym = {n: sp.Symbol(n, real=True) for n in names + self.hidden + [f"{d.name}__T" for d in m.delays]}
        allowed = set(names) - set(self.delay_inputs)
        self.direct: dict[str, sp.Expr] = {}
        for name, txt in {**self.aux, **self.flows, **self.delay_inputs}.items():
            try:
                self.direct[name] = parse_expression(translate_builtins(str(txt)), allowed - {name}, lookups=self.lookups)
            except InputValidationError as exc:
                raise InputValidationError(f"in '{name}': {exc}") from None
        for d in m.delays:
            T = parse_expression(translate_builtins(str(d.delay_time)), set(self.params) | set(self.aux), lookups=self.lookups)
            self.direct[f"{d.name}__T"] = T
            self.direct[d.name] = self.sym[f"{d.name}__s{d.order}"] / (T / d.order)
        # dependency graph among computed variables (aux, flows, delay outputs/inputs)
        computed = set(self.direct)
        dep = nx.DiGraph()
        dep.add_nodes_from(computed)
        for v, e in self.direct.items():
            for s in e.free_symbols:
                if s.name in computed:
                    dep.add_edge(s.name, v)
        try:
            order = list(nx.topological_sort(dep))
        except nx.NetworkXUnfeasible:
            cyc = nx.find_cycle(dep)
            raise InputValidationError(f"algebraic loop (simultaneous equations) among: {[c[0] for c in cyc]}") from None
        self.full: dict[str, sp.Expr] = {}
        for v in order:
            e = self.direct[v]
            self.full[v] = e.xreplace({self.sym[u]: self.full[u] for u in computed if u in self.full and self.sym[u] in e.free_symbols})
        pdict = {self.sym[k]: sp.Float(v) for k, v in self.params.items()}
        self.full_num = {k: v.xreplace(pdict) for k, v in self.full.items()}
        rhs: dict[str, sp.Expr] = {s: sp.Integer(0) for s in self.state}
        for f in m.flows:
            if f.source:
                rhs[f.source] -= self.sym[f.name]
            if f.target:
                rhs[f.target] += self.sym[f.name]
        for d in m.delays:
            n = d.order
            inp, T = self.sym[f"{d.name}__in"], self.sym[f"{d.name}__T"]
            for k in range(1, n + 1):
                s_k = self.sym[f"{d.name}__s{k}"]
                prev = inp if k == 1 else self.sym[f"{d.name}__s{k - 1}"] / (T / n)
                rhs[f"{d.name}__s{k}"] = prev - s_k / (T / n)
            if d.source:
                rhs[d.source] -= inp
            if d.target:
                rhs[d.target] += self.sym[d.name]
        sub = {self.sym[k]: v for k, v in self.full_num.items()}
        self.rhs_expr = {s: rhs[s].xreplace(sub).xreplace(pdict) for s in self.state}
        self.argnames = ["t", *self.state]
        self.rhs_fn = compile_numeric(sp.Tuple(*[self.rhs_expr[s] for s in self.state]), self.argnames)
        self.var_fns = {k: compile_numeric(v, self.argnames) for k, v in self.full_num.items() if "__" not in k}
        self.nonneg = np.array([s.non_negative for s in m.stocks] + [True] * len(self.hidden))
        # initial values
        y0 = []
        for s in m.stocks:
            if initial_overrides and s.name in initial_overrides:
                y0.append(float(initial_overrides[s.name]))
            elif isinstance(s.initial, str):
                e = parse_expression(translate_builtins(s.initial), set(self.params), lookups=self.lookups)
                y0.append(float(e.xreplace(pdict)))
            else:
                y0.append(float(s.initial))
        bad = set(initial_overrides or {}) - set(self.stocks)
        if bad:
            raise InputValidationError(f"unknown stocks in initial overrides: {sorted(bad)}")
        y0 += [0.0] * len(self.hidden)
        self.y0 = np.array(y0, dtype=float)
        t0 = m.time.start
        for d in m.delays:
            if d.initialize_steady_state:
                fi = compile_numeric(self.full_num[f"{d.name}__in"], self.argnames)
                fT = compile_numeric(self.full_num[f"{d.name}__T"], self.argnames)
                inp0, T0 = float(fi(t0, *self.y0)), float(fT(t0, *self.y0))
                for k in range(1, d.order + 1):
                    self.y0[self.state.index(f"{d.name}__s{k}")] = inp0 * T0 / d.order

    def f(self, t: float, y: np.ndarray) -> np.ndarray:
        return self._f(t, y)[0]

    def _f(self, t: float, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Right-hand side and the rate the non_negative rule suppressed (material it creates per unit time)."""
        d = np.array(self.rhs_fn(t, *y), dtype=float)
        sup = np.zeros_like(d)
        if self.nonneg.any():
            hit = self.nonneg & (y <= 0) & (d < 0)
            sup[hit] = -d[hit]
            d = np.where(hit, 0.0, d)
        return d, sup

    def simulate(self, method: str, ctx=None) -> tuple[np.ndarray, np.ndarray]:
        ts = self.m.time
        n = int(round((ts.stop - ts.start) / ts.dt))
        if n > MAX_STEPS:
            raise InputValidationError(f"too many time steps ({n})")
        self.clamp_accounting = None
        if method == "rk45":
            t_eval = ts.start + ts.dt * np.arange(0, n + 1, ts.save_every)
            sol = integrate.solve_ivp(self.f, (ts.start, ts.stop), self.y0, method="RK45", t_eval=t_eval, rtol=1e-9, atol=1e-11)
            if not sol.success:
                raise InputValidationError(f"integration failed: {sol.message}")
            return sol.t, sol.y.T
        y = self.y0.copy()
        T, Y = [ts.start], [y.copy()]
        h = ts.dt
        # material the non_negative rule adds, per state: suppressed outflow (weighted as the integrator weights the
        # rates) plus what the post-step clamp at zero adds back; the number of steps where either was active
        suppressed, clamped, active = np.zeros(len(y)), np.zeros(len(y)), 0
        for k in range(n):
            if ctx is not None and k % 5000 == 0:
                ctx.check_cancelled()
            t = ts.start + k * h
            if method == "euler":
                k1, s1 = self._f(t, y)
                y = y + h * k1
                sup = h * s1
            else:
                k1, s1 = self._f(t, y)
                k2, s2 = self._f(t + h / 2, y + h / 2 * k1)
                k3, s3 = self._f(t + h / 2, y + h / 2 * k2)
                k4, s4 = self._f(t + h, y + h * k3)
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                sup = h / 6 * (s1 + 2 * s2 + 2 * s3 + s4)
            if self.nonneg.any():
                add = np.where(self.nonneg, np.maximum(-y, 0.0), 0.0)
                y = y + add
                clamped += add
                suppressed += sup
                active += bool(add.any() or sup.any())
            if (k + 1) % ts.save_every == 0:
                T.append(t + h)
                Y.append(y.copy())
        self.clamp_accounting = {"suppressed_outflow": suppressed, "added_by_clamp": clamped, "steps_active": active}
        return np.array(T), np.array(Y)

    def variables(self, T: np.ndarray, Y: np.ndarray) -> dict[str, np.ndarray]:
        out = {s: Y[:, i] for i, s in enumerate(self.stocks)}
        for k, fn in self.var_fns.items():
            out[k] = np.broadcast_to(np.asarray(fn(T, *Y.T), dtype=float), T.shape).copy()
        return out


def _templates(name: str) -> StockFlowModel:
    if name == "logistic":
        return StockFlowModel(name="logistic population", stocks=[Stock(name="P", initial="P0")],
                              flows=[Flow(name="net_growth", rate="r*P*(1 - P/K)", target="P")],
                              parameters={"r": 0.1, "K": 1000.0, "P0": 10.0}, time=TimeSpec(stop=150, dt=0.125))
    if name == "bass":
        return StockFlowModel(name="Bass diffusion", stocks=[Stock(name="Potential", initial="N - A0"), Stock(name="Adopters", initial="A0")],
                              flows=[Flow(name="adoption", rate="(p + q*Adopters/N)*Potential", source="Potential", target="Adopters")],
                              parameters={"p": 0.03, "q": 0.38, "N": 1000.0, "A0": 0.0}, time=TimeSpec(stop=30, dt=0.0625))
    if name == "sir":
        return StockFlowModel(name="SIR epidemic", stocks=[Stock(name="Susceptible", initial="N - I0"), Stock(name="Infected", initial="I0"),
                                                         Stock(name="Recovered", initial=0.0)],
                              flows=[Flow(name="infection", rate="beta*Susceptible*Infected/N", source="Susceptible", target="Infected"),
                                     Flow(name="recovery", rate="gamma*Infected", source="Infected", target="Recovered")],
                              parameters={"beta": 0.4, "gamma": 0.1, "N": 1000.0, "I0": 1.0}, time=TimeSpec(stop=160, dt=0.125))
    if name == "inventory":
        return StockFlowModel(
            name="inventory with supply-line delay",
            stocks=[Stock(name="Inventory", initial="desired_inventory")],
            flows=[Flow(name="shipments", rate="demand", source="Inventory")],
            auxiliaries=[Auxiliary(name="demand", expression="base_demand + STEP(demand_step, 10)"),
                         Auxiliary(name="orders", expression="Max(0, demand + (desired_inventory - Inventory)/adjustment_time)")],
            delays=[MaterialDelay(name="deliveries", input="orders", delay_time="lead_time", order=3, target="Inventory")],
            parameters={"base_demand": 100.0, "demand_step": 20.0, "desired_inventory": 400.0, "adjustment_time": 4.0, "lead_time": 6.0},
            time=TimeSpec(stop=100, dt=0.0625))
    if name == "economy":
        return StockFlowModel(
            name="Solow-type capital accumulation",
            stocks=[Stock(name="Capital", initial="K0")],
            flows=[Flow(name="investment", rate="s*output", target="Capital"), Flow(name="depreciation", rate="delta*Capital", source="Capital")],
            auxiliaries=[Auxiliary(name="output", expression="A*Capital^alpha*L^(1-alpha)")],
            parameters={"s": 0.2, "delta": 0.05, "A": 1.0, "alpha": 0.33, "L": 100.0, "K0": 100.0}, time=TimeSpec(stop=200, dt=0.25))
    raise InputValidationError(f"unknown template {name}")


# ============================================================================ inputs
class SimulateInputs(Inputs):
    model: StockFlowModel
    method: Literal["euler", "rk4", "rk45"] = "euler"
    parameter_overrides: dict[str, float] = {}
    initial_overrides: dict[str, float] = {}


class LoopInputs(Inputs):
    model: StockFlowModel
    max_loop_length: int = Field(12, ge=1, le=50)
    max_loops: int = Field(1000, ge=1, le=20_000)


class DominanceInputs(Inputs):
    model: StockFlowModel
    method: Literal["euler", "rk4"] = "euler"
    parameter_overrides: dict[str, float] = {}
    max_loop_length: int = Field(12, ge=1, le=50)
    max_loops: int = Field(200, ge=1, le=2000)
    n_output_points: int = Field(400, ge=10, le=5000)


class Scenario(Spec):
    name: str
    parameters: dict[str, float] = {}
    initial: dict[str, float] = {}


class ScenarioInputs(Inputs):
    model: StockFlowModel
    scenarios: list[Scenario] = Field(..., min_length=1, max_length=50)
    outputs: list[str] | None = Field(None, description="variables to compare (default: stocks)")
    method: Literal["euler", "rk4", "rk45"] = "rk4"


class TemplateInputs(Inputs):
    template: Literal["logistic", "bass", "sir", "inventory", "economy"]
    parameter_overrides: dict[str, float] = {}
    method: Literal["euler", "rk4", "rk45"] = "rk4"
    stop: float | None = Field(None, gt=0)
    dt: float | None = Field(None, gt=0)


class VensimInputs(Inputs):
    mdl: str = Field(..., max_length=1_000_000, description="Vensim .mdl text")
    simulate: bool = True
    method: Literal["euler", "rk4", "rk45"] = "euler"


class XmileInputs(Inputs):
    xml: str = Field(..., max_length=1_000_000)
    simulate: bool = True
    method: Literal["euler", "rk4", "rk45"] = "euler"


# ============================================================================ engine
class SystemDynamicsEngine(Engine):
    id = "system_dynamics"
    number = 10
    name = "System Dynamics Engine"
    description = ("Stock-and-flow modelling: declarative stocks/flows/auxiliaries with safe expressions, first/third-order "
                   "material delays, Euler (Vensim-style), RK4 and adaptive RK45 simulation, causal-loop extraction with "
                   "reinforcing/balancing polarity, loop dominance over time, scenario/policy comparison, templates, "
                   "and XMILE and Vensim .mdl import.")
    subsystem = "simulation"
    domains = ["management", "policy", "epidemiology", "ecology", "economics", "supply chains", "energy"]
    primary_packages = ["sympy", "scipy", "numpy", "networkx"]
    optional_packages = ["BPTK-Py"]  # pysd is deliberately not used: it executes Python generated from model text
    data_modalities = ["stock-flow model definitions", "time series", "XMILE XML", "Vensim .mdl text"]
    assumptions = ["Continuous-time deterministic dynamics", "Loop polarity is evaluated locally at the initial state"]
    limitations = [
        "Algebraic loops (simultaneous auxiliaries) are rejected rather than solved iteratively.",
        "XMILE import covers stocks, flows, auxiliaries/constants, STEP/RAMP/PULSE, IF THEN ELSE with AND/OR/NOT, "
        "and continuous (clamped) graphical functions; arrays, modules, extrapolating/discrete graphical functions and "
        "DELAY/SMOOTH built-ins are not translated.",
        "Vensim .mdl import is a native subset (INTEG, constants, auxiliaries, lookups, IF THEN ELSE, DELAY1/DELAY3, STEP/RAMP/PULSE); "
        "subscripts, macros, SMOOTH and data functions are rejected. It has not been compared against Vensim output.",
        "causal_loop_analysis gives polarity at the initial state only; use loop_dominance for how loop influence shifts over a run.",
        "loop_dominance does not yet support material delays.",
    ]
    planned = ["Vensim SMOOTH/subscripts/macros", "loop dominance for models with material delays",
               "subscripted/array variables"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("Logistic growth template vs K/(1+((K-P0)/P0) e^{-rt}); third-order delay mean transit time; loop dominance "
                 "switches at the analytic inflection time; XMILE and Vensim imports reproduce closed-form Euler results.")

    def _results(self, cm: CompiledModel, T, Y, out: Out, method: str) -> dict[str, Any]:
        vars_ = cm.variables(T, Y)
        res = {"t": T, "variables": vars_, "stocks": cm.stocks, "method": method, "dt": cm.m.time.dt,
               "final": {k: float(v[-1]) for k, v in vars_.items()},
               "equations": {s: str(cm.rhs_expr[s]) for s in cm.stocks}}
        out.check("finite_trajectories", bool(np.all(np.isfinite(Y))))
        acc = getattr(cm, "clamp_accounting", None)
        if cm.nonneg.any():
            if acc is None:
                res["non_negative_material_created"] = {"tracked": False, "reason": "not tracked for adaptive rk45; use "
                                                        "euler or rk4, or check conservation_drift on a closed model"}
            else:
                names = cm.stocks + cm.hidden
                per = acc["suppressed_outflow"] + acc["added_by_clamp"]
                res["non_negative_material_created"] = {
                    "tracked": True, "total": float(per.sum()), "steps_active": int(acc["steps_active"]),
                    "per_stock": {nm: float(v) for nm, v in zip(names, per, strict=True) if v > 0},
                    "suppressed_outflow": float(acc["suppressed_outflow"].sum()),
                    "added_by_clamp": float(acc["added_by_clamp"].sum()),
                    "definition": "material the non_negative rule adds relative to the model equations: outflow "
                                  "suppressed at an empty stock (integrated with the method's weights) plus the amount "
                                  "the clamp at zero adds after a step"}
                if per.sum() > 0:
                    out.warnings.append(f"The non_negative rule added {per.sum():.6g} units of material relative to the "
                                        f"model equations over {acc['steps_active']} steps (stocks "
                                        f"{sorted(res['non_negative_material_created']['per_stock'])}): flows out of "
                                        "empty stocks are still reported at their equation values while the stock "
                                        "does not fall; model the depletion explicitly (e.g. MIN(rate, stock/dt)) if "
                                        "it matters")
        cloud = [f for f in cm.m.flows if f.source is None or f.target is None] + \
            [d for d in cm.m.delays if d.source is None or d.target is None]
        if not cloud:
            tot = Y[:, : len(cm.stocks)].sum(1) + Y[:, len(cm.stocks):].sum(1)
            drift = float(np.max(np.abs(tot - tot[0])))
            res["conservation_drift"] = drift
            out.check("closed_system_conserves_material", drift < 1e-6 * max(1.0, abs(tot[0])), drift,
                      severity="warning" if cm.nonneg.any() else "error")
        tt, *ys = downsample(T, *[vars_[s] for s in cm.stocks])
        out.visualizations.append(viz.line(f"{cm.m.name}: stocks", tt, dict(zip(cm.stocks, ys, strict=True)), "time", "value"))
        if cm.m.flows:
            fl = [f.name for f in cm.m.flows][:10]
            tt, *ys = downsample(T, *[vars_[f] for f in fl])
            out.visualizations.append(viz.line(f"{cm.m.name}: flows", tt, dict(zip(fl, ys, strict=True)), "time", "rate"))
        return res

    @algorithm("simulate", inputs=SimulateInputs, capabilities=["system_dynamics", "stock_flow_simulation", "material_delays"],
               backend="sympy compilation + Euler/RK4 | scipy RK45", complexity="O(steps * size of RHS)",
               assumptions=["Euler with fixed dt reproduces Vensim/Stella default integration"])
    def simulate(self, p: SimulateInputs, ctx) -> Out:
        """Compile a stock-flow model to an ODE and simulate it (Euler like Vensim, RK4, or adaptive RK45)."""
        cm = CompiledModel(p.model, p.parameter_overrides, p.initial_overrides)
        T, Y = cm.simulate(p.method, ctx)
        out = Out({})
        out.outputs.update(self._results(cm, T, Y, out, p.method))
        if p.method == "euler":
            out.warnings.append("Euler integration error is O(dt); verify with a smaller dt or method='rk45'.")
        return out

    @algorithm("causal_loop_analysis", inputs=LoopInputs, capabilities=["causal_loop_diagram", "feedback_loops", "loop_polarity"],
               backend="sympy partial derivatives + networkx.simple_cycles", complexity="O(#cycles * length) (bounded)",
               references=["Sterman 2000, Business Dynamics", "Richardson 1995 (loop polarity)"])
    def causal_loop_analysis(self, p: LoopInputs, ctx) -> Out:
        """Extract the causal-loop diagram, enumerate feedback loops and classify them as reinforcing or balancing."""
        cm = CompiledModel(p.model)
        y0 = cm.y0
        t0 = p.model.time.start
        vals = {"t": t0, **{s: y0[i] for i, s in enumerate(cm.state)}, **cm.params}
        for k, fn in cm.var_fns.items():
            vals[k] = float(fn(t0, *y0))
        for d in p.model.delays:
            vals[f"{d.name}__in"] = float(compile_numeric(cm.full_num[f"{d.name}__in"], cm.argnames)(t0, *y0))
        subs = {sp.Symbol(k, real=True): sp.Float(v) for k, v in vals.items()}
        G = nx.DiGraph()
        nodes = cm.stocks + list(cm.aux) + list(cm.flows) + [d.name for d in p.model.delays]
        G.add_nodes_from(nodes)

        def sign_of(expr, var):
            der = sp.diff(expr, sp.Symbol(var, real=True))
            try:
                v = float(der.xreplace(subs))
            except (TypeError, ValueError):
                return 0
            return 0 if abs(v) < 1e-14 else (1 if v > 0 else -1)

        for v in list(cm.aux) + list(cm.flows):
            e = cm.direct[v]
            for s in e.free_symbols:
                if s.name in G and s.name != v:
                    G.add_edge(s.name, v, sign=sign_of(e, s.name), kind="information")
        for d in p.model.delays:
            e = cm.direct[f"{d.name}__in"]
            for s in e.free_symbols:
                if s.name in G:
                    G.add_edge(s.name, d.name, sign=sign_of(e, s.name), kind="delayed", delay=True)
        for f in p.model.flows:
            if f.target:
                G.add_edge(f.name, f.target, sign=1, kind="inflow")
            if f.source:
                G.add_edge(f.name, f.source, sign=-1, kind="outflow")
        for d in p.model.delays:
            if d.target:
                G.add_edge(d.name, d.target, sign=1, kind="inflow (delayed)")
            if d.source:
                G.add_edge(d.name, d.source, sign=-1, kind="outflow (delay input)")
        loops = []
        for cyc in nx.simple_cycles(G, length_bound=p.max_loop_length):
            ctx.check_cancelled()
            cyc = canonical_cycle(cyc)
            edges = list(zip(cyc, cyc[1:] + cyc[:1], strict=True))
            signs = [G.edges[e]["sign"] for e in edges]
            prod = int(np.prod(signs))
            loops.append({"variables": cyc, "length": len(cyc), "polarity": "+" if prod > 0 else "-" if prod < 0 else "0",
                          "type": "reinforcing" if prod > 0 else "balancing" if prod < 0 else "undetermined (zero link gain at initial state)",
                          "contains_delay": any(G.edges[e].get("delay") for e in edges)})
            if len(loops) >= p.max_loops:
                break
        loops.sort(key=lambda lp: (lp["length"], lp["variables"]))
        for i, lp in enumerate(loops):
            lp["id"] = f"{'R' if lp['polarity'] == '+' else 'B' if lp['polarity'] == '-' else 'U'}{i + 1}"
        edges = [{"source": u, "target": v, "polarity": "+" if d["sign"] > 0 else "-" if d["sign"] < 0 else "0", "kind": d["kind"]}
                 for u, v, d in G.edges(data=True)]
        out = Out({"edges": edges, "loops": loops, "n_loops": len(loops),
                   "n_reinforcing": sum(lp["type"] == "reinforcing" for lp in loops),
                   "n_balancing": sum(lp["type"] == "balancing" for lp in loops),
                   "evaluated_at": {k: float(v) for k, v in vals.items() if k in nodes},
                   "truncated": len(loops) >= p.max_loops,
                   "method": "link polarity = sign of the partial derivative of the dependent variable at the initial state"})
        out.warnings.append("Polarity is local (initial state); nonlinear links can change sign, shifting loop dominance over time.")
        out.check("graph_has_stocks", any(G.in_degree(s) > 0 for s in cm.stocks), severity="warning")
        groups = {n: ("stock" if n in cm.stocks else "flow" if n in cm.flows else "delay" if n not in cm.aux else "auxiliary") for n in nodes}
        out.visualizations.append(viz.network("Causal loop diagram", [{"id": n, "label": n, "group": groups[n]} for n in nodes],
                                              [{"source": e["source"], "target": e["target"], "label": e["polarity"]} for e in edges],
                                              directed=True))
        return out

    @algorithm("loop_dominance", inputs=DominanceInputs,
               capabilities=["loop_dominance", "shifting_loop_dominance", "loop_scores", "feedback_loops"],
               backend="simulation + finite-difference link scores (numpy) + networkx.simple_cycles",
               complexity="O(steps * (links + loops * loop length))",
               references=["Schoenberg, Davidsen & Eberlein 2020, System Dynamics Review (Loops that Matter)"],
               assumptions=["Link and loop scores use this engine's convention (see method); values are not guaranteed "
                            "to equal those of other LTM implementations",
                            "Scores are computed between consecutive saved steps of the simulation"])
    def loop_dominance(self, p: DominanceInputs, ctx) -> Out:
        """Which feedback loops drive behaviour when: link scores from the simulation, loop scores as their products,
        and relative loop scores normalised across loops at each step."""
        if p.model.delays:
            raise InputValidationError("loop_dominance does not support material delays yet (their hidden stocks have no "
                                       "named variables); model the delay chain with explicit stocks")
        cm = CompiledModel(p.model, p.parameter_overrides)
        T, Y = cm.simulate(p.method, ctx)
        if len(T) < 3:
            raise InputValidationError("need at least 3 saved time steps")
        vals: dict[str, np.ndarray] = {"t": T, **cm.variables(T, Y)}
        consts = {k: float(v) for k, v in cm.params.items()}
        nodes = cm.stocks + list(cm.aux) + list(cm.flows)
        G = nx.DiGraph()
        G.add_nodes_from(nodes)
        prev = slice(0, -1)
        cur = slice(1, None)
        n = len(T) - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            # information links x -> z: share of z's change caused by x's change alone, signed by dz/dx
            for z in list(cm.aux) + list(cm.flows):
                e = cm.direct[z]
                inputs = sorted(s.name for s in e.free_symbols)
                fn = compile_numeric(e, inputs)
                dz = vals[z][cur] - vals[z][prev]
                for x in inputs:
                    if x not in G or x == z:
                        continue
                    args = [vals[a][cur] if a == x else (vals[a][prev] if a in vals else consts[a]) for a in inputs]
                    dxz = np.broadcast_to(np.asarray(fn(*args), dtype=float), (n,)) - vals[z][prev]
                    dx = vals[x][cur] - vals[x][prev]
                    score = np.abs(dxz / dz) * np.sign(dxz / dx)
                    score[(dz == 0) | (dx == 0) | ~np.isfinite(score)] = 0.0
                    G.add_edge(x, z, score=score, kind="information")
            # flow -> stock links: the flow's share of the change in the stock's net flow, signed by the link
            # (+ inflow, - outflow), the analogue of |dz_x / dz| * sign(dz_x / dx) for information links
            for st in cm.stocks:
                ins = [f.name for f in p.model.flows if f.target == st]
                outs = [f.name for f in p.model.flows if f.source == st]
                if not ins and not outs:
                    continue
                net = sum((vals[f] for f in ins), np.zeros_like(T)) - sum((vals[f] for f in outs), np.zeros_like(T))
                dnet = net[cur] - net[prev]
                for f, sgn in [(f, 1.0) for f in ins] + [(f, -1.0) for f in outs]:
                    score = sgn * np.abs((vals[f][cur] - vals[f][prev]) / dnet)
                    score[(dnet == 0) | ~np.isfinite(score)] = 0.0
                    G.add_edge(f, st, score=score, kind="inflow" if sgn > 0 else "outflow")
        loops = []
        for cyc in nx.simple_cycles(G, length_bound=p.max_loop_length):
            ctx.check_cancelled()
            cyc = canonical_cycle(cyc)
            edges = list(zip(cyc, cyc[1:] + cyc[:1], strict=True))
            score = np.prod([G.edges[e]["score"] for e in edges], axis=0)
            loops.append({"variables": cyc, "length": len(cyc), "score": score})
            if len(loops) >= p.max_loops:
                break
        if not loops:
            raise InputValidationError("the model has no feedback loops")
        loops.sort(key=lambda lp: (lp["length"], lp["variables"]))
        S = np.array([lp["score"] for lp in loops])
        total = np.abs(S).sum(axis=0)
        rel = np.divide(S, total, out=np.zeros_like(S), where=total > 0)
        active = total > 0
        dom = np.where(active, np.argmax(np.abs(rel), axis=0), -1)
        tm = T[cur]  # scores describe the step ending at tm
        for i, lp in enumerate(loops):
            r = rel[i]
            pol = np.sign(r[active]) if active.any() else np.array([0.0])
            lp["id"] = f"L{i + 1}"
            lp["polarity_over_time"] = ("reinforcing" if (pol > 0).all() else "balancing" if (pol < 0).all()
                                        else "changes sign")
            lp["mean_abs_relative_score"] = float(np.abs(r[active]).mean()) if active.any() else 0.0
            lp["dominant_fraction_of_time"] = float(np.mean(dom[active] == i)) if active.any() else 0.0
            del lp["score"]
        periods = []
        start = None
        for k in range(n):
            if start is None or dom[k] != dom[start]:
                if start is not None and dom[start] >= 0:
                    periods.append({"loop": loops[dom[start]]["id"], "from": float(tm[start]), "to": float(tm[k - 1])})
                start = k
        if start is not None and dom[start] >= 0:
            periods.append({"loop": loops[dom[start]]["id"], "from": float(tm[start]), "to": float(tm[-1])})
        idx = np.unique(np.linspace(0, n - 1, min(n, p.n_output_points)).round().astype(int))
        out = Out({"loops": loops, "n_loops": len(loops), "dominance_periods": periods,
                   "t": tm[idx], "relative_loop_scores": {lp["id"]: rel[i][idx] for i, lp in enumerate(loops)},
                   "stocks": {s: vals[s][cur][idx] for s in cm.stocks},
                   "method": ("link score x->z = |dz_x / dz| * sign(dz_x / dx), where dz_x is the change in z when only x "
                              "takes its new value; flow->stock score = +/-|change in flow / change in the stock's net flow| (+ inflow, - outflow); "
                              "loop score = product of its link scores; relative score = loop score / sum of |loop scores|")})
        out.warnings.append("Scores are zero where a denominator change is exactly zero (e.g. at equilibrium); the "
                            "dominant loop is undefined there.")
        if len(loops) >= p.max_loops:
            out.warnings.append(f"loop enumeration stopped at max_loops={p.max_loops}; relative scores cover only these loops")
        out.visualizations.append(viz.line("Relative loop scores", tm[idx],
                                           {lp["id"] + " " + "→".join(lp["variables"]): rel[i][idx] for i, lp in enumerate(loops[:20])},
                                           xlabel="t", ylabel="relative loop score"))
        out.check("relative_scores_bounded", bool(np.all(np.abs(rel) <= 1 + 1e-9)))
        return out

    @algorithm("scenario_comparison", inputs=ScenarioInputs, capabilities=["scenario_analysis", "policy_comparison"],
               backend="sympy + Euler/RK4/RK45", complexity="O(scenarios * steps)")
    def scenario_comparison(self, p: ScenarioInputs, ctx) -> Out:
        """Run a model under several parameter/initial-condition scenarios and compare key outputs against the first scenario."""
        rows, series = [], {}
        cols = p.outputs
        T0 = None
        for k, sc in enumerate(p.scenarios):
            ctx.check_cancelled()
            ctx.progress(k / len(p.scenarios), sc.name)
            cm = CompiledModel(p.model, sc.parameters, sc.initial)
            T, Y = cm.simulate(p.method, ctx)
            V = cm.variables(T, Y)
            cols = cols or cm.stocks
            miss = [c for c in cols if c not in V]
            if miss:
                raise InputValidationError(f"unknown output variables: {miss}")
            row: dict[str, Any] = {"scenario": sc.name}
            for c in cols:
                row[f"{c}_final"] = float(V[c][-1])
                row[f"{c}_max"] = float(V[c].max())
                row[f"{c}_t_max"] = float(T[int(V[c].argmax())])
                row[f"{c}_min"] = float(V[c].min())
            rows.append(row)
            series[sc.name] = {c: V[c] for c in cols}
            T0 = T
        base = rows[0]
        for r in rows[1:]:
            r["delta_final_vs_first"] = {c: r[f"{c}_final"] - base[f"{c}_final"] for c in cols}
        out = Out({"t": T0, "scenarios": rows, "series": series, "compared_variables": cols})
        for c in cols[:4]:
            tt, *ys = downsample(T0, *[series[s][c] for s in series])
            out.visualizations.append(viz.line(f"{c} by scenario", tt, dict(zip(series, ys, strict=True)), "time", c))
        out.visualizations.append(viz.table("Scenario comparison", list(rows[0].keys())[:12], [[r.get(k) for k in list(rows[0].keys())[:12]] for r in rows]))
        out.check("all_scenarios_ran", len(rows) == len(p.scenarios))
        return out

    @algorithm("template", inputs=TemplateInputs, capabilities=["model_templates", "logistic_growth", "bass_diffusion", "sir_model",
               "inventory_model"], backend="sympy + Euler/RK4/RK45", complexity="O(steps)")
    def template(self, p: TemplateInputs, ctx) -> Out:
        """Instantiate and simulate a template model (logistic, Bass, SIR, inventory with supply-line delay, Solow economy)."""
        m = _templates(p.template)
        if p.stop is not None or p.dt is not None:
            m.time = TimeSpec(start=m.time.start, stop=p.stop or m.time.stop, dt=p.dt or m.time.dt)
        cm = CompiledModel(m, p.parameter_overrides)
        T, Y = cm.simulate(p.method, ctx)
        out = Out({"model_definition": m.model_dump()})
        out.outputs.update(self._results(cm, T, Y, out, p.method))
        V = out.outputs["variables"]
        prm = cm.params
        if p.template == "logistic":
            P0, K, r = Y[0, 0], prm["K"], prm["r"]
            ana = K / (1 + ((K - P0) / P0) * np.exp(-r * (T - T[0])))
            err = float(np.max(np.abs(V["P"] - ana)) / K)
            out.outputs["analytic"] = ana
            out.outputs["max_relative_error_vs_analytic"] = err
            out.check("matches_analytic_logistic", err < (1e-2 if p.method == "euler" else 1e-5), err, severity="warning")
        elif p.template == "bass":
            pp, q, N = prm["p"], prm["q"], prm["N"]
            if prm["A0"] == 0:
                tt = T - T[0]
                ana = N * (1 - np.exp(-(pp + q) * tt)) / (1 + (q / pp) * np.exp(-(pp + q) * tt))
                out.outputs["analytic_adopters"] = ana
                out.outputs["max_relative_error_vs_analytic"] = float(np.max(np.abs(V["Adopters"] - ana)) / N)
        elif p.template == "economy":
            s, dl, A, a, L = prm["s"], prm["delta"], prm["A"], prm["alpha"], prm["L"]
            out.outputs["steady_state_capital"] = L * (s * A / dl) ** (1 / (1 - a))
        return out

    @algorithm("import_vensim", inputs=VensimInputs, capabilities=["vensim_import", "model_interchange"],
               backend="native .mdl reader + safe expression translation (no generated code)", complexity="O(model size)",
               assumptions=["Euler integration with TIME STEP reproduces Vensim's default integration",
                            "DELAY1/DELAY3 are material delays initialised in steady state, as in Vensim"])
    def import_vensim(self, p: VensimInputs, ctx) -> Out:
        """Import a Vensim .mdl model (a documented subset) into the stock-flow schema and optionally simulate it."""
        from ucip.engines._vensim import parse_mdl

        parsed = parse_mdl(p.mdl)
        try:
            model = StockFlowModel.model_validate(parsed["model"])
        except ValueError as exc:
            raise InputValidationError(f"imported model invalid: {exc}") from None
        lk = {k: (v.x, v.y) for k, v in model.lookups.items()}
        for st in model.stocks:
            if isinstance(st.initial, str):
                try:
                    parse_expression(translate_builtins(st.initial), set(model.parameters), lookups=lk)
                except InputValidationError:
                    raise InputValidationError(f"stock '{st.name}' initial value depends on non-constant variables "
                                               "(unsupported)") from None
        out = Out({"model_definition": model.model_dump(), "renamed_identifiers": parsed["renamed"],
                   "n_stocks": len(model.stocks), "n_flows": len(model.flows), "n_auxiliaries": len(model.auxiliaries),
                   "n_constants": len(model.parameters), "n_lookups": len(model.lookups), "n_delays": len(model.delays)})
        out.warnings.extend(parsed["notes"])
        if p.simulate:
            cm = CompiledModel(model)
            T, Y = cm.simulate(p.method, ctx)
            out.outputs["simulation"] = self._results(cm, T, Y, out, p.method)
        out.check("import_complete", True)
        return out

    @algorithm("import_xmile", inputs=XmileInputs, capabilities=["xmile_import", "model_interchange"],
               backend="defusedxml (DTDs forbidden) + safe expression translation", complexity="O(model size)")
    def import_xmile(self, p: XmileInputs, ctx) -> Out:
        """Import basic XMILE (stocks, flows, auxiliaries/constants, sim_specs) into the stock-flow schema and optionally simulate."""
        root = parse_xml(p.xml, what="XMILE document")  # defusedxml, DTDs forbidden

        def local(tag):
            return tag.split("}", 1)[-1]

        def find(el, name):
            return [c for c in el.iter() if local(c.tag) == name]

        def ident(name):
            s = re.sub(r"\s+", "_", name.strip().replace("\\n", " "))
            s = re.sub(r"[^0-9A-Za-z_]", "_", s)
            s = re.sub(r"_+", "_", s).strip("_")
            if not s or s[0].isdigit():
                s = "v_" + s
            return s

        fmap = {"MIN": "Min", "MAX": "Max", "EXP": "exp", "LN": "log", "LOG10": "log10", "ABS": "abs", "SQRT": "sqrt", "SIN": "sin",
                "COS": "cos", "TAN": "tan", "INT": "floor"}
        unsupported = ["DELAY", "DELAY1", "DELAY3", "DELAYN", "SMTH1", "SMTH3", "SMOOTH", "TREND", "FORCST", "RANDOM", "NORMAL"]
        lookup_names: dict[str, str] = {}  # XMILE graphical-function variable -> lookup name

        def conditional(t, owner):
            """XMILE ``IF c THEN a ELSE b`` (IFs may nest inside branches) -> ``if_then_else((c), (a), (b))``.

            ``re.split`` with a capture group alternates text and keyword: text k precedes keyword k."""
            parts = re.split(r"\b(IF|THEN|ELSE)\b", t, flags=re.IGNORECASE)
            texts, words = parts[0::2], [w.upper() for w in parts[1::2]]

            def branch(k):  # returns (expression, index of the next unconsumed keyword)
                if not texts[k].strip() and k < len(words) and words[k] == "IF":
                    if k + 1 >= len(words) or words[k + 1] != "THEN":
                        raise InputValidationError(f"'{owner}': IF without THEN")
                    cond = texts[k + 1].strip()
                    then_, k2 = branch(k + 2)
                    if k2 >= len(words) or words[k2] != "ELSE":
                        raise InputValidationError(f"'{owner}': IF without ELSE")
                    else_, k3 = branch(k2 + 1)
                    return f"if_then_else(({cond}), ({then_}), ({else_}))", k3
                return texts[k].strip(), k

            out, k = branch(0)
            if k != len(words):
                raise InputValidationError(f"'{owner}': IF THEN ELSE must be the whole equation or a whole branch")
            return out

        def expr(txt, owner):
            t = (txt or "").strip()
            for u in unsupported:
                if re.search(rf"\b{u}\s*\(", t, flags=re.IGNORECASE):
                    raise InputValidationError(f"'{owner}': XMILE built-in {u} is not supported by this importer")
            t = t.replace('"', "")
            if re.search(r"\bIF\b", t, flags=re.IGNORECASE) and not re.search(r"\bIF\s+THEN\s+ELSE\s*\(", t, flags=re.IGNORECASE):
                t = conditional(t, owner)
            t = re.sub(r"\bAND\b", " and ", t, flags=re.IGNORECASE)
            t = re.sub(r"\bOR\b", " or ", t, flags=re.IGNORECASE)
            t = re.sub(r"\bNOT\b", " not ", t, flags=re.IGNORECASE)
            t = t.replace("<>", "!=")
            t = re.sub(r"(?<![<>=!])=(?!=)", "==", t)  # XMILE equality
            m = re.search(r"\bLOOKUP\s*\(\s*([^,()]+?)\s*,", t, flags=re.IGNORECASE)
            while m:
                gf = ident(m.group(1))
                if gf not in lookup_names:
                    raise InputValidationError(f"'{owner}': LOOKUP of unknown graphical function '{m.group(1)}'")
                t = t[: m.start()] + f"{lookup_names[gf]}(" + t[m.end():]
                m = re.search(r"\bLOOKUP\s*\(\s*([^,()]+?)\s*,", t, flags=re.IGNORECASE)
            t = translate_builtins(t)
            for k, v in fmap.items():
                t = re.sub(rf"\b{k}\s*\(", f"{v}(", t, flags=re.IGNORECASE)
            return t

        def graphical(gf_el, owner):
            """Read an XMILE <gf>: <ypts> with either <xpts> or <xscale min max> (evenly spaced)."""
            parts = {local(c.tag): c for c in gf_el}
            if gf_el.get("type", "continuous") not in ("continuous", "extrapolate"):
                raise InputValidationError(f"'{owner}': only continuous graphical functions are supported")
            if gf_el.get("type") == "extrapolate":
                raise InputValidationError(f"'{owner}': extrapolating graphical functions are not supported (clamped only)")

            def nums(el, what):
                try:
                    return [float(v) for v in re.split(r"[,\s]+", (el.text or "").strip()) if v]
                except ValueError:
                    raise InputValidationError(f"'{owner}': bad {what}") from None

            if "ypts" not in parts:
                raise InputValidationError(f"'{owner}': graphical function without <ypts>")
            ys = nums(parts["ypts"], "ypts")
            if "xpts" in parts:
                xs = nums(parts["xpts"], "xpts")
            elif "xscale" in parts:
                try:
                    lo, hi = float(parts["xscale"].get("min")), float(parts["xscale"].get("max"))
                except (TypeError, ValueError):
                    raise InputValidationError(f"'{owner}': bad xscale") from None
                xs = list(np.linspace(lo, hi, len(ys))) if len(ys) > 1 else []
            else:
                raise InputValidationError(f"'{owner}': graphical function needs <xpts> or <xscale>")
            try:
                return Lookup(x=xs, y=ys)
            except ValueError as exc:
                raise InputValidationError(f"'{owner}': {exc}") from None

        specs = find(root, "sim_specs")
        time = TimeSpec()
        if specs:
            sspec = specs[0]
            vals = {local(c.tag): c for c in sspec}
            try:
                start = float(vals["start"].text) if "start" in vals else 0.0
                stop = float(vals["stop"].text) if "stop" in vals else 100.0
                dt_el = vals.get("dt")
                dt = float(dt_el.text) if dt_el is not None else 1.0
                if dt_el is not None and dt_el.get("reciprocal", "false").lower() == "true":
                    dt = 1 / dt
            except (TypeError, ValueError) as exc:
                raise InputValidationError(f"bad sim_specs: {exc}") from None
            time = TimeSpec(start=start, stop=stop, dt=dt)
        stocks, flows, auxes, params = [], [], [], {}
        rename: dict[str, str] = {}
        variables = find(root, "variables")
        if not variables:
            raise InputValidationError("no <variables> section found")
        els = list(variables[0])
        for el in els:
            if local(el.tag) in ("stock", "flow", "aux") and el.get("name"):
                rename[el.get("name")] = ident(el.get("name"))
        if any(local(c.tag) in ("dimensions", "dimension") for el in [root, *els] for c in el.iter()):
            raise InputValidationError("arrays (subscripts) are not supported by this importer")
        if find(root, "module"):
            raise InputValidationError("modules are not supported by this importer")
        lookups: dict[str, Lookup] = {}
        gf_of: dict[str, Lookup] = {}
        for el in els:
            gfs = [el] if local(el.tag) == "gf" else [c for c in el if local(c.tag) == "gf"]
            if gfs and el.get("name"):
                nm = ident(el.get("name"))
                gf_of[nm] = graphical(gfs[0], nm)
                eqn_el = [c for c in el if local(c.tag) == "eqn"]
                standalone = local(el.tag) == "gf" or not eqn_el or not (eqn_el[0].text or "").strip()
                lookup_names[nm] = nm if standalone else f"{nm}_lookup"
                lookups[lookup_names[nm]] = gf_of[nm]
        for el in els:  # standalone <gf name="..."> elements outside stock/flow/aux
            if local(el.tag) == "gf" and el.get("name"):
                rename.setdefault(el.get("name"), ident(el.get("name")))
        inflow_of: dict[str, str] = {}
        outflow_of: dict[str, str] = {}
        for el in els:
            tag = local(el.tag)
            if tag == "stock":
                nm = rename[el.get("name")]
                for c in el:
                    if local(c.tag) == "inflow":
                        inflow_of[ident(c.text)] = nm
                    elif local(c.tag) == "outflow":
                        outflow_of[ident(c.text)] = nm
        for el in els:
            tag = local(el.tag)
            if tag not in ("stock", "flow", "aux"):
                continue
            nm = rename[el.get("name")]
            if nm in gf_of and lookup_names[nm] == nm:
                continue  # standalone graphical function: used via LOOKUP(name, x), not a variable
            eqn_el = [c for c in el if local(c.tag) == "eqn"]
            eqn = expr(eqn_el[0].text if eqn_el else "0", nm)
            if nm in gf_of:
                eqn = f"{lookup_names[nm]}({eqn})"
            non_neg = any(local(c.tag) == "non_negative" for c in el)
            if tag == "stock":
                try:
                    init: float | str = float(eqn)
                except ValueError:
                    init = eqn
                stocks.append(Stock(name=nm, initial=init, non_negative=non_neg))
            elif tag == "flow":
                flows.append(Flow(name=nm, rate=eqn, source=outflow_of.get(nm), target=inflow_of.get(nm)))
            else:
                try:
                    params[nm] = float(eqn)
                except ValueError:
                    auxes.append(Auxiliary(name=nm, expression=eqn))
        if not stocks:
            raise InputValidationError("XMILE model has no stocks")
        try:
            model = StockFlowModel(name=(find(root, "name")[0].text if find(root, "name") else "xmile model"), stocks=stocks,
                                   flows=flows, auxiliaries=auxes, parameters=params, lookups=lookups, time=time)
        except ValueError as exc:
            raise InputValidationError(f"imported model invalid: {exc}") from None
        for st in model.stocks:
            if isinstance(st.initial, str):
                try:
                    parse_expression(st.initial, set(params), lookups={k: (v.x, v.y) for k, v in lookups.items()})
                except InputValidationError:
                    raise InputValidationError(f"stock '{st.name}' initial value depends on non-constant variables (unsupported)") from None
        out = Out({"model_definition": model.model_dump(), "renamed_identifiers": rename,
                   "n_stocks": len(stocks), "n_flows": len(flows), "n_auxiliaries": len(auxes), "n_constants": len(params)})
        if p.simulate:
            cm = CompiledModel(model)
            T, Y = cm.simulate(p.method, ctx)
            out.outputs["simulation"] = self._results(cm, T, Y, out, p.method)
        out.check("import_complete", True)
        return out
