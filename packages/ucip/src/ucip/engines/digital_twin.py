"""Engine 23 — Digital Twin Engine: declarative twin definitions (safe-expression ODE models, sensors, health
thresholds), synthetic sensor streams with fault injection, EKF state synchronization (sympy Jacobians), deterministic
historical replay, a stateless real-time estimation step, calibration, predictive maintenance (RUL), scenario analysis,
versioning and residual-based health monitoring.

Two read-only connectors (OPC UA Read, MQTT subscribe) are the only algorithms that open network connections; they need
an administrator allow-list and the per-request ``external_connection`` approval (see ``ucip.engines._industrial``).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import sympy as sp
from pydantic import Field, model_validator
from scipy import optimize, stats

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Obs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate
from ucip.core.serialization import stable_hash, to_jsonable
from ucip.engines._shared import as_array, downsample


# ============================================================================= definition schema
class Sensor(Spec):
    name: str = Field(..., pattern=r"^[A-Za-z][A-Za-z0-9_]{0,39}$")
    expression: str = Field(..., max_length=500, description="observation h(x, p, u, t), e.g. 'x' or 'sqrt(x^2 + v^2)'")
    noise_std: float = Field(..., gt=0)
    unit: str | None = None


class HealthThreshold(Spec):
    name: str
    expression: str = Field(..., max_length=500, description="health indicator evaluated on the (estimated) state")
    min: float | None = None
    max: float | None = None
    severity: Literal["info", "warning", "critical"] = "warning"


class Asset(Spec):
    id: str
    type: str = "asset"
    description: str = ""
    state_variables: list[str] = Field([], description="subset of the twin state variables belonging to this asset")


class TwinDefinition(Spec):
    """Versioned digital-twin definition (content-hashed)."""

    name: str = Field(..., max_length=200)
    version: str = "1.0.0"
    description: str = ""
    assets: list[Asset] = []
    state_variables: list[str] = Field(..., min_length=1, max_length=50)
    parameters: dict[str, float] = {}
    inputs: dict[str, str] = Field({}, description="exogenous input name -> safe expression of t (and parameters)")
    equations: dict[str, str] = Field(..., description="state -> dx/dt expression")
    initial_state: dict[str, float]
    sensors: list[Sensor] = Field(..., min_length=1, max_length=50)
    process_noise_std: dict[str, float] = Field({}, description="state -> process-noise intensity (std per sqrt(time))")
    health: list[HealthThreshold] = []
    units: dict[str, str] = {}
    metadata: dict[str, Any] = {}

    @model_validator(mode="after")
    def _consistent(self) -> TwinDefinition:
        names = list(self.state_variables) + list(self.parameters) + list(self.inputs)
        if len(set(names)) != len(names) or "t" in names:
            raise ValueError("state, parameter and input names must be unique and must not be 't'")
        missing = set(self.state_variables) - set(self.equations)
        if missing:
            raise ValueError(f"no equation for state variables {sorted(missing)}")
        extra = set(self.equations) - set(self.state_variables)
        if extra:
            raise ValueError(f"equations for unknown states {sorted(extra)}")
        if set(self.initial_state) != set(self.state_variables):
            raise ValueError("initial_state must give every state variable")
        if len({s.name for s in self.sensors}) != len(self.sensors):
            raise ValueError("duplicate sensor names")
        return self


class _Twin:
    """Compiled twin: dynamics, Jacobians, observation model and health indicators."""

    def __init__(self, d: TwinDefinition, params: dict[str, float] | None = None, inputs: dict[str, str] | None = None):
        self.d = d
        self.states = list(d.state_variables)
        self.params = {**d.parameters, **(params or {})}
        unknown = set(params or {}) - set(d.parameters)
        if unknown:
            raise InputValidationError(f"unknown parameters {sorted(unknown)}")
        inp = {**d.inputs, **(inputs or {})}
        allowed_in = ["t", *self.params]
        in_exprs = {k: parse_expression(v, allowed_in) for k, v in inp.items()}
        allowed = [*self.states, *self.params, *inp, "t"]
        self.sym_x = [sp.Symbol(s, real=True) for s in self.states]
        psubs = {sp.Symbol(k, real=True): sp.Float(v) for k, v in self.params.items()}
        isubs = {sp.Symbol(k, real=True): e.subs(psubs) for k, e in in_exprs.items()}

        def prep(text: str) -> sp.Expr:
            return parse_expression(text, allowed).subs(isubs).subs(psubs)

        args = [*self.states, "t"]
        f_exprs = [prep(d.equations[s]) for s in self.states]
        h_exprs = [prep(s.expression) for s in d.sensors]
        self.f_vec = compile_numeric(sp.Matrix(f_exprs), args)
        self.F_mat = compile_numeric(sp.Matrix(f_exprs).jacobian(self.sym_x), args)
        self.h_vec = compile_numeric(sp.Matrix(h_exprs), args)
        self.H_mat = compile_numeric(sp.Matrix(h_exprs).jacobian(self.sym_x), args)
        self.health = [(hth, compile_numeric(prep(hth.expression), args)) for hth in d.health]
        self.n, self.m = len(self.states), len(d.sensors)
        self.R = np.diag([s.noise_std**2 for s in d.sensors])
        self.Q = np.diag([d.process_noise_std.get(s, 0.0) ** 2 for s in self.states])
        self.x0 = np.array([d.initial_state[s] for s in self.states], float)

    def f(self, x: np.ndarray, t: float) -> np.ndarray:
        return np.asarray(self.f_vec(*x, t), float).reshape(self.n)

    def F(self, x: np.ndarray, t: float) -> np.ndarray:
        return np.asarray(self.F_mat(*x, t), float).reshape(self.n, self.n)

    def h(self, x: np.ndarray, t: float) -> np.ndarray:
        return np.asarray(self.h_vec(*x, t), float).reshape(self.m)

    def H(self, x: np.ndarray, t: float) -> np.ndarray:
        return np.asarray(self.H_mat(*x, t), float).reshape(self.m, self.n)

    def health_values(self, x: np.ndarray, t: float) -> dict[str, float]:
        return {hth.name: float(np.asarray(fn(*x, t))) for hth, fn in self.health}

    # ------------------------------------------------------------- integration
    def propagate(self, x: np.ndarray, P: np.ndarray | None, t0: float, t1: float, max_step: float) -> tuple[np.ndarray, np.ndarray | None]:
        """RK4 integration of the mean (and covariance Riccati ODE dP/dt = FP + PF' + Q)."""
        if t1 <= t0:
            return x, P
        k = max(1, int(math.ceil((t1 - t0) / max_step)))
        h = (t1 - t0) / k
        t = t0
        for _ in range(k):
            if P is None:
                k1 = self.f(x, t)
                k2 = self.f(x + h / 2 * k1, t + h / 2)
                k3 = self.f(x + h / 2 * k2, t + h / 2)
                k4 = self.f(x + h * k3, t + h)
                x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            else:
                def g(xx: np.ndarray, PP: np.ndarray, tt: float) -> tuple[np.ndarray, np.ndarray]:
                    Fm = self.F(xx, tt)
                    return self.f(xx, tt), Fm @ PP + PP @ Fm.T + self.Q

                a1, b1 = g(x, P, t)
                a2, b2 = g(x + h / 2 * a1, P + h / 2 * b1, t + h / 2)
                a3, b3 = g(x + h / 2 * a2, P + h / 2 * b2, t + h / 2)
                a4, b4 = g(x + h * a3, P + h * b3, t + h)
                x = x + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
                P = P + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
                P = 0.5 * (P + P.T)
            t += h
            if not np.all(np.isfinite(x)):
                raise InputValidationError("state diverged during integration (check model/time step)")
        return x, P

    def update(self, x: np.ndarray, P: np.ndarray, z: np.ndarray, t: float) -> dict[str, Any]:
        """EKF measurement update with missing-value support (NaN entries skipped); Joseph form covariance."""
        mask = np.isfinite(z)
        if not mask.any():
            return {"x": x, "P": P, "innovation": np.full(self.m, np.nan), "nis": None, "dof": 0}
        Hm = self.H(x, t)[mask]
        y = z[mask] - self.h(x, t)[mask]
        R = self.R[np.ix_(mask, mask)]
        S = Hm @ P @ Hm.T + R
        K = np.linalg.solve(S.T, (P @ Hm.T).T).T
        x_new = x + K @ y
        IKH = np.eye(self.n) - K @ Hm
        P_new = IKH @ P @ IKH.T + K @ R @ K.T
        inn = np.full(self.m, np.nan)
        inn[mask] = y
        nis = float(y @ np.linalg.solve(S, y))
        return {"x": x_new, "P": 0.5 * (P_new + P_new.T), "innovation": inn, "nis": nis, "dof": int(mask.sum()),
                "S_diag": np.diag(S)}


def _measurement_matrix(d: TwinDefinition, t: np.ndarray, measurements: dict[str, list[float | None]]) -> np.ndarray:
    unknown = set(measurements) - {s.name for s in d.sensors}
    if unknown:
        raise InputValidationError(f"measurements for unknown sensors {sorted(unknown)}")
    Z = np.full((t.size, len(d.sensors)), np.nan)
    for j, s in enumerate(d.sensors):
        if s.name in measurements:
            col = measurements[s.name]
            if len(col) != t.size:
                raise InputValidationError(f"sensor {s.name}: {len(col)} values for {t.size} times")
            Z[:, j] = [np.nan if v is None else float(v) for v in col]
    if np.any(np.isinf(Z)):
        raise InputValidationError("measurements contain infinite values")
    return Z


def _health_alerts(tw: _Twin, t: np.ndarray, X: np.ndarray) -> list[dict[str, Any]]:
    alerts = []
    for hth, fn in tw.health:
        vals = np.array([float(np.asarray(fn(*x, ti))) for x, ti in zip(X, t, strict=True)])
        bad = np.zeros(t.size, bool)
        if hth.min is not None:
            bad |= vals < hth.min
        if hth.max is not None:
            bad |= vals > hth.max
        if bad.any():
            i = int(np.argmax(bad))
            alerts.append({"type": "health_threshold", "indicator": hth.name, "severity": hth.severity, "first_time": float(t[i]),
                           "value": float(vals[i]), "n_violations": int(bad.sum()), "min": hth.min, "max": hth.max})
    return alerts


def _run_ekf(tw: _Twin, t: np.ndarray, Z: np.ndarray, x0: np.ndarray, P0: np.ndarray, max_step: float, alpha: float,
             ctx, keep_cov: bool = False) -> dict[str, Any]:
    x, P = x0.copy(), P0.copy()
    X, Pd, inn, nis, dofs, Ps = [], [], [], [], [], []
    tp = t[0]
    for k, tk in enumerate(t):
        if k % 200 == 0:
            ctx.check_cancelled()
            ctx.progress(k / t.size, "assimilating")
        x, P = tw.propagate(x, P, tp, tk, max_step)
        u = tw.update(x, P, Z[k], tk)
        x, P = u["x"], u["P"]
        X.append(x.copy())
        Pd.append(np.diag(P).copy())
        if keep_cov:
            Ps.append(P.copy())
        inn.append(u["innovation"])
        nis.append(np.nan if u["nis"] is None else u["nis"])
        dofs.append(u["dof"])
        tp = tk
    nis_a, dofs_a = np.array(nis), np.array(dofs)
    thr = np.array([stats.chi2.ppf(1 - alpha, d) if d else np.nan for d in dofs_a])
    flags = np.where(np.isfinite(nis_a), nis_a > thr, False)
    return {"X": np.array(X), "P_diag": np.array(Pd), "innovations": np.array(inn), "nis": nis_a, "dof": dofs_a,
            "nis_threshold": thr, "flags": flags, "x_final": x, "P_final": P, "P_all": Ps if keep_cov else None}


def _episodes(t: np.ndarray, flags: np.ndarray, min_consecutive: int) -> list[dict[str, Any]]:
    eps, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        if not f and start is not None:
            if i - start >= min_consecutive:
                eps.append({"start_time": float(t[start]), "end_time": float(t[i - 1]), "n_samples": i - start})
            start = None
    return eps


def _diff(a: Any, b: Any, path: str = "") -> list[dict[str, Any]]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            p = f"{path}.{k}" if path else str(k)
            if k not in a:
                out.append({"path": p, "change": "added", "new": b[k]})
            elif k not in b:
                out.append({"path": p, "change": "removed", "old": a[k]})
            else:
                out.extend(_diff(a[k], b[k], p))
        return out
    if isinstance(a, list) and isinstance(b, list) and all(isinstance(x, dict) and "name" in x for x in a + b):
        return _diff({x["name"]: x for x in a}, {x["name"]: x for x in b}, path)
    return [] if a == b else [{"path": path, "change": "modified", "old": a, "new": b}]


# ============================================================================= inputs
class TwinInputs(Inputs):
    twin: TwinDefinition


class VersionInputs(TwinInputs):
    other: TwinDefinition | None = Field(None, description="second definition to diff against")


class Fault(Spec):
    type: Literal["sensor_bias", "sensor_drift", "sensor_stuck", "parameter_step", "sensor_noise_increase"]
    target: str = Field(..., description="sensor name (sensor faults) or parameter name (parameter_step)")
    magnitude: float = 0.0
    t_start: float


class StreamInputs(TwinInputs):
    t_final: float = Field(..., gt=0)
    sample_dt: float = Field(..., gt=0)
    integration_step: float = Field(0.01, gt=0)
    process_noise: bool = Field(True, description="add Euler-Maruyama process noise from process_noise_std")
    faults: list[Fault] = Field([], max_length=20)
    max_samples: int = Field(100_000, ge=1, le=1_000_000)


class AssimilationInputs(TwinInputs):
    t: list[float] = Field(..., min_length=1, max_length=200_000)
    measurements: dict[str, list[Obs | None]]
    x0: dict[str, float] | None = Field(None, description="initial estimate (default: twin initial_state)")
    P0_std: dict[str, float] | float = Field(1.0, description="initial state std (scalar or per state)")
    max_step: float = Field(0.01, gt=0, description="RK4 step for prediction between samples")
    alpha: float = Field(0.01, gt=0, lt=0.5, description="false-alarm probability per sample for the NIS test")
    truth: dict[str, list[float]] | None = Field(None, description="true states (synthetic benchmarks) for RMSE")


class ReplayInputs(AssimilationInputs):
    t_start: float | None = None
    t_end: float | None = None
    query_times: list[float] = Field([], max_length=1000, description="return the twin's belief (filtered estimate) at these times")
    stale_after_s: float | None = Field(None, gt=0, description="a belief is stale when its last actual reading is older "
                                        "than this; default 10 x the median interval between actual readings")


class StepInputs(TwinInputs):
    state: dict[str, float]
    covariance: list[list[float]]
    t_prev: float
    t_now: float
    measurement: dict[str, float | None] = {}
    max_step: float = Field(0.01, gt=0)
    alpha: float = Field(0.01, gt=0, lt=0.5)


class CalibrationInputs(TwinInputs):
    t: list[float] = Field(..., min_length=3, max_length=100_000)
    measurements: dict[str, list[Obs | None]]
    fit_parameters: list[str] = Field(..., min_length=1, max_length=20)
    bounds: dict[str, tuple[float, float]] = {}
    fit_initial_state: list[str] = []
    max_step: float = Field(0.01, gt=0)
    max_nfev: int = Field(200, ge=10, le=5000)


class MaintenanceInputs(Inputs):
    t: list[float] = Field(..., min_length=5, max_length=100_000)
    health_indicator: list[Obs]
    failure_threshold: float
    direction: Literal["decreasing", "increasing"] = "decreasing"
    models: list[Literal["linear", "exponential"]] = ["linear", "exponential"]
    level: float = Field(0.9, gt=0.5, lt=1)
    n_bootstrap: int = Field(500, ge=50, le=5000)
    horizon_factor: float = Field(20.0, gt=1, description="search for threshold crossing up to this multiple of the observed span")


class Scenario(Spec):
    name: str
    parameters: dict[str, float] = {}
    inputs: dict[str, str] = {}
    initial_state: dict[str, float] | None = None


class ScenarioInputs(TwinInputs):
    scenarios: list[Scenario] = Field(..., min_length=1, max_length=50)
    t_start: float = 0.0
    horizon: float = Field(..., gt=0)
    n_points: int = Field(200, ge=2, le=20_000)
    max_step: float = Field(0.01, gt=0)


class MonitorInputs(AssimilationInputs):
    window: int = Field(10, ge=1, le=1000, description="window for the averaged-NIS test")
    min_consecutive: int = Field(1, ge=1, le=100)


_SENSOR_NAME = r"^[A-Za-z][A-Za-z0-9_]{0,39}$"


class OPCUAReadInputs(Inputs):
    endpoint: str = Field(..., max_length=300, description="opc.tcp://host:port[/path]; must be on UCIP_INDUSTRIAL_ENDPOINTS")
    nodes: dict[str, str] = Field(..., min_length=1, max_length=100,
                                  description="sensor name -> NodeId string, e.g. {'temp': 'ns=2;s=Line1.Temp'}")
    samples: int = Field(1, ge=1, le=10_000)
    interval_s: float = Field(1.0, ge=0, le=60)
    timeout_s: float = Field(10.0, ge=1, le=60, description="connection and request timeout")

    @model_validator(mode="after")
    def _check(self):
        import re

        bad = [n for n in self.nodes if not re.match(_SENSOR_NAME, n)]
        if bad:
            raise ValueError(f"invalid sensor names {bad}")
        if self.samples * self.interval_s > 3600:
            raise ValueError("samples * interval_s must not exceed 3600 s")
        return self


class MQTTInputs(Inputs):
    endpoint: str = Field(..., max_length=300, description="mqtt://host:port or mqtts://host:port (TLS, system CAs); "
                          "must be on UCIP_INDUSTRIAL_ENDPOINTS")
    topics: dict[str, str] = Field(..., min_length=1, max_length=50,
                                   description="sensor name -> topic filter (MQTT wildcards + and # allowed)")
    duration_s: float = Field(10.0, gt=0, le=3600)
    max_messages: int = Field(10_000, ge=1, le=200_000)
    json_field: str | None = Field(None, max_length=100, description="take this field when payloads are JSON objects "
                                   "(otherwise the payload must be a JSON number)")
    timeout_s: float = Field(10.0, ge=1, le=60)

    @model_validator(mode="after")
    def _check(self):
        import re

        bad = [n for n in self.topics if not re.match(_SENSOR_NAME, n)]
        if bad:
            raise ValueError(f"invalid sensor names {bad}")
        for f in self.topics.values():
            if not f or len(f) > 256 or "\x00" in f or any(("#" in lv and lv != "#") or ("+" in lv and lv != "+")
                                                             for lv in f.split("/")) or ("#" in f and not f.endswith("#")):
                raise ValueError(f"invalid MQTT topic filter {f!r}")
        return self


# ============================================================================= engine
class DigitalTwinEngine(Engine):
    id = "digital_twin"
    number = 23
    name = "Digital Twin Engine"
    description = ("Model-based digital twins: versioned twin definitions (safe-expression ODE dynamics, sensors with noise, "
                   "health thresholds), synthetic sensor streams with fault injection, EKF state synchronization with "
                   "sympy-derived Jacobians, deterministic historical replay, a stateless real-time estimation step, "
                   "calibration, remaining-useful-life prediction, scenario analysis and innovation-based health monitoring.")
    subsystem = "simulation-and-twins"
    domains = ["engineering", "manufacturing", "energy", "infrastructure", "healthcare", "environment"]
    primary_packages = ["numpy", "scipy", "sympy"]
    optional_packages = ["asyncua", "paho-mqtt", "fmpy", "filterpy"]
    data_modalities = ["time_series", "sensor_streams", "equations"]
    assumptions = ["Twin dynamics are ODEs in continuous time with additive Gaussian process and sensor noise.",
                   "Sensors are sampled at the given times; missing readings are null."]
    limitations = [
        "EKF linearization can diverge for strongly nonlinear dynamics or poor initial estimates (no UKF/particle filter).",
        "Parameters are fixed during assimilation (joint state-parameter estimation requires augmenting the state).",
        "Live connectivity is read-only OPC UA (Read service, anonymous sessions) and MQTT (QoS 0 subscribe). There is no "
        "write path, no OPC UA subscriptions/history read, no authenticated or certificate-secured OPC UA sessions and no "
        "FMI/FMU co-simulation. Connectors need an administrator allow-list and a per-request approval.",
        "RUL prediction uses simple linear/exponential degradation models with bootstrap intervals.",
    ]
    planned = ["OPC UA signed/encrypted sessions with server-held credentials", "FMI/FMU co-simulation (fmpy)",
               "unscented / ensemble Kalman filters", "joint state-parameter estimation", "persistent twin registry with "
               "version history (uses runtime storage)"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("Simulated mass-spring-damper sensor stream assimilated with the EKF: estimated position RMSE well below the "
                 "sensor-noise RMSE; an injected sensor-bias fault is flagged by the NIS chi-square test; replay is "
                 "deterministic (identical hash). The read-only connectors are tested against an in-process OPC UA server "
                 "(asyncua) and a minimal local MQTT broker that records every packet the client sends (no PUBLISH).")

    # ------------------------------------------------------------------ versioning
    @algorithm("twin_version", inputs=VersionInputs, capabilities=["twin_versioning", "content_hashing", "definition_diff",
               "definition_validation"], backend="sympy (validation) + SHA-256 content hash")
    def twin_version(self, p: VersionInputs, ctx) -> Out:
        """Validate a twin definition (compile all expressions), compute content hashes and diff against another version."""
        tw = _Twin(p.twin)
        dump = to_jsonable(p.twin.model_dump())
        content = {k: v for k, v in dump.items() if k not in ("version", "metadata")}
        o: dict[str, Any] = {"name": p.twin.name, "version": p.twin.version, "content_hash": stable_hash(content),
                             "definition_hash": stable_hash(dump), "n_states": tw.n, "n_sensors": tw.m,
                             "n_parameters": len(p.twin.parameters), "valid": True,
                             "observability_at_initial_state": None}
        A = tw.F(tw.x0, 0.0)
        C = tw.H(tw.x0, 0.0)
        Ob = np.vstack([C @ np.linalg.matrix_power(A, k) for k in range(tw.n)])
        o["observability_at_initial_state"] = {"rank": int(np.linalg.matrix_rank(Ob)), "n_states": tw.n,
                                               "note": "rank of the linearized observability matrix at the initial state"}
        if p.other is not None:
            _Twin(p.other)
            dump2 = to_jsonable(p.other.model_dump())
            content2 = {k: v for k, v in dump2.items() if k not in ("version", "metadata")}
            o["other"] = {"version": p.other.version, "content_hash": stable_hash(content2)}
            o["same_content"] = o["content_hash"] == o["other"]["content_hash"]
            o["diff"] = _diff(dump, dump2)
        out = Out(o)
        out.check("locally_observable", o["observability_at_initial_state"]["rank"] == tw.n, o["observability_at_initial_state"],
                  severity="warning")
        if p.other is not None and not o["same_content"] and p.other.version == p.twin.version:
            out.warnings.append("content differs but the version string is unchanged: bump the version")
        return out

    # ------------------------------------------------------------------ synthetic stream
    @algorithm("generate_sensor_stream", inputs=StreamInputs, capabilities=["synthetic_sensor_data", "fault_injection",
               "simulation"], backend="RK4 / Euler-Maruyama (numpy)", deterministic=False,
               assumptions=["Additive white Gaussian sensor noise; process noise as Brownian increments"])
    def generate_sensor_stream(self, p: StreamInputs, ctx) -> Out:
        """Simulate the true process and noisy sensor readings, optionally injecting faults at given times."""
        rng = ctx.rng()
        d = p.twin
        ts = np.arange(0.0, p.t_final + 1e-12, p.sample_dt)
        if ts.size > p.max_samples:
            raise InputValidationError(f"{ts.size} samples exceed max_samples={p.max_samples}")
        sensors = {s.name: j for j, s in enumerate(d.sensors)}
        for f in p.faults:
            if f.type == "parameter_step":
                if f.target not in d.parameters:
                    raise InputValidationError(f"fault targets unknown parameter {f.target}")
            elif f.target not in sensors:
                raise InputValidationError(f"fault targets unknown sensor {f.target}")
        base = _Twin(d)
        x = base.x0.copy()
        X, Z = [], []
        stuck: dict[int, float] = {}
        q = np.sqrt(np.diag(base.Q)) if p.process_noise else np.zeros(base.n)
        tw, tw_key = base, ()
        tp = 0.0
        for k, tk in enumerate(ts):
            if k % 500 == 0:
                ctx.check_cancelled()
            # piecewise-constant parameter faults
            key = tuple((f.target, f.magnitude) for f in p.faults if f.type == "parameter_step" and tk >= f.t_start)
            if key != tw_key:
                pars = dict(d.parameters)
                for tgt, mag in key:
                    pars[tgt] = pars[tgt] + mag
                tw, tw_key = _Twin(d, pars), key
            nsub = max(1, int(math.ceil((tk - tp) / p.integration_step))) if tk > tp else 0
            h = (tk - tp) / nsub if nsub else 0.0
            for _ in range(nsub):
                x, _ = tw.propagate(x, None, tp, tp + h, h)
                if q.any():
                    x = x + q * np.sqrt(h) * rng.normal(size=base.n)
                tp += h
            tp = tk
            z = tw.h(x, tk) + rng.normal(size=base.m) * np.sqrt(np.diag(base.R))
            for f in p.faults:
                if f.type == "parameter_step" or tk < f.t_start:
                    continue
                j = sensors[f.target]
                if f.type == "sensor_bias":
                    z[j] += f.magnitude
                elif f.type == "sensor_drift":
                    z[j] += f.magnitude * (tk - f.t_start)
                elif f.type == "sensor_stuck":
                    stuck.setdefault(j, float(z[j]))
                    z[j] = stuck[j]
                elif f.type == "sensor_noise_increase":
                    z[j] += f.magnitude * rng.normal()
            X.append(x.copy())
            Z.append(z)
        X, Z = np.array(X), np.array(Z)
        out = Out({"t": ts, "true_states": {s: X[:, i] for i, s in enumerate(base.states)},
                   "measurements": {s.name: Z[:, j] for j, s in enumerate(d.sensors)},
                   "faults": [f.model_dump() for f in p.faults], "seed": ctx.seed,
                   "sensor_noise_std": {s.name: s.noise_std for s in d.sensors}})
        out.check("finite_stream", bool(np.all(np.isfinite(Z))), None)
        td, *cols = downsample(ts, *X.T, *Z.T)
        series = {f"{s} (true)": cols[i] for i, s in enumerate(base.states)}
        series.update({f"{s.name} (sensor)": cols[base.n + j] for j, s in enumerate(d.sensors)})
        out.visualizations.append(viz.line("Synthetic sensor stream", td, series, "t", "value"))
        return out

    # ------------------------------------------------------------------ assimilation
    def _ekf_common(self, p: AssimilationInputs, ctx, t: np.ndarray, Z: np.ndarray,
                    keep_cov: bool = False) -> tuple[_Twin, dict[str, Any]]:
        tw = _Twin(p.twin)
        x0 = tw.x0 if p.x0 is None else np.array([p.x0[s] for s in tw.states], float)
        sd = np.array([p.P0_std.get(s, 1.0) for s in tw.states]) if isinstance(p.P0_std, dict) else np.full(tw.n, float(p.P0_std))
        return tw, _run_ekf(tw, t, Z, x0, np.diag(sd**2), p.max_step, p.alpha, ctx, keep_cov)

    def _ekf_outputs(self, p: AssimilationInputs, tw: _Twin, t: np.ndarray, Z: np.ndarray, r: dict[str, Any]) -> Out:
        X, Pd = r["X"], r["P_diag"]
        n_flag = int(r["flags"].sum())
        valid = np.isfinite(r["nis"])
        mean_nis_per_dof = float(np.nanmean(r["nis"][valid] / r["dof"][valid])) if valid.any() else None
        o: dict[str, Any] = {"t": t, "estimates": {s: X[:, i] for i, s in enumerate(tw.states)},
                             "std": {s: np.sqrt(np.maximum(Pd[:, i], 0)) for i, s in enumerate(tw.states)},
                             "innovations": {s.name: r["innovations"][:, j] for j, s in enumerate(p.twin.sensors)},
                             "nis": r["nis"], "nis_threshold": r["nis_threshold"], "alert_times": t[r["flags"]],
                             "n_alerts": n_flag, "expected_false_alarms": float(p.alpha * valid.sum()),
                             "mean_nis_per_dof": mean_nis_per_dof, "final_state": dict(zip(tw.states, r["x_final"].tolist(), strict=True)),
                             "final_covariance": r["P_final"], "health_alerts": _health_alerts(tw, t, X)}
        out = Out(o)
        if p.truth:
            T = np.column_stack([as_array(p.truth[s], f"truth.{s}", 1) for s in tw.states if s in p.truth])
            idx = [i for i, s in enumerate(tw.states) if s in p.truth]
            if T.shape[0] != t.size:
                raise InputValidationError("truth series must match t")
            rmse = {tw.states[i]: float(np.sqrt(np.mean((X[:, i] - T[:, k]) ** 2))) for k, i in enumerate(idx)}
            o["state_rmse"] = rmse
            if len(idx) == tw.n:
                Hx = np.array([tw.h(T[k], t[k]) for k in range(t.size)])
                o["sensor_rmse_vs_truth"] = {s.name: float(np.sqrt(np.nanmean((Z[:, j] - Hx[:, j]) ** 2)))
                                             for j, s in enumerate(p.twin.sensors) if np.isfinite(Z[:, j]).any()}
            nees = []
            for k in range(t.size):
                e = X[k, idx] - T[k]
                Pk = np.diag(Pd[k, idx])
                nees.append(float(e @ (e / np.maximum(np.diag(Pk), 1e-300))))
            o["mean_nees_diag"] = float(np.mean(nees))
        if mean_nis_per_dof is not None:
            out.check("filter_consistent_nis", 0.3 < mean_nis_per_dof < 3.0, mean_nis_per_dof, severity="warning")
        out.check("covariance_positive", bool(np.all(Pd >= -1e-12)), None)
        for i, s in enumerate(tw.states):
            out.uncertainty.append(UncertaintyEstimate(quantity=f"{s}_final", estimate=float(r["x_final"][i]),
                                                       std=float(np.sqrt(max(r["P_final"][i, i], 0))), kind="standard_error",
                                                       source="mixed", method="EKF posterior covariance",
                                                       interpretation="Gaussian approximation; valid if linearization errors are small."))
        td, *cols = downsample(t, *X.T, *np.nan_to_num(Z, nan=np.nan).T)
        series = {f"{s} (estimate)": cols[i] for i, s in enumerate(tw.states)}
        for j, s in enumerate(p.twin.sensors):
            series[f"{s.name} (sensor)"] = cols[tw.n + j]
        out.visualizations.append(viz.line("Twin state synchronization (EKF)", td, series, "t", "value"))
        tn, nn, th = downsample(t, np.nan_to_num(r["nis"]), np.nan_to_num(r["nis_threshold"]))
        out.visualizations.append(viz.line("Normalized innovation squared", tn, {"NIS": nn, "chi2 threshold": th}, "t", "NIS"))
        return out

    @algorithm("assimilate", inputs=AssimilationInputs, capabilities=["state_synchronization", "data_assimilation",
               "extended_kalman_filter", "state_estimation"], backend="EKF (numpy RK4 + sympy Jacobians)",
               complexity="O(N_samples * (n^3 + m^3))",
               assumptions=["Gaussian noise, locally linear dynamics/observations", "Correct noise statistics (R, Q)"])
    def assimilate(self, p: AssimilationInputs, ctx) -> Out:
        """Synchronize the twin with a sensor log by extended Kalman filtering; report estimates, NIS and alerts."""
        t = as_array(p.t, "t", 1)
        if np.any(np.diff(t) < 0):
            raise InputValidationError("t must be non-decreasing")
        Z = _measurement_matrix(p.twin, t, p.measurements)
        tw, r = self._ekf_common(p, ctx, t, Z)
        return self._ekf_outputs(p, tw, t, Z, r)

    @algorithm("replay", inputs=ReplayInputs, capabilities=["historical_replay", "state_estimation", "audit"],
               backend="EKF (deterministic)", assumptions=["Same definition + log + settings => identical estimates"])
    def replay(self, p: ReplayInputs, ctx) -> Out:
        """Deterministically re-run estimation over a recorded sensor log (optionally a time window); returns a replay hash."""
        t = as_array(p.t, "t", 1)
        if np.any(np.diff(t) < 0):
            k = int(np.flatnonzero(np.diff(t) < 0)[0])
            raise InputValidationError(f"t must be non-decreasing (t[{k + 1}] = {t[k + 1]} follows t[{k}] = {t[k]}); "
                                       "a delayed reading must be placed at its own timestamp before replay")
        Z = _measurement_matrix(p.twin, t, p.measurements)
        sel = np.ones(t.size, bool)
        if p.t_start is not None:
            sel &= t >= p.t_start
        if p.t_end is not None:
            sel &= t <= p.t_end
        if not sel.any():
            raise InputValidationError("no samples in the requested window")
        t, Z = t[sel], Z[sel]
        tw, r = self._ekf_common(p, ctx, t, Z, keep_cov=bool(p.query_times))
        out = self._ekf_outputs(p, tw, t, Z, r)
        out.outputs["replay_hash"] = stable_hash({"X": np.round(r["X"], 12), "P": np.round(r["P_diag"], 12)})
        out.outputs["definition_content_hash"] = stable_hash({k: v for k, v in to_jsonable(p.twin.model_dump()).items()
                                                              if k not in ("version", "metadata")})
        beliefs = []
        observed = np.any(np.isfinite(np.asarray(Z, float)), axis=1)
        t_obs = t[observed]
        gaps = np.diff(t_obs)
        stale_after = p.stale_after_s or (10.0 * float(np.median(gaps[gaps > 0])) if np.any(gaps > 0) else None)
        n_stale = 0
        for q in p.query_times:
            k = int(np.searchsorted(t, q, side="right") - 1)
            if k < 0:
                beliefs.append({"time": q, "state": None, "note": "before first sample"})
            else:
                j = int(np.searchsorted(t_obs, q, side="right") - 1)
                last = float(t_obs[j]) if j >= 0 else None
                age = (q - last) if last is not None else None
                stale = age is None or (stale_after is not None and age > stale_after)
                n_stale += stale
                xq, Pq = r["X"][k], r["P_all"][k]
                if q > t[k]:  # predict forward from the last estimate to the query time (state and covariance)
                    xq, Pq = tw.propagate(xq.copy(), Pq.copy(), float(t[k]), float(q), p.max_step)
                beliefs.append({"time": q, "as_of_sample_time": float(t[k]), "propagated_s": float(q - t[k]),
                                "last_reading_time": last,
                                "seconds_since_last_reading": age, "stale_threshold_s": stale_after, "stale": stale,
                                "state": dict(zip(tw.states, np.asarray(xq, float).tolist(), strict=True)),
                                "std": dict(zip(tw.states, np.sqrt(np.maximum(np.diag(Pq), 0)).tolist(), strict=True))})
        if n_stale:
            out.warnings.append(f"{n_stale} of {len(p.query_times)} beliefs are stale: their last actual reading is older "
                                f"than {stale_after} s (or there is none); the state is a prediction, not an estimate")
        out.outputs["beliefs"] = beliefs
        return out

    @algorithm("estimate_step", inputs=StepInputs, capabilities=["real_time_state_estimation", "streaming"],
               backend="EKF predict + update (one step)", complexity="O(n^3 + m^3)")
    def estimate_step(self, p: StepInputs, ctx) -> Out:
        """Stateless real-time step: (state, covariance, t_prev) + measurement at t_now -> updated state and covariance."""
        tw = _Twin(p.twin)
        x = np.array([p.state[s] for s in tw.states], float)
        P = as_array(p.covariance, "covariance", 2)
        if P.shape != (tw.n, tw.n):
            raise InputValidationError(f"covariance must be {tw.n}x{tw.n}")
        if p.t_now < p.t_prev:
            raise InputValidationError("t_now must be >= t_prev")
        unknown = set(p.measurement) - {s.name for s in p.twin.sensors}
        if unknown:
            raise InputValidationError(f"unknown sensors {sorted(unknown)}")
        x, P = tw.propagate(x, P, p.t_prev, p.t_now, p.max_step)
        prior = x.copy()
        z = np.array([np.nan if p.measurement.get(s.name) is None else float(p.measurement[s.name]) for s in p.twin.sensors])
        u = tw.update(x, P, z, p.t_now)
        thr = float(stats.chi2.ppf(1 - p.alpha, u["dof"])) if u["dof"] else None
        alert = bool(u["nis"] is not None and thr is not None and u["nis"] > thr)
        out = Out({"t": p.t_now, "state": dict(zip(tw.states, u["x"].tolist(), strict=True)), "covariance": u["P"],
                   "prior_state": dict(zip(tw.states, prior.tolist(), strict=True)),
                   "innovation": {s.name: u["innovation"][j] for j, s in enumerate(p.twin.sensors)},
                   "nis": u["nis"], "nis_threshold": thr, "alert": alert,
                   "health": tw.health_values(u["x"], p.t_now),
                   "health_alerts": _health_alerts(tw, np.array([p.t_now]), u["x"][None])})
        return out

    # ------------------------------------------------------------------ read-only live connectors
    @algorithm("opcua_read", inputs=OPCUAReadInputs, capabilities=["industrial_data_acquisition", "opc_ua", "read_only"],
               backend="asyncua client, Read service (Value attribute) only", requires=["asyncua"], deterministic=False,
               approval="external_connection",
               assumptions=["Values are read as the server reports them; t is the client's monotonic clock from the first read."])
    def opcua_read(self, p: OPCUAReadInputs, ctx) -> Out:
        """Poll OPC UA node values (read-only, anonymous) into a stream the assimilation algorithms accept."""
        from ucip.engines import _industrial

        _industrial.check_endpoint(p.endpoint, ("opc.tcp",))
        r = _industrial.opcua_read(p.endpoint, p.nodes, p.samples, p.interval_s, p.timeout_s, ctx.check_cancelled,
                                   ctx.progress)
        out = Out({"endpoint": p.endpoint, **r, "samples": len(r["t"])})
        bad = {n: sum(s != "Good" for s in v) for n, v in r["status"].items()}
        out.check("endpoint_allow_listed", True, p.endpoint)
        out.check("all_reads_good", not any(bad.values()), bad, severity="warning")
        if any(r["non_numeric"].values()):
            out.warnings.append(f"non-numeric values recorded as null: {r['non_numeric']}")
        out.warnings.append("Live read: the result depends on the device state at read time and is not reproducible.")
        return out

    @algorithm("mqtt_subscribe", inputs=MQTTInputs, capabilities=["industrial_data_acquisition", "mqtt", "read_only"],
               backend="paho-mqtt, SUBSCRIBE at QoS 0 only (no publish, no will message)", requires=["paho"],
               deterministic=False, approval="external_connection",
               assumptions=["Messages are timestamped on arrival (client monotonic clock, relative to the first message).",
                            "QoS 0: messages lost by the broker or network are not detected."])
    def mqtt_subscribe(self, p: MQTTInputs, ctx) -> Out:
        """Collect numeric MQTT messages (subscribe only) into an event stream the assimilation algorithms accept."""
        from ucip.engines import _industrial

        scheme, host, port = _industrial.check_endpoint(p.endpoint, ("mqtt", "mqtts"))
        r = _industrial.mqtt_subscribe(host, port, scheme == "mqtts", p.topics, p.duration_s, p.max_messages,
                                       p.json_field, p.timeout_s, ctx.check_cancelled, ctx.progress)
        out = Out({"endpoint": p.endpoint, **r})
        out.check("endpoint_allow_listed", True, p.endpoint)
        if r["rejected_payloads"]:
            out.warnings.append(f"{r['rejected_payloads']} message(s) without a numeric payload were skipped")
        if not r["t"]:
            out.warnings.append("no numeric messages arrived during the subscription window")
        out.warnings.append("Live read: the result depends on what the broker delivered and is not reproducible.")
        return out

    # ------------------------------------------------------------------ calibration
    @algorithm("calibrate", inputs=CalibrationInputs, capabilities=["model_calibration", "parameter_estimation",
               "identifiability"], backend="scipy.optimize.least_squares (trust-region reflective)",
               assumptions=["Sensor noise is Gaussian with the declared std", "Deterministic dynamics over the fitting window"])
    def calibrate(self, p: CalibrationInputs, ctx) -> Out:
        """Fit twin parameters (and optionally initial states) to a sensor history by weighted least squares."""
        d = p.twin
        t = as_array(p.t, "t", 1)
        Z = _measurement_matrix(d, t, p.measurements)
        for nm in p.fit_parameters:
            if nm not in d.parameters:
                raise InputValidationError(f"unknown parameter {nm}")
        for nm in p.fit_initial_state:
            if nm not in d.state_variables:
                raise InputValidationError(f"unknown state {nm}")
        names = list(p.fit_parameters) + [f"{s}(0)" for s in p.fit_initial_state]
        theta0 = np.array([d.parameters[k] for k in p.fit_parameters] + [d.initial_state[s] for s in p.fit_initial_state])
        lo = np.array([p.bounds.get(k, (-np.inf, np.inf))[0] for k in p.fit_parameters] + [-np.inf] * len(p.fit_initial_state))
        hi = np.array([p.bounds.get(k, (-np.inf, np.inf))[1] for k in p.fit_parameters] + [np.inf] * len(p.fit_initial_state))
        # nudge a start on a finite lower bound inside it; an infinite bound needs no nudge (-inf + 1e-12 * inf is nan)
        theta0 = np.clip(theta0, np.where(np.isfinite(lo), lo + 1e-12 * np.abs(lo), lo), hi)
        sig = np.array([s.noise_std for s in d.sensors])
        mask = np.isfinite(Z)
        calls = [0]

        def predict(theta: np.ndarray) -> np.ndarray:
            calls[0] += 1
            if calls[0] % 20 == 0:
                ctx.check_cancelled()
            pars = dict(zip(p.fit_parameters, theta[: len(p.fit_parameters)], strict=True))
            tw = _Twin(d, pars)
            x = tw.x0.copy()
            for i, s in enumerate(p.fit_initial_state):
                x[tw.states.index(s)] = theta[len(p.fit_parameters) + i]
            Y = np.empty_like(Z)
            tp = t[0]
            for k, tk in enumerate(t):
                x, _ = tw.propagate(x, None, tp, tk, p.max_step)
                Y[k] = tw.h(x, tk)
                tp = tk
            return Y

        def resid(theta: np.ndarray) -> np.ndarray:
            try:
                Y = predict(theta)
            except InputValidationError:
                return np.full(int(mask.sum()), 1e6)
            return ((Y - Z) / sig)[mask]

        r0 = resid(theta0)
        res = optimize.least_squares(resid, theta0, bounds=(lo, hi), max_nfev=p.max_nfev, x_scale="jac")
        J = res.jac
        n_obs = int(mask.sum())
        chi2 = float(res.fun @ res.fun)
        dof = max(1, n_obs - len(theta0))
        sv = np.linalg.svd(J, compute_uv=False)
        rank = int(np.sum(sv > sv[0] * 1e-8)) if sv.size else 0
        cov = np.linalg.pinv(J.T @ J) * max(chi2 / dof, 1.0)
        se = np.sqrt(np.maximum(np.diag(cov), 0))
        corr = cov / np.outer(np.maximum(se, 1e-300), np.maximum(se, 1e-300))
        o = {"estimates": dict(zip(names, res.x.tolist(), strict=True)), "std_errors": dict(zip(names, se.tolist(), strict=True)),
             "initial_cost": float(r0 @ r0), "final_cost": chi2, "reduced_chi2": chi2 / dof, "n_observations": n_obs,
             "converged": bool(res.success), "message": res.message, "jacobian_rank": rank, "n_fitted": len(theta0),
             "identifiable": rank == len(theta0), "correlation": corr, "nfev": int(res.nfev)}
        out = Out(o)
        out.check("converged", res.success, res.message, severity="warning")
        out.check("identifiable", rank == len(theta0), {"rank": rank, "n": len(theta0)}, severity="warning")
        out.check("noise_consistent_fit", 0.5 < chi2 / dof < 2.0, chi2 / dof, severity="warning")
        for nm, v, s in zip(names, res.x, se, strict=True):
            out.uncertainty.append(UncertaintyEstimate(quantity=nm, estimate=float(v), lower=float(v - 1.96 * s), upper=float(v + 1.96 * s),
                                                       level=0.95, kind="confidence_interval", source="parameter",
                                                       method="Gauss-Newton covariance at optimum",
                                                       interpretation="Local (linearized) interval; assumes correct noise model."))
        return out

    # ------------------------------------------------------------------ predictive maintenance
    @algorithm("predictive_maintenance", deterministic=False, inputs=MaintenanceInputs, capabilities=["predictive_maintenance",
               "remaining_useful_life", "degradation_modeling"], backend="scipy curve fitting + residual bootstrap",
               assumptions=["Degradation follows the fitted trend (linear or exponential) beyond the observed window",
                            "Residuals are exchangeable (no regime change)"])
    def predictive_maintenance(self, p: MaintenanceInputs, ctx) -> Out:
        """Fit linear/exponential degradation of a health indicator and estimate remaining useful life with an interval."""
        rng = ctx.rng()
        t, h = as_array(p.t, "t", 1), as_array(p.health_indicator, "health_indicator", 1)
        if t.size != h.size or np.any(np.diff(t) <= 0):
            raise InputValidationError("t must be strictly increasing and match health_indicator")
        thr = p.failure_threshold
        sign = 1.0 if p.direction == "increasing" else -1.0
        failed_now = sign * (h[-1] - thr) >= 0
        t0, span = float(t[0]), float(t[-1] - t[0])
        tt = t - t0

        def fit(kind: str, y: np.ndarray) -> np.ndarray | None:
            if kind == "linear":
                return np.polyfit(tt, y, 1)
            # exponential: y = c + a*exp(b t); start from log-linear fit of the deviation from c0
            c0 = y[0] - sign * 1e-6
            dev = np.abs(y - c0) + 1e-12
            b0, la0 = np.polyfit(tt, np.log(dev), 1)
            try:
                par, _ = optimize.curve_fit(lambda x, a, b, c: c + a * np.exp(b * x), tt, y,
                                            p0=[sign * np.exp(la0), b0, c0], maxfev=20000)
                return par
            except (RuntimeError, optimize.OptimizeWarning):
                return None

        def predict(kind: str, par: np.ndarray, x: np.ndarray) -> np.ndarray:
            return np.polyval(par, x) if kind == "linear" else par[2] + par[0] * np.exp(np.clip(par[1] * x, -700, 700))

        def crossing(kind: str, par: np.ndarray) -> float | None:
            grid = np.linspace(tt[-1], tt[-1] + p.horizon_factor * max(span, 1e-12), 20001)
            g = sign * (predict(kind, par, grid) - thr)
            idx = np.flatnonzero(g >= 0)
            return None if not idx.size else float(grid[idx[0]] - tt[-1])

        fits = {}
        for kind in p.models:
            par = fit(kind, h)
            if par is None:
                continue
            res = h - predict(kind, par, tt)
            k = 2 if kind == "linear" else 3
            rss = float(res @ res)
            aic = t.size * math.log(max(rss / t.size, 1e-300)) + 2 * k
            fits[kind] = {"params": par, "rss": rss, "aic": aic, "rul": crossing(kind, par), "residuals": res}
        if not fits:
            raise InputValidationError("no degradation model could be fitted")
        best = min(fits, key=lambda k: fits[k]["aic"])
        bf = fits[best]
        ruls = []
        for b in range(p.n_bootstrap):
            if b % 100 == 0:
                ctx.check_cancelled()
            yb = predict(best, bf["params"], tt) + rng.choice(bf["residuals"], size=t.size, replace=True)
            par = fit(best, yb)
            if par is None:
                continue
            c = crossing(best, par)
            ruls.append(np.inf if c is None else c)
        ruls_a = np.array(ruls)
        lo_q, hi_q = (1 - p.level) / 2, 1 - (1 - p.level) / 2
        interval = [float(np.quantile(ruls_a, lo_q)), float(np.quantile(ruls_a, hi_q))] if ruls_a.size else [None, None]
        o = {"best_model": best, "models": {k: {"params": v["params"], "aic": v["aic"], "rul": v["rul"]} for k, v in fits.items()},
             "rul": 0.0 if failed_now else bf["rul"], "rul_interval": interval, "level": p.level,
             "fraction_bootstrap_no_failure_within_horizon": float(np.mean(~np.isfinite(ruls_a))) if ruls_a.size else None,
             "current_time": float(t[-1]), "predicted_failure_time": None if bf["rul"] is None else float(t[-1] + bf["rul"]),
             "already_beyond_threshold": bool(failed_now)}
        out = Out(o)
        if bf["rul"] is None:
            out.warnings.append("fitted trend does not reach the failure threshold within the search horizon")
        out.uncertainty.append(UncertaintyEstimate(quantity="remaining_useful_life", estimate=bf["rul"],
                                                   lower=interval[0], upper=interval[1] if np.isfinite(interval[1] or np.inf) else None,
                                                   level=p.level, kind="bootstrap_interval", source="mixed",
                                                   method=f"residual bootstrap ({best} model)",
                                                   interpretation="Conditional on the degradation model form; excludes model-form uncertainty."))
        grid = np.linspace(tt[0], tt[-1] + (bf["rul"] or span) * 1.2, 300)
        out.visualizations.append(viz.line("Degradation and RUL", grid + t0, {"fitted": predict(best, bf["params"], grid),
                                           "threshold": np.full(grid.size, thr)}, "t", "health indicator"))
        return out

    # ------------------------------------------------------------------ scenarios
    @algorithm("scenario_analysis", inputs=ScenarioInputs, capabilities=["scenario_analysis", "what_if_simulation", "forecasting"],
               backend="RK4 (numpy)", assumptions=["Scenarios change parameters/inputs; the model structure is unchanged"])
    def scenario_analysis(self, p: ScenarioInputs, ctx) -> Out:
        """Simulate the twin forward under alternative parameter/input scenarios and evaluate health thresholds."""
        t = np.linspace(p.t_start, p.t_start + p.horizon, p.n_points)
        results = []
        series: dict[str, Any] = {}
        for sc in p.scenarios:
            ctx.check_cancelled()
            tw = _Twin(p.twin, sc.parameters, sc.inputs)
            x = tw.x0.copy() if sc.initial_state is None else np.array([sc.initial_state.get(s, tw.x0[i]) for i, s in enumerate(tw.states)])
            X = [x.copy()]
            for k in range(1, t.size):
                x, _ = tw.propagate(x, None, t[k - 1], t[k], p.max_step)
                X.append(x.copy())
            X = np.array(X)
            alerts = _health_alerts(tw, t, X)
            results.append({"name": sc.name, "final_state": dict(zip(tw.states, X[-1].tolist(), strict=True)),
                            "min": dict(zip(tw.states, X.min(0).tolist(), strict=True)),
                            "max": dict(zip(tw.states, X.max(0).tolist(), strict=True)),
                            "health_alerts": alerts, "first_violation_time": min((a["first_time"] for a in alerts), default=None),
                            "trajectory": {s: X[:, i] for i, s in enumerate(tw.states)}})
            series[f"{sc.name}: {tw.states[0]}"] = X[:, 0]
        out = Out({"t": t, "scenarios": results,
                   "ranking_by_first_violation": sorted([r["name"] for r in results],
                                                        key=lambda n: next(r["first_violation_time"] or np.inf for r in results if r["name"] == n))})
        out.visualizations.append(viz.line("Scenario comparison", t, series, "t", "state"))
        out.assumptions.append("Scenario outcomes are conditional on the twin model being valid outside the calibrated regime.")
        return out

    # ------------------------------------------------------------------ health monitoring
    @algorithm("health_monitoring", inputs=MonitorInputs, capabilities=["health_monitoring", "anomaly_detection",
               "fault_detection", "alerting"], backend="EKF innovations + chi-square tests (scipy.stats)",
               assumptions=["Under nominal operation NIS ~ chi2(m); departures indicate faults or model mismatch"])
    def health_monitoring(self, p: MonitorInputs, ctx) -> Out:
        """Residual-based health monitoring: per-sample and windowed NIS chi-square tests plus health thresholds -> alerts."""
        t = as_array(p.t, "t", 1)
        Z = _measurement_matrix(p.twin, t, p.measurements)
        tw, r = self._ekf_common(p, ctx, t, Z)
        nis, dof = np.nan_to_num(r["nis"]), r["dof"]
        w = p.window
        csum = np.concatenate([[0.0], np.cumsum(nis)])
        cdof = np.concatenate([[0], np.cumsum(dof)])
        win_flags = np.zeros(t.size, bool)
        win_stat = np.full(t.size, np.nan)
        for k in range(w - 1, t.size):
            s, dd = csum[k + 1] - csum[k + 1 - w], cdof[k + 1] - cdof[k + 1 - w]
            if dd:
                win_stat[k] = s
                win_flags[k] = s > stats.chi2.ppf(1 - p.alpha, dd)
        alerts = []
        for ep in _episodes(t, r["flags"], p.min_consecutive):
            alerts.append({"type": "innovation_outlier", "severity": "warning", **ep})
        for ep in _episodes(t, win_flags, p.min_consecutive):
            alerts.append({"type": "windowed_nis", "severity": "critical", **ep})
        alerts += _health_alerts(tw, t, r["X"])
        first = min((a.get("start_time", a.get("first_time")) for a in alerts), default=None)
        status = "critical" if any(a["severity"] == "critical" for a in alerts) else ("warning" if alerts else "nominal")
        per_sensor = {}
        for j, s in enumerate(p.twin.sensors):
            v = r["innovations"][:, j]
            ok = np.isfinite(v)
            per_sensor[s.name] = {"mean_innovation": float(np.mean(v[ok])) if ok.any() else None,
                                  "rms_innovation": float(np.sqrt(np.mean(v[ok] ** 2))) if ok.any() else None}
        out = Out({"status": status, "alerts": alerts, "n_alerts": len(alerts), "first_alert_time": first,
                   "per_sample_flags": int(r["flags"].sum()), "window_flags": int(win_flags.sum()),
                   "expected_false_alarms_per_sample_test": float(p.alpha * np.isfinite(r["nis"]).sum()),
                   "per_sensor": per_sensor, "nis": r["nis"], "windowed_nis": win_stat, "t": t},
                  nan_means_missing={"nis", "windowed_nis"})  # NaN: no measurement / window not yet full
        out.assumptions.append(f"False-alarm probability per test = {p.alpha}; multiple testing over time inflates total false alarms.")
        tn, nn = downsample(t, np.nan_to_num(win_stat))
        out.visualizations.append(viz.line("Windowed NIS", tn, {"windowed NIS": nn}, "t", "sum NIS"))
        return out
