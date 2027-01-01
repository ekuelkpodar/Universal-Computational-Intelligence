"""Engine 29 — Control Systems Engine: LTI modelling, stability (poles, Routh-Hurwitz), time and frequency response,
controllability/observability, PID simulation and tuning, LQR/LQE/LQG, linear MPC (cvxpy), system identification
(ARX, FOPDT) and H-infinity / H2 norms.

SIMULATION ONLY: nothing in this engine connects to, or should be used to directly command, real (safety-critical)
plants. Designs must be independently verified before any deployment.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator
from scipy import linalg, optimize

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.expressions import compile_numeric, parse_expression
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate
from ucip.engines._shared import as_array, downsample

SAFETY_NOTE = "Simulation only: never connect these results directly to a real or safety-critical system."
Matrix = list[list[float]]


class SystemSpec(Spec):
    """An LTI system as a SISO transfer function (num/den, descending powers) or a state-space model (A, B, C, D)."""

    num: list[float] | None = Field(None, max_length=50)
    den: list[float] | None = Field(None, max_length=50)
    A: Matrix | None = None
    B: Matrix | None = None
    C: Matrix | None = None
    D: Matrix | None = None
    dt: float | None = Field(None, ge=0, description="sampling time; None/0 = continuous time")

    @model_validator(mode="after")
    def _one_form(self) -> SystemSpec:
        tf_ = self.num is not None and self.den is not None
        ss_ = self.A is not None and self.B is not None and self.C is not None
        if tf_ == ss_:
            raise ValueError("give either num/den (transfer function) or A/B/C[/D] (state space)")
        return self


def _sys(spec: SystemSpec):
    import control as ct

    dt = spec.dt or 0
    if spec.num is not None:
        den = np.trim_zeros(np.asarray(spec.den, float), "f")
        if den.size == 0:
            raise InputValidationError("denominator is zero")
        num = as_array(spec.num, "num", 1)
        if np.trim_zeros(num, "f").size > den.size:
            raise InputValidationError("improper transfer function (deg num > deg den)")
        return ct.tf(num, as_array(den, "den", 1), dt)
    A = as_array(spec.A, "A", 2)
    n = A.shape[0]
    if A.shape != (n, n) or n > 200:
        raise InputValidationError("A must be square (n <= 200)")
    B = as_array(spec.B, "B", 2)
    C = as_array(spec.C, "C", 2)
    D = as_array(spec.D, "D", 2) if spec.D is not None else np.zeros((C.shape[0], B.shape[1]))
    if B.shape[0] != n or C.shape[1] != n or D.shape != (C.shape[0], B.shape[1]):
        raise InputValidationError(f"inconsistent dimensions A{A.shape} B{B.shape} C{C.shape} D{D.shape}")
    return ct.ss(A, B, C, D, dt)


def _is_discrete(sys) -> bool:
    dt = sys.dt
    return dt is True or (isinstance(dt, (int, float)) and not isinstance(dt, bool) and dt > 0)


def _stable(poles: np.ndarray, discrete: bool, tol: float = 1e-9) -> bool:
    if poles.size == 0:
        return True
    return bool(np.all(np.abs(poles) < 1 - tol)) if discrete else bool(np.all(poles.real < -tol))


def _are_residual(A, B, Q, R, N, X, disc: bool):
    """Gain, residual and relative residual (Frobenius, normalised by the sum of the term norms) of the CARE/DARE."""
    f = np.linalg.norm
    if disc:
        BXA = B.T @ X @ A + N.T
        K = np.linalg.solve(R + B.T @ X @ B, BXA)
        AXA = A.T @ X @ A
        Res = AXA - X - BXA.T @ K + Q
        scale = f(AXA) + f(X) + f(BXA.T @ K) + f(Q)
    else:
        BX = B.T @ X + N.T
        K = np.linalg.solve(R, BX)
        AX = A.T @ X
        Res = AX + AX.T - BX.T @ K + Q
        scale = 2 * f(AX) + f(BX.T @ K) + f(Q)
    return K, Res, float(f(Res) / scale) if scale > 0 else float(f(Res))


def _newton_refine(A, B, Q, R, N, X, disc: bool, max_steps: int = 10):
    """Newton's method on the Riccati equation (Kleinman 1968; Hewer 1971) started from a stabilizing X.

    Each step solves a Lyapunov equation in the current closed loop. A step is kept only if it at least halves the
    relative residual and leaves the closed loop stable, so refinement never makes the reported residual worse."""
    from scipy import linalg

    K, Res, r = _are_residual(A, B, Q, R, N, X, disc)
    r0, steps = r, 0
    for _ in range(max_steps):
        if r < 1e-15:
            break
        Acl = A - B @ K
        if not _stable(np.linalg.eigvals(Acl), disc, tol=0.0):
            break
        try:
            with warnings.catch_warnings():  # an ill-conditioned step is judged by its residual below, not by the warning
                warnings.simplefilter("ignore", linalg.LinAlgWarning)
                D = linalg.solve_discrete_lyapunov(Acl.T, Res) if disc else linalg.solve_continuous_lyapunov(Acl.T, -Res)
        except (np.linalg.LinAlgError, ValueError):
            break
        Xn = X + D
        Xn = (Xn + Xn.T) / 2
        if not np.all(np.isfinite(Xn)):
            break
        Kn, Resn, rn = _are_residual(A, B, Q, R, N, Xn, disc)
        if not rn < 0.5 * r or not _stable(np.linalg.eigvals(A - B @ Kn), disc, tol=0.0):
            break
        X, K, Res, r, steps = Xn, Kn, Resn, rn, steps + 1
    return X, K, r, r0, steps


def _cplx(z: np.ndarray) -> list[dict[str, float]]:
    return [{"real": float(np.real(v)), "imag": float(np.imag(v))} for v in np.atleast_1d(z)]


def _siso(sys) -> None:
    if sys.ninputs != 1 or sys.noutputs != 1:
        raise InputValidationError("this algorithm requires a SISO system")


def _tf_coeffs(sys) -> tuple[list[float], list[float]]:
    import control as ct

    tfs = ct.ss2tf(sys) if isinstance(sys, ct.StateSpace) else sys
    return [float(x) for x in np.atleast_1d(tfs.num[0][0])], [float(x) for x in np.atleast_1d(tfs.den[0][0])]


def routh_table(coeffs: list[float], eps: float = 1e-9) -> tuple[np.ndarray, int, list[str]]:
    """Routh array for a polynomial (descending powers). Returns (table, # sign changes, notes).

    A zero first-column pivot is replaced by +eps; an all-zero row is replaced by the derivative of the auxiliary
    polynomial (roots symmetric about the origin, reported in notes).
    """
    a = np.trim_zeros(np.asarray(coeffs, float), "f")
    if a.size < 2:
        raise InputValidationError("polynomial must have degree >= 1")
    n = a.size - 1
    cols = (n + 2) // 2
    T = np.zeros((n + 1, cols))
    T[0, : len(a[0::2])] = a[0::2]
    T[1, : len(a[1::2])] = a[1::2]
    notes: list[str] = []
    for i in range(2, n + 1):
        if np.allclose(T[i - 1], 0, atol=eps * max(1.0, np.abs(T).max())):
            order = n - (i - 2)  # degree of auxiliary polynomial from row i-2
            aux = T[i - 2]
            powers = np.arange(order, -1, -2)[: cols]
            deriv = aux[: len(powers)] * powers
            T[i - 1, : len(deriv)] = deriv
            notes.append(f"row s^{n - i + 1} was all zero: replaced by derivative of auxiliary polynomial "
                         f"(roots symmetric about the origin, possibly on the imaginary axis)")
        if abs(T[i - 1, 0]) < eps:
            T[i - 1, 0] = eps
            notes.append(f"zero pivot in row s^{n - i + 1} replaced by epsilon")
        for j in range(cols - 1):
            T[i, j] = (T[i - 1, 0] * T[i - 2, j + 1] - T[i - 2, 0] * T[i - 1, j + 1]) / T[i - 1, 0]
    first = T[:, 0]
    changes = int(np.sum(np.sign(first[:-1]) * np.sign(first[1:]) < 0))
    return T, changes, notes


def _step_metrics(t: np.ndarray, y: np.ndarray, final: float | None = None, settle: float = 0.02) -> dict[str, float | None]:
    yf = float(y[-1]) if final is None else final
    if abs(yf) < 1e-12:
        return {"final_value": yf, "overshoot_pct": None, "rise_time": None, "settling_time": None, "peak": float(np.max(y))}
    yn = y / yf
    peak_i = int(np.argmax(yn))
    os_ = max(0.0, (yn[peak_i] - 1) * 100)
    try:
        t10 = t[np.flatnonzero(yn >= 0.1)[0]]
        t90 = t[np.flatnonzero(yn >= 0.9)[0]]
        rise = float(t90 - t10)
    except IndexError:
        rise = None
    outside = np.flatnonzero(np.abs(yn - 1) > settle)
    settling = float(t[outside[-1] + 1]) if outside.size and outside[-1] + 1 < t.size else (0.0 if not outside.size else None)
    return {"final_value": yf, "overshoot_pct": float(os_), "rise_time": rise, "settling_time": settling,
            "peak": float(y[peak_i]), "peak_time": float(t[peak_i])}


# ============================================================================= input models
class ModelInputs(Inputs):
    system: SystemSpec
    discretize_dt: float | None = Field(None, gt=0, description="also return the zero-order-hold discretization")


class RouthInputs(Inputs):
    coefficients: list[float] = Field(..., min_length=2, max_length=40, description="characteristic polynomial, descending powers")


class TimeResponseInputs(Inputs):
    system: SystemSpec
    kind: Literal["step", "impulse", "forced", "initial"] = "step"
    t_final: float = Field(10.0, gt=0, le=1e6)
    n_points: int = Field(1000, ge=10, le=100_000)
    input_expression: str | None = Field(None, description="u(t) as safe expression for kind='forced', e.g. 'sin(2*t)'")
    input_values: list[float] | None = Field(None, description="u samples on the time grid for kind='forced'")
    x0: list[float] | None = None
    settling_band: float = Field(0.02, gt=0, lt=0.5)


class FrequencyInputs(Inputs):
    system: SystemSpec
    omega_min: float = Field(1e-3, gt=0)
    omega_max: float = Field(1e3, gt=0)
    n_points: int = Field(500, ge=10, le=20_000)


class CtrbInputs(Inputs):
    system: SystemSpec
    tol: float | None = Field(None, gt=0, description="rank tolerance (default: numpy SVD tolerance)")


class PIDInputs(Inputs):
    plant: SystemSpec
    kp: float = 1.0
    ki: float = 0.0
    kd: float = 0.0
    derivative_filter: float = Field(100.0, gt=0, description="N: derivative term Kd*N*s/(s+N)")
    t_final: float = Field(20.0, gt=0, le=1e5)
    n_points: int = Field(2000, ge=50, le=100_000)
    setpoint: float = 1.0
    settling_band: float = Field(0.02, gt=0, lt=0.5)
    u_min: float | None = Field(None, description="actuator lower limit (enables the time-stepped simulation)")
    u_max: float | None = Field(None, description="actuator upper limit (enables the time-stepped simulation)")
    anti_windup: Literal["none", "clamping", "back_calculation"] = Field(
        "clamping", description="with actuator limits: 'clamping' stops integrating while saturated in the direction "
                                "of the error; 'back_calculation' bleeds the integrator by (u_sat - u)/Tt")
    tracking_time: float | None = Field(None, gt=0, description="back-calculation Tt (default Ti = kp/ki)")
    disturbance: dict[str, float] | None = Field(None, description="input-disturbance step {'time': t0, 'magnitude': "
                                                 "d} added to the plant input (enables the time-stepped simulation)")


class PIDTuneInputs(Inputs):
    plant: SystemSpec
    method: Literal["ziegler_nichols", "optimize_ise", "fopdt_imc"] = "ziegler_nichols"
    controller: Literal["P", "PI", "PID"] = "PID"
    ultimate_gain: float | None = Field(None, gt=0, description="Ku (otherwise computed from the gain margin)")
    ultimate_period: float | None = Field(None, gt=0)
    derivative_filter: float = Field(100.0, gt=0)
    t_final: float = Field(30.0, gt=0, le=1e5)
    effort_weight: float = Field(0.0, ge=0, description="ISE + w * integral(u^2)")
    max_iter: int = Field(300, ge=10, le=5000)
    imc_lambda: float | None = Field(None, gt=0, description="IMC closed-loop time constant (fopdt_imc)")
    fopdt: dict[str, float] | None = Field(None, description="{'K':..,'tau':..,'theta':..} for fopdt_imc (else identified from step)")


class LQRInputs(Inputs):
    A: Matrix
    B: Matrix
    Q: Matrix
    R: Matrix
    N: Matrix | None = None
    dt: float | None = Field(None, gt=0, description="discrete-time LQR if given (A, B already discrete)")
    x0: list[float] | None = None
    t_final: float = Field(10.0, gt=0)
    refine: bool = Field(True, description="Newton (Kleinman/Hewer) refinement of the Riccati solution; a step is kept "
                         "only if it at least halves the relative residual and keeps the closed loop stable")


class LQGInputs(Inputs):
    A: Matrix
    B: Matrix
    C: Matrix
    Q: Matrix = Field(..., description="state weight")
    R: Matrix = Field(..., description="input weight")
    W: Matrix = Field(..., description="process noise covariance (enters through G = I unless G given)")
    V: Matrix = Field(..., description="measurement noise covariance")
    G: Matrix | None = None


class MPCInputs(Inputs):
    A: Matrix
    B: Matrix
    dt: float | None = Field(None, gt=0, description="if given, (A, B) are continuous and are ZOH-discretized with dt")
    Q: Matrix
    R: Matrix
    x0: list[float]
    x_ref: list[float] | None = None
    horizon: int = Field(20, ge=1, le=200)
    steps: int = Field(50, ge=1, le=2000)
    u_min: list[float] | None = None
    u_max: list[float] | None = None
    x_min: list[float] | None = None
    x_max: list[float] | None = None
    terminal_cost: bool = Field(True, description="use the DARE solution as terminal cost")
    disturbance: list[float] | None = Field(None, description="constant additive state disturbance on the simulated plant")


class ARXInputs(Inputs):
    u: list[float] = Field(..., min_length=10, max_length=1_000_000)
    y: list[float] = Field(..., min_length=10, max_length=1_000_000)
    na: int = Field(2, ge=0, le=50)
    nb: int = Field(2, ge=1, le=50)
    nk: int = Field(1, ge=0, le=100)
    dt: float = Field(1.0, gt=0)
    validation_fraction: float = Field(0.3, ge=0, lt=0.9)


class FOPDTInputs(Inputs):
    t: list[float] = Field(..., min_length=10, max_length=1_000_000)
    y: list[float] = Field(..., min_length=10, max_length=1_000_000)
    step_size: float = Field(1.0, description="magnitude of the input step applied at t_step")
    t_step: float = 0.0
    y0: float | None = Field(None, description="initial steady state (default: mean of samples before the step)")


class HinfSynInputs(Inputs):
    """Standard H-infinity problem in DGKF normalised form (D11 = 0, D22 = 0)."""

    A: Matrix
    B1: Matrix = Field(..., description="disturbance input matrix")
    B2: Matrix = Field(..., description="control input matrix")
    C1: Matrix = Field(..., description="performance output matrix")
    C2: Matrix = Field(..., description="measurement matrix")
    D12: Matrix = Field(..., description="control feedthrough to z; must satisfy D12'[C1 D12] = [0 I]")
    D21: Matrix = Field(..., description="disturbance feedthrough to y; must satisfy [B1; D21] D21' = [0; I]")
    gamma_max: float = Field(1e4, gt=0, description="upper end of the gamma search")
    gamma_tol: float = Field(1e-6, gt=0, lt=0.1, description="relative tolerance of the gamma bisection")
    margin: float = Field(1.01, ge=1.0, le=2.0, description="controller is built at margin * gamma_min (central controller degenerates at gamma_min)")


class NormInputs(Inputs):
    system: SystemSpec
    tol: float = Field(1e-8, gt=0, lt=1e-2)


# ============================================================================= engine
class ControlSystemsEngine(Engine):
    id = "control_systems"
    number = 29
    name = "Control Systems Engine"
    description = ("Linear control analysis and design in simulation: transfer functions and state space, poles/zeros, "
                   "stability and Routh-Hurwitz, step/impulse/forced responses, Bode/Nyquist with margins, "
                   "controllability/observability, PID simulation and tuning, LQR/Kalman/LQG, constrained linear MPC "
                   "(cvxpy), ARX and FOPDT identification and H-infinity/H2 norms. " + SAFETY_NOTE)
    subsystem = "dynamical-systems"
    domains = ["engineering", "robotics", "process-control", "aerospace", "energy", "biomedical"]
    primary_packages = ["control", "scipy", "numpy", "cvxpy"]
    optional_packages = ["slycot", "do-mpc", "casadi", "GEKKO", "harold"]
    data_modalities = ["transfer_functions", "state_space", "time_series"]
    assumptions = ["Linear time-invariant models (nonlinear plants must be linearized first).", SAFETY_NOTE]
    limitations = [
        "Simulation only; no hardware or real-time interfaces.",
        "Transfer-function algorithms are SISO; state-space algorithms support MIMO where noted.",
        "Time delays are not represented in LTI models (FOPDT dead time is identified but simulated only via Padé if needed).",
        "MPC is linear with quadratic cost; nonlinear MPC (do-mpc/CasADi) is not available.",
        "H-infinity synthesis covers the DGKF-normalised output-feedback problem (D11 = D22 = 0); loop shifting / "
        "scaling of general plants, mixed-sensitivity weighting helpers and mu-analysis are not implemented.",
        "Adaptive control (MRAC, gain scheduling) is not implemented.",
        "`lqr` refuses an indefinite Q (some H-infinity-type Riccati problems have one) and relies on SciPy's Schur-based "
        "solvers plus Newton refinement; it does not use slycot's SB02OD/SB02MD, and fails where SciPy finds no finite "
        "solution (CAREX 2.6 at 1e9). On ill-conditioned equations the error follows the conditioning (down to 7.8 "
        "digits on DAREX 2.5 at 1e8).",
    ]
    planned = ["H-infinity synthesis for general plants (loop shifting) and mixed-sensitivity helpers", "mu-analysis / structured singular value",
               "adaptive control (MRAC, self-tuning regulators)", "nonlinear MPC (do-mpc/CasADi)", "gain scheduling",
               "subspace identification (N4SID)", "time-delay systems beyond Padé approximation"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("PID on G(s) = 1/(s^2+2s+1): closed-loop poles in the LHP and steady-state error ≈ 0 with integral action; "
                 "LQR on the double integrator matches the analytic gain K = [1, √3] and scipy's CARE solution; "
                 "Routh-Hurwitz sign changes equal the number of RHP roots; ARX recovers known coefficients; H-infinity "
                 "synthesis reaches the analytic optimum gamma = a + sqrt(a^2 + 2) of a scalar plant. "
                 "External: exact solutions of SLICOT's CAREX/DAREX Riccati benchmarks (docs/EXTERNAL_VALIDATION.md).")

    # ------------------------------------------------------------------ modelling
    @algorithm("lti_model", inputs=ModelInputs, capabilities=["transfer_functions", "state_space", "model_conversion",
               "poles_zeros", "stability_analysis"], backend="python-control", requires=["control"])
    def lti_model(self, p: ModelInputs, ctx) -> Out:
        """Build an LTI model; convert TF<->SS; poles, zeros, DC gain, damping and stability."""
        import control as ct

        sys = _sys(p.system)
        disc = _is_discrete(sys)
        poles = np.asarray(sys.poles())
        zeros = np.asarray(sys.zeros()) if sys.ninputs == 1 and sys.noutputs == 1 else np.array([])
        ss = ct.tf2ss(sys) if isinstance(sys, ct.TransferFunction) else sys
        o: dict[str, Any] = {"discrete": disc, "dt": sys.dt if disc else None, "n_states": int(ss.nstates),
                             "n_inputs": int(sys.ninputs), "n_outputs": int(sys.noutputs),
                             "poles": _cplx(poles), "zeros": _cplx(zeros), "stable": _stable(poles, disc),
                             "state_space": {"A": ss.A, "B": ss.B, "C": ss.C, "D": ss.D}}
        if sys.ninputs == 1 and sys.noutputs == 1:
            num, den = _tf_coeffs(sys)
            o["transfer_function"] = {"num": num, "den": den}
            # minimal order = rank of the (finite) Hankel matrix O C
            o["minimal_order"] = int(np.linalg.matrix_rank(ct.obsv(ss.A, ss.C) @ ct.ctrb(ss.A, ss.B))) if ss.nstates else 0
        try:
            dc = np.asarray(ct.dcgain(sys), float)
            o["dc_gain"] = dc
        except Exception:
            o["dc_gain"] = None
        if not disc:
            wn = np.abs(poles)
            zeta = np.where(wn > 0, -poles.real / np.where(wn > 0, wn, 1), 1.0)
            o["natural_frequencies"] = wn
            o["damping_ratios"] = zeta
        else:
            o["pole_magnitudes"] = np.abs(poles)
        if p.discretize_dt and not disc:
            dsys = ss.sample(p.discretize_dt, method="zoh")
            o["discretized"] = {"dt": p.discretize_dt, "A": dsys.A, "B": dsys.B, "C": dsys.C, "D": dsys.D,
                                "poles": _cplx(dsys.poles()), "stable": _stable(np.asarray(dsys.poles()), True)}
        out = Out(o)
        out.assumptions.append(SAFETY_NOTE)
        out.check("pole_count_matches_order", len(poles) == ss.nstates, None, severity="warning")
        out.visualizations.append(viz.scatter("Pole-zero map", list(poles.real) + list(zeros.real),
                                              list(poles.imag) + list(zeros.imag), name="poles/zeros", xlabel="Re", ylabel="Im"))
        return out

    @algorithm("routh_hurwitz", inputs=RouthInputs, capabilities=["stability_analysis", "routh_hurwitz"],
               backend="direct Routh array (numpy)", complexity="O(n^2)")
    def routh_hurwitz(self, p: RouthInputs, ctx) -> Out:
        """Routh-Hurwitz table; # first-column sign changes = # roots in the open right half-plane."""
        T, changes, notes = routh_table(p.coefficients)
        roots = np.roots(np.trim_zeros(np.asarray(p.coefficients, float), "f"))
        n_rhp = int(np.sum(roots.real > 1e-9))
        n_axis = int(np.sum(np.abs(roots.real) <= 1e-9))
        stable = changes == 0 and not notes and n_axis == 0
        n = T.shape[0] - 1
        out = Out({"table": T, "row_powers": [f"s^{n - i}" for i in range(n + 1)], "first_column": T[:, 0],
                   "sign_changes": changes, "rhp_roots_routh": changes, "stable": stable, "notes": notes,
                   "numerical_roots": _cplx(roots), "rhp_roots_numerical": n_rhp, "imaginary_axis_roots_numerical": n_axis})
        out.check("routh_matches_roots", changes == n_rhp, {"routh": changes, "roots": n_rhp},
                  severity="warning" if notes else "error")
        if notes:
            out.warnings.extend(notes)
        return out

    @algorithm("time_response", inputs=TimeResponseInputs, capabilities=["step_response", "impulse_response",
               "forced_response", "transient_metrics"], backend="python-control", requires=["control"])
    def time_response(self, p: TimeResponseInputs, ctx) -> Out:
        """Step / impulse / forced / initial-condition response with transient metrics."""
        import control as ct

        sys = _sys(p.system)
        disc = _is_discrete(sys)
        if disc:
            T = np.arange(0, p.t_final + 1e-12, sys.dt)[: p.n_points]
        else:
            T = np.linspace(0, p.t_final, p.n_points)
        if p.kind == "step":
            r = ct.step_response(sys, T=T)
        elif p.kind == "impulse":
            r = ct.impulse_response(sys, T=T)
        elif p.kind == "initial":
            if p.x0 is None:
                raise InputValidationError("x0 required for kind='initial'")
            r = ct.initial_response(ct.ss(sys) if isinstance(sys, ct.TransferFunction) else sys, T=T, X0=p.x0)
        else:
            if p.input_values is not None:
                U = as_array(p.input_values, "input_values", 1)
                if U.size != T.size:
                    raise InputValidationError(f"input_values must have {T.size} samples")
            elif p.input_expression:
                f = compile_numeric(parse_expression(p.input_expression, ["t"]), ["t"])
                U = np.broadcast_to(np.asarray(f(T), float), T.shape).copy()
            else:
                raise InputValidationError("forced response needs input_expression or input_values")
            if sys.ninputs != 1:
                raise InputValidationError("forced response supports a single input")
            r = ct.forced_response(sys, T=T, U=U, X0=p.x0 or 0)
        y = np.asarray(r.outputs)
        t = np.asarray(r.time)
        if y.ndim > 1:
            y = y.reshape(-1, t.size)[0]
        o: dict[str, Any] = {"t": t, "y": y, "kind": p.kind}
        poles = np.asarray(sys.poles())
        stable = _stable(poles, disc)
        o["stable"] = stable
        if p.kind == "step" and stable:
            dc = float(np.asarray(ct.dcgain(sys)).ravel()[0])
            o["metrics"] = _step_metrics(t, y, dc, p.settling_band)
            o["steady_state_value"] = dc
            o["final_sample_error_vs_dc"] = float(abs(y[-1] - dc))
        out = Out(o)
        if p.kind == "step" and not stable:
            out.warnings.append("system is not asymptotically stable: transient metrics not computed")
        out.check("finite_response", bool(np.all(np.isfinite(y))), None)
        td, yd = downsample(t, y)
        out.visualizations.append(viz.line(f"{p.kind} response", td, {"y": yd}, "t", "output"))
        return out

    @algorithm("frequency_response", inputs=FrequencyInputs, capabilities=["bode", "nyquist", "gain_margin", "phase_margin",
               "bandwidth"], backend="python-control (frequency_response, stability_margins)", requires=["control"])
    def frequency_response(self, p: FrequencyInputs, ctx) -> Out:
        """Bode magnitude/phase and Nyquist data with gain/phase/stability margins and bandwidth."""
        import control as ct

        sys = _sys(p.system)
        _siso(sys)
        if p.omega_max <= p.omega_min:
            raise InputValidationError("omega_max must exceed omega_min")
        disc = _is_discrete(sys)
        wmax = min(p.omega_max, np.pi / sys.dt) if disc else p.omega_max
        w = np.logspace(np.log10(p.omega_min), np.log10(wmax), p.n_points)
        fr = ct.frequency_response(sys, w)
        mag = np.asarray(fr.magnitude).ravel()
        phase = np.unwrap(np.asarray(fr.phase).ravel())
        H = mag * np.exp(1j * phase)
        gm, pm, sm, wpc, wgc, wms = ct.stability_margins(sys)
        mag_db = 20 * np.log10(np.maximum(mag, 1e-300))
        bw = None
        dc = mag_db[0]
        below = np.flatnonzero(mag_db < dc - 3.0103)
        if below.size:
            bw = float(w[below[0]])
        o = {"omega": w, "magnitude": mag, "magnitude_db": mag_db, "phase_deg": np.degrees(phase),
             "nyquist": {"real": H.real, "imag": H.imag},
             "gain_margin": None if not np.isfinite(gm) else float(gm),
             "gain_margin_db": None if not np.isfinite(gm) or gm <= 0 else float(20 * np.log10(gm)),
             "phase_margin_deg": None if not np.isfinite(pm) else float(pm),
             "stability_margin": float(sm) if np.isfinite(sm) else None,
             "phase_crossover_frequency": None if not np.isfinite(wpc) else float(wpc),
             "gain_crossover_frequency": None if not np.isfinite(wgc) else float(wgc),
             "bandwidth_3db": bw}
        out = Out(o)
        out.assumptions.append("Margins refer to unity negative feedback around the given open-loop transfer function.")
        wd, md, pd = downsample(w, mag_db, np.degrees(phase))
        out.visualizations.append(viz.line("Bode magnitude", np.log10(wd), {"|G| (dB)": md}, "log10 ω", "dB"))
        out.visualizations.append(viz.line("Bode phase", np.log10(wd), {"phase (deg)": pd}, "log10 ω", "deg"))
        re_, im_ = downsample(H.real, H.imag)
        out.visualizations.append(viz.line("Nyquist", re_, {"G(jω)": im_, }, "Re", "Im"))
        return out

    @algorithm("controllability_observability", inputs=CtrbInputs, capabilities=["controllability", "observability",
               "gramians", "pbh_test"], backend="python-control ctrb/obsv + scipy Lyapunov", requires=["control"])
    def controllability_observability(self, p: CtrbInputs, ctx) -> Out:
        """Controllability/observability matrices and ranks, PBH test per eigenvalue, Gramians for stable systems."""
        import control as ct

        sys = _sys(p.system)
        ss = ct.tf2ss(sys) if isinstance(sys, ct.TransferFunction) else sys
        A, B, C = np.asarray(ss.A), np.asarray(ss.B), np.asarray(ss.C)
        n = A.shape[0]
        Wc, Wo = ct.ctrb(A, B), ct.obsv(A, C)
        rc = int(np.linalg.matrix_rank(Wc, tol=p.tol))
        ro = int(np.linalg.matrix_rank(Wo, tol=p.tol))
        eig = np.linalg.eigvals(A)
        pbh = []
        for lam in eig:
            rc_l = np.linalg.matrix_rank(np.hstack([lam * np.eye(n) - A, B]), tol=p.tol)
            ro_l = np.linalg.matrix_rank(np.vstack([lam * np.eye(n) - A, C]), tol=p.tol)
            pbh.append({"eigenvalue": {"real": float(lam.real), "imag": float(lam.imag)},
                        "controllable": bool(rc_l == n), "observable": bool(ro_l == n)})
        disc = _is_discrete(ss)
        o: dict[str, Any] = {"n_states": n, "controllability_matrix": Wc, "observability_matrix": Wo,
                             "controllability_rank": rc, "observability_rank": ro, "controllable": rc == n,
                             "observable": ro == n, "pbh": pbh,
                             "stabilizable": all(e["controllable"] for e, lam in zip(pbh, eig, strict=True)
                                                 if (abs(lam) >= 1 if disc else lam.real >= 0)),
                             "detectable": all(e["observable"] for e, lam in zip(pbh, eig, strict=True)
                                               if (abs(lam) >= 1 if disc else lam.real >= 0))}
        if _stable(eig, disc):
            if disc:
                Gc = linalg.solve_discrete_lyapunov(A, B @ B.T)
                Go = linalg.solve_discrete_lyapunov(A.T, C.T @ C)
            else:
                Gc = linalg.solve_continuous_lyapunov(A, -B @ B.T)
                Go = linalg.solve_continuous_lyapunov(A.T, -C.T @ C)
            o["controllability_gramian"] = Gc
            o["observability_gramian"] = Go
            o["hankel_singular_values"] = np.sqrt(np.abs(np.sort(np.linalg.eigvals(Gc @ Go).real)[::-1]))
        out = Out(o)
        cond = float(np.linalg.cond(Wc)) if rc == n else float("inf")
        out.check("well_conditioned_controllability", cond < 1e12, cond, severity="warning")
        out.check("rank_agrees_with_pbh", (rc == n) == all(e["controllable"] for e in pbh), None, severity="warning")
        return out

    # ------------------------------------------------------------------ PID
    def _pid_loop(self, plant, kp: float, ki: float, kd: float, nf: float):
        import control as ct

        C = ct.tf([kp], [1])
        if ki:
            C = C + ct.tf([ki], [1, 0])
        if kd:
            C = C + ct.tf([kd * nf, 0], [1, nf])
        L = C * plant
        return C, L, ct.feedback(L, 1)

    def _pid_stepped(self, plant, p: PIDInputs) -> Out:
        """Time-stepped loop for actuator limits and input disturbances (nonlinear): exact zero-order-hold plant,
        forward-Euler integral, backward-Euler filtered derivative, saturation and anti-windup."""
        import control as ct

        lo = -np.inf if p.u_min is None else p.u_min
        hi = np.inf if p.u_max is None else p.u_max
        if not lo < hi:
            raise InputValidationError("u_min must be below u_max")
        dist = p.disturbance or {}
        if p.disturbance is not None and set(dist) - {"time", "magnitude"}:
            raise InputValidationError("disturbance takes 'time' and 'magnitude'")
        ss = ct.ss(plant)
        if np.any(np.asarray(ss.D) != 0):
            raise InputValidationError("actuator limits need a strictly proper plant (no direct feedthrough)")
        t = np.linspace(0, p.t_final, p.n_points)
        dt = float(t[1] - t[0])
        sd = ct.c2d(ss, dt, "zoh")
        Ad, Bd, Cd = (np.asarray(m, float) for m in (sd.A, sd.B, sd.C))
        Bd, Cd = Bd[:, 0], Cd[0, :]  # SISO: input column, output row
        Tt = p.tracking_time or (p.kp / p.ki if p.ki else None)
        if p.anti_windup == "back_calculation" and p.ki and not Tt:
            raise InputValidationError("back_calculation needs tracking_time when kp is 0")
        nf, n = p.derivative_filter, t.size
        x = np.zeros(Ad.shape[0])
        y, u, u_cmd, integ = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        i_term = D = 0.0
        e_prev = 0.0  # before the step the error is 0, so the derivative sees the step: the same kick as the linear model
        d_t0, d_mag = float(dist.get("time", 0.0)), float(dist.get("magnitude", 0.0))
        sat_steps = 0
        for k in range(n):
            yk = float(Cd @ x)
            e = p.setpoint - yk
            if p.kd:
                D = (D + p.kd * nf * (e - e_prev)) / (1 + nf * dt)
            v = p.kp * e + i_term + D
            uk = min(max(v, lo), hi)
            sat = uk != v
            sat_steps += sat
            if p.ki:
                if p.anti_windup == "none":
                    i_term += p.ki * e * dt
                elif p.anti_windup == "clamping":
                    if not (sat and np.sign(e) == np.sign(v - uk)):  # stop integrating further into the limit
                        i_term += p.ki * e * dt
                else:
                    i_term += (p.ki * e + (uk - v) / Tt) * dt
            y[k], u[k], u_cmd[k], integ[k] = yk, uk, v, i_term
            e_prev = e
            dk = d_mag if t[k] >= d_t0 else 0.0
            x = Ad @ x + Bd * (uk + dk)
        e_all = p.setpoint - y
        o: dict[str, Any] = {"t": t, "y": y, "u": u, "u_unsaturated": u_cmd, "integrator": integ,
                             "simulation": "time-stepped (zero-order hold, dt = t_final / (n_points - 1))",
                             "dt": dt, "actuator_limits": [p.u_min, p.u_max], "anti_windup": p.anti_windup,
                             "saturated_fraction": sat_steps / n, "disturbance": p.disturbance,
                             "ise": float(np.trapezoid(e_all**2, t)), "iae": float(np.trapezoid(np.abs(e_all), t)),
                             "itae": float(np.trapezoid(t * np.abs(e_all), t)),
                             "max_control_effort": float(np.max(np.abs(u))),
                             "metrics": _step_metrics(t, y, p.setpoint, p.settling_band),
                             "final_sample_error": float(abs(e_all[-1]))}
        out = Out(o)
        out.check("control_within_limits", bool(np.all((u >= lo - 1e-12) & (u <= hi + 1e-12))), [p.u_min, p.u_max])
        out.check("finite_response", bool(np.all(np.isfinite(y))), None)
        if sat_steps:
            out.warnings.append(f"The actuator saturated for {100 * sat_steps / n:.1f}% of the run; closed-loop poles "
                                "and linear margins do not describe the saturated loop.")
        if p.anti_windup == "none" and sat_steps and p.ki:
            out.warnings.append("No anti-windup: the integrator keeps growing while saturated, which typically causes "
                                "large overshoot when the actuator leaves the limit.")
        out.assumptions += ["Zero-order hold between samples: accuracy depends on dt relative to the loop dynamics.",
                            SAFETY_NOTE]
        td, yd, ud = downsample(t, y, u)
        out.visualizations.append(viz.line("Closed-loop step response (time-stepped)", td,
                                           {"y": yd, "setpoint": [p.setpoint] * len(td)}, "t", "y"))
        out.visualizations.append(viz.line("Control effort (saturated)", td, {"u": ud}, "t", "u"))
        return out

    @algorithm("pid_simulation", inputs=PIDInputs, capabilities=["pid_control", "closed_loop_simulation", "performance_metrics"],
               backend="python-control", requires=["control"],
               assumptions=["Unity negative feedback, setpoint step at t = 0, filtered derivative Kd N s/(s+N)", SAFETY_NOTE])
    def pid_simulation(self, p: PIDInputs, ctx) -> Out:
        """Closed-loop PID simulation: closed-loop poles, overshoot, rise/settling time, steady-state error, ISE/IAE."""
        import control as ct

        plant = _sys(p.plant)
        _siso(plant)
        if _is_discrete(plant):
            raise InputValidationError("pid_simulation expects a continuous-time plant")
        if p.u_min is not None or p.u_max is not None or p.disturbance is not None:
            return self._pid_stepped(plant, p)
        C, L, T = self._pid_loop(plant, p.kp, p.ki, p.kd, p.derivative_filter)
        cl_poles = np.asarray(T.poles())
        stable = _stable(cl_poles, False)
        t = np.linspace(0, p.t_final, p.n_points)
        r = ct.step_response(T * p.setpoint, T=t)
        y = np.asarray(r.outputs).ravel()
        e = p.setpoint - y
        u = np.asarray(ct.forced_response(ct.feedback(C, plant), T=t, U=np.full_like(t, p.setpoint)).outputs).ravel()
        o: dict[str, Any] = {"t": t, "y": y, "u": u, "closed_loop_poles": _cplx(cl_poles), "stable": stable,
                             "controller_tf": dict(zip(("num", "den"), _tf_coeffs(C), strict=True)),
                             "ise": float(np.trapezoid(e**2, t)), "iae": float(np.trapezoid(np.abs(e), t)),
                             "itae": float(np.trapezoid(t * np.abs(e), t)), "max_control_effort": float(np.max(np.abs(u)))}
        if stable:
            dc = float(np.asarray(ct.dcgain(T)).ravel()[0]) * p.setpoint
            o["steady_state_error"] = float(p.setpoint - dc)
            o["metrics"] = _step_metrics(t, y, dc, p.settling_band)
            o["metrics"]["final_sample_error"] = float(abs(e[-1]))
        out = Out(o)
        out.check("closed_loop_stable", stable, o["closed_loop_poles"])
        if stable and p.ki != 0:
            out.check("zero_steady_state_error_with_integral", abs(o["steady_state_error"]) < 1e-6, o["steady_state_error"],
                      severity="warning")
        out.assumptions.append(SAFETY_NOTE)
        td, yd, ud = downsample(t, y, u)
        out.visualizations.append(viz.line("Closed-loop step response", td, {"y": yd, "setpoint": [p.setpoint] * len(td)}, "t", "y"))
        out.visualizations.append(viz.line("Control effort", td, {"u": ud}, "t", "u"))
        return out

    @algorithm("pid_tuning", inputs=PIDTuneInputs, capabilities=["pid_tuning", "ziegler_nichols", "imc_tuning", "ise_optimization"],
               backend="Ziegler-Nichols ultimate-cycle / SIMC-IMC / scipy Nelder-Mead on ISE", requires=["control"],
               assumptions=["Tuning rules are heuristics; verify robustness margins of the resulting loop", SAFETY_NOTE])
    def pid_tuning(self, p: PIDTuneInputs, ctx) -> Out:
        """Tune P/PI/PID gains by Ziegler-Nichols (ultimate gain), IMC/SIMC on an FOPDT model, or ISE minimization."""
        import control as ct

        plant = _sys(p.plant)
        _siso(plant)
        info: dict[str, Any] = {}
        kp, ki, kd = 1.0, (0.5 if p.controller != "P" else 0.0), (0.1 if p.controller == "PID" else 0.0)
        if p.method == "ziegler_nichols" or (p.method == "optimize_ise" and p.ultimate_gain is None):
            Ku, Tu = p.ultimate_gain, p.ultimate_period
            if Ku is None or Tu is None:
                gm, _, _, wpc, _, _ = ct.stability_margins(plant)
                if not np.isfinite(gm) or not np.isfinite(wpc) or wpc <= 0:
                    if p.method == "ziegler_nichols":
                        raise InputValidationError("plant has no finite gain margin (phase never reaches -180°): "
                                                   "Ziegler-Nichols ultimate-cycle tuning is not applicable")
                    Ku, Tu = None, None
                else:
                    Ku, Tu = float(gm), float(2 * np.pi / wpc)
            info.update({"ultimate_gain": Ku, "ultimate_period": Tu})
            if Ku is not None:
                if p.controller == "P":
                    kp, ki, kd = 0.5 * Ku, 0.0, 0.0
                elif p.controller == "PI":
                    kp = 0.45 * Ku
                    ki, kd = kp / (Tu / 1.2), 0.0
                else:
                    kp = 0.6 * Ku
                    ki, kd = kp / (Tu / 2), kp * Tu / 8
        elif p.method == "fopdt_imc":
            if p.fopdt:
                K, tau, theta = p.fopdt["K"], p.fopdt["tau"], p.fopdt.get("theta", 0.0)
            else:
                t = np.linspace(0, 50 * max(1.0, float(np.max(1 / np.maximum(np.abs(np.asarray(plant.poles()).real), 1e-3)))), 4000)
                y = np.asarray(ct.step_response(plant, T=t).outputs).ravel()
                K, tau, theta = _fit_fopdt(t, y, 1.0, 0.0, 0.0)[:3]
            lam = p.imc_lambda or max(theta, 0.2 * tau)
            kp = tau / (K * (lam + theta))
            ti = min(tau, 4 * (lam + theta))
            ki = kp / ti if p.controller != "P" else 0.0
            kd = 0.0
            if p.controller == "PID" and theta > 0:
                kp = (tau + theta / 2) / (K * (lam + theta / 2))
                ki = kp / (tau + theta / 2)
                kd = kp * tau * theta / (2 * tau + theta)
            info.update({"fopdt": {"K": K, "tau": tau, "theta": theta}, "lambda": lam, "rule": "SIMC/IMC"})
        if p.method == "optimize_ise":
            t = np.linspace(0, p.t_final, 1500)
            mask = np.array([1.0, 1.0 if p.controller != "P" else 0.0, 1.0 if p.controller == "PID" else 0.0])
            x0 = np.log(np.maximum(np.asarray([kp, ki, kd], float), 1e-3))
            n_eval = [0]

            def cost(z: np.ndarray) -> float:
                n_eval[0] += 1
                if n_eval[0] % 50 == 0:
                    ctx.check_cancelled()
                g = np.exp(z) * mask
                _, _, T = self._pid_loop(plant, *g, p.derivative_filter)
                if not _stable(np.asarray(T.poles()), False, 1e-6):
                    return 1e6
                y = np.asarray(ct.step_response(T, T=t).outputs).ravel()
                c = float(np.trapezoid((1 - y) ** 2, t))
                if p.effort_weight:
                    C, _, _ = self._pid_loop(plant, *g, p.derivative_filter)
                    u = np.asarray(ct.forced_response(ct.feedback(C, plant), T=t, U=np.ones_like(t)).outputs).ravel()
                    c += p.effort_weight * float(np.trapezoid(u**2, t))
                return c if np.isfinite(c) else 1e6

            res = optimize.minimize(cost, x0, method="Nelder-Mead", options={"maxiter": p.max_iter, "xatol": 1e-4, "fatol": 1e-8})
            kp, ki, kd = (np.exp(res.x) * mask).tolist()
            info.update({"optimizer_converged": bool(res.success), "ise_objective": float(res.fun), "evaluations": n_eval[0]})
        _, L, T = self._pid_loop(plant, kp, ki, kd, p.derivative_filter)
        cl = np.asarray(T.poles())
        stable = _stable(cl, False)
        gm, pm, *_ = ct.stability_margins(L)
        t = np.linspace(0, p.t_final, 1500)
        y = np.asarray(ct.step_response(T, T=t).outputs).ravel()
        o = {"method": p.method, "controller": p.controller, "kp": kp, "ki": ki, "kd": kd,
             "ti": kp / ki if ki else None, "td": kd / kp if kp else None, "closed_loop_poles": _cplx(cl), "stable": stable,
             "gain_margin": float(gm) if np.isfinite(gm) else None, "phase_margin_deg": float(pm) if np.isfinite(pm) else None,
             "metrics": _step_metrics(t, y, float(np.asarray(ct.dcgain(T)).ravel()[0]) if stable else None), **info}
        out = Out(o)
        out.check("closed_loop_stable", stable, None)
        out.assumptions.append(SAFETY_NOTE)
        td_, yd = downsample(t, y)
        out.visualizations.append(viz.line("Tuned closed-loop step response", td_, {"y": yd}, "t", "y"))
        return out

    # ------------------------------------------------------------------ optimal control
    @algorithm("lqr", inputs=LQRInputs, capabilities=["lqr", "optimal_control", "riccati_equation"],
               backend="python-control lqr/dlqr cross-checked with scipy.linalg.solve_continuous_are/solve_discrete_are",
               requires=["control"], assumptions=["(A, B) stabilizable, (Q^1/2, A) detectable, R positive definite"])
    def lqr(self, p: LQRInputs, ctx) -> Out:
        """Linear-quadratic regulator: gain, Riccati solution, closed-loop eigenvalues, verified against scipy ARE."""
        import control as ct

        A, B, Q, R = (as_array(m, nm, 2) for m, nm in ((p.A, "A"), (p.B, "B"), (p.Q, "Q"), (p.R, "R")))
        n, m = B.shape
        if A.shape != (n, n) or Q.shape != (n, n) or R.shape != (m, m):
            raise InputValidationError("dimension mismatch among A, B, Q, R")
        if np.any(np.linalg.eigvalsh((R + R.T) / 2) <= 0):
            raise InputValidationError("R must be positive definite")
        if np.any(np.linalg.eigvalsh((Q + Q.T) / 2) < -1e-12):
            raise InputValidationError("Q must be positive semidefinite")
        Nm = as_array(p.N, "N", 2) if p.N is not None else np.zeros((n, m))
        disc = p.dt is not None
        if disc:
            K, S, _ = ct.dlqr(A, B, Q, R, Nm)
            X = linalg.solve_discrete_are(A, B, Q, R, s=Nm)
        else:
            K, S, _ = ct.lqr(A, B, Q, R, Nm)
            X = linalg.solve_continuous_are(A, B, Q, R, s=Nm)
        K, S, X = np.asarray(K), np.asarray(S), np.asarray(X)
        steps_s = steps_x = 0
        if p.refine:
            # Both solutions are refined separately: two starting points reaching the same fixed point is the cross-check.
            S, K, resid, resid0, steps_s = _newton_refine(A, B, Q, R, Nm, S, disc)
            X, K_ref, _, _, steps_x = _newton_refine(A, B, Q, R, Nm, X, disc)
        else:
            K_ref, _, resid = _are_residual(A, B, Q, R, Nm, X, disc)
            _, _, resid = _are_residual(A, B, Q, R, Nm, S, disc)
            resid0 = resid
        Acl = A - B @ K
        eig = np.linalg.eigvals(Acl)
        stable = _stable(eig, disc)
        o: dict[str, Any] = {"K": K, "S": S, "closed_loop_eigenvalues": _cplx(eig), "stable": stable,
                             "care_solution_scipy": X, "riccati_difference": float(np.max(np.abs(S - X))),
                             "gain_difference": float(np.max(np.abs(K - K_ref))), "discrete": disc,
                             "riccati_relative_residual": resid, "riccati_relative_residual_unrefined": resid0,
                             "newton_refinement_steps": {"python_control": steps_s, "scipy": steps_x}}
        if p.x0 is not None:
            x0 = as_array(p.x0, "x0", 1)
            if x0.shape != (S.shape[0],):
                raise InputValidationError(f"x0 has {x0.size} entries for {S.shape[0]} states")
            o["optimal_cost_from_x0"] = float(x0 @ S @ x0)
            if disc:
                xs = [x0]
                for _ in range(int(p.t_final / p.dt)):
                    xs.append(Acl @ xs[-1])
                t = np.arange(len(xs)) * p.dt
                X_t = np.array(xs)
            else:
                t = np.linspace(0, p.t_final, 500)
                X_t = np.array([linalg.expm(Acl * ti) @ x0 for ti in t])
            o["t"], o["x"], o["u"] = t, X_t, -(X_t @ K.T)
            out_v = viz.line("LQR state trajectories", t, {f"x{i}": X_t[:, i] for i in range(n)}, "t", "state")
        out = Out(o)
        out.check("closed_loop_stable", stable, None)
        out.check("matches_scipy_are", o["riccati_difference"] < 1e-6 * max(1.0, float(np.abs(X).max())), o["riccati_difference"])
        out.check("riccati_residual_small", resid < 1e-8, resid, severity="warning")
        if p.x0 is not None:
            out.visualizations.append(out_v)
        out.assumptions.append(SAFETY_NOTE)
        return out

    @algorithm("lqg", inputs=LQGInputs, capabilities=["kalman_filter", "lqe", "lqg", "state_estimation"],
               backend="python-control lqr + lqe (continuous)", requires=["control"],
               assumptions=["Gaussian white process/measurement noise", "Separation principle for LQG"])
    def lqg(self, p: LQGInputs, ctx) -> Out:
        """Steady-state Kalman filter (LQE) and LQG controller; verifies separation of closed-loop eigenvalues."""
        import control as ct

        A, B, C = as_array(p.A, "A", 2), as_array(p.B, "B", 2), as_array(p.C, "C", 2)
        Q, R, W, V = (as_array(m, nm, 2) for m, nm in ((p.Q, "Q"), (p.R, "R"), (p.W, "W"), (p.V, "V")))
        G = as_array(p.G, "G", 2) if p.G is not None else np.eye(A.shape[0])
        n, m, q, g = A.shape[0], B.shape[1], C.shape[0], G.shape[1]
        want = {"A": (A, (n, n)), "B": (B, (n, m)), "C": (C, (q, n)), "Q": (Q, (n, n)), "R": (R, (m, m)),
                "G": (G, (n, g)), "W": (W, (g, g)), "V": (V, (q, q))}
        bad = [f"{k} is {v.shape[0]}x{v.shape[1]}, expected {s[0]}x{s[1]}" for k, (v, s) in want.items() if v.shape != s]
        if bad:
            raise InputValidationError("inconsistent LQG dimensions: " + "; ".join(bad))
        K, _, Ec = ct.lqr(A, B, Q, R)
        L, P, Ee = ct.lqe(A, G, C, W, V)
        K, L = np.asarray(K), np.asarray(L)
        n = A.shape[0]
        Acl = np.block([[A - B @ K, B @ K], [np.zeros((n, n)), A - L @ C]])
        eig = np.linalg.eigvals(Acl)
        expected = np.concatenate([np.linalg.eigvals(A - B @ K), np.linalg.eigvals(A - L @ C)])
        sep_err = float(np.max([np.min(np.abs(expected - e)) for e in eig]))
        out = Out({"K": K, "L": L, "estimation_error_covariance": np.asarray(P),
                   "controller_eigenvalues": _cplx(np.asarray(Ec)), "estimator_eigenvalues": _cplx(np.asarray(Ee)),
                   "closed_loop_eigenvalues": _cplx(eig), "stable": _stable(eig, False), "separation_error": sep_err,
                   "controller_state_space": {"A": A - B @ K - L @ C, "B": L, "C": -K}})
        out.check("closed_loop_stable", _stable(eig, False), None)
        out.check("separation_principle", sep_err < 1e-6 * max(1, float(np.abs(eig).max())), sep_err, severity="warning")
        out.warnings.append("LQG controllers can have arbitrarily poor robustness margins (Doyle 1978); check margins separately.")
        return out

    @algorithm("mpc", inputs=MPCInputs, capabilities=["model_predictive_control", "constrained_control", "receding_horizon"],
               backend="cvxpy QP (receding horizon) on a simulated linear plant", requires=["cvxpy", "control"],
               complexity="one QP with O(horizon * (n + m)) variables per step",
               assumptions=["Perfect state measurement, nominal linear model", SAFETY_NOTE])
    def mpc(self, p: MPCInputs, ctx) -> Out:
        """Linear MPC with input/state box constraints, simulated in closed loop on the (discretized) plant."""
        import control as ct
        import cvxpy as cp

        A, B = as_array(p.A, "A", 2), as_array(p.B, "B", 2)
        n, m = B.shape
        if p.dt is not None:
            d = ct.ss(A, B, np.eye(n), np.zeros((n, m))).sample(p.dt, method="zoh")
            A, B = np.asarray(d.A), np.asarray(d.B)
        Q, R = as_array(p.Q, "Q", 2), as_array(p.R, "R", 2)
        if Q.shape != (n, n) or R.shape != (m, m):
            raise InputValidationError("Q must be n x n and R m x m")
        x0 = as_array(p.x0, "x0", 1)
        xr = as_array(p.x_ref, "x_ref", 1) if p.x_ref is not None else np.zeros(n)
        if x0.shape != (n,) or xr.shape != (n,):
            raise InputValidationError(f"x0 and x_ref need {n} entries (got {x0.size} and {xr.size})")
        ur = np.linalg.lstsq(B, (np.eye(n) - A) @ xr, rcond=None)[0]
        if np.linalg.norm((np.eye(n) - A) @ xr - B @ ur) > 1e-6 * max(1, np.linalg.norm(xr)):
            raise InputValidationError("x_ref is not an equilibrium reachable with constant input")
        Pf = linalg.solve_discrete_are(A, B, Q, R) if p.terminal_cost else Q
        x = cp.Variable((n, p.horizon + 1))
        u = cp.Variable((m, p.horizon))
        xp = cp.Parameter(n)
        cost = 0
        cons = [x[:, 0] == xp]
        for k in range(p.horizon):
            cost += cp.quad_form(x[:, k] - xr, Q) + cp.quad_form(u[:, k] - ur, R)
            cons.append(x[:, k + 1] == A @ x[:, k] + B @ u[:, k])
            if p.u_min is not None:
                cons.append(u[:, k] >= np.asarray(p.u_min))
            if p.u_max is not None:
                cons.append(u[:, k] <= np.asarray(p.u_max))
            if p.x_min is not None:
                cons.append(x[:, k + 1] >= np.asarray(p.x_min))
            if p.x_max is not None:
                cons.append(x[:, k + 1] <= np.asarray(p.x_max))
        cost += cp.quad_form(x[:, p.horizon] - xr, (Pf + Pf.T) / 2)
        prob = cp.Problem(cp.Minimize(cost), cons)
        dist = as_array(p.disturbance, "disturbance", 1) if p.disturbance is not None else np.zeros(n)
        xs, us, statuses = [x0.copy()], [], []
        xc = x0.copy()
        for k in range(p.steps):
            if k % 10 == 0:
                ctx.check_cancelled()
                ctx.progress(k / p.steps, "MPC step")
            xp.value = xc
            prob.solve(solver=cp.CLARABEL if "CLARABEL" in cp.installed_solvers() else None)
            statuses.append(prob.status)
            if prob.status not in ("optimal", "optimal_inaccurate"):
                break
            uk = np.asarray(u.value[:, 0]).ravel()
            xc = A @ xc + B @ uk + dist
            us.append(uk)
            xs.append(xc.copy())
        X, U = np.array(xs), np.array(us).reshape(-1, m)
        tol = 1e-5
        u_ok = all([(p.u_min is None or np.all(U >= np.asarray(p.u_min) - tol)), (p.u_max is None or np.all(U <= np.asarray(p.u_max) + tol))])
        x_ok = all([(p.x_min is None or np.all(X[1:] >= np.asarray(p.x_min) - 1e-4)), (p.x_max is None or np.all(X[1:] <= np.asarray(p.x_max) + 1e-4))])
        feasible = len(us) == p.steps
        o = {"x": X, "u": U, "solver_status": statuses, "feasible_all_steps": feasible, "final_state": X[-1],
             "final_error": float(np.linalg.norm(X[-1] - xr)), "u_steady_state": ur, "A_discrete": A, "B_discrete": B,
             "input_constraints_satisfied": bool(u_ok), "state_constraints_satisfied": bool(x_ok)}
        out = Out(o)
        out.check("recursively_feasible", feasible, statuses[-1] if statuses else None)
        out.check("input_constraints", u_ok, None)
        out.check("state_constraints", x_ok, None, severity="warning")
        out.assumptions.append(SAFETY_NOTE)
        k = np.arange(len(X))
        out.visualizations.append(viz.line("MPC states", k, {f"x{i}": X[:, i] for i in range(n)}, "step", "state"))
        if len(U):
            out.visualizations.append(viz.line("MPC inputs", np.arange(len(U)), {f"u{i}": U[:, i] for i in range(m)}, "step", "input"))
        return out

    # ------------------------------------------------------------------ identification
    @algorithm("arx_identification", inputs=ARXInputs, capabilities=["system_identification", "arx", "least_squares"],
               backend="numpy least squares", complexity="O(N (na+nb)^2)",
               assumptions=["Equation-error model with white noise; bias if the noise is coloured", "Persistently exciting input"])
    def arx_identification(self, p: ARXInputs, ctx) -> Out:
        """Estimate an ARX(na, nb, nk) model by least squares with parameter standard errors and validation fit."""
        u, y = as_array(p.u, "u", 1), as_array(p.y, "y", 1)
        if u.size != y.size:
            raise InputValidationError("u and y must have equal length")
        N = y.size
        n_est = int(N * (1 - p.validation_fraction))
        start = max(p.na, p.nk + p.nb - 1)
        if n_est - start <= p.na + p.nb + 2:
            raise InputValidationError("not enough data for the requested orders")

        def regress(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
            rows = []
            for k in range(max(lo, start), hi):
                rows.append([-y[k - i] for i in range(1, p.na + 1)] + [u[k - p.nk - j] for j in range(p.nb)])
            return np.array(rows), y[max(lo, start):hi]

        Phi, Y = regress(0, n_est)
        theta, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
        resid = Y - Phi @ theta
        dof = max(1, len(Y) - theta.size)
        s2 = float(resid @ resid / dof)
        cov = s2 * np.linalg.pinv(Phi.T @ Phi)
        se = np.sqrt(np.maximum(np.diag(cov), 0))
        a, b = theta[: p.na], theta[p.na:]

        def simulate(lo: int, hi: int) -> np.ndarray:
            ys = y.copy()
            for k in range(max(lo, start), hi):
                ys[k] = -sum(a[i - 1] * ys[k - i] for i in range(1, p.na + 1)) + sum(b[j] * u[k - p.nk - j] for j in range(p.nb))
            return ys[max(lo, start):hi]

        def fit(yt: np.ndarray, yh: np.ndarray) -> float:
            return float(100 * (1 - np.linalg.norm(yt - yh) / max(np.linalg.norm(yt - yt.mean()), 1e-300)))

        o: dict[str, Any] = {"a": a, "b": b, "a_std_err": se[: p.na], "b_std_err": se[p.na:], "noise_variance": s2,
                             "orders": {"na": p.na, "nb": p.nb, "nk": p.nk}, "n_estimation": len(Y),
                             "fit_one_step_estimation_pct": fit(Y, Phi @ theta),
                             "transfer_function": {"num": [0.0] * p.nk + b.tolist(), "den": [1.0, *a.tolist()], "dt": p.dt,
                                                   "variable": "z^-1 (num/den in powers of z^-1)"}}
        n_par = theta.size
        o["aic"] = float(len(Y) * np.log(max(s2 * dof / len(Y), 1e-300)) + 2 * n_par)
        if n_est < N:
            Pv, Yv = regress(n_est, N)
            o["fit_one_step_validation_pct"] = fit(Yv, Pv @ theta)
            ysim = simulate(n_est, N)
            o["fit_simulation_validation_pct"] = fit(y[max(n_est, start):N], ysim)
        roots = np.roots(np.r_[1.0, a]) if p.na else np.array([])
        o["poles"] = _cplx(roots)
        o["stable"] = bool(np.all(np.abs(roots) < 1))
        out = Out(o)
        for i, (v, e) in enumerate(zip(theta, se, strict=True)):
            out.uncertainty.append(UncertaintyEstimate(quantity=(f"a{i + 1}" if i < p.na else f"b{i - p.na}"), estimate=float(v),
                                                       lower=float(v - 1.96 * e), upper=float(v + 1.96 * e), level=0.95,
                                                       kind="confidence_interval", source="parameter", method="OLS asymptotic",
                                                       interpretation="Valid only for white equation error."))
        out.check("identified_model_stable", o["stable"], None, severity="warning")
        return out

    @algorithm("fopdt_identification", inputs=FOPDTInputs, capabilities=["system_identification", "fopdt", "step_response_fitting"],
               backend="two-point (Smith) method + scipy.optimize.least_squares",
               assumptions=["Monotone step response of an overdamped process"])
    def fopdt_identification(self, p: FOPDTInputs, ctx) -> Out:
        """Estimate a first-order-plus-dead-time model K e^{-θs}/(τs+1) from step-response data."""
        t, y = as_array(p.t, "t", 1), as_array(p.y, "y", 1)
        if t.size != y.size or np.any(np.diff(t) <= 0):
            raise InputValidationError("t must be strictly increasing and match y in length")
        if p.step_size == 0:
            raise InputValidationError("step_size must be non-zero")
        y0 = p.y0 if p.y0 is not None else (float(np.mean(y[t < p.t_step])) if np.any(t < p.t_step) else float(y[0]))
        K, tau, theta, two_point, rmse, cov = _fit_fopdt(t, y, p.step_size, p.t_step, y0)
        out = Out({"K": K, "tau": tau, "theta": theta, "two_point_estimate": two_point, "rmse": rmse, "y0": y0,
                   "transfer_function": f"{K:.6g} * exp(-{theta:.6g} s) / ({tau:.6g} s + 1)"})
        if cov is not None:
            for nm, v, sd in zip(("K", "tau", "theta"), (K, tau, theta), np.sqrt(np.maximum(np.diag(cov), 0)), strict=True):
                out.uncertainty.append(UncertaintyEstimate(quantity=nm, estimate=v, std=float(sd), kind="standard_error",
                                                           source="parameter", method="Gauss-Newton covariance",
                                                           interpretation="Local linearization; assumes white measurement noise."))
        out.check("positive_time_constant", tau > 0, tau)
        return out

    # ------------------------------------------------------------------ norms
    @algorithm("hinf_synthesis", inputs=HinfSynInputs,
               capabilities=["h_infinity_synthesis", "robust_control", "riccati_equation", "output_feedback"],
               backend="two H-infinity Riccati equations via ordered Schur (scipy) + gamma bisection; DGKF central controller",
               complexity="O(bisection steps * n^3)",
               references=["Doyle, Glover, Khargonekar & Francis 1989, IEEE Trans. Automatic Control 34(8)",
                           "Zhou, Doyle & Glover 1996, Robust and Optimal Control"],
               assumptions=["D11 = 0, D22 = 0 and the DGKF normalisation D12'[C1 D12] = [0 I], [B1; D21] D21' = [0; I]",
                            "(A, B2) stabilisable and (C2, A) detectable; the regularity rank conditions hold", SAFETY_NOTE])
    def hinf_synthesis(self, p: HinfSynInputs, ctx) -> Out:
        """Sub-optimal H-infinity output-feedback controller: bisect for the smallest achievable gamma, then build the
        central controller at margin * gamma and verify closed-loop stability and the closed-loop H-infinity norm."""
        A = as_array(p.A, "A", 2)
        n = A.shape[0]
        if A.shape != (n, n):
            raise InputValidationError("A must be square")
        B1, B2, C1, C2 = as_array(p.B1, "B1", 2), as_array(p.B2, "B2", 2), as_array(p.C1, "C1", 2), as_array(p.C2, "C2", 2)
        D12, D21 = as_array(p.D12, "D12", 2), as_array(p.D21, "D21", 2)
        nw, nu, nz, ny = B1.shape[1], B2.shape[1], C1.shape[0], C2.shape[0]
        shapes = {"B1": (B1.shape, (n, nw)), "B2": (B2.shape, (n, nu)), "C1": (C1.shape, (nz, n)), "C2": (C2.shape, (ny, n)),
                  "D12": (D12.shape, (nz, nu)), "D21": (D21.shape, (ny, nw))}
        bad = {k: v[0] for k, v in shapes.items() if v[0] != v[1]}
        if bad or n > 200:
            raise InputValidationError(f"inconsistent or too large dimensions: {bad or n}")
        tol_n = 1e-9 * max(1.0, float(np.abs(np.hstack([C1, D12])).max()), float(np.abs(np.vstack([B1, D21])).max()))
        if not (np.allclose(D12.T @ C1, 0, atol=tol_n) and np.allclose(D12.T @ D12, np.eye(nu), atol=tol_n)):
            raise InputValidationError("D12'[C1 D12] must equal [0 I] (normalise the problem first)")
        if not (np.allclose(B1 @ D21.T, 0, atol=tol_n) and np.allclose(D21 @ D21.T, np.eye(ny), atol=tol_n)):
            raise InputValidationError("[B1; D21] D21' must equal [0; I] (normalise the problem first)")

        def riccati(Am, R, Q):
            """Stabilising solution of Am'X + X Am + X R X + Q = 0, or None."""
            H = np.block([[Am, R], [-Q, -Am.T]])
            ev = np.linalg.eigvals(H)
            if np.any(np.abs(ev.real) < 1e-9 * max(1.0, float(np.abs(ev).max()))):
                return None
            T, Z, k = linalg.schur(H, sort="lhp")
            if k != n:
                return None
            X1, X2 = Z[:n, :n], Z[n:, :n]
            if np.linalg.cond(X1) > 1e12:
                return None
            X = np.real(X2 @ np.linalg.inv(X1))
            X = (X + X.T) / 2
            res = Am.T @ X + X @ Am + X @ R @ X + Q
            if np.abs(res).max() > 1e-6 * max(1.0, np.abs(X).max()):
                return None
            return X

        def solve(g):
            X = riccati(A, B1 @ B1.T / g**2 - B2 @ B2.T, C1.T @ C1)
            Y = riccati(A.T, C1.T @ C1 / g**2 - C2.T @ C2, B1 @ B1.T)
            if X is None or Y is None:
                return None
            ex, ey = np.linalg.eigvalsh(X), np.linalg.eigvalsh(Y)
            scale = max(1.0, float(np.abs(ex).max()), float(np.abs(ey).max()))
            if ex.min() < -1e-8 * scale or ey.min() < -1e-8 * scale:
                return None
            rho = float(np.max(np.abs(np.linalg.eigvals(X @ Y))))
            if rho >= g**2 * (1 - 1e-9):
                return None
            return X, Y, rho

        hi = p.gamma_max
        if solve(hi) is None:
            raise InputValidationError(f"no stabilising H-infinity controller found with gamma <= {p.gamma_max}; check "
                                       "stabilisability/detectability or raise gamma_max")
        lo = 0.0
        it = 0
        while hi - lo > p.gamma_tol * hi and it < 200:
            ctx.check_cancelled()
            mid = (lo + hi) / 2
            if mid > 0 and solve(mid) is not None:
                hi = mid
            else:
                lo = mid
            it += 1
        gamma_min = hi
        g = gamma_min * p.margin
        sol = solve(g)
        if sol is None:  # the feasible set is upward closed in theory; numerically step up a little
            for k in range(1, 20):
                g = gamma_min * (p.margin + 0.01 * k)
                sol = solve(g)
                if sol is not None:
                    break
        if sol is None:
            raise InputValidationError("could not build the controller near gamma_min (numerical difficulty)")
        X, Y, rho = sol
        F = -B2.T @ X
        L = -Y @ C2.T
        Z = np.linalg.inv(np.eye(n) - Y @ X / g**2)
        Ak = A + B1 @ B1.T @ X / g**2 + B2 @ F + Z @ L @ C2
        Bk = -Z @ L
        Ck = F
        Acl = np.block([[A, B2 @ Ck], [Bk @ C2, Ak]])
        Bcl = np.vstack([B1, Bk @ D21])
        Ccl = np.hstack([C1, D12 @ Ck])
        Dcl = np.zeros((nz, nw))
        poles = np.linalg.eigvals(Acl)
        stable = bool(np.all(poles.real < -1e-9))
        cl_norm = hinf_norm(Acl, Bcl, Ccl, Dcl)[0] if stable else float("inf")
        out = Out({"gamma_min": gamma_min, "gamma": g, "bisection_iterations": it,
                   "controller": {"A": Ak, "B": Bk, "C": Ck, "D": np.zeros((nu, ny))},
                   "X_inf": X, "Y_inf": Y, "spectral_radius_XY": rho,
                   "closed_loop": {"stable": stable, "poles": _cplx(poles), "hinf_norm": cl_norm}})
        out.check("closed_loop_stable", stable)
        out.check("closed_loop_norm_below_gamma", cl_norm <= g * (1 + 1e-6), {"norm": cl_norm, "gamma": g})
        out.warnings.append(f"gamma_min is the smallest gamma for which the Riccati conditions hold, to relative "
                            f"tolerance {p.gamma_tol}; the controller is built at gamma = {g:.6g}.")
        return out

    @algorithm("system_norms", inputs=NormInputs, capabilities=["h_infinity_norm", "h2_norm", "robustness_analysis"],
               backend="Hamiltonian bisection (Boyd-Balakrishnan) + frequency sweep; H2 via Lyapunov Gramian",
               assumptions=["Continuous-time, asymptotically stable system for finite norms"])
    def system_norms(self, p: NormInputs, ctx) -> Out:
        """H-infinity norm (Hamiltonian bisection, cross-checked by frequency sweep) and H2 norm of a stable LTI system."""
        import control as ct

        sys = _sys(p.system)
        if _is_discrete(sys):
            raise InputValidationError("system_norms currently supports continuous-time systems")
        ss = ct.tf2ss(sys) if isinstance(sys, ct.TransferFunction) else sys
        A, B, C, D = (np.asarray(M, float) for M in (ss.A, ss.B, ss.C, ss.D))
        eig = np.linalg.eigvals(A) if A.size else np.array([])
        if not _stable(eig, False):
            out = Out({"stable": False, "hinf_norm": float("inf"), "h2_norm": float("inf")})
            out.warnings.append("unstable system: norms are infinite")
            return out
        hinf, sweep, w_peak, w, sw = hinf_norm(A, B, C, D, p.tol)
        h2 = None
        if np.allclose(D, 0):
            Wc = linalg.solve_continuous_lyapunov(A, -B @ B.T)
            h2 = float(np.sqrt(max(np.trace(C @ Wc @ C.T), 0)))
        out = Out({"stable": True, "hinf_norm": hinf, "hinf_norm_sweep": sweep, "peak_frequency_sweep": w_peak,
                   "h2_norm": h2, "h2_note": None if h2 is not None else "H2 norm infinite (non-zero feedthrough D)"})
        out.check("bisection_consistent_with_sweep", hinf >= sweep * (1 - 1e-6), {"bisection": hinf, "sweep": sweep})
        out.visualizations.append(viz.line("Maximum singular value", np.log10(np.maximum(w, 1e-4)), {"σmax": sw}, "log10 ω", "gain"))
        return out


def hinf_norm(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray, tol: float = 1e-8):
    """H-infinity norm of a stable continuous-time system by Hamiltonian bisection (Boyd-Balakrishnan), bracketed by a
    frequency sweep. Returns (norm, sweep maximum, sweep peak frequency, frequencies, sweep values)."""
    w = np.r_[0.0, np.logspace(-4, 4, 2000)]

    def sigma_max(wi: float) -> float:
        if A.size == 0:
            return float(np.linalg.norm(D, 2))
        G = C @ np.linalg.solve(1j * wi * np.eye(A.shape[0]) - A, B) + D
        return float(np.linalg.norm(G, 2))

    sw = np.array([sigma_max(wi) for wi in w])
    sweep = float(sw.max())
    w_peak = float(w[int(np.argmax(sw))])
    lo, hi = max(sweep, float(np.linalg.norm(D, 2))), max(2 * sweep, 1e-12)

    def has_imag_eig(g: float) -> bool:
        Rm = g**2 * np.eye(D.shape[1]) - D.T @ D
        Ri = np.linalg.inv(Rm)
        A11 = A + B @ Ri @ D.T @ C
        H = np.block([[A11, B @ Ri @ B.T], [-C.T @ (np.eye(D.shape[0]) + D @ Ri @ D.T) @ C, -A11.T]])
        ev = np.linalg.eigvals(H)
        return bool(np.any(np.abs(ev.real) < 1e-8 * max(1.0, float(np.abs(ev).max()))))

    if A.size:
        while has_imag_eig(hi):
            hi *= 2
        it = 0
        while (hi - lo) > tol * max(1.0, lo) and it < 200:
            mid = 0.5 * (lo + hi)
            if has_imag_eig(mid):
                lo = mid
            else:
                hi = mid
            it += 1
        hinf = 0.5 * (lo + hi)
    else:
        hinf = sweep
    return hinf, sweep, w_peak, w, sw


def _fit_fopdt(t: np.ndarray, y: np.ndarray, du: float, t_step: float, y0: float):
    """Fit K, tau, theta of a FOPDT step response; returns (K, tau, theta, two_point, rmse, cov)."""
    yf = float(np.mean(y[-max(3, y.size // 20):]))
    K0 = (yf - y0) / du
    if abs(K0) < 1e-12:
        raise InputValidationError("no response to the step (zero gain)")
    yn = (y - y0) / (yf - y0)
    tt = t - t_step
    try:
        t28 = float(tt[np.flatnonzero(yn >= 0.283)[0]])
        t63 = float(tt[np.flatnonzero(yn >= 0.632)[0]])
        tau0 = max(1.5 * (t63 - t28), 1e-6)
        th0 = max(t63 - tau0, 0.0)
    except IndexError:
        tau0, th0 = max((tt[-1] - tt[0]) / 5, 1e-6), 0.0
    two_point = {"K": K0, "tau": tau0, "theta": th0}

    def model(q: np.ndarray) -> np.ndarray:
        K, tau, th = q
        return y0 + K * du * np.where(tt > th, 1 - np.exp(-(tt - th) / max(tau, 1e-12)), 0.0)

    span = float(tt[-1] - min(tt[0], 0))
    res = optimize.least_squares(lambda q: model(q) - y, [K0, tau0, th0],
                                 bounds=([-np.inf, 1e-9, 0.0], [np.inf, 10 * span + 1, span]))
    K, tau, th = (float(v) for v in res.x)
    r = res.fun
    rmse = float(np.sqrt(np.mean(r**2)))
    cov = None
    try:
        J = res.jac
        dof = max(1, y.size - 3)
        cov = np.linalg.inv(J.T @ J) * float(r @ r / dof)
    except np.linalg.LinAlgError:
        pass
    return K, tau, th, two_point, rmse, cov
