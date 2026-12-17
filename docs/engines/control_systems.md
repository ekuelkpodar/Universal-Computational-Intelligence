# Engine 29 — Control Systems Engine (`control_systems`)

## Problem solved
Analysis, design and simulation of linear time-invariant (LTI) control systems: modelling (transfer
function / state space, continuous or discrete), stability, time and frequency responses, structural
properties, PID tuning, optimal control (LQR/LQG), constrained model predictive control, system
identification, system norms and H∞ output-feedback synthesis. **Safety note:** results are simulation-only and must not be deployed
to physical systems without independent engineering review.

## Scientific & mathematical foundations
- LTI models `G(s) = N(s)/D(s)`, `ẋ = Ax + Bu, y = Cx + Du`; zero-order-hold discretisation.
- **Routh–Hurwitz** array (with ε-substitution for zero pivots) — number of RHP roots = sign changes.
- Step/impulse/forced responses; rise time, overshoot, settling time (band), steady-state error.
- **Bode/Nyquist** data, gain and phase margins, crossover frequencies.
- Controllability `[B AB … Aⁿ⁻¹B]` and observability ranks; Gramians from Lyapunov equations;
  minimal order from the Hankel rank `rank(O·C)`.
- **PID** with filtered derivative `Kd N s/(s+N)`; Ziegler–Nichols ultimate-cycle rules; SIMC/IMC rules
  for FOPDT plants; numerical ISE (+ effort) minimisation.
- **LQR**: `u = −Kx`, `K = R⁻¹BᵀP` from the CARE/DARE. python-control's and scipy's solutions are each refined by
  Newton's method on the Riccati equation (Kleinman 1968 continuous, Hewer 1971 discrete; a step is kept only if it at
  least halves the relative residual and keeps the closed loop stable; `refine=false` turns it off), and the two
  refined solutions must agree. Outputs include `riccati_relative_residual` and `newton_refinement_steps`.
  **LQG**: LQR + Kalman filter (LQE) separation principle.
- **MPC**: receding-horizon QP `min Σ (x−x_ref)ᵀQ(x−x_ref) + uᵀRu + x_Nᵀ P x_N` subject to dynamics,
  input and state bounds (cvxpy, CLARABEL).
- **Identification**: ARX by least squares with validation fit; FOPDT by two-point method refined by
  nonlinear least squares.
- **Norms**: H∞ by Hamiltonian-matrix bisection (Boyd–Balakrishnan) confirmed by a frequency sweep;
  H2 by the controllability Gramian `‖G‖₂² = tr(C W_c Cᵀ)`.
- **H∞ synthesis** (Doyle–Glover–Khargonekar–Francis 1989): for the normalised standard problem
  (`D11 = D22 = 0`, `D12ᵀ[C1 D12] = [0 I]`, `[B1; D21] D21ᵀ = [0; I]`) a controller with `‖T_zw‖∞ < γ` exists iff
  the two H∞ Riccati equations have stabilising solutions `X∞, Y∞ ⪰ 0` with `ρ(X∞Y∞) < γ²`. Each equation is
  solved from the stable invariant subspace of its Hamiltonian (ordered Schur); γ is bisected; the central
  controller `A_K = A + γ⁻²B1B1ᵀX∞ + B2F + Z L C2`, `B_K = −Z L`, `C_K = F` (with `F = −B2ᵀX∞`, `L = −Y∞C2ᵀ`,
  `Z = (I − γ⁻²Y∞X∞)⁻¹`) is built at `margin·γ_min`, and the closed loop is checked for stability and for its
  H∞ norm being below γ.

## Algorithms
| id | backend | status |
|---|---|---|
| `lti_model` | python-control | implemented (requires control) |
| `routh_hurwitz` | direct Routh array (numpy) | implemented |
| `time_response` | python-control | implemented (requires control) |
| `frequency_response` | python-control (frequency_response, stability_margins) | implemented (requires control) |
| `controllability_observability` | python-control ctrb/obsv + scipy Lyapunov | implemented (requires control) |
| `pid_simulation` | python-control | implemented (requires control) |
| `pid_tuning` | Ziegler–Nichols / SIMC-IMC / Nelder–Mead on ISE | implemented (requires control) |
| `lqr` | python-control lqr/dlqr + scipy CARE/DARE cross-check | implemented (requires control) |
| `lqg` | python-control lqr + lqe (continuous) | implemented (requires control) |
| `mpc` | cvxpy QP (receding horizon) | implemented (requires cvxpy, control) |
| `arx_identification` | numpy least squares | implemented |
| `fopdt_identification` | two-point (Smith) method + scipy least_squares | implemented |
| `system_norms` | Hamiltonian bisection + frequency sweep; H2 via Gramian | implemented |
| `hinf_synthesis` | two H∞ Riccati equations (ordered Schur) + γ bisection; DGKF central controller | implemented |

## Package integrations
python-control 0.10, scipy (Riccati, Lyapunov, optimisation), cvxpy (CLARABEL/OSQP), numpy.
Planned/optional: slycot (minimal realisations; not needed for the normalised H∞ problem), harold, do-mpc / CasADi (nonlinear MPC),
SIPPY (subspace identification).

## Inputs
`system` / `plant`: `{num, den}` or `{A, B, C, D}`, optional `dt` (discrete). Controller parameters
(`kp`, `ki`, `kd`), weights (`Q`, `R`), constraints (`u_min`, `u_max`, `x_min`, `x_max`), identification
data (`u`, `y` or step-response `t`, `y`).

## Output interpretation
Poles, stability verdict, response metrics, margins, gains `K`, closed-loop poles, MPC trajectories and
constraint-satisfaction checks, identified parameters with validation fit; each result carries numeric
checks (e.g. Riccati residual, constraint violation ≤ tolerance).

## Assumptions
Linear time-invariant models; no time delay except in FOPDT identification/tuning formulas; perfect
actuation within bounds; MPC on a simulated linear plant with full state measurement.

## Computational complexity
Riccati/Lyapunov solvers O(n³); MPC O(steps × QP(horizon·(n+m))); H∞ bisection O(iterations × n³).

## Known limitations
H∞ synthesis needs the DGKF normalisation (no loop shifting for general `D11`/`D12`/`D21`, no
mixed-sensitivity weighting helpers); no μ synthesis, gain scheduling, adaptive or nonlinear MPC; no subspace (N4SID) identification;
minimal-realisation order estimated by Hankel rank (slycot `minreal` not used).

## Validation of H∞ synthesis
For `ẋ = a x + w1 + u`, `z = (x, u)`, `y = x + w2` the coupling condition at the optimum (`X∞ = γ`) gives
`γ² − 2aγ − 2 = 0`, so `γ_opt = a + √(a² + 2)`. The tests check the computed `γ_min` against this for
a ∈ {−2, 0, 1, 3}, check that the Riccati residual of `X∞` is below 1e-8 on a two-state oscillator, and check that
every closed loop is stable with measured H∞ norm ≤ γ.

## Example use cases
- Check a candidate PID loop for overshoot and settling time before hardware tests.
- Compute an LQR gain for a linearised inverted pendulum and verify closed-loop stability.
- Identify an FOPDT model from a plant step test and derive IMC tuning.

```json
{"engine_id": "control_systems", "algorithm_id": "lqr",
 "inputs": {"A": [[0, 1], [0, 0]], "B": [[0], [1]], "Q": [[1, 0], [0, 1]], "R": [[1]]}}
```

## Validation benchmark
PID closed loop on a known plant is stable with zero steady-state error for PI action (and 1/(1+K) for
P only); LQR gain for the double integrator equals `[1, √3]` (continuous and discrete Riccati residuals
< 1e-8, agreement with scipy); Routh–Hurwitz agrees with the polynomial roots; MPC respects input bounds;
ARX/FOPDT identification recovers simulated parameters; H∞ and H2 norms match closed forms (1 and 1/√2
for 1/(s+1); resonant peak 1/(2ζ√(1−ζ²)) for ζ = 0.1).

External: `lqr` against the exact solutions of SLICOT's CAREX and DAREX benchmark collections (Abels & Benner,
SLICOT Working Notes 1999-14 and 1999-16; examples transcribed from BB01AD/BB02AD and checked in 50-digit
arithmetic), 49 solves including parameter sweeps towards bad scaling and ill conditioning
(`tests/validation/test_carex.py`, `docs/EXTERNAL_VALIDATION.md`). Median 15.4 correct digits, worst 7.8 (DAREX
2.5 at 1e8, an ill-conditioned case). The sweep found that the Schur-based solvers alone fall to 1.6 digits on the
badly scaled CAREX 2.6 at 1e7 (and 7.3 at 1e4); Newton refinement, added because of this, recovers 15.9. Limits:
an indefinite Q is refused (CAREX 2.5 for small parameters), CAREX 2.6 at 1e9 fails (no finite solution from
SciPy), and CAREX 2.4 at 1e-9 is solved to 10 digits but flagged `closed_loop_stable = false` because its exact
closed-loop eigenvalue, about -1e-9, lies inside the stability tolerance.

## Implementation status
**Partial.** 13 algorithms implemented and tested (10 tests). Planned: H∞ / mixed-sensitivity synthesis,
μ-analysis, adaptive control, nonlinear MPC, gain scheduling, N4SID, explicit time-delay models.
