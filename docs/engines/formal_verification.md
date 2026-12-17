# Engine 38 — Formal Verification Engine (`formal_verification`)

## Problem solved
Establishes properties of models, constraints and state machines with machine-checked evidence:
satisfiability and optimisation, theorem proving over integer/real/Boolean arithmetic, bounded and
inductive model checking of transition systems, CTL model checking of finite Kripke structures,
probabilistic reachability in Markov chains and Markov decision processes, SAT with cardinality constraints, consistency of linear
constraint sets and property-based testing. Every output states a `verdict` (`proved`, `refuted`,
`unknown`) and an `evidence_type` (`formal_proof`, `bounded_check`, `empirical_test`, `numerical`) so a
bounded or sampled result is never reported as a proof.

## Scientific & mathematical foundations
- **SMT** (z3): QF_LIA/LRA/NIA/NRA with Booleans; `Optimize` for objectives; unsat cores via tracked
  assertions.
- **Validity by refutation**: `A ⊨ φ` iff `A ∧ ¬φ` is unsatisfiable; a model of `A ∧ ¬φ` is a counterexample.
- **Bounded model checking**: unroll `I(s₀) ∧ ⋀ T(sᵢ, sᵢ₊₁) ∧ ⋁ ¬P(sᵢ)` up to bound k.
- **k-induction** with simple-path constraints: base case (BMC to depth k) + inductive step
  `⋀ P(sᵢ) ∧ T ⇒ P(sₖ)`; complete for finite-state systems with simple-path constraints.
- **LTL safety** `G φ` with nested `X` encoded over the unrolling.
- **CTL**: fixpoint labelling — `EX`, `E[φ U ψ]` (least fixpoint), `EG` (greatest fixpoint), derived
  `AX`, `AF`, `AG`, `AU`, `EF`.
- **DTMC reachability**: prob-0 precomputation by graph search, then the linear system
  `(I − P_{??}) x = b` (scipy sparse solve) or bounded iteration `x_{k+1} = P x_k`.
- **MDP reachability**: graph precomputation (Prob0E/Prob1E for Pmax, Prob0A for Pmin; Baier & Katoen,
  *Principles of Model Checking*, 2008, §10.6) and then the linear program over the remaining states
  (scipy HiGHS). An optimal memoryless scheduler is extracted (for Pmax, actions that make progress toward
  the target, so end components cannot trap it) and verified by solving the induced DTMC.
- **Solver cross-check**: the z3 assertions are exported as SMT-LIB 2 and re-decided by cvc5; a model
  from cvc5 is substituted back and checked; on disagreement the verdict becomes `unknown`.
- **SAT**: CDCL solvers (CaDiCaL, Glucose, MiniSat, Lingeling, MapleSAT) via python-sat; cardinality
  constraints encoded with sequential counters; model enumeration with blocking clauses. `time_limit_s` (and the
  request timeout and cancellation) stop Glucose, MiniSat and MapleSAT with result `UNKNOWN`; CaDiCaL and
  Lingeling cannot be interrupted through python-sat, so an explicit limit is refused for them and a request
  timeout is enforced only under process isolation.
- **Linear consistency**: exact rational LRA/LIA (z3), deletion-based minimal infeasible subset,
  cross-checked by scipy `linprog`.
- **Property testing**: seeded random and boundary sampling with greedy shrinking of counterexamples.

## Algorithms
| id | backend | status |
|---|---|---|
| `smt_solve` | z3 (Solver / Optimize) | implemented (requires z3) |
| `prove` | z3 (unsat of assumptions ∧ ¬property) | implemented (requires z3) |
| `bmc` | z3 unrolling | implemented (requires z3) |
| `k_induction` | z3 | implemented (requires z3) |
| `ltl_safety_bmc` | z3 unrolling (safety fragment G φ with nested X) | implemented (requires z3) |
| `fsm_reachability` | breadth-first search | implemented |
| `ctl_check` | fixpoint labelling (EX, EU, EG) | implemented |
| `dtmc_reachability` | numpy/scipy (graph precomputation + linear solve; matrix powers) | implemented |
| `mdp_reachability` | graph precomputation + scipy linprog (HiGHS); scheduler verified on the induced DTMC | implemented |
| `sat_solve` | python-sat | implemented (requires pysat) |
| `property_test` | seeded random sampling + boundary values + greedy shrinking | implemented |
| `linear_consistency` | z3 exact rational arithmetic + scipy linprog cross-check | implemented (requires z3) |

## Package integrations
z3-solver, python-sat, numpy/scipy; optional cvc5 for `cross_check: true` on `smt_solve` and `prove`
(installed with the `reasoning` extra). Planned: stormpy (PCTL with rewards, large models), pysmt, CrossHair (symbolic execution of Python), nuXmv/Spot for full LTL.

## Inputs
Formulas are given as text in a small, hand-parsed language (`x + 2*y <= 4 and (b or not c)`,
`a -> b`, `a <-> b`, `ite(c, a, b)`, primed next-state variables `x'`, LTL `G(...)`/`X(...)`, CTL `AG`,
`EF`, `E[p U q]`) or as a JSON AST; nothing is evaluated by
Python `eval`. Variables are declared with types `int`, `real`, `bool`. Finite systems use explicit
`states`, `transitions` and `labels`.

## Output interpretation
`verdict` ∈ {`proved`, `refuted`, `unknown`} (plus solver-specific fields such as the SAT/SMT status);
`evidence_type` ∈ {`formal_proof`, `bounded_check`, `empirical_test`, `numerical`}. BMC finding no
violation up to k returns `unknown` with `bounded_check` evidence; a passing `property_test` is
`empirical_test` evidence only. Counterexamples come as traces/models;
unsat cores and minimal infeasible subsets identify conflicting constraints.

## Assumptions
Integer/real semantics are mathematical (unbounded); no floating-point or bit-vector semantics. DTMC
transition rows must sum to 1 (validated). Solver timeouts yield `unknown`, never a guess.

## Computational complexity
SAT/SMT: NP-hard / undecidable for nonlinear integer arithmetic (timeouts). BMC: k copies of the
transition relation. CTL: O(|φ| · (|S| + |T|)). DTMC: sparse linear solve. Property testing:
O(samples × evaluation).

## Known limitations
No liveness LTL, no IC3/PDR, no bit-vectors or arrays, no parametric/continuous-time Markov models, no MDP rewards or bounded-step MDP queries,
no theorem-prover proof objects (z3's verdict is trusted). SAT answers of UNSAT carry no proof certificate (DRAT).
The default SAT solver (CaDiCaL) cannot be interrupted in-process: hard instances such as pigeon-hole formulas
run until they finish unless the job uses process isolation or an interruptible solver with `time_limit_s`.

## Example use cases
- Prove that a controller invariant is inductive (k-induction).
- Find the minimal conflicting subset of engineering constraints.
- Compute the probability that a reliability Markov chain reaches failure within 100 steps.

```json
{"engine_id": "formal_verification", "algorithm_id": "k_induction",
 "inputs": {"variables": {"x": "int"}, "init": "x == 0",
            "trans": "(x < 5 and x' == x + 1) or (x >= 5 and x' == 0)",
            "property": "x >= 0 and x <= 5", "max_k": 5}}
```

## Validation benchmark
Known-satisfiable/unsatisfiable SMT instances, a counter whose invariant is proven by k-induction and
violated by BMC when the bound is exceeded, CTL formulas on textbook Kripke structures, gambler's-ruin
DTMC reachability against the closed form, MDP Pmax/Pmin against exhaustive enumeration of all
memoryless deterministic schedulers on random MDPs, cvc5/z3 agreement, pigeonhole SAT unsatisfiability, and shrinking of a known
property counterexample to the boundary value.

**External:** `sat_solve` against SATLIB's published labels (`docs/EXTERNAL_VALIDATION.md`): 4,298 instances
(uniform random 3-SAT at 50, 100 and 250 variables, satisfiable and unsatisfiable; AIM, DUBOIS, PHOLE and PRET),
each with CaDiCaL and Glucose. Every answer agrees with the label and every returned model satisfies every clause.
The comparison found that `sat_solve` had no time limit (hole10 takes 44 s with CaDiCaL, 114 s with Glucose) and
that nine SATLIB files do not match their own headers (handled by the reader, recorded in the report).

## Implementation status
**Partial.** 12 algorithms implemented and tested; cvc5 cross-check available. Planned: stormpy adapter, pysmt,
CrossHair, bit-vector theories, full LTL (liveness via Büchi automata), IC3/PDR.
