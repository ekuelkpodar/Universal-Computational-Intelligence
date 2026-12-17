# Engine 19 — Reasoning Engine (`reasoning`)

Symbolic and probabilistic reasoning: propositional/linear-arithmetic entailment and constraint reasoning with z3, Datalog-style forward chaining with proof traces, abduction of minimal explanations, consistency checking with minimal unsat cores and MaxSAT repairs, exact Bayesian network inference (variable elimination), RDFS ontological closure (rdflib + owlrl) and conjectural Horn-rule induction. Every conclusion is labelled formally_derived, probabilistic or conjecture.

## Problem solved

Symbolic and probabilistic reasoning: logical entailment, rule-based inference (Datalog), abductive explanation, constraint solving and optimization, consistency checking with minimal conflicts and repairs, Bayesian-network inference, RDFS ontology reasoning and rule induction from facts.

## Scientific & mathematical foundations

- **Entailment**: `KB |= q` iff `KB AND NOT q` is unsatisfiable (z3 SMT over propositional logic and linear/nonlinear Int/Real arithmetic); proofs via unsat cores; countermodels when not entailed.
- **Datalog**: least-fixpoint semantics computed with semi-naive bottom-up evaluation; range-restricted (safe) rules; derivation trees as explanations.
- **Abduction**: minimal sets of abducible facts that, with the rules, entail the observation (bounded subset search).
- **Consistency**: minimal unsatisfiable subsets (deletion-based MUS) and maximum satisfiable repairs (MaxSAT with z3 Optimize).
- **Bayesian networks**: exact variable elimination (einsum) with min-degree ordering.
- **Ontologies**: RDFS entailment closure (owlrl) over rdflib graphs.
- **Rule induction**: AMIE-style Horn rules with support, standard and PCA confidence.

## Algorithms

| Algorithm id | Backend | Requires | Status |
|---|---|---|---|
| `entailment` | z3 SMT solver (KB |= q iff KB and not q is unsat) | z3 | implemented |
| `forward_chaining` | semi-naive bottom-up Datalog evaluation (pure Python) | — | implemented |
| `abduction` | bounded subset search + Datalog entailment | — | implemented |
| `constraint_reasoning` | z3 Solver / Optimize | z3 | implemented |
| `consistency_check` | z3 (minimal unsat core by deletion; MaxSAT via Optimize soft constraints) | z3 | implemented |
| `bayesian_network_inference` | numpy variable elimination (min-degree order) | — | implemented |
| `ontology_reasoning` | rdflib + owlrl (RDFS semantics closure) | rdflib, owlrl | implemented |
| `rule_induction` | exhaustive Horn-rule search over binary predicates (bodies of length 1-2), AMIE-style metrics | — | implemented |

## Package integrations

z3-solver, rdflib, owlrl, numpy. Optional/planned: clingo (ASP), pgmpy, ProbLog, pySHACL.

Primary packages: z3-solver, rdflib, owlrl, numpy. Optional / not required: clingo, pgmpy, problog, pyshacl.

## Inputs

Formulas in a safe infix logic language (`rain -> wet`, `x + y > 3 and x < 2`) or JSON ASTs — parsed by a dedicated tokenizer/recursive-descent parser, never evaluated; Datalog facts and rules (`anc(X, Y) :- parent(X, Z), anc(Z, Y).`); BN CPTs; RDF triples or Turtle.

Fields without defaults are inputs; fields with defaults are tunable parameters (they may be passed in either
`inputs` or `parameters` of the request). Unknown fields are rejected. The exact JSON schema of each algorithm is
available from the engine metadata endpoint.

## Output interpretation

Verdicts (entailed / contradicted / independent) with proof premises or countermodels, derived facts with derivation trees, explanations ranked by size, models and optima, MUS/MaxSAT repairs, posterior marginals, inferred triples, and induced rules with quality metrics. Every conclusion carries an epistemic label: `formally_derived`, `probabilistic` or `conjecture`.

All results also carry the platform's standard envelope: warnings, assumptions, uncertainty estimates
(`kind`, `source`, `interpretation`), validation checks (passed / warning / failed) and Plotly visualization specs.

## Assumptions

- Closed set of premises: conclusions are relative to the given knowledge base
- Datalog uses least-fixpoint (minimal model) semantics without negation
- Closed-world reasoning only where explicitly stated (Datalog queries); entailment is open-world.

Each algorithm adds its own specific assumptions to the result.

## Computational complexity

- `entailment`: NP-complete (propositional) / decidable QF-LIA,LRA
- `forward_chaining`: polynomial in facts for fixed rule arity
- `abduction`: O(sum_k C(|A|, k) * closure cost)
- `constraint_reasoning`: NP-hard in general
- `consistency_check`: NP-hard
- `bayesian_network_inference`: exponential in induced width
- `ontology_reasoning`: polynomial (RDFS closure)
- `rule_induction`: O(P^2 * facts)

## Known limitations

- The formula language covers propositional logic and linear/nonlinear arithmetic over Int/Real (quantifier-free); full first-order quantifiers are not exposed.
- Datalog has no negation-as-failure or aggregates.
- Ontology reasoning is RDFS entailment (owlrl RDFS semantics), not full OWL 2 DL.
- Rule induction considers bodies of length <= 2 over binary predicates.

## Example use cases

- Checking policy rule consistency
- Explaining an alarm by abduction
- Diagnostic Bayesian network
- Inferring class membership in a small ontology

Example request:

```json
{
  "engine_id": "reasoning",
  "algorithm_id": "entailment",
  "inputs": {
    "knowledge_base": {"r1": "rain -> wet", "f": "rain"},
    "query": "wet"
  },
  "parameters": {},
  "seed": 0
}
```

## Validation benchmark

Socrates syllogism and transitive ancestor closure by forward chaining; modus ponens / linear-arithmetic entailment checks with z3; sprinkler Bayesian network posterior vs enumeration.

`tests/engines/test_reasoning.py` (10 tests): Socrates syllogism and ancestor transitive closure (21 derived facts); unsafe rules rejected; modus ponens entailment with minimal proof premises and countermodels; arithmetic constraints and optimization; MUS and MaxSAT repair; sprinkler BN posterior equals enumeration; RDFS subclass inference; rule induction recovers a planted rule; unsafe/invalid formulas rejected.

## Implementation status

Engine status: **partial**. Implemented algorithms: 8 (table above).

Planned (not implemented):

- answer set programming (clingo adapter; clingo not installed)
- neuro-symbolic interface (schema only, not implemented)
- first-order quantifier support
- stratified negation in Datalog
- OWL 2 RL closure option
- ProbLog / pgmpy adapters
