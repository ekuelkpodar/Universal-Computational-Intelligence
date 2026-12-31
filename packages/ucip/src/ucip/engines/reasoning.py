"""Engine 19 — Reasoning Engine: deductive entailment and constraint reasoning (z3), Datalog-style forward
chaining with derivation traces, abduction, consistency checking with unsat cores, exact Bayesian-network
inference, RDFS ontological closure (rdflib + owlrl) and conjectural rule induction.

Every conclusion carries an ``epistemic_status``: ``formally_derived`` (sound deduction from the given
premises), ``probabilistic`` (a probability under the given model) or ``conjecture`` (abductive or
inductive hypothesis that is not entailed).

Logic formulas use a small safe language parsed here (never ``eval``)::

    p and (q or not r) -> s        x + 2*y <= 10 iff b        a <-> (x > 3)

or a JSON AST: ``{"op": "and", "args": [{"var": "p"}, {"op": "<", "args": [{"var": "x"}, {"const": 3}]}]}``.
"""

from __future__ import annotations

import itertools
import re
from collections import defaultdict
from typing import Any, Literal

import numpy as np
from pydantic import ConfigDict, Field

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError, UnsafeExpressionError
from ucip.core.schemas import ImplementationStatus, Spec

FORMALLY_DERIVED, PROBABILISTIC, CONJECTURE = "formally_derived", "probabilistic", "conjecture"
# the solver gave no answer (timeout, resource limit or undecidable fragment): nothing was derived
UNDECIDED = "undecided"


def _undecided(out: dict[str, Any], solver: Any) -> Out:
    """An honest "no answer": verdict unknown, the solver's stated reason, and a failed ``decided`` check."""
    out.update({"verdict": "unknown", "epistemic_status": UNDECIDED, "reason_unknown": solver.reason_unknown(),
                "note": "solver returned unknown (timeout or undecidable fragment); no conclusion is drawn"})
    o = Out(out)
    o.check("decided", False, out["reason_unknown"], severity="warning")
    o.warnings.append(f"undecided: {out['reason_unknown']}; raise timeout_ms or simplify the formulas")
    return o

# --------------------------------------------------------------------------- safe logic language

_TOKEN = re.compile(r"\s*(<->|<=>|->|=>|<=|>=|==|!=|&&|\|\||[()+\-*/<>=!&|~,]|\d+\.\d*(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?|"
                    r"[A-Za-z_][A-Za-z0-9_]*)")
_KW = {"and": "and", "&": "and", "&&": "and", "or": "or", "|": "or", "||": "or", "not": "not", "!": "not", "~": "not",
       "implies": "implies", "->": "implies", "=>": "implies", "iff": "iff", "<->": "iff", "<=>": "iff", "xor": "xor"}
MAX_FORMULA_LEN, MAX_FORMULA_NODES, MAX_DEPTH = 5000, 3000, 150


def tokenize(text: str) -> list[str]:
    if not isinstance(text, str) or len(text) > MAX_FORMULA_LEN:
        raise UnsafeExpressionError(f"formula must be a string of at most {MAX_FORMULA_LEN} characters")
    pos, toks = 0, []
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise UnsafeExpressionError(f"unexpected character at position {pos}: {text[pos:pos + 10]!r}")
        toks.append(m.group(1))
        pos = m.end()
    return toks


class _Parser:
    def __init__(self, text: str):
        self.t = tokenize(text)
        self.i = 0
        self.nodes = 0
        self.depth = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def node(self, *a):
        self.nodes += 1
        if self.nodes > MAX_FORMULA_NODES:
            raise UnsafeExpressionError("formula too complex")
        return a

    def kw(self):
        tok = self.peek()
        return _KW.get(tok.lower() if tok and tok.isalpha() else tok) if tok else None

    def parse(self):
        if not self.t:
            raise UnsafeExpressionError("empty formula")
        r = self.iff()
        if self.peek() is not None:
            raise UnsafeExpressionError(f"unexpected token {self.peek()!r}")
        return r

    def iff(self):
        left = self.implies()
        while self.kw() == "iff":
            self.take()
            left = self.node("iff", left, self.implies())
        return left

    def implies(self):
        left = self.disj()
        if self.kw() == "implies":
            self.take()
            return self.node("implies", left, self.implies())
        return left

    def disj(self):
        left = self.conj()
        while self.kw() in ("or", "xor"):
            op = self.kw()
            self.take()
            left = self.node(op, left, self.conj())
        return left

    def conj(self):
        left = self.neg()
        while self.kw() == "and":
            self.take()
            left = self.node("and", left, self.neg())
        return left

    def neg(self):
        if self.kw() == "not":
            self.take()
            self.depth += 1
            if self.depth > MAX_DEPTH:
                raise UnsafeExpressionError("formula nested too deeply")
            r = self.node("not", self.neg())
            self.depth -= 1
            return r
        return self.cmp()

    def cmp(self):
        left = self.add()
        tok = self.peek()
        if tok in ("<", "<=", ">", ">=", "==", "!=", "="):
            self.take()
            return self.node("==" if tok == "=" else tok, left, self.add())
        return left

    def add(self):
        left = self.mul()
        while self.peek() in ("+", "-"):
            op = self.take()
            left = self.node(op, left, self.mul())
        return left

    def mul(self):
        left = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()
            left = self.node(op, left, self.unary())
        return left

    def unary(self):
        if self.peek() == "-":
            self.take()
            return self.node("neg", self.unary())
        return self.atom()

    def atom(self):
        tok = self.take()
        if tok is None:
            raise UnsafeExpressionError("unexpected end of formula")
        if tok == "(":
            self.depth += 1
            if self.depth > MAX_DEPTH:
                raise UnsafeExpressionError("formula nested too deeply")
            r = self.iff()
            if self.take() != ")":
                raise UnsafeExpressionError("missing ')'")
            self.depth -= 1
            return r
        if re.fullmatch(r"\d.*", tok):
            return self.node("const", float(tok) if any(c in tok for c in ".eE") else int(tok))
        if tok.lower() in ("true", "false"):
            return self.node("const", tok.lower() == "true")
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok) and tok.lower() not in _KW:
            if tok.startswith("_") or len(tok) > 64:
                raise UnsafeExpressionError(f"invalid identifier {tok!r}")
            return self.node("var", tok)
        raise UnsafeExpressionError(f"unexpected token {tok!r}")


_OPS = {"and", "or", "xor", "not", "implies", "iff", "<", "<=", ">", ">=", "==", "!=", "+", "-", "*", "/", "neg"}


def parse_formula(f: str | dict[str, Any]) -> tuple:
    """Parse infix text or a JSON AST into a tuple AST."""
    if isinstance(f, str):
        return _Parser(f).parse()
    count = [0]

    def conv(d, depth=0):
        count[0] += 1
        if count[0] > MAX_FORMULA_NODES or depth > MAX_DEPTH:
            raise UnsafeExpressionError("formula AST too large")
        if not isinstance(d, dict):
            raise UnsafeExpressionError("AST nodes must be objects")
        if "var" in d:
            v = d["var"]
            if not isinstance(v, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", v):
                raise UnsafeExpressionError(f"invalid variable {v!r}")
            return ("var", v)
        if "const" in d:
            c = d["const"]
            if not isinstance(c, (bool, int, float)):
                raise UnsafeExpressionError("constants must be numbers or booleans")
            return ("const", c)
        op, args = d.get("op"), d.get("args", [])
        if op not in _OPS or not isinstance(args, list):
            raise UnsafeExpressionError(f"unknown operator {op!r}")
        args = [conv(a, depth + 1) for a in args]
        if op in ("not", "neg"):
            if len(args) != 1:
                raise UnsafeExpressionError(f"'{op}' takes one argument")
            return (op, args[0])
        if op in ("and", "or", "+", "*") and len(args) >= 2:
            r = args[0]
            for a in args[1:]:
                r = (op, r, a)
            return r
        if len(args) != 2:
            raise UnsafeExpressionError(f"'{op}' takes two arguments")
        return (op, *args)

    return conv(f)


def ast_vars(ast: tuple, acc: set | None = None) -> set:
    acc = set() if acc is None else acc
    if ast[0] == "var":
        acc.add(ast[1])
    elif ast[0] != "const":
        for a in ast[1:]:
            ast_vars(a, acc)
    return acc


def to_z3(ast: tuple, env: dict[str, Any]):
    import z3

    op = ast[0]
    if op == "var":
        return env[ast[1]]
    if op == "const":
        v = ast[1]
        return z3.BoolVal(v) if isinstance(v, bool) else (z3.IntVal(v) if isinstance(v, int) else z3.RealVal(str(v)))
    a = [to_z3(x, env) for x in ast[1:]]
    try:
        if op == "and":
            return z3.And(*a)
        if op == "or":
            return z3.Or(*a)
        if op == "xor":
            return z3.Xor(*a)
        if op == "not":
            return z3.Not(a[0])
        if op == "implies":
            return z3.Implies(*a)
        if op == "iff":
            return a[0] == a[1]
        if op == "neg":
            return -a[0]
        return {"<": lambda x, y: x < y, "<=": lambda x, y: x <= y, ">": lambda x, y: x > y, ">=": lambda x, y: x >= y,
                "==": lambda x, y: x == y, "!=": lambda x, y: x != y, "+": lambda x, y: x + y, "-": lambda x, y: x - y,
                "*": lambda x, y: x * y, "/": lambda x, y: x / y}[op](*a)
    except (z3.Z3Exception, TypeError) as exc:
        raise InputValidationError(f"type error in formula near '{op}': {exc}") from None


def _env(asts: list[tuple], types: dict[str, str]):
    import z3

    names = set()
    for a in asts:
        ast_vars(a, names)
    env = {}
    for n in sorted(names):
        t = types.get(n, "bool")
        env[n] = {"bool": z3.Bool, "int": z3.Int, "real": z3.Real}[t](n) if t in ("bool", "int", "real") else None
        if env[n] is None:
            raise InputValidationError(f"unknown type {t!r} for {n}; use bool|int|real")
    return env


def _model_dict(m, env) -> dict[str, Any]:
    import z3

    out = {}
    for n, v in env.items():
        val = m.eval(v, model_completion=True)
        if z3.is_true(val) or z3.is_false(val):
            out[n] = bool(z3.is_true(val))
        elif z3.is_int_value(val):
            out[n] = val.as_long()
        elif z3.is_rational_value(val):
            out[n] = float(val.numerator_as_long()) / float(val.denominator_as_long())
        else:
            out[n] = str(val)
    return out


def _min_core(solver_factory, labelled: dict[str, Any], base: list | None = None) -> list[str]:
    """Deletion-based minimal unsatisfiable subset over the labelled formulas."""
    import z3

    core = list(labelled)
    i = 0
    while i < len(core):
        trial = core[:i] + core[i + 1:]
        s = solver_factory()
        for b in base or []:
            s.add(b)
        for k in trial:
            s.add(labelled[k])
        if s.check() == z3.unsat:
            core = trial
        else:
            i += 1
    return core


# --------------------------------------------------------------------------- Datalog

_ATOM = re.compile(r"\s*([a-z][A-Za-z0-9_]*)\s*\(([^()]*)\)\s*")
Atom = tuple  # (pred, arg1, ...)


def _term(t: str) -> str | float:
    t = t.strip()
    if not t:
        raise InputValidationError("empty term")
    if re.fullmatch(r"[A-Z_][A-Za-z0-9_]*", t):
        return "?" + t  # variable
    if re.fullmatch(r"-?\d+(\.\d+)?", t):
        return t
    if re.fullmatch(r'"[^"?]{0,200}"', t):
        return t[1:-1]
    if re.fullmatch(r"[a-z][A-Za-z0-9_\-]{0,200}", t):
        return t
    raise InputValidationError(f"invalid term {t!r}")


def parse_atom(text: str) -> Atom:
    text = text.strip()
    if re.fullmatch(r"[a-z][A-Za-z0-9_]*", text):
        return (text,)
    m = _ATOM.fullmatch(text)
    if not m:
        raise InputValidationError(f"invalid atom {text!r}; expected pred(arg, ...)")
    args = [a for a in m.group(2).split(",")] if m.group(2).strip() else []
    return (m.group(1), *(_term(a) for a in args))


def _split_body(body: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return parts


def parse_rule(text: str) -> tuple[Atom, list]:
    text = text.strip().rstrip(".")
    if len(text) > 2000:
        raise InputValidationError("rule too long")
    if ":-" not in text:
        return parse_atom(text), []
    head, body = text.split(":-", 1)
    lits = []
    for b in _split_body(body):
        b = b.strip()
        m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*|\"[^\"]*\"|-?\d+(?:\.\d+)?)\s*(!=|==)\s*([A-Za-z_][A-Za-z0-9_]*|\"[^\"]*\"|-?\d+(?:\.\d+)?)", b)
        if m:
            lits.append(("__cmp", m.group(2), _term(m.group(1)), _term(m.group(3))))
        else:
            lits.append(parse_atom(b))
    h = parse_atom(head)
    pos_vars = {t for a in lits if a[0] != "__cmp" for t in a[1:] if isinstance(t, str) and t.startswith("?")}
    bad = [t for t in h[1:] if isinstance(t, str) and t.startswith("?") and t not in pos_vars]
    bad += [t for a in lits if a[0] == "__cmp" for t in a[2:] if isinstance(t, str) and t.startswith("?") and t not in pos_vars]
    if bad:
        raise InputValidationError(f"unsafe rule (variables {sorted(set(bad))} not bound by a body atom): {text}")
    return h, lits


def fmt_atom(a: Atom) -> str:
    return a[0] if len(a) == 1 else f"{a[0]}({', '.join(str(x)[1:] if str(x).startswith('?') else str(x) for x in a[1:])})"


def forward_chain(facts: set, rules: list, max_iterations: int = 1000, max_facts: int = 200_000, ctx=None):
    """Semi-naive bottom-up evaluation. Returns (closure, derivations, iterations, converged)."""
    by_pred: dict[str, set] = defaultdict(set)
    for f in facts:
        by_pred[f[0]].add(f)
    known = set(facts)
    deriv: dict[Atom, tuple[int, list[Atom]]] = {}
    delta = set(facts)

    def match(pattern, fact, b):
        if len(pattern) != len(fact):
            return None
        b = dict(b)
        for p_, f_ in zip(pattern[1:], fact[1:], strict=True):
            if isinstance(p_, str) and p_.startswith("?"):
                if p_ in b and b[p_] != f_:
                    return None
                b[p_] = f_
            elif p_ != f_:
                return None
        return b

    def solve(body, i, b, used, need_delta, have_delta):
        if i == len(body):
            if not need_delta or have_delta:
                yield b, used
            return
        lit = body[i]
        if lit[0] == "__cmp":
            x = b.get(lit[2], lit[2]) if isinstance(lit[2], str) else lit[2]
            y = b.get(lit[3], lit[3]) if isinstance(lit[3], str) else lit[3]
            if (x == y) == (lit[1] == "=="):
                yield from solve(body, i + 1, b, used, need_delta, have_delta)
            return
        for f in list(by_pred.get(lit[0], ())):
            nb = match(lit, f, b)
            if nb is not None:
                yield from solve(body, i + 1, nb, [*used, f], need_delta, have_delta or f in delta)

    it, converged = 0, False
    for it in range(1, max_iterations + 1):  # noqa: B007
        if ctx is not None:
            ctx.check_cancelled()
        new = set()
        for ri, (head, body) in enumerate(rules):
            if not body:
                continue
            for b, used in solve(body, 0, {}, [], it > 1, False):
                h = (head[0], *(b.get(t, t) if isinstance(t, str) else t for t in head[1:]))
                if h not in known and h not in new:
                    new.add(h)
                    deriv[h] = (ri, used)
        if not new:
            converged = True
            break
        for f in new:
            by_pred[f[0]].add(f)
        known |= new
        delta = new
        if len(known) > max_facts:
            raise InputValidationError(f"fact limit {max_facts} exceeded; the program may not terminate in budget")
    return known, deriv, it, converged


def explain(fact: Atom, deriv, rules_txt: list[str], depth: int = 0, max_depth: int = 25) -> dict[str, Any]:
    if fact not in deriv:
        return {"fact": fmt_atom(fact), "by": "given"}
    if depth > max_depth:
        return {"fact": fmt_atom(fact), "by": "...(truncated)"}
    ri, used = deriv[fact]
    return {"fact": fmt_atom(fact), "by": f"rule {ri}: {rules_txt[ri]}",
            "premises": [explain(u, deriv, rules_txt, depth + 1, max_depth) for u in used]}


# --------------------------------------------------------------------------- inputs

Formula = str | dict[str, Any]


class EntailInputs(Inputs):
    knowledge_base: dict[str, Formula] | list[Formula] = Field(..., description="premises (named or list)")
    query: Formula
    types: dict[str, Literal["bool", "int", "real"]] = Field({}, description="variable types (default bool)")
    timeout_ms: int = Field(10_000, ge=100, le=600_000)


class DatalogInputs(Inputs):
    facts: list[str] = Field(..., max_length=200_000, description="ground atoms, e.g. 'parent(alice, bob)'")
    rules: list[str] = Field(..., max_length=5000, description="Horn rules, e.g. 'anc(X,Y) :- parent(X,Z), anc(Z,Y).'")
    queries: list[str] = Field([], max_length=100, description="atoms with variables, e.g. 'anc(alice, Y)'")
    max_iterations: int = Field(1000, ge=1, le=100_000)
    max_facts: int = Field(200_000, ge=10, le=2_000_000)
    explain_limit: int = Field(20, ge=0, le=1000)


class AbductionInputs(Inputs):
    rules: list[str] = Field(..., max_length=5000)
    facts: list[str] = Field([], max_length=100_000)
    abducibles: list[str] = Field(..., min_length=1, max_length=40, description="ground atoms that may be assumed")
    observations: list[str] = Field(..., min_length=1, max_length=100)
    constraints: list[list[str]] = Field([], description="integrity constraints: sets of atoms that cannot all hold")
    max_size: int = Field(3, ge=1, le=6)
    max_explanations: int = Field(50, ge=1, le=1000)


class ConstraintInputs(Inputs):
    constraints: dict[str, Formula] | list[Formula] = Field(..., min_length=1)
    types: dict[str, Literal["bool", "int", "real"]] = {}
    objective: Formula | None = None
    sense: Literal["minimize", "maximize"] = "minimize"
    enumerate_solutions: int = Field(0, ge=0, le=1000, description="enumerate up to N distinct models (no objective)")
    timeout_ms: int = Field(10_000, ge=100, le=600_000)


class ConsistencyInputs(Inputs):
    statements: dict[str, Formula] = Field(..., min_length=1, max_length=2000)
    background: list[Formula] = Field([], description="hard constraints that are assumed true")
    types: dict[str, Literal["bool", "int", "real"]] = {}
    timeout_ms: int = Field(10_000, ge=100, le=600_000)


class BNVariable(Spec):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(..., max_length=64)
    states: list[str] = Field(..., min_length=2, max_length=50)
    parents: list[str] = Field([], max_length=10)
    cpt: list[Any] = Field(..., description="nested list shaped (*parent cardinalities, own cardinality)")


class BNInputs(Inputs):
    variables: list[BNVariable] = Field(..., min_length=1, max_length=200)
    query: list[str] = Field(..., min_length=1, max_length=5)
    evidence: dict[str, str] = {}


class OntologyInputs(Inputs):
    triples: list[tuple[str, str, str]] = Field([], max_length=200_000, description="[s, p, o] with prefixed names")
    turtle: str | None = Field(None, max_length=2_000_000, description="RDF in Turtle syntax")
    prefixes: dict[str, str] = Field({}, description="prefix -> namespace IRI")
    queries: list[tuple[str, str, str]] = Field([], description="ask whether [s, p, o] is entailed")
    instances_of: list[str] = Field([], description="classes whose (inferred) instances are listed")
    max_inferred_listed: int = Field(500, ge=0, le=100_000)


class InductionInputs(Inputs):
    facts: list[str] = Field(..., min_length=1, max_length=100_000, description="ground binary atoms p(a, b)")
    target: str = Field(..., description="target binary predicate")
    min_support: int = Field(2, ge=1)
    min_confidence: float = Field(0.5, ge=0, le=1)
    max_rules: int = Field(20, ge=1, le=500)


# --------------------------------------------------------------------------- engine


class ReasoningEngine(Engine):
    id = "reasoning"
    number = 19
    name = "Reasoning Engine"
    description = ("Symbolic and probabilistic reasoning: propositional/linear-arithmetic entailment and constraint "
                   "reasoning with z3, Datalog-style forward chaining with proof traces, abduction of minimal "
                   "explanations, consistency checking with minimal unsat cores and MaxSAT repairs, exact Bayesian "
                   "network inference (variable elimination), RDFS ontological closure (rdflib + owlrl) and "
                   "conjectural Horn-rule induction. Every conclusion is labelled formally_derived, probabilistic or "
                   "conjecture.")
    subsystem = "inference-and-reasoning"
    domains = ["knowledge-representation", "law-and-policy", "biomedicine", "engineering", "science", "verification"]
    primary_packages = ["z3-solver", "rdflib", "owlrl", "numpy"]
    optional_packages = ["clingo", "pgmpy", "problog", "pyshacl"]
    data_modalities = ["logic-formulas", "rules", "knowledge-graphs", "probability-tables"]
    assumptions = ["Closed set of premises: conclusions are relative to the given knowledge base",
                   "Datalog uses least-fixpoint (minimal model) semantics without negation"]
    limitations = ["The formula language covers propositional logic and linear/nonlinear arithmetic over Int/Real "
                   "(quantifier-free); full first-order quantifiers are not exposed.",
                   "Datalog has no negation-as-failure or aggregates.",
                   "Ontology reasoning is RDFS entailment (owlrl RDFS semantics), not full OWL 2 DL.",
                   "Rule induction considers bodies of length <= 2 over binary predicates."]
    planned = ["answer set programming (clingo adapter; clingo not installed)", "neuro-symbolic interface "
               "(schema only, not implemented)", "first-order quantifier support", "stratified negation in Datalog",
               "OWL 2 RL closure option", "ProbLog / pgmpy adapters"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("Socrates syllogism and transitive ancestor closure by forward chaining; modus ponens / "
                 "linear-arithmetic entailment checks with z3; sprinkler Bayesian network posterior vs enumeration.")

    def _formulas(self, kb) -> dict[str, tuple]:
        items = kb.items() if isinstance(kb, dict) else ((f"s{i}", f) for i, f in enumerate(kb))
        return {k: parse_formula(f) for k, f in items}

    # ------------------------------------------------------------------ entailment
    @algorithm("entailment", inputs=EntailInputs, capabilities=["deductive_reasoning", "entailment", "explanation"],
               backend="z3 SMT solver (KB |= q iff KB and not q is unsat)", requires=["z3"],
               complexity="NP-complete (propositional) / decidable QF-LIA,LRA",
               assumptions=["Classical two-valued logic", "Premises are taken as true"])
    def entailment(self, p: EntailInputs, ctx) -> Out:
        """Decide whether the knowledge base entails, contradicts or is independent of a query."""
        import z3

        kb = self._formulas(p.knowledge_base)
        q = parse_formula(p.query)
        env = _env([*kb.values(), q], p.types)
        zk = {k: to_z3(a, env) for k, a in kb.items()}
        zq = to_z3(q, env)
        for k, v in [*zk.items(), ("query", zq)]:
            if not z3.is_bool(v):
                raise InputValidationError(f"formula '{k}' is not boolean")

        def solver():
            s = z3.Solver()
            s.set("timeout", p.timeout_ms)
            return s

        s = solver()
        s.add(*zk.values())
        kb_sat = s.check()
        # KB consistency undecided: KB ∧ ¬q unsat still proves KB ⊨ q (an inconsistent KB entails everything anyway)
        res: dict[str, Any] = {"kb_consistent": None if kb_sat == z3.unknown else kb_sat == z3.sat}
        if kb_sat == z3.unsat:
            core = _min_core(solver, zk)
            res.update({"verdict": "kb_inconsistent", "inconsistent_core": core, "epistemic_status": FORMALLY_DERIVED,
                        "note": "An inconsistent KB entails every formula (ex falso); repair it first."})
            return Out(res)
        s1 = solver()
        s1.add(*zk.values(), z3.Not(zq))
        r1 = s1.check()
        s2 = solver()
        s2.add(*zk.values(), zq)
        r2 = s2.check()
        # a proof from either side stands even when the other check is undecided
        if r1 != z3.unsat and r2 != z3.unsat and (z3.unknown in (r1, r2) or kb_sat == z3.unknown):
            return _undecided({**res, "entailed": None, "negation_entailed": None},
                              s1 if r1 == z3.unknown else s2 if r2 == z3.unknown else s)
        if r1 == z3.unsat:
            core = _min_core(solver, zk, [z3.Not(zq)])
            res.update({"verdict": "entailed", "entailed": True, "epistemic_status": FORMALLY_DERIVED,
                        "proof_premises": core, "explanation": f"KB ∧ ¬query is unsatisfiable; premises {core} suffice."})
        elif r2 == z3.unsat:
            core = _min_core(solver, zk, [zq])
            res.update({"verdict": "contradicted", "entailed": False, "negation_entailed": True,
                        "epistemic_status": FORMALLY_DERIVED, "proof_premises": core})
        else:
            res.update({"verdict": "independent", "entailed": False, "negation_entailed": False,
                        "epistemic_status": FORMALLY_DERIVED,
                        "countermodel": _model_dict(s1.model(), env), "supporting_model": _model_dict(s2.model(), env),
                        "explanation": "Both the query and its negation are consistent with the KB."})
        return Out(res)

    # ------------------------------------------------------------------ forward chaining
    @algorithm("forward_chaining", inputs=DatalogInputs, capabilities=["rule_based_inference", "forward_chaining",
               "datalog", "explanation"], backend="semi-naive bottom-up Datalog evaluation (pure Python)",
               complexity="polynomial in facts for fixed rule arity",
               assumptions=["Horn rules without negation; least-model semantics", "Range-restricted (safe) rules"])
    def forward_chaining(self, p: DatalogInputs, ctx) -> Out:
        """Compute the deductive closure of facts under Horn rules, with derivation traces."""
        facts = set()
        for f in p.facts:
            a = parse_atom(f.rstrip(". "))
            if any(isinstance(t, str) and t.startswith("?") for t in a[1:]):
                raise InputValidationError(f"fact {f!r} contains variables")
            facts.add(a)
        rules = [parse_rule(r) for r in p.rules]
        closure, deriv, iters, conv = forward_chain(facts, rules, p.max_iterations, p.max_facts, ctx)
        derived = sorted((closure - facts), key=fmt_atom)
        answers = {}
        for qtxt in p.queries:
            q = parse_atom(qtxt)
            hits = []
            for f in closure:
                if f[0] == q[0] and len(f) == len(q):
                    b, ok = {}, True
                    for a_, f_ in zip(q[1:], f[1:], strict=True):
                        if isinstance(a_, str) and a_.startswith("?"):
                            if b.setdefault(a_, f_) != f_:
                                ok = False
                                break
                        elif a_ != f_:
                            ok = False
                            break
                    if ok:
                        hits.append(f)
            answers[qtxt] = [{"fact": fmt_atom(h), "epistemic_status": FORMALLY_DERIVED,
                              "derivation": explain(h, deriv, p.rules) if i < p.explain_limit else None}
                             for i, h in enumerate(sorted(hits, key=fmt_atom))]
        out = Out({"n_given": len(facts), "n_derived": len(derived), "derived_facts": [fmt_atom(d) for d in derived[:100_000]],
                   "iterations": iters, "fixpoint_reached": conv, "answers": answers,
                   "epistemic_status": FORMALLY_DERIVED,
                   "semantics": "least Herbrand model of the Horn program (sound and complete for positive Datalog)"})
        out.check("fixpoint_reached", conv, iters)
        return out

    # ------------------------------------------------------------------ abduction
    @algorithm("abduction", inputs=AbductionInputs, capabilities=["abductive_reasoning", "explanation_generation"],
               backend="bounded subset search + Datalog entailment", complexity="O(sum_k C(|A|, k) * closure cost)",
               assumptions=["Explanations are sets of abducible atoms that, with the KB, entail all observations and "
                            "violate no integrity constraint", "Minimality = no proper subset is an explanation"])
    def abduction(self, p: AbductionInputs, ctx) -> Out:
        """Find subset-minimal sets of abducibles explaining the observations (CONJECTURES, not facts)."""
        rules = [parse_rule(r) for r in p.rules]
        base = {parse_atom(f.rstrip(". ")) for f in p.facts}
        abd = [parse_atom(a) for a in p.abducibles]
        obs = [parse_atom(o) for o in p.observations]
        ics = [[parse_atom(a) for a in c] for c in p.constraints]
        found: list[tuple] = []
        checked = 0
        for k in range(0, p.max_size + 1):
            for H in itertools.combinations(abd, k):
                ctx.check_cancelled()
                if any(set(f) <= set(H) for f in found):
                    continue
                checked += 1
                closure, deriv, _, _ = forward_chain(base | set(H), rules, ctx=ctx)
                if all(o in closure for o in obs) and not any(all(a in closure for a in c) for c in ics):
                    found.append(H)
                    if len(found) >= p.max_explanations:
                        break
            if len(found) >= p.max_explanations:
                break
        expl = []
        for H in found:
            closure, deriv, _, _ = forward_chain(base | set(H), rules)
            expl.append({"hypotheses": [fmt_atom(a) for a in H], "size": len(H), "epistemic_status": CONJECTURE,
                         "proofs": [explain(o, deriv, p.rules) for o in obs]})
        out = Out({"explanations": expl, "n_explanations": len(expl), "candidates_checked": checked,
                   "already_entailed": len(found) == 1 and len(found[0]) == 0,
                   "epistemic_status": CONJECTURE,
                   "note": "Abductive explanations are hypotheses that would account for the observations; "
                           "they are not derived truths. Prefer smaller explanations (Occam) only as a heuristic."})
        if not expl:
            out.warnings.append(f"No explanation with at most {p.max_size} abducibles.")
        return out

    # ------------------------------------------------------------------ constraint reasoning
    @algorithm("constraint_reasoning", inputs=ConstraintInputs, capabilities=["constraint_reasoning", "satisfiability",
               "optimization_modulo_theories"], backend="z3 Solver / Optimize", requires=["z3"],
               complexity="NP-hard in general", assumptions=["Quantifier-free constraints over Bool/Int/Real"])
    def constraint_reasoning(self, p: ConstraintInputs, ctx) -> Out:
        """Satisfiability, optimal models (z3 Optimize) and bounded model enumeration."""
        import z3

        cons = self._formulas(p.constraints)
        obj = parse_formula(p.objective) if p.objective is not None else None
        env = _env([*cons.values(), *([obj] if obj else [])], p.types)
        zc = {k: to_z3(a, env) for k, a in cons.items()}
        out: dict[str, Any] = {}
        if obj is not None:
            o = z3.Optimize()
            o.set("timeout", p.timeout_ms)
            o.add(*zc.values())
            zo = to_z3(obj, env)
            h = o.minimize(zo) if p.sense == "minimize" else o.maximize(zo)
            used = o
            r = o.check()
            out["status"] = str(r)
            if r == z3.sat:
                out["model"] = _model_dict(o.model(), env)
                val = o.lower(h) if p.sense == "minimize" else o.upper(h)
                out["objective"] = str(val)
                try:
                    out["objective_value"] = float(val.as_fraction()) if z3.is_rational_value(val) else int(str(val))
                except (ValueError, AttributeError):
                    out["objective_value"] = None
        else:
            s = z3.Solver()
            s.set("timeout", p.timeout_ms)
            s.add(*zc.values())
            used = s
            r = s.check()
            out["status"] = str(r)
            if r == z3.sat:
                out["model"] = _model_dict(s.model(), env)
                if p.enumerate_solutions:
                    models = []
                    last = z3.sat
                    while len(models) < p.enumerate_solutions and (last := s.check()) == z3.sat:
                        ctx.check_cancelled()
                        m = s.model()
                        models.append(_model_dict(m, env))
                        s.add(z3.Or([v != m.eval(v, model_completion=True) for v in env.values()]))
                    out["models"] = models
                    # complete only if the solver proved no further model exists (unsat), not if it gave up
                    out["enumeration_complete"] = len(models) < p.enumerate_solutions and last == z3.unsat
                    if last == z3.unknown:
                        out["enumeration_stopped"] = f"solver returned unknown: {s.reason_unknown()}"
            elif r == z3.unsat:
                out["unsat_core"] = _min_core(lambda: z3.Solver(), zc)
        if out["status"] == "unknown":
            out["note"] = "solver returned unknown (timeout or undecidable fragment)"
            out["reason_unknown"] = used.reason_unknown()
        out["epistemic_status"] = FORMALLY_DERIVED if out["status"] in ("sat", "unsat") else UNDECIDED
        o_ = Out(out)
        o_.check("decided", out["status"] in ("sat", "unsat"), out["status"], severity="warning")
        return o_

    # ------------------------------------------------------------------ consistency
    @algorithm("consistency_check", inputs=ConsistencyInputs, capabilities=["knowledge_consistency", "unsat_core",
               "maxsat_repair", "explanation"], backend="z3 (minimal unsat core by deletion; MaxSAT via Optimize soft "
               "constraints)", requires=["z3"], complexity="NP-hard",
               assumptions=["Each statement is weighted equally when computing a minimum repair"])
    def consistency_check(self, p: ConsistencyInputs, ctx) -> Out:
        """Check a set of statements for consistency; explain conflicts and propose a minimum repair."""
        import z3

        st = self._formulas(p.statements)
        bg = [parse_formula(b) for b in p.background]
        env = _env([*st.values(), *bg], p.types)
        zs = {k: to_z3(a, env) for k, a in st.items()}
        zb = [to_z3(b, env) for b in bg]

        def solver():
            s = z3.Solver()
            s.set("timeout", p.timeout_ms)
            return s

        s = solver()
        s.add(*zb, *zs.values())
        r = s.check()
        if r == z3.unknown:
            return _undecided({"consistent": None}, s)
        out: dict[str, Any] = {"consistent": r == z3.sat, "epistemic_status": FORMALLY_DERIVED}
        if r == z3.sat:
            out["witness_model"] = _model_dict(s.model(), env)
        else:
            sb = solver()
            sb.add(*zb)
            if sb.check() == z3.unsat:
                out.update({"background_inconsistent": True, "minimal_conflict": []})
                return Out(out)
            core = _min_core(solver, zs, zb)
            o = z3.Optimize()
            o.add(*zb)
            for _k, f in zs.items():
                o.add_soft(f, 1, id="soft")
            o.check()
            m = o.model()
            dropped = [k for k, f in zs.items() if not z3.is_true(m.eval(f, model_completion=True))]
            out.update({"minimal_conflict": core, "conflict_explanation": f"statements {core} cannot all be true together "
                        f"(removing any one of them restores consistency of this subset)",
                        "minimum_repair_drop": dropped, "repaired_model": _model_dict(m, env)})
        o_ = Out(out)
        o_.check("consistent", out["consistent"], out.get("minimal_conflict"), severity="warning")
        return o_

    # ------------------------------------------------------------------ Bayesian network
    @algorithm("bayesian_network_inference", inputs=BNInputs, capabilities=["probabilistic_reasoning",
               "bayesian_networks", "variable_elimination"], backend="numpy variable elimination (min-degree order)",
               complexity="exponential in induced width",
               assumptions=["Discrete variables", "Given CPTs are the true conditional distributions",
                            "Network is a DAG"])
    def bayesian_network_inference(self, p: BNInputs, ctx) -> Out:
        """Exact posterior P(query | evidence) in a discrete Bayesian network."""
        import networkx as nx

        V = {v.name: v for v in p.variables}
        if len(V) != len(p.variables):
            raise InputValidationError("duplicate variable names")
        G = nx.DiGraph()
        G.add_nodes_from(V)
        for v in p.variables:
            for pa in v.parents:
                if pa not in V:
                    raise InputValidationError(f"unknown parent {pa} of {v.name}")
                G.add_edge(pa, v.name)
        if not nx.is_directed_acyclic_graph(G):
            raise InputValidationError("Bayesian network must be acyclic")
        factors = []
        for v in p.variables:
            shape = tuple(len(V[pa].states) for pa in v.parents) + (len(v.states),)
            t = np.asarray(v.cpt, dtype=float)
            if t.shape != shape:
                raise InputValidationError(f"CPT of {v.name} has shape {t.shape}, expected {shape}")
            if np.any(t < 0) or not np.allclose(t.sum(-1), 1, atol=1e-6):
                raise InputValidationError(f"CPT rows of {v.name} must be distributions")
            factors.append(([*v.parents, v.name], t))
        for q in p.query:
            if q not in V:
                raise InputValidationError(f"unknown query variable {q}")
            if q in p.evidence:
                raise InputValidationError(f"query variable {q} is also evidence")
        # reduce by evidence
        red = []
        for vars_, t in factors:
            for e, sv in p.evidence.items():
                if e not in V or sv not in V[e].states:
                    raise InputValidationError(f"invalid evidence {e}={sv}")
                if e in vars_:
                    ax = vars_.index(e)
                    t = np.take(t, V[e].states.index(sv), axis=ax)
                    vars_ = vars_[:ax] + vars_[ax + 1:]
            red.append((vars_, t))
        letters = {n: chr(ord("a") + i) if i < 26 else chr(ord("A") + i - 26) for i, n in enumerate(V)}
        if len(V) > 52:
            raise InputValidationError("at most 52 variables")

        def product(fs, keep):
            allv = list(dict.fromkeys(v for f in fs for v in f[0]))
            spec = ",".join("".join(letters[v] for v in f[0]) for f in fs) + "->" + "".join(letters[v] for v in keep)
            return keep, np.einsum(spec, *[f[1] for f in fs]) if fs else np.array(1.0), allv

        elim = [v for v in V if v not in p.query and v not in p.evidence]
        fs = red
        order = []
        while elim:
            ctx.check_cancelled()
            deg = {v: len({u for f in fs if v in f[0] for u in f[0]}) for v in elim}
            v = min(elim, key=lambda x: deg[x])
            order.append(v)
            elim.remove(v)
            inv = [f for f in fs if v in f[0]]
            rest = [f for f in fs if v not in f[0]]
            allv = list(dict.fromkeys(u for f in inv for u in f[0]))
            keep = [u for u in allv if u != v]
            if len(keep) > 20:
                raise InputValidationError("induced width too large for exact inference")
            k, t, _ = product(inv, keep)
            fs = [*rest, (k, t)]
        k, t, _ = product(fs, list(p.query))
        z = float(t.sum())
        if z <= 0:
            raise InputValidationError("evidence has probability zero")
        post = t / z
        res: dict[str, Any] = {"query": p.query, "evidence": p.evidence, "probability_of_evidence": z,
                               "elimination_order": order, "epistemic_status": PROBABILISTIC}
        if len(p.query) == 1:
            q = p.query[0]
            res["posterior"] = dict(zip(V[q].states, post.tolist(), strict=True))
        else:
            res["joint_posterior"] = [{"assignment": dict(zip(p.query, [V[q].states[i] for i in idx], strict=True)),
                                       "probability": float(post[idx])} for idx in np.ndindex(post.shape)]
            res["marginals"] = {q: dict(zip(V[q].states, post.sum(axis=tuple(j for j in range(len(p.query)) if j != i)).tolist(), strict=True))
                                for i, q in enumerate(p.query)}
        out = Out(res)
        out.check("posterior_normalized", abs(post.sum() - 1) < 1e-9, float(post.sum()))
        if len(p.query) == 1:
            out.visualizations.append(viz.bar(f"P({p.query[0]} | evidence)", V[p.query[0]].states, post.tolist(), "probability"))
        return out

    # ------------------------------------------------------------------ ontology
    @algorithm("ontology_reasoning", inputs=OntologyInputs, capabilities=["ontological_reasoning", "rdfs_entailment",
               "subclass_closure"], backend="rdflib + owlrl (RDFS semantics closure)", requires=["rdflib", "owlrl"],
               complexity="polynomial (RDFS closure)",
               assumptions=["RDFS entailment rules (subClassOf/subPropertyOf transitivity, domain, range, type propagation)",
                            "Open-world: absence of a triple is not its negation"])
    def ontology_reasoning(self, p: OntologyInputs, ctx) -> Out:
        """RDFS closure; reports inferred triples, entailment queries and inferred class instances."""
        import owlrl
        from rdflib import RDF, RDFS, Graph, Namespace, URIRef  # noqa: N811
        from rdflib import Literal as RLit

        g = Graph()
        ns = {"rdf": str(RDF), "rdfs": str(RDFS), "owl": "http://www.w3.org/2002/07/owl#",
              "ex": "http://example.org/", **p.prefixes}
        for k, v in ns.items():
            g.bind(k, Namespace(v))
        if p.turtle:
            try:
                g.parse(data=p.turtle, format="turtle")
            except Exception as exc:  # noqa: BLE001 - rdflib parser errors
                raise InputValidationError(f"invalid Turtle: {exc}") from None

        def term(t: str):
            if t == "a":
                return RDF.type
            if t.startswith('"') and t.endswith('"'):
                return RLit(t[1:-1])
            if t.startswith("<") and t.endswith(">"):
                return URIRef(t[1:-1])
            if ":" in t:
                pre, local = t.split(":", 1)
                if pre in ns:
                    return URIRef(ns[pre] + local)
                if pre in ("http", "https", "urn"):
                    return URIRef(t)
                raise InputValidationError(f"unknown prefix '{pre}' in {t!r}")
            return URIRef(ns["ex"] + t)

        for s, pr, o in p.triples:
            g.add((term(s), term(pr), term(o)))
        before = set(g)
        owlrl.DeductiveClosure(owlrl.RDFS_Semantics, axiomatic_triples=False, datatype_axioms=False).expand(g)
        inferred = [t for t in g if t not in before]

        def short(x):
            try:
                return g.namespace_manager.normalizeUri(x) if isinstance(x, URIRef) else str(x)
            except Exception:  # noqa: BLE001
                return str(x)

        # drop trivial reflexive / RDF vocabulary noise
        def interesting(t):
            s_, p_, o_ = t
            if str(s_).startswith(str(RDF)) or str(s_).startswith(str(RDFS)):
                return False
            if p_ in (RDFS.subClassOf, RDFS.subPropertyOf) and s_ == o_:
                return False
            return not (p_ == RDF.type and o_ in (RDFS.Resource, RDFS.Class, RDF.Property))
        inf_list = sorted([short(x) for x in t] for t in inferred if interesting(t))  # set order is hash-dependent
        answers = []
        for s, pr, o in p.queries:
            tr = (term(s), term(pr), term(o))
            answers.append({"triple": [s, pr, o], "entailed": tr in g, "asserted": tr in before,
                            "epistemic_status": FORMALLY_DERIVED if tr in g else "not_entailed (open world)"})
        inst = {c: sorted(short(x) for x in g.subjects(RDF.type, term(c))) for c in p.instances_of}
        out = Out({"n_asserted": len(before), "n_inferred": len(inf_list), "inferred_triples": inf_list[: p.max_inferred_listed],
                   "query_answers": answers, "instances": inst, "semantics": "RDFS (owlrl.RDFS_Semantics)",
                   "epistemic_status": FORMALLY_DERIVED})
        return out

    # ------------------------------------------------------------------ rule induction
    @algorithm("rule_induction", inputs=InductionInputs, capabilities=["inductive_reasoning", "rule_mining"],
               backend="exhaustive Horn-rule search over binary predicates (bodies of length 1-2), AMIE-style metrics",
               complexity="O(P^2 * facts)",
               assumptions=["Closed-world confidence (unobserved head facts counted as false)",
                            "Induced rules are conjectures supported by data, not laws"])
    def rule_induction(self, p: InductionInputs, ctx) -> Out:
        """Induce candidate Horn rules for a target relation with support, confidence and head coverage."""
        rel: dict[str, set] = defaultdict(set)
        for f in p.facts:
            a = parse_atom(f.rstrip(". "))
            if len(a) != 3:
                raise InputValidationError(f"only binary facts are supported: {f!r}")
            rel[a[0]].add((a[1], a[2]))
        if p.target not in rel:
            raise InputValidationError(f"no facts for target predicate {p.target!r}")
        T = rel[p.target]
        preds = [r for r in rel if r != p.target]
        views = {}
        for r in preds:
            views[(r, False)] = rel[r]
            views[(r, True)] = {(y, x) for x, y in rel[r]}
        cands = []

        def score(pairs, body_txt):
            supp = len(pairs & T)
            if supp >= p.min_support and pairs:
                conf = supp / len(pairs)
                if conf >= p.min_confidence:
                    cands.append({"rule": f"{p.target}(X, Y) :- {body_txt}", "support": supp, "body_size": len(pairs),
                                  "confidence": conf, "head_coverage": supp / len(T), "epistemic_status": CONJECTURE})

        def lit(r, inv, a, b):
            return f"{r}({b}, {a})" if inv else f"{r}({a}, {b})"

        for (r, inv), S in views.items():
            score(S, lit(r, inv, "X", "Y"))
        for (r1, i1), S1 in views.items():
            by_mid = defaultdict(set)
            for x, z in S1:
                by_mid[z].add(x)
            for (r2, i2), S2 in views.items():
                ctx.check_cancelled()
                pairs = {(x, y) for z, y in S2 for x in by_mid.get(z, ())}
                pairs = {(x, y) for x, y in pairs if x != y}
                score(pairs, f"{lit(r1, i1, 'X', 'Z')}, {lit(r2, i2, 'Z', 'Y')}")
        cands.sort(key=lambda c: (-c["confidence"], -c["support"]))
        out = Out({"target": p.target, "rules": cands[: p.max_rules], "n_candidates": len(cands),
                   "epistemic_status": CONJECTURE,
                   "note": "Induced rules generalise from finite data; validate them before use as premises."})
        return out
