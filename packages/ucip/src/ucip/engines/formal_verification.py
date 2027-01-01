"""Engine 38 — Formal Verification Engine: SMT/SAT solving, validity proofs, BMC, k-induction, explicit-state
model checking (reachability, CTL), LTL safety via BMC, DTMC probabilistic reachability and empirical property tests.

Every output carries ``verdict`` in {"proved", "refuted", "unknown"} and ``evidence_type`` in
{"formal_proof", "bounded_check", "empirical_test", "numerical"}.

Formulas are written in a small infix language parsed by a hand-written recursive-descent parser (never ``eval``)::

    x > 2 and (y <= x + 1 or not b)      a -> b      a <-> b      ite(c, x, y)      abs(x)  min(x, y)  max(x, y)
    x' = x + 1          (primed names refer to the next state in transition relations)
    G(req -> X(grant))  (LTL safety, ltl_safety_bmc)      AG(p -> AF q), E[p U q]  (CTL, ctl_check)

or as a JSON AST: {"op": "and", "args": [{"op": ">", "args": [{"var": "x"}, {"const": 2}]}, ...]}.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from fractions import Fraction
from typing import Any, Literal

import numpy as np
from pydantic import Field, field_validator

from ucip.core import viz
from ucip.core.engine import Engine, Inputs, Out, algorithm
from ucip.core.errors import InputValidationError
from ucip.core.schemas import ImplementationStatus, Spec, UncertaintyEstimate

MAX_FORMULA = 10_000
MAX_NODES = 5_000
Formula = str | dict[str, Any]
VarType = Literal["bool", "int", "real"]

# ============================================================================= formula language
_TOKEN = re.compile(r"\s*(?:(?P<num>\d+\.\d*(?:[eE][-+]?\d+)?|\d*\.\d+(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?)"
                    r"|(?P<id>[A-Za-z][A-Za-z0-9_]*)"
                    r"|(?P<op><->|->|=>|<=|>=|==|!=|&&|\|\||[-+*/%^()<>=!~&|,\[\]']))")
_KEYWORDS = {"and": "and", "or": "or", "not": "not", "true": "true", "false": "false", "implies": "->", "iff": "<->", "xor": "xor"}
_FUNCS = {"ite": 3, "abs": 1, "min": 2, "max": 2, "implies": 2, "iff": 2, "xor": 2, "G": 1, "F": 1, "X": 1,
          "AG": 1, "EG": 1, "AF": 1, "EF": 1, "AX": 1, "EX": 1, "EU": 2, "AU": 2, "div": 2, "mod": 2}
_BOOL_OPS = {"and", "or", "not", "->", "<->", "xor"}
_CMP = {"==", "!=", "<", "<=", ">", ">="}


def _tokenize(text: str) -> list[tuple[str, str]]:
    if len(text) > MAX_FORMULA:
        raise InputValidationError(f"formula longer than {MAX_FORMULA} characters")
    pos, toks = 0, []
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise InputValidationError(f"unexpected character at {pos}: {text[pos:pos + 20]!r}")
        pos = m.end()
        if m.group("num"):
            toks.append(("num", m.group("num")))
        elif m.group("id"):
            word = m.group("id")
            toks.append(("kw", _KEYWORDS[word]) if word in _KEYWORDS and word not in ("implies", "iff", "xor") else ("id", word))
        else:
            toks.append(("op", m.group("op")))
    return toks


class _Parser:
    """Recursive-descent parser producing tuples: ('var', name, primed) | ('const', value) | (op, [args])."""

    def __init__(self, text: str) -> None:
        self.toks = _tokenize(text)
        self.i = 0
        self.nodes = 0
        self.depth = 0

    def peek(self) -> tuple[str, str] | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def accept(self, *vals: str) -> str | None:
        t = self.peek()
        if t and t[0] in ("op", "kw") and t[1] in vals:
            self.i += 1
            return t[1]
        return None

    def expect(self, val: str) -> None:
        if not self.accept(val):
            raise InputValidationError(f"expected '{val}' at token {self.i}: {self.peek()}")

    def node(self, n: Any) -> Any:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise InputValidationError("formula too complex")
        return n

    def parse(self) -> Any:
        e = self.iff()
        if self.peek() is not None:
            raise InputValidationError(f"unexpected token {self.peek()[1]!r}")
        return e

    def iff(self) -> Any:
        e = self.implies()
        while self.accept("<->"):
            e = self.node(("<->", [e, self.implies()]))
        return e

    def implies(self) -> Any:
        e = self.or_()
        if self.accept("->", "=>"):
            return self.node(("->", [e, self.implies()]))
        return e

    def or_(self) -> Any:
        e = self.and_()
        while self.accept("or", "||", "|"):
            e = self.node(("or", [e, self.and_()]))
        return e

    def and_(self) -> Any:
        e = self.not_()
        while self.accept("and", "&&", "&"):
            e = self.node(("and", [e, self.not_()]))
        return e

    def not_(self) -> Any:
        if self.accept("not", "!", "~"):
            self.depth += 1
            if self.depth > 200:
                raise InputValidationError("formula nested too deeply")
            r = self.node(("not", [self.not_()]))
            self.depth -= 1
            return r
        return self.cmp()

    def cmp(self) -> Any:
        e = self.sum()
        op = self.accept("==", "=", "!=", "<", "<=", ">", ">=")
        if op:
            e = self.node(("==" if op == "=" else op, [e, self.sum()]))
            if self.accept("==", "=", "!=", "<", "<=", ">", ">="):
                raise InputValidationError("chained comparisons are not supported; use 'and'")
        return e

    def sum(self) -> Any:
        e = self.term()
        while True:
            op = self.accept("+", "-")
            if not op:
                return e
            e = self.node((op, [e, self.term()]))

    def term(self) -> Any:
        e = self.unary()
        while True:
            op = self.accept("*", "/", "%")
            if not op:
                return e
            e = self.node((op, [e, self.unary()]))

    def unary(self) -> Any:
        if self.accept("-"):
            return self.node(("neg", [self.unary()]))
        if self.accept("+"):
            return self.unary()
        return self.power()

    def power(self) -> Any:
        base = self.atom()
        if self.accept("^"):
            ex = self.unary()
            if ex[0] != "const" or not isinstance(ex[1], int) or not 0 <= ex[1] <= 64:
                raise InputValidationError("exponent must be an integer literal in [0, 64]")
            return self.node(("^", [base, ex]))
        return base

    def atom(self) -> Any:
        self.depth += 1
        if self.depth > 200:
            raise InputValidationError("formula nested too deeply")
        try:
            t = self.peek()
            if t is None:
                raise InputValidationError("unexpected end of formula")
            self.i += 1
            kind, val = t
            if kind == "num":
                v = Fraction(val) if any(c in val for c in ".eE") else int(val)
                return self.node(("const", v))
            if kind == "kw" and val in ("true", "false"):
                return self.node(("const", val == "true"))
            if kind == "op" and val == "(":
                e = self.iff()
                self.expect(")")
                return e
            if kind == "id":
                if val in ("E", "A") and self.accept("["):
                    lhs = self.iff()
                    u = self.peek()
                    if u != ("id", "U"):
                        raise InputValidationError(f"expected 'U' in {val}[... U ...]")
                    self.i += 1
                    rhs = self.iff()
                    self.expect("]")
                    return self.node((val + "U", [lhs, rhs]))
                if val in _FUNCS and self.peek() == ("op", "("):
                    self.i += 1
                    args = [self.iff()]
                    while self.accept(","):
                        args.append(self.iff())
                    self.expect(")")
                    if len(args) != _FUNCS[val]:
                        raise InputValidationError(f"{val} expects {_FUNCS[val]} arguments")
                    name = {"implies": "->", "iff": "<->", "mod": "%"}.get(val, val)
                    return self.node((name, args))
                if val in ("AG", "EG", "AF", "EF", "AX", "EX"):
                    return self.node((val, [self.not_()]))  # prefix form without parentheses, e.g. AG p
                if len(val) > 60:
                    raise InputValidationError("identifier too long")
                primed = bool(self.accept("'"))
                return self.node(("var", val, primed))
            raise InputValidationError(f"unexpected token {val!r}")
        finally:
            self.depth -= 1


_JSON_OPS = {"and", "or", "not", "->", "<->", "xor", "==", "!=", "<", "<=", ">", ">=", "+", "-", "*", "/", "%", "neg",
             "ite", "abs", "min", "max", "^", "implies", "iff", "G", "F", "X", "AG", "EG", "AF", "EF", "AX", "EX", "EU", "AU", "div"}


def _from_json(d: Any, depth: int = 0) -> Any:
    if depth > 200:
        raise InputValidationError("JSON formula nested too deeply")
    if isinstance(d, bool):
        return ("const", d)
    if isinstance(d, (int, float)):
        return ("const", d if isinstance(d, int) else Fraction(str(d)))
    if isinstance(d, str):
        return parse_formula(d)
    if not isinstance(d, dict):
        raise InputValidationError(f"invalid JSON formula node: {d!r}")
    if "var" in d:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,59}", str(d["var"])):
            raise InputValidationError(f"invalid variable name {d['var']!r}")
        return ("var", d["var"], bool(d.get("next", False)))
    if "const" in d:
        return _from_json(d["const"], depth + 1)
    op = d.get("op")
    if op not in _JSON_OPS:
        raise InputValidationError(f"unknown operator {op!r}")
    op = {"implies": "->", "iff": "<->", "=": "=="}.get(op, op)
    args = [_from_json(a, depth + 1) for a in d.get("args", [])]
    if op == "-" and len(args) == 1:
        return ("neg", args)
    if op in ("and", "or") and len(args) < 1:
        raise InputValidationError(f"{op} needs arguments")
    if op in ("and", "or") and len(args) > 2:
        acc = args[0]
        for a in args[1:]:
            acc = (op, [acc, a])
        return acc
    return (op, args)


def parse_formula(f: Formula) -> Any:
    """Parse an infix formula string or JSON AST into the internal tuple AST."""
    if isinstance(f, dict):
        return _from_json(f)
    if not isinstance(f, str) or not f.strip():
        raise InputValidationError("formula must be a non-empty string or JSON object")
    return _Parser(f).parse()


def _vars_in(ast: Any, acc: set[tuple[str, bool]] | None = None) -> set[tuple[str, bool]]:
    acc = set() if acc is None else acc
    if ast[0] == "var":
        acc.add((ast[1], ast[2]))
    elif ast[0] != "const":
        for a in ast[1]:
            _vars_in(a, acc)
    return acc


# ----------------------------------------------------------------------------- to z3
def _to_z3(ast: Any, env: dict[str, Any], env_next: dict[str, Any] | None = None) -> Any:
    import z3

    tag = ast[0]
    if tag == "__z3":
        return ast[1]
    if tag == "const":
        v = ast[1]
        if isinstance(v, bool):
            return z3.BoolVal(v)
        if isinstance(v, Fraction):
            return z3.RealVal(f"{v.numerator}/{v.denominator}")
        return z3.IntVal(v)
    if tag == "var":
        name, primed = ast[1], ast[2]
        table = env_next if primed else env
        if primed and env_next is None:
            raise InputValidationError(f"primed variable {name}' not allowed here")
        if name not in table:
            raise InputValidationError(f"undeclared variable '{name}{chr(39) if primed else ''}'; declared: {sorted(env)}")
        return table[name]
    if tag in ("G", "F", "X", "AG", "EG", "AF", "EF", "AX", "EX", "EU", "AU"):
        raise InputValidationError(f"temporal operator {tag} not allowed in this context")
    a = [_to_z3(x, env, env_next) for x in ast[1]]
    try:
        if tag == "and":
            return z3.And(*a)
        if tag == "or":
            return z3.Or(*a)
        if tag == "not":
            return z3.Not(a[0])
        if tag == "->":
            return z3.Implies(a[0], a[1])
        if tag == "<->":
            return a[0] == a[1]
        if tag == "xor":
            return z3.Xor(a[0], a[1])
        if tag == "==":
            return a[0] == a[1]
        if tag == "!=":
            return a[0] != a[1]
        if tag in ("<", "<=", ">", ">="):
            return {"<": lambda x, y: x < y, "<=": lambda x, y: x <= y, ">": lambda x, y: x > y, ">=": lambda x, y: x >= y}[tag](*a)
        if tag == "+":
            return a[0] + a[1]
        if tag == "-":
            return a[0] - a[1]
        if tag == "*":
            return a[0] * a[1]
        if tag == "/":
            x, y = a
            if z3.is_int(x) and z3.is_int(y):
                x = z3.ToReal(x)
            return x / y
        if tag == "div":
            return a[0] / a[1]
        if tag == "%":
            return a[0] % a[1]
        if tag == "neg":
            return -a[0]
        if tag == "^":
            r = z3.IntVal(1) if z3.is_int(a[0]) else z3.RealVal(1)
            for _ in range(ast[1][1][1]):
                r = r * a[0]
            return r
        if tag == "ite":
            return z3.If(a[0], a[1], a[2])
        if tag == "abs":
            return z3.If(a[0] >= 0, a[0], -a[0])
        if tag == "min":
            return z3.If(a[0] <= a[1], a[0], a[1])
        if tag == "max":
            return z3.If(a[0] >= a[1], a[0], a[1])
    except z3.Z3Exception as exc:
        raise InputValidationError(f"type error in formula at '{tag}': {exc}") from None
    raise InputValidationError(f"unsupported operator {tag}")


def _z3_bool(expr: Any, what: str) -> Any:
    import z3

    if not z3.is_bool(expr):
        raise InputValidationError(f"{what} must be a Boolean formula")
    return expr


def _declare(variables: dict[str, str], suffix: str = "") -> dict[str, Any]:
    import z3

    mk = {"bool": z3.Bool, "int": z3.Int, "real": z3.Real}
    env = {}
    for v, t in variables.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,59}", v):
            raise InputValidationError(f"invalid variable name {v!r}")
        env[v] = mk[t](v + suffix)
    return env


def _py_value(v: Any) -> Any:
    import z3

    if v is None:
        return None
    if z3.is_true(v):
        return True
    if z3.is_false(v):
        return False
    if z3.is_int_value(v):
        return v.as_long()
    if z3.is_rational_value(v):
        fr = Fraction(v.numerator_as_long(), v.denominator_as_long())
        return int(fr) if fr.denominator == 1 else float(fr)
    if z3.is_algebraic_value(v):
        return float(v.approx(20).as_fraction())
    return str(v)


def _model_dict(model: Any, env: dict[str, Any]) -> dict[str, Any]:
    return {k: _py_value(model.eval(z, model_completion=True)) for k, z in env.items()}


# ----------------------------------------------------------------------------- numeric evaluation
def _eval(ast: Any, env: dict[str, Any]) -> Any:
    tag = ast[0]
    if tag == "const":
        return ast[1]
    if tag == "var":
        if ast[2]:
            raise InputValidationError("primed variables are not allowed here")
        if ast[1] not in env:
            raise InputValidationError(f"undeclared variable '{ast[1]}'")
        return env[ast[1]]
    if tag == "and":
        return bool(_eval(ast[1][0], env)) and bool(_eval(ast[1][1], env))
    if tag == "or":
        return bool(_eval(ast[1][0], env)) or bool(_eval(ast[1][1], env))
    if tag == "->":
        return (not bool(_eval(ast[1][0], env))) or bool(_eval(ast[1][1], env))
    if tag == "ite":
        return _eval(ast[1][1], env) if _eval(ast[1][0], env) else _eval(ast[1][2], env)
    a = [_eval(x, env) for x in ast[1]]
    ops = {"not": lambda: not a[0], "<->": lambda: bool(a[0]) == bool(a[1]), "xor": lambda: bool(a[0]) != bool(a[1]),
           "==": lambda: a[0] == a[1], "!=": lambda: a[0] != a[1], "<": lambda: a[0] < a[1], "<=": lambda: a[0] <= a[1],
           ">": lambda: a[0] > a[1], ">=": lambda: a[0] >= a[1], "+": lambda: a[0] + a[1], "-": lambda: a[0] - a[1],
           "*": lambda: a[0] * a[1], "/": lambda: Fraction(a[0]) / Fraction(a[1]) if not isinstance(a[0], float) and not isinstance(a[1], float) else a[0] / a[1],
           "div": lambda: a[0] // a[1], "%": lambda: a[0] % a[1], "neg": lambda: -a[0], "^": lambda: a[0] ** a[1],
           "abs": lambda: abs(a[0]), "min": lambda: min(a[0], a[1]), "max": lambda: max(a[0], a[1])}
    if tag not in ops:
        raise InputValidationError(f"operator {tag} not supported here")
    try:
        return ops[tag]()
    except ZeroDivisionError:
        raise ZeroDivisionError("division by zero while evaluating property") from None


def _out(verdict: str, evidence: str, **kw: Any) -> dict[str, Any]:
    return {"verdict": verdict, "evidence_type": evidence, **kw}


# ============================================================================= input models
class SMTInputs(Inputs):
    variables: dict[str, VarType] = Field(..., max_length=2000)
    constraints: list[Formula] = Field(..., min_length=1, max_length=2000)
    objective: Formula | None = Field(None, description="optional arithmetic objective (uses z3.Optimize)")
    sense: Literal["minimize", "maximize"] = "minimize"
    unsat_core: bool = True
    timeout_ms: int = Field(10_000, ge=1, le=120_000)
    cross_check: bool = Field(False, description="also decide the constraints with cvc5 and compare (not with an objective)")


class ProveInputs(Inputs):
    variables: dict[str, VarType] = Field(..., max_length=2000)
    assumptions: list[Formula] = Field([], max_length=1000)
    property: Formula
    timeout_ms: int = Field(10_000, ge=1, le=120_000)
    cross_check: bool = Field(False, description="also decide the negated property with cvc5 and compare")


def cvc5_check(assertions: list, timeout_ms: int, env: dict | None = None) -> dict[str, Any]:
    """Decide a conjunction of Z3 assertions with cvc5 (SMT-LIB 2 exported by Z3, parsed by cvc5's own parser).

    Returns {"solver", "result": sat|unsat|unknown, "model_checked": bool | None}. For sat, cvc5's model is substituted
    back into the Z3 assertions and evaluated, an independent check of the model."""
    import z3

    try:
        import cvc5
    except ImportError:
        raise InputValidationError("cross_check needs the optional cvc5 package (pip install 'ucip[reasoning]')") from None
    s = z3.Solver()
    for a in assertions:
        s.add(a)
    tm = cvc5.TermManager()
    slv = cvc5.Solver(tm)
    slv.setOption("produce-models", "true")
    slv.setOption("tlimit-per", str(int(timeout_ms)))
    slv.setLogic("ALL")
    sm = cvc5.SymbolManager(tm)
    parser = cvc5.InputParser(slv, sm)
    parser.setStringInput(cvc5.InputLanguage.SMT_LIB_2_6, s.to_smt2(), "ucip")
    result = "unknown"
    while True:
        cmd = parser.nextCommand()
        if cmd.isNull():
            break
        text = cmd.invoke(slv, sm).strip()
        if text in ("sat", "unsat", "unknown"):
            result = text
    out: dict[str, Any] = {"solver": f"cvc5 {getattr(cvc5, '__version__', '')}".strip(), "result": result,
                           "model_checked": None}
    if result == "sat" and env is not None:
        subs = []
        for t in sm.getDeclaredTerms():
            name, v = str(t), slv.getValue(t)
            if name not in env:
                continue
            var = env[name]
            if z3.is_bool(var) and v.isBooleanValue():
                subs.append((var, z3.BoolVal(v.getBooleanValue())))
            elif z3.is_int(var) and v.isIntegerValue():
                subs.append((var, z3.IntVal(v.getIntegerValue())))
            elif z3.is_real(var) and (v.isRealValue() or v.isIntegerValue()):
                fr = v.getRealValue() if v.isRealValue() else None
                subs.append((var, z3.RealVal(f"{fr.numerator}/{fr.denominator}") if fr is not None
                             else z3.RealVal(v.getIntegerValue())))
        out["model_checked"] = all(z3.is_true(z3.simplify(z3.substitute(a, *subs))) for a in assertions) if subs else None
    return out


def _cross(out: Out, o: dict[str, Any], z3_result: str, cvc: dict[str, Any]) -> None:
    o["cross_check"] = cvc
    definite = {z3_result, cvc["result"]} <= {"sat", "unsat"}
    agree = z3_result == cvc["result"] if definite else None
    cvc["agrees_with_z3"] = agree
    out.check("solvers_agree", agree is not False, {"z3": z3_result, "cvc5": cvc["result"]})
    if agree is False:
        o["verdict"] = "unknown"
        out.warnings.append(f"Z3 ({z3_result}) and cvc5 ({cvc['result']}) disagree: verdict downgraded to unknown")
    if cvc.get("model_checked") is False:
        out.check("cvc5_model_satisfies_constraints", False, None)


class TransitionSystem(Inputs):
    variables: dict[str, VarType] = Field(..., max_length=200)
    init: Formula
    trans: Formula = Field(..., description="relation over x and x' (primed = next state)")
    property: Formula = Field(..., description="state invariant (or LTL G(...) for ltl_safety_bmc)")
    timeout_ms: int = Field(30_000, ge=1, le=300_000)


class BMCInputs(TransitionSystem):
    bound: int = Field(20, ge=0, le=500)


class KInductionInputs(TransitionSystem):
    max_k: int = Field(10, ge=1, le=100)
    simple_path: bool = Field(True, description="add pairwise state-distinctness constraints (complete for finite systems)")


class LTLInputs(TransitionSystem):
    bound: int = Field(20, ge=1, le=300)


def _unique_states(v: list[str]) -> list[str]:
    seen, dup = set(), []
    for x in v:
        if x in seen and x not in dup:
            dup.append(x)
        seen.add(x)
    if dup:
        raise ValueError(f"duplicate state names: {dup[:10]}")
    return v


class FSMInputs(Inputs):
    states: list[str] = Field(..., min_length=1, max_length=100_000)
    initial: list[str] = Field(..., min_length=1)
    transitions: list[tuple[str, str] | tuple[str, str, str]] = Field(..., max_length=1_000_000)
    labels: dict[str, list[str]] = Field({}, description="state -> atomic propositions true in it")
    invariant: Formula | None = Field(None, description="Boolean formula over atomic propositions that must hold in every reachable state")
    bad_states: list[str] = []
    check_deadlock: bool = Field(False, description="treat reachable deadlocks as violations")

    _states = field_validator("states")(classmethod(lambda cls, v: _unique_states(v)))


class CTLInputs(Inputs):
    states: list[str] = Field(..., min_length=1, max_length=100_000)
    initial: list[str] = Field(..., min_length=1)
    transitions: list[tuple[str, str]] = Field(..., max_length=1_000_000)
    labels: dict[str, list[str]] = {}
    formula: Formula
    deadlock: Literal["self_loop", "error"] = "self_loop"

    _states = field_validator("states")(classmethod(lambda cls, v: _unique_states(v)))


class DTMCInputs(Inputs):
    states: list[str] = Field(..., min_length=1, max_length=20_000)
    transitions: list[tuple[str, str, float]] = Field(..., max_length=1_000_000)
    initial: str | dict[str, float]
    target: list[str] = Field(..., min_length=1)
    avoid: list[str] = Field([], description="constrained reachability: paths must avoid these states")
    bound: int | None = Field(None, ge=0, le=100_000, description="step bound for bounded reachability")
    threshold: float | None = Field(None, ge=0, le=1)
    comparison: Literal[">=", ">", "<=", "<"] = ">="
    tolerance: float = Field(1e-9, gt=0, le=1e-3)

    _states = field_validator("states")(classmethod(lambda cls, v: _unique_states(v)))


class MDPInputs(Inputs):
    states: list[str] = Field(..., min_length=1, max_length=5000)
    transitions: list[tuple[str, str, str, float]] = Field(..., max_length=200_000,
                                                          description="(state, action, next_state, probability)")
    initial: str
    target: list[str] = Field(..., min_length=1)
    avoid: list[str] = Field([], description="constrained reachability: paths must avoid these states")
    objective: Literal["max", "min"] = Field("max", description="Pmax or Pmin over all schedulers")
    threshold: float | None = Field(None, ge=0, le=1)
    comparison: Literal[">=", ">", "<=", "<"] = ">="

    _states = field_validator("states")(classmethod(lambda cls, v: _unique_states(v)))


def _dtmc_reach(P: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Reachability probabilities in a (dense) DTMC: graph precomputation of the zero set, then a linear solve."""
    n = len(tgt)
    reach = tgt.copy()
    while True:
        new = reach | ((P[:, reach] > 0).any(axis=1))
        if (new == reach).all():
            break
        reach = new
    x = np.where(tgt, 1.0, 0.0)
    maybe = reach & ~tgt
    if maybe.any():
        idx = np.where(maybe)[0]
        A = np.eye(len(idx)) - P[np.ix_(idx, idx)]
        b = P[np.ix_(idx, np.where(tgt)[0])].sum(axis=1)
        x[idx] = np.linalg.solve(A, b)
    return np.clip(x, 0.0, 1.0) if n else x


# pysat can interrupt these solvers (solve_limited + interrupt); CaDiCaL and Lingeling raise NotImplementedError.
INTERRUPTIBLE_SAT = ("glucose4", "maplesat", "minisat22")


class SATInputs(Inputs):
    clauses: list[list[int]] = Field(..., max_length=2_000_000)
    solver: Literal["cadical153", "glucose4", "minisat22", "lingeling", "maplesat"] = "cadical153"
    cardinality: list[dict[str, Any]] = Field([], max_length=1000, description="[{'lits': [1,2,3], 'type': 'atmost'|'atleast'|'equals', 'bound': 1}]")
    assumptions: list[int] = []
    enumerate_models: int = Field(1, ge=1, le=1000)
    time_limit_s: float | None = Field(None, gt=0, le=3600, description="stop and report UNKNOWN after this many seconds "
                                       "(only for solvers that can be interrupted: " + ", ".join(INTERRUPTIBLE_SAT) + ")")


class DomainSpec(Spec):
    type: Literal["int", "real", "bool"] = "int"
    min: float = -100
    max: float = 100


class PropertyTestInputs(Inputs):
    variables: dict[str, DomainSpec] = Field(..., min_length=1, max_length=50)
    property: Formula
    precondition: Formula | None = None
    n_samples: int = Field(2000, ge=1, le=200_000)
    include_boundaries: bool = True
    shrink: bool = True


class LinearConsistencyInputs(Inputs):
    variables: list[str] = Field(..., min_length=1, max_length=2000)
    constraints: list[str] = Field(..., min_length=1, max_length=5000, description="linear (in)equalities, e.g. 'x + 2*y <= 4'")
    integer: bool = False
    timeout_ms: int = Field(10_000, ge=1, le=120_000)


# ============================================================================= helpers for transition systems
def _ts_parse(p: TransitionSystem, allow_temporal: bool = False) -> tuple[Any, Any, Any]:
    init, trans, prop = parse_formula(p.init), parse_formula(p.trans), parse_formula(p.property)
    for nm, a in (("init", init), ("property", prop)):
        if any(pr for _, pr in _vars_in(a)) and not (allow_temporal and nm == "property"):
            raise InputValidationError(f"{nm} must not reference primed variables")
    return init, trans, prop


def _frames(variables: dict[str, str], k: int) -> list[dict[str, Any]]:
    return [_declare(variables, f"@{i}") for i in range(k + 1)]


def _trace(model: Any, frames: list[dict[str, Any]], upto: int) -> list[dict[str, Any]]:
    return [{"step": i, **_model_dict(model, frames[i])} for i in range(upto + 1)]


def _distinct(fr_a: dict[str, Any], fr_b: dict[str, Any]) -> Any:
    import z3

    return z3.Or(*[fr_a[v] != fr_b[v] for v in fr_a])


# ============================================================================= engine
class FormalVerificationEngine(Engine):
    id = "formal_verification"
    number = 38
    name = "Formal Verification Engine"
    description = ("Formal and semi-formal verification: SMT solving and validity proofs with counterexamples (Z3), bounded "
                   "model checking and k-induction for symbolic transition systems, LTL safety via BMC, explicit-state "
                   "reachability and CTL model checking, DTMC and MDP (max/min) probabilistic reachability, CNF SAT (PySAT) with cardinality "
                   "encodings, linear-arithmetic consistency and explicitly empirical property-based testing. SMT verdicts can be "
                   "cross-checked by cvc5 when it is installed.")
    subsystem = "knowledge-and-reasoning"
    domains = ["software-engineering", "hardware", "control", "mathematics", "safety-critical-systems", "protocols"]
    primary_packages = ["z3-solver", "python-sat", "numpy", "scipy"]
    optional_packages = ["cvc5", "stormpy", "pysmt", "crosshair", "hypothesis"]
    data_modalities = ["logical_formulas", "transition_systems", "kripke_structures", "markov_chains", "cnf"]
    assumptions = ["Integers and reals are mathematical (unbounded / exact); machine wrap-around must be modelled explicitly.",
                   "A verdict applies only to the model as supplied, not to the real system it abstracts."]
    limitations = [
        "No bit-vector, array or floating-point sorts in the formula language (Bool, Int, Real only).",
        "Nonlinear integer arithmetic is undecidable: Z3 may return unknown (reported as verdict 'unknown').",
        "BMC without a completeness threshold only shows absence of counterexamples up to the bound (verdict 'unknown').",
        "LTL support is the safety fragment G(phi) with nested X operators; liveness (F, U) is not checked by BMC here.",
        "Explicit-state algorithms are limited to ~100k states; DTMC to 20k states (dense linear solve on the 'maybe' set).",
        "Property-based tests are random sampling: absence of counterexamples is empirical, never a proof.",
        "SAT time limits apply only to Glucose, MiniSat and MapleSAT; the default CaDiCaL (and Lingeling) cannot be "
        "interrupted in-process, and UNSAT answers carry no proof certificate.",
        "MDP reachability covers unbounded (max/min) reachability only, up to 5000 states and 200k transitions; no rewards, "
        "bounded-step or PCTL nesting.",
        "The cvc5 cross-check re-decides the same z3-built formula (via SMT-LIB 2); it guards against a solver bug, not a "
        "modelling error.",
    ]
    planned = ["stormpy adapter (PCTL with rewards, large models)", "pysmt backends", "CrossHair symbolic "
               "execution of Python contracts", "bit-vector and array theories", "LTL liveness via lasso-shaped BMC / Büchi automata",
               "IC3/PDR invariant inference"]
    status = ImplementationStatus.PARTIAL
    benchmark = ("x > 2 ∧ x < 1 is unsat; a satisfiable system returns a model; a 4-bit signed counter wrap-around violates "
                 "x >= 0 and BMC returns the 8-step counterexample; k-induction proves a true modular-counter invariant; "
                 "CTL AG/AF on a mutual-exclusion Kripke structure; DTMC gambler's-ruin reachability against the closed form; "
                 "MDP Pmax/Pmin equal exhaustive enumeration of memoryless deterministic schedulers on random MDPs; cvc5 "
                 "agrees with z3 on sat/unsat/prove instances. External: SATLIB's labelled SAT instances "
                 "(docs/EXTERNAL_VALIDATION.md).")

    # ------------------------------------------------------------------ SMT
    @algorithm("smt_solve", inputs=SMTInputs, capabilities=["smt_solving", "constraint_satisfaction", "unsat_core",
               "optimization_modulo_theories"], backend="z3 (Solver / Optimize); optional cvc5 cross-check", requires=["z3"],
               complexity="NP-complete (Bool/LIA), undecidable for nonlinear Int")
    def smt_solve(self, p: SMTInputs, ctx) -> Out:
        """Check satisfiability of constraints over Bool/Int/Real variables; return a model or an unsat core."""
        import z3

        env = _declare(p.variables)
        cons = [_z3_bool(_to_z3(parse_formula(c), env), f"constraint {i}") for i, c in enumerate(p.constraints)]
        if p.objective is not None:
            s = z3.Optimize()
            s.set("timeout", p.timeout_ms)
            for c in cons:
                s.add(c)
            obj = _to_z3(parse_formula(p.objective), env)
            h = s.minimize(obj) if p.sense == "minimize" else s.maximize(obj)
        else:
            s = z3.Solver()
            s.set("timeout", p.timeout_ms)
            tracks = []
            for i, c in enumerate(cons):
                if p.unsat_core:
                    t = z3.Bool(f"__c{i}")
                    tracks.append(t)
                    s.assert_and_track(c, t)
                else:
                    s.add(c)
        res = s.check()
        r = str(res)
        o: dict[str, Any]
        if res == z3.sat:
            model = _model_dict(s.model(), env)
            o = _out("proved", "formal_proof", result="sat", claim="constraints are satisfiable", model=model)
            if p.objective is not None:
                o["objective_value"] = _py_value(s.model().eval(obj, model_completion=True))
                o["objective_bound"] = str(h.value())
            ok = all(z3.is_true(s.model().eval(c, model_completion=True)) for c in cons)
        elif res == z3.unsat:
            o = _out("refuted", "formal_proof", result="unsat", claim="constraints are satisfiable", model=None)
            if p.objective is None and p.unsat_core:
                core = [int(str(c)[3:]) for c in s.unsat_core()]
                o["unsat_core"] = sorted(core)
                o["unsat_core_constraints"] = [p.constraints[i] for i in sorted(core)]
            ok = True
        else:
            o = _out("unknown", "formal_proof", result="unknown", claim="constraints are satisfiable",
                     reason=s.reason_unknown())
            ok = True
        out = Out(o)
        out.check("model_satisfies_constraints", ok, None)
        if r == "unknown":
            out.warnings.append(f"solver returned unknown: {o['reason']}")
        if p.cross_check:
            if p.objective is not None:
                raise InputValidationError("cross_check is not available with an objective")
            _cross(out, o, r, cvc5_check(cons, p.timeout_ms, env))
        return out

    @algorithm("prove", inputs=ProveInputs, capabilities=["theorem_proving", "validity_checking", "counterexample_generation"],
               backend="z3 (unsat of assumptions ∧ ¬property); optional cvc5 cross-check", requires=["z3"])
    def prove(self, p: ProveInputs, ctx) -> Out:
        """Prove a property valid under assumptions (unsat of the negation) or return a counterexample model."""
        import z3

        env = _declare(p.variables)
        s = z3.Solver()
        s.set("timeout", p.timeout_ms)
        for i, a in enumerate(p.assumptions):
            s.add(_z3_bool(_to_z3(parse_formula(a), env), f"assumption {i}"))
        prop = _z3_bool(_to_z3(parse_formula(p.property), env), "property")
        s.push()
        vacuous = s.check() == z3.unsat
        s.pop()
        s.add(z3.Not(prop))
        res = s.check()
        if res == z3.unsat:
            o = _out("proved", "formal_proof", result="valid", counterexample=None, vacuous=vacuous)
        elif res == z3.sat:
            o = _out("refuted", "formal_proof", result="invalid", counterexample=_model_dict(s.model(), env), vacuous=False)
        else:
            o = _out("unknown", "formal_proof", result="unknown", reason=s.reason_unknown(), vacuous=vacuous)
        out = Out(o)
        if vacuous:
            out.warnings.append("The assumptions are inconsistent: the property holds vacuously.")
        out.check("assumptions_consistent", not vacuous, None, severity="warning")
        if p.cross_check:
            negated = [_z3_bool(_to_z3(parse_formula(a), env), f"assumption {i}") for i, a in enumerate(p.assumptions)]
            _cross(out, o, str(res), cvc5_check([*negated, z3.Not(prop)], p.timeout_ms, env))
        return out

    # ------------------------------------------------------------------ BMC / k-induction / LTL
    @algorithm("bmc", inputs=BMCInputs, capabilities=["bounded_model_checking", "invariant_checking", "counterexample_traces"],
               backend="z3 unrolling", requires=["z3"], complexity="one SMT query per depth (incremental)")
    def bmc(self, p: BMCInputs, ctx) -> Out:
        """Bounded model checking of a state invariant; returns the shortest counterexample trace up to the bound."""
        import z3

        init, trans, prop = _ts_parse(p)
        frames = _frames(p.variables, p.bound)
        s = z3.Solver()
        s.set("timeout", p.timeout_ms)
        s.add(_z3_bool(_to_z3(init, frames[0]), "init"))
        for k in range(p.bound + 1):
            ctx.check_cancelled()
            ctx.progress(k / (p.bound + 1), f"depth {k}")
            if k > 0:
                s.add(_z3_bool(_to_z3(trans, frames[k - 1], frames[k]), "trans"))
            s.push()
            s.add(z3.Not(_to_z3(prop, frames[k])))
            res = s.check()
            if res == z3.sat:
                tr = _trace(s.model(), frames, k)
                out = Out(_out("refuted", "formal_proof", counterexample=tr, violation_depth=k, bound=p.bound))
                out.visualizations.append(viz.table("Counterexample trace", ["step", *p.variables], [[r["step"], *[r[v] for v in p.variables]] for r in tr]))
                return out
            s.pop()
            if res == z3.unknown:
                return Out(_out("unknown", "bounded_check", reason=s.reason_unknown(), checked_depth=k - 1, bound=p.bound))
        out = Out(_out("unknown", "bounded_check", holds_up_to_bound=p.bound, counterexample=None, bound=p.bound))
        out.warnings.append(f"No violation within {p.bound} steps. This is not a proof for unbounded executions; use k_induction.")
        return out

    @algorithm("k_induction", inputs=KInductionInputs, capabilities=["k_induction", "invariant_proving", "bounded_model_checking"],
               backend="z3", requires=["z3"], references=["Sheeran, Singh, Stålmarck 2000"])
    def k_induction(self, p: KInductionInputs, ctx) -> Out:
        """Prove an invariant by k-induction (base case = BMC, step case with optional simple-path constraints)."""
        import z3

        init, trans, prop = _ts_parse(p)
        frames = _frames(p.variables, p.max_k + 1)
        P = [_z3_bool(_to_z3(prop, f), "property") for f in frames]
        T = [_z3_bool(_to_z3(trans, frames[i], frames[i + 1]), "trans") for i in range(p.max_k + 1)]
        base = z3.Solver()
        base.set("timeout", p.timeout_ms)
        base.add(_z3_bool(_to_z3(init, frames[0]), "init"))
        cti = None
        for k in range(1, p.max_k + 1):
            ctx.check_cancelled()
            ctx.progress(k / p.max_k, f"k = {k}")
            # base: no violation in states 0..k-1 reachable from init
            if k > 1:
                base.add(T[k - 2])
            base.push()
            base.add(z3.Not(P[k - 1]))
            r = base.check()
            if r == z3.sat:
                tr = _trace(base.model(), frames, k - 1)
                return Out(_out("refuted", "formal_proof", counterexample=tr, violation_depth=k - 1, k=k))
            base.pop()
            if r == z3.unknown:
                return Out(_out("unknown", "bounded_check", reason=base.reason_unknown(), k=k))
            step = z3.Solver()
            step.set("timeout", p.timeout_ms)
            for i in range(k):
                step.add(P[i], T[i])
            step.add(z3.Not(P[k]))
            if p.simple_path:
                for i in range(k + 1):
                    for j in range(i + 1, k + 1):
                        step.add(_distinct(frames[i], frames[j]))
            r = step.check()
            if r == z3.unsat:
                out = Out(_out("proved", "formal_proof", k=k, counterexample=None,
                               method="k-induction" + (" with simple-path constraints" if p.simple_path else "")))
                return out
            if r == z3.sat:
                cti = _trace(step.model(), frames, k)
        out = Out(_out("unknown", "bounded_check", holds_up_to_bound=p.max_k - 1, k=p.max_k,
                       counterexample_to_induction=cti))
        out.warnings.append("Property not k-inductive up to max_k and no reachable violation found; try a larger max_k or "
                            "strengthen the invariant.")
        return out

    @algorithm("ltl_safety_bmc", inputs=LTLInputs, capabilities=["ltl_model_checking", "bounded_model_checking", "temporal_logic"],
               backend="z3 unrolling (safety fragment G(phi), phi with nested X)", requires=["z3"])
    def ltl_safety_bmc(self, p: LTLInputs, ctx) -> Out:
        """Check an LTL safety formula G(phi) (phi may contain X) on all paths up to a bound; return a violating trace."""
        import z3

        init, trans, prop = _ts_parse(p, allow_temporal=True)
        if prop[0] != "G":
            raise InputValidationError("property must have the form G(phi); phi may use X(...) but not G/F/U")
        phi = prop[1][0]

        def xdepth(a: Any) -> int:
            if a[0] in ("var", "const"):
                return 0
            if a[0] in ("G", "F", "AG", "EG", "AF", "EF", "AX", "EX", "EU", "AU"):
                raise InputValidationError(f"operator {a[0]} not supported inside G(...)")
            d = max(xdepth(x) for x in a[1])
            return d + 1 if a[0] == "X" else d

        def at(a: Any, i: int, frames: list[dict[str, Any]]) -> Any:
            if a[0] == "X":
                return at(a[1][0], i + 1, frames)
            if a[0] == "var":
                if a[2]:
                    raise InputValidationError("use X(...) instead of primed variables in LTL properties")
                return _to_z3(a, frames[i])
            if a[0] == "const":
                return _to_z3(a, {})
            if a[0] == "^":
                return _to_z3(("^", [("__z3", at(a[1][0], i, frames)), a[1][1]]), {})
            return _to_z3((a[0], [("__z3", at(x, i, frames)) for x in a[1]]), {})

        d = xdepth(phi)
        n = p.bound + d
        frames = _frames(p.variables, n)
        s = z3.Solver()
        s.set("timeout", p.timeout_ms)
        s.add(_z3_bool(_to_z3(init, frames[0]), "init"))
        for i in range(n):
            s.add(_to_z3(trans, frames[i], frames[i + 1]))
        for i in range(p.bound + 1):
            ctx.check_cancelled()
            s.push()
            s.add(z3.Not(at(phi, i, frames)))
            r = s.check()
            if r == z3.sat:
                tr = _trace(s.model(), frames, i + d)
                return Out(_out("refuted", "formal_proof", counterexample=tr, violation_position=i, x_depth=d, bound=p.bound))
            s.pop()
            if r == z3.unknown:
                return Out(_out("unknown", "bounded_check", reason=s.reason_unknown(), bound=p.bound))
        out = Out(_out("unknown", "bounded_check", holds_up_to_bound=p.bound, x_depth=d, counterexample=None))
        out.warnings.append("No violation on paths of the given length (bounded check, not a proof). Paths that deadlock "
                            "before the bound are not explored beyond their end.")
        return out

    # ------------------------------------------------------------------ explicit-state
    @algorithm("fsm_reachability", inputs=FSMInputs, capabilities=["state_space_exploration", "reachability_analysis",
               "safety_verification", "deadlock_detection"], backend="breadth-first search", complexity="O(|S| + |T|)")
    def fsm_reachability(self, p: FSMInputs, ctx) -> Out:
        """Explicit-state BFS over a finite-state machine: safety violations with shortest counterexample paths, deadlocks."""
        sset = set(p.states)
        if len(sset) != len(p.states):
            raise InputValidationError("duplicate state names")
        adj: dict[str, list[tuple[str, str | None]]] = {s: [] for s in p.states}
        for t in p.transitions:
            a, b = t[0], t[1]
            if a not in sset or b not in sset:
                raise InputValidationError(f"transition references unknown state: {t}")
            adj[a].append((b, t[2] if len(t) > 2 else None))
        for s0 in p.initial:
            if s0 not in sset:
                raise InputValidationError(f"unknown initial state {s0}")
        inv = parse_formula(p.invariant) if p.invariant is not None else None
        props = sorted({a for v in p.labels.values() for a in v} | ({v for v, _ in _vars_in(inv)} if inv else set()))

        def holds(s: str) -> bool:
            if s in p.bad_states:
                return False
            if inv is None:
                return True
            lab = set(p.labels.get(s, []))
            return bool(_eval(inv, {a: a in lab for a in props}))

        parent: dict[str, tuple[str | None, str | None]] = {}
        q = deque()
        for s0 in p.initial:
            if s0 not in parent:
                parent[s0] = (None, None)
                q.append(s0)
        violations, deadlocks = [], []
        while q:
            s = q.popleft()
            if len(parent) % 5000 == 0:
                ctx.check_cancelled()
            if not holds(s):
                violations.append(s)
            if not adj[s]:
                deadlocks.append(s)
            for nxt, lab in adj[s]:
                if nxt not in parent:
                    parent[nxt] = (s, lab)
                    q.append(nxt)

        def path(s: str) -> list[dict[str, Any]]:
            out = []
            cur: str | None = s
            while cur is not None:
                prev, lab = parent[cur]
                out.append({"state": cur, "via": lab})
                cur = prev
            return out[::-1]

        cex = path(violations[0]) if violations else None
        failed = bool(violations) or (p.check_deadlock and bool(deadlocks))
        o = _out("refuted" if failed else "proved", "formal_proof", reachable_states=len(parent), total_states=len(sset),
                 unreachable=sorted(sset - set(parent))[:1000], violating_states=violations[:1000],
                 counterexample=cex, deadlocks=deadlocks[:1000],
                 deadlock_counterexample=path(deadlocks[0]) if deadlocks and p.check_deadlock else None,
                 method="exhaustive breadth-first search (shortest counterexample)")
        out = Out(o)
        out.visualizations.append(viz.network("Reachable state graph",
                                              [{"id": s, "label": s, "group": "violation" if s in violations else "ok"} for s in list(parent)[:2000]],
                                              [{"source": a, "target": b} for a in list(parent)[:2000] for b, _ in adj[a]], directed=True))
        return out

    @algorithm("ctl_check", inputs=CTLInputs, capabilities=["ctl_model_checking", "temporal_logic", "kripke_structures"],
               backend="fixpoint labelling (EX, EU, EG)", complexity="O(|f| * (|S| + |T|))",
               references=["Clarke, Emerson, Sistla 1986"])
    def ctl_check(self, p: CTLInputs, ctx) -> Out:
        """CTL model checking on an explicit Kripke structure by fixpoint computation; reports satisfying states."""
        idx = {s: i for i, s in enumerate(p.states)}
        n = len(idx)
        succ: list[list[int]] = [[] for _ in range(n)]
        pred: list[list[int]] = [[] for _ in range(n)]
        for a, b in p.transitions:
            if a not in idx or b not in idx:
                raise InputValidationError(f"transition references unknown state: {(a, b)}")
            succ[idx[a]].append(idx[b])
            pred[idx[b]].append(idx[a])
        dead = [i for i in range(n) if not succ[i]]
        if dead:
            if p.deadlock == "error":
                raise InputValidationError(f"Kripke structure is not total; deadlocks: {[p.states[i] for i in dead[:10]]}")
            for i in dead:
                succ[i].append(i)
                pred[i].append(i)
        lab = {a: np.zeros(n, bool) for v in p.labels.values() for a in v}
        for s, props in p.labels.items():
            if s not in idx:
                raise InputValidationError(f"label for unknown state {s}")
            for a in props:
                lab[a][idx[s]] = True
        f = parse_formula(p.formula)

        def ex(x: np.ndarray) -> np.ndarray:
            r = np.zeros(n, bool)
            for i in np.flatnonzero(x):
                for j in pred[i]:
                    r[j] = True
            return r

        def eu(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            r = b.copy()
            q = deque(np.flatnonzero(b).tolist())
            while q:
                i = q.popleft()
                for j in pred[i]:
                    if not r[j] and a[j]:
                        r[j] = True
                        q.append(j)
            return r

        def eg(a: np.ndarray) -> np.ndarray:
            r = a.copy()
            cnt = np.array([sum(1 for j in succ[i] if r[j]) for i in range(n)])
            q = deque(i for i in range(n) if r[i] and cnt[i] == 0)
            while q:
                i = q.popleft()
                if not r[i]:
                    continue
                r[i] = False
                for j in pred[i]:
                    if r[j]:
                        cnt[j] -= 1
                        if cnt[j] == 0:
                            q.append(j)
            return r

        T = np.ones(n, bool)

        def sat(a: Any) -> np.ndarray:
            ctx.check_cancelled()
            tag = a[0]
            if tag == "const":
                if not isinstance(a[1], bool):
                    raise InputValidationError("CTL formulas are over Boolean atomic propositions")
                return T.copy() if a[1] else ~T
            if tag == "var":
                return lab.get(a[1], np.zeros(n, bool)).copy()
            args = a[1]
            if tag == "not":
                return ~sat(args[0])
            if tag == "and":
                return sat(args[0]) & sat(args[1])
            if tag == "or":
                return sat(args[0]) | sat(args[1])
            if tag == "->":
                return ~sat(args[0]) | sat(args[1])
            if tag == "<->":
                return sat(args[0]) == sat(args[1])
            if tag == "xor":
                return sat(args[0]) != sat(args[1])
            if tag == "EX":
                return ex(sat(args[0]))
            if tag == "AX":
                return ~ex(~sat(args[0]))
            if tag == "EU":
                return eu(sat(args[0]), sat(args[1]))
            if tag == "EF":
                return eu(T, sat(args[0]))
            if tag == "AG":
                return ~eu(T, ~sat(args[0]))
            if tag == "EG":
                return eg(sat(args[0]))
            if tag == "AF":
                return ~eg(~sat(args[0]))
            if tag == "AU":
                x, y = sat(args[0]), sat(args[1])
                return ~(eu(~y, ~x & ~y) | eg(~y))
            raise InputValidationError(f"operator {tag} is not allowed in CTL formulas")

        res = sat(f)
        init = [idx[s] for s in p.initial if s in idx]
        if len(init) != len(p.initial):
            raise InputValidationError("unknown initial state")
        holds = bool(all(res[i] for i in init))
        out = Out(_out("proved" if holds else "refuted", "formal_proof", holds=holds,
                       satisfying_states=[p.states[i] for i in np.flatnonzero(res)][:10000],
                       failing_initial_states=[p.states[i] for i in init if not res[i]],
                       deadlocks_completed_with_self_loops=[p.states[i] for i in dead][:1000]))
        if dead:
            out.warnings.append(f"{len(dead)} deadlock state(s) were given self-loops to make the structure total.")
        return out

    # ------------------------------------------------------------------ probabilistic
    @algorithm("dtmc_reachability", inputs=DTMCInputs, capabilities=["probabilistic_model_checking", "markov_chains",
               "reachability_probability"], backend="numpy/scipy (graph precomputation + linear solve; matrix powers)",
               complexity="O(|S|^3) unbounded (dense), O(bound * |T|) bounded")
    def dtmc_reachability(self, p: DTMCInputs, ctx) -> Out:
        """Reachability probabilities P(F target) / P(avoid U<=n target) for a discrete-time Markov chain."""
        from scipy import sparse
        from scipy.sparse import linalg as spla

        idx = {s: i for i, s in enumerate(p.states)}
        n = len(idx)
        rows, cols, vals = [], [], []
        for a, b, pr in p.transitions:
            if a not in idx or b not in idx:
                raise InputValidationError(f"transition references unknown state: {(a, b)}")
            if pr < 0 or pr > 1:
                raise InputValidationError(f"probability out of [0, 1]: {(a, b, pr)}")
            rows.append(idx[a])
            cols.append(idx[b])
            vals.append(pr)
        P = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
        rs = np.asarray(P.sum(axis=1)).ravel()
        bad = [p.states[i] for i in range(n) if abs(rs[i] - 1) > 1e-8]
        if bad:
            raise InputValidationError(f"rows must sum to 1 (stochastic matrix); offending states: {bad[:10]}")
        tgt = np.zeros(n, bool)
        for s in p.target:
            if s not in idx:
                raise InputValidationError(f"unknown target state {s}")
            tgt[idx[s]] = True
        avoid = np.zeros(n, bool)
        for s in p.avoid:
            avoid[idx[s]] = True
        avoid &= ~tgt
        if isinstance(p.initial, str):
            if p.initial not in idx:
                raise InputValidationError("unknown initial state")
            init = np.zeros(n)
            init[idx[p.initial]] = 1.0
        else:
            init = np.zeros(n)
            for s, w in p.initial.items():
                init[idx[s]] = w
            if abs(init.sum() - 1) > 1e-8:
                raise InputValidationError("initial distribution must sum to 1")
        if p.bound is not None:
            x = tgt.astype(float)
            for k in range(p.bound):
                if k % 100 == 0:
                    ctx.check_cancelled()
                x = np.where(tgt, 1.0, np.where(avoid, 0.0, P @ x))
            probs, method, evidence = x, f"bounded ({p.bound} steps) value iteration", "numerical"
        else:
            # prob0: states that cannot reach target without passing through avoid
            PT = P.T.tocsr()
            can = tgt.copy()
            q = deque(np.flatnonzero(tgt).tolist())
            while q:
                i = q.popleft()
                for j in PT.indices[PT.indptr[i]:PT.indptr[i + 1]]:
                    if not can[j] and not avoid[j]:
                        can[j] = True
                        q.append(j)
            maybe = can & ~tgt
            probs = tgt.astype(float)
            mi = np.flatnonzero(maybe)
            if mi.size:
                A = sparse.identity(mi.size, format="csc") - P[mi][:, mi].tocsc()
                b = np.asarray(P[mi][:, np.flatnonzero(tgt)].sum(axis=1)).ravel()
                try:
                    sol = spla.spsolve(A, b)
                except RuntimeError as exc:
                    raise InputValidationError(f"singular system: {exc}") from None
                probs[mi] = np.atleast_1d(sol)
            method, evidence = "graph precomputation (prob0) + sparse linear solve", "numerical"
        p_init = float(init @ probs)
        o = _out("unknown", evidence, probability=p_init, state_probabilities=dict(zip(p.states, probs.tolist(), strict=True)),
                 method=method)
        out = Out(o)
        if p.threshold is not None:
            cmp = {">=": p_init >= p.threshold - p.tolerance, ">": p_init > p.threshold + p.tolerance,
                   "<=": p_init <= p.threshold + p.tolerance, "<": p_init < p.threshold - p.tolerance}[p.comparison]
            close = abs(p_init - p.threshold) <= p.tolerance and p.comparison in (">", "<")
            o["verdict"] = "unknown" if close else ("proved" if cmp else "refuted")
            o["property"] = f"P(reach) {p.comparison} {p.threshold}"
        out.check("probabilities_in_range", bool(np.all((probs > -1e-9) & (probs < 1 + 1e-9))), None)
        out.uncertainty.append(UncertaintyEstimate(quantity="reachability_probability", estimate=p_init, std=p.tolerance,
                                                   kind="tolerance", source="numerical", method=method,
                                                   interpretation="Floating-point linear-algebra result; verdicts within the tolerance are reported unknown."))
        return out

    # ------------------------------------------------------------------ SAT
    @algorithm("mdp_reachability", inputs=MDPInputs,
               capabilities=["probabilistic_model_checking", "markov_decision_processes", "reachability_probability",
                             "optimal_scheduler"],
               backend="graph precomputation (prob0E/prob1E, prob0A) + linear programming (scipy HiGHS)",
               complexity="polynomial: O(|S| * |transitions|) graph analysis + one LP over the undecided states",
               references=["Baier & Katoen 2008, Principles of Model Checking, ch. 10.6"],
               assumptions=["Memoryless deterministic schedulers are optimal for (constrained) reachability"])
    def mdp_reachability(self, p: MDPInputs, ctx) -> Out:
        """Maximum or minimum probability, over all schedulers, of reaching the target (avoiding 'avoid' states) in a
        Markov decision process, with an optimal memoryless scheduler that is verified on its induced Markov chain."""
        from scipy.optimize import linprog

        idx = {s: i for i, s in enumerate(p.states)}
        if len(idx) != len(p.states):
            raise InputValidationError("duplicate state names")
        n = len(idx)
        dist: dict[tuple[int, str], dict[int, float]] = {}
        for s_, a, t, pr in p.transitions:
            if s_ not in idx or t not in idx:
                raise InputValidationError(f"transition references unknown state: {(s_, a, t)}")
            if not 0 <= pr <= 1:
                raise InputValidationError(f"probability out of [0, 1]: {(s_, a, t, pr)}")
            d = dist.setdefault((idx[s_], str(a)), {})
            d[idx[t]] = d.get(idx[t], 0.0) + pr
        bad = [(p.states[k[0]], k[1]) for k, d in dist.items() if abs(sum(d.values()) - 1) > 1e-8]
        if bad:
            raise InputValidationError(f"each (state, action) distribution must sum to 1; offending: {bad[:10]}")
        for name in [*p.target, *p.avoid, p.initial]:
            if name not in idx:
                raise InputValidationError(f"unknown state {name}")
        tgt = np.zeros(n, bool)
        tgt[[idx[s_] for s_ in p.target]] = True
        avoid = np.zeros(n, bool)
        avoid[[idx[s_] for s_ in p.avoid]] = True
        avoid &= ~tgt
        actions: list[list[tuple[str, dict[int, float]]]] = [[] for _ in range(n)]
        for (i, a), d in sorted(dist.items()):
            actions[i].append((a, {t: q for t, q in d.items() if q > 0}))
        for i in range(n):
            if tgt[i] or avoid[i] or not actions[i]:  # absorbing for the property (no choice matters)
                actions[i] = [("_absorb", {i: 1.0})]

        def fix(f, start):
            cur = start
            while True:
                ctx.check_cancelled()
                nxt = f(cur)
                if (nxt == cur).all():
                    return cur
                cur = nxt

        def exists_action(s_set, pred):
            return np.array([any(pred(d) for _, d in actions[i]) for i in range(n)]) & s_set

        if p.objective == "max":
            # prob0E: states from which no scheduler reaches the target
            can = fix(lambda R: R | exists_action(~avoid, lambda d: any(R[t] for t in d)), tgt.copy())
            zero = ~can
            # prob1E (Baier & Katoen, Alg. 45): states where some scheduler reaches the target almost surely
            U = can.copy()
            while True:
                Uc = U.copy()
                R = fix(lambda R, Uc=Uc: R | exists_action(Uc & ~tgt, lambda d: all(Uc[t] for t in d) and any(R[t] for t in d)),
                        tgt.copy())
                if (R == U).all():
                    break
                U = R
            one = U
        else:
            # prob0A complement: states from which every scheduler reaches the target with positive probability
            pos = fix(lambda R: R | (np.array([all(any(R[t] for t in d) for _, d in actions[i]) for i in range(n)])
                                     & ~avoid), tgt.copy())
            zero = ~pos
            one = tgt.copy()
        v = np.where(one, 1.0, 0.0)
        maybe = ~zero & ~one
        mi = np.where(maybe)[0]
        if mi.size:
            col = {s_: k for k, s_ in enumerate(mi)}
            rows, data, cols, rhs = [], [], [], []
            r = 0
            for s_ in mi:
                for _, d in actions[s_]:
                    c = sum(q for t, q in d.items() if one[t])
                    coeffs = {col[s_]: 1.0}
                    for t, q in d.items():
                        if maybe[t]:
                            coeffs[col[t]] = coeffs.get(col[t], 0.0) - q
                    sign = -1.0 if p.objective == "max" else 1.0  # max: x - Px >= c ; min: x - Px <= c
                    for k, val in coeffs.items():
                        rows.append(r)
                        cols.append(k)
                        data.append(sign * val)
                    rhs.append(sign * c)
                    r += 1
            from scipy import sparse

            A = sparse.csr_matrix((data, (rows, cols)), shape=(r, mi.size))
            cost = np.ones(mi.size) if p.objective == "max" else -np.ones(mi.size)
            res = linprog(cost, A_ub=A, b_ub=np.array(rhs), bounds=[(0, 1)] * mi.size, method="highs")
            if res.status != 0:
                raise InputValidationError(f"linear program failed: {res.message}")
            v[mi] = np.clip(res.x, 0, 1)
        # optimal memoryless scheduler
        best = {}
        for i in range(n):
            vals = [sum(q * v[t] for t, q in d.items()) for _, d in actions[i]]
            opt = max(vals) if p.objective == "max" else min(vals)
            best[i] = [k for k, x in enumerate(vals) if abs(x - opt) <= 1e-9 * max(1.0, abs(opt)) + 1e-12]
        choice = {i: best[i][0] for i in range(n)}
        if p.objective == "max":  # among value-optimal actions pick ones that make progress towards the target
            layered = tgt.copy()
            todo = (v > 0) & ~tgt
            while todo.any():
                added = False
                for i in np.where(todo)[0]:
                    for k in best[i]:
                        if any(layered[t] for t in actions[i][k][1]):
                            choice[i] = k
                            layered[i] = True
                            todo[i] = False
                            added = True
                            break
                if not added:
                    break
        P = np.zeros((n, n))
        for i in range(n):
            for t, q in actions[i][choice[i]][1].items():
                P[i, t] += q
        induced = _dtmc_reach(np.where(avoid[:, None], np.eye(n), P) if avoid.any() else P, tgt) if n <= 3000 else None
        x0 = float(v[idx[p.initial]])
        o = _out("computed", "numerical_bound", objective=f"P{p.objective}", probability=x0,
                 values={p.states[i]: float(v[i]) for i in range(min(n, 5000))},
                 scheduler={p.states[i]: actions[i][choice[i]][0] for i in range(min(n, 5000))
                            if actions[i][choice[i]][0] != "_absorb"},
                 n_states=n, n_zero=int(zero.sum()), n_one=int(one.sum()), n_lp_variables=int(mi.size))
        if p.threshold is not None:
            holds = {">=": x0 >= p.threshold - 1e-9, ">": x0 > p.threshold + 1e-9, "<=": x0 <= p.threshold + 1e-9,
                     "<": x0 < p.threshold - 1e-9}[p.comparison]
            o["verdict"] = "proved" if holds else "refuted"
            o["evidence_type"] = "exact_numerical_model_checking"
            o["claim"] = f"P{p.objective}(reach target) {p.comparison} {p.threshold}"
        out = Out(o)
        if induced is not None:
            gap = float(np.abs(induced - v).max())
            o["scheduler_value_gap"] = gap
            out.check("scheduler_attains_value", gap < 1e-7, {"max_abs_gap": gap})
        return out

    @algorithm("sat_solve", inputs=SATInputs, capabilities=["sat_solving", "cnf", "cardinality_constraints", "model_enumeration"],
               backend="python-sat (CaDiCaL / Glucose / MiniSat / Lingeling / MapleSAT)", requires=["pysat"],
               complexity="NP-complete")
    def sat_solve(self, p: SATInputs, ctx) -> Out:
        """Solve a CNF formula (DIMACS-style integer literals) with optional cardinality constraints; enumerate models."""
        from pysat.card import CardEnc, EncType
        from pysat.formula import CNF, IDPool
        from pysat.solvers import Solver

        if any(0 in c for c in p.clauses):
            raise InputValidationError("literal 0 is not allowed inside clauses (DIMACS terminator)")
        n_vars = max([abs(x) for c in p.clauses for x in c] + [abs(x) for cc in p.cardinality for x in cc.get("lits", [])] + [0])
        cnf = CNF(from_clauses=[list(c) for c in p.clauses])
        pool = IDPool(start_from=n_vars + 1)
        for cc in p.cardinality:
            lits, bound, kind = cc.get("lits"), cc.get("bound"), cc.get("type", "atmost")
            if not isinstance(lits, list) or not lits or not isinstance(bound, int) or kind not in ("atmost", "atleast", "equals"):
                raise InputValidationError(f"invalid cardinality constraint: {cc}")
            enc = {"atmost": CardEnc.atmost, "atleast": CardEnc.atleast, "equals": CardEnc.equals}[kind]
            e = enc(lits=lits, bound=bound, vpool=pool, encoding=EncType.seqcounter)
            cnf.extend(e.clauses)
        interruptible = p.solver in INTERRUPTIBLE_SAT
        if p.time_limit_s is not None and not interruptible:
            raise InputValidationError(f"solver '{p.solver}' cannot be interrupted, so time_limit_s cannot be enforced; use one "
                                       f"of {', '.join(INTERRUPTIBLE_SAT)}, or run it as a job with process isolation")
        limits = [t for t in (p.time_limit_s, ctx.timeout_s) if t]
        deadline = time.monotonic() + min(limits) if limits else None
        models: list[list[int]] = []
        core = None
        timed_out = False
        with Solver(name=p.solver, bootstrap_with=cnf.clauses) as s:
            done = threading.Event()
            fired = threading.Event()

            def watch() -> None:  # interrupt at the deadline or on cancellation
                while not done.wait(0.05):
                    late = deadline is not None and time.monotonic() >= deadline
                    if late or (ctx.cancel_flag is not None and ctx.cancel_flag.is_set()):
                        fired.set()
                        s.interrupt()
                        return

            watcher = threading.Thread(target=watch, daemon=True) if interruptible else None
            if watcher:
                watcher.start()
            try:
                while len(models) < p.enumerate_models:
                    ctx.check_cancelled()
                    if interruptible:
                        ok = s.solve_limited(assumptions=p.assumptions, expect_interrupt=True)
                        if ok is None:  # interrupted
                            ctx.check_cancelled()
                            timed_out = True
                            break
                    else:
                        ok = s.solve(assumptions=p.assumptions)
                    if not ok:
                        core = s.get_core() if p.assumptions and not models else None
                        break
                    m = [lit for lit in s.get_model() if abs(lit) <= n_vars]
                    models.append(m)
                    if not m:
                        break
                    if fired.is_set():  # the limit passed while this model was found: stop enumerating
                        timed_out = len(models) < p.enumerate_models
                        break
                    s.add_clause([-lit for lit in m])
            finally:
                done.set()
                if watcher:
                    watcher.join()
            stats = s.accum_stats()
        sat = bool(models)
        result = "SAT" if sat else ("UNKNOWN" if timed_out else "UNSAT")
        verdict = {"SAT": "proved", "UNSAT": "refuted", "UNKNOWN": "unknown"}[result]
        valid = all(all(any(lit in set(m) for lit in c) for c in p.clauses) for m in models)
        out = Out(_out(verdict, "formal_proof", result=result,
                       claim="formula is satisfiable", model=models[0] if models else None, models=models,
                       n_models_found=len(models), exhaustive=not timed_out and len(models) < p.enumerate_models,
                       n_vars=n_vars, n_clauses=len(cnf.clauses), unsat_core_assumptions=core if result == "UNSAT" else None,
                       solver=p.solver, stats=stats, timed_out=timed_out))
        out.check("models_satisfy_clauses", valid, None)
        if timed_out:
            out.warnings.append(f"time limit of {min(limits):g} s reached: " + (
                "satisfiability is undecided" if not sat else "model enumeration stopped early"))
        if ctx.timeout_s and not interruptible:
            out.warnings.append(f"solver '{p.solver}' cannot be interrupted: the {ctx.timeout_s:g} s timeout is enforced only "
                                "when the job runs with process isolation")
        return out

    # ------------------------------------------------------------------ empirical
    @algorithm("property_test", inputs=PropertyTestInputs, capabilities=["property_based_testing", "random_testing",
               "counterexample_search"], backend="seeded random sampling + boundary values + greedy shrinking",
               deterministic=False, assumptions=["Absence of counterexamples is EMPIRICAL evidence only"])
    def property_test(self, p: PropertyTestInputs, ctx) -> Out:
        """Randomized (hypothesis-style) testing of a property over bounded domains; EMPIRICAL, not a proof."""
        rng = ctx.rng()
        prop = parse_formula(p.property)
        pre = parse_formula(p.precondition) if p.precondition is not None else None
        names = list(p.variables)
        for v in {n for n, _ in _vars_in(prop)} | ({n for n, _ in _vars_in(pre)} if pre else set()):
            if v not in p.variables:
                raise InputValidationError(f"undeclared variable '{v}'")
        for nm, d in p.variables.items():
            if d.min > d.max:
                raise InputValidationError(f"empty domain for {nm}")

        def sample() -> dict[str, Any]:
            env = {}
            for nm, d in p.variables.items():
                if d.type == "bool":
                    env[nm] = bool(rng.integers(0, 2))
                elif d.type == "int":
                    env[nm] = int(rng.integers(math.ceil(d.min), math.floor(d.max) + 1))
                else:
                    env[nm] = float(rng.uniform(d.min, d.max))
            return env

        def edge_values(d: DomainSpec) -> list[Any]:
            if d.type == "bool":
                return [False, True]
            vals = [d.min, d.max] + ([0] if d.min <= 0 <= d.max else []) + ([1, -1] if d.min <= -1 and d.max >= 1 else [])
            return sorted({int(v) if d.type == "int" else float(v) for v in vals})

        def check(env: dict[str, Any]) -> bool | None:
            try:
                if pre is not None and not _eval(pre, env):
                    return None
                return bool(_eval(prop, env))
            except (ZeroDivisionError, OverflowError, ValueError):
                return False

        cases: list[dict[str, Any]] = []
        if p.include_boundaries:
            grids = [edge_values(p.variables[nm]) for nm in names]
            total = int(np.prod([len(g) for g in grids]))
            if total <= 4096:
                import itertools

                cases += [dict(zip(names, combo, strict=True)) for combo in itertools.product(*grids)]
        n_tested = n_discarded = 0
        cex = None
        for i in range(len(cases) + p.n_samples):
            if i % 1000 == 0:
                ctx.check_cancelled()
            env = cases[i] if i < len(cases) else sample()
            r = check(env)
            if r is None:
                n_discarded += 1
                continue
            n_tested += 1
            if not r:
                cex = env
                break
        shrunk = None
        if cex is not None and p.shrink:
            cur = dict(cex)
            improved, budget = True, 20_000
            while improved and budget > 0:
                improved = False
                budget -= 1
                for nm, d in p.variables.items():
                    if d.type == "bool":
                        continue
                    target = min(max(0, d.min), d.max)
                    for cand in (target, cur[nm] - (cur[nm] - target) / 2, cur[nm] - math.copysign(1, cur[nm] - target)):
                        cand = int(round(cand)) if d.type == "int" else float(cand)
                        if abs(cand - target) >= abs(cur[nm] - target) or not (d.min <= cand <= d.max):
                            continue
                        trial = {**cur, nm: cand}
                        if check(trial) is False:
                            cur, improved = trial, True
                            break
            shrunk = cur
        o = _out("refuted" if cex else "unknown", "empirical_test", label="EMPIRICAL", n_tested=n_tested,
                 n_discarded_by_precondition=n_discarded, counterexample=cex, shrunk_counterexample=shrunk)
        out = Out(o)
        out.warnings.append("EMPIRICAL test, not a formal proof: passing samples do not establish the property for all inputs."
                            if cex is None else "A concrete counterexample refutes the property (re-checked by direct evaluation).")
        if n_tested == 0:
            out.warnings.append("no test case satisfied the precondition")
        out.check("enough_tests", n_tested >= min(100, p.n_samples), n_tested, severity="warning")
        return out

    @algorithm("linear_consistency", inputs=LinearConsistencyInputs, capabilities=["linear_arithmetic", "consistency_checking",
               "infeasibility_explanation"], backend="z3 (exact rational LRA/LIA) cross-checked with scipy.optimize.linprog",
               requires=["z3"])
    def linear_consistency(self, p: LinearConsistencyInputs, ctx) -> Out:
        """Decide consistency of linear constraints exactly; give a witness or a minimal conflicting subset."""
        import z3
        from scipy.optimize import linprog

        variables = {v: ("int" if p.integer else "real") for v in p.variables}
        env = _declare(variables)
        asts = [parse_formula(c) for c in p.constraints]
        cons = []
        for i, a in enumerate(asts):
            e = _z3_bool(_to_z3(a, env), f"constraint {i}")
            if a[0] not in ("<=", ">=", "==", "<", ">"):
                raise InputValidationError(f"constraint {i} is not a single linear (in)equality")
            cons.append(e)
        # linearity check and coefficient extraction (exact, verified with z3)
        def num(k: int) -> Any:
            return z3.IntVal(k) if p.integer else z3.RealVal(k)

        rows = []
        for i, a in enumerate(asts):
            lhs = _to_z3(a[1][0], env) - _to_z3(a[1][1], env)
            const = z3.simplify(z3.substitute(lhs, *[(env[w], num(0)) for w in p.variables]))
            coef = [z3.simplify(z3.substitute(lhs, *[(env[w], num(1 if w == v else 0)) for w in p.variables]) - const)
                    for v in p.variables]
            lin = const + sum((c * env[v] for c, v in zip(coef, p.variables, strict=True)), num(0))
            chk = z3.Solver()
            chk.set("timeout", p.timeout_ms)
            chk.add(lhs != lin)
            if chk.check() != z3.unsat:
                raise InputValidationError(f"constraint {i} is not linear: {p.constraints[i]}")
            rows.append(([float(_py_value(c)) for c in coef], float(_py_value(const)), a[0]))
        s = z3.Solver()
        s.set("timeout", p.timeout_ms)
        tr = [z3.Bool(f"__k{i}") for i in range(len(cons))]
        for c, t in zip(cons, tr, strict=True):
            s.assert_and_track(c, t)
        r = s.check()
        o: dict[str, Any]
        if r == z3.sat:
            o = _out("proved", "formal_proof", consistent=True, witness=_model_dict(s.model(), env))
        elif r == z3.unsat:
            core = sorted(int(str(c)[3:]) for c in s.unsat_core())
            # minimize the core greedily (deletion-based)
            keep = list(core)
            for i in list(core):
                trial = [j for j in keep if j != i]
                s2 = z3.Solver()
                s2.set("timeout", p.timeout_ms)
                s2.add(*[cons[j] for j in trial])
                if s2.check() == z3.unsat:
                    keep = trial
            o = _out("refuted", "formal_proof", consistent=False, minimal_conflict=[p.constraints[i] for i in keep],
                     minimal_conflict_indices=keep)
        else:
            o = _out("unknown", "formal_proof", consistent=None, reason=s.reason_unknown())
        # numerical cross-check (LP feasibility, strict inequalities relaxed)
        A_ub, b_ub, A_eq, b_eq = [], [], [], []
        for coef, const, op in rows:
            if op in ("<=", "<"):
                A_ub.append(coef)
                b_ub.append(-const)
            elif op in (">=", ">"):
                A_ub.append([-c for c in coef])
                b_ub.append(const)
            else:
                A_eq.append(coef)
                b_eq.append(-const)
        lp = linprog(np.zeros(len(p.variables)), A_ub=A_ub or None, b_ub=b_ub or None, A_eq=A_eq or None, b_eq=b_eq or None,
                     bounds=[(None, None)] * len(p.variables), method="highs",
                     integrality=np.ones(len(p.variables)) if p.integer else None)
        o["numerical_cross_check"] = {"lp_feasible": bool(lp.status == 0), "status": lp.message, "evidence_type": "numerical"}
        out = Out(o)
        agree = o.get("consistent") is None or o["consistent"] == (lp.status == 0) or any(op in ("<", ">") for *_, op in rows)
        out.check("exact_and_numerical_agree", agree, o["numerical_cross_check"], severity="warning")
        return out
