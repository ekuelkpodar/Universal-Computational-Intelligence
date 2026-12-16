"""Native reader for Vensim ``.mdl`` text models (a subset), producing a stock-flow model definition.

No Python code is generated or executed: each equation is translated textually and later compiled by the
AST-whitelist parser in :mod:`ucip.core.expressions`. Supported: ``INTEG`` stocks, constants, auxiliaries,
lookups (standalone tables and ``WITH LOOKUP``), ``IF THEN ELSE`` with ``:AND:``/``:OR:``/``:NOT:``,
``MIN``/``MAX``/``ABS``/``EXP``/``LN``/``SQRT``, ``STEP``/``RAMP``/``PULSE``, ``DELAY1``/``DELAY3`` as the whole
right-hand side (material delays), and the control section (``INITIAL TIME``, ``FINAL TIME``, ``TIME STEP``,
``SAVEPER``). Anything else (subscripts, macros, ``SMOOTH``, data functions…) is rejected with an error naming the
equation, never silently dropped.
"""

from __future__ import annotations

import re
from typing import Any

from ucip.core.errors import InputValidationError

MAX_EQUATIONS = 2000
RESERVED = {"t", "pi", "e", "i", "oo", "inf", "and", "or", "not", "if_then_else"}
CONTROL = {"initial_time", "final_time", "time_step", "saveper"}
UNSUPPORTED = ["SMOOTH", "SMOOTHI", "SMOOTH3", "SMOOTH3I", "DELAY", "DELAYN", "DELAY1I", "DELAY3I", "DELAY FIXED", "TREND",
               "FORECAST", "RANDOM", "GET", "INITIAL", "ACTIVE INITIAL", "SAMPLE IF TRUE", "ZIDZ", "XIDZ", "INTEGER",
               "MODULO", "QUANTUM", "PULSE TRAIN", "VECTOR", "SUM", "PROD", "ALLOCATE", "TIME BASE", "LOOKUP INVERT",
               "LOOKUP AREA", "LOOKUP EXTRAPOLATE", "LOOKUP FORWARD", "LOOKUP BACKWARD", "NPV", "GAME", "TABBED ARRAY"]
FUNCS = {"MIN": "Min", "MAX": "Max", "ABS": "abs", "EXP": "exp", "LN": "log", "SQRT": "sqrt", "SIN": "sin", "COS": "cos",
         "TAN": "tan", "ARCTAN": "atan", "ARCSIN": "asin", "ARCCOS": "acos", "SINH": "sinh", "COSH": "cosh", "TANH": "tanh",
         "STEP": "STEP", "RAMP": "RAMP", "PULSE": "PULSE"}


def norm(name: str) -> str:
    """Vensim names are case-insensitive and treat spaces and underscores alike."""
    s = name.strip().strip('"').lower()
    s = re.sub(r"[\s_]+", "_", s)
    s = re.sub(r"[^0-9a-z_]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s or s[0].isdigit() or s in RESERVED:
        s = "v_" + s
    return s


def _split_top(text: str, sep: str = ",") -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [p.strip() for p in out]


def _call_args(text: str, func: str) -> list[str] | None:
    """If ``text`` is exactly ``func( ... )`` return its top-level arguments."""
    m = re.match(rf"^\s*{func}\s*\(", text, flags=re.IGNORECASE)
    if not m:
        return None
    depth, start = 0, m.end() - 1
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                if text[i + 1:].strip():
                    return None
                return _split_top(text[start + 1:i])
    raise InputValidationError(f"unbalanced parentheses in '{text[:60]}'")


def _table(text: str, owner: str) -> dict[str, list[float]]:
    """Parse lookup points ``[(xmin,ymin)-(xmax,ymax)],(x1,y1),(x2,y2),...`` (range part optional)."""
    body = re.sub(r"\[[^\]]*\]", "", text)  # the plotting range and optional reference lines
    pts = re.findall(r"\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)", body)
    if len(pts) < 2:
        raise InputValidationError(f"'{owner}': lookup needs at least two (x, y) points")
    try:
        return {"x": [float(a) for a, _ in pts], "y": [float(b) for _, b in pts]}
    except ValueError:
        raise InputValidationError(f"'{owner}': bad lookup point") from None


def parse_mdl(text: str) -> dict[str, Any]:
    """Translate Vensim .mdl text into ``{"model": <StockFlowModel dict>, "renamed": {...}, "notes": [...]}``."""
    text = text.replace("\r\n", "\n").replace("{UTF-8}", "")
    text = text.split("\\\\\\---///", 1)[0]  # sketch information follows this marker
    if ":MACRO:" in text.upper():
        raise InputValidationError("Vensim macros are not supported")
    chunks = [c for c in text.split("|") if c.strip()]
    if len(chunks) > MAX_EQUATIONS:
        raise InputValidationError(f"model has more than {MAX_EQUATIONS} equations")
    eqs: list[tuple[str, str, str]] = []  # (original name, kind, body)
    for c in chunks:
        eq = c.split("~", 1)[0].strip()
        lines = [ln for ln in eq.splitlines() if not ln.strip().startswith("*") and not re.match(r"^\s*\.\w", ln)]
        eq = "\n".join(lines).strip()
        if not eq:
            continue
        if re.match(r"^[^=(]*\[", eq):
            raise InputValidationError(f"subscripted (array) variables are not supported: '{eq[:60]}'")
        if re.match(r"^[^=(]+:", eq) and "=" not in eq.split(":", 1)[0]:
            raise InputValidationError(f"unsupported equation form: '{eq[:60]}'")
        m = re.match(r"^([^=(]+?)\s*\(\s*(.*)\)\s*$", eq, flags=re.S)
        if "=" not in eq.split("(", 1)[0] and m:
            eqs.append((m.group(1).strip(), "table", m.group(2)))
            continue
        if "=" not in eq:
            raise InputValidationError(f"cannot read equation '{eq[:60]}'")
        lhs, rhs = eq.split("=", 1)
        if lhs.strip().endswith((":", "<", ">")) or rhs.startswith("="):
            raise InputValidationError(f"unsupported equation form: '{eq[:60]}'")
        eqs.append((lhs.strip(), "eq", " ".join(rhs.split())))
    names = {norm(n): n for n, _, _ in eqs}
    if len(names) != len(eqs):
        dup = sorted({norm(n) for n, _, _ in eqs if sum(norm(m) == norm(n) for m, _, _ in eqs) > 1})
        raise InputValidationError(f"duplicate variable names after normalisation: {dup}")
    # patterns to find multi-word names inside expressions, longest first
    pats = sorted(((n, orig) for n, orig in names.items()), key=lambda kv: -len(kv[1]))
    name_res = []
    for n, orig in pats:
        words = [re.escape(w) for w in re.split(r"[\s_]+", orig.strip().strip('"')) if w]
        if words:
            name_res.append((n, re.compile(r'(?<![\w"])"?' + r"[\s_]+".join(words) + r'"?(?![\w"])', re.IGNORECASE)))
    tables = {norm(n) for n, k, _ in eqs if k == "table"}

    def expr(rhs: str, owner: str) -> str:
        t = rhs
        for u in UNSUPPORTED:
            if re.search(r"(?<![\w])" + r"\s+".join(u.split()) + r"\s*\(", t, flags=re.IGNORECASE):
                raise InputValidationError(f"'{owner}': Vensim function {u} is not supported by this importer")
        if re.search(r"\bINTEG\s*\(|\bWITH\s+LOOKUP\b|\bDELAY[13]\s*\(", t, flags=re.IGNORECASE):
            raise InputValidationError(f"'{owner}': INTEG, WITH LOOKUP and DELAY1/DELAY3 must form the whole equation")
        t = re.sub(r"\bIF\s+THEN\s+ELSE\s*\(", "if_then_else(", t, flags=re.IGNORECASE)
        t = re.sub(r":AND:", " and ", t, flags=re.IGNORECASE)
        t = re.sub(r":OR:", " or ", t, flags=re.IGNORECASE)
        t = re.sub(r":NOT:", " not ", t, flags=re.IGNORECASE)
        t = t.replace("<>", "!=")
        t = re.sub(r"(?<![<>=!])=(?!=)", "==", t)
        placeholders: dict[str, str] = {}
        for i, (n, rx) in enumerate(name_res):
            key = f"__v{i}__"

            def sub(_m, key=key, n=n):
                placeholders[key] = n
                return key

            t = rx.sub(sub, t)
        t = re.sub(r"(?<![\w])Time(?![\w])", "t", t, flags=re.IGNORECASE)  # after names like "time to adjust"
        for fn, rep in FUNCS.items():
            t = re.sub(rf"(?<![\w]){fn}\s*\(", f"{rep}(", t, flags=re.IGNORECASE)
        if '"' in t:
            raise InputValidationError(f"'{owner}': unresolved quoted name in '{rhs[:60]}'")
        for key, n in placeholders.items():
            t = t.replace(key, n)
        no_numbers = re.sub(r"(?<![\w.])\d*\.?\d+(?:[eE][+-]?\d+)?", " ", t)
        leftover = [w for w in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", no_numbers)
                    if w not in names and w not in FUNCS.values() and w not in ("t", "and", "or", "not", "if_then_else")]
        if leftover:
            raise InputValidationError(f"'{owner}': unknown names or functions {sorted(set(leftover))[:5]}")
        return t

    def number(s: str) -> float | None:
        try:
            return float(s)
        except ValueError:
            return None

    control: dict[str, str] = {}
    stocks: list[dict[str, Any]] = []
    auxes: dict[str, str] = {}
    params: dict[str, float] = {}
    lookups: dict[str, dict[str, list[float]]] = {}
    delays: list[dict[str, Any]] = []
    notes: list[str] = []
    for orig, kind, body in eqs:
        n = norm(orig)
        if kind == "table":
            lookups[n] = _table(body, orig)
            continue
        if n in CONTROL:
            control[n] = body
            continue
        if (a := _call_args(body, "INTEG")) is not None:
            if len(a) != 2:
                raise InputValidationError(f"'{orig}': INTEG takes (rate, initial value)")
            init = number(a[1])
            stocks.append({"name": n, "rate": expr(a[0], orig), "initial": init if init is not None else expr(a[1], orig)})
            continue
        m = re.match(r"^WITH\s+LOOKUP\s*\((.*)\)\s*$", body, flags=re.IGNORECASE | re.S)
        if m:
            arg, _, tbl = m.group(1).partition(",")
            lookups[f"{n}_lookup"] = _table(tbl, orig)
            auxes[n] = f"{n}_lookup({expr(arg, orig)})"
            continue
        for fn, order in (("DELAY1", 1), ("DELAY3", 3)):
            if (a := _call_args(body, fn)) is not None:
                if len(a) != 2:
                    raise InputValidationError(f"'{orig}': {fn} takes (input, delay time)")
                dt = number(a[1])
                delays.append({"name": n, "input": expr(a[0], orig), "delay_time": dt if dt is not None else expr(a[1], orig),
                               "order": order, "initialize_steady_state": True})
                break
        else:
            v = number(body)
            if v is not None:
                params[n] = v
            else:
                auxes[n] = expr(body, orig)
    if not stocks:
        raise InputValidationError("no stocks (INTEG equations) found")
    # lookups are called like functions; make sure the expressions call them rather than use them as values
    for n in lookups:
        if n in auxes or n in params:
            raise InputValidationError(f"'{n}' is both a lookup and a variable")
    for n in tables:
        for e in auxes.values():
            if re.search(rf"\b{n}\b(?!\s*\()", e):
                raise InputValidationError(f"lookup '{n}' used without an argument")

    def ctrl(key: str, default: float) -> float:
        if key not in control:
            return default
        v = number(control[key])
        if v is None:
            ref = norm(control[key])
            if ref in control and number(control[ref]) is not None:
                return float(number(control[ref]))
            raise InputValidationError(f"control value {key} must be a number (got '{control[key]}')")
        return v

    start, stop, dt = ctrl("initial_time", 0.0), ctrl("final_time", 100.0), ctrl("time_step", 1.0)
    save = ctrl("saveper", dt)
    ratio = save / dt
    save_every = max(1, int(round(ratio)))
    if abs(ratio - save_every) > 1e-9:
        notes.append(f"SAVEPER {save} is not a multiple of TIME STEP {dt}; output saved every {save_every * dt}")
    # stock rates: turn '+a - b' sums of variables into flows between stocks, otherwise one net-rate flow per stock
    flows: dict[str, dict[str, Any]] = {}
    for st in stocks:
        terms = re.findall(r"([+-]?)\s*([A-Za-z_][A-Za-z_0-9]*)\s*(?=[+-]|$)", st["rate"])
        rebuilt = "".join(f"{s or '+'}{v}" for s, v in terms).lstrip("+")
        compact = re.sub(r"\s+", "", st["rate"]).lstrip("+")
        convertible = terms and rebuilt == compact and all(v in auxes for _, v in terms)
        if convertible:
            for sgn, v in terms:
                f = flows.setdefault(v, {"name": v, "rate": auxes[v], "source": None, "target": None})
                end = "source" if sgn == "-" else "target"
                if f[end] is not None:
                    convertible = False
                    break
                f[end] = st["name"]
        if not convertible:
            for _, v in terms:  # undo partial conversion for this stock
                if v in flows:
                    for end in ("source", "target"):
                        if flows[v][end] == st["name"]:
                            flows[v][end] = None
            flows[f"{st['name']}_net_rate"] = {"name": f"{st['name']}_net_rate", "rate": st["rate"], "source": None,
                                               "target": st["name"]}
            notes.append(f"stock '{st['name']}': rate kept as one net flow '{st['name']}_net_rate'")
    flow_list = [f for f in flows.values() if f["source"] or f["target"]]
    for f in flow_list:
        auxes.pop(f["name"], None)
    model = {
        "name": "Vensim model",
        "stocks": [{"name": s["name"], "initial": s["initial"]} for s in stocks],
        "flows": flow_list,
        "auxiliaries": [{"name": k, "expression": v} for k, v in auxes.items()],
        "delays": delays,
        "parameters": params,
        "lookups": lookups,
        "time": {"start": start, "stop": stop, "dt": dt, "save_every": save_every},
    }
    renamed = {orig: norm(orig) for orig, _, _ in eqs if norm(orig) not in CONTROL}
    return {"model": model, "renamed": renamed, "notes": notes}
