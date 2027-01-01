"""JagX AI 2.9 - Native exact mathematics, algebra, calculus, statistics, and unit converter.
100% deterministic pure Python (safe AST evaluator — never uses raw eval()).
"""
from __future__ import annotations

import ast
import cmath
import math
import operator
import re
from typing import Any, Dict, List, Optional, Tuple

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "sqrt": math.sqrt, "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
    "log": math.log, "ln": math.log, "log10": math.log10, "log2": math.log2,
    "exp": math.exp, "abs": abs, "round": round,
    "floor": math.floor, "ceil": math.ceil,
    "factorial": lambda x: math.factorial(int(x)),
    "gcd": lambda a, b: math.gcd(int(a), int(b)),
    "lcm": lambda a, b: math.lcm(int(a), int(b)),
    "comb": lambda n, k: math.comb(int(n), int(k)),
    "perm": lambda n, k: math.perm(int(n), int(k)),
    "deg": math.degrees, "rad": math.radians,
}

_SAFE_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval_ast(node: ast.AST, vars_map: Optional[Dict[str, float]] = None) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, vars_map)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        n = node.id.lower()
        if vars_map and n in vars_map:
            return vars_map[n]
        if n in _SAFE_CONSTS:
            return _SAFE_CONSTS[n]
        raise ValueError(f"Unknown symbol: {node.id}")
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_ast(node.left, vars_map)
        right = _eval_ast(node.right, vars_map)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return float(_SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_ast(node.operand, vars_map)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id.lower()
        if fn not in _SAFE_FUNCS:
            raise ValueError(f"Function not allowed: {fn}")
        args = [_eval_ast(a, vars_map) for a in node.args]
        if fn == "factorial" and args and args[0] > 170:
            raise ValueError("Factorial input exceeds safe limit (170)")
        return float(_SAFE_FUNCS[fn](*args))
    raise ValueError("Unsupported expression")


def normalize_expr(expr: str) -> str:
    s = expr.strip()
    s = s.replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-")
    s = s.replace("π", "pi")
    # Handle implicit multiplication: 2x -> 2*x, 2( -> 2*(, )( -> )*(
    s = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"\)\s*\(", r")*(", s)
    return s


def safe_eval_expr(expr: str, vars_map: Optional[Dict[str, float]] = None) -> float:
    cleaned = normalize_expr(expr)
    tree = ast.parse(cleaned, mode="eval")
    return _eval_ast(tree, vars_map)


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-10 and abs(v) < 1e15:
        return str(int(round(v)))
    return f"{v:.8g}"


def _prime_factors(n: int) -> List[int]:
    factors: List[int] = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        factors.append(n)
    return factors


def _solve_quadratic_text(text: str) -> Optional[Dict[str, Any]]:
    # Match patterns like "solve 2x^2 + 3x - 5 = 0" or "x^2 - 5x + 6 = 0"
    if "x" not in text.lower() or "=" not in text:
        return None
    m = re.search(r"([\-+0-9.\s*x^()]+)=([\-+0-9.\s*x^()]+)", text, re.I)
    if not m:
        return None
    lhs, rhs = m.group(1), m.group(2)
    try:
        # Evaluate f(x) = lhs - rhs at 3 points to recover exact quadratic coefficients!
        f = lambda xv: safe_eval_expr(f"({lhs})-({rhs})", {"x": xv})
        f0, f1, fm1 = f(0.0), f(1.0), f(-1.0)
        c = f0
        a = 0.5 * (f1 + fm1) - f0
        b = 0.5 * (f1 - fm1)
        # Verify degree <= 2 with a 4th point
        if abs(f(2.0) - (a * 4.0 + b * 2.0 + c)) > 1e-6:
            return None
        steps = [f"Rewrite in standard form: f(x) = {_fmt(a)}x² + ({_fmt(b)})x + ({_fmt(c)}) = 0"]
        if abs(a) < 1e-12:
            if abs(b) < 1e-12:
                ans = "Identity (all x)" if abs(c) < 1e-12 else "No solution"
                steps.append(ans)
            else:
                x = -c / b
                ans = f"x = {_fmt(x)}"
                steps.append(f"Linear equation: x = -({_fmt(c)}) / ({_fmt(b)}) = {_fmt(x)}")
            return {"kind": "linear", "result": ans, "steps": steps, "summary": f"**Solution:** `{ans}`"}
        disc = b * b - 4 * a * c
        steps.append(f"Discriminant: D = b² - 4ac = ({_fmt(b)})² - 4({_fmt(a)})({_fmt(c)}) = {_fmt(disc)}")
        if disc >= 0:
            sq = math.sqrt(disc)
            r1 = (-b + sq) / (2 * a)
            r2 = (-b - sq) / (2 * a)
            if abs(disc) < 1e-12:
                ans = f"x = {_fmt(r1)} (double root)"
                steps.append(f"Repeated real root: x = {_fmt(r1)}")
            else:
                ans = f"x₁ = {_fmt(r1)}, x₂ = {_fmt(r2)}"
                steps.append(f"Quadratic formula: x = (-b ± √D) / (2a) → {_fmt(r1)}, {_fmt(r2)}")
        else:
            sq = cmath.sqrt(disc)
            r1 = (-b + sq) / (2 * a)
            r2 = (-b - sq) / (2 * a)
            ans = f"x₁ = {r1.real:.6g} + {abs(r1.imag):.6g}i, x₂ = {r2.real:.6g} - {abs(r2.imag):.6g}i"
            steps.append("D < 0 → complex conjugate roots.")
        return {"kind": "quadratic", "result": ans, "steps": steps, "summary": f"**Solution:** `{ans}`"}
    except Exception:
        return None


_UNIT_LENGTH = {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0, "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344, "mile": 1609.344, "miles": 1609.344}
_UNIT_MASS = {"mg": 1e-6, "g": 0.001, "kg": 1.0, "t": 1000.0, "oz": 0.028349523125, "lb": 0.45359237, "lbs": 0.45359237}
_UNIT_DATA = {"b": 1.0, "byte": 1.0, "bytes": 1.0, "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12, "kib": 1024.0, "mib": 1024.0**2, "gib": 1024.0**3}


def _convert_units(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"convert\s+(-?\d+(?:\.\d+)?)\s*([a-zA-Z°]+)\s+(?:to|in)\s+([a-zA-Z°]+)", text, re.I)
    if not m:
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*([a-zA-Z°]+)\s+(?:to|in)\s+([a-zA-Z°]+)", text, re.I)
    if not m:
        return None
    val = float(m.group(1))
    u1 = m.group(2).lower().lstrip("°")
    u2 = m.group(3).lower().lstrip("°")
    # Temperature
    if u1 in ("c", "celsius") and u2 in ("f", "fahrenheit"):
        res = val * 9 / 5 + 32
        return {"kind": "unit", "result": f"{_fmt(res)} °F", "steps": [f"({val} × 9/5) + 32 = {_fmt(res)}"], "summary": f"`{_fmt(val)} °C` = **`{_fmt(res)} °F`**"}
    if u1 in ("f", "fahrenheit") and u2 in ("c", "celsius"):
        res = (val - 32) * 5 / 9
        return {"kind": "unit", "result": f"{_fmt(res)} °C", "steps": [f"({val} − 32) × 5/9 = {_fmt(res)}"], "summary": f"`{_fmt(val)} °F` = **`{_fmt(res)} °C`**"}
    if u1 in ("c", "celsius") and u2 in ("k", "kelvin"):
        res = val + 273.15
        return {"kind": "unit", "result": f"{_fmt(res)} K", "steps": [f"{val} + 273.15 = {_fmt(res)}"], "summary": f"`{_fmt(val)} °C` = **`{_fmt(res)} K`**"}
    if u1 in ("k", "kelvin") and u2 in ("c", "celsius"):
        res = val - 273.15
        return {"kind": "unit", "result": f"{_fmt(res)} °C", "steps": [f"{val} − 273.15 = {_fmt(res)}"], "summary": f"`{_fmt(val)} K` = **`{_fmt(res)} °C`**"}
    for table, label in [(_UNIT_LENGTH, "length"), (_UNIT_MASS, "mass"), (_UNIT_DATA, "data")]:
        if u1 in table and u2 in table:
            res = val * table[u1] / table[u2]
            return {"kind": "unit", "result": f"{_fmt(res)} {u2}", "steps": [f"Convert {label}: {_fmt(val)} {u1} × ({table[u1]} / {table[u2]}) = {_fmt(res)} {u2}"], "summary": f"`{_fmt(val)} {u1}` = **`{_fmt(res)} {u2}`**"}
    return None


def solve_math(query: str) -> Optional[Dict[str, Any]]:
    text = query.strip()
    low = text.lower()

    # 1. Unit conversions
    if re.search(r"\b(convert|to|in)\b", low):
        u = _convert_units(text)
        if u:
            return u

    # 2. Compound interest calculator
    mc = re.search(r"compound\s+interest.*?(\d+(?:\.\d+)?).*?(\d+(?:\.\d+)?)\s*%.*?(\d+(?:\.\d+)?)\s*(?:year|yr)", low)
    if mc:
        P, r_pct, t = float(mc.group(1)), float(mc.group(2)), float(mc.group(3))
        r = r_pct / 100.0
        n = 12 if "month" in low else (4 if "quarter" in low else 1)
        A = P * ((1 + r / n) ** (n * t))
        profit = A - P
        return {
            "kind": "finance",
            "result": f"{A:,.2f}",
            "steps": [
                f"Formula: A = P(1 + r/n)^(nt)",
                f"P = {P:,.2f}, r = {r_pct}%, n = {n}/yr, t = {t} yrs",
                f"Final balance A = {A:,.2f} (interest earned: {profit:,.2f})",
            ],
            "summary": f"**Final Balance:** `{A:,.2f}` (Interest earned: `{profit:,.2f}`)",
        }

    # 3. Prime check / factorization
    mp = re.search(r"(?:is\s+(\d+)\s+prime|factor(?:ize)?\s+(\d+)|prime\s+factors?\s+(?:of\s+)?(\d+))", low)
    if mp:
        num = int(next(g for g in mp.groups() if g is not None))
        if 1 <= num <= 10**12:
            facs = _prime_factors(num) if num >= 2 else []
            is_p = (num >= 2 and len(facs) == 1)
            f_str = " × ".join(str(x) for x in facs) if facs else str(num)
            return {
                "kind": "number_theory",
                "result": f"{'Prime' if is_p else 'Composite'} ({f_str})",
                "steps": [f"Trial division up to √{num} ≈ {int(math.sqrt(num))}", f"Prime factorization: {f_str}"],
                "summary": f"**{num}** is **{'prime' if is_p else 'not prime'}**. Factorization: `{f_str}`",
            }

    # 4. Percentage queries: "what is 15% of 240"
    mpc = re.search(r"(-?\d+(?:\.\d+)?)\s*%\s*of\s*(-?\d+(?:\.\d+)?)", low)
    if mpc:
        pct, base = float(mpc.group(1)), float(mpc.group(2))
        res = (pct / 100.0) * base
        return {
            "kind": "percentage",
            "result": _fmt(res),
            "steps": [f"{pct}% = {pct / 100}", f"{pct / 100} × {base} = {_fmt(res)}"],
            "summary": f"`{_fmt(pct)}%` of `{_fmt(base)}` = **`{_fmt(res)}`**",
        }

    # 5. Numerical derivative: "derivative of x^3 + 2x at x=3"
    md = re.search(r"derivative\s+of\s+(.+?)\s+at\s+x\s*=\s*(-?\d+(?:\.\d+)?)", low)
    if md:
        expr, xv = md.group(1).strip(), float(md.group(2))
        h = 1e-6
        try:
            d = (safe_eval_expr(expr, {"x": xv + h}) - safe_eval_expr(expr, {"x": xv - h})) / (2 * h)
            val = safe_eval_expr(expr, {"x": xv})
            return {
                "kind": "calculus",
                "result": _fmt(d),
                "steps": [f"f({_fmt(xv)}) = {_fmt(val)}", f"Central difference (h=1e-6): f'({_fmt(xv)}) ≈ {_fmt(d)}"],
                "summary": f"At `x = {_fmt(xv)}`: `f(x) = {_fmt(val)}`, **`f'(x) ≈ {_fmt(d)}`**",
            }
        except Exception:
            pass

    # 6. Numerical definite integral: "integrate x^2 from 0 to 3"
    mi = re.search(r"integrat(?:e|ion\s+of)\s+(.+?)\s+from\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)", low)
    if mi:
        expr, a, b = mi.group(1).strip(), float(mi.group(2)), float(mi.group(3))
        n = 1000
        h = (b - a) / n
        try:
            s = safe_eval_expr(expr, {"x": a}) + safe_eval_expr(expr, {"x": b})
            for i in range(1, n):
                w = 4.0 if i % 2 == 1 else 2.0
                s += w * safe_eval_expr(expr, {"x": a + i * h})
            area = s * h / 3.0
            return {
                "kind": "calculus",
                "result": _fmt(area),
                "steps": [f"Composite Simpson's rule with n={n} intervals on [{_fmt(a)}, {_fmt(b)}]", f"∫ f(x) dx ≈ {_fmt(area)}"],
                "summary": f"**Definite integral** of `{expr}` from `{_fmt(a)}` to `{_fmt(b)}` ≈ **`{_fmt(area)}`**",
            }
        except Exception:
            pass

    # 7. Linear / Quadratic equation solver
    if ("solve" in low or "=" in text) and "x" in low:
        q = _solve_quadratic_text(text)
        if q:
            return q

    # 8. Descriptive statistics on a list of numbers
    if any(k in low for k in ("mean", "average", "median", "std", "variance", "stats", "statistics")):
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]
        if len(nums) >= 2:
            n = len(nums)
            mean = sum(nums) / n
            snums = sorted(nums)
            median = snums[n // 2] if n % 2 else 0.5 * (snums[n // 2 - 1] + snums[n // 2])
            var = sum((v - mean) ** 2 for v in nums) / n
            std = math.sqrt(var)
            return {
                "kind": "statistics",
                "result": f"mean={_fmt(mean)}, median={_fmt(median)}, std={_fmt(std)}",
                "steps": [
                    f"n = {n}, sorted = {snums}",
                    f"Sum = {_fmt(sum(nums))}, Mean = {_fmt(mean)}, Median = {_fmt(median)}",
                    f"Population variance = {_fmt(var)}, Std Dev = {_fmt(std)}",
                    f"Min = {_fmt(snums[0])}, Max = {_fmt(snums[-1])}, Range = {_fmt(snums[-1] - snums[0])}",
                ],
                "summary": f"**Stats (n={n}):** Mean=`{_fmt(mean)}`, Median=`{_fmt(median)}`, Std=`{_fmt(std)}`, Min=`{_fmt(snums[0])}`, Max=`{_fmt(snums[-1])}`",
            }

    # 9. General math expression extraction
    stripped = re.sub(
        r"^(what\s+is|calculate|compute|eval(?:uate)?|solve|find|please\s+calculate)\s+",
        "",
        text,
        flags=re.I,
    ).strip().rstrip("?=")
    # Check if stripped looks like a pure math expression
    if stripped and re.fullmatch(r"[0-9a-zA-Z_+\-*/^().,\s×÷−π]+", stripped):
        # Require at least one operator or known math function
        has_op = bool(re.search(r"[+\-*/^×÷−]", stripped)) or any(
            re.search(rf"\b{fn}\s*\(", stripped, re.I) for fn in _SAFE_FUNCS
        )
        if has_op:
            try:
                val = safe_eval_expr(stripped)
                return {
                    "kind": "expression",
                    "result": _fmt(val),
                    "steps": [f"Parsed expression safely via AST: `{normalize_expr(stripped)}`", f"Exact result = `{_fmt(val)}`"],
                    "summary": f"`{stripped}` = **`{_fmt(val)}`**",
                }
            except Exception:
                return None
    return None
