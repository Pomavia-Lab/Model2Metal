r"""Deterministic scorer for MATH-500 (Level 4-5) and GPQA Diamond (`math_gpqa_100`).

Supports:
- Automatic thinking-block stripping (`<think>`, `<thought>`, `<|thought|>`).
- Balanced-brace `\boxed{...}` / `\fbox{...}` extraction (handles nested braces,
  escaped `\{`/`\}`, matrices, sets, and `\pm`).
- Optional `sympy` symbolic equivalence via lazy import with a complete pure-stdlib
  algebraic / fraction / radical / complex / interval / matrix / set evaluator fallback.
- Strict final option letter extraction (`A`/`B`/`C`/`D`) for GPQA Diamond.
"""
from __future__ import annotations

import ast
import cmath
from fractions import Fraction
import math
import re
from typing import Any

from ..runner_api import strip_thinking

_SAFE_MATH_FUNCS: dict[str, Any] = {
    "sqrt": cmath.sqrt,
    "sin": cmath.sin,
    "cos": cmath.cos,
    "tan": cmath.tan,
    "log": cmath.log,
    "ln": cmath.log,
    "exp": cmath.exp,
    "abs": abs,
}

_SAFE_MATH_CONSTS: dict[str, complex] = {
    "pi": complex(math.pi, 0.0),
    "e": complex(math.e, 0.0),
    "i": 1j,
    "j": 1j,
}

_TEST_POINTS: tuple[float, ...] = (1.317, 2.719, -0.831, 4.123, 0.457)


def _is_escaped(text: str, pos: int) -> bool:
    bs = 0
    idx = pos - 1
    while idx >= 0 and text[idx] == "\\":
        bs += 1
        idx -= 1
    return (bs % 2) == 1


def _read_brace_group(text: str, open_idx: int) -> tuple[str, int] | None:
    """Read `{...}` starting at `open_idx`, returning `(inner, next_idx_after_close)`."""
    if open_idx >= len(text) or text[open_idx] != "{":
        return None
    depth = 0
    i = open_idx
    while i < len(text):
        ch = text[i]
        if ch == "{" and not _is_escaped(text, i):
            depth += 1
        elif ch == "}" and not _is_escaped(text, i):
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i + 1
        i += 1
    return None


def extract_boxed(text: str) -> list[str]:
    """Extract all balanced-brace `\\boxed{...}` / `\\fbox{...}` contents in order."""
    results: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        matched_cmd = None
        for cmd in ("\\boxed", "\\fbox"):
            if text.startswith(cmd, i):
                after = i + len(cmd)
                if after < n and text[after].isalpha():
                    continue
                matched_cmd = cmd
                break
        if matched_cmd is None:
            i += 1
            continue

        j = i + len(matched_cmd)
        while j < n and text[j].isspace():
            j += 1
        if j < n and text[j] == "{":
            grp = _read_brace_group(text, j)
            if grp is not None:
                inner, next_i = grp
                results.append(inner.strip())
                i = next_i
                continue
        # Fallback for unbraced `\boxed 42`
        m_tok = re.match(r"([^\s$,;]+)", text[j:])
        if m_tok:
            results.append(m_tok.group(1).strip())
            i = j + len(m_tok.group(1))
        else:
            i = j + 1
    return results


def extract_math_answer(response_text: str) -> str:
    """Extract final MATH answer from `\\boxed{...}` or fallback final-answer markers."""
    cleaned, _ = strip_thinking(response_text)
    if not cleaned:
        return ""

    boxed = extract_boxed(cleaned)
    if boxed:
        return boxed[-1]

    for pat in (
        r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:|=)\s*\$?([^\n$]+)\$?",
        r"####\s*\$?([^\n$]+)\$?",
    ):
        matches = re.findall(pat, cleaned, flags=re.I)
        if matches:
            return matches[-1].strip().rstrip(".")

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        last = lines[-1].strip().strip("$").rstrip(".")
        return last
    return ""


def _unwrap_latex_command(text: str, cmd: str) -> str:
    """Replace `\\cmd{inner}` with `inner` using balanced braces."""
    out: list[str] = []
    i = 0
    n = len(text)
    prefix = "\\" + cmd
    while i < n:
        if text.startswith(prefix, i):
            after = i + len(prefix)
            if after < n and text[after].isalpha():
                out.append(text[i])
                i += 1
                continue
            j = after
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] == "{":
                grp = _read_brace_group(text, j)
                if grp is not None:
                    inner, next_i = grp
                    out.append(inner)
                    i = next_i
                    continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _expand_shorthand_latex(text: str) -> str:
    # Expand `\frac12` -> `\frac{1}{2}`, `\frac{1}2` -> `\frac{1}{2}`, `\sqrt2` -> `\sqrt{2}`
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", text)
    s = re.sub(r"\\frac\s*(\{[^{}]*\})\s*([0-9a-zA-Z])", r"\\frac\1{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*(\{[^{}]*\})", r"\\frac{\1}\2", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])(?![0-9a-zA-Z])", r"\\sqrt{\1}", s)
    return s


def normalize_math_expr(expr: str) -> str:
    """Normalize LaTeX math expressions into canonical comparable form."""
    s = str(expr or "").strip()
    if not s:
        return ""

    # Strip surrounding display/inline math delimiters
    for left, right in (("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")):
        if s.startswith(left) and s.endswith(right) and len(s) >= len(left) + len(right):
            s = s[len(left) : len(s) - len(right)].strip()

    # Standardize fraction/style commands
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").replace(r"\cfrac", r"\frac")
    for tok in (
        r"\displaystyle",
        r"\textstyle",
        r"\scriptstyle",
        r"\left",
        r"\right",
        r"\big",
        r"\Big",
        r"\bigg",
        r"\Bigg",
        r"\!",
        r"\,",
        r"\;",
        r"\:",
        r"\quad",
        r"\qquad",
        "~",
    ):
        s = s.replace(tok, "")

    for cmd in ("text", "textbf", "textit", "mathrm", "mathbf", "mathit", "operatorname", "mbox"):
        s = _unwrap_latex_command(s, cmd)

    # Normalize Unicode operators & spacing
    s = (
        s.replace("−", "-")
        .replace("–", "-")
        .replace("×", r"\times")
        .replace("·", r"\cdot")
        .replace("±", r"\pm")
        .replace("≤", r"\le")
        .replace("≥", r"\ge")
        .replace("∞", r"\infty")
        .replace("π", r"\pi")
        .replace("∈", r"\in")
        .replace("°", "")
    )
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", s)
    s = re.sub(r"\^\s*\\circ\b", "", s)
    s = re.sub(r"\bdegrees?\b", "", s, flags=re.I)

    s = _expand_shorthand_latex(s)
    s = re.sub(r"\s+", " ", s).strip()

    # Strip trailing period/punctuation if outside math tokens
    s = s.rstrip(".").strip()

    # Strip digit-grouping commas for pure grouped integers/decimals (e.g., `11,111,111,100`)
    compact_no_space = s.replace(" ", "")
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", compact_no_space):
        s = compact_no_space.replace(",", "")

    return s


def _strip_var_assignment(s: str) -> str:
    # `x = 5` -> `5`, `x \in [-2,7]` -> `[-2,7]`
    out = re.sub(r"^[A-Za-z]\s*(?:=|\\in)\s*", "", s.strip())
    # Convert chain inequality `-2 \le x \le 7` -> `[-2, 7]`, `-2 < x < 7` -> `(-2, 7)`
    m_ineq = re.fullmatch(
        r"(.+?)\s*(\\le|\\leq|<=|<)\s*[A-Za-z]\s*(\\le|\\leq|<=|<)\s*(.+)",
        out.strip(),
    )
    if m_ineq:
        lo, op1, op2, hi = m_ineq.groups()
        lbr = "[" if op1 != "<" else "("
        rbr = "]" if op2 != "<" else ")"
        return f"{lbr}{lo.strip()},{hi.strip()}{rbr}"
    return out.strip()


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth_paren = depth_brack = depth_brace = 0
    i = 0
    while i < len(s):
        ch = s[i]
        esc = _is_escaped(s, i)
        if not esc:
            if ch == "(":
                depth_paren += 1
            elif ch == ")":
                depth_paren = max(0, depth_paren - 1)
            elif ch == "[":
                depth_brack += 1
            elif ch == "]":
                depth_brack = max(0, depth_brack - 1)
            elif ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace = max(0, depth_brace - 1)
            elif ch == "," and depth_paren == 0 and depth_brack == 0 and depth_brace == 0:
                parts.append("".join(cur).strip())
                cur = []
                i += 1
                continue
        cur.append(ch)
        i += 1
    if cur or parts:
        parts.append("".join(cur).strip())
    return parts


def _extract_matrix_elements(s: str) -> list[list[str]] | None:
    m = re.fullmatch(
        r"\\begin\{(?:p|b|v|V|small)?matrix\}(.*?)\\end\{(?:p|b|v|V|small)?matrix\}",
        s.strip(),
        flags=re.S,
    )
    if not m:
        return None
    body = m.group(1).strip()
    rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
    return [[c.strip() for c in r.split("&")] for r in rows]


def _expand_pm_elements(items: list[str]) -> list[str]:
    expanded: list[str] = []
    for it in items:
        if r"\pm" in it:
            expanded.append(it.replace(r"\pm", "+", 1))
            expanded.append(it.replace(r"\pm", "-", 1))
        else:
            expanded.append(it)
    return expanded


def _latex_to_python_expr(latex: str) -> str | None:
    """Convert normalized LaTeX algebraic expression into a safe Python expression string."""
    s = latex.strip()
    if not s:
        return None

    # Replace `\frac{a}{b}` recursively with `((a)/(b))`
    while r"\frac" in s:
        idx = s.find(r"\frac")
        j = idx + 5
        while j < len(s) and s[j].isspace():
            j += 1
        num_grp = _read_brace_group(s, j)
        if num_grp is None:
            return None
        num, next_j = num_grp
        while next_j < len(s) and s[next_j].isspace():
            next_j += 1
        den_grp = _read_brace_group(s, next_j)
        if den_grp is None:
            return None
        den, end_j = den_grp
        s = s[:idx] + f"(({num})/({den}))" + s[end_j:]

    # Replace `\sqrt[n]{x}` and `\sqrt{x}`
    while r"\sqrt" in s:
        idx = s.find(r"\sqrt")
        j = idx + 5
        while j < len(s) and s[j].isspace():
            j += 1
        root_deg: str | None = None
        if j < len(s) and s[j] == "[":
            close_b = s.find("]", j + 1)
            if close_b == -1:
                return None
            root_deg = s[j + 1 : close_b].strip()
            j = close_b + 1
            while j < len(s) and s[j].isspace():
                j += 1
        rad_grp = _read_brace_group(s, j)
        if rad_grp is None:
            return None
        rad, end_j = rad_grp
        if root_deg is not None:
            rep = f"(({rad})**(1/({root_deg})))"
        else:
            rep = f"sqrt({rad})"
        s = s[:idx] + rep + s[end_j:]

    # Replace remaining LaTeX commands
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
    s = s.replace(r"\pi", " pi ")
    for fn in ("sin", "cos", "tan", "log", "ln", "exp"):
        s = re.sub(r"\\" + fn + r"\b", f" {fn}", s)
    s = s.replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"(\d(?:\.\d+)?)\s*%", r"(\1/100)", s)

    # Reject unhandled LaTeX backslashes
    if "\\" in s:
        return None

    # Remove spaces around operators, then tokenize for safe implicit multiplication
    tokens = re.findall(r"\*\*|\d+(?:\.\d+)?|[A-Za-z]+|[()+\-*/]", s)
    if not tokens:
        return None
    # Verify nothing unknown was dropped (other than whitespace)
    rebuilt = "".join(tokens)
    if rebuilt != re.sub(r"\s+", "", s):
        return None

    # Split multi-letter non-function tokens like `xy` or `2pi`? `pi` and function names stay intact
    func_or_const = set(_SAFE_MATH_FUNCS) | {"pi"}
    split_tokens: list[str] = []
    for tok in tokens:
        if tok.isalpha() and tok not in func_or_const and len(tok) > 1:
            split_tokens.extend(list(tok))
        else:
            split_tokens.append(tok)

    def _is_val_end(tok: str) -> bool:
        return tok == ")" or tok[0].isdigit() or (tok.isalpha() and tok not in _SAFE_MATH_FUNCS)

    def _is_val_start(tok: str) -> bool:
        return tok == "(" or tok[0].isdigit() or tok.isalpha()

    out_tokens: list[str] = []
    for tok in split_tokens:
        if out_tokens and _is_val_end(out_tokens[-1]) and _is_val_start(tok):
            out_tokens.append("*")
        out_tokens.append(tok)

    return "".join(out_tokens)


def _eval_safe_ast(node: ast.AST, env: dict[str, complex]) -> complex:
    if isinstance(node, ast.Expression):
        return _eval_safe_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return complex(node.value, 0.0)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"Unknown variable: {node.id}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_safe_ast(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Unsupported unary op")
    if isinstance(node, ast.BinOp):
        left = _eval_safe_ast(node.left, env)
        right = _eval_safe_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError()
            return left / right
        if isinstance(node.op, ast.Pow):
            # Guard against gigantic exponent DoS
            if abs(right) > 1000:
                raise ValueError("Exponent too large")
            return left ** right
        raise ValueError("Unsupported bin op")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_MATH_FUNCS.get(node.func.id)
        if fn is None or len(node.args) != 1 or node.keywords:
            raise ValueError("Unsupported call")
        arg = _eval_safe_ast(node.args[0], env)
        res = fn(arg)
        return complex(res) if not isinstance(res, complex) else res
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _eval_rational_ast(node: ast.AST) -> Fraction:
    """Exact Fraction evaluator for purely rational expressions (avoids float rounding error)."""
    if isinstance(node, ast.Expression):
        return _eval_rational_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp):
        v = _eval_rational_ast(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Unsupported unary op")
    if isinstance(node, ast.BinOp):
        left = _eval_rational_ast(node.left)
        right = _eval_rational_ast(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError()
            return left / right
        if isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right.numerator) <= 50:
            return left ** right.numerator
        raise ValueError("Non-rational op")
    raise ValueError("Non-rational node")


def _try_sympy_equal(py_a: str, py_b: str) -> bool | None:
    try:
        import sympy  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        locals_map = {"pi": sympy.pi, "e": sympy.E, "i": sympy.I, "sqrt": sympy.sqrt, "ln": sympy.log}
        ea = sympy.sympify(py_a, locals=locals_map)
        eb = sympy.sympify(py_b, locals=locals_map)
        diff = sympy.simplify(ea - eb)
        if diff == 0:
            return True
        if ea.is_number and eb.is_number:
            return abs(complex(ea.evalf()) - complex(eb.evalf())) <= 1e-6 * max(1.0, abs(complex(eb.evalf())))
        return False
    except Exception:
        return None


def _stdlib_expr_equivalent(expr_a: str, expr_b: str) -> bool:
    py_a = _latex_to_python_expr(expr_a)
    py_b = _latex_to_python_expr(expr_b)
    if not py_a or not py_b:
        return False

    sym_res = _try_sympy_equal(py_a, py_b)
    if sym_res is not None:
        return sym_res

    try:
        tree_a = ast.parse(py_a, mode="eval")
        tree_b = ast.parse(py_b, mode="eval")
    except SyntaxError:
        return False

    # 1. Exact rational equivalence
    try:
        return _eval_rational_ast(tree_a) == _eval_rational_ast(tree_b)
    except Exception:
        pass

    # Discover free variables (names not in constants/functions)
    known = set(_SAFE_MATH_CONSTS) | set(_SAFE_MATH_FUNCS)
    vars_a = {n.id for n in ast.walk(tree_a) if isinstance(n, ast.Name) and n.id not in known}
    vars_b = {n.id for n in ast.walk(tree_b) if isinstance(n, ast.Name) and n.id not in known}

    # 2. Constant complex/float equivalence (handles pi, sqrt, complex i, trig, logs)
    if not vars_a and not vars_b:
        try:
            va = _eval_safe_ast(tree_a, dict(_SAFE_MATH_CONSTS))
            vb = _eval_safe_ast(tree_b, dict(_SAFE_MATH_CONSTS))
            if not (math.isfinite(va.real) and math.isfinite(va.imag) and math.isfinite(vb.real) and math.isfinite(vb.imag)):
                return False
            return abs(va - vb) <= 1e-6 * max(1.0, abs(vb))
        except Exception:
            return False

    # 3. Single/multi-variable polynomial/algebraic equivalence via deterministic test points
    all_vars = sorted(vars_a | vars_b)
    if len(all_vars) > 3:
        return False
    for pt_idx, base_pt in enumerate(_TEST_POINTS):
        env = dict(_SAFE_MATH_CONSTS)
        for v_idx, vname in enumerate(all_vars):
            env[vname] = complex(base_pt + 0.37 * (v_idx + 1) + 0.11 * pt_idx, 0.0)
        try:
            va = _eval_safe_ast(tree_a, env)
            vb = _eval_safe_ast(tree_b, env)
            if not (math.isfinite(va.real) and math.isfinite(va.imag) and math.isfinite(vb.real) and math.isfinite(vb.imag)):
                return False
            if abs(va - vb) > 1e-5 * max(1.0, abs(vb)):
                return False
        except Exception:
            return False
    return True


def _sets_equivalent(elems_a: list[str], elems_b: list[str], _depth: int) -> bool:
    exp_a = _expand_pm_elements(elems_a)
    exp_b = _expand_pm_elements(elems_b)
    if len(exp_a) != len(exp_b):
        return False
    used = [False] * len(exp_b)
    for ea in exp_a:
        matched = False
        for j, eb in enumerate(exp_b):
            if not used[j] and math_answers_equivalent(ea, eb, _depth=_depth + 1):
                used[j] = True
                matched = True
                break
        if not matched:
            return False
    return True


def math_answers_equivalent(pred: str, gold: str, *, _depth: int = 0) -> bool:
    """Compare predicted and ground-truth MATH answers with LaTeX + symbolic/numeric equivalence."""
    if _depth > 4:
        return False
    na = normalize_math_expr(pred)
    nb = normalize_math_expr(gold)
    if not na or not nb:
        return False

    # 1. Exact compact string match
    if na.replace(" ", "") == nb.replace(" ", ""):
        return True

    # 2. Strip leading variable assignment (`x = 5` vs `5`, `x \in [-2,7]` vs `[-2,7]`)
    sa = _strip_var_assignment(na)
    sb = _strip_var_assignment(nb)
    if sa.replace(" ", "") == sb.replace(" ", ""):
        return True

    # 3. Matrix / vector comparison (handles pmatrix/bmatrix and flat vector tuples)
    mat_a = _extract_matrix_elements(sa)
    mat_b = _extract_matrix_elements(sb)
    if mat_a is not None and mat_b is not None:
        if len(mat_a) != len(mat_b):
            return False
        return all(
            len(ra) == len(rb) and all(math_answers_equivalent(ca, cb, _depth=_depth + 1) for ca, cb in zip(ra, rb))
            for ra, rb in zip(mat_a, mat_b)
        )
    if mat_a is not None or mat_b is not None:
        mat = mat_a if mat_a is not None else mat_b
        other = sb if mat_a is not None else sa
        assert mat is not None
        flat = [c for row in mat for c in row]
        if len(other) >= 2 and other[0] in ("(", "[") and other[-1] in (")", "]"):
            other_elems = _split_top_level_commas(other[1:-1])
            if len(other_elems) == len(flat):
                return all(math_answers_equivalent(x, y, _depth=_depth + 1) for x, y in zip(flat, other_elems))

    # 4. Set comparison (`\{...\}` or `{...}`, with `\pm` expansion)
    def _unwrap_set(txt: str) -> list[str] | None:
        t = txt.strip()
        if t.startswith(r"\{") and t.endswith(r"\}"):
            return _split_top_level_commas(t[2:-2])
        if t.startswith("{") and t.endswith("}"):
            return _split_top_level_commas(t[1:-1])
        return None

    set_a = _unwrap_set(sa)
    set_b = _unwrap_set(sb)
    if set_a is not None and set_b is not None:
        return _sets_equivalent(set_a, set_b, _depth)
    if (set_a is not None or set_b is not None) and ("," in sa or "," in sb or r"\pm" in sa or r"\pm" in sb):
        ea = set_a if set_a is not None else _split_top_level_commas(sa)
        eb = set_b if set_b is not None else _split_top_level_commas(sb)
        if _sets_equivalent(ea, eb, _depth):
            return True

    # 5. Interval / tuple comparison (preserves bracket types `[`/`(` and `]`/`)`)
    if (
        len(sa) >= 3
        and len(sb) >= 3
        and sa[0] in ("(", "[")
        and sa[-1] in (")", "]")
        and sb[0] in ("(", "[")
        and sb[-1] in (")", "]")
    ):
        if sa[0] == sb[0] and sa[-1] == sb[-1]:
            pa = _split_top_level_commas(sa[1:-1])
            pb = _split_top_level_commas(sb[1:-1])
            if len(pa) == len(pb) and len(pa) >= 2:
                return all(math_answers_equivalent(x, y, _depth=_depth + 1) for x, y in zip(pa, pb))

    # 6. Top-level comma-separated list (e.g. `1+\sqrt{5}, 1-\sqrt{5}, -2` vs `1\pm\sqrt{5}, -2`)
    if ("," in sa or r"\pm" in sa) and ("," in sb or r"\pm" in sb):
        la = _split_top_level_commas(sa)
        lb = _split_top_level_commas(sb)
        if len(la) > 1 or len(lb) > 1 or r"\pm" in sa or r"\pm" in sb:
            if _sets_equivalent(la, lb, _depth):
                return True

    # 7. Algebraic / symbolic / numeric equivalence
    if _stdlib_expr_equivalent(sa, sb):
        return True
    if sa != na or sb != nb:
        if _stdlib_expr_equivalent(na, nb):
            return True

    return False


def extract_gpqa_choice(
    response_text: str,
    choices: dict[str, str] | None = None,
) -> str | None:
    """Strictly extract final multiple-choice letter (`A`/`B`/`C`/`D`) for GPQA Diamond."""
    cleaned, _ = strip_thinking(response_text)
    if not cleaned:
        return None

    # 1. Check `\boxed{...}` first (highest priority, last box wins)
    boxed = extract_boxed(cleaned)
    for cand in reversed(boxed):
        norm = _unwrap_latex_command(cand, "text")
        norm = _unwrap_latex_command(norm, "textbf")
        norm = _unwrap_latex_command(norm, "mathrm").strip()
        m_box = re.fullmatch(r"\(?\s*([A-D])\s*\)?[\.\)]?", norm, flags=re.I)
        if m_box:
            return m_box.group(1).upper()
        # Handle `\boxed{B) some choice text}`
        m_prefix = re.match(r"^\(?\s*([A-D])\s*[\)\.]\s+", norm)
        if m_prefix:
            return m_prefix.group(1).upper()
        # Exact match against choice text inside `\boxed{...}`
        if isinstance(choices, dict):
            low_norm = norm.strip().lower()
            for letter, ctext in choices.items():
                if str(ctext).strip().lower() == low_norm:
                    return str(letter).strip().upper()

    # 2. Explicit final-answer / answer-is / #### phrasing (last occurrence wins)
    explicit_patterns = (
        r"(?:final\s+answer|correct\s+answer|correct\s+option|correct\s+choice|the\s+answer)\s*(?:is|:|=)\s*(?:\*\*|\$|`)?\s*(?:option\s+|choice\s+)?\(?\s*([A-D])\s*\)?(?:\*\*|\$|`)?(?=$|[\s\.\,\)\:\;])",
        r"(?:^|\n)\s*(?:\*\*)?(?:final\s+answer|answer|choice|option)(?:\*\*)?\s*[:=]\s*(?:\*\*)?\(?\s*([A-D])\s*\)?(?:\*\*)?(?=$|[\s\.\,\)\:\;])",
        r"####\s*\(?\s*([A-D])\s*\)?(?=$|[\s\.\,])",
    )
    for pat in explicit_patterns:
        matches = re.findall(pat, cleaned, flags=re.I)
        if matches:
            return matches[-1].upper()

    # 3. Standalone final option line (e.g., `B`, `(C)`, `**A**`, `Option D.`)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        m_line = re.fullmatch(
            r"(?:\*\*|\$|`)?\s*(?:option\s+|choice\s+)?\(?\s*([A-D])\s*\)?[\.\)]?\s*(?:\*\*|\$|`)?",
            ln,
            flags=re.I,
        )
        if m_line:
            return m_line.group(1).upper()

    return None


def score_math_gpqa_item(item: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Score a single `math_gpqa_100` item (`math500` or `gpqa_diamond`)."""
    item_id = item.get("id")
    sub = str(item.get("sub_benchmark") or "").strip().lower()
    is_gpqa = sub == "gpqa_diamond" or (
        isinstance(item.get("choices"), dict)
        and str(item.get("answer") or "").strip().upper() in ("A", "B", "C", "D")
    )

    if is_gpqa:
        gold = str(item.get("answer") or "").strip().upper()
        pred = extract_gpqa_choice(response_text, choices=item.get("choices"))
        passed = bool(pred is not None and pred == gold)
        return {
            "id": item_id,
            "sub_benchmark": "gpqa_diamond",
            "passed": passed,
            "predicted": pred,
            "expected": gold,
        }

    gold_math = str(item.get("answer") or "").strip()
    pred_math = extract_math_answer(response_text)
    passed = math_answers_equivalent(pred_math, gold_math)
    return {
        "id": item_id,
        "sub_benchmark": "math500",
        "passed": passed,
        "predicted": pred_math,
        "expected": gold_math,
    }
