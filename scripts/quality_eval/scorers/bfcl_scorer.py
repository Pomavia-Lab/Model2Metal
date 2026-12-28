"""Strict AST & JSON-Schema scorer for BFCL v4 (`bfcl_140`).

Covers all 5 frozen categories (`simple`, `multiple`, `parallel`, `live`,
`irrelevance`), extracting calls from OpenAI `tool_calls`, `<tool_call>` tags,
JSON objects/arrays, or Python AST call syntax `[func(a=1)]`.

Matching features:
- Function name normalization (`.` <-> `_`).
- Strict JSON-Schema type checking (allowing `int` for `float`, rejecting `bool` for `int`).
- Recursive BFCL `possible_answer` evaluation (supporting optional `""`/`None`
  sentinels, nested dict sub-argmaps, lists of dicts, and case/punctuation tolerance).
- Exact order-insensitive maximum bipartite matching for `parallel` multi-call items.
"""
from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

from ..runner_api import strip_thinking

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.S | re.I)
_GEMMA4_TOOL_CALL_RE = re.compile(r"<\|tool_call>\s*(.*?)\s*<tool_call\|>", flags=re.S)
_INKLING_TOOL_CALL_RE = re.compile(r"<\|content_invoke_tool_json\|>\s*(.*?)\s*(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)", flags=re.S)
_XML_FUNCTION_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)</function>", flags=re.S | re.I)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", flags=re.S | re.I)
_FENCED_BLOCK_RE = re.compile(r"```(?:json|python|py)?\s*\n(.*?)```", flags=re.S | re.I)


def _norm_func_name(name: str) -> str:
    return str(name or "").strip().replace(".", "_")


def _safe_eval_ast_node(node: ast.AST) -> Any:
    """Safely evaluate Python literal/container AST argument values without executing code."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _safe_eval_ast_node(node.operand)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return +val if isinstance(node.op, ast.UAdd) else -val
        raise ValueError("Unsupported unary operand")
    if isinstance(node, ast.List):
        return [_safe_eval_ast_node(elt) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return [_safe_eval_ast_node(elt) for elt in node.elts]
    if isinstance(node, ast.Dict):
        out: dict[str, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                raise ValueError("Dict unpacking unsupported")
            key = _safe_eval_ast_node(k_node)
            out[str(key)] = _safe_eval_ast_node(v_node)
        return out
    if isinstance(node, ast.Name):
        if node.id == "True":
            return True
        if node.id == "False":
            return False
        if node.id == "None":
            return None
        raise ValueError(f"Non-literal identifier: {node.id}")
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _extract_attr_chain(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _extract_attr_chain(node.value)
        if parent:
            return f"{parent}.{node.attr}"
    return None


def _parse_ast_call(call_node: ast.Call) -> dict[str, Any] | None:
    fname = _extract_attr_chain(call_node.func)
    if not fname:
        return None
    if call_node.args:
        # BFCL Python calls use keyword args; bail out cleanly on ambiguous positional syntax
        return None
    args: dict[str, Any] = {}
    for kw in call_node.keywords:
        if kw.arg is None:
            return None
        try:
            args[kw.arg] = _safe_eval_ast_node(kw.value)
        except ValueError:
            return None
    return {"name": fname, "arguments": args}


def _try_parse_python_calls(text: str) -> list[dict[str, Any]]:
    src = text.strip()
    if not src:
        return []
    # Try single expression: `func(a=1)` or `[func1(a=1), func2(b=2)]`
    try:
        tree = ast.parse(src, mode="eval")
        body = tree.body
        if isinstance(body, ast.Call):
            parsed = _parse_ast_call(body)
            return [parsed] if parsed is not None else []
        if isinstance(body, (ast.List, ast.Tuple)) and body.elts:
            calls: list[dict[str, Any]] = []
            for elt in body.elts:
                if not isinstance(elt, ast.Call):
                    return []
                parsed = _parse_ast_call(elt)
                if parsed is None:
                    return []
                calls.append(parsed)
            return calls
    except SyntaxError:
        pass

    # Try sequence of call statements across lines
    try:
        mod = ast.parse(src, mode="exec")
        if mod.body and all(isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) for stmt in mod.body):
            calls = []
            for stmt in mod.body:
                assert isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                parsed = _parse_ast_call(stmt.value)
                if parsed is None:
                    return []
                calls.append(parsed)
            return calls
    except SyntaxError:
        pass
    return []


def _normalize_json_call_obj(obj: Any) -> list[dict[str, Any]]:
    """Extract normalized `{"name", "arguments"}` dicts from parsed JSON structures."""
    if isinstance(obj, list):
        out: list[dict[str, Any]] = []
        for elem in obj:
            sub = _normalize_json_call_obj(elem)
            if not sub:
                return []
            out.extend(sub)
        return out

    if not isinstance(obj, dict):
        return []

    # OpenAI tool_call wrapper: {"type": "function", "function": {"name": ..., "arguments": ...}}
    if "function" in obj and isinstance(obj["function"], dict):
        fn = obj["function"]
        name = fn.get("name")
        raw_args = fn.get("arguments", {})
        if isinstance(name, str) and name.strip():
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    return []
            if isinstance(raw_args, dict):
                return [{"name": name.strip(), "arguments": raw_args}]
        return []

    # Standard {"name": ..., "arguments": ...} or {"name": ..., "parameters": ...} or Inkling {"name": ..., "args": ...}
    if isinstance(obj.get("name"), str) and ("arguments" in obj or "parameters" in obj or "args" in obj):
        raw_args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                return []
        if isinstance(raw_args, dict):
            return [{"name": obj["name"].strip(), "arguments": raw_args}]
        return []

    # BFCL native format: {"func_name": {"arg1": val1, ...}}
    if len(obj) == 1:
        k, v = next(iter(obj.items()))
        if isinstance(k, str) and isinstance(v, dict) and re.match(r"^[A-Za-z_][A-Za-z0-9_.-]*$", k):
            return [{"name": k, "arguments": v}]

    return []


def _try_parse_json_calls(text: str) -> list[dict[str, Any]]:
    s = text.strip()
    if not s or s[0] not in ("{", "["):
        return []
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        return []
    return _normalize_json_call_obj(parsed)


def _coerce_xml_param_value(raw_val: str, expected_type: str = "") -> Any:
    """Parse a Qwen3.5/3.8/4 XML `<parameter=k>v</parameter>` payload using optional schema type."""
    text = raw_val
    if text.startswith("\r\n"):
        text = text[2:]
    elif text.startswith("\n"):
        text = text[1:]
    if text.endswith("\r\n"):
        text = text[:-2]
    elif text.endswith("\n"):
        text = text[:-1]
    stripped = text.strip()
    etype = str(expected_type or "").strip().lower()

    if etype == "string":
        if len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"':
            try:
                parsed_s = json.loads(stripped)
                if isinstance(parsed_s, str):
                    return parsed_s
            except json.JSONDecodeError:
                pass
        return stripped

    if not stripped:
        return ""
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    if stripped == "True":
        return True
    if stripped == "False":
        return False
    if stripped == "None":
        return None
    if (stripped.startswith("[") and stripped.endswith("]")) or (stripped.startswith("{") and stripped.endswith("}")):
        try:
            return ast.literal_eval(stripped)
        except Exception:
            pass
    return stripped


def _try_parse_xml_function_calls(
    text: str,
    func_schemas: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Parse Qwen3.5/3.8/4 XML `<function=name><parameter=k>v</parameter></function>` blocks."""
    matches = list(_XML_FUNCTION_RE.finditer(text))
    if not matches:
        return []
    calls: list[dict[str, Any]] = []
    for m_fn in matches:
        fname = m_fn.group(1).strip()
        if not fname:
            return []
        body = m_fn.group(2)
        props: dict[str, Any] = {}
        if isinstance(func_schemas, dict):
            fn_schema = func_schemas.get(_norm_func_name(fname)) or func_schemas.get(fname) or {}
            params_schema = fn_schema.get("parameters") or {}
            if isinstance(params_schema, dict) and isinstance(params_schema.get("properties"), dict):
                props = params_schema["properties"]
        args: dict[str, Any] = {}
        for m_p in _XML_PARAM_RE.finditer(body):
            pname = m_p.group(1).strip()
            if not pname:
                continue
            p_spec = props.get(pname) if isinstance(props, dict) else None
            etype = str(p_spec.get("type") or "") if isinstance(p_spec, dict) else ""
            args[pname] = _coerce_xml_param_value(m_p.group(2), expected_type=etype)
        calls.append({"name": fname, "arguments": args})
    return calls


def _parse_gemma4_value(src: str, pos: int) -> tuple[Any, int]:
    """Recursive-descent parser for Gemma 4 native tool call argument syntax (`<|"|>str<|"|>`, `{k:v}`, `[...]`)."""
    n = len(src)
    while pos < n and src[pos].isspace():
        pos += 1
    if pos >= n:
        raise ValueError("Unexpected EOF in Gemma 4 tool call")

    if src.startswith('<|"|>', pos):
        start = pos + 5
        end = src.find('<|"|>', start)
        if end == -1:
            raise ValueError("Unterminated Gemma 4 <|\"> string")
        return src[start:end], end + 5

    ch = src[pos]
    if ch == '"':
        dec = json.JSONDecoder()
        val, next_pos = dec.raw_decode(src, pos)
        return val, next_pos

    if ch == "{":
        pos += 1
        obj: dict[str, Any] = {}
        while True:
            while pos < n and src[pos].isspace():
                pos += 1
            if pos >= n:
                raise ValueError("Unterminated Gemma 4 dict")
            if src[pos] == "}":
                return obj, pos + 1
            if src.startswith('<|"|>', pos):
                key, pos = _parse_gemma4_value(src, pos)
                key_s = str(key)
            elif src[pos] == '"':
                key, pos = _parse_gemma4_value(src, pos)
                key_s = str(key)
            else:
                m_k = re.match(r"([A-Za-z_][A-Za-z0-9_.-]*)", src[pos:])
                if not m_k:
                    raise ValueError(f"Expected Gemma 4 dict key at pos {pos}")
                key_s = m_k.group(1)
                pos += len(key_s)
            while pos < n and src[pos].isspace():
                pos += 1
            if pos >= n or src[pos] != ":":
                raise ValueError(f"Expected ':' after key {key_s!r}")
            pos += 1
            val, pos = _parse_gemma4_value(src, pos)
            obj[key_s] = val
            while pos < n and src[pos].isspace():
                pos += 1
            if pos < n and src[pos] == ",":
                pos += 1
                continue
            if pos < n and src[pos] == "}":
                return obj, pos + 1
            raise ValueError(f"Expected ',' or '}}' in Gemma 4 dict at pos {pos}")

    if ch == "[":
        pos += 1
        arr: list[Any] = []
        while True:
            while pos < n and src[pos].isspace():
                pos += 1
            if pos >= n:
                raise ValueError("Unterminated Gemma 4 array")
            if src[pos] == "]":
                return arr, pos + 1
            val, pos = _parse_gemma4_value(src, pos)
            arr.append(val)
            while pos < n and src[pos].isspace():
                pos += 1
            if pos < n and src[pos] == ",":
                pos += 1
                continue
            if pos < n and src[pos] == "]":
                return arr, pos + 1
            raise ValueError(f"Expected ',' or ']' in Gemma 4 array at pos {pos}")

    m_lit = re.match(r"(true|false|null|True|False|None)\b", src[pos:])
    if m_lit:
        tok = m_lit.group(1)
        pos += len(tok)
        if tok in ("true", "True"):
            return True, pos
        if tok in ("false", "False"):
            return False, pos
        return None, pos

    m_num = re.match(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", src[pos:])
    if m_num:
        raw_num = m_num.group(0)
        pos += len(raw_num)
        if "." in raw_num or "e" in raw_num or "E" in raw_num:
            return float(raw_num), pos
        return int(raw_num), pos

    raise ValueError(f"Unexpected token in Gemma 4 value at pos {pos}: {src[pos:pos+20]!r}")


def _try_parse_gemma4_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse Gemma 4 native `<|tool_call>call:func_name{k:<|\"|>v<|\"|>}<tool_call|>` blocks."""
    matches = _GEMMA4_TOOL_CALL_RE.findall(text)
    if not matches:
        return []
    calls: list[dict[str, Any]] = []
    for block in matches:
        s = block.strip()
        m_head = re.match(r"call\s*:\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*(\{.*\})\s*$", s, flags=re.S)
        if not m_head:
            sub_j = _try_parse_json_calls(s)
            if sub_j:
                calls.extend(sub_j)
                continue
            return []
        fname = m_head.group(1).strip()
        arg_src = m_head.group(2)
        try:
            args_val, end_pos = _parse_gemma4_value(arg_src, 0)
            if not isinstance(args_val, dict) or arg_src[end_pos:].strip():
                return []
        except ValueError:
            return []
        calls.append({"name": fname, "arguments": args_val})
    return calls


def _try_parse_inkling_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse Inkling-2-Mini `<|content_invoke_tool_json|>{\"name\":...,\"args\":{...}}<|end_message|>` blocks."""
    matches = _INKLING_TOOL_CALL_RE.findall(text)
    if not matches:
        return []
    calls: list[dict[str, Any]] = []
    for block in matches:
        sub = _try_parse_json_calls(block)
        if not sub:
            return []
        calls.extend(sub)
    return calls


def extract_tool_calls(
    response_text: str,
    tool_calls: list[dict[str, Any]] | None = None,
    *,
    func_schemas: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Extract normalized tool calls from OpenAI `tool_calls` or text fallback.

    Returns `(calls, parse_error)` where each call is `{"name": str, "arguments": dict}`.
    """
    # 1. OpenAI structured tool_calls take strict precedence when non-empty
    if tool_calls:
        extracted: list[dict[str, Any]] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                return [], "invalid_tool_call_entry"
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = fn.get("name")
            if not isinstance(name, str) or not name.strip():
                return [], "missing_tool_name"
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                if not raw_args.strip():
                    args_dict: dict[str, Any] = {}
                else:
                    try:
                        parsed = json.loads(raw_args)
                    except json.JSONDecodeError as exc:
                        return [], f"invalid_arguments_json: {exc}"
                    if not isinstance(parsed, dict):
                        return [], "arguments_not_object"
                    args_dict = parsed
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                return [], "arguments_not_object"
            extracted.append({"name": name.strip(), "arguments": args_dict})
        return extracted, None

    # 1b. Inkling native raw tool-call blocks (must check raw response_text before wrapper tokens are stripped)
    raw_txt = str(response_text or "")
    if "<|content_invoke_tool_json|>" in raw_txt:
        ink_calls = _try_parse_inkling_tool_calls(raw_txt)
        if ink_calls:
            return ink_calls, None
        return [], "invalid_inkling_tool_call_payload"

    # 1c. Gemma 4 native `<|tool_call>call:name{...}<tool_call|>` blocks
    cleaned, _ = strip_thinking(response_text)
    if not cleaned:
        return [], None

    if "<|tool_call>" in cleaned:
        g4_calls = _try_parse_gemma4_tool_calls(cleaned)
        if g4_calls:
            return g4_calls, None
        return [], "invalid_gemma4_tool_call_payload"

    # 2. `<tool_call>...</tool_call>` blocks (JSON, Python AST, or Qwen3.5/3.8/4 XML `<function=...>`)
    tag_matches = _TOOL_CALL_TAG_RE.findall(cleaned)
    if tag_matches:
        calls: list[dict[str, Any]] = []
        for block in tag_matches:
            sub = (
                _try_parse_json_calls(block)
                or _try_parse_xml_function_calls(block, func_schemas=func_schemas)
                or _try_parse_python_calls(block)
            )
            if not sub:
                return [], "invalid_tool_call_tag_payload"
            calls.extend(sub)
        return calls, None

    # 2b. Bare Qwen3.5/3.8/4 `<function=...><parameter=...>...</function>` without outer `<tool_call>` wrapper
    xml_calls = _try_parse_xml_function_calls(cleaned, func_schemas=func_schemas)
    if xml_calls:
        return xml_calls, None

    # 3. Direct JSON or Python AST in full cleaned text
    direct = _try_parse_json_calls(cleaned)
    if direct:
        return direct, None
    ast_calls = _try_parse_python_calls(cleaned)
    if ast_calls:
        return ast_calls, None

    # 4. Fenced code blocks inside text
    fenced_blocks = [m.group(1).strip() for m in _FENCED_BLOCK_RE.finditer(cleaned) if m.group(1).strip()]
    for blk in fenced_blocks:
        sub = (
            _try_parse_json_calls(blk)
            or _try_parse_xml_function_calls(blk, func_schemas=func_schemas)
            or _try_parse_python_calls(blk)
        )
        if sub:
            return sub, None

    # 5. Embedded `[func(k=v), ...]` bracketed call list on a line
    for m_br in re.finditer(r"\[[A-Za-z_][^\[\]\n]{2,}\]", cleaned):
        sub = _try_parse_python_calls(m_br.group(0))
        if sub:
            return sub, None

    return [], None


def _check_schema_type(val: Any, spec: dict[str, Any] | None) -> bool:
    if not isinstance(spec, dict) or not spec:
        return True
    expected_type = str(spec.get("type") or "").strip().lower()
    if not expected_type or expected_type == "any":
        return True
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type in ("float", "number"):
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type in ("array", "tuple"):
        if not isinstance(val, (list, tuple)):
            return False
        item_spec = spec.get("items")
        if isinstance(item_spec, dict):
            return all(_check_schema_type(el, item_spec) for el in val)
        return True
    if expected_type in ("dict", "object"):
        if not isinstance(val, dict):
            return False
        sub_props = spec.get("properties")
        if isinstance(sub_props, dict):
            for k, v in val.items():
                if k in sub_props and v is not None and not _check_schema_type(v, sub_props[k]):
                    return False
        return True
    return True


def _standardize_bfcl_str(s: str) -> str:
    """Case- and separator-tolerant normalization matching BFCL AST string rules."""
    low = s.strip().lower()
    collapsed = re.sub(r"[\s,./_'\"-]+", "", low)
    return collapsed if collapsed else low


def _is_bfcl_argmap(obj: Any) -> bool:
    """Detect whether a dict in `possible_answer` maps sub-keys to acceptable-value lists."""
    return isinstance(obj, dict) and bool(obj) and all(isinstance(v, list) for v in obj.values())


def _match_dict_against_argmap(
    cand: dict[str, Any],
    gt_argmap: dict[str, list[Any]],
    props_spec: dict[str, Any] | None = None,
    required_keys: set[str] | None = None,
) -> tuple[bool, str | None]:
    req_set = set(required_keys or ())
    # Reject unknown extra arguments not in ground truth argmap
    for ck in cand:
        if ck not in gt_argmap:
            return False, f"unexpected_arg:{ck}"

    for pk, acceptable in gt_argmap.items():
        if not isinstance(acceptable, list):
            acceptable = [acceptable]
        is_optional = ("" in acceptable) or (None in acceptable)
        if pk not in cand:
            if is_optional:
                continue
            if pk in req_set or not is_optional:
                return False, f"missing_arg:{pk}"
            continue

        cval = cand[pk]
        if cval is None:
            if None in acceptable:
                continue
            return False, f"null_not_allowed:{pk}"

        p_spec = props_spec.get(pk) if isinstance(props_spec, dict) else None
        if not _check_schema_type(cval, p_spec):
            return False, f"type_mismatch:{pk}"

        if not _value_matches_acceptable(cval, acceptable, p_spec):
            return False, f"value_mismatch:{pk}"

    return True, None


def _single_value_matches(cand: Any, ref: Any, spec: dict[str, Any] | None = None) -> bool:
    if ref is None:
        return cand is None
    if isinstance(ref, bool) or isinstance(cand, bool):
        return isinstance(cand, bool) and isinstance(ref, bool) and cand == ref
    if isinstance(ref, (int, float)) and isinstance(cand, (int, float)):
        fa, fb = float(cand), float(ref)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        return abs(fa - fb) <= 1e-6 * max(1.0, abs(fb))
    if isinstance(ref, str) and isinstance(cand, str):
        if cand == ref:
            return True
        if re.sub(r"\s+", " ", cand.strip().lower()) == re.sub(r"\s+", " ", ref.strip().lower()):
            return True
        # Punctuation-insensitive fallback for strings with alphanumeric content
        if any(ch.isalnum() for ch in cand) and any(ch.isalnum() for ch in ref):
            return _standardize_bfcl_str(cand) == _standardize_bfcl_str(ref)
        return False
    if isinstance(ref, dict) and isinstance(cand, dict):
        if _is_bfcl_argmap(ref):
            sub_props = spec.get("properties") if isinstance(spec, dict) else None
            ok, _ = _match_dict_against_argmap(cand, ref, props_spec=sub_props)
            if ok:
                return True
        # Direct literal dict equality fallback
        if set(cand.keys()) == set(ref.keys()):
            return all(_single_value_matches(cand[k], ref[k]) for k in ref)
        return False
    if isinstance(ref, list) and isinstance(cand, (list, tuple)):
        if len(cand) != len(ref):
            return False
        item_spec = spec.get("items") if isinstance(spec, dict) else None
        return all(_single_value_matches(c, r, item_spec) for c, r in zip(cand, ref))
    return cand == ref


def _value_matches_acceptable(
    cand: Any,
    acceptable_list: list[Any],
    spec: dict[str, Any] | None = None,
) -> bool:
    for ref in acceptable_list:
        if _single_value_matches(cand, ref, spec):
            return True
    return False


def _match_single_call(
    cand_call: dict[str, Any],
    gt_call: dict[str, Any],
    func_schemas: dict[str, dict[str, Any]],
) -> tuple[bool, str | None]:
    if not isinstance(gt_call, dict) or len(gt_call) != 1:
        return False, "invalid_ground_truth"
    gt_fname, gt_argmap = next(iter(gt_call.items()))
    if _norm_func_name(cand_call.get("name", "")) != _norm_func_name(gt_fname):
        return False, f"function_name_mismatch:{cand_call.get('name')}!={gt_fname}"

    fn_schema = func_schemas.get(_norm_func_name(gt_fname)) or {}
    params_schema = fn_schema.get("parameters") or {}
    props_spec = params_schema.get("properties") if isinstance(params_schema, dict) else {}
    required_keys = set(params_schema.get("required") or []) if isinstance(params_schema, dict) else set()

    cand_args = cand_call.get("arguments")
    if not isinstance(cand_args, dict):
        return False, "arguments_not_dict"

    return _match_dict_against_argmap(
        cand_args,
        gt_argmap,
        props_spec=props_spec,
        required_keys=required_keys,
    )


def _max_bipartite_match(adj: list[list[int]], n_right: int) -> int:
    """Exact Kuhn augmenting-path maximum matching for order-insensitive parallel calls."""
    match_right = [-1] * n_right

    def _dfs(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_right[v] == -1 or _dfs(match_right[v], visited):
                match_right[v] = u
                return True
        return False

    matched = 0
    for u in range(len(adj)):
        visited = [False] * n_right
        if _dfs(u, visited):
            matched += 1
    return matched


def score_bfcl_item(
    item: dict[str, Any],
    response_text: str,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score a single BFCL item across `simple`, `multiple`, `parallel`, `live`, `irrelevance`."""
    item_id = item.get("id")
    category = str(item.get("category") or "").strip().lower()
    expect_no_call = bool(item.get("expect_no_call")) or category == "irrelevance"

    func_schemas: dict[str, dict[str, Any]] = {}
    for fn in item.get("function") or []:
        if isinstance(fn, dict) and fn.get("name"):
            func_schemas[_norm_func_name(str(fn["name"]))] = fn

    extracted, parse_err = extract_tool_calls(response_text, tool_calls=tool_calls, func_schemas=func_schemas)

    if expect_no_call:
        passed = (parse_err is None) and (len(extracted) == 0)
        return {
            "id": item_id,
            "category": category or "irrelevance",
            "passed": passed,
            "expected_calls": 0,
            "actual_calls": len(extracted),
            "reason": None if passed else (parse_err or "hallucinated_tool_call_on_irrelevance"),
        }

    if parse_err is not None:
        return {
            "id": item_id,
            "category": category,
            "passed": False,
            "expected_calls": len(item.get("possible_answer") or []),
            "actual_calls": 0,
            "reason": parse_err,
        }

    possible_answer = item.get("possible_answer") or []
    if not isinstance(possible_answer, list) or not possible_answer:
        return {
            "id": item_id,
            "category": category,
            "passed": False,
            "expected_calls": 0,
            "actual_calls": len(extracted),
            "reason": "missing_possible_answer",
        }

    if len(extracted) != len(possible_answer):
        return {
            "id": item_id,
            "category": category,
            "passed": False,
            "expected_calls": len(possible_answer),
            "actual_calls": len(extracted),
            "reason": f"call_count_mismatch:{len(extracted)}!={len(possible_answer)}",
        }

    # Fast path for single call with concrete failure reason
    if len(possible_answer) == 1:
        ok, reason = _match_single_call(extracted[0], possible_answer[0], func_schemas)
        return {
            "id": item_id,
            "category": category,
            "passed": ok,
            "expected_calls": 1,
            "actual_calls": 1,
            "reason": reason,
        }

    # Order-insensitive exact bipartite matching for parallel multi-call items
    adj: list[list[int]] = []
    first_reason: str | None = None
    for cand in extracted:
        edges: list[int] = []
        for j, gt in enumerate(possible_answer):
            ok, reason = _match_single_call(cand, gt, func_schemas)
            if ok:
                edges.append(j)
            elif first_reason is None and reason:
                first_reason = reason
        adj.append(edges)

    matched = _max_bipartite_match(adj, len(possible_answer))
    passed = matched == len(possible_answer)
    return {
        "id": item_id,
        "category": category,
        "passed": passed,
        "expected_calls": len(possible_answer),
        "actual_calls": len(extracted),
        "matched_calls": matched,
        "reason": None if passed else (first_reason or "parallel_matching_failed"),
    }
