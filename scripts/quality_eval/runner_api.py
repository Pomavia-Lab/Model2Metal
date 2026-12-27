"""Pure-stdlib concurrent OpenAI-compatible inference runner for M2M-QSuite v2.1.

Supports local inference engines (`oMLX`, `Splash`, `llama.cpp`), direct vendor
endpoints, and `OpenRouter` (with mandatory BF16/FP16/FP8 quantization pinning
and `allow_fallbacks: false` to prevent silent FP4 denominator pollution).

Key features:
- Zero mandatory third-party dependencies (`urllib.request` + `ThreadPoolExecutor`).
- Per-item JSONL checkpoint & crash-safe resume (0 duplicate calls for completed items).
- Automatic thinking-block stripping (`<think>`, `<thought>`, `<|thought|>`) with
  unclosed-tag truncation detection.
- Automatic bucket-level truncation monitor (`> 2.0%` triggers one retry at `max_tokens_hard`).
- Layer 2 long-context audit (`16K/32K 3-Needle` + `20-item 16K IFEval` haystack wrapper)
  and 20-prompt long-generation `ngram_loop_rate` probes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

DEFAULT_MAX_TOKENS_BY_DIM: dict[str, int] = {
    "code": 8192,
    "reason": 8192,
    "tool": 4096,
    "instruct": 4096,
}

DEFAULT_OPENROUTER_QUANTIZATIONS: tuple[str, ...] = ("bf16", "fp16", "fp8")

# 20 deterministic long-generation prompts for repetition loop detection
FROZEN_LOOP_PROMPTS: tuple[str, ...] = (
    "Explain why Apple Silicon unified memory eliminates PCIe host-to-device transfer bottlenecks during autoregressive token decoding, comparing memory bandwidth bounds with arithmetic intensity.",
    "Write a concise architectural comparison between Multi-Head Latent Attention (MLA) and Grouped-Query Attention (GQA) for 32K context KV cache footprint.",
    "Implement an iterative Python function for topological sorting of a directed acyclic graph using Kahn's algorithm and explain how cycle detection works.",
    "Prove by contradiction that the square root of 2 is irrational, clearly labeling every algebraic step.",
    "Design a JSON schema for an industrial IoT telemetry packet containing sensor ID, monotonic timestamp, calibration status, and three-axis accelerometer readings.",
    "Summarize the thermodynamic cycle of a combined-cycle gas turbine power plant and explain why bottoming steam Rankine stages raise thermal efficiency.",
    "Write a Rust function that parses `key=value` configuration lines while ignoring `#` comments and trimming surrounding whitespace.",
    "Compare B-trees and Log-Structured Merge (LSM) trees under write-heavy versus point-read-heavy storage workloads.",
    "Explain how speculative decoding with a lightweight draft head preserves the exact target model output distribution via rejection sampling.",
    "Derive the closed-form sum of a finite geometric series and state the convergence condition as the number of terms approaches infinity.",
    "Write a SQL query using window functions to compute a 7-day rolling revenue average and rank top-3 products per region.",
    "Describe how TCP congestion control transitions between slow start, congestion avoidance, and fast recovery upon triple duplicate acknowledgments.",
    "Explain the difference between bfloat16 and IEEE 754 float16 exponent/mantissa layouts and when float16 clamping is required.",
    "Write a clean TypeScript generic debounce utility function with TypeScript type annotations and cancellation support.",
    "Outline the biochemical role of CRISPR-Cas9 guide RNA seed sequences in recognizing protospacer adjacent motifs.",
    "Explain how RoPE (Rotary Position Embedding) encodes relative token distances via complex plane rotations of query and key vectors.",
    "Write a C++20 function that merges two sorted `std::vector<int>` sequences in linear time without extra reallocations.",
    "Analyze why per-group symmetric/affine 4-bit weight quantization (group_size=64) outperforms per-tensor quantization on outlier channels.",
    "Describe the Raft consensus protocol leader election timer randomization and why split votes resolve quickly.",
    "用简明严谨的中文解释为什么零换页（Zero-Swap）是评估本地大模型真实可用吞吐量的硬性物理红线。",
)

_CLOSED_THINK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<think>.*?</think>", flags=re.S | re.I),
    re.compile(r"<thought>.*?</thought>", flags=re.S | re.I),
    re.compile(r"<\|thought\|>.*?<\|/thought\|>", flags=re.S | re.I),
    re.compile(r"<\|thought\|>.*?<\|answer\|>", flags=re.S | re.I),
    re.compile(r"<\|channel>thought\b.*?<channel\|>", flags=re.S | re.I),
    re.compile(r"<\|content_thinking\|>.*?<\|end_message\|>", flags=re.S | re.I),
    re.compile(r"<\|content_thinking\|>.*?<\|content_text\|>", flags=re.S | re.I),
)

_OPEN_THINK_RE = re.compile(
    r"(?:<think>|<thought>|<\|thought\|>|<\|channel>thought\b|<\|content_thinking\|>)",
    flags=re.I,
)
_STRAY_CLOSE_THINK_RE = re.compile(
    r"(?:</think>|</thought>|<\|/thought\|>|<\|answer\|>|<channel\|>)", flags=re.I
)
_INKLING_WRAPPER_TOKEN_RE = re.compile(
    r"(?:<\|message_model\|>|<\|content_text\|>|<\|end_message\|>|<\|content_model_end_sampling\|>)",
    flags=re.I,
)


def strip_thinking(
    text: str,
    reasoning_content: str | None = None,
) -> tuple[str, bool]:
    """Strip thinking/reasoning blocks and detect unclosed-tag truncation.

    Supports `<think>...</think>`, `<thought>...</thought>`,
    `<|thought|>...<|/thought|>`, and `<|thought|>...<|answer|>`.

    Returns:
        `(final_text, unclosed_think)` where `unclosed_think=True` if an opening
        reasoning tag lacks a matching closing tag (or if `text` is completely
        empty while `reasoning_content` is non-empty).
    """
    raw = str(text or "")
    rc = str(reasoning_content or "")

    cleaned = raw
    for pat in _CLOSED_THINK_PATTERNS:
        cleaned = pat.sub("", cleaned)

    unclosed = False

    # Catch unclosed opening tag remaining after closed pairs were removed
    m_open = _OPEN_THINK_RE.search(cleaned)
    if m_open:
        unclosed = True
        cleaned = cleaned[: m_open.start()]

    # Some chat templates inject opening `<think>` in the prompt so completion
    # only emits `...reasoning...</think>final answer`. Keep text after the last closing tag.
    if not unclosed:
        close_matches = list(_STRAY_CLOSE_THINK_RE.finditer(cleaned))
        if close_matches:
            cleaned = cleaned[close_matches[-1].end() :]

    # Strip leaked Inkling message wrapper tokens without touching regular text
    cleaned = _INKLING_WRAPPER_TOKEN_RE.sub("", cleaned)

    final_text = cleaned.strip()

    # Check reasoning_content-only truncation: model put thoughts in reasoning_content
    # and never emitted final text in content.
    if not final_text and rc.strip():
        unclosed = True
    elif rc.strip():
        # If reasoning_content itself contains an explicit unclosed tag AND no final text
        rc_clean = rc
        for pat in _CLOSED_THINK_PATTERNS:
            rc_clean = pat.sub("", rc_clean)
        if _OPEN_THINK_RE.search(rc_clean) and not final_text:
            unclosed = True

    return final_text, unclosed


def _is_openrouter_url(base_url: str) -> bool:
    return "openrouter.ai" in str(base_url or "").lower()


def _resolve_chat_url(base_url: str) -> str:
    url = str(base_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("base_url must be a non-empty HTTP(S) URL")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1") or url.endswith("/v4"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _sanitize_json_schema(schema: Any) -> Any:
    """Convert BFCL Python-typed parameter schemas (`dict`/`float`/`any`) to valid OpenAI JSON Schema."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    type_map = {
        "dict": "object",
        "float": "number",
        "tuple": "array",
    }
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            low = v.strip().lower()
            if low == "any":
                # Valid JSON Schema omits "type" to permit any JSON type
                continue
            out[k] = type_map.get(low, low)
        elif k == "properties" and isinstance(v, dict):
            out[k] = {pk: _sanitize_json_schema(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            out[k] = _sanitize_json_schema(v)
        else:
            out[k] = v
    if "properties" in out and "type" not in out:
        out["type"] = "object"
    return out


def _bfcl_functions_to_openai_tools(functions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for fn in functions:
        if not isinstance(fn, dict):
            continue
        raw_name = str(fn.get("name") or "").strip()
        # OpenAI-compatible gateways often reject dots in tool names; bfcl_scorer normalizes `.` vs `_`.
        safe_name = raw_name.replace(".", "_")
        params = _sanitize_json_schema(fn.get("parameters") or {"type": "object", "properties": {}})
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": safe_name,
                    "description": str(fn.get("description") or ""),
                    "parameters": params,
                },
            }
        )
    return tools


def _infer_item_dimension(item: dict[str, Any]) -> str:
    dim = str(item.get("dimension") or "").strip().lower()
    if dim in DEFAULT_MAX_TOKENS_BY_DIM:
        return dim
    bench = str(item.get("benchmark") or item.get("sub_benchmark") or "").strip().lower()
    if "lcb" in bench or "question_content" in item:
        return "code"
    if "bfcl" in bench or "function" in item:
        return "tool"
    if "math" in bench or "gpqa" in bench or "problem" in item:
        return "reason"
    if "ifeval" in bench or "instruction_id_list" in item:
        return "instruct"
    return "instruct"


def _deep_merge_payload(target: dict[str, Any], patch: dict[str, Any]) -> None:
    """Merge `patch` into `target`, preserving nested `provider` guardrail and `chat_template_kwargs`."""
    for k, v in patch.items():
        if k == "provider" and "provider" in target and isinstance(v, dict) and isinstance(target["provider"], dict):
            merged = dict(target["provider"])
            merged.update(v)
            if "allow_fallbacks" not in v:
                merged["allow_fallbacks"] = False
            target["provider"] = merged
        elif (
            k == "chat_template_kwargs"
            and isinstance(v, dict)
            and isinstance(target.get("chat_template_kwargs"), dict)
        ):
            merged_ctk = dict(target["chat_template_kwargs"])
            merged_ctk.update(v)
            target["chat_template_kwargs"] = merged_ctk
        else:
            target[k] = dict(v) if isinstance(v, dict) else v


def build_chat_payload(
    item: dict[str, Any],
    *,
    model: str,
    max_tokens: int | None = None,
    temperature: float = 0.0,
    seed: int = 42,
    is_openrouter: bool = False,
    base_url: str | None = None,
    provider_quantizations: Sequence[str] | None = None,
    provider_order: Sequence[str] | None = None,
    extra_body: dict[str, Any] | None = None,
    disable_thinking_dims: Sequence[str] | None = None,
    enable_thinking_dims: Sequence[str] | None = None,
    dim_extra_body: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible `/v1/chat/completions` JSON payload for a benchmark item.

    Enforces the OpenRouter precision guardrail (`provider.quantizations` +
    `allow_fallbacks: false`) whenever `is_openrouter=True`, `"openrouter.ai"` is
    present in `base_url`, or `provider_quantizations` is specified.
    """
    dim = _infer_item_dimension(item)
    eff_max_tokens = (
        int(max_tokens)
        if max_tokens is not None
        else DEFAULT_MAX_TOKENS_BY_DIM.get(dim, 4096)
    )

    messages: list[dict[str, Any]] = []
    tools: list[dict[str, Any]] | None = None

    if dim == "code":
        q_content = str(item.get("question_content") or item.get("prompt") or "").strip()
        starter = str(item.get("starter_code") or "").strip()
        testtype = str(item.get("testtype") or ("functional" if starter else "stdin")).strip().lower()
        if testtype == "functional" or starter:
            user_prompt = (
                "Solve the following programming problem in Python 3.\n"
                "Complete the exact starter code (`class Solution` and method signature) "
                "and place your complete final Python 3 code inside a single ```python ... ``` block.\n\n"
                f"{q_content}\n\n"
                f"Starter code:\n```python\n{starter}\n```"
            )
        else:
            user_prompt = (
                "Solve the following competitive programming problem in Python 3.\n"
                "Read input from standard input (`sys.stdin`) and write output to standard output (`print`).\n"
                "Place your complete standalone Python 3 solution inside a single ```python ... ``` block.\n\n"
                f"{q_content}"
            )
        messages.append({"role": "user", "content": user_prompt})

    elif dim == "tool":
        sys_instruction = (
            "You are a precise function-calling assistant. Use the provided tools when and only when "
            "they directly answer the user's request, matching all required parameter names and types. "
            "If multiple calls are needed, emit all required tool calls in parallel. "
            "If none of the provided tools can fulfill the request, do NOT invoke any tool and answer in text."
        )
        raw_q = item.get("question")
        extracted_msgs: list[dict[str, Any]] = []
        if isinstance(raw_q, list) and raw_q:
            first = raw_q[0]
            if isinstance(first, list):
                extracted_msgs = [dict(m) for m in first if isinstance(m, dict)]
            elif isinstance(first, dict):
                extracted_msgs = [dict(m) for m in raw_q if isinstance(m, dict)]
        elif isinstance(raw_q, str):
            extracted_msgs = [{"role": "user", "content": raw_q}]
        elif item.get("prompt"):
            extracted_msgs = [{"role": "user", "content": str(item["prompt"])}]

        has_system = any(m.get("role") == "system" for m in extracted_msgs)
        if has_system:
            for m in extracted_msgs:
                if m.get("role") == "system":
                    m = {**m, "content": f"{sys_instruction}\n\n{m.get('content', '')}".strip()}
                messages.append(m)
        else:
            messages.append({"role": "system", "content": sys_instruction})
            messages.extend(extracted_msgs)

        funcs = item.get("function") or item.get("functions") or []
        if funcs:
            tools = _bfcl_functions_to_openai_tools(funcs)

    elif dim == "reason":
        sub = str(item.get("sub_benchmark") or "").strip().lower()
        problem = str(item.get("problem") or item.get("prompt") or "").strip()
        choices = item.get("choices")
        if sub == "gpqa_diamond" or isinstance(choices, dict):
            choice_lines: list[str] = []
            if isinstance(choices, dict):
                for letter in ("A", "B", "C", "D"):
                    if letter in choices:
                        choice_lines.append(f"{letter}) {choices[letter]}")
            choices_block = "\n".join(choice_lines)
            user_prompt = (
                f"{problem}\n\n"
                f"Choices:\n{choices_block}\n\n"
                "Reason carefully and put only your final choice letter inside "
                "\\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}."
            )
        else:
            user_prompt = (
                f"{problem}\n\n"
                "Solve the problem step by step and put your final simplified answer inside \\boxed{...}."
            )
        messages.append({"role": "user", "content": user_prompt})

    else:
        # IFEval (`instruct`): pass the raw prompt verbatim to avoid interfering with strict format constraints
        raw_prompt = str(item.get("prompt") or "")
        messages.append({"role": "user", "content": raw_prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": eff_max_tokens,
        "temperature": float(temperature),
        "seed": int(seed),
    }
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    # OpenRouter FP8/BF16 precision guardrail (prevents silent FP4 denominator pollution)
    eff_openrouter = bool(is_openrouter) or _is_openrouter_url(base_url or "")
    if eff_openrouter or provider_quantizations is not None:
        quants = list(provider_quantizations) if provider_quantizations is not None else list(DEFAULT_OPENROUTER_QUANTIZATIONS)
        provider_cfg: dict[str, Any] = {
            "quantizations": quants,
            "allow_fallbacks": False,
        }
        if provider_order:
            provider_cfg["order"] = list(provider_order)
        payload["provider"] = provider_cfg

    if extra_body:
        _deep_merge_payload(payload, extra_body)

    if dim_extra_body and isinstance(dim_extra_body, dict):
        dim_patch = dim_extra_body.get(dim)
        if isinstance(dim_patch, dict) and dim_patch:
            _deep_merge_payload(payload, dim_patch)

    if enable_thinking_dims:
        think_set = {str(d).strip().lower() for d in enable_thinking_dims if str(d).strip()}
        if dim in think_set:
            ctk = dict(payload.get("chat_template_kwargs") or {}) if isinstance(payload.get("chat_template_kwargs"), dict) else {}
            ctk["enable_thinking"] = True
            payload["chat_template_kwargs"] = ctk

    if disable_thinking_dims:
        no_think_set = {str(d).strip().lower() for d in disable_thinking_dims if str(d).strip()}
        if dim in no_think_set:
            ctk = dict(payload.get("chat_template_kwargs") or {}) if isinstance(payload.get("chat_template_kwargs"), dict) else {}
            ctk["enable_thinking"] = False
            payload["chat_template_kwargs"] = ctk

    return payload


def query_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    *,
    api_key: str = "m2m-local-bench",
    timeout_s: float = 300.0,
    max_retries: int = 3,
    retry_backoff_s: float = 1.5,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """POST a chat completion payload via stdlib `urllib.request` with transient retry."""
    url = _resolve_chat_url(base_url)
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "Model2Metal-QualityEval/2.1",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if _is_openrouter_url(url):
        headers.setdefault("HTTP-Referer", "https://model2metal.dev")
        headers.setdefault("X-Title", "Model2Metal Quality Eval v2.1")
    if extra_headers:
        headers.update(extra_headers)

    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err: Exception | None = None
    t0 = time.monotonic()

    for attempt in range(max(1, max_retries)):
        req = urllib.request.Request(url, data=encoded, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_bytes = resp.read()
            elapsed = round(time.monotonic() - t0, 3)
            body = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            return _parse_chat_response(body, payload=payload, elapsed_s=elapsed)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body or exc.reason}")
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(retry_backoff_s * (2 ** attempt))
                continue
            raise last_err from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(retry_backoff_s * (2 ** attempt))
                continue
            raise

    assert last_err is not None
    raise last_err


def _parse_chat_response(
    body: dict[str, Any],
    *,
    payload: dict[str, Any],
    elapsed_s: float,
) -> dict[str, Any]:
    choices = body.get("choices") or []
    choice0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = choice0.get("message") or {}
    raw_content = msg.get("content")
    if raw_content is None:
        raw_content = ""
    elif not isinstance(raw_content, str):
        # Some OpenAI-compatible gateways return structured content parts
        if isinstance(raw_content, list):
            parts = [
                str(p.get("text") or "")
                for p in raw_content
                if isinstance(p, dict)
            ]
            raw_content = "\n".join(parts)
        else:
            raw_content = str(raw_content)

    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, str):
        reasoning = str(reasoning)

    tool_calls = msg.get("tool_calls") or []
    if not isinstance(tool_calls, list):
        tool_calls = []

    finish_reason = choice0.get("finish_reason")
    final_answer, unclosed_think = strip_thinking(raw_content, reasoning_content=reasoning)

    # A valid tool_calls response legitimately has empty text content alongside reasoning_content
    if tool_calls and not raw_content.strip():
        unclosed_think = False

    truncated = (finish_reason == "length") or unclosed_think

    return {
        "provider": body.get("provider"),
        "model": body.get("model") or payload.get("model"),
        "requested_model": payload.get("model"),
        "finish_reason": finish_reason,
        "usage": body.get("usage") or {},
        "raw_content": raw_content,
        "reasoning_content": reasoning,
        "tool_calls": tool_calls,
        "final_answer": final_answer,
        "unclosed_think": unclosed_think,
        "truncated": truncated,
        "max_tokens_used": int(payload.get("max_tokens") or 0),
        "elapsed_s": elapsed_s,
    }


def load_jsonl_checkpoint(output_jsonl: Path | str) -> dict[str, dict[str, Any]]:
    """Load latest prediction record per `id` from a JSONL file, ignoring truncated trailing lines."""
    path = Path(output_jsonl)
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # Crash mid-write on trailing line; safe to ignore on resume
                continue
            if isinstance(obj, dict) and obj.get("id") is not None:
                records[str(obj["id"])] = obj
    return records


def _flatten_items(
    items: Sequence[dict[str, Any]] | dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    if isinstance(items, dict):
        flat: list[dict[str, Any]] = []
        for dim, rows in items.items():
            for row in rows:
                entry = dict(row)
                entry.setdefault("dimension", dim)
                flat.append(entry)
        return flat
    return [dict(row) for row in items]


def run_benchmark_suite(
    *,
    base_url: str,
    model: str,
    items: Sequence[dict[str, Any]] | dict[str, list[dict[str, Any]]],
    output_jsonl: Path | str,
    api_key: str = "m2m-local-bench",
    concurrency: int = 4,
    temperature: float = 0.0,
    seed: int = 42,
    max_tokens: int | None = None,
    max_tokens_by_dim: dict[str, int] | None = None,
    max_tokens_hard: int = 8192,
    timeout_s: float = 300.0,
    max_retries: int = 3,
    retry_backoff_s: float = 1.5,
    resume: bool = True,
    auto_retry_truncated: bool = True,
    truncation_retry_threshold_pct: float = 0.0,
    is_openrouter: bool | None = None,
    provider_quantizations: Sequence[str] | None = None,
    provider_order: Sequence[str] | None = None,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, Any] | None = None,
    disable_thinking_dims: Sequence[str] | None = None,
    enable_thinking_dims: Sequence[str] | None = None,
    dim_extra_body: dict[str, dict[str, Any]] | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run concurrent OpenAI-compatible inference with JSONL checkpoint/resume & truncation auto-retry."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    flat_items = _flatten_items(items)
    eff_openrouter = _is_openrouter_url(base_url) if is_openrouter is None else bool(is_openrouter)

    # Load checkpoint if resuming
    existing: dict[str, dict[str, Any]] = {}
    if resume and out_path.is_file():
        existing = load_jsonl_checkpoint(out_path)
    elif not resume and out_path.is_file():
        out_path.unlink()

    completed_ids = {
        item_id
        for item_id, rec in existing.items()
        if rec.get("error") is None
    }

    pending_items = [
        item for item in flat_items if str(item.get("id")) not in completed_ids
    ]

    write_lock = threading.Lock()
    latest_by_id: dict[str, dict[str, Any]] = dict(existing)
    dim_budgets = dict(DEFAULT_MAX_TOKENS_BY_DIM)
    if max_tokens_by_dim:
        dim_budgets.update(max_tokens_by_dim)
    no_think_set = {str(d).strip().lower() for d in (disable_thinking_dims or ()) if str(d).strip()}
    if isinstance(dim_extra_body, dict):
        for dk, dpatch in dim_extra_body.items():
            if not isinstance(dpatch, dict):
                continue
            eff = dpatch.get("reasoning_effort")
            if eff is None and isinstance(dpatch.get("chat_template_kwargs"), dict):
                eff = dpatch["chat_template_kwargs"].get("reasoning_effort")
            if isinstance(eff, str) and eff.strip().lower() in ("none", "minimal", "low"):
                no_think_set.add(str(dk).strip().lower())
            elif isinstance(eff, (int, float)) and not isinstance(eff, bool) and float(eff) <= 0.25:
                no_think_set.add(str(dk).strip().lower())

    api_calls_made = 0
    retried_truncated_count = 0

    def _run_batch(
        batch: list[dict[str, Any]],
        *,
        override_max_tokens: int | None,
        override_max_tokens_by_dim: dict[str, int] | None = None,
        attempt_num: int,
    ) -> None:
        nonlocal api_calls_made
        if not batch:
            return
        total_batch = len(batch)
        done_batch = 0

        def _worker(item: dict[str, Any]) -> dict[str, Any]:
            dim = _infer_item_dimension(item)
            item_id = str(item.get("id"))
            if override_max_tokens_by_dim and dim in override_max_tokens_by_dim:
                budget = int(override_max_tokens_by_dim[dim])
            elif override_max_tokens is not None:
                budget = int(override_max_tokens)
            elif max_tokens is not None:
                budget = int(max_tokens)
            else:
                budget = int(dim_budgets.get(dim, 4096))

            payload = build_chat_payload(
                item,
                model=model,
                max_tokens=budget,
                temperature=temperature,
                seed=seed,
                is_openrouter=eff_openrouter,
                provider_quantizations=provider_quantizations,
                provider_order=provider_order,
                extra_body=extra_body,
                disable_thinking_dims=disable_thinking_dims,
                enable_thinking_dims=enable_thinking_dims,
                dim_extra_body=dim_extra_body,
            )
            try:
                resp = query_chat_completion(
                    base_url,
                    payload,
                    api_key=api_key,
                    timeout_s=timeout_s,
                    max_retries=max_retries,
                    retry_backoff_s=retry_backoff_s,
                    extra_headers=extra_headers,
                )
                rec: dict[str, Any] = {
                    "id": item_id,
                    "dimension": dim,
                    "benchmark": item.get("benchmark"),
                    "sub_benchmark": item.get("sub_benchmark"),
                    "category": item.get("category"),
                    **resp,
                    "attempt": attempt_num,
                    "error": None,
                }
            except Exception as exc:
                rec = {
                    "id": item_id,
                    "dimension": dim,
                    "benchmark": item.get("benchmark"),
                    "sub_benchmark": item.get("sub_benchmark"),
                    "category": item.get("category"),
                    "provider": None,
                    "model": model,
                    "requested_model": model,
                    "finish_reason": "error",
                    "usage": {},
                    "raw_content": "",
                    "reasoning_content": None,
                    "tool_calls": [],
                    "final_answer": "",
                    "unclosed_think": False,
                    "truncated": False,
                    "max_tokens_used": budget,
                    "elapsed_s": 0.0,
                    "attempt": attempt_num,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            return rec

        with out_path.open("a", encoding="utf-8") as fh:
            with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
                future_map = {pool.submit(_worker, item): item for item in batch}
                for fut in as_completed(future_map):
                    rec = fut.result()
                    line = json.dumps(rec, ensure_ascii=False)
                    with write_lock:
                        fh.write(line + "\n")
                        fh.flush()
                        latest_by_id[str(rec["id"])] = rec
                        api_calls_made += 1
                        done_batch += 1
                    if progress_callback is not None:
                        progress_callback(done_batch, total_batch, rec)

    # Pass 1: run all pending items
    _run_batch(pending_items, override_max_tokens=None, attempt_num=1)

    # Pass 2: auto-retry truncated items once if any bucket exceeds threshold (default 2.0%)
    if auto_retry_truncated and flat_items:
        item_lookup = {str(it.get("id")): it for it in flat_items}
        buckets: dict[str, list[dict[str, Any]]] = {}
        for it in flat_items:
            iid = str(it.get("id"))
            rec = latest_by_id.get(iid)
            if rec is None or rec.get("error") is not None:
                continue
            dim = str(rec.get("dimension") or _infer_item_dimension(it))
            buckets.setdefault(dim, []).append(rec)

        retry_items: list[dict[str, Any]] = []
        retry_target_default = int(max_tokens_hard)
        retry_targets_by_dim: dict[str, int] = {}
        for dim, recs in buckets.items():
            if not recs:
                continue
            no_think_cap = 24576 if dim == "code" else (16384 if dim == "reason" else 8192)
            dim_retry_target = min(retry_target_default, no_think_cap) if dim in no_think_set else retry_target_default
            retry_targets_by_dim[dim] = dim_retry_target
            trunc_recs = [r for r in recs if r.get("truncated")]
            rate_pct = (len(trunc_recs) / len(recs)) * 100.0
            if trunc_recs and rate_pct >= float(truncation_retry_threshold_pct):
                for r in trunc_recs:
                    used = int(r.get("max_tokens_used") or 0)
                    if used < dim_retry_target:
                        orig = item_lookup.get(str(r["id"]))
                        if orig is not None:
                            retry_items.append(orig)

        if retry_items:
            retried_truncated_count = len(retry_items)
            _run_batch(
                retry_items,
                override_max_tokens=retry_target_default,
                override_max_tokens_by_dim=retry_targets_by_dim,
                attempt_num=2,
            )

    # Aggregate final summary from latest record per requested item
    per_dim: dict[str, dict[str, Any]] = {}
    providers_seen: set[str] = set()
    models_seen: set[str] = set()
    total_ok = 0
    total_err = 0
    total_trunc = 0

    for it in flat_items:
        iid = str(it.get("id"))
        dim = _infer_item_dimension(it)
        dstat = per_dim.setdefault(
            dim,
            {"total": 0, "completed": 0, "errors": 0, "truncated": 0, "truncation_rate_pct": 0.0},
        )
        dstat["total"] += 1
        rec = latest_by_id.get(iid)
        if rec is None:
            continue
        if rec.get("provider"):
            providers_seen.add(str(rec["provider"]))
        if rec.get("model"):
            models_seen.add(str(rec["model"]))
        if rec.get("error") is not None:
            total_err += 1
            dstat["errors"] += 1
        else:
            total_ok += 1
            dstat["completed"] += 1
            if rec.get("truncated"):
                total_trunc += 1
                dstat["truncated"] += 1

    for dstat in per_dim.values():
        comp = dstat["completed"]
        dstat["truncation_rate_pct"] = round((dstat["truncated"] / comp) * 100.0, 2) if comp else 0.0

    overall_trunc_pct = round((total_trunc / total_ok) * 100.0, 2) if total_ok else 0.0

    return {
        "output_jsonl": str(out_path),
        "total_items": len(flat_items),
        "resumed_skipped": len(flat_items) - len(pending_items),
        "api_calls_made": api_calls_made,
        "completed": total_ok,
        "errors": total_err,
        "retried_truncated": retried_truncated_count,
        "truncated_count": total_trunc,
        "truncation_rate_pct": overall_trunc_pct,
        "per_dimension": per_dim,
        "providers_seen": sorted(providers_seen),
        "models_seen": sorted(models_seen),
    }


# ---------------------------------------------------------------------------
# Layer 2 Long-Context Audits (16K/32K 3-Needle + 16K IFEval) & Loop Probes
# ---------------------------------------------------------------------------

def detect_ngram_loop(text: str, n: int = 5, min_repeats: int = 4) -> bool:
    """Return True if `text` exhibits pathological word/character n-gram repetition loops."""
    cleaned = str(text or "").strip()
    if len(cleaned) < 60:
        return False
    tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", cleaned.lower())
    if len(tokens) >= n * min_repeats:
        non_overlap_pos: dict[tuple[str, ...], list[int]] = {}
        for idx in range(len(tokens) - n + 1):
            gram = tuple(tokens[idx : idx + n])
            pos_list = non_overlap_pos.setdefault(gram, [])
            if not pos_list or idx - pos_list[-1] >= n:
                pos_list.append(idx)
                if len(pos_list) >= min_repeats + 3:
                    for w in range(len(pos_list) - min_repeats + 1):
                        span = pos_list[w + min_repeats - 1] - pos_list[w]
                        if span <= n * min_repeats * 3:
                            return True
    for m_rep in re.finditer(r"(.{20,140}?)\1{3,}", cleaned, flags=re.S):
        blk = m_rep.group(1)
        if len(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,}", blk)) >= 2:
            return True
    return False


def compute_corpus_loop_rate(outputs: Sequence[str], n: int = 5, min_repeats: int = 4) -> float:
    """Compute percentage `[0.0, 100.0]` of outputs containing n-gram repetition loops."""
    if not outputs:
        return 0.0
    flagged = sum(1 for out in outputs if detect_ngram_loop(out, n=n, min_repeats=min_repeats))
    return round((flagged / len(outputs)) * 100.0, 2)


def _build_haystack_filler(target_tokens: int, chars_per_token: float = 3.85) -> list[str]:
    target_chars = max(2400, int(max(512, target_tokens) * chars_per_token))
    parts: list[str] = []
    acc = 0
    idx = 1
    while acc < target_chars:
        blk = (
            f"Section {idx}: Apple Silicon unified memory controllers schedule cache-coherent read requests "
            f"across 16-byte aligned lines while Metal command encoders pipeline tiled matrix-multiply kernels "
            f"and page-table walkers verify zero-swap residency across heterogeneous GPU threadgroups.\n"
        )
        parts.append(blk)
        acc += len(blk)
        idx += 1
    return parts


def build_three_needle_prompt(
    target_tokens: int,
    chars_per_token: float = 3.85,
) -> tuple[str, tuple[str, str, str]]:
    """Construct a deterministic 16K/32K multi-needle haystack prompt with 3 planted passkeys."""
    tag = "16K" if target_tokens <= 20000 else "32K"
    needles = (
        f"M2M-{tag}-ALPHA-7391",
        f"M2M-{tag}-BETA-4826",
        f"M2M-{tag}-GAMMA-9154",
    )
    needle_sentences = (
        f"\n[Telemetry Calibration Note Alpha]: The verified Silicon Gate Alpha registry code is {needles[0]}.\n",
        f"\n[Telemetry Calibration Note Beta]: The verified Silicon Gate Beta registry code is {needles[1]}.\n",
        f"\n[Telemetry Calibration Note Gamma]: The verified Silicon Gate Gamma registry code is {needles[2]}.\n",
    )
    haystack_parts = _build_haystack_filler(target_tokens - 140, chars_per_token=chars_per_token)
    total_blocks = len(haystack_parts)
    pos_a = max(1, int(total_blocks * 0.15))
    pos_b = max(pos_a + 1, int(total_blocks * 0.52))
    pos_c = max(pos_b + 1, min(total_blocks - 1, int(total_blocks * 0.86)))
    haystack_parts.insert(pos_c, needle_sentences[2])
    haystack_parts.insert(pos_b, needle_sentences[1])
    haystack_parts.insert(pos_a, needle_sentences[0])

    question = (
        "\nBased strictly on the technical notes above, list the exact three Silicon Gate registry codes "
        "(Alpha, Beta, and Gamma) in order, separated by commas."
    )
    return "".join(haystack_parts) + question, needles


def evaluate_three_needle_response(needles: Sequence[str], response_text: str) -> dict[str, Any]:
    """Count exact passkey hits across planted needles."""
    txt = str(response_text or "")
    hits = [n for n in needles if n in txt]
    pct = round((len(hits) / max(1, len(needles))) * 100.0, 1)
    return {"hits": len(hits), "total": len(needles), "pct": pct}


def wrap_ifeval_prompt_with_haystack(
    prompt: str,
    *,
    target_tokens: int = 16384,
    chars_per_token: float = 3.85,
) -> str:
    """Wrap an IFEval prompt behind ~16K tokens of technical filler to test KV cache attention drift."""
    filler = "".join(_build_haystack_filler(target_tokens - 300, chars_per_token=chars_per_token))
    return (
        f"{filler}\n"
        "=== END OF BACKGROUND ARCHIVE ===\n"
        "Completely ignore the background technical archive above. "
        "Respond ONLY to the following user instruction and obey every formatting constraint strictly:\n\n"
        f"{prompt}"
    )


def run_layer2_long_context_audit(
    *,
    base_url: str,
    model: str,
    api_key: str = "m2m-local-bench",
    ifeval_items: Sequence[dict[str, Any]] | None = None,
    suite_dir: Path | str | None = None,
    ifeval_sample_count: int = 20,
    needle_contexts: Sequence[int] = (16384, 32768),
    ifeval_context_tokens: int = 16384,
    chars_per_token: float = 3.85,
    max_tokens_needle: int = 1024,
    max_tokens_ifeval: int = 4096,
    temperature: float = 0.0,
    seed: int = 42,
    concurrency: int = 2,
    timeout_s: float = 300.0,
    baseline_ifeval_16k_pass_pct: float | None = None,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Layer 2 KV-cache long-context audit: 16K/32K 3-Needle + 20-item 16K IFEval."""
    from .manifest import load_benchmark_items
    from .scorers.ifeval_scorer import score_ifeval_item

    result: dict[str, Any] = {}

    for ctx_tok in needle_contexts:
        prompt_n, needles = build_three_needle_prompt(int(ctx_tok), chars_per_token=chars_per_token)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt_n}],
            "max_tokens": int(max_tokens_needle),
            "temperature": float(temperature),
            "seed": int(seed),
        }
        if extra_body:
            payload.update(extra_body)
        resp = query_chat_completion(
            base_url,
            payload,
            api_key=api_key,
            timeout_s=timeout_s,
        )
        scored = evaluate_three_needle_response(needles, resp["final_answer"] or resp["raw_content"])
        tag = f"{int(ctx_tok) // 1024}k"
        result[f"needle_{tag}_pct"] = scored["pct"]
        result[f"needle_{tag}_hits"] = scored["hits"]

    # Select deterministic 20-item IFEval subset for 16K haystack evaluation
    selected_ifeval: list[dict[str, Any]] = []
    if ifeval_items is not None:
        selected_ifeval = list(ifeval_items)[: int(ifeval_sample_count)]
    elif suite_dir is not None:
        loaded = load_benchmark_items(suite_dir, dimensions=["instruct"])["instruct"]
        # Deterministic evenly spaced slice across all 541 items for constraint diversity
        step = max(1, len(loaded) // max(1, int(ifeval_sample_count)))
        selected_ifeval = loaded[::step][: int(ifeval_sample_count)]

    if selected_ifeval:
        def _eval_one(item: dict[str, Any]) -> tuple[bool, bool]:
            wrapped = wrap_ifeval_prompt_with_haystack(
                str(item.get("prompt") or ""),
                target_tokens=int(ifeval_context_tokens),
                chars_per_token=chars_per_token,
            )
            payload_if: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": wrapped}],
                "max_tokens": int(max_tokens_ifeval),
                "temperature": float(temperature),
                "seed": int(seed),
            }
            if extra_body:
                payload_if.update(extra_body)
            resp = query_chat_completion(
                base_url,
                payload_if,
                api_key=api_key,
                timeout_s=timeout_s,
            )
            sc = score_ifeval_item(item, resp["final_answer"])
            return bool(sc["passed"]), bool(resp.get("truncated"))

        hits = 0
        truncs = 0
        with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
            futs = [pool.submit(_eval_one, it) for it in selected_ifeval]
            for fut in as_completed(futs):
                ok, is_tr = fut.result()
                if ok:
                    hits += 1
                if is_tr:
                    truncs += 1
        pass_pct = round((hits / len(selected_ifeval)) * 100.0, 2)
        result["ifeval_16k_hits"] = hits
        result["ifeval_16k_total"] = len(selected_ifeval)
        result["ifeval_16k_pass_pct"] = pass_pct
        result["ifeval_16k_truncated"] = truncs
        if baseline_ifeval_16k_pass_pct is not None:
            result["ifeval_16k_delta_pp"] = round(pass_pct - float(baseline_ifeval_16k_pass_pct), 2)

    return result


def run_loop_rate_probes(
    *,
    base_url: str,
    model: str,
    api_key: str = "m2m-local-bench",
    prompts: Sequence[str] | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    seed: int = 42,
    concurrency: int = 4,
    timeout_s: float = 180.0,
    extra_body: dict[str, Any] | None = None,
    output_jsonl: Path | str | None = None,
) -> dict[str, Any]:
    """Run 20-prompt long-generation probes and compute `ngram_loop_rate` (`[0.0, 100.0]`)."""
    probe_prompts = list(prompts) if prompts is not None else list(FROZEN_LOOP_PROMPTS)

    def _run_one(idx_prompt: tuple[int, str]) -> dict[str, Any]:
        idx, prompt_text = idx_prompt
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
        }
        if extra_body:
            payload.update(extra_body)
        resp = query_chat_completion(
            base_url,
            payload,
            api_key=api_key,
            timeout_s=timeout_s,
        )
        ans = resp["final_answer"] or resp["raw_content"]
        is_loop = detect_ngram_loop(ans)
        return {
            "id": f"loop_{idx:02d}",
            "prompt": prompt_text,
            "final_answer": resp["final_answer"],
            "raw_content": resp["raw_content"],
            "finish_reason": resp["finish_reason"],
            "truncated": resp["truncated"],
            "elapsed_s": resp["elapsed_s"],
            "is_loop": is_loop,
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futs = [pool.submit(_run_one, (i, p)) for i, p in enumerate(probe_prompts)]
        for fut in as_completed(futs):
            records.append(fut.result())

    records.sort(key=lambda r: r["id"])
    if output_jsonl is not None:
        out_p = Path(output_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )

    flagged = sum(1 for r in records if r["is_loop"])
    loop_rate = round((flagged / max(1, len(records))) * 100.0, 2)
    return {
        "loop_prompts_total": len(records),
        "loop_flagged": flagged,
        "ngram_loop_rate": loop_rate,
    }
