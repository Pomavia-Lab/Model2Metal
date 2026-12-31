"""Streaming OpenAI-compatible v2/v3 LLM/VLM benchmark runner with speculative first-chunk, ±2% token calibration,
full-window Turn-1/Turn-2 zero-overflow budgeting, adaptive context ladder, and stopped-tier swap isolation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import inspect
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Callable, Sequence
import urllib.error
from urllib.parse import urlparse
import urllib.request

from ..hardware import detect_hardware
from ..registry import load_registry, resolve_profile_quant_quality
from ..schema import (
    DEDICATED_SUDO_MAX_WORKING_SET_GIB,
    OS_WIRED_BASE_GIB,
    ZERO_SUDO_MAX_WORKING_SET_GIB,
    _ctx_metric_tag,
    compute_usable_context,
    extract_server_ctx_limit_from_recipe_or_cmd,
    extract_splash_max_memory_mib,
    interpolate_memory_budget_gib,
    is_thinking_default_model,
    is_valid_v3_warm_reuse_evidence,
)
from ..verify import _opener, choose_model, is_loopback_url
from .prompts import (
    BENCH_TASKS,
    build_context_prompt_for_chars,
    build_task_prompt,
    build_turn2_followup_messages,
    get_calibration_corpus,
    prepend_nonce,
)
from .quality import (
    STANDARD_LLM_CHECKS,
    detect_ngram_loop,
    evaluate_batch_loop_rate,
    evaluate_smoke_checks,
)
from .report import (
    _resolve_repo_model_meta,
    apply_report_to_profile_yaml,
    emit_candidate_profile_yaml,
    sanitize_telemetry_paths,
    serialize_sanitized_jsonl,
    stage_and_commit_bench_outputs,
    write_json_report,
)
from .sampler import (
    WiredMemorySampler,
    maybe_cooldown_if_throttled,
    reset_pid_footprint_interval,
    worse_thermal_state,
)

DEFAULT_FULL_CTX_LIST: tuple[int, ...] = (1024, 4096, 16384, 32768, 65536)
DEFAULT_QUICK_CTX_LIST: tuple[int, ...] = (4096,)
_V3_UPWARD_CTX_STEPS: tuple[int, ...] = (65536, 131072, 262144, 524288, 1048576)
_TURN2_TEMPLATE_CUSHION_TOKS = 48
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_OVERFLOW_ERR_MARKERS = (
    "context",
    "prompt_tokens",
    "max_tokens",
    "exceed",
    "overflow",
    "too long",
    "window",
    "n_ctx",
)


class _ContextWindowOverflowError(RuntimeError):
    """Raised when a prompt cannot be calibrated under the server's context window ceiling."""


def _is_loopback_hostname(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in _LOOPBACK_HOSTS


def _v3_tier_decode_budget(ctx_target: int, ctx_decode_budget: int) -> int:
    if ctx_target >= 65536:
        cap = 256
    elif ctx_target >= 32768:
        cap = 160
    elif ctx_target >= 16384:
        cap = 128
    else:
        cap = 48
    return max(1, min(int(ctx_decode_budget), cap))


def _v3_tier_reserve_tokens(ctx_target: int) -> int:
    if ctx_target >= 65536:
        return 512
    if ctx_target >= 32768:
        return 384
    if ctx_target >= 16384:
        return 224
    return 128


def _strip_inline_think_status(text: str, *, final: bool) -> tuple[bool, bool, bool]:
    """Inspect accumulated `content` text for visible answer outside `<think>...</think>`.

    Returns `(has_visible_answer, has_inline_think, has_unclosed_think)`.
    """
    if not text:
        return False, False, False

    has_inline = False
    pos = 0
    visible_chunks: list[str] = []
    n = len(text)
    while pos < n:
        open_idx = text.find("<think>", pos)
        if open_idx == -1:
            rem = text[pos:]
            if not final:
                rem_l = rem.lstrip()
                if rem_l and "<think>".startswith(rem_l):
                    # Wait for additional chunks before classifying partial `<think>` prefix as answer
                    break
            visible_chunks.append(rem)
            break
        has_inline = True
        if open_idx > pos:
            visible_chunks.append(text[pos:open_idx])
        close_idx = text.find("</think>", open_idx + 7)
        if close_idx == -1:
            has_vis = bool("".join(visible_chunks).strip())
            return has_vis, True, True
        pos = close_idx + 8

    has_vis = bool("".join(visible_chunks).strip())
    return has_vis, has_inline, False


def _extract_inline_think_text(content_text: str) -> tuple[bool, str]:
    """Extract inline `<think>...</think>` (including unclosed trailing `<think>...`) reasoning text."""
    if "<think>" not in content_text:
        return False, ""
    parts: list[str] = []
    pos = 0
    while True:
        s_idx = content_text.find("<think>", pos)
        if s_idx == -1:
            break
        body_start = s_idx + len("<think>")
        e_idx = content_text.find("</think>", body_start)
        if e_idx == -1:
            parts.append(content_text[body_start:])
            break
        parts.append(content_text[body_start:e_idx])
        pos = e_idx + len("</think>")
    return True, "".join(parts)


def _http_error_looks_like_overflow(exc: urllib.error.HTTPError) -> bool:
    if exc.code != 400:
        return False
    detail = ""
    try:
        if exc.fp is not None:
            raw = exc.read()
            if isinstance(raw, bytes):
                detail = raw.decode("utf-8", errors="ignore")
            elif isinstance(raw, str):
                detail = raw
            setattr(exc, "_m2m_cached_body", detail)
    except Exception:
        detail = str(getattr(exc, "_m2m_cached_body", "") or "")
    low = (detail + " " + str(exc.reason or "")).lower()
    return any(tok in low for tok in _OVERFLOW_ERR_MARKERS)


def _split_api_urls(url: str) -> tuple[str, str]:
    clean = url.strip().rstrip("/")
    if clean.endswith("/v1"):
        return clean, clean[:-3]
    return f"{clean}/v1", clean


def parse_ctx_list(ctx_list: Sequence[int] | str | None, *, mode: str) -> list[int]:
    """Parse `--ctx-list` string or sequence into sorted positive token targets."""
    if ctx_list is None or ctx_list == "":
        return list(DEFAULT_FULL_CTX_LIST if mode == "full" else DEFAULT_QUICK_CTX_LIST)
    if isinstance(ctx_list, str):
        raw_items = [p.strip().lower() for p in ctx_list.split(",") if p.strip()]
        parsed: list[int] = []
        for item in raw_items:
            if item.endswith("k"):
                parsed.append(int(float(item[:-1]) * 1024))
            else:
                parsed.append(int(item))
    else:
        parsed = [int(x) for x in ctx_list]
    cleaned = [v for v in dict.fromkeys(parsed) if v >= 256]
    if not cleaned:
        raise ValueError("ctx_list must contain at least one context target >= 256 tokens")
    return cleaned


class _ServerTokenizer:
    """Client wrapper for `/tokenize` and `/v1/tokenize` (llama.cpp, oMLX, Splash, vLLM-MLX)."""

    def __init__(self, v1_base: str, root_base: str, model_id: str, client: urllib.request.OpenerDirector, timeout: float):
        self._candidates = [f"{root_base}/tokenize", f"{v1_base}/tokenize"]
        self._active_url: str | None = None
        self._unavailable = False
        self._model_id = model_id
        self._client = client
        self._timeout = min(15.0, max(2.0, float(timeout)))

    def count_tokens(self, text: str) -> int | None:
        if text == "":
            return 0
        if self._unavailable:
            return None

        urls = [self._active_url] if self._active_url else self._candidates
        payload = json.dumps(
            {
                "model": self._model_id,
                "content": text,
                "prompt": text,
                "text": text,
                "add_special": False,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": "Bearer m2m"}

        for endpoint in urls:
            if not endpoint:
                continue
            try:
                req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
                with self._client.open(req, timeout=self._timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                count = _extract_token_count(data)
                if count is not None and count >= 0:
                    self._active_url = endpoint
                    return count
            except urllib.error.HTTPError as exc:
                if exc.code in (404, 405, 501):
                    continue
            except Exception:
                continue

        if self._active_url is None:
            self._unavailable = True
        return None


def _extract_token_count(data: Any) -> int | None:
    if isinstance(data, list):
        return len(data)
    if isinstance(data, dict):
        if isinstance(data.get("tokens"), list):
            return len(data["tokens"])
        for key in ("count", "token_count", "num_tokens", "length"):
            val = data.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    return None


def _extract_cached_tokens(evt: dict[str, Any], usage: dict[str, Any] | None) -> int | None:
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), (int, float)):
            return int(details["cached_tokens"])
        for k in ("cached_tokens", "cache_read_input_tokens", "prompt_cache_hit_tokens"):
            if isinstance(usage.get(k), (int, float)):
                return int(usage[k])
    timings = evt.get("timings")
    if isinstance(timings, dict) and isinstance(timings.get("cache_n"), (int, float)):
        return int(timings["cache_n"])
    return None


def _extract_draft_accept_tokens(evt: dict[str, Any], usage: dict[str, Any] | None) -> float | None:
    for container in (usage, evt, evt.get("speculative"), evt.get("timings")):
        if not isinstance(container, dict):
            continue
        for k in ("draft_accept_tokens", "mean_accepted_tokens", "accept_tokens_per_step", "avg_accept_len"):
            val = container.get(k)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0.0:
                return float(val)
        if isinstance(container.get("draft_n_accepted"), (int, float)) and isinstance(container.get("predicted_n"), (int, float)):
            acc = float(container["draft_n_accepted"])
            pred = float(container["predicted_n"])
            if pred > 0 and acc >= 0:
                steps = max(1.0, pred - acc)
                return round(pred / steps, 3)
    return None


def stream_chat_completion(
    *,
    v1_base: str,
    client: urllib.request.OpenerDirector,
    tokenizer: _ServerTokenizer,
    model_id: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Execute one SSE streaming `/chat/completions` call using the v2 speculative first-chunk & thinking TTFT formula."""
    base_body: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
    }
    if top_p is not None:
        base_body["top_p"] = float(top_p)

    t_start = 0.0
    t_first_non_empty: float | None = None
    t_first_answer: float | None = None
    t_last_non_empty: float | None = None
    first_chunk_text = ""
    first_chunk_usage_delta: int | None = None
    first_chunk_explicit_emit: int | None = None
    non_empty_chunks = 0
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    usage_prompt_tokens: int | None = None
    usage_completion_tokens: int | None = None
    usage_reasoning_tokens: int | None = None
    cached_tokens = 0
    draft_accept_tokens: float | None = None

    def _do_request(include_usage: bool) -> None:
        nonlocal t_start, t_first_non_empty, t_first_answer, t_last_non_empty, first_chunk_text
        nonlocal first_chunk_usage_delta, first_chunk_explicit_emit, non_empty_chunks
        nonlocal usage_prompt_tokens, usage_completion_tokens, usage_reasoning_tokens
        nonlocal cached_tokens, draft_accept_tokens

        body = dict(base_body)
        if include_usage:
            body["stream_options"] = {"include_usage": True}

        req = urllib.request.Request(
            f"{v1_base}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer m2m"},
            method="POST",
        )
        t_first_non_empty = None
        t_first_answer = None
        t_last_non_empty = None
        first_chunk_text = ""
        first_chunk_usage_delta = None
        first_chunk_explicit_emit = None
        non_empty_chunks = 0
        reasoning_parts.clear()
        content_parts.clear()
        usage_prompt_tokens = None
        usage_completion_tokens = None
        usage_reasoning_tokens = None
        cached_tokens = 0
        draft_accept_tokens = None
        prev_comp_so_far = 0

        t_start = time.perf_counter()
        with client.open(req, timeout=timeout) as resp:
            for raw_line in resp:
                t_now = time.perf_counter()
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(evt.get("error"), dict) or evt.get("error"):
                    raise RuntimeError(f"Server SSE error: {evt.get('error')}")

                usage_obj = evt.get("usage") if isinstance(evt.get("usage"), dict) else None
                chunk_comp_delta: int | None = None
                if usage_obj is not None:
                    if isinstance(usage_obj.get("prompt_tokens"), (int, float)):
                        usage_prompt_tokens = int(usage_obj["prompt_tokens"])
                    if isinstance(usage_obj.get("completion_tokens"), (int, float)):
                        cur_c = int(usage_obj["completion_tokens"])
                        if cur_c >= prev_comp_so_far:
                            chunk_comp_delta = cur_c - prev_comp_so_far
                            prev_comp_so_far = cur_c
                        usage_completion_tokens = cur_c
                    cdetails = usage_obj.get("completion_tokens_details")
                    if isinstance(cdetails, dict) and isinstance(cdetails.get("reasoning_tokens"), (int, float)):
                        usage_reasoning_tokens = int(cdetails["reasoning_tokens"])
                    elif isinstance(usage_obj.get("reasoning_tokens"), (int, float)):
                        usage_reasoning_tokens = int(usage_obj["reasoning_tokens"])

                ct = _extract_cached_tokens(evt, usage_obj)
                if ct is not None:
                    cached_tokens = max(cached_tokens, ct)
                da = _extract_draft_accept_tokens(evt, usage_obj)
                if da is not None:
                    draft_accept_tokens = da

                choices = evt.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    ch0 = choices[0]
                    delta = ch0.get("delta") if isinstance(ch0.get("delta"), dict) else {}
                    r_piece = str(delta.get("reasoning_content") or delta.get("reasoning") or "")
                    c_piece = str(delta.get("content") or "")
                    if r_piece or c_piece:
                        if t_first_non_empty is None:
                            t_first_non_empty = t_now
                            first_chunk_text = r_piece + c_piece
                            if chunk_comp_delta is not None and chunk_comp_delta > 0:
                                first_chunk_usage_delta = chunk_comp_delta
                            for ek in ("first_emit_tokens", "accepted_tokens", "num_tokens"):
                                ev = ch0.get(ek) if ek in ch0 else (delta.get(ek) if ek in delta else evt.get(ek))
                                if isinstance(ev, int) and not isinstance(ev, bool) and ev > 0:
                                    first_chunk_explicit_emit = ev
                                    break
                        t_last_non_empty = t_now
                        non_empty_chunks += 1
                        if r_piece:
                            reasoning_parts.append(r_piece)
                        if c_piece:
                            content_parts.append(c_piece)
                            if t_first_answer is None:
                                has_vis, _, _ = _strip_inline_think_status("".join(content_parts), final=False)
                                if has_vis:
                                    t_first_answer = t_now

    try:
        _do_request(include_usage=True)
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and not _http_error_looks_like_overflow(exc):
            _do_request(include_usage=False)
        else:
            raise

    t_end = time.perf_counter()
    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)
    full_text = reasoning_text + content_text

    if t_first_non_empty is None or t_last_non_empty is None:
        raise RuntimeError("Server returned zero non-empty deltas in streaming response.")

    # Resolve exact completion_tokens (strictly prohibit SSE chunk-count fallback!)
    if usage_completion_tokens is not None and usage_completion_tokens > 0:
        completion_tokens = int(usage_completion_tokens)
        completion_token_source = "sse_usage"
    else:
        tok_comp = tokenizer.count_tokens(full_text)
        if tok_comp is None or tok_comp <= 0:
            raise RuntimeError(
                "Server omitted SSE usage.completion_tokens and does not expose /tokenize or /v1/tokenize; "
                "m2m bench v2.0 strictly forbids counting SSE chunks as completion_tokens."
            )
        completion_tokens = int(tok_comp)
        completion_token_source = "tokenize_endpoint"

    # Resolve exact prompt_tokens
    if usage_prompt_tokens is not None and usage_prompt_tokens > 0:
        prompt_tokens = int(usage_prompt_tokens)
        prompt_token_source = "sse_usage"
    else:
        prompt_joined = "\n".join(str(m.get("content") or "") for m in messages)
        tok_prompt = tokenizer.count_tokens(prompt_joined)
        if tok_prompt is None or tok_prompt <= 0:
            raise RuntimeError(
                "Server omitted SSE usage.prompt_tokens and does not expose /tokenize or /v1/tokenize."
            )
        prompt_tokens = int(tok_prompt)
        prompt_token_source = "tokenize_endpoint"

    # Resolve speculative first_emit_tokens (1..8+ tokens on first non-empty delta)
    if first_chunk_explicit_emit is not None and first_chunk_explicit_emit > 0:
        first_emit_tokens = max(1, min(int(first_chunk_explicit_emit), completion_tokens))
        first_emit_source = "chunk_telemetry"
    elif first_chunk_usage_delta is not None and first_chunk_usage_delta > 0:
        first_emit_tokens = max(1, min(int(first_chunk_usage_delta), completion_tokens))
        first_emit_source = "chunk_usage_delta"
    elif non_empty_chunks == 1:
        first_emit_tokens = completion_tokens
        first_emit_source = "single_chunk_total"
    else:
        tok_first = tokenizer.count_tokens(first_chunk_text)
        if tok_first is not None and tok_first > 0:
            first_emit_tokens = max(1, min(int(tok_first), completion_tokens))
            first_emit_source = "tokenize_first_chunk"
        else:
            first_emit_tokens = 1
            first_emit_source = "default_single_token"

    # Split reasoning_tokens vs content_tokens (handles both closed and unclosed inline <think>)
    inline_think_detected, inline_think_body = _extract_inline_think_text(content_text)
    eff_reasoning_text = reasoning_text or inline_think_body

    if usage_reasoning_tokens is not None and usage_reasoning_tokens > 0:
        reasoning_tokens = min(completion_tokens, int(usage_reasoning_tokens))
    elif eff_reasoning_text:
        rtok = tokenizer.count_tokens(eff_reasoning_text)
        if rtok is not None and rtok > 0:
            reasoning_tokens = min(completion_tokens, int(rtok))
        else:
            ratio = len(eff_reasoning_text) / max(1, len(full_text))
            reasoning_tokens = min(completion_tokens, max(1, int(round(completion_tokens * ratio))))
    else:
        reasoning_tokens = 0
    content_tokens = max(0, completion_tokens - reasoning_tokens)

    thinking_detected = bool(reasoning_tokens > 0 or reasoning_text or inline_think_detected)
    final_has_vis, _, final_inline_unclosed = _strip_inline_think_status(content_text, final=True)
    if t_first_answer is None and final_has_vis:
        t_first_answer = t_last_non_empty

    wall_time_s = max(1e-6, t_end - t_start)
    ttft_s = max(1e-6, t_first_non_empty - t_start)
    if t_first_answer is not None:
        ttfa_s = max(ttft_s, t_first_answer - t_start)
        unclosed_think = False
    elif thinking_detected or final_inline_unclosed:
        ttfa_s = wall_time_s
        unclosed_think = True
    else:
        ttfa_s = ttft_s
        unclosed_think = False

    pp_tok_s = prompt_tokens / ttft_s

    decode_tokens = completion_tokens - first_emit_tokens
    decode_window_s = t_last_non_empty - t_first_non_empty
    if decode_tokens > 0 and decode_window_s > 1e-6:
        tg_tok_s = decode_tokens / decode_window_s
    elif decode_tokens > 0:
        tg_tok_s = decode_tokens / max(1e-6, t_end - t_first_non_empty)
    else:
        tg_tok_s = 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "first_emit_tokens": first_emit_tokens,
        "first_emit_source": first_emit_source,
        "reasoning_tokens": reasoning_tokens,
        "content_tokens": content_tokens,
        "thinking_detected": thinking_detected,
        "unclosed_think": unclosed_think,
        "cached_tokens": int(cached_tokens),
        "cold_cache_ok": int(cached_tokens) < 64,
        "draft_accept_tokens": round(float(draft_accept_tokens), 3) if draft_accept_tokens is not None else None,
        "stream_non_empty_chunks": non_empty_chunks,
        "completion_token_source": completion_token_source,
        "prompt_token_source": prompt_token_source,
        "ttft_s": max(0.0001, round(ttft_s, 4)),
        "ttfa_s": max(0.0001, round(ttfa_s, 4)),
        "decode_window_s": round(max(0.0, decode_window_s), 4),
        "total_s": max(0.0001, round(wall_time_s, 4)),
        "pp_tok_s": round(pp_tok_s, 2),
        "tg_tok_s": round(tg_tok_s, 2),
        "t_start": t_start,
        "t_first_non_empty": t_first_non_empty,
        "t_first_answer": t_first_answer,
        "t_last_non_empty": t_last_non_empty,
        "t_end": t_end,
        "reasoning_text": reasoning_text,
        "content_text": content_text,
        "full_text": full_text,
    }


def _discover_model_id(
    *,
    v1_base: str,
    client: urllib.request.OpenerDirector,
    requested_model: str,
    slug: str,
    timeout: float,
    repo_root: Path | None = None,
) -> str:
    if requested_model.strip():
        return requested_model.strip()
    known_slugs: set[str] = set()
    try:
        records = load_registry(repo_root) if repo_root else load_registry()
        known_slugs = {r.slug for r in records}
    except Exception:
        pass

    req = urllib.request.Request(
        f"{v1_base}/models",
        headers={"Authorization": "Bearer m2m"},
        method="GET",
    )
    with client.open(req, timeout=min(10.0, max(2.0, timeout))) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("data") if isinstance(data, dict) else []
    if not isinstance(items, list):
        items = []
    try:
        return choose_model(items, requested_model, slug, known_slugs)
    except ValueError:
        ids = [str(row["id"]) for row in items if isinstance(row, dict) and row.get("id")]
        if len(ids) == 1:
            return ids[0]
        raise


def calibrate_and_measure_context_tier(
    *,
    target_tokens: int,
    v1_base: str,
    client: urllib.request.OpenerDirector,
    tokenizer: _ServerTokenizer,
    model_id: str,
    decode_max_tokens: int,
    initial_chars_per_token: float = 3.8,
    tolerance_ratio: float = 0.02,
    max_attempts: int = 18,
    timeout: float = 300.0,
    max_prompt_tokens: int | None = None,
) -> dict[str, Any]:
    """Binary/secant calibrate prompt slice to `target_tokens ± 2.0%` with fresh UUID nonces, then measure PP/TTFT/TG.

    When `max_prompt_tokens` is set (e.g. `eff_ctx_ceiling - tier_decode_budget - 56`), calibration
    strictly enforces `prompt_tokens <= max_prompt_tokens` BEFORE issuing any full-decode Turn-1 call
    so `+2.0%` tolerance drift cannot eat the decode/template headroom and trigger HTTP 400 overflow.
    """
    max_corpus_chars = max(560_000, int(target_tokens * 8))
    corpus = get_calibration_corpus(min_chars=max_corpus_chars)
    corpus_limit = len(corpus)

    eff_max_prompt: int | None = (
        int(max_prompt_tokens)
        if (max_prompt_tokens is not None and not isinstance(max_prompt_tokens, bool) and int(max_prompt_tokens) > 0)
        else None
    )
    aim_tokens = target_tokens
    if eff_max_prompt is not None:
        headroom = max(1, int(round(target_tokens * min(tolerance_ratio * 0.4, 0.008))))
        if target_tokens + headroom > eff_max_prompt:
            tol_floor = max(1, int(round(target_tokens * (1.0 - tolerance_ratio * 0.85))))
            candidate_aim = eff_max_prompt - headroom
            if candidate_aim >= tol_floor:
                aim_tokens = min(eff_max_prompt, candidate_aim)
            else:
                aim_tokens = max(1, min(eff_max_prompt, int(round(eff_max_prompt * 0.996))))

    # Step 1: Fast /tokenize pre-calibration (zero GPU prefill waste when /tokenize is available)
    body_chars = max(32, min(corpus_limit, int(round(aim_tokens * initial_chars_per_token))))
    tokenize_probes = 0
    precal_converged = False
    probe_prompt, _ = build_context_prompt_for_chars(body_chars)
    fast_tok = tokenizer.count_tokens(probe_prompt)
    if fast_tok is not None and fast_tok > 0:
        lo_c, hi_c = 32, corpus_limit
        lo_seen, hi_seen = False, False
        best_pre_chars: int | None = None
        best_pre_err = 999.0
        best_pre_under_cap = False
        for _ in range(16):
            tokenize_probes += 1
            cand_prompt, _ = build_context_prompt_for_chars(body_chars)
            cnt = tokenizer.count_tokens(cand_prompt)
            if cnt is None or cnt <= 0:
                break
            under_cap = eff_max_prompt is None or cnt <= eff_max_prompt
            err_vs_target = abs(cnt - target_tokens) / max(1, target_tokens)
            err_vs_aim = abs(cnt - aim_tokens) / max(1, aim_tokens)
            if (under_cap and not best_pre_under_cap) or (under_cap == best_pre_under_cap and err_vs_target < best_pre_err):
                best_pre_under_cap = under_cap
                best_pre_err = err_vs_target
                best_pre_chars = body_chars
            if under_cap and err_vs_target <= tolerance_ratio * 0.55 and err_vs_aim <= tolerance_ratio * 0.45:
                precal_converged = True
                break
            if under_cap and cnt < aim_tokens:
                lo_c = max(lo_c, body_chars)
                lo_seen = True
            else:
                hi_c = min(hi_c, body_chars)
                hi_seen = True
            if lo_seen and hi_seen and lo_c + 1 >= hi_c:
                break
            prop = int(round(body_chars * (aim_tokens / max(1, cnt))))
            if lo_seen and hi_seen and lo_c + 1 < hi_c:
                if lo_c < prop < hi_c:
                    body_chars = prop
                else:
                    body_chars = (lo_c + hi_c) // 2
            else:
                if prop == body_chars:
                    prop = body_chars + (64 if (under_cap and cnt < aim_tokens) else -64)
                body_chars = max(32, min(corpus_limit, prop))

        if best_pre_chars is not None and best_pre_under_cap:
            body_chars = best_pre_chars
            precal_converged = precal_converged or (best_pre_err <= tolerance_ratio)
        else:
            # Never converged under eff_max_prompt: force 1-token probe backoff instead of firing full decode
            precal_converged = False
            if hi_seen:
                body_chars = max(32, min(body_chars, hi_c - 1))
            else:
                body_chars = max(32, int(body_chars * 0.90))

    # Step 2: Live server usage.prompt_tokens calibration + measurement
    lo_chars = 32
    hi_chars = corpus_limit
    has_lo = False
    has_hi = False
    probes_log: list[dict[str, Any]] = []
    cold_cache_violations = 0
    have_precalibrated = bool(precal_converged)

    best_probe_chars = body_chars
    best_err = 999.0
    best_under_cap = False
    http_400_backoffs = 0
    last_http_err: Exception | None = None
    final_run: dict[str, Any] | None = None
    final_prompt = ""
    final_nonce = ""

    for attempt in range(1, max_attempts + 1):
        prompt_text, nonce = build_context_prompt_for_chars(body_chars)
        # Never fire full decode until pre-calibrated under eff_max_prompt (or unconstrained final attempt)
        use_full_decode = have_precalibrated or (eff_max_prompt is None and attempt == max_attempts)
        req_max_toks = decode_max_tokens if use_full_decode else 1

        try:
            res = stream_chat_completion(
                v1_base=v1_base,
                client=client,
                tokenizer=tokenizer,
                model_id=model_id,
                messages=[{"role": "user", "content": prompt_text}],
                max_tokens=req_max_toks,
                temperature=0.0,
                timeout=timeout,
            )
        except urllib.error.HTTPError as exc:
            if eff_max_prompt is not None and exc.code == 400 and http_400_backoffs < 8 and attempt < max_attempts:
                http_400_backoffs += 1
                last_http_err = exc
                hi_chars = min(hi_chars, body_chars)
                has_hi = True
                have_precalibrated = False
                if has_lo and lo_chars + 1 < hi_chars:
                    body_chars = (lo_chars + hi_chars) // 2
                else:
                    # Progressive backoff handles both small (+5%) drift and dense (2.0 chars/tok) tokenizers
                    factor = 0.94 if http_400_backoffs == 1 else (0.82 if http_400_backoffs == 2 else 0.72)
                    body_chars = max(32, int(body_chars * factor))
                continue
            raise
        ptoks = int(res["prompt_tokens"])
        if not res["cold_cache_ok"]:
            cold_cache_violations += 1
        err_ratio = abs(ptoks - target_tokens) / max(1, target_tokens)
        under_cap = eff_max_prompt is None or ptoks <= eff_max_prompt

        probes_log.append(
            {
                "attempt": attempt,
                "body_chars": body_chars,
                "nonce": nonce,
                "prompt_tokens": ptoks,
                "target_tokens": target_tokens,
                "error_pct": round(err_ratio * 100.0, 3),
                "cached_tokens": res["cached_tokens"],
                "full_decode": use_full_decode,
                "under_cap": under_cap,
            }
        )

        if (under_cap and not best_under_cap) or (under_cap == best_under_cap and err_ratio < best_err):
            best_under_cap = under_cap
            best_err = err_ratio
            best_probe_chars = body_chars

        if under_cap and err_ratio <= tolerance_ratio:
            if use_full_decode:
                final_run = res
                final_prompt = prompt_text
                final_nonce = nonce
                break
            # Converged during 1-token probe: execute the full decode measurement at this exact calibrated body_chars!
            have_precalibrated = True
            continue

        # Not converged (or over eff_max_prompt): disable precalibrated full-decode until re-verified
        have_precalibrated = False

        # Update binary/secant search bounds
        if under_cap and ptoks < aim_tokens:
            lo_chars = max(lo_chars, body_chars)
            has_lo = True
        else:
            hi_chars = min(hi_chars, body_chars)
            has_hi = True

        prop_next = int(round(body_chars * (aim_tokens / max(1, ptoks))))
        if has_lo and has_hi and lo_chars + 1 < hi_chars:
            if lo_chars < prop_next < hi_chars:
                margin = max(1, (hi_chars - lo_chars) // 20)
                body_chars = max(lo_chars + 1, min(hi_chars - 1, max(lo_chars + margin, min(hi_chars - margin, prop_next))))
                if body_chars in (lo_chars, hi_chars):
                    body_chars = (lo_chars + hi_chars) // 2
            else:
                body_chars = (lo_chars + hi_chars) // 2
        elif has_lo and has_hi and lo_chars >= hi_chars - 1:
            if eff_max_prompt is not None and not best_under_cap:
                break
            body_chars = best_probe_chars
            have_precalibrated = True
        else:
            if prop_next == body_chars:
                prop_next = body_chars + (128 if (under_cap and ptoks < aim_tokens) else -128)
            body_chars = max(32, min(corpus_limit, prop_next))

    if final_run is None:
        if eff_max_prompt is not None and not best_under_cap:
            if last_http_err is not None:
                raise last_http_err
            raise _ContextWindowOverflowError(
                f"context_window_overflow: unable to calibrate prompt <= {eff_max_prompt} for target {target_tokens}"
            )
        if not probes_log and last_http_err is not None:
            raise last_http_err
        prompt_text, nonce = build_context_prompt_for_chars(best_probe_chars)
        final_run = stream_chat_completion(
            v1_base=v1_base,
            client=client,
            tokenizer=tokenizer,
            model_id=model_id,
            messages=[{"role": "user", "content": prompt_text}],
            max_tokens=decode_max_tokens,
            temperature=0.0,
            timeout=timeout,
        )
        if not final_run["cold_cache_ok"]:
            cold_cache_violations += 1
        final_prompt = prompt_text
        final_nonce = nonce

    actual_ptoks = int(final_run["prompt_tokens"])
    final_err_pct = round(abs(actual_ptoks - target_tokens) / max(1, target_tokens) * 100.0, 3)
    learned_cpt = len(final_prompt) / max(1, actual_ptoks)
    final_under_cap = eff_max_prompt is None or actual_ptoks <= eff_max_prompt

    return {
        "target_tokens": target_tokens,
        "prompt_tokens": actual_ptoks,
        "error_pct": final_err_pct,
        "within_tolerance": final_under_cap and (final_err_pct <= round(tolerance_ratio * 100.0, 3) + 1e-6),
        "body_chars": best_probe_chars if final_err_pct > tolerance_ratio * 100.0 else len(final_prompt),
        "learned_chars_per_token": round(learned_cpt, 4),
        "probes_count": len(probes_log),
        "tokenize_pre_probes": tokenize_probes,
        "probes": probes_log,
        "cold_cache_violations": cold_cache_violations,
        "nonce": final_nonce,
        "prompt_text": final_prompt,
        "run": final_run,
    }


def _estimate_text_tokens(text: str, tokenizer: _ServerTokenizer, cpt: float) -> int:
    if not text:
        return 0
    cnt = tokenizer.count_tokens(text)
    if cnt is not None and cnt >= 0:
        return int(cnt)
    # Conservative chars/token floor when /tokenize is unavailable so Turn-2 never underestimates
    return max(1, int(math.ceil(len(text) / max(1.0, min(cpt, 2.5)))))


def _truncate_reply_to_tokens(reply: str, max_toks: int, tokenizer: _ServerTokenizer, cpt: float) -> str:
    if max_toks <= 1:
        return "OK."
    clean = (reply or "").strip() or "OK."
    est_chars = max(4, int(round(max_toks * max(1.5, min(cpt, 3.5)))))
    cand = clean[:est_chars].strip() or "OK."
    tok_n = tokenizer.count_tokens(cand)
    while tok_n is not None and tok_n > max_toks and len(cand) > 4:
        scaled = max(4, int(len(cand) * max_toks / max(1, tok_n)) - 2)
        if scaled >= len(cand):
            scaled = len(cand) - 2
        cand = cand[: max(4, scaled)].strip() or "OK."
        tok_n = tokenizer.count_tokens(cand)
    return cand


def _resolve_snap_effective_ws_gib(
    snap: dict[str, Any],
    *,
    ram_gb: int,
    idle_base_wired_bytes: int | None = None,
) -> float | None:
    """Read `effective_working_set_gib` from a sampler snapshot (with dual-caliber fallback for duck-typed mocks)."""
    explicit = snap.get("effective_working_set_gib")
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool) and float(explicit) > 0.0:
        return round(float(explicit), 4)
    parts: list[float] = []
    fp = snap.get("peak_true_footprint_gib")
    if isinstance(fp, (int, float)) and not isinstance(fp, bool) and float(fp) > 0.0:
        parts.append(float(fp))
    nd = snap.get("net_delta_wired_gib")
    if isinstance(nd, (int, float)) and not isinstance(nd, bool) and float(nd) >= 0.0:
        parts.append(float(nd))
    else:
        pb = snap.get("peak_wired_bytes")
        pgb = snap.get("peak_wired_gb")
        peak_b = (
            float(pb)
            if (isinstance(pb, (int, float)) and not isinstance(pb, bool) and float(pb) > 0.0)
            else (
                float(pgb) * 1e9
                if (isinstance(pgb, (int, float)) and not isinstance(pgb, bool) and float(pgb) > 0.0)
                else None
            )
        )
        ib = snap.get("idle_base_wired_bytes")
        eff_ib = (
            float(ib)
            if (isinstance(ib, (int, float)) and not isinstance(ib, bool) and float(ib) >= 0.0)
            else (float(idle_base_wired_bytes) if idle_base_wired_bytes is not None else None)
        )
        if peak_b is not None:
            if eff_ib is not None:
                parts.append(max(0.0, (peak_b - eff_ib) / (1024 ** 3)))
            else:
                os_base = interpolate_memory_budget_gib(OS_WIRED_BASE_GIB, ram_gb if ram_gb > 0 else 24)
                parts.append(max(0.1, peak_b / (1024 ** 3) - os_base))
    return round(max(parts), 4) if parts else None


def _persist_dual_caliber_ws_fields(
    metrics: dict[str, Any],
    bench_env: dict[str, Any],
    snap: dict[str, Any],
    *,
    ram_gb: int = 24,
    idle_base_wired_bytes: int | None = None,
) -> None:
    """Unconditionally persist dual-caliber working set & diagnostic memory fields on BOTH pass and fail."""
    for key in (
        "effective_working_set_gib",
        "peak_true_footprint_gib",
        "idle_base_wired_gb",
        "idle_base_wired_bytes",
        "net_delta_wired_gib",
        "compressor_delta_mb",
    ):
        val = snap.get(key)
        if val is not None:
            metrics[key] = val
            bench_env[key] = val
    if "effective_working_set_gib" not in metrics:
        fb_ws = _resolve_snap_effective_ws_gib(snap, ram_gb=ram_gb, idle_base_wired_bytes=idle_base_wired_bytes)
        if fb_ws is not None:
            metrics["effective_working_set_gib"] = fb_ws
            bench_env["effective_working_set_gib"] = fb_ws


def _merge_memory_snapshots(
    snaps: list[dict[str, Any]],
    *,
    idle_base_wired_bytes: int | None = None,
) -> dict[str, Any]:
    """Aggregate Stage 1 + passed physical tier snapshots without contaminating with failed probe tiers."""
    if not snaps:
        return {
            "valid": False,
            "vm_stat_valid": False,
            "thermal_valid": False,
            "errors": ["no memory snapshots recorded"],
            "swapouts_delta": None,
            "thermal_state": "unknown",
        }
    base = dict(snaps[0])
    if len(snaps) == 1:
        if base.get("idle_base_wired_bytes") is None and idle_base_wired_bytes is not None:
            base["idle_base_wired_bytes"] = int(idle_base_wired_bytes)
            base["idle_base_wired_gb"] = round(int(idle_base_wired_bytes) / 1e9, 2)
        return base

    all_errors: list[str] = []
    vm_ok = True
    therm_ok = True
    total_sw = 0
    total_po: int | None = 0
    worst_therm = "nominal"
    min_cpu_lim: int | None = None

    def _max_num(field: str, *, as_int: bool = False) -> Any:
        vals = [
            s[field]
            for s in snaps
            if isinstance(s.get(field), (int, float)) and not isinstance(s.get(field), bool)
        ]
        if not vals:
            return None
        mval = max(vals)
        return int(mval) if as_int else mval

    for s in snaps:
        for e in s.get("errors") or []:
            if e and e not in all_errors:
                all_errors.append(e)
        s_vm = (
            s.get("vm_stat_valid") is not False
            and isinstance(s.get("swapouts_delta"), int)
            and not isinstance(s.get("swapouts_delta"), bool)
            and int(s["swapouts_delta"]) >= 0
        )
        if not s_vm:
            vm_ok = False
        else:
            total_sw += int(s["swapouts_delta"])
            if total_po is not None:
                po_v = s.get("pageouts_delta")
                if isinstance(po_v, int) and not isinstance(po_v, bool) and po_v >= 0:
                    total_po += po_v
                else:
                    total_po = None

        t_st = str(s.get("thermal_state") or "unknown").strip().lower()
        s_th = s.get("thermal_valid") is not False and t_st in ("nominal", "fair", "serious")
        if not s_th:
            therm_ok = False
            worst_therm = "unknown"
        elif therm_ok:
            worst_therm = worse_thermal_state(worst_therm, t_st)

        lim = s.get("min_cpu_speed_limit")
        if isinstance(lim, int) and not isinstance(lim, bool):
            min_cpu_lim = lim if min_cpu_lim is None else min(min_cpu_lim, lim)

    eff_idle_b = idle_base_wired_bytes
    if eff_idle_b is None:
        for s in snaps:
            if isinstance(s.get("idle_base_wired_bytes"), int) and not isinstance(s.get("idle_base_wired_bytes"), bool):
                eff_idle_b = int(s["idle_base_wired_bytes"])
                break

    merged = dict(base)
    merged.update(
        {
            "valid": bool(vm_ok and therm_ok),
            "vm_stat_valid": vm_ok,
            "thermal_valid": therm_ok,
            "errors": all_errors,
            "peak_wired_gb": _max_num("peak_wired_gb"),
            "peak_wired_bytes": _max_num("peak_wired_bytes", as_int=True),
            "idle_base_wired_bytes": eff_idle_b,
            "idle_base_wired_gb": round(eff_idle_b / 1e9, 2) if eff_idle_b is not None else _max_num("idle_base_wired_gb"),
            "net_delta_wired_gib": _max_num("net_delta_wired_gib"),
            "effective_working_set_gib": _max_num("effective_working_set_gib"),
            "compressor_delta_mb": _max_num("compressor_delta_mb"),
            "peak_rss_gb": _max_num("peak_rss_gb") or 0.0,
            "rusage_valid": any(bool(s.get("rusage_valid")) for s in snaps),
            "tree_peak_phys_footprint_bytes": _max_num("tree_peak_phys_footprint_bytes", as_int=True),
            "max_pid_interval_footprint_bytes": _max_num("max_pid_interval_footprint_bytes", as_int=True),
            "max_pid_lifetime_footprint_bytes": _max_num("max_pid_lifetime_footprint_bytes", as_int=True),
            "peak_true_footprint_bytes": _max_num("peak_true_footprint_bytes", as_int=True),
            "peak_true_footprint_gib": _max_num("peak_true_footprint_gib"),
            "swapouts_delta": total_sw if vm_ok else None,
            "pageouts_delta": total_po if vm_ok else None,
            "thermal_state": worst_therm if therm_ok else "unknown",
            "min_cpu_speed_limit": min_cpu_lim,
            "samples_count": sum(int(s.get("samples_count") or 0) for s in snaps),
        }
    )
    return merged


def _measure_v3_context_tier(
    *,
    ctx_target: int,
    v1_base: str,
    client: urllib.request.OpenerDirector,
    tokenizer: _ServerTokenizer,
    model_id: str,
    ctx_decode_budget: int,
    eff_ctx_ceiling: int | None,
    learned_cpt: float,
    need_turn2: bool,
    timeout: float,
    tier_sampler: WiredMemorySampler,
    max_footprint_gib: float | None,
    eff_target_pid: int | None,
    has_injected_sampler: bool,
) -> dict[str, Any]:
    """Execute one isolated v3.0 context tier with full-window Turn-1 + Turn-2 zero-overflow budgeting."""
    tier_decode_budget = _v3_tier_decode_budget(ctx_target, ctx_decode_budget)
    reserve_toks = _v3_tier_reserve_tokens(ctx_target)

    if eff_ctx_ceiling is not None and (
        ctx_target >= eff_ctx_ceiling or ctx_target + ctx_decode_budget + 128 > eff_ctx_ceiling
    ):
        initial_effective_prompt_target = min(ctx_target, max(1, eff_ctx_ceiling - reserve_toks))
    else:
        initial_effective_prompt_target = ctx_target

    min_effective_prompt_target = max(1, ctx_target - reserve_toks - 128)
    effective_prompt_target = initial_effective_prompt_target
    recalibration_reasons: list[str] = []
    if initial_effective_prompt_target < ctx_target:
        recalibration_reasons.append(f"ceiling_reserve:{ctx_target}->{initial_effective_prompt_target}")

    if effective_prompt_target < min_effective_prompt_target:
        snap = tier_sampler.snapshot()
        return {
            "passed_physical": False,
            "crashed_or_swapped": False,
            "stop_reason": "context_window_overflow",
            "error_detail": (
                f"initial_effective_prompt_target ({effective_prompt_target}) < "
                f"min_effective_prompt_target ({min_effective_prompt_target}) for ceiling {eff_ctx_ceiling}"
            ),
            "ctx_target": ctx_target,
            "initial_effective_prompt_target": initial_effective_prompt_target,
            "effective_prompt_target": effective_prompt_target,
            "recalibration_reasons": recalibration_reasons,
            "learned_cpt": learned_cpt,
            "cal": None,
            "t2_run": None,
            "t2_meta": None,
            "snap": snap,
        }

    if eff_target_pid is not None:
        reset_pid_footprint_interval(eff_target_pid)

    followup_text = build_turn2_followup_messages("", "")[2]["content"]
    cur_cpt = float(learned_cpt)
    extra_template_pad = 0
    cal: dict[str, Any] | None = None
    t2_run: dict[str, Any] | None = None
    t2_meta: dict[str, Any] | None = None
    stop_reason: str | None = None
    error_detail = ""
    crashed_or_swapped = False

    with tier_sampler:
        while True:
            if effective_prompt_target < min_effective_prompt_target:
                stop_reason = "context_window_overflow"
                if not error_detail:
                    error_detail = (
                        f"effective_prompt_target ({effective_prompt_target}) fell below hard lower bound "
                        f"({min_effective_prompt_target})"
                    )
                break

            hard_max_prompt = (
                max(1, eff_ctx_ceiling - tier_decode_budget - 56) if eff_ctx_ceiling is not None else None
            )
            if hard_max_prompt is not None and effective_prompt_target > hard_max_prompt:
                recalibration_reasons.append(f"hard_upper_bound:{effective_prompt_target}->{hard_max_prompt}")
                effective_prompt_target = hard_max_prompt
                if effective_prompt_target < min_effective_prompt_target:
                    stop_reason = "context_window_overflow"
                    error_detail = (
                        f"hard_max_prompt ({hard_max_prompt}) below lower bound ({min_effective_prompt_target})"
                    )
                    break

            cal = None
            t2_run = None
            t2_meta = None
            try:
                cal = calibrate_and_measure_context_tier(
                    target_tokens=effective_prompt_target,
                    v1_base=v1_base,
                    client=client,
                    tokenizer=tokenizer,
                    model_id=model_id,
                    decode_max_tokens=tier_decode_budget,
                    initial_chars_per_token=cur_cpt,
                    tolerance_ratio=0.02,
                    timeout=timeout,
                    max_prompt_tokens=hard_max_prompt,
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 400:
                    next_target = effective_prompt_target - 64
                    recalibration_reasons.append(f"turn1_http400_overflow:{effective_prompt_target}->{next_target}")
                    error_detail = f"Turn-1 HTTP 400 context_window_overflow: {exc}"[:200]
                    effective_prompt_target = next_target
                    continue
                stop_reason = "request_error"
                error_detail = f"Turn-1 HTTP {exc.code}: {exc}"[:200]
                crashed_or_swapped = True
                break
            except _ContextWindowOverflowError as exc:
                next_target = effective_prompt_target - 64
                recalibration_reasons.append(f"turn1_upper_bound_overflow:{effective_prompt_target}->{next_target}")
                error_detail = str(exc)[:200]
                effective_prompt_target = next_target
                continue
            except Exception as exc:
                stop_reason = "request_error"
                error_detail = f"Turn-1 {type(exc).__name__}: {exc}"[:200]
                crashed_or_swapped = True
                break

            cur_cpt = float(cal["learned_chars_per_token"])
            actual_t1_ptoks = int(cal["prompt_tokens"])
            c_run = cal["run"]

            if eff_ctx_ceiling is not None and actual_t1_ptoks + tier_decode_budget + 56 > eff_ctx_ceiling:
                next_target = effective_prompt_target - 64
                recalibration_reasons.append(f"turn1_post_headroom:{effective_prompt_target}->{next_target}")
                error_detail = (
                    f"Turn-1 prompt_tokens={actual_t1_ptoks} + decode={tier_decode_budget} + 56 > {eff_ctx_ceiling}"
                )
                effective_prompt_target = next_target
                continue

            eff_need_turn2 = bool(need_turn2 or (30.0 < float(c_run["ttft_s"]) <= 60.0))
            if not eff_need_turn2:
                break

            raw_reply = (c_run["content_text"] or "").strip() or (c_run["full_text"] or "").strip() or "OK."
            followup_toks = _estimate_text_tokens(followup_text, tokenizer, cur_cpt)
            trunc_candidates: tuple[int, ...] = (1,) if extra_template_pad > 0 else (64, 32, 8, 1)

            chosen_reply: str | None = None
            chosen_trunc = 1
            chosen_est_t2 = 0
            for trunc_toks in trunc_candidates:
                reply_cand = (
                    "OK." if trunc_toks == 1 else _truncate_reply_to_tokens(raw_reply, trunc_toks, tokenizer, cur_cpt)
                )
                reply_toks = _estimate_text_tokens(reply_cand, tokenizer, cur_cpt)
                est_t2 = actual_t1_ptoks + reply_toks + followup_toks + _TURN2_TEMPLATE_CUSHION_TOKS + extra_template_pad
                if eff_ctx_ceiling is None or (eff_ctx_ceiling - est_t2 >= 2):
                    chosen_reply = reply_cand
                    chosen_trunc = trunc_toks
                    chosen_est_t2 = est_t2
                    break

            if chosen_reply is None:
                next_target = effective_prompt_target - 64
                recalibration_reasons.append(f"turn2_template_headroom:{effective_prompt_target}->{next_target}")
                error_detail = (
                    f"Turn-2 estimated prompt {est_t2} leaves <2 tokens under ceiling {eff_ctx_ceiling}"
                )
                effective_prompt_target = next_target
                continue

            turn2_max_tokens = (
                min(32, max(1, eff_ctx_ceiling - chosen_est_t2 - 4))
                if eff_ctx_ceiling is not None
                else min(32, tier_decode_budget)
            )
            t2_messages = build_turn2_followup_messages(cal["prompt_text"], chosen_reply)
            try:
                t2_run = stream_chat_completion(
                    v1_base=v1_base,
                    client=client,
                    tokenizer=tokenizer,
                    model_id=model_id,
                    messages=t2_messages,
                    max_tokens=turn2_max_tokens,
                    temperature=0.0,
                    timeout=timeout,
                )
                t2_meta = {
                    "turn2_max_tokens": turn2_max_tokens,
                    "turn2_reply_truncated_tokens": chosen_trunc,
                    "est_turn2_prompt_tokens": chosen_est_t2,
                }
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 400:
                    next_target = effective_prompt_target - 64
                    extra_template_pad += 64
                    recalibration_reasons.append(f"turn2_http400_overflow:{effective_prompt_target}->{next_target}")
                    error_detail = f"Turn-2 HTTP 400 context_window_overflow: {exc}"[:200]
                    effective_prompt_target = next_target
                    continue
                stop_reason = "request_error"
                error_detail = f"Turn-2 HTTP {exc.code}: {exc}"[:200]
                crashed_or_swapped = True
                break
            except Exception as exc:
                stop_reason = "request_error"
                error_detail = f"Turn-2 {type(exc).__name__}: {exc}"[:200]
                crashed_or_swapped = True
                break

    snap = tier_sampler.snapshot()
    t_vm_ok = (
        snap.get("vm_stat_valid") is not False
        and snap.get("valid") is not False
        and isinstance(snap.get("swapouts_delta"), int)
        and not isinstance(snap.get("swapouts_delta"), bool)
        and int(snap["swapouts_delta"]) >= 0
    )
    t_sw = int(snap["swapouts_delta"]) if t_vm_ok else None
    t_therm = str(snap.get("thermal_state") or "unknown").strip().lower()
    t_therm_ok = snap.get("thermal_valid") is not False and t_therm in ("nominal", "fair", "serious")
    t_fp = snap.get("peak_true_footprint_gib")

    if not t_vm_ok or t_sw != 0:
        crashed_or_swapped = True
        if stop_reason is None:
            stop_reason = f"swapouts_detected: swapouts_delta={t_sw}" if t_vm_ok else "telemetry_invalid"
            if not error_detail:
                error_detail = stop_reason
    elif stop_reason is None:
        if not t_therm_ok:
            stop_reason = f"thermal_invalid: {t_therm}"
            error_detail = stop_reason
        elif max_footprint_gib is not None and float(max_footprint_gib) > 0:
            if eff_target_pid is None and not has_injected_sampler:
                stop_reason = "footprint_telemetry_unavailable: missing_target_pid"
                error_detail = stop_reason
            elif not isinstance(t_fp, (int, float)) or isinstance(t_fp, bool):
                stop_reason = "footprint_telemetry_unavailable: missing_rusage_footprint"
                error_detail = stop_reason
            elif float(t_fp) > float(max_footprint_gib):
                stop_reason = (
                    f"footprint_limit_exceeded: {float(t_fp):.3f} GiB > {float(max_footprint_gib):.3f} GiB"
                )
                error_detail = stop_reason

    if stop_reason is None:
        if cal is None:
            stop_reason = "context_window_overflow"
        elif not cal.get("within_tolerance", False):
            stop_reason = (
                f"prompt_tolerance_exceeded: got {cal.get('prompt_tokens')} vs "
                f"effective_target {effective_prompt_target} (error_pct={cal.get('error_pct')}%)"
            )
            error_detail = stop_reason
        elif int(cal.get("cold_cache_violations") or 0) > 0:
            stop_reason = f"cold_cache_violation: count={cal['cold_cache_violations']}"
            error_detail = stop_reason

    return {
        "passed_physical": stop_reason is None,
        "crashed_or_swapped": crashed_or_swapped,
        "stop_reason": stop_reason,
        "error_detail": error_detail,
        "ctx_target": ctx_target,
        "initial_effective_prompt_target": initial_effective_prompt_target,
        "effective_prompt_target": effective_prompt_target,
        "recalibration_reasons": recalibration_reasons,
        "learned_cpt": cur_cpt,
        "cal": cal,
        "t2_run": t2_run,
        "t2_meta": t2_meta,
        "snap": snap,
    }


def _build_stopped_tier_entry(res: dict[str, Any]) -> dict[str, Any]:
    snap = res.get("snap") if isinstance(res.get("snap"), dict) else {}
    return {
        "target_tokens": res["ctx_target"],
        "nominal_target_tokens": res["ctx_target"],
        "initial_effective_prompt_target": res["initial_effective_prompt_target"],
        "effective_prompt_target": res["effective_prompt_target"],
        "recalibration_reasons": list(res.get("recalibration_reasons") or []),
        "stop_reason": res.get("stop_reason"),
        "error_detail": res.get("error_detail") or "",
        "server_crashed_or_swapped": bool(res.get("crashed_or_swapped")),
        "swapouts_delta": snap.get("swapouts_delta"),
        "peak_wired_gb": snap.get("peak_wired_gb"),
        "peak_wired_bytes": snap.get("peak_wired_bytes"),
        "base_wired_gb": snap.get("base_wired_gb"),
        "idle_base_wired_bytes": snap.get("idle_base_wired_bytes"),
        "idle_base_wired_gb": snap.get("idle_base_wired_gb"),
        "peak_true_footprint_gib": snap.get("peak_true_footprint_gib"),
        "net_delta_wired_gib": snap.get("net_delta_wired_gib"),
        "effective_working_set_gib": snap.get("effective_working_set_gib"),
        "compressor_delta_mb": snap.get("compressor_delta_mb"),
        "thermal_state": snap.get("thermal_state"),
    }


def run_llm_benchmark(
    url_or_slug: str = "",
    pos_slug: str = "",
    *,
    url: str = "",
    slug: str = "",
    model: str = "",
    mode: str = "quick",
    ctx_list: Sequence[int] | str | None = None,
    concurrency: int = 4,
    max_tokens: int = 384,
    thinking: bool = False,
    out: str | Path | None = None,
    out_path: str | Path | None = None,
    raw_jsonl: str | Path | None = None,
    raw_jsonl_path: str | Path | None = None,
    emit_yaml: str | Path | None = None,
    emit_yaml_path: str | Path | None = None,
    update_profile: str | Path | None = None,
    update_profile_path: str | Path | None = None,
    engine: str = "",
    quantization: str = "",
    hf_repo: str = "",
    hf_revision: str = "",
    chip: str = "",
    ram_gb: int = 0,
    gpu_cores: int | None = None,
    requires_sudo: bool = False,
    launch_cmd: str = "",
    contributor: str = "@community",
    timeout: float = 300.0,
    target_pid: int | None = None,
    probe_max_ctx: bool = False,
    native_max_ctx: int | None = None,
    max_footprint_gib: float | None = None,
    probe_sampler_factory: Callable[[], WiredMemorySampler] | None = None,
    cooldown_on_throttle: bool = True,
    max_cooldown_s: float = 5.0,
    allow_remote: bool = True,
    repo_root: Path | None = None,
    sampler: WiredMemorySampler | None = None,
    spec_version: str | None = None,
    server_ctx_limit: int | None = None,
    idle_base_wired_bytes: int | None = None,
    allow_remote_diagnostic: bool = False,
    role_tag: str = "",
    quality_ctx_cap: int | None = None,
    tier_sampler_factory: Callable[..., WiredMemorySampler] | None = None,
    restart_server_fn: Callable[[int], Any] | None = None,
    strict_yaml: bool = False,
) -> dict[str, Any]:
    """Run the Model2Metal v2.0/v3.0 standardized 5-task LLM/VLM benchmark (`quick` or `full`)."""
    # Flexible positional / keyword normalization for CLI & programmatic callers
    eff_url = url
    eff_slug = slug or pos_slug
    if url_or_slug:
        if url_or_slug.startswith(("http://", "https://")):
            eff_url = eff_url or url_or_slug
        elif not eff_slug:
            eff_slug = url_or_slug
        elif not eff_url:
            eff_url = url_or_slug
    eff_url = (eff_url or "http://127.0.0.1:8000/v1").strip()
    eff_slug = eff_slug.strip()
    if not eff_slug:
        raise ValueError("`slug` is required for run_llm_benchmark")

    norm_mode = mode.strip().lower()
    if norm_mode not in ("quick", "full"):
        raise ValueError(f"Invalid benchmark mode '{mode}'. Expected 'quick' or 'full'.")

    explicit_ctx_ints: list[int] | None = None
    if ctx_list is not None and ctx_list != "":
        explicit_ctx_ints = parse_ctx_list(ctx_list, mode=norm_mode)

    # Version dispatch: preserve 100% compatibility with legacy v2.0 callers (probe_max_ctx / 1024 / explicit 2.0)
    req_spec = str(spec_version).strip() if (spec_version is not None and str(spec_version).strip()) else None
    if req_spec is not None and req_spec not in ("2.0", "3.0"):
        raise ValueError(f"Unsupported spec_version '{req_spec}'. Expected '2.0' or '3.0'.")

    if req_spec == "3.0":
        if probe_max_ctx:
            raise ValueError("spec_version='3.0' forbids legacy Stage B probe_max_ctx=True")
        if explicit_ctx_ints is not None and 1024 in explicit_ctx_ints:
            raise ValueError("spec_version='3.0' forbids legacy 1024-token tier in ctx_list")
        eff_spec_version = "3.0"
    elif req_spec == "2.0":
        eff_spec_version = "2.0"
    else:
        if (
            probe_max_ctx
            or probe_sampler_factory is not None
            or (explicit_ctx_ints is not None and 1024 in explicit_ctx_ints)
        ):
            eff_spec_version = "2.0"
        else:
            eff_spec_version = "3.0"

    v1_base, root_base = _split_api_urls(eff_url)
    if not allow_remote and not is_loopback_url(v1_base):
        raise ValueError(f"Non-loopback endpoint '{eff_url}' rejected when allow_remote=False.")

    eff_emit = emit_yaml_path or emit_yaml
    eff_update = update_profile_path or update_profile
    is_loopback_host = _is_loopback_hostname(v1_base)
    is_remote_host = not is_loopback_host

    if eff_spec_version == "3.0" and is_remote_host:
        if norm_mode == "full" and not allow_remote_diagnostic:
            raise ValueError(
                f"v3.0 full benchmark requires loopback endpoint (127.0.0.1, localhost, or ::1), "
                f"got '{eff_url}'. Pass allow_remote_diagnostic=True for non-certified diagnostics."
            )
        if eff_emit or eff_update:
            raise ValueError(
                f"Refusing to emit or update certified v3.0 profile YAML from non-loopback endpoint '{eff_url}'."
            )

    # Extract startup server context ceiling & Splash --max-memory fingerprint
    cmd_ctx_limit: int | None = None
    tested_max_memory_mib: int | None = None
    if launch_cmd.strip():
        cmd_ctx_limit = extract_server_ctx_limit_from_recipe_or_cmd(launch_cmd)
        tested_max_memory_mib = extract_splash_max_memory_mib(launch_cmd)

    if server_ctx_limit is not None and not isinstance(server_ctx_limit, bool) and int(server_ctx_limit) > 0:
        tested_server_ctx_limit: int | None = int(server_ctx_limit)
    else:
        tested_server_ctx_limit = cmd_ctx_limit

    client = _opener(v1_base)
    model_id = _discover_model_id(
        v1_base=v1_base,
        client=client,
        requested_model=model,
        slug=eff_slug,
        timeout=timeout,
        repo_root=repo_root,
    )
    tokenizer = _ServerTokenizer(v1_base, root_base, model_id, client, timeout)

    target_contexts = (
        list(explicit_ctx_ints)
        if explicit_ctx_ints is not None
        else parse_ctx_list(None, mode=norm_mode)
    )
    eff_max_tokens = max(int(max_tokens), 2048) if thinking else int(max_tokens)
    auto_expanded_thinking = bool(thinking and int(max_tokens) < 2048)

    hw = detect_hardware()
    eff_chip = chip.strip() or hw.chip or "Apple M4"
    eff_ram = int(ram_gb) if int(ram_gb) > 0 else (hw.ram_gb if hw.ram_gb >= 8 else 16)
    eff_gpu_cores = gpu_cores if (gpu_cores and gpu_cores > 0) else hw.gpu_cores

    # Resolve model meta & native_max_ctx
    _, resolved_meta = _resolve_repo_model_meta(eff_slug, "llm", repo_root=repo_root)
    eff_native_max_ctx: int | None = None
    if native_max_ctx is not None and not isinstance(native_max_ctx, bool) and int(native_max_ctx) >= 2048:
        eff_native_max_ctx = int(native_max_ctx)
    else:
        meta_nmc = resolved_meta.get("native_max_ctx")
        if isinstance(meta_nmc, int) and not isinstance(meta_nmc, bool) and meta_nmc >= 2048:
            eff_native_max_ctx = meta_nmc
        elif probe_max_ctx:
            eff_native_max_ctx = 131072

    ceiling_parts = [
        int(x)
        for x in (tested_server_ctx_limit, eff_native_max_ctx)
        if isinstance(x, int) and not isinstance(x, bool) and x > 0
    ]
    eff_ctx_ceiling: int | None = min(ceiling_parts) if ceiling_parts else None

    eff_idle_wired_bytes: int | None = None
    if idle_base_wired_bytes is not None and not isinstance(idle_base_wired_bytes, bool) and int(idle_base_wired_bytes) >= 0:
        eff_idle_wired_bytes = int(idle_base_wired_bytes)
    elif sampler is not None and getattr(sampler, "idle_base_wired_bytes", None) is not None:
        eff_idle_wired_bytes = int(sampler.idle_base_wired_bytes)

    raw_events: list[dict[str, Any]] = []
    cold_cache_violations = 0
    cooldown_events: list[dict[str, Any]] = []

    eff_target_pid = int(target_pid) if (target_pid is not None and int(target_pid) > 0) else None
    if sampler is not None:
        active_sampler = sampler
        if hasattr(active_sampler, "ram_gb") and getattr(active_sampler, "ram_gb", None) is None:
            active_sampler.ram_gb = eff_ram
        if (
            hasattr(active_sampler, "idle_base_wired_bytes")
            and getattr(active_sampler, "idle_base_wired_bytes", None) is None
            and eff_idle_wired_bytes is not None
        ):
            active_sampler.idle_base_wired_bytes = eff_idle_wired_bytes
    else:
        active_sampler = WiredMemorySampler(
            pid=eff_target_pid,
            interval_s=0.25,
            idle_base_wired_bytes=eff_idle_wired_bytes,
            ram_gb=eff_ram,
        )

    def _run_phase1_and_phase2() -> tuple[dict[str, dict[str, Any]], list[str], list[float], dict[str, Any] | None]:
        nonlocal eff_max_tokens, auto_expanded_thinking, cold_cache_violations
        g_runs: dict[str, dict[str, Any]] = {}
        t_outputs: list[str] = []
        d_samples: list[float] = []

        for task_id in BENCH_TASKS:
            prompt_text, nonce = build_task_prompt(task_id)
            res = stream_chat_completion(
                v1_base=v1_base,
                client=client,
                tokenizer=tokenizer,
                model_id=model_id,
                messages=[{"role": "user", "content": prompt_text}],
                max_tokens=eff_max_tokens,
                temperature=0.0,
                timeout=timeout,
            )
            if res["thinking_detected"] and eff_max_tokens < 2048:
                eff_max_tokens = 2048
                auto_expanded_thinking = True
                if res["completion_tokens"] >= int(max_tokens) - 4 or res["content_tokens"] < 32:
                    prompt_text, nonce = build_task_prompt(task_id)
                    res = stream_chat_completion(
                        v1_base=v1_base,
                        client=client,
                        tokenizer=tokenizer,
                        model_id=model_id,
                        messages=[{"role": "user", "content": prompt_text}],
                        max_tokens=eff_max_tokens,
                        temperature=0.0,
                        timeout=timeout,
                    )

            if not res["cold_cache_ok"]:
                cold_cache_violations += 1
            if res["draft_accept_tokens"] is not None:
                d_samples.append(float(res["draft_accept_tokens"]))

            eval_text = res["content_text"].strip() or res["full_text"]
            t_outputs.append(eval_text)
            loop_chk = detect_ngram_loop(eval_text)
            g_runs[task_id] = {
                "task": task_id,
                "nonce": nonce,
                "tg_tok_s": res["tg_tok_s"],
                "pp_tok_s": res["pp_tok_s"],
                "ttft_s": res["ttft_s"],
                "ttfa_s": res["ttfa_s"],
                "unclosed_think": bool(res["unclosed_think"]),
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "first_emit_tokens": res["first_emit_tokens"],
                "first_emit_source": res["first_emit_source"],
                "reasoning_tokens": res["reasoning_tokens"],
                "content_tokens": res["content_tokens"],
                "cached_tokens": res["cached_tokens"],
                "draft_accept_tokens": res["draft_accept_tokens"],
                "loop_detected": loop_chk["loop_detected"],
            }
            raw_events.append({"phase": "tasks_greedy", "sampling": "temp=0.0", **g_runs[task_id]})

        if cooldown_on_throttle:
            cd = maybe_cooldown_if_throttled(max_wait_s=max_cooldown_s)
            if cd["waited_s"] > 0:
                cooldown_events.append({"after_phase": "tasks_greedy", **cd})

        s_verif: dict[str, Any] | None = None
        if norm_mode == "full":
            sampled_by_task: dict[str, float] = {}
            for task_id in BENCH_TASKS:
                prompt_text, nonce = build_task_prompt(task_id)
                s_res = stream_chat_completion(
                    v1_base=v1_base,
                    client=client,
                    tokenizer=tokenizer,
                    model_id=model_id,
                    messages=[{"role": "user", "content": prompt_text}],
                    max_tokens=eff_max_tokens,
                    temperature=0.7,
                    top_p=0.95,
                    timeout=timeout,
                )
                if not s_res["cold_cache_ok"]:
                    cold_cache_violations += 1
                sampled_by_task[task_id] = s_res["tg_tok_s"]
                t_outputs.append(s_res["content_text"].strip() or s_res["full_text"])
                raw_events.append(
                    {
                        "phase": "tasks_sampled",
                        "sampling": "temp=0.7,top_p=0.95",
                        "task": task_id,
                        "nonce": nonce,
                        "tg_tok_s": s_res["tg_tok_s"],
                        "ttft_s": s_res["ttft_s"],
                        "ttfa_s": s_res["ttfa_s"],
                        "unclosed_think": bool(s_res["unclosed_think"]),
                        "prompt_tokens": s_res["prompt_tokens"],
                        "completion_tokens": s_res["completion_tokens"],
                        "first_emit_tokens": s_res["first_emit_tokens"],
                        "reasoning_tokens": s_res["reasoning_tokens"],
                        "content_tokens": s_res["content_tokens"],
                        "cached_tokens": s_res["cached_tokens"],
                    }
                )
            greedy_mean = statistics.mean(r["tg_tok_s"] for r in g_runs.values())
            sampled_mean = statistics.mean(sampled_by_task.values())
            s_verif = {
                "temperature": 0.7,
                "top_p": 0.95,
                "tg_avg_tok_s": round(sampled_mean, 2),
                "tg_by_task": sampled_by_task,
                "delta_vs_greedy_pct": round(((sampled_mean - greedy_mean) / max(1e-6, greedy_mean)) * 100.0, 2),
            }
            if cooldown_on_throttle:
                cd = maybe_cooldown_if_throttled(max_wait_s=max_cooldown_s)
                if cd["waited_s"] > 0:
                    cooldown_events.append({"after_phase": "tasks_sampled", **cd})
        return g_runs, t_outputs, d_samples, s_verif

    def _run_phase4_concurrency() -> dict[str, Any] | None:
        nonlocal cold_cache_violations
        eff_conc = max(1, int(concurrency))
        if norm_mode != "full" or eff_conc < 2:
            return None

        def _worker(slot_idx: int) -> dict[str, Any]:
            t_id = BENCH_TASKS[slot_idx % len(BENCH_TASKS)]
            p_txt, n_id = build_task_prompt(t_id)
            w_client = _opener(v1_base)
            w_tok = _ServerTokenizer(v1_base, root_base, model_id, w_client, timeout)
            r = stream_chat_completion(
                v1_base=v1_base,
                client=w_client,
                tokenizer=w_tok,
                model_id=model_id,
                messages=[{"role": "user", "content": p_txt}],
                max_tokens=eff_max_tokens,
                temperature=0.0,
                timeout=timeout,
            )
            return {"slot": slot_idx, "task": t_id, "nonce": n_id, **r}

        with ThreadPoolExecutor(max_workers=eff_conc) as pool:
            futs = [pool.submit(_worker, i) for i in range(eff_conc)]
            c_runs = [f.result() for f in futs]

        for cr in c_runs:
            if not cr["cold_cache_ok"]:
                cold_cache_violations += 1

        t_first_min = min(float(cr["t_first_non_empty"]) for cr in c_runs)
        t_last_max = max(float(cr["t_last_non_empty"]) for cr in c_runs)
        total_decode_toks = sum(max(0, int(cr["completion_tokens"]) - int(cr["first_emit_tokens"])) for cr in c_runs)
        decode_span_s = max(1e-6, t_last_max - t_first_min)
        if total_decode_toks > 0 and (t_last_max - t_first_min) > 1e-6:
            batch_tg_tok_s = round(total_decode_toks / decode_span_s, 2)
        else:
            wall_span_s = max(1e-6, max(float(cr["t_end"]) for cr in c_runs) - min(float(cr["t_start"]) for cr in c_runs))
            batch_tg_tok_s = round(sum(int(cr["completion_tokens"]) for cr in c_runs) / wall_span_s, 2)

        c_res = {
            "concurrency": eff_conc,
            "total_decode_toks": total_decode_toks,
            "total_decode_tok_s": batch_tg_tok_s,
            "per_stream_tg_tok_s": [cr["tg_tok_s"] for cr in c_runs],
            "total_completion_tokens": sum(int(cr["completion_tokens"]) for cr in c_runs),
        }
        raw_events.append({"phase": "concurrency", **c_res})
        return c_res

    def _run_phase5_smoke() -> dict[str, str]:
        nonlocal cold_cache_violations
        smoke_responses: dict[str, str] = {}
        smoke_max_toks = 1024 if (thinking or auto_expanded_thinking) else 192
        for chk in STANDARD_LLM_CHECKS:
            s_prompt, s_nonce = prepend_nonce(chk["prompt"])
            s_run = stream_chat_completion(
                v1_base=v1_base,
                client=client,
                tokenizer=tokenizer,
                model_id=model_id,
                messages=[{"role": "user", "content": s_prompt}],
                max_tokens=smoke_max_toks,
                temperature=0.0,
                timeout=timeout,
            )
            if not s_run["cold_cache_ok"]:
                cold_cache_violations += 1
            reply_txt = s_run["content_text"].strip() or s_run["full_text"]
            smoke_responses[chk["id"]] = reply_txt
            raw_events.append(
                {
                    "phase": "quality_smoke",
                    "check_id": chk["id"],
                    "nonce": s_nonce,
                    "completion_tokens": s_run["completion_tokens"],
                    "cached_tokens": s_run["cached_tokens"],
                }
            )
        return smoke_responses

    context_results: dict[int, dict[str, Any]] = {}
    stopped_tier_telemetry: dict[str, dict[str, Any]] = {}
    passed_physical_tiers: list[int] = []
    passed_tier_snaps: list[dict[str, Any]] = []
    requires_clean_restart_for_16k = False
    clean_restart_16k_performed = False
    learned_cpt = 3.8
    max_prompt_err_pct = 0.0
    ttft_warm_reuse_ms: float | None = None
    warm_reuse_detail: dict[str, Any] | None = None
    max_ctx_probe_info: dict[str, Any] | None = None
    ws_stage1_gib: float | None = None

    eff_conc = max(1, int(concurrency))

    if eff_spec_version == "2.0":
        # === Legacy v2.0 execution path (100% backward compatible with existing v2 tests & Stage B probe) ===
        with active_sampler:
            greedy_runs, task_outputs, draft_accept_samples, sampling_verification = _run_phase1_and_phase2()
            ctx_decode_budget = min(eff_max_tokens, 256) if not auto_expanded_thinking else min(eff_max_tokens, 512)

            warm_target_ctx: int | None = None
            if norm_mode == "full" and target_contexts:
                if 16384 in target_contexts:
                    warm_target_ctx = 16384
                else:
                    le_16k = [c for c in target_contexts if c <= 16384]
                    warm_target_ctx = max(le_16k) if le_16k else target_contexts[0]

            for ctx_target in target_contexts:
                stage_a_max_prompt = (
                    max(1, eff_native_max_ctx - 128)
                    if (eff_native_max_ctx is not None and ctx_target >= eff_native_max_ctx)
                    else None
                )
                cal = calibrate_and_measure_context_tier(
                    target_tokens=ctx_target,
                    v1_base=v1_base,
                    client=client,
                    tokenizer=tokenizer,
                    model_id=model_id,
                    decode_max_tokens=ctx_decode_budget,
                    initial_chars_per_token=learned_cpt,
                    tolerance_ratio=0.02,
                    timeout=timeout,
                    max_prompt_tokens=stage_a_max_prompt,
                )
                learned_cpt = float(cal["learned_chars_per_token"])
                cold_cache_violations += int(cal["cold_cache_violations"])
                max_prompt_err_pct = max(max_prompt_err_pct, float(cal["error_pct"]))
                c_run = cal["run"]

                context_results[ctx_target] = {
                    "target_tokens": ctx_target,
                    "prompt_tokens": cal["prompt_tokens"],
                    "error_pct": cal["error_pct"],
                    "within_tolerance": cal["within_tolerance"],
                    "probes_count": cal["probes_count"],
                    "pp_tok_s": c_run["pp_tok_s"],
                    "tg_tok_s": c_run["tg_tok_s"],
                    "ttft_s": c_run["ttft_s"],
                    "completion_tokens": c_run["completion_tokens"],
                    "first_emit_tokens": c_run["first_emit_tokens"],
                    "cached_tokens": c_run["cached_tokens"],
                }
                raw_events.append({"phase": "context_curve", "nonce": cal["nonce"], **context_results[ctx_target]})

                if norm_mode == "full" and warm_target_ctx == ctx_target:
                    t2_messages = build_turn2_followup_messages(
                        cal["prompt_text"],
                        c_run["content_text"].strip() or c_run["full_text"],
                    )
                    t2_run = stream_chat_completion(
                        v1_base=v1_base,
                        client=client,
                        tokenizer=tokenizer,
                        model_id=model_id,
                        messages=t2_messages,
                        max_tokens=min(128, ctx_decode_budget),
                        temperature=0.0,
                        timeout=timeout,
                    )
                    ttft_warm_reuse_ms = round(float(t2_run["ttft_s"]) * 1000.0, 2)
                    warm_reuse_detail = {
                        "anchor_ctx_tokens": ctx_target,
                        "prompt_tokens": t2_run["prompt_tokens"],
                        "cached_tokens": t2_run["cached_tokens"],
                        "ttft_warm_reuse_ms": ttft_warm_reuse_ms,
                        "tg_tok_s": t2_run["tg_tok_s"],
                    }
                    raw_events.append({"phase": "turn2_warm_reuse", **warm_reuse_detail})

            if cooldown_on_throttle:
                cd = maybe_cooldown_if_throttled(max_wait_s=max_cooldown_s)
                if cd["waited_s"] > 0:
                    cooldown_events.append({"after_phase": "context_curve", **cd})

            concurrency_result = _run_phase4_concurrency()
            smoke_responses = _run_phase5_smoke()

        mem_snap = active_sampler.snapshot()
        vm_ok = (
            mem_snap.get("vm_stat_valid") is not False
            and mem_snap.get("valid") is not False
            and isinstance(mem_snap.get("swapouts_delta"), int)
            and not isinstance(mem_snap.get("swapouts_delta"), bool)
            and int(mem_snap["swapouts_delta"]) >= 0
            and isinstance(mem_snap.get("peak_wired_gb"), (int, float))
            and not isinstance(mem_snap.get("peak_wired_gb"), bool)
        )
        raw_therm = str(mem_snap.get("thermal_state") or "unknown").strip().lower()
        therm_ok = (
            mem_snap.get("thermal_valid") is not False
            and mem_snap.get("valid") is not False
            and raw_therm in ("nominal", "fair", "serious")
        )
        telemetry_valid = bool(vm_ok and therm_ok)
        swapouts_delta: int | None = int(mem_snap["swapouts_delta"]) if vm_ok else None
        thermal_state = raw_therm if therm_ok else "unknown"
        stage_a_peak_fp_gib = mem_snap.get("peak_true_footprint_gib")
        footprint_ok = True
        footprint_fail_reason = ""
        if max_footprint_gib is not None and float(max_footprint_gib) > 0:
            if eff_target_pid is None and sampler is None:
                footprint_ok = False
                footprint_fail_reason = "missing_target_pid"
            elif not isinstance(stage_a_peak_fp_gib, (int, float)) or isinstance(stage_a_peak_fp_gib, bool):
                footprint_ok = False
                footprint_fail_reason = "missing_rusage_footprint"
            elif float(stage_a_peak_fp_gib) > float(max_footprint_gib):
                footprint_ok = False
                footprint_fail_reason = f"{float(stage_a_peak_fp_gib):.2f}GiB>{float(max_footprint_gib):.2f}GiB"

        max_zero_swap_ctx = (
            max(context_results.keys())
            if (vm_ok and swapouts_delta == 0 and footprint_ok and context_results)
            else None
        )
        passed_physical_tiers = sorted(context_results.keys()) if max_zero_swap_ctx is not None else []

        # === Stage B (Optional, Strictly Isolated): Post-Certification Max-Context OOM Probe (v2.0 only) ===
        if probe_max_ctx:
            max_ctx_probe_info = {
                "enabled": True,
                "native_max_ctx": eff_native_max_ctx,
                "stage_a_max_zero_swap_ctx": max_zero_swap_ctx,
                "attempted_tiers": [],
                "passed_tiers": [],
                "stopped_at_ctx": None,
                "stop_reason": None,
            }
            stage_a_passed_64k = (
                vm_ok
                and swapouts_delta == 0
                and footprint_ok
                and max_zero_swap_ctx is not None
                and max_zero_swap_ctx >= 65536
            )
            if not stage_a_passed_64k:
                max_ctx_probe_info["stop_reason"] = (
                    "skipped: Stage A did not certify zero-swap at >=64K"
                    if (vm_ok and swapouts_delta == 0 and footprint_ok)
                    else "skipped: Stage A zero-swap/footprint gate failed"
                )
            elif eff_native_max_ctx is None or eff_native_max_ctx <= max_zero_swap_ctx:
                max_ctx_probe_info["stop_reason"] = "already_at_native_max_ctx"
            else:
                probe_ladder = sorted(
                    {
                        t
                        for t in (131072, 262144, 524288, eff_native_max_ctx)
                        if max_zero_swap_ctx < t <= eff_native_max_ctx
                    }
                )
                for tier_ctx in probe_ladder:
                    max_ctx_probe_info["attempted_tiers"].append(tier_ctx)
                    if eff_target_pid is not None:
                        reset_pid_footprint_interval(eff_target_pid)
                    p_sampler = (
                        probe_sampler_factory()
                        if probe_sampler_factory is not None
                        else WiredMemorySampler(pid=eff_target_pid, interval_s=0.25, ram_gb=eff_ram)
                    )
                    probe_err: str | None = None
                    p_cal: dict[str, Any] | None = None
                    try:
                        with p_sampler:
                            p_cal = calibrate_and_measure_context_tier(
                                target_tokens=tier_ctx,
                                v1_base=v1_base,
                                client=client,
                                tokenizer=tokenizer,
                                model_id=model_id,
                                decode_max_tokens=64,
                                initial_chars_per_token=learned_cpt,
                                tolerance_ratio=0.02,
                                timeout=timeout,
                                max_prompt_tokens=max(1, eff_native_max_ctx - 128),
                            )
                    except Exception as exc:
                        probe_err = f"{type(exc).__name__}: {exc}"

                    p_snap = p_sampler.snapshot()
                    p_vm_ok = (
                        p_snap.get("vm_stat_valid") is not False
                        and isinstance(p_snap.get("swapouts_delta"), int)
                        and not isinstance(p_snap.get("swapouts_delta"), bool)
                    )
                    p_sw = int(p_snap["swapouts_delta"]) if p_vm_ok else None
                    p_fp = p_snap.get("peak_true_footprint_gib")
                    p_fp_missing = False
                    p_fp_exceeded = False
                    if max_footprint_gib is not None and float(max_footprint_gib) > 0:
                        if not isinstance(p_fp, (int, float)) or isinstance(p_fp, bool):
                            p_fp_missing = True
                        elif float(p_fp) > float(max_footprint_gib):
                            p_fp_exceeded = True

                    if probe_err is not None:
                        max_ctx_probe_info["stopped_at_ctx"] = tier_ctx
                        max_ctx_probe_info["stop_reason"] = f"request_error: {probe_err[:200]}"
                        break
                    if not p_vm_ok or p_sw != 0:
                        max_ctx_probe_info["stopped_at_ctx"] = tier_ctx
                        max_ctx_probe_info["stop_reason"] = f"swapouts_detected: swapouts_delta={p_sw}"
                        break
                    if p_fp_missing:
                        max_ctx_probe_info["stopped_at_ctx"] = tier_ctx
                        max_ctx_probe_info["stop_reason"] = "footprint_telemetry_unavailable: rusage_info_v6 missing"
                        break
                    if p_fp_exceeded:
                        max_ctx_probe_info["stopped_at_ctx"] = tier_ctx
                        max_ctx_probe_info["stop_reason"] = (
                            f"footprint_limit_exceeded: {float(p_fp):.3f} GiB > {float(max_footprint_gib):.3f} GiB"
                        )
                        break

                    assert p_cal is not None
                    if not p_cal.get("within_tolerance", False):
                        max_ctx_probe_info["stopped_at_ctx"] = tier_ctx
                        max_ctx_probe_info["stop_reason"] = (
                            f"prompt_tolerance_exceeded: got {p_cal.get('prompt_tokens')} vs target {tier_ctx} "
                            f"(error_pct={p_cal.get('error_pct')}%)"
                        )
                        break
                    if int(p_cal["cold_cache_violations"]) > 0:
                        max_ctx_probe_info["stopped_at_ctx"] = tier_ctx
                        max_ctx_probe_info["stop_reason"] = (
                            f"cold_cache_violation: count={p_cal['cold_cache_violations']}"
                        )
                        break

                    learned_cpt = float(p_cal["learned_chars_per_token"])
                    max_prompt_err_pct = max(max_prompt_err_pct, float(p_cal["error_pct"]))
                    p_run = p_cal["run"]
                    context_results[tier_ctx] = {
                        "target_tokens": tier_ctx,
                        "prompt_tokens": p_cal["prompt_tokens"],
                        "error_pct": p_cal["error_pct"],
                        "within_tolerance": p_cal["within_tolerance"],
                        "probes_count": p_cal["probes_count"],
                        "pp_tok_s": p_run["pp_tok_s"],
                        "tg_tok_s": p_run["tg_tok_s"],
                        "ttft_s": p_run["ttft_s"],
                        "completion_tokens": p_run["completion_tokens"],
                        "first_emit_tokens": p_run["first_emit_tokens"],
                        "cached_tokens": p_run["cached_tokens"],
                    }
                    if isinstance(p_snap.get("peak_wired_gb"), (int, float)):
                        mem_snap["peak_wired_gb"] = round(
                            max(float(mem_snap.get("peak_wired_gb") or 0.0), float(p_snap["peak_wired_gb"])),
                            2,
                        )
                    if (
                        isinstance(p_snap.get("peak_wired_bytes"), int)
                        and (
                            mem_snap.get("peak_wired_bytes") is None
                            or int(p_snap["peak_wired_bytes"]) > int(mem_snap["peak_wired_bytes"])
                        )
                    ):
                        mem_snap["peak_wired_bytes"] = int(p_snap["peak_wired_bytes"])
                        mem_snap["peak_wired_gb"] = round(int(p_snap["peak_wired_bytes"]) / 1e9, 2)
                    if (
                        isinstance(p_snap.get("peak_true_footprint_bytes"), int)
                        and (
                            mem_snap.get("peak_true_footprint_bytes") is None
                            or int(p_snap["peak_true_footprint_bytes"]) > int(mem_snap["peak_true_footprint_bytes"])
                        )
                    ):
                        mem_snap["peak_true_footprint_bytes"] = int(p_snap["peak_true_footprint_bytes"])
                        mem_snap["peak_true_footprint_gib"] = round(
                            int(p_snap["peak_true_footprint_bytes"]) / (1024 ** 3),
                            4,
                        )
                    if isinstance(p_snap.get("compressor_delta_mb"), (int, float)):
                        prev_cd = mem_snap.get("compressor_delta_mb")
                        mem_snap["compressor_delta_mb"] = round(
                            max(float(prev_cd) if isinstance(prev_cd, (int, float)) else 0.0, float(p_snap["compressor_delta_mb"])),
                            2,
                        )
                    max_zero_swap_ctx = tier_ctx
                    passed_physical_tiers.append(tier_ctx)
                    max_ctx_probe_info["passed_tiers"].append(
                        {
                            "target_tokens": tier_ctx,
                            "prompt_tokens": p_cal["prompt_tokens"],
                            "pp_tok_s": p_run["pp_tok_s"],
                            "tg_tok_s": p_run["tg_tok_s"],
                            "peak_wired_gb": p_snap.get("peak_wired_gb"),
                            "peak_wired_bytes": p_snap.get("peak_wired_bytes"),
                            "peak_true_footprint_gib": p_fp,
                            "peak_true_footprint_bytes": p_snap.get("peak_true_footprint_bytes"),
                        }
                    )
                    raw_events.append({"phase": "max_ctx_probe", "nonce": p_cal["nonce"], **context_results[tier_ctx]})

    else:
        # === v3.0 Single-Pass Adaptive Execution with Isolated Per-Tier Samplers & Stopped-Tier Swap Isolation ===
        with active_sampler:
            greedy_runs, task_outputs, draft_accept_samples, sampling_verification = _run_phase1_and_phase2()
            concurrency_result = _run_phase4_concurrency()
            smoke_responses = _run_phase5_smoke()

        stage1_snap = active_sampler.snapshot()
        ws_stage1_gib = _resolve_snap_effective_ws_gib(
            stage1_snap,
            ram_gb=eff_ram,
            idle_base_wired_bytes=eff_idle_wired_bytes,
        )

        stage1_vm_ok = (
            stage1_snap.get("vm_stat_valid") is not False
            and stage1_snap.get("valid") is not False
            and isinstance(stage1_snap.get("swapouts_delta"), int)
            and not isinstance(stage1_snap.get("swapouts_delta"), bool)
            and int(stage1_snap["swapouts_delta"]) >= 0
            and isinstance(stage1_snap.get("peak_wired_gb"), (int, float))
            and not isinstance(stage1_snap.get("peak_wired_gb"), bool)
        )
        stage1_therm = str(stage1_snap.get("thermal_state") or "unknown").strip().lower()
        stage1_therm_ok = stage1_snap.get("thermal_valid") is not False and stage1_therm in ("nominal", "fair", "serious")
        stage_a_peak_fp_gib = stage1_snap.get("peak_true_footprint_gib")
        footprint_ok = True
        footprint_fail_reason = ""
        if max_footprint_gib is not None and float(max_footprint_gib) > 0:
            if eff_target_pid is None and sampler is None:
                footprint_ok = False
                footprint_fail_reason = "missing_target_pid"
            elif not isinstance(stage_a_peak_fp_gib, (int, float)) or isinstance(stage_a_peak_fp_gib, bool):
                footprint_ok = False
                footprint_fail_reason = "missing_rusage_footprint"
            elif float(stage_a_peak_fp_gib) > float(max_footprint_gib):
                footprint_ok = False
                footprint_fail_reason = f"{float(stage_a_peak_fp_gib):.2f}GiB>{float(max_footprint_gib):.2f}GiB"

        # Resolve thinking wall & known quality/recipe cap for conditional mandatory 16K probing
        probe_prof = {
            "category": "llm",
            "bench_spec_version": "3.0",
            "ram_gb": eff_ram,
            "requires_sudo": requires_sudo,
            "engine": engine,
            "quantization": quantization,
            "recipe": {"launch_cmd": launch_cmd},
        }
        resolved_qq_hint: dict[str, Any] | None = None
        if isinstance(resolved_meta.get("quant_quality"), dict) and resolved_meta["quant_quality"]:
            try:
                resolved_qq_hint = resolve_profile_quant_quality(resolved_meta, probe_prof)
            except Exception:
                resolved_qq_hint = None

        stage1_saw_thinking = any(int(r.get("reasoning_tokens") or 0) > 0 for r in greedy_runs.values())
        eff_is_thinking = bool(
            thinking
            or auto_expanded_thinking
            or stage1_saw_thinking
            or is_thinking_default_model(resolved_meta, probe_prof, resolved_qq_hint)
        )
        tg_floor = 22.0 if eff_is_thinking else 15.0
        auth_budget_gib = interpolate_memory_budget_gib(
            DEDICATED_SUDO_MAX_WORKING_SET_GIB if requires_sudo else ZERO_SUDO_MAX_WORKING_SET_GIB,
            eff_ram,
        )

        computed_qcap: int | None = None
        try:
            q_hint = compute_usable_context(probe_prof, resolved_meta, resolved_qq_hint, ram_gb=eff_ram)
            if isinstance(q_hint.get("quality_ctx_cap"), int) and q_hint["quality_ctx_cap"] > 0:
                computed_qcap = int(q_hint["quality_ctx_cap"])
        except Exception:
            computed_qcap = None

        cap_cands = [
            int(x)
            for x in (quality_ctx_cap, computed_qcap, tested_server_ctx_limit, eff_native_max_ctx)
            if isinstance(x, int) and not isinstance(x, bool) and x > 0
        ]
        known_eff_cap = min(cap_cands) if cap_cands else None
        force_measure_16k = bool(known_eff_cap is not None and 16384 <= known_eff_cap < 32768)

        ctx_decode_budget = min(eff_max_tokens, 256) if not auto_expanded_thinking else min(eff_max_tokens, 512)

        def _make_tier_sampler(tier_ctx: int) -> Any:
            if tier_sampler_factory is not None:
                try:
                    sig = inspect.signature(tier_sampler_factory)
                    if len(sig.parameters) >= 1:
                        ts = tier_sampler_factory(tier_ctx)
                    else:
                        ts = tier_sampler_factory()
                except TypeError:
                    ts = tier_sampler_factory()
                if hasattr(ts, "ram_gb") and getattr(ts, "ram_gb", None) is None:
                    ts.ram_gb = eff_ram
                if (
                    hasattr(ts, "idle_base_wired_bytes")
                    and getattr(ts, "idle_base_wired_bytes", None) is None
                    and eff_idle_wired_bytes is not None
                ):
                    ts.idle_base_wired_bytes = eff_idle_wired_bytes
                return ts
            if sampler is not None:
                if isinstance(sampler, WiredMemorySampler):
                    return WiredMemorySampler(
                        pid=eff_target_pid if eff_target_pid is not None else (sampler.pid if sampler._explicit_pid else None),
                        interval_s=sampler.interval_s,
                        rusage_interval_s=sampler.rusage_interval_s,
                        vm_stat_fn=sampler._vm_stat_fn,
                        rss_fn=sampler._rss_fn,
                        therm_fn=sampler._therm_fn,
                        rusage_fn=sampler._rusage_fn if sampler._rusage_attached else None,
                        tree_pids_fn=sampler._tree_pids_fn,
                        reset_interval_fn=sampler._reset_interval_fn,
                        idle_base_wired_bytes=(
                            eff_idle_wired_bytes
                            if eff_idle_wired_bytes is not None
                            else sampler.idle_base_wired_bytes
                        ),
                        ram_gb=eff_ram,
                    )
                # Duck-typed custom test sampler (e.g. lightweight context manager without Thread state)
                return sampler
            return WiredMemorySampler(
                pid=eff_target_pid,
                interval_s=0.25,
                idle_base_wired_bytes=eff_idle_wired_bytes,
                ram_gb=eff_ram,
            )

        def _record_and_check_tier(tier_ctx: int, *, need_turn2: bool) -> dict[str, Any]:
            nonlocal learned_cpt, max_prompt_err_pct, ttft_warm_reuse_ms, warm_reuse_detail
            ts = _make_tier_sampler(tier_ctx)
            res = _measure_v3_context_tier(
                ctx_target=tier_ctx,
                v1_base=v1_base,
                client=client,
                tokenizer=tokenizer,
                model_id=model_id,
                ctx_decode_budget=ctx_decode_budget,
                eff_ctx_ceiling=eff_ctx_ceiling,
                learned_cpt=learned_cpt,
                need_turn2=need_turn2,
                timeout=timeout,
                tier_sampler=ts,
                max_footprint_gib=max_footprint_gib,
                eff_target_pid=eff_target_pid,
                has_injected_sampler=(sampler is not None or tier_sampler_factory is not None),
            )
            learned_cpt = float(res["learned_cpt"])
            if not res["passed_physical"]:
                st_entry = _build_stopped_tier_entry(res)
                stopped_tier_telemetry[str(tier_ctx)] = st_entry
                raw_events.append({"phase": "stopped_tier", **st_entry})
                return {**res, "interactive_ok": False}

            cal = res["cal"]
            assert cal is not None
            c_run = cal["run"]
            snap = res["snap"]
            max_prompt_err_pct = max(max_prompt_err_pct, float(cal["error_pct"]))

            tier_ws_gib = _resolve_snap_effective_ws_gib(
                snap,
                ram_gb=eff_ram,
                idle_base_wired_bytes=eff_idle_wired_bytes,
            )
            entry: dict[str, Any] = {
                "target_tokens": tier_ctx,
                "nominal_target_tokens": tier_ctx,
                "initial_effective_prompt_target": res["initial_effective_prompt_target"],
                "effective_prompt_target": res["effective_prompt_target"],
                "recalibration_reasons": list(res["recalibration_reasons"]),
                "prompt_tokens": cal["prompt_tokens"],
                "error_pct": cal["error_pct"],
                "within_tolerance": cal["within_tolerance"],
                "probes_count": cal["probes_count"],
                "pp_tok_s": c_run["pp_tok_s"],
                "tg_tok_s": c_run["tg_tok_s"],
                "ttft_s": c_run["ttft_s"],
                "completion_tokens": c_run["completion_tokens"],
                "first_emit_tokens": c_run["first_emit_tokens"],
                "cached_tokens": c_run["cached_tokens"],
                "swapouts_delta": int(snap["swapouts_delta"]),
                "peak_wired_gb": snap.get("peak_wired_gb"),
                "peak_wired_bytes": snap.get("peak_wired_bytes"),
                "base_wired_gb": snap.get("base_wired_gb"),
                "idle_base_wired_bytes": snap.get("idle_base_wired_bytes"),
                "idle_base_wired_gb": snap.get("idle_base_wired_gb"),
                "peak_true_footprint_gib": snap.get("peak_true_footprint_gib"),
                "net_delta_wired_gib": snap.get("net_delta_wired_gib"),
                "effective_working_set_gib": tier_ws_gib,
                "compressor_delta_mb": snap.get("compressor_delta_mb"),
                "thermal_state": snap.get("thermal_state"),
            }

            t2_run = res["t2_run"]
            warm_valid = False
            if t2_run is not None:
                w_ms = max(0.01, round(float(t2_run["ttft_s"]) * 1000.0, 2))
                w_ptoks = int(t2_run["prompt_tokens"])
                w_cached = int(t2_run["cached_tokens"])
                warm_valid = is_valid_v3_warm_reuse_evidence(tier_ctx, w_ms, w_cached, w_ptoks)
                entry["ttft_warm_ms"] = w_ms
                entry["warm_prompt_tokens"] = w_ptoks
                entry["warm_cached_tokens"] = w_cached
                entry["warm_reuse_valid"] = warm_valid
                if isinstance(res.get("t2_meta"), dict):
                    entry.update(res["t2_meta"])
                t2_detail = {
                    "anchor_ctx_tokens": tier_ctx,
                    "prompt_tokens": w_ptoks,
                    "cached_tokens": w_cached,
                    "ttft_warm_reuse_ms": w_ms,
                    "tg_tok_s": t2_run["tg_tok_s"],
                    "warm_reuse_valid": warm_valid,
                }
                raw_events.append({"phase": "turn2_warm_reuse", **t2_detail})
                if warm_reuse_detail is None or tier_ctx in (16384, 32768):
                    ttft_warm_reuse_ms = w_ms
                    warm_reuse_detail = t2_detail

            context_results[tier_ctx] = entry
            passed_physical_tiers.append(tier_ctx)
            passed_tier_snaps.append(snap)
            raw_events.append({"phase": "context_curve", "nonce": cal["nonce"], **entry})

            # Evaluate v3.0 interactive wall for ladder continuation
            tg_ok = float(c_run["tg_tok_s"]) >= tg_floor
            ttft_f = float(c_run["ttft_s"])
            if ttft_f <= 30.0:
                ttft_ok = True
            elif ttft_f <= 60.0:
                ttft_ok = warm_valid
            else:
                ttft_ok = False

            cum_ws_vals = [v for v in (ws_stage1_gib, tier_ws_gib) if isinstance(v, (int, float)) and v > 0]
            cum_ws_vals.extend(
                float(context_results[t]["effective_working_set_gib"])
                for t in passed_physical_tiers
                if t <= tier_ctx and isinstance(context_results[t].get("effective_working_set_gib"), (int, float))
            )
            cum_ws = max(cum_ws_vals) if cum_ws_vals else None
            budget_ok = cum_ws is not None and cum_ws <= auth_budget_gib + 1e-9
            return {**res, "interactive_ok": bool(tg_ok and ttft_ok and budget_ok)}

        def _try_clean_restart_for_16k() -> bool:
            nonlocal v1_base, root_base, client, tokenizer, eff_target_pid, tested_server_ctx_limit
            nonlocal eff_ctx_ceiling, eff_idle_wired_bytes, clean_restart_16k_performed
            if restart_server_fn is None:
                return False
            try:
                rinfo = restart_server_fn(16384)
            except Exception:
                return False
            if rinfo is False:
                return False
            if isinstance(rinfo, str) and rinfo.strip():
                v1_base, root_base = _split_api_urls(rinfo.strip())
                client = _opener(v1_base)
                tokenizer = _ServerTokenizer(v1_base, root_base, model_id, client, timeout)
            elif isinstance(rinfo, dict):
                if rinfo.get("url"):
                    v1_base, root_base = _split_api_urls(str(rinfo["url"]).strip())
                    client = _opener(v1_base)
                    tokenizer = _ServerTokenizer(v1_base, root_base, model_id, client, timeout)
                if isinstance(rinfo.get("pid"), int) and rinfo["pid"] > 0:
                    eff_target_pid = int(rinfo["pid"])
                if isinstance(rinfo.get("server_ctx_limit"), int) and rinfo["server_ctx_limit"] > 0:
                    tested_server_ctx_limit = int(rinfo["server_ctx_limit"])
                    c_parts = [
                        int(x)
                        for x in (tested_server_ctx_limit, eff_native_max_ctx)
                        if isinstance(x, int) and x > 0
                    ]
                    eff_ctx_ceiling = min(c_parts) if c_parts else tested_server_ctx_limit
                if isinstance(rinfo.get("idle_base_wired_bytes"), int) and rinfo["idle_base_wired_bytes"] >= 0:
                    eff_idle_wired_bytes = int(rinfo["idle_base_wired_bytes"])
            clean_restart_16k_performed = True
            return True

        # Execute Phase 3 Context Curve
        if explicit_ctx_ints is not None:
            for ctx_target in sorted(explicit_ctx_ints):
                need_t2 = bool(
                    norm_mode == "full"
                    and (ctx_target >= 16384 or (eff_ctx_ceiling is not None and ctx_target >= eff_ctx_ceiling))
                )
                r_tier = _record_and_check_tier(ctx_target, need_turn2=need_t2)
                if not r_tier["passed_physical"]:
                    break
        elif norm_mode == "quick":
            _record_and_check_tier(
                4096,
                need_turn2=bool(eff_ctx_ceiling is not None and eff_ctx_ceiling <= 4096),
            )
        else:
            # Canonical v3.0 Full Adaptive Ladder:
            # 1) Measure 4096 first
            r_4k = _record_and_check_tier(
                4096,
                need_turn2=bool(eff_ctx_ceiling is not None and eff_ctx_ceiling <= 4096),
            )
            if r_4k["passed_physical"]:
                if eff_ctx_ceiling is not None and eff_ctx_ceiling < 16384:
                    # Branch 1: <16K server ceiling — optional diagnostic point at ceiling, NEVER jump to 32K
                    if eff_ctx_ceiling >= 4096 + 4096:
                        _record_and_check_tier(eff_ctx_ceiling, need_turn2=True)
                elif eff_ctx_ceiling is not None and 16384 <= eff_ctx_ceiling < 32768:
                    # Branch 2: [16K, 32K) server ceiling — direct 16K + Turn-2 (+ ceiling if >= 4K higher)
                    r_16k = _record_and_check_tier(16384, need_turn2=True)
                    if r_16k["passed_physical"] and r_16k["interactive_ok"] and eff_ctx_ceiling >= 16384 + 4096:
                        _record_and_check_tier(eff_ctx_ceiling, need_turn2=True)
                else:
                    # Branch 3: >= 32K (or unknown) ceiling — probe 32K + Turn-2 directly
                    r_32k = _record_and_check_tier(32768, need_turn2=True)
                    if r_32k["passed_physical"] and r_32k["interactive_ok"]:
                        if force_measure_16k:
                            # Mandatory 16K + Turn-2 when known quality/recipe cap is in [16K, 32K)
                            _record_and_check_tier(16384, need_turn2=True)
                        # Climb upward up to eff_ctx_ceiling (default cap 65536 only if ceiling completely unknown)
                        up_ceiling = eff_ctx_ceiling if eff_ctx_ceiling is not None else 65536
                        up_tiers = [t for t in _V3_UPWARD_CTX_STEPS if 32768 < t <= up_ceiling]
                        prev_top = up_tiers[-1] if up_tiers else 32768
                        if eff_ctx_ceiling is not None and eff_ctx_ceiling > prev_top and (eff_ctx_ceiling - prev_top) >= 4096:
                            up_tiers.append(eff_ctx_ceiling)
                        for up_ctx in up_tiers:
                            r_up = _record_and_check_tier(up_ctx, need_turn2=True)
                            if not r_up["passed_physical"] or not r_up["interactive_ok"]:
                                break
                    elif r_32k["passed_physical"] and not r_32k["interactive_ok"]:
                        # 32K zero-swap & alive, failed interactive wall -> in-process fallback to 16K + Turn-2
                        _record_and_check_tier(16384, need_turn2=True)
                    else:
                        # 32K failed physically
                        if r_32k["crashed_or_swapped"]:
                            requires_clean_restart_for_16k = True
                            if _try_clean_restart_for_16k():
                                _record_and_check_tier(16384, need_turn2=True)
                        else:
                            # Clean HTTP 400 overflow / footprint cap with zero swap & alive server
                            _record_and_check_tier(16384, need_turn2=True)

        if cooldown_on_throttle:
            cd = maybe_cooldown_if_throttled(max_wait_s=max_cooldown_s)
            if cd["waited_s"] > 0:
                cooldown_events.append({"after_phase": "context_curve", **cd})

        mem_snap = _merge_memory_snapshots(
            [stage1_snap] + passed_tier_snaps,
            idle_base_wired_bytes=eff_idle_wired_bytes,
        )
        vm_ok = bool(stage1_vm_ok and mem_snap.get("vm_stat_valid") is not False)
        therm_ok = bool(stage1_therm_ok and mem_snap.get("thermal_valid") is not False)
        telemetry_valid = bool(vm_ok and therm_ok)
        swapouts_delta = (
            int(stage1_snap["swapouts_delta"]) + sum(int(s["swapouts_delta"]) for s in passed_tier_snaps)
            if vm_ok
            else None
        )
        thermal_state = str(mem_snap.get("thermal_state") or "unknown").strip().lower() if therm_ok else "unknown"
        max_zero_swap_ctx = (
            max(passed_physical_tiers)
            if (vm_ok and swapouts_delta == 0 and footprint_ok and passed_physical_tiers)
            else None
        )

    smoke_eval = evaluate_smoke_checks(smoke_responses)
    loop_eval = evaluate_batch_loop_rate(task_outputs)

    # Aggregate primary metrics
    tg_by_task = {tid: round(float(greedy_runs[tid]["tg_tok_s"]), 2) for tid in BENCH_TASKS}
    tg_vals = list(tg_by_task.values())
    tg_avg = round(statistics.mean(tg_vals), 2)
    tg_median = round(statistics.median(tg_vals), 2)
    tg_peak_task = max(tg_by_task, key=lambda k: tg_by_task[k])
    tg_peak = tg_by_task[tg_peak_task]
    ttfa_avg_s = round(statistics.mean(float(greedy_runs[tid]["ttfa_s"]) for tid in BENCH_TASKS), 4)
    unclosed_think_tasks = sum(1 for tid in BENCH_TASKS if greedy_runs[tid].get("unclosed_think"))

    metrics: dict[str, Any] = {
        "tg_avg_tok_s": tg_avg,
        "tg_median_tok_s": tg_median,
        "tg_peak_tok_s": tg_peak,
        "tg_peak_task": tg_peak_task,
        "tg_by_task": tg_by_task,
        "ttfa_avg_s": ttfa_avg_s,
        "unclosed_think_tasks": unclosed_think_tasks,
    }
    if ws_stage1_gib is not None:
        metrics["ws_stage1_gib"] = ws_stage1_gib

    for ctx_tok, cres in sorted(context_results.items()):
        k_tag = (
            _ctx_metric_tag(ctx_tok)
            if eff_spec_version == "3.0"
            else (f"{ctx_tok // 1024}k" if ctx_tok >= 1024 and ctx_tok % 1024 == 0 else str(ctx_tok))
        )
        metrics[f"pp_{k_tag}_tok_s"] = round(float(cres["pp_tok_s"]), 2)
        metrics[f"tg_{k_tag}_tok_s"] = round(float(cres["tg_tok_s"]), 2)
        metrics[f"ttft_{k_tag}_s"] = max(0.001, round(float(cres["ttft_s"]), 3))
        if isinstance(cres.get("effective_working_set_gib"), (int, float)) and float(cres["effective_working_set_gib"]) > 0:
            metrics[f"ws_{k_tag}_gib"] = round(float(cres["effective_working_set_gib"]), 4)
        if (
            cres.get("ttft_warm_ms") is not None
            and cres.get("warm_prompt_tokens") is not None
            and cres.get("warm_cached_tokens") is not None
        ):
            metrics[f"ttft_warm_{k_tag}_ms"] = round(float(cres["ttft_warm_ms"]), 2)
            metrics[f"warm_prompt_tokens_{k_tag}"] = int(cres["warm_prompt_tokens"])
            metrics[f"warm_cached_tokens_{k_tag}"] = int(cres["warm_cached_tokens"])

    if ttft_warm_reuse_ms is not None:
        metrics["ttft_warm_reuse_ms"] = ttft_warm_reuse_ms

    if concurrency_result is not None:
        if eff_conc == 4:
            metrics["tg_batch4_tok_s"] = concurrency_result["total_decode_tok_s"]
        else:
            metrics[f"tg_batch{eff_conc}_tok_s"] = concurrency_result["total_decode_tok_s"]

    if draft_accept_samples:
        metrics["draft_accept_tokens"] = round(statistics.mean(draft_accept_samples), 2)

    if vm_ok and isinstance(mem_snap.get("peak_wired_gb"), (int, float)):
        metrics["peak_wired_gb"] = round(max(float(mem_snap["peak_wired_gb"]), 0.01), 2)

    jsonl_bytes, evidence_sha256 = serialize_sanitized_jsonl(raw_events)
    eff_raw_jsonl = raw_jsonl_path or raw_jsonl

    evidence_tier = "lab-audited" if norm_mode == "full" else "standard"
    sampling_desc = (
        "temp=0.0 (greedy) + temp=0.7, top_p=0.95 verification"
        if norm_mode == "full"
        else "temp=0.0 (greedy)"
    )

    bench_env: dict[str, Any] = {
        "timing_source": "client_sse_usage",
        "sampling": sampling_desc,
        "tasks": list(BENCH_TASKS),
        "max_tokens": eff_max_tokens,
        "prompt_token_tolerance_pct": round(max_prompt_err_pct, 2),
        "cold_cache_violations": cold_cache_violations,
        "swapouts_delta": swapouts_delta,
        "thermal_state": thermal_state,
        "ngram_loop_rate": loop_eval["ngram_loop_rate"],
        "background_load": "idle",
        "evidence_sha256": evidence_sha256,
    }
    _persist_dual_caliber_ws_fields(
        metrics,
        bench_env,
        mem_snap,
        ram_gb=eff_ram,
        idle_base_wired_bytes=eff_idle_wired_bytes,
    )

    if not telemetry_valid:
        bench_env["telemetry_valid"] = False
        if mem_snap.get("errors"):
            bench_env["telemetry_errors"] = list(mem_snap["errors"])
    if not footprint_ok:
        bench_env["footprint_exceeded"] = True
        bench_env["max_footprint_gib"] = round(float(max_footprint_gib), 3)
        bench_env["peak_true_footprint_gib"] = stage_a_peak_fp_gib
    if eff_raw_jsonl:
        bench_env["evidence_ref"] = Path(eff_raw_jsonl).name

    fp_tag = f", footprint={footprint_fail_reason}" if (not footprint_ok and footprint_fail_reason) else ""
    quality_passed = bool(smoke_eval["passed"] and loop_eval["passed"] and telemetry_valid and footprint_ok)
    quality_summary = (
        f"{smoke_eval['passed_count']}/{smoke_eval['total']} deterministic smoke pass, "
        f"5-task loop rate {loop_eval['ngram_loop_rate']:.1f}%, "
        f"swapouts_delta={swapouts_delta}"
        + ("" if telemetry_valid else ", telemetry_valid=false")
        + fp_tag
    )

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    report: dict[str, Any] = {
        "bench_spec_version": eff_spec_version,
        "evidence_tier": evidence_tier,
        "category": "llm",
        "slug": eff_slug,
        "mode": norm_mode,
        "endpoint": v1_base,
        "remote_diagnostic": bool(is_remote_host),
        "model_id": model_id,
        "verified_date": today,
        "engine": engine,
        "quantization": quantization,
        "hf_repo": hf_repo,
        "hf_revision": hf_revision,
        "requires_sudo": requires_sudo,
        "launch_cmd": launch_cmd,
        "contributor": contributor,
        "auto_expanded_thinking": auto_expanded_thinking,
        "native_max_ctx": eff_native_max_ctx,
        "tested_server_ctx_limit": tested_server_ctx_limit,
        "tested_max_memory_mib": tested_max_memory_mib,
        "max_zero_swap_ctx": max_zero_swap_ctx,
        "passed_physical_tiers": sorted(passed_physical_tiers),
        "stopped_tier_telemetry": stopped_tier_telemetry,
        "requires_clean_restart_for_16k": requires_clean_restart_for_16k,
        "clean_restart_16k_performed": clean_restart_16k_performed,
        "max_ctx_probe": max_ctx_probe_info,
        "evidence_sha256": evidence_sha256,
        "hardware": {
            "chip": eff_chip,
            "ram_gb": eff_ram,
            "gpu_cores": eff_gpu_cores,
            "macos_version": hw.macos_version,
        },
        "bench_env": bench_env,
        "metrics": metrics,
        "quality_check": {
            "passed": quality_passed,
            "summary": quality_summary,
            "smoke": smoke_eval,
            "loop_audit": loop_eval,
        },
        "tasks_greedy": greedy_runs,
        "sampling_verification": sampling_verification,
        "context_curve": {str(k): v for k, v in sorted(context_results.items())},
        "turn2_warm_reuse": warm_reuse_detail,
        "concurrency": concurrency_result,
        "memory_thermal_sampler": mem_snap,
        "cooldown_events": cooldown_events,
    }
    if role_tag and role_tag.strip():
        report["role_tag"] = role_tag.strip()

    report = sanitize_telemetry_paths(report)

    eff_out = out_path or out
    stage_and_commit_bench_outputs(
        report,
        jsonl_bytes=jsonl_bytes if eff_raw_jsonl else None,
        raw_jsonl_path=Path(eff_raw_jsonl) if eff_raw_jsonl else None,
        out_path=Path(eff_out) if eff_out else None,
        emit_yaml_path=Path(eff_emit) if eff_emit else None,
        update_profile_path=Path(eff_update) if eff_update else None,
        repo_root=repo_root,
        spec_version=eff_spec_version,
        strict_yaml=strict_yaml,
    )

    return report
