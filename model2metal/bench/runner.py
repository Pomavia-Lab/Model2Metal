"""Streaming OpenAI-compatible v2 LLM/VLM benchmark runner with speculative first-chunk & ±2% token calibration."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

from ..hardware import detect_hardware
from ..registry import load_registry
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
    write_json_report,
)
from .sampler import WiredMemorySampler, maybe_cooldown_if_throttled, reset_pid_footprint_interval

DEFAULT_FULL_CTX_LIST: tuple[int, ...] = (1024, 4096, 16384, 32768, 65536)
DEFAULT_QUICK_CTX_LIST: tuple[int, ...] = (4096,)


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
        nonlocal t_start, t_first_non_empty, t_last_non_empty, first_chunk_text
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

    try:
        _do_request(include_usage=True)
    except urllib.error.HTTPError as exc:
        if exc.code == 400:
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

    # Split reasoning_tokens vs content_tokens
    inline_think_detected = False
    eff_reasoning_text = reasoning_text
    if not eff_reasoning_text and "<think>" in content_text and "</think>" in content_text:
        inline_think_detected = True
        s_idx = content_text.find("<think>") + len("<think>")
        e_idx = content_text.find("</think>", s_idx)
        if e_idx > s_idx:
            eff_reasoning_text = content_text[s_idx:e_idx]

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

    ttft_s = max(1e-6, t_first_non_empty - t_start)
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
        "thinking_detected": bool(reasoning_tokens > 0 or reasoning_text or inline_think_detected),
        "cached_tokens": int(cached_tokens),
        "cold_cache_ok": int(cached_tokens) < 64,
        "draft_accept_tokens": round(float(draft_accept_tokens), 3) if draft_accept_tokens is not None else None,
        "stream_non_empty_chunks": non_empty_chunks,
        "completion_token_source": completion_token_source,
        "prompt_token_source": prompt_token_source,
        "ttft_s": round(ttft_s, 4),
        "decode_window_s": round(max(0.0, decode_window_s), 4),
        "total_s": round(max(1e-6, t_end - t_start), 4),
        "pp_tok_s": round(pp_tok_s, 2),
        "tg_tok_s": round(tg_tok_s, 2),
        "t_start": t_start,
        "t_first_non_empty": t_first_non_empty,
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
    max_attempts: int = 12,
    timeout: float = 300.0,
    max_prompt_tokens: int | None = None,
) -> dict[str, Any]:
    """Binary/secant calibrate prompt slice to `target_tokens ± 2.0%` with fresh UUID nonces, then measure PP/TTFT/TG.

    When `max_prompt_tokens` is set (e.g. `native_max_ctx - 128` during boundary probing), calibration
    biases the aim point slightly below the ceiling and enforces `prompt_tokens <= max_prompt_tokens`
    so minor chars-per-token drift cannot overshoot into a spurious HTTP 400 context-overflow error.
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
    probe_prompt, _ = build_context_prompt_for_chars(body_chars)
    fast_tok = tokenizer.count_tokens(probe_prompt)
    if fast_tok is not None and fast_tok > 0:
        lo_c, hi_c = 32, corpus_limit
        lo_seen, hi_seen = False, False
        for _ in range(10):
            tokenize_probes += 1
            cand_prompt, _ = build_context_prompt_for_chars(body_chars)
            cnt = tokenizer.count_tokens(cand_prompt)
            if cnt is None or cnt <= 0:
                break
            under_cap = eff_max_prompt is None or cnt <= eff_max_prompt
            err_vs_target = abs(cnt - target_tokens) / target_tokens
            err_vs_aim = abs(cnt - aim_tokens) / max(1, aim_tokens)
            if under_cap and err_vs_target <= tolerance_ratio * 0.55 and err_vs_aim <= tolerance_ratio * 0.45:
                break
            if under_cap and cnt < aim_tokens:
                lo_c = max(lo_c, body_chars)
                lo_seen = True
            else:
                hi_c = min(hi_c, body_chars)
                hi_seen = True
            prop = int(round(body_chars * (aim_tokens / max(1, cnt))))
            if lo_seen and hi_seen and lo_c + 1 < hi_c:
                if lo_c < prop < hi_c:
                    body_chars = prop
                else:
                    body_chars = (lo_c + hi_c) // 2
            else:
                body_chars = max(32, min(corpus_limit, prop if prop != body_chars else body_chars + 64))

    # Step 2: Live server usage.prompt_tokens calibration + measurement
    lo_chars = 32
    hi_chars = corpus_limit
    has_lo = False
    has_hi = False
    probes_log: list[dict[str, Any]] = []
    cold_cache_violations = 0
    have_precalibrated = tokenize_probes > 0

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
        # Run full decode directly when pre-calibrated or on final fallback attempt; else fast 1-token prefill probe
        use_full_decode = have_precalibrated or (attempt == max_attempts)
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
            if eff_max_prompt is not None and exc.code == 400 and http_400_backoffs < 4 and attempt < max_attempts:
                http_400_backoffs += 1
                last_http_err = exc
                hi_chars = min(hi_chars, body_chars)
                has_hi = True
                have_precalibrated = False
                if has_lo and lo_chars + 1 < hi_chars:
                    body_chars = (lo_chars + hi_chars) // 2
                else:
                    body_chars = max(32, int(body_chars * 0.96))
                continue
            raise
        ptoks = int(res["prompt_tokens"])
        if not res["cold_cache_ok"]:
            cold_cache_violations += 1
        err_ratio = abs(ptoks - target_tokens) / target_tokens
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
            body_chars = best_probe_chars
            have_precalibrated = True
        else:
            if prop_next == body_chars:
                prop_next = body_chars + (128 if (under_cap and ptoks < aim_tokens) else -128)
            body_chars = max(32, min(corpus_limit, prop_next))

    if final_run is None:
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
    final_err_pct = round(abs(actual_ptoks - target_tokens) / target_tokens * 100.0, 3)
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
) -> dict[str, Any]:
    """Run the Model2Metal v2.0 standardized 5-task LLM/VLM benchmark (`quick` or `full`)."""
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

    v1_base, root_base = _split_api_urls(eff_url)
    if not allow_remote and not is_loopback_url(v1_base):
        raise ValueError(f"Non-loopback endpoint '{eff_url}' rejected when allow_remote=False.")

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

    target_contexts = parse_ctx_list(ctx_list, mode=norm_mode)
    eff_max_tokens = max(int(max_tokens), 2048) if thinking else int(max_tokens)
    auto_expanded_thinking = bool(thinking and int(max_tokens) < 2048)

    hw = detect_hardware()
    eff_chip = chip.strip() or hw.chip or "Apple M4"
    eff_ram = int(ram_gb) if int(ram_gb) > 0 else (hw.ram_gb if hw.ram_gb >= 8 else 16)
    eff_gpu_cores = gpu_cores if (gpu_cores and gpu_cores > 0) else hw.gpu_cores

    # Resolve native_max_ctx: explicit CLI/arg override -> meta.yaml -> 131072 fallback (when probing)
    eff_native_max_ctx: int | None = None
    if native_max_ctx is not None and not isinstance(native_max_ctx, bool) and int(native_max_ctx) >= 2048:
        eff_native_max_ctx = int(native_max_ctx)
    else:
        _, resolved_meta = _resolve_repo_model_meta(eff_slug, "llm", repo_root=repo_root)
        meta_nmc = resolved_meta.get("native_max_ctx")
        if isinstance(meta_nmc, int) and not isinstance(meta_nmc, bool) and meta_nmc >= 2048:
            eff_native_max_ctx = meta_nmc
        elif probe_max_ctx:
            eff_native_max_ctx = 131072

    raw_events: list[dict[str, Any]] = []
    cold_cache_violations = 0
    cooldown_events: list[dict[str, Any]] = []

    eff_target_pid = int(target_pid) if (target_pid is not None and int(target_pid) > 0) else None
    active_sampler = sampler if sampler is not None else WiredMemorySampler(pid=eff_target_pid, interval_s=0.25)

    with active_sampler:
        # === Phase 1: 5 Heterogeneous Tasks @ Greedy temp=0.0 ===
        greedy_runs: dict[str, dict[str, Any]] = {}
        task_outputs: list[str] = []
        draft_accept_samples: list[float] = []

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
            # Auto-expand max_tokens to 2048 when thinking tokens are detected on default budget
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
                draft_accept_samples.append(float(res["draft_accept_tokens"]))

            eval_text = res["content_text"].strip() or res["full_text"]
            task_outputs.append(eval_text)
            loop_chk = detect_ngram_loop(eval_text)
            greedy_runs[task_id] = {
                "task": task_id,
                "nonce": nonce,
                "tg_tok_s": res["tg_tok_s"],
                "pp_tok_s": res["pp_tok_s"],
                "ttft_s": res["ttft_s"],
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
            raw_events.append(
                {
                    "phase": "tasks_greedy",
                    "sampling": "temp=0.0",
                    **greedy_runs[task_id],
                }
            )

        if cooldown_on_throttle:
            cd = maybe_cooldown_if_throttled(max_wait_s=max_cooldown_s)
            if cd["waited_s"] > 0:
                cooldown_events.append({"after_phase": "tasks_greedy", **cd})

        # === Phase 2 (`full` only): Official Sampling Verification (`temp=0.7, top_p=0.95`) ===
        sampling_verification: dict[str, Any] | None = None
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
                task_outputs.append(s_res["content_text"].strip() or s_res["full_text"])
                raw_events.append(
                    {
                        "phase": "tasks_sampled",
                        "sampling": "temp=0.7,top_p=0.95",
                        "task": task_id,
                        "nonce": nonce,
                        "tg_tok_s": s_res["tg_tok_s"],
                        "ttft_s": s_res["ttft_s"],
                        "prompt_tokens": s_res["prompt_tokens"],
                        "completion_tokens": s_res["completion_tokens"],
                        "first_emit_tokens": s_res["first_emit_tokens"],
                        "reasoning_tokens": s_res["reasoning_tokens"],
                        "content_tokens": s_res["content_tokens"],
                        "cached_tokens": s_res["cached_tokens"],
                    }
                )
            greedy_mean = statistics.mean(r["tg_tok_s"] for r in greedy_runs.values())
            sampled_mean = statistics.mean(sampled_by_task.values())
            sampling_verification = {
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

        # === Phase 3: Adaptive ±2% Calibrated Context Tiers + 16K Turn-2 Warm Reuse ===
        context_results: dict[int, dict[str, Any]] = {}
        learned_cpt = 3.8
        max_prompt_err_pct = 0.0
        ttft_warm_reuse_ms: float | None = None
        warm_reuse_detail: dict[str, Any] | None = None
        ctx_decode_budget = min(eff_max_tokens, 256) if not auto_expanded_thinking else min(eff_max_tokens, 512)

        # Pick which tier hosts the immediate Turn-2 warm-cache reuse probe in `full` mode (prefer 16384)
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
            raw_events.append(
                {
                    "phase": "context_curve",
                    "nonce": cal["nonce"],
                    **context_results[ctx_target],
                }
            )

            # Immediate Turn-2 same-prefix warm-cache follow-up on 16K tier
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

        # === Phase 4 (`full` only): C=4 Concurrent Total Decode Throughput ===
        concurrency_result: dict[str, Any] | None = None
        eff_conc = max(1, int(concurrency))
        if norm_mode == "full" and eff_conc >= 2:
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

            concurrency_result = {
                "concurrency": eff_conc,
                "total_decode_tok_s": batch_tg_tok_s,
                "per_stream_tg_tok_s": [cr["tg_tok_s"] for cr in c_runs],
                "total_completion_tokens": sum(int(cr["completion_tokens"]) for cr in c_runs),
            }
            raw_events.append({"phase": "concurrency", **concurrency_result})

        # === Phase 5: 3/3 Deterministic Smoke + Batch N-Gram Repetition Loop Audit ===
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

    mem_snap = active_sampler.snapshot()
    smoke_eval = evaluate_smoke_checks(smoke_responses)
    loop_eval = evaluate_batch_loop_rate(task_outputs)

    # Aggregate primary v2.0 metrics
    tg_by_task = {tid: round(float(greedy_runs[tid]["tg_tok_s"]), 2) for tid in BENCH_TASKS}
    tg_vals = list(tg_by_task.values())
    tg_avg = round(statistics.mean(tg_vals), 2)
    tg_median = round(statistics.median(tg_vals), 2)
    tg_peak_task = max(tg_by_task, key=lambda k: tg_by_task[k])
    tg_peak = tg_by_task[tg_peak_task]

    metrics: dict[str, Any] = {
        "tg_avg_tok_s": tg_avg,
        "tg_median_tok_s": tg_median,
        "tg_peak_tok_s": tg_peak,
        "tg_peak_task": tg_peak_task,
        "tg_by_task": tg_by_task,
    }

    for ctx_tok, cres in sorted(context_results.items()):
        k_tag = f"{ctx_tok // 1024}k" if ctx_tok >= 1024 and ctx_tok % 1024 == 0 else str(ctx_tok)
        metrics[f"pp_{k_tag}_tok_s"] = round(float(cres["pp_tok_s"]), 2)
        metrics[f"tg_{k_tag}_tok_s"] = round(float(cres["tg_tok_s"]), 2)
        metrics[f"ttft_{k_tag}_s"] = round(float(cres["ttft_s"]), 3)

    if ttft_warm_reuse_ms is not None:
        metrics["ttft_warm_reuse_ms"] = ttft_warm_reuse_ms

    if concurrency_result is not None:
        if eff_conc == 4:
            metrics["tg_batch4_tok_s"] = concurrency_result["total_decode_tok_s"]
        else:
            metrics[f"tg_batch{eff_conc}_tok_s"] = concurrency_result["total_decode_tok_s"]

    if draft_accept_samples:
        metrics["draft_accept_tokens"] = round(statistics.mean(draft_accept_samples), 2)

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

    if vm_ok:
        peak_wired = round(max(float(mem_snap["peak_wired_gb"]), 0.01), 2)
        metrics["peak_wired_gb"] = peak_wired
        swapouts_delta: int | None = int(mem_snap["swapouts_delta"])
    else:
        swapouts_delta = None

    thermal_state = raw_therm if therm_ok else "unknown"
    stage_a_peak_fp_gib = mem_snap.get("peak_true_footprint_gib")
    footprint_ok = True
    footprint_fail_reason = ""
    if max_footprint_gib is not None and float(max_footprint_gib) > 0:
        # Fail-Closed: enforcing --max-footprint-gib requires a real target engine PID & valid rusage reading.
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

    # === Stage B (Optional, Strictly Isolated): Post-Certification Max-Context OOM Probe ===
    max_ctx_probe_info: dict[str, Any] | None = None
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
                    else WiredMemorySampler(pid=eff_target_pid, interval_s=0.25)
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

                # Tier passed cleanly — merge into certified context_results & metrics without polluting Stage A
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
                k_tag = f"{tier_ctx // 1024}k" if tier_ctx >= 1024 and tier_ctx % 1024 == 0 else str(tier_ctx)
                metrics[f"pp_{k_tag}_tok_s"] = round(float(p_run["pp_tok_s"]), 2)
                metrics[f"tg_{k_tag}_tok_s"] = round(float(p_run["tg_tok_s"]), 2)
                metrics[f"ttft_{k_tag}_s"] = round(float(p_run["ttft_s"]), 3)
                if isinstance(p_snap.get("peak_wired_gb"), (int, float)):
                    metrics["peak_wired_gb"] = round(
                        max(float(metrics.get("peak_wired_gb") or 0.0), float(p_snap["peak_wired_gb"])),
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
                raw_events.append(
                    {
                        "phase": "max_ctx_probe",
                        "nonce": p_cal["nonce"],
                        **context_results[tier_ctx],
                    }
                )

    jsonl_bytes, evidence_sha256 = serialize_sanitized_jsonl(raw_events)
    eff_raw_jsonl = raw_jsonl_path or raw_jsonl
    if eff_raw_jsonl:
        raw_p = Path(eff_raw_jsonl)
        raw_p.parent.mkdir(parents=True, exist_ok=True)
        raw_p.write_bytes(jsonl_bytes)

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
        "bench_spec_version": "2.0",
        "evidence_tier": evidence_tier,
        "category": "llm",
        "slug": eff_slug,
        "mode": norm_mode,
        "endpoint": v1_base,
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
        "max_zero_swap_ctx": max_zero_swap_ctx,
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
    report = sanitize_telemetry_paths(report)

    eff_out = out_path or out
    if eff_out:
        write_json_report(report, Path(eff_out))

    eff_emit = emit_yaml_path or emit_yaml
    if eff_emit:
        emitted = emit_candidate_profile_yaml(report, Path(eff_emit), repo_root=repo_root, write=True)
        report["emitted_profile_id"] = emitted.get("profile_id")

    eff_update = update_profile_path or update_profile
    if eff_update:
        updated = apply_report_to_profile_yaml(report, Path(eff_update), in_place=True)
        report["updated_profile_id"] = updated.get("profile_id")

    return report
