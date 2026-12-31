"""Deterministic v3.0 benchmark runner, media runner, report & atomic commit tests (B-04, B-07, B-11, B-14, B-17, B-24)."""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any
import zlib

import pytest
import yaml

import model2metal.bench as m2m_bench
from model2metal.bench import (
    WiredMemorySampler,
    apply_report_to_profile_yaml,
    atomic_commit_file_batch,
    capture_idle_base_wired_bytes,
    emit_candidate_profile_yaml,
    recover_interrupted_commits,
    register_bench_subparser,
    run_llm_benchmark,
    run_media_benchmark,
    stage_and_commit_bench_outputs,
)
from model2metal.bench.runner import _ServerTokenizer, calibrate_and_measure_context_tier, stream_chat_completion
from model2metal.certify import certify_profile
from model2metal.schema import (
    _ctx_metric_tag,
    compute_usable_context,
    is_valid_v3_warm_reuse_evidence,
    validate_profile,
)
from model2metal.verify import _opener

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Strict v3.0 Mock OpenAI SSE Server (enforces prompt_tokens + max_tokens <= server_ctx_limit)
# ---------------------------------------------------------------------------


class _StrictV3MockState:
    def __init__(
        self,
        *,
        server_ctx_limit: int | None = None,
        chars_per_token: float = 3.0,
        enable_tokenize: bool = True,
        tokenize_first_hit_override: int | None = None,
        turn2_extra_template_tokens: int = 0,
        turn2_cache_hit_ratio_by_tier: dict[int, float] | None = None,
        force_unclosed_inline_think: bool = False,
        force_closed_inline_think: bool = False,
        prefill_delay_s: float = 0.002,
        warm_prefill_delay_s: float = 0.001,
        chunk_delay_s: float = 0.001,
        first_emit_tokens: int = 4,
        tokens_per_chunk: int = 4,
        crash_above_prompt_tokens: int | None = None,
    ):
        self.server_ctx_limit = server_ctx_limit
        self.chars_per_token = chars_per_token
        self.enable_tokenize = enable_tokenize
        self.tokenize_first_hit_override = tokenize_first_hit_override
        self.turn2_extra_template_tokens = turn2_extra_template_tokens
        self.turn2_cache_hit_ratio_by_tier = dict(turn2_cache_hit_ratio_by_tier or {})
        self.force_unclosed_inline_think = force_unclosed_inline_think
        self.force_closed_inline_think = force_closed_inline_think
        self.prefill_delay_s = prefill_delay_s
        self.warm_prefill_delay_s = warm_prefill_delay_s
        self.chunk_delay_s = chunk_delay_s
        self.first_emit_tokens = first_emit_tokens
        self.tokens_per_chunk = tokens_per_chunk
        self.crash_above_prompt_tokens = crash_above_prompt_tokens

        self.lock = threading.Lock()
        self.seen_prefixes: set[str] = set()
        self.requests_log: list[dict[str, Any]] = []
        self.http_400_count = 0
        self.tokenize_calls = 0

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(1, int(round(len(text) / self.chars_per_token)))


def _make_strict_v3_server(state: _StrictV3MockState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": "qwen4-35b-a3b-v3-mock", "object": "model"}]},
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body_raw = self.rfile.read(length) if length > 0 else b"{}"
            req_data = json.loads(body_raw.decode("utf-8"))
            path = self.path.rstrip("/")

            if path in ("/tokenize", "/v1/tokenize"):
                if not state.enable_tokenize:
                    self._send_json(404, {"error": "tokenize disabled"})
                    return
                txt = str(req_data.get("content") or req_data.get("prompt") or "")
                with state.lock:
                    state.tokenize_calls += 1
                    call_n = state.tokenize_calls
                if call_n == 1 and state.tokenize_first_hit_override is not None:
                    n = int(state.tokenize_first_hit_override)
                else:
                    n = state.count_tokens(txt)
                self._send_json(200, {"tokens": list(range(n))})
                return

            if path in ("/v1/chat/completions", "/chat/completions"):
                messages = req_data.get("messages") or []
                max_toks = int(req_data.get("max_tokens") or 128)
                is_multi_turn = len(messages) >= 3

                full_prompt = "\n".join(str(m.get("content") or "") for m in messages)
                prompt_tokens = state.count_tokens(full_prompt)
                if is_multi_turn and state.turn2_extra_template_tokens > 0:
                    prompt_tokens += int(state.turn2_extra_template_tokens)

                if state.crash_above_prompt_tokens is not None and prompt_tokens > state.crash_above_prompt_tokens:
                    self.send_response(500)
                    self.end_headers()
                    return

                # Strict server check: prompt_tokens + max_tokens <= server_ctx_limit
                if state.server_ctx_limit is not None and (prompt_tokens + max_toks) > state.server_ctx_limit:
                    with state.lock:
                        state.http_400_count += 1
                        state.requests_log.append(
                            {
                                "prompt_tokens": prompt_tokens,
                                "max_tokens": max_toks,
                                "is_multi_turn": is_multi_turn,
                                "status": 400,
                            }
                        )
                    self._send_json(
                        400,
                        {
                            "error": (
                                f"context_window_overflow: prompt_tokens ({prompt_tokens}) + "
                                f"max_tokens ({max_toks}) > server_ctx_limit ({state.server_ctx_limit})"
                            )
                        },
                    )
                    return

                first_msg_prefix = str((messages[0].get("content") if messages else "") or "")[:512]
                with state.lock:
                    prefix_hit = first_msg_prefix in state.seen_prefixes and len(first_msg_prefix) >= 64
                    state.seen_prefixes.add(first_msg_prefix)
                    state.requests_log.append(
                        {
                            "prompt_tokens": prompt_tokens,
                            "max_tokens": max_toks,
                            "is_multi_turn": is_multi_turn,
                            "prefix_hit": prefix_hit,
                            "status": 200,
                        }
                    )

                if is_multi_turn and prefix_hit:
                    # Check if a specific tier has an overridden cache hit ratio (e.g. 0.0 eviction at 128K)
                    hit_ratio: float | None = None
                    for tier_k, ratio_v in state.turn2_cache_hit_ratio_by_tier.items():
                        if abs(prompt_tokens - tier_k) <= max(2048, int(tier_k * 0.15)):
                            hit_ratio = float(ratio_v)
                            break
                    if hit_ratio is not None:
                        cached_toks = int(round(prompt_tokens * hit_ratio))
                    else:
                        cached_toks = max(0, prompt_tokens - 64)
                else:
                    cached_toks = 0

                user_last = str((messages[-1].get("content") if messages else "") or "")
                is_smoke = False
                if "137 * 249 + 83" in user_last:
                    target_reply = "34196"
                    is_smoke = True
                elif "def fib(" in user_last:
                    target_reply = "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
                    is_smoke = True
                elif "Alice was 6" in user_last:
                    target_reply = "Her brother is 18 years old."
                    is_smoke = True
                else:
                    words = [
                        f"token_{i}_metal_tile_{(i * 11) % 89}_bw_{(i * 19) % 73}"
                        for i in range(1, 64)
                    ]
                    target_reply = " ".join(words)

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def _emit_sse(obj: dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                _emit_sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
                time.sleep(state.warm_prefill_delay_s if (is_multi_turn and prefix_hit) else state.prefill_delay_s)

                if not is_smoke and state.force_unclosed_inline_think and max_toks > 1:
                    _emit_sse({"choices": [{"index": 0, "delta": {"content": "<think>step one reasoning "}}]})
                    time.sleep(state.chunk_delay_s)
                    _emit_sse({"choices": [{"index": 0, "delta": {"content": "still thinking without closing tag"}}]})
                    actual_comp = 24
                    reasoning_toks = 24
                elif not is_smoke and state.force_closed_inline_think and max_toks > 1:
                    _emit_sse({"choices": [{"index": 0, "delta": {"content": "<think>thinking step</think>"}}]})
                    time.sleep(state.chunk_delay_s * 4)
                    _emit_sse({"choices": [{"index": 0, "delta": {"content": "Visible final answer here."}}]})
                    actual_comp = 24
                    reasoning_toks = 12
                elif max_toks == 1:
                    _emit_sse({"choices": [{"index": 0, "delta": {"content": "ok"}}]})
                    actual_comp = 1
                    reasoning_toks = 0
                elif is_smoke:
                    _emit_sse({"choices": [{"index": 0, "delta": {"content": target_reply}}]})
                    actual_comp = max(2, state.count_tokens(target_reply))
                    reasoning_toks = 0
                else:
                    desired_comp = min(max_toks, 28)
                    first_n = min(state.first_emit_tokens, max(1, desired_comp - 4))
                    rem = max(0, desired_comp - first_n)
                    pieces: list[str] = []
                    p0 = f"ans0_u{(prompt_tokens * 7) % 97}_" + ("a" * max(1, int(first_n * state.chars_per_token) - 10))
                    pieces.append(p0)
                    _emit_sse({"choices": [{"index": 0, "delta": {"content": p0}}]})
                    step_idx = 1
                    while rem > 0:
                        step_n = min(state.tokens_per_chunk, rem)
                        time.sleep(state.chunk_delay_s)
                        seg = f" s{step_idx}v{(step_idx * 13) % 83}" + ("z" * max(1, int(step_n * state.chars_per_token) - 6))
                        pieces.append(seg)
                        _emit_sse({"choices": [{"index": 0, "delta": {"content": seg}}]})
                        rem -= step_n
                        step_idx += 1
                    actual_comp = max(desired_comp, state.count_tokens("".join(pieces)))
                    reasoning_toks = 0

                include_usage = bool((req_data.get("stream_options") or {}).get("include_usage", False))
                if include_usage:
                    _emit_sse(
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": actual_comp,
                                "total_tokens": prompt_tokens + actual_comp,
                                "prompt_tokens_details": {"cached_tokens": cached_toks},
                                "completion_tokens_details": {"reasoning_tokens": reasoning_toks},
                            },
                        }
                    )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            self._send_json(404, {"error": "unknown endpoint"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}/v1"


def _make_mock_sampler(
    *,
    wired_gb: float = 14.0,
    idle_wired_gb: float = 4.0,
    footprint_gib: float = 10.5,
    swapouts_start: int = 0,
    swapouts_end: int = 0,
    ram_gb: int = 24,
    pid: int = 8080,
) -> WiredMemorySampler:
    gib = 1024 ** 3
    sw_iter = iter([swapouts_start, swapouts_start, swapouts_end, swapouts_end])

    def _vm() -> dict[str, Any]:
        sw = next(sw_iter, swapouts_end)
        return {
            "valid": True,
            "page_size": 16384,
            "wired_bytes": int(round(wired_gb * 1e9)),
            "wired_gb": wired_gb,
            "swapouts": sw,
            "pageouts": 0,
            "compressed_bytes": 128 * 1024 * 1024,
        }

    return WiredMemorySampler(
        pid=pid,
        interval_s=0.05,
        vm_stat_fn=_vm,
        rss_fn=lambda _p: 1.5,
        therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
        rusage_fn=lambda p: {
            "valid": True,
            "pid": p,
            "ri_phys_footprint": int(footprint_gib * gib),
            "ri_interval_max_phys_footprint": int(footprint_gib * gib),
            "ri_lifetime_max_phys_footprint": int(footprint_gib * gib),
            "ri_diskio_bytesread": 32 * 1024 * 1024,
        },
        tree_pids_fn=lambda r: [r],
        reset_interval_fn=lambda _p: True,
        idle_base_wired_bytes=int(round(idle_wired_gb * 1e9)),
        ram_gb=ram_gb,
    )


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. CLI Flags, Exports, Version Dispatch & Loopback Guard
# ---------------------------------------------------------------------------


def test_v3_cli_flags_exports_version_dispatch_and_loopback_guard(tmp_path: Path) -> None:
    for sym in (
        "atomic_commit_file_batch",
        "recover_interrupted_commits",
        "capture_idle_base_wired_bytes",
        "stage_and_commit_bench_outputs",
    ):
        assert hasattr(m2m_bench, sym), f"Missing export {sym}"

    ap = argparse.ArgumentParser(prog="m2m")
    sub = ap.add_subparsers(dest="cmd", required=True)
    register_bench_subparser(sub)

    ns = ap.parse_args(
        [
            "bench",
            "llm",
            "--slug",
            "qwen4-35b-a3b",
            "--mode",
            "full",
            "--spec-version",
            "3.0",
            "--server-ctx-limit",
            "32768",
            "--idle-base-wired-bytes",
            "4500000000",
            "--allow-remote-diagnostic",
            "--role-tag",
            "daily-best",
        ]
    )
    assert ns.spec_version == "3.0"
    assert ns.server_ctx_limit == 32768
    assert ns.idle_base_wired_bytes == 4_500_000_000
    assert ns.allow_remote_diagnostic is True
    assert ns.role_tag == "daily-best"

    # Explicit spec_version="3.0" rejects legacy probe_max_ctx=True or 1024 in ctx_list
    with pytest.raises(ValueError, match="probe_max_ctx"):
        run_llm_benchmark(url="http://127.0.0.1:1/v1", slug="qwen4-35b-a3b", spec_version="3.0", probe_max_ctx=True)
    with pytest.raises(ValueError, match="1024"):
        run_llm_benchmark(
            url="http://127.0.0.1:1/v1",
            slug="qwen4-35b-a3b",
            spec_version="3.0",
            ctx_list="1024,4096",
        )

    # Loopback guard: non-loopback rejected immediately on v3.0 full (and on formal YAML even with allow_remote_diagnostic)
    with pytest.raises(ValueError, match="loopback"):
        run_llm_benchmark(
            url="http://192.168.1.42:8000/v1",
            slug="qwen4-35b-a3b",
            mode="full",
            spec_version="3.0",
        )
    with pytest.raises(ValueError, match="non-loopback"):
        run_llm_benchmark(
            url="http://192.168.1.42:8000/v1",
            slug="qwen4-35b-a3b",
            mode="full",
            spec_version="3.0",
            allow_remote_diagnostic=True,
            emit_yaml_path=tmp_path / "remote.yaml",
        )

    # capture_idle_base_wired_bytes extracts exact bytes and returns None on invalid vm_stat
    assert capture_idle_base_wired_bytes(
        vm_stat_fn=lambda: {"valid": True, "wired_bytes": 4_200_000_000, "wired_gb": 4.2, "swapouts": 0}
    ) == 4_200_000_000
    assert capture_idle_base_wired_bytes(vm_stat_fn=lambda: {"valid": False, "error": "err"}) is None


# ---------------------------------------------------------------------------
# 2. Stage 1 TTFA, Unclosed <think>, & Unconditional Dual-Caliber WS Persistence
# ---------------------------------------------------------------------------


def test_stage1_ttfa_unclosed_think_and_unconditional_ws_persistence() -> None:
    # Case A: Unclosed <think> -> ttfa_s == total_s, metrics["unclosed_think_tasks"] == 5,
    # AND dual-caliber working set is unconditionally persisted even when footprint gate fails!
    st_unclosed = _StrictV3MockState(force_unclosed_inline_think=True, chunk_delay_s=0.005)
    srv, url = _make_strict_v3_server(st_unclosed)
    try:
        rep = run_llm_benchmark(
            url=url,
            slug="qwen4-35b-a3b",
            mode="quick",
            max_tokens=64,
            chip="Apple M4",
            ram_gb=24,
            max_footprint_gib=8.0,  # deliberately below 10.5 GiB to verify persistence on FAIL!
            sampler=_make_mock_sampler(wired_gb=14.0, idle_wired_gb=4.0, footprint_gib=10.5, ram_gb=24),
            cooldown_on_throttle=False,
        )
        assert rep["bench_spec_version"] == "3.0"
        assert rep["quality_check"]["passed"] is False
        assert rep["metrics"]["unclosed_think_tasks"] == 5
        assert rep["metrics"]["ttfa_avg_s"] > 0
        for tid, row in rep["tasks_greedy"].items():
            assert row["unclosed_think"] is True, tid
            assert row["ttfa_s"] >= row["ttft_s"]
        # Unconditional dual-caliber working set persistence on FAIL
        for k in (
            "effective_working_set_gib",
            "peak_true_footprint_gib",
            "idle_base_wired_gb",
            "idle_base_wired_bytes",
            "net_delta_wired_gib",
            "compressor_delta_mb",
        ):
            assert rep["metrics"].get(k) is not None, f"metrics missing {k}"
            assert rep["bench_env"].get(k) is not None, f"bench_env missing {k}"
    finally:
        srv.shutdown()
        srv.server_close()

    # Case B: Closed inline <think>...</think>Answer -> ttfa_s > ttft_s, unclosed_think_tasks == 0
    st_closed = _StrictV3MockState(force_closed_inline_think=True, chunk_delay_s=0.005)
    srv2, url2 = _make_strict_v3_server(st_closed)
    try:
        rep2 = run_llm_benchmark(
            url=url2,
            slug="qwen4-35b-a3b",
            mode="quick",
            max_tokens=64,
            chip="Apple M4",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=14.0, idle_wired_gb=4.0, footprint_gib=10.5, ram_gb=24),
            cooldown_on_throttle=False,
        )
        assert rep2["metrics"]["unclosed_think_tasks"] == 0
        assert rep2["metrics"]["ttfa_avg_s"] > rep2["tasks_greedy"]["code_py"]["ttft_s"]
    finally:
        srv2.shutdown()
        srv2.server_close()


# ---------------------------------------------------------------------------
# 3. B-11: Strict Full-Window Turn-1 + Turn-2 Zero-Overflow & Recalibration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ceiling_ctx", [4096, 16384, 32768, 32800, 65536])
def test_b11_strict_full_window_zero_overflow_across_ceilings(ceiling_ctx: int) -> None:
    """Strict server enforcing prompt_tokens + max_tokens <= server_ctx_limit achieves 0 HTTP 400 on Turn-1 + Turn-2."""
    state = _StrictV3MockState(
        server_ctx_limit=ceiling_ctx,
        chars_per_token=3.0,
        enable_tokenize=True,
        prefill_delay_s=0.001,
        warm_prefill_delay_s=0.001,
        chunk_delay_s=0.001,
    )
    srv, url = _make_strict_v3_server(state)
    try:
        rep = run_llm_benchmark(
            url=url,
            slug="qwen4-35b-a3b",
            mode="full",
            max_tokens=64,
            server_ctx_limit=ceiling_ctx,
            launch_cmd=f"llama-server -m model.gguf -c {ceiling_ctx}",
            engine="llama.cpp b14000",
            quantization="GGUF Q4_K_M",
            chip="Apple M4",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=13.5, idle_wired_gb=4.0, footprint_gib=9.5, ram_gb=24),
            cooldown_on_throttle=False,
        )
        assert state.http_400_count == 0, f"Unexpected HTTP 400 overflow at -c {ceiling_ctx}: {state.requests_log}"
        assert rep["bench_spec_version"] == "3.0"
        assert rep["tested_server_ctx_limit"] == ceiling_ctx
        assert rep["bench_env"]["swapouts_delta"] == 0
        assert rep["bench_env"]["prompt_token_tolerance_pct"] <= 2.0

        expected_top = 32768 if ceiling_ctx == 32800 else ceiling_ctx
        assert rep["max_zero_swap_ctx"] == expected_top
        top_entry = rep["context_curve"][str(expected_top)]
        assert top_entry["nominal_target_tokens"] == expected_top
        assert top_entry["effective_prompt_target"] <= expected_top
        assert top_entry["within_tolerance"] is True
        assert top_entry["error_pct"] <= 2.0
        assert top_entry["ttft_warm_ms"] > 0
        assert top_entry["warm_prompt_tokens"] > 0
        assert top_entry["warm_cached_tokens"] > 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_b11_precal_32768_upper_bound_no_tokenize_and_super_long_template_lower_bound() -> None:
    """Verify: (1) cnt=32768 at -c 32768 is intercepted before Turn-1 full decode; (2) no-/tokenize probe backoff;
    (3) Turn-2 super-long template triggers -64 recalibration; (4) extreme template hits hard lower bound -> overflow."""
    # Case 1: /tokenize first returns exact 32768 (+1.19% of 32384, 0 remaining room) -> MUST shorten before Turn-1!
    st_32k = _StrictV3MockState(
        server_ctx_limit=32768,
        chars_per_token=3.0,
        enable_tokenize=True,
        tokenize_first_hit_override=32768,
    )
    srv1, url1 = _make_strict_v3_server(st_32k)
    try:
        client = _opener(url1)
        tok = _ServerTokenizer(url1, url1[:-3], "qwen4-35b-a3b-v3-mock", client, 10.0)
        cal = calibrate_and_measure_context_tier(
            target_tokens=32384,
            v1_base=url1,
            client=client,
            tokenizer=tok,
            model_id="qwen4-35b-a3b-v3-mock",
            decode_max_tokens=160,
            max_prompt_tokens=32768 - 160 - 56,  # 32552
        )
        assert st_32k.http_400_count == 0
        assert cal["within_tolerance"] is True
        assert cal["prompt_tokens"] <= 32552
        assert cal["prompt_tokens"] + 160 <= 32768
    finally:
        srv1.shutdown()
        srv1.server_close()

    # Case 2: No /tokenize endpoint (enable_tokenize=False) at -c 32768 -> 1-token probe converges with zero full-decode 400
    st_notok = _StrictV3MockState(server_ctx_limit=32768, chars_per_token=2.4, enable_tokenize=False)
    srv2, url2 = _make_strict_v3_server(st_notok)
    try:
        rep2 = run_llm_benchmark(
            url=url2,
            slug="qwen4-35b-a3b",
            mode="full",
            ctx_list="32768",
            max_tokens=64,
            server_ctx_limit=32768,
            chip="Apple M4",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=13.5, idle_wired_gb=4.0, footprint_gib=9.5, ram_gb=24),
            cooldown_on_throttle=False,
        )
        assert rep2["max_zero_swap_ctx"] == 32768
        assert rep2["context_curve"]["32768"]["prompt_tokens"] + 160 <= 32768
        assert rep2["context_curve"]["32768"]["ttft_warm_ms"] > 0
    finally:
        srv2.shutdown()
        srv2.server_close()

    # Case 3: Super-long Turn-2 template (+96 tokens over 48-tok cushion) -> triggers Turn-2 HTTP 400 -> -64 recalibration succeeds!
    st_long_tpl = _StrictV3MockState(
        server_ctx_limit=4096,
        chars_per_token=3.0,
        enable_tokenize=True,
        turn2_extra_template_tokens=96,
    )
    srv3, url3 = _make_strict_v3_server(st_long_tpl)
    try:
        rep3 = run_llm_benchmark(
            url=url3,
            slug="qwen4-35b-a3b",
            mode="full",
            ctx_list="4096",
            max_tokens=48,
            server_ctx_limit=4096,
            chip="Apple M4",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=12.0, idle_wired_gb=4.0, footprint_gib=8.0, ram_gb=24),
            cooldown_on_throttle=False,
        )
        assert rep3["max_zero_swap_ctx"] == 4096
        c4k = rep3["context_curve"]["4096"]
        assert c4k["initial_effective_prompt_target"] == 3968
        assert c4k["effective_prompt_target"] < c4k["initial_effective_prompt_target"]
        assert c4k["effective_prompt_target"] >= 4096 - 128 - 128  # >= 3840 hard lower bound
        assert any("turn2_http400_overflow" in r for r in c4k["recalibration_reasons"])
        assert c4k["within_tolerance"] is True
        assert c4k["error_pct"] <= 2.0
    finally:
        srv3.shutdown()
        srv3.server_close()

    # Case 4: Extreme Turn-2 template (+450 tokens) breaches hard lower bound -> stops with context_window_overflow!
    st_extreme = _StrictV3MockState(
        server_ctx_limit=4096,
        chars_per_token=3.0,
        enable_tokenize=True,
        turn2_extra_template_tokens=450,
    )
    srv4, url4 = _make_strict_v3_server(st_extreme)
    try:
        rep4 = run_llm_benchmark(
            url=url4,
            slug="qwen4-35b-a3b",
            mode="full",
            ctx_list="4096",
            max_tokens=48,
            server_ctx_limit=4096,
            chip="Apple M4",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=12.0, idle_wired_gb=4.0, footprint_gib=8.0, ram_gb=24),
            cooldown_on_throttle=False,
        )
        assert rep4["max_zero_swap_ctx"] is None
        assert "4096" in rep4["stopped_tier_telemetry"]
        assert rep4["stopped_tier_telemetry"]["4096"]["stop_reason"] == "context_window_overflow"
    finally:
        srv4.shutdown()
        srv4.server_close()


# ---------------------------------------------------------------------------
# 4. B-04: Adaptive Ladder (<16K, [16K,32K), 32K Timeout->16K, Quality Cap 24576->16K) & _ctx_metric_tag
# ---------------------------------------------------------------------------


def test_b04_adaptive_ladder_all_four_branches_and_non_1024_metric_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Branch A: -c 8192 -> stops at diagnostic 8192, NEVER jumps to 32768, rejected by v3.0 formal YAML
    st_8k = _StrictV3MockState(server_ctx_limit=8192)
    srv_8k, url_8k = _make_strict_v3_server(st_8k)
    try:
        rep_8k = run_llm_benchmark(
            url=url_8k,
            slug="qwen4-35b-a3b",
            mode="full",
            max_tokens=48,
            server_ctx_limit=8192,
            launch_cmd="llama-server -m model.gguf -c 8192",
            engine="llama.cpp b14000",
            quantization="GGUF Q4_K_M",
            chip="Apple M6",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=13.0, idle_wired_gb=4.0, footprint_gib=9.0, ram_gb=24),
            cooldown_on_throttle=False,
        )
        assert set(rep_8k["passed_physical_tiers"]) == {4096, 8192}
        assert "32768" not in rep_8k["context_curve"]
        assert "32768" not in rep_8k["stopped_tier_telemetry"]
        assert rep_8k["max_zero_swap_ctx"] == 8192
        with pytest.raises(ValueError, match="Formal commit rejected|max_zero_swap_ctx"):
            emit_candidate_profile_yaml(rep_8k, tmp_path / "m6-8k.yaml", strict=True, write=False)
    finally:
        srv_8k.shutdown()
        srv_8k.server_close()

    # Branch B: -c 16384 -> directly measures 16K + independent 16K Turn-2, NEVER probes 32K -> L1_constrained_16k
    st_16k = _StrictV3MockState(server_ctx_limit=16384)
    srv_16k, url_16k = _make_strict_v3_server(st_16k)
    try:
        out_yaml_16k = tmp_path / "m6-24g-16k.yaml"
        rep_16k = run_llm_benchmark(
            url=url_16k,
            slug="qwen4-35b-a3b",
            mode="full",
            max_tokens=48,
            server_ctx_limit=16384,
            launch_cmd="llama-server -m model.gguf -c 16384",
            engine="llama.cpp b14000",
            quantization="GGUF Q4_K_M",
            chip="Apple M6",
            ram_gb=24,
            emit_yaml_path=out_yaml_16k,
            sampler=_make_mock_sampler(wired_gb=14.0, idle_wired_gb=4.0, footprint_gib=10.0, ram_gb=24),
            cooldown_on_throttle=False,
        )
        assert rep_16k["passed_physical_tiers"] == [4096, 16384]
        assert "32768" not in rep_16k["context_curve"]
        assert rep_16k["metrics"]["ttft_warm_16k_ms"] > 0
        assert rep_16k["metrics"]["warm_cached_tokens_16k"] > 0
        assert rep_16k["metrics"]["warm_prompt_tokens_16k"] > 0
        doc_16k = yaml.safe_load(out_yaml_16k.read_text(encoding="utf-8"))
        assert doc_16k["usable_ctx"] == 16384
        assert doc_16k["ctx_tier"] == "L1_constrained_16k"
        assert doc_16k["recommended"] is False
        assert doc_16k["tier_recommended"] is False
    finally:
        srv_16k.shutdown()
        srv_16k.server_close()

    # Branch C: 32K slow interactive wall (ttft_32k = 65s > 60s, swapouts=0) -> in-process fallback to 16K + 16K Turn-2
    st_32k_slow = _StrictV3MockState(server_ctx_limit=32768)
    srv_32s, url_32s = _make_strict_v3_server(st_32k_slow)
    orig_stream = m2m_bench.runner.stream_chat_completion

    def _slow_32k_stream(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_stream(*args, **kwargs)
        msgs = kwargs.get("messages") or []
        if len(msgs) == 1 and int(res["prompt_tokens"]) >= 28000:
            res = dict(res, ttft_s=65.0)
        return res

    monkeypatch.setattr(m2m_bench.runner, "stream_chat_completion", _slow_32k_stream)
    try:
        rep_fb = run_llm_benchmark(
            url=url_32s,
            slug="qwen4-35b-a3b",
            mode="full",
            max_tokens=48,
            server_ctx_limit=32768,
            launch_cmd="llama-server -m model.gguf -c 32768",
            engine="llama.cpp b14000",
            quantization="GGUF Q4_K_M",
            chip="Apple M6",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=14.0, idle_wired_gb=4.0, footprint_gib=10.0, ram_gb=24),
            cooldown_on_throttle=False,
        )
        assert sorted(rep_fb["passed_physical_tiers"]) == [4096, 16384, 32768]
        assert rep_fb["requires_clean_restart_for_16k"] is False
        assert rep_fb["metrics"]["ttft_warm_16k_ms"] > 0
        doc_fb = emit_candidate_profile_yaml(rep_fb, tmp_path / "m6-fb16k.yaml", write=False)
        assert doc_fb["usable_ctx"] == 16384
        assert doc_fb["ctx_tier"] == "L1_constrained_16k"
        assert doc_fb["recommended"] is False
        assert doc_fb["tier_recommended"] is False
    finally:
        monkeypatch.setattr(m2m_bench.runner, "stream_chat_completion", orig_stream)
        srv_32s.shutdown()
        srv_32s.server_close()

    # Branch D: quality_ctx_cap = 24576 in [16384, 32768) while server passes 32K -> mandatory 16K + 16K Turn-2 ALSO tested!
    st_qcap = _StrictV3MockState(server_ctx_limit=32768)
    srv_q, url_q = _make_strict_v3_server(st_qcap)
    try:
        rep_q = run_llm_benchmark(
            url=url_q,
            slug="qwen4-35b-a3b",
            mode="full",
            max_tokens=48,
            server_ctx_limit=32768,
            quality_ctx_cap=24576,
            launch_cmd="llama-server -m model.gguf -c 32768",
            engine="llama.cpp b14000",
            quantization="GGUF Q4_K_M",
            chip="Apple M6",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=14.0, idle_wired_gb=4.0, footprint_gib=10.0, ram_gb=24),
            cooldown_on_throttle=False,
        )
        assert sorted(rep_q["passed_physical_tiers"]) == [4096, 16384, 32768]
        assert rep_q["metrics"]["pp_16k_tok_s"] > 0
        assert rep_q["metrics"]["ws_16k_gib"] > 0
        assert rep_q["metrics"]["ttft_warm_16k_ms"] > 0

        # Non-1024-multiple tier uses _ctx_metric_tag -> `{ctx}tok`
        rep_non1024 = run_llm_benchmark(
            url=url_q,
            slug="qwen4-35b-a3b",
            mode="quick",
            ctx_list=[20000],
            max_tokens=48,
            server_ctx_limit=32768,
            chip="Apple M6",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=14.0, idle_wired_gb=4.0, footprint_gib=10.0, ram_gb=24),
            cooldown_on_throttle=False,
        )
        tag = _ctx_metric_tag(20000)
        assert tag == "20000tok"
        assert rep_non1024["metrics"][f"pp_{tag}_tok_s"] > 0
        assert rep_non1024["metrics"][f"ws_{tag}_gib"] > 0
    finally:
        srv_q.shutdown()
        srv_q.server_close()


# ---------------------------------------------------------------------------
# 5. B-07 & B-14: Warm Cache Eviction at >32K, Integer Boundary Parity, & No 16K Cross-Tier Borrowing
# ---------------------------------------------------------------------------


def test_b07_and_b14_warm_reuse_eviction_integer_parity_and_no_cross_tier_borrowing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Integer boundary parity check: c=32768, warm_prompt=28500, cached=24000, warm_ms=1000.0 -> PASS
    assert is_valid_v3_warm_reuse_evidence(32768, 1000.0, 24000, 28500) is True
    # Missing telemetry 0/0 or <85% prompt coverage -> FAIL
    assert is_valid_v3_warm_reuse_evidence(32768, 500.0, 0, 0) is False
    assert is_valid_v3_warm_reuse_evidence(32768, 500.0, 23000, 27852) is False  # 100*27852 < 85*32768 (2785280)
    # 128K eviction (cached=0) -> FAIL
    assert is_valid_v3_warm_reuse_evidence(131072, 1200.0, 0, 129000) is False

    # End-to-end B-07: 128K has ttft=45s (30 < 45 <= 60) and cache eviction (cached=0) -> ladder stops at 128K, usable_ctx=65536!
    st_evict = _StrictV3MockState(
        server_ctx_limit=262144,
        chars_per_token=3.0,
        turn2_cache_hit_ratio_by_tier={131072: 0.0},
    )
    srv, url = _make_strict_v3_server(st_evict)
    orig_stream = m2m_bench.runner.stream_chat_completion

    def _ttft_45_at_128k(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_stream(*args, **kwargs)
        msgs = kwargs.get("messages") or []
        if len(msgs) == 1 and int(res["prompt_tokens"]) >= 110000:
            res = dict(res, ttft_s=45.0)
        return res

    monkeypatch.setattr(m2m_bench.runner, "stream_chat_completion", _ttft_45_at_128k)
    try:
        rep = run_llm_benchmark(
            url=url,
            slug="qwen4-35b-a3b",
            mode="full",
            max_tokens=48,
            server_ctx_limit=262144,
            native_max_ctx=262144,
            launch_cmd="omlx serve --max-context 262144",
            engine="oMLX 0.9.0",
            quantization="4-bit",
            chip="Apple M4",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=14.0, idle_wired_gb=4.0, footprint_gib=10.0, ram_gb=24),
            cooldown_on_throttle=False,
        )
        # Stopped climbing after 128K eviction -> never probed 256K!
        assert sorted(rep["passed_physical_tiers"]) == [4096, 32768, 65536, 131072]
        assert "262144" not in rep["context_curve"]
        assert rep["context_curve"]["131072"]["warm_cached_tokens"] == 0
        assert rep["context_curve"]["131072"]["warm_reuse_valid"] is False

        prof = {
            "category": "llm",
            "bench_spec_version": "3.0",
            "ram_gb": 24,
            "requires_sudo": False,
            "max_zero_swap_ctx": rep["max_zero_swap_ctx"],
            "bench_env": rep["bench_env"],
            "metrics": rep["metrics"],
            "recipe": {"launch_cmd": "omlx serve --max-context 262144"},
        }
        ctx_info = compute_usable_context(prof, {"category": "llm"}, ram_gb=24)
        assert ctx_info["usable_ctx"] == 65536
    finally:
        monkeypatch.setattr(m2m_bench.runner, "stream_chat_completion", orig_stream)
        srv.shutdown()
        srv.server_close()

    # B-14: 16K MUST NOT borrow 32K warm cache evidence; missing 16K triple or <80% hit rate rejects relaxation
    base_metrics = {
        "ws_stage1_gib": 9.0,
        "effective_working_set_gib": 11.0,
        "pp_4k_tok_s": 500.0,
        "tg_4k_tok_s": 40.0,
        "ttft_4k_s": 8.0,
        "ws_4k_gib": 9.5,
        "pp_16k_tok_s": 400.0,
        "tg_16k_tok_s": 35.0,
        "ttft_16k_s": 45.0,  # requires 16K independent warm reuse!
        "ws_16k_gib": 10.5,
        "pp_32k_tok_s": 350.0,
        "tg_32k_tok_s": 32.0,
        "ttft_32k_s": 48.0,
        "ws_32k_gib": 11.0,
        "ttft_warm_32k_ms": 900.0,
        "warm_prompt_tokens_32k": 32000,
        "warm_cached_tokens_32k": 30000,  # valid on 32K only!
    }
    prof_missing_16k_warm = {
        "category": "llm",
        "bench_spec_version": "3.0",
        "ram_gb": 24,
        "max_zero_swap_ctx": 32768,
        "bench_env": {"swapouts_delta": 0, "thermal_state": "nominal"},
        "metrics": dict(base_metrics),
        "recipe": {"launch_cmd": "llama-server -c 32768"},
    }
    # Without 16K independent warm triple, 16K fails -> contiguous >=16K usable_ctx is None (never borrows 32K!)
    assert compute_usable_context(prof_missing_16k_warm, {"category": "llm"}, ram_gb=24)["usable_ctx"] is None

    # Adding 16K triple with 79% cache hit (<80%) STILL rejects 16K
    prof_low_16k_hit = {
        **prof_missing_16k_warm,
        "metrics": {
            **base_metrics,
            "ttft_warm_16k_ms": 800.0,
            "warm_prompt_tokens_16k": 16000,
            "warm_cached_tokens_16k": 12640,  # 79.0% < 80%
        },
    }
    assert compute_usable_context(prof_low_16k_hit, {"category": "llm"}, ram_gb=24)["usable_ctx"] is None

    # Adding 16K triple with >=80% cache hit passes 16K (and 32K!)
    prof_ok_16k = {
        **prof_missing_16k_warm,
        "metrics": {
            **base_metrics,
            "ttft_warm_16k_ms": 800.0,
            "warm_prompt_tokens_16k": 16000,
            "warm_cached_tokens_16k": 12800,  # exact 80.0%
        },
    }
    assert compute_usable_context(prof_ok_16k, {"category": "llm"}, ram_gb=24)["usable_ctx"] == 32768


# ---------------------------------------------------------------------------
# 6. B-24: Stopped-Tier Swap Isolation & 32K Physical Swap Clean Restart for 16K
# ---------------------------------------------------------------------------


def test_b24_stopped_tier_swap_isolation_and_32k_clean_restart(tmp_path: Path) -> None:
    # Case 1: 4K/32K/64K zero-swap PASS, 128K triggers swapouts_delta=2048 -> isolated into stopped_tier_telemetry
    st_128_sw = _StrictV3MockState(server_ctx_limit=131072)
    srv1, url1 = _make_strict_v3_server(st_128_sw)
    try:
        def _tier_factory_128(tier_ctx: int) -> WiredMemorySampler:
            if tier_ctx == 131072:
                return _make_mock_sampler(wired_gb=22.5, idle_wired_gb=4.0, footprint_gib=18.5, swapouts_start=100, swapouts_end=2148, ram_gb=24)
            ws_map = {4096: 12.0, 32768: 13.5, 65536: 15.0}
            w = ws_map.get(tier_ctx, 14.0)
            return _make_mock_sampler(wired_gb=w, idle_wired_gb=4.0, footprint_gib=w - 3.5, swapouts_start=100, swapouts_end=100, ram_gb=24)

        raw_jsonl = tmp_path / "b24_128k.jsonl"
        rep_json = tmp_path / "b24_128k.report.json"
        out_yaml = tmp_path / "m4-24g-b24.yaml"
        rep = run_llm_benchmark(
            url=url1,
            slug="qwen4-35b-a3b",
            mode="full",
            max_tokens=48,
            server_ctx_limit=131072,
            native_max_ctx=131072,
            launch_cmd="llama-server -m model.gguf -c 131072",
            engine="llama.cpp b14000",
            quantization="4-bit",
            chip="Apple M4",
            ram_gb=24,
            raw_jsonl_path=raw_jsonl,
            out_path=rep_json,
            emit_yaml_path=out_yaml,
            sampler=_make_mock_sampler(wired_gb=11.5, idle_wired_gb=4.0, footprint_gib=8.0, swapouts_start=100, swapouts_end=100, ram_gb=24),
            tier_sampler_factory=_tier_factory_128,
            cooldown_on_throttle=False,
        )
        assert rep["passed_physical_tiers"] == [4096, 32768, 65536]
        assert rep["max_zero_swap_ctx"] == 65536
        assert rep["bench_env"]["swapouts_delta"] == 0
        assert rep["stopped_tier_telemetry"]["131072"]["swapouts_delta"] == 2048
        assert "pp_128k_tok_s" not in rep["metrics"]
        assert "ws_128k_gib" not in rep["metrics"]
        assert rep["metrics"]["peak_wired_gb"] == 15.0  # NOT polluted by 128K's 22.5 GB!
        doc = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
        assert validate_profile(doc, "llm", out_yaml) == []
    finally:
        srv1.shutdown()
        srv1.server_close()

    # Case 2: 32K triggers swapouts_delta=512 -> MUST NOT probe 16K on dirty process without restart_server_fn!
    st_32_sw = _StrictV3MockState(server_ctx_limit=32768)
    srv2, url2 = _make_strict_v3_server(st_32_sw)
    try:
        probed_tiers_no_restart: list[int] = []

        def _tier_factory_32_sw(tier_ctx: int) -> WiredMemorySampler:
            probed_tiers_no_restart.append(tier_ctx)
            if tier_ctx == 32768:
                return _make_mock_sampler(wired_gb=21.0, idle_wired_gb=4.0, footprint_gib=17.5, swapouts_start=10, swapouts_end=522, ram_gb=24)
            return _make_mock_sampler(wired_gb=13.5, idle_wired_gb=4.0, footprint_gib=9.5, swapouts_start=10, swapouts_end=10, ram_gb=24)

        rep_no_restart = run_llm_benchmark(
            url=url2,
            slug="qwen4-35b-a3b",
            mode="full",
            max_tokens=48,
            server_ctx_limit=32768,
            chip="Apple M4",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=12.0, idle_wired_gb=4.0, footprint_gib=8.5, swapouts_start=10, swapouts_end=10, ram_gb=24),
            tier_sampler_factory=_tier_factory_32_sw,
            cooldown_on_throttle=False,
        )
        assert rep_no_restart["requires_clean_restart_for_16k"] is True
        assert rep_no_restart["clean_restart_16k_performed"] is False
        assert 16384 not in probed_tiers_no_restart
        assert rep_no_restart["max_zero_swap_ctx"] == 4096
        assert rep_no_restart["bench_env"]["swapouts_delta"] == 0
        assert rep_no_restart["stopped_tier_telemetry"]["32768"]["swapouts_delta"] == 512

        # With clean restart_server_fn -> restarts clean -c 16384 instance and certifies zero-swap 16K!
        restarted_ctxs: list[int] = []
        probed_tiers_with_restart: list[int] = []

        def _tier_factory_with_restart(tier_ctx: int) -> WiredMemorySampler:
            probed_tiers_with_restart.append(tier_ctx)
            if tier_ctx == 32768:
                return _make_mock_sampler(wired_gb=21.0, idle_wired_gb=4.0, footprint_gib=17.5, swapouts_start=10, swapouts_end=522, ram_gb=24)
            return _make_mock_sampler(wired_gb=13.5, idle_wired_gb=4.0, footprint_gib=9.5, swapouts_start=0, swapouts_end=0, ram_gb=24)

        def _clean_restart(target_ctx: int) -> dict[str, Any]:
            restarted_ctxs.append(target_ctx)
            return {"url": url2, "server_ctx_limit": target_ctx}

        rep_restarted = run_llm_benchmark(
            url=url2,
            slug="qwen4-35b-a3b",
            mode="full",
            max_tokens=48,
            server_ctx_limit=32768,
            chip="Apple M4",
            ram_gb=24,
            sampler=_make_mock_sampler(wired_gb=12.0, idle_wired_gb=4.0, footprint_gib=8.5, swapouts_start=10, swapouts_end=10, ram_gb=24),
            tier_sampler_factory=_tier_factory_with_restart,
            restart_server_fn=_clean_restart,
            cooldown_on_throttle=False,
        )
        assert rep_restarted["requires_clean_restart_for_16k"] is True
        assert rep_restarted["clean_restart_16k_performed"] is True
        assert restarted_ctxs == [16384]
        assert probed_tiers_with_restart == [4096, 32768, 16384]
        assert rep_restarted["passed_physical_tiers"] == [4096, 16384]
        assert rep_restarted["max_zero_swap_ctx"] == 16384
        assert rep_restarted["tested_server_ctx_limit"] == 16384
        assert rep_restarted["bench_env"]["swapouts_delta"] == 0
        assert rep_restarted["stopped_tier_telemetry"]["32768"]["swapouts_delta"] == 512
        assert rep_restarted["metrics"]["ttft_warm_16k_ms"] > 0
    finally:
        srv2.shutdown()
        srv2.server_close()


# ---------------------------------------------------------------------------
# 7. B-17: atomic_commit_file_batch Multi-File OSError Rollback, Anti-Downgrade, & Media v3.0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_index", [0, 1, 2, 3])
def test_b17_atomic_commit_file_batch_rolls_back_every_os_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_index: int
) -> None:
    """Injecting OSError at every os.replace index (0: .jsonl, 1: .yaml, 2: .report.json, 3: 2nd role .yaml)
    must restore all pre-existing files byte-for-byte, unlink new files, and leave zero .tmp/.bak/.m2m_tx."""
    existing_jsonl = tmp_path / "role1.jsonl"
    existing_yaml = tmp_path / "role1.yaml"
    existing_rep = tmp_path / "role1.report.json"
    new_role2_yaml = tmp_path / "role2.yaml"

    existing_jsonl.write_text('{"old": 1}\n', encoding="utf-8")
    existing_yaml.write_text("profile_id: role1\nbench_spec_version: '3.0'\n", encoding="utf-8")
    existing_rep.write_text('{"old_report": true}\n', encoding="utf-8")
    assert not new_role2_yaml.exists()

    orig_hashes = {
        existing_jsonl: _sha256_bytes(existing_jsonl),
        existing_yaml: _sha256_bytes(existing_yaml),
        existing_rep: _sha256_bytes(existing_rep),
    }

    staged = [
        (tmp_path / ".s0.tmp", existing_jsonl, '{"new": 2}\n'),
        (tmp_path / ".s1.tmp", existing_yaml, "profile_id: role1\nupdated: true\n"),
        (tmp_path / ".s2.tmp", existing_rep, '{"new_report": true}\n'),
        (tmp_path / ".s3.tmp", new_role2_yaml, "profile_id: role2\n"),
    ]
    for src, _, content in staged:
        src.write_text(content, encoding="utf-8")

    real_replace = os.replace
    replace_calls = {"n": 0}

    def _flaky_replace(src: Any, dst: Any) -> None:
        idx = replace_calls["n"]
        replace_calls["n"] += 1
        if idx == fail_index:
            raise OSError(f"injected disk failure at replace #{fail_index}")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _flaky_replace)

    with pytest.raises(OSError, match=f"injected disk failure at replace #{fail_index}"):
        atomic_commit_file_batch([(src, dst) for src, dst, _ in staged])

    # Every pre-existing file has 100% identical bytes & SHA256
    for p, expected_sha in orig_hashes.items():
        assert p.is_file()
        assert _sha256_bytes(p) == expected_sha, f"Corrupted {p.name} on fail_index={fail_index}"
    # Newly created target must be unlinked
    assert not new_role2_yaml.exists()
    # Zero leftover .tmp, .bak, or .m2m_tx files
    leftovers = [f.name for f in tmp_path.iterdir() if f.name.startswith(".")]
    assert leftovers == [], f"Leftover temp/tx files: {leftovers}"


def test_b17_recover_interrupted_commits_and_anti_downgrade_guards(tmp_path: Path) -> None:
    # 1. Interrupted transaction recovery restores existing file from .bak and unlinks brand-new target
    tx_dir = tmp_path / "interrupted"
    tx_dir.mkdir()
    orig_f = tx_dir / "existing.yaml"
    new_f = tx_dir / "brand_new.yaml"
    bak_f = tx_dir / ".existing.yaml.tx99.bak"

    orig_f.write_text("CORRUPTED_PARTIAL", encoding="utf-8")
    bak_f.write_text("ORIGINAL_VALID_YAML", encoding="utf-8")
    new_f.write_text("ORPHAN_NEW_YAML", encoding="utf-8")
    manifest = tx_dir / ".m2m_tx.tx99.json"
    manifest.write_text(
        json.dumps(
            {
                "tx_id": "tx99",
                "entries": [
                    {"dst": str(orig_f), "bak": str(bak_f), "existed_before": True},
                    {"dst": str(new_f), "bak": None, "existed_before": False},
                ],
            }
        ),
        encoding="utf-8",
    )

    recovered = recover_interrupted_commits(tx_dir)
    assert orig_f in recovered and new_f in recovered
    assert orig_f.read_text(encoding="utf-8") == "ORIGINAL_VALID_YAML"
    assert not new_f.exists()
    assert not bak_f.exists()
    assert not manifest.exists()

    # 2. Anti-downgrade guard: existing v3.0 YAML blocks v2.0 full AND any quick overwrite
    v3_yaml = tmp_path / "m4-24g-existing-v3.yaml"
    v3_content = yaml.safe_dump(
        {
            "profile_id": "m4-24g-existing-v3",
            "bench_spec_version": "3.0",
            "chip": "Apple M4",
            "ram_gb": 24,
            "engine": "oMLX 0.9.0",
            "quantization": "4-bit",
            "mode": "pure-ram",
            "metrics": {"tg_avg_tok_s": 40.0, "effective_working_set_gib": 10.0},
            "quality_check": {"passed": True, "summary": "ok"},
            "recipe": {"launch_cmd": "omlx serve --max-context 65536"},
        },
        sort_keys=False,
    )
    v3_yaml.write_text(v3_content, encoding="utf-8")
    orig_sha = _sha256_bytes(v3_yaml)

    rep_v2_full = {"bench_spec_version": "2.0", "mode": "full", "slug": "qwen4-35b-a3b", "category": "llm"}
    rep_v3_quick = {"bench_spec_version": "3.0", "mode": "quick", "slug": "qwen4-35b-a3b", "category": "llm"}
    rep_v2_quick = {"bench_spec_version": "2.0", "mode": "quick", "slug": "qwen4-35b-a3b", "category": "llm"}

    for bad_rep in (rep_v2_full, rep_v3_quick, rep_v2_quick):
        with pytest.raises(ValueError, match="Refusing to (downgrade|overwrite|emit)"):
            emit_candidate_profile_yaml(bad_rep, v3_yaml, write=True)
        with pytest.raises(ValueError, match="Refusing to (downgrade|overwrite|emit)"):
            apply_report_to_profile_yaml(bad_rep, v3_yaml, in_place=True)
        assert _sha256_bytes(v3_yaml) == orig_sha

    # 3. Standalone new diagnostic draft (strict=False, non-existing outside models/) passes cleanly
    draft_yaml = tmp_path / "standalone_draft.yaml"
    draft_doc = emit_candidate_profile_yaml(
        {
            "bench_spec_version": "2.0",
            "mode": "quick",
            "slug": "flux2-klein-4b",
            "category": "image",
            "timing_mode": "cold_e2e",
            "metrics": {"gen_s": 8.0, "cold_e2e_s": 8.0, "warm_gen_s": 8.0, "peak_wired_gb": 7.0},
            "bench_env": {"swapouts_delta": 0, "thermal_state": "nominal", "evidence_sha256": "a" * 64},
            "evidence_sha256": "a" * 64,
        },
        draft_yaml,
        strict=False,
        write=True,
    )
    assert draft_yaml.is_file()
    assert draft_doc["bench_spec_version"] == "2.0"


def test_b17_stage_and_commit_bench_outputs_rolls_back_on_runner_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full end-to-end rollback through stage_and_commit_bench_outputs preserves existing jsonl/report/yaml."""
    raw_jsonl = tmp_path / "run.jsonl"
    out_json = tmp_path / "run.report.json"
    out_yaml = tmp_path / "m4-24g-cand.yaml"
    raw_jsonl.write_text('{"prev": 1}\n', encoding="utf-8")
    out_json.write_text('{"prev": true}\n', encoding="utf-8")
    out_yaml.write_text("profile_id: m4-24g-cand\nbench_spec_version: '2.0'\n", encoding="utf-8")
    shas = {p: _sha256_bytes(p) for p in (raw_jsonl, out_json, out_yaml)}

    rep_bad = {
        "bench_spec_version": "3.0",
        "mode": "full",
        "slug": "qwen4-35b-a3b",
        "category": "llm",
        "evidence_sha256": "0" * 64,
        "bench_env": {"swapouts_delta": 99, "thermal_state": "nominal", "evidence_sha256": "0" * 64},
        "metrics": {},
    }
    with pytest.raises(ValueError):
        stage_and_commit_bench_outputs(
            rep_bad,
            jsonl_bytes=b'{"new": 2}\n',
            raw_jsonl_path=raw_jsonl,
            out_path=out_json,
            emit_yaml_path=out_yaml,
            spec_version="3.0",
            strict_yaml=True,
        )
    for p, exp in shas.items():
        assert _sha256_bytes(p) == exp
    assert [f.name for f in tmp_path.iterdir() if f.name.startswith(".")] == []


def test_media_runner_v3_mode_split_idle_wired_and_explicit_v3_runs1_rejection(tmp_path: Path) -> None:
    gen_script = tmp_path / "gen_png.py"
    gen_script.write_text(
        "import pathlib, struct, sys, time, zlib\n"
        "time.sleep(0.01)\n"
        "out_p = pathlib.Path(sys.argv[1])\n"
        "def chunk(t, d):\n"
        "    return struct.pack('>I4s', len(d), t) + d + struct.pack('>I', zlib.crc32(t + d) & 0xFFFFFFFF)\n"
        "w, h = 16, 16\n"
        "rows = b''.join(b'\\x00' + bytes(((x * 19 + y * 29 + c * 41) & 0xFF) for x in range(w) for c in range(3)) for y in range(h))\n"
        "out_p.write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))\n",
        encoding="utf-8",
    )

    # 1. Explicit spec_version="3.0" with runs=1 on formal emit raises ValueError immediately
    with pytest.raises(ValueError, match="mode='quick'|runs >= 2"):
        run_media_benchmark(
            "image",
            slug="flux2-klein-9b",
            cmd=f"{sys.executable} {gen_script} {{output}}",
            runs=1,
            spec_version="3.0",
            emit_yaml_path=tmp_path / "bad_v3_quick.yaml",
        )

    # 2. runs=2 defaults to v3.0 + mode="full", captures rising cold-launch net_delta_wired_gib & passes validate_profile
    vm_seq = iter(
        [
            {"valid": True, "wired_bytes": 4_000_000_000, "wired_gb": 4.0, "swapouts": 0, "pageouts": 0},
            {"valid": True, "wired_bytes": 11_500_000_000, "wired_gb": 11.5, "swapouts": 0, "pageouts": 0},
        ]
    )
    last_vm = {"valid": True, "wired_bytes": 11_500_000_000, "wired_gb": 11.5, "swapouts": 0, "pageouts": 0}
    rising_sampler = WiredMemorySampler(
        interval_s=0.05,
        vm_stat_fn=lambda: next(vm_seq, last_vm),
        rss_fn=lambda _p: 1.0,
        therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
    )
    cand_yaml = tmp_path / "m4-16g-flux-v3.yaml"
    rep = run_media_benchmark(
        "image",
        slug="flux2-klein-9b",
        cmd=f"{sys.executable} {gen_script} {{output}} --steps 4",
        runs=2,
        output_image=tmp_path / "img_v3.png",
        raw_jsonl_path=tmp_path / "img_v3.jsonl",
        out_path=tmp_path / "img_v3.report.json",
        emit_yaml_path=cand_yaml,
        chip="Apple M4",
        ram_gb=16,
        quantization="mflux 4-bit",
        sampler=rising_sampler,
    )
    assert rep["bench_spec_version"] == "3.0"
    assert rep["mode"] == "full"
    assert rep["metrics"]["idle_base_wired_bytes"] == 4_000_000_000
    assert rep["metrics"]["net_delta_wired_gib"] == pytest.approx(7.5e9 / (1024 ** 3), rel=1e-3)
    assert rep["metrics"]["effective_working_set_gib"] >= rep["metrics"]["net_delta_wired_gib"]
    doc = yaml.safe_load(cand_yaml.read_text(encoding="utf-8"))
    assert doc["bench_spec_version"] == "3.0"
    assert doc["headroom_tier"] in ("copilot", "solo_desktop")
    assert validate_profile(doc, "image", cand_yaml) == []

    # 3. runs=1 without explicit spec_version defaults to "2.0" + mode="quick"
    rep_q = run_media_benchmark(
        "image",
        slug="flux2-klein-9b",
        cmd=f"{sys.executable} {gen_script} {{output}}",
        runs=1,
        output_image=tmp_path / "img_v2_q.png",
        chip="Apple M4",
        ram_gb=16,
        sampler=_make_mock_sampler(wired_gb=9.5, idle_wired_gb=4.0, footprint_gib=5.5, ram_gb=16),
    )
    assert rep_q["bench_spec_version"] == "2.0"
    assert rep_q["mode"] == "quick"


def test_report_engine_split_omlx_vs_mlx_lm_vs_preallocated(tmp_path: Path) -> None:
    """oMLX writes omlx_recipe + tested_server_ctx_limit; mlx-lm never gets omlx_recipe; Splash checks --max-memory."""
    base_rep: dict[str, Any] = {
        "bench_spec_version": "3.0",
        "mode": "full",
        "slug": "qwen4-35b-a3b",
        "category": "llm",
        "chip": "Apple M4",
        "hardware": {"chip": "Apple M4", "ram_gb": 24, "gpu_cores": 10},
        "quantization": "4-bit",
        "max_zero_swap_ctx": 65536,
        "tested_server_ctx_limit": 65536,
        "tested_max_memory_mib": None,
        "evidence_sha256": "b" * 64,
        "bench_env": {
            "timing_source": "client_sse_usage",
            "sampling": "temp=0.0",
            "tasks": ["code_py", "code_rust", "math_reason", "structured_json", "prose_en"],
            "max_tokens": 384,
            "prompt_token_tolerance_pct": 0.4,
            "cold_cache_violations": 0,
            "swapouts_delta": 0,
            "thermal_state": "nominal",
            "ngram_loop_rate": 0.0,
            "evidence_sha256": "b" * 64,
        },
        "metrics": {
            "tg_avg_tok_s": 42.0,
            "tg_median_tok_s": 42.0,
            "tg_peak_tok_s": 45.0,
            "tg_peak_task": "code_py",
            "tg_by_task": {
                "code_py": 45.0,
                "code_rust": 41.0,
                "math_reason": 40.0,
                "structured_json": 43.0,
                "prose_en": 41.0,
            },
            "ws_stage1_gib": 10.0,
            "effective_working_set_gib": 13.5,
            "peak_wired_gb": 17.5,
            "pp_4k_tok_s": 500.0,
            "tg_4k_tok_s": 42.0,
            "ttft_4k_s": 8.2,
            "ws_4k_gib": 10.5,
            "pp_32k_tok_s": 400.0,
            "tg_32k_tok_s": 36.0,
            "ttft_32k_s": 25.0,
            "ws_32k_gib": 12.5,
            "ttft_warm_32k_ms": 650.0,
            "warm_prompt_tokens_32k": 32000,
            "warm_cached_tokens_32k": 31000,
            "pp_64k_tok_s": 350.0,
            "tg_64k_tok_s": 32.0,
            "ttft_64k_s": 42.0,
            "ws_64k_gib": 13.5,
            "ttft_warm_64k_ms": 950.0,
            "warm_prompt_tokens_64k": 64000,
            "warm_cached_tokens_64k": 62000,
        },
        "quality_check": {"passed": True, "summary": "3/3 pass"},
    }

    # 1. oMLX writes omlx_recipe + bench_env.tested_server_ctx_limit
    rep_omlx = {**base_rep, "engine": "oMLX 0.9.0", "launch_cmd": "omlx serve --max-context 65536"}
    doc_omlx = emit_candidate_profile_yaml(rep_omlx, tmp_path / "m4-24g-omlx.yaml", write=False)
    assert doc_omlx["recipe"].get("omlx_recipe")
    assert doc_omlx["bench_env"]["tested_server_ctx_limit"] == 65536

    # 2. mlx-lm keeps plain launch_cmd without omlx_recipe or tested_server_ctx_limit
    rep_mlx = {**base_rep, "engine": "mlx-lm 0.28.0", "launch_cmd": "mlx_lm.server --model demo"}
    doc_mlx = emit_candidate_profile_yaml(rep_mlx, tmp_path / "m4-24g-mlxlm.yaml", write=False)
    assert "omlx_recipe" not in doc_mlx["recipe"]
    assert "tested_server_ctx_limit" not in doc_mlx["bench_env"]

    # 3. Splash --max-memory mismatch between launch_cmd and report tested_max_memory_mib rejected
    rep_splash_bad = {
        **base_rep,
        "engine": "Splash v1.9.0",
        "launch_cmd": "splash serve --max-context 65536 --max-memory 15800M",
        "tested_max_memory_mib": 18000,
    }
    with pytest.raises(ValueError, match="--max-memory|tested_max_memory_mib"):
        emit_candidate_profile_yaml(rep_splash_bad, tmp_path / "m4-24g-splash.yaml", write=False)
