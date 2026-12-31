"""Comprehensive unit and ephemeral-port SSE integration tests for Model2Metal v2.0 `m2m bench`."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any
import wave
import zlib

import pytest
import yaml

import model2metal.bench as m2m_bench
from model2metal.bench import (
    BENCH_TASKS,
    STANDARD_LLM_CHECKS,
    WiredMemorySampler,
    apply_report_to_profile_yaml,
    cmd_bench,
    detect_ngram_loop,
    evaluate_batch_loop_rate,
    evaluate_smoke_checks,
    inspect_image_artifact,
    inspect_video_artifact,
    inspect_wav_stats,
    maybe_cooldown_if_throttled,
    parse_pmset_therm,
    parse_vm_stat,
    register_bench_subparser,
    run_llm_benchmark,
    run_media_benchmark,
    sanitize_telemetry_paths,
)
from model2metal.bench.prompts import (
    build_context_prompt_for_chars,
    build_task_prompt,
    get_calibration_corpus,
)
from model2metal.bench.runner import _ServerTokenizer, calibrate_and_measure_context_tier, stream_chat_completion
from model2metal.schema import (
    FORBIDDEN_INTERNAL_TERMS,
    REQUIRED_V2_LLM_TASKS,
    validate_ocp_gates,
    validate_profile,
)
from model2metal.verify import _opener


# ---------------------------------------------------------------------------
# Pure-stdlib binary PNG, WAV, and ISO-BMFF MP4 test fixture builders
# ---------------------------------------------------------------------------


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
    return struct.pack(">I4s", len(payload), chunk_type) + payload + struct.pack(">I", crc)


def write_test_png(path: Path, *, width: int = 32, height: int = 32, blank: bool = False) -> Path:
    """Create a valid 8-bit RGB PNG using pure-stdlib `struct` + `zlib`."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows: list[bytes] = []
    for y in range(height):
        # Exercise PNG filters 0..4 across scanlines when non-blank
        ftype = 0 if blank else (y % 5)
        raw_pixels = bytearray()
        for x in range(width):
            if blank:
                raw_pixels.extend((0, 0, 0))
            else:
                r = (x * 19 + y * 7) & 0xFF
                g = (x * 5 + y * 23 + 64) & 0xFF
                b = ((x ^ y) * 13 + 128) & 0xFF
                raw_pixels.extend((r, g, b))
        # Use filter 0 on actual bytes to keep exact pixel values deterministic, or test filter 1 on even rows
        if not blank and ftype == 1:
            filtered = bytearray(len(raw_pixels))
            for i in range(len(raw_pixels)):
                a = raw_pixels[i - 3] if i >= 3 else 0
                filtered[i] = (raw_pixels[i] - a) & 0xFF
            rows.append(b"\x01" + bytes(filtered))
        else:
            rows.append(b"\x00" + bytes(raw_pixels))

    compressed = zlib.compress(b"".join(rows))
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)
    return path


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _build_mp4_trak(
    *,
    handler_type: bytes,
    width: int,
    height: int,
    timescale: int,
    duration: int,
    sample_sizes: list[int],
    chunk_offset: int,
) -> bytes:
    # tkhd v0 (84 bytes payload)
    tkhd_head = bytearray(76)
    tkhd_head[0] = 0
    tkhd_wh = struct.pack(">II", width << 16, height << 16)
    tkhd = _mp4_box(b"tkhd", bytes(tkhd_head) + tkhd_wh)

    # mdhd v0 (24 bytes payload: version/flags(4) + ctime(4) + mtime(4) + timescale(4) + duration(4) + lang/qual(4))
    mdhd = _mp4_box(b"mdhd", struct.pack(">IIIIII", 0, 0, 0, timescale, duration, 0))

    # hdlr (version/flags(4) + pre_defined(4) + handler_type(4) + reserved(12) + name\0)
    hdlr = _mp4_box(b"hdlr", b"\x00\x00\x00\x00\x00\x00\x00\x00" + handler_type + (b"\x00" * 12) + b"track\x00")

    stsz = _mp4_box(
        b"stsz",
        struct.pack(">III", 0, 0, len(sample_sizes))
        + (struct.pack(f">{len(sample_sizes)}I", *sample_sizes) if sample_sizes else b""),
    )
    stsc = _mp4_box(b"stsc", struct.pack(">IIIII", 0, 1, 1, max(1, len(sample_sizes)), 1))
    stco = _mp4_box(b"stco", struct.pack(">III", 0, 1, chunk_offset))
    stbl = _mp4_box(b"stbl", stsz + stsc + stco)
    minf = _mp4_box(b"minf", stbl)
    mdia = _mp4_box(b"mdia", mdhd + hdlr + minf)
    return _mp4_box(b"trak", tkhd + mdia)


def write_test_mp4(
    path: Path,
    *,
    width: int = 640,
    height: int = 360,
    num_frames: int = 12,
    fps: int = 24,
    frozen_frames: bool = False,
    with_audio: bool = True,
) -> Path:
    """Synthesize a structurally valid ISO-BMFF MP4 container with `vide` and optional `soun` tracks."""
    ftyp = _mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2mp41")

    frame_blobs: list[bytes] = []
    for idx in range(num_frames):
        seed_byte = 42 if frozen_frames else ((idx * 37 + 11) & 0xFF)
        blob = bytes(((seed_byte + k * 7) & 0xFF) for k in range(256))
        frame_blobs.append(blob)

    audio_blobs: list[bytes] = [bytes(((a * 13 + 5) & 0xFF) for a in range(128)) for _ in range(4)] if with_audio else []

    mdat_header_offset = len(ftyp)
    video_chunk_offset = mdat_header_offset + 8
    video_payload = b"".join(frame_blobs)
    audio_chunk_offset = video_chunk_offset + len(video_payload)
    audio_payload = b"".join(audio_blobs)
    mdat = _mp4_box(b"mdat", video_payload + audio_payload)

    timescale = fps * 100
    duration = num_frames * 100
    v_trak = _build_mp4_trak(
        handler_type=b"vide",
        width=width,
        height=height,
        timescale=timescale,
        duration=duration,
        sample_sizes=[len(b) for b in frame_blobs],
        chunk_offset=video_chunk_offset,
    )
    traks = v_trak
    if with_audio:
        traks += _build_mp4_trak(
            handler_type=b"soun",
            width=0,
            height=0,
            timescale=32000,
            duration=16000,
            sample_sizes=[len(b) for b in audio_blobs],
            chunk_offset=audio_chunk_offset,
        )
    moov = _mp4_box(b"moov", traks)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ftyp + mdat + moov)
    return path


# ---------------------------------------------------------------------------
# Ephemeral-Port Mock OpenAI SSE + /tokenize Server
# ---------------------------------------------------------------------------


class _MockBenchState:
    def __init__(
        self,
        *,
        chars_per_token: float = 2.4,
        first_emit_tokens: int = 4,
        tokens_per_chunk: int = 4,
        emit_sse_usage: bool = True,
        enable_tokenize: bool = True,
        thinking_mode: bool = False,
        force_cached_tokens: int | None = None,
        prefill_delay_s: float = 0.015,
        warm_prefill_delay_s: float = 0.002,
        chunk_delay_s: float = 0.004,
        draft_accept_tokens: float | None = 3.2,
        max_prompt_tokens_hard_limit: int | None = None,
        trailing_newline_only_content: bool = False,
        loop_in_reasoning: bool = False,
    ):
        self.chars_per_token = chars_per_token
        self.first_emit_tokens = first_emit_tokens
        self.tokens_per_chunk = tokens_per_chunk
        self.emit_sse_usage = emit_sse_usage
        self.enable_tokenize = enable_tokenize
        self.thinking_mode = thinking_mode
        self.force_cached_tokens = force_cached_tokens
        self.prefill_delay_s = prefill_delay_s
        self.warm_prefill_delay_s = warm_prefill_delay_s
        self.chunk_delay_s = chunk_delay_s
        self.draft_accept_tokens = draft_accept_tokens
        self.max_prompt_tokens_hard_limit = max_prompt_tokens_hard_limit
        self.trailing_newline_only_content = trailing_newline_only_content
        self.loop_in_reasoning = loop_in_reasoning

        self.lock = threading.Lock()
        self.seen_prefixes: set[str] = set()
        self.requests_log: list[dict[str, Any]] = []

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        # Deterministic monotonic tokenizer model with non-default 2.4 chars/tok ratio
        return max(1, int(round(len(text) / self.chars_per_token)))


def _make_mock_sse_server(state: _MockBenchState) -> tuple[ThreadingHTTPServer, str]:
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
                    {"object": "list", "data": [{"id": "qwen4-35b-a3b-mock", "object": "model"}]},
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
                n = state.count_tokens(txt)
                self._send_json(200, {"tokens": list(range(n))})
                return

            if path in ("/v1/chat/completions", "/chat/completions"):
                messages = req_data.get("messages") or []
                max_toks = int(req_data.get("max_tokens") or 128)
                temp = float(req_data.get("temperature") or 0.0)
                include_usage = bool((req_data.get("stream_options") or {}).get("include_usage", False))

                full_prompt = "\n".join(str(m.get("content") or "") for m in messages)
                prompt_tokens = state.count_tokens(full_prompt)

                if state.max_prompt_tokens_hard_limit is not None and prompt_tokens > state.max_prompt_tokens_hard_limit:
                    self._send_json(
                        400,
                        {"error": f"prompt_tokens {prompt_tokens} exceeds hard limit {state.max_prompt_tokens_hard_limit}"},
                    )
                    return

                # Simulate genuine prefix KV cache reuse across multi-turn requests sharing Turn-1 prefix
                first_msg_prefix = str((messages[0].get("content") if messages else "") or "")[:512]
                is_multi_turn = len(messages) >= 3
                with state.lock:
                    prefix_hit = first_msg_prefix in state.seen_prefixes and len(first_msg_prefix) >= 64
                    state.seen_prefixes.add(first_msg_prefix)
                    state.requests_log.append(
                        {
                            "prompt_tokens": prompt_tokens,
                            "max_tokens": max_toks,
                            "temperature": temp,
                            "messages_len": len(messages),
                            "prefix_hit": prefix_hit,
                        }
                    )

                if state.force_cached_tokens is not None:
                    cached_toks = state.force_cached_tokens
                elif is_multi_turn and prefix_hit:
                    cached_toks = max(0, prompt_tokens - 48)
                else:
                    cached_toks = 0

                # Pick non-repetitive deterministic reply text matching smoke checks or benchmark tasks
                user_last = str((messages[-1].get("content") if messages else "") or "")
                if "137 * 249 + 83" in user_last:
                    target_reply = "34196"
                elif "def fib(" in user_last:
                    target_reply = "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
                elif "Alice was 6" in user_last:
                    target_reply = "Her brother is 18 years old."
                else:
                    words = [
                        f"alpha_{i}_kernel_bandwidth_{i * 7 % 97}_tile_{(i * 13) % 53}"
                        for i in range(1, 96)
                    ]
                    target_reply = " ".join(words)

                # Adjust reply character length so state.count_tokens(full_out) equals desired completion_tokens
                if max_toks == 1:
                    desired_comp = 1
                elif "137 * 249" in user_last or "Alice was 6" in user_last:
                    desired_comp = max(2, state.count_tokens(target_reply))
                else:
                    desired_comp = min(max_toks, 48 if state.thinking_mode else 36)

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def _emit_sse(obj: dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                # 1. Initial empty role chunk (must NOT count as TTFT!)
                _emit_sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})

                # 2. Prefill latency (fast on Turn-2 warm prefix reuse!)
                time.sleep(state.warm_prefill_delay_s if (is_multi_turn and prefix_hit) else state.prefill_delay_s)

                chars_per_tok = state.chars_per_token

                def _chunk_str_for_tokens(tok_n: int, seed_idx: int, prefix: str = "tok") -> str:
                    target_len = max(1, int(round(tok_n * chars_per_tok)))
                    base = f"{prefix}{seed_idx}_v{seed_idx * 17 % 89}_"
                    while len(base) < target_len:
                        base += f"x{(len(base) + seed_idx) % 97}"
                    return base[:target_len]

                if state.trailing_newline_only_content:
                    if state.loop_in_reasoning and not ("137 * 249" in user_last or "Alice was 6" in user_last or "def fib(" in user_last):
                        reason_txt = ("repeat_block_alpha beta gamma delta epsilon zeta eta theta " * 25).strip()
                    else:
                        reason_txt = target_reply
                    reasoning_toks = state.count_tokens(reason_txt)
                    _emit_sse({"choices": [{"index": 0, "delta": {"reasoning_content": reason_txt}}]})
                    time.sleep(state.chunk_delay_s)
                    _emit_sse({"choices": [{"index": 0, "delta": {"content": "\n"}}]})
                    actual_comp = reasoning_toks + 1
                elif desired_comp <= state.first_emit_tokens or max_toks == 1:
                    only_txt = target_reply if ("34196" in target_reply or "18" in target_reply) else _chunk_str_for_tokens(desired_comp, 0)
                    actual_comp = state.count_tokens(only_txt)
                    _emit_sse({"choices": [{"index": 0, "delta": {"content": only_txt}}]})
                    reasoning_toks = 0
                else:
                    # Emit speculative multi-token first chunk (`first_emit_tokens`, e.g. 4 tokens)
                    first_n = min(state.first_emit_tokens, desired_comp - 4)
                    remaining = desired_comp - first_n
                    emitted_texts: list[str] = []
                    reasoning_toks = 0

                    if state.thinking_mode:
                        r_first = _chunk_str_for_tokens(first_n, 0, prefix="think")
                        emitted_texts.append(r_first)
                        reasoning_toks += state.count_tokens(r_first)
                        _emit_sse({"choices": [{"index": 0, "delta": {"reasoning_content": r_first}}]})

                        # One more reasoning chunk before content starts
                        r_next_n = min(state.tokens_per_chunk, max(1, remaining // 3))
                        time.sleep(state.chunk_delay_s)
                        r_next = _chunk_str_for_tokens(r_next_n, 1, prefix="step")
                        emitted_texts.append(r_next)
                        reasoning_toks += state.count_tokens(r_next)
                        _emit_sse({"choices": [{"index": 0, "delta": {"reasoning_content": r_next}}]})
                        remaining -= r_next_n
                    else:
                        if "def fib(" in target_reply:
                            c_first = "def fib(n):"
                        else:
                            c_first = _chunk_str_for_tokens(first_n, 0, prefix="code")
                        emitted_texts.append(c_first)
                        _emit_sse({"choices": [{"index": 0, "delta": {"content": c_first}}]})

                    step_idx = 2
                    while remaining > 0:
                        step_n = min(state.tokens_per_chunk, remaining)
                        time.sleep(state.chunk_delay_s)
                        if "def fib(" in target_reply and step_idx == 2:
                            piece = "\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a\n"
                        else:
                            piece = " " + _chunk_str_for_tokens(step_n, step_idx, prefix="seg")
                        emitted_texts.append(piece)
                        _emit_sse({"choices": [{"index": 0, "delta": {"content": piece}}]})
                        remaining -= step_n
                        step_idx += 1

                    actual_comp = state.count_tokens("".join(emitted_texts))

                if state.emit_sse_usage and include_usage:
                    usage_payload: dict[str, Any] = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": actual_comp,
                        "total_tokens": prompt_tokens + actual_comp,
                        "prompt_tokens_details": {"cached_tokens": cached_toks},
                        "completion_tokens_details": {"reasoning_tokens": reasoning_toks},
                    }
                    if state.draft_accept_tokens is not None:
                        usage_payload["draft_accept_tokens"] = state.draft_accept_tokens
                    _emit_sse({"choices": [], "usage": usage_payload})

                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            self._send_json(404, {"error": "unknown endpoint"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}/v1"


# ---------------------------------------------------------------------------
# 1. Exports, CLI Contract, Prompts, Quality, Sampler, & Sanitization Tests
# ---------------------------------------------------------------------------


def test_exports_and_subparser_no_cmd_collision() -> None:
    assert BENCH_TASKS == ("code_py", "code_rust", "math_reason", "structured_json", "prose_en")
    assert set(BENCH_TASKS) == set(REQUIRED_V2_LLM_TASKS)
    for required_export in (
        "BENCH_TASKS",
        "register_bench_subparser",
        "cmd_bench",
        "run_llm_benchmark",
        "run_media_benchmark",
        "sanitize_telemetry_paths",
        "apply_report_to_profile_yaml",
    ):
        assert hasattr(m2m_bench, required_export), f"Missing export {required_export}"

    # Verify top-level `dest="cmd"` in cli.py is NOT overwritten by `m2m bench image --cmd "..."`
    ap = argparse.ArgumentParser(prog="m2m")
    sub = ap.add_subparsers(dest="cmd", required=True)
    register_bench_subparser(sub)

    ns_llm = ap.parse_args(
        [
            "bench",
            "llm",
            "--url",
            "http://127.0.0.1:8000/v1",
            "--slug",
            "qwen4-35b-a3b",
            "--mode",
            "full",
            "--ctx-list",
            "1024,4096,16384,32768,65536",
            "--concurrency",
            "4",
            "--thinking",
        ]
    )
    assert ns_llm.cmd == "bench"
    assert ns_llm.bench_modality == "llm"
    assert ns_llm.thinking is True

    ns_img = ap.parse_args(
        ["bench", "image", "--slug", "flux2-klein-9b", "--cmd", "mflux-generate --steps 4", "--runs", "2", "--seed", "42"]
    )
    assert ns_img.cmd == "bench"
    assert ns_img.bench_modality == "image"
    assert ns_img.media_cmd == "mflux-generate --steps 4"

    ns_vid = ap.parse_args(
        ["bench", "video", "--slug", "wan2.2-t2v-a14b", "--cmd", "mlx-video --frames 49", "--output-video", "out.mp4"]
    )
    assert ns_vid.cmd == "bench"
    assert ns_vid.bench_modality == "video"
    assert ns_vid.media_cmd == "mlx-video --frames 49"
    assert ns_vid.output_video == "out.mp4"


def test_prompts_uuid_cache_busting_and_64k_non_repetitive_corpus() -> None:
    seen_nonces: set[str] = set()
    for tid in BENCH_TASKS:
        p1, n1 = build_task_prompt(tid)
        p2, n2 = build_task_prompt(tid)
        assert n1 != n2
        assert len(n1) == 32
        assert n1 in p1
        seen_nonces.update((n1, n2))
    assert len(seen_nonces) == len(BENCH_TASKS) * 2

    corpus = get_calibration_corpus()
    assert len(corpus) >= 560_000
    # Verify non-repetitive structure passes n-gram loop checks across distant windows
    assert detect_ngram_loop(corpus[:8000])["loop_detected"] is False
    assert detect_ngram_loop(corpus[250_000:258_000])["loop_detected"] is False


def test_quality_ngram_loop_detector_smoke_and_wav(tmp_path: Path) -> None:
    clean_code = (
        "def binary_search_calibration(lo: int, hi: int, target: int) -> int:\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if mid < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n"
    )
    assert detect_ngram_loop(clean_code)["loop_detected"] is False

    repeated_phrase = " ".join(["the quantized kv cache collapsed into a repeating state"] * 6)
    loop_res = detect_ngram_loop(repeated_phrase)
    assert loop_res["loop_detected"] is True
    assert loop_res["max_ngram_repeats"] >= 4

    # Regression (E-012): long healthy Rust/Python code with high 4-gram diversity (u4 > 0.85)
    # where a standard 8-token signature/guard pattern recurs 4 times far apart must NOT false-positive.
    boilerplate = "let mut guard = self.buckets.lock().unwrap()"
    unique_sections = [
        f"fn stage_{i}_handler(req_{i}: Request{i}, cfg_{i}: Config{i}) -> Result<Metric{i}, Err{i}> {{\n"
        f"    {boilerplate};\n"
        + "    "
        + " ".join(f"sym_{i}_{j} = compute_{i}_{j}(alpha_{i}_{j}, beta_{i}_{j});" for j in range(28))
        + "\n    Ok(finalize_" + str(i) + "())\n}\n"
        for i in range(4)
    ]
    dispersed_code = "\n".join(unique_sections)
    dispersed_res = detect_ngram_loop(dispersed_code)
    assert dispersed_res["unique_4gram_ratio"] > 0.85
    assert dispersed_res["loop_detected"] is False

    # Genuine concentrated tail loop appended after healthy code must STILL be caught immediately.
    tail_loop_code = dispersed_code + "\n" + " ".join(["retry lock acquisition failed waiting for mutex guard"] * 5)
    assert detect_ngram_loop(tail_loop_code)["loop_detected"] is True

    batch = evaluate_batch_loop_rate([clean_code, repeated_phrase])
    assert batch["passed"] is False
    assert batch["looped_count"] == 1
    assert batch["ngram_loop_rate"] == 50.0

    smoke_ok = evaluate_smoke_checks(
        {
            "math_exact": "34,196",
            "python_fib": "def fib(n): return n",
            "logic_age": "He is 18.",
        }
    )
    assert smoke_ok["passed"] is True
    assert len(STANDARD_LLM_CHECKS) == 3

    wav_file = tmp_path / "tone.wav"
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        samples = [int(8000 * math.sin(2.0 * math.pi * 440.0 * i / 16000.0)) for i in range(1600)]
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    wstats = inspect_wav_stats(str(wav_file))
    assert wstats["sample_rate"] == 16000
    assert wstats["clipped"] is False
    assert float(wstats["rms"]) > 0.1


def test_sampler_025s_vm_stat_and_pmset_thermal() -> None:
    vm_txt = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               120400.\n"
        "Pages active:                             410200.\n"
        "Pages wired down:                        1820000.\n"
        "Pages occupied by compressor:              12000.\n"
        "Pageouts:                                      0.\n"
        "Swapins:                                       0.\n"
        "Swapouts:                                     14.\n"
    )
    parsed_vm = parse_vm_stat(vm_txt)
    assert parsed_vm["page_size"] == 16384
    assert parsed_vm["swapouts"] == 14
    assert round(float(parsed_vm["wired_gb"]), 2) == round(1820000 * 16384 / 1e9, 2)

    assert parse_pmset_therm("Note: No thermal warning level has been recorded")["thermal_state"] == "nominal"
    fair = parse_pmset_therm("CPU_Scheduler_Limit = 100\nCPU_Speed_Limit = 84\n")
    assert fair["thermal_state"] == "fair"
    assert fair["throttled"] is True
    serious = parse_pmset_therm("CPU_Speed_Limit = 62\n")
    assert serious["thermal_state"] == "serious"

    # Test 0.25s sampler delta & worst-thermal tracking
    vm_seq = iter(
        [
            {"wired_gb": 12.0, "swapouts": 100, "pageouts": 5},
            {"wired_gb": 18.4, "swapouts": 100, "pageouts": 5},
            {"wired_gb": 29.75, "swapouts": 103, "pageouts": 6},
            {"wired_gb": 21.0, "swapouts": 103, "pageouts": 6},
        ]
    )
    therm_seq = iter(
        [
            {"thermal_state": "nominal", "cpu_speed_limit": 100},
            {"thermal_state": "nominal", "cpu_speed_limit": 100},
            {"thermal_state": "fair", "cpu_speed_limit": 88},
            {"thermal_state": "nominal", "cpu_speed_limit": 100},
        ]
    )
    last_vm = {"wired_gb": 21.0, "swapouts": 103, "pageouts": 6}
    last_th = {"thermal_state": "nominal", "cpu_speed_limit": 100}

    sampler = WiredMemorySampler(
        vm_stat_fn=lambda: next(vm_seq, last_vm),
        rss_fn=lambda _pid: 4.5,
        therm_fn=lambda: next(therm_seq, last_th),
    )
    assert sampler.interval_s == 0.25
    with sampler:
        time.sleep(0.05)
    snap = sampler.snapshot()
    assert snap["peak_wired_gb"] == 29.75
    assert snap["swapouts_delta"] == 3
    assert snap["thermal_state"] == "fair"
    assert snap["min_cpu_speed_limit"] == 88

    # Cooldown helper pauses until thermal returns to nominal
    cd_states = iter(
        [
            {"thermal_state": "serious", "cpu_speed_limit": 65},
            {"thermal_state": "fair", "cpu_speed_limit": 85},
            {"thermal_state": "nominal", "cpu_speed_limit": 100},
        ]
    )
    slept: list[float] = []
    cd_res = maybe_cooldown_if_throttled(
        max_wait_s=5.0,
        poll_interval_s=0.5,
        therm_fn=lambda: next(cd_states, {"thermal_state": "nominal"}),
        sleep_fn=lambda s: slept.append(s),
    )
    assert cd_res["initial_state"] == "serious"
    assert cd_res["final_state"] == "nominal"
    assert len(slept) == 2


def test_sanitize_telemetry_paths_rewrites_host_and_forbidden_terms() -> None:
    users_prefix = "/" + "Users" + "/rental_host_09"
    private_users = "/private/" + "Users" + "/lab_box"
    forbidden_sample = FORBIDDEN_INTERNAL_TERMS[0]

    dirty = {
        "cmd": f"omlx serve --model-dir {users_prefix}/Models/qwen4 --cache {private_users}/cache",
        "home_ref": str(Path.home() / "bench_logs" / "run1.jsonl"),
        "linux_ref": "/home/runner/weights/model.gguf",
        "internal": f"node={forbidden_sample} cluster_ip={FORBIDDEN_INTERNAL_TERMS[1]}",
        "nested": [f"{users_prefix}"],
    }
    cleaned = sanitize_telemetry_paths(dirty)
    dumped = json.dumps(cleaned)

    assert "rental_host_09" not in dumped
    assert "lab_box" not in dumped
    assert "/home/runner/" not in dumped
    assert "<M2M_WORK>/Models/qwen4" in cleaned["cmd"]
    assert "<M2M_WORK>/cache" in cleaned["cmd"]
    assert "<M2M_WORK>/bench_logs/run1.jsonl" in cleaned["home_ref"]
    assert cleaned["nested"] == ["<M2M_WORK>"]
    for term in FORBIDDEN_INTERNAL_TERMS:
        assert term.lower() not in dumped.lower()


# ---------------------------------------------------------------------------
# 2. Speculative First-Chunk, Thinking TTFT, ±2% Calibration & Full LLM Tests
# ---------------------------------------------------------------------------


def test_speculative_first_chunk_and_no_sse_usage_tokenize_fallback() -> None:
    # Omit SSE `usage` completely: runner MUST query /tokenize and NEVER count SSE chunks!
    state = _MockBenchState(
        chars_per_token=2.5,
        first_emit_tokens=4,
        tokens_per_chunk=4,
        emit_sse_usage=False,
        enable_tokenize=True,
        prefill_delay_s=0.02,
        chunk_delay_s=0.008,
    )
    srv, url = _make_mock_sse_server(state)
    try:
        v1_base = url
        root_base = url[:-3]
        client = _opener(v1_base)
        tok = _ServerTokenizer(v1_base, root_base, "qwen4-35b-a3b-mock", client, 10.0)
        res = stream_chat_completion(
            v1_base=v1_base,
            client=client,
            tokenizer=tok,
            model_id="qwen4-35b-a3b-mock",
            messages=[{"role": "user", "content": "Implement merge sort in Python."}],
            max_tokens=36,
            temperature=0.0,
            timeout=10.0,
        )
        # 36 tokens across ~9 chunks (4 tokens/chunk): completion_tokens MUST be ~36, NOT 9 chunks!
        assert res["completion_token_source"] == "tokenize_endpoint"
        assert res["completion_tokens"] > res["stream_non_empty_chunks"] * 2
        assert res["first_emit_tokens"] == 4
        assert res["first_emit_source"] == "tokenize_first_chunk"

        expected_tg = round(
            (res["completion_tokens"] - res["first_emit_tokens"])
            / (res["t_last_non_empty"] - res["t_first_non_empty"]),
            2,
        )
        assert abs(res["tg_tok_s"] - expected_tg) <= 0.05
    finally:
        srv.shutdown()
        srv.server_close()


def test_refuses_chunk_counting_when_both_usage_and_tokenize_missing() -> None:
    state = _MockBenchState(emit_sse_usage=False, enable_tokenize=False)
    srv, url = _make_mock_sse_server(state)
    try:
        client = _opener(url)
        tok = _ServerTokenizer(url, url[:-3], "qwen4-35b-a3b-mock", client, 5.0)
        with pytest.raises(RuntimeError, match="forbids counting SSE chunks"):
            stream_chat_completion(
                v1_base=url,
                client=client,
                tokenizer=tok,
                model_id="qwen4-35b-a3b-mock",
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=16,
            )
    finally:
        srv.shutdown()
        srv.server_close()


def test_thinking_model_ttft_and_auto_2048_budget_expansion() -> None:
    state = _MockBenchState(
        thinking_mode=True,
        first_emit_tokens=4,
        prefill_delay_s=0.015,
        chunk_delay_s=0.025,
    )
    srv, url = _make_mock_sse_server(state)
    try:
        zero_swap_sampler = WiredMemorySampler(
            vm_stat_fn=lambda: {"wired_gb": 18.2, "swapouts": 0, "pageouts": 0},
            rss_fn=lambda _p: 1.2,
            therm_fn=lambda: {"thermal_state": "nominal", "cpu_speed_limit": 100},
        )
        rep = run_llm_benchmark(
            url=url,
            slug="qwen4-35b-a3b",
            mode="quick",
            ctx_list=[1024],
            max_tokens=384,  # default 384 -> must auto-expand to 2048 on detecting reasoning_content!
            thinking=False,
            sampler=zero_swap_sampler,
        )
        assert rep["auto_expanded_thinking"] is True
        assert rep["bench_env"]["max_tokens"] == 2048
        first_task = rep["tasks_greedy"]["code_py"]
        assert first_task["reasoning_tokens"] > 0
        assert first_task["content_tokens"] > 0
        # TTFT occurred on first reasoning_content delta (~15ms), well before content delta (~65ms+)
        assert first_task["ttft_s"] < 0.06
    finally:
        srv.shutdown()
        srv.server_close()


def test_binary_search_prompt_calibration_within_2pct_without_tokenize() -> None:
    # Disable /tokenize and use 2.25 chars/token so initial 3.8 chars/token guess is +68% off!
    state = _MockBenchState(chars_per_token=2.25, enable_tokenize=False, prefill_delay_s=0.002, chunk_delay_s=0.001)
    srv, url = _make_mock_sse_server(state)
    try:
        client = _opener(url)
        tok = _ServerTokenizer(url, url[:-3], "qwen4-35b-a3b-mock", client, 10.0)
        for target in (1024, 4096, 16384):
            cal = calibrate_and_measure_context_tier(
                target_tokens=target,
                v1_base=url,
                client=client,
                tokenizer=tok,
                model_id="qwen4-35b-a3b-mock",
                decode_max_tokens=24,
            )
            assert cal["within_tolerance"] is True
            assert cal["error_pct"] <= 2.0
            assert cal["cold_cache_violations"] == 0
            # Every probe must have used a distinct fresh UUID nonce
            nonces = [p["nonce"] for p in cal["probes"]]
            assert len(nonces) == len(set(nonces))
    finally:
        srv.shutdown()
        srv.server_close()


def test_full_mode_llm_bench_turn2_warm_c4_emit_and_update_yaml(tmp_path: Path) -> None:
    state = _MockBenchState(
        chars_per_token=2.6,
        first_emit_tokens=4,
        tokens_per_chunk=6,
        prefill_delay_s=0.025,
        warm_prefill_delay_s=0.002,
        chunk_delay_s=0.002,
    )
    srv, url = _make_mock_sse_server(state)
    try:
        out_json = tmp_path / "report_full.json"
        raw_jsonl = tmp_path / "telemetry.sanitized.jsonl"
        cand_yaml = tmp_path / "m1-max-64g-cand-v2.yaml"

        sampler = WiredMemorySampler(
            vm_stat_fn=lambda: {"wired_gb": 28.4, "swapouts": 10, "pageouts": 0},
            rss_fn=lambda _p: 2.1,
            therm_fn=lambda: {"thermal_state": "nominal", "cpu_speed_limit": 100},
        )
        rep = run_llm_benchmark(
            url=url,
            slug="qwen4-35b-a3b",
            mode="full",
            ctx_list="1024,4096,16384,32768,65536",
            concurrency=4,
            out_path=out_json,
            raw_jsonl_path=raw_jsonl,
            emit_yaml_path=cand_yaml,
            engine="oMLX 0.8.6rc2",
            quantization="oQ4h-mtp FP16 + DFlash2 Q4",
            hf_repo="mlx-community/Qwen4-35B-A3B-oQ4h-mtp",
            hf_revision="a1b2c3d4e5f60123456789abcdef0123456789ab",
            chip="Apple M1 Max (24-core GPU)",
            ram_gb=64,
            gpu_cores=24,
            launch_cmd="omlx serve --model-dir /" + "Users" + "/tester/Models/qwen4 --max-context 65536",
            sampler=sampler,
        )

        assert rep["bench_spec_version"] == "2.0"
        assert rep["evidence_tier"] == "lab-audited"
        assert rep["bench_env"]["cold_cache_violations"] == 0
        assert rep["bench_env"]["swapouts_delta"] == 0
        assert rep["bench_env"]["prompt_token_tolerance_pct"] <= 2.0
        assert len(rep["evidence_sha256"]) == 64
        assert out_json.is_file()
        assert raw_jsonl.is_file()

        m = rep["metrics"]
        assert set(m["tg_by_task"].keys()) == set(BENCH_TASKS)
        for ctx_k in ("1k", "4k", "16k", "32k", "64k"):
            assert m[f"pp_{ctx_k}_tok_s"] > 0
            assert m[f"tg_{ctx_k}_tok_s"] > 0
        assert m["ttft_1k_s"] > 0
        assert m["ttft_4k_s"] > 0
        assert m["tg_batch4_tok_s"] > 0
        assert m["draft_accept_tokens"] == 3.2
        # Turn-2 warm cache reuse on 16K must be faster than cold 16K prefill
        assert m["ttft_warm_reuse_ms"] < m["ttft_16k_s"] * 1000.0
        assert rep["turn2_warm_reuse"]["cached_tokens"] > 10000
        assert rep["sampling_verification"] is not None

        # Verify --emit-yaml produces a 100% schema-valid & OCP-gate-valid v2.0 profile with sanitized paths
        emitted_doc = yaml.safe_load(cand_yaml.read_text(encoding="utf-8"))
        assert "<M2M_WORK>/Models/qwen4" in emitted_doc["recipe"]["launch_cmd"]
        assert "tester" not in cand_yaml.read_text(encoding="utf-8")
        assert validate_profile(emitted_doc, "llm", cand_yaml) == []
        assert validate_ocp_gates(emitted_doc, "llm", cand_yaml) == []

        # Verify --update-profile preserves existing ID, baselines, ablation_steps & notes while refreshing v2.0 metrics
        existing_path = tmp_path / "m1-max-64g-existing-daily.yaml"
        existing_doc = {
            "profile_id": "m1-max-64g-existing-daily",
            "chip": "Apple M1 Max (24-core GPU)",
            "gpu_cores": 24,
            "ram_gb": 64,
            "requires_sudo": False,
            "engine": "oMLX 0.8.5",
            "quantization": "oQ4h-mtp FP16",
            "mode": "table-offload",
            "tier_recommended": True,
            "role_tag": "daily-best",
            "notes": "Preserved engineering notes across in-place upgrade.",
            "metrics": {"pp_4k_tok_s": 500.0, "tg_peak_tok_s": 50.0, "peak_wired_gb": 30.0},
            "baselines": {
                "stock": {"tg_avg_tok_s": 40.0, "pp_4k_tok_s": 420.0, "source": "llama.cpp stock Q4_K_M"},
                "controlled": {"tg_avg_tok_s": 48.0, "pp_4k_tok_s": 470.0, "source": "oMLX single-step"},
            },
            "ablation_steps": [
                {
                    "step": "1. Stock",
                    "layer": "stock",
                    "public_stage_key": "stock_baseline",
                    "tg_avg_tok_s": 40.0,
                    "pp_4k_tok_s": 420.0,
                    "peak_wired_gb": 31.0,
                    "swapouts": 0,
                },
                {
                    "step": "2. Tuned",
                    "layer": "speculative",
                    "public_stage_key": "speculative_decoding",
                    "tg_avg_tok_s": 50.0,
                    "pp_4k_tok_s": 500.0,
                    "peak_wired_gb": 30.0,
                    "swapouts": 0,
                },
            ],
            "quality_check": {"passed": True, "summary": "legacy 3/3"},
            "recipe": {"launch_cmd": "omlx serve --max-context 65536"},
        }
        existing_path.write_text(yaml.safe_dump(existing_doc, sort_keys=False), encoding="utf-8")

        updated_doc = apply_report_to_profile_yaml(rep, existing_path, in_place=True)
        reloaded = yaml.safe_load(existing_path.read_text(encoding="utf-8"))
        assert reloaded["profile_id"] == "m1-max-64g-existing-daily"
        assert reloaded["bench_spec_version"] == "2.0"
        assert reloaded["notes"] == "Preserved engineering notes across in-place upgrade."
        assert reloaded["metrics"]["tg_avg_tok_s"] == m["tg_avg_tok_s"]
        assert reloaded["metrics"]["speedup_vs_stock"] == round(m["tg_avg_tok_s"] / 40.0, 2)
        assert reloaded["metrics"]["speedup_vs_controlled"] == round(m["tg_avg_tok_s"] / 48.0, 2)
        assert reloaded["ablation_steps"][-1]["tg_avg_tok_s"] == m["tg_avg_tok_s"]
        assert reloaded["bench_env"]["evidence_sha256"] == rep["evidence_sha256"]
        assert validate_profile(updated_doc, "llm", existing_path) == []
        assert validate_ocp_gates(updated_doc, "llm", existing_path) == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_cmd_bench_rejects_cold_cache_violation() -> None:
    state = _MockBenchState(force_cached_tokens=128, prefill_delay_s=0.002, chunk_delay_s=0.001)
    srv, url = _make_mock_sse_server(state)
    try:
        ap = argparse.ArgumentParser(prog="m2m")
        sub = ap.add_subparsers(dest="cmd", required=True)
        register_bench_subparser(sub)
        args = ap.parse_args(["bench", "llm", "--url", url, "--slug", "qwen4-35b-a3b", "--mode", "quick"])
        rc = cmd_bench(args)
        assert rc == 1
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 3. Pure-Stdlib Image & Video Cold/Warm Split & Artifact Fidelity Tests
# ---------------------------------------------------------------------------


def test_image_and_video_artifact_fidelity_gates(tmp_path: Path) -> None:
    good_png = write_test_png(tmp_path / "valid.png", width=48, height=32, blank=False)
    info_png = inspect_image_artifact(good_png)
    assert info_png["valid"] is True
    assert info_png["resolution"] == "48x32"
    assert info_png["pixel_std"] > 20.0
    assert len(info_png["sha256"]) == 64

    blank_png = write_test_png(tmp_path / "blank.png", width=32, height=32, blank=True)
    info_blank = inspect_image_artifact(blank_png)
    assert info_blank["pixel_std"] == 0.0
    assert info_blank["valid"] is False

    good_mp4 = write_test_mp4(tmp_path / "valid.mp4", width=832, height=448, num_frames=12, fps=24, with_audio=True)
    info_mp4 = inspect_video_artifact(good_mp4)
    assert info_mp4["valid"] is True
    assert info_mp4["has_video_track"] is True
    assert info_mp4["has_audio_track"] is True
    assert info_mp4["audio_non_empty"] is True
    assert info_mp4["frame_count"] == 12
    assert info_mp4["resolution"] == "832x448"
    assert info_mp4["motion_diff"] > 0.0

    frozen_mp4 = write_test_mp4(tmp_path / "frozen.mp4", num_frames=8, frozen_frames=True, with_audio=False)
    info_frozen = inspect_video_artifact(frozen_mp4)
    assert info_frozen["motion_diff"] == 0.0
    assert info_frozen["valid"] is False


def test_media_benchmark_cold_e2e_and_resident_warm_modes(tmp_path: Path) -> None:
    # 1. Helper generator script written into tmp_path
    gen_script = tmp_path / "gen_media.py"
    gen_script.write_text(
        "import pathlib, struct, sys, time, zlib\n"
        "mode, out_p, delay_s = sys.argv[1], pathlib.Path(sys.argv[2]), float(sys.argv[3])\n"
        "time.sleep(delay_s)\n"
        "def chunk(t, d):\n"
        "    return struct.pack('>I4s', len(d), t) + d + struct.pack('>I', zlib.crc32(t + d) & 0xFFFFFFFF)\n"
        "if mode == 'png':\n"
        "    w, h = 24, 24\n"
        "    rows = b''.join(b'\\x00' + bytes(((x * 17 + y * 31 + c * 53) & 0xFF) for x in range(w) for c in range(3)) for y in range(h))\n"
        "    out_p.write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))\n",
        encoding="utf-8",
    )

    out_png = tmp_path / "cold_out.png"
    cand_img_yaml = tmp_path / "m4-16g-mflux-cold.yaml"
    sampler_a = WiredMemorySampler(
        vm_stat_fn=lambda: {"wired_gb": 9.8, "swapouts": 0, "pageouts": 0},
        rss_fn=lambda _p: 0.8,
        therm_fn=lambda: {"thermal_state": "nominal", "cpu_speed_limit": 100},
    )

    # Case A: CLI single-shot mode -> timing_mode == 'cold_e2e' with warm_gen_s == cold_e2e_s
    cmd_cold = f"{sys.executable} {gen_script} png {{output}} 0.03 --steps 4"
    rep_cold = run_media_benchmark(
        "image",
        slug="flux2-klein-9b",
        cmd=cmd_cold,
        runs=2,
        seed=42,
        output_image=out_png,
        emit_yaml_path=cand_img_yaml,
        chip="Apple M4",
        ram_gb=16,
        quantization="mflux 4-bit",
        sampler=sampler_a,
    )
    assert rep_cold["timing_mode"] == "cold_e2e"
    assert rep_cold["metrics"]["warm_gen_s"] == rep_cold["metrics"]["cold_e2e_s"]
    assert rep_cold["metrics"]["gen_s"] == rep_cold["metrics"]["cold_e2e_s"]
    assert rep_cold["metrics"]["steps"] == 4
    emitted_cold = yaml.safe_load(cand_img_yaml.read_text(encoding="utf-8"))
    assert validate_profile(emitted_cold, "image", cand_img_yaml) == []

    # Case B: Resident HTTP warm endpoint -> timing_mode == 'resident_warm' with warm_gen_s < cold_e2e_s
    png_bytes_cache = out_png.read_bytes()

    class ResidentHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            time.sleep(0.005)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png_bytes_cache)))
            self.end_headers()
            self.wfile.write(png_bytes_cache)

    res_srv = ThreadingHTTPServer(("127.0.0.1", 0), ResidentHandler)
    res_port = res_srv.server_address[1]
    threading.Thread(target=res_srv.serve_forever, daemon=True).start()
    try:
        warm_png = tmp_path / "warm_out.png"
        cand_warm_yaml = tmp_path / "m4-max-36g-resident.yaml"
        sampler_b = WiredMemorySampler(
            vm_stat_fn=lambda: {"wired_gb": 11.2, "swapouts": 0, "pageouts": 0},
            rss_fn=lambda _p: 0.9,
            therm_fn=lambda: {"thermal_state": "nominal", "cpu_speed_limit": 100},
        )
        rep_warm = run_media_benchmark(
            "image",
            slug="flux2-klein-9b",
            cmd=f"{sys.executable} {gen_script} png {{output}} 0.08 --steps 4",
            runs=2,
            seed=42,
            output_image=warm_png,
            resident_url=f"http://127.0.0.1:{res_port}/generate",
            emit_yaml_path=cand_warm_yaml,
            chip="Apple M4 Max",
            ram_gb=36,
            quantization="Draw Things i8x",
            sampler=sampler_b,
        )
        assert rep_warm["timing_mode"] == "resident_warm"
        assert rep_warm["metrics"]["warm_gen_s"] < rep_warm["metrics"]["cold_e2e_s"]
        assert rep_warm["metrics"]["gen_s"] == rep_warm["metrics"]["warm_gen_s"]
        emitted_warm = yaml.safe_load(cand_warm_yaml.read_text(encoding="utf-8"))
        assert validate_profile(emitted_warm, "image", cand_warm_yaml) == []
    finally:
        res_srv.shutdown()
        res_srv.server_close()

    # Case C: Video benchmark + --emit-yaml validation
    premade_mp4 = write_test_mp4(tmp_path / "template.mp4", width=832, height=480, num_frames=16, fps=24)
    cp_video_script = tmp_path / "emit_vid.py"
    cp_video_script.write_text(
        "import pathlib, shutil, sys, time\n"
        "time.sleep(0.01)\n"
        "shutil.copyfile(sys.argv[1], sys.argv[2])\n",
        encoding="utf-8",
    )
    out_mp4 = tmp_path / "video_out.mp4"
    cand_vid_yaml = tmp_path / "m1-max-64g-video-v2.yaml"
    sampler_c = WiredMemorySampler(
        vm_stat_fn=lambda: {"wired_gb": 14.5, "swapouts": 0, "pageouts": 0},
        rss_fn=lambda _p: 1.1,
        therm_fn=lambda: {"thermal_state": "nominal", "cpu_speed_limit": 100},
    )
    rep_vid = run_media_benchmark(
        "video",
        slug="wan2.2-t2v-a14b",
        cmd=f"{sys.executable} {cp_video_script} {premade_mp4} {{output}} --steps 8",
        runs=2,
        output_video=out_mp4,
        emit_yaml_path=cand_vid_yaml,
        chip="Apple M1 Max",
        ram_gb=64,
        quantization="Draw Things i4x",
        sampler=sampler_c,
    )
    assert rep_vid["metrics"]["frames"] == 16
    assert rep_vid["bench_env"]["audio_non_empty"] is True
    emitted_vid = yaml.safe_load(cand_vid_yaml.read_text(encoding="utf-8"))
    assert validate_profile(emitted_vid, "video", cand_vid_yaml) == []


def test_infer_output_path_ignores_unexpanded_placeholders() -> None:
    from model2metal.bench.media_runner import _infer_output_path_from_cmd

    assert _infer_output_path_from_cmd("mflux-generate --steps 8 --output {output}", "image") is None
    assert _infer_output_path_from_cmd("draw-things-cli generate -o {output}", "image") is None
    assert _infer_output_path_from_cmd("python run.py --out={output}", "video") is None
    assert _infer_output_path_from_cmd("python run.py --out-png {output}", "image") is None
    assert _infer_output_path_from_cmd("draw-things-cli generate -o /tmp/real_out.png", "image") == Path("/tmp/real_out.png")
    assert _infer_output_path_from_cmd("python run.py --out-mp4=/tmp/clip.mp4", "video") == Path("/tmp/clip.mp4")


# ---------------------------------------------------------------------------
# 6. XNU RUSAGE_INFO_V6 Kernel Footprint, Native Max Ctx & Isolated Phase B Probe
# ---------------------------------------------------------------------------


def test_cli_flags_for_kernel_footprint_and_max_ctx_probe() -> None:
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
            "--target-pid",
            "4242",
            "--probe-max-ctx",
            "--native-max-ctx",
            "262144",
            "--max-footprint-gib",
            "17.3",
        ]
    )
    assert ns.target_pid == 4242
    assert ns.probe_max_ctx is True
    assert ns.native_max_ctx == 262144
    assert ns.max_footprint_gib == pytest.approx(17.3)


def test_schema_native_max_ctx_validation_and_all_11_llm_metas() -> None:
    from model2metal.schema import validate_meta

    repo_root = Path(__file__).resolve().parent.parent
    llm_metas = sorted((repo_root / "models" / "llm").glob("*/meta.yaml"))
    assert len(llm_metas) == 11
    for mp in llm_metas:
        doc = yaml.safe_load(mp.read_text(encoding="utf-8"))
        assert isinstance(doc.get("native_max_ctx"), int) and doc["native_max_ctx"] >= 131072, (
            f"{mp} missing valid native_max_ctx"
        )
        assert validate_meta(doc, mp) == []

    # Invalid native_max_ctx values MUST be rejected
    sample_path = llm_metas[0]
    base_doc = yaml.safe_load(sample_path.read_text(encoding="utf-8"))
    for bad_val in (1024, 0, -4096, True, "131072"):
        bad_doc = dict(base_doc, native_max_ctx=bad_val)
        errs = validate_meta(bad_doc, sample_path)
        assert any("native_max_ctx" in e for e in errs), f"Expected error for native_max_ctx={bad_val!r}"


def test_phase_b_isolated_max_ctx_probe_never_contaminates_stage_a(tmp_path: Path) -> None:
    """Phase B probe advances 64K -> 128K on pass and discards 256K swapout/error without tainting Stage A."""
    state = _MockBenchState(
        chars_per_token=3.2,
        first_emit_tokens=12,
        tokens_per_chunk=4,
        prefill_delay_s=0.001,
        warm_prefill_delay_s=0.001,
        chunk_delay_s=0.001,
    )
    srv, url = _make_mock_sse_server(state)
    try:
        gib = 1024 ** 3
        stage_a_sampler = WiredMemorySampler(
            pid=9001,
            interval_s=0.05,
            vm_stat_fn=lambda: {
                "valid": True,
                "page_size": 16384,
                "wired_bytes": int(14.0e9),
                "wired_gb": 14.0,
                "swapouts": 0,
                "pageouts": 0,
                "compressed_bytes": 100 * 1024 * 1024,
            },
            rss_fn=lambda _p: 1.5,
            therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
            rusage_fn=lambda p: {
                "valid": True,
                "pid": p,
                "ri_phys_footprint": int(13.0 * gib),
                "ri_interval_max_phys_footprint": int(13.2 * gib),
                "ri_lifetime_max_phys_footprint": int(13.2 * gib),
                "ri_diskio_bytesread": 50 * 1024 * 1024,
            },
            tree_pids_fn=lambda root: [root],
            reset_interval_fn=lambda _p: True,
        )

        # Probe 1 (131072): 0 swap, 15.8 GiB <= 17.3 GiB -> PASS
        # Probe 2 (262144): swapouts jumps 0 -> 1500 -> FAIL (must be discarded!)
        probe_calls = {"n": 0}

        def _probe_factory() -> WiredMemorySampler:
            probe_calls["n"] += 1
            idx = probe_calls["n"]
            if idx == 1:
                return WiredMemorySampler(
                    pid=9001,
                    interval_s=0.05,
                    vm_stat_fn=lambda: {
                        "valid": True,
                        "page_size": 16384,
                        "wired_bytes": int(16.2e9),
                        "wired_gb": 16.2,
                        "swapouts": 0,
                        "pageouts": 0,
                        "compressed_bytes": 120 * 1024 * 1024,
                    },
                    rss_fn=lambda _p: 1.8,
                    therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
                    rusage_fn=lambda p: {
                        "valid": True,
                        "pid": p,
                        "ri_phys_footprint": int(15.5 * gib),
                        "ri_interval_max_phys_footprint": int(15.8 * gib),
                        "ri_lifetime_max_phys_footprint": int(15.8 * gib),
                        "ri_diskio_bytesread": 55 * 1024 * 1024,
                    },
                    tree_pids_fn=lambda root: [root],
                    reset_interval_fn=lambda _p: True,
                )
            # Tier 262144 triggers swapouts!
            sw_seq = iter([0, 0, 1500, 1500])
            return WiredMemorySampler(
                pid=9001,
                interval_s=0.05,
                vm_stat_fn=lambda: {
                    "valid": True,
                    "page_size": 16384,
                    "wired_bytes": int(21.0e9),
                    "wired_gb": 21.0,
                    "swapouts": next(sw_seq, 1500),
                    "pageouts": 0,
                    "compressed_bytes": 900 * 1024 * 1024,
                },
                rss_fn=lambda _p: 2.0,
                therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
                rusage_fn=lambda p: {
                    "valid": True,
                    "pid": p,
                    "ri_phys_footprint": int(19.5 * gib),
                    "ri_interval_max_phys_footprint": int(19.9 * gib),
                    "ri_lifetime_max_phys_footprint": int(19.9 * gib),
                    "ri_diskio_bytesread": 90 * 1024 * 1024,
                },
                tree_pids_fn=lambda root: [root],
                reset_interval_fn=lambda _p: True,
            )

        rep = run_llm_benchmark(
            url=url,
            slug="qwen3.6-35b-a3b",
            mode="quick",
            ctx_list="4096,65536",
            max_tokens=32,
            target_pid=9001,
            probe_max_ctx=True,
            native_max_ctx=262144,
            max_footprint_gib=17.3,
            probe_sampler_factory=_probe_factory,
            sampler=stage_a_sampler,
            cooldown_on_throttle=False,
        )

        # Stage A remains 100% certified and uncontaminated despite 256K swapping!
        assert rep["bench_env"]["swapouts_delta"] == 0
        assert rep["quality_check"]["passed"] is True
        assert rep["native_max_ctx"] == 262144
        assert rep["max_zero_swap_ctx"] == 131072
        assert "pp_128k_tok_s" in rep["metrics"]
        assert "pp_256k_tok_s" not in rep["metrics"]
        assert rep["metrics"]["peak_wired_gb"] == 16.2
        assert rep["max_ctx_probe"]["attempted_tiers"] == [131072, 262144]
        assert len(rep["max_ctx_probe"]["passed_tiers"]) == 1
        assert rep["max_ctx_probe"]["stopped_at_ctx"] == 262144
        assert "swapouts_detected" in rep["max_ctx_probe"]["stop_reason"]

        # Case 2: Footprint cap exceeded on first Phase B tier (128K) keeps Stage A at 64K
        stage_a_2 = WiredMemorySampler(
            pid=9002,
            interval_s=0.05,
            vm_stat_fn=lambda: {"valid": True, "wired_gb": 13.5, "swapouts": 0, "pageouts": 0},
            rss_fn=lambda _p: 1.0,
            therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
            rusage_fn=lambda p: {
                "valid": True,
                "pid": p,
                "ri_phys_footprint": int(13.0 * gib),
                "ri_interval_max_phys_footprint": int(13.0 * gib),
                "ri_lifetime_max_phys_footprint": int(13.0 * gib),
                "ri_diskio_bytesread": 0,
            },
            tree_pids_fn=lambda root: [root],
            reset_interval_fn=lambda _p: True,
        )

        def _over_cap_factory() -> WiredMemorySampler:
            return WiredMemorySampler(
                pid=9002,
                interval_s=0.05,
                vm_stat_fn=lambda: {"valid": True, "wired_gb": 17.5, "swapouts": 0, "pageouts": 0},
                rss_fn=lambda _p: 1.0,
                therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
                rusage_fn=lambda p: {
                    "valid": True,
                    "pid": p,
                    "ri_phys_footprint": int(18.0 * gib),
                    "ri_interval_max_phys_footprint": int(18.1 * gib),
                    "ri_lifetime_max_phys_footprint": int(18.1 * gib),
                    "ri_diskio_bytesread": 0,
                },
                tree_pids_fn=lambda root: [root],
                reset_interval_fn=lambda _p: True,
            )

        rep2 = run_llm_benchmark(
            url=url,
            slug="qwen3.6-35b-a3b",
            mode="quick",
            ctx_list="4096,65536",
            max_tokens=32,
            target_pid=9002,
            probe_max_ctx=True,
            native_max_ctx=262144,
            max_footprint_gib=17.3,
            probe_sampler_factory=_over_cap_factory,
            sampler=stage_a_2,
            cooldown_on_throttle=False,
        )
        assert rep2["bench_env"]["swapouts_delta"] == 0
        assert rep2["quality_check"]["passed"] is True
        assert rep2["max_zero_swap_ctx"] == 65536
        assert "pp_128k_tok_s" not in rep2["metrics"]
        assert rep2["max_ctx_probe"]["stopped_at_ctx"] == 131072
        assert "footprint_limit_exceeded" in rep2["max_ctx_probe"]["stop_reason"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_media_runner_popen_enforces_max_footprint_gib(tmp_path: Path) -> None:
    """media_runner uses Popen + attach_pid and fails quality_check when max_footprint_gib is exceeded."""
    gen_script = tmp_path / "gen_img.py"
    gen_script.write_text(
        "import pathlib, struct, sys, time, zlib\n"
        "time.sleep(0.03)\n"
        "out_p = pathlib.Path(sys.argv[1])\n"
        "def chunk(t, d):\n"
        "    return struct.pack('>I4s', len(d), t) + d + struct.pack('>I', zlib.crc32(t + d) & 0xFFFFFFFF)\n"
        "w, h = 16, 16\n"
        "rows = b''.join(b'\\x00' + bytes(((x * 19 + y * 29 + c * 41) & 0xFF) for x in range(w) for c in range(3)) for y in range(h))\n"
        "out_p.write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))\n",
        encoding="utf-8",
    )
    gib = 1024 ** 3
    attached_pids: list[int] = []

    def _mock_rusage(p: int) -> dict[str, Any]:
        attached_pids.append(p)
        return {
            "valid": True,
            "pid": p,
            "ri_phys_footprint": int(12.2 * gib),
            "ri_interval_max_phys_footprint": int(12.4 * gib),
            "ri_lifetime_max_phys_footprint": int(12.4 * gib),
            "ri_diskio_bytesread": 64 * 1024 * 1024,
        }

    sampler = WiredMemorySampler(
        interval_s=0.05,
        vm_stat_fn=lambda: {"valid": True, "wired_gb": 11.0, "swapouts": 0, "pageouts": 0},
        rss_fn=lambda _p: 1.0,
        therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
        rusage_fn=_mock_rusage,
        tree_pids_fn=lambda root: [root],
        reset_interval_fn=lambda _p: True,
    )
    rep = run_media_benchmark(
        "image",
        slug="flux2-klein-9b",
        cmd=f"{sys.executable} {gen_script} {{output}}",
        runs=1,
        output_image=tmp_path / "out.png",
        chip="Apple M4",
        ram_gb=16,
        max_footprint_gib=11.5,
        sampler=sampler,
    )
    assert rep["quality_check"]["passed"] is False
    assert rep["bench_env"]["footprint_exceeded"] is True
    assert rep["memory_thermal_sampler"]["peak_true_footprint_gib"] == pytest.approx(12.4, rel=1e-3)
    # Child PID (not our current process PID) was attached and sampled via Popen!
    import os
    assert any(p != os.getpid() for p in attached_pids)

    # P1-1 & P1-2: Leading KEY=VAL runs shell=False, and missing rusage fails-closed when max_footprint_gib is set
    env_script = tmp_path / "gen_img_env.py"
    env_script.write_text(
        "import os, pathlib, struct, sys, zlib\n"
        "assert os.environ.get('M2M_TEST_ENV') == '1'\n"
        "out_p = pathlib.Path(sys.argv[1])\n"
        "def chunk(t, d):\n"
        "    return struct.pack('>I4s', len(d), t) + d + struct.pack('>I', zlib.crc32(t + d) & 0xFFFFFFFF)\n"
        "w, h = 16, 16\n"
        "rows = b''.join(b'\\x00' + bytes(((x * 19 + y * 29 + c * 41) & 0xFF) for x in range(w) for c in range(3)) for y in range(h))\n"
        "out_p.write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))\n",
        encoding="utf-8",
    )
    missing_ru_sampler = WiredMemorySampler(
        interval_s=0.05,
        vm_stat_fn=lambda: {"valid": True, "wired_gb": 8.0, "swapouts": 0, "pageouts": 0},
        rss_fn=lambda _p: 1.0,
        therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
        rusage_fn=lambda p: {"valid": False, "pid": p, "error": "EPERM"},
        tree_pids_fn=lambda root: [root],
        reset_interval_fn=lambda _p: False,
    )
    rep_fail_closed = run_media_benchmark(
        "image",
        slug="flux2-klein-9b",
        cmd=f"M2M_TEST_ENV=1 {sys.executable} {env_script} {{output}}",
        runs=1,
        output_image=tmp_path / "out_env.png",
        chip="Apple M4",
        ram_gb=16,
        max_footprint_gib=11.5,
        sampler=missing_ru_sampler,
    )
    assert rep_fail_closed["quality_check"]["passed"] is False
    assert rep_fail_closed["bench_env"]["footprint_exceeded"] is True


def test_phase_b_rejects_silent_prompt_truncation_without_polluting_stage_a() -> None:
    """P1-3: If server silently truncates prompt above 64K (within_tolerance=False), Stage B MUST stop cleanly."""

    class _TruncatingState(_MockBenchState):
        def count_tokens(self, text: str) -> int:
            raw = super().count_tokens(text)
            return min(raw, 65536)

    state = _TruncatingState(
        chars_per_token=3.2,
        first_emit_tokens=12,
        tokens_per_chunk=4,
        prefill_delay_s=0.001,
        warm_prefill_delay_s=0.001,
        chunk_delay_s=0.001,
    )
    srv, url = _make_mock_sse_server(state)
    try:
        gib = 1024 ** 3
        s_a = WiredMemorySampler(
            pid=9100,
            interval_s=0.05,
            vm_stat_fn=lambda: {"valid": True, "wired_gb": 12.0, "swapouts": 0, "pageouts": 0},
            rss_fn=lambda _p: 1.0,
            therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
            rusage_fn=lambda p: {
                "valid": True,
                "pid": p,
                "ri_phys_footprint": int(11.0 * gib),
                "ri_interval_max_phys_footprint": int(11.0 * gib),
                "ri_lifetime_max_phys_footprint": int(11.0 * gib),
                "ri_diskio_bytesread": 0,
            },
            tree_pids_fn=lambda r: [r],
            reset_interval_fn=lambda _p: True,
        )
        rep = run_llm_benchmark(
            url=url,
            slug="qwen3.6-35b-a3b",
            mode="quick",
            ctx_list="4096,65536",
            max_tokens=32,
            target_pid=9100,
            probe_max_ctx=True,
            native_max_ctx=262144,
            max_footprint_gib=17.3,
            probe_sampler_factory=lambda: WiredMemorySampler(
                pid=9100,
                interval_s=0.05,
                vm_stat_fn=lambda: {"valid": True, "wired_gb": 12.0, "swapouts": 0, "pageouts": 0},
                rss_fn=lambda _p: 1.0,
                therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
                rusage_fn=lambda p: {
                    "valid": True,
                    "pid": p,
                    "ri_phys_footprint": int(11.0 * gib),
                    "ri_interval_max_phys_footprint": int(11.0 * gib),
                    "ri_lifetime_max_phys_footprint": int(11.0 * gib),
                    "ri_diskio_bytesread": 0,
                },
                tree_pids_fn=lambda r: [r],
                reset_interval_fn=lambda _p: True,
            ),
            sampler=s_a,
            cooldown_on_throttle=False,
        )
        assert rep["quality_check"]["passed"] is True
        assert rep["max_zero_swap_ctx"] == 65536
        assert rep["bench_env"]["prompt_token_tolerance_pct"] <= 2.0
        assert "pp_128k_tok_s" not in rep["metrics"]
        assert rep["max_ctx_probe"]["stopped_at_ctx"] == 131072
        assert "prompt_tolerance_exceeded" in rep["max_ctx_probe"]["stop_reason"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_whitespace_only_content_falls_back_to_reasoning_for_smoke_and_loop_audit() -> None:
    """Trailing whitespace-only `content` (e.g. `\\n`) must not mask `reasoning_content` in smoke or loop audits."""
    # Case 1: Smoke answers appear in reasoning_content while content only has trailing "\n"
    state_ok = _MockBenchState(
        chars_per_token=3.2,
        first_emit_tokens=4,
        tokens_per_chunk=4,
        prefill_delay_s=0.001,
        warm_prefill_delay_s=0.001,
        chunk_delay_s=0.001,
        trailing_newline_only_content=True,
        loop_in_reasoning=False,
    )
    srv_ok, url_ok = _make_mock_sse_server(state_ok)
    try:
        sampler = WiredMemorySampler(
            interval_s=0.05,
            vm_stat_fn=lambda: {"valid": True, "wired_gb": 10.0, "swapouts": 0, "pageouts": 0},
            rss_fn=lambda _p: 1.0,
            therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
        )
        rep = run_llm_benchmark(
            url=url_ok,
            slug="qwen3.6-35b-a3b",
            mode="quick",
            ctx_list="4096",
            max_tokens=128,
            sampler=sampler,
            cooldown_on_throttle=False,
        )
        assert rep["quality_check"]["passed"] is True
        assert rep["quality_check"]["smoke"]["passed"] is True
        assert rep["bench_env"]["ngram_loop_rate"] == 0.0
    finally:
        srv_ok.shutdown()
        srv_ok.server_close()

    # Case 2: Degenerate n-gram loop in reasoning_content must NOT be hidden by a trailing "\n" in content
    state_loop = _MockBenchState(
        chars_per_token=3.2,
        first_emit_tokens=4,
        tokens_per_chunk=4,
        prefill_delay_s=0.001,
        warm_prefill_delay_s=0.001,
        chunk_delay_s=0.001,
        trailing_newline_only_content=True,
        loop_in_reasoning=True,
    )
    srv_loop, url_loop = _make_mock_sse_server(state_loop)
    try:
        sampler2 = WiredMemorySampler(
            interval_s=0.05,
            vm_stat_fn=lambda: {"valid": True, "wired_gb": 10.0, "swapouts": 0, "pageouts": 0},
            rss_fn=lambda _p: 1.0,
            therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
        )
        rep_loop = run_llm_benchmark(
            url=url_loop,
            slug="qwen3.6-35b-a3b",
            mode="quick",
            ctx_list="4096",
            max_tokens=128,
            sampler=sampler2,
            cooldown_on_throttle=False,
        )
        assert rep_loop["bench_env"]["ngram_loop_rate"] > 0.0
        assert rep_loop["quality_check"]["passed"] is False
    finally:
        srv_loop.shutdown()
        srv_loop.server_close()


def test_calibrate_max_prompt_tokens_prevents_native_ctx_overshoot_400() -> None:
    """`max_prompt_tokens` guard prevents +0.4% overshoot HTTP 400 at `native_max_ctx` in Stage B and recovers from initial 400."""
    # Server strictly enforces native_max_ctx = 131072 with NO /tokenize endpoint
    state = _MockBenchState(
        chars_per_token=3.2,
        first_emit_tokens=12,
        tokens_per_chunk=4,
        enable_tokenize=False,
        prefill_delay_s=0.001,
        warm_prefill_delay_s=0.001,
        chunk_delay_s=0.001,
        max_prompt_tokens_hard_limit=131072,
    )
    srv, url = _make_mock_sse_server(state)
    try:
        v1_base = url
        client = _opener(v1_base)
        tok = _ServerTokenizer(v1_base, url[:-3], "qwen4-35b-a3b-mock", client, 10.0)

        # Direct call with slight +0.5% chars-per-token drift (3.216 vs true 3.200) must succeed without HTTP 400
        cal = calibrate_and_measure_context_tier(
            target_tokens=131072,
            v1_base=v1_base,
            client=client,
            tokenizer=tok,
            model_id="qwen4-35b-a3b-mock",
            decode_max_tokens=32,
            initial_chars_per_token=3.216,
            tolerance_ratio=0.02,
            timeout=10.0,
            max_prompt_tokens=131072 - 128,
        )
        assert cal["within_tolerance"] is True
        assert cal["prompt_tokens"] <= 131072 - 128
        assert cal["error_pct"] <= 2.0

        # Direct call with severe +6% initial guess drift hits HTTP 400 on attempt 1 and backs off cleanly
        cal_backoff = calibrate_and_measure_context_tier(
            target_tokens=131072,
            v1_base=v1_base,
            client=client,
            tokenizer=tok,
            model_id="qwen4-35b-a3b-mock",
            decode_max_tokens=32,
            initial_chars_per_token=3.40,
            tolerance_ratio=0.02,
            timeout=10.0,
            max_prompt_tokens=131072 - 128,
        )
        assert cal_backoff["within_tolerance"] is True
        assert cal_backoff["prompt_tokens"] <= 131072 - 128

        # End-to-end Stage B probe_max_ctx at native_max_ctx=131072 passes cleanly with zero HTTP 400 abort
        gib = 1024 ** 3
        s_a = WiredMemorySampler(
            pid=9200,
            interval_s=0.05,
            vm_stat_fn=lambda: {"valid": True, "wired_gb": 12.0, "swapouts": 0, "pageouts": 0},
            rss_fn=lambda _p: 1.0,
            therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
            rusage_fn=lambda p: {
                "valid": True,
                "pid": p,
                "ri_phys_footprint": int(11.0 * gib),
                "ri_interval_max_phys_footprint": int(11.0 * gib),
                "ri_lifetime_max_phys_footprint": int(11.0 * gib),
                "ri_diskio_bytesread": 0,
            },
            tree_pids_fn=lambda r: [r],
            reset_interval_fn=lambda _p: True,
        )
        rep = run_llm_benchmark(
            url=url,
            slug="qwen3.6-35b-a3b",
            mode="quick",
            ctx_list="4096,65536",
            max_tokens=32,
            target_pid=9200,
            probe_max_ctx=True,
            native_max_ctx=131072,
            max_footprint_gib=20.0,
            probe_sampler_factory=lambda: WiredMemorySampler(
                pid=9200,
                interval_s=0.05,
                vm_stat_fn=lambda: {"valid": True, "wired_gb": 12.0, "swapouts": 0, "pageouts": 0},
                rss_fn=lambda _p: 1.0,
                therm_fn=lambda: {"valid": True, "thermal_state": "nominal", "cpu_speed_limit": 100},
                rusage_fn=lambda p: {
                    "valid": True,
                    "pid": p,
                    "ri_phys_footprint": int(11.0 * gib),
                    "ri_interval_max_phys_footprint": int(11.0 * gib),
                    "ri_lifetime_max_phys_footprint": int(11.0 * gib),
                    "ri_diskio_bytesread": 0,
                },
                tree_pids_fn=lambda r: [r],
                reset_interval_fn=lambda _p: True,
            ),
            sampler=s_a,
            cooldown_on_throttle=False,
        )
        assert rep["quality_check"]["passed"] is True
        assert rep["max_zero_swap_ctx"] == 131072
        assert [t["target_tokens"] for t in rep["max_ctx_probe"]["passed_tiers"]] == [131072]
        assert rep["max_ctx_probe"]["passed_tiers"][0]["prompt_tokens"] <= 131072 - 128
        assert rep["max_ctx_probe"]["stopped_at_ctx"] is None
        assert "pp_128k_tok_s" in rep["metrics"]
    finally:
        srv.shutdown()
        srv.server_close()
