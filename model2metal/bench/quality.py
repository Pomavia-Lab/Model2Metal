"""Deterministic LLM sanity prompts, n-gram repetition loop detector, and WAV audio RMS/clipping checker."""
from __future__ import annotations

from collections import Counter
import math
import re
import struct
from typing import Any
import wave

STANDARD_LLM_CHECKS = [
    {
        "id": "math_exact",
        "prompt": "Compute 137 * 249 + 83. Reply with the exact integer only.",
        "expected_substring": "34196",
    },
    {
        "id": "python_fib",
        "prompt": "Write a concise iterative Python function `def fib(n):` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1).",
        "expected_substring": "def fib(",
    },
    {
        "id": "logic_age",
        "prompt": "When Alice was 6 years old, her brother was half her age. Now Alice is 21. How old is her brother? Answer concisely.",
        "expected_substring": "18",
    },
]

_WORD_OR_CJK_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def detect_ngram_loop(
    text: str,
    *,
    n: int = 8,
    repeat_threshold: int = 4,
    min_tokens: int = 24,
) -> dict[str, Any]:
    """Detect pathological low-bit / lossy-KV n-gram repetition loops in generated text.

    Checks three complementary failure signatures (aligned with `scripts/eval_quant_quality.py`
    so long healthy code/reasoning outputs with dispersed recurring boilerplate signatures do not
    trigger false positives):
    1. Any lexical `n`-gram (`n >= 4`, default 8 words/identifiers) repeating `>= repeat_threshold`
       times in a concentrated cluster (`span <= eff_n * repeat_threshold * 3` tokens), OR
       globally `>= repeat_threshold * 3` times, OR `>= repeat_threshold` times when overall
       4-gram diversity has already degraded (`unique_4gram_ratio < 0.65`).
    2. Consecutive identical non-trivial lines (`len >= 20`) repeated `>= repeat_threshold` times.
    3. Severe 4-gram diversity collapse (`unique_4gram_ratio < 0.28` on outputs with `>= 64` lexical tokens).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "loop_detected": False,
            "max_ngram_repeats": 0,
            "unique_4gram_ratio": 1.0,
            "reason": "empty_output",
        }

    # Check consecutive duplicate non-trivial lines (classic newline loop)
    non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if len(ln.strip()) >= 20]
    consec_run = 1
    max_line_run = 1 if non_empty_lines else 0
    for idx in range(1, len(non_empty_lines)):
        if non_empty_lines[idx] == non_empty_lines[idx - 1]:
            consec_run += 1
            if consec_run > max_line_run:
                max_line_run = consec_run
        else:
            consec_run = 1

    tokens = [tok.lower() for tok in _WORD_OR_CJK_RE.findall(cleaned)]
    eff_n = max(3, int(n))

    if len(tokens) < max(min_tokens, eff_n):
        loop_hit = max_line_run >= repeat_threshold
        return {
            "loop_detected": loop_hit,
            "max_ngram_repeats": max_line_run,
            "unique_4gram_ratio": 1.0,
            "reason": f"consecutive_line_repeat={max_line_run}" if loop_hit else "ok_short",
        }

    positions_by_gram: dict[tuple[str, ...], list[int]] = {}
    for i in range(len(tokens) - eff_n + 1):
        gram = tuple(tokens[i : i + eff_n])
        positions_by_gram.setdefault(gram, []).append(i)

    max_rep = max((len(pos) for pos in positions_by_gram.values()), default=0)

    four_grams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)] if len(tokens) >= 4 else []
    unique_4gram_ratio = round(len(set(four_grams)) / len(four_grams), 4) if four_grams else 1.0

    cluster_span = eff_n * repeat_threshold * 3
    clustered_max = 0
    for pos in positions_by_gram.values():
        if len(pos) < repeat_threshold:
            continue
        for w in range(len(pos) - repeat_threshold + 1):
            if pos[w + repeat_threshold - 1] - pos[w] <= cluster_span:
                if len(pos) > clustered_max:
                    clustered_max = len(pos)
                break

    if clustered_max >= repeat_threshold:
        return {
            "loop_detected": True,
            "max_ngram_repeats": int(clustered_max),
            "unique_4gram_ratio": unique_4gram_ratio,
            "reason": f"{eff_n}-gram repeated {clustered_max} times in concentrated cluster (span<={cluster_span})",
        }
    if max_rep >= repeat_threshold * 3:
        return {
            "loop_detected": True,
            "max_ngram_repeats": int(max_rep),
            "unique_4gram_ratio": unique_4gram_ratio,
            "reason": f"{eff_n}-gram repeated {max_rep} times globally (threshold {repeat_threshold * 3})",
        }
    if max_rep >= repeat_threshold and unique_4gram_ratio < 0.65:
        return {
            "loop_detected": True,
            "max_ngram_repeats": int(max_rep),
            "unique_4gram_ratio": unique_4gram_ratio,
            "reason": f"{eff_n}-gram repeated {max_rep} times with degraded diversity (u4={unique_4gram_ratio:.3f})",
        }
    if max_line_run >= repeat_threshold:
        return {
            "loop_detected": True,
            "max_ngram_repeats": int(max_line_run),
            "unique_4gram_ratio": unique_4gram_ratio,
            "reason": f"identical line repeated {max_line_run} consecutive times",
        }
    if len(tokens) >= 64 and unique_4gram_ratio < 0.28:
        return {
            "loop_detected": True,
            "max_ngram_repeats": int(max_rep),
            "unique_4gram_ratio": unique_4gram_ratio,
            "reason": f"4-gram diversity collapse (unique_4gram_ratio={unique_4gram_ratio:.3f} < 0.28)",
        }

    return {
        "loop_detected": False,
        "max_ngram_repeats": int(max(max_rep, max_line_run)),
        "unique_4gram_ratio": unique_4gram_ratio,
        "reason": "ok",
    }


def evaluate_batch_loop_rate(
    outputs: list[str],
    *,
    n: int = 8,
    repeat_threshold: int = 4,
) -> dict[str, Any]:
    """Evaluate n-gram repetition loop rate (%) across a batch of benchmark outputs."""
    details = [detect_ngram_loop(out, n=n, repeat_threshold=repeat_threshold) for out in outputs]
    looped = sum(1 for item in details if item["loop_detected"])
    total = len(details)
    rate_pct = round((looped / total) * 100.0, 2) if total > 0 else 0.0
    return {
        "passed": looped == 0,
        "total": total,
        "looped_count": looped,
        "ngram_loop_rate": rate_pct,
        "details": details,
    }


def evaluate_smoke_checks(
    responses_by_id: dict[str, str],
    checks: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Verify deterministic 3/3 LLM smoke checks plus zero n-gram loop on every response."""
    suite = checks if checks is not None else STANDARD_LLM_CHECKS
    results: list[dict[str, Any]] = []
    passed_count = 0

    for item in suite:
        cid = item["id"]
        expected = item["expected_substring"]
        reply = str(responses_by_id.get(cid) or "")
        normalized_reply = reply.replace(",", "") if expected.isdigit() else reply
        substr_ok = expected in normalized_reply
        loop_info = detect_ngram_loop(reply)
        ok = substr_ok and not loop_info["loop_detected"]
        if ok:
            passed_count += 1
        results.append(
            {
                "id": cid,
                "passed": ok,
                "expected_substring": expected,
                "matched_substring": substr_ok,
                "loop_detected": loop_info["loop_detected"],
            }
        )

    total = len(suite)
    all_passed = passed_count == total
    return {
        "passed": all_passed,
        "passed_count": passed_count,
        "total": total,
        "summary": f"{passed_count}/{total} deterministic smoke checks passed",
        "checks": results,
    }


def inspect_wav_stats(wav_path: str) -> dict[str, float | int | bool]:
    """Return sample rate, channels, duration, RMS, peak, and clipping flag for a 16-bit PCM WAV."""
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        nf = wf.getnframes()
        raw = wf.readframes(nf)
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    if not samples:
        return {"sample_rate": sr, "channels": ch, "duration_s": 0.0, "rms": 0.0, "peak": 0.0, "clipped": True}
    sq = sum((s / 32768.0) ** 2 for s in samples)
    rms = math.sqrt(sq / len(samples))
    peak = max(abs(s) for s in samples) / 32768.0
    return {
        "sample_rate": sr,
        "channels": ch,
        "duration_s": round(nf / sr, 2),
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "clipped": rms > 0.45 and peak >= 0.999,
    }
