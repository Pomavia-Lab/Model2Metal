"""Deterministic LLM sanity prompts & audio WAV RMS/clipping checker."""
from __future__ import annotations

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


def inspect_wav_stats(wav_path: str) -> dict[str, float | int | bool]:
    """Return sample rate, channels, duration, RMS, peak, and clipping flag for a 16-bit PCM WAV."""
    import struct, math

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
