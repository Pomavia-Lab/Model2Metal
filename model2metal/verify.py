"""Shared local OpenAI-compatible speed verification helper for `m2m verify` and `m2m_verify_deployment`."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from .hardware import normalize_chip_family
from .registry import ModelRecord, load_registry
from .roofline import compute_profile_roofline, compute_three_point_ruler

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_loopback_url(url: str) -> bool:
    """Ensure MCP live verification only ever contacts the user's local machine."""
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in LOOPBACK_HOSTS


def verify_local_endpoint(
    slug: str,
    *,
    url: str = "http://127.0.0.1:8000/v1",
    model: str = "",
    max_tokens: int = 128,
    ram_gb: Optional[int] = None,
    chip_family: Optional[str] = None,
    profile_id: Optional[str] = None,
    macos_version: Optional[str] = None,
    timeout: int = 30,
    allow_remote: bool = False,
) -> dict[str, Any]:
    """Run a streaming decode benchmark against a local OpenAI-compatible endpoint and compare to Pomavia Lab targets."""
    base_url = url.strip().rstrip("/")
    if not allow_remote and not is_loopback_url(base_url):
        raise ValueError(
            "m2m_verify_deployment only permits local loopback endpoints "
            "(http://127.0.0.1:<port>/v1 or http://localhost:<port>/v1)."
        )

    records = load_registry()
    s = slug.strip().lower()
    match: Optional[ModelRecord] = next(
        (r for r in records if r.slug == s or r.name.lower() == s),
        None,
    )
    if not match:
        raise ValueError(f"Model '{slug}' not found. Call m2m_recommend_models to list slugs.")
    if match.category not in ("llm", "vlm"):
        raise ValueError(
            f"Model '{match.slug}' is a {match.category} model; run its generated script and inspect the saved image/video."
        )

    model_id = model.strip() or match.slug

    # 1. Discover active model ID from /models
    try:
        req_models = urllib.request.Request(f"{base_url}/models", method="GET")
        with urllib.request.urlopen(req_models, timeout=min(10, timeout)) as resp:
            mdata = json.loads(resp.read().decode("utf-8"))
            items = mdata.get("data") or []
            if not model.strip() and items and isinstance(items[0], dict) and items[0].get("id"):
                model_id = str(items[0]["id"])
    except urllib.error.URLError as exc:
        return {
            "ok": False,
            "reachable": False,
            "slug": match.slug,
            "endpoint": base_url,
            "error": f"Cannot reach local OpenAI server at {base_url} ({exc.reason}).",
            "suggestions": [
                f"Start the model first (e.g. `bash ~/Models/{match.slug}/run_m2m_optimized.sh` or `m2m run {match.slug}`).",
                "Confirm the server port matches --url (Splash/oMLX default: 8000; llama-server default: 18080).",
            ],
        }
    except Exception:
        pass

    # 2. Stream a deterministic coding/explanation completion to measure TTFT and decode tok/s
    payload = json.dumps({
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": "Write a concise Python function implementing merge sort with type annotations and explain its O(n log n) time complexity in 3 bullet points.",
            }
        ],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer m2m"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    chunk_tokens = 0
    usage_tokens: Optional[int] = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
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
                usage_obj = evt.get("usage")
                if isinstance(usage_obj, dict) and usage_obj.get("completion_tokens"):
                    usage_tokens = int(usage_obj["completion_tokens"])
                choices = evt.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if piece:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunk_tokens += 1
    except Exception as exc:
        return {
            "ok": False,
            "reachable": True,
            "slug": match.slug,
            "endpoint": base_url,
            "model_id": model_id,
            "error": f"Streaming request failed against {base_url}/chat/completions: {exc}",
            "suggestions": [
                "Check server terminal logs for Metal OOM or unsupported model flags.",
                "If using Splash on a tight Metal working set, regenerate the runner with m2m_setup_optimized_runner to auto-clamp --max-memory.",
            ],
        }

    t_end = time.perf_counter()
    tokens = usage_tokens if (usage_tokens and usage_tokens > 0) else chunk_tokens
    if tokens <= 0 or t_first is None:
        return {
            "ok": False,
            "reachable": True,
            "slug": match.slug,
            "endpoint": base_url,
            "model_id": model_id,
            "error": "Server returned 0 completion tokens.",
            "suggestions": ["Verify the model finished loading and supports /v1/chat/completions streaming."],
        }

    ttft_ms = round((t_first - t_start) * 1000.0, 1)
    decode_s = max(0.001, t_end - t_first)
    eff_toks = max(1, tokens - 1) if tokens > 1 else tokens
    live_tps = round(eff_toks / decode_s, 1)

    norm_chip = normalize_chip_family(chip_family or "") or None
    ref_p: Optional[dict[str, Any]] = None
    if profile_id:
        ref_p = next((p for p in match.profiles if p["profile_id"] == profile_id), None)
    if ref_p is None:
        profs = match.recommended_profiles(
            ram_gb=ram_gb,
            chip_family=norm_chip,
            macos_version=macos_version,
        ) or match.recommended_profiles(ram_gb=ram_gb, chip_family=norm_chip) or match.recommended_profiles()
        ref_p = profs[0]

    rf = compute_profile_roofline(match.category, match.meta, ref_p)
    tp = compute_three_point_ruler(match.category, ref_p, rf, match.meta)

    baseline_val = float(tp["baseline_val"]) if (tp.get("has_baseline") and tp.get("baseline_val")) else None
    tuned_val = float(tp["tuned_val"]) if tp.get("tuned_val") else None
    live_vs_base = round(live_tps / baseline_val, 2) if baseline_val else None
    match_pct = round((live_tps / tuned_val) * 100.0, 1) if tuned_val else None

    suggestions: list[str] = []
    if match_pct is None:
        verdict = "measured"
    elif match_pct >= 75.0:
        verdict = "on_target"
    elif match_pct >= 45.0:
        verdict = "below_target"
        suggestions.extend([
            "Close heavy memory apps (browsers/Electron) and verify zero swap via `vm_stat | grep Pageouts`.",
            "If running a high-precision quantization or clamped --max-memory, consider testing a lighter profile_id from m2m_recommend_models.",
        ])
    else:
        verdict = "degraded"
        suggestions.extend([
            "Severe slowdown detected (<45% of Pomavia Lab target) — likely NVMe paging/swap or missing speculative drafter.",
            "Check `vm_stat` for Pageouts and switch to a lower-RAM profile_id from m2m_recommend_models.",
        ])

    return {
        "ok": True,
        "reachable": True,
        "slug": match.slug,
        "name": match.name,
        "endpoint": base_url,
        "model_id": model_id,
        "tokens": tokens,
        "ttft_ms": ttft_ms,
        "live_decode_tok_s": live_tps,
        "reference_profile_id": ref_p["profile_id"],
        "reference_chip": ref_p["chip"],
        "reference_ram_gb": int(ref_p["ram_gb"]),
        "baseline_tok_s": round(baseline_val, 1) if baseline_val is not None else None,
        "baseline_label": tp.get("baseline_short_label") or ("Stock" if baseline_val is not None else None),
        "live_vs_baseline_x": live_vs_base,
        "lab_target_tok_s": round(tuned_val, 1) if tuned_val is not None else None,
        "pct_of_lab_target": match_pct,
        "verdict": verdict,
        "suggestions": suggestions,
    }
