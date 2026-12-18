"""Shared local OpenAI-compatible speed verification helper for `m2m verify` and `m2m_verify_deployment`."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from .hardware import normalize_chip_family
from .registry import ModelRecord, hardware_match, load_registry
from .roofline import compute_profile_roofline, compute_three_point_ruler, extract_baseline_short_label
from .schema import extract_headline_perf, extract_headline_speedup, infer_precision_tier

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
    return host in LOOPBACK_HOSTS and not (parsed.username or parsed.password or parsed.query or parsed.fragment)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _opener(base: str) -> urllib.request.OpenerDirector:
    if is_loopback_url(base):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    return urllib.request.build_opener()


def choose_model(items: list[dict], requested: str = "", slug: str = "", known_slugs: set[str] | None = None) -> str:
    """Resolve active model ID without breaking single-model aliases or picking an unrelated model."""
    ids = [str(row["id"]) for row in items if isinstance(row, dict) and row.get("id")]
    if requested.strip() and requested.strip() in ids:
        return requested.strip()
    if not ids:
        raise ValueError("No models loaded. Wait for startup, then retry.")
    if requested.strip():
        raise ValueError("The requested model is not loaded. Choose an ID from /models: " + ", ".join(ids[:8]))
    if not slug and len(ids) == 1:
        return ids[0]

    def key(value: str) -> str:
        return re.sub("[^a-z0-9]", "", value.lower())

    if slug:
        for item in ids:
            if key(slug) == key(item):
                return item
        candidates = [m for m in ids if key(slug) in key(m)]
        if len(candidates) == 1:
            return candidates[0]
        if len(ids) == 1:
            only_key = key(ids[0])
            fam_prefix = key(slug.split("-")[0])
            # Reject if the single loaded model clearly identifies a different model family or size
            other_known = [ks for ks in (known_slugs or set()) if ks != slug and key(ks) in only_key]
            size_mismatch = bool(
                re.search(r"\d+[bm]", ids[0], re.I)
                and fam_prefix in only_key
                and key(slug) not in only_key
            )
            generic_alias = only_key in {"default", "local", "localmodel", "model", "gpt35turbo", "gpt4"}
            if not other_known and not size_mismatch and (generic_alias or fam_prefix in only_key):
                return ids[0]
    raise ValueError("Choose an explicit --model ID from /models: " + ", ".join(ids[:8]))


def chat_local(url: str, model: str = "", message: str = "", timeout: int = 120) -> int:
    """Chat with an already running local server. Keep conversation state in this process only."""
    base = url.strip().rstrip("/")
    if not is_loopback_url(base):
        raise ValueError("m2m chat requires a local endpoint, e.g. http://127.0.0.1:8000/v1.")
    client = _opener(base)
    headers = {"Content-Type": "application/json", "Authorization": "Bearer m2m"}
    try:
        if not model:
            with client.open(urllib.request.Request(base + "/models", headers=headers), timeout=10) as resp:
                model = choose_model(json.load(resp).get("data", []))
        if not message:
            print(f"Local · {model} · /exit to quit · /clear to reset")
        history: list[dict[str, str]] = []
        while True:
            try:
                prompt = message or input("> ").strip()
            except EOFError:
                return 0
            if not message and prompt == "/exit":
                return 0
            if not message and prompt == "/clear":
                history.clear()
                continue
            if not prompt:
                continue
            history.append({"role": "user", "content": prompt})
            payload = json.dumps({"model": model, "messages": history, "max_tokens": 1024, "stream": True})
            request = urllib.request.Request(base + "/chat/completions", data=payload.encode(), headers=headers)
            parts = []
            with client.open(request, timeout=timeout) as resp:
                for line in resp:
                    if not line.startswith(b"data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == b"[DONE]":
                        break
                    event = json.loads(raw)
                    if event.get("error"):
                        raise ValueError("Local inference failed. Check the server log and context length.")
                    choices = event.get("choices") or []
                    if choices:
                        text = (choices[0].get("delta") or {}).get("content")
                        if text:
                            print(text, end="", flush=True)
                            parts.append(text)
            print()
            if not "".join(parts).strip():
                raise ValueError("No reply. Check server logs and streaming support.")
            if message:
                return 0
            history.append({"role": "assistant", "content": "".join(parts)})
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot chat at {base}. Start the model, wait for loading, then check --url. ({exc})") from None


def verify_local_endpoint(
    slug: str,
    *,
    url: str = "http://127.0.0.1:8000/v1",
    model: str = "",
    max_tokens: int = 128,
    ram_gb: Optional[int] = None,
    chip_family: Optional[str] = None,
    gpu_cores: Optional[int] = None,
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

    if profile_id and not any(p["profile_id"] == profile_id for p in match.profiles):
        raise ValueError("Unknown reference profile for this model. Check --profile and the selected model.")
    client = _opener(base_url)
    model_id = model.strip() or match.slug

    # 1. Discover active model ID from /models
    known_slugs = {r.slug for r in records}
    try:
        req_models = urllib.request.Request(f"{base_url}/models", method="GET")
        with client.open(req_models, timeout=min(10, timeout)) as resp:
            mdata = json.loads(resp.read().decode("utf-8"))
            model_id = choose_model(mdata.get("data") or [], model, match.slug, known_slugs)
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
    except ValueError:
        raise
    except (OSError, TypeError, AttributeError) as exc:
        raise ValueError(f"Cannot read model list at {base_url}/models: {exc}") from None

    # 2. Stream a deterministic coding/explanation completion to measure TTFT and decode tok/s
    base_body: dict[str, Any] = {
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
    }

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    chunk_tokens = 0
    usage_tokens: Optional[int] = None

    def _run_stream(include_usage: bool) -> None:
        nonlocal t_start, t_first, chunk_tokens, usage_tokens
        body = dict(base_body)
        if include_usage:
            body["stream_options"] = {"include_usage": True}
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer m2m"},
            method="POST",
        )
        t_start = time.perf_counter()
        t_first = None
        chunk_tokens = 0
        usage_tokens = None
        with client.open(req, timeout=timeout) as resp:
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

    try:
        try:
            _run_stream(include_usage=True)
        except urllib.error.HTTPError as http_exc:
            if http_exc.code == 400:
                _run_stream(include_usage=False)
            else:
                raise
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

    hp = extract_headline_perf(match.category, ref_p)
    hs = extract_headline_speedup(match.category, ref_p)
    rf = compute_profile_roofline(match.category, match.meta, ref_p)
    tp = compute_three_point_ruler(match.category, ref_p, rf, match.meta)

    hp_val = hp.get("value")
    tuned_val = (
        float(hp_val)
        if (hp_val is not None and float(hp_val) > 0)
        else (float(tp["tuned_val"]) if tp.get("tuned_val") else None)
    )
    baseline_val = float(tp["baseline_val"]) if (tp.get("has_baseline") and tp.get("baseline_val")) else None
    if baseline_val is None:
        stock_base = (ref_p.get("baselines") or {}).get("stock") if isinstance(ref_p.get("baselines"), dict) else None
        if isinstance(stock_base, dict):
            raw_b = stock_base.get("tg_avg_tok_s") or stock_base.get("tg_tok_s")
            if isinstance(raw_b, (int, float)) and not isinstance(raw_b, bool) and float(raw_b) > 0:
                baseline_val = float(raw_b)
        elif tuned_val and hs.get("vs_stock") and float(hs["vs_stock"]) > 0:
            baseline_val = round(tuned_val / float(hs["vs_stock"]), 1)
    live_vs_base = round(live_tps / baseline_val, 2) if baseline_val else None
    match_pct = round((live_tps / tuned_val) * 100.0, 1) if tuned_val else None

    suggestions: list[str] = []
    source = hardware_match(ref_p, norm_chip, ram_gb, gpu_cores)
    if not usage_tokens and chunk_tokens < 2:
        suggestions.append("Server returned a single streamed chunk without token usage metadata; increase --max-tokens for steadier tok/s measurement.")
    if source != "same_tier":
        verdict = "reference_tier"
        suggestions.append(f"Compared against reference tier ({ref_p['chip']} / {ref_p['ram_gb']} GB).")
    elif match_pct is None:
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
        "token_count_source": "usage" if (usage_tokens and usage_tokens > 0) else "stream_chunks",
        "stream_chunks": chunk_tokens,
        "hardware_match": source,
        "ttft_ms": ttft_ms,
        "live_decode_tok_s": live_tps,
        "reference_profile_id": ref_p["profile_id"],
        "reference_chip": ref_p["chip"],
        "reference_ram_gb": int(ref_p["ram_gb"]),
        "reference_spec_version": hp["spec_version"],
        "reference_spec_badge": hp["spec_badge"],
        "reference_metric_key": hp["metric_key"],
        "reference_precision_tier": infer_precision_tier(ref_p),
        "baseline_tok_s": round(baseline_val, 1) if baseline_val is not None else None,
        "baseline_label": tp.get("baseline_short_label")
        or extract_baseline_short_label(str(hs.get("stock_source") or ""))
        or ("Stock" if baseline_val is not None else None),
        "live_vs_baseline_x": live_vs_base,
        "lab_target_tok_s": round(tuned_val, 1) if tuned_val is not None else None,
        "pct_of_lab_target": match_pct,
        "verdict": verdict,
        "suggestions": suggestions,
    }
