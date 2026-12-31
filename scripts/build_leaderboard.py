#!/usr/bin/env python3
"""Auto-generate LEADERBOARD.md, MATRIX.md, CONTRIBUTORS.md, and README auto-sync blocks."""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.registry import ModelRecord, find_repo_root, get_profile_requirements, load_registry
from model2metal.roofline import compute_profile_roofline, compute_three_point_ruler
from model2metal.schema import (
    PRECISION_TIER_BADGES,
    classify_usability_tier,
    extract_headline_perf,
    extract_headline_speedup,
    infer_precision_tier,
)

try:
    from model2metal.schema import (
        FIDELITY_GRADE_META,
        evaluate_v21_fidelity,
    )
except ImportError:
    FIDELITY_GRADE_META = {
        1: {"emoji": "🟢", "label_en": "Near-Lossless", "label_zh": "近无损"},
        2: {"emoji": "🟢", "label_en": "High Fidelity", "label_zh": "高保真"},
        3: {"emoji": "🟡", "label_en": "Moderate Loss", "label_zh": "轻度有损"},
        4: {"emoji": "🟠", "label_en": "Noticeable Loss", "label_zh": "明显有损"},
    }
    evaluate_v21_fidelity = None  # type: ignore[assignment]

# Canonical Apple Silicon Chip x Unified Memory hardware brackets for MATRIX.md
MATRIX_BRACKETS: list[tuple[str, str, int]] = [
    ("tier_16", "M1–M6 · 16–18G", 18),
    ("tier_24_m4", "M4 · 24G", 24),
    ("tier_32", "M2 Max / M4 Pro / M5 / M6 · 24–32G", 32),
    ("tier_64", "M1–M5 Pro/Max · 36–64G", 64),
    ("tier_128", "M4/M5 Max · 128G", 128),
    ("tier_192", "M2 Ultra · 192G", 192),
    ("tier_256", "M3/M5 Ultra · 256G", 256),
    ("tier_512", "M3/M5 Ultra · 512G", 512),
]

README_SECTION_KEYS: tuple[str, ...] = (
    "BADGES",
    "WHATS_NEW",
    "GUIDES",
    "HEADLINES",
    "HW_MATRIX_SUMMARY",
)

README_PILLAR_GUIDES: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "mac-local-llm-guide",
        "Mac Local LLM Guide (16 GB–256 GB)",
        "Unified memory sizing across verified 16 GB to 256 GB Macs, zero-swap limits, bandwidth scaling, and quantization trade-offs.",
        "Mac 本地大模型内存配置指南（16 GB–256 GB）",
        "覆盖 16 GB 至 256 GB 已测机型的统一内存选型、零换页边界、带宽缩放规律与量化取舍。",
    ),
    (
        "mac-llm-engines-comparison",
        "Apple Silicon Local AI Engines Compared",
        "Cold-cache comparison of oMLX, Splash, llama.cpp, mlx-lm, Ollama, LM Studio, mflux, and Draw Things across LLM, image, and video workloads.",
        "Apple Silicon 本地 AI 推理引擎横评",
        "同机冷缓存对比 oMLX、Splash、llama.cpp、mlx-lm、Ollama、LM Studio、mflux 与 Draw Things 的实测表现与适用边界。",
    ),
    (
        "apple-silicon-llm-tuning",
        "Apple Silicon LLM Optimization & Tuning",
        "Bandwidth roofline math, wired memory limits, KV cache compression, quality gates, and speculative decoding.",
        "Apple Silicon 本地大模型调优指南",
        "系统拆解内存带宽屋顶线、Wired 显存上限、KV Cache 量化、质量门禁与投机解码原理。",
    ),
    (
        "mac-m4-m4-pro-buying-guide",
        "Mac Buying Guide for Local AI",
        "Measured buying data comparing 16 GB vs. 24 GB, M4 / M4 Pro / M4 Max / M6, M1/M2 Max, and M5 Ultra configurations.",
        "Mac 跑本地 AI 购机指南",
        "基于实测数据对比 16 GB 与 24 GB、M4 / M4 Pro / M4 Max / M6、M1/M2 Max 及 M5 Ultra 各档位投入产出边界。",
    ),
)

MODEL_MATRIX_START = "<!-- M2M:MODEL_MATRIX:START -->"
MODEL_MATRIX_END = "<!-- M2M:MODEL_MATRIX:END -->"

_CLEAN_QUANT_RE = re.compile(
    r"\b(?:"
    r"GGUF\s+(?:UD-)?(?:I?Q[0-9][A-Z0-9_]*|MXFP4(?:_MOE)?|FP8|BF16|F16)"
    r"|MLX\s+oQ[0-9.]+[he]?\s+[0-9]+-bit"
    r"|MLX-Affine\s+~?[0-9]+-bit"
    r"|(?:UD-)?MLX[- ][0-9]+-?bit"
    r"|oQ[0-9.]+[he]?(?:-mtp|-MTP)?"
    r"|i[234568]x"
    r"|BF16|FP16|FP8|GGUF"
    r")\b",
    re.I,
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_DEFAULT_PRECISION_SHORTS: dict[str, str] = {
    "lossless": "BF16/FP16",
    "8bit": "8-bit",
    "6bit": "6-bit",
    "5bit": "5-bit",
    "4bit": "4-bit",
    "3bit": "3-bit",
    "2bit": "2-bit",
    "sub2bit": "<2-bit",
}


def _esc_cell(text: str) -> str:
    return " ".join(str(text).replace("|", "/").splitlines()).strip()


def _as_profile(prof_or_metrics: dict[str, Any]) -> dict[str, Any]:
    if isinstance(prof_or_metrics.get("metrics"), dict):
        return prof_or_metrics
    return {"metrics": prof_or_metrics}


def _precision_badge(prof: dict[str, Any]) -> str:
    tier = infer_precision_tier(prof)
    meta = PRECISION_TIER_BADGES.get(tier) or {}
    raw_short = str(meta.get("short") or "").strip()
    if not raw_short or raw_short == tier:
        short = _DEFAULT_PRECISION_SHORTS.get(tier, raw_short or tier)
    else:
        short = raw_short
    return f"`{short}`"


def _pick_best_profile(cat: str, profs: list[dict[str, Any]]) -> dict[str, Any]:
    def _sort_key(p: dict[str, Any]) -> tuple[int, int, int, float]:
        hp = extract_headline_perf(cat, p)
        val = hp.get("value")
        if hp.get("higher_is_better", cat in ("llm", "vlm")):
            perf_rank = -(float(val) if val is not None else 0.0)
        else:
            perf_rank = float(val) if val is not None else 99999.0
        return (
            0 if classify_usability_tier(cat, p)["is_recommendable"] else 1,
            0 if p.get("recommended") else (1 if p.get("tier_recommended") else 2),
            1 if str(p.get("role_tag") or "") == "dedicated-max" else 0,
            perf_rank,
        )

    return min(profs, key=_sort_key)


def _best_long_ctx(metrics: dict[str, Any]) -> str:
    for key, label in (
        ("tg_128k_tok_s", "128K"),
        ("tg_80k_tok_s", "80K"),
        ("tg_64k_tok_s", "64K"),
        ("tg_32k_tok_s", "32K"),
        ("tg_16k_tok_s", "16K"),
    ):
        if key in metrics and metrics[key] is not None:
            return f"{label}: `{float(metrics[key]):,.1f}`"
    return "—"


def _fmt_mult_num(sp: float) -> str:
    return f"{sp:.2f}×" if sp < 10 else f"{sp:.1f}×"


def _fmt_speedup_val(sp: float | None) -> str:
    if not sp:
        return "—"
    return f"**{_fmt_mult_num(float(sp))}**"


def _fmt_speedup_inline(sp: float | None) -> str:
    if not sp:
        return ""
    return f" ({_fmt_mult_num(float(sp))})"


def _fmt_latency(val: float) -> str:
    return f"{val:.2f}s" if val < 100 else f"{val:.1f}s"


def _compact_engine_quant(prof: dict[str, Any], max_quant: int = 34) -> str:
    eng = _esc_cell(str(prof.get("engine") or ""))
    if len(eng) > 32 and "(" in eng:
        head = eng.split("(", 1)[0].strip()
        if head:
            eng = head
    quant = _esc_cell(str(prof.get("quantization") or ""))
    if len(quant) > max_quant:
        q_head = quant.split("(", 1)[0].strip()
        if q_head and len(q_head) <= max_quant:
            quant = q_head
        else:
            quant = quant[: max_quant - 1].rstrip() + "…"
    return f"{eng} · `{quant}`" if quant else eng


def _peak_mem_num(metrics: dict[str, Any]) -> float | None:
    if metrics.get("peak_wired_gb") is not None:
        return float(metrics["peak_wired_gb"])
    if metrics.get("peak_mlx_gb") is not None:
        return float(metrics["peak_mlx_gb"])
    return None


def _fmt_mem_range(profs: list[dict[str, Any]]) -> str:
    vals = [v for p in profs if (v := _peak_mem_num(p["metrics"])) is not None]
    if not vals:
        return "—"
    lo, hi = min(vals), max(vals)
    if abs(hi - lo) < 0.05:
        return f"{lo:.1f} GB"
    return f"{lo:.1f}–{hi:.1f} GB"


def _is_m4_pro_24g(chip: str, ram_gb: int) -> bool:
    return ram_gb == 24 and "M4 Pro" in chip


def _is_m4_base_24g(chip: str, ram_gb: int) -> bool:
    return ram_gb == 24 and "M4" in chip and "Pro" not in chip and "Max" not in chip and "Ultra" not in chip


def _is_m5_ultra_256g(chip: str, ram_gb: int) -> bool:
    return ram_gb == 256 and "M5 Ultra" in chip


def _clean_hw_label(chip: str, ram_gb: int) -> str:
    base = re.sub(r"\s*\([^)]*\)", "", chip).strip()
    return f"{base} · {ram_gb} GB"


def _profile_bracket_id(prof: dict[str, Any]) -> str:
    ram = int(prof.get("ram_gb") or 0)
    chip = str(prof.get("chip") or "")
    if ram <= 18:
        return "tier_16"
    if ram >= 512:
        return "tier_512"
    if ram >= 256:
        return "tier_256"
    if ram >= 192:
        return "tier_192"
    if ram > 64:
        return "tier_128"
    if ram > 32:
        return "tier_64"
    if _is_m4_base_24g(chip, ram):
        return "tier_24_m4"
    return "tier_32"


def _best_pp(prof_or_metrics: dict[str, Any]) -> tuple[str, float]:
    """Anchor LLM Prefill uniformly to PP@4K; only fall back with explicit @<ctx> tag when pp_4k_tok_s is absent."""
    prof = _as_profile(prof_or_metrics)
    metrics = prof.get("metrics") or {}
    hp = extract_headline_perf("llm", prof)
    pp_4k = hp.get("pp_4k_tok_s")
    if isinstance(pp_4k, (int, float)) and not isinstance(pp_4k, bool):
        val = float(pp_4k)
        return f"**{val:,.1f}** (@4K)", val
    raw_4k = metrics.get("pp_4k_tok_s")
    if isinstance(raw_4k, (int, float)) and not isinstance(raw_4k, bool):
        val = float(raw_4k)
        return f"**{val:,.1f}** (@4K)", val

    for key, label in (
        ("pp_2k_tok_s", "@2K"),
        ("pp_1k_tok_s", "@1K"),
        ("pp_8k_tok_s", "@8K"),
        ("pp_16k_tok_s", "@16K"),
        ("pp_32k_tok_s", "@32K"),
        ("pp_64k_tok_s", "@64K"),
    ):
        raw = metrics.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            val = float(raw)
            return f"**{val:,.1f}** ({label})", val

    fb_val = hp.get("pp_fallback_val")
    fb_key = str(hp.get("pp_fallback_key") or "")
    if isinstance(fb_val, (int, float)) and not isinstance(fb_val, bool):
        m_ctx = re.match(r"^pp_([a-z0-9]+)_tok_s$", fb_key)
        tag = f"@{m_ctx.group(1).upper()}" if m_ctx else "@ctx"
        val = float(fb_val)
        return f"**{val:,.1f}** ({tag})", val
    return "—", 0.0


def _best_tg(prof_or_metrics: dict[str, Any], category: str = "llm") -> tuple[str, float]:
    """Extract headline LLM/VLM decode throughput and render compact spec generation badge."""
    prof = _as_profile(prof_or_metrics)
    hp = extract_headline_perf(category, prof)
    val = hp.get("value")
    if val is None:
        return "—", 0.0
    fval = float(val)
    spec_ver = str(hp.get("spec_version") or prof.get("bench_spec_version") or "1.0")
    badge = str(hp.get("spec_badge") or "").strip()
    if not badge:
        if spec_ver == "3.0":
            badge = "v3 (5-task avg)"
        elif spec_ver == "2.0":
            badge = "v2 (5-task avg)"
        elif spec_ver == "1.1":
            badge = "v1.1 (avg)"
        else:
            badge = "v1 (peak)"
    return f"**{fval:,.1f}** `{badge}`", fval


def _best_media_gen(category: str, prof_or_metrics: dict[str, Any], decimals: int = 2) -> tuple[str, float]:
    """Extract headline Image/Video latency and render timing_mode tag (`warm` / `2-stage e2e`) when present."""
    prof = _as_profile(prof_or_metrics)
    hp = extract_headline_perf(category, prof)
    raw = hp.get("value")
    val = float(raw) if raw is not None else 0.0
    base_txt = f"**{val:.{decimals}f}s**"
    tmode = str(prof.get("timing_mode") or "").strip()
    if not tmode:
        return base_txt, val
    if tmode == "resident_warm":
        tag = "warm"
    elif tmode == "cold_e2e":
        tag = "2-stage e2e"
    else:
        tag = str(hp.get("spec_badge") or tmode)
    return f"{base_txt} `{tag}`", val


def _peak_mem(metrics: dict[str, Any]) -> str:
    if metrics.get("peak_wired_gb") is not None:
        return f"{float(metrics['peak_wired_gb']):.1f} GB"
    if metrics.get("peak_mlx_gb") is not None:
        return f"{float(metrics['peak_mlx_gb']):.1f} GB (MLX)"
    return "—"


def _speedup(category_or_prof: str | dict[str, Any], prof_or_none: dict[str, Any] | None = None) -> str:
    """Format dual speedup (`X.XX× vs Stock` + `+YY% Pure Opt`) or clean `X.XX×` for legacy v1.0 profiles."""
    if isinstance(category_or_prof, dict):
        category = "llm"
        prof = _as_profile(category_or_prof)
    else:
        category = category_or_prof
        prof = _as_profile(prof_or_none or {})

    sp_info = extract_headline_speedup(category, prof)
    vs_stock = sp_info.get("vs_stock")
    vs_ctrl = sp_info.get("vs_controlled")
    pure_pct = sp_info.get("pure_opt_pct")
    primary = sp_info.get("primary")

    metrics = prof.get("metrics") or {}
    baselines = prof.get("baselines") if isinstance(prof.get("baselines"), dict) else {}
    has_v2_stock = (
        ("speedup_vs_stock" in metrics and metrics.get("speedup_vs_stock") is not None)
        or isinstance(baselines.get("stock"), dict)
    )

    if vs_ctrl is not None:
        if pure_pct is None:
            pure_pct = (float(vs_ctrl) - 1.0) * 100.0
        pct_val = float(pure_pct)
        sign = "+" if pct_val >= 0 else ""
        pure_tag = f"`{sign}{pct_val:.0f}% Pure Opt`"
        stock_num = vs_stock if vs_stock is not None else primary
        if stock_num is not None:
            return f"**{_fmt_mult_num(float(stock_num))} vs Stock** · {pure_tag}"
        return pure_tag

    if has_v2_stock and vs_stock is not None:
        return f"**{_fmt_mult_num(float(vs_stock))} vs Stock**"

    eff = primary if primary is not None else vs_stock
    if eff is None:
        return "—"
    return f"**{_fmt_mult_num(float(eff))}**"


def _short_chip(chip: str, ram_gb: int) -> str:
    short = chip.replace("Apple ", "").replace(" (80-core GPU)", "")
    return f"{short} / {ram_gb}GB"


_UTM_VALUE_RE = re.compile(r"^[a-zA-Z0-9._-]{1,80}$")
_UTM_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "/quickstart.sh",
    "/api/",
    "/_auth/",
    "/_t/",
    "/llms",
    "/sitemap.xml",
    "/robots.txt",
)
_UTM_EXCLUDED_SUFFIXES: tuple[str, ...] = (
    ".sh",
    ".json",
    ".xml",
    ".txt",
    ".md",
    ".jpg",
    ".jpeg",
    ".png",
    ".svg",
    ".webp",
    ".ico",
    ".css",
    ".js",
)


def with_utm(url: str, *, medium: str, source: str = "github") -> str:
    """Append UTM query params before any #fragment on human-facing model2metal.dev URLs."""
    if not _UTM_VALUE_RE.match(source):
        raise ValueError(f"Invalid utm_source value: {source!r}")
    if not _UTM_VALUE_RE.match(medium):
        raise ValueError(f"Invalid utm_medium value: {medium!r}")
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host not in ("model2metal.dev", "www.model2metal.dev"):
        return url
    path = parts.path or "/"
    low_path = path.lower()
    if any(low_path.startswith(p) for p in _UTM_EXCLUDED_PREFIXES) or low_path.endswith(_UTM_EXCLUDED_SUFFIXES):
        return url
    existing = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k not in ("utm_source", "utm_medium")
    ]
    params = [*existing, ("utm_source", source), ("utm_medium", medium)]
    return urlunsplit((parts.scheme, parts.netloc, path, urlencode(params), parts.fragment))


def _result_id(rec: ModelRecord, prof: dict[str, Any]) -> str:
    """Public opaque identifier shared with the website's registry projection."""
    return hashlib.sha256(f"{rec.slug}/{prof['profile_id']}".encode()).hexdigest()[:24]


def _result_url(
    rec: ModelRecord,
    prof: dict[str, Any],
    lang: str = "en",
    *,
    medium: str = "leaderboard",
) -> str:
    base = "zh-cn/" if lang == "zh" else ""
    raw = f"https://model2metal.dev/{base}models/{rec.slug}/#result-{_result_id(rec, prof)}"
    return with_utm(raw, medium=medium)


def _profile_link(rec: ModelRecord, prof: dict[str, Any], *, medium: str = "leaderboard") -> str:
    rel = Path(prof["_file"]).as_posix()
    ut = classify_usability_tier(rec.category, prof)
    if ut["tier"] == "experimental":
        prefix = "🟠 "
    elif prof.get("recommended") or prof.get("tier_recommended"):
        prefix = "⭐ "
    elif str(prof.get("role_tag") or "") == "dedicated-max":
        prefix = "⚡ "
    else:
        prefix = ""
    return f"{prefix}[`{prof['profile_id']}`]({rel}) · [Result]({_result_url(rec, prof, medium=medium)})"


def _model_link(rec: ModelRecord) -> str:
    return f"[**{rec.name}**](models/{rec.category}/{rec.slug}/)"


def _contrib_link(prof: dict[str, Any]) -> str:
    c = str(prof.get("contributor") or "@community").strip()
    gh = c.lstrip("@")
    return f"[`{c}`](https://github.com/{gh})"


def _lab_badge(prof: dict[str, Any]) -> str:
    vby = str(prof.get("verified_by") or "Pomavia Lab").strip()
    return f"`{vby}`"


def render_leaderboard(
    records: list[ModelRecord],
    all_records: list[ModelRecord] | None = None,
) -> str:
    total_models = len(records)
    total_profiles = sum(len(r.profiles) for r in records)
    chips = sorted({f"{p['chip']} ({p['ram_gb']} GB)" for r in records for p in r.profiles})

    lines: list[str] = [
        "# Model2Metal Leaderboard",
        "",
        "> Auto-generated from `models/*/*/profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`).",
        "> Verified in CI on every Pull Request (`m2m leaderboard --check`). Do not hand-edit.",
        "",
        f"- **Operating Model**: **Community Submission + [Pomavia Lab](https://pomavia.com) Bare-Metal Reproduction** (`用户提交 + Pomavia Lab 真机复现测试`)",
        f"- **2D Hardware × Model Matrix**: **[MATRIX.md](MATRIX.md)** — quick lookup across every Apple Silicon chip & Unified Memory tier + Three-Point Baseline Ruler",
        f"- **Permanent Attribution Ledger**: **[CONTRIBUTORS.md](CONTRIBUTORS.md)** — every verified result and `@contributor` is permanently recorded",
        f"- **Tracked Models**: `{total_models}` (`llm`, `image`, `video`)",
        f"- **Verified Hardware Profiles**: `{total_profiles}` (100% quality-checked, real `vm_stat` wired memory)",
        f"- **Verified Hardware Platforms**: {', '.join(f'`{c}`' for c in chips)}",
        "- **Submit a faster recipe or new Mac tier**: See [CONTRIBUTING.md](CONTRIBUTING.md) — submit via PR/Issue, reproduced on bare metal by **Pomavia Lab**!",
        "",
    ]

    # --- Section 1: LLMs ---
    llm_rows: list[tuple[float, str]] = []
    for rec in records:
        if rec.category not in ("llm", "vlm"):
            continue
        for p in rec.profiles:
            m = p["metrics"]
            pp_str, _ = _best_pp(p)
            tg_str, tg_val = _best_tg(p, rec.category)
            row = (
                f"| {_model_link(rec)} "
                f"| {_short_chip(p['chip'], p['ram_gb'])} "
                f"| {_precision_badge(p)} "
                f"| `{p['mode']}` "
                f"| {p['engine']} · `{p['quantization']}` "
                f"| {pp_str} "
                f"| {tg_str} "
                f"| {_peak_mem(m)} "
                f"| {_speedup(rec.category, p)} "
                f"| {_contrib_link(p)} · {_lab_badge(p)} "
                f"| {_profile_link(rec, p)} |"
            )
            llm_rows.append((tg_val, row))
    llm_rows.sort(key=lambda x: x[0], reverse=True)

    lines.extend([
        "## 1. Large Language Models (LLM / VLM)",
        "",
        "Sorted by headline decode throughput (`tok/s`; `v2 (5-task avg)` / `v1.1 (avg)` / `v1 (peak)`). Prefill is uniformly anchored to `PP@4K`. `⭐` marks the recommended default profile per RAM tier.",
        "",
        "| Model | Hardware | Precision | Mode | Engine & Quant | Prefill @4K (tok/s) | Decode (tok/s) | Peak Wired | Speedup | Contributor & Lab | Profile |",
        "| :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |",
    ])
    lines.extend(r for _, r in llm_rows)
    lines.append("")

    # --- Section 2: Image Generation ---
    img_rows: list[tuple[float, str]] = []
    for rec in records:
        if rec.category != "image":
            continue
        for p in rec.profiles:
            m = p["metrics"]
            gen_str, gen_s = _best_media_gen("image", p, decimals=2)
            res = m.get("resolution", "—")
            steps = m.get("steps", "—")
            extra_parts: list[str] = []
            if "gen_1k_s" in m:
                extra_parts.append(f"1K: {m['gen_1k_s']}s")
            if "gen_2k_s" in m:
                extra_parts.append(f"2K: {m['gen_2k_s']}s")
            if "gen_4k_s" in m:
                extra_parts.append(f"4K: {m['gen_4k_s']}s")
            if "gen_16x9_s" in m:
                extra_parts.append(f"16:9: {m['gen_16x9_s']}s")
            extra = ", ".join(extra_parts) if extra_parts else "—"
            row = (
                f"| {_model_link(rec)} "
                f"| {_short_chip(p['chip'], p['ram_gb'])} "
                f"| {_precision_badge(p)} "
                f"| {p['engine']} · `{p['quantization']}` "
                f"| `{res}` ({steps} steps) "
                f"| {gen_str} "
                f"| {_speedup('image', p)} "
                f"| {_peak_mem(m)} "
                f"| {extra} "
                f"| {_contrib_link(p)} · {_lab_badge(p)} "
                f"| {_profile_link(rec, p)} |"
            )
            img_rows.append((gen_s, row))
    img_rows.sort(key=lambda x: x[0])

    lines.extend([
        "## 2. Image Generation (MLX `mflux`, Draw Things & PyTorch MPS)",
        "",
        "Sorted by primary generation latency (seconds). All outputs visually inspected by Pomavia Lab for structure, detail, and text legibility.",
        "",
        "| Model | Hardware | Precision | Engine & Quant | Target | Gen Time | Speedup | Peak Memory | Additional Resolutions | Contributor & Lab | Profile |",
        "| :--- | :--- | :---: | :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- |",
    ])
    lines.extend(r for _, r in img_rows)
    lines.append("")

    # --- Section 3: Video Generation ---
    vid_rows: list[tuple[str, float, str]] = []
    for rec in records:
        if rec.category != "video":
            continue
        for p in rec.profiles:
            m = p["metrics"]
            gen_str, gen_s = _best_media_gen("video", p, decimals=1)
            res = m.get("resolution", "—")
            frames = m.get("frames", "—")
            dur = m.get("duration_s", "—")
            steps = m.get("steps", "—")
            output_spec = f"`{res}` · {frames}f ({dur}s) · {steps} steps"
            row = (
                f"| {_model_link(rec)} "
                f"| {_short_chip(p['chip'], p['ram_gb'])} "
                f"| {_precision_badge(p)} "
                f"| `{p['mode']}` · {p['quantization']} "
                f"| {output_spec} "
                f"| {gen_str} "
                f"| {_speedup('video', p)} "
                f"| {_peak_mem(m)} "
                f"| {_contrib_link(p)} · {_lab_badge(p)} "
                f"| {_profile_link(rec, p)} |"
            )
            vid_rows.append((rec.slug, gen_s, row))
    vid_rows.sort(key=lambda x: (x[0], x[1]))

    lines.extend([
        "## 3. Video & Audio-Video Generation (MLX & PyTorch MPS)",
        "",
        "Sorted by model and wall-clock generation time. Reproduced on physical Apple Silicon hardware by Pomavia Lab.",
        "",
        "| Model | Hardware | Precision | Mode & Quant | Output Spec | Gen Time | vs Baseline | Peak Wired | Contributor & Lab | Profile |",
        "| :--- | :--- | :---: | :--- | :--- | ---: | :--- | ---: | :--- | :--- |",
    ])
    lines.extend(r for _, _, r in vid_rows)
    lines.append("")

    # --- Section 4: Hardware & Contributors ---
    hw_counts: Counter[tuple[str, int]] = Counter()
    for rec in records:
        for p in rec.profiles:
            hw_counts[(p["chip"], int(p["ram_gb"]))] += 1

    contrib_source = all_records if all_records is not None else records
    contrib_counts: Counter[str] = Counter()
    for rec in contrib_source:
        for p in rec.profiles:
            contrib_counts[str(p.get("contributor", "@community"))] += 1

    lines.extend([
        "## 4. Hardware Coverage & Permanent Contributor Summary",
        "",
        "| Hardware Platform | Unified Memory | Pomavia Lab Verified Profiles |",
        "| :--- | ---: | ---: |",
    ])
    for (chip, ram), cnt in sorted(hw_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {chip} | {ram} GB | {cnt} |")

    lines.extend([
        "",
        "| Contributor | Verified Profiles | Permanent Ledger |",
        "| :--- | ---: | :--- |",
    ])
    for contrib, cnt in contrib_counts.most_common():
        gh = contrib.lstrip("@")
        lines.append(f"| [`{contrib}`](https://github.com/{gh}) | {cnt} | [View in CONTRIBUTORS.md](CONTRIBUTORS.md) |")

    lines.extend([
        "",
        "---",
        "",
        f"*Submit an optimization recipe or 4-tier patch via [CONTRIBUTING.md](CONTRIBUTING.md) — **Pomavia Lab** reproduces accepted submissions on physical Apple Silicon hardware and permanently records your `@contributor` handle in [CONTRIBUTORS.md](CONTRIBUTORS.md) and [model2metal.dev]({with_utm('https://model2metal.dev/', medium='leaderboard')}).* ",
        "",
    ])
    return "\n".join(lines)


def render_contributors_ledger(records: list[ModelRecord]) -> str:
    """Render permanent contributor attribution ledger (consumes all profiles incl. superseded)."""
    total_models = len(records)
    total_profiles = sum(len(r.profiles) for r in records)

    contrib_stats: dict[str, dict[str, Any]] = {}
    ledger_rows: list[tuple[str, str, str]] = []

    for rec in records:
        for p in rec.profiles:
            handle = str(p.get("contributor") or "@community").strip()
            gh = handle.lstrip("@")
            vby = str(p.get("verified_by") or "Pomavia Lab").strip()
            vdate = str(p.get("verified_date") or "—")
            rf = compute_profile_roofline(rec.category, rec.meta, p)

            st = contrib_stats.setdefault(handle, {
                "gh": gh,
                "count": 0,
                "models": set(),
                "chips": set(),
                "first_date": "",
                "latest_date": "",
                "labs": set(),
            })
            st["count"] += 1
            st["models"].add(rec.name)
            st["chips"].add(_short_chip(p["chip"], int(p["ram_gb"])))
            st["labs"].add(vby)
            if vdate != "—":
                if not st["first_date"] or vdate < st["first_date"]:
                    st["first_date"] = vdate
                if not st["latest_date"] or vdate > st["latest_date"]:
                    st["latest_date"] = vdate

            m = p["metrics"]
            if rec.category in ("llm", "vlm"):
                pp_str, _ = _best_pp(p)
                tg_str, _ = _best_tg(p, rec.category)
                perf_str = f"TG {tg_str} · PP {pp_str} tok/s"
            else:
                gen_str, _ = _best_media_gen(rec.category, p, decimals=2)
                res = m.get("resolution", "—")
                perf_str = f"{gen_str} (`{res}`)"

            rel = Path(p["_file"]).as_posix()
            sup_tag = " *(superseded)*" if str(p.get("status", "active")) == "superseded" else ""
            row = (
                f"| `{vdate}` "
                f"| [`{handle}`](https://github.com/{gh}) "
                f"| {_model_link(rec)} "
                f"| {_short_chip(p['chip'], int(p['ram_gb']))} "
                f"| {_precision_badge(p)} · {p['engine']} · `{p['quantization']}` "
                f"| {perf_str} "
                f"| `{rf['primary_pct']}%` "
                f"| `{vby}` "
                f"| [`{p['profile_id']}`]({rel}){sup_tag} |"
            )
            ledger_rows.append((vdate, rec.slug, row))

    ledger_rows.sort(key=lambda x: (x[0], x[1]), reverse=True)

    lines: list[str] = [
        "# Model2Metal Permanent Contributor & Pomavia Lab Verification Ledger",
        "",
        "> Auto-generated from `models/*/*/profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`).",
        "> Verified in CI (`m2m leaderboard --check`). Do not hand-edit.",
        "",
        "## Governance Model: Community Submission + Pomavia Lab Testing (`用户提交 + Pomavia Lab 真机复现测试`)",
        "",
        "Model2Metal operates on a strict two-stage **Community Submission + Hardware Lab Verification** workflow:",
        "",
        "1. **Community Submission (`用户提交`)**: Any developer can submit an engine recipe, quantization config, runtime Python hook, online weight-surgery script, or custom Metal kernel via GitHub Pull Request or Issue (`m2m challenge`). Even if you do not own a 256 GB / 512 GB Mac Studio, you can submit the recipe/patch for lab testing.",
        "2. **Pomavia Lab Bare-Metal Reproduction (`Pomavia Lab 真机复现`)**: **[Pomavia Lab](https://pomavia.com)** acts as the official hardware verification lab of Model2Metal. Every accepted submission is reproduced on physical Apple Silicon machines under standardized conditions (`iogpu.wired_limit_mb` baseline, cold-cache prefill/warm diffusion split, `vm_stat` wired memory audit, `iostat` NVMe swap check, and mandatory `3/3` deterministic / visual quality verification).",
        f"3. **Permanent Attribution (`永久记录`)**: Every benchmark profile that passes **Pomavia Lab** bare-metal reproduction—along with its `contributor` GitHub handle—is **permanently recorded** in `models/*/*/profiles/*.yaml`, [LEADERBOARD.md](LEADERBOARD.md), this `CONTRIBUTORS.md` ledger, and [model2metal.dev]({with_utm('https://model2metal.dev/', medium='docs')}). Even when a speed record is later surpassed by a newer breakthrough (`status: superseded`), historical verified records remain permanently preserved in the repository and model optimization timelines.",
        "",
        f"- **Total Verified Contributors**: `{len(contrib_stats)}`",
        f"- **Total Pomavia Lab Verified Profiles**: `{total_profiles}` across `{total_models}` frontier models",
        "",
        "---",
        "",
        "## 1. Permanent Contributor Hall of Fame",
        "",
        "| Contributor | Verified Profiles | Models Contributed | Hardware Tiers | First Verified | Latest Verified | Verification Lab |",
        "| :--- | ---: | ---: | :--- | :--- | :--- | :--- |",
    ]

    for handle, st in sorted(contrib_stats.items(), key=lambda kv: (-kv[1]["count"], kv[0])):
        chips_str = ", ".join(sorted(st["chips"]))
        labs_str = ", ".join(f"`{lb}`" for lb in sorted(st["labs"]))
        lines.append(
            f"| [`{handle}`](https://github.com/{st['gh']}) "
            f"| **{st['count']}** "
            f"| {len(st['models'])} "
            f"| {chips_str} "
            f"| `{st['first_date'] or '—'}` "
            f"| `{st['latest_date'] or '—'}` "
            f"| {labs_str} |"
        )

    lines.extend([
        "",
        "## 2. Complete Pomavia Lab Bare-Metal Verification Ledger",
        "",
        "| Verified Date | Contributor | Model | Hardware | Engine & Quant | Verified Performance | Roofline | Verified By | Profile YAML |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |",
    ])
    lines.extend(r for _, _, r in ledger_rows)
    lines.extend([
        "",
        "---",
        "",
        "*Want your optimization recipe reproduced on real Apple Silicon hardware and permanently recorded here? Open a PR or [Beat This Speed Issue](https://github.com/Pomavia-Lab/Model2Metal/issues/new?template=beat-this-speed.yml) — see [CONTRIBUTING.md](CONTRIBUTING.md).*",
        "",
    ])
    return "\n".join(lines)


def render_matrix(records: list[ModelRecord]) -> str:
    total_models = len(records)
    total_profiles = sum(len(r.profiles) for r in records)

    verified_cells = 0
    exp_only_cells = 0
    pending_cells = 0
    for rec in records:
        by_b: dict[str, list[dict[str, Any]]] = {}
        for p in rec.profiles:
            by_b.setdefault(_profile_bracket_id(p), []).append(p)
        for bid, _, max_ram in MATRIX_BRACKETS:
            if bid in by_b:
                if any(classify_usability_tier(rec.category, p)["is_recommendable"] for p in by_b[bid]):
                    verified_cells += 1
                else:
                    exp_only_cells += 1
            elif rec.min_ram_gb <= max_ram:
                pending_cells += 1

    def _fmt_cell(rec: ModelRecord, bid: str, max_ram: int, profs: list[dict[str, Any]]) -> str:
        if profs:
            best = _pick_best_profile(rec.category, profs)
            ut = classify_usability_tier(rec.category, best)
            rel = Path(best["_file"]).as_posix()
            if rec.category in ("llm", "vlm"):
                _, tg_val = _best_tg(best, rec.category)
                val_txt = f"{tg_val:.1f} tok/s"
            else:
                _, gs = _best_media_gen(rec.category, best, decimals=2)
                val_txt = f"{gs:.2f}s" if gs < 10 else f"{gs:.1f}s"
            extra = f" *(+{len(profs) - 1})*" if len(profs) > 1 else ""
            if ut["tier"] == "experimental":
                return f"[🟠 **{val_txt}** *(Exp)*]({rel}){extra}"
            return f"[✅ **{val_txt}**]({rel}){extra}"
        if rec.min_ram_gb > max_ram:
            return "—"
        return "🟡 Pending"

    def _render_modality_table(cat_filter: tuple[str, ...]) -> list[str]:
        hdr = "| Model | Min RAM | " + " | ".join(lbl for _, lbl, _ in MATRIX_BRACKETS) + " |"
        sep = "| :--- | ---: | " + " | ".join(":---:" for _ in MATRIX_BRACKETS) + " |"
        out = [hdr, sep]
        subset = [r for r in records if r.category in cat_filter]
        subset.sort(key=lambda r: (r.min_ram_gb, r.slug))
        for rec in subset:
            by_b: dict[str, list[dict[str, Any]]] = {}
            for p in rec.profiles:
                by_b.setdefault(_profile_bracket_id(p), []).append(p)
            cells = [_fmt_cell(rec, bid, max_ram, by_b.get(bid, [])) for bid, _, max_ram in MATRIX_BRACKETS]
            out.append(f"| {_model_link(rec)} | `{rec.min_ram_gb} GB` | " + " | ".join(cells) + " |")
        return out

    def hardware(p):
        return int(p["ram_gb"]), re.sub(r"\s*\([^)]*\)", "", p["chip"]).removeprefix("Apple ")

    tiers = sorted({hardware(p) for rec in records for p in rec.profiles})
    exact = [
        "## Verified results by chip and memory",
        "",
        "Each column covers one chip and memory size. Decode uses v1.0 peak or v1.1/v2.0 average throughput. "
        "Image and video times are in seconds. Compare like protocols and workloads only.",
        "",
        "| Model | " + " | ".join(f"{chip} · {ram} GB" for ram, chip in tiers) + " |",
        "| :--- |" + " ---: |" * len(tiers),
    ]
    for rec in sorted(records, key=lambda r: (r.category != "llm", r.category, r.slug)):
        groups = defaultdict(list)
        for prof in rec.profiles:
            groups[hardware(prof)].append(prof)
        cells = []
        for tier in tiers:
            candidates = groups[tier]
            if not candidates:
                cells.append("—")
                continue
            best = _pick_best_profile(rec.category, candidates)
            badge = "🟠 (Exp) " if not classify_usability_tier(rec.category, best)["is_recommendable"] else ""
            value = (_best_tg(best, rec.category)[0] + " tok/s" if rec.category in ("llm", "vlm")
                     else _best_media_gen(rec.category, best)[0])
            cells.append(f"[{badge}{value}]({_result_url(rec, best, medium='matrix')})")
        exact.append(f"| {_model_link(rec)} | " + " | ".join(cells) + " |")

    lines: list[str] = [
        "# Model2Metal Hardware × Model Quick-Lookup Matrix",
        "",
        "> Auto-generated from `models/*/*/profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`).",
        "> Verified in CI on every Pull Request (`m2m leaderboard --check`). Do not hand-edit.",
        "",
        f"- **Tracked Frontier Models**: `{total_models}` (`llm`, `image`, `video`) · **Verified Profiles**: `{total_profiles}`",
        f"- **Memory bracket coverage**: `{verified_cells}` usable/smooth model-tier cells (`✅`) · `{exp_only_cells}` experimental slow-only cells (`🟠`) · `{pending_cells}` runnable open slots (`🟡 Pending`, PRs welcome!)",
        f"- **Navigation**: **[LEADERBOARD.md](LEADERBOARD.md)** (Full Metrics) · **[CONTRIBUTORS.md](CONTRIBUTORS.md)** (Permanent Ledger) · **[model2metal.dev]({with_utm('https://model2metal.dev/', medium='matrix')})** (Interactive Advisor)",
        "",
        *exact,
        "",
        "<details><summary>Memory bracket summary across chips</summary>",
        "",
        "### Legend & Apple Silicon Hardware Constraints",
        "- **`✅ <Headline Speed>`**: Bare-metal verified by **[Pomavia Lab](https://pomavia.com)** at practical usability speed (**🟢 Smooth / 🟡 Usable**: LLM `TG≥15 tok/s & PP@4K≥60`, Image `≤180s`, Video `≤900s`) — click to open the exact reproducible profile YAML (`*(+N)*` indicates additional companion profiles in the same tier).",
        "- **`🟠 <Speed> (Exp)`**: Verified **Experimental / Slow** batch-only tier (LLM `TG 8–15` or `PP@4K 30–60`, Image `180–300s`, Video `900–1800s`) — never recommended for daily use and never lowers `min_ram_gb`. Configs slower than the hard floor (LLM `TG<8` or `PP@4K<30`, Image `>300s`, Video `>1800s`) are rejected by CI.",
        "- **`🟡 Pending`**: Fits within Unified Memory (`min_ram_gb <= tier`), awaiting bare-metal verification — submit via `m2m challenge` or [CONTRIBUTING.md](CONTRIBUTING.md).",
        "- **`—`**: Exceeds physical Unified Memory capacity for this tier.",
        "- **Real Apple Silicon Lineup Notes**: Mac mini jumped directly from **M4 / M4 Pro → M6 (2nm)** (no M5 Mac mini); binned 32-core **M4/M5 Max** is **36 GB**; **192 GB** is exclusive to **M2 Ultra**; **512 GB** is exclusive to full 80-core **M3/M5 Ultra**.",
        "",
        "## 1. Large Language Models (LLM / VLM)",
        "",
        "Cells show headline single-stream decode throughput (`tok/s`) for the recommended profile in each Unified Memory bracket.",
        "",
        *_render_modality_table(("llm", "vlm")),
        "",
        "## 2. Image Generation",
        "",
        "Cells show primary generation latency (seconds, lower is faster).",
        "",
        *_render_modality_table(("image",)),
        "",
        "## 3. Video & Audio-Video Generation",
        "",
        "Cells show primary wall-clock generation time (seconds, lower is faster).",
        "",
        *_render_modality_table(("video",)),
        "",
        "</details>",
        "",
        "## 4. Three-Point Baseline Ruler (Out-of-Box Baseline → Model2Metal Tuned → Apple Silicon Roofline)",
        "",
        "Every verified profile is anchored against **three points** on the same physical Mac: **① Out-of-Box Stock Baseline**, **② Model2Metal Tuned Result**, and **③ Apple Silicon Physical Roofline Ceiling** (`model2metal/roofline.py`).",
        "",
    ]

    def _build_tp_rows(
        profs_iter: list[tuple[ModelRecord, dict[str, Any]]],
    ) -> tuple[list[tuple[float, str]], list[tuple[str, float, str]]]:
        llm_rows: list[tuple[float, str]] = []
        media_rows: list[tuple[str, float, str]] = []
        for rec, p in profs_iter:
            rf = compute_profile_roofline(rec.category, rec.meta, p)
            tp = compute_three_point_ruler(rec.category, p, rf, rec.meta)
            dual_sp = _speedup(rec.category, p)
            sp_str = dual_sp if dual_sp != "—" else _fmt_speedup_val(tp.get("speedup"))
            b_lbl = f" *({tp['baseline_short_label']})*" if tp.get("baseline_short_label") else ""
            p_badge = _precision_badge(p)
            if rec.category in ("llm", "vlm"):
                if tp["has_baseline"] and tp["headline_base"] is not None:
                    base_str = f"`{tp['headline_base']:,.1f}` {tp['headline_unit']}{b_lbl}"
                    tuned_str = f"**{tp['headline_tuned']:,.1f}** {tp['headline_unit']} {p_badge}"
                else:
                    base_str = "—"
                    tuned_str = f"**{tp['tuned_val']:,.1f}** tok/s {p_badge}"
                ceil_str = f"`{tp['ceiling_val']:,.1f}` tok/s (`{tp['tuned_pct']:.1f}%` {rf['short_tag_en']})"
                row = (
                    f"| {_model_link(rec)} "
                    f"| {_short_chip(p['chip'], int(p['ram_gb']))} "
                    f"| {base_str} "
                    f"| {tuned_str} "
                    f"| {sp_str} "
                    f"| {ceil_str} "
                    f"| {_profile_link(rec, p, medium='matrix')} |"
                )
                llm_rows.append((float(tp["tuned_val"]), row))
            else:
                base_str = f"`{tp['baseline_val']:.2f}s`{b_lbl}" if (tp["has_baseline"] and tp["baseline_val"] is not None) else "—"
                tuned_str = f"**{tp['tuned_val']:.2f}s** {p_badge}"
                ceil_str = f"`{tp['ceiling_val']:.2f}s` floor (`{tp['tuned_pct']:.1f}%` {rf['short_tag_en']})"
                row = (
                    f"| {_model_link(rec)} "
                    f"| {_short_chip(p['chip'], int(p['ram_gb']))} "
                    f"| {base_str} "
                    f"| {tuned_str} "
                    f"| {sp_str} "
                    f"| {ceil_str} "
                    f"| {_profile_link(rec, p, medium='matrix')} |"
                )
                media_rows.append((rec.category, float(tp["tuned_val"]), row))
        llm_rows.sort(key=lambda x: x[0], reverse=True)
        media_rows.sort(key=lambda x: (x[0], x[1]))
        return llm_rows, media_rows

    # 4.1a / 4.2a: Flagship 256 GB (M5 Ultra) recommended profiles
    flagship_items = [
        (rec, p)
        for rec in records
        for p in ([x for x in rec.profiles if x.get("recommended")] or rec.profiles[:1])
        if _is_m5_ultra_256g(p["chip"], int(p.get("ram_gb") or 0))
    ]
    llm_tp_256, media_tp_256 = _build_tp_rows(flagship_items)

    # 4.1b / 4.2b: Mainstream 24 GB (Apple M4 Pro & Apple M4) tier-recommended profiles
    tier24_items: list[tuple[ModelRecord, dict[str, Any]]] = []
    for rec in records:
        pro24 = [p for p in rec.profiles if _is_m4_pro_24g(p["chip"], int(p["ram_gb"]))]
        base24 = [p for p in rec.profiles if _is_m4_base_24g(p["chip"], int(p["ram_gb"]))]
        for grp in (pro24, base24):
            if not grp:
                continue
            tier_recs = [p for p in grp if p.get("tier_recommended")]
            chosen = tier_recs[0] if tier_recs else _pick_best_profile(rec.category, grp)
            tier24_items.append((rec, chosen))
    llm_tp_24, media_tp_24 = _build_tp_rows(tier24_items)

    # 4.1c / 4.2c: Future-proof auto-expansion for any additional verified (chip, ram_gb) tiers
    extra_tp_items: list[tuple[ModelRecord, dict[str, Any]]] = []
    for rec in records:
        extra_by_hw: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for p in rec.profiles:
            ram = int(p.get("ram_gb") or 0)
            if _is_m5_ultra_256g(p["chip"], ram) or _is_m4_pro_24g(p["chip"], ram) or _is_m4_base_24g(p["chip"], ram):
                continue
            extra_by_hw[(p["chip"], ram)].append(p)
        for hw_key in sorted(extra_by_hw, key=lambda x: (x[1], x[0])):
            grp = extra_by_hw[hw_key]
            tier_recs = [p for p in grp if p.get("tier_recommended") or p.get("recommended")]
            chosen = tier_recs[0] if tier_recs else _pick_best_profile(rec.category, grp)
            extra_tp_items.append((rec, chosen))
    llm_tp_extra, media_tp_extra = _build_tp_rows(extra_tp_items)

    lines.extend([
        "### 4.1a LLM / VLM — Flagship 256 GB (Apple M5 Ultra)",
        "",
        "| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Roofline Ceiling (η%) | Profile |",
        "| :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
    ])
    lines.extend(r for _, r in llm_tp_256)

    if llm_tp_24:
        lines.extend([
            "",
            "### 4.1b LLM / VLM — Mainstream 24 GB (Apple M4 Pro & Apple M4, Zero `sudo`)",
            "",
            "| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Roofline Ceiling (η%) | Profile |",
            "| :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
        ])
        lines.extend(r for _, r in llm_tp_24)

    if llm_tp_extra:
        lines.extend([
            "",
            "### 4.1c LLM / VLM — Additional Verified Mac Tiers",
            "",
            "| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Roofline Ceiling (η%) | Profile |",
            "| :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
        ])
        lines.extend(r for _, r in llm_tp_extra)

    lines.extend([
        "",
        "### 4.2a Image & Video — Flagship 256 GB (Apple M5 Ultra)",
        "",
        "| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Compute Floor (η%) | Profile |",
        "| :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
    ])
    lines.extend(r for _, _, r in media_tp_256)

    if media_tp_24:
        lines.extend([
            "",
            "### 4.2b Image & Video — Mainstream 24 GB (Apple M4 Pro & Apple M4, Zero-Swap)",
            "",
            "| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Compute Floor (η%) | Profile |",
            "| :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
        ])
        lines.extend(r for _, _, r in media_tp_24)

    if media_tp_extra:
        lines.extend([
            "",
            "### 4.2c Image & Video — Additional Verified Mac Tiers",
            "",
            "| Model | Hardware | ① Stock Baseline | ② Model2Metal Tuned | Speedup | ③ Silicon Compute Floor (η%) | Profile |",
            "| :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
        ])
        lines.extend(r for _, _, r in media_tp_extra)

    lines.extend([
        "",
        "---",
        "",
        "*Own an unverified Apple Silicon tier (`🟡 Pending`)? Submit a reproducible profile via [CONTRIBUTING.md](CONTRIBUTING.md) or `m2m challenge` — **Pomavia Lab** reproduces accepted entries on bare metal and permanently records your `@handle` in [CONTRIBUTORS.md](CONTRIBUTORS.md).*",
        "",
    ])
    return "\n".join(lines)


def inject_readme_sections(template_text: str, sections: dict[str, str], filename: str) -> str:
    """Replace all canonical <!-- M2M:<KEY>:START/END --> blocks inside a README file."""
    out = template_text.replace("\r\n", "\n")
    for key in README_SECTION_KEYS:
        start_tag = f"<!-- M2M:{key}:START -->"
        end_tag = f"<!-- M2M:{key}:END -->"
        if out.count(start_tag) != 1 or out.count(end_tag) != 1:
            raise ValueError(f"{filename}: missing or duplicate auto-sync marker {start_tag} ... {end_tag}")
        start_idx = out.index(start_tag)
        end_idx = out.index(end_tag)
        if start_idx >= end_idx:
            raise ValueError(f"{filename}: malformed auto-sync marker order {start_tag} ... {end_tag}")
        body = sections[key].strip()
        replacement = f"{start_tag}\n{body}\n{end_tag}"
        out = out[:start_idx] + replacement + out[end_idx + len(end_tag):]
    if not out.endswith("\n"):
        out += "\n"
    return out


def _render_readme_badges(records: list[ModelRecord], lang: str) -> str:
    total_models = len(records)
    total_profiles = sum(len(r.profiles) for r in records)
    hw_count = len({(p["chip"], int(p["ram_gb"])) for r in records for p in r.profiles})

    if lang == "zh":
        return "\n".join([
            f"[![Website](https://img.shields.io/badge/官网交互榜单-model2metal.dev-0ea5e9.svg)]({with_utm('https://model2metal.dev/zh-cn/', medium='readme_hero')})",
            "[![CI](https://github.com/Pomavia-Lab/Model2Metal/actions/workflows/ci.yml/badge.svg)](https://github.com/Pomavia-Lab/Model2Metal/actions/workflows/ci.yml)",
            "[![Verification Lab](https://img.shields.io/badge/官方真机测试方-Pomavia_Lab-10b981.svg)](https://pomavia.com)",
            "[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)",
            "[![Platform](https://img.shields.io/badge/Platform-Apple_Silicon_(M1--M6)-black.svg?logo=apple)](docs/laws/01-system-baseline.md)",
            f"[![Models](https://img.shields.io/badge/前沿模型-{total_models}_款已收录-brightgreen.svg)](LEADERBOARD.md)",
            f"[![Profiles](https://img.shields.io/badge/Pomavia_真机核验-{total_profiles}_套配置-orange.svg)](CONTRIBUTORS.md)",
            f"[![Hardware](https://img.shields.io/badge/已点亮真机-{hw_count}_款_Mac_机型-8b5cf6.svg)](MATRIX.md)",
            "[![PRs Welcome](https://img.shields.io/badge/欢迎社区共建-PR_Welcome-ff69b4.svg)](CONTRIBUTING.md)",
        ])

    return "\n".join([
        f"[![Website](https://img.shields.io/badge/Website-model2metal.dev-0ea5e9.svg)]({with_utm('https://model2metal.dev/', medium='readme_hero')})",
        "[![CI](https://github.com/Pomavia-Lab/Model2Metal/actions/workflows/ci.yml/badge.svg)](https://github.com/Pomavia-Lab/Model2Metal/actions/workflows/ci.yml)",
        "[![Verification Lab](https://img.shields.io/badge/Hardware_Lab-Pomavia_Lab-10b981.svg)](https://pomavia.com)",
        "[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)",
        "[![Platform](https://img.shields.io/badge/Platform-Apple_Silicon_(M1--M6)-black.svg?logo=apple)](docs/laws/01-system-baseline.md)",
        f"[![Models](https://img.shields.io/badge/Models-{total_models}_Frontier_Models-brightgreen.svg)](LEADERBOARD.md)",
        f"[![Profiles](https://img.shields.io/badge/Pomavia_Verified-{total_profiles}_Configs-orange.svg)](CONTRIBUTORS.md)",
        f"[![Hardware](https://img.shields.io/badge/Verified_Macs-{hw_count}_Mac_Tiers-8b5cf6.svg)](MATRIX.md)",
        "[![PRs Welcome](https://img.shields.io/badge/PRs-Welcome-ff69b4.svg)](CONTRIBUTING.md)",
    ])


def _render_readme_whats_new(records: list[ModelRecord], lang: str, max_batches: int = 4) -> str:
    groups: dict[tuple[str, str, int], list[tuple[ModelRecord, dict[str, Any], dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for rec in records:
        for p in rec.profiles:
            vdate = str(p.get("verified_date") or "").strip()
            if not _DATE_RE.match(vdate):
                continue
            rf = compute_profile_roofline(rec.category, rec.meta, p)
            tp = compute_three_point_ruler(rec.category, p, rf, rec.meta)
            groups[(vdate, p["chip"], int(p["ram_gb"]))].append((rec, p, rf, tp))

    ordered_keys = sorted(
        groups.keys(),
        key=lambda k: (k[0], len(groups[k]), k[2], k[1]),
        reverse=True,
    )[:max_batches]

    lines: list[str] = []
    for vdate, chip, ram in ordered_keys:
        items = groups[(vdate, chip, ram)]
        by_slug: dict[str, list[tuple[ModelRecord, dict[str, Any], dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for item in items:
            by_slug[item[0].slug].append(item)

        best_per_model: list[tuple[ModelRecord, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        for slug_items in by_slug.values():
            rec0 = slug_items[0][0]
            best_p = _pick_best_profile(rec0.category, [x[1] for x in slug_items])
            chosen = next(x for x in slug_items if x[1] is best_p)
            best_per_model.append(chosen)

        llm_cands = [x for x in best_per_model if x[0].category in ("llm", "vlm")]
        media_cands = [x for x in best_per_model if x[0].category not in ("llm", "vlm")]

        llm_cands.sort(key=lambda x: _best_tg(x[1], x[0].category)[1], reverse=True)
        media_cands.sort(
            key=lambda x: (
                -(float(x[3]["speedup"]) if x[3].get("speedup") else 0.0),
                _best_media_gen(x[0].category, x[1])[1],
            )
        )

        selected: list[tuple[ModelRecord, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        selected.extend(llm_cands[:3])
        if media_cands:
            selected.append(media_cands[0])
        if len(selected) < 4:
            for cand in llm_cands[3:] + media_cands[1:]:
                if len(selected) >= 4:
                    break
                selected.append(cand)

        hl_parts: list[str] = []
        for rec, prof, _, tp in selected[:1]:
            rel = Path(prof["_file"]).as_posix()
            sp_info = extract_headline_speedup(rec.category, prof)
            sp_num = sp_info.get("primary") if sp_info.get("primary") is not None else tp.get("speedup")
            sp_s = _fmt_speedup_inline(sp_num)
            if rec.category in ("llm", "vlm"):
                _, tg_val = _best_tg(prof, rec.category)
                hl_parts.append(f"[**{_esc_cell(rec.name)}**]({rel}) **{tg_val:,.1f} tok/s** v{prof.get('bench_spec_version') or '1.0'}{sp_s}")
            else:
                _, gs = _best_media_gen(rec.category, prof)
                hl_parts.append(f"[**{_esc_cell(rec.name)}**]({rel}) **{_fmt_latency(gs)}**{sp_s}")

        n_models = len(by_slug)
        n_configs = len(items)
        rem = n_models - len(hl_parts)
        hw_str = _clean_hw_label(chip, ram)
        joined = " · ".join(hl_parts)
        if lang == "zh":
            more = f" 等共 {n_models} 款模型" if rem > 0 else ""
            lines.append(f"- **`{vdate}` · {hw_str}**（*{n_models} 款模型 / {n_configs} 套实测配置*）：{joined}{more}")
        else:
            unit = "model" if rem == 1 else "models"
            more = f" *(+{rem} more {unit})*" if rem > 0 else ""
            lines.append(f"- **`{vdate}` · {hw_str}** (*{n_configs} configs across {n_models} models*): {joined}{more}")

    lines.append("")
    if lang == "zh":
        lines.append(
            "> 以上动态由 `m2m leaderboard` 自动从 `models/*/*/profiles/*.yaml` 提取更新 · "
            "查看完整历史请访问 **[全机型矩阵 MATRIX.md](MATRIX.md)** · **[全量榜单 LEADERBOARD.md](LEADERBOARD.md)** · **[永久贡献者账本 CONTRIBUTORS.md](CONTRIBUTORS.md)**。"
        )
    else:
        lines.append(
            "> Auto-updated from `models/*/*/profiles/*.yaml` by `m2m leaderboard` · "
            "Explore full records in **[MATRIX.md](MATRIX.md)** · **[LEADERBOARD.md](LEADERBOARD.md)** · **[CONTRIBUTORS.md](CONTRIBUTORS.md)**."
        )
    return "\n".join(lines)


def _render_single_hw_tables(
    records: list[ModelRecord],
    chip: str,
    ram_gb: int,
    lang: str,
    llm_title: str,
    media_title: str,
) -> list[str]:
    llm_rows: list[tuple[float, str]] = []
    media_rows: list[tuple[int, float, str]] = []

    for rec in records:
        matching = [p for p in rec.profiles if p["chip"] == chip and int(p["ram_gb"]) == ram_gb]
        if not matching:
            continue
        best = _pick_best_profile(rec.category, matching)
        rf = compute_profile_roofline(rec.category, rec.meta, best)
        tp = compute_three_point_ruler(rec.category, best, rf, rec.meta)
        m = best["metrics"]
        rel = Path(best["_file"]).as_posix()
        recipe_lbl = f"{_precision_badge(best)} · {_compact_engine_quant(best)}"
        dual_sp = _speedup(rec.category, best)
        sp_str = dual_sp if dual_sp != "—" else _fmt_speedup_val(tp.get("speedup"))
        mem_str = _peak_mem(m)
        extra_cnt = f" *(+{len(matching) - 1})*" if len(matching) > 1 else ""

        if rec.category in ("llm", "vlm"):
            pp_str, _ = _best_pp(best)
            _, tg_val = _best_tg(best, rec.category)
            tg_cell = f"[**{tg_val:,.1f} tok/s**]({rel}){extra_cnt}"
            lctx = _best_long_ctx(m)
            row = (
                f"| {_model_link(rec)} "
                f"| {recipe_lbl} "
                f"| {pp_str} "
                f"| {tg_cell} "
                f"| {lctx} "
                f"| {sp_str} "
                f"| {mem_str} |"
            )
            llm_rows.append((tg_val, row))
        else:
            _, gs = _best_media_gen(rec.category, best)
            res = _esc_cell(str(m.get("resolution", "—")))
            steps = m.get("steps", "—")
            if rec.category == "video":
                dur = m.get("duration_s")
                spec = f"`{res}` · {dur}s ({steps}-step)" if dur else f"`{res}` ({steps}-step)"
                mod_lbl = "视频" if lang == "zh" else "Video"
            else:
                spec = f"`{res}` ({steps}-step)"
                mod_lbl = "文生图" if lang == "zh" else "Image"
            lat_cell = f"[**{_fmt_latency(gs)}**]({rel}){extra_cnt}"
            row = (
                f"| {_model_link(rec)} "
                f"| {mod_lbl} "
                f"| {recipe_lbl} "
                f"| {spec} "
                f"| {lat_cell} "
                f"| {sp_str} "
                f"| {mem_str} |"
            )
            media_rows.append((0 if rec.category == "image" else 1, gs, row))

    llm_rows.sort(key=lambda x: x[0], reverse=True)
    media_rows.sort(key=lambda x: (x[0], x[1]))

    out: list[str] = []
    if llm_rows:
        out.append(f"#### {llm_title}")
        out.append("")
        if lang == "zh":
            out.append("| 模型 | 最优引擎与调优配方 | Prefill @4K | Decode 速度 | 长上下文 Decode | 提速倍数 | 峰值显存 |")
        else:
            out.append("| Model | Winning Engine & Recipe | Prefill @4K | Decode | Long-Ctx Decode | vs Stock | Peak Wired |")
        out.append("| :--- | :--- | ---: | ---: | ---: | :--- | ---: |")
        out.extend(r for _, r in llm_rows)
        out.append("")

    if media_rows:
        out.append(f"#### {media_title}")
        out.append("")
        if lang == "zh":
            out.append("| 模型 | 模态 | 最优引擎与调优配方 | 输出规格 | 实测耗时 | 提速倍数 | 峰值显存 |")
        else:
            out.append("| Model | Modality | Winning Engine & Recipe | Target Spec | Verified Latency | vs Stock | Peak Wired |")
        out.append("| :--- | :--- | :--- | :--- | ---: | :--- | ---: |")
        out.extend(r for _, _, r in media_rows)
        out.append("")

    return out


def _render_readme_headlines(records: list[ModelRecord], lang: str) -> str:
    total_models = len(records)
    total_profiles = sum(len(r.profiles) for r in records)
    lines: list[str] = []
    covered_hw: set[tuple[str, int]] = set()

    # --- Block A: Mainstream 24 GB Macs (M4 Pro 24 GB vs Base M4 24 GB, Zero-Swap) ---
    m4_pro_chips = {p["chip"] for r in records for p in r.profiles if _is_m4_pro_24g(p["chip"], int(p["ram_gb"]))}
    m4_base_chips = {p["chip"] for r in records for p in r.profiles if _is_m4_base_24g(p["chip"], int(p["ram_gb"]))}
    if m4_pro_chips or m4_base_chips:
        for c in m4_pro_chips | m4_base_chips:
            covered_hw.add((c, 24))

        llm_24_rows: list[tuple[float, str]] = []
        media_24_rows: list[tuple[int, float, str]] = []

        for rec in records:
            pro_list = [p for p in rec.profiles if _is_m4_pro_24g(p["chip"], int(p["ram_gb"]))]
            base_list = [p for p in rec.profiles if _is_m4_base_24g(p["chip"], int(p["ram_gb"]))]
            if not pro_list and not base_list:
                continue

            best_pro = _pick_best_profile(rec.category, pro_list) if pro_list else None
            best_base = _pick_best_profile(rec.category, base_list) if base_list else None
            lead = best_pro or best_base
            assert lead is not None

            speedups: list[float] = []
            for p_opt in (best_pro, best_base):
                if p_opt is not None:
                    sp_info = extract_headline_speedup(rec.category, p_opt)
                    if sp_info.get("primary"):
                        speedups.append(float(sp_info["primary"]))
                    else:
                        rf = compute_profile_roofline(rec.category, rec.meta, p_opt)
                        tp = compute_three_point_ruler(rec.category, p_opt, rf, rec.meta)
                        if tp.get("speedup"):
                            speedups.append(float(tp["speedup"]))
            max_sp_str = _fmt_speedup_val(max(speedups) if speedups else None)
            mem_range = _fmt_mem_range([p for p in (best_pro, best_base) if p is not None])
            recipe_lbl = f"{_precision_badge(lead)} · {_compact_engine_quant(lead, max_quant=30)}"

            if rec.category in ("llm", "vlm"):
                def _fmt_24_llm_cell(p_opt: dict[str, Any] | None, peers: list[dict[str, Any]]) -> tuple[str, float]:
                    if p_opt is None:
                        return "—", 0.0
                    rel = Path(p_opt["_file"]).as_posix()
                    _, tg_val = _best_tg(p_opt, rec.category)
                    b4_vals = [float(x["metrics"]["tg_batch4_tok_s"]) for x in peers if x["metrics"].get("tg_batch4_tok_s")]
                    if b4_vals:
                        sub = f" *(B4: {max(b4_vals):.0f})*"
                    else:
                        _, pp_val = _best_pp(p_opt)
                        sub = f" *(PP {pp_val:.0f})*" if pp_val > 0 else ""
                    return f"[**{tg_val:,.1f} tok/s**]({rel}){sub}", tg_val

                pro_cell, pro_val = _fmt_24_llm_cell(best_pro, pro_list)
                base_cell, base_val = _fmt_24_llm_cell(best_base, base_list)
                row = (
                    f"| {_model_link(rec)} "
                    f"| {recipe_lbl} "
                    f"| {pro_cell} "
                    f"| {base_cell} "
                    f"| {max_sp_str} "
                    f"| {mem_range} |"
                )
                llm_24_rows.append((pro_val or base_val, row))
            else:
                def _fmt_24_media_cell(p_opt: dict[str, Any] | None) -> tuple[str, float]:
                    if p_opt is None:
                        return "—", 99999.0
                    rel = Path(p_opt["_file"]).as_posix()
                    _, gs = _best_media_gen(rec.category, p_opt)
                    return f"[**{_fmt_latency(gs)}**]({rel})", gs

                pro_cell, pro_gs = _fmt_24_media_cell(best_pro)
                base_cell, base_gs = _fmt_24_media_cell(best_base)
                mod_lbl = ("视频" if lang == "zh" else "Video") if rec.category == "video" else ("文生图" if lang == "zh" else "Image")
                row = (
                    f"| {_model_link(rec)} "
                    f"| {mod_lbl} "
                    f"| {recipe_lbl} "
                    f"| {pro_cell} "
                    f"| {base_cell} "
                    f"| {max_sp_str} "
                    f"| {mem_range} |"
                )
                media_24_rows.append((0 if rec.category == "image" else 1, min(pro_gs, base_gs), row))

        llm_24_rows.sort(key=lambda x: x[0], reverse=True)
        media_24_rows.sort(key=lambda x: (x[0], x[1]))

        n_24_models = len(llm_24_rows) + len(media_24_rows)
        n_24_profs = sum(
            1 for r in records for p in r.profiles
            if _is_m4_pro_24g(p["chip"], int(p["ram_gb"])) or _is_m4_base_24g(p["chip"], int(p["ram_gb"]))
        )
        if lang == "zh":
            lines.append(f"### 1. 大众主力 24 GB 机型（Apple M4 Pro · 24 GB vs Apple M4 · 24 GB —— {n_24_models} 款前沿模型零换页全解锁，{n_24_profs} 套实测）")
            lines.append("")
            lines.append("#### 1.1 24 GB 前沿大语言模型（零 `sudo` · 零 NVMe 换页）")
            lines.append("")
            lines.append("| 模型 | 24GB 零换页最优引擎与方案 | M4 Pro · 24 GB (273 GB/s) | M4 · 24 GB (120 GB/s) | 最高提速倍数 | 峰值显存 |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
        else:
            lines.append(f"### 1. Mainstream 24 GB Macs (Apple M4 Pro · 24 GB vs. Apple M4 · 24 GB — All {n_24_models} Runnable Models Zero-Swap, {n_24_profs} Configs)")
            lines.append("")
            lines.append("#### 1.1 24 GB Frontier LLMs (Zero `sudo` · Zero NVMe Swap)")
            lines.append("")
            lines.append("| Model | Winning 24 GB Engine & Strategy | M4 Pro · 24 GB (273 GB/s) | M4 · 24 GB (120 GB/s) | Max vs Stock | Peak Wired |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
        lines.extend(r for _, r in llm_24_rows)
        lines.append("")

        if media_24_rows:
            if lang == "zh":
                lines.append("#### 1.2 24 GB 文生图与视频生成（全量零换页 + 视觉验收）")
                lines.append("")
                lines.append("| 模型 | 模态 | 24GB 零换页最优引擎与方案 | M4 Pro · 24 GB | M4 · 24 GB | 最高提速倍数 | 峰值显存 |")
                lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
            else:
                lines.append("#### 1.2 24 GB Image & Video Generation (Zero-Swap · Visually Verified)")
                lines.append("")
                lines.append("| Model | Modality | Winning 24 GB Engine & Strategy | M4 Pro · 24 GB | M4 · 24 GB | Max vs Stock | Peak Wired |")
                lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
            lines.extend(r for _, _, r in media_24_rows)
            lines.append("")

    # --- Block B: Flagship Workstation (Apple M5 Ultra · 256 GB) ---
    m5_chips = sorted({p["chip"] for r in records for p in r.profiles if _is_m5_ultra_256g(p["chip"], int(p["ram_gb"]))})
    for m5_chip in m5_chips:
        covered_hw.add((m5_chip, 256))
        n_m5_profs = sum(1 for r in records for p in r.profiles if p["chip"] == m5_chip and int(p["ram_gb"]) == 256)
        if lang == "zh":
            lines.append(f"### 2. 旗舰工作站（Apple M5 Ultra · 256 GB —— 纯内存极限与 >256 GB SSD 混推，{n_m5_profs} 套实测）")
            lines.append("")
            lines.extend(_render_single_hw_tables(
                records, m5_chip, 256, lang,
                "2.1 256 GB 前沿大语言模型（含 552B / 753B / 816B 超大参数）",
                "2.2 256 GB 文生图与音画视频生成（含 128 GB 跨档卸载解锁）",
            ))
        else:
            lines.append(f"### 2. Flagship Workstation (Apple M5 Ultra · 256 GB — Pure-RAM & >256 GB Hybrid SSD, {n_m5_profs} Configs)")
            lines.append("")
            lines.extend(_render_single_hw_tables(
                records, m5_chip, 256, lang,
                "2.1 256 GB Frontier LLMs (Up to 552B / 753B / 816B)",
                "2.2 256 GB Image & Video Generation (Incl. 128 GB Offload Unlocks)",
            ))

    # --- Block C: Future-Proof Automatic Tiers for Any Newly Verified Mac Hardware ---
    extra_hw = sorted(
        {(p["chip"], int(p["ram_gb"])) for r in records for p in r.profiles} - covered_hw,
        key=lambda x: (-x[1], x[0]),
    )
    section_idx = 3
    for chip, ram in extra_hw:
        n_profs = sum(1 for r in records for p in r.profiles if p["chip"] == chip and int(p["ram_gb"]) == ram)
        hw_lbl = _clean_hw_label(chip, ram)
        if lang == "zh":
            lines.append(f"### {section_idx}. 新增真机档位（{hw_lbl}，{n_profs} 套实测）")
            lines.append("")
            lines.extend(_render_single_hw_tables(records, chip, ram, lang, f"{section_idx}.1 大语言模型", f"{section_idx}.2 文生图与视频生成"))
        else:
            lines.append(f"### {section_idx}. Verified Tier ({hw_lbl} — {n_profs} Configs)")
            lines.append("")
            lines.extend(_render_single_hw_tables(records, chip, ram, lang, f"{section_idx}.1 Frontier LLMs", f"{section_idx}.2 Image & Video Generation"))
        section_idx += 1

    if lang == "zh":
        lines.append(
            f"> 完整 **{total_profiles}** 套配置（覆盖 **{total_models}** 款前沿模型）详情、三点基线标尺与一键复现命令："
            f"见 **[LEADERBOARD.md](LEADERBOARD.md)**、二维速查表 **[MATRIX.md](MATRIX.md)** 与在线选机榜单 **[model2metal.dev]({with_utm('https://model2metal.dev/zh-cn/', medium='readme_table')})**。"
        )
    else:
        lines.append(
            f"> Full **{total_profiles}-profile** breakdown across all **{total_models}** frontier models, Three-Point Baseline Rulers, and exact commands: "
            f"see **[LEADERBOARD.md](LEADERBOARD.md)**, 2D lookup **[MATRIX.md](MATRIX.md)**, and **[model2metal.dev]({with_utm('https://model2metal.dev/', medium='readme_table')})**."
        )
    return "\n".join(lines)


def _render_readme_hw_summary(records: list[ModelRecord], lang: str) -> str:
    hw_cats: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    for rec in records:
        cat_bucket = "llm" if rec.category in ("llm", "vlm") else rec.category
        for p in rec.profiles:
            hw_cats[(p["chip"], int(p["ram_gb"]))][cat_bucket] += 1

    lines: list[str] = []
    if lang == "zh":
        lines.append("| 芯片与统一内存档位 | LLM 配置 | 文生图配置 | 视频配置 | 点亮状态 |")
    else:
        lines.append("| Chip / RAM Tier | LLM Profiles | Image Profiles | Video Profiles | Status |")
    lines.append("| :--- | :---: | :---: | :---: | :--- |")

    def _fmt_cnt(cnt: int) -> str:
        if cnt <= 0:
            return "—"
        return f"✅ {cnt} 套" if lang == "zh" else f"✅ {cnt} verified"

    verified_platforms = sorted(
        hw_cats.keys(),
        key=lambda x: (-x[1], -(hw_cats[x]["llm"] + hw_cats[x]["image"] + hw_cats[x]["video"]), x[0]),
    )
    for chip, ram in verified_platforms:
        c = hw_cats[(chip, ram)]
        total = c["llm"] + c["image"] + c["video"]
        hw_lbl = _clean_hw_label(chip, ram)
        status = f"[**✅ 已核验 {total} 套配置**](MATRIX.md)" if lang == "zh" else f"[**✅ {total} Configs Verified**](MATRIX.md)"
        lines.append(f"| **{hw_lbl}** | {_fmt_cnt(c['llm'])} | {_fmt_cnt(c['image'])} | {_fmt_cnt(c['video'])} | {status} |")

    roadmap: list[tuple[Callable[[str, int], bool], str, str, bool, str, str]] = [
        (
            lambda ch, r: r <= 18,
            "M1–M6 · 16 GB Entry Macs",
            "M1–M6 · 16 GB 大众入门档",
            True,
            "High-volume entry baseline (Mac mini / MacBook Air 16 GB)",
            "大众高保有量入门档（Mac mini / MacBook Air 16 GB）",
        ),
        (
            lambda ch, r: r >= 512,
            "M3 / M5 Ultra · 512 GB",
            "M3 / M5 Ultra · 512 GB",
            True,
            "Needed for pure-RAM 4-bit 552B / 753B / 816B",
            "待点亮：纯内存满血 4-bit 552B / 753B / 816B",
        ),
        (
            lambda ch, r: r == 192,
            "M2 Ultra · 192 GB",
            "M2 Ultra · 192 GB",
            True,
            "Cross-gen 800 GB/s bandwidth & Hy4-Flash 224B scaling",
            "待点亮：跨代 800 GB/s 带宽与 Hy4-Flash 224B 对照",
        ),
        (
            lambda ch, r: 96 <= r <= 128,
            "M4 Max / M5 Max · 128 GB",
            "M4 Max / M5 Max · 128 GB",
            True,
            "High demand (`Wan2.2` 720p & unlocked `MiniMax-H3` 82.9–88.4 GB)",
            "高需求（`Wan2.2` 720p 及新解锁 `MiniMax-H3` 82.9–88.4 GB）",
        ),
        (
            lambda ch, r: 36 <= r <= 64,
            "M4 Pro / Max & M5 Pro / Max · 36–64 GB",
            "M4 Pro / Max · M5 Pro / Max · 36–64 GB",
            True,
            "Developer sweet-spot (`Qwen4-35B`, `Qwen-Image-2.1`, `Z-Image-Turbo`)",
            "开发机甜点档（`Qwen4-35B`、`Qwen-Image-2.1`、`Z-Image-Turbo`）",
        ),
        (
            lambda ch, r: r == 32 and "M6" in ch,
            "M6 · 32 GB",
            "M6 · 32 GB",
            True,
            "Next-gen 2nm desktop / laptop baseline",
            "新一代 2nm 桌面/笔电入门主力档",
        ),
        (
            lambda ch, r: any(g in ch for g in ("M1", "M2", "M3")) and r < 192,
            "M1 / M2 / M3 Pro & Max",
            "M1 / M2 / M3 Pro & Max",
            True,
            "Compare ANE vs GPU & cross-generation scaling",
            "对比跨代 ANE vs GPU 缩放规律",
        ),
    ]

    pending_badge = "🟡 待点亮" if lang == "zh" else "🟡 PR Welcome"
    for pred, lbl_en, lbl_zh, allow_vid, note_en, note_zh in roadmap:
        if any(pred(ch, r) for ch, r in verified_platforms):
            continue
        lbl = lbl_zh if lang == "zh" else lbl_en
        note = note_zh if lang == "zh" else note_en
        vid_cell = pending_badge if allow_vid else "—"
        lines.append(f"| **{lbl}** | {pending_badge} | {pending_badge} | {vid_cell} | {note} |")

    return "\n".join(lines)


def _first_results(records: list[ModelRecord], lang: str) -> str:
    rec = next((r for r in records if r.slug == "qwen4-35b-a3b"), None)
    if not rec:
        return ""
    zh = lang == "zh"
    lines = [
        f"### {rec.name}",
        "",
        "| Mac | 解码速度 | 口径 | 测试日期 |" if zh else "| Mac | Decode | Method | Tested |",
        "| --- | ---: | --- | --- |",
    ]
    for ram, chip in ((16, "M4"), (24, "M4"), (256, "M5 Ultra")):
        group = [p for p in rec.profiles if p["ram_gb"] == ram
                 and p["chip"].split(" (")[0] == f"Apple {chip}"
                 and classify_usability_tier(rec.category, p)["is_recommendable"]]
        if not group:
            continue
        p = _pick_best_profile(rec.category, group)
        ver = str(p.get("bench_spec_version") or "1.0")
        method = (("历史峰值" if zh else "peak") if ver == "1.0" else ("多任务均速" if zh else "average"))
        lines.append(f"| {chip} · {ram} GB | [{_best_tg(p)[1]:.1f} tok/s]({_result_url(rec, p, lang, medium='readme_table')}) "
                     f"| v{ver} {method} | {p.get('verified_date', '—')} |")
    lines.extend(["", "峰值与均速不能直接比较。点击速度查看对应实测。" if zh else
                  "Peak and average speeds are not directly comparable. Select a speed to inspect that run."])
    return "\n".join(lines)


def _render_readme_guides(records: list[ModelRecord], lang: str) -> str:
    total_models = len(records)
    total_profiles = sum(len(r.profiles) for r in records)
    hw_count = len({(p["chip"], int(p["ram_gb"])) for r in records for p in r.profiles})
    base = "https://model2metal.dev/zh-cn/guides/" if lang == "zh" else "https://model2metal.dev/guides/"
    index_url = with_utm(base, medium="readme_guides")

    lines: list[str] = []
    if lang == "zh":
        lines.append(
            f"基于 **{hw_count} 款已核验 Apple Silicon 真机**、**{total_models} 款模型**与 **{total_profiles} 套实测配置**沉淀的专题研究"
            f" —— 完整目录见 **[Model2Metal 实测研究]({index_url})**："
        )
    else:
        mac_unit = "Mac" if hw_count == 1 else "Macs"
        model_unit = "model" if total_models == 1 else "models"
        cfg_unit = "config" if total_profiles == 1 else "configs"
        lines.append(
            f"Bare-metal research studies built from **{hw_count} verified Apple Silicon {mac_unit}**, "
            f"**{total_models} {model_unit}**, and **{total_profiles} {cfg_unit}** — browse all studies on "
            f"**[Model2Metal Research]({index_url})**:"
        )
    lines.append("")

    for slug, title_en, desc_en, title_zh, desc_zh in README_PILLAR_GUIDES:
        url = with_utm(f"{base}{slug}/", medium="readme_guides")
        if lang == "zh":
            lines.append(f"- **[{title_zh}]({url})** — {desc_zh}")
        else:
            lines.append(f"- **[{title_en}]({url})** — {desc_en}")

    return "\n".join(lines)


def build_readme_sections(records: list[ModelRecord], lang: str) -> dict[str, str]:
    if lang not in ("en", "zh"):
        raise ValueError(f"Unsupported README lang: {lang}")
    return {
        "BADGES": _render_readme_badges(records, lang),
        "WHATS_NEW": _first_results(records, lang) + "\n\n" + ("### 最近三次实测" if lang == "zh" else "### Latest tests") + "\n\n" + _render_readme_whats_new(records, lang, 3),
        "GUIDES": _render_readme_guides(records, lang),
        "HEADLINES": _render_readme_headlines(records, lang),
        "HW_MATRIX_SUMMARY": _render_readme_hw_summary(records, lang),
    }


def clean_quant_label(qraw: str) -> str:
    """Extract clean primary weight quantization label (e.g. `GGUF Q8_0`, `GGUF UD-Q4_K_XL`, `MLX 4-bit`)."""
    head = re.split(r"[+(/]", str(qraw or ""), maxsplit=1)[0].strip()
    m = _CLEAN_QUANT_RE.search(head)
    if not m:
        return _esc_cell(head) if head else "—"
    tok = " ".join(m.group(0).split())
    m_mlx = re.match(r"^(?:UD-)?MLX[- ]([0-9]+)-?bit$", tok, re.I)
    if m_mlx:
        return f"MLX {m_mlx.group(1)}-bit"
    return _esc_cell(tok)


def _compact_engine_only(engine_raw: str, max_len: int = 34) -> str:
    eng = _esc_cell(str(engine_raw or ""))
    if len(eng) > max_len and "(" in eng:
        head = eng.split("(", 1)[0].strip()
        if head:
            eng = head
    if len(eng) > max_len and " + " in eng:
        parts = eng.split(" + ")
        if len(parts[0]) <= max_len:
            eng = parts[0] + " + …"
    return eng


def _local_profile_link(rec: ModelRecord, prof: dict[str, Any]) -> str:
    ut = classify_usability_tier(rec.category, prof)
    if ut["tier"] == "experimental":
        prefix = "🟠 "
    elif prof.get("recommended") or prof.get("tier_recommended"):
        prefix = "⭐ "
    elif str(prof.get("role_tag") or "") == "dedicated-max":
        prefix = "⚡ "
    else:
        prefix = ""
    pid = str(prof["profile_id"])
    anchor = _result_id(rec, prof)
    return f'<a id="result-{anchor}"></a>{prefix}[`{pid}`](profiles/{pid}.yaml) · [Result]({_result_url(rec, prof, medium="model_readme")})'


def _fmt_ttft_cell(metrics: dict[str, Any]) -> str:
    t4 = metrics.get("ttft_4k_s")
    if isinstance(t4, (int, float)) and not isinstance(t4, bool) and float(t4) > 0:
        return f"`{float(t4):.2f}s`"
    t1 = metrics.get("ttft_1k_s")
    if isinstance(t1, (int, float)) and not isinstance(t1, bool) and float(t1) > 0:
        return f"`{float(t1):.2f}s` *(@1K)*"
    return "—"


def _fmt_media_latency_with_spec(category: str, prof: dict[str, Any]) -> tuple[str, float]:
    hp = extract_headline_perf(category, prof)
    raw = hp.get("value")
    val = float(raw) if raw is not None else 0.0
    decimals = 2 if category == "image" else 1
    spec_ver = str(hp.get("spec_version") or prof.get("bench_spec_version") or "1.0")
    tmode = str(prof.get("timing_mode") or "").strip()
    if tmode == "resident_warm":
        mode_lbl = "warm"
    elif tmode == "cold_e2e":
        mode_lbl = "2-stage e2e"
    else:
        badge = str(hp.get("spec_badge") or "").strip()
        mode_lbl = badge if badge and not badge.startswith("v") else "e2e"
    return f"**{val:.{decimals}f}s** `{mode_lbl} · v{spec_ver}`", val


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _fallback_evaluate_v21_fidelity(entry: dict[str, Any], *, category: str = "llm") -> dict[str, Any]:
    """Local bucket-floor fallback mirroring `model2metal.schema.evaluate_v21_fidelity`."""
    reasons: list[str] = []
    if category in ("image", "video"):
        ssim = entry.get("ssim")
        lpips = entry.get("lpips")
        g_ssim: int | None = None
        g_lpips: int | None = None
        if _is_finite_num(ssim):
            sv = float(ssim)
            if sv < 0.80:
                reasons.append(f"ssim={sv:.4f} < 0.80")
            elif sv >= 0.97:
                g_ssim = 1
            elif sv >= 0.90:
                g_ssim = 2
            elif sv >= 0.84:
                g_ssim = 3
            else:
                g_ssim = 4
        if _is_finite_num(lpips):
            lv = float(lpips)
            if lv > 0.25:
                reasons.append(f"lpips={lv:.4f} > 0.25")
            elif lv <= 0.04:
                g_lpips = 1
            elif lv <= 0.10:
                g_lpips = 2
            elif lv <= 0.18:
                g_lpips = 3
            else:
                g_lpips = 4
        if reasons:
            return {"grade": None, "passed": False, "reasons": reasons}
        grades = [g for g in (g_ssim, g_lpips) if g is not None]
        return {"grade": max(grades) if grades else None, "passed": True, "reasons": []}

    ref_kind = str(entry.get("ref_kind") or "").strip()
    rec = entry.get("recovery_pct")
    min_dim = entry.get("min_dim_recovery_pct")
    kld = entry.get("kld_4domain")
    loop = entry.get("ngram_loop_rate", entry.get("loop_rate_pct"))
    trunc = entry.get("truncation_rate_pct")
    nt_trunc = entry.get("non_thinking_truncation_rate_pct")
    fine_tune_deriv = entry.get("fine_tune_derivative") is True
    is_thinking_eval = bool(re.search(r"\bthink=", str(entry.get("eval_sampling") or ""), flags=re.IGNORECASE)) or (
        nt_trunc is not None
    )

    g_rec: int | None = None
    g_kld: int | None = None
    if ref_kind != "none_absolute_only":
        if _is_finite_num(rec):
            rv = float(rec)
            if rv < 72.0:
                reasons.append(f"recovery_pct={rv:.1f} < 72.0")
            elif rv >= 98.0:
                g_rec = 1
            elif rv >= 93.0:
                g_rec = 2
            elif rv >= 83.0:
                g_rec = 3
            else:
                g_rec = 4
        if _is_finite_num(min_dim) and float(min_dim) < 55.0:
            reasons.append(f"min_dim_recovery_pct={float(min_dim):.1f} < 55.0")
    if not fine_tune_deriv and _is_finite_num(kld):
        kv = float(kld)
        if kv > 0.350:
            reasons.append(f"kld_4domain={kv:.4f} > 0.350")
        elif kv <= 0.030:
            g_kld = 1
        elif kv <= 0.080:
            g_kld = 2
        elif kv <= 0.180:
            g_kld = 3
        else:
            g_kld = 4
    if _is_finite_num(loop) and float(loop) > 2.0:
        reasons.append(f"ngram_loop_rate={float(loop):.1f} > 2.0")
    nt_ceil = 3.0 if (fine_tune_deriv and _is_finite_num(loop) and float(loop) == 0.0) else 2.0
    if is_thinking_eval:
        if not _is_finite_num(nt_trunc):
            reasons.append("non_thinking_truncation_rate_pct required")
        elif float(nt_trunc) > nt_ceil:
            reasons.append(f"non_thinking_truncation_rate_pct={float(nt_trunc):.1f} > {nt_ceil:.1f}")
        if _is_finite_num(trunc) and float(trunc) > 6.0:
            reasons.append(f"truncation_rate_pct={float(trunc):.1f} > 6.0")
    elif _is_finite_num(trunc) and float(trunc) > 2.0:
        reasons.append(f"truncation_rate_pct={float(trunc):.1f} > 2.0")

    if reasons:
        return {"grade": None, "passed": False, "reasons": reasons}
    grades = [g for g in (g_rec, g_kld) if g is not None]
    grade = max(grades) if grades else None
    if fine_tune_deriv and grade is not None:
        grade = max(3, grade)
    return {"grade": grade, "passed": True, "reasons": []}


def _fmt_v21_grade(entry: dict[str, Any], *, category: str) -> str:
    if entry.get("passed") is False:
        return "❌ FAIL"
    deriv_tag = " *(derivative)*" if entry.get("fine_tune_derivative") is True else ""
    fg = entry.get("fidelity_grade")
    if isinstance(fg, int) and not isinstance(fg, bool) and fg in FIDELITY_GRADE_META:
        meta = FIDELITY_GRADE_META[fg]
        return f"{meta['emoji']} {meta['label_en']}{deriv_tag}"
    ev_fn = evaluate_v21_fidelity if callable(evaluate_v21_fidelity) else _fallback_evaluate_v21_fidelity
    ev = ev_fn(entry, category=category)
    if not ev.get("passed", True):
        return "❌ FAIL"
    g = ev.get("grade")
    if isinstance(g, int) and not isinstance(g, bool) and g in FIDELITY_GRADE_META:
        meta = FIDELITY_GRADE_META[g]
        return f"{meta['emoji']} {meta['label_en']}{deriv_tag}"
    ref_kind = str(entry.get("ref_kind") or "").strip()
    eval_mode = str(entry.get("eval_mode") or "").strip()
    if ref_kind == "none_absolute_only" or eval_mode == "absolute_only":
        return "`PASS` *(abs)*"
    return "`PASS`" if entry.get("passed", True) else "❌ FAIL"


def _fmt_v21_recovery_cell(vd: dict[str, Any]) -> str:
    ref_kind = str(vd.get("ref_kind") or "").strip()
    eval_mode = str(vd.get("eval_mode") or "").strip()
    rec_pct = vd.get("recovery_pct")
    ci95 = vd.get("recovery_ci95_pct")
    abs_pct = vd.get("abs_score_pct")

    if ref_kind == "none_absolute_only" or eval_mode == "absolute_only":
        if _is_finite_num(abs_pct):
            return f"**Abs {float(abs_pct):.1f}%** *(no ref)*"
        passes = [
            float(vd[k])
            for k in ("lcb_pass_pct", "bfcl_pass_pct", "reason_pass_pct", "ifeval_pass_pct")
            if _is_finite_num(vd.get(k))
        ]
        if passes:
            return f"**Abs {sum(passes) / len(passes):.1f}%** *(no ref)*"
        return "— *(no ref)*"

    if eval_mode == "kld_fastpass" and not _is_finite_num(rec_pct):
        return "**FastPass** *(KLD<0.005)*"

    if _is_finite_num(rec_pct):
        if _is_finite_num(ci95) and float(ci95) > 0.0:
            return f"**{float(rec_pct):.1f}%** (±{float(ci95):.1f}%)"
        return f"**{float(rec_pct):.1f}%**"

    if _is_finite_num(vd.get("retention_pct")):
        return f"{float(vd['retention_pct']):.1f}% *(v2.0)*"
    return "—"


def _fmt_v21_four_dim_cell(vd: dict[str, Any]) -> str:
    ref_kind = str(vd.get("ref_kind") or "").strip()
    eval_mode = str(vd.get("eval_mode") or "").strip()
    use_abs = ref_kind == "none_absolute_only" or eval_mode == "absolute_only"
    dims = (
        ("C", "lcb_recovery_pct", "lcb_pass_pct"),
        ("T", "bfcl_recovery_pct", "bfcl_pass_pct"),
        ("R", "reason_recovery_pct", "reason_pass_pct"),
        ("I", "ifeval_recovery_pct", "ifeval_pass_pct"),
    )
    parts: list[str] = []
    any_val = False
    for tag, rec_k, pass_k in dims:
        val = vd.get(pass_k) if use_abs else vd.get(rec_k)
        if not _is_finite_num(val) and eval_mode == "kld_fastpass" and _is_finite_num(vd.get(pass_k)):
            val = vd.get(pass_k)
        if _is_finite_num(val):
            parts.append(f"{tag} {float(val):.1f}%")
            any_val = True
        else:
            parts.append(f"{tag} —")
    return " · ".join(parts) if any_val else "—"


def _fmt_v21_mod_delta_cell(md: dict[str, Any]) -> str:
    parts: list[str] = []
    cap_d = md.get("capability_delta_pp")
    if _is_finite_num(cap_d):
        parts.append(f"`{float(cap_d):+.1f} pp`")
    if_d = md.get("ifeval_16k_delta_pp")
    if _is_finite_num(if_d):
        parts.append(f"`IFEval@16K {float(if_d):+.1f} pp`")
    clamped = md.get("clamped_count")
    if isinstance(clamped, int) and not isinstance(clamped, bool) and clamped >= 0:
        parts.append(f"`{clamped} clamped`")
    return " · ".join(parts) if parts else "—"


def _render_quant_quality_tables(rec: ModelRecord) -> list[str]:
    qq = rec.meta.get("quant_quality")
    if not isinstance(qq, dict) or not qq:
        return []

    out: list[str] = [
        "",
        "### 3.2 Quantization & Runtime Fidelity Matrix (`meta.yaml -> quant_quality`)",
        "",
    ]

    raw_variants = qq.get("variants")
    variants: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_variants, dict):
        variants = [(str(k), v) for k, v in raw_variants.items() if isinstance(v, dict)]
    elif isinstance(raw_variants, list):
        variants = [
            (str(v.get("id") or v.get("variant_id") or v.get("quantization") or f"v{i}"), v)
            for i, v in enumerate(raw_variants)
            if isinstance(v, dict)
        ]

    raw_mods = qq.get("runtime_modifiers")
    mods: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_mods, dict):
        mods = [(str(k), v) for k, v in raw_mods.items() if isinstance(v, dict)]
    elif isinstance(raw_mods, list):
        mods = [
            (str(v.get("id") or v.get("kind") or f"m{i}"), v)
            for i, v in enumerate(raw_mods)
            if isinstance(v, dict)
        ]

    has_v21_variants = any(str(vd.get("quality_eval_version") or "") == "2.1" for _, vd in variants)
    has_v21_mods = any(
        str(md.get("quality_eval_version") or "") == "2.1"
        or md.get("capability_delta_pp") is not None
        or md.get("clamped_count") is not None
        or md.get("ifeval_16k_delta_pp") is not None
        for _, md in mods
    )

    if has_v21_variants or has_v21_mods:
        if rec.category in ("llm", "vlm"):
            out.extend([
                "> Methodology: [M2M Quality Eval v2.1](../../../docs/QUALITY_METHODOLOGY.md) (4-benchmark Recovery % + 16K 4-domain KLD & Top-1 agreement).",
                "",
            ])
        else:
            out.extend([
                "> Methodology: [M2M Quality Eval v2.1](../../../docs/QUALITY_METHODOLOGY.md) (fixed-prompt `seed=42` SSIM + AlexNet LPIPS fidelity grading).",
                "",
            ])

    if variants:
        if rec.category in ("llm", "vlm"):
            if has_v21_variants:
                out.extend([
                    "| Variant | Precision Tier | Quantization | Recovery % | Code / Tool / Reason / Instruct | 4-Domain KLD | Top-1 Match | Loop | Grade |",
                    "| :--- | :---: | :--- | ---: | :--- | ---: | ---: | ---: | :---: |",
                ])
                for vid, vd in variants:
                    pt = str(vd.get("precision_tier") or "4bit")
                    p_short = _DEFAULT_PRECISION_SHORTS.get(pt, pt)
                    q_lbl = clean_quant_label(str(vd.get("quantization") or vid))
                    rec_s = _fmt_v21_recovery_cell(vd)
                    dims_s = _fmt_v21_four_dim_cell(vd)
                    kld4 = vd.get("kld_4domain")
                    if _is_finite_num(kld4):
                        kld_s = (
                            f"`{float(kld4):.4f}` *(cross-base)*"
                            if vd.get("fine_tune_derivative") is True
                            else f"`{float(kld4):.4f}`"
                        )
                    elif _is_finite_num(vd.get("kld_wiki")):
                        kld_s = f"`{float(vd['kld_wiki']):.4f}` *(wiki)*"
                    else:
                        kld_s = "—"
                    top1 = vd.get("top1_agreement_pct")
                    top1_s = f"`{float(top1):.1f}%`" if _is_finite_num(top1) else "—"
                    lr = vd.get("ngram_loop_rate", vd.get("loop_rate_pct"))
                    lr_s = f"`{float(lr):.1f}%`" if _is_finite_num(lr) else "—"
                    grade_s = _fmt_v21_grade(vd, category=rec.category)
                    out.append(
                        f"| `{_esc_cell(vid)}` | `{p_short}` | `{q_lbl}` | {rec_s} | {dims_s} | {kld_s} | {top1_s} | {lr_s} | {grade_s} |"
                    )
            else:
                out.extend([
                    "| Variant | Precision Tier | Quantization | Wiki PPL / KLD | Code PPL / KLD | HumanEval | GSM8K | Loop Rate | Gate |",
                    "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
                ])
                for vid, vd in variants:
                    pt = str(vd.get("precision_tier") or "4bit")
                    p_short = _DEFAULT_PRECISION_SHORTS.get(pt, pt)
                    q_lbl = clean_quant_label(str(vd.get("quantization") or vid))
                    pw, kw = vd.get("ppl_wiki"), vd.get("kld_wiki")
                    if isinstance(pw, (int, float)):
                        wiki_s = f"`{float(pw):.3f}`" + (f" (`KLD {float(kw):.3f}`)" if isinstance(kw, (int, float)) else "")
                    elif isinstance(kw, (int, float)):
                        wiki_s = f"`KLD {float(kw):.3f}`"
                    else:
                        wiki_s = "—"
                    pc, kc = vd.get("ppl_code"), vd.get("kld_code")
                    if isinstance(pc, (int, float)):
                        code_s = f"`{float(pc):.3f}`" + (f" (`KLD {float(kc):.3f}`)" if isinstance(kc, (int, float)) else "")
                    elif isinstance(kc, (int, float)):
                        code_s = f"`KLD {float(kc):.3f}`"
                    else:
                        code_s = "—"
                    he = vd.get("humaneval_pass_pct", vd.get("humaneval_retention_pct"))
                    he_s = f"`{float(he):.1f}%`" if isinstance(he, (int, float)) else "—"
                    gs = vd.get("gsm8k_pass_pct", vd.get("gsm8k_retention_pct"))
                    gs_s = f"`{float(gs):.1f}%`" if isinstance(gs, (int, float)) else "—"
                    lr = vd.get("ngram_loop_rate", vd.get("loop_rate_pct"))
                    lr_s = f"`{float(lr):.1f}%`" if isinstance(lr, (int, float)) else "—"
                    gate_s = "`PASS`" if vd.get("passed", True) else "`FAIL`"
                    out.append(
                        f"| `{_esc_cell(vid)}` | `{p_short}` | `{q_lbl}` | {wiki_s} | {code_s} | {he_s} | {gs_s} | {lr_s} | {gate_s} |"
                    )
        else:
            if has_v21_variants:
                out.extend([
                    "| Variant | Precision Tier | Quantization | Prompts | SSIM | LPIPS | Grade |",
                    "| :--- | :---: | :--- | ---: | ---: | ---: | :---: |",
                ])
                for vid, vd in variants:
                    pt = str(vd.get("precision_tier") or "8bit")
                    p_short = _DEFAULT_PRECISION_SHORTS.get(pt, pt)
                    q_lbl = clean_quant_label(str(vd.get("quantization") or vid))
                    pc = vd.get("prompt_count")
                    pc_s = f"`{pc}`" if isinstance(pc, int) and not isinstance(pc, bool) and pc >= 1 else "—"
                    ssim = vd.get("ssim")
                    lpips = vd.get("lpips")
                    ssim_s = f"`{float(ssim):.4f}`" if _is_finite_num(ssim) else "—"
                    lpips_s = f"`{float(lpips):.4f}`" if _is_finite_num(lpips) else "—"
                    grade_s = _fmt_v21_grade(vd, category=rec.category)
                    out.append(
                        f"| `{_esc_cell(vid)}` | `{p_short}` | `{q_lbl}` | {pc_s} | {ssim_s} | {lpips_s} | {grade_s} |"
                    )
            else:
                out.extend([
                    "| Variant | Precision Tier | Quantization | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Reference Notes |",
                    "| :--- | :---: | :--- | ---: | ---: | :---: | :--- |",
                ])
                for vid, vd in variants:
                    pt = str(vd.get("precision_tier") or "8bit")
                    p_short = _DEFAULT_PRECISION_SHORTS.get(pt, pt)
                    q_lbl = clean_quant_label(str(vd.get("quantization") or vid))
                    ssim = vd.get("ssim")
                    lpips = vd.get("lpips")
                    ssim_s = f"`{float(ssim):.4f}`" if isinstance(ssim, (int, float)) else "—"
                    lpips_s = f"`{float(lpips):.4f}`" if isinstance(lpips, (int, float)) else "—"
                    gate_s = "`PASS`" if vd.get("passed", True) else "`FAIL`"
                    note_s = _esc_cell(str(vd.get("summary") or "—"))
                    out.append(
                        f"| `{_esc_cell(vid)}` | `{p_short}` | `{q_lbl}` | {ssim_s} | {lpips_s} | {gate_s} | {note_s} |"
                    )

    if mods:
        out.append("")
        use_v21_mods = has_v21_mods or has_v21_variants
        if rec.category in ("llm", "vlm"):
            if use_v21_mods:
                out.extend([
                    "| Runtime Modifier | Kind | Logit KLD Δ | 16K 3-Needle | 32K 3-Needle | Cap Δ / Clamped | Gate | Mechanism & Scope |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |",
                ])
                for mid, md in mods:
                    kind_s = f"`{_esc_cell(str(md.get('kind') or 'runtime'))}`"
                    kld_d = md.get("logit_kld_delta")
                    kld_s = f"`{float(kld_d):.4f}`" if _is_finite_num(kld_d) else "—"
                    n16 = md.get("needle_16k_pct", md.get("needle_pass_pct"))
                    n16_s = f"`{float(n16):.1f}%`" if _is_finite_num(n16) else "—"
                    n32 = md.get("needle_32k_pct")
                    n32_s = f"`{float(n32):.1f}%`" if _is_finite_num(n32) else "—"
                    delta_s = _fmt_v21_mod_delta_cell(md)
                    gate_s = "`PASS`" if md.get("passed", True) else "❌ FAIL"
                    note_s = _esc_cell(str(md.get("summary") or "—"))
                    out.append(
                        f"| `{_esc_cell(mid)}` | {kind_s} | {kld_s} | {n16_s} | {n32_s} | {delta_s} | {gate_s} | {note_s} |"
                    )
            else:
                out.extend([
                    "| Runtime Modifier | Kind | Logit KLD Δ | 16K 3-Needle | 32K 3-Needle | Gate | Mechanism & Scope |",
                    "| :--- | :--- | ---: | ---: | ---: | :---: | :--- |",
                ])
                for mid, md in mods:
                    kind_s = f"`{_esc_cell(str(md.get('kind') or 'runtime'))}`"
                    kld_d = md.get("logit_kld_delta")
                    kld_s = f"`{float(kld_d):.4f}`" if isinstance(kld_d, (int, float)) else "—"
                    n16 = md.get("needle_16k_pct", md.get("needle_pass_pct"))
                    n16_s = f"`{float(n16):.1f}%`" if isinstance(n16, (int, float)) else "—"
                    n32 = md.get("needle_32k_pct")
                    n32_s = f"`{float(n32):.1f}%`" if isinstance(n32, (int, float)) else "—"
                    gate_s = "`PASS`" if md.get("passed", True) else "`FAIL`"
                    note_s = _esc_cell(str(md.get("summary") or "—"))
                    out.append(
                        f"| `{_esc_cell(mid)}` | {kind_s} | {kld_s} | {n16_s} | {n32_s} | {gate_s} | {note_s} |"
                    )
        else:
            if use_v21_mods:
                out.extend([
                    "| Runtime Modifier | Kind | SSIM (vs BF16) | LPIPS (vs BF16) | Clamped | Gate | Mechanism & Scope |",
                    "| :--- | :--- | ---: | ---: | ---: | :---: | :--- |",
                ])
                for mid, md in mods:
                    kind_s = f"`{_esc_cell(str(md.get('kind') or 'weight_surgery'))}`"
                    ssim = md.get("ssim")
                    lpips = md.get("lpips")
                    ssim_s = f"`{float(ssim):.4f}`" if _is_finite_num(ssim) else "—"
                    lpips_s = f"`{float(lpips):.4f}`" if _is_finite_num(lpips) else "—"
                    clamped = md.get("clamped_count")
                    clamped_s = (
                        f"`{clamped} clamped`"
                        if isinstance(clamped, int) and not isinstance(clamped, bool) and clamped >= 0
                        else "—"
                    )
                    gate_s = "`PASS`" if md.get("passed", True) else "❌ FAIL"
                    note_s = _esc_cell(str(md.get("summary") or "—"))
                    out.append(
                        f"| `{_esc_cell(mid)}` | {kind_s} | {ssim_s} | {lpips_s} | {clamped_s} | {gate_s} | {note_s} |"
                    )
            else:
                out.extend([
                    "| Runtime Modifier | Kind | SSIM (vs BF16) | LPIPS (vs BF16) | Gate | Mechanism & Scope |",
                    "| :--- | :--- | ---: | ---: | :---: | :--- |",
                ])
                for mid, md in mods:
                    kind_s = f"`{_esc_cell(str(md.get('kind') or 'weight_surgery'))}`"
                    ssim = md.get("ssim")
                    lpips = md.get("lpips")
                    ssim_s = f"`{float(ssim):.4f}`" if isinstance(ssim, (int, float)) else "—"
                    lpips_s = f"`{float(lpips):.4f}`" if isinstance(lpips, (int, float)) else "—"
                    gate_s = "`PASS`" if md.get("passed", True) else "`FAIL`"
                    note_s = _esc_cell(str(md.get("summary") or "—"))
                    out.append(
                        f"| `{_esc_cell(mid)}` | {kind_s} | {ssim_s} | {lpips_s} | {gate_s} | {note_s} |"
                    )

    return out


def render_model_datasheet_matrix(rec: ModelRecord) -> str:
    """Render Section 3 (Cross-Silicon Unified Benchmark & Fidelity Matrix) for `models/<cat>/<slug>/README.md`."""
    hw_tiers = {(p["chip"], int(p["ram_gb"])) for p in rec.profiles}
    lines: list[str] = [
        "### 3.1 Cross-Silicon Verified Hardware Profiles",
        "",
        (
            f"> Auto-synced from active `profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`). "
            f"**`{len(rec.profiles)}` active verified profiles** across **`{len(hw_tiers)}` Apple Silicon tiers** · "
            f"Min Unified Memory: **`{rec.min_ram_gb} GB`** (`⭐` = tier default · `🟠` = experimental batch-only)."
        ),
        "",
    ]

    def _prof_order(p: dict[str, Any]) -> tuple[int, str, int, float, str]:
        hp = extract_headline_perf(rec.category, p)
        val = hp.get("value")
        if hp.get("higher_is_better", rec.category in ("llm", "vlm")):
            perf_rank = -(float(val) if val is not None else 0.0)
        else:
            perf_rank = float(val) if val is not None else 999999.0
        rec_rank = 0 if (p.get("recommended") or p.get("tier_recommended")) else 1
        return (
            -int(p.get("ram_gb") or 0),
            _short_chip(str(p.get("chip") or ""), int(p.get("ram_gb") or 0)),
            rec_rank,
            perf_rank,
            str(p.get("profile_id") or ""),
        )

    ordered = sorted(rec.profiles, key=_prof_order)

    if rec.category in ("llm", "vlm"):
        lines.extend([
            "| Hardware | Precision Tier | Engine & Quant | Decode (`tok/s`) | `PP@4K` (`tok/s`) | `TTFT@4K` | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |",
            "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |",
        ])
        for p in ordered:
            m = p.get("metrics") or {}
            reqs = get_profile_requirements(p)
            hw_cell = _short_chip(p["chip"], int(p["ram_gb"])) + (" `sudo`" if reqs["requires_sudo"] else "")
            eng_q = f"{_compact_engine_only(str(p.get('engine') or ''))} · `{clean_quant_label(str(p.get('quantization') or ''))}`"
            tg_str, _ = _best_tg(p, rec.category)
            pp_str, _ = _best_pp(p)
            ttft_str = _fmt_ttft_cell(m)
            rf = compute_profile_roofline(rec.category, rec.meta, p)
            eta_str = f"`{float(rf['primary_pct']):.1f}%`"
            lines.append(
                f"| {hw_cell} "
                f"| {_precision_badge(p)} "
                f"| {eng_q} "
                f"| {tg_str} "
                f"| {pp_str} "
                f"| {ttft_str} "
                f"| {_peak_mem(m)} "
                f"| {_speedup(rec.category, p)} "
                f"| {eta_str} "
                f"| {_local_profile_link(rec, p)} |"
            )
    else:
        lines.extend([
            "| Hardware | Precision Tier | Engine & Quant | Target Spec | Latency | Peak Wired | Speedup (`vs Stock` · `Pure Opt`) | Roofline `η%` | Profile |",
            "| :--- | :---: | :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
        ])
        for p in ordered:
            m = p.get("metrics") or {}
            reqs = get_profile_requirements(p)
            hw_cell = _short_chip(p["chip"], int(p["ram_gb"])) + (" `sudo`" if reqs["requires_sudo"] else "")
            eng_q = f"{_compact_engine_only(str(p.get('engine') or ''))} · `{clean_quant_label(str(p.get('quantization') or ''))}`"
            res = _esc_cell(str(m.get("resolution", "—")))
            steps = m.get("steps", "—")
            if rec.category == "video":
                frames = m.get("frames", "—")
                dur = m.get("duration_s")
                dur_s = f" ({dur}s)" if dur is not None else ""
                target_spec = f"`{res}` · {frames}f{dur_s} · {steps} steps"
            else:
                target_spec = f"`{res}` · {steps} steps"
            lat_str, _ = _fmt_media_latency_with_spec(rec.category, p)
            rf = compute_profile_roofline(rec.category, rec.meta, p)
            eta_str = f"`{float(rf['primary_pct']):.1f}%`"
            lines.append(
                f"| {hw_cell} "
                f"| {_precision_badge(p)} "
                f"| {eng_q} "
                f"| {target_spec} "
                f"| {lat_str} "
                f"| {_peak_mem(m)} "
                f"| {_speedup(rec.category, p)} "
                f"| {eta_str} "
                f"| {_local_profile_link(rec, p)} |"
            )

    lines.extend(_render_quant_quality_tables(rec))
    return "\n".join(lines)


def inject_model_readme_matrix(template_text: str, matrix_md: str, filename: str) -> str:
    """Replace `<!-- M2M:MODEL_MATRIX:START/END -->` inside a model 4-Section Battle-Report Datasheet."""
    out = template_text.replace("\r\n", "\n")
    if out.count(MODEL_MATRIX_START) != 1 or out.count(MODEL_MATRIX_END) != 1:
        raise ValueError(f"{filename}: missing or duplicate auto-sync marker {MODEL_MATRIX_START} ... {MODEL_MATRIX_END}")
    start_idx = out.index(MODEL_MATRIX_START)
    end_idx = out.index(MODEL_MATRIX_END)
    if start_idx >= end_idx:
        raise ValueError(f"{filename}: malformed auto-sync marker order {MODEL_MATRIX_START} ... {MODEL_MATRIX_END}")
    replacement = f"{MODEL_MATRIX_START}\n{matrix_md.strip()}\n{MODEL_MATRIX_END}"
    out = out[:start_idx] + replacement + out[end_idx + len(MODEL_MATRIX_END):]
    if not out.endswith("\n"):
        out += "\n"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build or check LEADERBOARD.md, MATRIX.md, CONTRIBUTORS.md, README.md, and README.zh-CN.md"
    )
    mode_group = ap.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if any generated leaderboard/matrix/contributors/README file differs from generated output.",
    )
    mode_group.add_argument(
        "--write",
        action="store_true",
        help="Write generated leaderboard/matrix/contributors/README files (default behavior).",
    )
    ap.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Optional repository root override.",
    )
    args = ap.parse_args(argv)

    repo = args.repo.resolve() if args.repo else find_repo_root(REPO_ROOT)
    active_records = load_registry(repo, include_superseded=False)
    all_records = load_registry(repo, include_superseded=True)

    rendered_lb = render_leaderboard(active_records, all_records=all_records)
    rendered_mx = render_matrix(active_records)
    rendered_ct = render_contributors_ledger(all_records)
    target_lb = repo / "LEADERBOARD.md"
    target_mx = repo / "MATRIX.md"
    target_ct = repo / "CONTRIBUTORS.md"
    target_rm_en = repo / "README.md"
    target_rm_zh = repo / "README.zh-CN.md"

    readme_targets: list[tuple[Path, str, str]] = []
    marker_errors: list[str] = []
    for tgt, lang, name in ((target_rm_en, "en", "README.md"), (target_rm_zh, "zh", "README.zh-CN.md")):
        if not tgt.is_file():
            marker_errors.append(f"{name} is missing.")
            continue
        try:
            existing_txt = tgt.read_text(encoding="utf-8")
            rendered_rm = inject_readme_sections(existing_txt, build_readme_sections(active_records, lang), name)
            readme_targets.append((tgt, rendered_rm, name))
        except ValueError as exc:
            marker_errors.append(str(exc))

    for rec in active_records:
        m_rm = rec.path / "README.md"
        if not m_rm.is_file():
            continue
        existing_m_txt = m_rm.read_text(encoding="utf-8")
        if MODEL_MATRIX_START not in existing_m_txt and MODEL_MATRIX_END not in existing_m_txt:
            continue
        rel_name = m_rm.relative_to(repo).as_posix()
        try:
            rendered_m = inject_model_readme_matrix(existing_m_txt, render_model_datasheet_matrix(rec), rel_name)
            readme_targets.append((m_rm, rendered_m, rel_name))
        except ValueError as exc:
            marker_errors.append(str(exc))

    if marker_errors:
        for err in marker_errors:
            print(err, file=sys.stderr)
        return 1

    all_targets: list[tuple[Path, str, str]] = [
        (target_lb, rendered_lb, "LEADERBOARD.md"),
        (target_mx, rendered_mx, "MATRIX.md"),
        (target_ct, rendered_ct, "CONTRIBUTORS.md"),
        *readme_targets,
    ]

    if args.check:
        ok = True
        for tgt, expected, name in all_targets:
            if not tgt.is_file():
                print(f"{name} is missing. Run `m2m leaderboard` to generate it.", file=sys.stderr)
                ok = False
                continue
            existing = tgt.read_text(encoding="utf-8").replace("\r\n", "\n")
            if existing != expected:
                print(f"{name} is out of date. Run `m2m leaderboard` and commit the updated file.", file=sys.stderr)
                ok = False
        if not ok:
            return 1
        print(
            f"LEADERBOARD.md, MATRIX.md, CONTRIBUTORS.md, README.md & README.zh-CN.md are up to date "
            f"({len(active_records)} models, {sum(len(r.profiles) for r in active_records)} Pomavia Lab verified profiles)."
        )
        return 0

    for tgt, content, _ in all_targets:
        with tgt.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
    print(
        f"Wrote LEADERBOARD.md, MATRIX.md, CONTRIBUTORS.md, README.md & README.zh-CN.md "
        f"({len(active_records)} models, {sum(len(r.profiles) for r in active_records)} Pomavia Lab verified profiles)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
