"""Strict schema validation for Model2Metal model metadata, v2 hardware profiles, M2M-OCP gates, and machine ledgers."""
from __future__ import annotations

import base64
import json
import math
import re
import zlib
from pathlib import Path
from typing import Any

from .hardware import (
    CHASSIS_SLUG_PREFIXES,
    HW_MODEL_RE,
    VALID_CHASSIS_FAMILIES,
    normalize_chip_family,
)

VALID_CATEGORIES = {"llm", "vlm", "image", "video"}
VALID_MODES = {"pure-ram", "table-offload", "moe-offload", "double-hybrid", "distilled", "training-free-cache", "baseline"}
VALID_PATCH_KINDS = {"python-hook", "git-diff", "metal-kernel", "weight-surgery"}
VALID_BASELINE_PRIMARY = {"tg", "pp", "tg_64k", "gen_s"}
VALID_ROLE_TAGS = {"daily-best", "dedicated-max", "speed-max", "long-ctx", "high-precision", "low-ram", "compat", "experimental"}
VALID_USABILITY_TIERS = ("smooth", "usable", "experimental", "unusable")

# === v2 / v3 Core Contract Enumerations, Memory Budgets & Badges ===
VALID_BENCH_SPEC_VERSIONS = ("1.0", "1.1", "2.0", "3.0")
VALID_HEADROOM_TIERS = (
    "copilot",
    "solo_desktop",
    "dedicated_server",
    "over_zero_sudo_budget",
    "over_sudo_budget",
)
VALID_CERTIFIED_HEADROOM_TIERS = ("copilot", "solo_desktop", "dedicated_server")
VALID_CTX_TIERS = (
    "L1_legacy_constrained",
    "L1_constrained_16k",
    "L2_office_agent_32k",
    "L3_deep_prod_64k_128k",
    "L4_workstation_256k_plus",
)
VALID_FIDELITY_STATUSES = ("passed", "failed", "unmeasured", "legacy_unmapped")
VALID_QUALITY_CTX_SOURCES = (
    "verified",
    "provisional_kv_degradation_cap",
    "provisional_4bit_kv_cap",
    "provisional_model_policy_cap",
    "unverified_native_cap",
)
V3_PROFILE_DERIVED_TOP_FIELDS = (
    "usable_ctx",
    "copilot_usable_ctx",
    "quality_ctx_cap",
    "quality_ctx_source",
    "recommended_max_input_tokens",
    "ctx_tier",
    "headroom_tier",
)

COPILOT_MAX_WORKING_SET_GIB: dict[int, float] = {
    16: 10.00,
    18: 11.50,
    24: 15.80,
    32: 22.50,
    36: 25.50,
    48: 34.50,
    64: 49.00,
    96: 76.00,
    128: 105.00,
    192: 152.00,
    256: 187.50,
    512: 392.00,
}
COPILOT_MAX_PROC_FOOTPRINT_GIB = COPILOT_MAX_WORKING_SET_GIB

DEDICATED_ZERO_SUDO_MAX_WORKING_SET_GIB: dict[int, float] = {
    16: 11.50,
    18: 12.90,
    24: 17.30,
    32: 24.30,
    36: 27.35,
    48: 36.50,
    64: 50.60,
    96: 77.80,
    128: 105.00,
    192: 152.00,
    256: 187.50,
    512: 392.00,
}
ZERO_SUDO_MAX_WORKING_SET_GIB = DEDICATED_ZERO_SUDO_MAX_WORKING_SET_GIB

DEDICATED_SUDO_MAX_WORKING_SET_GIB: dict[int, float] = {
    16: 13.10,
    18: 14.55,
    24: 19.50,
    32: 27.30,
    36: 31.20,
    48: 40.00,
    64: 56.60,
    96: 84.00,
    128: 117.20,
    192: 172.00,
    256: 237.50,
    512: 476.00,
}

OS_WIRED_BASE_GIB: dict[int, float] = {
    16: 2.10,
    18: 2.10,
    24: 2.10,
    32: 2.40,
    36: 2.40,
    48: 2.40,
    64: 2.80,
    96: 2.80,
    128: 2.80,
    192: 2.80,
    256: 2.80,
    512: 2.80,
}

OS_TOTAL_RESERVE_GIB: dict[int, float] = {
    16: 2.50,
    18: 2.50,
    24: 2.50,
    32: 2.50,
    36: 2.50,
    48: 3.00,
    64: 3.00,
    96: 4.00,
    128: 4.00,
    192: 4.00,
    256: 4.00,
    512: 4.00,
}

PRECISION_TIER_PRIORS: dict[str, float] = {
    "lossless": 1.00,
    "8bit": 0.99,
    "6bit": 0.98,
    "5bit": 0.97,
    "4bit": 0.95,
    "3bit": 0.91,
    "2bit": 0.86,
    "sub2bit": 0.78,
}

MEDIA_FIDELITY_GRADE_FACTORS: dict[int, float] = {
    1: 1.00,
    2: 0.96,
    3: 0.90,
    4: 0.82,
}


def interpolate_memory_budget_gib(table: dict[int, float], ram_gb: int | float) -> float:
    """Lookup memory budget in GiB with linear interpolation and head/tail proportional scaling."""
    r = float(ram_gb)
    if not math.isfinite(r) or r <= 0.0:
        return 0.0
    if int(r) in table and float(int(r)) == r:
        return float(table[int(r)])
    keys = sorted(table.keys())
    min_k, max_k = keys[0], keys[-1]
    if r < min_k:
        return round(float(table[min_k]) * (r / float(min_k)), 4)
    if r > max_k:
        return round(float(table[max_k]) * (r / float(max_k)), 4)
    for lo, hi in zip(keys, keys[1:]):
        if lo <= r <= hi:
            if hi == lo:
                return float(table[lo])
            t = (r - lo) / float(hi - lo)
            return round(float(table[lo]) + t * (float(table[hi]) - float(table[lo])), 4)
    return float(table[max_k])
VALID_QUALITY_EVAL_VERSIONS = ("2.0", "2.1")
VALID_REF_KINDS = ("local_bf16", "local_q8", "official_api", "none_absolute_only")
VALID_EVAL_MODES = ("full", "kld_fastpass", "absolute_only")
VALID_FIDELITY_GRADES = (1, 2, 3, 4)
VALID_V21_DIMS = ("code", "tool", "reason", "instruct")

FIDELITY_GRADE_META: dict[int, dict[str, str]] = {
    1: {"emoji": "🟢", "label_en": "Near-Lossless", "label_zh": "近无损"},
    2: {"emoji": "🟢", "label_en": "High Fidelity", "label_zh": "高保真"},
    3: {"emoji": "🟡", "label_en": "Moderate Loss", "label_zh": "轻度有损"},
    4: {"emoji": "🟠", "label_en": "Noticeable Loss", "label_zh": "明显有损"},
}

V21_MODIFIER_FLOORS: dict[str, dict[str, Any]] = {
    "splash_weights_auto": {"max_kld_delta": 0.05, "max_capability_drop_pp": 1.5},
    "nvfp4_kv": {"max_kld_delta": 0.15, "min_needle_16k_pct": 90.0, "min_needle_32k_pct": 85.0},
    "tq4_kv": {"max_kld_delta": 0.15, "min_needle_16k_pct": 85.0, "min_needle_32k_pct": 75.0},
    "q4_0_kv": {"max_kld_delta": 0.15, "min_needle_16k_pct": 85.0, "min_needle_32k_pct": 75.0},
    "int8_kv": {"max_kld_delta": 0.03, "min_needle_16k_pct": 95.0, "min_needle_32k_pct": 95.0},
    "q8_0_kv": {"max_kld_delta": 0.03, "min_needle_16k_pct": 95.0, "min_needle_32k_pct": 95.0},
    "tq8_kv": {"max_kld_delta": 0.03, "min_needle_16k_pct": 95.0, "min_needle_32k_pct": 95.0},
    "bf16_to_fp16": {"max_kld_delta": 0.03, "require_zero_clamped": True},
}
VALID_EVIDENCE_TIERS = ("standard", "lab-audited")
VALID_PROFILE_STATUSES = ("active", "superseded")
VALID_PRECISION_TIERS = ("lossless", "8bit", "6bit", "5bit", "4bit", "3bit", "2bit", "sub2bit")
VALID_TIMING_MODES = ("cold_e2e", "resident_warm")
VALID_ABLATION_LAYERS = ("stock", "engine", "quant", "m2m_opt", "speculative")
VALID_MACHINE_MODEL_STATES = ("admitted", "measured_rejected", "physically_infeasible")
VALID_SWAP_STATES = (
    "zero_swap",
    "scoped_init_swap",
    "scoped_experimental_swap",
    "legacy_unstructured",
    "invalid",
)
VALID_SWAP_PHASES = ("init_only",)
REQUIRED_V2_LLM_TASKS = ("code_py", "code_rust", "math_reason", "prose_en", "structured_json")

PUBLIC_STAGE_KEYS = (
    "stock_baseline",
    "engine_switch",
    "quant_tier_tuning",
    "apple78_fp16_path",
    "static_table_nvme_offload",
    "apple78_fp16_and_table_offload",
    "expert_residency_cliff",
    "kv_cache_compression",
    "longctx_kv_stabilization",
    "speculative_decoding",
    "speculative_and_longctx_kv_fix",
    "two_stage_component_evict",
    "dit_quant_and_metal_fa",
)

PRECISION_TIER_BADGES: dict[str, dict[str, Any]] = {
    "lossless": {
        "rank": 8,
        "short": "BF16/FP16",
        "label_en": "BF16/FP16 Lossless",
        "label_zh": "BF16/FP16 无损",
    },
    "8bit": {
        "rank": 7,
        "short": "8-bit",
        "label_en": "8-bit Near-Lossless",
        "label_zh": "8-bit 近无损",
    },
    "6bit": {
        "rank": 6,
        "short": "6-bit",
        "label_en": "5/6-bit High-Precision",
        "label_zh": "5/6-bit 高精",
    },
    "5bit": {
        "rank": 5,
        "short": "5-bit",
        "label_en": "5/6-bit High-Precision",
        "label_zh": "5/6-bit 高精",
    },
    "4bit": {
        "rank": 4,
        "short": "4-bit",
        "label_en": "4-bit Balanced",
        "label_zh": "4-bit 均衡",
    },
    "3bit": {
        "rank": 3,
        "short": "3-bit",
        "label_en": "3-bit Compact",
        "label_zh": "3-bit 紧凑",
    },
    "2bit": {
        "rank": 2,
        "short": "2-bit",
        "label_en": "2-bit Extreme",
        "label_zh": "2-bit 极限",
    },
    "sub2bit": {
        "rank": 1,
        "short": "<2-bit",
        "label_en": "<2-bit Geek",
        "label_zh": "<2-bit 极客",
    },
}

MIN_MACOS_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")
MIN_CHIP_RE = re.compile(r"^m[1-9](?:-(?:pro|max|ultra))?$")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HEX_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
GIT_REV_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
SWAP_SCOPE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,63}$")
INIT_SWAP_SCOPE_RE = re.compile(r"^(?:stage1_|init_)[a-z0-9_.-]{1,56}$")

# Keep customer/public OSS repository free of private internal cluster names.
FORBIDDEN_INTERNAL_TERMS = ("z1_relpath", "10.61.12.2", "hitsjt")

# Minimum usability thresholds (D-20261211-02, Option A):
# Separates bare-metal runnable configs into smooth / usable / experimental / unusable.
USABILITY_THRESHOLDS: dict[str, dict[str, float]] = {
    "llm": {
        "smooth_min_tg": 30.0,
        "smooth_min_pp": 150.0,
        "usable_min_tg": 15.0,
        "usable_min_pp": 60.0,
        "experimental_min_tg": 8.0,
        "experimental_min_pp": 30.0,
    },
    "image": {
        "smooth_max_s": 45.0,
        "usable_max_s": 180.0,
        "experimental_max_s": 300.0,
    },
    "video": {
        "smooth_max_s": 180.0,
        "usable_max_s": 900.0,
        "experimental_max_s": 1800.0,
    },
}

_USABILITY_META: dict[str, tuple[str, str, str]] = {
    "smooth": ("🟢", "Smooth", "丝滑主力"),
    "usable": ("🟡", "Usable", "流畅可用"),
    "experimental": ("🟠", "Experimental (Slow)", "极客挂机(偏慢)"),
    "unusable": ("🔴", "Unusable", "不可用"),
}

_PRECISION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sub2bit",
        re.compile(
            r"(?:(?<!\d)1\.(?:[0-9]+)\s*-?\s*(?:bit|bpw)|<\s*2\s*-?\s*(?:bit|bpw)"
            r"|\b(?:ud[-_])?iq1(?:[_-][a-z0-9]+)?\b|\btq1[_-][0-9]\b|\bsub2(?:bit)?\b)",
            re.I,
        ),
    ),
    (
        "2bit",
        re.compile(
            r"(?:(?<!\d)2(?:\.[0-9]+)?\s*-?\s*(?:bit|bpw)"
            r"|\boq2(?:\.[0-9]+)?[a-z0-9_-]*\b|\b(?:ud[-_])?iq2(?:[_-][a-z0-9]+)?\b"
            r"|\b(?:ud[-_])?q2(?:[p01k_-][a-z0-9_-]*|\b)|\btq2[_-][0-9]\b|\bi2x\b)",
            re.I,
        ),
    ),
    (
        "3bit",
        re.compile(
            r"(?:(?<!\d)3(?:\.[0-9]+)?\s*-?\s*(?:bit|bpw)"
            r"|\boq3(?:\.[0-9]+)?[a-z0-9_-]*\b|\b(?:ud[-_])?iq3(?:[_-][a-z0-9]+)?\b"
            r"|\b(?:ud[-_])?q3(?:[p01k_-][a-z0-9_-]*|\b)|\bi3x\b)",
            re.I,
        ),
    ),
    (
        "4bit",
        re.compile(
            r"(?:(?<!\d)4(?:\.[0-9]+)?\s*-?\s*(?:bit|bpw)"
            r"|\boq4(?:\.[0-9]+)?[a-z0-9_-]*\b|\b(?:ud[-_])?iq4(?:[_-][a-z0-9]+)?\b"
            r"|\b(?:ud[-_])?q4(?:[p01k_-][a-z0-9_-]*|\b)"
            r"|\b(?:nv|mx)?fp4(?:[_-][a-z0-9]+)?\b|\bi4x\b|\bint4\b)",
            re.I,
        ),
    ),
    (
        "5bit",
        re.compile(
            r"(?:(?<!\d)5(?:\.[0-9]+)?\s*-?\s*(?:bit|bpw)"
            r"|\boq5(?:\.[0-9]+)?[a-z0-9_-]*\b|\b(?:ud[-_])?iq5(?:[_-][a-z0-9]+)?\b"
            r"|\b(?:ud[-_])?q5(?:[p01k_-][a-z0-9_-]*|\b)|\bi5x\b)",
            re.I,
        ),
    ),
    (
        "6bit",
        re.compile(
            r"(?:(?<!\d)6(?:\.[0-9]+)?\s*-?\s*(?:bit|bpw)"
            r"|\boq6(?:\.[0-9]+)?[a-z0-9_-]*\b|\b(?:ud[-_])?iq6(?:[_-][a-z0-9]+)?\b"
            r"|\b(?:ud[-_])?q6(?:[p01k_-][a-z0-9_-]*|\b)|\bi6x\b)",
            re.I,
        ),
    ),
    (
        "8bit",
        re.compile(
            r"(?:(?<!\d)8(?:\.[0-9]+)?\s*-?\s*(?:bit|bpw)"
            r"|\boq8(?:\.[0-9]+)?[a-z0-9_-]*\b|\b(?:ud[-_])?iq8(?:[_-][a-z0-9]+)?\b"
            r"|\b(?:ud[-_])?q8(?:[p01k_-][a-z0-9_-]*|\b)|\bfp8\b|\bi8x\b|\bint8\b)",
            re.I,
        ),
    ),
    (
        "lossless",
        re.compile(r"(?:\bbf16\b|\bfp16\b|\bf16\b|\bfp32\b|\bf32\b|\blossless\b)", re.I),
    ),
)

_METRIC_CTX_RE = re.compile(r"^(?:pp|tg|ttft)_(\d+)k_(?:tok_s|s)$")
_RECIPE_CTX_FLAG_RE = re.compile(
    r"(?:--max-context|--ctx-size|--max-model-len|--context-length|-c)\s*[= ]\s*(\d{3,7})\b"
)
_RECIPE_CTX_KV_RE = re.compile(
    r"\b(?:max_context|max_model_len|context_length|ctx_size)\s*[:=]\s*(\d{3,7})\b"
)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_pos_num(v: Any) -> bool:
    return _is_num(v) and float(v) > 0.0


def _is_nonneg_int_num(v: Any) -> bool:
    return _is_num(v) and float(v) >= 0.0 and float(v).is_integer()


def classify_swap_state(profile: dict[str, Any]) -> dict[str, Any]:
    """Classify a profile under the 4-state swap contract.

    States:
      - 'zero_swap' (State 1): bench_env mapping present with finite numeric swapouts_delta == 0
        and neither swap_scope nor swap_phase.
      - 'scoped_init_swap' (State 1B): bench_env mapping present with finite positive int swapouts_delta > 0,
        bench_env.swap_phase == 'init_only', and a valid init/stage-1 bench_env.swap_scope token
        (allowed only for non-v2.0 multi-stage image/video pipelines whose active DiT/VAE generation stays zero-swap).
      - 'scoped_experimental_swap' (State 2): bench_env mapping present with finite positive int swapouts_delta > 0,
        a valid non-empty bench_env.swap_scope token, and no swap_phase
        (allowed only for non-recommended experimental non-v2.0 profiles).
      - 'legacy_unstructured' (State 3): bench_env absent/None OR swapouts_delta absent/None with no swap_scope/swap_phase
        (allowed only for legacy v1.0 records without v2 telemetry markers).
      - 'invalid': malformed bench_env, bool/negative/NaN/inf/non-integer swapouts_delta, missing swap_scope on >0,
        invalid swap_phase or non-init swap_scope with init_only, or stray swap_scope/swap_phase on 0/null.
    """
    if not isinstance(profile, dict):
        return {"state": "invalid", "swapouts_delta": None, "swap_scope": None, "zero_swap_verified": False}
    if "bench_env" not in profile or profile["bench_env"] is None:
        if profile.get("_catalog_qq_resolved") is True:
            st = profile.get("swap_state")
            if st == "zero_swap":
                return {"state": "zero_swap", "swapouts_delta": 0, "swap_scope": None, "zero_swap_verified": True}
            if st in ("scoped_init_swap", "scoped_experimental_swap", "legacy_unstructured"):
                return {"state": str(st), "swapouts_delta": None, "swap_scope": None, "zero_swap_verified": False}
            return {"state": "invalid", "swapouts_delta": None, "swap_scope": None, "zero_swap_verified": False}
        return {"state": "legacy_unstructured", "swapouts_delta": None, "swap_scope": None, "zero_swap_verified": False}
    benv = profile["bench_env"]
    if not isinstance(benv, dict):
        return {"state": "invalid", "swapouts_delta": None, "swap_scope": None, "zero_swap_verified": False}

    raw_sw = benv.get("swapouts_delta")
    raw_scope = benv.get("swap_scope")
    raw_phase = benv.get("swap_phase")
    scope_str = raw_scope.strip() if isinstance(raw_scope, str) else None
    scope_valid = bool(scope_str and SWAP_SCOPE_RE.match(scope_str))
    phase_str = raw_phase.strip() if isinstance(raw_phase, str) else None

    if raw_sw is None:
        if raw_scope is not None or raw_phase is not None:
            return {"state": "invalid", "swapouts_delta": None, "swap_scope": scope_str, "zero_swap_verified": False}
        return {"state": "legacy_unstructured", "swapouts_delta": None, "swap_scope": None, "zero_swap_verified": False}

    if not _is_nonneg_int_num(raw_sw):
        return {"state": "invalid", "swapouts_delta": None, "swap_scope": scope_str, "zero_swap_verified": False}

    sw_int = int(float(raw_sw))
    if sw_int == 0:
        if raw_scope is not None or raw_phase is not None:
            return {"state": "invalid", "swapouts_delta": 0, "swap_scope": scope_str, "zero_swap_verified": False}
        return {"state": "zero_swap", "swapouts_delta": 0, "swap_scope": None, "zero_swap_verified": True}

    if not scope_valid:
        return {"state": "invalid", "swapouts_delta": sw_int, "swap_scope": scope_str, "zero_swap_verified": False}
    if raw_phase is not None:
        if phase_str == "init_only" and scope_str and INIT_SWAP_SCOPE_RE.match(scope_str):
            return {
                "state": "scoped_init_swap",
                "swapouts_delta": sw_int,
                "swap_scope": scope_str,
                "zero_swap_verified": False,
            }
        return {"state": "invalid", "swapouts_delta": sw_int, "swap_scope": scope_str, "zero_swap_verified": False}
    return {
        "state": "scoped_experimental_swap",
        "swapouts_delta": sw_int,
        "swap_scope": scope_str,
        "zero_swap_verified": False,
    }


def _match_precision_segment(text: str) -> str | None:
    if not text:
        return None
    for tier, pat in _PRECISION_PATTERNS:
        if pat.search(text):
            return tier
    return None


def infer_precision_tier(profile: dict[str, Any]) -> str:
    """Return declared `precision_tier` if valid, else deterministically infer one of `VALID_PRECISION_TIERS`."""
    if not isinstance(profile, dict):
        return "4bit"
    declared = profile.get("precision_tier")
    if isinstance(declared, str) and declared in VALID_PRECISION_TIERS:
        return declared

    quant_raw = str(profile.get("quantization") or "").strip()
    if quant_raw:
        # 1. Inspect primary model weight prefix before secondary drafter/KV/flag clauses (+, (, /).
        quant_head = re.split(r"[+(/]", quant_raw, maxsplit=1)[0].strip()
        hit = _match_precision_segment(quant_head)
        if hit:
            return hit
        # 2. Strip runtime KV/state format flags before matching full quantization description.
        quant_clean = re.sub(r"--(?:kv|state)-format\s+\S+", "", quant_raw, flags=re.I)
        quant_clean = re.sub(r"\b(?:kv|state|drafter|draft)\b[^,+)]*", "", quant_clean, flags=re.I)
        hit = _match_precision_segment(quant_clean)
        if hit:
            return hit

    pid_raw = str(profile.get("profile_id") or "").strip()
    if pid_raw:
        # Strip trailing KV/drafter suffixes so primary weight token wins when scanning profile_id.
        pid_clean = re.sub(r"-(?:tq[48]|nvfp4|q[48]kv|bf16state)(?=-|$)", "", pid_raw, flags=re.I)
        hit = _match_precision_segment(pid_clean)
        if hit:
            return hit
        hit = _match_precision_segment(pid_raw)
        if hit:
            return hit

    return "4bit"


def _normalize_spec_version(profile: dict[str, Any]) -> str:
    if not isinstance(profile, dict):
        return "1.0"
    raw = profile.get("bench_spec_version")
    if isinstance(raw, str) and raw in VALID_BENCH_SPEC_VERSIONS:
        return raw
    if _is_num(raw) and str(raw) in VALID_BENCH_SPEC_VERSIONS:
        return str(raw)
    return "1.0"


def _is_two_stage_media_profile(profile: dict[str, Any]) -> bool:
    mode = str(profile.get("mode") or "")
    if mode in ("table-offload", "moe-offload", "double-hybrid"):
        return True
    blob = f"{profile.get('quantization', '')} {profile.get('profile_id', '')}".lower()
    return any(tok in blob for tok in ("2-stage", "2stage", "two-stage", "te-evict", "te_evict"))


def extract_headline_perf(category: str, profile: dict[str, Any]) -> dict[str, Any]:
    """Authoritative headline performance extractor across v1.0, v1.1, and v2.0 profiles."""
    spec_version = _normalize_spec_version(profile)
    metrics = profile.get("metrics") if isinstance(profile, dict) and isinstance(profile.get("metrics"), dict) else {}

    if category in ("llm", "vlm"):
        pp_4k_val = float(metrics["pp_4k_tok_s"]) if _is_num(metrics.get("pp_4k_tok_s")) else None
        pp_fb_val: float | None = None
        pp_fb_key: str | None = None
        for k in ("pp_4k_tok_s", "pp_2k_tok_s", "pp_1k_tok_s", "pp_16k_tok_s", "pp_32k_tok_s"):
            if _is_num(metrics.get(k)):
                pp_fb_val = float(metrics[k])
                pp_fb_key = k
                break
        if pp_fb_val is None:
            for k, v in metrics.items():
                if str(k).startswith("pp_") and _is_num(v):
                    pp_fb_val = float(v)
                    pp_fb_key = str(k)
                    break

        tg_val: float | None = None
        tg_key: str | None = None
        mode_tag = "avg" if spec_version in ("1.1", "2.0", "3.0") else "peak"

        has_avg = _is_pos_num(metrics.get("tg_avg_tok_s")) if spec_version == "3.0" else _is_num(metrics.get("tg_avg_tok_s"))
        has_peak = _is_num(metrics.get("tg_peak_tok_s"))
        if spec_version == "3.0":
            if has_avg:
                tg_val = float(metrics["tg_avg_tok_s"])
                tg_key = "tg_avg_tok_s"
            mode_tag = "avg"
        elif (spec_version in ("1.1", "2.0") and has_avg) or (has_avg and not has_peak):
            tg_val = float(metrics["tg_avg_tok_s"])
            tg_key = "tg_avg_tok_s"
            mode_tag = "avg"
        else:
            for k in ("tg_peak_tok_s", "tg_4k_tok_s", "tg_1k_tok_s", "tg_128_tok_s", "tg_16k_tok_s"):
                if _is_num(metrics.get(k)):
                    tg_val = float(metrics[k])
                    tg_key = k
                    mode_tag = "peak"
                    break
            if tg_val is None:
                for k, v in metrics.items():
                    if str(k).startswith("tg_") and _is_num(v):
                        tg_val = float(v)
                        tg_key = str(k)
                        mode_tag = "avg" if k == "tg_avg_tok_s" else "peak"
                        break

        if spec_version == "3.0":
            spec_badge = "v3 (5-task avg)"
        elif spec_version == "2.0":
            spec_badge = "v2 (5-task avg)"
        elif spec_version == "1.1":
            spec_badge = "v1.1 (avg)"
        else:
            spec_badge = "v1 (peak)"

        return {
            "value": tg_val,
            "metric_key": tg_key,
            "spec_version": spec_version,
            "mode_tag": mode_tag,
            "spec_badge": spec_badge,
            "pp_4k_tok_s": pp_4k_val,
            "pp_fallback_val": pp_fb_val,
            "pp_fallback_key": pp_fb_key,
            "higher_is_better": True,
            "unit": "tok/s",
        }

    # Image / Video modality
    val: float | None = None
    mkey: str | None = None
    for k in ("gen_s", "total_s", "warm_gen_s", "cold_e2e_s"):
        if _is_pos_num(metrics.get(k)):
            val = float(metrics[k])
            mkey = k
            break

    timing_mode = profile.get("timing_mode") if isinstance(profile, dict) else None
    if timing_mode == "resident_warm":
        mode_tag = "warm"
        spec_badge = "warm"
    elif timing_mode == "cold_e2e":
        mode_tag = "e2e"
        spec_badge = "2-stage e2e" if _is_two_stage_media_profile(profile) else "e2e"
    elif mkey == "warm_gen_s":
        mode_tag = "warm"
        spec_badge = "warm"
    else:
        mode_tag = "e2e"
        spec_badge = "v1" if spec_version == "1.0" else ("2-stage e2e" if _is_two_stage_media_profile(profile) else "e2e")

    return {
        "value": val,
        "metric_key": mkey,
        "spec_version": spec_version,
        "mode_tag": mode_tag,
        "spec_badge": spec_badge,
        "pp_4k_tok_s": None,
        "pp_fallback_val": None,
        "pp_fallback_key": None,
        "higher_is_better": False,
        "unit": "s",
    }


def extract_headline_speedup(category: str, profile: dict[str, Any]) -> dict[str, Any]:
    """Extract dual speedup metrics (`vs_stock`, `vs_controlled`, `pure_opt_pct`) with v1.0 legacy fallback."""
    if not isinstance(profile, dict):
        return {
            "vs_stock": None,
            "vs_controlled": None,
            "pure_opt_pct": None,
            "primary": None,
            "stock_source": None,
            "controlled_source": None,
        }

    perf = extract_headline_perf(category, profile)
    tuned_val = perf["value"]
    metrics = profile.get("metrics") if isinstance(profile.get("metrics"), dict) else {}
    baselines = profile.get("baselines") if isinstance(profile.get("baselines"), dict) else {}
    stock_blk = baselines.get("stock") if isinstance(baselines.get("stock"), dict) else None
    ctrl_blk = baselines.get("controlled") if isinstance(baselines.get("controlled"), dict) else None
    legacy_base = profile.get("baseline") if isinstance(profile.get("baseline"), dict) else None

    stock_source: str | None = None
    if stock_blk and isinstance(stock_blk.get("source"), str) and stock_blk["source"].strip():
        stock_source = stock_blk["source"].strip()
    elif legacy_base and isinstance(legacy_base.get("source"), str) and legacy_base["source"].strip():
        stock_source = legacy_base["source"].strip()

    controlled_source: str | None = None
    if ctrl_blk and isinstance(ctrl_blk.get("source"), str) and ctrl_blk["source"].strip():
        controlled_source = ctrl_blk["source"].strip()

    vs_stock: float | None = None
    if _is_pos_num(metrics.get("speedup_vs_stock")):
        vs_stock = round(float(metrics["speedup_vs_stock"]), 2)
    elif stock_blk is not None and tuned_val is not None and tuned_val > 0.0:
        if category in ("llm", "vlm"):
            b_tg = stock_blk.get("tg_avg_tok_s") if "tg_avg_tok_s" in stock_blk else stock_blk.get("tg_tok_s")
            if _is_pos_num(b_tg):
                vs_stock = round(tuned_val / float(b_tg), 2)
        else:
            b_gen = stock_blk.get("gen_s")
            if _is_pos_num(b_gen):
                vs_stock = round(float(b_gen) / tuned_val, 2)
    elif _is_pos_num(metrics.get("speedup_vs_baseline")):
        vs_stock = round(float(metrics["speedup_vs_baseline"]), 2)
    elif legacy_base is not None:
        if category in ("llm", "vlm"):
            pm = str(legacy_base.get("primary_metric") or "tg")
            if pm == "pp" and _is_pos_num(legacy_base.get("pp_tok_s")):
                ctx = str(legacy_base.get("pp_context") or "2K")
                ctx_key = f"pp_{ctx.lower()}_tok_s"
                pp_t = (
                    metrics.get(ctx_key)
                    or metrics.get("pp_2k_tok_s")
                    or metrics.get("pp_4k_tok_s")
                    or metrics.get("pp_16k_tok_s")
                    or metrics.get("pp_32k_tok_s")
                )
                if _is_pos_num(pp_t):
                    vs_stock = round(round(float(pp_t), 1) / round(float(legacy_base["pp_tok_s"]), 1), 2)
            elif pm == "tg_64k" and _is_pos_num(legacy_base.get("tg_64k_tok_s")) and _is_pos_num(metrics.get("tg_64k_tok_s")):
                vs_stock = round(round(float(metrics["tg_64k_tok_s"]), 1) / round(float(legacy_base["tg_64k_tok_s"]), 1), 2)
            elif _is_pos_num(legacy_base.get("tg_tok_s")) and tuned_val is not None and tuned_val > 0.0:
                vs_stock = round(round(tuned_val, 1) / float(legacy_base["tg_tok_s"]), 2)
        elif _is_pos_num(legacy_base.get("gen_s")) and tuned_val is not None and tuned_val > 0.0:
            vs_stock = round(float(legacy_base["gen_s"]) / tuned_val, 2)

    vs_controlled: float | None = None
    if _is_pos_num(metrics.get("speedup_vs_controlled")):
        vs_controlled = round(float(metrics["speedup_vs_controlled"]), 2)
    elif ctrl_blk is not None and tuned_val is not None and tuned_val > 0.0:
        if category in ("llm", "vlm"):
            c_tg = ctrl_blk.get("tg_avg_tok_s") if "tg_avg_tok_s" in ctrl_blk else ctrl_blk.get("tg_tok_s")
            if _is_pos_num(c_tg):
                vs_controlled = round(tuned_val / float(c_tg), 2)
        else:
            c_gen = ctrl_blk.get("gen_s")
            if _is_pos_num(c_gen):
                vs_controlled = round(float(c_gen) / tuned_val, 2)

    pure_opt_pct = round((vs_controlled - 1.0) * 100.0, 2) if vs_controlled is not None else None
    primary = vs_stock if vs_stock is not None else vs_controlled

    return {
        "vs_stock": vs_stock,
        "vs_controlled": vs_controlled,
        "pure_opt_pct": pure_opt_pct,
        "primary": primary,
        "stock_source": stock_source,
        "controlled_source": controlled_source,
    }


def extract_max_context_tokens(profile: dict[str, Any]) -> int | None:
    """Return `max_zero_swap_ctx` if declared, else infer highest zero-swap context from `metrics` or `recipe`."""
    if not isinstance(profile, dict):
        return None
    declared = profile.get("max_zero_swap_ctx")
    if isinstance(declared, int) and not isinstance(declared, bool) and declared > 0:
        return int(declared)
    if _is_pos_num(declared):
        return int(declared)

    candidates: list[int] = []
    metrics = profile.get("metrics")
    if isinstance(metrics, dict):
        for k, v in metrics.items():
            if not _is_pos_num(v):
                continue
            m = _METRIC_CTX_RE.match(str(k))
            if m:
                candidates.append(int(m.group(1)) * 1024)

    recipe = profile.get("recipe")
    if isinstance(recipe, dict):
        flags = recipe.get("flags")
        if isinstance(flags, dict):
            for fk in ("max_context", "max-context", "ctx_size", "ctx-size", "max_model_len", "context_length"):
                fv = flags.get(fk)
                if isinstance(fv, int) and not isinstance(fv, bool) and fv >= 512:
                    candidates.append(int(fv))
                elif isinstance(fv, str) and fv.strip().isdigit() and int(fv.strip()) >= 512:
                    candidates.append(int(fv.strip()))
        for sk in ("launch_cmd", "omlx_recipe", "script"):
            sv = recipe.get(sk)
            if isinstance(sv, str) and sv:
                for m in _RECIPE_CTX_FLAG_RE.finditer(sv):
                    val = int(m.group(1))
                    if val >= 512:
                        candidates.append(val)
                for m in _RECIPE_CTX_KV_RE.finditer(sv):
                    val = int(m.group(1))
                    if val >= 512:
                        candidates.append(val)

    return max(candidates) if candidates else None


def _extract_primary_llm_metrics(metrics: dict[str, Any]) -> tuple[float | None, str | None, float | None, str | None]:
    perf = extract_headline_perf("llm", {"metrics": metrics})
    pp_val = perf["pp_4k_tok_s"] if perf["pp_4k_tok_s"] is not None else perf["pp_fallback_val"]
    pp_key = "pp_4k_tok_s" if perf["pp_4k_tok_s"] is not None else perf["pp_fallback_key"]
    return perf["value"], perf["metric_key"], pp_val, pp_key


def classify_usability_tier(category: str, profile: dict[str, Any]) -> dict[str, Any]:
    """Classify a verified profile into smooth / usable / experimental / unusable (D-20261211-02)."""
    metrics = profile.get("metrics") if isinstance(profile, dict) else None
    if not isinstance(metrics, dict):
        tier = "unusable"
        reason = "missing metrics mapping"
    elif category in ("llm", "vlm"):
        th = USABILITY_THRESHOLDS["llm"]
        perf = extract_headline_perf(category, profile)
        tg = perf["value"]
        tgk = perf["metric_key"]
        pp = perf["pp_4k_tok_s"] if perf["pp_4k_tok_s"] is not None else perf["pp_fallback_val"]
        ppk = "pp_4k_tok_s" if perf["pp_4k_tok_s"] is not None else perf["pp_fallback_key"]
        if tg is None:
            tier = "unusable"
            reason = "missing tg_* metric"
        elif tg < th["experimental_min_tg"] or (pp is not None and pp < th["experimental_min_pp"]):
            tier = "unusable"
            reason = (
                f"{tgk}={tg:.1f} tok/s, {ppk}={pp:.1f} tok/s (floor: TG>={th['experimental_min_tg']}, PP>={th['experimental_min_pp']})"
                if pp is not None
                else f"{tgk}={tg:.1f} tok/s < {th['experimental_min_tg']}"
            )
        elif tg < th["usable_min_tg"] or (pp is not None and pp < th["usable_min_pp"]):
            tier = "experimental"
            reason = (
                f"{tgk}={tg:.1f} tok/s, {ppk}={pp:.1f} tok/s (usable floor: TG>={th['usable_min_tg']}, PP>={th['usable_min_pp']})"
                if pp is not None
                else f"{tgk}={tg:.1f} tok/s < {th['usable_min_tg']}"
            )
        elif tg >= th["smooth_min_tg"] and (pp is None or pp >= th["smooth_min_pp"]):
            tier = "smooth"
            reason = f"{tgk}={tg:.1f} tok/s" + (f", {ppk}={pp:.1f} tok/s" if pp is not None else "")
        else:
            tier = "usable"
            reason = f"{tgk}={tg:.1f} tok/s" + (f", {ppk}={pp:.1f} tok/s" if pp is not None else "")
    elif category in ("image", "video"):
        th = USABILITY_THRESHOLDS[category]
        perf = extract_headline_perf(category, profile)
        t = perf["value"]
        if t is None or t <= 0:
            tier = "unusable"
            reason = "missing positive gen_s/total_s"
        else:
            if t > th["experimental_max_s"]:
                tier = "unusable"
                reason = f"gen_s={t:.1f}s > {th['experimental_max_s']:.0f}s ceiling"
            elif t > th["usable_max_s"]:
                tier = "experimental"
                reason = f"gen_s={t:.1f}s in ({th['usable_max_s']:.0f}s, {th['experimental_max_s']:.0f}s]"
            elif t <= th["smooth_max_s"]:
                tier = "smooth"
                reason = f"gen_s={t:.1f}s <= {th['smooth_max_s']:.0f}s"
            else:
                tier = "usable"
                reason = f"gen_s={t:.1f}s <= {th['usable_max_s']:.0f}s"
    else:
        tier = "usable"
        reason = f"unknown category '{category}'"

    emoji, label_en, label_zh = _USABILITY_META[tier]
    return {
        "tier": tier,
        "emoji": emoji,
        "label_en": label_en,
        "label_zh": label_zh,
        "reason": reason,
        "is_recommendable": tier in ("smooth", "usable"),
        "is_admissible": tier != "unusable",
    }


def evaluate_v21_fidelity(entry: dict[str, Any], *, category: str = "llm") -> dict[str, Any]:
    """Evaluate a v2.1 `quant_quality` variant entry under conservative bucket-floor grading (§2.5 / §2.6).

    Returns:
      {
        "grade": int | None,               # 1..4 when passed and gradable, else None
        "passed": bool,                    # True iff no Gate 2 hard floor was violated
        "reasons": list[str],              # Failure reasons (empty when passed=True)
        "grade_from_recovery": int | None, # Track A Recovery % bucket grade (LLM/VLM)
        "grade_from_kld": int | None,      # Track B 4-domain KLD bucket grade (LLM/VLM)
      }
    """
    if not isinstance(entry, dict):
        return {
            "grade": None,
            "passed": False,
            "reasons": ["quant_quality entry must be a mapping"],
            "grade_from_recovery": None,
            "grade_from_kld": None,
        }

    cat = str(category or "llm").strip().lower()
    reasons: list[str] = []

    if cat in ("image", "video"):
        g_ssim: int | None = None
        if _is_num(entry.get("ssim")):
            s = float(entry["ssim"])
            if s < 0.80:
                reasons.append(f"ssim={s:.4f} < 0.80 structural similarity floor")
            elif s >= 0.97:
                g_ssim = 1
            elif s >= 0.90:
                g_ssim = 2
            elif s >= 0.84:
                g_ssim = 3
            else:
                g_ssim = 4

        g_lpips: int | None = None
        if _is_num(entry.get("lpips")):
            lp = float(entry["lpips"])
            if lp > 0.25:
                reasons.append(f"lpips={lp:.4f} > 0.25 perceptual distance ceiling")
            elif lp <= 0.04:
                g_lpips = 1
            elif lp <= 0.10:
                g_lpips = 2
            elif lp <= 0.18:
                g_lpips = 3
            else:
                g_lpips = 4

        if reasons:
            return {
                "grade": None,
                "passed": False,
                "reasons": reasons,
                "grade_from_recovery": None,
                "grade_from_kld": None,
            }

        media_grades = [g for g in (g_ssim, g_lpips) if g is not None]
        grade = max(media_grades) if media_grades else None
        return {
            "grade": grade,
            "passed": True,
            "reasons": [],
            "grade_from_recovery": None,
            "grade_from_kld": None,
        }

    # LLM / VLM dual-track bucket-floor evaluation (§2.5)
    ref_kind = str(entry.get("ref_kind") or "").strip()
    eval_mode = str(entry.get("eval_mode") or "").strip()
    is_abs_only = (ref_kind == "none_absolute_only") or (eval_mode == "absolute_only")
    fine_tune_deriv = entry.get("fine_tune_derivative") is True
    eval_sampling = str(entry.get("eval_sampling") or "")
    is_always_thinking_eval = bool(re.search(r"\bthink=all\b", eval_sampling, flags=re.IGNORECASE))
    is_thinking_eval = (not is_always_thinking_eval) and (
        bool(re.search(r"\bthink=", eval_sampling, flags=re.IGNORECASE))
        or (entry.get("non_thinking_truncation_rate_pct") is not None)
    )

    if fine_tune_deriv:
        dbase = entry.get("derivative_base")
        if not isinstance(dbase, str) or not dbase.strip():
            reasons.append("fine_tune_derivative=true requires non-empty derivative_base")

    g_rec: int | None = None
    if not is_abs_only:
        if _is_num(entry.get("recovery_pct")):
            rec = float(entry["recovery_pct"])
            if rec < 72.0:
                reasons.append(f"recovery_pct={rec:.2f}% < 72.0% Gate 2 floor")
            elif rec >= 98.0:
                g_rec = 1
            elif rec >= 93.0:
                g_rec = 2
            elif rec >= 83.0:
                g_rec = 3
            else:
                g_rec = 4

        if _is_num(entry.get("min_dim_recovery_pct")):
            mdr = float(entry["min_dim_recovery_pct"])
            if mdr < 55.0:
                reasons.append(f"min_dim_recovery_pct={mdr:.2f}% < 55.0% single-dimension floor")
        else:
            for dim_k in ("lcb_recovery_pct", "bfcl_recovery_pct", "reason_recovery_pct", "ifeval_recovery_pct"):
                if _is_num(entry.get(dim_k)) and float(entry[dim_k]) < 55.0:
                    reasons.append(f"{dim_k}={float(entry[dim_k]):.2f}% < 55.0% single-dimension floor")

    g_kld: int | None = None
    if _is_num(entry.get("kld_4domain")):
        kld = float(entry["kld_4domain"])
        if not fine_tune_deriv:
            if kld > 0.350:
                reasons.append(f"kld_4domain={kld:.4f} > 0.350 Gate 2 KLD ceiling")
            elif kld <= 0.030:
                g_kld = 1
            elif kld <= 0.080:
                g_kld = 2
            elif kld <= 0.180:
                g_kld = 3
            else:
                g_kld = 4

    eff_loop: float | None = None
    for loop_k in ("ngram_loop_rate", "loop_rate_pct"):
        if _is_num(entry.get(loop_k)):
            lv = float(entry[loop_k])
            if eff_loop is None:
                eff_loop = lv
            if lv > 2.0:
                reasons.append(f"{loop_k}={lv:.2f}% > 2.0% repetition ceiling")

    non_think_ceiling = 3.0 if (fine_tune_deriv and eff_loop is not None and eff_loop == 0.0) else 2.0
    if is_always_thinking_eval:
        if eff_loop is None:
            reasons.append("mandatory always-thinking evaluation (think=all) requires numeric ngram_loop_rate")
        if _is_num(entry.get("truncation_rate_pct")) and float(entry["truncation_rate_pct"]) > 6.0:
            reasons.append(
                f"truncation_rate_pct={float(entry['truncation_rate_pct']):.2f}% > 6.0% mandatory-thinking truncation ceiling"
            )
    elif is_thinking_eval:
        if _is_num(entry.get("non_thinking_truncation_rate_pct")):
            nt_tr = float(entry["non_thinking_truncation_rate_pct"])
            if nt_tr > non_think_ceiling:
                reasons.append(
                    f"non_thinking_truncation_rate_pct={nt_tr:.2f}% > {non_think_ceiling:.1f}% non-thinking truncation ceiling"
                )
        else:
            reasons.append("thinking-enabled evaluation requires numeric non_thinking_truncation_rate_pct")
        if _is_num(entry.get("truncation_rate_pct")) and float(entry["truncation_rate_pct"]) > 6.0:
            reasons.append(
                f"truncation_rate_pct={float(entry['truncation_rate_pct']):.2f}% > 6.0% deep-CoT truncation ceiling"
            )
    else:
        if _is_num(entry.get("truncation_rate_pct")) and float(entry["truncation_rate_pct"]) > 2.0:
            reasons.append(f"truncation_rate_pct={float(entry['truncation_rate_pct']):.2f}% > 2.0% truncation ceiling")

    if reasons:
        return {
            "grade": None,
            "passed": False,
            "reasons": reasons,
            "grade_from_recovery": g_rec,
            "grade_from_kld": g_kld,
        }

    present_grades = [g for g in (g_rec, g_kld) if g is not None]
    grade = max(present_grades) if present_grades else None
    if fine_tune_deriv and grade is not None:
        grade = max(3, grade)
    return {
        "grade": grade,
        "passed": True,
        "reasons": [],
        "grade_from_recovery": g_rec,
        "grade_from_kld": g_kld,
    }


def compute_fidelity_grade(entry: dict[str, Any], *, category: str = "llm") -> int | None:
    """Return the conservative bucket-floor v2.1 fidelity grade (1..4), or None if failed/ungradable."""
    return evaluate_v21_fidelity(entry, category=category)["grade"]


def _validate_quant_quality_entry(
    entry: Any,
    label: str,
    path: Path,
    errs: list[str],
    *,
    section: str = "variants",
    category: str = "llm",
) -> None:
    if not isinstance(entry, dict):
        errs.append(f"{path}: {label} must be a mapping")
        return
    if not entry:
        errs.append(f"{path}: {label} cannot be empty")
        return

    if "precision_tier" in entry and entry["precision_tier"] is not None:
        if entry["precision_tier"] not in VALID_PRECISION_TIERS:
            errs.append(f"{path}: {label}.precision_tier '{entry['precision_tier']}' invalid (valid: {list(VALID_PRECISION_TIERS)})")
    if "passed" in entry and entry["passed"] is not None and not isinstance(entry["passed"], bool):
        errs.append(f"{path}: {label}.passed must be a boolean")
    if "fine_tune_derivative" in entry and entry["fine_tune_derivative"] is not None and not isinstance(entry["fine_tune_derivative"], bool):
        errs.append(f"{path}: {label}.fine_tune_derivative must be a boolean")
    for bool_k in ("kld_cross_base", "is_uniform_4bit_kv"):
        if bool_k in entry and entry[bool_k] is not None and not isinstance(entry[bool_k], bool):
            errs.append(f"{path}: {label}.{bool_k} must be a boolean")
    for ctx_k in ("verified_max_ctx", "policy_max_ctx"):
        if ctx_k in entry and entry[ctx_k] is not None:
            cv = entry[ctx_k]
            if not isinstance(cv, int) or isinstance(cv, bool) or cv < 4096:
                errs.append(f"{path}: {label}.{ctx_k} must be an int >= 4096")

    # v2.1 enums and formatted identifiers
    qver = entry.get("quality_eval_version")
    if "quality_eval_version" in entry and qver is not None:
        if not isinstance(qver, str) or qver not in VALID_QUALITY_EVAL_VERSIONS:
            errs.append(
                f"{path}: {label}.quality_eval_version '{qver}' invalid (must be string in {list(VALID_QUALITY_EVAL_VERSIONS)})"
            )
    if "ref_kind" in entry and entry["ref_kind"] is not None:
        if not isinstance(entry["ref_kind"], str) or entry["ref_kind"] not in VALID_REF_KINDS:
            errs.append(f"{path}: {label}.ref_kind '{entry['ref_kind']}' invalid (valid: {list(VALID_REF_KINDS)})")
    if "eval_mode" in entry and entry["eval_mode"] is not None:
        if not isinstance(entry["eval_mode"], str) or entry["eval_mode"] not in VALID_EVAL_MODES:
            errs.append(f"{path}: {label}.eval_mode '{entry['eval_mode']}' invalid (valid: {list(VALID_EVAL_MODES)})")
    if "ref_date" in entry and entry["ref_date"] is not None:
        rd_raw = entry["ref_date"]
        if isinstance(rd_raw, (bool, int, float, list, dict)) or not DATE_RE.match(str(rd_raw).strip()):
            errs.append(f"{path}: {label}.ref_date '{rd_raw}' must be YYYY-MM-DD")
    if "manifest_sha256" in entry and entry["manifest_sha256"] is not None:
        msha = entry["manifest_sha256"]
        if not isinstance(msha, str) or not HEX_SHA256_RE.match(msha.strip()):
            errs.append(f"{path}: {label}.manifest_sha256 must be a 64-char hex SHA256 digest")

    for str_k in (
        "hf_repo",
        "quantization",
        "summary",
        "kind",
        "id",
        "variant_id",
        "eval_engine",
        "ref_label",
        "ref_api_model",
        "eval_sampling",
        "ref_provider",
        "derivative_base",
        "tested_engine_version",
    ):
        if str_k in entry and entry[str_k] is not None:
            if not isinstance(entry[str_k], str) or not entry[str_k].strip():
                errs.append(f"{path}: {label}.{str_k} must be a non-empty string")

    for non_neg_k in (
        "kld",
        "kld_wiki",
        "kld_code",
        "kld_4domain",
        "kld_en",
        "kld_zh",
        "kld_tool",
        "logit_kld_delta",
        "kld_delta",
        "lpips",
        "lcb_recovery_raw_pct",
        "bfcl_recovery_raw_pct",
        "reason_recovery_raw_pct",
        "ifeval_recovery_raw_pct",
        "paired_delta_ci95_pct",
    ):
        if non_neg_k in entry and entry[non_neg_k] is not None:
            if not _is_num(entry[non_neg_k]) or float(entry[non_neg_k]) < 0.0:
                errs.append(f"{path}: {label}.{non_neg_k} must be a number >= 0.0")

    for signed_k in ("capability_delta_pp", "ifeval_16k_delta_pp"):
        if signed_k in entry and entry[signed_k] is not None:
            if not _is_num(entry[signed_k]):
                errs.append(f"{path}: {label}.{signed_k} must be a finite number")

    for pos_k in ("ppl", "ppl_wiki", "ppl_code"):
        if pos_k in entry and entry[pos_k] is not None:
            if not _is_pos_num(entry[pos_k]):
                errs.append(f"{path}: {label}.{pos_k} must be a positive number")

    if "ssim" in entry and entry["ssim"] is not None:
        if not _is_num(entry["ssim"]) or not (0.0 <= float(entry["ssim"]) <= 1.0):
            errs.append(f"{path}: {label}.ssim must be between 0.0 and 1.0")

    for pct_k in (
        "humaneval_pass_pct",
        "humaneval_retention_pct",
        "gsm8k_pass_pct",
        "gsm8k_retention_pct",
        "retention_pct",
        "needle_16k_pct",
        "needle_32k_pct",
        "needle_pass_pct",
        "ngram_loop_rate",
        "loop_rate_pct",
        "recovery_pct",
        "min_dim_recovery_pct",
        "recovery_ci95_pct",
        "abs_score_pct",
        "lcb_pass_pct",
        "lcb_recovery_pct",
        "bfcl_pass_pct",
        "bfcl_recovery_pct",
        "reason_pass_pct",
        "reason_recovery_pct",
        "ifeval_pass_pct",
        "ifeval_recovery_pct",
        "truncation_rate_pct",
        "non_thinking_truncation_rate_pct",
        "top1_agreement_pct",
        "ifeval_16k_pass_pct",
    ):
        if pct_k in entry and entry[pct_k] is not None:
            if not _is_num(entry[pct_k]) or not (0.0 <= float(entry[pct_k]) <= 100.0):
                errs.append(f"{path}: {label}.{pct_k} must be between 0.0 and 100.0")

    fg_valid = False
    if "fidelity_grade" in entry and entry["fidelity_grade"] is not None:
        fg = entry["fidelity_grade"]
        if not isinstance(fg, int) or isinstance(fg, bool) or fg not in VALID_FIDELITY_GRADES:
            errs.append(f"{path}: {label}.fidelity_grade must be an int in {list(VALID_FIDELITY_GRADES)}")
        else:
            fg_valid = True

    if "clamped_count" in entry and entry["clamped_count"] is not None:
        cc = entry["clamped_count"]
        if not isinstance(cc, int) or isinstance(cc, bool) or cc < 0:
            errs.append(f"{path}: {label}.clamped_count must be an int >= 0")

    if "prompt_count" in entry and entry["prompt_count"] is not None:
        pc = entry["prompt_count"]
        if not isinstance(pc, int) or isinstance(pc, bool) or pc < 1:
            errs.append(f"{path}: {label}.prompt_count must be an int >= 1")

    if "low_baseline_dims" in entry and entry["low_baseline_dims"] is not None:
        lbd = entry["low_baseline_dims"]
        if not isinstance(lbd, list) or not all(isinstance(d, str) and d in VALID_V21_DIMS for d in lbd):
            errs.append(f"{path}: {label}.low_baseline_dims must be a list of strings in {list(VALID_V21_DIMS)}")

    # v2.1 semantic guards on variant entries
    if entry.get("fine_tune_derivative") is True:
        if not isinstance(entry.get("derivative_base"), str) or not str(entry.get("derivative_base")).strip():
            errs.append(f"{path}: {label}.fine_tune_derivative=true requires non-empty derivative_base")
        if not isinstance(entry.get("summary"), str) or not str(entry.get("summary")).strip():
            errs.append(f"{path}: {label}.fine_tune_derivative=true requires clear summary disclosure")
    elif entry.get("derivative_base") is not None:
        errs.append(f"{path}: {label}.derivative_base is only valid when fine_tune_derivative=true")

    if qver == "2.1" and section == "variants":
        eval_eng = entry.get("eval_engine")
        if isinstance(eval_eng, str) and "proxy" in eval_eng.lower():
            errs.append(
                f"{path}: {label}.eval_engine '{eval_eng}' cannot use a proxy approximation under quality_eval_version '2.1'"
            )

        ev = evaluate_v21_fidelity(entry, category=category)
        if not ev["passed"]:
            if fg_valid:
                errs.append(
                    f"{path}: {label}.fidelity_grade={entry['fidelity_grade']} invalid — v2.1 metrics fail Gate 2 "
                    f"({'; '.join(ev['reasons'])})"
                )
            elif entry.get("passed") is not False:
                errs.append(
                    f"{path}: {label} fails v2.1 Gate 2 fidelity floor ({'; '.join(ev['reasons'])})"
                )
        elif fg_valid:
            if ev["grade"] is not None and entry["fidelity_grade"] != ev["grade"]:
                errs.append(
                    f"{path}: {label}.fidelity_grade={entry['fidelity_grade']} disagrees with bucket-floor computed "
                    f"grade {ev['grade']} (recovery_grade={ev['grade_from_recovery']}, kld_grade={ev['grade_from_kld']})"
                )
            elif ev["grade"] is None and str(entry.get("ref_kind") or "").strip() == "none_absolute_only":
                errs.append(
                    f"{path}: {label}.fidelity_grade={entry['fidelity_grade']} cannot be set under "
                    "ref_kind='none_absolute_only' without kld_4domain"
                )


def _validate_quant_quality(qq: Any, path: Path, errs: list[str], *, category: str = "llm") -> None:
    if not isinstance(qq, dict):
        errs.append(f"{path}: quant_quality must be a mapping")
        return
    has_variants = "variants" in qq and qq["variants"] is not None
    has_modifiers = "runtime_modifiers" in qq and qq["runtime_modifiers"] is not None
    if not has_variants and not has_modifiers:
        errs.append(f"{path}: quant_quality must define non-empty 'variants' and/or 'runtime_modifiers'")
        return

    for section in ("variants", "runtime_modifiers"):
        blk = qq.get(section)
        if blk is None:
            continue
        if isinstance(blk, dict):
            if not blk:
                errs.append(f"{path}: quant_quality.{section} cannot be empty")
                continue
            for k, entry in blk.items():
                if not isinstance(k, str) or not k.strip():
                    errs.append(f"{path}: quant_quality.{section} keys must be non-empty strings")
                    continue
                _validate_quant_quality_entry(
                    entry,
                    f"quant_quality.{section}['{k}']",
                    path,
                    errs,
                    section=section,
                    category=category,
                )
        elif isinstance(blk, list):
            if not blk:
                errs.append(f"{path}: quant_quality.{section} cannot be empty")
                continue
            for idx, entry in enumerate(blk):
                _validate_quant_quality_entry(
                    entry,
                    f"quant_quality.{section}[{idx}]",
                    path,
                    errs,
                    section=section,
                    category=category,
                )
        else:
            errs.append(f"{path}: quant_quality.{section} must be a mapping or list")


def validate_meta(meta: dict[str, Any], path: Path) -> list[str]:
    errs: list[str] = []
    if not isinstance(meta, dict):
        return [f"{path}: root must be a YAML mapping"]
    for key in ("slug", "name", "category", "family", "source_repo", "license", "min_ram_gb", "summary"):
        if key not in meta or meta[key] in (None, ""):
            errs.append(f"{path}: missing required key '{key}'")
    slug = str(meta.get("slug", ""))
    if slug and not SLUG_RE.match(slug):
        errs.append(f"{path}: invalid slug '{slug}'")
    if slug and path.parent.name != slug:
        errs.append(f"{path}: slug '{slug}' must match directory name '{path.parent.name}'")
    cat = str(meta.get("category", ""))
    if cat and cat not in VALID_CATEGORIES:
        errs.append(f"{path}: invalid category '{cat}' (valid: {sorted(VALID_CATEGORIES)})")
    if cat and path.parent.parent.name != cat:
        errs.append(f"{path}: category '{cat}' must match parent folder '{path.parent.parent.name}'")
    min_ram = meta.get("min_ram_gb")
    if not isinstance(min_ram, int) or isinstance(min_ram, bool) or min_ram < 8:
        errs.append(f"{path}: min_ram_gb must be an int >= 8")
    if "native_max_ctx" in meta and meta["native_max_ctx"] is not None:
        nmc = meta["native_max_ctx"]
        if not isinstance(nmc, int) or isinstance(nmc, bool) or nmc < 2048:
            errs.append(f"{path}: native_max_ctx must be an int >= 2048")
    if "default_thinking" in meta and meta["default_thinking"] is not None:
        if not isinstance(meta["default_thinking"], bool):
            errs.append(f"{path}: default_thinking must be a boolean")
    if "long_ctx_quality" in meta and meta["long_ctx_quality"] is not None:
        lcq = meta["long_ctx_quality"]
        if not isinstance(lcq, dict) or not lcq:
            errs.append(f"{path}: long_ctx_quality must be a non-empty mapping")
        else:
            for ctx_k in ("verified_max_ctx", "policy_max_ctx"):
                if ctx_k in lcq and lcq[ctx_k] is not None:
                    cv = lcq[ctx_k]
                    if not isinstance(cv, int) or isinstance(cv, bool) or cv < 4096:
                        errs.append(f"{path}: long_ctx_quality.{ctx_k} must be an int >= 4096")
            for str_k in ("suite_version", "summary"):
                if str_k in lcq and lcq[str_k] is not None:
                    if not isinstance(lcq[str_k], str) or not lcq[str_k].strip():
                        errs.append(f"{path}: long_ctx_quality.{str_k} must be a non-empty string")
    if "aa_score" in meta and (not isinstance(meta["aa_score"], (int, float)) or isinstance(meta["aa_score"], bool)):
        errs.append(f"{path}: aa_score must be numeric")
    if "quant_quality" in meta and meta["quant_quality"] is not None:
        _validate_quant_quality(meta["quant_quality"], path, errs, category=cat or "llm")
    raw = str(meta).lower()
    for term in FORBIDDEN_INTERNAL_TERMS:
        if term in raw:
            errs.append(f"{path}: contains forbidden internal identifier '{term}'")
    return errs


def _has_valid_bottleneck_audit(profile: dict[str, Any]) -> bool:
    ba = profile.get("bottleneck_audit")
    if isinstance(ba, str):
        return bool(ba.strip())
    if isinstance(ba, dict):
        return any(v not in (None, "", [], {}) for v in ba.values())
    return False


def _extract_step_perf(category: str, step: dict[str, Any], spec_ver: str) -> float | None:
    if category in ("llm", "vlm"):
        if spec_ver in ("1.1", "2.0", "3.0"):
            return float(step["tg_avg_tok_s"]) if _is_pos_num(step.get("tg_avg_tok_s")) else None
        for k in ("tg_avg_tok_s", "tg_peak_tok_s", "tg_tok_s", "tg_4k_tok_s", "tg_1k_tok_s"):
            if _is_pos_num(step.get(k)):
                return float(step[k])
        return None
    if _is_pos_num(step.get("gen_s")):
        return float(step["gen_s"])
    return None


def _step_has_net_positive_gain(category: str, prev: dict[str, Any], curr: dict[str, Any], spec_ver: str) -> bool:
    """Occam's Razor: every ablation step must yield a net-positive gain in speed, wired RAM, swapouts, or context."""
    prev_perf = _extract_step_perf(category, prev, spec_ver)
    curr_perf = _extract_step_perf(category, curr, spec_ver)
    if prev_perf is not None and curr_perf is not None:
        if category in ("llm", "vlm") and curr_perf > prev_perf + 1e-6:
            return True
        if category in ("image", "video") and curr_perf < prev_perf - 1e-6:
            return True

    if category in ("llm", "vlm"):
        for aux_k in ("pp_4k_tok_s", "pp_tok_s", "tg_64k_tok_s", "tg_32k_tok_s", "tg_16k_tok_s", "tg_batch4_tok_s"):
            if _is_pos_num(prev.get(aux_k)) and _is_pos_num(curr.get(aux_k)):
                if float(curr[aux_k]) > float(prev[aux_k]) + 1e-6:
                    return True

    if _is_pos_num(prev.get("peak_wired_gb")) and _is_pos_num(curr.get("peak_wired_gb")):
        if float(curr["peak_wired_gb"]) < float(prev["peak_wired_gb"]) - 1e-6:
            return True

    prev_sw = prev.get("swapouts") if "swapouts" in prev else prev.get("swapouts_delta")
    curr_sw = curr.get("swapouts") if "swapouts" in curr else curr.get("swapouts_delta")
    if _is_num(prev_sw) and _is_num(curr_sw) and float(curr_sw) < float(prev_sw) - 1e-6:
        return True

    for ctx_k in ("max_zero_swap_ctx", "max_context", "context_tokens", "ctx_tokens"):
        if _is_pos_num(prev.get(ctx_k)) and _is_pos_num(curr.get(ctx_k)):
            if int(curr[ctx_k]) > int(prev[ctx_k]):
                return True

    return False


def validate_profile(
    profile: dict[str, Any],
    category: str,
    path: Path,
    *,
    meta: dict[str, Any] | None = None,
    resolved_qq: dict[str, Any] | None = None,
) -> list[str]:
    errs: list[str] = []
    if not isinstance(profile, dict):
        return [f"{path}: root must be a YAML mapping"]
    if "_catalog_qq_resolved" in profile:
        errs.append(f"{path}: source profile YAML cannot declare internal catalog key '_catalog_qq_resolved'")
    for key in ("profile_id", "chip", "ram_gb", "engine", "quantization", "mode", "metrics", "quality_check", "recipe"):
        if key not in profile or profile[key] in (None, ""):
            errs.append(f"{path}: missing required key '{key}'")
    pid = str(profile.get("profile_id", ""))
    if pid and not SLUG_RE.match(pid):
        errs.append(f"{path}: invalid profile_id '{pid}'")
    if pid and path.stem != pid:
        errs.append(f"{path}: profile_id '{pid}' must match filename stem '{path.stem}'")
    if not isinstance(profile.get("ram_gb"), int) or isinstance(profile.get("ram_gb"), bool) or profile["ram_gb"] < 8:
        errs.append(f"{path}: ram_gb must be an int >= 8")
    mode = str(profile.get("mode", ""))
    if mode and mode not in VALID_MODES:
        errs.append(f"{path}: invalid mode '{mode}' (valid: {sorted(VALID_MODES)})")
    vdate = str(profile.get("verified_date", ""))
    if vdate and not DATE_RE.match(vdate):
        errs.append(f"{path}: verified_date '{vdate}' must be YYYY-MM-DD")
    if "contributor" in profile and profile["contributor"] is not None:
        contrib = str(profile["contributor"]).strip()
        if not contrib.startswith("@") or len(contrib) < 2:
            errs.append(f"{path}: contributor '{contrib}' must start with '@' (e.g. '@alice')")
    if "verified_by" in profile and profile["verified_by"] is not None:
        vby = str(profile["verified_by"]).strip()
        if not vby:
            errs.append(f"{path}: verified_by cannot be empty")
    if "recommended" in profile and profile["recommended"] is not None:
        if not isinstance(profile["recommended"], bool):
            errs.append(f"{path}: recommended must be a boolean")
    if "tier_recommended" in profile and profile["tier_recommended"] is not None:
        if not isinstance(profile["tier_recommended"], bool):
            errs.append(f"{path}: tier_recommended must be a boolean")
    if "role_tag" in profile and profile["role_tag"] is not None:
        rtag = profile["role_tag"]
        if not isinstance(rtag, str) or rtag not in VALID_ROLE_TAGS:
            errs.append(f"{path}: invalid role_tag '{rtag}' (valid: {sorted(VALID_ROLE_TAGS)})")
    if "hf_repo" in profile and profile["hf_repo"] is not None:
        if not isinstance(profile["hf_repo"], str) or not profile["hf_repo"].strip():
            errs.append(f"{path}: hf_repo must be a non-empty string")
    if "min_macos" in profile and profile["min_macos"] is not None:
        mm = str(profile["min_macos"]).strip()
        if not MIN_MACOS_RE.match(mm):
            errs.append(f"{path}: min_macos '{mm}' must match MAJOR.MINOR[.PATCH] (e.g. '14.0', '15.0', '26.4')")
    if "min_chip" in profile and profile["min_chip"] is not None:
        mc = str(profile["min_chip"]).strip().lower()
        if not MIN_CHIP_RE.match(mc):
            errs.append(f"{path}: min_chip '{mc}' must match e.g. 'm1', 'm3', 'm5'")
    if "requires_sudo" in profile and profile["requires_sudo"] is not None:
        if not isinstance(profile["requires_sudo"], bool):
            errs.append(f"{path}: requires_sudo must be a boolean")

    # === v2 Top-Level Fields ===
    spec_ver = "1.0"
    if "bench_spec_version" in profile and profile["bench_spec_version"] is not None:
        bsv = profile["bench_spec_version"]
        if not isinstance(bsv, str) or bsv not in VALID_BENCH_SPEC_VERSIONS:
            errs.append(
                f"{path}: invalid bench_spec_version '{bsv}' (must be string in {list(VALID_BENCH_SPEC_VERSIONS)})"
            )
        else:
            spec_ver = bsv

    if "evidence_tier" in profile and profile["evidence_tier"] is not None:
        et = profile["evidence_tier"]
        if not isinstance(et, str) or et not in VALID_EVIDENCE_TIERS:
            errs.append(f"{path}: invalid evidence_tier '{et}' (valid: {list(VALID_EVIDENCE_TIERS)})")

    status = "active"
    if "status" in profile and profile["status"] is not None:
        st = profile["status"]
        if not isinstance(st, str) or st not in VALID_PROFILE_STATUSES:
            errs.append(f"{path}: invalid status '{st}' (valid: {list(VALID_PROFILE_STATUSES)})")
        else:
            status = st

    sup_by = profile.get("superseded_by")
    if status == "superseded":
        if not isinstance(sup_by, str) or not SLUG_RE.match(sup_by):
            errs.append(f"{path}: superseded profile must set valid superseded_by '<new_profile_id>'")
        elif sup_by == pid:
            errs.append(f"{path}: superseded_by '{sup_by}' cannot reference itself")
    elif sup_by is not None:
        errs.append(f"{path}: active profile cannot set superseded_by '{sup_by}'")

    if "gpu_cores" in profile and profile["gpu_cores"] is not None:
        gc = profile["gpu_cores"]
        if not isinstance(gc, int) or isinstance(gc, bool) or not (1 <= gc <= 512):
            errs.append(f"{path}: gpu_cores must be an integer between 1 and 512")

    if "precision_tier" in profile and profile["precision_tier"] is not None:
        pt = profile["precision_tier"]
        if not isinstance(pt, str) or pt not in VALID_PRECISION_TIERS:
            errs.append(f"{path}: invalid precision_tier '{pt}' (valid: {list(VALID_PRECISION_TIERS)})")

    if "timing_mode" in profile and profile["timing_mode"] is not None:
        tm = profile["timing_mode"]
        if not isinstance(tm, str) or tm not in VALID_TIMING_MODES:
            errs.append(f"{path}: invalid timing_mode '{tm}' (valid: {list(VALID_TIMING_MODES)})")

    if "max_zero_swap_ctx" in profile and profile["max_zero_swap_ctx"] is not None:
        mctx = profile["max_zero_swap_ctx"]
        if not isinstance(mctx, int) or isinstance(mctx, bool) or mctx < 512:
            errs.append(f"{path}: max_zero_swap_ctx must be an int >= 512")

    if "hf_revision" in profile and profile["hf_revision"] is not None:
        hf_rev = profile["hf_revision"]
        if not isinstance(hf_rev, str) or not GIT_REV_RE.match(hf_rev.strip()):
            errs.append(f"{path}: hf_revision must be a hex commit SHA (7-64 hex chars)")

    if "quant_quality_ref" in profile and profile["quant_quality_ref"] is not None:
        qqr = profile["quant_quality_ref"]
        if not isinstance(qqr, str) or not qqr.strip():
            errs.append(f"{path}: quant_quality_ref must be a non-empty string")

    if "bottleneck_audit" in profile and profile["bottleneck_audit"] is not None:
        if not _has_valid_bottleneck_audit(profile):
            errs.append(f"{path}: bottleneck_audit must be a non-empty string or structured mapping")

    # === Optional v3.0 Derived Top-Level Fields ===
    for ctx_field in ("usable_ctx", "copilot_usable_ctx", "quality_ctx_cap"):
        if ctx_field in profile and profile[ctx_field] is not None:
            cv = profile[ctx_field]
            if not isinstance(cv, int) or isinstance(cv, bool) or cv < 512:
                errs.append(f"{path}: {ctx_field} must be an int >= 512")
    if "recommended_max_input_tokens" in profile and profile["recommended_max_input_tokens"] is not None:
        rmi = profile["recommended_max_input_tokens"]
        if not isinstance(rmi, int) or isinstance(rmi, bool) or rmi < 1:
            errs.append(f"{path}: recommended_max_input_tokens must be an int >= 1")
    if "quality_ctx_source" in profile and profile["quality_ctx_source"] is not None:
        qcs = profile["quality_ctx_source"]
        if not isinstance(qcs, str) or qcs not in VALID_QUALITY_CTX_SOURCES:
            errs.append(
                f"{path}: invalid quality_ctx_source '{qcs}' (valid: {list(VALID_QUALITY_CTX_SOURCES)})"
            )
    if "ctx_tier" in profile and profile["ctx_tier"] is not None:
        ct = profile["ctx_tier"]
        if not isinstance(ct, str) or ct not in VALID_CTX_TIERS:
            errs.append(f"{path}: invalid ctx_tier '{ct}' (valid: {list(VALID_CTX_TIERS)})")
    if "headroom_tier" in profile and profile["headroom_tier"] is not None:
        ht = profile["headroom_tier"]
        if not isinstance(ht, str) or ht not in VALID_CERTIFIED_HEADROOM_TIERS:
            errs.append(
                f"{path}: invalid headroom_tier '{ht}' (valid certified tiers: {list(VALID_CERTIFIED_HEADROOM_TIERS)})"
            )

    # === Precompute Usability Tier for 3-State Swap Gate ===
    metrics = profile.get("metrics")
    ut_pre: dict[str, Any] | None = None
    if isinstance(metrics, dict) and category in VALID_CATEGORIES:
        ut_pre = classify_usability_tier(category, profile)
    is_experimental = ut_pre is not None and ut_pre["tier"] == "experimental"
    is_daily_rec = bool(
        profile.get("recommended") is True
        or profile.get("tier_recommended") is True
        or profile.get("role_tag") == "daily-best"
    )

    # === bench_env 4-State Swap & Telemetry Rules ===
    benv_present = "bench_env" in profile and profile["bench_env"] is not None
    if benv_present:
        benv = profile["bench_env"]
        if not isinstance(benv, dict):
            errs.append(f"{path}: bench_env must be a mapping")
        else:
            raw_sw = benv.get("swapouts_delta")
            raw_scope = benv.get("swap_scope")
            raw_phase = benv.get("swap_phase")
            if raw_sw is None:
                if spec_ver in ("1.1", "2.0", "3.0"):
                    errs.append(
                        f"{path}: v{spec_ver} bench_env.swapouts_delta cannot be missing or null "
                        "(State 3 legacy unstructured swap is only allowed on v1.0)"
                    )
                else:
                    has_v2_marker = (
                        (isinstance(metrics, dict) and (metrics.get("tg_by_task") is not None or metrics.get("ws_stage1_gib") is not None))
                        or str(benv.get("timing_source") or "").strip().lower() in ("m2m_bench_v2", "m2m_bench")
                        or str(benv.get("protocol_version") or "").strip().startswith(("2", "3"))
                        or benv.get("cold_cache_violations") is not None
                        or benv.get("prompt_token_tolerance_pct") is not None
                    )
                    if has_v2_marker:
                        errs.append(
                            f"{path}: v1.0 bench_env cannot omit/null swapouts_delta when v2 telemetry markers "
                            "are present (version-downgrade bypass forbidden)"
                        )
                    if raw_scope is not None:
                        errs.append(
                            f"{path}: bench_env.swap_scope cannot be set when swapouts_delta is missing/null"
                        )
                    if raw_phase is not None:
                        errs.append(
                            f"{path}: bench_env.swap_phase cannot be set when swapouts_delta is missing/null"
                        )
            elif not _is_nonneg_int_num(raw_sw):
                errs.append(
                    f"{path}: bench_env.swapouts_delta must be a finite non-negative integer (non-bool)"
                )
            else:
                sw_int = int(float(raw_sw))
                if sw_int == 0:
                    if raw_scope is not None:
                        errs.append(
                            f"{path}: bench_env.swap_scope must not be set when bench_env.swapouts_delta == 0"
                        )
                    if raw_phase is not None:
                        errs.append(
                            f"{path}: bench_env.swap_phase must not be set when bench_env.swapouts_delta == 0"
                        )
                else:
                    scope_str = raw_scope.strip() if isinstance(raw_scope, str) else ""
                    if not scope_str or not SWAP_SCOPE_RE.match(scope_str):
                        errs.append(
                            f"{path}: bench_env.swapouts_delta > 0 ({sw_int}) requires non-empty "
                            f"bench_env.swap_scope matching {SWAP_SCOPE_RE.pattern}"
                        )
                    if spec_ver in ("2.0", "3.0"):
                        errs.append(
                            f"{path}: v{spec_ver} certified profile requires bench_env.swapouts_delta == 0 (got {sw_int})"
                        )
                    if raw_phase is not None:
                        # State 1B: scoped one-time initialization swap (multi-stage image/video only, non-v2.0)
                        phase_str = raw_phase.strip() if isinstance(raw_phase, str) else ""
                        if phase_str not in VALID_SWAP_PHASES:
                            errs.append(
                                f"{path}: bench_env.swap_phase={raw_phase!r} must be one of {VALID_SWAP_PHASES}"
                            )
                        if category not in ("image", "video"):
                            errs.append(
                                f"{path}: bench_env.swap_phase='init_only' is only allowed for multi-stage "
                                f"image/video pipelines (got category='{category}')"
                            )
                        if scope_str and not INIT_SWAP_SCOPE_RE.match(scope_str):
                            errs.append(
                                f"{path}: bench_env.swap_phase='init_only' requires an init/stage-1 "
                                f"bench_env.swap_scope matching {INIT_SWAP_SCOPE_RE.pattern} (got '{scope_str}')"
                            )
                        if is_experimental:
                            errs.append(
                                f"{path}: experimental profile with swapouts_delta > 0 should use State 2 "
                                "scoped_experimental_swap (omit bench_env.swap_phase)"
                            )
                    else:
                        # State 2: scoped experimental swapouts (only allowed for non-recommended experimental non-v2.0)
                        if not is_experimental:
                            tier_lbl = ut_pre["tier"] if ut_pre is not None else "unknown"
                            errs.append(
                                f"{path}: bench_env.swapouts_delta > 0 ({sw_int}) is only allowed for experimental "
                                f"profiles (got usability_tier='{tier_lbl}')"
                            )
                        if is_daily_rec:
                            errs.append(
                                f"{path}: bench_env.swapouts_delta > 0 ({sw_int}) cannot be set on "
                                "recommended/tier_recommended/daily-best profiles"
                            )

            if "cold_cache_violations" in benv and benv["cold_cache_violations"] is not None:
                if not isinstance(benv["cold_cache_violations"], int) or isinstance(benv["cold_cache_violations"], bool) or benv["cold_cache_violations"] != 0:
                    errs.append(f"{path}: bench_env.cold_cache_violations must be 0")
            elif spec_ver in ("2.0", "3.0") and category in ("llm", "vlm"):
                errs.append(f"{path}: v{spec_ver} LLM/VLM bench_env must declare cold_cache_violations: 0")

            if "prompt_token_tolerance_pct" in benv and benv["prompt_token_tolerance_pct"] is not None:
                ptol = benv["prompt_token_tolerance_pct"]
                if not _is_num(ptol) or float(ptol) < 0.0:
                    errs.append(f"{path}: bench_env.prompt_token_tolerance_pct must be a number >= 0.0")
                elif spec_ver in ("2.0", "3.0") and float(ptol) > 2.0:
                    errs.append(f"{path}: v{spec_ver} bench_env.prompt_token_tolerance_pct ({ptol}) must be <= 2.0")

            if "evidence_sha256" in benv and benv["evidence_sha256"] is not None:
                esha = str(benv["evidence_sha256"]).strip()
                if not HEX_SHA256_RE.match(esha):
                    errs.append(f"{path}: bench_env.evidence_sha256 must be a 64-char hex SHA256 digest")
    else:
        if spec_ver in ("1.1", "2.0", "3.0"):
            errs.append(
                f"{path}: v{spec_ver} profile requires bench_env with valid swapouts_delta "
                "(missing/null bench_env is only allowed on legacy v1.0)"
            )
        elif isinstance(metrics, dict) and metrics.get("tg_by_task") is not None:
            errs.append(
                f"{path}: v1.0 profile cannot omit/null bench_env while declaring v2.0 metrics.tg_by_task "
                "(version-downgrade bypass forbidden)"
            )

    # === Metrics Validation ===
    if isinstance(metrics, dict):
        if category in ("llm", "vlm"):
            if not any(k.startswith("pp_") for k in metrics) or not any(k.startswith("tg_") for k in metrics):
                errs.append(f"{path}: LLM/VLM profile metrics must include at least one pp_* and one tg_* key")
            if spec_ver in ("1.1", "2.0", "3.0") and not _is_pos_num(metrics.get("tg_avg_tok_s")):
                errs.append(f"{path}: v{spec_ver} LLM/VLM metrics must include positive numeric 'tg_avg_tok_s'")
            if spec_ver in ("2.0", "3.0"):
                tbt = metrics.get("tg_by_task")
                if not isinstance(tbt, dict):
                    errs.append(f"{path}: v{spec_ver} LLM/VLM metrics.tg_by_task must be a mapping of 5 standard tasks")
                else:
                    missing_tasks = [t for t in REQUIRED_V2_LLM_TASKS if not _is_pos_num(tbt.get(t))]
                    if missing_tasks:
                        errs.append(
                            f"{path}: v{spec_ver} LLM/VLM metrics.tg_by_task missing positive tok/s for required task(s): {missing_tasks}"
                        )
                    elif spec_ver == "3.0" and _is_pos_num(metrics.get("tg_avg_tok_s")):
                        mean_tbt = sum(float(tbt[t]) for t in REQUIRED_V2_LLM_TASKS) / float(len(REQUIRED_V2_LLM_TASKS))
                        if abs(float(metrics["tg_avg_tok_s"]) - mean_tbt) > 0.15:
                            errs.append(
                                f"{path}: v3.0 LLM/VLM metrics.tg_avg_tok_s ({metrics['tg_avg_tok_s']}) disagrees with "
                                f"5-task tg_by_task mean ({mean_tbt:.2f})"
                            )
            elif "tg_by_task" in metrics and metrics["tg_by_task"] is not None:
                if not isinstance(metrics["tg_by_task"], dict) or not all(
                    _is_pos_num(v) for v in metrics["tg_by_task"].values()
                ):
                    errs.append(f"{path}: metrics.tg_by_task must map task names to positive numbers")
        elif category in ("image", "video"):
            if "gen_s" not in metrics and "total_s" not in metrics:
                errs.append(f"{path}: Image/Video profile metrics must include gen_s or total_s")
            if spec_ver in ("2.0", "3.0"):
                if profile.get("timing_mode") not in VALID_TIMING_MODES:
                    errs.append(
                        f"{path}: v{spec_ver} Image/Video profile must declare timing_mode in {list(VALID_TIMING_MODES)}"
                    )
                if not _is_pos_num(metrics.get("gen_s")):
                    errs.append(f"{path}: v{spec_ver} Image/Video metrics must include positive numeric 'gen_s'")
                if not _is_pos_num(metrics.get("cold_e2e_s")) or not _is_pos_num(metrics.get("warm_gen_s")):
                    errs.append(
                        f"{path}: v{spec_ver} Image/Video metrics must include positive numeric 'cold_e2e_s' and 'warm_gen_s'"
                    )
                elif _is_pos_num(metrics.get("gen_s")) and profile.get("timing_mode") in VALID_TIMING_MODES:
                    tm = profile["timing_mode"]
                    anchor_k = "warm_gen_s" if tm == "resident_warm" else "cold_e2e_s"
                    if abs(float(metrics["gen_s"]) - float(metrics[anchor_k])) > 0.05:
                        errs.append(
                            f"{path}: Image/Video metrics.gen_s ({metrics['gen_s']}) must match {anchor_k} ({metrics[anchor_k]}) for timing_mode='{tm}'"
                        )
            else:
                for mk in ("cold_e2e_s", "warm_gen_s"):
                    if mk in metrics and metrics[mk] is not None and not _is_pos_num(metrics[mk]):
                        errs.append(f"{path}: metrics.{mk} must be a positive number")

        for sp_k in ("speedup_vs_stock", "speedup_vs_controlled"):
            if sp_k in metrics and metrics[sp_k] is not None and not _is_pos_num(metrics[sp_k]):
                errs.append(f"{path}: metrics.{sp_k} must be a positive number")
    else:
        errs.append(f"{path}: metrics must be a mapping")

    # === Legacy v1.0 Single Baseline Validation ===
    if "baseline" in profile and profile["baseline"] is not None:
        base = profile["baseline"]
        if not isinstance(base, dict):
            errs.append(f"{path}: baseline must be a mapping")
        else:
            src = base.get("source")
            if not isinstance(src, str) or not src.strip():
                errs.append(f"{path}: baseline.source must be a non-empty string")
            if category in ("llm", "vlm"):
                if not _is_pos_num(base.get("tg_tok_s")):
                    errs.append(f"{path}: LLM/VLM baseline.tg_tok_s must be a positive number")
                for opt_k in ("pp_tok_s", "tg_64k_tok_s", "peak_wired_gb"):
                    if opt_k in base and base[opt_k] is not None and not _is_pos_num(base[opt_k]):
                        errs.append(f"{path}: baseline.{opt_k} must be a positive number")
                if "pp_context" in base and base["pp_context"] is not None:
                    if not isinstance(base["pp_context"], str) or not base["pp_context"].strip():
                        errs.append(f"{path}: baseline.pp_context must be a non-empty string")
            elif category in ("image", "video"):
                if not _is_pos_num(base.get("gen_s")):
                    errs.append(f"{path}: Image/Video baseline.gen_s must be a positive number")
                if "peak_wired_gb" in base and base["peak_wired_gb"] is not None and not _is_pos_num(base["peak_wired_gb"]):
                    errs.append(f"{path}: baseline.peak_wired_gb must be a positive number")
            if "primary_metric" in base and base["primary_metric"] is not None:
                pm = str(base["primary_metric"])
                if pm not in VALID_BASELINE_PRIMARY:
                    errs.append(f"{path}: baseline.primary_metric '{pm}' invalid (valid: {sorted(VALID_BASELINE_PRIMARY)})")

    # === v2 Dual Baselines & Same-Caliber Speedup Ratio Check (±0.03) ===
    if "baselines" in profile and profile["baselines"] is not None:
        baselines = profile["baselines"]
        if not isinstance(baselines, dict) or not baselines:
            errs.append(f"{path}: baselines must be a non-empty mapping with 'stock' and/or 'controlled'")
        else:
            unknown_bkeys = set(baselines.keys()) - {"stock", "controlled"}
            if unknown_bkeys:
                errs.append(f"{path}: unknown baselines key(s) {sorted(unknown_bkeys)} (allowed: ['controlled', 'stock'])")
            headline_perf = extract_headline_perf(category, profile)["value"] if isinstance(metrics, dict) else None
            prof_tm = profile.get("timing_mode")
            for bkind in ("stock", "controlled"):
                if bkind not in baselines or baselines[bkind] is None:
                    continue
                blk = baselines[bkind]
                if not isinstance(blk, dict):
                    errs.append(f"{path}: baselines.{bkind} must be a mapping")
                    continue
                bsrc = blk.get("source")
                if not isinstance(bsrc, str) or not bsrc.strip():
                    errs.append(f"{path}: baselines.{bkind}.source must be a non-empty string")
                if "peak_wired_gb" in blk and blk["peak_wired_gb"] is not None and not _is_pos_num(blk["peak_wired_gb"]):
                    errs.append(f"{path}: baselines.{bkind}.peak_wired_gb must be a positive number")

                sp_key = f"speedup_vs_{bkind}"
                decl_sp = metrics.get(sp_key) if isinstance(metrics, dict) else None

                if category in ("llm", "vlm"):
                    if spec_ver in ("1.1", "2.0", "3.0"):
                        base_tg = blk.get("tg_avg_tok_s")
                        if not _is_pos_num(base_tg):
                            errs.append(
                                f"{path}: baselines.{bkind}.tg_avg_tok_s must be a positive number for same-caliber v{spec_ver} comparison"
                            )
                    else:
                        base_tg = blk.get("tg_avg_tok_s") if "tg_avg_tok_s" in blk else blk.get("tg_tok_s")
                        if not _is_pos_num(base_tg):
                            errs.append(f"{path}: baselines.{bkind} must provide positive tg_avg_tok_s or tg_tok_s")
                    for opt_k in ("pp_4k_tok_s", "pp_tok_s", "tg_64k_tok_s"):
                        if opt_k in blk and blk[opt_k] is not None and not _is_pos_num(blk[opt_k]):
                            errs.append(f"{path}: baselines.{bkind}.{opt_k} must be a positive number")
                    if _is_pos_num(decl_sp) and _is_pos_num(base_tg) and headline_perf is not None and headline_perf > 0.0:
                        exp_ratio = float(headline_perf) / float(base_tg)
                        if abs(float(decl_sp) - exp_ratio) > 0.030001:
                            errs.append(
                                f"{path}: metrics.{sp_key}={decl_sp} disagrees with same-caliber ratio "
                                f"{headline_perf}/{base_tg}={exp_ratio:.3f} (tolerance ±0.03)"
                            )
                elif category in ("image", "video"):
                    base_gen = blk.get("gen_s")
                    if not _is_pos_num(base_gen):
                        errs.append(f"{path}: baselines.{bkind}.gen_s must be a positive number")
                    base_tm = blk.get("timing_mode")
                    if base_tm is not None and base_tm not in VALID_TIMING_MODES:
                        errs.append(
                            f"{path}: baselines.{bkind}.timing_mode '{base_tm}' invalid (valid: {list(VALID_TIMING_MODES)})"
                        )
                    if prof_tm in VALID_TIMING_MODES and base_tm != prof_tm:
                        errs.append(
                            f"{path}: baselines.{bkind}.timing_mode '{base_tm}' must match profile timing_mode '{prof_tm}'"
                        )
                    elif prof_tm is None and base_tm in VALID_TIMING_MODES:
                        errs.append(
                            f"{path}: profile timing_mode must be declared to match baselines.{bkind}.timing_mode '{base_tm}'"
                        )
                    if _is_pos_num(decl_sp) and _is_pos_num(base_gen) and headline_perf is not None and headline_perf > 0.0:
                        exp_ratio = float(base_gen) / float(headline_perf)
                        if abs(float(decl_sp) - exp_ratio) > 0.030001:
                            errs.append(
                                f"{path}: metrics.{sp_key}={decl_sp} disagrees with same-caliber ratio "
                                f"{base_gen}/{headline_perf}={exp_ratio:.3f} (tolerance ±0.03)"
                            )

    # === v2 Ablation Steps & Occam's Razor Validation ===
    if "ablation_steps" in profile and profile["ablation_steps"] is not None:
        steps = profile["ablation_steps"]
        if not isinstance(steps, list) or len(steps) < 2:
            errs.append(f"{path}: ablation_steps must be a list of at least 2 steps")
        else:
            valid_step_dicts: list[dict[str, Any]] = []
            for idx, st_item in enumerate(steps):
                if not isinstance(st_item, dict):
                    errs.append(f"{path}: ablation_steps[{idx}] must be a mapping")
                    continue
                valid_step_dicts.append(st_item)
                st_name = st_item.get("step")
                if not isinstance(st_name, str) or not st_name.strip():
                    errs.append(f"{path}: ablation_steps[{idx}].step must be a non-empty string")
                layer = st_item.get("layer")
                if not isinstance(layer, str) or layer not in VALID_ABLATION_LAYERS:
                    errs.append(
                        f"{path}: ablation_steps[{idx}].layer '{layer}' invalid (valid: {list(VALID_ABLATION_LAYERS)})"
                    )
                ps_key = st_item.get("public_stage_key")
                if not isinstance(ps_key, str) or ps_key not in PUBLIC_STAGE_KEYS:
                    errs.append(
                        f"{path}: ablation_steps[{idx}].public_stage_key '{ps_key}' invalid (must be one of 13 PUBLIC_STAGE_KEYS)"
                    )
                s_perf = _extract_step_perf(category, st_item, spec_ver)
                if s_perf is None:
                    req_m = "tg_avg_tok_s" if (category in ("llm", "vlm") and spec_ver in ("1.1", "2.0", "3.0")) else (
                        "tg_avg_tok_s/tg_peak_tok_s" if category in ("llm", "vlm") else "gen_s"
                    )
                    errs.append(f"{path}: ablation_steps[{idx}] missing positive {req_m}")
                if "peak_wired_gb" in st_item and st_item["peak_wired_gb"] is not None and not _is_pos_num(st_item["peak_wired_gb"]):
                    errs.append(f"{path}: ablation_steps[{idx}].peak_wired_gb must be a positive number")
                if "swapouts" in st_item and st_item["swapouts"] is not None:
                    if not _is_nonneg_int_num(st_item["swapouts"]):
                        errs.append(f"{path}: ablation_steps[{idx}].swapouts must be a finite non-negative integer or null")

            if len(valid_step_dicts) == len(steps) and len(valid_step_dicts) >= 2:
                for idx in range(1, len(valid_step_dicts)):
                    if not _step_has_net_positive_gain(category, valid_step_dicts[idx - 1], valid_step_dicts[idx], spec_ver):
                        errs.append(
                            f"{path}: ablation_steps[{idx}] ('{valid_step_dicts[idx].get('step')}') fails Occam's razor — "
                            "no net-positive gain in speed, wired memory, swapouts, or context over previous step"
                        )
                final_step = valid_step_dicts[-1]
                final_perf = _extract_step_perf(category, final_step, spec_ver)
                headline_perf = extract_headline_perf(category, profile)["value"] if isinstance(metrics, dict) else None
                if final_perf is not None and headline_perf is not None and abs(final_perf - headline_perf) > 0.05:
                    errs.append(
                        f"{path}: final ablation_steps[-1] metric ({final_perf}) must match profile headline metric ({headline_perf})"
                    )
                final_sw = final_step.get("swapouts")
                if _is_nonneg_int_num(final_sw):
                    sw_state = classify_swap_state(profile)
                    if sw_state["state"] in ("scoped_experimental_swap", "scoped_init_swap"):
                        if int(float(final_sw)) != sw_state["swapouts_delta"]:
                            errs.append(
                                f"{path}: final ablation_steps[-1].swapouts ({final_sw}) must match "
                                f"bench_env.swapouts_delta ({sw_state['swapouts_delta']})"
                            )
                    elif int(float(final_sw)) != 0:
                        errs.append(f"{path}: final ablation_steps[-1].swapouts must be 0")

    qc = profile.get("quality_check")
    if not isinstance(qc, dict) or not isinstance(qc.get("passed"), bool) or not qc.get("summary"):
        errs.append(f"{path}: quality_check must contain boolean 'passed' and non-empty 'summary'")

    recipe = profile.get("recipe")
    recipe_ctx_val: int | None = None
    if not isinstance(recipe, dict) or not any(k in recipe for k in ("omlx_recipe", "launch_cmd", "script", "flags", "patches")):
        errs.append(f"{path}: recipe must provide at least one of omlx_recipe, launch_cmd, script, flags, or patches")
    else:
        for str_k in ("omlx_recipe", "launch_cmd", "script"):
            if str_k in recipe and recipe[str_k] is not None and not isinstance(recipe[str_k], str):
                errs.append(f"{path}: recipe.{str_k} must be a string (use recipe.flags for mapping settings)")
        if isinstance(recipe.get("patches"), list):
            for idx, pt in enumerate(recipe["patches"]):
                if not isinstance(pt, dict):
                    errs.append(f"{path}: recipe.patches[{idx}] must be a mapping")
                    continue
                for req_k in ("path", "kind", "description"):
                    if not pt.get(req_k):
                        errs.append(f"{path}: recipe.patches[{idx}] missing '{req_k}'")
                if pt.get("kind") and pt["kind"] not in VALID_PATCH_KINDS:
                    errs.append(f"{path}: recipe.patches[{idx}] invalid kind '{pt['kind']}' (valid: {sorted(VALID_PATCH_KINDS)})")
                if "base_commit" in pt and pt["base_commit"] is not None:
                    bsha = str(pt["base_commit"]).strip()
                    if not re.match(r"^[0-9a-fA-F]{40}$", bsha):
                        errs.append(f"{path}: recipe.patches[{idx}].base_commit must be a 40-char hex git commit SHA")

        # Validate absence of duplicate or conflicting window / --max-memory flags
        try:
            recipe_ctx_val = extract_server_ctx_limit_from_recipe_or_cmd(
                str(recipe.get("launch_cmd") or ""),
                recipe,
                profile=profile,
            )
        except ValueError as exc:
            recipe_ctx_val = None
            errs.append(f"{path}: {exc}")
        try:
            extract_splash_max_memory_mib(str(recipe.get("launch_cmd") or ""), recipe)
        except ValueError as exc:
            errs.append(f"{path}: {exc}")

    # === v3.0 Exclusive Structural, Working-Set, Warm-Reuse, Preallocated & Fidelity Gates ===
    if spec_ver == "3.0":
        sw_st = classify_swap_state(profile)
        if sw_st["state"] != "zero_swap":
            errs.append(
                f"{path}: v3.0 profile requires zero_swap state (got '{sw_st['state']}')"
            )
        if isinstance(metrics, dict):
            if not _is_pos_num(metrics.get("effective_working_set_gib")):
                errs.append(f"{path}: v3.0 profile metrics must include positive numeric 'effective_working_set_gib'")
            if category in ("llm", "vlm"):
                if not _is_pos_num(metrics.get("ws_stage1_gib")):
                    errs.append(f"{path}: v3.0 LLM/VLM profile metrics must include positive numeric 'ws_stage1_gib'")
                mctx_decl = profile.get("max_zero_swap_ctx")
                mctx_ok = isinstance(mctx_decl, int) and not isinstance(mctx_decl, bool) and mctx_decl >= 16384
                if not mctx_ok:
                    errs.append(
                        f"{path}: v3.0 LLM/VLM profile requires declared max_zero_swap_ctx >= 16384 (got {mctx_decl!r})"
                    )
                metric_tiers = _extract_measured_metric_tiers(metrics)
                if mctx_ok:
                    stray_tiers = sorted(t for t in metric_tiers if t > int(mctx_decl))
                    if stray_tiers:
                        errs.append(
                            f"{path}: v3.0 profile contains stray context curve keys above max_zero_swap_ctx "
                            f"({mctx_decl}): {stray_tiers}"
                        )
                    req_tiers = sorted({4096, int(mctx_decl)} | {t for t in metric_tiers if 4096 <= t <= int(mctx_decl)})
                    for t in req_tiers:
                        tag = _ctx_metric_tag(t)
                        missing_k = [
                            mk
                            for mk in (f"pp_{tag}_tok_s", f"tg_{tag}_tok_s", f"ttft_{tag}_s", f"ws_{tag}_gib")
                            if not _is_pos_num(metrics.get(mk))
                        ]
                        if missing_k:
                            errs.append(
                                f"{path}: v3.0 tier {t} missing required positive metric(s): {missing_k}"
                            )
                        w_keys = (f"ttft_warm_{tag}_ms", f"warm_cached_tokens_{tag}", f"warm_prompt_tokens_{tag}")
                        present_w = [wk for wk in w_keys if metrics.get(wk) is not None]
                        if present_w:
                            if len(present_w) != 3:
                                errs.append(
                                    f"{path}: v3.0 tier {t} warm-reuse evidence incomplete (present={present_w}, need all 3: {list(w_keys)})"
                                )
                            else:
                                w_ms, w_c, w_p = metrics[w_keys[0]], metrics[w_keys[1]], metrics[w_keys[2]]
                                if not _is_pos_num(w_ms):
                                    errs.append(f"{path}: v3.0 metrics.{w_keys[0]} must be a positive number")
                                if not isinstance(w_c, int) or isinstance(w_c, bool) or w_c < 0:
                                    errs.append(f"{path}: v3.0 metrics.{w_keys[1]} must be a non-negative integer")
                                if not isinstance(w_p, int) or isinstance(w_p, bool) or w_p < 0:
                                    errs.append(f"{path}: v3.0 metrics.{w_keys[2]} must be a non-negative integer")
                                if (
                                    isinstance(w_c, int)
                                    and not isinstance(w_c, bool)
                                    and isinstance(w_p, int)
                                    and not isinstance(w_p, bool)
                                    and w_c > w_p
                                ):
                                    errs.append(
                                        f"{path}: v3.0 tier {t} warm_cached_tokens ({w_c}) cannot exceed warm_prompt_tokens ({w_p})"
                                    )

                ctx_info = compute_usable_context(profile, meta, resolved_qq)
                eff_usable = ctx_info["usable_ctx"]
                eff_cop = ctx_info["copilot_usable_ctx"]

                if eff_usable is None or eff_usable < 16384:
                    errs.append(
                        f"{path}: v3.0 LLM/VLM profile requires usable_ctx >= 16384 "
                        f"(computed={eff_usable}, limiting_wall={ctx_info['limiting_wall']})"
                    )
                else:
                    # Verify warm-reuse triples for any tier <= eff_usable in (30s, 60s]
                    for t in ctx_info["passed_interactive_tiers"]:
                        if t > eff_usable:
                            continue
                        tag = _ctx_metric_tag(t)
                        ttft_v = metrics.get(f"ttft_{tag}_s")
                        if _is_pos_num(ttft_v) and 30.0 < float(ttft_v) <= 60.0:
                            if not is_valid_v3_warm_reuse_evidence(
                                t,
                                metrics.get(f"ttft_warm_{tag}_ms"),
                                metrics.get(f"warm_cached_tokens_{tag}"),
                                metrics.get(f"warm_prompt_tokens_{tag}"),
                            ):
                                errs.append(
                                    f"{path}: v3.0 tier {t} relies on warm relaxation (ttft={ttft_v}s) without valid integer warm-reuse triple"
                                )

                decl_usable = profile.get("usable_ctx")
                if isinstance(decl_usable, int) and not isinstance(decl_usable, bool):
                    if eff_usable is None or decl_usable > eff_usable:
                        errs.append(
                            f"{path}: declared usable_ctx ({decl_usable}) exceeds computed v3.0 usable_ctx ({eff_usable})"
                        )
                    elif meta is not None and resolved_qq is not None and decl_usable != eff_usable:
                        errs.append(
                            f"{path}: declared usable_ctx ({decl_usable}) disagrees with computed v3.0 usable_ctx ({eff_usable})"
                        )
                decl_cop = profile.get("copilot_usable_ctx")
                if isinstance(decl_cop, int) and not isinstance(decl_cop, bool):
                    if eff_cop is None or decl_cop > eff_cop:
                        errs.append(
                            f"{path}: declared copilot_usable_ctx ({decl_cop}) exceeds computed v3.0 copilot_usable_ctx ({eff_cop})"
                        )

                if is_preallocated_or_capped_ctx_profile(profile):
                    if recipe_ctx_val is None:
                        errs.append(
                            f"{path}: v3.0 preallocated/capped engine profile must declare explicit context window flag in recipe"
                        )
                    elif mctx_ok and int(mctx_decl) > recipe_ctx_val:
                        errs.append(
                            f"{path}: v3.0 preallocated profile max_zero_swap_ctx ({mctx_decl}) cannot exceed recipe context limit ({recipe_ctx_val})"
                        )
                    elif eff_usable is not None and recipe_ctx_val is not None and eff_usable > recipe_ctx_val:
                        errs.append(
                            f"{path}: v3.0 preallocated profile usable_ctx ({eff_usable}) cannot exceed recipe context limit ({recipe_ctx_val})"
                        )

                is_constrained_16k = (
                    (eff_usable is not None and 16384 <= eff_usable < 32768)
                    or ctx_info.get("ctx_tier") == "L1_constrained_16k"
                    or profile.get("ctx_tier") == "L1_constrained_16k"
                )
                if is_constrained_16k:
                    if profile.get("tier_recommended") is not False:
                        errs.append(
                            f"{path}: v3.0 L1_constrained_16k profile (16384 <= usable_ctx < 32768) must set tier_recommended: false"
                        )
                    if profile.get("recommended") is not False:
                        errs.append(
                            f"{path}: v3.0 L1_constrained_16k profile (16384 <= usable_ctx < 32768) must set recommended: false"
                        )
            elif category in ("image", "video"):
                hr_media = classify_multitask_headroom(profile, category=category)
                if not hr_media["within_authorized_budget"]:
                    errs.append(
                        f"{path}: v3.0 {category} profile exceeds authorized memory budget "
                        f"({hr_media['headroom_tier']}: ws={hr_media['working_set_gib']} GiB > {hr_media['authorized_budget_gib']} GiB)"
                    )

        # Fidelity gate on v3.0 (enforced when meta/resolved_qq/_quant_quality available; unregistered lossy flags ALWAYS rejected)
        if meta is not None or resolved_qq is not None or isinstance(profile.get("_quant_quality"), dict):
            fid = evaluate_fidelity_from_resolved_qq(category, meta, profile, resolved_qq)
            if fid["fidelity_status"] != "passed":
                flag_note = (
                    f"; unregistered_lossy_flags={fid['unregistered_lossy_flags']}"
                    if fid.get("unregistered_lossy_flags")
                    else ""
                )
                errs.append(
                    f"{path}: v3.0 profile requires fidelity_status=='passed' (got '{fid['fidelity_status']}'{flag_note})"
                )
        else:
            unreg_flags = detect_unregistered_lossy_runtime_flags(category, profile, None)
            if unreg_flags:
                errs.append(
                    f"{path}: v3.0 profile contains unregistered lossy runtime flag(s) (fidelity_status='unmeasured'): {unreg_flags}"
                )

    if "usability_tier" in profile and profile["usability_tier"] is not None:
        ut_decl = str(profile["usability_tier"])
        if ut_decl not in VALID_USABILITY_TIERS:
            errs.append(f"{path}: invalid usability_tier '{ut_decl}' (valid: {list(VALID_USABILITY_TIERS)})")

    if isinstance(metrics, dict) and category in VALID_CATEGORIES:
        ut = classify_usability_tier(category, profile)
        if "usability_tier" in profile and profile["usability_tier"] is not None:
            if str(profile["usability_tier"]) != ut["tier"]:
                errs.append(
                    f"{path}: declared usability_tier '{profile['usability_tier']}' disagrees with metrics classification '{ut['tier']}' ({ut['reason']})"
                )
        if ut["tier"] == "unusable":
            errs.append(
                f"{path}: fails minimum usability gate (unusable: {ut['reason']}); do not admit unusable slow configs"
            )
        elif ut["tier"] == "experimental":
            if profile.get("recommended") is True:
                errs.append(f"{path}: experimental profile ({ut['reason']}) cannot set recommended=true")
            if profile.get("tier_recommended") is True:
                errs.append(f"{path}: experimental profile ({ut['reason']}) cannot set tier_recommended=true")
            if profile.get("role_tag") == "daily-best":
                errs.append(
                    f"{path}: experimental profile ({ut['reason']}) cannot use role_tag='daily-best' (use 'experimental' or 'low-ram')"
                )

    raw = str(profile).lower()
    for term in FORBIDDEN_INTERNAL_TERMS:
        if term in raw:
            errs.append(f"{path}: contains forbidden internal identifier '{term}'")
    return errs


def _profile_requires_sudo_flag(profile: dict[str, Any]) -> bool:
    if isinstance(profile.get("requires_sudo"), bool):
        return bool(profile["requires_sudo"])
    pid = str(profile.get("profile_id") or "").lower()
    if pid.endswith("-sudo"):
        return True
    recipe = profile.get("recipe")
    if isinstance(recipe, dict):
        cmd = str(recipe.get("launch_cmd") or "")
        if "sudo sysctl" in cmd:
            return True
    return False


_PYTHON_DASH_C_RE = re.compile(r"""\bpython3?(?:\.\d+)?\s+-c\s+(?:'[^']*'|"[^"]*")""")
_CLI_SERVER_CTX_FLAG_RE = re.compile(
    r"(?<!\S)(?:-c|--ctx-size|--max-context|--max-model-len|--context-length)(?:=|\s+)(\d+)\b"
)
_SPLASH_MAX_MEM_FLAG_RE = re.compile(r"(?<!\S)--max-memory(?:=|\s+)(\d+(?:\.\d+)?)([GgMm])\b")
_RECIPE_WINDOW_KEYS = (
    "max_context_window",
    "max_context",
    "max-context",
    "ctx_size",
    "ctx-size",
    "max_model_len",
    "context_length",
    "ctx",
)
_STANDARD_CTX_LADDER: tuple[int, ...] = (
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
)
_ANY_CTX_METRIC_RE = re.compile(
    r"^(?:pp|tg|ttft|ws|ttft_warm|warm_cached_tokens|warm_prompt_tokens)_(?:(\d+)k|(\d+)tok)(?:_(?:tok_s|s|gib|ms))?$"
)


def _ctx_metric_tag(ctx: int) -> str:
    return f"{ctx // 1024}k" if (ctx > 0 and ctx % 1024 == 0) else f"{ctx}tok"


def _decode_omlx_recipe_stdlib(recipe_str: str) -> dict[str, Any]:
    raw = str(recipe_str or "").strip()
    if not raw or not raw.startswith("omlx-recipe:1:"):
        return {}
    b64 = raw.split("omlx-recipe:1:", 1)[1].strip()
    if not b64:
        return {}
    padded = b64 + ("=" * (-len(b64) % 4))
    try:
        payload = zlib.decompress(base64.urlsafe_b64decode(padded))
        parsed = json.loads(payload.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception as exc:
        raise ValueError(f"invalid omlx_recipe payload: {exc}") from exc


def _parse_pos_int_window(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return int(val)
    if isinstance(val, str) and val.strip().isdigit() and int(val.strip()) > 0:
        return int(val.strip())
    return None


def extract_server_ctx_limit_from_recipe_or_cmd(
    launch_cmd: str = "",
    recipe: dict[str, Any] | None = None,
    *,
    profile: dict[str, Any] | None = None,
) -> int | None:
    """Extract explicit context window limit from CLI flags, recipe.flags, omlx_recipe, or pre-baked Wheel catalog."""
    rec = recipe if isinstance(recipe, dict) else (
        profile.get("recipe") if isinstance(profile, dict) and isinstance(profile.get("recipe"), dict) else {}
    )
    eff_cmd = str(launch_cmd or rec.get("launch_cmd") or "").strip()
    if eff_cmd:
        eff_cmd = re.sub(r"\s+#\s+.*$", "", eff_cmd).strip()
        stripped_cmd = _PYTHON_DASH_C_RE.sub(" python3_inline ", eff_cmd)
        cli_vals = [int(m.group(1)) for m in _CLI_SERVER_CTX_FLAG_RE.finditer(stripped_cmd) if int(m.group(1)) > 0]
        if len(cli_vals) > 1 and len(set(cli_vals)) > 1:
            raise ValueError(f"conflicting context window flags in launch_cmd: {cli_vals}")
        if len(cli_vals) > 1:
            raise ValueError(f"duplicate context window flags in launch_cmd: {cli_vals}")
    else:
        cli_vals = []

    flags = rec.get("flags") if isinstance(rec.get("flags"), dict) else {}
    flag_vals: list[int] = []
    for fk in _RECIPE_WINDOW_KEYS:
        if fk in flags and flags[fk] is not None:
            pv = _parse_pos_int_window(flags[fk])
            if pv is not None:
                flag_vals.append(pv)
    if len(set(flag_vals)) > 1:
        raise ValueError(f"conflicting context window keys in recipe.flags: {flag_vals}")
    flags_ctx = flag_vals[0] if flag_vals else None

    omlx_ctx: int | None = None
    raw_omlx = rec.get("omlx_recipe")
    if isinstance(raw_omlx, str) and raw_omlx.strip():
        dec = _decode_omlx_recipe_stdlib(raw_omlx)
        omlx_vals: list[int] = []
        for fk in _RECIPE_WINDOW_KEYS:
            if fk in dec and dec[fk] is not None:
                pv = _parse_pos_int_window(dec[fk])
                if pv is not None:
                    omlx_vals.append(pv)
        if len(set(omlx_vals)) > 1:
            raise ValueError(f"conflicting context window keys in recipe.omlx_recipe: {omlx_vals}")
        omlx_ctx = omlx_vals[0] if omlx_vals else None

    if flags_ctx is not None and omlx_ctx is not None and flags_ctx != omlx_ctx:
        raise ValueError(
            f"conflicting context window between recipe.flags ({flags_ctx}) and recipe.omlx_recipe ({omlx_ctx})"
        )

    if cli_vals:
        return cli_vals[0]
    if flags_ctx is not None:
        return flags_ctx
    if omlx_ctx is not None:
        return omlx_ctx

    if isinstance(profile, dict):
        cap = profile.get("recipe_ctx_cap")
        if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
            return int(cap)
    return None


def _splash_mem_token_to_mib(val_str: str, unit_str: str) -> int:
    val = float(val_str)
    unit = unit_str.upper()
    return int(round(val * (1000 ** 3) / (1024 ** 2))) if unit == "G" else int(round(val))


def extract_splash_max_memory_mib(
    launch_cmd: str = "",
    recipe: dict[str, Any] | None = None,
) -> int | None:
    """Extract Splash `--max-memory` normalized to MiB; raises ValueError on duplicate/conflicting flags."""
    rec = recipe if isinstance(recipe, dict) else {}
    eff_cmd = str(launch_cmd or rec.get("launch_cmd") or "").strip()
    if eff_cmd:
        eff_cmd = re.sub(r"\s+#\s+.*$", "", eff_cmd).strip()
        hits = [_splash_mem_token_to_mib(m.group(1), m.group(2)) for m in _SPLASH_MAX_MEM_FLAG_RE.finditer(eff_cmd)]
        if len(hits) > 1:
            raise ValueError(f"duplicate or conflicting --max-memory flags in launch_cmd: {hits}")
        if hits:
            return hits[0]
    flags = rec.get("flags") if isinstance(rec.get("flags"), dict) else {}
    raw_mm = flags.get("max_memory") if "max_memory" in flags else flags.get("max-memory")
    if raw_mm is not None:
        m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*([GgMm])?\s*$", str(raw_mm))
        if m:
            return _splash_mem_token_to_mib(m.group(1), m.group(2) or "M")
    return None


def is_preallocated_or_capped_ctx_profile(profile: dict[str, Any]) -> bool:
    """Return True for preallocated or hard memory-pool capped engines (`llama.cpp`, `vllm-mlx`, `Splash`)."""
    if not isinstance(profile, dict):
        return False
    eng_low = str(profile.get("engine") or "").lower()
    rec = profile.get("recipe") if isinstance(profile.get("recipe"), dict) else {}
    cmd_low = str(rec.get("launch_cmd") or rec.get("script") or "").lower().strip()
    if "splash" in eng_low or cmd_low.startswith("splash ") or " splash serve" in f" {cmd_low}":
        return True
    if "llama.cpp" in eng_low or "llama-server" in cmd_low or "llama-cli" in cmd_low:
        return True
    if "vllm-mlx" in eng_low or "vllm_mlx" in eng_low or "vllm-mlx" in cmd_low or "vllm_mlx" in cmd_low:
        return True
    return False


def is_thinking_default_model(
    meta: dict[str, Any] | None,
    profile: dict[str, Any],
    resolved_qq: dict[str, Any] | None = None,
) -> bool:
    """Determine whether `profile` runs with Chain-of-Thought thinking enabled by default."""
    if isinstance(profile, dict) and isinstance(profile.get("effective_thinking"), bool):
        return bool(profile["effective_thinking"])

    rec = profile.get("recipe") if isinstance(profile, dict) and isinstance(profile.get("recipe"), dict) else {}
    cmd_low = str(rec.get("launch_cmd") or "").lower()
    if (
        "--nothink" in cmd_low
        or "--no-think" in cmd_low
        or "--default-reasoning-effort none" in cmd_low
        or "--default-reasoning-effort=none" in cmd_low
        or "--reasoning-budget 0" in cmd_low
        or "--reasoning-budget=0" in cmd_low
    ):
        return False

    flags = rec.get("flags") if isinstance(rec.get("flags"), dict) else {}
    if isinstance(flags.get("enable_thinking"), bool):
        return bool(flags["enable_thinking"])

    raw_omlx = rec.get("omlx_recipe")
    if isinstance(raw_omlx, str) and raw_omlx.strip():
        try:
            dec = _decode_omlx_recipe_stdlib(raw_omlx)
        except ValueError:
            dec = {}
        if isinstance(dec.get("enable_thinking"), bool):
            return bool(dec["enable_thinking"])

    if isinstance(meta, dict) and isinstance(meta.get("default_thinking"), bool):
        return bool(meta["default_thinking"])

    eff_qq = resolved_qq
    if eff_qq is None and isinstance(profile, dict):
        eff_qq = (
            profile.get("public_resolved_quality")
            if profile.get("_catalog_qq_resolved") is True
            else profile.get("_quant_quality")
        )
    variant = eff_qq.get("variant") if isinstance(eff_qq, dict) and isinstance(eff_qq.get("variant"), dict) else eff_qq
    eval_sampling = str((variant or {}).get("eval_sampling") or "") if isinstance(variant, dict) else ""
    if eval_sampling and re.search(r"\bthink=(?:all|code)\b", eval_sampling, flags=re.IGNORECASE):
        return True
    return False


def is_valid_v3_warm_reuse_evidence(
    tier_ctx: int,
    ttft_warm_ms: Any,
    warm_cached_tokens: Any,
    warm_prompt_tokens: Any,
) -> bool:
    """Single authoritative integer predicate for v3.0 Turn-2 KV prefix warm-reuse evidence."""
    if not isinstance(tier_ctx, int) or isinstance(tier_ctx, bool) or tier_ctx <= 0:
        return False
    if not _is_pos_num(ttft_warm_ms):
        return False
    w_ms = float(ttft_warm_ms)
    if not (0.0 < w_ms <= 2000.0):
        return False
    if not isinstance(warm_prompt_tokens, int) or isinstance(warm_prompt_tokens, bool):
        return False
    if not isinstance(warm_cached_tokens, int) or isinstance(warm_cached_tokens, bool):
        return False
    if warm_prompt_tokens < 1:
        return False
    if 100 * warm_prompt_tokens < 85 * int(tier_ctx):
        return False
    if not (0 <= warm_cached_tokens <= warm_prompt_tokens):
        return False
    if 100 * warm_cached_tokens < 80 * warm_prompt_tokens:
        return False
    return True


def _extract_measured_metric_tiers(metrics: dict[str, Any]) -> set[int]:
    tiers: set[int] = set()
    for key, val in metrics.items():
        if val is None or isinstance(val, bool):
            continue
        m = _ANY_CTX_METRIC_RE.match(str(key))
        if not m:
            continue
        if m.group(1) is not None:
            tiers.add(int(m.group(1)) * 1024)
        elif m.group(2) is not None:
            tiers.add(int(m.group(2)))
    return tiers


def resolve_effective_working_set_gib(
    profile: dict[str, Any],
    ram_gb: int | None = None,
    *,
    target_ctx: int | None = None,
) -> float | None:
    """Compute dual-caliber cumulative working set in binary GiB (fail-closed on v3.0 missing tier metrics)."""
    if not isinstance(profile, dict):
        return None
    metrics = profile.get("metrics") if isinstance(profile.get("metrics"), dict) else {}
    benv = profile.get("bench_env") if isinstance(profile.get("bench_env"), dict) else {}
    spec_ver = str(profile.get("bench_spec_version") or "").strip()

    lab_ram = int(profile["ram_gb"]) if _is_pos_num(profile.get("ram_gb")) else 0
    if lab_ram <= 0 and ram_gb is not None and _is_pos_num(ram_gb):
        lab_ram = int(ram_gb)

    ws_parts: list[float] = []
    for fp_src in (metrics.get("peak_true_footprint_gib"), benv.get("peak_true_footprint_gib")):
        if _is_pos_num(fp_src):
            ws_parts.append(float(fp_src))

    net_delta = (
        metrics.get("net_delta_wired_gib")
        if _is_num(metrics.get("net_delta_wired_gib"))
        else benv.get("net_delta_wired_gib")
    )
    if _is_num(net_delta):
        ws_parts.append(max(0.0, float(net_delta)))
    else:
        idle_b = (
            metrics.get("idle_base_wired_bytes")
            if _is_nonneg_int_num(metrics.get("idle_base_wired_bytes"))
            else benv.get("idle_base_wired_bytes")
        )
        peak_b = (
            metrics.get("peak_wired_bytes")
            if _is_nonneg_int_num(metrics.get("peak_wired_bytes"))
            else benv.get("peak_wired_bytes")
        )
        idle_gb = (
            metrics.get("idle_base_wired_gb")
            if _is_num(metrics.get("idle_base_wired_gb"))
            else benv.get("idle_base_wired_gb")
        )
        peak_gb = metrics.get("peak_wired_gb") if _is_pos_num(metrics.get("peak_wired_gb")) else None
        if _is_nonneg_int_num(idle_b) and _is_nonneg_int_num(peak_b):
            ws_parts.append(max(0.0, (float(peak_b) - float(idle_b)) / (1024 ** 3)))
        elif _is_num(idle_gb) and peak_gb is not None:
            ws_parts.append(max(0.0, (float(peak_gb) - float(idle_gb)) * 1e9 / (1024 ** 3)))
        elif peak_gb is not None:
            os_base = interpolate_memory_budget_gib(OS_WIRED_BASE_GIB, lab_ram if lab_ram > 0 else 24)
            ws_parts.append(max(0.1, float(peak_gb) * 1e9 / (1024 ** 3) - os_base))

    for explicit_ws in (metrics.get("effective_working_set_gib"), profile.get("effective_working_set_gib")):
        if _is_pos_num(explicit_ws):
            ws_parts.append(float(explicit_ws))

    whole_ws = round(max(ws_parts), 4) if ws_parts else None

    if target_ctx is None:
        if spec_ver == "3.0" and whole_ws is None:
            return None
        return whole_ws

    if not isinstance(target_ctx, int) or isinstance(target_ctx, bool) or target_ctx <= 0:
        return None

    metric_tiers = _extract_measured_metric_tiers(metrics)
    if spec_ver == "3.0":
        if not _is_pos_num(metrics.get("ws_stage1_gib")):
            return None
        req_tiers = sorted({t for t in metric_tiers if 4096 <= t <= target_ctx} | {target_ctx})
        acc = [float(metrics["ws_stage1_gib"])]
        for t in req_tiers:
            ws_val = metrics.get(f"ws_{_ctx_metric_tag(t)}_gib")
            if not _is_pos_num(ws_val):
                return None
            acc.append(float(ws_val))
        return round(max(acc), 4)

    # Legacy 1.0 - 2.0 profiles
    le_vals: list[float] = []
    if _is_pos_num(metrics.get("ws_stage1_gib")):
        le_vals.append(float(metrics["ws_stage1_gib"]))
    tier_ws_le = [
        float(metrics[f"ws_{_ctx_metric_tag(t)}_gib"])
        for t in sorted(metric_tiers)
        if t <= target_ctx and _is_pos_num(metrics.get(f"ws_{_ctx_metric_tag(t)}_gib"))
    ]
    if tier_ws_le:
        return round(max(le_vals + tier_ws_le), 4)
    for t in sorted(t for t in metric_tiers if t > target_ctx):
        ws_gt = metrics.get(f"ws_{_ctx_metric_tag(t)}_gib")
        if _is_pos_num(ws_gt):
            return round(max(le_vals + [float(ws_gt)]), 4)
    return whole_ws


_LOSSLESS_KV_TOKENS = frozenset({"f16", "fp16", "bf16", "f32", "fp32", "none", "false"})


def _modifier_covers_kv_token(mod: dict[str, Any], token: str) -> bool:
    tok = re.sub(r"[^a-z0-9]+", "", token.lower())
    if not tok:
        return False
    blob = " ".join(
        str(mod.get(k) or "")
        for k in ("id", "kind", "kv_format", "match", "pattern", "summary")
    ).lower()
    norm_blob = re.sub(r"[^a-z0-9]+", "", blob)
    if tok in norm_blob:
        return True
    if tok in ("tq4", "turboquant4", "4", "4bit") and ("tq4" in norm_blob or "turboquant" in norm_blob):
        return True
    if tok in ("tq8", "turboquant8", "8", "8bit") and ("tq8" in norm_blob or "turboquant" in norm_blob):
        return True
    return False


def _modifier_covers_draft_quant(mod: dict[str, Any]) -> bool:
    blob = " ".join(
        str(mod.get(k) or "")
        for k in ("id", "kind", "match", "pattern", "summary")
    ).lower()
    return ("dflash" in blob or "draft" in blob) and any(x in blob for x in ("quant", "bit", "q4", "4bit", "q2", "q3", "q6"))


def detect_unregistered_lossy_runtime_flags(
    category: str,
    profile: dict[str, Any],
    resolved_qq: dict[str, Any] | None,
) -> list[str]:
    """Detect lossy KV cache or <8-bit draft quantization flags not covered by registered runtime_modifiers."""
    if not isinstance(profile, dict) or profile.get("_catalog_qq_resolved") is True:
        return []
    if str(category or profile.get("category") or "").strip().lower() not in ("llm", "vlm"):
        return []
    rec = profile.get("recipe")
    if not isinstance(rec, dict):
        return []

    eff_qq = resolved_qq if isinstance(resolved_qq, dict) else (
        profile.get("_quant_quality") if isinstance(profile.get("_quant_quality"), dict) else {}
    )
    mods = [m for m in (eff_qq.get("runtime_modifiers") or []) if isinstance(m, dict)]

    cmd = re.sub(r"\s+#\s+.*$", "", str(rec.get("launch_cmd") or "")).strip()
    flags = rec.get("flags") if isinstance(rec.get("flags"), dict) else {}
    try:
        omlx_dec = _decode_omlx_recipe_stdlib(str(rec.get("omlx_recipe") or ""))
    except ValueError:
        omlx_dec = {}

    unregistered: list[str] = []
    lossy_kv_tokens: list[tuple[str, str]] = []

    for m in re.finditer(r"(?<!\S)-(ctk|ctv)(?:=|\s+)([A-Za-z0-9_.-]+)", cmd):
        val = m.group(2).strip().lower()
        if val not in _LOSSLESS_KV_TOKENS:
            lossy_kv_tokens.append((f"-{m.group(1)} {val}", val))

    for fk in ("ctk", "ctv"):
        fval = flags.get(fk)
        if isinstance(fval, str) and fval.strip().lower() not in _LOSSLESS_KV_TOKENS:
            vlow = fval.strip().lower()
            lossy_kv_tokens.append((f"flags.{fk}={vlow}", vlow))

    for m in re.finditer(r"(?<!\S)--kv-format(?:=|\s+)([A-Za-z0-9_.-]+)", cmd):
        val = m.group(1).strip().lower()
        if val not in _LOSSLESS_KV_TOKENS:
            lossy_kv_tokens.append((f"--kv-format {val}", val))

    f_kv = flags.get("kv_format") if "kv_format" in flags else flags.get("kv-format")
    if isinstance(f_kv, str) and f_kv.strip().lower() not in _LOSSLESS_KV_TOKENS:
        vlow = f_kv.strip().lower()
        lossy_kv_tokens.append((f"flags.kv_format={vlow}", vlow))

    tq_flag = flags.get("turboquant_kv")
    if tq_flag not in (None, False, "", "false", "none"):
        tq_tok = str(tq_flag).strip().lower() if isinstance(tq_flag, str) else "tq4"
        lossy_kv_tokens.append((f"flags.turboquant_kv={tq_flag}", tq_tok))
    elif omlx_dec.get("turboquant_kv_enabled") is True:
        bits = omlx_dec.get("turboquant_kv_bits")
        tq_tok = f"tq{int(float(bits))}" if _is_pos_num(bits) else "turboquant"
        lossy_kv_tokens.append((f"omlx.turboquant_kv_enabled ({tq_tok})", tq_tok))

    seen_kv_toks: set[str] = set()
    for desc, tok in lossy_kv_tokens:
        if tok in seen_kv_toks:
            continue
        seen_kv_toks.add(tok)
        if not any(_modifier_covers_kv_token(mod, tok) for mod in mods):
            unregistered.append(f"unregistered lossy KV cache flag: {desc}")

    draft_bits_candidates: list[float] = []
    for dk in ("dflash_draft_quant_bits", "dflash_draft_quant_weight_bits"):
        if _is_pos_num(flags.get(dk)):
            draft_bits_candidates.append(float(flags[dk]))
        if _is_pos_num(omlx_dec.get(dk)):
            draft_bits_candidates.append(float(omlx_dec[dk]))
    if draft_bits_candidates and min(draft_bits_candidates) < 8.0:
        min_b = min(draft_bits_candidates)
        if not any(_modifier_covers_draft_quant(mod) for mod in mods):
            unregistered.append(f"unregistered lossy draft quantization: bits={min_b:g} < 8")

    return unregistered


def evaluate_fidelity_from_resolved_qq(
    category: str,
    meta: dict[str, Any] | None,
    profile: dict[str, Any],
    resolved_qq: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate tri-state fidelity admission, cross-base KLD exclusion, and composite fidelity factor."""
    cat = str(category or (profile or {}).get("category") or (meta or {}).get("category") or "llm").strip().lower()
    prof = profile if isinstance(profile, dict) else {}
    spec_ver = str(prof.get("bench_spec_version") or "").strip()
    prec_tier = infer_precision_tier(prof)
    base_aa = float(meta["aa_score"]) if isinstance(meta, dict) and _is_num(meta.get("aa_score")) else None

    eff_qq = resolved_qq
    if eff_qq is None:
        if prof.get("_catalog_qq_resolved") is True:
            eff_qq = prof.get("public_resolved_quality")
        elif isinstance(prof.get("_quant_quality"), dict):
            eff_qq = prof["_quant_quality"]

    variant: dict[str, Any] | None = None
    mods: list[dict[str, Any]] = []
    if isinstance(eff_qq, dict):
        if isinstance(eff_qq.get("variant"), dict):
            variant = eff_qq["variant"]
        elif any(
            k in eff_qq
            for k in (
                "recovery_pct",
                "retention_pct",
                "humaneval_retention_pct",
                "kld_4domain",
                "kld_wiki",
                "ssim",
                "lpips",
                "quality_eval_version",
            )
        ):
            variant = eff_qq
        if isinstance(eff_qq.get("runtime_modifiers"), list):
            mods = [m for m in eff_qq["runtime_modifiers"] if isinstance(m, dict)]

    unreg_flags = detect_unregistered_lossy_runtime_flags(cat, prof, eff_qq) if spec_ver == "3.0" else []

    var_failed = variant is not None and variant.get("passed") is False
    mod_failed = any(m.get("passed") is False for m in mods)
    if var_failed or mod_failed:
        fidelity_status = "failed"
    elif spec_ver == "3.0":
        if (
            variant is not None
            and variant.get("passed") is True
            and all(m.get("passed") is True for m in mods)
            and not unreg_flags
        ):
            fidelity_status = "passed"
        else:
            fidelity_status = "unmeasured"
    else:
        if variant is not None:
            fidelity_status = "passed" if variant.get("passed") is True else "unmeasured"
        else:
            fidelity_status = "legacy_unmapped"

    delta_d_mod = sum(
        max(0.0, float(m["logit_kld_delta"] if _is_num(m.get("logit_kld_delta")) else m["kld_delta"]))
        for m in mods
        if _is_num(m.get("logit_kld_delta")) or _is_num(m.get("kld_delta"))
    )

    qsuite_4dim_pct: float | None = None
    coding_agent_abs_pct: float | None = None
    kld_comparable = False
    kld_total: float | None = None
    kld_for_tiebreak: float | None = None
    fidelity_factor = 0.0
    fidelity_source = "unmeasured"

    if cat in ("image", "video"):
        media_grades: list[int] = []
        media_eval_failed = False
        for entry in ([variant] if variant is not None else []) + mods:
            if not isinstance(entry, dict):
                continue
            has_media_m = _is_num(entry.get("ssim")) or _is_num(entry.get("lpips"))
            if has_media_m:
                ev = evaluate_v21_fidelity(entry, category=cat)
                if not ev["passed"]:
                    media_eval_failed = True
                elif ev["grade"] is not None:
                    media_grades.append(int(ev["grade"]))
            elif isinstance(entry.get("fidelity_grade"), int) and entry["fidelity_grade"] in VALID_FIDELITY_GRADES:
                media_grades.append(int(entry["fidelity_grade"]))
        if media_eval_failed:
            fidelity_status = "failed"
        if fidelity_status == "failed":
            fidelity_factor = 0.0
            fidelity_source = "failed"
        elif media_grades:
            worst_g = max(media_grades)
            fidelity_factor = MEDIA_FIDELITY_GRADE_FACTORS[worst_g]
            fidelity_source = "v21_media_fidelity"
        elif spec_ver == "3.0" and fidelity_status != "passed":
            fidelity_factor = 0.0
            fidelity_source = "unmeasured"
        else:
            fidelity_factor = 1.00 if prec_tier == "lossless" else 0.95
            fidelity_source = "media_precision_prior"
    else:
        if variant is not None:
            dim_vals = [
                variant.get(k)
                for k in ("lcb_pass_pct", "bfcl_pass_pct", "reason_pass_pct", "ifeval_pass_pct")
            ]
            if all(_is_num(v) for v in dim_vals):
                qsuite_4dim_pct = round(sum(float(v) for v in dim_vals) / 4.0, 2)
            elif _is_num(variant.get("abs_score_pct")):
                qsuite_4dim_pct = round(float(variant["abs_score_pct"]), 2)
            if _is_num(variant.get("lcb_pass_pct")) and _is_num(variant.get("bfcl_pass_pct")):
                coding_agent_abs_pct = round(
                    0.5 * float(variant["lcb_pass_pct"]) + 0.5 * float(variant["bfcl_pass_pct"]),
                    2,
                )

        is_cross_base = bool(
            variant is not None
            and (
                variant.get("fine_tune_derivative") is True
                or variant.get("kld_cross_base") is True
                or str(variant.get("ref_kind") or "").strip() in ("official_api", "none_absolute_only")
            )
        )
        if is_cross_base:
            d_base = 0.0
            kld_comparable = False
            kld_total = round(delta_d_mod, 6) if delta_d_mod > 0.0 else None
            kld_for_tiebreak = None
        else:
            raw_kld = None
            if variant is not None:
                for kk in ("kld_4domain", "kld_wiki", "kld"):
                    if _is_num(variant.get(kk)):
                        raw_kld = float(variant[kk])
                        break
            if raw_kld is not None:
                d_base = max(0.0, raw_kld)
                kld_comparable = True
                kld_total = round(d_base + delta_d_mod, 6)
                kld_for_tiebreak = kld_total
            else:
                d_base = 0.0
                kld_comparable = False
                kld_total = round(delta_d_mod, 6) if delta_d_mod > 0.0 else None
                kld_for_tiebreak = None

        mod_decay = math.exp(-0.50 * delta_d_mod)
        prior_val = PRECISION_TIER_PRIORS.get(prec_tier, 0.95)

        if fidelity_status == "failed":
            fidelity_factor = 0.0
            fidelity_source = "failed"
        elif spec_ver == "3.0" and fidelity_status != "passed":
            fidelity_factor = 0.0
            fidelity_source = "unmeasured"
        elif variant is not None and variant.get("passed") is True:
            is_v21 = str(variant.get("quality_eval_version") or "").strip() == "2.1"
            has_v21_rec = _is_num(variant.get("recovery_pct"))
            if is_v21 and has_v21_rec:
                r_mean = float(variant["recovery_pct"])
                if _is_num(variant.get("min_dim_recovery_pct")):
                    r_min = float(variant["min_dim_recovery_pct"])
                else:
                    dim_recs = [
                        float(variant[dk])
                        for dk in ("lcb_recovery_pct", "bfcl_recovery_pct", "reason_recovery_pct", "ifeval_recovery_pct")
                        if _is_num(variant.get(dk))
                    ]
                    r_min = min(dim_recs) if dim_recs else r_mean
                f_task = (0.70 * r_mean + 0.30 * r_min) / 100.0
                f_cap = 0.93 if (variant.get("fine_tune_derivative") is True) else 1.00
                f_kld = math.exp(-0.50 * d_base)
                raw_f = min(f_task, f_kld, f_cap) * mod_decay
                fidelity_factor = round(max(0.0, min(1.0, raw_f)), 6)
                fidelity_source = "v21_measured"
            else:
                ret_vals: list[float] = []
                if _is_num(variant.get("retention_pct")):
                    ret_vals.append(float(variant["retention_pct"]))
                else:
                    for rk in ("humaneval_retention_pct", "gsm8k_retention_pct"):
                        if _is_num(variant.get(rk)):
                            ret_vals.append(float(variant[rk]))
                if ret_vals:
                    ret_mean = (sum(ret_vals) / len(ret_vals)) / 100.0
                    base_f = min(ret_mean, prior_val)
                    if not is_cross_base and _is_num(variant.get("kld_wiki")):
                        base_f *= math.exp(-0.50 * max(0.0, float(variant["kld_wiki"])))
                    elif not is_cross_base and _is_num(variant.get("kld_4domain")):
                        base_f *= math.exp(-0.50 * max(0.0, float(variant["kld_4domain"])))
                    fidelity_factor = round(max(0.0, min(1.0, base_f * mod_decay)), 6)
                    fidelity_source = "v20_retention_prior_bounded"
                else:
                    base_f = prior_val
                    if not is_cross_base and d_base > 0.0:
                        base_f = min(base_f, math.exp(-0.50 * d_base))
                    fidelity_factor = round(max(0.0, min(1.0, base_f * mod_decay)), 6)
                    fidelity_source = "precision_tier_prior"
        elif fidelity_status == "unmeasured":
            fidelity_factor = 0.0
            fidelity_source = "unmeasured"
        else:
            # legacy_unmapped 1.0 - 2.0 profiles
            fidelity_factor = round(max(0.0, min(1.0, prior_val * mod_decay)), 6)
            fidelity_source = "precision_tier_prior"

    fidelity_adjusted_aa = round(base_aa * fidelity_factor, 2) if base_aa is not None else None
    return {
        "fidelity_status": fidelity_status,
        "fidelity_source": fidelity_source,
        "fidelity_factor": fidelity_factor,
        "kld_total": kld_total,
        "kld_comparable": kld_comparable,
        "kld_for_tiebreak": kld_for_tiebreak,
        "base_aa_score": base_aa,
        "qsuite_4dim_pct": qsuite_4dim_pct,
        "coding_agent_abs_pct": coding_agent_abs_pct,
        "fidelity_adjusted_aa": fidelity_adjusted_aa,
        "unregistered_lossy_flags": unreg_flags,
    }


def classify_multitask_headroom(
    profile: dict[str, Any],
    ram_gb: int | None = None,
    category: str = "llm",
    *,
    target_ctx: int | None = None,
) -> dict[str, Any]:
    """Classify working-set headroom strictly forward from `requires_sudo` (zero-sudo never borrows sudo budget)."""
    prof = profile if isinstance(profile, dict) else {}
    eff_ram = int(ram_gb) if (ram_gb is not None and _is_pos_num(ram_gb)) else (
        int(prof["ram_gb"]) if _is_pos_num(prof.get("ram_gb")) else 24
    )
    req_sudo = _profile_requires_sudo_flag(prof)
    spec_ver = str(prof.get("bench_spec_version") or "").strip()

    copilot_cap = interpolate_memory_budget_gib(COPILOT_MAX_WORKING_SET_GIB, eff_ram)
    zero_sudo_cap = interpolate_memory_budget_gib(DEDICATED_ZERO_SUDO_MAX_WORKING_SET_GIB, eff_ram)
    sudo_cap = interpolate_memory_budget_gib(DEDICATED_SUDO_MAX_WORKING_SET_GIB, eff_ram)
    os_total_res = interpolate_memory_budget_gib(OS_TOTAL_RESERVE_GIB, eff_ram)
    auth_budget_gib = sudo_cap if req_sudo else zero_sudo_cap

    eff_target_ctx = target_ctx if str(category or "llm").strip().lower() in ("llm", "vlm") else None
    ws_gib = resolve_effective_working_set_gib(prof, eff_ram, target_ctx=eff_target_ctx)

    if ws_gib is None:
        if spec_ver == "3.0":
            tier = "over_sudo_budget" if req_sudo else "over_zero_sudo_budget"
            copilot_ok = False
            within_auth = False
        else:
            tier = "dedicated_server" if req_sudo else "copilot"
            copilot_ok = not req_sudo
            within_auth = True
        net_user_app = None
    else:
        net_user_app = round(float(eff_ram) - os_total_res - float(ws_gib), 4)
        if not req_sudo:
            if ws_gib <= copilot_cap + 1e-9:
                tier = "copilot"
                copilot_ok = True
                within_auth = True
            elif ws_gib <= zero_sudo_cap + 1e-9:
                tier = "solo_desktop"
                copilot_ok = False
                within_auth = True
            else:
                tier = "over_zero_sudo_budget"
                copilot_ok = False
                within_auth = False
        else:
            copilot_ok = False
            if ws_gib <= sudo_cap + 1e-9:
                tier = "dedicated_server"
                within_auth = True
            else:
                tier = "over_sudo_budget"
                within_auth = False

    return {
        "headroom_tier": tier,
        "copilot_eligible": copilot_ok,
        "within_authorized_budget": within_auth,
        "working_set_gib": ws_gib,
        "copilot_budget_gib": copilot_cap,
        "authorized_budget_gib": auth_budget_gib,
        "dedicated_zero_sudo_budget_gib": zero_sudo_cap,
        "dedicated_sudo_budget_gib": sudo_cap,
        "net_user_app_gib": net_user_app,
        "requires_sudo": req_sudo,
        "ram_gb": eff_ram,
    }


def _is_uniform_4bit_kv_recipe(profile: dict[str, Any]) -> bool:
    rec = profile.get("recipe") if isinstance(profile.get("recipe"), dict) else {}
    cmd = re.sub(r"\s+#\s+.*$", "", str(rec.get("launch_cmd") or "")).lower()
    flags = rec.get("flags") if isinstance(rec.get("flags"), dict) else {}
    try:
        omlx_dec = _decode_omlx_recipe_stdlib(str(rec.get("omlx_recipe") or ""))
    except ValueError:
        omlx_dec = {}

    ctk_m = re.search(r"(?<!\S)-ctk(?:=|\s+)([a-z0-9_.-]+)", cmd)
    ctv_m = re.search(r"(?<!\S)-ctv(?:=|\s+)([a-z0-9_.-]+)", cmd)
    ctk = ctk_m.group(1) if ctk_m else str(flags.get("ctk") or "").strip().lower()
    ctv = ctv_m.group(1) if ctv_m else str(flags.get("ctv") or "").strip().lower()
    if ctk or ctv:
        is_k4 = any(tok in ctk for tok in ("q4", "iq4", "fp4", "int4", "4bit"))
        v_lossless_or_8 = (not ctv) or (ctv in _LOSSLESS_KV_TOKENS) or any(tok in ctv for tok in ("q8", "int8", "fp8", "8bit"))
        if is_k4 and not v_lossless_or_8:
            return True

    kv_m = re.search(r"(?<!\S)--kv-format(?:=|\s+)([a-z0-9_.-]+)", cmd)
    kv_fmt = kv_m.group(1) if kv_m else str(flags.get("kv_format") or flags.get("kv-format") or "").strip().lower()
    if kv_fmt and any(tok in kv_fmt for tok in ("nvfp4", "fp4", "q4", "int4", "tq4", "4bit")):
        return True

    tq_flag = str(flags.get("turboquant_kv") or "").strip().lower()
    if tq_flag in ("tq4", "4", "4bit"):
        return True
    if omlx_dec.get("turboquant_kv_enabled") is True and _is_pos_num(omlx_dec.get("turboquant_kv_bits")):
        if float(omlx_dec["turboquant_kv_bits"]) <= 4.5:
            return True
    return False


def _classify_ctx_tier(ctx: int | None) -> str:
    if ctx is None or ctx < 16384:
        return "L1_legacy_constrained"
    if ctx < 32768:
        return "L1_constrained_16k"
    if ctx < 65536:
        return "L2_office_agent_32k"
    if ctx < 262144:
        return "L3_deep_prod_64k_128k"
    return "L4_workstation_256k_plus"


def compute_recommended_max_input_tokens(ctx: int | None, *, is_thinking: bool) -> int | None:
    """Compute safe max input token budget dynamically for the active `ctx` window."""
    if not isinstance(ctx, int) or isinstance(ctx, bool) or ctx <= 0:
        return None
    if is_thinking:
        reserve = min(ctx // 2, max(6144, min(16384, ctx // 4)))
    else:
        reserve = min(ctx // 2, max(4096, min(12288, ctx // 5)))
    return max(1, int(ctx - reserve))


def compute_usable_context(
    profile: dict[str, Any],
    meta: dict[str, Any] | None = None,
    resolved_qq: dict[str, Any] | None = None,
    *,
    ram_gb: int | None = None,
) -> dict[str, Any]:
    """Derive `usable_ctx` and `copilot_usable_ctx` strictly from the contiguous measured interactive tier set."""
    prof = profile if isinstance(profile, dict) else {}
    cat = str(prof.get("category") or (meta or {}).get("category") or "llm").strip().lower()
    if cat in ("image", "video"):
        return {
            "max_zero_swap_ctx": None,
            "recipe_ctx_cap": None,
            "measured_tiers": [],
            "passed_interactive_tiers": [],
            "interactive_ctx": None,
            "quality_ctx_cap": None,
            "quality_ctx_source": None,
            "usable_ctx": None,
            "copilot_usable_ctx": None,
            "ctx_tier": None,
            "limiting_wall": None,
            "recommended_max_input_tokens": None,
        }

    spec_ver = str(prof.get("bench_spec_version") or "").strip()
    norm_ver = _normalize_spec_version(prof)
    eff_ram = int(ram_gb) if (ram_gb is not None and _is_pos_num(ram_gb)) else (
        int(prof["ram_gb"]) if _is_pos_num(prof.get("ram_gb")) else 24
    )
    req_sudo = _profile_requires_sudo_flag(prof)
    metrics = prof.get("metrics") if isinstance(prof.get("metrics"), dict) else {}
    rec = prof.get("recipe") if isinstance(prof.get("recipe"), dict) else {}

    eff_qq = resolved_qq
    if eff_qq is None:
        if prof.get("_catalog_qq_resolved") is True:
            eff_qq = prof.get("public_resolved_quality")
        elif isinstance(prof.get("_quant_quality"), dict):
            eff_qq = prof["_quant_quality"]

    is_thinking = is_thinking_default_model(meta, prof, eff_qq)
    tg_floor = 22.0 if is_thinking else 15.0

    try:
        recipe_ctx_cap = extract_server_ctx_limit_from_recipe_or_cmd(
            str(rec.get("launch_cmd") or ""),
            rec,
            profile=prof,
        )
    except ValueError:
        recipe_ctx_cap = None

    max_ctx = extract_max_context_tokens(prof)
    metric_tiers = _extract_measured_metric_tiers(metrics)

    measured_set: set[int] = set()
    if max_ctx is not None and max_ctx >= 4096:
        measured_set.add(4096)
        measured_set.add(int(max_ctx))
        for t in _STANDARD_CTX_LADDER:
            if t <= max_ctx and t in metric_tiers:
                measured_set.add(t)
        for t in metric_tiers:
            if 4096 <= t <= max_ctx:
                measured_set.add(t)
        if (
            spec_ver != "3.0"
            and norm_ver in ("1.0", "1.1")
            and recipe_ctx_cap is not None
            and 4096 <= recipe_ctx_cap < max_ctx
        ):
            measured_set.add(int(recipe_ctx_cap))
    measured_tiers = sorted(measured_set)

    def _v3_tier_passes(c: int) -> bool:
        tag = _ctx_metric_tag(c)
        pp_v = metrics.get(f"pp_{tag}_tok_s")
        tg_v = metrics.get(f"tg_{tag}_tok_s")
        ttft_v = metrics.get(f"ttft_{tag}_s")
        ws_v = metrics.get(f"ws_{tag}_gib")
        if not (_is_pos_num(pp_v) and _is_pos_num(tg_v) and _is_pos_num(ttft_v) and _is_pos_num(ws_v)):
            return False
        hr_c = classify_multitask_headroom(prof, eff_ram, cat, target_ctx=c)
        if hr_c["working_set_gib"] is None or not hr_c["within_authorized_budget"]:
            return False
        if float(tg_v) < tg_floor:
            return False
        ttft_f = float(ttft_v)
        if ttft_f <= 30.0:
            return True
        if ttft_f <= 60.0:
            return is_valid_v3_warm_reuse_evidence(
                c,
                metrics.get(f"ttft_warm_{tag}_ms"),
                metrics.get(f"warm_cached_tokens_{tag}"),
                metrics.get(f"warm_prompt_tokens_{tag}"),
            )
        return False

    def _legacy_tier_passes(c: int) -> bool:
        tag = _ctx_metric_tag(c)
        ttft_v = metrics.get(f"ttft_{tag}_s")
        if _is_pos_num(ttft_v):
            ttft_f = float(ttft_v)
            if ttft_f <= 30.0:
                ttft_ok = True
            elif ttft_f <= 60.0:
                if norm_ver == "2.0":
                    w_tier = metrics.get(f"ttft_warm_{tag}_ms")
                    w_global = metrics.get("ttft_warm_reuse_ms")
                    w_ms = w_tier if _is_pos_num(w_tier) else w_global
                    ttft_ok = bool(_is_pos_num(w_ms) and float(w_ms) <= 2000.0)
                else:
                    ttft_ok = True
            else:
                ttft_ok = False
        else:
            pp_est: float | None = None
            for pp_k in (f"pp_{tag}_tok_s", "pp_4k_tok_s", "pp_1k_tok_s", "pp_tok_s"):
                if _is_pos_num(metrics.get(pp_k)):
                    pp_est = float(metrics[pp_k])
                    break
            if pp_est is None:
                for mk, mv in metrics.items():
                    if str(mk).startswith("pp_") and _is_pos_num(mv):
                        pp_est = float(mv)
                        break
            ttft_ok = bool(pp_est is not None and pp_est > 0.0 and (float(c) / pp_est) <= 60.0)
        if not ttft_ok:
            return False

        tg_v = metrics.get(f"tg_{tag}_tok_s")
        if _is_pos_num(tg_v) and float(tg_v) < tg_floor:
            return False
        return True

    passed_interactive_tiers: list[int] = []
    if spec_ver == "3.0":
        sw_ok = classify_swap_state(prof)["state"] == "zero_swap"
        if sw_ok and max_ctx is not None and max_ctx >= 16384 and _v3_tier_passes(4096):
            for c in measured_tiers:
                if c < 16384:
                    continue
                if _v3_tier_passes(c):
                    passed_interactive_tiers.append(c)
                else:
                    break
    else:
        for c in measured_tiers:
            if _legacy_tier_passes(c):
                passed_interactive_tiers.append(c)
            else:
                break

    interactive_ctx = max(passed_interactive_tiers) if passed_interactive_tiers else None

    # 5-state quality_ctx_cap & quality_ctx_source
    lcq = meta.get("long_ctx_quality") if isinstance(meta, dict) and isinstance(meta.get("long_ctx_quality"), dict) else {}
    model_cap: int | None = None
    model_src = "unverified_native_cap"
    if _parse_pos_int_window(lcq.get("verified_max_ctx")) is not None:
        model_cap = _parse_pos_int_window(lcq.get("verified_max_ctx"))
        model_src = "verified"
    elif _parse_pos_int_window(lcq.get("policy_max_ctx")) is not None:
        model_cap = _parse_pos_int_window(lcq.get("policy_max_ctx"))
        model_src = "provisional_model_policy_cap"
    elif isinstance(meta, dict) and _parse_pos_int_window(meta.get("native_max_ctx")) is not None:
        model_cap = _parse_pos_int_window(meta.get("native_max_ctx"))
        model_src = "unverified_native_cap"

    mods = [m for m in ((eff_qq or {}).get("runtime_modifiers") or []) if isinstance(m, dict)] if isinstance(eff_qq, dict) else []
    kv_candidates: list[tuple[int, str]] = []
    for mod in mods:
        v_cap = _parse_pos_int_window(mod.get("verified_max_ctx"))
        p_cap = _parse_pos_int_window(mod.get("policy_max_ctx"))
        if v_cap is not None:
            kv_candidates.append((v_cap, "verified"))
        elif p_cap is not None:
            kv_candidates.append((p_cap, "provisional_model_policy_cap"))
        elif _is_num(mod.get("ifeval_16k_delta_pp")) and float(mod["ifeval_16k_delta_pp"]) <= -8.0:
            kv_candidates.append((32768, "provisional_kv_degradation_cap"))
        elif mod.get("is_uniform_4bit_kv") is True:
            kv_candidates.append((65536, "provisional_4bit_kv_cap"))

    if not kv_candidates and _is_uniform_4bit_kv_recipe(prof):
        kv_candidates.append((65536, "provisional_4bit_kv_cap"))

    # Source honesty priority on equal caps: provisional/unverified beats verified
    _SRC_TIE_PRIORITY = {
        "provisional_kv_degradation_cap": 0,
        "provisional_4bit_kv_cap": 1,
        "provisional_model_policy_cap": 2,
        "unverified_native_cap": 3,
        "verified": 4,
    }
    cap_candidates: list[tuple[int, str]] = []
    if model_cap is not None:
        cap_candidates.append((model_cap, model_src))
    cap_candidates.extend(kv_candidates)

    if cap_candidates:
        cap_candidates.sort(key=lambda item: (item[0], _SRC_TIE_PRIORITY.get(item[1], 3)))
        quality_ctx_cap, quality_ctx_source = cap_candidates[0]
    else:
        quality_ctx_cap = None
        quality_ctx_source = "unverified_native_cap"

    eff_caps = [x for x in (quality_ctx_cap, recipe_ctx_cap) if isinstance(x, int) and x > 0]
    eff_cap = min(eff_caps) if eff_caps else None

    usable_ctx = max((c for c in passed_interactive_tiers if eff_cap is None or c <= eff_cap), default=None)

    limiting_wall: str | None = None
    if usable_ctx is None:
        limiting_wall = "interactive_wall" if (max_ctx is not None and max_ctx >= 4096) else "physical_wall"
    elif interactive_ctx is not None and usable_ctx < interactive_ctx:
        if recipe_ctx_cap is not None and recipe_ctx_cap <= (quality_ctx_cap if quality_ctx_cap is not None else recipe_ctx_cap):
            limiting_wall = "recipe_cap"
        else:
            limiting_wall = "quality_cap"
    elif max_ctx is not None and interactive_ctx is not None and interactive_ctx < max_ctx:
        limiting_wall = "interactive_wall"
    else:
        limiting_wall = "physical_wall"

    copilot_cap = interpolate_memory_budget_gib(COPILOT_MAX_WORKING_SET_GIB, eff_ram)
    if req_sudo or usable_ctx is None:
        copilot_usable_ctx = None
    else:
        copilot_usable_ctx = max(
            (
                c
                for c in passed_interactive_tiers
                if c <= usable_ctx
                and (ws_c := resolve_effective_working_set_gib(prof, eff_ram, target_ctx=c)) is not None
                and ws_c <= copilot_cap + 1e-9
            ),
            default=None,
        )

    ctx_tier = _classify_ctx_tier(usable_ctx)
    rec_input = compute_recommended_max_input_tokens(usable_ctx, is_thinking=is_thinking)

    return {
        "max_zero_swap_ctx": max_ctx,
        "recipe_ctx_cap": recipe_ctx_cap,
        "measured_tiers": measured_tiers,
        "passed_interactive_tiers": passed_interactive_tiers,
        "interactive_ctx": interactive_ctx,
        "quality_ctx_cap": quality_ctx_cap,
        "quality_ctx_source": quality_ctx_source,
        "usable_ctx": usable_ctx,
        "copilot_usable_ctx": copilot_usable_ctx,
        "ctx_tier": ctx_tier,
        "limiting_wall": limiting_wall,
        "recommended_max_input_tokens": rec_input,
    }


def resolve_effective_execution_plan(
    category: str,
    meta: dict[str, Any] | None,
    profile: dict[str, Any],
    *,
    ram_gb: int | None = None,
    requested_usage_mode: str = "copilot",
    target_headroom_tier: str | None = None,
    force_target_ctx: int | None = None,
    allow_manual_fallback_ctx: bool = False,
    resolved_qq: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Determine final execution context window FIRST, then evaluate memory headroom & eligibility at that window."""
    prof = profile if isinstance(profile, dict) else {}
    cat = str(category or prof.get("category") or (meta or {}).get("category") or "llm").strip().lower()
    req_mode = str(requested_usage_mode or "copilot").strip().lower()
    if req_mode not in ("copilot", "dedicated"):
        raise ValueError(f"invalid requested_usage_mode '{requested_usage_mode}' (expected 'copilot' or 'dedicated')")
    if target_headroom_tier is not None and target_headroom_tier not in ("copilot", "solo_desktop", "dedicated_server"):
        raise ValueError(f"invalid target_headroom_tier '{target_headroom_tier}'")

    eff_ram = int(ram_gb) if (ram_gb is not None and _is_pos_num(ram_gb)) else (
        int(prof["ram_gb"]) if _is_pos_num(prof.get("ram_gb")) else 24
    )
    req_sudo = _profile_requires_sudo_flag(prof)

    if cat in ("image", "video"):
        if force_target_ctx is not None:
            raise ValueError(f"force_target_ctx is not supported for {cat} profiles")
        hr = classify_multitask_headroom(prof, eff_ram, cat)
        ht = hr["headroom_tier"]
        if req_mode == "copilot":
            if target_headroom_tier == "solo_desktop":
                fallback = ht == "solo_desktop"
                eligible = bool((not req_sudo) and ht in ("copilot", "solo_desktop") and hr["within_authorized_budget"])
                mem_budget = hr["dedicated_zero_sudo_budget_gib"] if fallback else hr["copilot_budget_gib"]
            else:
                fallback = ht == "solo_desktop"
                eligible = bool((not req_sudo) and ht == "copilot" and hr["within_authorized_budget"])
                mem_budget = hr["copilot_budget_gib"]
        else:
            fallback = False
            eligible = bool(hr["within_authorized_budget"] and not (eff_ram <= 24 and req_sudo))
            mem_budget = hr["authorized_budget_gib"]

        return {
            "requested_usage_mode": req_mode,
            "effective_headroom_tier": ht,
            "effective_ctx": None,
            "scored_effective_ctx": None,
            "deploy_target_ctx": None,
            "usable_ctx": None,
            "copilot_usable_ctx": None,
            "memory_budget_gib": mem_budget,
            "within_authorized_budget": hr["within_authorized_budget"],
            "ws_at_effective_ctx_gib": hr["working_set_gib"],
            "net_user_app_gib": hr["net_user_app_gib"],
            "fallback_from_copilot": fallback,
            "unusable_ctx_fallback": False,
            "eligible_for_requested_mode": eligible,
            "recommended_max_input_tokens": None,
        }

    ctx_info = compute_usable_context(prof, meta, resolved_qq, ram_gb=eff_ram)
    usable_ctx = ctx_info["usable_ctx"]
    copilot_usable_ctx = ctx_info["copilot_usable_ctx"]
    passed_tiers = ctx_info["passed_interactive_tiers"]
    recipe_ctx_cap = ctx_info["recipe_ctx_cap"]
    max_ctx = ctx_info["max_zero_swap_ctx"]

    if force_target_ctx is not None:
        if (
            not isinstance(force_target_ctx, int)
            or isinstance(force_target_ctx, bool)
            or force_target_ctx <= 0
            or usable_ctx is None
            or force_target_ctx > usable_ctx
            or force_target_ctx not in passed_tiers
        ):
            raise ValueError(
                f"invalid force_target_ctx={force_target_ctx!r}: must belong to passed_interactive_tiers={passed_tiers} "
                f"and be <= usable_ctx={usable_ctx}"
            )

    if req_mode == "copilot" and target_headroom_tier != "solo_desktop" and not req_sudo:
        scored_ctx = force_target_ctx if force_target_ctx is not None else (
            copilot_usable_ctx if copilot_usable_ctx is not None else usable_ctx
        )
        hr = classify_multitask_headroom(prof, eff_ram, cat, target_ctx=scored_ctx)
        ht = hr["headroom_tier"]
        if scored_ctx is not None and ht == "copilot" and hr["within_authorized_budget"]:
            fallback = False
            eligible = True
        else:
            fallback = ht == "solo_desktop"
            eligible = False
        mem_budget = hr["copilot_budget_gib"]
    elif req_mode == "copilot" and target_headroom_tier == "solo_desktop":
        scored_ctx = force_target_ctx if force_target_ctx is not None else usable_ctx
        hr = classify_multitask_headroom(prof, eff_ram, cat, target_ctx=scored_ctx)
        ht = hr["headroom_tier"]
        fallback = ht == "solo_desktop"
        eligible = bool(
            scored_ctx is not None
            and (not req_sudo)
            and ht in ("copilot", "solo_desktop")
            and hr["within_authorized_budget"]
        )
        mem_budget = hr["dedicated_zero_sudo_budget_gib"] if fallback else hr["copilot_budget_gib"]
    elif req_mode == "copilot" and req_sudo:
        scored_ctx = force_target_ctx if force_target_ctx is not None else usable_ctx
        hr = classify_multitask_headroom(prof, eff_ram, cat, target_ctx=scored_ctx)
        ht = hr["headroom_tier"]
        fallback = False
        eligible = False
        mem_budget = hr["copilot_budget_gib"]
    else:
        # dedicated mode
        scored_ctx = force_target_ctx if force_target_ctx is not None else usable_ctx
        hr = classify_multitask_headroom(prof, eff_ram, cat, target_ctx=scored_ctx)
        ht = hr["headroom_tier"]
        fallback = False
        eligible = bool(
            scored_ctx is not None
            and hr["within_authorized_budget"]
            and not (eff_ram <= 24 and req_sudo)
        )
        mem_budget = hr["authorized_budget_gib"]

    if scored_ctx is not None:
        deploy_target_ctx: int | None = scored_ctx
        unusable_ctx_fallback = False
    elif allow_manual_fallback_ctx:
        fb_cands = [x for x in (recipe_ctx_cap, max_ctx, 4096) if isinstance(x, int) and x > 0]
        deploy_target_ctx = min(fb_cands) if fb_cands else 4096
        unusable_ctx_fallback = True
    else:
        deploy_target_ctx = None
        unusable_ctx_fallback = True

    is_thinking = is_thinking_default_model(meta, prof, resolved_qq)
    rec_input = compute_recommended_max_input_tokens(scored_ctx, is_thinking=is_thinking)

    return {
        "requested_usage_mode": req_mode,
        "effective_headroom_tier": ht,
        "effective_ctx": scored_ctx,
        "scored_effective_ctx": scored_ctx,
        "deploy_target_ctx": deploy_target_ctx,
        "usable_ctx": usable_ctx,
        "copilot_usable_ctx": copilot_usable_ctx,
        "memory_budget_gib": mem_budget,
        "within_authorized_budget": hr["within_authorized_budget"],
        "ws_at_effective_ctx_gib": hr["working_set_gib"],
        "net_user_app_gib": hr["net_user_app_gib"],
        "fallback_from_copilot": fallback,
        "unusable_ctx_fallback": unusable_ctx_fallback,
        "eligible_for_requested_mode": eligible,
        "recommended_max_input_tokens": rec_input,
    }


def validate_ocp_gates(
    profile: dict[str, Any],
    category: str,
    path: Path,
    *,
    peer_profiles: list[dict[str, Any]] | None = None,
    roofline_info: dict[str, Any] | None = None,
    enforce_on_v1: bool = False,
    meta: dict[str, Any] | None = None,
    resolved_qq: dict[str, Any] | None = None,
) -> list[str]:
    """Validate M2M-OCP Gate 3 (Roofline squeeze / bottleneck_audit) and Gate 4 (daily-best recommendation sanity)."""
    errs: list[str] = []
    if not isinstance(profile, dict):
        return [f"{path}: profile must be a mapping"]

    if str(profile.get("status") or "active") == "superseded":
        return []

    spec_ver = _normalize_spec_version(profile)
    enforce_full = (spec_ver in ("1.1", "2.0", "3.0")) or bool(enforce_on_v1)
    is_daily_primary = (profile.get("tier_recommended") is True) or (profile.get("role_tag") == "daily-best")

    # Gate 4 (always safe across all 245 v1.0 profiles + v1.1/v2.0/v3.0): zero-sudo and smooth/usable floor on daily-best.
    if is_daily_primary:
        if _profile_requires_sudo_flag(profile):
            errs.append(
                f"{path}: M2M-OCP Gate 4 violation — tier_recommended/daily-best profile cannot require sudo (requires_sudo must be false)"
            )
        ut = classify_usability_tier(category, profile)
        if ut["tier"] not in ("smooth", "usable"):
            errs.append(
                f"{path}: M2M-OCP Gate 4 violation — tier_recommended/daily-best profile must be 'smooth' or 'usable' (got '{ut['tier']}')"
            )

    if not enforce_full:
        return errs

    # Gate 3: Roofline primary_pct < 60.0% requires non-empty bottleneck_audit.
    rf = roofline_info
    if rf is None:
        from .roofline import compute_profile_roofline

        rf = compute_profile_roofline(category, meta or {}, profile)
    primary_pct = rf.get("primary_pct") if isinstance(rf, dict) else None
    if _is_num(primary_pct) and float(primary_pct) < 60.0 and not _has_valid_bottleneck_audit(profile):
        errs.append(
            f"{path}: M2M-OCP Gate 3 violation — Roofline primary_pct={float(primary_pct):.1f}% < 60.0% requires non-empty 'bottleneck_audit'"
        )

    # Gate 4: v3.0 copilot-budgeted >=32K & measured fidelity gate vs legacy v1.1/v2.0 rules.
    if is_daily_primary:
        ram_gb = int(profile.get("ram_gb") or 0) if _is_num(profile.get("ram_gb")) else 0
        if spec_ver == "3.0":
            if category in ("llm", "vlm"):
                ctx_info = compute_usable_context(profile, meta, resolved_qq, ram_gb=ram_gb or None)
                u_ctx = ctx_info["usable_ctx"]
                c_ctx = ctx_info["copilot_usable_ctx"]
                if u_ctx is None or u_ctx < 32768:
                    errs.append(
                        f"{path}: M2M-OCP Gate 4 violation — v3.0 LLM/VLM tier_recommended/daily-best requires "
                        f"usable_ctx >= 32768 (got {u_ctx})"
                    )
                if c_ctx is None:
                    errs.append(
                        f"{path}: M2M-OCP Gate 4 violation — v3.0 LLM/VLM tier_recommended/daily-best requires "
                        "non-null copilot_usable_ctx within copilot working-set budget"
                    )
                rec = profile.get("recipe") if isinstance(profile.get("recipe"), dict) else {}
                try:
                    recipe_ctx = extract_server_ctx_limit_from_recipe_or_cmd(
                        str(rec.get("launch_cmd") or ""),
                        rec,
                        profile=profile,
                    )
                except ValueError:
                    recipe_ctx = None
                if not is_preallocated_or_capped_ctx_profile(profile):
                    if recipe_ctx is not None and c_ctx is not None and recipe_ctx > c_ctx:
                        errs.append(
                            f"{path}: M2M-OCP Gate 4 violation — v3.0 dynamic daily-best recipe context ({recipe_ctx}) "
                            f"exceeds copilot_usable_ctx ({c_ctx})"
                        )
                else:
                    max_ctx = extract_max_context_tokens(profile)
                    bound_cands = [x for x in (recipe_ctx, max_ctx) if isinstance(x, int) and x > 0]
                    bound_ctx = min(bound_cands) if bound_cands else None
                    if bound_ctx is not None:
                        hr_b = classify_multitask_headroom(profile, ram_gb or None, category, target_ctx=bound_ctx)
                        if hr_b["working_set_gib"] is None or hr_b["working_set_gib"] > hr_b["copilot_budget_gib"] + 1e-9:
                            errs.append(
                                f"{path}: M2M-OCP Gate 4 violation — v3.0 preallocated daily-best working set at "
                                f"ctx={bound_ctx} ({hr_b['working_set_gib']} GiB) exceeds copilot cap "
                                f"({hr_b['copilot_budget_gib']} GiB)"
                            )

            # v3.0 replaces `<3-bit` name rule with measured `fidelity_status == "passed"`
            if meta is not None or resolved_qq is not None or isinstance(profile.get("_quant_quality"), dict):
                fid = evaluate_fidelity_from_resolved_qq(category, meta, profile, resolved_qq)
                if fid["fidelity_status"] != "passed":
                    errs.append(
                        f"{path}: M2M-OCP Gate 4 violation — v3.0 tier_recommended/daily-best requires "
                        f"fidelity_status=='passed' (got '{fid['fidelity_status']}')"
                    )
            else:
                unreg_flags = detect_unregistered_lossy_runtime_flags(category, profile, None)
                if unreg_flags:
                    errs.append(
                        f"{path}: M2M-OCP Gate 4 violation — v3.0 tier_recommended/daily-best has unregistered "
                        f"lossy runtime flag(s): {unreg_flags}"
                    )
            return errs

        if category in ("llm", "vlm"):
            min_ctx = 16384 if ram_gb >= 24 else 8192
            max_ctx = extract_max_context_tokens(profile)
            if max_ctx is None or max_ctx < min_ctx:
                errs.append(
                    f"{path}: M2M-OCP Gate 4 violation — LLM/VLM tier_recommended/daily-best on {ram_gb}GB Mac "
                    f"requires zero-swap context >= {min_ctx} tokens (got {max_ctx})"
                )

        my_tier = infer_precision_tier(profile)
        my_rank = PRECISION_TIER_BADGES[my_tier]["rank"]
        if my_rank < PRECISION_TIER_BADGES["3bit"]["rank"] and peer_profiles:
            my_chip = normalize_chip_family(str(profile.get("chip") or ""))
            my_pid = profile.get("profile_id")
            min_4bit_rank = PRECISION_TIER_BADGES["4bit"]["rank"]
            for peer in peer_profiles:
                if not isinstance(peer, dict) or peer is profile:
                    continue
                if my_pid and peer.get("profile_id") == my_pid:
                    continue
                if str(peer.get("status") or "active") == "superseded":
                    continue
                peer_chip = normalize_chip_family(str(peer.get("chip") or ""))
                peer_ram = int(peer.get("ram_gb") or 0) if _is_num(peer.get("ram_gb")) else 0
                if peer_chip != my_chip or peer_ram != ram_gb:
                    continue
                if _profile_requires_sudo_flag(peer):
                    continue
                peer_tier = infer_precision_tier(peer)
                if PRECISION_TIER_BADGES[peer_tier]["rank"] < min_4bit_rank:
                    continue
                if classify_usability_tier(category, peer)["tier"] == "smooth":
                    errs.append(
                        f"{path}: M2M-OCP Gate 4 violation — {my_tier} (<3-bit) cannot claim tier_recommended/daily-best "
                        f"when active zero-sudo >=4-bit peer '{peer.get('profile_id')}' ({peer_tier}) is already smooth on {my_chip} {ram_gb}GB"
                    )
                    break

    return errs


def validate_machine_ledger(
    ledger: dict[str, Any],
    path: Path,
    known_model_slugs: set[str] | None = None,
) -> list[str]:
    """Validate `machines/<chip>-<ram>g.yaml` bare-metal calibration & 100% tri-state model accounting schema."""
    errs: list[str] = []
    if not isinstance(ledger, dict):
        return [f"{path}: root must be a YAML mapping"]

    for req_k in ("machine_id", "chip", "ram_gb", "calibration", "models"):
        if req_k not in ledger or ledger[req_k] in (None, ""):
            errs.append(f"{path}: missing required key '{req_k}'")

    mid = str(ledger.get("machine_id") or "")
    if mid:
        if not SLUG_RE.match(mid):
            errs.append(f"{path}: invalid machine_id '{mid}'")
        if path.suffix in (".yaml", ".yml") and path.stem != mid:
            errs.append(f"{path}: machine_id '{mid}' must match filename stem '{path.stem}'")

    chip = str(ledger.get("chip") or "")
    if chip and not normalize_chip_family(chip):
        errs.append(f"{path}: chip '{chip}' does not match any canonical Apple Silicon chip family")

    ram_gb = ledger.get("ram_gb")
    if not isinstance(ram_gb, int) or isinstance(ram_gb, bool) or ram_gb < 8:
        errs.append(f"{path}: ram_gb must be an int >= 8")

    if "gpu_cores" in ledger and ledger["gpu_cores"] is not None:
        gc = ledger["gpu_cores"]
        if not isinstance(gc, int) or isinstance(gc, bool) or not (1 <= gc <= 512):
            errs.append(f"{path}: gpu_cores must be an integer between 1 and 512")

    chassis_val: str | None = None
    if "chassis" in ledger:
        ch = ledger["chassis"]
        if not isinstance(ch, str) or ch not in VALID_CHASSIS_FAMILIES:
            errs.append(f"{path}: chassis '{ch}' invalid (valid: {list(VALID_CHASSIS_FAMILIES)})")
        else:
            chassis_val = ch

    if "mac_slug" in ledger:
        ms = ledger["mac_slug"]
        if not isinstance(ms, str) or not SLUG_RE.match(ms):
            errs.append(f"{path}: mac_slug '{ms}' must be a valid slug")
        elif chassis_val is not None:
            exp_prefix = CHASSIS_SLUG_PREFIXES[chassis_val]
            if not ms.startswith(exp_prefix):
                errs.append(
                    f"{path}: mac_slug '{ms}' must start with '{exp_prefix}' for chassis '{chassis_val}'"
                )

    if "hw_model" in ledger and ledger["hw_model"] is not None:
        hwm = ledger["hw_model"]
        if not isinstance(hwm, str) or not HW_MODEL_RE.match(hwm.strip()):
            errs.append(
                f"{path}: hw_model '{hwm}' must match Apple hardware model identifier (e.g. 'Mac16,10', 'Mac14,13')"
            )

    if "macos_version" in ledger and ledger["macos_version"] is not None:
        mv = str(ledger["macos_version"]).strip()
        if not MIN_MACOS_RE.match(mv):
            errs.append(f"{path}: macos_version '{mv}' must match MAJOR.MINOR[.PATCH]")

    for date_k in ("calibrated_date", "certified_date"):
        if date_k in ledger and ledger[date_k] is not None:
            dv = str(ledger[date_k]).strip()
            if not DATE_RE.match(dv):
                errs.append(f"{path}: {date_k} '{dv}' must be YYYY-MM-DD")

    # Step 0 Calibration Block
    cal = ledger.get("calibration")
    if cal is not None:
        if not isinstance(cal, dict):
            errs.append(f"{path}: calibration must be a mapping")
        else:
            bw = cal.get("dram_bw_gbs") if "dram_bw_gbs" in cal else cal.get("measured_dram_bw_gbs")
            if not _is_pos_num(bw):
                errs.append(f"{path}: calibration.dram_bw_gbs must be a positive number")
            tflops_keys = [k for k in ("fp16_tflops", "bf16_tflops", "peak_tflops") if k in cal and cal[k] is not None]
            if not tflops_keys:
                errs.append(f"{path}: calibration must include positive fp16_tflops, bf16_tflops, or peak_tflops")
            else:
                for tk in tflops_keys:
                    if not _is_pos_num(cal[tk]):
                        errs.append(f"{path}: calibration.{tk} must be a positive number")
            for opt_num_k in (
                "nvme_read_gbs",
                "nvme_seq_read_gbs",
                "zero_sudo_wired_limit_mb",
                "sudo_wired_limit_mb",
                "metal_working_set_mb",
                "stock_working_set_mb",
            ):
                if opt_num_k in cal and cal[opt_num_k] is not None and not _is_pos_num(cal[opt_num_k]):
                    errs.append(f"{path}: calibration.{opt_num_k} must be a positive number")
            for ws_k in ("working_set_mb", "wired_limits_mb"):
                if ws_k in cal and cal[ws_k] is not None:
                    ws = cal[ws_k]
                    if not isinstance(ws, dict) or not ws:
                        errs.append(f"{path}: calibration.{ws_k} must be a non-empty mapping")
                    else:
                        for sub_k, sub_v in ws.items():
                            if sub_v is not None and not _is_pos_num(sub_v):
                                errs.append(f"{path}: calibration.{ws_k}.{sub_k} must be a positive number")

    # Step 1 Tri-State Model Accounting (`admitted` / `measured_rejected` / `physically_infeasible`)
    models_blk = ledger.get("models")
    accounted_slugs: set[str] = set()
    if models_blk is not None:
        if not isinstance(models_blk, dict) or not models_blk:
            errs.append(f"{path}: models must be a non-empty mapping")
        else:
            is_grouped = any(k in VALID_MACHINE_MODEL_STATES for k in models_blk.keys())
            if is_grouped:
                bad_groups = set(models_blk.keys()) - set(VALID_MACHINE_MODEL_STATES)
                if bad_groups:
                    errs.append(
                        f"{path}: invalid state group(s) {sorted(bad_groups)} in models (valid: {list(VALID_MACHINE_MODEL_STATES)})"
                    )
                for state in VALID_MACHINE_MODEL_STATES:
                    grp = models_blk.get(state)
                    if grp is None:
                        continue
                    if isinstance(grp, dict):
                        for mslug, detail in grp.items():
                            if not isinstance(mslug, str) or not SLUG_RE.match(mslug):
                                errs.append(f"{path}: invalid model slug '{mslug}' under models.{state}")
                                continue
                            if mslug in accounted_slugs:
                                errs.append(f"{path}: duplicate model slug '{mslug}' across multiple states in models")
                            accounted_slugs.add(mslug)
                            if state == "admitted":
                                if isinstance(detail, dict):
                                    profs = detail.get("profiles")
                                    if not isinstance(profs, list) or not profs or not all(isinstance(x, str) and x.strip() for x in profs):
                                        errs.append(f"{path}: models.admitted['{mslug}'].profiles must be a non-empty list of profile_ids")
                                elif isinstance(detail, list):
                                    if not detail or not all(isinstance(x, str) and x.strip() for x in detail):
                                        errs.append(f"{path}: models.admitted['{mslug}'] must be a non-empty list of profile_ids")
                                else:
                                    errs.append(f"{path}: models.admitted['{mslug}'] must be a mapping or list of profile_ids")
                            else:
                                if isinstance(detail, dict):
                                    rsn = detail.get("reason")
                                    if not isinstance(rsn, str) or not rsn.strip():
                                        errs.append(f"{path}: models.{state}['{mslug}'].reason must be a non-empty string")
                                elif not isinstance(detail, str) or not detail.strip():
                                    errs.append(f"{path}: models.{state}['{mslug}'] must provide a non-empty reason")
                    elif isinstance(grp, list):
                        for item in grp:
                            mslug = item.get("slug") if isinstance(item, dict) else item
                            if not isinstance(mslug, str) or not SLUG_RE.match(mslug):
                                errs.append(f"{path}: invalid model entry '{item}' under models.{state}")
                                continue
                            if mslug in accounted_slugs:
                                errs.append(f"{path}: duplicate model slug '{mslug}' across multiple states in models")
                            accounted_slugs.add(mslug)
                            if isinstance(item, dict) and state != "admitted":
                                rsn = item.get("reason")
                                if not isinstance(rsn, str) or not rsn.strip():
                                    errs.append(f"{path}: models.{state} entry '{mslug}' requires non-empty reason")
                    else:
                        errs.append(f"{path}: models.{state} must be a mapping or list")
            else:
                for mslug, entry in models_blk.items():
                    if not isinstance(mslug, str) or not SLUG_RE.match(mslug):
                        errs.append(f"{path}: invalid model slug '{mslug}' in models")
                        continue
                    accounted_slugs.add(mslug)
                    if not isinstance(entry, dict):
                        errs.append(f"{path}: models['{mslug}'] must be a mapping")
                        continue
                    st = entry.get("state") if "state" in entry else entry.get("status")
                    if not isinstance(st, str) or st not in VALID_MACHINE_MODEL_STATES:
                        errs.append(
                            f"{path}: models['{mslug}'].state '{st}' invalid (valid: {list(VALID_MACHINE_MODEL_STATES)})"
                        )
                        continue
                    if st == "admitted":
                        profs = entry.get("profiles")
                        if not isinstance(profs, list) or not profs or not all(isinstance(x, str) and x.strip() for x in profs):
                            errs.append(f"{path}: models['{mslug}'].profiles must be a non-empty list of admitted profile_ids")
                    else:
                        rsn = entry.get("reason")
                        if not isinstance(rsn, str) or not rsn.strip():
                            errs.append(f"{path}: models['{mslug}'].reason must be a non-empty string for state '{st}'")

    if known_model_slugs is not None and isinstance(models_blk, dict) and models_blk:
        missing = sorted(known_model_slugs - accounted_slugs)
        if missing:
            errs.append(f"{path}: machine ledger incomplete — missing tri-state accounting for model(s): {missing}")
        unknown = sorted(accounted_slugs - known_model_slugs)
        if unknown:
            errs.append(f"{path}: machine ledger references unknown model slug(s): {unknown}")

    raw = str(ledger).lower()
    for term in FORBIDDEN_INTERNAL_TERMS:
        if term in raw:
            errs.append(f"{path}: contains forbidden internal identifier '{term}'")
    return errs
