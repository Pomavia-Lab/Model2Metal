"""Sanitization, v2.1 Statistical Aggregation, Atomic Meta Updater & Coverage Auditor.

Implements §2.2 (Accuracy Recovery + Low-Baseline Guard + 95% Wilson CI), §2.5 (Bucket-Floor
Grading, `kld_fastpass`, `none_absolute_only`), public-payload sanitization gates, atomic
`meta.yaml` writes, and repository-wide coverage auditing.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.certify import (  # noqa: E402
    _HOST_PATH_LEAK_RE,
    _check_quant_quality_floors,
    _profile_uses_lossy_kv_or_surgery,
)
from model2metal.registry import load_registry, resolve_profile_quant_quality  # noqa: E402
from model2metal.schema import (  # noqa: E402
    FORBIDDEN_INTERNAL_TERMS,
    VALID_PRECISION_TIERS,
    infer_precision_tier,
    validate_meta,
)

# ---------------------------------------------------------------------------
# Path & Privacy Sanitization (v2.0 + v2.1 Hard Gate)
# ---------------------------------------------------------------------------

_USER_PATH_SUB_RE = re.compile(r"/(?:private/)?(?:Users|home)/[A-Za-z0-9._-]+")
_PRIVATE_HOST_RE = re.compile(
    r"\b(?:mac-studio\.local(?:-[0-9a-f]+)?|Mac-Studio\.local|Mac-mini\.local"
    r"|studio13deMac-Studio|studio15deMac-Studio|M6-16G-G01|tenant|chuzu|zbw)\b",
    re.I,
)
_LAN_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)

LOW_BASELINE_THRESHOLD_PCT: float = 15.0
LOW_BASELINE_PENALTY_SLOPE: float = 2.5
FASTPASS_MAX_KLD: float = 0.005
FASTPASS_MIN_TOP1_PCT: float = 98.5

_CANONICAL_DIMS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("code", "lcb", ("code", "lcb", "lcb_pass_pct")),
    ("tool", "bfcl", ("tool", "bfcl", "bfcl_pass_pct")),
    ("reason", "reason", ("reason", "math_gpqa", "reason_pass_pct")),
    ("instruct", "ifeval", ("instruct", "ifeval", "ifeval_pass_pct")),
)
_DIM_ALIAS_TO_CANON: dict[str, str] = {
    alias: canon for canon, _prefix, aliases in _CANONICAL_DIMS for alias in aliases
}

_VARIANT_ALLOWED_KEYS: tuple[str, ...] = (
    # v2.1 metadata
    "quality_eval_version",
    "precision_tier",
    "hf_repo",
    "quantization",
    "eval_engine",
    "ref_kind",
    "ref_label",
    "ref_api_model",
    "ref_date",
    "ref_provider",
    "eval_mode",
    "eval_sampling",
    "manifest_sha256",
    # v2.1 Track A: Accuracy Recovery
    "recovery_pct",
    "min_dim_recovery_pct",
    "recovery_ci95_pct",
    "abs_score_pct",
    "lcb_pass_pct",
    "lcb_recovery_pct",
    "lcb_recovery_raw_pct",
    "bfcl_pass_pct",
    "bfcl_recovery_pct",
    "bfcl_recovery_raw_pct",
    "reason_pass_pct",
    "reason_recovery_pct",
    "reason_recovery_raw_pct",
    "ifeval_pass_pct",
    "ifeval_recovery_pct",
    "ifeval_recovery_raw_pct",
    "truncation_rate_pct",
    "non_thinking_truncation_rate_pct",
    "low_baseline_dims",
    "fine_tune_derivative",
    "derivative_base",
    # v2.1 Track B: 4-Domain Physical Fidelity
    "kld_4domain",
    "kld_en",
    "kld_zh",
    "kld_code",
    "kld_tool",
    "top1_agreement_pct",
    # v2.0 compatibility fields
    "ppl_wiki",
    "ppl_code",
    "kld_wiki",
    "humaneval_pass_pct",
    "humaneval_retention_pct",
    "gsm8k_pass_pct",
    "gsm8k_retention_pct",
    "retention_pct",
    "ngram_loop_rate",
    "loop_rate_pct",
    # Media & grading
    "ssim",
    "lpips",
    "prompt_count",
    "fidelity_grade",
    "passed",
    "summary",
)

_MODIFIER_ALLOWED_KEYS: tuple[str, ...] = (
    "quality_eval_version",
    "kind",
    "match",
    "eval_engine",
    "manifest_sha256",
    "logit_kld_delta",
    "capability_delta_pp",
    "needle_16k_pct",
    "needle_32k_pct",
    "needle_pass_pct",
    "ifeval_16k_pass_pct",
    "ifeval_16k_delta_pp",
    "clamped_count",
    "truncation_rate_pct",
    "ssim",
    "lpips",
    "prompt_count",
    "ngram_loop_rate",
    "loop_rate_pct",
    "passed",
    "summary",
)


def sanitize_text(text: str) -> str:
    """Strip host home paths, internal usernames/hostnames, and private LAN IPs."""
    if not text:
        return text
    cleaned = _USER_PATH_SUB_RE.sub("<M2M_WORK>", str(text))
    cleaned = _PRIVATE_HOST_RE.sub("<M2M_HOST>", cleaned)
    cleaned = _LAN_IP_RE.sub("<M2M_LAN_IP>", cleaned)
    return cleaned


def sanitize_telemetry_obj(obj: Any) -> Any:
    """Recursively sanitize all strings & dict keys inside a results structure."""
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_telemetry_obj(x) for x in obj]
    if isinstance(obj, tuple):
        return [sanitize_telemetry_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {sanitize_text(str(k)): sanitize_telemetry_obj(v) for k, v in obj.items()}
    return obj


def assert_clean_public_payload(obj: Any, label: str = "payload") -> None:
    """Hard gate ensuring zero host path leaks, private LAN IPs, or forbidden internal identifiers."""
    dumped = json.dumps(obj, ensure_ascii=False)
    m = _HOST_PATH_LEAK_RE.search(dumped)
    if m:
        raise ValueError(f"{label}: unsanitized host path detected: '{m.group(0)}'")
    m_ip = _LAN_IP_RE.search(dumped)
    if m_ip:
        raise ValueError(f"{label}: unsanitized private LAN IP detected: '{m_ip.group(0)}'")
    low = dumped.lower()
    for term in FORBIDDEN_INTERNAL_TERMS:
        if term.lower() in low:
            raise ValueError(f"{label}: forbidden internal identifier '{term}' detected")


# ---------------------------------------------------------------------------
# Repetition Loop Detector (v2.0 Exact Compatibility)
# ---------------------------------------------------------------------------


def detect_ngram_loop(text: str, n: int = 5, min_repeats: int = 4) -> bool:
    """Return True if `text` contains pathological word/character n-gram repetition loops."""
    cleaned = str(text or "").strip()
    if len(cleaned) < 60:
        return False
    tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", cleaned.lower())
    if len(tokens) >= n * min_repeats:
        non_overlap_pos: dict[tuple[str, ...], list[int]] = {}
        for idx in range(len(tokens) - n + 1):
            gram = tuple(tokens[idx : idx + n])
            pos_list = non_overlap_pos.setdefault(gram, [])
            if not pos_list or idx - pos_list[-1] >= n:
                pos_list.append(idx)
                if len(pos_list) >= min_repeats + 3:
                    for w in range(len(pos_list) - min_repeats + 1):
                        span = pos_list[w + min_repeats - 1] - pos_list[w]
                        if span <= n * min_repeats * 3:
                            return True
    for m_rep in re.finditer(r"(.{20,140}?)\1{3,}", cleaned, flags=re.S):
        blk = m_rep.group(1)
        if len(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,}", blk)) >= 2:
            return True
    return False


def compute_corpus_loop_rate(outputs: list[str], n: int = 5, min_repeats: int = 4) -> float:
    """Compute percentage `[0.0, 100.0]` of responses exhibiting n-gram repetition loops."""
    if not outputs:
        return 0.0
    flagged = sum(1 for out in outputs if detect_ngram_loop(out, n=n, min_repeats=min_repeats))
    return round((flagged / len(outputs)) * 100.0, 2)


# ---------------------------------------------------------------------------
# v2.1 Statistical & Scoring Aggregation (§2.2 & §2.5)
# ---------------------------------------------------------------------------


def compute_dim_recovery(cand_pct: float, ref_pct: float) -> dict[str, Any]:
    """Compute single-dimension Accuracy Recovery `%` with §2.2.3 low-baseline denominator guard."""
    cand = float(cand_pct)
    ref = float(ref_pct)
    if ref < LOW_BASELINE_THRESHOLD_PCT:
        clamped = max(0.0, min(100.0, 100.0 - LOW_BASELINE_PENALTY_SLOPE * max(0.0, ref - cand)))
        raw = clamped
        guarded = True
    else:
        raw = (cand / ref) * 100.0
        clamped = min(100.0, max(0.0, raw))
        guarded = False
    return {
        "recovery_pct": round(clamped, 2),
        "raw_recovery_pct": round(raw, 2),
        "low_baseline_guarded": guarded,
    }


def wilson_ci95_half_width(passed: int, total: int, z: float = 1.959964) -> float:
    """Compute 95% Wilson score confidence interval half-width in percentage points `[0.0, 50.0]`."""
    n = int(total)
    if n <= 0:
        return 0.0
    k = max(0, min(n, int(passed)))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return round(half * 100.0, 2)


def compute_recovery_ci95_pct(
    dim_counts: dict[str, tuple[int, int]],
    ref_scores: dict[str, float] | None = None,
) -> float:
    """Propagate per-dimension binomial 95% Wilson half-widths across equal-weight dimensions."""
    if not dim_counts:
        return 0.0
    norm_refs: dict[str, float] = {}
    if isinstance(ref_scores, dict):
        for k, v in ref_scores.items():
            canon = _DIM_ALIAS_TO_CANON.get(str(k).strip().lower(), str(k).strip().lower())
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                norm_refs[canon] = float(v)
            elif isinstance(v, dict) and isinstance(v.get("pass_pct"), (int, float)):
                norm_refs[canon] = float(v["pass_pct"])

    dim_half_widths: list[float] = []
    for key, pair in dim_counts.items():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            continue
        passed, total = int(pair[0]), int(pair[1])
        if total <= 0:
            continue
        h_i = wilson_ci95_half_width(passed, total)
        canon = _DIM_ALIAS_TO_CANON.get(str(key).strip().lower(), str(key).strip().lower())
        ref_v = norm_refs.get(canon)
        if ref_v is not None:
            if ref_v < LOW_BASELINE_THRESHOLD_PCT:
                scale = LOW_BASELINE_PENALTY_SLOPE
            else:
                scale = 100.0 / ref_v
        else:
            scale = 1.0
        dim_half_widths.append(h_i * scale)

    if not dim_half_widths:
        return 0.0
    d = len(dim_half_widths)
    combined = math.sqrt(sum(h * h for h in dim_half_widths)) / d
    return round(min(100.0, max(0.0, combined)), 2)


def _extract_dim_scores(
    scores: dict[str, Any] | None,
) -> tuple[dict[str, float], dict[str, tuple[int, int]], float | None]:
    """Extract canonical dimension pass rates (`code/tool/reason/instruct`), counts, and truncation rate."""
    if not isinstance(scores, dict):
        return {}, {}, None
    dim_pcts: dict[str, float] = {}
    dim_counts: dict[str, tuple[int, int]] = {}
    trunc: float | None = None
    if isinstance(scores.get("truncation_rate_pct"), (int, float)) and not isinstance(
        scores.get("truncation_rate_pct"), bool
    ):
        trunc = float(scores["truncation_rate_pct"])

    nested = scores.get("dimensions") if isinstance(scores.get("dimensions"), dict) else {}
    counts_blk = (
        scores.get("dim_counts")
        if isinstance(scores.get("dim_counts"), dict)
        else (scores.get("counts") if isinstance(scores.get("counts"), dict) else {})
    )

    for canon, prefix, aliases in _CANONICAL_DIMS:
        # 1. Check `dimensions` sub-dict or top-level sub-dict
        sub = None
        for a in aliases:
            if isinstance(nested.get(a), dict):
                sub = nested[a]
                break
            if isinstance(scores.get(a), dict):
                sub = scores[a]
                break
        if isinstance(sub, dict):
            if isinstance(sub.get("pass_pct"), (int, float)) and not isinstance(sub.get("pass_pct"), bool):
                dim_pcts[canon] = float(sub["pass_pct"])
            elif isinstance(sub.get("passed"), int) and isinstance(sub.get("total"), int) and sub["total"] > 0:
                dim_pcts[canon] = (sub["passed"] / sub["total"]) * 100.0
            if isinstance(sub.get("passed"), int) and isinstance(sub.get("total"), int) and sub["total"] > 0:
                dim_counts[canon] = (int(sub["passed"]), int(sub["total"]))

        # 2. Check flat numeric keys
        if canon not in dim_pcts:
            for a in (f"{prefix}_pass_pct", *aliases):
                val = scores.get(a)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    dim_pcts[canon] = float(val)
                    break

        # 3. Check `counts` mapping
        if canon not in dim_counts:
            for a in aliases:
                cp = counts_blk.get(a)
                if isinstance(cp, (tuple, list)) and len(cp) == 2 and int(cp[1]) > 0:
                    dim_counts[canon] = (int(cp[0]), int(cp[1]))
                    break

    return dim_pcts, dim_counts, trunc


def _extract_non_thinking_trunc_pct(scores: dict[str, Any] | None) -> float | None:
    """Extract non-thinking (`tool` + `instruct`) truncation rate `%` from scored JSON when available."""
    if not isinstance(scores, dict):
        return None
    raw = scores.get("non_thinking_truncation_rate_pct")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    nested = scores.get("dimensions") if isinstance(scores.get("dimensions"), dict) else {}
    nt_scored = 0
    nt_trunc = 0
    for dk in ("tool", "instruct"):
        sub = nested.get(dk)
        if isinstance(sub, dict) and isinstance(sub.get("scored"), int) and sub["scored"] > 0:
            nt_scored += int(sub["scored"])
            nt_trunc += int(sub.get("truncated") or 0)
    if nt_scored > 0:
        return round((nt_trunc / nt_scored) * 100.0, 2)
    return None


def _evaluate_v21_fidelity_compat(entry: dict[str, Any], *, category: str = "llm") -> dict[str, Any]:
    """Call `model2metal.schema.evaluate_v21_fidelity` (with standalone fallback during parallel dev)."""
    try:
        from model2metal.schema import evaluate_v21_fidelity  # type: ignore[attr-defined]

        return evaluate_v21_fidelity(entry, category=category)
    except (ImportError, AttributeError):
        reasons: list[str] = []
        ref_kind = entry.get("ref_kind")
        rec = entry.get("recovery_pct")
        min_rec = entry.get("min_dim_recovery_pct")
        kld = entry.get("kld_4domain")
        loop = entry.get("ngram_loop_rate") if entry.get("ngram_loop_rate") is not None else entry.get("loop_rate_pct")
        trunc = entry.get("truncation_rate_pct")
        nt_trunc = entry.get("non_thinking_truncation_rate_pct")
        fine_tune_deriv = entry.get("fine_tune_derivative") is True
        is_thinking_eval = bool(re.search(r"\bthink=", str(entry.get("eval_sampling") or ""), flags=re.IGNORECASE)) or (
            nt_trunc is not None
        )

        if ref_kind != "none_absolute_only":
            if rec is not None and float(rec) < 72.0:
                reasons.append(f"recovery_pct={rec} < 72.0")
            if min_rec is not None and float(min_rec) < 55.0:
                reasons.append(f"min_dim_recovery_pct={min_rec} < 55.0")
        if not fine_tune_deriv and kld is not None and float(kld) > 0.350:
            reasons.append(f"kld_4domain={kld} > 0.350")
        if loop is not None and float(loop) > 2.0:
            reasons.append(f"ngram_loop_rate={loop} > 2.0")
        nt_ceil = 3.0 if (fine_tune_deriv and loop is not None and float(loop) == 0.0) else 2.0
        if is_thinking_eval:
            if nt_trunc is None:
                reasons.append("thinking-enabled evaluation requires non_thinking_truncation_rate_pct")
            elif float(nt_trunc) > nt_ceil:
                reasons.append(f"non_thinking_truncation_rate_pct={nt_trunc} > {nt_ceil}")
            if trunc is not None and float(trunc) > 6.0:
                reasons.append(f"truncation_rate_pct={trunc} > 6.0")
        elif trunc is not None and float(trunc) > 2.0:
            reasons.append(f"truncation_rate_pct={trunc} > 2.0")

        g_rec: int | None = None
        if ref_kind != "none_absolute_only" and rec is not None:
            rv = float(rec)
            if rv >= 98.0:
                g_rec = 1
            elif rv >= 93.0:
                g_rec = 2
            elif rv >= 83.0:
                g_rec = 3
            elif rv >= 72.0:
                g_rec = 4

        g_kld: int | None = None
        if not fine_tune_deriv and kld is not None:
            kv = float(kld)
            if kv <= 0.030:
                g_kld = 1
            elif kv <= 0.080:
                g_kld = 2
            elif kv <= 0.180:
                g_kld = 3
            elif kv <= 0.350:
                g_kld = 4

        if reasons:
            return {
                "grade": None,
                "passed": False,
                "reasons": reasons,
                "grade_from_recovery": g_rec,
                "grade_from_kld": g_kld,
            }
        grades = [g for g in (g_rec, g_kld) if g is not None]
        grade = max(grades) if grades else None
        if fine_tune_deriv and grade is not None:
            grade = max(3, grade)
        return {
            "grade": grade,
            "passed": True,
            "reasons": [],
            "grade_from_recovery": g_rec,
            "grade_from_kld": g_kld,
        }


def compute_v21_variant_entry(
    cand_scores: dict[str, Any],
    ref_scores: dict[str, Any] | None,
    *,
    variant_meta: dict[str, Any],
    kld_result: dict[str, Any] | None = None,
    loop_rate_pct: float | None = None,
    category: str = "llm",
) -> dict[str, Any]:
    """Assemble a complete, sanitized v2.1 `quant_quality.variants.<vid>` card.

    Handles all three evaluation modes:
    1. `full` (`local_bf16`, `local_q8`, `official_api`): 4-dim recovery + CI + bucket-floor grade.
    2. `kld_fastpass`: enforces `kld_4domain < 0.005` & `top1_agreement_pct >= 98.5`, records measured
       sub-dims (`bfcl`/`ifeval`) only and NEVER fabricates unmeasured `lcb`/`reason` subscores.
    3. `none_absolute_only`: records `abs_score_pct` only and NEVER fabricates `recovery_pct`.
    """
    meta = dict(variant_meta or {})
    entry: dict[str, Any] = {"quality_eval_version": "2.1"}

    for k in (
        "precision_tier",
        "quantization",
        "hf_repo",
        "eval_engine",
        "ref_kind",
        "ref_label",
        "ref_api_model",
        "ref_date",
        "ref_provider",
        "eval_mode",
        "eval_sampling",
        "manifest_sha256",
        "fine_tune_derivative",
        "derivative_base",
        "summary",
    ):
        if k in meta and meta[k] is not None:
            entry[k] = sanitize_telemetry_obj(meta[k])

    if entry.get("precision_tier") not in VALID_PRECISION_TIERS:
        entry["precision_tier"] = infer_precision_tier(entry)

    # Reject memory-proxy engines in v2.1
    eng_str = str(entry.get("eval_engine") or "")
    if "proxy" in eng_str.lower():
        raise ValueError(f"v2.1 prohibits proxy eval_engine: '{eng_str}'")

    # Attach 4-domain KLD + Top-1 if provided
    if isinstance(kld_result, dict):
        for kk in ("kld_4domain", "kld_en", "kld_zh", "kld_code", "kld_tool"):
            if kld_result.get(kk) is not None:
                entry[kk] = round(max(0.0, float(kld_result[kk])), 6)
        if kld_result.get("top1_agreement_pct") is not None:
            entry["top1_agreement_pct"] = round(max(0.0, min(100.0, float(kld_result["top1_agreement_pct"]))), 2)

    # Loop rate
    eff_loop = loop_rate_pct
    if eff_loop is None and isinstance(cand_scores, dict):
        eff_loop = cand_scores.get("ngram_loop_rate")
    if eff_loop is None:
        eff_loop = meta.get("ngram_loop_rate")
    if eff_loop is not None:
        entry["ngram_loop_rate"] = round(max(0.0, min(100.0, float(eff_loop))), 2)

    cand_dims, cand_counts, cand_trunc = _extract_dim_scores(cand_scores)
    ref_dims, _ref_counts, _ref_trunc = _extract_dim_scores(ref_scores)

    eff_trunc = cand_trunc if cand_trunc is not None else meta.get("truncation_rate_pct")
    if eff_trunc is not None:
        entry["truncation_rate_pct"] = round(max(0.0, min(100.0, float(eff_trunc))), 2)

    esamp_str = str(entry.get("eval_sampling") or "")
    is_always_thinking_sampling = bool(re.search(r"\bthink=all\b", esamp_str, flags=re.IGNORECASE))
    is_thinking_sampling = (not is_always_thinking_sampling) and bool(
        re.search(r"\bthink=", esamp_str, flags=re.IGNORECASE)
    )
    explicit_nt_trunc = meta.get("non_thinking_truncation_rate_pct")
    if explicit_nt_trunc is not None:
        entry["non_thinking_truncation_rate_pct"] = round(max(0.0, min(100.0, float(explicit_nt_trunc))), 2)
    elif is_thinking_sampling:
        cand_nt_trunc = _extract_non_thinking_trunc_pct(cand_scores)
        if cand_nt_trunc is not None:
            entry["non_thinking_truncation_rate_pct"] = round(max(0.0, min(100.0, float(cand_nt_trunc))), 2)

    ref_kind = str(entry.get("ref_kind") or ("none_absolute_only" if ref_scores is None else "local_q8"))
    eval_mode = str(entry.get("eval_mode") or ("absolute_only" if ref_kind == "none_absolute_only" else "full"))
    if ref_kind == "none_absolute_only":
        eval_mode = "absolute_only"
    elif eval_mode == "absolute_only":
        ref_kind = "none_absolute_only"
    entry["ref_kind"] = ref_kind
    entry["eval_mode"] = eval_mode

    if eval_mode == "kld_fastpass":
        kld_4 = entry.get("kld_4domain")
        top1 = entry.get("top1_agreement_pct")
        if kld_4 is None or float(kld_4) >= FASTPASS_MAX_KLD:
            raise ValueError(
                f"kld_fastpass requires kld_4domain < {FASTPASS_MAX_KLD}, got {kld_4}"
            )
        if top1 is None or float(top1) < FASTPASS_MIN_TOP1_PCT:
            raise ValueError(
                f"kld_fastpass requires top1_agreement_pct >= {FASTPASS_MIN_TOP1_PCT}, got {top1}"
            )
        measured_recs: list[float] = []
        low_base: list[str] = []
        measured_counts: dict[str, tuple[int, int]] = {}
        for canon, prefix, _aliases in _CANONICAL_DIMS:
            if canon not in cand_dims:
                continue  # NEVER fabricate unmeasured dimensions!
            c_pct = round(cand_dims[canon], 2)
            entry[f"{prefix}_pass_pct"] = c_pct
            if canon in cand_counts:
                measured_counts[canon] = cand_counts[canon]
            if canon in ref_dims:
                r_info = compute_dim_recovery(cand_dims[canon], ref_dims[canon])
                entry[f"{prefix}_recovery_pct"] = r_info["recovery_pct"]
                if r_info["raw_recovery_pct"] != r_info["recovery_pct"]:
                    entry[f"{prefix}_recovery_raw_pct"] = r_info["raw_recovery_pct"]
                if r_info["low_baseline_guarded"]:
                    low_base.append(canon)
                measured_recs.append(float(r_info["recovery_pct"]))
        if measured_recs:
            entry["min_dim_recovery_pct"] = round(min(measured_recs), 2)
            if len(measured_recs) == len(_CANONICAL_DIMS):
                entry["recovery_pct"] = round(sum(measured_recs) / len(measured_recs), 2)
                if len(measured_counts) == len(_CANONICAL_DIMS):
                    entry["recovery_ci95_pct"] = compute_recovery_ci95_pct(measured_counts, ref_dims)
        if low_base:
            entry["low_baseline_dims"] = low_base

    elif ref_kind == "none_absolute_only":
        pass_vals: list[float] = []
        for canon, prefix, _aliases in _CANONICAL_DIMS:
            if canon in cand_dims:
                c_pct = round(cand_dims[canon], 2)
                entry[f"{prefix}_pass_pct"] = c_pct
                pass_vals.append(cand_dims[canon])
        if not pass_vals:
            raise ValueError("none_absolute_only requires at least one measured benchmark dimension")
        entry["abs_score_pct"] = round(sum(pass_vals) / len(pass_vals), 2)
        # NEVER fabricate recovery_pct or *_recovery_pct in none_absolute_only mode!

    else:
        missing_cand = [c for c, _, _ in _CANONICAL_DIMS if c not in cand_dims]
        missing_ref = [c for c, _, _ in _CANONICAL_DIMS if c not in ref_dims]
        if missing_cand:
            raise ValueError(f"Full v2.1 evaluation missing candidate dimensions: {missing_cand}")
        if missing_ref:
            raise ValueError(f"Full v2.1 evaluation missing reference dimensions: {missing_ref}")

        dim_recs: list[float] = []
        low_base = []
        for canon, prefix, _aliases in _CANONICAL_DIMS:
            entry[f"{prefix}_pass_pct"] = round(cand_dims[canon], 2)
            r_info = compute_dim_recovery(cand_dims[canon], ref_dims[canon])
            entry[f"{prefix}_recovery_pct"] = r_info["recovery_pct"]
            if r_info["raw_recovery_pct"] != r_info["recovery_pct"]:
                entry[f"{prefix}_recovery_raw_pct"] = r_info["raw_recovery_pct"]
            if r_info["low_baseline_guarded"]:
                low_base.append(canon)
            dim_recs.append(float(r_info["recovery_pct"]))

        entry["recovery_pct"] = round(sum(dim_recs) / len(dim_recs), 2)
        entry["min_dim_recovery_pct"] = round(min(dim_recs), 2)
        if cand_counts:
            entry["recovery_ci95_pct"] = compute_recovery_ci95_pct(cand_counts, ref_dims)
        if low_base:
            entry["low_baseline_dims"] = low_base

    ev = _evaluate_v21_fidelity_compat(entry, category=category)
    entry["passed"] = bool(ev.get("passed"))
    if ev.get("grade") is not None:
        entry["fidelity_grade"] = int(ev["grade"])

    cleaned = sanitize_telemetry_obj(entry)
    assert_clean_public_payload(cleaned, label="v21_variant_entry")
    return cleaned


# ---------------------------------------------------------------------------
# YAML Card Construction, Atomic Meta Updater & Repo Coverage Audit
# ---------------------------------------------------------------------------


def build_quant_quality_block(model_entry: dict[str, Any]) -> dict[str, Any]:
    """Construct a schema-validated v2.0/v2.1 `quant_quality` mapping from a measured model record."""
    qq: dict[str, Any] = {}
    raw_vars = model_entry.get("variants")
    if isinstance(raw_vars, dict) and raw_vars:
        clean_vars: dict[str, dict[str, Any]] = {}
        for vid, v in raw_vars.items():
            if not isinstance(v, dict):
                continue
            item: dict[str, Any] = {}
            for k in _VARIANT_ALLOWED_KEYS:
                if k in v and v[k] is not None:
                    item[k] = sanitize_telemetry_obj(v[k])
            if item.get("precision_tier") not in VALID_PRECISION_TIERS:
                item["precision_tier"] = infer_precision_tier(item)
            clean_vars[str(vid)] = item
        if clean_vars:
            qq["variants"] = clean_vars

    raw_mods = model_entry.get("runtime_modifiers")
    if isinstance(raw_mods, dict) and raw_mods:
        clean_mods: dict[str, dict[str, Any]] = {}
        for mid, m in raw_mods.items():
            if not isinstance(m, dict):
                continue
            m_item: dict[str, Any] = {}
            for k in _MODIFIER_ALLOWED_KEYS:
                if k in m and m[k] is not None:
                    m_item[k] = sanitize_telemetry_obj(m[k])
            clean_mods[str(mid)] = m_item
        if clean_mods:
            qq["runtime_modifiers"] = clean_mods

    assert_clean_public_payload(qq, label=f"quant_quality[{model_entry.get('slug', '?')}]")
    return qq


def update_meta_yaml_quant_quality(meta_path: Path, quant_quality_block: dict[str, Any]) -> list[str]:
    """Atomically and non-destructively update ONLY `quant_quality` in `meta.yaml`."""
    meta_abs = Path(meta_path).resolve()
    existing = yaml.safe_load(meta_abs.read_text(encoding="utf-8"))
    if not isinstance(existing, dict):
        raise ValueError(f"{meta_abs}: root must be a YAML mapping")

    updated = dict(existing)
    updated["quant_quality"] = sanitize_telemetry_obj(quant_quality_block)
    assert_clean_public_payload(updated, label=str(meta_abs))

    errs = validate_meta(updated, meta_abs)
    if errs:
        return errs

    rendered = yaml.safe_dump(updated, sort_keys=False, allow_unicode=True, width=110)
    if _HOST_PATH_LEAK_RE.search(rendered):
        return [f"{meta_abs}: rendered YAML contains unsanitized host path"]
    if _LAN_IP_RE.search(rendered):
        return [f"{meta_abs}: rendered YAML contains unsanitized private LAN IP"]

    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(meta_abs.parent),
        prefix=f".{meta_abs.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, meta_abs)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return []


def audit_repo_quant_quality_coverage(
    repo_root: Path,
    *,
    strict_v21: bool = False,
) -> dict[str, Any]:
    """Verify `quant_quality` presence, `resolve_profile_quant_quality` matching, Gate 2 floors, and optional v2.1 strictness."""
    records = load_registry(repo_root, include_superseded=True)
    total_models = len(records)
    models_with_qq = 0
    v21_models = 0
    total_profiles = 0
    resolved_profiles = 0
    gate2_required_profiles = 0
    gate2_resolved_profiles = 0
    gate2_missing: list[str] = []
    floor_errors: list[str] = []
    tier_mismatches: list[str] = []
    cross_engine_modifier_collisions: list[str] = []
    unmatched_profiles: list[str] = []
    v21_noncompliant: list[str] = []

    per_model: dict[str, Any] = {}
    for rec in records:
        qq = rec.meta.get("quant_quality")
        has_qq = isinstance(qq, dict) and bool(qq)
        if has_qq:
            models_with_qq += 1
        variants_blk = qq.get("variants") if isinstance(qq, dict) and isinstance(qq.get("variants"), dict) else {}
        if variants_blk and all(
            isinstance(v, dict) and str(v.get("quality_eval_version") or "") == "2.1" for v in variants_blk.values()
        ):
            v21_models += 1

        m_tot = len(rec.profiles)
        m_res = 0
        m_g2_req = 0
        m_g2_ok = 0
        for prof in rec.profiles:
            total_profiles += 1
            pid = str(prof.get("profile_id") or "?")
            is_active = str(prof.get("status") or "active") == "active"
            pfile = repo_root / str(prof.get("_file") or f"models/{rec.category}/{rec.slug}/profiles/{pid}.yaml")
            pt = infer_precision_tier(prof)
            is_sub4 = pt in ("3bit", "2bit", "sub2bit")
            has_lkv, has_surg = _profile_uses_lossy_kv_or_surgery(prof)
            needs_g2 = is_active and (is_sub4 or has_lkv or has_surg)
            if needs_g2:
                gate2_required_profiles += 1
                m_g2_req += 1

            resolved = resolve_profile_quant_quality(rec.meta, prof) if has_qq else None
            if resolved is not None:
                resolved_profiles += 1
                m_res += 1
                f_errs = _check_quant_quality_floors(rec.category, resolved, pfile) if is_active else []
                floor_errors.extend(f_errs)
                has_var = resolved.get("variant_id") is not None
                has_mod = bool(resolved.get("runtime_modifiers"))
                var_dict = resolved.get("variant") if isinstance(resolved.get("variant"), dict) else None
                if is_active and has_var and var_dict is not None:
                    vpt = var_dict.get("precision_tier")
                    if vpt and vpt != pt:
                        tier_mismatches.append(
                            f"{rec.category}/{rec.slug}/{pid}: profile tier '{pt}' != variant '{resolved['variant_id']}' tier '{vpt}'"
                        )
                if strict_v21 and is_active:
                    if var_dict is None:
                        v21_noncompliant.append(f"{rec.category}/{rec.slug}/{pid}: missing resolved variant")
                    else:
                        if str(var_dict.get("quality_eval_version") or "") != "2.1":
                            v21_noncompliant.append(
                                f"{rec.category}/{rec.slug}/{pid}: variant '{resolved.get('variant_id')}' is not v2.1"
                            )
                        if "proxy" in str(var_dict.get("eval_engine") or "").lower():
                            v21_noncompliant.append(
                                f"{rec.category}/{rec.slug}/{pid}: proxy eval_engine forbidden in v2.1"
                            )
                if is_active:
                    eng_low = str(prof.get("engine") or "").lower()
                    mod_ids = [
                        str(m.get("id") or "") for m in (resolved.get("runtime_modifiers") or []) if isinstance(m, dict)
                    ]
                    if "omlx" in eng_low and any(m in ("q4_0_kv", "q8_0_kv") for m in mod_ids):
                        cross_engine_modifier_collisions.append(
                            f"{rec.category}/{rec.slug}/{pid}: oMLX profile matched llama.cpp modifier {mod_ids}"
                        )
                    if "llama.cpp" in eng_low and any(m in ("tq4_kv", "tq8_kv") for m in mod_ids):
                        cross_engine_modifier_collisions.append(
                            f"{rec.category}/{rec.slug}/{pid}: llama.cpp profile matched oMLX modifier {mod_ids}"
                        )
                if needs_g2:
                    if (not is_sub4 or has_var) and (not (has_lkv or has_surg) or has_mod) and not f_errs:
                        gate2_resolved_profiles += 1
                        m_g2_ok += 1
                    else:
                        reasons = []
                        if is_sub4 and not has_var:
                            reasons.append(f"missing_variant({pt})")
                        if (has_lkv or has_surg) and not has_mod:
                            reasons.append(f"missing_modifier(lkv={has_lkv},surg={has_surg})")
                        if f_errs:
                            reasons.append("floor_error")
                        gate2_missing.append(f"{rec.category}/{rec.slug}/{pid}: {', '.join(reasons)}")
            else:
                unmatched_profiles.append(f"{rec.category}/{rec.slug}/{pid}")
                if strict_v21 and is_active:
                    v21_noncompliant.append(f"{rec.category}/{rec.slug}/{pid}: unresolved active profile")
                if needs_g2:
                    gate2_missing.append(
                        f"{rec.category}/{rec.slug}/{pid}: unresolved (sub4={is_sub4}, lkv={has_lkv}, surg={has_surg})"
                    )

        per_model[rec.slug] = {
            "category": rec.category,
            "has_quant_quality": has_qq,
            "profiles_total": m_tot,
            "profiles_resolved": m_res,
            "gate2_required": m_g2_req,
            "gate2_satisfied": m_g2_ok,
        }

    return {
        "total_models": total_models,
        "models_with_quant_quality": models_with_qq,
        "v21_models": v21_models,
        "total_profiles": total_profiles,
        "resolved_profiles": resolved_profiles,
        "gate2_required_profiles": gate2_required_profiles,
        "gate2_satisfied_profiles": gate2_resolved_profiles,
        "gate2_missing": gate2_missing,
        "floor_errors": floor_errors,
        "tier_mismatches": tier_mismatches,
        "cross_engine_modifier_collisions": cross_engine_modifier_collisions,
        "unmatched_profiles": unmatched_profiles,
        "v21_noncompliant": v21_noncompliant,
        "per_model": per_model,
    }


def apply_results_to_repo(
    results_json: Path,
    repo_root: Path,
    *,
    strict_v21: bool = False,
) -> dict[str, Any]:
    """Populate `quant_quality` across `models/*/*/meta.yaml` from a sanitized measurement JSON."""
    payload = json.loads(Path(results_json).read_text(encoding="utf-8"))
    assert_clean_public_payload(payload, label=str(results_json))
    models_map = payload.get("models")
    if not isinstance(models_map, dict) or not models_map:
        raise ValueError(f"{results_json}: missing non-empty 'models' mapping")

    updated_slugs: list[str] = []
    errors: list[str] = []
    for slug, entry in sorted(models_map.items()):
        if not isinstance(entry, dict):
            continue
        cat = str(entry.get("category") or "").strip()
        meta_path = Path(repo_root) / "models" / cat / slug / "meta.yaml"
        if not meta_path.is_file():
            errors.append(f"Missing meta.yaml for {cat}/{slug} at {meta_path}")
            continue
        qq_blk = build_quant_quality_block({**entry, "slug": slug})
        errs = update_meta_yaml_quant_quality(meta_path, qq_blk)
        if errs:
            errors.extend(errs)
        else:
            updated_slugs.append(slug)

    coverage = audit_repo_quant_quality_coverage(Path(repo_root), strict_v21=strict_v21)
    return {
        "updated_models": len(updated_slugs),
        "updated_slugs": updated_slugs,
        "validation_errors": errors,
        "coverage": coverage,
    }
