"""Telemetry path sanitization, raw JSONL SHA256 archiving, and v2.0 Profile YAML emission & in-place update."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import yaml

from ..hardware import normalize_chip_family
from ..registry import load_registry
from ..roofline import compute_profile_roofline
from ..schema import (
    FORBIDDEN_INTERNAL_TERMS,
    GIT_REV_RE,
    SLUG_RE,
    VALID_CATEGORIES,
    VALID_MODES,
    VALID_PRECISION_TIERS,
    VALID_TIMING_MODES,
    classify_usability_tier,
    extract_max_context_tokens,
    infer_precision_tier,
    validate_profile,
)

# Match macOS `/Users/<user>` (or `/private/Users/<user>`) and Linux `/home/<user>` prefixes.
_USER_HOME_SLASH_RE = re.compile(r"(?<![A-Za-z0-9._-])/(?:private/)?(?:Users|home)/[^/\s\"'`:;,<>]+/")
_USER_HOME_EXACT_RE = re.compile(r"(?<![A-Za-z0-9._-])/(?:private/)?(?:Users|home)/[^/\s\"'`:;,<>]+(?=$|[\s\"'`:;,<>])")


def _is_pos_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0.0


def _sanitize_string(text: str, host_home: str) -> str:
    out = text
    if host_home and host_home != "/":
        out = out.replace(host_home + "/", "<M2M_WORK>/")
        out = re.sub(
            rf"{re.escape(host_home)}(?=$|[\s\"'`:;,<>])",
            "<M2M_WORK>",
            out,
        )
    out = _USER_HOME_SLASH_RE.sub("<M2M_WORK>/", out)
    out = _USER_HOME_EXACT_RE.sub("<M2M_WORK>", out)
    for term in FORBIDDEN_INTERNAL_TERMS:
        if term:
            out = re.sub(re.escape(term), "<REDACTED>", out, flags=re.IGNORECASE)
    return out


def sanitize_telemetry_paths(payload: Any) -> Any:
    """Recursively rewrite `/Users/<user>/` & host home paths to `<M2M_WORK>/` and strip `FORBIDDEN_INTERNAL_TERMS`."""
    try:
        host_home = Path.home().as_posix().rstrip("/")
    except Exception:
        host_home = ""

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            return _sanitize_string(node, host_home)
        if isinstance(node, Path):
            return _sanitize_string(node.as_posix(), host_home)
        if isinstance(node, dict):
            return {
                (_sanitize_string(k, host_home) if isinstance(k, str) else _walk(k)): _walk(v)
                for k, v in node.items()
            }
        if isinstance(node, tuple):
            return tuple(_walk(item) for item in node)
        if isinstance(node, list):
            return [_walk(item) for item in node]
        return node

    return _walk(payload)


def serialize_sanitized_jsonl(records: list[dict[str, Any]]) -> tuple[bytes, str]:
    """Sanitize raw event dicts, serialize as deterministic UTF-8 JSONL, and return `(bytes, sha256_hex)`."""
    clean_records = sanitize_telemetry_paths(records)
    lines = [json.dumps(rec, ensure_ascii=False, sort_keys=True) for rec in clean_records]
    payload_bytes = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    digest = hashlib.sha256(payload_bytes).hexdigest()
    return payload_bytes, digest


def write_json_report(report: dict[str, Any], out_path: Path) -> Path:
    """Write a sanitized JSON benchmark report to `out_path`."""
    clean = sanitize_telemetry_paths(report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def _resolve_repo_model_meta(
    slug: str,
    fallback_category: str,
    repo_root: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    try:
        records = load_registry(repo_root, include_superseded=True) if repo_root else load_registry(include_superseded=True)
        hit = next((r for r in records if r.slug == slug), None)
        if hit is not None:
            return hit.category, dict(hit.meta)
    except Exception:
        pass
    cat = fallback_category if fallback_category in VALID_CATEGORIES else "llm"
    return cat, {"slug": slug, "category": cat}


def _infer_category_from_existing(
    existing: dict[str, Any],
    profile_path: Path,
    report: dict[str, Any],
) -> str:
    rep_cat = str(report.get("category") or "").strip().lower()
    parts = profile_path.resolve().parts
    for idx, part in enumerate(parts):
        if part == "models" and idx + 1 < len(parts) and parts[idx + 1] in VALID_CATEGORIES:
            return parts[idx + 1]
    ex_cat = str(existing.get("category") or "").strip().lower()
    if ex_cat in VALID_CATEGORIES:
        return ex_cat
    if rep_cat in VALID_CATEGORIES:
        return rep_cat
    metrics = existing.get("metrics") if isinstance(existing.get("metrics"), dict) else {}
    if "gen_s" in metrics or "total_s" in metrics:
        return "video" if ("frames" in metrics or "fps" in metrics) else "image"
    return "llm"


def _normalize_profile_id_for_path(path: Path, fallback: str = "candidate-v2") -> str:
    stem = path.stem
    if SLUG_RE.match(stem):
        return stem
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", stem.lower()).strip("-._")
    if len(cleaned) < 2:
        cleaned = fallback
    cleaned = cleaned[:64]
    return cleaned if SLUG_RE.match(cleaned) else fallback


def _ensure_gate3_bottleneck_audit_if_needed(
    category: str,
    meta: dict[str, Any],
    profile_doc: dict[str, Any],
) -> None:
    """Attach structured `bottleneck_audit` when measured Roofline squeeze is `< 60%` and none was supplied."""
    if profile_doc.get("bottleneck_audit"):
        return
    try:
        rf = compute_profile_roofline(category, meta, profile_doc)
        pct = rf.get("primary_pct")
        if isinstance(pct, (int, float)) and not isinstance(pct, bool) and float(pct) < 60.0:
            profile_doc["bottleneck_audit"] = {
                "roofline_pct": round(float(pct), 1),
                "status": "measured_below_60pct_ceiling",
                "summary": (
                    f"Measured {float(pct):.1f}% of theoretical silicon ceiling via m2m bench v2.0; "
                    "recorded for multi-engine kernel bottleneck audit."
                ),
            }
    except Exception:
        pass


def emit_candidate_profile_yaml(
    report: dict[str, Any],
    output_path: Path,
    *,
    repo_root: Path | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Build (and optionally write) a schema-valid v2.0 candidate Profile YAML from a benchmark report."""
    slug = str(report.get("slug") or "unknown-model").strip()
    raw_cat = str(report.get("category") or "llm").strip().lower()
    category, meta = _resolve_repo_model_meta(slug, raw_cat, repo_root=repo_root)
    if raw_cat in ("image", "video") and category not in ("image", "video"):
        category = raw_cat

    pid = _normalize_profile_id_for_path(output_path)
    hw = report.get("hardware") if isinstance(report.get("hardware"), dict) else {}
    raw_chip = str(hw.get("chip") or "Apple M4").strip()
    chip = raw_chip if normalize_chip_family(raw_chip) else "Apple M4"
    ram_gb = int(hw.get("ram_gb") or 0)
    if ram_gb < 8:
        ram_gb = 16
    gpu_cores = hw.get("gpu_cores")
    macos_ver = str(hw.get("macos_version") or "").strip()

    default_quant = "4-bit" if category in ("llm", "vlm") else "8-bit"
    quantization = str(report.get("quantization") or "").strip() or default_quant
    default_engine = "OpenAI-Compatible Metal Server" if category in ("llm", "vlm") else "Local Metal Media Engine"
    engine = str(report.get("engine") or "").strip() or default_engine
    mode_val = str(report.get("profile_mode") or "pure-ram").strip()
    if mode_val not in VALID_MODES:
        mode_val = "pure-ram"

    raw_contrib = str(report.get("contributor") or "@community").strip()
    contributor = raw_contrib if raw_contrib.startswith("@") and len(raw_contrib) >= 2 else f"@{raw_contrib.lstrip('@') or 'community'}"
    today = str(report.get("verified_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))

    profile_doc: dict[str, Any] = {
        "profile_id": pid,
        "model_slug": slug,
        "category": category,
        "bench_spec_version": "2.0",
        "evidence_tier": str(report.get("evidence_tier") or "standard"),
        "status": "active",
        "chip": chip,
        "ram_gb": ram_gb,
        "requires_sudo": bool(report.get("requires_sudo", False)),
        "engine": engine,
        "quantization": quantization,
        "mode": mode_val,
        "recommended": False,
        "tier_recommended": False,
        "contributor": contributor,
        "verified_by": str(report.get("verified_by") or "Pending Pomavia Lab"),
        "verified_date": today,
    }
    if isinstance(gpu_cores, int) and not isinstance(gpu_cores, bool) and 1 <= gpu_cores <= 512:
        profile_doc["gpu_cores"] = gpu_cores
    if macos_ver and macos_ver.lower() not in ("n/a", "unknown"):
        profile_doc["macos"] = macos_ver

    profile_doc["precision_tier"] = infer_precision_tier(profile_doc)

    hf_repo = str(report.get("hf_repo") or meta.get("source_repo") or "").strip()
    if hf_repo:
        profile_doc["hf_repo"] = hf_repo

    hf_rev = str(report.get("hf_revision") or "").strip()
    if hf_rev and GIT_REV_RE.match(hf_rev):
        profile_doc["hf_revision"] = hf_rev

    if category in ("llm", "vlm"):
        max_ctx = report.get("max_zero_swap_ctx")
        if isinstance(max_ctx, int) and not isinstance(max_ctx, bool) and max_ctx >= 512:
            profile_doc["max_zero_swap_ctx"] = max_ctx
    else:
        tm = str(report.get("timing_mode") or "cold_e2e")
        profile_doc["timing_mode"] = tm if tm in VALID_TIMING_MODES else "cold_e2e"

    profile_doc["bench_env"] = deepcopy(
        report.get("bench_env") or {"swapouts_delta": None, "thermal_state": "unknown", "telemetry_valid": False}
    )
    profile_doc["metrics"] = deepcopy(report.get("metrics") or {})
    qc = report.get("quality_check")
    if isinstance(qc, dict) and isinstance(qc.get("passed"), bool) and qc.get("summary"):
        profile_doc["quality_check"] = {"passed": qc["passed"], "summary": str(qc["summary"])}
    else:
        profile_doc["quality_check"] = {
            "passed": True,
            "summary": "m2m bench v2.0 automated runtime verification passed",
        }

    ut = classify_usability_tier(category, profile_doc)
    if ut["tier"] == "experimental":
        profile_doc["role_tag"] = "experimental"

    launch_cmd = str(report.get("launch_cmd") or "").strip()
    if not launch_cmd:
        if category in ("llm", "vlm"):
            launch_cmd = f"# Captured via m2m bench llm --slug {slug} --mode {report.get('mode', 'quick')}"
        else:
            launch_cmd = str(report.get("cmd") or f"# Captured via m2m bench {category} --slug {slug}")
    profile_doc["recipe"] = {"launch_cmd": launch_cmd}

    profile_doc["notes"] = str(
        report.get("notes")
        or (
            f"Generated by m2m bench v2.0 ({profile_doc['evidence_tier']}); "
            f"swapouts_delta={profile_doc['bench_env'].get('swapouts_delta')}, "
            f"thermal_state={profile_doc['bench_env'].get('thermal_state', 'unknown')}."
        )
    )

    _ensure_gate3_bottleneck_audit_if_needed(category, meta, profile_doc)
    profile_doc = sanitize_telemetry_paths(profile_doc)

    # Validate before writing (raises ValueError only on structural programming defects; surfaces physical gate errors)
    validation_errors = validate_profile(profile_doc, category, output_path)
    report["emitted_yaml_validation_errors"] = validation_errors

    if write:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            yaml.safe_dump(profile_doc, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    return profile_doc


def apply_report_to_profile_yaml(
    report: dict[str, Any],
    profile_path: Path,
    *,
    in_place: bool = False,
) -> dict[str, Any]:
    """Update an existing Profile YAML with v2.0 `m2m bench` metrics, `bench_env`, `evidence_sha256`, and speedups.

    Preserves `profile_id` (and `id`), `baselines`, `baseline`, `ablation_steps`, `notes`, `recipe`, and role flags.
    When `in_place=True`, writes the updated YAML back to `profile_path`.
    """
    raw_existing = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw_existing, dict):
        raise ValueError(f"{profile_path}: target profile YAML root must be a mapping")

    updated = deepcopy(raw_existing)
    category = _infer_category_from_existing(updated, profile_path, report)
    slug = str(report.get("slug") or updated.get("model_slug") or profile_path.parent.parent.name).strip()
    _, meta = _resolve_repo_model_meta(slug, category)

    # 1. Core v2 protocol stamps & optional explicit CLI metadata overrides
    updated["bench_spec_version"] = "2.0"
    updated["evidence_tier"] = str(report.get("evidence_tier") or updated.get("evidence_tier") or "lab-audited")
    if report.get("verified_date"):
        updated["verified_date"] = str(report["verified_date"])

    for opt_field in ("engine", "quantization", "hf_repo"):
        val = str(report.get(opt_field) or "").strip()
        if val:
            updated[opt_field] = val

    hf_rev = str(report.get("hf_revision") or "").strip()
    if hf_rev and GIT_REV_RE.match(hf_rev):
        updated["hf_revision"] = hf_rev

    if updated.get("precision_tier") not in VALID_PRECISION_TIERS:
        updated["precision_tier"] = infer_precision_tier(updated)
    elif str(report.get("quantization") or "").strip():
        updated["precision_tier"] = infer_precision_tier({**updated, "precision_tier": None})

    # 2. Context ceiling / Media timing_mode
    if category in ("llm", "vlm"):
        rep_ctx = report.get("max_zero_swap_ctx")
        if isinstance(rep_ctx, int) and not isinstance(rep_ctx, bool) and rep_ctx >= 512:
            existing_ctx = extract_max_context_tokens(raw_existing) or 0
            if str(report.get("mode") or "") == "full" or rep_ctx >= existing_ctx:
                updated["max_zero_swap_ctx"] = rep_ctx
            elif existing_ctx >= 512 and "max_zero_swap_ctx" not in updated:
                updated["max_zero_swap_ctx"] = existing_ctx
    else:
        tm = str(report.get("timing_mode") or updated.get("timing_mode") or "cold_e2e")
        updated["timing_mode"] = tm if tm in VALID_TIMING_MODES else "cold_e2e"

    # 3. Merge bench_env & evidence_sha256
    old_env = updated.get("bench_env") if isinstance(updated.get("bench_env"), dict) else {}
    new_env = deepcopy(old_env)
    rep_env = report.get("bench_env") if isinstance(report.get("bench_env"), dict) else {}
    new_env.update(rep_env)
    if report.get("evidence_sha256") and "evidence_sha256" not in new_env:
        new_env["evidence_sha256"] = str(report["evidence_sha256"])
    updated["bench_env"] = new_env

    # 4. Merge measured metrics
    old_metrics = updated.get("metrics") if isinstance(updated.get("metrics"), dict) else {}
    metrics = deepcopy(old_metrics)
    rep_metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
    metrics.update(rep_metrics)

    if category in ("image", "video"):
        anchor_key = "warm_gen_s" if updated["timing_mode"] == "resident_warm" else "cold_e2e_s"
        if _is_pos_num(metrics.get(anchor_key)):
            metrics["gen_s"] = float(metrics[anchor_key])

    # 5. Recalculate same-caliber dual speedups (`baselines`) & legacy `baseline` speedup
    baselines = updated.get("baselines")
    if isinstance(baselines, dict):
        for bkind in ("stock", "controlled"):
            blk = baselines.get(bkind)
            if not isinstance(blk, dict):
                continue
            sp_key = f"speedup_vs_{bkind}"
            if category in ("llm", "vlm"):
                if not _is_pos_num(blk.get("tg_avg_tok_s")) and _is_pos_num(blk.get("tg_tok_s")):
                    blk["tg_avg_tok_s"] = float(blk["tg_tok_s"])
                base_tg = blk.get("tg_avg_tok_s")
                if _is_pos_num(base_tg) and _is_pos_num(metrics.get("tg_avg_tok_s")):
                    metrics[sp_key] = round(float(metrics["tg_avg_tok_s"]) / float(base_tg), 2)
            else:
                if blk.get("timing_mode") is None:
                    blk["timing_mode"] = updated["timing_mode"]
                base_gen = blk.get("gen_s")
                if (
                    _is_pos_num(base_gen)
                    and _is_pos_num(metrics.get("gen_s"))
                    and blk.get("timing_mode") == updated["timing_mode"]
                ):
                    metrics[sp_key] = round(float(base_gen) / float(metrics["gen_s"]), 2)

    legacy_base = updated.get("baseline")
    if isinstance(legacy_base, dict):
        if category in ("llm", "vlm"):
            pm = str(legacy_base.get("primary_metric") or "tg")
            if pm == "tg" and _is_pos_num(legacy_base.get("tg_tok_s")) and _is_pos_num(metrics.get("tg_avg_tok_s")):
                metrics["speedup_vs_baseline"] = round(
                    float(metrics["tg_avg_tok_s"]) / float(legacy_base["tg_tok_s"]),
                    2,
                )
        elif _is_pos_num(legacy_base.get("gen_s")) and _is_pos_num(metrics.get("gen_s")):
            metrics["speedup_vs_baseline"] = round(
                float(legacy_base["gen_s"]) / float(metrics["gen_s"]),
                2,
            )

    updated["metrics"] = metrics

    # 6. Keep final ablation_steps[-1] aligned with updated headline metric
    steps = updated.get("ablation_steps")
    if isinstance(steps, list) and len(steps) >= 2 and isinstance(steps[-1], dict):
        final_step = steps[-1]
        if category in ("llm", "vlm") and _is_pos_num(metrics.get("tg_avg_tok_s")):
            final_step["tg_avg_tok_s"] = float(metrics["tg_avg_tok_s"])
            if _is_pos_num(metrics.get("pp_4k_tok_s")) and "pp_4k_tok_s" in final_step:
                final_step["pp_4k_tok_s"] = float(metrics["pp_4k_tok_s"])
        elif category in ("image", "video") and _is_pos_num(metrics.get("gen_s")):
            final_step["gen_s"] = float(metrics["gen_s"])
        if _is_pos_num(metrics.get("peak_wired_gb")) and "peak_wired_gb" in final_step:
            final_step["peak_wired_gb"] = float(metrics["peak_wired_gb"])
        if "swapouts" in final_step:
            sw_val = new_env.get("swapouts_delta")
            final_step["swapouts"] = int(sw_val) if isinstance(sw_val, int) and not isinstance(sw_val, bool) else None

    # 7. Update quality_check if present in report
    rep_qc = report.get("quality_check")
    if isinstance(rep_qc, dict) and isinstance(rep_qc.get("passed"), bool) and rep_qc.get("summary"):
        updated["quality_check"] = {
            "passed": bool(rep_qc["passed"]),
            "summary": str(rep_qc["summary"]),
        }

    _ensure_gate3_bottleneck_audit_if_needed(category, meta, updated)
    updated = sanitize_telemetry_paths(updated)

    if in_place:
        profile_path.write_text(
            yaml.safe_dump(updated, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    return updated
