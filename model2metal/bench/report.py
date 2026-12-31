"""Telemetry path sanitization, raw JSONL SHA256 archiving, and v2.0 Profile YAML emission & in-place update."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any
import uuid

import yaml

from ..engines import infer_engine_id, resolve_effective_omlx_settings_and_recipe
from ..hardware import normalize_chip_family
from ..registry import load_registry, resolve_profile_quant_quality
from ..roofline import compute_profile_roofline
from ..schema import (
    COPILOT_MAX_WORKING_SET_GIB,
    FORBIDDEN_INTERNAL_TERMS,
    GIT_REV_RE,
    HEX_SHA256_RE,
    SLUG_RE,
    VALID_CATEGORIES,
    VALID_MODES,
    VALID_PRECISION_TIERS,
    VALID_ROLE_TAGS,
    VALID_TIMING_MODES,
    classify_multitask_headroom,
    classify_usability_tier,
    compute_usable_context,
    extract_max_context_tokens,
    extract_server_ctx_limit_from_recipe_or_cmd,
    extract_splash_max_memory_mib,
    infer_precision_tier,
    interpolate_memory_budget_gib,
    is_preallocated_or_capped_ctx_profile,
    resolve_effective_working_set_gib,
    validate_ocp_gates,
    validate_profile,
)

_V3_DERIVED_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "usable_ctx",
    "copilot_usable_ctx",
    "quality_ctx_cap",
    "quality_ctx_source",
    "recommended_max_input_tokens",
    "ctx_tier",
    "headroom_tier",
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


def _fsync_file(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_commit_file_batch(staged_to_final: list[tuple[Path, Path]]) -> list[Path]:
    """Atomically commit `N >= 1` pre-validated staged files with `.bak` rollback and new-file unlink on failure."""
    if not staged_to_final:
        return []
    pairs = [(Path(src), Path(dst)) for src, dst in staged_to_final]
    for src, dst in pairs:
        if not src.exists():
            raise FileNotFoundError(f"staged file does not exist: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)

    tx_id = f"{os.getpid()}_{int(time.time() * 1_000_000)}_{uuid.uuid4().hex[:8]}"
    existed_before: list[bool] = [dst.exists() for _, dst in pairs]
    bak_paths: list[Path | None] = []
    tx_manifest_path: Path | None = None

    try:
        for idx, (_, dst) in enumerate(pairs):
            if existed_before[idx]:
                bak = dst.parent / f".{dst.name}.{tx_id}.bak"
                shutil.copy2(dst, bak)
                _fsync_file(bak)
                bak_paths.append(bak)
            else:
                bak_paths.append(None)

        if len(pairs) > 1:
            tx_manifest_path = pairs[0][1].parent / f".m2m_tx.{tx_id}.json"
            manifest = {
                "tx_id": tx_id,
                "entries": [
                    {
                        "dst": str(dst),
                        "bak": str(bak_paths[idx]) if bak_paths[idx] is not None else None,
                        "existed_before": existed_before[idx],
                    }
                    for idx, (_, dst) in enumerate(pairs)
                ],
            }
            tx_manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            _fsync_file(tx_manifest_path)
    except BaseException:
        for bak in bak_paths:
            if bak is not None:
                bak.unlink(missing_ok=True)
        if tx_manifest_path is not None:
            tx_manifest_path.unlink(missing_ok=True)
        for src, _ in pairs:
            src.unlink(missing_ok=True)
        raise

    replaced_indices: list[int] = []
    try:
        for idx, (src, dst) in enumerate(pairs):
            os.replace(src, dst)
            replaced_indices.append(idx)
    except BaseException:
        for r_idx in reversed(replaced_indices):
            _, dst_r = pairs[r_idx]
            if existed_before[r_idx]:
                bak_r = bak_paths[r_idx]
                if bak_r is not None and bak_r.exists():
                    try:
                        os.replace(bak_r, dst_r)
                    except OSError:
                        pass
            else:
                try:
                    dst_r.unlink(missing_ok=True)
                except OSError:
                    pass
        for src, _ in pairs:
            try:
                src.unlink(missing_ok=True)
            except OSError:
                pass
        for bak in bak_paths:
            if bak is not None:
                try:
                    bak.unlink(missing_ok=True)
                except OSError:
                    pass
        if tx_manifest_path is not None:
            try:
                tx_manifest_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    for bak in bak_paths:
        if bak is not None:
            bak.unlink(missing_ok=True)
    if tx_manifest_path is not None:
        tx_manifest_path.unlink(missing_ok=True)
    return [dst for _, dst in pairs]


def recover_interrupted_commits(directory: Path) -> list[Path]:
    """Recover any interrupted multi-file `atomic_commit_file_batch` transactions in `directory`."""
    d = Path(directory)
    if not d.is_dir():
        return []
    recovered: list[Path] = []
    for tx_file in sorted(d.glob(".m2m_tx.*.json")):
        try:
            payload = json.loads(tx_file.read_text(encoding="utf-8"))
        except Exception:
            tx_file.unlink(missing_ok=True)
            continue
        entries = payload.get("entries") if isinstance(payload, dict) else None
        if isinstance(entries, list):
            for ent in entries:
                if not isinstance(ent, dict) or not ent.get("dst"):
                    continue
                dst = Path(str(ent["dst"]))
                existed = bool(ent.get("existed_before"))
                bak_raw = ent.get("bak")
                bak = Path(str(bak_raw)) if bak_raw else None
                if existed and bak is not None and bak.exists():
                    os.replace(bak, dst)
                    recovered.append(dst)
                elif not existed:
                    dst.unlink(missing_ok=True)
                    recovered.append(dst)
                if bak is not None:
                    bak.unlink(missing_ok=True)
        tx_file.unlink(missing_ok=True)
    return recovered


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
            spec_ver = str(profile_doc.get("bench_spec_version") or "2.0")
            profile_doc["bottleneck_audit"] = {
                "roofline_pct": round(float(pct), 1),
                "status": "measured_below_60pct_ceiling",
                "summary": (
                    f"Measured {float(pct):.1f}% of theoretical silicon ceiling via m2m bench v{spec_ver}; "
                    "recorded for multi-engine kernel bottleneck audit."
                ),
            }
    except Exception:
        pass


def _is_in_repo_models_dir(path: Path) -> bool:
    parts = path.resolve().parts
    for idx, part in enumerate(parts):
        if part == "models" and idx + 1 < len(parts) and parts[idx + 1] in VALID_CATEGORIES:
            return True
    return False


def _call_validate_profile(
    profile_doc: dict[str, Any],
    category: str,
    path: Path,
    *,
    meta: dict[str, Any] | None = None,
    resolved_qq: dict[str, Any] | None = None,
) -> list[str]:
    sig = inspect.signature(validate_profile)
    kwargs: dict[str, Any] = {}
    if "meta" in sig.parameters:
        kwargs["meta"] = meta
    if "resolved_qq" in sig.parameters:
        kwargs["resolved_qq"] = resolved_qq
    return validate_profile(profile_doc, category, path, **kwargs)


def _call_validate_ocp_gates(
    profile_doc: dict[str, Any],
    category: str,
    path: Path,
    *,
    meta: dict[str, Any] | None = None,
    resolved_qq: dict[str, Any] | None = None,
) -> list[str]:
    sig = inspect.signature(validate_ocp_gates)
    kwargs: dict[str, Any] = {}
    if "meta" in sig.parameters:
        kwargs["meta"] = meta
    if "resolved_qq" in sig.parameters:
        kwargs["resolved_qq"] = resolved_qq
    return validate_ocp_gates(profile_doc, category, path, **kwargs)


def _resolve_report_spec_version(
    report: dict[str, Any],
    spec_version: str | None,
) -> str:
    raw = report.get("bench_spec_version")
    rep_spec = str(raw).strip() if (raw is not None and str(raw).strip()) else "2.0"
    if rep_spec not in ("2.0", "3.0"):
        raise ValueError(f"Unsupported report bench_spec_version '{rep_spec}' (expected '2.0' or '3.0')")
    if spec_version is not None and str(spec_version).strip():
        req = str(spec_version).strip()
        if req != rep_spec:
            raise ValueError(
                f"Requested spec_version='{req}' disagrees with report bench_spec_version='{rep_spec}'"
            )
    return rep_spec


def _enforce_v3_write_and_anti_downgrade_guards(
    report: dict[str, Any],
    target_path: Path,
    rep_spec: str,
    *,
    existing_doc: dict[str, Any] | None = None,
) -> None:
    rep_mode = str(report.get("mode") or "").strip().lower()
    if rep_spec == "3.0":
        if rep_mode != "full":
            raise ValueError(
                f"Refusing to emit/update v3.0 profile '{target_path}' from non-full report (mode={report.get('mode')!r}); "
                "v3.0 profiles strictly require mode='full'"
            )
        if report.get("remote_diagnostic") is True:
            raise ValueError(
                f"Refusing to emit/update certified v3.0 profile '{target_path}' from remote_diagnostic report"
            )

    ex = existing_doc
    if ex is None and target_path.is_file():
        try:
            loaded = yaml.safe_load(target_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ex = loaded
        except Exception:
            ex = None

    if isinstance(ex, dict) and str(ex.get("bench_spec_version") or "").strip() == "3.0":
        if rep_mode != "full":
            raise ValueError(
                f"Refusing to overwrite existing v3.0 profile '{target_path}' with mode={report.get('mode')!r} report"
            )
        if rep_spec != "3.0":
            raise ValueError(
                f"Refusing to downgrade existing v3.0 profile '{target_path}' with bench_spec_version='{rep_spec}' report"
            )


def _apply_v3_derived_fields_and_engine_locks(
    profile_doc: dict[str, Any],
    report: dict[str, Any],
    category: str,
    meta: dict[str, Any],
    *,
    is_formal: bool,
) -> dict[str, Any] | None:
    """Clear & recompute v3.0 derived top-level keys and apply engine-specific recipe/context locks."""
    for dk in _V3_DERIVED_TOP_LEVEL_KEYS:
        profile_doc.pop(dk, None)

    resolved_qq: dict[str, Any] | None = None
    if isinstance(meta.get("quant_quality"), dict) and meta["quant_quality"]:
        try:
            resolved_qq = resolve_profile_quant_quality(meta, profile_doc)
        except Exception:
            resolved_qq = None

    ram_gb = int(profile_doc.get("ram_gb") or 24)
    if category in ("image", "video"):
        hr = classify_multitask_headroom(profile_doc, ram_gb, category)
        profile_doc["headroom_tier"] = hr["headroom_tier"]
        return resolved_qq

    # Validate launch_cmd / recipe flags for duplicate or conflicting context / memory flags
    rec = profile_doc.get("recipe") if isinstance(profile_doc.get("recipe"), dict) else {}
    launch_cmd = str(rec.get("launch_cmd") or "").strip()
    recipe_ctx = extract_server_ctx_limit_from_recipe_or_cmd(launch_cmd, rec, profile=profile_doc)
    recipe_mem_mib = extract_splash_max_memory_mib(launch_cmd, rec)

    engine_id = infer_engine_id(str(profile_doc.get("engine") or ""), rec)
    eng_low = str(profile_doc.get("engine") or "").lower()
    cmd_low = launch_cmd.lower()
    is_explicit_omlx = bool(
        engine_id == "omlx"
        and (
            "omlx" in eng_low
            or "omlx" in cmd_low
            or bool(rec.get("omlx_recipe"))
            or isinstance(rec.get("flags"), dict)
            and any(k in rec["flags"] for k in ("max_context_window", "dflash_draft_quant_bits", "turboquant_kv"))
        )
    )
    benv = profile_doc.get("bench_env") if isinstance(profile_doc.get("bench_env"), dict) else {}
    tested_ctx_raw = report.get("tested_server_ctx_limit")
    tested_ctx = (
        int(tested_ctx_raw)
        if isinstance(tested_ctx_raw, int) and not isinstance(tested_ctx_raw, bool) and tested_ctx_raw > 0
        else None
    )
    tested_mem_raw = report.get("tested_max_memory_mib")
    tested_mem = (
        int(tested_mem_raw)
        if isinstance(tested_mem_raw, int) and not isinstance(tested_mem_raw, bool) and tested_mem_raw > 0
        else None
    )

    is_daily_primary = bool(
        profile_doc.get("tier_recommended") is True or profile_doc.get("role_tag") == "daily-best"
    )
    ctx_info = compute_usable_context(profile_doc, meta, resolved_qq, ram_gb=ram_gb)

    if is_explicit_omlx:
        eff_tested = tested_ctx or recipe_ctx or profile_doc.get("max_zero_swap_ctx")
        if isinstance(eff_tested, int) and not isinstance(eff_tested, bool) and eff_tested > 0:
            benv["tested_server_ctx_limit"] = int(eff_tested)
        lock_mode = "copilot" if is_daily_primary else "dedicated"
        if is_daily_primary and ctx_info["copilot_usable_ctx"] is None and is_formal:
            raise ValueError(
                "oMLX daily-best v3.0 profile has no copilot_usable_ctx within copilot working-set budget"
            )
        omlx_res = resolve_effective_omlx_settings_and_recipe(
            profile_doc,
            usage_mode=lock_mode,
            ram_gb=ram_gb,
            meta=meta,
            allow_manual_fallback_ctx=not is_formal,
        )
        rec = dict(rec)
        rec["omlx_recipe"] = omlx_res["omlx_recipe"]
        eff_locked = omlx_res.get("effective_ctx")
        if isinstance(eff_locked, int) and eff_locked > 0:
            flags = dict(rec.get("flags") or {}) if isinstance(rec.get("flags"), dict) else {}
            flags["max_context_window"] = int(eff_locked)
            rec["flags"] = flags
            if launch_cmd:
                # Clamp any explicit --max-context in oMLX launch_cmd downward so CLI/flags/omlx_recipe agree
                def _clamp_omlx_cmd_ctx(m: re.Match[str]) -> str:
                    cur = int(m.group(2))
                    return f"{m.group(1)}{int(eff_locked)}" if cur > int(eff_locked) else m.group(0)

                rec["launch_cmd"] = re.sub(
                    r"((?<!\S)(?:-c|--ctx-size|--max-context|--max-model-len|--context-length)(?:=|\s+))(\d+)\b",
                    _clamp_omlx_cmd_ctx,
                    launch_cmd,
                )
        profile_doc["recipe"] = rec
        # Recompute usable_ctx after locking oMLX recipe window
        ctx_info = compute_usable_context(profile_doc, meta, resolved_qq, ram_gb=ram_gb)
    else:
        # Never inject omlx_recipe or oMLX-only tested_server_ctx_limit into non-oMLX engines (incl. mlx-lm)
        benv.pop("tested_server_ctx_limit", None)
        if engine_id == "mlx-lm":
            rec.pop("omlx_recipe", None)
            profile_doc["recipe"] = rec
        elif is_preallocated_or_capped_ctx_profile(profile_doc):
            rec.pop("omlx_recipe", None)
            profile_doc["recipe"] = rec
            max_z_ctx = profile_doc.get("max_zero_swap_ctx")
            if is_formal and recipe_ctx is None and tested_ctx is not None:
                raise ValueError(
                    f"Preallocated engine '{engine_id}' v3.0 profile must declare explicit context window "
                    f"matching tested_server_ctx_limit={tested_ctx}"
                )
            if recipe_ctx is not None and tested_ctx is not None and recipe_ctx != tested_ctx:
                raise ValueError(
                    f"Preallocated engine '{engine_id}' recipe context ({recipe_ctx}) must equal "
                    f"report tested_server_ctx_limit ({tested_ctx})"
                )
            if (
                recipe_ctx is not None
                and isinstance(max_z_ctx, int)
                and not isinstance(max_z_ctx, bool)
                and recipe_ctx < max_z_ctx
            ):
                raise ValueError(
                    f"Preallocated engine '{engine_id}' recipe context ({recipe_ctx}) must be >= "
                    f"max_zero_swap_ctx ({max_z_ctx})"
                )
            if engine_id == "splash" and (tested_mem is not None or recipe_mem_mib is not None):
                if recipe_mem_mib != tested_mem:
                    raise ValueError(
                        f"Splash recipe --max-memory ({recipe_mem_mib} MiB) must equal "
                        f"report tested_max_memory_mib ({tested_mem} MiB)"
                    )
            if is_daily_primary:
                chk_cands = [
                    x
                    for x in (recipe_ctx, max_z_ctx)
                    if isinstance(x, int) and not isinstance(x, bool) and x > 0
                ]
                check_ctx = min(chk_cands) if chk_cands else ctx_info["usable_ctx"]
                ws_check = resolve_effective_working_set_gib(profile_doc, ram_gb, target_ctx=check_ctx)
                copilot_cap = interpolate_memory_budget_gib(COPILOT_MAX_WORKING_SET_GIB, ram_gb)
                if (
                    bool(profile_doc.get("requires_sudo"))
                    or ws_check is None
                    or ws_check > copilot_cap + 1e-9
                ):
                    raise ValueError(
                        f"Preallocated daily-best v3.0 profile working set ({ws_check} GiB at ctx={check_ctx}) "
                        f"exceeds copilot budget ({copilot_cap} GiB); run independent reduced-window c_cop Full benchmark"
                    )

    hr_target_ctx = (
        (ctx_info["copilot_usable_ctx"] or ctx_info["usable_ctx"])
        if is_daily_primary
        else ctx_info["usable_ctx"]
    )
    hr = classify_multitask_headroom(profile_doc, ram_gb, category, target_ctx=hr_target_ctx)

    profile_doc["usable_ctx"] = ctx_info["usable_ctx"]
    profile_doc["copilot_usable_ctx"] = ctx_info["copilot_usable_ctx"]
    profile_doc["quality_ctx_cap"] = ctx_info["quality_ctx_cap"]
    profile_doc["quality_ctx_source"] = ctx_info["quality_ctx_source"]
    profile_doc["recommended_max_input_tokens"] = ctx_info["recommended_max_input_tokens"]
    profile_doc["ctx_tier"] = ctx_info["ctx_tier"]
    profile_doc["headroom_tier"] = hr["headroom_tier"]

    if ctx_info["ctx_tier"] == "L1_constrained_16k":
        if is_daily_primary and is_formal:
            raise ValueError(
                "v3.0 L1_constrained_16k profile cannot claim daily-best / tier_recommended"
            )
        profile_doc["recommended"] = False
        profile_doc["tier_recommended"] = False

    profile_doc["bench_env"] = benv
    return resolved_qq


def _verify_formal_commit_gates(
    profile_doc: dict[str, Any],
    report: dict[str, Any],
    category: str,
    target_path: Path,
    *,
    meta: dict[str, Any],
    resolved_qq: dict[str, Any] | None,
    repo_root: Path | None,
    raw_jsonl_bytes: bytes | None,
    raw_jsonl_path: Path | None,
    target_existed: bool,
) -> None:
    """Enforce full formal commit verification before atomic file replacement."""
    benv = profile_doc.get("bench_env") if isinstance(profile_doc.get("bench_env"), dict) else {}
    doc_sha = str(benv.get("evidence_sha256") or "").strip()
    rep_sha = str(report.get("evidence_sha256") or "").strip()

    if raw_jsonl_bytes is not None:
        if not raw_jsonl_bytes.strip():
            raise ValueError("Formal commit requires non-empty raw JSONL evidence")
        actual_sha = hashlib.sha256(raw_jsonl_bytes).hexdigest()
        if rep_sha and actual_sha != rep_sha:
            raise ValueError(f"Sanitized JSONL SHA256 ({actual_sha}) disagrees with report evidence_sha256 ({rep_sha})")
        if doc_sha and actual_sha != doc_sha:
            raise ValueError(f"Sanitized JSONL SHA256 ({actual_sha}) disagrees with YAML bench_env.evidence_sha256 ({doc_sha})")
    elif raw_jsonl_path is not None:
        if not raw_jsonl_path.is_file() or raw_jsonl_path.stat().st_size == 0:
            raise ValueError(f"Formal commit raw JSONL evidence missing or empty: {raw_jsonl_path}")
        raw_bytes = raw_jsonl_path.read_bytes()
        raw_text = raw_bytes.decode("utf-8")
        cleaned_lines = [sanitize_telemetry_paths(json.loads(ln)) for ln in raw_text.splitlines() if ln.strip()]
        _, clean_sha = serialize_sanitized_jsonl(cleaned_lines)
        disk_sha = hashlib.sha256(raw_bytes).hexdigest()
        if rep_sha and rep_sha not in (disk_sha, clean_sha):
            raise ValueError(f"raw_jsonl_path SHA256 disagrees with report evidence_sha256 ({rep_sha})")
        if doc_sha and doc_sha not in (disk_sha, clean_sha):
            raise ValueError(f"raw_jsonl_path SHA256 disagrees with YAML bench_env.evidence_sha256 ({doc_sha})")

    if str(profile_doc.get("bench_spec_version") or "") == "3.0":
        if not HEX_SHA256_RE.match(doc_sha):
            raise ValueError("Formal v3.0 commit requires valid 64-hex bench_env.evidence_sha256")
        if rep_sha and doc_sha != rep_sha:
            raise ValueError("YAML bench_env.evidence_sha256 disagrees with report evidence_sha256")

    schema_errs = _call_validate_profile(profile_doc, category, target_path, meta=meta, resolved_qq=resolved_qq)
    ocp_errs = _call_validate_ocp_gates(profile_doc, category, target_path, meta=meta, resolved_qq=resolved_qq)
    if schema_errs or ocp_errs:
        raise ValueError(
            "Formal commit rejected by schema/OCP validation: " + "; ".join(schema_errs + ocp_errs)
        )

    in_models = _is_in_repo_models_dir(target_path)
    if in_models or repo_root is not None:
        from ..certify import certify_profile

        pid = str(profile_doc.get("profile_id") or target_path.stem)
        slug = str(profile_doc.get("model_slug") or report.get("slug") or meta.get("slug") or "").strip()
        with tempfile.TemporaryDirectory(prefix="m2m_cert_stage_") as td:
            cert_dir = Path(td)
            staged_yaml = cert_dir / f"{pid}.yaml"
            staged_yaml.write_text(
                yaml.safe_dump(profile_doc, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            staged_rep = cert_dir / f"{pid}.report.json"
            staged_rep.write_text(
                json.dumps(sanitize_telemetry_paths(report), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            cert = certify_profile(
                staged_yaml,
                repo_root=repo_root,
                slug=slug or None,
                category=category,
                in_place=target_existed,
            )
            if not cert.get("passed", False):
                raise ValueError(
                    f"Formal commit rejected by certify_profile: {'; '.join(cert.get('errors') or ['unknown'])}"
                )


def _atomic_write_text_file(target_path: Path, text: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    staged = target_path.parent / f".{target_path.name}.{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp"
    try:
        staged.write_text(text, encoding="utf-8")
        atomic_commit_file_batch([(staged, target_path)])
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def emit_candidate_profile_yaml(
    report: dict[str, Any],
    output_path: Path,
    *,
    repo_root: Path | None = None,
    write: bool = True,
    spec_version: str | None = None,
    strict: bool = False,
    raw_jsonl_bytes: bytes | None = None,
    raw_jsonl_path: Path | None = None,
) -> dict[str, Any]:
    """Build (and optionally atomically write) a schema-valid v2.0/v3.0 candidate Profile YAML from a benchmark report."""
    output_path = Path(output_path)
    rep_spec = _resolve_report_spec_version(report, spec_version)
    target_existed = output_path.is_file()
    _enforce_v3_write_and_anti_downgrade_guards(report, output_path, rep_spec)
    is_formal = bool(strict or target_existed or _is_in_repo_models_dir(output_path))

    slug = str(report.get("slug") or "unknown-model").strip()
    raw_cat = str(report.get("category") or "llm").strip().lower()
    category, meta = _resolve_repo_model_meta(slug, raw_cat, repo_root=repo_root)
    if raw_cat in ("image", "video") and category not in ("image", "video"):
        category = raw_cat

    pid = _normalize_profile_id_for_path(output_path, fallback="candidate-v3" if rep_spec == "3.0" else "candidate-v2")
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
        "bench_spec_version": rep_spec,
        "evidence_tier": str(report.get("evidence_tier") or ("lab-audited" if str(report.get("mode") or "") == "full" else "standard")),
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

    req_role = str(report.get("role_tag") or "").strip()
    if req_role and req_role in VALID_ROLE_TAGS:
        profile_doc["role_tag"] = req_role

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

    benv_copy = deepcopy(
        report.get("bench_env") or {"swapouts_delta": None, "thermal_state": "unknown", "telemetry_valid": False}
    )
    if report.get("evidence_sha256") and "evidence_sha256" not in benv_copy:
        benv_copy["evidence_sha256"] = str(report["evidence_sha256"])
    profile_doc["bench_env"] = benv_copy
    profile_doc["metrics"] = deepcopy(report.get("metrics") or {})

    qc = report.get("quality_check")
    if isinstance(qc, dict) and isinstance(qc.get("passed"), bool) and qc.get("summary"):
        profile_doc["quality_check"] = {"passed": qc["passed"], "summary": str(qc["summary"])}
    else:
        profile_doc["quality_check"] = {
            "passed": True,
            "summary": f"m2m bench v{rep_spec} automated runtime verification passed",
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
            f"Generated by m2m bench v{rep_spec} ({profile_doc['evidence_tier']}); "
            f"swapouts_delta={profile_doc['bench_env'].get('swapouts_delta')}, "
            f"thermal_state={profile_doc['bench_env'].get('thermal_state', 'unknown')}."
        )
    )

    resolved_qq: dict[str, Any] | None = None
    if rep_spec == "3.0":
        resolved_qq = _apply_v3_derived_fields_and_engine_locks(
            profile_doc,
            report,
            category,
            meta,
            is_formal=is_formal,
        )

    _ensure_gate3_bottleneck_audit_if_needed(category, meta, profile_doc)
    profile_doc = sanitize_telemetry_paths(profile_doc)

    if is_formal:
        _verify_formal_commit_gates(
            profile_doc,
            report,
            category,
            output_path,
            meta=meta,
            resolved_qq=resolved_qq,
            repo_root=repo_root,
            raw_jsonl_bytes=raw_jsonl_bytes,
            raw_jsonl_path=raw_jsonl_path,
            target_existed=target_existed,
        )
        report["emitted_yaml_validation_errors"] = []
    else:
        validation_errors = _call_validate_profile(profile_doc, category, output_path, meta=meta, resolved_qq=resolved_qq)
        report["emitted_yaml_validation_errors"] = validation_errors

    if write:
        _atomic_write_text_file(
            output_path,
            yaml.safe_dump(profile_doc, sort_keys=False, allow_unicode=True),
        )
    return profile_doc


def apply_report_to_profile_yaml(
    report: dict[str, Any],
    profile_path: Path,
    *,
    in_place: bool = False,
    repo_root: Path | None = None,
    spec_version: str | None = None,
    strict: bool = False,
    raw_jsonl_bytes: bytes | None = None,
    raw_jsonl_path: Path | None = None,
) -> dict[str, Any]:
    """Update an existing Profile YAML with v2.0/v3.0 `m2m bench` metrics, `bench_env`, `evidence_sha256`, and speedups.

    Preserves `profile_id` (and `id`), `baselines`, `baseline`, `ablation_steps`, `notes`, `recipe`, and role flags.
    Blocks downgrading or overwriting an existing v3.0 YAML with a non-full or non-v3.0 report.
    When `in_place=True`, atomically commits via `atomic_commit_file_batch`.
    """
    profile_path = Path(profile_path)
    raw_existing = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    if not isinstance(raw_existing, dict):
        raise ValueError(f"{profile_path}: target profile YAML root must be a mapping")

    rep_spec = _resolve_report_spec_version(report, spec_version)
    _enforce_v3_write_and_anti_downgrade_guards(
        report,
        profile_path,
        rep_spec,
        existing_doc=raw_existing,
    )

    updated = deepcopy(raw_existing)
    category = _infer_category_from_existing(updated, profile_path, report)
    slug = str(report.get("slug") or updated.get("model_slug") or profile_path.parent.parent.name).strip()
    _, meta = _resolve_repo_model_meta(slug, category, repo_root=repo_root)
    is_full = str(report.get("mode") or "").strip().lower() == "full"

    # 1. Core protocol stamps & optional explicit CLI metadata overrides
    updated["bench_spec_version"] = rep_spec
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

    req_role = str(report.get("role_tag") or "").strip()
    if req_role and req_role in VALID_ROLE_TAGS:
        updated["role_tag"] = req_role

    if updated.get("precision_tier") not in VALID_PRECISION_TIERS:
        updated["precision_tier"] = infer_precision_tier(updated)
    elif str(report.get("quantization") or "").strip():
        updated["precision_tier"] = infer_precision_tier({**updated, "precision_tier": None})

    # 2. Context ceiling / Media timing_mode
    if category in ("llm", "vlm"):
        rep_ctx = report.get("max_zero_swap_ctx")
        if rep_spec == "3.0" or is_full:
            if isinstance(rep_ctx, int) and not isinstance(rep_ctx, bool) and rep_ctx >= 512:
                updated["max_zero_swap_ctx"] = rep_ctx
            else:
                updated.pop("max_zero_swap_ctx", None)
        elif isinstance(rep_ctx, int) and not isinstance(rep_ctx, bool) and rep_ctx >= 512:
            existing_ctx = extract_max_context_tokens(raw_existing) or 0
            if rep_ctx >= existing_ctx:
                updated["max_zero_swap_ctx"] = rep_ctx
            elif existing_ctx >= 512 and "max_zero_swap_ctx" not in updated:
                updated["max_zero_swap_ctx"] = existing_ctx
    else:
        tm = str(report.get("timing_mode") or updated.get("timing_mode") or "cold_e2e")
        updated["timing_mode"] = tm if tm in VALID_TIMING_MODES else "cold_e2e"
        updated.pop("max_zero_swap_ctx", None)

    # 3. Replace (on v3.0 / full) or merge bench_env & evidence_sha256
    rep_env = report.get("bench_env") if isinstance(report.get("bench_env"), dict) else {}
    if rep_spec == "3.0" or (is_full and rep_env):
        new_env = deepcopy(rep_env)
    else:
        old_env = updated.get("bench_env") if isinstance(updated.get("bench_env"), dict) else {}
        new_env = deepcopy(old_env)
        new_env.update(rep_env)
    if report.get("evidence_sha256") and "evidence_sha256" not in new_env:
        new_env["evidence_sha256"] = str(report["evidence_sha256"])
    updated["bench_env"] = new_env

    # 4. Replace (on v3.0 / full) or merge measured metrics cleanly
    rep_metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
    if rep_spec == "3.0" or (is_full and rep_metrics):
        metrics = deepcopy(rep_metrics)
    else:
        old_metrics = updated.get("metrics") if isinstance(updated.get("metrics"), dict) else {}
        metrics = deepcopy(old_metrics)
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

    # 8. Clear and recompute v3.0 derived keys & engine recipe locks
    resolved_qq: dict[str, Any] | None = None
    if rep_spec == "3.0":
        resolved_qq = _apply_v3_derived_fields_and_engine_locks(
            updated,
            report,
            category,
            meta,
            is_formal=True,
        )
    else:
        for dk in _V3_DERIVED_TOP_LEVEL_KEYS:
            updated.pop(dk, None)

    _ensure_gate3_bottleneck_audit_if_needed(category, meta, updated)
    updated = sanitize_telemetry_paths(updated)

    if strict or (rep_spec == "3.0" and (in_place or _is_in_repo_models_dir(profile_path) or repo_root is not None)):
        _verify_formal_commit_gates(
            updated,
            report,
            category,
            profile_path,
            meta=meta,
            resolved_qq=resolved_qq,
            repo_root=repo_root,
            raw_jsonl_bytes=raw_jsonl_bytes,
            raw_jsonl_path=raw_jsonl_path,
            target_existed=True,
        )

    if in_place:
        _atomic_write_text_file(
            profile_path,
            yaml.safe_dump(updated, sort_keys=False, allow_unicode=True),
        )
    return updated


def stage_and_commit_bench_outputs(
    report: dict[str, Any],
    *,
    jsonl_bytes: bytes | None = None,
    raw_jsonl_path: Path | None = None,
    out_path: Path | None = None,
    emit_yaml_path: Path | None = None,
    update_profile_path: Path | None = None,
    repo_root: Path | None = None,
    spec_version: str | None = None,
    strict_yaml: bool = False,
) -> dict[str, Any]:
    """Stage `.jsonl`, `.report.json`, and `.yaml` together, validate all formal gates, and atomically commit."""
    tx_tag = f"{os.getpid()}_{int(time.time() * 1_000_000)}_{uuid.uuid4().hex[:8]}"
    staged_pairs: list[tuple[Path, Path]] = []
    created_staged: list[Path] = []

    def _make_staged(dst: Path) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        st = dst.parent / f".{dst.name}.{tx_tag}.tmp"
        created_staged.append(st)
        return st

    try:
        if raw_jsonl_path is not None and jsonl_bytes is not None:
            st_jsonl = _make_staged(raw_jsonl_path)
            st_jsonl.write_bytes(jsonl_bytes)
            staged_pairs.append((st_jsonl, raw_jsonl_path))

        if emit_yaml_path is not None:
            emitted = emit_candidate_profile_yaml(
                report,
                emit_yaml_path,
                repo_root=repo_root,
                write=False,
                spec_version=spec_version,
                strict=strict_yaml,
                raw_jsonl_bytes=jsonl_bytes,
                raw_jsonl_path=raw_jsonl_path,
            )
            report["emitted_profile_id"] = emitted.get("profile_id")
            st_emit = _make_staged(emit_yaml_path)
            st_emit.write_text(
                yaml.safe_dump(emitted, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            staged_pairs.append((st_emit, emit_yaml_path))

        if update_profile_path is not None:
            rep_spec_eff = str(report.get("bench_spec_version") or "2.0").strip()
            updated = apply_report_to_profile_yaml(
                report,
                update_profile_path,
                in_place=False,
                repo_root=repo_root,
                spec_version=spec_version,
                strict=(strict_yaml or rep_spec_eff == "3.0"),
                raw_jsonl_bytes=jsonl_bytes,
                raw_jsonl_path=raw_jsonl_path,
            )
            report["updated_profile_id"] = updated.get("profile_id")
            st_upd = _make_staged(update_profile_path)
            st_upd.write_text(
                yaml.safe_dump(updated, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            staged_pairs.append((st_upd, update_profile_path))

        if out_path is not None:
            clean_rep = sanitize_telemetry_paths(report)
            st_out = _make_staged(out_path)
            st_out.write_text(
                json.dumps(clean_rep, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            staged_pairs.append((st_out, out_path))

        if staged_pairs:
            atomic_commit_file_batch(staged_pairs)
    except BaseException:
        for st in created_staged:
            try:
                st.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    return report
