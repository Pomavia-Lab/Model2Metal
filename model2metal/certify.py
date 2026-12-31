"""M2M-OCP Two-Layer Automated Certification Engine (`m2m certify`).

Implements White-Box Two-Layer Automated Verification for Model2Metal v2:
1. Layer 1 (`certify_profile`): Single-Profile 5-Gate Certification
   - Gate 1: Physical Reality & Supply-Chain Reproducibility
   - Gate 2: Intelligence & Media Fidelity (runtime telemetry + two-layer `quant_quality`)
   - Gate 3: SKU-Calibrated Roofline Squeeze & Occam's Razor (`ablation_steps`)
   - Gate 4: Recommendation Anti-Gaming Sanity (`daily-best` / `tier_recommended`)
   - Gate 5: 4D Same-Track Fair Evolution `(chip_family, ram_gb, precision_tier, requires_sudo)`
2. Layer 2 (`certify_machine` & `certify_all_machines`):
   - 100% Tri-State Grand-Slam Machine Certification (`admitted` + `measured_rejected` +
     `physically_infeasible` == 100% of repository models, 0 overlaps, 0 blind spots)
   - Scenario C Incremental New-Model Radar (`--machine --all --incremental-model <slug>`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import yaml

from .engines import resolve_profile_weights
from .hardware import normalize_chip_family, recommend_wired_limits_mb
from .registry import (
    ModelRecord,
    _attach_quant_quality,
    find_repo_root,
    install_disk_gb,
    load_registry,
    load_yaml_safe,
    resolve_profile_quant_quality,
)
from .roofline import compute_profile_roofline
from .schema import (
    GIT_REV_RE,
    HEX_SHA256_RE,
    SLUG_RE,
    V21_MODIFIER_FLOORS,
    VALID_CATEGORIES,
    VALID_FIDELITY_GRADES,
    VALID_MACHINE_MODEL_STATES,
    VALID_PRECISION_TIERS,
    _ctx_metric_tag,
    _extract_measured_metric_tiers,
    classify_swap_state,
    classify_usability_tier,
    compute_usable_context,
    evaluate_v21_fidelity,
    extract_headline_perf,
    extract_max_context_tokens,
    extract_server_ctx_limit_from_recipe_or_cmd,
    extract_splash_max_memory_mib,
    infer_precision_tier,
    is_preallocated_or_capped_ctx_profile,
    is_valid_v3_warm_reuse_evidence,
    validate_machine_ledger,
    validate_ocp_gates,
    validate_profile,
)

MIN_SPEED_IMPROVEMENT_PCT = 5.0
VALID_THERMAL_STATES = ("nominal", "fair", "serious")

_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_GIT_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_IN_REPO_PATCH_RE = re.compile(
    r"^(?:models/[a-z0-9._-]+/[a-z0-9._-]+/patches/[A-Za-z0-9._-]+\.patch|model2metal/patches/[A-Za-z0-9._-]+\.patch)$"
)
_GIT_CLONE_RE = re.compile(r"\bgit\s+clone\b", re.I)
_GIT_PLUS_URL_RE = re.compile(r"git\+https?://[^\s'\"`]+", re.I)
_HOST_PATH_LEAK_RE = re.compile(r"/(?:private/)?(?:Users|home)/(?!<(?:user|username)>)[A-Za-z0-9._-]+")

_LOSSY_KV_RE = re.compile(
    r"(?:\bnvfp4\b|\btq[2348]\b|\bq[2348]kv\b|--kv-format\s+(?:nvfp4|int8|q4|q8|tq4|tq8)\b"
    r"|-ct[kv]\s+(?:q4|q8|iq4)[a-z0-9_]*\b|\bkv_bits\s*[:=]\s*(?:2|3|4|8)\b)",
    re.I,
)
_WEIGHT_SURGERY_RE = re.compile(
    r"(?:\bbf16[_-]?to[_-]?fp16\b|\bfp16\s+cast\b|\bfp16\s+surgery\b|\badaln\b|\bweight[-_]surgery\b)",
    re.I,
)

# Audited physical minimum working-set bytes (GiB) under extreme viable quantization + staged offload
# across frontier models where tensor headers / hybrid tables have non-uniform byte layouts.
_KNOWN_MODEL_MIN_PHYSICAL_GB: dict[str, tuple[float, str]] = {
    "flux2-klein-4b": (3.6, "4B DiT @ 4-bit (2.1 GiB) + 1.5 GiB VAE/Metal working buffer"),
    "flux2-klein-9b": (4.8, "9B DiT 2-stage TE-evict @ 4-bit (3.5 GiB) + 1.3 GiB VAE/Metal buffer"),
    "z-image-turbo": (4.6, "6B DiT 2-stage TE-evict @ 4-bit (3.1 GiB) + 1.5 GiB VAE/Metal buffer"),
    "qwen-image-2.1": (6.8, "7B DiT 2-stage 17.5GB-TE-evict @ 4-bit (4.8 GiB) + 2.0 GiB VAE buffer"),
    "wan2.2-t2v-a14b": (6.0, "Dual-14B MoE sequential 14B active stage @ 3/4-bit (4.6 GiB) + 1.4 GiB frame buffer"),
    "gemma-4-26b-a4b": (8.2, "26B MoE @ ~2.05 bpw extreme quant (6.7 GiB) + 1.5 GiB KV/Metal runtime"),
    "inkling-2-mini": (8.0, "Loop Transformer @ ~1.75-2.1 bpw (6.9 GiB) + 1.1 GiB KV/Metal runtime"),
    "qwen3.8-27b": (8.8, "27B Dense @ ~2.1 bpw extreme quant (7.3 GiB) + 1.5 GiB state/KV runtime"),
    "qwen3.6-35b-a3b": (9.5, "35B MoE @ ~1.75-2.1 bpw (8.0 GiB) + 1.5 GiB GDN/KV runtime"),
    "qwen4-35b-a3b": (9.8, "35B MoE @ ~2.05 bpw + PLE tiered offload (8.3 GiB) + 1.5 GiB QSA/KV runtime"),
    "minimax-h3-image": (21.5, "34B DiT 2-stage 66.7GB-TE-evict @ i4x 4-bit (17.2 GiB) + 4.3 GiB 1K/2K VAE buffer"),
    "minimax-h3": (21.5, "33B Video-Audio DiT 2-stage offload @ i4x 4-bit (17.2 GiB) + 4.3 GiB temporal/audio VAE"),
    "qwen3.8-flash-next": (35.5, "125B MoE trunk (51B N-gram NVMe offloaded) @ ~2.05 bpw (32.0 GiB) + 3.5 GiB runtime"),
    "hy4-flash": (82.0, "224B MoE trunk (64B Engram NVMe offloaded) @ ~2.6 bpw min layout + MLA runtime"),
    "glm-5.3-flash": (104.0, "320B KDA MoE trunk @ ~2.3 bpw extreme quant + KDA/MTP runtime"),
    "deepseek-v4.1-flash": (168.0, "552B MLA+Engram MoE @ oQ2.5e/2-bit + tiered Engram offload"),
    "glm-5.3": (204.0, "753B MoE (40B active) @ ~2.1 bpw UD-IQ2_M + 78-layer MLA/NextN runtime"),
    "muse-spark-open-816b": (218.0, "820B MoE (42B active) @ 2.06 bpw UD-IQ2_XXS + Metal gather buffers"),
}

_INTERNAL_LAB_HANDLES = {"@hiddendevj", "@nnzbw", "@pomavia-lab"}


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_pos_num(v: Any) -> bool:
    return _is_num(v) and float(v) > 0.0


def _profile_requires_sudo(profile: dict[str, Any]) -> bool:
    if isinstance(profile.get("requires_sudo"), bool):
        return bool(profile["requires_sudo"])
    pid = str(profile.get("profile_id") or "").lower()
    if pid.endswith("-sudo"):
        return True
    recipe = profile.get("recipe")
    if isinstance(recipe, dict) and "sudo sysctl" in str(recipe.get("launch_cmd") or ""):
        return True
    return False


def profile_track_key(profile: dict[str, Any]) -> tuple[str, int, str, bool]:
    """Return canonical 4D competition track: `(chip_family, ram_gb, precision_tier, requires_sudo)`."""
    raw_chip = str(profile.get("chip") or "")
    chip_fam = normalize_chip_family(raw_chip) or raw_chip.strip().lower()
    raw_ram = profile.get("ram_gb")
    ram_gb = int(raw_ram) if _is_num(raw_ram) else 0
    prec_tier = infer_precision_tier(profile)
    req_sudo = _profile_requires_sudo(profile)
    return (chip_fam, ram_gb, prec_tier, req_sudo)


def _primary_score(category: str, profile: dict[str, Any]) -> tuple[float, str, bool, str]:
    """Return `(value, unit, higher_is_better, spec_version)` via `extract_headline_perf`."""
    hp = extract_headline_perf(category, profile)
    higher = bool(hp.get("higher_is_better", category in ("llm", "vlm")))
    raw_val = hp.get("value")
    val = float(raw_val) if raw_val is not None else (0.0 if higher else 99999.0)
    unit = str(hp.get("unit") or ("tok/s" if higher else "s"))
    spec_ver = str(hp.get("spec_version") or profile.get("bench_spec_version") or "1.0")
    return val, unit, higher, spec_ver


def _is_third_party_hf_repo(eff_hf_repo: str, meta: dict[str, Any] | None) -> bool:
    repo_clean = str(eff_hf_repo or "").strip()
    if "/" not in repo_clean or repo_clean.startswith(("/", ".", "~", "<")):
        return False
    src_repo = str((meta or {}).get("source_repo") or "").strip()
    if not src_repo or "/" not in src_repo:
        return False
    cand_owner = repo_clean.split("/", 1)[0].strip().lower()
    src_owner = src_repo.split("/", 1)[0].strip().lower()
    if cand_owner in {src_owner, "pomavia-lab"}:
        return False
    return repo_clean.lower() != src_repo.lower()


def validate_supply_chain_lock(
    repo: Path,
    cand: dict[str, Any],
    *,
    meta: dict[str, Any] | None = None,
    enforce_third_party_hf_rev: bool = False,
) -> list[str]:
    """Enforce §2.2 Guardrail 6 supply-chain lock rules on candidate profiles.

    Shared co-validation helper between `m2m certify` (Gate 1) and `scripts/verify_challenge_pr.py`.
    """
    errs: list[str] = []
    if not isinstance(cand, dict):
        return errs

    recipe = cand.get("recipe") if isinstance(cand.get("recipe"), dict) else {}
    verified_by = str(cand.get("verified_by") or "").strip()
    is_lab_verified = verified_by.lower() == "pomavia lab"
    spec_ver = str(cand.get("bench_spec_version") or "1.0").strip()

    # 1. Forbid unpinned external `git clone` or unpinned `git+https://` URLs in recipe commands.
    recipe_texts: list[tuple[str, str]] = []
    for k in ("launch_cmd", "omlx_recipe"):
        if isinstance(recipe.get(k), str) and recipe[k].strip():
            recipe_texts.append((f"recipe.{k}", recipe[k]))
    if recipe.get("flags") is not None:
        recipe_texts.append(("recipe.flags", json.dumps(recipe["flags"], ensure_ascii=False)))

    for field_name, txt in recipe_texts:
        if _GIT_CLONE_RE.search(txt):
            errs.append(
                f"supply-chain lock: {field_name} must not contain external 'git clone' commands; "
                "archive an audited .patch in models/<cat>/<slug>/patches/*.patch with a 40-char base_commit SHA"
            )
        for m in _GIT_PLUS_URL_RE.finditer(txt):
            url_tok = m.group(0)
            if "@" not in url_tok or not _SHA40_RE.match(url_tok.rsplit("@", 1)[-1]):
                errs.append(
                    f"supply-chain lock: {field_name} contains unpinned git URL '{url_tok}'; lock to a 40-char commit SHA"
                )

    # 2. Validate hf_revision when present (must be a valid git hex SHA, never a mutable branch/tag).
    hf_rev = cand.get("hf_revision")
    if hf_rev is None and isinstance(recipe, dict):
        hf_rev = recipe.get("hf_revision")
    has_valid_hf_rev = False
    if hf_rev is not None:
        hf_rev_str = str(hf_rev).strip()
        if not _GIT_HEX_SHA_RE.match(hf_rev_str) and not GIT_REV_RE.match(hf_rev_str):
            errs.append(
                f"supply-chain lock: hf_revision '{hf_rev}' must be an immutable git commit hex SHA (7-40 hex chars)"
            )
        else:
            has_valid_hf_rev = True

    # 3. Validate top-level / recipe-level base_commit if declared, and enforce .patch + base_commit lock.
    top_base = cand.get("base_commit") if cand.get("base_commit") is not None else recipe.get("base_commit")
    if top_base is not None:
        if not isinstance(top_base, str) or not _SHA40_RE.match(top_base.strip()):
            errs.append(
                f"supply-chain lock: base_commit '{top_base}' must be a full 40-character git commit hex SHA"
            )

    patches = recipe.get("patches") if isinstance(recipe.get("patches"), list) else []
    repo_resolved = repo.resolve()
    has_patch_entry = False
    has_non_legacy_patch = False

    for idx, pt in enumerate(patches):
        if not isinstance(pt, dict):
            continue
        pt_path = str(pt.get("path") or "").strip()
        pt_kind = str(pt.get("kind") or "").strip()
        pt_base = pt.get("base_commit") if pt.get("base_commit") is not None else top_base

        if pt_path.startswith(("http://", "https://", "git://", "/")) or ".." in Path(pt_path).parts:
            errs.append(
                f"supply-chain lock: recipe.patches[{idx}].path '{pt_path}' must be an in-repo relative path"
            )
            continue

        if pt_base is not None:
            if not isinstance(pt_base, str) or not _SHA40_RE.match(pt_base.strip()):
                errs.append(
                    f"supply-chain lock: recipe.patches[{idx}].base_commit '{pt_base}' must be a 40-character hex SHA"
                )

        if pt_kind == "git-diff" or pt_path.endswith(".patch") or pt.get("base_commit") is not None:
            has_patch_entry = True
            is_legacy_builtin_pkg_pin = (
                spec_ver == "1.0"
                and pt_path.startswith("model2metal/patches/")
                and "==" in str(pt.get("target_pkg") or "")
                and pt.get("base_commit") is None
                and top_base is None
            )
            if not is_legacy_builtin_pkg_pin:
                has_non_legacy_patch = True
            if is_lab_verified or enforce_third_party_hf_rev:
                if not _IN_REPO_PATCH_RE.match(pt_path):
                    errs.append(
                        f"supply-chain lock: git-diff patch '{pt_path}' must reside in "
                        "models/<cat>/<slug>/patches/*.patch or model2metal/patches/*.patch"
                    )
                else:
                    abs_patch = (repo / pt_path).resolve()
                    try:
                        abs_patch.relative_to(repo_resolved)
                    except ValueError:
                        errs.append(f"supply-chain lock: patch '{pt_path}' escapes repository root")
                    else:
                        if not abs_patch.is_file():
                            errs.append(f"supply-chain lock: patch file '{pt_path}' does not exist in repository")
                        else:
                            txt = abs_patch.read_text(encoding="utf-8", errors="replace")
                            if not ("--- " in txt and "+++ " in txt and "@@" in txt):
                                errs.append(
                                    f"supply-chain lock: patch file '{pt_path}' is not a valid unified diff"
                                )

                if not is_legacy_builtin_pkg_pin:
                    if pt_base is None or not isinstance(pt_base, str) or not _SHA40_RE.match(pt_base.strip()):
                        errs.append(
                            f"supply-chain lock: git-diff patch '{pt_path}' requires "
                            "a 40-character hex 'base_commit' SHA"
                        )
        elif pt_path and enforce_third_party_hf_rev:
            abs_hook = (repo / pt_path).resolve()
            try:
                abs_hook.relative_to(repo_resolved)
            except ValueError:
                errs.append(f"supply-chain lock: patch '{pt_path}' escapes repository root")
            else:
                if not abs_hook.is_file():
                    errs.append(f"supply-chain lock: patch file '{pt_path}' does not exist in repository")

    if is_lab_verified and top_base is not None and not has_patch_entry:
        errs.append(
            "supply-chain lock: profile declares base_commit under Pomavia Lab verification "
            "without an archived in-repo .patch entry in recipe.patches"
        )

    # 4. Require immutable hf_revision hex SHA when verified_by is Pomavia Lab on a third-party HF repo.
    if enforce_third_party_hf_rev and is_lab_verified:
        explicit_hf = str(cand.get("hf_repo") or "").strip()
        if not explicit_hf and isinstance(meta, dict):
            try:
                explicit_hf = str(resolve_profile_weights(meta, cand).get("hf_repo") or "").strip()
            except Exception:
                explicit_hf = ""
        contrib = str(cand.get("contributor") or "").strip().lower()
        is_external_contrib = bool(contrib and contrib not in _INTERNAL_LAB_HANDLES)
        if explicit_hf and _is_third_party_hf_repo(explicit_hf, meta):
            if (spec_ver in ("2.0", "3.0") or is_external_contrib or has_non_legacy_patch) and not has_valid_hf_rev:
                errs.append(
                    f"supply-chain lock: Pomavia Lab verified profile using third-party repo '{explicit_hf}' "
                    "must pin an immutable hex 'hf_revision' commit SHA"
                )

    return errs


def _track_role_slot(profile: dict[str, Any]) -> str:
    """Bucket an active profile into its Gate 5 role slot (`daily_slot`, `dedicated_slot`, or `experimental_slot`)."""
    role = str(profile.get("role_tag") or "").strip().lower()
    if role == "experimental":
        return "experimental_slot"
    if role in ("dedicated-max", "long-ctx"):
        return "dedicated_slot"
    return "daily_slot"


def _effective_usable_ctx_for_evolution(
    category: str,
    profile: dict[str, Any],
    meta: dict[str, Any] | None = None,
) -> int | None:
    """Resolve usable context tokens for Gate 5 dual-role complementarity and context expansion comparisons."""
    if category not in ("llm", "vlm"):
        return None
    comp_u = compute_usable_context(profile, meta)["usable_ctx"]
    if comp_u is not None:
        return int(comp_u)
    decl_u = profile.get("usable_ctx")
    if isinstance(decl_u, int) and not isinstance(decl_u, bool) and decl_u > 0:
        return int(decl_u)
    return extract_max_context_tokens(profile)


def _dedicated_complements_daily(
    category: str,
    ded_profile: dict[str, Any],
    daily_profile: dict[str, Any],
    meta: dict[str, Any] | None = None,
) -> tuple[bool, float, int | None, int | None]:
    """Return `(is_complementary, ded_vs_daily_speed_pct, ded_usable_ctx, daily_usable_ctx)`."""
    ded_val, _, higher, _ = _primary_score(category, ded_profile)
    daily_val, _, _, _ = _primary_score(category, daily_profile)
    if higher:
        speed_gain_pct = round(((ded_val - daily_val) / max(1e-6, daily_val)) * 100.0, 2)
    else:
        speed_gain_pct = round(((daily_val - ded_val) / max(1e-6, daily_val)) * 100.0, 2)

    ded_ctx = _effective_usable_ctx_for_evolution(category, ded_profile, meta)
    daily_ctx = _effective_usable_ctx_for_evolution(category, daily_profile, meta)
    strictly_larger_ctx = bool(
        category in ("llm", "vlm")
        and ded_ctx is not None
        and daily_ctx is not None
        and ded_ctx > daily_ctx
    )
    complements = bool(strictly_larger_ctx or speed_gain_pct >= MIN_SPEED_IMPROVEMENT_PCT)
    return complements, speed_gain_pct, ded_ctx, daily_ctx


def _daily_dominates_dedicated(
    category: str,
    daily_profile: dict[str, Any],
    ded_profile: dict[str, Any],
    meta: dict[str, Any] | None = None,
) -> bool:
    """Return True only when a `daily_slot` profile completely dominates an existing `dedicated_slot` peer."""
    complements, _, ded_ctx, daily_ctx = _dedicated_complements_daily(category, ded_profile, daily_profile, meta)
    if complements:
        return False
    daily_val, _, higher, _ = _primary_score(category, daily_profile)
    ded_val, _, _, _ = _primary_score(category, ded_profile)
    if higher:
        daily_vs_ded_pct = round(((daily_val - ded_val) / max(1e-6, ded_val)) * 100.0, 2)
    else:
        daily_vs_ded_pct = round(((ded_val - daily_val) / max(1e-6, ded_val)) * 100.0, 2)
    ctx_ge = (category not in ("llm", "vlm")) or (
        daily_ctx is not None and ded_ctx is not None and daily_ctx >= ded_ctx
    )
    return bool(ctx_ge and daily_vs_ded_pct >= -2.0)


def compare_same_track_evolution(
    category: str,
    cand: dict[str, Any],
    active_peers: list[dict[str, Any]],
    *,
    is_in_place_update: bool = False,
    existing_same_id: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate 4D Same-Track Fair Evolution (`NEW_TRACK_UNLOCKED`, `ROLE_COMPLEMENT_UNLOCKED`,
    `IN_PLACE_UPDATE`, `SUPERSEDES_CHAMPION`, `SPEC_UPGRADE_ELIGIBLE`,
    `DUPLICATE_TRACK_ROLE_CONFLICT`, or `BELOW_CHAMPION`).
    """
    cand_pid = str(cand.get("profile_id") or "")
    cand_ram = int(cand.get("ram_gb") or 0) if _is_num(cand.get("ram_gb")) else 0
    cand_min_ram = int(cand.get("min_ram_gb", cand_ram) or cand_ram) if _is_num(cand.get("min_ram_gb", cand_ram)) else cand_ram
    cand_track = profile_track_key(cand)
    cand_chip_fam, _, cand_prec_tier, cand_req_sudo = cand_track
    cand_val, unit, higher, cand_spec = _primary_score(category, cand)
    cand_slot = _track_role_slot(cand)

    other_peers = [
        p
        for p in active_peers
        if p.get("profile_id") != cand_pid
        and str(p.get("status", "active") or "active") != "superseded"
        and profile_track_key(p) == cand_track
    ]

    if existing_same_id is None and cand_pid:
        existing_same_id = next(
            (
                p
                for p in active_peers
                if p.get("profile_id") == cand_pid
                and str(p.get("status", "active") or "active") != "superseded"
            ),
            None,
        )

    if is_in_place_update:
        prev_val = None
        prev_spec = None
        delta_pct = 0.0
        if existing_same_id is not None:
            prev_val, _, _, prev_spec = _primary_score(category, existing_same_id)
            if prev_val > 0:
                if higher:
                    delta_pct = round(((cand_val - prev_val) / max(1e-6, prev_val)) * 100.0, 2)
                else:
                    delta_pct = round(((prev_val - cand_val) / max(1e-6, prev_val)) * 100.0, 2)

        def _norm_role(p: dict[str, Any] | None) -> str:
            return str((p or {}).get("role_tag") or "").strip().lower()

        # Guard illegal experimental promotion on in-place update
        if cand_slot == "experimental_slot" and (
            cand.get("tier_recommended") is True or cand.get("recommended") is True
        ):
            return {
                "classification": "BELOW_CHAMPION",
                "passed": False,
                "beats_record": False,
                "spec_upgrade_eligible": False,
                "delta_pct": delta_pct,
                "code_py_delta_pct": None,
                "candidate_val": cand_val,
                "reigning_val": prev_val,
                "reigning_by": existing_same_id.get("contributor") if existing_same_id else cand.get("contributor"),
                "reigning_spec": prev_spec,
                "reigning_profile_id": cand_pid,
                "unit": unit,
                "superseded_candidates": [],
                "verdict": (
                    f"IN_PLACE_UPDATE REJECTED: experimental profile '{cand_pid}' cannot set "
                    "tier_recommended/recommended=true"
                ),
            }

        # Apply strict final-set slot uniqueness & dual-slot complementarity re-validation
        # whenever v3.0, dedicated-max, a role/slot mutation, or a non-existing id is involved,
        # while keeping unmodified legacy 1.0/1.1/2.0 multi-profile tracks green under certify --machine --all.
        cand_spec_norm = str(cand.get("bench_spec_version") or "1.0").strip()
        has_v3_in_track = (cand_spec_norm == "3.0") or any(
            str(p.get("bench_spec_version") or "1.0").strip() == "3.0" for p in other_peers
        )
        has_dedicated_max_in_track = (_norm_role(cand) == "dedicated-max") or any(
            _norm_role(p) == "dedicated-max" for p in other_peers
        )
        role_or_slot_changed = bool(
            existing_same_id is not None
            and (
                _norm_role(existing_same_id) != _norm_role(cand)
                or _track_role_slot(existing_same_id) != cand_slot
            )
        )
        enforce_strict_in_place = bool(
            other_peers
            and (
                has_v3_in_track
                or has_dedicated_max_in_track
                or role_or_slot_changed
                or existing_same_id is None
            )
        )

        if enforce_strict_in_place:
            final_set = [cand, *other_peers]
            daily_in_final = [p for p in final_set if _track_role_slot(p) == "daily_slot"]
            ded_in_final = [p for p in final_set if _track_role_slot(p) == "dedicated_slot"]

            if len(daily_in_final) > 1:
                dup_ids = [str(p.get("profile_id") or "") for p in daily_in_final]
                return {
                    "classification": "DUPLICATE_TRACK_ROLE_CONFLICT",
                    "passed": False,
                    "beats_record": False,
                    "spec_upgrade_eligible": False,
                    "delta_pct": delta_pct,
                    "code_py_delta_pct": None,
                    "candidate_val": cand_val,
                    "reigning_val": prev_val,
                    "reigning_by": existing_same_id.get("contributor") if existing_same_id else cand.get("contributor"),
                    "reigning_spec": prev_spec,
                    "reigning_profile_id": cand_pid,
                    "unit": unit,
                    "superseded_candidates": [],
                    "verdict": (
                        f"DUPLICATE_TRACK_ROLE_CONFLICT: multiple active profiles occupy daily_slot in the same "
                        f"4D track after in-place update: {dup_ids}"
                    ),
                }

            if len(ded_in_final) > 1:
                dup_ids = [str(p.get("profile_id") or "") for p in ded_in_final]
                return {
                    "classification": "DUPLICATE_TRACK_ROLE_CONFLICT",
                    "passed": False,
                    "beats_record": False,
                    "spec_upgrade_eligible": False,
                    "delta_pct": delta_pct,
                    "code_py_delta_pct": None,
                    "candidate_val": cand_val,
                    "reigning_val": prev_val,
                    "reigning_by": existing_same_id.get("contributor") if existing_same_id else cand.get("contributor"),
                    "reigning_spec": prev_spec,
                    "reigning_profile_id": cand_pid,
                    "unit": unit,
                    "superseded_candidates": [],
                    "verdict": (
                        f"DUPLICATE_TRACK_ROLE_CONFLICT: multiple active profiles occupy dedicated_slot in the same "
                        f"4D track after in-place update: {dup_ids}"
                    ),
                }

            if len(daily_in_final) == 1 and len(ded_in_final) == 1:
                daily_p = daily_in_final[0]
                ded_p = ded_in_final[0]
                complements, sp_pct, ded_ctx, daily_ctx = _dedicated_complements_daily(
                    category, ded_p, daily_p, meta
                )
                if not complements:
                    return {
                        "classification": "BELOW_CHAMPION",
                        "passed": False,
                        "beats_record": False,
                        "spec_upgrade_eligible": False,
                        "delta_pct": sp_pct,
                        "code_py_delta_pct": None,
                        "candidate_val": cand_val,
                        "reigning_val": _primary_score(category, daily_p)[0],
                        "reigning_by": daily_p.get("contributor"),
                        "reigning_spec": _primary_score(category, daily_p)[3],
                        "reigning_profile_id": str(daily_p.get("profile_id") or ""),
                        "unit": unit,
                        "superseded_candidates": [],
                        "verdict": (
                            f"IN_PLACE_UPDATE REJECTED: dedicated_slot profile '{ded_p.get('profile_id')}' "
                            f"(ctx={ded_ctx}, speed {sp_pct:+.1f}% vs daily_slot '{daily_p.get('profile_id')}' "
                            f"ctx={daily_ctx}) no longer provides strictly larger usable_ctx or >= +5.0% speedup"
                        ),
                    }

        return {
            "classification": "IN_PLACE_UPDATE",
            "passed": True,
            "beats_record": True,
            "spec_upgrade_eligible": False,
            "delta_pct": delta_pct,
            "code_py_delta_pct": None,
            "candidate_val": cand_val,
            "reigning_val": prev_val,
            "reigning_by": existing_same_id.get("contributor") if existing_same_id else cand.get("contributor"),
            "reigning_spec": prev_spec,
            "reigning_profile_id": cand_pid,
            "unit": unit,
            "superseded_candidates": [],
            "verdict": f"IN_PLACE_UPDATE (refreshed active profile '{cand_pid}' at {cand_val:g} {unit})",
        }

    if not other_peers:
        sudo_lbl = " · sudo" if cand_req_sudo else ""
        return {
            "classification": "NEW_TRACK_UNLOCKED",
            "passed": True,
            "beats_record": True,
            "spec_upgrade_eligible": False,
            "delta_pct": 100.0,
            "code_py_delta_pct": None,
            "candidate_val": cand_val,
            "reigning_val": None,
            "reigning_by": None,
            "reigning_spec": None,
            "reigning_profile_id": None,
            "unit": unit,
            "superseded_candidates": [],
            "verdict": (
                f"NEW CHIP / PRECISION TRACK UNLOCKED "
                f"({cand.get('chip')} [{cand_chip_fam}] · {cand_ram} GB · {cand_prec_tier}{sudo_lbl})"
            ),
        }

    # Partition same-4D-track peers into same-slot rivals vs cross-slot complementary peers
    same_slot_peers = [p for p in other_peers if _track_role_slot(p) == cand_slot]
    cross_slot_peers = [
        p
        for p in other_peers
        if _track_role_slot(p) != cand_slot and _track_role_slot(p) != "experimental_slot"
    ]

    if cand_slot == "dedicated_slot":
        daily_peers = [p for p in cross_slot_peers if _track_role_slot(p) == "daily_slot"]
        for dp in daily_peers:
            complements, sp_pct, ded_ctx, daily_ctx = _dedicated_complements_daily(category, cand, dp, meta)
            if not complements:
                dp_val, _, _, dp_spec = _primary_score(category, dp)
                return {
                    "classification": "BELOW_CHAMPION",
                    "passed": False,
                    "beats_record": False,
                    "spec_upgrade_eligible": False,
                    "delta_pct": sp_pct,
                    "code_py_delta_pct": None,
                    "candidate_val": cand_val,
                    "reigning_val": dp_val,
                    "reigning_by": dp.get("contributor", "@hiddendevj"),
                    "reigning_spec": dp_spec,
                    "reigning_profile_id": str(dp.get("profile_id") or ""),
                    "unit": unit,
                    "superseded_candidates": [],
                    "verdict": (
                        f"DOES NOT COMPLEMENT DAILY CHAMPION: dedicated_slot '{cand_pid}' "
                        f"(ctx={ded_ctx}, {cand_val:g} {unit} [{sp_pct:+.1f}%]) must provide strictly larger "
                        f"usable_ctx (> {daily_ctx}) or >= +5.0% speed over daily_slot '{dp.get('profile_id')}'"
                    ),
                }

        if not same_slot_peers:
            if daily_peers:
                ref_dp = (
                    max(daily_peers, key=lambda p: _primary_score(category, p)[0])
                    if higher
                    else min(daily_peers, key=lambda p: _primary_score(category, p)[0])
                )
                _, sp_pct, ded_ctx, daily_ctx = _dedicated_complements_daily(category, cand, ref_dp, meta)
                dp_val, _, _, dp_spec = _primary_score(category, ref_dp)
                return {
                    "classification": "ROLE_COMPLEMENT_UNLOCKED",
                    "passed": True,
                    "beats_record": True,
                    "spec_upgrade_eligible": False,
                    "delta_pct": sp_pct,
                    "code_py_delta_pct": None,
                    "candidate_val": cand_val,
                    "reigning_val": dp_val,
                    "reigning_by": ref_dp.get("contributor", "@hiddendevj"),
                    "reigning_spec": dp_spec,
                    "reigning_profile_id": str(ref_dp.get("profile_id") or ""),
                    "unit": unit,
                    "superseded_candidates": [],
                    "verdict": (
                        f"ROLE_COMPLEMENT_UNLOCKED (dedicated_slot '{cand_pid}' complements daily_slot "
                        f"'{ref_dp.get('profile_id')}': ctx {daily_ctx}->{ded_ctx}, speed {sp_pct:+.1f}%)"
                    ),
                }
            sudo_lbl = " · sudo" if cand_req_sudo else ""
            return {
                "classification": "NEW_TRACK_UNLOCKED",
                "passed": True,
                "beats_record": True,
                "spec_upgrade_eligible": False,
                "delta_pct": 100.0,
                "code_py_delta_pct": None,
                "candidate_val": cand_val,
                "reigning_val": None,
                "reigning_by": None,
                "reigning_spec": None,
                "reigning_profile_id": None,
                "unit": unit,
                "superseded_candidates": [],
                "verdict": (
                    f"NEW CHIP / PRECISION TRACK UNLOCKED "
                    f"({cand.get('chip')} [{cand_chip_fam}] · {cand_ram} GB · {cand_prec_tier}{sudo_lbl})"
                ),
            }

    elif cand_slot == "daily_slot" and not same_slot_peers:
        ded_peers = [p for p in cross_slot_peers if _track_role_slot(p) == "dedicated_slot"]
        if ded_peers:
            ref_ded = (
                max(ded_peers, key=lambda p: _primary_score(category, p)[0])
                if higher
                else min(ded_peers, key=lambda p: _primary_score(category, p)[0])
            )
            ded_val, _, _, ded_spec = _primary_score(category, ref_ded)
            if higher:
                d_pct = round(((cand_val - ded_val) / max(1e-6, ded_val)) * 100.0, 2)
            else:
                d_pct = round(((ded_val - cand_val) / max(1e-6, ded_val)) * 100.0, 2)
            dominated_ded_ids = [
                str(dp.get("profile_id") or "")
                for dp in ded_peers
                if str(dp.get("profile_id") or "") and _daily_dominates_dedicated(category, cand, dp, meta)
            ]
            return {
                "classification": "ROLE_COMPLEMENT_UNLOCKED",
                "passed": True,
                "beats_record": True,
                "spec_upgrade_eligible": False,
                "delta_pct": d_pct,
                "code_py_delta_pct": None,
                "candidate_val": cand_val,
                "reigning_val": ded_val,
                "reigning_by": ref_ded.get("contributor", "@hiddendevj"),
                "reigning_spec": ded_spec,
                "reigning_profile_id": str(ref_ded.get("profile_id") or ""),
                "unit": unit,
                "superseded_candidates": dominated_ded_ids,
                "verdict": (
                    f"ROLE_COMPLEMENT_UNLOCKED (daily_slot '{cand_pid}' unlocks copilot-budgeted slot alongside "
                    f"dedicated_slot '{ref_ded.get('profile_id')}' at {cand_val:g} {unit})"
                ),
            }
        sudo_lbl = " · sudo" if cand_req_sudo else ""
        return {
            "classification": "NEW_TRACK_UNLOCKED",
            "passed": True,
            "beats_record": True,
            "spec_upgrade_eligible": False,
            "delta_pct": 100.0,
            "code_py_delta_pct": None,
            "candidate_val": cand_val,
            "reigning_val": None,
            "reigning_by": None,
            "reigning_spec": None,
            "reigning_profile_id": None,
            "unit": unit,
            "superseded_candidates": [],
            "verdict": (
                f"NEW CHIP / PRECISION TRACK UNLOCKED "
                f"({cand.get('chip')} [{cand_chip_fam}] · {cand_ram} GB · {cand_prec_tier}{sudo_lbl})"
            ),
        }

    elif not same_slot_peers:
        sudo_lbl = " · sudo" if cand_req_sudo else ""
        return {
            "classification": "NEW_TRACK_UNLOCKED",
            "passed": True,
            "beats_record": True,
            "spec_upgrade_eligible": False,
            "delta_pct": 100.0,
            "code_py_delta_pct": None,
            "candidate_val": cand_val,
            "reigning_val": None,
            "reigning_by": None,
            "reigning_spec": None,
            "reigning_profile_id": None,
            "unit": unit,
            "superseded_candidates": [],
            "verdict": (
                f"NEW CHIP / PRECISION TRACK UNLOCKED "
                f"({cand.get('chip')} [{cand_chip_fam}] · {cand_ram} GB · {cand_prec_tier}{sudo_lbl})"
            ),
        }

    # Same-slot competition strictly within `same_slot_peers`
    reigning = (
        max(same_slot_peers, key=lambda p: _primary_score(category, p)[0])
        if higher
        else min(same_slot_peers, key=lambda p: _primary_score(category, p)[0])
    )
    prev_val, _, _, prev_spec = _primary_score(category, reigning)
    prev_by = reigning.get("contributor", "@hiddendevj")
    prev_pid = str(reigning.get("profile_id") or "")
    prev_min_ram = int(reigning.get("min_ram_gb", reigning.get("ram_gb") or cand_ram))

    if higher:
        delta_pct = round(((cand_val - prev_val) / max(1e-6, prev_val)) * 100.0, 2)
    else:
        delta_pct = round(((prev_val - cand_val) / max(1e-6, prev_val)) * 100.0, 2)

    beats_speed = delta_pct >= MIN_SPEED_IMPROVEMENT_PCT
    unlocks_lower_ram = cand_min_ram < prev_min_ram

    cand_metrics = cand.get("metrics") if isinstance(cand.get("metrics"), dict) else {}
    prev_metrics = reigning.get("metrics") if isinstance(reigning.get("metrics"), dict) else {}
    cand_wired = cand_metrics.get("peak_wired_gb")
    prev_wired = prev_metrics.get("peak_wired_gb")
    wired_saved_gb = (
        float(prev_wired) - float(cand_wired)
        if _is_pos_num(cand_wired) and _is_pos_num(prev_wired)
        else 0.0
    )
    saves_wired_mem = bool(
        wired_saved_gb > 0.0
        and _is_pos_num(prev_wired)
        and (wired_saved_gb >= 1.0 or (wired_saved_gb / float(prev_wired)) >= 0.05)
    )

    cand_ctx = _effective_usable_ctx_for_evolution(category, cand, meta)
    prev_ctx = _effective_usable_ctx_for_evolution(category, reigning, meta)
    expands_context = bool(cand_ctx is not None and prev_ctx is not None and cand_ctx > prev_ctx)

    is_cross_gen_v1_to_v23 = cand_spec in ("2.0", "3.0") and prev_spec in ("1.0", "1.1")
    is_cross_gen_v3 = cand_spec == "3.0" and prev_spec == "2.0"
    code_py_delta_pct: float | None = None
    spec_upgrade_eligible = False

    if beats_speed:
        beats_record = True
        verdict = f"NEW SPEED RECORD (+{delta_pct:.1f}% vs {prev_val:g} {unit} by {prev_by})"
    elif is_cross_gen_v1_to_v23:
        tg_by_task = cand_metrics.get("tg_by_task") if isinstance(cand_metrics.get("tg_by_task"), dict) else {}
        cand_code_py = tg_by_task.get("code_py")
        prev_task_map = prev_metrics.get("tg_by_task") if isinstance(prev_metrics.get("tg_by_task"), dict) else {}
        inc_code_ref = prev_task_map.get("code_py") if _is_num(prev_task_map.get("code_py")) else prev_val

        if _is_num(cand_code_py) and float(inc_code_ref) > 0:
            code_py_delta_pct = round(
                ((float(cand_code_py) - float(inc_code_ref)) / max(1e-6, float(inc_code_ref))) * 100.0,
                2,
            )

        if code_py_delta_pct is not None and code_py_delta_pct >= MIN_SPEED_IMPROVEMENT_PCT:
            beats_record = True
            delta_pct = code_py_delta_pct
            verdict = (
                f"NEW SPEED RECORD (Cross-Spec code_py +{code_py_delta_pct:.1f}%: "
                f"{float(cand_code_py):g} vs v{prev_spec} {float(inc_code_ref):g} {unit} by {prev_by})"
            )
        elif unlocks_lower_ram:
            beats_record = True
            verdict = f"NEW MEMORY RECORD (unlocks {cand_min_ram} GB Mac vs {prev_min_ram} GB)"
        elif saves_wired_mem and (code_py_delta_pct is None or code_py_delta_pct >= -2.0):
            beats_record = True
            verdict = (
                f"NEW WIRED MEMORY RECORD (-{wired_saved_gb:.2f} GB Wired: "
                f"{float(cand_wired):.2f} vs {float(prev_wired):.2f} GB by {prev_by})"
            )
        elif expands_context and (code_py_delta_pct is None or code_py_delta_pct >= -2.0):
            beats_record = True
            verdict = f"NEW CONTEXT RECORD (expands zero-swap context {prev_ctx} -> {cand_ctx} tokens)"
        else:
            beats_record = False
            spec_upgrade_eligible = True
            code_note = (
                f", code_py {float(cand_code_py):g} {unit} [{code_py_delta_pct:+.1f}%]"
                if code_py_delta_pct is not None and _is_num(cand_code_py)
                else ""
            )
            verdict = (
                f"SPEC_UPGRADE_ELIGIBLE (v{cand_spec} 5-task avg {cand_val:g} {unit}{code_note} vs legacy "
                f"v{prev_spec} {prev_val:g} {unit} by {prev_by}; queued for Lab same-caliber v{cand_spec} re-verification)"
            )
    elif unlocks_lower_ram:
        beats_record = True
        verdict = f"NEW MEMORY RECORD (unlocks {cand_min_ram} GB Mac vs {prev_min_ram} GB)"
    elif saves_wired_mem and delta_pct >= -2.0:
        beats_record = True
        verdict = (
            f"NEW WIRED MEMORY RECORD (-{wired_saved_gb:.2f} GB Wired: "
            f"{float(cand_wired):.2f} vs {float(prev_wired):.2f} GB by {prev_by})"
        )
    elif expands_context and delta_pct >= -2.0:
        beats_record = True
        verdict = f"NEW CONTEXT RECORD (expands zero-swap context {prev_ctx} -> {cand_ctx} tokens)"
    elif is_cross_gen_v3:
        beats_record = False
        spec_upgrade_eligible = True
        verdict = (
            f"SPEC_UPGRADE_ELIGIBLE (v3.0 5-task avg {cand_val:g} {unit} [{delta_pct:+.1f}%] vs "
            f"v2.0 {prev_val:g} {unit} by {prev_by}; eligible for v3.0 same-slot protocol upgrade)"
        )
    else:
        beats_record = False
        verdict = (
            f"DOES NOT BEAT CURRENT RECORD ({cand_val:g} {unit} vs reigning {prev_val:g} {unit} "
            f"[{delta_pct:+.1f}%, >=5% required] by {prev_by})"
        )

    if beats_record:
        classification = "SUPERSEDES_CHAMPION"
        passed = True
        superseded_ids = [prev_pid] if prev_pid else []
        for peer in same_slot_peers:
            pid_other = str(peer.get("profile_id") or "")
            if pid_other and pid_other not in superseded_ids:
                p_val, _, _, _ = _primary_score(category, peer)
                if (higher and cand_val >= p_val) or (not higher and cand_val <= p_val):
                    superseded_ids.append(pid_other)
        if cand_slot == "daily_slot":
            for dp in cross_slot_peers:
                if _track_role_slot(dp) == "dedicated_slot":
                    dp_id = str(dp.get("profile_id") or "")
                    if dp_id and dp_id not in superseded_ids and _daily_dominates_dedicated(category, cand, dp, meta):
                        superseded_ids.append(dp_id)
    elif spec_upgrade_eligible:
        classification = "SPEC_UPGRADE_ELIGIBLE"
        passed = True
        superseded_ids = []
    else:
        classification = "BELOW_CHAMPION"
        passed = False
        superseded_ids = []

    return {
        "classification": classification,
        "passed": passed,
        "beats_record": beats_record,
        "spec_upgrade_eligible": spec_upgrade_eligible,
        "delta_pct": delta_pct,
        "code_py_delta_pct": code_py_delta_pct,
        "candidate_val": cand_val,
        "reigning_val": prev_val,
        "reigning_by": prev_by,
        "reigning_spec": prev_spec,
        "reigning_profile_id": prev_pid,
        "unit": unit,
        "superseded_candidates": superseded_ids,
        "verdict": verdict,
    }


def _is_git_tracked_in_head(repo: Path, target_file: Path) -> bool:
    """Return True if `target_file` already exists in git HEAD (unmodified or modified in-place)."""
    if not (repo / ".git").exists():
        return False
    try:
        rel = target_file.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return False
    try:
        res = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "--error-unmatch", rel],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        if res.returncode != 0:
            return False
        st = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--", rel],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        line = st.stdout.splitlines()[0] if st.stdout.splitlines() else ""
        if line.startswith(("A ", "??")):
            return False
        return True
    except Exception:
        return False


def _load_git_head_profile_if_modified(repo: Path, target_file: Path) -> dict[str, Any] | None:
    """If `target_file` is tracked in HEAD and locally modified, return its parsed HEAD YAML mapping."""
    if not (repo / ".git").exists():
        return None
    try:
        rel = target_file.resolve().relative_to(repo.resolve()).as_posix()
        st = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--", rel],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        line = st.stdout.splitlines()[0] if st.stdout.splitlines() else ""
        if not line or line.startswith(("A ", "??")):
            return None
        show = subprocess.run(
            ["git", "-C", str(repo), "show", f"HEAD:{rel}"],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        if show.returncode != 0 or not show.stdout.strip():
            return None
        loaded = load_yaml_safe(show.stdout)
        return loaded if isinstance(loaded, dict) else None
    except Exception:
        return None


def _v3_tier_reserve_toks(ctx_target: int) -> int:
    if ctx_target >= 65536:
        return 512
    if ctx_target >= 32768:
        return 384
    if ctx_target >= 16384:
        return 224
    return 128


def _extract_report_tier_warm_triple(
    report: dict[str, Any],
    tier_ctx: int,
    entry: dict[str, Any],
) -> tuple[Any, Any, Any]:
    """Extract `(ttft_warm_ms, warm_cached_tokens, warm_prompt_tokens)` for `tier_ctx` from a `.report.json`."""
    tag = _ctx_metric_tag(tier_ctx)

    def _from_warm_dict(wd: dict[str, Any]) -> tuple[Any, Any, Any]:
        ms = wd.get("ttft_warm_ms")
        if ms is None:
            ms = wd.get("ttft_warm_reuse_ms")
        if ms is None:
            ms = wd.get(f"ttft_warm_{tag}_ms")
        cached = wd.get("warm_cached_tokens")
        if cached is None:
            cached = wd.get("cached_tokens")
        if cached is None:
            cached = wd.get(f"warm_cached_tokens_{tag}")
        prompt = wd.get("warm_prompt_tokens")
        if prompt is None:
            prompt = wd.get("prompt_tokens")
        if prompt is None:
            prompt = wd.get(f"warm_prompt_tokens_{tag}")
        return ms, cached, prompt

    t2_in_entry = entry.get("turn2_warm_reuse")
    if isinstance(t2_in_entry, dict):
        triple = _from_warm_dict(t2_in_entry)
        if any(v is not None for v in triple):
            return triple

    ms_e = entry.get("ttft_warm_ms")
    if ms_e is None:
        ms_e = entry.get("ttft_warm_reuse_ms")
    if ms_e is None:
        ms_e = entry.get(f"ttft_warm_{tag}_ms")
    c_e = entry.get("warm_cached_tokens")
    if c_e is None:
        c_e = entry.get(f"warm_cached_tokens_{tag}")
    p_e = entry.get("warm_prompt_tokens")
    if p_e is None:
        p_e = entry.get(f"warm_prompt_tokens_{tag}")
    if any(v is not None for v in (ms_e, c_e, p_e)):
        return ms_e, c_e, p_e

    for top_k in ("turn2_warm_reuse_by_tier", "turn2_warm_reuse"):
        top_blk = report.get(top_k)
        if not isinstance(top_blk, dict):
            continue
        by_t = top_blk.get(str(tier_ctx)) if str(tier_ctx) in top_blk else top_blk.get(tier_ctx)
        if isinstance(by_t, dict):
            triple = _from_warm_dict(by_t)
            if any(v is not None for v in triple):
                return triple
        if top_blk.get("anchor_ctx_tokens") == tier_ctx:
            triple = _from_warm_dict(top_blk)
            if any(v is not None for v in triple):
                return triple

    rep_metrics = report.get("metrics")
    if isinstance(rep_metrics, dict):
        ms_m = rep_metrics.get(f"ttft_warm_{tag}_ms")
        c_m = rep_metrics.get(f"warm_cached_tokens_{tag}")
        p_m = rep_metrics.get(f"warm_prompt_tokens_{tag}")
        if any(v is not None for v in (ms_m, c_m, p_m)):
            return ms_m, c_m, p_m

    return None, None, None


def _discover_companion_report(
    p_path: Path,
    pid: str,
    benv: Any,
    explicit_report: dict[str, Any] | Path | str | None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Resolve explicit or sibling `.report.json` companion for v3.0 Gate 1 audit."""
    if explicit_report is not None:
        if isinstance(explicit_report, dict):
            return explicit_report, []
        rep_p = Path(explicit_report)
        if not rep_p.is_file():
            return None, [f"{p_path}: Gate 1 — explicit bench_report '{rep_p}' does not exist"]
        try:
            loaded = json.loads(rep_p.read_text(encoding="utf-8"))
        except Exception as exc:
            return None, [f"{p_path}: Gate 1 — failed to parse companion report '{rep_p}': {exc}"]
        if not isinstance(loaded, dict):
            return None, [f"{p_path}: Gate 1 — companion report '{rep_p}' root must be a JSON object"]
        return loaded, []

    candidates: list[Path] = [p_path.with_suffix(".report.json")]
    if pid and p_path.stem != pid:
        candidates.append(p_path.parent / f"{pid}.report.json")
    if isinstance(benv, dict) and isinstance(benv.get("report_path"), str) and benv["report_path"].strip():
        rp = Path(benv["report_path"].strip())
        candidates.append(rp if rp.is_absolute() else (p_path.parent / rp))

    for cand_p in candidates:
        if cand_p.is_file():
            try:
                loaded = json.loads(cand_p.read_text(encoding="utf-8"))
            except Exception as exc:
                return None, [f"{p_path}: Gate 1 — failed to parse companion report '{cand_p}': {exc}"]
            if not isinstance(loaded, dict):
                return None, [f"{p_path}: Gate 1 — companion report '{cand_p}' root must be a JSON object"]
            return loaded, []
    return None, []


def _validate_v3_companion_report(
    cand: dict[str, Any],
    eff_cat: str,
    p_path: Path,
    report: dict[str, Any],
) -> list[str]:
    """Enforce v3.0 Gate 1 `.report.json` equivalence, calibration, per-tier completeness & warm consistency."""
    errs: list[str] = []
    benv = cand.get("bench_env") if isinstance(cand.get("bench_env"), dict) else {}
    metrics_d = cand.get("metrics") if isinstance(cand.get("metrics"), dict) else {}
    recipe = cand.get("recipe") if isinstance(cand.get("recipe"), dict) else {}
    launch_cmd = str(recipe.get("launch_cmd") or "")

    # 1. Version, mode, diagnostic flag, and evidence hash parity
    rep_ver = str(report.get("bench_spec_version") or "").strip()
    if rep_ver and rep_ver != "3.0":
        errs.append(
            f"{p_path}: Gate 1 — companion report bench_spec_version '{rep_ver}' disagrees with v3.0 profile"
        )
    rep_mode = str(report.get("mode") or "").strip().lower()
    if rep_mode != "full":
        errs.append(
            f"{p_path}: Gate 1 — companion report mode '{report.get('mode')}' must be 'full' for v3.0 certification"
        )
    if report.get("remote_diagnostic") is True:
        errs.append(
            f"{p_path}: Gate 1 — companion report has remote_diagnostic=true and cannot pass v3.0 certification"
        )
    rep_sha = str(report.get("evidence_sha256") or "").strip()
    yaml_sha = str(benv.get("evidence_sha256") or "").strip()
    if rep_sha and yaml_sha and rep_sha != yaml_sha:
        errs.append(
            f"{p_path}: Gate 1 — companion report evidence_sha256 ({rep_sha}) disagrees with YAML bench_env.evidence_sha256 ({yaml_sha})"
        )

    if eff_cat in ("image", "video"):
        rep_tm = report.get("timing_mode")
        if rep_tm is not None and str(rep_tm).strip() != str(cand.get("timing_mode") or "").strip():
            errs.append(
                f"{p_path}: Gate 1 — companion report timing_mode '{rep_tm}' disagrees with YAML timing_mode '{cand.get('timing_mode')}'"
            )
        rep_benv = report.get("bench_env")
        if isinstance(rep_benv, dict):
            r_sw = rep_benv.get("swapouts_delta")
            if not isinstance(r_sw, int) or isinstance(r_sw, bool) or r_sw != 0:
                errs.append(
                    f"{p_path}: Gate 1 — companion media report bench_env.swapouts_delta ({r_sw!r}) must be 0"
                )
        rep_m = report.get("metrics")
        if isinstance(rep_m, dict):
            for mk in ("gen_s", "effective_working_set_gib"):
                if not _is_pos_num(rep_m.get(mk)):
                    errs.append(f"{p_path}: Gate 1 — companion media report missing positive metrics.{mk}")
                elif _is_pos_num(metrics_d.get(mk)):
                    rv, yv = float(rep_m[mk]), float(metrics_d[mk])
                    if abs(yv - rv) > max(0.05, 0.01 * rv):
                        errs.append(
                            f"{p_path}: Gate 1 — YAML metrics.{mk}={yv} disagrees with companion report {rv}"
                        )
        return errs

    # 2. Preallocated / capped engine startup fingerprint equivalence
    if is_preallocated_or_capped_ctx_profile(cand):
        try:
            recipe_ctx = extract_server_ctx_limit_from_recipe_or_cmd(launch_cmd, recipe, profile=cand)
        except ValueError:
            recipe_ctx = None
        try:
            recipe_mem_mib = extract_splash_max_memory_mib(launch_cmd, recipe)
        except ValueError:
            recipe_mem_mib = None

        tested_ctx = report.get("tested_server_ctx_limit")
        if not isinstance(tested_ctx, int) or isinstance(tested_ctx, bool) or tested_ctx <= 0:
            errs.append(
                f"{p_path}: Gate 1 — v3.0 preallocated/capped engine companion report missing positive integer 'tested_server_ctx_limit'"
            )
        elif recipe_ctx is None or recipe_ctx != tested_ctx:
            errs.append(
                f"{p_path}: Gate 1 — preallocated engine recipe context ({recipe_ctx}) must equal companion report tested_server_ctx_limit ({tested_ctx})"
            )

        tested_mem = report.get("tested_max_memory_mib")
        if tested_mem is not None and (not isinstance(tested_mem, int) or isinstance(tested_mem, bool) or tested_mem <= 0):
            errs.append(
                f"{p_path}: Gate 1 — companion report tested_max_memory_mib ({tested_mem!r}) must be a positive integer or null"
            )
        elif recipe_mem_mib != tested_mem:
            errs.append(
                f"{p_path}: Gate 1 — preallocated engine recipe --max-memory ({recipe_mem_mib} MiB) must equal "
                f"companion report tested_max_memory_mib ({tested_mem} MiB)"
            )

    # 3. Per-tier context_curve calibration, lower bound, completeness & warm-reuse consistency
    cc = report.get("context_curve")
    if not isinstance(cc, dict) or not cc:
        errs.append(f"{p_path}: Gate 1 — v3.0 LLM/VLM companion report must include non-empty 'context_curve'")
        return errs

    curve_by_ctx: dict[int, dict[str, Any]] = {}
    for raw_k, raw_v in cc.items():
        if isinstance(raw_k, int) and not isinstance(raw_k, bool) and raw_k > 0:
            t_int = int(raw_k)
        elif isinstance(raw_k, str) and raw_k.strip().isdigit() and int(raw_k.strip()) > 0:
            t_int = int(raw_k.strip())
        else:
            errs.append(f"{p_path}: Gate 1 — companion report context_curve has invalid tier key {raw_k!r}")
            continue
        if not isinstance(raw_v, dict):
            errs.append(f"{p_path}: Gate 1 — companion report context_curve[{t_int}] must be a mapping")
            continue
        curve_by_ctx[t_int] = raw_v

    max_z_raw = cand.get("max_zero_swap_ctx")
    max_z_ctx = (
        int(max_z_raw)
        if isinstance(max_z_raw, int) and not isinstance(max_z_raw, bool) and max_z_raw >= 16384
        else None
    )
    yaml_tiers = _extract_measured_metric_tiers(metrics_d)
    required_tiers: set[int] = {4096}
    if max_z_ctx is not None:
        required_tiers.add(max_z_ctx)
        required_tiers.update(t for t in yaml_tiers if 4096 <= t <= max_z_ctx)
    else:
        required_tiers.update(t for t in yaml_tiers if t >= 4096)

    for req_t in sorted(required_tiers):
        if req_t not in curve_by_ctx:
            errs.append(
                f"{p_path}: Gate 1 — companion report context_curve missing required passed tier {req_t}"
            )

    tiers_to_audit = sorted(
        t for t in curve_by_ctx if (max_z_ctx is None or t <= max_z_ctx) or (t in required_tiers)
    )
    for t in tiers_to_audit:
        entry = curve_by_ctx[t]
        tag = _ctx_metric_tag(t)

        # (a) effective_prompt_target lower bound & <= 2.0% prompt token tolerance
        nom_raw = entry.get("nominal_target_tokens")
        if nom_raw is not None:
            if not isinstance(nom_raw, int) or isinstance(nom_raw, bool) or nom_raw != t:
                errs.append(
                    f"{p_path}: Gate 1 — context_curve[{t}].nominal_target_tokens ({nom_raw!r}) must equal {t}"
                )

        eff_target_raw = entry.get("effective_prompt_target")
        if eff_target_raw is None:
            eff_target_raw = entry.get("nominal_target_tokens")
        if eff_target_raw is None:
            eff_target_raw = entry.get("target_tokens")
        if eff_target_raw is None:
            eff_target_raw = t

        min_eff_target = max(1, t - _v3_tier_reserve_toks(t) - 128)
        eff_target_ok = False
        if not isinstance(eff_target_raw, int) or isinstance(eff_target_raw, bool) or eff_target_raw <= 0:
            errs.append(
                f"{p_path}: Gate 1 — context_curve[{t}].effective_prompt_target ({eff_target_raw!r}) must be a positive integer"
            )
        elif eff_target_raw > t:
            errs.append(
                f"{p_path}: Gate 1 — context_curve[{t}].effective_prompt_target ({eff_target_raw}) cannot exceed nominal tier {t}"
            )
        elif eff_target_raw < min_eff_target:
            errs.append(
                f"{p_path}: Gate 1 — context_curve[{t}].effective_prompt_target ({eff_target_raw}) violates anti-short-prompt "
                f"lower bound >= {min_eff_target} (nominal {t} - reserve {_v3_tier_reserve_toks(t)} - 128)"
            )
        else:
            eff_target_ok = True

        ptoks = entry.get("prompt_tokens")
        if not isinstance(ptoks, int) or isinstance(ptoks, bool) or ptoks <= 0:
            errs.append(
                f"{p_path}: Gate 1 — context_curve[{t}].prompt_tokens ({ptoks!r}) must be a positive integer"
            )
        elif eff_target_ok:
            err_pct = (abs(ptoks - eff_target_raw) / float(eff_target_raw)) * 100.0
            if err_pct > 2.0 + 1e-6:
                errs.append(
                    f"{p_path}: Gate 1 — context_curve[{t}] prompt_tokens={ptoks} deviates {err_pct:.2f}% (> 2.0%) "
                    f"from effective_prompt_target={eff_target_raw}"
                )

        if entry.get("within_tolerance") is False:
            errs.append(f"{p_path}: Gate 1 — context_curve[{t}].within_tolerance is false")

        cached_cold = entry.get("cached_tokens")
        if cached_cold is not None:
            if not isinstance(cached_cold, int) or isinstance(cached_cold, bool) or cached_cold < 0 or cached_cold >= 64:
                errs.append(
                    f"{p_path}: Gate 1 — context_curve[{t}].cached_tokens ({cached_cold!r}) violates cold-cache gate (< 64)"
                )

        # (b) Per-tier (PP / TG / TTFT / ws / swapouts) completeness & YAML parity
        for rk, yk, abs_tol in (
            ("pp_tok_s", f"pp_{tag}_tok_s", 0.25),
            ("tg_tok_s", f"tg_{tag}_tok_s", 0.25),
            ("ttft_s", f"ttft_{tag}_s", 0.05),
        ):
            rv = entry.get(rk)
            if not _is_pos_num(rv):
                errs.append(f"{p_path}: Gate 1 — context_curve[{t}] missing positive '{rk}'")
            elif _is_pos_num(metrics_d.get(yk)):
                yv = float(metrics_d[yk])
                rf = float(rv)
                if abs(yv - rf) > max(abs_tol, 0.01 * rf):
                    errs.append(
                        f"{p_path}: Gate 1 — YAML metrics.{yk}={yv} disagrees with companion report context_curve[{t}].{rk}={rf}"
                    )

        ws_val = None
        for ws_k in ("effective_working_set_gib", "ws_gib", f"ws_{tag}_gib"):
            if _is_pos_num(entry.get(ws_k)):
                ws_val = float(entry[ws_k])
                break
        if ws_val is None:
            errs.append(
                f"{p_path}: Gate 1 — context_curve[{t}] missing positive working-set field (effective_working_set_gib / ws_gib)"
            )
        elif _is_pos_num(metrics_d.get(f"ws_{tag}_gib")):
            y_ws = float(metrics_d[f"ws_{tag}_gib"])
            if abs(y_ws - ws_val) > max(0.05, 0.01 * ws_val):
                errs.append(
                    f"{p_path}: Gate 1 — YAML metrics.ws_{tag}_gib={y_ws} disagrees with companion report context_curve[{t}] working set {ws_val}"
                )

        sw_present = False
        sw_val = None
        for sw_k in ("swapouts_delta", "tier_swapouts_delta", "swapouts"):
            if sw_k in entry and entry[sw_k] is not None:
                sw_present = True
                sw_val = entry[sw_k]
                break
        if not sw_present:
            errs.append(
                f"{p_path}: Gate 1 — context_curve[{t}] missing per-tier swapouts_delta / swapouts telemetry"
            )
        elif not isinstance(sw_val, int) or isinstance(sw_val, bool) or sw_val != 0:
            errs.append(
                f"{p_path}: Gate 1 — context_curve[{t}] swapouts ({sw_val!r}) must be 0 for passed zero-swap tier"
            )

        # (c) Warm-reuse evidence & YAML/report warm token consistency
        y_ms = metrics_d.get(f"ttft_warm_{tag}_ms")
        y_cached = metrics_d.get(f"warm_cached_tokens_{tag}")
        y_prompt = metrics_d.get(f"warm_prompt_tokens_{tag}")
        yaml_has_warm = any(v is not None for v in (y_ms, y_cached, y_prompt))

        r_ms, r_cached, r_prompt = _extract_report_tier_warm_triple(report, t, entry)
        rep_has_warm = any(v is not None for v in (r_ms, r_cached, r_prompt))

        if yaml_has_warm:
            if not rep_has_warm or any(v is None for v in (r_ms, r_cached, r_prompt)):
                errs.append(
                    f"{p_path}: Gate 1 — YAML declares warm-reuse metrics for tier {t} without matching complete warm-reuse telemetry in companion report"
                )
            else:
                if y_cached != r_cached:
                    errs.append(
                        f"{p_path}: Gate 1 — YAML metrics.warm_cached_tokens_{tag}={y_cached!r} disagrees with "
                        f"companion report warm_cached_tokens={r_cached!r} for tier {t}"
                    )
                if y_prompt != r_prompt:
                    errs.append(
                        f"{p_path}: Gate 1 — YAML metrics.warm_prompt_tokens_{tag}={y_prompt!r} disagrees with "
                        f"companion report warm_prompt_tokens={r_prompt!r} for tier {t}"
                    )
                if _is_pos_num(y_ms) and _is_pos_num(r_ms):
                    if abs(float(y_ms) - float(r_ms)) > max(1.0, 0.01 * float(r_ms)):
                        errs.append(
                            f"{p_path}: Gate 1 — YAML metrics.ttft_warm_{tag}_ms={y_ms} disagrees with "
                            f"companion report ttft_warm_ms={r_ms} for tier {t}"
                        )
                elif y_ms != r_ms:
                    errs.append(
                        f"{p_path}: Gate 1 — invalid ttft_warm_ms parity for tier {t} (yaml={y_ms!r}, report={r_ms!r})"
                    )

        tier_ttft_val = entry.get("ttft_s") if _is_pos_num(entry.get("ttft_s")) else metrics_d.get(f"ttft_{tag}_s")
        usable_bound = cand.get("usable_ctx")
        needs_warm_relaxation = bool(
            _is_pos_num(tier_ttft_val)
            and 30.0 < float(tier_ttft_val) <= 60.0
            and (not isinstance(usable_bound, int) or isinstance(usable_bound, bool) or t <= usable_bound)
        )
        if needs_warm_relaxation:
            if not is_valid_v3_warm_reuse_evidence(t, r_ms, r_cached, r_prompt):
                errs.append(
                    f"{p_path}: Gate 1 — companion report tier {t} relies on warm relaxation (ttft={tier_ttft_val}s) "
                    f"but fails integer warm-reuse predicate (ttft_warm_ms={r_ms!r}, cached={r_cached!r}, prompt={r_prompt!r})"
                )
            if not yaml_has_warm or not is_valid_v3_warm_reuse_evidence(t, y_ms, y_cached, y_prompt):
                errs.append(
                    f"{p_path}: Gate 1 — YAML tier {t} relies on warm relaxation (ttft={tier_ttft_val}s) "
                    f"but fails integer warm-reuse predicate"
                )

    return errs


def _load_single_model_record(repo: Path, category: str, slug: str) -> ModelRecord | None:
    mdir = repo / "models" / category / slug
    meta_file = mdir / "meta.yaml"
    if not meta_file.is_file():
        return None
    meta = load_yaml_safe(meta_file.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        return None
    profiles: list[dict[str, Any]] = []
    pdir = mdir / "profiles"
    if pdir.is_dir():
        for pf in sorted(pdir.glob("*.yaml")):
            p = load_yaml_safe(pf.read_text(encoding="utf-8"))
            if not isinstance(p, dict):
                continue
            p["_file"] = str(pf.relative_to(repo))
            if (space := install_disk_gb(mdir.name, p)) is not None:
                p["install_disk_gb"] = space
            _attach_quant_quality(meta, p)
            profiles.append(p)
    return ModelRecord(slug=slug, category=category, path=mdir, meta=meta, profiles=profiles)


def _resolve_profile_context(
    profile_path: Path,
    cand: dict[str, Any],
    *,
    repo_root: Path | None = None,
    slug_hint: str | None = None,
    category_hint: str | None = None,
    preloaded_records: list[ModelRecord] | None = None,
) -> tuple[Path, str, str, dict[str, Any], ModelRecord | None, bool]:
    """Locate `(repo, category, slug, meta, model_record, is_in_repo_profiles_dir)` for any profile YAML."""
    p_abs = profile_path.resolve()
    in_repo_cat: str | None = None
    in_repo_slug: str | None = None
    inferred_repo: Path | None = repo_root.resolve() if repo_root else None
    is_in_profiles_dir = p_abs.parent.name == "profiles"

    parts = p_abs.parts
    for idx in range(len(parts) - 4):
        if parts[idx] == "models" and parts[idx + 3] == "profiles" and parts[idx + 1] in VALID_CATEGORIES:
            in_repo_cat = parts[idx + 1]
            in_repo_slug = parts[idx + 2]
            if inferred_repo is None:
                inferred_repo = Path(*parts[:idx]) if idx > 0 else Path("/")
            break

    if inferred_repo is None:
        try:
            inferred_repo = find_repo_root(p_abs.parent)
        except FileNotFoundError:
            inferred_repo = find_repo_root()

    # Fast path when profile resides directly inside `models/<cat>/<slug>/profiles/`
    if preloaded_records is None and in_repo_cat and in_repo_slug and not slug_hint:
        direct_rec = _load_single_model_record(inferred_repo, in_repo_cat, in_repo_slug)
        if direct_rec is not None:
            return inferred_repo, direct_rec.category, direct_rec.slug, dict(direct_rec.meta), direct_rec, is_in_profiles_dir

    all_records = preloaded_records if preloaded_records is not None else load_registry(inferred_repo, include_superseded=True)
    by_slug = {r.slug: r for r in all_records}

    slug = str(
        slug_hint
        or in_repo_slug
        or cand.get("model_slug")
        or cand.get("slug")
        or ((cand.get("bench_env") or {}).get("slug") if isinstance(cand.get("bench_env"), dict) else "")
        or ""
    ).strip()

    if not slug:
        cand_hf = str(cand.get("hf_repo") or "").strip().lower()
        if cand_hf:
            for r in all_records:
                if str(r.meta.get("source_repo") or "").strip().lower() == cand_hf:
                    slug = r.slug
                    break
                if any(str(p.get("hf_repo") or "").strip().lower() == cand_hf for p in r.profiles):
                    slug = r.slug
                    break
        if not slug:
            blob = f"{cand.get('profile_id', '')} {json.dumps(cand.get('recipe') or {})}".lower()
            for r in sorted(all_records, key=lambda x: len(x.slug), reverse=True):
                if r.slug.lower() in blob:
                    slug = r.slug
                    break

    rec = by_slug.get(slug) if slug else None
    if rec is not None:
        category = rec.category
        meta = dict(rec.meta)
    else:
        raw_cat = str(category_hint or in_repo_cat or cand.get("category") or "").strip().lower()
        if raw_cat in VALID_CATEGORIES:
            category = raw_cat
        else:
            metrics = cand.get("metrics") if isinstance(cand.get("metrics"), dict) else {}
            if any(k in metrics for k in ("gen_s", "total_s", "cold_e2e_s", "warm_gen_s")):
                category = "video" if ("frames" in metrics or "fps" in metrics) else "image"
            else:
                category = "llm"
        meta = {"slug": slug or "unknown-model", "category": category}
        if in_repo_cat and in_repo_slug:
            meta_file = inferred_repo / "models" / in_repo_cat / in_repo_slug / "meta.yaml"
            if meta_file.is_file():
                loaded_meta = load_yaml_safe(meta_file.read_text(encoding="utf-8"))
                if isinstance(loaded_meta, dict):
                    meta = loaded_meta

    return inferred_repo, category, slug or str(meta.get("slug") or ""), meta, rec, is_in_profiles_dir


def _extract_machine_calibration(ledger: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize Step 0 machine silicon calibration metrics across schema aliases."""
    if not isinstance(ledger, dict):
        return {}
    cal = ledger.get("calibration")
    if not isinstance(cal, dict):
        return {}
    ram_gb = int(ledger.get("ram_gb") or 0) if _is_num(ledger.get("ram_gb")) else 0

    dram_bw = None
    for k in ("dram_bw_gbs", "dram_bw_gb_s", "measured_dram_bw_gbs"):
        if _is_pos_num(cal.get(k)):
            dram_bw = float(cal[k])
            break

    nvme_gbs = None
    for k in ("nvme_seq_read_gb_s", "nvme_seq_read_gbs", "nvme_read_gb_s", "nvme_read_gbs"):
        if _is_pos_num(cal.get(k)):
            nvme_gbs = float(cal[k])
            break

    fp16_tf = float(cal["fp16_tflops"]) if _is_pos_num(cal.get("fp16_tflops")) else None
    bf16_tf = float(cal["bf16_tflops"]) if _is_pos_num(cal.get("bf16_tflops")) else None
    peak_tf = float(cal["peak_tflops"]) if _is_pos_num(cal.get("peak_tflops")) else (fp16_tf or bf16_tf)

    zero_sudo_gb: float | None = None
    for mb_k in ("zero_sudo_wired_limit_mb", "metal_working_set_mb", "stock_working_set_mb"):
        if _is_pos_num(cal.get(mb_k)):
            zero_sudo_gb = float(cal[mb_k]) / 1024.0
            break
    if zero_sudo_gb is None and _is_pos_num(cal.get("wired_limit_default_gb")):
        zero_sudo_gb = float(cal["wired_limit_default_gb"])
    if zero_sudo_gb is None:
        for map_k in ("working_set_mb", "wired_limits_mb"):
            sub = cal.get(map_k)
            if isinstance(sub, dict):
                for sk in ("zero_sudo", "default", "stock"):
                    if _is_pos_num(sub.get(sk)):
                        zero_sudo_gb = float(sub[sk]) / 1024.0
                        break

    sudo_gb: float | None = None
    if _is_pos_num(cal.get("sudo_wired_limit_mb")):
        sudo_gb = float(cal["sudo_wired_limit_mb"]) / 1024.0
    elif _is_pos_num(cal.get("wired_limit_sudo_gb")):
        sudo_gb = float(cal["wired_limit_sudo_gb"])
    else:
        for map_k in ("working_set_mb", "wired_limits_mb"):
            sub = cal.get(map_k)
            if isinstance(sub, dict) and _is_pos_num(sub.get("sudo")):
                sudo_gb = float(sub["sudo"]) / 1024.0
                break

    if zero_sudo_gb is None and ram_gb > 0:
        zero_sudo_gb = round(ram_gb * (0.75 if ram_gb >= 36 else 0.70), 2)
    if sudo_gb is None and ram_gb > 0:
        rec_mb, _ = recommend_wired_limits_mb(ram_gb)
        sudo_gb = round(rec_mb / 1024.0, 2)

    max_ceiling_gb = max(x for x in (zero_sudo_gb, sudo_gb) if x is not None) if (zero_sudo_gb or sudo_gb) else 0.0
    return {
        "dram_bw_gbs": dram_bw,
        "nvme_seq_read_gb_s": nvme_gbs,
        "fp16_tflops": fp16_tf,
        "bf16_tflops": bf16_tf,
        "peak_tflops": peak_tf,
        "zero_sudo_limit_gb": round(zero_sudo_gb, 2) if zero_sudo_gb is not None else None,
        "sudo_limit_gb": round(sudo_gb, 2) if sudo_gb is not None else None,
        "max_metal_ceiling_gb": round(max_ceiling_gb, 2),
    }


def _find_matching_machine_ledger(
    repo: Path,
    chip_family: str,
    ram_gb: int,
    machines_dir: Path | None = None,
) -> dict[str, Any] | None:
    mdir = machines_dir or (repo / "machines")
    if not mdir.is_dir() or not chip_family or ram_gb <= 0:
        return None
    direct = mdir / f"{chip_family}-{ram_gb}g.yaml"
    if direct.is_file():
        loaded = load_yaml_safe(direct.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            return loaded
    for mf in sorted(mdir.glob("*.yaml")):
        loaded = load_yaml_safe(mf.read_text(encoding="utf-8"))
        if (
            isinstance(loaded, dict)
            and normalize_chip_family(str(loaded.get("chip") or "")) == chip_family
            and int(loaded.get("ram_gb") or 0) == ram_gb
        ):
            return loaded
    return None


def _profile_uses_lossy_kv_or_surgery(cand: dict[str, Any]) -> tuple[bool, bool]:
    recipe = cand.get("recipe") if isinstance(cand.get("recipe"), dict) else {}
    patches = recipe.get("patches") if isinstance(recipe.get("patches"), list) else []
    ablation = cand.get("ablation_steps") if isinstance(cand.get("ablation_steps"), list) else []
    blob = " ".join(
        [
            str(cand.get("quantization") or ""),
            str(cand.get("profile_id") or ""),
            str(recipe.get("launch_cmd") or ""),
            str(recipe.get("omlx_recipe") or ""),
            json.dumps(recipe.get("flags") or {}, ensure_ascii=False),
            json.dumps(ablation, ensure_ascii=False),
        ]
    )
    has_lossy_kv = bool(_LOSSY_KV_RE.search(blob))
    has_surgery = any(
        isinstance(pt, dict) and str(pt.get("kind") or "") == "weight-surgery" for pt in patches
    ) or bool(_WEIGHT_SURGERY_RE.search(blob))
    return has_lossy_kv, has_surgery


def _match_v21_modifier_floor_key(entry: dict[str, Any]) -> str | None:
    """Resolve a runtime_modifier entry's `id`/`modifier_id`/`kind` to a canonical `V21_MODIFIER_FLOORS` key."""
    candidates: list[str] = []
    for k in ("id", "modifier_id", "kind"):
        raw = entry.get(k)
        if isinstance(raw, str) and raw.strip():
            norm = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
            if norm:
                candidates.append(norm)
    for norm in candidates:
        if norm in V21_MODIFIER_FLOORS:
            return norm
    for norm in candidates:
        if "weights_auto" in norm or "splash_weights" in norm:
            return "splash_weights_auto"
        if "nvfp4" in norm:
            return "nvfp4_kv"
        if "tq4" in norm:
            return "tq4_kv"
        if "q4_0" in norm or "q4kv" in norm:
            return "q4_0_kv"
        if "tq8" in norm:
            return "tq8_kv"
        if "q8_0" in norm or "q8kv" in norm:
            return "q8_0_kv"
        if "int8" in norm:
            return "int8_kv"
        if "bf16_to_fp16" in norm or "fp16_cast" in norm or "fp16_surgery" in norm or norm == "weight_surgery":
            return "bf16_to_fp16"
    return None


def _check_quant_quality_floors(category: str, resolved_qq: dict[str, Any], path: Path) -> list[str]:
    """Verify two-layer `quant_quality` (`variants` + `runtime_modifiers`) fidelity floors (v2.0 & v2.1)."""
    errs: list[str] = []
    entries: list[tuple[str, str, dict[str, Any]]] = []
    if isinstance(resolved_qq.get("variant"), dict):
        entries.append(("variant", f"quant_quality.variant['{resolved_qq.get('variant_id')}']", resolved_qq["variant"]))
    elif resolved_qq.get("variant_id"):
        entries.append(("variant", f"quant_quality['{resolved_qq.get('variant_id')}']", resolved_qq))
    for mod in resolved_qq.get("runtime_modifiers") or []:
        if isinstance(mod, dict):
            entries.append(("runtime_modifier", f"quant_quality.runtime_modifiers['{mod.get('id', 'mod')}']", mod))
    if not entries:
        entries.append(("variant", "quant_quality", resolved_qq))

    for kind, label, entry in entries:
        if entry.get("passed") is False:
            errs.append(f"{path}: Gate 2 fidelity failure — {label}.passed is false")

        is_v21 = str(entry.get("quality_eval_version") or "").strip() == "2.1"

        if is_v21 and kind == "variant":
            eval_eng = entry.get("eval_engine")
            if isinstance(eval_eng, str) and "proxy" in eval_eng.lower():
                errs.append(
                    f"{path}: Gate 2 fidelity failure — {label}.eval_engine='{eval_eng}' is a proxy approximation "
                    "(v2.1 requires real weight-file evaluation)"
                )

            if entry.get("fine_tune_derivative") is True:
                if not isinstance(entry.get("derivative_base"), str) or not str(entry.get("derivative_base")).strip():
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.fine_tune_derivative=true requires non-empty derivative_base"
                    )
                if not isinstance(entry.get("summary"), str) or not str(entry.get("summary")).strip():
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.fine_tune_derivative=true requires clear summary disclosure"
                    )

            ev = evaluate_v21_fidelity(entry, category=category)
            if not ev["passed"]:
                for reason in ev["reasons"]:
                    errs.append(f"{path}: Gate 2 fidelity failure — {label} fails v2.1 floor: {reason}")

            decl_grade = entry.get("fidelity_grade")
            if decl_grade is not None:
                if not isinstance(decl_grade, int) or isinstance(decl_grade, bool) or decl_grade not in VALID_FIDELITY_GRADES:
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.fidelity_grade={decl_grade!r} must be an int in 1..4"
                    )
                elif not ev["passed"]:
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.fidelity_grade={decl_grade} invalid when v2.1 metrics fail Gate 2"
                    )
                elif ev["grade"] is not None and decl_grade != ev["grade"]:
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.fidelity_grade={decl_grade} disagrees with computed "
                        f"bucket-floor grade {ev['grade']} (recovery_grade={ev['grade_from_recovery']}, kld_grade={ev['grade_from_kld']})"
                    )
                elif ev["grade"] is None and str(entry.get("ref_kind") or "").strip() == "none_absolute_only":
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.fidelity_grade={decl_grade} cannot be set under "
                        "ref_kind='none_absolute_only' without kld_4domain"
                    )
            continue

        if is_v21 and kind == "runtime_modifier":
            floor_key = _match_v21_modifier_floor_key(entry)
            limits = V21_MODIFIER_FLOORS.get(floor_key, {}) if floor_key else {}
            max_kld_delta = float(limits.get("max_kld_delta", 0.15))
            for dk in ("logit_kld_delta", "kld_delta"):
                if _is_num(entry.get(dk)) and float(entry[dk]) > max_kld_delta:
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.{dk}={entry[dk]} exceeds {max_kld_delta} "
                        f"v2.1 runtime KLD delta ceiling ({floor_key or 'default'})"
                    )

            max_drop = limits.get("max_capability_drop_pp")
            if max_drop is not None:
                max_drop_f = float(max_drop)
                if _is_num(entry.get("capability_delta_pp")) and float(entry["capability_delta_pp"]) < -max_drop_f:
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.capability_delta_pp={entry['capability_delta_pp']} pp "
                        f"exceeds -{max_drop_f:g} pp capability drop ceiling ({floor_key})"
                    )
                if _is_num(entry.get("capability_drop_pp")) and float(entry["capability_drop_pp"]) > max_drop_f:
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.capability_drop_pp={entry['capability_drop_pp']} pp "
                        f"exceeds {max_drop_f:g} pp capability drop ceiling ({floor_key})"
                    )

            min_16k = float(limits.get("min_needle_16k_pct", 80.0))
            min_32k = float(limits.get("min_needle_32k_pct", 70.0))
            for ndl_k, floor in (("needle_16k_pct", min_16k), ("needle_pass_pct", min_16k), ("needle_32k_pct", min_32k)):
                if _is_num(entry.get(ndl_k)) and float(entry[ndl_k]) < floor:
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.{ndl_k}={entry[ndl_k]}% falls below "
                        f"{floor:g}% v2.1 retrieval floor ({floor_key or 'default'})"
                    )

            if limits.get("require_zero_clamped"):
                if "clamped_count" in entry and entry["clamped_count"] is not None:
                    cc = entry["clamped_count"]
                    if not isinstance(cc, int) or isinstance(cc, bool) or cc != 0:
                        errs.append(
                            f"{path}: Gate 2 fidelity failure — {label}.clamped_count={cc} violates zero-clamped floor ({floor_key})"
                        )

            for loop_k in ("ngram_loop_rate", "loop_rate_pct"):
                if _is_num(entry.get(loop_k)) and float(entry[loop_k]) > 2.0:
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.{loop_k}={entry[loop_k]}% exceeds 2.0% repetition ceiling"
                    )
            if _is_num(entry.get("truncation_rate_pct")) and float(entry["truncation_rate_pct"]) > 2.0:
                errs.append(
                    f"{path}: Gate 2 fidelity failure — {label}.truncation_rate_pct={entry['truncation_rate_pct']}% exceeds 2.0% truncation ceiling"
                )
            if category in ("image", "video"):
                if _is_num(entry.get("lpips")) and float(entry["lpips"]) > 0.25:
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.lpips={entry['lpips']} exceeds 0.25 perceptual distance ceiling"
                    )
                if _is_num(entry.get("ssim")) and float(entry["ssim"]) < 0.80:
                    errs.append(
                        f"{path}: Gate 2 fidelity failure — {label}.ssim={entry['ssim']} falls below 0.80 structural similarity floor"
                    )
            continue

        # === Legacy v2.0 Gate 2 fidelity floors (100% preserved for existing v2.0 entries) ===
        for kld_k in ("kld", "kld_wiki", "kld_code"):
            if _is_num(entry.get(kld_k)) and float(entry[kld_k]) > 0.35:
                errs.append(
                    f"{path}: Gate 2 fidelity failure — {label}.{kld_k}={entry[kld_k]} exceeds 0.35 KLD ceiling"
                )
        for dk in ("logit_kld_delta", "kld_delta"):
            if _is_num(entry.get(dk)) and float(entry[dk]) > 0.15:
                errs.append(
                    f"{path}: Gate 2 fidelity failure — {label}.{dk}={entry[dk]} exceeds 0.15 runtime KLD delta ceiling"
                )
        for ret_k in ("humaneval_retention_pct", "gsm8k_retention_pct", "retention_pct"):
            if _is_num(entry.get(ret_k)) and float(entry[ret_k]) < 85.0:
                errs.append(
                    f"{path}: Gate 2 fidelity failure — {label}.{ret_k}={entry[ret_k]}% falls below 85.0% retention floor"
                )
        for pass_k in ("humaneval_pass_pct", "gsm8k_pass_pct"):
            if _is_num(entry.get(pass_k)) and float(entry[pass_k]) < 40.0:
                errs.append(
                    f"{path}: Gate 2 fidelity failure — {label}.{pass_k}={entry[pass_k]}% falls below 40.0% capability floor"
                )
        for ndl_k, floor in (("needle_16k_pct", 80.0), ("needle_pass_pct", 80.0), ("needle_32k_pct", 70.0)):
            if _is_num(entry.get(ndl_k)) and float(entry[ndl_k]) < floor:
                errs.append(
                    f"{path}: Gate 2 fidelity failure — {label}.{ndl_k}={entry[ndl_k]}% falls below {floor:.0f}% retrieval floor"
                )
        for loop_k in ("ngram_loop_rate", "loop_rate_pct"):
            if _is_num(entry.get(loop_k)) and float(entry[loop_k]) > 2.0:
                errs.append(
                    f"{path}: Gate 2 fidelity failure — {label}.{loop_k}={entry[loop_k]}% exceeds 2.0% repetition ceiling"
                )
        if category in ("image", "video"):
            if _is_num(entry.get("lpips")) and float(entry["lpips"]) > 0.25:
                errs.append(
                    f"{path}: Gate 2 fidelity failure — {label}.lpips={entry['lpips']} exceeds 0.25 perceptual distance ceiling"
                )
            if _is_num(entry.get("ssim")) and float(entry["ssim"]) < 0.80:
                errs.append(
                    f"{path}: Gate 2 fidelity failure — {label}.ssim={entry['ssim']} falls below 0.80 structural similarity floor"
                )
    return errs


def certify_profile(
    profile_path: Path | str,
    *,
    repo_root: Path | str | None = None,
    machine_ledger: dict[str, Any] | None = None,
    slug: str | None = None,
    category: str | None = None,
    in_place: bool = False,
    bench_report: dict[str, Any] | Path | str | None = None,
    peer_profiles: list[dict[str, Any]] | None = None,
    _preloaded_records: list[ModelRecord] | None = None,
) -> dict[str, Any]:
    """Run Layer 1 Five-Gate M2M-OCP certification on a single Profile YAML."""
    p_path = Path(profile_path)
    repo_override = Path(repo_root).resolve() if repo_root else None

    if not p_path.is_file() and repo_override is not None and (repo_override / p_path).is_file():
        p_path = repo_override / p_path

    if not p_path.is_file():
        err_msg = f"{p_path}: profile YAML file does not exist"
        empty_gates = {
            f"gate_{i}": {"passed": False, "errors": [err_msg] if i == 1 else [], "warnings": [], "details": {}}
            for i in range(1, 6)
        }
        return {
            "passed": False,
            "file": str(p_path),
            "slug": slug or "",
            "category": category or "llm",
            "profile_id": p_path.stem,
            "track": {"chip_family": "", "ram_gb": 0, "precision_tier": "4bit", "requires_sudo": False},
            "gates": empty_gates,
            "silicon_limit_certified": False,
            "community_bounty_target": False,
            "evolution_status": "INVALID_PROFILE",
            "superseded_candidates": [],
            "errors": [err_msg],
            "warnings": [],
        }

    try:
        cand = load_yaml_safe(p_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        cand = None
        yaml_err = f"{p_path}: invalid YAML syntax: {exc}"
    else:
        yaml_err = ""

    if not isinstance(cand, dict):
        err_msg = yaml_err or f"{p_path}: root must be a YAML mapping"
        empty_gates = {
            f"gate_{i}": {"passed": False, "errors": [err_msg] if i == 1 else [], "warnings": [], "details": {}}
            for i in range(1, 6)
        }
        return {
            "passed": False,
            "file": str(p_path),
            "slug": slug or "",
            "category": category or "llm",
            "profile_id": p_path.stem,
            "track": {"chip_family": "", "ram_gb": 0, "precision_tier": "4bit", "requires_sudo": False},
            "gates": empty_gates,
            "silicon_limit_certified": False,
            "community_bounty_target": False,
            "evolution_status": "INVALID_PROFILE",
            "superseded_candidates": [],
            "errors": [err_msg],
            "warnings": [],
        }

    repo, eff_cat, eff_slug, meta, rec, is_in_profiles_dir = _resolve_profile_context(
        p_path,
        cand,
        repo_root=repo_override,
        slug_hint=slug,
        category_hint=category,
        preloaded_records=_preloaded_records,
    )
    pid = str(cand.get("profile_id") or p_path.stem)
    spec_ver = str(cand.get("bench_spec_version") or "1.0").strip()
    evidence_tier = str(cand.get("evidence_tier") or ("lab-audited" if spec_ver == "1.0" else "standard")).strip()
    track_chip, track_ram, track_prec, track_sudo = profile_track_key(cand)
    track_dict = {
        "chip_family": track_chip,
        "ram_gb": track_ram,
        "precision_tier": track_prec,
        "requires_sudo": track_sudo,
    }

    g1_errs: list[str] = []
    g1_warns: list[str] = []
    g2_errs: list[str] = []
    g2_warns: list[str] = []
    g3_errs: list[str] = []
    g3_warns: list[str] = []
    g4_errs: list[str] = []
    g4_warns: list[str] = []
    g5_errs: list[str] = []
    g5_warns: list[str] = []

    # Allow external scratch YAML files (outside `profiles/`) to use a temporary filename with a warning
    schema_check_path = p_path
    if not is_in_profiles_dir and pid and SLUG_RE.match(pid) and p_path.stem != pid:
        schema_check_path = p_path.with_name(f"{pid}.yaml")
        g1_warns.append(
            f"{p_path}: scratch filename '{p_path.name}' differs from profile_id '{pid}'; "
            f"rename to '{pid}.yaml' before placing under models/{eff_cat}/{eff_slug}/profiles/"
        )

    if is_in_profiles_dir and rec is None and not (repo / "models" / eff_cat / eff_slug / "meta.yaml").is_file():
        g1_errs.append(f"{p_path}: parent model '{eff_cat}/{eff_slug}' is missing meta.yaml")

    # Resolve two-layer quant_quality BEFORE schema & OCP validation so v3.0 gates inspect real fidelity.
    meta_has_qq = isinstance(meta.get("quant_quality"), dict) and bool(meta.get("quant_quality"))
    resolved_qq = resolve_profile_quant_quality(meta, cand) if meta_has_qq else None

    raw_schema_errs = validate_profile(
        cand,
        eff_cat,
        schema_check_path,
        meta=meta,
        resolved_qq=resolved_qq,
    )
    for err in raw_schema_errs:
        low_e = err.lower()
        if "ablation_steps" in low_e or "occam's razor" in low_e:
            g3_errs.append(err)
        elif (
            "minimum usability gate" in low_e
            or "quality_check" in low_e
            or "fidelity_status" in low_e
            or "unregistered lossy" in low_e
        ):
            g2_errs.append(err)
        elif ("experimental profile" in low_e or "l1_constrained_16k" in low_e) and (
            "recommended" in low_e or "daily-best" in low_e
        ):
            g4_errs.append(err)
        else:
            g1_errs.append(err)

    # === Gate 1: Physical Reality & Supply-Chain Reproducibility ===
    benv = cand.get("bench_env")
    if spec_ver in ("2.0", "3.0"):
        if not isinstance(benv, dict):
            g1_errs.append(f"{p_path}: Gate 1 — v{spec_ver} profile must include a 'bench_env' telemetry mapping")
        else:
            if eff_cat in ("llm", "vlm") and benv.get("prompt_token_tolerance_pct") is None:
                g1_errs.append(
                    f"{p_path}: Gate 1 — v{spec_ver} LLM/VLM bench_env must record prompt_token_tolerance_pct <= 2.0"
                )
    if isinstance(benv, dict):
        if benv.get("telemetry_valid") is False:
            g1_errs.append(
                f"{p_path}: Gate 1 — bench_env.telemetry_valid is false (failed/regressed vm_stat or pmset telemetry cannot pass zero-swap admission)"
            )
        tstate = benv.get("thermal_state")
        if tstate is not None:
            ts_str = str(tstate).strip().lower()
            if ts_str not in VALID_THERMAL_STATES:
                g1_errs.append(
                    f"{p_path}: Gate 1 — invalid bench_env.thermal_state '{tstate}' "
                    f"(must be one of {list(VALID_THERMAL_STATES)}; unknown/throttled/critical runs cannot be admitted)"
                )
            elif ts_str == "serious":
                g1_warns.append(f"{p_path}: Gate 1 — bench_env.thermal_state is 'serious' (verify passive cooling margin)")
        elif spec_ver in ("2.0", "3.0"):
            g1_errs.append(
                f"{p_path}: Gate 1 — v{spec_ver} bench_env must record pmset thermal_state in {list(VALID_THERMAL_STATES)}"
            )

        ev_ref = benv.get("evidence_ref")
        if ev_ref not in (None, ""):
            ev_ref_str = str(ev_ref).strip()
            if _HOST_PATH_LEAK_RE.search(ev_ref_str):
                g1_errs.append(f"{p_path}: Gate 1 — bench_env.evidence_ref contains unsanitized host user path")
            ev_sha = benv.get("evidence_sha256")
            if not isinstance(ev_sha, str) or not HEX_SHA256_RE.match(ev_sha.strip()):
                g1_errs.append(
                    f"{p_path}: Gate 1 — bench_env.evidence_sha256 (64-char hex SHA256) is required when evidence_ref is set"
                )

    if spec_ver == "3.0":
        companion_report, rep_load_errs = _discover_companion_report(p_path, pid, benv, bench_report)
        g1_errs.extend(rep_load_errs)
        if companion_report is not None:
            g1_errs.extend(_validate_v3_companion_report(cand, eff_cat, p_path, companion_report))

    raw_yaml_str = p_path.read_text(encoding="utf-8")
    if _HOST_PATH_LEAK_RE.search(raw_yaml_str):
        g1_errs.append(f"{p_path}: Gate 1 — profile YAML contains unsanitized local host user path (/Users/<user>/)")

    g1_errs.extend(
        validate_supply_chain_lock(
            repo,
            cand,
            meta=meta,
            enforce_third_party_hf_rev=True,
        )
    )
    if (
        spec_ver in ("1.0", "1.1")
        and str(cand.get("verified_by") or "").strip().lower() == "pomavia lab"
        and not cand.get("hf_revision")
        and cand.get("hf_repo")
        and _is_third_party_hf_repo(str(cand.get("hf_repo")), meta)
    ):
        g1_warns.append(
            f"{p_path}: Gate 1 — legacy v{spec_ver} profile uses third-party hf_repo '{cand.get('hf_repo')}' without hf_revision SHA"
        )

    # === Gate 2: Intelligence & Media Fidelity ===
    ut = classify_usability_tier(eff_cat, cand)
    if ut["tier"] == "unusable" and not any("minimum usability gate" in e for e in g2_errs):
        g2_errs.append(f"{p_path}: Gate 2 — profile usability tier is 'unusable' ({ut['reason']})")

    qc = cand.get("quality_check")
    if isinstance(qc, dict) and qc.get("passed") is False:
        g2_errs.append(f"{p_path}: Gate 2 — quality_check.passed must be true")

    telemetry_sources = [d for d in (benv, qc) if isinstance(d, dict)]
    for src_d in telemetry_sources:
        for loop_k in ("n_gram_loop_rate", "ngram_loop_rate", "loop_rate_pct"):
            if loop_k in src_d and src_d[loop_k] is not None:
                if not _is_num(src_d[loop_k]) or float(src_d[loop_k]) != 0.0:
                    g2_errs.append(
                        f"{p_path}: Gate 2 — runtime {loop_k}={src_d[loop_k]} violates zero repetition loop gate (must be 0)"
                    )
        for det_k in ("deterministic", "deterministic_passed", "smoke_passed"):
            if det_k in src_d and src_d[det_k] is False:
                g2_errs.append(f"{p_path}: Gate 2 — runtime {det_k} check failed")
        for pstd_k in ("pixel_std", "image_pixel_std", "frame_pixel_std"):
            if pstd_k in src_d and src_d[pstd_k] is not None:
                if not _is_num(src_d[pstd_k]) or float(src_d[pstd_k]) <= 0.5:
                    g2_errs.append(
                        f"{p_path}: Gate 2 — media {pstd_k}={src_d[pstd_k]} indicates blank/black/corrupt frame (must be > 0.5)"
                    )
        for mdiff_k in ("frame_motion_diff", "motion_diff"):
            if mdiff_k in src_d and src_d[mdiff_k] is not None:
                if not _is_num(src_d[mdiff_k]) or float(src_d[mdiff_k]) <= 1e-4:
                    g2_errs.append(
                        f"{p_path}: Gate 2 — video {mdiff_k}={src_d[mdiff_k]} indicates frozen/static frames (must be > 0)"
                    )
        if "audio_non_empty" in src_d and src_d["audio_non_empty"] is False:
            g2_errs.append(f"{p_path}: Gate 2 — media audio_non_empty=false (empty/silent required audio track)")
        if "audio_rms" in src_d and src_d["audio_rms"] is not None:
            if not _is_num(src_d["audio_rms"]) or float(src_d["audio_rms"]) <= 0.0:
                g2_errs.append(f"{p_path}: Gate 2 — media audio_rms={src_d['audio_rms']} must be > 0")

    is_sub4bit = track_prec in ("3bit", "2bit", "sub2bit")
    has_lossy_kv, has_surgery = _profile_uses_lossy_kv_or_surgery(cand)
    needs_qq = is_sub4bit or has_lossy_kv or has_surgery
    explicit_qq_ref = str(cand.get("quant_quality_ref") or "").strip()

    if explicit_qq_ref and meta_has_qq and resolved_qq is None:
        g2_errs.append(
            f"{p_path}: Gate 2 — quant_quality_ref '{explicit_qq_ref}' does not resolve in models/{eff_cat}/{eff_slug}/meta.yaml"
        )
    if resolved_qq is not None:
        g2_errs.extend(_check_quant_quality_floors(eff_cat, resolved_qq, p_path))
        if is_sub4bit and resolved_qq.get("variant_id") is None and isinstance(meta["quant_quality"].get("variants"), (dict, list)):
            if spec_ver in ("2.0", "3.0") and evidence_tier == "lab-audited":
                g2_errs.append(
                    f"{p_path}: Gate 2 — <4-bit ({track_prec}) v{spec_ver} lab-audited profile failed to match a weight variant in meta.yaml quant_quality.variants"
                )
        if (has_lossy_kv or has_surgery) and not resolved_qq.get("runtime_modifiers"):
            if (
                spec_ver in ("2.0", "3.0")
                and evidence_tier == "lab-audited"
                and isinstance(meta["quant_quality"].get("runtime_modifiers"), (dict, list))
            ):
                g2_errs.append(
                    f"{p_path}: Gate 2 — lossy KV / weight-surgery v{spec_ver} lab-audited profile failed to match meta.yaml quant_quality.runtime_modifiers"
                )
    elif needs_qq:
        reasons_qq = []
        if is_sub4bit:
            reasons_qq.append(f"<{4}-bit weights ({track_prec})")
        if has_lossy_kv:
            reasons_qq.append("<16-bit lossy KV cache")
        if has_surgery:
            reasons_qq.append("weight surgery")
        reason_str = ", ".join(reasons_qq)
        if (spec_ver in ("2.0", "3.0") and evidence_tier == "lab-audited") or meta_has_qq:
            g2_errs.append(
                f"{p_path}: Gate 2 — profile uses {reason_str} and requires matching fidelity card in "
                f"models/{eff_cat}/{eff_slug}/meta.yaml -> quant_quality"
            )
        else:
            g2_warns.append(
                f"{p_path}: Gate 2 — profile uses {reason_str} without meta.yaml -> quant_quality entry yet "
                f"(allowed for spec v{spec_ver} / {evidence_tier} pending Lab shared quality card)"
            )

    # === Gate 3: SKU-Calibrated Roofline Squeeze & Occam's Razor ===
    eff_ledger = machine_ledger or _find_matching_machine_ledger(repo, track_chip, track_ram)
    cal_info = _extract_machine_calibration(eff_ledger)
    rf = compute_profile_roofline(eff_cat, meta, cand)
    eta_pct = float(rf.get("primary_pct") or 0.0)

    metrics_d = cand.get("metrics") if isinstance(cand.get("metrics"), dict) else {}
    is_hybrid_offload = str(cand.get("mode") or "") in ("table-offload", "moe-offload", "double-hybrid")
    ssd_gbs = 0.0
    for ssd_k in ("ssd_peak_gb_s", "nvme_read_gb_s", "nvme_read_gbs", "nvme_seq_read_gb_s"):
        if _is_pos_num(metrics_d.get(ssd_k)):
            ssd_gbs = float(metrics_d[ssd_k])
            break
    if ssd_gbs <= 0.0 and _is_pos_num(rf.get("nvme_gbs")):
        ssd_gbs = float(rf["nvme_gbs"])

    cal_nvme_gbs = cal_info.get("nvme_seq_read_gb_s")
    calibrated_nvme_pct: float | None = None
    if is_hybrid_offload and ssd_gbs > 0.0 and _is_pos_num(cal_nvme_gbs):
        calibrated_nvme_pct = round((ssd_gbs / float(cal_nvme_gbs)) * 100.0, 1)

    silicon_limit_certified = bool(
        eta_pct >= 75.0
        or rf.get("gate") == "roofline_optimal"
        or (calibrated_nvme_pct is not None and calibrated_nvme_pct >= 85.0)
    )
    eff_primary_pct = max(eta_pct, calibrated_nvme_pct or 0.0) if silicon_limit_certified else eta_pct
    community_bounty_target = bool(eff_primary_pct < 60.0 and not silicon_limit_certified)

    ba_val = cand.get("bottleneck_audit")
    if ba_val is not None:
        if isinstance(ba_val, str) and len(ba_val.strip()) < 8:
            g3_errs.append(f"{p_path}: Gate 3 — bottleneck_audit string is too short to explain multi-engine root cause")
        elif isinstance(ba_val, dict):
            if "engines_compared" in ba_val and (
                not isinstance(ba_val["engines_compared"], list) or len(ba_val["engines_compared"]) == 0
            ):
                g3_errs.append(f"{p_path}: Gate 3 — bottleneck_audit.engines_compared must be a non-empty list")

    active_model_peers: list[dict[str, Any]] = [
        p for p in (rec.profiles if rec else []) if str(p.get("status", "active") or "active") != "superseded"
    ]
    if peer_profiles is not None:
        merged_by_id: dict[str, dict[str, Any]] = {
            str(p.get("profile_id") or f"_idx_{i}"): p for i, p in enumerate(active_model_peers)
        }
        for i, pp in enumerate(peer_profiles):
            if not isinstance(pp, dict):
                continue
            pp_id = str(pp.get("profile_id") or f"_extra_{i}")
            if str(pp.get("status", "active") or "active") == "superseded":
                merged_by_id.pop(pp_id, None)
            else:
                merged_by_id[pp_id] = pp
        active_model_peers = list(merged_by_id.values())

    ocp_rf_input = {**rf, "primary_pct": eff_primary_pct}
    ocp_errs = validate_ocp_gates(
        cand,
        eff_cat,
        schema_check_path,
        peer_profiles=active_model_peers,
        roofline_info=ocp_rf_input,
        enforce_on_v1=False,
        meta=meta,
        resolved_qq=resolved_qq,
    )
    for err in ocp_errs:
        if "Gate 3" in err:
            g3_errs.append(err)
        else:
            g4_errs.append(err)

    if community_bounty_target and spec_ver == "1.0" and not ba_val:
        g3_warns.append(
            f"{p_path}: Gate 3 — legacy v1.0 Roofline utilization is {eta_pct:.1f}% (<60%) without bottleneck_audit "
            "(tagged community_bounty_target)"
        )

    # === Gate 4: Recommendation Anti-Gaming Sanity (including 4D Trade-Off Check) ===
    is_daily_primary = bool((cand.get("tier_recommended") is True) or (cand.get("role_tag") == "daily-best"))
    for td_k in ("tradeoffs", "four_d_tradeoffs", "trade_offs"):
        if td_k in cand and cand[td_k] is not None:
            td_v = cand[td_k]
            if isinstance(td_v, str):
                if not td_v.strip():
                    g4_errs.append(f"{p_path}: Gate 4 — {td_k} cannot be an empty string")
            elif isinstance(td_v, dict):
                if not td_v or any(v in (None, "", [], {}) for v in td_v.values()):
                    g4_errs.append(f"{p_path}: Gate 4 — structured {td_k} mapping cannot contain empty dimensions")
            else:
                g4_errs.append(f"{p_path}: Gate 4 — {td_k} must be a structured mapping or non-empty string")
        elif td_k in cand and cand[td_k] is None and is_daily_primary:
            g4_errs.append(f"{p_path}: Gate 4 — {td_k} cannot be null on a daily-best/tier_recommended profile")

    if "notes" in cand and cand["notes"] is not None:
        if not isinstance(cand["notes"], str) or not cand["notes"].strip():
            g4_errs.append(f"{p_path}: Gate 4 — notes must be a non-empty string when declared")

    if is_daily_primary and spec_ver in ("2.0", "3.0"):
        has_mem_disclosure = (
            _is_pos_num(metrics_d.get("peak_wired_gb"))
            or _is_pos_num(metrics_d.get("peak_mlx_gb"))
            or (spec_ver == "3.0" and _is_pos_num(metrics_d.get("effective_working_set_gib")))
        )
        if not has_mem_disclosure:
            g4_errs.append(
                f"{p_path}: Gate 4 — v{spec_ver} daily-best/tier_recommended profile must disclose measured peak_wired_gb (4D memory trade-off)"
            )
        if (is_sub4bit or has_lossy_kv) and not any(
            cand.get(k) for k in ("notes", "tradeoffs", "four_d_tradeoffs", "trade_offs")
        ):
            g4_warns.append(
                f"{p_path}: Gate 4 — daily-best profile uses lossy compression ({track_prec}); recommend explicit 'notes' or 'tradeoffs' summary"
            )

    # === Gate 5: 4D Same-Track Fair Evolution ===
    is_superseded_doc = str(cand.get("status", "active") or "active") == "superseded"
    existing_same_id = next((p for p in active_model_peers if p.get("profile_id") == pid), None)
    repo_pfile = (
        (repo / "models" / eff_cat / eff_slug / "profiles" / f"{pid}.yaml").resolve()
        if eff_slug
        else None
    )

    admitted_in_ledger = False
    if isinstance(eff_ledger, dict):
        norm_m = _normalize_ledger_models(eff_ledger)
        adm_info = norm_m.get(eff_slug)
        if adm_info and adm_info["state"] == "admitted" and pid in adm_info["profiles"]:
            admitted_in_ledger = True

    superseded_points_here = bool(
        rec is not None
        and any(
            str(p.get("status") or "") == "superseded" and str(p.get("superseded_by") or "") == pid
            for p in rec.profiles
        )
    )
    external_same_id = bool(
        existing_same_id is not None
        and repo_pfile is not None
        and p_path.resolve() != repo_pfile
    )
    tracked_in_head = False
    if not (in_place or external_same_id or admitted_in_ledger or superseded_points_here or (isinstance(benv, dict) and bool(benv.get("in_place_update")))):
        tracked_in_head = bool(is_in_profiles_dir and _is_git_tracked_in_head(repo, p_path))
    detected_in_place = bool(
        in_place
        or external_same_id
        or admitted_in_ledger
        or superseded_points_here
        or (isinstance(benv, dict) and bool(benv.get("in_place_update")))
        or tracked_in_head
    )
    if tracked_in_head and is_in_profiles_dir:
        head_doc = _load_git_head_profile_if_modified(repo, p_path)
        if head_doc is not None:
            existing_same_id = head_doc

    if is_superseded_doc:
        evo = {
            "classification": "ARCHIVED_SUPERSEDED",
            "passed": True,
            "beats_record": False,
            "spec_upgrade_eligible": False,
            "delta_pct": 0.0,
            "code_py_delta_pct": None,
            "reigning_profile_id": cand.get("superseded_by"),
            "superseded_candidates": [],
            "verdict": f"Historical superseded profile archived -> superseded_by '{cand.get('superseded_by')}'",
        }
    else:
        evo = compare_same_track_evolution(
            eff_cat,
            cand,
            active_model_peers,
            is_in_place_update=detected_in_place,
            existing_same_id=existing_same_id,
            meta=meta,
        )
        if not evo["passed"]:
            g5_errs.append(f"{p_path}: Gate 5 — {evo['verdict']}")
        elif evo["classification"] == "SPEC_UPGRADE_ELIGIBLE":
            g5_warns.append(f"{p_path}: Gate 5 — {evo['verdict']}")
        elif evo["classification"] == "IN_PLACE_UPDATE" and evo["delta_pct"] < -5.0:
            g5_warns.append(
                f"{p_path}: Gate 5 — in-place update throughput changed by {evo['delta_pct']:+.1f}% vs prior file"
            )

    gates = {
        "gate_1": {
            "name": "Physical Reality & Reproducibility",
            "passed": len(g1_errs) == 0,
            "errors": g1_errs,
            "warnings": g1_warns,
            "details": {
                "bench_spec_version": spec_ver,
                "swapouts_delta": benv.get("swapouts_delta") if isinstance(benv, dict) else None,
                "cold_cache_violations": benv.get("cold_cache_violations") if isinstance(benv, dict) else None,
                "thermal_state": benv.get("thermal_state") if isinstance(benv, dict) else None,
            },
        },
        "gate_2": {
            "name": "Intelligence & Media Fidelity",
            "passed": len(g2_errs) == 0,
            "errors": g2_errs,
            "warnings": g2_warns,
            "details": {
                "usability_tier": ut["tier"],
                "needs_quant_quality": needs_qq,
                "quant_quality_resolved": resolved_qq is not None,
                "quant_quality_variant_id": resolved_qq.get("variant_id") if resolved_qq else None,
            },
        },
        "gate_3": {
            "name": "Roofline Squeeze & Occam's Razor",
            "passed": len(g3_errs) == 0,
            "errors": g3_errs,
            "warnings": g3_warns,
            "silicon_limit_certified": silicon_limit_certified,
            "community_bounty_target": community_bounty_target,
            "roofline_pct": eta_pct,
            "roofline_gate": rf.get("gate"),
            "details": {
                "primary_pct": eta_pct,
                "calibrated_nvme_pct": calibrated_nvme_pct,
                "silicon_limit_certified": silicon_limit_certified,
                "community_bounty_target": community_bounty_target,
                "has_bottleneck_audit": bool(ba_val),
            },
        },
        "gate_4": {
            "name": "Recommendation Anti-Gaming Sanity",
            "passed": len(g4_errs) == 0,
            "errors": g4_errs,
            "warnings": g4_warns,
            "is_daily_primary": is_daily_primary,
            "details": {
                "is_daily_primary": is_daily_primary,
                "requires_sudo": track_sudo,
                "max_zero_swap_ctx": extract_max_context_tokens(cand),
            },
        },
        "gate_5": {
            "name": "4D Same-Track Fair Evolution",
            "passed": len(g5_errs) == 0,
            "classification": evo["classification"],
            "errors": g5_errs,
            "warnings": g5_warns,
            "superseded_candidates": evo["superseded_candidates"],
            "details": evo,
        },
    }

    all_errors = [*g1_errs, *g2_errs, *g3_errs, *g4_errs, *g5_errs]
    all_warnings = [*g1_warns, *g2_warns, *g3_warns, *g4_warns, *g5_warns]
    overall_passed = all(g["passed"] for g in gates.values()) and len(all_errors) == 0

    return {
        "passed": overall_passed,
        "file": str(p_path),
        "slug": eff_slug,
        "category": eff_cat,
        "profile_id": pid,
        "bench_spec_version": spec_ver,
        "evidence_tier": evidence_tier,
        "track": track_dict,
        "gates": gates,
        "silicon_limit_certified": silicon_limit_certified,
        "community_bounty_target": community_bounty_target,
        "evolution_status": evo["classification"],
        "superseded_candidates": evo["superseded_candidates"],
        "errors": all_errors,
        "warnings": all_warnings,
    }


def estimate_model_min_physical_gb(
    category: str,
    meta: dict[str, Any],
    profiles: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute minimum extreme-quantization / staged-offload physical Metal working-set lower bound (GiB)."""
    slug = str(meta.get("slug") or "").strip()
    for explicit_k in ("min_physical_wired_gb", "min_extreme_quant_gb"):
        if _is_pos_num(meta.get(explicit_k)):
            val = round(float(meta[explicit_k]), 2)
            return {
                "slug": slug,
                "min_physical_gb": val,
                "formula": f"declared meta.{explicit_k} = {val:.2f} GiB",
            }

    if slug in _KNOWN_MODEL_MIN_PHYSICAL_GB:
        val, formula = _KNOWN_MODEL_MIN_PHYSICAL_GB[slug]
        return {"slug": slug, "min_physical_gb": val, "formula": formula}

    params_str = str(meta.get("params") or "")
    if category in ("llm", "vlm"):
        m_hybrid = re.search(r"\((\d+(?:\.\d+)?)\s*B\s+MoE\s*\+\s*(\d+(?:\.\d+)?)\s*B\s+(?:N-gram|Engram)", params_str, re.I)
        m_engram = re.search(r"(\d+(?:\.\d+)?)\s*B\s+MoE\s*\+\s*(\d+(?:\.\d+)?)\s*B\s+(?:Engram|N-gram)", params_str, re.I)
        m_tot = re.search(r"(\d+(?:\.\d+)?)\s*B\b", params_str, re.I)
        if m_hybrid:
            trunk_b = float(m_hybrid.group(1))
        elif m_engram:
            trunk_b = float(m_engram.group(1))
        elif m_tot:
            trunk_b = float(m_tot.group(1))
        else:
            trunk_b = 0.0

        if trunk_b > 0.0:
            runtime_gb = 1.5 if trunk_b <= 40 else (3.5 if trunk_b <= 150 else 8.0)
            min_gb = round(trunk_b * 0.25625 + runtime_gb, 2)
            return {
                "slug": slug,
                "min_physical_gb": min_gb,
                "formula": f"{trunk_b:g}B resident trunk @ 2.05 bpw ({trunk_b * 0.25625:.2f} GiB) + {runtime_gb:.2f} GiB KV/Metal runtime = {min_gb:.2f} GiB",
            }
    else:
        m_gb_dit = re.search(r"(\d+(?:\.\d+)?)\s*GB\s+DiT", params_str, re.I)
        m_dual_b = re.search(r"Dual\s+(\d+(?:\.\d+)?)\s*B", params_str, re.I)
        m_b = re.search(r"(\d+(?:\.\d+)?)\s*B\b", params_str, re.I)
        if m_gb_dit:
            bf16_dit_gb = float(m_gb_dit.group(1))
            q4_gb = round(bf16_dit_gb * 0.25 + 4.0, 2)
            return {
                "slug": slug,
                "min_physical_gb": q4_gb,
                "formula": f"{bf16_dit_gb:g} GB BF16 DiT 2-stage @ 4-bit ({bf16_dit_gb * 0.25:.2f} GiB) + 4.00 GiB VAE buffer = {q4_gb:.2f} GiB",
            }
        if m_dual_b:
            stage_b = float(m_dual_b.group(1))
            min_gb = round(stage_b * 0.42 + 1.5, 2)
            return {
                "slug": slug,
                "min_physical_gb": min_gb,
                "formula": f"Sequential {stage_b:g}B DiT stage @ ~3.4 bpw ({stage_b * 0.42:.2f} GiB) + 1.50 GiB frame buffer = {min_gb:.2f} GiB",
            }
        if m_b:
            dit_b = float(m_b.group(1))
            buf_gb = 1.5 if dit_b <= 12 else 4.0
            min_gb = round(dit_b * 0.52 + buf_gb, 2)
            return {
                "slug": slug,
                "min_physical_gb": min_gb,
                "formula": f"{dit_b:g}B DiT 2-stage @ 4-bit ({dit_b * 0.52:.2f} GiB) + {buf_gb:.2f} GiB VAE buffer = {min_gb:.2f} GiB",
            }

    verified_wired = [
        float((p.get("metrics") or {}).get("peak_wired_gb") or (p.get("metrics") or {}).get("peak_mlx_gb"))
        for p in (profiles or [])
        if isinstance(p, dict)
        and _is_pos_num((p.get("metrics") or {}).get("peak_wired_gb") or (p.get("metrics") or {}).get("peak_mlx_gb"))
    ]
    if verified_wired:
        est = round(min(verified_wired) * 0.85, 2)
        return {
            "slug": slug,
            "min_physical_gb": est,
            "formula": f"0.85 * min_verified_wired ({min(verified_wired):.2f} GiB) = {est:.2f} GiB",
        }

    min_ram = float(meta.get("min_ram_gb") or 16)
    est = round(min_ram * 0.60, 2)
    return {
        "slug": slug,
        "min_physical_gb": est,
        "formula": f"0.60 * meta.min_ram_gb ({min_ram:g} GB) = {est:.2f} GiB",
    }


def _normalize_ledger_models(ledger: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize either grouped or flat `ledger['models']` into `{slug: {state, profiles, reason, raw}}`."""
    out: dict[str, dict[str, Any]] = {}
    models_blk = ledger.get("models")
    if not isinstance(models_blk, dict):
        return out

    is_grouped = any(k in VALID_MACHINE_MODEL_STATES for k in models_blk.keys())
    if is_grouped:
        for state in VALID_MACHINE_MODEL_STATES:
            grp = models_blk.get(state)
            if isinstance(grp, dict):
                for mslug, detail in grp.items():
                    if isinstance(detail, dict):
                        profs = [str(x) for x in (detail.get("profiles") or []) if str(x).strip()]
                        reason = str(detail.get("reason") or "").strip()
                        raw = detail
                    elif isinstance(detail, list):
                        profs = [str(x) for x in detail if str(x).strip()]
                        reason = ""
                        raw = {"profiles": profs}
                    else:
                        profs = []
                        reason = str(detail or "").strip()
                        raw = {"reason": reason}
                    out[str(mslug)] = {"state": state, "profiles": profs, "reason": reason, "raw": raw}
            elif isinstance(grp, list):
                for item in grp:
                    if isinstance(item, dict) and item.get("slug"):
                        mslug = str(item["slug"])
                        profs = [str(x) for x in (item.get("profiles") or []) if str(x).strip()]
                        reason = str(item.get("reason") or "").strip()
                        out[mslug] = {"state": state, "profiles": profs, "reason": reason, "raw": item}
                    elif isinstance(item, str) and item.strip():
                        out[item.strip()] = {"state": state, "profiles": [], "reason": "", "raw": {}}
    else:
        for mslug, entry in models_blk.items():
            if not isinstance(entry, dict):
                continue
            st = str(entry.get("state") if "state" in entry else entry.get("status") or "").strip()
            profs = [str(x) for x in (entry.get("profiles") or []) if str(x).strip()]
            reason = str(entry.get("reason") or "").strip()
            out[str(mslug)] = {"state": st, "profiles": profs, "reason": reason, "raw": entry}
    return out


def _resolve_machine_ledger_path(
    machine_target: Path | str,
    *,
    repo: Path,
    machines_dir: Path,
) -> Path:
    raw = str(machine_target).strip()
    cand_p = Path(raw)
    if cand_p.is_file():
        return cand_p.resolve()
    if cand_p.suffix.lower() in (".yaml", ".yml"):
        for base in (machines_dir, repo):
            if (base / cand_p).is_file():
                return (base / cand_p).resolve()
        return cand_p.resolve()

    for ext in (".yaml", ".yml"):
        if (machines_dir / f"{raw}{ext}").is_file():
            return (machines_dir / f"{raw}{ext}").resolve()

    m_ram = re.search(r"(\d+)\s*g(?:b)?\b", raw, re.I)
    fam = normalize_chip_family(raw)
    if fam and m_ram:
        norm_id = f"{fam}-{int(m_ram.group(1))}g"
        for ext in (".yaml", ".yml"):
            if (machines_dir / f"{norm_id}{ext}").is_file():
                return (machines_dir / f"{norm_id}{ext}").resolve()
    return (machines_dir / f"{raw}.yaml").resolve()


def certify_machine(
    machine_target: Path | str,
    *,
    repo_root: Path | str | None = None,
    machines_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run Layer 2 100% Tri-State Grand-Slam Machine Certification on `machines/<chip>-<ram>g.yaml`."""
    repo = Path(repo_root).resolve() if repo_root else find_repo_root()
    mdir = Path(machines_dir).resolve() if machines_dir else (repo / "machines")
    ledger_path = _resolve_machine_ledger_path(machine_target, repo=repo, machines_dir=mdir)

    if not ledger_path.is_file():
        err = f"{ledger_path}: machine ledger YAML not found"
        return {
            "passed": False,
            "machine_id": Path(str(machine_target)).stem,
            "file": str(ledger_path),
            "coverage_pct": 0.0,
            "counts": {"repo_models": 0, "admitted": 0, "measured_rejected": 0, "physically_infeasible": 0, "missing": 0},
            "errors": [err],
            "warnings": [],
            "profile_reports": [],
        }

    try:
        ledger = load_yaml_safe(ledger_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return {
            "passed": False,
            "machine_id": ledger_path.stem,
            "file": str(ledger_path),
            "coverage_pct": 0.0,
            "counts": {"repo_models": 0, "admitted": 0, "measured_rejected": 0, "physically_infeasible": 0, "missing": 0},
            "errors": [f"{ledger_path}: invalid YAML syntax: {exc}"],
            "warnings": [],
            "profile_reports": [],
        }

    all_records = load_registry(repo, include_superseded=True)
    by_slug = {r.slug: r for r in all_records}
    known_slugs = set(by_slug.keys())

    errors: list[str] = validate_machine_ledger(ledger, ledger_path, known_model_slugs=known_slugs)
    warnings: list[str] = []

    if not isinstance(ledger, dict):
        return {
            "passed": False,
            "machine_id": ledger_path.stem,
            "file": str(ledger_path),
            "coverage_pct": 0.0,
            "counts": {"repo_models": len(known_slugs), "admitted": 0, "measured_rejected": 0, "physically_infeasible": 0, "missing": len(known_slugs)},
            "errors": errors,
            "warnings": warnings,
            "profile_reports": [],
        }

    machine_id = str(ledger.get("machine_id") or ledger_path.stem)
    machine_chip = str(ledger.get("chip") or "")
    machine_chip_fam = normalize_chip_family(machine_chip)
    machine_ram = int(ledger.get("ram_gb") or 0) if _is_num(ledger.get("ram_gb")) else 0
    cal_info = _extract_machine_calibration(ledger)

    # Verify Step 0 bare-metal calibration completeness (including Metal working-set ceiling)
    cal_raw = ledger.get("calibration") if isinstance(ledger.get("calibration"), dict) else {}
    has_explicit_ws = any(
        k in cal_raw and cal_raw[k] is not None
        for k in (
            "zero_sudo_wired_limit_mb",
            "sudo_wired_limit_mb",
            "metal_working_set_mb",
            "stock_working_set_mb",
            "wired_limit_default_gb",
            "wired_limit_sudo_gb",
            "working_set_mb",
            "wired_limits_mb",
        )
    )
    if not has_explicit_ws:
        errors.append(
            f"{ledger_path}: Step 0 calibration must record Metal working-set limit "
            "(e.g. zero_sudo_wired_limit_mb / metal_working_set_mb / wired_limit_default_gb)"
        )
    if cal_info.get("nvme_seq_read_gb_s") is None:
        warnings.append(f"{ledger_path}: Step 0 calibration omits nvme_seq_read_gb_s / nvme_read_gbs")

    norm_models = _normalize_ledger_models(ledger)
    admitted_slugs = sorted(s for s, v in norm_models.items() if v["state"] == "admitted" and s in known_slugs)
    rejected_slugs = sorted(s for s, v in norm_models.items() if v["state"] == "measured_rejected" and s in known_slugs)
    infeasible_slugs = sorted(s for s, v in norm_models.items() if v["state"] == "physically_infeasible" and s in known_slugs)
    accounted_known = set(admitted_slugs) | set(rejected_slugs) | set(infeasible_slugs)
    missing_slugs = sorted(known_slugs - accounted_known)

    # 1. Verify every `admitted` profile exists on disk, matches machine hardware, is active, and passes Gates 1-5
    profile_reports: list[dict[str, Any]] = []
    for mslug in admitted_slugs:
        rec = by_slug[mslug]
        pids = norm_models[mslug]["profiles"]
        if not pids:
            errors.append(f"{ledger_path}: models.admitted['{mslug}'] must list at least one admitted profile_id")
            continue
        tier_rec_pids: list[str] = []
        daily_primary_pids: list[str] = []
        for pid in pids:
            pfile = repo / "models" / rec.category / mslug / "profiles" / f"{pid}.yaml"
            if not pfile.is_file():
                errors.append(
                    f"{ledger_path}: admitted profile '{pid}' for model '{mslug}' does not exist at {pfile.relative_to(repo)}"
                )
                continue
            pdoc = load_yaml_safe(pfile.read_text(encoding="utf-8"))
            if isinstance(pdoc, dict):
                is_superseded_p = str(pdoc.get("status", "active") or "active") == "superseded"
                if is_superseded_p:
                    errors.append(
                        f"{ledger_path}: admitted profile '{pid}' for model '{mslug}' has status='superseded' (must admit active champion)"
                    )
                p_chip_fam = normalize_chip_family(str(pdoc.get("chip") or ""))
                p_ram = int(pdoc.get("ram_gb") or 0) if _is_num(pdoc.get("ram_gb")) else 0
                if (machine_chip_fam and p_chip_fam != machine_chip_fam) or (machine_ram and p_ram != machine_ram):
                    errors.append(
                        f"{ledger_path}: admitted profile '{pid}' hardware ({p_chip_fam} {p_ram}GB) "
                        f"does not match machine ledger ({machine_chip_fam} {machine_ram}GB)"
                    )
                if not is_superseded_p and pdoc.get("tier_recommended") is True:
                    tier_rec_pids.append(pid)
                if not is_superseded_p and (pdoc.get("tier_recommended") is True or pdoc.get("role_tag") == "daily-best"):
                    daily_primary_pids.append(pid)

            prep = certify_profile(
                pfile,
                repo_root=repo,
                machine_ledger=ledger,
                slug=mslug,
                category=rec.category,
                in_place=True,
                _preloaded_records=all_records,
            )
            profile_reports.append(prep)
            if not prep["passed"]:
                for pe in prep["errors"]:
                    errors.append(f"admitted profile '{mslug}/{pid}' failed Gate check: {pe}")
            warnings.extend(prep["warnings"])

        if len(tier_rec_pids) > 1:
            errors.append(
                f"{ledger_path}: model '{mslug}' has multiple active tier_recommended=true profiles on {machine_id}: "
                f"{tier_rec_pids} (at most 1 allowed)"
            )
        elif len(daily_primary_pids) > 1:
            warnings.append(
                f"{ledger_path}: model '{mslug}' has multiple daily-best/tier_recommended profiles on {machine_id}: {daily_primary_pids}"
            )

    # 2. Verify `physically_infeasible` byte lower bound against calibrated Metal working-set ceiling
    zero_sudo_gb = float(cal_info.get("zero_sudo_limit_gb") or 0.0)
    max_ceiling_gb = float(cal_info.get("max_metal_ceiling_gb") or 0.0)
    for mslug in infeasible_slugs:
        rec = by_slug[mslug]
        entry_raw = norm_models[mslug]["raw"]
        est = estimate_model_min_physical_gb(rec.category, rec.meta, rec.profiles)
        min_phys_gb = float(est["min_physical_gb"])

        decl_min_gb: float | None = None
        if isinstance(entry_raw, dict):
            for dk in ("min_required_gb", "min_bytes_gb", "min_wired_gb", "estimated_min_gb"):
                if _is_pos_num(entry_raw.get(dk)):
                    decl_min_gb = float(entry_raw[dk])
                    break

        if decl_min_gb is not None and zero_sudo_gb > 0.0 and decl_min_gb <= zero_sudo_gb:
            errors.append(
                f"{ledger_path}: physically_infeasible model '{mslug}' declares min_required_gb={decl_min_gb:.2f} GiB "
                f"<= calibrated zero-sudo Metal working set {zero_sudo_gb:.2f} GiB"
            )
        elif zero_sudo_gb > 0.0 and min_phys_gb <= zero_sudo_gb * 0.90:
            errors.append(
                f"{ledger_path}: invalid physically_infeasible exemption for '{mslug}' — minimum extreme-quant working set "
                f"({min_phys_gb:.2f} GiB: {est['formula']}) fits within machine Metal working set ({zero_sudo_gb:.2f} GiB zero-sudo / "
                f"{max_ceiling_gb:.2f} GiB max); benchmark and record as 'admitted' or 'measured_rejected'"
            )
        elif max_ceiling_gb > 0.0 and min_phys_gb <= max_ceiling_gb * 0.90:
            warnings.append(
                f"{ledger_path}: '{mslug}' est min working set ({min_phys_gb:.2f} GiB) exceeds zero-sudo ({zero_sudo_gb:.2f} GiB) "
                f"but may fit under sudo cliff ({max_ceiling_gb:.2f} GiB)"
            )

    total_models = len(known_slugs)
    coverage_pct = round((len(accounted_known) / total_models) * 100.0, 2) if total_models > 0 else 100.0
    dedup_errors = list(dict.fromkeys(errors))
    dedup_warnings = list(dict.fromkeys(warnings))

    return {
        "passed": len(dedup_errors) == 0 and len(missing_slugs) == 0,
        "machine_id": machine_id,
        "chip": machine_chip,
        "chip_family": machine_chip_fam,
        "ram_gb": machine_ram,
        "file": str(ledger_path),
        "calibration": cal_info,
        "coverage_pct": coverage_pct,
        "counts": {
            "repo_models": total_models,
            "admitted": len(admitted_slugs),
            "measured_rejected": len(rejected_slugs),
            "physically_infeasible": len(infeasible_slugs),
            "missing": len(missing_slugs),
        },
        "missing_models": missing_slugs,
        "profile_reports": profile_reports,
        "errors": dedup_errors,
        "warnings": dedup_warnings,
    }


def certify_all_machines(
    *,
    repo_root: Path | str | None = None,
    machines_dir: Path | str | None = None,
    incremental_model: str | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Scan all `machines/*.yaml` ledgers and run Scenario C Incremental New-Model Radar."""
    repo = Path(repo_root).resolve() if repo_root else find_repo_root()
    mdir = Path(machines_dir).resolve() if machines_dir else (repo / "machines")
    all_records = load_registry(repo, include_superseded=True)
    by_slug = {r.slug: r for r in all_records}

    target_slug = str(incremental_model or "").strip()
    errors: list[str] = []
    warnings: list[str] = []

    if target_slug and target_slug not in by_slug:
        errors.append(f"Unknown --incremental-model slug '{target_slug}' (known models: {sorted(by_slug.keys())})")

    ledger_files = sorted(
        p for p in (mdir.iterdir() if mdir.is_dir() else []) if p.is_file() and p.suffix.lower() in (".yaml", ".yml")
    )
    if not ledger_files:
        warnings.append(f"No machine ledgers (*.yaml) found in {mdir}")

    machine_reports: list[dict[str, Any]] = []
    raw_ledgers: dict[str, dict[str, Any]] = {}
    for mf in ledger_files:
        mrep = certify_machine(mf, repo_root=repo, machines_dir=mdir)
        machine_reports.append(mrep)
        try:
            loaded = load_yaml_safe(mf.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw_ledgers[mrep["machine_id"]] = loaded
        except Exception:
            pass

    # Determine which model slugs to analyze in the Scenario C Incremental Radar
    if target_slug and target_slug in by_slug:
        radar_slugs = [target_slug]
    elif not target_slug:
        unaccounted_set: set[str] = set()
        for mrep in machine_reports:
            unaccounted_set.update(mrep.get("missing_models") or [])
        radar_slugs = sorted(unaccounted_set)
    else:
        radar_slugs = []

    incremental_radar: dict[str, dict[str, Any]] = {}
    for rslug in radar_slugs:
        rec = by_slug[rslug]
        est = estimate_model_min_physical_gb(rec.category, rec.meta, rec.profiles)
        min_phys_gb = float(est["min_physical_gb"])

        already_certified: list[dict[str, Any]] = []
        auto_exempt: list[dict[str, Any]] = []
        targeted_bench: list[dict[str, Any]] = []

        for mrep in machine_reports:
            mid = mrep["machine_id"]
            ledger_obj = raw_ledgers.get(mid) or {}
            norm_m = _normalize_ledger_models(ledger_obj)
            cal = mrep.get("calibration") or _extract_machine_calibration(ledger_obj)
            ceiling_gb = float(cal.get("max_metal_ceiling_gb") or 0.0)
            zero_sudo_gb = float(cal.get("zero_sudo_limit_gb") or ceiling_gb)

            existing_entry = norm_m.get(rslug)
            model_errs = [e for e in mrep["errors"] if f"'{rslug}'" in e or f"'{rslug}/" in e]

            if existing_entry and existing_entry["state"] in VALID_MACHINE_MODEL_STATES and not model_errs:
                already_certified.append(
                    {
                        "machine_id": mid,
                        "chip": mrep.get("chip"),
                        "ram_gb": mrep.get("ram_gb"),
                        "classification": "already_certified",
                        "state": existing_entry["state"],
                        "profiles": existing_entry["profiles"],
                    }
                )
            elif ceiling_gb > 0.0 and min_phys_gb > ceiling_gb:
                proof = (
                    f"{est['formula']} > calibrated Metal working-set ceiling "
                    f"{ceiling_gb:.2f} GiB (zero-sudo {zero_sudo_gb:.2f} GiB) on {mid}"
                )
                auto_exempt.append(
                    {
                        "machine_id": mid,
                        "chip": mrep.get("chip"),
                        "ram_gb": mrep.get("ram_gb"),
                        "classification": "auto_exempt_physically_infeasible",
                        "min_physical_gb": min_phys_gb,
                        "machine_metal_ceiling_gb": ceiling_gb,
                        "byte_math_proof": proof,
                    }
                )
            else:
                sudo_hint = " (requires sudo wired_limit cliff)" if (zero_sudo_gb > 0 and min_phys_gb > zero_sudo_gb) else ""
                targeted_bench.append(
                    {
                        "machine_id": mid,
                        "chip": mrep.get("chip"),
                        "ram_gb": mrep.get("ram_gb"),
                        "classification": "targeted_bench_required",
                        "min_physical_gb": min_phys_gb,
                        "machine_metal_ceiling_gb": ceiling_gb,
                        "note": f"Fits within {ceiling_gb:.2f} GiB Metal ceiling{sudo_hint}; run single-model m2m bench --mode full",
                    }
                )

        incremental_radar[rslug] = {
            "slug": rslug,
            "category": rec.category,
            "min_physical_gb": min_phys_gb,
            "formula": est["formula"],
            "already_certified": already_certified,
            "auto_exempt_physically_infeasible": auto_exempt,
            "targeted_bench_required": targeted_bench,
            "counts": {
                "already_certified": len(already_certified),
                "auto_exempt_physically_infeasible": len(auto_exempt),
                "targeted_bench_required": len(targeted_bench),
            },
        }

    all_grand_slam = bool(machine_reports) and all(m["passed"] for m in machine_reports)
    if target_slug:
        non_missing_errs = [
            e
            for m in machine_reports
            for e in m["errors"]
            if "missing tri-state accounting" not in e
        ]
        errors.extend(non_missing_errs)
        if strict and target_slug in incremental_radar:
            rem = incremental_radar[target_slug]["counts"]["targeted_bench_required"] + (
                incremental_radar[target_slug]["counts"]["auto_exempt_physically_infeasible"]
            )
            if rem > 0:
                errors.append(
                    f"Strict incremental gate: {rem} machine ledger(s) have not yet recorded '{target_slug}'"
                )
        passed = len(errors) == 0
    else:
        for m in machine_reports:
            errors.extend(m["errors"])
        passed = len(errors) == 0 and (all_grand_slam if ledger_files else not strict)

    return {
        "passed": passed,
        "grand_slam_complete": all_grand_slam,
        "machines_dir": str(mdir),
        "machine_count": len(machine_reports),
        "incremental_model": target_slug or None,
        "machines": machine_reports,
        "incremental_radar": incremental_radar,
        "errors": list(dict.fromkeys(errors)),
        "warnings": list(dict.fromkeys(warnings)),
    }


def register_certify_subparser(subparsers: Any) -> Any:
    """Attach `m2m certify` subparser to the root `m2m` ArgumentParser."""
    cp = subparsers.add_parser(
        "certify",
        help="M2M-OCP white-box certification: 5-gate profile audit & 100%% tri-state machine grand-slam radar.",
    )
    cp.add_argument("--profile", default="", help="Path to a Profile YAML for Layer 1 5-Gate certification.")
    cp.add_argument(
        "--machine",
        nargs="?",
        const="__ALL_OR_UNSPECIFIED__",
        default=None,
        help="Machine ID (e.g. m2-max-32g) or machines/<id>.yaml path, or combine with --all.",
    )
    cp.add_argument(
        "--all",
        dest="all_machines",
        action="store_true",
        help="Certify all machines/*.yaml ledgers & run Scenario C Incremental Model Radar.",
    )
    cp.add_argument(
        "--incremental-model",
        default="",
        help="Model slug for Scenario C Incremental Radar (classifies auto-exempt vs targeted retest machines).",
    )
    cp.add_argument("--machines-dir", default="", help="Optional directory containing machine ledger YAMLs.")
    cp.add_argument("--repo-root", "--root", dest="repo_root", default="", help="Optional repository root override.")
    cp.add_argument("--slug", default="", help="Optional model slug hint for external scratch --profile YAMLs.")
    cp.add_argument(
        "--category",
        choices=["llm", "vlm", "image", "video"],
        default=None,
        help="Optional category hint for external scratch --profile YAMLs.",
    )
    cp.add_argument("--in-place", action="store_true", help="Evaluate --profile as an in-place update of same profile_id.")
    cp.add_argument("--strict", action="store_true", help="Require 100%% ledger completion in --incremental-model mode.")
    cp.add_argument("--json", action="store_true", help="Emit structured JSON report to stdout.")
    cp.add_argument("--out", default="", help="Write structured JSON report to file path.")
    cp.set_defaults(_m2m_top_cmd="certify")
    return cp


def _write_optional_out(report: dict[str, Any], out_arg: str) -> None:
    if not out_arg:
        return
    out_p = Path(out_arg)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _print_profile_human(rep: dict[str, Any]) -> None:
    status_str = "PASS" if rep["passed"] else "FAIL"
    tr = rep["track"]
    sudo_lbl = "sudo" if tr["requires_sudo"] else "zero-sudo"
    print(f"=== M2M-OCP Layer 1 Profile Certification: {status_str} ===")
    print(f"Profile  : {rep['profile_id']} ({rep['category']}/{rep['slug']})")
    print(f"4D Track : {tr['chip_family']} · {tr['ram_gb']} GB · {tr['precision_tier']} · {sudo_lbl}")
    for idx in range(1, 6):
        g = rep["gates"][f"gate_{idx}"]
        icon = "PASS" if g["passed"] else "FAIL"
        extra = ""
        if idx == 3:
            extra = f" (Roofline {g['roofline_pct']}%"
            if g["silicon_limit_certified"]:
                extra += ", SILICON_LIMIT_CERTIFIED"
            elif g["community_bounty_target"]:
                extra += ", COMMUNITY_BOUNTY_TARGET"
            extra += ")"
        elif idx == 5:
            extra = f" [{g['classification']}]"
        print(f"  Gate {idx} [{icon}] {g['name']}{extra}")
    if rep["superseded_candidates"]:
        print(f"Supersedes : {', '.join(rep['superseded_candidates'])} (set status: superseded, superseded_by: {rep['profile_id']})")
    for w in rep["warnings"]:
        print(f"  WARN : {w}")
    for e in rep["errors"]:
        print(f"  ERROR: {e}", file=sys.stderr)


def _print_machine_human(rep: dict[str, Any]) -> None:
    status_str = "CERTIFIED (100% GRAND-SLAM)" if rep["passed"] else "FAILED"
    c = rep["counts"]
    print(f"=== M2M-OCP Layer 2 Machine Certification [{rep['machine_id']}]: {status_str} ===")
    print(
        f"Coverage : {rep['coverage_pct']:.1f}% ({c['admitted']} admitted + "
        f"{c['measured_rejected']} measured_rejected + {c['physically_infeasible']} physically_infeasible "
        f"/ {c['repo_models']} models)"
    )
    if rep.get("missing_models"):
        print(f"Missing  : {', '.join(rep['missing_models'])}", file=sys.stderr)
    for w in rep["warnings"]:
        print(f"  WARN : {w}")
    for e in rep["errors"]:
        print(f"  ERROR: {e}", file=sys.stderr)


def _print_all_machines_human(rep: dict[str, Any]) -> None:
    hdr = "PASS" if rep["passed"] else "FAIL"
    print(f"=== M2M-OCP Fleet Certification & Incremental Model Radar: {hdr} ({rep['machine_count']} machine ledgers) ===")
    for m in rep["machines"]:
        c = m["counts"]
        st = "PASS" if m["passed"] else "INCOMPLETE/FAIL"
        print(
            f"  [{st}] {m['machine_id']:<18} coverage={m['coverage_pct']:>5.1f}% "
            f"(admitted={c['admitted']}, rejected={c['measured_rejected']}, infeasible={c['physically_infeasible']}, missing={c['missing']})"
        )
    for rslug, rinfo in (rep.get("incremental_radar") or {}).items():
        rc = rinfo["counts"]
        print(f"\n--- Scenario C Incremental Radar: {rslug} (min working set ~{rinfo['min_physical_gb']:.2f} GiB) ---")
        print(f"  Formula: {rinfo['formula']}")
        print(
            f"  Summary: {rc['already_certified']} already_certified | "
            f"{rc['auto_exempt_physically_infeasible']} auto_exempt_physically_infeasible | "
            f"{rc['targeted_bench_required']} targeted_bench_required"
        )
        for ex in rinfo["auto_exempt_physically_infeasible"]:
            print(f"    [AUTO-EXEMPT] {ex['machine_id']}: {ex['byte_math_proof']}")
        for tb in rinfo["targeted_bench_required"]:
            print(f"    [BENCH-QUEUE] {tb['machine_id']}: {tb['note']}")
    for e in rep["errors"]:
        print(f"  ERROR: {e}", file=sys.stderr)


def cmd_certify(args: argparse.Namespace) -> int:
    """CLI entrypoint for `m2m certify`."""
    repo_root = Path(args.repo_root).resolve() if getattr(args, "repo_root", "") else None
    machines_dir = Path(args.machines_dir).resolve() if getattr(args, "machines_dir", "") else None
    profile_arg = str(getattr(args, "profile", "") or "").strip()
    machine_arg = getattr(args, "machine", None)
    all_flag = bool(getattr(args, "all_machines", False) or getattr(args, "all", False))
    inc_slug = str(getattr(args, "incremental_model", "") or "").strip()
    out_arg = str(getattr(args, "out", "") or "").strip()
    as_json = bool(getattr(args, "json", False))

    if profile_arg:
        rep = certify_profile(
            profile_arg,
            repo_root=repo_root,
            slug=getattr(args, "slug", "") or None,
            category=getattr(args, "category", None),
            in_place=bool(getattr(args, "in_place", False)),
        )
        _write_optional_out(rep, out_arg)
        if as_json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            _print_profile_human(rep)
        return 0 if rep["passed"] else 1

    if all_flag or (inc_slug and machine_arg in (None, "__ALL_OR_UNSPECIFIED__", "__ALL__")):
        rep = certify_all_machines(
            repo_root=repo_root,
            machines_dir=machines_dir,
            incremental_model=inc_slug or None,
            strict=bool(getattr(args, "strict", False)),
        )
        _write_optional_out(rep, out_arg)
        if as_json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            _print_all_machines_human(rep)
        return 0 if rep["passed"] else 1

    if machine_arg is not None and machine_arg not in ("", "__ALL_OR_UNSPECIFIED__", "__ALL__"):
        rep = certify_machine(
            machine_arg,
            repo_root=repo_root,
            machines_dir=machines_dir,
        )
        _write_optional_out(rep, out_arg)
        if as_json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            _print_machine_human(rep)
        return 0 if rep["passed"] else 1

    print(
        "Usage: m2m certify --profile <yaml> | --machine <chip-ram-or-yaml> | --machine --all [--incremental-model <slug>]",
        file=sys.stderr,
    )
    return 1
