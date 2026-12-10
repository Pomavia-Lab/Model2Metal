"""Strict schema validation for Model2Metal model metadata and hardware profiles."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

VALID_CATEGORIES = {"llm", "vlm", "image", "video"}
VALID_MODES = {"pure-ram", "table-offload", "moe-offload", "double-hybrid", "distilled", "training-free-cache", "baseline"}
VALID_PATCH_KINDS = {"python-hook", "git-diff", "metal-kernel", "weight-surgery"}
VALID_BASELINE_PRIMARY = {"tg", "pp", "tg_64k", "gen_s"}
VALID_ROLE_TAGS = {"daily-best", "speed-max", "long-ctx", "high-precision", "low-ram"}
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Keep customer/public OSS repository free of private internal cluster names.
FORBIDDEN_INTERNAL_TERMS = ("z1_relpath", "10.61.12.2", "hitsjt")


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
    if not isinstance(min_ram, int) or min_ram < 8:
        errs.append(f"{path}: min_ram_gb must be an int >= 8")
    if "aa_score" in meta and not isinstance(meta["aa_score"], (int, float)):
        errs.append(f"{path}: aa_score must be numeric")
    raw = str(meta).lower()
    for term in FORBIDDEN_INTERNAL_TERMS:
        if term in raw:
            errs.append(f"{path}: contains forbidden internal identifier '{term}'")
    return errs


def validate_profile(profile: dict[str, Any], category: str, path: Path) -> list[str]:
    errs: list[str] = []
    if not isinstance(profile, dict):
        return [f"{path}: root must be a YAML mapping"]
    for key in ("profile_id", "chip", "ram_gb", "engine", "quantization", "mode", "metrics", "quality_check", "recipe"):
        if key not in profile or profile[key] in (None, ""):
            errs.append(f"{path}: missing required key '{key}'")
    pid = str(profile.get("profile_id", ""))
    if pid and not SLUG_RE.match(pid):
        errs.append(f"{path}: invalid profile_id '{pid}'")
    if pid and path.stem != pid:
        errs.append(f"{path}: profile_id '{pid}' must match filename stem '{path.stem}'")
    if not isinstance(profile.get("ram_gb"), int) or profile["ram_gb"] < 8:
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

    metrics = profile.get("metrics")
    if isinstance(metrics, dict):
        if category in ("llm", "vlm"):
            if not any(k.startswith("pp_") for k in metrics) or not any(k.startswith("tg_") for k in metrics):
                errs.append(f"{path}: LLM/VLM profile metrics must include at least one pp_* and one tg_* key")
        elif category in ("image", "video"):
            if "gen_s" not in metrics and "total_s" not in metrics:
                errs.append(f"{path}: Image/Video profile metrics must include gen_s or total_s")
    else:
        errs.append(f"{path}: metrics must be a mapping")

    if "baseline" in profile and profile["baseline"] is not None:
        base = profile["baseline"]
        if not isinstance(base, dict):
            errs.append(f"{path}: baseline must be a mapping")
        else:
            def _is_pos_num(v: Any) -> bool:
                return isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0.0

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

    qc = profile.get("quality_check")
    if not isinstance(qc, dict) or not isinstance(qc.get("passed"), bool) or not qc.get("summary"):
        errs.append(f"{path}: quality_check must contain boolean 'passed' and non-empty 'summary'")

    recipe = profile.get("recipe")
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

    raw = str(profile).lower()
    for term in FORBIDDEN_INTERNAL_TERMS:
        if term in raw:
            errs.append(f"{path}: contains forbidden internal identifier '{term}'")
    return errs
