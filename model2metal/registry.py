"""Model2Metal model & hardware profile registry loader and hardware-aware recommender."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Any, Optional

import yaml

_YAML_SAFE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def load_yaml_safe(text: str) -> Any:
    """Parse YAML with LibYAML CSafeLoader when available (safe semantics, ~7x faster)."""
    return yaml.load(text, Loader=_YAML_SAFE_LOADER)

from .engines import infer_engine_id, infer_profile_requirements, resolve_profile_weights
from .hardware import (
    is_chip_at_least,
    is_macos_at_least,
    normalize_chassis_family,
    normalize_chip_family,
)
from .roofline import (
    compute_profile_roofline,
    compute_three_point_ruler,
    extract_baseline_short_label,
    resolve_chip_ceilings,
)
from .schema import (
    VALID_CATEGORIES,
    V3_PROFILE_DERIVED_TOP_FIELDS,
    _ctx_metric_tag,
    _is_uniform_4bit_kv_recipe,
    classify_multitask_headroom,
    classify_swap_state,
    classify_usability_tier,
    compute_usable_context,
    evaluate_fidelity_from_resolved_qq,
    extract_headline_perf,
    extract_headline_speedup,
    extract_max_context_tokens,
    extract_server_ctx_limit_from_recipe_or_cmd,
    infer_precision_tier,
    is_thinking_default_model,
    resolve_effective_execution_plan,
    resolve_effective_working_set_gib,
    validate_machine_ledger,
    validate_meta,
    validate_ocp_gates,
    validate_profile,
)


def find_repo_root(start: Optional[Path] = None) -> Path:
    here = (start or Path(__file__).resolve()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "models").is_dir() and (candidate / "pyproject.toml").is_file():
            return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "models").is_dir():
        return cwd
    raise FileNotFoundError("Could not locate Model2Metal repository root containing models/")


def _is_superseded(profile: dict[str, Any]) -> bool:
    return str(profile.get("status", "active") or "active").strip().lower() == "superseded"


def _norm_qkey(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


_QUANT_FORMAT_PREFIX_RE = re.compile(r"^(?:gguf|unsloth|mlx|omlx|draw[\s_-]*things)\s+", re.I)
_SPECIFIC_QUANT_TOKEN_RE = re.compile(
    r"(?:"
    r"\b(?:ud[-_])?iq[1-8](?:[_-][a-z0-9]+)+\b"
    r"|\b(?:ud[-_])?q[1-8](?:[_-](?:k(?:[_-](?:xl|l|m|s|xs))?|encode|0|1|[a-z0-9]+))+\b"
    r"|\bmxfp4(?:[_-][a-z0-9]+)*\b"
    r"|\boq\d+(?:\.\d+)?[a-z]+(?:[-_]mtp)?\b"
    r"|\boq\d+(?:\.\d+)?\b"
    r"|\b(?:ud[-_])?mlx[-_\s]*[1-8][-_\s]*bit\b"
    r"|\bi[2468]x\b"
    r")",
    re.I,
)
_COARSE_VARIANT_KEY_RE = re.compile(
    r"^(?:q[1-8]|iq[1-8]|ud[-_]?q[1-8]|ud[-_]?iq[1-8]|[1-8][-_\s]*bit)$",
    re.I,
)
_DEFAULT_RUNTIME_MODIFIER_MATCHES: dict[str, tuple[str, ...]] = {
    "splash_weights_auto": (
        "--weights auto",
        "'weights': 'auto'",
        '"weights": "auto"',
        "weights: auto",
        "weights=auto",
    ),
}


_KV_FORMAT_FLAG_RE = re.compile(r"--kv-format(?:=|\s+)([a-z0-9_.-]+)", re.I)


def _is_splash_default_int8_kv(profile: dict[str, Any], search_blob: str) -> bool:
    """Return True iff `profile` runs Splash without overriding Splash's default `--kv-format int8`."""
    eng_id = infer_engine_id(str(profile.get("engine") or ""), profile.get("recipe"))
    if eng_id != "splash" and "splash serve" not in search_blob:
        return False
    recipe = profile.get("recipe") if isinstance(profile.get("recipe"), dict) else {}
    flags = recipe.get("flags") if isinstance(recipe.get("flags"), dict) else {}
    raw_kv = flags.get("kv_format")
    if isinstance(raw_kv, str) and raw_kv.strip():
        return raw_kv.strip().lower() == "int8"
    m_kv = _KV_FORMAT_FLAG_RE.search(search_blob)
    if m_kv:
        return m_kv.group(1).strip().lower() == "int8"
    for other_kv in ("nvfp4", "bf16 kv", "fp16 kv", "f16 kv", "tq4", "tq8", "-ctk q4_0", "-ctk q8_0", "q4_0 kv", "q8_0 kv"):
        if other_kv in search_blob:
            return False
    return True


def _extract_specific_quant_tokens(text: str) -> set[str]:
    if not text:
        return set()
    tokens: set[str] = set()
    for m in _SPECIFIC_QUANT_TOKEN_RE.finditer(text):
        tok = _norm_qkey(m.group(0))
        if tok:
            tokens.add(tok)
    return tokens


def _strip_mtp_suffix(tok: str) -> str:
    if tok.startswith("oq") and tok.endswith("mtp") and len(tok) > 5:
        return tok[:-3]
    return tok


def _is_coarse_qlabel(text: str) -> bool:
    s = str(text or "").strip()
    if not s:
        return False
    return bool(_COARSE_VARIANT_KEY_RE.match(s))


def resolve_profile_quant_quality(meta: dict[str, Any], profile: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Automatically link a profile to `meta.yaml -> quant_quality` (`variants` & `runtime_modifiers`).

    Resolution priority:
    1. Explicit `profile["quant_quality_ref"]` matching a variant or runtime modifier ID.
    2. Specificity-ranked variant matching preferring exact file-level quant tokens
       (`UD-Q2_K_XL`, `UD-IQ2_M`, `UD-IQ2_XXS`, `Q2_ENCODE`, `UD-IQ1_M`, `UD-Q4_K_XL`, `oQ4h-mtp`, etc.)
       over legacy coarse buckets (`q2`, `q3`, `q4`), with `hf_repo` bonus and zero cross-variant collision.
    3. Single-variant `hf_repo` fallback when no conflicting specific quant tokens exist.
    4. Additive `runtime_modifiers` matching (`nvfp4`, `tq4`, `bf16_to_fp16`, `splash_weights_auto`, etc.).
    """
    if not isinstance(meta, dict) or not isinstance(profile, dict):
        return None
    qq = meta.get("quant_quality")
    if not isinstance(qq, dict) or not qq:
        return None

    raw_variants = qq.get("variants")
    norm_variants: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_variants, dict):
        norm_variants = [(str(k), v) for k, v in raw_variants.items() if isinstance(v, dict)]
    elif isinstance(raw_variants, list):
        norm_variants = [
            (
                str(v.get("id") or v.get("variant_id") or v.get("key") or v.get("quantization") or f"variant_{idx}"),
                v,
            )
            for idx, v in enumerate(raw_variants)
            if isinstance(v, dict)
        ]

    raw_mods = qq.get("runtime_modifiers")
    norm_mods: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_mods, dict):
        norm_mods = [(str(k), v) for k, v in raw_mods.items() if isinstance(v, dict)]
    elif isinstance(raw_mods, list):
        norm_mods = [
            (
                str(v.get("id") or v.get("modifier_id") or v.get("key") or f"mod_{idx}"),
                v,
            )
            for idx, v in enumerate(raw_mods)
            if isinstance(v, dict)
        ]

    ref = str(profile.get("quant_quality_ref") or "").strip()
    nref = _norm_qkey(ref)
    matched_var: Optional[tuple[str, dict[str, Any]]] = None
    match_source = ""

    if ref:
        for vid, vdict in norm_variants:
            alt_id = str(vdict.get("id") or vdict.get("variant_id") or vdict.get("key") or "")
            if (
                vid == ref
                or alt_id == ref
                or (nref and _norm_qkey(vid) == nref)
                or (nref and alt_id and _norm_qkey(alt_id) == nref)
            ):
                matched_var = (vid, vdict)
                match_source = "quant_quality_ref"
                break
    else:
        explicit_hf = str(profile.get("hf_repo") or "").strip()
        weights_info: dict[str, Any] = {}
        if profile.get("engine") or profile.get("recipe"):
            try:
                weights_info = resolve_profile_weights(meta, profile)
            except Exception:
                weights_info = {}
        eff_hf_repo = explicit_hf or str(weights_info.get("hf_repo") or meta.get("source_repo") or "").strip()
        repo_low = eff_hf_repo.lower()
        explicit_hf_low = explicit_hf.lower()

        prof_quant_full = str(profile.get("quantization") or "").strip()
        prof_quant_head = prof_quant_full.split("+", 1)[0].split("(", 1)[0].strip()
        prof_quant_head_stripped = _QUANT_FORMAT_PREFIX_RE.sub("", prof_quant_head).strip()
        prof_quant_tag_raw = str(weights_info.get("quant_tag") or "").strip()
        prof_quant_tag_head = prof_quant_tag_raw.split("+", 1)[0].split("(", 1)[0].strip()

        raw_targets = {
            s.lower()
            for s in (prof_quant_full, prof_quant_head, prof_quant_head_stripped, prof_quant_tag_raw, prof_quant_tag_head)
            if s
        }
        n_full = _norm_qkey(prof_quant_full)
        n_head = _norm_qkey(prof_quant_head)
        n_head_s = _norm_qkey(prof_quant_head_stripped)
        n_tag = _norm_qkey(prof_quant_tag_raw)
        n_tag_head = _norm_qkey(prof_quant_tag_head)
        exact_norm_targets = {s for s in (n_full, n_head, n_head_s, n_tag, n_tag_head) if s}

        head_specific = _extract_specific_quant_tokens(prof_quant_head)
        tag_specific = _extract_specific_quant_tokens(prof_quant_tag_head)
        prof_specific = head_specific if head_specific else tag_specific
        prof_specific_base = {_strip_mtp_suffix(t) for t in prof_specific}

        def _score_candidate_str(cand_str: str, *, is_coarse_allowed: bool) -> int:
            raw = str(cand_str or "").strip()
            if not raw:
                return 0
            stripped = _QUANT_FORMAT_PREFIX_RE.sub("", raw).strip()
            nq = _norm_qkey(raw)
            nq_s = _norm_qkey(stripped)
            if not nq:
                return 0

            # If this label is a coarse bucket (e.g. 'q2', 'q3', 'q4', 'UD-Q4'), give it low fallback score
            # so any exact/specific file-level variant always wins over it.
            if _is_coarse_qlabel(raw) or _is_coarse_qlabel(stripped):
                if not is_coarse_allowed:
                    return 0
                if raw.lower() in raw_targets or (stripped and stripped.lower() in raw_targets):
                    return 350 + len(nq)
                if nq in exact_norm_targets or (nq_s and nq_s in exact_norm_targets):
                    return 320 + len(nq)
                if (n_head and nq in n_head) or (n_tag_head and nq in n_tag_head):
                    return 180 + len(nq)
                if n_full and nq in n_full:
                    return 100 + len(nq)
                return 0

            cand_tokens = _extract_specific_quant_tokens(raw)
            if not cand_tokens and stripped and stripped != raw:
                cand_tokens = _extract_specific_quant_tokens(stripped)
            cand_tokens_base = {_strip_mtp_suffix(t) for t in cand_tokens}

            # When both profile and candidate carry specific file-level quant tokens, enforce strict token match
            # to prevent false collisions (e.g. UD-Q2_K vs UD-Q2_K_XL, UD-IQ2_M vs UD-IQ2_XXS, oQ4h vs oQ4e).
            if prof_specific and cand_tokens:
                exact_tok_overlap = prof_specific & cand_tokens
                if exact_tok_overlap:
                    best_len = max(len(t) for t in exact_tok_overlap)
                    bonus = 50 if (raw.lower() in raw_targets or nq in exact_norm_targets) else 0
                    return 3000 + best_len + bonus
                base_overlap = prof_specific_base & cand_tokens_base
                if base_overlap:
                    # Only allow base match when one side is the bare oQ* token and the other has -mtp suffix
                    # (never match oQ4h against oQ4e or UD-IQ2_M against UD-IQ2_XXS).
                    best_len = max(len(t) for t in base_overlap)
                    return 2400 + best_len
                # Disjoint specific quant tokens -> hard mismatch!
                return 0

            if raw.lower() in raw_targets or (stripped and stripped.lower() in raw_targets):
                return 2200 + len(nq)
            if nq in exact_norm_targets or (nq_s and nq_s in exact_norm_targets):
                return 2000 + len(nq)
            if (n_head and nq in n_head) or (n_head_s and nq_s and nq_s in n_head_s) or (n_tag_head and nq in n_tag_head):
                return 1200 + len(nq)
            if n_full and (nq in n_full or (nq_s and nq_s in n_full)):
                return 600 + len(nq)
            return 0

        def _score_variant(vid: str, vdict: dict[str, Any]) -> tuple[int, bool]:
            v_repo = str(vdict.get("hf_repo") or "").strip().lower()
            repo_matched = bool(repo_low and v_repo and v_repo == repo_low)
            if explicit_hf_low and v_repo and v_repo != explicit_hf_low:
                return 0, False

            v_q = str(vdict.get("quantization") or vdict.get("quant_tag") or "").strip()
            v_tag = str(vdict.get("quant_tag") or "").strip()
            v_alt = str(vdict.get("id") or vdict.get("variant_id") or "").strip()
            is_v21_entry = str(vdict.get("quality_eval_version") or "").strip() == "2.1"

            # Check if the variant itself declares a specific token that conflicts with profile's specific token.
            # Legacy v2.0 coarse-bucket keys (vid in {'q2','q3','q4','q8','iq1'}) remain eligible for low-priority fallback.
            vid_is_coarse = _is_coarse_qlabel(vid)
            vq_is_coarse = _is_coarse_qlabel(v_q)
            allow_coarse = (not is_v21_entry) or vid_is_coarse or vq_is_coarse

            var_specific = _extract_specific_quant_tokens(v_q) | _extract_specific_quant_tokens(v_tag)
            if not var_specific and not vq_is_coarse:
                var_specific = _extract_specific_quant_tokens(vid)
            var_specific_base = {_strip_mtp_suffix(t) for t in var_specific}

            has_specific_conflict = bool(
                prof_specific
                and var_specific
                and not (prof_specific & var_specific)
                and not (prof_specific_base & var_specific_base)
            )
            if has_specific_conflict and not vid_is_coarse:
                return 0, False

            best = 0
            for cand_s in (v_q, v_tag, vid, v_alt):
                if not cand_s:
                    continue
                if has_specific_conflict and not _is_coarse_qlabel(cand_s):
                    continue
                sc = _score_candidate_str(cand_s, is_coarse_allowed=allow_coarse)
                if sc > best:
                    best = sc

            if best == 0:
                return 0, False

            if not vid_is_coarse:
                best += 20
            if is_v21_entry:
                best += 5
            if repo_matched:
                best += 200
            return best, repo_matched

        best_score = 0
        best_repo_matched = False
        for vid, vdict in norm_variants:
            sc, repo_hit = _score_variant(vid, vdict)
            if sc > best_score:
                best_score = sc
                best_repo_matched = repo_hit
                matched_var = (vid, vdict)
                match_source = "hf_repo+quantization" if repo_hit else "quantization"

        if matched_var is None and repo_low:
            same_repo = [
                (vid, vdict)
                for vid, vdict in norm_variants
                if str(vdict.get("hf_repo") or "").strip().lower() == repo_low
            ]
            if len(same_repo) == 1:
                svid, svdict = same_repo[0]
                sv_q = str(svdict.get("quantization") or svdict.get("quant_tag") or "").strip()
                sv_tokens = _extract_specific_quant_tokens(sv_q) or _extract_specific_quant_tokens(svid)
                sv_base = {_strip_mtp_suffix(t) for t in sv_tokens}
                token_conflict = bool(
                    prof_specific
                    and sv_tokens
                    and not (prof_specific & sv_tokens)
                    and not (prof_specific_base & sv_base)
                )
                is_multi_quant_gguf_repo = "gguf" in repo_low and bool(prof_specific) and bool(sv_tokens) and token_conflict
                if not token_conflict and not is_multi_quant_gguf_repo:
                    matched_var = same_repo[0]
                    match_source = "hf_repo"

    matched_mods: list[dict[str, Any]] = []
    explicit_mod_refs = profile.get("runtime_modifier_refs") or profile.get("quant_quality_modifiers") or []
    if isinstance(explicit_mod_refs, str):
        explicit_mod_refs = [explicit_mod_refs]
    explicit_mod_set = {str(x).strip() for x in explicit_mod_refs if x}
    search_blob = " ".join([
        str(profile.get("quantization") or ""),
        str(profile.get("engine") or ""),
        str(profile.get("profile_id") or ""),
        json.dumps(profile.get("recipe") or {}, ensure_ascii=False),
    ]).lower()
    norm_blob = _norm_qkey(search_blob)

    for mid, mdict in norm_mods:
        hit = False
        if (ref and (mid == ref or (nref and _norm_qkey(mid) == nref))) or (mid in explicit_mod_set):
            hit = True
            if matched_var is None and ref and (mid == ref or (nref and _norm_qkey(mid) == nref)):
                match_source = "quant_quality_ref"
        else:
            pat = mdict.get("match") or mdict.get("pattern") or mdict.get("kv_format") or mdict.get("patch")
            if isinstance(pat, str) and pat.strip():
                if pat.strip().lower() in search_blob or _norm_qkey(pat) in norm_blob:
                    hit = True
            elif isinstance(pat, list) and pat:
                if any(str(tok).strip().lower() in search_blob for tok in pat if str(tok).strip()):
                    hit = True
            else:
                norm_mid_key = re.sub(r"[^a-z0-9]+", "_", mid.strip().lower()).strip("_")
                norm_kind_key = re.sub(r"[^a-z0-9]+", "_", str(mdict.get("kind") or "").strip().lower()).strip("_")
                default_pats = (
                    _DEFAULT_RUNTIME_MODIFIER_MATCHES.get(norm_mid_key)
                    or _DEFAULT_RUNTIME_MODIFIER_MATCHES.get(norm_kind_key)
                )
                if default_pats and any(tok.lower() in search_blob for tok in default_pats):
                    hit = True
                else:
                    nmid = _norm_qkey(mid)
                    if len(nmid) >= 3 and (mid.lower() in search_blob or nmid in norm_blob):
                        hit = True
            if not hit:
                norm_mid_key = re.sub(r"[^a-z0-9]+", "_", mid.strip().lower()).strip("_")
                if norm_mid_key == "int8_kv" and _is_splash_default_int8_kv(profile, search_blob):
                    hit = True
        if hit:
            matched_mods.append({"id": mid, **mdict})

    if ref:
        ref_hit = (matched_var is not None and match_source == "quant_quality_ref") or any(
            m["id"] == ref or (nref and _norm_qkey(m["id"]) == nref) for m in matched_mods
        )
        if not ref_hit:
            return None

    if matched_var is None and not matched_mods:
        return None

    var_id, var_dict = matched_var if matched_var is not None else (None, None)
    resolved: dict[str, Any] = {}
    if isinstance(var_dict, dict):
        resolved.update(var_dict)
    resolved["variant_id"] = var_id
    resolved["match_source"] = match_source or "runtime_modifier"
    if var_dict is not None:
        resolved["variant"] = dict(var_dict)
    if matched_mods:
        resolved["runtime_modifiers"] = matched_mods
    return resolved


def _attach_quant_quality(meta: dict[str, Any], profile: dict[str, Any]) -> None:
    resolved = resolve_profile_quant_quality(meta, profile)
    if resolved is not None:
        profile["_quant_quality"] = resolved
        profile.setdefault("quant_quality", resolved)


def _primary_perf_score(category: str, profile: dict[str, Any]) -> float:
    """Return a higher-is-better numeric performance score for ranking profiles."""
    hp = extract_headline_perf(category, profile)
    val = hp.get("value")
    if hp.get("higher_is_better", category in ("llm", "vlm")):
        return float(val) if val is not None else 0.0
    return -float(val) if val is not None else -999999.0


def is_profile_safe_for_ram(profile: dict[str, Any], ram_gb: int) -> bool:
    """Hard OOM safety gate preventing oversized larger-RAM profiles from leaking into smaller Macs.

    Rules:
    1. `min_ram_gb` must fit within `ram_gb`.
    2. If the profile was physically verified on a machine with `profile["ram_gb"] <= ram_gb`,
       it is confirmed safe on `ram_gb` (e.g. 24 GB verified profiles on 24 GB, or 256 GB on 256 GB).
    3. If the profile was verified on a larger host (`profile["ram_gb"] > ram_gb`) and claims
       a lower `min_ram_gb`, enforce strict wired/MLX memory headroom (`peak_wired_gb <= ram_gb * 0.92`
       and `peak_mlx_gb <= ram_gb * 0.90`). This blocks 25-44 GB M5 Ultra profiles on 24 GB Macs
       while keeping 82.9-88.4 GB TE-offload profiles available for 128 GB Macs.
    """
    prof_ram = int(profile.get("ram_gb") or 0)
    min_ram = int(profile.get("min_ram_gb", prof_ram))
    if min_ram > ram_gb:
        return False
    if prof_ram <= ram_gb:
        return True

    m = profile.get("metrics") or {}
    pw = m.get("peak_wired_gb")
    pm = m.get("peak_mlx_gb")
    if pw is not None and float(pw) > ram_gb * 0.92:
        return False
    if pm is not None and float(pm) > ram_gb * 0.90:
        return False
    return True


VALID_HARDWARE_MATCH_EVIDENCE: tuple[str, ...] = (
    "exact_chassis",
    "same_soc_reference",
    "cross_tier_reference",
    "unverified",
)

_GPU_CORES_IN_CHIP_RE = re.compile(r"\b(\d{1,3})\s*(?:-?\s*core|c)\s+gpu\b", re.I)


def _extract_profile_gpu_cores(profile: dict[str, Any]) -> Optional[int]:
    """Return explicit `profile['gpu_cores']` or parse GPU core count from `profile['chip']`."""
    raw_gc = profile.get("gpu_cores")
    if isinstance(raw_gc, int) and not isinstance(raw_gc, bool) and raw_gc > 0:
        return raw_gc
    chip_str = str(profile.get("chip") or "")
    m = _GPU_CORES_IN_CHIP_RE.search(chip_str)
    if m:
        val = int(m.group(1))
        if val > 0:
            return val
    return None


def classify_hardware_match(
    profile: Optional[dict[str, Any]],
    chip_family: Optional[str],
    ram_gb: Optional[int],
    gpu_cores: Optional[int] = None,
    *,
    chassis: Optional[str] = None,
    mac_slug: Optional[str] = None,
) -> str:
    """Classify lab-to-target hardware match evidence into the canonical 4-value enum.

    Returns:
      - ``"exact_chassis"``: Same chip family, same RAM, compatible/matching GPU cores, AND matching chassis/mac_slug.
      - ``"same_soc_reference"``: Same chip family, same RAM, compatible/matching GPU cores, different or unproven chassis.
      - ``"cross_tier_reference"``: Different chip family, different RAM, OR conflicting GPU core count (e.g. 8C != 10C).
      - ``"unverified"``: Missing profile or incomplete target `(chip_family, ram_gb)`.
    """
    target_chip = normalize_chip_family(chip_family or "")
    if not profile or not isinstance(profile, dict) or not target_chip or not ram_gb:
        return "unverified"
    prof_chip = normalize_chip_family(str(profile.get("chip") or ""))
    prof_ram = int(profile.get("ram_gb") or 0)
    if not prof_chip or not prof_ram:
        return "unverified"
    if prof_chip != target_chip or prof_ram != int(ram_gb):
        return "cross_tier_reference"

    prof_gpu = _extract_profile_gpu_cores(profile)
    target_gpu = (
        int(gpu_cores)
        if isinstance(gpu_cores, int) and not isinstance(gpu_cores, bool) and gpu_cores > 0
        else None
    )
    if prof_gpu is not None and target_gpu is not None and prof_gpu != target_gpu:
        return "cross_tier_reference"

    target_slug = str(mac_slug or "").strip().lower() or None
    prof_slug = str(profile.get("mac_slug") or "").strip().lower() or None
    target_chassis = normalize_chassis_family(chassis or target_slug or "")
    prof_chassis = normalize_chassis_family(str(profile.get("chassis") or prof_slug or ""))

    if target_slug and prof_slug:
        return "exact_chassis" if target_slug == prof_slug else "same_soc_reference"
    if target_chassis and prof_chassis:
        return "exact_chassis" if target_chassis == prof_chassis else "same_soc_reference"
    return "same_soc_reference"


def hardware_match(
    profile: dict[str, Any],
    chip_family: Optional[str],
    ram_gb: Optional[int],
    gpu_cores: Optional[int] = None,
    *,
    chassis: Optional[str] = None,
    mac_slug: Optional[str] = None,
    detailed: bool = False,
) -> str:
    """Compare the lab device tier (chip family, RAM, GPU cores, optional chassis/mac_slug) to the target host.

    With ``detailed=True``, returns the 4-value evidence enum (``exact_chassis`` | ``same_soc_reference`` |
    ``cross_tier_reference`` | ``unverified``). With default ``detailed=False``, preserves backward-compatible
    ``same_tier`` / ``reference`` / ``unspecified`` return values while strictly enforcing ``gpu_cores``
    (e.g. 8C != 10C -> ``reference``) and chassis/mac_slug conflicts when known on both sides.
    """
    if detailed:
        return classify_hardware_match(
            profile, chip_family, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug
        )
    chip = normalize_chip_family(chip_family or "")
    if not chip or not ram_gb:
        return "unspecified"
    lab = str(profile.get("chip", ""))
    if normalize_chip_family(lab) != chip or int(profile.get("ram_gb") or 0) != int(ram_gb):
        return "reference"
    prof_gpu = _extract_profile_gpu_cores(profile)
    target_gpu = (
        int(gpu_cores)
        if isinstance(gpu_cores, int) and not isinstance(gpu_cores, bool) and gpu_cores > 0
        else None
    )
    if prof_gpu is not None and target_gpu is not None and prof_gpu != target_gpu:
        return "reference"
    target_slug = str(mac_slug or "").strip().lower() or None
    prof_slug = str(profile.get("mac_slug") or "").strip().lower() or None
    if target_slug and prof_slug and target_slug != prof_slug:
        return "reference"
    target_chassis = normalize_chassis_family(chassis or target_slug or "")
    prof_chassis = normalize_chassis_family(str(profile.get("chassis") or prof_slug or ""))
    if target_chassis and prof_chassis and target_chassis != prof_chassis:
        return "reference"
    return "same_tier"


def ceil_tenth_gib(value: float) -> float:
    """Round a GiB value UP to the nearest 0.1 GiB without IEEE 754 drift."""
    dec = Decimal(str(float(value)))
    return float(dec.quantize(Decimal("0.1"), rounding=ROUND_CEILING))


def disk_space_thresholds(install_gb: Optional[float]) -> dict[str, Optional[float]]:
    """Return canonical `(install_disk_gb, min_free_disk_gib, recommended_free_disk_gib)`.

    Unified contract (v2.2 §2.2 #5 / T16):
      - `min_free_disk_gib = ceil_0.1(P + 2)`
      - `recommended_free_disk_gib = ceil_0.1(P + 15)`
    """
    if (
        not isinstance(install_gb, (int, float))
        or isinstance(install_gb, bool)
        or not math.isfinite(float(install_gb))
    ):
        return {
            "install_disk_gb": None,
            "min_free_disk_gib": None,
            "recommended_free_disk_gib": None,
        }
    need_dec = Decimal(str(float(install_gb)))
    if need_dec < 0:
        return {
            "install_disk_gb": None,
            "min_free_disk_gib": None,
            "recommended_free_disk_gib": None,
        }
    return {
        "install_disk_gb": float(need_dec),
        "min_free_disk_gib": float((need_dec + Decimal("2")).quantize(Decimal("0.1"), rounding=ROUND_CEILING)),
        "recommended_free_disk_gib": float((need_dec + Decimal("15")).quantize(Decimal("0.1"), rounding=ROUND_CEILING)),
    }


def classify_disk_space(
    install_gb: Optional[float],
    free_disk_gb: Optional[float],
) -> dict[str, Any]:
    """Classify host free disk against unified `ceil_0.1(P+2)` (insufficient) / `ceil_0.1(P+15)` (tight) thresholds."""
    th = disk_space_thresholds(install_gb)
    need = th["install_disk_gb"]
    min_free = th["min_free_disk_gib"]
    rec_free = th["recommended_free_disk_gib"]
    disk_status = "unknown"
    disk_warning = ""
    if (
        need is not None
        and min_free is not None
        and rec_free is not None
        and isinstance(free_disk_gb, (int, float))
        and not isinstance(free_disk_gb, bool)
        and math.isfinite(float(free_disk_gb))
    ):
        free = float(free_disk_gb)
        if free < min_free:
            disk_status = "insufficient"
            disk_warning = (
                f"Insufficient disk space: profile needs ~{need:.1f} GiB plus 2 GiB headroom "
                f"(min {min_free:.1f} GiB free), only {free:.1f} GiB free "
                "(free up space, choose a smaller quantization, or pass dest_dir on an external SSD)."
            )
        elif free < rec_free:
            disk_status = "tight"
            disk_warning = (
                f"Tight disk headroom: profile needs ~{need:.1f} GiB (recommended {rec_free:.1f} GiB free) "
                f"out of {free:.1f} GiB free (~{max(0.0, free - need):.1f} GiB left for macOS virtual memory/updates)."
            )
        else:
            disk_status = "ok"
    return {
        **th,
        "disk_status": disk_status,
        "disk_warning": disk_warning,
    }


def install_disk_gb(slug: str, profile: dict[str, Any]) -> Optional[float]:
    """Fresh-install GiB, including source weights needed for local quantization.

    Floors rounded up from upstream file manifests on 2026-12-12. Keep the lab's
    disk_gb intact. These estimates can change as upstream repos evolve.
    """
    recorded = profile.get("disk_gb")
    prepared = profile.get("install_disk_gb")
    if isinstance(prepared, (int, float)) and isinstance(recorded, (int, float)):
        return max(float(recorded), float(prepared))
    if not isinstance(recorded, (int, float)):
        return None
    engine = infer_engine_id(str(profile.get("engine", "")), profile.get("recipe"))
    floor = 0.0
    if engine in ("mflux", "diffusers-mps", "mlx-video"):
        # Use the Diffusers tree without duplicate standalone or alternate model weights.
        floor = {
            "flux2-klein-4b": 16, "flux2-klein-9b": 33, "z-image-turbo": 31,
            "qwen-image-2.1": 31, "wan2.2-t2v-a14b": 120,
            "minimax-h3-image": 191, "minimax-h3": 160,
        }.get(slug, 0)
        if slug == "wan2.2-t2v-a14b" and engine == "mlx-video":
            # Converted shards are retained for subsequent launches.
            floor += float(recorded) if recorded < 100 else 32
    if engine == "llama.cpp" and slug == "qwen4-35b-a3b":
        pid = profile.get("profile_id", "")
        floor = 21 if "iq1-m" in pid else 26 if "q2-k-xl" in pid else 27
    return max(float(recorded), floor)


def get_profile_requirements(profile: dict[str, Any]) -> dict[str, Any]:
    """Return canonical `(min_macos, min_chip, requires_sudo)` for both full YAML and stripped catalog profiles."""
    if profile.get("min_macos") and profile.get("min_chip") and isinstance(profile.get("requires_sudo"), bool):
        return {
            "min_macos": str(profile["min_macos"]),
            "min_chip": str(profile["min_chip"]).lower(),
            "requires_sudo": bool(profile["requires_sudo"]),
        }
    # When full YAML has `engine` or `recipe`, infer accurately; for stripped catalog entries lacking
    # explicit fields, derive safely from profile_id naming.
    if profile.get("engine") or profile.get("recipe"):
        reqs = infer_profile_requirements(None, profile)
        return {
            "min_macos": reqs["min_macos"],
            "min_chip": reqs["min_chip"],
            "requires_sudo": reqs["requires_sudo"],
        }
    pid = str(profile.get("profile_id") or "").lower()
    if "splash" in pid:
        mm, mc = "26.4", "m3"
    elif "draw-things" in pid or "mps" in pid or "pih3" in pid or "fbcache" in pid or "lightning4" in pid or "taylorseer" in pid:
        mm, mc = "15.0", "m1"
    elif "llamacpp" in pid or "mflux" in pid or "mlx" in pid:
        mm, mc = "14.0", "m1"
    else:
        mm, mc = "15.0", "m1"
    ram_gb = int(profile.get("ram_gb") or 0)
    metrics = profile.get("metrics") or {}
    peak_w = float(metrics.get("peak_wired_gb") or metrics.get("peak_mlx_gb") or 0.0)
    req_sudo = pid.endswith("-sudo") or (ram_gb > 24 and peak_w > ram_gb * 0.72)
    return {
        "min_macos": str(profile.get("min_macos") or mm),
        "min_chip": str(profile.get("min_chip") or mc).lower(),
        "requires_sudo": bool(profile["requires_sudo"]) if isinstance(profile.get("requires_sudo"), bool) else req_sudo,
    }


def check_profile_compatibility(
    profile: dict[str, Any],
    *,
    ram_gb: Optional[int] = None,
    chip_family: Optional[str] = None,
    macos_version: Optional[str] = None,
    free_disk_gb: Optional[float] = None,
    metal_working_set_mb: Optional[int] = None,
) -> dict[str, Any]:
    """Evaluate RAM, macOS version, Apple Silicon generation, free disk, and Metal working set compatibility."""
    reqs = get_profile_requirements(profile)
    min_macos = reqs["min_macos"]
    min_chip = reqs["min_chip"]
    requires_sudo = reqs["requires_sudo"]

    ram_ok = is_profile_safe_for_ram(profile, ram_gb) if ram_gb is not None else True
    os_check = is_macos_at_least(macos_version, min_macos) if macos_version else None
    os_ok = os_check is not False
    chip_check = is_chip_at_least(chip_family, min_chip) if chip_family else None
    chip_ok = chip_check is not False

    incompatible_reasons: list[str] = []
    warnings: list[str] = []
    if not ram_ok:
        incompatible_reasons.append(f"Requires >= {profile.get('min_ram_gb', profile.get('ram_gb'))} GB Unified Memory (host: {ram_gb} GB).")
    if not os_ok:
        incompatible_reasons.append(f"Requires macOS {min_macos}+ (host: macOS {macos_version}).")
    if not chip_ok:
        incompatible_reasons.append(f"Requires Apple {min_chip.upper()} or newer (host: {chip_family}).")

    disk_gb = profile.get("install_disk_gb", profile.get("disk_gb"))
    disk_info = classify_disk_space(disk_gb if isinstance(disk_gb, (int, float)) and not isinstance(disk_gb, bool) else None, free_disk_gb)
    disk_status = disk_info["disk_status"]
    disk_warning = disk_info["disk_warning"]
    if disk_warning:
        warnings.append(disk_warning)

    tested_macos_raw = profile.get("tested_macos", profile.get("macos"))
    tested_macos = str(tested_macos_raw).strip() if tested_macos_raw not in (None, "") else None

    metal_limit_warning = ""
    if metal_working_set_mb and metal_working_set_mb > 0:
        metrics = profile.get("metrics") or {}
        pw = metrics.get("peak_wired_gb")
        metal_gib = metal_working_set_mb / 1024.0
        if pw is not None and float(pw) > metal_gib * 1.08 and not requires_sudo:
            metal_limit_warning = (
                f"Host Metal working set is {metal_gib:.2f} GiB ({metal_working_set_mb} MiB), tighter than "
                f"lab peak wired {float(pw):.1f} GB; runner will auto-clamp --max-memory where supported."
            )
            warnings.append(metal_limit_warning)

    return {
        "compatible": ram_ok and os_ok and chip_ok,
        "ram_ok": ram_ok,
        "os_ok": os_ok,
        "chip_ok": chip_ok,
        "min_macos": min_macos,
        "tested_macos": tested_macos,
        "min_chip": min_chip,
        "requires_sudo": requires_sudo,
        "disk_gb": disk_info["install_disk_gb"],
        "install_disk_gb": disk_info["install_disk_gb"],
        "min_free_disk_gib": disk_info["min_free_disk_gib"],
        "recommended_free_disk_gib": disk_info["recommended_free_disk_gib"],
        "disk_status": disk_status,
        "disk_warning": disk_warning,
        "metal_limit_warning": metal_limit_warning,
        "incompatible_reasons": incompatible_reasons,
        "warnings": warnings,
    }


def _priority_role_rank(priority: str, profile: dict[str, Any]) -> int:
    role = str(profile.get("role_tag") or "")
    is_rec = bool(profile.get("tier_recommended") or profile.get("recommended"))
    if priority == "quality":
        if role == "high-precision":
            return 0
        if role == "daily-best" or is_rec:
            return 1
        if role == "long-ctx":
            return 2
        if role == "compat":
            return 3
        return 4
    if priority == "speed":
        if role == "speed-max":
            return 0
        if role == "daily-best" or is_rec:
            return 1
        return 2
    if priority == "long-context":
        if role == "long-ctx":
            return 0
        if role == "daily-best" or is_rec:
            return 1
        return 2
    # Default "balanced" / "coding-agent"
    if is_rec or role == "daily-best":
        return 0
    if role == "compat":
        return 2
    return 1


def _resolve_profile_qq_for_scoring(
    meta: dict[str, Any] | None,
    profile: dict[str, Any],
) -> dict[str, Any] | None:
    if not isinstance(profile, dict):
        return None
    if profile.get("_catalog_qq_resolved") is True:
        pub_qq = profile.get("public_resolved_quality")
        return pub_qq if isinstance(pub_qq, dict) else None
    if isinstance(profile.get("_quant_quality"), dict):
        return profile["_quant_quality"]
    if isinstance(meta, dict):
        return resolve_profile_quant_quality(meta, profile)
    return None


def compute_profile_utility(
    category: str,
    meta: dict[str, Any] | None,
    profile: dict[str, Any],
    *,
    ram_gb: int | None = None,
    usage_mode: str = "copilot",
    priority: str = "balanced",
    target_headroom_tier: str | None = None,
) -> dict[str, Any]:
    """Compute v3.0 multi-factor utility score, eligibility, and tie-break diagnostics for a single profile."""
    prof = profile if isinstance(profile, dict) else {}
    cat = str(category or prof.get("category") or (meta or {}).get("category") or "llm").strip().lower()
    eff_ram = (
        int(ram_gb)
        if isinstance(ram_gb, int) and not isinstance(ram_gb, bool) and ram_gb > 0
        else (
            int(prof["ram_gb"])
            if isinstance(prof.get("ram_gb"), (int, float))
            and not isinstance(prof.get("ram_gb"), bool)
            and float(prof["ram_gb"]) > 0
            else 24
        )
    )
    resolved_qq = _resolve_profile_qq_for_scoring(meta, prof)
    fidelity = evaluate_fidelity_from_resolved_qq(cat, meta, prof, resolved_qq)
    plan = resolve_effective_execution_plan(
        cat,
        meta,
        prof,
        ram_gb=eff_ram,
        requested_usage_mode=usage_mode,
        target_headroom_tier=target_headroom_tier,
        resolved_qq=resolved_qq,
    )
    is_thinking = is_thinking_default_model(meta, prof, resolved_qq)
    hp = extract_headline_perf(cat, prof)
    ut = classify_usability_tier(cat, prof)
    sw = classify_swap_state(prof)
    spec_ver = str(prof.get("bench_spec_version") or "").strip()

    metrics = prof.get("metrics") if isinstance(prof.get("metrics"), dict) else {}
    scored_ctx = plan["scored_effective_ctx"]

    raw_hp_val = hp.get("value")
    headline_val = (
        float(raw_hp_val)
        if isinstance(raw_hp_val, (int, float)) and not isinstance(raw_hp_val, bool) and math.isfinite(float(raw_hp_val))
        else 0.0
    )

    tier_tg_val: float | None = None
    if cat in ("llm", "vlm"):
        if isinstance(scored_ctx, int) and scored_ctx > 0:
            tag = _ctx_metric_tag(scored_ctx)
            raw_tier_tg = metrics.get(f"tg_{tag}_tok_s")
            if isinstance(raw_tier_tg, (int, float)) and not isinstance(raw_tier_tg, bool) and float(raw_tier_tg) > 0:
                tier_tg_val = float(raw_tier_tg)
        tg_eff = tier_tg_val if tier_tg_val is not None else headline_val
        gen_s: float | None = None
    else:
        tg_eff = 0.0
        gen_s = headline_val if headline_val > 0 else None

    ht = plan["effective_headroom_tier"]
    if plan["requested_usage_mode"] == "dedicated":
        g_headroom = 1.00 if plan["within_authorized_budget"] else 0.50
    else:
        if ht == "copilot":
            g_headroom = 1.00
        elif ht == "solo_desktop":
            g_headroom = 0.92
        elif ht == "dedicated_server":
            g_headroom = 0.75
        else:
            g_headroom = 0.50

    fid_aa_raw = fidelity.get("fidelity_adjusted_aa")
    fid_factor = float(fidelity.get("fidelity_factor") or 0.0)
    if fid_aa_raw is not None:
        fid_aa = float(fid_aa_raw)
    elif isinstance(meta, dict) and isinstance(meta.get("aa_score"), (int, float)) and not isinstance(meta.get("aa_score"), bool):
        fid_aa = float(meta["aa_score"]) * fid_factor
    else:
        fid_aa = (100.0 * fid_factor) if cat in ("image", "video") else 0.0

    if cat in ("llm", "vlm"):
        coding_abs = fidelity.get("coding_agent_abs_pct")
        if priority == "coding-agent" and isinstance(coding_abs, (int, float)) and not isinstance(coding_abs, bool):
            cap_score = 0.50 * fid_aa + 0.50 * (0.30 * float(coding_abs))
        else:
            cap_score = fid_aa

        if scored_ctx is None or scored_ctx < 4096:
            g_ctx = 0.40
        elif scored_ctx < 32768:
            g_ctx = 0.75 * ((float(scored_ctx) / 32768.0) ** 0.25)
        else:
            g_ctx = 1.00 + 0.05 * min(3.0, math.log2(float(scored_ctx) / 32768.0))

        v_ref = 45.0 if is_thinking else 30.0
        v_clamped = max(float(tg_eff), 1.0)
        g_speed = max(0.80, min(1.15, 0.85 + 0.15 * math.log(v_clamped / 15.0) / math.log(v_ref / 15.0)))
        utility_score = round(cap_score * g_ctx * g_speed * g_headroom, 6)
    else:
        cap_score = fid_aa
        g_ctx = 1.0
        t_ref = 45.0 if cat == "image" else 180.0
        t_gen = max(float(gen_s), 1.0) if gen_s is not None else t_ref
        g_speed = max(0.75, min(1.25, (t_ref / t_gen) ** 0.20))
        utility_score = round(cap_score * g_speed * g_headroom, 6)

    # Hard admission gates shared across utility scoring and Top-Picks selection
    swap_ok = sw["state"] not in ("scoped_experimental_swap", "invalid")
    if spec_ver in ("2.0", "3.0"):
        swap_ok = sw["state"] == "zero_swap"

    usability_ok = bool(ut["is_recommendable"]) and str(prof.get("role_tag") or "").strip() != "experimental"

    var_dict: dict[str, Any] | None = None
    if isinstance(resolved_qq, dict):
        if isinstance(resolved_qq.get("variant"), dict):
            var_dict = resolved_qq["variant"]
        elif "quality_eval_version" in resolved_qq:
            var_dict = resolved_qq

    v21_hard_fail = False
    if cat in ("llm", "vlm") and isinstance(var_dict, dict) and str(var_dict.get("quality_eval_version") or "").strip() == "2.1":
        rec_pct = var_dict.get("recovery_pct")
        if isinstance(rec_pct, (int, float)) and not isinstance(rec_pct, bool) and float(rec_pct) < 90.0:
            v21_hard_fail = True
        min_dim = var_dict.get("min_dim_recovery_pct")
        if isinstance(min_dim, (int, float)) and not isinstance(min_dim, bool):
            if float(min_dim) < 80.0:
                v21_hard_fail = True
        else:
            dim_recs = [
                float(var_dict[dk])
                for dk in ("lcb_recovery_pct", "bfcl_recovery_pct", "reason_recovery_pct", "ifeval_recovery_pct")
                if isinstance(var_dict.get(dk), (int, float)) and not isinstance(var_dict.get(dk), bool)
            ]
            if dim_recs and min(dim_recs) < 80.0:
                v21_hard_fail = True

    fid_ok = (
        fidelity["fidelity_status"] != "failed"
        and (spec_ver != "3.0" or fidelity["fidelity_status"] == "passed")
        and not v21_hard_fail
        and (cat not in ("llm", "vlm") or fid_factor >= 0.85)
    )

    speed_ok = True
    if cat in ("llm", "vlm"):
        if headline_val < (30.0 if is_thinking else 20.0):
            speed_ok = False
        if scored_ctx is not None and tier_tg_val is not None and tier_tg_val < (22.0 if is_thinking else 15.0):
            speed_ok = False

    eligible_base = swap_ok and usability_ok and fid_ok and speed_ok and bool(plan["within_authorized_budget"])
    eligible = eligible_base and bool(plan["eligible_for_requested_mode"])

    return {
        "utility_score": utility_score,
        "eligible": eligible,
        "plan": plan,
        "fidelity": fidelity,
        "kld_for_tiebreak": fidelity.get("kld_for_tiebreak"),
        "scored_effective_ctx": scored_ctx,
        "effective_headroom_tier": ht,
        "net_user_app_gib": plan["net_user_app_gib"],
        "tg_eff": tg_eff,
        "gen_s": gen_s,
        "cap_score": round(cap_score, 4),
        "g_ctx": round(g_ctx, 6),
        "g_speed": round(g_speed, 6),
        "g_headroom": round(g_headroom, 4),
        "is_thinking": is_thinking,
        "eligible_base_no_headroom": eligible_base,
    }


def _reference_hardware_tier_key(
    profile: dict[str, Any],
    norm_chip: str,
    ram_gb: Optional[int],
    target_bw: float,
    free_disk_gb: Optional[float],
    is_usable: bool,
    *,
    gpu_cores: Optional[int] = None,
    chassis: Optional[str] = None,
    mac_slug: Optional[str] = None,
) -> tuple[Any, ...]:
    """Pure 12-tuple hardware distance key (100% invariant to `priority` and `usage_mode`)."""
    p_chip = normalize_chip_family(str(profile.get("chip", "")))
    p_ram = int(profile.get("ram_gb") or 0)
    req_sudo = get_profile_requirements(profile)["requires_sudo"]

    disk_need = profile.get("install_disk_gb", profile.get("disk_gb"))
    min_free = disk_space_thresholds(
        disk_need if isinstance(disk_need, (int, float)) and not isinstance(disk_need, bool) else None
    )["min_free_disk_gib"]
    disk_fit = int(free_disk_gb is not None and min_free is not None and float(free_disk_gb) < min_free)

    if norm_chip and ram_gb is not None:
        hw_m = hardware_match(profile, norm_chip, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug)
        exact_chip_ram = 0 if hw_m == "same_tier" else 1
    else:
        exact_chip_ram = 0 if (norm_chip and p_chip == norm_chip) else 1
    exact_chip = 0 if (norm_chip and p_chip == norm_chip) else 1

    if ram_gb is not None:
        verified_fit = 0 if p_ram <= ram_gb else 1
        ram_dist = abs(ram_gb - p_ram)
    else:
        verified_fit = 0
        ram_dist = p_ram

    p_bw = resolve_chip_ceilings(str(profile.get("chip", "")), ram_gb=p_ram)[0]
    return (
        disk_fit,
        exact_chip_ram,
        0 if is_usable else 1,
        verified_fit,
        ram_dist,
        exact_chip,
        1 if (req_sudo and (ram_gb or 0) <= 24) else 0,
        round(abs(p_bw - target_bw), 3),
        round(p_bw, 3),
        p_chip,
        p_ram,
        int(_extract_profile_gpu_cores(profile) or 0),
    )


def _sort_single_model_deadband(
    items: list[tuple[dict[str, Any], dict[str, Any], float, int]],
) -> list[dict[str, Any]]:
    """Order-independent two-step 1.5% deadband ranking within a single hardware tier & eligibility bucket."""
    if len(items) <= 1:
        return [it[0] for it in items]
    u_max = max(float(it[1]["utility_score"]) for it in items)
    if u_max > 0.0:
        threshold = 0.985 * u_max
        top_band = [it for it in items if float(it[1]["utility_score"]) >= threshold]
        rest = [it for it in items if float(it[1]["utility_score"]) < threshold]
    else:
        top_band = list(items)
        rest = []

    def _tb_key(it: tuple[dict[str, Any], dict[str, Any], float, int]) -> tuple[Any, ...]:
        p, util, perf, _ = it
        kld = util.get("kld_for_tiebreak")
        is_tier_rec = bool(p.get("tier_recommended") or p.get("recommended"))
        s_ctx = util.get("scored_effective_ctx") or 0
        net_app = util.get("net_user_app_gib")
        return (
            kld if kld is not None else float("inf"),
            0 if is_tier_rec else 1,
            -int(s_ctx),
            -(float(net_app) if net_app is not None else -999.0),
            -perf,
            str(p.get("profile_id") or ""),
        )

    def _rest_key(it: tuple[dict[str, Any], dict[str, Any], float, int]) -> tuple[Any, ...]:
        p, util, perf, _ = it
        kld = util.get("kld_for_tiebreak")
        is_tier_rec = bool(p.get("tier_recommended") or p.get("recommended"))
        return (
            -float(util["utility_score"]),
            kld if kld is not None else float("inf"),
            0 if is_tier_rec else 1,
            -perf,
            str(p.get("profile_id") or ""),
        )

    top_band.sort(key=_tb_key)
    rest.sort(key=_rest_key)
    return [it[0] for it in top_band] + [it[0] for it in rest]


_VERIFIED_HOST_LEDGER_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_VERIFIED_HOST_CATALOG_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def _ledger_matches_host(
    ledger: dict[str, Any],
    norm_chip: str,
    ram_int: int,
    target_gpu: Optional[int],
    target_chassis: str,
    target_slug: Optional[str],
) -> bool:
    l_chip = normalize_chip_family(str(ledger.get("chip") or ""))
    l_ram = int(ledger.get("ram_gb") or 0)
    if l_chip != norm_chip or l_ram != ram_int:
        return False
    l_gc_raw = ledger.get("gpu_cores")
    l_gc = int(l_gc_raw) if isinstance(l_gc_raw, int) and not isinstance(l_gc_raw, bool) and l_gc_raw > 0 else None
    if l_gc is not None and target_gpu is not None and l_gc != target_gpu:
        return False
    l_slug = str(ledger.get("mac_slug") or "").strip().lower() or None
    if target_slug and l_slug and target_slug != l_slug:
        return False
    l_chassis = normalize_chassis_family(str(ledger.get("chassis") or l_slug or ""))
    if target_chassis and l_chassis and target_chassis != l_chassis:
        return False
    return True


def _cached_machine_ledgers(repo_root: Optional[Path]) -> list[dict[str, Any]]:
    try:
        repo = find_repo_root(repo_root)
    except FileNotFoundError:
        return []
    machines_dir = repo / "machines"
    if not machines_dir.is_dir():
        return []
    key = str(machines_dir.resolve())
    try:
        mtime = max([machines_dir.stat().st_mtime] + [f.stat().st_mtime for f in machines_dir.glob("*.yaml")])
    except OSError:
        mtime = 0.0
    cached = _VERIFIED_HOST_LEDGER_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    ledgers = list(load_machine_ledgers(repo).values())
    _VERIFIED_HOST_LEDGER_CACHE[key] = (mtime, ledgers)
    return ledgers


def _cached_catalog_host_profiles(repo_root: Optional[Path]) -> list[dict[str, Any]]:
    catalog = Path(__file__).with_name("catalog.json")
    if repo_root is None and catalog.is_file():
        key = f"catalog:{catalog.resolve()}"
        try:
            mtime = catalog.stat().st_mtime
        except OSError:
            mtime = 0.0
        cached = _VERIFIED_HOST_CATALOG_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        profs: list[dict[str, Any]] = []
        for rec in load_registry(None, include_superseded=False):
            for p in rec.profiles:
                profs.append(
                    {
                        "chip": p.get("chip"),
                        "ram_gb": p.get("ram_gb"),
                        "gpu_cores": _extract_profile_gpu_cores(p),
                        "chassis": p.get("chassis"),
                        "mac_slug": p.get("mac_slug"),
                    }
                )
        _VERIFIED_HOST_CATALOG_CACHE[key] = (mtime, profs)
        return profs
    try:
        repo = find_repo_root(repo_root)
    except FileNotFoundError:
        return []
    models_dir = repo / "models"
    key = f"repo:{repo.resolve()}"
    try:
        mtime = models_dir.stat().st_mtime
    except OSError:
        mtime = 0.0
    cached = _VERIFIED_HOST_CATALOG_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    profs = []
    for rec in load_registry(repo, include_superseded=False):
        for p in rec.profiles:
            profs.append(
                {
                    "chip": p.get("chip"),
                    "ram_gb": p.get("ram_gb"),
                    "gpu_cores": _extract_profile_gpu_cores(p),
                    "chassis": p.get("chassis"),
                    "mac_slug": p.get("mac_slug"),
                }
            )
    _VERIFIED_HOST_CATALOG_CACHE[key] = (mtime, profs)
    return profs


def is_verified_host_tier(
    chip_family: str | None,
    ram_gb: int | None,
    gpu_cores: int | None = None,
    *,
    chassis: str | None = None,
    mac_slug: str | None = None,
    all_records: list[ModelRecord] | None = None,
    repo_root: Path | None = None,
) -> bool:
    """Determine whether `(chip_family, ram_gb, ...)` is a bare-metal verified host tier.

    Uses union (OR) across:
      1. `machines/*.yaml` ledgers (when available).
      2. Raw unfiltered profiles in `all_records` (including experimental profiles).
      3. Full cached catalog when `all_records` is omitted or a single-category subset (`len < 18`).
    """
    norm_chip = normalize_chip_family(chip_family or "")
    if not norm_chip or not isinstance(ram_gb, int) or isinstance(ram_gb, bool) or ram_gb <= 0:
        return False

    target_gpu = (
        int(gpu_cores)
        if isinstance(gpu_cores, int) and not isinstance(gpu_cores, bool) and gpu_cores > 0
        else None
    )
    target_slug = str(mac_slug or "").strip().lower() or None
    target_chassis = normalize_chassis_family(chassis or target_slug or "")

    # 1. Machine ledgers
    for ledger in _cached_machine_ledgers(repo_root):
        if _ledger_matches_host(ledger, norm_chip, ram_gb, target_gpu, target_chassis, target_slug):
            return True

    # 2. Raw unfiltered profiles in all_records (including experimental, unaffected by OS/disk/category filters)
    if all_records:
        for rec in all_records:
            for p in rec.profiles:
                if _is_superseded(p):
                    continue
                if hardware_match(p, norm_chip, ram_gb, target_gpu, chassis=chassis, mac_slug=mac_slug) == "same_tier":
                    return True

    # 3. Cached full catalog when all_records is omitted or a category-filtered subset (< 18 models)
    if all_records is None or len(all_records) < 18:
        for p in _cached_catalog_host_profiles(repo_root):
            if hardware_match(p, norm_chip, ram_gb, target_gpu, chassis=chassis, mac_slug=mac_slug) == "same_tier":
                return True

    return False


def _infer_records_repo_root(records: list[ModelRecord]) -> Optional[Path]:
    """Infer an isolated repository root from `ModelRecord.path` when records were loaded from a custom repo."""
    if not records:
        return None
    sample_path = records[0].path
    if not isinstance(sample_path, Path) or len(sample_path.parents) < 3:
        return None
    cand = sample_path.parents[2]
    if (cand / "models").is_dir() and (cand / "pyproject.toml").is_file():
        return cand
    return None


@dataclass
class ModelRecord:
    slug: str
    category: str
    path: Path
    meta: dict[str, Any]
    profiles: list[dict[str, Any]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return str(self.meta["name"])

    @property
    def min_ram_gb(self) -> int:
        return int(self.meta["min_ram_gb"])

    def recommended_profiles(
        self,
        ram_gb: Optional[int] = None,
        chip_family: Optional[str] = None,
        include_experimental: bool = True,
        macos_version: Optional[str] = None,
        free_disk_gb: Optional[float] = None,
        priority: str = "balanced",
        gpu_cores: Optional[int] = None,
        chassis: Optional[str] = None,
        mac_slug: Optional[str] = None,
        *,
        usage_mode: str = "copilot",
        target_headroom_tier: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Return hardware- and OS-safe profiles ranked best-first for `(ram_gb, chip_family, macos_version, priority, usage_mode)`.

        When `chip_family` is specified, pure 12-tuple hardware distance (`_reference_hardware_tier_key`) ALWAYS takes
        precedence over `priority` and `usage_mode` (preventing cross-priority reference hardware jumping). Within each
        identical hardware tier, `balanced`/`coding-agent` applies order-independent 1.5% utility deadband tie-breaking.
        """
        norm_chip = normalize_chip_family(chip_family or "")
        eff_priority = (
            priority
            if priority in ("balanced", "quality", "speed", "long-context", "coding-agent")
            else "balanced"
        )
        req_mode = str(usage_mode or "copilot").strip().lower()
        if req_mode not in ("copilot", "dedicated"):
            raise ValueError(f"invalid usage_mode '{usage_mode}' (expected 'copilot' or 'dedicated')")

        pool = [p for p in self.profiles if not _is_superseded(p)]
        if not include_experimental:
            exact = [
                p for p in pool
                if hardware_match(p, norm_chip, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug) == "same_tier"
            ]
            if exact and not any(classify_usability_tier(self.category, p)["is_recommendable"] for p in exact):
                return []  # A faster reference machine cannot override an experimental-only local tier.
            pool = [p for p in pool if classify_usability_tier(self.category, p)["is_recommendable"]]

        # Enforce hard macOS version & Apple Silicon chip-generation compatibility gates
        if macos_version or norm_chip:
            filtered: list[dict[str, Any]] = []
            for p in pool:
                reqs = get_profile_requirements(p)
                if macos_version and is_macos_at_least(macos_version, reqs["min_macos"]) is False:
                    continue
                if norm_chip and is_chip_at_least(norm_chip, reqs["min_chip"]) is False:
                    continue
                filtered.append(p)
            pool = filtered

        if ram_gb is None and not norm_chip:
            recs = [p for p in pool if p.get("recommended")]
            if recs:
                return recs
            tier_recs = [p for p in pool if p.get("tier_recommended")]
            return tier_recs or pool

        cands = pool
        if ram_gb is not None:
            cands = [p for p in cands if is_profile_safe_for_ram(p, ram_gb)]
        if not cands:
            return []

        if not norm_chip:
            # Pure --ram generic lookup (no chip specified): preserve backward-compatible RAM-tier sort
            def _ram_only_sort_key(p: dict[str, Any]) -> tuple[Any, ...]:
                p_ram = int(p.get("ram_gb") or 0)
                is_tier_rec = bool(p.get("tier_recommended") or p.get("recommended"))
                is_usable = classify_usability_tier(self.category, p)["is_recommendable"]
                perf = _primary_perf_score(self.category, p)
                prio_rank = _priority_role_rank(eff_priority, p)
                req_sudo = get_profile_requirements(p)["requires_sudo"]
                verified_fit = 0 if (ram_gb is None or p_ram <= ram_gb) else 1
                ram_dist = abs(ram_gb - p_ram) if ram_gb is not None else 0
                p_bw = resolve_chip_ceilings(str(p.get("chip", "")), ram_gb=p_ram)[0]
                bw_metric = -p_bw
                disk_need = p.get("install_disk_gb", p.get("disk_gb"))
                min_free = disk_space_thresholds(
                    disk_need if isinstance(disk_need, (int, float)) and not isinstance(disk_need, bool) else None
                )["min_free_disk_gib"]
                disk_fit = int(free_disk_gb is not None and min_free is not None and float(free_disk_gb) < min_free)

                if eff_priority == "speed":
                    return (disk_fit, 1, 0 if is_usable else 1, verified_fit, ram_dist, 1, 1 if (req_sudo and (ram_gb or 0) <= 24) else 0, -perf, prio_rank, bw_metric)
                if eff_priority in ("quality", "long-context"):
                    return (disk_fit, 1, 0 if is_usable else 1, verified_fit, ram_dist, 1, 1 if (req_sudo and (ram_gb or 0) <= 24) else 0, prio_rank, bw_metric, -perf)
                return (disk_fit, 1, 0 if is_usable else 1, verified_fit, ram_dist, 1, 0 if is_tier_rec else 1, 0 if is_tier_rec else 1, 1 if (req_sudo and (ram_gb or 0) <= 24) else 0, bw_metric, -perf)

            return sorted(cands, key=_ram_only_sort_key)

        target_bw = resolve_chip_ceilings(norm_chip, ram_gb=ram_gb)[0]
        grouped: dict[tuple[Any, ...], list[tuple[dict[str, Any], dict[str, Any], float, int]]] = {}
        for p in cands:
            is_usable = classify_usability_tier(self.category, p)["is_recommendable"]
            hw_key = _reference_hardware_tier_key(
                p,
                norm_chip,
                ram_gb,
                target_bw,
                free_disk_gb,
                is_usable,
                gpu_cores=gpu_cores,
                chassis=chassis,
                mac_slug=mac_slug,
            )
            util = compute_profile_utility(
                self.category,
                self.meta,
                p,
                ram_gb=ram_gb,
                usage_mode=req_mode,
                priority=eff_priority,
                target_headroom_tier=target_headroom_tier,
            )
            perf = _primary_perf_score(self.category, p)
            prio_rank = _priority_role_rank(eff_priority, p)
            grouped.setdefault(hw_key, []).append((p, util, perf, prio_rank))

        ordered: list[dict[str, Any]] = []
        for hw_key in sorted(grouped):
            tier_items = grouped[hw_key]
            elig_buckets: dict[int, list[tuple[dict[str, Any], dict[str, Any], float, int]]] = {}
            for item in tier_items:
                p, util, _, _ = item
                if util["eligible"]:
                    eb = 0
                elif (
                    req_mode == "copilot"
                    and target_headroom_tier is None
                    and util["effective_headroom_tier"] == "solo_desktop"
                    and util.get("eligible_base_no_headroom")
                    and not get_profile_requirements(p)["requires_sudo"]
                ):
                    eb = 1
                else:
                    eb = 2
                elig_buckets.setdefault(eb, []).append(item)

            for eb in sorted(elig_buckets):
                bucket = elig_buckets[eb]
                if eff_priority == "speed":
                    bucket.sort(
                        key=lambda it: (
                            -it[2],
                            it[3],
                            -float(it[1]["utility_score"]),
                            str(it[0].get("profile_id") or ""),
                        )
                    )
                    ordered.extend(it[0] for it in bucket)
                elif eff_priority in ("quality", "long-context"):
                    bucket.sort(
                        key=lambda it: (
                            it[3],
                            -float(it[1]["utility_score"]),
                            -it[2],
                            str(it[0].get("profile_id") or ""),
                        )
                    )
                    ordered.extend(it[0] for it in bucket)
                else:
                    ordered.extend(_sort_single_model_deadband(bucket))
        return ordered


def public_plan_id(slug: str, profile_id: str) -> str:
    """Stable site lookup key. Profile IDs alone can repeat across models."""
    import hashlib

    return hashlib.sha256(f"{slug}/{profile_id}".encode()).hexdigest()[:24]


def recommend_top_picks_for_host(
    records: list[ModelRecord],
    ram_gb: int,
    chip_family: Optional[str] = None,
    priority: str = "balanced",
    macos_version: Optional[str] = None,
    gpu_cores: Optional[int] = None,
    free_disk_gb: Optional[float] = None,
    chassis: Optional[str] = None,
    mac_slug: Optional[str] = None,
    *,
    usage_mode: str = "copilot",
    category_filter: Optional[str] = None,
    diagnostics: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Compute curated v3.0 'Best Picks' cards for a given `(chip_family, ram_gb, macos_version, usage_mode)` host.

    Shared by `m2m recommend`, `m2m quickstart`, `m2m_recommend_models` (MCP), and `model2metal.dev`.
    """
    norm_chip = normalize_chip_family(chip_family or "")
    req_mode = str(usage_mode or "copilot").strip().lower()
    if req_mode not in ("copilot", "dedicated"):
        raise ValueError(f"invalid usage_mode '{usage_mode}' (expected 'copilot' or 'dedicated')")
    eff_priority = (
        priority
        if priority in ("balanced", "quality", "speed", "long-context", "coding-agent")
        else "balanced"
    )
    cat_filter = str(category_filter).strip().lower() if category_filter else None

    inferred_root = _infer_records_repo_root(records)
    verified_host = is_verified_host_tier(
        norm_chip or None,
        ram_gb,
        gpu_cores,
        chassis=chassis,
        mac_slug=mac_slug,
        all_records=records,
        repo_root=inferred_root,
    )

    if diagnostics is not None:
        diagnostics["verified_host"] = verified_host
        diagnostics["requested_usage_mode"] = req_mode
        diagnostics["priority"] = eff_priority
        diagnostics.setdefault("empty_slots", {})
        diagnostics.setdefault("modality_anchors", {})

    # Collect hardware-, OS-, disk-, swap-, usability-, and sudo-safe candidates per model.
    per_model_candidates: list[tuple[ModelRecord, list[dict[str, Any]]]] = []
    for r in records:
        if cat_filter and r.category != cat_filter:
            continue
        if r.min_ram_gb > ram_gb:
            continue
        active_profs = [p for p in r.profiles if not _is_superseded(p)]
        if norm_chip:
            exact_local = [
                p for p in active_profs
                if hardware_match(p, norm_chip, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug) == "same_tier"
            ]
            if exact_local and not any(classify_usability_tier(r.category, p)["is_recommendable"] for p in exact_local):
                continue

        safe_profs: list[dict[str, Any]] = []
        for p in active_profs:
            if not is_profile_safe_for_ram(p, ram_gb):
                continue
            reqs = get_profile_requirements(p)
            if macos_version and is_macos_at_least(macos_version, reqs["min_macos"]) is False:
                continue
            if norm_chip and is_chip_at_least(norm_chip, reqs["min_chip"]) is False:
                continue
            if check_profile_compatibility(p, free_disk_gb=free_disk_gb)["disk_status"] == "insufficient":
                continue
            if ram_gb <= 24 and reqs["requires_sudo"]:
                continue
            if not classify_usability_tier(r.category, p)["is_recommendable"]:
                continue
            if str(p.get("role_tag") or "").strip() == "experimental":
                continue
            sw = classify_swap_state(p)
            spec_ver = str(p.get("bench_spec_version") or "").strip()
            if sw["state"] in ("scoped_experimental_swap", "invalid"):
                continue
            if spec_ver in ("2.0", "3.0") and sw["state"] != "zero_swap":
                continue
            if verified_host:
                if hardware_match(p, norm_chip, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug) == "reference":
                    continue
            safe_profs.append(p)

        if safe_profs:
            per_model_candidates.append((r, safe_profs))

    # For unverified hosts with an explicit chip_family, lock each modality group to its single
    # nearest-bandwidth compliant non-experimental hardware tier (100% invariant to priority & usage_mode).
    if not verified_host and norm_chip:
        target_bw = resolve_chip_ceilings(norm_chip, ram_gb=ram_gb)[0]
        modality_groups: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("llm_vlm", ("llm", "vlm")),
            ("image", ("image",)),
            ("video", ("video",)),
        )
        anchor_hw_by_cat: dict[str, tuple[Any, ...]] = {}
        for gname, cats in modality_groups:
            best_hw_key: Optional[tuple[Any, ...]] = None
            for r, profs in per_model_candidates:
                if r.category not in cats:
                    continue
                for p in profs:
                    # Only consider profiles that pass mode-independent fidelity/speed baseline so an anchor
                    # tier is never a dead tier whose profiles all fail quality or speed floors.
                    probe_u = compute_profile_utility(
                        r.category,
                        r.meta,
                        p,
                        ram_gb=ram_gb,
                        usage_mode="dedicated",
                        priority="balanced",
                    )
                    if not probe_u.get("eligible_base_no_headroom"):
                        continue
                    hw_k = _reference_hardware_tier_key(
                        p,
                        norm_chip,
                        ram_gb,
                        target_bw,
                        free_disk_gb,
                        True,
                        gpu_cores=gpu_cores,
                        chassis=chassis,
                        mac_slug=mac_slug,
                    )
                    if best_hw_key is None or hw_k < best_hw_key:
                        best_hw_key = hw_k
            if best_hw_key is not None:
                hw_ident = best_hw_key[9:12]  # (p_chip, p_ram, p_gpu_cores)
                for c in cats:
                    anchor_hw_by_cat[c] = hw_ident
                if diagnostics is not None:
                    diagnostics["modality_anchors"][gname] = {
                        "chip_family": hw_ident[0],
                        "ram_gb": hw_ident[1],
                        "gpu_cores": hw_ident[2],
                    }

        anchored_models: list[tuple[ModelRecord, list[dict[str, Any]]]] = []
        for r, profs in per_model_candidates:
            anchor = anchor_hw_by_cat.get(r.category)
            if anchor is None:
                continue
            kept = [
                p for p in profs
                if (
                    normalize_chip_family(str(p.get("chip", ""))),
                    int(p.get("ram_gb") or 0),
                    int(_extract_profile_gpu_cores(p) or 0),
                )
                == anchor
            ]
            if kept:
                anchored_models.append((r, kept))
        per_model_candidates = anchored_models

    # Pre-compute single-model ranked order per model so rf/tp recalculation & alt_quality stay exact.
    tier_profs_by_slug: dict[str, list[dict[str, Any]]] = {}
    base_rf_tp_by_slug: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for r, profs in per_model_candidates:
        ordered = r.recommended_profiles(
            ram_gb=ram_gb,
            chip_family=norm_chip or None,
            include_experimental=False,
            macos_version=macos_version,
            free_disk_gb=free_disk_gb,
            priority=eff_priority,
            gpu_cores=gpu_cores,
            chassis=chassis,
            mac_slug=mac_slug,
            usage_mode=req_mode,
        )
        allowed_ids = {str(p.get("profile_id") or "") for p in profs}
        tier_profs = [p for p in ordered if str(p.get("profile_id") or "") in allowed_ids] or profs
        tier_profs_by_slug[r.slug] = tier_profs
        rf0 = compute_profile_roofline(r.category, r.meta, tier_profs[0])
        tp0 = compute_three_point_ruler(r.category, tier_profs[0], rf0, r.meta)
        base_rf_tp_by_slug[r.slug] = (rf0, tp0)

    def _to_card(
        slot: str,
        badge_en: str,
        badge_zh: str,
        reason_en: str,
        reason_zh: str,
        cand: dict[str, Any],
        *,
        legacy_ctx_fallback: bool = False,
        fallback_tier: Optional[str] = None,
    ) -> dict[str, Any]:
        rec: ModelRecord = cand["rec"]
        chosen_prof: dict[str, Any] = cand["prof"]
        util: dict[str, Any] = cand["util"]
        plan: dict[str, Any] = util["plan"]
        tier_profs = tier_profs_by_slug.get(rec.slug, [chosen_prof])

        # Recalculate rf & tp whenever chosen_prof != tier_profs[0]
        if tier_profs and chosen_prof.get("profile_id") == tier_profs[0].get("profile_id"):
            rf, tp = base_rf_tp_by_slug[rec.slug]
        else:
            rf = compute_profile_roofline(rec.category, rec.meta, chosen_prof)
            tp = compute_three_point_ruler(rec.category, chosen_prof, rf, rec.meta)

        m = chosen_prof.get("metrics") or {}
        hp = extract_headline_perf(rec.category, chosen_prof)
        hs = extract_headline_speedup(rec.category, chosen_prof)
        if rec.category in ("llm", "vlm"):
            tg = float(hp["value"] or 0.0)
            headline_metric = f"{tg:.1f} tok/s"
        else:
            gs = float(hp["value"] or 0.0)
            headline_metric = f"{gs:.2f}s" if gs < 100 else f"{gs:.1f}s"
        b_src = hs.get("stock_source") or str((chosen_prof.get("baseline") or {}).get("source") or "")
        b_label = tp.get("baseline_short_label") or extract_baseline_short_label(str(b_src))
        raw_sp = hs.get("vs_stock") if hs.get("vs_stock") is not None else (
            hs.get("primary") if hs.get("primary") is not None else tp.get("speedup")
        )
        speedup_val = round(float(raw_sp), 2) if raw_sp is not None else tp.get("speedup")
        ut = classify_usability_tier(rec.category, chosen_prof)
        reqs = get_profile_requirements(chosen_prof)
        disk_raw = chosen_prof.get("install_disk_gb", chosen_prof.get("disk_gb"))
        disk_th = disk_space_thresholds(
            disk_raw if isinstance(disk_raw, (int, float)) and not isinstance(disk_raw, bool) else None
        )
        tested_macos_raw = chosen_prof.get("tested_macos", chosen_prof.get("macos"))
        tested_macos = str(tested_macos_raw).strip() if tested_macos_raw not in (None, "") else None
        resolved_qq = _resolve_profile_qq_for_scoring(rec.meta, chosen_prof)
        ctx_info = compute_usable_context(chosen_prof, rec.meta, resolved_qq, ram_gb=ram_gb)

        fb_from_cop = bool(plan.get("fallback_from_copilot"))
        if req_mode == "copilot":
            ht_suffix = " --headroom-tier solo_desktop" if fb_from_cop else ""
            deploy_cmd = (
                f"m2m deploy {rec.slug} --usage-mode copilot --profile {chosen_prof['profile_id']}{ht_suffix} --cn"
            )
        else:
            deploy_cmd = f"m2m deploy {rec.slug} --usage-mode dedicated --profile {chosen_prof['profile_id']} --cn"

        card: dict[str, Any] = {
            "slot": slot,
            "badge_en": badge_en,
            "badge_zh": badge_zh,
            "reason_en": reason_en,
            "reason_zh": reason_zh,
            "slug": rec.slug,
            "name": rec.name,
            "category": rec.category,
            "aa_score": rec.meta.get("aa_score"),
            "profile_id": chosen_prof["profile_id"],
            "plan_id": public_plan_id(rec.slug, chosen_prof["profile_id"]),
            "chip": chosen_prof["chip"],
            "ram_gb": int(chosen_prof["ram_gb"]),
            "hardware_match": hardware_match(
                chosen_prof, norm_chip, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug
            ),
            "hardware_match_evidence": classify_hardware_match(
                chosen_prof, norm_chip, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug
            ),
            "disk_gb": disk_th["install_disk_gb"],
            "install_disk_gb": disk_th["install_disk_gb"],
            "min_free_disk_gib": disk_th["min_free_disk_gib"],
            "recommended_free_disk_gib": disk_th["recommended_free_disk_gib"],
            "engine": chosen_prof.get("engine", ""),
            "quantization": chosen_prof.get("quantization", ""),
            "bench_spec_version": hp["spec_version"],
            "spec_badge": hp["spec_badge"],
            "precision_tier": infer_precision_tier(chosen_prof),
            "role_tag": chosen_prof.get("role_tag") or "daily-best",
            "min_macos": reqs["min_macos"],
            "tested_macos": tested_macos,
            "min_chip": reqs["min_chip"],
            "requires_sudo": reqs["requires_sudo"],
            "usability_tier": ut["tier"],
            "usability_label_en": ut["label_en"],
            "usability_label_zh": ut["label_zh"],
            "headline_metric": headline_metric,
            "peak_wired_gb": m.get("peak_wired_gb") or m.get("peak_mlx_gb"),
            "speedup": speedup_val,
            "speedup_vs_stock": hs.get("vs_stock"),
            "speedup_vs_controlled": hs.get("vs_controlled"),
            "pure_opt_pct": hs.get("pure_opt_pct"),
            "baseline_short_label": b_label,
            "zero_sudo": not reqs["requires_sudo"],
            "deploy_cmd": deploy_cmd,
            # v3.0 required selection & headroom contract fields
            "requested_usage_mode": req_mode,
            "headroom_tier": plan["effective_headroom_tier"],
            "effective_ctx": plan["scored_effective_ctx"],
            "usable_ctx": plan["usable_ctx"],
            "copilot_usable_ctx": plan["copilot_usable_ctx"],
            "fallback_from_copilot": fb_from_cop,
            "legacy_ctx_fallback": bool(legacy_ctx_fallback),
            "fallback_tier": fallback_tier,
            "quality_ctx_source": ctx_info["quality_ctx_source"],
        }

        same_tier = [
            p for p in tier_profs
            if p["profile_id"] != chosen_prof["profile_id"]
            and int(p.get("ram_gb") or 0) == int(chosen_prof["ram_gb"])
            and normalize_chip_family(str(p.get("chip", ""))) == normalize_chip_family(str(chosen_prof["chip"]))
        ]
        hp_comp = next(
            (p for p in same_tier if p.get("role_tag") == "high-precision" and not get_profile_requirements(p)["requires_sudo"]),
            None,
        )
        if hp_comp and rec.category in ("llm", "vlm"):
            htg = float(extract_headline_perf(rec.category, hp_comp)["value"] or 0.0)
            card["alt_quality_profile_id"] = hp_comp["profile_id"]
            card["alt_quality_metric"] = f"{htg:.1f} tok/s"
        return card

    def _select_deadband_llm(pool: list[dict[str, Any]]) -> dict[str, Any]:
        u_max = max(float(x["util"]["utility_score"]) for x in pool)
        equiv = [x for x in pool if float(x["util"]["utility_score"]) >= 0.985 * u_max] if u_max > 0.0 else pool
        return min(
            equiv,
            key=lambda x: (
                x["util"]["kld_for_tiebreak"] if x["util"]["kld_for_tiebreak"] is not None else float("inf"),
                -(x["util"]["scored_effective_ctx"] or 0),
                -(x["util"]["net_user_app_gib"] if x["util"]["net_user_app_gib"] is not None else -999.0),
                -float(x["util"]["tg_eff"] or 0.0),
                x["rec"].slug,
                str(x["prof"].get("profile_id") or ""),
            ),
        )

    def _select_fastest_llm(pool: list[dict[str, Any]]) -> dict[str, Any]:
        return min(
            pool,
            key=lambda x: (
                -float(x["util"]["tg_eff"] or 0.0),
                -(x["util"]["scored_effective_ctx"] or 0),
                x["rec"].slug,
                str(x["prof"].get("profile_id") or ""),
            ),
        )

    picks: list[dict[str, Any]] = []

    # --- 1 & 2. LLM / VLM slots (shared 4-level pool ladder for both best_overall_llm and fastest_llm) ---
    llm_models = [(r, profs) for r, profs in per_model_candidates if r.category in ("llm", "vlm")]
    llm_active_pool: list[dict[str, Any]] = []
    llm_legacy_fb = False
    llm_fb_tier: Optional[str] = None

    if llm_models:
        if req_mode == "copilot":
            cop_32k: list[dict[str, Any]] = []
            solo_32k: list[dict[str, Any]] = []
            cop_16k: list[dict[str, Any]] = []
            solo_16k: list[dict[str, Any]] = []
            cop_4k: list[dict[str, Any]] = []
            solo_4k: list[dict[str, Any]] = []

            for r, profs in llm_models:
                for p in profs:
                    if get_profile_requirements(p)["requires_sudo"]:
                        continue
                    u_cop = compute_profile_utility(
                        r.category,
                        r.meta,
                        p,
                        ram_gb=ram_gb,
                        usage_mode="copilot",
                        priority=eff_priority,
                        target_headroom_tier=None,
                    )
                    c_cop = u_cop["scored_effective_ctx"]
                    if u_cop["eligible"] and isinstance(c_cop, int):
                        item = {"rec": r, "prof": p, "util": u_cop}
                        if c_cop >= 32768:
                            cop_32k.append(item)
                        elif c_cop >= 16384:
                            cop_16k.append(item)
                        elif c_cop >= 4096:
                            cop_4k.append(item)

                    u_solo = compute_profile_utility(
                        r.category,
                        r.meta,
                        p,
                        ram_gb=ram_gb,
                        usage_mode="copilot",
                        priority=eff_priority,
                        target_headroom_tier="solo_desktop",
                    )
                    c_solo = u_solo["scored_effective_ctx"]
                    if (
                        u_solo["eligible"]
                        and u_solo["effective_headroom_tier"] == "solo_desktop"
                        and isinstance(c_solo, int)
                    ):
                        item_s = {"rec": r, "prof": p, "util": u_solo}
                        if c_solo >= 32768:
                            solo_32k.append(item_s)
                        elif c_solo >= 16384:
                            solo_16k.append(item_s)
                        elif c_solo >= 4096:
                            solo_4k.append(item_s)

            ladder = (
                (cop_32k, False, None),
                (solo_32k, False, "solo_desktop_32k"),
                (cop_16k, True, "copilot_16k"),
                (solo_16k, True, "solo_desktop_16k"),
                (cop_4k, True, "legacy_4k_copilot"),
                (solo_4k, True, "legacy_4k_solo_desktop"),
            )
            for cand_pool, is_leg, fb_tag in ladder:
                if cand_pool:
                    llm_active_pool = cand_pool
                    llm_legacy_fb = is_leg
                    llm_fb_tier = fb_tag
                    break
        else:
            ded_32k: list[dict[str, Any]] = []
            ded_16k: list[dict[str, Any]] = []
            ded_4k: list[dict[str, Any]] = []
            for r, profs in llm_models:
                for p in profs:
                    u_ded = compute_profile_utility(
                        r.category,
                        r.meta,
                        p,
                        ram_gb=ram_gb,
                        usage_mode="dedicated",
                        priority=eff_priority,
                    )
                    c_ded = u_ded["scored_effective_ctx"]
                    if u_ded["eligible"] and isinstance(c_ded, int):
                        item_d = {"rec": r, "prof": p, "util": u_ded}
                        if c_ded >= 32768:
                            ded_32k.append(item_d)
                        elif c_ded >= 16384:
                            ded_16k.append(item_d)
                        elif c_ded >= 4096:
                            ded_4k.append(item_d)
            for cand_pool, is_leg, fb_tag in (
                (ded_32k, False, None),
                (ded_16k, True, "dedicated_16k"),
                (ded_4k, True, "legacy_4k_dedicated"),
            ):
                if cand_pool:
                    llm_active_pool = cand_pool
                    llm_legacy_fb = is_leg
                    llm_fb_tier = fb_tag
                    break

    best_overall: Optional[dict[str, Any]] = None
    if llm_active_pool:
        best_overall = _select_deadband_llm(llm_active_pool)
        picks.append(
            _to_card(
                slot="best_overall_llm",
                badge_en="Best Overall LLM",
                badge_zh="综合最强主力 LLM",
                reason_en="Top utility & intelligence among verified zero-swap models for this Mac",
                reason_zh="本机零换页实测中综合效用与智力最高，日常问答与编程首选",
                cand=best_overall,
                legacy_ctx_fallback=llm_legacy_fb,
                fallback_tier=llm_fb_tier,
            )
        )
        fastest = _select_fastest_llm(llm_active_pool)
        if fastest["rec"].slug != best_overall["rec"].slug:
            picks.append(
                _to_card(
                    slot="fastest_llm",
                    badge_en="Fastest Instant-Reply LLM",
                    badge_zh="极致流速秒回 LLM",
                    reason_en="Highest verified token generation speed for instant responses & batch workloads",
                    reason_zh="本机实测生成速度最快，适合极速秒回与多并发场景",
                    cand=fastest,
                    legacy_ctx_fallback=llm_legacy_fb,
                    fallback_tier=llm_fb_tier,
                )
            )
    elif diagnostics is not None and (cat_filter is None or cat_filter in ("llm", "vlm")):
        diagnostics["empty_slots"]["best_overall_llm"] = "no_eligible_llm_profiles_for_host_and_mode"

    # --- 3. Fastest Local Image Generation ---
    img_models = [(r, profs) for r, profs in per_model_candidates if r.category == "image"]
    if img_models:
        img_pool: list[dict[str, Any]] = []
        img_fb_tier: Optional[str] = None
        if req_mode == "copilot":
            cop_imgs: list[dict[str, Any]] = []
            solo_imgs: list[dict[str, Any]] = []
            for r, profs in img_models:
                for p in profs:
                    if get_profile_requirements(p)["requires_sudo"]:
                        continue
                    u_c = compute_profile_utility(r.category, r.meta, p, ram_gb=ram_gb, usage_mode="copilot", priority=eff_priority)
                    if u_c["eligible"]:
                        cop_imgs.append({"rec": r, "prof": p, "util": u_c})
                    u_s = compute_profile_utility(
                        r.category, r.meta, p, ram_gb=ram_gb, usage_mode="copilot", priority=eff_priority, target_headroom_tier="solo_desktop"
                    )
                    if u_s["eligible"] and u_s["effective_headroom_tier"] == "solo_desktop":
                        solo_imgs.append({"rec": r, "prof": p, "util": u_s})
            if cop_imgs:
                img_pool = cop_imgs
            elif solo_imgs:
                img_pool = solo_imgs
                img_fb_tier = "solo_desktop"
        else:
            for r, profs in img_models:
                for p in profs:
                    u_d = compute_profile_utility(r.category, r.meta, p, ram_gb=ram_gb, usage_mode="dedicated", priority=eff_priority)
                    if u_d["eligible"]:
                        img_pool.append({"rec": r, "prof": p, "util": u_d})

        if img_pool:
            fastest_img = min(
                img_pool,
                key=lambda x: (
                    float(x["util"]["gen_s"]) if x["util"]["gen_s"] is not None else 999999.0,
                    -float(x["util"]["utility_score"]),
                    x["rec"].slug,
                    str(x["prof"].get("profile_id") or ""),
                ),
            )
            picks.append(
                _to_card(
                    slot="fastest_image",
                    badge_en="Fastest Local Image",
                    badge_zh="本机最快本地生图",
                    reason_en="Fastest bare-metal 1024x1024 generation with zero swap",
                    reason_zh="本机最快 1024×1024 零换页出图，显存占用极低",
                    cand=fastest_img,
                    legacy_ctx_fallback=False,
                    fallback_tier=img_fb_tier,
                )
            )
        elif diagnostics is not None:
            diagnostics["empty_slots"]["fastest_image"] = "no_eligible_image_profiles_for_host_and_mode"
    elif diagnostics is not None and (cat_filter is None or cat_filter == "image"):
        diagnostics["empty_slots"]["fastest_image"] = "no_verified_image_profiles_for_host"

    # --- 4. Runnable Local Video Generation ---
    vid_models = [(r, profs) for r, profs in per_model_candidates if r.category == "video"]
    if vid_models:
        vid_pool: list[dict[str, Any]] = []
        vid_fb_tier: Optional[str] = None
        if req_mode == "copilot":
            cop_vids: list[dict[str, Any]] = []
            solo_vids: list[dict[str, Any]] = []
            for r, profs in vid_models:
                for p in profs:
                    if get_profile_requirements(p)["requires_sudo"]:
                        continue
                    u_c = compute_profile_utility(r.category, r.meta, p, ram_gb=ram_gb, usage_mode="copilot", priority=eff_priority)
                    if u_c["eligible"]:
                        cop_vids.append({"rec": r, "prof": p, "util": u_c})
                    u_s = compute_profile_utility(
                        r.category, r.meta, p, ram_gb=ram_gb, usage_mode="copilot", priority=eff_priority, target_headroom_tier="solo_desktop"
                    )
                    if u_s["eligible"] and u_s["effective_headroom_tier"] == "solo_desktop":
                        solo_vids.append({"rec": r, "prof": p, "util": u_s})
            if cop_vids:
                vid_pool = cop_vids
            elif solo_vids:
                vid_pool = solo_vids
                vid_fb_tier = "solo_desktop"
        else:
            for r, profs in vid_models:
                for p in profs:
                    u_d = compute_profile_utility(r.category, r.meta, p, ram_gb=ram_gb, usage_mode="dedicated", priority=eff_priority)
                    if u_d["eligible"]:
                        vid_pool.append({"rec": r, "prof": p, "util": u_d})

        if vid_pool:
            fastest_vid = min(
                vid_pool,
                key=lambda x: (
                    float(x["util"]["gen_s"]) if x["util"]["gen_s"] is not None else 999999.0,
                    -float(x["util"]["utility_score"]),
                    x["rec"].slug,
                    str(x["prof"].get("profile_id") or ""),
                ),
            )
            gs = float(extract_headline_perf("video", fastest_vid["prof"])["value"] or 0.0)
            mins = round(gs / 60.0, 1)
            note_en = (
                f"Zero-swap 480p local video (~{mins} min/clip on this tier)"
                if gs >= 300
                else "Fast bare-metal local video generation"
            )
            note_zh = (
                f"零换页本地生成 480p 视频（该档位约 {mins} 分钟/条，适合离线尝鲜）"
                if gs >= 300
                else "裸金属加速本地视频生成"
            )
            picks.append(
                _to_card(
                    slot="runnable_video",
                    badge_en="Local Video",
                    badge_zh="可玩本地视频",
                    reason_en=note_en,
                    reason_zh=note_zh,
                    cand=fastest_vid,
                    legacy_ctx_fallback=False,
                    fallback_tier=vid_fb_tier,
                )
            )
        elif diagnostics is not None:
            diagnostics["empty_slots"]["runnable_video"] = "no_eligible_video_profiles_for_host_and_mode"
    elif diagnostics is not None and (cat_filter is None or cat_filter == "video"):
        diagnostics["empty_slots"]["runnable_video"] = "no_verified_video_profiles_for_host"

    return picks


PUBLIC_CATALOG_PROFILE_FIELDS: tuple[str, ...] = (
    "profile_id", "chip", "ram_gb", "min_ram_gb", "disk_gb", "install_disk_gb", "metrics", "mode",
    "recommended", "tier_recommended", "role_tag", "baseline", "baselines", "verified_date",
    "verified_by", "contributor", "min_macos", "tested_macos", "min_chip", "requires_sudo",
    "bench_spec_version", "evidence_tier", "status", "superseded_by", "gpu_cores",
    "chassis", "mac_slug", "hw_model", "machine_id",
    "precision_tier", "max_zero_swap_ctx", "timing_mode",
)


def load_machine_ledgers(root: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """Load all `machines/*.yaml` ledgers keyed by `machine_id` (empty dict if directory absent)."""
    repo = find_repo_root(root)
    machines_dir = repo / "machines"
    if not machines_dir.is_dir():
        return {}
    ledgers: dict[str, dict[str, Any]] = {}
    for mf in sorted(machines_dir.glob("*.yaml")):
        doc = load_yaml_safe(mf.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            mid = str(doc.get("machine_id") or mf.stem).strip()
            if mid:
                ledgers[mid] = doc
    return ledgers


def _index_machine_ledgers(
    ledgers: dict[str, dict[str, Any]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, int, Optional[int]], dict[str, Any]]]:
    by_slug_pid: dict[tuple[str, str], dict[str, Any]] = {}
    hw_buckets: dict[tuple[str, int, Optional[int]], list[dict[str, Any]]] = {}
    for ledger in ledgers.values():
        chip_fam = normalize_chip_family(str(ledger.get("chip") or ""))
        ram_val = int(ledger.get("ram_gb") or 0)
        gc_raw = ledger.get("gpu_cores")
        gc_val = int(gc_raw) if isinstance(gc_raw, int) and not isinstance(gc_raw, bool) and gc_raw > 0 else None
        if chip_fam and ram_val:
            hw_buckets.setdefault((chip_fam, ram_val, gc_val), []).append(ledger)
            if gc_val is not None:
                hw_buckets.setdefault((chip_fam, ram_val, None), []).append(ledger)

        models_blk = ledger.get("models")
        if not isinstance(models_blk, dict):
            continue
        if "admitted" in models_blk and isinstance(models_blk["admitted"], dict):
            for mslug, detail in models_blk["admitted"].items():
                profs = detail.get("profiles") if isinstance(detail, dict) else (detail if isinstance(detail, list) else [])
                for pid in profs or []:
                    if isinstance(pid, str) and pid.strip():
                        by_slug_pid[(str(mslug), pid.strip())] = ledger
        else:
            for mslug, entry in models_blk.items():
                if isinstance(entry, dict) and (entry.get("state") or entry.get("status")) == "admitted":
                    for pid in entry.get("profiles") or []:
                        if isinstance(pid, str) and pid.strip():
                            by_slug_pid[(str(mslug), pid.strip())] = ledger

    unique_by_hw: dict[tuple[str, int, Optional[int]], dict[str, Any]] = {
        k: vals[0] for k, vals in hw_buckets.items() if len(vals) == 1
    }
    return by_slug_pid, unique_by_hw


def _attach_machine_and_os_metadata(
    slug: str,
    profile: dict[str, Any],
    by_slug_pid: dict[tuple[str, str], dict[str, Any]],
    unique_by_hw: dict[tuple[str, int, Optional[int]], dict[str, Any]],
) -> None:
    if profile.get("macos") not in (None, ""):
        profile.setdefault("tested_macos", str(profile["macos"]).strip())

    pid = str(profile.get("profile_id") or "").strip()
    ledger = by_slug_pid.get((slug, pid))
    if ledger is None:
        chip_fam = normalize_chip_family(str(profile.get("chip") or ""))
        ram_val = int(profile.get("ram_gb") or 0)
        gc_val = _extract_profile_gpu_cores(profile)
        ledger = unique_by_hw.get((chip_fam, ram_val, gc_val))
        if ledger is None and gc_val is not None:
            ledger = unique_by_hw.get((chip_fam, ram_val, None))
    if not isinstance(ledger, dict):
        return
    if ledger.get("machine_id"):
        profile.setdefault("machine_id", str(ledger["machine_id"]))
    if ledger.get("chassis"):
        profile.setdefault("chassis", str(ledger["chassis"]))
    if ledger.get("mac_slug"):
        profile.setdefault("mac_slug", str(ledger["mac_slug"]))
    if ledger.get("hw_model"):
        profile.setdefault("hw_model", str(ledger["hw_model"]))
    if profile.get("gpu_cores") is None and isinstance(ledger.get("gpu_cores"), int) and not isinstance(ledger.get("gpu_cores"), bool):
        profile["gpu_cores"] = int(ledger["gpu_cores"])


PRIVATE_CATALOG_KEYS: frozenset[str] = frozenset(
    {"recipe", "flags", "notes", "launch_cmd", "engine", "quantization"}
)

_PUBLIC_CATALOG_QQ_VARIANT_KEYS: tuple[str, ...] = (
    "passed",
    "quality_eval_version",
    "eval_mode",
    "ref_kind",
    "precision_tier",
    "fine_tune_derivative",
    "kld_cross_base",
    "fidelity_grade",
    "recovery_pct",
    "recovery_ci95_pct",
    "paired_delta_ci95_pct",
    "min_dim_recovery_pct",
    "lcb_pass_pct",
    "bfcl_pass_pct",
    "reason_pass_pct",
    "ifeval_pass_pct",
    "lcb_recovery_pct",
    "bfcl_recovery_pct",
    "reason_recovery_pct",
    "ifeval_recovery_pct",
    "abs_score_pct",
    "kld_4domain",
    "kld_wiki",
    "kld",
    "kld_code",
    "top1_agreement_pct",
    "non_thinking_truncation_rate_pct",
    "ppl_delta_pct",
    "retention_pct",
    "humaneval_pass_pct",
    "gsm8k_pass_pct",
    "humaneval_retention_pct",
    "gsm8k_retention_pct",
    "ssim",
    "lpips",
    "vmaf",
)

_PUBLIC_CATALOG_QQ_MODIFIER_KEYS: tuple[str, ...] = (
    "passed",
    "logit_kld_delta",
    "ssim",
    "lpips",
    "is_uniform_4bit_kv",
    "verified_max_ctx",
    "policy_max_ctx",
    "ifeval_16k_delta_pp",
)


def _project_catalog_resolved_quality(
    resolved_qq: dict[str, Any] | None,
    profile: dict[str, Any],
) -> dict[str, Any] | None:
    """Whitelist-project resolved quant quality for Wheel `catalog.json` with zero private keys."""
    out: dict[str, Any] = {}
    proj_mods: list[dict[str, Any]] = []

    if isinstance(resolved_qq, dict):
        var_src = resolved_qq.get("variant")
        if isinstance(var_src, dict):
            proj_var: dict[str, Any] = {
                "_pre_resolved": True,
                "match_source": "pre_resolved_catalog",
            }
            for k in _PUBLIC_CATALOG_QQ_VARIANT_KEYS:
                if k in var_src and var_src[k] is not None:
                    proj_var[k] = var_src[k]
            out["variant"] = proj_var

        raw_mods = resolved_qq.get("runtime_modifiers")
        if isinstance(raw_mods, list):
            for mod in raw_mods:
                if not isinstance(mod, dict):
                    continue
                pm: dict[str, Any] = {}
                for k in _PUBLIC_CATALOG_QQ_MODIFIER_KEYS:
                    if k in mod and mod[k] is not None:
                        pm[k] = mod[k]
                if "logit_kld_delta" not in pm and "kld_delta" in mod and mod["kld_delta"] is not None:
                    pm["logit_kld_delta"] = mod["kld_delta"]
                if pm:
                    proj_mods.append(pm)

    if _is_uniform_4bit_kv_recipe(profile):
        has_kv_cap = any(
            (m.get("verified_max_ctx") is not None)
            or (m.get("policy_max_ctx") is not None)
            or (
                isinstance(m.get("ifeval_16k_delta_pp"), (int, float))
                and not isinstance(m.get("ifeval_16k_delta_pp"), bool)
                and float(m["ifeval_16k_delta_pp"]) <= -8.0
            )
            or (m.get("is_uniform_4bit_kv") is True)
            for m in proj_mods
        )
        if not has_kv_cap:
            if proj_mods:
                proj_mods[0]["is_uniform_4bit_kv"] = True
            else:
                proj_mods.append({"passed": True, "is_uniform_4bit_kv": True})

    if proj_mods:
        out["runtime_modifiers"] = proj_mods

    return out or None


def _assert_no_private_catalog_keys(obj: Any, *, context: str = "") -> None:
    """Recursively assert that no dict anywhere in a public catalog profile entry leaks PRIVATE_CATALOG_KEYS."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in PRIVATE_CATALOG_KEYS:
                raise AssertionError(f"Private key '{k}' leaked into public catalog entry ({context})")
            _assert_no_private_catalog_keys(v, context=f"{context}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_private_catalog_keys(item, context=f"{context}[{idx}]")


def build_public_catalog(repo: Optional[Path] = None) -> list[dict[str, Any]]:
    """Build the stripped public index embedded into wheel/uvx builds (no private recipes or flags)."""
    records = load_registry(find_repo_root(repo), include_superseded=False)
    out: list[dict[str, Any]] = []
    for rec in records:
        profiles: list[dict[str, Any]] = []
        for p in rec.profiles:
            reqs = infer_profile_requirements(None, p)
            resolved_qq = (
                p.get("_quant_quality")
                if isinstance(p.get("_quant_quality"), dict)
                else resolve_profile_quant_quality(rec.meta, p)
            )
            proj_qq = _project_catalog_resolved_quality(resolved_qq, p)
            eff_ram = int(p.get("ram_gb") or 0) or None
            ctx_info = compute_usable_context(p, rec.meta, resolved_qq, ram_gb=eff_ram)
            hr_info = classify_multitask_headroom(p, eff_ram, rec.category, target_ctx=ctx_info["usable_ctx"])
            ws_whole = resolve_effective_working_set_gib(p, eff_ram)
            sw_state = classify_swap_state(p)["state"]
            eff_thinking = is_thinking_default_model(rec.meta, p, resolved_qq)

            entry: dict[str, Any] = {k: p[k] for k in PUBLIC_CATALOG_PROFILE_FIELDS if k in p}
            entry.setdefault("min_macos", reqs["min_macos"])
            entry.setdefault("min_chip", reqs["min_chip"])
            entry.setdefault("requires_sudo", reqs["requires_sudo"])
            entry.setdefault("precision_tier", infer_precision_tier(p))
            entry["_catalog_qq_resolved"] = True
            entry["public_resolved_quality"] = proj_qq
            entry["effective_thinking"] = bool(eff_thinking)
            entry["swap_state"] = sw_state
            entry["recipe_ctx_cap"] = ctx_info["recipe_ctx_cap"]
            if ws_whole is not None:
                entry["effective_working_set_gib"] = ws_whole
            entry["usable_ctx"] = ctx_info["usable_ctx"]
            entry["copilot_usable_ctx"] = ctx_info["copilot_usable_ctx"]
            entry["quality_ctx_cap"] = ctx_info["quality_ctx_cap"]
            entry["quality_ctx_source"] = ctx_info["quality_ctx_source"]
            entry["recommended_max_input_tokens"] = ctx_info["recommended_max_input_tokens"]
            entry["ctx_tier"] = ctx_info["ctx_tier"]
            entry["headroom_tier"] = hr_info["headroom_tier"]

            _assert_no_private_catalog_keys(entry, context=f"{rec.slug}/{p.get('profile_id')}")
            profiles.append(entry)
        out.append({
            "slug": rec.slug,
            "category": rec.category,
            "meta": rec.meta,
            "profiles": profiles,
        })
    return out


def load_registry(root: Optional[Path] = None, *, include_superseded: bool = False) -> list[ModelRecord]:
    catalog = Path(__file__).with_name("catalog.json")
    if root is None and catalog.is_file():
        out_records: list[ModelRecord] = []
        for rec in json.loads(catalog.read_text(encoding="utf-8")):
            meta_obj = rec.get("meta") or {}
            profs = [
                p for p in (rec.get("profiles") or [])
                if include_superseded or not _is_superseded(p)
            ]
            for p in profs:
                if p.get("_catalog_qq_resolved") is True:
                    if isinstance(p.get("public_resolved_quality"), dict):
                        p["_quant_quality"] = p["public_resolved_quality"]
                else:
                    _attach_quant_quality(meta_obj, p)
            out_records.append(
                ModelRecord(
                    slug=rec["slug"],
                    category=rec["category"],
                    path=catalog.parent / rec["category"] / rec["slug"],
                    meta=meta_obj,
                    profiles=profs,
                )
            )
        return out_records
    repo = find_repo_root(root)
    ledgers = load_machine_ledgers(repo)
    by_slug_pid, unique_by_hw = _index_machine_ledgers(ledgers)
    models_dir = repo / "models"
    records: list[ModelRecord] = []
    for cat in ("llm", "vlm", "image", "video"):
        cdir = models_dir / cat
        if not cdir.is_dir():
            continue
        for mdir in sorted(p for p in cdir.iterdir() if p.is_dir()):
            meta_file = mdir / "meta.yaml"
            if not meta_file.is_file():
                continue
            meta = load_yaml_safe(meta_file.read_text(encoding="utf-8"))
            profiles: list[dict[str, Any]] = []
            pdir = mdir / "profiles"
            if pdir.is_dir():
                for pf in sorted(pdir.glob("*.yaml")):
                    p = load_yaml_safe(pf.read_text(encoding="utf-8"))
                    if not isinstance(p, dict):
                        continue
                    if not include_superseded and _is_superseded(p):
                        continue
                    p["_file"] = str(pf.relative_to(repo))
                    if (space := install_disk_gb(mdir.name, p)) is not None:
                        p["install_disk_gb"] = space
                    _attach_machine_and_os_metadata(mdir.name, p, by_slug_pid, unique_by_hw)
                    _attach_quant_quality(meta, p)
                    profiles.append(p)
            records.append(ModelRecord(slug=mdir.name, category=cat, path=mdir, meta=meta, profiles=profiles))
    return records


def validate_repository(root: Optional[Path] = None) -> tuple[list[ModelRecord], list[str]]:
    """Validate EVERY model, profile (active + superseded), M2M-OCP gate, and machine ledger on disk."""
    repo = find_repo_root(root)
    ledgers = load_machine_ledgers(repo)
    by_slug_pid, unique_by_hw = _index_machine_ledgers(ledgers)
    models_dir = repo / "models"
    errors: list[str] = []
    records: list[ModelRecord] = []
    seen_slugs: set[str] = set()

    def _run_validate_profile(
        prof_obj: Any,
        cat_name: str,
        pf_path: Path,
        meta_obj: dict[str, Any] | None,
        rqq: dict[str, Any] | None,
    ) -> list[str]:
        try:
            return validate_profile(prof_obj, cat_name, pf_path, meta=meta_obj, resolved_qq=rqq)
        except TypeError:
            return validate_profile(prof_obj, cat_name, pf_path)

    def _run_validate_ocp_gates(
        prof_obj: dict[str, Any],
        cat_name: str,
        pf_path: Path,
        *,
        peer_profiles: list[dict[str, Any]],
        roofline_info: dict[str, Any],
        enforce_on_v1: bool,
        meta_obj: dict[str, Any] | None,
        rqq: dict[str, Any] | None,
    ) -> list[str]:
        try:
            return validate_ocp_gates(
                prof_obj,
                cat_name,
                pf_path,
                peer_profiles=peer_profiles,
                roofline_info=roofline_info,
                enforce_on_v1=enforce_on_v1,
                meta=meta_obj,
                resolved_qq=rqq,
            )
        except TypeError:
            return validate_ocp_gates(
                prof_obj,
                cat_name,
                pf_path,
                peer_profiles=peer_profiles,
                roofline_info=roofline_info,
                enforce_on_v1=enforce_on_v1,
            )

    for cat_dir in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        if cat_dir.name not in VALID_CATEGORIES:
            errors.append(f"{cat_dir}: unexpected category folder '{cat_dir.name}'")
            continue
        for mdir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
            meta_file = mdir / "meta.yaml"
            readme_file = mdir / "README.md"
            if not meta_file.is_file():
                errors.append(f"{mdir}: missing meta.yaml")
                continue
            if not readme_file.is_file():
                errors.append(f"{mdir}: missing README.md")
            meta = load_yaml_safe(meta_file.read_text(encoding="utf-8"))
            errors.extend(validate_meta(meta, meta_file))
            meta_dict = meta if isinstance(meta, dict) else {}
            slug = str(meta_dict.get("slug", mdir.name)) if meta_dict else mdir.name
            if slug in seen_slugs:
                errors.append(f"{meta_file}: duplicate model slug '{slug}'")
            seen_slugs.add(slug)

            pdir = mdir / "profiles"
            pfiles = sorted(pdir.glob("*.yaml")) if pdir.is_dir() else []
            if not pfiles:
                errors.append(f"{mdir}: must contain at least one profile under profiles/*.yaml")

            # Load ALL YAML files (equivalent to include_superseded=True) so superseded files are validated too.
            # Attach resolved quant quality BEFORE calling validate_profile so v3.0 fidelity & KV gates run accurately.
            all_profile_entries: list[tuple[Path, dict[str, Any]]] = []
            for pf in pfiles:
                prof = load_yaml_safe(pf.read_text(encoding="utf-8"))
                if not isinstance(prof, dict):
                    errors.extend(_run_validate_profile(prof, cat_dir.name, pf, meta_dict or None, None))
                    continue
                resolved_qq: dict[str, Any] | None = None
                if isinstance(meta, dict):
                    _attach_quant_quality(meta, prof)
                    raw_qq = prof.get("_quant_quality")
                    resolved_qq = raw_qq if isinstance(raw_qq, dict) else None
                errors.extend(_run_validate_profile(prof, cat_dir.name, pf, meta_dict or None, resolved_qq))
                prof["_file"] = str(pf.relative_to(repo))
                if (space := install_disk_gb(mdir.name, prof)) is not None:
                    prof["install_disk_gb"] = space
                _attach_machine_and_os_metadata(mdir.name, prof, by_slug_pid, unique_by_hw)
                if isinstance(meta, dict):
                    qq_ref = prof.get("quant_quality_ref")
                    if qq_ref not in (None, "") and isinstance(meta.get("quant_quality"), dict):
                        if "_quant_quality" not in prof:
                            errors.append(
                                f"{pf}: quant_quality_ref '{qq_ref}' does not match any variant or runtime_modifier in {meta_file}"
                            )
                all_profile_entries.append((pf, prof))

            by_pid: dict[str, dict[str, Any]] = {}
            for pf, prof in all_profile_entries:
                pid = str(prof.get("profile_id") or "").strip()
                if pid:
                    if pid in by_pid:
                        errors.append(f"{pf}: duplicate profile_id '{pid}' in model '{slug}'")
                    by_pid[pid] = prof

            # Verify superseded_by target existence & cycle freedom within the same model
            for pf, prof in all_profile_entries:
                if not _is_superseded(prof):
                    continue
                pid = str(prof.get("profile_id") or "").strip()
                raw_target = prof.get("superseded_by")
                target = str(raw_target).strip() if isinstance(raw_target, str) else ""
                if not target:
                    if not any(str(pf) in e and "superseded_by" in e for e in errors):
                        errors.append(f"{pf}: status='superseded' requires a non-empty superseded_by profile_id")
                    continue
                if target == pid:
                    errors.append(f"{pf}: superseded_by '{target}' cannot reference itself")
                elif target not in by_pid:
                    errors.append(
                        f"{pf}: superseded_by '{target}' does not match any existing profile_id in model '{slug}'"
                    )
                else:
                    visited = {pid}
                    cur = target
                    while cur and cur in by_pid and _is_superseded(by_pid[cur]):
                        if cur in visited:
                            errors.append(
                                f"{pf}: superseded_by cycle detected in model '{slug}' involving '{pid}' -> '{target}'"
                            )
                            break
                        visited.add(cur)
                        nxt = by_pid[cur].get("superseded_by")
                        cur = str(nxt).strip() if isinstance(nxt, str) else ""

            active_entries = [(pf, p) for pf, p in all_profile_entries if not _is_superseded(p)]
            if pfiles and all_profile_entries and not active_entries:
                errors.append(f"{mdir}: must contain at least one active (non-superseded) profile")

            active_profiles = [p for _, p in active_entries]

            # Hard error if > 1 active profile marks `tier_recommended: true` on the same (model, machine)
            tier_rec_by_machine: dict[tuple[Any, ...], list[str]] = {}
            for _, prof in active_entries:
                if prof.get("tier_recommended") is not True:
                    continue
                mid = str(prof.get("machine_id") or "").strip()
                if mid:
                    mkey: tuple[Any, ...] = ("machine_id", mid)
                else:
                    mkey = (
                        "hw",
                        normalize_chip_family(str(prof.get("chip") or "")),
                        int(prof.get("ram_gb") or 0),
                        _extract_profile_gpu_cores(prof),
                        str(prof.get("mac_slug") or "").strip().lower() or None,
                    )
                tier_rec_by_machine.setdefault(mkey, []).append(str(prof.get("profile_id") or ""))
            for mkey, pids in tier_rec_by_machine.items():
                if len(pids) > 1:
                    errors.append(
                        f"{mdir}: multiple active profiles marked tier_recommended=true for machine {mkey}: "
                        f"{pids} (at most 1 active tier_recommended=true is allowed per (model, machine))"
                    )

            # Enforce D-20261211-02 & v2.2 §2.1 on active profiles: meta.yaml min_ram_gb cannot rely solely
            # on experimental or State-2 scoped-swap profiles.
            min_ram_val = meta.get("min_ram_gb") if isinstance(meta, dict) else None
            if isinstance(min_ram_val, int):
                at_or_below = [p for p in active_profiles if int(p.get("ram_gb") or 0) <= min_ram_val]
                if at_or_below and not any(
                    classify_usability_tier(cat_dir.name, p)["is_recommendable"]
                    and classify_swap_state(p)["state"] != "scoped_experimental_swap"
                    for p in at_or_below
                ):
                    errors.append(
                        f"{meta_file}: min_ram_gb={min_ram_val} cannot rely solely on experimental profiles "
                        f"({[p.get('profile_id') for p in at_or_below]}); raise min_ram_gb to a tier with a smooth/usable profile"
                    )

            # Enforce M2M-OCP Gate 3 (<60% bottleneck_audit) & Gate 4 (daily-best rationality) across active profiles
            for pf, prof in active_entries:
                rf_info = compute_profile_roofline(cat_dir.name, meta_dict, prof)
                raw_qq = prof.get("_quant_quality")
                resolved_qq = raw_qq if isinstance(raw_qq, dict) else None
                errors.extend(
                    _run_validate_ocp_gates(
                        prof,
                        cat_dir.name,
                        pf,
                        peer_profiles=active_profiles,
                        roofline_info=rf_info,
                        enforce_on_v1=False,
                        meta_obj=meta_dict or None,
                        rqq=resolved_qq,
                    )
                )

            all_profiles = [p for _, p in all_profile_entries]
            records.append(ModelRecord(slug=slug, category=cat_dir.name, path=mdir, meta=meta_dict, profiles=all_profiles))

    # Validate machine full-slam certification ledgers (`machines/<chip>-<ram>g.yaml`) when present
    machines_dir = repo / "machines"
    if machines_dir.is_dir():
        for mf in sorted(machines_dir.glob("*.yaml")):
            ledger = load_yaml_safe(mf.read_text(encoding="utf-8"))
            errors.extend(validate_machine_ledger(ledger, mf, known_model_slugs=seen_slugs))

    return records, errors
