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
    classify_swap_state,
    classify_usability_tier,
    extract_headline_perf,
    extract_headline_speedup,
    infer_precision_tier,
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
    # Default "balanced"
    if is_rec or role == "daily-best":
        return 0
    if role == "compat":
        return 2
    return 1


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
    ) -> list[dict[str, Any]]:
        """Return hardware- and OS-safe profiles ranked best-first for `(ram_gb, chip_family, macos_version, priority)`.

        Three-level matching:
          - Level 1: Exact `(chip_family, ram_gb)` bare-metal match (`tier_recommended` / `recommended` or `priority` first).
          - Level 2: Verified at `<= ram_gb` (closest RAM & bandwidth), preferring `tier_recommended`.
          - Level 3: OOM-safe cross-tier fallback (`min_ram_gb <= ram_gb` and `peak_wired_gb <= ram_gb * 0.92`).
        """
        norm_chip = normalize_chip_family(chip_family or "")
        eff_priority = priority if priority in ("balanced", "quality", "speed", "long-context") else "balanced"

        pool = [p for p in self.profiles if not _is_superseded(p)]
        if not include_experimental:
            exact = [p for p in pool if hardware_match(p, norm_chip, ram_gb) == "same_tier"]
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

        target_bw = resolve_chip_ceilings(norm_chip, ram_gb=ram_gb)[0] if norm_chip else None

        def _sort_key(p: dict[str, Any]) -> tuple[Any, ...]:
            p_chip = normalize_chip_family(str(p.get("chip", "")))
            p_ram = int(p.get("ram_gb") or 0)
            is_tier_rec = bool(p.get("tier_recommended") or p.get("recommended"))
            is_usable = classify_usability_tier(self.category, p)["is_recommendable"]
            perf = _primary_perf_score(self.category, p)
            prio_rank = _priority_role_rank(eff_priority, p)
            req_sudo = get_profile_requirements(p)["requires_sudo"]

            exact_chip_ram = (
                0 if (norm_chip and p_chip == norm_chip and (ram_gb is None or p_ram == ram_gb)) else 1
            )
            exact_chip = 0 if (norm_chip and p_chip == norm_chip) else 1

            if ram_gb is not None:
                verified_fit = 0 if p_ram <= ram_gb else 1
                ram_dist = abs(ram_gb - p_ram)
            else:
                verified_fit = 0
                ram_dist = 0

            p_bw = resolve_chip_ceilings(str(p.get("chip", "")), ram_gb=p_ram)[0]
            if target_bw is not None:
                bw_metric = abs(p_bw - target_bw)
            else:
                bw_metric = -p_bw

            # Disk fit tie-breaker: prefer profiles that fit available disk when free_disk_gb is given
            disk_need = p.get("install_disk_gb", p.get("disk_gb"))
            min_free = disk_space_thresholds(
                disk_need if isinstance(disk_need, (int, float)) and not isinstance(disk_need, bool) else None
            )["min_free_disk_gib"]
            disk_fit = int(free_disk_gb is not None and min_free is not None and float(free_disk_gb) < min_free)

            if eff_priority == "speed":
                return (
                    disk_fit,
                    exact_chip_ram,
                    0 if is_usable else 1,
                    verified_fit,
                    ram_dist,
                    exact_chip,
                    1 if (req_sudo and (ram_gb or 0) <= 24) else 0,
                    -perf,
                    prio_rank,
                    bw_metric,
                )
            if eff_priority in ("quality", "long-context"):
                return (
                    disk_fit,
                    exact_chip_ram,
                    0 if is_usable else 1,
                    verified_fit,
                    ram_dist,
                    exact_chip,
                    1 if (req_sudo and (ram_gb or 0) <= 24) else 0,
                    prio_rank,
                    bw_metric,
                    -perf,
                )

            return (
                disk_fit,
                exact_chip_ram,
                0 if is_usable else 1,
                verified_fit,
                ram_dist,
                exact_chip,
                bw_metric if norm_chip else (0 if is_tier_rec else 1),
                0 if is_tier_rec else 1,
                1 if (req_sudo and (ram_gb or 0) <= 24) else 0,
                bw_metric,
                -perf,
            )

        return sorted(cands, key=_sort_key)


def public_plan_id(slug: str, profile_id: str) -> str:
    """Stable site lookup key. Profile IDs alone can repeat across models."""
    import hashlib

    return hashlib.sha256(f"{slug}/{profile_id}".encode()).hexdigest()[:24]


def recommend_top_picks_for_host(
    records: list[ModelRecord],
    ram_gb: int,
    chip_family: Optional[str] = None,
    *,
    macos_version: Optional[str] = None,
    free_disk_gb: Optional[float] = None,
    priority: str = "balanced",
    gpu_cores: Optional[int] = None,
    chassis: Optional[str] = None,
    mac_slug: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Compute 3-4 curated beginner 'Best Picks' cards for a given `(chip_family, ram_gb, macos_version)` host.

    Shared by `m2m recommend`, `m2m quickstart`, `m2m_recommend_models` (MCP), and `model2metal.dev`.
    """
    norm_chip = normalize_chip_family(chip_family or "")
    matched: list[tuple[ModelRecord, dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []
    for r in records:
        if r.min_ram_gb > ram_gb:
            continue
        # Beginner 'Best Picks' strictly exclude experimental/unusable slow profiles (D-20261211-02).
        profs = r.recommended_profiles(
            ram_gb=ram_gb,
            chip_family=norm_chip or None,
            include_experimental=False,
            macos_version=macos_version,
            free_disk_gb=free_disk_gb,
            priority=priority,
        )
        profs = [
            p for p in profs
            if check_profile_compatibility(p, free_disk_gb=free_disk_gb)["disk_status"] != "insufficient"
            and classify_swap_state(p)["state"] != "scoped_experimental_swap"
            and not (ram_gb <= 24 and get_profile_requirements(p)["requires_sudo"])
        ]
        if not profs:
            continue
        best = profs[0]
        rf = compute_profile_roofline(r.category, r.meta, best)
        tp = compute_three_point_ruler(r.category, best, rf, r.meta)
        matched.append((r, best, rf, tp, profs))

    # On a bare-metal verified Mac tier (exact chip_family + ram_gb matches exist),
    # keep Beginner 'Best Picks' grounded strictly in that tier's own verified models
    # rather than mixing in faster cross-chip reference profiles (e.g. M6 NAX on M4).
    if norm_chip:
        exact_matched = [
            item for item in matched
            if hardware_match(item[1], norm_chip, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug) != "reference"
        ]
        if exact_matched:
            matched = exact_matched

    def _to_card(
        slot: str,
        badge_en: str,
        badge_zh: str,
        reason_en: str,
        reason_zh: str,
        item: tuple[ModelRecord, dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]],
    ) -> dict[str, Any]:
        rec, prof, rf, tp, all_profs = item
        m = prof.get("metrics") or {}
        hp = extract_headline_perf(rec.category, prof)
        hs = extract_headline_speedup(rec.category, prof)
        if rec.category in ("llm", "vlm"):
            tg = float(hp["value"] or 0.0)
            headline_metric = f"{tg:.1f} tok/s"
        else:
            gs = float(hp["value"] or 0.0)
            headline_metric = f"{gs:.2f}s" if gs < 100 else f"{gs:.1f}s"
        b_src = hs.get("stock_source") or str((prof.get("baseline") or {}).get("source") or "")
        b_label = tp.get("baseline_short_label") or extract_baseline_short_label(str(b_src))
        raw_sp = hs.get("vs_stock") if hs.get("vs_stock") is not None else (
            hs.get("primary") if hs.get("primary") is not None else tp.get("speedup")
        )
        speedup_val = round(float(raw_sp), 2) if raw_sp is not None else tp.get("speedup")
        ut = classify_usability_tier(rec.category, prof)
        reqs = get_profile_requirements(prof)
        disk_raw = prof.get("install_disk_gb", prof.get("disk_gb"))
        disk_th = disk_space_thresholds(
            disk_raw if isinstance(disk_raw, (int, float)) and not isinstance(disk_raw, bool) else None
        )
        tested_macos_raw = prof.get("tested_macos", prof.get("macos"))
        tested_macos = str(tested_macos_raw).strip() if tested_macos_raw not in (None, "") else None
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
            "profile_id": prof["profile_id"],
            "plan_id": public_plan_id(rec.slug, prof["profile_id"]),
            "chip": prof["chip"],
            "ram_gb": int(prof["ram_gb"]),
            "hardware_match": hardware_match(
                prof, norm_chip, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug
            ),
            "hardware_match_evidence": classify_hardware_match(
                prof, norm_chip, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug
            ),
            "disk_gb": disk_th["install_disk_gb"],
            "install_disk_gb": disk_th["install_disk_gb"],
            "min_free_disk_gib": disk_th["min_free_disk_gib"],
            "recommended_free_disk_gib": disk_th["recommended_free_disk_gib"],
            "engine": prof.get("engine", ""),
            "quantization": prof.get("quantization", ""),
            "bench_spec_version": hp["spec_version"],
            "spec_badge": hp["spec_badge"],
            "precision_tier": infer_precision_tier(prof),
            "role_tag": prof.get("role_tag") or "daily-best",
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
            "deploy_cmd": f"m2m deploy {rec.slug} --profile {prof['profile_id']} --cn",
        }
        # Surface companion high-precision / compat alternatives for the same hardware tier when available
        same_tier = [
            p for p in all_profs
            if p["profile_id"] != prof["profile_id"]
            and int(p.get("ram_gb") or 0) == int(prof["ram_gb"])
            and normalize_chip_family(str(p.get("chip", ""))) == normalize_chip_family(str(prof["chip"]))
        ]
        hp_comp = next((p for p in same_tier if p.get("role_tag") == "high-precision" and not get_profile_requirements(p)["requires_sudo"]), None)
        if hp_comp and rec.category in ("llm", "vlm"):
            htg = float(extract_headline_perf(rec.category, hp_comp)["value"] or 0.0)
            card["alt_quality_profile_id"] = hp_comp["profile_id"]
            card["alt_quality_metric"] = f"{htg:.1f} tok/s"
        return card

    picks: list[dict[str, Any]] = []
    llms = [x for x in matched if x[0].category in ("llm", "vlm")]
    imgs = [x for x in matched if x[0].category == "image"]
    vids = [x for x in matched if x[0].category == "video"]

    # 1. Best Overall Flagship LLM: highest AA intelligence among fluent (>= 35 tok/s) LLMs
    #    (When priority="quality", consider all smooth/usable LLMs so higher-precision tiers aren't skipped.)
    if priority == "quality":
        fluent_llms = llms
    else:
        fluent_llms = [
            x for x in llms
            if float(extract_headline_perf(x[0].category, x[1])["value"] or 0.0) >= 35.0
        ] or llms
    best_overall = None
    if fluent_llms:
        best_overall = max(
            fluent_llms,
            key=lambda x: (
                float(x[0].meta.get("aa_score") or 0.0),
                _primary_perf_score("llm", x[1]),
            ),
        )
        picks.append(
            _to_card(
                slot="best_overall_llm",
                badge_en="Best Overall LLM",
                badge_zh="综合最强主力 LLM",
                reason_en="Top intelligence among fluent models that run zero-swap on this Mac",
                reason_zh="本机流畅可跑模型中综合智力最高，日常问答与编程首选",
                item=best_overall,
            )
        )

    # 2. Fastest Instant-Reply LLM: highest single-stream tok/s (distinct from #1 when possible)
    if llms:
        fastest_llm = max(llms, key=lambda x: _primary_perf_score("llm", x[1]))
        if best_overall is None or fastest_llm[0].slug != best_overall[0].slug:
            picks.append(
                _to_card(
                    slot="fastest_llm",
                    badge_en="Fastest Instant-Reply LLM",
                    badge_zh="极致流速秒回 LLM",
                    reason_en="Highest verified token generation speed for instant responses & batch workloads",
                    reason_zh="本机实测生成速度最快，适合极速秒回与多并发场景",
                    item=fastest_llm,
                )
            )

    # 3. Fastest Local Image Generation
    if imgs:
        fastest_img = max(imgs, key=lambda x: _primary_perf_score("image", x[1]))
        picks.append(
            _to_card(
                slot="fastest_image",
                badge_en="Fastest Local Image",
                badge_zh="本机最快本地生图",
                reason_en="Fastest bare-metal 1024x1024 generation with zero swap",
                reason_zh="本机最快 1024×1024 零换页出图，显存占用极低",
                item=fastest_img,
            )
        )

    # 4. Runnable Local Video Generation (with realistic expectation note on 24 GB)
    if vids:
        fastest_vid = max(vids, key=lambda x: _primary_perf_score("video", x[1]))
        gs = float(extract_headline_perf("video", fastest_vid[1])["value"] or 0.0)
        mins = round(gs / 60.0, 1)
        note_en = f"Zero-swap 480p local video (~{mins} min/clip on this tier)" if gs >= 300 else "Fast bare-metal local video generation"
        note_zh = f"零换页本地生成 480p 视频（该档位约 {mins} 分钟/条，适合离线尝鲜）" if gs >= 300 else "裸金属加速本地视频生成"
        picks.append(
            _to_card(
                slot="runnable_video",
                badge_en="Local Video",
                badge_zh="可玩本地视频",
                reason_en=note_en,
                reason_zh=note_zh,
                item=fastest_vid,
            )
        )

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


def build_public_catalog(repo: Optional[Path] = None) -> list[dict[str, Any]]:
    """Build the stripped public index embedded into wheel/uvx builds (no private recipes or flags)."""
    records = load_registry(find_repo_root(repo), include_superseded=False)
    out: list[dict[str, Any]] = []
    for rec in records:
        profiles: list[dict[str, Any]] = []
        for p in rec.profiles:
            reqs = infer_profile_requirements(None, p)
            entry = {k: p[k] for k in PUBLIC_CATALOG_PROFILE_FIELDS if k in p}
            entry.setdefault("min_macos", reqs["min_macos"])
            entry.setdefault("min_chip", reqs["min_chip"])
            entry.setdefault("requires_sudo", reqs["requires_sudo"])
            entry.setdefault("precision_tier", infer_precision_tier(p))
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
    models_dir = repo / "models"
    errors: list[str] = []
    records: list[ModelRecord] = []
    seen_slugs: set[str] = set()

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
            slug = str(meta.get("slug", mdir.name)) if isinstance(meta, dict) else mdir.name
            if slug in seen_slugs:
                errors.append(f"{meta_file}: duplicate model slug '{slug}'")
            seen_slugs.add(slug)

            pdir = mdir / "profiles"
            pfiles = sorted(pdir.glob("*.yaml")) if pdir.is_dir() else []
            if not pfiles:
                errors.append(f"{mdir}: must contain at least one profile under profiles/*.yaml")

            # Load ALL YAML files (equivalent to include_superseded=True) so superseded files are validated too.
            all_profile_entries: list[tuple[Path, dict[str, Any]]] = []
            for pf in pfiles:
                prof = load_yaml_safe(pf.read_text(encoding="utf-8"))
                errors.extend(validate_profile(prof, cat_dir.name, pf))
                if not isinstance(prof, dict):
                    continue
                prof["_file"] = str(pf.relative_to(repo))
                if (space := install_disk_gb(mdir.name, prof)) is not None:
                    prof["install_disk_gb"] = space
                if isinstance(meta, dict):
                    _attach_quant_quality(meta, prof)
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
            meta_dict = meta if isinstance(meta, dict) else {}
            for pf, prof in active_entries:
                rf_info = compute_profile_roofline(cat_dir.name, meta_dict, prof)
                errors.extend(
                    validate_ocp_gates(
                        prof,
                        cat_dir.name,
                        pf,
                        peer_profiles=active_profiles,
                        roofline_info=rf_info,
                        enforce_on_v1=False,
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
