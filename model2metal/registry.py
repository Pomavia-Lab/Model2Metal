"""Model2Metal model & hardware profile registry loader and hardware-aware recommender."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from .engines import infer_engine_id, infer_profile_requirements
from .hardware import is_chip_at_least, is_macos_at_least, normalize_chip_family
from .roofline import (
    compute_profile_roofline,
    compute_three_point_ruler,
    extract_baseline_short_label,
    resolve_chip_ceilings,
)
from .schema import VALID_CATEGORIES, classify_usability_tier, validate_meta, validate_profile


def find_repo_root(start: Optional[Path] = None) -> Path:
    here = (start or Path(__file__).resolve()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "models").is_dir() and (candidate / "pyproject.toml").is_file():
            return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "models").is_dir():
        return cwd
    raise FileNotFoundError("Could not locate Model2Metal repository root containing models/")


def _primary_perf_score(category: str, profile: dict[str, Any]) -> float:
    """Return a higher-is-better numeric performance score for ranking profiles."""
    m = profile.get("metrics") or {}
    if category in ("llm", "vlm"):
        val = m.get("tg_peak_tok_s") or m.get("tg_128_tok_s") or m.get("tg_16k_tok_s") or m.get("tg_1k_tok_s") or 0.0
        return float(val)
    val = m.get("gen_s") if "gen_s" in m else (m.get("total_s") or 999999.0)
    return -float(val)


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


def hardware_match(
    profile: dict[str, Any], chip_family: Optional[str], ram_gb: Optional[int], gpu_cores: Optional[int] = None,
) -> str:
    """Compare the lab device tier (chip family + RAM) to the target host."""
    chip = normalize_chip_family(chip_family or "")
    if not chip or not ram_gb:
        return "unspecified"
    lab = str(profile.get("chip", ""))
    if normalize_chip_family(lab) != chip or int(profile.get("ram_gb") or 0) != ram_gb:
        return "reference"
    return "same_tier"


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
    disk_status = "unknown"
    disk_warning = ""
    if isinstance(disk_gb, (int, float)) and free_disk_gb is not None:
        need = float(disk_gb)
        free = float(free_disk_gb)
        if free < need + 2.0:
            disk_status = "insufficient"
            disk_warning = (
                f"Insufficient disk space: profile needs ~{need:.1f} GiB plus 2 GiB headroom, only {free:.1f} GiB free "
                "(free up space, choose a smaller quantization, or pass dest_dir on an external SSD)."
            )
            warnings.append(disk_warning)
        elif free < need + 15.0:
            disk_status = "tight"
            disk_warning = (
                f"Tight disk headroom: profile needs ~{need:.1f} GiB out of {free:.1f} GiB free "
                f"(~{max(0.0, free - need):.1f} GiB left for macOS virtual memory/updates)."
            )
            warnings.append(disk_warning)
        else:
            disk_status = "ok"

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
        "min_chip": min_chip,
        "requires_sudo": requires_sudo,
        "disk_gb": float(disk_gb) if isinstance(disk_gb, (int, float)) else None,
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

        pool = list(self.profiles)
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
            disk_fit = int(free_disk_gb is not None and isinstance(disk_need, (int, float))
                           and free_disk_gb < disk_need + 2.0)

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
            and not (ram_gb <= 24 and get_profile_requirements(p)["requires_sudo"])
        ]
        if not profs:
            continue
        best = profs[0]
        rf = compute_profile_roofline(r.category, r.meta, best)
        tp = compute_three_point_ruler(r.category, best, rf, r.meta)
        matched.append((r, best, rf, tp, profs))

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
        if rec.category in ("llm", "vlm"):
            tg = float(m.get("tg_peak_tok_s") or m.get("tg_128_tok_s") or m.get("tg_16k_tok_s") or 0.0)
            headline_metric = f"{tg:.1f} tok/s"
        else:
            gs = float(m.get("gen_s") if "gen_s" in m else (m.get("total_s") or 0.0))
            headline_metric = f"{gs:.2f}s" if gs < 100 else f"{gs:.1f}s"
        b_label = tp.get("baseline_short_label") or extract_baseline_short_label(
            str((prof.get("baseline") or {}).get("source") or "")
        )
        ut = classify_usability_tier(rec.category, prof)
        reqs = get_profile_requirements(prof)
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
            "hardware_match": hardware_match(prof, norm_chip, ram_gb, gpu_cores),
            "disk_gb": prof.get("install_disk_gb", prof.get("disk_gb")),
            "engine": prof.get("engine", ""),
            "quantization": prof.get("quantization", ""),
            "role_tag": prof.get("role_tag") or "daily-best",
            "min_macos": reqs["min_macos"],
            "min_chip": reqs["min_chip"],
            "requires_sudo": reqs["requires_sudo"],
            "usability_tier": ut["tier"],
            "usability_label_en": ut["label_en"],
            "usability_label_zh": ut["label_zh"],
            "headline_metric": headline_metric,
            "peak_wired_gb": m.get("peak_wired_gb") or m.get("peak_mlx_gb"),
            "speedup": tp.get("speedup"),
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
        hp = next((p for p in same_tier if p.get("role_tag") == "high-precision" and not get_profile_requirements(p)["requires_sudo"]), None)
        if hp and rec.category in ("llm", "vlm"):
            hm = hp.get("metrics") or {}
            htg = float(hm.get("tg_peak_tok_s") or hm.get("tg_128_tok_s") or 0.0)
            card["alt_quality_profile_id"] = hp["profile_id"]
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
        fluent_llms = [x for x in llms if _primary_perf_score("llm", x[1]) >= 35.0] or llms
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
        gs = float(fastest_vid[1]["metrics"].get("gen_s") or fastest_vid[1]["metrics"].get("total_s") or 0.0)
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
    "recommended", "tier_recommended", "role_tag", "baseline", "verified_date",
    "verified_by", "contributor", "min_macos", "min_chip", "requires_sudo",
)


def build_public_catalog(repo: Optional[Path] = None) -> list[dict[str, Any]]:
    """Build the stripped public index embedded into wheel/uvx builds (no private recipes or flags)."""
    records = load_registry(find_repo_root(repo))
    out: list[dict[str, Any]] = []
    for rec in records:
        profiles: list[dict[str, Any]] = []
        for p in rec.profiles:
            reqs = infer_profile_requirements(None, p)
            entry = {k: p[k] for k in PUBLIC_CATALOG_PROFILE_FIELDS if k in p}
            entry.setdefault("min_macos", reqs["min_macos"])
            entry.setdefault("min_chip", reqs["min_chip"])
            entry.setdefault("requires_sudo", reqs["requires_sudo"])
            profiles.append(entry)
        out.append({
            "slug": rec.slug,
            "category": rec.category,
            "meta": rec.meta,
            "profiles": profiles,
        })
    return out


def load_registry(root: Optional[Path] = None) -> list[ModelRecord]:
    catalog = Path(__file__).with_name("catalog.json")
    if root is None and catalog.is_file():
        return [
            ModelRecord(path=catalog.parent / rec["category"] / rec["slug"], **rec)
            for rec in json.loads(catalog.read_text(encoding="utf-8"))
        ]
    repo = find_repo_root(root)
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
            meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
            profiles: list[dict[str, Any]] = []
            pdir = mdir / "profiles"
            if pdir.is_dir():
                for pf in sorted(pdir.glob("*.yaml")):
                    p = yaml.safe_load(pf.read_text(encoding="utf-8"))
                    p["_file"] = str(pf.relative_to(repo))
                    if (space := install_disk_gb(mdir.name, p)) is not None:
                        p["install_disk_gb"] = space
                    profiles.append(p)
            records.append(ModelRecord(slug=mdir.name, category=cat, path=mdir, meta=meta, profiles=profiles))
    return records


def validate_repository(root: Optional[Path] = None) -> tuple[list[ModelRecord], list[str]]:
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
            meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
            errors.extend(validate_meta(meta, meta_file))
            slug = str(meta.get("slug", mdir.name))
            if slug in seen_slugs:
                errors.append(f"{meta_file}: duplicate model slug '{slug}'")
            seen_slugs.add(slug)

            pdir = mdir / "profiles"
            pfiles = sorted(pdir.glob("*.yaml")) if pdir.is_dir() else []
            if not pfiles:
                errors.append(f"{mdir}: must contain at least one profile under profiles/*.yaml")
            profiles: list[dict[str, Any]] = []
            for pf in pfiles:
                prof = yaml.safe_load(pf.read_text(encoding="utf-8"))
                errors.extend(validate_profile(prof, cat_dir.name, pf))
                prof["_file"] = str(pf.relative_to(repo))
                profiles.append(prof)

            # Enforce D-20261211-02: meta.yaml min_ram_gb cannot be lowered using experimental-only profiles.
            min_ram_val = meta.get("min_ram_gb")
            if isinstance(min_ram_val, int):
                at_or_below = [p for p in profiles if int(p.get("ram_gb") or 0) <= min_ram_val]
                if at_or_below and not any(
                    classify_usability_tier(cat_dir.name, p)["is_recommendable"] for p in at_or_below
                ):
                    errors.append(
                        f"{meta_file}: min_ram_gb={min_ram_val} cannot rely solely on experimental profiles "
                        f"({[p.get('profile_id') for p in at_or_below]}); raise min_ram_gb to a tier with a smooth/usable profile"
                    )

            records.append(ModelRecord(slug=slug, category=cat_dir.name, path=mdir, meta=meta, profiles=profiles))

    return records, errors
