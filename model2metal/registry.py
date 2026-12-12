"""Model2Metal model & hardware profile registry loader and hardware-aware recommender."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from .hardware import normalize_chip_family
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
    ) -> list[dict[str, Any]]:
        """Return hardware-safe profiles ranked best-first for `(ram_gb, chip_family)`.

        Three-level matching:
          - Level 1: Exact `(chip_family, ram_gb)` bare-metal match (`tier_recommended` / `recommended` first).
          - Level 2: Verified at `<= ram_gb` (closest RAM & bandwidth), preferring `tier_recommended`.
          - Level 3: OOM-safe cross-tier fallback (`min_ram_gb <= ram_gb` and `peak_wired_gb <= ram_gb * 0.92`).
        """
        norm_chip = normalize_chip_family(chip_family or "")

        pool = list(self.profiles)
        if not include_experimental:
            pool = [p for p in pool if classify_usability_tier(self.category, p)["is_recommendable"]]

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

            exact_chip_ram = (
                0 if (norm_chip and p_chip == norm_chip and (ram_gb is None or p_ram == ram_gb)) else 1
            )
            exact_chip = 0 if (norm_chip and p_chip == norm_chip) else 1

            if ram_gb is not None:
                # Prefer profiles verified directly on <= target RAM before down-projected > target RAM profiles
                verified_fit = 0 if p_ram <= ram_gb else 1
                ram_dist = abs(ram_gb - p_ram)
            else:
                verified_fit = 0
                ram_dist = 0

            p_bw = resolve_chip_ceilings(str(p.get("chip", "")), ram_gb=p_ram)[0]
            if target_bw is not None:
                bw_metric = abs(p_bw - target_bw)
            else:
                # Without explicit chip, prefer the higher-bandwidth verified SKU in the same RAM tier
                # (e.g. M4 Pro 24GB over base M4 24GB rather than alphabetical filename order)
                bw_metric = -p_bw

            return (
                exact_chip_ram,
                0 if is_usable else 1,
                verified_fit,
                ram_dist,
                exact_chip,
                bw_metric if norm_chip else (0 if is_tier_rec else 1),
                0 if is_tier_rec else 1,
                bw_metric,
                -perf,
            )

        return sorted(cands, key=_sort_key)


def recommend_top_picks_for_host(
    records: list[ModelRecord],
    ram_gb: int,
    chip_family: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Compute 3-4 curated beginner 'Best Picks' cards for a given `(chip_family, ram_gb)` host.

    Shared by `m2m recommend`, `m2m quickstart`, `m2m_recommend_models` (MCP), and `model2metal.dev`.
    """
    norm_chip = normalize_chip_family(chip_family or "")
    matched: list[tuple[ModelRecord, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for r in records:
        if r.min_ram_gb > ram_gb:
            continue
        # Beginner 'Best Picks' strictly exclude experimental/unusable slow profiles (D-20261211-02).
        profs = r.recommended_profiles(
            ram_gb=ram_gb,
            chip_family=norm_chip or None,
            include_experimental=False,
        )
        if not profs:
            continue
        best = profs[0]
        # Guard against slow experimental host falling back to a faster chip's profile when
        # this exact (chip_family, ram_gb) was already bare-metal tested as experimental-only.
        if norm_chip:
            exact_host_profs = [
                p for p in r.profiles
                if int(p.get("ram_gb") or 0) == ram_gb
                and normalize_chip_family(str(p.get("chip", ""))) == norm_chip
            ]
            if exact_host_profs and not any(
                classify_usability_tier(r.category, p)["is_recommendable"] for p in exact_host_profs
            ):
                continue
        rf = compute_profile_roofline(r.category, r.meta, best)
        tp = compute_three_point_ruler(r.category, best, rf, r.meta)
        matched.append((r, best, rf, tp))

    def _to_card(
        slot: str,
        badge_en: str,
        badge_zh: str,
        reason_en: str,
        reason_zh: str,
        item: tuple[ModelRecord, dict[str, Any], dict[str, Any], dict[str, Any]],
    ) -> dict[str, Any]:
        rec, prof, rf, tp = item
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
        return {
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
            "chip": prof["chip"],
            "ram_gb": int(prof["ram_gb"]),
            "engine": prof.get("engine", ""),
            "quantization": prof.get("quantization", ""),
            "role_tag": prof.get("role_tag") or "daily-best",
            "usability_tier": ut["tier"],
            "usability_label_en": ut["label_en"],
            "usability_label_zh": ut["label_zh"],
            "headline_metric": headline_metric,
            "peak_wired_gb": m.get("peak_wired_gb") or m.get("peak_mlx_gb"),
            "speedup": tp.get("speedup"),
            "baseline_short_label": b_label,
            "zero_sudo": int(prof["ram_gb"]) <= 24 and "sudo sysctl" not in str((prof.get("recipe") or {}).get("launch_cmd") or "").lower(),
            "deploy_cmd": f"m2m deploy {rec.slug} --cn",
        }

    picks: list[dict[str, Any]] = []
    llms = [x for x in matched if x[0].category in ("llm", "vlm")]
    imgs = [x for x in matched if x[0].category == "image"]
    vids = [x for x in matched if x[0].category == "video"]

    # 1. Best Overall Flagship LLM: highest AA intelligence among fluent (>= 35 tok/s) LLMs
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
        other_llms = [x for x in llms if best_overall is None or x[0].slug != best_overall[0].slug]
        fastest_llm = max(other_llms or llms, key=lambda x: _primary_perf_score("llm", x[1]))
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
