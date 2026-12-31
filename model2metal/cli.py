"""`m2m` command-line interface for Model2Metal."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

from . import __version__
from . import bench as _bench_mod
from .certify import cmd_certify, register_certify_subparser
from .charts import (
    generate_repo_charts,
    render_attribution_waterfall_svg,
    render_pareto_and_context_svg,
    render_silicon_scaling_svg,
    render_svg_to_png_bytes,
)
from .engines import (
    detect_installed_engines,
    post_start_usage,
)
from .hardware import detect_hardware, normalize_chip_family, recommend_wired_limits_mb
from .recipe_api import ACCOUNT_URL, KEY_ENV, RecipeError, child_env
from .registry import (
    check_profile_compatibility,
    find_repo_root,
    get_profile_requirements,
    load_registry,
    recommend_top_picks_for_host,
    validate_repository,
)
from .roofline import compute_profile_roofline, compute_three_point_ruler, extract_baseline_short_label
from .schema import (
    PRECISION_TIER_BADGES,
    classify_usability_tier,
    extract_headline_perf,
    extract_headline_speedup,
    infer_precision_tier,
    resolve_effective_execution_plan,
)
from .verify import chat_local, verify_local_endpoint

ROLE_LABELS_ZH: dict[str, str] = {
    "daily-best": "日常首选",
    "dedicated-max": "专机满血",
    "speed-max": "极速/高并发",
    "long-ctx": "长上下文",
    "high-precision": "高精度",
    "low-ram": "省显存",
    "compat": "跨系统兼容",
    "experimental": "极客挂机(偏慢)",
}


def _pp_label_from_key(pp_key: Optional[str]) -> str:
    if not pp_key:
        return "PP@4K"
    m = re.match(r"^pp_([0-9]+k?)_tok_s$", pp_key.lower())
    if m:
        return f"PP@{m.group(1).upper()}"
    return "PP"


def _precision_short_label(profile: dict) -> str:
    pt = infer_precision_tier(profile)
    info = PRECISION_TIER_BADGES.get(pt) if isinstance(PRECISION_TIER_BADGES, dict) else None
    if isinstance(info, dict) and info.get("short"):
        return str(info["short"])
    return pt


def _fmt_metric_summary(category: str, p: dict) -> str:
    m = p.get("metrics") or {}
    wired = m.get("peak_wired_gb") or m.get("peak_mlx_gb")
    w_str = f"{wired} GB" if wired is not None else "—"
    hp = extract_headline_perf(category, p)
    hs = extract_headline_speedup(category, p)
    if category in ("llm", "vlm"):
        if hp.get("pp_4k_tok_s") is not None:
            pp = hp["pp_4k_tok_s"]
            pp_lbl = "PP@4K"
        else:
            pp = hp.get("pp_fallback_val")
            pp_lbl = _pp_label_from_key(hp.get("pp_fallback_key"))
        tg = hp.get("value")
        spec_ver = hp.get("spec_version", "1.0")
        tg_tag = f" ({hp['spec_badge']})" if spec_ver in ("1.1", "2.0", "3.0") and hp.get("spec_badge") else ""
        return f"{pp_lbl} {pp} tok/s | TG {tg} tok/s{tg_tag} | Peak {w_str}"
    t = hp.get("value")
    res = m.get("resolution", "")
    sp_val = hs.get("vs_stock") if hs.get("vs_stock") is not None else hs.get("primary")
    sp = f" ({round(float(sp_val), 2):g}x)" if isinstance(sp_val, (int, float)) else ""
    mode_tag = f" [{hp['spec_badge']}]" if p.get("timing_mode") and hp.get("spec_badge") not in (None, "", "v1") else ""
    return f"{res} in {t}s{mode_tag}{sp} | Peak {w_str}"


def _resolve_cli_hw(args: argparse.Namespace) -> tuple[object, int, Optional[str]]:
    from .mcp_server import resolve_target_hardware

    ctx = resolve_target_hardware({
        "ram_gb": getattr(args, "ram", 0),
        "chip": getattr(args, "chip", ""),
        "macos_version": getattr(args, "macos", ""),
        "free_disk_gb": getattr(args, "free_disk", None),
    }, detect_hardware())
    if not ctx["ram_gb"]:
        raise ValueError("Cannot detect unified memory. Pass --ram <GB> (e.g. --chip m4 --ram 16).")
    return ctx["hw"], int(ctx["ram_gb"]), ctx["chip_family"]


def cmd_detect(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    engines = detect_installed_engines()
    print(f"OS / Arch        : {hw.os_name} / {hw.arch}")
    if hw.hw_model or hw.chassis:
        model_parts = [p for p in (hw.hw_model, hw.chassis) if p]
        slug_suffix = f" [{hw.mac_slug}]" if hw.mac_slug else ""
        print(f"Model / Chassis  : {' · '.join(model_parts)}{slug_suffix}")
    print(f"Chip             : {hw.chip}" + (f" [family: {hw.chip_family}]" if hw.chip_family else ""))
    if hw.gpu_cores:
        print(f"GPU Cores        : {hw.gpu_cores}-core")
    print(f"RAM              : {hw.ram_gb} GB" if hw.ram_gb else "RAM              : (non-macOS host; pass --ram <GB> to simulate)")
    print(f"macOS            : {hw.macos_version}")
    print(f"Free Disk        : {hw.free_disk_gb} GB")
    if hw.metal_working_set_mb:
        print(f"Metal Limit      : {hw.metal_working_set_mb} MiB ({hw.metal_working_set_mb / 1024.0:.2f} GiB live working set)")
    if hw.ram_gb:
        lim, lwm = recommend_wired_limits_mb(hw.ram_gb)
        print(f"Current Wired    : limit={hw.wired_limit_mb} MB, lwm={hw.wired_lwm_mb} MB")
        print(f"Recommended Wired: limit={lim} MB, lwm={lwm} MB" + (" (optional; default profiles are zero-sudo)" if hw.ram_gb <= 24 else ""))
    installed_names = [k for k, v in engines.items() if v]
    print(f"Installed Engines: {', '.join(installed_names) if installed_names else '(none detected)'}")
    return 0


def cmd_sys_tune(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    ram = args.ram or hw.ram_gb
    if not ram:
        print("Pass --ram <GB> (e.g., m2m sys-tune --ram 256) on non-macOS hosts.", file=sys.stderr)
        return 2
    lim, lwm = recommend_wired_limits_mb(ram)
    print(f"# Recommended Apple Silicon system tuning for {ram} GB Unified Memory")
    if ram <= 24:
        print(f"# Note: All default {ram} GB profiles run zero-swap under stock macOS Metal limits (no sudo required).")
        print("# Optional advanced commands (ONLY if you explicitly use a *-sudo companion profile):")
        print(f"# sudo sysctl iogpu.wired_limit_mb={lim}")
        print(f"# sudo sysctl iogpu.wired_lwm_mb={lwm}")
        print("# sudo pmset -a lowpowermode 0 sleep 0 disksleep 0 powernap 0")
    else:
        print(f"sudo sysctl iogpu.wired_limit_mb={lim}")
        print(f"sudo sysctl iogpu.wired_lwm_mb={lwm}")
        print("sudo pmset -a lowpowermode 0 sleep 0 disksleep 0 powernap 0")
    print("touch ~/Models/.metadata_never_index")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    records = load_registry(include_superseded=bool(getattr(args, "include_superseded", False)))
    if args.category:
        records = [r for r in records if r.category == args.category]

    def _summarize_record(r) -> dict:
        tiers: list[str] = []
        seen_t: set[str] = set()
        best_hp: Optional[dict] = None
        best_score: Optional[float] = None
        for p in r.profiles:
            pt = infer_precision_tier(p)
            if pt not in seen_t:
                seen_t.add(pt)
                tiers.append(pt)
            hp = extract_headline_perf(r.category, p)
            val = hp.get("value")
            if val is not None:
                sc = float(val) if hp.get("higher_is_better", r.category in ("llm", "vlm")) else -float(val)
                if best_score is None or sc > best_score:
                    best_score = sc
                    best_hp = hp
        return {
            "slug": r.slug,
            "name": r.name,
            "category": r.category,
            "min_ram_gb": r.min_ram_gb,
            "profiles": len(r.profiles),
            "top_perf": best_hp["value"] if best_hp else None,
            "top_perf_unit": best_hp["unit"] if best_hp else None,
            "top_spec_badge": best_hp["spec_badge"] if best_hp else None,
            "precision_tiers": tiers,
        }

    summaries = [_summarize_record(r) for r in records]
    if args.json:
        print(json.dumps(summaries, indent=2, ensure_ascii=False))
        return 0
    print(f"{'CATEGORY':<8} {'SLUG':<26} {'MIN RAM':>8} {'PROFILES':>8} {'TOP PERF':>14}  NAME")
    print("-" * 98)
    for s in summaries:
        if s["top_perf"] is not None:
            perf_col = (
                f"{float(s['top_perf']):.1f} tok/s"
                if s["top_perf_unit"] == "tok/s"
                else f"{float(s['top_perf']):.2f}s"
            )
        else:
            perf_col = "—"
        print(f"{s['category']:<8} {s['slug']:<26} {s['min_ram_gb']:>6}GB {s['profiles']:>8} {perf_col:>14}  {s['name']}")
    print(f"\nTotal: {len(records)} models, {sum(len(r.profiles) for r in records)} verified profiles.")
    return 0


def cmd_recommend(args: argparse.Namespace) -> int:
    hw, ram, chip_fam = _resolve_cli_hw(args)
    explicit_macos = str(getattr(args, "macos", "") or "").strip()
    simulating = bool(getattr(args, "ram", 0) and hw.ram_gb and int(args.ram) != hw.ram_gb) or bool(
        getattr(args, "chip", "") and hw.chip_family and chip_fam != hw.chip_family
    )
    eff_macos = explicit_macos or (hw.macos_version if (not simulating and hw.os_name == "Darwin" and hw.macos_version not in ("", "N/A", "unknown")) else None)
    free_disk = getattr(args, "free_disk", None)
    if free_disk is None and not simulating and hw.os_name == "Darwin":
        free_disk = hw.free_disk_gb
    priority = str(getattr(args, "priority", "balanced") or "balanced")
    usage_mode = str(getattr(args, "usage_mode", None) or "copilot").strip().lower()
    headroom_tier = getattr(args, "headroom_tier", None) or None

    all_records = load_registry()
    records = [r for r in all_records if r.category == args.category] if args.category else all_records

    eff_gpu_cores = None if simulating else getattr(hw, "gpu_cores", None)
    eff_chassis = None if simulating else getattr(hw, "chassis", None)
    eff_mac_slug = None if simulating else getattr(hw, "mac_slug", None)

    runnable_items = []
    too_big = []
    for r in records:
        if r.min_ram_gb > ram:
            too_big.append((r, f"requires >= {r.min_ram_gb} GB RAM"))
            continue
        best = r.recommended_profiles(
            ram_gb=ram,
            chip_family=chip_fam,
            macos_version=eff_macos,
            free_disk_gb=free_disk,
            priority=priority,
            gpu_cores=eff_gpu_cores,
            chassis=eff_chassis,
            mac_slug=eff_mac_slug,
            usage_mode=usage_mode,
            target_headroom_tier=headroom_tier,
        )
        if best and (compat := check_profile_compatibility(best[0], free_disk_gb=free_disk))["disk_status"] == "insufficient":
            too_big.append((r, compat["disk_warning"]))
        elif best:
            runnable_items.append((r, best[0]))
        else:
            too_big.append((r, "no compatible daily profile for this Mac / macOS"))

    chip_banner = f"{chip_fam} · {ram} GB" if chip_fam else f"{ram} GB"
    os_banner = f" · macOS {eff_macos}" if eff_macos else ""
    mode_banner = f" · {usage_mode}" if usage_mode else ""
    print(f"=== Model2Metal Recommendations for {chip_banner}{os_banner}{mode_banner} Apple Silicon ({len(runnable_items)} runnable, {len(too_big)} require more RAM/OS) ===\n")

    picks = recommend_top_picks_for_host(
        all_records,
        ram_gb=ram,
        chip_family=chip_fam,
        macos_version=eff_macos,
        free_disk_gb=free_disk,
        priority=priority,
        gpu_cores=eff_gpu_cores,
        chassis=eff_chassis,
        mac_slug=eff_mac_slug,
        usage_mode=usage_mode,
        category_filter=args.category,
    )
    if picks and not args.category:
        print("👑 Best Picks for This Mac:")
        for idx, pk in enumerate(picks, start=1):
            sp_txt = ""
            if pk.get("speedup"):
                vs_lbl = f" vs {pk['baseline_short_label']}" if pk.get("baseline_short_label") else " vs stock"
                sp_txt = f" | {pk['speedup']:.2f}x{vs_lbl}"
                if isinstance(pk.get("pure_opt_pct"), (int, float)):
                    sp_txt += f" ({pk['pure_opt_pct']:+.0f}% pure opt)"
            pt = pk.get("precision_tier") or ""
            pt_info = PRECISION_TIER_BADGES.get(pt) if isinstance(PRECISION_TIER_BADGES, dict) else None
            pt_short = str(pt_info["short"]) if isinstance(pt_info, dict) and pt_info.get("short") else pt
            pt_txt = f" | {pt_short}" if pt_short else ""
            aa_txt = f" | AA {pk['aa_score']}" if pk.get("aa_score") and pk["category"] in ("llm", "vlm") else ""
            ctx_val = pk.get("effective_ctx")
            ctx_txt = (
                f" | ctx {ctx_val // 1024}K"
                if isinstance(ctx_val, int) and ctx_val >= 1024 and ctx_val % 1024 == 0
                else (f" | ctx {ctx_val}" if isinstance(ctx_val, int) and ctx_val > 0 else "")
            )
            fb_txt = " | [Light-Background solo_desktop]" if pk.get("fallback_from_copilot") else ""
            os_tag = f" | macOS {pk['min_macos']}+" + (f" ({pk['min_chip'].upper()}+)" if pk.get("min_chip", "m1") != "m1" else "")
            print(f"  {idx}. [{pk['badge_en']} / {pk['badge_zh']}] {pk['name']} ({pk['slug']})")
            print(f"     {pk['headline_metric']}{sp_txt}{pt_txt}{aa_txt}{ctx_txt}{fb_txt}{os_tag} | Profile: {pk['profile_id']}")
        print()

    for r, p in runnable_items:
        rf = compute_profile_roofline(r.category, r.meta, p)
        tp = compute_three_point_ruler(r.category, p, rf, r.meta)
        hs = extract_headline_speedup(r.category, p)
        reqs = get_profile_requirements(p)
        role = p.get("role_tag") or ("daily-best" if (p.get("tier_recommended") or p.get("recommended")) else "")
        role_badge = f" [{role}]" if role else ""
        prec_badge = f" [{_precision_short_label(p)}]"
        os_badge = f" [macOS {reqs['min_macos']}+" + (f" · {reqs['min_chip'].upper()}+" if reqs["min_chip"] != "m1" else "") + "]"
        vs_txt = ""
        sp_val = hs.get("vs_stock") if hs.get("vs_stock") is not None else (
            hs.get("primary") if hs.get("primary") is not None else tp.get("speedup")
        )
        b_lbl = extract_baseline_short_label(str(hs.get("stock_source") or "")) or tp.get("baseline_short_label")
        if sp_val and b_lbl:
            vs_txt = f" | {float(sp_val):.2f}x vs {b_lbl}"
            if isinstance(hs.get("pure_opt_pct"), (int, float)):
                vs_txt += f" ({hs['pure_opt_pct']:+.0f}% pure opt)"
        print(f"[{r.category.upper():<5}] {r.slug:<24}{role_badge}{prec_badge}{os_badge} | {r.name}")
        disk = p.get("install_disk_gb", p.get("disk_gb", "—"))
        print(f"        Profile: {p['profile_id']} ({p['chip']} / {p['ram_gb']}GB) | Disk ~{disk} GB")
        print(f"        {_fmt_metric_summary(r.category, p)}{vs_txt}")
    if too_big and args.show_all:
        print("\n--- Requires more Unified Memory / Disk / Compatible macOS ---")
        for r, reason in too_big:
            print(f"[SKIP ] {r.slug:<24} | {reason} ({r.name})")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    from .mcp_server import call_tool_impl

    records = load_registry()
    match = next((r for r in records if r.slug == args.slug or r.name.lower() == args.slug.lower()), None)
    if not match:
        print(f"Model '{args.slug}' not found. Run `m2m list` to see available slugs.", file=sys.stderr)
        return 1
    show_args: dict = {
        "slug": match.slug, "profile_id": args.profile, "ram_gb": args.ram, "chip": args.chip,
        "macos_version": getattr(args, "macos", ""),
    }
    if getattr(args, "usage_mode", None):
        show_args["usage_mode"] = args.usage_mode
    if getattr(args, "headroom_tier", None):
        show_args["headroom_tier"] = args.headroom_tier
    result = call_tool_impl("m2m_get_model_recipe", show_args)
    print(f"# {match.name} ({match.category}/{match.slug})")
    print(f"Source  : {match.meta['source_repo']} (https://huggingface.co/{match.meta['source_repo']})")
    print(f"License : {match.meta['license']} | Min RAM: {match.min_ram_gb} GB")
    print(f"Summary : {match.meta['summary']}\n")
    for p in result["profiles"]:
        ut = classify_usability_tier(match.category, p)
        hp = extract_headline_perf(match.category, p)
        hs = extract_headline_speedup(match.category, p)
        star = " [RECOMMENDED]" if p.get("recommended") else (" [TIER RECOMMENDED]" if p.get("tier_recommended") else "")
        rtag = f" [{p['role_tag']}]" if p.get("role_tag") else ""
        ptag = f" [{_precision_short_label(p)}]"
        stag = f" [{hp['spec_badge']}]" if hp.get("spec_badge") else ""
        utag = f" [{ut['emoji']} {ut['label_en']}]"
        print(f"## Profile: {p['profile_id']}{star}{rtag}{ptag}{stag}{utag}")
        print(f"   Hardware : {p['chip']} ({p['ram_gb']} GB) | Engine: {p['engine']} | Quant: {p['quantization']} | Mode: {p.get('mode', '—')}")
        if p.get("requested_usage_mode") or p.get("headroom_tier") or p.get("effective_ctx"):
            um_txt = p.get("requested_usage_mode") or "copilot"
            ht_txt = p.get("headroom_tier") or "—"
            ctx_txt = p.get("effective_ctx") or "—"
            print(f"   Execution: usage_mode={um_txt} | headroom={ht_txt} | effective_ctx={ctx_txt}")
        print(f"   Verified : {p.get('verified_by', 'Pomavia Lab')} ({p.get('verified_date', '—')}) | Contributor: {p.get('contributor', '@hiddendevj')}")
        print(f"   Perf     : {_fmt_metric_summary(match.category, p)}")
        for adj in p.get("runtime_adjustments") or []:
            if adj.get("warning") or adj.get("flag") == "headroom_tier_fallback":
                print(f"   Warning  : [{adj.get('flag')}] {adj.get('reason') or adj.get('adjusted')}")
        if hs.get("vs_controlled") is not None and hs.get("pure_opt_pct") is not None:
            stk_part = f"{hs['vs_stock']:.2f}x vs Stock | " if hs.get("vs_stock") is not None else ""
            print(f"   Speedup  : {stk_part}{hs['vs_controlled']:.2f}x vs Controlled ({hs['pure_opt_pct']:+.1f}% Pure Opt)")
        rf = compute_profile_roofline(match.category, match.meta, p)
        tp = compute_three_point_ruler(match.category, p, rf, match.meta)
        if tp["has_baseline"]:
            sp_s = f" ({tp['speedup']:.2f}x vs {tp['baseline_short_label']})" if (tp["speedup"] and tp.get("baseline_short_label")) else (f" ({tp['speedup']:.2f}x)" if tp["speedup"] else "")
            if tp["higher_is_better"]:
                print(
                    f"   3-Point  : Stock {tp['headline_base']} -> Tuned {tp['headline_tuned']} {tp['headline_unit']}{sp_s} "
                    f"| Ceiling {tp['ceiling_val']} tok/s ({tp['tuned_pct']:.1f}% {rf['short_tag_en']})"
                )
            else:
                print(
                    f"   3-Point  : Stock {tp['baseline_val']}s -> Tuned {tp['tuned_val']}s{sp_s} "
                    f"| Floor {tp['ceiling_val']}s ({tp['tuned_pct']:.1f}% {rf['short_tag_en']})"
                )
        if p.get("quality_check"):
            print(f"   Quality  : {'PASS' if p['quality_check']['passed'] else 'FAIL'} — {p['quality_check']['summary']}")
        rec = p["recipe"]
        if rec.get("omlx_recipe"):
            print(f"   oMLX     : {rec['omlx_recipe']}")
        if rec.get("launch_cmd"):
            print(f"   Command  : {rec['launch_cmd']}")
        if rec.get("script"):
            print(f"   Script   : {rec['script']}")
        for field in ("flags", "patches"):
            if rec.get(field):
                print(f"   {field:8} : {json.dumps(rec[field], ensure_ascii=False)}")
        print()
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    root_arg = getattr(args, "root", None)
    root_path = Path(root_arg).resolve() if root_arg else None
    records, errs = validate_repository(root_path)
    if errs:
        print(f"VALIDATION FAILED ({len(errs)} errors):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"VALIDATION OK: {len(records)} models, {sum(len(r.profiles) for r in records)} profiles verified.")
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    root_arg = getattr(args, "root", None)
    repo = Path(root_arg).resolve() if root_arg else find_repo_root()
    scripts_dir = str(repo / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_leaderboard  # type: ignore

    lb_argv: list[str] = []
    if root_arg:
        lb_argv.extend(["--repo", str(repo)])
    if args.check:
        lb_argv.append("--check")
    return build_leaderboard.main(lb_argv)


def cmd_charts(args: argparse.Namespace) -> int:
    root_arg = getattr(args, "root", "")
    repo = Path(root_arg).resolve() if root_arg else find_repo_root()
    out_dir = Path(args.out_dir).resolve() if getattr(args, "out_dir", "") else (repo / "docs" / "charts")
    audience = str(args.audience)
    kind = str(args.kind)
    theme_arg = str(args.theme)
    social = bool(getattr(args, "social", False))
    slug_arg = str(getattr(args, "slug", "") or "").strip()
    prof_arg = str(getattr(args, "profile", "") or "").strip() or None

    if not slug_arg and prof_arg is None and kind == "all" and theme_arg == "both" and not social:
        written = generate_repo_charts(repo, out_dir=out_dir, audience=audience)
    else:
        records = load_registry(repo)
        by_slug = {r.slug: r for r in records}
        if slug_arg:
            if slug_arg not in by_slug:
                raise ValueError(f"Unknown model slug '{slug_arg}'. Run `m2m list` to see available slugs.")
            slugs = [slug_arg]
        elif prof_arg:
            matched_slug = next(
                (r.slug for r in records if any(p.get("profile_id") == prof_arg for p in r.profiles)),
                None,
            )
            if not matched_slug:
                raise ValueError(f"Profile '{prof_arg}' not found in any active model.")
            slugs = [matched_slug]
        else:
            slugs = sorted(by_slug)

        if prof_arg and kind not in ("all", "waterfall"):
            raise ValueError("--profile only applies when --kind is 'waterfall' or 'all'.")

        kinds = ("waterfall", "pareto", "scaling") if kind == "all" else (kind,)
        themes = ("light", "dark") if theme_arg == "both" else (theme_arg,)
        out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        soc_suffix = "-social" if social else ""

        for sl in slugs:
            for kd in kinds:
                for th in themes:
                    if kd == "waterfall":
                        svg = render_attribution_waterfall_svg(
                            repo, sl, prof_arg, audience=audience, theme=th, social=social
                        )
                        stem = f"attribution-waterfall{f'-{prof_arg}' if (prof_arg and audience == 'oss') else ''}{soc_suffix}-{th}.svg"
                        rel = Path(sl) / stem if (audience == "oss" and not social) else Path(f"{sl}-waterfall{soc_suffix}-{th}.svg")
                    elif kd == "pareto":
                        svg = render_pareto_and_context_svg(
                            repo, sl, audience=audience, theme=th, social=social
                        )
                        rel = (
                            Path(sl) / f"pareto-and-context-{th}.svg"
                            if (audience == "oss" and not social)
                            else Path(f"{sl}-pareto{soc_suffix}-{th}.svg")
                        )
                    else:
                        svg = render_silicon_scaling_svg(
                            repo, sl, audience=audience, theme=th, social=social
                        )
                        rel = (
                            Path(sl) / f"silicon-scaling-{th}.svg"
                            if (audience == "oss" and not social)
                            else Path(f"{sl}-scaling{soc_suffix}-{th}.svg")
                        )
                    dest = out_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(svg if svg.endswith("\n") else svg + "\n", encoding="utf-8", newline="\n")
                    written.append(dest)

    if getattr(args, "png", False):
        png_paths: list[Path] = []
        for svg_p in written:
            png_p = svg_p.with_suffix(".png")
            png_p.write_bytes(render_svg_to_png_bytes(svg_p.read_text(encoding="utf-8")))
            png_paths.append(png_p)
        print(f"Generated {len(written)} SVG datasheet(s) and {len(png_paths)} PNG(s) in {out_dir}")
    else:
        print(f"Generated {len(written)} SVG datasheet(s) in {out_dir}")
    return 0


def cmd_deploy(args: argparse.Namespace) -> int:
    from .mcp_server import call_tool_impl, parse_profile_override

    profile_override = None
    recipe_file = str(getattr(args, "recipe_file", "") or "").strip()
    recipe_stdin = bool(getattr(args, "recipe_stdin", False))
    if recipe_file and recipe_stdin:
        raise ValueError("Cannot pass both --recipe-file and --recipe-stdin.")
    if recipe_file:
        rpath = Path(os.path.expanduser(recipe_file)).resolve()
        if not rpath.is_file():
            raise ValueError(f"Recipe file not found: {rpath}")
        profile_override = parse_profile_override(
            rpath.read_text(encoding="utf-8"),
            args.slug,
            args.profile or None,
        )
    elif recipe_stdin:
        raw_stdin = sys.stdin.read(1024 * 1024 + 1)
        if not raw_stdin.strip():
            raise RecipeError("invalid_response", "stdin 未提供配方 JSON，已停止操作。")
        profile_override = parse_profile_override(raw_stdin, args.slug, args.profile or None)

    temp_key_set = False
    if profile_override is None and not os.environ.get(KEY_ENV) and sys.stdin.isatty():
        env_lang = (os.environ.get("LC_ALL") or os.environ.get("LANG") or "").lower()
        is_zh = bool(args.cn) or env_lang.startswith("zh")
        print(
            f"\n获取具体部署配方需个人 API Key（打开 {ACCOUNT_URL} 登录即可复制，输入隐藏不落盘）："
            if is_zh
            else f"\nSign in at {ACCOUNT_URL} to copy your personal API key (input is hidden and not saved):",
            file=sys.stderr,
        )
        entered = getpass.getpass("Model2Metal API Key [Enter to cancel]: ").strip()
        if not entered:
            return 0
        os.environ[KEY_ENV] = entered
        temp_key_set = True

    local_weights = bool(getattr(args, "local_weights", False))
    explicit_usage_mode = getattr(args, "usage_mode", None)
    eff_usage_mode = str(explicit_usage_mode or "copilot").strip().lower()
    req_headroom_tier = getattr(args, "headroom_tier", None) or None
    runner_script = ""
    try:
        dl_args: dict = {
            "slug": args.slug,
            "dest_dir": args.dest,
            "use_cn_mirror": args.cn,
            "execute": not args.dry_run,
            "skip_main_download": local_weights,
        }
        if explicit_usage_mode is not None:
            dl_args["usage_mode"] = eff_usage_mode
        if req_headroom_tier is not None:
            dl_args["headroom_tier"] = req_headroom_tier
        if profile_override is not None:
            dl_args["profile_override"] = profile_override
        if getattr(args, "macos", ""):
            dl_args["macos_version"] = args.macos
        if args.ram:
            dl_args["ram_gb"] = args.ram
        if args.chip:
            dl_args["chip"] = args.chip
        if args.profile:
            dl_args["profile_id"] = args.profile

        # Check engine installation before execution; only install when explicitly authorized via --install-engine
        if not args.dry_run and args.install_engine:
            preview = call_tool_impl("m2m_download_model", {**dl_args, "execute": False})
            if preview.get("error"):
                print(json.dumps(preview, indent=2, ensure_ascii=False))
                return 2
            if not local_weights and (preview.get("disk_check") or {}).get("status") == "insufficient":
                raise ValueError(preview["disk_check"]["warning"])
            dl_args["profile_id"] = preview["profile_id"]
            if not preview.get("engine_installed"):
                icmd = (preview.get("install_guide") or {}).get("install_cmd")
                if icmd:
                    print(f"[Model2Metal] Installing required engine: {icmd}", file=sys.stderr)
                    subprocess.check_call(icmd, shell=True, env=child_env(), stdin=subprocess.DEVNULL)

        dl_res = call_tool_impl("m2m_download_model", dl_args)
        for adj in dl_res.get("runtime_adjustments") or []:
            if adj.get("flag") == "headroom_tier_fallback" or adj.get("warning"):
                print(
                    f"[Model2Metal Warning · {adj.get('flag')}] {adj.get('reason') or adj.get('adjusted')}",
                    file=sys.stderr,
                )
        print(json.dumps(dl_res, indent=2, ensure_ascii=False))
        if dl_res.get("error"):
            return 2
        if not args.dry_run and not local_weights and (dl_res.get("disk_check") or {}).get("status") == "insufficient":
            raise ValueError(dl_res["disk_check"]["warning"])

        dest_dir = dl_res.get("dest_dir") or args.dest or f"~/Models/{args.slug}"
        if not args.dry_run:
            setup_args: dict = {
                "slug": args.slug,
                "model_dir": dest_dir,
                "use_cn_mirror": args.cn,
            }
            if explicit_usage_mode is not None:
                setup_args["usage_mode"] = eff_usage_mode
            resolved_ht = req_headroom_tier
            if (
                resolved_ht is None
                and eff_usage_mode == "copilot"
                and dl_res.get("fallback_from_copilot")
                and dl_res.get("headroom_tier") == "solo_desktop"
            ):
                resolved_ht = "solo_desktop"
            if resolved_ht is not None:
                setup_args["headroom_tier"] = resolved_ht
            if profile_override is not None:
                setup_args["profile_override"] = profile_override
            if getattr(args, "macos", ""):
                setup_args["macos_version"] = args.macos
            if dl_res.get("profile_id"):
                setup_args["profile_id"] = dl_res["profile_id"]
            if args.ram:
                setup_args["ram_gb"] = args.ram
            if args.chip:
                setup_args["chip"] = args.chip
            setup_res = call_tool_impl("m2m_setup_optimized_runner", setup_args)
            print(json.dumps(setup_res, indent=2, ensure_ascii=False))
            if setup_res.get("error"):
                return 2
            runner_script = str(setup_res.get("run_script") or "")
    finally:
        if temp_key_set:
            os.environ.pop(KEY_ENV, None)

    if not args.dry_run and getattr(args, "start", False) and runner_script:
        return subprocess.call(["bash", runner_script], env=child_env())
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    model_dir = Path(os.path.expanduser(args.dest or f"~/Models/{args.slug}")).resolve()
    runner = model_dir / "run_m2m_optimized.sh"
    if not runner.is_file():
        print(
            f"Runner script not found at {runner}. Run `m2m deploy {args.slug}{' --cn' if args.cn else ''}` first.",
            file=sys.stderr,
        )
        return 1
    env = child_env()
    if getattr(args, "prompt", None):
        env["M2M_PROMPT"] = args.prompt
    return subprocess.call(["bash", str(runner)], env=env)


def _prompt_input(prompt_text: str, default: str = "") -> str:
    try:
        raw = input(prompt_text).strip()
        return raw if raw else default
    except EOFError:
        return default


def cmd_quickstart(args: argparse.Namespace) -> int:
    from .mcp_server import _free_disk_gb_for_path, call_tool_impl, resolve_target_hardware

    ctx = resolve_target_hardware({
        "ram_gb": args.ram,
        "chip": args.chip,
        "macos_version": getattr(args, "macos", ""),
    }, detect_hardware())
    if getattr(args, "start", False) and not args.dry_run and (
        ctx["simulating_other_host"] or args.macos or ctx["hw"].os_name != "Darwin"
    ):
        raise ValueError("Run on the actual Mac without system overrides to start.")
    if not ctx["ram_gb"]:
        raise ValueError("Cannot detect unified memory. Pass --ram <GB> (e.g. --chip m4 --ram 16).")
    hw, ram, chip_fam = ctx["hw"], int(ctx["ram_gb"]), ctx["chip_family"]
    eff_macos = ctx["macos_version"]

    lang_arg = args.lang
    if lang_arg == "auto":
        env_lang = (os.environ.get("LC_ALL") or os.environ.get("LANG") or "").lower()
        is_zh = args.cn or env_lang.startswith("zh")
    else:
        is_zh = lang_arg == "zh"

    if getattr(args, "profile", None) and not getattr(args, "slug", None):
        raise ValueError("--profile requires --slug.")

    explicit_usage_mode = getattr(args, "usage_mode", None)
    usage_mode = str(explicit_usage_mode or "copilot").strip().lower()
    eff_headroom_tier = getattr(args, "headroom_tier", None) or None

    use_local_weights = bool(getattr(args, "local_weights", False))
    explicit_dest = Path(os.path.expanduser(str(args.dest))).resolve() if getattr(args, "dest", "") else None
    dest_root = explicit_dest.parent if explicit_dest else Path(os.path.expanduser(args.dest_root)).resolve()
    free_disk = _free_disk_gb_for_path(explicit_dest or dest_root) if not ctx["simulating_other_host"] else ctx["free_disk_gb"]
    eff_free_disk_for_filter = None if use_local_weights else free_disk
    engines = detect_installed_engines()
    records = load_registry()

    chip_display = f"{hw.chip}" if not args.chip else f"{args.chip} (simulated)"
    if is_zh:
        print("=" * 68)
        print("  ⚡ Model2Metal 一键交互部署向导（Pomavia Lab 真机实测认证）")
        print("=" * 68)
        print(f"  本机芯片   : {chip_display}" + (f" [{chip_fam}]" if chip_fam else ""))
        print(f"  统一内存   : {ram} GB")
        print(f"  macOS / 盘 : macOS {eff_macos or hw.macos_version} | 可用磁盘 {free_disk or hw.free_disk_gb} GB")
        inst_list = [k for k, v in engines.items() if v]
        print(f"  已装引擎   : {', '.join(inst_list) if inst_list else '暂未检测到（下一步会给出 1 行安装命令）'}")
        print("-" * 68)
    else:
        print("=" * 68)
        print("  ⚡ Model2Metal Interactive Quickstart (Pomavia Lab Verified)")
        print("=" * 68)
        print(f"  Chip       : {chip_display}" + (f" [{chip_fam}]" if chip_fam else ""))
        print(f"  Memory     : {ram} GB")
        print(f"  macOS/Disk : macOS {eff_macos or hw.macos_version} | {free_disk or hw.free_disk_gb} GB free")
        inst_list = [k for k, v in engines.items() if v]
        print(f"  Engines    : {', '.join(inst_list) if inst_list else '(none detected yet)'}")
        print("-" * 68)

    if getattr(args, "slug", None):
        rec = next((r for r in records if r.slug == args.slug), None)
        if not rec:
            raise ValueError(f"Unknown model '{args.slug}'. Run m2m list.")
        if getattr(args, "profile", None):
            prof = next((p for p in rec.profiles if p["profile_id"] == args.profile), None)
            if not prof:
                raise ValueError(f"Unknown profile '{args.profile}' for {rec.slug}.")
            chk = check_profile_compatibility(prof, ram_gb=ram, chip_family=chip_fam, macos_version=eff_macos, free_disk_gb=eff_free_disk_for_filter)
            if not chk["compatible"]:
                raise ValueError(" ".join(chk["incompatible_reasons"]))
            if not use_local_weights and chk["disk_status"] == "insufficient":
                raise ValueError(chk["disk_warning"])
            if usage_mode == "copilot" and chk["requires_sudo"] and (explicit_usage_mode is not None or eff_headroom_tier is not None or ram <= 24):
                raise ValueError(
                    f"Profile '{prof['profile_id']}' requires sudo sysctl tuning and cannot run in copilot mode. "
                    "Pass --usage-mode dedicated to override."
                )
            if usage_mode == "copilot" and eff_headroom_tier is None and not chk["requires_sudo"]:
                plan_chk = resolve_effective_execution_plan(
                    rec.category, rec.meta, prof, ram_gb=ram, requested_usage_mode="copilot", allow_manual_fallback_ctx=True
                )
                if plan_chk["effective_headroom_tier"] == "solo_desktop" and plan_chk["within_authorized_budget"]:
                    eff_headroom_tier = "solo_desktop"
        else:
            cands = rec.recommended_profiles(
                ram_gb=ram,
                chip_family=chip_fam,
                macos_version=eff_macos,
                free_disk_gb=eff_free_disk_for_filter,
                priority=getattr(args, "priority", "balanced"),
                gpu_cores=ctx["gpu_cores"],
                chassis=ctx["chassis"],
                mac_slug=ctx["mac_slug"],
                usage_mode=usage_mode,
                target_headroom_tier=eff_headroom_tier,
            )
            if not cands:
                raise ValueError("No compatible daily profile for this Mac / macOS. Try m2m recommend.")
            prof = cands[0]
            if usage_mode == "copilot" and eff_headroom_tier is None and not get_profile_requirements(prof)["requires_sudo"]:
                plan_chk = resolve_effective_execution_plan(
                    rec.category, rec.meta, prof, ram_gb=ram, requested_usage_mode="copilot", allow_manual_fallback_ctx=True
                )
                if plan_chk["effective_headroom_tier"] == "solo_desktop" and plan_chk["within_authorized_budget"]:
                    eff_headroom_tier = "solo_desktop"
        selected = {"slug": rec.slug, "name": rec.name, "profile_id": prof["profile_id"], "category": rec.category}
    else:
        picks = recommend_top_picks_for_host(
            records,
            ram_gb=ram,
            chip_family=chip_fam,
            macos_version=eff_macos,
            free_disk_gb=eff_free_disk_for_filter,
            priority=getattr(args, "priority", "balanced"),
            gpu_cores=ctx["gpu_cores"],
            chassis=ctx["chassis"],
            mac_slug=ctx["mac_slug"],
            usage_mode=usage_mode,
        )
        print("  👑 为这台 Mac 精选的抄作业首选（直接输入编号开始）：" if is_zh else "  👑 Curated Best Picks for Your Mac:")
        if not picks:
            msg = f"暂未找到适配 {ram} GB 内存与当前系统/磁盘的日用模型。" if is_zh else f"No daily models fit {ram} GB RAM / current macOS & disk."
            print(f"  {msg}")
            return 1

        for idx, pk in enumerate(picks, start=1):
            badge = pk["badge_zh"] if is_zh else pk["badge_en"]
            reason = pk["reason_zh"] if is_zh else pk["reason_en"]
            sp = f" · 快 {pk['speedup']:.2f}× (vs {pk['baseline_short_label']})" if (is_zh and pk.get("speedup") and pk.get("baseline_short_label")) else (
                f" · {pk['speedup']:.2f}x vs {pk['baseline_short_label']}" if (pk.get("speedup") and pk.get("baseline_short_label")) else ""
            )
            disk_txt = f" | 磁盘 ~{pk.get('disk_gb') or '—'} GB" if is_zh else f" | Disk ~{pk.get('disk_gb') or '—'} GB"
            print(f"  [{idx}] {badge}: {pk['name']} ({pk['slug']})")
            print(f"      实测 {pk['headline_metric']}{sp} | 显存 {pk.get('peak_wired_gb') or '—'} GB{disk_txt}" if is_zh else f"      Measured {pk['headline_metric']}{sp} | Peak {pk.get('peak_wired_gb') or '—'} GB{disk_txt}")
            print(f"      {reason}")

        print()
        choice_prompt = (
            f"请选择要部署的模型编号 [1-{len(picks)}，默认 1，输入 q 退出]: "
            if is_zh
            else f"Select a model [1-{len(picks)}, default 1, 'q' to quit]: "
        )
        raw_choice = _prompt_input(choice_prompt, default="1")
        if raw_choice.lower() in ("q", "quit", "exit"):
            return 0
        try:
            idx = int(raw_choice)
            if not (1 <= idx <= len(picks)):
                raise ValueError()
        except ValueError:
            idx = 1
        selected = picks[idx - 1]
        if (
            usage_mode == "copilot"
            and eff_headroom_tier is None
            and (selected.get("fallback_from_copilot") or selected.get("headroom_tier") == "solo_desktop")
            and not selected.get("requires_sudo")
        ):
            eff_headroom_tier = "solo_desktop"

    slug = selected["slug"]
    model_dir = explicit_dest if explicit_dest is not None else (dest_root / slug)

    temp_key_set = False
    if not os.environ.get(KEY_ENV) and sys.stdin.isatty():
        print(
            f"\n获取具体部署配方需个人 API Key（打开 {ACCOUNT_URL} 登录即可复制，输入隐藏不落盘）："
            if is_zh
            else f"\nSign in at {ACCOUNT_URL} to copy your personal API key (input is hidden and not saved):"
        )
        entered = getpass.getpass("Model2Metal API Key [Enter to cancel]: ").strip()
        if not entered:
            return 0
        os.environ[KEY_ENV] = entered
        temp_key_set = True

    try:
        common_args = {
            "slug": slug,
            "ram_gb": ram,
            **({"chip": chip_fam} if chip_fam else {}),
            **({"macos_version": eff_macos} if eff_macos else {}),
            **({"usage_mode": usage_mode} if (explicit_usage_mode is not None or eff_headroom_tier is not None) else {}),
            **({"headroom_tier": eff_headroom_tier} if eff_headroom_tier is not None else {}),
            "profile_id": selected["profile_id"],
            "use_cn_mirror": args.cn,
        }
        dl_common_args = {**common_args, "skip_main_download": use_local_weights}
        preview = call_tool_impl("m2m_download_model", {**dl_common_args, "dest_dir": str(model_dir), "execute": False})
        if preview.get("error"):
            raise ValueError(preview["error"])
        guide = preview.get("install_guide") or {}
        usage = preview.get("post_start_usage") or post_start_usage(
            preview.get("engine_id", "omlx"), slug, selected["category"], model_dir=model_dir
        )

        print()
        if is_zh:
            print(f"--- 已锁定配置: {selected['name']} / {selected['profile_id']} ---")
            print(f"  推理引擎 : {preview.get('engine')} ({'已安装 ✅' if preview.get('engine_installed') else '未安装 ⚠️'})")
            if guide.get("macos_warning"):
                print(f"  系统提示 : {guide['macos_warning']}")
            if not preview.get("engine_installed"):
                print(f"  1 行安装 : {guide.get('install_cmd')}")
                print(f"  说明     : {guide.get('notes_zh')}")
            if preview.get("weight_access") == "gated":
                print(f"  上游协议 : 请先在 Hugging Face 同意该模型许可协议并在本地登录 ({preview.get('huggingface_url')})")
            if use_local_weights:
                print(f"  权重策略 : local-weights (复用本地权重) -> {model_dir}")
            else:
                print(f"  权重策略 : {preview.get('weight_strategy')} -> {preview.get('splash_model_spec') or preview.get('ckpt_file') or preview.get('hf_repo')}")
        else:
            print(f"--- Selected: {selected['name']} / {selected['profile_id']} ---")
            print(f"  Engine   : {preview.get('engine')} ({'installed' if preview.get('engine_installed') else 'not installed'})")
            if guide.get("macos_warning"):
                print(f"  macOS    : {guide['macos_warning']}")
            if not preview.get("engine_installed"):
                print(f"  Install  : {guide.get('install_cmd')}")
                print(f"  Notes    : {guide.get('notes_en')}")
            if preview.get("weight_access") == "gated":
                print(f"  License  : Accept the upstream license on Hugging Face first ({preview.get('huggingface_url')})")
            if use_local_weights:
                print(f"  Weights  : local-weights (reusing existing files) -> {model_dir}")
            else:
                print(f"  Weights  : {preview.get('weight_strategy')} -> {preview.get('splash_model_spec') or preview.get('ckpt_file') or preview.get('hf_repo')}")

        if preview.get("disk_check"):
            check = preview["disk_check"]
            print("  磁盘需求" if is_zh else "  Disk required", check.get("required_gb"), "GB",
                  check.get("status", ""), check.get("warning") or "")
        for adj in preview.get("runtime_adjustments") or []:
            if adj.get("flag") == "headroom_tier_fallback" or adj.get("warning"):
                lbl = "  内存余量提示" if is_zh else "  Headroom Warning"
                print(f"{lbl} [{adj.get('flag')}]: {adj.get('reason') or adj.get('adjusted')}")
        if args.dry_run:
            print()
            print(
                f"[Dry-Run] 预览启动命令: {preview.get('launch_cmd')}"
                if is_zh
                else f"[Dry-Run] Preview launch command: {preview.get('launch_cmd')}"
            )
            print(f"[Dry-Run] Verify: {usage.get('verify_cmd')}")
            return 0

        if not use_local_weights and (preview.get("disk_check") or {}).get("status") == "insufficient":
            raise ValueError(preview["disk_check"]["warning"])

        if not preview.get("engine_installed"):
            ans_inst = _prompt_input(
                "是否现在执行上述命令安装推理引擎？[y/N]: " if is_zh else "Run engine install command now? [y/N]: ",
                default="n",
            )
            if ans_inst.lower() in ("y", "yes"):
                subprocess.check_call(str(guide["install_cmd"]), shell=True, env=child_env())
            else:
                print(
                    f"  已跳过自动安装，请稍后手动运行: {guide.get('install_cmd')}"
                    if is_zh
                    else f"  Skipped engine install. Run later: {guide.get('install_cmd')}"
                )

        ans_setup = _prompt_input(
            f"是否生成优化启动脚本至 {model_dir}？[Y/n]: "
            if is_zh
            else f"Generate optimized runner script in {model_dir}? [Y/n]: ",
            default="y",
        )
        if ans_setup.lower() in ("n", "no"):
            return 0

        if use_local_weights:
            dl_res = call_tool_impl("m2m_download_model", {**dl_common_args, "dest_dir": str(model_dir), "execute": True})
            if dl_res.get("error"):
                raise ValueError(dl_res["error"])
        elif preview.get("weight_strategy") == "hf-profile-repo":
            ans_dl = _prompt_input(
                f"是否立即拉取权重 ({preview.get('hf_repo')})？[y/N]: "
                if is_zh
                else f"Download weights ({preview.get('hf_repo')}) now? [y/N]: ",
                default="n",
            )
            if ans_dl.lower() in ("y", "yes"):
                dl_res = call_tool_impl("m2m_download_model", {**dl_common_args, "dest_dir": str(model_dir), "execute": True})
                if dl_res.get("error"):
                    raise ValueError(dl_res["error"])
        else:
            dl_res = call_tool_impl("m2m_download_model", {**dl_common_args, "dest_dir": str(model_dir), "execute": True})
            if dl_res.get("error"):
                raise ValueError(dl_res["error"])

        setup_res = call_tool_impl("m2m_setup_optimized_runner", {**common_args, "model_dir": str(model_dir)})
        if setup_res.get("error"):
            raise ValueError(setup_res["error"])
    finally:
        if temp_key_set:
            os.environ.pop(KEY_ENV, None)

    print()
    if is_zh:
        print("已生成启动脚本，尚未验证输出。")
        print(f"  1. 启动模型 : bash {setup_res['run_script']}")
        if usage.get("api_base_url"):
            print(f"  2. 客户端连接: {usage['clients_zh']}")
            print(f"  3. 试聊/验速 : m2m chat --url {usage['api_base_url']}  或  {usage['verify_cmd']}")
        else:
            print(f"  2. 查看产物 : {usage['clients_zh']}")
    else:
        print("Runner prepared. Output has not been verified yet.")
        print(f"  1. Launch   : bash {setup_res['run_script']}")
        if usage.get("api_base_url"):
            print(f"  2. Connect  : {usage['clients_en']}")
            print(f"  3. Chat/Test: m2m chat --url {usage['api_base_url']}  or  {usage['verify_cmd']}")
        else:
            print(f"  2. Preview  : {usage['clients_en']}")
    if getattr(args, "start", False):
        from .first_run import first_run

        question = ("现在启动并验证首次输出？首次启动可能下载权重。[y/N] " if is_zh else
                    "Start and check first output? First launch may download weights. [y/N] ")
        if _prompt_input(question, default="n").lower() in ("y", "yes"):
            first_run(Path(setup_res["run_script"]), setup_res.get("post_start_usage") or usage, slug, is_zh)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    return chat_local(args.url, args.model, args.message, args.timeout)


def cmd_verify(args: argparse.Namespace) -> int:
    from .mcp_server import resolve_target_hardware

    ctx = resolve_target_hardware({"ram_gb": args.ram, "chip": args.chip}, detect_hardware())
    try:
        res = verify_local_endpoint(
            args.slug,
            url=args.url,
            model=args.model,
            profile_id=getattr(args, "profile", "") or None,
            max_tokens=args.max_tokens,
            ram_gb=ctx["ram_gb"],
            chip_family=ctx["chip_family"],
            gpu_cores=ctx["gpu_cores"],
            macos_version=ctx["macos_version"],
            timeout=args.timeout,
            allow_remote=True,
        )
    except ValueError as exc:
        msg = str(exc)
        print(msg, file=sys.stderr)
        return 2 if "image" in msg or "video" in msg else 1

    if not res.get("ok"):
        print(f"[Verify] {res.get('error', 'Verification failed.')}", file=sys.stderr)
        for tip in res.get("suggestions") or []:
            print(tip, file=sys.stderr)
        return 1

    print(f"=== ⚡ Model2Metal Live Speed Verification: {res['name']} ===")
    print(f"Endpoint        : {res['endpoint']} (model: {res['model_id']})")
    print(f"Generated       : {res['tokens']} tokens | TTFT: {res['ttft_ms']:.0f} ms | Live Decode: {res['live_decode_tok_s']:.1f} tok/s")
    print(f"Reference Tier  : {res['reference_profile_id']} ({res['reference_chip']} / {res['reference_ram_gb']} GB)")
    if res.get("baseline_tok_s") and res.get("live_vs_baseline_x"):
        print(f"Out-of-Box Base : {res['baseline_tok_s']:.1f} tok/s ({res.get('baseline_label') or 'Stock'}) -> Your Mac is {res['live_vs_baseline_x']:.2f}x faster!")
    if res.get("lab_target_tok_s") and res.get("pct_of_lab_target") is not None:
        print(f"Pomavia Target  : {res['lab_target_tok_s']:.1f} tok/s (Your run: {res['pct_of_lab_target']:.1f}% of lab reference | {res['verdict']})")
    for tip in res.get("suggestions") or []:
        print(f"Hint            : {tip}")
    return 0


def cmd_challenge(args: argparse.Namespace) -> int:
    import re
    from datetime import datetime, timezone
    import yaml

    repo = find_repo_root()
    records = {r.slug: r for r in load_registry(repo)}
    rec = records.get(args.slug)
    if not rec:
        print(f"Unknown model slug '{args.slug}'. Run `m2m list` to see available models.", file=sys.stderr)
        return 2

    hw = detect_hardware()
    chip = args.chip or (hw.chip if hw.chip and hw.chip != "unknown" else "Apple M5 Ultra (80-core GPU)")
    ram = args.ram or hw.ram_gb or rec.min_ram_gb
    handle = args.by if str(args.by).startswith("@") else f"@{args.by}"
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    cand_prec = infer_precision_tier({"quantization": args.quant})
    cand_sudo = bool(getattr(args, "sudo", False))
    norm_cand_chip = normalize_chip_family(chip)
    is_llm = rec.category in ("llm", "vlm")

    def _peer_perf_val(prof: dict) -> float:
        val = extract_headline_perf(rec.category, prof).get("value")
        if val is not None:
            return float(val)
        return 0.0 if is_llm else 99999.0

    # Match reigning champion within the 4D track: (chip_family, ram_gb, precision_tier, requires_sudo)
    peers = [
        p for p in rec.profiles
        if int(p.get("ram_gb", 0)) == ram
        and (not norm_cand_chip or normalize_chip_family(str(p.get("chip", ""))) == norm_cand_chip)
        and infer_precision_tier(p) == cand_prec
        and bool(get_profile_requirements(p)["requires_sudo"]) == cand_sudo
    ]
    ram_peers = [p for p in rec.profiles if int(p.get("ram_gb", 0)) == ram]
    if peers:
        reigning = max(peers, key=_peer_perf_val) if is_llm else min(peers, key=_peer_perf_val)
        prev_val = _peer_perf_val(reigning)
        prev_by = reigning.get("contributor", "@hiddendevj")
        prev_badge = extract_headline_perf(rec.category, reigning).get("spec_badge") or ""
        hint_val = prev_val
    else:
        reigning, prev_val, prev_by, prev_badge = None, 0.0, None, ""
        hint_val = _peer_perf_val(max(ram_peers, key=_peer_perf_val) if is_llm else min(ram_peers, key=_peer_perf_val)) if ram_peers else 0.0

    chip_slug = re.sub(r"[^a-z0-9]+", "-", chip.lower().replace("apple ", "").split("(")[0].strip()).strip("-")
    by_slug = re.sub(r"[^a-z0-9]+", "-", handle.lower().lstrip("@")).strip("-") or "comm"
    pid = f"{chip_slug}-{ram}g-{by_slug}"

    spec_ver = str(getattr(args, "spec_version", "1.0") or "1.0")
    if is_llm:
        tg = args.tg if args.tg > 0 else round(hint_val * 1.12, 1) if hint_val > 0 else 60.0
        pp = args.pp if args.pp > 0 else 2500.0
        if spec_ver in ("1.1", "2.0", "3.0"):
            metrics = {"pp_4k_tok_s": pp, "tg_avg_tok_s": tg}
        else:
            metrics = {"pp_4k_tok_s": pp, "tg_peak_tok_s": tg}
        beats = (reigning is None) or (tg > prev_val)
    else:
        gs = args.gen_s if args.gen_s > 0 else round(hint_val * 0.88, 2) if hint_val > 0 else 5.0
        metrics = {"resolution": "1024x1024", "steps": 4, "gen_s": gs}
        beats = (reigning is None) or (gs < prev_val)
    if args.wired > 0:
        metrics["peak_wired_gb"] = args.wired

    profile_doc = {
        "profile_id": pid,
        "chip": chip,
        "ram_gb": ram,
        "min_ram_gb": ram,
        "macos": hw.macos_version if hw.macos_version != "n/a" else "27.2",
        "engine": args.engine,
        "quantization": args.quant,
        "precision_tier": cand_prec,
        "requires_sudo": cand_sudo,
        "mode": "pure-ram",
        "recommended": bool(beats),
        "contributor": handle,
        "verified_by": "Pending Pomavia Lab",
        "verified_date": today,
        "metrics": metrics,
        "quality_check": {
            "passed": True,
            "summary": "3/3 deterministic reasoning/coding checks passed" if is_llm else "Visual typography & artifact check passed",
        },
        "recipe": {
            "launch_cmd": args.cmd_str or f"# Paste exact reproducible {args.engine} launch command here",
        },
    }
    if spec_ver != "1.0":
        profile_doc["bench_spec_version"] = spec_ver
    rf = compute_profile_roofline(rec.category, rec.meta, profile_doc)
    yaml_txt = yaml.safe_dump(profile_doc, sort_keys=False, allow_unicode=True)

    pt_short = _precision_short_label(profile_doc)
    track_label = f"{norm_cand_chip or chip} · {ram} GB · {pt_short} · {'sudo' if cand_sudo else 'zero-sudo'}"
    print(f"=== ⚡ Beat This Speed Challenge: {rec.name} ({track_label}) ===")
    if reigning:
        unit = "tok/s" if is_llm else "s"
        b_txt = f" [{prev_badge}]" if prev_badge else ""
        print(f"Current Record : {prev_val} {unit}{b_txt} (by {prev_by})")
    else:
        print(f"Current Record : Unclaimed track ({track_label})! First verified submission takes the crown.")
    print(f"Your Roofline  : {rf['primary_pct']}% ({rf['gate']})")
    print(f"Status         : {'🏆 ELIGIBLE TO CLAIM RECORD' if beats else 'ℹ️ Below reigning speed (adjust --tg / --gen-s)'}")
    print("Verification   : Pomavia Lab reproduces accepted PRs on bare-metal Apple Silicon -> permanent record in CONTRIBUTORS.md\n")
    target_rel = f"models/{rec.category}/{rec.slug}/profiles/{pid}.yaml"
    if args.write:
        out_p = repo / target_rel
        out_p.write_text(yaml_txt, encoding="utf-8")
        print(f"Wrote {out_p}")
    else:
        print(f"# Preview ({target_rel}) — pass --write to save directly:\n{yaml_txt}")
    print(f"Next steps:\n  m2m validate && m2m leaderboard && pytest\n  git checkout -b beat-{rec.slug}-{ram}g && git add {target_rel} LEADERBOARD.md MATRIX.md CONTRIBUTORS.md README.md README.zh-CN.md && gh pr create --fill")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="m2m", description="Model2Metal — Apple Silicon AI model optimization registry CLI.")
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("detect", help="Detect host Apple Silicon chip, RAM, wired memory limits, and installed engines.")

    st = sub.add_parser("sys-tune", help="Print safe macOS sysctl/pmset tuning commands.")
    st.add_argument("--ram", type=int, default=0, help="RAM tier in GB (defaults to detected RAM).")

    ls = sub.add_parser("list", help="List all models in the registry.")
    ls.add_argument("--category", choices=["llm", "vlm", "image", "video"])
    ls.add_argument("--json", action="store_true")
    ls.add_argument("--include-superseded", action="store_true", help="Include superseded historical profiles in counts.")

    rc = sub.add_parser("recommend", help="List matching models, benchmarks and profile IDs for a Mac chip, RAM & macOS version.")
    rc.add_argument("--ram", type=int, default=0, help="Target Unified Memory in GB.")
    rc.add_argument("--chip", default="", help="Target Apple Silicon chip family (e.g. m4-pro, m4, m5-ultra).")
    rc.add_argument("--macos", default="", help="Target macOS version (e.g. 15.3, 26.4, 27.2.1).")
    rc.add_argument("--priority", choices=["balanced", "quality", "speed", "long-context", "coding-agent"], default="balanced", help="Ranking preference.")
    rc.add_argument("--usage-mode", choices=["copilot", "dedicated"], default="copilot", help="Target host usage mode (default: copilot).")
    rc.add_argument("--headroom-tier", choices=["copilot", "solo_desktop"], default=None, help="Optional zero-sudo headroom tier override for copilot mode.")
    rc.add_argument("--category", choices=["llm", "vlm", "image", "video"])
    rc.add_argument("--free-disk", type=float, help="Available free disk space in GB for headroom checks.")
    rc.add_argument("--show-all", action="store_true", help="Also display skipped models with reasons.")

    sh = sub.add_parser("show", help="Fetch a verified recipe using the local MODEL2METAL_API_KEY.")
    sh.add_argument("--macos", default="", help="Target macOS version for profile lookup.")
    sh.add_argument("--profile", default="", help="Select a specific profile_id from m2m recommend.")
    sh.add_argument("--ram", type=int, default=0, help="Target unified memory in GB.")
    sh.add_argument("--chip", default="", help="Target Apple Silicon chip family.")
    sh.add_argument("--usage-mode", choices=["copilot", "dedicated"], default=None, help="Target host usage mode (default: copilot).")
    sh.add_argument("--headroom-tier", choices=["copilot", "solo_desktop"], default=None, help="Optional zero-sudo headroom tier override for copilot mode.")
    sh.add_argument("slug", help="Model slug (e.g. qwen4-35b-a3b, deepseek-v4.1-flash, minimax-h3).")

    vp = sub.add_parser("validate", help="Validate all model meta.yaml and profile YAML files.")
    vp.add_argument("--root", default="", help="Optional repository root override.")

    lb = sub.add_parser("leaderboard", help="Regenerate or check LEADERBOARD.md, MATRIX.md, CONTRIBUTORS.md & READMEs from profiles.")
    lb.add_argument("--check", action="store_true", help="Exit non-zero if LEADERBOARD.md, MATRIX.md, CONTRIBUTORS.md, README.md, or README.zh-CN.md is out of date.")
    lb.add_argument("--root", default="", help="Optional repository root override.")

    ct = sub.add_parser("charts", help="Generate Apple Silicon Lab Telemetry Datasheet vector SVG charts.")
    ct.add_argument("--slug", default="", help="Target model slug (defaults to all models when omitted).")
    ct.add_argument("--profile", default="", help="Optional specific profile_id for waterfall attribution.")
    ct.add_argument("--kind", choices=["all", "waterfall", "pareto", "scaling"], default="all", help="Datasheet chart kind.")
    ct.add_argument("--audience", choices=["oss", "site"], default="oss", help="Output boundary mode ('oss' full details vs 'site' 13-stage desensitized).")
    ct.add_argument("--theme", choices=["light", "dark", "both"], default="both", help="Color theme ('light', 'dark', or 'both').")
    ct.add_argument("--social", action="store_true", help="Render 1600x900 social share card viewBox.")
    ct.add_argument("--out-dir", default="", help="Output directory (defaults to <repo>/docs/charts).")
    ct.add_argument("--root", default="", help="Optional repository root override.")
    ct.add_argument("--png", action="store_true", help="Also rasterize PNG files via optional model2metal[charts] (resvg-py).")

    sub.add_parser("mcp", help="Start the Model2Metal MCP stdio server for local AI agents (WorkBuddy, Claude, Cursor, Trae, etc.).")

    dp = sub.add_parser("deploy", help="Hardware-aware download & optimal Apple Silicon runner generator.")
    dp.add_argument("slug", help="Model slug to deploy (e.g. qwen4-35b-a3b, qwen3.6-35b-a3b, gemma-4-26b-a4b, flux2-klein-4b).")
    dp.add_argument("--dest", default="", help="Destination directory (defaults to ~/Models/<slug>).")
    dp.add_argument("--chip", default="", help="Target Apple Silicon chip family (e.g. m4-pro, m4, m5-ultra).")
    dp.add_argument("--ram", type=int, default=0, help="Target Unified Memory in GB (defaults to detected RAM).")
    dp.add_argument("--macos", default="", help="Target macOS version (e.g. 15.6, 26.4).")
    dp.add_argument("--profile", default="", help="Optional specific profile_id override.")
    dp.add_argument("--usage-mode", choices=["copilot", "dedicated"], default=None, help="Target host usage mode (default: copilot).")
    dp.add_argument("--headroom-tier", choices=["copilot", "solo_desktop"], default=None, help="Optional zero-sudo headroom tier override for copilot mode.")
    dp.add_argument(
        "--local-weights",
        "--skip-download",
        dest="local_weights",
        action="store_true",
        help="Reuse pre-downloaded local weights in --dest; skip main weight download and disk-size block.",
    )
    dp_recipe = dp.add_mutually_exclusive_group()
    dp_recipe.add_argument("--recipe-file", default="", help="Path to a pre-authenticated single-model recipe JSON file (no API key required).")
    dp_recipe.add_argument("--recipe-stdin", action="store_true", help="Read a pre-authenticated single-model recipe JSON from stdin (no API key required).")
    dp.add_argument("--install-engine", action="store_true", help="Explicitly install missing inference engine before setup.")
    dp.add_argument("--cn", action="store_true", help="Use Mainland China high-speed Hugging Face & PyPI mirrors.")
    dp.add_argument("--start", action="store_true", help="Start the generated runner immediately after setup.")
    dp.add_argument("--dry-run", action="store_true", help="Preview hardware-matched plan without downloading weights or writing files.")

    qs = sub.add_parser("quickstart", help="Zero-config interactive Mac deployment wizard (no Cursor/Claude needed).")
    qs.add_argument("--slug", default="", help="Target model slug to deploy directly.")
    qs.add_argument("--profile", default="", help="Target profile_id to keep exact selection.")
    qs.add_argument("--priority", choices=["balanced", "quality", "speed", "long-context", "coding-agent"], default="balanced")
    qs.add_argument("--usage-mode", choices=["copilot", "dedicated"], default=None, help="Target host usage mode (default: copilot).")
    qs.add_argument("--headroom-tier", choices=["copilot", "solo_desktop"], default=None, help="Optional zero-sudo headroom tier override for copilot mode.")
    qs.add_argument("--cn", action="store_true", help="Enable Mainland China hf-mirror.com & PyPI mirror acceleration & Chinese UI.")
    qs.add_argument("--chip", default="", help="Override Apple Silicon chip family (e.g. m4-pro, m4, m5-ultra).")
    qs.add_argument("--ram", type=int, default=0, help="Override Unified Memory in GB.")
    qs.add_argument("--macos", default="", help="Override target macOS version.")
    qs.add_argument("--lang", choices=["auto", "zh", "en"], default="auto", help="Wizard language (auto/zh/en).")
    qs.add_argument("--dest", default="", help="Explicit destination directory for the selected model (overrides --dest-root/<slug>).")
    qs.add_argument("--dest-root", default="~/Models", help="Base directory for generated model runners (default: ~/Models).")
    qs.add_argument(
        "--local-weights",
        "--skip-download",
        dest="local_weights",
        action="store_true",
        help="Reuse pre-downloaded local weights in --dest / --dest-root/<slug>; skip main weight download.",
    )
    qs.add_argument("--start", action="store_true", help="Offer to start the prepared runner and verify a first reply or sample.")
    qs.add_argument("--dry-run", action="store_true", help="Preview recommended setup without installing or writing scripts.")

    chat = sub.add_parser("chat", help="Chat with a running local OpenAI-compatible server (/exit quits).")
    chat.add_argument("--url", default="http://127.0.0.1:8000/v1", help="Local API base URL.")
    chat.add_argument("--model", default="", help="Exact model ID if the server exposes multiple models.")
    chat.add_argument("--message", default="", help="Send a single prompt and exit.")
    chat.add_argument("--timeout", type=int, default=120, help="Request timeout in seconds.")

    vf = sub.add_parser("verify", help="10-second live speed verification against your running local OpenAI-compatible server.")
    vf.add_argument("slug", help="Model slug to compare against Pomavia Lab bare-metal target (e.g. qwen4-35b-a3b).")
    vf.add_argument("--url", default="http://127.0.0.1:8000/v1", help="Local OpenAI-compatible API base URL.")
    vf.add_argument("--profile", default="", help="Optional exact profile_id to compare against.")
    vf.add_argument("--model", default="", help="Optional explicit model ID for /chat/completions (auto-discovered from /models).")
    vf.add_argument("--max-tokens", type=int, default=128, help="Completion token budget for the speed test (default: 128).")
    vf.add_argument("--chip", default="", help="Target Apple Silicon chip family for reference lookup.")
    vf.add_argument("--ram", type=int, default=0, help="Target Unified Memory in GB for reference lookup.")
    vf.add_argument("--timeout", type=int, default=30, help="HTTP request timeout in seconds.")

    rn = sub.add_parser("run", help="Execute a model's generated `run_m2m_optimized.sh` runner.")
    rn.add_argument("slug", help="Model slug previously prepared with `m2m deploy` or `m2m quickstart`.")
    rn.add_argument("--prompt", default="", help="Custom prompt for supported local image/video runners.")
    rn.add_argument("--dest", default="", help="Model directory containing run_m2m_optimized.sh (defaults to ~/Models/<slug>).")
    rn.add_argument("--cn", action="store_true", help="Hint --cn if deploy command needs to be run first.")

    ch = sub.add_parser("challenge", help="'Beat This Speed' helper: compare your run against the reigning record & scaffold a PR profile YAML.")
    ch.add_argument("slug", help="Model slug to challenge (e.g. glm-5.3, gemma-4-26b-a4b, wan2.2-t2v-a14b).")
    ch.add_argument("--by", default="@your-github", help="Your GitHub handle for leaderboard attribution (e.g. @alice).")
    ch.add_argument("--chip", default="", help="Apple Silicon chip (defaults to auto-detected host chip).")
    ch.add_argument("--ram", type=int, default=0, help="Mac Unified Memory in GB (defaults to auto-detected RAM or 256).")
    ch.add_argument("--tg", type=float, default=0.0, help="Measured LLM decode tok/s.")
    ch.add_argument("--pp", type=float, default=0.0, help="Measured LLM prefill tok/s (@4K/16K).")
    ch.add_argument("--gen-s", type=float, default=0.0, help="Measured warm Image/Video generation seconds.")
    ch.add_argument("--wired", type=float, default=0.0, help="Measured peak wired memory in GB.")
    ch.add_argument("--engine", default="oMLX 0.8.3", help="Inference engine & version.")
    ch.add_argument("--quant", default="MLX 4-bit", help="Quantization / precision label.")
    ch.add_argument("--sudo", action="store_true", help="Mark candidate as requiring sudo sysctl Metal limit tuning.")
    ch.add_argument("--spec-version", choices=["1.0", "1.1", "2.0", "3.0"], default="1.0", help="Benchmark spec generation.")
    ch.add_argument("--cmd-str", default="", help="Exact reproducible launch command or omlx-recipe.")
    ch.add_argument("--write", action="store_true", help="Write the generated profile YAML into models/<cat>/<slug>/profiles/.")

    if hasattr(_bench_mod, "register_bench_subparser"):
        _bench_mod.register_bench_subparser(sub)
    register_certify_subparser(sub)

    for _sub_name, _sub_parser in sub.choices.items():
        _sub_parser.set_defaults(_m2m_top_cmd=_sub_name)

    a = ap.parse_args(argv)
    top_cmd = getattr(a, "_m2m_top_cmd", None) or a.cmd
    if top_cmd == "mcp":
        from .mcp_server import main as mcp_main
        return mcp_main()
    dispatch = {
        "detect": cmd_detect,
        "sys-tune": cmd_sys_tune,
        "list": cmd_list,
        "recommend": cmd_recommend,
        "show": cmd_show,
        "validate": cmd_validate,
        "leaderboard": cmd_leaderboard,
        "charts": cmd_charts,
        "deploy": cmd_deploy,
        "quickstart": cmd_quickstart,
        "verify": cmd_verify,
        "chat": cmd_chat,
        "run": cmd_run,
        "challenge": cmd_challenge,
        "certify": cmd_certify,
    }
    if hasattr(_bench_mod, "cmd_bench"):
        dispatch["bench"] = _bench_mod.cmd_bench
    elif top_cmd == "bench" and callable(getattr(a, "func", None)):
        dispatch["bench"] = a.func
    try:
        return dispatch[top_cmd](a)
    except (RecipeError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"Command failed (exit {exc.returncode}).", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
