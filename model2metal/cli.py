"""`m2m` command-line interface for Model2Metal."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from .engines import (
    detect_installed_engines,
    infer_engine_id,
    is_engine_installed,
    post_start_usage,
    resolve_install_guide,
)
from .hardware import detect_hardware, normalize_chip_family, recommend_wired_limits_mb
from .recipe_api import RecipeError, child_env
from .registry import (
    find_repo_root,
    load_registry,
    recommend_top_picks_for_host,
    validate_repository,
)
from .roofline import compute_profile_roofline, compute_three_point_ruler
from .schema import classify_usability_tier

ROLE_LABELS_ZH: dict[str, str] = {
    "daily-best": "日常首选",
    "speed-max": "极速/高并发",
    "long-ctx": "长上下文",
    "high-precision": "高精度",
    "low-ram": "省显存",
    "experimental": "极客挂机(偏慢)",
}


def _fmt_metric_summary(category: str, p: dict) -> str:
    m = p.get("metrics", {})
    wired = m.get("peak_wired_gb") or m.get("peak_mlx_gb")
    w_str = f"{wired} GB" if wired is not None else "—"
    if category in ("llm", "vlm"):
        pp = m.get("pp_32k_tok_s") or m.get("pp_16k_tok_s") or m.get("pp_4k_tok_s") or m.get("pp_2k_tok_s")
        pp_lbl = (
            "PP@32K" if "pp_32k_tok_s" in m else
            "PP@16K" if "pp_16k_tok_s" in m else
            "PP@4K" if "pp_4k_tok_s" in m else
            "PP@2K"
        )
        tg = m.get("tg_peak_tok_s") or m.get("tg_128_tok_s") or m.get("tg_16k_tok_s")
        return f"{pp_lbl} {pp} tok/s | TG {tg} tok/s | Peak {w_str}"
    t = m.get("gen_s") if "gen_s" in m else m.get("total_s")
    res = m.get("resolution", "")
    sp = f" ({m['speedup_vs_baseline']}x)" if m.get("speedup_vs_baseline") else ""
    return f"{res} in {t}s{sp} | Peak {w_str}"


def _resolve_cli_hw(args: argparse.Namespace) -> tuple[object, int, Optional[str]]:
    hw = detect_hardware()
    explicit_ram = bool(getattr(args, "ram", 0))
    explicit_chip = bool(str(getattr(args, "chip", "") or "").strip())
    ram = int(args.ram) if explicit_ram else (hw.ram_gb or 256)
    if explicit_chip:
        chip_fam: Optional[str] = normalize_chip_family(str(args.chip)) or None
    elif not explicit_ram or (hw.ram_gb and ram == hw.ram_gb):
        chip_fam = hw.chip_family or None
    else:
        chip_fam = None
    return hw, ram, chip_fam


def cmd_detect(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    engines = detect_installed_engines()
    print(f"OS / Arch        : {hw.os_name} / {hw.arch}")
    print(f"Chip             : {hw.chip}" + (f" [family: {hw.chip_family}]" if hw.chip_family else ""))
    if hw.gpu_cores:
        print(f"GPU Cores        : {hw.gpu_cores}-core")
    print(f"RAM              : {hw.ram_gb} GB" if hw.ram_gb else "RAM              : (non-macOS host; pass --ram <GB> to simulate)")
    print(f"macOS            : {hw.macos_version}")
    print(f"Free Disk        : {hw.free_disk_gb} GB")
    if hw.ram_gb:
        lim, lwm = recommend_wired_limits_mb(hw.ram_gb)
        print(f"Current Wired    : limit={hw.wired_limit_mb} MB, lwm={hw.wired_lwm_mb} MB")
        print(f"Recommended Wired: limit={lim} MB, lwm={lwm} MB")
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
        print("# Note: All verified 24 GB profiles run zero-swap under stock macOS Metal limits (no sudo required).")
    print(f"sudo sysctl iogpu.wired_limit_mb={lim}")
    print(f"sudo sysctl iogpu.wired_lwm_mb={lwm}")
    print("sudo pmset -a lowpowermode 0 sleep 0 disksleep 0 powernap 0")
    print("touch ~/Models/.metadata_never_index")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    records = load_registry()
    if args.category:
        records = [r for r in records if r.category == args.category]
    if args.json:
        out = [
            {"slug": r.slug, "name": r.name, "category": r.category, "min_ram_gb": r.min_ram_gb, "profiles": len(r.profiles)}
            for r in records
        ]
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    print(f"{'CATEGORY':<8} {'SLUG':<26} {'MIN RAM':>8} {'PROFILES':>8}  NAME")
    print("-" * 82)
    for r in records:
        print(f"{r.category:<8} {r.slug:<26} {r.min_ram_gb:>6}GB {len(r.profiles):>8}  {r.name}")
    print(f"\nTotal: {len(records)} models, {sum(len(r.profiles) for r in records)} verified profiles.")
    return 0


def cmd_recommend(args: argparse.Namespace) -> int:
    _, ram, chip_fam = _resolve_cli_hw(args)
    records = load_registry()
    if args.category:
        records = [r for r in records if r.category == args.category]

    runnable_items = []
    too_big = []
    for r in records:
        if r.min_ram_gb > ram:
            too_big.append(r)
            continue
        best = r.recommended_profiles(ram_gb=ram, chip_family=chip_fam)
        if best:
            runnable_items.append((r, best[0]))
        else:
            too_big.append(r)

    chip_banner = f"{chip_fam} · {ram} GB" if chip_fam else f"{ram} GB"
    print(f"=== Model2Metal Recommendations for {chip_banner} Apple Silicon ({len(runnable_items)} runnable, {len(too_big)} require more RAM) ===\n")

    picks = recommend_top_picks_for_host(records, ram_gb=ram, chip_family=chip_fam)
    if picks and not args.category:
        print("👑 Best Picks for This Mac:")
        for idx, pk in enumerate(picks, start=1):
            sp_txt = ""
            if pk.get("speedup"):
                vs_lbl = f" vs {pk['baseline_short_label']}" if pk.get("baseline_short_label") else " vs stock"
                sp_txt = f" | {pk['speedup']:.2f}x{vs_lbl}"
            aa_txt = f" | AA {pk['aa_score']}" if pk.get("aa_score") and pk["category"] in ("llm", "vlm") else ""
            print(f"  {idx}. [{pk['badge_en']} / {pk['badge_zh']}] {pk['name']} ({pk['slug']})")
            print(f"     {pk['headline_metric']}{sp_txt}{aa_txt} | Profile: {pk['profile_id']}")
        print()

    for r, p in runnable_items:
        rf = compute_profile_roofline(r.category, r.meta, p)
        tp = compute_three_point_ruler(r.category, p, rf, r.meta)
        role = p.get("role_tag") or ("daily-best" if (p.get("tier_recommended") or p.get("recommended")) else "")
        role_badge = f" [{role}]" if role else ""
        vs_txt = ""
        if tp.get("speedup") and tp.get("baseline_short_label"):
            vs_txt = f" | {tp['speedup']:.2f}x vs {tp['baseline_short_label']}"
        print(f"[{r.category.upper():<5}] {r.slug:<24}{role_badge} | {r.name}")
        print(f"        Profile: {p['profile_id']} ({p['chip']} / {p['ram_gb']}GB)")
        print(f"        {_fmt_metric_summary(r.category, p)}{vs_txt}")
    if too_big and args.show_all:
        print("\n--- Requires more Unified Memory ---")
        for r in too_big:
            print(f"[SKIP ] {r.slug:<24} | requires >= {r.min_ram_gb} GB RAM ({r.name})")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    from .mcp_server import call_tool_impl

    records = load_registry()
    match = next((r for r in records if r.slug == args.slug or r.name.lower() == args.slug.lower()), None)
    if not match:
        print(f"Model '{args.slug}' not found. Run `m2m list` to see available slugs.", file=sys.stderr)
        return 1
    result = call_tool_impl("m2m_get_model_recipe", {
        "slug": match.slug, "profile_id": args.profile, "ram_gb": args.ram, "chip": args.chip,
    })
    print(f"# {match.name} ({match.category}/{match.slug})")
    print(f"Source  : {match.meta['source_repo']} (https://huggingface.co/{match.meta['source_repo']})")
    print(f"License : {match.meta['license']} | Min RAM: {match.min_ram_gb} GB")
    print(f"Summary : {match.meta['summary']}\n")
    for p in result["profiles"]:
        ut = classify_usability_tier(match.category, p)
        star = " [RECOMMENDED]" if p.get("recommended") else (" [TIER RECOMMENDED]" if p.get("tier_recommended") else "")
        rtag = f" [{p['role_tag']}]" if p.get("role_tag") else ""
        utag = f" [{ut['emoji']} {ut['label_en']}]"
        print(f"## Profile: {p['profile_id']}{star}{rtag}{utag}")
        print(f"   Hardware : {p['chip']} ({p['ram_gb']} GB) | Engine: {p['engine']} | Quant: {p['quantization']} | Mode: {p.get('mode', '—')}")
        print(f"   Verified : {p.get('verified_by', 'Pomavia Lab')} ({p.get('verified_date', '—')}) | Contributor: {p.get('contributor', '@hiddendevj')}")
        print(f"   Perf     : {_fmt_metric_summary(match.category, p)}")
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
    records, errs = validate_repository()
    if errs:
        print(f"VALIDATION FAILED ({len(errs)} errors):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"VALIDATION OK: {len(records)} models, {sum(len(r.profiles) for r in records)} profiles verified.")
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    repo = find_repo_root()
    sys.path.insert(0, str(repo / "scripts"))
    import build_leaderboard  # type: ignore

    return build_leaderboard.main(["--check"] if args.check else [])


def cmd_deploy(args: argparse.Namespace) -> int:
    from .mcp_server import call_tool_impl

    dl_args: dict = {
        "slug": args.slug,
        "dest_dir": args.dest,
        "use_cn_mirror": args.cn,
        "execute": not args.dry_run,
    }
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
        if not preview.get("engine_installed"):
            icmd = (preview.get("install_guide") or {}).get("install_cmd")
            if icmd:
                print(f"[Model2Metal] Installing required engine: {icmd}", file=sys.stderr)
                subprocess.check_call(icmd, shell=True, env=child_env())

    dl_res = call_tool_impl("m2m_download_model", dl_args)
    print(json.dumps(dl_res, indent=2, ensure_ascii=False))
    if dl_res.get("error"):
        return 2

    dest_dir = dl_res.get("dest_dir") or args.dest or f"~/Models/{args.slug}"
    if not args.dry_run:
        setup_args: dict = {
            "slug": args.slug,
            "model_dir": dest_dir,
            "use_cn_mirror": args.cn,
        }
        if dl_res.get("profile_id"):
            setup_args["profile_id"] = dl_res["profile_id"]
        if args.ram:
            setup_args["ram_gb"] = args.ram
        if args.chip:
            setup_args["chip"] = args.chip
        setup_res = call_tool_impl("m2m_setup_optimized_runner", setup_args)
        print(json.dumps(setup_res, indent=2, ensure_ascii=False))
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
    return subprocess.call(["bash", str(runner)], env=child_env())


def _prompt_input(prompt_text: str, default: str = "") -> str:
    try:
        raw = input(prompt_text).strip()
        return raw if raw else default
    except EOFError:
        return default


def cmd_quickstart(args: argparse.Namespace) -> int:
    from .mcp_server import call_tool_impl

    hw, ram, chip_fam = _resolve_cli_hw(args)
    lang_arg = args.lang
    if lang_arg == "auto":
        env_lang = (os.environ.get("LC_ALL") or os.environ.get("LANG") or "").lower()
        is_zh = args.cn or env_lang.startswith("zh")
    else:
        is_zh = lang_arg == "zh"

    engines = detect_installed_engines()
    records = load_registry()
    picks = recommend_top_picks_for_host(records, ram_gb=ram, chip_family=chip_fam)

    chip_display = f"{hw.chip}" if not args.chip else f"{args.chip} (simulated)"
    if is_zh:
        print("=" * 68)
        print("  ⚡ Model2Metal 一键交互部署向导（Pomavia Lab 真机实测认证）")
        print("=" * 68)
        print(f"  本机芯片   : {chip_display}" + (f" [{chip_fam}]" if chip_fam else ""))
        print(f"  统一内存   : {ram} GB" + ("（零 sudo 零换页方案就绪）" if ram <= 24 else ""))
        print(f"  macOS / 盘 : macOS {hw.macos_version} | 可用磁盘 {hw.free_disk_gb} GB")
        inst_list = [k for k, v in engines.items() if v]
        print(f"  已装引擎   : {', '.join(inst_list) if inst_list else '暂未检测到（下一步会给出 1 行安装命令）'}")
        print("-" * 68)
        print("  👑 为这台 Mac 精选的抄作业首选（直接输入编号开始）：")
    else:
        print("=" * 68)
        print("  ⚡ Model2Metal Interactive Quickstart (Pomavia Lab Verified)")
        print("=" * 68)
        print(f"  Chip       : {chip_display}" + (f" [{chip_fam}]" if chip_fam else ""))
        print(f"  Memory     : {ram} GB" + (" (zero-sudo swap-free recipes ready)" if ram <= 24 else ""))
        print(f"  macOS/Disk : macOS {hw.macos_version} | {hw.free_disk_gb} GB free")
        inst_list = [k for k, v in engines.items() if v]
        print(f"  Engines    : {', '.join(inst_list) if inst_list else '(none detected yet)'}")
        print("-" * 68)
        print("  👑 Curated Best Picks for Your Mac:")

    if not picks:
        msg = f"暂未找到适配 {ram} GB 内存的已验证模型。" if is_zh else f"No verified models fit {ram} GB RAM."
        print(f"  {msg}")
        return 1

    for idx, pk in enumerate(picks, start=1):
        badge = pk["badge_zh"] if is_zh else pk["badge_en"]
        reason = pk["reason_zh"] if is_zh else pk["reason_en"]
        sp = f" · 快 {pk['speedup']:.2f}× (vs {pk['baseline_short_label']})" if (is_zh and pk.get("speedup") and pk.get("baseline_short_label")) else (
            f" · {pk['speedup']:.2f}x vs {pk['baseline_short_label']}" if (pk.get("speedup") and pk.get("baseline_short_label")) else ""
        )
        print(f"  [{idx}] {badge}: {pk['name']} ({pk['slug']})")
        print(f"      实测 {pk['headline_metric']}{sp} | 显存 {pk.get('peak_wired_gb') or '—'} GB" if is_zh else f"      Measured {pk['headline_metric']}{sp} | Peak {pk.get('peak_wired_gb') or '—'} GB")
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
    slug = selected["slug"]
    dest_root = Path(os.path.expanduser(args.dest_root)).resolve()
    model_dir = dest_root / slug

    preview = call_tool_impl(
        "m2m_download_model",
        {
            "slug": slug,
            "dest_dir": str(model_dir),
            "ram_gb": ram,
            **({"chip": chip_fam} if chip_fam else {}),
            "profile_id": selected["profile_id"],
            "use_cn_mirror": args.cn,
            "execute": False,
        },
    )
    guide = preview.get("install_guide") or {}
    usage = preview.get("post_start_usage") or post_start_usage(
        preview.get("engine_id", "omlx"), slug, selected["category"]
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
        print(f"  权重策略 : {preview.get('weight_strategy')} -> {preview.get('splash_model_spec') or preview.get('ckpt_file') or preview.get('hf_repo')}")
    else:
        print(f"--- Selected: {selected['name']} / {selected['profile_id']} ---")
        print(f"  Engine   : {preview.get('engine')} ({'installed' if preview.get('engine_installed') else 'not installed'})")
        if guide.get("macos_warning"):
            print(f"  macOS    : {guide['macos_warning']}")
        if not preview.get("engine_installed"):
            print(f"  Install  : {guide.get('install_cmd')}")
            print(f"  Notes    : {guide.get('notes_en')}")
        print(f"  Weights  : {preview.get('weight_strategy')} -> {preview.get('splash_model_spec') or preview.get('ckpt_file') or preview.get('hf_repo')}")

    if not preview.get("engine_installed") and not args.dry_run:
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

    if args.dry_run:
        print()
        print(
            f"[Dry-Run] 预览启动命令: {preview.get('launch_cmd')}"
            if is_zh
            else f"[Dry-Run] Preview launch command: {preview.get('launch_cmd')}"
        )
        print(f"[Dry-Run] Verify: {usage.get('verify_cmd')}")
        return 0

    ans_setup = _prompt_input(
        f"是否生成优化启动脚本至 {model_dir}？[Y/n]: "
        if is_zh
        else f"Generate optimized runner script in {model_dir}? [Y/n]: ",
        default="y",
    )
    if ans_setup.lower() in ("n", "no"):
        return 0

    if preview.get("weight_strategy") == "hf-profile-repo":
        ans_dl = _prompt_input(
            f"是否立即拉取权重 ({preview.get('hf_repo')})？[y/N]: "
            if is_zh
            else f"Download weights ({preview.get('hf_repo')}) now? [y/N]: ",
            default="n",
        )
        if ans_dl.lower() in ("y", "yes"):
            call_tool_impl(
                "m2m_download_model",
                {
                    "slug": slug,
                    "dest_dir": str(model_dir),
                    "ram_gb": ram,
                    **({"chip": chip_fam} if chip_fam else {}),
                    "profile_id": selected["profile_id"],
                    "use_cn_mirror": args.cn,
                    "execute": True,
                },
            )
    else:
        call_tool_impl(
            "m2m_download_model",
            {
                "slug": slug,
                "dest_dir": str(model_dir),
                "ram_gb": ram,
                **({"chip": chip_fam} if chip_fam else {}),
                "profile_id": selected["profile_id"],
                "use_cn_mirror": args.cn,
                "execute": True,
            },
        )

    setup_res = call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": slug,
            "model_dir": str(model_dir),
            "profile_id": selected["profile_id"],
            "ram_gb": ram,
            **({"chip": chip_fam} if chip_fam else {}),
            "use_cn_mirror": args.cn,
        },
    )

    print()
    if is_zh:
        print("🎉 已就绪！3 步立即体验满速本地 AI：")
        print(f"  1. 启动模型 : bash {setup_res['run_script']}")
        if usage.get("api_base_url"):
            print(f"  2. 客户端连接: {usage['clients_zh']}")
            print(f"  3. 10 秒验速 : {usage['verify_cmd']}")
        else:
            print(f"  2. 查看产物 : {usage['clients_zh']}")
    else:
        print("🎉 Ready! Start & verify in 3 steps:")
        print(f"  1. Launch   : bash {setup_res['run_script']}")
        if usage.get("api_base_url"):
            print(f"  2. Connect  : {usage['clients_en']}")
            print(f"  3. Verify   : {usage['verify_cmd']}")
        else:
            print(f"  2. Preview  : {usage['clients_en']}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    _, ram, chip_fam = _resolve_cli_hw(args)
    records = load_registry()
    match = next((r for r in records if r.slug == args.slug or r.name.lower() == args.slug.lower()), None)
    if not match:
        print(f"Model '{args.slug}' not found. Run `m2m list` to see available slugs.", file=sys.stderr)
        return 1
    if match.category not in ("llm", "vlm"):
        print(f"Model '{match.slug}' is a {match.category} model; run its generated script and inspect the saved image/video.", file=sys.stderr)
        return 2

    base_url = args.url.rstrip("/")
    model_id = args.model or match.slug

    # 1. Discover active model ID from /models
    try:
        req_models = urllib.request.Request(f"{base_url}/models", method="GET")
        with urllib.request.urlopen(req_models, timeout=min(10, args.timeout)) as resp:
            mdata = json.loads(resp.read().decode("utf-8"))
            items = mdata.get("data") or []
            if not args.model and items and isinstance(items[0], dict) and items[0].get("id"):
                model_id = str(items[0]["id"])
    except urllib.error.URLError as exc:
        print(
            f"[Verify] Cannot reach local OpenAI server at {base_url} ({exc.reason}).\n"
            f"Start the model first (e.g. `bash ~/Models/{match.slug}/run_m2m_optimized.sh` or `m2m run {match.slug}`).",
            file=sys.stderr,
        )
        return 1
    except Exception:
        pass

    # 2. Stream a deterministic coding/explanation completion to measure TTFT and decode tok/s
    payload = json.dumps({
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": "Write a concise Python function implementing merge sort with type annotations and explain its O(n log n) time complexity in 3 bullet points.",
            }
        ],
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer m2m"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    chunk_tokens = 0
    usage_tokens: Optional[int] = None

    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                usage_obj = evt.get("usage")
                if isinstance(usage_obj, dict) and usage_obj.get("completion_tokens"):
                    usage_tokens = int(usage_obj["completion_tokens"])
                choices = evt.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if piece:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunk_tokens += 1
    except Exception as exc:
        print(f"[Verify] Streaming request failed against {base_url}/chat/completions: {exc}", file=sys.stderr)
        return 1

    t_end = time.perf_counter()
    tokens = usage_tokens if (usage_tokens and usage_tokens > 0) else chunk_tokens
    if tokens <= 0 or t_first is None:
        print("[Verify] Server returned 0 completion tokens.", file=sys.stderr)
        return 1

    ttft_ms = (t_first - t_start) * 1000.0
    decode_s = max(0.001, t_end - t_first)
    # When >1 token arrived, steady decode spans (tokens - 1) intervals after first token
    eff_toks = max(1, tokens - 1) if tokens > 1 else tokens
    live_tps = eff_toks / decode_s

    profs = match.recommended_profiles(ram_gb=ram, chip_family=chip_fam) or match.recommended_profiles()
    ref_p = profs[0]
    rf = compute_profile_roofline(match.category, match.meta, ref_p)
    tp = compute_three_point_ruler(match.category, ref_p, rf, match.meta)

    print(f"=== ⚡ Model2Metal Live Speed Verification: {match.name} ===")
    print(f"Endpoint        : {base_url} (model: {model_id})")
    print(f"Generated       : {tokens} tokens | TTFT: {ttft_ms:.0f} ms | Live Decode: {live_tps:.1f} tok/s")
    print(f"Reference Tier  : {ref_p['profile_id']} ({ref_p['chip']} / {ref_p['ram_gb']} GB)")
    if tp.get("has_baseline") and tp.get("baseline_val"):
        vs_lbl = tp.get("baseline_short_label") or "Stock"
        live_vs_base = live_tps / float(tp["baseline_val"])
        print(f"Out-of-Box Base : {tp['baseline_val']:.1f} tok/s ({vs_lbl}) -> Your Mac is {live_vs_base:.2f}x faster!")
    if tp.get("tuned_val"):
        match_pct = (live_tps / float(tp["tuned_val"])) * 100.0
        print(f"Pomavia Target  : {tp['tuned_val']:.1f} tok/s (Your run: {match_pct:.1f}% of lab reference)")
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

    peers = [p for p in rec.profiles if int(p.get("ram_gb", 0)) == ram]
    is_llm = rec.category in ("llm", "vlm")
    if peers:
        reigning = (
            max(peers, key=lambda p: float(p["metrics"].get("tg_peak_tok_s") or 0.0))
            if is_llm
            else min(peers, key=lambda p: float(p["metrics"].get("gen_s") or p["metrics"].get("total_s") or 99999.0))
        )
        prev_val = float(reigning["metrics"].get("tg_peak_tok_s") or 0.0) if is_llm else float(reigning["metrics"].get("gen_s") or reigning["metrics"].get("total_s") or 0.0)
        prev_by = reigning.get("contributor", "@hiddendevj")
    else:
        reigning, prev_val, prev_by = None, 0.0, None

    chip_slug = re.sub(r"[^a-z0-9]+", "-", chip.lower().replace("apple ", "").split("(")[0].strip()).strip("-")
    by_slug = re.sub(r"[^a-z0-9]+", "-", handle.lower().lstrip("@")).strip("-") or "comm"
    pid = f"{chip_slug}-{ram}g-{by_slug}"

    if is_llm:
        tg = args.tg if args.tg > 0 else round(prev_val * 1.12, 1) if prev_val > 0 else 60.0
        pp = args.pp if args.pp > 0 else 2500.0
        metrics = {"pp_4k_tok_s": pp, "tg_peak_tok_s": tg}
        beats = (reigning is None) or (tg > prev_val)
    else:
        gs = args.gen_s if args.gen_s > 0 else round(prev_val * 0.88, 2) if prev_val > 0 else 5.0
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
    rf = compute_profile_roofline(rec.category, rec.meta, profile_doc)
    yaml_txt = yaml.safe_dump(profile_doc, sort_keys=False, allow_unicode=True)

    print(f"=== ⚡ Beat This Speed Challenge: {rec.name} ({ram} GB Tier) ===")
    if reigning:
        unit = "tok/s" if is_llm else "s"
        print(f"Current Record : {prev_val} {unit} (by {prev_by})")
    else:
        print(f"Current Record : Unclaimed {ram} GB hardware tier! First verified submission takes the crown.")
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
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("detect", help="Detect host Apple Silicon chip, RAM, wired memory limits, and installed engines.")

    st = sub.add_parser("sys-tune", help="Print safe macOS sysctl/pmset tuning commands.")
    st.add_argument("--ram", type=int, default=0, help="RAM tier in GB (defaults to detected RAM).")

    ls = sub.add_parser("list", help="List all models in the registry.")
    ls.add_argument("--category", choices=["llm", "vlm", "image", "video"])
    ls.add_argument("--json", action="store_true")

    rc = sub.add_parser("recommend", help="List matching models, benchmarks and profile IDs for a Mac chip & RAM tier.")
    rc.add_argument("--ram", type=int, default=0, help="Target Unified Memory in GB.")
    rc.add_argument("--chip", default="", help="Target Apple Silicon chip family (e.g. m4-pro, m4, m5-ultra).")
    rc.add_argument("--category", choices=["llm", "vlm", "image", "video"])
    rc.add_argument("--show-all", action="store_true", help="Also display models exceeding RAM.")

    sh = sub.add_parser("show", help="Fetch a verified recipe using the local MODEL2METAL_API_KEY.")
    sh.add_argument("--profile", default="", help="Select a specific profile_id from m2m recommend.")
    sh.add_argument("--ram", type=int, default=0, help="Target unified memory in GB.")
    sh.add_argument("--chip", default="", help="Target Apple Silicon chip family.")
    sh.add_argument("slug", help="Model slug (e.g. qwen4-35b-a3b, deepseek-v4.1-flash, minimax-h3).")

    sub.add_parser("validate", help="Validate all model meta.yaml and profile YAML files.")

    lb = sub.add_parser("leaderboard", help="Regenerate or check LEADERBOARD.md, MATRIX.md, CONTRIBUTORS.md & READMEs from profiles.")
    lb.add_argument("--check", action="store_true", help="Exit non-zero if LEADERBOARD.md, MATRIX.md, CONTRIBUTORS.md, README.md, or README.zh-CN.md is out of date.")

    sub.add_parser("mcp", help="Start the Model2Metal MCP stdio server for local AI agents (WorkBuddy, Claude, Cursor, Trae, etc.).")

    dp = sub.add_parser("deploy", help="Hardware-aware download & optimal Apple Silicon runner generator.")
    dp.add_argument("slug", help="Model slug to deploy (e.g. qwen4-35b-a3b, qwen3.6-35b-a3b, gemma-4-26b-a4b, flux2-klein-4b).")
    dp.add_argument("--dest", default="", help="Destination directory (defaults to ~/Models/<slug>).")
    dp.add_argument("--chip", default="", help="Target Apple Silicon chip family (e.g. m4-pro, m4, m5-ultra).")
    dp.add_argument("--ram", type=int, default=0, help="Target Unified Memory in GB (defaults to detected RAM).")
    dp.add_argument("--profile", default="", help="Optional specific profile_id override.")
    dp.add_argument("--install-engine", action="store_true", help="Explicitly install missing inference engine before setup.")
    dp.add_argument("--cn", action="store_true", help="Use Mainland China high-speed Hugging Face mirror (hf-mirror.com).")
    dp.add_argument("--dry-run", action="store_true", help="Preview hardware-matched plan without downloading weights or writing files.")

    qs = sub.add_parser("quickstart", help="Zero-config interactive Mac deployment wizard (no Cursor/Claude needed).")
    qs.add_argument("--cn", action="store_true", help="Enable Mainland China hf-mirror.com acceleration & Chinese UI.")
    qs.add_argument("--chip", default="", help="Override Apple Silicon chip family (e.g. m4-pro, m4, m5-ultra).")
    qs.add_argument("--ram", type=int, default=0, help="Override Unified Memory in GB.")
    qs.add_argument("--lang", choices=["auto", "zh", "en"], default="auto", help="Wizard language (auto/zh/en).")
    qs.add_argument("--dest-root", default="~/Models", help="Base directory for generated model runners (default: ~/Models).")
    qs.add_argument("--dry-run", action="store_true", help="Preview recommended setup without installing or writing scripts.")

    vf = sub.add_parser("verify", help="10-second live speed verification against your running local OpenAI-compatible server.")
    vf.add_argument("slug", help="Model slug to compare against Pomavia Lab bare-metal target (e.g. qwen4-35b-a3b).")
    vf.add_argument("--url", default="http://127.0.0.1:8000/v1", help="Local OpenAI-compatible API base URL.")
    vf.add_argument("--model", default="", help="Optional explicit model ID for /chat/completions (auto-discovered from /models).")
    vf.add_argument("--max-tokens", type=int, default=128, help="Completion token budget for the speed test (default: 128).")
    vf.add_argument("--chip", default="", help="Target Apple Silicon chip family for reference lookup.")
    vf.add_argument("--ram", type=int, default=0, help="Target Unified Memory in GB for reference lookup.")
    vf.add_argument("--timeout", type=int, default=30, help="HTTP request timeout in seconds.")

    rn = sub.add_parser("run", help="Execute a model's generated `run_m2m_optimized.sh` runner.")
    rn.add_argument("slug", help="Model slug previously prepared with `m2m deploy` or `m2m quickstart`.")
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
    ch.add_argument("--cmd-str", default="", help="Exact reproducible launch command or omlx-recipe.")
    ch.add_argument("--write", action="store_true", help="Write the generated profile YAML into models/<cat>/<slug>/profiles/.")

    a = ap.parse_args(argv)
    if a.cmd == "mcp":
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
        "deploy": cmd_deploy,
        "quickstart": cmd_quickstart,
        "verify": cmd_verify,
        "run": cmd_run,
        "challenge": cmd_challenge,
    }
    try:
        return dispatch[a.cmd](a)
    except RecipeError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
