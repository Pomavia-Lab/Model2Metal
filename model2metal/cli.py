"""`m2m` command-line interface for Model2Metal."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .hardware import detect_hardware, recommend_wired_limits_mb
from .registry import find_repo_root, load_registry, validate_repository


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


def cmd_detect(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    print(f"OS / Arch        : {hw.os_name} / {hw.arch}")
    print(f"Chip             : {hw.chip}")
    print(f"RAM              : {hw.ram_gb} GB" if hw.ram_gb else "RAM              : (non-macOS host; pass --ram <GB> to simulate)")
    print(f"macOS            : {hw.macos_version}")
    print(f"Free Disk        : {hw.free_disk_gb} GB")
    if hw.ram_gb:
        lim, lwm = recommend_wired_limits_mb(hw.ram_gb)
        print(f"Current Wired    : limit={hw.wired_limit_mb} MB, lwm={hw.wired_lwm_mb} MB")
        print(f"Recommended Wired: limit={lim} MB, lwm={lwm} MB")
    return 0


def cmd_sys_tune(args: argparse.Namespace) -> int:
    hw = detect_hardware()
    ram = args.ram or hw.ram_gb
    if not ram:
        print("Pass --ram <GB> (e.g., m2m sys-tune --ram 256) on non-macOS hosts.", file=sys.stderr)
        return 2
    lim, lwm = recommend_wired_limits_mb(ram)
    print(f"# Recommended Apple Silicon system tuning for {ram} GB Unified Memory")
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
    hw = detect_hardware()
    ram = args.ram or hw.ram_gb or 256
    records = load_registry()
    if args.category:
        records = [r for r in records if r.category == args.category]
    runnable = [r for r in records if r.min_ram_gb <= ram]
    too_big = [r for r in records if r.min_ram_gb > ram]
    print(f"=== Model2Metal Recommendations for {ram} GB Apple Silicon ({len(runnable)} runnable, {len(too_big)} require more RAM) ===\n")
    for r in runnable:
        best = r.recommended_profiles(ram_gb=ram)
        if best:
            p = best[0]
            note_prefix = ""
        else:
            p = r.profiles[0]
            need = int(p.get("min_ram_gb", p["ram_gb"]))
            note_prefix = f" [verified profile needs {need}GB; {ram}GB PR welcome]"
        print(f"[{r.category.upper():<5}] {r.slug:<24} | {p['engine']} ({p['quantization']}){note_prefix}")
        print(f"        {_fmt_metric_summary(r.category, p)}")
        if p.get("notes"):
            print(f"        Tip: {p['notes']}")
    if too_big and args.show_all:
        print("\n--- Requires more Unified Memory ---")
        for r in too_big:
            print(f"[SKIP ] {r.slug:<24} | requires >= {r.min_ram_gb} GB RAM ({r.name})")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    records = load_registry()
    match = next((r for r in records if r.slug == args.slug or r.name.lower() == args.slug.lower()), None)
    if not match:
        print(f"Model '{args.slug}' not found. Run `m2m list` to see available slugs.", file=sys.stderr)
        return 1
    print(f"# {match.name} ({match.category}/{match.slug})")
    print(f"Source  : {match.meta['source_repo']} (https://huggingface.co/{match.meta['source_repo']})")
    print(f"License : {match.meta['license']} | Min RAM: {match.min_ram_gb} GB")
    print(f"Summary : {match.meta['summary']}\n")
    for p in match.profiles:
        star = " [RECOMMENDED]" if p.get("recommended") else ""
        print(f"## Profile: {p['profile_id']}{star}")
        print(f"   Hardware : {p['chip']} ({p['ram_gb']} GB) | Engine: {p['engine']} | Quant: {p['quantization']} | Mode: {p['mode']}")
        print(f"   Perf     : {_fmt_metric_summary(match.category, p)}")
        print(f"   Quality  : {'PASS' if p['quality_check']['passed'] else 'FAIL'} — {p['quality_check']['summary']}")
        rec = p["recipe"]
        if rec.get("omlx_recipe"):
            print(f"   oMLX     : {rec['omlx_recipe']}")
        if rec.get("launch_cmd"):
            print(f"   Command  : {rec['launch_cmd']}")
        if rec.get("script"):
            print(f"   Script   : {rec['script']}")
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

    dl_res = call_tool_impl(
        "m2m_download_model",
        {
            "slug": args.slug,
            "dest_dir": args.dest,
            "use_cn_mirror": args.cn,
            "execute": not args.dry_run,
        },
    )
    print(json.dumps(dl_res, indent=2, ensure_ascii=False))
    dest_dir = dl_res.get("dest_dir") or args.dest or f"~/Models/{args.slug}"
    if not args.dry_run:
        setup_res = call_tool_impl(
            "m2m_setup_optimized_runner",
            {"slug": args.slug, "model_dir": dest_dir},
        )
        print(json.dumps(setup_res, indent=2, ensure_ascii=False))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="m2m", description="Model2Metal — Apple Silicon AI model optimization registry CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("detect", help="Detect host Apple Silicon chip, RAM, and wired memory limits.")

    st = sub.add_parser("sys-tune", help="Print safe macOS sysctl/pmset tuning commands.")
    st.add_argument("--ram", type=int, default=0, help="RAM tier in GB (defaults to detected RAM).")

    ls = sub.add_parser("list", help="List all models in the registry.")
    ls.add_argument("--category", choices=["llm", "vlm", "image", "video"])
    ls.add_argument("--json", action="store_true")

    rc = sub.add_parser("recommend", help="Recommend optimal models & recipes for a Mac RAM tier.")
    rc.add_argument("--ram", type=int, default=0, help="Target Unified Memory in GB.")
    rc.add_argument("--category", choices=["llm", "vlm", "image", "video"])
    rc.add_argument("--show-all", action="store_true", help="Also display models exceeding RAM.")

    sh = sub.add_parser("show", help="Show full optimization recipes and commands for a model.")
    sh.add_argument("slug", help="Model slug (e.g. deepseek-v4.1-flash, minimax-h3, wan2.2-t2v-a14b).")

    sub.add_parser("validate", help="Validate all model meta.yaml and profile YAML files.")

    lb = sub.add_parser("leaderboard", help="Regenerate or check LEADERBOARD.md from profiles.")
    lb.add_argument("--check", action="store_true", help="Exit non-zero if LEADERBOARD.md is out of date.")

    sub.add_parser("mcp", help="Start the Model2Metal MCP stdio server for local AI agents (WorkBuddy, Claude, Cursor, Trae, etc.).")

    dp = sub.add_parser("deploy", help="One-step download from Hugging Face + Spotlight guard + generate optimal Apple Silicon runner.")
    dp.add_argument("slug", help="Model slug to download and optimize (e.g. qwen3.6-35b-a3b, deepseek-v4.1-flash, flux2-klein-9b).")
    dp.add_argument("--dest", default="", help="Destination directory (defaults to ~/Models/<slug>).")
    dp.add_argument("--cn", action="store_true", help="Use Mainland China high-speed Hugging Face mirror (hf-mirror.com).")
    dp.add_argument("--dry-run", action="store_true", help="Preview download & optimization plan without downloading weights.")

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
    }
    return dispatch[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
