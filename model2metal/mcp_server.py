"""Model2Metal MCP Server (`m2m-mcp` / `m2m mcp`).

Exposes Apple Silicon hardware detection, hardware-aware model recommendations,
profile-exact Hugging Face / Splash / Draw Things weight planning (with Spotlight
`.metadata_never_index` protection), and automated optimal recipe generation over
standard Model Context Protocol (MCP) stdio JSON-RPC 2.0.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from . import __version__
from .engines import (
    build_personalized_launch_cmd,
    detect_installed_engines,
    encode_omlx_recipe,
    infer_engine_id,
    is_engine_installed,
    normalize_omlx_flags,
    post_start_usage,
    resolve_install_guide,
    resolve_profile_weights,
)
from .hardware import detect_hardware, normalize_chip_family, recommend_wired_limits_mb
from .registry import load_registry, recommend_top_picks_for_host

MCP_PROTOCOL_VERSION = "2024-11-05"


def hf_url_for_repo(repo_id: str) -> str:
    clean = repo_id.strip().strip("/")
    if clean.startswith(("http://", "https://")):
        return clean
    return f"https://huggingface.co/{clean}"


def _detect_installed_engines() -> dict[str, bool]:
    return detect_installed_engines()


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "m2m_detect_mac",
        "description": "Detect host Apple Silicon chip, chip family, GPU cores, Unified Memory (GB), current vs recommended macOS iogpu.wired_limit_mb, free NVMe disk space, and installed local inference engines (including Splash, oMLX, Draw Things CLI, mflux, mlx-video, llama.cpp).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "m2m_recommend_models",
        "description": "Recommend verified LLMs, Image Diffusion, and Video models that fit the user's Mac chip & Unified Memory (with OOM safety guard and curated Best Picks), with measured Apple Silicon speeds and direct Hugging Face URLs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ram_gb": {"type": "integer", "description": "Target Mac Unified Memory in GB (auto-detected on macOS if omitted)."},
                "chip": {"type": "string", "description": "Optional Apple Silicon chip family (e.g. 'm4-pro', 'm4', 'm5-ultra'; auto-detected on macOS if omitted)."},
                "category": {"type": "string", "enum": ["llm", "image", "video"], "description": "Optional modality filter."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_get_model_recipe",
        "description": "Get all verified quantizations, Hugging Face download URLs, omlx-recipe strings, Splash/Draw Things/mflux commands, PyTorch MPS patches, and exact launch commands for a specific model slug.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Model slug (e.g. 'qwen4-35b-a3b', 'deepseek-v4.1-flash', 'qwen3.6-35b-a3b', 'flux2-klein-4b', 'z-image-turbo', 'minimax-h3', 'wan2.2-t2v-a14b')."},
            },
            "required": ["slug"],
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_download_model",
        "description": "Plan or download the exact hardware-matched weights for a model into a Spotlight-excluded local folder (.metadata_never_index per Law #1). Splash profiles use native auto-pull and Draw Things profiles use .ckpt without downloading oversized BF16/48G+ repos. Pass execute=true to run, or execute=false to preview.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Model2Metal model slug to download."},
                "dest_dir": {"type": "string", "description": "Target local folder (defaults to ~/Models/<slug>)."},
                "hf_repo": {"type": "string", "description": "Optional explicit Hugging Face repo override (e.g. for an alternate quantization)."},
                "ram_gb": {"type": "integer", "description": "Target Mac Unified Memory in GB (auto-detected if omitted)."},
                "chip": {"type": "string", "description": "Target Apple Silicon chip family (e.g. 'm4-pro', 'm4', 'm5-ultra'; auto-detected if omitted)."},
                "profile_id": {"type": "string", "description": "Optional specific profile_id override."},
                "use_cn_mirror": {"type": "boolean", "default": False, "description": "Set true in Mainland China to download via https://hf-mirror.com at full speed."},
                "execute": {"type": "boolean", "default": False, "description": "Set true to perform actual download; false returns a safe dry-run plan."},
            },
            "required": ["slug"],
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_setup_optimized_runner",
        "description": "Write ready-to-run Apple Silicon optimized launch script (run_m2m_optimized.sh), Spotlight guard (.metadata_never_index), and oMLX settings/recipe files for a hardware-matched profile.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Model2Metal model slug."},
                "model_dir": {"type": "string", "description": "Local directory where the model weights live (e.g. ~/Models/qwen4-35b-a3b)."},
                "profile_id": {"type": "string", "description": "Optional specific profile_id; defaults to hardware-matched recommended profile."},
                "ram_gb": {"type": "integer", "description": "Target Mac Unified Memory in GB (auto-detected if omitted)."},
                "chip": {"type": "string", "description": "Target Apple Silicon chip family (e.g. 'm4-pro', 'm4', 'm5-ultra'; auto-detected if omitted)."},
                "use_cn_mirror": {"type": "boolean", "default": False, "description": "Inject HF_ENDPOINT=https://hf-mirror.com into the generated runner script."},
            },
            "required": ["slug", "model_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_sys_tune_commands",
        "description": "Return safe macOS sysctl (iogpu.wired_limit_mb / wired_lwm_mb) and pmset commands for a given Unified Memory tier.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ram_gb": {"type": "integer", "description": "Unified Memory size in GB (auto-detected on macOS if omitted)."},
            },
            "additionalProperties": False,
        },
    },
]


def _find_model(slug: str):
    records = load_registry()
    s = slug.strip().lower()
    return next((r for r in records if r.slug == s or r.name.lower() == s), None)


def _resolve_target_hardware(args: dict[str, Any]) -> tuple[Any, Optional[int], Optional[str], bool]:
    """Resolve effective `(hw, ram_gb, chip_family, explicit_ram)` from tool args + host detection."""
    hw = detect_hardware()
    explicit_ram = args.get("ram_gb") not in (None, 0, "")
    explicit_chip = bool(str(args.get("chip") or "").strip())

    eff_ram: Optional[int] = int(args["ram_gb"]) if explicit_ram else (hw.ram_gb or None)
    if explicit_chip:
        eff_chip: Optional[str] = normalize_chip_family(str(args["chip"])) or None
    elif not explicit_ram or (hw.ram_gb and eff_ram == hw.ram_gb):
        eff_chip = hw.chip_family or None
    else:
        # User explicitly simulated a different RAM tier without specifying a chip
        eff_chip = None
    return hw, eff_ram, eff_chip, explicit_ram


def _select_profile(
    rec: Any,
    profile_id: Optional[str],
    ram_gb: Optional[int],
    chip_family: Optional[str],
    strict_ram: bool = False,
) -> tuple[Optional[dict[str, Any]], str]:
    """Select the exact or hardware-matched profile for a model record."""
    if profile_id:
        match = next((p for p in rec.profiles if p["profile_id"] == profile_id), None)
        if not match:
            raise ValueError(
                f"Unknown profile_id '{profile_id}' for '{rec.slug}'. "
                f"Available: {[p['profile_id'] for p in rec.profiles]}"
            )
        return match, ""

    cands = rec.recommended_profiles(ram_gb=ram_gb, chip_family=chip_family)
    if cands:
        return cands[0], ""

    if strict_ram and ram_gb is not None:
        return (
            None,
            f"Model '{rec.slug}' requires at least {rec.min_ram_gb} GB Unified Memory and has no safe profile for {ram_gb} GB.",
        )

    fallback = rec.recommended_profiles()[0]
    warn = (
        f"Host RAM ({ram_gb} GB) is below {rec.slug}'s minimum verified tier ({rec.min_ram_gb} GB); "
        f"showing reference profile '{fallback['profile_id']}'."
        if ram_gb is not None
        else ""
    )
    return fallback, warn


def call_tool_impl(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "m2m_detect_mac":
        hw = detect_hardware()
        ram = hw.ram_gb or 0
        lim, lwm = recommend_wired_limits_mb(ram) if ram else (None, None)
        return {
            "os": hw.os_name,
            "arch": hw.arch,
            "is_apple_silicon": hw.is_apple_silicon,
            "chip": hw.chip,
            "chip_family": hw.chip_family,
            "gpu_cores": hw.gpu_cores,
            "ram_gb": ram,
            "macos_version": hw.macos_version,
            "free_disk_gb": hw.free_disk_gb,
            "current_wired_limit_mb": hw.wired_limit_mb,
            "current_wired_lwm_mb": hw.wired_lwm_mb,
            "recommended_wired_limit_mb": lim,
            "recommended_wired_lwm_mb": lwm,
            "installed_engines": _detect_installed_engines(),
        }

    if name == "m2m_sys_tune_commands":
        hw = detect_hardware()
        ram = int(args.get("ram_gb") or hw.ram_gb or 64)
        lim, lwm = recommend_wired_limits_mb(ram)
        return {
            "ram_gb": ram,
            "wired_limit_mb": lim,
            "wired_lwm_mb": lwm,
            "zero_sudo_24gb_note": (
                "All verified 24 GB profiles run zero-swap under stock macOS Metal limits without sudo."
                if ram <= 24
                else ""
            ),
            "commands": [
                f"sudo sysctl iogpu.wired_limit_mb={lim}",
                f"sudo sysctl iogpu.wired_lwm_mb={lwm}",
                "sudo pmset -a lowpowermode 0 sleep 0 disksleep 0 powernap 0",
            ],
        }

    if name == "m2m_recommend_models":
        hw, eff_ram, eff_chip, _ = _resolve_target_hardware(args)
        ram = eff_ram or 256
        cat_filter = args.get("category")
        all_recs = load_registry()
        recs = [r for r in all_recs if r.category == cat_filter] if cat_filter else all_recs
        runnable = []
        for r in recs:
            if r.min_ram_gb > ram:
                continue
            best = r.recommended_profiles(ram_gb=ram, chip_family=eff_chip)
            if not best:
                continue
            p = best[0]
            weights = resolve_profile_weights(r.meta, p)
            repo_for_url = weights["hf_repo"] or r.meta["source_repo"]
            runnable.append({
                "slug": r.slug,
                "name": r.name,
                "category": r.category,
                "min_ram_gb": r.min_ram_gb,
                "profile_id": p["profile_id"],
                "chip": p["chip"],
                "profile_ram_gb": int(p["ram_gb"]),
                "role_tag": p.get("role_tag") or ("daily-best" if (p.get("tier_recommended") or p.get("recommended")) else ""),
                "weight_strategy": weights["weight_strategy"],
                "source_repo": repo_for_url,
                "huggingface_url": hf_url_for_repo(repo_for_url),
                "recommended_quant": p["quantization"],
                "engine": p["engine"],
                "engine_id": weights["engine_id"],
                "metrics": p["metrics"],
                "notes": p.get("notes", ""),
            })
        top_picks = recommend_top_picks_for_host(recs, ram_gb=ram, chip_family=eff_chip)
        return {
            "target_ram_gb": ram,
            "target_chip_family": eff_chip or "",
            "runnable_count": len(runnable),
            "top_picks": top_picks,
            "models": runnable,
        }

    if name == "m2m_get_model_recipe":
        rec = _find_model(str(args.get("slug", "")))
        if not rec:
            raise ValueError(f"Unknown model slug '{args.get('slug')}'. Call m2m_recommend_models to list slugs.")
        lim, lwm = recommend_wired_limits_mb(rec.min_ram_gb)
        hw = detect_hardware()
        return {
            "slug": rec.slug,
            "name": rec.name,
            "category": rec.category,
            "min_ram_gb": rec.min_ram_gb,
            "source_repo": rec.meta["source_repo"],
            "huggingface_url": hf_url_for_repo(rec.meta["source_repo"]),
            "license": rec.meta["license"],
            "summary": rec.meta["summary"],
            "min_sysctl": f"sudo sysctl iogpu.wired_limit_mb={lim} iogpu.wired_lwm_mb={lwm}",
            "profiles": [
                {
                    **{k: v for k, v in p.items() if k != "_file"},
                    "engine_id": infer_engine_id(str(p.get("engine", "")), p.get("recipe")),
                    "install_guide": resolve_install_guide(
                        infer_engine_id(str(p.get("engine", "")), p.get("recipe")),
                        p,
                        macos_version=hw.macos_version,
                    ),
                    "weights": resolve_profile_weights(rec.meta, p),
                }
                for p in rec.profiles
            ],
        }

    if name == "m2m_download_model":
        rec = _find_model(str(args.get("slug", "")))
        if not rec:
            raise ValueError(f"Unknown model slug '{args.get('slug')}'.")

        hw, eff_ram, eff_chip, explicit_ram = _resolve_target_hardware(args)
        pid = str(args.get("profile_id") or "").strip() or None
        best_p, ram_warn = _select_profile(rec, pid, eff_ram, eff_chip, strict_ram=explicit_ram)
        if best_p is None:
            return {
                "executed": False,
                "slug": rec.slug,
                "target_ram_gb": eff_ram,
                "target_chip_family": eff_chip or "",
                "error": ram_warn,
            }

        weights = resolve_profile_weights(rec.meta, best_p)
        engine_id = weights["engine_id"]
        install_guide = resolve_install_guide(engine_id, best_p, macos_version=hw.macos_version)
        detected = _detect_installed_engines()
        engine_installed = is_engine_installed(engine_id, detected)

        explicit_hf = str(args.get("hf_repo") or "").strip()
        hf_repo = explicit_hf or weights["hf_repo"] or rec.meta["source_repo"]
        use_cn = bool(args.get("use_cn_mirror", False)) or bool(os.environ.get("HF_ENDPOINT"))
        endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com" if use_cn else "https://huggingface.co")
        base_dest = Path(os.path.expanduser(str(args.get("dest_dir") or f"~/Models/{rec.slug}"))).resolve()
        disk_need = best_p.get("disk_gb")
        env_prefix = "HF_ENDPOINT=https://hf-mirror.com " if use_cn else ""
        launch_preview = build_personalized_launch_cmd(rec, best_p, base_dest, use_cn=use_cn)

        if weights["weight_strategy"] == "native-auto-pull" and not explicit_hf:
            cli_cmd = f"{env_prefix}{launch_preview}"
            if not args.get("execute", False):
                return {
                    "executed": False,
                    "slug": rec.slug,
                    "profile_id": best_p["profile_id"],
                    "chip": best_p["chip"],
                    "ram_gb": int(best_p["ram_gb"]),
                    "engine": best_p["engine"],
                    "engine_id": engine_id,
                    "engine_installed": engine_installed,
                    "install_guide": install_guide,
                    "weight_strategy": "native-auto-pull",
                    "hf_repo": hf_repo,
                    "splash_model_spec": weights["splash_model_spec"],
                    "draft_repo": weights["draft_repo"],
                    "huggingface_url": hf_url_for_repo(hf_repo),
                    "endpoint": endpoint,
                    "dest_dir": str(base_dest),
                    "estimated_disk_gb": disk_need,
                    "spotlight_guard": str(base_dest / ".metadata_never_index"),
                    "download_command": cli_cmd,
                    "launch_cmd": launch_preview,
                    "post_start_usage": post_start_usage(engine_id, rec.slug, rec.category, best_p),
                    "ram_warning": ram_warn,
                    "hint": "Splash natively downloads only the quantized GGUF + DFlash2 drafter on launch; no full MLX snapshot_download needed.",
                }
            base_dest.mkdir(parents=True, exist_ok=True)
            (base_dest / ".metadata_never_index").touch()
            return {
                "executed": True,
                "method": "splash-native-auto-pull",
                "slug": rec.slug,
                "profile_id": best_p["profile_id"],
                "engine_id": engine_id,
                "weight_strategy": "native-auto-pull",
                "hf_repo": hf_repo,
                "splash_model_spec": weights["splash_model_spec"],
                "draft_repo": weights["draft_repo"],
                "huggingface_url": hf_url_for_repo(hf_repo),
                "endpoint": endpoint,
                "dest_dir": str(base_dest),
                "spotlight_guard": str(base_dest / ".metadata_never_index"),
                "download_command": cli_cmd,
                "ram_warning": ram_warn,
            }

        if weights["weight_strategy"] == "draw-things-ckpt" and not explicit_hf:
            ckpt = weights["ckpt_file"]
            cli_cmd = f"{env_prefix}{launch_preview}"
            if not args.get("execute", False):
                return {
                    "executed": False,
                    "slug": rec.slug,
                    "profile_id": best_p["profile_id"],
                    "chip": best_p["chip"],
                    "ram_gb": int(best_p["ram_gb"]),
                    "engine": best_p["engine"],
                    "engine_id": engine_id,
                    "engine_installed": engine_installed,
                    "install_guide": install_guide,
                    "weight_strategy": "draw-things-ckpt",
                    "ckpt_file": ckpt,
                    "hf_repo": hf_repo,
                    "huggingface_url": hf_url_for_repo(hf_repo),
                    "endpoint": endpoint,
                    "dest_dir": str(base_dest),
                    "estimated_disk_gb": disk_need,
                    "spotlight_guard": str(base_dest / ".metadata_never_index"),
                    "download_command": cli_cmd,
                    "launch_cmd": launch_preview,
                    "post_start_usage": post_start_usage(engine_id, rec.slug, rec.category, best_p),
                    "ram_warning": ram_warn,
                    "hint": f"Draw Things CLI uses {ckpt} (auto-fetched by Draw Things or placed in Draw Things Models folder); skips downloading bulky Diffusers BF16 checkpoints.",
                }
            base_dest.mkdir(parents=True, exist_ok=True)
            (base_dest / ".metadata_never_index").touch()
            return {
                "executed": True,
                "method": "draw-things-ckpt",
                "slug": rec.slug,
                "profile_id": best_p["profile_id"],
                "engine_id": engine_id,
                "weight_strategy": "draw-things-ckpt",
                "ckpt_file": ckpt,
                "dest_dir": str(base_dest),
                "spotlight_guard": str(base_dest / ".metadata_never_index"),
                "download_command": cli_cmd,
                "ram_warning": ram_warn,
            }

        # Standard Hugging Face profile-specific repo download
        include_flags = " ".join(f'--include "{pat}"' for pat in weights["allow_patterns"])
        inc_suffix = f" {include_flags}" if include_flags else ""
        cli_cmd = f'{env_prefix}huggingface-cli download "{hf_repo}"{inc_suffix} --local-dir "{base_dest}"'

        if not args.get("execute", False):
            return {
                "executed": False,
                "slug": rec.slug,
                "profile_id": best_p["profile_id"],
                "chip": best_p["chip"],
                "ram_gb": int(best_p["ram_gb"]),
                "engine": best_p["engine"],
                "engine_id": engine_id,
                "engine_installed": engine_installed,
                "install_guide": install_guide,
                "weight_strategy": "hf-profile-repo",
                "hf_repo": hf_repo,
                "extra_repos": weights["extra_repos"],
                "allow_patterns": weights["allow_patterns"],
                "huggingface_url": hf_url_for_repo(hf_repo),
                "endpoint": endpoint,
                "dest_dir": str(base_dest),
                "estimated_disk_gb": disk_need,
                "spotlight_guard": str(base_dest / ".metadata_never_index"),
                "download_command": cli_cmd,
                "launch_cmd": launch_preview,
                "post_start_usage": post_start_usage(engine_id, rec.slug, rec.category, best_p),
                "ram_warning": ram_warn,
                "hint": "Pass execute=true to create Spotlight-guarded directory and start downloading weights.",
            }

        base_dest.mkdir(parents=True, exist_ok=True)
        (base_dest / ".metadata_never_index").touch()
        env = dict(os.environ)
        if use_cn:
            env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        try:
            from huggingface_hub import snapshot_download  # type: ignore

            dl_kwargs: dict[str, Any] = {
                "repo_id": hf_repo,
                "local_dir": str(base_dest),
                "endpoint": env.get("HF_ENDPOINT"),
            }
            if weights["allow_patterns"]:
                dl_kwargs["allow_patterns"] = weights["allow_patterns"]
            snapshot_download(**dl_kwargs)
            for extra in weights["extra_repos"]:
                extra_dir = base_dest.parent / extra.split("/")[-1]
                extra_dir.mkdir(parents=True, exist_ok=True)
                (extra_dir / ".metadata_never_index").touch()
                snapshot_download(repo_id=extra, local_dir=str(extra_dir), endpoint=env.get("HF_ENDPOINT"))
            method = "huggingface_hub.snapshot_download"
        except ImportError:
            exe = shutil.which("huggingface-cli") or shutil.which("hf")
            if not exe:
                return {
                    "executed": False,
                    "dest_dir": str(base_dest),
                    "spotlight_guard_created": True,
                    "error": "Neither `huggingface_hub` nor `huggingface-cli` is installed. Run: `pip install -U huggingface_hub` and retry.",
                    "manual_command": cli_cmd,
                }
            cmd_list = [exe, "download", hf_repo, "--local-dir", str(base_dest)]
            for pat in weights["allow_patterns"]:
                cmd_list.extend(["--include", pat])
            subprocess.check_call(cmd_list, env=env)
            for extra in weights["extra_repos"]:
                extra_dir = base_dest.parent / extra.split("/")[-1]
                extra_dir.mkdir(parents=True, exist_ok=True)
                (extra_dir / ".metadata_never_index").touch()
                subprocess.check_call([exe, "download", extra, "--local-dir", str(extra_dir)], env=env)
            method = exe

        return {
            "executed": True,
            "method": method,
            "slug": rec.slug,
            "profile_id": best_p["profile_id"],
            "engine_id": engine_id,
            "weight_strategy": "hf-profile-repo",
            "hf_repo": hf_repo,
            "extra_repos": weights["extra_repos"],
            "huggingface_url": hf_url_for_repo(hf_repo),
            "dest_dir": str(base_dest),
            "spotlight_guard": str(base_dest / ".metadata_never_index"),
            "ram_warning": ram_warn,
        }

    if name == "m2m_setup_optimized_runner":
        rec = _find_model(str(args.get("slug", "")))
        if not rec:
            raise ValueError(f"Unknown model slug '{args.get('slug')}'.")
        mdir = Path(os.path.expanduser(str(args["model_dir"]))).resolve()
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / ".metadata_never_index").touch()

        hw, eff_ram, eff_chip, explicit_ram = _resolve_target_hardware(args)
        pid = str(args.get("profile_id") or "").strip() or None
        prof, ram_warn = _select_profile(rec, pid, eff_ram, eff_chip, strict_ram=explicit_ram)
        if prof is None:
            raise ValueError(ram_warn)

        use_cn = bool(args.get("use_cn_mirror", False)) or bool(os.environ.get("HF_ENDPOINT"))
        ram = eff_ram or int(prof["ram_gb"])
        lim, lwm = recommend_wired_limits_mb(ram)

        recipe = prof["recipe"]
        engine_id = infer_engine_id(str(prof.get("engine", "")), recipe)
        install_guide = resolve_install_guide(engine_id, prof, macos_version=hw.macos_version)
        usage = post_start_usage(engine_id, rec.slug, rec.category, prof)
        written_files: list[str] = [str(mdir / ".metadata_never_index")]

        omlx_recipe_str: Optional[str] = recipe.get("omlx_recipe")
        omlx_settings_path: Optional[Path] = None
        flags = recipe.get("flags") if isinstance(recipe.get("flags"), dict) else {}

        if engine_id == "omlx" and flags:
            norm_flags = normalize_omlx_flags(flags)
            omlx_settings_path = mdir / "m2m_omlx_settings.json"
            omlx_settings_path.write_text(
                json.dumps(norm_flags, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            written_files.append(str(omlx_settings_path))
            if not omlx_recipe_str:
                omlx_recipe_str = encode_omlx_recipe(flags)

        if omlx_recipe_str:
            rc_file = mdir / "m2m_omlx_recipe.txt"
            rc_file.write_text(omlx_recipe_str + "\n", encoding="utf-8", newline="\n")
            written_files.append(str(rc_file))

        personalized_cmd = build_personalized_launch_cmd(rec, prof, mdir, use_cn=use_cn)
        is_zero_sudo_24g = int(prof["ram_gb"]) <= 24 and bool(install_guide["zero_sudo_capable"])

        script_lines = [
            "#!/usr/bin/env bash",
            f"# Auto-generated by Model2Metal (profile: {prof['profile_id']} | engine: {engine_id})",
            "set -euo pipefail",
            f'echo "=== Model2Metal Optimal Runner: {rec.name} ({prof["quantization"]}) ==="',
            f'echo "Profile : {prof["profile_id"]} ({prof["chip"]} / {prof["ram_gb"]} GB)"',
        ]
        if use_cn:
            script_lines.append('export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"')
            script_lines.append('echo "Mirror  : $HF_ENDPOINT"')

        if is_zero_sudo_24g:
            script_lines.append(
                'echo "[OK] Zero-sudo verified 24 GB profile — runs swap-free under stock macOS Metal limits."'
            )
        else:
            script_lines.extend([
                'if [ "$(uname -s)" = "Darwin" ]; then',
                '  CUR=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)',
                f'  if [ "$CUR" -lt {lim} ]; then',
                f'    echo "[Tip] Unlock full Metal wired memory first: sudo sysctl iogpu.wired_limit_mb={lim} iogpu.wired_lwm_mb={lwm}"',
                "  fi",
                "fi",
            ])

        if engine_id == "splash":
            script_lines.extend([
                'if ! command -v splash >/dev/null 2>&1; then',
                f'  echo "[Missing Engine] Install Splash first: {install_guide["install_cmd"]}"',
                "  exit 1",
                "fi",
            ])
        elif engine_id == "draw-things-cli":
            script_lines.extend([
                'if ! command -v draw-things-cli >/dev/null 2>&1; then',
                f'  echo "[Missing Engine] Install Draw Things CLI first: {install_guide["install_cmd"]}"',
                "  exit 1",
                "fi",
            ])
        elif engine_id == "llama.cpp":
            script_lines.extend([
                'if ! command -v llama-server >/dev/null 2>&1; then',
                f'  echo "[Missing Engine] Install llama.cpp first: {install_guide["install_cmd"]}"',
                "  exit 1",
                "fi",
            ])

        if engine_id == "omlx" and omlx_settings_path is not None:
            # Safely merge profile flags into ~/.omlx/model_settings.json (with .m2m.bak backup)
            script_lines.extend([
                "# Apply Model2Metal profile flags (DFlash/TurboQuant/Q4A8) into ~/.omlx/model_settings.json safely",
                'python3 - "$HOME/.omlx/model_settings.json" "' + str(omlx_settings_path) + '" "' + str(mdir) + '" << \'PYEOF\'',
                "import json, shutil, sys",
                "from pathlib import Path",
                "cfg_path, src_path, mdir_str = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]",
                "cfg_path.parent.mkdir(parents=True, exist_ok=True)",
                "if cfg_path.is_file() and not cfg_path.with_suffix('.json.m2m.bak').is_file():",
                "    shutil.copy2(cfg_path, cfg_path.with_suffix('.json.m2m.bak'))",
                "data = json.loads(cfg_path.read_text(encoding='utf-8')) if cfg_path.is_file() else {}",
                "flags = json.loads(src_path.read_text(encoding='utf-8'))",
                "for key in (mdir_str, Path(mdir_str).name):",
                "    cur = data.get(key) if isinstance(data.get(key), dict) else {}",
                "    cur.update(flags)",
                "    data[key] = cur",
                "cfg_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\\n', encoding='utf-8')",
                "PYEOF",
            ])

        if usage.get("api_base_url"):
            script_lines.append(f'echo "API URL : {usage["api_base_url"]} (OpenAI-compatible)"')
            script_lines.append(f'echo "Verify  : {usage["verify_cmd"]}"')

        script_lines.extend([personalized_cmd, ""])

        runner_sh = mdir / "run_m2m_optimized.sh"
        runner_sh.write_text("\n".join(script_lines), encoding="utf-8", newline="\n")
        try:
            runner_sh.chmod(runner_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass
        written_files.append(str(runner_sh))

        return {
            "slug": rec.slug,
            "profile_id": prof["profile_id"],
            "chip": prof["chip"],
            "ram_gb": int(prof["ram_gb"]),
            "engine": prof["engine"],
            "engine_id": engine_id,
            "quantization": prof["quantization"],
            "written_files": written_files,
            "zero_sudo": is_zero_sudo_24g,
            "sysctl_recommended": (
                "Not required (zero-sudo verified 24 GB profile)"
                if is_zero_sudo_24g
                else f"sudo sysctl iogpu.wired_limit_mb={lim} iogpu.wired_lwm_mb={lwm}"
            ),
            "omlx_recipe": omlx_recipe_str,
            "omlx_settings_file": str(omlx_settings_path) if omlx_settings_path else None,
            "install_guide": install_guide,
            "launch_cmd": personalized_cmd,
            "post_start_usage": usage,
            "run_script": str(runner_sh),
            "ram_warning": ram_warn,
            "notes": prof.get("notes", ""),
        }

    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method = msg.get("method", "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if req_id is None:
        return None

    try:
        if method == "initialize":
            client_proto = params.get("protocolVersion", MCP_PROTOCOL_VERSION)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto if isinstance(client_proto, str) else MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "model2metal-mcp", "version": __version__},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}
        if method == "tools/call":
            t_name = str(params.get("name", ""))
            t_args = params.get("arguments") or {}
            res = call_tool_impl(t_name, t_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                "isError": True,
            },
        }


def main() -> int:
    """Run stdio MCP server supporting both newline-delimited JSON-RPC and Content-Length framing."""
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        first_line = stdin.readline()
        if not first_line:
            break
        stripped = first_line.strip()
        if not stripped:
            continue

        use_framing = False
        if stripped.lower().startswith(b"content-length:"):
            use_framing = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            raw_body = stdin.read(length)
        else:
            raw_body = stripped

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            continue

        resp = handle_jsonrpc_message(payload)
        if resp is not None:
            out_bytes = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            if use_framing:
                stdout.write(f"Content-Length: {len(out_bytes)}\r\n\r\n".encode("ascii") + out_bytes)
            else:
                stdout.write(out_bytes + b"\n")
            stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
