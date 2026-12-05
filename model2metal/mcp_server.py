"""Model2Metal MCP Server (`m2m-mcp` / `m2m mcp`).

Exposes Apple Silicon hardware detection, model recommendations, direct Hugging Face
weight downloading (with Spotlight `.metadata_never_index` protection), and automated
optimal recipe generation over standard Model Context Protocol (MCP) stdio JSON-RPC 2.0.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .hardware import detect_hardware, recommend_wired_limits_mb
from .registry import load_registry

MCP_PROTOCOL_VERSION = "2024-11-05"


def hf_url_for_repo(repo_id: str) -> str:
    clean = repo_id.strip().strip("/")
    if clean.startswith(("http://", "https://")):
        return clean
    return f"https://huggingface.co/{clean}"


def _detect_installed_engines() -> dict[str, bool]:
    binaries = {
        "omlx": "omlx",
        "mlx_lm": "mlx_lm.generate",
        "mflux": "mflux-generate",
        "llama_cpp": "llama-cli",
        "hf_cli": "huggingface-cli",
        "uvx": "uvx",
    }
    out = {k: (shutil.which(v) is not None) for k, v in binaries.items()}
    if not out["hf_cli"] and shutil.which("hf") is not None:
        out["hf_cli"] = True
    return out


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "m2m_detect_mac",
        "description": "Detect host Apple Silicon chip, Unified Memory (GB), current vs recommended macOS iogpu.wired_limit_mb, free NVMe disk space, and installed local inference engines.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "m2m_recommend_models",
        "description": "Recommend verified LLMs, Image Diffusion, and Video models that fit the user's Mac Unified Memory, with measured Apple Silicon speeds and direct Hugging Face URLs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ram_gb": {"type": "integer", "description": "Target Mac Unified Memory in GB (auto-detected on macOS if omitted)."},
                "category": {"type": "string", "enum": ["llm", "image", "video"], "description": "Optional modality filter."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_get_model_recipe",
        "description": "Get all verified quantizations, Hugging Face download URLs, omlx-recipe strings, PyTorch MPS patches, and exact launch commands for a specific model slug.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Model slug (e.g. 'deepseek-v4.1-flash', 'qwen3.6-35b-a3b', 'flux2-klein-9b', 'minimax-h3', 'wan2.2-t2v-a14b')."},
            },
            "required": ["slug"],
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_download_model",
        "description": "Download a model's weights from Hugging Face into a Spotlight-excluded local folder (.metadata_never_index per Law #1). Pass execute=true to run the download, or execute=false to preview commands and disk requirements.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Model2Metal model slug to download."},
                "dest_dir": {"type": "string", "description": "Target local folder (defaults to ~/Models/<slug>)."},
                "hf_repo": {"type": "string", "description": "Optional explicit Hugging Face repo override (e.g. for an alternate quantization)."},
                "use_cn_mirror": {"type": "boolean", "default": False, "description": "Set true in Mainland China to download via https://hf-mirror.com at full speed."},
                "execute": {"type": "boolean", "default": False, "description": "Set true to perform actual download; false returns a safe dry-run plan."},
            },
            "required": ["slug"],
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_setup_optimized_runner",
        "description": "Write ready-to-run Apple Silicon optimized launch script (run_m2m_optimized.sh), Spotlight guard (.metadata_never_index), and oMLX recipe file for a downloaded model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Model2Metal model slug."},
                "model_dir": {"type": "string", "description": "Local directory where the model weights live (e.g. ~/Models/qwen3.6-35b-a3b)."},
                "profile_id": {"type": "string", "description": "Optional specific profile_id; defaults to recommended profile."},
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
            "commands": [
                f"sudo sysctl iogpu.wired_limit_mb={lim}",
                f"sudo sysctl iogpu.wired_lwm_mb={lwm}",
                "sudo pmset -a lowpowermode 0 sleep 0 disksleep 0 powernap 0",
            ],
        }

    if name == "m2m_recommend_models":
        hw = detect_hardware()
        ram = int(args.get("ram_gb") or hw.ram_gb or 256)
        cat_filter = args.get("category")
        recs = load_registry()
        if cat_filter:
            recs = [r for r in recs if r.category == cat_filter]
        runnable = []
        for r in recs:
            if r.min_ram_gb <= ram:
                best = r.recommended_profiles(ram_gb=ram)
                p = best[0] if best else r.profiles[0]
                runnable.append({
                    "slug": r.slug,
                    "name": r.name,
                    "category": r.category,
                    "min_ram_gb": r.min_ram_gb,
                    "source_repo": r.meta["source_repo"],
                    "huggingface_url": hf_url_for_repo(r.meta["source_repo"]),
                    "recommended_quant": p["quantization"],
                    "engine": p["engine"],
                    "metrics": p["metrics"],
                    "notes": p.get("notes", ""),
                })
        return {"target_ram_gb": ram, "runnable_count": len(runnable), "models": runnable}

    if name == "m2m_get_model_recipe":
        rec = _find_model(str(args.get("slug", "")))
        if not rec:
            raise ValueError(f"Unknown model slug '{args.get('slug')}'. Call m2m_recommend_models to list slugs.")
        lim, lwm = recommend_wired_limits_mb(rec.min_ram_gb)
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
                {k: v for k, v in p.items() if k != "_file"}
                for p in rec.profiles
            ],
        }

    if name == "m2m_download_model":
        rec = _find_model(str(args.get("slug", "")))
        if not rec:
            raise ValueError(f"Unknown model slug '{args.get('slug')}'.")
        hf_repo = str(args.get("hf_repo") or rec.meta["source_repo"]).strip()
        use_cn = bool(args.get("use_cn_mirror", False)) or bool(os.environ.get("HF_ENDPOINT"))
        endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com" if use_cn else "https://huggingface.co")
        base_dest = Path(os.path.expanduser(str(args.get("dest_dir") or f"~/Models/{rec.slug}"))).resolve()
        best_p = rec.recommended_profiles()[0]
        disk_need = best_p.get("disk_gb")
        env_prefix = "HF_ENDPOINT=https://hf-mirror.com " if use_cn else ""
        cli_cmd = f'{env_prefix}huggingface-cli download "{hf_repo}" --local-dir "{base_dest}"'

        if not args.get("execute", False):
            return {
                "executed": False,
                "slug": rec.slug,
                "hf_repo": hf_repo,
                "huggingface_url": hf_url_for_repo(hf_repo),
                "endpoint": endpoint,
                "dest_dir": str(base_dest),
                "estimated_disk_gb": disk_need,
                "spotlight_guard": str(base_dest / ".metadata_never_index"),
                "download_command": cli_cmd,
                "hint": "Pass execute=true to create Spotlight-guarded directory and start downloading weights.",
            }

        base_dest.mkdir(parents=True, exist_ok=True)
        (base_dest / ".metadata_never_index").touch()
        env = dict(os.environ)
        if use_cn:
            env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        # Prefer huggingface_hub Python API if installed, else fallback to hf / huggingface-cli
        try:
            from huggingface_hub import snapshot_download  # type: ignore

            snapshot_download(repo_id=hf_repo, local_dir=str(base_dest), endpoint=env.get("HF_ENDPOINT"))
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
            subprocess.check_call(cmd_list, env=env)
            method = exe

        return {
            "executed": True,
            "method": method,
            "hf_repo": hf_repo,
            "huggingface_url": hf_url_for_repo(hf_repo),
            "dest_dir": str(base_dest),
            "spotlight_guard": str(base_dest / ".metadata_never_index"),
        }

    if name == "m2m_setup_optimized_runner":
        rec = _find_model(str(args.get("slug", "")))
        if not rec:
            raise ValueError(f"Unknown model slug '{args.get('slug')}'.")
        mdir = Path(os.path.expanduser(str(args["model_dir"]))).resolve()
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / ".metadata_never_index").touch()

        pid = args.get("profile_id")
        prof = next((p for p in rec.profiles if p["profile_id"] == pid), None) if pid else rec.recommended_profiles()[0]
        if not prof:
            prof = rec.profiles[0]

        hw = detect_hardware()
        ram = hw.ram_gb or int(prof["ram_gb"])
        lim, lwm = recommend_wired_limits_mb(ram)

        written_files: list[str] = [str(mdir / ".metadata_never_index")]
        recipe = prof["recipe"]

        if recipe.get("omlx_recipe"):
            rc_file = mdir / "m2m_omlx_recipe.txt"
            rc_file.write_text(recipe["omlx_recipe"] + "\n", encoding="utf-8", newline="\n")
            written_files.append(str(rc_file))

        raw_cmd = recipe.get("launch_cmd") or f"# Import {mdir / 'm2m_omlx_recipe.txt'} into oMLX for {rec.name}"
        personalized_cmd = raw_cmd.replace(f"/path/to/{rec.meta['source_repo'].split('/')[-1]}", str(mdir)).replace("/path/to/model", str(mdir))

        runner_sh = mdir / "run_m2m_optimized.sh"
        script_lines = [
            "#!/usr/bin/env bash",
            f"# Auto-generated by Model2Metal MCP (profile: {prof['profile_id']})",
            "set -euo pipefail",
            f'echo "=== Model2Metal Optimal Runner: {rec.name} ({prof["quantization"]}) ==="',
            'if [ "$(uname -s)" = "Darwin" ]; then',
            '  CUR=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)',
            f'  if [ "$CUR" -lt {lim} ]; then',
            f'    echo "[Tip] Unlock full Metal wired memory first: sudo sysctl iogpu.wired_limit_mb={lim} iogpu.wired_lwm_mb={lwm}"',
            "  fi",
            "fi",
            personalized_cmd,
            "",
        ]
        runner_sh.write_text("\n".join(script_lines), encoding="utf-8", newline="\n")
        try:
            runner_sh.chmod(runner_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass
        written_files.append(str(runner_sh))

        return {
            "slug": rec.slug,
            "profile_id": prof["profile_id"],
            "engine": prof["engine"],
            "quantization": prof["quantization"],
            "written_files": written_files,
            "sysctl_recommended": f"sudo sysctl iogpu.wired_limit_mb={lim} iogpu.wired_lwm_mb={lwm}",
            "omlx_recipe": recipe.get("omlx_recipe"),
            "run_script": str(runner_sh),
            "notes": prof.get("notes", ""),
        }

    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method = msg.get("method", "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications have no id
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
