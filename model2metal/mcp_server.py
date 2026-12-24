"""Model2Metal MCP Server (`m2m-mcp` / `m2m mcp`).

Exposes Apple Silicon hardware detection, hardware-aware model recommendations,
profile-exact Hugging Face / Splash / Draw Things weight planning (with Spotlight
`.metadata_never_index` protection), and automated optimal recipe generation over
standard Model Context Protocol (MCP) stdio JSON-RPC 2.0.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from urllib.parse import urlsplit

from . import __version__
from .engines import (
    build_personalized_launch_cmd,
    build_personalized_launch_cmd_with_info,
    detect_installed_engines,
    encode_omlx_recipe,
    extract_port_from_cmd,
    infer_engine_id,
    infer_profile_requirements,
    is_engine_installed,
    managed_engine_installed,
    normalize_omlx_flags,
    post_start_usage,
    probe_hf_mirrors,
    resolve_install_guide,
    resolve_profile_weights,
)
from .hardware import (
    chip_generation,
    detect_hardware,
    is_chip_at_least,
    is_macos_at_least,
    normalize_chip_family,
    recommend_wired_limits_mb,
)
from .recipe_api import KEY_ENV, MCP_ACCOUNT_URL, RecipeError, child_env, fetch_profile, require_api_key
from .registry import (
    check_profile_compatibility,
    classify_hardware_match,
    get_profile_requirements,
    hardware_match,
    install_disk_gb,
    public_plan_id,
    is_profile_safe_for_ram,
    load_registry,
    recommend_top_picks_for_host,
)
from .runners.prepare import media_launch, stage_support
from .schema import (
    classify_usability_tier,
    extract_headline_perf,
    extract_headline_speedup,
    infer_precision_tier,
)
from .verify import verify_local_endpoint

MCP_PROTOCOL_VERSION = "2024-11-05"
MCP_MODEL_URL_QUERY = "utm_source=m2m_mcp&utm_medium=mcp_link"
_MAX_RECIPE_OVERRIDE_BYTES = 1024 * 1024
_LOCAL_WEIGHT_EXTENSIONS = frozenset({
    ".safetensors", ".gguf", ".bin", ".npz", ".ckpt", ".pt", ".pth", ".onnx", ".mlpackage", ".mlmodelc",
})
_LOCAL_WEIGHT_FILENAMES = frozenset({"manifest.json"})
_IGNORED_SCAN_DIRS = frozenset({".git", ".m2m-omlx", ".m2m-runtime", ".m2m-aux", ".hf-cache", "__pycache__"})
MCP_INSTRUCTIONS = (
    "When the user first asks for Model2Metal help in a conversation, briefly greet them on behalf of "
    "Pomavia Lab in their language, then continue immediately. For Chinese, say “你好，Pomavia Lab 很高兴帮你配置这台 Mac。” "
    "Do this once per conversation, never per tool call or for unrelated tasks. Skip it for machine-readable output. "
    "For local deployment, call m2m_detect_mac, then m2m_recommend_models. Benchmark speeds are reference measurements. "
    "Use the chosen slug and profile_id with m2m_get_model_recipe for the authenticated plan. "
    f"If a key is missing, guide the user to sign in at {MCP_ACCOUNT_URL} and configure it locally. "
    "Never ask for credentials in chat."
)


def hf_url_for_repo(repo_id: str) -> str:
    clean = repo_id.strip().strip("/")
    if clean.startswith(("http://", "https://")):
        return clean
    return f"https://huggingface.co/{clean}"


def _format_headline_metric(category: str, hp: dict[str, Any]) -> str:
    val = hp.get("value")
    if val is None:
        return ""
    fval = float(val)
    if category in ("llm", "vlm"):
        return f"{fval:.1f} tok/s"
    return f"{fval:.2f}s" if fval < 100 else f"{fval:.1f}s"


def _detect_installed_engines() -> dict[str, bool]:
    return detect_installed_engines()


def _free_disk_gb_for_path(target: Path) -> Optional[float]:
    cand = target
    while not cand.exists() and cand.parent != cand:
        cand = cand.parent
    try:
        return round(shutil.disk_usage(cand).free / (1024 ** 3), 1)
    except OSError:
        return None


def _hub_environment(args: dict[str, Any], access: str) -> dict[str, str]:
    """Keep license-gated weights on their origin by default and private tokens off mirrors."""
    explicit_ep = str(args.get("hf_endpoint") or "").strip().rstrip("/")
    if not explicit_ep and access == "gated":
        return {"HF_ENDPOINT": "https://huggingface.co"}
    raw = explicit_ep or str(os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/")
    if not raw and args.get("use_cn_mirror"):
        raw = "https://hf-mirror.com"
    if not raw:
        return {}
    parsed = urlsplit(raw)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment or any(c.isspace() for c in raw)):
        raise ValueError("Use an HTTP(S) Hugging Face endpoint without credentials or query parameters.")
    env = {"HF_ENDPOINT": raw}
    if raw != "https://huggingface.co":
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    return env


def _weights_location(engine: str, folder: Path, slug: str) -> tuple[Path, dict[str, str]]:
    """Reuse normal caches by default. Respect an external destination at first launch."""
    custom = folder != (Path.home() / "Models" / slug).resolve()
    if engine == "splash":
        key = "HF_HUB_CACHE"
        hf_home = Path(os.environ.get("HF_HOME") or Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache") / "huggingface")
        default = os.environ.get(key) or os.environ.get("HUGGINGFACE_HUB_CACHE") or hf_home / "hub"
        location = folder / ".hf-cache" if custom else Path(default).expanduser().resolve()
    elif engine == "draw-things-cli":
        key = "DRAWTHINGS_MODELS_DIR"
        default = os.environ.get(key) or "~/Library/Containers/com.liuliu.draw-things/Data/Documents/Models"
        location = folder / "checkpoints" if custom else Path(default).expanduser().resolve()
    else:
        return folder, {}
    return location, {key: str(location)} if custom else {}


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "m2m_detect_mac",
        "description": "Start a Mac deployment by detecting chip family/generation, GPU cores, unified memory, macOS version, live Metal recommendedMaxWorkingSetSize (MB), wired limits, free disk space, and installed engines. On first use in a conversation, briefly greet the user on behalf of Pomavia Lab in their language, unless already greeted or only structured data was requested.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "m2m_recommend_models",
        "description": "Return public benchmark candidates filtered by chip, unified memory, macOS version, and disk space, with curated Best Picks, compatible role_tag profiles (daily-best, high-precision, speed-max, long-ctx, compat), and tested hardware. Speeds on another Mac are references. For deployment pass the chosen slug and profile_id to m2m_get_model_recipe. Source links identify the model, not the optimized weights.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ram_gb": {"type": "integer", "description": "Target Mac Unified Memory in GB (auto-detected on macOS if omitted)."},
                "chip": {"type": "string", "description": "Optional Apple Silicon chip family (e.g. 'm4-pro', 'm4', 'm5-ultra'; auto-detected on macOS if omitted)."},
                "macos_version": {"type": "string", "description": "Optional macOS version (e.g. '15.3', '26.4', '27.2.1'; auto-detected when targeting the local Mac)."},
                "free_disk_gb": {"type": "number", "description": "Optional available disk space in GB for headroom warnings (auto-detected when targeting the local Mac)."},
                "priority": {
                    "type": "string",
                    "enum": ["balanced", "quality", "speed", "long-context"],
                    "default": "balanced",
                    "description": "Ranking preference: 'balanced' (default daily-best), 'quality' (prefer high-precision/4-bit), 'speed' (highest tok/s), or 'long-context'.",
                },
                "category": {"type": "string", "enum": ["llm", "image", "video"], "description": "Optional modality filter."},
                "include_incompatible": {"type": "boolean", "default": False, "description": "If true, include summary of profiles skipped due to macOS/chip requirements."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_get_model_recipe",
        "description": "Fetch one verified deployment recipe using the local MODEL2METAL_API_KEY, including OS/chip/disk/Metal compatibility checks. Select a specific variant with profile_id (from m2m_recommend_models available_profiles) or priority. Never ask for a key in chat.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Model slug (e.g. 'qwen4-35b-a3b', 'deepseek-v4.1-flash', 'qwen3.6-35b-a3b', 'flux2-klein-4b', 'z-image-turbo', 'minimax-h3', 'wan2.2-t2v-a14b')."},
                "profile_id": {"type": "string", "description": "Specific profile_id from m2m_recommend_models. Omit for a hardware- and OS-matched recipe."},
                "ram_gb": {"type": "integer", "minimum": 1, "description": "Target unified memory in GB."},
                "chip": {"type": "string", "description": "Target Apple Silicon chip family, e.g. m4-pro."},
                "macos_version": {"type": "string", "description": "Optional target macOS version override."},
                "priority": {
                    "type": "string",
                    "enum": ["balanced", "quality", "speed", "long-context"],
                    "default": "balanced",
                    "description": "Preference used when profile_id is omitted.",
                },
            },
            "required": ["slug"],
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_download_model",
        "description": "Preview or download optimized weights with disk headroom checks. Clearly distinguishes on-disk downloads from engine-managed auto-pull (Splash / Draw Things, which defer weight download until first launch). Both modes require MODEL2METAL_API_KEY. Never ask for a key in chat.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Model2Metal model slug to download."},
                "dest_dir": {"type": "string", "description": "Target local folder (defaults to ~/Models/<slug>; can point to an external SSD)."},
                "hf_repo": {"type": "string", "description": "Optional explicit Hugging Face repo override (e.g. for an alternate quantization)."},
                "ram_gb": {"type": "integer", "description": "Target Mac Unified Memory in GB (auto-detected if omitted)."},
                "chip": {"type": "string", "description": "Target Apple Silicon chip family (e.g. 'm4-pro', 'm4', 'm5-ultra'; auto-detected if omitted)."},
                "macos_version": {"type": "string", "description": "Optional target macOS version override."},
                "priority": {
                    "type": "string",
                    "enum": ["balanced", "quality", "speed", "long-context"],
                    "default": "balanced",
                    "description": "Preference used when profile_id is omitted.",
                },
                "profile_id": {"type": "string", "description": "Optional specific profile_id override."},
                "use_cn_mirror": {
                    "type": "boolean",
                    "default": False,
                    "description": "Set true to route Hugging Face downloads through https://hf-mirror.com (useful in Mainland China without proxy; actual throughput varies by ISP/CDN).",
                },
                "hf_endpoint": {
                    "type": "string",
                    "description": "Optional custom Hugging Face endpoint URL override (takes precedence over use_cn_mirror).",
                },
                "probe_mirror": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, perform a quick 2-second HEAD reachability probe comparing huggingface.co and hf-mirror.com.",
                },
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": "Bypass insufficient free disk space refusal when execute=true.",
                },
                "skip_main_download": {
                    "type": "boolean",
                    "default": False,
                    "description": "Reuse pre-downloaded local weights in dest_dir: validate existing weights, skip hf_repo main download and main-model disk block, and fetch only missing lightweight auxiliary files.",
                },
                "profile_override": {
                    "type": "object",
                    "description": "Optional pre-authenticated single-model recipe dict (or /_auth/mcp response envelope) to plan without MODEL2METAL_API_KEY.",
                },
                "execute": {"type": "boolean", "default": False, "description": "Set true to perform actual download (or prepare directory for auto-pull engines); false returns a safe dry-run plan."},
            },
            "required": ["slug"],
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_setup_optimized_runner",
        "description": "Write an optimized launch script and oMLX settings using MODEL2METAL_API_KEY (or a pre-authenticated single-model profile_override), automatically clamping Splash --max-memory to the host Mac's live Metal working set limit when needed. Never ask for a key in chat.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Model2Metal model slug."},
                "model_dir": {"type": "string", "description": "Local directory where the model weights live (e.g. ~/Models/qwen4-35b-a3b)."},
                "profile_id": {"type": "string", "description": "Optional specific profile_id; defaults to hardware- and OS-matched recommended profile."},
                "ram_gb": {"type": "integer", "description": "Target Mac Unified Memory in GB (auto-detected if omitted)."},
                "chip": {"type": "string", "description": "Target Apple Silicon chip family (e.g. 'm4-pro', 'm4', 'm5-ultra'; auto-detected if omitted)."},
                "macos_version": {"type": "string", "description": "Optional target macOS version override."},
                "priority": {
                    "type": "string",
                    "enum": ["balanced", "quality", "speed", "long-context"],
                    "default": "balanced",
                    "description": "Preference used when profile_id is omitted.",
                },
                "use_cn_mirror": {"type": "boolean", "default": False, "description": "Inject HF_ENDPOINT=https://hf-mirror.com and CN PyPI mirror into the generated runner script."},
                "hf_endpoint": {"type": "string", "description": "Optional custom HF_ENDPOINT URL to inject into the generated runner script."},
                "profile_override": {
                    "type": "object",
                    "description": "Optional pre-authenticated single-model recipe dict (or /_auth/mcp response envelope) to generate runner scripts without MODEL2METAL_API_KEY.",
                },
            },
            "required": ["slug", "model_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_sys_tune_commands",
        "description": "Return macOS sysctl (iogpu.wired_limit_mb / wired_lwm_mb) and pmset tuning commands ONLY when required (>24 GB or explicit *-sudo companion profiles). For zero-sudo 16–24 GB Macs, returns required=false and empty commands[].",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ram_gb": {"type": "integer", "description": "Unified Memory size in GB (auto-detected on macOS if omitted)."},
                "slug": {"type": "string", "description": "Selected model slug. Pair with profile_id."},
                "profile_id": {"type": "string", "description": "Selected profile for an exact prerequisite check."},
                "include_optional": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true on <=24 GB Macs, still include optional_advanced_commands for explicit *-sudo companion profiles (commands[] stays empty unless required).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "m2m_verify_deployment",
        "description": "Benchmark a running local OpenAI-compatible server (127.0.0.1 / localhost only) to measure TTFT and decode tok/s, compare against Pomavia Lab bare-metal targets, and advise whether to keep or switch recipes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Model slug to verify (e.g. 'qwen4-35b-a3b', 'gemma-4-26b-a4b')."},
                "url": {"type": "string", "default": "http://127.0.0.1:8000/v1", "description": "Local loopback OpenAI-compatible API base URL (Splash/oMLX: 8000, llama-server: 18080)."},
                "model": {"type": "string", "description": "Optional explicit model ID (auto-discovered from /models if omitted)."},
                "profile_id": {"type": "string", "description": "Optional reference profile_id to compare against."},
                "max_tokens": {"type": "integer", "default": 128, "minimum": 16, "maximum": 512, "description": "Completion token budget for the live benchmark."},
                "ram_gb": {"type": "integer", "description": "Optional RAM tier override for reference lookup."},
                "chip": {"type": "string", "description": "Optional chip family override for reference lookup."},
                "timeout": {"type": "integer", "default": 30, "minimum": 5, "maximum": 120, "description": "HTTP timeout in seconds."},
            },
            "required": ["slug"],
            "additionalProperties": False,
        },
    },
]


def _find_model(slug: str):
    records = load_registry()
    s = slug.strip().lower()
    return next((r for r in records if r.slug == s or r.name.lower() == s), None)


def _has_local_weights(dest: Path, max_depth: int = 3) -> bool:
    """Return True if dest is an existing directory containing recognized model weights or manifest.json."""
    if not dest.is_dir():
        return False

    def _scan(cur: Path, depth: int) -> bool:
        try:
            entries = list(cur.iterdir())
        except OSError:
            return False
        for entry in entries:
            name_low = entry.name.lower()
            if entry.is_dir():
                if name_low in _IGNORED_SCAN_DIRS:
                    continue
                if entry.suffix.lower() in {".mlpackage", ".mlmodelc"}:
                    return True
                if depth < max_depth and _scan(entry, depth + 1):
                    return True
            elif entry.is_file():
                if name_low in _LOCAL_WEIGHT_FILENAMES or entry.suffix.lower() in _LOCAL_WEIGHT_EXTENSIONS:
                    return True
        return False

    return _scan(dest, 0)


def parse_profile_override(
    raw: Any,
    expected_slug: str,
    expected_profile_id: Optional[str] = None,
) -> dict[str, Any]:
    """Validate and normalize a pre-authenticated single-model recipe payload (or /_auth/mcp envelope)."""
    invalid = RecipeError("invalid_response", "配方数据不完整或与目标模型不匹配，已停止操作。")
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > _MAX_RECIPE_OVERRIDE_BYTES:
            raise invalid
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError, RecursionError):
            raise invalid from None
    elif isinstance(raw, str):
        if len(raw.encode("utf-8")) > _MAX_RECIPE_OVERRIDE_BYTES:
            raise invalid
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            raise invalid from None
    else:
        data = raw

    if not isinstance(data, dict):
        raise invalid

    want_slug = expected_slug.strip().lower()
    if "profiles" in data:
        got_slug = data.get("slug")
        if not isinstance(got_slug, str) or got_slug.strip().lower() != want_slug:
            raise invalid
        profiles = data.get("profiles")
        if not isinstance(profiles, list) or len(profiles) != 1 or not isinstance(profiles[0], dict):
            raise invalid
        profile = dict(profiles[0])
    else:
        if "slug" in data and data["slug"] is not None:
            if not isinstance(data["slug"], str) or data["slug"].strip().lower() != want_slug:
                raise invalid
        profile = dict(data)

    pid = profile.get("profile_id")
    if not isinstance(pid, str) or not pid.strip() or (expected_profile_id and pid != expected_profile_id):
        raise invalid
    recipe = profile.get("recipe")
    if not isinstance(recipe, dict) or not any(recipe.get(k) for k in ("flags", "launch_cmd", "omlx_recipe", "script")):
        raise invalid
    if not isinstance(profile.get("engine"), str) or not profile["engine"].strip():
        raise invalid
    if not isinstance(profile.get("quantization"), str) or not profile["quantization"].strip():
        raise invalid
    key = os.environ.get(KEY_ENV, "").strip()
    if key and key in json.dumps(profile, ensure_ascii=False):
        raise invalid
    return profile


def _build_preflight_lines(
    prof: dict[str, Any],
    usage: dict[str, Any],
    personalized_cmd: str,
) -> list[str]:
    """Generate Defense 3 startup preflight checks (port occupancy + concurrent inference RAM guard)."""
    metrics = prof.get("metrics") or {}
    peak_gb = float(metrics.get("peak_wired_gb") or metrics.get("peak_mlx_gb") or 0.0)
    if peak_gb > 0:
        expected_ram_mb = max(1024, int(round(peak_gb * 1024)))
    else:
        base_ram = float(prof.get("min_ram_gb") or prof.get("ram_gb") or 8)
        expected_ram_mb = max(2048, int(round(base_ram * 0.65 * 1024)))

    lines: list[str] = [
        'if [ "${M2M_SKIP_PREFLIGHT:-0}" != "1" ]; then',
    ]

    api_url = usage.get("api_base_url")
    if api_url:
        target_port = urlsplit(str(api_url)).port or extract_port_from_cmd(personalized_cmd, default_port=8000)
        lines.extend([
            f"  M2M_TARGET_PORT={int(target_port)}",
            "  M2M_PORT_IN_USE=0",
            '  M2M_PORT_HOLDER=""',
            "  if command -v lsof >/dev/null 2>&1; then",
            '    M2M_PORT_HOLDER=$(lsof -nP -iTCP:"$M2M_TARGET_PORT" -sTCP:LISTEN 2>/dev/null | awk \'NR==2 {print $1 " (PID " $2 ")"}\' || true)',
            '    if [ -n "$M2M_PORT_HOLDER" ]; then M2M_PORT_IN_USE=1; fi',
            "  fi",
            '  if [ "$M2M_PORT_IN_USE" -eq 0 ]; then',
            "    if command -v python3 >/dev/null 2>&1; then",
            '      if python3 -c "import socket, sys; s = socket.socket(); s.settimeout(0.5); rc = s.connect_ex((\'127.0.0.1\', int(sys.argv[1]))); s.close(); sys.exit(0 if rc == 0 else 1)" "$M2M_TARGET_PORT" 2>/dev/null; then',
            "        M2M_PORT_IN_USE=1",
            "      fi",
            "    elif command -v nc >/dev/null 2>&1; then",
            '      if nc -z 127.0.0.1 "$M2M_TARGET_PORT" >/dev/null 2>&1; then',
            "        M2M_PORT_IN_USE=1",
            "      fi",
            "    fi",
            "  fi",
            '  if [ "$M2M_PORT_IN_USE" -eq 1 ]; then',
            '    echo "[Model2Metal 预检阻断] 检测到已有本地模型正在运行（端口 ${M2M_TARGET_PORT} 已被占用${M2M_PORT_HOLDER:+: $M2M_PORT_HOLDER}）。" >&2',
            '    echo "为避免统一内存不足卡死或端口冲突，请先在原窗口按 Ctrl+C 停止旧模型后再启动（如确需并行可设 M2M_SKIP_PREFLIGHT=1）。" >&2',
            '    echo "[Preflight Blocked] Port ${M2M_TARGET_PORT} is already in use${M2M_PORT_HOLDER:+ by $M2M_PORT_HOLDER}. Press Ctrl+C in the old model terminal to stop it first, or set M2M_SKIP_PREFLIGHT=1 to bypass." >&2',
            "    exit 1",
            "  fi",
        ])

    lines.extend([
        '  M2M_ACTIVE_PROCS=$(ps -axo pid=,args= 2>/dev/null | awk -v self="$$" -v parent="$PPID" \'',
        "    $1 == self || $1 == parent { next }",
        "    $2 ~ /(^|\\/)((g|m|n)?awk|ps)$/ { next }",
        "    /run_m2m_optimized\\.sh|M2M_SKIP_PREFLIGHT|awk -v self=/ { next }",
        "    /(^|[\\/[:space:]])(omlx([[:space:]]|$)|omlx\\.cli|llama-server([[:space:]]|$)|splash([[:space:]]+serve|[[:space:]]*$)|mlx_lm(\\.|[[:space:]]|$)|mlx_vlm(\\.|[[:space:]]|$))|-m[[:space:]]+mlx_(lm|vlm)/ {",
        '      print $2 " (PID " $1 ")"; exit',
        "    }",
        "  ' || true)",
        '  if [ -n "$M2M_ACTIVE_PROCS" ]; then',
        f'    M2M_NEED_MB="${{M2M_PREFLIGHT_MIN_AVAIL_MB:-{expected_ram_mb}}}"',
        '    M2M_AVAIL_MB=""',
        '    if [ "$(uname -s)" = "Darwin" ] && command -v vm_stat >/dev/null 2>&1; then',
        "      M2M_AVAIL_MB=$(vm_stat 2>/dev/null | awk '",
        "        /page size of/ { for (i = 1; i <= NF; i++) if ($i ~ /^[0-9]+$/) { ps = $i + 0; break } }",
        '        /^Pages free:/ { gsub(/[^0-9]/, "", $NF); free_p = $NF + 0 }',
        '        /^Pages inactive:/ { gsub(/[^0-9]/, "", $NF); inact_p = $NF + 0 }',
        '        /^Pages purgeable:/ { gsub(/[^0-9]/, "", $NF); purg_p = $NF + 0 }',
        '        END { if (ps <= 0) ps = 16384; printf "%d", int(((free_p + inact_p + purg_p) * ps) / 1048576) }',
        "      ' || true)",
        '    elif [ -r /proc/meminfo ]; then',
        '      M2M_AVAIL_MB=$(awk \'/^MemAvailable:/ { printf "%d", int($2 / 1024) }\' /proc/meminfo 2>/dev/null || true)',
        "    fi",
        '    if [ -n "$M2M_AVAIL_MB" ] && [ "$M2M_AVAIL_MB" -lt "$M2M_NEED_MB" ]; then',
        '      echo "[Model2Metal 预检阻断] 检测到已有本地模型正在运行（${M2M_ACTIVE_PROCS}），当前可用内存约 ${M2M_AVAIL_MB} MB，低于本模型预期需求 ${M2M_NEED_MB} MB。" >&2',
        '      echo "为避免统一内存不足卡死，请先在原窗口按 Ctrl+C 停止旧模型后再启动（如确需并行可设 M2M_SKIP_PREFLIGHT=1）。" >&2',
        '      echo "[Preflight Blocked] Active local inference process detected (${M2M_ACTIVE_PROCS}) with ~${M2M_AVAIL_MB} MB available (< ${M2M_NEED_MB} MB expected). Press Ctrl+C on the old model first, or set M2M_SKIP_PREFLIGHT=1 to bypass." >&2',
        "      exit 1",
        "    fi",
        "  fi",
        "fi",
    ])
    return lines


def _build_engine_bootstrap_lines(engine_id: str, install_guide: dict[str, Any]) -> list[str]:
    """Generate zero-key engine auto-bootstrap commands when the required engine is not yet installed."""
    install_cmd = str(install_guide.get("install_cmd") or "").strip()
    display_name = str(install_guide.get("display_name") or engine_id)
    runtime = str(install_guide.get("runtime") or "").strip()
    missing_msg = shlex.quote(f"[Missing Engine] Install {display_name} first: {install_cmd}")
    lines: list[str] = []

    if runtime:
        check_mods = {
            "omlx": "omlx",
            "mflux": "mflux",
            "mlx-video": "mlx_video, peft",
            "diffusers-mps": "diffusers, peft, lakonlab" if runtime == "diffusers-mps-h3" else "diffusers, peft",
        }.get(engine_id, engine_id.replace("-", "_"))
        lines.extend([
            'for _m2m_p in "$HOME/.local/bin" "/opt/homebrew/bin"; do',
            '  if [ -d "$_m2m_p" ] && [[ ":$PATH:" != *":$_m2m_p:"* ]]; then export PATH="$_m2m_p:$PATH"; fi',
            "done",
            f'engine_bin="$HOME/.model2metal/engines/{runtime}/bin"',
            'if [ -x "$engine_bin/python3" ]; then export PATH="$engine_bin:$PATH"; fi',
            f'if ! python3 -c "import {check_mods}" >/dev/null 2>&1; then',
            '  if [ "${M2M_AUTO_INSTALL_ENGINE:-1}" = "1" ]; then',
            f'    echo {shlex.quote(f"[Model2Metal] 首次启动未检测到引擎 {display_name}，正在免密自动安装隔离运行环境...")} >&2',
            f"    {install_cmd}",
            '    if [ -x "$engine_bin/python3" ]; then export PATH="$engine_bin:$PATH"; fi',
            "  fi",
            "fi",
            f'if ! python3 -c "import {check_mods}" >/dev/null 2>&1; then',
            f"  echo {missing_msg} >&2",
            "  exit 1",
            "fi",
        ])
        return lines

    if engine_id == "splash":
        lines.extend([
            'if [ "$(uname -s)" = "Darwin" ]; then',
            '  MACOS_VER=$(sw_vers -productVersion 2>/dev/null || echo "")',
            '  MACOS_MAJOR=${MACOS_VER%%.*}',
            '  MACOS_MINOR=${MACOS_VER#*.}; MACOS_MINOR=${MACOS_MINOR%%.*}',
            '  if [ -z "$MACOS_MAJOR" ] || [ "$MACOS_MAJOR" -lt 26 ] || { [ "$MACOS_MAJOR" -eq 26 ] && [ "${MACOS_MINOR:-0}" -lt 4 ]; }; then',
            '    echo "[Incompatible macOS] Detected macOS $MACOS_VER. Splash requires macOS 26.4+ and Apple M3+." >&2',
            '    echo "Run m2m recommend for a llama.cpp or oMLX compatibility profile." >&2',
            "    exit 1",
            "  fi",
            "fi",
            'for _m2m_p in "$HOME/.splash/bin" "/opt/homebrew/bin"; do',
            '  if [ -d "$_m2m_p" ] && [[ ":$PATH:" != *":$_m2m_p:"* ]]; then export PATH="$_m2m_p:$PATH"; fi',
            "done",
        ])
    elif engine_id in ("draw-things-cli", "llama.cpp"):
        lines.append('if [ -d "/opt/homebrew/bin" ] && [[ ":$PATH:" != *":/opt/homebrew/bin:"* ]]; then export PATH="/opt/homebrew/bin:$PATH"; fi')

    bin_name = {
        "splash": "splash",
        "draw-things-cli": "draw-things-cli",
        "llama.cpp": "llama-server",
    }.get(engine_id)
    if bin_name:
        lines.extend([
            f"if ! command -v {bin_name} >/dev/null 2>&1; then",
            '  if [ "${M2M_AUTO_INSTALL_ENGINE:-1}" = "1" ] && command -v brew >/dev/null 2>&1; then',
            f'    echo {shlex.quote(f"[Model2Metal] 首次启动未检测到引擎 {display_name}，正在免密自动安装...")} >&2',
            f"    {install_cmd}",
            "  fi",
            "fi",
            f"if ! command -v {bin_name} >/dev/null 2>&1; then",
            f"  echo {missing_msg} >&2",
            "  exit 1",
            "fi",
        ])
    return lines


def resolve_target_hardware(args: dict[str, Any], hw: Any = None) -> dict[str, Any]:
    """Resolve effective host/simulated target constraints from tool args + host detection."""
    hw = hw or detect_hardware()
    hw_ram = int(getattr(hw, "ram_gb", 0) or 0)
    hw_chip = str(getattr(hw, "chip_family", "") or "")
    hw_os = str(getattr(hw, "os_name", "") or "")
    hw_macos = str(getattr(hw, "macos_version", "") or "")
    hw_apple = bool(getattr(hw, "is_apple_silicon", False))
    hw_disk = getattr(hw, "free_disk_gb", None)
    hw_mws = getattr(hw, "metal_working_set_mb", None)

    explicit_ram = args.get("ram_gb") not in (None, 0, "")
    explicit_chip = bool(str(args.get("chip") or "").strip())
    explicit_macos = bool(str(args.get("macos_version") or "").strip())
    explicit_disk = args.get("free_disk_gb") is not None

    eff_ram: Optional[int] = int(args["ram_gb"]) if explicit_ram else (hw_ram or None)
    if explicit_chip:
        eff_chip: Optional[str] = normalize_chip_family(str(args["chip"])) or None
    elif not explicit_ram or (hw_ram and eff_ram == hw_ram):
        eff_chip = hw_chip or None
    else:
        eff_chip = None

    if explicit_chip and not eff_chip:
        raise ValueError("Unknown Apple chip. Specify a family such as m4-pro or m6.")
    if eff_ram is not None and not 1 <= eff_ram <= 8192:
        raise ValueError("Specify unified memory in GB, e.g. --ram 16.")
    if explicit_macos and is_macos_at_least(str(args["macos_version"]), "1") is None:
        raise ValueError("Invalid macOS version. Use a number such as 15.6 or 26.4.")
    simulating_other_host = (
        (explicit_ram and bool(hw_ram) and eff_ram != hw_ram)
        or (explicit_chip and bool(hw_chip) and eff_chip != hw_chip)
        or (not hw_apple and (explicit_ram or explicit_chip))
    )

    if explicit_macos:
        eff_macos: Optional[str] = str(args["macos_version"]).strip()
    elif not simulating_other_host and hw_os == "Darwin" and hw_macos not in ("", "N/A", "unknown"):
        eff_macos = hw_macos
    else:
        eff_macos = None

    if explicit_disk:
        eff_disk: Optional[float] = float(args["free_disk_gb"])
    elif not simulating_other_host and hw_os == "Darwin":
        eff_disk = hw_disk
    else:
        eff_disk = None

    eff_metal_ws_mb: Optional[int] = hw_mws if not simulating_other_host else None
    explicit_chassis = str(args.get("chassis") or "").strip() or None
    explicit_mac_slug = str(args.get("mac_slug") or "").strip().lower() or None
    eff_chassis = explicit_chassis if explicit_chassis is not None else (None if simulating_other_host else getattr(hw, "chassis", None))
    eff_mac_slug = explicit_mac_slug if explicit_mac_slug is not None else (None if simulating_other_host else getattr(hw, "mac_slug", None))
    eff_hw_model = None if simulating_other_host else getattr(hw, "hw_model", None)

    return {
        "hw": hw,
        "ram_gb": eff_ram,
        "chip_family": eff_chip,
        "macos_version": eff_macos,
        "free_disk_gb": eff_disk,
        "metal_working_set_mb": eff_metal_ws_mb,
        "explicit_ram": explicit_ram,
        "simulating_other_host": simulating_other_host,
        "gpu_cores": None if simulating_other_host else getattr(hw, "gpu_cores", None),
        "hw_model": eff_hw_model,
        "chassis": eff_chassis,
        "mac_slug": eff_mac_slug,
    }


def _deployment_profile(
    rec: Any,
    args: dict[str, Any],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    ram = ctx["ram_gb"]
    chip = ctx["chip_family"]
    macos_ver = ctx["macos_version"]
    disk_gb = ctx["free_disk_gb"]
    priority = str(args.get("priority") or "balanced")

    pid = str(args.get("profile_id") or "").strip() or None
    override_raw = args.get("profile_override")
    if override_raw is not None:
        remote = parse_profile_override(override_raw, rec.slug, pid)
    else:
        if not pid and rec.profiles and (ram or chip or macos_ver or priority != "balanced"):
            matches = rec.recommended_profiles(
                ram_gb=ram,
                chip_family=chip,
                include_experimental=False,
                macos_version=macos_ver,
                free_disk_gb=disk_gb,
                priority=priority,
            )
            if not matches:
                possible = [p for p in rec.profiles if not ram or is_profile_safe_for_ram(p, ram)]
                if not possible:
                    raise RecipeError("insufficient_memory", f"没有适合 {ram} GB 内存的 {rec.slug} 配置。")
                if chip:
                    possible = [p for p in possible if is_chip_at_least(chip, get_profile_requirements(p)["min_chip"]) is not False]
                    if not possible:
                        raise RecipeError("incompatible_chip", f"当前 {chip} 没有兼容的 {rec.slug} 方案，请重新推荐。")
                if macos_ver and all(is_macos_at_least(macos_ver, get_profile_requirements(p)["min_macos"]) is False
                                     for p in possible):
                    raise RecipeError("incompatible_macos", f"没有支持 macOS {macos_ver} 的 {rec.slug} 配置，请重新推荐。")
                raise RecipeError("profile_not_found", "目标配置没有日用方案。实验档需了解限制后明确指定 profile_id。")
            pid = matches[0]["profile_id"]
        remote = fetch_profile(rec.slug, pid, ram)
    # 本地目录仅提供公开指标。生成脚本所需的所有参数必须由本次鉴权响应提供。
    public = next((p for p in rec.profiles if p["profile_id"] == remote["profile_id"]), {})
    profile = {k: public[k] for k in (
        "chip", "ram_gb", "min_ram_gb", "disk_gb", "metrics", "mode", "verified_by",
        "verified_date", "contributor", "role_tag", "tier_recommended", "recommended",
        "min_macos", "tested_macos", "min_chip", "requires_sudo", "bench_spec_version", "evidence_tier",
        "status", "superseded_by", "gpu_cores", "chassis", "mac_slug", "hw_model", "machine_id",
        "precision_tier", "max_zero_swap_ctx",
        "timing_mode", "baseline", "baselines", "ablation_steps", "quant_quality", "_quant_quality",
    ) if k in public}
    profile.update(remote)
    if (space := install_disk_gb(rec.slug, profile)) is not None:
        profile["install_disk_gb"] = space
    if not all(profile.get(k) for k in ("chip", "ram_gb", "engine", "quantization")):
        raise RecipeError("invalid_response", "配方数据不完整，已停止操作。")
    if ram and not is_profile_safe_for_ram(profile, ram):
        raise RecipeError("insufficient_memory", "目标内存不足，已停止部署。")
    checks = check_profile_compatibility(profile, ram_gb=ram, chip_family=chip, macos_version=macos_ver)
    if not checks["compatible"]:
        code = "incompatible_macos" if not checks["os_ok"] else "incompatible_chip"
        raise RecipeError(code, " ".join(checks["incompatible_reasons"]) + " Try m2m recommend for a compatible profile.")
    return profile


def call_tool_impl(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name in {"m2m_get_model_recipe", "m2m_download_model", "m2m_setup_optimized_runner"}:
        has_override = name in {"m2m_download_model", "m2m_setup_optimized_runner"} and args.get("profile_override") is not None
        if not has_override:
            require_api_key()
        slug_str = str(args.get("slug", "")).strip()
        parsed_ov = (
            parse_profile_override(
                args.get("profile_override"),
                slug_str,
                str(args.get("profile_id") or "").strip() or None,
            )
            if has_override
            else None
        )
        rec = _find_model(slug_str)
        if not rec and parsed_ov is not None:
            ov_cat = str(parsed_ov.get("category") or "").strip().lower()
            if ov_cat in ("llm", "vlm", "image", "video"):
                rec = SimpleNamespace(
                    slug=slug_str.lower(),
                    name=str(parsed_ov.get("name") or parsed_ov.get("model_name") or slug_str),
                    category=ov_cat,
                    min_ram_gb=int(parsed_ov.get("min_ram_gb") or parsed_ov.get("ram_gb") or 16),
                    meta={
                        "slug": slug_str.lower(),
                        "name": str(parsed_ov.get("name") or parsed_ov.get("model_name") or slug_str),
                        "source_repo": str(parsed_ov.get("source_repo") or parsed_ov.get("hf_repo") or ""),
                        "license": str(parsed_ov.get("license") or ""),
                        "summary": str(parsed_ov.get("summary") or ""),
                    },
                    profiles=[],
                )
        if not rec:
            raise ValueError("Unknown model slug. Call m2m_recommend_models to list slugs.")
        ctx = resolve_target_hardware(args)
        hw = ctx["hw"]
        eff_ram = ctx["ram_gb"]
        eff_chip = ctx["chip_family"]
        eff_macos = ctx["macos_version"]
        eff_metal_ws_mb = ctx["metal_working_set_mb"]
        if name == "m2m_download_model" and not ctx["simulating_other_host"]:
            dest = Path(str(args.get("dest_dir") or f"~/Models/{rec.slug}")).expanduser()
            ctx["free_disk_gb"] = _free_disk_gb_for_path(dest)
        prof = _deployment_profile(rec, args, ctx)

    if name == "m2m_detect_mac":
        hw = detect_hardware()
        ram = hw.ram_gb or 0
        lim, lwm = recommend_wired_limits_mb(ram) if ram else (None, None)
        mws = hw.metal_working_set_mb
        return {
            "os": hw.os_name,
            "arch": hw.arch,
            "is_apple_silicon": hw.is_apple_silicon,
            "chip": hw.chip,
            "chip_family": hw.chip_family,
            "chip_generation": hw.chip_gen,
            "gpu_cores": hw.gpu_cores,
            "hw_model": hw.hw_model,
            "chassis": hw.chassis,
            "mac_slug": hw.mac_slug,
            "ram_gb": ram,
            "macos_version": hw.macos_version,
            "free_disk_gb": hw.free_disk_gb,
            "metal_working_set_mb": mws,
            "metal_working_set_gb": round(mws / 1024.0, 2) if mws else None,
            "current_wired_limit_mb": hw.wired_limit_mb,
            "current_wired_lwm_mb": hw.wired_lwm_mb,
            "recommended_wired_limit_mb": lim,
            "recommended_wired_lwm_mb": lwm,
            "zero_sudo_tier": bool(ram and ram <= 24),
            "installed_engines": _detect_installed_engines(),
        }

    if name == "m2m_sys_tune_commands":
        hw = detect_hardware()
        ram = int(args.get("ram_gb") or hw.ram_gb or 64)
        if not 1 <= ram <= 8192:
            raise ValueError("Cannot determine target memory. Supply the Mac's ram_gb.")
        needed = ram > 24
        if args.get("profile_id") or args.get("slug"):
            rec = _find_model(str(args.get("slug", "")))
            selected = next((p for p in rec.profiles if p["profile_id"] == args.get("profile_id")), None) if rec else None
            if not selected:
                raise ValueError("Supply both slug and profile_id from the selected plan.")
            needed = get_profile_requirements(selected)["requires_sudo"]
        lim, lwm = recommend_wired_limits_mb(ram)
        tune_cmds = [
            f"sudo sysctl iogpu.wired_limit_mb={lim}",
            f"sudo sysctl iogpu.wired_lwm_mb={lwm}",
            "sudo pmset -a lowpowermode 0 sleep 0 disksleep 0 powernap 0",
        ]
        if not needed:
            include_opt = bool(args.get("include_optional", False))
            return {
                "ram_gb": ram,
                "required": False,
                "wired_limit_mb": lim,
                "wired_lwm_mb": lwm,
                "zero_sudo_24gb_note": (
                    f"All default {ram} GB profiles run zero-swap under stock macOS Metal limits without sudo. "
                    "Do NOT run sysctl commands unless the user explicitly chooses an optional *-sudo companion profile."
                ),
                "commands": [],
                "optional_advanced_commands": tune_cmds if include_opt else [],
            }
        return {
            "ram_gb": ram,
            "required": True,
            "wired_limit_mb": lim,
            "wired_lwm_mb": lwm,
            "zero_sudo_24gb_note": "",
            "commands": tune_cmds,
            "optional_advanced_commands": [],
        }

    if name == "m2m_recommend_models":
        ctx = resolve_target_hardware(args)
        ram = ctx["ram_gb"]
        if not ram:
            raise RecipeError("target_required", "Cannot detect target memory. Specify chip, ram_gb and macos_version.")
        eff_chip = ctx["chip_family"]
        eff_macos = ctx["macos_version"]
        eff_disk = ctx["free_disk_gb"]
        eff_metal_ws_mb = ctx["metal_working_set_mb"]
        priority = str(args.get("priority") or "balanced")
        include_incompatible = bool(args.get("include_incompatible", False))
        cat_filter = args.get("category")

        all_recs = load_registry()
        recs = [r for r in all_recs if r.category == cat_filter] if cat_filter else all_recs
        runnable: list[dict[str, Any]] = []
        incompatible_models: list[dict[str, Any]] = []
        skipped_by_os_count = 0
        skipped_by_chip_count = 0

        for r in recs:
            if r.min_ram_gb > ram:
                if include_incompatible:
                    incompatible_models.append({"slug": r.slug, "name": r.name, "category": r.category,
                                                "reasons": [f"Requires at least {r.min_ram_gb} GB unified memory."]})
                continue
            compatible_profs = r.recommended_profiles(
                ram_gb=ram,
                chip_family=eff_chip,
                macos_version=eff_macos,
                free_disk_gb=eff_disk,
                priority=priority,
            )
            unfiltered_profs = [p for p in r.profiles if is_profile_safe_for_ram(p, ram)]
            # Track profiles hidden by OS / chip generation so agents can inform users accurately
            compat_ids = {p["profile_id"] for p in compatible_profs}
            blocked_profs = [p for p in unfiltered_profs if p["profile_id"] not in compat_ids]
            for bp in blocked_profs:
                breqs = get_profile_requirements(bp)
                if eff_macos and is_macos_at_least(eff_macos, breqs["min_macos"]) is False:
                    skipped_by_os_count += 1
                elif eff_chip and is_chip_at_least(eff_chip, breqs["min_chip"]) is False:
                    skipped_by_chip_count += 1

            if not compatible_profs:
                if blocked_profs and include_incompatible:
                    bp0 = blocked_profs[0]
                    bc = check_profile_compatibility(
                        bp0,
                        ram_gb=ram,
                        chip_family=eff_chip,
                        macos_version=eff_macos,
                        free_disk_gb=eff_disk,
                        metal_working_set_mb=eff_metal_ws_mb,
                    )
                    incompatible_models.append({
                        "slug": r.slug,
                        "name": r.name,
                        "category": r.category,
                        "profile_id": bp0["profile_id"],
                        "min_macos": bc["min_macos"],
                        "min_chip": bc["min_chip"],
                        "reasons": bc["incompatible_reasons"],
                    })
                continue

            p = compatible_profs[0]
            p_compat = check_profile_compatibility(
                p,
                ram_gb=ram,
                chip_family=eff_chip,
                macos_version=eff_macos,
                free_disk_gb=eff_disk,
                metal_working_set_mb=eff_metal_ws_mb,
            )
            ut = classify_usability_tier(r.category, p)
            repo_for_url = r.meta["source_repo"]

            # Expose all compatible public variants on the best matching hardware bracket so agents can
            # pick high-precision (e.g. 4-bit), long-context, speed-max, or compat profiles deliberately.
            top_chip_fam = normalize_chip_family(str(p.get("chip", "")))
            top_ram = int(p["ram_gb"])
            tier_variants = [
                cand for cand in compatible_profs
                if int(cand["ram_gb"]) == top_ram
                and normalize_chip_family(str(cand.get("chip", ""))) == top_chip_fam
            ] or compatible_profs[:4]

            available_profiles: list[dict[str, Any]] = []
            for cand in tier_variants:
                cc = check_profile_compatibility(
                    cand,
                    ram_gb=ram,
                    chip_family=eff_chip,
                    macos_version=eff_macos,
                    free_disk_gb=eff_disk,
                    metal_working_set_mb=eff_metal_ws_mb,
                )
                cut = classify_usability_tier(r.category, cand)
                chp = extract_headline_perf(r.category, cand)
                chs = extract_headline_speedup(r.category, cand)
                available_profiles.append({
                    "profile_id": cand["profile_id"],
                    "plan_id": public_plan_id(r.slug, cand["profile_id"]),
                    "chip": cand["chip"],
                    "profile_ram_gb": int(cand["ram_gb"]),
                    "role_tag": cand.get("role_tag") or ("daily-best" if (cand.get("tier_recommended") or cand.get("recommended")) else ""),
                    "tier_recommended": bool(cand.get("tier_recommended") or cand.get("recommended")),
                    "usability_tier": cut["tier"],
                    "bench_spec_version": chp["spec_version"],
                    "spec_badge": chp["spec_badge"],
                    "precision_tier": infer_precision_tier(cand),
                    "headline_perf": chp["value"],
                    "headline_metric_key": chp["metric_key"],
                    "headline_unit": chp["unit"],
                    "headline_metric": _format_headline_metric(r.category, chp),
                    "speedup_vs_stock": chs["vs_stock"],
                    "speedup_vs_controlled": chs["vs_controlled"],
                    "pure_opt_pct": chs["pure_opt_pct"],
                    "disk_gb": cc["disk_gb"],
                    "disk_status": cc["disk_status"],
                    "min_macos": cc["min_macos"],
                    "min_chip": cc["min_chip"],
                    "requires_sudo": cc["requires_sudo"],
                    "metrics": cand["metrics"],
                })

            hp = extract_headline_perf(r.category, p)
            hs = extract_headline_speedup(r.category, p)
            runnable.append({
                "slug": r.slug,
                "name": r.name,
                "category": r.category,
                "min_ram_gb": r.min_ram_gb,
                "profile_id": p["profile_id"],
                "chip": p["chip"],
                "profile_ram_gb": int(p["ram_gb"]),
                "verified_by": p.get("verified_by"),
                "verified_date": str(p.get("verified_date") or ""),
                "benchmark_url": f"https://model2metal.dev/models/{r.slug}/?{MCP_MODEL_URL_QUERY}",
                "role_tag": p.get("role_tag") or ("daily-best" if (p.get("tier_recommended") or p.get("recommended")) else ""),
                "usability_tier": ut["tier"],
                "bench_spec_version": hp["spec_version"],
                "spec_badge": hp["spec_badge"],
                "precision_tier": infer_precision_tier(p),
                "headline_perf": hp["value"],
                "headline_metric_key": hp["metric_key"],
                "headline_unit": hp["unit"],
                "headline_metric": _format_headline_metric(r.category, hp),
                "speedup_vs_stock": hs["vs_stock"],
                "speedup_vs_controlled": hs["vs_controlled"],
                "pure_opt_pct": hs["pure_opt_pct"],
                "min_macos": p_compat["min_macos"],
                "tested_macos": p_compat["tested_macos"],
                "min_chip": p_compat["min_chip"],
                "requires_sudo": p_compat["requires_sudo"],
                "disk_gb": p_compat["disk_gb"],
                "install_disk_gb": p_compat["install_disk_gb"],
                "min_free_disk_gib": p_compat["min_free_disk_gib"],
                "recommended_free_disk_gib": p_compat["recommended_free_disk_gib"],
                "disk_status": p_compat["disk_status"],
                "disk_warning": p_compat["disk_warning"],
                "hardware_match": hardware_match(
                    p, eff_chip, ram, ctx["gpu_cores"], chassis=ctx["chassis"], mac_slug=ctx["mac_slug"]
                ),
                "hardware_match_evidence": classify_hardware_match(
                    p, eff_chip, ram, ctx["gpu_cores"], chassis=ctx["chassis"], mac_slug=ctx["mac_slug"]
                ),
                "plan_id": public_plan_id(r.slug, p["profile_id"]),
                "ready_for_download": ut["is_recommendable"] and p_compat["disk_status"] != "insufficient",
                "source_repo": repo_for_url,
                "huggingface_url": hf_url_for_repo(repo_for_url),
                "metrics": p["metrics"],
                "available_profiles": available_profiles,
            })

        top_picks = recommend_top_picks_for_host(
            recs,
            ram_gb=ram,
            chip_family=eff_chip,
            macos_version=eff_macos,
            free_disk_gb=eff_disk,
            priority=priority,
            gpu_cores=ctx["gpu_cores"],
            chassis=ctx["chassis"],
            mac_slug=ctx["mac_slug"],
        )
        upgrade_hints: list[str] = []
        if skipped_by_os_count > 0 and eff_macos:
            upgrade_hints.append(
                f"Skipped {skipped_by_os_count} profile(s) incompatible with macOS {eff_macos}. "
                "Compare compatible options before considering a system upgrade."
            )
        if skipped_by_chip_count > 0 and eff_chip:
            upgrade_hints.append(
                f"Skipped {skipped_by_chip_count} profile(s) requiring Apple M3+ GPU architecture (detected {eff_chip}); "
                "showing M1/M2-compatible recipes."
            )

        pick_public_keys = (
            "slot", "badge_en", "badge_zh", "slug", "name", "category", "aa_score",
            "hardware_match", "hardware_match_evidence", "plan_id",
            "profile_id", "chip", "ram_gb", "disk_gb", "install_disk_gb",
            "min_free_disk_gib", "recommended_free_disk_gib", "role_tag",
            "min_macos", "tested_macos", "min_chip",
            "requires_sudo", "usability_tier", "usability_label_en", "usability_label_zh",
            "bench_spec_version", "spec_badge", "precision_tier",
            "headline_metric", "peak_wired_gb", "speedup",
            "speedup_vs_stock", "speedup_vs_controlled", "pure_opt_pct",
            "alt_quality_profile_id", "alt_quality_metric",
        )
        out: dict[str, Any] = {
            "target_ram_gb": ram,
            "target_chip_family": eff_chip or "",
            "host_constraints": {
                "ram_gb": ram,
                "chip_family": eff_chip or "",
                "macos_version": eff_macos or "",
                "free_disk_gb": eff_disk,
                "metal_working_set_mb": eff_metal_ws_mb,
                "priority": priority,
            },
            "runnable_count": sum(m["ready_for_download"] for m in runnable),
            "matched_count": len(runnable),
            "upgrade_hints": upgrade_hints,
            "top_picks": [
                {k: pick[k] for k in pick_public_keys if k in pick}
                for pick in top_picks
            ],
            "models": runnable,
        }
        if include_incompatible:
            out["incompatible_models"] = incompatible_models
        return out

    if name == "m2m_get_model_recipe":
        ram_val = eff_ram or int(prof["ram_gb"])
        lim, lwm = recommend_wired_limits_mb(ram_val)
        engine = infer_engine_id(prof["engine"], prof["recipe"])
        reqs = infer_profile_requirements(engine, prof)
        compat = check_profile_compatibility(
            prof,
            ram_gb=eff_ram,
            chip_family=eff_chip,
            macos_version=eff_macos,
            free_disk_gb=ctx["free_disk_gb"],
            metal_working_set_mb=eff_metal_ws_mb,
        )
        hp = extract_headline_perf(rec.category, prof)
        hs = extract_headline_speedup(rec.category, prof)
        return {
            "slug": rec.slug,
            "name": rec.name,
            "category": rec.category,
            "min_ram_gb": rec.min_ram_gb,
            "plan_id": public_plan_id(rec.slug, prof["profile_id"]),
            "hardware_match": hardware_match(
                prof, eff_chip, eff_ram, ctx["gpu_cores"], chassis=ctx["chassis"], mac_slug=ctx["mac_slug"]
            ),
            "hardware_match_evidence": classify_hardware_match(
                prof, eff_chip, eff_ram, ctx["gpu_cores"], chassis=ctx["chassis"], mac_slug=ctx["mac_slug"]
            ),
            "source_repo": rec.meta["source_repo"],
            "huggingface_url": hf_url_for_repo(rec.meta["source_repo"]),
            "license": rec.meta["license"],
            "summary": rec.meta["summary"],
            "zero_sudo": not reqs["requires_sudo"],
            "min_sysctl": (
                f"sudo sysctl iogpu.wired_limit_mb={lim} iogpu.wired_lwm_mb={lwm}"
                if reqs["requires_sudo"]
                else None
            ),
            "compatibility": compat,
            "profiles": [{
                **prof,
                "engine_id": engine,
                "min_macos": reqs["min_macos"],
                "min_chip": reqs["min_chip"],
                "requires_sudo": reqs["requires_sudo"],
                "bench_spec_version": hp["spec_version"],
                "spec_badge": hp["spec_badge"],
                "precision_tier": infer_precision_tier(prof),
                "headline_perf": hp["value"],
                "headline_metric_key": hp["metric_key"],
                "headline_unit": hp["unit"],
                "headline_metric": _format_headline_metric(rec.category, hp),
                "speedup_vs_stock": hs["vs_stock"],
                "speedup_vs_controlled": hs["vs_controlled"],
                "pure_opt_pct": hs["pure_opt_pct"],
                "install_guide": resolve_install_guide(
                    engine, prof, macos_version=eff_macos or hw.macos_version, chip_family=eff_chip or hw.chip_family
                ),
                "weights": resolve_profile_weights(rec.meta, prof),
            }],
        }

    if name == "m2m_download_model":
        best_p = prof
        ram_warn = ""

        weights = resolve_profile_weights(rec.meta, best_p)
        engine_id = weights["engine_id"]
        reqs = infer_profile_requirements(engine_id, best_p)
        install_guide = resolve_install_guide(
            engine_id,
            best_p,
            macos_version=eff_macos or hw.macos_version,
            chip_family=eff_chip or hw.chip_family,
            use_cn=bool(args.get("use_cn_mirror")),
        )
        detected = _detect_installed_engines()
        engine_installed = managed_engine_installed(install_guide) or is_engine_installed(engine_id, detected)

        explicit_hf = str(args.get("hf_repo") or "").strip()
        hf_repo = explicit_hf or weights["hf_repo"] or rec.meta["source_repo"]

        access = weights.get("weight_access", "") if hf_repo == weights["hf_repo"] else ""
        hub_env = _hub_environment(args, access)
        endpoint = hub_env.get("HF_ENDPOINT", "https://huggingface.co")
        use_mirror = endpoint != "https://huggingface.co"
        env_prefix = "".join(f"{name}={shlex.quote(value)} " for name, value in hub_env.items())

        base_dest = Path(os.path.expanduser(str(args.get("dest_dir") or f"~/Models/{rec.slug}"))).resolve()
        disk_need = best_p.get("install_disk_gb", best_p.get("disk_gb"))
        weights_path, cache_env = _weights_location(engine_id, base_dest, rec.slug)
        if explicit_hf:
            weights_path, cache_env = base_dest, {}
        if cache_env:
            env_prefix += "".join(f"{name}={shlex.quote(value)} " for name, value in cache_env.items())
        target_free_gb = ctx["free_disk_gb"]
        if not ctx["simulating_other_host"]:
            target_free_gb = _free_disk_gb_for_path(weights_path)
        elif args.get("execute"):
            actual_free = _free_disk_gb_for_path(weights_path)
            if actual_free is not None:
                target_free_gb = min(target_free_gb, actual_free) if target_free_gb is not None else actual_free
        compat = check_profile_compatibility(
            best_p,
            ram_gb=eff_ram,
            chip_family=eff_chip,
            macos_version=eff_macos,
            free_disk_gb=target_free_gb,
            metal_working_set_mb=eff_metal_ws_mb,
        )
        if access == "gated":
            compat["warnings"].append("Accept the license on Hugging Face and sign in locally before downloading.")
        disk_check = {
            "weights_path": str(weights_path),
            "required_gb": compat["disk_gb"],
            "install_disk_gb": compat["install_disk_gb"],
            "min_free_disk_gib": compat["min_free_disk_gib"],
            "recommended_free_disk_gib": compat["recommended_free_disk_gib"],
            "free_disk_gb": target_free_gb,
            "status": compat["disk_status"],
            "warning": compat["disk_warning"],
        }
        launch_preview, runtime_adjustments = build_personalized_launch_cmd_with_info(
            rec, best_p, base_dest, use_cn=use_mirror, metal_working_set_mb=eff_metal_ws_mb
        )
        mirror_probe = probe_hf_mirrors(custom_endpoint=endpoint if use_mirror else None) if args.get("probe_mirror", False) else None
        mirror_note = (
            "Mirror throughput varies by ISP/CDN (hf-mirror.com may redirect large LFS files to overseas CDNs). "
            "Pass hf_endpoint to use another mirror, or set HF_HUB_ENABLE_HF_TRANSFER=1 / install hf_xet for faster multi-stream pulls."
            if use_mirror
            else ""
        )

        skip_main = bool(args.get("skip_main_download", False))

        if skip_main:
            if not _has_local_weights(base_dest):
                err_msg = (
                    f"Local weights directory does not exist: {base_dest}"
                    if not base_dest.is_dir()
                    else (
                        "Local weights directory is empty or contains no recognized model weight files "
                        f"(.safetensors/.gguf/.bin/.npz/.ckpt/manifest.json): {base_dest}"
                    )
                )
                return {
                    "executed": False,
                    "directory_prepared": False,
                    "weights_downloaded": False,
                    "weights_on_disk": False,
                    "weights_status": "missing_local_weights",
                    "skip_main_download": True,
                    "slug": rec.slug,
                    "profile_id": best_p["profile_id"],
                    "dest_dir": str(base_dest),
                    "disk_check": disk_check,
                    "compatibility": compat,
                    "error": err_msg,
                }
            disk_check["status"] = "skipped_local_weights"
            disk_check["warning"] = ""
            disk_check["skipped_reason"] = "local_weights_reused"

            def _aux_download_args(repo: str, folder: Path, patterns: list[str]) -> list[str]:
                cmd = ["download", repo, "--local-dir", str(folder)]
                if patterns:
                    cmd.extend(["--include", *patterns])
                return cmd

            aux_transfers: list[tuple[str, Path, list[str]]] = []
            if weights["weight_strategy"] == "hf-profile-repo" or explicit_hf:
                for extra in weights["extra_repos"]:
                    extra_folder = base_dest.parent / extra.split("/")[-1]
                    if not _has_local_weights(extra_folder):
                        aux_transfers.append((extra, extra_folder, []))
                for repo, patterns in weights.get("extra_files", {}).items():
                    aux_folder = base_dest / ".m2m-aux"
                    missing_patterns = [p for p in patterns if not (aux_folder / p).is_file()]
                    if missing_patterns:
                        aux_transfers.append((repo, aux_folder, missing_patterns))

            aux_cli_cmd = " && ".join(
                env_prefix + shlex.join(["hf", *_aux_download_args(repo, folder, patterns)])
                for repo, folder, patterns in aux_transfers
            )

            if not args.get("execute", False):
                res_local_plan: dict[str, Any] = {
                    "executed": False,
                    "directory_prepared": True,
                    "weights_downloaded": False,
                    "weights_on_disk": True,
                    "weights_status": "local_weights_ready",
                    "skip_main_download": True,
                    "aux_transfers_pending": len(aux_transfers),
                    "slug": rec.slug,
                    "profile_id": best_p["profile_id"],
                    "chip": best_p["chip"],
                    "ram_gb": int(best_p["ram_gb"]),
                    "engine": best_p["engine"],
                    "engine_id": engine_id,
                    "engine_installed": engine_installed,
                    "install_guide": install_guide,
                    "weight_strategy": weights["weight_strategy"],
                    "hf_repo": hf_repo,
                    "extra_repos": weights["extra_repos"],
                    "extra_files": weights.get("extra_files", {}),
                    "huggingface_url": hf_url_for_repo(hf_repo),
                    "endpoint": endpoint,
                    "mirror_note": mirror_note,
                    "dest_dir": str(base_dest),
                    "estimated_disk_gb": disk_need,
                    "disk_check": disk_check,
                    "compatibility": compat,
                    "runtime_adjustments": runtime_adjustments,
                    "spotlight_guard": str(base_dest / ".metadata_never_index"),
                    "download_command": aux_cli_cmd,
                    "launch_cmd": launch_preview,
                    "post_start_usage": post_start_usage(engine_id, rec.slug, rec.category, best_p, base_dest),
                    "ram_warning": ram_warn,
                    "hint": "Reusing existing local weights (main download skipped).",
                }
                if mirror_probe is not None:
                    res_local_plan["mirror_probe"] = mirror_probe
                return res_local_plan

            (base_dest / ".metadata_never_index").touch()
            aux_downloaded = False
            aux_method = "local-weights"
            if aux_transfers:
                env = child_env()
                env.update(hub_env)
                if use_mirror:
                    env.pop("HF_TOKEN", None)
                    env.pop("HUGGING_FACE_HUB_TOKEN", None)
                try:
                    try:
                        from huggingface_hub import snapshot_download  # type: ignore
                    except ImportError:
                        snapshot_download = None

                    exe = shutil.which("hf") or shutil.which("huggingface-cli")
                    uvx = shutil.which("uvx")
                    if not (snapshot_download or exe or uvx):
                        return {
                            "executed": False, "directory_prepared": True, "weights_downloaded": False,
                            "weights_on_disk": True, "weights_status": "error_missing_downloader",
                            "skip_main_download": True, "dest_dir": str(base_dest),
                            "spotlight_guard_created": True,
                            "error": "Install the Hugging Face CLI (uv tool install huggingface_hub) to fetch missing auxiliary files.",
                            "manual_command": aux_cli_cmd,
                        }

                    for repo, folder, patterns in aux_transfers:
                        folder.mkdir(parents=True, exist_ok=True)
                        (folder / ".metadata_never_index").touch()
                        if snapshot_download:
                            aux_method = "huggingface_hub.snapshot_download"
                            snapshot_download(
                                repo_id=repo, local_dir=str(folder), endpoint=env.get("HF_ENDPOINT"),
                                allow_patterns=patterns or None, token=False if use_mirror else None,
                            )
                        else:
                            tool = [exe] if exe else [str(uvx), "--from", "huggingface_hub", "hf"]
                            aux_method = tool[-1]
                            try:
                                sys.stderr.fileno()
                                aux_out: Any = sys.stderr
                            except Exception:
                                aux_out = subprocess.DEVNULL
                            subprocess.run(
                                [*tool, *_aux_download_args(repo, folder, patterns)],
                                env=env, stdout=aux_out, check=True,
                            )
                        if folder == base_dest / ".m2m-aux" and any(not (folder / name).is_file() for name in patterns):
                            raise FileNotFoundError("Required adapter file is missing")
                    aux_downloaded = True
                except Exception as exc:
                    detail = str(exc)
                    for secret in (
                        os.environ.get(KEY_ENV, ""),
                        os.environ.get("HF_TOKEN", ""),
                        os.environ.get("HUGGING_FACE_HUB_TOKEN", ""),
                    ):
                        if secret:
                            detail = detail.replace(secret, "[REDACTED]")
                    detail = re.sub(r"(?:hf_|m2m_)[A-Za-z0-9_-]+|Bearer\s+\S+", "[REDACTED]", detail).strip()
                    detail_msg = f": {detail}" if detail else ""
                    return {
                        "executed": False, "directory_prepared": True, "weights_downloaded": False,
                        "weights_on_disk": True, "weights_status": "download_failed",
                        "skip_main_download": True, "dest_dir": str(base_dest),
                        "slug": rec.slug, "profile_id": best_p["profile_id"],
                        "error": f"Auxiliary file download failed ({type(exc).__name__}){detail_msg}.",
                    }

            return {
                "executed": True,
                "directory_prepared": True,
                "weights_downloaded": False,
                "aux_downloaded": aux_downloaded,
                "weights_on_disk": True,
                "weights_status": "reused_local_weights_with_aux" if aux_downloaded else "reused_local_weights",
                "skip_main_download": True,
                "engine_installed": engine_installed,
                "method": aux_method,
                "slug": rec.slug,
                "profile_id": best_p["profile_id"],
                "engine_id": engine_id,
                "weight_strategy": weights["weight_strategy"],
                "hf_repo": hf_repo,
                "extra_repos": weights["extra_repos"],
                "extra_files": weights.get("extra_files", {}),
                "huggingface_url": hf_url_for_repo(hf_repo),
                "endpoint": endpoint,
                "dest_dir": str(base_dest),
                "disk_check": disk_check,
                "compatibility": compat,
                "runtime_adjustments": runtime_adjustments,
                "spotlight_guard": str(base_dest / ".metadata_never_index"),
                "ram_warning": ram_warn,
            }

        # Refuse actual execution when target mount clearly lacks space (unless force=true)
        if args.get("execute", False) and disk_check["status"] == "insufficient" and not args.get("force", False):
            return {
                "executed": False,
                "directory_prepared": False,
                "weights_downloaded": False,
                "weights_on_disk": False,
                "weights_status": "blocked_insufficient_disk",
                "slug": rec.slug,
                "profile_id": best_p["profile_id"],
                "dest_dir": str(base_dest),
                "disk_check": disk_check,
                "compatibility": compat,
                "error": disk_check["warning"],
            }

        if weights["weight_strategy"] == "native-auto-pull" and not explicit_hf:
            cli_cmd = f"{env_prefix}{launch_preview}"
            if not args.get("execute", False):
                res_plan: dict[str, Any] = {
                    "executed": False,
                    "directory_prepared": False,
                    "weights_downloaded": False,
                    "weights_on_disk": False,
                    "weights_status": "plan_only",
                    "slug": rec.slug,
                    "profile_id": best_p["profile_id"],
                    "chip": best_p["chip"],
                    "ram_gb": int(best_p["ram_gb"]),
                    "engine": best_p["engine"],
                    "engine_id": engine_id,
                    "weights_path": str(weights_path),
                    "engine_installed": engine_installed,
                    "install_guide": install_guide,
                    "weight_strategy": "native-auto-pull",
                    "hf_repo": hf_repo,
                    "splash_model_spec": weights["splash_model_spec"],
                    "draft_repo": weights["draft_repo"],
                    "huggingface_url": hf_url_for_repo(hf_repo),
                    "endpoint": endpoint,
                    "mirror_note": mirror_note,
                    "dest_dir": str(base_dest),
                    "estimated_disk_gb": disk_need,
                    "disk_check": disk_check,
                    "compatibility": compat,
                    "runtime_adjustments": runtime_adjustments,
                    "spotlight_guard": str(base_dest / ".metadata_never_index"),
                    "download_command": cli_cmd,
                    "launch_cmd": launch_preview,
                    "post_start_usage": post_start_usage(engine_id, rec.slug, rec.category, best_p, base_dest),
                    "ram_warning": ram_warn,
                    "hint": "Splash defers weight downloading until `splash serve` starts (first launch pulls only the quantized GGUF + DFlash2 drafter; no separate snapshot_download needed).",
                }
                if mirror_probe is not None:
                    res_plan["mirror_probe"] = mirror_probe
                return res_plan
            base_dest.mkdir(parents=True, exist_ok=True)
            (base_dest / ".metadata_never_index").touch()
            res_exec: dict[str, Any] = {
                "executed": True,
                "directory_prepared": True,
                "weights_downloaded": False,
                "weights_on_disk": False,
                "weights_status": "deferred_to_engine_launch",
                "method": "splash-native-auto-pull",
                "engine_installed": engine_installed,
                "slug": rec.slug,
                "profile_id": best_p["profile_id"],
                "engine_id": engine_id,
                "weights_path": str(weights_path),
                "weight_strategy": "native-auto-pull",
                "hf_repo": hf_repo,
                "splash_model_spec": weights["splash_model_spec"],
                "draft_repo": weights["draft_repo"],
                "huggingface_url": hf_url_for_repo(hf_repo),
                "endpoint": endpoint,
                "mirror_note": mirror_note,
                "dest_dir": str(base_dest),
                "disk_check": disk_check,
                "compatibility": compat,
                "runtime_adjustments": runtime_adjustments,
                "spotlight_guard": str(base_dest / ".metadata_never_index"),
                "download_command": cli_cmd,
                "ram_warning": ram_warn,
                "hint": "Prepared Spotlight-guarded folder ONLY. Weights are NOT on disk yet — Splash will automatically download them on first execution of run_m2m_optimized.sh / download_command.",
            }
            if mirror_probe is not None:
                res_exec["mirror_probe"] = mirror_probe
            return res_exec

        if weights["weight_strategy"] == "draw-things-ckpt" and not explicit_hf:
            ckpt = weights["ckpt_file"]
            cli_cmd = f"{env_prefix}{launch_preview}"
            if not args.get("execute", False):
                res_dt_plan: dict[str, Any] = {
                    "executed": False,
                    "directory_prepared": False,
                    "weights_downloaded": False,
                    "weights_on_disk": False,
                    "weights_status": "plan_only",
                    "slug": rec.slug,
                    "profile_id": best_p["profile_id"],
                    "chip": best_p["chip"],
                    "ram_gb": int(best_p["ram_gb"]),
                    "engine": best_p["engine"],
                    "engine_id": engine_id,
                    "weights_path": str(weights_path),
                    "engine_installed": engine_installed,
                    "install_guide": install_guide,
                    "weight_strategy": "draw-things-ckpt",
                    "ckpt_file": ckpt,
                    "hf_repo": hf_repo,
                    "huggingface_url": hf_url_for_repo(hf_repo),
                    "endpoint": endpoint,
                    "dest_dir": str(base_dest),
                    "estimated_disk_gb": disk_need,
                    "disk_check": disk_check,
                    "compatibility": compat,
                    "spotlight_guard": str(base_dest / ".metadata_never_index"),
                    "download_command": cli_cmd,
                    "launch_cmd": launch_preview,
                    "post_start_usage": post_start_usage(engine_id, rec.slug, rec.category, best_p, base_dest),
                    "ram_warning": ram_warn,
                    "hint": f"Draw Things CLI defers fetching {ckpt} until first run (or reuses the Draw Things Models folder); skips bulky Diffusers BF16 downloads.",
                }
                if mirror_probe is not None:
                    res_dt_plan["mirror_probe"] = mirror_probe
                return res_dt_plan
            base_dest.mkdir(parents=True, exist_ok=True)
            (base_dest / ".metadata_never_index").touch()
            return {
                "executed": True,
                "directory_prepared": True,
                "weights_downloaded": False,
                "weights_on_disk": False,
                "weights_status": "deferred_to_engine_launch",
                "method": "draw-things-ckpt",
                "engine_installed": engine_installed,
                "slug": rec.slug,
                "profile_id": best_p["profile_id"],
                "engine_id": engine_id,
                "weights_path": str(weights_path),
                "weight_strategy": "draw-things-ckpt",
                "ckpt_file": ckpt,
                "dest_dir": str(base_dest),
                "disk_check": disk_check,
                "compatibility": compat,
                "spotlight_guard": str(base_dest / ".metadata_never_index"),
                "download_command": cli_cmd,
                "ram_warning": ram_warn,
                "hint": f"Prepared Spotlight-guarded folder ONLY. Checkpoint {ckpt} is NOT downloaded yet — Draw Things CLI will fetch it on first launch.",
            }

        # Standard Hugging Face profile-specific repo download
        def download_args(repo: str, folder: Path, patterns: list[str]) -> list[str]:
            cmd = ["download", repo, "--local-dir", str(folder)]
            if patterns:
                cmd.extend(["--include", *patterns])
            return cmd

        transfers = [(hf_repo, base_dest, weights["allow_patterns"])]
        transfers.extend((extra, base_dest.parent / extra.split("/")[-1], []) for extra in weights["extra_repos"])
        for repo, patterns in weights.get("extra_files", {}).items():
            transfers.append((repo, base_dest / ".m2m-aux", patterns))
        cli_cmd = " && ".join(
            env_prefix + shlex.join(["hf", *download_args(repo, folder, patterns)])
            for repo, folder, patterns in transfers
        )

        if not args.get("execute", False):
            res_hf_plan: dict[str, Any] = {
                "executed": False,
                "directory_prepared": False,
                "weights_downloaded": False,
                "weights_on_disk": False,
                "weights_status": "plan_only",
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
                "weight_access": access,
                "extra_files": weights.get("extra_files", {}),
                "allow_patterns": weights["allow_patterns"],
                "huggingface_url": hf_url_for_repo(hf_repo),
                "endpoint": endpoint,
                "mirror_note": mirror_note,
                "dest_dir": str(base_dest),
                "estimated_disk_gb": disk_need,
                "disk_check": disk_check,
                "compatibility": compat,
                "spotlight_guard": str(base_dest / ".metadata_never_index"),
                "download_command": cli_cmd,
                "launch_cmd": launch_preview,
                "post_start_usage": post_start_usage(engine_id, rec.slug, rec.category, best_p, base_dest),
                "ram_warning": ram_warn,
                "hint": "Pass execute=true to create Spotlight-guarded directory and start downloading weights to disk.",
            }
            if mirror_probe is not None:
                res_hf_plan["mirror_probe"] = mirror_probe
            return res_hf_plan

        base_dest.mkdir(parents=True, exist_ok=True)
        (base_dest / ".metadata_never_index").touch()
        env = child_env()
        env.update(hub_env)
        if use_mirror:
            env.pop("HF_TOKEN", None)
            env.pop("HUGGING_FACE_HUB_TOKEN", None)

        try:
            try:
                from huggingface_hub import snapshot_download  # type: ignore
            except ImportError:
                snapshot_download = None

            exe = shutil.which("hf") or shutil.which("huggingface-cli")
            uvx = shutil.which("uvx")
            if not (snapshot_download or exe or uvx):
                return {
                    "executed": False, "directory_prepared": True, "weights_downloaded": False,
                    "weights_on_disk": False, "weights_status": "error_missing_downloader",
                    "dest_dir": str(base_dest), "spotlight_guard_created": True,
                    "error": "Install the Hugging Face CLI (uv tool install huggingface_hub) and retry.",
                    "manual_command": cli_cmd,
                }

            for repo, folder, patterns in transfers:
                folder.mkdir(parents=True, exist_ok=True)
                (folder / ".metadata_never_index").touch()
                if snapshot_download:
                    method = "huggingface_hub.snapshot_download"
                    snapshot_download(repo_id=repo, local_dir=str(folder), endpoint=env.get("HF_ENDPOINT"),
                                      allow_patterns=patterns or None, token=False if use_mirror else None)
                else:
                    # stdout belongs exclusively to MCP JSON-RPC.
                    tool = [exe] if exe else [str(uvx), "--from", "huggingface_hub", "hf"]
                    method = tool[-1]
                    subprocess.run([*tool, *download_args(repo, folder, patterns)], env=env,
                                   stdout=sys.stderr, check=True)
                if folder == base_dest / ".m2m-aux" and any(not (folder / name).is_file() for name in patterns):
                    raise FileNotFoundError("Required adapter file is missing")
            if engine_id == "llama.cpp":
                parts = shlex.split(build_personalized_launch_cmd(rec, best_p, base_dest))
                for flag in ("-m", "-md"):
                    if flag in parts and not Path(parts[parts.index(flag) + 1]).is_file():
                        raise FileNotFoundError("GGUF file not found after download")
        except Exception as exc:
            detail = str(exc)
            for secret in (
                os.environ.get(KEY_ENV, ""),
                os.environ.get("HF_TOKEN", ""),
                os.environ.get("HUGGING_FACE_HUB_TOKEN", ""),
            ):
                if secret:
                    detail = detail.replace(secret, "[REDACTED]")
            detail = re.sub(r"(?:hf_|m2m_)[A-Za-z0-9_-]+|Bearer\s+\S+", "[REDACTED]", detail).strip()
            detail_msg = f": {detail}" if detail else ""
            return {
                "executed": False, "directory_prepared": True, "weights_downloaded": False,
                "weights_on_disk": False, "weights_status": "download_failed",
                "dest_dir": str(base_dest), "slug": rec.slug, "profile_id": best_p["profile_id"],
                "error": (f"Weight download failed ({type(exc).__name__}){detail_msg}. Check disk space, network, "
                          f"and license acceptance at {hf_url_for_repo(hf_repo)}."),
            }

        return {
            "executed": True,
            "directory_prepared": True,
            "weights_downloaded": True,
            "weights_on_disk": True,
            "weights_status": "downloaded",
            "engine_installed": engine_installed,
            "method": method,
            "slug": rec.slug,
            "profile_id": best_p["profile_id"],
            "engine_id": engine_id,
            "weight_strategy": "hf-profile-repo",
            "hf_repo": hf_repo,
            "extra_repos": weights["extra_repos"],
            "huggingface_url": hf_url_for_repo(hf_repo),
            "endpoint": endpoint,
            "dest_dir": str(base_dest),
            "disk_check": disk_check,
            "compatibility": compat,
            "spotlight_guard": str(base_dest / ".metadata_never_index"),
            "ram_warning": ram_warn,
        }

    if name == "m2m_setup_optimized_runner":
        access = resolve_profile_weights(rec.meta, prof).get("weight_access", "")
        hub_env = _hub_environment(args, access)
        mdir = Path(os.path.expanduser(str(args["model_dir"]))).resolve()
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / ".metadata_never_index").touch()

        use_cn = hub_env.get("HF_ENDPOINT", "https://huggingface.co") != "https://huggingface.co"
        use_cn_pypi = bool(args.get("use_cn_mirror"))
        ram = eff_ram or int(prof["ram_gb"])
        lim, lwm = recommend_wired_limits_mb(ram)

        recipe = prof["recipe"]
        engine_id = infer_engine_id(str(prof.get("engine", "")), recipe)
        reqs = infer_profile_requirements(engine_id, prof)
        install_guide = resolve_install_guide(
            engine_id,
            prof,
            macos_version=eff_macos or hw.macos_version,
            chip_family=eff_chip or hw.chip_family,
            use_cn=use_cn_pypi,
        )
        compat = check_profile_compatibility(
            prof,
            ram_gb=eff_ram,
            chip_family=eff_chip,
            macos_version=eff_macos,
            free_disk_gb=_free_disk_gb_for_path(mdir),
            metal_working_set_mb=eff_metal_ws_mb,
        )
        weights_path, cache_env = _weights_location(engine_id, mdir, rec.slug)
        usage = post_start_usage(engine_id, rec.slug, rec.category, prof, mdir)
        written_files: list[str] = [str(mdir / ".metadata_never_index")]

        omlx_recipe_str: Optional[str] = recipe.get("omlx_recipe")
        omlx_settings_path: Optional[Path] = None
        flags = recipe.get("flags") if isinstance(recipe.get("flags"), dict) else {}

        if engine_id == "omlx" and flags:
            norm_flags = normalize_omlx_flags(flags)
            if draft := norm_flags.get("dflash_draft_model"):
                norm_flags["dflash_draft_model"] = str(mdir.parent / str(draft).split("/")[-1])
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

        personalized_cmd, runtime_adjustments = build_personalized_launch_cmd_with_info(
            rec,
            prof,
            mdir,
            use_cn=use_cn,
            metal_working_set_mb=eff_metal_ws_mb,
        )
        is_zero_sudo = not reqs["requires_sudo"]

        script_lines = [
            "#!/usr/bin/env bash",
            f"# Auto-generated by Model2Metal (profile: {prof['profile_id']} | engine: {engine_id} | min_macos: {reqs['min_macos']} | min_chip: {reqs['min_chip']})",
            "set -euo pipefail",
            f"unset {KEY_ENV}",
            f'echo "=== Model2Metal Optimal Runner: {rec.name} ({prof["quantization"]}) ==="',
            f'echo "Profile : {prof["profile_id"]} ({prof["chip"]} / {prof["ram_gb"]} GB | requires macOS {reqs["min_macos"]}+ / {reqs["min_chip"].upper()}+)"',
        ]
        if use_cn:
            script_lines.append("unset HF_TOKEN HUGGING_FACE_HUB_TOKEN")
        for name, value in hub_env.items():
            script_lines.append(f"export {name}={shlex.quote(value)}")
        for name, value in cache_env.items():
            script_lines.append(f"export {name}={shlex.quote(value)}")
            script_lines.append(f'mkdir -p "${name}"')
        if "model2metal.runners.h3_video" in personalized_cmd:
            affine = shlex.split(personalized_cmd)
            path = shlex.quote(affine[affine.index("--affine") + 1])
            script_lines.append(f'if [ ! -s {path} ]; then echo "Missing AdaLN adapter. Repeat the model download." >&2; exit 1; fi')
        support_lines, support_files = stage_support(personalized_cmd, mdir)
        script_lines.extend(support_lines)
        written_files.extend(support_files)

        for adj in runtime_adjustments:
            script_lines.append(
                f'echo "[Auto-Clamp] Adjusted {adj["flag"]} from {adj["original"]} to {adj["adjusted"]} for this Mac Metal working set ({adj["host_metal_working_set_mb"]} MiB)."'
            )

        if is_zero_sudo:
            script_lines.append(
                f'echo "[OK] Zero-sudo verified {prof["ram_gb"]} GB profile — runs swap-free under stock macOS Metal limits."'
            )
        else:
            script_lines.extend([
                'if [ "$(uname -s)" = "Darwin" ]; then',
                '  CUR=$(/usr/sbin/sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)',
                f'  if [ "$CUR" -lt {lim} ]; then',
                f'    echo "[Tip] Unlock full Metal wired memory first: sudo sysctl iogpu.wired_limit_mb={lim} iogpu.wired_lwm_mb={lwm}"',
                "  fi",
                "fi",
            ])

        script_lines.extend(_build_preflight_lines(prof, usage, personalized_cmd))
        script_lines.extend(_build_engine_bootstrap_lines(engine_id, install_guide))

        if engine_id == "omlx":
            # Both supported releases read a versioned {models: {model_id: ...}}
            # document. Isolate the recipe from the user's desktop oMLX config.
            base = mdir / ".m2m-omlx"
            base.mkdir(exist_ok=True)
            settings = base / "model_settings.json"
            settings.write_text(
                json.dumps({"version": 3, "models": {mdir.name: norm_flags if flags else {}}},
                           indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
            )
            written_files.append(str(settings))
            script_lines.append(f"export OMLX_BASE_PATH={shlex.quote(str(base))}")
            personalized_cmd += f" --base-path {shlex.quote(str(base))}"

        if usage.get("api_base_url"):
            script_lines.append(f'echo "API URL : {usage["api_base_url"]} (OpenAI-compatible)"')
            script_lines.append(f'echo "Verify  : {usage["verify_cmd"]}"')

        if usage["kind"] == "media-file":
            script_lines.extend(media_launch(personalized_cmd, usage))
        else:
            script_lines.append(personalized_cmd)
        script_lines.append("")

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
            "min_macos": reqs["min_macos"],
            "min_chip": reqs["min_chip"],
            "requires_sudo": reqs["requires_sudo"],
            "written_files": written_files,
            "zero_sudo": is_zero_sudo,
            "sysctl_recommended": (
                f"Not required (zero-sudo verified {prof['ram_gb']} GB profile)"
                if is_zero_sudo
                else f"sudo sysctl iogpu.wired_limit_mb={lim} iogpu.wired_lwm_mb={lwm}"
            ),
            "compatibility": compat,
            "runtime_adjustments": runtime_adjustments,
            "omlx_recipe": omlx_recipe_str,
            "omlx_settings_file": str(omlx_settings_path) if omlx_settings_path else None,
            "install_guide": install_guide,
            "launch_cmd": personalized_cmd,
            "post_start_usage": usage,
            "run_script": str(runner_sh),
            "weights_path": str(weights_path),
            "run_command": shlex.join(["bash", str(runner_sh)]),
            "status": "script_prepared",
            "ram_warning": "",
            "notes": prof.get("notes", ""),
        }

    if name == "m2m_verify_deployment":
        ctx = resolve_target_hardware(args)
        return verify_local_endpoint(
            str(args.get("slug", "")),
            url=str(args.get("url") or "http://127.0.0.1:8000/v1"),
            model=str(args.get("model") or ""),
            max_tokens=int(args.get("max_tokens") or 128),
            ram_gb=ctx["ram_gb"],
            chip_family=ctx["chip_family"],
            gpu_cores=ctx["gpu_cores"],
            profile_id=str(args.get("profile_id") or "").strip() or None,
            macos_version=ctx["macos_version"],
            timeout=int(args.get("timeout") or 30),
            allow_remote=False,
        )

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
                    "instructions": MCP_INSTRUCTIONS,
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
                    "isError": bool(res.get("error") or res.get("ok") is False),
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        if isinstance(exc, RecipeError):
            # 预定义提示不含外部输入，不能让错误填写的占位符破坏错误码和账户链接。
            details = exc.details(account_url=MCP_ACCOUNT_URL)
        else:
            key = os.environ.get(KEY_ENV)
            details = {"error": str(exc).replace(key, "[redacted]") if key else str(exc)}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(details, ensure_ascii=False)}],
                "structuredContent": details,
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
