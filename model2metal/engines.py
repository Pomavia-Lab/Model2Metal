"""Single authoritative inference engine registry for Model2Metal CLI, MCP, and Site."""
from __future__ import annotations

import base64
import importlib.util
import json
import re
import shutil
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

CANONICAL_ENGINE_IDS: tuple[str, ...] = (
    "splash",
    "omlx",
    "draw-things-cli",
    "mflux",
    "mlx-video",
    "llama.cpp",
    "diffusers-mps",
)


@dataclass(frozen=True)
class EngineSpec:
    engine_id: str
    display_name: str
    weight_strategy: str  # "native-auto-pull" | "hf-profile-repo" | "draw-things-ckpt"
    zero_sudo_capable: bool
    default_port: Optional[int]
    install_cmd: str
    homepage: str
    notes_en: str
    notes_zh: str


ENGINE_SPECS: dict[str, EngineSpec] = {
    "splash": EngineSpec(
        engine_id="splash",
        display_name="Splash (Metal 4 MPP + DFlash 2)",
        weight_strategy="native-auto-pull",
        zero_sudo_capable=True,
        default_port=8000,
        install_cmd="brew install incoai/tap/splash",
        homepage="https://github.com/incoai/splash",
        notes_en="Auto-downloads quantized GGUF + DFlash 2 drafter on first launch (supports HF_ENDPOINT=https://hf-mirror.com). Splash v1.8.0 requires macOS 26.4+ natively (or source build with model2metal/patches/splash_macos26_3_build.patch on macOS 26.3.x).",
        notes_zh="启动时自动按需拉取目标量化 GGUF 与 DFlash 2 草稿头（支持 HF_ENDPOINT=https://hf-mirror.com 加速）。Splash v1.8.0 在 macOS 26.4+/27+ 原生即跑；macOS 26.3.x 需升级系统或参考 model2metal/patches/splash_macos26_3_build.patch 编译。",
    ),
    "omlx": EngineSpec(
        engine_id="omlx",
        display_name="oMLX",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=True,
        default_port=8000,
        install_cmd='pip install "omlx==0.8.6rc1"',
        homepage="https://github.com/jundot/omlx",
        notes_en="Use omlx==0.8.6rc1 + Model2Metal kv_roll fix for Gemma-4/Qwen3.6/Qwen4/Inkling; pin omlx==0.8.3 for DeepSeek-V4.1-Flash and GLM-5.3-Flash.",
        notes_zh="Gemma-4 / Qwen3.6 / Qwen4 / Inkling 推荐 omlx==0.8.6rc1 + M2M kv_roll 补丁；DeepSeek-V4.1-Flash 与 GLM-5.3-Flash 锁定 omlx==0.8.3。",
    ),
    "draw-things-cli": EngineSpec(
        engine_id="draw-things-cli",
        display_name="Draw Things CLI",
        weight_strategy="draw-things-ckpt",
        zero_sudo_capable=True,
        default_port=None,
        install_cmd="brew install drawthingsai/draw-things/draw-things-cli",
        homepage="https://github.com/drawthingsai/draw-things-community",
        notes_en="Uses hardware-accelerated i8x .ckpt weights (auto-fetched or loaded from Draw Things Models folder) with Metal FlashAttention + ANE.",
        notes_zh="使用硬件加速的 i8x .ckpt 权重（支持 Draw Things CLI 自动拉取或复用 Draw Things 应用的 Models 目录），无需下载几十 GB 的 Diffusers BF16 权重。",
    ),
    "mflux": EngineSpec(
        engine_id="mflux",
        display_name="mflux (MLX Diffusion)",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=True,
        default_port=None,
        install_cmd='pip install "mflux==0.24.0" "mlx>=0.32.5"',
        homepage="https://github.com/filipstrand/mflux",
        notes_en="On 24 GB Macs, run via `python -m model2metal.runners.dit_2stage` to evict the Text Encoder before loading DiT for zero-swap generation.",
        notes_zh="24 GB Mac 请通过包内置的 `python -m model2metal.runners.dit_2stage` 分阶段卸载文本编码器，实现零换页满速生图。",
    ),
    "mlx-video": EngineSpec(
        engine_id="mlx-video",
        display_name="Native MLX Video (mlx-video)",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=True,
        default_port=None,
        install_cmd='pip install "mlx>=0.32.5" mlx-video safetensors transformers huggingface_hub pillow "imageio[ffmpeg]"',
        homepage="https://github.com/Pomavia-Lab/Model2Metal",
        notes_en="3-stage sequential pre-fused dual-LoRA MLX video runner for 24 GB+ Macs (zero swap).",
        notes_zh="面向 24 GB+ Mac 的三阶段串行预融合双 LoRA 原生 MLX 视频运行器（零换页）。",
    ),
    "llama.cpp": EngineSpec(
        engine_id="llama.cpp",
        display_name="llama.cpp (Metal 4)",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=True,
        default_port=18080,
        install_cmd="brew install llama.cpp",
        homepage="https://github.com/ggml-org/llama.cpp",
        notes_en="OpenAI-compatible `llama-server` with Metal 4 FlashAttention & NextN MTP for ultra-large GGUF models.",
        notes_zh="支持 Metal 4 FlashAttention 与 NextN MTP 的 OpenAI 兼容 `llama-server`，适合超大参数 GGUF 模型。",
    ),
    "diffusers-mps": EngineSpec(
        engine_id="diffusers-mps",
        display_name="PyTorch MPS + Diffusers",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=False,
        default_port=None,
        install_cmd='pip install "torch>=2.10" "diffusers>=0.40" safetensors transformers accelerate pillow',
        homepage="https://github.com/huggingface/diffusers",
        notes_en="High-memory BF16 MPS pipeline with Model2Metal AdaLN rank-8 online folding & TE offload patches.",
        notes_zh="适用于 128 GB / 256 GB 大内存 Mac 的 BF16 PyTorch MPS 管线，配合 Model2Metal 补丁显著降显存提速。",
    ),
}


def infer_engine_id(engine_str: str, recipe: dict[str, Any] | None = None) -> str:
    """Deterministically map any profile's `engine` label and `recipe` to a canonical engine_id."""
    low = (engine_str or "").lower()
    rec = recipe or {}
    cmd = str(rec.get("launch_cmd") or rec.get("omlx_recipe") or rec.get("script") or "").lower()

    if "splash" in low or cmd.startswith("splash "):
        return "splash"
    if "draw things" in low or "draw-things-cli" in cmd:
        return "draw-things-cli"
    if "mlx-video" in low or "wan22_mlx" in cmd or "run_mlx.py" in cmd:
        return "mlx-video"
    if "mflux" in low or "m2m_dit_24gb" in cmd or "m2m_dit_16gb" in cmd or "dit_2stage" in cmd:
        return "mflux"
    if "llama.cpp" in low or "llama-server" in cmd or "llama-cli" in cmd:
        return "llama.cpp"
    if "diffusers" in low or "torch" in low or "mps" in low:
        return "diffusers-mps"
    if "omlx" in low or cmd.startswith("omlx-recipe:") or "omlx.cli" in cmd:
        return "omlx"
    return "omlx"


def _has_module(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


def _find_splash_bin() -> Optional[str]:
    found = shutil.which("splash")
    if found:
        return found
    for cand in (
        Path.home() / ".splash" / "bin" / "splash",
        Path("/opt/homebrew/bin/splash"),
        Path("/usr/local/bin/splash"),
    ):
        if cand.is_file():
            return str(cand)
    return None


def detect_installed_engines() -> dict[str, bool]:
    """Detect local Apple Silicon inference engines and helper CLIs."""
    out = {
        "splash": _find_splash_bin() is not None,
        "omlx": (shutil.which("omlx") is not None) or _has_module("omlx"),
        "draw_things_cli": shutil.which("draw-things-cli") is not None,
        "mlx_lm": (shutil.which("mlx_lm.generate") is not None) or _has_module("mlx_lm"),
        "mflux": (shutil.which("mflux-generate") is not None) or _has_module("mflux"),
        "mlx_video": _has_module("mlx_video"),
        "llama_cpp": (shutil.which("llama-server") is not None) or (shutil.which("llama-cli") is not None),
        "diffusers_mps": _has_module("diffusers") and _has_module("torch"),
        "hf_cli": (shutil.which("huggingface-cli") is not None) or (shutil.which("hf") is not None),
        "uvx": shutil.which("uvx") is not None,
    }
    return out


_ENGINE_DETECT_KEY: dict[str, str] = {
    "splash": "splash",
    "omlx": "omlx",
    "draw-things-cli": "draw_things_cli",
    "mflux": "mflux",
    "mlx-video": "mlx_video",
    "llama.cpp": "llama_cpp",
    "diffusers-mps": "diffusers_mps",
}


def is_engine_installed(engine_id: str, detected: dict[str, bool] | None = None) -> bool:
    det = detected if detected is not None else detect_installed_engines()
    key = _ENGINE_DETECT_KEY.get(engine_id, engine_id.replace("-", "_").replace(".", "_"))
    return bool(det.get(key, False))


def _parse_macos_tuple(version_str: str) -> Optional[tuple[int, int]]:
    m = re.match(r"^\s*(\d+)\.(\d+)", version_str or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def resolve_install_guide(
    engine_id: str,
    profile: dict[str, Any] | None = None,
    macos_version: str = "",
) -> dict[str, Any]:
    """Return structured 1-line install command and macOS/version caveats for an engine + profile."""
    spec = ENGINE_SPECS.get(engine_id, ENGINE_SPECS["omlx"])
    install_cmd = spec.install_cmd
    notes_en = spec.notes_en
    notes_zh = spec.notes_zh
    macos_warning = ""

    prof_engine = str((profile or {}).get("engine") or "")
    if engine_id == "omlx" and "0.8.3" in prof_engine:
        install_cmd = 'pip install "omlx==0.8.3"'
        notes_en = "Pinned to oMLX 0.8.3 (avoids 0.8.6rc1 regression on this model)."
        notes_zh = "该模型锁定安装 oMLX 0.8.3（规避 0.8.6rc1 回归）。"

    if engine_id == "splash":
        ver = _parse_macos_tuple(macos_version)
        if ver is not None and ver < (26, 4):
            macos_warning = (
                f"Detected macOS {macos_version}: Splash v1.8.0 requires macOS 26.4+ natively. "
                "Upgrade macOS to 26.4+/27+, or build Splash from source with "
                "model2metal/patches/splash_macos26_3_build.patch."
            )

    return {
        "engine_id": spec.engine_id,
        "display_name": spec.display_name,
        "weight_strategy": spec.weight_strategy,
        "zero_sudo_capable": spec.zero_sudo_capable,
        "install_cmd": install_cmd,
        "homepage": spec.homepage,
        "notes_en": notes_en,
        "notes_zh": notes_zh,
        "macos_warning": macos_warning,
    }


# Explicit legacy Splash 1.7.8 /path/to/ mapping so even companion E-003 profiles resolve cleanly
_LEGACY_SPLASH_PROFILE_SPECS: dict[tuple[str, str], tuple[str, str, Optional[str]]] = {
    ("qwen3.6-35b-a3b", "m4-pro-24g-splash-mlx-3bit"): ("unsloth/Qwen3.6-35B-A3B-UD-MLX-3bit", "", None),
    ("qwen3.6-35b-a3b", "m4-pro-24g-splash-ud-q2-k-xl"): ("unsloth/Qwen3.6-35B-A3B-GGUF", "UD-Q2_K_XL", None),
    ("qwen4-35b-a3b", "m4-pro-24g-splash-ud-iq3-xxs-ctx16k"): (
        "unsloth/Qwen4-35B-A3B-GGUF",
        "UD-IQ3_XXS",
        "RadixArk/Qwen4-35B-A3B-Dflash2",
    ),
    ("qwen4-35b-a3b", "m4-pro-24g-splash-ud-q4-k-m-ctx16k"): (
        "unsloth/Qwen4-35B-A3B-GGUF",
        "UD-Q4_K_M",
        "RadixArk/Qwen4-35B-A3B-Dflash2",
    ),
}


def resolve_profile_weights(meta: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Resolve the exact weight repository/artifact and download strategy for a specific profile.

    Prevents 24 GB Macs from accidentally downloading 36 GB+ `meta.source_repo` MLX/BF16 checkpoints
    when the winning 24 GB recipe uses Splash GGUF auto-pull, Draw Things `.ckpt`, or Turbo variants.
    """
    slug = str(meta.get("slug", ""))
    pid = str(profile.get("profile_id", ""))
    rec = profile.get("recipe") or {}
    cmd = str(rec.get("launch_cmd") or "")
    flags = rec.get("flags") if isinstance(rec.get("flags"), dict) else {}
    engine_id = infer_engine_id(str(profile.get("engine", "")), rec)

    if engine_id == "splash":
        m_model = re.search(r"--model\s+([^\s]+)", cmd)
        m_draft = re.search(r"--draft-model\s+([^\s]+)", cmd)
        draft_repo: Optional[str] = None
        if m_draft and not m_draft.group(1).startswith("/path/to/"):
            draft_repo = m_draft.group(1)
        elif isinstance(flags.get("draft_model"), str) and not str(flags["draft_model"]).startswith("/path/to/"):
            draft_repo = str(flags["draft_model"])

        if m_model:
            model_arg = m_model.group(1)
            if ":" in model_arg:
                hf_repo, quant_tag = model_arg.split(":", 1)
            else:
                hf_repo, quant_tag = model_arg, ""
        elif (slug, pid) in _LEGACY_SPLASH_PROFILE_SPECS:
            hf_repo, quant_tag, legacy_draft = _LEGACY_SPLASH_PROFILE_SPECS[(slug, pid)]
            draft_repo = draft_repo or legacy_draft
        else:
            hf_repo = str(profile.get("hf_repo") or meta.get("source_repo") or "")
            quant_tag = ""

        splash_model_spec = f"{hf_repo}:{quant_tag}" if quant_tag else hf_repo
        return {
            "engine_id": "splash",
            "weight_strategy": "native-auto-pull",
            "hf_repo": hf_repo,
            "splash_model_spec": splash_model_spec,
            "quant_tag": quant_tag,
            "draft_repo": draft_repo,
            "extra_repos": [draft_repo] if draft_repo else [],
            "allow_patterns": [],
            "ckpt_file": None,
        }

    if engine_id == "draw-things-cli":
        m_ckpt = re.search(r"--model\s+([^\s]+)", cmd)
        ckpt = m_ckpt.group(1) if m_ckpt else f"{slug}_i8x.ckpt"
        return {
            "engine_id": "draw-things-cli",
            "weight_strategy": "draw-things-ckpt",
            "hf_repo": str(meta.get("source_repo") or ""),
            "splash_model_spec": None,
            "quant_tag": "i8x",
            "draft_repo": None,
            "extra_repos": [],
            "allow_patterns": [],
            "ckpt_file": ckpt,
        }

    # hf-profile-repo engines: omlx, mflux, mlx-video, llama.cpp, diffusers-mps
    hf_repo = str(profile.get("hf_repo") or meta.get("source_repo") or "")
    extra_repos: list[str] = []
    allow_patterns: list[str] = []

    if slug == "qwen-image-2.1" and ("turbo" in pid.lower() or "Qwen-Image-2.1-Turbo" in cmd):
        hf_repo = "Qwen/Qwen-Image-2.1-Turbo"
    elif slug == "qwen4-35b-a3b" and "oq8h" in pid.lower():
        hf_repo = "mlx-community/Qwen4-35B-A3B-oQ8h"
    elif slug == "deepseek-v4.1-flash" and "fp8" in pid.lower():
        hf_repo = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

    if isinstance(flags.get("dflash_draft_model"), str) and flags["dflash_draft_model"].strip():
        extra_repos.append(str(flags["dflash_draft_model"]).strip())

    if slug == "wan2.2-t2v-a14b" and ("lora-dir" in cmd or "mlx" in pid.lower() or "lightning4" in pid.lower()):
        extra_repos.append("lightx2v/Wan2.2-Distill-Loras")
    elif slug == "minimax-h3" and ("adapter-dir" in cmd or "pih3" in pid.lower()):
        extra_repos.append("Lakonik/pi-H3")

    if engine_id == "llama.cpp":
        if "ud-iq2-m" in pid.lower():
            allow_patterns.append("*UD-IQ2_M*")
        elif "ud-iq2-xxs" in pid.lower():
            allow_patterns.append("*UD-IQ2_XXS*")
        elif "ud-iq3-s" in pid.lower():
            allow_patterns.append("*UD-IQ3_S*")
        elif "ud-q2-k-xl" in pid.lower():
            allow_patterns.append("*UD-Q2_K_XL*")
        if "mtp" in pid.lower() and slug == "gemma-4-26b-a4b":
            allow_patterns.append("*mtp*")

    return {
        "engine_id": engine_id,
        "weight_strategy": "hf-profile-repo",
        "hf_repo": hf_repo,
        "splash_model_spec": None,
        "quant_tag": str(profile.get("quantization") or ""),
        "draft_repo": extra_repos[0] if (engine_id == "omlx" and extra_repos) else None,
        "extra_repos": extra_repos,
        "allow_patterns": allow_patterns,
        "ckpt_file": None,
    }


def normalize_omlx_flags(flags: dict[str, Any]) -> dict[str, Any]:
    """Convert profile YAML `recipe.flags` shorthands into canonical oMLX model settings JSON."""
    out: dict[str, Any] = {}
    for k, v in (flags or {}).items():
        if k == "turboquant_kv":
            if v is False or v is None:
                out["turboquant_kv_enabled"] = False
            elif isinstance(v, str):
                low = v.lower().strip()
                if low in ("tq4", "4", "4bit"):
                    out["turboquant_kv_enabled"] = True
                    out["turboquant_kv_bits"] = 4.0
                    out["turboquant_kv_scheme"] = "turboquant"
                elif low in ("tq8", "8", "8bit"):
                    out["turboquant_kv_enabled"] = True
                    out["turboquant_kv_bits"] = 8.0
                    out["turboquant_kv_scheme"] = "turboquant"
                else:
                    out["turboquant_kv_enabled"] = True
        elif k == "dflash_draft_quant_weight_bits":
            out["dflash_draft_quant_bits"] = int(v)
            out["dflash_draft_quant_weight_bits"] = int(v)
        elif k == "dflash_draft_quant_bits":
            out["dflash_draft_quant_bits"] = int(v)
            out["dflash_draft_quant_weight_bits"] = int(v)
        elif k == "ced_prefill":
            out["deepseek_v41_ced_prefill_enabled"] = bool(v)
        elif k == "moe_resident_fraction":
            out["moe_expert_offload_enabled"] = True
            out["moe_expert_offload_resident_fraction"] = float(v)
        elif k == "ple_ssd_offload":
            out["qwen4_ple_ssd_offload"] = bool(v)
        else:
            out[k] = v
    return out


def encode_omlx_recipe(flags: dict[str, Any]) -> str:
    """Encode canonical oMLX settings dict into an `omlx-recipe:1:...` string."""
    norm = normalize_omlx_flags(flags)
    payload = json.dumps(norm, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(zlib.compress(payload)).decode("ascii").rstrip("=")
    return f"omlx-recipe:1:{b64}"


def build_personalized_launch_cmd(
    rec: Any,
    profile: dict[str, Any],
    model_dir: Path,
    use_cn: bool = False,
) -> str:
    """Generate a ready-to-run shell command with zero `/path/to/` placeholders or repo-cwd assumptions."""
    recipe = profile.get("recipe") or {}
    engine_id = infer_engine_id(str(profile.get("engine", "")), recipe)
    weights = resolve_profile_weights(rec.meta, profile)
    raw_cmd = str(recipe.get("launch_cmd") or "").strip()

    # 1. Normalize legacy E-003 Splash `/path/to/` commands into clean Splash auto-pull syntax
    if engine_id == "splash" and ("/path/to/" in raw_cmd or not raw_cmd):
        spec = weights["splash_model_spec"]
        parts = ["splash", "serve", "--model", spec]
        if weights.get("draft_repo"):
            parts.extend(["--draft-model", str(weights["draft_repo"])])
        flags = recipe.get("flags") if isinstance(recipe.get("flags"), dict) else {}
        if flags.get("max_context"):
            parts.extend(["--max-context", str(flags["max_context"])])
        if flags.get("kv_format") and str(flags["kv_format"]).lower() != "int8":
            parts.extend(["--kv-format", str(flags["kv_format"])])
        if int(profile.get("ram_gb", 24)) <= 24:
            parts.extend(["--max-memory", "18G"])
        parts.extend(["--host", "127.0.0.1", "--port", "8000"])
        return " ".join(parts)

    # 2. If oMLX profile only provides omlx_recipe / flags without launch_cmd, synthesize full command
    if not raw_cmd:
        if engine_id == "omlx":
            has_kv_patch = any(
                "omlx_kv_roll_fix" in str(pt.get("path", ""))
                for pt in (recipe.get("patches") or [])
                if isinstance(pt, dict)
            )
            if has_kv_patch:
                return (
                    'python3 -c "from model2metal.patches.omlx_kv_roll_fix import '
                    'patch_omlx_kv_roll_reserve_room; patch_omlx_kv_roll_reserve_room(); '
                    'from omlx.cli import cli_main; cli_main()" '
                    f'serve --model-dir "{model_dir}" --host 127.0.0.1 --port 8000'
                )
            return f'omlx serve --model-dir "{model_dir}" --host 127.0.0.1 --port 8000'
        return f"# Inspect profile {profile.get('profile_id')} for {rec.name}"

    cmd = raw_cmd
    # Strip trailing inline comments when generating shell execution line
    cmd = re.sub(r"\s+#\s+.*$", "", cmd).strip()

    # 3. Replace packaged 2-stage DiT script path with importable module invocation
    cmd = re.sub(
        r"\bpython3?\s+scripts/m2m_dit_(?:24|16)gb\.py\b",
        "python3 -m model2metal.runners.dit_2stage",
        cmd,
    )

    # 4. Replace every `/path/to/<token>` cleanly (sibling dir for adapters/loras, model_dir for primary weights)
    def _replace_placeholder(m: re.Match[str]) -> str:
        token = m.group(1)
        low_tok = token.lower()
        if any(k in low_tok for k in ("lora", "adapter", "pi-h3", "dflash")):
            return str(model_dir.parent / token)
        return str(model_dir)

    cmd = re.sub(r"/path/to/([A-Za-z0-9._-]+)", _replace_placeholder, cmd)
    return cmd


def extract_port_from_cmd(cmd: str, default_port: int = 8000) -> int:
    m = re.search(r"--port\s+(\d+)", cmd or "")
    return int(m.group(1)) if m else default_port


def post_start_usage(
    engine_id: str,
    slug: str,
    category: str,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return clear next-step usage & verification instructions after launching a model."""
    spec = ENGINE_SPECS.get(engine_id, ENGINE_SPECS["omlx"])
    cmd = str(((profile or {}).get("recipe") or {}).get("launch_cmd") or "")

    if category in ("llm", "vlm"):
        port = extract_port_from_cmd(cmd, default_port=spec.default_port or 8000)
        api_url = f"http://127.0.0.1:{port}/v1"
        return {
            "kind": "openai-api",
            "api_base_url": api_url,
            "verify_cmd": f"m2m verify {slug} --url {api_url}",
            "curl_cmd": (
                f"curl {api_url}/chat/completions "
                '-H "Content-Type: application/json" '
                f'-d \'{{"model":"{slug}","messages":[{{"role":"user","content":"Hello!"}}],"max_tokens":128}}\''
            ),
            "clients_en": (
                f"Connect Cherry Studio, Chatbox, or Open WebUI to OpenAI-compatible Base URL: {api_url} "
                "(API Key: any string, e.g. 'm2m')."
            ),
            "clients_zh": (
                f"在 Cherry Studio / Chatbox / Open WebUI 中添加 OpenAI 兼容接口：地址填 {api_url}（API Key 任意填如 m2m），即可开始本地满速对话。"
            ),
        }

    out_file = "out.mp4" if category == "video" else "out.png"
    return {
        "kind": "media-file",
        "api_base_url": None,
        "output_file": out_file,
        "verify_cmd": f"open {out_file}",
        "clients_en": f"Generated media saves to {out_file}. Preview immediately with: open {out_file}",
        "clients_zh": f"生成结果默认保存为 {out_file}，运行 `open {out_file}` 即可预览。",
    }
