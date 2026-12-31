"""Single authoritative inference engine registry for Model2Metal CLI, MCP, and Site."""
from __future__ import annotations

import base64
import importlib.util
import json
import re
import shlex
import shutil
import time
import urllib.request
import zlib
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .hardware import is_chip_at_least, is_macos_at_least, parse_version_tuple
from .runners import SCRIPTS
from .schema import resolve_effective_execution_plan

CANONICAL_ENGINE_IDS: tuple[str, ...] = (
    "splash",
    "omlx",
    "draw-things-cli",
    "mflux",
    "mlx-video",
    "llama.cpp",
    "diffusers-mps",
    "mlx-lm",
    "vllm-mlx",
)

DEFAULT_CN_PYPI_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"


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
    min_macos: str = "14.0"
    min_chip: str = "m1"


ENGINE_SPECS: dict[str, EngineSpec] = {
    "splash": EngineSpec(
        engine_id="splash",
        display_name="Splash (Metal 4 MPP + DFlash 2)",
        weight_strategy="native-auto-pull",
        zero_sudo_capable=True,
        default_port=8000,
        install_cmd="brew install incoai/tap/splash",
        homepage="https://github.com/incoai/splash",
        notes_en="Auto-downloads quantized GGUF + DFlash 2 drafter on first launch (supports custom HF_ENDPOINT / hf-mirror.com). Requires macOS 26.4+ and Apple M3 or newer natively (macOS 26.3.x needs source build with model2metal/patches/splash_macos26_3_build.patch; M1/M2 & macOS 15 should use llama.cpp or oMLX profiles).",
        notes_zh="启动时自动按需拉取目标量化 GGUF 与 DFlash 2 草稿头（支持自定义 HF_ENDPOINT / hf-mirror.com，实际速度受网络与镜像回源影响）。官方包硬要求 macOS 26.4+ 且 Apple M3 及以上芯片（macOS 26.3.x 需打补丁源码编译；macOS 15 或 M1/M2 请改用 llama.cpp / oMLX 兼容方案）。",
        min_macos="26.4",
        min_chip="m3",
    ),
    "omlx": EngineSpec(
        engine_id="omlx",
        display_name="oMLX",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=True,
        default_port=8000,
        install_cmd="pip install https://github.com/jundot/omlx/archive/refs/tags/v0.8.6rc1.zip",
        homepage="https://github.com/jundot/omlx",
        notes_en="Requires macOS 15.0+ (Apple Silicon M1+). Use omlx==0.8.6rc1 + Model2Metal kv_roll fix for Gemma-4/Qwen3.6/Qwen4/Inkling; pin omlx==0.8.3 for DeepSeek-V4.1-Flash and GLM-5.3-Flash.",
        notes_zh="要求 macOS 15.0+（全系 Apple Silicon M1+）。Gemma-4 / Qwen3.6 / Qwen4 / Inkling 推荐 omlx==0.8.6rc1 + M2M kv_roll 补丁；DeepSeek-V4.1-Flash 与 GLM-5.3-Flash 锁定 omlx==0.8.3。",
        min_macos="15.0",
        min_chip="m1",
    ),
    "draw-things-cli": EngineSpec(
        engine_id="draw-things-cli",
        display_name="Draw Things CLI",
        weight_strategy="draw-things-ckpt",
        zero_sudo_capable=True,
        default_port=None,
        install_cmd="brew install drawthingsai/draw-things/draw-things-cli",
        homepage="https://github.com/drawthingsai/draw-things-community",
        notes_en="Requires macOS 15.0+ (Apple Silicon M1+). Uses hardware-accelerated i8x .ckpt weights (auto-fetched on first launch or loaded from Draw Things Models folder) with Metal FlashAttention + ANE.",
        notes_zh="要求 macOS 15.0+（Apple Silicon M1+）。使用硬件加速的 i8x .ckpt 权重（首次启动自动拉取或复用 Draw Things 应用的 Models 目录），无需下载几十 GB 的 Diffusers BF16 权重。",
        min_macos="15.0",
        min_chip="m1",
    ),
    "mflux": EngineSpec(
        engine_id="mflux",
        display_name="mflux (MLX Diffusion)",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=True,
        default_port=None,
        install_cmd='pip install "mflux==0.24.0" "mlx>=0.32.5"',
        homepage="https://github.com/filipstrand/mflux",
        notes_en="Requires macOS 14.0+ (Apple Silicon M1+). On 16–24 GB Macs, run via `python -m model2metal.runners.dit_2stage` to evict the Text Encoder before loading DiT for zero-swap generation.",
        notes_zh="要求 macOS 14.0+（全系 Apple Silicon M1+）。16–24 GB Mac 请通过包内置的 `python -m model2metal.runners.dit_2stage` 分阶段卸载文本编码器，实现零换页满速生图。",
        min_macos="14.0",
        min_chip="m1",
    ),
    "mlx-video": EngineSpec(
        engine_id="mlx-video",
        display_name="Native MLX Video (mlx-video)",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=True,
        default_port=None,
        install_cmd='pip install "mlx>=0.32.5" https://github.com/Blaizzy/mlx-video/archive/87db56a51758fefb748a359b90a5283bb8ba4837.zip torch diffusers peft accelerate safetensors transformers sentencepiece huggingface_hub pillow "imageio[ffmpeg]"',
        homepage="https://github.com/Pomavia-Lab/Model2Metal",
        notes_en="Requires macOS 14.0+ (Apple Silicon M1+). Multi-stage sequential pre-fused dual-LoRA MLX video runner for 16 GB+ Macs (zero swap).",
        notes_zh="要求 macOS 14.0+（全系 Apple Silicon M1+）。面向 16 GB+ Mac 的多阶段串行预融合双 LoRA 原生 MLX 视频运行器（零换页）。",
        min_macos="14.0",
        min_chip="m1",
    ),
    "llama.cpp": EngineSpec(
        engine_id="llama.cpp",
        display_name="llama.cpp (Metal)",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=True,
        default_port=18080,
        install_cmd="brew install llama.cpp",
        homepage="https://github.com/ggml-org/llama.cpp",
        notes_en="Requires macOS 14.0+ (Apple Silicon M1+). OpenAI-compatible `llama-server` with Metal FlashAttention (Metal 4 fa_tensor acceleration uses macOS 26+ on M5+, auto-falling back to standard Metal FA on older OS/chips).",
        notes_zh="要求 macOS 14.0+（全系 Apple Silicon M1+）。OpenAI 兼容 `llama-server`（Metal 4 fa_tensor 算子在 macOS 26+ 且 M5+ 启用，老系统/老芯片自动回退标准 Metal FA 正常运行）。",
        min_macos="14.0",
        min_chip="m1",
    ),
    "diffusers-mps": EngineSpec(
        engine_id="diffusers-mps",
        display_name="PyTorch MPS + Diffusers",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=False,
        default_port=None,
        install_cmd='pip install "torch>=2.10" "diffusers>=0.40" peft safetensors transformers sentencepiece accelerate pillow torchvision "imageio[ffmpeg]"',
        homepage="https://github.com/huggingface/diffusers",
        notes_en="Requires macOS 15.0+ (PyTorch 2.15 MPS). High-memory BF16 MPS pipeline with Model2Metal AdaLN rank-8 online folding & TE offload patches.",
        notes_zh="要求 macOS 15.0+（PyTorch 2.15 MPS）。适用于 128 GB / 256 GB 大内存 Mac 的 BF16 PyTorch MPS 管线，配合 Model2Metal 补丁显著降显存提速。",
        min_macos="15.0",
        min_chip="m1",
    ),
    "mlx-lm": EngineSpec(
        engine_id="mlx-lm",
        display_name="mlx-lm (MLX LLM Server)",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=True,
        default_port=8080,
        install_cmd='pip install "mlx-lm>=0.22.0"',
        homepage="https://github.com/ml-explore/mlx-lm",
        notes_en="Requires macOS 14.0+ (Apple Silicon M1+). OpenAI-compatible MLX server without server-side hard context cap.",
        notes_zh="要求 macOS 14.0+（Apple Silicon M1+）。官方 MLX 推理服务（无服务端硬上下文窗口截断参数）。",
        min_macos="14.0",
        min_chip="m1",
    ),
    "vllm-mlx": EngineSpec(
        engine_id="vllm-mlx",
        display_name="vllm-mlx (Paged KV MLX Server)",
        weight_strategy="hf-profile-repo",
        zero_sudo_capable=True,
        default_port=8000,
        install_cmd='pip install "vllm-mlx"',
        homepage="https://github.com/waybarrios/vllm-mlx",
        notes_en="Requires macOS 14.0+ (Apple Silicon M1+). OpenAI-compatible paged-KV MLX server.",
        notes_zh="要求 macOS 14.0+（Apple Silicon M1+）。支持分页 KV 缓存与 `--max-model-len` 的 MLX 服务引擎。",
        min_macos="14.0",
        min_chip="m1",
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
    if "vllm-mlx" in low or "vllm_mlx" in low or "vllm-mlx" in cmd or "vllm_mlx" in cmd:
        return "vllm-mlx"
    if "mlx-lm" in low or "mlx_lm" in low or "mlx_lm." in cmd or "mlx-lm" in cmd:
        return "mlx-lm"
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
        "llama_cpp": shutil.which("llama-server") is not None,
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
    "mlx-lm": "mlx_lm",
    "vllm-mlx": "vllm_mlx",
}


def is_engine_installed(engine_id: str, detected: dict[str, bool] | None = None) -> bool:
    det = detected if detected is not None else detect_installed_engines()
    key = _ENGINE_DETECT_KEY.get(engine_id, engine_id.replace("-", "_").replace(".", "_"))
    return bool(det.get(key, False))


def managed_engine_installed(guide: dict[str, Any]) -> bool:
    runtime = guide.get("runtime")
    if not runtime:
        return False
    root = Path.home() / ".model2metal" / "engines" / runtime
    module = {"mlx-video": "mlx_video", "diffusers-mps": "diffusers"}.get(guide["engine_id"], guide["engine_id"])
    modules = [module]
    if runtime == "diffusers-mps-h3":
        modules.append("lakonlab")
    if guide["engine_id"] in {"diffusers-mps", "mlx-video"}:
        modules.append("peft")
    return (root / "bin/python").is_file() and all(
        any((root / "lib").glob(f"python*/site-packages/{name}/__init__.py")) for name in modules
    )


def _parse_macos_tuple(version_str: str) -> Optional[tuple[int, int]]:
    parsed = parse_version_tuple(version_str)
    if parsed is None:
        return None
    return parsed[0], parsed[1]


def infer_profile_requirements(
    engine_id: Optional[str] = None,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive authoritative OS, chip-generation, and sudo requirements for any profile."""
    prof = profile or {}
    eid = engine_id or infer_engine_id(str(prof.get("engine", "")), prof.get("recipe"))
    spec = ENGINE_SPECS.get(eid, ENGINE_SPECS["omlx"])

    min_macos = str(prof.get("min_macos") or "").strip() or spec.min_macos
    min_chip = str(prof.get("min_chip") or "").strip().lower() or spec.min_chip

    cmd_low = str(((prof.get("recipe") or {}).get("launch_cmd")) or "").lower()
    pid_low = str(prof.get("profile_id") or "").lower()
    ram_gb = int(prof.get("ram_gb") or 0)
    metrics = prof.get("metrics") or {}
    peak_wired = float(metrics.get("peak_wired_gb") or metrics.get("peak_mlx_gb") or 0.0)

    if isinstance(prof.get("requires_sudo"), bool):
        requires_sudo = bool(prof["requires_sudo"])
    elif "sudo sysctl" in cmd_low or pid_low.endswith("-sudo"):
        requires_sudo = True
    elif ram_gb > 24 and (peak_wired > ram_gb * 0.72 or eid == "diffusers-mps"):
        requires_sudo = True
    else:
        requires_sudo = False

    eng_low = str(prof.get("engine") or "").lower()
    recommended_macos = min_macos
    if eid == "llama.cpp" and ("metal 4" in eng_low or "fa_tensor" in eng_low):
        recommended_macos = "26.0"
    elif pid_low == "m4-24g-4bit-dflash-q4-tq4-32k":
        recommended_macos = "27.0"

    return {
        "engine_id": eid,
        "min_macos": min_macos,
        "min_chip": min_chip,
        "recommended_macos": recommended_macos,
        "requires_sudo": requires_sudo,
    }


def resolve_install_guide(
    engine_id: str,
    profile: dict[str, Any] | None = None,
    macos_version: str = "",
    chip_family: str = "",
    use_cn: bool = False,
) -> dict[str, Any]:
    """Return structured 1-line install command and macOS/chip compatibility caveats for an engine + profile."""
    spec = ENGINE_SPECS.get(engine_id, ENGINE_SPECS["omlx"])
    reqs = infer_profile_requirements(engine_id, profile)
    install_cmd = spec.install_cmd
    notes_en = spec.notes_en
    notes_zh = spec.notes_zh
    macos_warning = ""
    chip_warning = ""

    prof_engine = str((profile or {}).get("engine") or "")
    if engine_id == "omlx" and "0.8.3" in prof_engine:
        install_cmd = "pip install https://github.com/jundot/omlx/archive/refs/tags/v0.8.3.zip"
        notes_en = "Requires macOS 15.0+ (Apple Silicon M1+). Pinned to oMLX 0.8.3 (avoids 0.8.6rc1 regression on this model)."
        notes_zh = "要求 macOS 15.0+（Apple Silicon M1+）。该模型锁定安装 oMLX 0.8.3（规避 0.8.6rc1 回归）。"

    # Keep Python engines outside the short-lived uvx cache and system Python.
    runtime = ""
    if install_cmd.startswith("pip install "):
        runtime = engine_id
        if engine_id == "omlx":
            runtime += "-0.8.3" if "0.8.3" in prof_engine else "-0.8.6rc1"
        h3 = engine_id == "diffusers-mps" and "minimax-h3/run.py" in str((profile or {}).get("recipe", {}))
        if h3:
            runtime += "-h3"
            # LakonLab also declares its training/CUDA dependencies (including mmcv).
            # The Mac runner uses the bundled registry shim and only the inference stack.
            install_cmd = (
                'pip install "torch>=2.10" "diffusers==0.40.0" "transformers==5.16.1" "peft==0.20.0" '
                'safetensors sentencepiece accelerate pillow "imageio[ffmpeg]" "setuptools<74" '
                'einops torchvision scipy ftfy beautifulsoup4 av orjson zstandard boto3'
            )
        venv_dir = f'"$HOME/.model2metal/engines/{runtime}"'
        python = f'"$HOME/.model2metal/engines/{runtime}/bin/python"'
        pkgs = install_cmd.removeprefix("pip install ")
        index_flag = f' -i "${{M2M_PYPI_MIRROR:-{DEFAULT_CN_PYPI_MIRROR}}}"' if use_cn else ""
        h3_extra_uv = (
            f' && uv pip install --python {python}{index_flag} --no-deps '
            'https://github.com/Lakonik/LakonLab/archive/c379a26a5748feea5d709bdff00b75662c72a9ae.zip'
            if h3 else ""
        )
        h3_extra_pip = (
            f' && {python} -m pip install{index_flag} --no-deps '
            'https://github.com/Lakonik/LakonLab/archive/c379a26a5748feea5d709bdff00b75662c72a9ae.zip'
            if h3 else ""
        )
        install_cmd = (
            f'if command -v uv >/dev/null 2>&1; then '
            f'([ -x {python} ] || uv venv --python 3.12 {venv_dir}) && uv pip install --python {python}{index_flag} {pkgs}{h3_extra_uv}; '
            f'else ([ -x {python} ] || python3 -m venv {venv_dir}) && {python} -m pip install{index_flag} -U pip && {python} -m pip install{index_flag} {pkgs}{h3_extra_pip}; fi'
        )

    os_ok = is_macos_at_least(macos_version, reqs["min_macos"]) if macos_version else None
    if os_ok is False:
        if engine_id == "splash":
            ver = _parse_macos_tuple(macos_version)
            if ver is not None and ver == (26, 3):
                macos_warning = (
                    f"Detected macOS {macos_version}: Splash v1.8.0 requires macOS 26.4+ natively. "
                    "Upgrade macOS to 26.4+/27+, or build Splash from source with "
                    "model2metal/patches/splash_macos26_3_build.patch."
                )
            else:
                macos_warning = (
                    f"Incompatible OS (detected macOS {macos_version}): Splash requires macOS {reqs['min_macos']}+ "
                    "(Metal 4 MPP + Sparse Buffers). Upgrade macOS or select a llama.cpp/oMLX compat profile."
                )
        else:
            macos_warning = (
                f"Detected macOS {macos_version}: {spec.display_name} requires macOS {reqs['min_macos']}+."
            )

    chip_ok = is_chip_at_least(chip_family, reqs["min_chip"]) if chip_family else None
    if chip_ok is False:
        chip_warning = (
            f"Incompatible chip ({chip_family}): {spec.display_name} requires Apple {reqs['min_chip'].upper()} or newer. "
            "Select a llama.cpp/oMLX compat profile for M1/M2 Macs."
        )

    return {
        "engine_id": spec.engine_id,
        "display_name": spec.display_name,
        "weight_strategy": spec.weight_strategy,
        "zero_sudo_capable": not reqs["requires_sudo"],
        "requires_sudo": reqs["requires_sudo"],
        "min_macos": reqs["min_macos"],
        "min_chip": reqs["min_chip"],
        "recommended_macos": reqs["recommended_macos"],
        "install_cmd": install_cmd,
        "runtime": runtime,
        "homepage": spec.homepage,
        "notes_en": notes_en,
        "notes_zh": notes_zh,
        "macos_warning": macos_warning,
        "chip_warning": chip_warning,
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


# Upstream repositories requiring explicit Hugging Face license acceptance.
_WEIGHT_ACCESS = {
    "black-forest-labs/FLUX.2-klein-9B": "gated",
}

H3_AFFINE_REPO = "multimodalart/MiniMax-H3-Pruned"
H3_AFFINE_PATH = "transformer/adaln_affine.safetensors"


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
        if "ud-iq1-m" in pid.lower():
            allow_patterns.append("*UD-IQ1_M*")
        elif "ud-iq2-m" in pid.lower():
            allow_patterns.append("*UD-IQ2_M*")
        elif "ud-iq2-xs" in pid.lower():
            allow_patterns.append("*UD-IQ2_XS*")
        elif "ud-iq2-xxs" in pid.lower():
            allow_patterns.append("*UD-IQ2_XXS*")
        elif "ud-iq3-s" in pid.lower():
            allow_patterns.append("*UD-IQ3_S*")
        elif "ud-iq3-xxs" in pid.lower():
            allow_patterns.append("*UD-IQ3_XXS*")
        elif "ud-q2-0" in pid.lower():
            allow_patterns.append("*UD-Q2_0*")
        elif "ud-q2-k-xl" in pid.lower():
            allow_patterns.append("*UD-Q2_K_XL*")
        elif "ud-q4-k-xl" in pid.lower():
            allow_patterns.append("*UD-Q4_K_XL*")
        elif "ud-q5-k-xl" in pid.lower():
            allow_patterns.append("*UD-Q5_K_XL*")
        elif "ud-q6-k-xl" in pid.lower():
            allow_patterns.append("*UD-Q6_K_XL*")
        if isinstance(flags.get("draft_repo"), str) and flags["draft_repo"].strip():
            extra_repos.append(str(flags["draft_repo"]).strip())
        if "mtp" in pid.lower() and slug == "gemma-4-26b-a4b":
            allow_patterns.append("mtp-gemma-4-26B-A4B-it.gguf")
        if slug == "inkling-2-mini":
            allow_patterns = ["Inkling-2-Mini-UD-IQ3_XXS.gguf"]
    elif slug in ("flux2-klein-4b", "flux2-klein-9b"):
        allow_patterns = ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*",
                          "transformer/*", "vae/*", "LICENSE*", "README*"]
    elif slug == "minimax-h3":
        # The text-to-video pipeline doesn't use the separate reference or FL2VA pipelines.
        allow_patterns = ["*model_index.json", "audio_scheduler/*", "audio_vae/*", "processor/*",
                          "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*",
                          "vae/*", "LICENSE*", "README*"]

    return {
        "engine_id": engine_id,
        "weight_strategy": "hf-profile-repo",
        "hf_repo": hf_repo,
        "weight_access": _WEIGHT_ACCESS.get(hf_repo, ""),
        "extra_files": {H3_AFFINE_REPO: [H3_AFFINE_PATH]} if slug == "minimax-h3" else {},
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
        elif k in ("max_context", "max-context", "max_context_window"):
            if v is not None and not isinstance(v, bool):
                out["max_context_window"] = int(v)
        else:
            out[k] = v
    return out


def decode_omlx_recipe(recipe_str: str) -> dict[str, Any]:
    """Decode an `omlx-recipe:1:...` string into its canonical oMLX model settings dict."""
    raw = str(recipe_str or "").strip()
    if not raw:
        return {}
    if not raw.startswith("omlx-recipe:1:"):
        raise ValueError(f"Unsupported omlx_recipe prefix: {raw[:32]!r}")
    b64 = raw.split("omlx-recipe:1:", 1)[1].strip()
    if not b64:
        return {}
    padded = b64 + ("=" * (-len(b64) % 4))
    payload = zlib.decompress(base64.urlsafe_b64decode(padded))
    parsed = json.loads(payload.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Decoded omlx_recipe payload must be a JSON object")
    return parsed


def encode_omlx_recipe(flags: dict[str, Any]) -> str:
    """Encode canonical oMLX settings dict into an `omlx-recipe:1:...` string."""
    norm = normalize_omlx_flags(flags)
    payload = json.dumps(norm, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(zlib.compress(payload)).decode("ascii").rstrip("=")
    return f"omlx-recipe:1:{b64}"


def resolve_effective_omlx_settings_and_recipe(
    profile: dict[str, Any],
    *,
    usage_mode: str = "copilot",
    ram_gb: Optional[int] = None,
    meta: dict[str, Any] | None = None,
    model_dir: Path | None = None,
    force_target_ctx: Optional[int] = None,
    target_headroom_tier: Optional[str] = None,
    allow_manual_fallback_ctx: bool = True,
) -> dict[str, Any]:
    """Losslessly merge pre-encoded `omlx_recipe` base dict with `recipe.flags` and clamp `max_context_window`."""
    prof = profile if isinstance(profile, dict) else {}
    rec = prof.get("recipe") if isinstance(prof.get("recipe"), dict) else {}
    base_dict = deepcopy(decode_omlx_recipe(str(rec.get("omlx_recipe") or "")))
    norm_flags = normalize_omlx_flags(rec.get("flags") if isinstance(rec.get("flags"), dict) else {})

    adjustments: list[dict[str, Any]] = []
    for fk, fv in norm_flags.items():
        if fk == "max_context_window":
            continue
        if fk in base_dict and base_dict[fk] != fv:
            adjustments.append(
                {
                    "flag": fk,
                    "original": base_dict[fk],
                    "adjusted": fv,
                    "reason": f"recipe.flags['{fk}'] overrides pre-encoded omlx_recipe setting.",
                }
            )
    merged: dict[str, Any] = {**base_dict, **norm_flags}

    cat = str(prof.get("category") or (meta or {}).get("category") or "llm").strip().lower()
    plan = resolve_effective_execution_plan(
        cat,
        meta,
        prof,
        ram_gb=ram_gb,
        requested_usage_mode=usage_mode,
        target_headroom_tier=target_headroom_tier,
        force_target_ctx=force_target_ctx,
        allow_manual_fallback_ctx=allow_manual_fallback_ctx,
    )
    target_ctx = plan["deploy_target_ctx"]
    orig_ctx_raw = merged.get("max_context_window")
    orig_ctx = int(orig_ctx_raw) if isinstance(orig_ctx_raw, int) and not isinstance(orig_ctx_raw, bool) and orig_ctx_raw > 0 else None

    if isinstance(target_ctx, int) and target_ctx > 0:
        if orig_ctx is None or orig_ctx > target_ctx or (force_target_ctx is not None and force_target_ctx <= orig_ctx):
            merged["max_context_window"] = int(target_ctx)
            if orig_ctx is not None and orig_ctx != int(target_ctx):
                adjustments.append(
                    {
                        "flag": "max_context_window",
                        "original": orig_ctx,
                        "adjusted": int(target_ctx),
                        "reason": f"Clamped oMLX max_context_window from {orig_ctx} to {int(target_ctx)} for usage_mode='{usage_mode}'.",
                    }
                )

    if plan.get("fallback_from_copilot"):
        adjustments.append(
            {
                "flag": "headroom_tier_fallback",
                "warning": True,
                "original": "copilot",
                "adjusted": plan["effective_headroom_tier"],
                "reason": (
                    f"Working set ({plan.get('ws_at_effective_ctx_gib')} GiB) exceeds strict copilot multitasking budget; "
                    "running in light-background solo_desktop tier (close heavy background tabs/IDEs)."
                ),
            }
        )
    if plan.get("unusable_ctx_fallback"):
        adjustments.append(
            {
                "flag": "unusable_interactive_ctx",
                "warning": True,
                "original": orig_ctx,
                "adjusted": merged.get("max_context_window"),
                "reason": "Profile has no interactive-passing context tier; conservatively capped for manual experimental run.",
            }
        )

    encoded = encode_omlx_recipe(merged)
    return {
        "settings": merged,
        "omlx_recipe": encoded,
        "effective_ctx": merged.get("max_context_window"),
        "plan": plan,
        "adjustments": adjustments,
        "model_dir": str(model_dir) if model_dir is not None else None,
    }


def clamp_splash_max_memory(
    cmd: str,
    metal_working_set_mb: Optional[int],
) -> tuple[str, Optional[dict[str, Any]]]:
    """Clamp Splash `--max-memory` to the host Mac's live Metal working set ceiling if it would exceed it.

    Preserves verified lab values on Macs whose Metal limit already accommodates them (e.g. 18G on
    macOS 26/27 24 GB where recommendedMaxWorkingSetSize is 18,186 MiB / 19.07 GB), while preventing
    startup crashes on hosts with tighter Metal ceilings (e.g. ~16.8 GB).
    """
    if not cmd or not metal_working_set_mb or metal_working_set_mb <= 0:
        return cmd, None
    m = re.search(r"(--max-memory(?:=|\s+))(\d+(?:\.\d+)?)([GgMm])\b", cmd)
    if not m:
        return cmd, None
    val = float(m.group(2))
    unit = m.group(3).upper()
    # Splash parses `18G` as decimal GB (~17,166 MiB) and `11000M` as MiB; compare in MiB.
    req_mib = int(round(val * (1000 ** 3) / (1024 ** 2))) if unit == "G" else int(round(val))
    ceiling_mib = int(metal_working_set_mb * 0.96)
    if req_mib <= ceiling_mib:
        return cmd, None
    safe_mib = max(4096, (int(metal_working_set_mb * 0.93) // 256) * 256)
    orig_token = f"{m.group(2)}{m.group(3)}"
    new_token = f"{safe_mib}M"
    updated = cmd[: m.start(2)] + new_token + cmd[m.end(3) :]
    return updated, {
        "flag": "--max-memory",
        "original": orig_token,
        "adjusted": new_token,
        "host_metal_working_set_mb": metal_working_set_mb,
        "reason": (
            f"Profile requested --max-memory {orig_token} (~{req_mib} MiB), exceeding this Mac's live "
            f"Metal recommendedMaxWorkingSetSize ({metal_working_set_mb} MiB); clamped to {new_token} to prevent startup failure."
        ),
    }


def probe_hf_mirrors(
    custom_endpoint: Optional[str] = None,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Quickly probe reachability and TTFB of Hugging Face vs hf-mirror.com (no auth headers sent)."""
    targets = ["https://huggingface.co", "https://hf-mirror.com"]
    if custom_endpoint and custom_endpoint.strip().rstrip("/") not in targets:
        targets.insert(0, custom_endpoint.strip().rstrip("/"))

    results: list[dict[str, Any]] = []
    for base in targets:
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(f"{base}/api/models?limit=1", method="HEAD")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                results.append({"endpoint": base, "reachable": True, "status": resp.status, "ttfb_ms": ms})
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            results.append({"endpoint": base, "reachable": False, "error": str(exc)[:120], "ttfb_ms": ms})

    ok = [r for r in results if r["reachable"]]
    recommended = min(ok, key=lambda r: float(r["ttfb_ms"]))["endpoint"] if ok else (custom_endpoint or "https://huggingface.co")
    return {
        "probes": results,
        "recommended_endpoint": recommended,
        "note": (
            "HEAD latency only reflects API reachability; actual large-file LFS throughput varies by ISP/CDN. "
            "Set custom HF_ENDPOINT or install hf_transfer/hf_xet if speeds are slow."
        ),
    }


_CLI_CTX_REPLACE_RE = re.compile(
    r"((?<!\S)(?:-c|--ctx-size|--max-context|--max-model-len|--context-length)(?:=|\s+))(\d+)\b"
)
_PYTHON_INLINE_GUARD_RE = re.compile(r"""\bpython3?(?:\.\d+)?\s+-c\s+(?:'[^']*'|"[^"]*")""")


def clamp_launch_cmd_for_usage_mode(
    cmd: str,
    profile: dict[str, Any],
    *,
    engine_id: Optional[str] = None,
    usage_mode: str = "copilot",
    ram_gb: Optional[int] = None,
    meta: dict[str, Any] | None = None,
    force_target_ctx: Optional[int] = None,
    target_headroom_tier: Optional[str] = None,
    metal_working_set_mb: Optional[int] = None,
    allow_manual_fallback_ctx: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Clamp explicit CLI context windows down (never up), preserve Splash `--max-memory`, and emit safety warnings."""
    prof = profile if isinstance(profile, dict) else {}
    eid = engine_id or infer_engine_id(str(prof.get("engine") or ""), prof.get("recipe"))
    cat = str(prof.get("category") or (meta or {}).get("category") or "llm").strip().lower()
    adjustments: list[dict[str, Any]] = []

    plan = resolve_effective_execution_plan(
        cat,
        meta,
        prof,
        ram_gb=ram_gb,
        requested_usage_mode=usage_mode,
        target_headroom_tier=target_headroom_tier,
        force_target_ctx=force_target_ctx,
        allow_manual_fallback_ctx=allow_manual_fallback_ctx,
    )
    target_ctx = plan["deploy_target_ctx"]
    updated = cmd

    if cat in ("llm", "vlm") and updated and isinstance(target_ctx, int) and target_ctx > 0:
        if eid in ("llama.cpp", "splash", "vllm-mlx"):
            inline_spans = [m.span() for m in _PYTHON_INLINE_GUARD_RE.finditer(updated)]

            def _in_inline(pos: int) -> bool:
                return any(s <= pos < e for s, e in inline_spans)

            matches = [m for m in _CLI_CTX_REPLACE_RE.finditer(updated) if not _in_inline(m.start())]
            if matches:
                m0 = matches[0]
                cur_ctx = int(m0.group(2))
                if cur_ctx > target_ctx:
                    updated = updated[: m0.start(2)] + str(int(target_ctx)) + updated[m0.end(2) :]
                    adjustments.append(
                        {
                            "flag": m0.group(1).strip(),
                            "original": cur_ctx,
                            "adjusted": int(target_ctx),
                            "reason": (
                                f"Clamped context window from {cur_ctx} down to verified {int(target_ctx)} "
                                f"for usage_mode='{usage_mode}'."
                            ),
                        }
                    )
            else:
                ctx_flag = (
                    "--max-context"
                    if eid == "splash"
                    else ("-c" if eid == "llama.cpp" else "--max-model-len")
                )
                host_m = re.search(r"(?<!\S)--host\b", updated)
                insert_tok = f"{ctx_flag} {int(target_ctx)}"
                if host_m:
                    updated = updated[: host_m.start()].rstrip() + f" {insert_tok} " + updated[host_m.start() :]
                else:
                    updated = f"{updated.rstrip()} {insert_tok}"
                adjustments.append(
                    {
                        "flag": ctx_flag,
                        "original": None,
                        "adjusted": int(target_ctx),
                        "reason": f"Injected explicit {ctx_flag} {int(target_ctx)} for usage_mode='{usage_mode}'.",
                    }
                )
        elif eid == "mlx-lm":
            adjustments.append(
                {
                    "flag": "context_window_unconstrained",
                    "warning": True,
                    "original": None,
                    "adjusted": int(target_ctx),
                    "reason": (
                        f"Engine '{eid}' has no server-side hard context window limit flag; keep client requests "
                        f"within <= {int(target_ctx)} tokens."
                    ),
                }
            )

    if eid == "splash" and metal_working_set_mb:
        updated, mem_adj = clamp_splash_max_memory(updated, metal_working_set_mb)
        if mem_adj:
            adjustments.append(mem_adj)
            adj_m = re.match(r"^(\d+)M$", str(mem_adj.get("adjusted") or ""))
            ws_gib = plan.get("ws_at_effective_ctx_gib")
            if adj_m and isinstance(ws_gib, (int, float)) and int(adj_m.group(1)) < float(ws_gib) * 1024.0:
                adjustments.append(
                    {
                        "flag": "splash_metal_ceiling_below_verified_ws",
                        "warning": True,
                        "original": mem_adj.get("original"),
                        "adjusted": mem_adj.get("adjusted"),
                        "reason": (
                            f"Host live Metal ceiling clamped --max-memory to {mem_adj.get('adjusted')}, which is below "
                            f"the profile's verified working set ({float(ws_gib):.2f} GiB); runtime memory pressure may occur."
                        ),
                    }
                )

    if plan.get("fallback_from_copilot"):
        adjustments.append(
            {
                "flag": "headroom_tier_fallback",
                "warning": True,
                "original": "copilot",
                "adjusted": plan["effective_headroom_tier"],
                "reason": (
                    f"Working set ({plan.get('ws_at_effective_ctx_gib')} GiB) exceeds strict copilot multitasking budget; "
                    "running in light-background solo_desktop tier (close heavy background tabs/IDEs)."
                ),
            }
        )
    if plan.get("unusable_ctx_fallback"):
        adjustments.append(
            {
                "flag": "unusable_interactive_ctx",
                "warning": True,
                "original": None,
                "adjusted": target_ctx,
                "reason": "Profile has no interactive-passing context tier; conservatively capped for manual experimental run.",
            }
        )

    return updated, adjustments


def build_personalized_launch_cmd_with_info(
    rec: Any,
    profile: dict[str, Any],
    model_dir: Path,
    use_cn: bool = False,
    metal_working_set_mb: Optional[int] = None,
    *,
    usage_mode: str = "copilot",
    ram_gb: Optional[int] = None,
    target_headroom_tier: Optional[str] = None,
    force_target_ctx: Optional[int] = None,
    allow_manual_fallback_ctx: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Generate a ready-to-run shell command plus host- and usage-mode safety adjustments."""
    cmd = build_personalized_launch_cmd(rec, profile, model_dir, use_cn=use_cn)
    engine_id = infer_engine_id(str(profile.get("engine", "")), profile.get("recipe"))
    raw_meta = getattr(rec, "meta", None) if rec is not None else None
    if raw_meta is None and isinstance(rec, dict):
        raw_meta = rec
    rec_cat = getattr(rec, "category", None) if rec is not None else None
    if rec_cat and (not isinstance(raw_meta, dict) or not raw_meta.get("category")):
        eff_meta: dict[str, Any] | None = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        eff_meta["category"] = rec_cat
    else:
        eff_meta = raw_meta if isinstance(raw_meta, dict) else None
    return clamp_launch_cmd_for_usage_mode(
        cmd,
        profile,
        engine_id=engine_id,
        usage_mode=usage_mode,
        ram_gb=ram_gb,
        meta=eff_meta,
        force_target_ctx=force_target_ctx,
        target_headroom_tier=target_headroom_tier,
        metal_working_set_mb=metal_working_set_mb,
        allow_manual_fallback_ctx=allow_manual_fallback_ctx,
    )


def _shell_arg(value: str) -> str:
    # Static previews use literal ~/Models/...; quoting the tilde prevents expansion.
    return '"$HOME"/' + shlex.quote(value[2:]) if value.startswith("~/") else shlex.quote(value)


def _shell_env_assign(token: str) -> str:
    key, val = token.split("=", 1)
    return f"{key}={_shell_arg(val)}"


def _gguf_path(model_dir: Path, name: str, slug: str) -> Path:
    """Prefer an existing exact file. HF preserves the quant directory for split GGUFs."""
    basename = Path(name).name
    if (model_dir / basename).is_file():
        return model_dir / basename
    if slug == "qwen4-35b-a3b" and basename.endswith("-UD-IQ1_M.gguf"):
        basename = basename[:-5] + "-00001-of-00002.gguf"
    split = re.search(r"-(UD-[A-Z0-9_]+)-\d{5}-of-\d{5}\.gguf$", basename)
    if split and not (model_dir / basename).is_file():
        return model_dir / split[1] / basename
    return model_dir / basename


def _media_args(args: list[str], category: str, model_dir: Path) -> list[str]:
    if len(args) > 1 and args[1] in SCRIPTS:
        args[:2] = ["python3", "-m", "model2metal.runners." + SCRIPTS[args[1]]]
    if "--cache-dir" in args:
        pos = args.index("--cache-dir") + 1
        args[pos] = str(model_dir / Path(args[pos]).name)
    if "model2metal.runners.wan_mlx" in args:
        args.extend(["--q8-cache", str(model_dir / "wan22_mlx_q8_cache")])
    if "model2metal.runners.h3_video" in args and "--affine" not in args:
        args.extend(["--affine", str(model_dir / ".m2m-aux" / H3_AFFINE_PATH)])
    if "-c" in args:
        # Preserve shell quoting and take the prompt from the environment, never as code.
        i = args.index("-c") + 1
        args[i] = args[i].replace("p('...',", "p(__import__('os').environ.get('M2M_PROMPT') or 'A quiet garden at sunrise',")
        return args
    # Interactive use should generate once. Benchmarks keep their own warmup defaults.
    if "--warmup" in args:
        args.remove("--warmup")
    if "model2metal.runners.dit_2stage" in args:
        if "--warm-runs" not in args:
            args.extend(["--warm-runs", "0"])
        flag = "--out-png"
    elif "model2metal.runners.h3_offload" in args:
        flag = "--out"
    else:
        flag = "--output"
    if flag not in args:
        args.extend([flag, "out.mp4" if category == "video" else "out.png"])
    return args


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
        raw_mm = flags.get("max_memory") if "max_memory" in flags else flags.get("max-memory")
        if raw_mm:
            parts.extend(["--max-memory", str(raw_mm)])
        parts.extend(["--host", "127.0.0.1", "--port", str(extract_port_from_cmd(raw_cmd))])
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
                    'from omlx.cli import main; main()" '
                    f'serve --model-dir {_shell_arg(str(model_dir))} --host 127.0.0.1 --port 8000'
                )
            return f'omlx serve --model-dir {_shell_arg(str(model_dir))} --host 127.0.0.1 --port 8000'
        return f"# Inspect profile {profile.get('profile_id')} for {rec.name}"

    cmd = raw_cmd.replace("from omlx.cli import cli_main; cli_main()", "from omlx.cli import main; main()")
    if rec.slug == "qwen-image-2.1" and cmd.startswith("mflux-generate-qwen "):
        cmd = cmd.replace("mflux-generate-qwen ", "mflux-generate-qwen-2.1 ", 1)
    # Strip trailing inline comments when generating shell execution line
    cmd = re.sub(r"\s+#\s+.*$", "", cmd).strip()

    # 3. Replace packaged 2-stage DiT script path with importable module invocation
    cmd = re.sub(
        r"\bpython3?\s+scripts/m2m_dit_(?:24|16)gb\.py\b",
        "python3 -m model2metal.runners.dit_2stage",
        cmd,
    )

    # System changes are a separate prerequisite, never an implicit part of launch.
    cmd = re.sub(r"^sudo\s+sysctl\s+(?:-w\s+)?iogpu\.wired_limit_mb=\d+\s*&&\s*", "", cmd)
    raw_args = shlex.split(cmd)
    env_prefix: list[str] = []
    idx = 0
    while idx < len(raw_args) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=.*", raw_args[idx]):
        env_prefix.append(raw_args[idx])
        idx += 1
    args = raw_args[idx:]
    if not args or not (
        args[0] in ("python", "python3", "omlx", "draw-things-cli")
        or args[0].startswith(("llama-server", "mflux-"))
    ):
        return cmd

    if args[0] == "python":
        args[0] = "python3"
    for i, arg in enumerate(args):
        if i and args[i - 1] in ("-m", "-md") and arg.endswith(".gguf"):
            args[i] = str(_gguf_path(model_dir, arg, rec.slug))
        elif i and args[i - 1] == "-c" and "/path/to/" in arg:
            # Quote the Python literal before quoting the shell argument.
            path = repr(str(model_dir))
            if str(model_dir).startswith("~/"):
                path = "str(__import__('pathlib').Path.home() / " + repr(str(model_dir)[2:]) + ")"
            args[i] = re.sub(r"'/path/to/[^']+'", lambda _: path, arg)
        elif arg.startswith(("/path/to/", "~/Models/")):
            if i and args[i - 1] == "--cache-dir":
                continue
            if i and args[i - 1] in ("--lora-dir", "--adapter-dir"):
                sibling = weights["extra_repos"][0].split("/")[-1] if weights["extra_repos"] else Path(arg).name
                args[i] = str(model_dir.parent / sibling)
            else:
                args[i] = str(model_dir)

    if rec.category in ("image", "video"):
        args = _media_args(args, rec.category, model_dir)
    if engine_id == "omlx" and "serve" in args:
        if "--host" not in args:
            args.extend(["--host", "127.0.0.1"])
        if "--port" not in args:
            args.extend(["--port", "8000"])
    prefix_str = " ".join(_shell_env_assign(tok) for tok in env_prefix)
    body_str = " ".join(_shell_arg(arg) for arg in args)
    return f"{prefix_str} {body_str}" if prefix_str else body_str


def extract_port_from_cmd(cmd: str, default_port: int = 8000) -> int:
    m = re.search(r"--port\s+(\d+)", cmd or "")
    return int(m.group(1)) if m else default_port


def post_start_usage(
    engine_id: str,
    slug: str,
    category: str,
    profile: dict[str, Any] | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Return clear next-step usage & verification instructions after launching a model."""
    spec = ENGINE_SPECS.get(engine_id, ENGINE_SPECS["omlx"])
    cmd = str(((profile or {}).get("recipe") or {}).get("launch_cmd") or "")

    if category in ("llm", "vlm"):
        port = extract_port_from_cmd(cmd, default_port=spec.default_port or 8000)
        api_url = f"http://127.0.0.1:{port}/v1"
        pid = (profile or {}).get("profile_id")
        profile_option = f" --profile {shlex.quote(str(pid))}" if pid else ""
        return {
            "kind": "openai-api",
            "api_base_url": api_url,
            "verify_cmd": f"m2m verify {slug} --url {api_url}{profile_option}",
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
    root = (model_dir or Path(f"~/Models/{slug}")) / "outputs"
    return {
        "kind": "media-file",
        "api_base_url": None,
        "output_file": out_file,
        "output_directory": str(root),
        "verify_cmd": "open " + _shell_arg(str(root)),
        "clients_en": f"Each run saves {out_file} in a new folder under {root}. The terminal prints the full path.",
        "clients_zh": f"查看终端打印的文件路径。每次生成的 {out_file} 都保存在 {root} 下的独立目录。",
    }
