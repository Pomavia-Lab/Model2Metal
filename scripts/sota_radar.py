#!/usr/bin/env python3
"""Model2Metal SOTA Radar — Deduplicated Upstream Engine, HF & Architecture Re-Test Judge.

Scans three external signal channels every N hours to ensure Model2Metal stays
at the physical frontier on Apple Silicon — with strict 4-layer deduplication
(zero repeat pushes, zero CUDA/hobbyist-repack spam) and automatic Pomavia Lab
architecture-aware model re-test evaluation across all verified hardware tiers:

1. 8 Core Inference Engines (releases + Apple Silicon Metal/speculative/DiT commits):
   - ml-explore/mlx
   - ml-explore/mlx-lm
   - jundot/omlx
   - incoai/splash (Model-First Metal 4 MPP + DFlash2 + ANE FFN)
   - drawthingsai/draw-things-community (Draw Things CLI / i8x / Metal FlashAttention)
   - ggml-org/llama.cpp (ggml-metal & speculative paths)
   - filipstrand/mflux
   - blaizzy/mlx-video
2. Trusted Apple Silicon SOTA Quantization & Draft Repos (`mlx-community`, `unsloth`,
   `jundot`, `z-lab`, `incoai`, `RadixArk`, etc.):
   - Filters out CUDA-only (`vllm`, `awq`, `gptq`, `exl2`, `trtllm`, plain NVIDIA NVFP4)
     and hobbyist uncensored/abliterated re-uploads; collapses multi-bit sibling uploads
     into one topic key so the group is never spammed.
3. Architecture & Roofline Re-Test Evaluator:
   - Cross-references upstream engine versions & new Metal/speculative/DiT kernels
     against all tracked models' architectures (GDN+NAX, Splash DFlash2/PLE/ANE/NVFP4,
     Draw Things i8x/MFA, MLA+Engram, Loop+MTP, llama.cpp FA/FP8, MLX/MPS DiT) and
     Hardware Roofline gates (`η_BW` / `η_FLOPs`) across all verified Apple Silicon tiers
     to decide WHICH exact models and hardware tiers warrant a Pomavia Lab bare-metal
     re-test vs which are already at Silicon Roofline.

Security Note:
- Webhook URLs and tokens are NEVER hardcoded in this repository. Configure
  `M2M_LARK_WEBHOOK` via environment variable or `~/.m2m-secrets/sota_radar.env`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.hardware import normalize_chip_family
from model2metal.registry import ModelRecord, find_repo_root, load_registry
from model2metal.roofline import compute_profile_roofline
from model2metal.schema import extract_headline_perf

GITHUB_REPO = "Pomavia-Lab/Model2Metal"
DEFAULT_SECRET_DIR = Path.home() / ".m2m-secrets"
DEFAULT_ENV_FILE = DEFAULT_SECRET_DIR / "sota_radar.env"
DEFAULT_STATE_FILE = DEFAULT_SECRET_DIR / "sota_radar_state.json"

# 1. Eight Core Upstream Apple Silicon AI Engines
ENGINE_WATCHLIST: list[dict[str, Any]] = [
    {
        "repo": "ml-explore/mlx",
        "label": "MLX Core",
        "commit_path": "mlx/backend/metal",
        "keywords": (
            "gated_delta", "nax", "qmm", "gather_qmm", "quantized", "sdpa",
            "attention", "fp8", "nvfp4", "m5", "m6", "simdgroup", "fast",
        ),
    },
    {
        "repo": "ml-explore/mlx-lm",
        "label": "mlx-lm",
        "commit_path": "mlx_lm",
        "keywords": (
            "speculative", "mtp", "draft", "dflash", "qsa", "gdn", "mla",
            "cache", "kv", "quant", "moe", "qwen", "deepseek", "glm", "gemma",
        ),
    },
    {
        "repo": "jundot/omlx",
        "label": "oMLX",
        "commit_path": "",
        "keywords": (
            "mtp", "dflash", "turboquant", "q4a8", "q8a8", "offload", "splash",
            "ple", "kda", "gdn", "ane", "glm", "deepseek", "qwen", "gemma",
        ),
    },
    {
        "repo": "incoai/splash",
        "label": "Splash",
        "commit_path": "",
        "keywords": (
            "dflash", "nvfp4", "fp4", "bf16", "state-format", "kv-format", "kv",
            "ple", "ane", "metal", "mpp", "kernel", "decode", "prefill", "verify",
            "qwen", "gemma", "inkling", "glm", "deepseek", "moe", "quant", "gguf",
            "memory", "weights", "cache", "context", "m4", "m5", "m6",
        ),
    },
    {
        "repo": "drawthingsai/draw-things-community",
        "label": "Draw Things",
        "commit_path": "",
        "keywords": (
            "i8x", "q8p", "q6p", "q4p", "mfa", "metal", "flash", "attention", "ane",
            "flux", "z-image", "zimage", "qwen", "wan", "minimax", "h3", "dit",
            "quant", "lora", "draw-things-cli", "cli", "speed", "kernel", "vae",
            "fp8", "bf16", "m4", "m5", "m6",
        ),
    },
    {
        "repo": "ggml-org/llama.cpp",
        "label": "llama.cpp (ggml-metal)",
        "commit_path": "ggml/src/ggml-metal",
        "keywords": (
            "fa", "flash", "f8_e4m3", "fp8", "simdgroup", "iq2", "iq1",
            "kv_rows", "moe", "mul_mat_id", "mtp", "neural accelerator", "m5", "m6",
        ),
    },
    {
        "repo": "filipstrand/mflux",
        "label": "mflux",
        "commit_path": "",
        "keywords": (
            "flux", "klein", "qwen-image", "z-image", "quant", "w8a8",
            "fuse", "cache", "8-bit", "4-bit", "speed",
        ),
    },
    {
        "repo": "blaizzy/mlx-video",
        "label": "mlx-video",
        "commit_path": "",
        "keywords": (
            "wan", "ltx", "h3", "minimax", "quant", "lora", "vae", "compile", "speed",
        ),
    },
]

# Commit noise filter: exclude non-Apple-Silicon backends, infra, TLS, docs, training gradients
COMMIT_NOISE_SUBSTRINGS = (
    "cuda", "vulkan", "sycl", "rocm", "kompute", "cann", "opencl",
    "https listener", "tls", "multicast", "cluster", "cotangent", "gradient",
    "unordered_set", "smallunorderedset", "readme", "typo", "ci:", "chore:",
    "docs:", "swiftlint",
)

# 2. Trusted Apple Silicon HF Authors & Anti-Noise Filters
HF_TRUSTED_AUTHORS = (
    "mlx-community",
    "unsloth",
    "jundot",
    "z-lab",
    "incoai",
    "radixark",
    "lmstudio-community",
    "bartowski",
    "prince-canuma",
    "blaizzy",
)
HF_NON_MAC_SUBSTRINGS = (
    "vllm", "sglang", "tensorrt", "trtllm", "exl2", "awq", "gptq",
    "bnb-4bit", "bitsandbytes", "marlin", "2080ti", "3090", "4090", "5090", "infernix",
)
HF_FINETUNE_NOISE_SUBSTRINGS = (
    "uncensored", "abliterated", "heretic", "obliterated", "nsfw",
    "unbound", "roleplay", "basalt", "cyber-frost", "cyberzorro",
)

HF_FAMILY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("deepseek-v4.1-flash", re.compile(r"deepseek[-_.]?v4", re.I)),
    ("glm-5.3-flash", re.compile(r"glm[-_.]?5\.?3[-_.]?flash", re.I)),
    ("glm-5.3", re.compile(r"glm[-_.]?5\.?3(?!.*flash)", re.I)),
    ("qwen3.8-flash-next", re.compile(r"qwen3\.?8[-_.]?flash", re.I)),
    ("qwen3.8-27b", re.compile(r"qwen3\.?8[-_.]?27b", re.I)),
    ("qwen3.6-35b-a3b", re.compile(r"qwen3\.?6[-_.]?35b[-_.]?a3b", re.I)),
    ("qwen4-35b-a3b", re.compile(r"qwen4[-_.]?35b[-_.]?a3b", re.I)),
    ("qwen4-family (new)", re.compile(r"qwen4[-_.][a-z0-9]", re.I)),
    ("gemma-4-26b-a4b", re.compile(r"gemma[-_.]?4[-_.]?26b", re.I)),
    ("muse-spark-open-816b", re.compile(r"muse[-_.]?spark", re.I)),
    ("hy4-flash", re.compile(r"hy[-_.]?v?4[-_.]?flash", re.I)),
    ("inkling-2-mini", re.compile(r"inkling[-_.]?2", re.I)),
    ("flux2-klein-9b", re.compile(r"flux\.?2[-_.]?klein[-_.]?9b", re.I)),
    ("flux2-klein-4b", re.compile(r"flux\.?2[-_.]?klein[-_.]?4b", re.I)),
    ("qwen-image-2.1", re.compile(r"qwen[-_.]?image[-_.]?2\.?1", re.I)),
    ("z-image-turbo", re.compile(r"z[-_.]?image[-_.]?turbo", re.I)),
    ("wan2.2-t2v-a14b", re.compile(r"wan[-_.]?2\.?2.*14b", re.I)),
    ("minimax-h3-image", re.compile(r"h3[-_.]?image", re.I)),
    ("minimax-h3", re.compile(r"(?:minimax[-_.]?h3|pi[-_.]?h3)(?!.*image)", re.I)),
]
HF_HIGH_VALUE_QUANT_RE = re.compile(
    r"(oq\d+(?:\.\d+)?[a-z]*|optiq|mtp|dflash2?|nvfp4|mxfp4|ud-iq[123]|ud-q[234]|iq1_m|iq2_xxs|iq2_xs|iq2_m|iq3_xxs|q4a8|q8a8|i8x|q8p|q6p|q4p|turbo|8bit|4bit)",
    re.I,
)

# 3. Model Architecture Metadata for Re-Test Impact Matching
MODEL_ARCH_TAGS: dict[str, set[str]] = {
    "deepseek-v4.1-flash": {"omlx", "mla", "engram", "moe", "mtp", "fp8-hybrid", "splash-candidate"},
    "gemma-4-26b-a4b": {"omlx", "llamacpp", "dflash", "turboquant", "moe", "splash-candidate"},
    "glm-5.3": {"llamacpp", "llamacpp-fa", "moe", "mtp", "ud-iq2", "splash-candidate"},
    "glm-5.3-flash": {"omlx", "moe", "mtp", "turboquant", "splash-candidate"},
    "hy4-flash": {"omlx", "moe", "engram", "mtp", "oq"},
    "inkling-2-mini": {"omlx", "splash", "dflash", "ane", "loop", "mtp", "oq"},
    "muse-spark-open-816b": {"llamacpp", "llamacpp-fa", "moe", "ud-iq2"},
    "qwen3.6-35b-a3b": {"omlx", "splash", "gdn", "nax", "q4a8", "dflash", "ane", "moe"},
    "qwen4-35b-a3b": {"omlx", "splash", "gdn", "nax", "q4a8", "dflash", "mtp", "moe", "oq", "ple", "ane"},
    "qwen3.8-27b": {"omlx", "splash", "gdn", "nax", "q4a8", "dflash", "ane", "dense"},
    "qwen3.8-flash-next": {"omlx", "gdn", "nax", "q8a8", "moe", "mtp", "oq"},
    "flux2-klein-4b": {"mflux", "draw-things", "dit-flux"},
    "flux2-klein-9b": {"mflux", "mps-dit", "draw-things-candidate", "dit-flux"},
    "minimax-h3-image": {"mps-dit", "draw-things", "dit-h3"},
    "qwen-image-2.1": {"mflux", "draw-things-candidate", "dit-qwen"},
    "z-image-turbo": {"mflux", "draw-things", "dit-zimage"},
    "minimax-h3": {"mps-dit", "dit-h3-video"},
    "wan2.2-t2v-a14b": {"mps-dit", "mlx-video", "draw-things-candidate", "dit-wan"},
}

# Explicit model-family tokens inside Splash / Draw Things release notes & commit messages
SPLASH_MODEL_MATCHERS: dict[str, tuple[str, ...]] = {
    "qwen4-35b-a3b": ("qwen4", "qwen 4", "ple"),
    "qwen3.6-35b-a3b": ("qwen3.6", "qwen 3.6", "qwen3.5", "qwen3_5", "gdn", "state-format"),
    "qwen3.8-27b": ("qwen3.8", "qwen 3.8", "27b", "gdn", "state-format"),
    "inkling-2-mini": ("inkling",),
    "gemma-4-26b-a4b": ("gemma-4", "gemma4", "gemma 4"),
    "glm-5.3": ("glm-5", "glm5", "glm 5"),
    "glm-5.3-flash": ("glm-5", "glm5", "glm 5"),
    "deepseek-v4.1-flash": ("deepseek-v4", "deepseek v4", "deepseek 4"),
}
SPLASH_GENERIC_PERF_TOKENS: tuple[str, ...] = (
    "dflash", "nvfp4", "4-bit kv", "kv-format", "state-format", "bf16 state",
    "metal", "mpp", "ane", "decode", "prefill", "verify", "kernel",
)
DRAWTHINGS_MODEL_MATCHERS: dict[str, tuple[str, ...]] = {
    "flux2-klein-4b": ("flux.2", "flux2", "flux 2", "klein"),
    "flux2-klein-9b": ("flux.2", "flux2", "flux 2", "klein", "9b"),
    "z-image-turbo": ("z-image", "zimage", "z image"),
    "minimax-h3-image": ("minimax h3", "h3 image", "h3-image", "minimax-h3"),
    "qwen-image-2.1": ("qwen-image", "qwen image"),
    "wan2.2-t2v-a14b": ("wan2.2", "wan 2.2", "wan-2.2"),
}
DRAWTHINGS_GENERIC_PERF_TOKENS: tuple[str, ...] = (
    "i8x", "q8p", "q6p", "q4p", "mfa", "flashattention", "flash attention",
    "metal", "ane", "draw-things-cli", "kernel", "speed", "vae",
)


def load_env_file(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def load_state(state_path: Path) -> dict[str, Any]:
    default: dict[str, Any] = {
        "initialized": False,
        "seen_releases": {},
        "seen_commits": [],
        "seen_hf_repos": [],
        "seen_speed_alerts": [],
        "notified_topics": [],
        "pushed_signal_ids": [],
        "pushed_retest_keys": [],
        "pushed_digest_hashes": [],
        "last_scan_at": "",
    }
    if state_path.is_file():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                default.update(data)
        except Exception:
            pass
    return default


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state["seen_commits"] = list(dict.fromkeys(state.get("seen_commits", [])))[-800:]
    state["seen_hf_repos"] = list(dict.fromkeys(x.lower() for x in state.get("seen_hf_repos", [])))[-1500:]
    state["seen_speed_alerts"] = list(dict.fromkeys(state.get("seen_speed_alerts", [])))[-400:]
    state["notified_topics"] = list(dict.fromkeys(state.get("notified_topics", [])))[-600:]
    state["pushed_signal_ids"] = list(dict.fromkeys(state.get("pushed_signal_ids", [])))[-1000:]
    state["pushed_retest_keys"] = list(dict.fromkeys(state.get("pushed_retest_keys", [])))[-500:]
    state["pushed_digest_hashes"] = list(dict.fromkeys(state.get("pushed_digest_hashes", [])))[-200:]
    tmp = state_path.with_name(state_path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(state_path)


def gh_api_json(endpoint: str, timeout: int = 25) -> Any:
    gh_bin = shutil.which("gh")
    if gh_bin:
        p = subprocess.run([gh_bin, "api", endpoint], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if p.returncode == 0 and p.stdout.strip():
            return json.loads(p.stdout)
    url = endpoint if endpoint.startswith("https://") else f"https://api.github.com/{endpoint.lstrip('/')}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "Model2Metal-SOTA-Radar/2.0"}
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_get_json(url: str, timeout: int = 25) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Model2Metal-SOTA-Radar/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Model2Metal-SOTA-Radar/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(131072).decode("utf-8", errors="ignore")


def _format_tier_label(chip_family: str, ram_gb: int) -> str:
    pretty_chip = " ".join(
        p.upper() if re.fullmatch(r"m\d+", p) else p.capitalize()
        for p in chip_family.split("-")
    )
    return f"{pretty_chip} {ram_gb}GB" if pretty_chip else f"{ram_gb}GB"


def build_local_baselines(repo_root: Path) -> tuple[dict[str, dict[str, Any]], set[str]]:
    records = load_registry(repo_root)
    baselines: dict[str, dict[str, Any]] = {}
    known_repos: set[str] = set()
    for rec in records:
        sr = str(rec.meta.get("source_repo", "")).strip().lower()
        if sr:
            known_repos.add(sr)
        for p in rec.profiles:
            raw_p = json.dumps(p, ensure_ascii=False)
            for m_repo in re.findall(
                r"\b(?:mlx-community|unsloth|jundot|z-lab|incoai|radixark|modal-labs)/[A-Za-z0-9._-]+",
                raw_p,
                flags=re.I,
            ):
                known_repos.add(m_repo.lower())
        is_llm = rec.category in ("llm", "vlm")
        best_tg = 0.0
        best_gen = 999999.0
        tier_bests: dict[tuple[str, int], float] = {}
        for p in rec.profiles:
            hp = extract_headline_perf(rec.category, p)
            val = hp.get("value")
            fam = normalize_chip_family(str(p.get("chip", "")))
            ram = int(p.get("ram_gb") or 0)
            tier_key = (fam, ram) if fam and ram else None
            if is_llm:
                tg = float(val) if val is not None else 0.0
                if tg > best_tg:
                    best_tg = tg
                if tier_key and tg > 0.0 and tg > tier_bests.get(tier_key, 0.0):
                    tier_bests[tier_key] = tg
            else:
                gs = float(val) if val is not None else 999999.0
                if gs < best_gen:
                    best_gen = gs
                if tier_key and 0.0 < gs < tier_bests.get(tier_key, 999999.0):
                    tier_bests[tier_key] = gs
        baselines[rec.slug] = {
            "slug": rec.slug,
            "name": rec.name,
            "category": rec.category,
            "best_tg_tok_s": best_tg if is_llm else None,
            "best_gen_s": best_gen if not is_llm else None,
            "tier_bests": tier_bests,
        }
    return baselines, known_repos


def match_model_family(text: str) -> str | None:
    for slug, pat in HF_FAMILY_PATTERNS:
        if pat.search(text):
            return slug
    return None


# Short ambiguous keywords that MUST match on non-alphanumeric token boundaries
# so "ple" does not match "/v1/completions" and "ane" does not match "decode lane".
WORD_BOUNDARY_KEYWORDS: frozenset[str] = frozenset({
    "ple", "ane", "kv", "fa", "cli", "dit", "h3", "m4", "m5", "m6", "mpp", "mfa",
    "vae", "moe", "mtp", "gdn", "nax", "mla", "kda", "qsa", "qmm", "ltx", "wan",
    "glm", "fp4", "fp8", "bf16", "i8x", "q8p", "q6p", "q4p", "sdpa", "lora",
    "fuse", "q4a8", "q8a8", "w8a8", "iq1", "iq2",
})


def _keyword_matches(text_lower: str, kw: str) -> bool:
    kw_low = kw.lower()
    if kw_low in WORD_BOUNDARY_KEYWORDS:
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(kw_low)}(?![a-z0-9])", text_lower))
    if kw_low == "fast":
        return bool(re.search(r"(?<![a-z0-9])fast", text_lower))
    return kw_low in text_lower


def is_high_signal_commit(message: str, keywords: tuple[str, ...]) -> list[str]:
    """Return matched Apple Silicon performance keywords, or [] if commit is infra/CUDA noise."""
    low = message.lower()
    if any(noise in low for noise in COMMIT_NOISE_SUBSTRINGS):
        return []
    return [kw for kw in keywords if _keyword_matches(low, kw)]


def is_apple_silicon_hf_candidate(model_id: str, downloads: int = 0, likes: int = 0) -> bool:
    """Reject CUDA-only formats, hobbyist uncensored re-uploads, and 0-traction non-trusted repos."""
    low = model_id.lower()
    if any(bad in low for bad in HF_NON_MAC_SUBSTRINGS):
        return False
    if any(bad in low for bad in HF_FINETUNE_NOISE_SUBSTRINGS):
        return False
    author = low.split("/", 1)[0] if "/" in low else ""
    if author in HF_TRUSTED_AUTHORS:
        # Exclude plain NVIDIA FP8/NVFP4 from unsloth unless paired with MLX or GGUF
        if author == "unsloth" and ("nvfp4" in low or low.endswith("-fp8")) and "gguf" not in low and "mlx" not in low:
            return False
        # Exclude plain NVIDIA NVFP4/train-state dumps from RadixArk / incoai unless Apple Silicon DFlash/MLX/GGUF/MTP
        if author in ("radixark", "incoai") and not any(k in low for k in ("dflash", "mlx", "gguf", "mtp", "splash")):
            return False
        return True
    # Non-core community authors: must be an Apple Silicon format AND have proven community adoption
    is_mac_fmt = any(k in low for k in ("mlx", "gguf", "oq", "optiq", "dflash"))
    return is_mac_fmt and (downloads >= 250 or likes >= 5)


def hf_topic_bucket(slug: str, model_id: str, quant_tags: list[str]) -> str:
    """Group sibling bit-width uploads (e.g. oQ3e/oQ4e/oQ5e/oQ8e of same model) into one topic."""
    author = model_id.split("/", 1)[0].lower() if "/" in model_id else "hf"
    tags_set = {t.lower() for t in quant_tags}
    if any(t.startswith("oq") or t == "optiq" for t in tags_set):
        qfam = "oq-mtp" if "mtp" in tags_set else "oq"
    elif any("dflash" in t for t in tags_set):
        qfam = "dflash"
    elif any("iq" in t or "q2" in t or "q3" in t for t in tags_set) or "gguf" in model_id.lower():
        qfam = "gguf"
    else:
        qfam = "mlx-quant"
    return f"hf_topic:{slug}:{author}:{qfam}"


def scan_upstream_engines(
    state: dict[str, Any],
    include_recent_known: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    """Scan all tracked core engines for new releases and high-signal Apple Silicon Metal/kernel commits."""
    findings: list[dict[str, Any]] = []
    latest_releases: dict[str, str] = {}
    latest_commits: list[str] = []
    seen_rel = state.get("seen_releases", {})
    seen_shas = set(state.get("seen_commits", []))
    pushed_ids = set(state.get("pushed_signal_ids", []))

    for eng in ENGINE_WATCHLIST:
        repo = eng["repo"]
        tag = ""
        rel: dict[str, Any] = {}
        try:
            rel = gh_api_json(f"repos/{repo}/releases/latest")
            tag = str(rel.get("tag_name") or "")
        except Exception:
            pass
        if not tag:
            try:
                tags = gh_api_json(f"repos/{repo}/tags?per_page=1")
                if isinstance(tags, list) and tags:
                    tag = str(tags[0].get("name") or "")
            except Exception:
                pass
        if tag:
            latest_releases[repo] = tag
            sig_id = f"release:{repo}@{tag}"
            is_unseen_rel = bool(seen_rel.get(repo) and seen_rel.get(repo) != tag and sig_id not in pushed_ids)
            if is_unseen_rel or include_recent_known:
                findings.append({
                    "signal_id": sig_id,
                    "type": "engine_release",
                    "repo": repo,
                    "label": eng["label"],
                    "tag": tag,
                    "prev_tag": seen_rel.get(repo) or "",
                    "title": str(rel.get("name") or tag),
                    "url": str(rel.get("html_url") or f"https://github.com/{repo}/releases/tag/{tag}"),
                    "date": str(rel.get("published_at") or ""),
                    "summary": str(rel.get("body") or "")[:480].replace("\r", " ").strip(),
                    "is_new": is_unseen_rel,
                })

        try:
            q = f"?per_page=8&path={urllib.parse.quote(eng['commit_path'])}" if eng["commit_path"] else "?per_page=10"
            commits = gh_api_json(f"repos/{repo}/commits{q}")
            if isinstance(commits, list):
                for c in commits:
                    sha = str(c.get("sha") or "")[:12]
                    if not sha:
                        continue
                    commit_key = f"{repo}@{sha}"
                    sig_id = f"commit:{commit_key}"
                    latest_commits.append(commit_key)
                    msg_first = str(((c.get("commit") or {}).get("message") or "")).splitlines()[0][:180]
                    matched_kw = is_high_signal_commit(msg_first, eng["keywords"])
                    if not matched_kw:
                        continue
                    is_unseen = (commit_key not in seen_shas) and (sig_id not in pushed_ids)
                    if is_unseen or include_recent_known:
                        findings.append({
                            "signal_id": sig_id,
                            "type": "engine_commit",
                            "repo": repo,
                            "label": eng["label"],
                            "sha": sha,
                            "message": msg_first,
                            "keywords": matched_kw[:5],
                            "url": str(c.get("html_url") or f"https://github.com/{repo}/commit/{sha}"),
                            "date": str((((c.get("commit") or {}).get("committer") or {}).get("date")) or ""),
                            "is_new": is_unseen,
                        })
        except Exception:
            pass

    findings.sort(key=lambda x: str(x.get("date") or ""), reverse=True)
    return findings, latest_releases, latest_commits


def scan_huggingface_weights(
    state: dict[str, Any],
    known_repos: set[str],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Scan trusted Apple Silicon quantizers on HF, collapsing multi-bit sibling uploads by topic."""
    raw_findings: list[dict[str, Any]] = []
    discovered_ids: list[str] = []
    seen_hf = {x.lower() for x in state.get("seen_hf_repos", [])}
    seen_topics = set(state.get("notified_topics", []))
    pushed_ids = set(state.get("pushed_signal_ids", []))
    seen_this_run: set[str] = set()

    queries = [f"author={a}&limit=50" for a in ("mlx-community", "unsloth", "jundot", "z-lab", "incoai", "RadixArk")]

    for q in queries:
        url = f"https://huggingface.co/api/models?{q}&sort=lastModified&direction=-1"
        try:
            items = http_get_json(url)
        except Exception:
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            model_id = str(item.get("id") or item.get("modelId") or "").strip()
            low_id = model_id.lower()
            if not model_id or low_id in seen_this_run:
                continue
            seen_this_run.add(low_id)
            discovered_ids.append(low_id)

            downloads = int(item.get("downloads") or 0)
            likes = int(item.get("likes") or 0)
            if not is_apple_silicon_hf_candidate(model_id, downloads=downloads, likes=likes):
                continue

            slug = match_model_family(model_id)
            qm = HF_HIGH_VALUE_QUANT_RE.findall(model_id)
            if not slug or not qm:
                continue
            if low_id in known_repos or low_id in seen_hf:
                continue

            qtags = sorted({t.lower() for t in qm})
            topic = hf_topic_bucket(slug, model_id, qtags)
            if topic in seen_topics or f"hf:{topic}" in pushed_ids:
                continue

            raw_findings.append({
                "signal_id": f"hf:{topic}",
                "topic": topic,
                "type": "hf_new_weights",
                "model_id": model_id,
                "matched_slug": slug,
                "quant_tags": qtags,
                "downloads": downloads,
                "likes": likes,
                "last_modified": str(item.get("lastModified") or ""),
                "url": f"https://huggingface.co/{model_id}",
            })

    # Collapse sibling bit-widths sharing the exact same `topic` into 1 representative entry
    grouped: dict[str, dict[str, Any]] = {}
    new_topics: list[str] = []
    for f in sorted(raw_findings, key=lambda x: (x["likes"], x["downloads"], x["last_modified"]), reverse=True):
        tp = f["topic"]
        if tp not in grouped:
            f["sibling_count"] = 1
            f["siblings"] = [f["model_id"]]
            grouped[tp] = f
            new_topics.append(tp)
        else:
            grouped[tp]["sibling_count"] += 1
            grouped[tp]["siblings"].append(f["model_id"])
            grouped[tp]["quant_tags"] = sorted(set(grouped[tp]["quant_tags"]) | set(f["quant_tags"]))

    deduped = sorted(grouped.values(), key=lambda x: str(x.get("last_modified") or ""), reverse=True)
    return deduped, discovered_ids, new_topics


M5U_CONTEXT_RE = re.compile(r"\bm5\s*ultra\b", re.I)
HARDWARE_CONTEXT_PATTERNS: list[tuple[tuple[str, int], re.Pattern[str]]] = [
    (("m5-ultra", 256), re.compile(r"\bm5\s*ultra\b", re.I)),
    (("m4-pro", 24), re.compile(r"\bm4\s*pro\b[^.\n]{0,36}\b24\s*g(?:b)?\b|\b24\s*g(?:b)?\b[^.\n]{0,36}\bm4\s*pro\b", re.I)),
    (("m4", 24), re.compile(r"\bm4\b(?!\s*(?:pro|max|ultra))[^.\n]{0,36}\b24\s*g(?:b)?\b|\b24\s*g(?:b)?\b[^.\n]{0,36}\bm4\b(?!\s*(?:pro|max|ultra))", re.I)),
    (("m4", 16), re.compile(r"\bm4\b(?!\s*(?:pro|max|ultra))[^.\n]{0,36}\b16\s*g(?:b)?\b|\b16\s*g(?:b)?\b[^.\n]{0,36}\bm4\b(?!\s*(?:pro|max|ultra))", re.I)),
    (("m6", 32), re.compile(r"\bm6\b(?!\s*(?:pro|max|ultra))[^.\n]{0,36}\b32\s*g(?:b)?\b|\b32\s*g(?:b)?\b[^.\n]{0,36}\bm6\b(?!\s*(?:pro|max|ultra))", re.I)),
    (("m4-pro", 48), re.compile(r"\bm4\s*pro\b[^.\n]{0,36}\b48\s*g(?:b)?\b|\b48\s*g(?:b)?\b[^.\n]{0,36}\bm4\s*pro\b", re.I)),
    (("m4-max", 128), re.compile(r"\bm4\s*max\b[^.\n]{0,36}\b128\s*g(?:b)?\b|\b128\s*g(?:b)?\b[^.\n]{0,36}\bm4\s*max\b", re.I)),
    (("m5-max", 128), re.compile(r"\bm5\s*max\b[^.\n]{0,36}\b128\s*g(?:b)?\b|\b128\s*g(?:b)?\b[^.\n]{0,36}\bm5\s*max\b", re.I)),
]
TOK_S_CLAIM_RE = re.compile(r"\b(\d{2,4}(?:\.\d+)?)\s*(?:tok/s|tokens/s|t/s)\b", re.I)
GEN_S_CLAIM_RE = re.compile(r"\b(\d{1,3}\.\d{1,2})\s*(?:s|sec|seconds)\b", re.I)


def _detect_hardware_tier_in_text(text: str) -> tuple[str, int] | None:
    """Return the most specific Apple Silicon (chip_family, ram_gb) context mentioned in text."""
    for tier_key, pat in HARDWARE_CONTEXT_PATTERNS:
        if pat.search(text):
            return tier_key
    return None


def evaluate_speed_claims_in_text(
    text: str,
    source_url: str,
    source_title: str,
    baselines: dict[str, dict[str, Any]],
    default_slug: str | None = None,
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    doc_tier = _detect_hardware_tier_in_text(text)
    if doc_tier is None:
        return alerts

    for line in text.splitlines():
        if len(line) > 500:
            continue
        slug = match_model_family(line) or default_slug
        if not slug or slug not in baselines:
            continue
        base = baselines[slug]
        line_tier = _detect_hardware_tier_in_text(line) or doc_tier
        tier_bests = base.get("tier_bests") or {}
        if line_tier in tier_bests:
            our_metric = float(tier_bests[line_tier])
            tier_label = _format_tier_label(*line_tier)
        elif line_tier == ("m5-ultra", 256):
            # Fallback to global top baseline for M5 Ultra backward compatibility
            our_metric = float(base["best_tg_tok_s"] or 0.0) if base["category"] in ("llm", "vlm") else float(base["best_gen_s"] or 0.0)
            tier_label = "M5 Ultra 256GB"
        else:
            # Never compare an unverified hardware tier against a different tier's baseline
            continue
        if our_metric <= 0.0:
            continue

        low_line = line.lower()
        if base["category"] in ("llm", "vlm"):
            if any(w in low_line for w in ("prefill", "pp@", "pp ", "prompt eval", "pp4096", "pp1024", "batch", "c=4", "c4")):
                continue
            for m in TOK_S_CLAIM_RE.finditer(line):
                val = float(m.group(1))
                if our_metric * 1.03 <= val <= 1200.0:
                    alerts.append({
                        "type": "sota_speed_beat",
                        "slug": slug,
                        "model_name": base["name"],
                        "hardware_tier": tier_label,
                        "metric": "decode_tok_s",
                        "claimed_val": val,
                        "our_val": our_metric,
                        "delta_pct": round(((val - our_metric) / our_metric) * 100.0, 1),
                        "source_title": source_title[:140],
                        "source_url": source_url,
                        "excerpt": line.strip()[:200],
                    })
        elif base["category"] in ("image", "video"):
            if any(w in low_line for w in ("load", "compile", "per step", "s/step")):
                continue
            for m in GEN_S_CLAIM_RE.finditer(line):
                val = float(m.group(1))
                if 0.4 <= val <= our_metric * 0.95:
                    alerts.append({
                        "type": "sota_speed_beat",
                        "slug": slug,
                        "model_name": base["name"],
                        "hardware_tier": tier_label,
                        "metric": "gen_s",
                        "claimed_val": val,
                        "our_val": our_metric,
                        "delta_pct": round(((our_metric - val) / our_metric) * 100.0, 1),
                        "source_title": source_title[:140],
                        "source_url": source_url,
                        "excerpt": line.strip()[:200],
                    })
    return alerts


def scan_external_benchmarks(
    state: dict[str, Any],
    baselines: dict[str, dict[str, Any]],
    hf_findings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    alerts: list[dict[str, Any]] = []
    seen_keys = set(state.get("seen_speed_alerts", []))
    pushed_ids = set(state.get("pushed_signal_ids", []))
    new_keys: list[str] = []

    search_queries = [
        '"M5 Ultra" ("tok/s" OR "t/s" OR "mflux")',
        '("Splash" OR "Draw Things") ("M4 Pro" OR "M4") ("tok/s" OR "t/s" OR "i8x")',
    ]
    seen_issue_urls: set[str] = set()
    for raw_q in search_queries:
        try:
            q = urllib.parse.quote(raw_q)
            search_res = gh_api_json(f"search/issues?q={q}&sort=updated&order=desc&per_page=12")
            for item in (search_res.get("items") or []):
                repo_url = str(item.get("repository_url") or "")
                if GITHUB_REPO.lower() in repo_url.lower():
                    continue
                url = str(item.get("html_url") or "")
                if not url or url in seen_issue_urls:
                    continue
                seen_issue_urls.add(url)
                body = f"{item.get('title') or ''}\n{item.get('body') or ''}"
                title = str(item.get("title") or url)
                for al in evaluate_speed_claims_in_text(body, url, title, baselines):
                    key = f"{al['slug']}:{al.get('hardware_tier', '')}:{al['claimed_val']}:{url}"
                    sig_id = f"speed:{key}"
                    new_keys.append(key)
                    if key not in seen_keys and sig_id not in pushed_ids:
                        al["signal_id"] = sig_id
                        alerts.append(al)
        except Exception:
            pass

    for hf in hf_findings[:8]:
        mid = hf["model_id"]
        try:
            card = http_get_text(f"https://huggingface.co/{mid}/raw/main/README.md")
        except Exception:
            continue
        for al in evaluate_speed_claims_in_text(card, hf["url"], f"HF Card: {mid}", baselines, default_slug=hf["matched_slug"]):
            key = f"{al['slug']}:{al.get('hardware_tier', '')}:{al['claimed_val']}:{hf['url']}"
            sig_id = f"speed:{key}"
            new_keys.append(key)
            if key not in seen_keys and sig_id not in pushed_ids:
                al["signal_id"] = sig_id
                alerts.append(al)

    return alerts, new_keys


def _parse_semver_tuple(ver_str: str) -> tuple[int, int, int, int, int]:
    """Parse semver with pre-release awareness so v0.8.5 < v0.8.6rc1 < v0.8.6 < v0.8.7."""
    m = re.search(r"v?\.?(\d+)\.(\d+)(?:\.(\d+))?(?:[-._]?(rc|a|b|alpha|beta|dev)(\d*))?", ver_str or "", re.I)
    if not m:
        return (0, 0, 0, 0, 0)
    major = int(m.group(1))
    minor = int(m.group(2))
    patch = int(m.group(3) or 0)
    pre_tag = (m.group(4) or "").lower()
    if not pre_tag:
        return (major, minor, patch, 1, 0)
    pre_rank = {"dev": 1, "a": 2, "alpha": 2, "b": 3, "beta": 3, "rc": 4}.get(pre_tag, 0)
    pre_num = int(m.group(5) or 0)
    return (major, minor, patch, 0, pre_rank * 1000 + pre_num)


def _parse_drawthings_calver(ver_str: str) -> tuple[int, int, int, int]:
    """Normalize Draw Things versions to comparable (YYYY, MM, DD, patch).

    Supports both GitHub release CalVer (`v26.1128.0` -> `(2026, 11, 28, 0)`) and
    Homebrew CLI CalVer (`Draw Things CLI v1.20260430` -> `(2026, 4, 30, 0)`).
    """
    s = ver_str or ""
    m_cli = re.search(r"\b(?:v)?\d+\.(20\d{2})(\d{2})(\d{2})(?:\.(\d+))?\b", s, re.I)
    if m_cli:
        return (int(m_cli.group(1)), int(m_cli.group(2)), int(m_cli.group(3)), int(m_cli.group(4) or 0))
    m_rel = re.search(r"\bv?(2\d)\.(\d{2})(\d{2})(?:\.(\d+))?\b", s, re.I)
    if m_rel:
        return (2000 + int(m_rel.group(1)), int(m_rel.group(2)), int(m_rel.group(3)), int(m_rel.group(4) or 0))
    return (0, 0, 0, 0)


def _signal_text(sig: dict[str, Any]) -> str:
    return " ".join(
        str(sig.get(k) or "")
        for k in ("message", "title", "summary", "tag")
    ).lower()


def _signal_ref(sig: dict[str, Any]) -> str:
    if sig.get("type") == "engine_release":
        return str(sig.get("tag") or "release")
    return str(sig.get("sha") or sig.get("tag") or "unknown")[:7]


def _extract_profile_engine_versions(
    category: str,
    meta: dict[str, Any],
    profiles: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Summarize verified Splash, Draw Things, and oMLX versions & hardware tiers across all profiles."""
    splash_tiers: list[str] = []
    splash_max_ver: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
    splash_max_str = ""
    splash_min_rf = 100.0
    dt_tiers: list[str] = []
    dt_max_ver: tuple[int, int, int, int] = (0, 0, 0, 0)
    dt_max_str = ""
    dt_min_rf = 100.0
    omlx_tiers: list[str] = []
    omlx_max_ver: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
    omlx_max_str = ""

    for p in profiles:
        eng = str(p.get("engine") or "")
        low = eng.lower()
        fam = normalize_chip_family(str(p.get("chip") or ""))
        ram = int(p.get("ram_gb") or 0)
        tier = _format_tier_label(fam, ram) if fam and ram else str(p.get("chip") or "")
        rf = compute_profile_roofline(category, meta, p)
        rf_pct = float(rf.get("primary_pct") or 0.0)

        if "splash" in low:
            if tier and tier not in splash_tiers:
                splash_tiers.append(tier)
            if 0.0 < rf_pct < splash_min_rf:
                splash_min_rf = rf_pct
            ver_part = eng.split("(")[0]
            sv = _parse_semver_tuple(ver_part)
            if sv > splash_max_ver:
                splash_max_ver = sv
                m_v = re.search(r"v?\d+\.\d+(?:\.\d+)?(?:rc\d+)?", ver_part, re.I)
                splash_max_str = m_v.group(0) if m_v else ver_part.strip()

        if "draw things" in low or "draw-things" in low:
            if tier and tier not in dt_tiers:
                dt_tiers.append(tier)
            if 0.0 < rf_pct < dt_min_rf:
                dt_min_rf = rf_pct
            ver_part = eng.split("(")[0]
            cv = _parse_drawthings_calver(ver_part)
            if cv > dt_max_ver:
                dt_max_ver = cv
                m_v = re.search(r"v?\d+\.\d+(?:\.\d+)?", ver_part, re.I)
                dt_max_str = m_v.group(0) if m_v else ver_part.strip()

        if "omlx" in low:
            if tier and tier not in omlx_tiers:
                omlx_tiers.append(tier)
            ver_part = eng.split("(")[0]
            ov = _parse_semver_tuple(ver_part)
            if ov > omlx_max_ver:
                omlx_max_ver = ov
                m_v = re.search(r"v?\d+\.\d+(?:\.\d+)?(?:rc\d+)?", ver_part, re.I)
                omlx_max_str = m_v.group(0) if m_v else ver_part.strip()

    return {
        "splash": {
            "count": len(splash_tiers),
            "tiers": splash_tiers,
            "max_ver": splash_max_ver,
            "max_ver_str": splash_max_str,
            "min_rf_pct": splash_min_rf if splash_tiers else 100.0,
        },
        "draw_things": {
            "count": len(dt_tiers),
            "tiers": dt_tiers,
            "max_ver": dt_max_ver,
            "max_ver_str": dt_max_str,
            "min_rf_pct": dt_min_rf if dt_tiers else 100.0,
        },
        "omlx": {
            "count": len(omlx_tiers),
            "tiers": omlx_tiers,
            "max_ver": omlx_max_ver,
            "max_ver_str": omlx_max_str,
        },
    }


def evaluate_architecture_retests(
    records: list[ModelRecord],
    engine_signals: list[dict[str, Any]],
    hf_signals: list[dict[str, Any]],
    speed_alerts: list[dict[str, Any]],
    latest_releases: dict[str, str],
    state: dict[str, Any],
    force_audit: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Cross-reference upstream engine/kernel/architecture shifts against all tracked models & Roofline gates.

    Returns:
      {
        "must_retest": [...],       # P0: Kernel Bottleneck (<60%) + matching upstream kernel/engine upgrade
        "recommended_retest": [...],# P1: Near-Roofline / secondary profile unlocked by new kernel/quant
        "new_arch_onboard": [...],  # New upstream model architecture ready for first Pomavia Lab benchmark
        "skip_roofline": [...],     # Models already at Silicon Roofline (>=75%) or unaffected
      }
    """
    pushed_retest_keys = set(state.get("pushed_retest_keys", []))
    omlx_latest = latest_releases.get("jundot/omlx", "")
    omlx_latest_ver = _parse_semver_tuple(omlx_latest)
    splash_latest = latest_releases.get("incoai/splash", "")
    splash_latest_ver = _parse_semver_tuple(splash_latest)
    dt_latest = latest_releases.get("drawthingsai/draw-things-community", "")
    dt_latest_ver = _parse_drawthings_calver(dt_latest)

    # Index upstream release & commit signals by architectural capability
    has_gdn_nax = [
        e for e in engine_signals
        if e.get("repo") in ("ml-explore/mlx", "ml-explore/mlx-lm", "jundot/omlx")
        and any(k in _signal_text(e) for k in ("gated_delta", "nax", "q4a8", "q8a8"))
    ]
    has_omlx_dflash = [
        e for e in engine_signals
        if e.get("repo") in ("jundot/omlx", "ml-explore/mlx-lm")
        and "dflash" in _signal_text(e)
    ]
    has_llama_fa_kv = [
        e for e in engine_signals
        if e.get("repo") == "ggml-org/llama.cpp"
        and any(k in _signal_text(e) for k in ("kv_rows", "fa ", "flash"))
    ]
    has_llama_fp8 = [
        e for e in engine_signals
        if e.get("repo") == "ggml-org/llama.cpp"
        and any(k in _signal_text(e) for k in ("f8_e4m3", "fp8"))
    ]
    has_qwen4_arch = [
        e for e in engine_signals
        if "qwen4" in _signal_text(e) or "qsa" in _signal_text(e)
    ]
    splash_signals = [e for e in engine_signals if e.get("repo") == "incoai/splash"]
    splash_releases = [e for e in splash_signals if e.get("type") == "engine_release"]
    splash_commits = [e for e in splash_signals if e.get("type") != "engine_release"]
    splash_rel_date = max((str(e.get("date") or "") for e in splash_releases), default="")
    dt_signals = [e for e in engine_signals if e.get("repo") == "drawthingsai/draw-things-community"]
    dt_releases = [e for e in dt_signals if e.get("type") == "engine_release"]
    dt_commits = [e for e in dt_signals if e.get("type") != "engine_release"]
    dt_rel_date = max((str(e.get("date") or "") for e in dt_releases), default="")

    hf_by_slug: dict[str, list[dict[str, Any]]] = {}
    for w in hf_signals:
        hf_by_slug.setdefault(w["matched_slug"], []).append(w)

    speed_by_slug: dict[str, list[dict[str, Any]]] = {}
    for s in speed_alerts:
        speed_by_slug.setdefault(s["slug"], []).append(s)

    must_retest: list[dict[str, Any]] = []
    recommended_retest: list[dict[str, Any]] = []
    new_arch_onboard: list[dict[str, Any]] = []
    skip_roofline: list[dict[str, Any]] = []

    for rec in records:
        slug = rec.slug
        arch_tags = MODEL_ARCH_TAGS.get(slug, set())
        rec_prof = next((p for p in rec.profiles if p.get("recommended")), rec.profiles[0])
        rf = compute_profile_roofline(rec.category, rec.meta, rec_prof)
        gate = rf["gate"]
        rf_pct = float(rf["primary_pct"])
        eng_str = str(rec_prof.get("engine", ""))
        eng_summary = _extract_profile_engine_versions(rec.category, rec.meta, rec.profiles)
        m = rec_prof.get("metrics", {})
        hp = extract_headline_perf(rec.category, rec_prof)
        pp_val = hp.get("pp_4k_tok_s") if hp.get("pp_4k_tok_s") is not None else hp.get("pp_fallback_val")
        cur_perf = (
            f"TG {hp.get('value')} / PP {pp_val} tok/s"
            if rec.category in ("llm", "vlm")
            else f"{hp.get('value')}s ({m.get('resolution', '')})"
        )

        reasons: list[str] = []
        trigger_tokens: list[str] = []
        affected_tiers: list[str] = []
        priority = "skip"

        def _add_tiers(tiers: list[str]) -> None:
            for t in tiers:
                if t and t not in affected_tiers:
                    affected_tiers.append(t)

        # 1) External speed beat always forces P0 re-test
        if slug in speed_by_slug:
            top_al = speed_by_slug[slug][0]
            ht = top_al.get("hardware_tier") or "M5 Ultra 256GB"
            reasons.append(f"外部公开跑分（{ht}）`{top_al['claimed_val']}` 高于当前纪录 `{top_al['our_val']}` (+{top_al['delta_pct']}%)")
            trigger_tokens.append(f"speed:{ht}:{top_al['claimed_val']}")
            _add_tiers([ht])
            priority = "P0"

        # 2) MLX Gated DeltaNet + M5 NAX kernel (`mlx#5074` + `oMLX` upgrade)
        if "gdn" in arch_tags and "nax" in arch_tags and has_gdn_nax:
            refs = ",".join(_signal_ref(c) for c in has_gdn_nax[:2])
            omlx_gap = ""
            if "omlx" in eng_str.lower():
                cur_v = _parse_semver_tuple(eng_str.split("(")[0])
                if omlx_latest_ver > cur_v:
                    omlx_gap = f" + oMLX `{eng_str.split()[1]}→{omlx_latest}`"
            reasons.append(f"MLX 新增 M5 NAX 融合算子 `gated_delta_fused_nax` (`{refs}`){omlx_gap}，直击 Gated DeltaNet 线性注意力路径")
            trigger_tokens.append(f"gdn_nax:{refs}:{omlx_latest}")
            _add_tiers(eng_summary["omlx"]["tiers"])
            priority = "P0" if gate == "kernel_bottleneck" else ("P0" if priority == "P0" else "P1")

        # 3) oMLX / mlx-lm DFlash speculative verification optimization
        omlx_verified_current = bool(
            eng_summary["omlx"]["count"] > 0
            and omlx_latest_ver > (0, 0, 0, 0, 0)
            and eng_summary["omlx"]["max_ver"] >= omlx_latest_ver
        )
        effective_omlx_dflash = [
            e for e in has_omlx_dflash
            if not (e.get("type") == "engine_release" and omlx_verified_current)
        ]
        if "dflash" in arch_tags and effective_omlx_dflash:
            refs = ",".join(_signal_ref(c) for c in effective_omlx_dflash[:2])
            reasons.append(f"oMLX 优化 DFlash 预草拟采样核验 (`{refs}`, `{omlx_latest}`)，可直接提升投机解码净吞吐")
            trigger_tokens.append(f"dflash:{refs}:{omlx_latest}")
            _add_tiers(eng_summary["omlx"]["tiers"])
            priority = "P0" if gate == "kernel_bottleneck" else ("P0" if priority == "P0" else "P1")

        # 4) llama.cpp Metal quantized KV FA buffer fix & native F8_E4M3
        if "llamacpp-fa" in arch_tags and has_llama_fa_kv:
            refs = ",".join(_signal_ref(c) for c in has_llama_fa_kv[:2])
            reasons.append(f"`llama.cpp` 修复量化 KV FlashAttention 行缓冲分配 (`{refs}`)，有望在紧平衡内存下解锁长上下文 `q8_0` KV 省显存提速")
            trigger_tokens.append(f"llama_fa_kv:{refs}")
            priority = "P0" if slug == "glm-5.3" else ("P0" if priority == "P0" else "P1")

        if "fp8-hybrid" in arch_tags and has_llama_fp8:
            refs = ",".join(_signal_ref(c) for c in has_llama_fp8[:2])
            reasons.append(f"`llama.cpp` 新增原生 Metal `F8_E4M3` 算子 (`{refs}`)，可为官方原版 FP8 权重补测原生 Metal 对照档（主档 `oQ2.5e` 已达 75.4% 屋脊线无需重测）")
            trigger_tokens.append(f"llama_fp8:{refs}")
            if priority == "skip":
                priority = "P1"

        # 5) Splash (`incoai/splash`) release upgrade, kernel commits & new-architecture unlock
        sp_info = eng_summary["splash"]
        sp_match_tokens = SPLASH_MODEL_MATCHERS.get(slug, ())
        matched_sp_releases = [
            e for e in splash_releases
            if sp_match_tokens and any(_keyword_matches(_signal_text(e), tok) for tok in sp_match_tokens)
        ]
        # Skip commits already shipped inside a Splash release we have already verified
        sp_verified_current = bool(sp_info["count"] > 0 and splash_latest_ver > (0, 0, 0, 0, 0) and sp_info["max_ver"] >= splash_latest_ver)
        effective_sp_commits = [
            e for e in splash_commits
            if not (sp_verified_current and splash_rel_date and e.get("date") and str(e.get("date")) <= splash_rel_date)
        ]
        matched_sp_commits = [
            e for e in effective_sp_commits
            if (sp_match_tokens and any(_keyword_matches(_signal_text(e), tok) for tok in sp_match_tokens))
            or ("splash" in arch_tags and any(_keyword_matches(_signal_text(e), tok) for tok in SPLASH_GENERIC_PERF_TOKENS))
        ]
        splash_has_new_rel = any(e.get("is_new", True) for e in splash_releases)
        splash_version_newer = bool(
            sp_info["count"] > 0
            and splash_latest_ver > sp_info["max_ver"]
            and (splash_has_new_rel or force_audit)
        )
        if "splash" in arch_tags and (splash_version_newer or matched_sp_commits):
            if splash_version_newer:
                tiers_txt = " / ".join(sp_info["tiers"])
                reasons.append(
                    f"Splash 发布新版本 `{sp_info['max_ver_str']} → {splash_latest}`（已验证档位：{tiers_txt}），建议按 ≥5% 门槛复测并核对 DFlash2/KV/状态格式收益"
                )
                trigger_tokens.append(f"splash_rel:{splash_latest}")
                _add_tiers(sp_info["tiers"])
                if sp_info["min_rf_pct"] < 60.0 or gate == "kernel_bottleneck" or matched_sp_releases:
                    priority = "P0"
                elif priority == "skip":
                    priority = "P1"
            elif matched_sp_commits:
                refs = ",".join(_signal_ref(c) for c in matched_sp_commits[:2])
                reasons.append(
                    f"Splash 上游命中核心 Metal/DFlash2/PLE 优化提交 (`{refs}`)，可评估 {(' / '.join(sp_info['tiers']) or '多档')} 真机提速空间"
                )
                trigger_tokens.append(f"splash_commit:{refs}")
                _add_tiers(sp_info["tiers"])
                if sp_info["min_rf_pct"] < 60.0 or gate == "kernel_bottleneck":
                    priority = "P0"
                elif priority == "skip":
                    priority = "P1"
        elif "splash-candidate" in arch_tags and (matched_sp_releases or matched_sp_commits):
            ev = matched_sp_releases or matched_sp_commits
            refs = ",".join(_signal_ref(c) for c in ev[:2])
            reasons.append(
                f"Splash (`incoai/splash`) 疑似新增 `{slug}` 架构支持或专属优化 (`{refs}`)，当前库内尚无 Splash 配置，建议纳入多引擎赛马首测"
            )
            trigger_tokens.append(f"splash_unlock:{refs}")
            priority = "P0"

        # 6) Draw Things (`drawthingsai/draw-things-community`) release upgrade & DiT/CLI impact
        dt_info = eng_summary["draw_things"]
        dt_match_tokens = DRAWTHINGS_MODEL_MATCHERS.get(slug, ())
        matched_dt_releases = [
            e for e in dt_releases
            if dt_match_tokens and any(_keyword_matches(_signal_text(e), tok) for tok in dt_match_tokens)
        ]
        dt_verified_current = bool(dt_info["count"] > 0 and dt_latest_ver > (0, 0, 0, 0) and dt_info["max_ver"] >= dt_latest_ver)
        effective_dt_commits = [
            e for e in dt_commits
            if not (dt_verified_current and dt_rel_date and e.get("date") and str(e.get("date")) <= dt_rel_date)
        ]
        matched_dt_commits = [
            e for e in effective_dt_commits
            if (dt_match_tokens and any(_keyword_matches(_signal_text(e), tok) for tok in dt_match_tokens))
            or ("draw-things" in arch_tags and dt_info["count"] > 0 and any(_keyword_matches(_signal_text(e), tok) for tok in DRAWTHINGS_GENERIC_PERF_TOKENS))
        ]
        dt_has_new_rel = any(e.get("is_new", True) for e in dt_releases)
        dt_version_newer = bool(
            dt_info["count"] > 0
            and dt_latest_ver > dt_info["max_ver"]
            and (dt_has_new_rel or force_audit)
        )
        if dt_info["count"] > 0 and (dt_version_newer or matched_dt_commits):
            if dt_version_newer:
                tiers_txt = " / ".join(dt_info["tiers"])
                reasons.append(
                    f"Draw Things 上游版本领先当前已测 CLI (`{dt_info['max_ver_str']} → {dt_latest}`，已验档位：{tiers_txt})，建议核对新版 `draw-things-cli` / `i8x` 算子提速"
                )
                trigger_tokens.append(f"drawthings_rel:{dt_latest}")
                _add_tiers(dt_info["tiers"])
                if dt_has_new_rel and (dt_info["min_rf_pct"] < 60.0 or matched_dt_releases):
                    priority = "P0"
                elif priority == "skip":
                    priority = "P1"
            elif matched_dt_commits:
                refs = ",".join(_signal_ref(c) for c in matched_dt_commits[:2])
                reasons.append(
                    f"Draw Things 上游命中 Metal/i8x/CLI 核心提交 (`{refs}`)，可评估 {(' / '.join(dt_info['tiers']))} 端到端出图提速"
                )
                trigger_tokens.append(f"drawthings_commit:{refs}")
                _add_tiers(dt_info["tiers"])
                if priority == "skip":
                    priority = "P1"
        elif ("draw-things" in arch_tags or "draw-things-candidate" in arch_tags) and dt_info["count"] == 0 and (matched_dt_releases or matched_dt_commits):
            ev = matched_dt_releases or matched_dt_commits
            refs = ",".join(_signal_ref(c) for c in ev[:2])
            reasons.append(
                f"Draw Things (`{refs}`) 已支持或更新 `{slug}`（当前库内尚无 Draw Things `i8x` 对照档），建议择机多引擎赛马核验"
            )
            trigger_tokens.append(f"drawthings_unlock:{refs}")
            if gate == "kernel_bottleneck":
                priority = "P0"
            elif priority == "skip":
                priority = "P1"

        # 7) Trusted new SOTA HF weights (OptiQ / oQ / UD-IQ / DFlash2) for non-Roofline-optimal models
        if slug in hf_by_slug and gate != "roofline_optimal":
            w = hf_by_slug[slug][0]
            reasons.append(f"上架新量化/草稿权重 `{w['model_id']}` ({','.join(w['quant_tags'])})")
            trigger_tokens.append(f"hf:{w['topic']}")
            if priority == "skip":
                priority = "P0" if gate == "kernel_bottleneck" else "P1"

        if priority in ("P0", "P1") and reasons:
            trig_hash = hashlib.sha1("|".join(sorted(trigger_tokens)).encode("utf-8")).hexdigest()[:10]
            retest_key = f"{slug}:{trig_hash}"
            if not force_audit and retest_key in pushed_retest_keys:
                continue
            item = {
                "retest_key": retest_key,
                "priority": priority,
                "slug": slug,
                "model_name": rec.name,
                "current_engine": eng_str,
                "current_perf": cur_perf,
                "roofline_gate": gate,
                "roofline_pct": rf_pct,
                "affected_tiers": affected_tiers,
                "reasons": reasons,
            }
            if priority == "P0":
                must_retest.append(item)
            else:
                recommended_retest.append(item)
        else:
            skip_roofline.append({
                "slug": slug,
                "model_name": rec.name,
                "roofline_gate": gate,
                "roofline_pct": rf_pct,
                "current_perf": cur_perf,
            })

    # 6) Detect brand-new upstream model architecture ready for onboarding (skip once onboarded)
    if not any(r.slug == "qwen4-35b-a3b" for r in records):
        existing_seen_hf = " ".join(state.get("seen_hf_repos", [])).lower()
        qwen4_ready = bool(has_qwen4_arch) or ("qwen4-35b-a3b" in hf_by_slug) or ("qwen4-35b-a3b (new)" in hf_by_slug) or (force_audit and "mlx-community/qwen4-35b-a3b-oq4e-mtp" in existing_seen_hf)
        if qwen4_ready:
            onboard_key = "onboard:qwen4-35b-a3b:qsa-ple-mtp"
            if force_audit or onboard_key not in pushed_retest_keys:
                new_arch_onboard.append({
                    "retest_key": onboard_key,
                    "slug": "qwen4-35b-a3b",
                    "model_name": "Qwen4-35B-A3B (qwen4_exp Sparse QSA + Streamed PLE + MTP)",
                    "reasons": [
                        "`mlx-lm#2112` (Sparse QSA + GQA) 与 `omlx#6069/#6001` (Splash 流式 PLE 表缓存 + ANE Prefill) 已合入，且 `mlx-community` 已发布全套 `oQ4e-mtp` / `oQ8e-mtp` 权重，具备上 Pomavia Lab 首测并与 `qwen3.6-35b-a3b` (305.3 tok/s) 同台对比条件"
                    ],
                })

    must_retest.sort(key=lambda x: x["roofline_pct"])
    recommended_retest.sort(key=lambda x: x["roofline_pct"])
    return {
        "must_retest": must_retest,
        "recommended_retest": recommended_retest,
        "new_arch_onboard": new_arch_onboard,
        "skip_roofline": skip_roofline,
    }


def compute_digest_fingerprint(
    speed_alerts: list[dict[str, Any]],
    hf_signals: list[dict[str, Any]],
    engine_signals: list[dict[str, Any]],
    retest_plan: dict[str, list[dict[str, Any]]],
) -> str:
    canonical = {
        "speed": sorted(a.get("signal_id", "") for a in speed_alerts),
        "hf": sorted(w.get("signal_id", "") for w in hf_signals),
        "eng": sorted(e.get("signal_id", "") for e in engine_signals if e.get("is_new", True)),
        "retest": sorted(
            r["retest_key"]
            for k in ("must_retest", "recommended_retest", "new_arch_onboard")
            for r in retest_plan.get(k, [])
        ),
    }
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def open_github_sota_issues(alerts: list[dict[str, Any]]) -> list[str]:
    gh_bin = shutil.which("gh")
    if not gh_bin or not alerts:
        return []
    created_urls: list[str] = []
    seen_slugs: set[str] = set()
    for al in alerts:
        slug = al["slug"]
        if slug in seen_slugs:
            continue
        seen_slugs.add(slug)
        title_prefix = f"[SOTA-Alert] {al['model_name']}"
        chk = subprocess.run(
            [gh_bin, "issue", "list", "--repo", GITHUB_REPO, "--state", "open", "--search", f'"{title_prefix}" in:title', "--json", "url"],
            capture_output=True, text=True, timeout=20,
        )
        if chk.returncode == 0 and chk.stdout.strip() not in ("", "[]"):
            continue
        unit = "tok/s" if al["metric"] == "decode_tok_s" else "s"
        title = f"{title_prefix}: External {al['claimed_val']} {unit} vs M2M {al['our_val']} {unit} (+{al['delta_pct']}%)"
        body = (
            f"### 🚨 Automated SOTA Speed Alert\n\n"
            f"- **Model (`slug`)**: `{slug}` ({al['model_name']})\n"
            f"- **Current Model2Metal Record**: `{al['our_val']} {unit}`\n"
            f"- **External Claimed Speed**: **`{al['claimed_val']} {unit}`** (`+{al['delta_pct']}%`)\n"
            f"- **Source**: [{al['source_title']}]({al['source_url']})\n"
            f"- **Excerpt**:\n  > {al['excerpt']}\n\n"
            f"#### Action Pipeline\n"
            f"- [ ] Reproduce on Pomavia Lab bare-metal Apple Silicon machine (`cold-cache`, `vm_stat`, `iostat`, 3/3 quality checks)\n"
            f"- [ ] Permanently record verified result & contributor in `models/*/{slug}/profiles/*.yaml`, `LEADERBOARD.md`, and `CONTRIBUTORS.md`\n"
        )
        cr = subprocess.run(
            [gh_bin, "issue", "create", "--repo", GITHUB_REPO, "--title", title, "--body", body],
            capture_output=True, text=True, timeout=25,
        )
        if cr.returncode == 0 and cr.stdout.strip():
            created_urls.append(cr.stdout.strip())
    return created_urls


def enrich_with_codex(report: dict[str, Any], timeout_s: int = 180) -> str:
    """Invoke local `codex exec` (read-only) to judge re-test necessity & execution order."""
    codex_bin = shutil.which("codex")
    if not codex_bin:
        return ""
    out_file = DEFAULT_SECRET_DIR / "codex_last_triage.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.unlink(missing_ok=True)

    compact_input = json.dumps({
        "retest_plan": {
            "must_retest": report["retest_plan"]["must_retest"],
            "recommended_retest": report["retest_plan"]["recommended_retest"],
            "new_arch_onboard": report["retest_plan"]["new_arch_onboard"],
            "skip_roofline_count": len(report["retest_plan"]["skip_roofline"]),
        },
        "speed_alerts": report["speed_alerts"][:5],
        "hf_new_weights": report["hf_new_weights"][:6],
        "engine_signals": report["engine_signals"][:8],
    }, ensure_ascii=False, indent=2)

    prompt = (
        "你是 Model2Metal 与 Pomavia Lab（Apple Silicon 裸金属真机实验室）的首席算子架构师。"
        f"请基于以下去重后的上游 8 大引擎（含 Splash / Draw Things / oMLX / MLX / llama.cpp / mflux / mlx-video）"
        f"新架构/新算子信号与本库 {report['tracked_models']} 款模型的屋脊线（Roofline η_BW / η_FLOPs）状态，"
        "用精炼中文（不超过 5 条要点，总字数 280 字以内）给出真机实验室排期结论：\n"
        "1) 明确指出哪些模型与硬件档位（M4 16GB/24GB、M4 Pro 24GB、M5 Ultra 256GB 等）值得上真机重测、预估收益来源及关键验证参数；\n"
        "2) 明确指出哪些类别已贴近物理屋脊线无需浪费机时重测。不要寒暄客套。\n\n"
        f"输入数据:\n{compact_input}"
    )
    cmd = [
        codex_bin, "exec",
        "-C", str(REPO_ROOT),
        "-s", "read-only",
        "-c", 'model_reasoning_effort="medium"',
        "--ephemeral",
        "-o", str(out_file),
        "-",
    ]
    try:
        subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        if out_file.is_file():
            return out_file.read_text(encoding="utf-8", errors="ignore").strip()[:1200]
    except Exception:
        pass
    return ""


def format_lark_markdown(report: dict[str, Any], codex_note: str = "", is_retest_audit: bool = False) -> tuple[str, str]:
    sp = report["speed_alerts"]
    hf = report["hf_new_weights"]
    eng = [e for e in report["engine_signals"] if e.get("is_new", True) or is_retest_audit]
    rp = report["retest_plan"]
    must = rp["must_retest"]
    rec = rp["recommended_retest"]
    onboard = rp["new_arch_onboard"]
    skipped = rp["skip_roofline"]
    issues = report.get("opened_issues", [])

    if sp:
        hdr = f"🚨 Model2Metal SOTA 超越预警：{len(sp)} 项外部跑分高于本库纪录"
    elif is_retest_audit or must or onboard:
        hdr = f"🔬 Pomavia Lab 真机重测评估：{len(must)} 款必测 · {len(rec)} 款选测 · {len(onboard)} 款新架构"
    else:
        hdr = f"📡 Model2Metal SOTA 增量战报（已去重）：+{len(hf)} 新权重组 · +{len(eng)} 核心算子"

    lines: list[str] = [
        f"**评估时间**：`{report['scanned_at']}`  |  **去重指纹**：`#{report['digest_hash'][:8]}`  |  **基线**：`{report['tracked_models']}` 模型 / `{report['tracked_profiles']}` 配置"
    ]

    if sp:
        lines.append("\n**🚨 外部跑分超越本库纪录（P0 立即复现）**")
        for a in sp[:5]:
            u = "tok/s" if a["metric"] == "decode_tok_s" else "s"
            ht = f" · `{a['hardware_tier']}`" if a.get("hardware_tier") else ""
            lines.append(f"- **{a['model_name']}**{ht}：外部 `{a['claimed_val']} {u}` vs 本库 `{a['our_val']} {u}` (**+{a['delta_pct']}%**) · [{a['source_title']}]({a['source_url']})")
    if issues:
        lines.append("- 已自动创建 GitHub Issue：" + " , ".join(f"[Issue]({u})" for u in issues))

    if must:
        lines.append("\n**🔴 建议立即重测模型（存在屋脊线余量 + 上游匹配新算子/引擎升级）**")
        for item in must:
            tiers = f" · 档位 `{' / '.join(item['affected_tiers'])}`" if item.get("affected_tiers") else ""
            lines.append(
                f"- **`{item['slug']}`**（当前 `{item['current_perf']}` · 屋脊线 `{item['roofline_pct']}%` `{item['roofline_gate']}` · `{item['current_engine']}`{tiers}）\n"
                f"  ↳ 触发原因：{'；'.join(item['reasons'])}"
            )

    if rec:
        lines.append("\n**🟡 建议择机补测（次优优先级 / 专项对照档）**")
        for item in rec:
            tiers = f" · 档位 `{' / '.join(item['affected_tiers'])}`" if item.get("affected_tiers") else ""
            lines.append(
                f"- **`{item['slug']}`**（当前 `{item['current_perf']}` · 屋脊线 `{item['roofline_pct']}%`{tiers}）：{'；'.join(item['reasons'])}"
            )

    if onboard:
        lines.append("\n**🟣 新架构模型立项首测（生态已就绪）**")
        for item in onboard:
            lines.append(f"- **`{item['model_name']}`**：{'；'.join(item['reasons'])}")

    if skipped and (is_retest_audit or must or rec):
        skip_names = "、".join(f"`{s['slug']}` ({s['roofline_pct']}%)" for s in skipped[:9])
        more = f" 等共 **{len(skipped)}** 款" if len(skipped) > 9 else f" 共 **{len(skipped)}** 款"
        lines.append(
            f"\n**⚪ 无需重测（已达硅片物理屋脊线 ≥75% 或上游无对应算子变更）**\n"
            f"- {skip_names}{more}模型暂无需消耗真机机时重跑。"
        )

    if hf:
        lines.append("\n**📦 新增可信 Apple Silicon 权重/草稿组（已过滤二创微调与非 Mac 格式）**")
        for w in hf[:5]:
            sib = f" *(合并同系列 {w['sibling_count']} 个量化档)*" if w.get("sibling_count", 1) > 1 else ""
            lines.append(f"- `{w['matched_slug']}` → [{w['model_id']}]({w['url']}) (`{', '.join(w['quant_tags'])}`){sib}")

    if eng and not is_retest_audit:
        lines.append(f"\n**⚙️ {len(ENGINE_WATCHLIST)} 大引擎新增核心 Metal / 投机解码 / DiT 更新**")
        for e in eng[:6]:
            if e["type"] == "engine_release":
                prev = f"（前版 `{e['prev_tag']}`）" if e.get("prev_tag") else ""
                lines.append(f"- **[{e['label']} {e['tag']}]**({e['url']}){prev}：{e['title']}")
            else:
                lines.append(f"- `{e['label']}` [{e['sha'][:8]}]({e['url']})：{e['message']}")

    if codex_note:
        lines.append(f"\n**🤖 Codex 算子架构师排期研判**\n{codex_note}")

    return hdr, "\n".join(lines)


def send_lark_webhook(webhook_url: str, title: str, md_body: str) -> dict[str, Any]:
    template_color = "red" if title.startswith("🚨") else ("wathet" if title.startswith("🔬") else "blue")
    payload = {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "template": template_color,
                "title": {"tag": "plain_text", "content": title},
            },
            "elements": [
                {"tag": "markdown", "content": md_body},
                {
                    "tag": "note",
                    "elements": [
                        {"tag": "plain_text", "content": "Model2Metal × Pomavia Lab · Deduplicated Codex SOTA Pipeline (https://model2metal.dev)"}
                    ],
                },
            ],
        },
    }
    req = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Model2Metal SOTA Radar — Deduplicated Upstream & Architecture Re-Test Judge.")
    ap.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="Path to secret env file containing M2M_LARK_WEBHOOK.")
    ap.add_argument("--state-file", type=Path, default=DEFAULT_STATE_FILE, help="Path to persistent deduplication state JSON.")
    ap.add_argument("--notify-lark", action="store_true", help="Push deduplicated actionable findings to M2M_LARK_WEBHOOK.")
    ap.add_argument("--retest-audit", action="store_true", help="Evaluate all tracked models against recent upstream architectures/kernels for re-test necessity.")
    ap.add_argument("--force-digest", action="store_true", help="Bypass digest hash check once (manual audit run).")
    ap.add_argument("--codex-enrich", action="store_true", help="Enrich actionable findings via non-interactive `codex exec`.")
    ap.add_argument("--open-github-issue", action="store_true", help="Open deduplicated `[SOTA-Alert]` GitHub issue when external speed beats M2M.")
    ap.add_argument("--dry-run", action="store_true", help="Do not update state file, open issues, or send webhooks.")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write full scan report JSON.")
    args = ap.parse_args(argv)

    load_env_file(args.env_file)
    repo_root = find_repo_root(REPO_ROOT)
    state = load_state(args.state_file)
    is_first_init = not bool(state.get("initialized"))

    baselines, known_repos = build_local_baselines(repo_root)
    records = load_registry(repo_root)

    eng_signals, latest_releases, latest_commits = scan_upstream_engines(
        state,
        include_recent_known=bool(args.retest_audit),
    )
    hf_signals, discovered_hf, new_topics = scan_huggingface_weights(state, known_repos)
    speed_alerts, discovered_alerts = scan_external_benchmarks(state, baselines, hf_signals)

    if is_first_init and not args.retest_audit:
        eng_report = eng_signals[:5]
        hf_report = hf_signals[:5]
    else:
        eng_report = eng_signals
        hf_report = hf_signals

    retest_plan = evaluate_architecture_retests(
        records=records,
        engine_signals=eng_report,
        hf_signals=hf_report,
        speed_alerts=speed_alerts,
        latest_releases=latest_releases,
        state=state,
        force_audit=bool(args.retest_audit),
    )

    new_eng_only = [e for e in eng_report if e.get("is_new", True)]
    digest_hash = compute_digest_fingerprint(speed_alerts, hf_report, new_eng_only, retest_plan)
    already_pushed_hash = digest_hash in set(state.get("pushed_digest_hashes", []))

    has_actionable = bool(
        speed_alerts
        or retest_plan["must_retest"]
        or retest_plan["recommended_retest"]
        or retest_plan["new_arch_onboard"]
        or hf_report
        or new_eng_only
    )
    should_push = (has_actionable and not already_pushed_hash) or bool(args.force_digest)

    report: dict[str, Any] = {
        "scanned_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z"),
        "digest_hash": digest_hash,
        "already_pushed_hash": already_pushed_hash,
        "tracked_models": len(records),
        "tracked_profiles": sum(len(r.profiles) for r in records),
        "latest_releases": latest_releases,
        "speed_alerts": speed_alerts,
        "hf_new_weights": hf_report,
        "engine_signals": eng_report,
        "retest_plan": retest_plan,
        "opened_issues": [],
    }

    if args.open_github_issue and not args.dry_run and speed_alerts:
        report["opened_issues"] = open_github_sota_issues(speed_alerts)

    codex_note = ""
    if args.codex_enrich and should_push:
        codex_note = enrich_with_codex(report)
        report["codex_triage"] = codex_note

    webhook = os.environ.get("M2M_LARK_WEBHOOK", "").strip()
    lark_sent = False
    if args.notify_lark and not args.dry_run and should_push:
        if not webhook:
            print("WARNING: --notify-lark requested, but M2M_LARK_WEBHOOK is not set.", file=sys.stderr)
        else:
            title, md_body = format_lark_markdown(
                report,
                codex_note=codex_note,
                is_retest_audit=bool(args.retest_audit),
            )
            lark_resp = send_lark_webhook(webhook, title, md_body)
            report["lark_response"] = lark_resp
            lark_sent = lark_resp.get("code") == 0 or lark_resp.get("StatusCode") == 0 or "ok" in str(lark_resp).lower()

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.dry_run:
        merged_rel = dict(state.get("seen_releases", {}))
        merged_rel.update(latest_releases)
        state["initialized"] = True
        state["seen_releases"] = merged_rel
        state["seen_commits"] = list(state.get("seen_commits", [])) + latest_commits
        state["seen_hf_repos"] = list(state.get("seen_hf_repos", [])) + discovered_hf
        state["seen_speed_alerts"] = list(state.get("seen_speed_alerts", [])) + discovered_alerts
        state["notified_topics"] = list(state.get("notified_topics", [])) + new_topics
        if lark_sent or not args.notify_lark:
            pushed_sigs = (
                [a.get("signal_id", "") for a in speed_alerts]
                + [w.get("signal_id", "") for w in hf_report]
                + [e.get("signal_id", "") for e in new_eng_only]
            )
            pushed_retests = [
                r["retest_key"]
                for k in ("must_retest", "recommended_retest", "new_arch_onboard")
                for r in retest_plan.get(k, [])
            ]
            state["pushed_signal_ids"] = list(state.get("pushed_signal_ids", [])) + [s for s in pushed_sigs if s]
            state["pushed_retest_keys"] = list(state.get("pushed_retest_keys", [])) + pushed_retests
            if has_actionable:
                state["pushed_digest_hashes"] = list(state.get("pushed_digest_hashes", [])) + [digest_hash]
        state["last_scan_at"] = report["scanned_at"]
        save_state(args.state_file, state)

    print(json.dumps({
        "scanned_at": report["scanned_at"],
        "digest_hash": digest_hash,
        "skipped_duplicate": already_pushed_hash and not args.force_digest,
        "speed_alerts": len(speed_alerts),
        "hf_new_weights": len(hf_report),
        "engine_signals_new": len(new_eng_only),
        "must_retest": [x["slug"] for x in retest_plan["must_retest"]],
        "recommended_retest": [x["slug"] for x in retest_plan["recommended_retest"]],
        "new_arch_onboard": [x["slug"] for x in retest_plan["new_arch_onboard"]],
        "lark_sent": lark_sent,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
