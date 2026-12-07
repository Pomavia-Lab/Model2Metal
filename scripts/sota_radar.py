#!/usr/bin/env python3
"""Model2Metal SOTA Radar — Deduplicated Upstream Engine, HF & Architecture Re-Test Judge.

Scans three external signal channels every N hours to ensure Model2Metal stays
at the physical frontier on Apple Silicon — with strict 4-layer deduplication
(zero repeat pushes, zero CUDA/hobbyist-repack spam) and automatic Pomavia Lab
architecture-aware model re-test evaluation:

1. 6 Core Inference Engines (releases + Apple Silicon Metal/speculative kernel commits):
   - ml-explore/mlx
   - ml-explore/mlx-lm
   - jundot/omlx
   - ggml-org/llama.cpp (ggml-metal & speculative paths)
   - filipstrand/mflux
   - blaizzy/mlx-video
2. Trusted Apple Silicon SOTA Quantization Repos (`mlx-community`, `unsloth`, etc.):
   - Filters out CUDA-only (`vllm`, `awq`, `gptq`, `exl2`, `trtllm`) and hobbyist
     uncensored/abliterated re-uploads; collapses multi-bit sibling uploads into
     one topic key so the group is never spammed.
3. Architecture & Roofline Re-Test Evaluator:
   - Cross-references upstream engine versions & new Metal/speculative kernels
     against all 17 tracked models' architectures (GDN+NAX, DFlash, MLA+Engram,
     Loop+MTP, llama.cpp FA/FP8, MLX/MPS DiT) and Hardware Roofline gates
     (`η_BW` / `η_FLOPs`) to decide WHICH exact models warrant a Pomavia Lab
     bare-metal re-test vs which are already at Silicon Roofline.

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

from model2metal.registry import ModelRecord, find_repo_root, load_registry
from model2metal.roofline import compute_profile_roofline

GITHUB_REPO = "Pomavia-Lab/Model2Metal"
DEFAULT_SECRET_DIR = Path.home() / ".m2m-secrets"
DEFAULT_ENV_FILE = DEFAULT_SECRET_DIR / "sota_radar.env"
DEFAULT_STATE_FILE = DEFAULT_SECRET_DIR / "sota_radar_state.json"

# 1. Six Core Upstream Apple Silicon AI Engines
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
        "repo": "ggml-org/llama.cpp",
        "label": "llama.cpp (ggml-metal)",
        "commit_path": "ggml/src/ggml-metal",
        "keywords": (
            "fa", "flash", "f8_e4m3", "fp8", "simdgroup", "iq2", "iq1",
            "kv_rows", "moe", "mul_mat_id", "mtp", "neural accelerator", "m5",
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
)

# 2. Trusted Apple Silicon HF Authors & Anti-Noise Filters
HF_TRUSTED_AUTHORS = (
    "mlx-community",
    "unsloth",
    "jundot",
    "z-lab",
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
    r"(oq\d+(?:\.\d+)?[a-z]*|optiq|mtp|dflash|nvfp4|mxfp4|ud-iq[12]|ud-q2|iq2_xxs|iq2_m|q4a8|q8a8|turbo|8bit|4bit)",
    re.I,
)

# 3. Model Architecture Metadata for Re-Test Impact Matching
MODEL_ARCH_TAGS: dict[str, set[str]] = {
    "deepseek-v4.1-flash": {"omlx", "mla", "engram", "moe", "mtp", "fp8-hybrid"},
    "gemma-4-26b-a4b": {"omlx", "dflash", "turboquant", "moe"},
    "glm-5.3": {"llamacpp", "llamacpp-fa", "moe", "mtp", "ud-iq2"},
    "glm-5.3-flash": {"omlx", "moe", "mtp", "turboquant"},
    "hy4-flash": {"omlx", "moe", "engram", "mtp", "oq"},
    "inkling-2-mini": {"omlx", "loop", "mtp", "oq"},
    "muse-spark-open-816b": {"llamacpp", "llamacpp-fa", "moe", "ud-iq2"},
    "qwen3.6-35b-a3b": {"omlx", "gdn", "nax", "q4a8", "dflash", "moe"},
    "qwen4-35b-a3b": {"omlx", "gdn", "nax", "q4a8", "dflash", "mtp", "moe", "oq"},
    "qwen3.8-27b": {"omlx", "gdn", "nax", "q4a8", "dense"},
    "qwen3.8-flash-next": {"omlx", "gdn", "nax", "q8a8", "moe", "mtp", "oq"},
    "flux2-klein-4b": {"mflux", "dit-flux"},
    "flux2-klein-9b": {"mflux", "mps-dit", "dit-flux"},
    "minimax-h3-image": {"mps-dit", "dit-h3"},
    "qwen-image-2.1": {"mflux", "dit-qwen"},
    "z-image-turbo": {"mflux", "dit-zimage"},
    "minimax-h3": {"mps-dit", "dit-h3-video"},
    "wan2.2-t2v-a14b": {"mps-dit", "mlx-video", "dit-wan"},
}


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
            for m_repo in re.findall(r"\b(?:mlx-community|unsloth|jundot|z-lab)/[A-Za-z0-9._-]+", raw_p):
                known_repos.add(m_repo.lower())
        is_llm = rec.category in ("llm", "vlm")
        best_tg = 0.0
        best_gen = 999999.0
        for p in rec.profiles:
            m = p.get("metrics", {})
            if is_llm:
                tg = float(m.get("tg_peak_tok_s") or m.get("tg_128_tok_s") or 0.0)
                if tg > best_tg:
                    best_tg = tg
            else:
                gs = float(m.get("gen_s") if "gen_s" in m else m.get("total_s", 999999.0))
                if gs < best_gen:
                    best_gen = gs
        baselines[rec.slug] = {
            "slug": rec.slug,
            "name": rec.name,
            "category": rec.category,
            "best_tg_tok_s": best_tg if is_llm else None,
            "best_gen_s": best_gen if not is_llm else None,
        }
    return baselines, known_repos


def match_model_family(text: str) -> str | None:
    for slug, pat in HF_FAMILY_PATTERNS:
        if pat.search(text):
            return slug
    return None


def is_high_signal_commit(message: str, keywords: tuple[str, ...]) -> list[str]:
    """Return matched Apple Silicon performance keywords, or [] if commit is infra/CUDA noise."""
    low = message.lower()
    if any(noise in low for noise in COMMIT_NOISE_SUBSTRINGS):
        return []
    return [kw for kw in keywords if kw in low]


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
    elif "dflash" in tags_set:
        qfam = "dflash"
    elif any("iq" in t or "q2" in t for t in tags_set) or "gguf" in model_id.lower():
        qfam = "gguf"
    else:
        qfam = "mlx-quant"
    return f"hf_topic:{slug}:{author}:{qfam}"


def scan_upstream_engines(
    state: dict[str, Any],
    include_recent_known: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    """Scan 6 core engines for new releases and high-signal Apple Silicon Metal/kernel commits."""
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
            if seen_rel.get(repo) and seen_rel.get(repo) != tag and sig_id not in pushed_ids:
                findings.append({
                    "signal_id": sig_id,
                    "type": "engine_release",
                    "repo": repo,
                    "label": eng["label"],
                    "tag": tag,
                    "prev_tag": seen_rel.get(repo),
                    "title": str(rel.get("name") or tag),
                    "url": str(rel.get("html_url") or f"https://github.com/{repo}/releases/tag/{tag}"),
                    "date": str(rel.get("published_at") or ""),
                    "summary": str(rel.get("body") or "")[:360].replace("\r", " ").strip(),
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

    queries = [f"author={a}&limit=50" for a in ("mlx-community", "unsloth", "jundot", "z-lab")]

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
TOK_S_CLAIM_RE = re.compile(r"\b(\d{2,4}(?:\.\d+)?)\s*(?:tok/s|tokens/s|t/s)\b", re.I)
GEN_S_CLAIM_RE = re.compile(r"\b(\d{1,3}\.\d{1,2})\s*(?:s|sec|seconds)\b", re.I)


def evaluate_speed_claims_in_text(
    text: str,
    source_url: str,
    source_title: str,
    baselines: dict[str, dict[str, Any]],
    default_slug: str | None = None,
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    if not M5U_CONTEXT_RE.search(text):
        return alerts

    for line in text.splitlines():
        if len(line) > 500:
            continue
        slug = match_model_family(line) or default_slug
        if not slug or slug not in baselines:
            continue
        base = baselines[slug]
        low_line = line.lower()
        if base["category"] in ("llm", "vlm") and base["best_tg_tok_s"]:
            if any(w in low_line for w in ("prefill", "pp@", "pp ", "prompt eval", "pp4096", "pp1024", "batch")):
                continue
            for m in TOK_S_CLAIM_RE.finditer(line):
                val = float(m.group(1))
                our = float(base["best_tg_tok_s"])
                if our * 1.03 <= val <= 1200.0:
                    alerts.append({
                        "type": "sota_speed_beat",
                        "slug": slug,
                        "model_name": base["name"],
                        "metric": "decode_tok_s",
                        "claimed_val": val,
                        "our_val": our,
                        "delta_pct": round(((val - our) / our) * 100.0, 1),
                        "source_title": source_title[:140],
                        "source_url": source_url,
                        "excerpt": line.strip()[:200],
                    })
        elif base["category"] in ("image", "video") and base["best_gen_s"]:
            if any(w in low_line for w in ("load", "compile", "per step", "s/step")):
                continue
            for m in GEN_S_CLAIM_RE.finditer(line):
                val = float(m.group(1))
                our = float(base["best_gen_s"])
                if 0.4 <= val <= our * 0.95:
                    alerts.append({
                        "type": "sota_speed_beat",
                        "slug": slug,
                        "model_name": base["name"],
                        "metric": "gen_s",
                        "claimed_val": val,
                        "our_val": our,
                        "delta_pct": round(((our - val) / our) * 100.0, 1),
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

    try:
        q = urllib.parse.quote('"M5 Ultra" ("tok/s" OR "t/s" OR "mflux")')
        search_res = gh_api_json(f"search/issues?q={q}&sort=updated&order=desc&per_page=15")
        for item in (search_res.get("items") or []):
            repo_url = str(item.get("repository_url") or "")
            if GITHUB_REPO.lower() in repo_url.lower():
                continue
            body = f"{item.get('title') or ''}\n{item.get('body') or ''}"
            url = str(item.get("html_url") or "")
            title = str(item.get("title") or url)
            for al in evaluate_speed_claims_in_text(body, url, title, baselines):
                key = f"{al['slug']}:{al['claimed_val']}:{url}"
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
            key = f"{al['slug']}:{al['claimed_val']}:{hf['url']}"
            sig_id = f"speed:{key}"
            new_keys.append(key)
            if key not in seen_keys and sig_id not in pushed_ids:
                al["signal_id"] = sig_id
                alerts.append(al)

    return alerts, new_keys


def _parse_semver_tuple(ver_str: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", ver_str)]
    return tuple(nums[:3]) if nums else (0,)


def evaluate_architecture_retests(
    records: list[ModelRecord],
    engine_signals: list[dict[str, Any]],
    hf_signals: list[dict[str, Any]],
    speed_alerts: list[dict[str, Any]],
    latest_releases: dict[str, str],
    state: dict[str, Any],
    force_audit: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Cross-reference upstream engine/kernel/architecture shifts against all 17 models & Roofline gates.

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

    # Index upstream commit signals by architectural capability
    has_gdn_nax = [e for e in engine_signals if any(k in e.get("message", "").lower() for k in ("gated_delta", "nax", "q4a8", "q8a8"))]
    has_dflash = [e for e in engine_signals if "dflash" in e.get("message", "").lower()]
    has_llama_fa_kv = [e for e in engine_signals if e.get("repo") == "ggml-org/llama.cpp" and any(k in e.get("message", "").lower() for k in ("kv_rows", "fa ", "flash"))]
    has_llama_fp8 = [e for e in engine_signals if e.get("repo") == "ggml-org/llama.cpp" and any(k in e.get("message", "").lower() for k in ("f8_e4m3", "fp8"))]
    has_qwen4_arch = [e for e in engine_signals if "qwen4" in e.get("message", "").lower() or "qsa" in e.get("message", "").lower()]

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
        m = rec_prof.get("metrics", {})
        cur_perf = (
            f"TG {m.get('tg_peak_tok_s')} / PP {m.get('pp_32k_tok_s') or m.get('pp_16k_tok_s') or m.get('pp_4k_tok_s')} tok/s"
            if rec.category in ("llm", "vlm")
            else f"{m.get('gen_s') or m.get('total_s')}s ({m.get('resolution', '')})"
        )

        reasons: list[str] = []
        trigger_tokens: list[str] = []
        priority = "skip"

        # 1) External speed beat always forces P0 re-test
        if slug in speed_by_slug:
            top_al = speed_by_slug[slug][0]
            reasons.append(f"外部公开跑分 `{top_al['claimed_val']}` 高于当前纪录 `{top_al['our_val']}` (+{top_al['delta_pct']}%)")
            trigger_tokens.append(f"speed:{top_al['claimed_val']}")
            priority = "P0"

        # 2) MLX Gated DeltaNet + M5 NAX kernel (`mlx#5074` + `oMLX v0.8.5` vs `0.8.3`)
        if "gdn" in arch_tags and "nax" in arch_tags and has_gdn_nax:
            shas = ",".join(c["sha"][:7] for c in has_gdn_nax[:2])
            omlx_gap = ""
            if "omlx" in eng_str.lower():
                cur_v = _parse_semver_tuple(eng_str.split("(")[0])
                if omlx_latest_ver > cur_v:
                    omlx_gap = f" + oMLX `{eng_str.split()[1]}→{omlx_latest}`"
            reasons.append(f"MLX 新增 M5 NAX 融合算子 `gated_delta_fused_nax` (`{shas}`){omlx_gap}，直击 Gated DeltaNet 线性注意力路径")
            trigger_tokens.append(f"gdn_nax:{shas}:{omlx_latest}")
            priority = "P0" if gate == "kernel_bottleneck" else ("P0" if priority == "P0" else "P1")

        # 3) oMLX DFlash nucleus verification optimization (`omlx#6074` + `v0.8.5`)
        if "dflash" in arch_tags and has_dflash:
            shas = ",".join(c["sha"][:7] for c in has_dflash[:2])
            reasons.append(f"oMLX 优化 DFlash 预草拟采样核验 (`{shas}`, `{omlx_latest}`)，可直接提升投机解码净吞吐")
            trigger_tokens.append(f"dflash:{shas}:{omlx_latest}")
            priority = "P0"

        # 4) llama.cpp Metal quantized KV FA buffer fix (`#33887`) & native F8_E4M3 (`#33533`)
        if "llamacpp-fa" in arch_tags and has_llama_fa_kv:
            shas = ",".join(c["sha"][:7] for c in has_llama_fa_kv[:2])
            reasons.append(f"`llama.cpp` 修复量化 KV FlashAttention 行缓冲分配 (`{shas}`)，有望在 256GB 紧平衡下解锁 32K–80K `q8_0` KV 省显存提速")
            trigger_tokens.append(f"llama_fa_kv:{shas}")
            priority = "P0" if slug == "glm-5.3" else ("P0" if priority == "P0" else "P1")

        if "fp8-hybrid" in arch_tags and has_llama_fp8:
            shas = ",".join(c["sha"][:7] for c in has_llama_fp8[:2])
            reasons.append(f"`llama.cpp` 新增原生 Metal `F8_E4M3` 算子 (`{shas}`)，可为 510GB 官方原版 FP8 权重补测原生 Metal 对照档（主档 `oQ2.5e` 已达 75.4% 屋脊线无需重测）")
            trigger_tokens.append(f"llama_fp8:{shas}")
            if priority == "skip":
                priority = "P1"

        # 5) Trusted new SOTA HF weights (OptiQ / oQ / UD-IQ2) for Kernel-Bottleneck / Near-Roofline models
        if slug in hf_by_slug and gate != "roofline_optimal":
            w = hf_by_slug[slug][0]
            reasons.append(f"上架新量化权重 `{w['model_id']}` ({','.join(w['quant_tags'])})")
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
        "请基于以下去重后的上游新架构/新算子信号与本库 17 款模型的屋脊线（Roofline η_BW / η_FLOPs）状态，"
        "用精炼中文（不超过 5 条要点，总字数 280 字以内）给出真机实验室排期结论：\n"
        "1) 明确指出哪些模型值得上 M5 Ultra 256GB 真机重测、预估收益来源及关键验证参数；\n"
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
            lines.append(f"- **{a['model_name']}**：外部 `{a['claimed_val']} {u}` vs 本库 `{a['our_val']} {u}` (**+{a['delta_pct']}%**) · [{a['source_title']}]({a['source_url']})")
    if issues:
        lines.append("- 已自动创建 GitHub Issue：" + " , ".join(f"[Issue]({u})" for u in issues))

    if must:
        lines.append("\n**🔴 建议立即重测模型（存在屋脊线余量 + 上游匹配新算子/引擎升级）**")
        for item in must:
            lines.append(
                f"- **`{item['slug']}`**（当前 `{item['current_perf']}` · 屋脊线 `{item['roofline_pct']}%` `{item['roofline_gate']}` · `{item['current_engine']}`）\n"
                f"  ↳ 触发原因：{'；'.join(item['reasons'])}"
            )

    if rec:
        lines.append("\n**🟡 建议择机补测（次优优先级 / 专项对照档）**")
        for item in rec:
            lines.append(
                f"- **`{item['slug']}`**（当前 `{item['current_perf']}` · 屋脊线 `{item['roofline_pct']}%`）：{'；'.join(item['reasons'])}"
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
            f"- {skip_names}{more}模型（含 `deepseek-v4.1-flash oQ2.5e`、`glm-5.3-flash`、全部 `mflux` / `MPS` 生图与视频主档）暂无需消耗真机机时重跑。"
        )

    if hf:
        lines.append("\n**📦 新增可信 Apple Silicon 权重组（已过滤二创微调与非 Mac 格式）**")
        for w in hf[:5]:
            sib = f" *(合并同系列 {w['sibling_count']} 个量化档)*" if w.get("sibling_count", 1) > 1 else ""
            lines.append(f"- `{w['matched_slug']}` → [{w['model_id']}]({w['url']}) (`{', '.join(w['quant_tags'])}`){sib}")

    if eng and not is_retest_audit:
        lines.append("\n**⚙️ 6 大引擎新增核心 Metal / 投机解码提交**")
        for e in eng[:6]:
            if e["type"] == "engine_release":
                lines.append(f"- **[{e['label']} {e['tag']}]**({e['url']})（前版 `{e.get('prev_tag')}`）：{e['title']}")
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
    ap.add_argument("--retest-audit", action="store_true", help="Evaluate all 17 models against recent upstream architectures/kernels for re-test necessity.")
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
