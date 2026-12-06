#!/usr/bin/env python3
"""Model2Metal SOTA Radar — Automated Upstream Engine, HF Weights & Benchmark Watcher.

Scans three external signal channels every N hours to ensure Model2Metal stays
at the physical frontier on Apple Silicon:
1. 6 Core Inference Engines (releases + Metal/speculative kernel commits):
   - ml-explore/mlx
   - ml-explore/mlx-lm
   - jundot/omlx
   - ggml-org/llama.cpp (ggml-metal & speculative paths)
   - filipstrand/mflux
   - blaizzy/mlx-video
2. Hugging Face SOTA Quantization Repos (`mlx-community` & `unsloth`):
   - Detects newly published `oQ*e-mtp`, `DFlash`, `NVFP4`, `MXFP4`, `UD-IQ2`,
     `UD-IQ1`, `Q4A8` checkpoints across tracked frontier model families.
3. Public Benchmark Comparison:
   - Scans public Apple Silicon benchmark threads / release notes / HF model cards
     for M-series `tok/s` or `gen_s` claims that beat current Model2Metal records,
     optionally opening a deduplicated `[SOTA-Alert]` GitHub Issue and pushing
     actionable intelligence (optionally enriched by `codex exec`) to Lark.

Security Note:
- Webhook URLs and tokens are NEVER hardcoded in this repository. Configure
  `M2M_LARK_WEBHOOK` via environment variable or `~/.m2m-secrets/sota_radar.env`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.registry import find_repo_root, load_registry

GITHUB_REPO = "hiddendevj/Model2Metal"
DEFAULT_SECRET_DIR = Path.home() / ".m2m-secrets"
DEFAULT_ENV_FILE = DEFAULT_SECRET_DIR / "sota_radar.env"
DEFAULT_STATE_FILE = DEFAULT_SECRET_DIR / "sota_radar_state.json"

# 1. Six Core Upstream Apple Silicon AI Engines
ENGINE_WATCHLIST: list[dict[str, Any]] = [
    {
        "repo": "ml-explore/mlx",
        "label": "MLX Core",
        "commit_path": "mlx/backend/metal",
        "keywords": ("metal", "quantized", "gather_qmm", "sdpa", "attention", "fp8", "nvfp4", "m5", "simdgroup", "fast"),
    },
    {
        "repo": "ml-explore/mlx-lm",
        "label": "mlx-lm",
        "commit_path": "mlx_lm",
        "keywords": ("speculative", "mtp", "draft", "cache", "kv", "quant", "moe", "qwen", "deepseek", "glm", "gemma"),
    },
    {
        "repo": "jundot/omlx",
        "label": "oMLX",
        "commit_path": "",
        "keywords": ("mtp", "dflash", "turboquant", "q4a8", "q8a8", "offload", "kda", "gdn", "glm", "deepseek", "qwen", "gemma", "metal"),
    },
    {
        "repo": "ggml-org/llama.cpp",
        "label": "llama.cpp (ggml-metal)",
        "commit_path": "ggml/src/ggml-metal",
        "keywords": ("metal", "fa", "flash", "simdgroup", "iq2", "iq1", "q4", "moe", "mul_mat_id", "mtp", "m5"),
    },
    {
        "repo": "filipstrand/mflux",
        "label": "mflux",
        "commit_path": "",
        "keywords": ("flux", "klein", "qwen", "z-image", "quant", "cache", "8-bit", "4-bit", "speed", "metal"),
    },
    {
        "repo": "blaizzy/mlx-video",
        "label": "mlx-video",
        "commit_path": "",
        "keywords": ("wan", "ltx", "h3", "minimax", "quant", "lora", "vae", "compile", "memory", "speed"),
    },
]

# 2. Hugging Face Authors & High-Value Quant / Family Matchers
HF_WATCH_AUTHORS = ("mlx-community", "unsloth")
HF_FAMILY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("deepseek-v4.1-flash", re.compile(r"deepseek[-_.]?v4", re.I)),
    ("glm-5.3-flash", re.compile(r"glm[-_.]?5\.?3[-_.]?flash", re.I)),
    ("glm-5.3", re.compile(r"glm[-_.]?5\.?3(?!.*flash)", re.I)),
    ("qwen3.8-flash-next", re.compile(r"qwen3\.?8[-_.]?flash", re.I)),
    ("qwen3.8-27b", re.compile(r"qwen3\.?8[-_.]?27b", re.I)),
    ("qwen3.6-35b-a3b", re.compile(r"qwen3\.?6[-_.]?35b[-_.]?a3b", re.I)),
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
    r"(oq\d+(?:\.\d+)?[a-z]*|mtp|dflash|nvfp4|mxfp4|ud-iq[12]|ud-q2|iq2_xxs|iq2_m|q4a8|q8a8|turbo|8bit|4bit)",
    re.I,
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
    if state_path.is_file():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "initialized": False,
        "seen_releases": {},
        "seen_commits": [],
        "seen_hf_repos": [],
        "seen_speed_alerts": [],
        "last_scan_at": "",
    }


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state["seen_commits"] = list(dict.fromkeys(state.get("seen_commits", [])))[-500:]
    state["seen_hf_repos"] = list(dict.fromkeys(state.get("seen_hf_repos", [])))[-800:]
    state["seen_speed_alerts"] = list(dict.fromkeys(state.get("seen_speed_alerts", [])))[-300:]
    tmp = state_path.with_name(state_path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(state_path)


def gh_api_json(endpoint: str, timeout: int = 25) -> Any:
    """Fetch GitHub API JSON using authenticated `gh api` when available, else HTTPS."""
    gh_bin = shutil.which("gh")
    if gh_bin:
        p = subprocess.run([gh_bin, "api", endpoint], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if p.returncode == 0 and p.stdout.strip():
            return json.loads(p.stdout)
    url = endpoint if endpoint.startswith("https://") else f"https://api.github.com/{endpoint.lstrip('/')}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "Model2Metal-SOTA-Radar/1.0"}
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_get_json(url: str, timeout: int = 25) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Model2Metal-SOTA-Radar/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Model2Metal-SOTA-Radar/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(131072).decode("utf-8", errors="ignore")


def build_local_baselines(repo_root: Path) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Return per-slug M5 Ultra record baseline and set of already-tracked HF repos."""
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


def scan_upstream_engines(state: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    """Scan 6 core engines for new releases and high-signal Metal/kernel commits."""
    findings: list[dict[str, Any]] = []
    latest_releases: dict[str, str] = {}
    latest_commits: list[str] = []
    seen_rel = state.get("seen_releases", {})
    seen_shas = set(state.get("seen_commits", []))

    for eng in ENGINE_WATCHLIST:
        repo = eng["repo"]
        # 1A. Latest release (fallback to latest git tag if repo uses tags only)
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
            if seen_rel.get(repo) and seen_rel.get(repo) != tag:
                findings.append({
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

        # 1B. Recent path/keyword commits
        try:
            q = f"?per_page=6&path={urllib.parse.quote(eng['commit_path'])}" if eng["commit_path"] else "?per_page=6"
            commits = gh_api_json(f"repos/{repo}/commits{q}")
            if isinstance(commits, list):
                for c in commits:
                    sha = str(c.get("sha") or "")[:12]
                    if not sha:
                        continue
                    latest_commits.append(f"{repo}@{sha}")
                    msg_first = str(((c.get("commit") or {}).get("message") or "")).splitlines()[0][:180]
                    low = msg_first.lower()
                    matched_kw = [kw for kw in eng["keywords"] if kw in low]
                    if f"{repo}@{sha}" not in seen_shas and (eng["commit_path"] or matched_kw):
                        findings.append({
                            "type": "engine_commit",
                            "repo": repo,
                            "label": eng["label"],
                            "sha": sha,
                            "message": msg_first,
                            "keywords": matched_kw[:4],
                            "url": str(c.get("html_url") or f"https://github.com/{repo}/commit/{sha}"),
                            "date": str((((c.get("commit") or {}).get("committer") or {}).get("date")) or ""),
                        })
        except Exception:
            pass

    findings.sort(key=lambda x: str(x.get("date") or ""), reverse=True)
    return findings, latest_releases, latest_commits


def scan_huggingface_weights(state: dict[str, Any], known_repos: set[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Scan mlx-community, unsloth & SOTA quant tags on Hugging Face for new frontier checkpoints."""
    findings: list[dict[str, Any]] = []
    discovered_ids: list[str] = []
    seen_hf = set(state.get("seen_hf_repos", []))
    seen_this_run: set[str] = set()

    queries = [f"author={a}&limit=60" for a in HF_WATCH_AUTHORS] + [
        "search=oQ&limit=30",
        "search=dflash&limit=25",
        "search=NVFP4&limit=25",
    ]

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
            if not model_id or model_id in seen_this_run:
                continue
            seen_this_run.add(model_id)
            discovered_ids.append(model_id)
            slug = match_model_family(model_id)
            qm = HF_HIGH_VALUE_QUANT_RE.findall(model_id)
            if not slug or not qm:
                continue
            if model_id.lower() in known_repos or model_id in seen_hf:
                continue
            findings.append({
                "type": "hf_new_weights",
                "model_id": model_id,
                "matched_slug": slug,
                "quant_tags": sorted({t.lower() for t in qm}),
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "last_modified": str(item.get("lastModified") or ""),
                "url": f"https://huggingface.co/{model_id}",
            })
    findings.sort(key=lambda x: str(x.get("last_modified") or ""), reverse=True)
    return findings, discovered_ids


# Regexes for parsing claimed M5 Ultra / Apple Silicon speeds in public posts & model cards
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
    """Extract M5 Ultra speed claims from public benchmark text and compare vs M2M records."""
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
        # Ignore prefill lines (`pp`, `prefill`, `prompt`) when checking decode `tok/s`
        low_line = line.lower()
        if base["category"] in ("llm", "vlm") and base["best_tg_tok_s"]:
            if any(w in low_line for w in ("prefill", "pp@", "pp ", "prompt eval", "pp4096", "pp1024", "batch")):
                continue
            for m in TOK_S_CLAIM_RE.finditer(line):
                val = float(m.group(1))
                our = float(base["best_tg_tok_s"])
                # Sanity bound (< 1200 tok/s) and >= 3% faster than our record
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
    """Scan public GitHub benchmark threads/issues and new HF model cards for M5 Ultra speed claims."""
    alerts: list[dict[str, Any]] = []
    seen_keys = set(state.get("seen_speed_alerts", []))
    new_keys: list[str] = []

    # 3A. Recent GitHub issues/PRs mentioning "M5 Ultra" + tok/s across public repos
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
                new_keys.append(key)
                if key not in seen_keys:
                    alerts.append(al)
    except Exception:
        pass

    # 3B. Inspect README model cards of newly discovered HF SOTA repos (up to 8 per run)
    for hf in hf_findings[:8]:
        mid = hf["model_id"]
        try:
            card = http_get_text(f"https://huggingface.co/{mid}/raw/main/README.md")
        except Exception:
            continue
        for al in evaluate_speed_claims_in_text(card, hf["url"], f"HF Card: {mid}", baselines, default_slug=hf["matched_slug"]):
            key = f"{al['slug']}:{al['claimed_val']}:{hf['url']}"
            new_keys.append(key)
            if key not in seen_keys:
                alerts.append(al)

    return alerts, new_keys


def open_github_sota_issues(alerts: list[dict[str, Any]]) -> list[str]:
    """Open deduplicated `[SOTA-Alert]` GitHub issues for verified external speed beats."""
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
    """Invoke local `codex exec` (read-only analysis) to synthesize actionable kernel/bench priorities."""
    codex_bin = shutil.which("codex")
    if not codex_bin:
        return ""
    out_file = DEFAULT_SECRET_DIR / "codex_last_triage.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.unlink(missing_ok=True)

    compact_input = json.dumps({
        "speed_alerts": report["speed_alerts"][:6],
        "hf_new_weights": report["hf_new_weights"][:8],
        "engine_signals": report["engine_signals"][:10],
    }, ensure_ascii=False, indent=2)

    prompt = (
        "你是 Model2Metal（Apple Silicon AI 性能极限基准库）的首席算子优化架构师。"
        "请用精炼中文（不超过 6 条要点，总字数 260 字以内）对以下 SOTA Radar 新捕获的外部信号做技术研判：\n"
        "1) 哪些新引擎提交 / 新量化权重值得立即上 M5 Ultra 256GB 实测及预期收益；\n"
        "2) 给出对应的一行复现/排期动作建议。不要客套。\n\n"
        f"信号 JSON:\n{compact_input}"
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


def format_lark_markdown(report: dict[str, Any], codex_note: str = "", is_bootstrap: bool = False) -> tuple[str, str]:
    """Build Lark Interactive Card header title and markdown body."""
    sp = report["speed_alerts"]
    hf = report["hf_new_weights"]
    eng = report["engine_signals"]
    issues = report.get("opened_issues", [])

    if sp:
        hdr = f"🚨 Model2Metal SOTA 超越预警：{len(sp)} 项外部跑分高于本库纪录"
    elif is_bootstrap:
        hdr = f"📡 Model2Metal SOTA Radar 已上线（监控 {report['tracked_models']} 模型 · 6 大引擎）"
    else:
        hdr = f"📡 Model2Metal SOTA 巡检战报：+{len(hf)} 新权重 · +{len(eng)} 引擎更新"

    lines: list[str] = [f"**巡检时间**：`{report['scanned_at']}`  |  **本库基线**：`{report['tracked_models']}` 模型 / `{report['tracked_profiles']}` 配置"]

    if sp:
        lines.append("\n**🚨 外部速度超越本库纪录（需优先复现攻关）**")
        for a in sp[:6]:
            u = "tok/s" if a["metric"] == "decode_tok_s" else "s"
            lines.append(f"- **{a['model_name']}**：外部 `{a['claimed_val']} {u}` vs 本库 `{a['our_val']} {u}` (**+{a['delta_pct']}%**) · [{a['source_title']}]({a['source_url']})")
    if issues:
        lines.append("- 已自动创建 GitHub Issue：" + " , ".join(f"[Issue]({u})" for u in issues))

    if hf:
        lines.append("\n**🚀 Hugging Face 新上架高价值权重（`mlx-community` / `unsloth`）**")
        for w in hf[:8]:
            tags = ", ".join(w["quant_tags"])
            lines.append(f"- `{w['matched_slug']}` → [{w['model_id']}]({w['url']}) (`{tags}`)")

    if eng:
        lines.append("\n**⚙️ 6 大核心推理引擎新版本 / Metal 算子提交**")
        for e in eng[:8]:
            if e["type"] == "engine_release":
                lines.append(f"- **[{e['label']} 新版本 {e['tag']}]**({e['url']})（前版 `{e.get('prev_tag')}`）：{e['title']}")
            else:
                lines.append(f"- `{e['label']}` [{e['sha']}]({e['url']})：{e['message']}")

    if is_bootstrap and not (sp or hf or eng):
        rel_summary = " · ".join(f"`{k.split('/')[1]}={v}`" for k, v in report.get("latest_releases", {}).items())
        lines.append(f"\n**当前已锁定上游版本基线**：\n{rel_summary}")
        lines.append("后续每 4 小时自动增量巡检：仅在出现**超越本库跑分、新 SOTA 量化权重或关键 Metal 算子更新**时推送。")

    if codex_note:
        lines.append(f"\n**🤖 Codex 架构师自动研判**\n{codex_note}")

    return hdr, "\n".join(lines)


def send_lark_webhook(webhook_url: str, title: str, md_body: str) -> dict[str, Any]:
    """Push interactive card to Lark custom bot webhook."""
    template_color = "red" if title.startswith("🚨") else "blue"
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
                        {"tag": "plain_text", "content": "Model2Metal SOTA Radar · Codex Automated Pipeline (https://model2metal.dev)"}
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
    ap = argparse.ArgumentParser(description="Model2Metal SOTA Radar — Upstream Engine, HF & Benchmark Watcher.")
    ap.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="Path to secret env file containing M2M_LARK_WEBHOOK.")
    ap.add_argument("--state-file", type=Path, default=DEFAULT_STATE_FILE, help="Path to persistent deduplication state JSON.")
    ap.add_argument("--notify-lark", action="store_true", help="Push actionable findings to M2M_LARK_WEBHOOK.")
    ap.add_argument("--force-digest", action="store_true", help="Send a status digest to Lark even if 0 incremental diffs.")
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

    eng_signals, latest_releases, latest_commits = scan_upstream_engines(state)
    hf_signals, discovered_hf = scan_huggingface_weights(state, known_repos)
    speed_alerts, discovered_alerts = scan_external_benchmarks(state, baselines, hf_signals)

    # On very first initialization, seed historical commit/HF lists so we don't flood
    # dozens of historical items as "brand new", while keeping any real speed_alerts
    # and the top 3 newest HF / engine highlights for the inaugural digest!
    if is_first_init:
        eng_report = eng_signals[:5]
        hf_report = hf_signals[:5]
    else:
        eng_report = eng_signals
        hf_report = hf_signals

    report: dict[str, Any] = {
        "scanned_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z"),
        "initialized_baseline": is_first_init,
        "tracked_models": len(records),
        "tracked_profiles": sum(len(r.profiles) for r in records),
        "latest_releases": latest_releases,
        "speed_alerts": speed_alerts,
        "hf_new_weights": hf_report,
        "engine_signals": eng_report,
        "opened_issues": [],
    }

    has_valuable_signal = bool(speed_alerts or hf_report or eng_report)

    if args.open_github_issue and not args.dry_run and speed_alerts:
        report["opened_issues"] = open_github_sota_issues(speed_alerts)

    codex_note = ""
    if args.codex_enrich and (has_valuable_signal or args.force_digest):
        codex_note = enrich_with_codex(report)
        report["codex_triage"] = codex_note

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    webhook = os.environ.get("M2M_LARK_WEBHOOK", "").strip()
    if args.notify_lark and not args.dry_run and (has_valuable_signal or args.force_digest):
        if not webhook:
            print("WARNING: --notify-lark requested, but M2M_LARK_WEBHOOK is not set.", file=sys.stderr)
        else:
            title, md_body = format_lark_markdown(report, codex_note=codex_note, is_bootstrap=is_first_init or args.force_digest)
            lark_resp = send_lark_webhook(webhook, title, md_body)
            report["lark_response"] = lark_resp

    if not args.dry_run:
        merged_rel = dict(state.get("seen_releases", {}))
        merged_rel.update(latest_releases)
        state["initialized"] = True
        state["seen_releases"] = merged_rel
        state["seen_commits"] = list(state.get("seen_commits", [])) + latest_commits
        state["seen_hf_repos"] = list(state.get("seen_hf_repos", [])) + discovered_hf
        state["seen_speed_alerts"] = list(state.get("seen_speed_alerts", [])) + discovered_alerts
        state["last_scan_at"] = report["scanned_at"]
        save_state(args.state_file, state)

    print(json.dumps({
        "scanned_at": report["scanned_at"],
        "speed_alerts": len(speed_alerts),
        "hf_new_weights": len(hf_report),
        "engine_signals": len(eng_report),
        "latest_releases": latest_releases,
        "lark_sent": "lark_response" in report,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
