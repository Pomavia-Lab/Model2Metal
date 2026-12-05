#!/usr/bin/env python3
"""Auto-generate LEADERBOARD.md from all verified profiles under models/*/*/profiles/*.yaml."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.registry import ModelRecord, find_repo_root, load_registry


def _best_pp(metrics: dict[str, Any]) -> tuple[str, float]:
    for key, label in (
        ("pp_32k_tok_s", "@32K"),
        ("pp_16k_tok_s", "@16K"),
        ("pp_4k_tok_s", "@4K"),
        ("pp_2k_tok_s", "@2K"),
        ("pp_1k_tok_s", "@1K"),
    ):
        if key in metrics and metrics[key] is not None:
            val = float(metrics[key])
            return f"**{val:,.1f}** ({label})", val
    return "—", 0.0


def _best_tg(metrics: dict[str, Any]) -> tuple[str, float]:
    for key in ("tg_peak_tok_s", "tg_128_tok_s", "tg_16k_tok_s", "tg_1k_tok_s"):
        if key in metrics and metrics[key] is not None:
            val = float(metrics[key])
            return f"**{val:,.1f}**", val
    return "—", 0.0


def _peak_mem(metrics: dict[str, Any]) -> str:
    if metrics.get("peak_wired_gb") is not None:
        return f"{float(metrics['peak_wired_gb']):.1f} GB"
    if metrics.get("peak_mlx_gb") is not None:
        return f"{float(metrics['peak_mlx_gb']):.1f} GB (MLX)"
    return "—"


def _speedup(metrics: dict[str, Any]) -> str:
    sp = metrics.get("speedup_vs_baseline")
    if sp is None:
        return "—"
    return f"**{float(sp):.2f}x**" if float(sp) < 10 else f"**{float(sp):.1f}x**"


def _short_chip(chip: str, ram_gb: int) -> str:
    short = chip.replace("Apple ", "").replace(" (80-core GPU)", "")
    return f"{short} / {ram_gb}GB"


def _profile_link(rec: ModelRecord, prof: dict[str, Any]) -> str:
    rel = Path(prof["_file"]).as_posix()
    star = "⭐ " if prof.get("recommended") else ""
    return f"{star}[`{prof['profile_id']}`]({rel})"


def _model_link(rec: ModelRecord) -> str:
    return f"[**{rec.name}**](models/{rec.category}/{rec.slug}/)"


def render_leaderboard(records: list[ModelRecord]) -> str:
    total_models = len(records)
    total_profiles = sum(len(r.profiles) for r in records)
    chips = sorted({f"{p['chip']} ({p['ram_gb']} GB)" for r in records for p in r.profiles})

    lines: list[str] = [
        "# Model2Metal Leaderboard",
        "",
        "> Auto-generated from `models/*/*/profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`).",
        "> Verified in CI on every Pull Request (`m2m leaderboard --check`). Do not hand-edit.",
        "",
        f"- **Tracked Models**: `{total_models}` (`llm`, `image`, `video`)",
        f"- **Verified Hardware Profiles**: `{total_profiles}` (100% quality-checked, real `vm_stat` wired memory)",
        f"- **Verified Hardware Platforms**: {', '.join(f'`{c}`' for c in chips)}",
        "- **Want your Mac on this board?** See [CONTRIBUTING.md](CONTRIBUTING.md) — submit M1 / M2 / M3 / M4 / M5 profiles via a 1-file YAML PR!",
        "",
    ]

    # --- Section 1: LLMs ---
    llm_rows: list[tuple[float, str]] = []
    for rec in records:
        if rec.category not in ("llm", "vlm"):
            continue
        for p in rec.profiles:
            m = p["metrics"]
            pp_str, _ = _best_pp(m)
            tg_str, tg_val = _best_tg(m)
            row = (
                f"| {_model_link(rec)} "
                f"| {_short_chip(p['chip'], p['ram_gb'])} "
                f"| `{p['mode']}` "
                f"| {p['engine']} · `{p['quantization']}` "
                f"| {pp_str} "
                f"| {tg_str} "
                f"| {_peak_mem(m)} "
                f"| {_speedup(m)} "
                f"| {_profile_link(rec, p)} |"
            )
            llm_rows.append((tg_val, row))
    llm_rows.sort(key=lambda x: x[0], reverse=True)

    lines.extend([
        "## 1. Large Language Models (LLM / VLM)",
        "",
        "Sorted by peak decode throughput (`tok/s`). `⭐` marks the recommended default profile per RAM tier.",
        "",
        "| Model | Hardware | Mode | Engine & Quant | Peak Prefill (tok/s) | Peak Decode (tok/s) | Peak Wired | Speedup | Profile |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ])
    lines.extend(r for _, r in llm_rows)
    lines.append("")

    # --- Section 2: Image Generation ---
    img_rows: list[tuple[float, str]] = []
    for rec in records:
        if rec.category != "image":
            continue
        for p in rec.profiles:
            m = p["metrics"]
            gen_s = float(m.get("gen_s", m.get("total_s", 0.0)))
            res = m.get("resolution", "—")
            steps = m.get("steps", "—")
            extra_parts: list[str] = []
            if "gen_1k_s" in m:
                extra_parts.append(f"1K: {m['gen_1k_s']}s")
            if "gen_2k_s" in m:
                extra_parts.append(f"2K: {m['gen_2k_s']}s")
            if "gen_4k_s" in m:
                extra_parts.append(f"4K: {m['gen_4k_s']}s")
            if "gen_16x9_s" in m:
                extra_parts.append(f"16:9: {m['gen_16x9_s']}s")
            extra = ", ".join(extra_parts) if extra_parts else "—"
            row = (
                f"| {_model_link(rec)} "
                f"| {_short_chip(p['chip'], p['ram_gb'])} "
                f"| {p['engine']} · `{p['quantization']}` "
                f"| `{res}` ({steps} steps) "
                f"| **{gen_s:.2f}s** "
                f"| {_peak_mem(m)} "
                f"| {extra} "
                f"| {_profile_link(rec, p)} |"
            )
            img_rows.append((gen_s, row))
    img_rows.sort(key=lambda x: x[0])

    lines.extend([
        "## 2. Image Generation (MLX `mflux` & PyTorch MPS)",
        "",
        "Sorted by primary generation latency (seconds). All outputs visually inspected for structure, detail, and text legibility.",
        "",
        "| Model | Hardware | Engine & Quant | Target | Gen Time | Peak Memory | Additional Resolutions | Profile |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |",
    ])
    lines.extend(r for _, r in img_rows)
    lines.append("")

    # --- Section 3: Video Generation ---
    vid_rows: list[tuple[str, float, str]] = []
    for rec in records:
        if rec.category != "video":
            continue
        for p in rec.profiles:
            m = p["metrics"]
            gen_s = float(m.get("gen_s", m.get("total_s", 0.0)))
            res = m.get("resolution", "—")
            frames = m.get("frames", "—")
            dur = m.get("duration_s", "—")
            steps = m.get("steps", "—")
            output_spec = f"`{res}` · {frames}f ({dur}s) · {steps} steps"
            row = (
                f"| {_model_link(rec)} "
                f"| {_short_chip(p['chip'], p['ram_gb'])} "
                f"| `{p['mode']}` · {p['quantization']} "
                f"| {output_spec} "
                f"| **{gen_s:.1f}s** "
                f"| {_speedup(m)} "
                f"| {_peak_mem(m)} "
                f"| {_profile_link(rec, p)} |"
            )
            vid_rows.append((rec.slug, gen_s, row))
    vid_rows.sort(key=lambda x: (x[0], x[1]))

    lines.extend([
        "## 3. Video & Audio-Video Generation (PyTorch MPS)",
        "",
        "Sorted by model and wall-clock generation time. Includes both ultra-fast distilled recipes (14x–27x) and zero-training faithful caches (2.1x).",
        "",
        "| Model | Hardware | Mode & Quant | Output Spec | Gen Time | vs Baseline | Peak Wired | Profile |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
    ])
    lines.extend(r for _, _, r in vid_rows)
    lines.append("")

    # --- Section 4: Hardware & Contributors ---
    hw_counts: Counter[tuple[str, int]] = Counter()
    contrib_counts: Counter[str] = Counter()
    for rec in records:
        for p in rec.profiles:
            hw_counts[(p["chip"], int(p["ram_gb"]))] += 1
            contrib_counts[str(p.get("contributor", "@community"))] += 1

    lines.extend([
        "## 4. Hardware Coverage & Contributors",
        "",
        "| Hardware Platform | Unified Memory | Verified Profiles |",
        "| :--- | ---: | ---: |",
    ])
    for (chip, ram), cnt in sorted(hw_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {chip} | {ram} GB | {cnt} |")

    lines.extend([
        "",
        "| Contributor | Verified Profiles |",
        "| :--- | ---: |",
    ])
    for contrib, cnt in contrib_counts.most_common():
        lines.append(f"| `{contrib}` | {cnt} |")

    lines.extend([
        "",
        "---",
        "",
        "*Help expand this table to M1/M2/M3/M4/M5 (16 GB – 512 GB)! Run `m2m detect`, follow a model's `README.md`, and open a PR with your profile YAML.*",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or check Model2Metal LEADERBOARD.md")
    ap.add_argument("--check", action="store_true", help="Exit 1 if LEADERBOARD.md differs from generated output.")
    args = ap.parse_args(argv)

    repo = find_repo_root(REPO_ROOT)
    records = load_registry(repo)
    rendered = render_leaderboard(records)
    target = repo / "LEADERBOARD.md"

    if args.check:
        if not target.is_file():
            print("LEADERBOARD.md is missing. Run `m2m leaderboard` to generate it.", file=sys.stderr)
            return 1
        existing = target.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing != rendered:
            print("LEADERBOARD.md is out of date. Run `m2m leaderboard` and commit the updated file.", file=sys.stderr)
            return 1
        print(f"LEADERBOARD.md is up to date ({len(records)} models, {sum(len(r.profiles) for r in records)} profiles).")
        return 0

    with target.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(rendered)
    print(f"Wrote {target} ({len(records)} models, {sum(len(r.profiles) for r in records)} profiles).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
