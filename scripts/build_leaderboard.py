#!/usr/bin/env python3
"""Auto-generate LEADERBOARD.md and CONTRIBUTORS.md from models/*/*/profiles/*.yaml."""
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
from model2metal.roofline import compute_profile_roofline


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


def _contrib_link(prof: dict[str, Any]) -> str:
    c = str(prof.get("contributor") or "@community").strip()
    gh = c.lstrip("@")
    return f"[`{c}`](https://github.com/{gh})"


def _lab_badge(prof: dict[str, Any]) -> str:
    vby = str(prof.get("verified_by") or "Pomavia Lab").strip()
    return f"`{vby}`"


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
        f"- **Operating Model**: **Community Submission + [Pomavia Lab](https://pomavia.com) Bare-Metal Reproduction** (`用户提交 + Pomavia Lab 真机复现测试`)",
        f"- **Permanent Attribution Ledger**: **[CONTRIBUTORS.md](CONTRIBUTORS.md)** — every verified result and `@contributor` is permanently recorded",
        f"- **Tracked Models**: `{total_models}` (`llm`, `image`, `video`)",
        f"- **Verified Hardware Profiles**: `{total_profiles}` (100% quality-checked, real `vm_stat` wired memory)",
        f"- **Verified Hardware Platforms**: {', '.join(f'`{c}`' for c in chips)}",
        "- **Submit a faster recipe or new Mac tier**: See [CONTRIBUTING.md](CONTRIBUTING.md) — submit via PR/Issue, reproduced on bare metal by **Pomavia Lab**!",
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
                f"| {_contrib_link(p)} · {_lab_badge(p)} "
                f"| {_profile_link(rec, p)} |"
            )
            llm_rows.append((tg_val, row))
    llm_rows.sort(key=lambda x: x[0], reverse=True)

    lines.extend([
        "## 1. Large Language Models (LLM / VLM)",
        "",
        "Sorted by peak decode throughput (`tok/s`). `⭐` marks the recommended default profile per RAM tier.",
        "",
        "| Model | Hardware | Mode | Engine & Quant | Peak Prefill (tok/s) | Peak Decode (tok/s) | Peak Wired | Speedup | Contributor & Lab | Profile |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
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
                f"| {_contrib_link(p)} · {_lab_badge(p)} "
                f"| {_profile_link(rec, p)} |"
            )
            img_rows.append((gen_s, row))
    img_rows.sort(key=lambda x: x[0])

    lines.extend([
        "## 2. Image Generation (MLX `mflux` & PyTorch MPS)",
        "",
        "Sorted by primary generation latency (seconds). All outputs visually inspected by Pomavia Lab for structure, detail, and text legibility.",
        "",
        "| Model | Hardware | Engine & Quant | Target | Gen Time | Peak Memory | Additional Resolutions | Contributor & Lab | Profile |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |",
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
                f"| {_contrib_link(p)} · {_lab_badge(p)} "
                f"| {_profile_link(rec, p)} |"
            )
            vid_rows.append((rec.slug, gen_s, row))
    vid_rows.sort(key=lambda x: (x[0], x[1]))

    lines.extend([
        "## 3. Video & Audio-Video Generation (MLX & PyTorch MPS)",
        "",
        "Sorted by model and wall-clock generation time. Reproduced on physical Apple Silicon hardware by Pomavia Lab.",
        "",
        "| Model | Hardware | Mode & Quant | Output Spec | Gen Time | vs Baseline | Peak Wired | Contributor & Lab | Profile |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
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
        "## 4. Hardware Coverage & Permanent Contributor Summary",
        "",
        "| Hardware Platform | Unified Memory | Pomavia Lab Verified Profiles |",
        "| :--- | ---: | ---: |",
    ])
    for (chip, ram), cnt in sorted(hw_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {chip} | {ram} GB | {cnt} |")

    lines.extend([
        "",
        "| Contributor | Verified Profiles | Permanent Ledger |",
        "| :--- | ---: | :--- |",
    ])
    for contrib, cnt in contrib_counts.most_common():
        gh = contrib.lstrip("@")
        lines.append(f"| [`{contrib}`](https://github.com/{gh}) | {cnt} | [View in CONTRIBUTORS.md](CONTRIBUTORS.md) |")

    lines.extend([
        "",
        "---",
        "",
        "*Submit an optimization recipe or 4-tier patch via [CONTRIBUTING.md](CONTRIBUTING.md) — **Pomavia Lab** reproduces accepted submissions on physical Apple Silicon hardware and permanently records your `@contributor` handle in [CONTRIBUTORS.md](CONTRIBUTORS.md) and [model2metal.dev](https://model2metal.dev).* ",
        "",
    ])
    return "\n".join(lines)


def render_contributors_ledger(records: list[ModelRecord]) -> str:
    total_models = len(records)
    total_profiles = sum(len(r.profiles) for r in records)

    contrib_stats: dict[str, dict[str, Any]] = {}
    ledger_rows: list[tuple[str, str, str]] = []

    for rec in records:
        for p in rec.profiles:
            handle = str(p.get("contributor") or "@community").strip()
            gh = handle.lstrip("@")
            vby = str(p.get("verified_by") or "Pomavia Lab").strip()
            vdate = str(p.get("verified_date") or "—")
            rf = compute_profile_roofline(rec.category, rec.meta, p)

            st = contrib_stats.setdefault(handle, {
                "gh": gh,
                "count": 0,
                "models": set(),
                "chips": set(),
                "first_date": "",
                "latest_date": "",
                "labs": set(),
            })
            st["count"] += 1
            st["models"].add(rec.name)
            st["chips"].add(_short_chip(p["chip"], int(p["ram_gb"])))
            st["labs"].add(vby)
            if vdate != "—":
                if not st["first_date"] or vdate < st["first_date"]:
                    st["first_date"] = vdate
                if not st["latest_date"] or vdate > st["latest_date"]:
                    st["latest_date"] = vdate

            m = p["metrics"]
            if rec.category in ("llm", "vlm"):
                pp_str, _ = _best_pp(m)
                tg_str, _ = _best_tg(m)
                perf_str = f"TG {tg_str} · PP {pp_str} tok/s"
            else:
                gs = float(m.get("gen_s", m.get("total_s", 0.0)))
                res = m.get("resolution", "—")
                perf_str = f"**{gs:.2f}s** (`{res}`)"

            rel = Path(prof_file := p["_file"]).as_posix()
            row = (
                f"| `{vdate}` "
                f"| [`{handle}`](https://github.com/{gh}) "
                f"| {_model_link(rec)} "
                f"| {_short_chip(p['chip'], int(p['ram_gb']))} "
                f"| {p['engine']} · `{p['quantization']}` "
                f"| {perf_str} "
                f"| `{rf['primary_pct']}%` "
                f"| `{vby}` "
                f"| [`{p['profile_id']}`]({rel}) |"
            )
            ledger_rows.append((vdate, rec.slug, row))

    ledger_rows.sort(key=lambda x: (x[0], x[1]), reverse=True)

    lines: list[str] = [
        "# Model2Metal Permanent Contributor & Pomavia Lab Verification Ledger",
        "",
        "> Auto-generated from `models/*/*/profiles/*.yaml` by `m2m leaderboard` (`scripts/build_leaderboard.py`).",
        "> Verified in CI (`m2m leaderboard --check`). Do not hand-edit.",
        "",
        "## Governance Model: Community Submission + Pomavia Lab Testing (`用户提交 + Pomavia Lab 真机复现测试`)",
        "",
        "Model2Metal operates on a strict two-stage **Community Submission + Hardware Lab Verification** workflow:",
        "",
        "1. **Community Submission (`用户提交`)**: Any developer can submit an engine recipe, quantization config, runtime Python hook, online weight-surgery script, or custom Metal kernel via GitHub Pull Request or Issue (`m2m challenge`). Even if you do not own a 256 GB / 512 GB Mac Studio, you can submit the recipe/patch for lab testing.",
        "2. **Pomavia Lab Bare-Metal Reproduction (`Pomavia Lab 真机复现`)**: **[Pomavia Lab](https://pomavia.com)** acts as the official hardware verification lab of Model2Metal. Every accepted submission is reproduced on physical Apple Silicon machines under standardized conditions (`iogpu.wired_limit_mb` baseline, cold-cache prefill/warm diffusion split, `vm_stat` wired memory audit, `iostat` NVMe swap check, and mandatory `3/3` deterministic / visual quality verification).",
        "3. **Permanent Attribution (`永久记录`)**: Every benchmark profile that passes **Pomavia Lab** bare-metal reproduction—along with its `contributor` GitHub handle—is **permanently recorded** in `models/*/*/profiles/*.yaml`, [LEADERBOARD.md](LEADERBOARD.md), this `CONTRIBUTORS.md` ledger, and [model2metal.dev](https://model2metal.dev). Even when a speed record is later surpassed by a newer breakthrough, historical verified records remain permanently preserved in the repository and model optimization timelines.",
        "",
        f"- **Total Verified Contributors**: `{len(contrib_stats)}`",
        f"- **Total Pomavia Lab Verified Profiles**: `{total_profiles}` across `{total_models}` frontier models",
        "",
        "---",
        "",
        "## 1. Permanent Contributor Hall of Fame",
        "",
        "| Contributor | Verified Profiles | Models Contributed | Hardware Tiers | First Verified | Latest Verified | Verification Lab |",
        "| :--- | ---: | ---: | :--- | :--- | :--- | :--- |",
    ]

    for handle, st in sorted(contrib_stats.items(), key=lambda kv: (-kv[1]["count"], kv[0])):
        chips_str = ", ".join(sorted(st["chips"]))
        labs_str = ", ".join(f"`{lb}`" for lb in sorted(st["labs"]))
        lines.append(
            f"| [`{handle}`](https://github.com/{st['gh']}) "
            f"| **{st['count']}** "
            f"| {len(st['models'])} "
            f"| {chips_str} "
            f"| `{st['first_date'] or '—'}` "
            f"| `{st['latest_date'] or '—'}` "
            f"| {labs_str} |"
        )

    lines.extend([
        "",
        "## 2. Complete Pomavia Lab Bare-Metal Verification Ledger",
        "",
        "| Verified Date | Contributor | Model | Hardware | Engine & Quant | Verified Performance | Roofline | Verified By | Profile YAML |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |",
    ])
    lines.extend(r for _, _, r in ledger_rows)
    lines.extend([
        "",
        "---",
        "",
        "*Want your optimization recipe reproduced on real Apple Silicon hardware and permanently recorded here? Open a PR or [Beat This Speed Issue](https://github.com/Pomavia-Lab/Model2Metal/issues/new?template=beat-this-speed.yml) — see [CONTRIBUTING.md](CONTRIBUTING.md).*",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or check Model2Metal LEADERBOARD.md and CONTRIBUTORS.md")
    ap.add_argument("--check", action="store_true", help="Exit 1 if LEADERBOARD.md or CONTRIBUTORS.md differs from generated output.")
    args = ap.parse_args(argv)

    repo = find_repo_root(REPO_ROOT)
    records = load_registry(repo)
    rendered_lb = render_leaderboard(records)
    rendered_ct = render_contributors_ledger(records)
    target_lb = repo / "LEADERBOARD.md"
    target_ct = repo / "CONTRIBUTORS.md"

    if args.check:
        ok = True
        for tgt, expected, name in (
            (target_lb, rendered_lb, "LEADERBOARD.md"),
            (target_ct, rendered_ct, "CONTRIBUTORS.md"),
        ):
            if not tgt.is_file():
                print(f"{name} is missing. Run `m2m leaderboard` to generate it.", file=sys.stderr)
                ok = False
                continue
            existing = tgt.read_text(encoding="utf-8").replace("\r\n", "\n")
            if existing != expected:
                print(f"{name} is out of date. Run `m2m leaderboard` and commit the updated file.", file=sys.stderr)
                ok = False
        if not ok:
            return 1
        print(
            f"LEADERBOARD.md & CONTRIBUTORS.md are up to date "
            f"({len(records)} models, {sum(len(r.profiles) for r in records)} Pomavia Lab verified profiles)."
        )
        return 0

    for tgt, content in ((target_lb, rendered_lb), (target_ct, rendered_ct)):
        with tgt.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
    print(
        f"Wrote {target_lb} and {target_ct} "
        f"({len(records)} models, {sum(len(r.profiles) for r in records)} Pomavia Lab verified profiles)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
