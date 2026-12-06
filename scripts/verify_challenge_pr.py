#!/usr/bin/env python3
"""Automated 'Beat This Speed' Challenge PR Verifier for Model2Metal CI.

Evaluates candidate profile YAML files (either passed explicitly via `--profile`
or auto-detected against `--base-ref`) in the same `(model_slug, ram_gb)` tier:
1. Schema & AST security integrity (`validate_repo.py` rules)
2. Mandatory quality verification (`quality_check.passed == True`)
3. Contributor attribution (`contributor: '@github-handle'`)
4. Speed / RAM record comparison against the reigning record in that RAM bracket
   + Hardware Roofline efficiency (`eta_BW` / `eta_FLOPs`) delta!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.registry import find_repo_root, load_registry
from model2metal.roofline import compute_profile_roofline
from model2metal.schema import validate_profile


def _primary_score(category: str, metrics: dict[str, Any]) -> tuple[float, str, bool]:
    """Returns (value, unit, higher_is_better)."""
    if category in ("llm", "vlm"):
        tg = float(metrics.get("tg_peak_tok_s") or metrics.get("tg_128_tok_s") or metrics.get("tg_16k_tok_s") or 0.0)
        return tg, "tok/s", True
    gen = float(metrics.get("gen_s") if "gen_s" in metrics else metrics.get("total_s", 99999.0))
    return gen, "s", False


def evaluate_candidate(repo: Path, profile_path: Path) -> dict[str, Any]:
    rel = profile_path.resolve().relative_to(repo.resolve()).as_posix()
    parts = rel.split("/")
    if len(parts) != 5 or parts[0] != "models" or parts[3] != "profiles":
        raise ValueError(f"Expected models/<cat>/<slug>/profiles/<id>.yaml, got: {rel}")
    category, slug = parts[1], parts[2]

    cand = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    errs = validate_profile(cand, category, profile_path)
    qc = cand.get("quality_check") or {}
    if not qc.get("passed"):
        errs.append("quality_check.passed must be true for leaderboard promotion")
    contributor = str(cand.get("contributor", "")).strip()
    if not contributor.startswith("@") or len(contributor) < 2:
        errs.append("contributor must be a GitHub handle starting with '@' (e.g. '@alice')")

    records = {r.slug: r for r in load_registry(repo)}
    rec = records.get(slug)
    if not rec:
        raise ValueError(f"Unknown model slug: {slug}")

    cand_ram = int(cand.get("ram_gb", 0))
    cand_min_ram = int(cand.get("min_ram_gb", cand_ram))
    cand_val, unit, higher = _primary_score(category, cand.get("metrics", {}))
    cand_rf = compute_profile_roofline(category, rec.meta, cand)

    peers = [
        p for p in rec.profiles
        if p.get("profile_id") != cand.get("profile_id") and int(p.get("ram_gb", 0)) == cand_ram
    ]
    reigning = None
    if peers:
        reigning = (
            max(peers, key=lambda p: _primary_score(category, p["metrics"])[0])
            if higher
            else min(peers, key=lambda p: _primary_score(category, p["metrics"])[0])
        )

    if reigning is None:
        beats_record = True
        delta_pct = 100.0
        verdict = f"NEW HARDWARE TIER UNLOCKED ({cand.get('chip')} · {cand_ram} GB)"
        prev_val = None
        prev_by = None
    else:
        prev_val, _, _ = _primary_score(category, reigning["metrics"])
        prev_by = reigning.get("contributor", "@hiddendevj")
        prev_min_ram = int(reigning.get("min_ram_gb", reigning["ram_gb"]))
        if higher:
            delta_pct = round(((cand_val - prev_val) / max(1e-6, prev_val)) * 100.0, 2)
            beats_speed = cand_val > prev_val
        else:
            delta_pct = round(((prev_val - cand_val) / max(1e-6, prev_val)) * 100.0, 2)
            beats_speed = cand_val < prev_val
        unlocks_lower_ram = cand_min_ram < prev_min_ram
        beats_record = beats_speed or unlocks_lower_ram
        if beats_speed:
            verdict = f"NEW SPEED RECORD (+{delta_pct:.1f}% vs {prev_val:g} {unit} by {prev_by})"
        elif unlocks_lower_ram:
            verdict = f"NEW MEMORY RECORD (unlocks {cand_min_ram} GB Mac vs {prev_min_ram} GB)"
        else:
            verdict = f"DOES NOT BEAT CURRENT RECORD ({cand_val:g} {unit} vs reigning {prev_val:g} {unit} by {prev_by})"

    patches = (cand.get("recipe") or {}).get("patches") or []
    patch_tier = "Tier 1 (Engine Recipe)"
    if patches:
        kinds = {p.get("kind") for p in patches if isinstance(p, dict)}
        if "metal-kernel" in kinds or "git-diff" in kinds:
            patch_tier = "Tier 4 (Metal Kernel / Engine Diff)"
        elif "weight-surgery" in kinds:
            patch_tier = "Tier 3 (Weight Surgery)"
        else:
            patch_tier = "Tier 2 (Python Runtime Hook)"

    return {
        "file": rel,
        "slug": slug,
        "model_name": rec.name,
        "category": category,
        "profile_id": cand.get("profile_id"),
        "contributor": contributor,
        "verified_by": str(cand.get("verified_by") or "Pending Pomavia Lab"),
        "chip": cand.get("chip"),
        "ram_gb": cand_ram,
        "min_ram_gb": cand_min_ram,
        "patch_tier": patch_tier,
        "candidate_score": f"{cand_val:g} {unit}",
        "reigning_score": f"{prev_val:g} {unit}" if prev_val is not None else "None (First in Tier)",
        "reigning_contributor": prev_by,
        "delta_pct": delta_pct,
        "roofline_pct": cand_rf["primary_pct"],
        "roofline_gate": cand_rf["gate"],
        "beats_record": beats_record,
        "schema_ok": len(errs) == 0,
        "errors": errs,
        "auto_merge_eligible": beats_record and len(errs) == 0,
        "verdict": verdict,
    }


def _detect_changed_profiles(repo: Path, base_ref: str) -> list[Path]:
    p = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-only", "--diff-filter=AM", base_ref],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        return []
    out = []
    for ln in p.stdout.splitlines():
        ln = ln.strip()
        if ln.startswith("models/") and "/profiles/" in ln and ln.endswith((".yaml", ".yml")):
            fp = repo / ln
            if fp.is_file():
                out.append(fp)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Model2Metal 'Beat This Speed' PR profiles.")
    ap.add_argument("--profile", action="append", default=[], help="Explicit profile YAML path(s) to evaluate.")
    ap.add_argument("--base-ref", default="", help="Git base ref (e.g. origin/main) to auto-detect added/modified profiles.")
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    ap.add_argument("--strict-record", action="store_true", help="Exit non-zero if candidate does not beat speed/RAM record.")
    args = ap.parse_args(argv)

    repo = find_repo_root(REPO_ROOT)
    targets = [Path(p) if Path(p).is_absolute() else (repo / p) for p in args.profile]
    if not targets and args.base_ref:
        targets = _detect_changed_profiles(repo, args.base_ref)

    if not targets:
        if args.json:
            print(json.dumps({"evaluated": [], "note": "No changed profile YAMLs detected."}, indent=2))
        else:
            print("Beat-This-Speed Judge: no changed profile YAMLs to evaluate.")
        return 0

    results = [evaluate_candidate(repo, t) for t in targets]
    if args.json:
        print(json.dumps({"evaluated": results}, indent=2, ensure_ascii=False))
    else:
        print("### ⚡ Model2Metal — Community Submission + Pomavia Lab CI Pre-Check\n")
        print("> Passed candidates are queued for **Pomavia Lab bare-metal Apple Silicon reproduction** (`cold-cache`, `vm_stat`, `iostat`, quality gate). Once reproduced, both the result and `contributor` are permanently recorded in `CONTRIBUTORS.md`, `LEADERBOARD.md`, and `model2metal.dev`.\n")
        print("| Model | Tier | Contributor | Lab Status | New Speed | Prev Record | Roofline | Patch Tier | Verdict |")
        print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for r in results:
            badge = "🏆 READY FOR POMAVIA LAB" if r["auto_merge_eligible"] else ("❌ SCHEMA ERR" if not r["schema_ok"] else "ℹ️ REFERENCE")
            print(
                f"| `{r['slug']}` | {r['chip']} · {r['ram_gb']}G | **{r['contributor']}** | `{r['verified_by']}` | "
                f"**{r['candidate_score']}** | {r['reigning_score']} | `{r['roofline_pct']}%` ({r['roofline_gate']}) | "
                f"{r['patch_tier']} | {badge}: {r['verdict']} |"
            )
            for e in r["errors"]:
                print(f"  - ERROR: {e}")

    for r in results:
        if not r["schema_ok"]:
            return 1
        if args.strict_record and not r["beats_record"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
