#!/usr/bin/env python3
"""Automated 'Beat This Speed' Challenge PR Verifier for Model2Metal CI (v2).

Evaluates candidate profile YAML files (either passed explicitly via `--profile`
or auto-detected against `--base-ref`) under Model2Metal v2 governance:
1. Schema & supply-chain lock integrity (§2.2 Guardrail 6: in-repo `.patch` +
   40-char `base_commit` SHA + git hex `hf_revision`, zero unpinned `git clone`)
2. Mandatory quality verification (`quality_check.passed == True`)
3. Contributor attribution (`contributor: '@github-handle'`)
4. 4D Same-Track Record Comparison (`(chip_family, ram_gb, precision_tier, requires_sudo)`,
   excluding `status == "superseded"` peers) + Cross-Spec Protection (`v2.0` vs
   legacy `v1.0`/`v1.1` compares `tg_by_task.code_py` first or grants
   `SPEC_UPGRADE_ELIGIBLE` for Lab same-caliber re-verification).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.certify import (
    MIN_SPEED_IMPROVEMENT_PCT,
    compare_same_track_evolution,
    profile_track_key,
    validate_supply_chain_lock,
)
from model2metal.registry import find_repo_root, load_registry, resolve_profile_quant_quality
from model2metal.roofline import compute_profile_roofline
from model2metal.schema import (
    extract_headline_perf,
    validate_ocp_gates,
    validate_profile,
)


def _primary_score(category: str, profile: dict[str, Any]) -> tuple[float, str, bool, str]:
    """Return (value, unit, higher_is_better, spec_version) via extract_headline_perf."""
    hp = extract_headline_perf(category, profile)
    higher = bool(hp.get("higher_is_better", category in ("llm", "vlm")))
    raw_val = hp.get("value")
    val = float(raw_val) if raw_val is not None else (0.0 if higher else 99999.0)
    unit = str(hp.get("unit") or ("tok/s" if higher else "s"))
    spec_ver = str(hp.get("spec_version") or profile.get("bench_spec_version") or "1.0")
    return val, unit, higher, spec_ver


def evaluate_candidate(repo: Path, profile_path: Path) -> dict[str, Any]:
    rel = profile_path.resolve().relative_to(repo.resolve()).as_posix()
    parts = rel.split("/")
    if len(parts) != 5 or parts[0] != "models" or parts[3] != "profiles":
        raise ValueError(f"Expected models/<cat>/<slug>/profiles/<id>.yaml, got: {rel}")
    category, slug = parts[1], parts[2]

    cand = yaml.safe_load(profile_path.read_text(encoding="utf-8"))

    all_records = {r.slug: r for r in load_registry(repo, include_superseded=True)}
    rec = all_records.get(slug)
    if not rec:
        raise ValueError(f"Unknown model slug: {slug}")

    active_peers = [p for p in rec.profiles if str(p.get("status", "active") or "active") != "superseded"]
    meta_has_qq = isinstance(rec.meta.get("quant_quality"), dict) and bool(rec.meta.get("quant_quality"))
    resolved_qq = resolve_profile_quant_quality(rec.meta, cand) if meta_has_qq else None

    errs = validate_profile(cand, category, profile_path, meta=rec.meta, resolved_qq=resolved_qq)
    errs.extend(validate_supply_chain_lock(repo, cand, meta=rec.meta))

    qc = cand.get("quality_check") or {}
    if not qc.get("passed"):
        errs.append("quality_check.passed must be true for leaderboard promotion")
    contributor = str(cand.get("contributor", "")).strip()
    if not contributor.startswith("@") or len(contributor) < 2:
        errs.append("contributor must be a GitHub handle starting with '@' (e.g. '@alice')")

    cand_ram = int(cand.get("ram_gb", 0))
    cand_min_ram = int(cand.get("min_ram_gb", cand_ram))
    cand_track = profile_track_key(cand)
    cand_chip_fam, _, cand_prec_tier, cand_req_sudo = cand_track
    cand_val, unit, _, cand_spec = _primary_score(category, cand)
    cand_rf = compute_profile_roofline(category, rec.meta, cand)

    errs.extend(
        validate_ocp_gates(
            cand,
            category,
            profile_path,
            peer_profiles=active_peers,
            roofline_info=cand_rf,
            enforce_on_v1=False,
            meta=rec.meta,
            resolved_qq=resolved_qq,
        )
    )

    evo = compare_same_track_evolution(
        category,
        cand,
        active_peers,
        is_in_place_update=False,
        meta=rec.meta,
    )
    beats_record = bool(evo["beats_record"]) or evo.get("classification") == "ROLE_COMPLEMENT_UNLOCKED"
    spec_upgrade_eligible = bool(evo["spec_upgrade_eligible"])
    delta_pct = float(evo["delta_pct"])
    code_py_delta_pct = evo["code_py_delta_pct"]
    prev_val = evo["reigning_val"]
    prev_by = evo["reigning_by"]
    prev_spec = evo["reigning_spec"]
    verdict = str(evo["verdict"])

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

    eligible = (beats_record or spec_upgrade_eligible) and len(errs) == 0

    return {
        "file": rel,
        "slug": slug,
        "model_name": rec.name,
        "category": category,
        "profile_id": cand.get("profile_id"),
        "contributor": contributor,
        "verified_by": str(cand.get("verified_by") or "Pending Pomavia Lab"),
        "chip": cand.get("chip"),
        "chip_family": cand_chip_fam,
        "ram_gb": cand_ram,
        "min_ram_gb": cand_min_ram,
        "precision_tier": cand_prec_tier,
        "requires_sudo": cand_req_sudo,
        "track": {
            "chip_family": cand_chip_fam,
            "ram_gb": cand_ram,
            "precision_tier": cand_prec_tier,
            "requires_sudo": cand_req_sudo,
        },
        "bench_spec_version": cand_spec,
        "reigning_spec_version": prev_spec,
        "patch_tier": patch_tier,
        "candidate_score": f"{cand_val:g} {unit}",
        "reigning_score": f"{prev_val:g} {unit}" if prev_val is not None else "None (First in 4D Track)",
        "reigning_contributor": prev_by,
        "delta_pct": delta_pct,
        "code_py_delta_pct": code_py_delta_pct,
        "roofline_pct": cand_rf["primary_pct"],
        "roofline_gate": cand_rf["gate"],
        "beats_record": beats_record,
        "spec_upgrade_eligible": spec_upgrade_eligible,
        "evolution_status": evo.get("classification"),
        "superseded_candidates": list(evo.get("superseded_candidates") or []),
        "schema_ok": len(errs) == 0,
        "errors": errs,
        "auto_merge_eligible": eligible,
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
    ap.add_argument("--repo", type=Path, default=None, help="Optional repository root override.")
    ap.add_argument("--strict-record", action="store_true", help="Exit non-zero if candidate does not beat speed/RAM record or qualify for cross-spec upgrade.")
    args = ap.parse_args(argv)

    repo = args.repo.resolve() if args.repo else find_repo_root(REPO_ROOT)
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
        print("| Model | 4D Track | Contributor | Lab Status | New Speed | Prev Record | Roofline | Patch Tier | Verdict |")
        print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for r in results:
            badge = "🏆 READY FOR POMAVIA LAB" if r["auto_merge_eligible"] else ("❌ SCHEMA ERR" if not r["schema_ok"] else "ℹ️ REFERENCE")
            sudo_lbl = " · sudo" if r["requires_sudo"] else ""
            track_lbl = f"{r['chip']} · {r['ram_gb']}G · `{r['precision_tier']}`{sudo_lbl}"
            print(
                f"| `{r['slug']}` | {track_lbl} | **{r['contributor']}** | `{r['verified_by']}` | "
                f"**{r['candidate_score']}** | {r['reigning_score']} | `{r['roofline_pct']}%` ({r['roofline_gate']}) | "
                f"{r['patch_tier']} | {badge}: {r['verdict']} |"
            )
            for e in r["errors"]:
                print(f"  - ERROR: {e}")

    for r in results:
        if not r["schema_ok"]:
            return 1
        if args.strict_record and not (r["beats_record"] or r["spec_upgrade_eligible"]):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
