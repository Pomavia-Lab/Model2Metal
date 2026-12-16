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

from model2metal.hardware import normalize_chip_family
from model2metal.registry import find_repo_root, load_registry
from model2metal.roofline import compute_profile_roofline
from model2metal.schema import (
    extract_headline_perf,
    extract_max_context_tokens,
    infer_precision_tier,
    validate_profile,
)

MIN_SPEED_IMPROVEMENT_PCT = 5.0
_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_GIT_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_IN_REPO_PATCH_RE = re.compile(
    r"^(?:models/[a-z0-9._-]+/[a-z0-9._-]+/patches/[A-Za-z0-9._-]+\.patch|model2metal/patches/[A-Za-z0-9._-]+\.patch)$"
)
_GIT_CLONE_RE = re.compile(r"\bgit\s+clone\b", re.I)
_GIT_PLUS_URL_RE = re.compile(r"git\+https?://[^\s'\"`]+", re.I)


def profile_track_key(profile: dict[str, Any]) -> tuple[str, int, str, bool]:
    """Return canonical 4D competition track: (chip_family, ram_gb, precision_tier, requires_sudo)."""
    raw_chip = str(profile.get("chip") or "")
    chip_fam = normalize_chip_family(raw_chip) or raw_chip.strip().lower()
    ram_gb = int(profile.get("ram_gb") or 0)
    prec_tier = infer_precision_tier(profile)
    req_sudo = bool(profile.get("requires_sudo", False))
    return (chip_fam, ram_gb, prec_tier, req_sudo)


def _primary_score(category: str, profile: dict[str, Any]) -> tuple[float, str, bool, str]:
    """Return (value, unit, higher_is_better, spec_version) via extract_headline_perf."""
    hp = extract_headline_perf(category, profile)
    higher = bool(hp.get("higher_is_better", category in ("llm", "vlm")))
    raw_val = hp.get("value")
    val = float(raw_val) if raw_val is not None else (0.0 if higher else 99999.0)
    unit = str(hp.get("unit") or ("tok/s" if higher else "s"))
    spec_ver = str(hp.get("spec_version") or profile.get("bench_spec_version") or "1.0")
    return val, unit, higher, spec_ver


def validate_supply_chain_lock(repo: Path, cand: dict[str, Any]) -> list[str]:
    """Enforce §2.2 Guardrail 6 supply-chain lock rules on candidate profiles."""
    errs: list[str] = []
    if not isinstance(cand, dict):
        return errs

    recipe = cand.get("recipe") if isinstance(cand.get("recipe"), dict) else {}
    verified_by = str(cand.get("verified_by") or "").strip()
    is_lab_verified = verified_by.lower() == "pomavia lab"
    spec_ver = str(cand.get("bench_spec_version") or "1.0").strip()

    # 1. Forbid unpinned external `git clone` or unpinned `git+https://` URLs in recipe commands.
    recipe_texts: list[tuple[str, str]] = []
    for k in ("launch_cmd", "omlx_recipe"):
        if isinstance(recipe.get(k), str) and recipe[k].strip():
            recipe_texts.append((f"recipe.{k}", recipe[k]))
    if recipe.get("flags") is not None:
        recipe_texts.append(("recipe.flags", json.dumps(recipe["flags"], ensure_ascii=False)))

    for field_name, txt in recipe_texts:
        if _GIT_CLONE_RE.search(txt):
            errs.append(
                f"supply-chain lock: {field_name} must not contain external 'git clone' commands; "
                "archive an audited .patch in models/<cat>/<slug>/patches/*.patch with a 40-char base_commit SHA"
            )
        for m in _GIT_PLUS_URL_RE.finditer(txt):
            url_tok = m.group(0)
            if "@" not in url_tok or not _SHA40_RE.match(url_tok.rsplit("@", 1)[-1]):
                errs.append(
                    f"supply-chain lock: {field_name} contains unpinned git URL '{url_tok}'; lock to a 40-char commit SHA"
                )

    # 2. Validate hf_revision when present (must be a valid git hex SHA, never a mutable branch/tag).
    hf_rev = cand.get("hf_revision")
    if hf_rev is None and isinstance(recipe, dict):
        hf_rev = recipe.get("hf_revision")
    if hf_rev is not None:
        hf_rev_str = str(hf_rev).strip()
        if not _GIT_HEX_SHA_RE.match(hf_rev_str):
            errs.append(
                f"supply-chain lock: hf_revision '{hf_rev}' must be an immutable git commit hex SHA (7-40 hex chars)"
            )

    # 3. Validate top-level / recipe-level base_commit if declared, and enforce .patch + base_commit lock.
    top_base = cand.get("base_commit") if cand.get("base_commit") is not None else recipe.get("base_commit")
    if top_base is not None:
        if not isinstance(top_base, str) or not _SHA40_RE.match(top_base.strip()):
            errs.append(
                f"supply-chain lock: base_commit '{top_base}' must be a full 40-character git commit hex SHA"
            )

    patches = recipe.get("patches") if isinstance(recipe.get("patches"), list) else []
    repo_resolved = repo.resolve()
    has_patch_entry = False

    for idx, pt in enumerate(patches):
        if not isinstance(pt, dict):
            continue
        pt_path = str(pt.get("path") or "").strip()
        pt_kind = str(pt.get("kind") or "").strip()
        pt_base = pt.get("base_commit") if pt.get("base_commit") is not None else top_base

        if pt_path.startswith(("http://", "https://", "git://", "/")) or ".." in Path(pt_path).parts:
            errs.append(
                f"supply-chain lock: recipe.patches[{idx}].path '{pt_path}' must be an in-repo relative path"
            )
            continue

        if pt_base is not None:
            if not isinstance(pt_base, str) or not _SHA40_RE.match(pt_base.strip()):
                errs.append(
                    f"supply-chain lock: recipe.patches[{idx}].base_commit '{pt_base}' must be a 40-character hex SHA"
                )

        if pt_kind == "git-diff" or pt_path.endswith(".patch") or pt.get("base_commit") is not None:
            has_patch_entry = True
            if is_lab_verified:
                if not _IN_REPO_PATCH_RE.match(pt_path):
                    errs.append(
                        f"supply-chain lock: Pomavia Lab verified git-diff patch '{pt_path}' must reside in "
                        "models/<cat>/<slug>/patches/*.patch or model2metal/patches/*.patch"
                    )
                else:
                    abs_patch = (repo / pt_path).resolve()
                    try:
                        abs_patch.relative_to(repo_resolved)
                    except ValueError:
                        errs.append(f"supply-chain lock: patch '{pt_path}' escapes repository root")
                    else:
                        if not abs_patch.is_file():
                            errs.append(f"supply-chain lock: patch file '{pt_path}' does not exist in repository")

                # Legacy v1.0 internal Splash macOS build patch pinned via `target_pkg: ...==...` is grandfathered;
                # all external / models/.../patches/*.patch / v1.1+ / v2.0 git-diff patches MUST lock a 40-char base_commit.
                is_legacy_builtin_pkg_pin = (
                    spec_ver == "1.0"
                    and pt_path.startswith("model2metal/patches/")
                    and "==" in str(pt.get("target_pkg") or "")
                    and pt.get("base_commit") is None
                    and top_base is None
                )
                if not is_legacy_builtin_pkg_pin:
                    if pt_base is None or not isinstance(pt_base, str) or not _SHA40_RE.match(pt_base.strip()):
                        errs.append(
                            f"supply-chain lock: Pomavia Lab verified git-diff patch '{pt_path}' requires "
                            "a 40-character hex 'base_commit' SHA"
                        )

    if is_lab_verified and top_base is not None and not has_patch_entry:
        errs.append(
            "supply-chain lock: profile declares base_commit under Pomavia Lab verification "
            "without an archived in-repo .patch entry in recipe.patches"
        )

    return errs


def evaluate_candidate(repo: Path, profile_path: Path) -> dict[str, Any]:
    rel = profile_path.resolve().relative_to(repo.resolve()).as_posix()
    parts = rel.split("/")
    if len(parts) != 5 or parts[0] != "models" or parts[3] != "profiles":
        raise ValueError(f"Expected models/<cat>/<slug>/profiles/<id>.yaml, got: {rel}")
    category, slug = parts[1], parts[2]

    cand = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    errs = validate_profile(cand, category, profile_path)
    errs.extend(validate_supply_chain_lock(repo, cand))

    qc = cand.get("quality_check") or {}
    if not qc.get("passed"):
        errs.append("quality_check.passed must be true for leaderboard promotion")
    contributor = str(cand.get("contributor", "")).strip()
    if not contributor.startswith("@") or len(contributor) < 2:
        errs.append("contributor must be a GitHub handle starting with '@' (e.g. '@alice')")

    records = {r.slug: r for r in load_registry(repo, include_superseded=False)}
    rec = records.get(slug)
    if not rec:
        raise ValueError(f"Unknown model slug: {slug}")

    cand_ram = int(cand.get("ram_gb", 0))
    cand_min_ram = int(cand.get("min_ram_gb", cand_ram))
    cand_track = profile_track_key(cand)
    cand_chip_fam, _, cand_prec_tier, cand_req_sudo = cand_track
    cand_val, unit, higher, cand_spec = _primary_score(category, cand)
    cand_rf = compute_profile_roofline(category, rec.meta, cand)

    # Strictly match active incumbents in the exact same 4D track:
    # (chip_family, ram_gb, precision_tier, requires_sudo), excluding superseded profiles.
    peers = [
        p for p in rec.profiles
        if p.get("profile_id") != cand.get("profile_id")
        and str(p.get("status", "active")) != "superseded"
        and profile_track_key(p) == cand_track
    ]
    reigning = None
    if peers:
        reigning = (
            max(peers, key=lambda p: _primary_score(category, p)[0])
            if higher
            else min(peers, key=lambda p: _primary_score(category, p)[0])
        )

    spec_upgrade_eligible = False
    code_py_delta_pct: float | None = None

    if reigning is None:
        beats_record = True
        delta_pct = 100.0
        sudo_lbl = " · sudo" if cand_req_sudo else ""
        verdict = (
            f"NEW CHIP / PRECISION TRACK UNLOCKED "
            f"({cand.get('chip')} [{cand_chip_fam}] · {cand_ram} GB · {cand_prec_tier}{sudo_lbl})"
        )
        prev_val = None
        prev_by = None
        prev_spec = None
    else:
        prev_val, _, _, prev_spec = _primary_score(category, reigning)
        prev_by = reigning.get("contributor", "@hiddendevj")
        prev_min_ram = int(reigning.get("min_ram_gb", reigning["ram_gb"]))
        if higher:
            delta_pct = round(((cand_val - prev_val) / max(1e-6, prev_val)) * 100.0, 2)
        else:
            delta_pct = round(((prev_val - cand_val) / max(1e-6, prev_val)) * 100.0, 2)

        beats_speed = delta_pct >= MIN_SPEED_IMPROVEMENT_PCT
        unlocks_lower_ram = cand_min_ram < prev_min_ram

        cand_metrics = cand.get("metrics") or {}
        prev_metrics = reigning.get("metrics") or {}
        cand_wired = cand_metrics.get("peak_wired_gb")
        prev_wired = prev_metrics.get("peak_wired_gb")
        wired_saved_gb = (
            float(prev_wired) - float(cand_wired)
            if isinstance(cand_wired, (int, float))
            and not isinstance(cand_wired, bool)
            and isinstance(prev_wired, (int, float))
            and not isinstance(prev_wired, bool)
            and float(prev_wired) > 0
            else 0.0
        )
        saves_wired_mem = (
            wired_saved_gb > 0
            and (wired_saved_gb >= 1.0 or (wired_saved_gb / float(prev_wired)) >= 0.05)
        )

        cand_ctx = extract_max_context_tokens(cand)
        prev_ctx = extract_max_context_tokens(reigning)
        expands_context = bool(cand_ctx is not None and prev_ctx is not None and cand_ctx > prev_ctx)

        is_cross_gen_v2 = cand_spec == "2.0" and prev_spec in ("1.0", "1.1")

        if beats_speed:
            beats_record = True
            verdict = f"NEW SPEED RECORD (+{delta_pct:.1f}% vs {prev_val:g} {unit} by {prev_by})"
        elif is_cross_gen_v2:
            # Cross-generation fairness: v2.0 5-task avg vs legacy v1.0 Peak / v1.1 avg.
            # Compare同桶 code_py first before falling back to SPEC_UPGRADE_ELIGIBLE.
            tg_by_task = cand_metrics.get("tg_by_task") if isinstance(cand_metrics.get("tg_by_task"), dict) else {}
            cand_code_py = tg_by_task.get("code_py")
            prev_task_map = prev_metrics.get("tg_by_task") if isinstance(prev_metrics.get("tg_by_task"), dict) else {}
            inc_code_ref = prev_task_map.get("code_py") if isinstance(prev_task_map.get("code_py"), (int, float)) else prev_val

            if (
                isinstance(cand_code_py, (int, float))
                and not isinstance(cand_code_py, bool)
                and float(inc_code_ref) > 0
            ):
                code_py_delta_pct = round(
                    ((float(cand_code_py) - float(inc_code_ref)) / max(1e-6, float(inc_code_ref))) * 100.0,
                    2,
                )

            if code_py_delta_pct is not None and code_py_delta_pct >= MIN_SPEED_IMPROVEMENT_PCT:
                beats_record = True
                delta_pct = code_py_delta_pct
                verdict = (
                    f"NEW SPEED RECORD (Cross-Spec code_py +{code_py_delta_pct:.1f}%: "
                    f"{float(cand_code_py):g} vs v{prev_spec} {float(inc_code_ref):g} {unit} by {prev_by})"
                )
            elif unlocks_lower_ram:
                beats_record = True
                verdict = f"NEW MEMORY RECORD (unlocks {cand_min_ram} GB Mac vs {prev_min_ram} GB)"
            elif saves_wired_mem and (code_py_delta_pct is None or code_py_delta_pct >= -2.0):
                beats_record = True
                verdict = (
                    f"NEW WIRED MEMORY RECORD (-{wired_saved_gb:.2f} GB Wired: "
                    f"{float(cand_wired):.2f} vs {float(prev_wired):.2f} GB by {prev_by})"
                )
            elif expands_context and (code_py_delta_pct is None or code_py_delta_pct >= -2.0):
                beats_record = True
                verdict = f"NEW CONTEXT RECORD (expands zero-swap context {prev_ctx} -> {cand_ctx} tokens)"
            else:
                beats_record = False
                spec_upgrade_eligible = True
                code_note = (
                    f", code_py {float(cand_code_py):g} {unit} [{code_py_delta_pct:+.1f}%]"
                    if code_py_delta_pct is not None and isinstance(cand_code_py, (int, float))
                    else ""
                )
                verdict = (
                    f"SPEC_UPGRADE_ELIGIBLE (v2.0 5-task avg {cand_val:g} {unit}{code_note} vs legacy "
                    f"v{prev_spec} {prev_val:g} {unit} by {prev_by}; queued for Lab same-caliber v2.0 re-verification)"
                )
        elif unlocks_lower_ram:
            beats_record = True
            verdict = f"NEW MEMORY RECORD (unlocks {cand_min_ram} GB Mac vs {prev_min_ram} GB)"
        elif saves_wired_mem and delta_pct >= -2.0:
            beats_record = True
            verdict = (
                f"NEW WIRED MEMORY RECORD (-{wired_saved_gb:.2f} GB Wired: "
                f"{float(cand_wired):.2f} vs {float(prev_wired):.2f} GB by {prev_by})"
            )
        elif expands_context and delta_pct >= -2.0:
            beats_record = True
            verdict = f"NEW CONTEXT RECORD (expands zero-swap context {prev_ctx} -> {cand_ctx} tokens)"
        else:
            beats_record = False
            verdict = (
                f"DOES NOT BEAT CURRENT RECORD ({cand_val:g} {unit} vs reigning {prev_val:g} {unit} "
                f"[{delta_pct:+.1f}%, >=5% required] by {prev_by})"
            )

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
