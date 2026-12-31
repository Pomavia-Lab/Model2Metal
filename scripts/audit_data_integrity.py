#!/usr/bin/env python3
"""Read-only Model2Metal repository data integrity audit guard (Batch A / T15 / T16).

Scans all active profiles (`models/*/*/profiles/*.yaml`) and machine ledgers (`machines/*.yaml`)
and reports structured counts covering:
- Protocol version distribution (`v1.0` / `v1.1` / `v2.0`) & preservation of the 37 `v1.0` recommendations
- 4-state swap contract compliance (`zero_swap`, `scoped_init_swap`, `scoped_experimental_swap`, `legacy_unstructured`)
- LLM `tg_avg_tok_s` coverage (flagging any missing `v1.1`/`v2.0` avg or peak-as-avg conflict)
- Ablation step metric & swapout honesty (detecting `swapouts: 0` contradicting non-zero `summary` or OOM)
- Machine ledger exact chassis & `mac_slug` coverage (`machines/*.yaml`)
- OS split tracking (`macos` < `min_macos`, e.g., `M4 Pro 24GB` `26.3.1` vs `26.4`)
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.hardware import normalize_chip_family
from model2metal.registry import find_repo_root
from model2metal.schema import classify_usability_tier

_VALID_CHASSIS_FAMILIES = frozenset({"Mac mini", "MacBook Air", "MacBook Pro", "Mac Studio", "iMac", "Mac Pro"})
_SWAP_SCOPE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,63}$")
_INIT_SWAP_SCOPE_RE = re.compile(r"^(?:stage1_|init_)[a-z0-9_.-]{1,56}$")


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_pos_num(v: Any) -> bool:
    return _is_num(v) and float(v) > 0.0


def _parse_ver_tuple(ver: Any) -> tuple[int, ...] | None:
    if ver is None:
        return None
    m = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", str(ver))
    if not m:
        return None
    parts = [int(m.group(1)), int(m.group(2) or 0)]
    if m.group(3) is not None:
        parts.append(int(m.group(3)))
    return tuple(parts)


def _ver_lt(a: Any, b: Any) -> bool:
    ta = _parse_ver_tuple(a)
    tb = _parse_ver_tuple(b)
    if ta is None or tb is None:
        return False
    w = max(len(ta), len(tb))
    return (ta + (0,) * (w - len(ta))) < (tb + (0,) * (w - len(tb)))


def _detect_primary_summary_swap_conflict(summary: str, declared_swaps: Any) -> str | None:
    """Return a conflict description if `declared_swaps == 0` contradicts primary clause of `summary`."""
    if not _is_num(declared_swaps) or float(declared_swaps) != 0.0:
        return None
    if not isinstance(summary, str) or not summary.strip():
        return None
    primary = summary.split(";", 1)[0]

    for pat in (
        r"\bswap(?:outs)?\s*=\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\b",
        r"\btriggers?\s+([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\s+swap(?:outs|s)?\b",
        r"\(\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\s+swap(?:outs|s)?\b",
        r"(?:,|w/)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\s+swap(?:outs|s)?\b",
    ):
        m = re.search(pat, primary, re.I)
        if m:
            num = float(m.group(1).replace(",", ""))
            if num > 0.0:
                return f"declared swapouts=0 contradicts primary summary '{m.group(0).strip()}'"

    # Flag OOM-on-host stock baselines claiming swapouts=0 (excluding parenthetical side notes like '(oMLX OOMs...)')
    if re.search(r"(?:->|requires\s+[0-9.]+\s*-\s*[0-9.]+\s*gb\s+wired[^)]*)\boom\b", primary, re.I):
        return "declared swapouts=0 on OOM-on-host baseline (use null for unmeasured host OOM)"
    return None


def audit_repository_integrity(repo_root: Path | str | None = None) -> dict[str, Any]:
    """Scan all profiles and machine ledgers in `repo_root` (read-only) and return structured integrity audit."""
    repo = Path(repo_root).resolve() if repo_root else find_repo_root(REPO_ROOT)

    total_profiles = 0
    active_profiles = 0
    superseded_profiles = 0

    spec_counts: Counter[str] = Counter()
    missing_bench_env_count = 0
    v1_0_recs_count = 0
    v1_0_recs_by_machine: Counter[str] = Counter()
    v1_0_forged_zero_swap: list[str] = []
    v2_0_missing_bench_env: list[str] = []

    swap_state_counts: Counter[str] = Counter()
    scoped_init_profiles: list[dict[str, Any]] = []
    scoped_experimental_profiles: list[dict[str, Any]] = []
    invalid_swap_profiles: list[str] = []

    llm_total_count = 0
    llm_missing_tg_avg_count = 0
    v1_1_or_v2_llm_missing_tg_avg: list[str] = []

    ablation_profiles_count = 0
    ablation_steps_total = 0
    ablation_peak_only_profiles_count = 0
    ablation_peak_only_steps_count = 0
    ablation_mixed_metric_conflicts: list[str] = []
    ablation_swap_conflicts: list[str] = []

    os_split_profiles: list[dict[str, Any]] = []
    m4_pro_24g_os_split_count = 0

    wan22_m4_16g_state: dict[str, Any] | None = None
    wan22_m6_16g_state: dict[str, Any] | None = None

    profile_paths = sorted((repo / "models").glob("*/*/profiles/*.yaml"))
    for pfile in profile_paths:
        rel = pfile.relative_to(repo).as_posix()
        category = pfile.parts[-4]
        slug = pfile.parts[-3]
        doc = yaml.safe_load(pfile.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            invalid_swap_profiles.append(f"{rel}: YAML root is not a mapping")
            continue

        total_profiles += 1
        status = str(doc.get("status") or "active").strip().lower()
        if status == "superseded":
            superseded_profiles += 1
            continue
        active_profiles += 1

        spec_ver = str(doc.get("bench_spec_version") or "1.0").strip()
        spec_counts[spec_ver] += 1

        fam = normalize_chip_family(str(doc.get("chip") or ""))
        ram_gb = int(doc["ram_gb"]) if _is_num(doc.get("ram_gb")) else 0
        mid = f"{fam}-{ram_gb}g" if fam and ram_gb > 0 else "unknown"

        benv = doc.get("bench_env")
        metrics = doc.get("metrics") if isinstance(doc.get("metrics"), dict) else {}
        ut = classify_usability_tier(category, doc)
        is_rec = bool(doc.get("recommended") is True or doc.get("tier_recommended") is True)

        if spec_ver == "1.0" and is_rec:
            v1_0_recs_count += 1
            v1_0_recs_by_machine[mid] += 1

        # 4-State Swap Contract Audit
        if benv is None:
            missing_bench_env_count += 1
            if spec_ver == "1.0":
                swap_state_counts["legacy_unstructured"] += 1
            elif spec_ver in ("2.0", "3.0"):
                v2_0_missing_bench_env.append(rel)
                invalid_swap_profiles.append(f"{rel}: v{spec_ver} profile missing bench_env")
            else:
                invalid_swap_profiles.append(f"{rel}: v{spec_ver} profile missing bench_env")
        elif not isinstance(benv, dict):
            invalid_swap_profiles.append(f"{rel}: bench_env is not a mapping")
        else:
            sw = benv.get("swapouts_delta")
            scope = benv.get("swap_scope")
            phase = benv.get("swap_phase")
            if sw is None:
                if spec_ver == "1.0":
                    swap_state_counts["legacy_unstructured"] += 1
                else:
                    if spec_ver in ("2.0", "3.0"):
                        v2_0_missing_bench_env.append(rel)
                    invalid_swap_profiles.append(f"{rel}: v{spec_ver} bench_env.swapouts_delta is null")
            elif not _is_num(sw) or float(sw) < 0.0:
                invalid_swap_profiles.append(f"{rel}: invalid bench_env.swapouts_delta={sw!r}")
            elif float(sw) == 0.0:
                if spec_ver == "1.0":
                    v1_0_forged_zero_swap.append(rel)
                if scope not in (None, "") or phase not in (None, ""):
                    invalid_swap_profiles.append(
                        f"{rel}: swapouts_delta==0 must not declare swap_scope={scope!r} / swap_phase={phase!r}"
                    )
                else:
                    swap_state_counts["zero_swap"] += 1
            else:
                scope_ok = isinstance(scope, str) and bool(_SWAP_SCOPE_RE.match(scope.strip()))
                if phase is not None:
                    # State 1B: scoped_init_swap (multi-stage image/video init-only swap, non-v2.0/v3.0, usable/smooth)
                    init_scope_ok = isinstance(scope, str) and bool(_INIT_SWAP_SCOPE_RE.match(scope.strip()))
                    if (
                        spec_ver not in ("2.0", "3.0")
                        and str(phase).strip() == "init_only"
                        and init_scope_ok
                        and category in ("image", "video")
                        and ut["tier"] in ("smooth", "usable")
                    ):
                        swap_state_counts["scoped_init_swap"] += 1
                        scoped_init_profiles.append(
                            {
                                "file": rel,
                                "slug": slug,
                                "profile_id": doc.get("profile_id"),
                                "swapouts_delta": int(sw),
                                "swap_scope": scope.strip(),
                                "swap_phase": "init_only",
                                "usability_tier": ut["tier"],
                            }
                        )
                    else:
                        invalid_swap_profiles.append(
                            f"{rel}: swapouts_delta={sw} violates State 1B init-only swap contract "
                            f"(spec={spec_ver}, cat={category}, tier={ut['tier']}, swap_scope={scope!r}, swap_phase={phase!r})"
                        )
                elif (
                    spec_ver not in ("2.0", "3.0")
                    and scope_ok
                    and ut["tier"] == "experimental"
                    and doc.get("recommended") is not True
                    and doc.get("tier_recommended") is not True
                    and doc.get("role_tag") != "daily-best"
                ):
                    swap_state_counts["scoped_experimental_swap"] += 1
                    scoped_experimental_profiles.append(
                        {
                            "file": rel,
                            "slug": slug,
                            "profile_id": doc.get("profile_id"),
                            "swapouts_delta": int(sw),
                            "swap_scope": scope.strip(),
                            "usability_tier": ut["tier"],
                        }
                    )
                else:
                    invalid_swap_profiles.append(
                        f"{rel}: swapouts_delta={sw} violates State 2 experimental contract "
                        f"(spec={spec_ver}, tier={ut['tier']}, rec={is_rec}, swap_scope={scope!r})"
                    )

        if slug == "wan2.2-t2v-a14b" and doc.get("profile_id") == "m4-16g-mlx3-4stage-480p-49f":
            wan22_m4_16g_state = {
                "file": rel,
                "usability_tier": ut["tier"],
                "recommended": doc.get("recommended"),
                "tier_recommended": doc.get("tier_recommended"),
                "swapouts_delta": benv.get("swapouts_delta") if isinstance(benv, dict) else None,
                "swap_scope": benv.get("swap_scope") if isinstance(benv, dict) else None,
            }
        elif slug == "wan2.2-t2v-a14b" and doc.get("profile_id") == "m6-16g-mlx3-4stage-480p-49f":
            wan22_m6_16g_state = {
                "file": rel,
                "usability_tier": ut["tier"],
                "recommended": doc.get("recommended"),
                "tier_recommended": doc.get("tier_recommended"),
                "swapouts_delta": benv.get("swapouts_delta") if isinstance(benv, dict) else None,
                "swap_scope": benv.get("swap_scope") if isinstance(benv, dict) else None,
                "swap_phase": benv.get("swap_phase") if isinstance(benv, dict) else None,
            }

        # LLM tg_avg_tok_s Honesty
        if category in ("llm", "vlm"):
            llm_total_count += 1
            has_avg = _is_pos_num(metrics.get("tg_avg_tok_s"))
            if not has_avg:
                llm_missing_tg_avg_count += 1
                if spec_ver in ("1.1", "2.0", "3.0"):
                    v1_1_or_v2_llm_missing_tg_avg.append(rel)

        # Ablation Steps Audit
        steps = doc.get("ablation_steps")
        if isinstance(steps, list) and steps:
            ablation_profiles_count += 1
            ablation_steps_total += len(steps)
            step_has_peak_only = False
            step_peak_count = 0
            for idx, st in enumerate(steps):
                if not isinstance(st, dict):
                    continue
                if category in ("llm", "vlm"):
                    has_s_avg = _is_pos_num(st.get("tg_avg_tok_s"))
                    has_s_peak = _is_pos_num(st.get("tg_peak_tok_s"))
                    if has_s_peak and not has_s_avg:
                        step_has_peak_only = True
                        step_peak_count += 1
                    if has_s_avg and not _is_pos_num(metrics.get("tg_avg_tok_s")):
                        ablation_mixed_metric_conflicts.append(
                            f"{rel}[{idx}]: step declares tg_avg_tok_s without profile-level tg_avg_tok_s"
                        )
                    if spec_ver in ("1.1", "2.0", "3.0") and has_s_peak and not has_s_avg:
                        ablation_mixed_metric_conflicts.append(
                            f"{rel}[{idx}]: v{spec_ver} step uses tg_peak_tok_s without tg_avg_tok_s"
                        )
                conflict = _detect_primary_summary_swap_conflict(str(st.get("summary") or ""), st.get("swapouts"))
                if conflict:
                    ablation_swap_conflicts.append(f"{rel}[{idx}]: {conflict}")
            if step_has_peak_only:
                ablation_peak_only_profiles_count += 1
                ablation_peak_only_steps_count += step_peak_count

        # OS Split Tracking (`macos` < `min_macos`)
        tested_os = doc.get("macos")
        min_os = doc.get("min_macos")
        if tested_os is not None and min_os is not None and _ver_lt(tested_os, min_os):
            os_split_profiles.append(
                {
                    "file": rel,
                    "machine_id": mid,
                    "tested_macos": str(tested_os),
                    "min_macos": str(min_os),
                }
            )
            if mid == "m4-pro-24g" and str(tested_os) == "26.3.1" and str(min_os) == "26.4":
                m4_pro_24g_os_split_count += 1

    # Machine Ledger Chassis Coverage
    machines_dir = repo / "machines"
    machine_files = sorted(machines_dir.glob("*.yaml")) if machines_dir.is_dir() else []
    machine_chassis_map: dict[str, dict[str, Any]] = {}
    machine_missing_chassis: list[str] = []
    for mf in machine_files:
        mdoc = yaml.safe_load(mf.read_text(encoding="utf-8"))
        if not isinstance(mdoc, dict):
            machine_missing_chassis.append(mf.name)
            continue
        mid = str(mdoc.get("machine_id") or mf.stem)
        chassis = mdoc.get("chassis")
        mac_slug = mdoc.get("mac_slug")
        hw_model = mdoc.get("hw_model")
        machine_chassis_map[mid] = {
            "chassis": chassis,
            "mac_slug": mac_slug,
            "hw_model": hw_model,
        }
        if chassis not in _VALID_CHASSIS_FAMILIES or not isinstance(mac_slug, str) or not mac_slug.strip():
            machine_missing_chassis.append(mf.name)

    errors: list[str] = []
    if v1_0_forged_zero_swap:
        errors.append(f"Forged swapouts_delta=0 on {len(v1_0_forged_zero_swap)} v1.0 profile(s): {v1_0_forged_zero_swap[:5]}")
    if v2_0_missing_bench_env:
        errors.append(f"Missing bench_env on {len(v2_0_missing_bench_env)} v2.0/v3.0 profile(s): {v2_0_missing_bench_env[:5]}")
    if invalid_swap_profiles:
        errors.append(f"Invalid 3-state swap contract on {len(invalid_swap_profiles)} profile(s): {invalid_swap_profiles[:5]}")
    if v1_1_or_v2_llm_missing_tg_avg:
        errors.append(
            f"Missing tg_avg_tok_s on {len(v1_1_or_v2_llm_missing_tg_avg)} v1.1/v2.0/v3.0 LLM profile(s): {v1_1_or_v2_llm_missing_tg_avg[:5]}"
        )
    if ablation_mixed_metric_conflicts:
        errors.append(
            f"Ablation metric conflicts ({len(ablation_mixed_metric_conflicts)}): {ablation_mixed_metric_conflicts[:5]}"
        )
    if ablation_swap_conflicts:
        errors.append(f"Ablation swapouts conflicts ({len(ablation_swap_conflicts)}): {ablation_swap_conflicts[:5]}")
    if machine_missing_chassis:
        errors.append(f"Machine ledger(s) missing chassis/mac_slug: {machine_missing_chassis}")

    # Repo-level preservation invariants (active on full Model2Metal repository)
    # 34 active v1.0 recommendations preserved (3 v1.0 Gemma-4 mlx-4bit profiles superseded under Batch 2B v2.1 Gate 2)
    if active_profiles >= 200:
        if v1_0_recs_count < 34:
            errors.append(f"v1.0 recommendation regression: expected >=34 preserved, got {v1_0_recs_count}")
        if m4_pro_24g_os_split_count < 14:
            errors.append(
                f"M4 Pro 24GB OS split regression: expected 14 profiles with macos=26.3.1 / min_macos=26.4, got {m4_pro_24g_os_split_count}"
            )
        if not wan22_m4_16g_state or (
            wan22_m4_16g_state["swapouts_delta"] != 11668
            or wan22_m4_16g_state["swap_scope"] != "stage1_umt5"
            or wan22_m4_16g_state["usability_tier"] != "experimental"
            or wan22_m4_16g_state["recommended"] is not False
            or wan22_m4_16g_state["tier_recommended"] is not False
        ):
            errors.append(f"Wan2.2 M4 16GB State 2 mismatch: {wan22_m4_16g_state}")
        if not wan22_m6_16g_state or (
            wan22_m6_16g_state["swapouts_delta"] != 44436
            or wan22_m6_16g_state["swap_scope"] != "stage1_umt5"
            or wan22_m6_16g_state["swap_phase"] != "init_only"
            or wan22_m6_16g_state["usability_tier"] != "usable"
            or wan22_m6_16g_state["tier_recommended"] is not True
        ):
            errors.append(f"Wan2.2 M6 16GB State 1B mismatch: {wan22_m6_16g_state}")

    return {
        "passed": len(errors) == 0,
        "repo_root": str(repo),
        "counts": {
            "total_profiles": total_profiles,
            "active_profiles": active_profiles,
            "superseded_profiles": superseded_profiles,
            "v1_0_profiles": spec_counts.get("1.0", 0),
            "v1_1_profiles": spec_counts.get("1.1", 0),
            "v2_0_profiles": spec_counts.get("2.0", 0),
            "v3_0_profiles": spec_counts.get("3.0", 0),
            "missing_bench_env_profiles": missing_bench_env_count,
            "v1_0_recommendations_preserved": v1_0_recs_count,
            "v1_0_recommendations_by_machine": dict(sorted(v1_0_recs_by_machine.items())),
            "v1_0_forged_zero_swap": len(v1_0_forged_zero_swap),
            "v2_0_missing_bench_env": len(v2_0_missing_bench_env),
            "swap_states": {
                "zero_swap": swap_state_counts.get("zero_swap", 0),
                "scoped_init_swap": swap_state_counts.get("scoped_init_swap", 0),
                "scoped_experimental_swap": swap_state_counts.get("scoped_experimental_swap", 0),
                "legacy_unstructured": swap_state_counts.get("legacy_unstructured", 0),
            },
            "invalid_swap_profiles": len(invalid_swap_profiles),
            "llm_total_profiles": llm_total_count,
            "llm_missing_tg_avg_tok_s": llm_missing_tg_avg_count,
            "v1_1_or_v2_llm_missing_tg_avg": len(v1_1_or_v2_llm_missing_tg_avg),
            "ablation_profiles": ablation_profiles_count,
            "ablation_steps_total": ablation_steps_total,
            "ablation_peak_only_profiles": ablation_peak_only_profiles_count,
            "ablation_peak_only_steps": ablation_peak_only_steps_count,
            "ablation_mixed_metric_conflicts": len(ablation_mixed_metric_conflicts),
            "ablation_swap_conflicts": len(ablation_swap_conflicts),
            "machine_ledgers_total": len(machine_files),
            "machine_chassis_covered": len(machine_files) - len(machine_missing_chassis),
            "machine_missing_chassis": len(machine_missing_chassis),
            "os_split_profiles": len(os_split_profiles),
            "m4_pro_24g_os_split": m4_pro_24g_os_split_count,
        },
        "scoped_init_profiles": scoped_init_profiles,
        "scoped_experimental_profiles": scoped_experimental_profiles,
        "wan22_m4_16g": wan22_m4_16g_state,
        "wan22_m6_16g": wan22_m6_16g_state,
        "machine_chassis_map": machine_chassis_map,
        "os_split_profiles": os_split_profiles,
        "details": {
            "v1_0_forged_zero_swap": v1_0_forged_zero_swap,
            "v2_0_missing_bench_env": v2_0_missing_bench_env,
            "invalid_swap_profiles": invalid_swap_profiles,
            "v1_1_or_v2_llm_missing_tg_avg": v1_1_or_v2_llm_missing_tg_avg,
            "ablation_mixed_metric_conflicts": ablation_mixed_metric_conflicts,
            "ablation_swap_conflicts": ablation_swap_conflicts,
            "machine_missing_chassis": machine_missing_chassis,
        },
        "errors": errors,
    }


def _print_human(report: dict[str, Any]) -> None:
    c = report["counts"]
    status = "PASS" if report["passed"] else "FAIL"
    print(f"=== Model2Metal Data Integrity Audit: {status} ===")
    print(
        f"Profiles      : {c['active_profiles']} active / {c['total_profiles']} total "
        f"(v1.0={c['v1_0_profiles']}, v1.1={c['v1_1_profiles']}, v2.0={c['v2_0_profiles']}, v3.0={c['v3_0_profiles']})"
    )
    print(
        f"v1.0 Legacy   : {c['missing_bench_env_profiles']} missing bench_env | "
        f"{c['v1_0_recommendations_preserved']} recs preserved ({c['v1_0_recommendations_by_machine']}) | "
        f"forged_zero={c['v1_0_forged_zero_swap']}"
    )
    sw = c["swap_states"]
    print(
        f"Swap 4-State  : zero_swap={sw['zero_swap']} | "
        f"scoped_init={sw['scoped_init_swap']} | "
        f"scoped_experimental={sw['scoped_experimental_swap']} | "
        f"legacy_unstructured={sw['legacy_unstructured']} | invalid={c['invalid_swap_profiles']}"
    )
    print(
        f"LLM Metrics   : {c['llm_total_profiles']} total | "
        f"missing tg_avg_tok_s={c['llm_missing_tg_avg_tok_s']} (v1.1/v2.0 missing={c['v1_1_or_v2_llm_missing_tg_avg']})"
    )
    print(
        f"Ablation      : {c['ablation_profiles']} profiles / {c['ablation_steps_total']} steps | "
        f"peak-only={c['ablation_peak_only_profiles']} profiles ({c['ablation_peak_only_steps']} steps) | "
        f"metric_conflicts={c['ablation_mixed_metric_conflicts']} | swap_conflicts={c['ablation_swap_conflicts']}"
    )
    print(
        f"Machines      : {c['machine_chassis_covered']}/{c['machine_ledgers_total']} exact chassis+mac_slug mapped"
    )
    print(
        f"OS Split      : {c['os_split_profiles']} total (M4 Pro 24GB 26.3.1 vs 26.4+: {c['m4_pro_24g_os_split']})"
    )
    for err in report["errors"]:
        print(f"  ERROR: {err}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only Model2Metal repository data integrity audit guard.")
    ap.add_argument("--repo", type=Path, default=None, help="Optional repository root override.")
    ap.add_argument("--json", action="store_true", help="Print structured JSON audit output.")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if any integrity error is detected.")
    args = ap.parse_args(argv)

    report = audit_repository_integrity(args.repo)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_human(report)

    if args.check and not report["passed"]:
        return 1
    return 0 if report["passed"] or not args.check else 1


if __name__ == "__main__":
    raise SystemExit(main())
