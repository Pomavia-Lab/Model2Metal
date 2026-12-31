#!/usr/bin/env python3
"""Model2Metal v3.0 offline audit & anti-false-green verification CLI (Gate #3).

Supports 5 orthogonal verification modes:
  --verify-wheel-parity           (B-15) Real offline wheel build + python -IB parity across all 391 profiles & hosts
  --verify-hw-isolation           (B-16) Verified-host isolation across all 13 machines & single-category queries
  --verify-priority-hw-invariance (B-18) Priority & usage-mode hardware invariance across 6 unverified hosts
  --verify-deploy-clamps          (B-12/B-20) All 199 LLM x 2 clamp-only-down, 12 oMLX, Splash, 6 sudo, B-20 replay
  --verify-v3-mixed-corpus        (B-26) Temp repo copy with 391 legacy + synthetic valid v3.0 4-modality + faults
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DEFAULT))

from model2metal import cli, mcp_server  # noqa: E402
from model2metal.certify import certify_profile  # noqa: E402
from model2metal.engines import (  # noqa: E402
    build_personalized_launch_cmd_with_info,
    clamp_splash_max_memory,
    decode_omlx_recipe,
    infer_engine_id,
    resolve_effective_omlx_settings_and_recipe,
)
from model2metal.hardware import normalize_chip_family  # noqa: E402
from model2metal.registry import (  # noqa: E402
    compute_profile_utility,
    find_repo_root,
    is_verified_host_tier,
    load_machine_ledgers,
    load_registry,
    recommend_top_picks_for_host,
    resolve_profile_quant_quality,
    validate_repository,
)
from model2metal.schema import (  # noqa: E402
    classify_multitask_headroom,
    classify_swap_state,
    compute_usable_context,
    evaluate_fidelity_from_resolved_qq,
    extract_server_ctx_limit_from_recipe_or_cmd,
    extract_splash_max_memory_mib,
    is_thinking_default_model,
    resolve_effective_execution_plan,
    validate_profile,
)

PRIVATE_KEYS = frozenset({"recipe", "flags", "notes", "launch_cmd", "engine", "quantization"})
ALL_PRIORITIES = ("balanced", "quality", "speed", "long-context", "coding-agent")
ALL_USAGE_MODES = ("copilot", "dedicated")
UNVERIFIED_HOSTS: tuple[tuple[str, int], ...] = (
    ("m3", 24),
    ("m3-pro", 18),
    ("m2", 16),
    ("m2-pro", 32),
    ("m3-max", 128),
    ("m3-max", 64),
)


def _scan_recursive_forbidden_keys(obj: Any, forbidden: frozenset[str], path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in forbidden:
                hits.append(f"{path}.{k}")
            hits.extend(_scan_recursive_forbidden_keys(v, forbidden, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_scan_recursive_forbidden_keys(item, forbidden, f"{path}[{idx}]"))
    return hits


def _round_opt(val: Any, digits: int = 4) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return round(float(val), digits)
    return val


def _extract_profile_derived_snapshot(rec: Any, p: dict[str, Any]) -> dict[str, Any]:
    ram = int(p["ram_gb"])
    resolved_qq = (
        p.get("public_resolved_quality")
        if p.get("_catalog_qq_resolved") is True
        else (p.get("_quant_quality") if isinstance(p.get("_quant_quality"), dict) else resolve_profile_quant_quality(rec.meta, p))
    )
    sw = classify_swap_state(p)
    ctx_info = compute_usable_context(p, rec.meta, resolved_qq, ram_gb=ram)
    hr = classify_multitask_headroom(p, ram, rec.category, target_ctx=ctx_info["usable_ctx"])
    fid = evaluate_fidelity_from_resolved_qq(rec.category, rec.meta, p, resolved_qq)
    thinking = is_thinking_default_model(rec.meta, p, resolved_qq)
    util_snap: dict[str, Any] = {}
    for um, prio in (("copilot", "balanced"), ("dedicated", "balanced"), ("copilot", "coding-agent")):
        u = compute_profile_utility(rec.category, rec.meta, p, ram_gb=ram, usage_mode=um, priority=prio)
        util_snap[f"{um}:{prio}"] = {
            "utility_score": _round_opt(u.get("utility_score"), 4),
            "eligible": bool(u.get("eligible")),
            "effective_headroom_tier": u.get("effective_headroom_tier"),
            "scored_effective_ctx": u.get("scored_effective_ctx"),
        }
    return {
        "bench_spec_version": str(p.get("bench_spec_version") or "1.0"),
        "swap_state": sw.get("state"),
        "usable_ctx": ctx_info.get("usable_ctx"),
        "copilot_usable_ctx": ctx_info.get("copilot_usable_ctx"),
        "quality_ctx_cap": ctx_info.get("quality_ctx_cap"),
        "quality_ctx_source": ctx_info.get("quality_ctx_source"),
        "ctx_tier": ctx_info.get("ctx_tier"),
        "recommended_max_input_tokens": ctx_info.get("recommended_max_input_tokens"),
        "headroom_tier": hr.get("headroom_tier"),
        "working_set_gib": _round_opt(hr.get("working_set_gib"), 4),
        "within_authorized_budget": bool(hr.get("within_authorized_budget")),
        "fidelity_status": fid.get("fidelity_status"),
        "fidelity_grade": fid.get("fidelity_grade"),
        "fidelity_factor": _round_opt(fid.get("fidelity_factor"), 4),
        "is_thinking": bool(thinking),
        "utility": util_snap,
    }


def _build_host_specs(repo: Path) -> list[dict[str, Any]]:
    ledgers = load_machine_ledgers(repo)
    specs: list[dict[str, Any]] = []
    for mid, doc in sorted(ledgers.items()):
        chip_fam = normalize_chip_family(str(doc.get("chip") or ""))
        ram_gb = int(doc.get("ram_gb") or 0)
        if not chip_fam or ram_gb <= 0:
            continue
        specs.append({
            "label": mid,
            "chip_family": chip_fam,
            "ram_gb": ram_gb,
            "gpu_cores": doc.get("gpu_cores"),
            "chassis": doc.get("chassis"),
            "mac_slug": doc.get("mac_slug"),
            "verified": True,
        })
    for chip_fam, ram_gb in (("m3", 24), ("m2", 16), ("m4-max", 128)):
        specs.append({
            "label": f"unverified-{chip_fam}-{ram_gb}g",
            "chip_family": chip_fam,
            "ram_gb": ram_gb,
            "gpu_cores": None,
            "chassis": None,
            "mac_slug": None,
            "verified": False,
        })
    return specs


def _collect_host_recommendation_matrix(records: list[Any], host_specs: list[dict[str, Any]]) -> dict[str, list[list[Any]]]:
    out: dict[str, list[list[Any]]] = {}
    for hs in host_specs:
        for prio in ALL_PRIORITIES:
            for um in ALL_USAGE_MODES:
                picks = recommend_top_picks_for_host(
                    records,
                    ram_gb=int(hs["ram_gb"]),
                    chip_family=hs["chip_family"],
                    priority=prio,
                    gpu_cores=hs["gpu_cores"],
                    chassis=hs["chassis"],
                    mac_slug=hs["mac_slug"],
                    usage_mode=um,
                )
                key = f"{hs['label']}|{prio}|{um}"
                out[key] = [
                    [
                        c.get("slot"),
                        c.get("slug"),
                        c.get("profile_id"),
                        c.get("hardware_match"),
                        c.get("headroom_tier"),
                        c.get("effective_ctx"),
                    ]
                    for c in picks
                ]
        # Also verify macOS 14.5 & 15.5 compatibility parity
        for os_ver in ("14.5", "15.5"):
            picks = recommend_top_picks_for_host(
                records,
                ram_gb=int(hs["ram_gb"]),
                chip_family=hs["chip_family"],
                priority="balanced",
                macos_version=os_ver,
                gpu_cores=hs["gpu_cores"],
                chassis=hs["chassis"],
                mac_slug=hs["mac_slug"],
                usage_mode="copilot",
            )
            key = f"{hs['label']}|macos-{os_ver}|copilot"
            out[key] = [
                [
                    c.get("slot"),
                    c.get("slug"),
                    c.get("profile_id"),
                    c.get("hardware_match"),
                    c.get("headroom_tier"),
                    c.get("effective_ctx"),
                ]
                for c in picks
            ]
    return out


_ISOLATED_WHEEL_SUBPROCESS_SCRIPT = r'''
import json
import pathlib
import sys

wheel_site = pathlib.Path(sys.argv[1]).resolve()
repo_to_strip = pathlib.Path(sys.argv[2]).resolve()
host_specs = json.loads(sys.argv[3])

# Strip any source-repo path so imports MUST come from wheel_site
cleaned = []
for p in sys.path:
    try:
        rp = pathlib.Path(p).resolve()
        if rp == repo_to_strip or repo_to_strip in rp.parents:
            continue
    except Exception:
        pass
    cleaned.append(p)
sys.path[:] = [str(wheel_site), *cleaned]

import model2metal
from model2metal.registry import compute_profile_utility, load_registry, recommend_top_picks_for_host
from model2metal.schema import (
    classify_multitask_headroom,
    classify_swap_state,
    compute_usable_context,
    evaluate_fidelity_from_resolved_qq,
    is_thinking_default_model,
)

mod_file = pathlib.Path(model2metal.__file__).resolve()
assert wheel_site in mod_file.parents, f"Imported model2metal from wrong location: {mod_file}"
assert (wheel_site / "model2metal" / "catalog.json").is_file(), "catalog.json missing in wheel_site"
assert not (wheel_site / "models").exists(), "models/ unexpectedly present in wheel_site"

records = load_registry()

def _round_opt(val, digits=4):
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return round(float(val), digits)
    return val

profiles_map = {}
v2_zero_swap_count = 0
for rec in records:
    for p in rec.profiles:
        assert p.get("_catalog_qq_resolved") is True, (rec.slug, p.get("profile_id"), "not from wheel catalog")
        assert "bench_env" not in p, (rec.slug, p.get("profile_id"), "bench_env leaked into wheel")
        ram = int(p["ram_gb"])
        resolved_qq = p.get("public_resolved_quality")
        sw = classify_swap_state(p)
        if str(p.get("bench_spec_version") or "1.0") == "2.0" and sw.get("state") == "zero_swap":
            v2_zero_swap_count += 1
        ctx_info = compute_usable_context(p, rec.meta, resolved_qq, ram_gb=ram)
        hr = classify_multitask_headroom(p, ram, rec.category, target_ctx=ctx_info["usable_ctx"])
        fid = evaluate_fidelity_from_resolved_qq(rec.category, rec.meta, p, resolved_qq)
        thinking = is_thinking_default_model(rec.meta, p, resolved_qq)
        util_snap = {}
        for um, prio in (("copilot", "balanced"), ("dedicated", "balanced"), ("copilot", "coding-agent")):
            u = compute_profile_utility(rec.category, rec.meta, p, ram_gb=ram, usage_mode=um, priority=prio)
            util_snap[f"{um}:{prio}"] = {
                "utility_score": _round_opt(u.get("utility_score"), 4),
                "eligible": bool(u.get("eligible")),
                "effective_headroom_tier": u.get("effective_headroom_tier"),
                "scored_effective_ctx": u.get("scored_effective_ctx"),
            }
        comp_key = f"{rec.slug}::{p['profile_id']}"
        assert comp_key not in profiles_map, f"Duplicate composite key: {comp_key}"
        profiles_map[comp_key] = {
            "bench_spec_version": str(p.get("bench_spec_version") or "1.0"),
            "swap_state": sw.get("state"),
            "usable_ctx": ctx_info.get("usable_ctx"),
            "copilot_usable_ctx": ctx_info.get("copilot_usable_ctx"),
            "quality_ctx_cap": ctx_info.get("quality_ctx_cap"),
            "quality_ctx_source": ctx_info.get("quality_ctx_source"),
            "ctx_tier": ctx_info.get("ctx_tier"),
            "recommended_max_input_tokens": ctx_info.get("recommended_max_input_tokens"),
            "headroom_tier": hr.get("headroom_tier"),
            "working_set_gib": _round_opt(hr.get("working_set_gib"), 4),
            "within_authorized_budget": bool(hr.get("within_authorized_budget")),
            "fidelity_status": fid.get("fidelity_status"),
            "fidelity_grade": fid.get("fidelity_grade"),
            "fidelity_factor": _round_opt(fid.get("fidelity_factor"), 4),
            "is_thinking": bool(thinking),
            "utility": util_snap,
        }

priorities = ("balanced", "quality", "speed", "long-context", "coding-agent")
usage_modes = ("copilot", "dedicated")
matrix = {}
for hs in host_specs:
    for prio in priorities:
        for um in usage_modes:
            picks = recommend_top_picks_for_host(
                records,
                ram_gb=int(hs["ram_gb"]),
                chip_family=hs["chip_family"],
                priority=prio,
                gpu_cores=hs["gpu_cores"],
                chassis=hs["chassis"],
                mac_slug=hs["mac_slug"],
                usage_mode=um,
            )
            key = f"{hs['label']}|{prio}|{um}"
            matrix[key] = [
                [
                    c.get("slot"),
                    c.get("slug"),
                    c.get("profile_id"),
                    c.get("hardware_match"),
                    c.get("headroom_tier"),
                    c.get("effective_ctx"),
                ]
                for c in picks
            ]
    for os_ver in ("14.5", "15.5"):
        picks = recommend_top_picks_for_host(
            records,
            ram_gb=int(hs["ram_gb"]),
            chip_family=hs["chip_family"],
            priority="balanced",
            macos_version=os_ver,
            gpu_cores=hs["gpu_cores"],
            chassis=hs["chassis"],
            mac_slug=hs["mac_slug"],
            usage_mode="copilot",
        )
        key = f"{hs['label']}|macos-{os_ver}|copilot"
        matrix[key] = [
            [
                c.get("slot"),
                c.get("slug"),
                c.get("profile_id"),
                c.get("hardware_match"),
                c.get("headroom_tier"),
                c.get("effective_ctx"),
            ]
            for c in picks
        ]

print(json.dumps({
    "model2metal_file": str(mod_file),
    "profile_count": len(profiles_map),
    "v2_zero_swap_count": v2_zero_swap_count,
    "profiles": profiles_map,
    "matrix": matrix,
}, ensure_ascii=False))
'''


def verify_wheel_parity(repo: Path) -> dict[str, Any]:
    """B-15: Real `uv build --wheel --offline` + isolated `python -IB` 391/391 + host-matrix + zero-private-key audit."""
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("`uv` binary not found in PATH; required for --verify-wheel-parity.")

    src_records = load_registry(repo)
    src_profiles: dict[str, dict[str, Any]] = {}
    src_v2_zero_swap = 0
    for rec in src_records:
        for p in rec.profiles:
            comp_key = f"{rec.slug}::{p['profile_id']}"
            assert comp_key not in src_profiles, f"Duplicate source composite key: {comp_key}"
            snap = _extract_profile_derived_snapshot(rec, p)
            if snap["bench_spec_version"] == "2.0" and snap["swap_state"] == "zero_swap":
                src_v2_zero_swap += 1
            src_profiles[comp_key] = snap

    assert len(src_profiles) >= 391, f"Expected >=391 active source profiles, got {len(src_profiles)}"
    assert src_v2_zero_swap >= 164, f"Expected >=164 v2.0 zero_swap profiles, got {src_v2_zero_swap}"

    host_specs = _build_host_specs(repo)
    src_matrix = _collect_host_recommendation_matrix(src_records, host_specs)

    with tempfile.TemporaryDirectory(prefix="m2m_wheel_parity_") as td:
        tmp = Path(td)
        src_copy = tmp / "src"
        src_copy.mkdir()
        for fname in ("pyproject.toml", "setup.py", "MANIFEST.in", "LICENSE", "README.md"):
            fp = repo / fname
            if fp.is_file():
                shutil.copy2(fp, src_copy / fname)
        for dname in ("model2metal", "models", "machines"):
            shutil.copytree(
                repo / dname,
                src_copy / dname,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
            )

        dist_dir = tmp / "dist"
        dist_dir.mkdir()
        build_proc = subprocess.run(
            [uv_bin, "build", "--wheel", "--offline", "--out-dir", str(dist_dir), str(src_copy)],
            capture_output=True,
            text=True,
            check=False,
        )
        if build_proc.returncode != 0:
            raise RuntimeError(
                f"uv build --wheel --offline failed (rc={build_proc.returncode}):\n"
                f"STDOUT:\n{build_proc.stdout}\nSTDERR:\n{build_proc.stderr}"
            )
        wheels = sorted(dist_dir.glob("model2metal-*.whl"))
        assert len(wheels) == 1, f"Expected 1 built wheel, found {wheels}"
        whl_path = wheels[0]

        wheel_site = tmp / "wheel_site"
        wheel_site.mkdir()
        with zipfile.ZipFile(whl_path, "r") as zf:
            zf.extractall(wheel_site)
            catalog_raw = zf.read("model2metal/catalog.json").decode("utf-8")

        catalog_data = json.loads(catalog_raw)
        private_hits: list[str] = []
        for r_idx, rec_doc in enumerate(catalog_data):
            for p_idx, prof_entry in enumerate(rec_doc.get("profiles") or []):
                private_hits.extend(
                    _scan_recursive_forbidden_keys(
                        prof_entry,
                        PRIVATE_KEYS | frozenset({"deploy_cmd"}),
                        f"$[{r_idx}].profiles[{p_idx}]",
                    )
                )
        assert private_hits == [], f"Forbidden private keys leaked into wheel catalog.json: {private_hits[:20]}"

        empty_cwd = tmp / "empty_cwd"
        empty_cwd.mkdir()
        clean_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSTARTUP")}
        sub = subprocess.run(
            [
                sys.executable,
                "-IB",
                "-c",
                _ISOLATED_WHEEL_SUBPROCESS_SCRIPT,
                str(wheel_site),
                str(repo.resolve()),
                json.dumps(host_specs, ensure_ascii=False),
            ],
            cwd=str(empty_cwd),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if sub.returncode != 0:
            raise RuntimeError(
                f"Isolated python -IB wheel audit failed (rc={sub.returncode}):\n"
                f"STDOUT:\n{sub.stdout}\nSTDERR:\n{sub.stderr}"
            )
        wheel_res = json.loads(sub.stdout)

    whl_profiles = wheel_res["profiles"]
    assert set(whl_profiles.keys()) == set(src_profiles.keys()), (
        f"Composite key set mismatch: only_src={set(src_profiles) - set(whl_profiles)}, "
        f"only_whl={set(whl_profiles) - set(src_profiles)}"
    )
    assert wheel_res["v2_zero_swap_count"] == src_v2_zero_swap, (
        f"v2.0 zero_swap restoration mismatch: wheel={wheel_res['v2_zero_swap_count']} vs src={src_v2_zero_swap}"
    )

    profile_mismatches: list[str] = []
    for k in sorted(src_profiles):
        if src_profiles[k] != whl_profiles[k]:
            diff_fields = [
                f"{fk}: src={src_profiles[k].get(fk)!r} vs whl={whl_profiles[k].get(fk)!r}"
                for fk in sorted(set(src_profiles[k]) | set(whl_profiles[k]))
                if src_profiles[k].get(fk) != whl_profiles[k].get(fk)
            ]
            profile_mismatches.append(f"{k} -> {'; '.join(diff_fields)}")
    assert not profile_mismatches, f"Wheel vs Source profile parity mismatches ({len(profile_mismatches)}):\n" + "\n".join(profile_mismatches[:15])

    whl_matrix = wheel_res["matrix"]
    matrix_mismatches: list[str] = []
    for mk in sorted(src_matrix):
        if src_matrix[mk] != whl_matrix.get(mk):
            matrix_mismatches.append(f"{mk}:\n  src={src_matrix[mk]}\n  whl={whl_matrix.get(mk)}")
    assert not matrix_mismatches, f"Wheel vs Source host-matrix parity mismatches ({len(matrix_mismatches)}):\n" + "\n".join(matrix_mismatches[:10])

    # B-15 negative checks:
    # 1. Source YAML containing `_catalog_qq_resolved: True` must be rejected by validate_profile
    sample_rec = src_records[0]
    forged_prof = copy.deepcopy(sample_rec.profiles[0])
    forged_prof["_catalog_qq_resolved"] = True
    forged_errs = validate_profile(forged_prof, sample_rec.category, Path("models/llm/demo/profiles/forged.yaml"))
    assert any("_catalog_qq_resolved" in e for e in forged_errs), f"Expected _catalog_qq_resolved rejection, got {forged_errs}"

    # 2. Wheel-like profile missing bench_env AND missing/invalid swap_state must NOT be classified zero_swap
    for bad_sw_prof in (
        {"bench_spec_version": "2.0", "_catalog_qq_resolved": True, "metrics": {}},
        {"bench_spec_version": "2.0", "_catalog_qq_resolved": True, "swap_state": "invalid", "metrics": {}},
    ):
        sw_res = classify_swap_state(bad_sw_prof)
        assert sw_res["state"] != "zero_swap", f"Missing/invalid swap_state misclassified as zero_swap: {sw_res}"

    return {
        "status": "PASS",
        "profiles_checked": len(src_profiles),
        "v2_zero_swap_restored": wheel_res["v2_zero_swap_count"],
        "host_matrix_queries_checked": len(src_matrix),
        "private_key_hits": 0,
    }


def verify_hw_isolation(repo: Path) -> dict[str, Any]:
    """B-16: Verified-host identity decoupled from candidate filtering across all 13 verified hosts."""
    ledgers = load_machine_ledgers(repo)
    assert len(ledgers) >= 13, f"Expected >=13 machine ledgers, got {len(ledgers)}"
    records = load_registry(repo)
    checks_run = 0

    for mid, doc in sorted(ledgers.items()):
        chip_fam = normalize_chip_family(str(doc.get("chip") or ""))
        ram_gb = int(doc.get("ram_gb") or 0)
        gpu_cores = doc.get("gpu_cores")
        chassis = doc.get("chassis")
        mac_slug = doc.get("mac_slug")

        # Verified identity MUST remain True regardless of filtered records subset
        assert is_verified_host_tier(
            chip_fam, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug, all_records=records, repo_root=repo
        ) is True, f"Full-records verified host failed: {mid}"
        for cat in ("llm", "vlm", "image", "video"):
            subset = [r for r in records if r.category == cat]
            assert is_verified_host_tier(
                chip_fam, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug, all_records=subset, repo_root=repo
            ) is True, f"Single-category ({cat}) verified host identity lost for {mid}"
        assert is_verified_host_tier(
            chip_fam, ram_gb, gpu_cores, chassis=chassis, mac_slug=mac_slug, all_records=[], repo_root=repo
        ) is True, f"Empty-records verified host identity lost for {mid}"

        for cat in (None, "llm", "vlm", "image", "video"):
            subset = [r for r in records if r.category == cat] if cat else records
            for um in ALL_USAGE_MODES:
                for prio in ALL_PRIORITIES:
                    for input_recs in (records, subset):
                        picks = recommend_top_picks_for_host(
                            input_recs,
                            ram_gb=ram_gb,
                            chip_family=chip_fam,
                            priority=prio,
                            gpu_cores=gpu_cores,
                            chassis=chassis,
                            mac_slug=mac_slug,
                            usage_mode=um,
                            category_filter=cat,
                        )
                        checks_run += 1
                        for card in picks:
                            assert card.get("hardware_match") != "reference", (
                                f"Reference profile leaked onto verified host {mid} "
                                f"(cat={cat}, um={um}, prio={prio}): {card}"
                            )

    # Explicit B-16 M4 24GB video isolation check (direct + filtered + MCP)
    vid_recs = [r for r in records if r.category == "video"]
    m4_vid_direct = recommend_top_picks_for_host(vid_recs, ram_gb=24, chip_family="m4", category_filter="video")
    m4_vid_full = recommend_top_picks_for_host(records, ram_gb=24, chip_family="m4", category_filter="video")
    m4_vid_mcp = mcp_server.call_tool_impl("m2m_recommend_models", {"ram_gb": 24, "chip": "m4", "category": "video"})
    assert m4_vid_direct == [], f"M4 24GB video (filtered) leaked reference: {m4_vid_direct}"
    assert m4_vid_full == [], f"M4 24GB video (full) leaked reference: {m4_vid_full}"
    assert m4_vid_mcp["top_picks"] == [], f"M4 24GB video (MCP) leaked reference: {m4_vid_mcp['top_picks']}"

    # Contrast: unverified M3 24GB video legally returns M6 24GB reference
    m3_vid = recommend_top_picks_for_host(vid_recs, ram_gb=24, chip_family="m3", category_filter="video")
    assert len(m3_vid) == 1 and m3_vid[0]["slot"] == "runnable_video" and m3_vid[0]["hardware_match"] == "reference", (
        f"Expected unverified M3 24GB to legally return reference video, got: {m3_vid}"
    )

    return {
        "status": "PASS",
        "verified_hosts_checked": len(ledgers),
        "isolation_queries_checked": checks_run,
        "m4_24g_video_top_picks": 0,
        "m3_24g_video_reference_profile": m3_vid[0]["profile_id"],
    }


def verify_priority_hw_invariance(repo: Path) -> dict[str, Any]:
    """B-18: 6 unverified hosts maintain 100% constant reference hardware across all priority x usage_mode."""
    records = load_registry(repo)
    modality_groups = {
        "llm_vlm": ("llm", "vlm"),
        "image": ("image",),
        "video": ("video",),
    }
    single_model_checks = 0
    host_combo_checks = 0

    for chip_fam, ram_gb in UNVERIFIED_HOSTS:
        assert is_verified_host_tier(chip_fam, ram_gb, all_records=records, repo_root=repo) is False, (
            f"Expected ({chip_fam}, {ram_gb}) to be unverified"
        )
        seen_modality_hw: dict[str, tuple[str, int]] = {}
        for prio in ALL_PRIORITIES:
            for um in ALL_USAGE_MODES:
                picks = recommend_top_picks_for_host(
                    records, ram_gb=ram_gb, chip_family=chip_fam, priority=prio, usage_mode=um
                )
                host_combo_checks += 1
                for mg_name, cats in modality_groups.items():
                    mg_cards = [c for c in picks if c.get("category") in cats]
                    if not mg_cards:
                        continue
                    brackets = {(normalize_chip_family(str(c["chip"])), int(c["ram_gb"])) for c in mg_cards}
                    assert len(brackets) == 1, (
                        f"Mixed hardware brackets within {mg_name} on ({chip_fam}, {ram_gb}, {prio}, {um}): {brackets}"
                    )
                    bracket = next(iter(brackets))
                    if mg_name in seen_modality_hw:
                        assert seen_modality_hw[mg_name] == bracket, (
                            f"Reference hardware jumped for {mg_name} on ({chip_fam}, {ram_gb}): "
                            f"{seen_modality_hw[mg_name]} -> {bracket} at ({prio}, {um})"
                        )
                    else:
                        seen_modality_hw[mg_name] = bracket

        # Single-model hardware bracket invariance across all priorities
        for rec in records:
            if rec.min_ram_gb > ram_gb:
                continue
            model_brackets: dict[str, tuple[str, int]] = {}
            for prio in ALL_PRIORITIES:
                profs = rec.recommended_profiles(
                    ram_gb=ram_gb, chip_family=chip_fam, priority=prio, usage_mode="copilot"
                )
                single_model_checks += 1
                if profs:
                    model_brackets[prio] = (normalize_chip_family(str(profs[0]["chip"])), int(profs[0]["ram_gb"]))
            if model_brackets:
                unique_b = set(model_brackets.values())
                assert len(unique_b) == 1, (
                    f"Single-model reference hardware jumped for {rec.slug} on ({chip_fam}, {ram_gb}): {model_brackets}"
                )

        # Anti-leapfrog check on M3 24GB: LLM anchor must stay on single nearest-bandwidth tier (m4:24)
        if (chip_fam, ram_gb) == ("m3", 24):
            assert seen_modality_hw.get("llm_vlm") == ("m4", 24), (
                f"Expected M3 24GB LLM anchor ('m4', 24), got {seen_modality_hw.get('llm_vlm')}"
            )

    return {
        "status": "PASS",
        "unverified_hosts_checked": len(UNVERIFIED_HOSTS),
        "host_combo_checks": host_combo_checks,
        "single_model_checks": single_model_checks,
    }


def verify_deploy_clamps(repo: Path) -> dict[str, Any]:
    """B-12 + B-20: 199 LLM x 2 clamp-only-down, Muse Spark -c 32768, 12 oMLX, Splash, 6 sudo, B-20 e2e replay."""
    records = load_registry(repo)
    llm_pairs = [(r, p) for r in records if r.category in ("llm", "vlm") for p in r.profiles]
    media_pairs = [(r, p) for r in records if r.category in ("image", "video") for p in r.profiles]
    assert len(llm_pairs) >= 199, f"Expected >=199 active LLM/VLM profiles, got {len(llm_pairs)}"

    with tempfile.TemporaryDirectory(prefix="m2m_deploy_clamps_") as td:
        tmp = Path(td)
        clamp_checks = 0
        omlx_checked = 0
        sudo_16g_checked = 0
        muse_spark_checked = 0
        splash_no_mem_checked = 0

        for rec, p in llm_pairs:
            ram = int(p["ram_gb"])
            recipe = p.get("recipe") if isinstance(p.get("recipe"), dict) else {}
            orig_launch = str(recipe.get("launch_cmd") or "")
            eid = infer_engine_id(str(p.get("engine") or ""), recipe)
            orig_ctx = extract_server_ctx_limit_from_recipe_or_cmd(orig_launch, recipe)
            orig_has_max_mem = bool(
                extract_splash_max_memory_mib(orig_launch, recipe)
                or (isinstance(recipe.get("flags"), dict) and recipe["flags"].get("max_memory"))
            )

            for um in ALL_USAGE_MODES:
                cmd, adjs = build_personalized_launch_cmd_with_info(
                    rec, p, tmp / rec.slug, usage_mode=um, ram_gb=ram
                )
                clamp_checks += 1
                assert "/path/to/" not in cmd, (rec.slug, p["profile_id"], um, cmd)
                new_ctx = extract_server_ctx_limit_from_recipe_or_cmd(cmd, None)
                if orig_ctx is not None and new_ctx is not None:
                    assert new_ctx <= orig_ctx, (
                        f"Expanded context window for {rec.slug}/{p['profile_id']} ({um}): {orig_ctx} -> {new_ctx}"
                    )
                if eid == "splash" and not orig_has_max_mem:
                    assert "--max-memory 18G" not in cmd, (
                        f"Injected bogus --max-memory 18G on {rec.slug}/{p['profile_id']} ({um}): {cmd}"
                    )
                    splash_no_mem_checked += 1
                if eid == "mlx-lm":
                    assert any(a.get("flag") == "context_window_unconstrained" for a in adjs), (
                        f"Expected context_window_unconstrained warning for mlx-lm {rec.slug}/{p['profile_id']}"
                    )

                # Muse Spark explicit -c 32768 must never be expanded upward
                if "muse-spark" in rec.slug and orig_ctx == 32768:
                    assert "-c 32768" in cmd, f"Muse Spark lost -c 32768 ({um}): {cmd}"
                    muse_spark_checked += 1

            # All pre-encoded oMLX recipes must preserve every extra key losslessly
            if recipe.get("omlx_recipe"):
                omlx_checked += 1
                orig_dict = decode_omlx_recipe(str(recipe["omlx_recipe"]))
                norm_flag_keys = set((recipe.get("flags") or {}).keys()) if isinstance(recipe.get("flags"), dict) else set()
                orig_omlx_ctx = orig_dict.get("max_context_window")
                for um in ALL_USAGE_MODES:
                    res = resolve_effective_omlx_settings_and_recipe(p, usage_mode=um, ram_gb=ram, meta=rec.meta)
                    redecoded = decode_omlx_recipe(res["omlx_recipe"])
                    for k, v in orig_dict.items():
                        if k == "max_context_window" or k in norm_flag_keys:
                            continue
                        assert res["settings"].get(k) == v, (
                            f"Lost oMLX key '{k}' in settings for {rec.slug}/{p['profile_id']} ({um})"
                        )
                        assert redecoded.get(k) == v, (
                            f"Lost oMLX key '{k}' in re-encoded omlx_recipe for {rec.slug}/{p['profile_id']} ({um})"
                        )
                    if isinstance(orig_omlx_ctx, int) and isinstance(res.get("effective_ctx"), int):
                        assert res["effective_ctx"] <= orig_omlx_ctx, (
                            f"oMLX max_context_window expanded on {rec.slug}/{p['profile_id']} ({um}): "
                            f"{orig_omlx_ctx} -> {res['effective_ctx']}"
                        )

            # 16GB / <=24GB sudo profiles rejected by default in BOTH copilot and dedicated
            if ram <= 24 and bool(p.get("requires_sudo")):
                sudo_16g_checked += 1
                for um in ALL_USAGE_MODES:
                    plan = resolve_effective_execution_plan(
                        rec.category, rec.meta, p, ram_gb=ram, requested_usage_mode=um
                    )
                    assert plan["eligible_for_requested_mode"] is False, (
                        f"<=24GB sudo profile unexpectedly eligible in {um}: {rec.slug}/{p['profile_id']}"
                    )

        assert clamp_checks >= 398, f"Expected >=398 LLM clamp checks, got {clamp_checks}"
        assert omlx_checked >= 12, f"Expected >=12 pre-encoded oMLX recipes checked, got {omlx_checked}"
        assert sudo_16g_checked >= 6, f"Expected >=6 16GB sudo profiles rejected, got {sudo_16g_checked}"
        assert muse_spark_checked >= 2, f"Expected Muse Spark -c 32768 checked in both modes, got {muse_spark_checked}"

        # Media profiles must always keep deploy_target_ctx=None
        for rec, p in media_pairs:
            ram = int(p["ram_gb"])
            for um in ALL_USAGE_MODES:
                plan = resolve_effective_execution_plan(
                    rec.category, rec.meta, p, ram_gb=ram, requested_usage_mode=um, allow_manual_fallback_ctx=True
                )
                assert plan["deploy_target_ctx"] is None, (rec.slug, p["profile_id"], um, plan)

        # Splash 0.96/0.93 safety cushion check
        cmd_ok, adj_ok = clamp_splash_max_memory(
            "splash serve --model demo/model:Q4 --max-memory 18G --port 8000", 18186
        )
        assert adj_ok is None and "--max-memory 18G" in cmd_ok
        cmd_tight, adj_tight = clamp_splash_max_memory(
            "splash serve --model demo/model:Q4 --max-memory 18G --port 8000", 17203
        )
        assert adj_tight is not None and "--max-memory 15872M" in cmd_tight

        # B-20 End-to-End `copilot -> solo_desktop` replay (recommend -> deploy_cmd -> cli deploy -> MCP download & setup)
        _verify_b20_e2e_replay(records, tmp)

    return {
        "status": "PASS",
        "llm_clamp_checks": clamp_checks,
        "omlx_recipes_preserved": omlx_checked,
        "sudo_16g_rejected": sudo_16g_checked,
        "muse_spark_32k_checks": muse_spark_checked,
        "splash_no_injected_18g_checks": splash_no_mem_checked,
        "b20_e2e_replay": "PASS",
    }


def _verify_b20_e2e_replay(records: list[Any], tmp: Path) -> None:
    """Replay a real `copilot -> solo_desktop` fallback through recommend -> deploy_cmd -> CLI -> MCP download & setup."""
    # Construct a controlled synthetic solo_desktop Splash 24GB record (ws=16.4 GiB in (15.8, 17.3], 64K, --max-memory 16800M)
    from model2metal.registry import ModelRecord

    solo_profile = {
        "profile_id": "m4-pro-24g-splash-solo-64k",
        "bench_spec_version": "3.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": "Apple M4 Pro (16-core GPU)",
        "gpu_cores": 16,
        "ram_gb": 24,
        "min_ram_gb": 24,
        "macos": "27.2.1",
        "min_macos": "26.4",
        "min_chip": "m3",
        "requires_sudo": False,
        "engine": "Splash v1.8.0",
        "quantization": "GGUF UD-Q4_K_M",
        "precision_tier": "4bit",
        "max_zero_swap_ctx": 65536,
        "disk_gb": 16.0,
        "mode": "pure-ram",
        "recommended": False,
        "tier_recommended": True,
        "role_tag": "daily-best",
        "contributor": "@pomavia",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-31",
        "bench_env": {
            "timing_source": "client_sse_usage",
            "sampling": "temp=0.0",
            "tasks": ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"],
            "max_tokens": 384,
            "cold_cache_violations": 0,
            "swapouts_delta": 0,
            "thermal_state": "nominal",
            "tested_server_ctx_limit": 65536,
            "tested_max_memory_mib": 16800,
        },
        "metrics": {
            "tg_avg_tok_s": 58.0,
            "tg_median_tok_s": 57.5,
            "tg_peak_tok_s": 63.0,
            "tg_peak_task": "code_py",
            "tg_by_task": {"code_py": 63.0, "code_rust": 60.0, "math_reason": 57.5, "structured_json": 56.5, "prose_en": 53.0},
            "pp_4k_tok_s": 720.0,
            "tg_4k_tok_s": 58.0,
            "ttft_4k_s": 5.7,
            "ws_stage1_gib": 16.0,
            "ws_4k_gib": 16.1,
            "pp_32k_tok_s": 650.0,
            "tg_32k_tok_s": 52.0,
            "ttft_32k_s": 28.0,
            "ws_32k_gib": 16.2,
            "ttft_warm_32k_ms": 900,
            "warm_prompt_tokens_32k": 31000,
            "warm_cached_tokens_32k": 28000,
            "pp_64k_tok_s": 610.0,
            "tg_64k_tok_s": 48.0,
            "ttft_64k_s": 55.0,
            "ws_64k_gib": 16.4,
            "ttft_warm_64k_ms": 1400,
            "warm_prompt_tokens_64k": 62000,
            "warm_cached_tokens_64k": 56000,
            "peak_wired_gb": 18.6,
            "effective_working_set_gib": 16.4,
        },
        "quality_check": {"passed": True, "summary": "3/3 pass"},
        "recipe": {
            "launch_cmd": "splash serve --model unsloth/SoloDemo-GGUF:UD-Q4_K_M --max-context 65536 --max-memory 16800M --host 127.0.0.1 --port 8000",
        },
    }
    solo_meta = {
        "slug": "solo-demo-35b",
        "name": "SoloDemo-35B",
        "category": "llm",
        "family": "Demo",
        "params": "35B",
        "source_repo": "unsloth/SoloDemo-GGUF",
        "license": "Apache-2.0",
        "min_ram_gb": 24,
        "summary": "Synthetic B-20 solo_desktop replay test model.",
        "aa_score": 40,
        "long_ctx_quality": {
            "verified_max_ctx": 65536,
            "suite_version": "1.0",
            "summary": "Verified 64K long-context needle & coherence pass.",
        },
        "quant_quality": {
            "variants": {
                "ud-q4-k-m": {
                    "hf_repo": "unsloth/SoloDemo-GGUF",
                    "quantization": "UD-Q4_K_M",
                    "precision_tier": "4bit",
                    "quality_eval_version": "2.1",
                    "passed": True,
                    "recovery_pct": 98.0,
                    "min_dim_recovery_pct": 94.0,
                    "kld_4domain": 0.02,
                    "ref_kind": "local_bf16",
                }
            }
        },
    }
    qq = resolve_profile_quant_quality(solo_meta, solo_profile)
    solo_profile["_quant_quality"] = qq
    solo_profile["quant_quality"] = qq
    solo_rec = ModelRecord(
        slug="solo-demo-35b",
        category="llm",
        meta=solo_meta,
        profiles=[solo_profile],
        path=tmp / "solo-demo-35b",
    )

    picks = recommend_top_picks_for_host(
        [solo_rec],
        ram_gb=24,
        chip_family="m4-pro",
        macos_version="27.2.1",
        usage_mode="copilot",
    )
    assert picks, "Expected B-20 solo_desktop fallback card under copilot mode"
    card = picks[0]
    assert card["requested_usage_mode"] == "copilot", card
    assert card["headroom_tier"] == "solo_desktop", card
    assert card["fallback_from_copilot"] is True, card
    assert card["effective_ctx"] == 65536, card
    deploy_cmd = str(card.get("deploy_cmd") or "")
    assert "--usage-mode copilot" in deploy_cmd, deploy_cmd
    assert "--headroom-tier solo_desktop" in deploy_cmd, deploy_cmd
    assert f"--profile {solo_profile['profile_id']}" in deploy_cmd, deploy_cmd
    assert "--usage-mode dedicated" not in deploy_cmd, deploy_cmd

    # Replay via CLI `m2m deploy` with `--recipe-file` (no API key needed) + MCP `m2m_download_model` & `m2m_setup_optimized_runner`
    recipe_envelope = {
        "slug": "solo-demo-35b",
        "profiles": [{
            **solo_profile,
            "category": "llm",
            "name": "SoloDemo-35B",
            "source_repo": "unsloth/SoloDemo-GGUF",
            "license": "Apache-2.0",
            "summary": "Synthetic B-20 solo_desktop replay test model.",
        }],
    }
    recipe_json_path = tmp / "solo_recipe.json"
    recipe_json_path.write_text(json.dumps(recipe_envelope, ensure_ascii=False), encoding="utf-8")

    # Parse args from deploy_cmd (skip leading `m2m`)
    cmd_tokens = shlex.split(deploy_cmd)
    assert cmd_tokens[0] == "m2m" and cmd_tokens[1] == "deploy", cmd_tokens
    cli_argv = [
        *cmd_tokens[1:],
        "--chip", "m4-pro",
        "--ram", "24",
        "--macos", "27.2.1",
        "--recipe-file", str(recipe_json_path),
        "--dest", str(tmp / "b20_cli_dest"),
        "--dry-run",
    ]
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = cli.main(cli_argv)
    assert rc == 0, f"B-20 CLI replay failed (rc={rc}): stderr={err_buf.getvalue()}"
    cli_payload = json.loads(out_buf.getvalue())
    assert cli_payload["requested_usage_mode"] == "copilot", cli_payload
    assert cli_payload["headroom_tier"] == "solo_desktop", cli_payload
    assert cli_payload["fallback_from_copilot"] is True, cli_payload
    assert "--max-context 65536" in cli_payload["launch_cmd"], cli_payload["launch_cmd"]
    assert "--max-memory 16800M" in cli_payload["launch_cmd"], cli_payload["launch_cmd"]
    assert any(a.get("flag") == "headroom_tier_fallback" for a in cli_payload["runtime_adjustments"]), cli_payload
    assert "headroom_tier_fallback" in err_buf.getvalue(), err_buf.getvalue()

    # Replay via MCP `m2m_download_model` and `m2m_setup_optimized_runner` (also verifies L2271 KeyError fix!)
    setup_dir = tmp / "b20_mcp_dest"
    dl_res = mcp_server.call_tool_impl(
        "m2m_download_model",
        {
            "slug": "solo-demo-35b",
            "profile_id": solo_profile["profile_id"],
            "dest_dir": str(setup_dir),
            "chip": "m4-pro",
            "ram_gb": 24,
            "macos_version": "27.2.1",
            "usage_mode": "copilot",
            "profile_override": recipe_envelope,
            "execute": False,
        },
    )
    assert dl_res["requested_usage_mode"] == "copilot" and dl_res["headroom_tier"] == "solo_desktop"
    assert dl_res["fallback_from_copilot"] is True
    assert "--max-memory 16800M" in dl_res["launch_cmd"]
    assert any(a.get("flag") == "headroom_tier_fallback" for a in dl_res["runtime_adjustments"])

    setup_res = mcp_server.call_tool_impl(
        "m2m_setup_optimized_runner",
        {
            "slug": "solo-demo-35b",
            "profile_id": solo_profile["profile_id"],
            "model_dir": str(setup_dir),
            "chip": "m4-pro",
            "ram_gb": 24,
            "macos_version": "27.2.1",
            "usage_mode": "copilot",
            "profile_override": recipe_envelope,
        },
    )
    assert setup_res["requested_usage_mode"] == "copilot" and setup_res["headroom_tier"] == "solo_desktop"
    assert setup_res["fallback_from_copilot"] is True
    assert "--max-memory 16800M" in setup_res["launch_cmd"]
    assert any(a.get("flag") == "headroom_tier_fallback" for a in setup_res["runtime_adjustments"])
    runner_txt = Path(setup_res["run_script"]).read_text(encoding="utf-8")
    assert "[Headroom Warning]" in runner_txt and "--max-memory 16800M" in runner_txt

    # Verify requires_sudo profile is strictly rejected under usage_mode="copilot"
    sudo_rec = next(r for r in records if any(int(p["ram_gb"]) <= 24 and p.get("requires_sudo") for p in r.profiles))
    sudo_prof = next(p for p in sudo_rec.profiles if int(p["ram_gb"]) <= 24 and p.get("requires_sudo"))
    try:
        mcp_server.call_tool_impl(
            "m2m_setup_optimized_runner",
            {
                "slug": sudo_rec.slug,
                "profile_id": sudo_prof["profile_id"],
                "model_dir": str(tmp / "sudo_reject"),
                "chip": normalize_chip_family(str(sudo_prof["chip"])),
                "ram_gb": int(sudo_prof["ram_gb"]),
                "macos_version": "27.2.1",
                "usage_mode": "copilot",
                "profile_override": {"slug": sudo_rec.slug, "profiles": [sudo_prof]},
            },
        )
    except mcp_server.RecipeError as exc:
        assert exc.code == "incompatible_usage_mode", exc
    else:
        raise AssertionError("Expected requires_sudo profile to be rejected in copilot mode")


def _write_v3_evidence_bundle(profile_yaml_path: Path, report_doc: dict[str, Any], jsonl_rows: list[dict[str, Any]]) -> str:
    """Write sanitized .jsonl and matching .report.json next to profile YAML, returning evidence_sha256."""
    jsonl_path = profile_yaml_path.with_suffix(".jsonl")
    report_path = profile_yaml_path.with_suffix(".report.json")
    raw_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in jsonl_rows) + "\n").encode("utf-8")
    sha = hashlib.sha256(raw_bytes).hexdigest()
    jsonl_path.write_bytes(raw_bytes)
    rep = copy.deepcopy(report_doc)
    rep["evidence_sha256"] = sha
    report_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return sha


def _make_v3_llm_bundle(
    profile_id: str,
    *,
    slug: str,
    category: str = "llm",
    engine: str = "Splash v1.8.0",
    quantization: str = "GGUF UD-Q4_K_M",
    precision_tier: str = "4bit",
    role_tag: str = "daily-best",
    tier_recommended: bool = True,
    recommended: bool = False,
    max_ctx: int = 65536,
    recipe_ctx: int = 65536,
    max_mem_mib: int = 15200,
    tg_avg: float = 62.0,
    ws_stage1: float = 13.8,
    ws_tiers: dict[int, float] | None = None,
    include_16k: bool = False,
    launch_cmd: str | None = None,
    usable_ctx: int | None = None,
    copilot_usable_ctx: int | None = None,
    ctx_tier: str | None = None,
    headroom_tier: str = "copilot",
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    tiers = [4096]
    if include_16k or max_ctx == 16384:
        tiers.append(16384)
    if max_ctx >= 32768:
        tiers.append(32768)
    if max_ctx >= 65536:
        tiers.append(65536)
    if max_ctx >= 131072:
        tiers.append(131072)

    ws_map = ws_tiers or {4096: ws_stage1 + 0.2, 16384: ws_stage1 + 0.5, 32768: ws_stage1 + 0.8, 65536: ws_stage1 + 1.2, 131072: ws_stage1 + 2.4}
    eff_ws = max([ws_stage1] + [ws_map[c] for c in tiers])
    stock_tg = round(tg_avg / 1.65, 2)
    ctrl_tg = round(tg_avg / 1.35, 2)
    tg_by_task = {
        "code_py": round(tg_avg + 3.0, 1),
        "code_rust": round(tg_avg + 1.5, 1),
        "math_reason": round(tg_avg, 1),
        "structured_json": round(tg_avg - 1.5, 1),
        "prose_en": round(tg_avg - 3.0, 1),
    }

    metrics: dict[str, Any] = {
        "tg_avg_tok_s": tg_avg,
        "tg_median_tok_s": tg_avg,
        "tg_peak_tok_s": tg_by_task["code_py"],
        "tg_peak_task": "code_py",
        "tg_by_task": tg_by_task,
        "ws_stage1_gib": round(ws_stage1, 2),
        "effective_working_set_gib": round(eff_ws, 2),
        "peak_wired_gb": round(eff_ws + 2.2, 2),
        "tg_batch4_tok_s": round(tg_avg * 1.4, 1),
        "speedup_vs_stock": round(tg_avg / stock_tg, 2),
        "speedup_vs_controlled": round(tg_avg / ctrl_tg, 2),
    }

    context_curve: dict[str, Any] = {}
    jsonl_rows: list[dict[str, Any]] = []
    for tname, tval in tg_by_task.items():
        jsonl_rows.append({
            "phase": "stage1_task",
            "task": tname,
            "prompt_tokens": 128,
            "completion_tokens": 384,
            "tg_tok_s": tval,
            "ttft_s": 0.18,
            "ttfa_s": 0.18,
            "swapouts_delta": 0,
        })

    for c in tiers:
        tag = f"{c // 1024}k"
        pp_val = round(max(320.0, 740.0 - (c / 1024) * 1.8), 1)
        tg_val = round(max(26.0, tg_avg - (c / 1024) * 0.12), 1)
        ttft_val = round(min(28.0 if c <= 32768 else 55.0, c / pp_val), 2)
        ws_val = round(ws_map[c], 2)
        metrics[f"pp_{tag}_tok_s"] = pp_val
        metrics[f"tg_{tag}_tok_s"] = tg_val
        metrics[f"ttft_{tag}_s"] = ttft_val
        metrics[f"ws_{tag}_gib"] = ws_val

        reserve = 512 if c >= 65536 else (384 if c >= 32768 else (224 if c >= 16384 else 128))
        eff_target = min(c, recipe_ctx - reserve) if c >= recipe_ctx else c
        tier_entry: dict[str, Any] = {
            "nominal_target_tokens": c,
            "initial_effective_prompt_target": eff_target,
            "effective_prompt_target": eff_target,
            "prompt_tokens": eff_target,
            "pp_tok_s": pp_val,
            "tg_tok_s": tg_val,
            "ttft_s": ttft_val,
            "ws_gib": ws_val,
            "effective_working_set_gib": ws_val,
            "peak_wired_gb": round(ws_val + 2.2, 2),
            "swapouts_delta": 0,
        }
        if c >= 16384:
            warm_prompt = int(eff_target * 0.96)
            warm_cached = int(warm_prompt * 0.92)
            warm_ms = 650 if c == 16384 else (900 if c == 32768 else (1200 if c == 65536 else 1500))
            metrics[f"ttft_warm_{tag}_ms"] = warm_ms
            metrics[f"warm_prompt_tokens_{tag}"] = warm_prompt
            metrics[f"warm_cached_tokens_{tag}"] = warm_cached
            tier_entry["ttft_warm_ms"] = warm_ms
            tier_entry["warm_prompt_tokens"] = warm_prompt
            tier_entry["warm_cached_tokens"] = warm_cached
        context_curve[str(c)] = tier_entry
        jsonl_rows.append({"phase": "context_curve", "target_ctx": c, **tier_entry})

    cmd_str = launch_cmd or (
        f"splash serve --model unsloth/{slug}-GGUF:UD-Q4_K_M --max-context {recipe_ctx} "
        f"--max-memory {max_mem_mib}M --host 127.0.0.1 --port 8000"
    )
    eff_usable = usable_ctx if usable_ctx is not None else max_ctx
    eff_cop = copilot_usable_ctx
    eff_ctx_tier = ctx_tier or (
        "L1_constrained_16k"
        if 16384 <= eff_usable < 32768
        else (
            "L2_office_agent_32k"
            if eff_usable < 65536
            else ("L3_deep_prod_64k_128k" if eff_usable < 262144 else "L4_workstation_256k_plus")
        )
    )
    rec_input = max(1024, eff_usable - 2048)

    bench_env = {
        "timing_source": "client_sse_usage",
        "sampling": "temp=0.0",
        "tasks": ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"],
        "max_tokens": 384,
        "prompt_token_tolerance_pct": 1.0,
        "cold_cache_violations": 0,
        "swapouts_delta": 0,
        "thermal_state": "nominal",
        "tested_server_ctx_limit": recipe_ctx,
        "tested_max_memory_mib": max_mem_mib,
    }
    prof = {
        "profile_id": profile_id,
        "bench_spec_version": "3.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": "Apple M4 Pro (16-core GPU)",
        "gpu_cores": 16,
        "ram_gb": 24,
        "min_ram_gb": 24,
        "macos": "27.2.1",
        "min_macos": "26.4",
        "min_chip": "m3",
        "requires_sudo": False,
        "engine": engine,
        "quantization": quantization,
        "precision_tier": precision_tier,
        "max_zero_swap_ctx": max_ctx,
        "usable_ctx": eff_usable,
        "copilot_usable_ctx": eff_cop,
        "quality_ctx_cap": None,
        "quality_ctx_source": "verified",
        "recommended_max_input_tokens": rec_input,
        "ctx_tier": eff_ctx_tier,
        "headroom_tier": headroom_tier,
        "disk_gb": 15.0,
        "mode": "pure-ram",
        "recommended": recommended,
        "tier_recommended": tier_recommended,
        "role_tag": role_tag,
        "contributor": "@pomavia",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-31",
        "bottleneck_audit": "Compared Splash v1.8.0, oMLX 0.8.6rc2, and llama.cpp on same M4 Pro 24GB; memory bandwidth bound.",
        "bench_env": bench_env,
        "metrics": metrics,
        "baselines": {
            "stock": {
                "tg_avg_tok_s": stock_tg,
                "pp_4k_tok_s": 420.0,
                "peak_wired_gb": 17.0,
                "source": "llama.cpp stock Q4_K_M on same M4 Pro 24GB",
            },
            "controlled": {
                "tg_avg_tok_s": ctrl_tg,
                "pp_4k_tok_s": 510.0,
                "peak_wired_gb": 16.5,
                "source": "Splash v1.8.0 stock without speculative tuning",
            },
        },
        "quality_check": {
            "passed": True,
            "summary": "5-task deterministic & zero-loop checks passed with swapouts_delta=0.",
        },
        "recipe": {
            "launch_cmd": cmd_str,
        },
    }
    report_doc = {
        "bench_spec_version": "3.0",
        "mode": "full",
        "evidence_tier": "lab-audited",
        "category": category,
        "slug": slug,
        "profile_id": profile_id,
        "chip": prof["chip"],
        "ram_gb": 24,
        "max_zero_swap_ctx": max_ctx,
        "tested_server_ctx_limit": recipe_ctx,
        "tested_max_memory_mib": max_mem_mib,
        "bench_env": bench_env,
        "metrics": metrics,
        "context_curve": context_curve,
        "quality_check": prof["quality_check"],
    }
    return prof, report_doc, jsonl_rows


def _make_v3_media_bundle(
    profile_id: str,
    *,
    slug: str,
    category: str,
    timing_mode: str,
    gen_s: float,
    cold_e2e_s: float,
    warm_gen_s: float | None,
    ws_gib: float,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    stock_s = round(gen_s * 2.1, 2)
    ctrl_s = round(gen_s * 1.45, 2)
    metrics: dict[str, Any] = {
        "resolution": "1024x1024" if category == "image" else "832x480 (49f)",
        "steps": 4 if category == "image" else 8,
        "gen_s": gen_s,
        "cold_e2e_s": cold_e2e_s,
        "effective_working_set_gib": ws_gib,
        "peak_wired_gb": round(ws_gib + 1.8, 2),
        "speedup_vs_stock": round(stock_s / gen_s, 2),
        "speedup_vs_controlled": round(ctrl_s / gen_s, 2),
    }
    if warm_gen_s is not None:
        metrics["warm_gen_s"] = warm_gen_s
    bench_env = {
        "timing_source": "wall_clock_subprocess",
        "runs": 2,
        "seed": 42,
        "swapouts_delta": 0,
        "thermal_state": "nominal",
        "cold_cache_violations": 0,
    }
    prof = {
        "profile_id": profile_id,
        "bench_spec_version": "3.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "timing_mode": timing_mode,
        "chip": "Apple M4 Pro (16-core GPU)",
        "gpu_cores": 16,
        "ram_gb": 24,
        "min_ram_gb": 24,
        "macos": "27.2.1",
        "min_macos": "15.0",
        "min_chip": "m1",
        "requires_sudo": False,
        "engine": "mflux 0.12.0" if category == "image" else "mlx-video 0.4.0",
        "quantization": "MLX 4-bit",
        "precision_tier": "4bit",
        "usable_ctx": None,
        "copilot_usable_ctx": None,
        "quality_ctx_cap": None,
        "quality_ctx_source": None,
        "recommended_max_input_tokens": None,
        "ctx_tier": None,
        "headroom_tier": "copilot",
        "disk_gb": 10.0,
        "mode": "pure-ram",
        "recommended": False,
        "tier_recommended": True,
        "role_tag": "daily-best",
        "contributor": "@pomavia",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-31",
        "bottleneck_audit": "Compared mflux, Draw Things CLI, and PyTorch MPS on M4 Pro 24GB; FP16 GEMM compute bound.",
        "bench_env": bench_env,
        "metrics": metrics,
        "baselines": {
            "stock": {
                "timing_mode": timing_mode,
                "gen_s": stock_s,
                "peak_wired_gb": round(ws_gib + 3.5, 2),
                "source": "PyTorch MPS BF16 baseline on same M4 Pro 24GB",
            },
            "controlled": {
                "timing_mode": timing_mode,
                "gen_s": ctrl_s,
                "peak_wired_gb": round(ws_gib + 2.2, 2),
                "source": "Stock 4-bit single-stage without cache fusion on same M4 Pro 24GB",
            },
        },
        "quality_check": {
            "passed": True,
            "summary": "Deterministic pixel/frame integrity & SSIM check passed with swapouts_delta=0.",
        },
        "recipe": {
            "launch_cmd": f"mflux-generate --model {slug} --quantize 4 --steps 4 --prompt 'demo'"
            if category == "image"
            else f"python3 -m model2metal.runners.wan_mlx_24gb --model-dir /tmp/{slug} --prompt 'demo'",
        },
    }
    jsonl_rows = [
        {"phase": "media_run", "run": 1, "cold_e2e_s": cold_e2e_s, "effective_working_set_gib": ws_gib, "swapouts_delta": 0},
        {"phase": "media_run", "run": 2, "warm_gen_s": warm_gen_s or cold_e2e_s, "effective_working_set_gib": ws_gib, "swapouts_delta": 0},
    ]
    report_doc = {
        "bench_spec_version": "3.0",
        "mode": "full",
        "evidence_tier": "lab-audited",
        "category": category,
        "slug": slug,
        "profile_id": profile_id,
        "timing_mode": timing_mode,
        "chip": prof["chip"],
        "ram_gb": 24,
        "bench_env": bench_env,
        "metrics": metrics,
        "quality_check": prof["quality_check"],
    }
    return prof, report_doc, jsonl_rows


def verify_v3_mixed_corpus(repo: Path) -> dict[str, Any]:
    """B-26: Temp copy of repo with 391 legacy + synthetic valid v3.0 4-modality / dual-role / 16K + fault injections."""
    with tempfile.TemporaryDirectory(prefix="m2m_v3_mixed_") as td:
        tmp_repo = Path(td) / "repo"
        tmp_repo.mkdir()
        shutil.copy2(repo / "pyproject.toml", tmp_repo / "pyproject.toml")
        shutil.copytree(repo / "models", tmp_repo / "models", ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
        shutil.copytree(repo / "machines", tmp_repo / "machines", ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))

        # 1. Synthetic v3.0 LLM model with dual-role (daily-best 64K copilot + dedicated-max 128K solo_desktop) + 16K constrained
        llm_dir = tmp_repo / "models" / "llm" / "demo-v3-llm"
        (llm_dir / "profiles").mkdir(parents=True, exist_ok=True)
        (llm_dir / "README.md").write_text("# Demo v3 LLM\n", encoding="utf-8")
        llm_meta = {
            "slug": "demo-v3-llm",
            "name": "Demo-v3-LLM-35B",
            "category": "llm",
            "family": "Demo",
            "params": "35B MoE (3B active)",
            "source_repo": "unsloth/demo-v3-llm-GGUF",
            "license": "Apache-2.0",
            "min_ram_gb": 24,
            "summary": "Synthetic v3.0 dual-role & 16K validation model.",
            "aa_score": 52,
            "default_thinking": False,
            "long_ctx_quality": {
                "verified_max_ctx": 131072,
                "suite_version": "1.0",
                "summary": "Verified 128K long-context needle & coherence pass.",
            },
            "quant_quality": {
                "variants": {
                    "ud-q4-k-m": {
                        "hf_repo": "unsloth/demo-v3-llm-GGUF",
                        "quantization": "UD-Q4_K_M",
                        "precision_tier": "4bit",
                        "quality_eval_version": "2.1",
                        "passed": True,
                        "recovery_pct": 98.5,
                        "min_dim_recovery_pct": 95.0,
                        "kld_4domain": 0.018,
                        "ref_kind": "local_bf16",
                    },
                },
            },
        }
        (llm_dir / "meta.yaml").write_text(yaml.safe_dump(llm_meta, sort_keys=False), encoding="utf-8")

        p_daily, r_daily, j_daily = _make_v3_llm_bundle(
            "m4-pro-24g-v3-daily-64k",
            slug="demo-v3-llm",
            role_tag="daily-best",
            tier_recommended=True,
            max_ctx=65536,
            recipe_ctx=65536,
            max_mem_mib=15400,
            tg_avg=68.0,
            ws_stage1=13.6,
            ws_tiers={4096: 13.8, 32768: 14.5, 65536: 15.2},
            usable_ctx=65536,
            copilot_usable_ctx=65536,
            headroom_tier="copilot",
        )
        p_ded, r_ded, j_ded = _make_v3_llm_bundle(
            "m4-pro-24g-v3-dedicated-128k",
            slug="demo-v3-llm",
            role_tag="dedicated-max",
            tier_recommended=False,
            max_ctx=131072,
            recipe_ctx=131072,
            max_mem_mib=16900,
            tg_avg=65.5,
            ws_stage1=15.9,
            ws_tiers={4096: 16.0, 32768: 16.3, 65536: 16.6, 131072: 16.9},
            usable_ctx=131072,
            copilot_usable_ctx=None,
            headroom_tier="solo_desktop",
        )
        p_16k, r_16k, j_16k = _make_v3_llm_bundle(
            "m4-pro-24g-v3-constrained-16k",
            slug="demo-v3-llm",
            role_tag="low-ram",
            tier_recommended=False,
            recommended=False,
            max_ctx=16384,
            recipe_ctx=16384,
            max_mem_mib=14800,
            tg_avg=70.0,
            ws_stage1=12.8,
            ws_tiers={4096: 13.0, 16384: 13.5},
            include_16k=True,
            usable_ctx=16384,
            copilot_usable_ctx=16384,
            ctx_tier="L1_constrained_16k",
            headroom_tier="copilot",
        )
        # Put 16K in a separate precision tier (3bit) so Gate 5 doesn't collide with 4bit daily-best
        p_16k["quantization"] = "GGUF UD-IQ3_XXS"
        p_16k["precision_tier"] = "3bit"
        p_16k["recipe"]["launch_cmd"] = (
            "splash serve --model unsloth/demo-v3-llm-GGUF:UD-IQ3_XXS --max-context 16384 "
            "--max-memory 14800M --host 127.0.0.1 --port 8000"
        )
        llm_meta["quant_quality"]["variants"]["ud-iq3-xxs"] = {
            "hf_repo": "unsloth/demo-v3-llm-GGUF",
            "quantization": "UD-IQ3_XXS",
            "precision_tier": "3bit",
            "quality_eval_version": "2.1",
            "passed": True,
            "recovery_pct": 95.0,
            "min_dim_recovery_pct": 90.0,
            "kld_4domain": 0.045,
            "ref_kind": "local_bf16",
        }
        (llm_dir / "meta.yaml").write_text(yaml.safe_dump(llm_meta, sort_keys=False), encoding="utf-8")

        # 2. Synthetic v3.0 VLM
        vlm_dir = tmp_repo / "models" / "vlm" / "demo-v3-vlm"
        (vlm_dir / "profiles").mkdir(parents=True, exist_ok=True)
        (vlm_dir / "README.md").write_text("# Demo v3 VLM\n", encoding="utf-8")
        vlm_meta = {
            "slug": "demo-v3-vlm",
            "name": "Demo-v3-VLM-12B",
            "category": "vlm",
            "family": "Demo",
            "params": "12B Dense VLM",
            "source_repo": "unsloth/demo-v3-vlm-GGUF",
            "license": "Apache-2.0",
            "min_ram_gb": 24,
            "summary": "Synthetic v3.0 VLM validation model.",
            "aa_score": 44,
            "default_thinking": False,
            "long_ctx_quality": {
                "verified_max_ctx": 65536,
                "suite_version": "1.0",
                "summary": "Verified 64K long-context needle & coherence pass.",
            },
            "quant_quality": {
                "variants": {
                    "ud-q4-k-m": {
                        "hf_repo": "unsloth/demo-v3-vlm-GGUF",
                        "quantization": "UD-Q4_K_M",
                        "precision_tier": "4bit",
                        "quality_eval_version": "2.1",
                        "passed": True,
                        "recovery_pct": 98.2,
                        "min_dim_recovery_pct": 94.0,
                        "kld_4domain": 0.02,
                        "ref_kind": "local_bf16",
                    },
                },
            },
        }
        (vlm_dir / "meta.yaml").write_text(yaml.safe_dump(vlm_meta, sort_keys=False), encoding="utf-8")
        p_vlm, r_vlm, j_vlm = _make_v3_llm_bundle(
            "m4-pro-24g-v3-vlm-daily",
            slug="demo-v3-vlm",
            category="vlm",
            role_tag="daily-best",
            tier_recommended=True,
            max_ctx=32768,
            recipe_ctx=32768,
            max_mem_mib=14600,
            tg_avg=54.0,
            ws_stage1=12.4,
            ws_tiers={4096: 12.6, 32768: 13.8},
            usable_ctx=32768,
            copilot_usable_ctx=32768,
            headroom_tier="copilot",
        )

        # 3. Synthetic v3.0 Image
        img_dir = tmp_repo / "models" / "image" / "demo-v3-image"
        (img_dir / "profiles").mkdir(parents=True, exist_ok=True)
        (img_dir / "README.md").write_text("# Demo v3 Image\n", encoding="utf-8")
        img_meta = {
            "slug": "demo-v3-image",
            "name": "Demo-v3-Image",
            "category": "image",
            "family": "Demo",
            "params": "4B DiT",
            "source_repo": "mlx-community/demo-v3-image-4bit",
            "license": "Apache-2.0",
            "min_ram_gb": 24,
            "summary": "Synthetic v3.0 Image validation model.",
            "aa_score": 48,
            "quant_quality": {
                "variants": {
                    "mlx-4bit": {
                        "hf_repo": "mlx-community/demo-v3-image-4bit",
                        "quantization": "MLX 4-bit",
                        "precision_tier": "4bit",
                        "quality_eval_version": "2.1",
                        "passed": True,
                        "ssim": 0.94,
                        "lpips": 0.08,
                        "ref_kind": "local_bf16",
                    },
                },
            },
        }
        (img_dir / "meta.yaml").write_text(yaml.safe_dump(img_meta, sort_keys=False), encoding="utf-8")
        p_img, r_img, j_img = _make_v3_media_bundle(
            "m4-pro-24g-v3-img-warm",
            slug="demo-v3-image",
            category="image",
            timing_mode="resident_warm",
            gen_s=14.2,
            cold_e2e_s=24.5,
            warm_gen_s=14.2,
            ws_gib=11.8,
        )

        # 4. Synthetic v3.0 Video
        vid_dir = tmp_repo / "models" / "video" / "demo-v3-video"
        (vid_dir / "profiles").mkdir(parents=True, exist_ok=True)
        (vid_dir / "README.md").write_text("# Demo v3 Video\n", encoding="utf-8")
        vid_meta = {
            "slug": "demo-v3-video",
            "name": "Demo-v3-Video",
            "category": "video",
            "family": "Demo",
            "params": "14B MoE Video",
            "source_repo": "mlx-community/demo-v3-video-4bit",
            "license": "Apache-2.0",
            "min_ram_gb": 24,
            "summary": "Synthetic v3.0 Video validation model.",
            "aa_score": 45,
            "quant_quality": {
                "variants": {
                    "mlx-4bit": {
                        "hf_repo": "mlx-community/demo-v3-video-4bit",
                        "quantization": "MLX 4-bit",
                        "precision_tier": "4bit",
                        "quality_eval_version": "2.1",
                        "passed": True,
                        "ssim": 0.92,
                        "vmaf": 91.5,
                        "ref_kind": "local_bf16",
                    },
                },
            },
        }
        (vid_dir / "meta.yaml").write_text(yaml.safe_dump(vid_meta, sort_keys=False), encoding="utf-8")
        p_vid, r_vid, j_vid = _make_v3_media_bundle(
            "m4-pro-24g-v3-vid-cold",
            slug="demo-v3-video",
            category="video",
            timing_mode="cold_e2e",
            gen_s=145.0,
            cold_e2e_s=145.0,
            warm_gen_s=138.0,
            ws_gib=14.6,
        )

        # Write all 6 synthetic v3.0 profiles + evidence bundles
        written_bundles: list[tuple[Path, dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = [
            (llm_dir / "profiles" / f"{p_daily['profile_id']}.yaml", p_daily, r_daily, j_daily),
            (llm_dir / "profiles" / f"{p_ded['profile_id']}.yaml", p_ded, r_ded, j_ded),
            (llm_dir / "profiles" / f"{p_16k['profile_id']}.yaml", p_16k, r_16k, j_16k),
            (vlm_dir / "profiles" / f"{p_vlm['profile_id']}.yaml", p_vlm, r_vlm, j_vlm),
            (img_dir / "profiles" / f"{p_img['profile_id']}.yaml", p_img, r_img, j_img),
            (vid_dir / "profiles" / f"{p_vid['profile_id']}.yaml", p_vid, r_vid, j_vid),
        ]
        for yp, prof, rep, jrows in written_bundles:
            sha = _write_v3_evidence_bundle(yp, rep, jrows)
            prof["evidence_sha256"] = sha
            yp.write_text(yaml.safe_dump(prof, sort_keys=False, allow_unicode=True), encoding="utf-8")

        # Update all temp machine ledgers cleanly for tri-state accounting of the 4 synthetic models
        for lpath in sorted((tmp_repo / "machines").glob("*.yaml")):
            ldoc = yaml.safe_load(lpath.read_text(encoding="utf-8")) or {}
            models_map = ldoc.setdefault("models", {})
            if lpath.stem == "m4-pro-24g":
                admitted = models_map.setdefault("admitted", {})
                admitted["demo-v3-llm"] = {
                    "profiles": [p_daily["profile_id"], p_ded["profile_id"], p_16k["profile_id"]],
                }
                admitted["demo-v3-vlm"] = {"profiles": [p_vlm["profile_id"]]}
                admitted["demo-v3-image"] = {"profiles": [p_img["profile_id"]]}
                admitted["demo-v3-video"] = {"profiles": [p_vid["profile_id"]]}
            else:
                infeas = models_map.setdefault("physically_infeasible", {})
                for syn_slug in ("demo-v3-llm", "demo-v3-vlm", "demo-v3-image", "demo-v3-video"):
                    infeas[syn_slug] = {"reason": "Synthetic mixed-corpus fixture scoped to m4-pro-24g."}
            lpath.write_text(yaml.safe_dump(ldoc, sort_keys=False, allow_unicode=True), encoding="utf-8")

        # Positive Gate 1: validate_repository on mixed corpus (391 legacy + 6 synthetic v3.0)
        mixed_recs, v_errs = validate_repository(tmp_repo)
        assert v_errs == [], f"Mixed corpus validate_repository failed ({len(v_errs)} errors): {v_errs[:10]}"

        # Positive Gate 2: certify_profile on every synthetic v3.0 profile
        certified_ids: list[str] = []
        for yp, prof, _rep, _jrows in written_bundles:
            crep = certify_profile(yp, repo_root=tmp_repo)
            assert crep["passed"] is True, f"certify_profile failed for {prof['profile_id']}: {crep}"
            certified_ids.append(prof["profile_id"])

        # Positive Gate 3: recommendation on mixed corpus selects daily-best in copilot & allows dedicated-max in dedicated
        active_recs = load_registry(tmp_repo)
        llm_rec = next(r for r in active_recs if r.slug == "demo-v3-llm")
        cop_order = llm_rec.recommended_profiles(ram_gb=24, chip_family="m4-pro", usage_mode="copilot")
        assert cop_order[0]["profile_id"] == p_daily["profile_id"], (
            f"Expected copilot to pick daily-best 64K, got {cop_order[0]['profile_id']}"
        )
        ded_order = llm_rec.recommended_profiles(ram_gb=24, chip_family="m4-pro", usage_mode="dedicated")
        assert ded_order[0]["profile_id"] in (p_ded["profile_id"], p_daily["profile_id"])
        assert ded_order[0]["profile_id"] != p_16k["profile_id"]
        picks_cop = recommend_top_picks_for_host(active_recs, ram_gb=24, chip_family="m4-pro", usage_mode="copilot")
        assert picks_cop, "Mixed corpus copilot recommendations unexpectedly empty"
        assert all(c["profile_id"] != p_16k["profile_id"] for c in picks_cop)

        # Negative Fault Injections (ALL must fail!)
        # Fault 1: L1_constrained_16k v3.0 with tier_recommended=True must fail validate_profile
        f1 = copy.deepcopy(p_16k)
        f1["tier_recommended"] = True
        f1_qq = resolve_profile_quant_quality(llm_meta, f1)
        f1_errs = validate_profile(f1, "llm", llm_dir / "profiles" / "fault1.yaml", meta=llm_meta, resolved_qq=f1_qq)
        assert f1_errs, "Fault 1 (v3.0 16K tier_recommended=True) was NOT caught!"

        # Fault 2: Unregistered lossy flag (-ctk q4_0) on v3.0 must fail validate_profile
        f2 = copy.deepcopy(p_daily)
        f2["recipe"]["launch_cmd"] += " -ctk q4_0 -ctv q4_0"
        f2_qq = resolve_profile_quant_quality(llm_meta, f2)
        f2_errs = validate_profile(f2, "llm", llm_dir / "profiles" / "fault2.yaml", meta=llm_meta, resolved_qq=f2_qq)
        assert f2_errs, "Fault 2 (v3.0 unregistered lossy runtime flag) was NOT caught!"

        # Fault 3: Missing per-tier working set `ws_64k_gib` when `max_zero_swap_ctx == 65536` must fail
        f3 = copy.deepcopy(p_daily)
        f3["metrics"].pop("ws_64k_gib", None)
        f3_qq = resolve_profile_quant_quality(llm_meta, f3)
        f3_errs = validate_profile(f3, "llm", llm_dir / "profiles" / "fault3.yaml", meta=llm_meta, resolved_qq=f3_qq)
        assert f3_errs, "Fault 3 (v3.0 missing ws_64k_gib) was NOT caught!"

        # Fault 4: Mismatched report tested_max_memory_mib on preallocated Splash profile must fail certify_profile
        daily_yp = llm_dir / "profiles" / f"{p_daily['profile_id']}.yaml"
        daily_rep_path = daily_yp.with_suffix(".report.json")
        orig_rep_text = daily_rep_path.read_text(encoding="utf-8")
        try:
            bad_rep = json.loads(orig_rep_text)
            bad_rep["tested_max_memory_mib"] = 18000
            daily_rep_path.write_text(json.dumps(bad_rep, indent=2), encoding="utf-8")
            crep_bad = certify_profile(daily_yp, repo_root=tmp_repo)
            assert crep_bad["passed"] is False, f"Fault 4 (mismatched tested_max_memory_mib) was NOT caught: {crep_bad}"
        finally:
            daily_rep_path.write_text(orig_rep_text, encoding="utf-8")

        # Fault 5: Duplicate tier_recommended=True on same (model, machine) must fail validate_repository
        ded_yp = llm_dir / "profiles" / f"{p_ded['profile_id']}.yaml"
        orig_ded_text = ded_yp.read_text(encoding="utf-8")
        try:
            dup_ded = copy.deepcopy(p_ded)
            dup_ded["tier_recommended"] = True
            ded_yp.write_text(yaml.safe_dump(dup_ded, sort_keys=False), encoding="utf-8")
            _, dup_errs = validate_repository(tmp_repo)
            assert dup_errs, "Fault 5 (duplicate tier_recommended=True) was NOT caught by validate_repository!"
        finally:
            ded_yp.write_text(orig_ded_text, encoding="utf-8")

    return {
        "status": "PASS",
        "mixed_models_total": len(mixed_recs),
        "v3_profiles_certified": len(certified_ids),
        "fault_injections_caught": 5,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Model2Metal v3.0 recommendation & packaging audit suite.")
    ap.add_argument("--repo", default="", help="Optional repository root override.")
    ap.add_argument("--verify-wheel-parity", action="store_true", help="Run B-15 wheel vs source 391/391 parity audit.")
    ap.add_argument("--verify-hw-isolation", action="store_true", help="Run B-16 verified-host isolation audit.")
    ap.add_argument("--verify-priority-hw-invariance", action="store_true", help="Run B-18 unverified-host invariance audit.")
    ap.add_argument("--verify-deploy-clamps", action="store_true", help="Run B-12 & B-20 deploy clamping and replay audit.")
    ap.add_argument("--verify-v3-mixed-corpus", action="store_true", help="Run B-26 mixed legacy+v3.0 corpus & fault audit.")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve() if args.repo else find_repo_root()
    selected = [
        ("wheel_parity", args.verify_wheel_parity, verify_wheel_parity),
        ("hw_isolation", args.verify_hw_isolation, verify_hw_isolation),
        ("priority_hw_invariance", args.verify_priority_hw_invariance, verify_priority_hw_invariance),
        ("deploy_clamps", args.verify_deploy_clamps, verify_deploy_clamps),
        ("v3_mixed_corpus", args.verify_v3_mixed_corpus, verify_v3_mixed_corpus),
    ]
    to_run = [(name, fn) for name, flag, fn in selected if flag]
    if not to_run:
        to_run = [(name, fn) for name, _flag, fn in selected]

    results: dict[str, Any] = {}
    for name, fn in to_run:
        results[name] = fn(repo)

    if args.json:
        print(json.dumps({"ok": True, "repo": str(repo), "checks": results}, indent=2, ensure_ascii=False))
    else:
        print(f"=== Model2Metal v3.0 Audit PASSED ({len(results)}/{len(results)} gates) ===")
        for name, info in results.items():
            print(f"  [PASS] {name}: {json.dumps(info, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
