"""Comprehensive v3.0 utility scoring, recommender, Wheel parity, deploy-clamp, and site-gate tests.

Covers L2 v1.6 contract items:
  - B-05: Full 4-multiplier LLM/VLM & 3-multiplier media utility formulas, order-independent 1.5% deadband,
          G_ctx monotonicity & 256K+ saturation tie-break, and v3.0 avg-vs-peak + OCP Gate 3/4 enforcement.
  - B-08: 13-machine / 391-profile 4-level fallback (10 >=32K, 2 16K, 1 4K), M1 Pro 16GB Qwen4 cross-base KLD
          exclusion, M4 24GB legacy PP fallback, fastest_llm fallback, and Wan2.2 128GB experimental exclusion.
  - B-12: 199 active LLM x 2 usage modes clamp-only-down, Muse Spark -c 32768 preservation, M1 Pro Inkling-2
          manual conservative fallback (media deploy_target_ctx=None), 12/12 oMLX extra-key preservation,
          mlx-lm unconstrained warning, Splash no-18G injection + 0.96/0.93 cushion, and 6 <=24G sudo rejection.
  - B-15: Wheel build_public_catalog() 391/391 (slug, profile_id) derived parity, 13-host 6-tuple parity,
          recursive PRIVATE 6-key 0-hit assertion, invalid swap_state fail-closed, and _catalog_qq_resolved guard.
  - B-16: is_verified_host_tier decoupled from category/record subset filtering (M4 24GB video -> [] vs M3 24GB).
  - B-18: 6 unverified Mac tiers across 5 priorities x 2 usage modes maintain 100% invariant reference hardware.
  - B-20: Registry + engine copilot -> solo_desktop light-background fallback fidelity & deploy_cmd preservation.
  - B-26: Cross-repo build_site.py Gate #4 payload validation + 3 mandatory fault-injection AssertionErrors,
          plus validate_repository order/duplicate-tier_recommended checks & charts/leaderboard v3.0 support.
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from model2metal import charts, registry
from model2metal.engines import (
    build_personalized_launch_cmd,
    build_personalized_launch_cmd_with_info,
    clamp_launch_cmd_for_usage_mode,
    decode_omlx_recipe,
    infer_engine_id,
    resolve_effective_omlx_settings_and_recipe,
)
from model2metal.hardware import normalize_chip_family
from model2metal.registry import (
    PRIVATE_CATALOG_KEYS,
    ModelRecord,
    _assert_no_private_catalog_keys,
    build_public_catalog,
    compute_profile_utility,
    find_repo_root,
    is_verified_host_tier,
    load_registry,
    recommend_top_picks_for_host,
    validate_repository,
)
from model2metal.schema import (
    classify_swap_state,
    classify_usability_tier,
    compute_usable_context,
    evaluate_fidelity_from_resolved_qq,
    extract_headline_perf,
    is_thinking_default_model,
    resolve_effective_execution_plan,
    resolve_effective_working_set_gib,
    validate_ocp_gates,
    validate_profile,
)


def _make_v3_llm_profile(
    profile_id: str,
    *,
    chip: str = "Apple M4 Pro (16-core GPU)",
    ram_gb: int = 24,
    tg_avg: float = 60.0,
    pp_4k: float = 800.0,
    ctx_tiers: dict[int, tuple[float, float, float, float]] | None = None,
    ws_stage1: float = 11.0,
    requires_sudo: bool = False,
    role_tag: str = "daily-best",
    tier_recommended: bool = True,
    launch_cmd: str | None = None,
    quantization: str = "GGUF UD-Q4_K_XL",
    engine: str = "llama.cpp (Metal)",
    quant_quality_ref: str | None = None,
) -> dict[str, Any]:
    tiers = ctx_tiers or {
        4096: (pp_4k, tg_avg, 5.0, ws_stage1 + 0.4),
        32768: (pp_4k * 0.85, tg_avg * 0.90, 22.0, ws_stage1 + 1.8),
        65536: (pp_4k * 0.78, tg_avg * 0.85, 28.0, ws_stage1 + 3.0),
    }
    max_ctx = max(tiers)
    metrics: dict[str, Any] = {
        "tg_avg_tok_s": tg_avg,
        "tg_peak_tok_s": tg_avg * 1.15,
        "tg_by_task": {
            "code_py": tg_avg,
            "code_rust": tg_avg,
            "math_reason": tg_avg,
            "prose_en": tg_avg,
            "structured_json": tg_avg,
        },
        "pp_4k_tok_s": pp_4k,
        "ws_stage1_gib": ws_stage1,
        "effective_working_set_gib": max(v[3] for v in tiers.values()),
        "peak_wired_gb": round(max(v[3] for v in tiers.values()) + 2.5, 2),
    }
    for c, (pp_v, tg_v, ttft_v, ws_v) in sorted(tiers.items()):
        tag = f"{c // 1024}k" if c % 1024 == 0 else f"{c}tok"
        metrics[f"pp_{tag}_tok_s"] = pp_v
        metrics[f"tg_{tag}_tok_s"] = tg_v
        metrics[f"ttft_{tag}_s"] = ttft_v
        metrics[f"ws_{tag}_gib"] = ws_v
    prof: dict[str, Any] = {
        "profile_id": profile_id,
        "chip": chip,
        "ram_gb": ram_gb,
        "min_ram_gb": ram_gb,
        "disk_gb": 12.0,
        "engine": engine,
        "quantization": quantization,
        "mode": "pure-ram",
        "bench_spec_version": "3.0",
        "min_macos": "14.0",
        "min_chip": "m1",
        "requires_sudo": requires_sudo,
        "recommended": tier_recommended,
        "tier_recommended": tier_recommended,
        "role_tag": role_tag,
        "max_zero_swap_ctx": max_ctx,
        "metrics": metrics,
        "bench_env": {
            "swapouts_delta": 0,
            "wired_limit_mb": 0,
            "macos_version": "26.4",
            "host_ram_gb": ram_gb,
            "tested_server_ctx_limit": max_ctx,
        },
        "quality_check": {"passed": True, "tasks": "3/3"},
        "recipe": {
            "launch_cmd": launch_cmd or f"llama-server -m /path/to/model.gguf -c {max_ctx} --host 127.0.0.1 --port 18080",
        },
        "verified_date": "2026-12-31",
        "verified_by": "test-suite",
    }
    if quant_quality_ref:
        prof["quant_quality_ref"] = quant_quality_ref
    return prof


def _make_meta(
    slug: str,
    *,
    category: str = "llm",
    aa_score: float = 25.0,
    min_ram_gb: int = 16,
    default_thinking: bool = False,
    variants: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "slug": slug,
        "name": slug.upper(),
        "category": category,
        "aa_score": aa_score,
        "min_ram_gb": min_ram_gb,
        "default_thinking": default_thinking,
        "source_repo": f"org/{slug}",
        "params_b": 35.0,
        "active_params_b": 3.0,
        "native_max_ctx": 262144,
        "quant_quality": {
            "variants": variants
            or {
                "q4": {
                    "passed": True,
                    "quality_eval_version": "2.1",
                    "recovery_pct": 98.0,
                    "min_dim_recovery_pct": 95.0,
                    "lcb_pass_pct": 80.0,
                    "bfcl_pass_pct": 84.0,
                    "reason_pass_pct": 78.0,
                    "ifeval_pass_pct": 86.0,
                    "kld_4domain": 0.04,
                    "quantization": "GGUF UD-Q4_K_XL",
                }
            }
        },
    }


# ---------------------------------------------------------------------------
# B-05: 4-multiplier utility, order-independent 1.5% deadband, G_ctx 256K+ sat, v3.0 gates
# ---------------------------------------------------------------------------
def test_b05_utility_formula_deadband_permutation_invariance_and_v3_gates(tmp_path: Path) -> None:
    meta = _make_meta(
        "synth-llm",
        aa_score=25.0,
        default_thinking=True,
        variants={
            "q4_low_kld": {
                "passed": True,
                "quality_eval_version": "2.1",
                "recovery_pct": 99.0,
                "min_dim_recovery_pct": 97.0,
                "lcb_pass_pct": 80.0,
                "bfcl_pass_pct": 84.0,
                "reason_pass_pct": 78.0,
                "ifeval_pass_pct": 86.0,
                "kld_4domain": 0.020,
            },
            "q4_high_kld": {
                "passed": True,
                "quality_eval_version": "2.1",
                "recovery_pct": 99.5,
                "min_dim_recovery_pct": 97.5,
                "lcb_pass_pct": 80.0,
                "bfcl_pass_pct": 84.0,
                "reason_pass_pct": 78.0,
                "ifeval_pass_pct": 86.0,
                "kld_4domain": 0.050,
            },
        },
    )

    # 1. Exact 4-multiplier formula check (balanced + coding-agent)
    p64 = _make_v3_llm_profile(
        "m4-pro-24g-p64",
        tg_avg=60.0,
        ctx_tiers={
            4096: (900.0, 60.0, 4.5, 11.5),
            32768: (850.0, 52.0, 20.0, 12.8),
            65536: (800.0, 45.0, 27.0, 14.2),
        },
        quant_quality_ref="q4_low_kld",
    )
    u_bal = compute_profile_utility("llm", meta, p64, ram_gb=24, usage_mode="copilot", priority="balanced")
    assert u_bal["eligible"] is True
    assert u_bal["scored_effective_ctx"] == 65536
    assert u_bal["effective_headroom_tier"] == "copilot"
    assert u_bal["tg_eff"] == pytest.approx(45.0)
    # Cap = fid_aa, G_ctx(64K)=1.05, G_speed(45.0, thinking ref=45)=1.00, G_headroom=1.00
    expected_bal = round(u_bal["fidelity"]["fidelity_adjusted_aa"] * 1.05 * 1.00 * 1.00, 6)
    assert u_bal["utility_score"] == pytest.approx(expected_bal, abs=1e-5)

    u_code = compute_profile_utility("llm", meta, p64, ram_gb=24, usage_mode="copilot", priority="coding-agent")
    # coding_agent_abs_pct = (80 + 84) / 2 = 82.0
    expected_cap_code = 0.50 * u_code["fidelity"]["fidelity_adjusted_aa"] + 0.50 * (0.30 * 82.0)
    assert u_code["utility_score"] == pytest.approx(round(expected_cap_code * 1.05 * 1.00 * 1.00, 6), abs=1e-5)

    # 2. G_ctx monotonicity & 256K+ saturation tie-breaking
    meta_512 = copy.deepcopy(meta)
    meta_512["native_max_ctx"] = 524288
    p256 = _make_v3_llm_profile(
        "m5-ultra-96g-p256",
        chip="Apple M5 Ultra (80-core GPU)",
        ram_gb=96,
        tg_avg=50.0,
        ctx_tiers={
            4096: (2000.0, 50.0, 2.0, 20.0),
            32768: (1900.0, 48.0, 10.0, 22.0),
            65536: (1800.0, 46.0, 15.0, 25.0),
            131072: (1700.0, 45.0, 20.0, 30.0),
            262144: (1600.0, 45.0, 26.0, 40.0),
        },
        quant_quality_ref="q4_low_kld",
    )
    p512 = _make_v3_llm_profile(
        "m5-ultra-96g-p512",
        chip="Apple M5 Ultra (80-core GPU)",
        ram_gb=96,
        tg_avg=50.0,
        ctx_tiers={
            4096: (2000.0, 50.0, 2.0, 20.0),
            32768: (1900.0, 48.0, 10.0, 22.0),
            65536: (1800.0, 46.0, 15.0, 25.0),
            131072: (1700.0, 45.0, 20.0, 30.0),
            262144: (1600.0, 45.0, 26.0, 40.0),
            524288: (1500.0, 45.0, 29.0, 48.0),
        },
        quant_quality_ref="q4_low_kld",
    )
    u256 = compute_profile_utility("llm", meta_512, p256, ram_gb=96, usage_mode="copilot")
    u512 = compute_profile_utility("llm", meta_512, p512, ram_gb=96, usage_mode="copilot")
    assert u256["g_ctx"] == pytest.approx(1.15, abs=1e-6)
    assert u512["g_ctx"] == pytest.approx(1.15, abs=1e-6)
    assert u256["utility_score"] == pytest.approx(u512["utility_score"], abs=1e-5)
    # On equal utility & equal KLD, larger scored_effective_ctx (512K > 256K) breaks tie!
    rec_sat = ModelRecord(slug="synth-sat", category="llm", path=tmp_path / "sat", meta=meta_512, profiles=[p256, p512])
    picks_sat = recommend_top_picks_for_host([rec_sat], ram_gb=96, chip_family="m5-ultra")
    assert picks_sat[0]["profile_id"] == "m5-ultra-96g-p512"

    # 3. Two-step 1.5% deadband order-invariance across ALL permutations
    # Candidate A has slightly LOWER raw utility than B (within 1.5% deadband),
    # yet beats B on lower KLD (0.020 vs 0.050) regardless of input permutation.
    p_a = _make_v3_llm_profile(
        "m4-pro-24g-cand-a",
        tg_avg=50.0,
        ctx_tiers={4096: (900.0, 50.0, 4.0, 11.0), 32768: (850.0, 46.0, 19.0, 13.0)},
        quant_quality_ref="q4_low_kld",
        tier_recommended=False,
    )
    p_b = _make_v3_llm_profile(
        "m4-pro-24g-cand-b",
        tg_avg=58.0,
        ctx_tiers={4096: (900.0, 58.0, 4.0, 11.0), 32768: (850.0, 55.0, 19.0, 13.0)},
        quant_quality_ref="q4_high_kld",
        tier_recommended=False,
    )
    p_c = _make_v3_llm_profile(
        "m4-pro-24g-cand-c",
        tg_avg=40.0,
        ctx_tiers={4096: (900.0, 40.0, 4.0, 11.0), 32768: (850.0, 35.0, 19.0, 13.0)},
        quant_quality_ref="q4_low_kld",
        tier_recommended=False,
    )
    ua = compute_profile_utility("llm", meta, p_a, ram_gb=24)
    ub = compute_profile_utility("llm", meta, p_b, ram_gb=24)
    # Confirm B has strictly higher raw utility than A, yet A is within 1.5% deadband
    assert ub["utility_score"] > ua["utility_score"] >= 0.985 * ub["utility_score"], (ua["utility_score"], ub["utility_score"])
    winners = set()
    for perm in itertools.permutations([p_a, p_b, p_c]):
        rec_p = ModelRecord(slug="synth-perm", category="llm", path=tmp_path / "perm", meta=meta, profiles=list(perm))
        cards = recommend_top_picks_for_host([rec_p], ram_gb=24, chip_family="m4-pro")
        winners.add(cards[0]["profile_id"])
    assert winners == {"m4-pro-24g-cand-a"}

    # 4. v3.0 avg=19 vs peak=41 (max_ctx=4096, Roofline 55% no bottleneck_audit)
    p_slow = _make_v3_llm_profile(
        "m4-pro-24g-v3-slow",
        tg_avg=19.0,
        pp_4k=300.0,
        ctx_tiers={4096: (300.0, 19.0, 13.0, 12.0)},
        tier_recommended=True,
        role_tag="daily-best",
        quant_quality_ref="q4_low_kld",
    )
    p_slow["metrics"]["tg_peak_tok_s"] = 41.0
    hp = extract_headline_perf("llm", p_slow)
    assert hp["value"] == pytest.approx(19.0)
    assert hp["spec_badge"] == "v3 (5-task avg)"
    ut = classify_usability_tier("llm", p_slow)
    assert ut["tier"] == "usable"  # NOT smooth (must NOT use peak 41.0!)
    ocp_errs = validate_ocp_gates(
        p_slow,
        "llm",
        tmp_path / "v3_slow.yaml",
        roofline_info={"primary_pct": 55.0},
        meta=meta,
        resolved_qq={"variant": meta["quant_quality"]["variants"]["q4_low_kld"]},
    )
    assert any("Gate 3" in e or "bottleneck_audit" in e for e in ocp_errs), ocp_errs
    assert any("Gate 4" in e for e in ocp_errs), ocp_errs


# ---------------------------------------------------------------------------
# B-08: 13-machine / 391-profile fallback counts, Qwen4 q2-encode, Wan2.2 128G exclusion
# ---------------------------------------------------------------------------
def test_b08_real_corpus_13_hosts_fallback_and_exclusions() -> None:
    repo = find_repo_root()
    records = load_registry(repo, include_superseded=False)
    by_slug = {r.slug: r for r in records}

    # Verify M1 Pro 16GB Qwen4 q2-encode cross-base KLD exclusion -> F_eff >= 0.85 -> wins
    q4 = by_slug["qwen4-35b-a3b"]
    p_enc = next(p for p in q4.profiles if p["profile_id"] == "m1-pro-16g-llamacpp-encode-dflash2")
    fid_enc = evaluate_fidelity_from_resolved_qq("llm", q4.meta, p_enc, p_enc.get("_quant_quality"))
    assert fid_enc["kld_comparable"] is False
    assert fid_enc["fidelity_factor"] >= 0.85

    m1_picks = recommend_top_picks_for_host(records, ram_gb=16, chip_family="m1-pro", usage_mode="copilot")
    m1_llm = next(c for c in m1_picks if c["slot"] == "best_overall_llm")
    assert m1_llm["slug"] == "qwen4-35b-a3b"
    assert m1_llm["profile_id"] == "m1-pro-16g-llamacpp-encode-dflash2"
    assert m1_llm["effective_ctx"] == 4096
    assert m1_llm["legacy_ctx_fallback"] is True

    # Verify exact 13 verified hosts fallback distribution: 10 >=32K, 2 16K (m4-24g & m4-16g), 1 4K (m1-pro-16g)
    verified_hosts = sorted({(normalize_chip_family(p["chip"]), int(p["ram_gb"])) for r in records for p in r.profiles})
    assert len(verified_hosts) == 13
    gte32k, eq16k, eq4k = [], [], []
    for chip, ram in verified_hosts:
        cards = recommend_top_picks_for_host(records, ram_gb=ram, chip_family=chip, usage_mode="copilot")
        llm_card = next((c for c in cards if c["slot"] == "best_overall_llm"), None)
        assert llm_card is not None, (chip, ram)
        if llm_card["effective_ctx"] >= 32768:
            gte32k.append((chip, ram))
        elif llm_card["effective_ctx"] >= 16384:
            eq16k.append((chip, ram))
        else:
            eq4k.append((chip, ram))

    assert len(gte32k) == 10, gte32k
    assert sorted(eq16k) == [("m4", 16), ("m4", 24)], eq16k
    assert eq4k == [("m1-pro", 16)], eq4k

    # M4 16GB: qwen4 excluded due to min_dim < 80 -> qwen3.6 wins at 16K
    m4_16_picks = recommend_top_picks_for_host(records, ram_gb=16, chip_family="m4", usage_mode="copilot")
    assert next(c for c in m4_16_picks if c["slot"] == "best_overall_llm")["slug"] == "qwen3.6-35b-a3b"

    # M5 Ultra 256GB: copilot picks zero-sudo qwen4-35b-a3b (64K, 60.7 GiB),
    # dedicated unlocks sudo-authorized 8-bit 128K qwen3.8-flash-next (u=35.00 > deepseek 2.5-bit u=32.36)
    m5_cop = recommend_top_picks_for_host(records, ram_gb=256, chip_family="m5-ultra", usage_mode="copilot")
    m5_ded = recommend_top_picks_for_host(records, ram_gb=256, chip_family="m5-ultra", usage_mode="dedicated")
    m5_cop_llm = next(c for c in m5_cop if c["slot"] == "best_overall_llm")
    m5_ded_llm = next(c for c in m5_ded if c["slot"] == "best_overall_llm")
    assert m5_cop_llm["slug"] == "qwen4-35b-a3b" and m5_cop_llm["requires_sudo"] is False
    assert m5_ded_llm["slug"] == "qwen3.8-flash-next" and m5_ded_llm["requires_sudo"] is True
    assert m5_ded_llm["headroom_tier"] == "dedicated_server"
    assert m5_ded_llm["effective_ctx"] == 131072

    # Wan2.2 128GB compat 1045.5s experimental profile must NEVER enter runnable_video
    m4max_128 = recommend_top_picks_for_host(records, ram_gb=128, chip_family="m4-max", usage_mode="copilot")
    vid_128 = [c for c in m4max_128 if c["slot"] == "runnable_video"]
    assert all("1045" not in str(c.get("headline_metric")) and c["usability_tier"] != "experimental" for c in vid_128)

    # Grade-3 passing media profiles (fidelity_factor == 0.82, fidelity_status == "passed") MUST stay eligible
    m4_pro_24 = recommend_top_picks_for_host(records, ram_gb=24, chip_family="m4-pro", usage_mode="copilot")
    assert any(c["slot"] == "runnable_video" for c in m4_pro_24), m4_pro_24


# ---------------------------------------------------------------------------
# B-12: 199 active LLM x 2 modes deploy clamps, oMLX 12/12 keys, Splash, 6 sudo<=24G
# ---------------------------------------------------------------------------
def test_b12_deploy_clamps_across_all_199_llm_profiles_and_engine_guards(tmp_path: Path) -> None:
    repo = find_repo_root()
    records = load_registry(repo, include_superseded=False)
    by_slug = {r.slug: r for r in records}

    llm_profiles_checked = 0
    omlx_recipe_checked = 0
    sudo_le24_checked = 0

    for rec in records:
        for p in rec.profiles:
            ram = int(p["ram_gb"])
            if rec.category in ("image", "video"):
                plan = resolve_effective_execution_plan(rec.category, rec.meta, p, ram_gb=ram, requested_usage_mode="copilot", allow_manual_fallback_ctx=True)
                assert plan["deploy_target_ctx"] is None
                continue

            llm_profiles_checked += 1
            for mode in ("copilot", "dedicated"):
                cmd, _ = build_personalized_launch_cmd_with_info(
                    rec, p, tmp_path / rec.slug, ram_gb=ram, usage_mode=mode
                )
                assert cmd.strip()
                if rec.slug == "muse-spark-open-816b":
                    assert "-c 32768" in cmd, (p["profile_id"], mode, cmd)

            if p.get("requires_sudo") and ram <= 24:
                sudo_le24_checked += 1
                for mode in ("copilot", "dedicated"):
                    u = compute_profile_utility(rec.category, rec.meta, p, ram_gb=ram, usage_mode=mode)
                    assert u["eligible"] is False, (rec.slug, p["profile_id"], mode)

            recipe = p.get("recipe") or {}
            if recipe.get("omlx_recipe"):
                omlx_recipe_checked += 1
                orig = decode_omlx_recipe(recipe["omlx_recipe"])
                res = resolve_effective_omlx_settings_and_recipe(p, ram_gb=ram, meta=rec.meta, usage_mode="copilot")
                re_dec = decode_omlx_recipe(res["omlx_recipe"])
                assert set(orig.keys()).issubset(set(re_dec.keys())), (rec.slug, p["profile_id"])

    assert llm_profiles_checked >= 199
    assert omlx_recipe_checked == 12
    assert sudo_le24_checked >= 6

    # M1 Pro Inkling-2 manual conservative fallback (4096 + warning)
    ink = by_slug["inkling-2-mini"]
    p_ink = next(p for p in ink.profiles if p["profile_id"] == "m1-pro-16g-llamacpp-ud-q2-k-xl")
    cmd_ink, adjs_ink = build_personalized_launch_cmd_with_info(
        ink, p_ink, tmp_path / "ink", ram_gb=16, usage_mode="copilot", allow_manual_fallback_ctx=True
    )
    assert "-c 4096" in cmd_ink
    assert any(a.get("flag") == "unusable_interactive_ctx" and a.get("warning") is True for a in adjs_ink)

    # Legacy Splash /path/to/ must NOT fabricate `--max-memory 18G` when flags omit max_memory
    legacy_splash_prof = {
        "profile_id": "m4-pro-24g-splash-mlx-3bit",
        "chip": "Apple M4 Pro (16-core GPU)",
        "ram_gb": 24,
        "engine": "Splash 1.7.8",
        "quantization": "MLX 3-bit",
        "recipe": {
            "launch_cmd": "splash serve --model /path/to/model --port 8000",
            "flags": {"max_context": 32768},
        },
        "metrics": {"tg_tok_s": 80.0, "pp_4k_tok_s": 900.0, "peak_wired_gb": 15.0},
    }
    raw_legacy_cmd = build_personalized_launch_cmd(by_slug["qwen3.6-35b-a3b"], legacy_splash_prof, tmp_path / "sp")
    assert "--max-memory" not in raw_legacy_cmd

    # Tight Metal host below verified WS preserves 0.96/0.93 clamp AND emits risk warning
    tight_splash = copy.deepcopy(legacy_splash_prof)
    tight_splash["recipe"]["launch_cmd"] = "splash serve --model org/repo:Q4 --max-context 32768 --max-memory 18G --port 8000"
    tight_splash["metrics"]["effective_working_set_gib"] = 16.0
    c_tight, a_tight = clamp_launch_cmd_for_usage_mode(
        tight_splash["recipe"]["launch_cmd"],
        tight_splash,
        ram_gb=24,
        meta=by_slug["qwen3.6-35b-a3b"].meta,
        metal_working_set_mb=16384,
    )
    assert "--max-memory 15104M" in c_tight
    assert any(a.get("flag") == "splash_metal_ceiling_below_verified_ws" and a.get("warning") is True for a in a_tight)

    # mlx-lm emits context_window_unconstrained warning (never pretends server-side clamp)
    mlxlm_prof = _make_v3_llm_profile(
        "m4-pro-24g-mlxlm-4bit",
        engine="mlx-lm 0.24",
        launch_cmd="mlx_lm.server --model /path/to/model --port 8080",
    )
    assert infer_engine_id(mlxlm_prof["engine"], mlxlm_prof["recipe"]) == "mlx-lm"
    _, a_mlx = clamp_launch_cmd_for_usage_mode(
        mlxlm_prof["recipe"]["launch_cmd"],
        mlxlm_prof,
        ram_gb=24,
        meta=_make_meta("mlxlm-test"),
    )
    assert any(a.get("flag") == "context_window_unconstrained" and a.get("warning") is True for a in a_mlx)


# ---------------------------------------------------------------------------
# B-15: Wheel 391/391 parity, 6-tuple parity, recursive PRIVATE 0-hit, fail-closed guards
# ---------------------------------------------------------------------------
def test_b15_wheel_catalog_391_parity_zero_private_leak_and_guards(tmp_path: Path) -> None:
    repo = find_repo_root()
    src_recs = load_registry(repo, include_superseded=False)
    cat_data = build_public_catalog(repo)

    # Serialize/deserialize exactly like Wheel catalog.json
    cat_json = json.loads(json.dumps(cat_data, ensure_ascii=False, default=str))
    whl_recs: list[ModelRecord] = []
    for rec in cat_json:
        profs = rec["profiles"]
        for p in profs:
            _assert_no_private_catalog_keys(p, context=f"{rec['slug']}/{p.get('profile_id')}")
            assert p.get("_catalog_qq_resolved") is True
            if isinstance(p.get("public_resolved_quality"), dict):
                p["_quant_quality"] = p["public_resolved_quality"]
        whl_recs.append(
            ModelRecord(
                slug=rec["slug"],
                category=rec["category"],
                path=tmp_path / "virtual_whl" / rec["category"] / rec["slug"],
                meta=rec["meta"],
                profiles=profs,
            )
        )

    # Positive check: recursive private key guard MUST reject nested private keys
    with pytest.raises(AssertionError, match="Private key 'notes'"):
        _assert_no_private_catalog_keys({"public_resolved_quality": {"variant": {"notes": "secret"}}}, context="test")

    # 391/391 composite key (slug, profile_id) parity
    src_map = {(r.slug, p["profile_id"]): (r, p) for r in src_recs for p in r.profiles}
    whl_map = {(r.slug, p["profile_id"]): (r, p) for r in whl_recs for p in r.profiles}
    assert len(src_map) == 391 and set(src_map) == set(whl_map)

    v2_zero_swap_restored = 0
    for key, (sr, sp) in src_map.items():
        wr, wp = whl_map[key]
        ram = int(sp["ram_gb"])
        assert "bench_env" not in wp
        s_sw = classify_swap_state(sp)["state"]
        w_sw = classify_swap_state(wp)["state"]
        assert s_sw == w_sw, (key, s_sw, w_sw)
        if str(sp.get("bench_spec_version") or "") == "2.0" and w_sw == "zero_swap":
            v2_zero_swap_restored += 1
        assert is_thinking_default_model(sr.meta, sp, sp.get("_quant_quality")) == is_thinking_default_model(wr.meta, wp, None), key
        assert resolve_effective_working_set_gib(sp, ram) == resolve_effective_working_set_gib(wp, ram), key
        s_ctx = compute_usable_context(sp, sr.meta, sp.get("_quant_quality"), ram_gb=ram)
        w_ctx = compute_usable_context(wp, wr.meta, None, ram_gb=ram)
        for ck in ("usable_ctx", "copilot_usable_ctx", "quality_ctx_cap", "quality_ctx_source", "ctx_tier"):
            assert s_ctx[ck] == w_ctx[ck], (key, ck, s_ctx[ck], w_ctx[ck])
        s_fid = evaluate_fidelity_from_resolved_qq(sr.category, sr.meta, sp, sp.get("_quant_quality"))
        w_fid = evaluate_fidelity_from_resolved_qq(wr.category, wr.meta, wp, None)
        for fk in ("fidelity_status", "fidelity_factor", "fidelity_adjusted_aa", "kld_for_tiebreak"):
            assert s_fid[fk] == w_fid[fk], (key, fk, s_fid[fk], w_fid[fk])

    assert v2_zero_swap_restored >= 164

    # 13 verified hosts x priorities x modes 6-tuple parity
    hosts = sorted({(normalize_chip_family(p["chip"]), int(p["ram_gb"])) for r in src_recs for p in r.profiles})
    for chip, ram in hosts:
        for mode in ("copilot", "dedicated"):
            for prio in ("balanced", "coding-agent"):
                sc = recommend_top_picks_for_host(src_recs, ram_gb=ram, chip_family=chip, priority=prio, usage_mode=mode)
                wc = recommend_top_picks_for_host(whl_recs, ram_gb=ram, chip_family=chip, priority=prio, usage_mode=mode)
                st = [(c["slot"], c["slug"], c["profile_id"], c["hardware_match"], c["headroom_tier"], c["effective_ctx"]) for c in sc]
                wt = [(c["slot"], c["slug"], c["profile_id"], c["hardware_match"], c["headroom_tier"], c["effective_ctx"]) for c in wc]
                assert st == wt, (chip, ram, mode, prio, st, wt)

    # Fail-closed guard: missing/invalid swap_state on catalog entry is NOT treated as zero_swap
    assert classify_swap_state({"_catalog_qq_resolved": True})["state"] == "invalid"
    assert classify_swap_state({"_catalog_qq_resolved": True, "swap_state": "bogus"})["state"] == "invalid"

    # Source YAML hand-written `_catalog_qq_resolved: true` MUST be rejected by validate_profile
    forged = _make_v3_llm_profile("m4-pro-24g-forged")
    forged["_catalog_qq_resolved"] = True
    errs = validate_profile(forged, "llm", tmp_path / "forged.yaml")
    assert any("_catalog_qq_resolved" in e for e in errs), errs


# ---------------------------------------------------------------------------
# B-16: Verified host identity decoupled from category / subset filtering
# ---------------------------------------------------------------------------
def test_b16_verified_host_decoupled_from_single_category_filtering() -> None:
    repo = find_repo_root()
    records = load_registry(repo, include_superseded=False)
    vid_only = [r for r in records if r.category == "video"]

    assert is_verified_host_tier("m4", 24, all_records=vid_only, repo_root=repo) is True
    assert is_verified_host_tier("m3", 24, all_records=vid_only, repo_root=repo) is False

    # M4 24GB video (via category_filter or pre-filtered video-only records) must NEVER fall back to M6 24GB
    diag: dict[str, Any] = {}
    assert recommend_top_picks_for_host(records, ram_gb=24, chip_family="m4", category_filter="video", diagnostics=diag) == []
    assert diag["verified_host"] is True
    assert "runnable_video" in diag["empty_slots"]

    assert recommend_top_picks_for_host(vid_only, ram_gb=24, chip_family="m4") == []

    # Unverified M3 24GB querying video legally falls back to M6 24GB reference video
    m3_vids = recommend_top_picks_for_host(records, ram_gb=24, chip_family="m3", category_filter="video")
    assert len(m3_vids) == 1
    assert m3_vids[0]["hardware_match"] == "reference"
    assert normalize_chip_family(m3_vids[0]["chip"]) == "m6"


# ---------------------------------------------------------------------------
# B-18: Unverified 6 hosts hardware-tier invariance across 5 priorities x 2 modes
# ---------------------------------------------------------------------------
def test_b18_unverified_hosts_priority_and_mode_hw_invariance() -> None:
    repo = find_repo_root()
    records = load_registry(repo, include_superseded=False)
    unverified_hosts = [
        ("m3", 24),
        ("m2", 16),
        ("m3-pro", 18),
        ("m3-max", 36),
        ("m2-ultra", 192),
        ("m4-max", 48),
    ]
    for chip, ram in unverified_hosts:
        assert is_verified_host_tier(chip, ram, all_records=records, repo_root=repo) is False
        anchor_by_mod: dict[str, tuple[str, int]] = {}
        for mode in ("copilot", "dedicated"):
            for prio in ("balanced", "quality", "speed", "long-context", "coding-agent"):
                cards = recommend_top_picks_for_host(records, ram_gb=ram, chip_family=chip, priority=prio, usage_mode=mode)
                for c in cards:
                    mod = "llm" if c["category"] in ("llm", "vlm") else c["category"]
                    hw = (normalize_chip_family(c["chip"]), int(c["ram_gb"]))
                    prev = anchor_by_mod.setdefault(mod, hw)
                    assert prev == hw, (chip, ram, mode, prio, mod, prev, hw)
                    if chip == "m3" and ram == 24 and mod == "llm":
                        # M3 24GB LLM must stay anchored to M4 24GB (never M6 24GB Gemma-4 or M4 Pro 24GB Inkling-2)
                        assert hw == ("m4", 24), (prio, mode, c)

        # Single-model recommended_profiles also keeps top hardware tier invariant across all priority x mode
        q4 = next(r for r in records if r.slug == "qwen4-35b-a3b")
        single_hws = set()
        for mode in ("copilot", "dedicated"):
            for prio in ("balanced", "quality", "speed", "long-context", "coding-agent"):
                profs = q4.recommended_profiles(ram_gb=ram, chip_family=chip, priority=prio, usage_mode=mode)
                if profs:
                    single_hws.add((normalize_chip_family(profs[0]["chip"]), int(profs[0]["ram_gb"])))
        assert len(single_hws) <= 1, (chip, ram, single_hws)


# ---------------------------------------------------------------------------
# B-20: Registry + Engine copilot -> solo_desktop light-background fallback fidelity
# ---------------------------------------------------------------------------
def test_b20_copilot_solo_desktop_fallback_deploy_cmd_and_warning_preservation(tmp_path: Path) -> None:
    meta = _make_meta("solo-llm", aa_score=26.0, default_thinking=False)
    # 24GB zero-sudo profile with WS 16.5 GiB: > copilot cap (15.80) but <= zero-sudo cap (17.30) -> solo_desktop
    p_solo = _make_v3_llm_profile(
        "m4-pro-24g-splash-solo-64k",
        chip="Apple M4 Pro (16-core GPU)",
        ram_gb=24,
        tg_avg=72.0,
        ws_stage1=16.0,
        ctx_tiers={
            4096: (900.0, 72.0, 4.5, 16.1),
            32768: (820.0, 65.0, 21.0, 16.3),
            65536: (780.0, 58.0, 27.0, 16.5),
        },
        requires_sudo=False,
        engine="Splash 1.8.0",
        launch_cmd="splash serve --model org/solo:Q4 --max-context 65536 --max-memory 16800M --host 127.0.0.1 --port 8000",
        quant_quality_ref="q4",
    )
    # Also add a sudo profile on 24GB to ensure copilot NEVER picks or allows sudo
    p_sudo = _make_v3_llm_profile(
        "m4-pro-24g-splash-sudo-64k",
        chip="Apple M4 Pro (16-core GPU)",
        ram_gb=24,
        tg_avg=99.0,
        ws_stage1=18.5,
        ctx_tiers={
            4096: (900.0, 99.0, 4.5, 18.6),
            32768: (820.0, 90.0, 20.0, 18.8),
            65536: (780.0, 85.0, 25.0, 19.0),
        },
        requires_sudo=True,
        tier_recommended=False,
        role_tag="dedicated-max",
        quant_quality_ref="q4",
    )
    rec = ModelRecord(slug="solo-llm", category="llm", path=tmp_path / "solo-llm", meta=meta, profiles=[p_sudo, p_solo])

    cards = recommend_top_picks_for_host([rec], ram_gb=24, chip_family="m4-pro", usage_mode="copilot")
    assert len(cards) == 1
    card = cards[0]
    assert card["profile_id"] == "m4-pro-24g-splash-solo-64k"
    assert card["requested_usage_mode"] == "copilot"
    assert card["headroom_tier"] == "solo_desktop"
    assert card["effective_ctx"] == 65536
    assert card["fallback_from_copilot"] is True
    assert "--usage-mode copilot" in card["deploy_cmd"]
    assert "--headroom-tier solo_desktop" in card["deploy_cmd"]
    assert "--usage-mode dedicated" not in card["deploy_cmd"]

    # Replay into engine command builder preserving --max-memory 16800M, 65536 window, and light-background warning
    cmd, adjs = build_personalized_launch_cmd_with_info(
        rec,
        p_solo,
        tmp_path / "solo_dir",
        ram_gb=24,
        usage_mode="copilot",
        target_headroom_tier="solo_desktop",
    )
    assert "--max-context 65536" in cmd
    assert "--max-memory 16800M" in cmd
    assert any(a.get("flag") == "headroom_tier_fallback" and a.get("warning") is True for a in adjs)

    # Sudo profile must stay ineligible in copilot even when target_headroom_tier="solo_desktop"
    u_sudo = compute_profile_utility("llm", meta, p_sudo, ram_gb=24, usage_mode="copilot", target_headroom_tier="solo_desktop")
    assert u_sudo["eligible"] is False


# ---------------------------------------------------------------------------
# B-26: Site build_site.py 3-fault-injection Gate #4 + validate_repository & charts/leaderboard v3.0
# ---------------------------------------------------------------------------
def test_b26_site_payload_gate4_and_three_fault_injections(tmp_path: Path) -> None:
    repo = find_repo_root()
    site_repo = next((p / "Model2Metal-Site" for p in repo.parents if (p / "Model2Metal-Site").is_dir()), None)
    if site_repo is None:
        pytest.skip("Sibling Model2Metal-Site repo not present in this checkout")

    site_snap = tmp_path / "site_snap"
    site_snap.mkdir()
    # Export exact pinned baseline commit 09a1c5d if available, else fall back to HEAD
    commit = "09a1c5df065ff14e727a179842ff1c49df67e834"
    chk = subprocess.run(["git", "-C", str(site_repo), "cat-file", "-e", f"{commit}^{{commit}}"], check=False)
    ref = commit if chk.returncode == 0 else "HEAD"
    tar_proc = subprocess.run(["git", "-C", str(site_repo), "archive", ref], check=True, capture_output=True)
    subprocess.run(["tar", "-x", "-C", str(site_snap)], input=tar_proc.stdout, check=True)

    sys.path.insert(0, str(site_snap))
    try:
        import importlib
        build_site = importlib.import_module("build_site")

        macos14_no_zero_sudo_llm = frozenset({"m4-max:36", "m5-ultra:256"})

        def _assert_site_payload(payload: dict[str, Any]) -> None:
            assert len(payload["models"]) == 18
            for grp_k in ("best_picks", "best_picks_legacy", "best_picks_14", "best_picks_by_mac"):
                grp = payload.get(grp_k) or {}
                assert len(grp) >= 13 and all(bool(v) for v in grp.values()), (grp_k, len(grp))
                for hk, cards in grp.items():
                    if grp_k == "best_picks_14" and hk in macos14_no_zero_sudo_llm:
                        continue
                    llm_cards = [c for c in cards if c.get("slot") == "best_overall_llm"]
                    assert len(llm_cards) == 1 and llm_cards[0].get("slug") and llm_cards[0].get("plan_id"), (grp_k, hk)
            for m1_k, gname in (
                ("m1-pro:16", "best_picks"),
                ("m1-pro:16", "best_picks_legacy"),
                ("m1-pro:16", "best_picks_14"),
                ("macbook-pro-m1-pro-16gb", "best_picks_by_mac"),
            ):
                m1_llm = [c for c in payload[gname][m1_k] if c.get("slot") == "best_overall_llm"]
                assert m1_llm and m1_llm[0]["slug"] == "qwen4-35b-a3b" and m1_llm[0].get("plan_id")
            for m4_k, gname in (
                ("m4:24", "best_picks"),
                ("m4:24", "best_picks_legacy"),
                ("m4:24", "best_picks_14"),
                ("mac-mini-m4-24gb", "best_picks_by_mac"),
            ):
                assert not [c for c in payload[gname][m4_k] if c.get("slot") == "runnable_video"]
            assert payload["best_picks"] != payload["best_picks_legacy"]
            assert payload["best_picks"] != payload["best_picks_14"]

        good = build_site.build_registry_payload(repo)
        _assert_site_payload(good)

        # Fault injection 1: recommend_top_picks_for_host = None
        with patch.object(registry, "recommend_top_picks_for_host", None):
            with pytest.raises(AssertionError):
                _assert_site_payload(build_site.build_registry_payload(repo))

        # Fault injection 2: macos_version dropped -> legacy/14 collapse
        orig_fn = registry.recommend_top_picks_for_host

        def _broken_no_macos(records, ram_gb, chip_family=None, priority="balanced", gpu_cores=None, chassis=None, mac_slug=None):
            return orig_fn(records, ram_gb, chip_family=chip_family, priority=priority, gpu_cores=gpu_cores, chassis=chassis, mac_slug=mac_slug)

        with patch.object(registry, "recommend_top_picks_for_host", _broken_no_macos):
            with pytest.raises(AssertionError):
                _assert_site_payload(build_site.build_registry_payload(repo))

        # Fault injection 3: partial drop of M1 Pro 16GB LLM card while keeping image card
        partial = copy.deepcopy(good)
        for gname, hk in (
            ("best_picks", "m1-pro:16"),
            ("best_picks_legacy", "m1-pro:16"),
            ("best_picks_14", "m1-pro:16"),
            ("best_picks_by_mac", "macbook-pro-m1-pro-16gb"),
        ):
            partial[gname][hk] = [c for c in partial[gname][hk] if c.get("category") != "llm"]
        with pytest.raises(AssertionError):
            _assert_site_payload(partial)
    finally:
        sys.path.remove(str(site_snap))
        sys.modules.pop("build_site", None)


def test_validate_repository_order_duplicate_tier_rec_and_v3_chart_leaderboard(tmp_path: Path) -> None:
    # Build minimal temp repo with 2 active tier_recommended=true profiles on same machine + unregistered lossy flag
    (tmp_path / "pyproject.toml").write_text("[project]\nname='m2m-tmp'\n", encoding="utf-8")
    mdir = tmp_path / "models" / "llm" / "synth-v3"
    pdir = mdir / "profiles"
    pdir.mkdir(parents=True)
    (mdir / "README.md").write_text("# Synth\n", encoding="utf-8")
    meta = _make_meta("synth-v3", aa_score=24.0)
    (mdir / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    p1 = _make_v3_llm_profile("m4-pro-24g-a", tier_recommended=True, role_tag="daily-best", quant_quality_ref="q4")
    p2 = _make_v3_llm_profile(
        "m4-pro-24g-b",
        tier_recommended=True,
        role_tag="daily-best",
        quant_quality_ref="q4",
        launch_cmd="llama-server -m /path/to/model.gguf -c 65536 -ctk q4_0 -ctv q4_0 --host 127.0.0.1 --port 18080",
    )
    (pdir / "m4-pro-24g-a.yaml").write_text(yaml.safe_dump(p1, sort_keys=False), encoding="utf-8")
    (pdir / "m4-pro-24g-b.yaml").write_text(yaml.safe_dump(p2, sort_keys=False), encoding="utf-8")

    _, errs = validate_repository(tmp_path)
    assert any("tier_recommended=true" in e for e in errs), errs
    # Order fix: _attach_quant_quality ran BEFORE validate_profile so unregistered `-ctk q4_0` is caught!
    assert any("unregistered" in e.lower() or "fidelity" in e.lower() for e in errs), errs

    # Verify build_leaderboard._best_tg & _profile_link support "3.0" and "dedicated-max"
    repo = find_repo_root()
    sys.path.insert(0, str(repo / "scripts"))
    try:
        import build_leaderboard as bl

        p_ded = _make_v3_llm_profile(
            "m4-pro-24g-ded",
            tier_recommended=False,
            role_tag="dedicated-max",
            quant_quality_ref="q4",
        )
        p_ded["_file"] = "models/llm/synth-v3/profiles/m4-pro-24g-ded.yaml"
        tg_str, tg_v = bl._best_tg(p_ded, "llm")
        assert "v3 (5-task avg)" in tg_str and tg_v == pytest.approx(60.0)
        rec = ModelRecord(slug="synth-v3", category="llm", path=mdir, meta=meta, profiles=[p_ded])
        assert bl._profile_link(rec, p_ded).startswith("⚡ ")

        chart_root = tmp_path / "chart_repo"
        c_pdir = chart_root / "models" / "llm" / "synth-v3" / "profiles"
        c_pdir.mkdir(parents=True)
        (chart_root / "pyproject.toml").write_text("[project]\nname='m2m-chart'\n", encoding="utf-8")
        (chart_root / "models" / "llm" / "synth-v3" / "README.md").write_text("# Synth\n", encoding="utf-8")
        (chart_root / "models" / "llm" / "synth-v3" / "meta.yaml").write_text(
            yaml.safe_dump(meta, sort_keys=False), encoding="utf-8"
        )
        p_ded_clean = {k: v for k, v in p_ded.items() if not k.startswith("_")}
        (c_pdir / "m4-pro-24g-ded.yaml").write_text(yaml.safe_dump(p_ded_clean, sort_keys=False), encoding="utf-8")
        svg = charts.render_silicon_scaling_svg(chart_root, "synth-v3")
        assert "[v3.0]" in svg and "[Ded]" in svg
    finally:
        sys.path.remove(str(repo / "scripts"))
