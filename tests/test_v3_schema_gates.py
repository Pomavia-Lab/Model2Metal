"""Stage 0 contract lock tests for Model2Metal v3.0 shared primitives (expanded by Slice A)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from model2metal.bench.report import atomic_commit_file_batch
from model2metal.certify import (
    certify_machine,
    certify_profile,
    compare_same_track_evolution,
)
from model2metal.engines import (
    clamp_launch_cmd_for_usage_mode,
    decode_omlx_recipe,
    infer_engine_id,
    resolve_effective_omlx_settings_and_recipe,
)
from model2metal.registry import find_repo_root, resolve_profile_quant_quality
from model2metal.schema import (
    classify_multitask_headroom,
    classify_swap_state,
    classify_usability_tier,
    compute_usable_context,
    evaluate_fidelity_from_resolved_qq,
    extract_headline_perf,
    is_valid_v3_warm_reuse_evidence,
    resolve_effective_execution_plan,
    resolve_effective_working_set_gib,
    validate_ocp_gates,
    validate_profile,
)


def test_stage0_group1_v3_headline_perf_and_fidelity_formula() -> None:
    """Group 1: v3.0 strict `tg_avg_tok_s` extraction (never fallback to peak) & cross-base KLD exclusion."""
    v3_avg_19_peak_41 = {
        "bench_spec_version": "3.0",
        "metrics": {
            "tg_avg_tok_s": 19.0,
            "tg_peak_tok_s": 41.0,
            "pp_4k_tok_s": 210.0,
        },
    }
    perf = extract_headline_perf("llm", v3_avg_19_peak_41)
    assert perf["value"] == 19.0
    assert perf["metric_key"] == "tg_avg_tok_s"
    assert perf["mode_tag"] == "avg"
    assert perf["spec_badge"] == "v3 (5-task avg)"

    v3_missing_avg = {
        "bench_spec_version": "3.0",
        "metrics": {
            "tg_peak_tok_s": 41.0,
            "pp_4k_tok_s": 210.0,
        },
    }
    perf_missing = extract_headline_perf("llm", v3_missing_avg)
    assert perf_missing["value"] is None

    # Cross-base fine-tune derivative KLD exclusion on real Qwen4 M1 Pro 16GB profile
    repo = find_repo_root()
    q4_meta = yaml.safe_load((repo / "models/llm/qwen4-35b-a3b/meta.yaml").read_text(encoding="utf-8"))
    q4_m1 = yaml.safe_load(
        (repo / "models/llm/qwen4-35b-a3b/profiles/m1-pro-16g-llamacpp-encode-dflash2.yaml").read_text(
            encoding="utf-8"
        )
    )
    resolved_qq = resolve_profile_quant_quality(q4_meta, q4_m1)
    fid = evaluate_fidelity_from_resolved_qq("llm", q4_meta, q4_m1, resolved_qq)
    assert fid["fidelity_status"] == "passed"
    assert fid["kld_comparable"] is False
    assert fid["kld_for_tiebreak"] is None
    assert fid["fidelity_factor"] == pytest.approx(0.9005, abs=5e-4)

    # Unregistered lossy runtime flag (-ctk q4_0 without matching modifier) must mark v3.0 unmeasured
    v3_unreg = {
        "bench_spec_version": "3.0",
        "category": "llm",
        "precision_tier": "4bit",
        "recipe": {"launch_cmd": "llama-server -m foo.gguf -c 32768 -ctk q4_0 -ctv q4_0"},
    }
    fake_qq = {
        "variant": {
            "quality_eval_version": "2.1",
            "passed": True,
            "recovery_pct": 97.0,
            "min_dim_recovery_pct": 92.0,
            "kld_4domain": 0.04,
            "ref_kind": "local_bf16",
        },
        "runtime_modifiers": [],
    }
    fid_unreg = evaluate_fidelity_from_resolved_qq("llm", {"aa_score": 45.0}, v3_unreg, fake_qq)
    assert fid_unreg["fidelity_status"] == "unmeasured"
    assert fid_unreg["unregistered_lossy_flags"]


def test_stage0_group2_window_first_copilot_eligibility_and_forward_sudo_budgets() -> None:
    """Group 2: Determine actual window FIRST, then evaluate copilot/solo_desktop/authorized budgets."""
    prof_24g = {
        "profile_id": "m4-pro-24g-omlx-q4",
        "bench_spec_version": "3.0",
        "category": "llm",
        "ram_gb": 24,
        "requires_sudo": False,
        "engine": "oMLX 0.8.6rc1",
        "max_zero_swap_ctx": 65536,
        "bench_env": {"swapouts_delta": 0},
        "metrics": {
            "tg_avg_tok_s": 42.0,
            "ws_stage1_gib": 14.2,
            "pp_4k_tok_s": 600.0,
            "tg_4k_tok_s": 45.0,
            "ttft_4k_s": 6.8,
            "ws_4k_gib": 14.5,
            "pp_32k_tok_s": 540.0,
            "tg_32k_tok_s": 40.0,
            "ttft_32k_s": 22.0,
            "ws_32k_gib": 15.4,
            "pp_64k_tok_s": 480.0,
            "tg_64k_tok_s": 36.0,
            "ttft_64k_s": 28.0,
            "ws_64k_gib": 16.4,
            "effective_working_set_gib": 16.4,
        },
        "recipe": {"launch_cmd": "omlx serve --model-dir /tmp/m"},
    }
    meta = {"slug": "test-llm", "category": "llm", "native_max_ctx": 131072}

    # Default strict copilot selects 32K (15.4 <= 15.80 GiB) -> eligible=True
    plan_default = resolve_effective_execution_plan("llm", meta, prof_24g, requested_usage_mode="copilot")
    assert plan_default["scored_effective_ctx"] == 32768
    assert plan_default["effective_headroom_tier"] == "copilot"
    assert plan_default["eligible_for_requested_mode"] is True
    assert plan_default["fallback_from_copilot"] is False

    # Forcing 64K (16.4 > 15.80 GiB) under strict copilot must recalculate headroom -> solo_desktop, eligible=False!
    plan_forced_64k = resolve_effective_execution_plan(
        "llm",
        meta,
        prof_24g,
        requested_usage_mode="copilot",
        force_target_ctx=65536,
    )
    assert plan_forced_64k["scored_effective_ctx"] == 65536
    assert plan_forced_64k["effective_headroom_tier"] == "solo_desktop"
    assert plan_forced_64k["eligible_for_requested_mode"] is False
    assert plan_forced_64k["fallback_from_copilot"] is True

    # Allowing light-background solo_desktop fallback preserves requested_usage_mode='copilot' & warning
    plan_solo_fb = resolve_effective_execution_plan(
        "llm",
        meta,
        prof_24g,
        requested_usage_mode="copilot",
        target_headroom_tier="solo_desktop",
        force_target_ctx=65536,
    )
    assert plan_solo_fb["requested_usage_mode"] == "copilot"
    assert plan_solo_fb["effective_headroom_tier"] == "solo_desktop"
    assert plan_solo_fb["fallback_from_copilot"] is True
    assert plan_solo_fb["eligible_for_requested_mode"] is True

    # Invalid / unmeasured force_target_ctx must raise ValueError even when allow_manual_fallback_ctx=True
    for bad_ctx in (-1, 49152, 131072):
        with pytest.raises(ValueError):
            resolve_effective_execution_plan(
                "llm",
                meta,
                prof_24g,
                force_target_ctx=bad_ctx,
                allow_manual_fallback_ctx=True,
            )

    # Zero-sudo 18.5 GiB on 24GB (> 17.30 GiB) must NEVER borrow sudo 19.50 GiB budget
    over_24g = {
        "ram_gb": 24,
        "requires_sudo": False,
        "bench_spec_version": "2.0",
        "max_zero_swap_ctx": 32768,
        "metrics": {"pp_4k_tok_s": 400.0, "tg_avg_tok_s": 35.0, "effective_working_set_gib": 18.5},
    }
    hr_over = classify_multitask_headroom(over_24g, 24, "llm")
    assert hr_over["headroom_tier"] == "over_zero_sudo_budget"
    assert hr_over["within_authorized_budget"] is False
    plan_over_ded = resolve_effective_execution_plan("llm", meta, over_24g, requested_usage_mode="dedicated")
    assert plan_over_ded["eligible_for_requested_mode"] is False

    # 96GB zero-sudo calibrated ceiling 77.80 GiB admits E-016 77.78 GiB into solo_desktop
    hr_96g = classify_multitask_headroom(
        {"ram_gb": 96, "requires_sudo": False, "metrics": {"effective_working_set_gib": 77.78}},
        96,
        "llm",
    )
    assert hr_96g["headroom_tier"] == "solo_desktop"
    assert hr_96g["within_authorized_budget"] is True


def test_stage0_group3_integer_warm_reuse_and_v3_missing_tier_fail_closed() -> None:
    """Group 3: Unified integer warm-reuse predicate (no 0/0 bypass) & v3.0 missing single-tier metric rejection."""
    assert is_valid_v3_warm_reuse_evidence(32768, 950.0, 0, 0) is False
    assert is_valid_v3_warm_reuse_evidence(32768, 950.0, 22000, 27852) is False  # 27852 * 100 = 2785200 < 2785280
    assert is_valid_v3_warm_reuse_evidence(32768, 1000.0, 24000, 28500) is True
    assert is_valid_v3_warm_reuse_evidence(32768, 1000.0, 22799, 28500) is False  # < 80%
    assert is_valid_v3_warm_reuse_evidence(32768, 2000.1, 28500, 28500) is False

    for eng_name, cmd in (
        ("oMLX 0.8.6rc1", "omlx serve --model-dir /tmp/m"),
        ("llama.cpp", "llama-server -m foo.gguf -c 65536"),
    ):
        base_v3 = {
            "bench_spec_version": "3.0",
            "category": "llm",
            "ram_gb": 24,
            "requires_sudo": False,
            "engine": eng_name,
            "max_zero_swap_ctx": 65536,
            "bench_env": {"swapouts_delta": 0},
            "metrics": {
                "ws_stage1_gib": 9.0,
                "pp_4k_tok_s": 500.0,
                "tg_4k_tok_s": 40.0,
                "ttft_4k_s": 8.0,
                "ws_4k_gib": 9.2,
                "pp_32k_tok_s": 450.0,
                "tg_32k_tok_s": 36.0,
                "ttft_32k_s": 45.0,
                "ttft_warm_32k_ms": 1000.0,
                "warm_prompt_tokens_32k": 28500,
                "warm_cached_tokens_32k": 24000,
                "ws_32k_gib": 12.5,
                "pp_64k_tok_s": 410.0,
                "tg_64k_tok_s": 33.0,
                "ttft_64k_s": 29.0,
                "ws_64k_gib": 14.8,
                "effective_working_set_gib": 14.8,
            },
            "recipe": {"launch_cmd": cmd},
        }
        assert compute_usable_context(base_v3)["usable_ctx"] == 65536

        # Deleting ws_64k_gib must fail-closed to None for target_ctx=65536 (never borrow 9.0 GiB stage1!)
        no_ws64 = {**base_v3, "metrics": {k: v for k, v in base_v3["metrics"].items() if k != "ws_64k_gib"}}
        assert resolve_effective_working_set_gib(no_ws64, 24, target_ctx=65536) is None
        assert compute_usable_context(no_ws64)["usable_ctx"] == 32768

        # Deleting tg_64k_tok_s must also reject 64K
        no_tg64 = {**base_v3, "metrics": {k: v for k, v in base_v3["metrics"].items() if k != "tg_64k_tok_s"}}
        assert compute_usable_context(no_tg64)["usable_ctx"] == 32768

    # Trusted Wheel catalog swap_state restoration vs malformed missing state
    assert classify_swap_state({"_catalog_qq_resolved": True, "swap_state": "zero_swap"}) == {
        "state": "zero_swap",
        "swapouts_delta": 0,
        "swap_scope": None,
        "zero_swap_verified": True,
    }
    assert classify_swap_state({"_catalog_qq_resolved": True})["state"] == "invalid"


def test_stage0_group4_atomic_commit_file_batch_rollback_and_engine_primitives(tmp_path: Path) -> None:
    """Group 4: Multi-file `atomic_commit_file_batch` rolls back existing bytes & unlinks new files on any OSError."""
    existing_yaml = tmp_path / "m4-24g.yaml"
    existing_report = tmp_path / "m4-24g.report.json"
    new_jsonl = tmp_path / "m4-24g.sanitized.jsonl"

    orig_yaml_bytes = b"profile_id: m4-24g\nbench_spec_version: '2.0'\n"
    orig_report_bytes = b'{"bench_spec_version": "2.0"}\n'
    existing_yaml.write_bytes(orig_yaml_bytes)
    existing_report.write_bytes(orig_report_bytes)
    yaml_sha = hashlib.sha256(orig_yaml_bytes).hexdigest()
    rep_sha = hashlib.sha256(orig_report_bytes).hexdigest()

    for fail_at in (0, 1, 2):
        s_yaml = tmp_path / f".staged_{fail_at}.yaml.tmp"
        s_rep = tmp_path / f".staged_{fail_at}.report.tmp"
        s_jsonl = tmp_path / f".staged_{fail_at}.jsonl.tmp"
        s_yaml.write_bytes(b"profile_id: m4-24g\nbench_spec_version: '3.0'\n")
        s_rep.write_bytes(b'{"bench_spec_version": "3.0"}\n')
        s_jsonl.write_bytes(b'{"event": "context_curve"}\n')

        real_replace = os.replace
        call_counter = {"n": 0}

        def _faulty_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            idx = call_counter["n"]
            call_counter["n"] += 1
            if idx == fail_at:
                raise OSError(f"injected os.replace failure at position {fail_at}")
            real_replace(src, dst)

        with patch("model2metal.bench.report.os.replace", side_effect=_faulty_replace):
            with pytest.raises(OSError, match=f"position {fail_at}"):
                atomic_commit_file_batch(
                    [
                        (s_yaml, existing_yaml),
                        (s_rep, existing_report),
                        (s_jsonl, new_jsonl),
                    ]
                )

        assert hashlib.sha256(existing_yaml.read_bytes()).hexdigest() == yaml_sha
        assert hashlib.sha256(existing_report.read_bytes()).hexdigest() == rep_sha
        assert not new_jsonl.exists()
        leftovers = [
            p.name
            for p in tmp_path.iterdir()
            if p.name.endswith((".tmp", ".bak")) or p.name.startswith(".m2m_tx.")
        ]
        assert leftovers == []

    # Clean commit succeeds and leaves zero temp/backup files
    s_yaml = tmp_path / ".ok.yaml.tmp"
    s_rep = tmp_path / ".ok.report.tmp"
    s_jsonl = tmp_path / ".ok.jsonl.tmp"
    s_yaml.write_bytes(b"profile_id: m4-24g\nbench_spec_version: '3.0'\n")
    s_rep.write_bytes(b'{"bench_spec_version": "3.0"}\n')
    s_jsonl.write_bytes(b'{"event": "ok"}\n')
    committed = atomic_commit_file_batch(
        [(s_yaml, existing_yaml), (s_rep, existing_report), (s_jsonl, new_jsonl)]
    )
    assert committed == [existing_yaml, existing_report, new_jsonl]
    assert new_jsonl.read_bytes() == b'{"event": "ok"}\n'
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    # Engine identification & oMLX base-dict merge contract sanity
    assert infer_engine_id("mlx-lm 0.22", {}) == "mlx-lm"
    assert infer_engine_id("vllm-mlx", {}) == "vllm-mlx"
    repo = find_repo_root()
    omlx_prof = next(
        yaml.safe_load(p.read_text(encoding="utf-8"))
        for p in sorted(repo.glob("models/llm/*/profiles/*.yaml"))
        if "omlx_recipe" in (yaml.safe_load(p.read_text(encoding="utf-8")).get("recipe") or {})
    )
    orig_dec = decode_omlx_recipe(omlx_prof["recipe"]["omlx_recipe"])
    resolved_omlx = resolve_effective_omlx_settings_and_recipe(omlx_prof, usage_mode="dedicated")
    new_dec = decode_omlx_recipe(resolved_omlx["omlx_recipe"])
    for k, v in orig_dec.items():
        if k != "max_context_window":
            assert new_dec.get(k) == v

    muse = yaml.safe_load(
        (repo / "models/llm/muse-spark-open-816b/profiles/m5-ultra-256g-ud-iq2-xxs-llamacpp.yaml").read_text(
            encoding="utf-8"
        )
    )
    clamped_cmd, _ = clamp_launch_cmd_for_usage_mode(
        muse["recipe"]["launch_cmd"],
        muse,
        usage_mode="dedicated",
        ram_gb=256,
    )
    assert "-c 32768" in clamped_cmd


# =============================================================================
# Slice A Deterministic Boundary & Anti-Regression Tests (B-01..B-25)
# =============================================================================

_HEX64 = "a1b2c3d4e5f60123456789abcdef0123456789abcdef0123456789abcdef0123"


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _make_v3_meta(*, with_qq: bool = True, variant_passed: bool | None = True) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "slug": "qwen4-35b-a3b",
        "name": "Qwen4-35B-A3B",
        "category": "llm",
        "family": "Qwen4",
        "params": "35B MoE (3B active)",
        "source_repo": "Qwen/Qwen4-35B-A3B",
        "license": "Apache-2.0",
        "min_ram_gb": 16,
        "native_max_ctx": 262144,
        "summary": "35B MoE test model.",
    }
    if with_qq:
        meta["quant_quality"] = {
            "variants": {
                "oq4h-fp16": {
                    "hf_repo": "Qwen/Qwen4-35B-A3B",
                    "quantization": "oQ4h-mtp",
                    "precision_tier": "4bit",
                    "quality_eval_version": "2.1",
                    "passed": variant_passed,
                    "recovery_pct": 98.5,
                    "min_dim_recovery_pct": 95.0,
                    "kld_4domain": 0.022,
                    "ref_kind": "local_bf16",
                },
                "gguf-q4": {
                    "hf_repo": "Qwen/Qwen4-35B-A3B",
                    "quantization": "UD-Q4_K_XL",
                    "precision_tier": "4bit",
                    "quality_eval_version": "2.1",
                    "passed": variant_passed,
                    "recovery_pct": 97.4,
                    "min_dim_recovery_pct": 94.0,
                    "kld_4domain": 0.031,
                    "ref_kind": "local_bf16",
                },
            },
            "runtime_modifiers": {
                "nvfp4-kv": {
                    "match": "nvfp4",
                    "quality_eval_version": "2.1",
                    "passed": True,
                    "logit_kld_delta": 0.02,
                    "needle_16k_pct": 98.0,
                    "needle_32k_pct": 92.0,
                    "ifeval_16k_delta_pp": -10.0,
                },
            },
        }
    return meta


def _make_v3_llm_profile(
    profile_id: str = "m4-24g-oq4h-v3",
    *,
    ram_gb: int = 24,
    chip: str = "Apple M4 (10-core GPU)",
    gpu_cores: int = 10,
    engine: str = "oMLX 0.8.6rc2",
    quantization: str = "oQ4h-mtp",
    launch_cmd: str = "omlx serve --model Qwen/Qwen4-35B-A3B --max-context 65536",
    max_zero_swap_ctx: int = 65536,
    role_tag: str = "daily-best",
    tier_recommended: bool = True,
    recommended: bool = False,
    requires_sudo: bool = False,
    tg_avg: float = 96.0,
    ws_map: dict[int, float] | None = None,
    ttft_map: dict[int, float] | None = None,
    warm_map: dict[int, tuple[float, int, int]] | None = None,
    extra_metrics: dict[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    tiers = [4096]
    if max_zero_swap_ctx == 16384:
        tiers.append(16384)
    else:
        for t in (32768, 65536, 131072, 262144):
            if t <= max_zero_swap_ctx:
                tiers.append(t)
        if max_zero_swap_ctx not in tiers:
            tiers.append(max_zero_swap_ctx)
    ws_map = ws_map or {t: round(14.0 + 0.3 * i, 2) for i, t in enumerate(tiers)}
    ttft_map = ttft_map or {t: round(6.5 + 5.0 * i, 2) for i, t in enumerate(tiers)}
    warm_map = warm_map or {}

    metrics: dict[str, Any] = {
        "tg_avg_tok_s": tg_avg,
        "tg_median_tok_s": tg_avg,
        "tg_peak_tok_s": round(tg_avg + 4.0, 2),
        "tg_peak_task": "code_py",
        "tg_by_task": {
            "code_py": round(tg_avg + 4.0, 2),
            "code_rust": round(tg_avg + 2.0, 2),
            "math_reason": tg_avg,
            "structured_json": round(tg_avg - 2.0, 2),
            "prose_en": round(tg_avg - 4.0, 2),
        },
        "ws_stage1_gib": round(min(ws_map.values()) - 0.3, 2),
    }
    max_ws = 0.0
    for idx, t in enumerate(tiers):
        tag = f"{t // 1024}k" if t % 1024 == 0 else f"{t}tok"
        w = float(ws_map[t])
        max_ws = max(max_ws, w)
        metrics[f"pp_{tag}_tok_s"] = round(520.0 - 15.0 * idx, 2)
        metrics[f"tg_{tag}_tok_s"] = round(max(25.0, tg_avg - 3.0 * idx), 2)
        metrics[f"ttft_{tag}_s"] = float(ttft_map[t])
        metrics[f"ws_{tag}_gib"] = w
        if t in warm_map:
            w_ms, w_c, w_p = warm_map[t]
            metrics[f"ttft_warm_{tag}_ms"] = w_ms
            metrics[f"warm_cached_tokens_{tag}"] = w_c
            metrics[f"warm_prompt_tokens_{tag}"] = w_p

    metrics["effective_working_set_gib"] = round(max_ws, 2)
    metrics["peak_wired_gb"] = round(max_ws, 2)
    if extra_metrics:
        metrics.update(extra_metrics)

    doc: dict[str, Any] = {
        "profile_id": profile_id,
        "bench_spec_version": "3.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": chip,
        "gpu_cores": gpu_cores,
        "ram_gb": ram_gb,
        "min_ram_gb": ram_gb,
        "requires_sudo": requires_sudo,
        "engine": engine,
        "quantization": quantization,
        "precision_tier": "4bit",
        "mode": "pure-ram",
        "max_zero_swap_ctx": max_zero_swap_ctx,
        "tier_recommended": tier_recommended,
        "recommended": recommended,
        "role_tag": role_tag,
        "contributor": "@nnzbw",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-31",
        "bench_env": {
            "timing_source": "client_sse_usage",
            "sampling": "temp=0.0 (greedy) + temp=0.7 verification",
            "tasks": ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"],
            "max_tokens": 384,
            "prompt_token_tolerance_pct": 1.1,
            "cold_cache_violations": 0,
            "swapouts_delta": 0,
            "thermal_state": "nominal",
            "background_load": "idle",
            "evidence_ref": f"release:evidence-v3/{profile_id}.sanitized.jsonl",
            "evidence_sha256": _HEX64,
        },
        "metrics": metrics,
        "quality_check": {"passed": True, "summary": "5-task deterministic + 0% n-gram loop"},
        "recipe": {"launch_cmd": launch_cmd},
        "notes": "v3.0 test profile",
    }
    doc.update(overrides)
    return doc


def _make_v3_companion_report(
    profile: dict[str, Any],
    *,
    tested_server_ctx_limit: int | None = None,
    tested_max_memory_mib: int | None = None,
    tier_overrides: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    metrics = profile["metrics"]
    max_ctx = int(profile["max_zero_swap_ctx"])
    tiers = [4096]
    if max_ctx == 16384:
        tiers.append(16384)
    else:
        for t in (32768, 65536, 131072, 262144):
            if t <= max_ctx and f"pp_{t // 1024}k_tok_s" in metrics:
                tiers.append(t)

    curve: dict[str, dict[str, Any]] = {}
    for t in tiers:
        tag = f"{t // 1024}k" if t % 1024 == 0 else f"{t}tok"
        reserve = 512 if t >= 65536 else (384 if t >= 32768 else (224 if t >= 16384 else 128))
        eff_t = t - reserve if (tested_server_ctx_limit and t >= tested_server_ctx_limit) else t
        ent: dict[str, Any] = {
            "nominal_target_tokens": t,
            "effective_prompt_target": eff_t,
            "prompt_tokens": eff_t,
            "error_pct": 0.0,
            "within_tolerance": True,
            "cached_tokens": 0,
            "pp_tok_s": metrics[f"pp_{tag}_tok_s"],
            "tg_tok_s": metrics[f"tg_{tag}_tok_s"],
            "ttft_s": metrics[f"ttft_{tag}_s"],
            "effective_working_set_gib": metrics[f"ws_{tag}_gib"],
            "swapouts_delta": 0,
        }
        if f"ttft_warm_{tag}_ms" in metrics:
            ent["turn2_warm_reuse"] = {
                "ttft_warm_ms": metrics[f"ttft_warm_{tag}_ms"],
                "warm_cached_tokens": metrics[f"warm_cached_tokens_{tag}"],
                "warm_prompt_tokens": metrics[f"warm_prompt_tokens_{tag}"],
            }
        if tier_overrides and t in tier_overrides:
            ent.update(tier_overrides[t])
        curve[str(t)] = ent

    return {
        "bench_spec_version": "3.0",
        "mode": "full",
        "category": "llm",
        "slug": "qwen4-35b-a3b",
        "evidence_sha256": profile["bench_env"]["evidence_sha256"],
        "tested_server_ctx_limit": tested_server_ctx_limit,
        "tested_max_memory_mib": tested_max_memory_mib,
        "context_curve": curve,
        "metrics": deepcopy(metrics),
    }


def _init_v3_mini_repo(tmp_path: Path, *, with_qq: bool = True, variant_passed: bool | None = True) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "model2metal"\nversion = "0.3.0"\n', encoding="utf-8")
    _write_yaml(
        repo / "models" / "llm" / "qwen4-35b-a3b" / "meta.yaml",
        _make_v3_meta(with_qq=with_qq, variant_passed=variant_passed),
    )
    (repo / "models" / "llm" / "qwen4-35b-a3b" / "README.md").write_text("# Qwen4-35B-A3B\n", encoding="utf-8")
    return repo


def test_b01_mmap_false_low_footprint_dual_caliber_headroom() -> None:
    """B-01: llama.cpp mmap false-low footprint (1.24 GiB vs net-delta Wired 10.61 GiB @ 16GB) -> solo_desktop."""
    prof = {
        "profile_id": "m1-pro-16g-llamacpp-mmap",
        "bench_spec_version": "3.0",
        "category": "llm",
        "ram_gb": 16,
        "requires_sudo": False,
        "metrics": {
            "peak_true_footprint_gib": 1.24,
            "net_delta_wired_gib": 10.61,
            "peak_wired_gb": 12.71,
        },
    }
    ws = resolve_effective_working_set_gib(prof, 16)
    assert ws == pytest.approx(10.61, abs=1e-4)
    hr = classify_multitask_headroom(prof, 16, "llm")
    assert hr["working_set_gib"] == pytest.approx(10.61, abs=1e-4)
    assert hr["headroom_tier"] == "solo_desktop"
    assert hr["within_authorized_budget"] is True
    assert hr["copilot_budget_gib"] == pytest.approx(10.00, abs=1e-4)


def test_b02_dynamic_omlx_24gb_single_run_to_256k_and_copilot_lock() -> None:
    """B-02: Dynamic oMLX 24GB single run up to 256K (64K=15.4 GiB, 256K TTFT=75s) locks copilot window to 64K."""
    meta = _make_v3_meta()
    prof = _make_v3_llm_profile(
        "m4-pro-24g-omlx-256k",
        ram_gb=24,
        engine="oMLX 0.8.6rc2",
        launch_cmd="omlx serve --model Qwen/Qwen4-35B-A3B",
        max_zero_swap_ctx=262144,
        ws_map={4096: 13.8, 32768: 14.6, 65536: 15.4, 131072: 16.4, 262144: 17.0},
        ttft_map={4096: 6.0, 32768: 18.0, 65536: 27.0, 131072: 70.0, 262144: 75.0},
    )
    prof["bench_env"]["tested_server_ctx_limit"] = 262144
    ctx = compute_usable_context(prof, meta, resolve_profile_quant_quality(meta, prof), ram_gb=24)
    assert ctx["usable_ctx"] == 65536
    assert ctx["copilot_usable_ctx"] == 65536
    assert ctx["limiting_wall"] == "interactive_wall"

    omlx_res = resolve_effective_omlx_settings_and_recipe(prof, usage_mode="copilot", ram_gb=24, meta=meta)
    dec = decode_omlx_recipe(omlx_res["omlx_recipe"])
    assert dec["max_context_window"] == 65536


def test_b04_l1_constrained_16k_forbids_recommendation_while_legacy_16k_preserved(tmp_path: Path) -> None:
    """B-04: v3.0 L1_constrained_16k forces tier_recommended=False & recommended=False; legacy 16K unaffected."""
    meta = _make_v3_meta()
    prof_16k = _make_v3_llm_profile(
        "m6-24g-qwen38-16k",
        ram_gb=24,
        max_zero_swap_ctx=16384,
        launch_cmd="omlx serve --model Qwen/Qwen4-35B-A3B --max-context 16384",
        role_tag="low-ram",
        tier_recommended=False,
        recommended=False,
        ws_map={4096: 14.0, 16384: 15.2},
        ttft_map={4096: 8.0, 16384: 38.0},
        warm_map={16384: (950.0, 13200, 15000)},
    )
    qq = resolve_profile_quant_quality(meta, prof_16k)
    ctx_16k = compute_usable_context(prof_16k, meta, qq, ram_gb=24)
    assert ctx_16k["usable_ctx"] == 16384
    assert ctx_16k["ctx_tier"] == "L1_constrained_16k"

    p_path = Path("models/llm/qwen4-35b-a3b/profiles/m6-24g-qwen38-16k.yaml")
    assert validate_profile(prof_16k, "llm", p_path, meta=meta, resolved_qq=qq) == []

    # Setting tier_recommended=True or recommended=True on v3.0 L1_constrained_16k must fail
    bad_rec = deepcopy(prof_16k)
    bad_rec["tier_recommended"] = True
    bad_rec["recommended"] = True
    bad_rec["role_tag"] = "daily-best"
    errs_v = validate_profile(bad_rec, "llm", p_path, meta=meta, resolved_qq=qq)
    assert any("L1_constrained_16k" in e and "tier_recommended" in e for e in errs_v)
    assert any("L1_constrained_16k" in e and "recommended: false" in e for e in errs_v)
    errs_ocp = validate_ocp_gates(
        bad_rec, "llm", p_path, roofline_info={"primary_pct": 80.0}, meta=meta, resolved_qq=qq
    )
    assert any("usable_ctx >= 32768" in e for e in errs_ocp)

    # Legacy 2.0 16K profile with tier_recommended=True on 24GB remains valid (zero regression)
    legacy_16k = {
        "profile_id": "m4-24g-legacy-16k",
        "bench_spec_version": "2.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": "Apple M4",
        "ram_gb": 24,
        "requires_sudo": False,
        "engine": "Splash v1.8.0",
        "quantization": "oQ4h-mtp",
        "precision_tier": "4bit",
        "mode": "pure-ram",
        "max_zero_swap_ctx": 16384,
        "tier_recommended": True,
        "role_tag": "daily-best",
        "bench_env": {
            "swapouts_delta": 0,
            "cold_cache_violations": 0,
            "prompt_token_tolerance_pct": 1.0,
            "thermal_state": "nominal",
        },
        "metrics": {
            "tg_avg_tok_s": 50.0,
            "tg_by_task": {"code_py": 52.0, "code_rust": 51.0, "math_reason": 50.0, "structured_json": 49.0, "prose_en": 48.0},
            "pp_4k_tok_s": 400.0,
            "peak_wired_gb": 16.0,
        },
        "quality_check": {"passed": True, "summary": "ok"},
        "recipe": {"launch_cmd": "splash serve --max-context 16384"},
    }
    lp = Path("models/llm/qwen4-35b-a3b/profiles/m4-24g-legacy-16k.yaml")
    assert validate_profile(legacy_16k, "llm", lp) == []
    assert validate_ocp_gates(legacy_16k, "llm", lp, roofline_info={"primary_pct": 75.0}) == []


def test_b05_v3_avg19_peak41_strict_avg_usability_and_gate3_gate4_rejection() -> None:
    """B-05: v3.0 avg=19 / peak=41 (ctx=4096, Roofline 55% no audit) -> strictly 19, usable, Gate 3 & Gate 4 fail."""
    meta = _make_v3_meta()
    prof = _make_v3_llm_profile(
        "m4-24g-v3-avg19-peak41",
        max_zero_swap_ctx=4096,
        launch_cmd="omlx serve --model Qwen/Qwen4-35B-A3B --max-context 4096",
        tg_avg=19.0,
        ws_map={4096: 14.0},
        ttft_map={4096: 8.0},
        extra_metrics={"tg_peak_tok_s": 41.0},
    )
    perf = extract_headline_perf("llm", prof)
    assert perf["value"] == 19.0
    assert perf["metric_key"] == "tg_avg_tok_s"
    assert perf["mode_tag"] == "avg"
    assert perf["spec_badge"] == "v3 (5-task avg)"

    ut = classify_usability_tier("llm", prof)
    assert ut["tier"] == "usable"  # Must NOT become 'smooth' from peak 41.0!

    qq = resolve_profile_quant_quality(meta, prof)
    p_path = Path("models/llm/qwen4-35b-a3b/profiles/m4-24g-v3-avg19-peak41.yaml")
    v_errs = validate_profile(prof, "llm", p_path, meta=meta, resolved_qq=qq)
    assert any("max_zero_swap_ctx >= 16384" in e for e in v_errs)

    ocp_errs = validate_ocp_gates(
        prof,
        "llm",
        p_path,
        roofline_info={"primary_pct": 55.0, "gate": "kernel_bottleneck"},
        meta=meta,
        resolved_qq=qq,
    )
    assert any("Gate 3" in e and "bottleneck_audit" in e for e in ocp_errs)
    assert any("Gate 4" in e and "usable_ctx >= 32768" in e for e in ocp_errs)


def test_b06_unmeasured_variant_and_unregistered_lossy_flag_rejected_all_entries(tmp_path: Path) -> None:
    """B-06: Unmeasured variant (passed=None) & unregistered -ctk q4_0 rejected by schema, OCP, certify, verify_challenge_pr."""
    scripts_dir = str(find_repo_root() / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import verify_challenge_pr  # type: ignore

    # Case 1: Variant has passed: None (unmeasured)
    repo_unm = _init_v3_mini_repo(tmp_path / "unmeasured", with_qq=True, variant_passed=None)
    meta_unm = yaml.safe_load((repo_unm / "models/llm/qwen4-35b-a3b/meta.yaml").read_text(encoding="utf-8"))
    prof_unm = _make_v3_llm_profile("m4-24g-v3-unmeasured")
    qq_unm = resolve_profile_quant_quality(meta_unm, prof_unm)
    assert evaluate_fidelity_from_resolved_qq("llm", meta_unm, prof_unm, qq_unm)["fidelity_status"] == "unmeasured"

    p_unm = _write_yaml(repo_unm / "models/llm/qwen4-35b-a3b/profiles/m4-24g-v3-unmeasured.yaml", prof_unm)
    assert any("fidelity_status" in e for e in validate_profile(prof_unm, "llm", p_unm, meta=meta_unm, resolved_qq=qq_unm))
    assert any(
        "fidelity_status" in e
        for e in validate_ocp_gates(prof_unm, "llm", p_unm, roofline_info={"primary_pct": 80.0}, meta=meta_unm, resolved_qq=qq_unm)
    )
    cert_unm = certify_profile(p_unm, repo_root=repo_unm)
    assert cert_unm["passed"] is False
    assert cert_unm["gates"]["gate_2"]["passed"] is False
    pr_unm = verify_challenge_pr.evaluate_candidate(repo_unm, p_unm)
    assert pr_unm["schema_ok"] is False
    assert any("fidelity_status" in e for e in pr_unm["errors"])

    # Case 2: Variant passed=True, but launch_cmd has unregistered lossy flag `-ctk q4_0 -ctv q4_0`
    repo_flag = _init_v3_mini_repo(tmp_path / "unreg_flag", with_qq=True, variant_passed=True)
    meta_flag = yaml.safe_load((repo_flag / "models/llm/qwen4-35b-a3b/meta.yaml").read_text(encoding="utf-8"))
    prof_flag = _make_v3_llm_profile(
        "m4-24g-v3-unreg-q4kv",
        engine="llama.cpp b13171",
        quantization="UD-Q4_K_XL",
        launch_cmd="llama-server -m qwen4.gguf -c 65536 -ctk q4_0 -ctv q4_0",
    )
    qq_flag = resolve_profile_quant_quality(meta_flag, prof_flag)
    fid_flag = evaluate_fidelity_from_resolved_qq("llm", meta_flag, prof_flag, qq_flag)
    assert fid_flag["fidelity_status"] == "unmeasured"
    assert fid_flag["unregistered_lossy_flags"]

    p_flag = _write_yaml(repo_flag / "models/llm/qwen4-35b-a3b/profiles/m4-24g-v3-unreg-q4kv.yaml", prof_flag)
    assert any("fidelity_status" in e for e in validate_profile(prof_flag, "llm", p_flag, meta=meta_flag, resolved_qq=qq_flag))
    assert any(
        "fidelity_status" in e
        for e in validate_ocp_gates(prof_flag, "llm", p_flag, roofline_info={"primary_pct": 80.0}, meta=meta_flag, resolved_qq=qq_flag)
    )
    cert_flag = certify_profile(p_flag, repo_root=repo_flag)
    assert cert_flag["passed"] is False
    assert cert_flag["gates"]["gate_2"]["passed"] is False
    pr_flag = verify_challenge_pr.evaluate_candidate(repo_flag, p_flag)
    assert pr_flag["schema_ok"] is False
    assert any("fidelity_status" in e for e in pr_flag["errors"])


def test_b10_nvfp4_kv_provisional_degradation_cap_semantic_isolation() -> None:
    """B-10: Qwen4 nvfp4_kv modifier with ifeval_16k_delta_pp=-10.0 caps usable_ctx at 32768 with provisional source."""
    meta = _make_v3_meta()
    prof = _make_v3_llm_profile(
        "m4-24g-splash-nvfp4",
        engine="Splash v1.8.0",
        quantization="UD-Q4_K_XL (--kv-format nvfp4)",
        launch_cmd="splash serve --model demo --kv-format nvfp4 --max-context 65536",
        max_zero_swap_ctx=65536,
    )
    qq = resolve_profile_quant_quality(meta, prof)
    ctx = compute_usable_context(prof, meta, qq, ram_gb=24)
    assert ctx["quality_ctx_cap"] == 32768
    assert ctx["quality_ctx_source"] == "provisional_kv_degradation_cap"
    assert ctx["usable_ctx"] == 32768
    assert ctx["limiting_wall"] == "quality_cap"


def test_b14_16k_cannot_borrow_32k_warm_reuse_evidence() -> None:
    """B-14: 16K tier with 30s < TTFT <= 60s MUST NOT borrow 32K warm-reuse triple."""
    meta = _make_v3_meta()
    prof_no_16k_warm = _make_v3_llm_profile(
        "m4-24g-16k-no-own-warm",
        max_zero_swap_ctx=32768,
        launch_cmd="omlx serve --model Qwen/Qwen4-35B-A3B --max-context 32768",
        ws_map={4096: 13.8, 32768: 15.0},
        ttft_map={4096: 7.0, 32768: 42.0},
        warm_map={32768: (900.0, 25000, 29000)},
    )
    # Inject 16K tier with TTFT=44s (requires warm relaxation) but NO 16K warm triple (only 32K has one!)
    prof_no_16k_warm["metrics"].update(
        {"pp_16k_tok_s": 490.0, "tg_16k_tok_s": 88.0, "ttft_16k_s": 44.0, "ws_16k_gib": 14.4}
    )
    qq = resolve_profile_quant_quality(meta, prof_no_16k_warm)
    ctx_fail = compute_usable_context(prof_no_16k_warm, meta, qq, ram_gb=24)
    assert ctx_fail["usable_ctx"] is None
    assert 16384 not in ctx_fail["passed_interactive_tiers"]

    # Adding <80% 16K warm ratio also fails
    prof_low_ratio = deepcopy(prof_no_16k_warm)
    prof_low_ratio["metrics"].update(
        {"ttft_warm_16k_ms": 800.0, "warm_cached_tokens_16k": 11000, "warm_prompt_tokens_16k": 15000}
    )
    assert compute_usable_context(prof_low_ratio, meta, qq, ram_gb=24)["usable_ctx"] is None

    # Adding valid >=80% 16K warm triple passes 16K and 32K
    prof_ok = deepcopy(prof_no_16k_warm)
    prof_ok["metrics"].update(
        {"ttft_warm_16k_ms": 800.0, "warm_cached_tokens_16k": 13000, "warm_prompt_tokens_16k": 15000}
    )
    assert compute_usable_context(prof_ok, meta, qq, ram_gb=24)["usable_ctx"] == 32768


def test_b19_preallocated_anti_chimera_and_gate1_companion_report_equivalence(tmp_path: Path) -> None:
    """B-19: Gate 1 companion .report.json catches single-field swaps of ctx, --max-memory, warm tokens, ws, swapouts & duplicate flags."""
    repo = _init_v3_mini_repo(tmp_path)
    pdir = repo / "models/llm/qwen4-35b-a3b/profiles"
    pid = "m4-24g-splash-64k-v3"

    base_prof = _make_v3_llm_profile(
        pid,
        engine="Splash v1.8.0",
        quantization="UD-Q4_K_XL",
        launch_cmd="splash serve --model Qwen/Qwen4-35B-A3B --max-context 65536 --max-memory 18000M",
        max_zero_swap_ctx=65536,
        role_tag="daily-best",
        tier_recommended=True,
        ws_map={4096: 13.8, 32768: 14.6, 65536: 15.4},
        ttft_map={4096: 7.0, 32768: 22.0, 65536: 44.0},
        warm_map={65536: (920.0, 56000, 64000)},
    )
    base_rep = _make_v3_companion_report(
        base_prof,
        tested_server_ctx_limit=65536,
        tested_max_memory_mib=18000,
        # Also verify recalibrated 4096 tier (3968 target, 3976 actual -> 0.20% <= 2.0%, >= 3840 lower bound) passes!
        tier_overrides={
            4096: {
                "nominal_target_tokens": 4096,
                "effective_prompt_target": 3968,
                "prompt_tokens": 3976,
            }
        },
    )

    # 0. Clean matching profile + companion .report.json PASSES all 5 gates!
    p_file = _write_yaml(pdir / f"{pid}.yaml", base_prof)
    r_file = pdir / f"{pid}.report.json"
    r_file.write_text(json.dumps(base_rep, indent=2), encoding="utf-8")
    cert_ok = certify_profile(p_file, repo_root=repo)
    assert cert_ok["passed"] is True, cert_ok["errors"]

    # 1. Same window (65536) but swapped --max-memory (15800M in YAML vs 18000 MiB in report) -> FAIL Gate 1
    bad_mem = deepcopy(base_prof)
    bad_mem["recipe"]["launch_cmd"] = "splash serve --model Qwen/Qwen4-35B-A3B --max-context 65536 --max-memory 15800M"
    _write_yaml(p_file, bad_mem)
    c_mem = certify_profile(p_file, repo_root=repo)
    assert c_mem["gates"]["gate_1"]["passed"] is False
    assert any("tested_max_memory_mib" in e for e in c_mem["gates"]["gate_1"]["errors"])

    # 2. Tested 64K in report, wrote --max-context 131072 in YAML -> FAIL Gate 1
    bad_ctx = deepcopy(base_prof)
    bad_ctx["recipe"]["launch_cmd"] = "splash serve --model Qwen/Qwen4-35B-A3B --max-context 131072 --max-memory 18000M"
    _write_yaml(p_file, bad_ctx)
    c_ctx = certify_profile(p_file, repo_root=repo)
    assert c_ctx["gates"]["gate_1"]["passed"] is False
    assert any("tested_server_ctx_limit" in e for e in c_ctx["gates"]["gate_1"]["errors"])

    # 3. Tampered warm_cached_tokens numerator in YAML vs companion report -> FAIL Gate 1
    bad_warm = deepcopy(base_prof)
    bad_warm["metrics"]["warm_cached_tokens_64k"] = 58000
    _write_yaml(p_file, bad_warm)
    c_warm = certify_profile(p_file, repo_root=repo)
    assert c_warm["gates"]["gate_1"]["passed"] is False
    assert any("warm_cached_tokens_64k" in e for e in c_warm["gates"]["gate_1"]["errors"])

    # 4. Duplicate/conflicting context flag `-c 65536 -c 131072` -> FAIL validate_profile & Gate 1
    bad_dup = deepcopy(base_prof)
    bad_dup["recipe"]["launch_cmd"] = "llama-server -m qwen4.gguf -c 65536 -c 131072"
    bad_dup["engine"] = "llama.cpp b13171"
    _write_yaml(p_file, bad_dup)
    c_dup = certify_profile(p_file, repo_root=repo)
    assert c_dup["gates"]["gate_1"]["passed"] is False
    assert any("conflicting context window flags" in e for e in c_dup["gates"]["gate_1"]["errors"])

    # 5. Restore clean YAML and test companion report calibration lower bound, >2% error, missing ws, and non-zero swapouts
    _write_yaml(p_file, base_prof)

    rep_short = deepcopy(base_rep)
    rep_short["context_curve"]["4096"]["effective_prompt_target"] = 3500  # < 4096 - 128 - 128 = 3840
    rep_short["context_curve"]["4096"]["prompt_tokens"] = 3500
    r_file.write_text(json.dumps(rep_short), encoding="utf-8")
    c_short = certify_profile(p_file, repo_root=repo)
    assert c_short["gates"]["gate_1"]["passed"] is False
    assert any("anti-short-prompt" in e for e in c_short["gates"]["gate_1"]["errors"])

    rep_tol = deepcopy(base_rep)
    rep_tol["context_curve"]["4096"]["prompt_tokens"] = 4080  # > 2.0% above 3968
    r_file.write_text(json.dumps(rep_tol), encoding="utf-8")
    c_tol = certify_profile(p_file, repo_root=repo)
    assert c_tol["gates"]["gate_1"]["passed"] is False
    assert any("> 2.0%" in e for e in c_tol["gates"]["gate_1"]["errors"])

    rep_nows = deepcopy(base_rep)
    del rep_nows["context_curve"]["32768"]["effective_working_set_gib"]
    r_file.write_text(json.dumps(rep_nows), encoding="utf-8")
    c_nows = certify_profile(p_file, repo_root=repo)
    assert c_nows["gates"]["gate_1"]["passed"] is False
    assert any("working-set" in e for e in c_nows["gates"]["gate_1"]["errors"])

    rep_swap = deepcopy(base_rep)
    rep_swap["context_curve"]["32768"]["swapouts_delta"] = 12
    r_file.write_text(json.dumps(rep_swap), encoding="utf-8")
    c_swap = certify_profile(p_file, repo_root=repo)
    assert c_swap["gates"]["gate_1"]["passed"] is False
    assert any("swapouts" in e for e in c_swap["gates"]["gate_1"]["errors"])


def test_b21_non_monotonic_curve_16k_to_32k_policy_cap_and_force_ctx_rejection() -> None:
    """B-21: Non-monotonic curve stops at 32K; policy_max_ctx=24576 returns 16384; invalid force_target_ctx raises ValueError."""
    meta = _make_v3_meta()

    # 1. Non-monotonic: 4K pass, 32K pass, 64K warm-reuse fail (TTFT=45s, cached=0), 128K pass -> stops at 32768
    prof_nonmono = _make_v3_llm_profile(
        "m4-24g-nonmono",
        max_zero_swap_ctx=131072,
        launch_cmd="omlx serve --model Qwen/Qwen4-35B-A3B",
        ws_map={4096: 13.5, 32768: 14.5, 65536: 15.2, 131072: 15.6},
        ttft_map={4096: 6.0, 32768: 20.0, 65536: 45.0, 131072: 28.0},
        warm_map={65536: (900.0, 0, 60000)},
    )
    qq = resolve_profile_quant_quality(meta, prof_nonmono)
    ctx_nm = compute_usable_context(prof_nonmono, meta, qq, ram_gb=24)
    assert ctx_nm["passed_interactive_tiers"] == [32768]
    assert ctx_nm["usable_ctx"] == 32768

    # 2. policy_max_ctx = 24576 when both 16K and 32K passed -> filters measured set to 16384 (never None or 24576!)
    meta_cap24k = deepcopy(meta)
    meta_cap24k["long_ctx_quality"] = {
        "policy_max_ctx": 24576,
        "suite_version": "v3.0",
        "summary": "Provisional 24K quality cap",
    }
    prof_16_32 = _make_v3_llm_profile(
        "m4-24g-policy24k",
        max_zero_swap_ctx=32768,
        launch_cmd="omlx serve --model Qwen/Qwen4-35B-A3B",
        ws_map={4096: 13.5, 32768: 14.8},
        ttft_map={4096: 6.0, 32768: 20.0},
    )
    prof_16_32["metrics"].update(
        {"pp_16k_tok_s": 505.0, "tg_16k_tok_s": 94.0, "ttft_16k_s": 14.0, "ws_16k_gib": 14.1}
    )
    ctx_24k = compute_usable_context(prof_16_32, meta_cap24k, qq, ram_gb=24)
    assert ctx_24k["quality_ctx_cap"] == 24576
    assert ctx_24k["quality_ctx_source"] == "provisional_model_policy_cap"
    assert ctx_24k["usable_ctx"] == 16384

    # 3. Invalid / over-cap / unmeasured force_target_ctx raises ValueError even when allow_manual_fallback_ctx=True
    for bad_ctx in (-1024, 0, 49152, 131072):
        with pytest.raises(ValueError):
            resolve_effective_execution_plan(
                "llm",
                meta_cap24k,
                prof_16_32,
                ram_gb=24,
                force_target_ctx=bad_ctx,
                allow_manual_fallback_ctx=True,
                resolved_qq=qq,
            )


def test_b22_gate5_dual_role_bidirectional_inplace_antibypass_and_unique_tier_rec(tmp_path: Path) -> None:
    """B-22: Gate 5 daily-best + dedicated-max bidirectional admission, simultaneous update, in-place anti-bypass, v2->v3 upgrade & unique tier_recommended."""
    scripts_dir = str(find_repo_root() / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import verify_challenge_pr  # type: ignore

    meta = _make_v3_meta()
    daily = _make_v3_llm_profile(
        "m4-24g-oq4h-daily",
        max_zero_swap_ctx=65536,
        launch_cmd="omlx serve --model Qwen/Qwen4-35B-A3B --max-context 65536",
        role_tag="daily-best",
        tier_recommended=True,
        tg_avg=100.0,
        ws_map={4096: 13.8, 32768: 14.5, 65536: 15.2},
        ttft_map={4096: 6.0, 32768: 18.0, 65536: 26.0},
    )
    dedicated = _make_v3_llm_profile(
        "m4-24g-oq4h-dedicated",
        max_zero_swap_ctx=262144,
        launch_cmd="omlx serve --model Qwen/Qwen4-35B-A3B --max-context 262144",
        role_tag="dedicated-max",
        tier_recommended=False,
        tg_avg=96.0,  # -4% vs daily, but strictly larger usable_ctx (256K > 64K)!
        ws_map={4096: 13.8, 32768: 14.6, 65536: 15.4, 131072: 16.4, 262144: 17.1},
        ttft_map={4096: 6.0, 32768: 18.0, 65536: 24.0, 131072: 27.0, 262144: 29.5},
    )

    # 1. Order A: daily exists -> dedicated arrives => ROLE_COMPLEMENT_UNLOCKED, supersedes=[]
    evo_a = compare_same_track_evolution("llm", dedicated, [daily], is_in_place_update=False, meta=meta)
    assert evo_a["passed"] is True
    assert evo_a["beats_record"] is True
    assert evo_a["classification"] == "ROLE_COMPLEMENT_UNLOCKED"
    assert evo_a["superseded_candidates"] == []

    # 2. Order B: dedicated exists -> daily arrives => ROLE_COMPLEMENT_UNLOCKED, supersedes=[]
    evo_b = compare_same_track_evolution("llm", daily, [dedicated], is_in_place_update=False, meta=meta)
    assert evo_b["passed"] is True
    assert evo_b["beats_record"] is True
    assert evo_b["classification"] == "ROLE_COMPLEMENT_UNLOCKED"
    assert evo_b["superseded_candidates"] == []

    # 2b. Verify scripts/verify_challenge_pr.py passes meta=rec.meta and accepts ROLE_COMPLEMENT_UNLOCKED
    repo = _init_v3_mini_repo(tmp_path / "pr_dual")
    pdir = repo / "models/llm/qwen4-35b-a3b/profiles"
    _write_yaml(pdir / "m4-24g-oq4h-daily.yaml", daily)
    ded_path = _write_yaml(pdir / "m4-24g-oq4h-dedicated.yaml", dedicated)
    pr_res = verify_challenge_pr.evaluate_candidate(repo, ded_path)
    assert pr_res["schema_ok"] is True, pr_res["errors"]
    assert pr_res["evolution_status"] == "ROLE_COMPLEMENT_UNLOCKED"
    assert pr_res["beats_record"] is True
    assert pr_res["auto_merge_eligible"] is True

    # 3. Redundant new dedicated-max (64K / 96 tok/s vs daily 64K / 100 tok/s) -> BELOW_CHAMPION, passed=False
    non_comp_ded = _make_v3_llm_profile(
        "m4-24g-oq4h-ded-redundant",
        max_zero_swap_ctx=65536,
        launch_cmd="omlx serve --model Qwen/Qwen4-35B-A3B --max-context 65536",
        role_tag="dedicated-max",
        tier_recommended=False,
        tg_avg=96.0,
        ws_map={4096: 13.8, 32768: 14.6, 65536: 15.5},
        ttft_map={4096: 6.0, 32768: 18.0, 65536: 26.0},
    )
    evo_red = compare_same_track_evolution("llm", non_comp_ded, [daily], is_in_place_update=False, meta=meta)
    assert evo_red["passed"] is False
    assert evo_red["classification"] == "BELOW_CHAMPION"

    # 3b. Daily completely dominating an existing dedicated-max (64K / 100 vs 64K / 96) puts old dedicated in superseded_candidates
    evo_dom = compare_same_track_evolution("llm", daily, [non_comp_ded], is_in_place_update=False, meta=meta)
    assert evo_dom["passed"] is True
    assert evo_dom["classification"] == "ROLE_COMPLEMENT_UNLOCKED"
    assert evo_dom["superseded_candidates"] == ["m4-24g-oq4h-ded-redundant"]

    # 4. Valid simultaneous in-place update of both roles -> PASS (IN_PLACE_UPDATE)
    daily_v2 = deepcopy(daily)
    daily_v2["metrics"]["tg_avg_tok_s"] = 105.0
    ded_v2 = deepcopy(dedicated)
    ded_v2["metrics"]["tg_avg_tok_s"] = 99.0
    evo_sim_d = compare_same_track_evolution(
        "llm", daily_v2, [daily_v2, ded_v2], is_in_place_update=True, existing_same_id=daily, meta=meta
    )
    evo_sim_m = compare_same_track_evolution(
        "llm", ded_v2, [daily_v2, ded_v2], is_in_place_update=True, existing_same_id=dedicated, meta=meta
    )
    assert evo_sim_d["passed"] is True and evo_sim_d["classification"] == "IN_PLACE_UPDATE"
    assert evo_sim_m["passed"] is True and evo_sim_m["classification"] == "IN_PLACE_UPDATE"

    # 5. In-place shrink/slowdown of dedicated-max until complementarity is lost -> REJECTED!
    ded_shrunk = deepcopy(non_comp_ded)
    ded_shrunk["profile_id"] = "m4-24g-oq4h-dedicated"
    evo_shrunk = compare_same_track_evolution(
        "llm", ded_shrunk, [daily, dedicated], is_in_place_update=True, existing_same_id=dedicated, meta=meta
    )
    assert evo_shrunk["passed"] is False

    # 6. In-place role collision (dedicated-max changed to daily-best while daily-best exists) -> DUPLICATE_TRACK_ROLE_CONFLICT
    ded_renamed = deepcopy(dedicated)
    ded_renamed["role_tag"] = "daily-best"
    evo_dup = compare_same_track_evolution(
        "llm", ded_renamed, [daily, dedicated], is_in_place_update=True, existing_same_id=dedicated, meta=meta
    )
    assert evo_dup["passed"] is False
    assert evo_dup["classification"] == "DUPLICATE_TRACK_ROLE_CONFLICT"

    # 7. Cross-gen v2.0 -> v3.0 same-slot upgrade -> SPEC_UPGRADE_ELIGIBLE (passed=True)
    v2_incumbent = {
        "profile_id": "m4-24g-oq4h-v2-old",
        "bench_spec_version": "2.0",
        "chip": "Apple M4 (10-core GPU)",
        "ram_gb": 24,
        "precision_tier": "4bit",
        "requires_sudo": False,
        "role_tag": "daily-best",
        "max_zero_swap_ctx": 65536,
        "contributor": "@nnzbw",
        "metrics": {
            "tg_avg_tok_s": 100.0,
            "pp_4k_tok_s": 500.0,
            "ttft_4k_s": 6.0,
            "ttft_64k_s": 26.0,
            "peak_wired_gb": 15.2,
        },
    }
    evo_v3_up = compare_same_track_evolution("llm", daily, [v2_incumbent], is_in_place_update=False, meta=meta)
    assert evo_v3_up["passed"] is True
    assert evo_v3_up["classification"] == "SPEC_UPGRADE_ELIGIBLE"
    assert evo_v3_up["spec_upgrade_eligible"] is True

    # 8. certify_machine hard-errors when >1 active profile on same (model, machine) sets tier_recommended=True
    repo_m = _init_v3_mini_repo(tmp_path / "dup_tier_rec")
    mpdir = repo_m / "models/llm/qwen4-35b-a3b/profiles"
    dup_ded = deepcopy(dedicated)
    dup_ded["tier_recommended"] = True
    _write_yaml(mpdir / "m4-24g-oq4h-daily.yaml", daily)
    _write_yaml(mpdir / "m4-24g-oq4h-dedicated.yaml", dup_ded)
    _write_yaml(
        repo_m / "machines/m4-24g.yaml",
        {
            "machine_id": "m4-24g",
            "chip": "Apple M4 (10-core GPU)",
            "gpu_cores": 10,
            "ram_gb": 24,
            "macos_version": "26.4",
            "calibrated_date": "2026-12-31",
            "calibration": {
                "dram_bw_gbs": 115.0,
                "fp16_tflops": 9.0,
                "nvme_seq_read_gb_s": 3.4,
                "zero_sudo_wired_limit_mb": 17408,
                "sudo_wired_limit_mb": 20480,
            },
            "models": {
                "qwen4-35b-a3b": {
                    "state": "admitted",
                    "profiles": ["m4-24g-oq4h-daily", "m4-24g-oq4h-dedicated"],
                }
            },
        },
    )
    mrep = certify_machine("m4-24g", repo_root=repo_m)
    assert mrep["passed"] is False
    assert any("multiple active tier_recommended=true" in e for e in mrep["errors"])


def test_b23_forward_auth_budgets_window_first_copilot_and_v3_missing_tier_fail_closed() -> None:
    """B-23: Forward budgets (24GB 18.5 GiB over_zero_sudo_budget, 96GB 76.25/77.78 solo_desktop), forced 64K copilot, & v3 missing tier fail-closed."""
    meta = _make_v3_meta()

    # 1. 24GB zero-sudo ws=18.5 GiB requesting dedicated -> over_zero_sudo_budget, eligible=False
    p24_over = {
        "ram_gb": 24,
        "requires_sudo": False,
        "bench_spec_version": "2.0",
        "max_zero_swap_ctx": 32768,
        "metrics": {"pp_4k_tok_s": 400.0, "tg_avg_tok_s": 40.0, "effective_working_set_gib": 18.5},
    }
    hr24 = classify_multitask_headroom(p24_over, 24, "llm")
    assert hr24["headroom_tier"] == "over_zero_sudo_budget"
    assert hr24["within_authorized_budget"] is False
    assert resolve_effective_execution_plan("llm", meta, p24_over, requested_usage_mode="dedicated")["eligible_for_requested_mode"] is False

    # 2. 96GB zero-sudo calibrated ceiling 77.80 GiB: 76.25 & 77.78 -> solo_desktop; 77.81 -> over_zero_sudo_budget
    for ws_ok in (76.25, 77.78):
        hr96 = classify_multitask_headroom({"ram_gb": 96, "requires_sudo": False, "metrics": {"effective_working_set_gib": ws_ok}}, 96, "llm")
        assert hr96["headroom_tier"] == "solo_desktop"
        assert hr96["within_authorized_budget"] is True
    hr96_over = classify_multitask_headroom({"ram_gb": 96, "requires_sudo": False, "metrics": {"effective_working_set_gib": 77.81}}, 96, "llm")
    assert hr96_over["headroom_tier"] == "over_zero_sudo_budget"
    assert hr96_over["within_authorized_budget"] is False

    # 3. 24GB 32K=15.4 / 64K=16.4 forced to 64K under copilot vs solo_desktop fallback; >17.30 always rejected
    p_split = _make_v3_llm_profile(
        "m4-24g-split",
        max_zero_swap_ctx=65536,
        launch_cmd="omlx serve --model Qwen/Qwen4-35B-A3B",
        ws_map={4096: 14.0, 32768: 15.4, 65536: 16.4},
    )
    qq = resolve_profile_quant_quality(meta, p_split)
    plan_strict = resolve_effective_execution_plan("llm", meta, p_split, requested_usage_mode="copilot", force_target_ctx=65536, resolved_qq=qq)
    assert plan_strict["eligible_for_requested_mode"] is False
    plan_fb = resolve_effective_execution_plan(
        "llm", meta, p_split, requested_usage_mode="copilot", target_headroom_tier="solo_desktop", force_target_ctx=65536, resolved_qq=qq
    )
    assert plan_fb["requested_usage_mode"] == "copilot"
    assert plan_fb["fallback_from_copilot"] is True
    assert plan_fb["eligible_for_requested_mode"] is True

    p_over173 = deepcopy(p_split)
    p_over173["metrics"]["ws_64k_gib"] = 17.4
    p_over173["metrics"]["effective_working_set_gib"] = 17.4
    with pytest.raises(ValueError):
        # 64K exceeds zero-sudo budget so it is NOT in passed_interactive_tiers -> rejected unconditionally!
        resolve_effective_execution_plan(
            "llm", meta, p_over173, requested_usage_mode="copilot", target_headroom_tier="solo_desktop", force_target_ctx=65536, resolved_qq=qq
        )

    # 4. v3.0 dynamic (oMLX) and preallocated (llama.cpp) deleting ws_64k_gib or tg_64k_tok_s fails closed
    for eng, cmd in (
        ("oMLX 0.8.6rc2", "omlx serve --model Qwen/Qwen4-35B-A3B --max-context 65536"),
        ("llama.cpp b13171", "llama-server -m qwen4.gguf -c 65536"),
    ):
        base = _make_v3_llm_profile("m4-24g-tier-check", engine=eng, launch_cmd=cmd, max_zero_swap_ctx=65536)
        for drop_k in ("ws_64k_gib", "tg_64k_tok_s"):
            broken = deepcopy(base)
            del broken["metrics"][drop_k]
            if drop_k == "ws_64k_gib":
                assert resolve_effective_working_set_gib(broken, 24, target_ctx=65536) is None
            assert compute_usable_context(broken, meta, qq, ram_gb=24)["usable_ctx"] == 32768
            errs = validate_profile(broken, "llm", Path("models/llm/qwen4-35b-a3b/profiles/m4-24g-tier-check.yaml"), meta=meta, resolved_qq=qq)
            assert any(drop_k in e for e in errs)


def test_b25_backfill_v1_1_preserves_v2_v3_and_unknown_v4_draft_byte_identical(tmp_path: Path) -> None:
    """B-25: backfill_v1_1 preserves v2.0, v3.0 (rc==0), and unknown v4.0-draft (rc==1) 100% byte-identical."""
    scripts_dir = str(find_repo_root() / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import backfill_v1_1  # type: ignore

    repo = _init_v3_mini_repo(tmp_path / "bf_repo")
    pdir = repo / "models/llm/qwen4-35b-a3b/profiles"
    out_dir = tmp_path / "bf_out"

    v2_doc = {
        "profile_id": "m4-24g-v2-preserved",
        "bench_spec_version": "2.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": "Apple M4 (10-core GPU)",
        "gpu_cores": 10,
        "ram_gb": 24,
        "requires_sudo": False,
        "engine": "oMLX 0.8.6rc2",
        "quantization": "oQ4h-mtp",
        "precision_tier": "4bit",
        "mode": "pure-ram",
        "max_zero_swap_ctx": 32768,
        "tier_recommended": False,
        "role_tag": "compat",
        "contributor": "@nnzbw",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-20",
        "bench_env": {
            "swapouts_delta": 0,
            "cold_cache_violations": 0,
            "prompt_token_tolerance_pct": 1.0,
            "thermal_state": "nominal",
        },
        "metrics": {
            "tg_avg_tok_s": 90.0,
            "tg_by_task": {"code_py": 94.0, "code_rust": 92.0, "math_reason": 90.0, "structured_json": 88.0, "prose_en": 86.0},
            "pp_4k_tok_s": 500.0,
            "peak_wired_gb": 15.0,
        },
        "quality_check": {"passed": True, "summary": "5/5 pass"},
        "recipe": {"launch_cmd": "omlx serve --max-context 32768"},
    }
    v3_doc = _make_v3_llm_profile("m4-24g-v3-preserved")

    v2_path = _write_yaml(pdir / "m4-24g-v2-preserved.yaml", v2_doc)
    v3_path = _write_yaml(pdir / "m4-24g-v3-preserved.yaml", v3_doc)
    v2_orig = v2_path.read_bytes()
    v3_orig = v3_path.read_bytes()

    # 1. Both --dry-run and --apply return rc==0 and leave v2.0 & v3.0 100% byte-identical
    for mode_flag in ("--dry-run", "--apply"):
        rc = backfill_v1_1.main(["--repo-root", str(repo), "--out-dir", str(out_dir), mode_flag])
        assert rc == 0
        assert v2_path.read_bytes() == v2_orig
        assert v3_path.read_bytes() == v3_orig

    # 2. Unknown "4.0-draft" (even missing precision_tier) stays 100% byte-identical while post-validation reports rc==1
    v4_raw = (
        "profile_id: m4-24g-v4-draft\n"
        "bench_spec_version: '4.0-draft'\n"
        "chip: Apple M4\n"
        "ram_gb: 24\n"
        "engine: oMLX 1.0\n"
        "quantization: oQ4h-mtp\n"
        "mode: pure-ram\n"
        "metrics:\n"
        "  tg_avg_tok_s: 110.0\n"
        "  pp_4k_tok_s: 600.0\n"
        "quality_check:\n"
        "  passed: true\n"
        "  summary: draft\n"
        "recipe:\n"
        "  launch_cmd: omlx serve\n"
    ).encode("utf-8")
    v4_path = pdir / "m4-24g-v4-draft.yaml"
    v4_path.write_bytes(v4_raw)

    for mode_flag in ("--dry-run", "--apply"):
        rc = backfill_v1_1.main(["--repo-root", str(repo), "--out-dir", str(out_dir), mode_flag])
        assert rc == 1
        assert v4_path.read_bytes() == v4_raw
        assert v2_path.read_bytes() == v2_orig
        assert v3_path.read_bytes() == v3_orig
