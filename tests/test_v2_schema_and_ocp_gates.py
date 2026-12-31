"""Comprehensive unit tests for Model2Metal v2 schema contract, M2M-OCP gates, machine ledgers, and SKU Roofline."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from model2metal.roofline import (
    CHIP_HARDWARE_CEILINGS,
    compute_profile_roofline,
    compute_three_point_ruler,
    resolve_chip_ceilings,
)
from model2metal.schema import (
    FORBIDDEN_INTERNAL_TERMS,
    PRECISION_TIER_BADGES,
    PUBLIC_STAGE_KEYS,
    VALID_ABLATION_LAYERS,
    VALID_BENCH_SPEC_VERSIONS,
    VALID_EVIDENCE_TIERS,
    VALID_MACHINE_MODEL_STATES,
    VALID_PRECISION_TIERS,
    VALID_PROFILE_STATUSES,
    VALID_TIMING_MODES,
    classify_usability_tier,
    extract_headline_perf,
    extract_headline_speedup,
    extract_max_context_tokens,
    infer_precision_tier,
    validate_machine_ledger,
    validate_meta,
    validate_ocp_gates,
    validate_profile,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _base_v2_llm_profile(**overrides: Any) -> dict[str, Any]:
    prof: dict[str, Any] = {
        "profile_id": "m1-max-64g-oq4h-dflash2",
        "bench_spec_version": "2.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "superseded_by": None,
        "chip": "Apple M1 Max",
        "gpu_cores": 24,
        "ram_gb": 64,
        "engine": "oMLX 0.8.6rc2",
        "quantization": "oQ4h-mtp Trellis v2 (FP16, PLE SSD offload) + incoai DFlash2 Q4",
        "precision_tier": "4bit",
        "mode": "table-offload",
        "max_zero_swap_ctx": 65536,
        "hf_revision": "a1b2c3d4e5f60123456789abcdef0123456789ab",
        "quant_quality_ref": "oq4h-mtp-fp16",
        "tier_recommended": True,
        "role_tag": "daily-best",
        "requires_sudo": False,
        "bench_env": {
            "timing_source": "client_sse_usage",
            "sampling": "temp=0.0 (greedy) + temp=0.7 verification",
            "tasks": ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"],
            "max_tokens": 384,
            "prompt_token_tolerance_pct": 1.8,
            "cold_cache_violations": 0,
            "swapouts_delta": 0,
            "thermal_state": "nominal",
            "background_load": "idle",
            "evidence_ref": "release:evidence-e009/m1-max-64g-qwen4.sanitized.jsonl",
            "evidence_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        },
        "metrics": {
            "tg_avg_tok_s": 66.1,
            "tg_median_tok_s": 65.4,
            "tg_peak_tok_s": 74.2,
            "tg_peak_task": "code_py",
            "tg_by_task": {
                "code_py": 74.2,
                "code_rust": 70.1,
                "math_reason": 71.8,
                "structured_json": 65.4,
                "prose_en": 49.0,
            },
            "pp_1k_tok_s": 703.8,
            "pp_4k_tok_s": 694.0,
            "pp_16k_tok_s": 687.3,
            "pp_32k_tok_s": 680.6,
            "pp_64k_tok_s": 668.0,
            "tg_1k_tok_s": 60.6,
            "tg_4k_tok_s": 56.3,
            "tg_16k_tok_s": 52.8,
            "tg_32k_tok_s": 46.7,
            "tg_64k_tok_s": 45.8,
            "ttft_1k_s": 1.48,
            "ttft_4k_s": 5.91,
            "ttft_warm_reuse_ms": 420.0,
            "tg_batch4_tok_s": 74.6,
            "peak_wired_gb": 29.77,
            "speedup_vs_stock": 1.75,
            "speedup_vs_controlled": 1.49,
        },
        "baselines": {
            "stock": {
                "tg_avg_tok_s": 37.7,
                "pp_4k_tok_s": 491.5,
                "peak_wired_gb": 27.71,
                "source": "llama.cpp b13171 stock UD-Q4_K_XL on same M1 Max 64GB",
            },
            "controlled": {
                "tg_avg_tok_s": 44.3,
                "pp_4k_tok_s": 482.8,
                "peak_wired_gb": 41.97,
                "source": "oMLX 0.8.6rc2 same oQ4h-mtp BF16 without FP16 cast, PLE offload, or DFlash2",
            },
        },
        "ablation_steps": [
            {
                "step": "1. Stock Baseline",
                "layer": "stock",
                "public_stage_key": "stock_baseline",
                "summary": "llama.cpp b13171 UD-Q4_K_XL (FP16 KV, single-step)",
                "tg_avg_tok_s": 37.7,
                "pp_4k_tok_s": 491.5,
                "peak_wired_gb": 27.71,
                "swapouts": 0,
            },
            {
                "step": "2. Engine Switch (oMLX BF16)",
                "layer": "engine",
                "public_stage_key": "engine_switch",
                "summary": "oMLX 0.8.6rc2 oQ4h-mtp BF16 single-step",
                "tg_avg_tok_s": 44.3,
                "pp_4k_tok_s": 482.8,
                "peak_wired_gb": 41.97,
                "swapouts": 35180,
            },
            {
                "step": "3. +M2M Apple7 FP16 Cast & PLE NVMe Offload",
                "layer": "m2m_opt",
                "public_stage_key": "apple78_fp16_and_table_offload",
                "summary": "convert_mlx_bf16_to_fp16.py + PLE SSD offload",
                "tg_avg_tok_s": 55.6,
                "pp_4k_tok_s": 674.3,
                "peak_wired_gb": 27.83,
                "swapouts": 0,
            },
            {
                "step": "4. +DFlash2 Q4 & kv_roll Ring Fix (Optimal)",
                "layer": "speculative",
                "public_stage_key": "speculative_and_longctx_kv_fix",
                "summary": "incoai DFlash2 Q4 (b=8) + omlx_kv_roll_fix.py",
                "tg_avg_tok_s": 66.1,
                "pp_4k_tok_s": 694.0,
                "peak_wired_gb": 29.77,
                "swapouts": 0,
            },
        ],
        "quality_check": {"passed": True, "summary": "5/5 multi-task + 0% n-gram loop"},
        "recipe": {"launch_cmd": "omlx serve --max-context 65536"},
    }
    prof.update(overrides)
    return prof


def _base_v2_image_profile(**overrides: Any) -> dict[str, Any]:
    prof: dict[str, Any] = {
        "profile_id": "m4-max-36g-draw-things-i8x",
        "bench_spec_version": "2.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": "Apple M4 Max",
        "gpu_cores": 32,
        "ram_gb": 36,
        "engine": "Draw Things CLI",
        "quantization": "Draw Things i8x (8-bit S)",
        "precision_tier": "8bit",
        "timing_mode": "resident_warm",
        "mode": "pure-ram",
        "tier_recommended": True,
        "role_tag": "daily-best",
        "requires_sudo": False,
        "bench_env": {
            "swapouts_delta": 0,
            "thermal_state": "nominal",
        },
        "metrics": {
            "gen_s": 20.76,
            "cold_e2e_s": 26.40,
            "warm_gen_s": 20.76,
            "peak_wired_gb": 11.20,
            "speedup_vs_stock": 8.13,
            "speedup_vs_controlled": 2.05,
        },
        "baselines": {
            "stock": {
                "gen_s": 168.80,
                "timing_mode": "resident_warm",
                "peak_wired_gb": 19.40,
                "source": "PyTorch MPS BF16 default on same M4 Max 36GB",
            },
            "controlled": {
                "gen_s": 42.60,
                "timing_mode": "resident_warm",
                "peak_wired_gb": 13.80,
                "source": "Draw Things CLI BF16 without i8x quantization on same M4 Max 36GB",
            },
        },
        "ablation_steps": [
            {
                "step": "1. Stock Baseline",
                "layer": "stock",
                "public_stage_key": "stock_baseline",
                "summary": "PyTorch MPS BF16 single-stage default",
                "gen_s": 168.80,
                "peak_wired_gb": 19.40,
                "swapouts": 0,
            },
            {
                "step": "2. Metal FlashAttention + i8x Quantization",
                "layer": "engine",
                "public_stage_key": "dit_quant_and_metal_fa",
                "summary": "Draw Things Metal FA + i8x weight quantization",
                "gen_s": 20.76,
                "peak_wired_gb": 11.20,
                "swapouts": 0,
            },
        ],
        "quality_check": {"passed": True, "summary": "LPIPS 0.014, SSIM 0.986"},
        "recipe": {"launch_cmd": "draw-things-cli --model flux2-klein-9b"},
    }
    prof.update(overrides)
    return prof


def test_v2_constants_and_13_public_stage_keys() -> None:
    assert VALID_BENCH_SPEC_VERSIONS == ("1.0", "1.1", "2.0", "3.0")
    assert VALID_EVIDENCE_TIERS == ("standard", "lab-audited")
    assert VALID_PROFILE_STATUSES == ("active", "superseded")
    assert VALID_PRECISION_TIERS == ("lossless", "8bit", "6bit", "5bit", "4bit", "3bit", "2bit", "sub2bit")
    assert VALID_TIMING_MODES == ("cold_e2e", "resident_warm")
    assert VALID_ABLATION_LAYERS == ("stock", "engine", "quant", "m2m_opt", "speculative")
    assert VALID_MACHINE_MODEL_STATES == ("admitted", "measured_rejected", "physically_infeasible")

    assert len(PUBLIC_STAGE_KEYS) == 13
    assert PUBLIC_STAGE_KEYS == (
        "stock_baseline",
        "engine_switch",
        "quant_tier_tuning",
        "apple78_fp16_path",
        "static_table_nvme_offload",
        "apple78_fp16_and_table_offload",
        "expert_residency_cliff",
        "kv_cache_compression",
        "longctx_kv_stabilization",
        "speculative_decoding",
        "speculative_and_longctx_kv_fix",
        "two_stage_component_evict",
        "dit_quant_and_metal_fa",
    )

    assert set(PRECISION_TIER_BADGES.keys()) == set(VALID_PRECISION_TIERS)
    ranks = [PRECISION_TIER_BADGES[t]["rank"] for t in VALID_PRECISION_TIERS]
    assert ranks == [8, 7, 6, 5, 4, 3, 2, 1]
    assert PRECISION_TIER_BADGES["8bit"]["label_zh"] == "8-bit 近无损"
    assert PRECISION_TIER_BADGES["6bit"]["label_zh"] == "5/6-bit 高精"
    assert PRECISION_TIER_BADGES["5bit"]["label_zh"] == "5/6-bit 高精"
    assert PRECISION_TIER_BADGES["4bit"]["label_zh"] == "4-bit 均衡"
    assert PRECISION_TIER_BADGES["3bit"]["label_zh"] == "3-bit 紧凑"
    assert PRECISION_TIER_BADGES["2bit"]["label_zh"] == "2-bit 极限"
    assert PRECISION_TIER_BADGES["sub2bit"]["label_zh"] == "<2-bit 极客"


def test_existing_245_profiles_zero_breakage_and_ocp_compat() -> None:
    root = _repo_root()
    meta_files = sorted(root.glob("models/*/*/meta.yaml"))
    profile_files = sorted(root.glob("models/*/*/profiles/*.yaml"))
    assert len(meta_files) >= 18
    assert len(profile_files) >= 245

    for mf in meta_files:
        meta = yaml.safe_load(mf.read_text(encoding="utf-8"))
        assert validate_meta(meta, mf) == []

    by_model: dict[str, tuple[str, dict[str, Any], list[tuple[Path, dict[str, Any]]]]] = {}
    for pf in profile_files:
        cat = pf.parts[-4]
        slug = pf.parts[-3]
        meta = yaml.safe_load((pf.parent.parent / "meta.yaml").read_text(encoding="utf-8"))
        prof = yaml.safe_load(pf.read_text(encoding="utf-8"))
        assert validate_profile(prof, cat, pf) == [], f"Profile failed validation: {pf}"
        tier = infer_precision_tier(prof)
        assert tier in VALID_PRECISION_TIERS
        by_model.setdefault(slug, (cat, meta, []))[2].append((pf, prof))

    for slug, (cat, meta, items) in by_model.items():
        peers = [p for _, p in items]
        for pf, prof in items:
            rf = compute_profile_roofline(cat, meta, prof)
            tp = compute_three_point_ruler(cat, prof, rf, meta)
            expected_spec = str(prof.get("bench_spec_version") or "1.0")
            assert expected_spec in ("1.0", "1.1", "2.0", "3.0")
            assert rf["spec_version"] == expected_spec
            assert tp["spec_version"] == expected_spec
            assert "requires_bottleneck_audit" in rf
            assert "requires_bottleneck_audit" in tp
            ocp_errs = validate_ocp_gates(prof, cat, pf, peer_profiles=peers, roofline_info=rf, enforce_on_v1=False)
            assert ocp_errs == [], f"Unexpected v1 OCP error on {slug}/{pf.name}: {ocp_errs}"


def test_infer_precision_tier_handles_compound_kv_and_drafter_strings() -> None:
    cases = [
        ({"precision_tier": "6bit", "quantization": "4-bit"}, "6bit"),
        ({"quantization": "BF16 Weights + Native FP16 Inner Compute (Lossless)"}, "lossless"),
        ({"quantization": "Official Unquantized FP8 (510.3 GB)"}, "8bit"),
        ({"quantization": "Draw Things i8x (8-bit S)"}, "8bit"),
        ({"quantization": "MLX 8-bit (FP16 cast) + incoai DFlash2 Q4 (BF16 draft, b=8)"}, "8bit"),
        ({"quantization": "GGUF UD-Q6_K_XL (6-bit, FP16 KV)"}, "6bit"),
        ({"quantization": "MLX oQ6 6-bit (zero-copy FP16 recast, single-step)"}, "6bit"),
        ({"quantization": "GGUF UD-Q5_K_XL + DFlash2 + ANE FFN (BF16 State)"}, "5bit"),
        ({"quantization": "MLX 4-bit + DFlash Q8 Drafter (0.43 GB)"}, "4bit"),
        ({"quantization": "MLX 4-bit + Q4 DFlash (gs=64, b=8) + Lossless BF16 KV"}, "4bit"),
        ({"quantization": "Draw Things i4x (4-bit S) + Qwen3-VL-32B-50 i8x TE"}, "4bit"),
        ({"quantization": "GGUF MXFP4_MOE + DFlash2 (Concurrency King)"}, "4bit"),
        ({"quantization": "GGUF UD-IQ3_S (Q4 KV, C=4 zero-swap)"}, "3bit"),
        ({"quantization": "Unsloth UD-MLX-3bit + DFlash2 (Higher Precision)"}, "3bit"),
        ({"quantization": "GGUF UD-IQ2_XXS (Q8 KV + --spec-type ngram-mod)"}, "2bit"),
        ({"quantization": "oQ2.5e-MTP (~2.5-bit)"}, "2bit"),
        ({"quantization": "GGUF UD-IQ1_M + DFlash2 (--state-format bf16)"}, "sub2bit"),
        (
            {
                "quantization": "GGUF UD-IQ1_M + incoai DFlash2 (--weights auto --kv-format nvfp4 --max-context 16384)"
            },
            "sub2bit",
        ),
        ({"quantization": "", "profile_id": "m4-16g-splash-ud-iq2-xxs-ctx32k-nvfp4"}, "2bit"),
        ({"quantization": "", "profile_id": "m5-ultra-256g-mystery"}, "4bit"),
    ]
    for prof, expected in cases:
        assert infer_precision_tier(prof) == expected, f"{prof} -> {infer_precision_tier(prof)} != {expected}"


def test_extract_headline_perf_and_speedup_across_generations() -> None:
    v2_llm = _base_v2_llm_profile()
    p_v2 = extract_headline_perf("llm", v2_llm)
    assert p_v2["value"] == 66.1
    assert p_v2["metric_key"] == "tg_avg_tok_s"
    assert p_v2["spec_version"] == "2.0"
    assert p_v2["mode_tag"] == "avg"
    assert p_v2["spec_badge"] == "v2 (5-task avg)"
    assert p_v2["pp_4k_tok_s"] == 694.0
    assert p_v2["higher_is_better"] is True
    assert p_v2["unit"] == "tok/s"

    sp_v2 = extract_headline_speedup("llm", v2_llm)
    assert sp_v2["vs_stock"] == 1.75
    assert sp_v2["vs_controlled"] == 1.49
    assert sp_v2["pure_opt_pct"] == 49.0
    assert sp_v2["primary"] == 1.75
    assert "llama.cpp" in (sp_v2["stock_source"] or "")
    assert "oMLX" in (sp_v2["controlled_source"] or "")

    # v1.1 uses tg_avg_tok_s even when tg_peak_tok_s is larger
    v11_llm = _base_v2_llm_profile(bench_spec_version="1.1")
    p_v11 = extract_headline_perf("llm", v11_llm)
    assert p_v11["value"] == 66.1
    assert p_v11["spec_badge"] == "v1.1 (avg)"

    # v1.0 legacy profile falls back to tg_peak_tok_s and legacy baseline
    v1_llm = {
        "profile_id": "m4-24g-legacy",
        "metrics": {"pp_32k_tok_s": 900.0, "tg_peak_tok_s": 88.4, "speedup_vs_baseline": 2.46},
        "baseline": {"tg_tok_s": 35.9, "source": "Ollama 0.40 stock"},
    }
    p_v1 = extract_headline_perf("llm", v1_llm)
    assert p_v1["value"] == 88.4
    assert p_v1["metric_key"] == "tg_peak_tok_s"
    assert p_v1["spec_version"] == "1.0"
    assert p_v1["mode_tag"] == "peak"
    assert p_v1["spec_badge"] == "v1 (peak)"
    assert p_v1["pp_4k_tok_s"] is None
    assert p_v1["pp_fallback_val"] == 900.0
    assert p_v1["pp_fallback_key"] == "pp_32k_tok_s"

    sp_v1 = extract_headline_speedup("llm", v1_llm)
    assert sp_v1["vs_stock"] == 2.46
    assert sp_v1["vs_controlled"] is None
    assert sp_v1["pure_opt_pct"] is None
    assert sp_v1["primary"] == 2.46
    assert sp_v1["stock_source"] == "Ollama 0.40 stock"

    # Usability classification on v2.0 uses tg_avg_tok_s (25.0 -> usable), NOT tg_peak_tok_s (38.0 -> smooth)
    v2_mixed = _base_v2_llm_profile()
    v2_mixed["metrics"] = dict(v2_mixed["metrics"], tg_avg_tok_s=25.0, tg_peak_tok_s=38.0)
    assert classify_usability_tier("llm", v2_mixed)["tier"] == "usable"

    # Image v2.0 warm vs 2-stage cold_e2e badges
    v2_img = _base_v2_image_profile()
    p_img = extract_headline_perf("image", v2_img)
    assert p_img["value"] == 20.76
    assert p_img["mode_tag"] == "warm"
    assert p_img["spec_badge"] == "warm"

    v2_2stage = _base_v2_image_profile(
        timing_mode="cold_e2e",
        mode="table-offload",
        quantization="Lossless BF16 (Zero-Swap 2-Stage)",
    )
    assert extract_headline_perf("image", v2_2stage)["spec_badge"] == "2-stage e2e"


def test_extract_max_context_tokens() -> None:
    assert extract_max_context_tokens({"max_zero_swap_ctx": 32768, "metrics": {"tg_4k_tok_s": 50.0}}) == 32768
    assert extract_max_context_tokens({"metrics": {"pp_1k_tok_s": 500.0, "tg_64k_tok_s": 40.0}}) == 65536
    assert (
        extract_max_context_tokens(
            {
                "metrics": {"pp_4k_tok_s": 400.0, "tg_4k_tok_s": 50.0},
                "recipe": {"launch_cmd": "splash serve --max-context 16384 --kv-format nvfp4"},
            }
        )
        == 16384
    )
    assert extract_max_context_tokens({"metrics": {"gen_s": 12.0}, "recipe": {"launch_cmd": "mflux"}}) is None


def test_validate_meta_quant_quality() -> None:
    good_meta = {
        "slug": "qwen4-35b-a3b",
        "name": "Qwen4-35B-A3B",
        "category": "llm",
        "family": "Qwen4",
        "source_repo": "Qwen/Qwen4-35B-A3B",
        "license": "Apache-2.0",
        "min_ram_gb": 16,
        "summary": "Flagship MoE",
        "quant_quality": {
            "evaluated_on": "Apple M5 Ultra 256GB",
            "variants": {
                "oq4h-mtp-fp16": {
                    "hf_repo": "Pomavia/Qwen4-35B-A3B-oQ4h",
                    "quantization": "oQ4h-mtp",
                    "precision_tier": "4bit",
                    "ppl_wiki": 5.84,
                    "kld": 0.038,
                    "humaneval_pass_pct": 98.7,
                    "gsm8k_retention_pct": 99.1,
                    "ngram_loop_rate": 0.0,
                    "passed": True,
                }
            },
            "runtime_modifiers": {
                "apple78_fp16_cast": {
                    "kind": "weight-surgery",
                    "logit_kld_delta": 0.0004,
                    "needle_32k_pct": 100.0,
                    "passed": True,
                }
            },
        },
    }
    path = Path("models/llm/qwen4-35b-a3b/meta.yaml")
    assert validate_meta(good_meta, path) == []

    bad_meta = deepcopy(good_meta)
    bad_meta["quant_quality"] = {
        "variants": {
            "bad-var": {
                "kld": -0.1,
                "ssim": 1.4,
                "humaneval_pass_pct": 120.0,
            }
        }
    }
    errs = validate_meta(bad_meta, path)
    assert any("kld" in e for e in errs)
    assert any("ssim" in e for e in errs)
    assert any("humaneval_pass_pct" in e for e in errs)


def test_validate_profile_v2_rules_baselines_and_occams_razor() -> None:
    llm_path = Path("models/llm/qwen4-35b-a3b/profiles/m1-max-64g-oq4h-dflash2.yaml")
    img_path = Path("models/image/flux2-klein-9b/profiles/m4-max-36g-draw-things-i8x.yaml")

    assert validate_profile(_base_v2_llm_profile(), "llm", llm_path) == []
    assert validate_profile(_base_v2_image_profile(), "image", img_path) == []

    # 1. Superseded status / superseded_by rules
    sup_missing = _base_v2_llm_profile(status="superseded", superseded_by=None)
    assert any("superseded_by" in e for e in validate_profile(sup_missing, "llm", llm_path))

    sup_self = _base_v2_llm_profile(status="superseded", superseded_by="m1-max-64g-oq4h-dflash2")
    assert any("cannot reference itself" in e for e in validate_profile(sup_self, "llm", llm_path))

    active_with_sup = _base_v2_llm_profile(status="active", superseded_by="m1-max-64g-newer")
    assert any("active profile cannot set superseded_by" in e for e in validate_profile(active_with_sup, "llm", llm_path))

    # 2. bench_env hard gates (swapouts_delta == 0, cold_cache_violations == 0, tolerance <= 2.0)
    bad_env = _base_v2_llm_profile()
    bad_env["bench_env"] = {
        "swapouts_delta": 12,
        "cold_cache_violations": 1,
        "prompt_token_tolerance_pct": 3.5,
    }
    env_errs = validate_profile(bad_env, "llm", llm_path)
    assert any("swapouts_delta" in e for e in env_errs)
    assert any("cold_cache_violations" in e for e in env_errs)
    assert any("prompt_token_tolerance_pct" in e for e in env_errs)

    # 3. Missing required 5 tasks in LLM v2.0 tg_by_task
    bad_tasks = _base_v2_llm_profile()
    del bad_tasks["metrics"]["tg_by_task"]["prose_en"]
    assert any("prose_en" in e for e in validate_profile(bad_tasks, "llm", llm_path))

    # 4. Same-caliber speedup ratio check (±0.03 tolerance) & Image timing_mode mismatch
    bad_ratio = _base_v2_llm_profile()
    bad_ratio["metrics"]["speedup_vs_stock"] = 1.97  # Peak 74.2 / 37.7 instead of Avg 66.1 / 37.7 = 1.75
    assert any("speedup_vs_stock" in e and "±0.03" in e for e in validate_profile(bad_ratio, "llm", llm_path))

    bad_img_tm = _base_v2_image_profile()
    bad_img_tm["baselines"]["stock"]["timing_mode"] = "cold_e2e"
    assert any("timing_mode" in e for e in validate_profile(bad_img_tm, "image", img_path))

    # 5. Ablation steps: invalid public_stage_key, Occam's razor placebo step, and final step mismatch
    bad_stage = _base_v2_llm_profile()
    bad_stage["ablation_steps"][1]["public_stage_key"] = "custom_secret_flag"
    assert any("PUBLIC_STAGE_KEYS" in e for e in validate_profile(bad_stage, "llm", llm_path))

    placebo = _base_v2_llm_profile()
    placebo["ablation_steps"].insert(
        3,
        {
            "step": "3b. Placebo env var",
            "layer": "m2m_opt",
            "public_stage_key": "kv_cache_compression",
            "tg_avg_tok_s": 55.6,
            "pp_4k_tok_s": 674.3,
            "peak_wired_gb": 27.90,
            "swapouts": 0,
        },
    )
    assert any("Occam's razor" in e for e in validate_profile(placebo, "llm", llm_path))

    mismatch_final = _base_v2_llm_profile()
    mismatch_final["ablation_steps"][-1]["tg_avg_tok_s"] = 74.2
    assert any("ablation_steps[-1]" in e for e in validate_profile(mismatch_final, "llm", llm_path))


def test_validate_ocp_gates_gate3_and_gate4() -> None:
    llm_path = Path("models/llm/qwen4-35b-a3b/profiles/m1-max-64g-oq4h-dflash2.yaml")
    good = _base_v2_llm_profile()

    # Gate 3: primary_pct < 60% without bottleneck_audit fails; with bottleneck_audit passes
    low_rf = {"primary_pct": 44.5, "gate": "kernel_bottleneck"}
    g3_errs = validate_ocp_gates(good, "llm", llm_path, roofline_info=low_rf)
    assert any("Gate 3" in e and "bottleneck_audit" in e for e in g3_errs)

    audited = _base_v2_llm_profile(
        bottleneck_audit={
            "engines_compared": ["oMLX 0.8.6rc2", "llama.cpp b13171", "vllm-mlx"],
            "root_cause": "Apple7 QMM gather dispatch bound on 256-expert routing",
        }
    )
    assert validate_ocp_gates(audited, "llm", llm_path, roofline_info=low_rf) == []

    # Gate 4.2: requires_sudo cannot claim tier_recommended / daily-best (even on v1.0!)
    sudo_daily = _base_v2_llm_profile(bench_spec_version="1.0", requires_sudo=True)
    g4_sudo_errs = validate_ocp_gates(sudo_daily, "llm", llm_path, roofline_info={"primary_pct": 70.0})
    assert any("Gate 4" in e and "sudo" in e for e in g4_sudo_errs)

    # Gate 4.3: LLM context floor (>= 16384 for >=24GB, >= 8192 for <24GB)
    low_ctx_64g = _base_v2_llm_profile(max_zero_swap_ctx=8192)
    assert any(
        "16384" in e
        for e in validate_ocp_gates(low_ctx_64g, "llm", llm_path, roofline_info={"primary_pct": 72.0})
    )

    low_ctx_16g = _base_v2_llm_profile(ram_gb=16, max_zero_swap_ctx=4096)
    assert any(
        "8192" in e
        for e in validate_ocp_gates(low_ctx_16g, "llm", llm_path, roofline_info={"primary_pct": 72.0})
    )

    # Gate 4.4: <3-bit cannot claim daily-best when an active zero-sudo >=4-bit peer on same (chip, ram) is smooth
    peer_4bit_smooth = _base_v2_llm_profile(
        profile_id="m1-max-64g-4bit-peer",
        precision_tier="4bit",
        requires_sudo=False,
        tier_recommended=False,
        role_tag="high-precision",
    )
    cand_2bit_daily = _base_v2_llm_profile(
        profile_id="m1-max-64g-2bit-gaming",
        quantization="GGUF UD-IQ2_XXS",
        precision_tier="2bit",
        tier_recommended=True,
        role_tag="daily-best",
    )
    g4_prec_errs = validate_ocp_gates(
        cand_2bit_daily,
        "llm",
        Path("models/llm/qwen4-35b-a3b/profiles/m1-max-64g-2bit-gaming.yaml"),
        peer_profiles=[peer_4bit_smooth],
        roofline_info={"primary_pct": 75.0},
    )
    assert any("Gate 4" in e and "<3-bit" in e for e in g4_prec_errs)

    # If the 2-bit profile is role_tag="speed-max" and tier_recommended=False, it passes cleanly!
    cand_2bit_companion = dict(cand_2bit_daily, tier_recommended=False, role_tag="speed-max")
    assert (
        validate_ocp_gates(
            cand_2bit_companion,
            "llm",
            Path("models/llm/qwen4-35b-a3b/profiles/m1-max-64g-2bit-gaming.yaml"),
            peer_profiles=[peer_4bit_smooth],
            roofline_info={"primary_pct": 75.0},
        )
        == []
    )


def test_validate_machine_ledger_tristate_and_completeness() -> None:
    path = Path("machines/m2-max-32g.yaml")
    known = {"qwen4-35b-a3b", "flux2-klein-9b", "deepseek-v4.1-flash"}

    good_flat = {
        "machine_id": "m2-max-32g",
        "chip": "Apple M2 Max (30-core GPU)",
        "gpu_cores": 30,
        "ram_gb": 32,
        "macos_version": "26.4",
        "calibrated_date": "2026-12-16",
        "calibration": {
            "dram_bw_gbs": 371.4,
            "fp16_tflops": 20.8,
            "bf16_tflops": 9.8,
            "nvme_read_gbs": 5.6,
            "zero_sudo_wired_limit_mb": 22528,
            "sudo_wired_limit_mb": 27648,
        },
        "models": {
            "qwen4-35b-a3b": {"state": "admitted", "profiles": ["m2-max-32g-oq4h-mtp5"]},
            "flux2-klein-9b": {"state": "measured_rejected", "reason": "Exceeded swap redline in stock mode"},
            "deepseek-v4.1-flash": {
                "state": "physically_infeasible",
                "reason": "Minimum 2-bit active weights exceed 32 GB RAM",
            },
        },
    }
    assert validate_machine_ledger(good_flat, path, known_model_slugs=known) == []

    # Grouped tri-state format is also valid
    good_grouped = deepcopy(good_flat)
    good_grouped["models"] = {
        "admitted": {"qwen4-35b-a3b": {"profiles": ["m2-max-32g-oq4h-mtp5"]}},
        "measured_rejected": {"flux2-klein-9b": {"reason": "Unusable >180s"}},
        "physically_infeasible": {"deepseek-v4.1-flash": {"reason": "Exceeds 32 GB"}},
    }
    assert validate_machine_ledger(good_grouped, path, known_model_slugs=known) == []

    # Incomplete model accounting fails completeness check
    incomplete = deepcopy(good_flat)
    del incomplete["models"]["flux2-klein-9b"]
    inc_errs = validate_machine_ledger(incomplete, path, known_model_slugs=known)
    assert any("missing tri-state accounting" in e and "flux2-klein-9b" in e for e in inc_errs)

    # Forbidden internal identifier check
    leaked = deepcopy(good_flat)
    leaked["notes"] = f"host {FORBIDDEN_INTERNAL_TERMS[0]}"
    assert any("forbidden internal identifier" in e for e in validate_machine_ledger(leaked, path))


def test_sku_gpu_cores_roofline_and_v2_three_point_ruler() -> None:
    assert len(CHIP_HARDWARE_CEILINGS) == 20

    # Binned vs full GPU core SKU differentiation
    assert resolve_chip_ceilings("Apple M2 Max", gpu_cores=30) == (400.0, 21.5)
    assert resolve_chip_ceilings("Apple M2 Max", gpu_cores=38) == (400.0, 27.2)
    assert resolve_chip_ceilings("Apple M2 Max") == (400.0, 27.2)

    assert resolve_chip_ceilings("Apple M4 Max", gpu_cores=32) == (410.0, 29.3)
    assert resolve_chip_ceilings("Apple M4 Max", gpu_cores=40) == (546.0, 36.6)

    assert resolve_chip_ceilings("Apple M3 Max", gpu_cores=30) == (300.0, 21.3)
    assert resolve_chip_ceilings("Apple M3 Max", gpu_cores=40) == (400.0, 28.4)

    assert resolve_chip_ceilings("Apple M1 Pro", gpu_cores=14) == (200.0, 9.1)
    assert resolve_chip_ceilings("Apple M1 Pro", gpu_cores=16) == (200.0, 10.4)

    # compute_profile_roofline & compute_three_point_ruler use tg_avg_tok_s (66.1) on v2.0, NOT tg_peak_tok_s (74.2)
    meta = {"slug": "qwen4-35b-a3b", "params": "35B total (3B active)"}
    v2_prof = _base_v2_llm_profile()
    rf = compute_profile_roofline("llm", meta, v2_prof)
    assert rf["decode_tok_s"] == 66.1
    assert rf["spec_version"] == "2.0"
    assert rf["spec_badge"] == "v2 (5-task avg)"
    assert rf["vs_stock"] == 1.75
    assert rf["vs_controlled"] == 1.49
    assert rf["pure_opt_pct"] == 49.0
    assert rf["requires_bottleneck_audit"] == (rf["primary_pct"] < 60.0)

    tp = compute_three_point_ruler("llm", v2_prof, rf, meta)
    assert tp["tuned_val"] == 66.1
    assert tp["baseline_val"] == 37.7
    assert tp["has_baseline"] is True
    assert tp["speedup"] == 1.75
    assert tp["vs_stock"] == 1.75
    assert tp["vs_controlled"] == 1.49
    assert tp["pure_opt_pct"] == 49.0
    assert tp["spec_version"] == "2.0"
    assert tp["spec_badge"] == "v2 (5-task avg)"
    assert tp["baseline_short_label"] == "llama.cpp"

    # Media SKU roofline uses gpu_cores=32 (29.3 TFLOPS) vs gpu_cores=40 (36.6 TFLOPS)
    img_32c = _base_v2_image_profile(gpu_cores=32)
    img_32c["metrics"]["sustained_tflops"] = 22.0
    rf_32 = compute_profile_roofline("image", {"slug": "demo-dit"}, img_32c)
    assert rf_32["chip_peak_tflops"] == 29.3
    assert rf_32["gate"] == "roofline_optimal"
    assert rf_32["requires_bottleneck_audit"] is False

    img_40c = deepcopy(img_32c)
    img_40c["gpu_cores"] = 40
    rf_40 = compute_profile_roofline("image", {"slug": "demo-dit"}, img_40c)
    assert rf_40["chip_peak_tflops"] == 36.6
    assert rf_40["primary_pct"] < rf_32["primary_pct"]
