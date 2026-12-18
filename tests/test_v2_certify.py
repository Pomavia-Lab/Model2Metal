"""Comprehensive tests for M2M-OCP two-layer certification (`model2metal/certify.py` & `m2m certify` CLI)."""
from __future__ import annotations

import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
from typing import Any

import yaml

from model2metal import cli
from model2metal.certify import (
    certify_all_machines,
    certify_machine,
    certify_profile,
    estimate_model_min_physical_gb,
    profile_track_key,
)
from model2metal.schema import FORBIDDEN_INTERNAL_TERMS


def _real_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _init_certify_repo(tmp_path: Path, *, with_quant_quality: bool = True) -> Path:
    """Create an isolated 3-model repository (LLM 35B, Image 4B, LLM 753B) for Layer 1 & Layer 2 tests."""
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "model2metal"\nversion = "0.3.0"\n', encoding="utf-8")

    qwen_meta: dict[str, Any] = {
        "slug": "qwen4-35b-a3b",
        "name": "Qwen4-35B-A3B",
        "category": "llm",
        "family": "Qwen4",
        "params": "35B MoE (3B active, Sparse QSA + GQA + PLE)",
        "source_repo": "Qwen/Qwen4-35B-A3B",
        "license": "Apache-2.0",
        "min_ram_gb": 16,
        "summary": "35B MoE frontier LLM.",
    }
    if with_quant_quality:
        qwen_meta["quant_quality"] = {
            "variants": {
                "oq4h-fp16": {
                    "hf_repo": "Qwen/Qwen4-35B-A3B",
                    "quantization": "oQ4h-mtp",
                    "precision_tier": "4bit",
                    "passed": True,
                    "kld": 0.018,
                    "ppl_wiki": 5.38,
                    "humaneval_retention_pct": 99.1,
                    "gsm8k_retention_pct": 98.7,
                    "ngram_loop_rate": 0.0,
                },
                "gguf-iq2-xxs": {
                    "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
                    "quantization": "UD-IQ2_XXS",
                    "precision_tier": "2bit",
                    "passed": True,
                    "kld": 0.094,
                    "ppl_wiki": 6.12,
                    "humaneval_retention_pct": 91.4,
                    "gsm8k_retention_pct": 89.5,
                    "ngram_loop_rate": 0.0,
                },
                "collapsed-iq1": {
                    "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
                    "quantization": "BROKEN-IQ1",
                    "precision_tier": "sub2bit",
                    "passed": False,
                    "kld": 0.62,
                    "humaneval_retention_pct": 54.0,
                    "ngram_loop_rate": 18.0,
                },
            },
            "runtime_modifiers": {
                "nvfp4-kv": {
                    "match": "nvfp4",
                    "passed": True,
                    "needle_16k_pct": 100.0,
                    "needle_32k_pct": 96.7,
                    "logit_kld_delta": 0.005,
                },
                "apple78-fp16-cast": {
                    "match": "bf16_to_fp16",
                    "passed": True,
                    "needle_16k_pct": 100.0,
                    "needle_32k_pct": 100.0,
                    "logit_kld_delta": 0.0004,
                },
            },
        }
    _write_yaml(repo / "models" / "llm" / "qwen4-35b-a3b" / "meta.yaml", qwen_meta)
    (repo / "models" / "llm" / "qwen4-35b-a3b" / "README.md").write_text("# Qwen4-35B-A3B\n", encoding="utf-8")

    _write_yaml(
        repo / "models" / "image" / "flux2-klein-4b" / "meta.yaml",
        {
            "slug": "flux2-klein-4b",
            "name": "FLUX.2-klein-4B",
            "category": "image",
            "family": "FLUX.2",
            "params": "4B DiT (4-step distilled)",
            "source_repo": "black-forest-labs/FLUX.2-klein-4B",
            "license": "Apache-2.0",
            "min_ram_gb": 16,
            "summary": "4B DiT image generator.",
        },
    )
    (repo / "models" / "image" / "flux2-klein-4b" / "README.md").write_text("# FLUX.2-klein-4B\n", encoding="utf-8")

    _write_yaml(
        repo / "models" / "llm" / "glm-5.3" / "meta.yaml",
        {
            "slug": "glm-5.3",
            "name": "GLM-5.3-753B",
            "category": "llm",
            "family": "GLM-5",
            "params": "753B MoE (78L, 256 experts, 40B active + NextN MTP)",
            "source_repo": "zai-org/GLM-5.3",
            "license": "MIT",
            "min_ram_gb": 256,
            "summary": "753B frontier MoE.",
        },
    )
    (repo / "models" / "llm" / "glm-5.3" / "README.md").write_text("# GLM-5.3\n", encoding="utf-8")
    return repo


def _v2_llm_profile(profile_id: str = "m4-24g-oq4h-dflash2", **overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "profile_id": profile_id,
        "bench_spec_version": "2.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": "Apple M4 (10-core GPU)",
        "gpu_cores": 10,
        "ram_gb": 24,
        "min_ram_gb": 24,
        "requires_sudo": False,
        "engine": "oMLX 0.8.6rc2",
        "quantization": "oQ4h-mtp",
        "precision_tier": "4bit",
        "max_zero_swap_ctx": 32768,
        "mode": "pure-ram",
        "tier_recommended": True,
        "role_tag": "daily-best",
        "contributor": "@nnzbw",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-16",
        "bench_env": {
            "timing_source": "client_sse_usage",
            "sampling": "temp=0.0 (greedy) + temp=0.7 verification",
            "tasks": ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"],
            "max_tokens": 384,
            "prompt_token_tolerance_pct": 1.1,
            "cold_cache_violations": 0,
            "swapouts_delta": 0,
            "thermal_state": "nominal",
            "n_gram_loop_rate": 0.0,
            "deterministic": True,
            "evidence_ref": "release:evidence-b2/m4-24g-qwen4.sanitized.jsonl",
            "evidence_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        },
        "metrics": {
            "tg_avg_tok_s": 96.0,
            "tg_median_tok_s": 95.2,
            "tg_peak_tok_s": 104.0,
            "tg_peak_task": "code_py",
            "tg_by_task": {
                "code_py": 104.0,
                "code_rust": 99.0,
                "math_reason": 100.0,
                "structured_json": 95.0,
                "prose_en": 82.0,
            },
            "pp_4k_tok_s": 510.0,
            "tg_4k_tok_s": 92.0,
            "tg_16k_tok_s": 88.0,
            "ttft_4k_s": 7.8,
            "ttft_warm_reuse_ms": 380.0,
            "tg_batch4_tok_s": 128.0,
            "peak_wired_gb": 18.2,
            "speedup_vs_stock": 2.00,
            "speedup_vs_controlled": 1.50,
        },
        "baselines": {
            "stock": {
                "tg_avg_tok_s": 48.0,
                "pp_4k_tok_s": 340.0,
                "peak_wired_gb": 19.0,
                "source": "llama.cpp b13171 stock Q4_K_M on same M4 24GB",
            },
            "controlled": {
                "tg_avg_tok_s": 64.0,
                "pp_4k_tok_s": 490.0,
                "peak_wired_gb": 18.6,
                "source": "oMLX 0.8.6rc2 single-step without DFlash2",
            },
        },
        "ablation_steps": [
            {
                "step": "1. Stock Baseline",
                "layer": "stock",
                "public_stage_key": "stock_baseline",
                "summary": "llama.cpp Q4_K_M default",
                "tg_avg_tok_s": 48.0,
                "pp_4k_tok_s": 340.0,
                "peak_wired_gb": 19.0,
                "swapouts": 0,
            },
            {
                "step": "2. Engine Switch",
                "layer": "engine",
                "public_stage_key": "engine_switch",
                "summary": "oMLX oQ4h single-step",
                "tg_avg_tok_s": 64.0,
                "pp_4k_tok_s": 490.0,
                "peak_wired_gb": 18.6,
                "swapouts": 0,
            },
            {
                "step": "3. +DFlash2 Speculative",
                "layer": "speculative",
                "public_stage_key": "speculative_decoding",
                "summary": "oMLX + DFlash2 Q4 drafter",
                "tg_avg_tok_s": 96.0,
                "pp_4k_tok_s": 510.0,
                "peak_wired_gb": 18.2,
                "swapouts": 0,
            },
        ],
        "notes": "Zero-cost speculative speedup (+50% vs controlled) within 18.2 GB Wired.",
        "quality_check": {"passed": True, "summary": "5-task deterministic + 0% n-gram loop"},
        "recipe": {"launch_cmd": "omlx serve --model Qwen/Qwen4-35B-A3B --max-context 32768"},
    }
    doc.update(overrides)
    return doc


def _v2_image_profile(profile_id: str = "m4-24g-mflux-8bit", **overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "profile_id": profile_id,
        "bench_spec_version": "2.0",
        "evidence_tier": "lab-audited",
        "status": "active",
        "chip": "Apple M4 (10-core GPU)",
        "gpu_cores": 10,
        "ram_gb": 24,
        "min_ram_gb": 16,
        "requires_sudo": False,
        "engine": "mflux 0.24.0",
        "quantization": "MLX 8-bit",
        "precision_tier": "8bit",
        "timing_mode": "resident_warm",
        "mode": "pure-ram",
        "tier_recommended": True,
        "role_tag": "daily-best",
        "contributor": "@nnzbw",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-16",
        "bench_env": {
            "swapouts_delta": 0,
            "thermal_state": "nominal",
            "pixel_std": 46.2,
        },
        "metrics": {
            "resolution": "1024x1024",
            "steps": 4,
            "gen_s": 18.0,
            "cold_e2e_s": 24.5,
            "warm_gen_s": 18.0,
            "sustained_tflops": 7.2,
            "peak_wired_gb": 8.4,
            "speedup_vs_stock": 2.50,
            "speedup_vs_controlled": 1.25,
        },
        "baselines": {
            "stock": {
                "gen_s": 45.0,
                "timing_mode": "resident_warm",
                "peak_wired_gb": 13.5,
                "source": "PyTorch MPS BF16 resident warm on same M4 24GB",
            },
            "controlled": {
                "gen_s": 22.5,
                "timing_mode": "resident_warm",
                "peak_wired_gb": 11.0,
                "source": "mflux BF16 resident warm without Q8",
            },
        },
        "quality_check": {"passed": True, "summary": "LPIPS 0.011, SSIM 0.989"},
        "recipe": {"launch_cmd": "mflux-generate --model black-forest-labs/FLUX.2-klein-4B -q 8"},
    }
    doc.update(overrides)
    return doc


def test_gate1_physical_reality_and_supply_chain_lock(tmp_path: Path) -> None:
    repo = _init_certify_repo(tmp_path)
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"

    # 1. Clean v2.0 profile passes all 5 gates and hits silicon_limit_certified (>=75% of M4 120 GB/s)
    good_p = _write_yaml(pdir / "m4-24g-oq4h-dflash2.yaml", _v2_llm_profile())
    rep = certify_profile(good_p, repo_root=repo)
    assert rep["passed"] is True, rep["errors"]
    assert all(rep["gates"][f"gate_{i}"]["passed"] for i in range(1, 6))
    assert rep["silicon_limit_certified"] is True
    assert rep["community_bounty_target"] is False
    assert rep["evolution_status"] == "NEW_TRACK_UNLOCKED"
    good_p.unlink()

    # 2. Telemetry failures: swapouts_delta, cold_cache_violations, prompt_token_tolerance_pct, thermal_state, evidence_sha256
    bad_env = _v2_llm_profile("m4-24g-bad-telemetry")
    bad_env["bench_env"]["swapouts_delta"] = 128
    bad_env["bench_env"]["cold_cache_violations"] = 2
    bad_env["bench_env"]["prompt_token_tolerance_pct"] = 4.5
    bad_env["bench_env"]["thermal_state"] = "critical"
    bad_env["bench_env"]["evidence_sha256"] = "not-a-sha256"
    bad_p = _write_yaml(pdir / "m4-24g-bad-telemetry.yaml", bad_env)
    rep_bad = certify_profile(bad_p, repo_root=repo)
    assert rep_bad["passed"] is False
    assert rep_bad["gates"]["gate_1"]["passed"] is False
    joined_g1 = "\n".join(rep_bad["gates"]["gate_1"]["errors"])
    assert "swapouts_delta" in joined_g1
    assert "cold_cache_violations" in joined_g1
    assert "prompt_token_tolerance_pct" in joined_g1
    assert "thermal_state" in joined_g1
    assert "evidence_sha256" in joined_g1
    bad_p.unlink()

    # 3. Media timing_mode mismatch vs baselines fails Gate 1
    img_dir = repo / "models" / "image" / "flux2-klein-4b" / "profiles"
    bad_img = _v2_image_profile("m4-24g-bad-timing")
    bad_img["baselines"]["stock"]["timing_mode"] = "cold_e2e"
    bad_img_p = _write_yaml(img_dir / "m4-24g-bad-timing.yaml", bad_img)
    rep_img = certify_profile(bad_img_p, repo_root=repo)
    assert rep_img["passed"] is False
    assert rep_img["gates"]["gate_1"]["passed"] is False
    assert any("timing_mode" in e for e in rep_img["gates"]["gate_1"]["errors"])
    bad_img_p.unlink()

    # 4. Supply-chain lock: third-party HF repo without hf_revision + missing .patch + unpinned git clone + forbidden term
    bad_sc = _v2_llm_profile(
        "m4-24g-bad-supply",
        hf_repo="oyacaro/Qwen4-35B-A3B-Custom-GGUF",
        contributor="@external-dev",
        notes=f"Internal leak {FORBIDDEN_INTERNAL_TERMS[0]}",
        recipe={
            "launch_cmd": "git clone https://github.com/someone/llama.cpp && ./llama-server",
            "patches": [
                {
                    "path": "models/llm/qwen4-35b-a3b/patches/missing.patch",
                    "kind": "git-diff",
                    "base_commit": "shortsha",
                    "description": "Unpinned external fork",
                }
            ],
        },
    )
    bad_sc_p = _write_yaml(pdir / "m4-24g-bad-supply.yaml", bad_sc)
    rep_sc = certify_profile(bad_sc_p, repo_root=repo)
    assert rep_sc["passed"] is False
    assert rep_sc["gates"]["gate_1"]["passed"] is False
    sc_errs = "\n".join(rep_sc["gates"]["gate_1"]["errors"])
    assert "git clone" in sc_errs
    assert "does not exist" in sc_errs
    assert "base_commit" in sc_errs
    assert "hf_revision" in sc_errs
    assert "forbidden internal identifier" in sc_errs
    bad_sc_p.unlink()

    # 5. Valid in-repo unified diff .patch + 40-char base_commit + hex hf_revision passes Gate 1
    patch_file = repo / "models" / "llm" / "qwen4-35b-a3b" / "patches" / "qsa_metal.patch"
    patch_file.parent.mkdir(parents=True, exist_ok=True)
    patch_file.write_text("--- a/qsa.metal\n+++ b/qsa.metal\n@@ -1,1 +1,1 @@\n-old\n+new\n", encoding="utf-8")
    good_sc = _v2_llm_profile(
        "m4-24g-locked-patch",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        hf_revision="f0e1d2c3b4a5968778695a4b3c2d1e0f9a8b7c6d",
        quantization="GGUF UD-IQ2_XXS",
        precision_tier="2bit",
        tier_recommended=False,
        role_tag="speed-max",
        recipe={
            "launch_cmd": "llama-server -m qwen4-iq2.gguf",
            "patches": [
                {
                    "path": "models/llm/qwen4-35b-a3b/patches/qsa_metal.patch",
                    "kind": "git-diff",
                    "base_commit": "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
                    "description": "Audited QSA Metal kernel optimization",
                }
            ],
        },
    )
    good_sc_p = _write_yaml(pdir / "m4-24g-locked-patch.yaml", good_sc)
    rep_good_sc = certify_profile(good_sc_p, repo_root=repo)
    assert rep_good_sc["passed"] is True, rep_good_sc["errors"]


def test_gate2_intelligence_media_fidelity_and_quant_quality_layers(tmp_path: Path) -> None:
    repo = _init_certify_repo(tmp_path, with_quant_quality=True)
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"
    img_dir = repo / "models" / "image" / "flux2-klein-4b" / "profiles"

    # 1. 2-bit weights + lossy nvfp4 KV resolves BOTH variants & runtime_modifiers in meta.yaml -> PASS
    good_2bit = _v2_llm_profile(
        "m4-24g-iq2-nvfp4",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        hf_revision="abcdef0123456789abcdef0123456789abcdef01",
        quantization="GGUF UD-IQ2_XXS (--kv-format nvfp4)",
        precision_tier="2bit",
        tier_recommended=False,
        role_tag="speed-max",
    )
    p_2bit = _write_yaml(pdir / "m4-24g-iq2-nvfp4.yaml", good_2bit)
    rep_2bit = certify_profile(p_2bit, repo_root=repo)
    assert rep_2bit["passed"] is True, rep_2bit["errors"]
    assert rep_2bit["gates"]["gate_2"]["details"]["quant_quality_resolved"] is True
    assert rep_2bit["gates"]["gate_2"]["details"]["quant_quality_variant_id"] == "gguf-iq2-xxs"
    p_2bit.unlink()

    # 2. Sub-2-bit variant breaching KLD/retention/loop floors in meta.yaml -> FAILS Gate 2
    collapsed = _v2_llm_profile(
        "m4-24g-broken-iq1",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        hf_revision="abcdef0123456789abcdef0123456789abcdef01",
        quantization="BROKEN-IQ1",
        precision_tier="sub2bit",
        quant_quality_ref="collapsed-iq1",
        tier_recommended=False,
        role_tag="speed-max",
    )
    p_col = _write_yaml(pdir / "m4-24g-broken-iq1.yaml", collapsed)
    rep_col = certify_profile(p_col, repo_root=repo)
    assert rep_col["passed"] is False
    assert rep_col["gates"]["gate_2"]["passed"] is False
    g2_txt = "\n".join(rep_col["gates"]["gate_2"]["errors"])
    assert "KLD ceiling" in g2_txt
    assert "retention floor" in g2_txt
    p_col.unlink()

    # 3. Runtime loop rate > 0, black image (pixel_std=0), and unusable tier fail Gate 2
    looping = _v2_llm_profile("m4-24g-looping")
    looping["bench_env"]["n_gram_loop_rate"] = 6.5
    p_loop = _write_yaml(pdir / "m4-24g-looping.yaml", looping)
    rep_loop = certify_profile(p_loop, repo_root=repo)
    assert rep_loop["gates"]["gate_2"]["passed"] is False
    assert any("n_gram_loop_rate" in e for e in rep_loop["gates"]["gate_2"]["errors"])
    p_loop.unlink()

    black_img = _v2_image_profile("m4-24g-black-frame")
    black_img["bench_env"]["pixel_std"] = 0.0
    p_blk = _write_yaml(img_dir / "m4-24g-black-frame.yaml", black_img)
    rep_blk = certify_profile(p_blk, repo_root=repo)
    assert rep_blk["gates"]["gate_2"]["passed"] is False
    assert any("pixel_std" in e for e in rep_blk["gates"]["gate_2"]["errors"])
    p_blk.unlink()

    # 4. Missing quant_quality in meta.yaml: fails v2.0 lab-audited <4-bit, but warns (passes) legacy v1.0
    repo_no_qq = _init_certify_repo(tmp_path / "no_qq", with_quant_quality=False)
    pdir_no_qq = repo_no_qq / "models" / "llm" / "qwen4-35b-a3b" / "profiles"

    v2_lab_sub4 = _v2_llm_profile(
        "m4-24g-v2-lab-noqq",
        quantization="GGUF UD-IQ3_XXS",
        precision_tier="3bit",
        evidence_tier="lab-audited",
        tier_recommended=False,
        role_tag="speed-max",
    )
    p_v2_noqq = _write_yaml(pdir_no_qq / "m4-24g-v2-lab-noqq.yaml", v2_lab_sub4)
    rep_v2_noqq = certify_profile(p_v2_noqq, repo_root=repo_no_qq)
    assert rep_v2_noqq["passed"] is False
    assert rep_v2_noqq["gates"]["gate_2"]["passed"] is False
    assert any("quant_quality" in e for e in rep_v2_noqq["gates"]["gate_2"]["errors"])
    p_v2_noqq.unlink()

    v1_legacy_sub4 = {
        "profile_id": "m4-24g-v1-legacy-iq3",
        "bench_spec_version": "1.0",
        "chip": "Apple M4",
        "ram_gb": 24,
        "engine": "Splash v1.8.0",
        "quantization": "GGUF UD-IQ3_XXS",
        "precision_tier": "3bit",
        "mode": "pure-ram",
        "contributor": "@nnzbw",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-10",
        "metrics": {"pp_4k_tok_s": 420.0, "tg_peak_tok_s": 68.6, "peak_wired_gb": 17.5},
        "quality_check": {"passed": True, "summary": "3/3 deterministic checks passed"},
        "recipe": {"launch_cmd": "splash serve --model demo"},
    }
    p_v1 = _write_yaml(pdir_no_qq / "m4-24g-v1-legacy-iq3.yaml", v1_legacy_sub4)
    rep_v1 = certify_profile(p_v1, repo_root=repo_no_qq)
    assert rep_v1["passed"] is True, rep_v1["errors"]
    assert any("quant_quality" in w for w in rep_v1["warnings"])


def test_gate3_roofline_squeeze_nvme_wall_and_occams_razor(tmp_path: Path) -> None:
    repo = _init_certify_repo(tmp_path)
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"

    # 1. Low Roofline (<60%) on M5 Ultra 256GB without bottleneck_audit fails Gate 3
    low_eta = _v2_llm_profile(
        "m5-ultra-256g-unoptimized",
        chip="Apple M5 Ultra (80-core GPU)",
        gpu_cores=80,
        ram_gb=256,
        min_ram_gb=256,
        ablation_steps=None,
    )
    low_eta.pop("ablation_steps", None)
    p_low = _write_yaml(pdir / "m5-ultra-256g-unoptimized.yaml", low_eta)
    rep_low = certify_profile(p_low, repo_root=repo)
    assert rep_low["passed"] is False
    assert rep_low["gates"]["gate_3"]["passed"] is False
    assert any("bottleneck_audit" in e for e in rep_low["gates"]["gate_3"]["errors"])
    p_low.unlink()

    # 2. Same <60% profile WITH structured bottleneck_audit passes Gate 3 & sets community_bounty_target=True
    audited = deepcopy(low_eta)
    audited["profile_id"] = "m5-ultra-256g-audited-bounty"
    audited["bottleneck_audit"] = {
        "engines_compared": ["oMLX 0.8.6rc2", "Splash v1.8.0", "llama.cpp b13171"],
        "root_cause": "256-expert sparse gather dispatch latency caps M=1 decode below 60% of 1228 GB/s bus.",
    }
    p_aud = _write_yaml(pdir / "m5-ultra-256g-audited-bounty.yaml", audited)
    rep_aud = certify_profile(p_aud, repo_root=repo)
    assert rep_aud["passed"] is True, rep_aud["errors"]
    assert rep_aud["community_bounty_target"] is True
    assert rep_aud["silicon_limit_certified"] is False
    p_aud.unlink()

    # 3. Hybrid NVMe offload hitting >=85% of machine ledger calibrated nvme_seq_read_gb_s -> silicon_limit_certified!
    nvme_prof = deepcopy(low_eta)
    nvme_prof["profile_id"] = "m5-ultra-256g-hybrid-nvme"
    nvme_prof["mode"] = "double-hybrid"
    nvme_prof["metrics"]["ssd_peak_gb_s"] = 6.2
    p_nvme = _write_yaml(pdir / "m5-ultra-256g-hybrid-nvme.yaml", nvme_prof)
    ledger = {
        "machine_id": "m5-ultra-256g",
        "chip": "Apple M5 Ultra",
        "ram_gb": 256,
        "calibration": {"dram_bw_gbs": 1180.0, "fp16_tflops": 135.0, "nvme_seq_read_gb_s": 7.0, "zero_sudo_wired_limit_mb": 200000},
        "models": {},
    }
    rep_nvme = certify_profile(p_nvme, repo_root=repo, machine_ledger=ledger)
    assert rep_nvme["passed"] is True, rep_nvme["errors"]
    assert rep_nvme["silicon_limit_certified"] is True
    assert rep_nvme["community_bounty_target"] is False
    p_nvme.unlink()

    # 4. Occam's Razor: placebo step in ablation_steps fails Gate 3 specifically
    placebo = _v2_llm_profile("m4-24g-placebo-step")
    placebo["ablation_steps"].insert(
        2,
        {
            "step": "2b. Placebo env var",
            "layer": "m2m_opt",
            "public_stage_key": "kv_cache_compression",
            "summary": "No-op flag",
            "tg_avg_tok_s": 64.0,
            "pp_4k_tok_s": 490.0,
            "peak_wired_gb": 18.7,
            "swapouts": 0,
        },
    )
    p_pl = _write_yaml(pdir / "m4-24g-placebo-step.yaml", placebo)
    rep_pl = certify_profile(p_pl, repo_root=repo)
    assert rep_pl["passed"] is False
    assert rep_pl["gates"]["gate_3"]["passed"] is False
    assert any("Occam's razor" in e for e in rep_pl["gates"]["gate_3"]["errors"])


def test_gate4_recommendation_anti_gaming_all_five_rules(tmp_path: Path) -> None:
    repo = _init_certify_repo(tmp_path)
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"

    # Seed an active zero-sudo 4-bit smooth profile on M4 24GB
    _write_yaml(
        pdir / "m4-24g-4bit-smooth.yaml",
        _v2_llm_profile("m4-24g-4bit-smooth", tier_recommended=False, role_tag="high-precision"),
    )

    # Rule 1: experimental tier cannot claim daily-best / tier_recommended
    exp_prof = _v2_llm_profile("m4-24g-exp-daily", bottleneck_audit="Slow experimental fallback audited.")
    exp_prof["metrics"]["tg_avg_tok_s"] = 12.0
    exp_prof["metrics"]["speedup_vs_stock"] = 1.20
    exp_prof["metrics"]["speedup_vs_controlled"] = 1.00
    exp_prof["baselines"]["stock"]["tg_avg_tok_s"] = 10.0
    exp_prof["baselines"]["controlled"]["tg_avg_tok_s"] = 12.0
    exp_prof.pop("ablation_steps", None)
    p_exp = _write_yaml(pdir / "m4-24g-exp-daily.yaml", exp_prof)
    rep_exp = certify_profile(p_exp, repo_root=repo)
    assert rep_exp["gates"]["gate_4"]["passed"] is False
    p_exp.unlink()

    # Rule 2: requires_sudo=True cannot claim daily-best
    sudo_daily = _v2_llm_profile("m4-24g-sudo-daily", requires_sudo=True)
    p_sudo = _write_yaml(pdir / "m4-24g-sudo-daily.yaml", sudo_daily)
    rep_sudo = certify_profile(p_sudo, repo_root=repo)
    assert rep_sudo["gates"]["gate_4"]["passed"] is False
    assert any("sudo" in e for e in rep_sudo["gates"]["gate_4"]["errors"])
    p_sudo.unlink()

    # Rule 3: zero-swap context < 16384 on >=24GB Mac fails daily-best
    short_ctx = _v2_llm_profile("m4-24g-ctx4k-daily", max_zero_swap_ctx=4096)
    p_ctx = _write_yaml(pdir / "m4-24g-ctx4k-daily.yaml", short_ctx)
    rep_ctx = certify_profile(p_ctx, repo_root=repo)
    assert rep_ctx["gates"]["gate_4"]["passed"] is False
    assert any("16384" in e for e in rep_ctx["gates"]["gate_4"]["errors"])
    p_ctx.unlink()

    # Rule 4: <3-bit cannot hijack daily-best when >=4-bit zero-sudo peer on same machine is already smooth
    gaming_2bit = _v2_llm_profile(
        "m4-24g-2bit-hijack",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        hf_revision="abcdef0123456789abcdef0123456789abcdef01",
        quantization="GGUF UD-IQ2_XXS",
        precision_tier="2bit",
        tier_recommended=True,
        role_tag="daily-best",
    )
    p_hijack = _write_yaml(pdir / "m4-24g-2bit-hijack.yaml", gaming_2bit)
    rep_hijack = certify_profile(p_hijack, repo_root=repo)
    assert rep_hijack["gates"]["gate_4"]["passed"] is False
    assert any("<3-bit" in e for e in rep_hijack["gates"]["gate_4"]["errors"])
    p_hijack.unlink()

    # Rule 5: empty/malformed structured 4D tradeoffs fails Gate 4
    bad_td = _v2_llm_profile("m4-24g-empty-tradeoffs", tradeoffs={"quality": ""})
    p_td = _write_yaml(pdir / "m4-24g-empty-tradeoffs.yaml", bad_td)
    rep_td = certify_profile(p_td, repo_root=repo)
    assert rep_td["gates"]["gate_4"]["passed"] is False
    assert any("tradeoffs" in e for e in rep_td["gates"]["gate_4"]["errors"])


def test_gate5_4d_same_track_evolution_modes(tmp_path: Path) -> None:
    repo = _init_certify_repo(tmp_path)
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"

    # 1. First entry in 4D track -> NEW_TRACK_UNLOCKED
    champ_doc = _v2_llm_profile("m4-24g-oq4h-v2")
    champ_p = _write_yaml(pdir / "m4-24g-oq4h-v2.yaml", champ_doc)
    rep_new = certify_profile(champ_p, repo_root=repo)
    assert rep_new["passed"] is True
    assert rep_new["evolution_status"] == "NEW_TRACK_UNLOCKED"

    # 2. In-place update of same profile_id (either external updated file or in_place=True) -> IN_PLACE_UPDATE
    updated_doc = _v2_llm_profile("m4-24g-oq4h-v2")
    updated_doc["metrics"]["tg_avg_tok_s"] = 99.6
    updated_doc["metrics"]["speedup_vs_stock"] = round(99.6 / 48.0, 2)
    updated_doc["metrics"]["speedup_vs_controlled"] = round(99.6 / 64.0, 2)
    updated_doc["ablation_steps"][-1]["tg_avg_tok_s"] = 99.6
    scratch_update = _write_yaml(tmp_path / "scratch" / "m4-24g-oq4h-v2.yaml", updated_doc)
    rep_inplace = certify_profile(scratch_update, repo_root=repo)
    assert rep_inplace["passed"] is True, rep_inplace["errors"]
    assert rep_inplace["evolution_status"] == "IN_PLACE_UPDATE"
    assert rep_inplace["superseded_candidates"] == []

    # 3. Same 4D track challenger with <5% gain and no Wired/ctx win -> BELOW_CHAMPION (fails Gate 5)
    slower_doc = _v2_llm_profile("m4-24g-oq4h-slower")
    slower_doc["metrics"]["tg_avg_tok_s"] = 92.0
    slower_doc["metrics"]["speedup_vs_stock"] = round(92.0 / 48.0, 2)
    slower_doc["metrics"]["speedup_vs_controlled"] = round(92.0 / 64.0, 2)
    slower_doc["ablation_steps"][-1]["tg_avg_tok_s"] = 92.0
    slower_p = _write_yaml(pdir / "m4-24g-oq4h-slower.yaml", slower_doc)
    rep_below = certify_profile(slower_p, repo_root=repo)
    assert rep_below["passed"] is False
    assert rep_below["gates"]["gate_5"]["passed"] is False
    assert rep_below["evolution_status"] == "BELOW_CHAMPION"
    slower_p.unlink()

    # 4. Same 4D track challenger with >=5% gain -> SUPERSEDES_CHAMPION + outputs superseded_candidates!
    faster_doc = _v2_llm_profile("m4-24g-oq4h-nextgen")
    faster_doc["metrics"]["tg_avg_tok_s"] = 105.6  # +10.0% over 96.0
    faster_doc["metrics"]["speedup_vs_stock"] = round(105.6 / 48.0, 2)
    faster_doc["metrics"]["speedup_vs_controlled"] = round(105.6 / 64.0, 2)
    faster_doc["ablation_steps"][-1]["tg_avg_tok_s"] = 105.6
    faster_p = _write_yaml(pdir / "m4-24g-oq4h-nextgen.yaml", faster_doc)
    rep_sup = certify_profile(faster_p, repo_root=repo)
    assert rep_sup["passed"] is True, rep_sup["errors"]
    assert rep_sup["evolution_status"] == "SUPERSEDES_CHAMPION"
    assert rep_sup["superseded_candidates"] == ["m4-24g-oq4h-v2"]
    assert profile_track_key(faster_doc) == ("m4", 24, "4bit", False)

    # 5. Cross-spec v2.0 vs legacy v1.0 incumbent: SPEC_UPGRADE_ELIGIBLE vs code_py >= +5% win
    faster_p.unlink()
    champ_p.unlink()
    _write_yaml(
        pdir / "m1-max-64g-v1-peak.yaml",
        {
            "profile_id": "m1-max-64g-v1-peak",
            "bench_spec_version": "1.0",
            "chip": "Apple M1 Max (32-core GPU)",
            "ram_gb": 64,
            "max_zero_swap_ctx": 32768,
            "precision_tier": "4bit",
            "requires_sudo": False,
            "engine": "oMLX 0.8.5",
            "quantization": "oQ4h-mtp",
            "mode": "pure-ram",
            "contributor": "@nnzbw",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-10",
            "metrics": {"pp_4k_tok_s": 620.0, "tg_peak_tok_s": 102.0, "peak_wired_gb": 29.0},
            "quality_check": {"passed": True, "summary": "3/3 pass"},
            "recipe": {"launch_cmd": "omlx serve"},
        },
    )
    v2_spec_up = _v2_llm_profile(
        "m1-max-64g-v2-eligible",
        chip="Apple M1 Max (32-core GPU)",
        gpu_cores=32,
        ram_gb=64,
        min_ram_gb=64,
        bottleneck_audit="Compared oMLX, Splash, and llama.cpp on M1 Max 64GB.",
    )
    v2_spec_up["metrics"]["peak_wired_gb"] = 29.0
    p_spec_up = _write_yaml(pdir / "m1-max-64g-v2-eligible.yaml", v2_spec_up)
    rep_spec_up = certify_profile(p_spec_up, repo_root=repo)
    assert rep_spec_up["passed"] is True, rep_spec_up["errors"]
    assert rep_spec_up["evolution_status"] == "SPEC_UPGRADE_ELIGIBLE"
    assert rep_spec_up["superseded_candidates"] == []


def test_layer2_certify_machine_tristate_and_scenario_c_radar(tmp_path: Path) -> None:
    repo = _init_certify_repo(tmp_path)
    qwen_pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"
    img_pdir = repo / "models" / "image" / "flux2-klein-4b" / "profiles"
    glm_pdir = repo / "models" / "llm" / "glm-5.3" / "profiles"

    _write_yaml(qwen_pdir / "m4-24g-oq4h-dflash2.yaml", _v2_llm_profile("m4-24g-oq4h-dflash2"))
    _write_yaml(img_pdir / "m4-24g-mflux-8bit.yaml", _v2_image_profile("m4-24g-mflux-8bit"))
    _write_yaml(
        glm_pdir / "m5-ultra-256g-iq2m.yaml",
        {
            "profile_id": "m5-ultra-256g-iq2m",
            "bench_spec_version": "1.0",
            "chip": "Apple M5 Ultra (80-core GPU)",
            "ram_gb": 256,
            "engine": "llama.cpp b13171",
            "quantization": "GGUF UD-IQ2_M",
            "mode": "pure-ram",
            "contributor": "@nnzbw",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-10",
            "metrics": {"pp_4k_tok_s": 310.0, "tg_peak_tok_s": 46.8, "peak_wired_gb": 225.0},
            "quality_check": {"passed": True, "summary": "3/3 pass"},
            "recipe": {"launch_cmd": "llama-server -m glm5.gguf"},
        },
    )

    mdir = repo / "machines"
    # 1. Complete 100% tri-state 24GB ledger passes certify_machine
    m4_ledger = {
        "machine_id": "m4-24g",
        "chip": "Apple M4 (10-core GPU)",
        "gpu_cores": 10,
        "ram_gb": 24,
        "macos_version": "27.2.1",
        "calibrated_date": "2026-12-16",
        "calibration": {
            "dram_bw_gbs": 115.4,
            "fp16_tflops": 8.9,
            "bf16_tflops": 8.9,
            "nvme_seq_read_gb_s": 3.4,
            "zero_sudo_wired_limit_mb": 17408,
            "sudo_wired_limit_mb": 20480,
        },
        "models": {
            "admitted": {
                "qwen4-35b-a3b": {"profiles": ["m4-24g-oq4h-dflash2"]},
            },
            "measured_rejected": {
                "flux2-klein-4b": {"reason": "Simulated early-stop rejection test case"},
            },
            "physically_infeasible": {
                "glm-5.3": {"reason": "753B MoE min 2-bit working set (~204 GiB) exceeds 20 GiB Metal ceiling"},
            },
        },
    }
    m4_path = _write_yaml(mdir / "m4-24g.yaml", m4_ledger)
    m4_rep = certify_machine("m4-24g", repo_root=repo)
    assert m4_rep["passed"] is True, m4_rep["errors"]
    assert m4_rep["coverage_pct"] == 100.0
    assert m4_rep["counts"] == {
        "repo_models": 3,
        "admitted": 1,
        "measured_rejected": 1,
        "physically_infeasible": 1,
        "missing": 0,
    }

    # 2. Lazy/false physically_infeasible claim (claiming 4B DiT is physically_infeasible on 24GB Mac) FAILS!
    lazy_ledger = deepcopy(m4_ledger)
    lazy_ledger["models"]["measured_rejected"] = {}
    lazy_ledger["models"]["physically_infeasible"]["flux2-klein-4b"] = {
        "reason": "Lazily skipped without testing",
    }
    _write_yaml(m4_path, lazy_ledger)
    lazy_rep = certify_machine(m4_path, repo_root=repo)
    assert lazy_rep["passed"] is False
    assert any("invalid physically_infeasible exemption for 'flux2-klein-4b'" in e for e in lazy_rep["errors"])

    # Restore valid m4-24g ledger & add a 256GB M5 Ultra ledger
    _write_yaml(m4_path, m4_ledger)
    _write_yaml(
        mdir / "m5-ultra-256g.yaml",
        {
            "machine_id": "m5-ultra-256g",
            "chip": "Apple M5 Ultra (80-core GPU)",
            "gpu_cores": 80,
            "ram_gb": 256,
            "macos_version": "27.2.1",
            "calibrated_date": "2026-12-16",
            "calibration": {
                "dram_bw_gbs": 1188.0,
                "fp16_tflops": 135.2,
                "nvme_seq_read_gb_s": 8.7,
                "zero_sudo_wired_limit_mb": 196608,
                "sudo_wired_limit_mb": 249036,
            },
            "models": {
                "qwen4-35b-a3b": {"state": "measured_rejected", "reason": "Placeholder rejection in synthetic fleet"},
                "flux2-klein-4b": {"state": "measured_rejected", "reason": "Placeholder rejection in synthetic fleet"},
                "glm-5.3": {"state": "admitted", "profiles": ["m5-ultra-256g-iq2m"]},
            },
        },
    )

    # 3. Scenario C: Add a brand-new 160B frontier model to repo -> incremental radar classifies m4-24g as
    #    auto_exempt_physically_infeasible (with byte math proof) and m5-ultra-256g as targeted_bench_required!
    _write_yaml(
        repo / "models" / "llm" / "qwen5-160b-moe" / "meta.yaml",
        {
            "slug": "qwen5-160b-moe",
            "name": "Qwen5-160B-MoE",
            "category": "llm",
            "family": "Qwen5",
            "params": "160B MoE (12B active)",
            "source_repo": "Qwen/Qwen5-160B-MoE",
            "license": "Apache-2.0",
            "min_ram_gb": 64,
            "summary": "New 160B MoE added in Scenario C.",
        },
    )
    (repo / "models" / "llm" / "qwen5-160b-moe" / "README.md").write_text("# Qwen5-160B\n", encoding="utf-8")

    est = estimate_model_min_physical_gb("llm", {"slug": "qwen5-160b-moe", "params": "160B MoE (12B active)"})
    assert est["min_physical_gb"] > 20.0
    assert est["min_physical_gb"] < 240.0

    radar_rep = certify_all_machines(repo_root=repo, incremental_model="qwen5-160b-moe")
    assert radar_rep["passed"] is True, radar_rep["errors"]
    rinfo = radar_rep["incremental_radar"]["qwen5-160b-moe"]
    assert [x["machine_id"] for x in rinfo["auto_exempt_physically_infeasible"]] == ["m4-24g"]
    assert "byte_math_proof" in rinfo["auto_exempt_physically_infeasible"][0]
    assert [x["machine_id"] for x in rinfo["targeted_bench_required"]] == ["m5-ultra-256g"]
    assert rinfo["already_certified"] == []

    # Querying an already-accounted model (`qwen4-35b-a3b`) classifies both machines as `already_certified`
    radar_done = certify_all_machines(repo_root=repo, incremental_model="qwen4-35b-a3b")
    assert radar_done["passed"] is True
    assert radar_done["incremental_radar"]["qwen4-35b-a3b"]["counts"]["already_certified"] == 2


def test_cli_certify_profile_machine_and_machine_all_flags(tmp_path: Path) -> None:
    repo = _init_certify_repo(tmp_path)
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"
    good_p = _write_yaml(pdir / "m4-24g-oq4h-dflash2.yaml", _v2_llm_profile("m4-24g-oq4h-dflash2"))

    # 1. `m2m certify --profile <yaml> --json --out <report.json>`
    out_json = tmp_path / "profile_cert.json"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(
            [
                "certify",
                "--profile",
                str(good_p),
                "--repo-root",
                str(repo),
                "--json",
                "--out",
                str(out_json),
            ]
        )
    assert rc == 0
    parsed_stdout = json.loads(buf.getvalue())
    parsed_file = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_stdout["passed"] is True
    assert parsed_file["profile_id"] == "m4-24g-oq4h-dflash2"

    # 2. External scratch `/tmp`-style emitted YAML outside `models/.../profiles/`
    scratch_yaml = _write_yaml(
        tmp_path / "emitted_candidate.yaml",
        _v2_llm_profile(
            "emitted_candidate",
            model_slug="qwen4-35b-a3b",
            category="llm",
            chip="Apple M1 Pro (16-core GPU)",
            gpu_cores=16,
            ram_gb=16,
            min_ram_gb=16,
            max_zero_swap_ctx=16384,
            bottleneck_audit="Compared llama.cpp and oMLX on M1 Pro 16GB.",
        ),
    )
    buf_sc = io.StringIO()
    with contextlib.redirect_stdout(buf_sc):
        rc_sc = cli.main(["certify", "--profile", str(scratch_yaml), "--repo-root", str(repo), "--json"])
    assert rc_sc == 0
    assert json.loads(buf_sc.getvalue())["passed"] is True

    # 3. `m2m certify --machine --all --incremental-model qwen4-35b-a3b` AND `m2m certify --all ...`
    mdir = repo / "machines"
    _write_yaml(
        mdir / "m4-24g.yaml",
        {
            "machine_id": "m4-24g",
            "chip": "Apple M4",
            "ram_gb": 24,
            "calibration": {"dram_bw_gbs": 115.0, "fp16_tflops": 9.0, "zero_sudo_wired_limit_mb": 17408},
            "models": {
                "qwen4-35b-a3b": {"state": "admitted", "profiles": ["m4-24g-oq4h-dflash2"]},
                "flux2-klein-4b": {"state": "measured_rejected", "reason": "Rejected in test"},
                "glm-5.3": {"state": "physically_infeasible", "reason": "Exceeds 24GB"},
            },
        },
    )

    for argv in (
        ["certify", "--machine", "m4-24g", "--repo-root", str(repo), "--json"],
        ["certify", "--machine", "--all", "--incremental-model", "qwen4-35b-a3b", "--repo-root", str(repo), "--json"],
        ["certify", "--all", "--incremental-model", "qwen4-35b-a3b", "--repo-root", str(repo), "--json"],
    ):
        b = io.StringIO()
        with contextlib.redirect_stdout(b):
            code = cli.main(argv)
        assert code == 0, b.getvalue()
        assert json.loads(b.getvalue())["passed"] is True

    # 4. Existing real repository profile passes `m2m certify --profile`
    real_root = _real_repo_root()
    real_prof = next(iter(sorted(real_root.glob("models/llm/qwen4-35b-a3b/profiles/*.yaml"))))
    b_real = io.StringIO()
    with contextlib.redirect_stdout(b_real):
        rc_real = cli.main(["certify", "--profile", str(real_prof), "--repo-root", str(real_root), "--json"])
    assert rc_real == 0
    assert json.loads(b_real.getvalue())["passed"] is True
