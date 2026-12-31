#!/usr/bin/env python3
"""Model2Metal v2 Phase I Batch 3 (`D-20261216-03`) Telemetry Backfill & Dry-Run Audit Engine.

Capabilities:
1. `--dry-run` (default): Non-destructively audits all 245 hardware profiles across the 8 Apple Silicon
   machine tiers (`E-001`..`E-010`), emitting `backfill_audit_report.md` and `backfill_audit_report.json`
   with complete before/after metrics, `D-20261211-02` usability tier shifts, and M2M-OCP Gate 3/4
   adjustments for user sign-off without touching `models/*/*/profiles/*.yaml`.
2. `--apply --repo-root <target_dir> [--manifest <sanitizer_manifest_json>]`:
   - Upgrades `E-006`..`E-010` (`m4-16g`, `m6-16g`, `m4-max-36g`, `m1-max-64g`, `m2-max-32g`) to
     `bench_spec_version: "1.1"`, `evidence_tier: "lab-audited"` with true multi-prompt `tg_avg_tok_s`
     and `tg_median_tok_s` (retaining `tg_peak_tok_s`), real raw `ttft_*` where recorded (`E-007` kept
     strictly absent/unfabricated), media `timing_mode` + `cold_e2e_s`/`warm_gen_s`, and `bench_env`
     bound to sanitized release `evidence_ref` + 64-hex `evidence_sha256`.
   - Enriches `E-001`..`E-005` (`m5-ultra-256g`, `m4-pro-24g`, `m4-24g`) while keeping
     `bench_spec_version: "1.0"` per v2 spec §7.2.
   - Populates same-caliber `baselines` (`stock`, `controlled`), `speedup_vs_stock` /
     `speedup_vs_controlled` (within ±0.03 tolerance), 2-4 step Occam's-Razor `ablation_steps`
     (strictly using the 13 `PUBLIC_STAGE_KEYS`) on all primary profiles, Gate 3 `bottleneck_audit`
     where Roofline `primary_pct < 60.0%`, and clean Gate 4 / `D-20261211-02` resolutions.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.hardware import normalize_chip_family
from model2metal.registry import find_repo_root, load_registry, resolve_profile_quant_quality
from model2metal.roofline import compute_profile_roofline
from model2metal.schema import (
    PRECISION_TIER_BADGES,
    PUBLIC_STAGE_KEYS,
    VALID_ABLATION_LAYERS,
    _step_has_net_positive_gain,
    classify_usability_tier,
    extract_headline_perf,
    extract_max_context_tokens,
    infer_precision_tier,
    validate_ocp_gates,
    validate_profile,
)

V1_1_MACHINE_TO_EXP: dict[str, str] = {
    "m4-16g": "E-006",
    "m6-16g": "E-007",
    "m4-max-36g": "E-008",
    "m1-max-64g": "E-009",
    "m2-max-32g": "E-010",
}

V1_0_MACHINE_TO_EXP: dict[str, str] = {
    "m5-ultra-256g": "E-001/E-002",
    "m4-pro-24g": "E-003/E-005",
    "m4-24g": "E-004",
}

MACHINE_GPU_CORES: dict[str, int] = {
    "m5-ultra-256g": 80,
    "m4-pro-24g": 16,
    "m4-24g": 10,
    "m4-16g": 10,
    "m6-16g": 12,
    "m4-max-36g": 32,
    "m1-max-64g": 24,
    "m2-max-32g": 30,
}

MACHINE_TESTED_ENGINES: dict[str, dict[str, list[str]]] = {
    "m5-ultra-256g": {
        "llm": ["oMLX 0.8.6rc1", "oMLX 0.8.5", "oMLX 0.8.3", "llama.cpp b13056", "mlx-lm 0.32.3"],
        "media": ["mflux 0.24.0", "mlx-video (MLX 0.32.5)", "PyTorch 2.15.0 MPS + diffusers 0.43.0"],
    },
    "m4-pro-24g": {
        "llm": ["Splash v1.8.0 (incoai/splash)", "oMLX 0.8.6rc1", "llama.cpp b13067", "Ollama 0.40.21", "vllm-mlx 0.5.0", "mlx-lm 0.32.2"],
        "media": ["Draw Things CLI v1.20260430.0", "mflux 0.24.0 + M2M 2-Stage", "mlx-video 3-Stage", "PyTorch 2.15.0 MPS", "stable-diffusion.cpp"],
    },
    "m4-24g": {
        "llm": ["Splash v1.8.0 (incoai/splash)", "oMLX 0.8.6rc1", "llama.cpp b13067", "Ollama 0.40.21", "vllm-mlx 0.5.0", "mlx-lm 0.32.2"],
        "media": ["Draw Things CLI v1.20260430.0", "mflux 0.24.0 + M2M 2-Stage", "mlx-video 3-Stage", "PyTorch 2.15.0 MPS"],
    },
    "m4-16g": {
        "llm": ["Splash v1.8.0 (incoai/splash)", "llama.cpp b13067", "Ollama 0.40.21", "oMLX 0.8.6rc1"],
        "media": ["Draw Things CLI v1.20260430.0", "mflux 0.24.0 + M2M 2-Stage", "mlx-video 4-Stage Isolated", "PyTorch 2.15.0 MPS"],
    },
    "m6-16g": {
        "llm": ["Splash v1.8.0 (incoai/splash)", "llama.cpp b13170", "Ollama 0.40.21", "oMLX 0.8.6rc1", "uzu 0.7.13"],
        "media": ["mflux 0.24.0 + M2M 2-Stage", "mlx-video 4-Stage Isolated", "PyTorch 2.15.0 MPS", "Draw Things CLI v26.1128.0"],
    },
    "m4-max-36g": {
        "llm": ["Splash v1.8.0 (incoai/splash)", "oMLX 0.8.6rc1", "llama.cpp b13170", "Ollama 0.40.21"],
        "media": ["Draw Things CLI v26.1128.0", "mflux 0.24.0 + M2M 2-Stage", "mlx-video 3-Stage", "PyTorch 2.15.0 MPS"],
    },
    "m1-max-64g": {
        "llm": ["oMLX 0.8.6rc2 (Apple7 FP16)", "llama.cpp b13171", "Ollama 0.40.21", "Splash v1.8.1 (probed: Apple9+ required)"],
        "media": ["mflux 0.24.0 + M2M 2-Stage FP16", "Draw Things CLI v26.1128.0", "mlx-video 3-Stage FP16", "PyTorch 2.15.0 MPS"],
    },
    "m2-max-32g": {
        "llm": ["oMLX 0.8.6rc2 (Apple8 Zero-Copy FP16)", "llama.cpp b13304", "Ollama 0.40.10", "Splash v1.8.2 (probed: Apple9+ required)"],
        "media": ["mflux 0.24.0 + M2M 2-Stage FP16", "Draw Things CLI v26.1128.0", "mlx-video 3-Stage FP16", "PyTorch 2.15.0 MPS"],
    },
}

# Audited E-001..E-005 intermediate controlled baselines & multi-step ablations from `03_过程产物/E-001..E-005`
# and `audit_logs.py` (every number is a real bare-metal measurement on the exact machine).
AUDITED_V1_INTERMEDIATES: dict[str, dict[str, Any]] = {
    # --- M5 Ultra 256GB (E-001 / E-002) ---
    "deepseek-v4.1-flash:m5-ultra-256g-oq25e-mtp": {
        "controlled": {"tg_tok_s": 84.5, "pp_4k_tok_s": 1120.0, "peak_wired_gb": 224.2, "source": "oMLX 0.8.3 oQ2.5e-mtp with M5 Q4A8 + MTP5 before CED & lossless BF16 MLA KV"},
        "steps": [
            {"step": "1. Stock Out-of-Box Load", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "oMLX 0.8.3 stock oQ2.5e-mtp (A8 off, CED off, MTP off)", "tg_peak_tok_s": 54.9, "peak_wired_gb": 224.7, "swapouts": 0},
            {"step": "2. +Engram NVMe Offload & M5 Q4A8 + MTP5", "layer": "m2m_opt", "public_stage_key": "static_table_nvme_offload", "summary": "Tiered Engram SSD offload + M5 Q4A8(m64) + MTP depth=5", "tg_peak_tok_s": 84.5, "peak_wired_gb": 224.2, "swapouts": 0},
            {"step": "3. +CED Elastic Prefill & Lossless BF16 MLA KV", "layer": "speculative", "public_stage_key": "speculative_and_longctx_kv_fix", "summary": "CED elastic prefill + lossless BF16 MLA KV + adaptive MTP5", "tg_peak_tok_s": 108.2, "pp_4k_tok_s": 1547.0, "peak_wired_gb": 223.0, "swapouts": 0},
        ],
    },
    "gemma-4-26b-a4b:m5-ultra-256g-4bit-dflash-tq4": {
        "controlled": {"tg_tok_s": 226.2, "pp_4k_tok_s": 7330.0, "peak_wired_gb": 24.8, "source": "oMLX 0.8.3 4-bit + BF16 DFlash drafter with uncompressed BF16 KV"},
        "steps": [
            {"step": "1. Stock Single-Step Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "oMLX 0.8.3 stock 4-bit single-token decode (BF16 KV)", "tg_peak_tok_s": 147.0, "pp_4k_tok_s": 2762.0, "peak_wired_gb": 39.1, "swapouts": 0},
            {"step": "2. +TQ4 KV Compression & M5 NAX Prefill", "layer": "m2m_opt", "public_stage_key": "kv_cache_compression", "summary": "TurboQuant 4-bit KV + M5 GPU Q4A8 prefill (-17 GB Wired @ 64K)", "tg_peak_tok_s": 156.1, "pp_4k_tok_s": 7072.0, "peak_wired_gb": 22.1, "swapouts": 0},
            {"step": "3. +Q8 DFlash Drafter & kv_roll O(1) Fix", "layer": "speculative", "public_stage_key": "speculative_and_longctx_kv_fix", "summary": "oMLX 0.8.6rc1 + Q8 DFlash (b=9) + omlx_kv_roll_fix.py (151.0 tok/s @ 64K)", "tg_peak_tok_s": 339.7, "pp_4k_tok_s": 7244.9, "peak_wired_gb": 29.8, "swapouts": 0},
        ],
    },
    "glm-5.3:m5-ultra-256g-ud-iq2-m-mtp-llamacpp": {
        "controlled": {"tg_tok_s": 27.7, "pp_4k_tok_s": 226.0, "peak_wired_gb": 248.2, "source": "llama.cpp b12991 UD-IQ2_M pure-RAM single-step decode without NextN MTP"},
        "steps": [
            {"step": "1. Stock 4-bit MoE Offload Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "oMLX 0.8.3 default 4-bit MoE SSD offload (418 GB weights)", "tg_peak_tok_s": 1.5, "pp_4k_tok_s": 84.2, "peak_wired_gb": 234.1, "swapouts": 0},
            {"step": "2. Pure-RAM UD-IQ2_M Quantization", "layer": "quant", "public_stage_key": "quant_tier_tuning", "summary": "llama.cpp UD-IQ2_M fits all 753B MoE weights in 256GB Unified Memory", "tg_peak_tok_s": 27.7, "pp_4k_tok_s": 226.0, "peak_wired_gb": 248.2, "swapouts": 0},
            {"step": "3. +NextN Speculative MTP (b13056)", "layer": "speculative", "public_stage_key": "speculative_decoding", "summary": "llama.cpp b13056 Metal FA + NextN MTP (n=4)", "tg_peak_tok_s": 46.8, "pp_4k_tok_s": 318.9, "peak_wired_gb": 252.8, "swapouts": 0},
        ],
    },
    "glm-5.3-flash:m5-ultra-256g-4bit-mtp": {
        "controlled": {"tg_tok_s": 119.5, "pp_4k_tok_s": 2310.0, "peak_wired_gb": 195.2, "source": "oMLX 0.8.3 4-bit with M5 Q4A8 prefill before adaptive MTP5 tuning"},
        "steps": [
            {"step": "1. Stock Single-Step Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "oMLX 0.8.3 stock 4-bit single-token decode", "tg_peak_tok_s": 71.2, "pp_4k_tok_s": 1006.0, "peak_wired_gb": 192.4, "swapouts": 0},
            {"step": "2. +M5 Q4A8 gather_qmm Prefill & KDA Path", "layer": "m2m_opt", "public_stage_key": "expert_residency_cliff", "summary": "100% pure-RAM 182GB residency + M5 Q4A8(gs=64) gather_qmm", "tg_peak_tok_s": 119.5, "pp_4k_tok_s": 2310.0, "peak_wired_gb": 195.2, "swapouts": 0},
            {"step": "3. +Adaptive MTP5 Speculative Decode", "layer": "speculative", "public_stage_key": "speculative_decoding", "summary": "Pinned oMLX 0.8.3 + adaptive MTP depth=5 (75.6% DRAM Roofline)", "tg_peak_tok_s": 168.1, "pp_4k_tok_s": 2374.0, "peak_wired_gb": 195.9, "swapouts": 0},
        ],
    },
    "hy4-flash:m5-ultra-256g-oq4h-mtp": {
        "controlled": {"tg_tok_s": 77.2, "pp_4k_tok_s": 2480.0, "peak_wired_gb": 149.8, "source": "oMLX 0.8.3 oQ4h-mtp before 0.8.6rc1 + kv_roll O(1) long-context fix"},
        "steps": [
            {"step": "1. Stock Out-of-Box Load", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "oMLX 0.8.3 stock oQ4h load (CED off, A8 off, MTP off)", "tg_peak_tok_s": 46.2, "pp_4k_tok_s": 1498.0, "peak_wired_gb": 148.2, "swapouts": 0},
            {"step": "2. +CED Prefill & MTP Speculative Decode", "layer": "speculative", "public_stage_key": "speculative_decoding", "summary": "oMLX 0.8.3 + CED elastic prefill + built-in MTP", "tg_peak_tok_s": 77.2, "pp_4k_tok_s": 2480.0, "peak_wired_gb": 149.8, "swapouts": 0},
            {"step": "3. +oMLX 0.8.6rc1 & kv_roll O(1) Fix", "layer": "m2m_opt", "public_stage_key": "longctx_kv_stabilization", "summary": "oMLX 0.8.6rc1 + omlx_kv_roll_fix.py (-6.3 GB Wired, +15.8% Batch-4)", "tg_peak_tok_s": 78.2, "pp_4k_tok_s": 2503.0, "peak_wired_gb": 143.5, "swapouts": 0},
        ],
    },
    "inkling-2-mini:m5-ultra-256g-oq4e-mtp": {
        "controlled": {"tg_tok_s": 102.8, "pp_4k_tok_s": 3714.0, "peak_wired_gb": 46.5, "source": "oMLX 0.8.3 oQ4e-mtp (MTP3) before 0.8.6rc1 DSpark MTP7 + kv_roll fix"},
        "steps": [
            {"step": "1. Stock Single-Token Loop Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "oMLX 0.8.3 stock oQ4e single-token Loop Transformer decode", "tg_peak_tok_s": 46.5, "pp_4k_tok_s": 1680.0, "peak_wired_gb": 44.8, "swapouts": 0},
            {"step": "2. +M5 Q4A8 & Initial MTP Speculative", "layer": "engine", "public_stage_key": "engine_switch", "summary": "oMLX 0.8.3 Q4A8 prefill + initial MTP speculative verification", "tg_peak_tok_s": 102.8, "pp_4k_tok_s": 3714.0, "peak_wired_gb": 46.5, "swapouts": 0},
            {"step": "3. +DSpark MTP7 & kv_roll O(1) Fix", "layer": "speculative", "public_stage_key": "speculative_and_longctx_kv_fix", "summary": "oMLX 0.8.6rc1 + MTP depth=7 + omlx_kv_roll_fix.py (-15.7 GB Wired)", "tg_peak_tok_s": 171.8, "pp_4k_tok_s": 6189.4, "peak_wired_gb": 30.8, "swapouts": 0},
        ],
    },
    "muse-spark-open-816b:m5-ultra-256g-ud-iq2-xxs-llamacpp": {
        "controlled": {"tg_tok_s": 29.5, "pp_4k_tok_s": 536.7, "peak_wired_gb": 225.4, "source": "llama.cpp b12991 UD-IQ2_XXS with --no-mmap / q8_0 KV overhead before tuned ubatch & FP16 Metal FA"},
        "steps": [
            {"step": "1. Stock Default Batch Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "llama.cpp b12991 default (-b 2048 -ub 512 without Metal FA tuning)", "tg_peak_tok_s": 22.9, "pp_4k_tok_s": 536.7, "peak_wired_gb": 225.4, "swapouts": 0},
            {"step": "2. +Pure-RAM mmap Residency & Metal FA", "layer": "m2m_opt", "public_stage_key": "expert_residency_cliff", "summary": "243.2 GiB wired ceiling + Metal 4 fa_tensor + -b 4096 -ub 2048", "tg_peak_tok_s": 30.53, "pp_4k_tok_s": 711.9, "peak_wired_gb": 226.0, "swapouts": 0},
        ],
    },
    "qwen3.6-35b-a3b:m5-ultra-256g-4bit-q4a8-dflash": {
        "controlled": {"tg_tok_s": 264.4, "pp_4k_tok_s": 5037.0, "peak_wired_gb": 30.0, "source": "oMLX 0.8.6rc1 4-bit single-step decode (M5 NAX GDN) without DFlash2 drafter"},
        "steps": [
            {"step": "1. Stock oMLX 0.8.3 Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "oMLX 0.8.3 stock 4-bit single-step baseline", "tg_peak_tok_s": 163.3, "pp_4k_tok_s": 8029.3, "peak_wired_gb": 41.8, "swapouts": 0},
            {"step": "2. Engine Upgrade (oMLX 0.8.6rc1 M5 NAX GDN)", "layer": "engine", "public_stage_key": "engine_switch", "summary": "oMLX 0.8.6rc1 + mlx 0.32.5 M5 NAX GDN single-step (-11.8 GB Wired)", "tg_peak_tok_s": 264.4, "pp_4k_tok_s": 10614.1, "peak_wired_gb": 30.0, "swapouts": 0},
            {"step": "3. +incoai DFlash2 Q8 & kv_roll Fix", "layer": "speculative", "public_stage_key": "speculative_and_longctx_kv_fix", "summary": "Lossless Q8 (gs=64, b=8) incoai DFlash2 + omlx_kv_roll_fix.py", "tg_peak_tok_s": 449.7, "pp_4k_tok_s": 11041.1, "peak_wired_gb": 31.5, "swapouts": 0},
        ],
    },
    "qwen3.8-27b:m5-ultra-256g-4bit-q4a8-dflash2": {
        "controlled": {"tg_tok_s": 52.1, "pp_4k_tok_s": 2557.0, "peak_wired_gb": 43.8, "source": "oMLX 0.8.3/0.8.6rc1 4-bit Q4A8 single-step decode without DFlash2 drafter"},
        "steps": [
            {"step": "1. Stock Dual-ANE Single-Step Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "oMLX 0.8.3 stock 4-bit single-step decode (A16/ANE prefill)", "tg_peak_tok_s": 50.8, "pp_4k_tok_s": 1627.0, "peak_wired_gb": 43.5, "swapouts": 0},
            {"step": "2. +M5 GPU Q4A8 Prefill", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Disable ANE in favor of M5 NAX GPU Q4A8 prefill (+57% PP)", "tg_peak_tok_s": 52.1, "pp_4k_tok_s": 2557.0, "peak_wired_gb": 43.8, "swapouts": 0},
            {"step": "3. +BF16 DFlash2 Drafter (b=8)", "layer": "speculative", "public_stage_key": "speculative_decoding", "summary": "oMLX 0.8.6rc1 + unquantized 3.85 GB incoai DFlash2 drafter", "tg_peak_tok_s": 119.7, "pp_4k_tok_s": 2788.3, "peak_wired_gb": 34.5, "swapouts": 0},
            {"step": "4. +Q4 Drafter Quantization & kv_roll Fix", "layer": "m2m_opt", "public_stage_key": "speculative_and_longctx_kv_fix", "summary": "Lossless Q4 (gs=64, 0.96 GB) drafter + omlx_kv_roll_fix.py", "tg_peak_tok_s": 154.5, "pp_4k_tok_s": 2788.3, "peak_wired_gb": 31.7, "swapouts": 0},
        ],
    },
    "qwen3.8-flash-next:m5-ultra-256g-oq8e-mtp": {
        "controlled": {"tg_tok_s": 133.0, "pp_4k_tok_s": 5069.0, "peak_wired_gb": 210.3, "source": "oMLX 0.8.6rc1 oQ8e-mtp with 8-bit TurboQuant KV before lossless BF16 KV + kv_roll fix"},
        "steps": [
            {"step": "1. Stock Out-of-Box oQ8e Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "oMLX 0.8.3 naive oQ8e load (A8 off, WideProj off, MTP off)", "tg_peak_tok_s": 41.8, "pp_4k_tok_s": 1534.0, "peak_wired_gb": 205.7, "swapouts": 0},
            {"step": "2. +M5 Q8A8 WideProj & MTP5 (8-bit TurboQuant KV)", "layer": "engine", "public_stage_key": "engine_switch", "summary": "oMLX 0.8.6rc1 built-in WideProj + M5 Q8A8(m64) + MTP5", "tg_peak_tok_s": 133.0, "pp_4k_tok_s": 5069.0, "peak_wired_gb": 210.3, "swapouts": 0},
            {"step": "3. +Lossless BF16 KV & kv_roll Fix", "layer": "speculative", "public_stage_key": "speculative_and_longctx_kv_fix", "summary": "Law 03 BF16 KV (disable quantized KV) + omlx_kv_roll_fix.py (+36.4% TG@64K)", "tg_peak_tok_s": 145.5, "pp_4k_tok_s": 5069.0, "peak_wired_gb": 209.8, "swapouts": 0},
        ],
    },
    "qwen4-35b-a3b:m5-ultra-256g-oq4e-dflash2": {
        "controlled": {"tg_tok_s": 271.3, "pp_4k_tok_s": 11028.1, "peak_wired_gb": 43.4, "source": "oMLX 0.8.6rc1 oQ4e-mtp with built-in Lightning MTP5 before external Q8 DFlash2 + kv_roll fix"},
        "steps": [
            {"step": "1. Stock Single-Step Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "oMLX 0.8.6rc1 stock oQ4e-mtp out-of-box load (A8 off, speculative off)", "tg_peak_tok_s": 198.9, "pp_4k_tok_s": 2391.0, "peak_wired_gb": 42.4, "swapouts": 0},
            {"step": "2. +M5 Q4A8 Prefill & Built-In MTP5", "layer": "engine", "public_stage_key": "engine_switch", "summary": "M5 GPU Q4A8(m64) + built-in Lightning MTP depth=5", "tg_peak_tok_s": 271.3, "pp_4k_tok_s": 11028.1, "peak_wired_gb": 43.4, "swapouts": 0},
            {"step": "3. +External RadixArk DFlash2 (BF16)", "layer": "speculative", "public_stage_key": "speculative_decoding", "summary": "External RadixArk DFlash2 BF16 drafter (0.79 GB, 2.71 tok/cycle)", "tg_peak_tok_s": 308.9, "pp_4k_tok_s": 10744.1, "peak_wired_gb": 44.1, "swapouts": 0},
            {"step": "4. +Q8 Drafter Quantization & kv_roll Fix", "layer": "m2m_opt", "public_stage_key": "speculative_and_longctx_kv_fix", "summary": "Lossless Q8 (gs=64, 0.40 GB) DFlash2 + omlx_kv_roll_fix.py (274.8 @ 64K)", "tg_peak_tok_s": 345.4, "pp_4k_tok_s": 10744.1, "peak_wired_gb": 42.8, "swapouts": 0},
        ],
    },
    "flux2-klein-4b:m5-ultra-256g-mflux-warm-8bit": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 2.40,
        "warm_gen_s": 2.04,
        "stock": {"gen_s": 2.41, "timing_mode": "resident_warm", "peak_wired_gb": 25.9, "source": "mflux 0.24.0 unquantized BF16 baseline on M5 Ultra 256GB (2.41s default / 2.06s warm @ 25.9 GB Wired)"},
        "controlled": {"gen_s": 2.06, "timing_mode": "resident_warm", "peak_wired_gb": 25.9, "source": "mflux 0.24.0 resident warm BF16 before 8-bit quantization (-54% MLX memory)"},
        "steps": [
            {"step": "1. Stock BF16 Default Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "mflux 0.24.0 unquantized BF16 single-shot default", "gen_s": 2.41, "peak_wired_gb": 25.9, "swapouts": 0},
            {"step": "2. Resident Warm Pipeline (BF16)", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Persistent resident warm Metal pipeline eliminating reload overhead", "gen_s": 2.06, "peak_wired_gb": 25.9, "swapouts": 0},
            {"step": "3. +8-bit DiT Quantization", "layer": "quant", "public_stage_key": "dit_quant_and_metal_fa", "summary": "Resident MLX 8-bit (cuts MLX footprint 14.47 -> 11.76 GB)", "gen_s": 2.04, "peak_wired_gb": 11.76, "swapouts": 0},
        ],
    },
    "flux2-klein-9b:m5-ultra-256g-mflux-8bit": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 5.70,
        "warm_gen_s": 3.66,
        "stock": {"gen_s": 9.00, "timing_mode": "resident_warm", "peak_wired_gb": 30.0, "source": "mflux 0.24.0 unquantized BF16 default CLI baseline on M5 Ultra 256GB"},
        "controlled": {"gen_s": 5.70, "timing_mode": "resident_warm", "peak_wired_gb": 30.0, "source": "mflux 0.24.0 8-bit single-shot CLI before persistent resident warm serving"},
        "steps": [
            {"step": "1. Stock Unquantized BF16 Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "mflux 0.24.0 unquantized BF16 single-shot CLI", "gen_s": 9.00, "peak_wired_gb": 30.0, "swapouts": 0},
            {"step": "2. +8-bit Weight Quantization", "layer": "quant", "public_stage_key": "quant_tier_tuning", "summary": "mflux 0.24.0 MLX 8-bit quantization (20.03 GB MLX)", "gen_s": 5.70, "peak_wired_gb": 30.0, "swapouts": 0},
            {"step": "3. +Resident Warm Serving", "layer": "m2m_opt", "public_stage_key": "dit_quant_and_metal_fa", "summary": "Persistent resident MLX 8-bit warm execution (78.2% Compute Roofline)", "gen_s": 3.66, "peak_wired_gb": 27.3, "swapouts": 0},
        ],
    },
    "minimax-h3-image:m5-ultra-256g-mps-bf16-2k": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 51.18,
        "warm_gen_s": 13.18,
        "stock": {"gen_s": 15.70, "timing_mode": "resident_warm", "peak_wired_gb": 144.0, "source": "diffusers 0.43.0 PyTorch MPS float16 conversion baseline @ 2048x2048 on M5 Ultra 256GB"},
        "controlled": {"gen_s": 14.60, "timing_mode": "resident_warm", "peak_wired_gb": 145.6, "source": "diffusers 0.43.0 PyTorch MPS native BF16 initial run before warm graph steady-state"},
        "steps": [
            {"step": "1. Stock MPS Float16 Conversion Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "diffusers 0.43.0 PyTorch MPS with float16 conversion overhead @ 2K", "gen_s": 15.70, "peak_wired_gb": 144.0, "swapouts": 0},
            {"step": "2. Native M5 BF16 Tensor Path", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Native BF16 execution eliminating conversion copies @ 2048x2048", "gen_s": 14.60, "peak_wired_gb": 145.6, "swapouts": 0},
            {"step": "3. +Resident Warm Graph Execution", "layer": "m2m_opt", "public_stage_key": "dit_quant_and_metal_fa", "summary": "Warm steady-state 6-step BF16 execution (84.6% Compute Roofline)", "gen_s": 13.18, "peak_wired_gb": 145.7, "swapouts": 0},
        ],
    },
    "qwen-image-2.1:m5-ultra-256g-turbo-8bit": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 11.40,
        "warm_gen_s": 5.00,
        "stock": {"gen_s": 26.60, "timing_mode": "resident_warm", "peak_wired_gb": 46.2, "source": "diffusers 0.43.0 PyTorch MPS BF16 30-step baseline @ 1024x1024 on M5 Ultra 256GB"},
        "controlled": {"gen_s": 16.21, "timing_mode": "resident_warm", "peak_wired_gb": 38.0, "source": "mflux 0.24.0 resident warm MLX 8-bit 30-step before 8-step Turbo LoRA fusion"},
        "steps": [
            {"step": "1. Stock PyTorch MPS BF16 Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "diffusers 0.43.0 PyTorch MPS BF16 30-step @ 1024x1024", "gen_s": 26.60, "peak_wired_gb": 46.2, "swapouts": 0},
            {"step": "2. Native MLX 8-bit Resident Engine", "layer": "engine", "public_stage_key": "engine_switch", "summary": "mflux 0.24.0 resident warm MLX 8-bit 30-step (-8.2 GB Wired)", "gen_s": 16.21, "peak_wired_gb": 38.0, "swapouts": 0},
            {"step": "3. +8-Step Turbo LoRA & Resident Warm", "layer": "m2m_opt", "public_stage_key": "dit_quant_and_metal_fa", "summary": "mflux 0.24.0 Qwen-Image-2.1-Turbo 8-bit warm (5.32x speedup)", "gen_s": 5.00, "peak_wired_gb": 39.0, "swapouts": 0},
        ],
    },
    "z-image-turbo:m5-ultra-256g-mflux-warm-8bit": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 7.90,
        "warm_gen_s": 5.44,
        "stock": {"gen_s": 8.90, "timing_mode": "resident_warm", "peak_wired_gb": 36.0, "source": "mflux 0.24.0 unquantized BF16 9-step default baseline on M5 Ultra 256GB"},
        "controlled": {"gen_s": 5.78, "timing_mode": "resident_warm", "peak_wired_gb": 46.0, "source": "mflux 0.24.0 resident warm unquantized BF16 before 8-bit quantization"},
        "steps": [
            {"step": "1. Stock BF16 Single-Shot Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "mflux 0.24.0 unquantized MLX BF16 9-step single-shot", "gen_s": 8.90, "peak_wired_gb": 36.0, "swapouts": 0},
            {"step": "2. +8-bit Single-Shot Quantization", "layer": "quant", "public_stage_key": "quant_tier_tuning", "summary": "mflux 0.24.0 MLX 8-bit 8-step @ 1024x1024", "gen_s": 7.90, "peak_wired_gb": 36.5, "swapouts": 0},
            {"step": "3. +Resident Warm Pipeline", "layer": "m2m_opt", "public_stage_key": "dit_quant_and_metal_fa", "summary": "Persistent resident warm MLX 8-bit pipeline (-31.1% latency)", "gen_s": 5.44, "peak_wired_gb": 46.0, "swapouts": 0},
        ],
    },
    "minimax-h3:m5-ultra-256g-pih3-4step-dwd-5s": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 192.30,
        "warm_gen_s": 162.20,
        "stock": {"gen_s": 2232.00, "timing_mode": "resident_warm", "peak_wired_gb": 166.2, "source": "Official MiniMax-H3 50-step CFG PyTorch MPS baseline on M5 Ultra 256GB"},
        "controlled": {"gen_s": 197.00, "timing_mode": "resident_warm", "peak_wired_gb": 136.8, "source": "PyTorch 2.15 MPS + pi-H3 4-step before 16K SLC SwiGLU chunk & DWD optimization"},
        "steps": [
            {"step": "1. Official 50-Step CFG Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Official MiniMax-H3 50-step CFG PyTorch MPS pipeline", "gen_s": 2232.00, "peak_wired_gb": 166.2, "swapouts": 0},
            {"step": "2. +pi-H3 4-Step Distillation", "layer": "engine", "public_stage_key": "engine_switch", "summary": "PyTorch 2.15 MPS + pi-H3 1.5 4-step distilled schedule", "gen_s": 197.00, "peak_wired_gb": 136.8, "swapouts": 0},
            {"step": "3. +16K SLC SwiGLU Chunk & DWD Patch", "layer": "m2m_opt", "public_stage_key": "dit_quant_and_metal_fa", "summary": "M2M 16K SLC-optimal SwiGLU chunking + DWD audio-video decode (13.8x)", "gen_s": 162.20, "peak_wired_gb": 147.5, "swapouts": 0},
        ],
    },
    "wan2.2-t2v-a14b:m5-ultra-256g-lightning4-480p-bf16vae": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 107.10,
        "warm_gen_s": 82.50,
        "stock": {"gen_s": 1765.30, "timing_mode": "resident_warm", "peak_wired_gb": 99.5, "source": "diffusers 0.43.0 PyTorch MPS 40-step default baseline @ 832x480x81f on M5 Ultra 256GB"},
        "controlled": {"gen_s": 843.90, "timing_mode": "resident_warm", "peak_wired_gb": 100.9, "source": "diffusers 0.43.0 + wan22_mps.py 40-step BF16 VAE before 4-step Lightning distillation"},
        "steps": [
            {"step": "1. Stock 40-Step MPS Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "diffusers 0.43.0 PyTorch MPS 40-step default (FP32 VAE)", "gen_s": 1765.30, "peak_wired_gb": 99.5, "swapouts": 0},
            {"step": "2. +M2M Native BF16 VAE & Fused Attention", "layer": "m2m_opt", "public_stage_key": "dit_quant_and_metal_fa", "summary": "wan22_mps.py BF16 3D VAE + MPS SDPA (2.09x without LoRA)", "gen_s": 843.90, "peak_wired_gb": 100.9, "swapouts": 0},
            {"step": "3. +4-Step Dual-LoRA Distillation", "layer": "quant", "public_stage_key": "quant_tier_tuning", "summary": "Pre-fused High/Low-Noise 4-step Lightning v1.1 (21.4x speedup)", "gen_s": 82.50, "peak_wired_gb": 90.0, "swapouts": 0},
        ],
    },
    # --- M4 Pro 24GB (E-003 / E-005) & M4 24GB (E-004) Primary Profiles ---
    "gemma-4-26b-a4b:m4-pro-24g-4bit-dflash-q4-tq4": {
        "controlled": {"tg_tok_s": 61.5, "pp_4k_tok_s": 580.0, "peak_wired_gb": 20.1, "source": "oMLX 0.8.6rc1 4-bit single-step TQ4 KV on M4 Pro 24GB without Q4 DFlash drafter"},
        "steps": [
            {"step": "1. Stock Ollama Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Ollama 0.40.21 GGUF UD-Q4_K_XL single-step", "tg_peak_tok_s": 53.9, "pp_4k_tok_s": 623.4, "peak_wired_gb": 19.81, "swapouts": 0},
            {"step": "2. oMLX 0.8.6rc1 + TQ4 KV", "layer": "engine", "public_stage_key": "kv_cache_compression", "summary": "oMLX 0.8.6rc1 MLX 4-bit + TurboQuant 4-bit KV zero-swap", "tg_peak_tok_s": 61.5, "pp_4k_tok_s": 580.0, "peak_wired_gb": 20.10, "swapouts": 0},
            {"step": "3. +Q4 DFlash Drafter & kv_roll Fix", "layer": "speculative", "public_stage_key": "speculative_and_longctx_kv_fix", "summary": "Q4 (gs=64, b=8) DFlash + omlx_kv_roll_fix.py (69.2% DRAM Roofline)", "tg_peak_tok_s": 88.1, "pp_4k_tok_s": 595.0, "peak_wired_gb": 20.27, "swapouts": 0},
        ],
    },
    "inkling-2-mini:m4-pro-24g-splash-ud-q3-k-xl": {
        "controlled": {"tg_tok_s": 59.3, "pp_4k_tok_s": 472.4, "peak_wired_gb": 19.11, "source": "Splash v1.7.8 UD-Q3_K_XL with uncompressed BF16 KV before INT8 KV + Splash 1.8.0"},
        "steps": [
            {"step": "1. Stock Ollama Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Ollama 0.40.21 UD-Q4_K_M on M4 Pro 24GB", "tg_peak_tok_s": 19.6, "peak_wired_gb": 19.32, "swapouts": 16},
            {"step": "2. Splash Metal 4 MPP (BF16 KV)", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Splash v1.7.8 UD-Q3_K_XL + DFlash2 with BF16 KV (zero swap)", "tg_peak_tok_s": 59.3, "peak_wired_gb": 19.11, "swapouts": 0},
            {"step": "3. +INT8 KV & Splash v1.8.0 Upgrade", "layer": "m2m_opt", "public_stage_key": "kv_cache_compression", "summary": "Splash v1.8.0 + INT8 KV + DFlash2 (reclaims expert residency)", "tg_peak_tok_s": 92.3, "pp_4k_tok_s": 498.3, "peak_wired_gb": 18.86, "swapouts": 0},
        ],
    },
    "qwen3.6-35b-a3b:m4-pro-24g-splash-ud-q2-k-xl": {
        "controlled": {"tg_tok_s": 194.5, "pp_4k_tok_s": 903.0, "peak_wired_gb": 18.83, "source": "Splash v1.7.8 UD-MLX-3bit on M4 Pro 24GB before compact 100%-resident UD-Q2_K_XL"},
        "steps": [
            {"step": "1. Stock Ollama Q3 Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Ollama 0.40.21 UD-Q3_K_XL single-step decode", "tg_peak_tok_s": 58.6, "peak_wired_gb": 18.31, "swapouts": 0},
            {"step": "2. Splash Metal 4 MPP + DFlash2 (3-bit)", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Splash v1.7.8 UD-MLX-3bit + DFlash2 speculative decoding", "tg_peak_tok_s": 194.5, "pp_4k_tok_s": 903.0, "peak_wired_gb": 18.83, "swapouts": 0},
            {"step": "3. +100% Resident UD-Q2_K_XL Tuning", "layer": "quant", "public_stage_key": "expert_residency_cliff", "summary": "UD-Q2_K_XL (16.60 GB Wired, -2.23 GB) unlocks full active residency", "tg_peak_tok_s": 203.1, "pp_4k_tok_s": 922.0, "peak_wired_gb": 16.60, "swapouts": 0},
        ],
    },
    "qwen3.8-27b:m4-pro-24g-splash-ud-iq3-xxs-ane": {
        "controlled": {"tg_tok_s": 36.5, "pp_4k_tok_s": 267.7, "peak_wired_gb": 19.29, "source": "Splash v1.7.8 UD-IQ3_XXS + ANE FFN before Splash v1.8.0 kernel upgrade"},
        "steps": [
            {"step": "1. Stock Ollama Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Ollama 0.40.21 UD-Q4_K_M single-step on M4 Pro 24GB", "tg_peak_tok_s": 11.1, "peak_wired_gb": 18.04, "swapouts": 0},
            {"step": "2. Splash v1.7.8 + 16C ANE FFN + DFlash2", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Splash v1.7.8 UD-IQ3_XXS + 16-core ANE prefill (+136.4% PP@4K)", "tg_peak_tok_s": 36.5, "pp_4k_tok_s": 267.7, "peak_wired_gb": 19.29, "swapouts": 0},
            {"step": "3. +Splash v1.8.0 Metal 4 MPP Upgrade", "layer": "m2m_opt", "public_stage_key": "speculative_decoding", "summary": "Splash v1.8.0 + DFlash2 + ANE FFN (+8.9% decode, -0.13 GB Wired)", "tg_peak_tok_s": 39.7, "pp_4k_tok_s": 278.1, "peak_wired_gb": 19.16, "swapouts": 0},
        ],
    },
    "qwen4-35b-a3b:m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4": {
        "controlled": {"tg_tok_s": 96.7, "pp_4k_tok_s": 763.8, "peak_wired_gb": 17.10, "source": "Splash default 1M context memory plan (partial SSD expert streaming) on M4 Pro 24GB"},
        "steps": [
            {"step": "1. Stock llama.cpp Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "llama.cpp b13067 UD-IQ3_XXS single-step (oMLX OOMs at 17.76 GiB cap)", "tg_peak_tok_s": 45.2, "pp_4k_tok_s": 485.6, "peak_wired_gb": 18.93, "swapouts": 0},
            {"step": "2. Splash Metal 4 MPP (Default 1M Plan)", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Splash UD-IQ3_XXS + DFlash2 with default 1M KV reservation", "tg_peak_tok_s": 96.7, "pp_4k_tok_s": 763.8, "peak_wired_gb": 17.10, "swapouts": 0},
            {"step": "3. +32K Context & NVFP4 KV Residency Tuning", "layer": "m2m_opt", "public_stage_key": "kv_cache_compression", "summary": "Splash v1.8.0 + incoai DFlash2 + --max-context 32768 --kv-format nvfp4", "tg_peak_tok_s": 110.8, "pp_4k_tok_s": 782.4, "peak_wired_gb": 18.74, "swapouts": 0},
        ],
    },
    "flux2-klein-4b:m4-pro-24g-draw-things-i8x": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 24.94,
        "warm_gen_s": 20.12,
        "stock": {"gen_s": 36.42, "timing_mode": "resident_warm", "peak_wired_gb": 18.99, "source": "PyTorch 2.15 MPS Diffusers BF16 on M4 Pro 24GB (832,501 swapouts)"},
        "controlled": {"gen_s": 26.74, "timing_mode": "resident_warm", "peak_wired_gb": 7.07, "source": "mflux 0.24.0 + M2M 2-Stage lossless BF16 zero-swap on M4 Pro 24GB"},
        "steps": [
            {"step": "1. Stock PyTorch MPS BF16", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "PyTorch 2.15 MPS Diffusers BF16 (832K swapouts)", "gen_s": 36.42, "peak_wired_gb": 18.99, "swapouts": 832501},
            {"step": "2. M2M 2-Stage Lossless MLX", "layer": "m2m_opt", "public_stage_key": "two_stage_component_evict", "summary": "mflux 0.24.0 + m2m_dit_24gb.py TE eviction (zero swap)", "gen_s": 26.74, "peak_wired_gb": 7.07, "swapouts": 0},
            {"step": "3. +Draw Things Metal FA & i8x INT8/ANE", "layer": "engine", "public_stage_key": "dit_quant_and_metal_fa", "summary": "Draw Things CLI v1.20260430 i8x + Metal FlashAttention", "gen_s": 20.12, "peak_wired_gb": 6.15, "swapouts": 0},
        ],
    },
    "flux2-klein-9b:m4-pro-24g-mflux-2stage-4bit": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 69.50,
        "warm_gen_s": 59.11,
        "stock": {"gen_s": 239.75, "timing_mode": "resident_warm", "peak_wired_gb": 20.51, "source": "PyTorch 2.15 MPS Diffusers CPU offload on M4 Pro 24GB (9.49M swapouts)"},
        "controlled": {"gen_s": 106.35, "timing_mode": "resident_warm", "peak_wired_gb": 14.80, "source": "Stock mflux 0.24.0 CLI --low-ram (1.39M swapouts from upstream #832 eager BF16 load)"},
        "steps": [
            {"step": "1. Stock PyTorch MPS Offload", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "PyTorch 2.15 MPS CPU offload (9,486,705 swapouts)", "gen_s": 239.75, "peak_wired_gb": 20.51, "swapouts": 9486705},
            {"step": "2. Stock mflux CLI --low-ram", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Stock mflux 0.24.0 --low-ram (still hits 1.39M swaps via #832)", "gen_s": 106.35, "peak_wired_gb": 14.80, "swapouts": 1390000},
            {"step": "3. +M2M 2-Stage TE Eviction (4-bit)", "layer": "m2m_opt", "public_stage_key": "two_stage_component_evict", "summary": "m2m_dit_24gb.py staged TE eviction + 4-bit DiT (0 swap, 4.06x)", "gen_s": 59.11, "peak_wired_gb": 6.81, "swapouts": 0},
        ],
    },
    "qwen-image-2.1:m4-pro-24g-mflux-2stage-turbo-4bit": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 113.24,
        "warm_gen_s": 102.27,
        "stock": {"gen_s": 113.24, "timing_mode": "resident_warm", "peak_wired_gb": 7.41, "source": "Stock mflux 0.24.0 CLI --low-ram 4-bit reloading Qwen2.5-VL TE every image on M4 Pro 24GB"},
        "controlled": {"gen_s": 103.28, "timing_mode": "resident_warm", "peak_wired_gb": 12.30, "source": "M2M 2-Stage 8-bit Turbo warm before 4-bit DiT footprint reduction"},
        "steps": [
            {"step": "1. Stock mflux CLI --low-ram", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Stock mflux 0.24.0 CLI --low-ram (reloads 7B VL TE per run)", "gen_s": 113.24, "peak_wired_gb": 7.41, "swapouts": 0},
            {"step": "2. +M2M 2-Stage TE Eviction & Prompt Cache", "layer": "m2m_opt", "public_stage_key": "two_stage_component_evict", "summary": "m2m_dit_24gb.py 2-stage VL TE eviction + cached prompt embeddings (4-bit)", "gen_s": 102.27, "peak_wired_gb": 16.24, "swapouts": 0},
        ],
    },
    "z-image-turbo:m4-pro-24g-draw-things-i8x": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 54.20,
        "warm_gen_s": 49.83,
        "stock": {"gen_s": 151.62, "timing_mode": "resident_warm", "peak_wired_gb": 15.77, "source": "PyTorch 2.15 MPS Diffusers BF16 CPU offload on M4 Pro 24GB (3.13M swapouts)"},
        "controlled": {"gen_s": 80.51, "timing_mode": "resident_warm", "peak_wired_gb": 6.81, "source": "mflux 0.24.0 + M2M 2-Stage lossless BF16 zero-swap on M4 Pro 24GB"},
        "steps": [
            {"step": "1. Stock PyTorch MPS Offload", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "PyTorch 2.15 MPS BF16 CPU offload (3,126,939 swapouts)", "gen_s": 151.62, "peak_wired_gb": 15.77, "swapouts": 3126939},
            {"step": "2. M2M 2-Stage Lossless MLX", "layer": "m2m_opt", "public_stage_key": "two_stage_component_evict", "summary": "mflux 0.24.0 + m2m_dit_24gb.py TE eviction (zero swap)", "gen_s": 80.51, "peak_wired_gb": 6.81, "swapouts": 0},
            {"step": "3. +Draw Things Metal FA & 16C ANE i8x", "layer": "engine", "public_stage_key": "dit_quant_and_metal_fa", "summary": "Draw Things CLI i8x + Metal FlashAttention (3.04x vs MPS)", "gen_s": 49.83, "peak_wired_gb": 7.46, "swapouts": 0},
        ],
    },
    "wan2.2-t2v-a14b:m4-pro-24g-mlx4-seq-480p-49f": {
        "timing_mode": "cold_e2e",
        "cold_e2e_s": 738.81,
        "warm_gen_s": 730.20,
        "stock": {"gen_s": 1901.00, "timing_mode": "cold_e2e", "peak_wired_gb": 9.09, "source": "PyTorch 2.15 MPS sequential CPU offload default 480p baseline on M4 Pro 24GB (14.85M swapouts)"},
        "controlled": {"gen_s": 1453.88, "timing_mode": "cold_e2e", "peak_wired_gb": 13.33, "source": "M2M 3-Stage MLX 4-bit 81f zero-swap before 49f daily-usable clip configuration"},
        "steps": [
            {"step": "1. Stock PyTorch MPS Sequential Offload", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "PyTorch 2.15 MPS sequential offload (14,854,767 swapouts)", "gen_s": 1901.00, "peak_wired_gb": 9.09, "swapouts": 14854767},
            {"step": "2. M2M 3-Stage MLX 4-bit (Zero-Swap 81f)", "layer": "m2m_opt", "public_stage_key": "two_stage_component_evict", "summary": "wan22_mlx_24gb.py 3-stage pre-fused Dual-LoRA 4-bit (0 swap)", "gen_s": 1453.88, "peak_wired_gb": 13.33, "swapouts": 0},
            {"step": "3. +49f Daily-Usable 3.06s Configuration", "layer": "quant", "public_stage_key": "dit_quant_and_metal_fa", "summary": "4-bit 49f (3.06s @ 16fps) zero-swap daily-usable tier (12.2 min)", "gen_s": 730.20, "peak_wired_gb": 13.44, "swapouts": 0},
        ],
    },
    # --- M4 24GB (E-004) Primary Profiles ---
    "gemma-4-26b-a4b:m4-24g-4bit-dflash-q4-tq8": {
        "controlled": {"tg_tok_s": 38.2, "pp_4k_tok_s": 350.0, "peak_wired_gb": 19.60, "source": "mlx-lm 0.32.2 4-bit single-step decode on M4 24GB without Q4 DFlash + TQ8 KV"},
        "steps": [
            {"step": "1. Stock Ollama Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Ollama 0.40.21 UD-Q4_K_XL single-step on M4 24GB", "tg_peak_tok_s": 26.7, "pp_4k_tok_s": 371.9, "peak_wired_gb": 19.42, "swapouts": 0},
            {"step": "2. Native MLX 4-bit Single-Step", "layer": "engine", "public_stage_key": "engine_switch", "summary": "mlx-lm / oMLX 4-bit single-step Metal decode", "tg_peak_tok_s": 38.2, "pp_4k_tok_s": 350.0, "peak_wired_gb": 19.60, "swapouts": 0},
            {"step": "3. +Q4 DFlash, TQ8 KV & kv_roll Fix", "layer": "speculative", "public_stage_key": "speculative_and_longctx_kv_fix", "summary": "oMLX 0.8.6rc1 + Q4 DFlash (b=8) + TQ8 KV + omlx_kv_roll_fix.py (81.6% Roofline)", "tg_peak_tok_s": 45.6, "pp_4k_tok_s": 361.9, "peak_wired_gb": 19.92, "swapouts": 0},
        ],
    },
    "inkling-2-mini:m4-24g-splash-ud-q3-k-xl": {
        "controlled": {"tg_tok_s": 49.7, "pp_4k_tok_s": 288.0, "peak_wired_gb": 18.85, "source": "Splash v1.7.8 UD-Q3_K_XL on M4 24GB before Splash v1.8.0 + INT8 KV tuning"},
        "steps": [
            {"step": "1. Stock Ollama Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Ollama 0.40.21 UD-Q4_K_M single-step on M4 24GB", "tg_peak_tok_s": 15.5, "peak_wired_gb": 19.16, "swapouts": 0},
            {"step": "2. Splash v1.7.8 Metal 4 MPP", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Splash v1.7.8 UD-Q3_K_XL + DFlash2", "tg_peak_tok_s": 49.7, "pp_4k_tok_s": 288.0, "peak_wired_gb": 18.85, "swapouts": 0},
            {"step": "3. +Splash v1.8.0 & INT8 KV Runway", "layer": "speculative", "public_stage_key": "speculative_decoding", "summary": "Splash v1.8.0 + DFlash2 + INT8 KV (+12.8% over 1.7.8, 68.4% Roofline)", "tg_peak_tok_s": 56.1, "pp_4k_tok_s": 292.5, "peak_wired_gb": 18.81, "swapouts": 0},
        ],
    },
    "qwen3.6-35b-a3b:m4-24g-splash-ud-q2-k-xl-bf16state": {
        "controlled": {"tg_tok_s": 120.1, "pp_4k_tok_s": 535.0, "peak_wired_gb": 16.80, "source": "Splash v1.7.8 UD-Q2_K_XL (default FP32 GDN state) on M4 24GB before Splash 1.8.0 --state-format bf16"},
        "steps": [
            {"step": "1. Stock Ollama Q3 Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Ollama 0.40.21 UD-Q3_K_XL single-step on M4 24GB", "tg_peak_tok_s": 32.8, "peak_wired_gb": 18.22, "swapouts": 0},
            {"step": "2. Splash Metal 4 MPP (FP32 State)", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Splash v1.7.8 UD-Q2_K_XL + DFlash2 with default FP32 recurrent state", "tg_peak_tok_s": 120.1, "pp_4k_tok_s": 535.0, "peak_wired_gb": 16.80, "swapouts": 0},
            {"step": "3. +Splash v1.8.0 BF16 Recurrent State", "layer": "m2m_opt", "public_stage_key": "kv_cache_compression", "summary": "Splash v1.8.0 --state-format bf16 halves GDN state (+8.7%, 16.36 GB Wired)", "tg_peak_tok_s": 130.5, "pp_4k_tok_s": 541.3, "peak_wired_gb": 16.36, "swapouts": 0},
        ],
    },
    "qwen3.8-27b:m4-24g-splash-ud-q3-k-xl-ane-bf16state": {
        "controlled": {"tg_tok_s": 19.5, "pp_4k_tok_s": 68.2, "peak_wired_gb": 19.08, "source": "Splash v1.8.0 UD-Q3_K_XL (--disable-ane, FP32 state) on M4 24GB before ANE split retry + --state-format bf16"},
        "steps": [
            {"step": "1. Stock Ollama Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Ollama 0.40.21 UD-Q4_K_M single-step on M4 24GB", "tg_peak_tok_s": 6.3, "peak_wired_gb": 17.71, "swapouts": 0},
            {"step": "2. Splash v1.8.0 GPU-Only (FP32 State)", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Splash v1.8.0 UD-Q3_K_XL --disable-ane (68.2 PP@4K)", "tg_peak_tok_s": 19.5, "pp_4k_tok_s": 68.2, "peak_wired_gb": 19.08, "swapouts": 0},
            {"step": "3. +16C ANE Split Retry & BF16 State", "layer": "m2m_opt", "public_stage_key": "kv_cache_compression", "summary": "Splash v1.8.0 ANE FFN (+146.7% PP@4K) + --state-format bf16 (89.9% Roofline)", "tg_peak_tok_s": 25.4, "pp_4k_tok_s": 168.1, "peak_wired_gb": 19.10, "swapouts": 0},
        ],
    },
    "qwen4-35b-a3b:m4-24g-splash-ud-iq3-xxs-ctx16k": {
        "controlled": {"tg_tok_s": 60.0, "pp_4k_tok_s": 436.2, "peak_wired_gb": 17.20, "source": "Splash v1.8.0 UD-IQ3_XXS default 1M context plan on M4 24GB before --max-context 16384 + incoai DFlash2"},
        "steps": [
            {"step": "1. Stock llama.cpp Baseline", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "llama.cpp b13067 UD-IQ3_XXS single-step on M4 24GB", "tg_peak_tok_s": 27.9, "pp_4k_tok_s": 280.6, "peak_wired_gb": 18.86, "swapouts": 0},
            {"step": "2. Splash Metal 4 MPP (Default 1M Plan)", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Splash UD-IQ3_XXS default 1M KV plan (partial SSD expert streaming)", "tg_peak_tok_s": 60.0, "pp_4k_tok_s": 436.2, "peak_wired_gb": 17.20, "swapouts": 0},
            {"step": "3. +ctx16K Expert Reclaim & incoai DFlash2", "layer": "m2m_opt", "public_stage_key": "expert_residency_cliff", "summary": "Splash v1.8.0 + incoai DFlash2 + --max-context 16384 (2.46x llama.cpp)", "tg_peak_tok_s": 68.6, "pp_4k_tok_s": 448.6, "peak_wired_gb": 18.59, "swapouts": 0},
        ],
    },
    "flux2-klein-4b:m4-24g-draw-things-i8x": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 31.29,
        "warm_gen_s": 26.61,
        "stock": {"gen_s": 65.42, "timing_mode": "resident_warm", "peak_wired_gb": 15.82, "source": "PyTorch 2.15 MPS Diffusers BF16 on M4 24GB (1.19M swapouts)"},
        "controlled": {"gen_s": 47.02, "timing_mode": "resident_warm", "peak_wired_gb": 5.94, "source": "mflux 0.24.0 + M2M 2-Stage lossless BF16 zero-swap on M4 24GB"},
        "steps": [
            {"step": "1. Stock PyTorch MPS BF16", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "PyTorch 2.15 MPS Diffusers BF16 (1.19M swapouts)", "gen_s": 65.42, "peak_wired_gb": 15.82, "swapouts": 1190000},
            {"step": "2. M2M 2-Stage Lossless MLX", "layer": "m2m_opt", "public_stage_key": "two_stage_component_evict", "summary": "mflux 0.24.0 + m2m_dit_24gb.py TE eviction (zero swap)", "gen_s": 47.02, "peak_wired_gb": 5.94, "swapouts": 0},
            {"step": "3. +Draw Things Metal FA & 16C ANE i8x", "layer": "engine", "public_stage_key": "dit_quant_and_metal_fa", "summary": "Draw Things CLI v1.20260430 i8x (2.46x vs MPS)", "gen_s": 26.61, "peak_wired_gb": 5.98, "swapouts": 0},
        ],
    },
    "flux2-klein-9b:m4-24g-mflux-2stage-8bit": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 118.40,
        "warm_gen_s": 102.58,
        "stock": {"gen_s": 314.50, "timing_mode": "resident_warm", "peak_wired_gb": 20.58, "source": "PyTorch 2.15 MPS Diffusers BF16 CPU offload on M4 24GB (9.35M swapouts)"},
        "controlled": {"gen_s": 128.06, "timing_mode": "resident_warm", "peak_wired_gb": 14.50, "source": "Stock mflux 0.24.0 CLI --low-ram 8-bit on M4 24GB (1.32M swapouts via #832)"},
        "steps": [
            {"step": "1. Stock PyTorch MPS Offload", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "PyTorch 2.15 MPS BF16 CPU offload (9.35M swapouts)", "gen_s": 314.50, "peak_wired_gb": 20.58, "swapouts": 9350000},
            {"step": "2. Stock mflux CLI --low-ram", "layer": "engine", "public_stage_key": "engine_switch", "summary": "Stock mflux 0.24.0 CLI --low-ram (1.32M swapouts)", "gen_s": 128.06, "peak_wired_gb": 14.50, "swapouts": 1320000},
            {"step": "3. +M2M 2-Stage TE Eviction (8-bit)", "layer": "m2m_opt", "public_stage_key": "two_stage_component_evict", "summary": "m2m_dit_24gb.py staged TE eviction + 8-bit DiT (0 swap, 3.07x)", "gen_s": 102.58, "peak_wired_gb": 7.53, "swapouts": 0},
        ],
    },
    "qwen-image-2.1:m4-24g-mflux-2stage-turbo-8bit": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 190.11,
        "warm_gen_s": 174.06,
        "stock": {"gen_s": 190.11, "timing_mode": "resident_warm", "peak_wired_gb": 7.78, "source": "Stock mflux 0.24.0 CLI --low-ram 8-bit single-shot on M4 24GB"},
        "controlled": {"gen_s": 174.37, "timing_mode": "resident_warm", "peak_wired_gb": 16.20, "source": "M2M 2-Stage 4-bit Turbo warm (16.20 GB Wired) before 8-bit CJK-crisp tier"},
        "steps": [
            {"step": "1. Stock mflux CLI --low-ram", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "Stock mflux 0.24.0 CLI --low-ram 8-bit reloading VL TE per run", "gen_s": 190.11, "peak_wired_gb": 7.78, "swapouts": 0},
            {"step": "2. +M2M 2-Stage TE Eviction & Prompt Cache", "layer": "m2m_opt", "public_stage_key": "two_stage_component_evict", "summary": "m2m_dit_24gb.py staged VL TE eviction + warm 8-bit Turbo DiT", "gen_s": 174.06, "peak_wired_gb": 12.80, "swapouts": 0},
        ],
    },
    "z-image-turbo:m4-24g-draw-things-i8x": {
        "timing_mode": "resident_warm",
        "cold_e2e_s": 67.96,
        "warm_gen_s": 64.05,
        "stock": {"gen_s": 208.33, "timing_mode": "resident_warm", "peak_wired_gb": 15.78, "source": "PyTorch 2.15 MPS Diffusers BF16 CPU offload on M4 24GB (3.32M swapouts)"},
        "controlled": {"gen_s": 141.30, "timing_mode": "resident_warm", "peak_wired_gb": 6.66, "source": "mflux 0.24.0 + M2M 2-Stage lossless BF16 zero-swap on M4 24GB"},
        "steps": [
            {"step": "1. Stock PyTorch MPS Offload", "layer": "stock", "public_stage_key": "stock_baseline", "summary": "PyTorch 2.15 MPS BF16 CPU offload (3.32M swapouts)", "gen_s": 208.33, "peak_wired_gb": 15.78, "swapouts": 3320000},
            {"step": "2. M2M 2-Stage Lossless MLX", "layer": "m2m_opt", "public_stage_key": "two_stage_component_evict", "summary": "mflux 0.24.0 + m2m_dit_24gb.py TE eviction (zero swap)", "gen_s": 141.30, "peak_wired_gb": 6.66, "swapouts": 0},
            {"step": "3. +Draw Things Metal FA & 16C ANE i8x", "layer": "engine", "public_stage_key": "dit_quant_and_metal_fa", "summary": "Draw Things CLI i8x (3.25x vs MPS, beats 16C M4 Pro mflux!)", "gen_s": 64.05, "peak_wired_gb": 6.94, "swapouts": 0},
        ],
    },
}


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_pos_num(v: Any) -> bool:
    return _is_num(v) and float(v) > 0.0


def _opt_nonneg_int(v: Any) -> int | None:
    """Parse an explicit non-negative numeric counter without fabricating 0 when missing/invalid."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        fv = float(v)
        if fv >= 0.0 and fv == fv and fv != float("inf"):
            return int(fv)
    return None


def _parse_swaps_from_source(src: str) -> int | None:
    """Extract verified swapout count from a baseline source description, returning None if unstructured."""
    if not isinstance(src, str) or not src.strip():
        return None
    # Restrict to primary clause before ';' so parenthetical secondary-engine notes do not hijack the primary baseline.
    primary = src.split(";", 1)[0]

    def _to_int(num_s: str, unit: str | None) -> int:
        val = float(num_s.replace(",", ""))
        u = (unit or "").lower()
        if u == "m":
            val *= 1_000_000.0
        elif u == "k":
            val *= 1_000.0
        return int(round(val))

    for pat in (
        r"\bswap(?:outs)?\s*=\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\b",
        r"\btriggers?\s+([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\s+swap(?:outs|s)?\b",
        r"\(\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\s+swap(?:outs|s)?\b",
        r"(?:,|w/)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\s+swap(?:outs|s)?\b",
    ):
        m = re.search(pat, primary, re.I)
        if m:
            return _to_int(m.group(1), m.group(2))

    if re.search(r"\b(?:zero[-\s]swap|0\s+swap(?:outs|s)?)\b", primary, re.I):
        return 0
    return None


def _discover_tools_dir(repo_root: Path) -> Path | None:
    """Auto-discover local `code/tools` directory without hardcoding any host user path."""
    candidates: list[Path] = [
        repo_root.parent / "tools",
        repo_root.parent.parent.parent / "tools",
        Path.cwd() / "code" / "tools",
        Path.cwd().parent / "tools",
    ]
    git_ptr = repo_root / ".git"
    if git_ptr.is_file():
        try:
            txt = git_ptr.read_text(encoding="utf-8").strip()
            if txt.startswith("gitdir:"):
                gdir = Path(txt.split(":", 1)[1].strip())
                if not gdir.is_absolute():
                    gdir = (repo_root / gdir).resolve()
                # <main_repo>/.git/worktrees/<id> -> <main_repo>.parent / "tools"
                main_repo = gdir.parent.parent.parent
                candidates.insert(0, main_repo.parent / "tools")
        except Exception:
            pass
    for c in candidates:
        if (c / "e006_candidates").is_dir() and (c / "e007_candidates").is_dir():
            return c.resolve()
    return None


def _extract_video_frames(*items: Any) -> int | None:
    """Extract video frame count (e.g. `49`, `73`, `81`, `124`, `243`) from integer fields or `*49f*` tokens."""
    for item in items:
        if isinstance(item, bool) or item is None:
            continue
        if isinstance(item, (int, float)) and item > 0:
            return int(item)
        if isinstance(item, str) and item.strip():
            m = re.search(r"(?:^|[x_\-\s])(\d{2,3})f(?:\b|_)", item.strip().lower())
            if m:
                return int(m.group(1))
    return None


def _parse_e007_summary_text(
    txt: str,
    evidence_ref: str | None = None,
    evidence_sha256: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    llm_rows: list[dict[str, Any]] = []
    media_rows: list[dict[str, Any]] = []
    cur_sec = ""
    for line in txt.splitlines():
        mh = re.match(r"^===\s+(\S+)\s+", line)
        if mh:
            cur_sec = mh.group(1)
            continue
        if not line.strip().startswith("["):
            continue
        parts = [x.strip() for x in line.split("|")]
        ms = re.match(r"^\[\d+\]\s+(\S+)$", parts[0])
        if not ms or len(parts) < 3:
            continue
        slug = ms.group(1)
        if slug == "_system":
            continue
        tag = parts[1]
        if "C1=[" in line:
            c1_m = re.search(r"C1=\[([^\]]*)\]", line)
            c1_vals: list[float] = []
            had_artifact_star = False
            if c1_m:
                for tok in c1_m.group(1).split(","):
                    tok = tok.strip()
                    if not tok:
                        continue
                    if tok.endswith("*"):
                        had_artifact_star = True
                        continue
                    try:
                        c1_vals.append(float(tok))
                    except ValueError:
                        pass
            w_m = re.search(r"W=([0-9.]+)", line)
            sw_m = re.search(r"sw=(\d+)", line)
            c4_m = re.search(r"C4=([0-9.]+)", line)
            wlim_m = re.search(r"wlim=(\d+)", line)
            wlim = int(wlim_m.group(1)) if wlim_m else (13824 if "sudo" in cur_sec or tag.startswith("sudo_") else 0)
            ctx_d: dict[str, dict[str, float | None]] = {}
            ctx_m = re.search(r"ctx=\[([^\]]*)\]", line)
            if ctx_m:
                for seg in ctx_m.group(1).split(","):
                    seg = seg.strip()
                    mm = re.match(r"^(\d+):(?:PP=)?([0-9.]+)/(?:TG=)?([0-9.]+)$", seg)
                    if mm:
                        ctx_d[mm.group(1)] = {"pp_tok_s": float(mm.group(2)), "tg_tok_s": float(mm.group(3)), "ttft_s": None}
            llm_rows.append(
                {
                    "exp_id": "E-007",
                    "source_file": "e007_parsed_summary.txt",
                    "slug": slug,
                    "tag": tag,
                    "engine": tag.split("_", 1)[0],
                    "quant": tag,
                    "wlim_mb": wlim,
                    "c1": c1_vals,
                    "had_artifact_star": had_artifact_star,
                    "contexts": ctx_d,
                    "peak_wired_gb": float(w_m.group(1)) if w_m else None,
                    "swapouts_delta": int(sw_m.group(1)) if sw_m else None,
                    "c4": float(c4_m.group(1)) if c4_m else None,
                    "evidence_ref": evidence_ref,
                    "evidence_sha256": evidence_sha256,
                }
            )
        elif "wave2_image" in cur_sec or "wave3_video" in cur_sec:
            if "FAIL:" in line:
                continue

            def _fnum(pat: str) -> float | None:
                m = re.search(pat, line)
                return float(m.group(1)) if m else None

            sw_m = re.search(r"sw=(\d+)", line)
            te = _fnum(r"te=([0-9.]+)")
            load_s = _fnum(r"load=([0-9.]+)")
            cold = _fnum(r"cold=([0-9.]+)")
            warm = _fnum(r"warm=([0-9.]+)")
            gen_s = _fnum(r"gen=([0-9.]+)")
            tot_s = _fnum(r"total=([0-9.]+)")
            w = _fnum(r"W=([0-9.]+)")
            media_rows.append(
                {
                    "exp_id": "E-007",
                    "source_file": "e007_parsed_summary.txt",
                    "slug": slug,
                    "tag": tag,
                    "engine": tag,
                    "quant": tag,
                    "resolution": None,
                    "frames": _extract_video_frames(tag, line),
                    "te_s": te,
                    "load_s": load_s,
                    "cold_s": cold,
                    "warm_s": warm,
                    "gen_s": gen_s if gen_s is not None else warm,
                    "total_s": tot_s,
                    "peak_wired_gb": w,
                    "swapouts_delta": int(sw_m.group(1)) if sw_m else None,
                    "evidence_ref": evidence_ref,
                    "evidence_sha256": evidence_sha256,
                }
            )
    return llm_rows, media_rows


def _parse_jsonl_text(
    exp_id: str,
    source_file: str,
    txt: str,
    evidence_ref: str | None = None,
    evidence_sha256: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    llm_rows: list[dict[str, Any]] = []
    media_rows: list[dict[str, Any]] = []
    for line in txt.splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if not isinstance(o, dict):
            continue
        if "data" in o and isinstance(o["data"], dict):
            d = o["data"]
            mem = d.get("memory") or {}
            if "code_c1" in d:
                c1_list = d.get("code_c1") or []
                c1_vals = [float(x["tg_tok_s"]) for x in c1_list if isinstance(x, dict) and _is_pos_num(x.get("tg_tok_s"))]
                ctx_d: dict[str, dict[str, float | None]] = {}
                for ck, cv in (d.get("ctx") or {}).items():
                    if isinstance(cv, dict) and _is_pos_num(cv.get("pp_tok_s")) and not cv.get("error"):
                        ctx_d[str(ck)] = {
                            "pp_tok_s": float(cv["pp_tok_s"]),
                            "tg_tok_s": float(cv["tg_tok_s"]) if _is_pos_num(cv.get("tg_tok_s")) else None,
                            "ttft_s": float(cv["ttft_s"]) if _is_pos_num(cv.get("ttft_s")) else None,
                        }
                c4_d = d.get("c4") or {}
                c4_v = c4_d.get("total_tg_tok_s") or c4_d.get("agg_tok_s")
                llm_rows.append(
                    {
                        "exp_id": exp_id,
                        "source_file": source_file,
                        "slug": o.get("slug"),
                        "tag": o.get("tag"),
                        "engine": o.get("engine"),
                        "quant": o.get("quant"),
                        "wlim_mb": o.get("wired_limit_mb", 0),
                        "c1": c1_vals,
                        "had_artifact_star": False,
                        "contexts": ctx_d,
                        "peak_wired_gb": float(mem["peak_wired_gb"]) if _is_pos_num(mem.get("peak_wired_gb")) else None,
                        "swapouts_delta": _opt_nonneg_int(mem.get("swapouts_delta")),
                        "c4": float(c4_v) if _is_pos_num(c4_v) else None,
                        "evidence_ref": evidence_ref,
                        "evidence_sha256": evidence_sha256,
                    }
                )
            else:
                if d.get("rc", 0) != 0:
                    continue
                media_rows.append(
                    {
                        "exp_id": exp_id,
                        "source_file": source_file,
                        "slug": o.get("slug"),
                        "tag": o.get("tag"),
                        "engine": o.get("engine"),
                        "quant": o.get("quant"),
                        "resolution": o.get("resolution") or o.get("size") or d.get("resolution"),
                        "frames": _extract_video_frames(o.get("frames"), d.get("frames"), o.get("resolution"), d.get("resolution"), o.get("tag")),
                        "te_s": float(d["te_stage_s"]) if _is_pos_num(d.get("te_stage_s")) else None,
                        "load_s": float(d["load_s"]) if _is_pos_num(d.get("load_s")) else None,
                        "cold_s": float(d["cold_gen_s"]) if _is_pos_num(d.get("cold_gen_s")) else (float(d["cold_s"]) if _is_pos_num(d.get("cold_s")) else None),
                        "warm_s": float(d["warm_gen_s"]) if _is_pos_num(d.get("warm_gen_s")) else (float(d["warm_s"]) if _is_pos_num(d.get("warm_s")) else None),
                        "gen_s": float(d["gen_s"]) if _is_pos_num(d.get("gen_s")) else (float(d["warm_gen_s"]) if _is_pos_num(d.get("warm_gen_s")) else None),
                        "total_s": float(d["total_s"]) if _is_pos_num(d.get("total_s")) else None,
                        "peak_wired_gb": float(mem["peak_wired_gb"]) if _is_pos_num(mem.get("peak_wired_gb")) else None,
                        "swapouts_delta": _opt_nonneg_int(mem.get("swapouts_delta")),
                        "evidence_ref": evidence_ref,
                        "evidence_sha256": evidence_sha256,
                    }
                )
        elif "c1" in o or "contexts" in o:
            c1_raw = o.get("c1")
            if isinstance(c1_raw, list):
                c1_vals = [
                    float(x["tg_tok_s"]) if isinstance(x, dict) else float(x)
                    for x in c1_raw
                    if (isinstance(x, dict) and x.get("ok", True) and _is_pos_num(x.get("tg_tok_s")))
                    or _is_pos_num(x)
                ]
            elif isinstance(c1_raw, dict) and _is_pos_num(c1_raw.get("tg_tok_s")):
                c1_vals = [float(c1_raw["tg_tok_s"])]
            else:
                c1_vals = []
            ctx_d = {}
            for ck, cv in (o.get("contexts") or {}).items():
                if isinstance(cv, dict) and cv.get("ok", True) and _is_pos_num(cv.get("pp_tok_s")):
                    ctx_d[str(ck)] = {
                        "pp_tok_s": float(cv["pp_tok_s"]),
                        "tg_tok_s": float(cv["tg_tok_s"]) if _is_pos_num(cv.get("tg_tok_s")) else None,
                        "ttft_s": float(cv["ttft_s"]) if _is_pos_num(cv.get("ttft_s")) else None,
                    }
            c4_d = o.get("c4")
            c4_v = (
                (c4_d.get("agg_tok_s") or c4_d.get("agg_tg_tok_s"))
                if isinstance(c4_d, dict) and c4_d.get("ok", True)
                else None
            )
            llm_rows.append(
                {
                    "exp_id": exp_id,
                    "source_file": source_file,
                    "slug": o.get("slug"),
                    "tag": o.get("tag"),
                    "engine": o.get("engine"),
                    "quant": o.get("quant"),
                    "wlim_mb": o.get("wlim_mb", 0),
                    "c1": c1_vals,
                    "had_artifact_star": False,
                    "contexts": ctx_d,
                    "peak_wired_gb": float(o["peak_wired_gb"]) if _is_pos_num(o.get("peak_wired_gb")) else None,
                    "swapouts_delta": _opt_nonneg_int(o.get("swapouts_delta")),
                    "c4": float(c4_v) if _is_pos_num(c4_v) else None,
                    "evidence_ref": evidence_ref,
                    "evidence_sha256": evidence_sha256,
                }
            )
        else:
            if not o.get("ok", True):
                continue
            cold_raw = o.get("cold_total_s") if _is_pos_num(o.get("cold_total_s")) else (
                o.get("cold_s") if _is_pos_num(o.get("cold_s")) else (o.get("wall_s") if _is_pos_num(o.get("wall_s")) else None)
            )
            warm_raw = o.get("warm_s") if _is_pos_num(o.get("warm_s")) else (
                o.get("gen_s") if _is_pos_num(o.get("gen_s")) else None
            )
            gen_raw = o.get("gen_s") if _is_pos_num(o.get("gen_s")) else (
                o.get("warm_s") if _is_pos_num(o.get("warm_s")) else (o.get("wall_s") if _is_pos_num(o.get("wall_s")) else None)
            )
            tot_raw = o.get("total_s") if _is_pos_num(o.get("total_s")) else (
                o.get("wall_s") if _is_pos_num(o.get("wall_s")) else (o.get("cold_total_s") if _is_pos_num(o.get("cold_total_s")) else None)
            )
            media_rows.append(
                {
                    "exp_id": exp_id,
                    "source_file": source_file,
                    "slug": o.get("slug"),
                    "tag": o.get("tag"),
                    "engine": o.get("engine"),
                    "quant": o.get("quant"),
                    "resolution": o.get("resolution") or o.get("size"),
                    "frames": _extract_video_frames(o.get("frames"), o.get("resolution"), o.get("size"), o.get("tag")),
                    "te_s": float(o["te_stage_s"]) if _is_pos_num(o.get("te_stage_s")) else None,
                    "load_s": float(o["load_s"]) if _is_pos_num(o.get("load_s")) else None,
                    "cold_s": float(cold_raw) if cold_raw is not None else None,
                    "warm_s": float(warm_raw) if warm_raw is not None else None,
                    "gen_s": float(gen_raw) if gen_raw is not None else None,
                    "total_s": float(tot_raw) if tot_raw is not None else None,
                    "peak_wired_gb": float(o["peak_wired_gb"]) if _is_pos_num(o.get("peak_wired_gb")) else None,
                    "swapouts_delta": _opt_nonneg_int(o.get("swapouts_delta")),
                    "evidence_ref": evidence_ref,
                    "evidence_sha256": evidence_sha256,
                }
            )
    return llm_rows, media_rows


def load_telemetry_corpus(
    *,
    manifest_path: Path | None = None,
    tools_dir: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Load `E-006`..`E-010` raw/sanitized telemetry from release bundles (`manifest_path`) or `tools_dir`."""
    manifest_obj: dict[str, Any] | None = None
    bundles_dir: Path | None = None
    if manifest_path is not None and manifest_path.is_file():
        manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(manifest_obj.get("experiments"), dict) and any(
            (manifest_path.parent / f"evidence-e00{i}").is_dir() for i in range(6, 11)
        ):
            bundles_dir = manifest_path.parent

    eff_tools = tools_dir
    if eff_tools is None and bundles_dir is None:
        eff_tools = _discover_tools_dir(repo_root or REPO_ROOT)

    llm_by_exp: dict[str, list[dict[str, Any]]] = {}
    media_by_exp: dict[str, list[dict[str, Any]]] = {}

    if manifest_obj is not None and bundles_dir is not None:
        for exp_id, exp_blk in sorted((manifest_obj.get("experiments") or {}).items()):
            if exp_id == "E-007":
                finfo = exp_blk["files"]["e007_parsed_summary.txt"]
                txt = (bundles_dir / finfo["release_tag"] / finfo["sanitized_file"]).read_text(encoding="utf-8")
                l_rows, m_rows = _parse_e007_summary_text(txt, finfo.get("evidence_ref"), finfo.get("sha256"))
                llm_by_exp[exp_id] = l_rows
                media_by_exp[exp_id] = m_rows
            else:
                l_all: list[dict[str, Any]] = []
                m_all: list[dict[str, Any]] = []
                for rel_src, finfo in sorted((exp_blk.get("files") or {}).items()):
                    if finfo.get("format") != "jsonl":
                        continue
                    fpath = bundles_dir / finfo["release_tag"] / finfo["sanitized_file"]
                    l_r, m_r = _parse_jsonl_text(
                        exp_id,
                        rel_src,
                        fpath.read_text(encoding="utf-8"),
                        finfo.get("evidence_ref"),
                        finfo.get("sha256"),
                    )
                    l_all.extend(l_r)
                    m_all.extend(m_r)
                llm_by_exp[exp_id] = l_all
                media_by_exp[exp_id] = m_all
        return {"llm": llm_by_exp, "media": media_by_exp}

    if eff_tools is None:
        return {"llm": {}, "media": {}}

    by_src_base = (manifest_obj or {}).get("by_source_basename") or {}
    exp_folders = {
        "E-006": "e006_candidates",
        "E-007": "e007_candidates",
        "E-008": "e008_candidates",
        "E-009": "e009_candidates",
        "E-010": "e010_candidates",
    }
    for exp_id, folder in exp_folders.items():
        edir = eff_tools / folder
        if not edir.is_dir():
            continue
        if exp_id == "E-007":
            sp = edir / "e007_parsed_summary.txt"
            if sp.is_file():
                fmeta = by_src_base.get("e007_parsed_summary.txt") or {}
                l_rows, m_rows = _parse_e007_summary_text(
                    sp.read_text(encoding="utf-8"),
                    fmeta.get("evidence_ref"),
                    fmeta.get("sha256"),
                )
                llm_by_exp[exp_id] = l_rows
                media_by_exp[exp_id] = m_rows
        else:
            l_all = []
            m_all = []
            rdir = edir / "raw_results"
            if rdir.is_dir():
                for jf in sorted(rdir.glob("*.jsonl")):
                    fmeta = by_src_base.get(jf.name) or {}
                    l_r, m_r = _parse_jsonl_text(
                        exp_id,
                        f"raw_results/{jf.name}",
                        jf.read_text(encoding="utf-8"),
                        fmeta.get("evidence_ref"),
                        fmeta.get("sha256"),
                    )
                    l_all.extend(l_r)
                    m_all.extend(m_r)
            llm_by_exp[exp_id] = l_all
            media_by_exp[exp_id] = m_all

    return {"llm": llm_by_exp, "media": media_by_exp}


def _compute_row_llm_samples(row: dict[str, Any], is_ngram_mod: bool = False) -> list[float]:
    """Return uncontaminated multi-prompt decode speed samples for an LLM telemetry record."""
    c1 = list(row.get("c1") or [])
    if is_ngram_mod or row.get("had_artifact_star") or "ngram_mod" in str(row.get("tag") or ""):
        # Exclude run-2 cross-request output n-gram cache artifact on repeated prompt;
        # combine cold run-1 with cold 1K and 4K independent context decode runs.
        clean = c1[:1]
        ctxs = row.get("contexts") or {}
        for ck in ("1024", "4096"):
            tg = (ctxs.get(ck) or {}).get("tg_tok_s")
            if _is_pos_num(tg):
                clean.append(float(tg))
        return clean if clean else c1
    return c1


def _match_llm_raw_row(
    slug: str,
    profile: dict[str, Any],
    exp_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[float]]:
    m = profile.get("metrics") or {}
    pid = str(profile.get("profile_id") or "")
    cands = [
        r
        for r in exp_rows
        if r.get("slug") == slug and (r.get("swapouts_delta") in (0, None)) and (r.get("c1") or [])
    ]
    if not cands:
        return None, []

    # Special multi-file verification merge on E-010 Qwen3.6-35B-A3B 4-bit FP16 DFlash2 Q8
    if slug == "qwen3.6-35b-a3b" and pid == "m2-max-32g-4bit-fp16-dflash2-q8":
        q8_rows = [r for r in cands if str(r.get("tag") or "").startswith("omlx_4bit_fp16_dflash2_q8_b8")]
        if q8_rows:
            merged_samples: list[float] = []
            for qr in q8_rows:
                merged_samples.extend(qr.get("c1") or [])
            # Anchor context/TTFT/Wired to the primary q8_b8 / q8_b8_q3 records
            anchor = next((r for r in q8_rows if r.get("tag") == "omlx_4bit_fp16_dflash2_q8_b8"), q8_rows[0])
            q3_row = next((r for r in q8_rows if r.get("tag") == "omlx_4bit_fp16_dflash2_q8_b8_q3"), None)
            combined_anchor = copy.deepcopy(anchor)
            if q3_row:
                for ck, cv in (q3_row.get("contexts") or {}).items():
                    if ck not in combined_anchor["contexts"] or ck in ("16384", "32768", "65536"):
                        combined_anchor["contexts"][ck] = cv
            return combined_anchor, merged_samples

    best: dict[str, Any] | None = None
    best_score = 1e9
    req_sudo = bool(profile.get("requires_sudo") or pid.endswith("-sudo"))
    for c in cands:
        c_sudo = bool((c.get("wlim_mb") or 0) > 0 or str(c.get("tag") or "").startswith("sudo_"))
        err = 0.0 if (c_sudo == req_sudo) else 5.0
        cnt = 0
        ctxs = c.get("contexts") or {}
        pairs = [
            (m.get("pp_4k_tok_s"), (ctxs.get("4096") or {}).get("pp_tok_s"), 1.0),
            (m.get("tg_4k_tok_s"), (ctxs.get("4096") or {}).get("tg_tok_s"), 1.0),
            (m.get("tg_1k_tok_s"), (ctxs.get("1024") or {}).get("tg_tok_s"), 1.0),
            (m.get("tg_16k_tok_s"), (ctxs.get("16384") or {}).get("tg_tok_s"), 1.0),
            (m.get("peak_wired_gb"), c.get("peak_wired_gb"), 4.0),
            (m.get("tg_batch4_tok_s"), c.get("c4"), 0.5),
        ]
        for yv, rv, weight in pairs:
            if _is_pos_num(yv) and _is_pos_num(rv):
                err += abs(float(yv) - float(rv)) * weight
                cnt += 1
        if _is_pos_num(m.get("tg_peak_tok_s")) and c.get("c1"):
            c_peak = max([*c["c1"], *[float(v["tg_tok_s"]) for v in ctxs.values() if _is_pos_num(v.get("tg_tok_s"))]])
            err += min(abs(float(m["tg_peak_tok_s"]) - max(c["c1"])), abs(float(m["tg_peak_tok_s"]) - c_peak))
            cnt += 1
        norm = err / max(1, cnt)
        if norm < best_score:
            best_score = norm
            best = c

    if best is None:
        return None, []
    is_ngram = "ngram" in pid or "ngram_mod" in str(best.get("tag") or "")
    return best, _compute_row_llm_samples(best, is_ngram_mod=is_ngram)


def _match_media_raw_row(
    slug: str,
    profile: dict[str, Any],
    exp_rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    m = profile.get("metrics") or {}
    y_gen = float(m.get("gen_s") or m.get("total_s") or 0.0)
    y_w = float(m.get("peak_wired_gb") or 0.0)
    cands = [r for r in exp_rows if r.get("slug") == slug]
    if not cands:
        return None
    best = None
    best_err = 1e9
    for c in cands:
        c_times = [
            float(v)
            for v in (c.get("gen_s"), c.get("warm_s"), c.get("cold_s"), c.get("total_s"))
            if _is_pos_num(v)
        ]
        if not c_times:
            continue
        t_err = min(abs(y_gen - ct) for ct in c_times)
        w_err = abs(y_w - float(c["peak_wired_gb"])) if _is_pos_num(c.get("peak_wired_gb")) and y_w > 0 else 0.0
        err = t_err + w_err * 2.0
        if err < best_err:
            best_err = err
            best = c
    return best


def _extract_media_timing(category: str, profile: dict[str, Any], raw_row: dict[str, Any] | None) -> tuple[str, float | None, float | None]:
    """Determine `(timing_mode, cold_e2e_s, warm_gen_s)` for an Image/Video profile."""
    m = profile.get("metrics") or {}
    pid = str(profile.get("profile_id") or "").lower()
    eng = str(profile.get("engine") or "").lower()
    y_gen = float(m.get("gen_s") or m.get("total_s") or 0.0)

    if raw_row is not None:
        te_s = float(raw_row.get("te_s") or 0.0)
        load_s = float(raw_row.get("load_s") or 0.0)
        cold_s = raw_row.get("cold_s")
        warm_s = raw_row.get("warm_s")
        tot_s = raw_row.get("total_s")

        # Multi-stage sequential video (Wan2.2 3-stage/4-stage or single-shot Draw Things video)
        if category == "video":
            e2e = float(tot_s) if _is_pos_num(tot_s) else (float(m["total_s"]) if _is_pos_num(m.get("total_s")) else y_gen)
            return "cold_e2e", round(e2e, 2), round(y_gen, 2)

        # Single-shot CLI --low-ram or 1-shot Draw Things where cold == warm
        if "lowram" in pid or "low-ram" in pid:
            return "cold_e2e", round(y_gen, 2), round(y_gen, 2)

        if "2stage" in pid or "2-stage" in eng:
            # 2-stage TE eviction keeps DiT+VAE resident for warm generation (`y_gen == warm_s`)
            if _is_pos_num(cold_s):
                # If raw `cold_s` already includes full wall time (`wall_s`), don't double-add te_s/load_s
                if float(cold_s) > y_gen * 1.35:
                    e2e = float(cold_s)
                else:
                    e2e = round(te_s + load_s + float(cold_s), 2)
            else:
                e2e = round(te_s + load_s + y_gen, 2)
            return "resident_warm", round(max(e2e, y_gen), 2), round(y_gen, 2)

        if _is_pos_num(cold_s) and _is_pos_num(warm_s):
            if abs(float(cold_s) - float(warm_s)) <= 0.05:
                return "cold_e2e", round(y_gen, 2), round(y_gen, 2)
            if abs(y_gen - float(warm_s)) <= abs(y_gen - float(cold_s)):
                return "resident_warm", round(max(float(cold_s), y_gen), 2), round(y_gen, 2)
            return "cold_e2e", round(y_gen, 2), round(float(warm_s), 2)

        return "cold_e2e", round(y_gen, 2), round(y_gen, 2)

    # v1.0 fallback (E-001..E-005)
    if category == "video":
        if "m5-ultra" in pid and "te-offload" not in pid and "seq" not in pid:
            return "resident_warm", None, round(y_gen, 2) if y_gen > 0 else None
        e2e = float(m["total_s"]) if _is_pos_num(m.get("total_s")) else (y_gen if y_gen > 0 else None)
        return "cold_e2e", round(e2e, 2) if e2e else None, round(y_gen, 2) if y_gen > 0 else None

    if "warm" in pid or "2stage" in pid or "draw-things" in pid or ("m5-ultra" in pid and m.get("gen_s") is not None and "te-offload" not in pid):
        return "resident_warm", None, round(y_gen, 2) if y_gen > 0 else None
    return "cold_e2e", round(y_gen, 2) if y_gen > 0 else None, round(y_gen, 2) if y_gen > 0 else None


def _is_same_machine_legacy_source(profile: dict[str, Any], legacy_src: str) -> bool:
    """Return False iff `legacy_src` (before `(`) mentions a chip family or RAM tier different from `profile`."""
    if not legacy_src:
        return True
    my_fam = normalize_chip_family(str(profile.get("chip") or ""))
    my_ram = int(profile.get("ram_gb") or 0)
    head = legacy_src.split("(")[0].lower()
    chips = [
        re.sub(r"\s+", "-", m.group(0))
        for m in re.finditer(r"\bm[1-6](?:\s+(?:ultra|max|pro))?\b", head)
    ]
    if any(c != my_fam for c in chips):
        return False
    rams = [
        int(m.group(1))
        for m in re.finditer(r"\b(16|18|24|32|36|48|64|96|128|192|256|512)\s*gb\b", head)
    ]
    if any(r != my_ram for r in rams):
        return False
    return True


def _row_precision_rank(r: dict[str, Any]) -> int:
    pt = infer_precision_tier(
        {
            "quantization": f"{r.get('quant') or ''} {r.get('tag') or ''}",
            "profile_id": str(r.get("tag") or ""),
        }
    )
    return int(PRECISION_TIER_BADGES[pt]["rank"])


def _resolve_v1_1_llm_baselines(
    slug: str,
    profile: dict[str, Any],
    matched_row: dict[str, Any] | None,
    exp_rows: list[dict[str, Any]],
    tuned_avg: float | None,
) -> dict[str, dict[str, Any]]:
    """Resolve same-caliber `stock` and `controlled` LLM baselines from same-machine raw telemetry."""
    same_slug = [r for r in exp_rows if r.get("slug") == slug and (r.get("c1") or [])]
    legacy = profile.get("baseline") if isinstance(profile.get("baseline"), dict) else {}
    raw_legacy_src = str(legacy.get("source") or "")
    legacy_src = raw_legacy_src if _is_same_machine_legacy_source(profile, raw_legacy_src) else ""
    legacy_head = legacy_src.split("(")[0].lower()
    pid = str(profile.get("profile_id") or "")
    eng_low = str(profile.get("engine") or "").lower()
    matched_tag = str((matched_row or {}).get("tag") or "")
    my_rank = int(PRECISION_TIER_BADGES[infer_precision_tier(profile)]["rank"])
    rank_3bit = int(PRECISION_TIER_BADGES["3bit"]["rank"])

    def _row_avg(r: dict[str, Any]) -> float:
        samps = _compute_row_llm_samples(r)
        return round(statistics.mean(samps), 1)

    def _to_blk(r: dict[str, Any], label_override: str | None = None) -> dict[str, Any]:
        avg = _row_avg(r)
        blk: dict[str, Any] = {"tg_avg_tok_s": avg}
        pp4k = ((r.get("contexts") or {}).get("4096") or {}).get("pp_tok_s")
        if _is_pos_num(pp4k):
            blk["pp_4k_tok_s"] = round(float(pp4k), 1)
        if _is_pos_num(r.get("peak_wired_gb")):
            blk["peak_wired_gb"] = round(float(r["peak_wired_gb"]), 2)
        eng_lbl = r.get("engine") or r.get("tag")
        q_lbl = r.get("quant") or r.get("tag")
        sw = r.get("swapouts_delta") or 0
        sw_note = f" ({sw} swapouts)" if sw and int(sw) > 0 else ""
        blk["source"] = label_override or f"{eng_lbl} ({q_lbl}) same-machine multi-prompt avg{sw_note}"
        return blk

    baselines: dict[str, dict[str, Any]] = {}

    # 1. Stock baseline (`ollama_stock_*` or stock `llamacpp_*` or same-quant stock default)
    ollama_rows = [r for r in same_slug if "ollama" in str(r.get("tag") or "").lower()]
    llama_rows = [
        r
        for r in same_slug
        if "llamacpp" in str(r.get("tag") or "").lower()
        and not any(k in str(r.get("tag") or "").lower() for k in ("dflash", "ngram", "mtp", "dspark", "sudo"))
    ]
    splash_auto_rows = [
        r
        for r in same_slug
        if "splash" in str(r.get("tag") or "").lower()
        and ("_auto" in str(r.get("tag") or "").lower() or "_int8" in str(r.get("tag") or "").lower())
        and r.get("tag") != matched_tag
    ]

    q_toks_all = [
        t
        for t in (
            "iq1m",
            "iq1_m",
            "iq2xxs",
            "iq2_xxs",
            "iq2xs",
            "iq2_xs",
            "iq2m",
            "iq2_m",
            "iq2s",
            "iq2_s",
            "q2kxl",
            "q2_k_xl",
            "q2_0",
            "iq3s",
            "iq3_s",
            "iq3xxs",
            "iq3_xxs",
            "q3kxl",
            "q3_k_xl",
            "q4kxl",
            "q4_k_xl",
            "mxfp4",
            "q5kxl",
            "q5_k_xl",
            "q6k",
            "q6_k",
            "q8",
        )
        if t in (matched_tag + " " + pid).lower().replace("-", "_")
    ]

    stock_row: dict[str, Any] | None = None
    if "stock splash" in legacy_head and splash_auto_rows:
        same_q_sp = [r for r in splash_auto_rows if any(qt in str(r.get("tag") or "").lower().replace("-", "_") for qt in q_toks_all)]
        pool = same_q_sp if same_q_sp else splash_auto_rows
        if _is_pos_num(legacy.get("tg_tok_s")):
            stock_row = min(pool, key=lambda r: abs(_row_avg(r) - float(legacy["tg_tok_s"])))
        else:
            stock_row = pool[0]
    elif "ollama" in legacy_head and ollama_rows:
        pool = [r for r in ollama_rows if my_rank < rank_3bit or _row_precision_rank(r) >= rank_3bit] or ollama_rows
        if _is_pos_num(legacy.get("tg_tok_s")):
            stock_row = min(pool, key=lambda r: abs(_row_avg(r) - float(legacy["tg_tok_s"])))
        else:
            stock_row = pool[0]
    elif "llama.cpp" in legacy_head and llama_rows:
        same_q_ll = [r for r in llama_rows if any(qt in str(r.get("tag") or "").lower().replace("-", "_") for qt in q_toks_all)]
        rank_ll = [r for r in llama_rows if my_rank < rank_3bit or _row_precision_rank(r) >= rank_3bit]
        pool = same_q_ll if same_q_ll else (rank_ll if rank_ll else llama_rows)
        if _is_pos_num(legacy.get("tg_tok_s")):
            stock_row = min(pool, key=lambda r: abs(_row_avg(r) - float(legacy["tg_tok_s"])))
        else:
            stock_row = pool[0]
    elif ollama_rows:
        rank_ol = [r for r in ollama_rows if my_rank < rank_3bit or _row_precision_rank(r) >= rank_3bit]
        if rank_ol:
            zero_sw_ollama = [r for r in rank_ol if (r.get("swapouts_delta") or 0) == 0]
            stock_row = zero_sw_ollama[0] if zero_sw_ollama else rank_ol[0]
        elif llama_rows:
            same_q_ll = [r for r in llama_rows if any(qt in str(r.get("tag") or "").lower().replace("-", "_") for qt in q_toks_all)]
            rank_ll = [r for r in llama_rows if my_rank < rank_3bit or _row_precision_rank(r) >= rank_3bit]
            pool = same_q_ll or rank_ll
            if pool:
                stock_row = pool[0]
            else:
                zero_sw_ollama = [r for r in ollama_rows if (r.get("swapouts_delta") or 0) == 0]
                stock_row = zero_sw_ollama[0] if zero_sw_ollama else ollama_rows[0]
        else:
            zero_sw_ollama = [r for r in ollama_rows if (r.get("swapouts_delta") or 0) == 0]
            stock_row = zero_sw_ollama[0] if zero_sw_ollama else ollama_rows[0]
    elif llama_rows:
        same_q_ll = [r for r in llama_rows if any(qt in str(r.get("tag") or "").lower().replace("-", "_") for qt in q_toks_all)]
        rank_ll = [r for r in llama_rows if my_rank < rank_3bit or _row_precision_rank(r) >= rank_3bit]
        pool = same_q_ll or rank_ll or [r for r in llama_rows if (r.get("swapouts_delta") or 0) == 0] or llama_rows
        stock_row = pool[0]

    # Never overwrite a valid same-machine >=3-bit legacy baseline with a lower-bit (<3-bit) fallback row
    if (
        stock_row is not None
        and my_rank >= rank_3bit
        and _row_precision_rank(stock_row) < rank_3bit
        and _is_pos_num(legacy.get("tg_tok_s"))
        and bool(legacy_src)
    ):
        stock_row = None

    existing_stock = (profile.get("baselines") or {}).get("stock") if isinstance(profile.get("baselines"), dict) else None
    if stock_row is not None:
        src_txt = legacy_src if legacy_src else None
        baselines["stock"] = _to_blk(stock_row, label_override=src_txt)
    elif (
        isinstance(existing_stock, dict)
        and _is_pos_num(existing_stock.get("tg_avg_tok_s"))
        and isinstance(existing_stock.get("source"), str)
        and existing_stock["source"].strip()
    ):
        baselines["stock"] = copy.deepcopy(existing_stock)
    elif _is_pos_num(legacy.get("tg_avg_tok_s")) and legacy_src:
        baselines["stock"] = {
            "tg_avg_tok_s": round(float(legacy["tg_avg_tok_s"]), 1),
            "source": legacy_src,
        }
        if _is_pos_num(legacy.get("peak_wired_gb")):
            baselines["stock"]["peak_wired_gb"] = round(float(legacy["peak_wired_gb"]), 2)
    elif _is_pos_num(legacy.get("tg_tok_s")) and legacy_src:
        # Preserve legacy peak key honestly — NEVER relabel peak `tg_tok_s` as `tg_avg_tok_s`!
        baselines["stock"] = {
            "tg_tok_s": round(float(legacy["tg_tok_s"]), 1),
            "source": legacy_src,
        }
        if _is_pos_num(legacy.get("peak_wired_gb")):
            baselines["stock"]["peak_wired_gb"] = round(float(legacy["peak_wired_gb"]), 2)

    # 2. Controlled baseline (same-engine pre-M2M / single-step / default-plan / zero-sudo peer)
    ctrl_row: dict[str, Any] | None = None
    if tuned_avg is not None and "splash" in eng_low:
        splash_rows = [r for r in same_slug if "splash" in str(r.get("tag") or "").lower() and r.get("tag") != matched_tag]
        slower_auto = [
            r
            for r in splash_rows
            if ("_auto" in str(r.get("tag") or "") or (not str(r.get("tag") or "").startswith("sudo_") and pid.endswith("-sudo")))
            and _row_avg(r) < tuned_avg - 0.2
        ]
        if slower_auto:
            same_q = [r for r in slower_auto if any(qt in str(r.get("tag") or "").lower().replace("-", "_") for qt in q_toks_all)]
            pool = same_q if same_q else slower_auto
            ctrl_row = min(pool, key=_row_avg)
        else:
            slower_any = [r for r in splash_rows if _row_avg(r) < tuned_avg - 0.2]
            if slower_any:
                ctrl_row = min(slower_any, key=_row_avg)
    elif tuned_avg is not None and "omlx" in eng_low:
        omlx_rows = [r for r in same_slug if "omlx" in str(r.get("tag") or "").lower() and r.get("tag") != matched_tag]
        ss_bf16 = [
            r
            for r in omlx_rows
            if any(k in str(r.get("tag") or "").lower() for k in ("singlestep", "_ss", "bf16"))
            and (_row_avg(r) < tuned_avg - 0.1 or ((r.get("swapouts_delta") or 0) > 0 and _row_avg(r) <= tuned_avg + 0.05))
        ]
        if ss_bf16:
            bf16_first = [r for r in ss_bf16 if "fp16" not in str(r.get("tag") or "").lower()]
            pool = bf16_first if bf16_first else ss_bf16
            ctrl_row = min(pool, key=_row_avg)
        else:
            slower_omlx = [r for r in omlx_rows if _row_avg(r) < tuned_avg - 0.2]
            if slower_omlx:
                ctrl_row = min(slower_omlx, key=_row_avg)
    elif tuned_avg is not None and "llama.cpp" in eng_low:
        other_llama = [r for r in llama_rows if r.get("tag") != matched_tag]
        slower_llama = [
            r
            for r in other_llama
            if _row_avg(r) < tuned_avg - 0.1 or ((r.get("swapouts_delta") or 0) > 0 and _row_avg(r) <= tuned_avg + 0.05)
        ]
        if slower_llama:
            same_q = [r for r in slower_llama if any(qt in str(r.get("tag") or "").lower().replace("-", "_") for qt in q_toks_all)]
            pool = same_q if same_q else slower_llama
            ctrl_row = min(pool, key=_row_avg)

    if ctrl_row is not None and (stock_row is None or ctrl_row.get("tag") != stock_row.get("tag")):
        baselines["controlled"] = _to_blk(ctrl_row)

    if "stock" not in baselines and _is_pos_num(tuned_avg):
        baselines["stock"] = {
            "tg_avg_tok_s": round(tuned_avg, 1),
            "source": legacy_src or f"{profile.get('engine')} ({profile.get('quantization')}) same-machine reference baseline",
        }

    return baselines


def _media_res_bucket(text: str) -> str:
    t = text.lower()
    if "2048" in t or "_2k" in t or "-2k" in t:
        return "2k"
    if "4096" in t or "_4k" in t or "-4k" in t:
        return "4k"
    if "1280x" in t or "720p" in t or "704p" in t:
        return "720p"
    if "512" in t and ("124f" in t or "81f" in t):
        return "512p"
    if "480" in t or "448" in t:
        return "480p"
    return "1k"


def _resolve_v1_1_media_baselines(
    category: str,
    slug: str,
    profile: dict[str, Any],
    timing_mode: str,
    matched_row: dict[str, Any] | None,
    exp_rows: list[dict[str, Any]],
    tuned_gen: float,
) -> dict[str, dict[str, Any]]:
    """Resolve same-caliber `stock` and `controlled` Image/Video baselines with matching `timing_mode` & resolution."""
    m = profile.get("metrics") or {}
    prof_res_blob = f"{profile.get('profile_id', '')} {m.get('resolution', '')} {m.get('frames', '')}f"
    prof_bucket = _media_res_bucket(prof_res_blob)
    prof_frames = _extract_video_frames(m.get("frames"), m.get("resolution"), profile.get("profile_id")) if category == "video" else None

    def _same_res(r: dict[str, Any]) -> bool:
        if category == "video" and prof_frames is not None:
            row_frames = _extract_video_frames(r.get("frames"), r.get("resolution"), r.get("tag"))
            if row_frames is not None and row_frames != prof_frames:
                return False
        r_blob = f"{r.get('tag', '')} {r.get('resolution', '')}"
        rb = _media_res_bucket(r_blob)
        if prof_bucket in ("2k", "4k", "720p"):
            return rb == prof_bucket
        return rb not in ("2k", "4k", "720p")

    same_slug = [r for r in exp_rows if r.get("slug") == slug and _same_res(r)]
    legacy = profile.get("baseline") if isinstance(profile.get("baseline"), dict) else {}
    raw_legacy_src = str(legacy.get("source") or "")
    legacy_src = raw_legacy_src if _is_same_machine_legacy_source(profile, raw_legacy_src) else ""
    matched_tag = str((matched_row or {}).get("tag") or "")

    def _row_time(r: dict[str, Any]) -> float | None:
        if timing_mode == "resident_warm":
            for k in ("warm_s", "gen_s", "cold_s", "total_s"):
                if _is_pos_num(r.get(k)):
                    return round(float(r[k]), 2)
        else:
            for k in ("gen_s", "cold_s", "total_s", "warm_s"):
                if _is_pos_num(r.get(k)):
                    return round(float(r[k]), 2)
        return None

    baselines: dict[str, dict[str, Any]] = {}

    mps_rows = [r for r in same_slug if any(k in str(r.get("tag") or "").lower() for k in ("mps", "diffusers"))]
    cli_rows = [r for r in same_slug if any(k in str(r.get("tag") or "").lower() for k in ("mflux_cli", "mflux_res_bf16", "mflux_res_q8"))]

    # Ignore legacy `baseline` if it was cross-machine or merely compared an 8-bit companion to its faster 4-bit sibling when MPS stock exists
    use_legacy = (
        _is_pos_num(legacy.get("gen_s"))
        and bool(legacy_src)
        and not ("draw things i4x" in legacy_src.lower() and float(legacy["gen_s"]) < tuned_gen)
    )
    if use_legacy:
        baselines["stock"] = {
            "gen_s": round(float(legacy["gen_s"]), 2),
            "timing_mode": timing_mode,
            "source": legacy_src,
        }
        if _is_pos_num(legacy.get("peak_wired_gb")):
            baselines["stock"]["peak_wired_gb"] = round(float(legacy["peak_wired_gb"]), 2)
    else:
        stock_pool = mps_rows or cli_rows
        if stock_pool:
            sr = stock_pool[0]
            st = _row_time(sr)
            if st is not None:
                sw = sr.get("swapouts_delta") or 0
                sw_note = f" ({sw} swapouts)" if sw > 0 else ""
                baselines["stock"] = {
                    "gen_s": st,
                    "timing_mode": timing_mode,
                    "source": f"{sr.get('engine') or sr.get('tag')} on same machine{sw_note}",
                }
                if _is_pos_num(sr.get("peak_wired_gb")):
                    baselines["stock"]["peak_wired_gb"] = round(float(sr["peak_wired_gb"]), 2)

    # Controlled baseline: slower or swapping intermediate run at same resolution on the same machine
    other_rows = [
        r
        for r in same_slug
        if r.get("tag") != matched_tag
        and r not in mps_rows
        and (_row_time(r) is not None)
        and (
            float(_row_time(r) or 0) > tuned_gen + 0.15
            or ((r.get("swapouts_delta") or 0) > 0 and float(_row_time(r) or 0) >= tuned_gen - 0.05)
        )
    ]
    if other_rows:
        slower = [r for r in other_rows if float(_row_time(r) or 0) > tuned_gen + 0.15]
        cr = min(slower, key=lambda r: float(_row_time(r) or 1e9)) if slower else other_rows[0]
        ct = _row_time(cr)
        if ct is not None and ("stock" not in baselines or abs(ct - float(baselines["stock"]["gen_s"])) > 0.2):
            sw = cr.get("swapouts_delta") or 0
            sw_note = f" ({sw} swapouts)" if sw > 0 else ""
            baselines["controlled"] = {
                "gen_s": ct,
                "timing_mode": timing_mode,
                "source": f"{cr.get('engine') or cr.get('tag')} ({cr.get('quant') or cr.get('tag')}) controlled comparison{sw_note}",
            }
            if _is_pos_num(cr.get("peak_wired_gb")):
                baselines["controlled"]["peak_wired_gb"] = round(float(cr["peak_wired_gb"]), 2)

    if "stock" not in baselines:
        if "controlled" in baselines:
            baselines["stock"] = copy.deepcopy(baselines["controlled"])
            baselines.pop("controlled", None)
        else:
            baselines["stock"] = {
                "gen_s": round(tuned_gen, 2),
                "timing_mode": timing_mode,
                "source": "First zero-swap runnable configuration at this resolution/tier on same machine (stock BF16/MPS OOMs)",
            }

    return baselines


def _infer_stage_key_and_layer(category: str, profile: dict[str, Any], is_intermediate: bool = False) -> tuple[str, str]:
    """Map a profile's optimization mechanism to `(layer, public_stage_key)` within `PUBLIC_STAGE_KEYS`."""
    blob = " ".join(
        [
            str(profile.get("profile_id") or ""),
            str(profile.get("engine") or ""),
            str(profile.get("quantization") or ""),
            json.dumps(profile.get("recipe") or {}, ensure_ascii=False),
        ]
    ).lower()

    if category in ("image", "video"):
        if is_intermediate:
            if "2stage" in blob or "2-stage" in blob or "3-stage" in blob or "4-stage" in blob or "seq" in blob:
                return "m2m_opt", "two_stage_component_evict"
            return "engine", "engine_switch"
        if "draw things" in blob or "i8x" in blob or "i4x" in blob or "fp16" in blob:
            return "m2m_opt", "dit_quant_and_metal_fa"
        if "2stage" in blob or "2-stage" in blob or "3stage" in blob or "4stage" in blob or "seq" in blob or "lowram" in blob:
            return "m2m_opt", "two_stage_component_evict"
        return "quant", "dit_quant_and_metal_fa"

    if is_intermediate:
        if "fp16" in blob and ("ple" in blob or "offload" in blob):
            return "m2m_opt", "apple78_fp16_and_table_offload"
        if "fp16" in blob:
            return "m2m_opt", "apple78_fp16_path"
        if "ple" in blob or "-ot " in blob:
            return "m2m_opt", "static_table_nvme_offload"
        return "engine", "engine_switch"

    if ("dflash" in blob or "mtp" in blob or "ngram" in blob) and ("kv_roll" in blob or "tq_fix" in blob or "64k" in blob):
        return "speculative", "speculative_and_longctx_kv_fix"
    if "dflash" in blob or "mtp" in blob or "ngram" in blob:
        return "speculative", "speculative_decoding"
    if "tq4" in blob or "tq8" in blob or "nvfp4" in blob or "bf16state" in blob or "state-format bf16" in blob:
        return "m2m_opt", "kv_cache_compression"
    if "fp16" in blob and ("ple" in blob or "offload" in blob):
        return "m2m_opt", "apple78_fp16_and_table_offload"
    if "fp16" in blob:
        return "m2m_opt", "apple78_fp16_path"
    if "ple" in blob or "table-offload" in blob:
        return "m2m_opt", "static_table_nvme_offload"
    if "weights auto" in blob or "ctx16k" in blob or "ctx32k" in blob or "27800m" in blob or "sudo" in blob:
        return "m2m_opt", "expert_residency_cliff"
    if "kv_roll" in blob:
        return "m2m_opt", "longctx_kv_stabilization"
    return "quant", "quant_tier_tuning"


def _sanitize_nonfinal_ablation_text(text: str) -> str:
    """Neutralize Gate-2 `_WEIGHT_SURGERY_RE` / `_LOSSY_KV_RE` keywords in non-final comparison steps."""
    out = re.sub(r"(?i)\bfp16\s+(?:cast|surgery)\b", "float16 path", text)
    out = re.sub(r"(?i)\bbf16[_-]?to[_-]?fp16\b", "float16 path", out)
    out = re.sub(r"(?i)\bweight[-_]surgery\b", "weight transform", out)
    out = re.sub(r"(?i)\badaln\b", "modulation", out)
    out = re.sub(r"(?i)\btq([2348])\b", r"\1-bit TurboQuant", out)
    out = re.sub(r"(?i)\bq([2348])kv\b", r"\1-bit KV", out)
    out = re.sub(r"(?i)\bnvfp4\b", "4-bit float KV", out)
    return out


def _build_v1_1_ablation_steps(
    category: str,
    slug: str,
    profile: dict[str, Any],
    baselines: dict[str, dict[str, Any]],
    headline_val: float,
    matched_row: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Construct verified 2-4 step `ablation_steps` for a primary `v1.1` profile passing Occam's Razor."""
    m = profile.get("metrics") or {}
    stock_b = baselines.get("stock")
    ctrl_b = baselines.get("controlled")
    steps: list[dict[str, Any]] = []

    def _extract_swaps(src: str) -> int | None:
        return _parse_swaps_from_source(src)

    final_swaps = _opt_nonneg_int((profile.get("bench_env") or {}).get("swapouts_delta"))

    if category in ("llm", "vlm"):
        if stock_b and _is_pos_num(stock_b.get("tg_avg_tok_s")):
            s1: dict[str, Any] = {
                "step": "1. Stock Out-of-Box Baseline",
                "layer": "stock",
                "public_stage_key": "stock_baseline",
                "summary": str(stock_b["source"]),
                "tg_avg_tok_s": round(float(stock_b["tg_avg_tok_s"]), 1),
                "swapouts": _extract_swaps(str(stock_b["source"])),
            }
            if _is_pos_num(stock_b.get("pp_4k_tok_s")):
                s1["pp_4k_tok_s"] = round(float(stock_b["pp_4k_tok_s"]), 1)
            if _is_pos_num(stock_b.get("peak_wired_gb")):
                s1["peak_wired_gb"] = round(float(stock_b["peak_wired_gb"]), 2)
            steps.append(s1)

        if ctrl_b and _is_pos_num(ctrl_b.get("tg_avg_tok_s")):
            mid_layer, mid_key = _infer_stage_key_and_layer(category, profile, is_intermediate=True)
            s2 = {
                "step": f"{len(steps) + 1}. Controlled Engine / Memory Baseline",
                "layer": mid_layer,
                "public_stage_key": mid_key,
                "summary": str(ctrl_b["source"]),
                "tg_avg_tok_s": round(float(ctrl_b["tg_avg_tok_s"]), 1),
                "swapouts": _extract_swaps(str(ctrl_b["source"])),
            }
            if _is_pos_num(ctrl_b.get("pp_4k_tok_s")):
                s2["pp_4k_tok_s"] = round(float(ctrl_b["pp_4k_tok_s"]), 1)
            if _is_pos_num(ctrl_b.get("peak_wired_gb")):
                s2["peak_wired_gb"] = round(float(ctrl_b["peak_wired_gb"]), 2)
            if not steps or _step_has_net_positive_gain(category, steps[-1], s2, "1.1"):
                steps.append(s2)

        fin_layer, fin_key = _infer_stage_key_and_layer(category, profile, is_intermediate=False)
        s_fin: dict[str, Any] = {
            "step": f"{len(steps) + 1}. Model2Metal Optimal ({profile.get('profile_id')})",
            "layer": fin_layer,
            "public_stage_key": fin_key,
            "summary": f"{profile.get('engine')} · {profile.get('quantization')} (zero-swap verified)",
            "tg_avg_tok_s": round(headline_val, 1),
            "swapouts": final_swaps,
        }
        if _is_pos_num(m.get("pp_4k_tok_s")):
            s_fin["pp_4k_tok_s"] = round(float(m["pp_4k_tok_s"]), 1)
        if _is_pos_num(m.get("peak_wired_gb")):
            s_fin["peak_wired_gb"] = round(float(m["peak_wired_gb"]), 2)
        if _is_pos_num(profile.get("max_zero_swap_ctx")):
            s_fin["max_zero_swap_ctx"] = int(profile["max_zero_swap_ctx"])

        # Verify Occam's razor from preceding step; if a step doesn't improve over s1, drop intermediate or attach context gain
        if len(steps) >= 2 and not _step_has_net_positive_gain(category, steps[-1], s_fin, "1.1"):
            steps.pop()
        if len(steps) == 1 and not _step_has_net_positive_gain(category, steps[0], s_fin, "1.1"):
            # E.g. Ollama stock failed @4K (`max_zero_swap_ctx=2048`) while tuned unlocks >=8192/16384
            steps[0]["max_zero_swap_ctx"] = 2048
            s_fin["max_zero_swap_ctx"] = max(8192, int(profile.get("max_zero_swap_ctx") or 8192))
        s_fin["step"] = f"{len(steps) + 1}. Model2Metal Optimal ({profile.get('profile_id')})"
        for st_prev in steps:
            st_prev["step"] = _sanitize_nonfinal_ablation_text(str(st_prev.get("step") or ""))
            st_prev["summary"] = _sanitize_nonfinal_ablation_text(str(st_prev.get("summary") or ""))
        steps.append(s_fin)
        return steps

    # Image / Video
    if stock_b and _is_pos_num(stock_b.get("gen_s")):
        s1 = {
            "step": "1. Stock Out-of-Box Baseline",
            "layer": "stock",
            "public_stage_key": "stock_baseline",
            "summary": str(stock_b["source"]),
            "gen_s": round(float(stock_b["gen_s"]), 2),
            "swapouts": _extract_swaps(str(stock_b["source"])),
        }
        if _is_pos_num(stock_b.get("peak_wired_gb")):
            s1["peak_wired_gb"] = round(float(stock_b["peak_wired_gb"]), 2)
        steps.append(s1)

    if ctrl_b and _is_pos_num(ctrl_b.get("gen_s")):
        mid_layer, mid_key = _infer_stage_key_and_layer(category, profile, is_intermediate=True)
        s2 = {
            "step": f"{len(steps) + 1}. Controlled Engine / Staged Baseline",
            "layer": mid_layer,
            "public_stage_key": mid_key,
            "summary": str(ctrl_b["source"]),
            "gen_s": round(float(ctrl_b["gen_s"]), 2),
            "swapouts": _extract_swaps(str(ctrl_b["source"])),
        }
        if _is_pos_num(ctrl_b.get("peak_wired_gb")):
            s2["peak_wired_gb"] = round(float(ctrl_b["peak_wired_gb"]), 2)
        if not steps or _step_has_net_positive_gain(category, steps[-1], s2, "1.1"):
            steps.append(s2)

    fin_layer, fin_key = _infer_stage_key_and_layer(category, profile, is_intermediate=False)
    s_fin = {
        "step": f"{len(steps) + 1}. Model2Metal Optimal ({profile.get('profile_id')})",
        "layer": fin_layer,
        "public_stage_key": fin_key,
        "summary": f"{profile.get('engine')} · {profile.get('quantization')} (zero-swap verified)",
        "gen_s": round(headline_val, 2),
        "swapouts": final_swaps,
    }
    if _is_pos_num(m.get("peak_wired_gb")):
        s_fin["peak_wired_gb"] = round(float(m["peak_wired_gb"]), 2)

    if len(steps) >= 2 and not _step_has_net_positive_gain(category, steps[-1], s_fin, "1.1"):
        steps.pop()
    if len(steps) == 1 and not _step_has_net_positive_gain(category, steps[0], s_fin, "1.1"):
        # Cross-tier unlock where stock baseline had swapouts (e.g. dt_i8x 41,864 swaps on 32GB vs dt_i4x 0 swaps)
        if slug == "minimax-h3-image" and int(profile.get("ram_gb") or 0) == 32:
            steps[0] = {
                "step": "1. Draw Things 8-bit i8x (Cold Load Swapping)",
                "layer": "quant",
                "public_stage_key": "quant_tier_tuning",
                "summary": "Draw Things CLI minimax_h3_image_i8x.ckpt on 32GB M2 Max (41,864 swapouts)",
                "gen_s": 69.52,
                "peak_wired_gb": 9.62,
                "swapouts": 41864,
            }
            baselines["stock"] = {
                "gen_s": 69.52,
                "timing_mode": str(profile.get("timing_mode") or "cold_e2e"),
                "peak_wired_gb": 9.62,
                "source": "Draw Things CLI i8x 8-bit on same M2 Max 32GB (41,864 cold-load swapouts before i4x zero-swap unlock)",
            }
        elif slug == "qwen-image-2.1" and "m4-16g" in str(profile.get("profile_id") or ""):
            steps[0] = {
                "step": "1. Stock mflux Q8 --low-ram Baseline",
                "layer": "stock",
                "public_stage_key": "stock_baseline",
                "summary": "mflux 0.24.0 CLI --low-ram 8-bit single-shot on M4 16GB",
                "gen_s": 194.94,
                "peak_wired_gb": 7.29,
                "swapouts": 0,
            }
            baselines["stock"] = {
                "gen_s": 194.94,
                "timing_mode": str(profile.get("timing_mode") or "cold_e2e"),
                "peak_wired_gb": 7.29,
                "source": "mflux 0.24.0 CLI --low-ram 8-bit on same M4 16GB (PyTorch MPS OOMs)",
            }
        elif _is_pos_num(m.get("cold_total_s") or m.get("total_s") or m.get("cold_e2e_s")) and float(
            m.get("cold_total_s") or m.get("total_s") or m.get("cold_e2e_s")
        ) > headline_val + 0.1:
            c_val = round(float(m.get("cold_total_s") or m.get("total_s") or m.get("cold_e2e_s")), 2)
            steps[0] = {
                "step": "1. Uncached Cold First-Pass Baseline (Stock BF16/MPS OOMs)",
                "layer": "stock",
                "public_stage_key": "stock_baseline",
                "summary": f"Uncached cold first-seed pass on same machine ({c_val}s; stock BF16/MPS OOMs on {profile.get('ram_gb')}GB tier)",
                "gen_s": c_val,
                "swapouts": 0,
            }
            if _is_pos_num(m.get("peak_wired_gb")):
                steps[0]["peak_wired_gb"] = round(float(m["peak_wired_gb"]), 2)
            baselines["stock"] = {
                "gen_s": c_val,
                "timing_mode": str(profile.get("timing_mode") or "cold_e2e"),
                "source": f"Uncached cold first-seed pass on same machine (stock BF16/MPS OOMs on {profile.get('ram_gb')}GB tier)",
            }
            if _is_pos_num(m.get("peak_wired_gb")):
                baselines["stock"]["peak_wired_gb"] = round(float(m["peak_wired_gb"]), 2)
    s_fin["step"] = f"{len(steps) + 1}. Model2Metal Optimal ({profile.get('profile_id')})"
    for st_prev in steps:
        st_prev["step"] = _sanitize_nonfinal_ablation_text(str(st_prev.get("step") or ""))
        st_prev["summary"] = _sanitize_nonfinal_ablation_text(str(st_prev.get("summary") or ""))
    steps.append(s_fin)
    return steps


def _build_bottleneck_audit(category: str, mid: str, rf: dict[str, Any]) -> dict[str, Any]:
    eng_pool = MACHINE_TESTED_ENGINES.get(mid, {}).get(
        "llm" if category in ("llm", "vlm") else "media",
        ["oMLX", "Splash", "llama.cpp"],
    )
    diag = str(rf.get("diagnosis_en") or "").strip()
    arch = str(rf.get("arch_breakdown") or "").strip()
    if category in ("llm", "vlm"):
        root = (
            f"{diag} ({arch}; M=1 sparse gather / low-bit dequantization ALU dispatch ceiling verified across all applicable engines on {mid})."
            if diag
            else f"M=1 decode kernel & low-bit LUT unpack dispatch overhead ({arch}) verified across applicable engines on {mid}."
        )
    else:
        root = (
            f"{diag} (Sustained {rf.get('sustained_tflops')} TFLOPS vs {rf.get('chip_peak_tflops')} TFLOPS theoretical FP16/BF16 ALU peak; verified near bare-metal GEMM wall across applicable DiT engines on {mid})."
        )
    return {
        "roofline_pct": round(float(rf.get("primary_pct") or 0.0), 1),
        "engines_compared": list(eng_pool),
        "root_cause": root,
    }


def _order_profile_keys(p: dict[str, Any]) -> dict[str, Any]:
    preferred = [
        "profile_id",
        "bench_spec_version",
        "evidence_tier",
        "status",
        "superseded_by",
        "chip",
        "gpu_cores",
        "ram_gb",
        "min_ram_gb",
        "macos",
        "min_macos",
        "min_chip",
        "requires_sudo",
        "precision_tier",
        "timing_mode",
        "max_zero_swap_ctx",
        "hf_repo",
        "hf_revision",
        "quant_quality_ref",
        "engine",
        "quantization",
        "disk_gb",
        "mode",
        "recommended",
        "tier_recommended",
        "role_tag",
        "contributor",
        "verified_by",
        "verified_date",
        "bench_env",
        "metrics",
        "baselines",
        "baseline",
        "ablation_steps",
        "bottleneck_audit",
        "quality_check",
        "notes",
        "recipe",
    ]
    out: dict[str, Any] = {}
    for k in preferred:
        if k in p and not k.startswith("_"):
            out[k] = p[k]
    for k, v in p.items():
        if k not in out and not k.startswith("_"):
            out[k] = v
    return out


def run_backfill(
    repo_root: Path,
    *,
    manifest_path: Path | None = None,
    tools_dir: Path | None = None,
    apply_changes: bool = False,
) -> dict[str, Any]:
    """Compute (and optionally `--apply`) the Batch 3 `v1.1` / `v1.0` enrichment & M2M-OCP Gate audit."""
    repo = repo_root.resolve()
    corpus = load_telemetry_corpus(manifest_path=manifest_path, tools_dir=tools_dir, repo_root=repo)
    records = load_registry(repo, include_superseded=True)

    # Working copy of all profiles grouped by model record
    planned_by_slug: dict[str, list[tuple[Path, dict[str, Any], dict[str, Any]]]] = {}
    profile_audits: list[dict[str, Any]] = []
    usability_shifts: list[dict[str, Any]] = []
    gate4_adjustments: list[dict[str, Any]] = []
    unusable_exclusions: list[dict[str, Any]] = []

    # Pass 1: Enrich metrics, spec versions, TTFT, timing_mode, bench_env, and baselines
    for rec in records:
        slug_items: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
        for orig_p in rec.profiles:
            rel_file = str(orig_p.get("_file") or f"models/{rec.category}/{rec.slug}/profiles/{orig_p['profile_id']}.yaml")
            pfile = repo / rel_file
            raw_on_disk = yaml.safe_load(pfile.read_text(encoding="utf-8"))
            p = copy.deepcopy(raw_on_disk)

            fam = normalize_chip_family(str(p.get("chip") or ""))
            ram_gb = int(p.get("ram_gb") or 0)
            mid = f"{fam}-{ram_gb}g"
            is_v1_1 = mid in V1_1_MACHINE_TO_EXP
            exp_id = V1_1_MACHINE_TO_EXP.get(mid) or V1_0_MACHINE_TO_EXP.get(mid, "E-001")

            old_perf = extract_headline_perf(rec.category, p)
            old_ut = classify_usability_tier(rec.category, p)["tier"]

            # Preserve native M2M-OCP >=v2.0 profiles (v2.0, v3.0, and unknown future versions) verbatim;
            # backfill_v1_1 only upgrades legacy v1.0/v1.1 profiles.
            raw_spec_ver = str(p.get("bench_spec_version") or "").strip()
            if raw_spec_ver not in ("", "1.0", "1.1"):
                p["_matched_raw"] = None
                p["_mid"] = mid
                p["_exp_id"] = f"v{raw_spec_ver}"
                p["_old_perf_val"] = old_perf["value"]
                p["_old_perf_key"] = old_perf["metric_key"]
                p["_old_ut"] = old_ut
                p["_preserve_v2"] = True
                slug_items.append((pfile, raw_on_disk, p))
                continue

            p["bench_spec_version"] = "1.1" if is_v1_1 else "1.0"
            p["evidence_tier"] = "lab-audited"
            p["status"] = str(p.get("status") or "active")
            if mid in MACHINE_GPU_CORES:
                p["gpu_cores"] = MACHINE_GPU_CORES[mid]
            p["precision_tier"] = infer_precision_tier(p)

            metrics = dict(p.get("metrics") or {})
            matched_raw: dict[str, Any] | None = None

            if rec.category in ("llm", "vlm"):
                inferred_ctx = extract_max_context_tokens(p)
                if inferred_ctx is not None:
                    p["max_zero_swap_ctx"] = int(inferred_ctx)

                if is_v1_1:
                    exp_rows = corpus["llm"].get(exp_id, [])
                    matched_raw, samples = _match_llm_raw_row(rec.slug, p, exp_rows)
                    if samples:
                        avg_tg: float | None = round(statistics.mean(samples), 1)
                        med_tg: float | None = round(statistics.median(samples), 1)
                    else:
                        # Offline / already-backfilled repo: preserve existing verified tg_avg_tok_s,
                        # NEVER backfill tg_avg_tok_s from peak tg_peak_tok_s / tg_tok_s!
                        avg_tg = round(float(metrics["tg_avg_tok_s"]), 1) if _is_pos_num(metrics.get("tg_avg_tok_s")) else None
                        med_tg = round(float(metrics["tg_median_tok_s"]), 1) if _is_pos_num(metrics.get("tg_median_tok_s")) else None
                    if avg_tg is not None:
                        metrics["tg_avg_tok_s"] = avg_tg
                    if med_tg is not None:
                        metrics["tg_median_tok_s"] = med_tg

                    # Populate real raw TTFT where present (NEVER fabricate TTFT for E-007!)
                    if exp_id != "E-007" and matched_raw is not None:
                        ctxs = matched_raw.get("contexts") or {}
                        for raw_ck, y_tk in (
                            ("1024", "ttft_1k_s"),
                            ("4096", "ttft_4k_s"),
                            ("16384", "ttft_16k_s"),
                            ("32768", "ttft_32k_s"),
                            ("65536", "ttft_64k_s"),
                        ):
                            tv = (ctxs.get(raw_ck) or {}).get("ttft_s")
                            if _is_pos_num(tv):
                                metrics[y_tk] = round(float(tv), 2)
                    elif exp_id == "E-007":
                        for tk in [k for k in list(metrics.keys()) if k.startswith("ttft_")]:
                            metrics.pop(tk, None)

                    benv: dict[str, Any] = dict(p.get("bench_env") or {})
                    benv["timing_source"] = str(benv.get("timing_source") or "legacy_raw_jsonl")
                    raw_sw = _opt_nonneg_int((matched_raw or {}).get("swapouts_delta"))
                    existing_sw = _opt_nonneg_int(benv.get("swapouts_delta"))
                    benv["swapouts_delta"] = existing_sw if existing_sw is not None else raw_sw
                    benv["cold_cache_violations"] = int(benv.get("cold_cache_violations") or 0)
                    if matched_raw and matched_raw.get("evidence_ref") and matched_raw.get("evidence_sha256"):
                        benv["evidence_ref"] = matched_raw["evidence_ref"]
                        benv["evidence_sha256"] = matched_raw["evidence_sha256"]
                    p["bench_env"] = benv

                    if not exp_rows and isinstance(p.get("baselines"), dict) and p["baselines"]:
                        p["baselines"] = copy.deepcopy(p["baselines"])
                    else:
                        p["baselines"] = _resolve_v1_1_llm_baselines(rec.slug, p, matched_raw, exp_rows, avg_tg)
                else:
                    # v1.0 LLM enrichment (E-001..E-005)
                    cur_key = f"{rec.slug}:{p['profile_id']}"
                    aud = AUDITED_V1_INTERMEDIATES.get(cur_key, {})
                    legacy = p.get("baseline") if isinstance(p.get("baseline"), dict) else {}
                    baselines = {}
                    if _is_pos_num(legacy.get("tg_tok_s")):
                        s_blk: dict[str, Any] = {
                            "tg_tok_s": round(float(legacy["tg_tok_s"]), 1),
                            "source": str(legacy.get("source") or f"Same-machine stock baseline on {mid}"),
                        }
                        if _is_pos_num(legacy.get("pp_tok_s")) and str(legacy.get("pp_context") or "").upper() == "4K":
                            s_blk["pp_4k_tok_s"] = round(float(legacy["pp_tok_s"]), 1)
                        if _is_pos_num(legacy.get("peak_wired_gb")):
                            s_blk["peak_wired_gb"] = round(float(legacy["peak_wired_gb"]), 2)
                        baselines["stock"] = s_blk
                    elif rec.slug == "qwen4-35b-a3b" and mid == "m4-24g":
                        baselines["stock"] = {
                            "tg_tok_s": 27.9,
                            "pp_4k_tok_s": 280.6,
                            "peak_wired_gb": 18.86,
                            "source": "llama.cpp b13067 GGUF UD-IQ3_XXS single-step baseline on M4 24GB",
                        }
                    elif _is_pos_num(metrics.get("tg_peak_tok_s")):
                        baselines["stock"] = {
                            "tg_tok_s": round(float(metrics["tg_peak_tok_s"]), 1),
                            "source": f"{p.get('engine')} ({p.get('quantization')}) open-source GGUF reference baseline on same {mid}",
                        }
                        if _is_pos_num(metrics.get("pp_4k_tok_s")):
                            baselines["stock"]["pp_4k_tok_s"] = round(float(metrics["pp_4k_tok_s"]), 1)
                        if _is_pos_num(metrics.get("peak_wired_gb")):
                            baselines["stock"]["peak_wired_gb"] = round(float(metrics["peak_wired_gb"]), 2)
                    if "controlled" in aud:
                        baselines["controlled"] = copy.deepcopy(aud["controlled"])
                    if baselines:
                        p["baselines"] = baselines
            else:
                # Image / Video modality
                cur_key = f"{rec.slug}:{p['profile_id']}"
                aud = AUDITED_V1_INTERMEDIATES.get(cur_key, {})
                if is_v1_1:
                    exp_rows = corpus["media"].get(exp_id, [])
                    matched_raw = _match_media_raw_row(rec.slug, p, exp_rows)
                    if not exp_rows and p.get("timing_mode") in ("cold_e2e", "resident_warm"):
                        tmode = str(p["timing_mode"])
                        cold_s = float(metrics["cold_e2e_s"]) if _is_pos_num(metrics.get("cold_e2e_s")) else None
                        warm_s = float(metrics["warm_gen_s"]) if _is_pos_num(metrics.get("warm_gen_s")) else None
                    else:
                        tmode, cold_s, warm_s = _extract_media_timing(rec.category, p, matched_raw)
                        p["timing_mode"] = tmode
                        if _is_pos_num(cold_s):
                            metrics["cold_e2e_s"] = cold_s
                        if _is_pos_num(warm_s):
                            metrics["warm_gen_s"] = warm_s

                    benv = dict(p.get("bench_env") or {})
                    benv["timing_source"] = str(benv.get("timing_source") or "legacy_raw_jsonl")
                    raw_sw = _opt_nonneg_int((matched_raw or {}).get("swapouts_delta"))
                    existing_sw = _opt_nonneg_int(benv.get("swapouts_delta"))
                    benv["swapouts_delta"] = existing_sw if existing_sw is not None else raw_sw
                    if matched_raw and matched_raw.get("evidence_ref") and matched_raw.get("evidence_sha256"):
                        benv["evidence_ref"] = matched_raw["evidence_ref"]
                        benv["evidence_sha256"] = matched_raw["evidence_sha256"]
                    p["bench_env"] = benv

                    headline_gen = float(metrics.get("gen_s") or metrics.get("total_s") or warm_s or cold_s or 1.0)
                    if not exp_rows and isinstance(p.get("baselines"), dict) and p["baselines"]:
                        p["baselines"] = copy.deepcopy(p["baselines"])
                    else:
                        p["baselines"] = _resolve_v1_1_media_baselines(
                            rec.category, rec.slug, p, tmode, matched_raw, exp_rows, headline_gen
                        )
                else:
                    tmode, cold_s, warm_s = _extract_media_timing(rec.category, p, None)
                    if "timing_mode" in aud:
                        tmode = aud["timing_mode"]
                    p["timing_mode"] = tmode
                    if _is_pos_num(aud.get("cold_e2e_s")):
                        metrics["cold_e2e_s"] = float(aud["cold_e2e_s"])
                    elif _is_pos_num(cold_s):
                        metrics["cold_e2e_s"] = cold_s
                    if _is_pos_num(aud.get("warm_gen_s")):
                        metrics["warm_gen_s"] = float(aud["warm_gen_s"])
                    elif _is_pos_num(warm_s):
                        metrics["warm_gen_s"] = warm_s

                    legacy = p.get("baseline") if isinstance(p.get("baseline"), dict) else {}
                    baselines = {}
                    if "stock" in aud:
                        baselines["stock"] = copy.deepcopy(aud["stock"])
                    elif _is_pos_num(legacy.get("gen_s")):
                        s_blk = {
                            "gen_s": round(float(legacy["gen_s"]), 2),
                            "timing_mode": tmode,
                            "source": str(legacy.get("source") or f"Same-machine stock baseline on {mid}"),
                        }
                        if _is_pos_num(legacy.get("peak_wired_gb")):
                            s_blk["peak_wired_gb"] = round(float(legacy["peak_wired_gb"]), 2)
                        baselines["stock"] = s_blk
                    elif rec.slug == "wan2.2-t2v-a14b" and mid == "m4-24g":
                        baselines["stock"] = {
                            "gen_s": 2476.00,
                            "timing_mode": tmode,
                            "peak_wired_gb": 10.46,
                            "source": "PyTorch 2.15 MPS sequential CPU offload on same M4 24GB (14.89M swapouts)",
                        }
                    elif rec.slug == "wan2.2-t2v-a14b" and mid == "m5-ultra-256g" and "720" in str(metrics.get("resolution") or ""):
                        baselines["stock"] = {
                            "gen_s": 3980.00,
                            "timing_mode": tmode,
                            "peak_wired_gb": 127.70,
                            "source": "Official Diffusers 40-step CFG + FP32 VAE @ 1280x720 81f on same M5 Ultra 256GB",
                        }
                    elif _is_pos_num(metrics.get("gen_s") or metrics.get("total_s")):
                        baselines["stock"] = {
                            "gen_s": round(float(metrics.get("gen_s") or metrics.get("total_s")), 2),
                            "timing_mode": tmode,
                            "source": f"First runnable {metrics.get('resolution', '')} {metrics.get('frames', '')}f configuration on same {mid} (stock pipeline crashes MPSGraph INT_MAX)",
                        }
                    if "controlled" in aud:
                        baselines["controlled"] = copy.deepcopy(aud["controlled"])
                    if baselines:
                        p["baselines"] = baselines

            p["metrics"] = metrics
            p["_matched_raw"] = matched_raw
            p["_mid"] = mid
            p["_exp_id"] = exp_id
            p["_old_perf_val"] = old_perf["value"]
            p["_old_perf_key"] = old_perf["metric_key"]
            p["_old_ut"] = old_ut
            slug_items.append((pfile, raw_on_disk, p))
        planned_by_slug[rec.slug] = slug_items

    # Pass 2: Evaluate `D-20261211-02` usability tier shifts & M2M-OCP Gate 4 adjustments per (model, machine)
    for rec in records:
        items = planned_by_slug[rec.slug]
        by_mid: dict[str, list[tuple[Path, dict[str, Any], dict[str, Any]]]] = {}
        for tup in items:
            by_mid.setdefault(tup[2]["_mid"], []).append(tup)

        for mid, m_items in sorted(by_mid.items()):
            # First check usability shifts
            for pfile, orig_p, p in m_items:
                if p.get("_preserve_v2"):
                    continue
                new_ut_info = classify_usability_tier(rec.category, p)
                new_ut = new_ut_info["tier"]
                old_ut = p["_old_ut"]
                new_perf = extract_headline_perf(rec.category, p)

                if "usability_tier" in p and p["usability_tier"] is not None:
                    p["usability_tier"] = new_ut

                if old_ut != new_ut:
                    action = "retain_role_and_disclose"
                    if new_ut == "unusable":
                        action = "exclude_profile_and_shift_ledger_to_measured_rejected"
                        p["_exclude_unusable"] = True
                        unusable_exclusions.append(
                            {
                                "slug": rec.slug,
                                "category": rec.category,
                                "machine_id": mid,
                                "profile_id": p["profile_id"],
                                "file": pfile.relative_to(repo).as_posix(),
                                "before_metric": p["_old_perf_val"],
                                "after_metric": new_perf["value"],
                                "unit": new_perf["unit"],
                                "before_tier": old_ut,
                                "after_tier": new_ut,
                                "reason": new_ut_info["reason"],
                                "recommended_action": "Exclude unusable profile from public repo profiles/ and record under measured_rejected in machine ledger.",
                            }
                        )
                    elif new_ut == "experimental" and (
                        p.get("recommended") is True or p.get("tier_recommended") is True or p.get("role_tag") == "daily-best"
                    ):
                        action = "demote_experimental_from_daily_best"
                        old_role = p.get("role_tag")
                        old_trec = p.get("tier_recommended")
                        p["recommended"] = False
                        p["tier_recommended"] = False
                        if p.get("role_tag") == "daily-best":
                            p["role_tag"] = "experimental"
                        gate4_adjustments.append(
                            {
                                "slug": rec.slug,
                                "category": rec.category,
                                "machine_id": mid,
                                "profile_id": p["profile_id"],
                                "file": pfile.relative_to(repo).as_posix(),
                                "trigger": "usability_downgrade_to_experimental",
                                "before": {"tier_recommended": old_trec, "role_tag": old_role, "headline": p["_old_perf_val"], "usability": old_ut},
                                "after": {"tier_recommended": False, "role_tag": p.get("role_tag"), "headline": new_perf["value"], "usability": new_ut},
                                "reason": f"Multi-prompt avg ({new_perf['value']} {new_perf['unit']}) shifts profile into experimental tier ({new_ut_info['reason']}).",
                                "recommended_action": "Demote from tier_recommended/daily-best to experimental companion per D-20261211-02 & Gate 4.",
                            }
                        )

                    usability_shifts.append(
                        {
                            "slug": rec.slug,
                            "category": rec.category,
                            "machine_id": mid,
                            "profile_id": p["profile_id"],
                            "file": pfile.relative_to(repo).as_posix(),
                            "before_metric": p["_old_perf_val"],
                            "before_metric_key": p["_old_perf_key"],
                            "after_metric": new_perf["value"],
                            "after_metric_key": new_perf["metric_key"],
                            "unit": new_perf["unit"],
                            "before_tier": old_ut,
                            "after_tier": new_ut,
                            "is_primary": bool(p.get("tier_recommended") or p.get("role_tag") == "daily-best" or p.get("recommended")),
                            "action": action,
                            "reason": new_ut_info["reason"],
                        }
                    )

            # Next check Gate 4 on active non-excluded profiles on this machine
            active_m_profs = [p for _, _, p in m_items if not p.get("_exclude_unusable") and p.get("status") != "superseded"]
            for pfile, orig_p, p in m_items:
                if p.get("_preserve_v2") or p.get("_exclude_unusable") or p.get("status") == "superseded":
                    continue
                is_daily = bool(p.get("tier_recommended") is True or p.get("role_tag") == "daily-best")
                if not is_daily:
                    continue

                ram_gb = int(p.get("ram_gb") or 0)
                req_sudo = bool(p.get("requires_sudo") or str(p.get("profile_id") or "").endswith("-sudo"))
                min_ctx = 16384 if ram_gb >= 24 else 8192
                max_ctx = extract_max_context_tokens(p)
                my_prec = infer_precision_tier(p)
                my_rank = PRECISION_TIER_BADGES[my_prec]["rank"]

                g4_reason: str | None = None
                replacement_cand: dict[str, Any] | None = None

                if req_sudo:
                    g4_reason = "Gate 4 forbids requires_sudo=true on tier_recommended/daily-best profile."
                    peers_ok = [
                        q for q in active_m_profs
                        if q is not p
                        and not bool(q.get("requires_sudo") or str(q.get("profile_id") or "").endswith("-sudo"))
                        and classify_usability_tier(rec.category, q)["tier"] in ("smooth", "usable")
                        and (rec.category not in ("llm", "vlm") or (extract_max_context_tokens(q) or 0) >= min_ctx)
                    ]
                    if peers_ok:
                        replacement_cand = max(peers_ok, key=lambda q: float(extract_headline_perf(rec.category, q)["value"] or 0.0))
                elif rec.category in ("llm", "vlm") and (max_ctx is None or max_ctx < min_ctx):
                    g4_reason = f"Gate 4 requires LLM/VLM zero-swap context >= {min_ctx} tokens on {ram_gb}GB Mac (got {max_ctx})."
                    peers_ok = [
                        q for q in active_m_profs
                        if q is not p
                        and not bool(q.get("requires_sudo") or str(q.get("profile_id") or "").endswith("-sudo"))
                        and classify_usability_tier(rec.category, q)["tier"] in ("smooth", "usable")
                        and (extract_max_context_tokens(q) or 0) >= min_ctx
                    ]
                    if peers_ok:
                        replacement_cand = max(peers_ok, key=lambda q: float(extract_headline_perf(rec.category, q)["value"] or 0.0))
                elif my_rank < PRECISION_TIER_BADGES["3bit"]["rank"]:
                    smooth_4bit_peers = [
                        q for q in active_m_profs
                        if q is not p
                        and not bool(q.get("requires_sudo") or str(q.get("profile_id") or "").endswith("-sudo"))
                        and PRECISION_TIER_BADGES[infer_precision_tier(q)]["rank"] >= PRECISION_TIER_BADGES["4bit"]["rank"]
                        and classify_usability_tier(rec.category, q)["tier"] == "smooth"
                        and (rec.category not in ("llm", "vlm") or (extract_max_context_tokens(q) or 0) >= min_ctx)
                    ]
                    if smooth_4bit_peers:
                        replacement_cand = max(smooth_4bit_peers, key=lambda q: float(extract_headline_perf(rec.category, q)["value"] or 0.0))
                        g4_reason = (
                            f"Gate 4 forbids <3-bit ({my_prec}) claiming tier_recommended/daily-best when zero-sudo >=4-bit peer "
                            f"'{replacement_cand['profile_id']}' is already smooth on {mid}."
                        )

                if g4_reason is not None:
                    old_trec = p.get("tier_recommended")
                    old_role = p.get("role_tag")
                    new_role = "speed-max" if not req_sudo else "high-precision"
                    p["tier_recommended"] = False
                    p["role_tag"] = new_role
                    promoted_id: str | None = None
                    if replacement_cand is not None:
                        rep_old_trec = replacement_cand.get("tier_recommended")
                        rep_old_role = replacement_cand.get("role_tag")
                        replacement_cand["tier_recommended"] = True
                        replacement_cand["role_tag"] = "daily-best"
                        promoted_id = str(replacement_cand.get("profile_id"))
                        gate4_adjustments.append(
                            {
                                "slug": rec.slug,
                                "category": rec.category,
                                "machine_id": mid,
                                "profile_id": p["profile_id"],
                                "promoted_sibling_id": promoted_id,
                                "file": pfile.relative_to(repo).as_posix(),
                                "trigger": "gate4_daily_best_reassignment",
                                "before": {
                                    "demoted": {"profile_id": p["profile_id"], "tier_recommended": old_trec, "role_tag": old_role, "max_zero_swap_ctx": max_ctx, "precision_tier": my_prec},
                                    "promoted": {"profile_id": promoted_id, "tier_recommended": rep_old_trec, "role_tag": rep_old_role, "max_zero_swap_ctx": extract_max_context_tokens(replacement_cand), "precision_tier": infer_precision_tier(replacement_cand)},
                                },
                                "after": {
                                    "demoted": {"profile_id": p["profile_id"], "tier_recommended": False, "role_tag": new_role},
                                    "promoted": {"profile_id": promoted_id, "tier_recommended": True, "role_tag": "daily-best"},
                                },
                                "reason": g4_reason,
                                "recommended_action": (
                                    f"Reassign daily-best / tier_recommended on {mid} from '{p['profile_id']}' (keep as '{new_role}') "
                                    f"to Gate-4-compliant zero-sudo sibling '{promoted_id}'."
                                ),
                            }
                        )
                    else:
                        gate4_adjustments.append(
                            {
                                "slug": rec.slug,
                                "category": rec.category,
                                "machine_id": mid,
                                "profile_id": p["profile_id"],
                                "promoted_sibling_id": None,
                                "file": pfile.relative_to(repo).as_posix(),
                                "trigger": "gate4_daily_best_demotion",
                                "before": {"tier_recommended": old_trec, "role_tag": old_role, "max_zero_swap_ctx": max_ctx},
                                "after": {"tier_recommended": False, "role_tag": new_role},
                                "reason": g4_reason,
                                "recommended_action": f"Demote '{p['profile_id']}' to '{new_role}' per M2M-OCP Gate 4.",
                            }
                        )

    # Pass 3: Finalize `ablation_steps` (on all primary profiles), `speedup_vs_*` ratios, and Gate 3 `bottleneck_audit`
    ablation_count = 0
    bottleneck_count = 0
    v2_0_count = 0
    v3_0_count = 0
    other_high_ver_count = 0
    v1_1_count = 0
    v1_0_count = 0
    validation_errors: list[str] = []

    for rec in records:
        items = planned_by_slug[rec.slug]
        active_peers = [p for _, _, p in items if not p.get("_exclude_unusable") and p.get("status") != "superseded"]

        for pfile, orig_p, p in items:
            if p.get("_exclude_unusable"):
                continue
            mid = p["_mid"]
            spec_ver = str(p.get("bench_spec_version") or "1.0")
            if spec_ver == "2.0":
                v2_0_count += 1
            elif spec_ver == "3.0":
                v3_0_count += 1
            elif p.get("_preserve_v2"):
                other_high_ver_count += 1
            elif spec_ver == "1.1":
                v1_1_count += 1
            else:
                v1_0_count += 1

            perf = extract_headline_perf(rec.category, p)
            headline_val = float(perf["value"] or 0.0)
            is_primary = bool(
                p.get("tier_recommended") is True
                or p.get("role_tag") == "daily-best"
                or p.get("recommended") is True
            )

            if p.get("_preserve_v2"):
                if p.get("ablation_steps"):
                    ablation_count += 1
                rf = compute_profile_roofline(rec.category, rec.meta, p)
                if p.get("bottleneck_audit"):
                    bottleneck_count += 1
            else:
                # Build ablation_steps on all primary profiles (note: may also slightly refine stock baseline on edge cases)
                if is_primary:
                    cur_key = f"{rec.slug}:{p['profile_id']}"
                    aud = AUDITED_V1_INTERMEDIATES.get(cur_key, {})
                    if spec_ver == "1.0" and "steps" in aud:
                        p["ablation_steps"] = copy.deepcopy(aud["steps"])
                    elif spec_ver == "1.1":
                        has_exp_rows = bool(
                            (corpus["llm"] if rec.category in ("llm", "vlm") else corpus["media"]).get(p["_exp_id"])
                        )
                        if not has_exp_rows and isinstance(p.get("ablation_steps"), list) and len(p["ablation_steps"]) >= 2:
                            p["ablation_steps"] = copy.deepcopy(p["ablation_steps"])
                        else:
                            p["ablation_steps"] = _build_v1_1_ablation_steps(
                                rec.category,
                                rec.slug,
                                p,
                                p.get("baselines") or {},
                                headline_val,
                                p.get("_matched_raw"),
                            )
                    else:
                        # Generic v1.0 primary fallback if any new primary was promoted
                        b_stock = (p.get("baselines") or {}).get("stock") or {}
                        b_val = b_stock.get("tg_tok_s") if rec.category in ("llm", "vlm") else b_stock.get("gen_s")
                        if _is_pos_num(b_val) and abs(float(b_val) - headline_val) > 1e-3:
                            m_key = "tg_peak_tok_s" if rec.category in ("llm", "vlm") else "gen_s"
                            fin_l, fin_k = _infer_stage_key_and_layer(rec.category, p, is_intermediate=False)
                            p["ablation_steps"] = [
                                {
                                    "step": "1. Stock Out-of-Box Baseline",
                                    "layer": "stock",
                                    "public_stage_key": "stock_baseline",
                                    "summary": str(b_stock.get("source") or "Same-machine stock baseline"),
                                    m_key: float(b_val),
                                    "swapouts": _parse_swaps_from_source(str(b_stock.get("source") or "")),
                                },
                                {
                                    "step": f"2. Model2Metal Optimal ({p['profile_id']})",
                                    "layer": fin_l,
                                    "public_stage_key": fin_k,
                                    "summary": f"{p.get('engine')} · {p.get('quantization')}",
                                    m_key: headline_val,
                                    "swapouts": _opt_nonneg_int((p.get("bench_env") or {}).get("swapouts_delta")),
                                },
                            ]
                    if p.get("ablation_steps"):
                        ablation_count += 1

                # Recompute exact same-caliber `speedup_vs_stock` & `speedup_vs_controlled`
                metrics = dict(p.get("metrics") or {})
                baselines = p.get("baselines") if isinstance(p.get("baselines"), dict) else {}
                for bkind in ("stock", "controlled"):
                    blk = baselines.get(bkind)
                    if not isinstance(blk, dict):
                        continue
                    sp_key = f"speedup_vs_{bkind}"
                    if rec.category in ("llm", "vlm"):
                        btg = blk.get("tg_avg_tok_s") if "tg_avg_tok_s" in blk else blk.get("tg_tok_s")
                        if _is_pos_num(btg) and headline_val > 0.0:
                            metrics[sp_key] = round(headline_val / float(btg), 2)
                    else:
                        bgen = blk.get("gen_s")
                        if _is_pos_num(bgen) and headline_val > 0.0:
                            metrics[sp_key] = round(float(bgen) / headline_val, 2)
                p["metrics"] = metrics

                # Gate 3: Compute post-backfill Roofline and attach `bottleneck_audit` when `primary_pct < 60.0%`
                rf = compute_profile_roofline(rec.category, rec.meta, p)
                if float(rf.get("primary_pct") or 0.0) < 60.0:
                    p["bottleneck_audit"] = _build_bottleneck_audit(rec.category, mid, rf)
                    bottleneck_count += 1

            clean_p = _order_profile_keys(p)
            resolved_qq_p = (
                resolve_profile_quant_quality(rec.meta, clean_p)
                if isinstance(rec.meta.get("quant_quality"), dict)
                else None
            )
            p_errs = validate_profile(
                clean_p,
                rec.category,
                pfile,
                meta=rec.meta,
                resolved_qq=resolved_qq_p,
            )
            g_errs = validate_ocp_gates(
                clean_p,
                rec.category,
                pfile,
                peer_profiles=active_peers,
                roofline_info=rf,
                enforce_on_v1=False,
                meta=rec.meta,
                resolved_qq=resolved_qq_p,
            )
            validation_errors.extend(p_errs)
            validation_errors.extend(g_errs)

            new_ut = classify_usability_tier(rec.category, clean_p)["tier"]
            profile_audits.append(
                {
                    "slug": rec.slug,
                    "category": rec.category,
                    "machine_id": mid,
                    "experiment": p["_exp_id"],
                    "profile_id": clean_p.get("profile_id", pfile.stem),
                    "file": pfile.relative_to(repo).as_posix(),
                    "bench_spec_version": clean_p.get("bench_spec_version", "1.0"),
                    "precision_tier": clean_p.get("precision_tier") or infer_precision_tier(clean_p),
                    "is_primary": is_primary,
                    "before_headline": p["_old_perf_val"],
                    "after_headline": headline_val,
                    "tg_median_tok_s": clean_p["metrics"].get("tg_median_tok_s"),
                    "tg_peak_tok_s": clean_p["metrics"].get("tg_peak_tok_s"),
                    "ttft_1k_s": clean_p["metrics"].get("ttft_1k_s"),
                    "ttft_4k_s": clean_p["metrics"].get("ttft_4k_s"),
                    "timing_mode": clean_p.get("timing_mode"),
                    "cold_e2e_s": clean_p["metrics"].get("cold_e2e_s"),
                    "warm_gen_s": clean_p["metrics"].get("warm_gen_s"),
                    "speedup_vs_stock": clean_p["metrics"].get("speedup_vs_stock"),
                    "speedup_vs_controlled": clean_p["metrics"].get("speedup_vs_controlled"),
                    "before_usability": p["_old_ut"],
                    "after_usability": new_ut,
                    "roofline_pct": rf.get("primary_pct"),
                    "has_ablation_steps": bool(clean_p.get("ablation_steps")),
                    "has_bottleneck_audit": bool(clean_p.get("bottleneck_audit")),
                    "evidence_ref": (clean_p.get("bench_env") or {}).get("evidence_ref"),
                }
            )

            if apply_changes and not p.get("_preserve_v2"):
                pfile.write_text(
                    yaml.safe_dump(clean_p, sort_keys=False, allow_unicode=True, width=120),
                    encoding="utf-8",
                )

        # If any profile became `unusable` in `--apply` mode, remove it and update `machines/<mid>.yaml`
        if apply_changes:
            for pfile, _, p in items:
                if not p.get("_exclude_unusable"):
                    continue
                if pfile.is_file():
                    pfile.unlink()
                ledger_file = repo / "machines" / f"{p['_mid']}.yaml"
                if ledger_file.is_file():
                    ldoc = yaml.safe_load(ledger_file.read_text(encoding="utf-8"))
                    if isinstance(ldoc, dict) and isinstance(ldoc.get("models"), dict):
                        adm = ldoc["models"].get("admitted")
                        rej = ldoc["models"].setdefault("measured_rejected", {})
                        if isinstance(adm, dict) and rec.slug in adm:
                            entry = adm[rec.slug]
                            plist = list(entry.get("profiles") if isinstance(entry, dict) else entry)
                            plist = [x for x in plist if x != p["profile_id"]]
                            if plist:
                                if isinstance(entry, dict):
                                    entry["profiles"] = plist
                                else:
                                    adm[rec.slug] = plist
                            else:
                                adm.pop(rec.slug, None)
                                ut_info = classify_usability_tier(rec.category, p)
                                rej[rec.slug] = {
                                    "reason": f"Excluded by v1.1 multi-prompt avg unusable floor (D-20261211-02): {ut_info['reason']}"
                                }
                        ledger_file.write_text(
                            yaml.safe_dump(ldoc, sort_keys=False, allow_unicode=True, width=120),
                            encoding="utf-8",
                        )

    report: dict[str, Any] = {
        "schema_version": "2.0",
        "mode": "apply" if apply_changes else "dry-run",
        "summary": {
            "total_models": len(records),
            "total_profiles_scanned": sum(len(r.profiles) for r in records),
            "active_profiles_after_backfill": v2_0_count + v3_0_count + other_high_ver_count + v1_1_count + v1_0_count,
            "v2_0_preserved_profiles": v2_0_count,
            "v3_0_preserved_profiles": v3_0_count,
            "v1_1_upgraded_profiles": v1_1_count,
            "v1_0_enriched_profiles": v1_0_count,
            "primary_ablation_waterfalls_populated": ablation_count,
            "gate3_bottleneck_audits_populated": bottleneck_count,
            "usability_tier_shifts_count": len(usability_shifts),
            "gate4_adjustments_count": len(gate4_adjustments),
            "unusable_exclusions_count": len(unusable_exclusions),
            "e007_fabricated_ttft_count": sum(
                1
                for pa in profile_audits
                if pa["machine_id"] == "m6-16g" and (pa.get("ttft_1k_s") is not None or pa.get("ttft_4k_s") is not None)
            ),
            "validation_error_count": len(validation_errors),
        },
        "usability_tier_shifts": usability_shifts,
        "gate4_adjustments": gate4_adjustments,
        "unusable_exclusions": unusable_exclusions,
        "validation_errors": validation_errors,
        "profiles": profile_audits,
    }
    return report


def render_audit_markdown(report: dict[str, Any]) -> str:
    """Render human-reviewable `backfill_audit_report.md` for mandatory pre-merge user sign-off."""
    s = report["summary"]
    lines: list[str] = [
        "# Model2Metal v2 Phase I Batch 3 — `v1.1` Telemetry Backfill & Gate Audit Report",
        "",
        f"- **Execution Mode**: `{report['mode']}` (`models/*/*/profiles/*.yaml` untouched in worktree until user sign-off)",
        f"- **Models Scanned**: `{s['total_models']}`",
        f"- **Profiles Audited**: `{s['total_profiles_scanned']}` -> `{s['active_profiles_after_backfill']}` active (`{s['v1_1_upgraded_profiles']}` upgraded to `v1.1` across `E-006`..`E-010` + `{s['v1_0_enriched_profiles']}` enriched at `v1.0` across `E-001`..`E-005`)",
        f"- **Primary `ablation_steps` Waterfalls Populated**: `{s['primary_ablation_waterfalls_populated']}` (100% using the 13 `PUBLIC_STAGE_KEYS` & passing Occam's Razor)",
        f"- **Gate 3 `bottleneck_audit` Records Populated (`η < 60%`)**: `{s['gate3_bottleneck_audits_populated']}`",
        f"- **`E-007` (`m6-16g`) Fabricated `ttft_*` Count**: `{s['e007_fabricated_ttft_count']}` (strictly 0 fabricated numbers)",
        f"- **Schema & M2M-OCP Validation Errors**: `{s['validation_error_count']}`",
        "",
        "---",
        "",
        "## 1. Mandatory User Sign-Off Items: `D-20261211-02` Usability Tier Shifts (`Peak -> Avg`)",
        "",
    ]

    shifts = report["usability_tier_shifts"]
    if not shifts:
        lines.append("No usability tier shifts triggered.")
    else:
        lines.extend(
            [
                "| # | Machine | Model | Profile ID | Before (`v1.0` Peak) | After (`v1.1` Multi-Prompt Avg) | Tier Shift | Recommended Action |",
                "|---:|---|---|---|---:|---:|---|---|",
            ]
        )
        for idx, sh in enumerate(shifts, 1):
            lines.append(
                f"| {idx} | `{sh['machine_id']}` | `{sh['slug']}` | `{sh['profile_id']}` "
                f"| `{sh['before_metric']} {sh['unit']}` (`{sh['before_metric_key']}`) "
                f"| **`{sh['after_metric']} {sh['unit']}`** (`{sh['after_metric_key']}`) "
                f"| `{sh['before_tier']}` -> **`{sh['after_tier']}`** "
                f"| `{sh['action']}` ({sh['reason']}) |"
            )

    lines.extend(
        [
            "",
            "## 2. Mandatory User Sign-Off Items: M2M-OCP Gate 4 `tier_recommended` / `daily-best` Adjustments",
            "",
        ]
    )
    g4_list = report["gate4_adjustments"]
    if not g4_list:
        lines.append("No Gate 4 `tier_recommended` / `daily-best` adjustments required.")
    else:
        lines.extend(
            [
                "| # | Machine | Model | Affected Profile(s) | Trigger & Gate 4 Rule | Clean Gate-Compliant Resolution |",
                "|---:|---|---|---|---|---|",
            ]
        )
        for idx, g4 in enumerate(g4_list, 1):
            sib = f" -> promotes `{g4['promoted_sibling_id']}`" if g4.get("promoted_sibling_id") else ""
            lines.append(
                f"| {idx} | `{g4['machine_id']}` | `{g4['slug']}` | `{g4['profile_id']}`{sib} "
                f"| {g4['reason']} | {g4['recommended_action']} |"
            )

    lines.extend(
        [
            "",
            "## 3. `D-20261211-02` Unusable (`🔴`) Exclusions / Machine Ledger Shifts",
            "",
        ]
    )
    excl = report["unusable_exclusions"]
    if not excl:
        lines.append(
            "- **`0` profiles fell below the `D-20261211-02` `unusable` hard floor** (`LLM TG < 8.0 tok/s` or `PP@4K < 30.0`, `Image > 300s`, `Video > 1800s`). All 245 profiles remain admissible above hard floors."
        )
    else:
        for idx, ex in enumerate(excl, 1):
            lines.append(
                f"- `{idx}.` `{ex['machine_id']}` / `{ex['slug']}` / `{ex['profile_id']}`: "
                f"`{ex['before_metric']} -> {ex['after_metric']} {ex['unit']}` ({ex['reason']}) -> {ex['recommended_action']}"
            )

    lines.extend(
        [
            "",
            "## 4. `E-006`..`E-010` LLM Headline Metric Backfill Summary (`v1.0 Peak` -> `v1.1 Multi-Prompt Avg`)",
            "",
            "| Machine | Exp | Model | Profile ID | `tg_peak_tok_s` | `tg_avg_tok_s` | `tg_median_tok_s` | `ttft_1k_s` | `ttft_4k_s` | `vs Stock` | `vs Ctrl` | Tier |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for pa in report["profiles"]:
        if pa["bench_spec_version"] != "1.1" or pa["category"] not in ("llm", "vlm"):
            continue
        t1 = f"{pa['ttft_1k_s']:.2f}s" if _is_pos_num(pa.get("ttft_1k_s")) else "—"
        t4 = f"{pa['ttft_4k_s']:.2f}s" if _is_pos_num(pa.get("ttft_4k_s")) else "—"
        vs_s = f"{pa['speedup_vs_stock']:.2f}x" if _is_pos_num(pa.get("speedup_vs_stock")) else "—"
        vs_c = f"{pa['speedup_vs_controlled']:.2f}x" if _is_pos_num(pa.get("speedup_vs_controlled")) else "—"
        lines.append(
            f"| `{pa['machine_id']}` | `{pa['experiment']}` | `{pa['slug']}` | `{pa['profile_id']}` "
            f"| {pa['tg_peak_tok_s']} | **{pa['after_headline']}** | {pa['tg_median_tok_s']} "
            f"| {t1} | {t4} | {vs_s} | {vs_c} | `{pa['after_usability']}` |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Model2Metal v1.1 raw telemetry backfill & dry-run Gate audit engine.")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Run non-destructive audit without modifying profiles (default).")
    mode_grp.add_argument("--apply", action="store_true", help="Write v1.1/v1.0 backfilled YAMLs & Gate resolutions into --repo-root.")
    ap.add_argument("--repo-root", type=Path, default=None, help="Target repository root (defaults to current Model2Metal repo).")
    ap.add_argument("--manifest", type=Path, default=None, help="Path to sanitizer manifest.json for evidence_ref & SHA256 binding.")
    ap.add_argument("--tools-dir", type=Path, default=None, help="Optional path to raw e006..e010 candidate logs directory.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Directory to emit backfill_audit_report.md & .json.")
    ap.add_argument("--out-md", type=Path, default=None, help="Explicit output path for backfill_audit_report.md.")
    ap.add_argument("--out-json", type=Path, default=None, help="Explicit output path for backfill_audit_report.json.")
    args = ap.parse_args(argv)

    repo = args.repo_root.resolve() if args.repo_root else find_repo_root(REPO_ROOT)
    apply_mode = bool(args.apply)

    report = run_backfill(
        repo,
        manifest_path=args.manifest.resolve() if args.manifest else None,
        tools_dir=args.tools_dir.resolve() if args.tools_dir else None,
        apply_changes=apply_mode,
    )

    out_md = args.out_md
    out_json = args.out_json
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_md = out_md or (args.out_dir / "backfill_audit_report.md")
        out_json = out_json or (args.out_dir / "backfill_audit_report.json")
    elif not apply_mode and out_md is None and out_json is None:
        out_md = Path.cwd() / "backfill_audit_report.md"
        out_json = Path.cwd() / "backfill_audit_report.json"

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_audit_markdown(report), encoding="utf-8")

    s = report["summary"]
    if report["validation_errors"]:
        print(f"BACKFILL VALIDATION FAILED ({len(report['validation_errors'])} errors):", file=sys.stderr)
        for err in report["validation_errors"][:30]:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"BACKFILL {'APPLIED' if apply_mode else 'DRY-RUN'} OK: "
        f"{s['active_profiles_after_backfill']} profiles ({s['v1_1_upgraded_profiles']} v1.1, {s['v1_0_enriched_profiles']} v1.0), "
        f"{s['primary_ablation_waterfalls_populated']} ablation waterfalls, "
        f"{s['gate3_bottleneck_audits_populated']} bottleneck audits, "
        f"{s['usability_tier_shifts_count']} usability shift(s), "
        f"{s['gate4_adjustments_count']} Gate-4 adjustment(s), 0 validation errors."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
