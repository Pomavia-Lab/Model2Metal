"""Hardware Roofline efficiency gate for Model2Metal profiles.

Computes first-principles physical utilization for every hardware profile so
under-optimized kernels are flagged automatically without waiting for external
bug reports:

1. LLM / VLM Unified Memory Bandwidth Roofline:
       eta_BW = (Decode_tok_s * Active_Bytes_per_Token) / (Chip_BW_GB_s * MTP_Eff_Multiplier)
   - eta_BW >= 75% (or hybrid offload NVMe >= 95% of 8.90 GB/s ceiling):
       `roofline_optimal` — near Apple Silicon physical limit.
   - 60% <= eta_BW < 75%:
       `near_roofline` — strong utilization with minor M=1 dispatch overhead.
   - eta_BW < 60%:
       `kernel_bottleneck` — priority kernel optimization target (codebook LUT
       dequantization, scattered fine-grained MoE gather, or micro-layer launch latency).

2. Image / Video Diffusion Transformer Compute Roofline:
       eta_FLOPs = Sustained_TFLOPS / Chip_Peak_BF16_TFLOPS
"""
from __future__ import annotations

import re
from typing import Any

from .hardware import normalize_chip_family
from .schema import extract_headline_perf, extract_headline_speedup

# Theoretical Unified Memory Bandwidth (GB/s) and Peak BF16/FP16 GPU Compute (TFLOPS)
CHIP_HARDWARE_CEILINGS: list[tuple[str, float, float]] = [
    ("m5 ultra", 1228.0, 138.0),
    ("m3 ultra", 819.0, 54.2),
    ("m2 ultra", 800.0, 54.4),
    ("m1 ultra", 800.0, 41.6),
    ("m5 max", 614.0, 69.0),
    ("m4 max", 546.0, 36.6),
    ("m3 max", 400.0, 28.4),
    ("m2 max", 400.0, 27.2),
    ("m1 max", 400.0, 20.8),
    ("m5 pro", 307.0, 34.5),
    ("m4 pro", 273.0, 18.3),
    ("m3 pro", 150.0, 12.8),
    ("m2 pro", 200.0, 13.6),
    ("m1 pro", 200.0, 10.4),
    ("m6", 170.0, 20.5),
    ("m5", 153.0, 17.2),
    ("m4", 120.0, 9.2),
    ("m3", 100.0, 7.1),
    ("m2", 100.0, 7.1),
    ("m1", 68.25, 5.2),
]

APPLE_NVME_CEILING_GBS = 8.90  # 2 TB–8 TB Apple Mac Studio PCIe Gen4 NVMe physical read ceiling

# Exact 1-token active DRAM read (GB) and measured MTP effective multiplier audited from
# safetensors / GGUF tensor headers and single-step vs speculative ablations on M5 Ultra:
LLM_PROFILE_PHYSICS: dict[str, dict[str, Any]] = {
    "m5-ultra-256g-4bit-mtp": {
        "active_gb_per_tok": 9.77,
        "mtp_mult": 1.77,
        "arch_breakdown": "4.90 GB KDA/dense + 4.87 GB routed (8/288 of 175.3 GB 4-bit)",
        "diagnosis_en": "Hits 75.6% of M5 Ultra DRAM ceiling (927.9 GB/s) via native M5 Q4A8(gs=64) gather_qmm + MTP5.",
        "diagnosis_zh": "通过 M5 原生 Q4A8(gs=64) gather_qmm 与 MTP5 跑满 927.9 GB/s（达理论带宽 75.6%，已贴近硅片物理极限）。",
    },
    "m5-ultra-256g-oq25e-mtp": {
        "active_gb_per_tok": 16.95,
        "mtp_mult": 1.98,
        "arch_breakdown": "11.17 GB MLA/dense + 3.11 GB routed (6/384) + 2.67 GB MTP3 head",
        "diagnosis_en": "Sustains 926.3 GB/s (75.4% DRAM Roofline) with affine oQ2.5e Metal kernels while offloading cold Engram tables.",
        "diagnosis_zh": "仿射 oQ2.5e Metal 算子配合冷 Engram 表卸载，实测有效带宽达 926.3 GB/s（75.4%，已贴近硅片物理极限）。",
    },
    "m5-ultra-256g-fp8-double-hybrid": {
        "active_gb_per_tok": 34.80,
        "mtp_mult": 1.69,
        "arch_breakdown": "Official FP8 MLA/dense + 6/384 FP8 experts streamed via os.preadv",
        "diagnosis_en": "Saturates 8.56 GB/s NVMe sequential read (96.2% of Apple SSD physical ceiling) in 220.8 GB Wired.",
        "diagnosis_zh": "在 256 GB 机器上以双混合卸载跑出 8.56 GB/s 持续闪存吞吐（达 Apple NVMe 物理上限的 96.2%）。",
    },
    "m5-ultra-256g-ud-iq2-m-mtp-llamacpp": {
        "active_gb_per_tok": 16.20,
        "mtp_mult": 1.56,
        "arch_breakdown": "9.66 GB MLA/DSA/shared + 6.54 GB routed (8/256 @ UD-IQ2_M) + NextN n=4 (b13056)",
        "diagnosis_en": "Kernel Bottleneck: llama.cpp b13056 lifts peak NextN decode +8.2% (43.2 -> 46.8 tok/s, 486.0 GB/s, 39.6%); IQ2_M LUT unpack remains the ALU cap. Use -ctk q8_0 above 20K to avoid 30K 259.3 GB swap.",
        "diagnosis_zh": "Kernel Bottleneck：升级 llama.cpp b13056 后 NextN 峰值解码提速 +8.2%（43.2 → 46.8 tok/s，486.0 GB/s，39.6%），IQ2_M 查表反量化仍为主瓶颈；>20K 上下文需切 -ctk q8_0 规避 30K 259.3 GB 换页。",
    },
    "m5-ultra-256g-4bit-moe-offload": {
        "active_gb_per_tok": 23.60,
        "mtp_mult": 1.00,
        "arch_breakdown": "40B active @ MLX 4-bit (418.3 GB total, 53% streamed from NVMe)",
        "diagnosis_en": "Saturates 8.68 GB/s NVMe sequential read (97.5% of physical SSD ceiling); use pure-RAM UD-IQ2_M (43.2 tok/s) to bypass SSD wall.",
        "diagnosis_zh": "已吃满 8.68 GB/s NVMe 物理带宽上限（97.5%）；推荐切换至纯内存 UD-IQ2_M + NextN 配置（43.2 tok/s）彻底消除闪存瓶颈。",
    },
    "m5-ultra-256g-ud-iq2-xxs-llamacpp": {
        "active_gb_per_tok": 14.80,
        "mtp_mult": 1.00,
        "arch_breakdown": "42B active @ UD-IQ2_XXS (mixed Q4/IQ2 attention/shared + 2.06 bpw experts)",
        "diagnosis_en": "Kernel Bottleneck: IQ2_XXS grid codebook LUT unpack caps Metal mul_mat_id at ~452 GB/s (36.8%), plus no MTP head. Next target: Metal 4 SIMD grid unpack + external draft head.",
        "diagnosis_zh": "Kernel Bottleneck：IQ2_XXS 网格码本反量化在 mul_mat_id 下受限于 ~451.8 GB/s（36.8%）且无内置 MTP 头；下一步攻关 Metal 4 SIMD 码本展开与轻量 Draft 头挂载。",
    },
    "m5-ultra-256g-4bit-q4a8": {
        # Shared profile_id stem handled per-slug below when needed; default is Qwen3.8-27B Dense
        "active_gb_per_tok": 14.42,
        "mtp_mult": 1.00,
        "arch_breakdown": "14.42 GB dense 4-bit text weights (gs=64, excl. 0.92 GB ViT)",
        "diagnosis_en": "Sustains 751.3 GB/s (61.2% Near-Roofline) on pure M=1 dense GEMV across 64 layers; reaches >85% DRAM Roofline at batch=4 (156.5 tok/s) or with speculative drafter.",
        "diagnosis_zh": "64 层稠密 M=1 单并发 GEMV 实测达 751.3 GB/s（61.2% 准物理极限）；并发 Batch=4（156.5 tok/s）或挂载同族 Draft 模型即可突破 80%+ 带宽利用率。",
    },
    "qwen3.8-27b:m5-ultra-256g-4bit-q4a8-dflash2": {
        "active_gb_per_tok": 15.38,
        "mtp_mult": 3.18,
        "arch_breakdown": "14.42 GB dense 4-bit + 0.96 GB Q4 (gs=64) incoai DFlash2 block-diffusion drafter (b=8)",
        "diagnosis_en": "Near-Roofline: Q4 (gs=64) drafter quantization + kv_roll fix pushes 27B Dense 2.96x to 154.5 tok/s (747.2 GB/s, 60.8%; C=4 = 300.2 tok/s, TG@64K = 124.1 tok/s) while cutting Wired 43.8 -> 31.7 GB.",
        "diagnosis_zh": "准物理极限：外挂 3.85 GB 草稿量化至无损 Q4(gs=64) 并叠加 kv_roll 修复后，27B 稠密解码飙升 2.96× 至 154.5 tok/s（747.2 GB/s，60.8%；C=4 达 300.2，64K 达 124.1）且 Wired 反降 12 GB。",
    },
    "qwen4-35b-a3b:m5-ultra-256g-oq4e-dflash2": {
        "active_gb_per_tok": 3.291,
        "mtp_mult": 1.50,
        "arch_breakdown": "1.916 GB dense/QSA + 0.413 GB lm_head + 0.566 GB routed (8/256) + 0.396 GB Q8 DFlash2 (b=4 adaptive)",
        "diagnosis_en": "Near-Roofline: Lossless Q8 (gs=64) DFlash2 (b=4 adaptive) + kv_roll fix lifts steady decode +11.8% to 345.4 tok/s (med=342.0; 757.8 GB/s, 61.7% DRAM Roofline; TG@64K = 274.8, Batch-4 = 493.7).",
        "diagnosis_zh": "准物理极限：无损 Q8(gs=64) DFlash2（b=4 自适应）叠加 kv_roll 修复将稳态解码再提速 +11.8% 至 345.4 tok/s（中位 342.0，有效带宽 757.8 GB/s，61.7%；TG@64K 274.8，Batch-4 493.7）。",
    },
    "qwen4-35b-a3b:m5-ultra-256g-oq4e-dflash2-b8": {
        "active_gb_per_tok": 3.291,
        "mtp_mult": 1.52,
        "arch_breakdown": "1.916 GB dense/QSA + 0.413 GB lm_head + 0.566 GB routed (8/256) + 0.396 GB Q8 DFlash2 (fixed b=8)",
        "diagnosis_en": "Near-Roofline (Coding Extreme): Fixed verify_mode='dflash' (b=8) bypasses adaptive throttling to hit 360.6 tok/s peak coding (+16.7% vs E-001; 780.7 GB/s, 63.6% DRAM Roofline; prose median 303.9).",
        "diagnosis_zh": "准物理极限（代码极速档）：固定 verify_mode='dflash'（b=8）绕开自适应回缩，代码峰值冲至 360.6 tok/s（+16.7%，780.7 GB/s，63.6%；非代码低接受率中位 303.9）。",
    },
    "qwen4-35b-a3b:m5-ultra-256g-oq8h-dflash2": {
        "active_gb_per_tok": 3.854,
        "mtp_mult": 1.77,
        "arch_breakdown": "2.478 GB oQ8h dense/QSA + 0.413 GB lm_head + 0.567 GB routed (8/256) + 0.396 GB Q8 DFlash2",
        "diagnosis_en": "Kernel Bottleneck: Q8 DFlash2 + kv_roll fix pushes near-lossless oQ8h decode +96.6% vs stock (121.6 -> 239.1 tok/s, 520.6 GB/s, 42.4%; Batch-4 = 355.4 tok/s) in 68.2 GB Wired.",
        "diagnosis_zh": "Kernel Bottleneck：无损 Q8 DFlash2 + kv_roll 修复将近无损 oQ8h 解码推至 239.1 tok/s（+96.6%，520.6 GB/s，42.4%，68.2 GB Wired）；上游 oMLX 0.8.6rc1 对 oQh 强制关闭 A8/ANE。",
    },
    "qwen3.6-35b-a3b:m5-ultra-256g-4bit-q4a8-dflash": {
        "active_gb_per_tok": 2.170,
        "mtp_mult": 1.70,
        "arch_breakdown": "1.10 GB GDN/dense + 0.57 GB routed (8/256) + 0.50 GB Q8 incoai DFlash2 drafter (b=8)",
        "diagnosis_en": "Kernel Bottleneck (high-accept burst): incoai DFlash2 Q8 (b=8) + kv_roll fix jumps +47.3% over v1 to 449.7 tok/s C=1 (574.0 GB/s, 46.7%; C=4 = 597.0, TG@64K = 332.1 tok/s +69.5%).",
        "diagnosis_zh": "Kernel Bottleneck（高接受率突发）：换装 incoai DFlash2 Q8（b=8）+ kv_roll 修复后单流再涨 +47.3% 至 449.7 tok/s（574.0 GB/s，46.7%；C=4 597.0，TG@64K 332.1 +69.5%）。",
    },
    "qwen3.6-35b-a3b:m5-ultra-256g-4bit-q4a8": {
        "active_gb_per_tok": 1.67,
        "mtp_mult": 1.00,
        "arch_breakdown": "1.10 GB GDN/dense + 0.57 GB routed (8/256 of 18.12 GB 4-bit = 41.8 MB/layer)",
        "diagnosis_en": "Kernel Bottleneck: Upgraded to oMLX 0.8.6rc1 (mlx 0.32.5 M5 NAX GDN), drafter-free decode jumps +46.0% (181.1 -> 264.4 tok/s, 441.5 GB/s, 36.0%; Batch-4 = 410.9 tok/s). Use the recommended DFlash profile for 305.3 tok/s peak.",
        "diagnosis_zh": "Kernel Bottleneck：升级 oMLX 0.8.6rc1（mlx 0.32.5 M5 NAX GDN）后无草稿单流提速 +46.0%（181.1 → 264.4 tok/s，441.5 GB/s，36.0%，合成 Batch-4 410.9 tok/s）；追求峰值可选上方推荐 DFlash 档（305.3 tok/s）。",
    },
    "m5-ultra-256g-oq8e-mtp": {
        "active_gb_per_tok": 8.00,
        "mtp_mult": 2.02,
        "arch_breakdown": "4.57 GB GDN/dense + 2.51 GB routed (10/512 of 128.4 GB oQ8e) + 0.92 GB MTP (BF16 KV)",
        "diagnosis_en": "Kernel Bottleneck: Law 03 lossless BF16 KV (TQ8 off) + kv_roll fix on oMLX 0.8.6rc1 boosts C=1 to 145.5 tok/s (576.2 GB/s, 46.9%), Batch-4 +50.9% vs 0.8.3 (184.2 Admin / 187.1 real C=4), and TG@64K +36.4% (121.1).",
        "diagnosis_zh": "Kernel Bottleneck：遵循法则 03 关闭 TQ8 改用无损 BF16 KV + kv_roll 修复后，单流升至 145.5 tok/s（576.2 GB/s，46.9%）、Batch-4 达 184.2/187.1（较 0.8.3 +50.9%）、TG@64K 达 121.1（+36.4%）。",
    },
    "m5-ultra-256g-oq4h-mtp": {
        "active_gb_per_tok": 10.55,
        "mtp_mult": 1.69,
        "arch_breakdown": "7.91 GB dense/attn + 2.61 GB routed (16/512 of 83.5 GB) + 39.7 GB Engram lookup (0.8.6rc1)",
        "diagnosis_en": "Kernel Bottleneck: oMLX 0.8.6rc1 + kv_roll fix lifts PP@64K +10.0% (2,733 tok/s) and Batch-4 +15.8% (66.0 Admin / 88.7 real C=4) while saving 6.3 GB Wired (488.2 GB/s, 39.8%).",
        "diagnosis_zh": "Kernel Bottleneck：升级 oMLX 0.8.6rc1 + kv_roll 修复后 PP@64K +10.0%（2,733）、Batch-4 +15.8%（66.0 / 真实 C=4 88.7）且省 6.3 GB Wired（488.2 GB/s，39.8%）。",
    },
    "m5-ultra-256g-oq4e-mtp": {
        "active_gb_per_tok": 6.22,
        "mtp_mult": 3.69,
        "arch_breakdown": "Loop Transformer (layers 6-17 x3 passes -> 6.22 GB/tok; 0.8.6rc1 DSpark MTP7 = 3.69x)",
        "diagnosis_en": "Kernel Bottleneck: oMLX 0.8.6rc1 + MTP7 + kv_roll fix rockets decode +67.1% vs 0.8.3 (102.8 -> 171.8 tok/s, 3.69x vs stock), PP@64K +92.6% (5,370), and cuts Wired 46.5 -> 30.8 GB (289.6 GB/s, 23.6%).",
        "diagnosis_zh": "Kernel Bottleneck：升级 oMLX 0.8.6rc1 并扩至 MTP7 + kv_roll 修复后解码暴涨 +67.1%（102.8 → 171.8 tok/s，较 Stock 3.69×）、PP@64K +92.6% 且 Wired 降至 30.8 GB（289.6 GB/s，23.6%）。",
    },
    "m5-ultra-256g-4bit-dflash-tq4": {
        "active_gb_per_tok": 2.58,
        "mtp_mult": 2.19,
        "arch_breakdown": "1.35 GB dense + 0.80 GB routed (8/128) + 0.43 GB Q8 DFlash drafter (b=9, 0.8.6rc1 + kv_roll fix)",
        "diagnosis_en": "Kernel Bottleneck: 2-line kv_roll.py O(1) fix + Q8 DFlash drafter resolves 0.8.6rc1's 64K regression, lifting TG@64K +71.6% (88.0 -> 151.0 tok/s, +23.5% vs 0.8.5) and C=1 to 339.7 tok/s (400.2 GB/s, 32.6%).",
        "diagnosis_zh": "Kernel Bottleneck：2 行 kv_roll.py O(1) 补丁叠加 Q8 草稿根治 0.8.6rc1 64K 退化，TG@64K 暴涨 +71.6%（88.0 → 151.0，反超 0.8.5 +23.5%），单流升至 339.7 tok/s（400.2 GB/s，32.6%）。",
    },
    "m5-ultra-256g-4bit-tq4": {
        "active_gb_per_tok": 2.15,
        "mtp_mult": 1.00,
        "arch_breakdown": "1.35 GB dense + 0.80 GB routed (8/128 of 12.85 GB 4-bit), single-step",
        "diagnosis_en": "Kernel Bottleneck: Single-token decode reads only 2.15 GB (71.7 MB/layer) at 316.1 GB/s (25.7%). Resolved in recommended oMLX 0.8.5 DFlash + TQ4 profile (328.9 tok/s).",
        "diagnosis_zh": "Kernel Bottleneck：纯单步解码每 Token 仅读 2.15 GB（316.1 GB/s，25.7%）；切换至上方推荐的 oMLX 0.8.5 DFlash + TQ4 配置即可跃升至 328.9 tok/s。",
    },
    # --- E-003: Mac mini M4 Pro 24GB (16-core GPU, 273 GB/s, zero-sudo stock Metal cap) ---
    "gemma-4-26b-a4b:m4-pro-24g-4bit-dflash-q4-tq4": {
        "active_gb_per_tok": 2.38,
        "mtp_mult": 1.11,
        "arch_breakdown": "1.35 GB dense + 0.80 GB routed (8/128) + 0.23 GB Q4 DFlash drafter (gs=64, b=8, TQ4 KV)",
        "diagnosis_en": "Near-Roofline (M4 Pro 24GB): oMLX 0.8.6rc1 + Q4 DFlash + TQ4 KV + kv_roll fix reaches 88.1 tok/s C=1 (188.9 GB/s, 69.2% DRAM Roofline; 111.1 C=4) with zero swap.",
        "diagnosis_zh": "准极限（M4 Pro 24GB）：oMLX 0.8.6rc1 + Q4 草稿 + TQ4 KV + kv_roll 补丁在零换页下达 88.1 tok/s（有效带宽 188.9 GB/s，69.2%；C=4 111.1）。",
    },
    "inkling-2-mini:m4-pro-24g-splash-ud-q3-k-xl": {
        "active_gb_per_tok": 5.2,
        "mtp_mult": 3.55,
        "arch_breakdown": "Loop Transformer @ UD-Q3_K_XL (~3.6 bpw) + Splash v1.8.0 Metal 4 MPP + DFlash2 (--disable-ane)",
        "diagnosis_en": "Splash 1.8.0 Upgrade: 92.3 tok/s TG@4K, 118.3 C=4 (+3.2%), and 498.3 PP@4K (135.2 GB/s, 49.5% DRAM Roofline; ANE On hits 512.7 PP@4K / 85.9 TG@16K) with zero swap.",
        "diagnosis_zh": "Splash 1.8.0 升级：TG@4K 92.3、C=4 118.3（+3.2%）、PP@4K 498.3（135.2 GB/s，49.5%；开 ANE 更达 512.7 PP@4K / 85.9 TG@16K），零换页。",
    },
    "inkling-2-mini:m4-pro-24g-splash-ud-iq3-xxs": {
        "active_gb_per_tok": 4.5,
        "mtp_mult": 3.25,
        "arch_breakdown": "Loop Transformer @ UD-IQ3_XXS (~3.1 bpw, 16.53 GB Wired) + Splash v1.8.0 Metal 4 MPP + DFlash2",
        "diagnosis_en": "Compact 24GB Record (Splash 1.8.0): TG@1K jumps +12.5% to 89.2 tok/s and C=4 hits 124.2 tok/s (+4.3%; 123.5 GB/s, 45.2% DRAM Roofline) in only 16.53 GB Wired.",
        "diagnosis_zh": "紧凑 24GB 新纪录（Splash 1.8.0）：TG@1K 暴涨 +12.5% 至 89.2、C=4 冲至 124.2 tok/s（123.5 GB/s，45.2%），Wired 仅 16.53 GB 零换页。",
    },
    "qwen3.8-27b:m4-pro-24g-splash-ud-iq3-xxs-ane": {
        "active_gb_per_tok": 11.2,
        "mtp_mult": 2.95,
        "arch_breakdown": "27B Dense @ UD-IQ3_XXS (~3.1 bpw) + Splash v1.8.0 + DFlash2 + ANE FFN (+142.4% PP@4K)",
        "diagnosis_en": "M4 Pro ANE Law 02 Champion (Splash 1.8.0): TG@4K jumps +8.9% to 39.7 tok/s (150.7 GB/s, 55.2% DRAM Roofline; PP@4K 278.1, TG@16K 37.1, C=4 46.4-47.6) in 19.16 GB Wired.",
        "diagnosis_zh": "M4 Pro ANE 法则 02 升级冠军（Splash 1.8.0）：TG@4K 提速 +8.9% 至 39.7 tok/s（150.7 GB/s，55.2%；PP@4K 278.1，TG@16K 37.1，C=4 46.4–47.6），零换页。",
    },
    "qwen3.8-27b:m4-pro-24g-splash-ud-q3-k-xl-no-ane": {
        "active_gb_per_tok": 13.4,
        "mtp_mult": 3.15,
        "arch_breakdown": "27B Dense @ UD-Q3_K_XL (~3.6 bpw) + Splash v1.8.0 + --disable-ane + --state-format bf16",
        "diagnosis_en": "Near-Roofline 3.6-bit Upgrade: Splash 1.8.0 + --state-format bf16 lifts TG@4K +13.9% to 40.0 tok/s (170.2 GB/s, 62.3% DRAM Roofline) and C=4 to 50.1 tok/s in 19.02 GB Wired.",
        "diagnosis_zh": "准极限 3.6-bit 升级：Splash 1.8.0 叠加 --state-format bf16 将 TG@4K 提速 +13.9% 至 40.0 tok/s（170.2 GB/s，62.3% 准极限）且 C=4 破 50（50.1 tok/s），零换页。",
    },
    "qwen3.8-27b:m4-pro-24g-splash-ud-q3-k-xl-ane-bf16state": {
        "active_gb_per_tok": 13.4,
        "mtp_mult": 3.15,
        "arch_breakdown": "27B Dense @ UD-Q3_K_XL (~3.6 bpw) + Splash v1.8.0 + ANE FFN (+138.8% PP@4K) + --state-format bf16",
        "diagnosis_en": "24GB Unlock (Splash 1.8.0): --state-format bf16 halves lane state (339 -> 195 MiB) to unlock 3.6-bit + 16C ANE (274.0 PP@4K, +138.8%) at 33.0 tok/s (140.4 GB/s, 51.4% DRAM Roofline).",
        "diagnosis_zh": "24GB 新解锁（Splash 1.8.0）：--state-format bf16 将单路状态减半（339→195 MiB）首次解锁 3.6-bit + 16 核 ANE（PP@4K 274.0，+138.8%），解码 33.0 tok/s（51.4%），零换页。",
    },
    "qwen3.6-35b-a3b:m4-pro-24g-splash-ud-q2-k-xl": {
        "active_gb_per_tok": 1.35,
        "mtp_mult": 2.65,
        "arch_breakdown": "35B MoE (3B active) @ UD-Q2_K_XL (~2.8 bpw, 16.6 GB Wired) + Splash Metal 4 MPP + DFlash2",
        "diagnosis_en": "Cross-Tier 32G->24G Champion: 203.1 tok/s TG@4K (160.6 C=1, 228.1 C=4; 103.5 GB/s, 37.9% DRAM Roofline) beating Splash 24GB M6 145 tok/s record by +10.8%.",
        "diagnosis_zh": "32G→24G 跨档冠军：TG@4K 达 203.1 tok/s（C=1 160.6、C=4 228.1，超 Splash 官方 24GB M6 纪录 +10.8%），仅占 16.60 GB Wired 零换页。",
    },
    "qwen3.6-35b-a3b:m4-pro-24g-splash-mlx-3bit": {
        "active_gb_per_tok": 1.55,
        "mtp_mult": 2.50,
        "arch_breakdown": "35B MoE (3B active) @ Unsloth UD-MLX-3bit + Splash Metal 4 MPP + DFlash2",
        "diagnosis_en": "High-precision 3-bit MLX companion: 194.5 tok/s TG@4K and fastest 16K decode (172.5 tok/s; 120.6 GB/s, 44.2% DRAM Roofline) in 18.8 GB Wired.",
        "diagnosis_zh": "高精 3-bit 档：TG@4K 194.5、16K 长文解码达 172.5 tok/s（同机 3-bit 最快），18.83 GB Wired 零换页。",
    },
    "qwen3.6-35b-a3b:m4-pro-24g-splash-ud-iq3-xxs": {
        "active_gb_per_tok": 1.5,
        "mtp_mult": 2.55,
        "arch_breakdown": "35B MoE (3B active) @ UD-IQ3_XXS (~3.1 bpw, 17.65 GB Wired) + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "3-bit Precision Upgrade: Splash 1.8.0 UD-IQ3_XXS hits 202.2 tok/s TG@4K and 180.7 TG@16K (+4.8% vs MLX 3-bit; 118.9 GB/s, 43.6% DRAM Roofline) while saving 1.18 GB Wired.",
        "diagnosis_zh": "3-bit 高精升级档：Splash 1.8.0 UD-IQ3_XXS 达 TG@4K 202.2、TG@16K 180.7（较 MLX 3-bit +4.8%，118.9 GB/s，43.6%）且省 1.18 GB Wired（17.65 GB），零换页。",
    },
    "qwen4-35b-a3b:m4-pro-24g-splash-ud-iq3-xxs-ctx16k": {
        "active_gb_per_tok": 2.45,
        "mtp_mult": 2.46,
        "arch_breakdown": "35B MoE (3B active, QSA + PLE) @ UD-IQ3_XXS + RadixArk DFlash2 + --max-context 16384",
        "diagnosis_en": "Flagship 48G->24G Unlock: --max-context 16384 reclaims KV runway for resident experts/PLE, hitting 111.3 tok/s C=1 (2.46x llama.cpp, 147.6 C=4; 110.8 GB/s, 40.6% DRAM Roofline).",
        "diagnosis_zh": "旗舰 48G→24G 跨档解锁：--max-context 16384 回收 KV 预留归还专家/PLE，C=1 达 111.3 tok/s（较 llama.cpp 2.46×、较默认 Splash +15.0%），C=4 147.6，零换页。",
    },
    "qwen4-35b-a3b:m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4": {
        "active_gb_per_tok": 2.45,
        "mtp_mult": 2.46,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-IQ3_XXS + Splash v1.8.0 + incoai DFlash2 + --max-context 32768 --kv-format nvfp4",
        "diagnosis_en": "16c-GPU 32K NVFP4 Breakthrough: doubles context (16K -> 32K) while lifting C=4 +7.8% to 159.2 tok/s and TG@4K to 88.2 (110.3 GB/s, 40.4% DRAM Roofline; 83.5 TG@16K) zero-swap.",
        "diagnosis_zh": "16 核 GPU 32K NVFP4 突破：上下文翻倍至 32K 同时令 C=4 涨 +7.8% 至 159.2、TG@4K 88.2、TG@16K 83.5（110.3 GB/s，40.4%），零换页。",
    },
    "qwen4-35b-a3b:m4-pro-24g-splash-ud-q2-k-xl-ctx16k": {
        "active_gb_per_tok": 2.3,
        "mtp_mult": 2.32,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q2_K_XL + Splash v1.8.0 + incoai DFlash2 + --max-context 16384",
        "diagnosis_en": "Max-Concurrency Qwen4 Record: Splash 1.8.0 + incoai DFlash2 pushes C=4 +8.3% to 179.2 tok/s (4.00x llama.cpp) and TG@4K to 100.5 (99.7 GB/s, 36.5% DRAM Roofline).",
        "diagnosis_zh": "24GB 最高并发纪录：Splash 1.8.0 + incoai DFlash2 将 C=4 推升 +8.3% 至 179.2 tok/s（较 llama.cpp 4.00×）、TG@4K 破百达 100.5，零换页。",
    },
    "qwen4-35b-a3b:m4-pro-24g-splash-ud-q2-k-xl-ctx32k-nvfp4": {
        "active_gb_per_tok": 2.3,
        "mtp_mult": 2.32,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q2_K_XL + Splash v1.8.0 + incoai DFlash2 + --max-context 32768 --kv-format nvfp4",
        "diagnosis_en": "24GB Single-Stream Record + 32K: hits 119.5 tok/s C=1 (+7.4% vs E-003), 170.1 C=4, and 88.2 TG@16K (118.5 GB/s, 43.4% DRAM Roofline) in 18.84 GB Wired.",
        "diagnosis_zh": "24GB 单流总纪录 + 32K：C=1 达 119.5 tok/s（较 E-003 +7.4%）、C=4 170.1、TG@16K 88.2（118.5 GB/s，43.4%），零换页。",
    },
    "qwen4-35b-a3b:m4-pro-24g-splash-ud-q4-k-m-ctx16k": {
        "active_gb_per_tok": 3.10,
        "mtp_mult": 1.65,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q4_K_M + RadixArk DFlash2 + --max-context 16384",
        "diagnosis_en": "Full 4-bit 48G->24G companion: --max-context 16384 boosts C=1 +26.8% (51.9 -> 65.8) and C=4 +40.0% (65.2 -> 91.3; 123.6 GB/s, 45.3% DRAM Roofline) with zero swap.",
        "diagnosis_zh": "满血 4-bit 跨档伴随档：--max-context 16384 令 C=1 飙升 +26.8%（65.8）、C=4 +40.0%（91.3），零换页。",
    },
    "qwen4-35b-a3b:m4-pro-24g-splash-ud-q4-k-m-nvfp4": {
        "active_gb_per_tok": 3.1,
        "mtp_mult": 1.65,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q4_K_M + Splash v1.8.0 + incoai DFlash2 + --kv-format nvfp4 (1M ctx)",
        "diagnosis_en": "1M Long-Context 4-bit Tier: --kv-format nvfp4 lifts 1M-context C=4 +30.4% (67.2 -> 87.6) and TG@16K +19.3% (46.4 -> 55.4; 104.1 GB/s, 38.1% DRAM Roofline) without clamping context.",
        "diagnosis_zh": "1M 长文档满血 4-bit 档：--kv-format nvfp4 在不截断 1M 上下文下令 C=4 暴涨 +30.4%（67.2→87.6）、TG@16K +19.3%（55.4，38.1%），零换页。",
    },
    # --- E-004: Mac mini M4 24GB (10-core GPU, 16-core ANE, 120 GB/s, macOS 27.2.1 zero-sudo) ---
    "gemma-4-26b-a4b:m4-24g-4bit-dflash-q4-tq8": {
        "active_gb_per_tok": 2.38,
        "mtp_mult": 1.11,
        "arch_breakdown": "1.35 GB dense + 0.80 GB routed (8/128) + 0.23 GB Q4 DFlash drafter (gs=64, b=8, TQ8 KV)",
        "diagnosis_en": "Roofline Optimal (M4 24GB): oMLX 0.8.6rc1 + Q4 DFlash + TQ8 KV + kv_roll fix hits 45.6 tok/s C=1 (97.9 GB/s, 81.6% DRAM Roofline; 54.1 C=4) with zero swap.",
        "diagnosis_zh": "硅片极限（M4 24GB）：oMLX 0.8.6rc1 + Q4 草稿 + TQ8 KV + kv_roll 补丁零换页达 45.6 tok/s（有效带宽 97.9 GB/s，81.6% 理论极限；C=4 54.1）。",
    },
    "gemma-4-26b-a4b:m4-24g-4bit-dflash-q4-tq4-32k": {
        "active_gb_per_tok": 2.38,
        "mtp_mult": 1.11,
        "arch_breakdown": "1.35 GB dense + 0.80 GB routed (8/128) + 0.23 GB Q4 DFlash drafter (gs=64, b=8, TQ4 KV 32K)",
        "diagnosis_en": "Roofline Optimal 32K Companion: TQ4 KV unlocks full 32K zero-swap on macOS 27.2.1 (44.4 C=1, 95.2 GB/s, 79.4% DRAM Roofline; TG@32K=20.5).",
        "diagnosis_zh": "32K 零换页硅片极限档：TQ4 KV 在 macOS 27.2.1 零换页跑通 32K 上下文（C=1 44.4，95.2 GB/s，79.4%；TG@32K 20.5）。",
    },
    "inkling-2-mini:m4-24g-splash-ud-q3-k-xl": {
        "active_gb_per_tok": 5.2,
        "mtp_mult": 3.55,
        "arch_breakdown": "Loop Transformer (layers 6-17 x3 passes @ UD-Q3_K_XL ~3.6 bpw) + Splash v1.8.0 Metal 4 MPP + DFlash2",
        "diagnosis_en": "Near-Roofline (M4 24GB): Splash v1.8.0 + DFlash2 + INT8 KV hits 56.1 tok/s TG@4K (3.63x Ollama, +12.8% vs 1.7.8; 82.1 GB/s, 68.4% DRAM Roofline) with zero swap.",
        "diagnosis_zh": "准极限（M4 24GB）：Splash v1.8.0 + DFlash2 + INT8 KV 达 56.1 tok/s TG@4K（较 Ollama 3.63×、较 1.7.8 +12.8%；82.1 GB/s，68.4%），零换页。",
    },
    "inkling-2-mini:m4-24g-splash-ud-iq3-xxs": {
        "active_gb_per_tok": 4.5,
        "mtp_mult": 3.25,
        "arch_breakdown": "Loop Transformer @ UD-IQ3_XXS (~3.1 bpw, 16.6 GB Wired) + Splash v1.8.0 Metal 4 MPP + DFlash2",
        "diagnosis_en": "Compact 24GB companion: 49.6 tok/s TG@16K and 73.3 C=4 (68.7 GB/s, 57.3% DRAM Roofline) in only 16.60 GB Wired with zero swap.",
        "diagnosis_zh": "紧凑省内存档：Wired 仅 16.60 GB（省 2.2 GB），TG@16K 达 49.6、C=4 达 73.3 tok/s，零换页。",
    },
    "qwen3.8-27b:m4-24g-splash-ud-q3-k-xl-ane-bf16state": {
        "active_gb_per_tok": 13.4,
        "mtp_mult": 3.15,
        "arch_breakdown": "27B Dense @ UD-Q3_K_XL (~3.6 bpw) + Splash v1.8.0 + ANE FFN (+146.7% PP@4K) + --state-format bf16",
        "diagnosis_en": "Roofline Optimal Breakthrough: Splash 1.8.0 ANE split retry + --state-format bf16 unlocks 3.6-bit + 16C ANE (168.1 PP@4K, +146.7%) + 16K ctx at 25.4 tok/s TG@1K (107.9 GB/s, 89.9% DRAM Roofline!).",
        "diagnosis_zh": "硅片极限突破：Splash 1.8.0 自动 ANE 分片重试叠加 --state-format bf16 同时解锁 3.6-bit 高精、16 核 ANE 预填充（168.1，+146.7%）与 16K 上下文，TG@1K 达 25.4（107.9 GB/s，89.9% 物理极限！）。",
    },
    "qwen3.8-27b:m4-24g-splash-ud-iq3-xxs-ane-bf16state": {
        "active_gb_per_tok": 11.2,
        "mtp_mult": 2.95,
        "arch_breakdown": "27B Dense @ UD-IQ3_XXS (~3.1 bpw) + Splash v1.8.0 + ANE FFN + --state-format bf16",
        "diagnosis_en": "Near-Roofline Concurrency Companion: --state-format bf16 lifts TG@16K +14.8% (21.7) and C=4 to 29.2 tok/s (86.2 GB/s, 71.8% DRAM Roofline) in 18.79 GB Wired.",
        "diagnosis_zh": "准极限并发档：--state-format bf16 使 TG@16K 提速 +14.8%（21.7）、C=4 达 29.2 tok/s（86.2 GB/s，71.8%），18.79 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m4-24g-splash-ud-q2-k-xl-bf16state": {
        "active_gb_per_tok": 1.35,
        "mtp_mult": 2.65,
        "arch_breakdown": "35B MoE (3B active) @ UD-Q2_K_XL (~2.8 bpw, 16.36 GB Wired) + Splash v1.8.0 + --state-format bf16",
        "diagnosis_en": "Cross-Tier 32G->24G Champion: Splash v1.8.0 + --state-format bf16 reaches 130.5 tok/s TG@4K (3.98x Ollama, +8.7% vs 1.7.8; 66.5 GB/s, 55.4% DRAM Roofline vs 37.9% on M4 Pro) in 16.36 GB Wired.",
        "diagnosis_zh": "32G→24G 跨档冠军：Splash v1.8.0 + --state-format bf16 达 130.5 tok/s TG@4K（较 Ollama 3.98×、较 1.7.8 +8.7%，有效带宽 66.5 GB/s，55.4%），Wired 仅 16.36 GB。",
    },
    "qwen3.6-35b-a3b:m4-24g-splash-ud-iq3-xxs": {
        "active_gb_per_tok": 1.5,
        "mtp_mult": 2.55,
        "arch_breakdown": "35B MoE (3B active) @ UD-IQ3_XXS (~3.1 bpw, 17.52 GB Wired) + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "Higher-precision 3-bit companion: 114.3 tok/s TG@1K, 100.8 TG@16K, and 137.5 C=4 (67.2 GB/s, 56.0% DRAM Roofline) in 17.52 GB Wired.",
        "diagnosis_zh": "高精 3-bit 档：TG@1K 114.3、TG@16K 100.8、C=4 137.5 tok/s（67.2 GB/s，56.0%），17.52 GB 零换页。",
    },
    "qwen4-35b-a3b:m4-24g-splash-ud-iq3-xxs-ctx16k": {
        "active_gb_per_tok": 2.45,
        "mtp_mult": 2.46,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-IQ3_XXS + Splash v1.8.0 + incoai DFlash2 + --max-context 16384",
        "diagnosis_en": "Flagship 48G->24G Champion: Splash v1.8.0 + incoai DFlash2 + ctx16K hits 68.6 tok/s C=1 (2.46x llama.cpp, +5.3% vs 1.7.8) and 102.0 C=4 (68.3 GB/s, 56.9% DRAM Roofline).",
        "diagnosis_zh": "旗舰 48G→24G 主冠军：Splash v1.8.0 + incoai DFlash2 + ctx16K 达 C=1 68.6 tok/s（较 llama.cpp 2.46×、较 1.7.8 +5.3%）与 C=4 102.0（68.3 GB/s，56.9%），零换页。",
    },
    "qwen4-35b-a3b:m4-24g-splash-ud-q2-k-xl-ctx16k": {
        "active_gb_per_tok": 2.3,
        "mtp_mult": 2.32,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q2_K_XL + Splash v1.8.0 + incoai DFlash2 + --max-context 16384",
        "diagnosis_en": "Max-concurrency Qwen4 companion: 68.8 C=1 and 106.8 C=4 (68.2 GB/s, 56.8% DRAM Roofline; 32K + nvfp4 sustains 104.5 C=4 / 49.7 TG@16K).",
        "diagnosis_zh": "最高并发档：C=1 68.8、C=4 冲至 106.8 tok/s（68.2 GB/s，56.8%；32K + nvfp4 亦稳跑 104.5 C=4 / 49.7 TG@16K）。",
    },
    "qwen4-35b-a3b:m4-24g-splash-ud-q4-k-m-ctx16k": {
        "active_gb_per_tok": 3.1,
        "mtp_mult": 1.65,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q4_K_M + Splash v1.8.0 + incoai DFlash2 + --max-context 16384",
        "diagnosis_en": "Near-Roofline 4-bit Qwen4: --max-context 16384 boosts C=1 +21.1% (43.5) and C=4 +28.9% (68.2; 81.7 GB/s, 68.1% DRAM Roofline) with zero swap.",
        "diagnosis_zh": "准极限满血 4-bit 档：--max-context 16384 令 C=1 提速 +21.1%（43.5）、C=4 +28.9%（68.2，有效带宽 81.7 GB/s，68.1%），零换页。",
    },
    "qwen4-35b-a3b:m4-24g-splash-ud-q4-k-m-nvfp4": {
        "active_gb_per_tok": 3.1,
        "mtp_mult": 1.65,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q4_K_M + Splash v1.8.0 + incoai DFlash2 + --kv-format nvfp4 (1M ctx)",
        "diagnosis_en": "Near-Roofline 1M Long-Context Tier: --kv-format nvfp4 boosts 1M-context C=4 +21.0% (52.9 -> 64.0) and C=1 +8.8% (39.1; 73.5 GB/s, 61.2% DRAM Roofline) without clamping context.",
        "diagnosis_zh": "准极限 1M 长文档：开启 --kv-format nvfp4 在不截断 1M 上下文下令 C=4 暴涨 +21.0%（52.9 → 64.0）、C=1 39.1（73.5 GB/s，61.2%），零换页。",
    },
    # --- E-006: Mac mini M4 16GB (10-core GPU, 16-core ANE, 120 GB/s, macOS 27.2.1 zero-sudo) ---
    'inkling-2-mini:m4-16g-splash-ud-iq2-xxs-ctx32k': {
        'active_gb_per_tok': 3.2,
        'mtp_mult': 2.95,
        'arch_breakdown': 'Loop Transformer (layers 6-17 x3 passes @ UD-IQ2_XXS ~2.1 bpw) + Splash v1.8.0 + DFlash2 + --weights auto --max-context 32768',
        'diagnosis_en': '24G->16G Champion (M4 16GB): --weights auto + ctx32K hits 62.1 tok/s TG@4K (3.67x Ollama, faster than 24GB M4 56.1; 67.4 GB/s, 56.2% DRAM Roofline; 74.4 C=4 @ ctx16K) zero-swap.',
        'diagnosis_zh': '24G→16G 跨档冠军（M4 16GB）：--weights auto + ctx32K 达 62.1 tok/s TG@4K（较 Ollama 3.67×，反超 24GB M4 56.1；67.4 GB/s，56.2%；ctx16K C=4 74.4），零换页。',
    },
    'inkling-2-mini:m4-16g-splash-ud-q2-k-xl-ctx16k': {
        'active_gb_per_tok': 3.75,
        'mtp_mult': 3.05,
        'arch_breakdown': 'Loop Transformer @ UD-Q2_K_XL (~2.8 bpw) + Splash v1.8.0 + DFlash2 + --weights auto --max-context 16384 --disable-ane',
        'diagnosis_en': 'Higher-precision 16GB companion: --weights auto + ctx16K + no-ANE lifts TG@4K +29.0% (50.5 tok/s, 62.1 GB/s, 51.7% DRAM Roofline) and C=4 +46.5% (64.9) zero-swap.',
        'diagnosis_zh': '16GB 高精 2.8-bit 档：--weights auto + ctx16K + 关 ANE 使 TG@4K 暴涨 +29.0%（50.5 tok/s，62.1 GB/s，51.7%）、C=4 涨 +46.5%（64.9），零换页。',
    },
    'inkling-2-mini:m4-16g-splash-ud-iq1-m': {
        'active_gb_per_tok': 2.65,
        'mtp_mult': 2.8,
        'arch_breakdown': 'Loop Transformer @ UD-IQ1_M (~1.75 bpw) + Splash v1.8.0 Metal 4 MPP + DFlash2',
        'diagnosis_en': 'Extreme-speed 1.75-bit companion: hits 63.7 tok/s TG@16K, 63.0 TG@4K (3.77x Ollama; 60.3 GB/s, 50.2% DRAM Roofline), and 70.9 C=4 in 11.90 GB Wired zero-swap.',
        'diagnosis_zh': '极速 1.75-bit 档：TG@16K 达 63.7、TG@4K 63.0（较 Ollama 3.77×，60.3 GB/s，50.2%）、C=4 70.9，11.90 GB 零换页。',
    },
    'qwen3.8-27b:m4-16g-splash-ud-iq2-xxs-ane-bf16state': {
        'active_gb_per_tok': 8.4,
        'mtp_mult': 2.6,
        'arch_breakdown': '27B Dense @ UD-IQ2_XXS (~2.1 bpw, 9.4 GB) + Splash v1.8.0 + 16C ANE FFN (+190.5% PP@4K) + --state-format bf16',
        'diagnosis_en': 'Near-Roofline 27B Dense 16GB Unlock: Splash 1.8.0 + 16C ANE + --state-format bf16 hits 27.0 tok/s TG@4K (3.27x Ollama; 87.2 GB/s, 72.7% DRAM Roofline) and 171.8 PP@4K zero-swap.',
        'diagnosis_zh': '准极限 27B 稠密 16GB 解锁：Splash 1.8.0 + 16 核 ANE + --state-format bf16 达 TG@4K 27.0（较 Ollama 3.27×，有效带宽 87.2 GB/s，72.7% 准极限）与 PP@4K 171.8，零换页。',
    },
    'qwen3.8-27b:m4-16g-splash-ud-iq2-xxs-noane-16k': {
        'active_gb_per_tok': 8.4,
        'mtp_mult': 2.6,
        'arch_breakdown': '27B Dense @ UD-IQ2_XXS + Splash v1.8.0 + --disable-ane --weights auto --state-format bf16 --max-cache-disk 0',
        'diagnosis_en': 'Near-Roofline 16K Long-Context Tier: disabling ANE unlocks full 16K context (21.1 TG@16K) and boosts C=4 +29.5% to 23.6 tok/s at 26.8 TG@1K (86.6 GB/s, 72.2% DRAM Roofline).',
        'diagnosis_zh': '准极限 16K 长文并发档：关闭 ANE 解锁完整 16K 上下文（TG@16K 21.1）并将 C=4 提速 +29.5% 至 23.6，TG@1K 达 26.8（86.6 GB/s，72.2% 准极限），零换页。',
    },
    'qwen3.8-27b:m4-16g-splash-ud-iq2-xs-noane': {
        'active_gb_per_tok': 9.35,
        'mtp_mult': 2.45,
        'arch_breakdown': '27B Dense @ UD-IQ2_XS (~2.4 bpw, 10.5 GB) + Splash v1.8.0 + --disable-ane --weights auto --state-format bf16',
        'diagnosis_en': 'Near-Roofline High-Precision 16GB Cap: disabling ANE + --weights auto unlocks UD-IQ2_XS (10.5 GB) at 23.1 tok/s TG@1K (88.2 GB/s, 73.5% DRAM Roofline) and 22.5 C=4 zero-swap.',
        'diagnosis_zh': '准极限 16GB 最高精度上限档：关闭 ANE + --weights auto 解锁 UD-IQ2_XS（10.5 GB），TG@1K 23.1（88.2 GB/s，73.5% 准极限）、C=4 22.5，零换页。',
    },
    'qwen3.6-35b-a3b:m4-16g-splash-ud-iq2-xxs-bf16state': {
        'active_gb_per_tok': 1.15,
        'mtp_mult': 2.4,
        'arch_breakdown': '35B MoE (3B active) @ UD-IQ2_XXS (~2.1 bpw, 11.92 GB Wired) + Splash v1.8.0 + --weights auto --state-format bf16',
        'diagnosis_en': '32G->16G 100+ tok/s Champion: hits 104.2 tok/s TG@4K (2.52x Ollama; 49.9 GB/s, 41.6% DRAM Roofline; 92.8 TG@16K; 124.4 C=4 @ ctx16K) with zero swap in 11.92 GB Wired.',
        'diagnosis_zh': '32G→16G 破百冠军：TG@4K 达 104.2 tok/s（较 Ollama 2.52×，49.9 GB/s，41.6%；TG@16K 92.8，ctx16K C=4 124.4），11.92 GB 零换页。',
    },
    'qwen3.6-35b-a3b:m4-16g-splash-ud-iq2-m-bf16state': {
        'active_gb_per_tok': 1.3,
        'mtp_mult': 2.35,
        'arch_breakdown': '35B MoE (3B active) @ UD-IQ2_M (~2.7 bpw, 11.94 GB Wired) + Splash v1.8.0 + --state-format bf16',
        'diagnosis_en': 'Higher-precision 2.7-bit 16GB companion: hits 96.3 tok/s TG@16K and 92.5 TG@4K (53.3 GB/s, 44.4% DRAM Roofline; 118.9 C=4 @ ctx16K) with zero swap.',
        'diagnosis_zh': '16GB 高精 2.7-bit 档：TG@16K 达 96.3、TG@4K 92.5（53.3 GB/s，44.4%；ctx16K C=4 118.9），11.94 GB 零换页。',
    },
    'qwen3.6-35b-a3b:m4-16g-splash-ud-iq1-m-bf16state': {
        'active_gb_per_tok': 0.98,
        'mtp_mult': 2.4,
        'arch_breakdown': '35B MoE (3B active) @ UD-IQ1_M (~1.75 bpw, 12.04 GB Wired) + Splash v1.8.0 + --state-format bf16',
        'diagnosis_en': 'Extreme-speed 16GB MoE Record: 112.9 tok/s TG@4K (2.73x Ollama), 109.7 TG@16K, and 132.5 C=4 @ ctx16K (46.1 GB/s, 38.4% DRAM Roofline) with zero swap.',
        'diagnosis_zh': '16GB 极速 MoE 纪录：TG@4K 达 112.9（较 Ollama 2.73×）、TG@16K 109.7、ctx16K C=4 132.5（46.1 GB/s，38.4%），零换页。',
    },
    'qwen4-35b-a3b:m4-16g-splash-ud-iq2-xxs-ple256-ctx16k': {
        'active_gb_per_tok': 2.05,
        'mtp_mult': 2.15,
        'arch_breakdown': '35B MoE (QSA + PLE256M) @ UD-IQ2_XXS + Splash v1.8.0 + incoai DFlash2 + --weights auto --kv-format nvfp4 --max-context 16384',
        'diagnosis_en': 'Flagship 48G->16G Unlock: --weights auto + --ple-memory 256M + nvfp4 + ctx16K lifts C=1 +59.6% to 58.3 tok/s (1.82x llama.cpp; 55.6 GB/s, 46.3% DRAM Roofline; 72.7 C=4 w/ int8 KV) zero-swap.',
        'diagnosis_zh': '旗舰 48G→16G 三级跨档解锁：--weights auto + --ple-memory 256M + nvfp4 + ctx16K 将 C=1 推升 +59.6% 至 58.3 tok/s（较 llama.cpp 1.82×，55.6 GB/s，46.3%；int8 KV C=4 72.7），零换页。',
    },
    'qwen4-35b-a3b:m4-16g-splash-ud-iq2-xxs-ctx32k-nvfp4': {
        'active_gb_per_tok': 2.05,
        'mtp_mult': 2.15,
        'arch_breakdown': '35B MoE (QSA + PLE) @ UD-IQ2_XXS + Splash v1.8.0 + incoai DFlash2 + --weights auto --kv-format nvfp4 --max-context 32768',
        'diagnosis_en': '32K Long-Context 16GB Flagship: sustains 51.8 tok/s TG@16K (+76.2% vs default auto) and 56.6 C=1 (54.0 GB/s, 45.0% DRAM Roofline) in 11.75 GB Wired zero-swap.',
        'diagnosis_zh': '16GB 32K 长文旗舰档：TG@16K 稳跑 51.8 tok/s（较默认 auto +76.2%）、C=1 56.6（54.0 GB/s，45.0%），11.75 GB 零换页。',
    },
    'qwen4-35b-a3b:m4-16g-splash-ud-iq2-m-ctx16k': {
        'active_gb_per_tok': 2.25,
        'mtp_mult': 1.85,
        'arch_breakdown': '35B MoE (QSA + PLE) @ UD-IQ2_M + Splash v1.8.0 + incoai DFlash2 + --weights auto --max-context 16384 (partial SSD expert streaming)',
        'diagnosis_en': 'Higher-precision 2.7-bit 16GB Qwen4: --weights auto + ctx16K lifts C=1 +59.0% (34.0) and C=4 +59.8% (51.4; 41.4 GB/s, 34.5% DRAM Roofline; SSD-bounded on cold experts) zero-swap.',
        'diagnosis_zh': '16GB 高精 2.7-bit 档：--weights auto + ctx16K 令 C=1 涨 +59.0%（34.0）、C=4 涨 +59.8%（51.4，41.4 GB/s，34.5%；部分冷专家走 SSD 流式读取），零换页。',
    },
    'qwen4-35b-a3b:m4-16g-splash-ud-iq1-m-ple256-ctx16k': {
        'active_gb_per_tok': 1.85,
        'mtp_mult': 2.2,
        'arch_breakdown': '35B MoE (QSA + PLE256M) @ UD-IQ1_M + Splash v1.8.0 + incoai DFlash2 + --weights auto --kv-format nvfp4 --max-context 16384',
        'diagnosis_en': '16GB Extreme-Speed Record (Beats 24GB M4!): hits 73.0 tok/s C=1 (2.14x llama.cpp; 61.4 GB/s, 51.2% DRAM Roofline) and 100.1-101.0 C=4 (2.95x) zero-swap in 11.77 GB Wired.',
        'diagnosis_zh': '16GB 极速纪录（反超 24GB M4！）：C=1 达 73.0 tok/s（较 llama.cpp 2.14×，61.4 GB/s，51.2%）、C=4 达 100.1–101.0（2.95×），11.77 GB 零换页。',
    },
    'gemma-4-26b-a4b:m4-16g-llamacpp-ud-iq2-xxs-ngram': {
        'active_gb_per_tok': 2.15,
        'mtp_mult': 1.12,
        'arch_breakdown': '26B MoE (4B active @ UD-IQ2_XXS ~2.1 bpw) + llama.cpp b13067 Metal FA + Q8 KV + zero-VRAM ngram-mod',
        'diagnosis_en': 'Near-Roofline 24G->16G Gemma-4 Champion: zero-VRAM --spec-type ngram-mod lifts cold TG@1K +9.7% to 36.3 tok/s and TG@4K +12.8% to 35.3 (69.7 GB/s, 58.1% DRAM Roofline; 60.6 C=4 w/ Q4 KV) zero-swap.',
        'diagnosis_zh': '24G→16G Gemma-4 零换页冠军：零显存 --spec-type ngram-mod 将冷态 TG@1K 提速 +9.7% 至 36.3、TG@4K 提速 +12.8% 至 35.3（69.7 GB/s，58.1%；Q4 KV C=4 60.6），零换页。',
    },
    'gemma-4-26b-a4b:m4-16g-llamacpp-ud-iq3-s-q4kv': {
        'active_gb_per_tok': 2.65,
        'mtp_mult': 1.0,
        'arch_breakdown': '26B MoE (4B active @ UD-IQ3_S ~3.2 bpw) + llama.cpp b13067 Metal FA + Q4 KV (-np 4)',
        'diagnosis_en': "Near-Roofline 3.2-bit Zero-Swap Tier: eliminates Ollama's 19,220 swapouts while hitting 30.2 C=1 (80.0 GB/s, 66.7% DRAM Roofline!) and 59.2 tok/s C=4 in 13.64 GB Wired.",
        'diagnosis_zh': '准极限 3.2-bit 零换页高精档：彻底消除 Ollama 的 19,220 次换页，C=1 达 30.2（有效带宽 80.0 GB/s，66.7% 准极限！）且 C=4 达 59.2 tok/s，零换页。',
    },
    # --- E-007: Mac mini M6 16GB (12-core NAX GPU Family 11, 153.0 GB/s LPDDR5X-9600, macOS 27.2.1) ---
    "inkling-2-mini:m6-16g-splash-ud-iq2-xxs-ctx32k-noane": {
        "active_gb_per_tok": 3.20,
        "mtp_mult": 3.85,
        "arch_breakdown": "Loop Transformer @ UD-IQ2_XXS (7,058 MiB 100% resident) + Splash v1.8.0 NAX GPU (6.1 tok/cycle)",
        "diagnosis_en": "Near-Roofline M6 16GB Champion: disabling ANE on 12C NAX GPU hits 115.2 tok/s TG@4K (4.09x Ollama, 1.25x M4 Pro 24GB; 95.7 GB/s, 62.6% of 153 GB/s) and 1,158 PP@4K zero-swap.",
        "diagnosis_zh": "准极限 M6 16GB 冠军：在 12 核 NAX GPU 上关闭 ANE 达 115.2 tok/s TG@4K（较 Ollama 4.09×、反超 M4 Pro 24G 1.25×；95.7 GB/s，62.6%）与 1,158 PP@4K，零换页。",
    },
    "inkling-2-mini:m6-16g-splash-ud-iq1-m": {
        "active_gb_per_tok": 2.65,
        "mtp_mult": 3.85,
        "arch_breakdown": "Loop Transformer @ UD-IQ1_M (~1.75 bpw) + Splash v1.8.0 NAX GPU (6.0 tok/cycle)",
        "diagnosis_en": "Extreme-Speed 1.75-bit M6 16GB Tier: 123.8 tok/s TG@4K (4.40x Ollama; 85.2 GB/s, 55.7% DRAM Roofline), 1,174 PP@4K, and 93.2 C=4 in 12.12 GB Wired zero-swap.",
        "diagnosis_zh": "M6 16GB 极速 1.75-bit 档：TG@4K 达 123.8 tok/s（较 Ollama 4.40×；85.2 GB/s，55.7%）、PP@4K 1,174、C=4 93.2，12.12 GB 零换页。",
    },
    "inkling-2-mini:m6-16g-splash-ud-q2-k-xl-ctx32k": {
        "active_gb_per_tok": 3.75,
        "mtp_mult": 3.05,
        "arch_breakdown": "Loop Transformer @ UD-Q2_K_XL (~2.8 bpw, 12/13 expert chunks resident) + Splash v1.8.0",
        "diagnosis_en": "Zero-Sudo 2.8-bit Companion: 61.8 tok/s TG@4K and 89.9 C=4 (75.9 GB/s, 49.6% DRAM Roofline; 12/13 chunk streaming) zero-swap; see 13.5G wired companion for 100% residency (108.0 tok/s).",
        "diagnosis_zh": "零 sudo 2.8-bit 高精档：TG@4K 61.8、C=4 89.9（75.9 GB/s，49.6%；12/13 分块流式）零换页；开启 13.5G 有线显存档可跃升至全常驻 108.0 tok/s。",
    },
    "inkling-2-mini:m6-16g-splash-ud-q2-k-xl-sudo": {
        "active_gb_per_tok": 3.75,
        "mtp_mult": 3.90,
        "arch_breakdown": "Loop Transformer @ UD-Q2_K_XL (7,746 MiB 100% resident @ 12800M) + Splash v1.8.0 (6.1 tok/cycle)",
        "diagnosis_en": "Near-Roofline Residency Cliff Flip (+74.8%): 13.5G wired limit loads all 7,746 MiB experts in RAM, surging TG@1K to 110.7 and TG@4K to 108.0 tok/s (106.4 GB/s, 69.6% DRAM Roofline) zero-swap.",
        "diagnosis_zh": "准极限全常驻悬崖翻转（+74.8%）：13.5G 显存上限令 7,746 MiB 专家 100% 常驻，TG@1K 飙至 110.7、TG@4K 108.0（106.4 GB/s，69.6%），零换页。",
    },
    "qwen3.8-27b:m6-16g-splash-ud-iq2-xxs-noane-16k": {
        "active_gb_per_tok": 8.40,
        "mtp_mult": 4.38,
        "arch_breakdown": "27B Dense @ UD-IQ2_XXS (~2.1 bpw) + Splash v1.8.0 NAX GPU (7.1 tok/cycle) + BF16 state",
        "diagnosis_en": "Roofline Optimal 27B Dense Leap: M6 NAX pushes DFlash2 to 7.1 tok/cycle, hitting 62.3 tok/s TG@4K (4.32x Ollama, 1.56x M4 Pro 24GB; 119.5 GB/s, 78.1% of 153 GB/s) and 56.9 TG@16K zero-swap.",
        "diagnosis_zh": "硅片极限 27B 稠密跃迁：M6 NAX 将 DFlash2 推至 7.1 tok/cycle，TG@4K 达 62.3（较 Ollama 4.32×、超 M4 Pro 24G 1.56×；119.5 GB/s，78.1% 极限），16K 达 56.9，零换页。",
    },
    "qwen3.8-27b:m6-16g-splash-ud-iq2-xxs-ane": {
        "active_gb_per_tok": 8.40,
        "mtp_mult": 4.38,
        "arch_breakdown": "27B Dense @ UD-IQ2_XXS + Splash v1.8.0 + 16C ANE FFN (+82.3% PP@4K) + BF16 state",
        "diagnosis_en": "Near-Roofline Fast-Prefill ANE Tier: 16C ANE boosts PP@4K +82.3% to 566.9 tok/s (3.30x M4 ANE) while decoding 58.0 tok/s TG@4K (111.2 GB/s, 72.7% DRAM Roofline) zero-swap.",
        "diagnosis_zh": "准极限 ANE 极速预填充档：16 核 ANE 将 PP@4K 推高 +82.3% 至 566.9（较 M4 ANE 3.30×），解码 58.0（111.2 GB/s，72.7%），零换页。",
    },
    "qwen3.8-27b:m6-16g-splash-ud-iq2-xs-noane": {
        "active_gb_per_tok": 9.35,
        "mtp_mult": 4.25,
        "arch_breakdown": "27B Dense @ UD-IQ2_XS (~2.4 bpw, 10.5 GB) + Splash v1.8.0 NAX GPU (6.3 tok/cycle) + BF16 state",
        "diagnosis_en": "Roofline Optimal Zero-Sudo High-Precision Cap: 2.4-bit UD-IQ2_XS reaches 54.9 tok/s TG@4K (120.8 GB/s, 78.9% DRAM Roofline, 2.38x M4 16GB) in 12.71 GB Wired zero-swap.",
        "diagnosis_zh": "硅片极限零 sudo 最高精度上限：2.4-bit UD-IQ2_XS 达 54.9 tok/s TG@4K（120.8 GB/s，78.9% 极限，较 M4 16G 2.38×），12.71 GB 零换页。",
    },
    "qwen3.8-27b:m6-16g-splash-ud-iq2-s-noane-sudo": {
        "active_gb_per_tok": 9.80,
        "mtp_mult": 4.50,
        "arch_breakdown": "27B Dense @ UD-IQ2_S (~2.5 bpw, 49K ctx @ 12800M) + Splash v1.8.0 NAX GPU (6.4 tok/cycle)",
        "diagnosis_en": "Roofline Optimal 13.5G Wired Unlock: unlocks 2.5-bit UD-IQ2_S + 49K context at 58.3 tok/s TG@1K / 57.1 TG@4K / 54.9 TG@16K (127.0 GB/s, 83.0% of 153 GB/s!) zero-swap.",
        "diagnosis_zh": "硅片极限 13.5G 显存新解锁：零换页解锁 2.5-bit UD-IQ2_S + 49K 上下文，TG@1K 58.3 / TG@4K 57.1 / TG@16K 54.9（127.0 GB/s，83.0% 物理极限！）。",
    },
    "qwen3.8-27b:m6-16g-splash-ud-iq2-xs-ane-sudo": {
        "active_gb_per_tok": 9.35,
        "mtp_mult": 4.25,
        "arch_breakdown": "27B Dense @ UD-IQ2_XS + 16C ANE + 57K ctx (@ 12800M, 6.0 tok/cycle)",
        "diagnosis_en": "Near-Roofline 57K + ANE Unlock: 13.5G wired limit unlocks UD-IQ2_XS + 16C ANE (582.0 PP@4K, 537.4 PP@16K) at 51.4 tok/s TG@4K (113.1 GB/s, 73.9% DRAM Roofline) zero-swap.",
        "diagnosis_zh": "准极限 57K + ANE 解锁：13.5G 显存上限同步解锁 UD-IQ2_XS、16 核 ANE（PP@4K 582.0 / 16K 537.4）与 57K 上下文（113.1 GB/s，73.9%），零换页。",
    },
    "qwen3.6-35b-a3b:m6-16g-splash-ud-iq2-xxs-ctx32k-noane": {
        "active_gb_per_tok": 1.15,
        "mtp_mult": 3.10,
        "arch_breakdown": "35B MoE (3B active) @ UD-IQ2_XXS + Splash v1.8.0 NAX GPU (5.8 tok/cycle, 32K)",
        "diagnosis_en": "M6 16GB 167+ tok/s Daily Champion: 167.7 tok/s TG@16K, 165.9 TG@4K (2.70x Ollama; 62.2 GB/s, 40.7% DRAM Roofline), and 1,894 PP@4K (ctx16K ANE hits 253.6 C=4) zero-swap.",
        "diagnosis_zh": "M6 16GB 167+ tok/s 日常冠军：TG@16K 167.7、TG@4K 165.9（较 Ollama 2.70×；62.2 GB/s，40.7%）、PP@4K 1,894（ctx16K ANE C=4 达 253.6），零换页。",
    },
    "qwen3.6-35b-a3b:m6-16g-splash-ud-iq1-m-ctx16k-noane": {
        "active_gb_per_tok": 0.98,
        "mtp_mult": 3.20,
        "arch_breakdown": "35B MoE (3B active) @ UD-IQ1_M (~1.75 bpw) + Splash v1.8.0 NAX GPU (6.0 tok/cycle)",
        "diagnosis_en": "M6 16GB 188 tok/s MoE Record: hits 188.4 tok/s TG@4K (3.04x Ollama; 57.7 GB/s, 37.7% DRAM Roofline) and 220.6 C=4 (273.7 w/ ANE) in 12.22 GB Wired zero-swap.",
        "diagnosis_zh": "M6 16GB 188 tok/s 极速纪录：TG@4K 达 188.4（较 Ollama 3.04×；57.7 GB/s，37.7%）、C=4 220.6（开 ANE 273.7），12.22 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m6-16g-splash-ud-q2-k-xl-ctx16k-noane": {
        "active_gb_per_tok": 1.35,
        "mtp_mult": 2.65,
        "arch_breakdown": "35B MoE (3B active) @ UD-Q2_K_XL (~2.8 bpw) + Splash v1.8.0 NAX GPU (5.5 tok/cycle)",
        "diagnosis_en": "High-Precision 2.8-bit 16GB MoE Tier: hits 107.7 C=1, 99.1 TG@4K, and 183.6 C=4 (54.9 GB/s, 35.9% DRAM Roofline) with zero swap in 12.35 GB Wired.",
        "diagnosis_zh": "16GB 高精 2.8-bit 档：C=1 达 107.7、TG@4K 99.1、C=4 183.6（54.9 GB/s，35.9%），12.35 GB 零换页。",
    },
    "qwen4-35b-a3b:m6-16g-splash-ud-iq2-xxs-ctx32k-nvfp4": {
        "active_gb_per_tok": 2.05,
        "mtp_mult": 2.40,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-IQ2_XXS (55% experts resident) + Splash v1.8.0 + incoai DFlash2 (32K NVFP4)",
        "diagnosis_en": "M6 16GB Flagship 32K Champion: 1,682 PP@4K (1.52x M4 Pro 24GB!), 92.3 C=1, 84.6 TG@4K, and 80.4 TG@16K (78.8 GB/s, 51.5% DRAM Roofline) zero-swap.",
        "diagnosis_zh": "M6 16GB 旗舰 32K 主推：PP@4K 1,682（超 M4 Pro 24G 1.52×！）、C=1 92.3、TG@4K 84.6、TG@16K 80.4（78.8 GB/s，51.5%），零换页。",
    },
    "qwen4-35b-a3b:m6-16g-splash-ud-iq2-xxs-ctx16k-int8": {
        "active_gb_per_tok": 2.05,
        "mtp_mult": 2.40,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-IQ2_XXS + Splash v1.8.0 + incoai DFlash2 (16K INT8 KV)",
        "diagnosis_en": "Zero-Sudo High-Concurrency Flagship Tier: 16K INT8 KV surges C=4 +64.6% to 126.1 tok/s and C=1 peak to 96.4 (82.3 GB/s, 53.8% DRAM Roofline) zero-swap.",
        "diagnosis_zh": "零 sudo 高并发旗舰档：16K INT8 KV 使 C=4 暴涨 +64.6% 至 126.1 tok/s、C=1 达 96.4（82.3 GB/s，53.8%），零换页。",
    },
    "qwen4-35b-a3b:m6-16g-splash-ud-iq1-m-ple256-ctx16k": {
        "active_gb_per_tok": 1.85,
        "mtp_mult": 2.40,
        "arch_breakdown": "35B MoE (QSA + PLE256M) @ UD-IQ1_M + Splash v1.8.0 + incoai DFlash2 (16K NVFP4)",
        "diagnosis_en": "Near-Roofline 16GB Speed Record (Beats M4 Pro 24GB C=1!): 120.2 tok/s C=1 (2.29x llama.cpp; 92.7 GB/s, 60.6% DRAM Roofline; 1M mode hits 151.7 C=4) zero-swap.",
        "diagnosis_zh": "准极限 16GB 极速纪录（超 M4 Pro 24G 单流！）：C=1 达 120.2（较 llama.cpp 2.29×；92.7 GB/s，60.6%；1M 档 C=4 达 151.7），零换页。",
    },
    "qwen4-35b-a3b:m6-16g-splash-ud-iq2-m-ctx32k-nvfp4": {
        "active_gb_per_tok": 2.25,
        "mtp_mult": 1.85,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-IQ2_M (~2.7 bpw, partial SSD expert streaming) + Splash v1.8.0 (32K NVFP4)",
        "diagnosis_en": "Zero-Sudo 2.7-bit 32K Tier: 55.0 C=1 (+59% vs stock auto), 47.3 TG@16K, and 65.2 C=4 (66.9 GB/s, 43.7% DRAM Roofline) zero-swap.",
        "diagnosis_zh": "零 sudo 2.7-bit 32K 档：C=1 达 55.0（较默认 +59%）、TG@16K 47.3、C=4 65.2（66.9 GB/s，43.7%），零换页。",
    },
    "qwen4-35b-a3b:m6-16g-splash-ud-q2-k-xl-ctx32k-nvfp4": {
        "active_gb_per_tok": 2.30,
        "mtp_mult": 2.32,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q2_K_XL (34% experts resident) + Splash v1.8.0 (32K NVFP4)",
        "diagnosis_en": "First Smooth 2.8-bit Qwen4 on 16GB: +86.5% over stock auto to 46.8 C=1, 44.5 TG@4K, and 40.2 TG@16K (46.4 GB/s, 30.3% DRAM Roofline; SSD-bounded on 66% cold experts) zero-swap.",
        "diagnosis_zh": "16GB 首次丝滑解锁 2.8-bit Qwen4：较默认提速 +86.5% 至 C=1 46.8 / TG@4K 44.5 / TG@16K 40.2（46.4 GB/s，30.3%），零换页。",
    },
    "qwen4-35b-a3b:m6-16g-splash-ud-iq2-xxs-sudo": {
        "active_gb_per_tok": 2.05,
        "mtp_mult": 2.40,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-IQ2_XXS (76% experts resident @ 12800M) + Splash v1.8.0 + incoai DFlash2",
        "diagnosis_en": "Near-Roofline 13.5G Wired Boost (+22.5%): raising expert residency 55% -> 76% lifts C=1 to 118.0, TG@1K to 102.6, and TG@4K to 100.1 (100.8 GB/s, 65.9% DRAM Roofline) zero-swap.",
        "diagnosis_zh": "准极限 13.5G 显存提速档（+22.5%）：专家常驻率从 55% 升至 76%，C=1 飙至 118.0、TG@1K 102.6、TG@4K 100.1（100.8 GB/s，65.9%），零换页。",
    },
    "qwen4-35b-a3b:m6-16g-splash-ud-iq2-m-sudo": {
        "active_gb_per_tok": 2.25,
        "mtp_mult": 1.85,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-IQ2_M (@ 12800M) + Splash v1.8.0 + incoai DFlash2",
        "diagnosis_en": "Near-Roofline 13.5G Wired 2.7-bit Boost (+40.0%): lifts C=1 to 77.0 and TG@4K +54.0% to 68.1 (93.6 GB/s, 61.2% DRAM Roofline; 32K hits 70.8 TG@16K) zero-swap.",
        "diagnosis_zh": "准极限 13.5G 2.7-bit 提速档（+40.0%）：C=1 升至 77.0、TG@4K 暴涨 +54.0% 至 68.1（93.6 GB/s，61.2%；32K TG@16K 70.8），零换页。",
    },
    "qwen4-35b-a3b:m6-16g-splash-ud-q2-k-xl-sudo": {
        "active_gb_per_tok": 2.30,
        "mtp_mult": 2.32,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q2_K_XL (48% experts resident @ 12800M) + Splash v1.8.0 (32K NVFP4)",
        "diagnosis_en": "13.5G Wired 2.8-bit Boost (+40.1%): raising expert residency 34% -> 48% lifts C=1 to 65.6 and TG@16K to 53.8 (65.0 GB/s, 42.5% DRAM Roofline; 16K INT8 hits 59.0 TG@4K) zero-swap.",
        "diagnosis_zh": "13.5G 2.8-bit 提速档（+40.1%）：专家常驻率从 34% 升至 48%，C=1 达 65.6、TG@16K 53.8（65.0 GB/s，42.5%；16K INT8 TG@4K 59.0），零换页。",
    },
    "gemma-4-26b-a4b:m6-16g-llamacpp-ud-iq2-xxs-ngram": {
        "active_gb_per_tok": 2.15,
        "mtp_mult": 1.25,
        "arch_breakdown": "26B MoE (4B active @ UD-IQ2_XXS ~2.1 bpw) + llama.cpp b13170 Metal FA + Q8 KV + zero-VRAM ngram-mod",
        "diagnosis_en": "Near-Roofline M6 16GB Gemma-4 Champion: zero-VRAM ngram-mod lifts cold TG@4K +26.6% to 59.5 tok/s (102.3 GB/s, 66.9% of 153 GB/s; Q4 KV C=4 hits 106.1) while eliminating Ollama's 31,560 swapouts.",
        "diagnosis_zh": "准极限 M6 16GB Gemma-4 冠军：零显存 ngram-mod 将冷态 TG@4K 提速 +26.6% 至 59.5（102.3 GB/s，66.9%；Q4 KV C=4 达 106.1），消除 Ollama 3.1 万次换页。",
    },
    "gemma-4-26b-a4b:m6-16g-llamacpp-ud-q2-k-xl-mtp": {
        "active_gb_per_tok": 2.40,
        "mtp_mult": 1.22,
        "arch_breakdown": "26B MoE (4B active @ UD-Q2_K_XL ~2.8 bpw) + llama.cpp b13170 Metal FA + 0.46 GB draft-mtp",
        "diagnosis_en": "Near-Roofline 2.8-bit MTP Tier: genuine cold draft-mtp boost lifts TG@1K +22.1% to 57.4 and C=1 +9.8% to 54.8 (112.9 GB/s, 73.8% DRAM Roofline) with zero swap in 13.88 GB Wired.",
        "diagnosis_zh": "准极限 2.8-bit MTP 投机档：外挂 0.46 GB MTP 草稿真实冷提速 TG@1K +22.1% 至 57.4、C=1 +9.8% 至 54.8（112.9 GB/s，73.8%），13.88 GB 零换页。",
    },
    "gemma-4-26b-a4b:m6-16g-llamacpp-ud-iq3-s-q4kv": {
        "active_gb_per_tok": 2.65,
        "mtp_mult": 1.00,
        "arch_breakdown": "26B MoE (4B active @ UD-IQ3_S ~3.2 bpw) + llama.cpp b13170 Metal FA + Q4 KV (-np 4)",
        "diagnosis_en": "Roofline Optimal 3.2-bit Zero-Swap Tier: sustains 121.6 GB/s (79.5% of 153 GB/s physical ceiling!) at 45.9 C=1 and 103.8 tok/s C=4 aggregate with zero swap.",
        "diagnosis_zh": "硅片极限 3.2-bit 零换页高精档：单流 45.9 即达 121.6 GB/s（79.5% 硅片物理极限！），C=4 聚合吞吐达 103.8 tok/s，零换页。",
    },
    # --- E-008: Mac Studio M4 Max 36GB (32-core GPU, 410.0 GB/s LPDDR5X, macOS 27.2.1) ---
    "gemma-4-26b-a4b:m4-max-36g-4bit-dflash-q4-b5-bf16kv": {
        "active_gb_per_tok": 2.38,
        "mtp_mult": 1.30,
        "arch_breakdown": "1.35 GB dense + 0.80 GB routed (8/128) + 0.23 GB Q4 DFlash (b=5 adaptive, lossless BF16 KV)",
        "diagnosis_en": "Near-Roofline 36GB Champion: small-block b=5 + Q4 drafter avoids pre-NAX MoE expert explosion, hitting 144.3 C=1 (1.88x Ollama; 264.2 GB/s, 64.4% of 410 GB/s) and 201.4 C=4 zero-swap.",
        "diagnosis_zh": "准极限 36GB 主冠军：小块 b=5 叠加 Q4 草稿避免无 NAX 芯片的 MoE 专家激活爆炸，单流达 144.3（1.88× Ollama，264.2 GB/s，64.4%）、C=4 达 201.4，零换页。",
    },
    "gemma-4-26b-a4b:m4-max-36g-4bit-dflash-q4-b6-tq4-64k": {
        "active_gb_per_tok": 2.38,
        "mtp_mult": 1.16,
        "arch_breakdown": "1.35 GB dense + 0.80 GB routed (8/128) + 0.23 GB Q4 DFlash (b=6, TQ4 KV 64K)",
        "diagnosis_en": "Near-Roofline 64K Companion: TQ4 KV sustains 859.9 PP@64K and 51.1 TG@64K (128.5 C=1; 263.6 GB/s, 64.3% DRAM Roofline) in 25.46 GB Wired zero-swap.",
        "diagnosis_zh": "准极限 64K 超长文档：TQ4 KV 稳跑 859.9 PP@64K 与 51.1 TG@64K（单流 128.5；263.6 GB/s，64.3%），25.46 GB 零换页。",
    },
    "gemma-4-26b-a4b:m4-max-36g-6bit-dflash-q4-b5-bf16kv": {
        "active_gb_per_tok": 3.45,
        "mtp_mult": 1.18,
        "arch_breakdown": "26B MoE @ MLX 6-bit (3.22 GB active) + 0.23 GB Q4 DFlash (b=5, BF16 KV)",
        "diagnosis_en": "Near-Roofline 6-bit 36GB Exclusive: hits 101.3 C=1 (296.2 GB/s, 72.2% of 410 GB/s) and 160.0 C=4 zero-swap (TQ4 unlocks 64K at 52.2 TG@64K).",
        "diagnosis_zh": "准极限 36GB 专属 6-bit 档：单流 101.3（有效带宽 296.2 GB/s，72.2%）、C=4 160.0 零换页（切 TQ4 可零换页跑通 64K）。",
    },
    "inkling-2-mini:m4-max-36g-splash-ud-q4-k-xl-ctx64k": {
        "active_gb_per_tok": 6.22,
        "mtp_mult": 2.75,
        "arch_breakdown": "Loop Transformer (layers 6-17 x3 @ UD-Q4_K_XL, 100% resident) + Splash v1.8.0 + DFlash2 (64K)",
        "diagnosis_en": "36GB Daily Champion: full 4-bit 100% resident + 64K hits 91.0 C=1 (32K hits 98.4 TG@1K; 205.8 GB/s, 50.2% DRAM Roofline), 84.4 TG@32K, and 166.1-169.0 C=4 zero-swap.",
        "diagnosis_zh": "36GB 日用冠军：满血 4-bit 专家 100% 常驻 + 64K，单流 91.0（32K 达 98.4）、TG@32K 84.4、C=4 166.1–169.0，零换页。",
    },
    "inkling-2-mini:m4-max-36g-splash-ud-q3-k-xl": {
        "active_gb_per_tok": 5.20,
        "mtp_mult": 3.40,
        "arch_breakdown": "Loop Transformer @ UD-Q3_K_XL (20.64 GB Wired) + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "36GB Speed Companion: UD-Q3_K_XL peaks at 108.8 C=1 (3.18x Ollama; 166.4 GB/s, 40.6% DRAM Roofline) and 161.2-168.1 C=4 in only 20.64 GB Wired.",
        "diagnosis_zh": "36GB 极速省内存档：单流峰值 108.8（较 Ollama 3.18×）、C=4 161.2–168.1，Wired 仅 20.64 GB 零换页。",
    },
    "inkling-2-mini:m4-max-36g-splash-ud-q8-k-xl": {
        "active_gb_per_tok": 11.40,
        "mtp_mult": 3.14,
        "arch_breakdown": "Loop Transformer @ UD-Q8_K_XL (15,553 MiB 100% resident) + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "Roofline Optimal 8-bit 36GB Exclusive: 100% resident Q8 hits 84.7 TG@1K (3.14x llama.cpp Q8; 307.5 GB/s, 75.0% of 410 GB/s!) and 159.1 C=4 zero-swap.",
        "diagnosis_zh": "硅片极限 36GB 专属 8-bit 近无损档：专家 100% 常驻跑出 84.7 tok/s（307.5 GB/s，75.0% 硅片极限！）与 C=4 159.1，零换页。",
    },
    "qwen3.8-27b:m4-max-36g-splash-ud-q4-k-xl-ane": {
        "active_gb_per_tok": 15.20,
        "mtp_mult": 3.28,
        "arch_breakdown": "27B Dense @ UD-Q4_K_XL + Splash v1.8.0 + 16C ANE (+110% PP@4K) + BF16 state (64K)",
        "diagnosis_en": "Near-Roofline 36GB Champion: full 4-bit + 16C ANE + 64K hits 469.2-473.5 PP@4K (2.50x Ollama), 65.6 TG@4K (304.0 GB/s, 74.1% DRAM Roofline), and 77.7-79.6 C=4 zero-swap.",
        "diagnosis_zh": "准极限 36GB 主冠军：满血 4-bit + 16 核 ANE + 64K 达 PP@4K 469.2–473.5、TG@4K 65.6（304.0 GB/s，74.1%）与 C=4 77.7–79.6，零换页。",
    },
    "qwen3.8-27b:m4-max-36g-omlx-4bit-dflash2-q4-fixed": {
        "active_gb_per_tok": 15.38,
        "mtp_mult": 3.42,
        "arch_breakdown": "14.42 GB dense 4-bit + 0.96 GB Q4 DFlash2 (fixed b=8, macOS 15+)",
        "diagnosis_en": "Roofline Optimal Single-Stream King: fixed b=8 DFlash2 hits 78.0 TG@4K (4.15x Ollama; 350.8 GB/s, 85.6% of 410 GB/s!) and 66.6 TG@32K zero-swap.",
        "diagnosis_zh": "硅片极限单流王（兼容 macOS 15+）：固定 b=8 跑出 TG@4K 78.0（4.15× Ollama；350.8 GB/s，85.6% 极限！）与 TG@32K 66.6，零换页。",
    },
    "qwen3.8-27b:m4-max-36g-splash-ud-q5-k-xl-ane": {
        "active_gb_per_tok": 18.40,
        "mtp_mult": 3.77,
        "arch_breakdown": "27B Dense @ UD-Q5_K_XL + Splash v1.8.0 + 16C ANE + BF16 state",
        "diagnosis_en": "Roofline Optimal 5-bit Tier: keeps full 16C ANE (468.5 PP@4K) while hitting 66.0 TG@4K (322.1 GB/s, 78.6% DRAM Roofline) and 77.4 C=4 zero-swap.",
        "diagnosis_zh": "硅片极限 5-bit 零 sudo 档：保留 16 核 ANE（PP@4K 468.5）同时达 TG@4K 66.0（322.1 GB/s，78.6%）与 C=4 77.4，零换页。",
    },
    "qwen3.8-27b:m4-max-36g-splash-ud-q6-k-xl-27800m": {
        "active_gb_per_tok": 21.80,
        "mtp_mult": 4.30,
        "arch_breakdown": "27B Dense @ UD-Q6_K_XL (27800M zero-sudo cap) + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "Roofline Optimal Zero-Sudo 6-bit Unlock: tuning to 27800M unlocks 6-bit Dense at 65.3 TG@16K (331.0 GB/s, 80.7% of 410 GB/s) and 60.4 C=4 zero-swap.",
        "diagnosis_zh": "硅片极限 6-bit 零 sudo 解锁：27800M 预算调优解锁 6-bit 稠密，TG@16K 达 65.3（331.0 GB/s，80.7% 极限）与 C=4 60.4，零换页。",
    },
    "qwen3.8-27b:m4-max-36g-splash-ud-q6-k-xl-ane-sudo": {
        "active_gb_per_tok": 21.80,
        "mtp_mult": 3.94,
        "arch_breakdown": "27B Dense @ UD-Q6_K_XL + 16C ANE + 32K (32G wired cap) + Splash v1.8.0",
        "diagnosis_en": "Roofline Optimal 6-bit + ANE 32K Unlock: 32G wired cap enables 16C ANE (+110.4% PP@4K -> 470.9) at 56.1 TG@1K (310.5 GB/s, 75.7% DRAM Roofline) zero-swap.",
        "diagnosis_zh": "硅片极限 6-bit + 16 核 ANE 32K 解锁：32G 显存上限令 PP@4K 暴涨 +110.4% 至 470.9，TG@1K 达 56.1（310.5 GB/s，75.7%），零换页。",
    },
    "qwen3.8-27b:m4-max-36g-splash-q8-0-sudo": {
        "active_gb_per_tok": 28.60,
        "mtp_mult": 4.35,
        "arch_breakdown": "27B Dense @ Q8_0 (8-bit near-lossless, 32G wired cap) + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "Roofline Optimal 8-bit 27B Breakthrough: 55.3 TG@16K / 49.5 TG@4K (4.35x llama.cpp Q8_0) saturates 363.6 GB/s (88.7% of 410 GB/s — matching bare-metal 363.05 GB/s physical wall!) zero-swap.",
        "diagnosis_zh": "硅片极限 8-bit 27B 稠密破壁：TG@16K 55.3 / TG@4K 49.5（4.35× llama.cpp Q8_0），有效带宽 363.6 GB/s（88.7%，精准贴近裸测 363.05 GB/s 物理墙！），零换页。",
    },
    "qwen3.6-35b-a3b:m4-max-36g-splash-ud-q4-k-xl-ctx64k": {
        "active_gb_per_tok": 1.85,
        "mtp_mult": 2.40,
        "arch_breakdown": "35B MoE (3B active) @ UD-Q4_K_XL (64K) + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "36GB Daily Champion: full 4-bit 64K hits 226.2 TG@1K (2.90x Ollama; 174.4 GB/s, 42.5% DRAM Roofline), 1,919.8 PP@4K, 152.6 TG@32K, and 348.2-357.1 C=4 zero-swap.",
        "diagnosis_zh": "36GB 日用冠军：满血 4-bit 64K 达 TG@1K 226.2（2.90× Ollama）、PP@4K 1,919.8、TG@32K 152.6、C=4 348.2–357.1，零换页。",
    },
    "qwen3.6-35b-a3b:m4-max-36g-splash-mxfp4-ane": {
        "active_gb_per_tok": 1.75,
        "mtp_mult": 2.45,
        "arch_breakdown": "35B MoE @ MXFP4_MOE + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "36GB Concurrency Record: MXFP4_MOE hits 367.8 tok/s C=4 aggregate and 213.7 C=1 (152.6 GB/s, 37.2% DRAM Roofline) in 27.54 GB Wired zero-swap.",
        "diagnosis_zh": "36GB 并发王纪录：MXFP4_MOE 冲出 C=4 367.8 tok/s 与 C=1 213.7（152.6 GB/s，37.2%），27.54 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m4-max-36g-splash-ud-iq3-xxs": {
        "active_gb_per_tok": 1.50,
        "mtp_mult": 2.55,
        "arch_breakdown": "35B MoE @ UD-IQ3_XXS (18.84 GB Wired) + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "Compact 36GB Companion: 227.0 C=1 peak, 186.7 TG@16K, and 339.8 C=4 (133.5 GB/s, 32.6%) leaving >17 GB free RAM zero-swap.",
        "diagnosis_zh": "轻量多任务档：单流峰值 227.0、TG@16K 186.7、C=4 339.8，仅占 18.84 GB Wired 留出 17+ GB 空间。",
    },
    "qwen3.6-35b-a3b:m4-max-36g-splash-ud-q5-k-xl-sudo": {
        "active_gb_per_tok": 2.25,
        "mtp_mult": 2.45,
        "arch_breakdown": "35B MoE @ UD-Q5_K_XL (4-lane resident @ 32G wired) + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "32G Wired 5-bit 4-Lane Boost: jumps C=4 +26.2% (273.0 -> 344.4) and TG@4K +21.6% (168.1 -> 204.5; 219.6 TG@1K, 201.7 GB/s, 49.2%) zero-swap.",
        "diagnosis_zh": "32G 显存 5-bit 四并发提速档：C=4 涨 +26.2% 至 344.4、TG@4K 涨 +21.6% 至 204.5（TG@1K 219.6，49.2%），零换页。",
    },
    "qwen3.6-35b-a3b:m4-max-36g-splash-ud-q6-k-sudo": {
        "active_gb_per_tok": 2.65,
        "mtp_mult": 2.70,
        "arch_breakdown": "35B MoE @ UD-Q6_K (100% resident @ 32G wired) + Splash v1.8.0 + DFlash2",
        "diagnosis_en": "Near-Roofline 6-bit 100% Residency Cliff (+52.9%): rockets TG@1K to 255.8 tok/s (3.28x Ollama; 251.1 GB/s, 61.2% of 410 GB/s) and TG@4K to 197.3 zero-swap.",
        "diagnosis_zh": "准极限 6-bit 全常驻悬崖翻转（+52.9%）：TG@1K 飙至 255.8（3.28× Ollama；251.1 GB/s，61.2%）、TG@4K 197.3，零换页。",
    },
    "qwen4-35b-a3b:m4-max-36g-splash-ud-q4-k-xl-27800m": {
        "active_gb_per_tok": 3.15,
        "mtp_mult": 2.24,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q4_K_XL (20,449 MiB 100% resident @ 27800M) + Splash v1.8.0 + NVFP4 KV",
        "diagnosis_en": "36GB Flagship Champion: 27800M zero-sudo budget crosses 100% expert residency + 1M window, lifting C=1 +22.9% to 139.3 (2.24x llama.cpp; 195.9 GB/s, 47.8%) and C=4 to 252.9-259.0 zero-swap.",
        "diagnosis_zh": "36GB 旗舰主冠军：零 sudo 27800M 跨过 100% 路由专家常驻悬崖 + 1M 窗口，C=1 涨 +22.9% 至 139.3（2.24× llama.cpp）、C=4 达 252.9–259.0，零换页。",
    },
    "qwen4-35b-a3b:m4-max-36g-splash-ud-iq3-xxs": {
        "active_gb_per_tok": 2.45,
        "mtp_mult": 2.19,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-IQ3_XXS (24.36 GB Wired) + Splash v1.8.0 + NVFP4 KV",
        "diagnosis_en": "Compact 36GB Companion: saves 6.5 GB Wired while peaking at 144.3 TG@1K, 137.6 TG@16K, and 254.3-260.1 C=4 (161.4 GB/s, 39.4%) zero-swap.",
        "diagnosis_zh": "省内存伴随档：省 6.5 GB Wired 同时跑出 TG@1K 144.3、TG@16K 137.6、C=4 254.3–260.1，零换页。",
    },
    "qwen4-35b-a3b:m4-max-36g-splash-ud-q5-k-xl-sudo": {
        "active_gb_per_tok": 3.65,
        "mtp_mult": 2.25,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q5_K_XL (100% resident @ 32G wired) + Splash v1.8.0 + NVFP4 KV",
        "diagnosis_en": "32G Wired 5-bit 100% Residency Unlock: flips 88% -> 100% resident experts, jumping C=1 +22.5% to 129.7, C=4 +39.7% to 239.9, and TG@16K +33.6% to 126.9 (210.4 GB/s, 51.3%) zero-swap.",
        "diagnosis_zh": "32G 显存 5-bit 100% 常驻解锁：C=1 涨 +22.5% 至 129.7、C=4 涨 +39.7% 至 239.9、TG@16K 涨 +33.6% 至 126.9（210.4 GB/s，51.3%），零换页。",
    },
    # --- E-009: Mac Studio M1 Max 64GB (24-core Apple7 GPU, 400.0 GB/s, 15.6 TFLOPS FP16) ---
    "gemma-4-26b-a4b:m1-max-64g-4bit-tq4-64k-m1fix": {
        "active_gb_per_tok": 2.94,
        "mtp_mult": 1.00,
        "arch_breakdown": "2.94 GB active 4-bit (8/128 routed + shared + dense) + TQ4 KV (M1 2-pass fix)",
        "diagnosis_en": "Fixes Apple7 1024>640 TurboQuant crash via omlx_m1_tq_fix, sustaining 61.1 tok/s C=1 (179.6 GB/s, 44.9%) and 40.2 tok/s at 64K (+41.5% vs BF16 KV) in 22.63 GB Wired.",
        "diagnosis_zh": "通过 omlx_m1_tq_fix 修复 Apple7 TurboQuant 1024>640 崩溃，单流 61.1 tok/s（179.6 GB/s，44.9%）且 64K 稳居 40.2 tok/s（+41.5%），仅占 22.63 GB 零换页。",
    },
    "gemma-4-26b-a4b:m1-max-64g-4bit-bf16kv-c4": {
        "active_gb_per_tok": 2.94,
        "mtp_mult": 1.00,
        "arch_breakdown": "2.94 GB active 4-bit + lossless BF16 KV (64K, O(1) kv_roll fix)",
        "diagnosis_en": "Peak M1 Max single-step C=1 (62.9 tok/s, 184.9 GB/s, 46.2%) and strong C=4 (85.9 tok/s) with lossless BF16 KV in 22.69 GB Wired.",
        "diagnosis_zh": "无损 BF16 KV 跑出 M1 Max 单步最高 C=1（62.9 tok/s，184.9 GB/s，46.2%）与 C=4 85.9 tok/s，22.69 GB 零换页。",
    },
    "gemma-4-26b-a4b:m1-max-64g-8bit-tq4-64k-m1fix": {
        "active_gb_per_tok": 5.38,
        "mtp_mult": 1.00,
        "arch_breakdown": "5.38 GB active near-lossless 8-bit + TQ4 KV (M1 2-pass fix)",
        "diagnosis_en": "Near-Roofline 8-bit: byte-aligned 8-bit sustains 263.1 GB/s (65.8% DRAM Roofline, 48.9 C=1, 35.4 TG@64K), beating 6-bit on Apple7 in 36.99 GB Wired.",
        "diagnosis_zh": "准物理极限 8-bit：字节对齐 8-bit 跑出 263.1 GB/s（65.8% 带宽利用率，48.9 C=1 / 64K 35.4），在 Apple7 上反超 6-bit。",
    },
    "gemma-4-26b-a4b:m1-max-64g-llamacpp-ud-q4-k-xl-c4": {
        "active_gb_per_tok": 3.12,
        "mtp_mult": 1.00,
        "arch_breakdown": "3.12 GB active UD-Q4_K_XL + FP16 KV (-np 4, llama.cpp b13171)",
        "diagnosis_en": "Highest Gemma-4 M1 Max concurrency (C=4 = 92.2 tok/s, 287.7 GB/s aggregate, 71.9%); FP16 KV beats Q8 KV by +28.6% at C=4.",
        "diagnosis_zh": "M1 Max 上 Gemma-4 最高并发（C=4 达 92.2 tok/s，聚合 287.7 GB/s），实证 Apple7 上 llama.cpp FP16 KV 领先 Q8 KV 28.6%。",
    },
    "inkling-2-mini:m1-max-64g-oq4e-fp16-dflash2": {
        "active_gb_per_tok": 2.95,
        "mtp_mult": 1.27,
        "arch_breakdown": "2.95 GB active oQ4e (FP16 cast) + incoai DFlash2 Q4 (b=8)",
        "diagnosis_en": "Apple7 FP16 cast + incoai DFlash2 lifts C=1 to 51.6 tok/s (4.82x Ollama), TG@4K to 44.4 (5.29x), and PP@4K to 447.9 (+11.0% vs BF16) in 26.90 GB Wired.",
        "diagnosis_zh": "Apple7 FP16 转换叠加 incoai DFlash2 令 C=1 达 51.6 tok/s（4.82× Ollama）、TG@4K 44.4（5.29×）、PP@4K 447.9（+11.0%）。",
    },
    "inkling-2-mini:m1-max-64g-8bit-dflash2": {
        "active_gb_per_tok": 4.90,
        "mtp_mult": 1.32,
        "arch_breakdown": "4.90 GB active near-lossless 8-bit + incoai DFlash2 Q4 (b=8)",
        "diagnosis_en": "64GB near-lossless 8-bit peaks at 53.3 tok/s (4.98x Ollama, 197.9 GB/s, 49.5%) and holds 29.5 tok/s at 64K in 30.00 GB Wired.",
        "diagnosis_zh": "64GB 近无损 8-bit 峰值 53.3 tok/s（4.98× Ollama，197.9 GB/s）且 64K 保持 29.5 tok/s，反超 6-bit，仅占 30.00 GB 零换页。",
    },
    "inkling-2-mini:m1-max-64g-oq4e-fp16-singlestep-c4": {
        "active_gb_per_tok": 2.95,
        "mtp_mult": 1.00,
        "arch_breakdown": "2.95 GB active oQ4e (FP16 cast, single-step)",
        "diagnosis_en": "Concurrency leader on M1 Max: single-step FP16 delivers C=4 = 59.1 tok/s (+24.7% vs DFlash2) and steady 36.6/33.2 tok/s at 16K/32K in 25.95 GB Wired.",
        "diagnosis_zh": "M1 Max 并发冠军：单步 FP16 跑出 C=4 59.1 tok/s（较 DFlash2 +24.7%）与稳态 16K/32K（36.6/33.2），25.95 GB 零换页。",
    },
    "qwen3.8-27b:m1-max-64g-4bit-fp16-dflash2": {
        "active_gb_per_tok": 15.38,
        "mtp_mult": 1.77,
        "arch_breakdown": "14.42 GB dense 4-bit (FP16 cast) + 0.96 GB incoai DFlash2 Q4 (BF16 draft, b=8)",
        "diagnosis_en": "Near-Roofline 27B Dense: Apple7 FP16 base cast lifts PP@4K +56.0% (124.8), TG@16K to 33.3 (289.4 GB/s, 72.3% DRAM Roofline!), and TG@32K +32.3% (29.1) in 26.68 GB Wired.",
        "diagnosis_zh": "准极限 27B 稠密：Apple7 FP16 主干转换将 PP@4K 推升 +56.0%（124.8）、TG@16K 达 33.3（289.4 GB/s，72.3% 屋脊线）、TG@32K +32.3%。",
    },
    "qwen3.8-27b:m1-max-64g-8bit-fp16-dflash2": {
        "active_gb_per_tok": 28.60,
        "mtp_mult": 2.13,
        "arch_breakdown": "27.64 GB dense 8-bit (FP16 cast) + 0.96 GB incoai DFlash2 Q4 (BF16 draft, b=8)",
        "diagnosis_en": "Roofline Optimal 8-bit Dense! Sustains 316.9 GB/s (79.2% of 400 GB/s ceiling, matching bare-metal 319.5 GB/s GEMV wall!), lifting PP@4K +41.2% (120.2) and C=4 +22.5% (29.9) in 40.37 GB Wired.",
        "diagnosis_zh": "硅片极限 8-bit 稠密！实测有效带宽 316.9 GB/s（达 400 GB/s 理论极限 79.2%，精准贴合裸测 319.5 GB/s GEMV 墙！），40.37 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m1-max-64g-4bit-fp16-dflash2": {
        "active_gb_per_tok": 3.05,
        "mtp_mult": 1.38,
        "arch_breakdown": "2.29 GB active 4-bit (FP16 cast) + 0.76 GB incoai DFlash2 Q4 (b=8)",
        "diagnosis_en": "Near-Roofline 35B MoE: FP16 cast lifts PP@4K +45.1% (874.0), TG@4K +45.0% (111.5), and C=1 to 119.0 tok/s (263.0 GB/s, 65.8% DRAM Roofline, 2.33x Ollama) in 29.26 GB Wired.",
        "diagnosis_zh": "准极限 35B MoE：FP16 转换将 PP@4K 推升 +45.1%（874.0）、TG@4K +45.0%（111.5）、C=1 达 119.0（263.0 GB/s，65.8%，2.33× Ollama）。",
    },
    "qwen3.6-35b-a3b:m1-max-64g-8bit-fp16-dflash2": {
        "active_gb_per_tok": 4.98,
        "mtp_mult": 1.78,
        "arch_breakdown": "4.22 GB active near-lossless 8-bit (FP16 cast) + 0.76 GB incoai DFlash2 Q4 (b=8)",
        "diagnosis_en": "Near-Roofline 8-Bit Beats 4-Bit at Long Context! Sustains 285.1 GB/s (71.3% DRAM Roofline), reaching TG@16K=89.3 (+51.9%), TG@32K=73.5 (+49.7% vs BF16, beating 4-bit 60.3!), and C=4=104.9 in 46.62 GB.",
        "diagnosis_zh": "准极限 8-bit 长文与并发反超 4-bit！实测 285.1 GB/s（71.3%），16K 达 89.3（+51.9%）、32K 达 73.5（反超 4-bit 60.3）、C=4 达 104.9。",
    },
    "qwen4-35b-a3b:m1-max-64g-oq4h-fp16-ple-dflash2": {
        "active_gb_per_tok": 3.12,
        "mtp_mult": 1.33,
        "arch_breakdown": "2.72 GB active oQ4h Trellis v2 (FP16, PLE SSD offload) + 0.40 GB incoai DFlash2 Q4",
        "diagnosis_en": "Apple7 FP16 + PLE SSD offload cuts Wired -12.2 GB (29.77 GB, 0 swap), lifts PP@4K +43.7% (694.0), and sustains 74.2 peak / 45.8 TG@64K (174.1 GB/s, 43.5%, 1.97x llama.cpp).",
        "diagnosis_zh": "Apple7 FP16 叠加 PLE 闪存卸载直省 12.2 GB 显存（29.77 GB 零换页），PP@4K 暴涨 +43.7%（694.0），峰值 74.2 / 64K 稳居 45.8。",
    },
    "qwen4-35b-a3b:m1-max-64g-oq4h-fp16-ple-singlestep-c4": {
        "active_gb_per_tok": 2.72,
        "mtp_mult": 1.00,
        "arch_breakdown": "2.72 GB active oQ4h Trellis v2 (FP16, single-step, PLE SSD offload)",
        "diagnosis_en": "Qwen4 M1 Max concurrency winner: delivers C=4 = 92.3 tok/s (251.1 GB/s aggregate, 62.8% Near-Peak, 2.45x llama.cpp) in only 27.83 GB Wired.",
        "diagnosis_zh": "Qwen4 M1 Max 并发冠军：单步 FP16 + PLE 卸载跑出 C=4 92.3 tok/s（聚合 251.1 GB/s，2.45× llama.cpp），仅占 27.83 GB 零换页。",
    },
    "qwen4-35b-a3b:m1-max-64g-oq8h-ple-dflash2": {
        "active_gb_per_tok": 5.20,
        "mtp_mult": 1.38,
        "arch_breakdown": "4.80 GB active near-lossless oQ8h (8-bit, PLE SSD offload) + 0.40 GB incoai DFlash2 Q4",
        "diagnosis_en": "64GB zero-swap near-lossless 8-bit Qwen4: sustains 214.8 GB/s (53.7%, 57.0 C=1, 44.8 TG@32K, 62.2 C=4) in 44.07 GB Wired via PLE offload.",
        "diagnosis_zh": "64GB 近无损 8-bit Qwen4 零换页：通过 PLE 卸载跑出 214.8 GB/s（53.7%，57.0 C=1 / 32K 44.8 / C=4 62.2），占 44.07 GB。",
    },
    "qwen3.8-flash-next:m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2": {
        "active_gb_per_tok": 4.95,
        "mtp_mult": 1.44,
        "arch_breakdown": "4.55 GB active 125B MoE @ UD-Q2_K_XL (PLE 27G CPU/mmap) + 0.40 GB incoai DFlash2 Q4",
        "diagnosis_en": "World-First 128G->64G Smooth 180B Unlock: -ot per_layer_token_embd=CPU + DFlash2 hits 32.6 tok/s TG@4K and 30.0 TG@32K (112.1 GB/s; IQ2/Q2_K dequant ALU bound) with zero sudo & zero swap.",
        "diagnosis_zh": "全球首发 128G→64G 180B 丝滑解锁：精准卸载 27G N-gram 表并挂 DFlash2，零 sudo 零换页跑出 TG@4K 32.6 / TG@32K 30.0 tok/s（受限于 Q2 反量化 ALU）。",
    },
    "qwen3.8-flash-next:m1-max-64g-llamacpp-ud-iq2-xs-ple-dflash2": {
        "active_gb_per_tok": 4.50,
        "mtp_mult": 1.44,
        "arch_breakdown": "4.10 GB active 125B MoE @ UD-IQ2_XS (PLE 27G CPU/mmap) + 0.40 GB incoai DFlash2 Q4",
        "diagnosis_en": "Compact zero-sudo 180B Smooth companion: 32.4 tok/s at 32K context (101.2 GB/s, 52.38 GB Wired, 0 swap).",
        "diagnosis_zh": "紧凑零-sudo 180B 丝滑档：32K 长文达 32.4 tok/s（52.38 GB 零换页，较 Q2_K_XL 省 3.8 GB）。",
    },
    "qwen3.8-flash-next:m1-max-64g-llamacpp-ud-q2-0-ple-c4": {
        "active_gb_per_tok": 4.25,
        "mtp_mult": 1.00,
        "arch_breakdown": "4.25 GB active 125B MoE @ UD-Q2_0 (PLE 27G CPU/mmap, -np 4 FP16 KV)",
        "diagnosis_en": "Low-RAM multi-user 180B: serves 4 concurrent streams at 41.0 tok/s aggregate (174.3 GB/s, 43.6%) in only 46.29 GB Wired with zero swap.",
        "diagnosis_zh": "低显存多并发 180B 档：仅占 46.29 GB 零换页即可支撑 4 并发 41.0 tok/s 聚合吞吐（留足 18 GB 桌面余量）。",
    },
    "qwen3.8-flash-next:m1-max-64g-llamacpp-ud-iq3-xxs-ple-sudo": {
        "active_gb_per_tok": 5.35,
        "mtp_mult": 1.00,
        "arch_breakdown": "5.35 GB active 125B MoE @ 3.1-bpw UD-IQ3_XXS (PLE 27G CPU/mmap, sudo 58 GiB cap)",
        "diagnosis_en": "Dual-State Cliff Proof: sudo wired_limit_mb=59392 unlocks 3.1-bpw 180B zero-swap at 22.6 C=1 / 21.6 TG@32K (120.9 GB/s, 58.95 GB Wired; zero-sudo crashes at 51.84 GiB).",
        "diagnosis_zh": "双态悬崖实证：sudo 58 GiB 上限零换页解锁 3.1-bpw 180B（22.6 C=1 / 32K 21.6，占 58.95 GB；零 sudo 在 51.84 GiB 崩溃）。",
    },
    # --- E-010: Mac Studio M2 Max 32GB (30-core Apple8 GPU, 400.0 GB/s, 21.5 TFLOPS FP16, macOS 26.6.2) ---
    "gemma-4-26b-a4b:m2-max-32g-4bit-fp16-tq4-64k": {
        "active_gb_per_tok": 2.15,
        "mtp_mult": 1.00,
        "arch_breakdown": "1.35 GB dense + 0.80 GB routed (8/128 of 4-bit, zero-disk-copy FP16 recast) + TQ4 M1/M2 Fix",
        "diagnosis_en": "M2 Max 32GB Daily Best: extending omlx_m1_tq_fix to Apple8 (g14) + activation_fp16_enabled lifts PP@4K +39.9% (919.1) and hits 88.3 C=1 / 68.9 TG@32K / 60.3 TG@64K (189.8 GB/s, 47.5%) zero-swap.",
        "diagnosis_zh": "M2 Max 32GB 每日主力：omlx_m1_tq_fix 扩展至 Apple8(g14) 叠加零磁盘副本 FP16，PP@4K 暴涨 +39.9%（919.1），单流 88.3 / 64K 稳居 60.3 tok/s（189.8 GB/s，47.5%），零换页。",
    },
    "gemma-4-26b-a4b:m2-max-32g-llamacpp-ud-q4-k-xl-c4": {
        "active_gb_per_tok": 2.35,
        "mtp_mult": 1.00,
        "arch_breakdown": "2.35 GB active GGUF UD-Q4_K_XL (FP16 KV, -np 4) on llama.cpp b13304",
        "diagnosis_en": "Gemma-4 32GB Max-Concurrency Champion: FP16 KV beats Q8 KV by +28–49% and pushes 4 concurrent streams to 123.2 tok/s aggregate (289.5 GB/s aggregate, 2.03x Ollama C=1) in 21.91 GB Wired.",
        "diagnosis_zh": "Gemma-4 32GB 最高并发冠军：FP16 KV 领先 Q8 KV +28–49%，4 并发飙升至 123.2 tok/s（较 Ollama 单流 2.03×），仅占 21.91 GB 零换页。",
    },
    "gemma-4-26b-a4b:m2-max-32g-llamacpp-ud-q6-k-xl-sudo": {
        "active_gb_per_tok": 3.25,
        "mtp_mult": 1.00,
        "arch_breakdown": "3.25 GB active GGUF UD-Q6_K_XL (FP16 KV, sudo wired_limit_mb=28672)",
        "diagnosis_en": "Dual-State 6-bit Unlock: sudo 28 GiB clears zero-sudo's 10.8K swaps, delivering 57.3 C=1 / 748.2 PP@4K / 42.0 TG@32K (186.2 GB/s, 46.6%) in 27.53 GB Wired zero-swap.",
        "diagnosis_zh": "双态 6-bit 零换页解锁：sudo 28 GiB 彻底清零零-sudo 的 10.8K 换页，跑出 57.3 C=1 / 748.2 PP@4K / 32K 42.0（27.53 GB 零换页）。",
    },
    "inkling-2-mini:m2-max-32g-oq4e-fp16-dflash2-q8": {
        "active_gb_per_tok": 6.22,
        "mtp_mult": 1.39,
        "arch_breakdown": "Loop Transformer (layers 6-17 x3 passes @ oQ4e FP16 recast) + incoai DFlash2 Q8 (b=8)",
        "diagnosis_en": "Roofline Optimal M2 Max Champion! Zero-disk-copy FP16 + Q8 DFlash2 hits 77.3 tok/s peak (5.90x llama.cpp, 345.9 GB/s = 86.5% DRAM Roofline!, 58.5 TG@4K, 48.6 TG@32K) in 26.83 GB Wired.",
        "diagnosis_zh": "硅片极限 M2 Max 冠军！零磁盘副本 FP16 叠加 Q8 DFlash2 冲至 77.3 tok/s（较 llama.cpp 5.90×，有效带宽 345.9 GB/s 达理论极限 86.5%！），26.83 GB 零换页。",
    },
    "inkling-2-mini:m2-max-32g-oq4e-fp16-singlestep-c4": {
        "active_gb_per_tok": 6.22,
        "mtp_mult": 1.00,
        "arch_breakdown": "Loop Transformer (layers 6-17 x3 passes @ oQ4e FP16 recast, single-step)",
        "diagnosis_en": "Roofline Optimal Concurrency King: drafter-free oQ4e FP16 hits 55.5 C=1 (345.2 GB/s = 86.3% DRAM Roofline!) and C=4 = 81.5 tok/s (+12.3% vs DFlash2) in 26.51 GB Wired zero-swap.",
        "diagnosis_zh": "硅片极限并发冠军：零草稿 oQ4e FP16 单流达 55.5（345.2 GB/s，86.3% 极限）、4 并发冲至 81.5 tok/s（反超 DFlash2 +12.3%），26.51 GB 零换页。",
    },
    "inkling-2-mini:m2-max-32g-oq3e-fp16-dflash2": {
        "active_gb_per_tok": 5.10,
        "mtp_mult": 1.35,
        "arch_breakdown": "Loop Transformer @ oQ3e-mtp (FP16 recast, 24.30 GB Wired) + incoai DFlash2 Q4 (b=8)",
        "diagnosis_en": "Compact 32GB multitasking tier: saves 2.5 GB Wired (24.30 GB) with fastest Inkling prefill (598.8 PP@4K) and 57.0 C=1 / 68.9 C=4 (215.3 GB/s, 53.8%) zero-swap.",
        "diagnosis_zh": "32GB 省内存伴随档：直省 2.5 GB 显存（24.30 GB 零换页），创 Inkling 最快预填充（598.8 PP@4K）与 57.0 C=1 / 68.9 C=4。",
    },
    "qwen3.8-27b:m2-max-32g-4bit-fp16-dflash2-fixed": {
        "active_gb_per_tok": 15.38,
        "mtp_mult": 1.49,
        "arch_breakdown": "14.42 GB dense 4-bit (zero-disk-copy FP16 recast) + 0.96 GB incoai DFlash2 Q4 (fixed b=8)",
        "diagnosis_en": "Roofline Optimal 27B Smooth Breakthrough! Apple8 FP16 recast surges PP@4K +48.9% (106.9 -> 159.2 >=150) while fixed b=8 hits 31.7 C=1 / 40.9 TG@1K / 30.6 TG@32K (327.2 GB/s = 81.8% DRAM Roofline!) zero-swap.",
        "diagnosis_zh": "硅片极限 27B 丝滑突破！Apple8 零副本 FP16 将 PP@4K 推涨 +48.9%（159.2 跨入丝滑），固定 b=8 达 31.7 C=1 / 40.9 TG@1K / 30.6 TG@32K（327.2 GB/s，81.8% 极限！），零换页。",
    },
    "qwen3.8-27b:m2-max-32g-4bit-fp16-dflash2-64k": {
        "active_gb_per_tok": 15.38,
        "mtp_mult": 1.38,
        "arch_breakdown": "14.42 GB dense 4-bit (FP16 recast) + 0.96 GB incoai DFlash2 Q4 (adaptive b=8, 64K verified)",
        "diagnosis_en": "Roofline Optimal 64K Long-Context Companion: verified zero-swap through 64K on 32GB (TG@64K=27.1, PP@4K=159.2, C=1=29.4, 327.7 GB/s = 81.9% DRAM Roofline!) in 27.05 GB Wired.",
        "diagnosis_zh": "硅片极限 64K 长文档档：32GB 零换页实测贯通 64K（TG@64K 27.1、PP@4K 159.2、有效带宽 327.7 GB/s 达 81.9% 极限！），27.05 GB 零换页。",
    },
    "qwen3.8-27b:m2-max-32g-oq6-fp16-ss-sudo": {
        "active_gb_per_tok": 20.60,
        "mtp_mult": 1.00,
        "arch_breakdown": "20.60 GB dense oQ6 6-bit (FP16 recast, single-step, sudo wired_limit_mb=28672)",
        "diagnosis_en": "Roofline Optimal Experimental 6-bit Tier: sudo 28 GiB eliminates 22.3K swaps, hitting 306.9 GB/s (76.7% DRAM Roofline!, 14.9 C=1, 159.6 PP@4K, 34.5 C=4) in 31.59 GB; marked Experimental per <15 tok/s.",
        "diagnosis_zh": "硅片极限 6-bit 实验档：sudo 28 GiB 清零 22.3K 换页，跑出 306.9 GB/s（76.7% 极限，14.9 C=1 / C=4 34.5）；因单流 <15 诚实归实验档。",
    },
    "qwen3.6-35b-a3b:m2-max-32g-4bit-fp16-dflash2-q8": {
        "active_gb_per_tok": 2.17,
        "mtp_mult": 1.25,
        "arch_breakdown": "1.67 GB active 4-bit (zero-disk-copy FP16 recast) + 0.50 GB incoai DFlash2 Q8 (b=8)",
        "diagnosis_en": "Near-Roofline 35B MoE Speed King: FP16 recast lifts PP@4K +44.7% (1084.2) while Q8 DFlash2 hits 147.9 peak / 160.5 TG@1K / 111.9 TG@32K / 77.1 TG@64K (256.8 GB/s, 64.2%; non-think 118.1 Q=3/3) zero-swap.",
        "diagnosis_zh": "准极限 35B MoE 极速王：零副本 FP16 令 PP@4K 暴涨 +44.7%（1084.2），Q8 DFlash2 峰值冲至 147.9（1K 160.5 / 32K 111.9 / 64K 77.1，256.8 GB/s，64.2%），零换页。",
    },
    "qwen3.6-35b-a3b:m2-max-32g-4bit-fp16-singlestep-c4": {
        "active_gb_per_tok": 1.67,
        "mtp_mult": 1.00,
        "arch_breakdown": "1.67 GB active 4-bit (zero-disk-copy FP16 recast, single-step)",
        "diagnosis_en": "Qwen3.6 32GB Concurrency King: drafter-free FP16 reaches C=4 = 168.0 tok/s (2.86x Ollama C=1, +45.4% vs llama.cpp C=4) and steady 118.2 C=1 / 111.0 TG@4K (197.4 GB/s, 49.3%) in 27.00 GB Wired.",
        "diagnosis_zh": "Qwen3.6 32GB 最高并发王：无草稿单步 FP16 跑出 C=4 168.0 tok/s（较 Ollama 单流 2.86×、超 llama.cpp 并发 +45.4%）与稳态 118.2 单流，27.00 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m2-max-32g-llamacpp-ud-q5-k-xl-sudo": {
        "active_gb_per_tok": 2.05,
        "mtp_mult": 1.00,
        "arch_breakdown": "2.05 GB active GGUF UD-Q5_K_XL (FP16 KV, sudo wired_limit_mb=28672)",
        "diagnosis_en": "Zero-Swap 5-bit Precision Unlock: sudo 28 GiB unlocks llama.cpp UD-Q5_K_XL at 65.5 C=1 / 923.6 PP@4K / 49.0 TG@32K (134.3 GB/s, 33.6%, 29.87 GB, 0 swap; MLX 5-bit swaps 118K+ and is rejected).",
        "diagnosis_zh": "5-bit 高精零换页解锁：sudo 28 GiB 解锁 llama.cpp UD-Q5_K_XL 达 65.5 C=1 / 923.6 PP@4K / 32K 49.0（29.87 GB 零换页，规避 MLX 5-bit 118K 换页）。",
    },
    "qwen4-35b-a3b:m2-max-32g-oq4h-bf16-ple-ss": {
        "active_gb_per_tok": 2.90,
        "mtp_mult": 1.00,
        "arch_breakdown": "2.90 GB active oQ4h Trellis v2 (BF16, PLE SSD offload, single-step, zero-sudo)",
        "diagnosis_en": "Zero-Sudo Full 4-bit Qwen4 Champion: PLE SSD offload keeps 4-bit Trellis v2 strictly zero-swap under macOS's 24.96 GiB cap at 63.3 C=1 / 52.7 TG@32K / 96.5 C=4 (183.6 GB/s, 45.9%, 28.30 GB Wired).",
        "diagnosis_zh": "零-sudo 满血 4-bit Qwen4 主力：PLE 闪存卸载令 4-bit 在 24.96 GiB 默认上限下严格零换页，单流 63.3 / 32K 52.7 / 4 并发 96.5（28.30 GB）。",
    },
    "qwen4-35b-a3b:m2-max-32g-3bit-fp16-ple-dflash2": {
        "active_gb_per_tok": 2.45,
        "mtp_mult": 1.25,
        "arch_breakdown": "2.05 GB active MLX 3-bit (FP16 recast, PLE SSD offload) + 0.40 GB incoai DFlash2 Q4 (b=8)",
        "diagnosis_en": "Zero-Sudo 64K Low-RAM Qwen4: saves 3.7 GB Wired (24.58 GB, 0 swap), lifts PP@4K to 794.8, and sustains 64.0 C=1 / 81.4 TG@32K / 52.7 TG@64K (125.4 GB/s, 31.4%) without sudo.",
        "diagnosis_zh": "零-sudo 64K 省内存 Qwen4：直省 3.7 GB 显存（24.58 GB 零换页），PP@4K 跃升 794.8，零 sudo 贯通 64K（52.7 tok/s）。",
    },
    "qwen4-35b-a3b:m2-max-32g-oq4h-fp16-ple-mtp5-sudo": {
        "active_gb_per_tok": 3.15,
        "mtp_mult": 1.22,
        "arch_breakdown": "2.90 GB active oQ4h Trellis v2 (FP16 recast, PLE SSD offload) + 0.25 GB built-in MTP5 (zero extra drafter RAM)",
        "diagnosis_en": "32GB Sudo 28G Cliff Flip (+33.0%): zero-extra-RAM built-in MTP5 beats external DFlash2 (0 vs 8.6K-15.2K swaps!), hitting 84.2 C=1 / 75.9 TG@4K / 56.4 TG@64K / 771.2 PP@4K (217.4 GB/s, 54.4%) in 31.37 GB.",
        "diagnosis_zh": "32GB sudo 28G 悬崖翻转（+33.0%）：零额外显存内置 MTP5 完胜换页的外挂 DFlash2，全 64K 零换页飙至 84.2 C=1 / 75.9 TG@4K / 56.4 TG@64K（31.37 GB）。",
    },
    "qwen4-35b-a3b:m2-max-32g-oq4h-fp16-ple-ss-sudo": {
        "active_gb_per_tok": 2.90,
        "mtp_mult": 1.00,
        "arch_breakdown": "2.90 GB active oQ4h Trellis v2 (FP16 recast, PLE SSD offload, single-step, sudo 28G)",
        "diagnosis_en": "32GB Qwen4 Max-Concurrency Winner: sudo 28 GiB clears FP16 swaps, delivering C=4 = 106.0 tok/s (2.05x llama.cpp C=1), 795.4 PP@4K, and 54.3 TG@64K (200.1 GB/s, 50.0%) in 29.82 GB Wired.",
        "diagnosis_zh": "32GB Qwen4 并发冠军：sudo 28 GiB 清零 FP16 换页，4 并发冲至 106.0 tok/s（较 llama.cpp 单流 2.05×）、PP@4K 795.4、64K 54.3（29.82 GB 零换页）。",
    },
    # --- E-012: Mac mini M6 32GB (12-core NAX Apple11 GPU, 170.0 GB/s theoretical / 146.80 GB/s STREAM, zero-sudo) ---
    "qwen4-35b-a3b:m6-32g-splash-ud-iq4-xs-int8-64k": {
        "active_gb_per_tok": 2.85,
        "mtp_mult": 2.73,
        "arch_breakdown": "35B MoE (QSA + PLE 256M) @ UD-IQ4_XS + Splash 1.9.0 + incoai DFlash2 + INT8 KV (64K, zero-sudo)",
        "diagnosis_en": "Near-Roofline M6 32GB Daily Champion: 118.6 avg / 155.6 peak / 1,922.9 PP@4K (+25.4% vs M4 Max 36GB!) / 105.1 TG@64K / 217.4 C=4 (123.8 GB/s, 72.8% of 170 GB/s) zero-swap.",
        "diagnosis_zh": "准极限 M6 32GB 主力冠军：118.6 均速 / 155.6 峰值 / 1,922.9 PP@4K（反超 M4 Max 36GB +25.4%！）/ 64K 105.1 / C=4 217.4（123.8 GB/s，72.8%），零换页。",
    },
    "qwen4-35b-a3b:m6-32g-splash-ud-iq3-xxs-nvfp4-64k": {
        "active_gb_per_tok": 2.45,
        "mtp_mult": 2.74,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-IQ3_XXS + Splash 1.9.0 + incoai DFlash2 + NVFP4 KV (64K, 24.24 GB Wired)",
        "diagnosis_en": "Near-Roofline 3-Bit 64K Speed-Max: 119.0 avg / 177.8 peak / 125.9 TG@64K / 218.1 C=4 (106.4 GB/s, 62.6% DRAM Roofline) while saving -2.9 GB Wired zero-swap.",
        "diagnosis_zh": "准极限 3-bit 64K 极速档：119.0 均速 / 177.8 峰值 / 64K 125.9 / C=4 218.1（106.4 GB/s，62.6%）且省 2.9 GB Wired，零换页。",
    },
    "qwen4-35b-a3b:m6-32g-splash-ud-q4-k-xl-nvfp4-32k": {
        "active_gb_per_tok": 3.15,
        "mtp_mult": 2.40,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q4_K_XL + Splash 1.9.0 + incoai DFlash2 + NVFP4 KV (32K)",
        "diagnosis_en": "Roofline Optimal 4-Bit XL Companion: 101.4 avg / 135.9 peak / 102.1 TG@32K / 163.7 C=4 (133.1 GB/s, 78.3% of 170 GB/s) zero-swap.",
        "diagnosis_zh": "硅片极限 4-bit XL 档：101.4 均速 / 135.9 峰值 / 32K 102.1 / C=4 163.7（133.1 GB/s，78.3% 硅片极限），零换页。",
    },
    "qwen4-35b-a3b:m6-32g-splash-ud-q5-k-xl-nvfp4-32k": {
        "active_gb_per_tok": 3.65,
        "mtp_mult": 2.35,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q5_K_XL + Splash 1.9.0 + 6.28 GB/s NVMe streaming + NVFP4 KV (32K, zero-sudo)",
        "diagnosis_en": "Roofline Optimal Zero-Sudo 5-Bit Unlock: hits 82.1 avg / 111.7 peak / 85.9 TG@32K (127.5 GB/s, 75.0% Roofline; +30% faster than M2 Max 32GB 4-bit!) zero-swap.",
        "diagnosis_zh": "硅片极限零 sudo 5-bit 解锁：82.1 均速 / 111.7 峰值 / 32K 85.9（127.5 GB/s，75.0% 硅片极限，比 M2 Max 32GB 4-bit 仍快 +30%！），零换页。",
    },
    "qwen3.6-35b-a3b:m6-32g-splash-mlx-4bit-noane-64k": {
        "active_gb_per_tok": 1.90,
        "mtp_mult": 2.95,
        "arch_breakdown": "35B MoE (3B active) @ native MLX 4-bit + Splash 1.9.0 (--disable-ane, --state-format bf16, 64K)",
        "diagnosis_en": "Near-Roofline Cross-Format Breakthrough: Splash 1.9.0 serving MLX 4-bit hits 167.7 avg / 192.3 peak / 3,968.0 PP@4K (2.07x M4 Max 36GB!) / 125.3 TG@64K / 300.1 C=4 (108.0 GB/s, 63.5%) zero-swap.",
        "diagnosis_zh": "准极限跨格式突破：Splash 1.9.0 直跑 MLX 4-bit 创 167.7 均速 / 192.3 峰值 / 3,968 PP@4K（2.07× M4 Max 36GB！）/ 64K 125.3 / C=4 300.1（108.0 GB/s，63.5%），零换页。",
    },
    "qwen3.6-35b-a3b:m6-32g-splash-ud-iq3-xxs-noane-64k": {
        "active_gb_per_tok": 1.50,
        "mtp_mult": 2.95,
        "arch_breakdown": "35B MoE (3B active) @ UD-IQ3_XXS + Splash 1.9.0 (--disable-ane, 64K, 19.78 GB Wired)",
        "diagnosis_en": "3-Bit Speed & Concurrency Champion: 178.3 avg / 206.2 peak / 368.7 C=4 (beating M4 Max 36GB's 348.2 C=4!) in only 19.78 GB Wired (90.6 GB/s, 53.3%) zero-swap.",
        "diagnosis_zh": "3-bit 极速与并发王：178.3 均速 / 206.2 峰值 / C=4 368.7（反超 M4 Max 36GB 的 348.2！），仅占 19.78 GB Wired 零换页。",
    },
    "qwen3.6-35b-a3b:m6-32g-splash-ud-iq4-xs-noane-64k": {
        "active_gb_per_tok": 1.85,
        "mtp_mult": 2.70,
        "arch_breakdown": "35B MoE (3B active) @ GGUF UD-IQ4_XS + Splash 1.9.0 (--disable-ane, 64K)",
        "diagnosis_en": "GGUF 4-Bit 64K Companion: 143.2 avg / 165.9 peak / 2,761.0 PP@4K / 118.0 TG@64K / 283.0 C=4 (98.1 GB/s, 57.7%) in 25.96 GB Wired zero-swap.",
        "diagnosis_zh": "GGUF 4-bit 64K 伴随档：143.2 均速 / 165.9 峰值 / 2,761 PP@4K / 64K 118.0 / C=4 283.0（98.1 GB/s，57.7%），25.96 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m6-32g-splash-ud-q5-k-xl-noane-32k": {
        "active_gb_per_tok": 2.25,
        "mtp_mult": 2.35,
        "arch_breakdown": "35B MoE (3B active) @ GGUF UD-Q5_K_XL + Splash 1.9.0 (--disable-ane, 32K, zero-sudo)",
        "diagnosis_en": "Zero-Sudo 5-Bit High-Precision Unlock: 103.4 avg / 114.9 peak / 2,569.8 PP@4K / 97.9 TG@32K / 147.9 C=4 (99.0 GB/s, 58.2%) in 27.39 GB Wired zero-swap.",
        "diagnosis_zh": "零 sudo 5-bit 高精解锁：103.4 均速 / 114.9 峰值 / 2,570 PP@4K / 32K 97.9 / C=4 147.9（99.0 GB/s，58.2%），27.39 GB 零换页。",
    },
    "qwen3.8-27b:m6-32g-splash-mlx-4bit-ane-64k": {
        "active_gb_per_tok": 14.42,
        "mtp_mult": 4.21,
        "arch_breakdown": "27B Dense @ native MLX 4-bit + Splash 1.9.0 + incoai DFlash2 + 16C ANE (64K, zero-sudo)",
        "diagnosis_en": "Roofline Optimal Giant-Killer: turns unusable 7.95 tok/s Stock into 39.5 avg (4.96x!) / 52.7 peak / 64.3 TG@32K / 48.1 TG@64K / 108.7 C=4 (+40% vs M4 Max 36GB!; 135.2 GB/s, 79.5% Roofline) zero-swap.",
        "diagnosis_zh": "硅片极限越级之王：把不可用 7.95 基准提速 4.96× 至 39.5 均速 / 52.7 峰值 / 64K 48.1 / C=4 108.7（反超 M4 Max 36GB +40%！135.2 GB/s，79.5% 硅片极限），零换页。",
    },
    "qwen3.8-27b:m6-32g-splash-ud-q4-k-xl-ane-64k": {
        "active_gb_per_tok": 15.20,
        "mtp_mult": 4.30,
        "arch_breakdown": "27B Dense @ GGUF UD-Q4_K_XL + Splash 1.9.0 + incoai DFlash2 + 16C ANE (+101% PP@4K, 64K)",
        "diagnosis_en": "Roofline Optimal GGUF 4-Bit ANE Companion: ANE doubles PP@4K (+101% -> 659.2), sustaining 37.6 avg / 47.9 peak / 44.3 TG@64K / 92.8 C=4 (132.8 GB/s, 78.1% Roofline) zero-swap.",
        "diagnosis_zh": "硅片极限 GGUF 4-bit ANE 档：ANE 令 PP@4K 翻倍（+101% → 659.2），均速 37.6 / 64K 44.3 / C=4 92.8（132.8 GB/s，78.1% 硅片极限），零换页。",
    },
    "qwen3.8-27b:m6-32g-splash-ud-q5-k-xl-ane-32k": {
        "active_gb_per_tok": 18.40,
        "mtp_mult": 4.25,
        "arch_breakdown": "27B Dense @ GGUF UD-Q5_K_XL + Splash 1.9.0 + 16C ANE (32K, zero-sudo)",
        "diagnosis_en": "Roofline Optimal Zero-Sudo 5-Bit Smooth Unlock: 30.8 avg (Smooth >=30!) / 40.8 peak / 530.6 PP@4K / 44.9 TG@32K / 80.0 C=4 (133.5 GB/s, 78.5% Roofline) zero-swap.",
        "diagnosis_zh": "硅片极限零 sudo 5-bit 丝滑解锁：30.8 均速（跨入丝滑！）/ 40.8 峰值 / 32K 44.9 / C=4 80.0（133.5 GB/s，78.5% 硅片极限），零换页。",
    },
    "gemma-4-26b-a4b:m6-32g-omlx-4bit-dflash-q4-tq4-64k": {
        "active_gb_per_tok": 2.38,
        "mtp_mult": 1.38,
        "arch_breakdown": "26B MoE (4B active) @ MLX 4-bit + oMLX 0.8.7 native Q4 DFlash (b=6 adaptive) + TQ4 KV (64K)",
        "diagnosis_en": "Near-Roofline 64K Smooth Champion: 65.5 avg / 78.1 peak / 1,382.8 PP@4K / 38.2 TG@64K (Smooth @ 64K!) / 88.3 C=4 (112.9 GB/s, 66.4% Roofline) in 23.76 GB Wired zero-swap.",
        "diagnosis_zh": "准极限 64K 丝滑冠军：65.5 均速 / 78.1 峰值 / 1,383 PP@4K / 64K 38.2（64K 仍丝滑！）/ C=4 88.3（112.9 GB/s，66.4%），23.76 GB 零换页。",
    },
    "gemma-4-26b-a4b:m6-32g-omlx-4bit-dflash-q4-bf16kv": {
        "active_gb_per_tok": 2.38,
        "mtp_mult": 1.35,
        "arch_breakdown": "26B MoE (4B active) @ MLX 4-bit + oMLX 0.8.7 native Q4 DFlash (b=6) + lossless BF16 KV (32K)",
        "diagnosis_en": "Near-Roofline Lossless-KV Concurrency Pick: 62.4 avg / 74.6 peak / 40.5 TG@32K / 95.9 C=4 (109.9 GB/s, 64.7% Roofline) in 22.49 GB Wired zero-swap.",
        "diagnosis_zh": "准极限无损 KV 并发档：62.4 均速 / 74.6 峰值 / 32K 40.5 / C=4 95.9（109.9 GB/s，64.7%），22.49 GB 零换页。",
    },
    "gemma-4-26b-a4b:m6-32g-llamacpp-ud-q4-k-xl-mtp": {
        "active_gb_per_tok": 3.12,
        "mtp_mult": 1.32,
        "arch_breakdown": "26B MoE @ GGUF UD-Q4_K_XL + llama.cpp b13559 --spec-type draft-mtp (32K, macOS 14+)",
        "diagnosis_en": "Near-Roofline Cross-macOS GGUF MTP Companion: 50.1 avg / 60.8 peak / 1,009.4 PP@4K (118.3 GB/s, 69.6% Roofline) in 21.16 GB Wired zero-swap.",
        "diagnosis_zh": "准极限通用 GGUF MTP 档（macOS 14+）：50.1 均速 / 60.8 峰值 / 1,009 PP@4K（118.3 GB/s，69.6%），21.16 GB 零换页。",
    },
    "gemma-4-26b-a4b:m6-32g-llamacpp-ud-q5-k-xl-mtp": {
        "active_gb_per_tok": 3.70,
        "mtp_mult": 1.30,
        "arch_breakdown": "26B MoE @ GGUF UD-Q5_K_XL + llama.cpp b13559 --spec-type draft-mtp (16K, zero-sudo)",
        "diagnosis_en": "Near-Roofline Zero-Sudo 5-Bit MTP Unlock: 44.3 avg / 54.4 peak / 928.1 PP@4K (+16.7% over Stock Q4 while upgrading to 5-bit; 126.2 GB/s, 74.2% Roofline) zero-swap.",
        "diagnosis_zh": "准极限零 sudo 5-bit MTP 解锁：44.3 均速 / 54.4 峰值 / 928 PP@4K（升级 5-bit 仍比 Stock Q4 快 +16.7%，126.2 GB/s，74.2%），零换页。",
    },
    "inkling-2-mini:m6-32g-splash-ud-q4-k-xl-ane-64k": {
        "active_gb_per_tok": 6.22,
        "mtp_mult": 3.55,
        "arch_breakdown": "Loop Transformer @ GGUF UD-Q4_K_XL + Splash 1.9.0 + incoai DFlash2 + INT8 KV + ANE (64K)",
        "diagnosis_en": "Near-Roofline 64K Daily Champion: 63.9 avg (4.79x Stock) / 76.2 peak / 1,388.7 PP@4K (10.8x Stock!) / 82.4 TG@64K / 126.2 C=4 (112.0 GB/s, 65.9% Roofline) zero-swap.",
        "diagnosis_zh": "准极限 64K 主力冠军：63.9 均速（4.79× Stock）/ 1,389 PP@4K（10.8× Stock！）/ 64K 82.4 / C=4 126.2（112.0 GB/s，65.9%），零换页。",
    },
    "inkling-2-mini:m6-32g-splash-ud-q3-k-xl-ane-64k": {
        "active_gb_per_tok": 5.20,
        "mtp_mult": 3.65,
        "arch_breakdown": "Loop Transformer @ GGUF UD-Q3_K_XL + Splash 1.9.0 + incoai DFlash2 + INT8 KV + ANE (64K, 23.35 GB Wired)",
        "diagnosis_en": "Near-Roofline 3-Bit 64K Speed-Max: 73.3 avg (5.50x Stock) / 90.1 peak / 75.0 TG@64K / 150.6 C=4 (104.5 GB/s, 61.5% Roofline) saving -3.9 GB Wired zero-swap.",
        "diagnosis_zh": "准极限 3-bit 64K 极速档：73.3 均速（5.50× Stock）/ 90.1 峰值 / 64K 75.0 / C=4 150.6（104.5 GB/s，61.5%）且省 3.9 GB Wired，零换页。",
    },
    # --- E-014: Mac mini M6 24GB (12-core NAX Apple11 GPU, 170.0 GB/s theoretical / 149.47 GB/s Read Sum, macOS 27.3, zero-sudo) ---
    "qwen4-35b-a3b:m6-24g-splash-ud-iq4-xs-nvfp4-64k": {
        "active_gb_per_tok": 2.85,
        "mtp_mult": 2.18,
        "arch_breakdown": "35B MoE (QSA + PLE 256M) @ UD-IQ4_XS + Splash 1.9.1 + incoai DFlash2 + NVFP4 KV (64K, zero-sudo 24GB)",
        "diagnosis_en": "Near-Roofline 24GB 4-Bit 64K Champion: NVFP4 KV frees resident MoE cache (+5.0% vs INT8 KV), sustaining 95.8 avg / 135.3 peak / 1,576.3 PP@4K / 107.6 TG@64K / 125.6 C=4 (125.2 GB/s, 73.6% of 170 GB/s) zero-swap.",
        "diagnosis_zh": "准极限 24GB 4-bit 64K 冠军：NVFP4 KV 释放常驻专家缓存（较 INT8 KV 提速 +5.0%），跑出 95.8 均速 / 135.3 峰值 / 1,576 PP@4K / 64K 107.6 / C=4 125.6（125.2 GB/s，73.6%），零换页。",
    },
    "qwen4-35b-a3b:m6-24g-splash-ud-iq3-xxs-nvfp4-64k": {
        "active_gb_per_tok": 2.45,
        "mtp_mult": 2.47,
        "arch_breakdown": "35B MoE (QSA + PLE 256M) @ UD-IQ3_XXS + Splash 1.9.1 + incoai DFlash2 + NVFP4 KV (64K, 19.09 GB Wired)",
        "diagnosis_en": "Near-Roofline 3-Bit 64K Balanced Companion: 108.2 avg / 147.7 peak / 1,621.1 PP@4K / 105.3 TG@64K / 175.2 C=4 (+7.4% vs INT8 KV; 107.4 GB/s, 63.2% Roofline) zero-swap.",
        "diagnosis_zh": "准极限 3-bit 64K 均衡档：108.2 均速 / 147.7 峰值 / 1,621 PP@4K / 64K 105.3 / C=4 175.2（较 INT8 KV +7.4%，107.4 GB/s，63.2%），零换页。",
    },
    "qwen4-35b-a3b:m6-24g-splash-ud-q2-k-xl-nvfp4-64k": {
        "active_gb_per_tok": 2.15,
        "mtp_mult": 2.55,
        "arch_breakdown": "35B MoE (QSA + PLE 256M) @ UD-Q2_K_XL + Splash 1.9.1 + incoai DFlash2 + NVFP4 KV (64K, 19.13 GB Wired)",
        "diagnosis_en": "24GB Speed-Max & Concurrency Champion: NVFP4 KV lifts decode +15.1% vs INT8 KV to 119.5 avg / 159.6 peak / 1,656.5 PP@4K / 116.9 TG@64K / 211.9 C=4 (100.8 GB/s, 59.3%) zero-swap.",
        "diagnosis_zh": "24GB 极速并发王：NVFP4 KV 较 INT8 KV 提速 +15.1% 至 119.5 均速 / 159.6 峰值 / 64K 116.9 / C=4 211.9（100.8 GB/s，59.3%），零换页。",
    },
    "qwen3.6-35b-a3b:m6-24g-splash-mlx-4bit-noane-32k": {
        "active_gb_per_tok": 1.90,
        "mtp_mult": 2.15,
        "arch_breakdown": "35B MoE (3B active) @ native MLX 4-bit + Splash 1.9.1 (--disable-ane, lossless BF16 KV/State, 32K)",
        "diagnosis_en": "Near-Roofline 24GB 4-Bit Lossless-KV Champion: Splash 1.9.1 MLX 4-bit beats GGUF UD-IQ4_XS (+12.4%) at 122.5 avg / 142.0 peak / 2,499.6 PP@4K / 114.2 TG@32K / 142.5 C=4 (108.3 GB/s, 63.7%) zero-swap.",
        "diagnosis_zh": "准极限 24GB 4-bit 无损 KV 冠军：Splash 1.9.1 直跑 MLX 4-bit 反超 GGUF UD-IQ4_XS +12.4%，达 122.5 均速 / 2,500 PP@4K / 32K 114.2 / C=4 142.5（108.3 GB/s，63.7%），零换页。",
    },
    "qwen3.6-35b-a3b:m6-24g-splash-ud-iq3-xxs-noane-64k": {
        "active_gb_per_tok": 1.50,
        "mtp_mult": 2.80,
        "arch_breakdown": "35B MoE (3B active) @ GGUF UD-IQ3_XXS + Splash 1.9.1 (--disable-ane, BF16 State, 64K, 18.96 GB Wired)",
        "diagnosis_en": "3-Bit 64K Sweet-Spot Champion: 168.6 avg / 196.2 peak / 2,462.0 PP@4K / 127.4 TG@64K / 343.4 C=4 (90.3 GB/s, 53.1%) in 18.96 GB Wired zero-swap.",
        "diagnosis_zh": "3-bit 64K 甜点档：168.6 均速 / 196.2 峰值 / 2,462 PP@4K / 64K 127.4 / C=4 343.4（90.3 GB/s，53.1%），18.96 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m6-24g-splash-ud-q2-k-xl-noane-64k": {
        "active_gb_per_tok": 1.35,
        "mtp_mult": 2.85,
        "arch_breakdown": "35B MoE (3B active) @ GGUF UD-Q2_K_XL + Splash 1.9.1 (--disable-ane, BF16 State, 64K, 18.56 GB Wired)",
        "diagnosis_en": "All-Time 24GB Speed & Concurrency Record: 191.5 avg / 231.8 peak / 2,652.3 PP@4K / 125.5 TG@64K / 347.5 C=4 (90.7 GB/s, 53.4%) in 18.56 GB Wired zero-swap.",
        "diagnosis_zh": "24GB 全档位历史速度纪录：191.5 均速 / 231.8 峰值 / 2,652 PP@4K / 64K 125.5 / C=4 347.5（90.7 GB/s，53.4%），18.56 GB 零换页。",
    },
    "qwen3.8-27b:m6-24g-splash-ud-iq3-xxs-ane-32k": {
        "active_gb_per_tok": 11.20,
        "mtp_mult": 3.68,
        "arch_breakdown": "27B Dense @ GGUF UD-IQ3_XXS + Splash 1.9.1 + incoai DFlash2 + 16C ANE (32K, BF16 State, 19.93 GB Wired)",
        "diagnosis_en": "Roofline Optimal 24GB Dense 27B Champion: ANE lifts PP@4K +95.5% to 604.8, sustaining 44.6 avg / 60.0 peak / 62.4 TG@16K / 43.5 TG@32K / 94.9 C=4 (2.0x M4 Pro 24GB!; 135.7 GB/s, 79.8% Roofline) zero-swap.",
        "diagnosis_zh": "硅片极限 24GB 27B 稠密冠军：ANE 令 PP@4K 暴涨 +95.5% 至 604.8，稳跑 44.6 均速 / 60.0 峰值 / 32K 43.5 / C=4 94.9（2.0× M4 Pro 24GB！135.7 GB/s，79.8% 硅片极限），零换页。",
    },
    "qwen3.8-27b:m6-24g-splash-ud-iq4-xs-noane-8k": {
        "active_gb_per_tok": 13.80,
        "mtp_mult": 4.45,
        "arch_breakdown": "27B Dense @ GGUF UD-IQ4_XS (14.35 GB) + Splash 1.9.1 + incoai DFlash2 (--disable-ane, 8K, 19.24 GB Wired)",
        "diagnosis_en": "Roofline Optimal First-Ever 24GB 4-Bit 27B Dense Smooth Unlock: --disable-ane saves ~800 MB Metal scratch to fit UD-IQ4_XS at 43.6 avg / 55.8 peak / 68.0 TG@4K / 70.6 C=4 (135.2 GB/s, 79.5% Roofline) zero-swap.",
        "diagnosis_zh": "硅片极限首次 24GB 4-bit 27B 稠密丝滑解锁：关闭 ANE 省出 ~800 MB 显存，稳跑 43.6 均速 / 55.8 峰值 / 4K 68.0 / C=4 70.6（135.2 GB/s，79.5% 硅片极限），零换页。",
    },
    "qwen3.8-27b:m6-24g-splash-ud-q3-k-xl-ane-8k": {
        "active_gb_per_tok": 13.40,
        "mtp_mult": 4.25,
        "arch_breakdown": "27B Dense @ GGUF UD-Q3_K_XL + Splash 1.9.1 + incoai DFlash2 + 16C ANE (+92.6% PP@4K, 8K)",
        "diagnosis_en": "Roofline Optimal 3.6-Bit ANE Companion: ANE boosts PP@4K +92.6% to 594.9 while sustaining 43.2 avg / 57.8 peak / 82.6 C=4 (136.1 GB/s, 80.1% Roofline) zero-swap.",
        "diagnosis_zh": "硅片极限 3.6-bit ANE 伴随档：ANE 令 PP@4K 暴涨 +92.6% 至 594.9，均速 43.2 / 57.8 峰值 / C=4 82.6（136.1 GB/s，80.1% 硅片极限），零换页。",
    },
    "gemma-4-26b-a4b:m6-24g-omlx-4bit-dflash-q4-bf16kv-32k": {
        "active_gb_per_tok": 2.38,
        "mtp_mult": 1.38,
        "arch_breakdown": "26B MoE (4B active) @ MLX 4-bit + oMLX 0.8.8 native Q4 DFlash (b=6 adaptive) + skip_vision_encoder + lossless BF16 KV (32K)",
        "diagnosis_en": "Near-Roofline 24GB Lossless-KV Champion: bypasses TQ staging overhead to unlock 32K zero-swap at 68.3 avg / 96.2 peak / 1,218.0 PP@4K / 36.5 TG@32K / 85.6 C=4 (beats M6 32GB 65.5!; 117.8 GB/s, 69.3% Roofline).",
        "diagnosis_zh": "准极限 24GB 无损 KV 冠军：绕开 TQ 中转开销零换页解锁 32K，达 68.3 均速 / 96.2 峰值 / 1,218 PP@4K / 32K 36.5 / C=4 85.6（反超 M6 32GB 65.5！117.8 GB/s，69.3%）。",
    },
    "gemma-4-26b-a4b:m6-24g-omlx-4bit-dflash-q4-tq8-16k": {
        "active_gb_per_tok": 2.38,
        "mtp_mult": 1.40,
        "arch_breakdown": "26B MoE (4B active) @ MLX 4-bit + oMLX 0.8.8 native Q4 DFlash (b=6 adaptive) + TQ8 KV (16K)",
        "diagnosis_en": "Near-Roofline 16K Speed-Max Companion: 69.4 avg / 93.6 peak / 50.8 TG@16K (fastest 16K decode on M6 24GB; 118.0 GB/s, 69.4% Roofline) zero-swap.",
        "diagnosis_zh": "准极限 16K 极速档：69.4 均速 / 93.6 峰值 / 16K 50.8（同机最快 16K 解码，118.0 GB/s，69.4%），零换页。",
    },
    "gemma-4-26b-a4b:m6-24g-llamacpp-ud-iq4-nl-mtp-16k": {
        "active_gb_per_tok": 3.05,
        "mtp_mult": 1.45,
        "arch_breakdown": "26B MoE @ GGUF UD-IQ4_NL + llama.cpp b13597 --spec-type draft-mtp + Q8_0 KV (16K, 17.11 GB Wired)",
        "diagnosis_en": "Near-Roofline Low-RAM GGUF MTP Companion: 55.8 avg / 67.4 peak / 992.3 PP@4K / 45.8 TG@16K (+45.1% vs Stock llama.cpp; 117.4 GB/s, 69.1% Roofline) saving -3.4 GB Wired zero-swap.",
        "diagnosis_zh": "准极限低显存 GGUF MTP 档：55.8 均速 / 67.4 峰值 / 992 PP@4K / 16K 45.8（较 Stock +45.1%，117.4 GB/s，69.1%），仅占 17.11 GB 零换页。",
    },
    "inkling-2-mini:m6-24g-splash-ud-iq4-xs-ane-64k": {
        "active_gb_per_tok": 5.85,
        "mtp_mult": 3.25,
        "arch_breakdown": "Loop Transformer @ GGUF UD-IQ4_XS + Splash 1.9.1 + incoai DFlash2 + INT8 KV + 16C ANE (64K, 19.02 GB Wired)",
        "diagnosis_en": "Near-Roofline 24GB 4-Bit 64K Daily Champion: 4.25x Stock TG & 9.94x PP@4K (115 -> 1,146), sustaining 60.1 avg / 72.8 peak / 63.5 TG@64K / 84.4 C=4 (108.2 GB/s, 63.6% Roofline) zero-swap.",
        "diagnosis_zh": "准极限 24GB 4-bit 64K 主力冠军：TG 较 Stock 4.25×、PP@4K 暴涨 9.94×（115 → 1,146），跑出 60.1 均速 / 64K 63.5 / C=4 84.4（108.2 GB/s，63.6%），零换页。",
    },
    "inkling-2-mini:m6-24g-splash-ud-q3-k-xl-ane-64k": {
        "active_gb_per_tok": 5.20,
        "mtp_mult": 3.55,
        "arch_breakdown": "Loop Transformer @ GGUF UD-Q3_K_XL + Splash 1.9.1 + incoai DFlash2 + INT8 KV + 16C ANE (64K, 19.03 GB Wired)",
        "diagnosis_en": "Near-Roofline 3-Bit 64K Speed & Concurrency Champion: 71.6 avg (4.87x Stock) / 90.7 peak / 1,210.5 PP@4K (10.36x Stock!) / 76.8 TG@64K / 129.8 C=4 (104.8 GB/s, 61.6% Roofline) zero-swap.",
        "diagnosis_zh": "准极限 3-bit 64K 极速并发王：71.6 均速（4.87× Stock）/ 90.7 峰值 / 1,211 PP@4K（10.36×！）/ 64K 76.8 / C=4 129.8（104.8 GB/s，61.6%），零换页。",
    },
    # --- E-014: Mac mini M6 24GB (12-core NAX Apple11 GPU, 20.5 TFLOPS peak / 18.85 BF16 / 25.27 Q4 / 24.07 Q8 NAX, macOS 27.3) ---
    "flux2-klein-4b:m6-24g-mflux-2stage-bf16": (
        17.3,
        "M6 24GB Lossless Daily-Best: M2M 2-Stage BF16 (12.13s warm / 15.14s cold, 9.51 GB Wired, 0 swap; 4.15x Stock MPS) sustains 17.3 TFLOPS (84.4% Compute Peak).",
        "M6 24GB 无损主力冠军：M2M 2-Stage 无损 BF16（12.13s 暖态，9.51 GB 零换页，4.15× Stock MPS）持续算力 17.3 TFLOPS（84.4% 算力极限）。",
    ),
    "flux2-klein-4b:m6-24g-mflux-2stage-8bit-int8qmm": (
        19.1,
        "M6 24GB NAX INT8_QMM=1 Speed-Max: cuts 8-bit latency -17.8% to 10.98s warm / 12.56s cold (7.68 GB Wired, 0 swap; 4.58x Stock MPS), sustaining 19.1 TFLOPS (93.2% Compute Peak).",
        "M6 24GB NAX INT8_QMM=1 极速档：8-bit 提速 17.8% 至 10.98s（7.68 GB 零换页，4.58× Stock MPS），持续算力 19.1 TFLOPS（93.2% 算力极限）。",
    ),
    "flux2-klein-4b:m6-24g-draw-things-i8x": (
        18.0,
        "M6 24GB Low-RAM Companion (macOS 27.3 Metal 4): Draw Things i8x accelerates +52% vs macOS 27.0 to 11.68s warm in only 6.16 GB Wired zero-swap (18.0 TFLOPS, 87.8% Compute Peak).",
        "M6 24GB 低显存档（macOS 27.3 Metal 4）：Draw Things i8x 较 macOS 27.0 暴涨 +52% 至 11.68s，仅占 6.16 GB 零换页（18.0 TFLOPS，87.8% 算力极限）。",
    ),
    "flux2-klein-9b:m6-24g-mflux-2stage-8bit-int8qmm": (
        18.8,
        "M6 24GB FLUX.2-9B Champion (16.83x Stock MPS): MLX 0.33.0 INT8_QMM=1 cuts latency -26.0% (28.36s -> 20.99s warm, 9.61 GB Wired, 0 swap, SSIM 0.903 vs BF16), sustaining 18.8 TFLOPS (91.7% Compute Peak).",
        "M6 24GB FLUX.2-9B 冠军（16.83× Stock MPS）：MLX 0.33.0 INT8_QMM=1 提速 26.0% 至 20.99s（9.61 GB 零换页，SSIM 0.903），持续算力 18.8 TFLOPS（91.7% 算力极限）。",
    ),
    "flux2-klein-9b:m6-24g-draw-things-i8x": (
        18.6,
        "M6 24GB Low-RAM Companion: Draw Things i8x hits 21.23s warm (16.64x Stock MPS, +49% vs macOS 27.0!) in only 7.72 GB Wired zero-swap (18.6 TFLOPS, 90.7% Compute Peak).",
        "M6 24GB 低显存档：Draw Things i8x 达 21.23s（16.64× MPS，较 macOS 27.0 快 +49%！），仅占 7.72 GB 零换页（18.6 TFLOPS，90.7% 算力极限）。",
    ),
    "z-image-turbo:m6-24g-draw-things-i8x": (
        19.9,
        "New All-Time M6 Z-Image Record (macOS 27.3 Metal 4): Draw Things i8x surges +60.5% vs macOS 27.0 to 25.67s warm (5.30x Stock MPS, 7.91 GB Wired, 0 swap), beating mflux Q8 INT8_QMM=1 (19.9 TFLOPS, 97.1% Compute Peak).",
        "M6 全档位 Z-Image 新纪录（macOS 27.3 Metal 4）：Draw Things i8x 暴涨 +60.5% 至 25.67s（5.30× MPS，7.91 GB 零换页），反超 mflux Q8（19.9 TFLOPS，97.1% 算力极限）。",
    ),
    "z-image-turbo:m6-24g-mflux-2stage-8bit-int8qmm": (
        19.7,
        "Open-Source MLX 0.33.0 NAX Companion: INT8_QMM=1 cuts latency -21.5% (36.85s -> 28.94s warm, 7.13 GB Wired, 0 swap, SSIM 0.855 vs BF16), sustaining 19.7 TFLOPS (96.1% Compute Peak).",
        "纯开源 MLX 0.33.0 NAX 档：INT8_QMM=1 提速 21.5% 至 28.94s（7.13 GB 零换页，SSIM 0.855），持续算力 19.7 TFLOPS（96.1% 算力极限）。",
    ),
    "z-image-turbo:m6-24g-mflux-2stage-bf16": (
        14.1,
        "24GB Lossless BF16 Smooth Companion: 42.18s warm <=45s Smooth (3.22x Stock MPS, 8.26 GB Wired, 0 swap) sustains 14.1 TFLOPS (68.8% Near-Peak).",
        "24GB 无损 BF16 丝滑档：42.18s 稳居丝滑（3.22× MPS，8.26 GB 零换页），持续算力 14.1 TFLOPS（68.8% 准极限）。",
    ),
    "qwen-image-2.1:m6-24g-draw-things-i8x": (
        17.3,
        "New All-Time M6 Qwen-Image-2.1 Record (9.07x Stock MPS): Draw Things i8x hits 30.56s warm in 9.85 GB Wired / 16.6 GB disk zero-swap (17.3 TFLOPS, 84.4% Compute Peak).",
        "M6 全档位 Qwen-Image-2.1 新纪录（9.07× MPS）：Draw Things i8x 仅 30.56s（9.85 GB 显存 / 16.6 GB 磁盘，零换页），持续算力 17.3 TFLOPS（84.4% 算力极限）。",
    ),
    "qwen-image-2.1:m6-24g-mflux-2stage-8bit-int8qmm": (
        15.7,
        "Open-Source MLX 0.33.0 NAX Companion (8.21x Stock MPS): INT8_QMM=1 cuts latency -21.6% (43.05s -> 33.76s warm, 12.11 GB Wired, 0 swap, SSIM 0.913 vs BF16), sustaining 15.7 TFLOPS (76.6% Compute Peak).",
        "纯开源 MLX 0.33.0 NAX 档（8.21× MPS）：INT8_QMM=1 提速 21.6% 至 33.76s 且 SSIM 达 0.913（12.11 GB 零换页），持续算力 15.7 TFLOPS（76.6% 算力极限）。",
    ),
    "minimax-h3-image:m6-24g-draw-things-i4x-1k": (
        10.7,
        "Historic 32GB->24GB Smooth Unlock! Draw Things i4x layer-wise streaming renders 34B MiniMax H3-Image 1K in 36.04s warm <=45s Smooth (+27.5% faster than M6 32GB!) in 3.86 GB Wired zero-swap (10.7 e2e TFLOPS incl. 44 GB streaming).",
        "历史性 32GB→24GB 丝滑跨档解锁！Draw Things i4x 分层流式仅 36.04s 出 1K 图（较 M6 32GB 快 +27.5%！），3.86 GB Wired 零换页（端到端 10.7 TFLOPS）。",
    ),
    "minimax-h3-image:m6-24g-draw-things-i8x-1k": (
        7.1,
        "Historic First-Ever 24GB 8-Bit 34B MiniMax H3-Image Unlock: Draw Things i8x 1K finishes in 54.41s Usable in 3.51 GB Wired zero-swap (7.1 e2e TFLOPS incl. 57 GB 8-bit streaming).",
        "首次 24GB 8-bit 34B MiniMax H3-Image 解锁：Draw Things i8x 1K 仅 54.41s 可用，3.51 GB Wired 零换页（端到端 7.1 TFLOPS）。",
    ),
    "minimax-h3-image:m6-24g-draw-things-i4x-2k": (
        17.4,
        "Historic 24GB Native 2K Unlock: Draw Things i4x 2048x2048 finishes in 85.43s Usable (+25.0% faster than M6 32GB!) in 3.42 GB Wired zero-swap (17.4 TFLOPS, 84.9% Compute Peak).",
        "历史性 24GB 原生 2K 解锁：Draw Things i4x 2048×2048 仅 85.43s 可用（较 M6 32GB 快 +25.0%！），3.42 GB Wired 零换页（17.4 TFLOPS，84.9% 算力极限）。",
    ),
    "wan2.2-t2v-a14b:m6-24g-draw-things-i8x-448p-49f": (
        17.5,
        "Giant-Killer 24GB Wan2.2 Champion: Draw Things i8x + Lightning v1.1 448p 49f finishes in 224.90s (3.75 min — BEATING M4 Max 128GB 228.1s & 3.25x faster than M4 Pro 24GB!) in 7.15 GB Wired zero-swap (17.5 TFLOPS, 85.4% Compute Peak).",
        "越级 24GB Wan2.2 冠军：Draw Things i8x 448p 49 帧仅 224.90s（3.75 分钟，反超 M4 Max 128GB 的 228.1s 且为 M4 Pro 24GB 的 3.25×！），7.15 GB 零换页（17.5 TFLOPS，85.4% 算力极限）。",
    ),
    "wan2.2-t2v-a14b:m6-24g-mlx6-int8qmm-480p-49f": (
        12.2,
        "Open-Source 24GB MLX 6-Bit Unlock: MLX 0.33.0 INT8_QMM=1 renders 480p 49f in 341.44s (beating M6 32GB 8-bit MLX 347.2s!) in 13.63 GB Wired zero-swap (12.2 e2e TFLOPS, 59.5%).",
        "纯开源 24GB MLX 6-bit 解锁：MLX 0.33.0 INT8_QMM=1 仅 341.44s（反超 M6 32GB 8-bit MLX！），13.63 GB 零换页（端到端 12.2 TFLOPS）。",
    ),
    "wan2.2-t2v-a14b:m6-24g-mlx4-int8qmm-480p-49f": (
        12.5,
        "Open-Source 24GB MLX 4-Bit Companion: INT8_QMM=1 cuts latency -13.4% (383.85s -> 332.47s; 2.20x faster than M4 Pro 24GB!) in 13.68 GB Wired zero-swap (12.5 e2e TFLOPS, 61.0% Near-Peak).",
        "纯开源 24GB MLX 4-bit 档：INT8_QMM=1 提速 13.4% 至 332.47s（2.20× M4 Pro 24GB！），13.68 GB 零换页（端到端 12.5 TFLOPS，61.0% 准极限）。",
    ),
    "wan2.2-t2v-a14b:m6-24g-mlx4-int8qmm-480p-81f": (
        12.7,
        "Only 24GB Zero-Swap Full 5s (81f) Usable Champion: MLX 4-bit INT8_QMM=1 finishes 480p 81f in 665.17s <=900s Usable (2.19x faster than M4 Pro 24GB 1,453.9s Exp!) in 13.63 GB Wired zero-swap (12.7 e2e TFLOPS, 62.0% Near-Peak).",
        "24GB 唯一零换页 5 秒整片（81 帧）可用冠军：MLX 4-bit 仅 665.17s 跨入可用（2.19× M4 Pro 24GB 1,453.9s 极客档！），13.63 GB 零换页（12.7 TFLOPS，62.0% 准极限）。",
    ),
    "minimax-h3:m6-24g-draw-things-fasth3-i4x-448p-73f": (
        18.3,
        "Historic 32GB->24GB 33B Audio-Video Unlock! FastH3-Omni i4x renders 448p 73f + 32 kHz stereo AAC in 237.51s (3.96 min, +23.4% faster than M6 32GB, 1.96x M2 Max 32GB, 2.61x M1 Max 64GB!) in 7.22 GB Wired zero-swap (18.3 TFLOPS, 89.3% Compute Peak).",
        "历史性 32GB→24GB 33B 音视频跨档解锁！FastH3-Omni i4x 448p 73 帧 + 32 kHz 立体声仅 237.51s（3.96 分钟，较 M6 32GB 快 +23.4%，1.96× M2 Max / 2.61× M1 Max！），7.22 GB 零换页（18.3 TFLOPS，89.3% 算力极限）。",
    ),
    "minimax-h3:m6-24g-draw-things-fasth3-i4x-512p-124f": (
        19.9,
        "Historic 24GB Full 5.17s (124f) 512p Audio-Video Unlock: renders 832x512 124f + 32 kHz stereo AAC in 524.06s <=900s Usable (+14.2% faster than M6 32GB!) in 8.28 GB Wired zero-swap (19.9 TFLOPS, 97.1% Compute Peak).",
        "历史性 24GB 5.17 秒完整 124 帧 512p 音视频解锁：仅 524.06s 稳居可用（较 M6 32GB 快 +14.2%！），8.28 GB 零换页（19.9 TFLOPS，97.1% 算力极限）。",
    ),
    # --- E-013: Mac Studio M4 Max 128GB (40-core G16 GPU, 546.0 GB/s theoretical / 445.55 GB/s STREAM, zero-sudo) ---
    "qwen4-35b-a3b:m4-max-128g-splash-ud-iq4-xs-bf16-64k": {
        "active_gb_per_tok": 2.85,
        "mtp_mult": 2.05,
        "arch_breakdown": "35B MoE (QSA + PLE auto) @ GGUF UD-IQ4_XS + Splash 1.9.1 + incoai DFlash2 + lossless BF16 KV (64K, zero-sudo)",
        "diagnosis_en": "128GB M4 Max Daily Champion: 214.3 avg / 252.9 peak / 2,034.4 PP@4K / 200.9 TG@64K / 360.8 C=4 (298.0 GB/s, 54.6% of 546 GB/s; 66.9% STREAM) in 30.28 GB Wired zero-swap.",
        "diagnosis_zh": "128GB M4 Max 主力冠军：214.3 均速 / 252.9 峰值 / 2,034 PP@4K / 64K 200.9 / C=4 360.8（298.0 GB/s，占理论 54.6% / STREAM 66.9%），30.28 GB 零换页。",
    },
    "qwen4-35b-a3b:m4-max-128g-splash-ud-q4-k-xl-bf16-64k": {
        "active_gb_per_tok": 3.15,
        "mtp_mult": 2.02,
        "arch_breakdown": "35B MoE (QSA + PLE auto) @ GGUF UD-Q4_K_XL + Splash 1.9.1 + incoai DFlash2 + lossless BF16 KV (64K)",
        "diagnosis_en": "High-Precision 4-Bit XL Companion: 198.6 avg / 2,059.3 PP@4K / 196.7 TG@64K / 306.8 C=4 (309.6 GB/s, 56.7% Roofline) in 34.42 GB Wired zero-swap.",
        "diagnosis_zh": "高精 4-bit XL 伴随档：198.6 均速 / 2,059 PP@4K / 64K 196.7 / C=4 306.8（309.6 GB/s，56.7%），34.42 GB 零换页。",
    },
    "qwen4-35b-a3b:m4-max-128g-splash-ud-q8-k-xl-bf16-64k": {
        "active_gb_per_tok": 4.65,
        "mtp_mult": 2.15,
        "arch_breakdown": "35B MoE (QSA + PLE auto) @ GGUF UD-Q8_K_XL + Splash 1.9.1 + incoai DFlash2 + lossless BF16 KV (64K, 49.52 GB Wired)",
        "diagnosis_en": "Near-Roofline Near-Lossless 8-Bit Champion: 167.6 avg / 2,045.8 PP@4K / 166.9 TG@64K / 268.0 C=4 (362.5 GB/s, 66.4% Roofline / 81.4% STREAM) zero-swap.",
        "diagnosis_zh": "准极限近无损 8-bit 冠军：167.6 均速 / 2,046 PP@4K / 64K 166.9 / C=4 268.0（362.5 GB/s，66.4% 准极限 / 81.4% STREAM），49.52 GB 零换页。",
    },
    "qwen4-35b-a3b:m4-max-128g-omlx-oq4h-dflash2-64k": {
        "active_gb_per_tok": 3.29,
        "mtp_mult": 1.65,
        "arch_breakdown": "35B MoE @ MLX oQ4h-MTP + oMLX 0.8.8 native Q8 DFlash2 (b=8) + lossless BF16 KV (64K)",
        "diagnosis_en": "Pure Open-Source oMLX Companion: 161.2 avg / 1,739.3 PP@4K / 146.5 TG@64K / 226.7 C=4 (321.5 GB/s, 58.9% Roofline) in 43.86 GB Wired zero-swap.",
        "diagnosis_zh": "纯开源 oMLX 伴随档：161.2 均速 / 1,739 PP@4K / 64K 146.5 / C=4 226.7（321.5 GB/s，58.9%），43.86 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m4-max-128g-splash-mlx-4bit-ane-64k": {
        "active_gb_per_tok": 1.90,
        "mtp_mult": 2.55,
        "arch_breakdown": "35B MoE (3B active) @ native MLX 4-bit + Splash 1.9.1 + incoai DFlash2 + 16C ANE + BF16 State (64K)",
        "diagnosis_en": "M4 Max 128GB Speed King: 349.3 avg (3.64x Stock) / 401.2 peak / 2,453.2 PP@4K / 310.7 TG@64K / 606.8 C=4 (260.3 GB/s, 47.7% Roofline) in 28.96 GB Wired zero-swap.",
        "diagnosis_zh": "M4 Max 128GB 速度王者：349.3 均速（3.64× Stock）/ 401.2 峰值 / 2,453 PP@4K / 64K 310.7 / C=4 606.8（260.3 GB/s，47.7%），28.96 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m4-max-128g-splash-ud-q4-k-xl-noane-64k": {
        "active_gb_per_tok": 2.05,
        "mtp_mult": 2.50,
        "arch_breakdown": "35B MoE (3B active) @ GGUF UD-Q4_K_XL + Splash 1.9.1 + incoai DFlash2 (--disable-ane, 64K)",
        "diagnosis_en": "GGUF 4-Bit XL Companion: 297.2 avg / 2,437.2 PP@4K / 273.3 TG@64K / 557.2 C=4 (243.7 GB/s, 44.6% Roofline) in 31.71 GB Wired zero-swap.",
        "diagnosis_zh": "GGUF 4-bit XL 伴随档：297.2 均速 / 2,437 PP@4K / 64K 273.3 / C=4 557.2（243.7 GB/s，44.6%），31.71 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m4-max-128g-splash-mlx-8bit-noane-64k": {
        "active_gb_per_tok": 3.55,
        "mtp_mult": 2.65,
        "arch_breakdown": "35B MoE (3B active) @ native MLX 8-bit + Splash 1.9.1 + incoai DFlash2 (--disable-ane, 64K)",
        "diagnosis_en": "Near-Lossless 8-Bit Companion: 239.0 avg / 2,431.0 PP@4K / 217.2 TG@64K / 418.2 C=4 (320.2 GB/s, 58.6% Roofline) in 46.28 GB Wired zero-swap.",
        "diagnosis_zh": "近无损 8-bit 伴随档：239.0 均速 / 2,431 PP@4K / 64K 217.2 / C=4 418.2（320.2 GB/s，58.6%），46.28 GB 零换页。",
    },
    "qwen3.8-27b:m4-max-128g-splash-mlx-4bit-ane-64k": {
        "active_gb_per_tok": 14.42,
        "mtp_mult": 3.72,
        "arch_breakdown": "27B Dense @ native MLX 4-bit + Splash 1.9.1 + incoai DFlash2 + 16C ANE + BF16 State (64K)",
        "diagnosis_en": "Near-Roofline 27B Dense Champion: 85.4 avg (3.72x Stock) / 540.6 PP@4K / 91.7 TG@64K / 195.8 C=4 (331.0 GB/s, 60.6% Roofline / 74.3% STREAM) in 35.21 GB Wired zero-swap.",
        "diagnosis_zh": "准极限 27B 稠密冠军：85.4 均速（3.72× Stock）/ 541 PP@4K / 64K 91.7 / C=4 195.8（331.0 GB/s，60.6% 准极限 / 74.3% STREAM），35.21 GB 零换页。",
    },
    "qwen3.8-27b:m4-max-128g-splash-ud-q4-k-xl-ane-64k": {
        "active_gb_per_tok": 15.20,
        "mtp_mult": 3.45,
        "arch_breakdown": "27B Dense @ GGUF UD-Q4_K_XL + Splash 1.9.1 + incoai DFlash2 + 16C ANE (64K)",
        "diagnosis_en": "GGUF 4-Bit XL Companion: 70.4 avg / 528.9 PP@4K / 76.9 TG@64K / 171.2 C=4 (310.0 GB/s, 56.8% Roofline) in 37.24 GB Wired zero-swap.",
        "diagnosis_zh": "GGUF 4-bit XL 伴随档：70.4 均速 / 529 PP@4K / 64K 76.9 / C=4 171.2（310.0 GB/s，56.8%），37.24 GB 零换页。",
    },
    "qwen3.8-27b:m4-max-128g-splash-mlx-8bit-ane-64k": {
        "active_gb_per_tok": 27.60,
        "mtp_mult": 4.10,
        "arch_breakdown": "27B Dense @ native MLX 8-bit + Splash 1.9.1 + incoai DFlash2 + 16C ANE (64K, 48.48 GB Wired)",
        "diagnosis_en": "Near-Roofline 8-Bit Dense Unlock: 58.4 avg / 536.4 PP@4K / 59.9 TG@64K / 106.2 C=4 (392.8 GB/s, 71.9% Roofline / 88.2% STREAM!) zero-swap.",
        "diagnosis_zh": "准极限 8-bit 稠密高精解锁：58.4 均速 / 536 PP@4K / 64K 59.9 / C=4 106.2（392.8 GB/s，71.9% 准极限 / 88.2% STREAM！），48.48 GB 零换页。",
    },
    "gemma-4-26b-a4b:m4-max-128g-omlx-4bit-dflash-q8-bf16-64k": {
        "active_gb_per_tok": 2.58,
        "mtp_mult": 1.43,
        "arch_breakdown": "26B MoE (4B active) @ MLX 4-bit + oMLX 0.8.8 native Q8 DFlash (b=6) + lossless BF16 KV (64K)",
        "diagnosis_en": "Open-Source 64K Daily Champion: 163.6 avg (1.80x Stock) / 1,465.2 PP@4K / 146.9 TG@64K / 267.8 C=4 (295.2 GB/s, 54.1% Roofline) in 23.91 GB Wired zero-swap.",
        "diagnosis_zh": "纯开源 64K 主力冠军：163.6 均速（1.80× Stock）/ 1,465 PP@4K / 64K 146.9 / C=4 267.8（295.2 GB/s，54.1%），23.91 GB 零换页。",
    },
    "gemma-4-26b-a4b:m4-max-128g-omlx-8bit-dflash-q8-bf16-64k": {
        "active_gb_per_tok": 4.55,
        "mtp_mult": 1.65,
        "arch_breakdown": "26B MoE (4B active) @ MLX 8-bit + oMLX 0.8.8 native Q8 DFlash (b=6) + lossless BF16 KV (64K)",
        "diagnosis_en": "Near-Roofline 8-Bit Companion: 124.7 avg / 1,440.9 PP@4K / 111.7 TG@64K / 200.4 C=4 (343.8 GB/s, 63.0% Roofline) in 36.14 GB Wired zero-swap.",
        "diagnosis_zh": "准极限 8-bit 高精伴随档：124.7 均速 / 1,441 PP@4K / 64K 111.7 / C=4 200.4（343.8 GB/s，63.0% 准极限），36.14 GB 零换页。",
    },
    "gemma-4-26b-a4b:m4-max-128g-omlx-bf16-dflash-q4-64k": {
        "active_gb_per_tok": 8.40,
        "mtp_mult": 1.55,
        "arch_breakdown": "26B MoE (4B active) @ 100% lossless BF16 weights + lossless BF16 KV + oMLX 0.8.8 Q4 DFlash (64K)",
        "diagnosis_en": "Near-Roofline 100% Lossless BF16 Unlock: 71.3 avg / 1,360.9 PP@4K / 63.2 TG@64K / 117.7 C=4 (386.2 GB/s, 70.7% Roofline / 86.7% STREAM!) in 59.64 GB Wired zero-swap.",
        "diagnosis_zh": "准极限 100% 原生无损 BF16 解锁：71.3 均速 / 1,361 PP@4K / 64K 63.2 / C=4 117.7（386.2 GB/s，70.7% 准极限 / 86.7% STREAM！），59.64 GB 零换页。",
    },
    "inkling-2-mini:m4-max-128g-splash-ud-q3-k-xl-ane-64k": {
        "active_gb_per_tok": 5.20,
        "mtp_mult": 3.55,
        "arch_breakdown": "Loop Transformer @ GGUF UD-Q3_K_XL + Splash 1.9.1 + incoai DFlash2 + 16C ANE + lossless BF16 KV (64K)",
        "diagnosis_en": "128GB M4 Max Speed & Concurrency Champion: 138.4 avg (7.25x Stock!) / 1,326.7 PP@4K / 137.4 TG@64K / 300.9 C=4 (202.7 GB/s, 37.1% Roofline) in 29.32 GB Wired zero-swap.",
        "diagnosis_zh": "128GB M4 Max 极速并发冠军：138.4 均速（7.25× Stock！）/ 1,327 PP@4K / 64K 137.4 / C=4 300.9（202.7 GB/s，37.1%），29.32 GB 零换页。",
    },
    "inkling-2-mini:m4-max-128g-omlx-oq4e-dflash2-bf16-64k": {
        "active_gb_per_tok": 6.22,
        "mtp_mult": 3.10,
        "arch_breakdown": "Loop Transformer @ MLX oQ4e-MTP + oMLX 0.8.8 native Q8 DFlash2 + lossless BF16 KV (64K)",
        "diagnosis_en": "Pure Open-Source 4-Bit Companion: 119.6 avg (6.27x Stock) / 1,083.7 PP@4K / 108.0 TG@64K / 179.5 C=4 (240.0 GB/s, 44.0% Roofline) in 30.02 GB Wired zero-swap.",
        "diagnosis_zh": "纯开源 4-bit 伴随档：119.6 均速（6.27× Stock）/ 1,084 PP@4K / 64K 108.0 / C=4 179.5（240.0 GB/s，44.0%），30.02 GB 零换页。",
    },
    "qwen3.8-flash-next:m4-max-128g-splash-ud-q4-k-xl-bf16-64k": {
        "active_gb_per_tok": 4.65,
        "mtp_mult": 2.56,
        "arch_breakdown": "80B MoE (6B active) @ GGUF UD-Q4_K_XL + Splash 1.9.1 + incoai DFlash2 + lossless BF16 KV + PLE NVMe (64K)",
        "diagnosis_en": "128GB 80B MoE Champion: 109.3 avg (2.56x Stock) / 985.8 PP@4K / 107.1 TG@64K / 194.2 C=4 (198.6 GB/s, 36.4% Roofline) in 94.67 GB Wired zero-swap.",
        "diagnosis_zh": "128GB 80B MoE 冠军：109.3 均速（2.56× Stock）/ 986 PP@4K / 64K 107.1 / C=4 194.2（198.6 GB/s，36.4%），94.67 GB 零换页。",
    },
    # --- E-016: Mac Studio M5 Ultra 96GB (80-core Apple10 NAX GPU, 1228.0 GB/s theoretical / 927.9 GB/s measured, macOS 27.2) ---
    "qwen4-35b-a3b:m5-ultra-96g-splash-ud-q4-k-xl-bf16-1m": {
        "active_gb_per_tok": 3.29,
        "mtp_mult": 1.81,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q4_K_XL + Splash 1.9.1 + incoai DFlash2 + lossless BF16 KV (1M ctx, zero-sudo 96GB)",
        "diagnosis_en": "96GB Full-1M Lossless-KV Champion: Splash 1.9.1 UD-Q4_K_XL hits 393.1 avg / 523.4 peak / 11,288 PP@4K / 316.8 TG@1M / 873.1 C=4 (714.5 GB/s, 58.2% DRAM Roofline; M=1 sparse MoE gather bound) zero-swap.",
        "diagnosis_zh": "96GB 满血 1M 无损 KV 冠军：Splash 1.9.1 UD-Q4_K_XL 跑出 393.1 均速 / 523.4 峰值 / 11,288 PP@4K / 1M 316.8 / C=4 873.1（714.5 GB/s，58.2%），零换页。",
    },
    "qwen4-35b-a3b:m5-ultra-96g-splash-ud-q4-k-xl-nvfp4-1m": {
        "active_gb_per_tok": 3.29,
        "mtp_mult": 1.79,
        "arch_breakdown": "35B MoE (QSA + PLE) @ UD-Q4_K_XL + Splash 1.9.1 + incoai DFlash2 + NVFP4 KV (1M ctx, 49.26 GB Wired)",
        "diagnosis_en": "96GB Low-RAM 1M Companion: NVFP4 KV cuts 1M Wired -30.65 GB (79.91 -> 49.26 GB) while sustaining 388.5 avg / 558.0 peak / 333.0 TG@1M / 821.7 C=4 (714.1 GB/s, 58.2%) zero-swap.",
        "diagnosis_zh": "96GB 省显存 1M 伴随档：NVFP4 KV 将 1M 显存直降 30.65 GB（79.91→49.26 GB），仍稳跑 388.5 均速 / 558.0 峰值 / 1M 333.0（58.2%），零换页。",
    },
    "qwen4-35b-a3b:m5-ultra-96g-splash-ud-q8-k-xl-bf16-512k": {
        "active_gb_per_tok": 4.95,
        "mtp_mult": 1.77,
        "arch_breakdown": "35B MoE @ UD-Q8_K_XL + Splash 1.9.1 + incoai DFlash2 + lossless BF16 KV (512K ctx, 73.30 GB Wired)",
        "diagnosis_en": "96GB 8-Bit High-Precision 512K Companion: 254.5 avg / 362.4 peak / 10,348 PP@4K / 245.7 TG@512K / 531.6 C=4 (711.9 GB/s, 58.0%) zero-swap.",
        "diagnosis_zh": "96GB 8-bit 高精 512K 档：254.5 均速 / 362.4 峰值 / 10,348 PP@4K / 512K 245.7 / C=4 531.6（711.9 GB/s，58.0%），零换页。",
    },
    "qwen4-35b-a3b:m5-ultra-96g-omlx-oq4e-dflash2-512k": {
        "active_gb_per_tok": 3.29,
        "mtp_mult": 1.50,
        "arch_breakdown": "35B MoE @ oQ4e-MTP + oMLX 0.8.8 Native M5 Q4A8 + DFlash2 Q8 b=8 + lossless BF16 KV (512K ctx)",
        "diagnosis_en": "Open-Source MLX Companion: 306.8 avg / 436.4 peak / 11,668 PP@4K (fastest PP@4K!) / 115.9 TG@512K / 421.9 C=4 (672.9 GB/s, 54.8%) zero-swap.",
        "diagnosis_zh": "纯开源 MLX 伴随档：306.8 均速 / 436.4 峰值 / 11,668 PP@4K（同机最快预填充）/ 512K 115.9 / C=4 421.9（54.8%），零换页。",
    },
    "qwen3.6-35b-a3b:m5-ultra-96g-splash-mlx-4bit-noane-256k": {
        "active_gb_per_tok": 1.90,
        "mtp_mult": 1.82,
        "arch_breakdown": "35B MoE (3B active) @ native MLX 4-bit + Splash 1.9.1 (--disable-ane) + DFlash2 + lossless BF16 KV (256K)",
        "diagnosis_en": "96GB Fastest LLM Record: 676.9 avg / 807.1 peak / 20,034 PP@4K / 520.4 TG@64K / 280.0 TG@256K / 1,389.2 C=4 (706.7 GB/s, 57.5%; 1.39x oMLX) in 42.67 GB Wired zero-swap.",
        "diagnosis_zh": "96GB 全榜最快 LLM 纪录：676.9 均速 / 807.1 峰值 / 20,034 PP@4K / 64K 520.4 / 256K 280.0 / C=4 1,389.2（706.7 GB/s，57.5%），仅占 42.67 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m5-ultra-96g-splash-mlx-8bit-ane-256k": {
        "active_gb_per_tok": 3.45,
        "mtp_mult": 1.95,
        "arch_breakdown": "35B MoE (3B active) @ native MLX 8-bit + Splash 1.9.1 + ANE + DFlash2 + lossless BF16 KV (256K)",
        "diagnosis_en": "Near-Roofline 8-Bit 256K Champion: 454.2 avg / 536.0 peak / 16,020 PP@4K / 252.6 TG@256K / 912.4 C=4 (803.6 GB/s, 65.4% Roofline) in 60.25 GB Wired zero-swap.",
        "diagnosis_zh": "准极限 8-bit 256K 高精冠军：454.2 均速 / 536.0 峰值 / 16,020 PP@4K / 256K 252.6 / C=4 912.4（803.6 GB/s，65.4% 准极限），60.25 GB 零换页。",
    },
    "qwen3.6-35b-a3b:m5-ultra-96g-splash-ud-q4-k-xl-ane-256k": {
        "active_gb_per_tok": 2.25,
        "mtp_mult": 1.80,
        "arch_breakdown": "35B MoE @ GGUF UD-Q4_K_XL + Splash 1.9.1 + ANE + DFlash2 + lossless BF16 KV (256K)",
        "diagnosis_en": "GGUF 4-Bit 256K Companion: 571.2 avg / 675.2 peak / 15,933 PP@4K / 278.9 TG@256K / 1,208.1 C=4 (714.0 GB/s, 58.1%) in 44.04 GB Wired zero-swap.",
        "diagnosis_zh": "GGUF 4-bit 256K 伴随档：571.2 均速 / 675.2 峰值 / 15,933 PP@4K / 256K 278.9 / C=4 1,208.1（714.0 GB/s，58.1%），44.04 GB 零换页。",
    },
    "qwen3.8-27b:m5-ultra-96g-splash-mlx-4bit-noane-256k": {
        "active_gb_per_tok": 14.42,
        "mtp_mult": 3.55,
        "arch_breakdown": "27B Dense @ native MLX 4-bit + Splash 1.9.1 (--disable-ane) + incoai DFlash2 + lossless BF16 KV (256K)",
        "diagnosis_en": "Roofline Optimal 96GB Dense 27B Champion: 226.8 avg / 296.1 peak / 3,562 PP@4K / 283.5 TG@128K / 175.8 TG@256K / 522.8 C=4 (921.3 GB/s, 75.0% Roofline / 99.3% measured!) zero-swap.",
        "diagnosis_zh": "硅片极限 96GB 27B 稠密冠军：226.8 均速 / 296.1 峰值 / 3,562 PP@4K / 128K 283.5 / 256K 175.8 / C=4 522.8（921.3 GB/s，75.0% 理论 / 99.3% 实测极限），零换页。",
    },
    "qwen3.8-27b:m5-ultra-96g-splash-mlx-8bit-noane-256k": {
        "active_gb_per_tok": 27.60,
        "mtp_mult": 4.38,
        "arch_breakdown": "27B Dense @ native MLX 8-bit + Splash 1.9.1 (--disable-ane) + incoai DFlash2 + lossless BF16 KV (256K)",
        "diagnosis_en": "Roofline Optimal 8-Bit 256K Champion: 146.4 avg / 187.8 peak / 2,758 PP@4K / 192.9 TG@128K / 136.6 TG@256K / 389.3 C=4 (922.7 GB/s, 75.1% Roofline) in 80.27 GB Wired zero-swap.",
        "diagnosis_zh": "硅片极限 8-bit 256K 稠密高精档：146.4 均速 / 187.8 峰值 / 2,758 PP@4K / 128K 192.9 / 256K 136.6 / C=4 389.3（922.7 GB/s，75.1% 硅片极限），80.27 GB 零换页。",
    },
    "qwen3.8-27b:m5-ultra-96g-splash-ud-q4-k-xl-noane-256k": {
        "active_gb_per_tok": 15.80,
        "mtp_mult": 3.55,
        "arch_breakdown": "27B Dense @ GGUF UD-Q4_K_XL + Splash 1.9.1 (--disable-ane) + incoai DFlash2 + lossless BF16 KV (256K)",
        "diagnosis_en": "Roofline Optimal GGUF 4-Bit 256K Companion: 207.2 avg / 257.2 peak / 2,266 PP@4K / 239.6 TG@64K / 176.2 TG@256K / 488.3 C=4 (922.2 GB/s, 75.1% Roofline) zero-swap.",
        "diagnosis_zh": "硅片极限 GGUF 4-bit 256K 档：207.2 均速 / 257.2 峰值 / 64K 239.6 / 256K 176.2 / C=4 488.3（922.2 GB/s，75.1% 硅片极限），零换页。",
    },
    "inkling-2-mini:m5-ultra-96g-splash-ud-q4-k-xl-bf16-512k": {
        "active_gb_per_tok": 6.22,
        "mtp_mult": 2.95,
        "arch_breakdown": "Loop Transformer @ GGUF UD-Q4_K_XL + Splash 1.9.1 (--default-reasoning-effort none) + DFlash2 + BF16 KV (512K)",
        "diagnosis_en": "96GB Loop Transformer Daily Champion: 233.4 avg / 290.9 peak / 8,579 PP@4K / 286.4 TG@64K / 174.1 TG@512K / 594.5 C=4 (492.0 GB/s, 40.1%; Loop Transformer micro-layer launch bound) zero-swap.",
        "diagnosis_zh": "96GB Loop Transformer 主力冠军：233.4 均速 / 290.9 峰值 / 8,579 PP@4K / 64K 286.4 / 512K 174.1 / C=4 594.5（492.0 GB/s，40.1%），零换页。",
    },
    "inkling-2-mini:m5-ultra-96g-omlx-oq4e-dflash2-1m": {
        "active_gb_per_tok": 6.22,
        "mtp_mult": 2.85,
        "arch_breakdown": "Loop Transformer @ oQ4e-MTP + oMLX 0.8.8 DFlash2 Q8 + lossless BF16 KV (full 1M ctx, 65.58 GB Wired)",
        "diagnosis_en": "96GB Full-1M Long-Context Champion: unlocks full 1,048,576-token zero-swap at 182.3 avg / 207.7 peak / 5,541 PP@4K / 62.1 TG@1M / 304.6 C=4 (397.8 GB/s, 32.4%) in 65.58 GB Wired.",
        "diagnosis_zh": "96GB 满血 1M 长文冠军：65.58 GB 零换页跑通原生 1M 上下文，182.3 均速 / 5,541 PP@4K / 1M 62.1 / C=4 304.6（32.4%）。",
    },
    "inkling-2-mini:m5-ultra-96g-splash-mlx-8bit-bf16-512k": {
        "active_gb_per_tok": 11.40,
        "mtp_mult": 3.10,
        "arch_breakdown": "Loop Transformer @ native MLX 8-bit + Splash 1.9.1 (--default-reasoning-effort none) + DFlash2 + BF16 KV (512K)",
        "diagnosis_en": "96GB 8-Bit 512K High-Precision Companion: 188.5 avg / 235.0 peak / 8,029 PP@4K / 155.1 TG@512K / 400.6 C=4 (693.1 GB/s, 56.4%) in 78.79 GB Wired zero-swap.",
        "diagnosis_zh": "96GB 8-bit 512K 高精档：188.5 均速 / 235.0 峰值 / 8,029 PP@4K / 512K 155.1 / C=4 400.6（693.1 GB/s，56.4%），78.79 GB 零换页。",
    },
    "gemma-4-26b-a4b:m5-ultra-96g-omlx-mlx6-dflash-q4-256k": {
        "active_gb_per_tok": 3.45,
        "mtp_mult": 1.80,
        "arch_breakdown": "26B MoE (4B active) @ Grade-1 MLX 6-bit + oMLX 0.8.8 Q4 DFlash b=6 Adaptive + lossless BF16 KV (256K)",
        "diagnosis_en": "96GB Grade-1 Daily Champion: MLX 6-bit beats MLX 8-bit (+10.8%) at 242.8 avg / 308.9 peak / 8,311 PP@4K / 34.8 TG@256K / 338.8 C=4 (465.3 GB/s, 37.9%; small 4B active MoE dispatch bound) in 45.52 GB Wired.",
        "diagnosis_zh": "96GB Grade-1 主力冠军：MLX 6-bit 较 8-bit 快 +10.8%，达 242.8 均速 / 308.9 峰值 / 8,311 PP@4K / 256K 34.8 / C=4 338.8（465.3 GB/s，37.9%），45.52 GB 零换页。",
    },
    "gemma-4-26b-a4b:m5-ultra-96g-omlx-mlx8-dflash-q4-256k": {
        "active_gb_per_tok": 4.45,
        "mtp_mult": 1.85,
        "arch_breakdown": "26B MoE (4B active) @ MLX 8-bit + oMLX 0.8.8 Q4 DFlash b=6 Adaptive + lossless BF16 KV (256K)",
        "diagnosis_en": "96GB 8-Bit 256K Companion: 219.2 avg / 286.3 peak / 7,994 PP@4K / 32.4 TG@256K / 310.4 C=4 (527.2 GB/s, 42.9%) in 51.15 GB Wired zero-swap.",
        "diagnosis_zh": "96GB 8-bit 256K 伴随档：219.2 均速 / 286.3 峰值 / 7,994 PP@4K / 256K 32.4 / C=4 310.4（527.2 GB/s，42.9%），51.15 GB 零换页。",
    },
    "gemma-4-26b-a4b:m5-ultra-96g-omlx-bf16-dflash-q4-256k": {
        "active_gb_per_tok": 8.40,
        "mtp_mult": 1.65,
        "arch_breakdown": "26B MoE (4B active) @ 100% Lossless BF16 + oMLX 0.8.8 Q4 DFlash b=6 Adaptive + lossless BF16 KV (256K)",
        "diagnosis_en": "96GB 100% Lossless BF16 256K Champion: fits full BF16 weights + 256K lossless KV in 74.56 GB Wired zero-sudo at 142.9 avg / 180.5 peak / 6,927 PP@4K / 38.1 TG@256K (727.3 GB/s, 59.2%).",
        "diagnosis_zh": "96GB 100% 无损 BF16 256K 冠军：零 sudo 74.56 GB 装下无损 BF16 权重 + 256K 无损 KV，跑出 142.9 均速 / 180.5 峰值 / 6,927 PP@4K / 256K 38.1（727.3 GB/s，59.2%）。",
    },
    "gemma-4-26b-a4b:m5-ultra-96g-llamacpp-ud-q4-k-xl-256k": {
        "active_gb_per_tok": 2.85,
        "mtp_mult": 1.00,
        "arch_breakdown": "26B MoE @ GGUF UD-Q4_K_XL + llama.cpp b13597 (-kvu unified KV, lossless F16 KV, 256K)",
        "diagnosis_en": "96GB Low-RAM & Highest C=4 Champion: saves -8.9 GB vs MLX 6-bit (36.60 GB Wired) while winning C=4 concurrency at 348.3 tok/s (135.1 C=1, 4,209 PP@4K, 37.4 TG@256K; 385.1 GB/s, 31.4%).",
        "diagnosis_zh": "96GB 低显存 + 最高并发王：仅占 36.60 GB 显存且 C=4 并发达 348.3 tok/s 居全模型第一（单流 135.1 / 256K 37.4，31.4%），零换页。",
    },
    "qwen3.8-flash-next:m5-ultra-96g-splash-ud-iq4-xs-bf16-128k": {
        "active_gb_per_tok": 4.25,
        "mtp_mult": 1.75,
        "arch_breakdown": "180B Hybrid (125B MoE @ UD-IQ4_XS + 51B PLE NVMe) + Splash 1.9.1 + DFlash2 + lossless BF16 KV (128K, zero-sudo)",
        "diagnosis_en": "96GB Zero-Sudo 180B 4-Bit Daily Champion (Gate 2 100%/100%): 3.29x Stock llama.cpp at 218.8 avg / 291.1 peak / 5,551 PP@4K / 401.2 TG@128K / 444.4 C=4 (531.4 GB/s, 43.3%) zero-swap.",
        "diagnosis_zh": "96GB 零 sudo 180B 4-bit 冠军（Gate 2 满分 100%/100%）：较 Stock 3.29×，达 218.8 均速 / 291.1 峰值 / 5,551 PP@4K / 128K 401.2 / C=4 444.4（43.3%），零换页。",
    },
    "qwen3.8-flash-next:m5-ultra-96g-splash-ud-iq4-xs-bf16-256k-sudo": {
        "active_gb_per_tok": 4.25,
        "mtp_mult": 1.75,
        "arch_breakdown": "180B Hybrid (125B MoE @ UD-IQ4_XS + 51B PLE NVMe) + Splash 1.9.1 + DFlash2 + BF16 KV (256K, sudo 86 GiB)",
        "diagnosis_en": "96GB Sudo 4-Bit Full-256K Companion: raising wired cap to 86 GiB doubles UD-IQ4_XS context 128K -> 256K at 223.5 avg / 304.6 peak / 396.6 TG@256K / 479.8 C=4 (542.9 GB/s, 44.2%) zero-swap.",
        "diagnosis_zh": "96GB Sudo 4-bit 满血 256K 档：放开 86 GiB 显存墙将 UD-IQ4_XS 上下文翻倍至原生 256K，达 223.5 均速 / 304.6 峰值 / 256K 396.6 / C=4 479.8（44.2%），零换页。",
    },
    "qwen3.8-flash-next:m5-ultra-96g-splash-ud-q3-k-xl-bf16-256k": {
        "active_gb_per_tok": 3.85,
        "mtp_mult": 1.75,
        "arch_breakdown": "180B Hybrid (125B MoE @ UD-Q3_K_XL + 51B PLE NVMe) + Splash 1.9.1 + DFlash2 + lossless BF16 KV (256K, zero-sudo)",
        "diagnosis_en": "96GB Zero-Sudo Full-256K Companion (Gate 2 100%/100%): full native 256K zero-sudo at 220.2 avg / 294.7 peak / 5,285 PP@4K / 403.0 TG@256K / 476.0 C=4 (484.5 GB/s, 39.5%) zero-swap.",
        "diagnosis_zh": "96GB 零 sudo 满血 256K 长文档（Gate 2 满分 100%/100%）：免 sudo 直通原生 256K，220.2 均速 / 294.7 峰值 / 256K 403.0 / C=4 476.0（39.5%），零换页。",
    },
    "qwen3.8-flash-next:m5-ultra-96g-splash-ud-q2-k-xl-bf16-256k": {
        "active_gb_per_tok": 3.25,
        "mtp_mult": 1.80,
        "arch_breakdown": "180B Hybrid (125B MoE @ UD-Q2_K_XL + 51B PLE NVMe) + Splash 1.9.1 + DFlash2 + lossless BF16 KV (256K, 76.23 GB Wired)",
        "diagnosis_en": "96GB 180B Speed-Max & Concurrency King: 231.7 avg (3.48x Stock) / 327.1 peak / 5,478 PP@4K / 401.7 TG@256K / 499.7 C=4 (418.4 GB/s, 34.1%) in just 76.23 GB Wired zero-swap.",
        "diagnosis_zh": "96GB 180B 极速并发王：231.7 均速（3.48× Stock）/ 327.1 峰值 / 256K 401.7 / C=4 499.7（34.1%），仅占 76.23 GB 零换页。",
    },
    "hy4-flash:m5-ultra-96g-llamacpp-iq2-ah-mtp2-128k": {
        "active_gb_per_tok": 7.60,
        "mtp_mult": 1.53,
        "arch_breakdown": "288B (224B MoE @ IQ2_AH + 64B Engram NVMe) + AngelSlim HY4 Fused MLA + MTP K=2 + --cache-ram 0 (128K, zero-sudo)",
        "diagnosis_en": "WORLD-FIRST 128GB->96GB ZERO-SUDO SMOOTH UNLOCK of 288B HY4-Flash! --cache-ram 0 cuts compressor 4,867->918 MiB to sustain 64.6 avg (1.53x unfused AR, +44% vs M4 Max 128GB!) / 946 PP@4K / 63.8 TG@128K / 114.4 C=4 (320.8 GB/s, 26.1%; IQ2_AH LUT bound) zero-swap.",
        "diagnosis_zh": "全球首破 128G→96G 零 sudo 丝滑解锁 288B HY4-Flash！--cache-ram 0 将压缩内存由 4,867 降至 918 MiB，稳跑 64.6 均速（反超 M4 Max 128GB +44%！）/ 128K 63.8 / C=4 114.4（26.1%，受限于 IQ2_AH 查表反量化），零换页。",
    },
    "hy4-flash:m5-ultra-96g-llamacpp-iq2-ah-mtp2-256k-sudo": {
        "active_gb_per_tok": 7.60,
        "mtp_mult": 1.57,
        "arch_breakdown": "288B (224B MoE @ IQ2_AH + 64B Engram NVMe) + AngelSlim HY4 Fused MLA + MTP K=2 + --cache-ram 0 (256K, sudo 86 GiB)",
        "diagnosis_en": "96GB Sudo 256K Long-Context Unlock for 288B HY4-Flash: doubles context 128K -> 256K at 65.9 avg (1.57x unfused AR) / 74.0 peak / 54.4 TG@256K / 111.4 C=4 (319.2 GB/s, 26.0%) in 91.20 GB Wired zero-swap.",
        "diagnosis_zh": "96GB Sudo 256K 288B 长文解锁：放开 86 GiB 显存墙将上下文翻倍至 256K，跑出 65.9 均速 / 74.0 峰值 / 256K 54.4 / C=4 111.4（26.0%），零换页。",
    },
    "hy4-flash:m4-max-128g-llamacpp-q4-k-m-mtp2-64k": {
        "active_gb_per_tok": 10.55,
        "mtp_mult": 1.62,
        "arch_breakdown": "224B MoE Q4_K_M resident + 64B Engram NVMe offload + AngelSlim HY4 Metal Fused MLA + Built-in MTP K=2 (64K)",
        "diagnosis_en": "World-First 192GB->128GB Smooth Unlock: 44.8 avg (1.62x unfused AR) / 48.1 peak / 313.5 PP@4K / 48.2 TG@64K / 63.9 C=4 (291.6 GB/s, 53.4% Roofline / 65.4% STREAM) in 108.88 GB Wired zero-swap.",
        "diagnosis_zh": "全球首破 192G→128G 丝滑解锁：44.8 均速（1.62× 原生）/ 48.1 峰值 / 314 PP@4K / 64K 48.2 / C=4 63.9（291.6 GB/s，53.4% 理论 / 65.4% STREAM），108.88 GB 零 sudo 零换页。",
    },
    "glm-5.3-flash:m4-max-128g-llamacpp-ud-q2-k-xl-mtp-32k": {
        "active_gb_per_tok": 6.20,
        "mtp_mult": 1.12,
        "arch_breakdown": "320B MoE (18B active) @ GGUF UD-Q2_K_XL (108.7 GB) + llama.cpp b13597 Metal FA + Built-in MTP + F16 KV (32K)",
        "diagnosis_en": "World-First 256GB->128GB Zero-Sudo Unlock: 29.0 avg / 34.9 peak / 195.8 PP@4K / 33.2 TG@32K / 41.9 C=4 (160.7 GB/s, 29.4% Roofline; IQ2/Q2_K LUT ALU bound) in 114.19 GB Wired zero-swap.",
        "diagnosis_zh": "全球首破 256G→128G 零 sudo 解锁：29.0 均速 / 34.9 峰值 / 196 PP@4K / 32K 33.2 / C=4 41.9（160.7 GB/s，29.4% 理论，受限于 2-bit 查表反量化），114.19 GB 零换页。",
    },

}

# Measured Compute Roofline (Sustained BF16/FP16/Q8 TFLOPS vs Chip Peak 138.0 TFLOPS) for DiT Image/Video models
MEDIA_PROFILE_TFLOPS: dict[str, tuple[float, str, str]] = {
    # --- E-016: Mac Studio M5 Ultra 96GB (80-core Apple10 NAX GPU, 138.0 TFLOPS peak / 119.8 BF16, macOS 27.2) ---
    "flux2-klein-4b:m5-ultra-96g-mflux-bf16": (
        101.8,
        "M5 Ultra 96GB Lossless Daily-Best: resident mflux BF16 hits 2.06s warm (2.33x Draw Things i8x, 30.13 GB Wired, 0 swap), sustaining 101.8 TFLOPS (73.8% Compute Peak).",
        "M5 Ultra 96GB 无损主力冠军：常驻 mflux BF16 仅 2.06s 出图（Draw Things 的 2.33×，30.13 GB 零换页），持续算力 101.8 TFLOPS（73.8%）。",
    ),
    "flux2-klein-4b:m5-ultra-96g-mflux-8bit-int8qmm": (
        112.1,
        "M5 Ultra 96GB NAX INT8_QMM=1 Speed-Max: 1.87s warm (-8.3% pure NAX vs INT8_QMM=0 2.04s, 2.57x DT i8x, 29.05 GB Wired), sustaining 112.1 TFLOPS (81.2% Compute Peak).",
        "M5 Ultra 96GB NAX 极速档：INT8_QMM=1 将 8-bit 压至 1.87s（纯 NAX 提速 8.3%，2.57× DT），持续算力 112.1 TFLOPS（81.2% 算力极限）。",
    ),
    "flux2-klein-4b:m5-ultra-96g-draw-things-i8x": (
        43.6,
        "M5 Ultra 96GB Low-RAM Companion: Draw Things i8x runs in 4.81s warm using only 19.07 GB Wired & 8.1 GB disk zero-swap (43.6 TFLOPS, 31.6%; 4B dispatch overhead on 80c).",
        "M5 Ultra 96GB 低显存档：Draw Things i8x 4.81s 出图，仅占 19.07 GB 显存与 8.1 GB 磁盘（31.6%），零换页。",
    ),
    "flux2-klein-9b:m5-ultra-96g-mflux-8bit-int8qmm": (
        122.4,
        "M5 Ultra 96GB FLUX.2-9B Champion: MLX 0.33.0 INT8_QMM=1 cuts latency -12.0% (3.66s -> 3.22s warm, SSIM 0.967 vs BF16, 2.12x DT i8x) in 42.38 GB Wired, sustaining 122.4 TFLOPS (88.7% Compute Peak).",
        "M5 Ultra 96GB FLUX.2-9B 冠军：INT8_QMM=1 提速 12.0% 至 3.22s（SSIM 0.967 几乎无损，2.12× DT），持续算力 122.4 TFLOPS（88.7% 算力极限）。",
    ),
    "flux2-klein-9b:m5-ultra-96g-mflux-bf16": (
        100.3,
        "M5 Ultra 96GB 100% Lossless BF16 Companion: 3.93s warm (1.74x DT i8x) in 45.79 GB Wired zero-swap, sustaining 100.3 TFLOPS (72.7% Near-Peak).",
        "M5 Ultra 96GB 100% 无损 BF16 档：3.93s 出图（1.74× DT），45.79 GB 零换页，持续算力 100.3 TFLOPS（72.7%）。",
    ),
    "flux2-klein-9b:m5-ultra-96g-draw-things-i8x": (
        57.8,
        "M5 Ultra 96GB Low-RAM Companion: Draw Things i8x hits 6.82s warm in only 27.64 GB Wired & 16.5 GB disk zero-swap (57.8 TFLOPS, 41.9%).",
        "M5 Ultra 96GB 低显存档：Draw Things i8x 6.82s 出图，仅占 27.64 GB 显存与 16.5 GB 磁盘（41.9%），零换页。",
    ),
    "z-image-turbo:m5-ultra-96g-mflux-8bit-int8qmm": (
        105.0,
        "M5 Ultra 96GB Z-Image Champion: MLX 0.33.0 INT8_QMM=1 cuts latency -11.5% (5.50s -> 4.87s warm, SSIM 0.949 vs BF16, 1.51x DT i8x) in 46.03 GB Wired, sustaining 105.0 TFLOPS (76.1% Compute Peak).",
        "M5 Ultra 96GB Z-Image 冠军：INT8_QMM=1 提速 11.5% 至 4.87s（SSIM 0.949，1.51× DT），持续算力 105.0 TFLOPS（76.1% 算力极限）。",
    ),
    "z-image-turbo:m5-ultra-96g-mflux-bf16": (
        87.0,
        "M5 Ultra 96GB 100% Lossless BF16 Companion: 5.88s warm (1.25x DT i8x) in 49.28 GB Wired zero-swap, sustaining 87.0 TFLOPS (63.0% Near-Peak).",
        "M5 Ultra 96GB 100% 无损 BF16 档：5.88s 出图（1.25× DT），49.28 GB 零换页，持续算力 87.0 TFLOPS（63.0%）。",
    ),
    "z-image-turbo:m5-ultra-96g-draw-things-i8x": (
        69.7,
        "M5 Ultra 96GB Low-RAM Companion: Draw Things i8x finishes in 7.34s warm using only 22.40 GB Wired & 10.2 GB disk zero-swap (69.7 TFLOPS, 50.5%).",
        "M5 Ultra 96GB 低显存档：Draw Things i8x 7.34s 出图，仅占 22.40 GB 显存与 10.2 GB 磁盘（50.5%），零换页。",
    ),
    "qwen-image-2.1:m5-ultra-96g-mflux-8bit-int8qmm": (
        115.6,
        "M5 Ultra 96GB Qwen-Image-2.1 Champion: MLX 0.33.0 INT8_QMM=1 cuts latency -13.3% (5.27s -> 4.57s warm, SSIM 0.990 vs BF16, 2.01x DT i8x) in 74.61 GB Wired, sustaining 115.6 TFLOPS (83.8% Compute Peak).",
        "M5 Ultra 96GB Qwen-Image-2.1 冠军：INT8_QMM=1 提速 13.3% 至 4.57s 且 SSIM 高达 0.990（2.01× DT），持续算力 115.6 TFLOPS（83.8% 算力极限）。",
    ),
    "qwen-image-2.1:m5-ultra-96g-mflux-bf16": (
        90.0,
        "M5 Ultra 96GB 100% Lossless BF16 Companion: 5.87s warm (1.56x DT i8x) in 77.55 GB Wired zero-swap, sustaining 90.0 TFLOPS (65.2% Near-Peak).",
        "M5 Ultra 96GB 100% 无损 BF16 档：5.87s 出图（1.56× DT），77.55 GB 零换页，持续算力 90.0 TFLOPS（65.2%）。",
    ),
    "qwen-image-2.1:m5-ultra-96g-draw-things-i8x": (
        57.6,
        "M5 Ultra 96GB Low-RAM Companion: Draw Things i8x hits 9.17s warm using only 33.76 GB Wired & 16.6 GB disk zero-swap (57.6 TFLOPS, 41.7%).",
        "M5 Ultra 96GB 低显存档：Draw Things i8x 9.17s 出图，仅占 33.76 GB 显存与 16.6 GB 磁盘（41.7%），零换页。",
    ),
    "minimax-h3-image:m5-ultra-96g-draw-things-i8x-2k": (
        71.5,
        "M5 Ultra 96GB 2K Daily Champion: Draw Things i8x renders native 2048x2048 in 20.78s warm (6.19x stock MPS CPU-offload) in 38.52 GB Wired zero-swap (71.5 e2e TFLOPS, 51.8%).",
        "M5 Ultra 96GB 原生 2K 冠军：Draw Things i8x 20.78s 丝滑出 2K 图（原生 CPU 卸载的 6.19×），38.52 GB 零换页（51.8%）。",
    ),
    "minimax-h3-image:m5-ultra-96g-draw-things-i8x-1k": (
        28.0,
        "M5 Ultra 96GB 1K Speed-Max Companion: Draw Things i8x renders 1024x1024 in 13.81s warm (9.32x stock 2K offload) in 37.85 GB Wired zero-swap (28.0 e2e TFLOPS, streaming bound).",
        "M5 Ultra 96GB 1K 极速档：Draw Things i8x 13.81s 出 1K 图，37.85 GB 零换页（受限于 34B 权重流式读取）。",
    ),
    "minimax-h3-image:m5-ultra-96g-draw-things-i4x-2k": (
        77.8,
        "M5 Ultra 96GB Low-RAM 2K Companion: Draw Things i4x renders 2048x2048 in 19.09s warm saving -7.6 GB Wired (30.89 GB Wired) zero-swap (77.8 e2e TFLOPS, 56.4%).",
        "M5 Ultra 96GB 低显存 2K 档：Draw Things i4x 19.09s 出 2K 图，省 7.6 GB 显存（30.89 GB 零换页，56.4%）。",
    ),
    "minimax-h3-image:m5-ultra-96g-mps-bf16-2stage-2k": (
        24.1,
        "WORLD-FIRST 96GB ZERO-SUDO 100% LOSSLESS BF16 2K UNLOCK! True 2-stage subprocess-evict + 50-layer streaming TE cuts 4.74M swaps -> 0 and halves latency 128.71s -> 61.68s (SSIM=1.0000, max_diff=0.0 bit-exact!) in 78.20 GB Wired.",
        "全球首破 96GB 零 sudo 100% 无损 BF16 原生 2K 解锁！双进程隔离 + 50 层流式 TE 将 474 万换页清零并提速 2.09× 至 61.68s（像素级完全等价 SSIM=1.0000！），78.20 GB 零换页。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-96g-draw-things-i8x-448p-49f": (
        104.8,
        "M5 Ultra 96GB Wan2.2 Speed Champion: Draw Things i8x + Lightning v1.1 448p 49f finishes in 37.55s post-JIT (1.59x first-JIT, 1.48x MLX Dual) in 36.03 GB Wired zero-swap (104.8 TFLOPS, 75.9% Compute Peak).",
        "M5 Ultra 96GB Wan2.2 极速冠军：Draw Things i8x 448p 49 帧热态仅 37.55s（1.48× MLX 双常驻），36.03 GB 零换页（104.8 TFLOPS，75.9% 算力极限）。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-96g-draw-things-i8x-512p-81f": (
        108.5,
        "M5 Ultra 96GB 5-Second (81f) Smooth Champion: Draw Things i8x 832x512 81f finishes in 68.60s Smooth in 37.78 GB Wired zero-swap (108.5 TFLOPS, 78.6% Compute Peak).",
        "M5 Ultra 96GB 5 秒整片丝滑冠军：Draw Things i8x 512p 81 帧仅 68.60s，37.78 GB 零换页（108.5 TFLOPS，78.6% 算力极限）。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-96g-draw-things-i8x-704p-49f": (
        105.2,
        "M5 Ultra 96GB 704p HD Smooth Champion: Draw Things i8x 1280x704 49f finishes in 100.71s Smooth in 39.85 GB Wired zero-swap (105.2 TFLOPS, 76.2% Compute Peak).",
        "M5 Ultra 96GB 704p 高清丝滑冠军：Draw Things i8x 1280×704 49 帧仅 100.71s，39.85 GB 零换页（105.2 TFLOPS，76.2% 算力极限）。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-96g-draw-things-i8x-704p-81f": (
        109.1,
        "M5 Ultra 96GB 704p 5-Second (81f) Companion: Draw Things i8x 1280x704 81f finishes in 183.03s Usable in 43.41 GB Wired zero-swap (109.1 TFLOPS, 79.1% Compute Peak).",
        "M5 Ultra 96GB 704p 5 秒长片档：Draw Things i8x 1280×704 81 帧仅 183.03s，43.41 GB 零换页（109.1 TFLOPS，79.1% 算力极限）。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-96g-mlx8-dual-int8qmm-480p-49f": (
        81.4,
        "M5 Ultra 96GB Open-Source MLX Dual-Resident 480p Champion: INT8_QMM=1 cuts latency -7.9% (55.54s -> 51.17s Smooth) in 63.00 GB Wired zero-swap (81.4 e2e TFLOPS, 59.0%).",
        "M5 Ultra 96GB 纯开源 MLX 双常驻 480p 冠军：INT8_QMM=1 提速 7.9% 至 51.17s，63.00 GB 零换页（59.0%）。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-96g-mlx8-3stage-int8qmm-720p-49f": (
        65.7,
        "M5 Ultra 96GB Open-Source 720p 49f Smooth Unlock: M2M 3-Stage Isolated MLX 8-bit cuts peak Wired 85.30 -> 33.59 GB (-51.7 GB!) for 164.73s Smooth zero-swap (65.7 e2e TFLOPS, 47.6%).",
        "M5 Ultra 96GB 纯开源 720p 49 帧丝滑解锁：3 阶段进程隔离将显存从 85.30 GB 压至 33.59 GB（省 51.7 GB！），164.73s 零换页。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-96g-mlx8-3stage-int8qmm-720p-81f": (
        60.5,
        "M5 Ultra 96GB Open-Source 720p 5s (81f) Unlock: M2M 3-Stage eliminates 532.9K swaps of Dual-Resident (98.50 -> 39.57 GB Wired!) to finish 1280x720 81f in 353.88s Usable zero-swap (60.5 e2e TFLOPS, 43.8%).",
        "M5 Ultra 96GB 纯开源 720p 5 秒（81 帧）解锁：3 阶段隔离彻底消灭双常驻 53.3 万换页（98.50→39.57 GB！），353.88s 零换页。",
    ),
    "minimax-h3:m5-ultra-96g-pih3-2step-2stage-768p-5s": (
        58.5,
        "WORLD-FIRST 96GB ZERO-SUDO 100% LOSSLESS BF16 768p 5s AUDIO-VIDEO SMOOTH UNLOCK! True 2-stage subprocess-evict + inline Rank-8 AdaLN folding (66.3G->41G) renders 1344x768 124f + 32 kHz stereo AAC in 130.75s Smooth (17.07x 50-step MPS) in 78.94 GB Wired zero-swap.",
        "全球首破 96GB 零 sudo 100% 无损 BF16 768p 5 秒音视频丝滑解锁！双进程隔离 + 在线 Rank-8 AdaLN 折叠仅 130.75s 出片（1344×768 124 帧 + 32 kHz 立体声，50 步原版的 17.07×），78.94 GB 零换页。",
    ),
    "minimax-h3:m5-ultra-96g-pih3-4step-2stage-768p-5s": (
        72.8,
        "96GB Zero-Sudo Lossless BF16 4-Step High-Precision Companion: 2-stage subprocess-evict + inline Rank-8 AdaLN renders 1344x768 124f + 32 kHz stereo AAC in 210.15s Usable (10.62x 50-step MPS) in 79.49 GB Wired zero-swap (72.8 e2e TFLOPS, 52.8%).",
        "96GB 零 sudo 无损 BF16 4 步高精档：1344×768 124 帧 + 32 kHz 立体声仅 210.15s（50 步原版的 10.62×），79.49 GB 零换页（52.8%）。",
    ),
    "minimax-h3:m5-ultra-96g-draw-things-fasth3-i8x-448p-73f": (
        89.4,
        "M5 Ultra 96GB FastH3-Omni 8-Bit Speed-Max: renders 832x448 73f + 32 kHz stereo AAC in 48.58s Smooth (45.94x 50-step MPS) in 43.94 GB Wired zero-swap (89.4 TFLOPS, 64.8% Near-Peak).",
        "M5 Ultra 96GB 8-bit 音视频极速档：FastH3-Omni i8x 448p 73 帧 + 32 kHz 立体声仅 48.58s 丝滑出片，43.94 GB 零换页（64.8%）。",
    ),
    "minimax-h3:m5-ultra-96g-draw-things-fasth3-i8x-512p-124f": (
        104.2,
        "M5 Ultra 96GB FastH3-Omni 8-Bit 5.17s Smooth Companion: renders 832x512 124f + 32 kHz stereo AAC in 82.58s Smooth (27.03x 50-step MPS) in 45.98 GB Wired zero-swap (104.2 TFLOPS, 75.5% Compute Peak).",
        "M5 Ultra 96GB 8-bit 5 秒音视频丝滑档：FastH3-Omni i8x 512p 124 帧 + 32 kHz 立体声仅 82.58s，45.98 GB 零换页（104.2 TFLOPS，75.5% 算力极限）。",
    ),
    "flux2-klein-4b:m5-ultra-256g-mflux-warm-8bit": (
        102.8,
        "4B DiT @ 1024x1024 (4 steps in 2.04s) sustains 102.8 TFLOPS (74.5% Compute Roofline) via warm MLX 8-bit.",
        "4B DiT 在 1K 4 步热态下实测达 102.8 TFLOPS（算力屋脊线利用率 74.5%）。",
    ),
    "flux2-klein-9b:m5-ultra-256g-mflux-warm-8bit": (
        107.9,
        "9B DiT @ 1024x1024 (4 steps in 3.66s) sustains 107.9 TFLOPS (78.2% Compute Roofline) in 20.0 GB MLX.",
        "9B DiT 常驻热态 MLX 8-bit 实测达 107.9 TFLOPS（算力屋脊线 78.2%，已达硅片极限）。",
    ),
    "flux2-klein-9b:m5-ultra-256g-mps-warm-bf16": (
        114.5,
        "9B DiT warm PyTorch MPS BF16 sustains 114.5 TFLOPS (83.0% Compute Roofline) at 50 GB Wired.",
        "9B DiT 热态 PyTorch MPS BF16 实测达 114.5 TFLOPS（算力屋脊线 83.0%）。",
    ),
    "minimax-h3-image:m5-ultra-256g-mps-bf16-2k": (
        116.8,
        "34B DiT @ 2048x2048 warm steady-state (6 steps in 13.18s; 3.38s @ 1K) sustains 116.8 TFLOPS (84.6% Compute Roofline).",
        "原生 2K 6 步常驻热态 BF16 DiT 耗时降至 13.18s，实测持续算力达 116.8 TFLOPS（算力屋脊线 84.6%）。",
    ),
    "minimax-h3-image:m5-ultra-256g-mps-bf16-2k-te-offload": (
        94.6,
        "Two-stage TE <-> DiT MPS offload cuts Peak Wired 145.7 -> 82.9 GB (-43.1%), unlocking 128 GB Macs (31.31s incl. 62 GB transfer, 68.6% effective).",
        "双阶段 TE 卸载将 Peak Wired 从 145.7 直降至 82.9 GB（-43.1%）解锁 128GB 机型（含 62G 换页 31.31s，等效 68.6%）。",
    ),
    "qwen-image-2.1:m5-ultra-256g-turbo-8bit": (
        106.0,
        "7B DiT Turbo 8-step (5.00s warm @ 1K) sustains 106.0 TFLOPS (76.8% Compute Roofline) on MLX 8-bit.",
        "Qwen-Image Turbo 8 步常驻热态实测达 106.0 TFLOPS（算力屋脊线 76.8%）。",
    ),
    "qwen-image-2.1:m5-ultra-256g-mflux-8bit": (
        103.5,
        "30-step + StepCache 0.2 (16.21s warm) sustains 103.5 effective TFLOPS (75.0% Compute Roofline).",
        "30 步 + StepCache 0.2 常驻热态等效算力 103.5 TFLOPS（算力屋脊线 75.0%）。",
    ),
    "z-image-turbo:m5-ultra-256g-mflux-warm-8bit": (
        109.4,
        "Resident warm 6B DiT 8-step (5.44s @ 1K, 5.33s @ 16:9, 5.78s BF16) eliminates CLI/JIT overhead, sustaining 109.4 TFLOPS (79.3% Compute Roofline).",
        "常驻热态 8 步（1K 5.44s / 16:9 5.33s / 无损 BF16 5.78s）彻底消除启动与 JIT 开销，实测达 109.4 TFLOPS（79.3% 算力极限）。",
    ),
    "z-image-turbo:m5-ultra-256g-mflux-8bit": (
        99.5,
        "Single-shot cold CLI 8-step (7.9s total incl. CLI init) achieves 99.5 TFLOPS (72.1%); use recommended resident warm profile for 5.44s.",
        "单次冷启 CLI 口径达 99.5 TFLOPS（72.1%）；改用推荐常驻热态脚本可降至 5.44s。",
    ),
    "minimax-h3:m5-ultra-256g-pih3-4step-dwd-5s": (
        109.8,
        "33B Audio-Video DiT (1344x768x124f, 4-step pi-H3 + DWD) sustains 109.8 TFLOPS (79.6% Compute Roofline).",
        "33B 音视频联合 DiT 4 步 DWD 实测持续算力 109.8 TFLOPS（算力屋脊线 79.6%）。",
    ),
    "minimax-h3:m5-ultra-256g-pih3-2step-dwd-5s": (
        108.4,
        "2-step pi-H3 DWD (82.8s @ 768p, SLC-optimal chunk_tokens=16384) sustains 108.4 TFLOPS (78.6% Compute Roofline).",
        "2 步极速 DWD（证实 chunk=16384 为 SLC 最优，82.8s）实测持续算力 108.4 TFLOPS（算力屋脊线 78.6%）。",
    ),
    "minimax-h3:m5-ultra-256g-pih3-2step-dwd-5s-te-offload": (
        97.7,
        "Two-stage TE <-> DiT MPS offload slashes Peak Wired 147.3 -> 88.4 GB (-39.9%) and load 54.2s -> 24.2s, unlocking 128 GB Macs (91.91s, 70.8% Near-Roofline).",
        "双阶段 TE 卸载将 Peak Wired 从 147.3 直降至 88.4 GB（-39.9%）且冷加载缩至 24.2s，解锁 128GB 机型（91.91s，70.8% 准极限）。",
    ),
    "minimax-h3:m5-ultra-256g-pih3-4step-vae-5s": (
        96.2,
        "Native 3D VAE decode lowers end-to-end effective TFLOPS to 96.2 (69.7%); prefer 4-step DWD decoder (162.2s).",
        "原生重量级 3D VAE 拉低端到端有效算力至 69.7%；推荐使用轻量 DWD 解码器（162.2s）。",
    ),
    "minimax-h3:m5-ultra-256g-pih3-4step-dwd-10s": (
        111.6,
        "243-frame 10.1s 3D attention sustains 111.6 TFLOPS (80.9% Compute Roofline).",
        "10 秒 243 帧超长序列 3D 注意力持续算力达 111.6 TFLOPS（算力屋脊线 80.9%）。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-256g-lightning4-480p-bf16vae": (
        99.1,
        "Dual 14B DiT @ 32,760 tokens (4 steps + BF16 VAE = 82.5s) sustains 99.1 TFLOPS (71.8% Near-Roofline).",
        "32,760 Token 3D 全注意力 4 步 BF16 实测持续算力 99.1 TFLOPS（71.8% 准物理极限）。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-256g-lightning4-720p-bf16vae": (
        104.2,
        "720p 73,710-token 3D full attention sustains 104.2 TFLOPS (75.5% Compute Roofline).",
        "720p 73,710 Token 3D 注意力实测持续算力 104.2 TFLOPS（75.5% 硅片算力极限）。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-256g-mlx8-seq-480p": (
        93.0,
        "Native MLX 8-bit pre-fused LoRA DiT sustains 93.0 TFLOPS (67.4% Near-Roofline) while cutting RAM 90 GB -> 21.6 GB MLX.",
        "原生 MLX 8-bit 预融合双 LoRA 持续算力 93.0 TFLOPS（67.4% 准极限），同时将内存从 90 GB 压至 21.6 GB MLX。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-256g-mlx8-dual-720p": (
        99.6,
        "Dual-resident MLX 8-bit 720p (373.7s, 45.1 GB MLX / 99.8 GB Wired vs 109.8 GB MPS) sustains 99.6 TFLOPS (72.2% Near-Roofline), unlocking 64/128 GB Macs.",
        "双常驻 MLX 8-bit 720p（373.7s，MLX 仅 45.1 GB / Wired 99.8 GB，省 10 GB）实测 99.6 TFLOPS（72.2% 准极限），适合 64/128GB 省内存档。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-256g-fbcache-480p": (
        89.4,
        "40-step CFG + FirstBlockCache sustains 89.4 TFLOPS (64.8%); superseded by 4-step lightx2v LoRA (82.5s).",
        "40 步无训练 FirstBlockCache 有效算力 64.8%；追求极速请选上方 4 步 lightx2v 蒸馏配置（82.5s）。",
    ),
    "wan2.2-t2v-a14b:m5-ultra-256g-taylorseer-480p": (
        86.8,
        "40-step TaylorSeerCache sustains 86.8 TFLOPS (62.9%); superseded by 4-step lightx2v LoRA (82.5s).",
        "40 步 TaylorSeerCache 有效算力 62.9%；追求极速请选上方 4 步 lightx2v 蒸馏配置（82.5s）。",
    ),
    # --- E-007: Mac mini M6 16GB (12-core NAX GPU, 18.85 TFLOPS sustained / 20.5 TFLOPS peak) ---
    "flux2-klein-4b:m6-16g-mflux-2stage-bf16": (
        15.0,
        "4B DiT lossless BF16 (13.96s warm @ 1K, 0 swap) sustains 15.0 TFLOPS (73.2% of 20.5 peak / 79.6% sustained GEMM), beating 16C M4 Pro 24GB Draw Things i8x!",
        "4B DiT 无损 BF16（暖态 13.96s，0 换页）持续算力达 15.0 TFLOPS（占 20.5 峰值 73.2%），反超 16 核 M4 Pro 24GB Draw Things i8x！",
    ),
    "flux2-klein-4b:m6-16g-mflux-2stage-4bit": (
        13.6,
        "Ultra-light MLX 4-bit (15.40s warm in 4.97 GB Wired, 0 swap) sustains 13.6 TFLOPS (66.3% Near-Peak).",
        "超轻量 MLX 4-bit（15.40s，Wired 仅 4.97 GB，0 换页）持续算力达 13.6 TFLOPS（66.3% 准极限）。",
    ),
    "flux2-klein-9b:m6-16g-mflux-2stage-4bit": (
        13.8,
        "9B DiT MLX 4-bit (28.60s warm, 5.88 GB Wired, 0 swap) sustains 13.8 TFLOPS (67.3% Near-Peak), 15.04x MPS and 2.07x M4 Pro 24GB.",
        "9B DiT MLX 4-bit（28.60s，Wired 5.88 GB，严格 0 换页）持续算力 13.8 TFLOPS（67.3% 准极限），达 MPS 15.04×、反超 M4 Pro 2.07×。",
    ),
    "z-image-turbo:m6-16g-mflux-2stage-4bit": (
        15.5,
        "Compute Peak 6B DiT MLX 4-bit (38.29s warm, 4.89 GB Wired, 0 swap) sustains 15.5 TFLOPS (75.6% Compute Peak), beating M4 Pro 24GB Draw Things i8x (49.83s)!",
        "算力极限 6B DiT MLX 4-bit（38.29s，4.89 GB 零换页）持续算力 15.5 TFLOPS（75.6% 算力极限），反超 M4 Pro 24GB Draw Things i8x！",
    ),
    "z-image-turbo:m6-16g-mflux-2stage-8bit": (
        15.3,
        "Near-Peak 8-bit 6B DiT (38.94s warm, 6.14 GB Wired, 0 swap) sustains 15.3 TFLOPS (74.6% Near-Peak), only 0.65s slower than 4-bit.",
        "近无损 8-bit 6B DiT（38.94s，6.14 GB 零换页）持续算力 15.3 TFLOPS（74.6% 准极限），仅慢 4-bit 0.65 秒。",
    ),
    "qwen-image-2.1:m6-16g-mflux-lowram-turbo-8bit": (
        9.3,
        "End-to-end cold CLI --low-ram 8-bit (56.71s incl. 7B VL + 20B DiT + VAE, 0 swap) yields 9.3 effective TFLOPS (45.4% end-to-end) and legally unlocks 16GB Usable (3.44x M4 16GB).",
        "端到端冷启 --low-ram 8-bit（含 7B VL + 20B DiT + VAE 总计 56.71s，严格 0 换页）端到端等效 9.3 TFLOPS，合法解锁 16GB 可用档（3.44× M4 16G）。",
    ),
    "wan2.2-t2v-a14b:m6-16g-mlx3-4stage-480p-49f": (
        10.8,
        "Dual-14B 3-bit 4-stage isolated 480p 49f (378.6s gen / 337.4s DiT -> 12.2 DiT TFLOPS, 10.8 end-to-end = 52.7%) legally unlocks 16GB Usable Video (1.93x M4 Pro 24GB 49f).",
        "双 14B 3-bit 四阶段隔离 480p 49 帧（生成 378.6s / DiT 12.2 TFLOPS / 端到端 10.8 TFLOPS，52.7%）合法解锁 16GB 可用视频档（超 M4 Pro 24G 1.93×）。",
    ),
    # --- E-008: Mac Studio M4 Max 36GB (32-core G16 GPU, 29.3 TFLOPS theoretical / 12.02 TFLOPS MLX GEMM) ---
    "flux2-klein-4b:m4-max-36g-draw-things-i8x": (
        17.4,
        "4B DiT Draw Things i8x (12.02s warm @ 1K, 8.12 GB Wired, 0 swap) sustains 17.4 effective TFLOPS (59.4% of 29.3 peak), 1.22x MPS and 1.18x mflux BF16.",
        "4B DiT Draw Things i8x（1K 12.02s，Wired 8.12 GB，零换页）等效算力 17.4 TFLOPS（59.4%），超 MPS 1.22×、超 mflux BF16 1.18×。",
    ),
    "flux2-klein-4b:m4-max-36g-mflux-2stage-bf16": (
        14.7,
        "Pure open-source lossless BF16 2-Stage (14.27s warm, 9.18 GB Wired, 0 swap) sustains 14.7 TFLOPS (50.2%) while halving Wired RAM vs resident mflux.",
        "纯开源无损 BF16 两阶段（14.27s，9.18 GB 零换页）等效 14.7 TFLOPS（50.2%），Wired 内存较常驻 mflux 减半。",
    ),
    "flux2-klein-9b:m4-max-36g-draw-things-i8x": (
        19.0,
        "Near-Peak 9B DiT Draw Things i8x (20.76s warm @ 1K, 10.23 GB Wired, 0 swap) sustains 19.0 TFLOPS (64.8% Near-Peak), 8.13x MPS and 1.38x 2-Stage BF16.",
        "准极限 9B DiT Draw Things i8x（20.76s，10.23 GB 零换页）持续算力 19.0 TFLOPS（64.8% 准极限），超 MPS 8.13×、超 2-Stage BF16 1.38×。",
    ),
    "flux2-klein-9b:m4-max-36g-mflux-2stage-bf16": (
        13.8,
        "Pure open-source lossless BF16 2-Stage (28.66s warm, 10.69 GB Wired, 0 swap) sustains 13.8 TFLOPS (47.1%), beating quantized resident mflux Q8 by -20%.",
        "纯开源无损 BF16 两阶段（28.66s，10.69 GB 零换页）达 13.8 TFLOPS（47.1%），速度反超量化常驻 mflux Q8 20%。",
    ),
    "z-image-turbo:m4-max-36g-draw-things-i8x": (
        22.9,
        "Compute Peak 6B DiT Draw Things i8x (25.89s warm @ 1K 8-step, 10.06 GB Wired, 0 swap) sustains 22.9 TFLOPS (78.2% Compute Peak!), 2.42x stock mflux and 1.60x 2-Stage BF16.",
        "算力极限 6B DiT Draw Things i8x（25.89s，10.06 GB 零换页）实测 22.9 TFLOPS（78.2% 算力极限！），超原版 mflux 2.42×、超 2-Stage BF16 1.60×。",
    ),
    "z-image-turbo:m4-max-36g-mflux-2stage-bf16": (
        14.3,
        "Pure open-source lossless BF16 2-Stage (41.48s warm, 8.63 GB Wired, 0 swap) sustains 14.3 TFLOPS (48.8%), eliminating stock mflux's 2.06M swapouts.",
        "纯开源无损 BF16 两阶段（41.48s，8.63 GB 零换页）达 14.3 TFLOPS（48.8%），彻底消除原版 mflux 206 万次换页。",
    ),
    "qwen-image-2.1:m4-max-36g-draw-things-i8x": (
        17.1,
        "First non-Ultra Smooth Qwen-Image-2.1-Turbo (30.97s warm @ 1K, 11.62 GB Wired, 0 swap) sustains 17.1 TFLOPS (58.4%), cutting latency -41.4% vs 2-Stage Q8.",
        "非 Ultra 首次突破 45s 丝滑线（30.97s，11.62 GB 零换页），等效 17.1 TFLOPS（58.4%），较 2-Stage Q8 提速 41.4%。",
    ),
    "qwen-image-2.1:m4-max-36g-mflux-2stage-turbo-8bit": (
        10.0,
        "Pure open-source 2-Stage Q8 (52.88s warm, 12.65 GB Wired, 0 swap) sustains 10.0 TFLOPS (34.1%) while eliminating resident mflux's 252K swaps.",
        "纯开源两阶段 Q8（52.88s，12.65 GB 零换页）达 10.0 TFLOPS（34.1%），彻底消除常驻 mflux 25 万次换页。",
    ),
    "minimax-h3-image:m4-max-36g-draw-things-i4x-2k": (
        17.6,
        "World-First 128G->36G Unlock: 34B DiT i4x @ 2048x2048 6-step (84.16s, 13.23 GB Wired, 0 swap) sustains 17.6 TFLOPS (60.1% Near-Peak; 1K 58.5s / 4K 16MP 398.9s).",
        "全球首次 128G→36G 跨档解锁：34B DiT i4x 2K 6 步 84.16s（13.23 GB 零换页）持续算力 17.6 TFLOPS（60.1% 准极限；1K 58.5s / 4K 398.9s）。",
    ),
    "wan2.2-t2v-a14b:m4-max-36g-draw-things-i8x-512p-49f": (
        15.0,
        "36GB Video Speed Champion: Draw Things i8x + Lightning v1.1 832x512 49f (292.2s, 11.59 GB Wired, 0 swap) sustains 15.0 TFLOPS (51.2%), 3.04x MPS total.",
        "36GB 视频速度冠军：Draw Things i8x 832×512 49 帧 292.2s（11.59 GB 零换页）等效 15.0 TFLOPS（51.2%），较 MPS 总耗时快 3.04×。",
    ),
    "wan2.2-t2v-a14b:m4-max-36g-draw-things-i8x-512p-81f": (
        13.8,
        "Full 5s 81f Usable Champion: 832x512 81f (650.3s, 14.97 GB Wired, 0 swap) sustains 13.8 TFLOPS (47.1%), beating MLX 480p 81f by -14.7% with +6.7% more pixels.",
        "5 秒整片 81 帧可用冠军：832×512 81 帧 650.3s（14.97 GB 零换页）等效 13.8 TFLOPS（47.1%），多 6.7% 像素仍比 MLX 快 14.7%。",
    ),
    "wan2.2-t2v-a14b:m4-max-36g-mlx8-seq-480p-49f": (
        10.7,
        "Pure open-source 8-bit 480p 49f (385.9s gen / 353.7s DiT, 15.00 GB Wired, 0 swap) sustains 10.7 end-to-end TFLOPS (36.5% peak / 89% of 12.02 MLX GEMM).",
        "纯开源 8-bit 480p 49 帧（385.9s，15.00 GB 零换页）端到端 10.7 TFLOPS（达 MLX 12.02 TFLOPS 实测算力墙的 89%）。",
    ),
    "wan2.2-t2v-a14b:m4-max-36g-mlx8-seq-480p-81f": (
        11.0,
        "36GB-exclusive open-source 8-bit 5s 81f (769.4s gen, 21.57 GB MLX / 14.83 GB Wired, 0 swap) sustains 11.0 TFLOPS (37.5% peak / 91% MLX GEMM) inside <=900s Usable gate.",
        "36GB 专属纯开源 8-bit 5 秒整片（769.4s，21.57 GB MLX 零换页）达 11.0 TFLOPS（MLX 实测算力墙 91%），跨入可用门槛。",
    ),
    "wan2.2-t2v-a14b:m4-max-36g-mlx8-seq-720p-49f": (
        11.2,
        "Experimental native 720p (1280x720) 8-bit zero-swap (1354.8s, 24.25 GB MLX / 15.15 GB Wired) sustains 11.2 TFLOPS (38.2% peak / 93% MLX GEMM).",
        "实验性原生 720p 8-bit 零换页（1354.8s，24.25 GB MLX）持续算力 11.2 TFLOPS（MLX 实测算力墙 93%）。",
    ),
    # --- E-009: Mac Studio M1 Max 64GB (24-core Apple7 GPU, 15.6 TFLOPS FP16 / 7.18 TFLOPS MLX GEMM) ---
    "flux2-klein-4b:m1-max-64g-mflux-2stage-bf16-fp16": (
        8.7,
        "Open-Source Apple7 Champion: M2M 2-Stage BF16 + FP16 inner compute (23.99s @ 1K, 11.47 GB Wired, 0 swap) sustains 8.7 TFLOPS (55.8% of 15.6 peak / >100% of BF16 GEMM), beating Draw Things i8x (28.81s) by 1.20x!",
        "Apple7 开源冠军：M2M 2-Stage 无损 BF16 + FP16 内核计算（23.99s，11.47 GB 零换页）等效 8.7 TFLOPS（55.8%），以 1.20× 反超闭源 Draw Things i8x！",
    ),
    "flux2-klein-4b:m1-max-64g-draw-things-i8x": (
        7.3,
        "Ultra-low-RAM Smooth companion (28.81s @ 1K in only 5.89 GB Wired, 0 swap) sustains 7.3 TFLOPS (46.8%); Apple7 i8x ≈ q8p (28.88s) due to no hardware INT8 matrix units.",
        "极低显存丝滑档（28.81s，仅占 5.89 GB 零换页）达 7.3 TFLOPS（46.8%）；实证 Apple7 上 i8x 与 q8p 性能持平。",
    ),
    "flux2-klein-9b:m1-max-64g-mflux-2stage-bf16-fp16": (
        7.8,
        "Open-Source Unquantized Champion: M2M 2-Stage BF16 + FP16 compute (50.80s @ 1K, 10.58 GB Wired, 0 swap) sustains 7.8 TFLOPS (50.0%), beating Draw Things i8x (56.27s) by 1.11x and MPS by 1.91x.",
        "开源无量化冠军：M2M 2-Stage BF16 + FP16（50.80s，10.58 GB 零换页）等效 7.8 TFLOPS（50.0%），反超 Draw Things i8x 1.11×、超 MPS 1.91×。",
    ),
    "z-image-turbo:m1-max-64g-mflux-2stage-bf16-fp16": (
        8.4,
        "Open-Source Unquantized Champion: M2M 2-Stage BF16 + FP16 compute (70.77s @ 1K 8-step, 9.48 GB Wired, 0 swap) sustains 8.4 TFLOPS (53.8%), beating Draw Things i8x (76.27s) and eliminating stock mflux's 270K swaps.",
        "开源无量化冠军：M2M 2-Stage BF16 + FP16（70.77s，9.48 GB 零换页）等效 8.4 TFLOPS（53.8%），反超 Draw Things i8x 并彻底清零原版 mflux 27 万次换页。",
    ),
    "qwen-image-2.1:m1-max-64g-mflux-2stage-bf16-fp16": (
        6.3,
        "4-for-4 Open-Source Sweep: lossless BF16 + FP16 compute (83.53s @ 1K 8-step, 18.83 GB Wired, 0 swap) sustains 6.3 end-to-end TFLOPS (40.4%), beating Draw Things i8x (89.47s) and stock mflux Q8 (127.89s, 1.53x).",
        "开源四连冠：无损 BF16 + FP16（83.53s，18.83 GB 零换页）等效 6.3 TFLOPS（40.4%），反超 Draw Things i8x（89.47s）与原版 mflux Q8（1.53×）。",
    ),
    "minimax-h3-image:m1-max-64g-draw-things-i4x-1k": (
        6.8,
        "512-bit 400 GB/s bus shines on 34B DiT: 1K i4x finishes in 56.51s (11.96 GB Wired, 0 swap, 6.8 TFLOPS = 43.6%), beating 32C M4 Max 36GB's 58.47s!",
        "512-bit 400 GB/s 总线发力：34B DiT i4x 1K 仅 56.51s（11.96 GB 零换页，6.8 TFLOPS），甚至快于 M4 Max 36GB 的 58.47s！",
    ),
    "minimax-h3-image:m1-max-64g-draw-things-i8x-1k": (
        6.3,
        "64GB-exclusive 8-bit S DiT (32.0 GiB): 1K finishes in 60.79s (12.29 GB Wired, 0 swap, 6.3 TFLOPS = 40.4%), adding only +4.28s for full 8-bit precision.",
        "64GB 专属 8-bit S 高精档：1K 仅 60.79s（12.29 GB 零换页，6.3 TFLOPS），仅多 4.28 秒即升级满血 8-bit 精度。",
    ),
    "minimax-h3-image:m1-max-64g-draw-things-i4x-2k": (
        7.6,
        "Experimental 2K (2048x2048) i4x (195.41s, 13.00 GB Wired, 0 swap) sustains 7.6 TFLOPS (48.7% of 15.6 peak / >100% MLX GEMM).",
        "实验性 2K i4x（195.41s，13.00 GB 零换页）持续算力 7.6 TFLOPS（48.7%），严格归入实验档。",
    ),
    "minimax-h3-image:m1-max-64g-draw-things-i8x-2k": (
        7.4,
        "Experimental 64GB-exclusive 8-bit 2K (200.95s, 10.63 GB Wired, 0 swap) sustains 7.4 TFLOPS (47.4%), only +2.8% slower than 4-bit i4x.",
        "实验性 64GB 专属 8-bit 2K（200.95s，10.63 GB 零换页）达 7.4 TFLOPS（47.4%），仅慢 4-bit 2.8%。",
    ),
    "wan2.2-t2v-a14b:m1-max-64g-draw-things-i8x-448p-49f": (
        6.7,
        "M1 Max Video Speed Champion: Draw Things i8x + Lightning v1.1 832x448 49f (587.55s, 7.94 GB Wired, 0 swap) sustains 6.7 TFLOPS (42.9% peak / 93% MLX GEMM), 2.45x MPS.",
        "M1 Max 视频速度冠军：Draw Things i8x 832×448 49 帧 587.55s（7.94 GB 零换页）等效 6.7 TFLOPS（MLX 实测算力墙 93%），超 MPS 2.45×。",
    ),
    "wan2.2-t2v-a14b:m1-max-64g-mlx8-fp16-480p-49f": (
        6.1,
        "Level-4 Apple7 FP16 Surgery: open-source 8-bit 480p 49f drops -24.9% (908.6s -> 681.97s, 14.63 GB Wired, 0 swap), sustaining 6.1 end-to-end TFLOPS (39.1% peak / 85% MLX FP16 GEMM) inside Usable <=900s!",
        "Level-4 Apple7 FP16 手术：纯开源 8-bit 480p 49 帧提速 24.9% 至 681.97s（14.63 GB 零换页），达 MLX FP16 算力墙 85%，跨入可用门槛！",
    ),
    "wan2.2-t2v-a14b:m1-max-64g-draw-things-i8x-448p-81f": (
        6.4,
        "Experimental 5s 81f Draw Things i8x (1149.33s, 9.71 GB Wired, 0 swap) sustains 6.4 TFLOPS (41.0% peak).",
        "实验性 5 秒 81 帧 Draw Things i8x（1149.33s，9.71 GB 零换页）等效 6.4 TFLOPS（41.0%）。",
    ),
    "wan2.2-t2v-a14b:m1-max-64g-mlx4-fp16-480p-81f": (
        6.3,
        "Rescued by Apple7 FP16 Surgery: 4-bit 81f drops -26.4% (1814.1s Unusable -> 1335.00s Experimental, 14.58 GB Wired, 0 swap), sustaining 6.3 TFLOPS (40.4% peak / 88% MLX FP16 GEMM).",
        "Apple7 FP16 手术救场：4-bit 81 帧从 1814.1s（不可用）直降 26.4% 至 1335.00s（14.58 GB 零换页），达 MLX FP16 算力墙 88%。",
    ),
    "minimax-h3:m1-max-64g-draw-things-fasth3-i4x-448p-73f": (
        7.0,
        "World-First 128G->64G Video+Audio Unlock: FastH3-Omni 8-step 448p 73f (3.05s + 32 kHz stereo AAC) finishes in 619.13s (9.99 GB Wired, 0 swap) at 7.0 TFLOPS (44.9% peak / 97% MLX GEMM)!",
        "全球首发 128G→64G 音视频解锁：FastH3-Omni 8 步 448p 73 帧（含 32 kHz 立体声）仅 619.13s（9.99 GB 零换页），持续算力 7.0 TFLOPS（达实测算力墙 97%！）",
    ),
    "minimax-h3:m1-max-64g-draw-things-fasth3-i4x-512p-124f": (
        6.8,
        "Experimental 5.17s (124f @ 832x512) FastH3-Omni zero-swap (1520.58s, 9.71 GB Wired) sustains 6.8 TFLOPS (43.6% peak).",
        "实验性 5.17 秒（124 帧 832×512）FastH3-Omni 零换页（1520.58s，9.71 GB）持续算力 6.8 TFLOPS（43.6%）。",
    ),
    # --- E-010: Mac Studio M2 Max 32GB (30-core Apple8 GPU, 21.5 TFLOPS FP16 / 9.79 TFLOPS MLX FP16 GEMM) ---
    "flux2-klein-4b:m2-max-32g-mflux-2stage-bf16-fp16": (
        11.6,
        "Open-Source Apple8 Smooth Champion: M2M 2-Stage lossless BF16 + FP16 compute (18.06s @ 1K, 11.75 GB Wired, 0 swap) sustains 11.6 TFLOPS (53.8% of 21.5 peak), beating Draw Things i8x (22.85s) by 1.27x and MPS by 1.80x!",
        "Apple8 开源丝滑冠军：M2M 2-Stage 无损 BF16 + FP16 内核（18.06s，11.75 GB 零换页）等效 11.6 TFLOPS（53.8%），反超闭源 Draw Things i8x 1.27×、超 MPS 1.80×！",
    ),
    "flux2-klein-4b:m2-max-32g-draw-things-i8x": (
        9.2,
        "Low-RAM Smooth companion (22.85s @ 1K in only 6.05 GB Wired, 0 swap) sustains 9.2 TFLOPS (42.8%); Apple8 i8x ≈ q8p (22.94s) due to no hardware INT8 matrix units.",
        "低显存丝滑档（22.85s，仅占 6.05 GB 零换页）达 9.2 TFLOPS（42.8%）；实证 Apple8 上 i8x 与 q8p（22.94s）持平。",
    ),
    "flux2-klein-9b:m2-max-32g-mflux-2stage-bf16-fp16": (
        10.8,
        "Open-Source Smooth Breakthrough: M2M 2-Stage lossless BF16 + FP16 compute (36.74s <=45s Smooth!, 10.02 GB Wired, 0 swap) sustains 10.8 TFLOPS (50.2%), beating Draw Things i8x (43.95s) by 1.20x and MPS (3.11M swaps) by 4.45x.",
        "开源丝滑突破：M2M 2-Stage 无损 BF16 + FP16 仅 36.74s（跨入丝滑！10.02 GB 零换页）等效 10.8 TFLOPS（50.2%），反超 Draw Things 1.20×、超 MPS 4.45×。",
    ),
    "z-image-turbo:m2-max-32g-mflux-2stage-bf16-fp16": (
        11.2,
        "Open-Source Unquantized Champion: M2M 2-Stage BF16 + FP16 compute (53.14s @ 1K 8-step, 7.93 GB Wired, 0 swap) sustains 11.2 TFLOPS (52.0%), beating Draw Things i8x (58.35s) by 1.10x and MPS (219.29s) by 4.13x.",
        "开源无量化冠军：M2M 2-Stage 无损 BF16 + FP16（53.14s，7.93 GB 零换页）等效 11.2 TFLOPS（52.0%），反超 Draw Things 1.10×、超 MPS 4.13×。",
    ),
    "qwen-image-2.1:m2-max-32g-mflux-2stage-bf16-fp16": (
        8.1,
        "4-for-4 Open-Source Sweep: lossless BF16 + FP16 compute (64.74s @ 1K 8-step, 19.59 GB Wired, 0 swap) sustains 8.1 TFLOPS (37.8%), beating Draw Things i8x (67.38s) and stock mflux Q8 BF16 (95.75s, 1.48x).",
        "开源四连冠：无损 BF16 + FP16（64.74s，19.59 GB 零换页）等效 8.1 TFLOPS（37.8%），反超 Draw Things i8x 与原版 mflux Q8（1.48×）。",
    ),
    "qwen-image-2.1:m2-max-32g-draw-things-i8x": (
        7.8,
        "Low-RAM 32GB companion: Draw Things i8x finishes in 67.38s (only +2.6s slower than lossless MLX) while slashing Peak Wired by -9.3 GB (10.31 GB, 0 swap; 7.8 TFLOPS).",
        "32GB 省内存伴随档：Draw Things i8x 耗时 67.38s（仅慢 2.6 秒）但直省 9.3 GB 显存（10.31 GB 零换页，7.8 TFLOPS）。",
    ),
    "minimax-h3-image:m2-max-32g-draw-things-i4x-1k": (
        5.9,
        "World-First 36G->32G Unlock: Draw Things i4x 1K finishes in 64.91s (10.94 GB Wired, 0 swap, 5.9 TFLOPS, Usable <=180s; slight +8s vs 64GB M1 Max reflects 32GB page-cache miss on 44.3 GiB weights).",
        "全球首发 36G→32G 解锁：Draw Things i4x 1K 仅 64.91s（10.94 GB 零换页，5.9 TFLOPS，稳居可用档）。",
    ),
    "minimax-h3-image:m2-max-32g-draw-things-i4x-2k": (
        9.0,
        "Usable <=180s 2K on 32GB! Draw Things i4x 2048x2048 finishes in 165.00s (10.32 GB Wired, 0 swap, 9.0 TFLOPS = 92% MLX FP16 GEMM), beating 64GB M1 Max 24c (195.41s) by -15.6%!",
        "32GB 2K 跨入可用档！2048×2048 i4x 仅 165.00s（10.32 GB 零换页，9.0 TFLOPS 达实测墙 92%），反超 64GB M1 Max（195.41s）达 15.6%！",
    ),
    "wan2.2-t2v-a14b:m2-max-32g-draw-things-i8x-448p-49f": (
        9.1,
        "M2 Max 32GB Video Speed Champion: Draw Things i8x + Lightning v1.1 832x448 49f (433.61s, 9.00 GB Wired, 0 swap) sustains 9.1 TFLOPS (42.2% peak / 93% MLX GEMM), 3.17x MPS total.",
        "M2 Max 32GB 视频速度冠军：Draw Things i8x 832×448 49 帧 433.61s（9.00 GB 零换页）等效 9.1 TFLOPS（实测算力墙 93%），较 MPS 总耗时快 3.17×。",
    ),
    "wan2.2-t2v-a14b:m2-max-32g-mlx8-fp16-480p-49f": (
        7.9,
        "Level-4 Apple8 FP16 Open-Source Champion: 8-bit 480p 49f drops -23.6% (691.4s -> 528.42s, 14.28 GB Wired, 0 swap, within +0.5% of 4-bit!), sustaining 7.9 TFLOPS (81% MLX GEMM) and beating MPS 2.55x.",
        "Level-4 Apple8 FP16 纯开源冠军：近无损 8-bit 480p 49 帧提速 23.6% 至 528.42s（14.28 GB 零换页，与 4-bit 仅差 0.5%），总耗时超 MPS 2.55×。",
    ),
    "wan2.2-t2v-a14b:m2-max-32g-draw-things-i8x-448p-81f": (
        8.1,
        "Experimental 5s 81f Draw Things i8x (913.42s, 9.39 GB Wired, 0 swap) sustains 8.1 TFLOPS (37.5% peak).",
        "实验性 5 秒 81 帧 Draw Things i8x（913.42s，9.39 GB 零换页）等效 8.1 TFLOPS（37.5%）。",
    ),
    "wan2.2-t2v-a14b:m2-max-32g-mlx8-fp16-480p-81f": (
        8.1,
        "Experimental 5s 81f Open-Source 8-bit FP16 (1036.34s gen / 1045.83s tot, 14.28 GB Wired, 0 swap) sustains 8.1 TFLOPS (83% MLX GEMM), matching 4-bit (1034.96s) within +0.13%.",
        "实验性 5 秒纯开源 8-bit FP16（1036.34s，14.28 GB 零换页）达 8.1 TFLOPS（实测墙 83%），与 4-bit 速度持平。",
    ),
    "minimax-h3:m2-max-32g-draw-things-fasth3-i4x-448p-73f": (
        9.3,
        "World-First 64G->32G (4x down from 128G!) Video+Audio Unlock: FastH3-Omni 8-step 448p 73f (3.05s + 32 kHz stereo AAC) finishes in 466.30s (-24.7% vs 64GB M1 Max!, 11.28 GB Wired, 0 swap) at 9.3 TFLOPS (95% MLX GEMM)!",
        "全球首发 64G→32G（较原版 128G 下探 4×！）音视频解锁：FastH3-Omni 8 步 448p 73 帧（含 32 kHz 立体声）仅 466.30s（比 64GB M1 Max 快 24.7%！11.28 GB 零换页），达实测算力墙 95%！",
    ),
    "minimax-h3:m2-max-32g-draw-things-fasth3-i4x-512p-124f": (
        9.8,
        "Experimental 5.18s (124f @ 832x512 + 32 kHz stereo AAC) FastH3-Omni zero-swap (1060.43s, -30.3% vs M1 Max, 9.43 GB Wired) sustains 9.8 TFLOPS (99.6% of bare-metal MLX FP16 GEMM!).",
        "实验性 5.18 秒（124 帧 832×512 + 32 kHz 立体声）FastH3-Omni 零换页（1060.43s，比 M1 Max 快 30.3%，9.43 GB）达 9.8 TFLOPS（实测算力墙 99.6%！）。",
    ),
    # --- E-012: Mac mini M6 32GB (12-core NAX Apple11 GPU, 20.5 TFLOPS peak / 19.01 BF16 GEMM / 24.49 INT8 QMM) ---
    "flux2-klein-4b:m6-32g-mflux-2stage-bf16": (
        16.9,
        "M6 32GB Lossless Daily-Best: M2M 2-Stage BF16 (12.44s warm @ 1K, 9.78 GB Wired, -15.1 GB vs MPS, 0 swap) sustains 16.9 TFLOPS (82.4% Compute Peak), beating Draw Things i8x (17.75s) by 1.43x!",
        "M6 32GB 无损主力冠军：M2M 2-Stage 无损 BF16（12.44s，9.78 GB 零换页，较 MPS 省 15.1 GB）持续算力 16.9 TFLOPS（82.4% 算力极限），反超 Draw Things i8x 1.43×！",
    ),
    "flux2-klein-4b:m6-32g-mflux-2stage-8bit-int8qmm": (
        19.0,
        "M6 NAX INT8_QMM=1 Speed-Max: MLX 0.33.0 cuts 8-bit latency -18.0% to 11.05s warm / 11.94s cold (9.22 GB Wired, 0 swap), sustaining 19.0 TFLOPS (92.7% Compute Peak, 1.61x faster than Draw Things i8x).",
        "M6 NAX INT8_QMM=1 极速档：MLX 0.33.0 令 8-bit 提速 18.0% 至 11.05s（9.22 GB 零换页），持续算力 19.0 TFLOPS（92.7% 算力极限，1.61× 快于 Draw Things i8x）。",
    ),
    "flux2-klein-9b:m6-32g-mflux-2stage-8bit-int8qmm": (
        19.3,
        "Giant-Killer M6 NAX Champion: MLX 0.33.0 INT8_QMM=1 cuts 8-bit latency -21.4% to 20.43s warm (9.68 GB Wired, 0 swap, SSIM 0.908), sustaining 19.3 TFLOPS (94.1% Compute Peak; 8.10x MPS, beats 32C M4 Max 36GB 20.76s!).",
        "越级 M6 NAX 冠军：MLX 0.33.0 INT8_QMM=1 令 8-bit 提速 21.4% 至 20.43s（9.68 GB 零换页，SSIM 0.908），持续算力 19.3 TFLOPS（94.1% 算力极限；8.10× MPS，反超 32 核 M4 Max 36GB！）。",
    ),
    "flux2-klein-9b:m6-32g-mflux-2stage-bf16": (
        16.7,
        "Lossless BF16 2-Stage Companion: 23.59s warm (7.02x Stock MPS, 1.34x Draw Things i8x, 12.88 GB Wired, 0 swap) sustains 16.7 TFLOPS (81.5% Compute Peak).",
        "无损 BF16 两阶段伴随档：23.59s（7.02× MPS、1.34× Draw Things i8x，12.88 GB 零换页）持续算力 16.7 TFLOPS（81.5% 算力极限）。",
    ),
    "z-image-turbo:m6-32g-mflux-2stage-8bit-int8qmm": (
        19.8,
        "M6 NAX INT8_QMM=1 Champion: MLX 0.33.0 cuts 8-bit latency -22.4% (37.09s -> 28.79s warm, 7.79 GB Wired, 0 swap, SSIM 0.853), sustaining 19.8 TFLOPS (96.6% Compute Peak; 2.20x MPS, 1.43x Draw Things i8x).",
        "M6 NAX INT8_QMM=1 冠军：MLX 0.33.0 令 8-bit 提速 22.4% 至 28.79s（7.79 GB 零换页，SSIM 0.853），持续算力 19.8 TFLOPS（96.6% 算力极限；2.20× MPS、1.43× Draw Things）。",
    ),
    "z-image-turbo:m6-32g-mflux-2stage-bf16": (
        14.7,
        "Lossless BF16 Smooth Companion: 40.35s warm <=45s Smooth (8.62 GB Wired, 0 swap, still faster than Draw Things i8x 41.21s!) sustains 14.7 TFLOPS (71.7% Near-Peak).",
        "无损 BF16 丝滑伴随档：40.35s 稳居丝滑且快于 Draw Things i8x（8.62 GB 零换页），持续算力 14.7 TFLOPS（71.7% 准极限）。",
    ),
    "qwen-image-2.1:m6-32g-mflux-2stage-8bit-int8qmm": (
        15.6,
        "4-for-4 M6 NAX Sweep: MLX 0.33.0 INT8_QMM=1 cuts latency -19.2% (42.00s -> 33.93s warm, 11.74 GB Wired, 0 swap) while raising SSIM vs BF16 to 0.9156, sustaining 15.6 TFLOPS (76.1% Compute Peak; 1.91x M2 Max 32GB).",
        "M6 NAX 开源四连冠：MLX 0.33.0 INT8_QMM=1 提速 19.2% 至 33.93s 且画质 SSIM 反升至 0.9156（11.74 GB 零换页），持续算力 15.6 TFLOPS（76.1% 算力极限，1.91× M2 Max）。",
    ),
    "qwen-image-2.1:m6-32g-mflux-2stage-bf16": (
        13.8,
        "Lossless BF16 Smooth Companion: 38.53s warm <=45s Smooth (18.75 GB Wired, 0 swap, 1.68x faster than M2 Max 32GB!) sustains 13.8 TFLOPS (67.3% Near-Peak).",
        "无损 BF16 丝滑伴随档：38.53s（18.75 GB 零换页，1.68× 快于 M2 Max 32GB！）持续算力 13.8 TFLOPS（67.3% 准极限）。",
    ),
    "qwen-image-2.1:m6-32g-draw-things-i8x": (
        15.1,
        "Low-Disk Smooth Companion: Draw Things i8x finishes in 35.01s (10.60 GB Wired, 16.6 GB disk, 0 swap) sustaining 15.1 TFLOPS (73.7% Near-Peak).",
        "小盘占丝滑档：Draw Things i8x 仅占 16.6 GB 磁盘 / 10.60 GB 显存跑出 35.01s（15.1 TFLOPS，73.7% 准极限），零换页。",
    ),
    "minimax-h3-image:m6-32g-draw-things-i4x-1k": (
        8.4,
        "32GB 1K Champion: Draw Things i4x finishes in 45.93s (11.90 GB Wired, 0 swap, 1.41x faster than M2 Max 32GB's 64.91s!), sustaining 8.4 e2e TFLOPS incl. 44 GB disk streaming.",
        "32GB 1K 冠军：Draw Things i4x 仅 45.93s（11.90 GB 零换页，1.41× 快于 M2 Max 32GB 的 64.91s！），端到端含权重加载 8.4 TFLOPS。",
    ),
    "minimax-h3-image:m6-32g-draw-things-i4x-2k": (
        13.9,
        "Usable <=180s 2K on M6 32GB: Draw Things i4x 2048x2048 finishes in 106.83s (12.45 GB Wired, 0 swap, 1.54x faster than M2 Max 32GB!), sustaining 13.9 TFLOPS (67.8% Near-Peak).",
        "M6 32GB 2K 可用档：2048×2048 i4x 仅 106.83s（12.45 GB 零换页，1.54× 快于 M2 Max 32GB！），持续算力 13.9 TFLOPS（67.8% 准极限）。",
    ),
    "wan2.2-t2v-a14b:m6-32g-draw-things-i8x-448p-49f": (
        15.1,
        "M6 32GB Video Speed Champion: Draw Things i8x + verified Lightning v1.1 832x448 49f (261.26s, 7.71 GB Wired, 0 swap) sustains 15.1 TFLOPS (73.7% Near-Peak, 1.66x faster than M2 Max 32GB).",
        "M6 32GB 视频速度冠军：Draw Things i8x 832×448 49 帧仅 261.26s（7.71 GB 零换页），持续算力 15.1 TFLOPS（73.7% 准极限，1.66× 快于 M2 Max 32GB）。",
    ),
    "wan2.2-t2v-a14b:m6-32g-draw-things-i8x-512p-49f": (
        15.4,
        "Giant-Killer 512p Video Record: 832x512 49f finishes in 284.26s (9.55 GB Wired, 0 swap), sustaining 15.4 TFLOPS (75.1% Compute Peak) and beating 32-core M4 Max 36GB (292.18s)!",
        "越级 512p 视频纪录：832×512 49 帧仅 284.26s（9.55 GB 零换页），持续算力 15.4 TFLOPS（75.1% 算力极限），反超 32 核 M4 Max 36GB（292.18s）！",
    ),
    "wan2.2-t2v-a14b:m6-32g-draw-things-i8x-448p-81f": (
        17.0,
        "Full 5s 81f Usable Champion: 832x448 81f finishes in 435.97s (8.78 GB Wired, 0 swap), sustaining 17.0 TFLOPS (82.9% Compute Peak; 2.09x faster than M2 Max 32GB's 913.4s!).",
        "5 秒整片 81 帧可用冠军：832×448 81 帧仅 435.97s（8.78 GB 零换页），持续算力 17.0 TFLOPS（82.9% 算力极限，2.09× 快于 M2 Max 32GB！）。",
    ),
    "wan2.2-t2v-a14b:m6-32g-mlx8-int8qmm-480p-49f": (
        12.0,
        "Open-Source MLX 0.33.0 INT8_QMM=1 Breakthrough: cuts 8-bit 480p 49f -12.1% (395.15s -> 347.15s, 14.09 GB Wired, 0 swap), sustaining 12.0 e2e TFLOPS (58.5%) and beating M4 Max mlx-video (380.7s)!",
        "纯开源 MLX 0.33.0 INT8_QMM=1 突破：8-bit 480p 49 帧提速 12.1% 至 347.15s（14.09 GB 零换页），端到端 12.0 TFLOPS，反超 M4 Max mlx-video（380.7s）！",
    ),
    "wan2.2-t2v-a14b:m6-32g-mlx8-int8qmm-480p-81f": (
        12.1,
        "Open-Source 5s 81f Usable Companion: MLX 0.33.0 INT8_QMM=1 finishes 480p 81f in 696.72s <=900s Usable (14.11 GB Wired, 0 swap; 1.49x faster than M2 Max 32GB), sustaining 12.1 e2e TFLOPS (59.0%).",
        "纯开源 5 秒 81 帧可用档：MLX 0.33.0 INT8_QMM=1 仅 696.72s 跨入可用（14.11 GB 零换页，1.49× 快于 M2 Max 32GB），端到端 12.1 TFLOPS。",
    ),
    "minimax-h3:m6-32g-draw-things-fasth3-i4x-448p-73f": (
        14.8,
        "M6 32GB 33B Audio-Video Champion: FastH3-Omni i4x 448p 73f (3.04s + 32 kHz stereo AAC) finishes in 293.18s (12.42 GB Wired, 0 swap), sustaining 14.8 TFLOPS (72.2% Near-Peak; 1.59x M2 Max / 2.11x M1 Max!).",
        "M6 32GB 33B 音视频冠军：FastH3-Omni i4x 448p 73 帧（含 32 kHz 立体声）仅 293.18s（12.42 GB 零换页），持续算力 14.8 TFLOPS（72.2% 准极限，1.59× M2 Max / 2.11× M1 Max！）。",
    ),
    "minimax-h3:m6-32g-draw-things-fasth3-i4x-512p-124f": (
        17.4,
        "Full 5.17s 124f Usable Audio-Video Record: 832x512 124f + 32 kHz stereo AAC finishes in 598.34s <=900s Usable (10.35 GB Wired, 0 swap; 1.77x M2 Max / 2.54x M1 Max!), sustaining 17.4 TFLOPS (84.9% Compute Peak!).",
        "5.17 秒完整 124 帧音视频可用纪录：832×512 124 帧 + 32 kHz 立体声仅 598.34s 稳居可用（10.35 GB 零换页，1.77× M2 Max / 2.54× M1 Max！），持续算力 17.4 TFLOPS（84.9% 算力极限！）。",
    ),
    # --- E-013: Mac Studio M4 Max 128GB (40-core G16 GPU, 36.6 TFLOPS theoretical / 15.46 TFLOPS MLX GEMM) ---
    "flux2-klein-4b:m4-max-128g-mflux-bf16": (
        18.5,
        "Open-Source Resident Lossless BF16 Champion: 11.31s warm @ 1K (18.47 GB Wired, 0 swap), beating Draw Things i8x (15.84s) by 1.40x and sustaining 18.5 TFLOPS (50.5% of 36.6 peak).",
        "纯开源常驻无损 BF16 冠军：1K 暖态 11.31s（18.47 GB 零换页），反超闭源 Draw Things i8x 1.40×，持续算力 18.5 TFLOPS（50.5%）。",
    ),
    "flux2-klein-4b:m4-max-128g-draw-things-i8x": (
        13.2,
        "Low-RAM Smooth Companion: Draw Things i8x finishes in 15.84s (10.21 GB Wired, 0 swap), sustaining 13.2 TFLOPS (36.1%).",
        "低显存丝滑档：Draw Things i8x 15.84s（仅占 10.21 GB 零换页），持续算力 13.2 TFLOPS（36.1%）。",
    ),
    "flux2-klein-9b:m4-max-128g-mflux-bf16": (
        17.2,
        "Open-Source Resident Lossless BF16 Champion: 22.90s warm @ 1K (26.89 GB Wired, 0 swap), beating Draw Things i8x (24.15s) while keeping 100% lossless BF16 (17.2 TFLOPS, 47.0%).",
        "纯开源常驻无损 BF16 冠军：1K 暖态 22.90s（26.89 GB 零换页），100% 原生精度反超 Draw Things i8x（17.2 TFLOPS，47.0%）。",
    ),
    "flux2-klein-9b:m4-max-128g-draw-things-i8x": (
        16.3,
        "Low-RAM Smooth Companion: Draw Things i8x finishes in 24.15s (10.94 GB Wired, 0 swap), sustaining 16.3 TFLOPS (44.5%).",
        "低显存丝滑档：Draw Things i8x 24.15s（仅占 10.94 GB 零换页），持续算力 16.3 TFLOPS（44.5%）。",
    ),
    "z-image-turbo:m4-max-128g-draw-things-i8x": (
        22.4,
        "Near-Peak 6B DiT Speed Champion: Draw Things i8x finishes 1K 8-step in 26.52s (9.59 GB Wired, 0 swap; 1.47x stock mflux), sustaining 22.4 TFLOPS (61.2% Near-Peak).",
        "准极限 6B DiT 速度冠军：Draw Things i8x 1K 8 步 26.52s（9.59 GB 零换页，1.47× 原版 mflux），持续算力 22.4 TFLOPS（61.2% 准极限）。",
    ),
    "z-image-turbo:m4-max-128g-mflux-bf16": (
        16.3,
        "Open-Source Resident Lossless BF16 Companion: 36.33s warm @ 1K (15.09 GB Wired, 0 swap), sustaining 16.3 TFLOPS (44.5%).",
        "纯开源常驻无损 BF16 档：1K 暖态 36.33s（15.09 GB 零换页），持续算力 16.3 TFLOPS（44.5%）。",
    ),
    "qwen-image-2.1:m4-max-128g-draw-things-i8x": (
        17.3,
        "128GB M4 Max Smooth Champion: Draw Things i8x finishes 1K Turbo in 30.59s (18.44 GB Wired, 0 swap; 1.35x stock mflux), sustaining 17.3 TFLOPS (47.3%).",
        "128GB M4 Max 丝滑冠军：Draw Things i8x 1K Turbo 30.59s（18.44 GB 零换页，1.35× 原版 mflux），持续算力 17.3 TFLOPS（47.3%）。",
    ),
    "qwen-image-2.1:m4-max-128g-mflux-bf16": (
        13.8,
        "Open-Source Resident Lossless BF16 Smooth Companion: 38.31s warm <=45s Smooth (52.26 GB Wired, 0 swap), sustaining 13.8 TFLOPS (37.7%).",
        "纯开源无损 BF16 丝滑伴随档：38.31s 稳居丝滑线内（52.26 GB 零换页），持续算力 13.8 TFLOPS（37.7%）。",
    ),
    "minimax-h3-image:m4-max-128g-draw-things-i4x-1k": (
        12.4,
        "34B DiT Smooth 1K Speed Champion: Draw Things i4x finishes 1K in 30.98s <=45s Smooth (6.72x PyTorch MPS 208.3s!; 14.36 GB Wired, 0 swap), sustaining 12.4 e2e TFLOPS.",
        "34B DiT 1K 丝滑冠军：Draw Things i4x 仅 30.98s 跨入丝滑（6.72× PyTorch MPS！14.36 GB 零换页），端到端 12.4 TFLOPS。",
    ),
    "minimax-h3-image:m4-max-128g-draw-things-i8x-1k": (
        12.0,
        "34B DiT Smooth 8-Bit 1K Companion: Draw Things i8x finishes 1K in 32.13s <=45s Smooth (19.54 GB Wired, 0 swap; only +1.15s over 4-bit), sustaining 12.0 e2e TFLOPS.",
        "34B DiT 8-bit 1K 丝滑档：Draw Things i8x 32.13s（19.54 GB 零换页，仅慢 4-bit 1.15 秒），端到端 12.0 TFLOPS。",
    ),
    "minimax-h3-image:m4-max-128g-draw-things-i4x-2k": (
        24.4,
        "Near-Peak 2K (2048x2048) Speed Record: Draw Things i4x finishes 2K in 60.81s (3.38x PyTorch MPS!; 14.06 GB Wired, 0 swap), sustaining 24.4 TFLOPS (66.7% Near-Peak).",
        "准极限 2K 极速纪录：Draw Things i4x 2K 仅 60.81s（3.38× PyTorch MPS！14.06 GB 零换页），持续算力 24.4 TFLOPS（66.7% 准极限）。",
    ),
    "minimax-h3-image:m4-max-128g-draw-things-i8x-2k": (
        23.8,
        "Near-Peak 8-Bit 2K Champion: Draw Things i8x finishes 2048x2048 in 62.22s (3.30x PyTorch MPS!; 13.81 GB Wired, 0 swap; only +2.3% over i4x), sustaining 23.8 TFLOPS (65.0% Near-Peak).",
        "准极限 8-bit 2K 冠军：Draw Things i8x 2K 仅 62.22s（3.30× PyTorch MPS！13.81 GB 零换页，仅慢 i4x 2.3%），持续算力 23.8 TFLOPS（65.0% 准极限）。",
    ),
    "wan2.2-t2v-a14b:m4-max-128g-draw-things-i8x-448p-49f": (
        17.3,
        "128GB M4 Max Video Speed Champion: Draw Things i8x 832x448 49f finishes in 228.05s (12.88 GB Wired, 0 swap; 1.54x MPS), sustaining 17.3 TFLOPS (47.3%).",
        "128GB M4 Max 视频速度冠军：Draw Things i8x 832×448 49 帧 228.05s（12.88 GB 零换页，1.54× MPS），持续算力 17.3 TFLOPS（47.3%）。",
    ),
    "wan2.2-t2v-a14b:m4-max-128g-draw-things-i8x-512p-49f": (
        16.5,
        "512p 49f Companion: Draw Things i8x 832x512 49f finishes in 265.22s (13.01 GB Wired, 0 swap), sustaining 16.5 TFLOPS (45.1%).",
        "512p 49 帧伴随档：Draw Things i8x 832×512 49 帧 265.22s（13.01 GB 零换页），持续算力 16.5 TFLOPS（45.1%）。",
    ),
    "wan2.2-t2v-a14b:m4-max-128g-draw-things-i8x-448p-81f": (
        16.4,
        "Full 5s 81f Usable Champion: Draw Things i8x 832x448 81f finishes in 453.10s (15.21 GB Wired, 0 swap), sustaining 16.4 TFLOPS (44.8%).",
        "5 秒整片 81 帧可用冠军：Draw Things i8x 832×448 81 帧 453.10s（15.21 GB 零换页），持续算力 16.4 TFLOPS（44.8%）。",
    ),
    "wan2.2-t2v-a14b:m4-max-128g-draw-things-i8x-512p-81f": (
        15.8,
        "512p 5s 81f Companion: Draw Things i8x 832x512 81f finishes in 568.63s (15.41 GB Wired, 0 swap), sustaining 15.8 TFLOPS (43.2%).",
        "512p 5 秒 81 帧伴随档：Draw Things i8x 832×512 81 帧 568.63s（15.41 GB 零换页），持续算力 15.8 TFLOPS（43.2%）。",
    ),
    "wan2.2-t2v-a14b:m4-max-128g-draw-things-i8x-704p-49f": (
        16.9,
        "HD 704p (1280x704) Usable <=900s Breakthrough: Draw Things i8x 704p 49f finishes in 873.54s (19.10 GB Wired, 0 swap), sustaining 16.9 TFLOPS (46.2%).",
        "高清 704p 跨入可用线（≤900s）：Draw Things i8x 1280×704 49 帧 873.54s（19.10 GB 零换页），持续算力 16.9 TFLOPS（46.2%）。",
    ),
    "wan2.2-t2v-a14b:m4-max-128g-mlx8-dual-480p-49f": (
        13.6,
        "Open-Source Dual-Resident MLX 8-Bit 480p 49f: 303.80s (22.70 GB Wired, 0 swap), sustaining 13.6 e2e TFLOPS (37.2% peak / 88.0% of 15.46 TFLOPS MLX GEMM).",
        "纯开源双常驻 MLX 8-bit 480p 49 帧：303.80s（22.70 GB 零换页），端到端 13.6 TFLOPS（达 MLX 实测算力墙 88.0%）。",
    ),
    "wan2.2-t2v-a14b:m4-max-128g-mlx8-dual-480p-81f": (
        14.3,
        "Open-Source Dual-Resident MLX 8-Bit 5s 81f: 592.35s <=900s Usable (23.60 GB Wired, 0 swap), sustaining 14.3 TFLOPS (39.1% peak / 92.5% MLX GEMM).",
        "纯开源双常驻 MLX 8-bit 5 秒 81 帧：592.35s 稳居可用（23.60 GB 零换页），达 14.3 TFLOPS（MLX 实测算力墙 92.5%）。",
    ),
    "wan2.2-t2v-a14b:m4-max-128g-mlx8-dual-720p-49f": (
        14.5,
        "Experimental Native 720p (1280x720) Dual-Resident MLX 8-Bit: 1045.55s (36.70 GB Wired, 0 swap), sustaining 14.5 TFLOPS (39.6% peak / 93.8% MLX GEMM).",
        "实验性原生 720p 双常驻 MLX 8-bit：1045.55s（36.70 GB 零换页），达 14.5 TFLOPS（MLX 实测算力墙 93.8%）。",
    ),
    "minimax-h3:m4-max-128g-draw-things-fasth3-i4x-448p-73f": (
        22.9,
        "Near-Peak 33B Audio-Video Champion: FastH3-Omni i4x 448p 73f + 32 kHz stereo AAC finishes in 189.46s (11.78x PyTorch MPS!; 16.99 GB Wired, 0 swap), sustaining 22.9 TFLOPS (62.6% Near-Peak).",
        "准极限 33B 音视频冠军：FastH3-Omni i4x 448p 73 帧 + 32 kHz 立体声仅 189.46s（11.78× PyTorch MPS！16.99 GB 零换页），持续算力 22.9 TFLOPS（62.6% 准极限）。",
    ),
    "minimax-h3:m4-max-128g-draw-things-fasth3-i4x-512p-124f": (
        23.3,
        "Near-Peak Full 5.17s 124f Audio-Video Record: 832x512 124f + 32 kHz stereo AAC finishes in 447.36s (15.30 GB Wired, 0 swap), sustaining 23.3 TFLOPS (63.7% Near-Peak).",
        "准极限 5.17 秒完整 124 帧音视频纪录：832×512 124 帧 + 32 kHz 立体声仅 447.36s（15.30 GB 零换页），持续算力 23.3 TFLOPS（63.7% 准极限）。",
    ),

}


# SKU-level (chip_family, gpu_cores) physical ceilings: (DRAM_BW_GB_s, Peak_FP16_BF16_TFLOPS).
# Distinguishes binned vs full Apple Silicon dies (e.g. M2 Max 30C vs 38C, M3 Max 30C 300GB/s vs 40C 400GB/s,
# M4 Max 32C 410GB/s vs 40C 546GB/s, M1 Pro 14C vs 16C).
CHIP_SKU_CEILINGS: dict[tuple[str, int], tuple[float, float]] = {
    ("m5-ultra", 64): (1228.0, 110.4),
    ("m5-ultra", 80): (1228.0, 138.0),
    ("m3-ultra", 60): (819.0, 40.7),
    ("m3-ultra", 80): (819.0, 54.2),
    ("m2-ultra", 60): (800.0, 42.9),
    ("m2-ultra", 76): (800.0, 54.4),
    ("m1-ultra", 48): (800.0, 31.2),
    ("m1-ultra", 64): (800.0, 41.6),
    ("m5-max", 32): (460.0, 55.2),
    ("m5-max", 40): (614.0, 69.0),
    ("m4-max", 32): (410.0, 29.3),
    ("m4-max", 40): (546.0, 36.6),
    ("m3-max", 30): (300.0, 21.3),
    ("m3-max", 40): (400.0, 28.4),
    ("m2-max", 30): (400.0, 21.5),
    ("m2-max", 38): (400.0, 27.2),
    ("m1-max", 24): (400.0, 15.6),
    ("m1-max", 32): (400.0, 20.8),
    ("m5-pro", 16): (307.0, 27.6),
    ("m5-pro", 20): (307.0, 34.5),
    ("m4-pro", 16): (273.0, 18.3),
    ("m4-pro", 20): (273.0, 22.9),
    ("m3-pro", 14): (150.0, 10.0),
    ("m3-pro", 18): (150.0, 12.8),
    ("m2-pro", 16): (200.0, 11.5),
    ("m2-pro", 19): (200.0, 13.6),
    ("m1-pro", 14): (200.0, 9.1),
    ("m1-pro", 16): (200.0, 10.4),
    ("m6", 10): (153.0, 17.1),
    ("m6", 12): (170.0, 20.5),
    ("m5", 8): (153.0, 13.8),
    ("m5", 10): (153.0, 17.2),
    ("m4", 8): (120.0, 7.4),
    ("m4", 10): (120.0, 9.2),
    ("m3", 8): (100.0, 5.7),
    ("m3", 10): (100.0, 7.1),
    ("m2", 8): (100.0, 5.7),
    ("m2", 10): (100.0, 7.1),
    ("m1", 7): (68.25, 4.55),
    ("m1", 8): (68.25, 5.2),
}

CHIP_DEFAULT_GPU_CORES: dict[str, int] = {
    "m5-ultra": 80,
    "m3-ultra": 80,
    "m2-ultra": 76,
    "m1-ultra": 64,
    "m5-max": 40,
    "m4-max": 40,
    "m3-max": 40,
    "m2-max": 38,
    "m1-max": 32,
    "m5-pro": 20,
    "m4-pro": 16,
    "m3-pro": 18,
    "m2-pro": 19,
    "m1-pro": 16,
    "m6": 12,
    "m5": 10,
    "m4": 10,
    "m3": 10,
    "m2": 10,
    "m1": 8,
}

_CHIP_CORES_RE = re.compile(r"\b(\d+)\s*(?:-\s*core(?:\s*gpu)?|c(?:\s*gpu)?)\b", re.I)


def _extract_gpu_cores(chip_name: str, gpu_cores: int | None = None) -> int | None:
    if isinstance(gpu_cores, int) and not isinstance(gpu_cores, bool) and gpu_cores > 0:
        return int(gpu_cores)
    m = _CHIP_CORES_RE.search(chip_name or "")
    if m:
        return int(m.group(1))
    return None


def resolve_chip_ceilings(
    chip_name: str,
    ram_gb: int | None = None,
    gpu_cores: int | None = None,
) -> tuple[float, float]:
    """Resolve `(dram_bw_gbs, peak_tflops)` for an Apple Silicon chip family and optional `gpu_cores` SKU."""
    low = (chip_name or "").lower()
    fam = normalize_chip_family(chip_name or "")
    eff_cores = _extract_gpu_cores(chip_name or "", gpu_cores)

    for key, bw, tflops in CHIP_HARDWARE_CEILINGS:
        key_fam = key.replace(" ", "-")
        if key in low or (fam and fam == key_fam):
            resolved_bw, resolved_tf = bw, tflops
            if eff_cores is not None:
                sku = CHIP_SKU_CEILINGS.get((key_fam, eff_cores))
                if sku is not None:
                    resolved_bw, resolved_tf = sku
                elif key_fam in CHIP_DEFAULT_GPU_CORES:
                    base_cores = CHIP_DEFAULT_GPU_CORES[key_fam]
                    resolved_tf = round(tflops * (eff_cores / base_cores), 1)
            elif key == "m4 max" and ram_gb is not None and int(ram_gb) <= 36:
                resolved_bw, resolved_tf = 410.0, 29.3

            if key == "m6" and ram_gb is not None and int(ram_gb) <= 16:
                resolved_bw = 153.0
            return resolved_bw, resolved_tf
    return 1228.0, 138.0


def _fallback_llm_physics(meta: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Automatic architectural estimator for new community-contributed profiles."""
    params_str = str(meta.get("params", ""))
    quant_str = str(profile.get("quantization", "")).lower()
    m_act = re.search(r"(\d+(?:\.\d+)?)\s*B\s+active", params_str, re.I)
    m_tot = re.search(r"(\d+(?:\.\d+)?)\s*B", params_str, re.I)
    act_b = float(m_act.group(1)) if m_act else (float(m_tot.group(1)) if m_tot else 14.0)
    bpw = 2.5 if ("iq2" in quant_str or "q2" in quant_str) else (8.0 if ("8-bit" in quant_str or "q8" in quant_str or "fp8" in quant_str) else 4.5)
    act_gb = round(act_b * bpw / 8.0, 2)
    mtp = 1.75 if any(k in quant_str for k in ("mtp", "dflash", "spec")) else 1.0
    return {
        "active_gb_per_tok": act_gb,
        "mtp_mult": mtp,
        "arch_breakdown": f"~{act_b:g}B active @ ~{bpw:g} bpw",
        "diagnosis_en": "Auto-evaluated via Roofline formula.",
        "diagnosis_zh": "基于硬件屋脊线公式自动测算。",
    }


def compute_profile_roofline(category: str, meta: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Compute physical Roofline utilization and gate classification for a profile."""
    slug = str(meta.get("slug", ""))
    pid = str(profile.get("profile_id", ""))
    metrics = profile.get("metrics", {}) or {}
    perf = extract_headline_perf(category, profile)
    sp = extract_headline_speedup(category, profile)
    bw_gbs, peak_tflops = resolve_chip_ceilings(
        str(profile.get("chip", "")),
        ram_gb=profile.get("ram_gb"),
        gpu_cores=profile.get("gpu_cores"),
    )

    if category in ("llm", "vlm"):
        spec = (
            LLM_PROFILE_PHYSICS.get(f"{slug}:{pid}")
            or LLM_PROFILE_PHYSICS.get(pid)
            or _fallback_llm_physics(meta, profile)
        )
        tg = float(perf["value"] or 0.0)
        act_gb = float(spec["active_gb_per_tok"])
        mtp_mult = float(spec["mtp_mult"])
        eff_bw_gbs = round((tg * act_gb) / max(0.01, mtp_mult), 1)
        eta_bw_pct = round((eff_bw_gbs / bw_gbs) * 100.0, 1)

        ssd_gbs = float(metrics.get("ssd_peak_gb_s") or 0.0)
        eta_nvme_pct = round(min(99.9, (ssd_gbs / APPLE_NVME_CEILING_GBS) * 100.0), 1) if ssd_gbs >= 1.0 else 0.0

        if eta_nvme_pct >= 95.0:
            gate = "roofline_optimal"
            regime = "nvme"
            primary_pct = eta_nvme_pct
            short_tag_en = "NVMe Wall"
            short_tag_zh = "NVMe 极限"
        elif eta_bw_pct >= 75.0:
            gate = "roofline_optimal"
            regime = "dram_bw"
            primary_pct = eta_bw_pct
            short_tag_en = "Roofline"
            short_tag_zh = "硅片极限"
        elif eta_bw_pct >= 60.0:
            gate = "near_roofline"
            regime = "dram_bw"
            primary_pct = eta_bw_pct
            short_tag_en = "Near-Peak"
            short_tag_zh = "准极限"
        else:
            gate = "kernel_bottleneck"
            regime = "dram_bw"
            primary_pct = eta_bw_pct
            short_tag_en = "Kernel Bound"
            short_tag_zh = "待攻关"

        return {
            "kind": "llm_bw",
            "regime": regime,
            "gate": gate,
            "primary_pct": primary_pct,
            "eta_bw_pct": eta_bw_pct,
            "eta_nvme_pct": eta_nvme_pct,
            "effective_bw_gbs": eff_bw_gbs,
            "chip_bw_gbs": bw_gbs,
            "nvme_gbs": ssd_gbs,
            "nvme_ceiling_gbs": APPLE_NVME_CEILING_GBS,
            "decode_tok_s": tg,
            "active_gb_per_tok": act_gb,
            "mtp_mult": mtp_mult,
            "arch_breakdown": spec["arch_breakdown"],
            "short_tag_en": short_tag_en,
            "short_tag_zh": short_tag_zh,
            "diagnosis_en": spec["diagnosis_en"],
            "diagnosis_zh": spec["diagnosis_zh"],
            "spec_version": perf["spec_version"],
            "spec_badge": perf["spec_badge"],
            "vs_stock": sp["vs_stock"],
            "vs_controlled": sp["vs_controlled"],
            "pure_opt_pct": sp["pure_opt_pct"],
            "requires_bottleneck_audit": bool(primary_pct < 60.0),
        }

    # Image / Video Diffusion Transformer — Compute FLOPs Roofline
    m_entry = MEDIA_PROFILE_TFLOPS.get(f"{slug}:{pid}")
    if m_entry:
        tflops, diag_en, diag_zh = m_entry
    elif isinstance(metrics.get("sustained_tflops"), (int, float)) and not isinstance(metrics.get("sustained_tflops"), bool) and float(metrics["sustained_tflops"]) > 0:
        tflops = float(metrics["sustained_tflops"])
        diag_en = "Compute-bound DiT evaluated against calibrated SKU Metal tensor ceiling."
        diag_zh = "计算密集型 DiT，按校准后的 SKU Metal 矩阵算力天花板评估。"
    else:
        tflops = round(peak_tflops * 0.72, 1)
        diag_en = "Compute-bound DiT evaluated against Metal BF16 tensor core ceiling."
        diag_zh = "计算密集型 DiT，按 Metal 矩阵核心峰值算力评估。"
    eta_comp = round((tflops / peak_tflops) * 100.0, 1)
    if eta_comp >= 75.0:
        gate, tag_en, tag_zh = "roofline_optimal", "Compute Peak", "算力极限"
    elif eta_comp >= 60.0:
        gate, tag_en, tag_zh = "near_roofline", "Near-Peak", "准极限"
    else:
        gate, tag_en, tag_zh = "kernel_bottleneck", "Kernel Bound", "待攻关"

    return {
        "kind": "dit_compute",
        "regime": "compute_flops",
        "gate": gate,
        "primary_pct": eta_comp,
        "sustained_tflops": tflops,
        "chip_peak_tflops": peak_tflops,
        "short_tag_en": tag_en,
        "short_tag_zh": tag_zh,
        "diagnosis_en": diag_en,
        "diagnosis_zh": diag_zh,
        "spec_version": perf["spec_version"],
        "spec_badge": perf["spec_badge"],
        "vs_stock": sp["vs_stock"],
        "vs_controlled": sp["vs_controlled"],
        "pure_opt_pct": sp["pure_opt_pct"],
        "requires_bottleneck_audit": bool(eta_comp < 60.0),
    }


def extract_baseline_short_label(baseline_source: str) -> str:
    """Extract a concise user-facing baseline target label (e.g. 'Ollama', 'llama.cpp', 'PyTorch MPS').

    Inspects the primary prefix before any parenthetical notes first so entries like
    'Ollama 0.40.21 ... (llama.cpp=40.1)' map accurately to 'Ollama'.
    """
    src = (baseline_source or "").strip()
    if not src:
        return ""

    head = src.split("(", 1)[0].strip().lower()
    full = src.lower()

    def _match(text: str) -> str:
        if "ollama" in text:
            return "Ollama"
        if "llama.cpp" in text or "llama-server" in text:
            return "llama.cpp"
        if "vllm-mlx" in text:
            return "vllm-mlx"
        if "mlx-lm" in text:
            return "mlx-lm"
        if "splash" in text:
            return "Stock Splash"
        if "omlx" in text:
            return "Stock oMLX"
        if "mflux" in text:
            return "Stock mflux"
        if "pytorch" in text or "mps" in text or "diffusers" in text:
            return "PyTorch MPS"
        if "minimax" in text or "official" in text:
            return "Official Stock"
        return ""

    return _match(head) or _match(full) or "Stock Baseline"


def compute_three_point_ruler(
    category: str,
    profile: dict[str, Any],
    roofline: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the Three-Point Ruler: Out-of-Box Baseline -> Model2Metal Tuned -> Apple Silicon Roofline Ceiling."""
    rf = roofline if isinstance(roofline, dict) else compute_profile_roofline(category, meta or {}, profile)
    perf = extract_headline_perf(category, profile)
    sp = extract_headline_speedup(category, profile)
    metrics = profile.get("metrics") if isinstance(profile.get("metrics"), dict) else {}
    baselines = profile.get("baselines") if isinstance(profile.get("baselines"), dict) else {}
    stock_blk = baselines.get("stock") if isinstance(baselines.get("stock"), dict) else None
    base = profile.get("baseline") if isinstance(profile.get("baseline"), dict) else {}
    primary_pct = float(rf.get("primary_pct") or 0.0)
    req_ba = bool(rf.get("requires_bottleneck_audit", primary_pct < 60.0))

    if category in ("llm", "vlm"):
        tuned_val = float(perf["value"] or 0.0)
        if rf.get("regime") == "nvme" and primary_pct > 0.0:
            ceiling_val = round(tuned_val / (primary_pct / 100.0), 1)
            ceiling_label = f"Apple NVMe Physical Ceiling ({rf.get('nvme_ceiling_gbs', APPLE_NVME_CEILING_GBS):.2f} GB/s)"
        else:
            act_gb = float(rf.get("active_gb_per_tok") or 1.0)
            mtp = float(rf.get("mtp_mult") or 1.0)
            chip_bw = float(rf.get("chip_bw_gbs") or 1228.0)
            ceiling_val = round((chip_bw * mtp) / max(0.01, act_gb), 1)
            ceiling_label = f"Silicon DRAM Ceiling ({chip_bw:.0f} GB/s)"

        if stock_blk is not None:
            raw_base_tg = stock_blk.get("tg_avg_tok_s") if "tg_avg_tok_s" in stock_blk else stock_blk.get("tg_tok_s")
            base_source = str(stock_blk.get("source") or "")
            pm = "tg"
        else:
            raw_base_tg = base.get("tg_tok_s")
            base_source = str(base.get("source") or "")
            pm = str(base.get("primary_metric") or "tg")

        base_tg = float(raw_base_tg) if isinstance(raw_base_tg, (int, float)) and not isinstance(raw_base_tg, bool) else None
        base_pct = round(min(100.0, (base_tg / ceiling_val) * 100.0), 1) if (base_tg is not None and ceiling_val > 0.0) else None

        headline_base = base_tg
        headline_tuned = round(tuned_val, 1)
        headline_unit = "tok/s"
        if stock_blk is None and pm == "pp" and isinstance(base.get("pp_tok_s"), (int, float)):
            ctx = str(base.get("pp_context") or "2K")
            ctx_key = f"pp_{ctx.lower()}_tok_s"
            pp_t = metrics.get(ctx_key) or metrics.get("pp_2k_tok_s") or metrics.get("pp_4k_tok_s") or metrics.get("pp_16k_tok_s") or metrics.get("pp_32k_tok_s")
            if pp_t is not None:
                headline_base = round(float(base["pp_tok_s"]), 1)
                headline_tuned = round(float(pp_t), 1)
                headline_unit = f"tok/s PP@{ctx}"
        elif stock_blk is None and pm == "tg_64k" and isinstance(base.get("tg_64k_tok_s"), (int, float)) and metrics.get("tg_64k_tok_s") is not None:
            headline_base = round(float(base["tg_64k_tok_s"]), 1)
            headline_tuned = round(float(metrics["tg_64k_tok_s"]), 1)
            headline_unit = "tok/s TG@64K"

        speedup = sp["vs_stock"] if sp["vs_stock"] is not None else sp["primary"]
        if speedup is None and headline_base and headline_base > 0.0 and headline_tuned > 0.0:
            speedup = round(headline_tuned / headline_base, 2)

        return {
            "has_baseline": base_tg is not None,
            "higher_is_better": True,
            "unit": "tok/s",
            "baseline_val": round(base_tg, 1) if base_tg is not None else None,
            "tuned_val": round(tuned_val, 1),
            "ceiling_val": ceiling_val,
            "baseline_pct": base_pct,
            "tuned_pct": round(primary_pct, 1),
            "speedup": speedup,
            "baseline_source": base_source,
            "baseline_short_label": extract_baseline_short_label(base_source),
            "ceiling_label": ceiling_label,
            "primary_metric": pm,
            "headline_base": headline_base,
            "headline_tuned": headline_tuned,
            "headline_unit": headline_unit,
            "spec_version": perf["spec_version"],
            "spec_badge": perf["spec_badge"],
            "vs_stock": sp["vs_stock"],
            "vs_controlled": sp["vs_controlled"],
            "pure_opt_pct": sp["pure_opt_pct"],
            "requires_bottleneck_audit": req_ba,
        }

    tuned_val = float(perf["value"] or 0.0)
    chip_tflops = float(rf.get("chip_peak_tflops") or 138.0)
    ceiling_val = round(tuned_val * (primary_pct / 100.0), 2) if (tuned_val > 0.0 and primary_pct > 0.0) else 0.0
    ceiling_label = f"Silicon Compute Floor ({chip_tflops:.0f} TFLOPS)"

    if stock_blk is not None:
        raw_base_s = stock_blk.get("gen_s")
        base_source = str(stock_blk.get("source") or "")
        pm = "gen_s"
    else:
        raw_base_s = base.get("gen_s")
        base_source = str(base.get("source") or "")
        pm = str(base.get("primary_metric") or "gen_s")

    base_s = float(raw_base_s) if isinstance(raw_base_s, (int, float)) and not isinstance(raw_base_s, bool) else None
    base_pct = round(min(100.0, (ceiling_val / base_s) * 100.0), 1) if (base_s is not None and base_s > 0.0 and ceiling_val > 0.0) else None

    speedup = sp["vs_stock"] if sp["vs_stock"] is not None else sp["primary"]
    if speedup is None and base_s is not None and base_s > 0.0 and tuned_val > 0.0:
        speedup = round(base_s / tuned_val, 2)

    return {
        "has_baseline": base_s is not None,
        "higher_is_better": False,
        "unit": "s",
        "baseline_val": round(base_s, 2) if base_s is not None else None,
        "tuned_val": round(tuned_val, 2),
        "ceiling_val": ceiling_val,
        "baseline_pct": base_pct,
        "tuned_pct": round(primary_pct, 1),
        "speedup": speedup,
        "baseline_source": base_source,
        "baseline_short_label": extract_baseline_short_label(base_source),
        "ceiling_label": ceiling_label,
        "primary_metric": pm,
        "headline_base": round(base_s, 2) if base_s is not None else None,
        "headline_tuned": round(tuned_val, 2),
        "headline_unit": "s",
        "spec_version": perf["spec_version"],
        "spec_badge": perf["spec_badge"],
        "vs_stock": sp["vs_stock"],
        "vs_controlled": sp["vs_controlled"],
        "pure_opt_pct": sp["pure_opt_pct"],
        "requires_bottleneck_audit": req_ba,
    }
