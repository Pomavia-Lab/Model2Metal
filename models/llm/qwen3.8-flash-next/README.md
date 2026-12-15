# Qwen3.8-Flash-Next — Apple Silicon Optimization Guide

> **Experiment ID**: `E-001` · **Verified Platform**: Apple M5 Ultra (80-core GPU, 256 GB) · **Engine**: `oMLX 0.8.6rc1` (`mlx 0.32.5`) · **Date**: `2026-12-07`

## Core Takeaway

On 256 GB M5 Ultra, choose **`oQ8e-mtp` (8-bit, `group_size=64`, 195 GB)** over 6-bit (`oQ6e`): 8-bit `gs=64` satisfies M5's `QxA8` hardware dispatch (`bits ∈ {4,5,8}, gs=64`) while giving near-lossless precision.

Upgrading from `oMLX 0.8.3` to **`oMLX 0.8.6rc1`** (where the legacy `qwen4_gdn_decode_wide_proj` flag was merged into the built-in default path via `#5921`) unlocks substantial prefill & concurrency gains:

## Controlled Upgrade Ablation (`0.8.3` vs `0.8.6rc1`, M5 Ultra 256 GB)

| Metric | `oMLX 0.8.3` (`WideProj` flag) | **`oMLX 0.8.6rc1` (`#5921` built-in)** | Delta |
|---|---:|---:|---:|
| `PP@32K` | 5,693.0 tok/s | **6,181.7 tok/s** | **`+8.6%`** |
| `PP@64K` | 5,525.0 tok/s | **6,117.8 tok/s** | **`+10.7%`** |
| `TG C=1` Peak | 138.5 tok/s *(synth)* | **133.0 tok/s** *(126.0 E2E)* | `-4.0%` |
| `TG@64K` | — | **88.8 tok/s** | Verified |
| `TG C=2@16K` | — | **96.2 tok/s** | Verified |
| `Batch-2` | — | **97.8 tok/s** | Verified |
| `Batch-4` Aggregate | 122.1 tok/s | **157.1 tok/s** | **`+28.7%`** |
| Peak Wired RAM | 212.9 GB | **210.3 GB** | **`-2.6 GB`** |
| Quality Gate | 3/3 PASS | **3/3 PASS** | Zero degradation |

## Roofline & Explicit Trade-off Notes

1. **Roofline (`M5 Ultra = 1,228.0 GB/s`)**: `active_gb = 8.00 GB` (`4.57` GDN/dense + `2.51` routed `10/512` + `0.92` MTP), `mtp_mult = 2.02`: `eff_bw = (133.0 * 8.00) / 2.02 = 526.7 GB/s` (`eta_BW = 42.9%`, `kernel_bottleneck` due to `10/512` fine-grained scatter + `57.6 GB` PLE lookup).
2. **Transparent 4D Trade-off**: Upgrading to `0.8.6rc1` trades `-4.0%` single-stream `C=1` decode (`138.5 → 133.0 tok/s`) for **`+28.7%` Batch-4 throughput (`122.1 → 157.1 tok/s`)**, **`+8.6%` to `+10.7%` long-prompt Prefill (`>6,100 tok/s` up to 64K)**, and **`-2.6 GB` lower peak Wired RAM (`210.3 GB`)**, making it strictly stronger for agentic / multi-session / long-context deployments.
3. **Configuration Hygiene**: Remove the deprecated `qwen4_gdn_decode_wide_proj` flag on `oMLX >= 0.8.6` (now always-on via `#5921`). Keep `ple_ssd_offload = false` on 256 GB Macs (only use PLE-SSD on 192 GB Macs to save 53.6 GB RAM).
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **Law 03 Confirmed (Disable `TQ8` -> Lossless `BF16 KV`)**: Turning `turboquant_kv_enabled=false` on `oMLX 0.8.6rc1 + omlx_kv_roll_fix.py + MTP5` lifts `C=1` from `133.0` (`E-001 TQ8`) to **`145.5 tok/s`** (+9.4%, +5.0% vs `0.8.3` `138.5`), Admin `Batch-4` to **`184.2`** (+50.9% vs `0.8.3`; real `C=4 187.1`), and `TG@64K` to **`121.1`** (+36.4% vs `88.8`) in `191.1-209.8 GB` Wired (`3/3` passed).
- **Negative Ablation (`qwen4_exp` DFlash2 Hook)**: Hooking `incoai/Qwen3.8-Flash-Next-DFlash2` (`block=8`) succeeded functionally but acceptance capped at `50%-65%` (`107.7 tok/s` C=1) due to `hyper_connection_mixer` vs trained 4-stream mean mismatch. Keep lossless `BF16 KV + MTP5`.
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · World-First `128 GB -> 64 GB` Smooth Unlock!)

- **Zero-Sudo Smooth Champion (`m1-max-64g-llamacpp-ud-q2-k-xl-ple-dflash2.yaml`, `min_ram_gb: 128 -> 64`)**: Offloading ONLY the single `27 GiB` 51.2B N-gram tensor (`-ot 'per_layer_token_embd\.weight=CPU'`) on `llama.cpp b13171` keeps 100% of the 125B MoE in Metal GPU RAM with zero swap: **`UD-Q2_K_XL + incoai DFlash2 Q4`** hits **`TG@4K = 32.6`**, **`TG@32K = 30.0`**, **`PP@4K = 226.0`** (`W=56.16 GB, sw=0, Q=3/3`, Smooth `>=30 tok/s`!).
- **Compact & Dual-State `sudo 58 GiB` Cliff**: Zero-sudo `UD-IQ2_XS + DFlash2` sustains `TG@32K = 32.4` in `52.38 GB`; `UD-Q2_0 -np 4` serves **`C4 = 41.0 tok/s`** in `46.29 GB`. Under `sudo sysctl -w iogpu.wired_limit_mb=59392` (`58.00 GiB`), **`UD-IQ3_XXS` (3.1-bpw, single-step FP16 KV)** crosses the `51.84 GiB` zero-sudo crash cliff cleanly zero-swap (`C1=22.5, TG@32K=21.6, PP@4K=228.0, W=58.95 GB`; adding DFlash2 triggers `51K` swapouts at `60.01 GB` and is excluded).
