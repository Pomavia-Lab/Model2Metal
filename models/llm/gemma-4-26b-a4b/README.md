# Gemma-4-26B-A4B — Apple Silicon Optimization Guide

> **Experiment ID**: `E-001` · **Verified Platform**: Apple M5 Ultra (80-core GPU, 256 GB) · **Recommended Engine**: **`oMLX 0.8.5`** *(pin `0.8.5` — avoid `0.8.6rc1` 64K regression)* · **Date**: `2026-12-07`

## Core Takeaway

Classic GQA showcase for Law 03 + DFlash speculative decoding: combining **`z-lab/gemma-4-26B-A4B-it-DFlash`** (`adaptive b=9`, `0.86 GB`) with **`TurboQuant 4-bit KV`** on **`oMLX 0.8.5`** achieves **`328.9 tok/s`** peak TG (`+19.6%` over `0.8.3`, `314.8 E2E`, `4.19 tok/cycle @ 85.6%` accept), **`6,482.8 tok/s`** PP@16K, and **`122.3 tok/s`** TG@64K (`+56.3%` over BF16 KV).

## Controlled Version Ablation (`0.8.3` vs `0.8.5` vs `0.8.6rc1`, M5 Ultra 256 GB)

| Engine | PP@16K | PP@32K | PP@64K | TG Peak (Real) | TG E2E | TG Sampled | TG@64K | Batch-4 | Wired | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `oMLX 0.8.3` (`DFlash+TQ4`) | 6,726.2 | 5,907.5 | 4,663.8 | 275.0 | 261.9 | — | 122.3 | 299.4 | 23.0 GB | Previous baseline |
| **`oMLX 0.8.5` (`DFlash+TQ4`)** | **6,482.8** | **5,966.0** | **4,724.1** | **328.9** *(+19.6%)* | **314.8** | **265.4** | **122.3** | 280.2 | 32.6 GB | **Recommended (`⭐`)** |
| `oMLX 0.8.6rc1` (`DFlash+TQ4`) | — | — | — | — | — | — | **88.0** *(-28.0%!)* | — | — | **Rejected**: severe 64K regression |

## Roofline & Version-Pinning Warning

1. **Roofline (`M5 Ultra = 1,228.0 GB/s`)**: `active_gb = 3.01 GB` (`1.35` dense + `0.80` routed `8/128` + `0.86` DFlash), `mtp_mult = 2.12` (`328.9 / 154.9`): `eff_bw = (328.9 * 3.01) / 2.12 = 467.0 GB/s` (`eta_BW = 38.0%`, `kernel_bottleneck` due to compact 30-layer `72 MB/layer` dispatch).
2. **Do NOT upgrade Gemma-4 to `oMLX 0.8.6rc1`**: Controlled cold-cache testing in `E-001` uncovered a **`-28.0%` TG@64K regression** (`122.3 → 88.0 tok/s`) on `0.8.6rc1`. Pin **`oMLX 0.8.5`** until upstream resolves the 64K GQA+DFlash regression.
3. **Keep `a8_prefill_enabled=false`**: Gemma-4's quantization/group layout does not benefit from M5 `QxA8`.
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **Root Cause & 2-Line O(1) Fix (`model2metal/patches/omlx_kv_roll_fix.py`)**: Audited `oMLX 0.8.6rc1` (`omlx/patches/kv_roll.py:reserve_append_room` called every speculative verify cycle by `fused_batch.py:268`). Stock `0.8.6rc1` lacked a capacity check and unconditionally ran full-KV `mx.concatenate`, causing `-28.0%` `TG@64K` regression (`122.3 -> 88.0 tok/s`). Our O(1) guard (`keys.shape[2] >= offset + step`) lifts `TG@64K` to **`151.0 tok/s`** (**+71.6%** vs stock `0.8.6rc1`, **+23.5%** vs `0.8.5`).
- **Drafter Quantization & Block Ablation**: `DFlash Q8 (gs=64) + block=9 + TQ4` hits **`339.7 tok/s`** (peak `345.3`, `Batch-4 290.8`, `Wired 27.8-29.8 GB`). Negative trials: `Q8 + block=12` regressed to `310.0`; `Q4` drafter regressed to `319.0`; `a8_prefill_enabled=true` is rejected (HTTP 400 on Gemma-4).
