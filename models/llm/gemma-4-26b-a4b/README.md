# Gemma-4-26B-A4B — Apple Silicon Optimization Guide

## 🚀 30-Second Quickstart (24 GB Mac mini & 256 GB Mac Studio)

- **One-Command Auto-Deploy** *(automatically applies Q4 DFlash drafter, TurboQuant KV & `omlx_kv_roll_fix`)*:
  ```bash
  pip install "omlx==0.8.6rc1"
  m2m deploy gemma-4-26b-a4b --cn && m2m run gemma-4-26b-a4b
  # Connect Cherry Studio / Chatbox to http://127.0.0.1:8000/v1, then verify live speed:
  m2m verify gemma-4-26b-a4b
  ```
- **Verified Bare-Metal Targets**: `M4 Pro 24 GB` **`88.1 tok/s`** (`1.64×` vs Ollama, zero `sudo`) · `M4 24 GB` **`45.6 tok/s`** (`81.6%` Roofline) · `M5 Ultra 256 GB` **`339.7 tok/s`** (`151.0 @ 64K`) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

---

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
## E-003 Engineering Traceability & 24 GB M4 Pro Bare-Metal Unlock (2026-12-09)

- **Zero-Sudo 24 GB Champion (`m4-pro-24g-4bit-dflash-q4-tq4.yaml`)**: Under macOS 26.3.1 stock `17.76 GiB` Metal working-set limit (`273 GB/s` M4 Pro 16c GPU), `oMLX 0.8.6rc1` + `omlx_kv_roll_fix.py` + `Q4 (gs=64) DFlash (b=8)` + `TQ4 KV` (limiting hot/SSD cache to `256 MB`) reaches **`88.1 tok/s` `C=1`** (`1.64x` vs Ollama `UD-Q4_K_XL` `53.9`, `+55%` `C=4` vs `vllm-mlx`), **`111.1 tok/s` `C=4`**, `PP@4K 595.0`, `TG@16K 47.2` at **`20.27 GB` Wired / `swapouts=0`** (`188.9 GB/s`, **`69.2%` DRAM Roofline**, `3/3` quality passed).
- **Negative Ablations**: `DFlash Q8 + TQ4` (`87.7 C=1`) and `Q8 + BF16 KV` (`92.4 C=1`, `95.0 C=4`) triggered `4,716–6,148` swapouts on 24 GB; re-quantizing 4-bit weights to `3-bit` failed quality (`0/3–2/3` repetition collapse) and is rejected.
## E-004 Engineering Traceability & 24 GB Base M4 (120 GB/s) Benchmark (2026-12-09)

- **Roofline-Optimal 24 GB Base M4 (`81.6%` DRAM Ceiling, `m4-24g-4bit-dflash-q4-tq8.yaml`)**: Under zero-sudo macOS 27.2.1 (`17.76 GiB` stock Metal working set, `120 GB/s` 10c M4), `oMLX 0.8.6rc1 + omlx_kv_roll_fix.py + Q4 (gs=64, b=8) DFlash + TQ8 KV` reaches **`45.64 tok/s` `C=1`** (`1.71x` vs Ollama `UD-Q4_K_XL` `26.66`, **`97.9 GB/s` = `81.6%` Roofline**, `+12.4 pct` higher efficiency than M4 Pro `69.2%`), **`54.10` `C=4`**, `PP@4K 361.9` at `19.92 GB` Wired / `swapouts=0` (`3/3` pass).
- **Zero-Sudo `32K` Long-Context Unlock (`m4-24g-4bit-dflash-q4-tq4-32k.yaml`)**: Switching to `TQ4 KV` unlocks full **`32K` zero-swap** on macOS 27.2.1 (`PP@32K=277.7`, **`TG@32K=20.48`**, `C=1 44.42`, `79.4%` Roofline, `19.88 GB` Wired).
- **Negative Ablations**: `DFlash BF16` (`44,944` swapouts) and `DFlash Q8` (`4,268` swapouts) exceed 24 GB zero-swap; `4-bit -> 3-bit` re-quantization again collapses quality (`1/3–2/3` repetition) and is rejected.
### Mac mini M4 16GB (E-006 · 120 GB/s · Zero-Sudo `11.84 GiB` Metal Cap)

Unlocked 26B MoE from `24 GB -> 16 GB` with **zero swap** (`3/3` pass) on `llama.cpp b13067` (Splash v1.8.0 does not yet support Gemma-4 GGUF):

| Profile / Baseline | Engine & Flags | PP@4K | TG@1K / 4K | C=4 | Peak Wired | Roofline (`120 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| Ollama `UD-Q2_K_XL` / `UD-IQ3_S` *(baseline)* | Stock Ollama 0.40.21 (`IQ3_S` swaps `19,220` pages) | `354.7` | `31.1 / 30.9` | — | `12.58 GB` | — |
| [`m4-16g-llamacpp-ud-iq2-xxs-ngram.yaml`](profiles/m4-16g-llamacpp-ud-iq2-xxs-ngram.yaml) ★ | `llama-server` `UD-IQ2_XXS` + Q8 KV + `--spec-type ngram-mod` | `331.0` | **`36.3` / `35.3`** *(cold)* | — *(Q4KV `60.6`)* | `12.02 GB` | `69.7 GB/s` (`58.1%`) |
| [`m4-16g-llamacpp-ud-iq3-s-q4kv.yaml`](profiles/m4-16g-llamacpp-ud-iq3-s-q4kv.yaml) | `llama-server` `UD-IQ3_S` (`3.2 bpw`) + Q4 KV `-np 4` | `332.3` | `29.4 / 27.8` | **`59.2`** | `13.64 GB` | `80.0 GB/s` (`66.7%` Near-Peak) |

- **Negative Ablations & Quality Gate**: Tier-4 MLX `4->2bit` routed-expert surgery (`gemma4-mixed-e2a4`) hit higher raw tok/s in oMLX but failed deterministic quality (`1/3–2/3`) and was rejected. On `llama.cpp`, `--spec-type draft-mtp` hit `38.65` TG@1K but slowed C=1 coding (`23.5`) and C=4 (`43.6`); zero-VRAM `--spec-type ngram-mod` gave clean cold gains (`+9.7%` TG@1K, `+12.8%` TG@4K; warm run #2 prompt-cache artifact strictly excluded).
## Apple M6 16GB Bare-Metal Verification (E-007)

- **Hardware Baseline**: `Apple M6 (12-core NAX GPU Family 11, 153.0 GB/s, macOS 27.2.1)` running `llama.cpp b13170` (`Splash v1.8.0` remains unsupported on Gemma-4; stock `Ollama 0.40.21 UD-Q2_K_XL` triggers `31,560` swapouts).
- **Speculative Decoding Divergence Law**:
  - On `UD-IQ2_XXS`, zero-VRAM `--spec-type ngram-mod` delivers **`58.0 TG@1K (+16.0%)` / `59.5 TG@4K (+26.6%)`** cold zero-swap (`Q4 KV C=4 = 106.1 tok/s`; run-2 n-gram cache artifact `111.4` strictly excluded), whereas `--spec-type draft-mtp` regresses `C=1` by `-27%` (`53.2 -> 37.1-38.9`) due to 2.1-bit vs MTP distribution drift.
  - Conversely, on higher-precision **`UD-Q2_K_XL`**, `draft-mtp` produces a genuine cold boost: **`C=1 54.8 (+9.8%)` / `TG@1K 57.4 (+22.1%)`** (`73.8%` DRAM Roofline, zero swap).
  - **`UD-IQ3_S` Q4 KV** reaches **`79.5%` DRAM Roofline (`121.6 GB/s`)** at `45.9 C=1` and **`103.8 tok/s` C=4** zero-swap.
- **Honest `sudo` Negative Contrast**: Raising `iogpu.wired_limit_mb=13824` did not eliminate `UD-Q2_K_XL + MTP C=4` swapouts (`14,672`) or unlock `16K` on `UD-IQ3_S`, proving `llama.cpp` gains nothing from `wired_limit_mb=13824` on 16GB.
## Apple M4 Max 36GB Bare-Metal Verification (E-008 · `410.0 GB/s`, 32-core GPU)

- **Pre-NAX Small-Block MoE Law (`m4-max-36g-4bit-dflash-q4-b5-bf16kv.yaml`)**: On 32-core `applegpu_g16s` (no NAX), large DFlash blocks (`b=8/9`) over-activate routed MoE experts during verification (`19.9 ms` vs `9.05 ms` single-step). Tuning to `oMLX 0.8.6rc1 + kv_roll_fix + enable_thinking=True + Q4 (gs=64) DFlash (b=5 adaptive) + lossless BF16 KV` lifts cold decode to **`144.3 tok/s C=1`** (`1.88x` Ollama `76.7`, `264.2 GB/s = 64.4%` of `410 GB/s`), **`201.4 tok/s C=4`**, `PP@4K 1,242.7`, and `TG@32K 71.2` in `27.16 GB` Wired zero-swap (`b=4` reaches `127.8 TG@1K / 95.7 TG@4K`; `b=6` reaches `73.9 TG@32K`).
- **64K & 6-bit Companions**: `TQ4 KV (b=6)` sustains **`859.9 PP@64K / 51.1 TG@64K`** (`25.46 GB` Wired, zero-swap); `MLX 6-bit` runs zero-sudo at **`101.3 C=1 / 160.0 C=4`** (`72.2%` DRAM Roofline; `TQ4` unlocks 64K at `52.2 TG@64K`).
- **Negative Ablations**: `oMLX` default `enable_thinking=False` drops deterministic quality to `2/3` (`math_exact`); `Splash v1.8.0` cleanly refuses `gemma4` GGUF architecture; `llama.cpp b13171 MXFP4+MTP` peaks at `105.2 C=1`.
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Level-4 Upstream Bug Fix (`model2metal/patches/omlx_m1_tq_fix.py`)**: Stock `oMLX 0.8.6rc2` / `mlx_vlm/turboquant.py` launches `threadgroup=(1024,1,1)` for `<=2K` tokens, crashing 100% on Apple7 (`g13` caps `head_dim=256` at `640` threads). Our 5-line runtime hook routes `dim>=256` on `g13` to the 2-pass kernel (`Q=3/3`, `sw=0`), boosting 4-bit **`TG@32K 36.6 -> 49.4 (+35.0%)`** and **`TG@64K 28.4 -> 40.2 (+41.5%)`** in `22.63 GB` Wired (`C1=61.1`, `PP@4K=516.7`).
- **Apple7 Multi-User & 8-Bit Laws**: Lossless BF16 KV hits `C1=62.9 / C4=85.9` (`22.69 GB`); `llama.cpp b13171` **FP16 KV** beats Q8 KV by `+28.6%` to `+66%` (`C4=92.2 vs 71.7`, `TG@32K=35.6 vs 21.4`). Byte-aligned **8-bit + TQ4 Fix** (`C1=48.9, TG@64K=35.4, 36.99 GB`) outperforms 6-bit (`45.9`). Negative ablation: DFlash (`b=4..8`) regressed C1 to `55-58 tok/s` on 128-expert Apple7.
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo & Sudo-28G)

- **Apple8 Upstream TurboQuant Fix + Zero-Copy FP16 (`m2-max-32g-4bit-fp16-tq4-64k.yaml`)**: Confirmed Apple8 (`applegpu_g14s`) hits the exact same `oMLX 0.8.6rc2` `1024 > 640` threadgroup crash on `head_dim=256`. Extending `model2metal/patches/omlx_m1_tq_fix.py` to `("g13", "g14")` plus `oMLX` built-in `activation_fp16_enabled: true` (zero extra disk copy!) lifts `PP@4K +39.9%` (`656.9 -> 919.1`) and hits **`C1=88.3 / TG@4K=80.5 / TG@32K=68.9 / TG@64K=60.3 tok/s`** (`23.73 GB` Wired, `sw=0`, `Q=3/3`, `1.46x` Ollama `60.6`).
- **Concurrency & Sudo 28G 6-Bit**: `llama.cpp b13304` **FP16 KV** beats Q8 KV by `+28%–49%` and hits **`C4=123.2 tok/s`** (`21.91 GB`, `sw=0`). Raising `sudo sysctl iogpu.wired_limit_mb=28672` clears zero-sudo `UD-Q6_K_XL`'s `10,812` swaps to `0` (`57.3 C1 / 748.2 PP@4K / 42.0 TG@32K`, `27.53 GB`). Negative ablations: DFlash (`b=4..6`) regressed to `77–81 tok/s`; MLX 8-bit swapped `348K+` even under `sudo 28G`.
