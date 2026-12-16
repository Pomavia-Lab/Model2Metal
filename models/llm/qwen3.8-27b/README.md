# Qwen3.8-27B — Apple Silicon Optimization Guide

## 🚀 30-Second Quickstart (24 GB Mac mini & 256 GB Mac Studio)

- **One-Command Auto-Deploy** *(auto-matches your Mac chip & RAM, zero-swap)*:
  ```bash
  m2m deploy qwen3.8-27b --cn && m2m run qwen3.8-27b
  ```
- **24 GB Mac mini (`M4 Pro` `40.0 tok/s` · `M4` `25.4 tok/s`, zero `sudo`, `4.00×` vs Ollama)**:
  ```bash
  brew install incoai/tap/splash
  HF_ENDPOINT=https://hf-mirror.com splash serve \
    --model unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL \
    --language-only --disable-ane --state-format bf16 --max-memory 18G --host 127.0.0.1 --port 8000
  m2m verify qwen3.8-27b
  ```
- **256 GB Mac Studio (`M5 Ultra` `154.5 tok/s`)**: See [`m5-ultra-256g-4bit-q4a8-dflash2.yaml`](profiles/m5-ultra-256g-4bit-q4a8-dflash2.yaml) · Full setup guide: [docs/QUICKSTART.md](../../../docs/QUICKSTART.md).

---

Headline proof of M5 Law 02: pure GPU M5 `Q4A8(m64)` hits **`2,768.6 tok/s`** PP@2K (**+57.1%** faster than 10-round calibrated Dual-ANE `1,762.5 tok/s`), **`52.1 tok/s`** TG, and **`156.5 tok/s`** Batch-4.
## E-002 Engineering Traceability & Ablations (2026-12-08)

- **Drafter Quantization Law on Large 3.85 GB 5120-dim Drafter**: Attaching `incoai/Qwen3.8-27B-DFlash2` (`block=8`) + `omlx_kv_roll_fix.py` on `oMLX 0.8.6rc1` shows dramatic bandwidth liberation as the drafter is quantized (target 27B Dense output remains 100% rejection-sampled lossless, `3/3` passed):
  - Single-step `0.8.6rc1` coding: `44.8 tok/s` (`0.8.3` synth `52.1`)
  - `DFlash2 BF16` (`3.85 GB`): `119.7 tok/s`
  - `DFlash2 Q8 (gs=64)` (`~1.9 GB`): `137.2 tok/s`
  - **`DFlash2 Q4 (gs=64)` (`~0.96 GB`): `154.5 tok/s` (2.96x vs 0.8.3, `C=4 300.2` +91.8%, `TG@64K 124.1` 2.98x, Wired `25.3-31.7 GB` down from `43.8 GB`)**.
## E-003 Engineering Traceability & 24 GB M4 Pro Bare-Metal Unlock (2026-12-09)

- **M4 vs M5 Law 02 Inversion (`ANE FFN` = `+136.4%` PP@4K)**: Unlike M5 Ultra (GPU NAX beats ANE), on non-NAX Apple M4 Pro (16c GPU, `273 GB/s`), enabling `Splash v1.7.8` ANE FFN on `UD-IQ3_XXS + DFlash2` jumps `PP@4K` **`+136.4%`** (`113.2 -> 267.7 tok/s`, `PP@16K 248.8`) and reaches **`36.5 tok/s` `TG@4K`** (`32.3 C=1`, `46.5 C=4`, **`3.27x`** vs Ollama `11.1 tok/s`, `50.8%` DRAM Roofline) in **`19.29 GB` Wired / `swapouts=0`** (`3/3` passed).
- **Higher-Precision 3.6-bit Trade-off (`--disable-ane`)**: `UD-Q3_K_XL` with ANE enabled fails startup (`130 MiB` KV left); passing `--disable-ane` frees ANE scratch to fit `UD-Q3_K_XL + DFlash2` in `19.14 GB` Wired (`swapouts=0`), sustaining **`38.3 tok/s` `TG@16K`** (`162.9 GB/s`, `59.7%` DRAM Roofline) at lower prefill (`113.2 PP@4K`).
## E-004 Engineering Traceability & 24 GB Base M4 (120 GB/s) Benchmark (2026-12-09)

- **Roofline Breakthrough (`89.9%` DRAM Ceiling, `m4-24g-splash-ud-q3-k-xl-ane-bf16state.yaml`)**: `Splash v1.8.0` automatic smaller-ANE-split retry + **`--state-format bf16`** (halving Gated DeltaNet recurrent state from FP32) simultaneously unlocks **`UD-Q3_K_XL` + full 16-core ANE FFN + `16K` context** zero-swap on base M4: **`TG@1K 25.37 tok/s`** (**`4.00x`** Ollama `6.34`, **`107.9 GB/s` = `89.9%` DRAM Roofline**), **`PP@4K 168.13`** (**`+146.7%`** vs `--disable-ane` `68.16`, beating M4 Pro's `+136.4%` relative ANE gain), **`TG@16K 22.51`**, and **`C=4 27.09` (`+29.4%` vs `fp32` state `20.94`, which OOMed at 16K)** at `19.10 GB` Wired (`3/3` pass).
- **Concurrency Companion (`m4-24g-splash-ud-iq3-xxs-ane-bf16state.yaml`)**: `--state-format bf16` lifts `TG@16K +14.8%` (`18.87 -> 21.67`) and `C=4` to **`29.20 tok/s`** (`71.8%` Roofline, `18.79 GB` Wired).
- **Negative Ablation**: `oMLX 0.8.6rc1` Dual-ANE trace confirmed `operations = 0` on `Qwen3.8-27B 4-bit` (`PP@4K 65.6`, `16K` OOM at `19.37 GB`).
## E-005 Engineering Traceability & 24 GB M4 Pro SOTA Upgrade (2026-12-10)

- **`--state-format bf16` Memory Mechanism & 3.6-bit + ANE Unlock (`Splash v1.8.0`)**: Startup diagnostics confirm `UD-Q3_K_XL` + ANE On requires `339.62 MiB` per lane in `fp32` state (failing `memory_audit` against the `842.62 MiB` dynamic budget). Switching to **`--state-format bf16`** cuts lane state **`-42.5%`** to `195 MiB`, unlocking zero-swap `3.6-bit + 16C ANE` on M4 Pro 24 GB:
  - **`m4-pro-24g-splash-ud-q3-k-xl-no-ane.yaml` (`--disable-ane --state-format bf16`, Near-Roofline)**: Lifts `TG@4K` **`+13.9%`** (`35.1 -> 39.97 tok/s`), crosses **`50.14 tok/s` `C=4` (`+7.8%`)**, `TG@16K 37.25` (`170.2 GB/s` = **`62.3%` DRAM Roofline**, `19.02 GB` Wired, `3/3` pass).
  - **`m4-pro-24g-splash-ud-iq3-xxs-ane.yaml` (`ANE On`)**: Lifts `TG@4K` **`+8.9%`** (`36.45 -> 39.70 tok/s`), `PP@4K 278.09`, `PP@16K 254.65`, `TG@16K 37.05`, `C=4 46.42` (`47.56` w/ `bf16` state; `150.7 GB/s`, `55.2%` Roofline, `19.16 GB` Wired, `3/3` pass).
  - **`m4-pro-24g-splash-ud-q3-k-xl-ane-bf16state.yaml` (New Unlock)**: Unlocks `3.6-bit + 16C ANE` at **`PP@4K 274.03` (`+138.8%` vs no-ANE)**, `TG@4K 33.00`, `C=4 42.97` (`19.19 GB` Wired, `3/3` pass; max single-request context `16,369` tokens).
### Mac mini M4 16GB (E-006 · 120 GB/s · Zero-Sudo `11.84 GiB` Metal Cap)

Unlocked 27B Dense from `24 GB -> 16 GB` with **zero swap** (`3/3` pass) on `macOS 27.2.1` zero-sudo:

| Profile / Baseline | Engine & Flags | PP@4K | TG@1K / 4K / 16K | C=4 | Peak Wired | Roofline (`120 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| Ollama `UD-IQ2_S` *(baseline)* | Stock Ollama 0.40.21 (`4K` fails; llama.cpp `8.12`) | `61.0` *(1K)* | `8.1 / FAIL / —` | — | `10.11 GB` | — |
| [`m4-16g-splash-ud-iq2-xxs-ane-bf16state.yaml`](profiles/m4-16g-splash-ud-iq2-xxs-ane-bf16state.yaml) ★ | Splash 1.8.0 + 16C ANE + `--state-format bf16` | **`171.8`** (`2.91×`) | `26.3 / 27.0 / —` | `18.3` | `12.38 GB` | `87.2 GB/s` (`72.7%` Near-Peak) |
| [`m4-16g-splash-ud-iq2-xxs-noane-16k.yaml`](profiles/m4-16g-splash-ud-iq2-xxs-noane-16k.yaml) | Splash 1.8.0 + `--disable-ane --weights auto --max-cache-disk 0` | `67.7` | `26.8 / 24.0 / 21.1` | **`23.6`** (`+29.5%`) | `12.14 GB` | `86.6 GB/s` (`72.2%` Near-Peak) |
| [`m4-16g-splash-ud-iq2-xs-noane.yaml`](profiles/m4-16g-splash-ud-iq2-xs-noane.yaml) | Splash 1.8.0 `UD-IQ2_XS` (`10.5 GB`) + `--disable-ane --weights auto` | `68.6` | `23.1 / 18.9 / —` | `22.5` | `12.20 GB` | `88.2 GB/s` (`73.5%` Near-Peak) |

- **Exact 16GB Boundary**: `UD-IQ3_XXS` (`14.47 GB`), `UD-Q2_K_XL` (`13.33 GB`), and `UD-IQ2_S` (`11.94 GB`, just `288 MiB` over Splash's `10.84 GiB` cap) cleanly fail memory planning. Disabling ANE trades `PP@4K` (`171.8 -> 67.7`) to unlock full `16K` context + `+29.5%` C=4 on `UD-IQ2_XXS`, and unlocks higher-precision `UD-IQ2_XS`.
## Apple M6 16GB Bare-Metal Verification (E-007)

- **Hardware Baseline**: `Apple M6 (12-core NAX GPU Family 11, 18.85 TFLOPS BF16, 153.0 GB/s, macOS 27.2.1)` — leaps 27B Dense from M4 16GB `Usable` (`27.0 tok/s`) straight into **`Smooth`** (`62.3-64.1 tok/s`)!
- **Why M6 Jumps 2.3x on 27B Dense**: M6's per-core NAX cuts 16-row speculative verification cost to `102.3 ms` (vs `82.0 ms` for 2 rows), driving DFlash2 acceptance to **`7.1 tok/cycle`**. Zero-`sudo` `UD-IQ2_XXS --disable-ane` unlocks full `16K` (`TG@4K 62.3`, `TG@16K 56.9`, `PP@4K 311.0` = `4.59x` M4 GPU, `78.1%` Roofline Optimal; `ctx16K` hits `64.1 TG@1K / 54.0 C=4`), while enabling 16C ANE boosts `PP@4K` **`+82.3%` (`566.9 tok/s`)** for `<=4K` prompts; `UD-IQ2_XS no-ANE` hits `54.9 TG@4K` (`78.9%` Roofline).
- **Dual-Mode & Boundary Audit**: Raising `iogpu.wired_limit_mb=13824` (`12800M`) zero-swap unlocks both **`UD-IQ2_S`** (`49K` context, `58.3 TG@1K / 57.1 TG@4K / 54.9 TG@16K`, **`83.0%` DRAM Roofline**) and **`UD-IQ2_XS + 16C ANE`** (`57K` context, **`582.0 PP@4K`**), and surges `UD-IQ2_XXS` `C=4` `+50.1%` (`44.8 -> 67.2`). `UD-Q2_K_XL` (`12,176 MiB` static weights) cleanly fails memory planning even at `12800M`; `uzu 0.7.13` failed to load local mirrors (`can not get encoding config`); `--kv-format nvfp4` is rejected (`takes int8 or bf16`).

## Cross-macOS & M1/M2 Compatibility Companion Profile (`macOS 14+` / `M1+`)

- `16GB M6`: [`m6-16g-llamacpp-ud-iq2-xxs.yaml`](profiles/m6-16g-llamacpp-ud-iq2-xxs.yaml) (`min_macos: "14.0"`, `min_chip: "m1"`, `role_tag: compat`) — bare-metal verified zero-swap `llama.cpp` companion at `15.7 tok/s` TG / `226.3` PP@4K (`10.08 GB` Wired, `Usable`, `3/3` quality) for Macs that cannot run Splash (`macOS 26.4+ · M3+`).
## Apple M4 Max 36GB Bare-Metal Verification (E-008 · `410.0 GB/s`, 32-core GPU)

- **Zero-Sudo Dual-Engine Champions**:
  - **`Splash v1.8.0` `UD-Q4_K_XL + 16C ANE + BF16 State (64K)`**: **`PP@4K 469.2–473.5`** (`+110%` vs GPU-only, `2.50x` Ollama `189.5`), **`TG@4K 65.6`** (`no-ANE 64K 70.3`), **`C=4 77.7–79.6`** (`304.0 GB/s = 74.1%` Roofline), zero-swap. `UD-Q5_K_XL + ANE` holds `468.5 PP@4K / 66.0 TG@4K / 77.4 C=4`; raising `--max-memory` to `27800M` (still zero-sudo) unlocks **`UD-Q6_K_XL`** at `65.3 TG@16K / 60.4 C=4` (`80.7%` Roofline).
  - **`oMLX 0.8.6rc1` `4-bit + DFlash2 Q4 (fixed b=8)`**: Single-stream king & macOS 15+ compatible tier at **`78.0 TG@4K`** (`4.15x` Ollama `18.8`, `350.8 GB/s = 85.6%` Roofline) and `66.6 TG@32K` zero-swap.
- **Optional `sudo 32 GiB` (`wired_limit_mb=32768`, `31800M`) High-Precision Unlocks**:
  - **`Q8_0` 8-bit 27B Dense Smooth Unlock (`m4-max-36g-splash-q8-0-sudo.yaml`)**: **`50.1 TG@1K / 49.5 TG@4K / 55.3 TG@16K`** (`4.35x` llama.cpp Q8_0 `12.7`), saturating **`363.6 GB/s` (`88.7%` of `410 GB/s` — matching bare-metal `363.05 GB/s` physical DRAM ceiling!)**, zero-swap.
  - **`UD-Q6_K_XL + 16C ANE + 32K`**: Lifts `PP@4K` `+110.4%` (`223.8 -> 470.9`), `PP@16K 434.2`, `TG@1K 56.1`, `C=4 62.8` zero-swap.
- **Negative Ablation**: Enabling `oMLX` `qwen35_ane_prefill_enabled=True` triggered **`690,799` swapouts** (`W=33.68G`, `PP@4K` only `280.9`) and must remain disabled.
## Apple M1 Max 64GB Bare-Metal Verification (E-009 · 24-core Apple7 GPU, Zero-Sudo)

- **Level-4 Apple7 `BF16 -> FP16` Surgery (`m1-max-64g-4bit-fp16-dflash2.yaml`)**: Because Apple7 lacks hardware BF16 ALU (`4-bit QMM FP16 +39.4%` vs BF16), casting ONLY the base 27B checkpoint to FP16 (keeping `incoai/Qwen3.8-27B-DFlash2` in BF16 since drafter residuals reach `1.6e5`) boosts **`PP@4K 80.0 -> 124.8 (+56.0%)`**, **`TG@4K = 33.1`**, **`TG@16K = 33.3`**, **`TG@32K 22.0 -> 29.1 (+32.3%`, fixed `b=8` `31.4`)**, and **`C4 = 28.2 (+14.6%)`** (`3.17x` Ollama `10.5`, `W=26.68 GB`, `sw=0`, Usable per `PP@4K < 150`).
- **Zero-Sudo Near-Lossless 8-Bit (`m1-max-64g-8bit-fp16-dflash2.yaml`)**: FP16 base cast lifts 8-bit `PP@4K +41.2%` (`85.1 -> 120.2`), `TG@4K +18.9%` (`19.6 -> 23.3`), and **`C4 +22.5%` (`24.4 -> 29.9`, beating 4-bit C=4!)** in `40.37 GB` Wired (`sw=0`).
## Apple M2 Max 32GB Bare-Metal Verification (E-010 · 30-core Apple8 GPU, Zero-Sudo & Sudo-28G)

- **First Non-Splash Mac to Enter Smooth on 27B Dense (`m2-max-32g-4bit-fp16-dflash2-fixed.yaml`)**: Built-in zero-disk-copy `activation_fp16_enabled` rockets `PP@4K +48.9%` (`106.9 -> 159.2 >= 150` Smooth floor!) while `DFlash2 Q4 (fixed b=8)` delivers **`C1=31.7 / TG@1K=40.9 / TG@4K=31.4 / TG@32K=30.6 / C4=40.1`** (`327.2 GB/s = 81.8%` DRAM Roofline!, `2.28x–2.94x` Ollama `13.9`, `26.78 GB` Wired zero-swap).
- **64K Verified & Sudo 28G 6-Bit**: Adaptive `b=8` verifies full **64K zero-swap** (`TG@64K=27.1`, `27.05 GB`). Under `sudo iogpu.wired_limit_mb=28672`, `oQ6` single-step clears zero-sudo's `22.3K` swaps to `0` (`14.9 C1 / 34.5 C4`, `76.7%` Roofline, `31.59 GB`, Experimental `<15 tok/s`); `oQ6 + DFlash2` (`353K` swaps) and `llama.cpp Q6/Q8` (`0/3`) are excluded.
